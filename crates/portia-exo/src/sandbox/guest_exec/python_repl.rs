//! Persistent per-actor Python REPL session manager (`GuestOp::PythonRepl`) with `process_group(0)`
//! isolation, `killpg` timeout recovery + automatic session respawn, `PYTHONPATH=<ws>:<ws>/src`,
//! CUDA environment scrubbing, and bounded `<= 8 MiB` frame output (`Spec 01 §1`, `ADR-09`).

use super::run_cmd::ActiveRunRegistry;
use super::{
    build_augmented_path, lock_unpoisoned, os_error_reply, resolve_existing_in_workspace,
    resolve_tool_binary,
};
use crate::error::ModelVisibleToolError;
use crate::sandbox::guest_protocol::{
    GuestOpReply, GuestPythonReplRequest, PythonReplOutput, MAX_GUEST_FRAME_BYTES,
};
use crate::types::{ActorId, WorkspaceRelPath};
use nix::sys::signal::{killpg, Signal};
use nix::unistd::Pid;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Cap per-stream output inside the REPL driver (`3 MiB` stdout + `3 MiB` stderr < `8 MiB` wire cap).
const MAX_REPL_STREAM_BYTES: usize = 3 * 1024 * 1024;
const DEFAULT_PYTHON_TIMEOUT_MS: u64 = 120_000;

const EMBEDDED_PYTHON_REPL_DRIVER: &str = r#"
import ast
import importlib
import json
import os
import struct
import sys
import tempfile
import traceback

ctrl_in_fd = os.dup(0)
ctrl_out_fd = os.dup(1)
os.set_inheritable(ctrl_in_fd, False)
os.set_inheritable(ctrl_out_fd, False)
ctrl_in = os.fdopen(ctrl_in_fd, "rb", buffering=0)
ctrl_out = os.fdopen(ctrl_out_fd, "wb", buffering=0)

devnull_r = os.open(os.devnull, os.O_RDONLY)
devnull_w = os.open(os.devnull, os.O_WRONLY)
os.dup2(devnull_r, 0)
os.dup2(devnull_w, 1)
os.dup2(devnull_w, 2)
os.close(devnull_r)

for _env_k in list(os.environ.keys()):
    if _env_k.startswith(("CUDA_", "NVIDIA_", "ROCR_", "HIP_", "PYTORCH_CUDA_")):
        os.environ.pop(_env_k, None)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

def _read_exact(stream, n):
    chunks = []
    rem = n
    while rem > 0:
        b = stream.read(rem)
        if not b:
            return None
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)

def _read_capped_stream(f, limit):
    size = os.fstat(f.fileno()).st_size
    f.seek(0)
    if size <= limit:
        return f.read().decode("utf-8", errors="replace")
    half = max(256, limit // 2)
    head = f.read(half).decode("utf-8", errors="ignore")
    f.seek(max(0, size - half))
    tail = f.read(half).decode("utf-8", errors="ignore")
    omitted = max(0, size - 2 * half)
    return f"{head}\n...[truncated {omitted} bytes in python repl]...\n{tail}"

def _bind_cwd(cwd, prev_roots):
    os.chdir(cwd)
    real_cwd = os.getcwd()
    src_dir = os.path.join(real_cwd, "src")
    new_roots = (real_cwd, src_dir)
    kept_sys = [
        p for p in sys.path
        if p and os.path.abspath(p) not in prev_roots and os.path.abspath(p) not in new_roots
    ]
    sys.path[:] = [real_cwd, src_dir, *kept_sys]
    raw_pp = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    kept_pp = [
        p for p in raw_pp
        if os.path.abspath(p) not in prev_roots and os.path.abspath(p) not in new_roots
    ]
    os.environ["PYTHONPATH"] = os.pathsep.join([real_cwd, src_dir, *kept_pp])
    importlib.invalidate_caches()
    return new_roots

ns = {"__name__": "__main__"}
active_roots = ()

while True:
    hdr = _read_exact(ctrl_in, 4)
    if hdr is None:
        break
    (frame_len,) = struct.unpack(">I", hdr)
    body = _read_exact(ctrl_in, frame_len)
    if body is None:
        break
    req = json.loads(body.decode("utf-8"))
    target_cwd = req["cwd"]
    source = req["source"]
    max_bytes = int(req["max_stream_bytes"])

    code = 0
    with tempfile.TemporaryFile() as out_f, tempfile.TemporaryFile() as err_f:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(out_f.fileno(), 1)
        os.dup2(err_f.fileno(), 2)
        try:
            active_roots = _bind_cwd(target_cwd, active_roots)
            tree = ast.parse(source, filename="<exo-python>")
            tail_expr = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                tail_expr = tree.body[-1].value
                tree.body.pop()
            if tree.body:
                exec(compile(tree, "<exo-python>", "exec"), ns)
            if tail_expr is not None:
                val = eval(compile(ast.Expression(tail_expr), "<exo-python>", "eval"), ns)
                if val is not None:
                    print(repr(val))
        except SystemExit as exc:
            if exc.code is None:
                code = 0
            elif isinstance(exc.code, int):
                code = exc.code
            else:
                print(exc.code, file=sys.stderr)
                code = 1
        except BaseException:
            code = 1
            traceback.print_exc()
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(devnull_w, 1)
            os.dup2(devnull_w, 2)

        stdout_txt = _read_capped_stream(out_f, max_bytes)
        stderr_txt = _read_capped_stream(err_f, max_bytes)

    reply_bytes = json.dumps(
        {"exit_code": code, "stdout": stdout_txt, "stderr": stderr_txt},
        ensure_ascii=False,
    ).encode("utf-8")
    ctrl_out.write(struct.pack(">I", len(reply_bytes)))
    ctrl_out.write(reply_bytes)
    ctrl_out.flush()
"#;

#[derive(Debug, Serialize)]
struct DriverCellReq<'a> {
    cwd: &'a str,
    source: &'a str,
    max_stream_bytes: usize,
}

#[derive(Debug, Deserialize)]
struct DriverCellReply {
    exit_code: i32,
    stdout: String,
    stderr: String,
}

#[derive(Debug, thiserror::Error)]
enum PythonReplDriverError {
    #[error("Python REPL pipe read error: {0}")]
    PipeRead(std::io::Error),
    #[error("Python REPL reply length {len} outside 1..={max_bytes}")]
    FrameLengthOutOfBounds { len: usize, max_bytes: usize },
    #[error("Python REPL truncated body: {0}")]
    TruncatedBody(std::io::Error),
    #[error("invalid Python REPL JSON reply: {0}")]
    InvalidJson(serde_json::Error),
}

struct PersistentPythonSession {
    pgid: i32,
    child: Child,
    stdin: ChildStdin,
    reply_rx: Receiver<Result<DriverCellReply, PythonReplDriverError>>,
}

impl std::fmt::Debug for PersistentPythonSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PersistentPythonSession")
            .field("pgid", &self.pgid)
            .finish_non_exhaustive()
    }
}

impl PersistentPythonSession {
    fn kill_and_reap(&mut self) {
        let _ = killpg(Pid::from_raw(self.pgid), Signal::SIGKILL);
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }
}

impl Drop for PersistentPythonSession {
    fn drop(&mut self) {
        self.kill_and_reap();
    }
}

fn is_cuda_or_gpu_env_var(key: &str) -> bool {
    key.starts_with("CUDA_")
        || key.starts_with("NVIDIA_")
        || key.starts_with("ROCR_")
        || key.starts_with("HIP_")
        || key.starts_with("PYTORCH_CUDA_")
}

fn build_python_path_env(ws_dir: &Path) -> String {
    let ws_str = ws_dir.display().to_string();
    let src_str = ws_dir.join("src").display().to_string();
    match std::env::var("PYTHONPATH") {
        Ok(existing) if !existing.trim().is_empty() => {
            format!("{ws_str}:{src_str}:{}", existing.trim())
        }
        _ => format!("{ws_str}:{src_str}"),
    }
}

fn spawn_persistent_python_session(
    ws_canon: &Path,
    actor_cwd: &Path,
    bins_dir: Option<&Path>,
) -> Result<PersistentPythonSession, GuestOpReply> {
    let py_bin = resolve_tool_binary("python3", bins_dir);
    let mut path_entries = Vec::new();
    let actor_nm_bin = actor_cwd.join("node_modules").join(".bin");
    if actor_nm_bin.is_dir() {
        path_entries.push(actor_nm_bin.display().to_string());
    }
    let root_nm_bin = ws_canon.join("node_modules").join(".bin");
    if root_nm_bin.is_dir() && root_nm_bin != actor_nm_bin {
        path_entries.push(root_nm_bin.display().to_string());
    }
    let inherited_path = std::env::var("PATH").ok();
    let base_path = build_augmented_path(bins_dir, inherited_path.as_deref());
    path_entries.push(base_path);
    let effective_path = path_entries.join(":");

    let mut cmd = Command::new(&py_bin);
    cmd.args(["-u", "-c", EMBEDDED_PYTHON_REPL_DRIVER])
        .current_dir(actor_cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .process_group(0);

    for (k, _) in std::env::vars() {
        if is_cuda_or_gpu_env_var(&k) {
            cmd.env_remove(&k);
        }
    }
    cmd.env("CUDA_VISIBLE_DEVICES", "")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("PYTHONPATH", build_python_path_env(actor_cwd))
        .env("PATH", effective_path);

    let mut child = cmd.spawn().map_err(|err| {
        os_error_reply("spawn_python_repl", Some(py_bin.display().to_string()), &err)
    })?;

    let Ok(pgid) = i32::try_from(child.id()) else {
        let _ = child.kill();
        let _ = child.wait();
        return Err(GuestOpReply::OsError {
            op: Cow::Borrowed("spawn_python_repl_pid"),
            errno: None,
            path: Some(py_bin.display().to_string()),
            message: "spawned Python REPL PID overflowed i32".to_string(),
        });
    };

    let Some(stdin) = child.stdin.take() else {
        let _ = killpg(Pid::from_raw(pgid), Signal::SIGKILL);
        let _ = child.wait();
        return Err(GuestOpReply::OsError {
            op: Cow::Borrowed("spawn_python_repl_stdin"),
            errno: None,
            path: None,
            message: "missing piped stdin on Python REPL child".to_string(),
        });
    };
    let Some(mut stdout) = child.stdout.take() else {
        let _ = killpg(Pid::from_raw(pgid), Signal::SIGKILL);
        let _ = child.wait();
        return Err(GuestOpReply::OsError {
            op: Cow::Borrowed("spawn_python_repl_stdout"),
            errno: None,
            path: None,
            message: "missing piped stdout on Python REPL child".to_string(),
        });
    };

    let (reply_tx, reply_rx) =
        mpsc::sync_channel::<Result<DriverCellReply, PythonReplDriverError>>(1);
    std::thread::spawn(move || {
        loop {
            let mut hdr = [0u8; 4];
            if let Err(err) = stdout.read_exact(&mut hdr) {
                if err.kind() != std::io::ErrorKind::UnexpectedEof {
                    let _ = reply_tx.send(Err(PythonReplDriverError::PipeRead(err)));
                }
                break;
            }
            let len = u32::from_be_bytes(hdr) as usize;
            if len == 0 || len > MAX_GUEST_FRAME_BYTES {
                let _ = reply_tx.send(Err(PythonReplDriverError::FrameLengthOutOfBounds {
                    len,
                    max_bytes: MAX_GUEST_FRAME_BYTES,
                }));
                break;
            }
            let mut body = vec![0u8; len];
            if let Err(err) = stdout.read_exact(&mut body) {
                let _ = reply_tx.send(Err(PythonReplDriverError::TruncatedBody(err)));
                break;
            }
            let parsed = serde_json::from_slice::<DriverCellReply>(&body)
                .map_err(PythonReplDriverError::InvalidJson);
            if reply_tx.send(parsed).is_err() {
                break;
            }
        }
    });

    Ok(PersistentPythonSession {
        pgid,
        child,
        stdin,
        reply_rx,
    })
}

fn resolve_actor_cwd(ws_canon: &Path, raw_cwd: &str) -> Result<PathBuf, ModelVisibleToolError> {
    let trimmed = raw_cwd.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || Path::new(trimmed) == ws_canon
        || (trimmed == "/app" && ws_canon.ends_with("app"))
    {
        return Ok(ws_canon.to_path_buf());
    }
    if Path::new(trimmed).is_absolute() {
        let canon = Path::new(trimmed)
            .canonicalize()
            .map_err(|_| ModelVisibleToolError::OutsideWorkspaceLease {
                path: trimmed.to_string(),
            })?;
        if !canon.starts_with(ws_canon) {
            return Err(ModelVisibleToolError::OutsideWorkspaceLease {
                path: trimmed.to_string(),
            });
        }
        return Ok(canon);
    }
    let rel = WorkspaceRelPath::new(trimmed)?;
    resolve_existing_in_workspace(ws_canon, &rel)
}

type SessionSlot = Arc<Mutex<Option<PersistentPythonSession>>>;

/// Concurrent per-`ActorId` table of persistent Python REPL subprocess sessions.
#[derive(Debug, Default)]
pub(crate) struct PythonReplSessionManager {
    by_actor: Mutex<BTreeMap<ActorId, SessionSlot>>,
}

impl PythonReplSessionManager {
    fn slot_for_actor(&self, actor_id: &ActorId) -> SessionSlot {
        let mut table = lock_unpoisoned(&self.by_actor);
        if let Some(existing) = table.get(actor_id) {
            return Arc::clone(existing);
        }
        let slot = Arc::new(Mutex::new(None));
        table.insert(actor_id.clone(), Arc::clone(&slot));
        slot
    }

    pub(crate) fn kill_all(&self) {
        let slots: Vec<SessionSlot> = {
            let mut table = lock_unpoisoned(&self.by_actor);
            let collected = table.values().cloned().collect();
            table.clear();
            collected
        };
        for slot in slots {
            if let Some(mut sess) = lock_unpoisoned(&slot).take() {
                sess.kill_and_reap();
            }
        }
    }

    pub(crate) fn exec_python_repl(
        &self,
        ws_canon: &Path,
        bins_dir: Option<&Path>,
        seq: Option<u64>,
        registry: Option<&Arc<Mutex<ActiveRunRegistry>>>,
        req: GuestPythonReplRequest,
    ) -> GuestOpReply {
        let actor_cwd = match resolve_actor_cwd(ws_canon, &req.cwd) {
            Ok(p) => p,
            Err(model_err) => return GuestOpReply::ModelError(model_err),
        };

        let slot = self.slot_for_actor(&req.actor_id);
        let mut sess_opt = lock_unpoisoned(&slot);

        if req.reset_session {
            if let Some(mut old) = sess_opt.take() {
                old.kill_and_reap();
            }
            if req.source.trim().is_empty() {
                return GuestOpReply::PythonDone(PythonReplOutput {
                    exit_code: Some(0),
                    timed_out: false,
                    stdout: String::new(),
                    stderr: String::new(),
                    duration_ms: 0,
                });
            }
        }

        if sess_opt.as_mut().is_some_and(|s| !s.is_alive()) {
            if let Some(mut dead) = sess_opt.take() {
                dead.kill_and_reap();
            }
        }

        if sess_opt.is_none() {
            match spawn_persistent_python_session(ws_canon, &actor_cwd, bins_dir) {
                Ok(fresh) => *sess_opt = Some(fresh),
                Err(reply) => return reply,
            }
        }

        let Some(sess) = sess_opt.as_mut() else {
            return GuestOpReply::OsError {
                op: Cow::Borrowed("python_repl_session"),
                errno: None,
                path: None,
                message: "Python REPL session unexpectedly absent after spawn".to_string(),
            };
        };

        let timeout_ms = req.timeout_ms.unwrap_or(DEFAULT_PYTHON_TIMEOUT_MS).max(1);
        let pgid = sess.pgid;

        if let (Some(req_seq), Some(reg)) = (seq, registry) {
            if !lock_unpoisoned(reg).register_pgid(req_seq, pgid) {
                if let Some(mut killed) = sess_opt.take() {
                    killed.kill_and_reap();
                }
                return GuestOpReply::PythonDone(PythonReplOutput {
                    exit_code: None,
                    timed_out: true,
                    stdout: String::new(),
                    stderr: "Python REPL request cancelled before dispatch".to_string(),
                    duration_ms: 0,
                });
            }
        }

        let cwd_str = actor_cwd.display().to_string();
        let wire_payload = match serde_json::to_vec(&DriverCellReq {
            cwd: &cwd_str,
            source: &req.source,
            max_stream_bytes: MAX_REPL_STREAM_BYTES,
        }) {
            Ok(b) => b,
            Err(err) => {
                if let (Some(req_seq), Some(reg)) = (seq, registry) {
                    lock_unpoisoned(reg).unregister_seq(req_seq);
                }
                return GuestOpReply::OsError {
                    op: Cow::Borrowed("python_repl_encode"),
                    errno: None,
                    path: None,
                    message: err.to_string(),
                };
            }
        };

        let Ok(len_u32) = u32::try_from(wire_payload.len()) else {
            if let (Some(req_seq), Some(reg)) = (seq, registry) {
                lock_unpoisoned(reg).unregister_seq(req_seq);
            }
            return GuestOpReply::OsError {
                op: Cow::Borrowed("guest_frame_overflow"),
                errno: None,
                path: None,
                message: "Python source payload exceeds u32 frame limit".to_string(),
            };
        };

        let started = Instant::now();
        let write_res = sess
            .stdin
            .write_all(&len_u32.to_be_bytes())
            .and_then(|()| sess.stdin.write_all(&wire_payload))
            .and_then(|()| sess.stdin.flush());

        if let Err(err) = write_res {
            if let (Some(req_seq), Some(reg)) = (seq, registry) {
                lock_unpoisoned(reg).unregister_seq(req_seq);
            }
            if let Some(mut broken) = sess_opt.take() {
                broken.kill_and_reap();
            }
            return os_error_reply("python_repl_write", None, &err);
        }

        let wait_res = sess.reply_rx.recv_timeout(Duration::from_millis(timeout_ms));
        let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

        let was_cancelled = if let (Some(req_seq), Some(reg)) = (seq, registry) {
            lock_unpoisoned(reg).unregister_seq(req_seq)
        } else {
            false
        };

        match wait_res {
            Ok(Ok(cell)) if !was_cancelled => GuestOpReply::PythonDone(PythonReplOutput {
                exit_code: Some(cell.exit_code),
                timed_out: false,
                stdout: cell.stdout,
                stderr: cell.stderr,
                duration_ms,
            }),
            Ok(Ok(_)) | Err(RecvTimeoutError::Timeout) => {
                if let Some(mut hung) = sess_opt.take() {
                    hung.kill_and_reap();
                }
                GuestOpReply::PythonDone(PythonReplOutput {
                    exit_code: None,
                    timed_out: true,
                    stdout: String::new(),
                    stderr: format!(
                        "Python REPL cell timed out after {timeout_ms} ms; process group reaped and session reset"
                    ),
                    duration_ms,
                })
            }
            Err(RecvTimeoutError::Disconnected) => {
                if let Some(mut dead) = sess_opt.take() {
                    dead.kill_and_reap();
                }
                if was_cancelled {
                    GuestOpReply::PythonDone(PythonReplOutput {
                        exit_code: None,
                        timed_out: true,
                        stdout: String::new(),
                        stderr: "Python REPL cell cancelled".to_string(),
                        duration_ms,
                    })
                } else {
                    GuestOpReply::PythonDone(PythonReplOutput {
                        exit_code: Some(1),
                        timed_out: false,
                        stdout: String::new(),
                        stderr: "Python interpreter exited during cell execution; session reset"
                            .to_string(),
                        duration_ms,
                    })
                }
            }
            Ok(Err(proto_err)) => {
                if let Some(mut bad) = sess_opt.take() {
                    bad.kill_and_reap();
                }
                GuestOpReply::OsError {
                    op: Cow::Borrowed("python_repl_protocol"),
                    errno: None,
                    path: None,
                    message: proto_err.to_string(),
                }
            }
        }
    }
}

impl Drop for PythonReplSessionManager {
    fn drop(&mut self) {
        self.kill_all();
    }
}
