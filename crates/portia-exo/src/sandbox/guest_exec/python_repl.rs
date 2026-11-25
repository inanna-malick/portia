//! Persistent per-actor Python REPL session manager (`GuestOp::PythonRepl`) with `process_group(0)`
//! isolation, `killpg` timeout recovery + automatic session respawn, `PYTHONSAFEPATH=1` +
//! PEP 660 workspace redirect (`0` unconditional `<ws>/src` stdlib shadowing), stale workspace
//! `sys.modules` eviction on `Edit`/`Rewind`/rebase, CUDA environment scrubbing, and bounded
//! `<= 8 MiB` frame output (`Spec 01 §1`, `ADR-02`, `ADR-09`).

use super::run_cmd::ActiveRunRegistry;
use super::{
    build_augmented_path, exo_control_root_for_repo, infer_actor_spill_dir, lock_unpoisoned,
    os_error_reply, resolve_existing_in_workspace_with_repo, resolve_program_in_effective_path,
    user_fs_io_error_reply,
};
use crate::error::{ModelVisibleToolError, RelPathError};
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

/// Cap per-stream output inside the REPL driver (`15 KiB` stdout + `15 KiB` stderr <= `32 KiB` observation cap).
const MAX_REPL_STREAM_BYTES: usize = 15 * 1024;
const DEFAULT_PYTHON_TIMEOUT_MS: u64 = 120_000;

/// Per-actor `sitecustomize.py` redirecting PEP 660 editable finders and `sys.path` entries
/// pointing at `EXO_PRIMARY_REPO_ROOT` (`/app`) onto `EXO_ACTOR_WS_ROOT` (`/tmp/exo_ctl/.../ws/<slug>`)
/// without injecting `<ws>/src` unconditionally onto `PYTHONPATH`.
pub(crate) const PEP660_SITECUSTOMIZE_PY: &str = r#"import importlib.machinery
import os
import sys

def _exo_install_workspace_redirect(src_root, dst_root):
    if not src_root or not dst_root:
        return
    src_real = os.path.realpath(src_root)
    dst_real = os.path.realpath(dst_root)
    if src_real == dst_real:
        return
    prefix = src_real + os.sep

    def _remap(p):
        if not isinstance(p, str) or not p:
            return p
        rp = os.path.realpath(p)
        if rp == src_real:
            return dst_real
        if rp.startswith(prefix):
            return os.path.join(dst_real, rp[len(prefix):])
        return p

    for idx, entry in enumerate(list(sys.path)):
        if entry:
            sys.path[idx] = _remap(entry)
    sys.path_importer_cache.clear()

    def _remap_spec(spec):
        if spec is None:
            return None
        changed = False
        origin = getattr(spec, "origin", None)
        if origin:
            new_origin = _remap(origin)
            if new_origin != origin:
                spec.origin = new_origin
                changed = True
                loader = getattr(spec, "loader", None)
                if loader is not None and hasattr(loader, "path"):
                    try:
                        loader.path = new_origin
                    except Exception:
                        spec.loader = importlib.machinery.SourceFileLoader(spec.name, new_origin)
        locs = getattr(spec, "submodule_search_locations", None)
        if locs is not None:
            new_locs = [_remap(loc) for loc in locs]
            if list(new_locs) != list(locs):
                spec.submodule_search_locations = new_locs
                changed = True
        if changed:
            spec.cached = None
        return spec

    builtin_finders = (
        importlib.machinery.BuiltinImporter,
        importlib.machinery.FrozenImporter,
        importlib.machinery.PathFinder,
    )
    for finder in list(sys.meta_path):
        if getattr(finder, "_exo_wrapped", False) or finder in builtin_finders:
            continue
        orig_find_spec = getattr(finder, "find_spec", None)
        if orig_find_spec is None:
            continue
        def _make_wrapped(fn):
            def _wrapped_find_spec(fullname, path=None, target=None):
                return _remap_spec(fn(fullname, path, target))
            return _wrapped_find_spec
        try:
            wrapped = _make_wrapped(orig_find_spec)
            if isinstance(finder, type):
                finder.find_spec = staticmethod(wrapped)
            else:
                finder.find_spec = wrapped
            finder._exo_wrapped = True
        except Exception:
            pass

_exo_install_workspace_redirect(
    os.environ.get("EXO_PRIMARY_REPO_ROOT", ""),
    os.environ.get("EXO_ACTOR_WS_ROOT", ""),
)
"#;

const EMBEDDED_PYTHON_REPL_DRIVER: &str = r#"
import sys
sys.path[:] = [p for p in sys.path if p != ""]

import ast
import importlib
import importlib.machinery
import json
import os
import struct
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

_PRIMARY_REPO = os.path.realpath(os.environ.get("EXO_PRIMARY_REPO_ROOT", "") or os.getcwd())
_SHIM_DIR = os.environ.get("EXO_PY_SHIM_DIR", "")

def _file_sig(path):
    try:
        st = os.stat(path)
        return (st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        return None

def _is_under_root(path, root_real):
    if not path or not root_real:
        return False
    rp = os.path.realpath(path)
    return rp == root_real or rp.startswith(root_real + os.sep)

def _install_editable_redirect(src_root, dst_root):
    if not src_root or not dst_root:
        return
    src_real = os.path.realpath(src_root)
    dst_real = os.path.realpath(dst_root)
    if src_real == dst_real:
        return
    prefix = src_real + os.sep

    def _remap(p):
        if not isinstance(p, str) or not p:
            return p
        rp = os.path.realpath(p)
        if rp == src_real:
            return dst_real
        if rp.startswith(prefix):
            return os.path.join(dst_real, rp[len(prefix):])
        return p

    for idx, entry in enumerate(list(sys.path)):
        if entry:
            sys.path[idx] = _remap(entry)
    sys.path_importer_cache.clear()

    def _remap_spec(spec):
        if spec is None:
            return None
        changed = False
        origin = getattr(spec, "origin", None)
        if origin:
            new_origin = _remap(origin)
            if new_origin != origin:
                spec.origin = new_origin
                changed = True
                loader = getattr(spec, "loader", None)
                if loader is not None and hasattr(loader, "path"):
                    try:
                        loader.path = new_origin
                    except Exception:
                        spec.loader = importlib.machinery.SourceFileLoader(spec.name, new_origin)
        locs = getattr(spec, "submodule_search_locations", None)
        if locs is not None:
            new_locs = [_remap(loc) for loc in locs]
            if list(new_locs) != list(locs):
                spec.submodule_search_locations = new_locs
                changed = True
        if changed:
            spec.cached = None
        return spec

    builtin_finders = (
        importlib.machinery.BuiltinImporter,
        importlib.machinery.FrozenImporter,
        importlib.machinery.PathFinder,
    )
    for finder in list(sys.meta_path):
        if getattr(finder, "_exo_wrapped", False) or finder in builtin_finders:
            continue
        orig_find_spec = getattr(finder, "find_spec", None)
        if orig_find_spec is None:
            continue
        def _make_wrapped(fn):
            def _wrapped_find_spec(fullname, path=None, target=None):
                return _remap_spec(fn(fullname, path, target))
            return _wrapped_find_spec
        try:
            wrapped = _make_wrapped(orig_find_spec)
            if isinstance(finder, type):
                finder.find_spec = staticmethod(wrapped)
            else:
                finder.find_spec = wrapped
            finder._exo_wrapped = True
        except Exception:
            pass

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

def _bind_cwd_and_evict_stale_modules(cwd, prev_roots, mod_sigs, user_ns):
    os.chdir(cwd)
    real_cwd = os.path.realpath(os.getcwd())
    os.environ["EXO_ACTOR_WS_ROOT"] = real_cwd
    _install_editable_redirect(_PRIMARY_REPO, real_cwd)

    head_entries = [p for p in (_SHIM_DIR, real_cwd) if p]
    new_roots = tuple(os.path.realpath(p) for p in head_entries)
    kept_sys = [
        p for p in sys.path
        if p and os.path.realpath(p) not in prev_roots and os.path.realpath(p) not in new_roots
    ]
    sys.path[:] = [*head_entries, *kept_sys]
    raw_pp = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    kept_pp = [
        p for p in raw_pp
        if os.path.realpath(p) not in prev_roots and os.path.realpath(p) not in new_roots
    ]
    os.environ["PYTHONPATH"] = os.pathsep.join([*head_entries, *kept_pp])

    # Evict workspace modules whose on-disk file changed (or switched root) across Edit/Rewind/rebase.
    evicted = set()
    for mod_name, mod in list(sys.modules.items()):
        if mod_name in ("__main__", "builtins", "sys", "sitecustomize") or mod is None:
            continue
        mod_file = getattr(mod, "__file__", None)
        if not isinstance(mod_file, str) or not mod_file:
            continue
        in_ws = _is_under_root(mod_file, real_cwd) or _is_under_root(mod_file, _PRIMARY_REPO)
        if not in_ws:
            continue
        cur_sig = _file_sig(mod_file)
        prev_entry = mod_sigs.get(mod_name)
        switched_away = _PRIMARY_REPO != real_cwd and _is_under_root(mod_file, _PRIMARY_REPO)
        if cur_sig is None or switched_away or (prev_entry is not None and prev_entry != (os.path.realpath(mod_file), cur_sig)):
            evicted.add(mod_name)

    if evicted:
        # Also evict parent/child package entries sharing the evicted package prefix so package __init__ & submodules stay consistent.
        roots_evicted = {m.split(".")[0] for m in evicted}
        for mod_name, mod in list(sys.modules.items()):
            if mod_name.split(".")[0] in roots_evicted:
                mod_file = getattr(mod, "__file__", None)
                if mod_file is None or _is_under_root(mod_file, real_cwd) or _is_under_root(mod_file, _PRIMARY_REPO):
                    evicted.add(mod_name)
        for mod_name in evicted:
            sys.modules.pop(mod_name, None)
            mod_sigs.pop(mod_name, None)
        sys.path_importer_cache.clear()
        importlib.invalidate_caches()
        for var_k, var_v in list(user_ns.items()):
            bound_mod = getattr(var_v, "__name__", None)
            if isinstance(var_v, type(sys)) and bound_mod in evicted:
                try:
                    user_ns[var_k] = importlib.import_module(bound_mod)
                except Exception:
                    pass
    else:
        importlib.invalidate_caches()
    return new_roots

def _record_workspace_module_sigs(real_cwd, mod_sigs):
    for mod_name, mod in list(sys.modules.items()):
        if mod_name in ("__main__", "builtins", "sys", "sitecustomize") or mod is None:
            continue
        mod_file = getattr(mod, "__file__", None)
        if not isinstance(mod_file, str) or not mod_file:
            continue
        if _is_under_root(mod_file, real_cwd) or _is_under_root(mod_file, _PRIMARY_REPO):
            sig = _file_sig(mod_file)
            if sig is not None:
                mod_sigs[mod_name] = (os.path.realpath(mod_file), sig)

ns = {"__name__": "__main__"}
active_roots = ()
loaded_mod_sigs = {}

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
            active_roots = _bind_cwd_and_evict_stale_modules(
                target_cwd, active_roots, loaded_mod_sigs, ns
            )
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
            try:
                _record_workspace_module_sigs(os.path.realpath(os.getcwd()), loaded_mod_sigs)
            except Exception:
                pass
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

fn build_python_path_env(shim_dir: Option<&Path>, ws_dir: &Path) -> String {
    let mut parts = Vec::with_capacity(3);
    if let Some(shim) = shim_dir {
        parts.push(shim.display().to_string());
    }
    parts.push(ws_dir.display().to_string());
    if let Ok(existing) = std::env::var("PYTHONPATH") {
        let trimmed = existing.trim();
        if !trimmed.is_empty() {
            parts.push(trimmed.to_string());
        }
    }
    parts.join(":")
}

fn ensure_actor_py_shim_and_tmp(
    primary_repo_canon: &Path,
    actor_id: &ActorId,
) -> (Option<PathBuf>, Option<PathBuf>) {
    let ctl = exo_control_root_for_repo(primary_repo_canon);
    let slug = actor_id.to_workspace_slug();
    let shim_dir = ctl.join("py_shim").join(&slug);
    let tmp_dir = ctl.join("tmp").join(&slug);
    let shim_ready = std::fs::create_dir_all(&shim_dir)
        .and_then(|()| std::fs::write(shim_dir.join("sitecustomize.py"), PEP660_SITECUSTOMIZE_PY))
        .is_ok()
        .then_some(shim_dir);
    let tmp_ready = std::fs::create_dir_all(&tmp_dir).is_ok().then_some(tmp_dir);
    (shim_ready, tmp_ready)
}

fn spawn_persistent_python_session(
    ws_canon: &Path,
    primary_repo_canon: Option<&Path>,
    actor_id: &ActorId,
    actor_cwd: &Path,
    bins_dir: Option<&Path>,
) -> Result<PersistentPythonSession, GuestOpReply> {
    let repo_canon = primary_repo_canon.unwrap_or(ws_canon);
    let mut nm_entries = Vec::new();
    let actor_nm_bin = actor_cwd.join("node_modules").join(".bin");
    if actor_nm_bin.is_dir() {
        nm_entries.push(actor_nm_bin.display().to_string());
    }
    let ws_nm_bin = ws_canon.join("node_modules").join(".bin");
    if ws_nm_bin.is_dir() && ws_nm_bin != actor_nm_bin {
        nm_entries.push(ws_nm_bin.display().to_string());
    }
    let repo_nm_bin = repo_canon.join("node_modules").join(".bin");
    if repo_nm_bin.is_dir() && repo_nm_bin != actor_nm_bin && repo_nm_bin != ws_nm_bin {
        nm_entries.push(repo_nm_bin.display().to_string());
    }
    let nm_prepend = (!nm_entries.is_empty()).then(|| nm_entries.join(":"));
    let effective_path = build_augmented_path(bins_dir, nm_prepend.as_deref(), None);
    let py_bin = resolve_program_in_effective_path("python3", bins_dir, &effective_path);

    let (shim_dir, tmp_dir) = ensure_actor_py_shim_and_tmp(repo_canon, actor_id);
    let spill_dir = infer_actor_spill_dir(ws_canon, Some(repo_canon));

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
        .env("PYTHONSAFEPATH", "1")
        .env("EXO_PRIMARY_REPO_ROOT", repo_canon)
        .env("EXO_ACTOR_WS_ROOT", actor_cwd)
        .env("PYTHONPATH", build_python_path_env(shim_dir.as_deref(), actor_cwd))
        .env("PATH", effective_path);
    if let Some(ref shim) = shim_dir {
        cmd.env("EXO_PY_SHIM_DIR", shim);
    }
    if let Some(ref td) = tmp_dir {
        cmd.env("TMPDIR", td);
    }
    if let Some(ref sd) = spill_dir {
        let _ = std::fs::create_dir_all(sd);
        cmd.env("EXO_SPILL_DIR", sd);
    }

    let mut child = cmd.spawn().map_err(|err| {
        user_fs_io_error_reply("spawn_python_repl", Some(py_bin.display().to_string()), &err)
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

fn resolve_actor_cwd(
    ws_canon: &Path,
    primary_repo_canon: Option<&Path>,
    raw_cwd: &str,
) -> Result<PathBuf, ModelVisibleToolError> {
    let trimmed = raw_cwd.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || Path::new(trimmed) == ws_canon
        || (trimmed == "/app" && ws_canon.ends_with("app"))
    {
        return Ok(ws_canon.to_path_buf());
    }
    if Path::new(trimmed).is_absolute() {
        if trimmed.contains('\0')
            || Path::new(trimmed)
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return Err(ModelVisibleToolError::InvalidPath(
                RelPathError::TraversalOrNul {
                    raw: trimmed.to_string(),
                },
            ));
        }
        let canon = Path::new(trimmed)
            .canonicalize()
            .map_err(|_| ModelVisibleToolError::PathNotFound {
                path: trimmed.to_string(),
            })?;
        let repo_canon = primary_repo_canon.unwrap_or(ws_canon);
        let ctl_ws = exo_control_root_for_repo(repo_canon).join("ws");
        let in_ctl_ws = ctl_ws
            .canonicalize()
            .is_ok_and(|ctl_c| canon.starts_with(&ctl_c));
        if !canon.starts_with(ws_canon) && !in_ctl_ws {
            return Err(ModelVisibleToolError::OutsideWorkspaceLease {
                path: trimmed.to_string(),
            });
        }
        return Ok(canon);
    }
    let rel = WorkspaceRelPath::new(trimmed)?;
    resolve_existing_in_workspace_with_repo(ws_canon, primary_repo_canon, &rel)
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
        primary_repo_canon: Option<&Path>,
        bins_dir: Option<&Path>,
        seq: Option<u64>,
        registry: Option<&Arc<Mutex<ActiveRunRegistry>>>,
        req: GuestPythonReplRequest,
    ) -> GuestOpReply {
        if req.reset_session && req.source.trim().is_empty() {
            let removed = lock_unpoisoned(&self.by_actor).remove(&req.actor_id);
            if let Some(slot) = removed {
                if let Some(mut old) = lock_unpoisoned(&slot).take() {
                    old.kill_and_reap();
                }
            }
            return GuestOpReply::PythonDone(PythonReplOutput {
                exit_code: Some(0),
                timed_out: false,
                stdout: String::new(),
                stderr: String::new(),
                duration_ms: 0,
            });
        }

        let actor_cwd = match resolve_actor_cwd(ws_canon, primary_repo_canon, &req.cwd) {
            Ok(p) => p,
            Err(model_err) => return GuestOpReply::ModelError(model_err),
        };

        let slot = self.slot_for_actor(&req.actor_id);
        let mut sess_opt = lock_unpoisoned(&slot);

        if req.reset_session {
            if let Some(mut old) = sess_opt.take() {
                old.kill_and_reap();
            }
        }

        if sess_opt.as_mut().is_some_and(|s| !s.is_alive()) {
            if let Some(mut dead) = sess_opt.take() {
                dead.kill_and_reap();
            }
        }

        if sess_opt.is_none() {
            match spawn_persistent_python_session(
                ws_canon,
                primary_repo_canon,
                &req.actor_id,
                &actor_cwd,
                bins_dir,
            ) {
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
