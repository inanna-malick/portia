//! Process-group `RunCommand` executor (`process_group(0)` + `killpg` `SIGKILL` reaper +
//! `.exo_spill_*` large-output spill files) and directory-mode snapshot/restore (`ADR-09`).

use super::{
    build_augmented_path, lock_unpoisoned, os_error_reply, resolve_existing_in_workspace,
    resolve_tool_binary,
};
use crate::error::ModelVisibleToolError;
use crate::sandbox::guest_protocol::{ExecOutput, GuestOpReply};
use crate::types::WorkspaceRelPath;
use nix::sys::signal::{killpg, Signal};
use nix::unistd::Pid;
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

static SPILL_COUNTER: AtomicU64 = AtomicU64::new(1);

type DirModeEntryList = Vec<(String, u32)>;
type DirModeSnapshotTable = BTreeMap<String, DirModeEntryList>;

fn dir_mode_store() -> &'static Mutex<DirModeSnapshotTable> {
    static STORE: OnceLock<Mutex<DirModeSnapshotTable>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

#[derive(Debug)]
struct ActiveProcessEntry {
    pgid: i32,
    notify: Arc<(Mutex<ChildWaitState>, Condvar)>,
}

#[derive(Debug, Clone, Copy)]
struct ChildWaitState {
    exited: bool,
    exit_code: Option<i32>,
    cancelled: bool,
}

#[derive(Debug, Default)]
pub(super) struct ActiveRunRegistry {
    by_seq: BTreeMap<u64, ActiveProcessEntry>,
    cancelled_seqs: BTreeSet<u64>,
}

impl ActiveRunRegistry {
    pub(super) fn cancel_seq(&mut self, target_seq: u64) {
        self.cancelled_seqs.insert(target_seq);
        if let Some(entry) = self.by_seq.get(&target_seq) {
            let _ = killpg(Pid::from_raw(entry.pgid), Signal::SIGKILL);
            let mut st = lock_unpoisoned(&entry.notify.0);
            st.cancelled = true;
            entry.notify.1.notify_all();
        }
    }

    pub(super) fn kill_all(&mut self) {
        for entry in self.by_seq.values() {
            let _ = killpg(Pid::from_raw(entry.pgid), Signal::SIGKILL);
            let mut st = lock_unpoisoned(&entry.notify.0);
            st.cancelled = true;
            entry.notify.1.notify_all();
        }
        self.by_seq.clear();
    }
}

fn format_or_spill_stream(
    ws_canon: &Path,
    stream_label: &str,
    raw: &[u8],
    spill_limit_bytes: usize,
) -> (String, Option<String>) {
    let full_text = String::from_utf8_lossy(raw);
    if spill_limit_bytes == 0 || raw.len() <= spill_limit_bytes {
        return (full_text.into_owned(), None);
    }
    let id = SPILL_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let rel_name = format!(".exo_spill_{pid}_{id}_{stream_label}.log");
    let full_path = ws_canon.join(&rel_name);
    let spilled_path = if std::fs::write(&full_path, raw).is_ok() {
        Some(rel_name)
    } else {
        None
    };

    let half = (spill_limit_bytes / 2).max(64);
    let text_bytes = full_text.as_bytes();
    let mut head_end = half.min(text_bytes.len());
    while head_end > 0 && !full_text.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let mut tail_start = text_bytes.len().saturating_sub(half);
    while tail_start < text_bytes.len() && !full_text.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    let omitted = text_bytes
        .len()
        .saturating_sub(head_end + (text_bytes.len() - tail_start));
    let spill_note = match &spilled_path {
        Some(p) => format!("\n...[truncated {omitted} bytes; full output in {p}]...\n"),
        None => format!("\n...[truncated {omitted} bytes]...\n"),
    };
    let preview = format!(
        "{}{spill_note}{}",
        &full_text[..head_end],
        &full_text[tail_start..]
    );
    (preview, spilled_path)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn exec_run_command_op(
    ws_canon: &Path,
    bins_dir: Option<&Path>,
    seq: Option<u64>,
    registry: Option<&Arc<Mutex<ActiveRunRegistry>>>,
    program: String,
    args: Vec<String>,
    cwd: String,
    env: BTreeMap<String, String>,
    timeout_ms: u64,
    spill_limit_bytes: usize,
) -> GuestOpReply {
    let resolved_cwd = {
        let trimmed = cwd.trim();
        if trimmed.is_empty()
            || trimmed == "."
            || Path::new(trimmed) == ws_canon
            || (trimmed == "/app" && ws_canon.ends_with("app"))
        {
            ws_canon.to_path_buf()
        } else if Path::new(trimmed).is_absolute() {
            let p = Path::new(trimmed);
            match p.canonicalize() {
                Ok(c) if c.starts_with(ws_canon) => c,
                _ => {
                    return GuestOpReply::ModelError(
                        ModelVisibleToolError::OutsideWorkspaceLease {
                            path: trimmed.to_string(),
                        },
                    );
                }
            }
        } else {
            let rel = match WorkspaceRelPath::new(trimmed) {
                Ok(r) => r,
                Err(e) => return GuestOpReply::ModelError(ModelVisibleToolError::InvalidPath(e)),
            };
            match resolve_existing_in_workspace(ws_canon, &rel) {
                Ok(p) => p,
                Err(e) => return GuestOpReply::ModelError(e),
            }
        }
    };

    let resolved_prog = if !program.contains('/') {
        resolve_tool_binary(&program, bins_dir)
    } else {
        PathBuf::from(&program)
    };
    let effective_path = build_augmented_path(bins_dir, env.get("PATH").map(String::as_str));

    let mut cmd = Command::new(&resolved_prog);
    cmd.args(&args)
        .current_dir(&resolved_cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0);

    for (k, v) in &env {
        if k != "PATH" {
            cmd.env(k, v);
        }
    }
    cmd.env("PATH", effective_path);

    let started = Instant::now();
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            return os_error_reply(
                "spawn_command",
                Some(resolved_prog.display().to_string()),
                &err,
            );
        }
    };

    let Ok(pgid) = i32::try_from(child.id()) else {
        let _ = child.kill();
        let _ = child.wait();
        return GuestOpReply::OsError {
            op: Cow::Borrowed("spawn_command_pid"),
            errno: None,
            path: Some(resolved_prog.display().to_string()),
            message: "spawned child PID overflowed i32".to_string(),
        };
    };

    let notify = Arc::new((
        Mutex::new(ChildWaitState {
            exited: false,
            exit_code: None,
            cancelled: false,
        }),
        Condvar::new(),
    ));

    if let (Some(req_seq), Some(reg)) = (seq, registry) {
        let mut guard = lock_unpoisoned(reg);
        if guard.cancelled_seqs.contains(&req_seq) {
            let _ = killpg(Pid::from_raw(pgid), Signal::SIGKILL);
            let mut st = lock_unpoisoned(&notify.0);
            st.cancelled = true;
        } else {
            guard.by_seq.insert(
                req_seq,
                ActiveProcessEntry {
                    pgid,
                    notify: Arc::clone(&notify),
                },
            );
        }
    }

    let child_stdout = child.stdout.take();
    let child_stderr = child.stderr.take();

    let stdout_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut out) = child_stdout {
            let _ = out.read_to_end(&mut buf);
        }
        buf
    });
    let stderr_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut err) = child_stderr {
            let _ = err.read_to_end(&mut buf);
        }
        buf
    });

    let notify_waiter = Arc::clone(&notify);
    let waiter_handle = std::thread::spawn(move || {
        let code = child.wait().ok().and_then(|status| status.code());
        let mut st = lock_unpoisoned(&notify_waiter.0);
        st.exited = true;
        st.exit_code = code;
        notify_waiter.1.notify_all();
    });

    let effective_timeout = Duration::from_millis(timeout_ms.max(1));
    let deadline = started + effective_timeout;
    let mut timed_out = false;

    {
        let mut st = lock_unpoisoned(&notify.0);
        while !st.exited && !st.cancelled {
            let now = Instant::now();
            if now >= deadline {
                timed_out = true;
                break;
            }
            let remaining = deadline - now;
            let wait_res = notify.1.wait_timeout(st, remaining);
            st = match wait_res {
                Ok((g, timeout_res)) => {
                    if timeout_res.timed_out() && !g.exited && !g.cancelled {
                        timed_out = true;
                        g
                    } else {
                        g
                    }
                }
                Err(poisoned) => poisoned.into_inner().0,
            };
            if timed_out {
                break;
            }
        }
        if timed_out || st.cancelled {
            let _ = killpg(Pid::from_raw(pgid), Signal::SIGKILL);
        }
    }

    if let (Some(req_seq), Some(reg)) = (seq, registry) {
        let mut guard = lock_unpoisoned(reg);
        guard.by_seq.remove(&req_seq);
        guard.cancelled_seqs.remove(&req_seq);
    }

    let _ = waiter_handle.join();
    let raw_stdout = stdout_handle.join().unwrap_or_default();
    let raw_stderr = stderr_handle.join().unwrap_or_default();
    let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

    let final_state = *lock_unpoisoned(&notify.0);
    let (stdout, stdout_spilled_path) =
        format_or_spill_stream(ws_canon, "stdout", &raw_stdout, spill_limit_bytes);
    let (stderr, stderr_spilled_path) =
        format_or_spill_stream(ws_canon, "stderr", &raw_stderr, spill_limit_bytes);

    GuestOpReply::CommandDone(ExecOutput {
        exit_code: if timed_out || final_state.cancelled {
            None
        } else {
            final_state.exit_code
        },
        timed_out,
        stdout,
        stderr,
        stdout_spilled_path,
        stderr_spilled_path,
        duration_ms,
    })
}

fn collect_dir_modes_recursive(
    base_dir: &Path,
    current_dir: &Path,
    out: &mut DirModeEntryList,
) -> std::io::Result<()> {
    let meta = std::fs::symlink_metadata(current_dir)?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Ok(());
    }
    let rel = current_dir
        .strip_prefix(base_dir)
        .map(|p| {
            let s = p.to_string_lossy();
            if s.is_empty() {
                ".".to_string()
            } else {
                s.into_owned()
            }
        })
        .unwrap_or_else(|_| ".".to_string());
    out.push((rel, meta.permissions().mode() & 0o7777));

    let mut children = Vec::new();
    for entry_res in std::fs::read_dir(current_dir)? {
        let entry = entry_res?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if matches!(name.as_str(), ".git" | ".jj") {
            continue;
        }
        if entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false) {
            children.push(entry.path());
        }
    }
    children.sort();
    for child in children {
        collect_dir_modes_recursive(base_dir, &child, out)?;
    }
    Ok(())
}

fn resolve_dir_modes_root(ws_canon: &Path, root: &str) -> Result<PathBuf, GuestOpReply> {
    let trimmed = root.trim();
    if trimmed.is_empty() || trimmed == "." || Path::new(trimmed) == ws_canon {
        return Ok(ws_canon.to_path_buf());
    }
    if Path::new(trimmed).is_absolute() {
        let canon = Path::new(trimmed)
            .canonicalize()
            .map_err(|err| os_error_reply("capture_dir_modes_root", Some(root.to_string()), &err))?;
        if !canon.starts_with(ws_canon) {
            return Err(GuestOpReply::ModelError(
                ModelVisibleToolError::OutsideWorkspaceLease {
                    path: root.to_string(),
                },
            ));
        }
        return Ok(canon);
    }
    let rel = WorkspaceRelPath::new(trimmed)
        .map_err(|e| GuestOpReply::ModelError(ModelVisibleToolError::InvalidPath(e)))?;
    resolve_existing_in_workspace(ws_canon, &rel).map_err(GuestOpReply::ModelError)
}

pub(super) fn exec_capture_dir_modes(ws_canon: &Path, root: &str) -> GuestOpReply {
    let base = match resolve_dir_modes_root(ws_canon, root) {
        Ok(p) => p,
        Err(reply) => return reply,
    };
    let mut entries = Vec::new();
    if let Err(err) = collect_dir_modes_recursive(&base, &base, &mut entries) {
        return os_error_reply("capture_dir_modes", Some(root.to_string()), &err);
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut hasher = Sha256::new();
    for (rel, mode) in &entries {
        hasher.update(rel.as_bytes());
        hasher.update([0u8]);
        hasher.update(mode.to_be_bytes());
    }
    let digest = hex::encode(hasher.finalize());
    lock_unpoisoned(dir_mode_store()).insert(digest.clone(), entries);
    GuestOpReply::DirModesCaptured { digest }
}

pub(super) fn exec_restore_dir_modes(ws_canon: &Path, root: &str, digest: &str) -> GuestOpReply {
    let base = match resolve_dir_modes_root(ws_canon, root) {
        Ok(p) => p,
        Err(reply) => return reply,
    };
    let snapshot = lock_unpoisoned(dir_mode_store()).get(digest).cloned();
    let Some(entries) = snapshot else {
        return GuestOpReply::OsError {
            op: Cow::Borrowed("restore_dir_modes"),
            errno: None,
            path: Some(root.to_string()),
            message: format!("unknown directory-mode digest {digest:?}"),
        };
    };
    for (rel, mode) in entries {
        let dir_path = if rel == "." {
            base.clone()
        } else {
            base.join(&rel)
        };
        if let Ok(meta) = std::fs::symlink_metadata(&dir_path) {
            if meta.is_dir() && !meta.file_type().is_symlink() {
                let perms = std::fs::Permissions::from_mode(mode);
                if let Err(err) = std::fs::set_permissions(&dir_path, perms) {
                    return os_error_reply("restore_dir_modes_chmod", Some(rel), &err);
                }
            }
        }
    }
    GuestOpReply::DirModesRestored
}
