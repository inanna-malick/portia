//! Process-group `RunCommand` executor (`process_group(0)` + `killpg` `SIGKILL` reaper +
//! `.exo_spill_*` large-output spill files) and directory-mode snapshot/restore (`ADR-09`).

use super::{
    build_augmented_path, exo_control_root_for_repo, lock_unpoisoned,
    resolve_existing_in_workspace_with_repo, resolve_program_in_effective_path,
    split_display_lines, user_fs_io_error_reply,
};
use crate::error::ModelVisibleToolError;
use crate::sandbox::guest_protocol::{ExecOutput, GuestBashRequest, GuestOpReply};
use crate::types::WorkspaceRelPath;
use nix::sys::signal::{killpg, Signal};
use nix::unistd::Pid;
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{BufWriter, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

static SPILL_COUNTER: AtomicU64 = AtomicU64::new(1);

const POST_KILL_PIPE_JOIN_TIMEOUT: Duration = Duration::from_millis(200);
const MAX_UNSPILLED_IN_MEMORY_BYTES: usize = 16 * 1024 * 1024;
const MAX_SPILL_FILE_BYTES: usize = 256 * 1024 * 1024;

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
    pub(super) fn register_pgid(&mut self, req_seq: u64, pgid: i32) -> bool {
        if self.cancelled_seqs.contains(&req_seq) {
            let _ = killpg(Pid::from_raw(pgid), Signal::SIGKILL);
            return false;
        }
        let notify = Arc::new((
            Mutex::new(ChildWaitState {
                exited: false,
                exit_code: None,
                cancelled: false,
            }),
            Condvar::new(),
        ));
        self.by_seq.insert(req_seq, ActiveProcessEntry { pgid, notify });
        true
    }

    pub(super) fn unregister_seq(&mut self, req_seq: u64) -> bool {
        self.by_seq.remove(&req_seq);
        self.cancelled_seqs.remove(&req_seq)
    }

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

fn trim_incomplete_utf8_suffix(bytes: &[u8]) -> &[u8] {
    match std::str::from_utf8(bytes) {
        Ok(_) => bytes,
        Err(err) if err.error_len().is_none() => &bytes[..err.valid_up_to()],
        Err(_) => bytes,
    }
}

fn trim_incomplete_utf8_prefix(bytes: &[u8]) -> &[u8] {
    let mut start = 0usize;
    while start < bytes.len() && start < 3 && (bytes[start] & 0b1100_0000) == 0b1000_0000 {
        start += 1;
    }
    &bytes[start..]
}

struct StreamingPipeCapture {
    ws_canon: PathBuf,
    stream_label: &'static str,
    spill_limit_bytes: usize,
    total_bytes: usize,
    spilled: bool,
    inline_buf: Vec<u8>,
    head_buf: Vec<u8>,
    tail_ring: VecDeque<u8>,
    spill_writer: Option<BufWriter<std::fs::File>>,
    spilled_rel_path: Option<String>,
    disk_written: usize,
}

impl StreamingPipeCapture {
    fn new(ws_canon: PathBuf, stream_label: &'static str, spill_limit_bytes: usize) -> Self {
        Self {
            ws_canon,
            stream_label,
            spill_limit_bytes,
            total_bytes: 0,
            spilled: false,
            inline_buf: Vec::new(),
            head_buf: Vec::new(),
            tail_ring: VecDeque::new(),
            spill_writer: None,
            spilled_rel_path: None,
            disk_written: 0,
        }
    }

    fn half_window(&self) -> usize {
        (self.spill_limit_bytes / 2).max(64)
    }

    fn push_spilled_bytes(&mut self, chunk: &[u8]) {
        let half = self.half_window();
        let tail_cap = half + 4;
        if self.head_buf.len() < half + 4 {
            let need = (half + 4) - self.head_buf.len();
            let take = need.min(chunk.len());
            self.head_buf.extend_from_slice(&chunk[..take]);
        }
        if chunk.len() >= tail_cap {
            self.tail_ring.clear();
            self.tail_ring
                .extend(chunk[chunk.len() - tail_cap..].iter().copied());
        } else {
            let overflow = (self.tail_ring.len() + chunk.len()).saturating_sub(tail_cap);
            for _ in 0..overflow {
                let _ = self.tail_ring.pop_front();
            }
            self.tail_ring.extend(chunk.iter().copied());
        }
        if let Some(writer) = self.spill_writer.as_mut() {
            let budget = MAX_SPILL_FILE_BYTES.saturating_sub(self.disk_written);
            if budget > 0 {
                let to_write = &chunk[..chunk.len().min(budget)];
                if writer.write_all(to_write).is_ok() {
                    self.disk_written += to_write.len();
                } else {
                    self.spill_writer = None;
                    self.spilled_rel_path = None;
                }
            }
        }
        self.total_bytes = self.total_bytes.saturating_add(chunk.len());
    }

    fn ingest(&mut self, chunk: &[u8]) {
        if chunk.is_empty() {
            return;
        }
        if self.spill_limit_bytes == 0 {
            let room = MAX_UNSPILLED_IN_MEMORY_BYTES.saturating_sub(self.inline_buf.len());
            if room > 0 {
                let take = room.min(chunk.len());
                self.inline_buf.extend_from_slice(&chunk[..take]);
            }
            self.total_bytes = self.total_bytes.saturating_add(chunk.len());
            return;
        }
        if !self.spilled {
            if self.inline_buf.len().saturating_add(chunk.len()) <= self.spill_limit_bytes {
                self.inline_buf.extend_from_slice(chunk);
                self.total_bytes = self.inline_buf.len();
                return;
            }
            self.spilled = true;
            let id = SPILL_COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let rel_name = format!(".exo_spill_{pid}_{id}_{}.log", self.stream_label);
            let full_path = self.ws_canon.join(&rel_name);
            if let Ok(file) = std::fs::File::create(&full_path) {
                self.spill_writer = Some(BufWriter::new(file));
                self.spilled_rel_path = Some(rel_name);
            }
            let prior = std::mem::take(&mut self.inline_buf);
            self.total_bytes = 0;
            self.push_spilled_bytes(&prior);
        }
        self.push_spilled_bytes(chunk);
    }

    fn flush_spill(&mut self) {
        if let Some(writer) = self.spill_writer.as_mut() {
            if writer.flush().is_err() {
                self.spilled_rel_path = None;
            }
        }
        self.spill_writer = None;
    }

    fn finalize(&mut self) -> (String, Option<String>) {
        self.flush_spill();
        if !self.spilled {
            return (
                String::from_utf8_lossy(&self.inline_buf).into_owned(),
                None,
            );
        }
        let half = self.half_window();
        let head_raw = &self.head_buf[..half.min(self.head_buf.len())];
        let head_slice = if self.total_bytes > head_raw.len() {
            trim_incomplete_utf8_suffix(head_raw)
        } else {
            head_raw
        };

        let tail_vec: Vec<u8> = self.tail_ring.iter().copied().collect();
        let tail_raw = if tail_vec.len() > half {
            &tail_vec[tail_vec.len() - half..]
        } else {
            tail_vec.as_slice()
        };
        let tail_slice = if self.total_bytes > tail_raw.len() {
            trim_incomplete_utf8_prefix(tail_raw)
        } else {
            tail_raw
        };

        let head_str = String::from_utf8_lossy(head_slice);
        let tail_str = String::from_utf8_lossy(tail_slice);
        let omitted = self
            .total_bytes
            .saturating_sub(head_slice.len().saturating_add(tail_slice.len()));
        let spill_note = match &self.spilled_rel_path {
            Some(p) => format!("\n...[truncated {omitted} bytes; full output in {p}]...\n"),
            None => format!("\n...[truncated {omitted} bytes]...\n"),
        };
        let preview = format!("{head_str}{spill_note}{tail_str}");
        (preview, self.spilled_rel_path.take())
    }
}

fn spawn_pipe_reader<R: Read + Send + 'static>(
    pipe: Option<R>,
    ws_canon: PathBuf,
    stream_label: &'static str,
    spill_limit_bytes: usize,
) -> (Arc<Mutex<StreamingPipeCapture>>, mpsc::Receiver<()>) {
    let capture = Arc::new(Mutex::new(StreamingPipeCapture::new(
        ws_canon,
        stream_label,
        spill_limit_bytes,
    )));
    let capture_thread = Arc::clone(&capture);
    let (done_tx, done_rx) = mpsc::sync_channel(1);
    std::thread::spawn(move || {
        if let Some(mut reader) = pipe {
            let mut chunk = [0u8; 8192];
            loop {
                match reader.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        lock_unpoisoned(&capture_thread).ingest(&chunk[..n]);
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
            lock_unpoisoned(&capture_thread).flush_spill();
        }
        let _ = done_tx.send(());
    });
    (capture, done_rx)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn exec_run_command_op(
    ws_canon: &Path,
    primary_repo_canon: Option<&Path>,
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
            let repo_c = primary_repo_canon.unwrap_or(ws_canon);
            let ctl_ws = exo_control_root_for_repo(repo_c).join("ws");
            match p.canonicalize() {
                Ok(c)
                    if c.starts_with(ws_canon)
                        || c.starts_with(repo_c)
                        || ctl_ws.canonicalize().is_ok_and(|ctl_c| c.starts_with(&ctl_c)) =>
                {
                    c
                }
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
            match resolve_existing_in_workspace_with_repo(ws_canon, primary_repo_canon, &rel) {
                Ok(p) => p,
                Err(e) => return GuestOpReply::ModelError(e),
            }
        }
    };

    let mut nm_prepend = Vec::new();
    let actor_nm_bin = resolved_cwd.join("node_modules").join(".bin");
    if actor_nm_bin.is_dir() {
        nm_prepend.push(actor_nm_bin.display().to_string());
    }
    let root_nm_bin = ws_canon.join("node_modules").join(".bin");
    if root_nm_bin.is_dir() && root_nm_bin != actor_nm_bin {
        nm_prepend.push(root_nm_bin.display().to_string());
    }
    if let Some(repo_c) = primary_repo_canon {
        let primary_nm_bin = repo_c.join("node_modules").join(".bin");
        if primary_nm_bin.is_dir()
            && primary_nm_bin != actor_nm_bin
            && primary_nm_bin != root_nm_bin
        {
            nm_prepend.push(primary_nm_bin.display().to_string());
        }
    }
    if let Some(wire_prepend) = env.get("EXO_PATH_PREPEND") {
        if !wire_prepend.trim().is_empty() {
            nm_prepend.push(wire_prepend.clone());
        }
    }
    let joined_prepend = (!nm_prepend.is_empty()).then(|| nm_prepend.join(":"));
    let effective_path = build_augmented_path(
        bins_dir,
        joined_prepend.as_deref(),
        env.get("PATH").map(String::as_str),
    );
    let resolved_prog = resolve_program_in_effective_path(&program, bins_dir, &effective_path);

    if let Some(tmpdir) = env.get("TMPDIR").map(String::as_str).filter(|s| !s.trim().is_empty()) {
        let _ = std::fs::create_dir_all(tmpdir);
    }

    let mut cmd = Command::new(&resolved_prog);
    cmd.args(&args)
        .current_dir(&resolved_cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0);

    for (k, v) in &env {
        if k == "PATH" || k == "EXO_PATH_PREPEND" {
            continue;
        }
        if k == "PYTHONPATH" {
            let merged_py = match std::env::var("PYTHONPATH") {
                Ok(guest_py) if !guest_py.trim().is_empty() && !v.trim().is_empty() => {
                    format!("{v}:{}", guest_py.trim())
                }
                Ok(guest_py) if !guest_py.trim().is_empty() => guest_py.trim().to_string(),
                _ => v.clone(),
            };
            cmd.env("PYTHONPATH", merged_py);
        } else {
            cmd.env(k, v);
        }
    }
    cmd.env("PATH", effective_path);

    let started = Instant::now();
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            return user_fs_io_error_reply(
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

    let (stdout_capture, stdout_done_rx) = spawn_pipe_reader(
        child_stdout,
        ws_canon.to_path_buf(),
        "stdout",
        spill_limit_bytes,
    );
    let (stderr_capture, stderr_done_rx) = spawn_pipe_reader(
        child_stderr,
        ws_canon.to_path_buf(),
        "stderr",
        spill_limit_bytes,
    );

    let notify_waiter = Arc::clone(&notify);
    let waiter_handle = std::thread::spawn(move || {
        let code = child.wait().ok().and_then(|status| status.code());
        let _ = killpg(Pid::from_raw(pgid), Signal::SIGKILL);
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
        let _ = killpg(Pid::from_raw(pgid), Signal::SIGKILL);
    }

    let _ = waiter_handle.join();
    let _ = stdout_done_rx.recv_timeout(POST_KILL_PIPE_JOIN_TIMEOUT);
    let _ = stderr_done_rx.recv_timeout(POST_KILL_PIPE_JOIN_TIMEOUT);

    if let (Some(req_seq), Some(reg)) = (seq, registry) {
        let mut guard = lock_unpoisoned(reg);
        guard.by_seq.remove(&req_seq);
        guard.cancelled_seqs.remove(&req_seq);
    }

    let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let final_state = *lock_unpoisoned(&notify.0);
    let (stdout, stdout_spilled_path) = lock_unpoisoned(&stdout_capture).finalize();
    let (stderr, stderr_spilled_path) = lock_unpoisoned(&stderr_capture).finalize();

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

const MAX_BASH_INLINE_BYTES: usize = 30 * 1024;

pub(super) fn exec_bash_command_op(
    ws_canon: &Path,
    primary_repo_canon: Option<&Path>,
    bins_dir: Option<&Path>,
    seq: Option<u64>,
    registry: Option<&Arc<Mutex<ActiveRunRegistry>>>,
    req: GuestBashRequest,
) -> GuestOpReply {
    let max_inline_lines = req.max_inline_lines.max(1);
    let edge_lines = req.preview_edge_lines.max(1);
    let turn_index = req.turn_index;
    let req_cwd = req.cwd.clone();
    let configured_spill_dir = req
        .env
        .get("EXO_SPILL_DIR")
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    let raw_reply = exec_run_command_op(
        ws_canon,
        primary_repo_canon,
        bins_dir,
        seq,
        registry,
        "sh".to_string(),
        vec!["-c".to_string(), req.cmd],
        req.cwd,
        req.env,
        req.timeout_ms,
        0,
    );

    let GuestOpReply::CommandDone(mut out) = raw_reply else {
        return raw_reply;
    };

    let stdout_lines = split_display_lines(out.stdout.as_bytes());
    let stderr_lines = split_display_lines(out.stderr.as_bytes());
    let total_lines = stdout_lines.len().saturating_add(stderr_lines.len());
    let total_bytes = out.stdout.len().saturating_add(out.stderr.len());
    let has_oversized_line = stdout_lines
        .iter()
        .chain(stderr_lines.iter())
        .any(|l| l.len() > super::MAX_SINGLE_READ_LINE_BYTES);

    if total_lines <= max_inline_lines && total_bytes <= MAX_BASH_INLINE_BYTES && !has_oversized_line
    {
        return GuestOpReply::CommandDone(out);
    }

    let spill_dir = if let Some(ext_spill) = configured_spill_dir {
        ext_spill
    } else {
        let base_spill_root = if req_cwd.trim().is_empty() || req_cwd.trim() == "." {
            ws_canon.to_path_buf()
        } else {
            ws_canon.join(req_cwd.trim())
        };
        base_spill_root.join(".exo_spill")
    };
    let _ = std::fs::create_dir_all(&spill_dir);
    let spill_path_str = format!(".exo_spill/cmd_t{turn_index}.log");
    let spill_path = spill_dir.join(format!("cmd_t{turn_index}.log"));
    let mut combined_full = String::with_capacity(total_bytes + 16);
    combined_full.push_str(&out.stdout);
    if !out.stderr.is_empty() {
        if !combined_full.is_empty() && !combined_full.ends_with('\n') {
            combined_full.push('\n');
        }
        combined_full.push_str(&out.stderr);
    }

    let wrote_spill = match tempfile::NamedTempFile::new_in(&spill_dir) {
        Ok(mut tmp) => tmp
            .write_all(combined_full.as_bytes())
            .and_then(|()| tmp.flush())
            .is_ok()
            && tmp.persist(&spill_path).is_ok(),
        Err(_) => std::fs::write(&spill_path, combined_full.as_bytes()).is_ok(),
    };

    let clip_line = |s: &str| -> String {
        if s.len() <= super::MAX_SINGLE_READ_LINE_BYTES {
            s.to_string()
        } else {
            let clipped = super::read_rg::truncate_utf8_prefix(s, super::MAX_SINGLE_READ_LINE_BYTES);
            format!(
                "{clipped}...[line truncated at {} of {} bytes]",
                clipped.len(),
                s.len()
            )
        }
    };

    let mut all_lines = stdout_lines;
    all_lines.extend(stderr_lines);
    let line_total = all_lines.len();

    let raw_preview = if line_total > edge_lines.saturating_mul(2) {
        let header = all_lines[..edge_lines]
            .iter()
            .map(|s| clip_line(s))
            .collect::<Vec<_>>()
            .join("\n");
        let tail = all_lines[line_total - edge_lines..]
            .iter()
            .map(|s| clip_line(s))
            .collect::<Vec<_>>()
            .join("\n");
        let omitted = line_total - edge_lines * 2;
        if wrote_spill {
            format!(
                "{header}\n...[spilled {line_total} lines ({omitted} omitted) to {spill_path_str}]...\n{tail}\n"
            )
        } else {
            format!("{header}\n...[truncated {line_total} lines ({omitted} omitted)]...\n{tail}\n")
        }
    } else {
        let half_bytes = 14 * 1024;
        let raw_bytes = combined_full.as_bytes();
        let head_b = trim_incomplete_utf8_suffix(&raw_bytes[..half_bytes.min(raw_bytes.len())]);
        let tail_start = raw_bytes.len().saturating_sub(half_bytes);
        let tail_b = trim_incomplete_utf8_prefix(&raw_bytes[tail_start..]);
        let head_s = String::from_utf8_lossy(head_b);
        let tail_s = String::from_utf8_lossy(tail_b);
        if wrote_spill {
            format!("{head_s}\n...[spilled {total_bytes} bytes to {spill_path_str}]...\n{tail_s}")
        } else {
            format!("{head_s}\n...[truncated {total_bytes} bytes]...\n{tail_s}")
        }
    };
    let preview = super::ObservationBudgeter::budget_inline_text(
        &raw_preview,
        MAX_BASH_INLINE_BYTES,
        super::MAX_SINGLE_READ_LINE_BYTES,
    );

    out.stdout = preview;
    out.stderr = String::new();
    out.stdout_spilled_path = wrote_spill.then_some(spill_path_str);
    out.stderr_spilled_path = None;
    GuestOpReply::CommandDone(out)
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
    let rd = match std::fs::read_dir(current_dir) {
        Ok(r) => r,
        Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => return Ok(()),
        Err(err) => return Err(err),
    };
    for entry_res in rd {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => continue,
            Err(err) => return Err(err),
        };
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
        let canon = Path::new(trimmed).canonicalize().map_err(|err| {
            user_fs_io_error_reply("capture_dir_modes_root", Some(root.to_string()), &err)
        })?;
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
    resolve_existing_in_workspace_with_repo(ws_canon, None, &rel).map_err(GuestOpReply::ModelError)
}

pub(super) fn exec_capture_dir_modes(ws_canon: &Path, root: &str) -> GuestOpReply {
    let base = match resolve_dir_modes_root(ws_canon, root) {
        Ok(p) => p,
        Err(reply) => return reply,
    };
    let mut entries = Vec::new();
    if let Err(err) = collect_dir_modes_recursive(&base, &base, &mut entries) {
        return user_fs_io_error_reply("capture_dir_modes", Some(root.to_string()), &err);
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
        return GuestOpReply::ModelError(ModelVisibleToolError::ToolExecutionIo {
            op: "restore_dir_modes".to_string(),
            path: Some(root.to_string()),
            errno: None,
            detail: format!("unknown directory-mode digest {digest:?}"),
        });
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
                    return user_fs_io_error_reply("restore_dir_modes_chmod", Some(rel), &err);
                }
            }
        }
    }
    GuestOpReply::DirModesRestored
}
