//! Process-group `RunCommand` executor (`process_group(0)` + `killpg` `SIGKILL` reaper +
//! `.exo_spill_*` large-output spill files, `ADR-09`).

use super::{
    build_augmented_path, exo_control_root_for_repo, lock_unpoisoned,
    resolve_existing_in_workspace_with_repo, resolve_program_in_effective_path,
    split_display_lines, user_fs_io_error_reply,
};
use crate::error::GuestToolError;
use crate::sandbox::guest_protocol::{ExecOutput, GuestBashRequest, GuestOpReply};
use crate::types::WorkspaceRelPath;
use nix::sys::signal::{killpg, Signal};
use nix::unistd::Pid;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{self, Read, Write};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

static SPILL_COUNTER: AtomicU64 = AtomicU64::new(1);

const POST_KILL_PIPE_JOIN_TIMEOUT: Duration = Duration::from_millis(200);
const MAX_UNSPILLED_IN_MEMORY_BYTES: usize = 16 * 1024 * 1024;
const MAX_SPILL_FILE_BYTES: usize = 256 * 1024 * 1024;

mod log;
mod test_output;

pub(super) enum CommandOutput<'a> {
    Run(usize),
    Bash(&'a GuestBashRequest),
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

    pub(super) fn is_cancelled(&self, req_seq: u64) -> bool {
        self.cancelled_seqs.contains(&req_seq)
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
    evidence: test_output::StreamEvidence,
    ws_canon: PathBuf,
    stream_label: &'static str,
    spill_limit_bytes: usize,
    disk_quota: usize,
    total_bytes: usize,
    spilled: bool,
    inline_buf: Vec<u8>,
    head_buf: Vec<u8>,
    tail_ring: VecDeque<u8>,
    spool: Option<tempfile::NamedTempFile>,
}

impl StreamingPipeCapture {
    fn new(
        ws_canon: PathBuf,
        stream_label: &'static str,
        spill_limit_bytes: usize,
        runner: Option<crate::sandbox::VerifiedCheckKind>,
    ) -> Self {
        Self {
            evidence: test_output::StreamEvidence::new(runner, &ws_canon),
            ws_canon,
            stream_label,
            spill_limit_bytes,
            disk_quota: MAX_SPILL_FILE_BYTES,
            total_bytes: 0,
            spilled: false,
            inline_buf: Vec::new(),
            head_buf: Vec::new(),
            tail_ring: VecDeque::new(),
            spool: None,
        }
    }

    fn half_window(&self) -> usize {
        if self.spill_limit_bytes == 0 {
            BASH_EDGE_BYTES
        } else {
            (self.spill_limit_bytes / 2).max(64)
        }
    }

    fn bash_head(&self) -> &[u8] {
        let bytes = if self.spilled {
            &self.head_buf
        } else {
            &self.inline_buf
        };
        &bytes[..BASH_EDGE_BYTES.min(bytes.len())]
    }

    fn bash_tail(&self) -> Cow<'_, [u8]> {
        if self.spilled {
            Cow::Owned(
                self.tail_ring
                    .iter()
                    .skip(self.tail_ring.len().saturating_sub(BASH_EDGE_BYTES))
                    .copied()
                    .collect(),
            )
        } else {
            Cow::Borrowed(&self.inline_buf[self.inline_buf.len().saturating_sub(BASH_EDGE_BYTES)..])
        }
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
        if chunk.len() > self.disk_quota.saturating_sub(self.total_bytes) || self
            .spool
            .as_mut()
            .is_some_and(|file| file.write_all(chunk).is_err())
        {
            self.spool = None;
        }
        self.total_bytes = self.total_bytes.saturating_add(chunk.len());
    }

    fn ingest(&mut self, chunk: &[u8]) {
        if chunk.is_empty() {
            return;
        }
        let limit = if self.spill_limit_bytes == 0 {
            MAX_UNSPILLED_IN_MEMORY_BYTES
        } else {
            self.spill_limit_bytes
        }.min(self.disk_quota);
        if !self.spilled {
            if self.inline_buf.len().saturating_add(chunk.len()) <= limit {
                self.inline_buf.extend_from_slice(chunk);
                self.total_bytes = self.inline_buf.len();
                return;
            }
            self.spilled = true;
            self.spool = tempfile::Builder::new()
                .prefix(".exo_capture_")
                .tempfile_in(&self.ws_canon)
                .ok();
            let prior = std::mem::take(&mut self.inline_buf);
            self.evidence.ingest(&prior);
            self.total_bytes = 0;
            self.push_spilled_bytes(&prior);
            if self.spill_limit_bytes == 0 {
                self.inline_buf = prior;
                let room = limit - self.inline_buf.len();
                self.inline_buf.extend_from_slice(&chunk[..room]);
            }
        }
        self.evidence.ingest(chunk);
        self.push_spilled_bytes(chunk);
    }

    fn may_have_diagnostic(&self) -> bool {
        self.spilled || std::str::from_utf8(&self.inline_buf).map_or(true, |text| {
            text.contains("test") || text.contains(" in ") || text.contains("%]")
        })
    }

    fn finish_evidence(&mut self) {
        if !self.spilled {
            self.evidence.ingest(&self.inline_buf);
        }
        self.evidence.finish_record();
    }

    fn reader(&self) -> io::Result<Box<dyn Read + '_>> {
        if !self.spilled {
            return Ok(Box::new(self.inline_buf.as_slice()));
        }
        let file = self
            .spool
            .as_ref()
            .ok_or_else(|| io::Error::other("incomplete command output capture"))?;
        Ok(Box::new(file.reopen()?))
    }

    fn finalize(&mut self, eof: bool) -> (String, Option<String>) {
        if !self.spilled || self.spill_limit_bytes == 0 {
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
        let spilled_rel_path = self.spool.take().filter(|_| eof).and_then(|file| {
            let id = SPILL_COUNTER.fetch_add(1, Ordering::Relaxed);
            let name = format!(
                ".exo_spill_{}_{id}_{}.log",
                std::process::id(),
                self.stream_label
            );
            file.persist_noclobber(self.ws_canon.join(&name)).ok()?;
            Some(name)
        });
        let spill_note = match &spilled_rel_path {
            Some(p) => format!("\n...[truncated {omitted} bytes; full output in {p}]...\n"),
            None => format!("\n...[truncated {omitted} bytes]...\n"),
        };
        let preview = format!("{head_str}{spill_note}{tail_str}");
        (preview, spilled_rel_path)
    }
}

fn spawn_pipe_reader<R: Read + Send + 'static>(
    pipe: Option<R>,
    ws_canon: PathBuf,
    stream_label: &'static str,
    spill_limit_bytes: usize,
    runner: Option<crate::sandbox::VerifiedCheckKind>,
) -> (Arc<Mutex<StreamingPipeCapture>>, mpsc::Receiver<()>) {
    let capture = Arc::new(Mutex::new(StreamingPipeCapture::new(
        ws_canon,
        stream_label,
        spill_limit_bytes,
        runner,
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
                    Err(_) => return,
                }
            }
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
    output: CommandOutput<'_>,
) -> GuestOpReply {
    let spill_limit_bytes = match output {
        CommandOutput::Run(limit) => limit,
        CommandOutput::Bash(_) => 0,
    };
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
                        GuestToolError::OutsideWorkspaceLease {
                            path: trimmed.to_string(),
                        },
                    );
                }
            }
        } else {
            let rel = match WorkspaceRelPath::new(trimmed) {
                Ok(r) => r,
                Err(e) => return GuestOpReply::ModelError(GuestToolError::InvalidPath(e)),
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

    let raw_merged_bash = env
        .get("PORTIA_RAW_MERGED_BASH")
        .is_some_and(|v| v == "1");
    let merged_pipe = if raw_merged_bash {
        match nix::unistd::pipe() {
            Ok((r_fd, w_fd)) => match w_fd.try_clone() {
                Ok(w_err) => Some((r_fd, w_fd, w_err)),
                Err(_) => None,
            },
            Err(_) => None,
        }
    } else {
        None
    };

    let mut cmd = Command::new(&resolved_prog);
    cmd.args(&args)
        .current_dir(&resolved_cwd)
        .stdin(Stdio::null())
        .process_group(0);
    let merged_reader = if let Some((r_fd, w_out, w_err)) = merged_pipe {
        cmd.stdout(Stdio::from(w_out)).stderr(Stdio::from(w_err));
        Some(std::fs::File::from(r_fd))
    } else {
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        None
    };

    for (k, v) in &env {
        if k == "PATH" || k == "EXO_PATH_PREPEND" || k == "PORTIA_RAW_MERGED_BASH" {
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
    // Drop `cmd` right after `spawn()` so cloned pipe writer fds close in the parent process.
    let child_res = cmd.spawn();
    drop(cmd);
    let mut child = match child_res {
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
    let runner = crate::sandbox::VerifiedCheckKind::from_command(&program, &args, None);

    let (stdout_capture, stdout_done_rx) = if let Some(m_reader) = merged_reader {
        spawn_pipe_reader(
            Some(m_reader),
            ws_canon.to_path_buf(),
            "stdout",
            spill_limit_bytes,
            runner,
        )
    } else {
        spawn_pipe_reader(
            child_stdout,
            ws_canon.to_path_buf(),
            "stdout",
            spill_limit_bytes,
            runner,
        )
    };
    let (stderr_capture, stderr_done_rx) = spawn_pipe_reader(
        child_stderr,
        ws_canon.to_path_buf(),
        "stderr",
        spill_limit_bytes,
        runner,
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
    let stdout_complete = stdout_done_rx
        .recv_timeout(POST_KILL_PIPE_JOIN_TIMEOUT)
        .is_ok();
    let stderr_complete = stderr_done_rx
        .recv_timeout(POST_KILL_PIPE_JOIN_TIMEOUT)
        .is_ok();

    if let (Some(req_seq), Some(reg)) = (seq, registry) {
        let mut guard = lock_unpoisoned(reg);
        guard.by_seq.remove(&req_seq);
        guard.cancelled_seqs.remove(&req_seq);
    }

    let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let final_state = *lock_unpoisoned(&notify.0);
    let mut stdout_capture = lock_unpoisoned(&stdout_capture);
    let mut stderr_capture = lock_unpoisoned(&stderr_capture);
    let complete = !timed_out && !final_state.cancelled && stdout_complete && stderr_complete;
    let execution_evidence = if complete {
        if runner.is_some() || stdout_capture.may_have_diagnostic() || stderr_capture.may_have_diagnostic() {
            stdout_capture.finish_evidence();
            stderr_capture.finish_evidence();
        }
        match (
            stdout_capture.evidence.executed(),
            stderr_capture.evidence.executed(),
        ) {
            (Some(true), _) | (_, Some(true)) => Some(true),
            (Some(false), Some(false)) => Some(false),
            _ => None,
        }
    } else {
        runner.map(|_| false)
    };
    let distilled = if !raw_merged_bash
        && complete
        && stdout_capture
            .total_bytes
            .saturating_add(stderr_capture.total_bytes)
            > 1600
    {
        test_output::distill(
            ws_canon,
            primary_repo_canon,
            &mut stdout_capture,
            &stderr_capture,
        )
    } else {
        None
    };
    let mut out = ExecOutput {
        distilled: distilled.is_some(),
        capture_incomplete: !stdout_complete || !stderr_complete
            || (stdout_capture.spilled && stdout_capture.spool.is_none())
            || (stderr_capture.spilled && stderr_capture.spool.is_none()),
        execution_evidence,
        exit_code: if timed_out || final_state.cancelled {
            None
        } else {
            final_state.exit_code
        },
        timed_out,
        stdout: String::new(),
        stderr: String::new(),
        stdout_spilled_path: None,
        stderr_spilled_path: None,
        duration_ms,
    };
    if let Some((preview, saved)) = distilled {
        out.stdout = preview;
        out.stdout_spilled_path = saved.then(|| ExecOutput::TEST_LOG.into());
    } else if raw_merged_bash {
        (out.stdout, out.stdout_spilled_path) = stdout_capture.finalize(stdout_complete);
        (out.stderr, out.stderr_spilled_path) = stderr_capture.finalize(stderr_complete);
    } else if let CommandOutput::Bash(req) = output {
        return render_bash(ws_canon, req, out, &stdout_capture, &stderr_capture);
    } else {
        (out.stdout, out.stdout_spilled_path) = stdout_capture.finalize(stdout_complete);
        (out.stderr, out.stderr_spilled_path) = stderr_capture.finalize(stderr_complete);
        out.capture_incomplete |= (stdout_capture.spilled && out.stdout_spilled_path.is_none())
            || (stderr_capture.spilled && out.stderr_spilled_path.is_none());
    }
    GuestOpReply::CommandDone(out)
}

const MAX_BASH_INLINE_BYTES: usize = 30 * 1024;
const BASH_EDGE_BYTES: usize = 14 * 1024;

pub(super) fn exec_bash_command_op(
    ws_canon: &Path,
    primary_repo_canon: Option<&Path>,
    bins_dir: Option<&Path>,
    seq: Option<u64>,
    registry: Option<&Arc<Mutex<ActiveRunRegistry>>>,
    mut req: GuestBashRequest,
) -> GuestOpReply {
    exec_run_command_op(
        ws_canon,
        primary_repo_canon,
        bins_dir,
        seq,
        registry,
        "sh".to_owned(),
        vec!["-c".to_owned(), std::mem::take(&mut req.cmd)],
        req.cwd.clone(),
        req.env.clone(),
        req.timeout_ms,
        CommandOutput::Bash(&req),
    )
}

fn render_bash(
    ws_canon: &Path,
    req: &GuestBashRequest,
    mut out: ExecOutput,
    stdout: &StreamingPipeCapture,
    stderr: &StreamingPipeCapture,
) -> GuestOpReply {
    let max_inline_lines = req.max_inline_lines.max(1);
    let edge_lines = req.preview_edge_lines.max(1);
    let turn_index = req.turn_index;
    let req_cwd = req.cwd.trim();
    let configured_spill_dir = req
        .env
        .get("EXO_SPILL_DIR")
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    let sampled = stdout.spilled || stderr.spilled;
    let (stdout_lines, stderr_lines) = if sampled {
        (Vec::new(), Vec::new())
    } else {
        out.stdout = String::from_utf8_lossy(&stdout.inline_buf).into_owned();
        out.stderr = String::from_utf8_lossy(&stderr.inline_buf).into_owned();
        (
            split_display_lines(out.stdout.as_bytes()),
            split_display_lines(out.stderr.as_bytes()),
        )
    };
    let total_lines = stdout_lines.len().saturating_add(stderr_lines.len());
    let total_bytes = stdout.total_bytes.saturating_add(stderr.total_bytes);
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
        let base_spill_root = if req_cwd.is_empty() || req_cwd == "." {
            ws_canon.to_path_buf()
        } else {
            ws_canon.join(req_cwd)
        };
        base_spill_root.join(".exo_spill")
    };
    let _ = std::fs::create_dir_all(&spill_dir);
    let spill_path_str = format!(".exo_spill/cmd_t{turn_index}.log");
    let spill_path = spill_dir.join(format!("cmd_t{turn_index}.log"));
    let stdout_tail = stdout.bash_tail();
    let separate_streams =
        !stdout_tail.is_empty() && !stdout_tail.ends_with(b"\n") && stderr.total_bytes != 0;

    let write_spill = || -> io::Result<()> {
        let mut tmp = tempfile::NamedTempFile::new_in(&spill_dir)?;
        io::copy(&mut stdout.reader()?, &mut tmp)?;
        if stderr.total_bytes != 0 && separate_streams {
            tmp.write_all(b"\n")?;
        }
        io::copy(&mut stderr.reader()?, &mut tmp)?;
        tmp.flush()?;
        tmp.persist(&spill_path)?;
        Ok(())
    };
    let wrote_spill = !out.capture_incomplete && write_spill().is_ok();

    let clip_line = |line: &str, tail: bool| -> String {
        let limit = super::MAX_SINGLE_READ_LINE_BYTES;
        if line.len() <= limit {
            return line.to_string();
        }
        let marker = "...[line truncated]...";
        let room = limit - marker.len();
        if tail {
            format!(
                "{marker}{}",
                super::ObservationBudgeter::truncate_utf8_suffix(line, room)
            )
        } else {
            format!(
                "{}{marker}",
                super::read_rg::truncate_utf8_prefix(line, room)
            )
        }
    };

    let mut all_lines = stdout_lines;
    all_lines.extend(stderr_lines);
    let line_total = all_lines.len();

    let raw_preview = if !sampled && line_total > edge_lines.saturating_mul(2) {
        let header = all_lines[..edge_lines]
            .iter()
            .map(|line| clip_line(line, false))
            .collect::<Vec<_>>()
            .join("\n");
        let tail = all_lines[line_total - edge_lines..]
            .iter()
            .map(|line| clip_line(line, true))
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
        let sep = if separate_streams {
            b"\n".as_slice()
        } else {
            b""
        };
        let head = [stdout.bash_head(), sep, stderr.bash_head()].concat();
        let tail = [&*stdout_tail, sep, &stderr.bash_tail()].concat();
        let head_s = String::from_utf8_lossy(trim_incomplete_utf8_suffix(
            &head[..BASH_EDGE_BYTES.min(head.len())],
        ));
        let tail_s = String::from_utf8_lossy(trim_incomplete_utf8_prefix(
            &tail[tail.len().saturating_sub(BASH_EDGE_BYTES)..],
        ));
        let tail_s = tail_s
            .split('\n')
            .map(|line| clip_line(line, true))
            .collect::<Vec<_>>()
            .join("\n");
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn midstream_evidence_survives_missing_spools_on_both_pipes() {
        let ws = tempfile::tempdir().unwrap();
        let runner = Some(crate::sandbox::VerifiedCheckKind::CargoTest);
        let missing = ws.path().join("no-spool-directory");
        let mut stdout = StreamingPipeCapture::new(missing.clone(), "stdout", 128, runner);
        let mut stderr = StreamingPipeCapture::new(missing, "stderr", 128, runner);
        stdout.ingest(&[b'x'; 20_480]);
        stdout.ingest(b"\ntest result: ok. 1 passed; 0 failed;\r");
        stdout.ingest(b"\n");
        stdout.ingest(&[b'z'; 20_480]);
        stderr.ingest(&[b'y'; 20_480]);
        assert!(stdout.reader().is_err() && stderr.reader().is_err());
        stdout.evidence.finish_record();
        stderr.evidence.finish_record();
        assert_eq!(stdout.evidence.executed(), Some(true));
        assert_eq!(stderr.evidence.executed(), Some(false));
        let (diagnostic, saved) =
            test_output::distill(ws.path(), None, &mut stdout, &stderr).unwrap();
        assert!(!saved && diagnostic.contains("1 passed") && !diagnostic.contains("last_cmd.log"));
        assert!(!stdout.finalize(true).0.contains("1 passed"));
    }

    #[test]
    fn stream_quota_bounds_live_spool_and_keeps_draining_without_a_full_log() {
        let workspace = tempfile::tempdir().unwrap();
        for inline_limit in [0, 128] {
            let mut capture =
                StreamingPipeCapture::new(workspace.path().into(), "stdout", inline_limit, None);
            capture.disk_quota = 2048;
            let mut bytes = [b'.'; 2048];
            let banner = b"==== test session starts ====\n1 passed in 0.01s\n";
            bytes[..banner.len()].copy_from_slice(banner);
            capture.ingest(&bytes);
            if inline_limit > 0 {
                assert_eq!(capture.spool.as_ref().unwrap().as_file().metadata().unwrap().len(), 2048);
            }
            for _ in 0..4 {
                capture.ingest(&bytes);
                assert!(capture.reader().is_err());
                assert!(workspace.path().read_dir().unwrap().next().is_none());
            }
            assert_eq!(capture.total_bytes, 10_240);
            let empty =
                StreamingPipeCapture::new(workspace.path().into(), "stderr", inline_limit, None);
            let (_, saved) =
                test_output::distill(workspace.path(), None, &mut capture, &empty).unwrap();
            assert!(!saved);
            assert!(!workspace.path().join(ExecOutput::TEST_LOG).exists());
            let (preview, path) = capture.finalize(true);
            assert!(path.is_none());
            assert!(!preview.contains("full output in"));
        }
    }
}
