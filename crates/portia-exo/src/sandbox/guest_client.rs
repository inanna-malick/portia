//! Persistent `docker exec -i <cid> /opt/exo/bin/portia-exo-guest` host client with
//! `Arc<tokio::sync::Mutex<ChildStdin>>` write serialization, `8 KiB` `stderr` ring isolation,
//! and `nix::sys::signal::killpg` process-group reaping (`ADR-09`).

use super::guest_protocol::{
    GuestEnvelope, GuestExecPort, GuestOp, GuestOpReply, GuestReplyEnvelope,
    GUEST_PROTOCOL_VERSION,
};
use super::guest_wire::{read_guest_frame_async, write_guest_frame_async};
use crate::error::HarnessInternalError;
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;

/// Bounded `8 KiB` ring buffer isolating guest `stderr` diagnostics from binary `stdout` frames.
pub const GUEST_STDERR_RING_CAPACITY_BYTES: usize = 8 * 1024;

type ReplySender = oneshot::Sender<Result<GuestOpReply, HarnessInternalError>>;

#[derive(Debug, Default)]
struct PendingReplyTable {
    waiters: BTreeMap<u64, ReplySender>,
    closed_reason: Option<String>,
}

fn lock_unpoisoned<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn format_stderr_ring(stderr_ring: &Mutex<VecDeque<u8>>) -> String {
    let guard = lock_unpoisoned(stderr_ring);
    let bytes: Vec<u8> = guard.iter().copied().collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Drop-guard that dispatches `GuestOp::Cancel` / `SIGKILL` process-group cleanup if an in-flight
/// `exec_guest_op` future is dropped before its reply arrives (`ADR-09`).
#[derive(Debug)]
pub struct PendingRequestCancelGuard {
    seq: u64,
    armed: bool,
    cancel_tx: Option<mpsc::UnboundedSender<u64>>,
}

impl PendingRequestCancelGuard {
    #[must_use]
    pub const fn new(seq: u64, cancel_tx: Option<mpsc::UnboundedSender<u64>>) -> Self {
        Self {
            seq,
            armed: true,
            cancel_tx,
        }
    }

    #[must_use]
    pub const fn seq(&self) -> u64 {
        self.seq
    }

    #[must_use]
    pub const fn is_armed(&self) -> bool {
        self.armed
    }

    pub fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PendingRequestCancelGuard {
    fn drop(&mut self) {
        if self.armed {
            if let Some(tx) = &self.cancel_tx {
                let _ = tx.send(self.seq);
            }
        }
    }
}

/// Host-side client attached to `portia-exo-guest` over persistent length-prefixed stdio (`ADR-09`).
#[derive(Debug)]
pub struct ContainerGuestClient {
    container_id: String,
    workspace_root: PathBuf,
    next_seq: Arc<AtomicU64>,
    stdin: Arc<tokio::sync::Mutex<ChildStdin>>,
    stderr_ring: Arc<Mutex<VecDeque<u8>>>,
    pending: Arc<Mutex<PendingReplyTable>>,
    cancel_tx: mpsc::UnboundedSender<u64>,
    _reader_task: JoinHandle<()>,
    _stderr_task: JoinHandle<()>,
    _cancel_task: JoinHandle<()>,
    _child: tokio::sync::Mutex<Child>,
}

impl ContainerGuestClient {
    async fn from_spawned_child(
        container_id: String,
        workspace_root: PathBuf,
        mut child: Child,
    ) -> Result<Self, HarnessInternalError> {
        let child_stdin = child.stdin.take().ok_or_else(|| {
            HarnessInternalError::GuestWireFrame {
                detail: "spawned portia-exo-guest missing piped stdin".to_string(),
            }
        })?;
        let child_stdout = child.stdout.take().ok_or_else(|| {
            HarnessInternalError::GuestWireFrame {
                detail: "spawned portia-exo-guest missing piped stdout".to_string(),
            }
        })?;
        let child_stderr = child.stderr.take().ok_or_else(|| {
            HarnessInternalError::GuestWireFrame {
                detail: "spawned portia-exo-guest missing piped stderr".to_string(),
            }
        })?;

        let stdin = Arc::new(tokio::sync::Mutex::new(child_stdin));
        let stderr_ring = Arc::new(Mutex::new(VecDeque::with_capacity(
            GUEST_STDERR_RING_CAPACITY_BYTES,
        )));
        let pending = Arc::new(Mutex::new(PendingReplyTable::default()));
        let next_seq = Arc::new(AtomicU64::new(1));

        let stderr_ring_writer = Arc::clone(&stderr_ring);
        let stderr_task = tokio::spawn(async move {
            let mut err_reader = child_stderr;
            let mut chunk = [0u8; 2048];
            loop {
                match err_reader.read(&mut chunk).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        let mut guard = lock_unpoisoned(&stderr_ring_writer);
                        for &b in &chunk[..n] {
                            if guard.len() >= GUEST_STDERR_RING_CAPACITY_BYTES {
                                let _ = guard.pop_front();
                            }
                            guard.push_back(b);
                        }
                    }
                }
            }
        });

        let pending_reader = Arc::clone(&pending);
        let stderr_ring_for_eof = Arc::clone(&stderr_ring);
        let reader_task = tokio::spawn(async move {
            let mut out_reader = BufReader::new(child_stdout);
            loop {
                match read_guest_frame_async::<_, GuestReplyEnvelope>(&mut out_reader).await {
                    Ok(Some(envelope)) => {
                        let tx_opt = lock_unpoisoned(&pending_reader)
                            .waiters
                            .remove(&envelope.seq);
                        if let Some(tx) = tx_opt {
                            let _ = tx.send(Ok(envelope.reply));
                        }
                    }
                    Ok(None) => {
                        let stderr_tail = format_stderr_ring(&stderr_ring_for_eof);
                        let reason = if stderr_tail.trim().is_empty() {
                            "portia-exo-guest closed stdout (EOF)".to_string()
                        } else {
                            format!(
                                "portia-exo-guest closed stdout (EOF); stderr: {}",
                                stderr_tail.trim()
                            )
                        };
                        let drained: Vec<ReplySender> = {
                            let mut guard = lock_unpoisoned(&pending_reader);
                            guard.closed_reason = Some(reason.clone());
                            std::mem::take(&mut guard.waiters).into_values().collect()
                        };
                        for tx in drained {
                            let _ = tx.send(Err(HarnessInternalError::GuestWireFrame {
                                detail: reason.clone(),
                            }));
                        }
                        break;
                    }
                    Err(err) => {
                        let stderr_tail = format_stderr_ring(&stderr_ring_for_eof);
                        let reason = if stderr_tail.trim().is_empty() {
                            format!("portia-exo-guest stdout frame error: {err}")
                        } else {
                            format!(
                                "portia-exo-guest stdout frame error: {err}; stderr: {}",
                                stderr_tail.trim()
                            )
                        };
                        let drained: Vec<ReplySender> = {
                            let mut guard = lock_unpoisoned(&pending_reader);
                            guard.closed_reason = Some(reason.clone());
                            std::mem::take(&mut guard.waiters).into_values().collect()
                        };
                        for tx in drained {
                            let _ = tx.send(Err(HarnessInternalError::GuestWireFrame {
                                detail: reason.clone(),
                            }));
                        }
                        break;
                    }
                }
            }
        });

        let (cancel_tx, mut cancel_rx) = mpsc::unbounded_channel::<u64>();
        let stdin_for_cancel = Arc::clone(&stdin);
        let pending_for_cancel = Arc::clone(&pending);
        let seq_for_cancel = Arc::clone(&next_seq);
        let cancel_task = tokio::spawn(async move {
            while let Some(target_seq) = cancel_rx.recv().await {
                let _ = lock_unpoisoned(&pending_for_cancel)
                    .waiters
                    .remove(&target_seq);
                let cancel_seq = seq_for_cancel.fetch_add(1, Ordering::Relaxed);
                let env = GuestEnvelope {
                    seq: cancel_seq,
                    op: GuestOp::Cancel { target_seq },
                };
                let mut stdin_guard = stdin_for_cancel.lock().await;
                let _ = write_guest_frame_async(&mut *stdin_guard, &env).await;
            }
        });

        let client = Self {
            container_id,
            workspace_root,
            next_seq,
            stdin,
            stderr_ring,
            pending,
            cancel_tx,
            _reader_task: reader_task,
            _stderr_task: stderr_task,
            _cancel_task: cancel_task,
            _child: tokio::sync::Mutex::new(child),
        };

        let hs = client
            .exec_guest_op(GuestOp::Handshake {
                expected_version: GUEST_PROTOCOL_VERSION,
            })
            .await?;
        match hs {
            GuestOpReply::Handshaken {
                protocol_version, ..
            } if protocol_version == GUEST_PROTOCOL_VERSION => Ok(client),
            GuestOpReply::Handshaken {
                protocol_version, ..
            } => Err(HarnessInternalError::GuestWireFrame {
                detail: format!(
                    "handshake version mismatch: expected {GUEST_PROTOCOL_VERSION}, got {protocol_version}"
                ),
            }),
            other @ (GuestOpReply::ReadDone { .. }
            | GuestOpReply::RgDone { .. }
            | GuestOpReply::EditDone { .. }
            | GuestOpReply::PythonDone(_)
            | GuestOpReply::CommandDone(_)
            | GuestOpReply::DirModesCaptured { .. }
            | GuestOpReply::DirModesRestored
            | GuestOpReply::Cancelled { .. }
            | GuestOpReply::ShuttingDown
            | GuestOpReply::ModelError(_)
            | GuestOpReply::OsError { .. }) => Err(HarnessInternalError::GuestWireFrame {
                detail: format!("unexpected handshake reply from portia-exo-guest: {other:?}"),
            }),
        }
    }

    /// Spawn `docker exec -i <container_id> <guest_bin_path>` and complete `GuestOp::Handshake`.
    pub async fn connect_docker_exec(
        container_id: impl Into<String>,
        workspace_root: impl Into<PathBuf>,
        guest_bin_path: &Path,
    ) -> Result<Self, HarnessInternalError> {
        let cid = container_id.into();
        let ws = workspace_root.into();
        let ws_str = ws.display().to_string();

        let mut cmd = Command::new("docker");
        cmd.args([
            "exec",
            "-i",
            "-w",
            &ws_str,
            "-e",
            "PATH=/opt/exo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            &cid,
        ])
        .arg(guest_bin_path)
        .arg("--workspace-root")
        .arg(&ws_str)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

        let child = cmd.spawn()?;
        Self::from_spawned_child(cid, ws, child).await
    }

    /// Spawn a local `portia-exo-guest` child process directly (used by integration tests).
    pub async fn spawn_local_guest_process(
        guest_bin_path: &Path,
        workspace_root: impl Into<PathBuf>,
    ) -> Result<Self, HarnessInternalError> {
        let ws = workspace_root.into();
        let ws_str = ws.display().to_string();

        let mut cmd = Command::new(guest_bin_path);
        cmd.arg("--workspace-root")
            .arg(&ws_str)
            .current_dir(&ws)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0)
            .kill_on_drop(true);

        let child = cmd.spawn()?;
        Self::from_spawned_child("local-process".to_string(), ws, child).await
    }

    #[must_use]
    pub fn container_id(&self) -> &str {
        &self.container_id
    }

    #[must_use]
    pub fn recent_stderr_lossy(&self) -> String {
        format_stderr_ring(&self.stderr_ring)
    }

    #[must_use]
    pub fn stdin_handle(&self) -> &Arc<tokio::sync::Mutex<ChildStdin>> {
        &self.stdin
    }

    #[must_use]
    pub fn allocate_seq(&self) -> u64 {
        self.next_seq.fetch_add(1, Ordering::Relaxed)
    }

    pub async fn shutdown(&self) -> Result<(), HarnessInternalError> {
        let _ = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            self.exec_guest_op(GuestOp::Shutdown),
        )
        .await;
        let mut child_guard = self._child.lock().await;
        let _ = tokio::time::timeout(std::time::Duration::from_millis(250), child_guard.wait()).await;
        let _ = child_guard.kill().await;
        Ok(())
    }
}

impl Drop for ContainerGuestClient {
    fn drop(&mut self) {
        self._reader_task.abort();
        self._stderr_task.abort();
        self._cancel_task.abort();
    }
}

impl GuestExecPort for ContainerGuestClient {
    fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    async fn exec_guest_op(&self, op: GuestOp) -> Result<GuestOpReply, HarnessInternalError> {
        let seq = self.allocate_seq();
        let (tx, rx) = oneshot::channel();
        {
            let mut guard = lock_unpoisoned(&self.pending);
            if let Some(reason) = &guard.closed_reason {
                return Err(HarnessInternalError::GuestWireFrame {
                    detail: reason.clone(),
                });
            }
            guard.waiters.insert(seq, tx);
        }

        let mut cancel_guard = PendingRequestCancelGuard::new(seq, Some(self.cancel_tx.clone()));
        let write_res = {
            let mut stdin_guard = self.stdin.lock().await;
            write_guest_frame_async(&mut *stdin_guard, &GuestEnvelope { seq, op }).await
        };
        if let Err(err) = write_res {
            cancel_guard.disarm();
            let _ = lock_unpoisoned(&self.pending).waiters.remove(&seq);
            return Err(err);
        }

        let reply_res = rx.await;
        cancel_guard.disarm();

        let reply = match reply_res {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => return Err(e),
            Err(_) => {
                let stderr_tail = self.recent_stderr_lossy();
                return Err(HarnessInternalError::GuestWireFrame {
                    detail: format!(
                        "portia-exo-guest reply channel dropped for seq {seq}; stderr: {}",
                        stderr_tail.trim()
                    ),
                });
            }
        };

        if let GuestOpReply::OsError {
            op,
            errno,
            path,
            message,
        } = reply
        {
            return Err(HarnessInternalError::GuestOs {
                op,
                errno,
                path,
                message,
            });
        }
        Ok(reply)
    }
}
