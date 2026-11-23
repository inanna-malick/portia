//! Persistent `docker exec -i <cid> /opt/exo/bin/portia-exo-guest` host client with
//! `Arc<tokio::sync::Mutex<ChildStdin>>` write serialization, `8 KiB` `stderr` ring isolation,
//! and `nix::sys::signal::killpg` process-group reaping (`ADR-09`).

use super::guest_protocol::{GuestExecPort, GuestOp, GuestOpReply};
use crate::error::HarnessInternalError;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use tokio::process::{Child, ChildStdin};

/// Bounded `8 KiB` ring buffer isolating guest `stderr` diagnostics from binary `stdout` frames.
pub const GUEST_STDERR_RING_CAPACITY_BYTES: usize = 8 * 1024;

/// Drop-guard that dispatches `GuestOp::Cancel` / `SIGKILL` process-group cleanup if an in-flight
/// `exec_guest_op` future is dropped before its reply arrives (`ADR-09`).
#[derive(Debug)]
pub struct PendingRequestCancelGuard {
    seq: u64,
    armed: bool,
    cancel_tx: Option<tokio::sync::mpsc::UnboundedSender<u64>>,
}

impl PendingRequestCancelGuard {
    #[must_use]
    pub const fn new(
        seq: u64,
        cancel_tx: Option<tokio::sync::mpsc::UnboundedSender<u64>>,
    ) -> Self {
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
    next_seq: AtomicU64,
    stdin: Arc<tokio::sync::Mutex<ChildStdin>>,
    stderr_ring: Arc<Mutex<VecDeque<u8>>>,
    _child: tokio::sync::Mutex<Child>,
}

impl ContainerGuestClient {
    /// Spawn `docker exec -i <container_id> <guest_bin_path>` and complete `GuestOp::Handshake`.
    pub async fn connect_docker_exec(
        _container_id: impl Into<String>,
        _workspace_root: impl Into<PathBuf>,
        _guest_bin_path: &Path,
    ) -> Result<Self, HarnessInternalError> {
        todo!("@scaffold: Station 3")
    }

    /// Spawn a local `portia-exo-guest` child process directly (used by integration tests).
    pub async fn spawn_local_guest_process(
        _guest_bin_path: &Path,
        _workspace_root: impl Into<PathBuf>,
    ) -> Result<Self, HarnessInternalError> {
        todo!("@scaffold: Station 3")
    }

    #[must_use]
    pub fn container_id(&self) -> &str {
        &self.container_id
    }

    #[must_use]
    pub fn recent_stderr_lossy(&self) -> String {
        let guard = match self.stderr_ring.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let bytes: Vec<u8> = guard.iter().copied().collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    #[must_use]
    pub fn stdin_handle(&self) -> &Arc<tokio::sync::Mutex<ChildStdin>> {
        &self.stdin
    }

    #[must_use]
    pub fn allocate_seq(&self) -> u64 {
        self.next_seq
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    pub async fn shutdown(&self) -> Result<(), HarnessInternalError> {
        todo!("@scaffold: Station 3")
    }
}

impl GuestExecPort for ContainerGuestClient {
    fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    async fn exec_guest_op(&self, _op: GuestOp) -> Result<GuestOpReply, HarnessInternalError> {
        todo!("@scaffold: Station 3")
    }
}
