//! Shared guest operation executor powering both static-musl `portia-exo-guest` and
//! host-side [`InProcessGuestPort`] (`ADR-09`).

use super::guest_protocol::{GuestExecPort, GuestOp, GuestOpReply};
use crate::error::HarnessInternalError;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Execute a single [`GuestOp`] rooted at `workspace_root`.
#[must_use]
pub fn execute_guest_op(_workspace_root: &Path, _op: GuestOp) -> GuestOpReply {
    todo!("@scaffold: Station 3")
}

/// Blocking stdio loop invoked by `src/bin/portia_exo_guest.rs` inside task containers (`ADR-09`).
#[must_use]
pub fn run_guest_stdio_main() -> ExitCode {
    todo!("@scaffold: Station 3")
}

/// Zero-Docker in-process [`GuestExecPort`] calling [`execute_guest_op`] directly against a host
/// directory (`tempfile::TempDir`) for `< 1s` `cargo test` execution (`ADR-09`).
#[derive(Debug, Clone)]
pub struct InProcessGuestPort {
    workspace_root: PathBuf,
    static_bins_dir: Option<PathBuf>,
}

impl InProcessGuestPort {
    #[must_use]
    pub fn new(workspace_root: impl Into<PathBuf>) -> Self {
        Self {
            workspace_root: workspace_root.into(),
            static_bins_dir: None,
        }
    }

    #[must_use]
    pub fn with_bins_dir(mut self, bins_dir: impl Into<PathBuf>) -> Self {
        self.static_bins_dir = Some(bins_dir.into());
        self
    }

    #[must_use]
    pub fn bins_dir(&self) -> Option<&Path> {
        self.static_bins_dir.as_deref()
    }

    pub fn exec_sync(&self, _op: GuestOp) -> Result<GuestOpReply, HarnessInternalError> {
        todo!("@scaffold: Station 3")
    }
}

impl GuestExecPort for InProcessGuestPort {
    fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    async fn exec_guest_op(&self, op: GuestOp) -> Result<GuestOpReply, HarnessInternalError> {
        self.exec_sync(op)
    }
}
