//! Parametric colocated `jj` workspace sandbox (`JjSandbox<P: GuestExecPort>`) over tracked
//! paths (`ADR-02`, `ADR-04`, `ADR-07`).

use super::guest_protocol::GuestExecPort;
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::types::{ActorId, CheckpointId, NonEmptyVec, TurnId, WorkspaceLease};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Deterministic digest of tracked/non-ignored `jj` workspace files relative to `base_rev` (`ADR-07`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TrackedTreeDigest {
    pub jj_change_id: String,
    pub jj_commit_id: String,
    pub jj_op_id: String,
    pub non_empty_vs_base: bool,
    pub diff_sha256: String,
}

/// Verified checkpoint entry stored in [`JjSandbox`]'s turn ledger.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SealedCheckpoint {
    pub id: CheckpointId,
    pub message: String,
    pub tree_digest: TrackedTreeDigest,
}

/// Parametric colocated `jj` repository controller over any [`GuestExecPort`] (`ADR-07`, `ADR-09`).
#[derive(Debug)]
pub struct JjSandbox<P: GuestExecPort> {
    port: P,
    base_git_rev: String,
    lease: WorkspaceLease,
    checkpoints: BTreeMap<TurnId, SealedCheckpoint>,
}

impl<P: GuestExecPort> JjSandbox<P> {
    /// Initialize or attach a colocated `jj git init --colocate` repo at `port.workspace_root()`
    /// and seed `.git/info/exclude` with [`super::TRACKED_GIT_EXCLUDE_PATTERNS`] (`ADR-07`).
    pub async fn init_or_attach(
        _port: P,
        _lease: WorkspaceLease,
    ) -> Result<Self, HarnessInternalError> {
        todo!("@scaffold: Station 3")
    }

    #[must_use]
    pub fn port(&self) -> &P {
        &self.port
    }

    #[must_use]
    pub fn into_port(self) -> P {
        self.port
    }

    #[must_use]
    pub fn base_git_rev(&self) -> &str {
        &self.base_git_rev
    }

    #[must_use]
    pub fn lease(&self) -> &WorkspaceLease {
        &self.lease
    }

    #[must_use]
    pub fn checkpoints(&self) -> &BTreeMap<TurnId, SealedCheckpoint> {
        &self.checkpoints
    }

    /// Snapshot working-copy changes and compute the tracked-only [`TrackedTreeDigest`] (`ADR-07`).
    pub async fn tracked_tree_digest(&self) -> Result<TrackedTreeDigest, HarnessInternalError> {
        todo!("@scaffold: Station 3")
    }

    /// Record an unsealed per-turn `jj` snapshot (`TurnId` -> `op_id` / `change_id`).
    pub async fn snapshot_checkpoint(
        &mut self,
        _turn_id: TurnId,
    ) -> Result<CheckpointId, HarnessInternalError> {
        todo!("@scaffold: Station 3")
    }

    /// Run `verify_cmd`; if exit code == `0`, seal a named `jj` checkpoint for `turn_id`.
    pub async fn seal_checkpoint(
        &mut self,
        _turn_id: TurnId,
        _message: &str,
        _verify_cmd: &NonEmptyVec<String>,
    ) -> Result<Result<SealedCheckpoint, ModelVisibleToolError>, HarnessInternalError> {
        todo!("@scaffold: Station 3")
    }

    /// Restore the workspace to the sealed checkpoint at `to_turn`.
    pub async fn rewind_workspace(
        &mut self,
        _to_turn: TurnId,
    ) -> Result<Result<SealedCheckpoint, ModelVisibleToolError>, HarnessInternalError> {
        todo!("@scaffold: Station 3")
    }

    /// Restore the repository directly to a recorded `jj` operation ID.
    pub async fn rewind_to_op(&mut self, _jj_op_id: &str) -> Result<(), HarnessInternalError> {
        todo!("@scaffold: Station 3")
    }

    /// Create or switch to an isolated workspace for `actor_id` (`ActorId::to_jj_bookmark` /
    /// `ActorId::to_workspace_slug`, `ADR-02`).
    pub async fn checkout_workspace(
        &mut self,
        _actor_id: &ActorId,
    ) -> Result<String, HarnessInternalError> {
        todo!("@scaffold: Station 3")
    }

    /// Extract a clean unified `git` patch of all tracked modifications against `base_git_rev`,
    /// including uncommitted working-copy `@` edits on timeout (`ADR-04`).
    pub async fn extract_git_patch_against_base(&self) -> Result<String, HarnessInternalError> {
        todo!("@scaffold: Station 3")
    }
}
