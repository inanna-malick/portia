//! Exact unchanged-prefix `TurnBoundarySnapshot` cursor and suffix span coalescer (`ADR-08`, `0` I/O).

use super::ContextTree;
use crate::error::HarnessInternalError;
use portia_core::exo::{ReplaySuffixSpan, SnapshotId};
use serde::{Deserialize, Serialize};

/// Exact snapshot rollback + coalesced suffix replay plan passed to `WorkerRequest::ReplayFromSnapshot` (`ADR-08`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotReplayPlan {
    pub snapshot_id: SnapshotId,
    pub prefix_unchanged_tokens: usize,
    pub suffix_spans: Vec<ReplaySuffixSpan>,
}

/// Locate the deepest unchanged node-aligned [`SnapshotId`] shared between `before_tree` and
/// `after_tree` and coalesce the compacted suffix into `(CartridgeBank, PenOwner, Vec<u32>)` spans.
pub fn compute_snapshot_replay_plan(
    _before_tree: &ContextTree,
    _after_tree: &ContextTree,
) -> Result<SnapshotReplayPlan, HarnessInternalError> {
    todo!("@scaffold: Station 2")
}
