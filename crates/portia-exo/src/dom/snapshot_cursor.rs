//! Exact unchanged-prefix `TurnBoundarySnapshot` cursor and suffix span coalescer (`ADR-08`, `0` I/O).

use super::{ContextNode, ContextTree};
use crate::error::HarnessInternalError;
use portia_core::exo::{ReplaySuffixSpan, SnapshotId};
use portia_core::hylo::{CollapsibleExt, RoseFrame};
use portia_core::{CartridgeBank, PenOwner};
use serde::{Deserialize, Serialize};

/// Exact snapshot rollback + coalesced suffix replay plan passed to `WorkerRequest::ReplayFromSnapshot` (`ADR-08`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotReplayPlan {
    pub snapshot_id: SnapshotId,
    pub prefix_unchanged_tokens: usize,
    pub suffix_spans: Vec<ReplaySuffixSpan>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct LinearizedDom {
    /// Non-empty atomic `(bank, pen, token_ids)` spans in pre-order DFS.
    pub segments: Vec<ReplaySuffixSpan>,
    /// Recorded `(segment_boundary_index, SnapshotId)` pairs (`0 <= idx <= segments.len()`).
    pub checkpoints: Vec<(usize, SnapshotId)>,
}

impl LinearizedDom {
    fn push_segment(&mut self, bank: CartridgeBank, pen: PenOwner, tokens: &[u32]) {
        if !tokens.is_empty() {
            self.segments.push(ReplaySuffixSpan {
                bank,
                pen,
                token_ids: tokens.to_vec(),
            });
        }
    }

    fn append(&mut self, other: Self) {
        let base = self.segments.len();
        self.segments.extend(other.segments);
        for (idx, snap) in other.checkpoints {
            self.checkpoints.push((base + idx, snap));
        }
    }
}

/// Coalesce adjacent `(CartridgeBank, PenOwner)` spans into minimal `ReplaySuffixSpan` runs.
#[must_use]
pub(crate) fn coalesce_replay_spans(spans: &[ReplaySuffixSpan]) -> Vec<ReplaySuffixSpan> {
    let mut out: Vec<ReplaySuffixSpan> = Vec::new();
    for span in spans {
        if span.token_ids.is_empty() {
            continue;
        }
        if let Some(last) = out.last_mut() {
            if last.bank == span.bank && last.pen == span.pen {
                last.token_ids.extend_from_slice(&span.token_ids);
                continue;
            }
        }
        out.push(span.clone());
    }
    out
}

/// Collapse `tree` via `collapse_frames` into atomic token segments and boundary snapshot markers.
#[must_use]
pub(crate) fn linearize_dom_tree(tree: &ContextTree) -> LinearizedDom {
    tree.collapse_frames(|RoseFrame { label, children }| {
        let mut cur = LinearizedDom::default();
        match label {
            ContextNode::RootSession => {}
            ContextNode::Tombstone(stub) => {
                if let Some(pre) = stub.pre_node_snapshot {
                    cur.checkpoints.push((cur.segments.len(), pre));
                }
                if let Some(post) = stub.post_node_snapshot {
                    cur.checkpoints.push((cur.segments.len(), post));
                }
            }
            ContextNode::Byte0System { tokens, bank, .. } => {
                cur.push_segment(bank, bank.default_pen_owner(), tokens.as_slice());
            }
            ContextNode::UserGoal {
                tokens,
                bank,
                post_goal_snapshot,
                ..
            } => {
                cur.push_segment(bank, bank.default_pen_owner(), tokens.as_slice());
                if let Some(snap) = post_goal_snapshot {
                    cur.checkpoints.push((cur.segments.len(), snap));
                }
            }
            ContextNode::TurnRecord(rec) => {
                if let Some(pre) = rec.pre_turn_snapshot {
                    cur.checkpoints.push((cur.segments.len(), pre));
                }
                cur.push_segment(rec.action_bank, rec.action_pen, rec.action_tokens.as_slice());
                cur.push_segment(
                    rec.obs_bank,
                    rec.obs_bank.default_pen_owner(),
                    rec.obs_tokens.as_slice(),
                );
                if let Some(post) = rec.post_turn_snapshot {
                    cur.checkpoints.push((cur.segments.len(), post));
                }
            }
            ContextNode::FoldedSection {
                tokens,
                post_node_snapshot,
                ..
            }
            | ContextNode::PinnedFileExcerpt {
                tokens,
                post_node_snapshot,
                ..
            } => {
                cur.push_segment(
                    CartridgeBank::Base,
                    PenOwner::HarnessPen,
                    tokens.as_slice(),
                );
                if let Some(post) = post_node_snapshot {
                    cur.checkpoints.push((cur.segments.len(), post));
                }
            }
            ContextNode::MutationReceipt(stub) => {
                if let Some(pre) = stub.pre_node_snapshot {
                    cur.checkpoints.push((cur.segments.len(), pre));
                }
                cur.push_segment(
                    CartridgeBank::Base,
                    PenOwner::HarnessPen,
                    stub.pre_encoded_tokens.as_slice(),
                );
                if let Some(post) = stub.post_node_snapshot {
                    cur.checkpoints.push((cur.segments.len(), post));
                }
            }
        }
        for child in children {
            cur.append(child);
        }
        cur
    })
}

/// Locate the deepest unchanged node-aligned [`SnapshotId`] shared between `before_tree` and
/// `after_tree` and coalesce the compacted suffix into `(CartridgeBank, PenOwner, Vec<u32>)` spans.
pub fn compute_snapshot_replay_plan(
    before_tree: &ContextTree,
    after_tree: &ContextTree,
) -> Result<SnapshotReplayPlan, HarnessInternalError> {
    let before = linearize_dom_tree(before_tree);
    let after = linearize_dom_tree(after_tree);

    let lcp_len = before
        .segments
        .iter()
        .zip(after.segments.iter())
        .take_while(|(a, b)| a == b)
        .count();

    let mut chosen: Option<(usize, SnapshotId)> = None;
    for (idx, snap) in &before.checkpoints {
        if *idx > lcp_len {
            continue;
        }
        let conflict_in_after = after
            .checkpoints
            .iter()
            .filter(|(after_idx, _)| after_idx == idx)
            .any(|(_, after_snap)| after_snap != snap)
            && !after
                .checkpoints
                .iter()
                .any(|(after_idx, after_snap)| after_idx == idx && after_snap == snap);
        if conflict_in_after {
            continue;
        }
        if chosen
            .as_ref()
            .is_none_or(|(best_idx, _)| *idx >= *best_idx)
        {
            chosen = Some((*idx, snap.clone()));
        }
    }

    let (best_idx, snapshot_id) = chosen.ok_or_else(|| {
        HarnessInternalError::InvalidStateTransition {
            detail: "no unchanged-prefix SnapshotId available between before_tree and after_tree"
                .to_string(),
        }
    })?;

    let prefix_unchanged_tokens = after.segments[..best_idx]
        .iter()
        .map(|s| s.token_ids.len())
        .sum();
    let suffix_spans = coalesce_replay_spans(&after.segments[best_idx..]);

    Ok(SnapshotReplayPlan {
        snapshot_id,
        prefix_unchanged_tokens,
        suffix_spans,
    })
}

fn tree_has_unsnapshotted_tail(tree: &ContextTree) -> bool {
    let Some(last_child) = tree
        .children
        .iter()
        .rev()
        .find(|child| !matches!(child.label, ContextNode::RootSession))
    else {
        return false;
    };
    if !last_child.children.is_empty() {
        return tree_has_unsnapshotted_tail(last_child);
    }
    match &last_child.label {
        ContextNode::TurnRecord(rec) => rec.post_turn_snapshot.is_none(),
        ContextNode::UserGoal {
            post_goal_snapshot, ..
        } => post_goal_snapshot.is_none(),
        ContextNode::FoldedSection {
            post_node_snapshot, ..
        }
        | ContextNode::PinnedFileExcerpt {
            post_node_snapshot, ..
        } => post_node_snapshot.is_none(),
        ContextNode::MutationReceipt(stub) => stub.post_node_snapshot.is_none(),
        ContextNode::Tombstone(stub) => stub.post_node_snapshot.is_none(),
        ContextNode::RootSession | ContextNode::Byte0System { .. } => false,
    }
}

/// Compute a pending snapshot rollback + suffix replay plan when `tree` has un-snapshotted
/// suffix spans or an unacknowledged pure-tail rollback (`force_pure_tail_rollback`).
#[must_use]
pub(crate) fn pending_snapshot_replay_plan(
    tree: &ContextTree,
    force_pure_tail_rollback: bool,
) -> Option<SnapshotReplayPlan> {
    let lin = linearize_dom_tree(tree);
    let (best_idx, snapshot_id) = lin
        .checkpoints
        .into_iter()
        .max_by_key(|(idx, _)| *idx)?;
    let has_suffix = best_idx < lin.segments.len();
    if !has_suffix && !force_pure_tail_rollback && !tree_has_unsnapshotted_tail(tree) {
        return None;
    }
    let prefix_unchanged_tokens = lin.segments[..best_idx]
        .iter()
        .map(|s| s.token_ids.len())
        .sum();
    let suffix_spans = coalesce_replay_spans(&lin.segments[best_idx..]);
    Some(SnapshotReplayPlan {
        snapshot_id,
        prefix_unchanged_tokens,
        suffix_spans,
    })
}

/// Compute a pending tail replay plan when `tree` has un-snapshotted suffix spans or a
/// pure-tail `Tombstone` after its deepest retained [`SnapshotId`].
#[must_use]
#[allow(dead_code)]
pub(crate) fn pending_tail_replay_plan(tree: &ContextTree) -> Option<SnapshotReplayPlan> {
    pending_snapshot_replay_plan(tree, false)
}

/// Stamp `post_replay_snapshot` onto the trailing node of `tree` once consumed so
/// `take_pending_snapshot_replay` is idempotent across `TurnRecord`, `FoldedSection`,
/// `PinnedFileExcerpt`, `MutationReceipt`, `Tombstone`, and `UserGoal`.
pub(crate) fn stamp_tail_post_replay_snapshot(tree: &mut ContextTree, snap: SnapshotId) {
    if let Some(last_child) = tree
        .children
        .iter_mut()
        .rev()
        .find(|child| !matches!(child.label, ContextNode::RootSession))
    {
        if !last_child.children.is_empty() {
            stamp_tail_post_replay_snapshot(last_child, snap);
            return;
        }
        match &mut last_child.label {
            ContextNode::TurnRecord(rec) => {
                rec.post_turn_snapshot = Some(snap);
            }
            ContextNode::UserGoal {
                post_goal_snapshot, ..
            } => {
                *post_goal_snapshot = Some(snap);
            }
            ContextNode::FoldedSection {
                post_node_snapshot, ..
            }
            | ContextNode::PinnedFileExcerpt {
                post_node_snapshot, ..
            } => {
                *post_node_snapshot = Some(snap);
            }
            ContextNode::MutationReceipt(stub) => {
                stub.post_node_snapshot = Some(snap);
            }
            ContextNode::Tombstone(stub) => {
                stub.post_node_snapshot = Some(snap);
            }
            ContextNode::RootSession | ContextNode::Byte0System { .. } => {}
        }
    }
}
