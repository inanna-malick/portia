//! Exact unchanged-prefix `TurnBoundarySnapshot` cursor, `4`-token `ShortConv`-collared KV splice
//! planner (`Collar4SplicePlan`), and suffix span coalescer (`0` I/O).

use super::{ContextNode, ContextTree};
use crate::error::HarnessInternalError;
use portia_core::exo::{
    Collar4SpliceWireSpec, ExoRoleEnvelope, ExoSpliceRegime, ReplaySuffixSpan, SnapshotId,
    INKLING_COLLAR_TOKENS, TOK_END_MESSAGE,
};
use portia_core::hylo::{CollapsibleExt, RoseFrame};
use portia_core::relay::protocol::inkling_exo_isa::ExoDeflatedTurnInterventionSpec;
use portia_core::relay::{BankResolutionPolicy, PenSpanRecord};
use portia_core::{CartridgeBank, ExoRoleStance, PenOwner};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;

/// Compute the canonical 64-char lowercase hex SHA-256 over `prefix[0..prefix_unchanged_tokens)`
/// `(bank.wire_key(), token_id_u32)` pairs formatted as UTF-8 `"<bank_wire_key>\t<token_id>\n"`
/// (`b""` when `prefix_unchanged_tokens == 0`, matching Python `inkling_worker/engine.py` bit-for-bit).
#[must_use]
pub fn compute_spans_prefix_sha256(
    spans: &[ReplaySuffixSpan],
    prefix_unchanged_tokens: usize,
) -> String {
    let mut hasher = Sha256::new();
    let mut remaining = prefix_unchanged_tokens;
    let mut line_buf = String::with_capacity(48);
    'outer: for span in spans {
        if remaining == 0 {
            break;
        }
        let bank_key = span.bank.wire_key();
        for &tid in &span.token_ids {
            if remaining == 0 {
                break 'outer;
            }
            line_buf.clear();
            let _ = writeln!(&mut line_buf, "{bank_key}\t{tid}");
            hasher.update(line_buf.as_bytes());
            remaining -= 1;
        }
    }
    hex::encode(hasher.finalize())
}

/// Compute the canonical 64-char lowercase hex SHA-256 over the first `prefix_unchanged_tokens`
/// `(bank_resolution.resolve(span.bank).wire_key(), token_id_u32)` pairs (`B7` warm-slot prefix check).
#[must_use]
pub fn compute_resolved_spans_prefix_sha256(
    spans: &[ReplaySuffixSpan],
    bank_resolution: &BankResolutionPolicy,
    prefix_unchanged_tokens: usize,
) -> String {
    let mut hasher = Sha256::new();
    let mut remaining = prefix_unchanged_tokens;
    let mut line_buf = String::with_capacity(48);
    'outer: for span in spans {
        if remaining == 0 {
            break;
        }
        let bank_key = bank_resolution.resolve(span.bank).wire_key();
        for &tid in &span.token_ids {
            if remaining == 0 {
                break 'outer;
            }
            line_buf.clear();
            let _ = writeln!(&mut line_buf, "{bank_key}\t{tid}");
            hasher.update(line_buf.as_bytes());
            remaining -= 1;
        }
    }
    bank_resolution.bind_prefix_digest(hex::encode(hasher.finalize()))
}

/// Compute the canonical 64-char lowercase hex SHA-256 over the first `prefix_unchanged_tokens`
/// `(bank.wire_key(), token_id)` pairs of `flatten_token_tape(tree)`.
#[must_use]
pub fn compute_token_tape_prefix_sha256(
    tree: &ContextTree,
    prefix_unchanged_tokens: usize,
) -> String {
    let tape = super::flatten_token_tape(tree);
    compute_spans_prefix_sha256(&tape.spans, prefix_unchanged_tokens)
}

/// Compute the canonical 64-char lowercase hex SHA-256 over the first `prefix_unchanged_tokens`
/// resolved `(bank_resolution.resolve(bank).wire_key(), token_id)` pairs of `flatten_token_tape(tree)`.
#[must_use]
pub fn compute_resolved_token_tape_prefix_sha256(
    tree: &ContextTree,
    bank_resolution: &BankResolutionPolicy,
    prefix_unchanged_tokens: usize,
) -> String {
    let tape = super::flatten_token_tape(tree);
    compute_resolved_spans_prefix_sha256(&tape.spans, bank_resolution, prefix_unchanged_tokens)
}

/// Exact snapshot rollback + coalesced suffix replay plan passed to `WorkerRequest::ReplayFromSnapshot`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotReplayPlan {
    pub snapshot_id: SnapshotId,
    pub prefix_unchanged_tokens: usize,
    pub expected_prefix_sha256: String,
    pub suffix_spans: Vec<ReplaySuffixSpan>,
}

/// `4`-token `ShortConv`-collared KV splice plan pairing [`Collar4SpliceWireSpec`] with the
/// coalesced replacement spans starting from `prefix_unchanged_tokens - collar_tokens` (`ADR-08`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Collar4SplicePlan {
    pub wire_spec: Collar4SpliceWireSpec,
    pub replacement_spans: Vec<ReplaySuffixSpan>,
    pub old_total_tokens: usize,
    pub new_total_tokens: usize,
    pub tokens_saved: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct DeflatedAction {
    pub segments: std::ops::Range<usize>,
    pub intervention: ExoDeflatedTurnInterventionSpec,
    pub turn_id: crate::types::TurnId,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct LinearizedDom {
    /// Non-empty atomic `(bank, pen, token_ids)` spans in pre-order DFS.
    pub segments: Vec<ReplaySuffixSpan>,
    /// Recorded `(segment_boundary_index, SnapshotId)` pairs (`0 <= idx <= segments.len()`).
    pub checkpoints: Vec<(usize, SnapshotId)>,
    pub deflated_actions: Vec<DeflatedAction>,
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
        self.deflated_actions
            .extend(other.deflated_actions.into_iter().map(|mut action| {
                action.segments = base + action.segments.start..base + action.segments.end;
                action
            }));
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

/// Convert Option C [`PenSpanRecord`]s into coalesced worker [`ReplaySuffixSpan`]s, preserving
/// per-phase `ExoRole` / `ExoPlan` / `OrientTrunk` / `ExoPayload` / `Base` banks and detaching
/// closing `TOK_END_MESSAGE` (`200_010`) onto `consumer_bank`.
#[must_use]
pub fn pen_spans_to_replay_spans(spans: &[PenSpanRecord]) -> Vec<ReplaySuffixSpan> {
    let mut raw = Vec::with_capacity(spans.len() + 2);
    for span in spans {
        if span.token_ids.is_empty() {
            continue;
        }
        match span.pen {
            PenOwner::HarnessPen | PenOwner::RouterPen => {
                raw.push(ReplaySuffixSpan {
                    bank: span.consumer_bank,
                    pen: span.pen,
                    token_ids: span.token_ids.clone(),
                });
            }
            PenOwner::PayloadPen => {
                let prod = span.producer_bank.unwrap_or(span.consumer_bank);
                if span.token_ids.last() == Some(&TOK_END_MESSAGE) && prod != span.consumer_bank {
                    let body_len = span.token_ids.len() - 1;
                    if body_len > 0 {
                        raw.push(ReplaySuffixSpan {
                            bank: prod,
                            pen: PenOwner::PayloadPen,
                            token_ids: span.token_ids[..body_len].to_vec(),
                        });
                    }
                    raw.push(ReplaySuffixSpan {
                        bank: span.consumer_bank,
                        pen: PenOwner::HarnessPen,
                        token_ids: vec![TOK_END_MESSAGE],
                    });
                } else {
                    raw.push(ReplaySuffixSpan {
                        bank: prod,
                        pen: PenOwner::PayloadPen,
                        token_ids: span.token_ids.clone(),
                    });
                }
            }
        }
    }
    coalesce_replay_spans(&raw)
}

#[must_use]
pub(crate) fn is_preserved_ipc_node(node: &ContextNode) -> bool {
    match node {
        ContextNode::FoldedSection { tokens, .. } => matches!(
            tokens.as_slice().first().copied(),
            Some(tid)
                if tid == ExoRoleEnvelope::Parent.token_id()
                    || tid == ExoRoleEnvelope::Child.token_id()
        ),
        ContextNode::RootSession
        | ContextNode::Byte0System { .. }
        | ContextNode::UserGoal { .. }
        | ContextNode::TurnRecord(_)
        | ContextNode::PinnedFileExcerpt { .. } => false,
    }
}

/// Collapse `tree` via `collapse_frames` into atomic token segments and boundary snapshot markers.
#[must_use]
pub(crate) fn linearize_dom_tree(tree: &ContextTree) -> LinearizedDom {
    tree.collapse_frames(|RoseFrame { label, children }| {
        let mut cur = LinearizedDom::default();
        match label {
            ContextNode::RootSession => {}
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
                if rec.action_spans.is_empty() {
                    cur.push_segment(rec.action_bank, rec.action_pen, rec.action_tokens.as_slice());
                } else {
                    for sp in &rec.action_spans {
                        cur.push_segment(sp.bank, sp.pen, &sp.token_ids);
                    }
                }
                if let Some(intervention) = rec.deflated_intervention {
                    cur.deflated_actions.push(DeflatedAction {
                        segments: 0..cur.segments.len(),
                        intervention,
                        turn_id: rec.turn_id,
                    });
                }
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
        }
        for child in children {
            cur.append(child);
        }
        cur
    })
}

fn flatten_non_root_nodes(tree: &ContextTree) -> Vec<ContextNode> {
    tree.collapse_frames(|RoseFrame { label, children }| {
        let mut out = Vec::new();
        if !matches!(label, ContextNode::RootSession) {
            out.push(label);
        }
        for child in children {
            out.extend(child);
        }
        out
    })
}

fn node_token_len(node: &ContextNode) -> usize {
    match node {
        ContextNode::RootSession => 0,
        ContextNode::Byte0System { tokens, .. }
        | ContextNode::UserGoal { tokens, .. }
        | ContextNode::FoldedSection { tokens, .. }
        | ContextNode::PinnedFileExcerpt { tokens, .. } => tokens.len(),
        ContextNode::TurnRecord(rec) => rec.action_tokens.len() + rec.obs_tokens.len(),
    }
}

/// Compare two `ContextNode`s by their wire token spans & turn identity (ignoring snapshot stamps).
fn node_same_wire_span(a: &ContextNode, b: &ContextNode) -> bool {
    match (a, b) {
        (ContextNode::RootSession, ContextNode::RootSession) => true,
        (
            ContextNode::Byte0System {
                tokens: ta,
                bank: ba,
                ..
            },
            ContextNode::Byte0System {
                tokens: tb,
                bank: bb,
                ..
            },
        )
        | (
            ContextNode::UserGoal {
                tokens: ta,
                bank: ba,
                ..
            },
            ContextNode::UserGoal {
                tokens: tb,
                bank: bb,
                ..
            },
        ) => ta == tb && ba == bb,
        (ContextNode::TurnRecord(ra), ContextNode::TurnRecord(rb)) => {
            ra.turn_id == rb.turn_id
                && ra.action_bank == rb.action_bank
                && ra.action_pen == rb.action_pen
                && ra.action_tokens == rb.action_tokens
                && ra.action_spans == rb.action_spans
                && ra.obs_bank == rb.obs_bank
                && ra.obs_tokens == rb.obs_tokens
        }
        (
            ContextNode::FoldedSection {
                title: ta,
                tokens: toka,
                ..
            },
            ContextNode::FoldedSection {
                title: tb,
                tokens: tokb,
                ..
            },
        ) => ta == tb && toka == tokb,
        (
            ContextNode::PinnedFileExcerpt {
                path: pa,
                lo: loa,
                hi: hia,
                tokens: toka,
                ..
            },
            ContextNode::PinnedFileExcerpt {
                path: pb,
                lo: lob,
                hi: hib,
                tokens: tokb,
                ..
            },
        ) => pa == pb && loa == lob && hia == hib && toka == tokb,
        (
            ContextNode::RootSession
            | ContextNode::Byte0System { .. }
            | ContextNode::UserGoal { .. }
            | ContextNode::TurnRecord(_)
            | ContextNode::FoldedSection { .. }
            | ContextNode::PinnedFileExcerpt { .. },
            _,
        ) => false,
    }
}

fn slice_spans_from_token_offset(
    spans: &[ReplaySuffixSpan],
    start_token: usize,
) -> Vec<ReplaySuffixSpan> {
    let mut skipped = 0usize;
    let mut raw = Vec::new();
    for span in spans {
        let end = skipped + span.token_ids.len();
        if end <= start_token {
            skipped = end;
            continue;
        }
        let local_start = start_token.saturating_sub(skipped);
        raw.push(ReplaySuffixSpan {
            bank: span.bank,
            pen: span.pen,
            token_ids: span.token_ids[local_start..].to_vec(),
        });
        skipped = end;
    }
    coalesce_replay_spans(&raw)
}

/// Compute a `4`-token `ShortConv`-collared KV splice plan between `before_tree` and `after_tree`:
/// - `TipOfPhaseExact` (`collar_tokens = 0`, `new_suffix_start_token == new_total_tokens`) when no
///   trailing turns are retained (`keep_last_turns == 0`),
/// - `InteriorCollaredSplice` (`collar_tokens = min(INKLING_COLLAR_TOKENS, prefix_unchanged_tokens)`)
///   when `keep_last_turns > 0` (`kept_tail_tokens > 0`, `new_suffix_start_token < new_total_tokens`).
#[must_use]
pub fn compute_collar4_splice_plan(
    before_tree: &ContextTree,
    after_tree: &ContextTree,
) -> Collar4SplicePlan {
    let before_spans = coalesce_replay_spans(&linearize_dom_tree(before_tree).segments);
    let after_spans = coalesce_replay_spans(&linearize_dom_tree(after_tree).segments);

    let before_flat: Vec<(CartridgeBank, PenOwner, u32)> = before_spans
        .iter()
        .flat_map(|s| s.token_ids.iter().map(move |&t| (s.bank, s.pen, t)))
        .collect();
    let after_flat: Vec<(CartridgeBank, PenOwner, u32)> = after_spans
        .iter()
        .flat_map(|s| s.token_ids.iter().map(move |&t| (s.bank, s.pen, t)))
        .collect();

    let old_total_tokens = before_flat.len();
    let new_total_tokens = after_flat.len();
    let tokens_saved = old_total_tokens.saturating_sub(new_total_tokens);

    let prefix_unchanged_tokens = before_flat
        .iter()
        .zip(after_flat.iter())
        .take_while(|(a, b)| a == b)
        .count();

    let before_nodes = flatten_non_root_nodes(before_tree);
    let after_nodes = flatten_non_root_nodes(after_tree);
    let prefix_node_lcp = before_nodes
        .iter()
        .zip(after_nodes.iter())
        .take_while(|(a, b)| node_same_wire_span(a, b))
        .count();

    let before_rem = &before_nodes[prefix_node_lcp..];
    let after_rem = &after_nodes[prefix_node_lcp..];
    let kept_tail_node_count = before_rem
        .iter()
        .rev()
        .zip(after_rem.iter().rev())
        .take_while(|(a, b)| {
            (matches!(b, ContextNode::TurnRecord(_) | ContextNode::UserGoal { .. })
                || is_preserved_ipc_node(b))
                && node_same_wire_span(a, b)
        })
        .count();
    let raw_kept_tail_tokens: usize = after_rem[after_rem.len() - kept_tail_node_count..]
        .iter()
        .map(node_token_len)
        .sum();
    let max_suffix_budget = old_total_tokens
        .saturating_sub(prefix_unchanged_tokens)
        .min(new_total_tokens.saturating_sub(prefix_unchanged_tokens));
    let kept_tail_tokens = raw_kept_tail_tokens.min(max_suffix_budget);

    let old_suffix_start_token = old_total_tokens.saturating_sub(kept_tail_tokens);
    let new_suffix_start_token = new_total_tokens.saturating_sub(kept_tail_tokens);

    let (regime, collar_tokens) = if kept_tail_tokens == 0 {
        (ExoSpliceRegime::TipOfPhaseExact, 0)
    } else {
        (
            ExoSpliceRegime::InteriorCollaredSplice,
            INKLING_COLLAR_TOKENS.min(prefix_unchanged_tokens),
        )
    };

    let recompute_from = prefix_unchanged_tokens.saturating_sub(collar_tokens);
    let replacement_spans = if recompute_from >= new_total_tokens {
        Vec::new()
    } else {
        slice_spans_from_token_offset(&after_spans, recompute_from)
    };

    Collar4SplicePlan {
        wire_spec: Collar4SpliceWireSpec {
            regime,
            prefix_unchanged_tokens,
            old_suffix_start_token,
            new_suffix_start_token,
            collar_tokens,
        },
        replacement_spans,
        old_total_tokens,
        new_total_tokens,
        tokens_saved,
    }
}

/// Derive a [`Collar4SplicePlan`] directly from an already-folded `ContextTree` when a caller
/// invoked `evaluate_fold_program` without retaining `before_tree`.
#[must_use]
pub(crate) fn pending_collar4_splice_from_tree(
    tree: &ContextTree,
    force_pure_tail_rollback: bool,
) -> Option<Collar4SplicePlan> {
    let lin = linearize_dom_tree(tree);
    let (best_idx, _) = lin
        .checkpoints
        .iter()
        .max_by_key(|(idx, _)| *idx)
        .cloned()?;
    let has_suffix = best_idx < lin.segments.len();
    if !has_suffix && !force_pure_tail_rollback && !tree_has_unsnapshotted_tail(tree) {
        return None;
    }

    let after_spans = coalesce_replay_spans(&lin.segments);
    let new_total_tokens: usize = after_spans.iter().map(|s| s.token_ids.len()).sum();
    let prefix_unchanged_tokens: usize = lin.segments[..best_idx]
        .iter()
        .map(|s| s.token_ids.len())
        .sum();

    let nodes = flatten_non_root_nodes(tree);
    let kept_tail_tokens: usize = nodes
        .iter()
        .rev()
        .take_while(|n| matches!(n, ContextNode::TurnRecord(_)))
        .map(node_token_len)
        .sum::<usize>()
        .min(new_total_tokens.saturating_sub(prefix_unchanged_tokens));

    let new_suffix_start_token = new_total_tokens.saturating_sub(kept_tail_tokens);
    let (regime, collar_tokens) = if kept_tail_tokens == 0 {
        (ExoSpliceRegime::TipOfPhaseExact, 0)
    } else {
        (
            ExoSpliceRegime::InteriorCollaredSplice,
            INKLING_COLLAR_TOKENS.min(prefix_unchanged_tokens),
        )
    };
    let recompute_from = prefix_unchanged_tokens.saturating_sub(collar_tokens);
    let replacement_spans = if recompute_from >= new_total_tokens {
        Vec::new()
    } else {
        slice_spans_from_token_offset(&after_spans, recompute_from)
    };

    Some(Collar4SplicePlan {
        wire_spec: Collar4SpliceWireSpec {
            regime,
            prefix_unchanged_tokens,
            old_suffix_start_token: new_suffix_start_token,
            new_suffix_start_token,
            collar_tokens,
        },
        replacement_spans,
        old_total_tokens: new_total_tokens,
        new_total_tokens,
        tokens_saved: 0,
    })
}

/// Locate the deepest unchanged node-aligned [`SnapshotId`] shared between `before_tree` and
/// `after_tree` and coalesce the compacted suffix into `(CartridgeBank, PenOwner, Vec<u32>)` spans,
/// computing `expected_prefix_sha256` with un-aliased [`BankResolutionPolicy::AllRequestedMounted`].
pub fn compute_snapshot_replay_plan(
    before_tree: &ContextTree,
    after_tree: &ContextTree,
) -> Result<SnapshotReplayPlan, HarnessInternalError> {
    compute_resolved_snapshot_replay_plan(
        before_tree,
        after_tree,
        &BankResolutionPolicy::AllRequestedMounted,
    )
}

/// Locate the deepest unchanged node-aligned [`SnapshotId`] shared between `before_tree` and
/// `after_tree`, computing `expected_prefix_sha256` over `bank_resolution`-resolved wire keys
/// (`"Base"` fallback for unmounted `ExoRole`/`ExoPayload`/`ExoPlan` banks, matching Python
/// `stored_snap.session_token_banks` bit-for-bit).
pub fn compute_resolved_snapshot_replay_plan(
    before_tree: &ContextTree,
    after_tree: &ContextTree,
    bank_resolution: &BankResolutionPolicy,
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
    let expected_prefix_sha256 = compute_resolved_spans_prefix_sha256(
        &after.segments[..best_idx],
        bank_resolution,
        prefix_unchanged_tokens,
    );
    let suffix_spans = coalesce_replay_spans(&after.segments[best_idx..]);

    Ok(SnapshotReplayPlan {
        snapshot_id,
        prefix_unchanged_tokens,
        expected_prefix_sha256,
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
    let expected_prefix_sha256 =
        compute_spans_prefix_sha256(&lin.segments[..best_idx], prefix_unchanged_tokens);
    let suffix_spans = coalesce_replay_spans(&lin.segments[best_idx..]);
    Some(SnapshotReplayPlan {
        snapshot_id,
        prefix_unchanged_tokens,
        expected_prefix_sha256,
        suffix_spans,
    })
}

/// Clear all inherited `SnapshotId` handles across `tree` (used when `CachedClone` forks a
/// parent's `ContextTree` onto a new child `KvSlotId` whose snapshot map starts independent of
/// parent-only post-role/post-fold snapshots).
pub(crate) fn clear_all_tree_snapshots(tree: &mut ContextTree) {
    invalidate_node_snapshots(&mut tree.label, false);
    for child in &mut tree.children {
        clear_all_tree_snapshots(child);
    }
}

pub(crate) fn invalidate_node_snapshots(node: &mut ContextNode, preserve_pre_turn: bool) {
    match node {
        ContextNode::TurnRecord(rec) => {
            if !preserve_pre_turn {
                rec.pre_turn_snapshot = None;
            }
            rec.post_turn_snapshot = None;
        }
        ContextNode::UserGoal {
            post_goal_snapshot, ..
        } => {
            *post_goal_snapshot = None;
        }
        ContextNode::FoldedSection {
            post_node_snapshot, ..
        }
        | ContextNode::PinnedFileExcerpt {
            post_node_snapshot, ..
        } => {
            *post_node_snapshot = None;
        }
        ContextNode::RootSession | ContextNode::Byte0System { .. } => {}
    }
}

/// Retag all [`CartridgeBank::ExoRole`] entries across `tree` to `CartridgeBank::ExoRole(role_stance)`
/// so a cross-role `CachedClone` child's `ContextTree` matches `build_cross_role_reprefill_spans` (`D3`).
pub(crate) fn retag_tree_role_stance(tree: &mut ContextTree, role_stance: ExoRoleStance) {
    let target = CartridgeBank::ExoRole(role_stance);
    let remap = |bank: &mut CartridgeBank| {
        if let CartridgeBank::ExoRole(_) = bank {
            *bank = target;
        }
    };
    match &mut tree.label {
        ContextNode::Byte0System { bank, .. } | ContextNode::UserGoal { bank, .. } => {
            remap(bank);
        }
        ContextNode::TurnRecord(rec) => {
            remap(&mut rec.action_bank);
            for sp in &mut rec.action_spans {
                remap(&mut sp.bank);
            }
            remap(&mut rec.obs_bank);
        }
        ContextNode::RootSession
        | ContextNode::FoldedSection { .. }
        | ContextNode::PinnedFileExcerpt { .. } => {}
    }
    for child in &mut tree.children {
        retag_tree_role_stance(child, role_stance);
    }
}

/// Stamp `post_replay_snapshot` onto the trailing node of `tree` once consumed so
/// `take_pending_snapshot_replay` / `take_pending_kv_splice` are idempotent across `TurnRecord`,
/// `FoldedSection`, `PinnedFileExcerpt`, and `UserGoal`.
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
            ContextNode::RootSession | ContextNode::Byte0System { .. } => {}
        }
    }
}
