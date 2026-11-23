//! Pure `collapse_frames` catamorphisms (`flatten_token_tape`, `mutated_turn_ledger`) and
//! `fold` evaluation enforcing the Anti-Self-Amnesia Law (`ADR-08`, `ADR-12`: `0` I/O).

use super::snapshot_cursor::{coalesce_replay_spans, linearize_dom_tree};
use super::{
    ContextNode, ContextTree, FoldExpr, FoldProgram, FoldStmt, MutationReceiptStub, MutationStamp,
    RetainedContextSpec, TombstoneStub, TurnRecordNode, TurnSelector,
};
use crate::error::ModelVisibleToolError;
use crate::types::{FileSpanExcerpt, LineSpanSpec, TurnId, WorkspaceRelPath};
use portia_core::exo::{ExoRoleEnvelope, FramedWireTokens, PlainBpeTokens, ReplaySuffixSpan};
use portia_core::hylo::{CollapsibleExt, RoseFrame, RoseTree};
use serde::{Deserialize, Serialize};

/// Linearized token tape produced by collapsing a [`ContextTree`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlattenedTokenTape {
    pub total_tokens: usize,
    pub spans: Vec<ReplaySuffixSpan>,
}

/// Collapse `tree` via `recursion::CollapsibleExt::collapse_frames` into coalesced `(bank, pen, token_ids)` spans.
#[must_use]
pub fn flatten_token_tape(tree: &ContextTree) -> FlattenedTokenTape {
    let lin = linearize_dom_tree(tree);
    let spans = coalesce_replay_spans(&lin.segments);
    let total_tokens = spans.iter().map(|s| s.token_ids.len()).sum();
    FlattenedTokenTape {
        total_tokens,
        spans,
    }
}

/// Extract all [`MutationStamp`]s across `tree` in chronological turn order via `collapse_frames`.
#[must_use]
pub fn mutated_turn_ledger(tree: &ContextTree) -> Vec<MutationStamp> {
    let mut stamps = tree.collapse_frames(|RoseFrame { label, children }| {
        let mut out = Vec::new();
        match label {
            ContextNode::TurnRecord(rec) => {
                if let Some(stamp) = rec.mutation_stamp {
                    out.push(stamp);
                }
            }
            ContextNode::MutationReceipt(stub) => {
                out.push(stub.stamp);
            }
            ContextNode::RootSession
            | ContextNode::Byte0System { .. }
            | ContextNode::UserGoal { .. }
            | ContextNode::FoldedSection { .. }
            | ContextNode::PinnedFileExcerpt { .. }
            | ContextNode::Tombstone(_) => {}
        }
        for child_stamps in children {
            out.extend(child_stamps);
        }
        out
    });
    stamps.sort_by_key(|s| s.turn_id);
    stamps.dedup_by(|a, b| a.turn_id == b.turn_id);
    stamps
}

fn lower_retention_spec(steps: &[FoldExpr]) -> RetainedContextSpec {
    let mut spec = RetainedContextSpec {
        keep_goal: false,
        sections: Vec::new(),
        pinned_files: Vec::new(),
        keep_last_turns: 0,
    };
    for step in steps {
        match step {
            FoldExpr::KeepGoal => spec.keep_goal = true,
            FoldExpr::H2Section {
                title,
                markdown_body,
            } => spec.sections.push((title.clone(), markdown_body.clone())),
            FoldExpr::PinFile { path, lo, hi } => {
                spec.pinned_files.push((path.clone(), *lo, *hi));
            }
            FoldExpr::KeepLastTurns { count } => {
                spec.keep_last_turns = *count;
            }
        }
    }
    spec
}

fn prune_turn_record(
    rec: TurnRecordNode,
    reason: &str,
    encode_plain: &mut impl FnMut(&str) -> Result<PlainBpeTokens, ModelVisibleToolError>,
) -> Result<ContextNode, ModelVisibleToolError> {
    let pre_node_snapshot = rec.pre_turn_snapshot;
    if let Some(stamp) = rec.mutation_stamp {
        let paths = stamp
            .touched_paths
            .as_slice()
            .iter()
            .map(WorkspaceRelPath::as_str)
            .collect::<Vec<_>>()
            .join(", ");
        let receipt_wire = crate::types::normalize_exo_wire_body(&format!(
            "[mutation_receipt turn={} op={} paths=[{}]]: {}",
            stamp.turn_id, stamp.jj_op_id, paths, stamp.summary
        ));
        let plain = encode_plain(&receipt_wire)?;
        let pre_encoded_tokens = FramedWireTokens::frame_role_text(ExoRoleEnvelope::Tool, &plain);
        Ok(ContextNode::MutationReceipt(MutationReceiptStub {
            stamp,
            pre_encoded_tokens,
            pre_node_snapshot,
            post_node_snapshot: None,
        }))
    } else {
        Ok(ContextNode::Tombstone(TombstoneStub {
            from_turn: rec.turn_id,
            to_turn: rec.turn_id,
            reason: reason.to_string(),
            pre_node_snapshot,
            post_node_snapshot: None,
        }))
    }
}

fn coalesce_tombstones(nodes: Vec<ContextNode>) -> Vec<ContextNode> {
    let mut out: Vec<ContextNode> = Vec::with_capacity(nodes.len());
    for node in nodes {
        if let ContextNode::Tombstone(next_tomb) = &node {
            if let Some(ContextNode::Tombstone(prev_tomb)) = out.last_mut() {
                prev_tomb.from_turn = TurnId(prev_tomb.from_turn.0.min(next_tomb.from_turn.0));
                prev_tomb.to_turn = TurnId(prev_tomb.to_turn.0.max(next_tomb.to_turn.0));
                prev_tomb.post_node_snapshot = None;
                continue;
            }
        }
        out.push(node);
    }
    out
}

fn node_pre_snapshot(node: &ContextNode) -> Option<&portia_core::exo::SnapshotId> {
    match node {
        ContextNode::TurnRecord(rec) => rec.pre_turn_snapshot.as_ref(),
        ContextNode::MutationReceipt(stub) => stub.pre_node_snapshot.as_ref(),
        ContextNode::Tombstone(stub) => stub.pre_node_snapshot.as_ref(),
        ContextNode::RootSession
        | ContextNode::Byte0System { .. }
        | ContextNode::UserGoal { .. }
        | ContextNode::FoldedSection { .. }
        | ContextNode::PinnedFileExcerpt { .. } => None,
    }
}

fn prune_matching_turns(
    nodes: Vec<ContextNode>,
    reason: &str,
    mut should_prune: impl FnMut(TurnId) -> bool,
    encode_plain: &mut impl FnMut(&str) -> Result<PlainBpeTokens, ModelVisibleToolError>,
) -> Result<Vec<ContextNode>, ModelVisibleToolError> {
    let mut next_nodes = Vec::with_capacity(nodes.len());
    for node in nodes {
        match node {
            ContextNode::TurnRecord(rec) => {
                if should_prune(rec.turn_id) {
                    next_nodes.push(prune_turn_record(*rec, reason, encode_plain)?);
                } else {
                    next_nodes.push(ContextNode::TurnRecord(rec));
                }
            }
            kept @ (ContextNode::RootSession
            | ContextNode::Byte0System { .. }
            | ContextNode::UserGoal { .. }
            | ContextNode::FoldedSection { .. }
            | ContextNode::PinnedFileExcerpt { .. }
            | ContextNode::MutationReceipt(_)
            | ContextNode::Tombstone(_)) => next_nodes.push(kept),
        }
    }
    Ok(coalesce_tombstones(next_nodes))
}

fn node_mentions_turn(node: &ContextNode, target: TurnId) -> bool {
    match node {
        ContextNode::TurnRecord(rec) => rec.turn_id == target,
        ContextNode::MutationReceipt(stub) => stub.stamp.turn_id == target,
        ContextNode::Tombstone(tomb) => {
            tomb.from_turn.0 <= target.0 && target.0 <= tomb.to_turn.0
        }
        ContextNode::RootSession
        | ContextNode::Byte0System { .. }
        | ContextNode::UserGoal { .. }
        | ContextNode::FoldedSection { .. }
        | ContextNode::PinnedFileExcerpt { .. } => false,
    }
}

/// Evaluate a parsed [`FoldProgram`] against `tree`, framing plain BPE via [`portia_core::exo::FramedWireTokens`]
/// and preserving [`super::MutationReceiptStub`] on every turn carrying `Some(MutationStamp)` (`ADR-12`).
pub fn evaluate_fold_program(
    tree: &ContextTree,
    program: &FoldProgram,
    mut pin_resolver: impl FnMut(&LineSpanSpec) -> Result<FileSpanExcerpt, ModelVisibleToolError>,
    mut encode_plain: impl FnMut(&str) -> Result<PlainBpeTokens, ModelVisibleToolError>,
) -> Result<ContextTree, ModelVisibleToolError> {
    let flat_nodes: Vec<ContextNode> = tree.collapse_frames(|RoseFrame { label, children }| {
        let mut v = Vec::new();
        if !matches!(label, ContextNode::RootSession) {
            v.push(label);
        }
        for child_vec in children {
            v.extend(child_vec);
        }
        v
    });

    let before_nodes = flat_nodes.clone();
    let mut working = flat_nodes;

    for stmt in &program.statements {
        match stmt {
            FoldStmt::DeleteTurns { selector } => match selector {
                TurnSelector::Single(target) => {
                    if !working.iter().any(|n| node_mentions_turn(n, *target)) {
                        return Err(ModelVisibleToolError::InvalidFoldScript {
                            detail: format!("unknown turn target `{target}` in `del`"),
                        });
                    }
                    working = prune_matching_turns(
                        working,
                        "del_single",
                        |tid| tid == *target,
                        &mut encode_plain,
                    )?;
                }
                TurnSelector::RangeInclusive { from, to } => {
                    working = prune_matching_turns(
                        working,
                        "del_range",
                        |tid| from.0 <= tid.0 && tid.0 <= to.0,
                        &mut encode_plain,
                    )?;
                }
                TurnSelector::AllBeforeLast { keep_last } => {
                    let live_turn_ids: Vec<TurnId> = working
                        .iter()
                        .filter_map(|n| match n {
                            ContextNode::TurnRecord(rec) => Some(rec.turn_id),
                            ContextNode::RootSession
                            | ContextNode::Byte0System { .. }
                            | ContextNode::UserGoal { .. }
                            | ContextNode::FoldedSection { .. }
                            | ContextNode::PinnedFileExcerpt { .. }
                            | ContextNode::MutationReceipt(_)
                            | ContextNode::Tombstone(_) => None,
                        })
                        .collect();
                    let prune_count = live_turn_ids.len().saturating_sub(*keep_last);
                    let to_prune = &live_turn_ids[..prune_count];
                    working = prune_matching_turns(
                        working,
                        "del_before_last",
                        |tid| to_prune.contains(&tid),
                        &mut encode_plain,
                    )?;
                }
            },
            FoldStmt::SliceReadExcerpt { turn, path, lo, hi } => {
                let mut found = false;
                for node in &mut working {
                    if let ContextNode::TurnRecord(rec) = node {
                        if rec.turn_id == *turn {
                            let excerpt = pin_resolver(&LineSpanSpec {
                                path: path.clone(),
                                lo: Some(*lo),
                                hi: Some(*hi),
                            })?;
                            let sliced_wire = crate::types::normalize_exo_wire_body(&format!(
                                "[sliced {}:{}-{} (of {})]\n{}",
                                excerpt.path,
                                excerpt.lo,
                                excerpt.hi,
                                excerpt.total_lines,
                                excerpt.numbered_text
                            ));
                            let tool_name_bpe = encode_plain(rec.call.tool().as_str())?;
                            let obs_bpe = encode_plain(&sliced_wire)?;
                            rec.obs_wire_text = sliced_wire;
                            rec.obs_tokens =
                                FramedWireTokens::frame_named_tool_obs(&tool_name_bpe, &obs_bpe);
                            rec.post_turn_snapshot = None;
                            found = true;
                            break;
                        }
                    }
                }
                if !found {
                    return Err(ModelVisibleToolError::InvalidFoldScript {
                        detail: format!(
                            "cannot slice `{path}` on `{turn}`: live turn record not found"
                        ),
                    });
                }
            }
            FoldStmt::RetentionChain { steps } => {
                let spec = lower_retention_spec(steps);
                let live_turn_ids: Vec<TurnId> = working
                    .iter()
                    .filter_map(|n| match n {
                        ContextNode::TurnRecord(rec) => Some(rec.turn_id),
                        ContextNode::RootSession
                        | ContextNode::Byte0System { .. }
                        | ContextNode::UserGoal { .. }
                        | ContextNode::FoldedSection { .. }
                        | ContextNode::PinnedFileExcerpt { .. }
                        | ContextNode::MutationReceipt(_)
                        | ContextNode::Tombstone(_) => None,
                    })
                    .collect();
                let prune_count = live_turn_ids.len().saturating_sub(spec.keep_last_turns);
                let to_prune = &live_turn_ids[..prune_count];

                let mut prefix_headers = Vec::new();
                let mut body_before_tail = Vec::new();
                let mut kept_tail_turns = Vec::new();

                for node in working {
                    match node {
                        ContextNode::RootSession => {}
                        header @ (ContextNode::Byte0System { .. } | ContextNode::UserGoal { .. }) => {
                            prefix_headers.push(header);
                        }
                        // Prior ephemeral folded sections / pinned excerpts are superseded by the new retention chain.
                        ContextNode::FoldedSection { .. } | ContextNode::PinnedFileExcerpt { .. } => {}
                        receipt @ ContextNode::MutationReceipt(_) => {
                            if kept_tail_turns.is_empty() {
                                body_before_tail.push(receipt);
                            } else {
                                kept_tail_turns.push(receipt);
                            }
                        }
                        tomb @ ContextNode::Tombstone(_) => {
                            if kept_tail_turns.is_empty() {
                                body_before_tail.push(tomb);
                            } else {
                                kept_tail_turns.push(tomb);
                            }
                        }
                        ContextNode::TurnRecord(rec) => {
                            if to_prune.contains(&rec.turn_id) {
                                body_before_tail.push(prune_turn_record(
                                    *rec,
                                    "retention_chain",
                                    &mut encode_plain,
                                )?);
                            } else {
                                kept_tail_turns.push(ContextNode::TurnRecord(rec));
                            }
                        }
                    }
                }

                for (title, markdown_body) in spec.sections {
                    let wire_text =
                        crate::types::normalize_exo_wire_body(&format!("## {title}\n{markdown_body}"));
                    let plain = encode_plain(&wire_text)?;
                    let tokens = FramedWireTokens::frame_role_text(ExoRoleEnvelope::Tool, &plain);
                    body_before_tail.push(ContextNode::FoldedSection {
                        title,
                        markdown_body,
                        wire_text,
                        tokens,
                        post_node_snapshot: None,
                    });
                }

                for (path, lo, hi) in spec.pinned_files {
                    let excerpt = pin_resolver(&LineSpanSpec {
                        path,
                        lo: Some(lo),
                        hi: Some(hi),
                    })?;
                    let wire_text = crate::types::normalize_exo_wire_body(&format!(
                        "[pinned {}:{}-{} (of {})]\n{}",
                        excerpt.path,
                        excerpt.lo,
                        excerpt.hi,
                        excerpt.total_lines,
                        excerpt.numbered_text
                    ));
                    let plain = encode_plain(&wire_text)?;
                    let tokens = FramedWireTokens::frame_role_text(ExoRoleEnvelope::Tool, &plain);
                    body_before_tail.push(ContextNode::PinnedFileExcerpt {
                        path: excerpt.path,
                        lo: excerpt.lo,
                        hi: excerpt.hi,
                        numbered_excerpt: excerpt.numbered_text,
                        wire_text,
                        tokens,
                        post_node_snapshot: None,
                    });
                }

                let mut rebuilt = Vec::with_capacity(
                    prefix_headers.len() + body_before_tail.len() + kept_tail_turns.len(),
                );
                rebuilt.extend(prefix_headers);
                rebuilt.extend(body_before_tail);
                rebuilt.extend(kept_tail_turns);
                working = coalesce_tombstones(rebuilt);
            }
        }
    }

    // Prefix-dependent KV snapshot hygiene (`ADR-08`): invalidate downstream node
    // snapshots past the first modified DOM entry so subsequent folds never roll back to stale KV.
    let first_diff = before_nodes
        .iter()
        .zip(working.iter())
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| before_nodes.len().min(working.len()));

    for (idx, node) in working.iter_mut().enumerate().skip(first_diff) {
        let same_pre_boundary = idx == first_diff
            && node_pre_snapshot(node).is_some()
            && before_nodes.get(idx).and_then(node_pre_snapshot) == node_pre_snapshot(node);
        match node {
            ContextNode::TurnRecord(rec) => {
                if !same_pre_boundary {
                    rec.pre_turn_snapshot = None;
                }
                rec.post_turn_snapshot = None;
            }
            ContextNode::MutationReceipt(stub) => {
                if !same_pre_boundary {
                    stub.pre_node_snapshot = None;
                }
                stub.post_node_snapshot = None;
            }
            ContextNode::Tombstone(stub) => {
                if !same_pre_boundary {
                    stub.pre_node_snapshot = None;
                }
                stub.post_node_snapshot = None;
            }
            ContextNode::FoldedSection {
                post_node_snapshot, ..
            }
            | ContextNode::PinnedFileExcerpt {
                post_node_snapshot, ..
            } => {
                *post_node_snapshot = None;
            }
            ContextNode::RootSession
            | ContextNode::Byte0System { .. }
            | ContextNode::UserGoal { .. } => {}
        }
    }

    let children = working
        .into_iter()
        .map(|label| RoseTree {
            label,
            children: Vec::new(),
        })
        .collect();

    Ok(RoseTree {
        label: ContextNode::RootSession,
        children,
    })
}
