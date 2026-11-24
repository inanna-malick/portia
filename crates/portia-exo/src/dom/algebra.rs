//! Pure `collapse_frames` catamorphism (`flatten_token_tape`) and `fold` evaluation over
//! [`ContextTree`] (`Context ⊥ VCS`, `0` I/O).

use super::snapshot_cursor::{coalesce_replay_spans, linearize_dom_tree};
use super::{ContextNode, ContextTree, FoldExpr, FoldProgram, FoldStmt, RetainedContextSpec, TurnSelector};
use crate::error::ModelVisibleToolError;
use crate::types::{FileSpanExcerpt, LineSpanSpec, TurnId};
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

fn node_pre_snapshot(node: &ContextNode) -> Option<&portia_core::exo::SnapshotId> {
    match node {
        ContextNode::TurnRecord(rec) => rec.pre_turn_snapshot.as_ref(),
        ContextNode::RootSession
        | ContextNode::Byte0System { .. }
        | ContextNode::UserGoal { .. }
        | ContextNode::FoldedSection { .. }
        | ContextNode::PinnedFileExcerpt { .. } => None,
    }
}

fn prune_matching_turns(
    nodes: Vec<ContextNode>,
    mut should_prune: impl FnMut(TurnId) -> bool,
) -> Vec<ContextNode> {
    let mut next_nodes = Vec::with_capacity(nodes.len());
    for node in nodes {
        match node {
            ContextNode::TurnRecord(rec) => {
                if !should_prune(rec.turn_id) {
                    next_nodes.push(ContextNode::TurnRecord(rec));
                }
            }
            kept @ (ContextNode::RootSession
            | ContextNode::Byte0System { .. }
            | ContextNode::UserGoal { .. }
            | ContextNode::FoldedSection { .. }
            | ContextNode::PinnedFileExcerpt { .. }) => next_nodes.push(kept),
        }
    }
    next_nodes
}

fn node_mentions_turn(node: &ContextNode, target: TurnId) -> bool {
    match node {
        ContextNode::TurnRecord(rec) => rec.turn_id == target,
        ContextNode::RootSession
        | ContextNode::Byte0System { .. }
        | ContextNode::UserGoal { .. }
        | ContextNode::FoldedSection { .. }
        | ContextNode::PinnedFileExcerpt { .. } => false,
    }
}

/// Evaluate a parsed [`FoldProgram`] against `tree`, framing plain BPE via
/// [`portia_core::exo::FramedWireTokens`] with zero VCS-coupled receipt or tombstone stubs (`Context ⊥ VCS`).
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
                    working = prune_matching_turns(working, |tid| tid == *target);
                }
                TurnSelector::RangeInclusive { from, to } => {
                    working =
                        prune_matching_turns(working, |tid| from.0 <= tid.0 && tid.0 <= to.0);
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
                            | ContextNode::PinnedFileExcerpt { .. } => None,
                        })
                        .collect();
                    let prune_count = live_turn_ids.len().saturating_sub(*keep_last);
                    let to_prune = &live_turn_ids[..prune_count];
                    working = prune_matching_turns(working, |tid| to_prune.contains(&tid));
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
                            let tool_name_bpe = encode_plain(rec.call.channel().as_str())?;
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
                        | ContextNode::PinnedFileExcerpt { .. } => None,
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
                        ContextNode::FoldedSection { .. } | ContextNode::PinnedFileExcerpt { .. } => {}
                        ContextNode::TurnRecord(rec) => {
                            if !to_prune.contains(&rec.turn_id) {
                                kept_tail_turns.push(ContextNode::TurnRecord(rec));
                            }
                        }
                    }
                }

                for (title, markdown_body) in spec.sections {
                    let wire_text = crate::types::normalize_exo_wire_body(&format!(
                        "## {title}\n{markdown_body}"
                    ));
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
                working = rebuilt;
            }
        }
    }

    // Prefix-dependent KV snapshot hygiene: invalidate downstream node snapshots past the first
    // modified DOM entry so subsequent folds never roll back to stale KV.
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
