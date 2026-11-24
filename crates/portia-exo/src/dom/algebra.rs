//! Pure `collapse_frames` catamorphism (`flatten_token_tape`) and `fold` evaluation over
//! [`ContextTree`] (`Context ⊥ VCS`, `0` I/O).

use super::markdown_ast::{BracketKey, MarkdownDoc, ThinkingLensOp};
use super::snapshot_cursor::{coalesce_replay_spans, is_preserved_ipc_node, linearize_dom_tree};
use super::{
    ContextNode, ContextTree, FoldExpr, FoldProgram, FoldStmt, RetainedContextSpec, TurnSelector,
};
use crate::error::ModelVisibleToolError;
use crate::types::{FileSpanExcerpt, LineSpanSpec, TurnId};
use portia_core::exo::{
    ExoRoleEnvelope, FramedWireTokens, PlainBpeTokens, ReplaySuffixSpan, TOK_CONTENT_THINKING,
    TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_MODEL_END_SAMPLING,
};
use portia_core::hylo::{CollapsibleExt, RoseFrame, RoseTree};
use portia_core::{CartridgeBank, PenOwner};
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
    let mut has_gc_step = false;
    let mut spec = RetainedContextSpec {
        keep_goal: false,
        sections: Vec::new(),
        pinned_files: Vec::new(),
        thinking_lenses: Vec::new(),
        keep_last_turns: 0,
        preserve_all_turns: false,
    };
    for step in steps {
        match step {
            FoldExpr::KeepGoal => {
                has_gc_step = true;
                spec.keep_goal = true;
            }
            FoldExpr::H2Section {
                title,
                markdown_body,
            } => {
                has_gc_step = true;
                spec.sections.push((title.clone(), markdown_body.clone()));
            }
            FoldExpr::PinFile { path, lo, hi } => {
                has_gc_step = true;
                spec.pinned_files.push((path.clone(), *lo, *hi));
            }
            FoldExpr::TrimThinking {
                turn,
                slug,
                summary_markdown,
            } => {
                spec.thinking_lenses.push((
                    *turn,
                    ThinkingLensOp::ReplaceSection {
                        slug: slug.clone(),
                        summary_markdown: summary_markdown.clone(),
                    },
                ));
            }
            FoldExpr::DropThinkingSectionsExcept { turn, keep_slugs } => {
                spec.thinking_lenses.push((
                    *turn,
                    ThinkingLensOp::DropSectionsExcept {
                        keep_slugs: keep_slugs.clone(),
                    },
                ));
            }
            FoldExpr::KeepLastTurns { count } => {
                has_gc_step = true;
                spec.keep_last_turns = *count;
            }
        }
    }
    spec.preserve_all_turns = !has_gc_step;
    spec
}

fn apply_turn_thinking_lens(
    working: &mut [ContextNode],
    target_turn: TurnId,
    lens: &ThinkingLensOp,
    encode_plain: &mut impl FnMut(&str) -> Result<PlainBpeTokens, ModelVisibleToolError>,
) -> Result<(), ModelVisibleToolError> {
    let Some(rec) = working.iter_mut().find_map(|node| match node {
        ContextNode::TurnRecord(r) if r.turn_id == target_turn => Some(r),
        ContextNode::TurnRecord(_)
        | ContextNode::RootSession
        | ContextNode::Byte0System { .. }
        | ContextNode::UserGoal { .. }
        | ContextNode::FoldedSection { .. }
        | ContextNode::PinnedFileExcerpt { .. } => None,
    }) else {
        return Err(ModelVisibleToolError::InvalidFoldScript {
            detail: format!("unknown live turn `{target_turn}` in thinking lens"),
        });
    };

    let Some(raw_thinking) = rec.retained_thinking_md.as_deref() else {
        return Err(ModelVisibleToolError::InvalidFoldScript {
            detail: format!(
                "turn `{target_turn}` has no retained `<|content_thinking|>` block to edit"
            ),
        });
    };

    let doc = MarkdownDoc::parse(raw_thinking);
    let updated_doc = match lens {
        ThinkingLensOp::ReplaceSection {
            slug,
            summary_markdown,
        } => {
            let (next_doc, matched) = doc.trim_thinking(slug, summary_markdown);
            if !matched {
                return Err(ModelVisibleToolError::InvalidFoldScript {
                    detail: format!(
                        "section slug {slug:?} not found in `{target_turn}` thinking trace"
                    ),
                });
            }
            next_doc
        }
        ThinkingLensOp::DropSection { key } => {
            let (next_doc, matched) = doc.trim_thinking(key.as_str(), "");
            if !matched {
                return Err(ModelVisibleToolError::InvalidFoldScript {
                    detail: format!(
                        "section slug {:?} not found in `{target_turn}` thinking trace",
                        key.as_str()
                    ),
                });
            }
            next_doc
        }
        ThinkingLensOp::KeepSection { .. }
        | ThinkingLensOp::SummarizeSection { .. }
        | ThinkingLensOp::DropSectionsExcept { .. }
        | ThinkingLensOp::SliceSections { .. }
        | ThinkingLensOp::SliceSectionParagraphs { .. }
        | ThinkingLensOp::KeepPreamble
        | ThinkingLensOp::DropPreamble => doc.apply_lenses(std::slice::from_ref(lens)),
    };

    let rendered_cot = crate::types::normalize_exo_wire_body(&updated_doc.render());
    let safe_payload = crate::types::normalize_exo_wire_body(&rec.raw_payload);
    let payload_bpe = encode_plain(&safe_payload)?;
    let ch = rec.call.channel();

    if rendered_cot.trim().is_empty() {
        rec.retained_thinking_md = None;
        rec.action_wire_text = format!(
            "<|message_model|>{}{safe_payload}<|end_message|><|content_model_end_sampling|>",
            ch.token_str()
        );
        rec.action_tokens =
            FramedWireTokens::frame_exo_channel_invoke(true, ch, &payload_bpe).seal_end_sampling();
        if !rec.action_spans.is_empty() {
            let orient_bank = rec
                .action_spans
                .iter()
                .find(|s| s.pen == PenOwner::RouterPen)
                .map(|s| s.bank)
                .unwrap_or(CartridgeBank::OrientTrunk);
            let mut rebuilt = vec![
                ReplaySuffixSpan {
                    bank: orient_bank,
                    pen: PenOwner::HarnessPen,
                    token_ids: vec![TOK_MESSAGE_MODEL],
                },
                ReplaySuffixSpan {
                    bank: orient_bank,
                    pen: PenOwner::RouterPen,
                    token_ids: vec![ch.token_id()],
                },
            ];
            if !payload_bpe.as_slice().is_empty() {
                rebuilt.push(ReplaySuffixSpan {
                    bank: rec.action_bank,
                    pen: PenOwner::PayloadPen,
                    token_ids: payload_bpe.as_slice().to_vec(),
                });
            }
            rebuilt.push(ReplaySuffixSpan {
                bank: CartridgeBank::Base,
                pen: PenOwner::HarnessPen,
                token_ids: vec![TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING],
            });
            rec.action_spans = coalesce_replay_spans(&rebuilt);
        }
    } else {
        let cot_bpe = encode_plain(&rendered_cot)?;
        rec.retained_thinking_md = Some(rendered_cot.clone());
        rec.action_wire_text = format!(
            "<|message_model|><|content_thinking|>{rendered_cot}<|end_message|><|message_model|>{}{safe_payload}<|end_message|><|content_model_end_sampling|>",
            ch.token_str()
        );
        rec.action_tokens =
            FramedWireTokens::frame_model_thinking(&PlainBpeTokens::empty(), &cot_bpe)
                .concat_framed(&FramedWireTokens::frame_exo_channel_invoke(
                    true,
                    ch,
                    &payload_bpe,
                ))
                .seal_end_sampling();
        if !rec.action_spans.is_empty() {
            let role_bank = rec
                .action_spans
                .first()
                .map(|s| s.bank)
                .unwrap_or(CartridgeBank::Base);
            let orient_bank = rec
                .action_spans
                .iter()
                .find(|s| s.pen == PenOwner::RouterPen)
                .map(|s| s.bank)
                .unwrap_or(CartridgeBank::OrientTrunk);
            let mut rebuilt = vec![
                ReplaySuffixSpan {
                    bank: role_bank,
                    pen: PenOwner::HarnessPen,
                    token_ids: vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
                },
                ReplaySuffixSpan {
                    bank: role_bank,
                    pen: PenOwner::PayloadPen,
                    token_ids: cot_bpe.as_slice().to_vec(),
                },
                ReplaySuffixSpan {
                    bank: orient_bank,
                    pen: PenOwner::HarnessPen,
                    token_ids: vec![TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
                },
                ReplaySuffixSpan {
                    bank: orient_bank,
                    pen: PenOwner::RouterPen,
                    token_ids: vec![ch.token_id()],
                },
            ];
            if !payload_bpe.as_slice().is_empty() {
                rebuilt.push(ReplaySuffixSpan {
                    bank: rec.action_bank,
                    pen: PenOwner::PayloadPen,
                    token_ids: payload_bpe.as_slice().to_vec(),
                });
            }
            rebuilt.push(ReplaySuffixSpan {
                bank: CartridgeBank::Base,
                pen: PenOwner::HarnessPen,
                token_ids: vec![TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING],
            });
            rec.action_spans = coalesce_replay_spans(&rebuilt);
        }
    }
    rec.post_turn_snapshot = None;
    Ok(())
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
                TurnSelector::ThinkingSection { turn, slug } => {
                    let lens = ThinkingLensOp::DropSection {
                        key: BracketKey::new(slug.clone()),
                    };
                    apply_turn_thinking_lens(&mut working, *turn, &lens, &mut encode_plain)?;
                }
                TurnSelector::ThinkingSlice { turn, lo, hi } => {
                    // `del ctx.t1.thinking[lo:hi]` drops sections in `[lo:hi)` while keeping the rest!
                    let Some(rec) = working.iter().find_map(|node| match node {
                        ContextNode::TurnRecord(r) if r.turn_id == *turn => Some(r),
                        ContextNode::TurnRecord(_)
                        | ContextNode::RootSession
                        | ContextNode::Byte0System { .. }
                        | ContextNode::UserGoal { .. }
                        | ContextNode::FoldedSection { .. }
                        | ContextNode::PinnedFileExcerpt { .. } => None,
                    }) else {
                        return Err(ModelVisibleToolError::InvalidFoldScript {
                            detail: format!("unknown live turn `{turn}` in `del` thinking slice"),
                        });
                    };
                    let Some(raw_thinking) = rec.retained_thinking_md.as_deref() else {
                        return Err(ModelVisibleToolError::InvalidFoldScript {
                            detail: format!(
                                "turn `{turn}` has no retained `<|content_thinking|>` block"
                            ),
                        });
                    };
                    let doc = MarkdownDoc::parse(raw_thinking);
                    let (start, end) =
                        super::markdown_ast::resolve_py_slice(doc.sections.len(), *lo, *hi);
                    let mut kept_slugs = Vec::new();
                    if !doc.preamble_markdown.is_empty() {
                        kept_slugs.push("preamble".to_string());
                    }
                    for (idx, sec) in doc.sections.iter().enumerate() {
                        if !(start..end).contains(&idx) {
                            kept_slugs.push(sec.slug.clone());
                        }
                    }
                    let lens = ThinkingLensOp::DropSectionsExcept {
                        keep_slugs: kept_slugs,
                    };
                    apply_turn_thinking_lens(&mut working, *turn, &lens, &mut encode_plain)?;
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
                for (target_turn, lens) in &spec.thinking_lenses {
                    apply_turn_thinking_lens(&mut working, *target_turn, lens, &mut encode_plain)?;
                }
                if spec.preserve_all_turns {
                    continue;
                }

                let total_live_turns = working
                    .iter()
                    .filter(|n| matches!(n, ContextNode::TurnRecord(_)))
                    .count();
                let prune_count = total_live_turns.saturating_sub(spec.keep_last_turns);

                let mut prefix_headers = Vec::new();
                let mut body_before_tail = Vec::new();
                let mut kept_tail_turns = Vec::new();
                let mut in_leading_prefix = true;
                let mut seen_turn_ordinal = 0usize;

                for node in working {
                    match node {
                        ContextNode::RootSession => {}
                        header @ (ContextNode::Byte0System { .. }
                        | ContextNode::UserGoal { .. }) => {
                            if in_leading_prefix {
                                prefix_headers.push(header);
                            } else {
                                // Preserve post-prefix `UserGoal` charters (e.g. `CachedClone`
                                // `<|message_parent|>` child charter) in exact causal order!
                                kept_tail_turns.push(header);
                            }
                        }
                        other @ ContextNode::FoldedSection { .. } => {
                            in_leading_prefix = false;
                            if is_preserved_ipc_node(&other) {
                                kept_tail_turns.push(other);
                            }
                        }
                        ContextNode::PinnedFileExcerpt { .. } => {
                            in_leading_prefix = false;
                        }
                        ContextNode::TurnRecord(rec) => {
                            in_leading_prefix = false;
                            let keep = seen_turn_ordinal >= prune_count;
                            seen_turn_ordinal += 1;
                            if keep {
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
