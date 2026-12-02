//! Pure `collapse_frames` catamorphism (`flatten_token_tape`) and `fold` evaluation over
//! [`ContextTree`] (`Context ⊥ VCS`, `0` I/O).

use super::markdown_ast::{BracketKey, MarkdownDoc, ThinkingLensOp};
use super::snapshot_cursor::{coalesce_replay_spans, is_preserved_ipc_node, linearize_dom_tree};
use super::{
    ContextNode, ContextTree, FoldExpr, FoldProgram, FoldStmt, RetainedContextSpec, TurnRecordNode,
    TurnSelector,
};
use crate::error::ModelVisibleToolError;
use crate::schema::{JsonObjectCodec, WireFormatCodec};
use crate::types::{
    ExoToolCall, ExoToolOutcome, FileSpanExcerpt, LineSpanSpec, NonEmptyVec, ReadRequest, TurnId,
    WorkspaceRelPath,
};
use portia_core::exo::{
    ExoChannel, ExoRoleEnvelope, FramedWireTokens, InklingPlainBpeTokens, ReplaySuffixSpan, SnapshotId,
    TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_MODEL_END_SAMPLING,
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
    encode_plain: &mut impl FnMut(&str) -> Result<InklingPlainBpeTokens, ModelVisibleToolError>,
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
            let outcome = doc.trim_thinking(slug, summary_markdown);
            if !outcome.was_applied() {
                return Err(ModelVisibleToolError::InvalidFoldScript {
                    detail: format!(
                        "section slug {slug:?} not found in `{target_turn}` thinking trace"
                    ),
                });
            }
            outcome.into_inner()
        }
        ThinkingLensOp::DropSection { key } => {
            let outcome = doc.trim_thinking(key.as_str(), "");
            if !outcome.was_applied() {
                return Err(ModelVisibleToolError::InvalidFoldScript {
                    detail: format!(
                        "section slug {:?} not found in `{target_turn}` thinking trace",
                        key.as_str()
                    ),
                });
            }
            outcome.into_inner()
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
    let ch = rec.outcome.channel();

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
            FramedWireTokens::frame_model_thinking(&InklingPlainBpeTokens::empty(), &cot_bpe)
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
    rec.deflated_intervention = None;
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

fn format_paths_compact(paths: &[WorkspaceRelPath]) -> String {
    if paths.is_empty() {
        return "tracked files".to_string();
    }
    let shown: Vec<&str> = paths.iter().map(WorkspaceRelPath::as_str).take(6).collect();
    let more = paths.len().saturating_sub(shown.len());
    if more == 0 {
        shown.join(", ")
    } else {
        format!("{} (+{more} more)", shown.join(", "))
    }
}

/// Produce a 1-line indestructible `[t{k} {op} receipt: ...]` summary whenever a pruned
/// [`TurnRecordNode`] mutated the workspace (`Edit`, `Commit`, `Rewind`, or mutating `Bash`/`Python`, `D-01`).
fn format_mutating_turn_receipt(rec: &TurnRecordNode) -> Option<String> {
    let ExoToolOutcome::Ok {
        tracked_tree_mutated,
        touched_paths,
        ..
    } = &rec.outcome
    else {
        return None;
    };
    let raw = match rec.call.as_ref()? {
        ExoToolCall::Edit(req) => {
            let paths: Vec<WorkspaceRelPath> = if touched_paths.is_empty() {
                req.edits.as_slice().iter().map(|e| e.path.clone()).collect()
            } else {
                touched_paths.clone()
            };
            format!("[{} edit receipt: {}]", rec.turn_id, format_paths_compact(&paths))
        }
        ExoToolCall::Commit(req) => {
            let first_line: String = req
                .message
                .lines()
                .next()
                .unwrap_or("")
                .trim()
                .chars()
                .take(72)
                .collect();
            let cmd_head = req
                .verify_cmd
                .as_slice()
                .first()
                .map_or("verify", String::as_str);
            format!(
                "[{} commit receipt: \"{}\" (verify={cmd_head})]",
                rec.turn_id, first_line
            )
        }
        ExoToolCall::Bash(_) if *tracked_tree_mutated => format!(
            "[{} bash receipt: mutated {}]",
            rec.turn_id,
            format_paths_compact(touched_paths)
        ),
        ExoToolCall::Python(_) if *tracked_tree_mutated => format!(
            "[{} python receipt: mutated {}]",
            rec.turn_id,
            format_paths_compact(touched_paths)
        ),
        ExoToolCall::Rewind(req) => {
            format!("[{} rewind receipt: rewound to {}]", rec.turn_id, req.to_turn)
        }
        ExoToolCall::Bash(_)
        | ExoToolCall::Python(_)
        | ExoToolCall::Read(_)
        | ExoToolCall::Rg(_)
        | ExoToolCall::Fold(_)
        | ExoToolCall::Fork(_)
        | ExoToolCall::MsgSubagent(_)
        | ExoToolCall::MsgParent(_)
        | ExoToolCall::Escalate(_)
        | ExoToolCall::Respond(_) => return None,
    };
    Some(crate::types::normalize_exo_wire_body(&raw))
}

fn is_receipt_line(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with("[t") && trimmed.contains(" receipt: ") && trimmed.ends_with(']')
}

fn extract_existing_receipt_lines(node: &ContextNode) -> Vec<String> {
    if is_preserved_ipc_node(node) {
        return Vec::new();
    }
    match node {
        ContextNode::FoldedSection {
            markdown_body,
            wire_text,
            ..
        } => {
            let mut out = Vec::new();
            for src in [markdown_body.as_str(), wire_text.as_str()] {
                for line in src.lines() {
                    let trimmed = line.trim();
                    if is_receipt_line(trimmed) && !out.iter().any(|existing| existing == trimmed) {
                        out.push(trimmed.to_string());
                    }
                }
            }
            out
        }
        ContextNode::RootSession
        | ContextNode::Byte0System { .. }
        | ContextNode::UserGoal { .. }
        | ContextNode::TurnRecord(_)
        | ContextNode::PinnedFileExcerpt { .. } => Vec::new(),
    }
}

fn push_unique_receipts(dst: &mut Vec<String>, incoming: impl IntoIterator<Item = String>) {
    for item in incoming {
        if !item.is_empty() && !dst.contains(&item) {
            dst.push(item);
        }
    }
}

/// Frame a `Fold` checkpoint section via `<|message_system|><|content_text|>[fold_checkpoint] ...<|end_message|>`
/// with zero `<|message_model|><|exo_fold|>` tokens so compacted sections never create induction-head
/// self-loops onto `ExoChannel::Fold` (`D-01`).
fn build_synthetic_fold_section_node(
    title: String,
    markdown_body: String,
    encode_plain: &mut impl FnMut(&str) -> Result<InklingPlainBpeTokens, ModelVisibleToolError>,
) -> Result<ContextNode, ModelVisibleToolError> {
    let wire_text = if markdown_body.trim().is_empty() {
        crate::types::normalize_exo_wire_body(&format!("## {title}"))
    } else {
        crate::types::normalize_exo_wire_body(&format!("## {title}\n{markdown_body}"))
    };
    let obs_body = crate::types::normalize_exo_wire_body(&format!("[fold_checkpoint] {wire_text}"));
    let obs_bpe = encode_plain(&obs_body)?;
    let tokens = FramedWireTokens::frame_role_text(ExoRoleEnvelope::System, &obs_bpe);
    Ok(ContextNode::FoldedSection {
        title,
        markdown_body,
        wire_text,
        tokens,
        post_node_snapshot: None,
    })
}

/// Reconstruct a valid Read request, including from old DOM pins storing clipped bounds.
pub(crate) fn pinned_read_span(path: WorkspaceRelPath, lo: usize, hi: usize) -> LineSpanSpec {
    let ranged = lo != 0 || hi != 0;
    let lo = lo.max(1);
    LineSpanSpec {
        path,
        lo: ranged.then_some(lo),
        hi: ranged.then_some(hi.max(lo)),
    }
}

/// Frame the requested Read as the invoke, and only the resolved lines as the observation.
pub(crate) fn build_pinned_file_excerpt(
    requested: LineSpanSpec,
    excerpt: FileSpanExcerpt,
    post_node_snapshot: Option<SnapshotId>,
    mut encode_plain: impl FnMut(&str) -> Result<InklingPlainBpeTokens, ModelVisibleToolError>,
) -> Result<ContextNode, ModelVisibleToolError> {
    crate::schema::lark_algebra::validate_read_pin_path(&requested.path)?;
    let bounds = match (requested.lo, requested.hi) {
        (None, None) => (0, 0),
        (Some(lo), Some(hi)) if lo > 0 && lo <= hi => (lo, hi),
        (Some(_), None) | (None, Some(_)) | (Some(_), Some(_)) => {
            return Err(ModelVisibleToolError::InvalidFoldScript {
                detail: "pin requires both positive ordered line bounds or neither".into(),
            });
        }
    };
    let path = requested.path.as_str();
    let invoke_text = JsonObjectCodec::encode_wire(&ReadRequest {
        spans: NonEmptyVec::singleton(requested.clone()),
    })?;
    let mut body = if excerpt.total_lines == 0 || excerpt.lo > excerpt.hi {
        format!("[pinned {path:?}: no lines (of {})]", excerpt.total_lines)
    } else {
        format!(
            "[pinned {path:?}:{}-{} (of {})]\n",
            excerpt.lo, excerpt.hi, excerpt.total_lines
        )
    };
    body.push_str(&excerpt.numbered_text);
    let wire_text = crate::types::normalize_exo_wire_body(&body);
    let invoke = encode_plain(&invoke_text)?;
    let observation = encode_plain(&format!("[t0 op=read kv=pinned]\n{wire_text}"))?;
    let tokens = FramedWireTokens::frame_exo_channel_invoke(true, ExoChannel::Read, &invoke)
        .seal_end_sampling()
        .concat_framed(&FramedWireTokens::frame_role_text(
            ExoRoleEnvelope::Tool,
            &observation,
        ));
    Ok(ContextNode::PinnedFileExcerpt {
        path: requested.path,
        owner: Some(super::PinOwner::CurrentActor),
        lo: excerpt.lo,
        hi: excerpt.hi,
        requested_bounds: Some(bounds),
        numbered_excerpt: excerpt.numbered_text,
        wire_text,
        tokens,
        post_node_snapshot,
    })
}

#[test]
fn pin_framer_accepts_only_whole_files_or_positive_paired_bounds() {
    use crate::scheduler::{BytePlusOneBpeEncoder, PlainBpeEncoder};
    use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};

    let path = WorkspaceRelPath::new("src/a\nb].rs").unwrap();
    let portia_core::GrammarCartridgeSpec::LarkGrammar(grammar) = JsonObjectCodec::<ReadRequest>::compile_grammar().unwrap() else { panic!("expected mounted Read grammar") };
    let verifier = GrammarVerifier::new(
        TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap(),
        GrammarUnderTest::Lark(std::sync::Arc::unwrap_or_clone(grammar)),
    ).unwrap();
    for (lo, hi, valid) in [(None, None, true), (Some(1), Some(2), true),
        (Some(2), None, false), (None, Some(1), false), (Some(0), Some(2), false),
        (Some(2), Some(1), false)] {
        let span = LineSpanSpec { path: path.clone(), lo, hi };
        let excerpt = FileSpanExcerpt {
            path: path.clone(), lo: 0, hi: 0, total_lines: 0, numbered_text: String::new(),
            raw_text: String::new(), no_final_newline: false, first_lossy_line: None, scope_breadcrumb: None,
        };
        let mut bodies = Vec::new();
        let result = build_pinned_file_excerpt(span.clone(), excerpt, None, |body| {
            bodies.push(body.to_owned());
            BytePlusOneBpeEncoder.encode_plain(body)
        });
        if !valid {
            assert!(matches!(result, Err(ModelVisibleToolError::InvalidFoldScript { .. })));
            assert!(bodies.is_empty());
            continue;
        }
        let ContextNode::PinnedFileExcerpt { wire_text, .. } = result.unwrap() else { panic!("expected pin") };
        assert_eq!(wire_text, r#"[pinned "src/a\nb].rs": no lines (of 0)]"#);
        assert!(verifier.verify_string_greedy(&bodies[0]).unwrap().is_accepted());
        let ExoToolCall::Read(decoded) = crate::parse_channel_payload(portia_core::exo::ExoWireProfile::LegacyJson, ExoChannel::Read, &bodies[0]).unwrap() else { panic!("expected Read") };
        assert_eq!(decoded.spans.as_slice(), &[span]);
    }
}

fn prune_matching_turns_preserving_receipts(
    nodes: Vec<ContextNode>,
    mut should_prune: impl FnMut(TurnId) -> bool,
    encode_plain: &mut impl FnMut(&str) -> Result<InklingPlainBpeTokens, ModelVisibleToolError>,
) -> Result<Vec<ContextNode>, ModelVisibleToolError> {
    let mut next_nodes = Vec::with_capacity(nodes.len());
    let mut harvested_receipts: Vec<String> = Vec::new();

    for node in nodes {
        match node {
            ContextNode::TurnRecord(rec) => {
                if should_prune(rec.turn_id) {
                    if let Some(receipt) = format_mutating_turn_receipt(&rec) {
                        push_unique_receipts(&mut harvested_receipts, std::iter::once(receipt));
                    }
                } else {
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

    if !harvested_receipts.is_empty() {
        if let Some(existing_idx) = next_nodes
            .iter()
            .position(|n| matches!(n, ContextNode::FoldedSection { .. }) && !is_preserved_ipc_node(n))
        {
            let mut merged_receipts = extract_existing_receipt_lines(&next_nodes[existing_idx]);
            push_unique_receipts(&mut merged_receipts, harvested_receipts);
            if let ContextNode::FoldedSection {
                title,
                markdown_body,
                ..
            } = &next_nodes[existing_idx]
            {
                let non_receipt_lines: Vec<&str> = markdown_body
                    .lines()
                    .filter(|l| !is_receipt_line(l))
                    .collect();
                let mut rebuilt_body = merged_receipts.join("\n");
                let rest = non_receipt_lines.join("\n");
                if !rest.trim().is_empty() {
                    rebuilt_body.push('\n');
                    rebuilt_body.push_str(&rest);
                }
                next_nodes[existing_idx] =
                    build_synthetic_fold_section_node(title.clone(), rebuilt_body, encode_plain)?;
            }
        } else {
            let receipt_node = build_synthetic_fold_section_node(
                "Workspace Receipts".to_string(),
                harvested_receipts.join("\n"),
                encode_plain,
            )?;
            let header_prefix_len = next_nodes
                .iter()
                .take_while(|n| {
                    matches!(
                        n,
                        ContextNode::Byte0System { .. } | ContextNode::UserGoal { .. }
                    )
                })
                .count();
            next_nodes.insert(header_prefix_len, receipt_node);
        }
    }

    Ok(next_nodes)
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
    mut encode_plain: impl FnMut(&str) -> Result<InklingPlainBpeTokens, ModelVisibleToolError>,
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
                    working = prune_matching_turns_preserving_receipts(
                        working,
                        |tid| tid == *target,
                        &mut encode_plain,
                    )?;
                }
                TurnSelector::RangeInclusive { from, to } => {
                    working = prune_matching_turns_preserving_receipts(
                        working,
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
                            | ContextNode::PinnedFileExcerpt { .. } => None,
                        })
                        .collect();
                    let prune_count = live_turn_ids.len().saturating_sub(*keep_last);
                    let to_prune = &live_turn_ids[..prune_count];
                    working = prune_matching_turns_preserving_receipts(
                        working,
                        |tid| to_prune.contains(&tid),
                        &mut encode_plain,
                    )?;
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
                            let ch = rec.outcome.channel().as_str();
                            let sliced_wire = crate::types::normalize_exo_wire_body(&format!(
                                "[{} op={ch} kv=sliced]\n[sliced {}:{}-{} (of {})]\n{}",
                                rec.turn_id,
                                excerpt.path,
                                excerpt.lo,
                                excerpt.hi,
                                excerpt.total_lines,
                                excerpt.numbered_text
                            ));
                            let obs_bpe = encode_plain(&sliced_wire)?;
                            rec.obs_wire_text = sliced_wire;
                            rec.obs_tokens =
                                FramedWireTokens::frame_role_text(ExoRoleEnvelope::Tool, &obs_bpe);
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
                let mut retained_receipts: Vec<String> = Vec::new();
                let mut retained_prior_notes: Vec<(String, String)> = Vec::new();
                let retain_prior_notes =
                    !spec.sections.is_empty() || !spec.pinned_files.is_empty();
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
                            } else {
                                push_unique_receipts(
                                    &mut retained_receipts,
                                    extract_existing_receipt_lines(&other),
                                );
                                if retain_prior_notes {
                                    if let ContextNode::FoldedSection {
                                        title,
                                        markdown_body,
                                        ..
                                    } = other
                                    {
                                        let pure_note = markdown_body
                                            .lines()
                                            .filter(|l| !is_receipt_line(l))
                                            .collect::<Vec<_>>()
                                            .join("\n");
                                        let trimmed_note = pure_note.trim();
                                        let overwritten_by_new =
                                            spec.sections.iter().any(|(nt, _)| {
                                                nt.trim().eq_ignore_ascii_case(title.trim())
                                            });
                                        if !overwritten_by_new
                                            && (title.trim() != "Workspace Receipts"
                                                || !trimmed_note.is_empty())
                                        {
                                            if let Some((_, existing_body)) = retained_prior_notes
                                                .iter_mut()
                                                .find(|(et, _)| {
                                                    et.trim().eq_ignore_ascii_case(title.trim())
                                                })
                                            {
                                                *existing_body = trimmed_note.to_string();
                                            } else {
                                                retained_prior_notes
                                                    .push((title, trimmed_note.to_string()));
                                            }
                                        }
                                    }
                                }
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
                            } else if let Some(receipt) = format_mutating_turn_receipt(&rec) {
                                push_unique_receipts(
                                    &mut retained_receipts,
                                    std::iter::once(receipt),
                                );
                            }
                        }
                    }
                }

                let mut sections_to_emit = retained_prior_notes;
                sections_to_emit.extend(spec.sections);
                if !retained_receipts.is_empty() {
                    let receipts_block = retained_receipts.join("\n");
                    if let Some((_, first_body)) = sections_to_emit.first_mut() {
                        if first_body.trim().is_empty() {
                            *first_body = receipts_block;
                        } else {
                            *first_body = format!("{receipts_block}\n{first_body}");
                        }
                    } else {
                        sections_to_emit
                            .push(("Workspace Receipts".to_string(), receipts_block));
                    }
                }

                for (title, markdown_body) in sections_to_emit {
                    body_before_tail.push(build_synthetic_fold_section_node(
                        title,
                        markdown_body,
                        &mut encode_plain,
                    )?);
                }

                for (path, lo, hi) in spec.pinned_files {
                    let requested = pinned_read_span(path, lo, hi);
                    let excerpt = pin_resolver(&requested)?;
                    body_before_tail.push(build_pinned_file_excerpt(
                        requested,
                        excerpt,
                        None,
                        &mut encode_plain,
                    )?);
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
        super::snapshot_cursor::invalidate_node_snapshots(node, same_pre_boundary);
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
