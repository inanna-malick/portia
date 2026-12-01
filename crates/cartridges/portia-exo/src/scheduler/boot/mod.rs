//! Dual `ForkBootMode` (`DoorwayFresh` `< 450`-token Charter ⊥ `CachedClone` + Turn-1 `BOOT_TRIM`
//! `SpliceKvSlot`), Byte-0 root initialization, and disjoint sibling `OwnedPathSet` validation.

use super::bpe_encoder::PlainBpeEncoder;
use super::{ActorNodeId, SchedulerError};
use crate::automaton::{
    ExoActorRole, ExoEpisodeState, ExoEpistemicState, SessionAccessMode, WorktreePosture,
};
use crate::dom::{
    compute_collar4_splice_plan, evaluate_fold_program, flatten_token_tape, ContextNode,
    ContextTree, FoldExpr, FoldProgram, FoldStmt,
};
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::sandbox::{GuestExecPort, GuestOp, GuestOpReply, JjSandbox};
use crate::types::{
    normalize_exo_wire_body, FileSpanExcerpt, LineSpanSpec, NonEmptyVec, OwnedPathSet, ReadRequest,
    SubtaskSpec, WorkspaceLease, WorkspaceRelPath,
};
use portia_core::exo::{
    ExoForkKind, ExoRoleEnvelope, FramedWireTokens, KvSlotId, InklingPlainBpeTokens, ReplaySuffixSpan, SnapshotId,
    TmlReasoningEffort, DEFAULT_EXO_KERNEL_CARD, EXO_TOOL_DECLARE_XML, TOK_CONTENT_THINKING, TOK_END_MESSAGE,
    TOK_MESSAGE_MODEL,
};
use portia_core::hylo::{CollapsibleExt, RoseFrame, RoseTree};
use portia_core::{CartridgeBank, ExoRoleStance, KvPrefillDisposition, NormalizedWireChunk, PenOwner};
use portia_runtime::{CaptureRequest, RuntimeError, SplicedKvSlotOutcome, WorkerFatalError, WorkerTransport};

/// Default upper bound (`4,096` exact BPE tokens on H200) on a `DoorwayFresh` subagent `Charter`
/// (`RunResourceProfile::doorway_charter_max_tokens`).
pub const EXO_DOORWAY_CHARTER_MAX_TOKENS: usize = 4_096;

///Prefill validated [`FramedWireTokens`] directly via `worker.prefill_token_batches` (`ADR-12`:
/// `0` Python string re-tokenization drift), falling back to `worker.prefill` strictly when a
/// unit-test mock worker returns `WorkerFatalError::UnsupportedTokenBatchReplay`.
pub(crate) fn prefill_framed_tokens_or_fallback<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    bank: CartridgeBank,
    pen: PenOwner,
    tokens: &FramedWireTokens,
    fallback_wire: String,
    disposition: KvPrefillDisposition,
) -> Result<(), SchedulerError> {
    let batch = tokens.as_slice().to_vec();
    match worker.prefill_token_batches(bank, pen, std::slice::from_ref(&batch), disposition) {
        Ok(()) => Ok(()),
        Err(RuntimeError::WorkerFatal(WorkerFatalError::UnsupportedTokenBatchReplay)) => {
            worker.prefill(
                bank,
                pen,
                NormalizedWireChunk::from_user_prompt_envelope(fallback_wire),
                disposition,
                &CaptureRequest::none(),
            )?;
            Ok(())
        }
        Err(other) => Err(other.into()),
    }
}

pub(crate) fn encode_plain_internal(
    bpe_encoder: &dyn PlainBpeEncoder,
    text: &str,
) -> Result<InklingPlainBpeTokens, HarnessInternalError> {
    bpe_encoder
        .encode_plain(text)
        .map_err(|err| HarnessInternalError::Tokenizer {
            detail: err.to_string(),
        })
}

/// Count live collapsible [`ContextNode::TurnRecord`] nodes inside `tree`.
#[must_use]
pub fn count_turn_records_in_tree(tree: &ContextTree) -> u32 {
    tree.collapse_frames(|RoseFrame { label, children }| {
        let own = u32::from(matches!(label, ContextNode::TurnRecord(_)));
        children.into_iter().fold(own, u32::saturating_add)
    })
}

/// Compute the maximum `turn_id.0 + 1` across all nodes of `tree` (including nested subtrees).
#[must_use]
pub fn max_next_turn_id_in_tree(tree: &ContextTree) -> u32 {
    tree.collapse_frames(|RoseFrame { label, children }| {
        let own = match label {
            ContextNode::TurnRecord(rec) => rec.turn_id.0.saturating_add(1),
            ContextNode::RootSession
            | ContextNode::Byte0System { .. }
            | ContextNode::UserGoal { .. }
            | ContextNode::FoldedSection { .. }
            | ContextNode::PinnedFileExcerpt { .. } => 0,
        };
        children.into_iter().fold(own, u32::max)
    })
}

/// Estimate BPE token count conservatively (`max(whitespace_words * 4 / 3, utf8_bytes / 4)`).
#[must_use]
pub fn estimate_charter_tokens(text: &str) -> usize {
    let word_est = text.split_whitespace().count().saturating_mul(4).div_ceil(3);
    let byte_est = text.len().div_ceil(4);
    word_est.max(byte_est)
}

fn is_horizontal_rule_line(trimmed: &str) -> bool {
    let bytes = trimmed.as_bytes();
    bytes.len() >= 3
        && (bytes.iter().all(|&b| b == b'-')
            || bytes.iter().all(|&b| b == b'*')
            || bytes.iter().all(|&b| b == b'='))
}

fn starts_numbered_or_lettered_clause(trimmed: &str) -> bool {
    if let Some(rest) = trimmed.strip_prefix('(') {
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        if (1..=4).contains(&digits) {
            let after = &rest[digits..];
            if after.starts_with(") ") || after.starts_with(")\t") {
                return true;
            }
        }
        if rest.len() >= 3
            && rest.as_bytes()[0].is_ascii_alphabetic()
            && (rest[1..].starts_with(") ") || rest[1..].starts_with(")\t"))
        {
            return true;
        }
        return false;
    }

    let digits = trimmed.bytes().take_while(u8::is_ascii_digit).count();
    if (1..=4).contains(&digits) {
        let after = &trimmed[digits..];
        if after.starts_with(". ")
            || after.starts_with(".\t")
            || after.starts_with(") ")
            || after.starts_with(")\t")
        {
            return true;
        }
    }

    trimmed.len() >= 3
        && trimmed.as_bytes()[0].is_ascii_lowercase()
        && (trimmed[1..].starts_with(") ") || trimmed[1..].starts_with(")\t"))
}

fn starts_new_clause_line(trimmed: &str) -> bool {
    trimmed.starts_with('#')
        || trimmed.starts_with("- ")
        || trimmed.starts_with("* ")
        || trimmed.starts_with("+ ")
        || trimmed.starts_with("• ")
        || starts_numbered_or_lettered_clause(trimmed)
        || trimmed.starts_with("Charter from ")
        || trimmed.starts_with("Stance: ")
        || trimmed.starts_with("Owned paths: ")
        || trimmed.starts_with("Contract: ")
        || trimmed.starts_with("@scaffold diff:")
}

/// Segment `goal_or_charter_text` into specification clauses (headings, numbered/bulleted items,
/// structured `DoorwayCharter` fields, and blank-line-separated paragraphs while keeping fenced
/// code blocks intact) and return half-open `(start_tok, end_tok)` BPE token spans offset by
/// `prefix_offset` (`D5`).
#[must_use]
pub fn extract_clause_token_spans(
    prefix_offset: usize,
    goal_or_charter_text: &str,
    encoder: &dyn PlainBpeEncoder,
) -> Vec<(usize, usize)> {
    if goal_or_charter_text.trim().is_empty() {
        return Vec::new();
    }
    let Ok(full_tokens) = encoder.encode_plain(goal_or_charter_text) else {
        return Vec::new();
    };
    let full_tok_len = full_tokens.len();
    if full_tok_len == 0 {
        return Vec::new();
    }

    let mut raw_byte_spans: Vec<(usize, usize)> = Vec::new();
    let mut open_span: Option<(usize, usize)> = None;
    let mut active_fence: Option<&'static str> = None;
    let mut byte_cursor = 0usize;

    for raw_line in goal_or_charter_text.split_inclusive('\n') {
        let line_start = byte_cursor;
        let line_end = byte_cursor + raw_line.len();
        byte_cursor = line_end;
        let trimmed = raw_line.trim();

        if let Some(fence_marker) = active_fence {
            open_span = Some(match open_span {
                Some((s, _)) => (s, line_end),
                None => (line_start, line_end),
            });
            if trimmed.starts_with(fence_marker) {
                active_fence = None;
            }
            continue;
        }

        if trimmed.starts_with("```") {
            active_fence = Some("```");
            open_span = Some(match open_span {
                Some((s, _)) => (s, line_end),
                None => (line_start, line_end),
            });
            continue;
        }
        if trimmed.starts_with("~~~") {
            active_fence = Some("~~~");
            open_span = Some(match open_span {
                Some((s, _)) => (s, line_end),
                None => (line_start, line_end),
            });
            continue;
        }

        if trimmed.is_empty() || is_horizontal_rule_line(trimmed) {
            if let Some(span) = open_span.take() {
                raw_byte_spans.push(span);
            }
            continue;
        }

        if starts_new_clause_line(trimmed) {
            if let Some(span) = open_span.take() {
                raw_byte_spans.push(span);
            }
            open_span = Some((line_start, line_end));
        } else {
            open_span = Some(match open_span {
                Some((s, _)) => (s, line_end),
                None => (line_start, line_end),
            });
        }
    }
    if let Some(span) = open_span.take() {
        raw_byte_spans.push(span);
    }

    let mut token_spans: Vec<(usize, usize)> = Vec::with_capacity(raw_byte_spans.len());
    let mut prev_hi = 0usize;

    for (raw_s, raw_e) in raw_byte_spans {
        let slice = &goal_or_charter_text[raw_s..raw_e];
        let trimmed_start_slice = slice.trim_start();
        if trimmed_start_slice.is_empty() {
            continue;
        }
        let lead_ws = slice.len() - trimmed_start_slice.len();
        let trimmed_both = trimmed_start_slice.trim_end();
        let trail_ws = trimmed_start_slice.len() - trimmed_both.len();
        let byte_lo = raw_s + lead_ws;
        let byte_hi = raw_e.saturating_sub(trail_ws);
        if byte_lo >= byte_hi {
            continue;
        }

        let rel_lo = if byte_lo == 0 {
            0
        } else {
            encoder
                .encode_plain(&goal_or_charter_text[..byte_lo])
                .map_or(0, |t| t.len())
                .min(full_tok_len)
        };
        let rel_hi = if byte_hi >= goal_or_charter_text.len() {
            full_tok_len
        } else {
            encoder
                .encode_plain(&goal_or_charter_text[..byte_hi])
                .map_or(full_tok_len, |t| t.len())
                .min(full_tok_len)
        };

        let lo = rel_lo.max(prev_hi);
        let hi = rel_hi.max(lo);
        if hi > lo {
            token_spans.push((prefix_offset + lo, prefix_offset + hi));
            prev_hi = hi;
        }
    }

    if token_spans.is_empty() {
        token_spans.push((prefix_offset, prefix_offset + full_tok_len));
    }
    token_spans
}

/// Extract coalesced [`ReplaySuffixSpan`]s from `parent_context_tree`, substituting
/// `CartridgeBank::ExoRole(child_role_stance)` onto `ExoRole(_)` spans (and retained
/// `<|content_thinking|>` prefixes inside `TurnRecord`s) for cross-role `CachedClone` (`D3`).
#[must_use]
pub fn build_cross_role_reprefill_spans(
    parent_context_tree: &ContextTree,
    child_role_stance: ExoRoleStance,
) -> Vec<ReplaySuffixSpan> {
    let target_role_bank = CartridgeBank::ExoRole(child_role_stance);
    let remap_bank = |bank: CartridgeBank| match bank {
        CartridgeBank::ExoRole(_) => target_role_bank,
        other @ (CartridgeBank::Base
        | CartridgeBank::ThinkingStance
        | CartridgeBank::OrientTrunk
        | CartridgeBank::ModePlan(_)
        | CartridgeBank::ModePayload(_)
        | CartridgeBank::ExoPlan(_)
        | CartridgeBank::ExoPayload(_)
        | CartridgeBank::PrefillSegment(_)) => other,
    };

    let raw_spans: Vec<ReplaySuffixSpan> =
        parent_context_tree.collapse_frames(|RoseFrame { label, children }| {
            let mut segs: Vec<ReplaySuffixSpan> = Vec::new();
            let mut push_seg = |bank: CartridgeBank, pen: PenOwner, toks: &[u32]| {
                if !toks.is_empty() {
                    segs.push(ReplaySuffixSpan {
                        bank,
                        pen,
                        token_ids: toks.to_vec(),
                    });
                }
            };
            match label {
                ContextNode::RootSession => {}
                ContextNode::Byte0System { tokens, bank, .. }
                | ContextNode::UserGoal { tokens, bank, .. } => {
                    let b = remap_bank(bank);
                    push_seg(b, b.default_pen_owner(), tokens.as_slice());
                }
                ContextNode::FoldedSection { tokens, .. } | ContextNode::PinnedFileExcerpt { tokens, .. } => {
                    push_seg(CartridgeBank::Base, PenOwner::HarnessPen, tokens.as_slice());
                }
                ContextNode::TurnRecord(rec) => {
                    if !rec.action_spans.is_empty() {
                        for sp in &rec.action_spans {
                            push_seg(remap_bank(sp.bank), sp.pen, &sp.token_ids);
                        }
                    } else {
                        let toks = rec.action_tokens.as_slice();
                        if !rec.is_thinking_stripped()
                            && toks.len() >= 3
                            && toks[0] == TOK_MESSAGE_MODEL
                            && toks[1] == TOK_CONTENT_THINKING
                        {
                            if let Some(end_rel) = toks[2..].iter().position(|&t| t == TOK_END_MESSAGE) {
                                let think_split = 2 + end_rel;
                                push_seg(target_role_bank, PenOwner::PayloadPen, &toks[..think_split]);
                                push_seg(remap_bank(rec.action_bank), rec.action_pen, &toks[think_split..]);
                            } else {
                                push_seg(remap_bank(rec.action_bank), rec.action_pen, toks);
                            }
                        } else {
                            push_seg(remap_bank(rec.action_bank), rec.action_pen, toks);
                        }
                    }
                    let ob = remap_bank(rec.obs_bank);
                    push_seg(ob, ob.default_pen_owner(), rec.obs_tokens.as_slice());
                }
            }
            for child_segs in children {
                segs.extend(child_segs);
            }
            segs
        });

    let mut coalesced: Vec<ReplaySuffixSpan> = Vec::with_capacity(raw_spans.len());
    for span in raw_spans {
        if let Some(last) = coalesced.last_mut() {
            if last.bank == span.bank && last.pen == span.pen {
                last.token_ids.extend_from_slice(&span.token_ids);
                continue;
            }
        }
        coalesced.push(span);
    }
    coalesced
}

fn exact_bpe_len(text: &str, encoder: Option<&dyn PlainBpeEncoder>) -> usize {
    match encoder {
        Some(enc) => enc
            .encode_plain(&normalize_exo_wire_body(text))
            .map_or_else(|_| estimate_charter_tokens(text), |t| t.len()),
        None => estimate_charter_tokens(text),
    }
}

fn truncate_to_exact_bpe_budget(
    raw: &str,
    max_tokens: usize,
    encoder: Option<&dyn PlainBpeEncoder>,
) -> (String, usize) {
    let target = max_tokens.max(16);
    let safe_full = normalize_exo_wire_body(raw);
    let full_len = exact_bpe_len(&safe_full, encoder);
    if full_len < target {
        return (safe_full, full_len);
    }

    let mut out = String::new();
    let mut out_toks = 0usize;
    for line in safe_full.lines() {
        let candidate = if out.is_empty() {
            line.to_string()
        } else {
            format!("{out}\n{line}")
        };
        let cand_toks = exact_bpe_len(&candidate, encoder);
        if cand_toks >= target {
            break;
        }
        out = candidate;
        out_toks = cand_toks;
    }

    if out.is_empty() {
        let chars: Vec<char> = safe_full.chars().collect();
        let mut lo = 1usize;
        let mut hi = chars.len();
        let mut best = String::new();
        let mut best_toks = 0usize;
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            let cand: String = chars[..mid].iter().collect();
            let toks = exact_bpe_len(&cand, encoder);
            if toks < target {
                best = cand;
                best_toks = toks;
                lo = mid + 1;
            } else if mid == 1 {
                break;
            } else {
                hi = mid - 1;
            }
        }
        return (best, best_toks);
    }

    (out, out_toks)
}

mod leases;
pub use leases::{
    find_overlapping_owned_path, validate_disjoint_fork_leases, validate_disjoint_grouped_sibling_leases,
    validate_disjoint_sibling_leases, AttenuatedChildLease,
};
mod charter;
pub use charter::{
    build_subagent_charter, build_subagent_charter_for_fork, build_subagent_charter_with_bpe,
    BuiltSubagentCharter, DoorwayCharter,
};
mod slots;
pub(super) use slots::read_pin_excerpt;
pub use slots::{
    boot_cached_clone_child, boot_doorway_fresh_child, boot_root_actor_slot, resolve_fold_pin_cache,
    ChildCloneBootOutcome, ClonedKvLineage,
};
