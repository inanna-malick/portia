//! On-policy & teacher-forced `ModePlan(mode)` calibration stepping (`step_calibration_plan`)
//! and complete-sentence close-newline boundary detection (`plan_ended_complete_sentence`).

use super::forced::select_competitor_token_id;
use super::types::{CalibrationPlanMode, CapturedPlanStepRow};
use crate::error::{CalibrationError, Result};
use crate::stdio_client::{CaptureRequest, CapturedLayerState, WorkerTransport};
use portia_core::coords::LayerMap;
use portia_core::bpe::heal_delimiter_crossing;
use portia_core::relay::{RelayPhase, PLAN_BODY_SINGLE_LINE_LARK};
use portia_core::{CartridgeBank, GrammarCartridgeSpec, Mode, PenOwner};

#[inline]
fn is_cjk_or_kana(c: char) -> bool {
    matches!(
        c,
        '\u{3040}'..='\u{30FF}'
            | '\u{31F0}'..='\u{31FF}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{AC00}'..='\u{D7AF}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{FF65}'..='\u{FF9F}'
            | '\u{20000}'..='\u{2FA1F}'
    )
}

#[inline]
fn plan_char_display_width(c: char) -> usize {
    if is_cjk_or_kana(c) || matches!(c, '\u{3000}'..='\u{303F}' | '\u{FF01}'..='\u{FF60}') {
        2
    } else {
        1
    }
}

/// Returns `true` when `raw_plan` has accumulated `>= 14` display-width units (weighting CJK/kana
/// and fullwidth punctuation as `2` units) and just finished a complete sentence ending in ASCII
/// or fullwidth punctuation after a `>= 2`-char tail word (or a 1-char CJK/kana tail word before
/// `'。'/'！'/'？'`, excluding numbered list/decimal prefixes such as `"1."`, `"2."`, or `"v1.2."`).
#[must_use]
pub fn plan_ended_complete_sentence(raw_plan: &str) -> bool {
    let width: usize = raw_plan.chars().map(plan_char_display_width).sum();
    if width < 14 {
        return false;
    }
    let ended_cjk_punct = raw_plan.ends_with(['。', '！', '？']);
    let Some(stripped) = raw_plan.strip_suffix(['.', '。', '!', '?', '！', '？']) else {
        return false;
    };
    let unquoted = stripped.trim_end_matches([
        '"', '\'', '`', ')', ']', '”', '’', '」', '』', '）', '】',
    ]);
    let tail_word: String = unquoted
        .chars()
        .rev()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect();
    let long_enough = tail_word.chars().count() >= 2
        || (ended_cjk_punct && tail_word.chars().any(is_cjk_or_kana));
    long_enough && tail_word.chars().any(char::is_alphabetic)
}

pub(super) struct PlanCalibrationOutcome {
    pub(super) generated_plan_line: String,
    pub(super) consumed_text: String,
    pub(super) plan_rows: Vec<CapturedPlanStepRow>,
    pub(super) remaining_post_plan_framing: String,
    pub(super) last_layers: LayerMap<CapturedLayerState>,
    pub(super) last_top_ids: Vec<u32>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_calibration_plan<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    mode: Mode,
    plan_res: CartridgeBank,
    newline_id: u32,
    plan_mode: CalibrationPlanMode,
    capture: &CaptureRequest,
    mut prev_layers: LayerMap<CapturedLayerState>,
    mut prev_top_ids: Vec<u32>,
    plan_ids: &mut Vec<u32>,
) -> Result<PlanCalibrationOutcome> {
    let post_plan = format!("{}\n", mode.route_tag().open_tag());
    match plan_mode {
        CalibrationPlanMode::TeacherForced {
            plan_line,
            plan_tokens,
            ..
        } => {
            let consumed_text: String = plan_tokens.iter().map(|(_, piece)| piece.as_str()).collect();
            let Some((line, _)) = consumed_text.split_once('\n') else {
                return Err(portia_core::CoreProtocolError::BoundaryViolation("forced plan lacks closing newline".into()).into());
            };
            let final_piece = plan_tokens.last().expect("newline requires a token").1.as_str();
            let split = heal_delimiter_crossing(final_piece, "\n", &post_plan)?;
            let Some(split) = split.filter(|_| !consumed_text[..consumed_text.len()-final_piece.len()].contains('\n')) else {
                return Err(portia_core::CoreProtocolError::BoundaryViolation("forced plan closes before final token".into()).into());
            };
            if line.trim().is_empty() || line.trim() != plan_line.trim() {
                return Err(portia_core::CoreProtocolError::BoundaryViolation("forced plan tokens disagree with declared line".into()).into());
            }
            let mut plan_rows = Vec::with_capacity(plan_tokens.len());
            for (step_index, (tid, piece)) in plan_tokens.into_iter().enumerate() {
                let is_close = piece.split_once('\n').is_some_and(|(head, _)| head.trim().is_empty());
                let comp = select_competitor_token_id(&prev_top_ids, tid, tid);
                plan_rows.push(CapturedPlanStepRow {
                    step_index,
                    is_close_boundary: is_close,
                    sampled_token_id: tid,
                    target_token_id: tid,
                    competitor_token_id: comp,
                    top_token_ids: prev_top_ids.clone(),
                    token_piece: piece,
                    preceding_layers: prev_layers,
                });
                let out = worker.consume_token(plan_res, PenOwner::PayloadPen, tid, capture)?;
                super::verify_consumed_id(tid, &out.token_ids)?;
                prev_layers = out.captured_layers;
                prev_top_ids = out.top_token_ids;
                plan_ids.push(tid);
            }
            Ok(PlanCalibrationOutcome {
                generated_plan_line: plan_line.trim().to_string(),
                consumed_text,
                plan_rows,
                remaining_post_plan_framing: split.remaining_framing_to_prefill,
                last_layers: prev_layers,
                last_top_ids: prev_top_ids,
            })
        }
        CalibrationPlanMode::OnPolicy { decode_policy } => {
            let mut consumed_text = String::new();
            let mut remaining_post_plan_framing = post_plan.clone();
            let mut terminated_with_newline = false;
            let mut plan_rows = Vec::new();

            for step_i in 0..decode_policy.max_payload_tokens {
                let gspec = (step_i == 0).then(|| {
                    GrammarCartridgeSpec::lark(PLAN_BODY_SINGLE_LINE_LARK)
                });
                let sampled = worker.sample_token(
                    plan_res,
                    PenOwner::PayloadPen,
                    RelayPhase::PlanBody,
                    None,
                    gspec,
                    None,
                )?;
                let cur_top = if !sampled.top_token_ids.is_empty() {
                    sampled.top_token_ids.clone()
                } else {
                    prev_top_ids.clone()
                };
                let delim_split = heal_delimiter_crossing(&sampled.token_piece, "\n", &post_plan)?;

                // Whitespace-only head at a natural plan close, including a fused space and newline.
                if let Some(split) = delim_split.as_ref().filter(|split| split.head_before_delimiter.trim().is_empty()) {
                    let (consume_id, consumed_piece) = (sampled.token_id, sampled.token_piece.as_str());
                    let comp = select_competitor_token_id(&cur_top, sampled.token_id, consume_id);
                    plan_rows.push(CapturedPlanStepRow {
                        step_index: step_i,
                        is_close_boundary: true,
                        sampled_token_id: sampled.token_id,
                        target_token_id: consume_id,
                        competitor_token_id: comp,
                        top_token_ids: cur_top,
                        token_piece: consumed_piece.to_string(),
                        preceding_layers: prev_layers,
                    });
                    let out = worker.consume_token(plan_res, PenOwner::PayloadPen, consume_id, capture)?;
                    super::verify_consumed_id(consume_id, &out.token_ids)?;
                    prev_layers = out.captured_layers;
                    prev_top_ids = out.top_token_ids;
                    remaining_post_plan_framing = split.remaining_framing_to_prefill.clone();
                    plan_ids.push(consume_id);
                    consumed_text.push_str(consumed_piece);
                    terminated_with_newline = true;
                    break;
                }

                // Counterfactual ramble after a complete sentence (`>= 14` chars ending `.`/`。`/`!`/`?`):
                if step_i > 0
                    && sampled.token_id != newline_id
                    && plan_ended_complete_sentence(&consumed_text)
                {
                    plan_rows.push(CapturedPlanStepRow {
                        step_index: step_i,
                        is_close_boundary: true,
                        sampled_token_id: sampled.token_id,
                        target_token_id: newline_id,
                        competitor_token_id: sampled.token_id,
                        top_token_ids: cur_top,
                        token_piece: "\n".to_string(),
                        preceding_layers: prev_layers,
                    });
                    let out = worker.consume_token(
                        plan_res,
                        PenOwner::PayloadPen,
                        newline_id,
                        capture,
                    )?;
                    super::verify_consumed_id(newline_id, &out.token_ids)?;
                    prev_layers = out.captured_layers;
                    prev_top_ids = out.top_token_ids;
                    plan_ids.push(newline_id);
                    consumed_text.push('\n');
                    terminated_with_newline = true;
                    break;
                }

                // Fused non-empty head + `\n` (`"text.\n"`): cursor before `"text."` was mid-sentence!
                if let Some(split) = delim_split {
                    let (consume_id, consumed_piece) = (sampled.token_id, sampled.token_piece.as_str());
                    consumed_text.push_str(consumed_piece);
                    let comp = select_competitor_token_id(&cur_top, sampled.token_id, consume_id);
                    plan_rows.push(CapturedPlanStepRow {
                        step_index: step_i,
                        is_close_boundary: false,
                        sampled_token_id: sampled.token_id,
                        target_token_id: consume_id,
                        competitor_token_id: comp,
                        top_token_ids: cur_top,
                        token_piece: consumed_piece.to_owned(),
                        preceding_layers: prev_layers,
                    });
                    let out = worker.consume_token(plan_res, PenOwner::PayloadPen, consume_id, capture)?;
                    super::verify_consumed_id(consume_id, &out.token_ids)?;
                    prev_layers = out.captured_layers;
                    prev_top_ids = out.top_token_ids;
                    remaining_post_plan_framing = split.remaining_framing_to_prefill;
                    plan_ids.push(consume_id);
                    terminated_with_newline = true;
                    break;
                }

                // Ordinary mid-sentence interior token (`is_close_boundary = false`):
                let comp =
                    select_competitor_token_id(&cur_top, sampled.token_id, sampled.token_id);
                consumed_text.push_str(&sampled.token_piece);
                plan_rows.push(CapturedPlanStepRow {
                    step_index: step_i,
                    is_close_boundary: false,
                    sampled_token_id: sampled.token_id,
                    target_token_id: sampled.token_id,
                    competitor_token_id: comp,
                    top_token_ids: cur_top,
                    token_piece: sampled.token_piece,
                    preceding_layers: prev_layers,
                });
                let out = worker.consume_token(
                    plan_res,
                    PenOwner::PayloadPen,
                    sampled.token_id,
                    capture,
                )?;
                super::verify_consumed_id(sampled.token_id, &out.token_ids)?;
                prev_layers = out.captured_layers;
                prev_top_ids = out.top_token_ids;
                plan_ids.push(sampled.token_id);
            }

            let trimmed = consumed_text.split('\n').next().unwrap_or_default().trim().to_owned();
            if trimmed.is_empty() {
                return Err(CalibrationError::EmptyGeneratedPlan.into());
            }
            if !terminated_with_newline {
                let out =
                    worker.consume_token(plan_res, PenOwner::PayloadPen, newline_id, capture)?;
                super::verify_consumed_id(newline_id, &out.token_ids)?;
                prev_layers = out.captured_layers;
                prev_top_ids = out.top_token_ids;
                plan_ids.push(newline_id);
                consumed_text.push('\n');
            }
            Ok(PlanCalibrationOutcome {
                generated_plan_line: trimmed,
                consumed_text,
                plan_rows,
                remaining_post_plan_framing,
                last_layers: prev_layers,
                last_top_ids: prev_top_ids,
            })
        }
    }
}
