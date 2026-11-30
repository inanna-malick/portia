//! On-policy & teacher-forced `ModePlan(mode)` calibration stepping (`step_calibration_plan`)
//! and complete-sentence close-newline boundary detection (`plan_ended_complete_sentence`).

use super::forced::select_competitor_token_id;
use super::types::{CalibrationPlanMode, CapturedPlanStepRow};
use crate::error::{CalibrationError, Result};
use crate::stdio_client::{CaptureRequest, CapturedLayerState, WorkerTransport};
use portia_core::coords::LayerMap;
use portia_core::bpe::{heal_delimiter_crossing, TOKEN_NEWLINE};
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
    plan_mode: CalibrationPlanMode,
    capture: &CaptureRequest,
    mut prev_layers: LayerMap<CapturedLayerState>,
    mut prev_top_ids: Vec<u32>,
    span1_tids: &mut Vec<u32>,
) -> Result<PlanCalibrationOutcome> {
    let post_plan = format!("</think>\n{}\n", mode.route_tag().open_tag());
    match plan_mode {
        CalibrationPlanMode::TeacherForced {
            plan_line,
            plan_tokens,
        } => {
            let mut plan_rows = Vec::with_capacity(plan_tokens.len());
            for (step_index, (tid, piece)) in plan_tokens.into_iter().enumerate() {
                let is_close = tid == TOKEN_NEWLINE || piece == "\n";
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
                prev_layers = out.captured_layers;
                prev_top_ids = out.top_token_ids;
                span1_tids.push(tid);
            }
            Ok(PlanCalibrationOutcome {
                generated_plan_line: plan_line.trim().to_string(),
                consumed_text: plan_rows.iter().map(|row| row.token_piece.as_str()).collect(),
                plan_rows,
                remaining_post_plan_framing: post_plan,
                last_layers: prev_layers,
                last_top_ids: prev_top_ids,
            })
        }
        CalibrationPlanMode::OnPolicy { max_plan_tokens } => {
            let mut consumed_text = String::new();
            let mut remaining_post_plan_framing = post_plan.clone();
            let mut terminated_with_newline = false;
            let mut plan_rows = Vec::new();

            for step_i in 0..max_plan_tokens.max(1) {
                let gspec = (step_i == 0).then(|| {
                    GrammarCartridgeSpec::LarkGrammar(PLAN_BODY_SINGLE_LINE_LARK.to_string())
                });
                let sampled = worker.sample_token(
                    plan_res,
                    PenOwner::PayloadPen,
                    RelayPhase::PlanBody,
                    None,
                    gspec,
                )?;
                let cur_top = if !sampled.top_token_ids.is_empty() {
                    sampled.top_token_ids.clone()
                } else {
                    prev_top_ids.clone()
                };
                let delim_split = heal_delimiter_crossing(&sampled.token_piece, "\n", &post_plan)?;

                // Natural `\n` / `\n\n` emitted directly at cursor (empty head before `\n`):
                if let Some(ref split) = delim_split {
                    if split.head_before_delimiter.is_empty() {
                        let (consume_tid, consumed_piece) = if split.healed_double_newline
                            && split.consumed_framing_prefix_bytes == 0 {
                            (TOKEN_NEWLINE, "\n")
                        } else {
                            (sampled.token_id, sampled.token_piece.as_str())
                        };
                        let comp = select_competitor_token_id(
                            &cur_top,
                            sampled.token_id,
                            TOKEN_NEWLINE,
                        );
                        plan_rows.push(CapturedPlanStepRow {
                            step_index: step_i,
                            is_close_boundary: true,
                            sampled_token_id: sampled.token_id,
                            target_token_id: TOKEN_NEWLINE,
                            competitor_token_id: comp,
                            top_token_ids: cur_top,
                            token_piece: "\n".to_string(),
                            preceding_layers: prev_layers,
                        });
                        let out = worker.consume_token(
                            plan_res,
                            PenOwner::PayloadPen,
                            consume_tid,
                            capture,
                        )?;
                        prev_layers = out.captured_layers;
                        prev_top_ids = out.top_token_ids;
                        remaining_post_plan_framing = split.remaining_framing_to_prefill.clone();
                        span1_tids.push(consume_tid);
                        consumed_text.push_str(consumed_piece);
                        terminated_with_newline = true;
                        break;
                    }
                }

                // Counterfactual ramble after a complete sentence (`>= 14` chars ending `.`/`。`/`!`/`?`):
                if step_i > 0
                    && sampled.token_id != TOKEN_NEWLINE
                    && plan_ended_complete_sentence(&consumed_text)
                {
                    plan_rows.push(CapturedPlanStepRow {
                        step_index: step_i,
                        is_close_boundary: true,
                        sampled_token_id: sampled.token_id,
                        target_token_id: TOKEN_NEWLINE,
                        competitor_token_id: sampled.token_id,
                        top_token_ids: cur_top,
                        token_piece: "\n".to_string(),
                        preceding_layers: prev_layers,
                    });
                    let out = worker.consume_token(
                        plan_res,
                        PenOwner::PayloadPen,
                        TOKEN_NEWLINE,
                        capture,
                    )?;
                    prev_layers = out.captured_layers;
                    prev_top_ids = out.top_token_ids;
                    span1_tids.push(TOKEN_NEWLINE);
                    consumed_text.push('\n');
                    terminated_with_newline = true;
                    break;
                }

                // Fused non-empty head + `\n` (`"text.\n"`): cursor before `"text."` was mid-sentence!
                if let Some(split) = delim_split {
                    consumed_text.push_str(&sampled.token_piece);
                    let comp = select_competitor_token_id(
                        &cur_top,
                        sampled.token_id,
                        sampled.token_id,
                    );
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
                    prev_layers = out.captured_layers;
                    prev_top_ids = out.top_token_ids;
                    remaining_post_plan_framing = split.remaining_framing_to_prefill;
                    span1_tids.push(sampled.token_id);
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
                prev_layers = out.captured_layers;
                prev_top_ids = out.top_token_ids;
                span1_tids.push(sampled.token_id);
            }

            let trimmed = consumed_text.split('\n').next().unwrap_or_default().trim().to_owned();
            if trimmed.is_empty() {
                return Err(CalibrationError::EmptyGeneratedPlan.into());
            }
            if !terminated_with_newline {
                let out =
                    worker.consume_token(plan_res, PenOwner::PayloadPen, TOKEN_NEWLINE, capture)?;
                prev_layers = out.captured_layers;
                prev_top_ids = out.top_token_ids;
                span1_tids.push(TOKEN_NEWLINE);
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
