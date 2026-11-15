//! On-policy & teacher-forced `ModePlan(mode)` calibration stepping (`step_calibration_plan`)
//! and complete-sentence close-newline boundary detection (`plan_ended_complete_sentence`).

use crate::calibration_forced::select_competitor_token_id;
use crate::calibration_types::{CalibrationPlanMode, CapturedPlanStepRow};
use crate::protocol::{CaptureRequest, CapturedLayerState, WorkerTransport};
use anyhow::{bail, Result};
use portia_compiler::wire_layer::LayerMap;
use portia_core::bpe::{heal_delimiter_crossing, TOKEN_NEWLINE};
use portia_core::relay::{RelayPhase, PLAN_BODY_SINGLE_LINE_LARK};
use portia_core::{CartridgeBank, GrammarCartridgeSpec, Mode, PenOwner};

/// Returns `true` when `raw_plan` has accumulated `>= 24` Unicode scalar values and just finished
/// a complete sentence ending in `.`, `。`, `!`, or `?` preceded by `>= 3` alphabetic/CJK chars
/// (excluding numbered list/decimal prefixes such as `"1."`, `"2."`, or `"v1.2."`).
#[must_use]
pub fn plan_ended_complete_sentence(raw_plan: &str) -> bool {
    if raw_plan.chars().count() < 24 {
        return false;
    }
    let Some(stripped) = raw_plan.strip_suffix(['.', '。', '!', '?']) else {
        return false;
    };
    let mut rev = stripped.chars().rev();
    (0..3).all(|_| rev.next().is_some_and(char::is_alphabetic))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_calibration_plan<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    mode: Mode,
    plan_res: CartridgeBank,
    plan_mode: CalibrationPlanMode,
    capture: &CaptureRequest,
    mut prev_layers: LayerMap<CapturedLayerState>,
    mut prev_top_ids: Vec<u32>,
    span1_tids: &mut Vec<u32>,
) -> Result<(String, Vec<CapturedPlanStepRow>)> {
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
            Ok((plan_line.trim().to_string(), plan_rows))
        }
        CalibrationPlanMode::OnPolicy { max_plan_tokens } => {
            let mut raw_plan = String::new();
            let post_plan = format!("</think>\n{}\n", mode.route_tag().open_tag());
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
                        let consume_tid = if split.healed_double_newline
                            && split.consumed_framing_prefix_bytes == 0
                        {
                            TOKEN_NEWLINE
                        } else {
                            sampled.token_id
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
                        let _ = worker.consume_token(
                            plan_res,
                            PenOwner::PayloadPen,
                            consume_tid,
                            capture,
                        )?;
                        span1_tids.push(consume_tid);
                        terminated_with_newline = true;
                        break;
                    }
                }

                // Counterfactual ramble after a complete sentence (`>= 24` chars ending `.`/`。`/`!`/`?`):
                if step_i > 0
                    && sampled.token_id != TOKEN_NEWLINE
                    && plan_ended_complete_sentence(&raw_plan)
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
                    let _ = worker.consume_token(
                        plan_res,
                        PenOwner::PayloadPen,
                        TOKEN_NEWLINE,
                        capture,
                    )?;
                    span1_tids.push(TOKEN_NEWLINE);
                    terminated_with_newline = true;
                    break;
                }

                // Fused non-empty head + `\n` (`"text.\n"`): cursor before `"text."` was mid-sentence!
                if let Some(split) = delim_split {
                    raw_plan.push_str(&split.head_before_delimiter);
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
                    let _ = worker.consume_token(
                        plan_res,
                        PenOwner::PayloadPen,
                        sampled.token_id,
                        capture,
                    )?;
                    span1_tids.push(sampled.token_id);
                    terminated_with_newline = true;
                    break;
                }

                // Ordinary mid-sentence interior token (`is_close_boundary = false`):
                let comp =
                    select_competitor_token_id(&cur_top, sampled.token_id, sampled.token_id);
                raw_plan.push_str(&sampled.token_piece);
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

            let trimmed = raw_plan.trim().to_string();
            if trimmed.is_empty() {
                bail!("on-policy Plan generation produced empty plan text");
            }
            if !terminated_with_newline {
                let _ =
                    worker.consume_token(plan_res, PenOwner::PayloadPen, TOKEN_NEWLINE, capture)?;
                span1_tids.push(TOKEN_NEWLINE);
            }
            Ok((trimmed, plan_rows))
        }
    }
}
