//! Teacher-forced payload & closing-tag execution helpers (`PreTokenized` and `WireText` via
//! two disjoint `LiteralSet` spans) for [`crate::calibration`].

use super::types::ForcedPayloadSpec;
use crate::error::{CalibrationError, Result};
use crate::stdio_client::{CaptureRequest, CapturedLayerState, WorkerTransport};
use portia_core::coords::LayerMap;
use portia_core::relay::{has_completed_close_tag_outside_literals, RelayPhase};
use portia_core::{CartridgeBank, GrammarCartridgeSpec, Mode, NonEmptyLiterals, PenOwner};

pub(super) struct ForcedStepRecord {
    pub(super) target_token_id: u32,
    pub(super) unmasked_top_token_id: Option<u32>,
    pub(super) competitor_token_id: u32,
    pub(super) preceding_layers: LayerMap<CapturedLayerState>,
}

pub(super) struct ForcedSpanSteps {
    pub(super) tokens: Vec<(u32, String)>,
    pub(super) steps: Vec<ForcedStepRecord>,
}

pub(super) fn select_competitor_token_id(top_token_ids: &[u32], sampled_token_id: u32, target_id: u32) -> u32 {
    top_token_ids
        .iter()
        .copied()
        .find(|&cand| cand != target_id)
        .unwrap_or(sampled_token_id)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_forced_payload_tokens<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    mode: Mode,
    payload_res: CartridgeBank,
    spec: ForcedPayloadSpec,
    capture: &CaptureRequest,
    prev_layers: &mut LayerMap<CapturedLayerState>,
    prev_top_ids: &mut Vec<u32>,
) -> Result<(ForcedSpanSteps, ForcedSpanSteps)> {
    let base_res = worker.bank_resolution_policy().resolve(CartridgeBank::Base);
    match spec {
        ForcedPayloadSpec::PreTokenized { body_tokens, close_tag_tokens } => {
            if body_tokens.is_empty() || close_tag_tokens.is_empty() {
                return Err(CalibrationError::EmptyForcedPayload(
                    "PreTokenized ForcedPayloadSpec requires non-empty body and close_tag tokens",
                )
                .into());
            }
            let suffix: String = close_tag_tokens.iter().map(|(_, piece)| piece.as_str()).collect();
            if suffix != format!("\n{}", mode.route_tag().close_tag()) {
                return Err(CalibrationError::CloseTagRouteMismatch { mode }.into());
            }
            let body: String = body_tokens.iter().map(|(_, piece)| piece.as_str()).collect();
            let wire = format!("{body}{suffix}");
            if !has_completed_close_tag_outside_literals(&wire, mode, portia_sql_types::lexer::sql_has_unclosed_quote)
                || !close_tag_tokens.last().is_some_and(|(_, piece)| piece.ends_with('>'))
            {
                return Err(CalibrationError::CloseTagRouteMismatch { mode }.into());
            }
            let mut body_steps = Vec::with_capacity(body_tokens.len());
            for &(tid, _) in &body_tokens {
                body_steps.push(step_pre_tokenized(worker, payload_res, payload_res, tid, capture, prev_layers, prev_top_ids)?);
            }
            let mut close_steps = Vec::with_capacity(close_tag_tokens.len());
            let last_idx = close_tag_tokens.len() - 1;
            for (idx, &(tid, _)) in close_tag_tokens.iter().enumerate() {
                let c_bank = if idx == last_idx { base_res } else { payload_res };
                close_steps.push(step_pre_tokenized(worker, payload_res, c_bank, tid, capture, prev_layers, prev_top_ids)?);

            }
            Ok((
                ForcedSpanSteps { tokens: body_tokens, steps: body_steps },
                ForcedSpanSteps { tokens: close_tag_tokens, steps: close_steps },
            ))
        }
        ForcedPayloadSpec::WireText { payload_body } => {
            let route_close = mode.route_tag().close_tag();
            let clean_body = payload_body
                .strip_suffix(&format!("\n{route_close}"))
                .or_else(|| payload_body.strip_suffix(route_close).map(|s| s.strip_suffix('\n').unwrap_or(s)))
                .unwrap_or(&payload_body)
                .trim_end_matches('\n')
                .to_string();
            if clean_body.is_empty() {
                return Err(CalibrationError::EmptyForcedPayload(
                    "ForcedPayloadSpec::WireText requires non-empty payload_body",
                )
                .into());
            }
            let body_steps = force_literal_span(worker, payload_res, payload_res, &clean_body, capture, prev_layers, prev_top_ids)?;
            let close_lit = format!("\n{route_close}");
            let close_steps = force_literal_span(worker, payload_res, base_res, &close_lit, capture, prev_layers, prev_top_ids)?;
            Ok((body_steps, close_steps))
        }
    }
}

fn step_pre_tokenized<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    producer_bank: CartridgeBank,
    consume_bank: CartridgeBank,
    target_tid: u32,
    capture: &CaptureRequest,
    prev_layers: &mut LayerMap<CapturedLayerState>,
    prev_top_ids: &mut Vec<u32>,
) -> Result<ForcedStepRecord> {
    let sampled = if prev_top_ids.is_empty() {
        Some(worker.sample_token(producer_bank, PenOwner::PayloadPen, RelayPhase::PayloadBody, None, None)?)
    } else {
        None
    };
    let top = if !prev_top_ids.is_empty() {
        prev_top_ids.as_slice()
    } else {
        sampled.as_ref().map_or(&[][..], |s| s.top_token_ids.as_slice())
    };
    let samp_tid = sampled.as_ref().map_or(target_tid, |s| s.token_id);
    let rec = ForcedStepRecord {
        target_token_id: target_tid,
        unmasked_top_token_id: top.first().copied(),
        competitor_token_id: select_competitor_token_id(top, samp_tid, target_tid),
        preceding_layers: prev_layers.clone(),
    };
    let out = worker.consume_token(consume_bank, PenOwner::PayloadPen, target_tid, capture)?;
    super::verify_consumed_id(target_tid, &out.token_ids)?;
    *prev_layers = out.captured_layers;
    *prev_top_ids = out.top_token_ids;
    Ok(rec)
}

fn force_literal_span<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    producer_bank: CartridgeBank,
    final_consume_bank: CartridgeBank,
    target_text: &str,
    capture: &CaptureRequest,
    prev_layers: &mut LayerMap<CapturedLayerState>,
    prev_top_ids: &mut Vec<u32>,
) -> Result<ForcedSpanSteps> {
    let mut emitted = String::new();
    let mut consecutive_empty_utf8_steps = 0usize;
    let (mut tokens, mut steps, mut first) = (Vec::new(), Vec::new(), true);
    while emitted.len() < target_text.len() {
        let gspec = first.then(|| {
            first = false;
            GrammarCartridgeSpec::LiteralSet(NonEmptyLiterals::from_nonempty(target_text.to_string(), std::iter::empty()))
        });
        let sampled = worker.sample_token(producer_bank, PenOwner::PayloadPen, RelayPhase::PayloadBody, None, gspec)?;
        if sampled.token_piece.is_empty() {
            consecutive_empty_utf8_steps += 1;
            if consecutive_empty_utf8_steps > 3 {
                return Err(CalibrationError::TeacherForcingStalled {
                    tail: target_text[emitted.len()..].to_string(),
                }
                .into());
            }
        } else {
            consecutive_empty_utf8_steps = 0;
            if !target_text[emitted.len()..].starts_with(&sampled.token_piece) {
                return Err(CalibrationError::TeacherForcingDrifted {
                    expected_tail: target_text[emitted.len()..].to_string(),
                    got_piece: sampled.token_piece,
                }
                .into());
            }
        }
        let top = if !prev_top_ids.is_empty() { prev_top_ids.as_slice() } else { sampled.top_token_ids.as_slice() };
        steps.push(ForcedStepRecord {
            target_token_id: sampled.token_id,
            unmasked_top_token_id: prev_top_ids.first().copied(),
            competitor_token_id: select_competitor_token_id(top, sampled.token_id, sampled.token_id),
            preceding_layers: prev_layers.clone(),
        });
        emitted.push_str(&sampled.token_piece);
        let c_bank = if emitted.len() == target_text.len() { final_consume_bank } else { producer_bank };
        let out = worker.consume_token(c_bank, PenOwner::PayloadPen, sampled.token_id, capture)?;
        *prev_layers = out.captured_layers;
        *prev_top_ids = out.top_token_ids;
        tokens.push((sampled.token_id, sampled.token_piece));
    }
    Ok(ForcedSpanSteps { tokens, steps })
}
