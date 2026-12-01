//! Consume separately encoded payload and route-close spans under the relay bank schedule.

use super::types::ForcedPayloadSpec;
use crate::error::{CalibrationError, Result};
use crate::stdio_client::{CaptureRequest, CapturedLayerState, WorkerTransport};
use portia_core::coords::LayerMap;
use portia_core::relay::RelayMachine;
use portia_core::{CartridgeBank, Mode, PenOwner};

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
    spec: ForcedPayloadSpec,
    capture: &CaptureRequest,
    prev_layers: &mut LayerMap<CapturedLayerState>,
    prev_top_ids: &mut Vec<u32>,
) -> Result<(ForcedSpanSteps, ForcedSpanSteps)> {
    let ForcedPayloadSpec { body_tokens, close_tag_tokens } = spec;
    if body_tokens.is_empty() || close_tag_tokens.is_empty() {
        return Err(CalibrationError::EmptyForcedPayload(
            "forced capture requires non-empty body and close_tag tokens",
        )
        .into());
    }
    let suffix: String = close_tag_tokens.iter().map(|(_, piece)| piece.as_str()).collect();
    if suffix != format!("\n{}", mode.route_tag().close_tag()) {
        return Err(CalibrationError::CloseTagRouteMismatch { mode }.into());
    }
    let schedule = RelayMachine::payload_token_schedule(
        mode, worker.bank_resolution_policy(),
        body_tokens.iter().chain(&close_tag_tokens).map(|(id, piece)| (*id, piece.as_str())),
        portia_sql_types::lexer::sql_has_unclosed_quote,
    )?;
    let mut steps = Vec::with_capacity(schedule.len());
    for span in schedule {
        let [tid] = span.token_ids.as_slice() else {
            return Err(CalibrationError::InvalidPayloadStep.into());
        };
        steps.push(step_pre_tokenized(worker, span.consumer_bank, *tid, capture, prev_layers, prev_top_ids)?);
    }
    let close_steps = steps.split_off(body_tokens.len());
    Ok((
        ForcedSpanSteps { tokens: body_tokens, steps },
        ForcedSpanSteps { tokens: close_tag_tokens, steps: close_steps },
    ))
}

fn step_pre_tokenized<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    consume_bank: CartridgeBank,
    target_tid: u32,
    capture: &CaptureRequest,
    prev_layers: &mut LayerMap<CapturedLayerState>,
    prev_top_ids: &mut Vec<u32>,
) -> Result<ForcedStepRecord> {
    let rec = ForcedStepRecord {
        target_token_id: target_tid,
        unmasked_top_token_id: prev_top_ids.first().copied(),
        competitor_token_id: select_competitor_token_id(prev_top_ids, target_tid, target_tid),
        preceding_layers: prev_layers.clone(),
    };
    let out = worker.consume_token(consume_bank, PenOwner::PayloadPen, target_tid, capture)?;
    super::verify_consumed_id(target_tid, &out.token_ids)?;
    *prev_layers = out.captured_layers;
    *prev_top_ids = out.top_token_ids;
    Ok(rec)
}
