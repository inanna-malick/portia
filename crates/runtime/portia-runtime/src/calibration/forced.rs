//! Consume separately encoded payload and route-close spans under the relay bank schedule.

use super::types::{CaptureBoundary, ForcedPayloadSpec, classify_payload_capture_boundaries};
use crate::error::{CalibrationError, Result, WorkerFatalError};
use crate::stdio_client::{CaptureRequest, CapturedLayerState, WorkerTransport};
use portia_core::coords::LayerMap;
use portia_core::relay::RelayMachine;
use portia_core::{CartridgeBank, KvPrefillDisposition, Mode, PenOwner};
use std::collections::BTreeMap;

pub(super) struct ForcedStepRecord {
    pub(super) target_token_id: u32,
    pub(super) unmasked_top_token_id: Option<u32>,
    pub(super) competitor_token_id: u32,
    pub(super) preceding_layers: LayerMap<CapturedLayerState>,
}

pub(super) struct ForcedSpanSteps {
    pub(super) tokens: Vec<(u32, String)>,
    /// One slot per consumed token, indexed by position. Only the positions that
    /// [`classify_payload_capture_boundaries`] observes carry a record, because no other position is
    /// read: a step's state is the forward that ended immediately before its own token.
    pub(super) steps: Vec<Option<ForcedStepRecord>>,
}

pub(super) fn select_competitor_token_id(top_token_ids: &[u32], sampled_token_id: u32, target_id: u32) -> u32 {
    top_token_ids
        .iter()
        .copied()
        .find(|&cand| cand != target_id)
        .unwrap_or(sampled_token_id)
}

/// Consume the forced payload schedule, stopping the worker only where a capture is read.
///
/// Tokens between two capture positions share a consumer bank and are replayed in one batched
/// prefill, so a long SQL body costs one round-trip per contiguous bank run instead of one per
/// token. Returns the structural boundaries used to drive those stop points.
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_forced_payload_tokens<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    mode: Mode,
    spec: ForcedPayloadSpec,
    capture: &CaptureRequest,
    prev_layers: &mut LayerMap<CapturedLayerState>,
    prev_top_ids: &mut Vec<u32>,
) -> Result<(ForcedSpanSteps, ForcedSpanSteps, BTreeMap<usize, CaptureBoundary>)> {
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
    // The only positions whose `preceding_layers` / `top_token_ids` are ever read.
    let boundaries = classify_payload_capture_boundaries(&body_tokens, &close_tag_tokens);
    let schedule = RelayMachine::payload_token_schedule(
        mode, worker.bank_resolution_policy(),
        body_tokens.iter().chain(&close_tag_tokens).map(|(id, piece)| (*id, piece.as_str())),
        portia_sql_types::lexer::sql_has_unclosed_quote,
    )?;
    let mut plan: Vec<(CartridgeBank, u32)> = Vec::with_capacity(body_tokens.len() + close_tag_tokens.len());
    for span in schedule {
        let [tid] = span.token_ids.as_slice() else {
            return Err(CalibrationError::InvalidPayloadStep.into());
        };
        plan.push((span.consumer_bank, *tid));
    }
    let mut steps: Vec<Option<ForcedStepRecord>> = plan.iter().map(|_| None).collect();
    let untraced = CaptureRequest::none();
    let mut start = 0usize;
    while start < plan.len() {
        let bank = plan[start].0;
        let mut end = start;
        // Token `k` is a capture stop point iff position `k + 1` is observed downstream.
        while end + 1 < plan.len() && plan[end + 1].0 == bank && !boundaries.contains_key(&(end + 1)) {
            end += 1;
        }
        if boundaries.contains_key(&start) {
            steps[start] = Some(forced_step_record(plan[start].1, prev_layers, prev_top_ids));
        }
        let segment: Vec<u32> = plan[start..=end].iter().map(|(_, tid)| *tid).collect();
        let segment_capture = if boundaries.contains_key(&(end + 1)) { capture } else { &untraced };
        advance_payload_segment(worker, bank, &segment, segment_capture, prev_layers, prev_top_ids)?;
        start = end + 1;
    }
    let close_steps = steps.split_off(body_tokens.len());
    Ok((
        ForcedSpanSteps { tokens: body_tokens, steps },
        ForcedSpanSteps { tokens: close_tag_tokens, steps: close_steps },
        boundaries,
    ))
}

fn forced_step_record(
    target_tid: u32,
    prev_layers: &LayerMap<CapturedLayerState>,
    prev_top_ids: &[u32],
) -> ForcedStepRecord {
    ForcedStepRecord {
        target_token_id: target_tid,
        unmasked_top_token_id: prev_top_ids.first().copied(),
        competitor_token_id: select_competitor_token_id(prev_top_ids, target_tid, target_tid),
        preceding_layers: prev_layers.clone(),
    }
}

/// Advance the worker across one contiguous same-bank run, capturing only its last forward.
///
/// A single-token run is one `consume_token`; a longer run is one batched prefill, which performs
/// the identical KV work in a single round-trip. Both paths leave `prev_layers` / `prev_top_ids`
/// holding the state of the forward that ended on the run's last token.
fn advance_payload_segment<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    bank: CartridgeBank,
    segment: &[u32],
    capture: &CaptureRequest,
    prev_layers: &mut LayerMap<CapturedLayerState>,
    prev_top_ids: &mut Vec<u32>,
) -> Result<()> {
    if let [tid] = segment {
        let out = worker.consume_token(bank, PenOwner::PayloadPen, *tid, capture)?;
        super::verify_consumed_id(*tid, &out.token_ids)?;
        *prev_layers = out.captured_layers;
        *prev_top_ids = out.top_token_ids;
        return Ok(());
    }
    let batches = [segment.to_vec()];
    let out = worker.prefill_token_batches_with_capture(
        bank,
        PenOwner::PayloadPen,
        &batches,
        KvPrefillDisposition::AppendIntraTurnKv,
        capture,
    )?;
    verify_prefilled_ids(segment, &out.token_ids)?;
    *prev_layers = out.captured_layers;
    *prev_top_ids = out.top_token_ids;
    Ok(())
}

fn verify_prefilled_ids(expected: &[u32], acknowledged: &[u32]) -> Result<()> {
    if acknowledged != expected {
        return Err(WorkerFatalError::ProtocolMismatch(format!(
            "calibration worker acknowledged {acknowledged:?} for forced payload segment {expected:?}"
        ))
        .into());
    }
    Ok(())
}
