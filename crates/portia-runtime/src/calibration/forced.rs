//! Teacher-forced payload & closing-tag execution helpers (`PreTokenized` and `WireText` via
//! two disjoint `LiteralSet` spans) for [`crate::calibration`].

use super::types::ForcedPayloadSpec;
use crate::stdio_client::{CaptureRequest, CapturedLayerState, WorkerTransport};
use anyhow::{bail, Result};
use portia_compiler::wire_layer::LayerMap;
use portia_core::relay::RelayPhase;
use portia_core::{CartridgeBank, GrammarCartridgeSpec, Mode, NonEmptyLiterals, PenOwner};

pub(super) struct ForcedStepRecord {
    pub(super) target_token_id: u32,
    pub(super) competitor_token_id: u32,
    pub(super) preceding_layers: LayerMap<CapturedLayerState>,
}

pub(super) struct ForcedSpanSteps {
    pub(super) tokens: Vec<(u32, String)>,
    pub(super) steps: Vec<ForcedStepRecord>,
    pub(super) span3_close_tids: Vec<u32>,
}

pub(super) fn select_competitor_token_id(top_token_ids: &[u32], sampled_token_id: u32, target_id: u32) -> u32 {
    let fallback = if sampled_token_id != target_id {
        sampled_token_id
    } else {
        target_id ^ 1
    };
    top_token_ids
        .iter()
        .copied()
        .find(|&cand| cand != target_id)
        .unwrap_or(fallback)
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
    span2_tids: &mut Vec<u32>,
) -> Result<(ForcedSpanSteps, ForcedSpanSteps)> {
    let base_res = worker.bank_resolution_policy().resolve(CartridgeBank::Base);
    match spec {
        ForcedPayloadSpec::PreTokenized { body_tokens, close_tag_tokens } => {
            if body_tokens.is_empty() || close_tag_tokens.is_empty() {
                bail!("PreTokenized ForcedPayloadSpec requires non-empty body and close_tag tokens");
            }
            let mut body_steps = Vec::with_capacity(body_tokens.len());
            for &(tid, _) in &body_tokens {
                body_steps.push(step_pre_tokenized(worker, payload_res, payload_res, tid, capture, prev_layers, prev_top_ids)?);
                span2_tids.push(tid);
            }
            let mut close_steps = Vec::with_capacity(close_tag_tokens.len());
            let mut span3_tids = Vec::new();
            let last_idx = close_tag_tokens.len() - 1;
            for (idx, &(tid, ref piece)) in close_tag_tokens.iter().enumerate() {
                let c_bank = if idx == last_idx { base_res } else { payload_res };
                close_steps.push(step_pre_tokenized(worker, payload_res, c_bank, tid, capture, prev_layers, prev_top_ids)?);
                if idx == 0 && piece == "\n" {
                    span2_tids.push(tid);
                } else {
                    span3_tids.push(tid);
                }
            }
            Ok((
                ForcedSpanSteps { tokens: body_tokens, steps: body_steps, span3_close_tids: Vec::new() },
                ForcedSpanSteps { tokens: close_tag_tokens, steps: close_steps, span3_close_tids: span3_tids },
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
                bail!("ForcedPayloadSpec::WireText requires non-empty payload_body");
            }
            let body_steps = force_literal_span(worker, payload_res, payload_res, &clean_body, capture, prev_layers, prev_top_ids)?;
            for &(tid, _) in &body_steps.tokens {
                span2_tids.push(tid);
            }
            let close_lit = format!("\n{route_close}");
            let mut close_steps = force_literal_span(worker, payload_res, base_res, &close_lit, capture, prev_layers, prev_top_ids)?;
            for (i, &(tid, ref piece)) in close_steps.tokens.iter().enumerate() {
                if i == 0 && piece == "\n" {
                    span2_tids.push(tid);
                } else {
                    close_steps.span3_close_tids.push(tid);
                }
            }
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
        competitor_token_id: select_competitor_token_id(top, samp_tid, target_tid),
        preceding_layers: prev_layers.clone(),
    };
    let out = worker.consume_token(consume_bank, PenOwner::PayloadPen, target_tid, capture)?;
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
                bail!(
                    "LiteralSet teacher-forcing stalled with >3 consecutive empty UTF-8 token pieces at {:?}",
                    &target_text[emitted.len()..]
                );
            }
        } else {
            consecutive_empty_utf8_steps = 0;
            if !target_text[emitted.len()..].starts_with(&sampled.token_piece) {
                bail!("LiteralSet teacher-forcing drifted at {:?}: got {:?}", &target_text[emitted.len()..], sampled.token_piece);
            }
        }
        let top = if !prev_top_ids.is_empty() { prev_top_ids.as_slice() } else { sampled.top_token_ids.as_slice() };
        steps.push(ForcedStepRecord {
            target_token_id: sampled.token_id,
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
    Ok(ForcedSpanSteps { tokens, steps, span3_close_tids: Vec::new() })
}
