//! Single `drive_single_relay_turn` two-phase `Sample -> Plan -> Consume` engine over any
//! [`crate::stdio_client::WorkerTransport`].

use super::cycle::SessionRunError;
use crate::stdio_client::{CaptureRequest, CapturedLayerState, WorkerTransport};
use crate::wire::EpisodeWireSpan;
use anyhow::Result;
use portia_compiler::wire_layer::LayerMap;
use portia_core::relay::{CompletedRelayTurn, RelayMachine, RelayPhase, RelayStreamEvent};
use portia_core::{
    GrammarCartridgeSpec, KvPrefillDisposition, LotlNormalizedWireChunk, PayloadGrammarAutomaton,
    PenOwner,
};
use std::sync::atomic::{AtomicBool, Ordering};

/// Drive a single assistant turn through [`RelayMachine`]'s two-phase `Sample -> Plan -> Consume`
/// loop over any [`WorkerTransport`], returning `(CompletedRelayTurn, Vec<EpisodeWireSpan>)`.
pub fn drive_single_relay_turn<W, G>(
    worker: &mut W,
    turn_index: usize,
    max_tokens_per_turn: usize,
    grammar: &G,
    capture: &CaptureRequest,
    cancel_requested: Option<&AtomicBool>,
    mut on_event: impl FnMut(&RelayStreamEvent),
) -> Result<(CompletedRelayTurn, Vec<EpisodeWireSpan>)>
where
    W: WorkerTransport + ?Sized,
    G: PayloadGrammarAutomaton + ?Sized,
{
    let bank_policy = worker.bank_resolution_policy();
    let mut relay = RelayMachine::with_bank_resolution(bank_policy.clone());
    let mut steps = 0usize;
    let mut partial_text = String::new();
    let mut step_token_id_overrides: Vec<(usize, Vec<u32>)> = Vec::new();
    let mut step_captures: Vec<LayerMap<CapturedLayerState>> = Vec::new();
    let mut grammar_mounted_for_phase: Option<RelayPhase> = None;

    while relay.phase() != RelayPhase::TurnComplete {
        if cancel_requested.is_some_and(|flag| flag.load(Ordering::SeqCst)) {
            return Err(SessionRunError::Cancelled {
                tokens_generated: steps,
                phase_at_cancel: format!("{:?}", relay.phase()),
            }
            .into());
        }
        if relay.active_pen() == PenOwner::HarnessPen {
            grammar_mounted_for_phase = None;
            let selected_mode = relay.selected_mode();
            let bank = relay.active_cartridge_bank();
            let mut err_slot: Option<anyhow::Error> = None;
            let mut captured = LayerMap::new();
            let maybe_span = relay.flush_harness_prefill(|text| {
                partial_text.push_str(text);
                let chunk = LotlNormalizedWireChunk::normalize(text, selected_mode);
                match worker.prefill(
                    bank,
                    PenOwner::HarnessPen,
                    chunk,
                    KvPrefillDisposition::AppendIntraTurnKv,
                    capture,
                ) {
                    Ok(out) => {
                        captured = out.captured_layers;
                        out.token_ids
                    }
                    Err(e) => {
                        err_slot = Some(e);
                        Vec::new()
                    }
                }
            })?;
            if let Some(e) = err_slot {
                return Err(e);
            }
            if let Some(span) = maybe_span {
                step_captures.push(captured);
                on_event(&RelayStreamEvent::HarnessPrefillSpan { span });
            }
        } else {
            if steps >= max_tokens_per_turn {
                return Err(SessionRunError::TokenBudgetExceeded {
                    tokens_generated: steps,
                    token_budget: max_tokens_per_turn,
                    phase_at_exhaustion: format!("{:?}", relay.phase()),
                    partial_text,
                }
                .into());
            }
            steps += 1;
            let (phase, pen) = (relay.phase(), relay.active_pen());
            let mut span_cart = relay.active_span_cartridge(grammar);
            let producer_bank = span_cart.weight_bank;
            if phase == RelayPhase::PayloadBody
                && matches!(span_cart.grammar, GrammarCartridgeSpec::Unconstrained)
            {
                if let Some(mode) = relay.selected_mode() {
                    if let Some(manifest_spec) = worker.manifest_mode_grammar(mode) {
                        span_cart.grammar = manifest_spec;
                    }
                }
            }
            let grammar_spec = if grammar_mounted_for_phase != Some(phase) {
                grammar_mounted_for_phase = Some(phase);
                Some(span_cart.grammar)
            } else {
                None
            };
            let sampled = worker.sample_token(producer_bank, pen, phase, None, grammar_spec)?;
            if cancel_requested.is_some_and(|flag| flag.load(Ordering::SeqCst)) {
                return Err(SessionRunError::Cancelled {
                    tokens_generated: steps,
                    phase_at_cancel: format!("{:?}", relay.phase()),
                }
                .into());
            }
            let mut planned = relay.plan_sampled_trunk_token_under_grammar(
                sampled.token_id,
                &sampled.token_piece,
                grammar,
            )?;
            let step_healed = planned.span.text != sampled.token_piece
                || planned.span.token_ids.as_slice() != [sampled.token_id];
            let consume_tid = planned
                .span
                .token_ids
                .first()
                .copied()
                .unwrap_or(sampled.token_id);
            partial_text.push_str(&planned.span.text);
            let consumed =
                worker.consume_token(planned.consume_bank, planned.span.pen, consume_tid, capture)?;
            if !step_healed && !sampled.token_ids.is_empty() {
                planned.span.token_ids = sampled.token_ids.clone();
                step_token_id_overrides.push((planned.span.step_index, sampled.token_ids));
            }
            step_captures.push(consumed.captured_layers);
            let piece = planned.span.text.clone();
            on_event(&RelayStreamEvent::TrunkTokenStepped {
                phase_after: planned.phase_after,
                selected_mode: relay.selected_mode(),
                piece,
                span: planned.span,
                plan_so_far: relay.plan_buf().to_string(),
                payload_so_far: relay.payload_buf().to_string(),
            });
        }
    }

    let selected_mode = relay.selected_mode();
    let close_bank = relay.active_cartridge_bank();
    let mut close_err: Option<anyhow::Error> = None;
    let mut close_capture = LayerMap::new();
    let mut completed = relay.into_completed_turn(|text| {
        let chunk = LotlNormalizedWireChunk::normalize(text, selected_mode);
        match worker.prefill(
            close_bank,
            PenOwner::HarnessPen,
            chunk,
            KvPrefillDisposition::AppendIntraTurnKv,
            capture,
        ) {
            Ok(out) => {
                close_capture = out.captured_layers;
                out.token_ids
            }
            Err(e) => {
                close_err = Some(e);
                Vec::new()
            }
        }
    })?;
    if let Some(e) = close_err {
        return Err(e);
    }
    step_captures.push(close_capture);
    for (step_idx, full_tids) in step_token_id_overrides {
        if let Some(span) = completed.spans.get_mut(step_idx) {
            span.token_ids = full_tids;
        }
    }
    if let Some(close_span) = completed.spans.last().cloned() {
        on_event(&RelayStreamEvent::HarnessPrefillSpan { span: close_span });
    }
    let wire_spans = completed
        .spans
        .iter()
        .enumerate()
        .map(|(idx, span)| {
            let cap = step_captures.get(idx).cloned().unwrap_or_default();
            EpisodeWireSpan::from_relay_pen_span(
                turn_index,
                idx,
                completed.mode,
                span,
                &bank_policy,
                cap,
            )
        })
        .collect();
    Ok((completed, wire_spans))
}
