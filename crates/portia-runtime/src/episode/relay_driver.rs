//! Single `drive_single_relay_turn` two-phase `Sample -> Plan -> Consume` engine over any
//! [`crate::stdio_client::WorkerTransport`].

use super::cycle::SessionRunError;
use crate::error::{Result, RuntimeError};
use crate::stdio_client::{CaptureRequest, CapturedLayerState, WorkerTransport};
use crate::wire::EpisodeWireSpan;
use portia_compiler::wire_layer::{LayerMap, SiteMap};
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
    let mut relay = RelayMachine::with_bank_resolution(worker.bank_resolution_policy());
    let mut steps = 0usize;
    let mut partial_text = String::new();
    let mut requested_banks = Vec::new();
    let mut step_captures: Vec<(LayerMap<CapturedLayerState>, SiteMap<CapturedLayerState>)> =
        Vec::new();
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
            let requested_bank = relay.active_requested_cartridge_bank();
            let bank = relay.active_cartridge_bank();
            let mut err_slot: Option<RuntimeError> = None;
            let mut captured = LayerMap::new();
            let mut captured_sites = SiteMap::new();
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
                        captured_sites = out.captured_sites;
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
                requested_banks.push(requested_bank);
                step_captures.push((captured, captured_sites));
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
            let planned = relay.plan_sampled_trunk_token_under_grammar(
                sampled.token_id,
                &sampled.token_piece,
                grammar,
            )?;
            let consume_tid = planned.span.token_ids[0];
            partial_text.push_str(&planned.span.text);
            let consumed =
                worker.consume_token(planned.consume_bank, planned.span.pen, consume_tid, capture)?;
            requested_banks.push(planned.requested_consume_bank);
            step_captures.push((consumed.captured_layers, consumed.captured_sites));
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
    let mut close_err: Option<RuntimeError> = None;
    let mut close_capture = LayerMap::new();
    let mut close_sites = SiteMap::new();
    let completed = relay.into_completed_turn(|text| {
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
                close_sites = out.captured_sites;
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
    requested_banks.push(portia_core::CartridgeBank::Base);
    step_captures.push((close_capture, close_sites));
    if let Some(close_span) = completed.spans.last().cloned() {
        on_event(&RelayStreamEvent::HarnessPrefillSpan { span: close_span });
    }
    let wire_spans = completed
        .spans
        .iter()
        .enumerate()
        .map(|(idx, span)| {
            let (cap_layers, cap_sites) = step_captures.get(idx).cloned().unwrap_or_default();
            let mut wire_span = EpisodeWireSpan::from_relay_pen_span(
                turn_index,
                idx,
                completed.mode,
                span,
                requested_banks[idx],
                cap_layers,
            );
            wire_span.captured_sites = cap_sites;
            wire_span
        })
        .collect();
    Ok((completed, wire_spans))
}
