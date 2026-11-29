//! Single `drive_single_relay_turn` two-phase `Sample -> Plan -> Consume` engine over any
//! [`crate::stdio_client::WorkerTransport`].

use super::cycle::SessionRunError;
use crate::error::{Result, RuntimeError, WorkerFatalError};
use crate::stdio_client::{CaptureRequest, CapturedLayerState, WorkerTransport};
use crate::wire::EpisodeWireSpan;
use portia_core::bpe::{
    QWEN3_EOS_ENDOFTEXT, QWEN3_IM_END, QWEN3_THINK_CLOSE, TOKEN_IM_END, TOKEN_THINK_CLOSE,
};
use portia_core::coords::{LayerMap, SiteMap};
use portia_core::relay::{
    CompletedRelayTurn, GenerateRawTokensRequest, QwenTurnWireStyle, RelayMachine, RelayPhase,
    RelayStreamEvent,
};
use portia_core::{
    CartridgeBank, CoreProtocolError, GrammarCartridgeSpec, KvPrefillDisposition,
    NormalizedWireChunk, PayloadGrammarAutomaton, PenOwner,
};
use std::sync::atomic::{AtomicBool, Ordering};

const QWEN35_EOS_ENDOFTEXT: u32 = 248_044;

/// Drive a single assistant turn through [`RelayMachine`]'s two-phase `Sample -> Plan -> Consume`
/// loop over any [`WorkerTransport`], auto-selecting [`QwenTurnWireStyle`] from
/// `worker.provenance().qwen_turn_wire_style()`.
pub fn drive_single_relay_turn<W, G>(
    worker: &mut W,
    turn_index: usize,
    max_tokens_per_turn: usize,
    grammar: &G,
    capture: &CaptureRequest,
    cancel_requested: Option<&AtomicBool>,
    on_event: impl FnMut(&RelayStreamEvent),
) -> Result<(CompletedRelayTurn, Vec<EpisodeWireSpan>)>
where
    W: WorkerTransport + ?Sized,
    G: PayloadGrammarAutomaton + ?Sized,
{
    let wire_style = worker.provenance().qwen_turn_wire_style();
    drive_single_relay_turn_with_style(
        worker,
        turn_index,
        max_tokens_per_turn,
        wire_style,
        grammar,
        capture,
        cancel_requested,
        on_event,
    )
}

/// Drive a single assistant turn under an explicit [`QwenTurnWireStyle`], using the 1-RTT
/// `generate_raw_tokens` fast path on uncaptured `ThinkingBody` spans and falling back seamlessly
/// to token-stepped `sample_token` + `consume_token` when `UnknownOp` is returned.
#[allow(clippy::too_many_arguments)]
pub fn drive_single_relay_turn_with_style<W, G>(
    worker: &mut W,
    turn_index: usize,
    max_tokens_per_turn: usize,
    wire_style: QwenTurnWireStyle,
    grammar: &G,
    capture: &CaptureRequest,
    cancel_requested: Option<&AtomicBool>,
    on_event: impl FnMut(&RelayStreamEvent),
) -> Result<(CompletedRelayTurn, Vec<EpisodeWireSpan>)>
where
    W: WorkerTransport + ?Sized,
    G: PayloadGrammarAutomaton + ?Sized,
{
    drive_single_relay_turn_with_options(
        worker,
        turn_index,
        max_tokens_per_turn,
        wire_style,
        true,
        grammar,
        capture,
        cancel_requested,
        on_event,
    )
}

/// Drive a single assistant turn under an explicit [`QwenTurnWireStyle`] and `enable_thinking` flag.
/// When `wire_style == PostThinkDirect && !enable_thinking` (cold Turn 0 before any `<tool_response>`
/// observation exists in context), emits Qwen3.5's official empty `<think>\n\n</think>` envelope
/// (`enable_thinking=false`) in 1 prefill RPC before routing `[MODE:` under `OrientTrunk`.
#[allow(clippy::too_many_arguments)]
pub fn drive_single_relay_turn_with_options<W, G>(
    worker: &mut W,
    turn_index: usize,
    max_tokens_per_turn: usize,
    wire_style: QwenTurnWireStyle,
    enable_thinking: bool,
    grammar: &G,
    capture: &CaptureRequest,
    cancel_requested: Option<&AtomicBool>,
    mut on_event: impl FnMut(&RelayStreamEvent),
) -> Result<(CompletedRelayTurn, Vec<EpisodeWireSpan>)>
where
    W: WorkerTransport + ?Sized,
    G: PayloadGrammarAutomaton + ?Sized,
{
    let mut relay = RelayMachine::with_wire_style(worker.bank_resolution_policy(), wire_style);
    let mut steps = 0usize;
    let mut partial_text = String::new();
    let mut requested_banks = Vec::new();
    let mut step_captures: Vec<(LayerMap<CapturedLayerState>, SiteMap<CapturedLayerState>)> =
        Vec::new();
    let mut grammar_mounted_for_phase: Option<RelayPhase> = None;
    let mut raw_thinking_unsupported = false;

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
                let chunk = NormalizedWireChunk::normalize(text, selected_mode);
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

            if relay.phase() == RelayPhase::ThinkingBody && !enable_thinking {
                let base_bank = relay.resolve_bank(CartridgeBank::Base);
                let out = worker.prefill(
                    base_bank,
                    PenOwner::PayloadPen,
                    NormalizedWireChunk::from_user_prompt_envelope("\n</think>"),
                    KvPrefillDisposition::AppendIntraTurnKv,
                    capture,
                )?;
                let emitted_count = out.token_ids.len().max(1);
                let span = relay.step_thinking_body_span(out.token_ids, "\n", None, "</think>")?;
                steps += emitted_count;
                partial_text.push_str(&span.text);
                requested_banks.push(CartridgeBank::Base);
                step_captures.push((out.captured_layers, out.captured_sites));
                let piece = span.text.clone();
                on_event(&RelayStreamEvent::TrunkTokenStepped {
                    phase_after: relay.phase(),
                    selected_mode: relay.selected_mode(),
                    piece,
                    span,
                    plan_so_far: relay.plan_buf().to_string(),
                    payload_so_far: relay.payload_buf().to_string(),
                });
                continue;
            }

            if relay.phase() == RelayPhase::ThinkingBody
                && capture.is_empty()
                && !raw_thinking_unsupported
            {
                let base_bank = relay.resolve_bank(CartridgeBank::Base);
                let raw_budget = max_tokens_per_turn.saturating_sub(steps);
                let active_slot = worker.active_kv_slot_id().to_string();
                let raw_req = GenerateRawTokensRequest {
                    slot_id: None,
                    prompt_token_ids: Vec::new(),
                    prefix_slot_id: Some(active_slot),
                    append_token_ids: Vec::new(),
                    max_new_tokens: raw_budget,
                    temperature: 0.0,
                    top_p: 1.0,
                    min_p: 0.0,
                    seed: None,
                    stop_token_ids: vec![
                        TOKEN_THINK_CLOSE,
                        QWEN3_THINK_CLOSE,
                        TOKEN_IM_END,
                        QWEN35_EOS_ENDOFTEXT,
                        QWEN3_IM_END,
                        QWEN3_EOS_ENDOFTEXT,
                    ],
                    bank: base_bank,
                    register_mux: None,
                    tensor_vm_bundle_dir: None,
                };
                match worker.generate_raw_tokens(raw_req) {
                    Ok(reply) => {
                        let total_emitted = reply.emitted_token_ids.len()
                            + usize::from(reply.raw_stop_token_id.is_some());
                        match reply.raw_stop_token_id {
                            Some(stop_tid @ (TOKEN_THINK_CLOSE | QWEN3_THINK_CLOSE)) => {
                                if steps + total_emitted > max_tokens_per_turn {
                                    return Err(SessionRunError::TokenBudgetExceeded {
                                        tokens_generated: steps + total_emitted,
                                        token_budget: max_tokens_per_turn,
                                        phase_at_exhaustion: "ThinkingBody".to_string(),
                                        partial_text: format!("{partial_text}{}", reply.text),
                                    }
                                    .into());
                                }
                                let consumed = worker.consume_token(
                                    base_bank,
                                    PenOwner::PayloadPen,
                                    stop_tid,
                                    capture,
                                )?;
                                let span = relay.step_thinking_body_span(
                                    reply.emitted_token_ids,
                                    &reply.text,
                                    Some(stop_tid),
                                    "</think>",
                                )?;
                                steps += total_emitted;
                                partial_text.push_str(&span.text);
                                requested_banks.push(CartridgeBank::Base);
                                step_captures
                                    .push((consumed.captured_layers, consumed.captured_sites));
                                let piece = span.text.clone();
                                on_event(&RelayStreamEvent::TrunkTokenStepped {
                                    phase_after: relay.phase(),
                                    selected_mode: relay.selected_mode(),
                                    piece,
                                    span,
                                    plan_so_far: relay.plan_buf().to_string(),
                                    payload_so_far: relay.payload_buf().to_string(),
                                });
                                continue;
                            }
                            None => {
                                return Err(SessionRunError::TokenBudgetExceeded {
                                    tokens_generated: steps + reply.emitted_token_ids.len(),
                                    token_budget: max_tokens_per_turn,
                                    phase_at_exhaustion: "ThinkingBody".to_string(),
                                    partial_text: format!("{partial_text}{}", reply.text),
                                }
                                .into());
                            }
                            Some(other_stop) => {
                                return Err(CoreProtocolError::BoundaryViolation(format!(
                                    "unclosed <think> in ThinkingBody: stop token {other_stop} emitted before </think>"
                                ))
                                .into());
                            }
                        }
                    }
                    Err(err)
                        if err.downcast_ref::<WorkerFatalError>().is_some_and(|wf| {
                            matches!(wf, WorkerFatalError::UnknownOp { .. })
                        }) =>
                    {
                        raw_thinking_unsupported = true;
                    }
                    Err(err) => return Err(err),
                }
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
        let chunk = NormalizedWireChunk::normalize(text, selected_mode);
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
