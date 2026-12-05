//! Single `drive_single_relay_turn` two-phase `Sample -> Plan -> Consume` engine over any
//! [`crate::stdio_client::WorkerTransport`].

use super::cycle::SessionRunError;
use crate::error::{Result, RuntimeError, WorkerFatalError};
use crate::stdio_client::{CaptureRequest, CapturedLayerState, WorkerTransport};
use crate::wire::EpisodeWireSpan;
use portia_core::coords::{LayerMap, SiteMap};
use portia_core::relay::{
    CompletedRelayTurn, GenerateRawTokensRequest, PenSpanRecord, QwenTurnWireStyle,
    RawKvPersistence, RelayMachine, RelayPhase, RelayStreamEvent,
};
use portia_core::{
    CartridgeBank, CoreProtocolError, GrammarCartridgeSpec, KvPrefillDisposition,
    NormalizedWireChunk, PayloadGrammarAutomaton, PenOwner,
};
use std::sync::atomic::{AtomicBool, Ordering};

/// Drive a single assistant turn through [`RelayMachine`]'s two-phase `Sample -> Plan -> Consume`
/// loop over any worker transport.
pub fn drive_single_relay_turn<W, G>(
    worker: &mut W,
    turn_index: usize,
    decode_policy: super::TurnDecodePolicy,
    grammar: &G,
    capture: &CaptureRequest,
    cancel_requested: Option<&AtomicBool>,
    on_event: impl FnMut(&RelayStreamEvent),
) -> Result<(CompletedRelayTurn, Vec<EpisodeWireSpan>)>
where
    W: WorkerTransport + ?Sized,
    G: PayloadGrammarAutomaton + ?Sized,
{
    drive_single_relay_turn_with_forced_mode(
        worker,
        turn_index,
        decode_policy,
        grammar,
        capture,
        None,
        cancel_requested,
        on_event,
    )
}

/// Drive a single assistant turn with an optional [`super::ForcedModeAtTurn`] intervention at `ModeLabel`.
#[allow(clippy::too_many_arguments)]
pub fn drive_single_relay_turn_with_forced_mode<W, G>(
    worker: &mut W,
    turn_index: usize,
    decode_policy: super::TurnDecodePolicy,
    grammar: &G,
    capture: &CaptureRequest,
    forced_mode: Option<&super::ForcedModeAtTurn>,
    cancel_requested: Option<&AtomicBool>,
    on_event: impl FnMut(&RelayStreamEvent),
) -> Result<(CompletedRelayTurn, Vec<EpisodeWireSpan>)>
where
    W: WorkerTransport + ?Sized,
    G: PayloadGrammarAutomaton + ?Sized,
{
    let mut spans = Vec::new();
    let mut snapshot = super::steps::PreTurnSnapshot::new(worker);
    snapshot.begin(turn_index)?;
    let (turn, tokens_generated) = match record_relay_turn(
        snapshot.worker(),
        turn_index,
        decode_policy,
        grammar,
        capture,
        forced_mode,
        cancel_requested,
        &mut spans,
        on_event,
    ) {
        Ok(turn) => turn,
        Err(err) => {
            snapshot.rollback()?;
            return Err(err);
        }
    };
    let cancellation = cancel_requested.map(|flag| (flag, tokens_generated));
    snapshot.check_cancelled(cancellation)?;
    snapshot.settle(turn_index, turn.mode, &turn.spans, cancellation)?;
    Ok((turn, spans))
}

/// Append each acknowledged span as it happens, including the prefix of an interrupted turn.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_relay_turn<W: WorkerTransport + ?Sized, G: PayloadGrammarAutomaton + ?Sized>(
    worker: &mut W, turn_index: usize, decode_policy: super::TurnDecodePolicy,
    grammar: &G, capture: &CaptureRequest, forced_mode: Option<&super::ForcedModeAtTurn>,
    cancel_requested: Option<&AtomicBool>,
    spans: &mut Vec<EpisodeWireSpan>, on_event: impl FnMut(&RelayStreamEvent),
) -> Result<(CompletedRelayTurn, usize)> {
    crate::stdio_client::with_frontier_active(worker, |worker| {
        record_relay_turn_active(
            worker,
            turn_index,
            decode_policy,
            grammar,
            capture,
            forced_mode,
            cancel_requested,
            spans,
            on_event,
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn record_relay_turn_active<W: WorkerTransport + ?Sized, G: PayloadGrammarAutomaton + ?Sized>(
    worker: &mut W, turn_index: usize, decode_policy: super::TurnDecodePolicy,
    grammar: &G, capture: &CaptureRequest, forced_mode: Option<&super::ForcedModeAtTurn>,
    cancel_requested: Option<&AtomicBool>,
    spans: &mut Vec<EpisodeWireSpan>, mut on_event: impl FnMut(&RelayStreamEvent),
) -> Result<(CompletedRelayTurn, usize)> {
    let thinking_tokens = worker.provenance().qwen_thinking_tokens();
    let mut relay = RelayMachine::for_qwen_turn(
        worker.bank_resolution_policy(),
        QwenTurnWireStyle::PostThinkDirect,
        thinking_tokens, portia_sql_types::lexer::sql_has_unclosed_quote
    );
    let mut counts = super::TurnTokenCounts::default();
    let mut partial_text = String::new();
    let mut record = |span: &PenSpanRecord, mode: Option<portia_core::Mode>, requested,
                      layers: LayerMap<CapturedLayerState>, sites: SiteMap<CapturedLayerState>| {
        let mut wire = EpisodeWireSpan::from_relay_pen_span(turn_index, span.step_index, mode, span, requested, layers);
        wire.captured_sites = sites;
        spans.push(wire);
    };
    let mut grammar_mounted_for_phase: Option<RelayPhase> = None;
    let mut raw_thinking_unsupported = false;

    while relay.phase() != RelayPhase::TurnComplete {
        if cancel_requested.is_some_and(|flag| flag.load(Ordering::SeqCst)) {
            return Err(SessionRunError::Cancelled {
                tokens_generated: counts.total(),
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
                record(&span, selected_mode, requested_bank, captured, captured_sites);
                on_event(&RelayStreamEvent::HarnessPrefillSpan { span });
            }
        } else {
            let phase = relay.phase();
            let steps = counts.in_phase(phase);
            let max_tokens_per_turn = decode_policy.limit(phase);
            if steps >= max_tokens_per_turn {
                if steps == max_tokens_per_turn && decode_policy.force_thinking_close(phase) {
                    let span = relay.force_thinking_close()?;
                    let out = worker.consume_token(span.consumer_bank, span.pen, thinking_tokens.think_close, capture)?;
                    if out.token_ids != span.token_ids {
                        return Err(WorkerFatalError::ProtocolMismatch("worker did not acknowledge the native forced thinking closer".into()).into());
                    }
                    partial_text.push_str(&span.text);
                    record(&span, None, CartridgeBank::ThinkingStance, out.captured_layers, out.captured_sites);
                    on_event(&RelayStreamEvent::HarnessPrefillSpan { span });
                    continue;
                }
                return Err(SessionRunError::TokenBudgetExceeded {
                    tokens_generated: steps,
                    token_budget: max_tokens_per_turn,
                    phase_at_exhaustion: format!("{:?}", relay.phase()),
                    partial_text,
                }
                .into());
            }

            if relay.phase() == RelayPhase::ThinkingBody {
                if let Some(rec) = forced_mode
                    .filter(|f| f.ui_turn_index == turn_index)
                    .and_then(|f| f.recorded_thinking.as_ref())
                {
                    let thinking_bank = relay.resolve_bank(CartridgeBank::ThinkingStance);
                    if !rec.body_token_ids.is_empty() {
                        worker.prefill_token_batches(
                            thinking_bank,
                            PenOwner::PayloadPen,
                            std::slice::from_ref(&rec.body_token_ids),
                            KvPrefillDisposition::AppendIntraTurnKv,
                        )?;
                    }
                    if rec.thinking_budget_forced {
                        if !rec.body_token_ids.is_empty() {
                            let open = relay.step_open_thinking_span(
                                rec.body_token_ids.clone(),
                                rec.body_text.clone(),
                            )?;
                            counts.add(phase, rec.body_token_ids.len());
                            partial_text.push_str(&open.text);
                            record(
                                &open,
                                None,
                                CartridgeBank::ThinkingStance,
                                Default::default(),
                                Default::default(),
                            );
                        }
                        let span = relay.force_thinking_close()?;
                        let out = worker.consume_token(
                            span.consumer_bank,
                            span.pen,
                            thinking_tokens.think_close,
                            capture,
                        )?;
                        if out.token_ids != span.token_ids {
                            return Err(WorkerFatalError::ProtocolMismatch(
                                "worker did not acknowledge the native forced thinking closer".into(),
                            )
                            .into());
                        }
                        partial_text.push_str(&span.text);
                        record(
                            &span,
                            None,
                            CartridgeBank::ThinkingStance,
                            out.captured_layers,
                            out.captured_sites,
                        );
                        on_event(&RelayStreamEvent::HarnessPrefillSpan { span });
                    } else {
                        let span = relay.step_thinking_body_span(
                            rec.body_token_ids.clone(),
                            &rec.body_text,
                            Some(rec.close_token_id),
                            "</think>",
                        )?;
                        let out = worker.consume_token(
                            thinking_bank,
                            PenOwner::PayloadPen,
                            rec.close_token_id,
                            capture,
                        )?;
                        if out.token_ids != [rec.close_token_id] {
                            return Err(WorkerFatalError::ProtocolMismatch(
                                "worker did not acknowledge the replayed thinking closer".into(),
                            )
                            .into());
                        }
                        counts.add(phase, rec.body_token_ids.len() + 1);
                        partial_text.push_str(&span.text);
                        record(
                            &span,
                            None,
                            CartridgeBank::ThinkingStance,
                            out.captured_layers,
                            out.captured_sites,
                        );
                        on_event(&RelayStreamEvent::TrunkTokenStepped {
                            phase_after: relay.phase(),
                            selected_mode: relay.selected_mode(),
                            piece: span.text.clone(),
                            span,
                            thinking_so_far: relay.thinking_buf().to_owned(),
                            plan_so_far: relay.plan_buf().to_owned(),
                            payload_so_far: relay.payload_buf().to_owned(),
                        });
                    }
                    continue;
                }
            }

            if relay.phase() == RelayPhase::ThinkingBody
                && capture.is_empty()
                && !raw_thinking_unsupported
            {
                let thinking_bank = relay.resolve_bank(CartridgeBank::ThinkingStance);
                let raw_budget = max_tokens_per_turn.saturating_sub(steps);
                let active_slot = worker.active_kv_slot_id().to_string();
                let raw_req = GenerateRawTokensRequest {
                    phase: Some(RelayPhase::ThinkingBody),
                    slot_id: None,
                    prompt_token_ids: Vec::new(),
                    prefix_slot_id: Some(active_slot),
                    append_token_ids: Vec::new(),
                    max_new_tokens: raw_budget,
                    temperature: decode_policy.thinking_sampling.temperature(),
                    top_p: decode_policy.thinking_sampling.top_p(),
                    min_p: decode_policy.thinking_sampling.min_p(),
                    seed: decode_policy.thinking_sampling.seed(),
                    stop_token_ids: thinking_tokens.stop_ids(),
                    bank: thinking_bank,
                    register_mux: None,
                    kv_persistence: RawKvPersistence::CommitSlot,
                    tensor_vm_bundle_dir: None,
                };
                match worker.generate_raw_tokens(raw_req) {
                    Ok(reply) => {
                        let total = SessionRunError::check_raw_thinking_budget(&reply, steps, max_tokens_per_turn, &partial_text)?;
                        let body = thinking_tokens.checked_raw_body(&reply.text, &reply.emitted_token_ids, reply.stop_reason)?;
                        let open_batch = body.is_none() && reply.stop_reason.is_censored()
                            && total == raw_budget && decode_policy.force_thinking_close(phase);
                        let close_id = match (body, reply.stop_reason.token_id())
                        {
                            (Some(_), _) => None,
                            (None, Some(id)) if id == thinking_tokens.think_close => Some(id),
                            (None, Some(other_stop)) => {
                                return Err(CoreProtocolError::BoundaryViolation(format!(
                                    "unclosed <think> in ThinkingBody: stop token {other_stop} emitted before </think>; restore the pre-turn prefix or reset KV before retrying"
                                )).into());
                            }
                            (None, None) if open_batch => None,
                            (None, None) => {
                                return Err(SessionRunError::TokenBudgetExceeded {
                                    tokens_generated: steps + reply.emitted_token_ids.len(),
                                    token_budget: max_tokens_per_turn,
                                    phase_at_exhaustion: "ThinkingBody".into(),
                                    partial_text: format!("{partial_text}{}", reply.text),
                                }
                                .into())
                            }
                        };
                        let span = if open_batch {
                            relay.step_open_thinking_span(reply.emitted_token_ids, reply.text)?
                        } else {
                            relay.step_thinking_body_span(
                                reply.emitted_token_ids,
                                &reply.text,
                                close_id,
                                if close_id.is_some() { "</think>" } else { "" },
                            )?
                        };
                        let captures = if let Some(id) = close_id {
                            let out = worker.consume_token(
                                thinking_bank,
                                PenOwner::PayloadPen,
                                id,
                                capture,
                            )?;
                            if out.token_ids != [id] {
                                return Err(WorkerFatalError::ProtocolMismatch("worker did not acknowledge the sampled thinking closer".into()).into());
                            }
                            (out.captured_layers, out.captured_sites)
                        } else {
                            Default::default()
                        };
                        counts.add(phase, total);
                        partial_text.push_str(&span.text);
                        record(&span, None, CartridgeBank::ThinkingStance, captures.0, captures.1);
                        on_event(&RelayStreamEvent::TrunkTokenStepped {
                            phase_after: relay.phase(),
                            selected_mode: relay.selected_mode(),
                            piece: span.text.clone(),
                            span,
                            thinking_so_far: relay.thinking_buf().to_owned(),
                            plan_so_far: relay.plan_buf().to_owned(),
                            payload_so_far: relay.payload_buf().to_owned(),
                        });
                        continue;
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

            if relay.phase() == RelayPhase::ModeLabel {
                if let Some(forced) = forced_mode.filter(|f| f.ui_turn_index == turn_index) {
                    if forced.label_tokens.is_empty() {
                        return Err(CoreProtocolError::InvalidModeLabel(
                            "forced mode intervention requires non-empty label_tokens".into(),
                        )
                        .into());
                    }
                    if !grammar.legal_modes().contains(&forced.mode) {
                        return Err(CoreProtocolError::IllegalModeForState {
                            mode: forced.mode,
                            legal: grammar.legal_modes(),
                        }
                        .into());
                    }
                    grammar_mounted_for_phase = None;
                    for (tid, piece) in &forced.label_tokens {
                        counts.add(RelayPhase::ModeLabel, 1);
                        let planned =
                            relay.plan_sampled_trunk_token_under_grammar(*tid, piece, grammar)?;
                        let consume_tid = planned.span.token_ids[0];
                        partial_text.push_str(&planned.span.text);
                        let consumed = worker.consume_token(
                            planned.consume_bank,
                            planned.span.pen,
                            consume_tid,
                            capture,
                        )?;
                        if consumed.token_ids != planned.span.token_ids {
                            return Err(WorkerFatalError::ProtocolMismatch(
                                "worker acknowledged different forced mode tokens".into(),
                            )
                            .into());
                        }
                        record(
                            &planned.span,
                            relay.selected_mode(),
                            planned.requested_consume_bank,
                            consumed.captured_layers,
                            consumed.captured_sites,
                        );
                        let stepped_piece = planned.span.text.clone();
                        on_event(&RelayStreamEvent::TrunkTokenStepped {
                            phase_after: planned.phase_after,
                            selected_mode: relay.selected_mode(),
                            piece: stepped_piece,
                            span: planned.span,
                            thinking_so_far: relay.thinking_buf().to_owned(),
                            plan_so_far: relay.plan_buf().to_string(),
                            payload_so_far: relay.payload_buf().to_string(),
                        });
                    }
                    if relay.selected_mode() != Some(forced.mode)
                        || relay.phase() == RelayPhase::ModeLabel
                    {
                        return Err(CoreProtocolError::InvalidModeLabel(format!(
                            "forced mode tokens did not complete mode {:?}",
                            forced.mode
                        ))
                        .into());
                    }
                    continue;
                }
            }

            counts.add(phase, 1);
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
            let sampled = worker.sample_token(producer_bank, pen, phase, None, grammar_spec, decode_policy.sampling(phase))?;
            if cancel_requested.is_some_and(|flag| flag.load(Ordering::SeqCst)) {
                return Err(SessionRunError::Cancelled {
                    tokens_generated: counts.total(),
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
            if consumed.token_ids != planned.span.token_ids {
                return Err(WorkerFatalError::ProtocolMismatch("worker acknowledged different sampled tokens".into()).into());
            }
            record(&planned.span, relay.selected_mode(), planned.requested_consume_bank, consumed.captured_layers, consumed.captured_sites);
            let piece = planned.span.text.clone();
            on_event(&RelayStreamEvent::TrunkTokenStepped {
                phase_after: planned.phase_after,
                selected_mode: relay.selected_mode(),
                piece,
                span: planned.span,
                thinking_so_far: relay.thinking_buf().to_owned(),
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
    if let Some(close_span) = completed.spans.last().cloned() {
        record(&close_span, selected_mode, CartridgeBank::Base, close_capture, close_sites);
        on_event(&RelayStreamEvent::HarnessPrefillSpan { span: close_span });
    }
    Ok((completed, counts.total()))
}
