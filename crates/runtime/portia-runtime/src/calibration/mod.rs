//! Rust-driven calibration harvester (`drive_teacher_forced_or_on_policy_capture_turn` and
//! `drive_calibration_turn_with_prefix_cache`) over dumb-tensor `Prefill` / `SampleToken` /
//! `ConsumeToken` worker RPCs.

mod forced;
mod history;
mod plan;
mod prefix_cache;
mod types;

pub use plan::plan_ended_complete_sentence;
pub use prefix_cache::{CalibrationPrefixSlotCache, MAX_CALIBRATION_PREFIX_SLOTS};
pub use types::{
    CalibrationTurnTokens, CalibrationModeChoice, classify_payload_capture_boundaries,
    validate_alternating_chatml_roles, validate_calibration_history, CalibrationHistoryEntry,
    CalibrationPlanMode, CalibrationThinkingClose, CalibrationThinkingTrace, CalibrationThoughtEmission,
    RejectedThinkingObservation, CalibrationTurnCapture, CaptureBoundary, CapturedPayloadBoundaryRow,
    CapturedPlanStepRow, ForcedPayloadSpec, RouterBackgroundStep,
};

use crate::error::{CalibrationError, Result, WorkerFatalError};
use crate::stdio_client::{CaptureRequest, WorkerTransport};
use crate::wire::{
    emit_active_replay_spans_for_turn, emit_settled_replay_spans_for_turn,
};
use forced::resolve_forced_payload_tokens;
use plan::step_calibration_plan;
use portia_core::relay::{
    GenerateRawTokensRequest, QwenTurnWireStyle, RawKvPersistence, RelayPhase, POST_MODE_FRAMING,
    POST_THINK_MODE_OPEN_FRAMING, POST_THINK_TURN_OPEN_PREFILL, TURN_CLOSE_SUFFIX,
};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, NormalizedWireChunk,
    PenOwner,
};

fn verify_consumed_id(id: u32, acknowledged: &[u32]) -> Result<()> {
    if acknowledged != [id] {
        return Err(WorkerFatalError::ProtocolMismatch(format!(
            "calibration worker acknowledged {acknowledged:?} for forced token {id}"
        )).into());
    }
    Ok(())
}

fn recorded_prefill_ids(ids: Vec<u32>) -> Result<Vec<u32>> {
    if ids.is_empty() {
        return Err(CalibrationError::MissingPrefillIds.into());
    }
    Ok(ids)
}

/// Drive a single calibration capture turn without cross-turn KV slot caching
/// (delegates to [`drive_calibration_turn_with_prefix_cache`] with `prefix_cache = None`).
pub fn drive_teacher_forced_or_on_policy_capture_turn<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    turn_index: usize,
    history: &[CalibrationHistoryEntry],
    mode_header: CalibrationTurnTokens,
    plan_mode: CalibrationPlanMode,
    forced_payload: ForcedPayloadSpec,
    capture: &CaptureRequest,
) -> Result<CalibrationTurnCapture> {
    drive_calibration_turn_with_prefix_cache(
        worker,
        None,
        turn_index,
        history,
        mode_header,
        plan_mode,
        forced_payload,
        capture,
    )
}

/// Capture a thinking span, mode decision, plan, payload, and route close on the worker.
/// Prior turns use their settled wire, optionally restored from a [`CalibrationPrefixSlotCache`].
#[allow(clippy::too_many_arguments)]
pub fn drive_calibration_turn_with_prefix_cache<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    prefix_cache: Option<&mut CalibrationPrefixSlotCache>,
    turn_index: usize,
    history: &[CalibrationHistoryEntry],
    mode_header: CalibrationTurnTokens,
    plan_mode: CalibrationPlanMode,
    forced_payload: ForcedPayloadSpec,
    capture: &CaptureRequest,
) -> Result<CalibrationTurnCapture> {
    let oracle_mode = mode_header.mode;
    let policy = worker.bank_resolution_policy();
    let history_spans = history::prefill_history(worker, prefix_cache, history)?;
    let prefix_wire: String = history_spans.iter().map(|span| span.text.as_str()).collect();
    let base_res = policy.resolve(CartridgeBank::Base);
    let mut span0_tids = Vec::new();
    let mut model_emission = None;
    let requested_bank = CartridgeBank::ThinkingStance;
    let resolved_bank = policy.resolve(requested_bank);
    let mut unconsumed_sample = None;
    let mut thinking_entry_layers = Default::default();
    let result = step_post_think_body(
        worker, resolved_bank, &plan_mode, &mut span0_tids, &mut model_emission, &mut unconsumed_sample,
        capture, &mut thinking_entry_layers,
    );
    let (thinking, close) = match result {
        Ok(body) => body,
        Err(source) => {
            if source.downcast_ref::<portia_core::CoreProtocolError>().is_some()
                || source.downcast_ref::<crate::SessionRunError>().is_some()
            {
                if let Some(emission) = model_emission {
                    return Err(CalibrationError::RejectedThinking {
                        observation: Box::new(RejectedThinkingObservation {
                            turn_index, history_spans, requested_bank, resolved_bank,
                            thinking_token_ids: span0_tids, emission, unconsumed_sample,
                        }),
                        source: Box::new(source),
                    }.into());
                }
            }
            return Err(source);
        }
    };

    let orient_res = policy.resolve(CartridgeBank::OrientTrunk);
    let mode_open_out = worker.prefill(
        orient_res,
        PenOwner::HarnessPen,
        NormalizedWireChunk::normalize(POST_THINK_MODE_OPEN_FRAMING, None),
        KvPrefillDisposition::AppendIntraTurnKv,
        capture,
    )?;
    let router_decision_layers = mode_open_out.captured_layers;
    let router_top_token_ids = mode_open_out.top_token_ids;
    let mut router_ids = recorded_prefill_ids(mode_open_out.token_ids)?;

    let completed_choice = match &mode_header.competing_modes {
        Some(legal) if legal.0.len()>=2 => measure_post_choice(worker,legal,orient_res,turn_index)?,
        _ => None,
    };

    let mut mode_ids = Vec::new();
    let mut label = String::new();
    let mut plan_ids = Vec::new();
    let mut plan_prefix = String::new();
    let mut router_background = Vec::with_capacity(mode_header.tokens.len());
    let plan_res = policy.resolve(CartridgeBank::ModePlan(oracle_mode));
    for (tid, piece) in mode_header.tokens {
        let crosses = piece.ends_with("]\n");
        let bank = if crosses { plan_res } else { orient_res };
        let out = worker.consume_token(bank, PenOwner::RouterPen, tid, capture)?;
        verify_consumed_id(tid, &out.token_ids)?;
        if crosses {
            plan_ids.push(tid);
            plan_prefix.push_str(&piece);
        } else {
            router_ids.push(tid);
            mode_ids.push(tid);
            label.push_str(&piece);
            router_background.push(RouterBackgroundStep {
                token_id: tid, token_piece: piece, captured_layers: out.captured_layers,
            });
        }
    }
    let framing = if plan_ids.is_empty() {
        POST_MODE_FRAMING
    } else {
        POST_MODE_FRAMING.trim_start_matches('\n')
    };
    plan_prefix.push_str(framing);
    let plan_open = worker.prefill(
        plan_res,
        PenOwner::HarnessPen,
        NormalizedWireChunk::normalize(framing, Some(oracle_mode)),
        KvPrefillDisposition::AppendIntraTurnKv,
        capture,
    )?;
    plan_ids.extend(recorded_prefill_ids(plan_open.token_ids)?);
    let plan_token_start = Some(plan_ids.len());
    let plan_outcome = step_calibration_plan(
        worker,
        oracle_mode,
        plan_res,
        mode_header.newline_id,
        plan_mode,
        capture,
        plan_open.captured_layers,
        plan_open.top_token_ids,
        &mut plan_ids,
    )?;
    let generated_plan_line = plan_outcome.generated_plan_line;
    let plan_rows = plan_outcome.plan_rows;

    let payload_res = policy.resolve(CartridgeBank::ModePayload(oracle_mode));
    let (mut payload_ids, mut prev_layers, mut prev_top_ids) =
        if plan_outcome.remaining_post_plan_framing.is_empty() {
            (Vec::new(), plan_outcome.last_layers, plan_outcome.last_top_ids)
        } else {
            let post_plan_out = worker.prefill(
                payload_res,
                PenOwner::HarnessPen,
                NormalizedWireChunk::normalize(
                    &plan_outcome.remaining_post_plan_framing,
                    Some(oracle_mode),
                ),
                KvPrefillDisposition::AppendIntraTurnKv,
                capture,
            )?;
            (
                recorded_prefill_ids(post_plan_out.token_ids)?,
                post_plan_out.captured_layers,
                post_plan_out.top_token_ids,
            )
        };

    let (body_tokens, close_tag_tokens) = resolve_forced_payload_tokens(
        worker,
        oracle_mode,
        forced_payload,
        capture,
        &mut prev_layers,
        &mut prev_top_ids,
    )?;
    let boundaries =
        classify_payload_capture_boundaries(&body_tokens.tokens, &close_tag_tokens.tokens);
    let mut payload_rows = Vec::with_capacity(boundaries.len());
    for (pos, boundary) in boundaries {
        let step = if pos < body_tokens.steps.len() {
            &body_tokens.steps[pos]
        } else {
            &close_tag_tokens.steps[pos - body_tokens.steps.len()]
        };
        payload_rows.push(CapturedPayloadBoundaryRow {
            unmasked_top_token_id: step.unmasked_top_token_id,
            boundary,
            position: pos,
            target_token_id: step.target_token_id,
            competitor_token_id: step.competitor_token_id,
            captured_layers: step.preceding_layers.clone(),
        });
    }

    let close_out = worker.prefill_untraced(
        base_res,
        PenOwner::HarnessPen,
        NormalizedWireChunk::normalize(TURN_CLOSE_SUFFIX, Some(oracle_mode)),
        KvPrefillDisposition::AppendIntraTurnKv,
    )?;
    let ((last_id, last_piece), preceding) = close_tag_tokens
        .tokens
        .split_last()
        .ok_or(CalibrationError::EmptyForcedRouteSuffix)?;
    let payload_tokens = payload_ids.len()..payload_ids.len() + body_tokens.tokens.len();
    payload_ids.extend(body_tokens.tokens.iter().chain(preceding).map(|(id, _)| id));
    let mut close_ids = vec![*last_id];
    close_ids.extend(recorded_prefill_ids(close_out.token_ids)?);

    let payload_body_str: String = body_tokens.tokens.iter().map(|(_, p)| p.as_str()).collect();
    let mut spans = emit_active_replay_spans_for_turn(turn_index, oracle_mode, &thinking, &generated_plan_line, &payload_body_str, &policy);
    spans[1].text = format!("{POST_THINK_MODE_OPEN_FRAMING}{label}");
    spans[2].text = format!("{plan_prefix}{}", plan_outcome.consumed_text);
    let payload_start = plan_outcome.remaining_post_plan_framing.len();
    let payload_bytes = payload_start..payload_start + payload_body_str.len();
    spans[3].text = plan_outcome.remaining_post_plan_framing;
    spans[3].text.push_str(&payload_body_str);
    for (_, piece) in preceding { spans[3].text.push_str(piece); }
    spans[4].text = format!("{last_piece}{TURN_CLOSE_SUFFIX}");
    for (span, ids) in spans.iter_mut().zip([span0_tids, router_ids, plan_ids, payload_ids, close_ids]) {
        span.token_ids = ids;
    }
    let [_, mut mode_label, ..] = emit_settled_replay_spans_for_turn(turn_index, oracle_mode, "", "", &policy);
    mode_label.text = label;
    mode_label.token_ids = mode_ids;
    let settled_tail_spans = [mode_label, spans[2].clone(), spans[3].clone(), spans[4].clone()];
    spans[1].captured_layers = router_decision_layers.clone();
    let mut full_turn_wire = prefix_wire;
    for span in &spans { full_turn_wire.push_str(&span.text); }
    spans[0].thinking_budget_forced = matches!(close, CalibrationThinkingClose::HarnessForced { .. });
    Ok(CalibrationTurnCapture {
        completed_choice,
        wire_style: QwenTurnWireStyle::PostThinkDirect,
        history_spans,
        plan_token_start,
        settled_tail_spans,
        router_top_token_ids,
        thinking_entry_layers,
        post_think: Some(CalibrationThinkingTrace {
            close: Some(close),
            text: spans[0].text.clone(),
            token_ids: spans[0].token_ids.clone(),
            teacher_forced: close == CalibrationThinkingClose::TeacherForced,
            model_emission,
        }),
        oracle_mode,
        generated_plan_line,
        router_decision_layers,
        router_background,
        plan_rows,
        payload_rows,
        payload_tokens,
        payload_bytes,
        full_turn_wire,
        spans,
    })
}

fn measure_post_choice<W:WorkerTransport+?Sized>(
    worker:&mut W, legal:&portia_core::LegalModeSet, bank:CartridgeBank, turn:usize,
) -> Result<Option<CalibrationModeChoice>> {
    let owner=worker.active_kv_slot_id().to_owned();
    let fork=format!("{owner}.portia-calibration.mode.{turn}");
    if !worker.clone_kv_slot(&owner,&fork)? { return Ok(None); }
    worker.select_kv_slot(&fork);
    let measured=(||{
        let mut grammar=Some(portia_core::relay::RelayMachine::mode_label_grammar(legal));
        let Some(GrammarCartridgeSpec::LiteralSet(literals))=&grammar else {return Ok(None)};
        let labels=literals.as_slice().to_owned();
        let bound=labels.iter().map(String::len).max().unwrap_or(0);
        let mut text=String::new();
        let mut token_ids=Vec::new();
        for _ in 0..bound {
            let sample=worker.sample_token(bank,PenOwner::RouterPen,RelayPhase::ModeLabel,None,grammar.take(),None)?;
            if sample.token_piece.is_empty(){return Ok(None);}
            text.push_str(&sample.token_piece);
            if !labels.iter().any(|label|label.starts_with(&text)){return Ok(None);}
            let mode = legal.0.iter().copied().find(|mode| {
                text.strip_suffix('\n').unwrap_or(&text) == format!(" {}]", mode.as_str())
            });
            let consume_bank = if let Some(mode) = mode.filter(|_| sample.token_piece.ends_with("]\n")) {
                worker.bank_resolution_policy().resolve(CartridgeBank::ModePlan(mode))
            } else {
                bank
            };
            let ack=worker.consume_token(consume_bank,PenOwner::RouterPen,sample.token_id,&CaptureRequest::none())?;
            verify_consumed_id(sample.token_id,&ack.token_ids)?;
            token_ids.push(sample.token_id);
            if labels.contains(&text) {
                return Ok(mode.map(|mode|CalibrationModeChoice{mode,legal:legal.clone(),token_ids}));
            }
        }
        Ok(None)
    })();
    worker.select_kv_slot(&owner);
    worker.drop_kv_slot(&fork)?;
    measured
}

#[allow(clippy::too_many_arguments)]
fn step_post_think_body<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    thinking_bank: CartridgeBank,
    plan_mode: &CalibrationPlanMode,
    span0_tids: &mut Vec<u32>,
    model_emission: &mut Option<CalibrationThoughtEmission>,
    unconsumed_sample: &mut Option<(u32, String)>,
    capture: &CaptureRequest,
    entry_layers: &mut portia_core::LayerMap<portia_core::CapturedLayerState>,
) -> Result<(String, CalibrationThinkingClose)> {
    let untraced = CaptureRequest::none();
    let thinking_tokens = worker.provenance().qwen_thinking_tokens();
    let prefill = |worker: &mut W, text: &str| {
        let out = worker.prefill_untraced(
            thinking_bank, PenOwner::HarnessPen,
            NormalizedWireChunk::from_user_prompt_envelope(text),
            KvPrefillDisposition::AppendIntraTurnKv,
        )?;
        recorded_prefill_ids(out.token_ids)
    };
    let capture_open = |worker: &mut W| {
        worker.prefill(thinking_bank, PenOwner::HarnessPen,
            NormalizedWireChunk::from_user_prompt_envelope(POST_THINK_TURN_OPEN_PREFILL),
            KvPrefillDisposition::AppendIntraTurnKv, capture)
    };
    match plan_mode {
        CalibrationPlanMode::TeacherForced { thinking, thinking_tokens: pieces, .. } => {
            let declared = thinking_tokens.checked_body(thinking, &[])?.unwrap_or(thinking);
            let encoded: String = pieces.iter().map(|(_, piece)| piece.as_str()).collect();
            let ids: Vec<_> = pieces.iter().map(|(id, _)| *id).collect();
            let body = thinking_tokens.checked_body(&encoded, &ids)?;
            for (index, (tid, piece)) in pieces.iter().enumerate() {
                thinking_tokens.validate_close_piece(*tid, piece)?;
                if (*tid == thinking_tokens.think_close && index + 1 != ids.len())
                    || (body.is_some() && index + 1 == ids.len() && piece.is_empty())
                {
                    return Err(portia_core::CoreProtocolError::BoundaryViolation(
                        "teacher-forced token after </think>".into(),
                    ).into());
                }
            }
            if !pieces.is_empty() && body.unwrap_or(&encoded) != declared {
                return Err(portia_core::CoreProtocolError::BoundaryViolation(
                    "forced thinking tokens disagree with declared thought".into(),
                ).into());
            }
            let opening = capture_open(worker)?;
            span0_tids.extend(recorded_prefill_ids(opening.token_ids)?);
            *entry_layers = opening.captured_layers;
            if pieces.is_empty() {
                span0_tids.extend(prefill(worker, &format!("{declared}</think>"))?);
            } else {
                for tid in ids {
                    let ack = worker.consume_token(thinking_bank, PenOwner::PayloadPen, tid, &untraced)?;
                    verify_consumed_id(tid, &ack.token_ids)?;
                    span0_tids.push(tid);
                }
                if body.is_none() {
                    span0_tids.extend(prefill(worker, "</think>")?);
                }
            }
            Ok((declared.to_owned(), CalibrationThinkingClose::TeacherForced))
        }
        CalibrationPlanMode::OnPolicy { decode_policy } => {
            let opening = capture_open(worker)?;
            span0_tids.extend(recorded_prefill_ids(opening.token_ids)?);
            *entry_layers = opening.captured_layers;
            let emission_start = span0_tids.len();
            let max_plan_tokens = decode_policy.max_thinking_tokens;
            if max_plan_tokens == 0 && !decode_policy.force_thinking_close(RelayPhase::ThinkingBody) {
                return Err(crate::SessionRunError::TokenBudgetExceeded {
                    tokens_generated: 0, token_budget: 0, phase_at_exhaustion: "ThinkingBody".into(),
                    partial_text: POST_THINK_TURN_OPEN_PREFILL.to_owned(),
                }.into());
            }
            let active_slot = worker.active_kv_slot_id().to_string();
            let raw_req = GenerateRawTokensRequest {
                phase: Some(RelayPhase::ThinkingBody),
                slot_id: None,
                prompt_token_ids: Vec::new(),
                prefix_slot_id: Some(active_slot),
                append_token_ids: Vec::new(),
                max_new_tokens: max_plan_tokens,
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
            let raw_think = if max_plan_tokens == 0 {
                *model_emission = Some(CalibrationThoughtEmission {
                    stop_reason: Some(portia_core::GenerationStopReason::LengthCapCensored),
                    span_tokens: Some([emission_start, emission_start]),
                    ..Default::default()
                });
                String::new()
            } else { match worker.generate_raw_tokens(raw_req) {
                Ok(reply) => {
                    // The batch has already advanced KV. Record its acknowledged body before
                    // strict budget and wire validation; the separate stop token is not consumed.
                    let budget = crate::SessionRunError::check_raw_thinking_budget(&reply, 0, max_plan_tokens, POST_THINK_TURN_OPEN_PREFILL);
                    span0_tids.extend_from_slice(&reply.emitted_token_ids);
                    let emission = model_emission.insert(CalibrationThoughtEmission {
                        stop_reason: Some(reply.stop_reason),
                        span_tokens: Some([emission_start, span0_tids.len()]),
                        text: reply.text.clone(),
                        token_ids: reply.emitted_token_ids,
                    });
                    budget?;
                    let body = thinking_tokens.checked_raw_body(&reply.text, &emission.token_ids, reply.stop_reason)?;
                    if let Some(body) = body {
                        return Ok((body.to_owned(), CalibrationThinkingClose::ModelGenerated));
                    }
                    if let Some(stop_tid) = reply
                        .stop_reason.token_id()
                        .filter(|id| *id == thinking_tokens.think_close)
                    {
                        let closed = worker.consume_token(
                            thinking_bank,
                            PenOwner::PayloadPen,
                            stop_tid,
                            &untraced,
                        )?;
                        verify_consumed_id(stop_tid, &closed.token_ids)?;
                        span0_tids.push(stop_tid);
                        return Ok((reply.text, CalibrationThinkingClose::ModelGenerated));
                    }
                    if let Some(id) = reply.stop_reason.token_id() {
                        return Err(portia_core::CoreProtocolError::BoundaryViolation(format!(
                            "unclosed <think> in ThinkingBody: terminal token {id} before </think>"
                        )).into());
                    }
                    reply.text
                }
                Err(err)
                    if err.downcast_ref::<WorkerFatalError>().is_some_and(|wf| {
                        matches!(wf, WorkerFatalError::UnknownOp { .. })
                    }) =>
                {
                    let emitted = model_emission.insert(CalibrationThoughtEmission {
                        span_tokens: Some([emission_start, emission_start]),
                        ..CalibrationThoughtEmission::default()
                    });
                    let mut text = String::new();
                    for step in 0..max_plan_tokens {
                        let sampled = worker.sample_token(
                            thinking_bank, PenOwner::PayloadPen, RelayPhase::ThinkingBody, None,
                            (step == 0).then_some(GrammarCartridgeSpec::Unconstrained),
                            Some(decode_policy.thinking_sampling),
                        )?;
                        *unconsumed_sample = Some((sampled.token_id, sampled.token_piece.clone()));
                        if sampled.token_id == thinking_tokens.im_end || sampled.token_id == thinking_tokens.endoftext {
                            emitted.stop_reason = Some(portia_core::relay::GenerationStopReason::StopToken { token_id: sampled.token_id });
                            return Err(portia_core::CoreProtocolError::BoundaryViolation(format!(
                                "unclosed <think> in ThinkingBody: terminal token {} before </think>", sampled.token_id
                            )).into());
                        }
                        thinking_tokens.validate_close_piece(sampled.token_id, &sampled.token_piece)?;
                        text.push_str(&sampled.token_piece);
                        let body = thinking_tokens.checked_body(&text, &[sampled.token_id])?;
                        let consumed = worker.consume_token(
                            thinking_bank,
                            PenOwner::PayloadPen,
                            sampled.token_id,
                            &untraced,
                        )?;
                        verify_consumed_id(sampled.token_id, &consumed.token_ids)?;
                        *unconsumed_sample = None;
                        span0_tids.push(sampled.token_id);
                        if sampled.token_id != thinking_tokens.think_close {
                            emitted.span_tokens = Some([emission_start, span0_tids.len()]);
                            emitted.token_ids.push(sampled.token_id);
                            emitted.text.push_str(&sampled.token_piece);
                        }
                        if let Some(body) = body {
                            emitted.stop_reason = Some(if sampled.token_id == thinking_tokens.think_close {
                                portia_core::GenerationStopReason::StopToken { token_id: sampled.token_id }
                            } else {
                                portia_core::GenerationStopReason::StopDelimiter
                            });
                            return Ok((body.to_owned(), CalibrationThinkingClose::ModelGenerated));
                        }
                    }
                    emitted.stop_reason.get_or_insert(portia_core::relay::GenerationStopReason::LengthCapCensored);
                    text
                }
                Err(err) => return Err(err),
            }};
            let generated = span0_tids.len() - emission_start;
            if generated != max_plan_tokens || !decode_policy.force_thinking_close(RelayPhase::ThinkingBody) {
                return Err(crate::SessionRunError::TokenBudgetExceeded {
                    tokens_generated: generated, token_budget: max_plan_tokens, phase_at_exhaustion: "ThinkingBody".into(),
                    partial_text: format!("{POST_THINK_TURN_OPEN_PREFILL}{raw_think}"),
                }.into());
            }
            let close = thinking_tokens.think_close;
            let ack = worker.consume_token(thinking_bank, PenOwner::HarnessPen, close, &untraced)?;
            verify_consumed_id(close, &ack.token_ids)?;
            let span_token_index = span0_tids.len();
            span0_tids.push(close);
            Ok((
                raw_think,
                CalibrationThinkingClose::HarnessForced {
                    max_thinking_tokens: max_plan_tokens,
                    token_id: close,
                    span_token_index,
                },
            ))
        }
    }
}

#[cfg(test)]
mod tests;
