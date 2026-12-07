use super::*;
use crate::episode::coalgebra::EpisodeConsumeCont;
use portia_core::machine::TurnConsumeCont;

/// Replay `tape` through `initial` purely in CPU memory with zero GPU or container dependencies (`ADR-11`).
pub fn replay_episode_from_tape<P, Obs, EnvState>(
    initial: EpisodeStep<P, Obs, EnvState>,
    tape: &EpisodeReplayTape<Obs, EnvState>,
) -> Result<(EnvState, SessionSummaryReceipt, Vec<EpisodeWireSpan>)>
where
    P: WireProtocol,
    Obs: EpisodeObservation<P>,
    EnvState: EpisodeEnvCoalgebra<P, Observation = Obs> + Clone,
{
    let mut cur = initial;
    let mut idx = 0usize;
    loop {
        if let EpisodeStep::Complete {
            env_state,
            receipt,
            spans,
        } = cur
        {
            if idx != tape.0.len() {
                return Err(RuntimeError::invalid_transition(format!(
                    "replay tape has {} unconsumed trailing entries after Complete",
                    tape.0.len() - idx
                )));
            }
            return Ok((env_state, *receipt, spans));
        }
        let Some(recorded) = tape.0.get(idx) else {
            return Err(RuntimeError::invalid_transition(format!(
                "replay tape exhausted early at effect index {idx}"
            )));
        };
        idx += 1;
        cur = match (cur, recorded) {
            (
                EpisodeStep::Prefill { req, cont },
                RecordedEffectReply::SqlPrefill { demand, reply },
            ) => {
                if !compatible_sql_prefill_demand(&req, demand)
                    || cont.env_state.sql_session_socket().is_none()
                {
                    return Err(RuntimeError::invalid_transition(format!(
                        "SQL wire prefill demand mismatch at effect {idx}"
                    )));
                }
                cont.resume(reply.clone())?
            }
            (EpisodeStep::Prefill { cont, .. }, RecordedEffectReply::Prefill(r)) => {
                if cont.env_state.sql_session_socket().is_some() {
                    return Err(RuntimeError::invalid_transition(
                        "legacy prefill lacks SQL socket wire witness",
                    ));
                }
                cont.resume(r.clone())?
            }
            (EpisodeStep::SampleToken { cont, .. }, RecordedEffectReply::SampleToken(r)) => {
                cont.resume(r.clone())?
            }
            (EpisodeStep::ConsumeToken { cont, .. }, RecordedEffectReply::ConsumeToken(r)) => {
                cont.resume(r.clone())?
            }
            (EpisodeStep::GenerateSpan { req, cont }, RecordedEffectReply::BoundGenerateSpan { binding, reply }) => {
                let mut expected = ExoGenerationBinding::for_reply(&req, reply);
                if let Some(intervention) = &reply.deflated_intervention {
                    expected.sampling.seed = Some(intervention.effective_seed);
                }
                if binding != &expected {
                    return Err(RuntimeError::invalid_transition(format!(
                        "Exo generation binding mismatch at effect {idx}: recorded {binding:?}, requested {expected:?}"
                    )));
                }
                cont.resume(reply.clone())?
            }
            (EpisodeStep::GenerateSpan { req, cont }, RecordedEffectReply::GenerateSpan(r)) => {
                if req.wire_profile != portia_core::exo::ExoWireProfile::LegacyJson {
                    return Err(RuntimeError::invalid_transition("legacy tape predates the native Exo wire profile"));
                }
                cont.resume(r.clone())?
            }
            (
                EpisodeStep::ReplayFromSnapshot { cont, .. },
                RecordedEffectReply::ReplayFromSnapshot(r),
            ) => cont.resume(r.clone())?,
            (EpisodeStep::SpliceKvSlot { cont, .. }, RecordedEffectReply::SpliceKvSlot(r)) => {
                cont.resume(r.clone())?
            }
            (
                EpisodeStep::ExecAction { req, cont, .. },
                RecordedEffectReply::ExecAction {
                    witness,
                    env_state,
                    observation,
                },
            ) => {
                if let Some(expected) = witness {
                    if let Some(field) = expected.mismatched_field(&req)? {
                        return Err(demand_mismatch(
                            "exec_action", field, req.ui_turn_index, idx - 1,
                        ));
                    }
                }
                cont.resume(ExecActionReply {
                    env_state: env_state.clone(),
                    observation: observation.clone(),
                })?
            }
            (
                EpisodeStep::SuspendedAsk {
                    widget,
                    ask_payload,
                    cont,
                },
                RecordedEffectReply::SuspendedAsk {
                    ui_turn_index,
                    widget: expected,
                    prompt,
                    reply,
                },
            ) => {
                let mismatch = if *ui_turn_index != cont.ui_turn_index {
                    Some("ui_turn_index")
                } else if widget != *expected {
                    Some("widget")
                } else if ask_payload != *prompt {
                    Some("prompt")
                } else {
                    None
                };
                if let Some(field) = mismatch {
                    return Err(demand_mismatch(
                        "suspended_ask", field, cont.ui_turn_index, idx - 1,
                    ));
                }
                cont.resume(reply.clone())?
            }
            (EpisodeStep::SuspendedAsk { cont, .. }, RecordedEffectReply::Interrupt(r)) => {
                cont.resume(r.clone())?
            }
            (_, other) => {
                let kind = match other {
                    RecordedEffectReply::Prefill(_) | RecordedEffectReply::SqlPrefill { .. } => {
                        "prefill"
                    }
                    RecordedEffectReply::SampleToken(_) => "sample_token",
                    RecordedEffectReply::ConsumeToken(_) => "consume_token",
                    RecordedEffectReply::GenerateSpan(_) | RecordedEffectReply::BoundGenerateSpan { .. } => "generate_span",
                    RecordedEffectReply::ReplayFromSnapshot(_) => "replay_from_snapshot",
                    RecordedEffectReply::SpliceKvSlot(_) => "splice_kv_slot",
                    RecordedEffectReply::ExecAction { .. } => "exec_action",
                    RecordedEffectReply::SuspendedAsk { .. } => "suspended_ask",
                    RecordedEffectReply::Interrupt(_) => "interrupt",
                };
                return Err(RuntimeError::invalid_transition(format!(
                    "replay tape effect mismatch at index {}: unexpected reply variant `{kind}`",
                    idx - 1
                )));
            }
        };
    }
}

fn compatible_recorded_prefill_banks(
    expected_req: CartridgeBank,
    expected_res: CartridgeBank,
    recorded_req: CartridgeBank,
    recorded_res: CartridgeBank,
) -> bool {
    expected_res == recorded_res
        && (expected_req == recorded_req
            || (expected_req == CartridgeBank::tool_observation(false)
                && recorded_req == CartridgeBank::tool_observation(true)
                && recorded_res == CartridgeBank::Base))
}

fn compatible_sql_prefill_demand(req: &PrefillDemand, recorded: &PrefillDemand) -> bool {
    compatible_recorded_prefill_banks(
        req.requested_bank,
        req.resolved_bank,
        recorded.requested_bank,
        recorded.resolved_bank,
    ) && req.pen == recorded.pen
        && req.chunk == recorded.chunk
        && req.token_batches == recorded.token_batches
        && req.kv_disposition == recorded.kv_disposition
}

fn demand_mismatch(kind: &str, field: &str, turn: usize, index: usize) -> RuntimeError {
    RuntimeError::invalid_transition(format!(
        "{kind} demand mismatch: {field} at UI turn {turn} (effect index {index})"
    ))
}

/// Deterministically step a live domain environment against a recorded [`EpisodeWireSpan`] trace
/// offline with `0` GPU worker calls, verifying span-by-span bank/pen/wire parity (`Option A`).
pub fn drive_episode_replay<P, Obs, EnvState>(
    initial: EpisodeStep<P, Obs, EnvState>,
    recorded_spans: &[EpisodeWireSpan],
    provenance: &crate::stdio_client::RuntimeProvenance,
    mut exec_fn: impl FnMut(EnvState, &ExecActionDemand<P>) -> Result<(EnvState, Obs)>,
    mut ask_handler: impl FnMut(&AskWidgetKind, &str) -> Result<SessionInterruptReply>,
) -> std::result::Result<(EnvState, SessionSummaryReceipt), RuntimeError>
where
    P: WireProtocol,
    Obs: EpisodeObservation<P>,
    EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>,
{
    let mut cur = initial;
    let mut span_cursor = 0usize;

    loop {
        match cur {
            EpisodeStep::Prefill { req, cont } => {
                let Some(rec) = recorded_spans.get(span_cursor) else {
                    return Err(RuntimeError::invalid_transition(format!(
                        "recorded_spans exhausted before Prefill at cursor {span_cursor}"
                    )));
                };
                span_cursor += 1;
                if rec.kind != cont.span_kind
                    || rec.pen != req.pen
                    || !compatible_recorded_prefill_banks(
                        req.requested_bank,
                        req.resolved_bank,
                        rec.requested_bank,
                        rec.resolved_bank,
                    )
                {
                    return Err(RuntimeError::invalid_transition(format!(
                        "Prefill span mismatch at cursor {}: expected ({:?}, {:?}, {:?}->{:?}), got ({:?}, {:?}, {:?}->{:?})",
                        span_cursor - 1,
                        cont.span_kind,
                        req.pen,
                        req.requested_bank,
                        req.resolved_bank,
                        rec.kind,
                        rec.pen,
                        rec.requested_bank,
                        rec.resolved_bank,
                    )));
                }
                if req.token_batches.is_empty() && rec.text != req.chunk.as_str() {
                    return Err(RuntimeError::invalid_transition(format!(
                        "Prefill text mismatch at cursor {}",
                        span_cursor - 1
                    )));
                }
                let opening = span_cursor == 1 && cont.turn_cont.is_none();
                let reply = PrefillReply {
                    model_family: opening.then(|| provenance.protocol_family()).flatten()
                        .filter(|family| family.is_qwen3() || family.is_qwen3_5()),
                    qwen_thinking_tokens: provenance.qwen_thinking_tokens.filter(|_| opening),
                    token_ids: rec.token_ids.clone(),
                    captured_layers: rec.captured_layers.clone(),
                    captured_sites: rec.captured_sites.clone(),
                };
                cur = cont.resume(reply)?;
            }
            EpisodeStep::SampleToken { req, mut cont } => {
                let Some(rec) = recorded_spans.get(span_cursor) else {
                    return Err(RuntimeError::invalid_transition(format!(
                        "recorded_spans exhausted before SampleToken at cursor {span_cursor}"
                    )));
                };
                span_cursor += 1;
                let EpisodeSpanKind::AssistantRelaySpan { phase, .. } = rec.kind else {
                    return Err(RuntimeError::invalid_transition(format!(
                        "expected AssistantRelaySpan for SampleToken at cursor {}",
                        span_cursor - 1
                    )));
                };
                if phase != req.phase
                    || rec.pen != req.pen
                    || rec.producer_bank != Some(req.resolved_bank)
                {
                    return Err(RuntimeError::invalid_transition(format!(
                        "SampleToken span mismatch at cursor {}",
                        span_cursor - 1
                    )));
                }
                let (cons_cont, consume_mount) = if phase == RelayPhase::ThinkingBody
                    && rec.token_ids.len() > 1
                {
                    // The pending sample already charged one ID. The live raw call consumed the full batch.
                    let counts = &mut cont.ledger.turn_tokens_generated;
                    counts.add(phase, rec.token_ids.len() - 1);
                    let generated = counts.in_phase(phase);
                    let limit = cont.ledger.config.decode_policy.limit(phase);
                    if generated > limit {
                        return Err(crate::SessionRunError::TokenBudgetExceeded {
                            tokens_generated: generated,
                            token_budget: limit,
                            phase_at_exhaustion: format!("{phase:?}"),
                            partial_text: P::partial_wire_text(&cont.turn_cont.state) + &rec.text,
                        }
                        .into());
                    }
                    let state = P::replay_thinking_span(
                        cont.turn_cont.state, rec.token_ids.clone(), &rec.text,
                    )?;
                    let consume = EpisodeConsumeCont {
                        env_state: cont.env_state,
                        ledger: cont.ledger,
                        turn_cont: TurnConsumeCont { state, spec: cont.turn_cont.spec },
                    };
                    (consume, (req.requested_bank, req.resolved_bank, req.pen))
                } else {
                    let token_id = rec.token_ids.first().copied().ok_or_else(|| {
                        RuntimeError::invalid_transition("recorded trunk span has empty token_ids")
                    })?;
                    let after_sample = cont.resume(SampleTokenReply {
                        token_id,
                        token_piece: rec.text.clone(),
                        token_ids: rec.token_ids.clone(),
                    })?;
                    let EpisodeStep::ConsumeToken { req, cont } = after_sample else {
                        return Err(RuntimeError::invalid_transition(
                            "SampleToken continuation did not transition to ConsumeToken",
                        ));
                    };
                    (cont, (req.requested_bank, req.resolved_bank, req.pen))
                };
                if (rec.requested_bank, rec.resolved_bank, rec.pen) != consume_mount {
                    return Err(RuntimeError::invalid_transition(format!(
                        "ConsumeToken bank/pen mismatch at cursor {}",
                        span_cursor - 1
                    )));
                }
                cur = cons_cont.resume(ConsumeTokenReply {
                    token_ids: rec.token_ids.clone(),
                    captured_layers: rec.captured_layers.clone(),
                    captured_sites: rec.captured_sites.clone(),
                })?;
            }
            EpisodeStep::ConsumeToken { req, cont } => {
                let Some(rec) = recorded_spans.get(span_cursor) else {
                    return Err(RuntimeError::invalid_transition(format!(
                        "recorded_spans exhausted before ConsumeToken at cursor {span_cursor}"
                    )));
                };
                span_cursor += 1;
                if rec.token_ids.as_slice() != [req.token_id]
                    || rec.requested_bank != req.requested_bank
                    || rec.resolved_bank != req.resolved_bank
                    || rec.pen != req.pen
                {
                    return Err(RuntimeError::invalid_transition(format!(
                        "ConsumeToken mismatch at cursor {}",
                        span_cursor - 1
                    )));
                }
                cur = cont.resume(ConsumeTokenReply {
                    token_ids: rec.token_ids.clone(),
                    captured_layers: rec.captured_layers.clone(),
                    captured_sites: rec.captured_sites.clone(),
                })?;
            }
            EpisodeStep::GenerateSpan { req, cont } => {
                let ui_turn_idx = cont.ledger.ui_turn_index()?;
                let count = recorded_spans[span_cursor..]
                    .iter()
                    .take_while(|s| {
                        matches!(
                            s.kind,
                            EpisodeSpanKind::AssistantRelaySpan { turn_index, .. }
                                if turn_index == ui_turn_idx
                        )
                    })
                    .count();
                if count == 0 {
                    return Err(RuntimeError::invalid_transition(format!(
                        "missing AssistantRelaySpan block for GenerateSpan turn {ui_turn_idx} at cursor {span_cursor}"
                    )));
                }
                let turn_slice = &recorded_spans[span_cursor..span_cursor + count];
                span_cursor += count;
                let reply = reconstruct_span_reply_from_wire(&req, turn_slice)?;
                cur = cont.resume(reply)?;
            }
            EpisodeStep::ReplayFromSnapshot { req, cont } => {
                let replayed_suffix_tokens: usize =
                    req.suffix_spans.iter().map(|s| s.token_ids.len()).sum();
                let seq_len_after = req.prefix_unchanged_tokens + replayed_suffix_tokens;
                cur = cont.resume(ReplayFromSnapshotReply {
                    snapshot_id: req.snapshot_id,
                    prefix_unchanged_tokens: req.prefix_unchanged_tokens,
                    replayed_suffix_tokens,
                    seq_len_after,
                })?;
            }
            EpisodeStep::SpliceKvSlot { req, cont } => {
                let recompute_from = req
                    .splice
                    .prefix_unchanged_tokens
                    .saturating_sub(req.splice.collar_tokens);
                let replacement_tokens: usize = req
                    .replacement_spans
                    .iter()
                    .map(|s| s.token_ids.len())
                    .sum();
                let seq_len_after = recompute_from + replacement_tokens;
                let tokens_saved = req
                    .splice
                    .old_suffix_start_token
                    .saturating_sub(req.splice.new_suffix_start_token);
                cur = cont.resume(SpliceKvSlotReply {
                    receipt: ExoSpliceReceipt {
                        regime: req.splice.regime,
                        prefix_unchanged_tokens: req.splice.prefix_unchanged_tokens,
                        old_suffix_start_token: req.splice.old_suffix_start_token,
                        new_suffix_start_token: req.splice.new_suffix_start_token,
                        collar_recompute_tokens: req.splice.collar_tokens,
                        tokens_saved,
                    },
                    seq_len_after,
                })?;
            }
            EpisodeStep::ExecAction {
                req,
                env_state,
                cont,
            } => {
                let (next_env, observation) = exec_fn(env_state, &req)?;
                cur = cont.resume(ExecActionReply {
                    env_state: next_env,
                    observation,
                })?;
            }
            EpisodeStep::SuspendedAsk {
                widget,
                ask_payload,
                cont,
            } => {
                let reply = ask_handler(&widget, &ask_payload)?;
                cur = cont.resume(reply)?;
            }
            EpisodeStep::Complete {
                env_state,
                receipt,
                spans,
            } => {
                if span_cursor != recorded_spans.len() || spans.as_slice() != recorded_spans {
                    return Err(RuntimeError::invalid_transition(format!(
                        "replayed EpisodeWireSpan trace diverged from recorded_spans (consumed {span_cursor}/{})",
                        recorded_spans.len()
                    )));
                }
                return Ok((env_state, *receipt));
            }
        }
    }
}
