use super::*;

/// Drive a pure [`EpisodeStep`] coalgebra synchronously against any [`WorkerTransport`],
/// optionally recording every effect reply into `tape` (`ADR-05`, `ADR-11`).
pub fn drive_episode_sync<P, EnvState, W>(
    initial: EpisodeStep<P, EnvState::Observation, EnvState>,
    worker: &mut W,
    mut exec_fn: impl FnMut(EnvState, &ExecActionDemand<P>) -> Result<(EnvState, EnvState::Observation)>,
    mut ask_handler: impl FnMut(&AskWidgetKind, &str) -> Result<SessionInterruptReply>,
    mut tape: Option<&mut EpisodeReplayTape<EnvState::Observation, EnvState>>,
) -> Result<(EnvState, SessionSummaryReceipt, Vec<EpisodeWireSpan>)>
where
    P: WireProtocol,
    EnvState: EpisodeEnvCoalgebra<P> + Clone,
    W: WorkerTransport + ?Sized,
{
    let mut cur = initial;
    loop {
        match cur {
            EpisodeStep::Prefill { req, cont } => {
                let is_task_open = cont.turn_cont.is_none()
                    && cont.ledger.spans.is_empty()
                    && matches!(
                        cont.span_kind,
                        EpisodeSpanKind::EnvironmentSocket { .. }
                            | EpisodeSpanKind::UserPromptSegment { .. }
                    );
                let reply = execute_worker_prefill(
                    worker,
                    &req,
                    is_task_open,
                    cont.ledger.config.reset_policy,
                    &cont.ledger.config.capture,
                )?;
                if let Some(t) = tape.as_deref_mut() {
                    let effect = if cont.env_state.sql_session_socket().is_some() {
                        RecordedEffectReply::SqlPrefill {
                            demand: req.clone(),
                            reply: reply.clone(),
                        }
                    } else {
                        RecordedEffectReply::Prefill(reply.clone())
                    };
                    t.0.push(effect);
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::SampleToken { req, cont } => {
                let grammar_spec = match (&req.grammar_spec, req.requested_bank) {
                    (Some(GrammarCartridgeSpec::Unconstrained), CartridgeBank::ModePayload(m)) => {
                        Some(
                            worker
                                .manifest_mode_grammar(m)
                                .unwrap_or(GrammarCartridgeSpec::Unconstrained),
                        )
                    }
                    (other, _) => other.clone(),
                };
                let out = worker.sample_token(
                    req.resolved_bank,
                    req.pen,
                    req.phase,
                    req.allowed_token_ids,
                    grammar_spec,
                    cont.ledger.config.decode_policy.sampling(req.phase),
                )?;
                let reply = SampleTokenReply {
                    token_id: out.token_id,
                    token_piece: out.token_piece,
                    token_ids: out.token_ids,
                };
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::SampleToken(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::ConsumeToken { req, cont } => {
                let out = worker.consume_token(
                    req.resolved_bank,
                    req.pen,
                    req.token_id,
                    &cont.ledger.config.capture,
                )?;
                let reply = ConsumeTokenReply {
                    token_ids: out.token_ids,
                    captured_layers: out.captured_layers,
                    captured_sites: out.captured_sites,
                };
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::ConsumeToken(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::GenerateSpan { req, cont } => {
                let reply = execute_worker_generate_span(worker, req, &cont.ledger.config.capture)?;
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::GenerateSpan(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::ReplayFromSnapshot { req, cont } => {
                let out = worker.replay_from_snapshot_with_sha(
                    req.snapshot_id,
                    req.prefix_unchanged_tokens,
                    req.expected_prefix_sha256,
                    req.suffix_spans,
                    req.save_post_replay_snapshot,
                )?;
                let reply = ReplayFromSnapshotReply {
                    snapshot_id: out.snapshot_id,
                    prefix_unchanged_tokens: out.prefix_unchanged_tokens,
                    replayed_suffix_tokens: out.replayed_suffix_tokens,
                    seq_len_after: out.seq_len_after,
                };
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::ReplayFromSnapshot(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::SpliceKvSlot { req, cont } => {
                let out = worker.splice_kv_slot(
                    req.splice,
                    req.replacement_spans,
                    req.save_post_splice_snapshot,
                )?;
                let reply = SpliceKvSlotReply {
                    receipt: out.receipt,
                    seq_len_after: out.seq_len_after,
                };
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::SpliceKvSlot(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::ExecAction {
                req,
                env_state,
                cont,
            } => {
                let (next_env, observation) = exec_fn(env_state, &req)?;
                let reply = ExecActionReply {
                    env_state: next_env,
                    observation,
                };
                if let Some(t) = tape.as_deref_mut() {
                    t.record_exec_action(
                        req.ui_turn_index,
                        &req.completed_turn,
                        req.interrupt_reply.as_ref(),
                        reply.clone(),
                    )?;
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::SuspendedAsk {
                widget,
                ask_payload,
                cont,
            } => {
                let reply = ask_handler(&widget, &ask_payload)?;
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::SuspendedAsk {
                        ui_turn_index: cont.ui_turn_index,
                        widget,
                        prompt: ask_payload,
                        reply: reply.clone(),
                    });
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::Complete {
                env_state,
                receipt,
                spans,
            } => {
                return Ok((env_state, *receipt, spans));
            }
        }
    }
}

/// Drive a pure [`EpisodeStep`] coalgebra asynchronously (`tokio` / container sandbox callers),
/// optionally recording every effect reply into `tape` (`ADR-05`, `ADR-11`).
pub async fn drive_episode_async<P, Obs, EnvState, W, ExecFut, AskFut>(
    initial: EpisodeStep<P, Obs, EnvState>,
    worker: &mut W,
    mut exec_fn: impl FnMut(EnvState, &ExecActionDemand<P>) -> ExecFut,
    mut ask_fn: impl FnMut(AskWidgetKind, String) -> AskFut,
    mut tape: Option<&mut EpisodeReplayTape<Obs, EnvState>>,
) -> std::result::Result<(EnvState, SessionSummaryReceipt, Vec<EpisodeWireSpan>), RuntimeError>
where
    P: WireProtocol,
    Obs: EpisodeObservation<P>,
    EnvState: EpisodeEnvCoalgebra<P, Observation = Obs> + Clone,
    W: WorkerTransport + Send + ?Sized,
    ExecFut: Future<Output = std::result::Result<(EnvState, Obs), RuntimeError>>,
    AskFut: Future<Output = std::result::Result<SessionInterruptReply, RuntimeError>>,
{
    let mut cur = initial;
    loop {
        match cur {
            EpisodeStep::Prefill { req, cont } => {
                let is_task_open = cont.turn_cont.is_none()
                    && cont.ledger.spans.is_empty()
                    && matches!(
                        cont.span_kind,
                        EpisodeSpanKind::EnvironmentSocket { .. }
                            | EpisodeSpanKind::UserPromptSegment { .. }
                    );
                let reply = execute_worker_prefill(
                    worker,
                    &req,
                    is_task_open,
                    cont.ledger.config.reset_policy,
                    &cont.ledger.config.capture,
                )?;
                if let Some(t) = tape.as_deref_mut() {
                    let effect = if cont.env_state.sql_session_socket().is_some() {
                        RecordedEffectReply::SqlPrefill {
                            demand: req.clone(),
                            reply: reply.clone(),
                        }
                    } else {
                        RecordedEffectReply::Prefill(reply.clone())
                    };
                    t.0.push(effect);
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::SampleToken { req, cont } => {
                let grammar_spec = match (&req.grammar_spec, req.requested_bank) {
                    (Some(GrammarCartridgeSpec::Unconstrained), CartridgeBank::ModePayload(m)) => {
                        Some(
                            worker
                                .manifest_mode_grammar(m)
                                .unwrap_or(GrammarCartridgeSpec::Unconstrained),
                        )
                    }
                    (other, _) => other.clone(),
                };
                let out = worker.sample_token(
                    req.resolved_bank,
                    req.pen,
                    req.phase,
                    req.allowed_token_ids,
                    grammar_spec,
                    cont.ledger.config.decode_policy.sampling(req.phase),
                )?;
                let reply = SampleTokenReply {
                    token_id: out.token_id,
                    token_piece: out.token_piece,
                    token_ids: out.token_ids,
                };
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::SampleToken(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::ConsumeToken { req, cont } => {
                let out = worker.consume_token(
                    req.resolved_bank,
                    req.pen,
                    req.token_id,
                    &cont.ledger.config.capture,
                )?;
                let reply = ConsumeTokenReply {
                    token_ids: out.token_ids,
                    captured_layers: out.captured_layers,
                    captured_sites: out.captured_sites,
                };
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::ConsumeToken(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::GenerateSpan { req, cont } => {
                let reply = execute_worker_generate_span(worker, req, &cont.ledger.config.capture)?;
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::GenerateSpan(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::ReplayFromSnapshot { req, cont } => {
                let out = worker.replay_from_snapshot_with_sha(
                    req.snapshot_id,
                    req.prefix_unchanged_tokens,
                    req.expected_prefix_sha256,
                    req.suffix_spans,
                    req.save_post_replay_snapshot,
                )?;
                let reply = ReplayFromSnapshotReply {
                    snapshot_id: out.snapshot_id,
                    prefix_unchanged_tokens: out.prefix_unchanged_tokens,
                    replayed_suffix_tokens: out.replayed_suffix_tokens,
                    seq_len_after: out.seq_len_after,
                };
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::ReplayFromSnapshot(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::SpliceKvSlot { req, cont } => {
                let out = worker.splice_kv_slot(
                    req.splice,
                    req.replacement_spans,
                    req.save_post_splice_snapshot,
                )?;
                let reply = SpliceKvSlotReply {
                    receipt: out.receipt,
                    seq_len_after: out.seq_len_after,
                };
                if let Some(t) = tape.as_deref_mut() {
                    t.0.push(RecordedEffectReply::SpliceKvSlot(reply.clone()));
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::ExecAction {
                req,
                env_state,
                cont,
            } => {
                let (next_env, observation) = exec_fn(env_state, &req).await?;
                let reply = ExecActionReply {
                    env_state: next_env,
                    observation,
                };
                if let Some(t) = tape.as_deref_mut() {
                    t.record_exec_action(
                        req.ui_turn_index,
                        &req.completed_turn,
                        req.interrupt_reply.as_ref(),
                        reply.clone(),
                    )?;
                }
                cur = cont.resume(reply)?;
            }
            EpisodeStep::SuspendedAsk {
                widget,
                ask_payload,
                cont,
            } => {
                let reply = if let Some(t) = tape.as_deref_mut() {
                    let reply = ask_fn(widget.clone(), ask_payload.clone()).await?;
                    t.0.push(RecordedEffectReply::SuspendedAsk {
                        ui_turn_index: cont.ui_turn_index,
                        widget,
                        prompt: ask_payload,
                        reply: reply.clone(),
                    });
                    reply
                } else {
                    ask_fn(widget, ask_payload).await?
                };
                cur = cont.resume(reply)?;
            }
            EpisodeStep::Complete {
                env_state,
                receipt,
                spans,
            } => {
                return Ok((env_state, *receipt, spans));
            }
        }
    }
}
