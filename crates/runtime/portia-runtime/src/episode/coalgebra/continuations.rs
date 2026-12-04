use super::*;

impl<
        P: WireProtocol,
        Obs: EpisodeObservation<P>,
        EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>,
    > IndexedContinuation<PrefillReply> for EpisodePrefillCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(self, reply: PrefillReply) -> Result<Self::Step, Self::Error> {
        self.resume_with_turn_records(reply, |_| {})
    }
}

impl<P, Obs, EnvState> EpisodePrefillCont<P, Obs, EnvState>
where
    P: WireProtocol,
    Obs: EpisodeObservation<P>,
    EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>,
{
    /// Expose the verified turn's records to the live interpreter before the
    /// next episode step consumes it (including terminal conversational asks).
    pub(in crate::episode) fn resume_with_turn_records(
        mut self,
        reply: PrefillReply,
        completed: impl FnOnce(&CompletedRelayTurn<P>),
    ) -> Result<EpisodeStep<P, Obs, EnvState>, RuntimeError> {
        if reply.model_family.is_some() || reply.qwen_thinking_tokens.is_some() {
            if self.turn_cont.is_some() || !self.ledger.spans.is_empty() {
                return Err(RuntimeError::invalid_transition("checkpoint identity outside first task prefill"));
            }
            self.ledger.qwen_thinking_tokens = reply.qwen_thinking_tokens;
        }
        if let Some(family) = &reply.model_family {
            if let Some(expected) = &self.ledger.config.model_family {
                if expected != family {
                    return Err(RuntimeError::invalid_transition(format!(
                        "task prefill checkpoint {family} differs from configured {expected}"
                    )));
                }
            }
            self.ledger.config.model_family = Some(family.clone());
        }
        match self.turn_cont {
            Some(turn_cont) => {
                let phase = P::current_phase(&turn_cont.state);
                let inferred_mode = P::current_qwen_inferred_mode(&turn_cont.state, phase);
                let text = self.pending_req.chunk.as_str().to_string();
                let token_ids = reply.token_ids.clone();
                let captured_layers = reply.captured_layers.clone();
                let captured_sites = reply.captured_sites.clone();
                let next_turn_step = turn_cont.resume(reply)?;
                self.ledger.spans.push(EpisodeWireSpan {
                    thinking_budget_forced: false,
                    kind: self.span_kind,
                    pen: self.pending_req.pen,
                    requested_bank: self.pending_req.requested_bank,
                    resolved_bank: self.pending_req.resolved_bank,
                    producer_bank: None,
                    inferred_mode,
                    text,
                    token_ids,
                    captured_layers,
                    captured_sites,
                });
                if let TurnCoalgebraStep::Complete(turn) = &next_turn_step {
                    completed(turn);
                }
                lift_turn_step(self.env_state, self.ledger, next_turn_step)
            }
            None => {
                if self.pending_req.kv_disposition == KvPrefillDisposition::ResetSessionKv {
                    self.ledger.kv_has_tool_obs = false;
                }
                self.ledger.kv_has_tool_obs |= matches!(self.span_kind, EpisodeSpanKind::ToolObservation { .. });
                let inferred_mode = match &self.span_kind {
                    EpisodeSpanKind::ToolObservation { .. } => self
                        .ledger
                        .events
                        .last()
                        .and_then(|ev| P::mode_as_qwen_mode(ev.observation.mode())),
                    EpisodeSpanKind::EnvironmentSocket { .. }
                    | EpisodeSpanKind::UserPromptSegment { .. }
                    | EpisodeSpanKind::AssistantRelaySpan { .. }
                    | EpisodeSpanKind::AssistantCollapsedSpan { .. } => None,
                };
                self.ledger.spans.push(EpisodeWireSpan {
                    thinking_budget_forced: false,
                    kind: self.span_kind,
                    pen: self.pending_req.pen,
                    requested_bank: self.pending_req.requested_bank,
                    resolved_bank: self.pending_req.resolved_bank,
                    producer_bank: None,
                    inferred_mode,
                    text: self.pending_req.chunk.as_str().to_string(),
                    token_ids: reply.token_ids,
                    captured_layers: reply.captured_layers,
                    captured_sites: reply.captured_sites,
                });
                if let Some((req, kind)) = self.pending_task_segments.pop_front() {
                    self.pending_req = req.clone();
                    self.span_kind = kind;
                    return Ok(EpisodeStep::Prefill { req, cont: self });
                }
                open_next_turn_or_complete(self.env_state, self.ledger)
            }
        }
    }
}

impl<
        P: WireProtocol,
        Obs: EpisodeObservation<P>,
        EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>,
    > IndexedContinuation<SampleTokenReply> for EpisodeSampleCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(self, reply: SampleTokenReply) -> Result<Self::Step, Self::Error> {
        let next_turn_step = self.turn_cont.resume(reply)?;
        lift_turn_step(self.env_state, self.ledger, next_turn_step)
    }
}

impl<
        P: WireProtocol,
        Obs: EpisodeObservation<P>,
        EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>,
    > IndexedContinuation<ConsumeTokenReply> for EpisodeConsumeCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(mut self, reply: ConsumeTokenReply) -> Result<Self::Step, Self::Error> {
        let ui_turn_idx = self.ledger.ui_turn_index()?;
        if let Some(span) = P::last_recorded_span(&self.turn_cont.state).cloned() {
            if reply.token_ids != span.token_ids {
                return Err(RuntimeError::invalid_transition("worker acknowledged different token IDs for the planned consume"));
            }
            let requested_bank =
                P::last_requested_consume_bank(&self.turn_cont.state).unwrap_or(span.consumer_bank);
            let inferred_mode = P::current_qwen_inferred_mode(&self.turn_cont.state, span.phase);
            self.ledger.spans.push(EpisodeWireSpan {
                thinking_budget_forced: span.thinking_budget_forced,
                kind: EpisodeSpanKind::AssistantRelaySpan {
                    turn_index: ui_turn_idx,
                    span_index: span.step_index,
                    phase: span.phase,
                },
                pen: span.pen,
                requested_bank,
                resolved_bank: span.consumer_bank,
                producer_bank: span.producer_bank,
                inferred_mode,
                text: span.text,
                token_ids: span.token_ids,
                captured_layers: reply.captured_layers.clone(),
                captured_sites: reply.captured_sites.clone(),
            });
        }
        let next_turn_step = self.turn_cont.resume(reply)?;
        lift_turn_step(self.env_state, self.ledger, next_turn_step)
    }
}

impl<
        P: WireProtocol,
        Obs: EpisodeObservation<P>,
        EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>,
    > IndexedContinuation<GenerateSpanReply> for EpisodeSpanCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(mut self, reply: GenerateSpanReply) -> Result<Self::Step, Self::Error> {
        for span in reply.spans.iter().filter(|span| span.pen != PenOwner::HarnessPen) {
            let phase = span.phase;
            self.ledger.turn_tokens_generated.add(phase, span.token_ids.len());
            let generated = self.ledger.turn_tokens_generated.in_phase(phase);
            let limit = self.ledger.config.decode_policy.limit(phase);
            if generated > limit {
                return Err(SessionRunError::TokenBudgetExceeded {
                    tokens_generated: generated,
                    token_budget: limit,
                    phase_at_exhaustion: format!("GenerateSpan/{phase:?}"),
                    partial_text: reply.raw_payload.clone(),
                }
                .into());
            }
        }

        let ui_turn_idx = self.ledger.ui_turn_index()?;
        let selected_channel = reply.channel;
        let plan_channel = reply.pre_plan_channel.unwrap_or(selected_channel);
        let captured_sites = reply.captured_sites.clone();
        let exo_spec = (&self.turn_cont.spec as &dyn Any)
            .downcast_ref::<ExoIsaTurnRequestSpec>()
            .cloned();

        let next_turn_step = self.turn_cont.resume(reply)?;
        if let TurnCoalgebraStep::Complete(ref completed) = next_turn_step {
            let has_retained_thinking = completed.spans.iter().any(|s| {
                matches!(
                    s.phase,
                    RelayPhase::ThinkingBody
                        | RelayPhase::PostModePrefill
                        | RelayPhase::PlanBody
                        | RelayPhase::PostThinkingPrefill
                )
            });
            let last_mode_label_idx = completed
                .spans
                .iter()
                .rposition(|s| s.phase == RelayPhase::ModeLabel);
            let matched_branch = exo_spec
                .as_ref()
                .and_then(|s| s.branches.iter().find(|b| b.channel == selected_channel));
            let branch_plan_bank = exo_spec.as_ref()
                .and_then(|s| s.branches.iter().find(|b| b.channel == plan_channel))
                .and_then(|b| b.plan_gear_shift.as_ref().map(|g| g.plan_bank));
            let branch_payload_bank = matched_branch.map(|b| b.payload_bank);
            let orient_req = exo_spec
                .as_ref()
                .map_or(CartridgeBank::OrientTrunk, |s| s.orient_bank);
            let role_req = exo_spec.as_ref().map_or(orient_req, |s| s.role_stance_bank);

            for (idx, span) in completed.spans.iter().enumerate() {
                let requested_bank = match span.phase {
                    RelayPhase::TurnOpenPrefill => {
                        if has_retained_thinking {
                            role_req
                        } else {
                            orient_req
                        }
                    }
                    RelayPhase::ThinkingBody => {
                        if span.token_ids.last() == Some(&TOK_END_MESSAGE) {
                            span.consumer_bank
                        } else {
                            role_req
                        }
                    }
                    RelayPhase::PostModePrefill => branch_plan_bank.unwrap_or(span.consumer_bank),
                    RelayPhase::PlanBody => {
                        if span.token_ids.last() == Some(&TOK_END_MESSAGE) {
                            span.consumer_bank
                        } else {
                            branch_plan_bank.unwrap_or(span.consumer_bank)
                        }
                    }
                    RelayPhase::PostThinkingPrefill | RelayPhase::ModeLabel => orient_req,
                    RelayPhase::PostPlanPrefill => {
                        branch_payload_bank.unwrap_or(span.consumer_bank)
                    }
                    RelayPhase::PayloadBody => {
                        if span.consumer_bank == CartridgeBank::Base
                            && span.token_ids.last() == Some(&TOK_END_MESSAGE)
                        {
                            CartridgeBank::Base
                        } else {
                            branch_payload_bank.unwrap_or(span.consumer_bank)
                        }
                    }
                    RelayPhase::TurnComplete => CartridgeBank::Base,
                };
                let span_sites = if Some(idx) == last_mode_label_idx {
                    captured_sites.clone()
                } else {
                    SiteMap::new()
                };
                self.ledger.spans.push(EpisodeWireSpan {
                    thinking_budget_forced: span.thinking_budget_forced,
                    kind: EpisodeSpanKind::AssistantRelaySpan {
                        turn_index: ui_turn_idx,
                        span_index: idx,
                        phase: span.phase,
                    },
                    pen: span.pen,
                    requested_bank,
                    resolved_bank: span.consumer_bank,
                    producer_bank: span.producer_bank,
                    inferred_mode: None,
                    text: span.text.clone(),
                    token_ids: span.token_ids.clone(),
                    captured_layers: LayerMap::new(),
                    captured_sites: span_sites,
                });
            }
        }
        lift_turn_step(self.env_state, self.ledger, next_turn_step)
    }
}

impl<
        P: WireProtocol,
        Obs: EpisodeObservation<P>,
        EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>,
    > IndexedContinuation<ReplayFromSnapshotReply> for EpisodeReplayCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(self, _reply: ReplayFromSnapshotReply) -> Result<Self::Step, Self::Error> {
        open_next_turn_or_complete(self.env_state, self.ledger)
    }
}

impl<
        P: WireProtocol,
        Obs: EpisodeObservation<P>,
        EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>,
    > IndexedContinuation<SpliceKvSlotReply> for EpisodeSpliceCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(self, _reply: SpliceKvSlotReply) -> Result<Self::Step, Self::Error> {
        open_next_turn_or_complete(self.env_state, self.ledger)
    }
}

impl<
        P: WireProtocol,
        Obs: EpisodeObservation<P>,
        EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>,
    > IndexedContinuation<ExecActionReply<Obs, EnvState>> for EpisodeExecCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(self, reply: ExecActionReply<Obs, EnvState>) -> Result<Self::Step, Self::Error> {
        let ui_turn_idx = self.ledger.ui_turn_index()?;
        crate::episode::validate_action_observation(&self.completed_turn, &reply.observation, self.interrupt_reply.as_ref(), ui_turn_idx)?;
        let ExecActionReply {
            mut env_state,
            observation: obs,
        } = reply;
        let mut ledger = self.ledger;
        let completed = self.completed_turn;
        let turn_idx = ledger.turn_index;
        let qwen_mode = P::mode_as_qwen_mode(completed.mode);

        if self.ask_widget.is_some() && qwen_mode == Some(Mode::Ask) && !obs.is_ok() {
            return Err(RuntimeError::action_rejected(
                obs.error_message()
                    .unwrap_or("Interactive [MODE: Ask] reply rejected"),
            ));
        }

        if self.ask_widget.is_some() && qwen_mode == Some(Mode::Ask) {
            let expected = match self.yield_policy {
                PostExecYieldPolicy::ForceYield => Some(true),
                PostExecYieldPolicy::ForceContinue => Some(false),
                PostExecYieldPolicy::ClassifyFromEnv => None,
            };
            if let Some(expected) = expected {
                crate::episode::validate_ask_yield(obs.is_chat_continuation(), expected, ui_turn_idx)?;
            }
        }
        if qwen_mode == Some(Mode::Write) && obs.write_committed() {
            ledger.cycles.allow_post_write_verification_reads();
        }
        if obs.has_ask_reply() {
            ledger.cycles.new_input();
        }

        let yield_after_exec = match self.yield_policy {
            PostExecYieldPolicy::ClassifyFromEnv => matches!(
                env_state.classify_completed_turn(&completed, &ledger),
                TurnStepDisposition::YieldToPrompt
            ),
            PostExecYieldPolicy::ForceYield => true,
            PostExecYieldPolicy::ForceContinue => false,
        };
        let is_terminal = yield_after_exec || obs.is_chat_continuation();

        let mut resolved_action = completed.action;
        if let Some(resolved_payload) = obs.resolved_result_payload() {
            let action_any: &mut dyn std::any::Any = &mut resolved_action;
            if let Some(qwen_act) =
                action_any.downcast_mut::<portia_core::relay::TypedTurnAction>()
            {
                use portia_core::relay::TypedTurnAction;
                let preserved_source = match &*qwen_act {
                    TypedTurnAction::SubmitResult { row_source, .. } => *row_source,
                    TypedTurnAction::ProbeSchema { .. } | TypedTurnAction::ReadQuery { .. }
                    | TypedTurnAction::AskUser { .. } | TypedTurnAction::WriteMutation { .. }
                    | TypedTurnAction::AbstainTask { .. } => portia_core::ResultRowSource::ExplicitRows,
                };
                *qwen_act = portia_core::relay::TypedTurnAction::SubmitResult {
                    payload: resolved_payload,
                    row_source: preserved_source,
                };
            }
        }
        ledger.events.push(SessionEvent {
            mode: completed.mode,
            route: completed.route,
            thinking: completed.thinking,
            plan: completed.plan,
            payload: completed.payload,
            action: resolved_action,
            observation: obs.clone(),
            ask_widget: self.ask_widget,
        });

        if qwen_mode == Some(Mode::Result) && !obs.is_ok() {
            return Err(RuntimeError::action_rejected(
                obs.error_message()
                    .unwrap_or("[MODE: Result] verification failed"),
            ));
        }

        ledger.turn_index = turn_idx + 1;

        if is_terminal {
            let receipt = build_coalgebra_receipt(&ledger, &env_state, RunCompletionState::Clean);
            return Ok(EpisodeStep::Complete {
                env_state,
                receipt: Box::new(receipt),
                spans: ledger.spans,
            });
        }

        if let Some(splice_req) = env_state.pending_kv_splice(&obs) {
            return Ok(EpisodeStep::SpliceKvSlot {
                req: splice_req,
                cont: EpisodeSpliceCont { env_state, ledger },
            });
        }

        if let Some(replay_req) = env_state.pending_snapshot_replay(&obs) {
            return Ok(EpisodeStep::ReplayFromSnapshot {
                req: replay_req,
                cont: EpisodeReplayCont { env_state, ledger },
            });
        }

        let obs_chunk = obs.format_wire_chunk().map_err(RuntimeError::DomainEnv)?;
        let req_bank = CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs);
        let res_bank = ledger.bank_resolution.resolve(req_bank);
        let prefill_req = PrefillDemand {
            requested_bank: req_bank,
            resolved_bank: res_bank,
            pen: PenOwner::HarnessPen,
            chunk: obs_chunk.into_normalized(),
            token_batches: Vec::new(),
            kv_disposition: KvPrefillDisposition::AppendIntraTurnKv,
        };
        let span_kind = EpisodeSpanKind::ToolObservation {
            turn_index: ui_turn_idx,
            event_id: obs.event_id().to_string(),
            route: P::route_as_span_route(completed.route),
        };
        Ok(EpisodeStep::Prefill {
            req: prefill_req.clone(),
            cont: EpisodePrefillCont {
                env_state,
                ledger,
                pending_req: prefill_req,
                span_kind,
                pending_task_segments: Default::default(),
                turn_cont: None,
            },
        })
    }
}

impl<
        P: WireProtocol,
        Obs: EpisodeObservation<P>,
        EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>,
    > IndexedContinuation<SessionInterruptReply> for EpisodeSuspendedAskCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(self, reply: SessionInterruptReply) -> Result<Self::Step, Self::Error> {
        if let Some(qwen_mode) = P::mode_as_qwen_mode(self.completed_turn.mode) {
            match (qwen_mode, &reply) {
                (
                    Mode::Write,
                    SessionInterruptReply::ApproveWrite | SessionInterruptReply::VetoWrite,
                )
                | (Mode::Ask, SessionInterruptReply::YieldTerminalAsk) => {}
                (Mode::Write, SessionInterruptReply::ReviseWrite { operator_note })
                    if !operator_note.trim().is_empty() => {}
                (
                    Mode::Ask,
                    SessionInterruptReply::ClarifyAnswer(text) | SessionInterruptReply::PartialClarification(text)
                    | SessionInterruptReply::PrematureAskNudge(text),
                ) if !text.trim().is_empty() => {}
                (mode, _) => {
                    return Err(RuntimeError::invalid_transition(format!(
                        "Invalid or empty reply for {mode:?}"
                    )));
                }
            }
        } else {
            match &reply {
                SessionInterruptReply::ReviseWrite { operator_note }
                    if operator_note.trim().is_empty() =>
                {
                    return Err(RuntimeError::invalid_transition(
                        "ReviseWrite operator_note must not be empty",
                    ));
                }
                SessionInterruptReply::ClarifyAnswer(text) | SessionInterruptReply::PartialClarification(text)
                | SessionInterruptReply::PrematureAskNudge(text)
                    if text.trim().is_empty() =>
                {
                    return Err(RuntimeError::invalid_transition(
                        "ClarifyAnswer / PrematureAskNudge text must not be empty",
                    ));
                }
                SessionInterruptReply::ApproveWrite
                | SessionInterruptReply::VetoWrite
                | SessionInterruptReply::ReviseWrite { .. }
                | SessionInterruptReply::ClarifyAnswer(_) | SessionInterruptReply::PartialClarification(_)
                | SessionInterruptReply::PrematureAskNudge(_)
                | SessionInterruptReply::YieldTerminalAsk => {}
            }
        }

        let yield_policy = if matches!(reply, SessionInterruptReply::YieldTerminalAsk) {
            PostExecYieldPolicy::ForceYield
        } else {
            PostExecYieldPolicy::ForceContinue
        };
        let mut cont = EpisodeExecCont::with_yield_policy(
            self.ledger, self.completed_turn.clone(), Some(self.widget), yield_policy,
        );
        cont.interrupt_reply = Some(reply.clone());
        Ok(EpisodeStep::ExecAction {
            req: ExecActionDemand {
                turn_index: self.turn_index,
                ui_turn_index: self.ui_turn_index,
                completed_turn: self.completed_turn,
                interrupt_reply: Some(reply),
            },
            env_state: self.env_state,
            cont,
        })
    }
}
