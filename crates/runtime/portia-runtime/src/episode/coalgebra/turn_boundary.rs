use super::*;

pub(super) fn build_coalgebra_receipt<
    P: WireProtocol,
    Obs: EpisodeObservation<P>,
    EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>,
>(
    ledger: &EpisodeLedger<P, Obs>,
    env_state: &EnvState,
    completion: RunCompletionState,
) -> SessionSummaryReceipt {
    let before = ledger
        .state_version_before
        .unwrap_or_else(|| env_state.state_version());
    summarize_protocol_session_outcome(
        &ledger.events,
        completion,
        before,
        env_state.state_version(),
    )
}

fn finish_completed_turn<
    P: WireProtocol,
    Obs: EpisodeObservation<P>,
    EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>,
>(
    env_state: EnvState,
    mut ledger: EpisodeLedger<P, Obs>,
    completed: CompletedRelayTurn<P>,
) -> Result<EpisodeStep<P, Obs, EnvState>, RuntimeError> {
    let qwen_mode = P::mode_as_qwen_mode(completed.mode);
    if let Some(mode) = qwen_mode {
        ledger.cycles.observe(
            mode,
            &completed.payload,
            env_state.state_version(),
            env_state.write_confirm_state(),
            ledger.turn_index,
        )?;
    }

    let ui_turn_idx = ledger.ui_turn_index()?;
    let disp = env_state.classify_completed_turn(&completed, &ledger);
    let is_qwen_ask = qwen_mode == Some(Mode::Ask);

    let suspend_widget = match (&disp, ledger.config.ask_chitchat_policy) {
        (TurnStepDisposition::SuspendForAsk { widget, .. }, _) => Some(widget.clone()),
        (TurnStepDisposition::YieldToPrompt, AskChitchatPolicy::AlwaysSuspendAsk)
            if is_qwen_ask =>
        {
            Some(AskWidgetKind::ConversationalClarify)
        }
        (TurnStepDisposition::AutoContinueDb, _)
        | (TurnStepDisposition::YieldToPrompt, AskChitchatPolicy::YieldChitchatToPrompt)
        | (TurnStepDisposition::YieldToPrompt, AskChitchatPolicy::AlwaysSuspendAsk) => None,
    };

    if let Some(widget) = suspend_widget {
        let ask_payload = completed.payload.clone();
        return Ok(EpisodeStep::SuspendedAsk {
            widget: widget.clone(),
            ask_payload,
            cont: EpisodeSuspendedAskCont {
                turn_index: ledger.turn_index,
                ui_turn_index: ui_turn_idx,
                widget,
                env_state,
                ledger,
                completed_turn: completed,
            },
        });
    }

    if matches!(disp, TurnStepDisposition::YieldToPrompt) && is_qwen_ask {
        if let Some(obs) = env_state.chitchat_observation(ui_turn_idx) {
            crate::episode::validate_action_observation(&completed, &obs, None, ui_turn_idx)?;
            ledger.events.push(SessionEvent {
                mode: completed.mode,
                route: completed.route,
                thinking: completed.thinking,
                plan: completed.plan,
                payload: completed.payload,
                action: completed.action,
                observation: obs,
                ask_widget: Some(AskWidgetKind::ConversationalClarify),
            });
            ledger.turn_index += 1;
            let receipt = build_coalgebra_receipt(&ledger, &env_state, RunCompletionState::Clean);
            return Ok(EpisodeStep::Complete {
                env_state,
                receipt: Box::new(receipt),
                spans: ledger.spans,
            });
        }
    }

    let yield_policy = if matches!(disp, TurnStepDisposition::YieldToPrompt) {
        PostExecYieldPolicy::ForceYield
    } else if qwen_mode.is_none() {
        PostExecYieldPolicy::ClassifyFromEnv
    } else {
        PostExecYieldPolicy::ForceContinue
    };
    Ok(EpisodeStep::ExecAction {
        req: ExecActionDemand {
            turn_index: ledger.turn_index,
            ui_turn_index: ui_turn_idx,
            completed_turn: completed.clone(),
            interrupt_reply: None,
        },
        env_state,
        cont: EpisodeExecCont::with_yield_policy(ledger, completed, None, yield_policy),
    })
}

pub(super) fn lift_turn_step<
    P: WireProtocol,
    Obs: EpisodeObservation<P>,
    EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>,
>(
    env_state: EnvState,
    mut ledger: EpisodeLedger<P, Obs>,
    turn_step: TurnCoalgebraStep<P>,
) -> Result<EpisodeStep<P, Obs, EnvState>, RuntimeError> {
    let ui_turn_idx = ledger.ui_turn_index()?;
    match turn_step {
        TurnCoalgebraStep::Prefill {
            req,
            cont: turn_cont,
        } => {
            let phase = P::current_phase(&turn_cont.state);
            let span_index = P::current_span_count(&turn_cont.state);
            let span_kind = EpisodeSpanKind::AssistantRelaySpan {
                turn_index: ui_turn_idx,
                span_index,
                phase,
            };
            Ok(EpisodeStep::Prefill {
                req: req.clone(),
                cont: EpisodePrefillCont {
                    env_state,
                    ledger,
                    pending_req: req,
                    span_kind,
                    pending_task_segments: Default::default(),
                    turn_cont: Some(turn_cont),
                },
            })
        }
        TurnCoalgebraStep::SampleToken {
            req,
            cont: turn_cont,
        } => {
            let limit = ledger.config.decode_policy.limit(req.phase);
            let generated = ledger.turn_tokens_generated.in_phase(req.phase);
            if generated >= limit {
                if generated == limit && ledger.config.decode_policy.force_thinking_close(req.phase) {
                    let close = P::force_thinking_close(turn_cont.state, turn_cont.spec)?;
                    return lift_turn_step(env_state, ledger, close);
                }
                return Err(SessionRunError::TokenBudgetExceeded {
                    tokens_generated: generated,
                    token_budget: limit,
                    phase_at_exhaustion: format!("{:?}", req.phase),
                    partial_text: P::partial_wire_text(&turn_cont.state),
                }
                .into());
            }
            ledger.turn_tokens_generated.add(req.phase, 1);
            Ok(EpisodeStep::SampleToken {
                req,
                cont: EpisodeSampleCont {
                    env_state,
                    ledger,
                    turn_cont,
                },
            })
        }
        TurnCoalgebraStep::ConsumeToken {
            req,
            cont: turn_cont,
        } => Ok(EpisodeStep::ConsumeToken {
            req,
            cont: EpisodeConsumeCont {
                env_state,
                ledger,
                turn_cont,
            },
        }),
        TurnCoalgebraStep::GenerateSpan {
            req,
            cont: turn_cont,
        } => {
            if ledger.config.decode_policy.max_payload_tokens == 0 && ledger.config.decode_policy.max_thinking_tokens == 0 {
                return Err(SessionRunError::TokenBudgetExceeded {
                    tokens_generated: 0,
                    token_budget: 0,
                    phase_at_exhaustion: "GenerateSpan".to_string(),
                    partial_text: String::new(),
                }
                .into());
            }
            Ok(EpisodeStep::GenerateSpan {
                req,
                cont: EpisodeSpanCont {
                    env_state,
                    ledger,
                    turn_cont,
                },
            })
        }
        TurnCoalgebraStep::Complete(completed) => {
            finish_completed_turn(env_state, ledger, completed)
        }
    }
}

pub(super) fn open_next_turn_or_complete<
    P: WireProtocol,
    Obs: EpisodeObservation<P>,
    EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>,
>(
    env_state: EnvState,
    mut ledger: EpisodeLedger<P, Obs>,
) -> Result<EpisodeStep<P, Obs, EnvState>, RuntimeError> {
    if ledger.turn_index >= ledger.config.max_turns {
        let receipt = build_coalgebra_receipt(&ledger, &env_state, RunCompletionState::Clean);
        return Ok(EpisodeStep::Complete {
            env_state,
            receipt: Box::new(receipt),
            spans: ledger.spans,
        });
    }
    ledger.turn_tokens_generated = Default::default();
    let spec = env_state.next_turn_spec(&ledger)?;
    let thinking_tokens = ledger.qwen_thinking_tokens.unwrap_or_else(|| {
        portia_core::bpe::QwenThinkingTokens::for_family(ledger.config.model_family.as_ref())
    });
    let turn_step = P::begin_turn_coalgebra(
        ledger.bank_resolution.clone(),
        &spec,
        Some(thinking_tokens),
        P::bind_data_syntax(portia_sql_types::lexer::sql_has_unclosed_quote),
    );
    lift_turn_step(env_state, ledger, turn_step)
}
