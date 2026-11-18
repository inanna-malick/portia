//! Live [`portia_runtime::EpisodeMachine`] Multi-Wave Simulated-User Episode Runner & Receipts.

use super::*;

/// Recorded `[MODE: ASK]` question-and-reply exchange between the under-test model and [`SynthUserEnv`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SynthUserAskExchange {
    pub turn_index: usize,
    pub ask_question: String,
    pub user_reply: String,
}

/// Complete trajectory & verification receipt emitted by [`run_synth_user_epistemic_episode`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SynthUserEpisodeReceipt {
    pub coordinate: ScenarioCoordinate,
    pub opening_prompt: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub followup_prompts: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub followup_event_start_indices: Vec<usize>,
    pub ask_exchanges: Vec<SynthUserAskExchange>,
    pub events: Vec<SessionEvent>,
    pub summary: SessionSummaryReceipt,
}

/// Drive a full multi-turn [`EpistemicDomainEnv`] episode (`LiveRustAstDailyDriver` or
/// `LiveSqlSessionDriver`) over OS pipes against [`StdioQwenWorkerClient`] using `synth_user`
/// (`Cofree EnvResponseF`) to generate the opening task and answer every interactive `[MODE: ASK]` turn.
pub fn run_synth_user_epistemic_episode<E, U>(
    env: &mut E,
    synth_user: &mut U,
    worker: &mut StdioQwenWorkerClient,
    coordinate: &ScenarioCoordinate,
    max_turns: usize,
    reset_model_session: bool,
) -> Result<SynthUserEpisodeReceipt>
where
    E: EpistemicDomainEnv<Observation = DriverObservation> + ?Sized,
    U: SynthUserEnv + ?Sized,
{
    run_synth_user_epistemic_episode_with_followups(
        env,
        synth_user,
        worker,
        coordinate,
        max_turns,
        reset_model_session,
        0,
    )
}

struct SynthWaveParams<'a> {
    coordinate: &'a ScenarioCoordinate,
    wave_prompt: &'a str,
    max_turns: usize,
    reset_model_session: bool,
}

fn drive_single_synth_wave<E, U>(
    env: &mut E,
    synth_user: &mut U,
    worker: &mut StdioQwenWorkerClient,
    params: SynthWaveParams<'_>,
    events: &mut Vec<SessionEvent>,
    ask_exchanges: &mut Vec<SynthUserAskExchange>,
) -> Result<()>
where
    E: EpistemicDomainEnv<Observation = DriverObservation> + ?Sized,
    U: SynthUserEnv + ?Sized,
{
    let config = EpisodeConfig {
        max_turns: params.max_turns,
        max_tokens_per_turn: portia_runtime::DEFAULT_MAX_TOKENS_PER_TURN,
        reset_policy: if params.reset_model_session {
            SessionResetPolicy::ResetModelAndEnvSession
        } else {
            SessionResetPolicy::PreserveWarmSessionKv
        },
        ask_chitchat_policy: AskChitchatPolicy::AlwaysSuspendAsk,
        capture: CaptureRequest::none(),
        base_ui_turn_index: events.len(),
    };
    let mut machine = EpisodeMachine::new(params.wave_prompt, config);

    let res = (|| -> Result<()> {
        loop {
            match machine.poll_step(env, worker)? {
                EpisodeYield::AwaitingAsk { widget, ask_payload, .. } => {
                    let ask_idx = ask_exchanges.len();
                    let ctx = SynthUserTurnContext {
                        coordinate: params.coordinate,
                        turn_index: ask_idx,
                        opening_prompt: params.wave_prompt,
                        ask_question: &ask_payload,
                    };
                    let reply = match synth_user.answer_ask(&ctx) {
                        Ok(r) => r,
                        Err(ask_err) => {
                            return Err(machine.abort_suspended_ask_with(env, ask_err, |_| {}));
                        }
                    };
                    ask_exchanges.push(SynthUserAskExchange {
                        turn_index: ask_idx,
                        ask_question: ask_payload,
                        user_reply: reply.clone(),
                    });
                    let decision = match widget {
                        portia_runtime::AskWidgetKind::WriteSqlConfirm { .. } => portia_core::WriteConfirmReply::parse(&reply)?.into(),
                        portia_runtime::AskWidgetKind::ConversationalClarify => portia_core::SessionInterruptReply::ClarifyAnswer(reply),
                    };
                    machine.resume_ask_reply(env, worker, &decision)?;
                }
                EpisodeYield::Finished { .. } => return Ok(()),
            }
        }
    })();

    events.extend_from_slice(machine.events());
    res
}

/// Drive a multi-turn [`EpistemicDomainEnv`] episode plus `followup_waves` stateful REPL follow-up
/// waves (`reset_model_session = false` on follow-ups so worker KV state persists across waves).
pub fn run_synth_user_epistemic_episode_with_followups<E, U>(
    env: &mut E,
    synth_user: &mut U,
    worker: &mut StdioQwenWorkerClient,
    coordinate: &ScenarioCoordinate,
    max_turns: usize,
    reset_model_session: bool,
    followup_waves: usize,
) -> Result<SynthUserEpisodeReceipt>
where
    E: EpistemicDomainEnv<Observation = DriverObservation> + ?Sized,
    U: SynthUserEnv + ?Sized,
{
    synth_user.reset_episode();
    let opening_prompt = synth_user.opening_prompt(coordinate)?;
    let state_version_before = env.state_version();

    let mut events = Vec::new();
    let mut ask_exchanges: Vec<SynthUserAskExchange> = Vec::new();
    let mut followup_prompts: Vec<String> = Vec::new();
    let mut followup_event_start_indices: Vec<usize> = Vec::new();
    let mut completion = RunCompletionState::Clean;
    let mut termination_error: Option<SessionRunError> = None;

    for wave_idx in 0..=followup_waves {
        let (wave_prompt, wave_reset_kv) = if wave_idx == 0 {
            (opening_prompt.clone(), reset_model_session)
        } else {
            let followup = synth_user.followup_prompt(coordinate, &events)?;
            followup_event_start_indices.push(events.len());
            followup_prompts.push(followup.clone());
            (followup, false)
        };

        let wave_event_start = events.len();
        let run_res = drive_single_synth_wave(
            env,
            synth_user,
            worker,
            SynthWaveParams {
                coordinate,
                wave_prompt: &wave_prompt,
                max_turns,
                reset_model_session: wave_reset_kv,
            },
            &mut events,
            &mut ask_exchanges,
        );

        match run_res {
            Ok(()) => {
                let wave_completed = events[wave_event_start..].last().is_some_and(|ev| {
                    ev.mode == Mode::Result || ev.observation.event_id.starts_with("chitchat-")
                });
                if !wave_completed {
                    break;
                }
            }
            Err(err) => {
                if let Some(run_err) = err.downcast_ref::<SessionRunError>() {
                    termination_error = Some(run_err.clone());
                }
                let is_core_protocol_failure = matches!(
                    err.downcast_ref::<portia_core::CoreProtocolError>(),
                    Some(
                        portia_core::CoreProtocolError::InvalidModeLabel(_)
                            | portia_core::CoreProtocolError::SinglePenViolation { .. }
                            | portia_core::CoreProtocolError::BoundaryViolation(_)
                            | portia_core::CoreProtocolError::IllegalModeForState { .. }
                    )
                );
                let is_sql_grammar_failure = matches!(
                    err.downcast_ref::<portia_sql::engine::EngineError>(),
                    Some(portia_sql::engine::EngineError::GrammarTrieValidationError { .. })
                );
                let is_domain_failure = termination_error.is_some()
                    || is_core_protocol_failure
                    || is_sql_grammar_failure
                    || (events.len() > wave_event_start
                        && events
                            .last()
                            .is_some_and(|ev| ev.mode == Mode::Result && !ev.observation.ok));
                if is_domain_failure {
                    completion = RunCompletionState::Errored;
                    break;
                }
                return Err(err);
            }
        }
    }

    let answered_event_indices: Vec<usize> = events
        .iter()
        .enumerate()
        .filter_map(|(idx, ev)| {
            (ev.mode == Mode::Ask && !ev.observation.event_id.starts_with("chitchat-"))
                .then_some(idx)
        })
        .collect();
    for (exchange, exact_idx) in ask_exchanges.iter_mut().zip(answered_event_indices) {
        exchange.turn_index = exact_idx;
    }

    let state_version_after = env.state_version();
    let mut summary = summarize_session_outcome(
        &events,
        completion,
        state_version_before,
        state_version_after,
    );
    summary.provenance = worker.provenance.clone();
    if summary.termination_reason.is_none() {
        summary.termination_reason = termination_error;
    }

    Ok(SynthUserEpisodeReceipt {
        coordinate: *coordinate,
        opening_prompt,
        followup_prompts,
        followup_event_start_indices,
        ask_exchanges,
        events,
        summary,
    })
}
