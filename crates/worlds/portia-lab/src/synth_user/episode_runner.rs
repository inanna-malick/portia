//! Live [`portia_runtime::EpisodeMachine`] Multi-Wave Simulated-User Episode Runner & Receipts.

use super::*;

/// Recorded `[MODE: Ask]` question-and-reply exchange between the under-test model and [`SynthUserEnv`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SynthUserAskExchange {
    pub turn_index: usize,
    pub ask_question: String,
    pub user_reply: SessionInterruptReply,
}

/// Complete trajectory & verification receipt emitted by [`run_synth_user_epistemic_episode`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SynthUserEpisodeReceipt<
    O = portia_worlds_extra::rust_ast::rust_driver::RustAstObservation,
    C = RustFixture,
> {
    pub coordinate: C,
    pub opening_prompt: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub followup_prompts: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub followup_event_start_indices: Vec<usize>,
    pub ask_exchanges: Vec<SynthUserAskExchange>,
    pub events: Vec<portia_runtime::SessionEvent<O>>,
    pub summary: SessionSummaryReceipt,
}

/// Drive a full multi-turn [`EpistemicDomainEnv`] episode (`LiveRustAstDailyDriver` or
/// `LiveSqlSessionDriver`) against any [`WorkerTransport`] (`StdioQwenWorkerClient`,
/// `SharedStdioWorkerHandle`, or `HttpInklingWorkerClient`) using `synth_user`
/// (`Cofree EnvResponseF`) to generate the opening task and answer every interactive `[MODE: Ask]` turn.
pub fn run_synth_user_epistemic_episode<E, U, W, C: Clone>(
    env: &mut E,
    synth_user: &mut U,
    worker: &mut W,
    coordinate: &C,
    max_turns: usize,
    reset_model_session: bool,
    kv_has_tool_obs: &mut bool,
) -> Result<SynthUserEpisodeReceipt<E::Observation, C>>
where
    E: EpistemicDomainEnv + ?Sized,
    U: SynthUserEnv<C> + ?Sized,
    W: portia_runtime::WorkerTransport + ?Sized,
{
    run_synth_user_epistemic_episode_with_followups(
        env,
        synth_user,
        worker,
        coordinate,
        max_turns,
        reset_model_session,
        kv_has_tool_obs,
        0,
    )
}

struct SynthWaveParams<'a, C> {
    coordinate: &'a C,
    wave_prompt: &'a str,
    max_turns: usize,
    decode_policy: portia_runtime::TurnDecodePolicy,
    reset_model_session: bool,
    kv_has_tool_obs: &'a mut bool,
}

fn drive_single_synth_wave<E, U, W, C: Clone>(
    env: &mut E,
    synth_user: &mut U,
    worker: &mut W,
    params: SynthWaveParams<'_, C>,
    events: &mut Vec<portia_runtime::SessionEvent<E::Observation>>,
    ask_exchanges: &mut Vec<SynthUserAskExchange>,
) -> Result<()>
where
    E: EpistemicDomainEnv + ?Sized,
    U: SynthUserEnv<C> + ?Sized,
    W: portia_runtime::WorkerTransport + ?Sized,
{
    let config = EpisodeConfig {
        model_family: worker.provenance().protocol_family(),
        prior_kv_has_tool_obs: *params.kv_has_tool_obs,
        max_turns: params.max_turns,
        decode_policy: params.decode_policy,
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
                EpisodeYield::AwaitingAsk {
                    widget,
                    ask_payload,
                    ui_turn_index,
                    ..
                } => {
                    let ctx = SynthUserTurnContext {
                        coordinate: params.coordinate,
                        turn_index: ui_turn_index,
                        opening_prompt: params.wave_prompt,
                        ask_question: &ask_payload,
                        widget: &widget,
                    };
                    let reply = match synth_user.answer_ask(&ctx) {
                        Ok(r) => r,
                        Err(ask_err) => {
                            return Err(machine.abort_suspended_ask_with(env, ask_err, |_| {}).into());
                        }
                    };
                    ask_exchanges.push(SynthUserAskExchange {
                        turn_index: ui_turn_index,
                        ask_question: ask_payload,
                        user_reply: reply.clone(),
                    });
                    machine.resume_ask_reply(env, worker, &reply)?;
                }
                EpisodeYield::Finished { .. } => return Ok(()),
            }
        }
    })();

    events.extend_from_slice(machine.events());
    *params.kv_has_tool_obs = machine.kv_has_tool_obs();
    res
}

/// Drive a multi-turn [`EpistemicDomainEnv`] episode plus `followup_waves` stateful REPL follow-up
/// waves (`reset_model_session = false` on follow-ups so worker KV state persists across waves).
#[allow(clippy::too_many_arguments)]
pub fn run_synth_user_epistemic_episode_with_followups<E, U, W, C: Clone>(
    env: &mut E,
    synth_user: &mut U,
    worker: &mut W,
    coordinate: &C,
    max_turns: usize,
    reset_model_session: bool,
    kv_has_tool_obs: &mut bool,
    followup_waves: usize,
) -> Result<SynthUserEpisodeReceipt<E::Observation, C>>
where
    E: EpistemicDomainEnv + ?Sized,
    U: SynthUserEnv<C> + ?Sized,
    W: portia_runtime::WorkerTransport + ?Sized,
{
    run_synth_user_epistemic_episode_with_decode_policy(
        env,
        synth_user,
        worker,
        coordinate,
        max_turns,
        portia_runtime::TurnDecodePolicy::default(),
        reset_model_session,
        kv_has_tool_obs,
        followup_waves,
    )
}

/// Drive a multi-turn [`EpistemicDomainEnv`] episode under an explicit [`portia_runtime::TurnDecodePolicy`].
#[allow(clippy::too_many_arguments)]
pub fn run_synth_user_epistemic_episode_with_decode_policy<E, U, W, C: Clone>(
    env: &mut E,
    synth_user: &mut U,
    worker: &mut W,
    coordinate: &C,
    max_turns: usize,
    decode_policy: portia_runtime::TurnDecodePolicy,
    reset_model_session: bool,
    kv_has_tool_obs: &mut bool,
    followup_waves: usize,
) -> Result<SynthUserEpisodeReceipt<E::Observation, C>>
where
    E: EpistemicDomainEnv + ?Sized,
    U: SynthUserEnv<C> + ?Sized,
    W: portia_runtime::WorkerTransport + ?Sized,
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
                decode_policy,
                reset_model_session: wave_reset_kv,
                kv_has_tool_obs,
            },
            &mut events,
            &mut ask_exchanges,
        );

        match run_res {
            Ok(()) => {
                let wave_completed = events[wave_event_start..].last().is_some_and(|ev| {
                    ev.mode == Mode::Result || ev.observation.is_chat_continuation()
                });
                if !wave_completed {
                    break;
                }
            }
            Err(err) => {
                if let Some(run_err) = err.chain().find_map(|c| c.downcast_ref::<SessionRunError>())
                {
                    termination_error = Some(run_err.clone());
                }
                let is_core_protocol_failure = matches!(
                    err.chain()
                        .find_map(|c| c.downcast_ref::<portia_core::CoreProtocolError>()),
                    Some(
                        portia_core::CoreProtocolError::InvalidModeLabel(_)
                            | portia_core::CoreProtocolError::SinglePenViolation { .. }
                            | portia_core::CoreProtocolError::BoundaryViolation(_)
                            | portia_core::CoreProtocolError::IllegalModeForState { .. }
                    )
                );
                let is_sql_grammar_failure = matches!(
                    err.chain()
                        .find_map(|c| c.downcast_ref::<portia_sql::engine::EngineError>()),
                    Some(portia_sql::engine::EngineError::GrammarTrieValidationError { .. })
                );
                let is_domain_failure = termination_error.is_some()
                    || is_core_protocol_failure
                    || is_sql_grammar_failure
                    || (events.len() > wave_event_start
                        && events
                            .last()
                            .is_some_and(|ev| ev.mode == Mode::Result && !ev.observation.is_ok()));
                if is_domain_failure {
                    completion = RunCompletionState::Errored;
                    break;
                }
                return Err(err);
            }
        }
    }

    let state_version_after = env.state_version();
    let mut summary = summarize_session_outcome(
        &events,
        completion,
        state_version_before,
        state_version_after,
    );
    summary.provenance = worker.provenance();
    if summary.termination_reason.is_none() {
        summary.termination_reason = termination_error;
    }

    Ok(SynthUserEpisodeReceipt {
        coordinate: coordinate.clone(),
        opening_prompt,
        followup_prompts,
        followup_event_start_indices,
        ask_exchanges,
        events,
        summary,
    })
}
