//! Headless [`portia_runtime::EpisodeMachine`] runner (`0` TUI dependencies) shared across
//! `portia-cli batch`, headless `run`, and `--no-default-features` builds.

use crate::driver::{DriverObservation, EpistemicDomainEnv, LiveSqlSessionDriver};
use anyhow::Result;
use portia_core::relay::{CompletedRelayTurn, RelayStreamEvent};
use portia_runtime::{
    attach_session_error, emit_session_outcome_stderr, summarize_session_outcome,
    AskChitchatPolicy, AskWidgetKind, CaptureRequest, EpisodeConfig, EpisodeMachine,
    EpisodeStreamEvent, EpisodeYield, RunCompletionState, SessionOutcomeStatus,
    SessionResetPolicy, SessionRunError, SessionSummaryReceipt, StdioQwenWorkerClient,
};

/// Concrete `SessionEvent` alias over [`DriverObservation`].
pub type SessionEvent = portia_runtime::SessionEvent<DriverObservation>;

/// Summarize a completed or errored turn sequence into a [`SessionSummaryReceipt`].
#[must_use]
pub fn summarize_cli_session_outcome(
    events: &[SessionEvent],
    had_error: bool,
    db_version_before: u64,
    db_version_after: u64,
) -> SessionSummaryReceipt {
    let completion = if had_error { RunCompletionState::Errored } else { RunCompletionState::Clean };
    summarize_session_outcome(events, completion, db_version_before, db_version_after)
}

fn make_turn_trace_json(
    turn_index: usize,
    state_before: u64,
    event: &SessionEvent,
    gen_turn: CompletedRelayTurn,
    requested_banks: &[portia_core::CartridgeBank],
    observation_span: Option<&portia_runtime::EpisodeWireSpan>,
) -> serde_json::Value {
    let spans: Vec<_> = gen_turn.spans.iter().zip(requested_banks)
        .map(|(span, requested)| {
            let mut record = serde_json::json!(span);
            record["requested_bank"] = serde_json::json!(requested);
            record
        })
        .collect();
    serde_json::json!({
        "event": "turn",
        "turn_index": turn_index,
        "state_version_before": state_before,
        "session_event": event,
        "full_wire_text": gen_turn.full_wire_text,
        "spans": spans,
        "observation_wire": observation_span.map(|s| &s.text),
        "observation_span": observation_span,
    })
}

fn format_diagnostic_trace<E: EpistemicDomainEnv<Observation = DriverObservation> + ?Sized>(
    env: &E,
    active_turn_idx: usize,
    err: &anyhow::Error,
    pending_generated: Option<CompletedRelayTurn>,
    partial_turn: &[RelayStreamEvent],
) -> serde_json::Value {
    let legal_modes = env.legal_modes().ok();
    let run_err = err.chain().find_map(|c| c.downcast_ref::<SessionRunError>());
    if let Some(gen_turn) = pending_generated {
        serde_json::json!({
            "event": "diagnostic",
            "turn_index": active_turn_idx,
            "error": run_err.map_or_else(
                || serde_json::Value::String(format!("{err:#}")),
                |e| serde_json::to_value(e).unwrap_or_default(),
            ),
            "legal_modes": legal_modes,
            "generated_turn": {
                "mode": gen_turn.mode,
                "plan": gen_turn.plan,
                "payload": gen_turn.payload,
                "action": gen_turn.action,
                "full_wire_text": gen_turn.full_wire_text,
                "spans": gen_turn.spans,
            },
        })
    } else {
        serde_json::json!({
            "event": "diagnostic",
            "turn_index": active_turn_idx,
            "error": format!("{err:#}"),
            "partial_turn": partial_turn,
            "termination_reason": run_err,
            "legal_modes": legal_modes,
            "state_version": env.state_version(),
        })
    }
}

/// Drive a prompt-blind (`∀prompt`) OODA turn sequence without allocating any TUI state.
pub fn run_headless_epistemic_turn_sequence_into<E>(
    env: &mut E,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    reset_model_session: bool,
    transcript_events: &mut Vec<SessionEvent>,
    mut ask_callback: impl FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
) -> Result<()>
where
    E: EpistemicDomainEnv<Observation = DriverObservation> + ?Sized,
{
    run_headless_epistemic_turn_sequence_with_widget_into(
        env,
        worker,
        user_prompt,
        max_turns,
        reset_model_session,
        transcript_events,
        |_widget, q| ask_callback(q),
    )
}

/// Drive a headless turn sequence. An explicit reset starts a fresh model and domain session.
pub fn run_headless_epistemic_turn_sequence_with_widget_into<E>(
    env: &mut E,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    reset_model_session: bool,
    transcript_events: &mut Vec<SessionEvent>,
    ask_callback: impl FnMut(AskWidgetKind, &str) -> Result<portia_core::SessionInterruptReply>,
) -> Result<()>
where
    E: EpistemicDomainEnv<Observation = DriverObservation> + ?Sized,
{
    let reset_policy = if reset_model_session {
        SessionResetPolicy::ResetModelAndEnvSession
    } else {
        SessionResetPolicy::PreserveWarmSessionKv
    };
    run_headless_turn_sequence_with_policy_into(
        env, worker, user_prompt, max_turns, reset_policy, transcript_events, ask_callback,
    )
}

pub(crate) fn run_headless_turn_sequence_with_policy_into<E>(
    env: &mut E,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    reset_policy: SessionResetPolicy,
    transcript_events: &mut Vec<SessionEvent>,
    mut ask_callback: impl FnMut(AskWidgetKind, &str) -> Result<portia_core::SessionInterruptReply>,
) -> Result<()>
where
    E: EpistemicDomainEnv<Observation = DriverObservation> + ?Sized,
{
    let state_version_before = env.state_version();
    let start_event_idx = transcript_events.len();
    worker.advance_trace_task_id();
    worker.trace_record(serde_json::json!({
        "event": "task_start",
        "prompt": user_prompt,
        "state_version": state_version_before,
        "max_turns": max_turns,
        "reset_model_session": reset_policy.resets_kv(),
    }))?;

    let config = EpisodeConfig {
        max_turns,
        max_tokens_per_turn: portia_runtime::DEFAULT_MAX_TOKENS_PER_TURN,
        reset_policy,
        ask_chitchat_policy: AskChitchatPolicy::YieldChitchatToPrompt,
        capture: CaptureRequest::none(),
        base_ui_turn_index: 0,
    };
    let mut machine = EpisodeMachine::new(user_prompt, config);
    let mut active_turn_idx = 0usize;
    let mut last_state_version = state_version_before;
    let mut partial_turn: Vec<RelayStreamEvent> = Vec::new();
    let mut pending_generated: Option<CompletedRelayTurn> = None;
    let mut requested_banks = Vec::new();
    let mut pending_turn_traces: Vec<serde_json::Value> = Vec::new();

    let inner_res = (|| -> Result<SessionOutcomeStatus> {
        loop {
            let step_res = machine.poll_step_with(env, worker, None, |ev| match ev {
                EpisodeStreamEvent::UserPromptPrefilled { spans, .. } => {
                    pending_turn_traces.push(serde_json::json!({
                        "event": "user_prompt_prefilled",
                        "spans": spans,
                    }));
                }
                EpisodeStreamEvent::TurnStarted { turn_index, .. } => {
                    active_turn_idx = turn_index;
                    partial_turn.clear();
                    pending_generated = None;
                }
                EpisodeStreamEvent::RelayEvent { event, .. } => {
                    partial_turn.push(event.clone());
                }
                EpisodeStreamEvent::TurnGenerated {
                    turn_index,
                    completed,
                    spans,
                    ..
                } => {
                    eprintln!(
                        "[portia-cli] turn {}/{}: mode={:?} route={:?} plan={}",
                        turn_index + 1,
                        max_turns,
                        completed.mode,
                        completed.route,
                        completed.plan.trim()
                    );
                    requested_banks = spans.iter().map(|s| s.requested_bank).collect();
                    pending_generated = Some(completed.clone());
                }
                EpisodeStreamEvent::TurnExecuted {
                    turn_index,
                    event,
                    observation_span,
                    ..
                } => {
                    let state_before = last_state_version;
                    last_state_version = event.observation.db_version;
                    transcript_events.push(event.clone());
                    if let Some(gen_turn) = pending_generated.take() {
                        pending_turn_traces.push(make_turn_trace_json(
                            turn_index,
                            state_before,
                            event,
                            gen_turn,
                            &requested_banks,
                            observation_span,
                        ));
                    }
                    partial_turn.clear();
                }
            });

            for rec in pending_turn_traces.drain(..) {
                worker.trace_record(rec)?;
            }

            let yielded = match step_res {
                Ok(y) => y,
                Err(err) => {
                    let err = crate::worker::runtime_error_into_anyhow(err);
                    let diag = format_diagnostic_trace(
                        &*env,
                        active_turn_idx,
                        &err,
                        pending_generated.take(),
                        &partial_turn,
                    );
                    if let Err(trace_err) = worker.trace_record(diag) {
                        return Err(
                            err.context(format!("also failed writing diagnostic trace: {trace_err:#}"))
                        );
                    }
                    return Err(err);
                }
            };

            match yielded {
                EpisodeYield::AwaitingAsk {
                    ask_payload,
                    widget,
                    ..
                } => {
                    let reply = match ask_callback(widget, &ask_payload) {
                        Ok(r) => r,
                        Err(ask_err) => {
                            let surfaced = machine.abort_suspended_ask_with(env, ask_err, |ev| {
                                if let EpisodeStreamEvent::TurnExecuted { event, .. } = ev {
                                    transcript_events.push(event.clone());
                                }
                            });
                            return Err(crate::worker::runtime_error_into_anyhow(surfaced));
                        }
                    };
                    machine
                        .resume_ask_reply_with(env, worker, &reply, |ev| {
                            if let EpisodeStreamEvent::TurnExecuted {
                                turn_index,
                                event,
                                observation_span,
                                ..
                            } = ev
                            {
                                let state_before = last_state_version;
                                last_state_version = event.observation.db_version;
                                transcript_events.push(event.clone());
                                if let Some(gen_turn) = pending_generated.take() {
                                    pending_turn_traces.push(make_turn_trace_json(
                                        turn_index,
                                        state_before,
                                        event,
                                        gen_turn,
                                        &requested_banks,
                                        observation_span,
                                    ));
                                }
                            }
                        })
                        .map_err(crate::worker::runtime_error_into_anyhow)?;
                    for rec in pending_turn_traces.drain(..) {
                        worker.trace_record(rec)?;
                    }
                }
                EpisodeYield::Finished { receipt } => return Ok(receipt.status),
            }
        }
    })();

    let state_version_after = env.state_version();
    let mut receipt = summarize_cli_session_outcome(
        &transcript_events[start_event_idx..],
        inner_res.is_err(),
        state_version_before,
        state_version_after,
    );
    attach_session_error(&mut receipt, inner_res.as_ref().err());
    receipt.provenance = worker.provenance.clone();
    let trace_result = worker.trace_record(serde_json::json!({
        "event": "task_end",
        "receipt": receipt,
        "error": inner_res.as_ref().err().map(|e| format!("{e:#}")),
    }));
    emit_session_outcome_stderr(&receipt);
    match (inner_res, trace_result) {
        (Err(error), Err(trace_error)) => {
            Err(error.context(format!("also failed writing task-end trace: {trace_error:#}")))
        }
        (Ok(_), Err(trace_error)) => Err(trace_error.into()),
        (Ok(_), Ok(())) => Ok(()),
        (Err(error), Ok(())) => Err(error),
    }
}

/// Run a headless multi-turn SQL sequence passing the exact [`AskWidgetKind`] witness on suspension.
pub fn run_headless_worker_session_with_widget_into(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    transcript_events: &mut Vec<SessionEvent>,
    ask_callback: impl FnMut(AskWidgetKind, &str) -> Result<portia_core::SessionInterruptReply>,
) -> Result<()> {
    run_headless_epistemic_turn_sequence_with_widget_into(
        driver,
        worker,
        user_prompt,
        max_turns,
        true,
        transcript_events,
        ask_callback,
    )
}

/// Run a headless multi-turn SQL sequence appending each completed turn to `transcript_events`.
pub fn run_headless_worker_session_into(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    transcript_events: &mut Vec<SessionEvent>,
    mut ask_callback: impl FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
) -> Result<()> {
    run_headless_worker_session_with_widget_into(
        driver,
        worker,
        user_prompt,
        max_turns,
        transcript_events,
        |_widget, q| ask_callback(q),
    )
}

/// Run a complete headless multi-turn SQL session and return the collected [`SessionEvent`] vector.
pub fn run_headless_worker_session(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    ask_callback: impl FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
) -> Result<Vec<SessionEvent>> {
    let mut events = Vec::new();
    run_headless_worker_session_into(driver, worker, user_prompt, max_turns, &mut events, ask_callback)?;
    Ok(events)
}
