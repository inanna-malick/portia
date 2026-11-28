//! Internal [`portia_runtime::EpisodeMachine`] driver with live [`TwoPaneTuiState`] streaming
//! and JSONL `trace_record` telemetry (`"task_start"`, `"turn"`, `"diagnostic"`, `"task_end"`).

use super::runner::{summarize_cli_session_outcome, SessionEvent};
use crate::state::{InteractionItem, TwoPaneTuiState};
use anyhow::Result;
use portia_core::relay::{CompletedRelayTurn, RelayStreamEvent};
use portia_core::{CartridgeBank, Mode};
use portia_runtime::{
    attach_session_error, emit_session_outcome_stderr, AskChitchatPolicy, AskWidgetKind,
    CaptureRequest, EpisodeConfig, EpisodeMachine, EpisodeStreamEvent, EpisodeWireSpan,
    EpisodeYield, EpistemicDomainEnv, SessionResetPolicy, SessionRunError, SessionSummaryReceipt,
    StdioQwenWorkerClient, DEFAULT_MAX_TOKENS_PER_TURN,
};
use portia_sql::DriverObservation;
use std::sync::atomic::{AtomicBool, Ordering};

fn compute_base_tui_turn_index(tui_state: Option<&TwoPaneTuiState>) -> usize {
    tui_state.map_or(0, |tui| {
        tui.interactions
            .iter()
            .filter_map(|item| match item {
                InteractionItem::UserPrompt { turn_index, .. }
                | InteractionItem::AssistantTurn { turn_index, .. }
                | InteractionItem::Observation { turn_index, .. } => Some(*turn_index + 1),
                InteractionItem::HarnessNote { .. } => None,
            })
            .max()
            .unwrap_or(0)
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
    if let Some(gen_turn) = pending_generated {
        serde_json::json!({
            "event": "diagnostic",
            "turn_index": active_turn_idx,
            "error": err.downcast_ref::<SessionRunError>().map_or_else(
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
            "termination_reason": err.downcast_ref::<SessionRunError>(),
            "legal_modes": legal_modes,
            "state_version": env.state_version(),
        })
    }
}

fn make_turn_trace_json(
    turn_index: usize,
    state_before: u64,
    event: &SessionEvent,
    gen_turn: CompletedRelayTurn,
    requested_banks: &[CartridgeBank],
    observation_span: Option<&EpisodeWireSpan>,
) -> serde_json::Value {
    let spans: Vec<_> = gen_turn
        .spans
        .iter()
        .zip(requested_banks)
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

#[allow(clippy::too_many_arguments)]
pub(super) fn run_epistemic_env_turn_sequence_with_hooks<E>(
    env: &mut E,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    reset_model_session: bool,
    cancel_requested: Option<&AtomicBool>,
    tui_state: Option<&mut TwoPaneTuiState>,
    transcript_events: &mut Vec<SessionEvent>,
    ask_callback: impl FnMut(AskWidgetKind, &str) -> Result<portia_core::SessionInterruptReply>,
    on_tui_frame: impl FnMut(&TwoPaneTuiState),
    on_turn_tui_sync: impl FnMut(&E, Mode, &DriverObservation, &mut TwoPaneTuiState),
) -> Result<SessionSummaryReceipt>
where
    E: EpistemicDomainEnv<Observation = DriverObservation> + ?Sized,
{
    let reset_policy = if reset_model_session {
        SessionResetPolicy::ResetModelAndEnvSession
    } else {
        SessionResetPolicy::PreserveWarmSessionKv
    };
    run_epistemic_env_turn_sequence_with_policy_and_hooks(
        env,
        worker,
        user_prompt,
        max_turns,
        reset_policy,
        cancel_requested,
        tui_state,
        transcript_events,
        ask_callback,
        on_tui_frame,
        on_turn_tui_sync,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_epistemic_env_turn_sequence_with_policy_and_hooks<E>(
    env: &mut E,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    reset_policy: SessionResetPolicy,
    cancel_requested: Option<&AtomicBool>,
    mut tui_state: Option<&mut TwoPaneTuiState>,
    transcript_events: &mut Vec<SessionEvent>,
    mut ask_callback: impl FnMut(AskWidgetKind, &str) -> Result<portia_core::SessionInterruptReply>,
    mut on_tui_frame: impl FnMut(&TwoPaneTuiState),
    mut on_turn_tui_sync: impl FnMut(&E, Mode, &DriverObservation, &mut TwoPaneTuiState),
) -> Result<SessionSummaryReceipt>
where
    E: EpistemicDomainEnv<Observation = DriverObservation> + ?Sized,
{
    let reset_model_session = reset_policy.resets_kv();
    let state_version_before = env.state_version();
    let start_event_idx = transcript_events.len();
    worker.advance_trace_task_id();
    worker.trace_record(serde_json::json!({
        "event": "task_start",
        "prompt": user_prompt,
        "state_version": state_version_before,
        "max_turns": max_turns,
        "reset_model_session": reset_model_session,
    }))?;

    let config = EpisodeConfig {
        max_turns,
        max_tokens_per_turn: DEFAULT_MAX_TOKENS_PER_TURN,
        reset_policy,
        ask_chitchat_policy: AskChitchatPolicy::YieldChitchatToPrompt,
        capture: CaptureRequest::none(),
        base_ui_turn_index: compute_base_tui_turn_index(tui_state.as_deref()),
    };
    let mut machine = EpisodeMachine::new(user_prompt, config);
    let headless = tui_state.is_none();

    let mut active_turn_idx = 0usize;
    let mut last_state_version = state_version_before;
    let mut partial_turn: Vec<RelayStreamEvent> = Vec::new();
    let mut pending_generated: Option<CompletedRelayTurn> = None;
    let mut requested_banks: Vec<CartridgeBank> = Vec::new();
    let mut pending_turn_traces: Vec<serde_json::Value> = Vec::new();
    let mut synced_events = start_event_idx;

    let inner_res = (|| -> Result<SessionSummaryReceipt> {
        if cancel_requested.is_some_and(|f| f.load(Ordering::SeqCst)) {
            env.begin_new_task();
            return Err(SessionRunError::Cancelled {
                tokens_generated: 0,
                phase_at_cancel: "TaskPrefill".to_string(),
            }
            .into());
        }
        loop {
            let step_res = machine.poll_step_with(env, worker, cancel_requested, |ev| match ev {
                EpisodeStreamEvent::UserPromptPrefilled {
                    ui_turn_index,
                    spans,
                } => {
                    pending_turn_traces.push(serde_json::json!({
                        "event": "user_prompt_prefilled",
                        "spans": spans,
                    }));
                    if let Some(tui) = tui_state.as_deref_mut() {
                        let segs = spans
                            .iter()
                            .map(|s| (s.resolved_bank, s.text.clone(), s.token_ids.clone()))
                            .collect();
                        tui.record_user_prompt_segments(
                            ui_turn_index,
                            "",
                            user_prompt.trim(),
                            segs,
                        );
                        on_tui_frame(tui);
                    }
                }
                EpisodeStreamEvent::TurnStarted {
                    turn_index,
                    ui_turn_index,
                } => {
                    active_turn_idx = turn_index;
                    partial_turn.clear();
                    pending_generated = None;
                    if let Some(tui) = tui_state.as_deref_mut() {
                        tui.begin_streaming_assistant_turn(ui_turn_index);
                    }
                }
                EpisodeStreamEvent::RelayEvent {
                    ui_turn_index,
                    event,
                    ..
                } => {
                    partial_turn.push(event.clone());
                    if let Some(tui) = tui_state.as_deref_mut() {
                        tui.apply_relay_stream_event(ui_turn_index, event);
                        on_tui_frame(tui);
                    }
                }
                EpisodeStreamEvent::TurnGenerated {
                    turn_index,
                    ui_turn_index,
                    completed,
                    spans,
                } => {
                    if headless {
                        eprintln!(
                            "[portia-cli] turn {}/{}: mode={:?} route={:?} plan={}",
                            turn_index + 1,
                            max_turns,
                            completed.mode,
                            completed.route,
                            completed.plan.trim()
                        );
                    }
                    if let Some(tui) = tui_state.as_deref_mut() {
                        tui.finalize_streaming_assistant_turn(ui_turn_index, completed);
                        on_tui_frame(tui);
                    }
                    requested_banks = spans.iter().map(|s| s.requested_bank).collect();
                    pending_generated = Some(completed.clone());
                }
                EpisodeStreamEvent::TurnExecuted {
                    turn_index,
                    ui_turn_index,
                    event,
                    observation_span,
                } => {
                    let state_before = last_state_version;
                    last_state_version = event.observation.db_version;
                    transcript_events.push(event.clone());
                    if let Some(tui) = tui_state.as_deref_mut() {
                        if let portia_core::relay::TypedTurnAction::SubmitResult { payload, .. } =
                            &event.action
                        {
                            for item in tui.interactions.iter_mut().rev() {
                                if let InteractionItem::AssistantTurn {
                                    turn_index: item_turn,
                                    mode: Mode::Result,
                                    result,
                                    ..
                                } = item
                                {
                                    if *item_turn == ui_turn_index {
                                        *result = Some(payload.clone());
                                        break;
                                    }
                                }
                            }
                        }
                        if let Some(obs_span) = observation_span {
                            tui.record_observation_with_bank(
                                ui_turn_index,
                                event.route,
                                &event.observation,
                                obs_span.resolved_bank,
                                &obs_span.text,
                                obs_span.token_ids.clone(),
                            );
                        } else {
                            tui.interactions.push(InteractionItem::Observation {
                                turn_index: ui_turn_index,
                                observation: event.observation.clone(),
                            });
                        }
                        on_tui_frame(tui);
                    }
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

            if let Some(tui) = tui_state.as_deref_mut() {
                for ev in &transcript_events[synced_events..] {
                    on_turn_tui_sync(&*env, ev.mode, &ev.observation, tui);
                }
            }
            synced_events = transcript_events.len();
            for rec in pending_turn_traces.drain(..) {
                worker.trace_record(rec)?;
            }

            let yielded = match step_res {
                Ok(y) => y,
                Err(err) => {
                    let err = anyhow::Error::from(err);
                    let diag = format_diagnostic_trace(
                        &*env,
                        active_turn_idx,
                        &err,
                        pending_generated.take(),
                        &partial_turn,
                    );
                    if let Err(trace_err) = worker.trace_record(diag) {
                        return Err(err.context(format!(
                            "also failed writing diagnostic trace: {trace_err:#}"
                        )));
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
                            let surfaced =
                                machine.abort_suspended_ask_with(env, ask_err, |ev| {
                                    if let EpisodeStreamEvent::TurnExecuted {
                                        ui_turn_index,
                                        event,
                                        ..
                                    } = ev
                                    {
                                        transcript_events.push(event.clone());
                                        if let Some(tui) = tui_state.as_deref_mut() {
                                            tui.interactions.push(InteractionItem::Observation {
                                                turn_index: ui_turn_index,
                                                observation: event.observation.clone(),
                                            });
                                            on_tui_frame(tui);
                                        }
                                    }
                                });
                            return Err(surfaced.into());
                        }
                    };
                    machine.resume_ask_reply_with(env, worker, &reply, |ev| {
                        if let EpisodeStreamEvent::TurnExecuted {
                            turn_index,
                            ui_turn_index,
                            event,
                            observation_span,
                        } = ev
                        {
                            let state_before = last_state_version;
                            last_state_version = event.observation.db_version;
                            transcript_events.push(event.clone());
                            if let Some(tui) = tui_state.as_deref_mut() {
                                if let Some(obs_span) = observation_span {
                                    tui.record_observation_with_bank(
                                        ui_turn_index,
                                        event.route,
                                        &event.observation,
                                        obs_span.resolved_bank,
                                        &obs_span.text,
                                        obs_span.token_ids.clone(),
                                    );
                                } else {
                                    tui.interactions.push(InteractionItem::Observation {
                                        turn_index: ui_turn_index,
                                        observation: event.observation.clone(),
                                    });
                                }
                                on_tui_frame(tui);
                            }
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
                    })?;
                    if let Some(tui) = tui_state.as_deref_mut() {
                        for ev in &transcript_events[synced_events..] {
                            on_turn_tui_sync(&*env, ev.mode, &ev.observation, tui);
                        }
                    }
                    synced_events = transcript_events.len();
                    for rec in pending_turn_traces.drain(..) {
                        worker.trace_record(rec)?;
                    }
                }
                EpisodeYield::Finished { receipt } => return Ok(*receipt),
            }
        }
    })();

    let (receipt, error) = match inner_res {
        Ok(receipt) => (receipt, None),
        Err(error) => {
            let mut receipt = summarize_cli_session_outcome(
                &transcript_events[start_event_idx..],
                true,
                state_version_before,
                env.state_version(),
            );
            attach_session_error(&mut receipt, Some(&error));
            receipt.provenance = worker.provenance.clone();
            (receipt, Some(error))
        }
    };
    let trace_result = worker.trace_record(serde_json::json!({
        "event": "task_end",
        "receipt": receipt,
        "error": error.as_ref().map(|e| format!("{e:#}")),
    }));
    if headless {
        emit_session_outcome_stderr(&receipt);
    }
    match (error, trace_result) {
        (Some(error), Err(trace_error)) => Err(error.context(format!(
            "also failed writing task-end trace: {trace_error:#}"
        ))),
        (None, Err(trace_error)) => Err(trace_error.into()),
        (None, Ok(())) => Ok(receipt),
        (Some(error), Ok(())) => Err(error),
    }
}
