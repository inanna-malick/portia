//! SQL episode execution shared by the CLI and TUI. RPC suspends its own coroutine
//! across requests and applies the same model-context lifecycle at completion.
use crate::inspect::span_ledger::make_turn_trace_json;
use anyhow::Result;
use portia_core::relay::{CompletedRelayTurn, RelayStreamEvent};
use portia_core::{CartridgeBank, SessionInterruptReply};
use portia_runtime::{
    attach_session_error, emit_session_outcome_stderr, summarize_session_outcome, AskWidgetKind,
    EpisodeConfig, EpisodeMachine, EpisodeStreamEvent, EpisodeWireSpan, EpisodeYield, EpistemicDomainEnv,
    RunCompletionState, SessionRunError, SessionSummaryReceipt, StdioQwenWorkerClient,
    WarmKvSessionState,
};
use portia_sql::{DriverObservation, LiveSqlSessionDriver};
use std::sync::atomic::{AtomicBool, Ordering};

pub fn runtime_error_into_anyhow(err: portia_runtime::RuntimeError) -> anyhow::Error {
    use portia_runtime::{RuntimeError, WorkerLaunchError};
    match err {
        RuntimeError::Protocol(e) => anyhow::Error::new(e),
        RuntimeError::SessionRun(e) => anyhow::Error::new(e),
        RuntimeError::ModelIdentity(e) => anyhow::Error::new(e),
        RuntimeError::WorkerLaunch(WorkerLaunchError::ModelIdentity(e)) => anyhow::Error::new(e),
        RuntimeError::WorkerFatal(e) => anyhow::Error::new(e),
        RuntimeError::WorkerLaunch(e) => anyhow::Error::new(e),
        RuntimeError::WireFormat(e) => anyhow::Error::new(e),
        RuntimeError::Replay(e) => anyhow::Error::new(e),
        RuntimeError::Calibration(e) => anyhow::Error::new(e),
        RuntimeError::Io(e) => anyhow::Error::new(e),
        RuntimeError::Json(e) => anyhow::Error::new(e),
        RuntimeError::DomainEnv(boxed) => anyhow::Error::from_boxed(boxed),
        other @ (RuntimeError::InvalidCoroutineTransition { .. }
        | RuntimeError::SlotPoisoned { .. }
        | RuntimeError::StaleMountEpoch { .. }
        | RuntimeError::ThinkingBudgetAborted { .. }
        | RuntimeError::ActionRejected { .. }) => anyhow::Error::new(other),
    }
}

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
    let completion = if had_error {
        RunCompletionState::Errored
    } else {
        RunCompletionState::Clean
    };
    summarize_session_outcome(events, completion, db_version_before, db_version_after)
}

fn format_diagnostic_trace<E: EpistemicDomainEnv<Observation = DriverObservation> + ?Sized>(
    env: &E,
    active_turn_idx: usize,
    err: &anyhow::Error,
    pending_generated: Option<CompletedRelayTurn>,
    partial_turn: &[RelayStreamEvent],
    settled_spans: &[EpisodeWireSpan],
) -> serde_json::Value {
    let legal_modes = env.legal_modes().ok();
    let run_err = err
        .chain()
        .find_map(|c| c.downcast_ref::<SessionRunError>());
    if let Some(gen_turn) = pending_generated {
        serde_json::json!({
            "event": "diagnostic",
            "turn_index": active_turn_idx,
            "error": run_err.map_or_else(
                || serde_json::Value::String(format!("{err:#}")),
                |e| serde_json::to_value(e).unwrap_or_default(),
            ),
            "legal_modes": legal_modes,
            "settled_spans": settled_spans,
            "generated_turn": {
                "mode": gen_turn.mode,
                "thinking": gen_turn.thinking,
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

/// Stream updates are synchronous with the wire. AfterExecution lets displays inspect
/// the domain once the mutable borrow held by the episode step has ended.
pub enum SqlSessionUpdate<'a, E: ?Sized> {
    Stream(EpisodeStreamEvent<'a, DriverObservation>),
    AfterExecution(&'a E, &'a SessionEvent),
}

struct TurnTrace<'a> {
    transcript: &'a mut Vec<SessionEvent>,
    synced: usize,
    active_turn: usize,
    db_version: u64,
    partial: Vec<RelayStreamEvent>,
    generated: Option<CompletedRelayTurn>,
    settled_spans: Vec<EpisodeWireSpan>,
    requested_banks: Vec<CartridgeBank>,
    records: Vec<Result<serde_json::Value>>,
}

impl TurnTrace<'_> {
    fn observe(
        &mut self,
        ev: &EpisodeStreamEvent<'_, DriverObservation>,
        headless: bool,
        max_turns: usize,
    ) {
        match ev {
            EpisodeStreamEvent::UserPromptPrefilled { spans, .. } => {
                self.records.push(Ok(
                    serde_json::json!({"event":"user_prompt_prefilled","spans":spans}),
                ));
            }
            EpisodeStreamEvent::TurnStarted { turn_index, .. } => {
                self.active_turn = *turn_index;
                self.partial.clear();
                self.generated = None;
                self.settled_spans.clear();
            }
            EpisodeStreamEvent::RelayEvent { event, .. } => self.partial.push((*event).clone()),
            EpisodeStreamEvent::TurnGenerated {
                turn_index,
                completed,
                spans,
                ..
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
                self.requested_banks = spans.iter().map(|span| span.requested_bank).collect();
                self.generated = Some((*completed).clone());
            }
            EpisodeStreamEvent::TurnSettled { settled_spans, .. } => {
                self.settled_spans.extend_from_slice(settled_spans);
            }
            EpisodeStreamEvent::TurnExecuted {
                turn_index,
                event,
                observation_span,
                ..
            } => {
                self.transcript.push((*event).clone());
                if let Some(turn) = self.generated.take() {
                    self.records.push(make_turn_trace_json(
                        *turn_index,
                        self.db_version,
                        event,
                        turn,
                        &self.requested_banks,
                        &self.settled_spans,
                        *observation_span,
                    ));
                }
                self.db_version = event.observation.db_version;
                self.partial.clear();
            }
        }
    }

    fn flush<E: ?Sized>(
        &mut self,
        env: &E,
        worker: &mut StdioQwenWorkerClient,
        observer: &mut impl FnMut(SqlSessionUpdate<'_, E>),
    ) -> Result<()> {
        for event in &self.transcript[self.synced..] {
            observer(SqlSessionUpdate::AfterExecution(env, event));
        }
        self.synced = self.transcript.len();
        for record in self.records.drain(..) {
            worker.trace_record(record?)?;
        }
        Ok(())
    }
}

fn with_cleanup<T>(outcome: Result<T>, cleanup: Result<()>, description: &str) -> Result<T> {
    match (outcome, cleanup) {
        (Err(error), Err(also)) => {
            Err(error.context(format!("also failed {description}: {also:#}")))
        }
        (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
        (Ok(value), Ok(())) => Ok(value),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn drive_sql_session<E: EpistemicDomainEnv<Observation = DriverObservation> + ?Sized>(
    env: &mut E,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    kv: &mut WarmKvSessionState,
    cancel: Option<&AtomicBool>,
    base_ui_turn_index: usize,
    transcript: &mut Vec<SessionEvent>,
    mut ask: impl FnMut(AskWidgetKind, &str) -> Result<SessionInterruptReply>,
    headless: bool,
    mut observer: impl FnMut(SqlSessionUpdate<'_, E>),
) -> Result<SessionSummaryReceipt> {
    let initial_db_version = env.state_version();
    let start = transcript.len();
    let socket = env.sql_session_socket();
    kv.bind_socket(socket);
    let config = EpisodeConfig {
        model_family: worker.provenance.protocol_family(),
        prior_kv_has_tool_obs: kv.has_tool_observation(),
        max_turns,
        reset_policy: kv.reset_policy(),
        base_ui_turn_index,
        ..EpisodeConfig::default()
    };
    let mut machine = EpisodeMachine::new(user_prompt, config);
    worker.advance_trace_task_id();
    let mut trace = TurnTrace {
        transcript,
        synced: start,
        active_turn: 0,
        db_version: initial_db_version,
        partial: Vec::new(),
        generated: None,
        settled_spans: Vec::new(),
        requested_banks: Vec::new(),
        records: Vec::new(),
    };
    let run = (|| -> Result<SessionSummaryReceipt> {
        worker.trace_record(serde_json::json!({
            "event": "task_start",
            "prompt": user_prompt,
            "state_version": initial_db_version,
            "max_turns": max_turns,
            "reset_model_session": kv.reset_policy().resets_kv(),
        }))?;
        if cancel.is_some_and(|flag| flag.load(Ordering::SeqCst)) {
            env.begin_new_task();
            return Err(SessionRunError::Cancelled {
                tokens_generated: 0,
                phase_at_cancel: "TaskPrefill".to_string(),
            }
            .into());
        }
        loop {
            let step = machine
                .poll_step_with(env, worker, cancel, |event| {
                    trace.observe(&event, headless, max_turns);
                    observer(SqlSessionUpdate::Stream(event));
                })
                .map_err(runtime_error_into_anyhow);
            let step = with_cleanup(
                step,
                trace.flush(env, worker, &mut observer),
                "writing turn trace",
            );
            let yielded = match step {
                Ok(yielded) => yielded,
                Err(error) => {
                    let diag = format_diagnostic_trace(
                        env,
                        trace.active_turn,
                        &error,
                        trace.generated.take(),
                        &trace.partial,
                        &trace.settled_spans,
                    );
                    return with_cleanup(
                        Err(error),
                        worker.trace_record(diag).map_err(runtime_error_into_anyhow),
                        "writing diagnostic trace",
                    );
                }
            };
            match yielded {
                EpisodeYield::Finished { receipt } => return Ok(*receipt),
                EpisodeYield::AwaitingAsk {
                    ask_payload,
                    widget,
                    ..
                } => {
                    let resumed = match ask(widget, &ask_payload) {
                        Ok(reply) => machine.resume_ask_reply_with(env, worker, &reply, |event| {
                            trace.observe(&event, headless, max_turns);
                            observer(SqlSessionUpdate::Stream(event));
                        }),
                        Err(error) => Err(machine.abort_suspended_ask_with(
                            env,
                            error.reallocate_into_boxed_dyn_error_without_backtrace(),
                            |event| {
                                trace.observe(&event, headless, max_turns);
                                observer(SqlSessionUpdate::Stream(event));
                            },
                        )),
                    };
                    with_cleanup(
                        resumed.map_err(runtime_error_into_anyhow),
                        trace.flush(env, worker, &mut observer),
                        "writing suspended turn trace",
                    )?;
                }
            }
        }
    })();
    let close = if run.is_ok() {
        kv.complete(&machine, socket, worker)
    } else {
        kv.invalidate(worker)
    };
    let run = with_cleanup(
        run,
        close.map_err(runtime_error_into_anyhow),
        "resetting worker KV",
    );
    let (mut receipt, failure) = match run {
        Ok(receipt) => (receipt, None),
        Err(error) => {
            let mut receipt = summarize_cli_session_outcome(
                &trace.transcript[start..],
                true,
                initial_db_version,
                env.state_version(),
            );
            attach_session_error(&mut receipt, Some(&error));
            (receipt, Some(error))
        }
    };
    receipt.provenance = worker.provenance.clone();
    let end = worker.trace_record(serde_json::json!({
        "event": "task_end",
        "receipt": receipt,
        "error": failure.as_ref().map(|error| format!("{error:#}")),
    }));
    if headless {
        emit_session_outcome_stderr(&receipt);
    }
    let outcome = with_cleanup(
        failure.map_or(Ok(receipt), Err),
        end.map_err(runtime_error_into_anyhow),
        "writing task-end trace",
    );
    if outcome.is_err() && kv.is_warm() {
        return with_cleanup(
            outcome,
            kv.invalidate(worker).map_err(runtime_error_into_anyhow),
            "resetting worker KV after a trace failure",
        );
    }
    outcome
}

/// Drive a prompt-blind (`∀prompt`) OODA turn sequence without allocating any TUI state.
#[allow(clippy::too_many_arguments)]
pub fn run_headless_epistemic_turn_sequence_into<E>(
    env: &mut E,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    kv: &mut WarmKvSessionState,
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
        kv,
        transcript_events,
        |_widget, q| ask_callback(q),
    )
}

/// Drive a headless turn sequence using the model context retained by the previous task.
#[allow(clippy::too_many_arguments)]
pub fn run_headless_epistemic_turn_sequence_with_widget_into<E>(
    env: &mut E,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    kv: &mut WarmKvSessionState,
    transcript_events: &mut Vec<SessionEvent>,
    ask_callback: impl FnMut(AskWidgetKind, &str) -> Result<portia_core::SessionInterruptReply>,
) -> Result<()>
where
    E: EpistemicDomainEnv<Observation = DriverObservation> + ?Sized,
{
    drive_sql_session(
        env,
        worker,
        user_prompt,
        max_turns,
        kv,
        None,
        0,
        transcript_events,
        ask_callback,
        true,
        |_| {},
    )
    .map(|_| ())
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
        &mut WarmKvSessionState::default(),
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
    run_headless_worker_session_into(
        driver,
        worker,
        user_prompt,
        max_turns,
        &mut events,
        ask_callback,
    )?;
    Ok(events)
}
