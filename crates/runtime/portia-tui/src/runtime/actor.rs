//! Dedicated background worker & SQLite session actor decoupling the `iocraft` UI event loop
//! from blocking stdio inference and SQLite writes, using `tokio::sync::{mpsc, watch}` +
//! `tokio::select!` for zero-polling ask-breakpoint suspension and immediate `Esc` / `Ctrl+C` wakeups.

use super::commands::{
    apply_session_command, ActorNextStep, SessionActorHandle, TurnCancelSignal,
    UiToWorkerMsg, WorkerToUiEvent,
};
use super::runner::{
    reset_interactive_sql_session, run_live_worker_turn_sequence_with_reset_policy_into,
    summarize_cli_session_outcome,
};
use crate::app::snapshot::{format_surfaced_error_note, render_two_pane_tui_frame};
use crate::state::{InteractionItem, TwoPaneTuiState};
use anyhow::bail;
use portia_core::{SessionInterruptReply, WriteConfirmReply};
use portia_rpc::{format_human_readable_session_events, parse_repl_command};
use portia_runtime::{
    EpisodeObservation, SessionOutcomeStatus, SessionResetPolicy, SessionRunError,
    StdioQwenWorkerClient,
};
use portia_sql::{parse_clarification_reply, AskInteractionMode, LiveSqlSessionDriver};
use std::sync::Arc;
use tokio::sync::mpsc;

fn driver_cancelled(outcome: &anyhow::Result<portia_runtime::SessionSummaryReceipt>) -> bool {
    let reason = match outcome {
        Ok(receipt) => receipt.termination_reason.as_ref(),
        Err(error) => error
            .chain()
            .find_map(|cause| cause.downcast_ref::<SessionRunError>()),
    };
    matches!(reason, Some(SessionRunError::Cancelled { .. }))
}

#[test]
fn late_escape_does_not_override_the_driver_outcome() {
    let receipt = summarize_cli_session_outcome(&[], false, 0, 0);
    let signal = TurnCancelSignal::new();
    signal.trigger();
    assert!(signal.is_cancelled());
    assert!(!driver_cancelled(&Ok(receipt)));
    let error = portia_runtime::RuntimeError::from(SessionRunError::Cancelled {
        tokens_generated: 0,
        phase_at_cancel: "TaskPrefill".into(),
    });
    assert!(driver_cancelled(&Err(
        anyhow::Error::new(error).context("turn failed")
    )));
}

fn validate_ask_reply_for_mode(
    mode: &AskInteractionMode,
    raw: &str,
) -> anyhow::Result<SessionInterruptReply> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("Empty reply to interactive prompt");
    }
    match mode {
        AskInteractionMode::WriteSqlConfirm { .. } => {
            Ok(WriteConfirmReply::parse(trimmed)?.into())
        }
        AskInteractionMode::ConversationalClarify => {
            parse_clarification_reply(trimmed).map(SessionInterruptReply::ClarifyAnswer)
        }
    }
}

fn await_ui_ask_reply(
    wait_rt: &tokio::runtime::Runtime,
    question: &str,
    ask_mode: AskInteractionMode,
    canned_ask_reply: Option<&str>,
    event_tx: &mpsc::UnboundedSender<WorkerToUiEvent>,
    cancel: &TurnCancelSignal,
) -> anyhow::Result<SessionInterruptReply> {
    if let Some(ans) = canned_ask_reply {
        return validate_ask_reply_for_mode(&ask_mode, ans);
    }
    let (reply_tx, mut reply_rx) = mpsc::channel::<Option<SessionInterruptReply>>(1);
    let mut cancel_rx = cancel.subscribe();
    let _ = event_tx.send(WorkerToUiEvent::AskRequested {
        question: question.to_string(),
        ask_mode,
        reply_tx,
    });

    wait_rt.block_on(async {
        if cancel.is_cancelled() {
            return Err(SessionRunError::Cancelled {
                tokens_generated: 0,
                phase_at_cancel: "ConfirmAsk".to_string(),
            }
            .into());
        }
        tokio::select! {
            biased;
            _ = cancel_rx.changed() => Err(SessionRunError::Cancelled {
                tokens_generated: 0,
                phase_at_cancel: "ConfirmAsk".to_string(),
            }
            .into()),
            reply = reply_rx.recv() => match reply {
                Some(Some(reply)) => Ok(reply),
                Some(None) | None => {
                    cancel.trigger();
                    Err(SessionRunError::Cancelled {
                        tokens_generated: 0,
                        phase_at_cancel: "ConfirmAskCancelled".to_string(),
                    }
                    .into())
                }
            },
        }
    })
}

/// Spawn the dedicated background SQLite + Qwen worker session actor thread.
pub fn spawn_session_actor(
    mut driver: LiveSqlSessionDriver,
    mut worker: StdioQwenWorkerClient,
    mut tui_state: TwoPaneTuiState,
    max_turns: usize,
    canned_ask_reply: Option<String>,
) -> SessionActorHandle {
    tui_state.is_streaming = false;
    tui_state.write_policy = driver.write_policy();
    let initial_state = tui_state.clone();

    let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<UiToWorkerMsg>();
    let (event_tx, event_rx) = mpsc::unbounded_channel::<WorkerToUiEvent>();
    let cancel = TurnCancelSignal::new();
    let cancel_worker = cancel.clone();
    driver.set_cancel_flag(Some(Arc::clone(cancel_worker.atomic_flag())));

    let join_handle = std::thread::Builder::new()
        .name("portia-tui-worker".to_string())
        .spawn(move || {
            let wait_rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("build portia-tui-worker tokio wait runtime");
            let mut needs_session_reset = true;
            let mut kv_has_tool_obs = false;
            let push_snap = |state: &TwoPaneTuiState| {
                let _ = event_tx.send(WorkerToUiEvent::StateSnapshot(Box::new(
                    state.session.clone(),
                )));
            };

            while let Some(msg) = wait_rt.block_on(cmd_rx.recv()) {
                match msg {
                    UiToWorkerMsg::Shutdown => {
                        let _ = event_tx.send(WorkerToUiEvent::ExitRequested);
                        break;
                    }
                    UiToWorkerMsg::SubmitInput(raw_line) => {
                        match apply_session_command(
                            parse_repl_command(&raw_line),
                            &mut tui_state,
                        ) {
                            ActorNextStep::NoOp => {}
                            ActorNextStep::PushSnapshot => push_snap(&tui_state),
                            ActorNextStep::Exit => {
                                let _ = event_tx.send(WorkerToUiEvent::ExitRequested);
                                break;
                            }
                            ActorNextStep::ResetWorker => {
                                if let Err(err) = reset_interactive_sql_session(
                                    &mut driver,
                                    &mut worker,
                                    &mut tui_state,
                                    &mut needs_session_reset,
                                    &mut kv_has_tool_obs,
                                ) {
                                    let (title, detail) = format_surfaced_error_note(&err);
                                    tui_state
                                        .interactions
                                        .push(InteractionItem::HarnessNote { title, detail });
                                }
                                push_snap(&tui_state);
                            }
                            ActorNextStep::RunTask(task_prompt) => {
                                run_actor_task_turn(
                                    &wait_rt,
                                    &mut driver,
                                    &mut worker,
                                    &mut tui_state,
                                    &mut needs_session_reset,
                                    &mut kv_has_tool_obs,
                                    &task_prompt,
                                    max_turns,
                                    canned_ask_reply.as_deref(),
                                    &cancel_worker,
                                    &event_tx,
                                    &push_snap,
                                );
                            }
                        }
                    }
                }
            }
        })
        .expect("spawn portia-tui-worker thread");

    SessionActorHandle {
        cmd_tx,
        event_rx: Some(event_rx),
        cancel,
        initial_state,
        join_handle: Some(join_handle),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_actor_task_turn(
    wait_rt: &tokio::runtime::Runtime,
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    tui_state: &mut TwoPaneTuiState,
    needs_session_reset: &mut bool,
    kv_has_tool_obs: &mut bool,
    task_prompt: &str,
    max_turns: usize,
    canned_ask_reply: Option<&str>,
    cancel_worker: &TurnCancelSignal,
    event_tx: &mpsc::UnboundedSender<WorkerToUiEvent>,
    push_snap: &impl Fn(&TwoPaneTuiState),
) {
    cancel_worker.reset();
    tui_state.is_streaming = true;
    push_snap(tui_state);

    let db_ver_before = driver.db_version();
    let mut events = Vec::new();
    let reset_policy = if *needs_session_reset {
        SessionResetPolicy::ResetKvPreserveDbSession
    } else {
        SessionResetPolicy::PreserveWarmSessionKv
    };

    let res = run_live_worker_turn_sequence_with_reset_policy_into(
        driver,
        worker,
        task_prompt,
        max_turns,
        reset_policy,
        kv_has_tool_obs,
        Some(cancel_worker.atomic_flag().as_ref()),
        Some(tui_state),
        &mut events,
        |ask_mode, q| {
            await_ui_ask_reply(
                wait_rt,
                q,
                ask_mode,
                canned_ask_reply,
                event_tx,
                cancel_worker,
            )
        },
        push_snap,
    );

    tui_state.is_streaming = false;
    let was_cancelled = driver_cancelled(&res);

    let db_ver_after = driver.db_version();
    let writes_committed = events
        .iter()
        .filter(|ev| {
            ev.mode == portia_core::Mode::Write
                && EpisodeObservation::write_committed(&ev.observation)
        })
        .count();
    let durable_writes_occurred = writes_committed > 0;
    let has_unverified_writes = driver.has_unverified_writes();

    if db_ver_after != db_ver_before || was_cancelled {
        if let Ok(fresh_schema) = driver.inspect_schema() {
            tui_state.tables = fresh_schema;
        }
    }

    if was_cancelled {
        let _ = worker.reset_session();
        *kv_has_tool_obs = false;
        if !durable_writes_occurred && !has_unverified_writes {
            driver.clear_session_candidate_rows();
        }
        *needs_session_reset = true;
        tui_state.rollback_streaming_turn();
        if durable_writes_occurred {
            let banner = format!(
                "Turn cancelled after {writes_committed} committed write(s) (db_version {db_ver_before} -> {db_ver_after}); committed changes remain durable"
            );
            tui_state.interactions.push(InteractionItem::HarnessNote {
                title: "Turn Cancelled".to_string(),
                detail: banner.clone(),
            });
            let body = if events.is_empty() {
                format!("⚠ {banner}")
            } else {
                format!(
                    "{}\n⚠ {banner}",
                    format_human_readable_session_events(&events)
                )
            };
            let _ = event_tx.send(WorkerToUiEvent::InlineTurnCompleted(format!(
                "❯ {}\n{body}",
                task_prompt.trim()
            )));
        } else {
            tui_state.interactions.push(InteractionItem::HarnessNote {
                title: "Turn Cancelled".to_string(),
                detail: "Interrupted active turn and reset worker KV.".to_string(),
            });
        }
    } else {
        let status = match &res {
            Ok(receipt) => receipt.status,
            Err(_) => {
                summarize_cli_session_outcome(&events, true, db_ver_before, db_ver_after).status
            }
        };

        *needs_session_reset = res.is_err();
        if *needs_session_reset {
            let _ = worker.reset_session();
            *kv_has_tool_obs = false;
            if !durable_writes_occurred && !has_unverified_writes {
                driver.clear_session_candidate_rows();
            }
            tui_state.rollback_streaming_turn();
        }

        let outcome_note = match status {
            SessionOutcomeStatus::Completed | SessionOutcomeStatus::Abstained => None,
            SessionOutcomeStatus::IncompleteTurnLimit => {
                Some(format!("Reached the {max_turns}-turn limit."))
            }
            SessionOutcomeStatus::FailedAfterChanges => {
                Some("Turn ended after changing the database.".to_string())
            }
            SessionOutcomeStatus::FailedNoChanges => {
                Some("Turn failed without changes.".to_string())
            }
        };
        let mut body = format_human_readable_session_events(&events);
        if let Some(mut detail) = outcome_note {
            if durable_writes_occurred {
                detail.push_str(&format!(
                    "\n{writes_committed} committed write(s) (db_version {db_ver_before} -> {db_ver_after}); committed changes remain durable"
                ));
            }
            if let Err(err) = &res {
                let (title, error_detail) = format_surfaced_error_note(err);
                detail.push_str(&format!("\n{title}: {error_detail}"));
            }
            tui_state.interactions.push(InteractionItem::HarnessNote {
                title: status.to_string(),
                detail: detail.clone(),
            });
            if !body.is_empty() {
                body.push('\n');
            }
            body.push_str(&format!("⚠ {status}: {detail}"));
        }
        if !body.is_empty() {
            let _ = event_tx.send(WorkerToUiEvent::InlineTurnCompleted(format!(
                "❯ {}\n{body}",
                task_prompt.trim()
            )));
        }
    }

    if let Ok(log_path) = std::env::var("PORTIA_SESSION_LOG") {
        let trimmed = log_path.trim();
        if !trimmed.is_empty() {
            let mut snap_copy = tui_state.clone();
            snap_copy.set_debug_sidebar(true);
            let _ = std::fs::write(
                trimmed,
                render_two_pane_tui_frame(&snap_copy, 180, 60, false),
            );
        }
    }
    push_snap(tui_state);
}
