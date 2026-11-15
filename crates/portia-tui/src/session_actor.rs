//! Dedicated background worker & SQLite session actor decoupling the `iocraft` UI event loop
//! from blocking stdio inference and SQLite writes, with atomic token-boundary cancellation
//! and auto-refreshed schemas after `Mode::Write`.

use super::repl_command::{format_human_readable_session_events, parse_repl_command};
use super::session_commands::{apply_local_repl_command, ActorNextStep};
pub use super::session_commands::{
    SessionActorHandle, UiLocalMutation, UiToWorkerMsg, WorkerToUiEvent,
};
use super::session_runner::{
    reset_interactive_sql_session, run_live_worker_turn_sequence_streaming_cancellable_into,
};
use super::snapshot::{format_surfaced_error_note, render_two_pane_tui_frame};
use super::{InteractionItem, TwoPaneTuiState};
use anyhow::bail;
use portia_runtime::{SessionRunError, StdioQwenWorkerClient};
use portia_sql::{
    format_ask_context_hint, parse_ask_user_reply_for_kind, AskInteractionMode, AskPromptKind,
    LiveSqlSessionDriver,
};
use smol::channel::{self, Sender as SmolSender, TryRecvError};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

fn build_ask_context_hint(
    driver: &LiveSqlSessionDriver,
    state: &TwoPaneTuiState,
) -> Option<String> {
    format_ask_context_hint(
        &state.steward_policy_columns,
        driver.session_last_read_rows(),
    )
}

#[allow(clippy::too_many_arguments)]
fn await_ui_ask_reply(
    question: &str,
    ask_mode: AskInteractionMode,
    canned_ask_reply: Option<&str>,
    context_hint: Option<String>,
    event_tx: &SmolSender<WorkerToUiEvent>,
    cancel_worker: &AtomicBool,
) -> anyhow::Result<String> {
    let kind = match ask_mode {
        AskInteractionMode::StewardPermissionChoice { .. } => AskPromptKind::Permission,
        AskInteractionMode::MultiSelect { .. } | AskInteractionMode::ConversationalClarify => {
            AskPromptKind::Clarification
        }
    };
    if let Some(ans) = canned_ask_reply {
        let _ = parse_ask_user_reply_for_kind(kind, ans)
            .or_else(|_| parse_ask_user_reply_for_kind(AskPromptKind::Clarification, ans))?;
        return Ok(ans.trim().to_string());
    }
    let (reply_tx, reply_rx) = channel::bounded::<Option<String>>(1);
    let _ = event_tx.send_blocking(WorkerToUiEvent::AskRequested {
        question: question.to_string(),
        ask_mode,
        context_hint,
        reply_tx,
    });
    loop {
        if cancel_worker.load(Ordering::SeqCst) {
            return Err(SessionRunError::Cancelled {
                tokens_generated: 0,
                phase_at_cancel: "StewardAsk".to_string(),
            }
            .into());
        }
        match reply_rx.try_recv() {
            Ok(Some(ans)) => {
                let trimmed = ans.trim();
                if trimmed.is_empty() {
                    bail!("Empty reply to [MODE: ASK]");
                }
                let _ = parse_ask_user_reply_for_kind(kind, trimmed).or_else(|_| {
                    parse_ask_user_reply_for_kind(AskPromptKind::Clarification, trimmed)
                })?;
                return Ok(trimmed.to_string());
            }
            Ok(None) | Err(TryRecvError::Closed) => {
                cancel_worker.store(true, Ordering::SeqCst);
                return Err(SessionRunError::Cancelled {
                    tokens_generated: 0,
                    phase_at_cancel: "StewardAskCancelled".to_string(),
                }
                .into());
            }
            Err(TryRecvError::Empty) => {
                std::thread::sleep(Duration::from_millis(15));
            }
        }
    }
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
    let initial_state = tui_state.clone();

    let (cmd_tx, cmd_rx) = channel::unbounded::<UiToWorkerMsg>();
    let (event_tx, event_rx) = channel::unbounded::<WorkerToUiEvent>();
    let cancel_requested = Arc::new(AtomicBool::new(false));
    let cancel_worker = Arc::clone(&cancel_requested);
    driver.set_cancel_flag(Some(Arc::clone(&cancel_worker)));

    let join_handle = std::thread::Builder::new()
        .name("portia-tui-worker".to_string())
        .spawn(move || {
            let mut needs_session_reset = true;
            let push_snap = |state: &TwoPaneTuiState| {
                let _ = event_tx.send_blocking(WorkerToUiEvent::StateSnapshot(Box::new(
                    state.clone(),
                )));
            };

            while let Ok(msg) = cmd_rx.recv_blocking() {
                match msg {
                    UiToWorkerMsg::Shutdown => {
                        let _ = event_tx.send_blocking(WorkerToUiEvent::ExitRequested);
                        break;
                    }
                    UiToWorkerMsg::UiMutation(m) => {
                        match m {
                            UiLocalMutation::SetSidebarMode(mode) => {
                                tui_state.set_sidebar_mode(mode)
                            }
                            UiLocalMutation::ToggleRawTokenTrace => {
                                tui_state.toggle_raw_token_trace()
                            }
                            UiLocalMutation::ToggleInlineTokens => {
                                tui_state.show_inline_token_ids = !tui_state.show_inline_token_ids;
                            }
                        }
                        push_snap(&tui_state);
                    }
                    UiToWorkerMsg::SubmitInput(raw_line) => {
                        match apply_local_repl_command(parse_repl_command(&raw_line), &mut tui_state)
                        {
                            ActorNextStep::NoOp => {}
                            ActorNextStep::PushSnapshot => push_snap(&tui_state),
                            ActorNextStep::Exit => {
                                let _ = event_tx.send_blocking(WorkerToUiEvent::ExitRequested);
                                break;
                            }
                            ActorNextStep::ResetWorker => {
                                if let Err(err) = reset_interactive_sql_session(
                                    &mut driver,
                                    &mut worker,
                                    &mut tui_state,
                                    &mut needs_session_reset,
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
                                    &mut driver,
                                    &mut worker,
                                    &mut tui_state,
                                    &mut needs_session_reset,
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
        event_rx,
        cancel_requested,
        initial_state,
        join_handle: Some(join_handle),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_actor_task_turn(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    tui_state: &mut TwoPaneTuiState,
    needs_session_reset: &mut bool,
    task_prompt: &str,
    max_turns: usize,
    canned_ask_reply: Option<&str>,
    cancel_worker: &AtomicBool,
    event_tx: &SmolSender<WorkerToUiEvent>,
    push_snap: &impl Fn(&TwoPaneTuiState),
) {
    cancel_worker.store(false, Ordering::SeqCst);
    tui_state.is_streaming = true;
    push_snap(tui_state);

    let db_ver_before = driver.db_version();
    let latest_snap = std::cell::RefCell::new(tui_state.clone());
    let ctx_hint = build_ask_context_hint(driver, tui_state);
    let mut events = Vec::new();

    let res = run_live_worker_turn_sequence_streaming_cancellable_into(
        driver,
        worker,
        task_prompt,
        max_turns,
        *needs_session_reset,
        Some(cancel_worker),
        Some(tui_state),
        &mut events,
        |q| {
            let ask_mode = latest_snap.borrow().ask_interaction_mode(q);
            await_ui_ask_reply(
                q,
                ask_mode,
                canned_ask_reply,
                ctx_hint.clone(),
                event_tx,
                cancel_worker,
            )
        },
        |state| {
            let mut streaming_clone = state.clone();
            streaming_clone.is_streaming = true;
            *latest_snap.borrow_mut() = streaming_clone.clone();
            push_snap(&streaming_clone);
        },
    );

    tui_state.is_streaming = false;
    let was_cancelled = res
        .as_ref()
        .err()
        .and_then(|e| e.downcast_ref::<SessionRunError>())
        .is_some_and(|se| matches!(se, SessionRunError::Cancelled { .. }))
        || cancel_worker.load(Ordering::SeqCst);

    if was_cancelled {
        let _ = worker.reset_session();
        *needs_session_reset = true;
        tui_state.rollback_streaming_turn();
        if let Ok(fresh_schema) = driver.inspect_schema() {
            tui_state.tables = fresh_schema;
        }
        tui_state.interactions.push(InteractionItem::HarnessNote {
            title: "Turn Cancelled".to_string(),
            detail: "Interrupted active turn and reset worker KV.".to_string(),
        });
    } else {
        if driver.db_version() != db_ver_before {
            if let Ok(fresh_schema) = driver.inspect_schema() {
                tui_state.tables = fresh_schema;
            }
        }
        *needs_session_reset = false;
        if let Err(ref err) = res {
            let _ = worker.reset_session();
            *needs_session_reset = true;
            tui_state.rollback_streaming_turn();
            let (title, detail) = format_surfaced_error_note(err);
            tui_state
                .interactions
                .push(InteractionItem::HarnessNote { title, detail });
        }
        if !events.is_empty() {
            let formatted = format!(
                "❯ {}\n{}",
                task_prompt.trim(),
                format_human_readable_session_events(&events)
            );
            let _ = event_tx.send_blocking(WorkerToUiEvent::InlineTurnCompleted(formatted));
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
