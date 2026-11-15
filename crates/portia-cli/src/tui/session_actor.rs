//! Dedicated background worker & SQLite session actor decoupling the `iocraft` UI event loop
//! from blocking stdio inference and SQLite writes, with atomic token-boundary cancellation,
//! auto-refreshed schemas after `Mode::Write`, `/x`, `/rows`, and `/export`.

use super::export_data::{export_observation_to_path, parse_row_display_limit_arg};
use super::snapshot::format_surfaced_error_note;
use super::{InteractionItem, SidebarMode, TwoPaneTuiState};
use crate::worker::{
    reset_interactive_sql_session, run_live_worker_turn_sequence_streaming_cancellable_into,
    SessionRunError, StdioQwenWorkerClient,
};
use crate::{
    format_human_readable_session_events, parse_ask_user_reply_for_kind, parse_repl_command,
    AskInteractionMode, AskPromptKind, LiveSqlSessionDriver, ReplCommand,
};
use anyhow::bail;
use smol::channel::{self, Receiver as SmolReceiver, Sender as SmolSender, TryRecvError};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Instant UI-side toggle synchronized to the actor's canonical [`TwoPaneTuiState`].
#[derive(Debug, Clone, Copy)]
pub enum UiLocalMutation {
    SetSidebarMode(SidebarMode),
    ToggleRawTokenTrace,
    ToggleInlineTokens,
}

/// Commands sent non-blockingly from the `iocraft` UI thread to the background worker thread.
pub enum UiToWorkerMsg {
    SubmitInput(String),
    UiMutation(UiLocalMutation),
    Shutdown,
}

/// Events streamed asynchronously from the background worker thread to the `iocraft` UI.
pub enum WorkerToUiEvent {
    StateSnapshot(Box<TwoPaneTuiState>),
    AskRequested {
        question: String,
        ask_mode: AskInteractionMode,
        context_hint: Option<String>,
        reply_tx: SmolSender<Option<String>>,
    },
    InlineTurnCompleted(String),
    ExitRequested,
}

/// Handle held by `PortiaTuiApp` (and unit tests) to drive and observe the background session actor.
pub struct SessionActorHandle {
    pub cmd_tx: SmolSender<UiToWorkerMsg>,
    pub event_rx: SmolReceiver<WorkerToUiEvent>,
    pub cancel_requested: Arc<AtomicBool>,
    pub initial_state: TwoPaneTuiState,
    join_handle: Option<std::thread::JoinHandle<()>>,
}

impl SessionActorHandle {
    /// Request immediate token-boundary cancellation of any in-flight generation (`Esc` / `Ctrl+C`).
    pub fn cancel_in_flight_turn(&self) {
        self.cancel_requested.store(true, Ordering::SeqCst);
    }

    /// Shut down the background worker thread cleanly.
    pub fn shutdown(&mut self) {
        self.cancel_requested.store(true, Ordering::SeqCst);
        let _ = self.cmd_tx.send_blocking(UiToWorkerMsg::Shutdown);
        if let Some(jh) = self.join_handle.take() {
            let _ = jh.join();
        }
    }
}

impl Drop for SessionActorHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn format_status_detail(state: &TwoPaneTuiState) -> String {
    let spec = state.model_scale_spec();
    let row_cap = match state.row_display_limit {
        Some(n) => format!("{n}"),
        None => "all".to_string(),
    };
    format!(
        "Model: {} ({} · {}) | Cartridge: {} | DB: {} ({} tables, read_only={}) | Display: expanded={}, rows={} | Context: {} tok, {} swaps",
        spec.canonical_family,
        spec.scale_badge,
        spec.format_architecture_summary(),
        state.cartridge_label,
        state.db_path,
        state.tables.len(),
        state.read_only,
        state.expanded_display,
        row_cap,
        state.total_context_tokens,
        state.cartridge_switch_count
    )
}

fn build_ask_context_hint(
    driver: &LiveSqlSessionDriver,
    state: &TwoPaneTuiState,
) -> Option<String> {
    crate::driver::format_ask_context_hint(
        &state.steward_policy_columns,
        driver.session_last_read_rows(),
    )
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
                        let cmd = parse_repl_command(&raw_line);
                        match cmd {
                            ReplCommand::Empty => {}
                            ReplCommand::Quit => {
                                let _ = event_tx.send_blocking(WorkerToUiEvent::ExitRequested);
                                break;
                            }
                            ReplCommand::Help => {
                                tui_state.interactions.push(InteractionItem::HarnessNote {
                                    title: "Agent Harness Commands".to_string(),
                                    detail: concat!(
                                        "/x · toggle expanded vertical record cards (─[ RECORD 1 ]─) for wide tables\n",
                                        "/rows <N|all> · set visible result row cap (default 12)\n",
                                        "/export <path.csv|path.json> · export latest SQL result rows to disk\n",
                                        "/trace (/debug, Ctrl+T) · toggle Raw BPE & CartridgeBank Inspector\n",
                                        "/status · show active model/DB telemetry | /clear (/reset) · clear chat | /quit (Ctrl+D) · exit"
                                    )
                                    .to_string(),
                                });
                                push_snap(&tui_state);
                            }
                            ReplCommand::Status => {
                                tui_state.interactions.push(InteractionItem::HarnessNote {
                                    title: format!(
                                        "Session Status · {}",
                                        tui_state.model_scale_spec().scale_badge
                                    ),
                                    detail: format_status_detail(&tui_state),
                                });
                                push_snap(&tui_state);
                            }
                            ReplCommand::ToggleExpandedDisplay => {
                                tui_state.expanded_display = !tui_state.expanded_display;
                                let mode_lbl = if tui_state.expanded_display {
                                    "ON (psql vertical ─[ RECORD k ]─ cards; untruncated values)"
                                } else {
                                    "OFF (compact aligned Unicode box grid)"
                                };
                                tui_state.interactions.push(InteractionItem::HarnessNote {
                                    title: format!("Expanded Display (/x): {mode_lbl}"),
                                    detail: "Applies immediately to all SQL result observations."
                                        .to_string(),
                                });
                                push_snap(&tui_state);
                            }
                            ReplCommand::SetRowLimit(raw_arg) => {
                                match parse_row_display_limit_arg(&raw_arg) {
                                    Ok(limit) => {
                                        tui_state.row_display_limit = limit;
                                        let desc = match limit {
                                            Some(n) => format!("{n} rows per table"),
                                            None => "all rows (unlimited)".to_string(),
                                        };
                                        tui_state.interactions.push(InteractionItem::HarnessNote {
                                            title: format!("Row Display Limit -> {desc}"),
                                            detail: "Updated result table row cap.".to_string(),
                                        });
                                    }
                                    Err(err) => {
                                        tui_state.interactions.push(InteractionItem::HarnessNote {
                                            title: "Invalid /rows Argument".to_string(),
                                            detail: err.to_string(),
                                        });
                                    }
                                }
                                push_snap(&tui_state);
                            }
                            ReplCommand::ExportResults(path) => {
                                let note = match tui_state.latest_tabular_observation() {
                                    Some(obs) => match export_observation_to_path(obs, &path) {
                                        Ok((fmt, n_rows, n_cols)) => InteractionItem::HarnessNote {
                                            title: format!(
                                                "Exported {} ({n_rows} rows × {n_cols} cols)",
                                                fmt.label()
                                            ),
                                            detail: format!("Wrote {}", path.display()),
                                        },
                                        Err(err) => InteractionItem::HarnessNote {
                                            title: "Export Failed".to_string(),
                                            detail: err.to_string(),
                                        },
                                    },
                                    None => InteractionItem::HarnessNote {
                                        title: "Nothing to Export".to_string(),
                                        detail: "No SQL result rows available in the session yet."
                                            .to_string(),
                                    },
                                };
                                tui_state.interactions.push(note);
                                push_snap(&tui_state);
                            }
                            ReplCommand::DebugSidebar => {
                                tui_state.toggle_raw_token_trace();
                                push_snap(&tui_state);
                            }
                            ReplCommand::Tokens => {
                                tui_state.show_inline_token_ids = !tui_state.show_inline_token_ids;
                                push_snap(&tui_state);
                            }
                            ReplCommand::TuiSnapshot => {
                                push_snap(&tui_state);
                            }
                            ReplCommand::Reset => {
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
                            ReplCommand::TaskPrompt(task_prompt) => {
                                cancel_worker.store(false, Ordering::SeqCst);
                                tui_state.is_streaming = true;
                                push_snap(&tui_state);

                                let db_ver_before = driver.db_version();
                                let latest_snap = std::cell::RefCell::new(tui_state.clone());
                                let ctx_hint = build_ask_context_hint(&driver, &tui_state);
                                let mut events = Vec::new();

                                let res = run_live_worker_turn_sequence_streaming_cancellable_into(
                                    &mut driver,
                                    &mut worker,
                                    &task_prompt,
                                    max_turns,
                                    needs_session_reset,
                                    Some(cancel_worker.as_ref()),
                                    Some(&mut tui_state),
                                    &mut events,
                                    |q| {
                                        let snap = latest_snap.borrow().clone();
                                        let ask_mode = snap.ask_interaction_mode(q);
                                        let kind = match ask_mode {
                                            AskInteractionMode::StewardPermissionChoice {
                                                ..
                                            } => AskPromptKind::Permission,
                                            _ => AskPromptKind::Clarification,
                                        };
                                        if let Some(ref ans) = canned_ask_reply {
                                            let _ = parse_ask_user_reply_for_kind(kind, ans)
                                                .or_else(|_| {
                                                    parse_ask_user_reply_for_kind(
                                                        AskPromptKind::Clarification,
                                                        ans,
                                                    )
                                                })?;
                                            return Ok(ans.trim().to_string());
                                        }
                                        let (reply_tx, reply_rx) = channel::bounded::<Option<String>>(1);
                                        let _ = event_tx.send_blocking(
                                            WorkerToUiEvent::AskRequested {
                                                question: q.to_string(),
                                                ask_mode,
                                                context_hint: ctx_hint.clone(),
                                                reply_tx,
                                            },
                                        );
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
                                                    let _ = parse_ask_user_reply_for_kind(
                                                        kind, trimmed,
                                                    )
                                                    .or_else(|_| {
                                                        parse_ask_user_reply_for_kind(
                                                            AskPromptKind::Clarification,
                                                            trimmed,
                                                        )
                                                    })?;
                                                    return Ok(trimmed.to_string());
                                                }
                                                Ok(None) | Err(TryRecvError::Closed) => {
                                                    cancel_worker.store(true, Ordering::SeqCst);
                                                    return Err(SessionRunError::Cancelled {
                                                        tokens_generated: 0,
                                                        phase_at_cancel: "StewardAskCancelled"
                                                            .to_string(),
                                                    }
                                                    .into());
                                                }
                                                Err(TryRecvError::Empty) => {
                                                    std::thread::sleep(Duration::from_millis(15));
                                                }
                                            }
                                        }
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
                                    needs_session_reset = true;
                                    tui_state.rollback_streaming_turn();
                                    if let Ok(fresh_schema) = driver.inspect_schema() {
                                        tui_state.tables = fresh_schema;
                                    }
                                    tui_state.interactions.push(InteractionItem::HarnessNote {
                                        title: "Turn Cancelled".to_string(),
                                        detail: "Interrupted active turn and reset worker KV."
                                            .to_string(),
                                    });
                                } else {
                                    if driver.db_version() != db_ver_before {
                                        if let Ok(fresh_schema) = driver.inspect_schema() {
                                            tui_state.tables = fresh_schema;
                                        }
                                    }
                                    needs_session_reset = false;
                                    if let Err(ref err) = res {
                                        let _ = worker.reset_session();
                                        needs_session_reset = true;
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
                                        let _ = event_tx.send_blocking(
                                            WorkerToUiEvent::InlineTurnCompleted(formatted),
                                        );
                                    }
                                }

                                if let Ok(log_path) = std::env::var("PORTIA_SESSION_LOG") {
                                    let trimmed = log_path.trim();
                                    if !trimmed.is_empty() {
                                        let mut snap_copy = tui_state.clone();
                                        snap_copy.set_debug_sidebar(true);
                                        let _ = std::fs::write(
                                            trimmed,
                                            super::render_two_pane_tui_frame(
                                                &snap_copy, 180, 60, false,
                                            ),
                                        );
                                    }
                                }
                                push_snap(&tui_state);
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
