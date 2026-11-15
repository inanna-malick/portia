//! Message types, actor handle, and local slash-command handlers (`/x`, `/rows`, `/export`,
//! `/status`, `/help`, `/trace`, `/tokens`) for [`super::session_actor::spawn_session_actor`].

use super::export_data::{export_observation_to_path, parse_row_display_limit_arg};
use super::repl_command::ReplCommand;
use super::{InteractionItem, SidebarMode, TwoPaneTuiState};
use portia_sql::AskInteractionMode;
use smol::channel::{Receiver as SmolReceiver, Sender as SmolSender};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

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
    pub(super) join_handle: Option<std::thread::JoinHandle<()>>,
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

pub(super) fn format_status_detail(state: &TwoPaneTuiState) -> String {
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

/// Dispatches non-worker local [`ReplCommand`] variants, returning `Some(action)` when the caller
/// must either exit, reset worker KV, or run a live task prompt.
pub(super) enum ActorNextStep {
    NoOp,
    PushSnapshot,
    Exit,
    ResetWorker,
    RunTask(String),
}

pub(super) fn apply_local_repl_command(
    cmd: ReplCommand,
    tui_state: &mut TwoPaneTuiState,
) -> ActorNextStep {
    match cmd {
        ReplCommand::Empty => ActorNextStep::NoOp,
        ReplCommand::Quit => ActorNextStep::Exit,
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
            ActorNextStep::PushSnapshot
        }
        ReplCommand::Status => {
            tui_state.interactions.push(InteractionItem::HarnessNote {
                title: format!("Session Status · {}", tui_state.model_scale_spec().scale_badge),
                detail: format_status_detail(tui_state),
            });
            ActorNextStep::PushSnapshot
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
                detail: "Applies immediately to all SQL result observations.".to_string(),
            });
            ActorNextStep::PushSnapshot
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
            ActorNextStep::PushSnapshot
        }
        ReplCommand::ExportResults(path) => {
            let note = match tui_state.latest_tabular_observation() {
                Some(obs) => match export_observation_to_path(obs, &path) {
                    Ok((fmt, n_rows, n_cols)) => InteractionItem::HarnessNote {
                        title: format!("Exported {} ({n_rows} rows × {n_cols} cols)", fmt.label()),
                        detail: format!("Wrote {}", path.display()),
                    },
                    Err(err) => InteractionItem::HarnessNote {
                        title: "Export Failed".to_string(),
                        detail: err.to_string(),
                    },
                },
                None => InteractionItem::HarnessNote {
                    title: "Nothing to Export".to_string(),
                    detail: "No SQL result rows available in the session yet.".to_string(),
                },
            };
            tui_state.interactions.push(note);
            ActorNextStep::PushSnapshot
        }
        ReplCommand::DebugSidebar => {
            tui_state.toggle_raw_token_trace();
            ActorNextStep::PushSnapshot
        }
        ReplCommand::Tokens => {
            tui_state.show_inline_token_ids = !tui_state.show_inline_token_ids;
            ActorNextStep::PushSnapshot
        }
        ReplCommand::TuiSnapshot => ActorNextStep::PushSnapshot,
        ReplCommand::Reset => ActorNextStep::ResetWorker,
        ReplCommand::TaskPrompt(prompt) => ActorNextStep::RunTask(prompt),
    }
}
