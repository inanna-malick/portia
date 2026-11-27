//! Session actor messages, cancellation, and the operator's local display commands.

use crate::state::{InteractionItem, TuiSessionSnapshot, TwoPaneTuiState};
use crate::transcript::export::{export_observation_to_path, parse_row_display_limit_arg};
use portia_core::SessionInterruptReply;
use portia_rpc::ReplCommand;
use portia_sql::AskInteractionMode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::{mpsc, watch};

/// Shared atomic + `tokio::sync::watch` cancellation token bridging synchronous token-boundary
/// checks (`EpisodeMachine` / `LiveSqlSessionDriver`) with zero-polling `tokio::select!` wakeups.
#[derive(Clone)]
pub struct TurnCancelSignal {
    flag: Arc<AtomicBool>,
    notify_tx: watch::Sender<u64>,
}

impl Default for TurnCancelSignal {
    fn default() -> Self {
        let (notify_tx, _rx) = watch::channel(0u64);
        Self {
            flag: Arc::new(AtomicBool::new(false)),
            notify_tx,
        }
    }
}

impl TurnCancelSignal {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the atomic cancel flag and wake all async `tokio::select!` subscribers immediately.
    pub fn trigger(&self) {
        self.flag.store(true, Ordering::SeqCst);
        self.notify_tx.send_modify(|seq| *seq = seq.wrapping_add(1));
    }

    /// Clear the atomic cancel flag prior to starting a fresh turn.
    pub fn reset(&self) {
        self.flag.store(false, Ordering::SeqCst);
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    #[must_use]
    pub fn atomic_flag(&self) -> &Arc<AtomicBool> {
        &self.flag
    }

    #[must_use]
    pub fn subscribe(&self) -> watch::Receiver<u64> {
        self.notify_tx.subscribe()
    }
}

/// Commands sent non-blockingly from the `iocraft` UI thread to the background worker thread.
pub enum UiToWorkerMsg {
    SubmitInput(String),
    Shutdown,
}

/// Events streamed asynchronously from the background worker thread to the `iocraft` UI.
pub enum WorkerToUiEvent {
    StateSnapshot(Box<TuiSessionSnapshot>),
    AskRequested {
        question: String,
        ask_mode: AskInteractionMode,
        reply_tx: mpsc::Sender<Option<SessionInterruptReply>>,
    },
    InlineTurnCompleted(String),
    ExitRequested,
}

/// Keep the last frame before the next control event. The saved control event starts the next receive.
pub(crate) async fn next_ui_event(
    rx: &mut mpsc::UnboundedReceiver<WorkerToUiEvent>,
    pending: &mut Option<WorkerToUiEvent>,
) -> Option<WorkerToUiEvent> {
    let mut event = match pending.take() {
        Some(event) => event,
        None => rx.recv().await?,
    };
    if matches!(event, WorkerToUiEvent::StateSnapshot(_)) {
        while let Ok(next) = rx.try_recv() {
            if matches!(next, WorkerToUiEvent::StateSnapshot(_)) {
                event = next;
            } else {
                *pending = Some(next);
                break;
            }
        }
    }
    Some(event)
}

/// Handle held by `PortiaTuiApp` (and unit tests) to drive and observe the background session actor.
pub struct SessionActorHandle {
    pub cmd_tx: mpsc::UnboundedSender<UiToWorkerMsg>,
    pub event_rx: Option<mpsc::UnboundedReceiver<WorkerToUiEvent>>,
    pub cancel: TurnCancelSignal,
    pub initial_state: TwoPaneTuiState,
    pub(super) join_handle: Option<std::thread::JoinHandle<()>>,
}

impl SessionActorHandle {
    /// Take ownership of the single-consumer UI event receiver (`PortiaTuiApp` mount).
    pub fn take_event_rx(&mut self) -> Option<mpsc::UnboundedReceiver<WorkerToUiEvent>> {
        self.event_rx.take()
    }

    /// Request immediate token-boundary and ask-breakpoint cancellation (`Esc` / `Ctrl+C`).
    pub fn cancel_in_flight_turn(&self) {
        self.cancel.trigger();
    }

    /// Shut down the background worker thread cleanly.
    pub fn shutdown(&mut self) {
        self.cancel.trigger();
        let _ = self.cmd_tx.send(UiToWorkerMsg::Shutdown);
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

impl TwoPaneTuiState {
    /// Apply a display command to the operator's view and return its immediate feedback.
    pub fn apply_display_command(&mut self, command: &ReplCommand) -> Option<&str> {
        let feedback = match command {
            ReplCommand::ToggleExpandedDisplay => {
                self.expanded_display = !self.expanded_display;
                format!(
                    "Expanded display: {}",
                    if self.expanded_display { "on" } else { "off" }
                )
            }
            ReplCommand::SetRowLimit(raw) => match parse_row_display_limit_arg(raw) {
                Ok(limit) => {
                    self.row_display_limit = limit;
                    format!(
                        "Row display limit: {}",
                        limit.map_or_else(|| "all".to_string(), |n| n.to_string())
                    )
                }
                Err(err) => format!("Invalid /rows argument: {err}"),
            },
            ReplCommand::DebugSidebar => {
                self.toggle_raw_token_trace();
                format!(
                    "Raw token trace: {}",
                    if self.sidebar_mode.is_visible() {
                        "on"
                    } else {
                        "off"
                    }
                )
            }
            ReplCommand::Tokens => {
                self.show_inline_token_ids = !self.show_inline_token_ids;
                format!(
                    "Inline token IDs: {}",
                    if self.show_inline_token_ids {
                        "on"
                    } else {
                        "off"
                    }
                )
            }
            ReplCommand::Status => format_status_detail(self),
            _ => {
                self.display_feedback = None;
                return None;
            }
        };
        self.display_feedback = Some(feedback);
        self.display_feedback.as_deref()
    }
}

fn format_status_detail(state: &TwoPaneTuiState) -> String {
    let spec = state.model_scale_spec();
    let row_cap = match state.row_display_limit {
        Some(n) => format!("{n}"),
        None => "all".to_string(),
    };
    format!(
        "Model: {} ({} · {}) | Orient: {} · Payload: {} | Cartridge: {} | DB: {} ({} tables, read_only={}, yolo={}) | Display: expanded={}, rows={} | Context: {} tok, {} swaps",
        spec.canonical_family,
        spec.scale_badge,
        spec.format_architecture_summary(),
        spec.format_orient_slots(),
        spec.format_payload_slots(),
        state.cartridge_label,
        state.db_path,
        state.tables.len(),
        state.is_read_only(),
        state.is_yolo(),
        state.expanded_display,
        row_cap,
        state.total_context_tokens,
        state.cartridge_switch_count
    )
}

/// Actions requiring the session actor.
pub(super) enum ActorNextStep {
    NoOp,
    PushSnapshot,
    Exit,
    ResetWorker,
    RunTask(String),
}

pub(super) fn apply_session_command(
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
        ReplCommand::DebugSidebar
        | ReplCommand::Tokens
        | ReplCommand::ToggleExpandedDisplay
        | ReplCommand::SetRowLimit(_)
        | ReplCommand::Status => ActorNextStep::NoOp,
        ReplCommand::TuiSnapshot => ActorNextStep::PushSnapshot,
        ReplCommand::Reset => ActorNextStep::ResetWorker,
        ReplCommand::TaskPrompt(prompt) => ActorNextStep::RunTask(prompt),
    }
}
