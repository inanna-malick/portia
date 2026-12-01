//! `tokio`-synchronized background SQLite + Qwen session actor, local slash-command dispatch,
//! and prompt-blind (`∀prompt`) OODA coroutine runners.

pub mod actor;
pub mod commands;
mod engine;
pub mod runner;

pub use actor::spawn_session_actor;
pub(crate) use commands::next_ui_event;
pub use commands::{
    SessionActorHandle, TurnCancelSignal, UiToWorkerMsg, WorkerToUiEvent,
};
pub use runner::{
    reset_interactive_sql_session, run_live_worker_session_with_tui, run_live_worker_turn_sequence_into,
    run_live_worker_turn_sequence_with_widget_cancellable_into, summarize_cli_session_outcome,
    CachedTurnGrammar, SessionEvent,
};
