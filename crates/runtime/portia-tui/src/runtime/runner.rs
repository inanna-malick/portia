//! Public prompt-blind (`∀prompt`) OODA session entry points delegating to
//! [`super::engine`] and [`portia_runtime::EpisodeMachine`].

use super::engine::run_epistemic_env_turn_sequence_with_hooks;
use crate::state::TwoPaneTuiState;
use anyhow::Result;
use portia_core::Mode;
use portia_runtime::{
    AskWidgetKind, EpisodeObservation, SessionSummaryReceipt, StdioQwenWorkerClient,
    WarmKvSessionState,
};
use portia_sql::{DriverObservation, LiveSqlSessionDriver};
use std::sync::atomic::AtomicBool;

pub use portia_runtime::CachedTurnGrammar;

fn sync_sql_driver_to_tui_open(driver: &LiveSqlSessionDriver, tui: &mut TwoPaneTuiState) {
    tui.write_policy = driver.write_policy();
    if tui.session_preview_rows.is_empty() && !driver.session_last_read_rows().is_empty() {
        tui.session_preview_rows = driver.session_last_read_rows().to_vec();
    }
}

fn sync_sql_driver_to_tui_turn(
    driver: &LiveSqlSessionDriver,
    mode: Mode,
    obs: &DriverObservation,
    tui: &mut TwoPaneTuiState,
) {
    if mode == Mode::Read && obs.ok && !obs.rows.is_empty() {
        tui.session_preview_rows = driver.session_last_read_rows().to_vec();
    }
    if mode == Mode::Write && EpisodeObservation::write_committed(obs) {
        if let Ok(fresh_tables) = driver.inspect_schema() {
            tui.tables = fresh_tables;
        }
    }
}

pub use portia_rpc::session_driver::{summarize_cli_session_outcome, SessionEvent};

/// Unified interactive session `/reset` helper shared across REPL and TUI actors.
///
/// Clears model KV context and candidate read/probe session state while preserving committed
/// database state and [`portia_sql::SessionDbWriteLedger`] verification obligations.
pub fn reset_interactive_sql_session(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    tui_state: &mut TwoPaneTuiState,
    kv: &mut WarmKvSessionState,
) -> Result<()> {
    tui_state.reset_conversation_context();
    driver.clear_session_candidate_rows();
    kv.invalidate(worker)?;
    if let Ok(fresh_tables) = driver.inspect_schema() {
        tui_state.tables = fresh_tables;
    }
    Ok(())
}

/// Run a complete multi-turn session while optionally populating a [`TwoPaneTuiState`].
pub fn run_live_worker_session_with_tui(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    tui_state: Option<&mut TwoPaneTuiState>,
    ask_callback: impl FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
) -> Result<Vec<SessionEvent>> {
    let mut transcript_events = Vec::new();
    run_live_worker_turn_sequence_into(
        driver,
        worker,
        user_prompt,
        max_turns,
        &mut WarmKvSessionState::default(),
        tui_state,
        &mut transcript_events,
        ask_callback,
    )?;
    Ok(transcript_events)
}

/// Run a multi-turn sequence for `user_prompt` against [`StdioQwenWorkerClient`] and [`LiveSqlSessionDriver`].
#[allow(clippy::too_many_arguments)]
pub fn run_live_worker_turn_sequence_into(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    kv: &mut WarmKvSessionState,
    tui_state: Option<&mut TwoPaneTuiState>,
    transcript_events: &mut Vec<SessionEvent>,
    mut ask_callback: impl FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
) -> Result<SessionSummaryReceipt> {
    run_live_worker_turn_sequence_with_widget_cancellable_into(
        driver,
        worker,
        user_prompt,
        max_turns,
        kv,
        None,
        tui_state,
        transcript_events,
        |_, payload| ask_callback(payload),
        |_| {},
    )
}

/// Cancel-aware SQL turn sequence runner passing the exact [`AskWidgetKind`] witness on suspension.
#[allow(clippy::too_many_arguments)]
pub fn run_live_worker_turn_sequence_with_widget_cancellable_into(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    kv: &mut WarmKvSessionState,
    cancel_requested: Option<&AtomicBool>,
    mut tui_state: Option<&mut TwoPaneTuiState>,
    transcript_events: &mut Vec<SessionEvent>,
    ask_callback: impl FnMut(AskWidgetKind, &str) -> Result<portia_core::SessionInterruptReply>,
    on_tui_frame: impl FnMut(&TwoPaneTuiState),
) -> Result<SessionSummaryReceipt> {
    if let Some(tui) = tui_state.as_deref_mut() {
        sync_sql_driver_to_tui_open(driver, tui);
    }
    run_epistemic_env_turn_sequence_with_hooks(
        driver,
        worker,
        user_prompt,
        max_turns,
        kv,
        cancel_requested,
        tui_state,
        transcript_events,
        ask_callback,
        on_tui_frame,
        sync_sql_driver_to_tui_turn,
    )
}
