//! Public prompt-blind (`∀prompt`) OODA session entry points delegating to
//! [`super::engine`] and [`portia_runtime::EpisodeMachine`].

use super::engine::{
    run_epistemic_env_turn_sequence_with_hooks,
    run_epistemic_env_turn_sequence_with_policy_and_hooks,
};
use crate::state::TwoPaneTuiState;
use anyhow::Result;
use portia_core::Mode;
use portia_runtime::{
    summarize_session_outcome, AskWidgetKind, EpisodeObservation, EpistemicDomainEnv,
    RunCompletionState, SessionResetPolicy, SessionSummaryReceipt, StdioQwenWorkerClient,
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

/// Unified interactive session `/reset` helper shared across REPL and TUI actors.
///
/// Clears model KV context and candidate read/probe session state while preserving committed
/// database state and [`portia_sql::SessionDbWriteLedger`] verification obligations.
pub fn reset_interactive_sql_session(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    tui_state: &mut TwoPaneTuiState,
    needs_session_reset: &mut bool,
    kv_has_tool_obs: &mut bool,
) -> Result<()> {
    *needs_session_reset = true;
    tui_state.reset_conversation_context();
    driver.clear_session_candidate_rows();
    worker.reset_session()?;
    *kv_has_tool_obs = false;
    if let Ok(fresh_tables) = driver.inspect_schema() {
        tui_state.tables = fresh_tables;
    }
    Ok(())
}

/// Run a complete multi-turn session connecting [`StdioQwenWorkerClient`] and [`LiveSqlSessionDriver`].
pub fn run_live_worker_session(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    ask_callback: impl FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
) -> Result<Vec<SessionEvent>> {
    run_live_worker_session_with_tui(driver, worker, user_prompt, max_turns, None, ask_callback)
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
    run_live_worker_session_into(
        driver,
        worker,
        user_prompt,
        max_turns,
        tui_state,
        &mut transcript_events,
        ask_callback,
    )?;
    Ok(transcript_events)
}

/// Run a multi-turn session appending each completed turn to `transcript_events` immediately.
pub fn run_live_worker_session_into(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    tui_state: Option<&mut TwoPaneTuiState>,
    transcript_events: &mut Vec<SessionEvent>,
    ask_callback: impl FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
) -> Result<SessionSummaryReceipt> {
    run_live_worker_turn_sequence_into(
        driver,
        worker,
        user_prompt,
        max_turns,
        true,
        &mut false,
        tui_state,
        transcript_events,
        ask_callback,
    )
}

/// Run a multi-turn sequence for `user_prompt` returning the collected [`SessionEvent`] vector.
#[allow(clippy::too_many_arguments)]
pub fn run_live_worker_turn_sequence(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    reset_model_session: bool,
    kv_has_tool_obs: &mut bool,
    tui_state: Option<&mut TwoPaneTuiState>,
    ask_callback: impl FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
) -> Result<Vec<SessionEvent>> {
    let mut transcript_events = Vec::new();
    run_live_worker_turn_sequence_into(
        driver,
        worker,
        user_prompt,
        max_turns,
        reset_model_session,
        kv_has_tool_obs,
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
    reset_model_session: bool,
    kv_has_tool_obs: &mut bool,
    tui_state: Option<&mut TwoPaneTuiState>,
    transcript_events: &mut Vec<SessionEvent>,
    ask_callback: impl FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
) -> Result<SessionSummaryReceipt> {
    run_live_worker_turn_sequence_streaming_into(
        driver,
        worker,
        user_prompt,
        max_turns,
        reset_model_session,
        kv_has_tool_obs,
        tui_state,
        transcript_events,
        ask_callback,
        |_| {},
    )
}

/// Run a multi-turn sequence for `user_prompt` while invoking `on_tui_frame` on every prefill,
/// stepped token, and database observation.
#[allow(clippy::too_many_arguments)]
pub fn run_live_worker_turn_sequence_streaming_into(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    reset_model_session: bool,
    kv_has_tool_obs: &mut bool,
    tui_state: Option<&mut TwoPaneTuiState>,
    transcript_events: &mut Vec<SessionEvent>,
    ask_callback: impl FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
    on_tui_frame: impl FnMut(&TwoPaneTuiState),
) -> Result<SessionSummaryReceipt> {
    run_live_worker_turn_sequence_streaming_cancellable_into(
        driver,
        worker,
        user_prompt,
        max_turns,
        reset_model_session,
        kv_has_tool_obs,
        None,
        tui_state,
        transcript_events,
        ask_callback,
        on_tui_frame,
    )
}

/// Cancel-aware SQL turn sequence runner synchronizing [`LiveSqlSessionDriver`] metadata to [`TwoPaneTuiState`].
#[allow(clippy::too_many_arguments)]
pub fn run_live_worker_turn_sequence_streaming_cancellable_into(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    reset_model_session: bool,
    kv_has_tool_obs: &mut bool,
    cancel_requested: Option<&AtomicBool>,
    tui_state: Option<&mut TwoPaneTuiState>,
    transcript_events: &mut Vec<SessionEvent>,
    mut ask_callback: impl FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
    on_tui_frame: impl FnMut(&TwoPaneTuiState),
) -> Result<SessionSummaryReceipt> {
    run_live_worker_turn_sequence_with_widget_cancellable_into(
        driver,
        worker,
        user_prompt,
        max_turns,
        reset_model_session,
        kv_has_tool_obs,
        cancel_requested,
        tui_state,
        transcript_events,
        |_widget, q| ask_callback(q),
        on_tui_frame,
    )
}

/// Cancel-aware SQL turn sequence runner passing the exact [`AskWidgetKind`] witness on suspension.
#[allow(clippy::too_many_arguments)]
pub fn run_live_worker_turn_sequence_with_widget_cancellable_into(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    reset_model_session: bool,
    kv_has_tool_obs: &mut bool,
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
        reset_model_session,
        kv_has_tool_obs,
        cancel_requested,
        tui_state,
        transcript_events,
        ask_callback,
        on_tui_frame,
        sync_sql_driver_to_tui_turn,
    )
}

/// Cancel-aware SQL turn sequence runner accepting an explicit [`SessionResetPolicy`]
/// (`ResetModelAndEnvSession` vs. `ResetKvPreserveDbSession` vs. `PreserveWarmSessionKv`).
#[allow(clippy::too_many_arguments)]
pub fn run_live_worker_turn_sequence_with_reset_policy_into(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    reset_policy: SessionResetPolicy,
    kv_has_tool_obs: &mut bool,
    cancel_requested: Option<&AtomicBool>,
    mut tui_state: Option<&mut TwoPaneTuiState>,
    transcript_events: &mut Vec<SessionEvent>,
    ask_callback: impl FnMut(AskWidgetKind, &str) -> Result<portia_core::SessionInterruptReply>,
    on_tui_frame: impl FnMut(&TwoPaneTuiState),
) -> Result<SessionSummaryReceipt> {
    if let Some(tui) = tui_state.as_deref_mut() {
        sync_sql_driver_to_tui_open(driver, tui);
    }
    run_epistemic_env_turn_sequence_with_policy_and_hooks(
        driver,
        worker,
        user_prompt,
        max_turns,
        reset_policy,
        kv_has_tool_obs,
        cancel_requested,
        tui_state,
        transcript_events,
        ask_callback,
        on_tui_frame,
        sync_sql_driver_to_tui_turn,
    )
}

/// Generic prompt-blind (`∀prompt`) OODA coroutine loop driving any [`EpistemicDomainEnv`]
/// producing [`DriverObservation`]s via [`portia_runtime::EpisodeMachine`].
#[allow(clippy::too_many_arguments)]
pub fn run_epistemic_env_turn_sequence_streaming_into<E>(
    env: &mut E,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    reset_model_session: bool,
    kv_has_tool_obs: &mut bool,
    tui_state: Option<&mut TwoPaneTuiState>,
    transcript_events: &mut Vec<SessionEvent>,
    ask_callback: impl FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
    on_tui_frame: impl FnMut(&TwoPaneTuiState),
) -> Result<SessionSummaryReceipt>
where
    E: EpistemicDomainEnv<Observation = DriverObservation> + ?Sized,
{
    run_epistemic_env_turn_sequence_streaming_cancellable_into(
        env,
        worker,
        user_prompt,
        max_turns,
        reset_model_session,
        kv_has_tool_obs,
        None,
        tui_state,
        transcript_events,
        ask_callback,
        on_tui_frame,
    )
}

/// Cancel-aware generic prompt-blind (`∀prompt`) OODA coroutine loop driving [`portia_runtime::EpisodeMachine`].
#[allow(clippy::too_many_arguments)]
pub fn run_epistemic_env_turn_sequence_streaming_cancellable_into<E>(
    env: &mut E,
    worker: &mut StdioQwenWorkerClient,
    user_prompt: &str,
    max_turns: usize,
    reset_model_session: bool,
    kv_has_tool_obs: &mut bool,
    cancel_requested: Option<&AtomicBool>,
    tui_state: Option<&mut TwoPaneTuiState>,
    transcript_events: &mut Vec<SessionEvent>,
    mut ask_callback: impl FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
    on_tui_frame: impl FnMut(&TwoPaneTuiState),
) -> Result<SessionSummaryReceipt>
where
    E: EpistemicDomainEnv<Observation = DriverObservation> + ?Sized,
{
    run_epistemic_env_turn_sequence_with_hooks(
        env,
        worker,
        user_prompt,
        max_turns,
        reset_model_session,
        kv_has_tool_obs,
        cancel_requested,
        tui_state,
        transcript_events,
        |_widget, q| ask_callback(q),
        on_tui_frame,
        |_, _, _, _| {},
    )
}
