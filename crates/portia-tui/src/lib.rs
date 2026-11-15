//! Clean-Sheet `iocraft 0.9.5` Multi-Scale Agent Harness Terminal UI (`TUI`) for `Portia`:
//! - **Declarative Flexbox + Unicode Layout ([`app`])**: Native `iocraft` `View` + `ScrollView` +
//!   `MixedText` + `Button` component tree supporting both `.fullscreen()`
//!   split-drawer mode and `--inline` native terminal scrollback mode.
//! - **Decoupled Background Worker & SQLite Actor ([`session_actor`])**: Runs stdio Qwen inference
//!   and `sqlx` autocommitted writes on a dedicated OS thread with atomic token-boundary
//!   `Esc` / `Ctrl+C` cancellation and automatic post-write schema refresh.
//! - **Practical Result Inspection ([`result_table_view`], [`export_data`])**: Aligned Unicode box
//!   grids, `psql`-style `/x` expanded vertical record cards (`─[ RECORD k ]─`), `/rows <N|all>`,
//!   and `/export <path.csv|path.json>`.
//! - **Multi-Scale `Qwen3.5` Geometry ([`model_scale`], [`drawer_view`], [`trace_drawer`])**:
//!   `0.8B-Base`, `2B-Base`, `4B-Base`, `9B-Base`, and `27B` header badges and `RawTokenTrace`
//!   (`Ctrl+T` / `/trace`).

pub mod app;
mod ask_session;
pub mod drawer_view;
pub mod export_data;
pub mod history;
mod key_dispatch;
pub mod model_scale;
mod prose_cards;
pub mod repl_command;
mod result_cards;
pub mod result_table_view;
pub mod session_actor;
mod session_commands;
mod session_engine;
pub mod session_runner;
pub mod snapshot;
pub mod sql_highlight;
pub mod state;
mod state_ask;
mod state_recording;
pub mod confirm_dock;
pub mod theme_chrome;
pub mod tokens;
pub mod trace_drawer;
mod trace_epochs;
mod transcript_ooda;
pub mod transcript_view;
mod transcript_workspace;
mod viewport;
mod workspace_view;

#[cfg(test)]
mod tests_harness_actor;
#[cfg(test)]
mod tests_harness_ui;
#[cfg(test)]
mod tests_multiscale;
#[cfg(test)]
mod tests_render;
#[cfg(test)]
mod tests_streaming;
#[cfg(test)]
mod tests_streaming_spans;
#[cfg(test)]
mod tests_wrapping;

pub use app::{
    compute_pane_column_widths, run_iocraft_tui_session, PortiaTuiApp, PortiaTuiAppProps,
    PortiaWorkspaceSnapshot, PortiaWorkspaceSnapshotProps,
};
pub use drawer_view::{build_right_drawer_lines, RightDrawerPane};
pub use export_data::{
    export_observation_to_path, format_observation_csv, format_observation_json,
    parse_row_display_limit_arg, ExportFormat,
};
pub use history::{delete_prev_word, delete_to_line_start, ComposerBuffer, PromptHistory};
pub use model_scale::{
    format_cartridge_bank_badge, format_cartridge_bank_badge_for_scale, TuiModelScaleSpec,
};
pub use repl_command::{
    format_human_readable_session_events, parse_repl_command, ReplCommand,
};
pub use session_actor::{
    spawn_session_actor, SessionActorHandle, UiLocalMutation, UiToWorkerMsg, WorkerToUiEvent,
};
pub use session_runner::{
    reset_interactive_sql_session, run_epistemic_env_turn_sequence_streaming_cancellable_into,
    run_epistemic_env_turn_sequence_streaming_into, run_live_worker_session,
    run_live_worker_session_into, run_live_worker_session_with_tui, run_live_worker_turn_sequence,
    run_live_worker_turn_sequence_into, run_live_worker_turn_sequence_streaming_cancellable_into,
    run_live_worker_turn_sequence_streaming_into,
    run_live_worker_turn_sequence_with_widget_cancellable_into, summarize_cli_session_outcome,
    CachedTurnGrammar, SessionEvent,
};
pub use snapshot::{
    detect_terminal_size, format_surfaced_error_ansi, format_surfaced_error_note,
    render_two_pane_tui_frame,
};
pub use state::{AnnotatedContextSpan, ContextSpanKind, InteractionItem, TwoPaneTuiState};
pub use tokens::{
    annotate_raw_text_with_control_tokens, extract_control_token_badges, ControlTokenBadge,
    ControlTokenRole,
};
pub use trace_drawer::{
    build_right_context_window_lines, coalesce_cartridge_epochs,
    coalesce_cartridge_epochs_for_scale, summarize_loaded_cartridge_rack, CartridgeEpoch,
    LoadedCartridgeBankCard,
};
pub use transcript_view::{build_left_interaction_lines, LeftTranscriptPane, TranscriptLine};
pub use viewport::{PaneScrollViewport, PenScheduleVerification, SidebarMode};
