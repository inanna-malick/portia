//! Clean-Sheet `iocraft 0.9.5` Multi-Scale Agent Harness Terminal UI (`TUI`) for `Portia`:
//! - **Declarative Flexbox + Unicode Layout ([`app`])**: Native `iocraft` `View` + `ScrollView` +
//!   `MixedText` + `Button` component tree supporting both `.fullscreen()` split-drawer mode and
//!   `--inline` native terminal scrollback mode on `tokio`.
//! - **Decoupled Background Worker & SQLite Actor ([`runtime`])**: Runs stdio Qwen inference and
//!   `sqlx` autocommitted writes on a dedicated actor thread with `tokio::sync::{mpsc, watch}` +
//!   `tokio::select!` token-boundary and ask-breakpoint cancellation (`0` polling sleeps).
//! - **Practical Result Inspection ([`transcript`])**: `sqlparser`-highlighted SQL, aligned Unicode
//!   box grids, `psql`-style `/x` expanded vertical record cards (`─[ RECORD k ]─`), `/rows <N|all>`,
//!   and `/export <path.csv|path.json>`.
//! - **Multi-Scale `Qwen3.5` Geometry ([`state`], [`trace`])**: `0.8B-Base` .. `32B` header badges
//!   backed by [`portia_rpc::ModelScaleSpec`] and `RawTokenTrace` (`Ctrl+T` / `/trace`).

pub mod app;
pub mod runtime;
pub mod state;
pub mod trace;
pub mod transcript;

#[cfg(test)]
mod tests;

pub use app::{
    compute_pane_column_widths, confirm_status_badge, db_basename, detect_terminal_size,
    format_surfaced_error_ansi, format_surfaced_error_note, render_two_pane_tui_frame,
    run_iocraft_tui_session, PortiaTuiApp, PortiaTuiAppProps, PortiaWorkspaceSnapshot,
    PortiaWorkspaceSnapshotProps,
};
pub use portia_core::SessionWritePolicy;
pub use portia_rpc::{format_human_readable_session_events, parse_repl_command, ReplCommand};
pub use runtime::{
    reset_interactive_sql_session, run_epistemic_env_turn_sequence_streaming_cancellable_into,
    run_epistemic_env_turn_sequence_streaming_into, run_live_worker_session,
    run_live_worker_session_into, run_live_worker_session_with_tui, run_live_worker_turn_sequence,
    run_live_worker_turn_sequence_into, run_live_worker_turn_sequence_streaming_cancellable_into,
    run_live_worker_turn_sequence_streaming_into,
    run_live_worker_turn_sequence_with_widget_cancellable_into, spawn_session_actor,
    summarize_cli_session_outcome, CachedTurnGrammar, SessionActorHandle, SessionEvent,
    TurnCancelSignal, UiToWorkerMsg, WorkerToUiEvent,
};
pub use state::{
    delete_prev_word, delete_to_line_start, format_cartridge_bank_badge,
    format_cartridge_bank_badge_for_scale, is_grapheme_boundary, AnnotatedContextSpan,
    ComposerBuffer, ContextSpanKind, InteractionItem, PaneScrollViewport, PenScheduleVerification,
    PromptHistory, SidebarMode, TuiModelScaleSpec, TuiSessionSnapshot, TwoPaneTuiState,
};
pub use trace::{
    build_right_context_window_lines, build_right_drawer_lines, coalesce_cartridge_epochs,
    coalesce_cartridge_epochs_for_scale, extract_control_token_badges,
    summarize_loaded_cartridge_rack, CartridgeEpoch, ControlTokenBadge, ControlTokenRole,
    LoadedCartridgeBankCard, RightDrawerPane,
};
pub use transcript::{
    build_left_interaction_lines, export_observation_to_path, format_observation_csv,
    format_observation_json, highlight_sql_mixed_lines, parse_row_display_limit_arg,
    strip_wire_route_tags, ExportFormat, LeftTranscriptPane, TranscriptLine,
};
