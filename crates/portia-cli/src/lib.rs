//! `portia-cli` — Multi-Database Daily-Driver Library, Epistemic Session Guard,
//! & JSON-over-stdio Qwen Forward-Pass Worker Bridge.
//!
//! Designed for external Qwen + Portia daily-driver workflows:
//! - Connects to SQLite, PostgreSQL, and MySQL databases (`SHOW TABLES;` / `DESCRIBE <table>;` in
//!   `Mode::Probe`, `JOIN` / `GROUP BY` / `COUNT(*)` / `ORDER BY` / `LIMIT` / CTEs in `Mode::Read`).
//! - Enforces database safety guardrails (`LiveSqlSessionDriver`):
//!   - `Mode::Probe` strictly accepts normalized `SHOW TABLES;` and `DESCRIBE <table>;`.
//!   - `Mode::Read` executes read-only queries without mutating schema discovery state.
//!   - `Mode::Write` parses one DML statement, enforces read-only and Steward permissions, runs
//!     inside a `SAVEPOINT` with `max_write_rows` rollback protection, and tracks mutation epochs.
//!   - `Mode::Ask` routes questions to interactive terminal stdin/stdout or configured Steward replies.
//! - Drives `portia_core::relay::RelayMachine` (`HarnessPen RouterPen PayloadPen`) over a clean
//!   JSON-lines stdio protocol with any PyTorch Qwen3.5 worker process.

pub mod batch_cmd;
pub mod cli_commands;
pub mod compile;
pub mod compile_garak;
pub mod driver;
pub mod export_safetensors;
pub mod mcp_cmd;
pub mod model_identity;
pub mod tui;
pub mod worker;

pub use cli_commands::{
    execute_session_command, format_human_readable_session_events, parse_fingerprint_dtype,
    parse_repl_command, read_interactive_ask_reply_from_reader,
    read_interactive_ask_reply_from_reader_with_kind, spawn_configured_worker, Cli, Commands,
    LineInputFrontend, ReplCommand, SessionRenderMode, WorkerRuntimeArgs,
};
pub use compile::{
    compile_cartridge_command, compile_cartridge_for_target,
    compile_cartridge_for_target_with_governance, specialize_regime_and_columns_for_compile_target,
    specialize_regime_and_columns_with_governance, specialize_regime_for_compile_target,
    verify_wire_cartridge_bisimulation, CaptureSource, CompileProvenanceReceipt, ObligationSource,
    RegimeSource, SchemaGovernanceColumns, TargetReadoutPolicy,
};
pub use driver::{
    classify_ask_prompt_kind, ensure_none_of_above_escape_choice, extract_ask_interaction_mode,
    extract_ask_select_choices, parse_ask_user_reply, parse_ask_user_reply_for_kind,
    parse_read_or_probe_tables, parse_single_write_target_table, resolve_ask_interaction_mode,
    strip_markdown_code_fence, AskDecision, AskInteractionMode, AskObservationState, AskPromptKind,
    AskUserReply, ColumnSchemaInfo, CoroutineStepEffect, DriverObservation, EpistemicDomainEnv,
    IdentifierCaseSemantics, LiveSqlSessionDriver, ReadObservation, ReadPreviewSnapshot, TableName,
    TableSchemaInfo, TaskEpistemicState, TaskWriteHistory, NONE_OF_ABOVE_ENTER_TEXT_CHOICE,
};
pub use mcp_cmd::workspace::redact_db_url_credentials;
pub use mcp_cmd::{CapturedSpanSample, SubagentId};
pub use tui::{
    coalesce_cartridge_epochs, detect_terminal_size, export_observation_to_path,
    format_cartridge_bank_badge_for_scale, format_surfaced_error_ansi, format_surfaced_error_note,
    parse_row_display_limit_arg, render_two_pane_tui_frame, run_iocraft_tui_session,
    spawn_session_actor, summarize_loaded_cartridge_rack, AnnotatedContextSpan, CartridgeEpoch,
    ControlTokenBadge, InteractionItem, LoadedCartridgeBankCard, PenScheduleVerification,
    PortiaTuiApp, PortiaWorkspaceSnapshot, SessionActorHandle, TuiModelScaleSpec, TwoPaneTuiState,
};
pub use worker::{
    build_lotl_followup_prompt, build_lotl_initial_prompt, emit_session_outcome_stderr,
    format_live_schema_summary, format_lotl_user_prompt_envelope, format_observation_wire_chunk,
    resolve_default_cartridge_label, resolve_default_cartridge_label_for_model,
    resolve_default_worker_argv, resolve_default_worker_command,
    run_epistemic_env_turn_sequence_streaming_into, run_live_worker_session,
    run_live_worker_session_into, run_live_worker_session_with_tui,
    run_live_worker_turn_sequence_into, run_live_worker_turn_sequence_streaming_into,
    summarize_session_outcome, CartridgeSelection, MountedCartridgeState, SessionEvent,
    SessionOutcomeStatus, SessionSummaryReceipt, StdioQwenWorkerClient, WorkerRequest,
    WorkerResponse,
};

#[cfg(test)]
mod cli_tests;
