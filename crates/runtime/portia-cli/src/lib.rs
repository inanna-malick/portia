//! `portia-cli` — Multi-Database Daily-Driver Library, Epistemic Session Guard,
//! Plain `JSON-RPC 2.0` Session Fleet Bridge, & Optional `iocraft` Terminal UI (`feature = "tui"`).

pub mod batch_cmd;
pub mod cli_commands;
pub mod compile;
pub mod compile_garak;
pub mod worker;

pub use portia_compiler::{export_safetensors, model_identity};
pub use portia_rpc as rpc;
pub use portia_sql::session as driver;
#[cfg(feature = "tui")]
pub use portia_tui as tui;

pub use cli_commands::{
    build_local_lab_capture_py_args, canonical_exo_isa_rewrite_specs,
    format_human_readable_session_events, inkling_subcommand, parse_fingerprint_dtype,
    parse_inkling_visit_step, parse_repl_command, parse_skeleton_surgery_spec_file,
    parse_wire_bank_key_cli, read_interactive_ask_reply_from_reader,
    read_interactive_ask_reply_from_reader_with_mode, run_fingerprint,
    run_inkling_compile_d1_bundle, run_inkling_extract_skeleton, run_inkling_patch_alcoves,
    run_inkling_patch_alcoves_from_d1_bundle, run_inkling_simulate_skeleton, session_subcommand,
    spawn_configured_worker, AlcovePatchReceipt, CartridgeFingerprintSummary,
    CartridgeManifestTopologyKind, Cli, Commands, D1AlcovePatchReceipt, ExportBankSelection,
    FingerprintReceipt, InklingAlcoveCliSpec, InklingCompileInputSource,
    InklingFullStackManifestSpec, InklingLabBackend, InklingLayerRouterSpec,
    InklingManifestObligationSpec, InklingSubcommand, LineInputFrontend, ReplCommand,
    SessionSubcommand, TokenizerPatchOutcome, WorkerRuntimeArgs,
};
#[cfg(feature = "tui")]
pub use cli_commands::{execute_session_command, SessionRenderMode};
pub use compile::{
    compile_cartridge_command, compile_cartridge_for_target, verify_wire_cartridge_bisimulation,
    CaptureSource, CompileProvenanceReceipt, ObligationSource, TargetReadoutPolicy,
};
pub use driver::{
    extract_ask_interaction_mode, parse_ask_user_reply, parse_clarification_reply,
    strip_markdown_code_fence, AskInteractionMode, AskUserReply, AskWidgetKind, ColumnSchemaInfo,
    CoroutineStepEffect, DriverObservation, EpistemicDomainEnv, LiveSqlSessionDriver,
    ReadPreviewSnapshot, TableSchemaInfo, TaskEpistemicState,
};
pub use portia_core::{WriteConfirmReply, WriteConfirmState};
pub use portia_rpc::SessionId;
pub use portia_sql::{
    parse_read_or_probe_tables, parse_single_write_target_table, redact_db_url_credentials,
    IdentifierCaseSemantics, RedactedDbDisplay, TableName,
};
#[cfg(feature = "tui")]
pub use portia_tui::{
    coalesce_cartridge_epochs, detect_terminal_size, export_observation_to_path,
    format_cartridge_bank_badge_for_scale, format_surfaced_error_ansi, format_surfaced_error_note,
    parse_row_display_limit_arg, render_two_pane_tui_frame, run_iocraft_tui_session,
    spawn_session_actor, summarize_loaded_cartridge_rack, AnnotatedContextSpan, CartridgeEpoch,
    ControlTokenBadge, InteractionItem, LoadedCartridgeBankCard, PenScheduleVerification,
    PortiaTuiApp, PortiaWorkspaceSnapshot, SessionActorHandle, TuiModelScaleSpec, TwoPaneTuiState,
};
pub use worker::{
    build_followup_prompt, build_initial_prompt, emit_session_outcome_stderr,
    format_live_schema_summary, format_user_prompt_envelope, format_observation_wire_chunk,
    resolve_default_cartridge_label, resolve_default_cartridge_label_for_model,
    resolve_default_worker_argv, resolve_default_worker_command,
    run_headless_epistemic_turn_sequence_into,
    run_headless_epistemic_turn_sequence_with_widget_into, run_headless_worker_session,
    run_headless_worker_session_into, run_headless_worker_session_with_widget_into,
    run_live_worker_session, summarize_session_outcome, MountedCartridgeState, SessionEvent,
    SessionOutcomeStatus, SessionSummaryReceipt, StdioQwenWorkerClient, WorkerRequest,
    WorkerResponse,
};
#[cfg(feature = "tui")]
pub use worker::{
    run_epistemic_env_turn_sequence_streaming_into, run_live_worker_session_into,
    run_live_worker_session_with_tui, run_live_worker_turn_sequence_into,
    run_live_worker_turn_sequence_streaming_into,
    run_live_worker_turn_sequence_with_widget_cancellable_into,
};

#[cfg(test)]
mod cli_tests;

fn write_json_bytes_atomic(dest: &std::path::Path, bytes: &[u8]) -> anyhow::Result<()> {
    use anyhow::Context;
    use std::io::Write;
    let parent = dest
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or(std::path::Path::new("."));
    std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    let mut staged = tempfile::NamedTempFile::new_in(parent)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = std::fs::metadata(dest)
            .map(|m| m.permissions())
            .unwrap_or_else(|_| std::fs::Permissions::from_mode(0o644));
        let _ = staged.as_file().set_permissions(perms);
    }
    staged.write_all(bytes)?;
    staged.as_file().sync_all()?;
    staged
        .persist(dest)
        .with_context(|| format!("publishing {}", dest.display()))?;
    Ok(())
}
