//! JSON-over-stdio PyTorch Qwen3.5 Worker Bridge (`StdioQwenWorkerClient`, `WorkerRequest`,
//! `WorkerResponse`), normalized prompt formatting, and live session runners backed by
//! [`portia_runtime::EpisodeMachine`].

#[cfg(test)]
mod tests;

pub use crate::driver::{
    extract_ask_interaction_mode, format_ask_payload_for_display, format_live_schema_summary,
    format_observation_wire_chunk, parse_ask_user_reply, parse_clarification_reply,
    AskInteractionMode, AskUserReply, AskWidgetKind, CoroutineStepEffect, ObservationOperation,
    ReadPurpose,
};
pub use crate::model_identity::normalize_model_identifier;

pub use portia_runtime::{
    allocate_unique_json_column_keys, attach_session_error, build_followup_prompt,
    build_initial_prompt, emit_session_outcome_stderr, format_user_prompt_envelope,
    resolve_default_cartridge_label,
    resolve_default_cartridge_label_for_model, spawn_configured_worker, truncate_wire_cell_value,
    validate_cartridge_request, CachedTurnGrammar, CaptureBoundary, CaptureRequest,
    CaptureValues, CapturedLayerState, ConsumeTokenOutcome, MountedCartridgeState,
    ObservationWireChunk, PrefillOutcome, SampledTokenOutcome,
    SessionOutcomeStatus, SessionRunError, SessionSummaryReceipt, StdioQwenWorkerClient,
    TurnCycleDetector, WorkerRequest, WorkerResponse, WorkerTransport, MAX_WIRE_CELL_CHARS,
    MAX_WIRE_OBSERVATION_ROWS, MAX_WIRE_PROBE_ROWS,
};

pub(crate) use portia_rpc::session_driver::runtime_error_into_anyhow;

/// Resolve default Python worker `(python_bin, argv)` with `.venv/bin/python` auto-discovery
/// relative to both `scripts/portia_qwen_stdio_worker.py`'s repo root and `current_dir()`.
pub fn resolve_default_worker_argv(
    model: &str,
    cartridge: Option<&std::path::Path>,
) -> anyhow::Result<(String, Vec<String>)> {
    let (python_bin, args) = portia_runtime::resolve_default_worker_argv(model, &portia_core::CartridgeRequestSpec::from_optional_cli_path(cartridge))
        .map_err(runtime_error_into_anyhow)?;
    let env_py_set = std::env::var("PORTIA_PYTHON")
        .ok()
        .is_some_and(|s| !s.trim().is_empty());
    let resolved_py = if !env_py_set
        && (python_bin == "python3"
            || !portia_compiler::model_identity::is_executable_python_candidate(
                std::path::Path::new(&python_bin),
            ))
    {
        portia_compiler::model_identity::resolve_default_worker_python(
            args.first().map(std::path::Path::new),
        )
    } else {
        python_bin
    };
    Ok((resolved_py, args))
}

/// Quote one argv token for POSIX `sh -c` execution (`'...'` with `'` escaped as `'\''`).
#[must_use]
pub fn posix_shell_quote(arg: &str) -> String {
    if !arg.is_empty()
        && arg.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(b, b'_' | b'-' | b'.' | b'/' | b':' | b'=' | b'+')
        })
    {
        return arg.to_string();
    }
    format!("'{}'", arg.replace('\'', "'\\''"))
}

pub fn resolve_default_worker_command(
    model: &str,
    cartridge: Option<&std::path::Path>,
) -> anyhow::Result<String> {
    let (python_bin, args) = resolve_default_worker_argv(model, cartridge)?;
    let mut parts = Vec::with_capacity(1 + args.len());
    parts.push(posix_shell_quote(&python_bin));
    for a in &args {
        parts.push(posix_shell_quote(a));
    }
    Ok(parts.join(" "))
}

pub use portia_rpc::session_driver::{
    run_headless_epistemic_turn_sequence_into,
    run_headless_epistemic_turn_sequence_with_widget_into, run_headless_worker_session,
    run_headless_worker_session_into, run_headless_worker_session_with_widget_into,
    summarize_cli_session_outcome as summarize_session_outcome, SessionEvent,
};

#[cfg(feature = "tui")]
pub use portia_tui::{
    reset_interactive_sql_session, run_live_worker_session_with_tui, run_live_worker_turn_sequence_into,
    run_live_worker_turn_sequence_with_widget_cancellable_into,
};

pub use portia_rpc::session_driver::run_headless_worker_session as run_live_worker_session;
