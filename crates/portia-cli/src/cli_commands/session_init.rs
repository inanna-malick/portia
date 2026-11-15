//! Worker startup and SQL session initialization shared across `run`, `repl`, and `tui`.

use super::WorkerRuntimeArgs;
use crate::driver::{AskDecision, LiveSqlSessionDriver};
use crate::model_identity::{normalize_model_identifier, RuntimeProvenance, WorkerLaunchOptions};
use crate::tui::TwoPaneTuiState;
use crate::worker::{resolve_default_cartridge_label_for_model, StdioQwenWorkerClient};
use anyhow::Result;
use std::io::Write;

pub fn spawn_configured_worker(
    model: &str,
    cartridge: Option<&std::path::Path>,
    worker_cmd: Option<&str>,
    cartridge_label: &str,
    read_only: bool,
    options: &WorkerLaunchOptions,
) -> Result<StdioQwenWorkerClient> {
    eprintln!(
        "[portia-cli] status=starting_worker model={} worker=stdio cartridge={} read_only={}",
        model.trim(),
        cartridge_label,
        read_only
    );
    let startup_provenance = RuntimeProvenance {
        requested_model: model.to_string(),
        model_mismatch_override: options.allow_cartridge_model_mismatch,
        ..Default::default()
    };
    let startup_trace = |event: &str, error: Option<String>| -> Result<()> {
        if let Some(path) = &options.trace_jsonl {
            let mut file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)?;
            serde_json::to_writer(
                &mut file,
                &serde_json::json!({
                    "event": event, "provenance": startup_provenance, "error": error,
                }),
            )?;
            file.write_all(b"\n")?;
        }
        Ok(())
    };
    startup_trace("worker_starting", None)?;
    let result = (|| {
        if let Some(custom_cmd) = worker_cmd {
            let mut worker = StdioQwenWorkerClient::spawn_shell(custom_cmd)?;
            worker.provenance = startup_provenance.clone();
            if let Some(path) = &options.trace_jsonl {
                worker.set_trace_jsonl(path)?;
            }
            Ok(worker)
        } else {
            let mut worker =
                StdioQwenWorkerClient::spawn_default_with_options(model, cartridge, options)?;
            worker.reset_session()?;
            Ok(worker)
        }
    })();
    if let Err(error) = &result {
        startup_trace("worker_initialization_failed", Some(format!("{error:#}")))?;
    }
    result
}

pub(super) struct InitializedSqlSession {
    pub driver: LiveSqlSessionDriver,
    pub tui_state: TwoPaneTuiState,
    pub worker: StdioQwenWorkerClient,
    pub read_only: bool,
    pub max_turns: usize,
    pub ask_reply: Option<AskDecision>,
}

pub(super) fn init_sql_worker_session(
    db: &str,
    runtime: WorkerRuntimeArgs,
) -> Result<InitializedSqlSession> {
    let WorkerRuntimeArgs {
        model,
        model_family,
        allow_cartridge_model_mismatch,
        cartridge,
        worker_cmd,
        read_only,
        max_turns,
        max_write_rows,
        ask_reply,
        steward_columns,
        disambiguate_candidates,
        trace_jsonl,
    } = runtime;
    let normalized_model = normalize_model_identifier(&model);
    let launch_options = WorkerLaunchOptions {
        model_family,
        allow_cartridge_model_mismatch,
        trace_jsonl,
    };
    let redacted_db = crate::mcp_cmd::workspace::redact_db_url_credentials(db);
    let target = portia_sql::DbTarget::parse(db)
        .map_err(|e| crate::mcp_cmd::workspace::scrub_secret_from_error(e, db))?;
    let mut driver = LiveSqlSessionDriver::open_target(target, max_write_rows, read_only)
        .map_err(|e| crate::mcp_cmd::workspace::scrub_secret_from_error(e, db))?;
    if !steward_columns.is_empty() {
        driver.set_steward_policy_columns(&steward_columns);
    }
    if disambiguate_candidates {
        driver.set_candidate_disambiguation(true);
    }
    let cart_label =
        resolve_default_cartridge_label_for_model(&normalized_model, cartridge.as_deref());
    let tui_state = TwoPaneTuiState::new(
        redacted_db,
        &normalized_model,
        cart_label,
        driver
            .inspect_schema()
            .map_err(|e| crate::mcp_cmd::workspace::scrub_secret_from_error(e, db))?,
    )
    .with_read_only(read_only)
    .with_steward_policy_columns(steward_columns)
    .with_candidate_disambiguation(disambiguate_candidates)
    .with_session_preview_rows(driver.session_last_read_rows().to_vec());
    let worker = spawn_configured_worker(
        &normalized_model,
        cartridge.as_deref(),
        worker_cmd.as_deref(),
        &tui_state.cartridge_label,
        read_only,
        &launch_options,
    )?;
    Ok(InitializedSqlSession {
        driver,
        tui_state,
        worker,
        read_only,
        max_turns,
        ask_reply,
    })
}
