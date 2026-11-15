//! Worker startup and SQL session initialization shared across `run`, `repl`, and `tui`.

use super::WorkerRuntimeArgs;
use crate::driver::{AskDecision, LiveSqlSessionDriver};
use crate::model_identity::{normalize_model_identifier, WorkerLaunchOptions};
use crate::tui::TwoPaneTuiState;
use crate::worker::{resolve_default_cartridge_label_for_model, StdioQwenWorkerClient};
use anyhow::Result;

pub use portia_runtime::spawn_configured_worker;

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
