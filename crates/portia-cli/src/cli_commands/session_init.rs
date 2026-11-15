//! Worker startup and SQL session initialization shared across `run`, `repl`, and `tui`.

use super::WorkerRuntimeArgs;
use crate::driver::{AskDecision, LiveSqlSessionDriver};
use crate::model_identity::{normalize_model_identifier, WorkerLaunchOptions};
use crate::worker::{resolve_default_cartridge_label_for_model, StdioQwenWorkerClient};
use anyhow::Result;
use portia_sql::{redact_db_url_credentials, scrub_db_url_error, RedactedDbDisplay};

pub use portia_runtime::spawn_configured_worker;

pub(super) struct HeadlessSqlSession {
    pub driver: LiveSqlSessionDriver,
    pub worker: StdioQwenWorkerClient,
    pub redacted_db: RedactedDbDisplay,
    pub normalized_model: String,
    pub cartridge_label: String,
    #[cfg(feature = "tui")]
    pub steward_columns: Vec<String>,
    #[cfg(feature = "tui")]
    pub disambiguate_candidates: bool,
    pub read_only: bool,
    pub max_turns: usize,
    pub ask_reply: Option<AskDecision>,
}

pub(super) fn init_headless_sql_worker_session(
    db: &str,
    runtime: WorkerRuntimeArgs,
) -> Result<HeadlessSqlSession> {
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
    let redacted_db = redact_db_url_credentials(db);
    let target = portia_sql::DbTarget::parse(db).map_err(|e| scrub_db_url_error(e, db))?;
    let mut driver = LiveSqlSessionDriver::open_target(target, max_write_rows, read_only)
        .map_err(|e| scrub_db_url_error(e, db))?;
    if !steward_columns.is_empty() {
        driver.set_steward_policy_columns(&steward_columns);
    }
    if disambiguate_candidates {
        driver.set_candidate_disambiguation(true);
    }
    let cartridge_label =
        resolve_default_cartridge_label_for_model(&normalized_model, cartridge.as_deref());
    let worker = spawn_configured_worker(
        &normalized_model,
        cartridge.as_deref(),
        worker_cmd.as_deref(),
        &cartridge_label,
        read_only,
        &launch_options,
    )?;
    Ok(HeadlessSqlSession {
        driver,
        worker,
        redacted_db,
        normalized_model,
        cartridge_label,
        #[cfg(feature = "tui")]
        steward_columns,
        #[cfg(feature = "tui")]
        disambiguate_candidates,
        read_only,
        max_turns,
        ask_reply,
    })
}

#[cfg(feature = "tui")]
pub(super) struct InitializedSqlSession {
    pub driver: LiveSqlSessionDriver,
    pub tui_state: crate::tui::TwoPaneTuiState,
    pub worker: StdioQwenWorkerClient,
    pub read_only: bool,
    pub max_turns: usize,
    pub ask_reply: Option<AskDecision>,
}

#[cfg(feature = "tui")]
pub(super) fn init_sql_worker_session(
    db: &str,
    runtime: WorkerRuntimeArgs,
) -> Result<InitializedSqlSession> {
    let base = init_headless_sql_worker_session(db, runtime)?;
    let schema = base
        .driver
        .inspect_schema()
        .map_err(|e| scrub_db_url_error(e, db))?;
    let tui_state = crate::tui::TwoPaneTuiState::new(
        base.redacted_db.as_str(),
        &base.normalized_model,
        base.cartridge_label,
        schema,
    )
    .with_read_only(base.read_only)
    .with_steward_policy_columns(base.steward_columns)
    .with_candidate_disambiguation(base.disambiguate_candidates)
    .with_session_preview_rows(base.driver.session_last_read_rows().to_vec());
    Ok(InitializedSqlSession {
        driver: base.driver,
        tui_state,
        worker: base.worker,
        read_only: base.read_only,
        max_turns: base.max_turns,
        ask_reply: base.ask_reply,
    })
}
