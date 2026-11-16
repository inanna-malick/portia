//! Worker startup and SQL session initialization shared across `run`, `repl`, and `tui`.

use super::WorkerRuntimeArgs;
use crate::driver::LiveSqlSessionDriver;
use crate::model_identity::{normalize_model_identifier, WorkerLaunchOptions};
use crate::worker::{resolve_default_cartridge_label_for_model, StdioQwenWorkerClient};
use anyhow::Result;
use portia_rpc::open_rpc_session_driver;
use portia_sql::{DbAccessMode, RedactedDbDisplay};

pub use portia_runtime::spawn_configured_worker;

pub(in crate::cli_commands) struct HeadlessSqlSession {
    pub driver: LiveSqlSessionDriver,
    pub worker: StdioQwenWorkerClient,
    pub redacted_db: RedactedDbDisplay,
    pub normalized_model: String,
    pub cartridge_label: String,
    pub read_only: bool,
    pub yolo: bool,
    pub max_turns: usize,
    pub ask_reply: Option<String>,
}

pub(in crate::cli_commands) fn init_headless_sql_worker_session(
    db: &str,
    runtime: WorkerRuntimeArgs,
) -> Result<HeadlessSqlSession> {
    let WorkerRuntimeArgs {
        model,
        isolate_copy,
        read_only,
        yolo,
        model_family,
        allow_cartridge_model_mismatch,
        cartridge,
        worker_cmd,
        max_turns,
        max_write_rows,
        ask_reply,
        trace_jsonl,
    } = runtime;
    let normalized_model = normalize_model_identifier(&model);
    let launch_options = WorkerLaunchOptions {
        model_family,
        allow_cartridge_model_mismatch,
        trace_jsonl,
    };
    let access = if read_only {
        DbAccessMode::ReadOnly
    } else {
        DbAccessMode::ReadWrite { max_write_rows }
    };
    let mut driver = open_rpc_session_driver(db, isolate_copy, access)?;
    if yolo && !read_only {
        driver.set_yolo(true);
    }
    let redacted_db = driver.backend().working_db_display().clone();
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
        read_only,
        yolo: yolo && !read_only,
        max_turns,
        ask_reply,
    })
}

#[cfg(feature = "tui")]
pub(in crate::cli_commands) struct InitializedSqlSession {
    pub driver: LiveSqlSessionDriver,
    pub tui_state: crate::tui::TwoPaneTuiState,
    pub worker: StdioQwenWorkerClient,
    pub read_only: bool,
    pub max_turns: usize,
    pub ask_reply: Option<String>,
}

#[cfg(feature = "tui")]
pub(in crate::cli_commands) fn init_sql_worker_session(
    db: &str,
    runtime: WorkerRuntimeArgs,
) -> Result<InitializedSqlSession> {
    let base = init_headless_sql_worker_session(db, runtime)?;
    let schema = base
        .driver
        .inspect_schema()
        .map_err(|e| portia_sql::scrub_db_url_error(e, db))?;
    let tui_state = crate::tui::TwoPaneTuiState::new(
        base.redacted_db.as_str(),
        &base.normalized_model,
        base.cartridge_label,
        schema,
    )
    .with_read_only(base.read_only)
    .with_yolo(base.yolo)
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
