//! Worker startup and SQL session initialization shared across `run`, `repl`, and `tui`.

use super::WorkerRuntimeArgs;
use crate::driver::LiveSqlSessionDriver;
use crate::model_identity::WorkerLaunchOptions;
use crate::worker::{resolve_default_cartridge_label_for_model, StdioQwenWorkerClient};
use anyhow::{Context, Result};
use portia_core::{CartridgeRequestSpec, ModelSourceSpec, SessionWritePolicy, WorkerEndpointSpec};
use portia_rpc::open_local_session_driver_with_policy;
use portia_sql::RedactedDbDisplay;
use std::path::Path;

pub use portia_runtime::spawn_configured_worker;

pub(in crate::cli_commands) struct HeadlessSqlSession {
    pub driver: LiveSqlSessionDriver,
    pub worker: StdioQwenWorkerClient,
    pub redacted_db: RedactedDbDisplay,
    pub normalized_model: String,
    pub cartridge_label: String,
    pub write_policy: SessionWritePolicy,
    pub max_turns: usize,
    pub ask_reply: Option<String>,
}

pub(in crate::cli_commands) fn init_headless_sql_worker_session(
    db: &str,
    runtime: WorkerRuntimeArgs,
) -> Result<HeadlessSqlSession> {
    let write_policy = runtime.parse_write_policy()?;
    let WorkerRuntimeArgs {
        model,
        isolate_copy,
        read_only: _,
        yolo: _,
        model_family,
        allow_cartridge_model_mismatch,
        cartridge,
        worker_cmd,
        max_turns,
        ask_reply,
        trace_jsonl,
    } = runtime;
    let cwd = std::env::current_dir().context("failed resolving current working directory")?;
    let cartridge_spec = CartridgeRequestSpec::from_optional_cli_path(cartridge.as_deref());
    let endpoint_spec = WorkerEndpointSpec::try_from_cli(None, worker_cmd.as_deref())?;
    let worker_cmd_arg = match &endpoint_spec {
        WorkerEndpointSpec::ManagedLocalStdio => None,
        WorkerEndpointSpec::CustomShellStdio(cmd) | WorkerEndpointSpec::ResidentHttp(cmd) => {
            Some(cmd.as_str())
        }
    };
    let normalized_model =
        ModelSourceSpec::parse_with_base_dir(&model, &cwd, Path::new(model.trim()).exists())?
            .worker_model_id();
    let launch_options = WorkerLaunchOptions {
        model_family,
        allow_cartridge_model_mismatch,
        trace_jsonl,
    };
    let driver = open_local_session_driver_with_policy(db, &cwd, isolate_copy, write_policy)?;
    let redacted_db = driver.backend().working_db_display().clone();
    let cartridge_label = resolve_default_cartridge_label_for_model(
        &normalized_model,
        cartridge_spec.as_sentinel_or_path(),
    );
    let worker = spawn_configured_worker(
        &normalized_model,
        cartridge_spec.as_sentinel_or_path(),
        worker_cmd_arg,
        &cartridge_label,
        write_policy.is_read_only(),
        &launch_options,
    )?;
    Ok(HeadlessSqlSession {
        driver,
        worker,
        redacted_db,
        normalized_model,
        cartridge_label,
        write_policy,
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
        base.worker
            .provenance
            .resolved_model_family
            .as_deref()
            .unwrap_or(&base.normalized_model),
        base.worker
            .provenance
            .cartridge_path
            .as_deref()
            .unwrap_or(&base.cartridge_label),
        schema,
    )
    .with_write_policy(base.write_policy)
    .with_session_preview_rows(base.driver.session_last_read_rows().to_vec());
    Ok(InitializedSqlSession {
        driver: base.driver,
        tui_state,
        worker: base.worker,
        read_only: base.write_policy.is_read_only(),
        max_turns: base.max_turns,
        ask_reply: base.ask_reply,
    })
}
