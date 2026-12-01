//! Worker launch lowering for local SQL sessions, batch, and RPC clients.

use super::{WorkerOverrideFlags, WorkerRuntimeArgs};
use crate::driver::LiveSqlSessionDriver;
use crate::model_identity::WorkerLaunchOptions;
use crate::worker::{resolve_default_cartridge_label_for_model, StdioQwenWorkerClient};
use anyhow::{Context, Result};
use portia_core::{CartridgeRequestSpec, ModelSourceSpec, SessionWritePolicy, WorkerEndpointSpec};
use portia_rpc::{open_local_session_driver_with_policy, DaemonSpawnConfig};
use portia_sql::RedactedDbDisplay;
use std::path::{Path, PathBuf};

pub use portia_runtime::spawn_configured_worker;

pub(super) fn client_model_source(model: &str, cwd: &Path) -> Result<ModelSourceSpec> {
    Ok(ModelSourceSpec::parse_with_base_dir(
        model,
        cwd,
        cwd.join(model.trim()).exists(),
    )?)
}

impl WorkerOverrideFlags {
    pub(super) fn into_daemon_spawn_config(
        self,
        model: Option<ModelSourceSpec>,
        cartridge: Option<&Path>,
        cwd: &Path,
    ) -> Result<DaemonSpawnConfig> {
        let cartridge =
            CartridgeRequestSpec::from_optional_cli_path(cartridge).anchor_client_path(cwd)?;
        Ok(DaemonSpawnConfig {
            default_model: model,
            default_cartridge: cartridge.as_sentinel_or_path().map(PathBuf::from),
            worker_cmd: self.worker_cmd.filter(|cmd| !cmd.trim().is_empty()),
            model_family: self.model_family,
            allow_cartridge_model_mismatch: self.allow_cartridge_model_mismatch,
        })
    }
}

pub(crate) struct LocalWorkerLaunch {
    model: String,
    cartridge: CartridgeRequestSpec,
    cartridge_label: String,
    endpoint: WorkerEndpointSpec,
    options: WorkerLaunchOptions,
}

impl WorkerRuntimeArgs {
    pub(crate) fn resolve_worker(&self, cwd: &Path) -> Result<LocalWorkerLaunch> {
        let cartridge = CartridgeRequestSpec::from_optional_cli_path(self.cartridge.as_deref());
        let endpoint = WorkerEndpointSpec::try_from_cli(None, self.worker.worker_cmd.as_deref())?;
        let model = client_model_source(&self.model, cwd)?.worker_model_id();
        let cartridge_label =
            resolve_default_cartridge_label_for_model(&model, cartridge.as_sentinel_or_path());
        Ok(LocalWorkerLaunch {
            model,
            cartridge,
            cartridge_label,
            endpoint,
            options: WorkerLaunchOptions {
                model_family: self.worker.model_family.clone(),
                allow_cartridge_model_mismatch: self.worker.allow_cartridge_model_mismatch,
                trace_jsonl: self.trace_jsonl.clone(),
            },
        })
    }
}

impl LocalWorkerLaunch {
    pub(crate) fn spawn(
        &self,
        policy: SessionWritePolicy,
    ) -> portia_runtime::Result<StdioQwenWorkerClient> {
        let worker_cmd = match &self.endpoint {
            WorkerEndpointSpec::ManagedLocalStdio => None,
            WorkerEndpointSpec::CustomShellStdio(cmd) | WorkerEndpointSpec::ResidentHttp(cmd) => {
                Some(cmd.as_str())
            }
        };
        spawn_configured_worker(
            &self.model,
            self.cartridge.as_sentinel_or_path(),
            worker_cmd,
            &self.cartridge_label,
            policy.is_read_only(),
            &self.options,
        )
    }
}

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
    let write_policy = runtime.policy.write_policy()?;
    let cwd = std::env::current_dir().context("failed resolving current working directory")?;
    let launch = runtime.resolve_worker(&cwd)?;
    let mut driver =
        open_local_session_driver_with_policy(db, &cwd, runtime.policy.isolate_copy, write_policy)?;
    driver.set_interaction_channel(runtime.policy.caller);
    let redacted_db = driver.backend().working_db_display().clone();
    let worker = launch.spawn(write_policy)?;
    driver.configure_for_model(
        worker
            .provenance
            .resolved_model_family
            .as_ref()
            .map(portia_core::ModelFamily::canonical_id)
            .as_deref()
            .unwrap_or(&launch.model),
    );
    Ok(HeadlessSqlSession {
        driver,
        worker,
        redacted_db,
        normalized_model: launch.model,
        cartridge_label: launch.cartridge_label,
        write_policy,
        max_turns: runtime.max_turns,
        ask_reply: runtime.ask_reply,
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
            .as_ref()
            .map(portia_core::ModelFamily::canonical_id)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blank_worker_commands_are_absent_from_session_and_daemon_defaults() {
        for (input, expected) in [
            ("", None),
            (" \t\n", None),
            ("  worker -x ", Some("  worker -x ")),
        ] {
            let config = WorkerOverrideFlags {
                worker_cmd: Some(input.into()),
                model_family: None,
                allow_cartridge_model_mismatch: false,
            }
            .into_daemon_spawn_config(None, None, Path::new("/"))
            .unwrap();
            assert_eq!(config.worker_cmd.as_deref(), expected);
            let open = config.to_open_session_args(":memory:".into()).unwrap();
            assert_eq!(open.worker_cmd.as_deref(), expected);
            let server = portia_rpc::RpcServerCliArgs::try_from(config).unwrap();
            assert_eq!(server.worker_cmd.as_deref(), expected);
        }
    }
}
