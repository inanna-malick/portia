//! Stateful `ManagedSqlSession` lifecycle, multi-DB session binding, and warm-KV reset.

use super::span_recorder::SessionContextLedger;
use super::types::{
    CartridgeSelection, OpenSessionArgs, RpcServerCliArgs, SessionId, SessionOpenReceipt,
    SessionRunState, SessionRunStatus,
};
use super::workspace::open_rpc_session_driver;
use anyhow::Result;
use portia_compiler::model_identity::{normalize_model_identifier, WorkerLaunchOptions};
use portia_runtime::{
    resolve_default_cartridge_label_for_model, spawn_configured_worker, StdioQwenWorkerClient,
};
use portia_sql::{DbAccessMode, LiveSqlSessionDriver};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// One stateful Portia SQL session owned by [`super::server::SessionFleetServer`].
pub struct ManagedSqlSession {
    pub session_id: SessionId,
    pub label: String,
    pub driver: LiveSqlSessionDriver,
    pub worker: StdioQwenWorkerClient,
    pub ledger: SessionContextLedger,
    pub state: SessionRunState,
    pub default_max_turns: usize,
    pub task_count: usize,
    pub needs_session_reset: bool,
    pub cartridge_selection: CartridgeSelection,
}

impl ManagedSqlSession {
    /// Open a warm worker + `LiveSqlSessionDriver` across local SQLite, `:memory:`, or URL targets.
    pub fn open(
        session_id: SessionId,
        args: OpenSessionArgs,
        defaults: &RpcServerCliArgs,
    ) -> Result<(Self, SessionOpenReceipt)> {
        let read_only = args.read_only.unwrap_or(false);
        let isolate_copy = args.isolate_db_copy.unwrap_or(false);
        let max_turns = args.max_turns.unwrap_or(64).max(1);
        let max_write_rows = args.max_write_rows.unwrap_or(100);
        let disambiguate = args.disambiguate_candidates.unwrap_or(false);
        let confirm_cols = args.confirm_columns.unwrap_or_default();
        let access = if read_only {
            DbAccessMode::ReadOnly
        } else {
            DbAccessMode::ReadWrite { max_write_rows }
        };

        let mut driver = open_rpc_session_driver(&args.db, isolate_copy, access)?;
        if !confirm_cols.is_empty() {
            driver.set_steward_policy_columns(&confirm_cols);
        }
        if disambiguate {
            driver.set_candidate_disambiguation(true);
        }

        let raw_model = args.model.as_deref().unwrap_or(&defaults.default_model);
        let normalized_model = normalize_model_identifier(raw_model);
        let cartridge_path_buf: Option<PathBuf> = args
            .cartridge
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .or_else(|| defaults.default_cartridge.clone());
        let cartridge_selection =
            CartridgeSelection::from_optional_path(cartridge_path_buf.as_deref());
        let cart_label = resolve_default_cartridge_label_for_model(
            &normalized_model,
            cartridge_selection.as_optional_path(),
        );
        let tables = driver.inspect_schema()?;
        let source_db_display = driver.backend().source_db_display().clone();
        let working_db_display = driver.backend().working_db_display().clone();
        let is_isolated_copy = driver.backend().is_isolated_copy();
        let ledger = SessionContextLedger::new(
            &normalized_model,
            cart_label.clone(),
            tables.clone(),
            confirm_cols,
            disambiguate,
        );

        let launch_opts = WorkerLaunchOptions {
            model_family: defaults.model_family.clone(),
            allow_cartridge_model_mismatch: defaults.allow_cartridge_model_mismatch,
            trace_jsonl: None,
        };
        let mut worker = spawn_configured_worker(
            &normalized_model,
            cartridge_selection.as_optional_path(),
            defaults.worker_cmd.as_deref(),
            &ledger.cartridge_label,
            read_only,
            &launch_opts,
        )?;
        if defaults.worker_cmd.is_some() {
            match &cartridge_selection {
                CartridgeSelection::UnpatchedBase => {
                    worker.load_manifest_from_cartridge_path(Path::new("none"))?;
                }
                CartridgeSelection::ExplicitManifest(cart_path) => {
                    worker.load_manifest_from_cartridge_path(cart_path)?;
                }
                CartridgeSelection::DefaultForModel => {}
            }
        }
        if let Some(layer) = args.capture_layer {
            worker.set_capture_layer(Some(layer));
        }

        let label = args
            .label
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| session_id.as_str().to_string());

        let receipt = SessionOpenReceipt {
            session_id: session_id.clone(),
            label: label.clone(),
            dialect: driver.dialect().as_str().to_string(),
            db_path: source_db_display,
            working_db_path: working_db_display,
            isolated_db_copy: is_isolated_copy,
            model: normalized_model,
            cartridge: cart_label,
            read_only,
            tables,
            state: SessionRunStatus::Idle,
        };

        let session = Self {
            session_id,
            label,
            driver,
            worker,
            ledger,
            state: SessionRunState::Idle,
            default_max_turns: max_turns,
            task_count: 0,
            needs_session_reset: true,
            cartridge_selection,
        };
        Ok((session, receipt))
    }

    #[must_use]
    pub fn summary_card(&self) -> Value {
        json!({
            "session_id": self.session_id,
            "label": self.label,
            "model": self.ledger.model_name,
            "cartridge": self.ledger.cartridge_label,
            "dialect": self.driver.dialect().as_str(),
            "db_path": self.driver.backend().source_db_display(),
            "working_db_path": self.driver.backend().working_db_display(),
            "isolated_db_copy": self.driver.backend().is_isolated_copy(),
            "read_only": self.driver.is_read_only(),
            "state": self.state.status(),
            "total_tokens_in_kv": self.ledger.total_context_tokens,
            "task_count": self.task_count,
            "db_version": self.driver.db_version(),
        })
    }

    /// Clear KV/DeltaNet conversation memory while keeping the worker warm and committed DB intact.
    pub fn reset_session_context(&mut self) -> Result<Value> {
        let _ = std::mem::take(&mut self.state);
        self.needs_session_reset = true;
        self.clear_kv_tracking();
        self.task_count = 0;
        self.driver.begin_new_task();
        self.driver.reset_epistemic_session();
        self.driver.clear_session_candidate_rows();
        self.worker.reset_session()?;
        self.ledger.tables = self.driver.inspect_schema()?;

        Ok(json!({
            "session_id": self.session_id,
            "status": "reset",
            "state": self.state.status(),
            "total_tokens_in_kv": 0,
            "db_version": self.driver.db_version(),
        }))
    }

    /// Clear in-flight state prior to dropping the worker process and SQLite handle.
    pub fn shutdown(&mut self) {
        let _ = std::mem::take(&mut self.state);
    }
}
