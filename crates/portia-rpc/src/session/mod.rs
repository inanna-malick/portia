//! Stateful `ManagedSqlSession` lifecycle, OODA SQL coroutine engine, interactive ask/write
//! breakpoints, and multi-DB session binding.

pub mod breakpoint;
mod coroutine;
mod outcomes;
pub mod workspace;

pub use breakpoint::{AskBreakpointView, AskBreakpointWidgetKind, SuspendedAskResolution};
pub use workspace::{
    open_rpc_session_driver, open_rpc_session_driver_with_policy, redact_db_url_credentials,
    scrub_secret_from_error,
};

use crate::inspect::SessionContextLedger;
use crate::server::{canonicalize_pool_model_id, SharedWorkerPool};
use crate::types::{
    CartridgeSelection, OpenSessionArgs, RpcServerCliArgs, SessionId, SessionOpenReceipt,
    SessionRunState, SessionRunStatus,
};
use anyhow::Result;
use portia_core::{CartridgeRequestSpec, SessionWritePolicy};
use portia_runtime::resolve_default_cartridge_label_for_model;
use portia_runtime::stdio_client::SharedStdioWorkerHandle;
use portia_sql::{LiveSqlSessionDriver, SqlQueryBudget};
use serde_json::{json, Value};
use std::path::PathBuf;

/// One stateful Portia SQL session owned by [`crate::server::SessionFleetServer`].
pub struct ManagedSqlSession {
    pub session_id: SessionId,
    pub label: String,
    pub driver: LiveSqlSessionDriver,
    pub worker: SharedStdioWorkerHandle,
    pub ledger: SessionContextLedger,
    pub state: SessionRunState,
    pub default_max_turns: usize,
    pub task_count: usize,
    pub needs_session_reset: bool,
    pub cartridge_selection: CartridgeSelection,
}

impl ManagedSqlSession {
    /// Open a standalone session with its own `SharedWorkerPool`.
    pub fn open(
        session_id: SessionId,
        args: OpenSessionArgs,
        defaults: &RpcServerCliArgs,
    ) -> Result<(Self, SessionOpenReceipt)> {
        let pool = SharedWorkerPool::new();
        Self::open_pooled(session_id, args, defaults, &pool)
    }

    /// Open a warm pooled worker slot + `LiveSqlSessionDriver` across SQLite, `:memory:`, or URL targets.
    pub fn open_pooled(
        session_id: SessionId,
        args: OpenSessionArgs,
        defaults: &RpcServerCliArgs,
        worker_pool: &SharedWorkerPool,
    ) -> Result<(Self, SessionOpenReceipt)> {
        let write_policy = args.parse_write_policy()?;
        Self::open_pooled_with_policy(session_id, args, write_policy, defaults, worker_pool)
    }

    /// Open a warm pooled worker slot + `LiveSqlSessionDriver` consuming a pre-validated
    /// [`SessionWritePolicy`] witness without re-parsing raw DTO flags.
    pub fn open_pooled_with_policy(
        session_id: SessionId,
        args: OpenSessionArgs,
        write_policy: SessionWritePolicy,
        defaults: &RpcServerCliArgs,
        worker_pool: &SharedWorkerPool,
    ) -> Result<(Self, SessionOpenReceipt)> {
        let read_only = write_policy.is_read_only();
        let yolo = write_policy.is_yolo();
        let isolate_copy = args.isolate_db_copy.unwrap_or(false);
        let max_turns = args.max_turns.unwrap_or(64).max(1);

        let driver = open_rpc_session_driver_with_policy(&args.db, isolate_copy, write_policy)?;

        let raw_model = args.model.as_deref().unwrap_or(&defaults.default_model);
        let normalized_model = canonicalize_pool_model_id(raw_model);
        let cartridge_path_buf: Option<PathBuf> = args
            .cartridge
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .or_else(|| defaults.default_cartridge.clone());
        let cartridge_spec =
            CartridgeRequestSpec::from_optional_cli_path(cartridge_path_buf.as_deref());
        let cartridge_selection = match &cartridge_spec {
            CartridgeRequestSpec::AutoDefaultForModel => CartridgeSelection::DefaultForModel,
            CartridgeRequestSpec::UnpatchedBase => CartridgeSelection::UnpatchedBase,
            CartridgeRequestSpec::ExplicitFile(path) => {
                CartridgeSelection::ExplicitManifest(path.clone())
            }
        };
        let cart_label = resolve_default_cartridge_label_for_model(
            &normalized_model,
            cartridge_spec.as_sentinel_or_path(),
        );
        let tables = driver.inspect_schema()?;
        let source_db_display = driver.backend().source_db_display().clone();
        let working_db_display = driver.backend().working_db_display().clone();
        let is_isolated_copy = driver.backend().is_isolated_copy();
        let ledger =
            SessionContextLedger::new(&normalized_model, cart_label.clone(), tables.clone());

        let effective_defaults = RpcServerCliArgs {
            default_model: defaults.default_model.clone(),
            default_cartridge: defaults.default_cartridge.clone(),
            worker_cmd: args
                .worker_cmd
                .clone()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| defaults.worker_cmd.clone()),
            model_family: args
                .model_family
                .clone()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| defaults.model_family.clone()),
            allow_cartridge_model_mismatch: args
                .allow_cartridge_model_mismatch
                .unwrap_or(defaults.allow_cartridge_model_mismatch),
        };
        let mut worker = worker_pool.acquire_session_worker(
            &session_id,
            &normalized_model,
            &cartridge_selection,
            &ledger.cartridge_label,
            read_only,
            &effective_defaults,
        )?;
        if let Some(layer) = args.capture_layer {
            worker.set_capture_layer(Some(layer.get()));
        }

        let label = args
            .label
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| session_id.as_str().to_string());
        let shared_worker_sessions = worker.shared_session_count();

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
            yolo,
            shared_worker_sessions,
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
            "yolo": self.driver.is_yolo(),
            "shared_worker_sessions": self.worker.shared_session_count(),
            "state": self.state.status(),
            "total_tokens_in_kv": self.ledger.total_context_tokens,
            "task_count": self.task_count,
            "db_version": self.driver.db_version(),
        })
    }

    /// Execute a direct read-only ground-truth verification SQL query (`session.query`) against
    /// this session's live DB / isolated sandbox without touching `EpisodeMachine` or worker KV.
    pub fn query_ground_truth(&self, sql: &str) -> Result<Value> {
        let trimmed = sql.trim();
        if trimmed.is_empty() {
            anyhow::bail!("'sql' must be non-empty");
        }
        let out = self
            .driver
            .backend()
            .query_readonly(trimmed, SqlQueryBudget::default(), None)?;
        Ok(json!({
            "session_id": self.session_id,
            "columns": out.columns,
            "row_count": out.rows.len(),
            "rows": out.rows,
            "db_version": self.driver.db_version(),
        }))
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

    /// Clear in-flight state and release per-session KV slot prior to dropping the session handle.
    pub fn shutdown(&mut self) {
        let _ = std::mem::take(&mut self.state);
        self.worker.close_slot();
    }
}
