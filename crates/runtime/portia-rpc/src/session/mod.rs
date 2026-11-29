//! Stateful `ManagedSqlSession` lifecycle, OODA SQL coroutine engine, interactive ask/write
//! breakpoints, and multi-DB session binding.

pub mod breakpoint;
mod coroutine;
mod outcomes;
pub mod workspace;

pub use breakpoint::{AskBreakpointView, AskBreakpointWidgetKind, SuspendedAskResolution};
pub use workspace::{
    canonicalize_client_db_target_with_base, open_local_session_driver_with_policy,
    open_rpc_session_driver, open_rpc_session_driver_with_policy, redact_db_url_credentials,
    require_wire_canonical_db_target, scrub_secret_from_error,
};

use crate::inspect::{ModelScaleSpec, SessionContextLedger};
use crate::server::SharedWorkerPool;
use crate::types::{
    CartridgeRequestSpec, OpenSessionArgs, RpcServerCliArgs, SessionId, SessionOpenReceipt,
    SessionRunState, SessionRunStatus,
};
use anyhow::Result;
use portia_core::{ModelSourceSpec, SessionWritePolicy};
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
    model_scale: ModelScaleSpec,
    pub state: SessionRunState,
    pub default_max_turns: usize,
    pub task_count: usize,
    pub needs_session_reset: bool,
    pub cartridge_spec: CartridgeRequestSpec,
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

        let mut driver = open_rpc_session_driver_with_policy(&args.db, isolate_copy, write_policy)?;

        let model_source = match args
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(explicit_model) => ModelSourceSpec::parse_wire_strict(explicit_model)?,
            None => ModelSourceSpec::parse_wire_strict(&defaults.default_model)?,
        };
        let worker_model_id = model_source.worker_model_id();

        let cartridge_spec = match args
            .cartridge
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(explicit_cart) => {
                let spec = CartridgeRequestSpec::from_optional_str(Some(explicit_cart));
                spec.require_wire_canonical()?;
                spec
            }
            None => {
                let fallback: Option<PathBuf> = defaults.default_cartridge.clone();
                let spec = CartridgeRequestSpec::from_optional_cli_path(fallback.as_deref());
                spec.require_wire_canonical()?;
                spec
            }
        };
        let cart_label = resolve_default_cartridge_label_for_model(
            &worker_model_id,
            cartridge_spec.as_sentinel_or_path(),
        );
        let tables = driver.inspect_schema()?;
        let source_db_display = driver.backend().source_db_display().clone();
        let working_db_display = driver.backend().working_db_display().clone();
        let is_isolated_copy = driver.backend().is_isolated_copy();
        let ledger = SessionContextLedger::new(&worker_model_id, cart_label.clone());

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
            &model_source,
            &cartridge_spec,
            &ledger.cartridge_label,
            read_only,
            &effective_defaults,
        )?;
        if let Some(layer) = args.capture_layer {
            worker.set_capture_layer(Some(layer.get()));
        }
        let resolved_family = worker
            .provenance
            .resolved_model_family
            .as_deref()
            .unwrap_or(&worker_model_id);
        driver.configure_for_model(resolved_family);
        let model_scale = ModelScaleSpec::resolve(resolved_family,
            worker
                .provenance
                .cartridge_path
                .as_deref()
                .unwrap_or(&cart_label),
        );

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
            model: worker_model_id,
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
            model_scale,
            state: SessionRunState::Idle,
            default_max_turns: max_turns,
            task_count: 0,
            needs_session_reset: true,
            cartridge_spec,
        };
        Ok((session, receipt))
    }

    #[must_use]
    pub(crate) fn model_scale(&self) -> &ModelScaleSpec {
        &self.model_scale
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
        let completeness = out.completeness();
        let mut resp = serde_json::Map::new();
        resp.insert("session_id".into(), json!(self.session_id));
        resp.insert("columns".into(), json!(out.columns));
        resp.insert("row_count".into(), json!(out.rows.len()));
        resp.insert("rows".into(), json!(out.rows));
        resp.insert("completeness".into(), serde_json::to_value(completeness)?);
        if let Some(ref limit_hit) = out.limit_hit {
            resp.insert("limit_hit".into(), serde_json::to_value(limit_hit)?);
        }
        resp.insert("db_version".into(), json!(self.driver.db_version()));
        Ok(Value::Object(resp))
    }

    /// Clear KV/DeltaNet conversation memory while keeping the worker warm, committed DB state,
    /// and [`portia_sql::SessionDbWriteLedger`] verification obligations intact.
    pub fn reset_session_context(&mut self) -> Result<Value> {
        let _ = std::mem::take(&mut self.state);
        self.needs_session_reset = true;
        self.clear_kv_tracking();
        self.task_count = 0;
        self.driver.clear_session_candidate_rows();
        self.worker.reset_session()?;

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
