//! Stateful `ManagedSqlSubagent` lifecycle, multi-DB [`DbWorkspace`] binding, and warm-KV reset.

use super::types::{
    CapturedSpanSample, CartridgeSelection, McpServerCliArgs, SpawnSubagentArgs, SubagentId,
    SubagentRunState, SubagentRunStatus, SubagentSpawnReceipt,
};
use super::workspace::open_mcp_session_driver;
use crate::driver::LiveSqlSessionDriver;
use crate::model_identity::{normalize_model_identifier, WorkerLaunchOptions};
use crate::spawn_configured_worker;
use crate::tui::TwoPaneTuiState;
use crate::worker::{resolve_default_cartridge_label_for_model, StdioQwenWorkerClient};
use anyhow::Result;
use portia_sql::DbAccessMode;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// One stateful Portia SQL subagent owned by the MCP server's fleet table.
pub struct ManagedSqlSubagent {
    pub agent_id: SubagentId,
    pub label: String,
    pub driver: LiveSqlSessionDriver,
    pub worker: StdioQwenWorkerClient,
    pub tui_state: TwoPaneTuiState,
    pub state: SubagentRunState,
    pub default_max_turns: usize,
    pub task_count: usize,
    pub needs_session_reset: bool,
    pub cartridge_selection: CartridgeSelection,
    pub captured_spans: Vec<CapturedSpanSample>,
}

impl ManagedSqlSubagent {
    /// Spawn a warm worker + open `LiveSqlSessionDriver` across local SQLite, `:memory:`, or URL targets.
    pub fn spawn(
        agent_id: SubagentId,
        args: SpawnSubagentArgs,
        defaults: &McpServerCliArgs,
    ) -> Result<(Self, SubagentSpawnReceipt)> {
        let read_only = args.read_only.unwrap_or(false);
        let isolate_copy = args.isolate_db_copy.unwrap_or(false);
        let max_turns = args.max_turns.unwrap_or(64).max(1);
        let max_write_rows = args.max_write_rows.unwrap_or(100);
        let disambiguate = args.disambiguate_candidates.unwrap_or(false);
        let steward_cols = args.steward_columns.unwrap_or_default();
        let access = if read_only {
            DbAccessMode::ReadOnly
        } else {
            DbAccessMode::ReadWrite { max_write_rows }
        };

        let mut driver = open_mcp_session_driver(&args.db, isolate_copy, access)?;
        if !steward_cols.is_empty() {
            driver.set_steward_policy_columns(&steward_cols);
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
        let tui_state = TwoPaneTuiState::new(
            working_db_display.as_str().to_string(),
            &normalized_model,
            cart_label.clone(),
            tables.clone(),
        )
        .with_read_only(read_only)
        .with_steward_policy_columns(steward_cols)
        .with_candidate_disambiguation(disambiguate)
        .with_session_preview_rows(driver.session_last_read_rows().to_vec());

        let launch_opts = WorkerLaunchOptions {
            model_family: defaults.model_family.clone(),
            allow_cartridge_model_mismatch: defaults.allow_cartridge_model_mismatch,
            trace_jsonl: None,
        };
        let mut worker = spawn_configured_worker(
            &normalized_model,
            cartridge_selection.as_optional_path(),
            defaults.worker_cmd.as_deref(),
            &tui_state.cartridge_label,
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
            .unwrap_or_else(|| agent_id.as_str().to_string());

        let receipt = SubagentSpawnReceipt {
            agent_id: agent_id.clone(),
            label: label.clone(),
            dialect: driver.dialect().as_str().to_string(),
            db_path: source_db_display,
            working_db_path: working_db_display,
            isolated_db_copy: is_isolated_copy,
            model: normalized_model,
            cartridge: cart_label,
            read_only,
            tables,
            state: SubagentRunStatus::Idle,
        };

        let subagent = Self {
            agent_id,
            label,
            driver,
            worker,
            tui_state,
            state: SubagentRunState::Idle,
            default_max_turns: max_turns,
            task_count: 0,
            needs_session_reset: true,
            cartridge_selection,
            captured_spans: Vec::new(),
        };
        Ok((subagent, receipt))
    }

    #[must_use]
    pub fn summary_card(&self) -> Value {
        json!({
            "agent_id": self.agent_id,
            "label": self.label,
            "model": self.tui_state.model_name,
            "cartridge": self.tui_state.cartridge_label,
            "dialect": self.driver.dialect().as_str(),
            "db_path": self.driver.backend().source_db_display(),
            "working_db_path": self.driver.backend().working_db_display(),
            "isolated_db_copy": self.driver.backend().is_isolated_copy(),
            "read_only": self.driver.is_read_only(),
            "state": self.state.status(),
            "total_tokens_in_kv": self.tui_state.total_context_tokens,
            "task_count": self.task_count,
            "db_version": self.driver.db_version(),
        })
    }

    /// Clear KV/DeltaNet conversation memory while keeping the worker warm and committed DB intact.
    pub fn reset_session_context(&mut self) -> Result<Value> {
        let _ = std::mem::take(&mut self.state);
        // Latch `needs_session_reset = true` and clear local KV tracking BEFORE the worker RPC so
        // an I/O or timeout failure during `worker.reset_session()` never leaves stale KV metadata
        // paired with `needs_session_reset == false`.
        self.needs_session_reset = true;
        self.clear_kv_tracking();
        self.tui_state.reset_conversation_context();
        self.task_count = 0;
        self.driver.begin_new_task();
        self.driver.reset_epistemic_session();
        self.driver.clear_session_candidate_rows();
        self.worker.reset_session()?;
        self.tui_state.tables = self.driver.inspect_schema()?;

        Ok(json!({
            "agent_id": self.agent_id,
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
