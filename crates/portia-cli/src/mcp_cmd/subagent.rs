//! Stateful `ManagedSqlSubagent` lifecycle, multi-DB [`DbWorkspace`] binding, and warm-KV reset.

use super::types::{
    DbWorkspace, McpServerCliArgs, SpawnSubagentArgs, SubagentRunState, SubagentSpawnReceipt,
};
use super::workspace::resolve_workspace_and_open_driver;
use crate::driver::{EpistemicDomainEnv, LiveSqliteDailyDriver};
use crate::model_identity::{normalize_model_identifier, WorkerLaunchOptions};
use crate::spawn_configured_worker;
use crate::tui::TwoPaneTuiState;
use crate::worker::{
    is_unpatched_base_cartridge_sentinel, resolve_default_cartridge_label_for_model,
    StdioQwenWorkerClient,
};
use anyhow::Result;
use portia_core::CartridgeBank;
use serde_json::{json, Value};
use std::path::PathBuf;

/// One stateful Portia SQL subagent owned by the MCP server's fleet table.
pub struct ManagedSqlSubagent {
    pub agent_id: String,
    pub label: String,
    pub workspace: DbWorkspace,
    pub driver: LiveSqliteDailyDriver,
    pub worker: StdioQwenWorkerClient,
    pub tui_state: TwoPaneTuiState,
    pub state: SubagentRunState,
    pub default_max_turns: usize,
    pub task_count: usize,
    pub needs_session_reset: bool,
    pub unpatched_trunk: bool,
    pub has_loaded_manifest_file: bool,
    pub span_phase_banks: Vec<CartridgeBank>,
    pub span_captured_norms: Vec<Vec<f64>>,
}

impl ManagedSqlSubagent {
    /// Spawn a warm worker + open `LiveSqliteDailyDriver` across local SQLite, `:memory:`, or URL targets.
    pub fn spawn(
        agent_id: String,
        args: SpawnSubagentArgs,
        defaults: &McpServerCliArgs,
    ) -> Result<(Self, SubagentSpawnReceipt)> {
        let read_only = args.read_only.unwrap_or(false);
        let isolate_copy = args.isolate_db_copy.unwrap_or(false);
        let max_turns = args.max_turns.unwrap_or(64).max(1);
        let max_write_rows = args.max_write_rows.unwrap_or(100);
        let disambiguate = args.disambiguate_candidates.unwrap_or(false);
        let steward_cols = args.steward_columns.unwrap_or_default();

        let (workspace, mut driver) = resolve_workspace_and_open_driver(
            &args.db,
            isolate_copy,
            max_write_rows,
            read_only,
        )?;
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
        let unpatched_trunk = cartridge_path_buf
            .as_deref()
            .is_some_and(is_unpatched_base_cartridge_sentinel);
        let cart_label = resolve_default_cartridge_label_for_model(
            &normalized_model,
            cartridge_path_buf.as_deref(),
        );
        let tables = driver.inspect_schema()?;
        let working_db_display = workspace.working_db_display();
        let tui_state = TwoPaneTuiState::new(
            working_db_display.clone(),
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
            cartridge_path_buf.as_deref(),
            defaults.worker_cmd.as_deref(),
            &tui_state.cartridge_label,
            read_only,
            &launch_opts,
        )?;
        let mut has_loaded_manifest_file = defaults.worker_cmd.is_none() && !unpatched_trunk;
        if let Some(ref cart_path) = cartridge_path_buf {
            if !unpatched_trunk {
                worker.load_manifest_from_cartridge_path(cart_path)?;
                has_loaded_manifest_file = true;
            }
        }
        if let Some(layer) = args.capture_layer {
            worker.set_capture_layer(Some(layer));
        }

        let label = args
            .label
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| agent_id.clone());

        let receipt = SubagentSpawnReceipt {
            agent_id: agent_id.clone(),
            label: label.clone(),
            db_path: workspace.source_db_display(),
            working_db_path: working_db_display,
            isolated_db_copy: workspace.is_isolated_copy(),
            model: normalized_model,
            cartridge: cart_label,
            read_only,
            tables,
            state: "idle".to_string(),
        };

        let subagent = Self {
            agent_id,
            label,
            workspace,
            driver,
            worker,
            tui_state,
            state: SubagentRunState::Idle,
            default_max_turns: max_turns,
            task_count: 0,
            needs_session_reset: true,
            unpatched_trunk,
            has_loaded_manifest_file,
            span_phase_banks: Vec::new(),
            span_captured_norms: Vec::new(),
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
            "dialect": self.workspace.dialect_str(),
            "db_path": self.workspace.source_db_display(),
            "working_db_path": self.workspace.working_db_display(),
            "isolated_db_copy": self.workspace.is_isolated_copy(),
            "read_only": self.driver.is_read_only(),
            "state": self.state.slug(),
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
            "state": self.state.slug(),
            "total_tokens_in_kv": 0,
            "db_version": self.driver.db_version(),
        }))
    }

    /// Clear in-flight state prior to dropping the worker process and SQLite handle.
    pub fn shutdown(&mut self) {
        let _ = std::mem::take(&mut self.state);
    }
}
