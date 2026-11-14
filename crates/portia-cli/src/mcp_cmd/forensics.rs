//! Forensic context-window inspection (`dump_context_window`) for `ManagedSqlSubagent`.

use super::subagent::ManagedSqlSubagent;
use super::types::{
    ask_interaction_mode_slug, ask_prompt_kind_wire_str, pen_owner_wire_str, SubagentRunState,
};
use crate::tui::coalesce_cartridge_epochs_for_scale;
use crate::worker::format_live_schema_summary;
use anyhow::Result;
use portia_core::CartridgeBank;
use serde_json::{json, Value};

impl ManagedSqlSubagent {
    /// Build a complete forensic context-window dump (`spans`, `cartridge_epochs`,
    /// `concatenated_raw_context`, `runtime_provenance`, and `sqlite_state`).
    pub fn dump_context_window(
        &self,
        include_token_ids: bool,
        include_captured_norms: bool,
    ) -> Result<Value> {
        let scale = self.tui_state.model_scale_spec();
        let epochs: Vec<Value> =
            coalesce_cartridge_epochs_for_scale(&self.tui_state.context_spans, &scale)
                .into_iter()
                .map(|ep| {
                    json!({
                        "epoch_number": ep.epoch_number,
                        "turn_index": ep.turn_index,
                        "mounted_bank": ep.bank.wire_key(),
                        "previous_bank": ep.previous_bank.map(CartridgeBank::wire_key),
                        "token_start": ep.token_start,
                        "token_end": ep.token_end,
                        "token_count": ep.token_end.saturating_sub(ep.token_start),
                        "mount_reason": ep.mount_reason,
                        "summary_action": ep.summary_action,
                    })
                })
                .collect();

        let mut concatenated_raw_context = String::new();
        let mut spans_out = Vec::with_capacity(self.tui_state.context_spans.len());
        for (idx, span) in self.tui_state.context_spans.iter().enumerate() {
            concatenated_raw_context.push_str(&span.raw_text);
            let phase_bank = self
                .span_phase_banks
                .get(idx)
                .copied()
                .unwrap_or(span.consumer_bank);
            let mut obj = serde_json::Map::new();
            obj.insert("span_index".into(), json!(span.global_span_index));
            obj.insert("pen_owner".into(), json!(pen_owner_wire_str(span.pen)));
            obj.insert("mounted_bank".into(), json!(span.consumer_bank.wire_key()));
            obj.insert("phase_bank".into(), json!(phase_bank.wire_key()));
            obj.insert("token_start".into(), json!(span.token_start));
            obj.insert("token_end".into(), json!(span.token_end));
            obj.insert(
                "token_count".into(),
                json!(span.token_end.saturating_sub(span.token_start)),
            );
            if include_token_ids {
                obj.insert("token_ids".into(), json!(span.token_ids));
            }
            if include_captured_norms {
                let norms = self
                    .span_captured_norms
                    .get(idx)
                    .cloned()
                    .unwrap_or_default();
                obj.insert("captured_pre_mlp_l2_norms".into(), json!(norms));
            }
            obj.insert("raw_text".into(), json!(span.raw_text));
            spans_out.push(Value::Object(obj));
        }

        let pending_ask = match &self.state {
            SubagentRunState::Idle => Value::Null,
            SubagentRunState::AwaitingAskReply(s) => json!({
                "prompt_kind": ask_prompt_kind_wire_str(s.prompt_kind),
                "interaction_mode": ask_interaction_mode_slug(&s.interaction_mode),
                "question": s.question,
                "choices": s.choices,
                "context_hint": s.context_hint,
                "gui_form": s.gui_form,
            }),
        };
        let schema_summary = format_live_schema_summary(&self.driver)?;
        let fresh_tables = self.driver.inspect_schema()?;

        Ok(json!({
            "agent_id": self.agent_id,
            "label": self.label,
            "total_tokens_in_kv": self.tui_state.total_context_tokens,
            "cartridge_switch_count": self.tui_state.cartridge_switch_count,
            "task_count": self.task_count,
            "current_state": self.state.slug(),
            "pending_ask": pending_ask,
            "runtime_provenance": {
                "model": self.tui_state.model_name,
                "cartridge": self.tui_state.cartridge_label,
                "widened_slots": if self.unpatched_trunk { 0 } else { scale.widened_slots },
                "base_intermediate_size": scale.base_intermediate_size,
                "router_layer": scale.router_layer,
                "worker_provenance": self.worker.provenance,
            },
            "cartridge_epochs": epochs,
            "spans": spans_out,
            "concatenated_raw_context": concatenated_raw_context,
            "sqlite_state": {
                "db_path": self.workspace.source_db_path().display().to_string(),
                "working_db_path": self.workspace.working_db_path().display().to_string(),
                "isolated_db_copy": self.workspace.is_isolated_copy(),
                "read_only": self.driver.is_read_only(),
                "schema_summary": schema_summary,
                "tables": fresh_tables,
                "db_version": self.driver.db_version(),
                "steward_auth_state": self.driver.steward_auth().as_wire_str(),
            },
        }))
    }
}
