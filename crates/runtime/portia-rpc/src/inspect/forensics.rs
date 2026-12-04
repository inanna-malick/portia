//! Forensic context-window inspection (`session.inspect`) for `ManagedSqlSession`.

use super::epochs::coalesce_span_epochs;
use super::span_ledger::SessionSpanKind;
use crate::session::ManagedSqlSession;
use crate::types::{pen_owner_wire_str, SessionRunState};
use anyhow::Result;
use portia_core::CartridgeBank;
use portia_sql::format_live_schema_summary;
use serde_json::{json, Value};

impl ManagedSqlSession {
    /// Build a complete forensic context-window dump (`spans`, `cartridge_epochs`,
    /// `concatenated_raw_context`, `runtime_provenance`, and `sqlite_state`).
    pub fn inspect_context_window(
        &self,
        include_token_ids: bool,
        include_captured_norms: bool,
    ) -> Result<Value> {
        let scale = self.model_scale();
        let epochs: Vec<Value> = coalesce_span_epochs(&self.ledger.spans, scale)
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

        let mut spans_out = Vec::with_capacity(self.ledger.spans.len());
        for span in &self.ledger.spans {
            let mut obj = serde_json::Map::new();
            obj.insert("span_index".into(), json!(span.global_span_index));
            obj.insert("pen_owner".into(), json!(pen_owner_wire_str(span.pen)));
            obj.insert("mounted_bank".into(), json!(span.mounted_bank.wire_key()));
            obj.insert("phase_bank".into(), json!(span.phase_bank.wire_key()));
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
                obj.insert(
                    "captured_pre_mlp_l2_norms".into(),
                    json!(span.captured_norms),
                );
            }
            if let SessionSpanKind::RelayPenSpan { phase, .. } = span.kind {
                obj.insert("phase".into(), json!(phase));
            }
            obj.insert("raw_text".into(), json!(span.raw_text));
            spans_out.push(Value::Object(obj));
        }

        let pending_breakpoint = match &self.state {
            SessionRunState::Idle => Value::Null,
            SessionRunState::AwaitingAskReply(s) => serde_json::to_value(&s.breakpoint)?,
        };
        let schema_summary = format_live_schema_summary(&self.driver)?;
        let fresh_tables = self.driver.inspect_schema()?;

        Ok(json!({
            "session_id": self.session_id,
            "label": self.label,
            "total_tokens_in_kv": self.ledger.settled_token_count,
            "total_tokens_in_trace": self.ledger.total_context_tokens,
            "cartridge_switch_count": self.ledger.cartridge_switch_count,
            "task_count": self.task_count,
            "current_state": self.state.slug(),
            "pending_breakpoint": pending_breakpoint,
            "runtime_provenance": {
                "model": self.ledger.model_name,
                "architecture_profile": scale.architecture_profile,
                "cartridge": self.ledger.cartridge_label,
                "widened_slots": self.worker.mounted_cartridge().widened_slots(scale.widened_slots),
                "base_intermediate_size": scale.base_intermediate_size,
                "router_layer": scale.router_layer,
                "worker_provenance": self.worker.provenance(),
            },
            "cartridge_epochs": epochs,
            "spans": spans_out,
            "concatenated_raw_context": self.ledger.settled_context,
            "sqlite_state": {
                "dialect": self.driver.dialect().as_str(),
                "db_path": self.driver.backend().source_db_display(),
                "working_db_path": self.driver.backend().working_db_display(),
                "isolated_db_copy": self.driver.backend().is_isolated_copy(),
                "read_only": self.driver.is_read_only(),
                "yolo": self.driver.is_yolo(),
                "schema_summary": schema_summary,
                "tables": fresh_tables,
                "db_version": self.driver.db_version(),
                "write_confirm_state": self.driver.write_confirm_state().as_wire_str(),
            },
        }))
    }
}
