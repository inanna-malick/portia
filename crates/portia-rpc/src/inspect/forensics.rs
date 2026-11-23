//! Forensic context-window inspection (`session.inspect`) for `ManagedSqlSession`.

use super::scale_profile::ModelScaleSpec;
use super::span_ledger::{RecordedContextSpan, SessionSpanKind};
use crate::session::ManagedSqlSession;
use crate::types::{pen_owner_wire_str, SessionRunState};
use anyhow::Result;
use portia_core::relay::RelayPhase;
use portia_core::CartridgeBank;
use portia_sql::format_live_schema_summary;
use serde_json::{json, Value};

struct CoalescedSessionEpoch<'a> {
    epoch_number: usize,
    turn_index: usize,
    bank: CartridgeBank,
    previous_bank: Option<CartridgeBank>,
    token_start: usize,
    token_end: usize,
    mount_reason: String,
    summary_action: String,
    spans: Vec<&'a RecordedContextSpan>,
}

fn truncate_preview(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let prefix: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{prefix}…")
    }
}

fn describe_mount_trigger(
    first_span: &RecordedContextSpan,
    prev_bank: Option<CartridgeBank>,
    scale: &ModelScaleSpec,
) -> String {
    match (&first_span.kind, first_span.mounted_bank) {
        (SessionSpanKind::UserPromptEnvelope { turn_index }, CartridgeBank::Base) => {
            format!("Turn {turn_index} open: Prefilled user prompt under Base W_0")
        }
        (
            SessionSpanKind::UserPromptEnvelope { turn_index },
            CartridgeBank::PrefillSegment(seg),
        ) => format!(
            "Turn {turn_index} open: Prefilled user prompt segment under {}",
            seg.wire_key()
        ),
        (
            SessionSpanKind::RelayPenSpan {
                turn_index,
                phase: RelayPhase::TurnOpenPrefill,
                ..
            },
            CartridgeBank::OrientTrunk,
        ) => format!(
            "Turn {turn_index} @ '[MODE:': Mounted OrientTrunk {} router slots",
            scale.format_orient_slots()
        ),
        (
            SessionSpanKind::RelayPenSpan {
                turn_index,
                phase: RelayPhase::PostModePrefill | RelayPhase::PlanBody,
                ..
            },
            CartridgeBank::ModePlan(mode),
        ) => format!(
            "Turn {turn_index} @ '\\nPlan:' (after '{}]'): Switched {:?} -> ModePlan({})",
            mode.as_str(),
            prev_bank.unwrap_or(CartridgeBank::OrientTrunk),
            mode.as_str()
        ),
        (
            SessionSpanKind::RelayPenSpan {
                turn_index,
                phase: RelayPhase::PostModePrefill,
                ..
            },
            CartridgeBank::ModePayload(mode),
        ) => format!(
            "Turn {turn_index} @ '\\n' (tid=198 after '{}]'): Switched {:?} -> ModePayload({}) ({})",
            mode.as_str(),
            prev_bank.unwrap_or(CartridgeBank::OrientTrunk),
            mode.as_str(),
            scale.format_payload_slots()
        ),
        (
            SessionSpanKind::RelayPenSpan {
                turn_index,
                phase: RelayPhase::PostPlanPrefill,
                ..
            },
            CartridgeBank::ModePayload(mode),
        ) => format!(
            "Turn {turn_index} @ '</think>': Switched {:?} -> ModePayload({}) ({})",
            prev_bank.unwrap_or(CartridgeBank::Base),
            mode.as_str(),
            scale.format_payload_slots()
        ),
        (
            SessionSpanKind::RelayPenSpan {
                turn_index,
                phase: RelayPhase::TurnComplete,
                ..
            },
            CartridgeBank::Base,
        ) => format!(
            "Turn {turn_index} @ closing route tag: Detached {:?} -> Base W_0 for <|im_end|>",
            prev_bank.unwrap_or(CartridgeBank::Base)
        ),
        (
            SessionSpanKind::ToolResponseEnvelope {
                turn_index,
                event_id,
                ..
            },
            CartridgeBank::Base,
        ) => format!(
            "Turn {turn_index} obs {event_id}: Consumed <tool_response> into KV/DeltaNet under Base W_0"
        ),
        (
            SessionSpanKind::ToolResponseEnvelope {
                turn_index,
                event_id,
                ..
            },
            CartridgeBank::PrefillSegment(seg),
        ) => format!(
            "Turn {turn_index} obs {event_id}: Consumed <tool_response> into KV/DeltaNet under {}",
            seg.wire_key()
        ),
        (_, CartridgeBank::Base) => "Mounted Base".to_string(),
        (_, CartridgeBank::OrientTrunk) => {
            format!("Mounted OrientTrunk ({})", scale.format_orient_slots())
        }
        (_, CartridgeBank::ModePlan(mode)) => format!("Mounted ModePlan({})", mode.as_str()),
        (_, CartridgeBank::ModePayload(mode)) => format!(
            "Mounted ModePayload({}) ({})",
            mode.as_str(),
            scale.format_payload_slots()
        ),
        (_, CartridgeBank::RoleStance(role)) => format!("Mounted {}", role.wire_key()),
        (_, CartridgeBank::ExoPlan(ch)) => format!("Mounted ExoPlan({})", ch.as_str()),
        (_, CartridgeBank::ExoPayload(ch)) => format!("Mounted ExoPayload({})", ch.as_str()),
        (_, CartridgeBank::PrefillSegment(seg)) => format!("Mounted {}", seg.wire_key()),
    }
}

fn describe_epoch_summary(spans: &[&RecordedContextSpan], bank: CartridgeBank) -> String {
    match bank {
        CartridgeBank::OrientTrunk => spans
            .iter()
            .find(|s| {
                matches!(
                    s.kind,
                    SessionSpanKind::RelayPenSpan {
                        phase: RelayPhase::ModeLabel,
                        ..
                    }
                )
            })
            .map_or_else(
                || "Prefilled '[MODE:' under OrientTrunk".to_string(),
                |s| {
                    format!(
                        "Prefilled '[MODE:' (H=0) -> RouterPen emitted '{}'",
                        s.raw_text.trim()
                    )
                },
            ),
        CartridgeBank::ModePlan(mode) => {
            format!("ModePlan({}) <think> planning active", mode.as_str())
        }
        CartridgeBank::PrefillSegment(seg) => {
            format!("{} ASID prefill stamp active", seg.wire_key())
        }
        CartridgeBank::RoleStance(role) => format!("{} posture active", role.wire_key()),
        CartridgeBank::ExoPlan(ch) => format!("ExoPlan({}) active", ch.as_str()),
        CartridgeBank::ExoPayload(ch) => format!("ExoPayload({}) active", ch.as_str()),
        CartridgeBank::ModePayload(mode) => {
            let (mut plan_p, mut pay_p) = (String::new(), String::new());
            for s in spans {
                if let SessionSpanKind::RelayPenSpan { phase, .. } = s.kind {
                    if phase == RelayPhase::PlanBody {
                        plan_p = s.raw_text.trim().to_string();
                    } else if phase == RelayPhase::PayloadBody {
                        pay_p = s.raw_text.lines().next().unwrap_or("").trim().to_string();
                    }
                }
            }
            if !pay_p.is_empty() {
                format!(
                    "{}: Plan {:?} -> {:?}",
                    mode.as_str(),
                    truncate_preview(&plan_p, 24),
                    truncate_preview(&pay_p, 34)
                )
            } else {
                format!("ModePayload({}) active", mode.as_str())
            }
        }
        CartridgeBank::Base => {
            if spans
                .iter()
                .any(|s| matches!(s.kind, SessionSpanKind::UserPromptEnvelope { .. }))
            {
                "User prompt prefill under Base W_0 (0 active slots)".to_string()
            } else if spans
                .iter()
                .any(|s| matches!(s.kind, SessionSpanKind::ToolResponseEnvelope { .. }))
            {
                "Turn close <|im_end|> + SQL <tool_response> prefill (0 active slots)".to_string()
            } else {
                "Turn close <|im_end|> under un-steered Base W_0".to_string()
            }
        }
    }
}

fn coalesce_session_epochs<'a>(
    spans: &'a [RecordedContextSpan],
    scale: &ModelScaleSpec,
) -> Vec<CoalescedSessionEpoch<'a>> {
    let mut epochs: Vec<CoalescedSessionEpoch<'a>> = Vec::new();
    for span in spans {
        let span_turn = span.kind.turn_index();
        if epochs
            .last()
            .is_some_and(|last| last.bank == span.mounted_bank && last.turn_index == span_turn)
        {
            let last = epochs.last_mut().expect("checked non-empty");
            last.token_end = span.token_end;
            last.spans.push(span);
            last.summary_action = describe_epoch_summary(&last.spans, last.bank);
        } else {
            let prev_bank = epochs.last().map(|e| e.bank);
            let epoch_number = epochs.len() + 1;
            let mount_reason = describe_mount_trigger(span, prev_bank, scale);
            let sub_spans = vec![span];
            let summary_action = describe_epoch_summary(&sub_spans, span.mounted_bank);
            epochs.push(CoalescedSessionEpoch {
                epoch_number,
                turn_index: span_turn,
                bank: span.mounted_bank,
                previous_bank: prev_bank,
                token_start: span.token_start,
                token_end: span.token_end,
                mount_reason,
                summary_action,
                spans: sub_spans,
            });
        }
    }
    epochs
}

impl ManagedSqlSession {
    /// Build a complete forensic context-window dump (`spans`, `cartridge_epochs`,
    /// `concatenated_raw_context`, `runtime_provenance`, and `sqlite_state`).
    pub fn inspect_context_window(
        &self,
        include_token_ids: bool,
        include_captured_norms: bool,
    ) -> Result<Value> {
        let scale =
            ModelScaleSpec::resolve(&self.ledger.model_name, &self.ledger.cartridge_label);
        let epochs: Vec<Value> = coalesce_session_epochs(&self.ledger.spans, &scale)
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
        let mut spans_out = Vec::with_capacity(self.ledger.spans.len());
        for span in &self.ledger.spans {
            concatenated_raw_context.push_str(&span.raw_text);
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
            "total_tokens_in_kv": self.ledger.total_context_tokens,
            "cartridge_switch_count": self.ledger.cartridge_switch_count,
            "task_count": self.task_count,
            "current_state": self.state.slug(),
            "pending_breakpoint": pending_breakpoint,
            "runtime_provenance": {
                "model": self.ledger.model_name,
                "cartridge": self.ledger.cartridge_label,
                "widened_slots": self.worker.mounted_cartridge().widened_slots(scale.widened_slots),
                "base_intermediate_size": scale.base_intermediate_size,
                "router_layer": scale.router_layer,
                "worker_provenance": self.worker.provenance,
            },
            "cartridge_epochs": epochs,
            "spans": spans_out,
            "concatenated_raw_context": concatenated_raw_context,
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
