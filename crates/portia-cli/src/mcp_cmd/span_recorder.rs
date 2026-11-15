//! Exact `CartridgeBank` & BPE span projection from [`portia_runtime::EpisodeWireSpan`]
//! into [`TwoPaneTuiState`] for `ManagedSqlSubagent`.

use super::subagent::ManagedSqlSubagent;
use super::types::{CapturedSpanSample, PendingOodaTask};
use crate::tui::state::ContextSpanKind;
use crate::tui::InteractionItem;
use crate::worker::session_engine::sync_sql_driver_to_tui_turn;
use portia_core::{CartridgeBank, PenOwner};
use portia_runtime::{EpisodeSpanKind, EpisodeWireSpan};

pub(super) fn record_unique_bank(banks: &mut Vec<String>, bank: CartridgeBank) {
    let key = bank.wire_key();
    if !banks.iter().any(|b| b == key) {
        banks.push(key.to_string());
    }
}

fn span_captured_norms(span: &EpisodeWireSpan) -> Vec<f64> {
    span.captured_layers
        .values()
        .map(portia_runtime::CapturedLayerState::pre_mlp_l2_norm)
        .collect()
}

impl ManagedSqlSubagent {
    #[allow(clippy::too_many_arguments)]
    pub fn push_recorded_span(
        &mut self,
        kind: ContextSpanKind,
        pen: PenOwner,
        producer_bank: Option<CartridgeBank>,
        mounted_bank: CartridgeBank,
        phase_bank: CartridgeBank,
        raw_text: String,
        token_ids: Vec<u32>,
        captured_norms: Vec<f64>,
    ) {
        self.tui_state.push_context_span(
            kind,
            pen,
            producer_bank,
            mounted_bank,
            raw_text,
            token_ids,
        );
        self.captured_spans.push(CapturedSpanSample {
            phase_bank,
            captured_norms,
        });
    }

    pub fn clear_kv_tracking(&mut self) {
        self.tui_state.reset_kv_window_tracking();
        self.captured_spans.clear();
    }

    #[must_use]
    pub fn next_interaction_turn_index(&self) -> usize {
        self.tui_state
            .interactions
            .iter()
            .filter_map(|item| match item {
                InteractionItem::UserPrompt { turn_index, .. }
                | InteractionItem::AssistantTurn { turn_index, .. }
                | InteractionItem::Observation { turn_index, .. } => Some(*turn_index + 1),
                InteractionItem::HarnessNote { .. } => None,
            })
            .max()
            .unwrap_or(0)
    }

    /// Flush newly appended [`EpisodeMachine`] wire spans & executed observations into `tui_state`.
    pub(super) fn sync_episode_progress(&mut self, task: &mut PendingOodaTask) {
        let spans = task.machine.spans();
        for span in &spans[task.recorded_span_cursor..] {
            let kind = match &span.kind {
                EpisodeSpanKind::UserPromptSegment { turn_index, .. } => {
                    ContextSpanKind::UserPromptEnvelope {
                        turn_index: *turn_index,
                    }
                }
                EpisodeSpanKind::AssistantRelaySpan {
                    turn_index,
                    span_index,
                    phase,
                } => ContextSpanKind::RelayPenSpan {
                    turn_index: *turn_index,
                    span_index: *span_index,
                    phase: *phase,
                },
                EpisodeSpanKind::AssistantCollapsedSpan {
                    turn_index,
                    collapsed_index,
                } => ContextSpanKind::RelayPenSpan {
                    turn_index: *turn_index,
                    span_index: *collapsed_index,
                    phase: portia_core::relay::RelayPhase::TurnComplete,
                },
                EpisodeSpanKind::ToolObservation {
                    turn_index,
                    event_id,
                    route,
                } => ContextSpanKind::ToolResponseEnvelope {
                    turn_index: *turn_index,
                    event_id: event_id.clone(),
                    route: *route,
                },
            };
            record_unique_bank(&mut task.task_mounted_banks, span.resolved_bank);
            let norms = span_captured_norms(span);
            self.push_recorded_span(
                kind,
                span.pen,
                span.producer_bank,
                span.resolved_bank,
                span.requested_bank,
                span.text.clone(),
                span.token_ids.clone(),
                norms,
            );
        }
        task.recorded_span_cursor = spans.len();

        let events = task.machine.events();
        for ev in &events[task.synced_event_cursor..] {
            sync_sql_driver_to_tui_turn(&self.driver, ev.mode, &ev.observation, &mut self.tui_state);
        }
        task.synced_event_cursor = events.len();
    }
}
