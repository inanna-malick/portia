//! AoS `CartridgeBank` & BPE span ledger (`SessionContextLedger`) for `ManagedSqlSession`
//! (`|Type| == |ValidStates|`, zero parallel `Vec`s).

use super::session::ManagedSqlSession;
use super::types::PendingOodaTask;
use portia_core::relay::RelayPhase;
use portia_core::{CartridgeBank, Mode, PenOwner, RouteTag};
use portia_runtime::{EpisodeSpanKind, EpisodeWireSpan};
use portia_sql::TableSchemaInfo;

/// Semantic role of a recorded wire span in a session's live KV/DeltaNet context window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionSpanKind {
    UserPromptEnvelope {
        turn_index: usize,
    },
    RelayPenSpan {
        turn_index: usize,
        span_index: usize,
        phase: RelayPhase,
    },
    ToolResponseEnvelope {
        turn_index: usize,
        event_id: String,
        route: RouteTag,
    },
}

impl SessionSpanKind {
    #[must_use]
    pub const fn turn_index(&self) -> usize {
        match self {
            Self::UserPromptEnvelope { turn_index }
            | Self::RelayPenSpan { turn_index, .. }
            | Self::ToolResponseEnvelope { turn_index, .. } => *turn_index,
        }
    }
}

/// AoS span record combining wire text, BPE token coordinates, `CartridgeBank` provenance,
/// and optional pre-MLP L2 norms in a single invariant-preserving struct.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordedContextSpan {
    pub global_span_index: usize,
    pub kind: SessionSpanKind,
    pub pen: PenOwner,
    pub producer_bank: Option<CartridgeBank>,
    pub mounted_bank: CartridgeBank,
    pub phase_bank: CartridgeBank,
    pub token_start: usize,
    pub token_end: usize,
    pub token_ids: Vec<u32>,
    pub raw_text: String,
    pub captured_norms: Vec<f64>,
}

/// Context-window and schema ledger owned by one [`ManagedSqlSession`].
#[derive(Debug, Clone)]
pub struct SessionContextLedger {
    pub model_name: String,
    pub cartridge_label: String,
    pub tables: Vec<TableSchemaInfo>,
    pub confirm_columns: Vec<String>,
    pub candidate_disambiguation_enabled: bool,
    pub spans: Vec<RecordedContextSpan>,
    pub total_context_tokens: usize,
    pub cartridge_switch_count: usize,
    pub last_mounted_bank: Option<CartridgeBank>,
    pub next_turn_index: usize,
}

impl SessionContextLedger {
    #[must_use]
    pub fn new(
        model_name: impl Into<String>,
        cartridge_label: impl Into<String>,
        tables: Vec<TableSchemaInfo>,
        confirm_columns: Vec<String>,
        candidate_disambiguation_enabled: bool,
    ) -> Self {
        Self {
            model_name: model_name.into(),
            cartridge_label: cartridge_label.into(),
            tables,
            confirm_columns,
            candidate_disambiguation_enabled,
            spans: Vec::new(),
            total_context_tokens: 0,
            cartridge_switch_count: 0,
            last_mounted_bank: None,
            next_turn_index: 0,
        }
    }

    pub fn clear_kv_tracking(&mut self) {
        self.spans.clear();
        self.total_context_tokens = 0;
        self.cartridge_switch_count = 0;
        self.last_mounted_bank = None;
        self.next_turn_index = 0;
    }
}

fn estimate_token_count(text: &str) -> usize {
    if text.is_empty() {
        0
    } else {
        text.len().div_ceil(4).max(1)
    }
}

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

impl ManagedSqlSession {
    #[allow(clippy::too_many_arguments)]
    pub fn push_recorded_span(
        &mut self,
        kind: SessionSpanKind,
        pen: PenOwner,
        producer_bank: Option<CartridgeBank>,
        mounted_bank: CartridgeBank,
        phase_bank: CartridgeBank,
        raw_text: String,
        token_ids: Vec<u32>,
        captured_norms: Vec<f64>,
    ) {
        if let Some(prev) = self.ledger.last_mounted_bank {
            if prev != mounted_bank {
                self.ledger.cartridge_switch_count += 1;
            }
        }
        self.ledger.last_mounted_bank = Some(mounted_bank);

        let token_count = if token_ids.is_empty() {
            estimate_token_count(&raw_text)
        } else {
            token_ids.len()
        };
        let token_start = self.ledger.total_context_tokens;
        let token_end = token_start + token_count;
        self.ledger.total_context_tokens = token_end;
        self.ledger.next_turn_index = self.ledger.next_turn_index.max(kind.turn_index() + 1);

        let global_span_index = self.ledger.spans.len();
        self.ledger.spans.push(RecordedContextSpan {
            global_span_index,
            kind,
            pen,
            producer_bank,
            mounted_bank,
            phase_bank,
            token_start,
            token_end,
            token_ids,
            raw_text,
            captured_norms,
        });
    }

    pub fn clear_kv_tracking(&mut self) {
        self.ledger.clear_kv_tracking();
    }

    #[must_use]
    pub const fn next_interaction_turn_index(&self) -> usize {
        self.ledger.next_turn_index
    }

    /// Flush newly appended [`EpisodeMachine`] wire spans & executed observations into `ledger`.
    pub(super) fn sync_episode_progress(&mut self, task: &mut PendingOodaTask) {
        let spans = task.machine.spans();
        for span in &spans[task.recorded_span_cursor..] {
            let kind = match &span.kind {
                EpisodeSpanKind::UserPromptSegment { turn_index, .. } => {
                    SessionSpanKind::UserPromptEnvelope {
                        turn_index: *turn_index,
                    }
                }
                EpisodeSpanKind::AssistantRelaySpan {
                    turn_index,
                    span_index,
                    phase,
                } => SessionSpanKind::RelayPenSpan {
                    turn_index: *turn_index,
                    span_index: *span_index,
                    phase: *phase,
                },
                EpisodeSpanKind::AssistantCollapsedSpan {
                    turn_index,
                    collapsed_index,
                } => SessionSpanKind::RelayPenSpan {
                    turn_index: *turn_index,
                    span_index: *collapsed_index,
                    phase: RelayPhase::TurnComplete,
                },
                EpisodeSpanKind::ToolObservation {
                    turn_index,
                    event_id,
                    route,
                } => SessionSpanKind::ToolResponseEnvelope {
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
            if ev.mode == Mode::Write && ev.observation.ok {
                if let Ok(fresh) = self.driver.inspect_schema() {
                    self.ledger.tables = fresh;
                }
            }
        }
        task.synced_event_cursor = events.len();
    }
}
