//! AoS `CartridgeBank` & BPE span ledger (`SessionContextLedger`) for `ManagedSqlSession`
//! (`|Type| == |ValidStates|`, zero parallel `Vec`s).

use crate::session::ManagedSqlSession;
use crate::types::PendingOodaTask;
use portia_core::relay::RelayPhase;
use portia_core::{CartridgeBank, PenOwner, RouteTag};
use portia_runtime::{EpisodeSpanKind, EpisodeWireSpan};

/// Semantic role of a span in the active execution trace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionSpanKind {
    EnvironmentSocket {
        turn_index: usize,
    },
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
            Self::EnvironmentSocket { turn_index }
            | Self::UserPromptEnvelope { turn_index }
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
    pub spans: Vec<RecordedContextSpan>,
    pub total_context_tokens: usize,
    pub settled_context: String,
    pub settled_token_count: usize,
    pub cartridge_switch_count: usize,
    pub last_mounted_bank: Option<CartridgeBank>,
    pub next_turn_index: usize,
}

impl SessionContextLedger {
    #[must_use]
    pub fn new(
        model_name: impl Into<String>,
        cartridge_label: impl Into<String>,
    ) -> Self {
        Self {
            model_name: model_name.into(),
            cartridge_label: cartridge_label.into(),
            spans: Vec::new(),
            total_context_tokens: 0,
            settled_context: String::new(),
            settled_token_count: 0,
            cartridge_switch_count: 0,
            last_mounted_bank: None,
            next_turn_index: 0,
        }
    }

    pub fn clear_kv_tracking(&mut self) {
        self.spans.clear();
        self.total_context_tokens = 0;
        self.settled_context.clear();
        self.settled_token_count = 0;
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

fn record_unique_bank(banks: &mut Vec<String>, bank: CartridgeBank) {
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

    /// Record newly appended episode wire spans in the session ledger.
    pub(crate) fn sync_episode_progress(&mut self, task: &mut PendingOodaTask) {
        let spans = task.machine.spans();
        for span in &spans[task.recorded_span_cursor..] {
            let kind = match &span.kind {
                EpisodeSpanKind::EnvironmentSocket { turn_index, .. } => {
                    SessionSpanKind::EnvironmentSocket {
                        turn_index: *turn_index,
                    }
                }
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

        let settled = task.machine.settled_spans();
        for span in &settled[task.settled_span_cursor..] {
            self.ledger.settled_context.push_str(&span.text);
            self.ledger.settled_token_count += span.token_ids.len();
        }
        task.settled_span_cursor = settled.len();
    }
}

/// Build a shell trace with the active relay schedule and the committed, acknowledged KV tail.
pub fn make_turn_trace_json(
    turn_index: usize,
    state_before: u64,
    event: &portia_runtime::SessionEvent<portia_sql::DriverObservation>,
    gen_turn: portia_core::relay::CompletedRelayTurn,
    requested_banks: &[portia_core::CartridgeBank],
    settled_spans: &[EpisodeWireSpan],
    observation_span: Option<&portia_runtime::EpisodeWireSpan>,
) -> anyhow::Result<serde_json::Value> {
    anyhow::ensure!(
        settled_spans.len() == portia_runtime::SETTLED_ASSISTANT_TURN_SPAN_COUNT
            && settled_spans.iter().all(|span| span.text.is_empty() || !span.token_ids.is_empty()),
        "executed turn {turn_index} has no complete acknowledged settled history"
    );
    let spans = trace_spans(&gen_turn.spans, requested_banks)?;
    Ok(serde_json::json!({
        "event": "turn",
        "turn_index": turn_index,
        "state_version_before": state_before,
        "session_event": event,
        "full_wire_text": gen_turn.full_wire_text,
        "spans": spans,
        "settled_spans": settled_spans,
        "observation_wire": observation_span.map(|s| &s.text),
        "observation_span": observation_span,
    }))
}

fn trace_spans(
    spans: &[portia_core::relay::PenSpanRecord],
    requested_banks: &[CartridgeBank],
) -> anyhow::Result<Vec<serde_json::Value>> {
    anyhow::ensure!(
        spans.len() == requested_banks.len(),
        "turn trace has {} spans but {} requested banks",
        spans.len(),
        requested_banks.len()
    );
    Ok(spans
        .iter()
        .zip(requested_banks)
        .map(|(span, requested)| {
            let mut record = serde_json::json!(span);
            record["requested_bank"] = serde_json::json!(requested);
            record
        })
        .collect())
}

#[test]
fn trace_spans_rejects_mismatch_in_either_direction() {
    let span = portia_core::relay::PenSpanRecord {
        thinking_budget_forced: false,
        step_index: 0,
        phase: RelayPhase::TurnOpenPrefill,
        pen: PenOwner::HarnessPen,
        producer_bank: None,
        consumer_bank: CartridgeBank::Base,
        text: String::new(),
        token_ids: vec![],
    };
    let span = std::slice::from_ref(&span);
    let banks = [CartridgeBank::Base];
    assert!(trace_spans(&[], &banks).is_err());
    assert!(trace_spans(span, &[]).is_err());
    assert_eq!(
        trace_spans(span, &banks).unwrap()[0]["requested_bank"],
        serde_json::json!(banks[0])
    );
}
