//! Annotated episode wire spans (`EpisodeWireSpan` / `AnnotatedSpan` / `EpisodeSpanKind`).

use crate::protocol::CapturedLayerState;
use portia_compiler::wire_layer::LayerMap;
use portia_core::relay::{BankResolutionPolicy, PenSpanRecord, RelayPhase};
use portia_core::{
    CartridgeBank, LayerIndex, LotlNormalizedWireChunk, Mode, PenOwner, PrefillSegmentKind,
    RouteTag,
};
use serde::{Deserialize, Serialize};

/// Structural classification of an [`EpisodeWireSpan`] recorded during live execution or replay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum EpisodeSpanKind {
    UserPromptSegment {
        turn_index: usize,
        segment: PrefillSegmentKind,
    },
    AssistantRelaySpan {
        turn_index: usize,
        span_index: usize,
        phase: RelayPhase,
    },
    AssistantCollapsedSpan {
        turn_index: usize,
        collapsed_index: usize,
    },
    ToolObservation {
        turn_index: usize,
        event_id: String,
        route: RouteTag,
    },
}

/// Canonical annotated wire span recorded by [`crate::episode_machine::EpisodeMachine`] and
/// emitted by [`crate::replay::emit_replay_spans_for_turn`] so live turns, MCP forensics, TUI
/// context views, and `beam_tree` KV/DeltaNet child replay share identical bank boundaries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpisodeWireSpan {
    pub kind: EpisodeSpanKind,
    pub pen: PenOwner,
    pub requested_bank: CartridgeBank,
    pub resolved_bank: CartridgeBank,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub producer_bank: Option<CartridgeBank>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inferred_mode: Option<Mode>,
    pub text: String,
    #[serde(default)]
    pub token_ids: Vec<u32>,
    #[serde(
        default,
        skip_serializing_if = "std::collections::BTreeMap::is_empty",
        with = "portia_compiler::wire_layer::keyed_by_layer"
    )]
    pub captured_layers: LayerMap<CapturedLayerState>,
}

/// Alias matching the Wave 7A architecture specification (`AnnotatedSpan`).
pub type AnnotatedSpan = EpisodeWireSpan;

impl EpisodeWireSpan {
    /// Normalize `self.text` into a [`LotlNormalizedWireChunk`] using `self.inferred_mode`.
    #[must_use]
    pub fn to_lotl_chunk(&self) -> LotlNormalizedWireChunk {
        match &self.kind {
            EpisodeSpanKind::UserPromptSegment { .. } => {
                LotlNormalizedWireChunk::from_user_prompt_envelope(&self.text)
            }
            EpisodeSpanKind::AssistantRelaySpan { .. }
            | EpisodeSpanKind::AssistantCollapsedSpan { .. }
            | EpisodeSpanKind::ToolObservation { .. } => {
                LotlNormalizedWireChunk::normalize(&self.text, self.inferred_mode)
            }
        }
    }

    /// Return the pre-MLP L2 norm at `layer` if captured on this span.
    #[must_use]
    pub fn captured_pre_mlp_l2_norm(&self, layer: usize) -> Option<f64> {
        self.captured_layers
            .get(&LayerIndex(layer))
            .map(CapturedLayerState::pre_mlp_l2_norm)
    }

    /// Lift a live [`PenSpanRecord`] from [`portia_core::relay::CompletedRelayTurn`] into an [`EpisodeWireSpan`].
    #[must_use]
    pub fn from_relay_pen_span(
        turn_index: usize,
        span_index: usize,
        turn_mode: Mode,
        span: &PenSpanRecord,
        bank_policy: &BankResolutionPolicy,
        captured_layers: LayerMap<CapturedLayerState>,
    ) -> Self {
        let requested_bank = span.requested_consumer_bank(turn_mode);
        let resolved_bank = bank_policy.resolve(requested_bank);
        let inferred_mode = match span.phase {
            RelayPhase::TurnOpenPrefill | RelayPhase::ModeLabel => None,
            RelayPhase::PostModePrefill
            | RelayPhase::PlanBody
            | RelayPhase::PostPlanPrefill
            | RelayPhase::PayloadBody
            | RelayPhase::TurnComplete => Some(turn_mode),
        };
        Self {
            kind: EpisodeSpanKind::AssistantRelaySpan {
                turn_index,
                span_index,
                phase: span.phase,
            },
            pen: span.pen,
            requested_bank,
            resolved_bank,
            producer_bank: span.producer_bank,
            inferred_mode,
            text: span.text.clone(),
            token_ids: span.token_ids.clone(),
            captured_layers,
        }
    }
}
