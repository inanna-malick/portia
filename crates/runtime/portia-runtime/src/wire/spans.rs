//! Annotated episode wire spans (`EpisodeWireSpan` / `EpisodeSpanKind`).

use crate::stdio_client::CapturedLayerState;
use portia_core::coords::{LayerMap, SiteMap};
use portia_core::relay::{PenSpanRecord, RelayPhase};
use portia_core::{
    CartridgeBank, LayerIndex, NormalizedWireChunk, Mode, PenOwner, PrefillSegmentKind,
    RouteTag,
};
use serde::{Deserialize, Serialize};

/// Structural classification of an [`EpisodeWireSpan`] recorded during live execution or replay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum EpisodeSpanKind {
    EnvironmentSocket {
        turn_index: usize,
        socket: portia_sql_types::SqlSessionSocket,
    },
    UserPromptSegment {
        turn_index: usize,
        segment: PrefillSegmentKind,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        access_change: Option<portia_sql_types::SessionAccessMode>,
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

/// Canonical annotated wire span recorded by [`crate::episode::EpisodeMachine`] and
/// emitted by [`super::emit_replay_spans_for_turn`] so live turns, RPC forensics, TUI
/// context views, and `beam_tree` KV/DeltaNet child replay share identical bank boundaries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpisodeWireSpan {
    /// This span contains the harness-owned closing token of a capped Post thought.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub thinking_budget_forced: bool,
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
        with = "portia_core::coords::keyed_by_layer"
    )]
    pub captured_layers: LayerMap<CapturedLayerState>,
    #[serde(
        default,
        skip_serializing_if = "std::collections::BTreeMap::is_empty",
        with = "portia_core::coords::keyed_by_site"
    )]
    pub captured_sites: SiteMap<CapturedLayerState>,
}

impl EpisodeWireSpan {
    /// Extend a KV identity with the consumed (resolved bank, BPE token) sequence.
    /// Private event IDs, captures, and physical span splits do not change that identity.
    /// A nonempty span without token IDs cannot witness an exact model prefix.
    pub fn hash_consumed_tokens(&self, digest: &mut sha2::Sha256) -> Option<usize> {
        use std::io::Write;
        if self.token_ids.is_empty() && !self.text.is_empty() {
            return None;
        }
        for token in &self.token_ids {
            writeln!(digest, "{}\t{}", self.resolved_bank.wire_key(), token)
                .expect("SHA-256 accepts arbitrary bytes");
        }
        Some(self.token_ids.len())
    }


    /// Normalize `self.text` into a [`NormalizedWireChunk`] using `self.inferred_mode`.
    #[must_use]
    pub fn to_wire_chunk(&self) -> NormalizedWireChunk {
        match &self.kind {
            EpisodeSpanKind::EnvironmentSocket { .. }
            | EpisodeSpanKind::UserPromptSegment { .. }
            | EpisodeSpanKind::AssistantRelaySpan { .. }
            | EpisodeSpanKind::AssistantCollapsedSpan { .. } => {
                NormalizedWireChunk::from_user_prompt_envelope(&self.text)
            }
            EpisodeSpanKind::ToolObservation { .. } => {
                NormalizedWireChunk::normalize(&self.text, self.inferred_mode)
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
        turn_mode: impl Into<Option<Mode>>,
        span: &PenSpanRecord,
        requested_bank: CartridgeBank,
        captured_layers: LayerMap<CapturedLayerState>,
    ) -> Self {
        let inferred_mode = match span.phase {
            RelayPhase::TurnOpenPrefill
            | RelayPhase::ThinkingBody
            | RelayPhase::PostThinkingPrefill
            | RelayPhase::ModeLabel => None,
            RelayPhase::PostModePrefill
            | RelayPhase::PlanBody
            | RelayPhase::PostPlanPrefill
            | RelayPhase::PayloadBody
            | RelayPhase::TurnComplete => turn_mode.into(),
        };
        Self {
            thinking_budget_forced: span.thinking_budget_forced,
            kind: EpisodeSpanKind::AssistantRelaySpan {
                turn_index,
                span_index,
                phase: span.phase,
            },
            pen: span.pen,
            requested_bank,
            resolved_bank: span.consumer_bank,
            producer_bank: span.producer_bank,
            inferred_mode,
            text: span.text.clone(),
            token_ids: span.token_ids.clone(),
            captured_layers,
            captured_sites: SiteMap::new(),
        }
    }
}
