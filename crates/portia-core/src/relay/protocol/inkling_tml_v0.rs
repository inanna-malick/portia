//! `InklingTmlV0Protocol` — 1-RTT `GenerateSpan` native `tml_v0` `WireProtocol` (`ADR-01`, `ADR-06`).

use super::{RelayDispatchStyle, WireProtocol};
use crate::coords::{CapturedLayerState, LoopSiteCoord, SiteMap};
use crate::exo::{
    ExoChannel, RoutedSpanBranch, SnapshotId, ThinkingSpanSpec, TmlRouteTag, TmlToolCallWire,
};
use crate::machine::TurnCoalgebraStep;
use crate::relay::{BankResolutionPolicy, PenSpanRecord};
use crate::{CartridgeBank, CoreProtocolError};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Parsed semantic action produced at the end of an `InklingTmlV0Protocol` turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InklingTurnAction {
    ToolJson {
        channel: ExoChannel,
        call: TmlToolCallWire,
    },
    ToolText {
        channel: ExoChannel,
        source: String,
    },
    AssistantText {
        text: String,
    },
}

/// Declarative per-turn specification passed to `InklingTmlV0Protocol` (`ADR-03`, `ADR-06`, `ADR-08`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InklingTurnSpec {
    pub orient_bank: CartridgeBank,
    pub thinking_phase: Option<ThinkingSpanSpec>,
    pub routed_branches: Vec<RoutedSpanBranch>,
    pub save_pre_turn_snapshot: Option<SnapshotId>,
    pub save_post_turn_snapshot: Option<SnapshotId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capture_sites: Vec<LoopSiteCoord>,
    #[serde(default)]
    pub capture_residual: bool,
}

/// Raw worker reply payload consumed when completing an `InklingTmlV0Protocol` span turn (`ADR-03`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InklingSpanTurnOutput {
    pub selected_branch_id: String,
    pub thinking_token_ids: Vec<u32>,
    pub thinking_text: String,
    pub thinking_truncated: bool,
    pub thinking_stripped_from_kv: bool,
    pub header_token_ids: Vec<u32>,
    pub payload_token_ids: Vec<u32>,
    pub payload_text: String,
    pub close_token_ids: Vec<u32>,
    pub seq_len_after: usize,
    pub spans: Vec<PenSpanRecord>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "crate::coords::keyed_by_site"
    )]
    pub captured_sites: SiteMap<CapturedLayerState>,
}

/// Internal turn state owned by `RelayMachine<InklingTmlV0Protocol>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InklingRelayState {
    pub bank_resolution: BankResolutionPolicy,
    pub spec: Option<InklingTurnSpec>,
    pub spans: Vec<PenSpanRecord>,
}

/// Native `thinkingmachines/Inkling-2-Mini` `tml_v0` span-level protocol (`ADR-01`).
///
/// Enforces `PayloadBody -> Base` detach on `TOK_END_MESSAGE (200_010)` and `TurnComplete` seal
/// on `TOK_MODEL_END_SAMPLING (200_006)` with zero synthetic `<|unused_*|>` opcodes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InklingTmlV0Protocol;

impl InklingTmlV0Protocol {
    /// Validate and lower a worker `InklingSpanTurnOutput` into a `CompletedRelayTurn<Self>`.
    pub fn finalize_span_output(
        _bank_resolution: &BankResolutionPolicy,
        _spec: &InklingTurnSpec,
        _output: InklingSpanTurnOutput,
    ) -> Result<crate::relay::CompletedRelayTurn<Self>, CoreProtocolError> {
        todo!("@scaffold: Station 1")
    }
}

impl WireProtocol for InklingTmlV0Protocol {
    type ModeId = ExoChannel;
    type Route = TmlRouteTag;
    type Action = InklingTurnAction;
    type TurnSpec = InklingTurnSpec;
    type State = InklingRelayState;

    const DISPATCH_STYLE: RelayDispatchStyle = RelayDispatchStyle::SpanRpcRelay;

    fn initial_state(bank_resolution: BankResolutionPolicy) -> Self::State {
        InklingRelayState {
            bank_resolution,
            spec: None,
            spans: Vec::new(),
        }
    }

    fn begin_turn_coalgebra(
        _bank_resolution: BankResolutionPolicy,
        _spec: &Self::TurnSpec,
    ) -> TurnCoalgebraStep<Self> {
        todo!("@scaffold: Station 1")
    }

    fn verify_pen_schedule(_spans: &[PenSpanRecord]) -> Result<(), CoreProtocolError> {
        todo!("@scaffold: Station 1")
    }
}
