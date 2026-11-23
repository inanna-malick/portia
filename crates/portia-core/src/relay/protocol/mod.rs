//! Generic `WireProtocol` abstraction unifying token-stepped `QwenChatMlProtocol` (`[MODE:`
//! straddled-BPE relay) and 1-RTT span-level `InklingTmlV0Protocol` (`tml_v0` control tokens, `ADR-01`).

pub mod inkling_tml_v0;
pub mod qwen_chatml;

pub use inkling_tml_v0::{
    InklingSpanTurnOutput, InklingTmlV0Protocol, InklingTurnAction, InklingTurnSpec,
};
pub use qwen_chatml::QwenChatMlProtocol;

use super::{BankResolutionPolicy, CompletedRelayTurn, PenSpanRecord};
use crate::CoreProtocolError;
use serde::de::DeserializeOwned;
use serde::Serialize;
use std::fmt;

/// Execution transport granularity of a [`WireProtocol`] (`ADR-01`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelayDispatchStyle {
    /// Per-token `SampleToken` + `ConsumeToken` stepping for straddled-BPE delimiters (`Qwen3.5`).
    TokenSteppedRelay,
    /// Single-RTT GPU `GenerateSpan` execution over non-straddling control tokens (`Inkling tml_v0`).
    SpanRpcRelay,
}

/// Protocol spine parameterizing `RelayMachine<P>`, `TurnCoalgebraStep<P>`, `EpistemicDomainEnv<P>`,
/// and `EpisodeMachine<Obs, P>` (`ADR-01`, `ADR-05`).
pub trait WireProtocol: Clone + fmt::Debug + PartialEq + Eq + 'static {
    type ModeId: Copy
        + Clone
        + fmt::Debug
        + PartialEq
        + Eq
        + Ord
        + std::hash::Hash
        + Serialize
        + DeserializeOwned;
    type Route: Copy
        + Clone
        + fmt::Debug
        + PartialEq
        + Eq
        + std::hash::Hash
        + Serialize
        + DeserializeOwned;
    type Action: Clone + fmt::Debug + PartialEq + Eq + Serialize + DeserializeOwned;
    type TurnSpec: Clone + fmt::Debug + PartialEq + Eq;
    type State: Clone + fmt::Debug + PartialEq + Eq;

    const DISPATCH_STYLE: RelayDispatchStyle;

    /// Construct the initial protocol state for a turn under `bank_resolution`.
    fn initial_state(bank_resolution: BankResolutionPolicy) -> Self::State;

    /// Open a pure `TurnCoalgebraStep<Self>` from `spec` and `bank_resolution` (`ADR-05`).
    fn begin_turn_coalgebra(
        bank_resolution: BankResolutionPolicy,
        spec: &Self::TurnSpec,
    ) -> crate::machine::TurnCoalgebraStep<Self>;

    /// Verify single-pen ownership and bank-detach laws across a completed turn's `spans`.
    fn verify_pen_schedule(spans: &[PenSpanRecord]) -> Result<(), CoreProtocolError>;
}

/// Verify `spans` against protocol `P`'s single-pen schedule DFA (`ADR-01`).
pub fn verify_protocol_pen_schedule<P: WireProtocol>(
    spans: &[PenSpanRecord],
) -> Result<(), CoreProtocolError> {
    P::verify_pen_schedule(spans)
}

/// Alias preserving source compatibility for Qwen callers referring to `CompletedQwenTurn`.
pub type CompletedQwenRelayTurn = CompletedRelayTurn<QwenChatMlProtocol>;
