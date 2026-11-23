//! Generic indexed-continuation coalgebra (`ADR-05`: `Logic ⊥ Driver`, `|Type| == |ValidStates|`).
//!
//! Each `TurnCoalgebraStep<P>` variant pairs a pure demand value (`PrefillDemand`,
//! `SampleTokenDemand`, `ConsumeTokenDemand`, `GenerateSpanDemand`) with a stack-allocated linear
//! continuation token implementing [`IndexedContinuation<Reply>`] strictly for that arm's matching
//! reply type (`0` `Box<dyn Fn>`, `0` impossible `(State, Reply)` runtime cross-arms).

use crate::exo::{RoutedSpanBranch, SnapshotId, ThinkingSpanSpec};
use crate::relay::protocol::{InklingSpanTurnOutput, WireProtocol};
use crate::relay::{CompletedRelayTurn, RelayPhase};
use crate::{
    CartridgeBank, CoreProtocolError, GrammarCartridgeSpec, KvPrefillDisposition,
    LotlNormalizedWireChunk, PenOwner,
};
use serde::{Deserialize, Serialize};

/// Linear continuation token accepting *only* the exact `Reply` type matching its emitted request.
pub trait IndexedContinuation<Reply>: Sized {
    type Step;
    type Error: std::error::Error;

    fn resume(self, reply: Reply) -> Result<Self::Step, Self::Error>;
}

/// Pure `HarnessPen` prefill demand emitted by [`TurnCoalgebraStep::Prefill`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillDemand {
    pub requested_bank: CartridgeBank,
    pub resolved_bank: CartridgeBank,
    pub pen: PenOwner,
    pub chunk: LotlNormalizedWireChunk,
    pub kv_disposition: KvPrefillDisposition,
}

/// Reply token matching [`PrefillDemand`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillReply {
    pub token_ids: Vec<u32>,
}

/// Pure per-token sample demand emitted by [`TurnCoalgebraStep::SampleToken`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SampleTokenDemand {
    pub requested_bank: CartridgeBank,
    pub resolved_bank: CartridgeBank,
    pub pen: PenOwner,
    pub phase: RelayPhase,
    pub allowed_token_ids: Option<Vec<u32>>,
    pub grammar_spec: Option<GrammarCartridgeSpec>,
}

/// Reply token matching [`SampleTokenDemand`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SampleTokenReply {
    pub token_id: u32,
    pub token_piece: String,
    pub token_ids: Vec<u32>,
}

/// Pure per-token KV-consume demand emitted by [`TurnCoalgebraStep::ConsumeToken`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsumeTokenDemand {
    pub requested_bank: CartridgeBank,
    pub resolved_bank: CartridgeBank,
    pub pen: PenOwner,
    pub token_id: u32,
}

/// Reply token matching [`ConsumeTokenDemand`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsumeTokenReply {
    pub token_ids: Vec<u32>,
}

/// Pure 1-RTT span generation demand emitted by [`TurnCoalgebraStep::GenerateSpan`] (`ADR-01`, `ADR-03`, `ADR-06`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerateSpanDemand {
    pub orient_bank: CartridgeBank,
    pub thinking_phase: Option<ThinkingSpanSpec>,
    pub routed_branches: Vec<RoutedSpanBranch>,
    pub save_pre_turn_snapshot: Option<SnapshotId>,
    pub save_post_turn_snapshot: Option<SnapshotId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capture_sites: Vec<crate::coords::LoopSiteCoord>,
    #[serde(default)]
    pub capture_residual: bool,
}

/// Reply token matching [`GenerateSpanDemand`].
pub type GenerateSpanReply = InklingSpanTurnOutput;

/// Stack-allocated continuation awaiting [`PrefillReply`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnPrefillCont<P: WireProtocol> {
    pub state: P::State,
    pub spec: P::TurnSpec,
}

/// Stack-allocated continuation awaiting [`SampleTokenReply`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnSampleCont<P: WireProtocol> {
    pub state: P::State,
    pub spec: P::TurnSpec,
}

/// Stack-allocated continuation awaiting [`ConsumeTokenReply`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnConsumeCont<P: WireProtocol> {
    pub state: P::State,
    pub spec: P::TurnSpec,
}

/// Stack-allocated continuation awaiting [`GenerateSpanReply`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnSpanCont<P: WireProtocol> {
    pub state: P::State,
    pub spec: P::TurnSpec,
}

impl<P: WireProtocol> IndexedContinuation<PrefillReply> for TurnPrefillCont<P> {
    type Step = TurnCoalgebraStep<P>;
    type Error = CoreProtocolError;

    fn resume(self, _reply: PrefillReply) -> Result<Self::Step, Self::Error> {
        todo!("@scaffold: Station 1")
    }
}

impl<P: WireProtocol> IndexedContinuation<SampleTokenReply> for TurnSampleCont<P> {
    type Step = TurnCoalgebraStep<P>;
    type Error = CoreProtocolError;

    fn resume(self, _reply: SampleTokenReply) -> Result<Self::Step, Self::Error> {
        todo!("@scaffold: Station 1")
    }
}

impl<P: WireProtocol> IndexedContinuation<ConsumeTokenReply> for TurnConsumeCont<P> {
    type Step = TurnCoalgebraStep<P>;
    type Error = CoreProtocolError;

    fn resume(self, _reply: ConsumeTokenReply) -> Result<Self::Step, Self::Error> {
        todo!("@scaffold: Station 1")
    }
}

impl<P: WireProtocol> IndexedContinuation<GenerateSpanReply> for TurnSpanCont<P> {
    type Step = TurnCoalgebraStep<P>;
    type Error = CoreProtocolError;

    fn resume(self, _reply: GenerateSpanReply) -> Result<Self::Step, Self::Error> {
        todo!("@scaffold: Station 1")
    }
}

/// Pure, zero-I/O turn-level step frame parameterized over `P: WireProtocol` (`ADR-05`).
#[must_use]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnCoalgebraStep<P: WireProtocol> {
    Prefill {
        req: PrefillDemand,
        cont: TurnPrefillCont<P>,
    },
    SampleToken {
        req: SampleTokenDemand,
        cont: TurnSampleCont<P>,
    },
    ConsumeToken {
        req: ConsumeTokenDemand,
        cont: TurnConsumeCont<P>,
    },
    GenerateSpan {
        req: GenerateSpanDemand,
        cont: TurnSpanCont<P>,
    },
    Complete(CompletedRelayTurn<P>),
}
