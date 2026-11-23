//! Indexed per-effect episode coalgebra (`EpisodeStep<P, Obs, EnvState>`, `ADR-05`: `Logic ⊥ Driver`).
//!
//! Each `EpisodeStep` arm owns a zero-box continuation token implementing
//! [`portia_core::machine::IndexedContinuation`]. `SuspendedAsk` linearly owns
//! `(EnvState, EpisodeLedger<P, Obs>, CompletedRelayTurn<P>)` so polling a suspended episode
//! without supplying [`SessionInterruptReply`] is a compile-time move error.

use crate::env::{AskWidgetKind, EpisodeObservation, TurnStepDisposition};
use crate::episode::{EpisodeConfig, SessionEvent, SessionSummaryReceipt, TurnCycleDetector};
use crate::error::RuntimeError;
use crate::wire::EpisodeWireSpan;
use portia_core::exo::{ReplaySuffixSpan, SnapshotId};
use portia_core::machine::{
    ConsumeTokenDemand, ConsumeTokenReply, GenerateSpanDemand, GenerateSpanReply,
    IndexedContinuation, PrefillDemand, PrefillReply, SampleTokenDemand, SampleTokenReply,
    TurnConsumeCont, TurnPrefillCont, TurnSampleCont, TurnSpanCont,
};
use portia_core::relay::protocol::{QwenChatMlProtocol, WireProtocol};
use portia_core::relay::CompletedRelayTurn;
use portia_core::SessionInterruptReply;
use serde::{Deserialize, Serialize};

/// Pure environment-state coalgebra queried at turn boundaries by [`EpisodeStep`] (`ADR-05`).
///
/// Contains zero I/O: side-effecting tool or database execution occurs strictly outside the
/// coalgebra when a driver handles [`EpisodeStep::ExecAction`] and supplies [`ExecActionReply`].
pub trait EpisodeEnvCoalgebra<P: WireProtocol>: Sized {
    type Observation: EpisodeObservation<P>;

    fn state_version(&self) -> u64;

    fn next_turn_spec(
        &self,
        ledger: &EpisodeLedger<P, Self::Observation>,
    ) -> Result<P::TurnSpec, RuntimeError>;

    fn classify_completed_turn(
        &self,
        completed: &CompletedRelayTurn<P>,
        ledger: &EpisodeLedger<P, Self::Observation>,
    ) -> TurnStepDisposition;

    /// Optional `ADR-08` snapshot-replay demand emitted after `Fold` / `Rewind` before opening the next turn.
    fn pending_snapshot_replay(
        &mut self,
        _observation: &Self::Observation,
    ) -> Option<ReplayFromSnapshotDemand> {
        None
    }

    /// Optional terminal observation when a conversational `Ask` turn yields directly back to a prompt.
    fn chitchat_observation(&self, _ui_turn_index: usize) -> Option<Self::Observation> {
        None
    }
}

/// Pure episode state ledger threaded linearly across [`EpisodeStep`] continuations (`ADR-05`).
#[derive(Debug, Clone)]
pub struct EpisodeLedger<P: WireProtocol = QwenChatMlProtocol, Obs = ()> {
    pub config: EpisodeConfig,
    pub turn_index: usize,
    pub state_version_before: Option<u64>,
    pub events: Vec<SessionEvent<Obs, P>>,
    pub spans: Vec<EpisodeWireSpan>,
    pub cycles: TurnCycleDetector,
}

impl<P: WireProtocol, Obs> EpisodeLedger<P, Obs> {
    #[must_use]
    pub fn new(config: EpisodeConfig) -> Self {
        Self {
            config,
            turn_index: 0,
            state_version_before: None,
            events: Vec::new(),
            spans: Vec::new(),
            cycles: TurnCycleDetector::default(),
        }
    }
}

impl<P: WireProtocol, Obs: PartialEq> PartialEq for EpisodeLedger<P, Obs> {
    fn eq(&self, other: &Self) -> bool {
        self.turn_index == other.turn_index
            && self.state_version_before == other.state_version_before
            && self.events == other.events
            && self.spans == other.spans
            && self.cycles == other.cycles
    }
}

impl<P: WireProtocol, Obs: Eq> Eq for EpisodeLedger<P, Obs> {}

/// Snapshot-rollback + suffix-prefill demand emitted on `Fold` / `Rewind` (`ADR-08`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayFromSnapshotDemand {
    pub snapshot_id: SnapshotId,
    pub prefix_unchanged_tokens: usize,
    pub suffix_spans: Vec<ReplaySuffixSpan>,
    pub save_post_replay_snapshot: Option<SnapshotId>,
}

/// Worker reply matching [`ReplayFromSnapshotDemand`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayFromSnapshotReply {
    pub snapshot_id: SnapshotId,
    pub prefix_unchanged_tokens: usize,
    pub replayed_suffix_tokens: usize,
    pub seq_len_after: usize,
}

/// Pure domain-action execution demand emitted by [`EpisodeStep::ExecAction`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecActionDemand<P: WireProtocol> {
    pub turn_index: usize,
    pub ui_turn_index: usize,
    pub completed_turn: CompletedRelayTurn<P>,
}

/// Reply carrying updated environment state and observation for [`ExecActionDemand`] (`ADR-05`, `ADR-11`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecActionReply<Obs, EnvState> {
    pub env_state: EnvState,
    pub observation: Obs,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EpisodePrefillCont<P: WireProtocol, Obs, EnvState> {
    pub env_state: EnvState,
    pub ledger: EpisodeLedger<P, Obs>,
    /// `Some` when prefilling inside an active `TurnCoalgebraStep<P>`; `None` on task-open or `<tool_response>` prefill.
    pub turn_cont: Option<TurnPrefillCont<P>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeSampleCont<P: WireProtocol, Obs, EnvState> {
    pub env_state: EnvState,
    pub ledger: EpisodeLedger<P, Obs>,
    pub turn_cont: TurnSampleCont<P>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeConsumeCont<P: WireProtocol, Obs, EnvState> {
    pub env_state: EnvState,
    pub ledger: EpisodeLedger<P, Obs>,
    pub turn_cont: TurnConsumeCont<P>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeSpanCont<P: WireProtocol, Obs, EnvState> {
    pub env_state: EnvState,
    pub ledger: EpisodeLedger<P, Obs>,
    pub turn_cont: TurnSpanCont<P>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeReplayCont<P: WireProtocol, Obs, EnvState> {
    pub env_state: EnvState,
    pub ledger: EpisodeLedger<P, Obs>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeExecCont<P: WireProtocol, Obs, EnvState> {
    pub ledger: EpisodeLedger<P, Obs>,
    pub completed_turn: CompletedRelayTurn<P>,
    _env_marker: std::marker::PhantomData<EnvState>,
}

impl<P: WireProtocol, Obs, EnvState> EpisodeExecCont<P, Obs, EnvState> {
    #[must_use]
    pub const fn new(
        ledger: EpisodeLedger<P, Obs>,
        completed_turn: CompletedRelayTurn<P>,
    ) -> Self {
        Self {
            ledger,
            completed_turn,
            _env_marker: std::marker::PhantomData,
        }
    }
}

/// Linear continuation owning `(EnvState, EpisodeLedger<P, Obs>, CompletedRelayTurn<P>)` across a suspended `Ask` / confirm dock.
#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeSuspendedAskCont<P: WireProtocol, Obs, EnvState> {
    pub turn_index: usize,
    pub ui_turn_index: usize,
    pub widget: AskWidgetKind,
    pub env_state: EnvState,
    pub ledger: EpisodeLedger<P, Obs>,
    pub completed_turn: CompletedRelayTurn<P>,
}

impl<P: WireProtocol, Obs: EpisodeObservation<P>, EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>>
    IndexedContinuation<PrefillReply> for EpisodePrefillCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(self, _reply: PrefillReply) -> Result<Self::Step, Self::Error> {
        todo!("@scaffold: Station 1")
    }
}

impl<P: WireProtocol, Obs: EpisodeObservation<P>, EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>>
    IndexedContinuation<SampleTokenReply> for EpisodeSampleCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(self, _reply: SampleTokenReply) -> Result<Self::Step, Self::Error> {
        todo!("@scaffold: Station 1")
    }
}

impl<P: WireProtocol, Obs: EpisodeObservation<P>, EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>>
    IndexedContinuation<ConsumeTokenReply> for EpisodeConsumeCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(self, _reply: ConsumeTokenReply) -> Result<Self::Step, Self::Error> {
        todo!("@scaffold: Station 1")
    }
}

impl<P: WireProtocol, Obs: EpisodeObservation<P>, EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>>
    IndexedContinuation<GenerateSpanReply> for EpisodeSpanCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(self, _reply: GenerateSpanReply) -> Result<Self::Step, Self::Error> {
        todo!("@scaffold: Station 1")
    }
}

impl<P: WireProtocol, Obs: EpisodeObservation<P>, EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>>
    IndexedContinuation<ReplayFromSnapshotReply> for EpisodeReplayCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(self, _reply: ReplayFromSnapshotReply) -> Result<Self::Step, Self::Error> {
        todo!("@scaffold: Station 1")
    }
}

impl<P: WireProtocol, Obs: EpisodeObservation<P>, EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>>
    IndexedContinuation<ExecActionReply<Obs, EnvState>> for EpisodeExecCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(self, _reply: ExecActionReply<Obs, EnvState>) -> Result<Self::Step, Self::Error> {
        todo!("@scaffold: Station 1")
    }
}

impl<P: WireProtocol, Obs: EpisodeObservation<P>, EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>>
    IndexedContinuation<SessionInterruptReply> for EpisodeSuspendedAskCont<P, Obs, EnvState>
{
    type Step = EpisodeStep<P, Obs, EnvState>;
    type Error = RuntimeError;

    fn resume(self, _reply: SessionInterruptReply) -> Result<Self::Step, Self::Error> {
        todo!("@scaffold: Station 1")
    }
}

/// Pure, zero-I/O episode coalgebra step parameterized over `P: WireProtocol` (`ADR-05`).
#[must_use]
#[derive(Debug, Clone, PartialEq)]
pub enum EpisodeStep<P: WireProtocol = QwenChatMlProtocol, Obs = (), EnvState = ()> {
    Prefill {
        req: PrefillDemand,
        cont: EpisodePrefillCont<P, Obs, EnvState>,
    },
    SampleToken {
        req: SampleTokenDemand,
        cont: EpisodeSampleCont<P, Obs, EnvState>,
    },
    ConsumeToken {
        req: ConsumeTokenDemand,
        cont: EpisodeConsumeCont<P, Obs, EnvState>,
    },
    GenerateSpan {
        req: GenerateSpanDemand,
        cont: EpisodeSpanCont<P, Obs, EnvState>,
    },
    ReplayFromSnapshot {
        req: ReplayFromSnapshotDemand,
        cont: EpisodeReplayCont<P, Obs, EnvState>,
    },
    ExecAction {
        req: ExecActionDemand<P>,
        env_state: EnvState,
        cont: EpisodeExecCont<P, Obs, EnvState>,
    },
    SuspendedAsk {
        widget: AskWidgetKind,
        ask_payload: String,
        cont: EpisodeSuspendedAskCont<P, Obs, EnvState>,
    },
    Complete {
        env_state: EnvState,
        receipt: Box<SessionSummaryReceipt>,
        spans: Vec<EpisodeWireSpan>,
    },
}

impl<P: WireProtocol, Obs: EpisodeObservation<P>, EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>>
    EpisodeStep<P, Obs, EnvState>
{
    /// Open an episode from `env_state`, `initial_prefill`, and `config` (`ADR-05`).
    pub fn begin(
        _env_state: EnvState,
        _initial_prefill: PrefillDemand,
        _config: EpisodeConfig,
    ) -> Result<Self, RuntimeError> {
        todo!("@scaffold: Station 1")
    }
}
