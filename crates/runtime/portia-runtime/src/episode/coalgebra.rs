//! Indexed per-effect episode coalgebra (`EpisodeStep<P, Obs, EnvState>`, `ADR-05`: `Logic ⊥ Driver`).
//!
//! Each `EpisodeStep` arm owns a zero-box continuation token implementing
//! [`portia_core::machine::IndexedContinuation`]. `SuspendedAsk` linearly owns
//! `(EnvState, EpisodeLedger<P, Obs>, CompletedRelayTurn<P>)` so polling a suspended episode
//! without supplying [`SessionInterruptReply`] is a compile-time move error.

mod turn_boundary;
use turn_boundary::{build_coalgebra_receipt, lift_turn_step, open_next_turn_or_complete};
mod continuations;

use crate::env::{AskChitchatPolicy, AskWidgetKind, EpisodeObservation, TurnStepDisposition};
use crate::episode::cycle::{
    summarize_protocol_session_outcome, RunCompletionState, SessionRunError,
};
use crate::episode::{EpisodeConfig, SessionEvent, SessionSummaryReceipt, TurnCycleDetector};
use crate::error::RuntimeError;
use crate::wire::{EpisodeSpanKind, EpisodeWireSpan};
use portia_core::coords::{LayerMap, SiteMap};
use portia_core::machine::{
    CoalgebraDomainEnv, ConsumeTokenDemand, ConsumeTokenReply, GenerateSpanDemand,
    GenerateSpanReply, IndexedContinuation, PrefillDemand, PrefillReply, SampleTokenDemand,
    SampleTokenReply, TurnCoalgebraStep, TurnConsumeCont, TurnPrefillCont, TurnSampleCont,
    TurnSpanCont,
};
pub use portia_core::machine::{
    ReplayFromSnapshotDemand, ReplayFromSnapshotReply, SpliceKvSlotDemand, SpliceKvSlotReply,
};
use portia_core::relay::protocol::{
    ExoIsaTurnRequestSpec, QwenChatMlProtocol, RelayDispatchStyle, WireProtocol,
};
use portia_core::relay::{BankResolutionPolicy, CompletedRelayTurn, RelayPhase};
use portia_core::{
    CartridgeBank, KvPrefillDisposition, Mode, PenOwner, PostExecYieldPolicy, PrefillSegmentKind,
    SessionInterruptReply, WriteConfirmState, TOK_END_MESSAGE,
};
use serde::{Deserialize, Serialize};
use std::any::Any;

/// Pure environment-state coalgebra queried at turn boundaries by [`EpisodeStep`] (`ADR-05`).
///
/// Contains zero I/O: side-effecting tool or database execution occurs strictly outside the
/// coalgebra when a driver handles [`EpisodeStep::ExecAction`] and supplies [`ExecActionReply`].
/// Any type implementing [`portia_core::CoalgebraDomainEnv<P>`] (including `ExoEpisodeState` in
/// `portia-exo`) automatically implements `EpisodeEnvCoalgebra<P>`.
pub trait EpisodeEnvCoalgebra<P: WireProtocol>: Sized {
    type Observation: EpisodeObservation<P>;

    fn sql_session_socket(&self) -> Option<portia_sql_types::SqlSessionSocket> {
        None
    }
    fn last_disclosed_access(&self) -> Option<portia_sql_types::SessionAccessMode> {
        None
    }
    fn record_disclosed_access(&mut self, _access: portia_sql_types::SessionAccessMode) {}
    fn state_version(&self) -> u64;

    fn write_confirm_state(&self) -> WriteConfirmState {
        WriteConfirmState::Ready
    }

    fn next_turn_spec(
        &self,
        ledger: &EpisodeLedger<P, Self::Observation>,
    ) -> Result<P::TurnSpec, RuntimeError>;

    fn classify_completed_turn(
        &self,
        completed: &CompletedRelayTurn<P>,
        ledger: &EpisodeLedger<P, Self::Observation>,
    ) -> TurnStepDisposition;

    /// Optional `ADR-08` `4`-token `ShortConv`-collared KV splice demand emitted after `Fold` before opening the next turn.
    fn pending_kv_splice(
        &mut self,
        _observation: &Self::Observation,
    ) -> Option<SpliceKvSlotDemand> {
        None
    }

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

impl<P: WireProtocol, T: CoalgebraDomainEnv<P>> EpisodeEnvCoalgebra<P> for T {
    type Observation = T::Observation;

    fn sql_session_socket(&self) -> Option<portia_sql_types::SqlSessionSocket> {
        CoalgebraDomainEnv::sql_session_socket(self)
    }
    fn last_disclosed_access(&self) -> Option<portia_sql_types::SessionAccessMode> {
        CoalgebraDomainEnv::last_disclosed_access(self)
    }
    fn record_disclosed_access(&mut self, access: portia_sql_types::SessionAccessMode) {
        CoalgebraDomainEnv::record_disclosed_access(self, access);
    }

    fn state_version(&self) -> u64 {
        CoalgebraDomainEnv::state_version(self)
    }

    fn write_confirm_state(&self) -> WriteConfirmState {
        CoalgebraDomainEnv::write_confirm_state(self)
    }

    fn next_turn_spec(
        &self,
        ledger: &EpisodeLedger<P, Self::Observation>,
    ) -> Result<P::TurnSpec, RuntimeError> {
        CoalgebraDomainEnv::open_turn_spec(self, ledger.turn_index).map_err(RuntimeError::DomainEnv)
    }

    fn classify_completed_turn(
        &self,
        completed: &CompletedRelayTurn<P>,
        ledger: &EpisodeLedger<P, Self::Observation>,
    ) -> TurnStepDisposition {
        CoalgebraDomainEnv::classify_turn(self, completed, ledger.turn_index)
    }

    fn pending_kv_splice(&mut self, observation: &Self::Observation) -> Option<SpliceKvSlotDemand> {
        CoalgebraDomainEnv::take_pending_kv_splice(self, observation)
    }

    fn pending_snapshot_replay(
        &mut self,
        observation: &Self::Observation,
    ) -> Option<ReplayFromSnapshotDemand> {
        CoalgebraDomainEnv::take_pending_snapshot_replay(self, observation)
    }

    fn chitchat_observation(&self, ui_turn_index: usize) -> Option<Self::Observation> {
        CoalgebraDomainEnv::chitchat_turn_observation(self, ui_turn_index)
    }
}

/// Pure episode state ledger threaded linearly across [`EpisodeStep`] continuations (`ADR-05`).
#[derive(Debug, Clone)]
pub struct EpisodeLedger<P: WireProtocol = QwenChatMlProtocol, Obs = ()> {
    pub config: EpisodeConfig,
    pub kv_has_tool_obs: bool,
    pub bank_resolution: BankResolutionPolicy,
    pub turn_index: usize,
    pub turn_tokens_generated: super::TurnTokenCounts,
    pub state_version_before: Option<u64>,
    pub events: Vec<SessionEvent<Obs, P>>,
    pub spans: Vec<EpisodeWireSpan>,
    pub cycles: TurnCycleDetector,
}

impl<P: WireProtocol, Obs> EpisodeLedger<P, Obs> {
    pub(super) fn ui_turn_index(&self) -> Result<usize, RuntimeError> {
        super::checked_ui_turn_index(self.config.base_ui_turn_index, self.turn_index)
    }

    #[must_use]
    pub fn new(config: EpisodeConfig) -> Self {
        Self::with_bank_resolution(config, BankResolutionPolicy::UnpatchedBaseTrunk)
    }

    #[must_use]
    pub fn with_bank_resolution(
        config: EpisodeConfig,
        bank_resolution: BankResolutionPolicy,
    ) -> Self {
        Self {
            kv_has_tool_obs: config.initial_kv_has_tool_obs(),
            config,
            bank_resolution,
            turn_index: 0,
            turn_tokens_generated: Default::default(),
            state_version_before: None,
            events: Vec::new(),
            spans: Vec::new(),
            cycles: TurnCycleDetector::default(),
        }
    }
}

impl<P: WireProtocol, Obs: PartialEq> PartialEq for EpisodeLedger<P, Obs> {
    fn eq(&self, other: &Self) -> bool {
        self.bank_resolution == other.bank_resolution
            && self.kv_has_tool_obs == other.kv_has_tool_obs
            && self.turn_index == other.turn_index
            && self.turn_tokens_generated == other.turn_tokens_generated
            && self.state_version_before == other.state_version_before
            && self.events == other.events
            && self.spans == other.spans
            && self.cycles == other.cycles
    }
}

impl<P: WireProtocol, Obs: Eq> Eq for EpisodeLedger<P, Obs> {}

/// Pure domain-action execution demand emitted by [`EpisodeStep::ExecAction`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecActionDemand<P: WireProtocol> {
    pub turn_index: usize,
    pub ui_turn_index: usize,
    pub completed_turn: CompletedRelayTurn<P>,
    pub interrupt_reply: Option<SessionInterruptReply>,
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
    pub pending_req: PrefillDemand,
    pub span_kind: EpisodeSpanKind,
    pub(super) pending_task_segments: std::collections::VecDeque<(PrefillDemand, EpisodeSpanKind)>,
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
pub struct EpisodeSpliceCont<P: WireProtocol, Obs, EnvState> {
    pub env_state: EnvState,
    pub ledger: EpisodeLedger<P, Obs>,
}

#[derive(Debug, Clone)]
pub struct EpisodeExecCont<P: WireProtocol, Obs, EnvState> {
    pub ledger: EpisodeLedger<P, Obs>,
    pub completed_turn: CompletedRelayTurn<P>,
    pub ask_widget: Option<AskWidgetKind>,
    pub yield_policy: PostExecYieldPolicy,
    interrupt_reply: Option<SessionInterruptReply>,
    _env_marker: std::marker::PhantomData<EnvState>,
}

impl<P: WireProtocol, Obs: PartialEq, EnvState> PartialEq for EpisodeExecCont<P, Obs, EnvState> {
    fn eq(&self, other: &Self) -> bool {
        let Self {
            ledger,
            completed_turn,
            ask_widget,
            yield_policy,
            interrupt_reply,
            _env_marker: _,
        } = self;
        *ledger == other.ledger
            && *completed_turn == other.completed_turn
            && *ask_widget == other.ask_widget
            && *yield_policy == other.yield_policy
            && *interrupt_reply == other.interrupt_reply
    }
}

impl<P: WireProtocol, Obs, EnvState> EpisodeExecCont<P, Obs, EnvState> {
    #[must_use]
    pub const fn new(
        ledger: EpisodeLedger<P, Obs>,
        completed_turn: CompletedRelayTurn<P>,
        ask_widget: Option<AskWidgetKind>,
    ) -> Self {
        Self::with_yield_policy(
            ledger,
            completed_turn,
            ask_widget,
            PostExecYieldPolicy::ClassifyFromEnv,
        )
    }

    #[must_use]
    pub const fn with_yield_policy(
        ledger: EpisodeLedger<P, Obs>,
        completed_turn: CompletedRelayTurn<P>,
        ask_widget: Option<AskWidgetKind>,
        yield_policy: PostExecYieldPolicy,
    ) -> Self {
        Self {
            ledger,
            completed_turn,
            ask_widget,
            yield_policy,
            interrupt_reply: None,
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

/// Pure, zero-I/O episode coalgebra step parameterized over `P: WireProtocol` (`ADR-05`).
#[must_use]
#[allow(clippy::large_enum_variant)]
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
    SpliceKvSlot {
        req: SpliceKvSlotDemand,
        cont: EpisodeSpliceCont<P, Obs, EnvState>,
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

impl<
        P: WireProtocol,
        Obs: EpisodeObservation<P>,
        EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>,
    > EpisodeStep<P, Obs, EnvState>
{
    /// Open an episode from `env_state`, `initial_prefill`, and `config` (`ADR-05`).
    pub fn begin(
        env_state: EnvState,
        initial_prefill: PrefillDemand,
        config: EpisodeConfig,
    ) -> Result<Self, RuntimeError> {
        let default_policy = match P::DISPATCH_STYLE {
            RelayDispatchStyle::TokenSteppedRelay => BankResolutionPolicy::UnpatchedBaseTrunk,
            RelayDispatchStyle::SpanRpcRelay => BankResolutionPolicy::AllRequestedMounted,
        };
        Self::begin_with_bank_resolution(env_state, initial_prefill, config, default_policy)
    }

    /// Open an episode with an explicit [`BankResolutionPolicy`] bound onto [`EpisodeLedger`].
    pub fn begin_with_bank_resolution(
        env_state: EnvState,
        initial_prefill: PrefillDemand,
        config: EpisodeConfig,
        bank_resolution: BankResolutionPolicy,
    ) -> Result<Self, RuntimeError> {
        let mut ledger = EpisodeLedger::with_bank_resolution(config, bank_resolution);
        ledger.cycles.new_input();
        ledger.state_version_before = Some(env_state.state_version());
        let segment = match initial_prefill.requested_bank {
            CartridgeBank::PrefillSegment(seg) => seg,
            CartridgeBank::Base
            | CartridgeBank::ThinkingStance
            | CartridgeBank::OrientTrunk
            | CartridgeBank::ModePlan(_)
            | CartridgeBank::ModePayload(_)
            | CartridgeBank::ExoRole(_)
            | CartridgeBank::ExoPlan(_)
            | CartridgeBank::ExoPayload(_) => PrefillSegmentKind::User,
        };
        let span_kind = EpisodeSpanKind::UserPromptSegment {
            turn_index: ledger.config.base_ui_turn_index,
            segment,
            access_change: None,
        };
        let (initial_prefill, span_kind, pending_task_segments) = if let Some(socket) =
            env_state.sql_session_socket()
        {
            let body = initial_prefill
                .chunk
                .as_str()
                .strip_prefix("<|im_start|>user\n")
                .and_then(|body| body.strip_suffix("<|im_end|>\n"))
                .ok_or_else(|| {
                    RuntimeError::invalid_transition("SQL task-open requires a framed user prompt")
                })?;
            if !initial_prefill.token_batches.is_empty() {
                return Err(RuntimeError::invalid_transition(
                    "SQL task-open requires a text prompt",
                ));
            }
            let disposition = ledger.config.reset_policy.initial_kv_disposition();
            let mut parts: std::collections::VecDeque<_> =
                crate::wire::partition_task_prompt_prefill_spans(
                    body,
                    disposition,
                    &ledger.bank_resolution,
                    Some(socket),
                    env_state.last_disclosed_access(),
                )
                .into_iter()
                .map(|part| {
                    let kind = part.kind(ledger.config.base_ui_turn_index);
                    (
                        PrefillDemand {
                            requested_bank: part.requested_bank,
                            resolved_bank: part.resolved_bank,
                            pen: PenOwner::HarnessPen,
                            chunk: part.chunk,
                            token_batches: Vec::new(),
                            kv_disposition: part.kv_disposition,
                        },
                        kind,
                    )
                })
                .collect();
            let (first, kind) = parts
                .pop_front()
                .ok_or_else(|| RuntimeError::invalid_transition("empty SQL task-open prefill"))?;
            (first, kind, parts)
        } else {
            (initial_prefill, span_kind, Default::default())
        };
        Ok(Self::Prefill {
            req: initial_prefill.clone(),
            cont: EpisodePrefillCont {
                env_state,
                ledger,
                pending_req: initial_prefill,
                span_kind,
                pending_task_segments,
                turn_cont: None,
            },
        })
    }
}
