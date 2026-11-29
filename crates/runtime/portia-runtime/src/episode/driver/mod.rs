//! Thin generic interpreters (`drive_episode_sync`, `drive_episode_async`, `drive_episode_replay`,
//! `replay_episode_from_tape`) and algebraic [`EpisodeReplayTape`] over [`super::coalgebra::EpisodeStep`]
//! (`ADR-05`, `ADR-11`: `Logic ⊥ Driver`).

use super::coalgebra::{
    EpisodeEnvCoalgebra, EpisodeStep, ExecActionDemand, ExecActionReply, ReplayFromSnapshotReply,
    SpliceKvSlotReply,
};
use super::types::SessionResetPolicy;
use super::SessionSummaryReceipt;
use crate::env::{AskWidgetKind, EpisodeObservation};
use crate::error::{Result, RuntimeError};
use crate::stdio_client::{CaptureRequest, CaptureValues, WorkerTransport};
use crate::wire::{EpisodeSpanKind, EpisodeWireSpan};
use portia_core::exo::ExoSpliceReceipt;
use portia_core::machine::{
    ConsumeTokenReply, GenerateSpanDemand, GenerateSpanReply, IndexedContinuation, PrefillDemand,
    PrefillReply, SampleTokenReply,
};
use portia_core::relay::protocol::{ExoIsaTurnOutput, WireProtocol};
use portia_core::relay::{CompletedRelayTurn, PenSpanRecord, RelayPhase};
use portia_core::{
    CartridgeBank, ExoChannel, GrammarCartridgeSpec, SessionInterruptReply, TOK_END_MESSAGE,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::future::Future;

/// Single external GPU, sandbox, or operator reply recorded along an [`EpisodeStep`] execution (`ADR-11`).
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "effect", content = "reply", rename_all = "snake_case")]
pub enum RecordedEffectReply<Obs, EnvState> {
    Prefill(PrefillReply),
    SampleToken(SampleTokenReply),
    ConsumeToken(ConsumeTokenReply),
    GenerateSpan(GenerateSpanReply),
    ReplayFromSnapshot(ReplayFromSnapshotReply),
    SpliceKvSlot(SpliceKvSlotReply),
    ExecAction {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        witness: Option<ActionWitness>,
        #[serde(flatten)]
        reply: ExecActionReply<Obs, EnvState>,
    },
    SuspendedAsk {
        widget: AskWidgetKind,
        prompt: String,
        reply: SessionInterruptReply,
    },
    /// Historical tapes stored only the operator's reply.
    Interrupt(SessionInterruptReply),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionWitness {
    mode: serde_json::Value,
    action: serde_json::Value,
    interrupt_reply: Option<SessionInterruptReply>,
}

impl ActionWitness {
    fn new<P: WireProtocol>(turn: &CompletedRelayTurn<P>, interrupt: Option<&SessionInterruptReply>) -> Result<Self> {
        Ok(Self {
            mode: serde_json::to_value(turn.mode)?,
            action: serde_json::to_value(&turn.action)?,
            interrupt_reply: interrupt.cloned(),
        })
    }
}

/// Serializable effect-reply tape allowing any live GPU + Docker episode to replay deterministically
/// through the pure [`EpisodeStep`] coalgebra in `< 2 ms` on CPU (`ADR-11`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EpisodeReplayTape<Obs, EnvState>(pub Vec<RecordedEffectReply<Obs, EnvState>>);

impl<Obs, EnvState> EpisodeReplayTape<Obs, EnvState> {
    pub fn record_exec_action<P: WireProtocol>(
        &mut self,
        turn: &CompletedRelayTurn<P>,
        interrupt: Option<&SessionInterruptReply>,
        reply: ExecActionReply<Obs, EnvState>,
    ) -> Result<()> {
        self.0.push(RecordedEffectReply::ExecAction {
            witness: Some(ActionWitness::new(turn, interrupt)?),
            reply,
        });
        Ok(())
    }

    #[must_use]
    pub const fn new() -> Self {
        Self(Vec::new())
    }
}

impl<Obs, EnvState> Default for EpisodeReplayTape<Obs, EnvState> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests;

mod worker_effects;
use worker_effects::{
    execute_worker_generate_span, execute_worker_prefill, reconstruct_span_reply_from_wire,
};
mod live;
pub use live::{drive_episode_async, drive_episode_sync};
mod replay;
pub use replay::{drive_episode_replay, replay_episode_from_tape};
