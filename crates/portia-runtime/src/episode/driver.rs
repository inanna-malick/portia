//! Thin generic interpreters (`drive_episode_sync`, `drive_episode_async`, `drive_episode_replay`,
//! `replay_episode_from_tape`) and algebraic [`EpisodeReplayTape`] over [`super::coalgebra::EpisodeStep`]
//! (`ADR-05`, `ADR-11`: `Logic ⊥ Driver`).

use super::coalgebra::{
    EpisodeEnvCoalgebra, EpisodeStep, ExecActionDemand, ExecActionReply, ReplayFromSnapshotReply,
};
use super::SessionSummaryReceipt;
use crate::env::{AskWidgetKind, EpisodeObservation};
use crate::error::{Result, RuntimeError};
use crate::stdio_client::WorkerTransport;
use crate::wire::EpisodeWireSpan;
use portia_core::machine::{
    ConsumeTokenReply, GenerateSpanReply, PrefillReply, SampleTokenReply,
};
use portia_core::relay::protocol::WireProtocol;
use portia_core::SessionInterruptReply;
use serde::{Deserialize, Serialize};
use std::future::Future;

/// Single external GPU, sandbox, or operator reply recorded along an [`EpisodeStep`] execution (`ADR-11`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "effect", content = "reply", rename_all = "snake_case")]
pub enum RecordedEffectReply<Obs, EnvState> {
    Prefill(PrefillReply),
    SampleToken(SampleTokenReply),
    ConsumeToken(ConsumeTokenReply),
    GenerateSpan(GenerateSpanReply),
    ReplayFromSnapshot(ReplayFromSnapshotReply),
    ExecAction(ExecActionReply<Obs, EnvState>),
    Interrupt(SessionInterruptReply),
}

/// Serializable effect-reply tape allowing any live GPU + Docker episode to replay deterministically
/// through the pure [`EpisodeStep`] coalgebra in `< 2 ms` on CPU (`ADR-11`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EpisodeReplayTape<Obs, EnvState>(pub Vec<RecordedEffectReply<Obs, EnvState>>);

/// Replay `tape` through `initial` purely in CPU memory with zero GPU or container dependencies (`ADR-11`).
pub fn replay_episode_from_tape<P, Obs, EnvState>(
    _initial: EpisodeStep<P, Obs, EnvState>,
    _tape: &EpisodeReplayTape<Obs, EnvState>,
) -> Result<(EnvState, SessionSummaryReceipt, Vec<EpisodeWireSpan>)>
where
    P: WireProtocol,
    Obs: EpisodeObservation<P>,
    EnvState: EpisodeEnvCoalgebra<P, Observation = Obs> + Clone,
{
    todo!("@scaffold: Station 1")
}

/// Drive a pure [`EpisodeStep`] coalgebra synchronously against any [`WorkerTransport`],
/// optionally recording every effect reply into `tape` (`ADR-05`, `ADR-11`).
pub fn drive_episode_sync<P, EnvState, W>(
    _initial: EpisodeStep<P, EnvState::Observation, EnvState>,
    _worker: &mut W,
    _exec_fn: impl FnMut(
        EnvState,
        &ExecActionDemand<P>,
    ) -> Result<(EnvState, EnvState::Observation)>,
    _ask_handler: impl FnMut(&AskWidgetKind, &str) -> Result<SessionInterruptReply>,
    _tape: Option<&mut EpisodeReplayTape<EnvState::Observation, EnvState>>,
) -> Result<(EnvState, SessionSummaryReceipt, Vec<EpisodeWireSpan>)>
where
    P: WireProtocol,
    EnvState: EpisodeEnvCoalgebra<P> + Clone,
    W: WorkerTransport + ?Sized,
{
    todo!("@scaffold: Station 1")
}

/// Drive a pure [`EpisodeStep`] coalgebra asynchronously (`tokio` / container sandbox callers),
/// optionally recording every effect reply into `tape` (`ADR-05`, `ADR-11`).
pub async fn drive_episode_async<P, Obs, EnvState, W, ExecFut, AskFut>(
    _initial: EpisodeStep<P, Obs, EnvState>,
    _worker: &mut W,
    _exec_fn: impl FnMut(EnvState, &ExecActionDemand<P>) -> ExecFut,
    _ask_fn: impl FnMut(AskWidgetKind, String) -> AskFut,
    _tape: Option<&mut EpisodeReplayTape<Obs, EnvState>>,
) -> std::result::Result<(EnvState, SessionSummaryReceipt, Vec<EpisodeWireSpan>), RuntimeError>
where
    P: WireProtocol,
    Obs: EpisodeObservation<P>,
    EnvState: EpisodeEnvCoalgebra<P, Observation = Obs> + Clone,
    W: WorkerTransport + Send + ?Sized,
    ExecFut: Future<Output = std::result::Result<(EnvState, Obs), RuntimeError>>,
    AskFut: Future<Output = std::result::Result<SessionInterruptReply, RuntimeError>>,
{
    todo!("@scaffold: Station 1")
}

/// Deterministically step a live domain environment against a recorded [`EpisodeWireSpan`] trace
/// offline with `0` GPU worker calls, verifying span-by-span bank/pen/wire parity (`Option A`).
pub fn drive_episode_replay<P, Obs, EnvState>(
    _initial: EpisodeStep<P, Obs, EnvState>,
    _recorded_spans: &[EpisodeWireSpan],
    _exec_fn: impl FnMut(EnvState, &ExecActionDemand<P>) -> Result<(EnvState, Obs)>,
    _ask_handler: impl FnMut(&AskWidgetKind, &str) -> Result<SessionInterruptReply>,
) -> std::result::Result<(EnvState, SessionSummaryReceipt), RuntimeError>
where
    P: WireProtocol,
    Obs: EpisodeObservation<P>,
    EnvState: EpisodeEnvCoalgebra<P, Observation = Obs>,
{
    todo!("@scaffold: Station 1")
}
