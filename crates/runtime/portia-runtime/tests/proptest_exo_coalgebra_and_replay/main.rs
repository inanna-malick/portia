//! Station 1 `proptest` bisimulation & `< 2 ms` `EpisodeReplayTape` verification suite
//! (`ADR-01`, `ADR-05`, `ADR-06`, `ADR-08`, `ADR-11`, `ADR-15`):
//! 1. Qwen ChatML Turn-for-Turn Bisimulation: `drive_episode_sync`, `drive_episode_async`,
//!    `replay_episode_from_tape`, and `drive_episode_replay` over `EpisodeStep<QwenChatMlProtocol>`
//!    match legacy `EpisodeMachine` (`drive_episode_with_worker`) turn-for-turn and span-for-span.
//! 2. Inkling `tml_v0` 1-RTT `GenerateSpan` + `< 2 ms` `EpisodeReplayTape`: executes multi-turn
//!    episodes with `1` `GenerateSpan` call per turn (`0` `SampleToken`/`ConsumeToken` calls),
//!    enforces completed thinking span retention + `ReplayFromSnapshot` (`ADR-08`),
//!    round-trips `EpisodeReplayTape` through JSON, and replays identically in `< 2 ms` on CPU.
//! 3. Token and turn budgets, live/replay parity for repeated Exo actions, and replay tape integrity.

#[path = "../common/mod.rs"]
mod common;

use common::{MockDomainEnv, MockObs, ScriptedWorker};
use portia_core::coords::proptest_support::{arb_hostile_json_string, arb_loop_site_coord};
use portia_core::coords::{CapturedLayerState, SiteMap};
use portia_core::exo::{
    Collar4SpliceWireSpec, ExoChannel, ExoIsaBranchSpec, ExoPlanGearShiftSpec, ExoSamplingParams,
    ExoSpliceReceipt, ExoSpliceRegime, FramedWireTokens, InklingPlainBpeTokens, ReplaySuffixSpan,
    SnapshotId, TmlReasoningEffort, DEFAULT_EXO_MAX_TURN_TOKENS, INKLING_COLLAR_TOKENS,
    TOK_CONTENT_TEXT, TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_MESSAGE_SYSTEM,
    TOK_MESSAGE_TOOL, TOK_MESSAGE_USER, TOK_MODEL_END_SAMPLING,
};
use portia_core::machine::{CoalgebraDomainEnv, PrefillDemand, SpliceKvSlotDemand};
use portia_core::relay::protocol::{
    ExoIsaTurnOutput, ExoIsaTurnRequestSpec, InklingExoIsaProtocol, QwenChatMlProtocol,
    QwenTurnGrammarSpec,
};
use portia_core::relay::{BankResolutionPolicy, CompletedRelayTurn, PenSpanRecord, RelayPhase};
use portia_core::{
    BoxedEnvError, CartridgeBank, ExoRoleStance, GrammarCartridgeSpec, KvPrefillDisposition,
    NormalizedWireChunk, Mode, ObservationWireChunk, PenOwner, PrefillSegmentKind,
    SessionInterruptReply, TurnStepDisposition, WriteConfirmState,
};
use portia_runtime::{
    drive_episode_async, drive_episode_replay, drive_episode_sync, drive_episode_with_worker,
    partition_user_prompt_prefill_spans, replay_episode_from_tape, AskChitchatPolicy,
    CaptureRequest, ConsumeTokenOutcome, EpistemicDomainEnv, EpisodeConfig, EpisodeObservation,
    EpisodeReplayTape, EpisodeSpanKind, EpisodeStep, ExecActionDemand, GeneratedSpanOutcome,
    PrefillOutcome, RecordedEffectReply, ReplayedSnapshotOutcome, Result, RuntimeError,
    RuntimeProvenance, SampledTokenOutcome, SessionOutcomeStatus, SessionResetPolicy,
    SessionRunError, SplicedKvSlotOutcome, WorkerFatalError, WorkerTransport,
};
use proptest::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

/// Minimal zero-dependency immediate `Future` runner for `drive_episode_async` verification.
fn block_on_ready<F: Future>(fut: F) -> F::Output {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut pinned = Box::pin(fut);
    match Pin::as_mut(&mut pinned).poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("synchronous test future returned Poll::Pending"),
    }
}


mod inkling;
mod qwen;
mod worker;
