//! Supervision-tree actor lifecycle state, warm `FlightSession` checkpoint snapshots
//! (`PersistedSchedulerState`), `< 2 ms` CPU `EpisodeReplayTape` verification, and
//! deterministic turn RNG seeding.

use super::telemetry_and_basis::ActorTurnStreamRecord;
use crate::automaton::{ExoEpisodeState, ExoEpistemicState};
use crate::dom::{flatten_token_tape, ContextTree};
use crate::sandbox::PersistedSandboxState;
use crate::scheduler::boot::DoorwayCharter;
use crate::scheduler::{ActorNodeId, SupervisorMailboxMsg};
use crate::types::{
    ActorId, EscalateRequest, ExoToolOutcome, RespondRequest, TurnId, WorkspaceLease,
    WorkspaceRelPath,
};
use portia_core::exo::{ExoChannel, ExoForkKind, KvSlotId};
use portia_core::machine::PrefillDemand;
use portia_core::relay::protocol::InklingExoIsaProtocol;
use portia_core::relay::BankResolutionPolicy;
use portia_core::{CartridgeBank, KvPrefillDisposition, NormalizedWireChunk, PenOwner};
use portia_runtime::{
    replay_episode_from_tape, EpisodeConfig, EpisodeReplayTape, EpisodeStep, EpisodeWireSpan,
    RecordedEffectReply, RuntimeError, SessionSummaryReceipt, SplicedKvSlotOutcome,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// Lifecycle state of an actor node inside [`super::ActorScheduler`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ActorRunStatus {
    Runnable,
    WaitingForChildren,
    SuspendedOnParent,
    Completed {
        summary: String,
        changed_paths: Vec<WorkspaceRelPath>,
        jj_commit_id: String,
    },
    Escalated {
        escalation: EscalateRequest,
    },
    Cancelled,
}

/// Resumable oscilloscope / `FlightBreakpointPolicy` pause trigger (`slots` & `jj` workspaces
/// stay warm so callers can inspect, deflate, or call `run_until_root_done` again to resume).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum CheckpointPauseReason {
    Periodic {
        turns_executed: u32,
    },
    Rut {
        actor: ActorNodeId,
        consecutive_check_failures: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        v41_whitened_max_lag4_cos: Option<f32>,
    },
    ClauseDrop {
        actor: ActorNodeId,
        neglected_clause_indices: Vec<usize>,
    },
    Truncated {
        actor: ActorNodeId,
        channel: ExoChannel,
    },
    BeforeRespond {
        actor: ActorNodeId,
    },
}

const fn default_next_fork_batch_id() -> u64 {
    1
}

/// Inspection snapshot of a single actor node inside [`super::ActorScheduler`].
#[derive(Debug, Clone)]
pub struct ActorNodeState {
    pub id: ActorNodeId,
    pub parent: Option<ActorNodeId>,
    pub depth: u32,
    pub kv_slot: KvSlotId,
    pub fork_kind: ExoForkKind,
    pub fork_batch_id: u64,
    pub lease: WorkspaceLease,
    pub episode: ExoEpisodeState,
    pub status: ActorRunStatus,
    pub inbound_mailbox: Vec<SupervisorMailboxMsg>,
    pub active_children: Vec<ActorNodeId>,
    pub completed_unmerged_children: Vec<(ActorNodeId, RespondRequest, String)>,
    pub last_rebased_scaffold_commit: String,
    pub supervisor_awake_turn_budget: u32,
    pub charter: Option<DoorwayCharter>,
    pub boot_splice_outcome: Option<SplicedKvSlotOutcome>,
    pub replay_tape: EpisodeReplayTape<ExoToolOutcome, ExoEpisodeState>,
    pub last_l23_clause_attn_mass: Vec<f32>,
}

/// Serializable per-actor snapshot persisted across warm `FlightSession` pauses (`R-2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersistedActorNodeState {
    pub id: ActorNodeId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<ActorNodeId>,
    pub depth: u32,
    pub kv_slot: KvSlotId,
    pub fork_kind: ExoForkKind,
    #[serde(default)]
    pub fork_batch_id: u64,
    pub lease: WorkspaceLease,
    pub episode: ExoEpisodeState,
    pub status: ActorRunStatus,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inbound_mailbox: Vec<SupervisorMailboxMsg>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub active_children: Vec<ActorNodeId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub completed_unmerged_children: Vec<(ActorNodeId, RespondRequest, String)>,
    pub last_rebased_scaffold_commit: String,
    #[serde(default)]
    pub supervisor_awake_turn_budget: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub charter: Option<DoorwayCharter>,
    pub replay_tape: EpisodeReplayTape<ExoToolOutcome, ExoEpisodeState>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub last_l23_clause_attn_mass: Vec<f32>,
}

/// Complete supervision-tree + `JjSandbox` snapshot persisted across warm `FlightSession` pauses (`R-1`, `R-2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersistedSchedulerState {
    /// A diagnostic snapshot with this marker cannot be resumed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unfinished_rewind: Option<(ActorNodeId, TurnId)>,
    pub root_id: ActorNodeId,
    pub initial_root_episode_state: ExoEpisodeState,
    pub nodes: BTreeMap<ActorNodeId, PersistedActorNodeState>,
    pub spawn_order: Vec<ActorNodeId>,
    #[serde(default = "default_next_fork_batch_id")]
    pub next_fork_batch_id: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lru_gpu_slots: Vec<KvSlotId>,
    pub total_turns_executed: u32,
    pub sandbox_state: PersistedSandboxState,
}

/// Deterministically replay an actor [`EpisodeReplayTape`] from its `initial_episode_state` through
/// the pure `EpisodeStep<InklingExoIsaProtocol, ...>` coalgebra on CPU (`0` GPU / `0` container I/O, `< 2 ms`).
pub fn replay_episode_tape_on_cpu(
    initial_episode_state: &ExoEpisodeState,
    replay_tape: &EpisodeReplayTape<ExoToolOutcome, ExoEpisodeState>,
    bank_resolution: BankResolutionPolicy,
) -> Result<(ExoEpisodeState, SessionSummaryReceipt, Vec<EpisodeWireSpan>), RuntimeError> {
    let tape = flatten_token_tape(&initial_episode_state.context_tree);
    let boot_tokens: Vec<u32> = tape.spans.into_iter().flat_map(|s| s.token_ids).collect();
    let initial_prefill = PrefillDemand {
        requested_bank: CartridgeBank::Base,
        resolved_bank: bank_resolution.resolve(CartridgeBank::Base),
        pen: PenOwner::HarnessPen,
        chunk: NormalizedWireChunk::from_user_prompt_envelope(String::from("<boot>")),
        token_batches: vec![boot_tokens],
        kv_disposition: KvPrefillDisposition::AppendIntraTurnKv,
    };
    let recorded_turns = replay_tape
        .0
        .iter()
        .filter(|eff| {
            matches!(
                eff,
                RecordedEffectReply::GenerateSpan(_)
                    | RecordedEffectReply::BoundGenerateSpan { .. }
            )
        })
        .count();
    let ep_cfg = EpisodeConfig {
        max_turns: recorded_turns,
        decode_policy: portia_runtime::TurnDecodePolicy::with_equal_limits(131_072),
        base_ui_turn_index: usize::try_from(initial_episode_state.epistemic.turns_elapsed)
            .unwrap_or(usize::MAX),
        ..EpisodeConfig::default()
    };
    let step =
        EpisodeStep::<InklingExoIsaProtocol, ExoToolOutcome, ExoEpisodeState>::begin_with_bank_resolution(
            initial_episode_state.clone(),
            initial_prefill,
            ep_cfg,
            bank_resolution,
        )?;
    replay_episode_from_tape(step, replay_tape)
}

/// Terminal, pause, or turn-budget summary returned by [`super::ActorScheduler::run_until_root_done`].
#[derive(Debug, Clone)]
pub struct SchedulerRunReceipt {
    pub root_id: ActorNodeId,
    pub root_status: ActorRunStatus,
    pub initial_root_episode_state: ExoEpisodeState,
    pub final_root_epistemic: ExoEpistemicState,
    pub final_root_context_tree: ContextTree,
    pub total_turns_executed: u32,
    pub turn_records: Vec<ActorTurnStreamRecord>,
    pub aborted_attempts: Vec<super::AbortedActorTurn>,
    pub exhausted_turn_budget: bool,
    pub paused_at_checkpoint: Option<CheckpointPauseReason>,
    pub last_turn_pre_state: Option<ExoEpisodeState>,
    pub last_turn_tokens: Vec<u32>,
    pub episode_replay_tapes: BTreeMap<ActorId, EpisodeReplayTape<ExoToolOutcome, ExoEpisodeState>>,
}

impl SchedulerRunReceipt {
    /// Deterministically replay the root actor's tape from `initial_root_episode_state` through the
    /// pure `EpisodeStep<InklingExoIsaProtocol, ...>` coalgebra on CPU (`0` GPU / `0` container I/O, `< 2 ms`).
    pub fn replay_root_on_cpu(
        &self,
        bank_resolution: BankResolutionPolicy,
    ) -> Result<(ExoEpisodeState, SessionSummaryReceipt, Vec<EpisodeWireSpan>), RuntimeError> {
        replay_episode_tape_on_cpu(
            &self.initial_root_episode_state,
            self.episode_replay_tapes
                .get(self.root_id.actor_id())
                .ok_or_else(|| {
                    RuntimeError::invalid_transition(
                        "scheduler receipt is missing its root actor tape",
                    )
                })?,
            bank_resolution,
        )
    }
}

/// Deterministic SHA-256 turn seed derived from `(base_seed, actor_id, turn_id)`.
#[must_use]
pub fn derive_turn_rng_seed(base_seed: u64, actor_id: &ActorId, turn_id: TurnId) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(base_seed.to_le_bytes());
    hasher.update(actor_id.as_str().as_bytes());
    hasher.update([0xFF]);
    hasher.update(turn_id.0.to_le_bytes());
    let digest = hasher.finalize();
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(bytes)
}
