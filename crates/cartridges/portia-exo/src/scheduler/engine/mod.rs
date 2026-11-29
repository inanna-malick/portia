//! Coalgebraic recursive `jj` Parent-Hub `ActorScheduler` engine (`Station U3`).
//!
//! Every node in the supervision tree is a full `13`-opcode coding agent over [`WorkerTransport`],
//! [`ExoEpisodeState`], and [`JjSandbox<P>`], acting as an upstream `jj` merge queue (`OctoMerge`
//! and `WorktreePosture::IntegrationUnverified` guard) and `200_042` / `200_044` Parent-Hub router
//! for its children.

mod cold_replay;
mod state_and_receipt;
mod telemetry_and_basis;
#[cfg(test)]
mod tests;
mod turn_and_mailbox;

pub use self::state_and_receipt::{
    derive_turn_rng_seed, replay_episode_tape_on_cpu, ActorNodeState, ActorRunStatus,
    CheckpointPauseReason, PersistedActorNodeState, PersistedSchedulerState, SchedulerRunReceipt,
};
pub(crate) use self::telemetry_and_basis::build_deflation_wire_spec_safetensors_with_gamma;
pub use self::telemetry_and_basis::{
    build_deflation_wire_spec_safetensors, persist_deflation_basis_safetensors,
    top5_opcode_logits_from_map, ActorTurnStreamRecord, ExoTurnAnchorTelemetry, PenSpanWindow,
};

pub use self::cold_replay::{cold_replay_context_tree_on_selected_slot, tree_has_any_deflated_turn};
use self::cold_replay::{
    infer_goal_clause_spans_if_empty, initial_replay_tape_for_episode, prefill_replay_span,
    slice_replay_spans_from_token_offset, tree_has_deflated_turn_from_offset, PreparedActorTurn,
};
use self::turn_and_mailbox::{
    build_pen_span_windows, build_turn_record_for_completed, format_mailbox_envelope,
    format_recoverable_fork_error, revalidate_posture, rewind_tree_to_turn_in_sandbox,
    validate_rewind_refresh_pins,
};
use super::boot::{
    boot_cached_clone_child, boot_doorway_fresh_child, boot_root_actor_slot,
    build_subagent_charter_with_bpe, count_turn_records_in_tree, encode_plain_internal,
    max_next_turn_id_in_tree, prefill_framed_tokens_or_fallback, resolve_fold_pin_cache,
    validate_disjoint_fork_leases, validate_disjoint_grouped_sibling_leases, AttenuatedChildLease,
};
use super::bpe_encoder::PlainBpeEncoder;
use super::{
    ActorNodeId, ActorSchedulerConfig, ActorTurnOutcome, SchedulerError, SupervisorMailboxMsg,
};
use crate::automaton::{
    advance, classify_context_pressure, detect_neglected_clause_indices, legal_channels,
    parse_channel_payload, ExoEpisodeState, ExoTransitionEvent, SessionAccessMode, WorktreePosture,
    DEFAULT_MAX_TOOL_PAYLOAD_TOKENS,
};
use crate::dom::snapshot_cursor::{coalesce_replay_spans, stamp_tail_post_replay_snapshot};
use crate::dom::{
    compute_collar4_splice_plan, compute_resolved_snapshot_replay_plan,
    compute_resolved_token_tape_prefix_sha256, evaluate_fold_program, flatten_token_tape,
    pen_spans_to_replay_spans, validate_tree_turn_span_consistency,
    ContextNode,
};
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::sandbox::{
    execute_exo_tool_call, GuestExecPort, JjSandbox, ObservationBudgeter, MAX_OBSERVATION_BYTES,
    MAX_SINGLE_READ_LINE_BYTES,
};
use crate::types::{
    ActorId, EscalateRequest, ExoToolCall, ExoToolOutcome, ForkBootMode, ForkRequest,
    MsgParentRequest, OwnedPathSet, RespondRequest, TurnId, WorkspaceLease,
    WorkspaceRelPath,
};
use portia_core::exo::{
    Collar4SpliceWireSpec, ExoAnchorKind, ExoChannel, ExoDeflatedSiblingsRequest, ExoForkKind,
    ExoRoleEnvelope, ExoSpliceRegime, FramedWireTokens, KvSlotId, ParquetSafetensorsBundlePaths,
    SnapshotId, TmlReasoningEffort, Visit41DeflationWireSpec, DEFAULT_DEFLATED_SIBLING_GAMMA,
    DEFAULT_DEFLATED_SIBLING_STEM_TOKENS, DEFAULT_MAX_RUT_LAG, MAX_DEFLATED_SIBLINGS,
};
use portia_core::hylo::RoseTree;
use portia_core::machine::{PrefillReply, ReplayFromSnapshotDemand, SpliceKvSlotDemand};
use portia_core::relay::protocol::inkling_exo_isa::InklingDiscoveryArm;
use portia_core::relay::protocol::{
    ExoIsaTurnOutput, ExoIsaTurnRequestSpec, InklingExoIsaProtocol,
};
use portia_core::relay::CompletedRelayTurn;
use portia_core::{
    CartridgeBank, CoalgebraDomainEnv, EpisodeObservation, ExoRoleStance, KvPrefillDisposition,
    PenOwner, PrefillSegmentKind,
};
use portia_runtime::stdio_client::SpanBatchMemberOutcome;
use portia_runtime::{
    CaptureRequest, EpisodeReplayTape, ExecActionReply, RecordedEffectReply,
    ReplayFromSnapshotReply, RuntimeError, SpliceKvSlotReply, WorkerFatalError, WorkerTransport,
};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;

fn preflight_fold(script: &str) -> Result<crate::dom::FoldProgram, ModelVisibleToolError> {
    let program = crate::dom::parse_fold_program(script)?;
    program.validate_pin_paths()?;
    Ok(program)
}

/// Coalgebraic Parent-Hub `ActorScheduler` parameterized over any [`GuestExecPort`].
pub struct ActorScheduler<P: GuestExecPort> {
    config: ActorSchedulerConfig,
    base_seed: u64,
    root_id: ActorNodeId,
    initial_root_episode_state: ExoEpisodeState,
    sandbox: JjSandbox<P>,
    bpe_encoder: Arc<dyn PlainBpeEncoder>,
    nodes: BTreeMap<ActorNodeId, ActorRuntimeNode>,
    spawn_order: Vec<ActorNodeId>,
    next_fork_batch_id: u64,
    unfinished_rewind: Option<(ActorNodeId, TurnId)>,
    lru_gpu_slots: Vec<KvSlotId>,
    turn_records: Vec<ActorTurnStreamRecord>,
    total_turns_executed: u32,
    turns_at_last_pause: u32,
    last_checkpoint_pause: Option<CheckpointPauseReason>,
    step_pause_events: Vec<CheckpointPauseReason>,
    capture_request: CaptureRequest,
    deflation_vault_dir: Option<PathBuf>,
    last_turn_pre_state: Option<ExoEpisodeState>,
    last_turn_tokens: Vec<u32>,
}

type ActorRuntimeNode = ActorNodeState;

fn require_finished_rewind(pending: &Option<(ActorNodeId, TurnId)>) -> Result<(), SchedulerError> {
    if let Some((actor, target)) = pending {
        return Err(HarnessInternalError::InvalidStateTransition {
            detail: format!("unfinished Rewind({target}) for {actor}; discard this scheduler and restore a consistent checkpoint"),
        }.into());
    }
    Ok(())
}

mod persistence;
mod supervision;
mod turns;

impl<P: GuestExecPort> ActorScheduler<P> {
    #[must_use]
    pub fn with_capture_request(mut self, capture: CaptureRequest) -> Self {
        self.capture_request = capture;
        self
    }

    /// Configure an episode vault directory where armed `Visit-41` deflation bases are
    /// content-addressed to `deflation_specs/<spec_sha16>.safetensors` instead of inline JSON (`D1`).
    #[must_use]
    pub fn with_deflation_vault_dir(mut self, vault_dir: impl Into<PathBuf>) -> Self {
        self.deflation_vault_dir = Some(vault_dir.into());
        self
    }

    #[must_use]
    pub const fn config(&self) -> &ActorSchedulerConfig {
        &self.config
    }

    #[must_use]
    pub const fn root_id(&self) -> &ActorNodeId {
        &self.root_id
    }

    #[must_use]
    pub fn sandbox(&self) -> &JjSandbox<P> {
        &self.sandbox
    }

    pub fn sandbox_mut(&mut self) -> &mut JjSandbox<P> {
        &mut self.sandbox
    }

    #[must_use]
    pub fn into_sandbox(self) -> JjSandbox<P> {
        self.sandbox
    }

    #[must_use]
    pub fn node(&self, id: &ActorNodeId) -> Option<&ActorNodeState> {
        self.nodes.get(id)
    }

    #[must_use]
    pub fn nodes(&self) -> &BTreeMap<ActorNodeId, ActorNodeState> {
        &self.nodes
    }

    #[must_use]
    pub fn turn_records(&self) -> &[ActorTurnStreamRecord] {
        &self.turn_records
    }

    #[must_use]
    pub const fn total_turns_executed(&self) -> u32 {
        self.total_turns_executed
    }

    #[must_use]
    pub fn is_root_terminal(&self) -> bool {
        self.nodes.get(&self.root_id).is_some_and(|n| {
            matches!(
                n.status,
                ActorRunStatus::Completed { .. }
                    | ActorRunStatus::Escalated { .. }
                    | ActorRunStatus::Cancelled
            )
        })
    }

    const fn supervisor_awake_budget(&self) -> u32 {
        let cfg_b = self.config.resource_profile.supervisor_awake_turn_budget;
        if cfg_b == 0 {
            6
        } else {
            cfg_b
        }
    }
}
