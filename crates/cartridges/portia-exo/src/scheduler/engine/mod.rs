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

use self::cold_replay::{
    coalesce_replay_spans, cold_replay_context_tree_on_selected_slot,
    infer_goal_clause_spans_if_empty, initial_replay_tape_for_episode,
    prefill_replay_span_or_fallback, slice_replay_spans_from_token_offset,
    tree_has_deflated_turn_from_offset, PreparedActorTurn,
};
use self::turn_and_mailbox::{
    build_pen_span_windows, build_turn_record_for_completed, format_mailbox_envelope,
    format_recoverable_fork_error, revalidate_posture, rewind_tree_to_turn_in_sandbox,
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
use crate::dom::snapshot_cursor::stamp_tail_post_replay_snapshot;
use crate::dom::{
    compute_collar4_splice_plan, compute_resolved_token_tape_prefix_sha256,
    compute_snapshot_replay_plan, compute_token_tape_prefix_sha256, evaluate_fold_program,
    flatten_token_tape, parse_fold_program, pen_spans_to_replay_spans,
    validate_tree_turn_span_consistency, ContextNode,
};
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::sandbox::{
    execute_exo_tool_call, GuestExecPort, JjSandbox, ObservationBudgeter, MAX_OBSERVATION_BYTES,
    MAX_SINGLE_READ_LINE_BYTES,
};
use crate::types::{
    ActorId, EscalateRequest, ExoToolCall, ExoToolOutcome, ForkBootMode, ForkRequest,
    MsgParentRequest, OwnedPathSet, RespondRequest, SubtaskSpec, TurnId, WorkspaceLease,
    WorkspaceRelPath,
};
use portia_core::exo::{
    Collar4SpliceWireSpec, ExoAnchorKind, ExoChannel, ExoDeflatedSiblingsRequest, ExoForkKind,
    ExoRoleEnvelope, ExoSpliceRegime, FramedWireTokens, KvSlotId, ParquetSafetensorsBundlePaths,
    SnapshotId, TmlReasoningEffort, Visit41DeflationWireSpec, DEFAULT_DEFLATED_SIBLING_GAMMA,
    DEFAULT_DEFLATED_SIBLING_STEM_TOKENS, DEFAULT_MAX_RUT_LAG, MAX_DEFLATED_SIBLINGS,
};
use portia_core::hylo::RoseTree;
use portia_core::machine::{
    PrefillReply, ReplayFromSnapshotDemand, SpliceKvSlotDemand,
};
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

impl<P: GuestExecPort> ActorScheduler<P> {
    /// Boot the root actor on `worker` + `sandbox` and construct an [`ActorScheduler`].
    pub async fn boot_root<W: WorkerTransport + ?Sized>(
        worker: &mut W,
        mut sandbox: JjSandbox<P>,
        goal_markdown: &str,
        effort: TmlReasoningEffort,
        config: ActorSchedulerConfig,
        base_seed: u64,
        bpe_encoder: Arc<dyn PlainBpeEncoder>,
    ) -> Result<Self, SchedulerError> {
        let root_actor = sandbox.lease().actor_id.clone();
        let root_id = ActorNodeId(root_actor.clone());
        let root_slot = config.resolve_actor_kv_slot(&root_id);
        let root_lease = sandbox.lease().clone();
        let access_mode = if root_lease.read_only {
            SessionAccessMode::ReadOnly
        } else {
            SessionAccessMode::ReadWrite
        };

        sandbox.select_actor(&root_actor)?;
        let initial_scaffold = sandbox.actor_effective_commit(&root_actor).await?;
        let mut root_episode = boot_root_actor_slot(
            worker,
            &root_slot,
            goal_markdown,
            effort,
            ExoRoleStance::Coordinator,
            access_mode,
            bpe_encoder.as_ref(),
        )?;
        root_episode.epistemic.has_writable_paths = root_lease.has_writable_paths();
        root_episode.apply_resource_profile(&config.resource_profile);
        let initial_root_episode_state = root_episode.clone();
        let root_replay_tape = initial_replay_tape_for_episode(&root_episode);

        let mut lru_gpu_slots = vec![root_slot.clone()];
        let max_gpu = config.max_concurrent_gpu_slots.max(1);
        lru_gpu_slots.truncate(max_gpu);
        worker.page_inactive_slots(lru_gpu_slots.clone())?;

        let mut nodes = BTreeMap::new();
        nodes.insert(
            root_id.clone(),
            ActorNodeState {
                id: root_id.clone(),
                parent: None,
                depth: 0,
                kv_slot: root_slot,
                fork_kind: ExoForkKind::Subtasks,
                fork_batch_id: 0,
                lease: root_lease,
                episode: root_episode,
                status: ActorRunStatus::Runnable,
                inbound_mailbox: Vec::new(),
                active_children: Vec::new(),
                completed_unmerged_children: Vec::new(),
                last_rebased_scaffold_commit: initial_scaffold,
                supervisor_awake_turn_budget: 0,
                charter: None,
                boot_splice_outcome: None,
                replay_tape: root_replay_tape,
                last_l23_clause_attn_mass: Vec::new(),
            },
        );

        Ok(Self {
            config,
            base_seed,
            root_id: root_id.clone(),
            initial_root_episode_state,
            sandbox,
            bpe_encoder,
            nodes,
            spawn_order: vec![root_id],
            next_fork_batch_id: 1,
            lru_gpu_slots,
            turn_records: Vec::new(),
            total_turns_executed: 0,
            turns_at_last_pause: 0,
            last_checkpoint_pause: None,
            step_pause_events: Vec::new(),
            capture_request: CaptureRequest::none(),
            deflation_vault_dir: None,
            last_turn_pre_state: None,
            last_turn_tokens: Vec::new(),
        })
    }

    /// Snapshot the full live actor graph, mailboxes, unmerged child queue, causal replay tapes,
    /// and `JjSandbox` actor workspace metadata for warm `FlightSession` pause/resume (`R-1`, `R-2`).
    #[must_use]
    pub fn export_persisted_state(&self) -> PersistedSchedulerState {
        let mut nodes = BTreeMap::new();
        for (id, n) in &self.nodes {
            nodes.insert(
                id.clone(),
                PersistedActorNodeState {
                    id: n.id.clone(),
                    parent: n.parent.clone(),
                    depth: n.depth,
                    kv_slot: n.kv_slot.clone(),
                    fork_kind: n.fork_kind,
                    fork_batch_id: n.fork_batch_id,
                    lease: n.lease.clone(),
                    episode: n.episode.clone(),
                    status: n.status.clone(),
                    inbound_mailbox: n.inbound_mailbox.clone(),
                    active_children: n.active_children.clone(),
                    completed_unmerged_children: n.completed_unmerged_children.clone(),
                    last_rebased_scaffold_commit: n.last_rebased_scaffold_commit.clone(),
                    supervisor_awake_turn_budget: n.supervisor_awake_turn_budget,
                    charter: n.charter.clone(),
                    replay_tape: n.replay_tape.clone(),
                    last_l23_clause_attn_mass: n.last_l23_clause_attn_mass.clone(),
                },
            );
        }
        PersistedSchedulerState {
            root_id: self.root_id.clone(),
            initial_root_episode_state: self.initial_root_episode_state.clone(),
            nodes,
            spawn_order: self.spawn_order.clone(),
            next_fork_batch_id: self.next_fork_batch_id,
            lru_gpu_slots: self.lru_gpu_slots.clone(),
            total_turns_executed: self.total_turns_executed,
            sandbox_state: self.sandbox.export_persisted_state(),
        }
    }

    /// Rehydrate a complete [`ActorScheduler`] supervision tree (including live child subagents,
    /// `inbound_mailbox`es, `completed_unmerged_children`, `JjSandbox` actor workspace metadata,
    /// and Turn-`0..N` causal `replay_tape`s) across warm or cold `FlightSession` pauses (`R-1`, `R-2`).
    pub async fn resume_persisted_tree<W: WorkerTransport + ?Sized>(
        worker: &mut W,
        mut sandbox: JjSandbox<P>,
        mut persisted: PersistedSchedulerState,
        config: ActorSchedulerConfig,
        base_seed: u64,
        bpe_encoder: Arc<dyn PlainBpeEncoder>,
        warm_kv_already_live: bool,
    ) -> Result<Self, SchedulerError> {
        if !persisted.nodes.contains_key(&persisted.root_id) {
            return Err(SchedulerError::UnknownActor {
                actor: persisted.root_id,
            });
        }
        sandbox.restore_persisted_state(persisted.sandbox_state);

        let mut rehydrated_nodes: BTreeMap<ActorNodeId, ActorNodeState> = BTreeMap::new();
        let mut live_slots: Vec<KvSlotId> = Vec::new();
        let mut max_fork_batch_id = persisted.next_fork_batch_id;
        let bank_resolution = worker.bank_resolution_policy();

        for (node_id, mut pn) in persisted.nodes {
            validate_tree_turn_span_consistency(&pn.episode.context_tree).map_err(|detail| {
                SchedulerError::Harness(HarnessInternalError::InvalidStateTransition { detail })
            })?;
            max_fork_batch_id = max_fork_batch_id.max(pn.fork_batch_id.saturating_add(1));
            let resolved_slot = config.resolve_actor_kv_slot(&node_id);
            pn.kv_slot = resolved_slot.clone();
            pn.episode.epistemic.child_fork_kind = pn.parent.as_ref().map(|_| pn.fork_kind);
            pn.episode.apply_resource_profile(&config.resource_profile);
            infer_goal_clause_spans_if_empty(&mut pn.episode, bpe_encoder.as_ref());

            let collapsible = count_turn_records_in_tree(&pn.episode.context_tree);
            let max_next_turn_id = max_next_turn_id_in_tree(&pn.episode.context_tree);
            pn.episode.epistemic.collapsible_turns = collapsible;
            pn.episode.epistemic.turns_elapsed = pn
                .episode
                .epistemic
                .turns_elapsed
                .max(collapsible)
                .max(max_next_turn_id);
            pn.episode.epistemic.has_writable_paths = pn.lease.has_writable_paths();
            if sandbox.select_actor(node_id.actor_id()).is_ok() {
                pn.episode.epistemic.sealed_checkpoints_available =
                    sandbox.rewindable_checkpoints_count();
            }

            let is_actor_terminal = matches!(
                pn.status,
                ActorRunStatus::Completed { .. }
                    | ActorRunStatus::Escalated { .. }
                    | ActorRunStatus::Cancelled
            );

            if !is_actor_terminal {
                if pn.episode.epistemic.posture == WorktreePosture::VerifiedDiff {
                    sandbox.select_actor(node_id.actor_id())?;
                    let digest = sandbox.tracked_tree_digest().await?;
                    revalidate_posture(&sandbox, &digest, &mut pn.episode.epistemic.posture);
                }
                live_slots.push(resolved_slot.clone());
                worker.select_kv_slot(resolved_slot.as_str());
                let probe_opt = if warm_kv_already_live {
                    Some(worker.clone_kv_slot_with_role(
                        resolved_slot.as_str(),
                        resolved_slot.as_str(),
                        None,
                        Vec::new(),
                    )?)
                } else {
                    None
                };

                let initial_tape_total = flatten_token_tape(&pn.episode.context_tree).total_tokens;
                let use_warm_kv = probe_opt.as_ref().is_some_and(|probe| {
                    if !probe.existed || probe.seq_len == 0 || probe.seq_len > initial_tape_total {
                        return false;
                    }
                    if tree_has_deflated_turn_from_offset(&pn.episode.context_tree, probe.seq_len) {
                        return false;
                    }
                    let expected_sha = compute_resolved_token_tape_prefix_sha256(
                        &pn.episode.context_tree,
                        &bank_resolution,
                        probe.seq_len,
                    );
                    probe.prefix_sha256.as_deref() == Some(expected_sha.as_str())
                });

                if !use_warm_kv {
                    crate::dom::snapshot_cursor::clear_all_tree_snapshots(
                        &mut pn.episode.context_tree,
                    );
                    pn.episode.epistemic.pending_kv_rollback = false;
                    pn.episode.epistemic.pending_kv_splice = None;
                    pn.episode.epistemic.pending_snapshot_replay = None;
                }

                let tape = flatten_token_tape(&pn.episode.context_tree);
                let coalesced_spans = coalesce_replay_spans(&tape.spans);
                pn.episode.epistemic.context_pressure = classify_context_pressure(
                    tape.total_tokens,
                    pn.episode.epistemic.turns_elapsed,
                    pn.episode.epistemic.collapsible_turns,
                    pn.episode.epistemic.consecutive_folds,
                    config.soft_fold_context_tokens,
                    config.hard_fold_context_tokens,
                );

                if let Some(probe) = probe_opt.filter(|_| use_warm_kv) {
                    if probe.seq_len < tape.total_tokens {
                        let tail_spans = slice_replay_spans_from_token_offset(
                            &coalesced_spans,
                            probe.seq_len,
                        );
                        for span in &tail_spans {
                            prefill_replay_span_or_fallback(
                                worker,
                                span,
                                KvPrefillDisposition::AppendIntraTurnKv,
                            )?;
                        }
                    }
                } else {
                    cold_replay_context_tree_on_selected_slot(worker, &pn.episode.context_tree)?;
                }
            }

            rehydrated_nodes.insert(
                node_id,
                ActorNodeState {
                    id: pn.id,
                    parent: pn.parent,
                    depth: pn.depth,
                    kv_slot: pn.kv_slot,
                    fork_kind: pn.fork_kind,
                    fork_batch_id: pn.fork_batch_id,
                    lease: pn.lease,
                    episode: pn.episode,
                    status: pn.status,
                    inbound_mailbox: pn.inbound_mailbox,
                    active_children: pn.active_children,
                    completed_unmerged_children: pn.completed_unmerged_children,
                    last_rebased_scaffold_commit: pn.last_rebased_scaffold_commit,
                    supervisor_awake_turn_budget: pn.supervisor_awake_turn_budget,
                    charter: pn.charter,
                    boot_splice_outcome: None,
                    replay_tape: pn.replay_tape,
                    last_l23_clause_attn_mass: pn.last_l23_clause_attn_mass,
                },
            );
        }

        let _ = sandbox.select_actor(persisted.root_id.actor_id());
        let max_gpu = config.max_concurrent_gpu_slots.max(1);
        let mut lru_gpu_slots: Vec<KvSlotId> = persisted
            .lru_gpu_slots
            .into_iter()
            .map(|s| {
                rehydrated_nodes
                    .values()
                    .find(|n| n.kv_slot == s)
                    .map_or(s, |n| n.kv_slot.clone())
            })
            .filter(|s| live_slots.contains(s))
            .collect();
        for ls in live_slots {
            if !lru_gpu_slots.contains(&ls) {
                lru_gpu_slots.push(ls);
            }
        }
        if lru_gpu_slots.is_empty() {
            lru_gpu_slots.push(config.resolve_actor_kv_slot(&persisted.root_id));
        }
        lru_gpu_slots.truncate(max_gpu);
        worker.page_inactive_slots(lru_gpu_slots.clone())?;

        persisted
            .initial_root_episode_state
            .apply_resource_profile(&config.resource_profile);

        let mut spawn_order = persisted.spawn_order;
        for id in rehydrated_nodes.keys() {
            if !spawn_order.contains(id) {
                spawn_order.push(id.clone());
            }
        }

        Ok(Self {
            config,
            base_seed,
            root_id: persisted.root_id,
            initial_root_episode_state: persisted.initial_root_episode_state,
            sandbox,
            bpe_encoder,
            nodes: rehydrated_nodes,
            spawn_order,
            next_fork_batch_id: max_fork_batch_id.max(1),
            lru_gpu_slots,
            turn_records: Vec::new(),
            total_turns_executed: persisted.total_turns_executed,
            turns_at_last_pause: persisted.total_turns_executed,
            last_checkpoint_pause: None,
            step_pause_events: Vec::new(),
            capture_request: CaptureRequest::none(),
            deflation_vault_dir: None,
            last_turn_pre_state: None,
            last_turn_tokens: Vec::new(),
        })
    }

    /// Resume an [`ActorScheduler`] directly from a persisted root [`ExoEpisodeState`]
    /// (preserving existing `ContextTree` `TurnRecord`s, monotonic next `TurnId`, and
    /// `ExoEpistemicState` with zero prompt-stuffing or `ContextTree` resets).
    ///
    /// - When `warm_kv_already_live == true`: selects `root_kv_slot` without resetting the warm
    ///   VRAM KV cache, prefilling only any newly appended tail spans beyond the live slot's
    ///   current `seq_len`.
    /// - When `warm_kv_already_live == false`: resets `root_kv_slot` and replays
    ///   `flatten_token_tape(&persisted_state.context_tree).spans` via `prefill_token_batches`.
    #[allow(clippy::too_many_arguments)]
    pub async fn resume_persisted_root<W: WorkerTransport + ?Sized>(
        worker: &mut W,
        mut sandbox: JjSandbox<P>,
        mut persisted_state: ExoEpisodeState,
        prior_turns_executed: u32,
        config: ActorSchedulerConfig,
        base_seed: u64,
        bpe_encoder: Arc<dyn PlainBpeEncoder>,
        warm_kv_already_live: bool,
    ) -> Result<Self, SchedulerError> {
        if persisted_state.epistemic.active_children > 0
            || persisted_state.epistemic.has_suspended_children
        {
            return Err(SchedulerError::Harness(
                HarnessInternalError::InvalidStateTransition {
                    detail: format!(
                        "cannot resume persisted root state with dangling live child actors (active_children={}, has_suspended_children={})",
                        persisted_state.epistemic.active_children,
                        persisted_state.epistemic.has_suspended_children,
                    ),
                },
            ));
        }

        validate_tree_turn_span_consistency(&persisted_state.context_tree).map_err(|detail| {
            SchedulerError::Harness(HarnessInternalError::InvalidStateTransition { detail })
        })?;

        let root_actor = sandbox.lease().actor_id.clone();
        let root_id = ActorNodeId(root_actor.clone());
        let root_slot = config.resolve_actor_kv_slot(&root_id);
        let root_lease = sandbox.lease().clone();
        let access_mode = if root_lease.read_only {
            SessionAccessMode::ReadOnly
        } else {
            SessionAccessMode::ReadWrite
        };

        sandbox.select_actor(&root_actor)?;
        let initial_scaffold = sandbox.actor_effective_commit(&root_actor).await?;

        let collapsible = count_turn_records_in_tree(&persisted_state.context_tree);
        let max_next_turn_id = max_next_turn_id_in_tree(&persisted_state.context_tree);

        if persisted_state.epistemic.posture == WorktreePosture::VerifiedDiff {
            let digest = sandbox.tracked_tree_digest().await?;
            revalidate_posture(&sandbox, &digest, &mut persisted_state.epistemic.posture);
        }
        persisted_state.epistemic.access_mode = access_mode;
        persisted_state.epistemic.actor_role = crate::automaton::ExoActorRole::RootSupervisor;
        persisted_state.epistemic.has_writable_paths = root_lease.has_writable_paths();
        persisted_state.epistemic.collapsible_turns = collapsible;
        persisted_state.epistemic.turns_elapsed = persisted_state
            .epistemic
            .turns_elapsed
            .max(collapsible)
            .max(max_next_turn_id);
        persisted_state.epistemic.sealed_checkpoints_available =
            sandbox.rewindable_checkpoints_count();
        infer_goal_clause_spans_if_empty(&mut persisted_state, bpe_encoder.as_ref());
        persisted_state.apply_resource_profile(&config.resource_profile);

        let mut lru_gpu_slots = vec![root_slot.clone()];
        let max_gpu = config.max_concurrent_gpu_slots.max(1);
        lru_gpu_slots.truncate(max_gpu);
        worker.page_inactive_slots(lru_gpu_slots.clone())?;
        worker.select_kv_slot(root_slot.as_str());

        let probe_opt = if warm_kv_already_live {
            Some(worker.clone_kv_slot_with_role(
                root_slot.as_str(),
                root_slot.as_str(),
                None,
                Vec::new(),
            )?)
        } else {
            None
        };

        let bank_resolution = worker.bank_resolution_policy();
        let initial_tape_total = flatten_token_tape(&persisted_state.context_tree).total_tokens;
        let use_warm_kv = probe_opt.as_ref().is_some_and(|probe| {
            if !probe.existed || probe.seq_len == 0 || probe.seq_len > initial_tape_total {
                return false;
            }
            if tree_has_deflated_turn_from_offset(&persisted_state.context_tree, probe.seq_len) {
                return false;
            }
            let expected_sha = compute_resolved_token_tape_prefix_sha256(
                &persisted_state.context_tree,
                &bank_resolution,
                probe.seq_len,
            );
            probe.prefix_sha256.as_deref() == Some(expected_sha.as_str())
        });

        if !use_warm_kv {
            crate::dom::snapshot_cursor::clear_all_tree_snapshots(
                &mut persisted_state.context_tree,
            );
            persisted_state.epistemic.pending_kv_rollback = false;
            persisted_state.epistemic.pending_kv_splice = None;
            persisted_state.epistemic.pending_snapshot_replay = None;
        }

        let tape = flatten_token_tape(&persisted_state.context_tree);
        let coalesced_spans = coalesce_replay_spans(&tape.spans);
        persisted_state.epistemic.context_pressure = classify_context_pressure(
            tape.total_tokens,
            persisted_state.epistemic.turns_elapsed,
            persisted_state.epistemic.collapsible_turns,
            persisted_state.epistemic.consecutive_folds,
            config.soft_fold_context_tokens,
            config.hard_fold_context_tokens,
        );

        if let Some(probe) = probe_opt.filter(|_| use_warm_kv) {
            if probe.seq_len < tape.total_tokens {
                let tail_spans =
                    slice_replay_spans_from_token_offset(&coalesced_spans, probe.seq_len);
                for span in &tail_spans {
                    prefill_replay_span_or_fallback(
                        worker,
                        span,
                        KvPrefillDisposition::AppendIntraTurnKv,
                    )?;
                }
            }
        } else {
            cold_replay_context_tree_on_selected_slot(worker, &persisted_state.context_tree)?;
        }

        let initial_root_episode_state = persisted_state.clone();
        let root_replay_tape = initial_replay_tape_for_episode(&persisted_state);

        let mut nodes = BTreeMap::new();
        nodes.insert(
            root_id.clone(),
            ActorNodeState {
                id: root_id.clone(),
                parent: None,
                depth: 0,
                kv_slot: root_slot,
                fork_kind: ExoForkKind::Subtasks,
                fork_batch_id: 0,
                lease: root_lease,
                episode: persisted_state,
                status: ActorRunStatus::Runnable,
                inbound_mailbox: Vec::new(),
                active_children: Vec::new(),
                completed_unmerged_children: Vec::new(),
                last_rebased_scaffold_commit: initial_scaffold,
                supervisor_awake_turn_budget: 0,
                charter: None,
                boot_splice_outcome: None,
                replay_tape: root_replay_tape,
                last_l23_clause_attn_mass: Vec::new(),
            },
        );

        Ok(Self {
            config,
            base_seed,
            root_id: root_id.clone(),
            initial_root_episode_state,
            sandbox,
            bpe_encoder,
            nodes,
            spawn_order: vec![root_id],
            next_fork_batch_id: 1,
            lru_gpu_slots,
            turn_records: Vec::new(),
            total_turns_executed: prior_turns_executed,
            turns_at_last_pause: prior_turns_executed,
            last_checkpoint_pause: None,
            step_pause_events: Vec::new(),
            capture_request: CaptureRequest::none(),
            deflation_vault_dir: None,
            last_turn_pre_state: None,
            last_turn_tokens: Vec::new(),
        })
    }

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

    fn touch_gpu_slots<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        pinned: &[KvSlotId],
    ) -> Result<(), SchedulerError> {
        for slot in pinned.iter().rev() {
            self.lru_gpu_slots.retain(|s| s != slot);
            self.lru_gpu_slots.insert(0, slot.clone());
        }
        let live_slots: BTreeSet<KvSlotId> = self
            .nodes
            .values()
            .filter(|n| {
                matches!(
                    n.status,
                    ActorRunStatus::Runnable
                        | ActorRunStatus::WaitingForChildren
                        | ActorRunStatus::SuspendedOnParent
                )
            })
            .map(|n| n.kv_slot.clone())
            .collect();
        self.lru_gpu_slots.retain(|s| live_slots.contains(s));
        let budget = self.config.max_concurrent_gpu_slots.max(1).max(pinned.len());
        let resident: Vec<KvSlotId> = self.lru_gpu_slots.iter().take(budget).cloned().collect();
        worker.page_inactive_slots(resident)?;
        Ok(())
    }

    fn refresh_actor_epistemic_pressure(&mut self, actor_id: &ActorNodeId) {
        let has_suspended = self
            .nodes
            .get(actor_id)
            .map(|n| n.active_children.clone())
            .unwrap_or_default()
            .iter()
            .any(|cid| {
                self.nodes
                    .get(cid)
                    .is_some_and(|c| c.status == ActorRunStatus::SuspendedOnParent)
            });
        let soft_cap = self.config.soft_fold_context_tokens;
        let hard_cap = self.config.hard_fold_context_tokens;
        if let Some(node) = self.nodes.get_mut(actor_id) {
            let total_tokens = flatten_token_tape(&node.episode.context_tree).total_tokens;
            let collapsible = count_turn_records_in_tree(&node.episode.context_tree);
            node.episode.epistemic.collapsible_turns = collapsible;
            node.episode.epistemic.has_suspended_children = has_suspended;
            node.episode.epistemic.context_pressure = classify_context_pressure(
                total_tokens,
                node.episode.epistemic.turns_elapsed,
                collapsible,
                node.episode.epistemic.consecutive_folds,
                soft_cap,
                hard_cap,
            );
        }
    }

    fn drop_actor_kv_slot<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        slot: &KvSlotId,
    ) -> Result<(), SchedulerError> {
        self.lru_gpu_slots.retain(|s| s != slot);
        let _ = worker.drop_kv_slot(slot.as_str())?;
        Ok(())
    }

    async fn cancel_descendant_subtree<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        supervisor_id: &ActorNodeId,
    ) -> Result<(), SchedulerError> {
        let mut stack = vec![supervisor_id.clone()];
        let mut to_cancel = Vec::new();
        while let Some(sup_id) = stack.pop() {
            let children = self
                .nodes
                .get_mut(&sup_id)
                .map(|n| std::mem::take(&mut n.active_children))
                .unwrap_or_default();
            for cid in children {
                stack.push(cid.clone());
                to_cancel.push(cid);
            }
        }
        for cid in to_cancel {
            let slot_opt = self.nodes.get_mut(&cid).map(|c| {
                c.status = ActorRunStatus::Cancelled;
                c.kv_slot.clone()
            });
            if let Some(slot) = slot_opt {
                self.drop_actor_kv_slot(worker, &slot)?;
            }
            self.sandbox
                .cleanup_child_workspace(cid.actor_id(), None)
                .await?;
        }
        Ok(())
    }

    fn maybe_inject_soft_high_water_warning(
        &self,
        actor_id: &ActorNodeId,
        completed: &CompletedRelayTurn<InklingExoIsaProtocol>,
        outcome: &mut ExoToolOutcome,
    ) {
        let soft_cap = self.config.soft_fold_context_tokens;
        let hard_cap = self.config.hard_fold_context_tokens;
        if soft_cap == 0 {
            return;
        }
        let Some(node) = self.nodes.get(actor_id) else {
            return;
        };
        let next_collapsible = count_turn_records_in_tree(&node.episode.context_tree) + 1;
        if next_collapsible < 2 {
            return;
        }
        let existing_tokens = flatten_token_tape(&node.episode.context_tree).total_tokens;
        let action_tokens: usize = completed.spans.iter().map(|s| s.token_ids.len()).sum();
        let approx_kv = existing_tokens + action_tokens;
        let plate_payload =
            outcome.format_plate24b_payload(TurnId(node.episode.epistemic.turns_elapsed), approx_kv);
        let ExoToolOutcome::Ok {
            rendered_wire_body, ..
        } = outcome
        else {
            return;
        };
        let obs_tokens_est = match encode_plain_internal(self.bpe_encoder.as_ref(), &plate_payload)
        {
            Ok(b_bpe) => FramedWireTokens::frame_role_text(ExoRoleEnvelope::Tool, &b_bpe).len(),
            Err(_) => plate_payload.len() / 3 + 6,
        };
        let projected = existing_tokens + action_tokens + obs_tokens_est;
        if projected < soft_cap {
            return;
        }
        let footer = if hard_cap > 0 && projected >= hard_cap {
            format!(
                "[context_pressure=hard_fold_required tokens={projected}/{hard_cap} -- next turn requires fold to compact stale turns]"
            )
        } else if hard_cap > 0 {
            format!(
                "[context_pressure=soft_high_water tokens={projected}/{hard_cap} -- run fold soon to compact stale turns]"
            )
        } else {
            format!(
                "[context_pressure=soft_high_water tokens={projected} -- run fold soon to compact stale turns]"
            )
        };
        *rendered_wire_body = ObservationBudgeter::budget_with_preserved_footer(
            rendered_wire_body,
            &footer,
            MAX_OBSERVATION_BYTES,
            MAX_SINGLE_READ_LINE_BYTES,
        );
    }

    fn select_next_actor(&mut self) -> Result<Option<ActorNodeId>, SchedulerError> {
        if self.is_root_terminal() {
            return Ok(None);
        }
        let awake_budget = self.supervisor_awake_budget();

        // Wake any `WaitingForChildren` supervisor that received an inbound mailbox message.
        for id in &self.spawn_order {
            if let Some(node) = self.nodes.get_mut(id) {
                if node.status == ActorRunStatus::WaitingForChildren
                    && !node.inbound_mailbox.is_empty()
                {
                    node.status = ActorRunStatus::Runnable;
                    if !node.active_children.is_empty() {
                        node.supervisor_awake_turn_budget =
                            node.supervisor_awake_turn_budget.max(awake_budget);
                    }
                }
            }
        }

        // Priority 1: Runnable supervisor with active children (`!active_children.is_empty()`),
        // pending inbound mailbox, or a child suspended on it (`blocking=true`).
        for id in &self.spawn_order {
            let Some(node) = self.nodes.get(id) else {
                continue;
            };
            if node.status != ActorRunStatus::Runnable {
                continue;
            }
            let has_suspended_child = node.active_children.iter().any(|cid| {
                self.nodes
                    .get(cid)
                    .is_some_and(|c| c.status == ActorRunStatus::SuspendedOnParent)
            });
            if !node.active_children.is_empty()
                || !node.inbound_mailbox.is_empty()
                || has_suspended_child
            {
                return Ok(Some(id.clone()));
            }
        }

        // Priority 2: Deepest runnable actor (subagents before supervisors).
        let mut best: Option<(u32, ActorNodeId)> = None;
        for id in &self.spawn_order {
            if let Some(node) = self.nodes.get(id) {
                if node.status == ActorRunStatus::Runnable {
                    let replace = match &best {
                        None => true,
                        Some((best_depth, _)) => node.depth > *best_depth,
                    };
                    if replace {
                        best = Some((node.depth, id.clone()));
                    }
                }
            }
        }
        if let Some((_, chosen)) = best {
            return Ok(Some(chosen));
        }

        let suspended_actors = self
            .nodes
            .values()
            .filter(|n| {
                matches!(
                    n.status,
                    ActorRunStatus::WaitingForChildren | ActorRunStatus::SuspendedOnParent
                )
            })
            .count();
        Err(SchedulerError::DeadlockedActors { suspended_actors })
    }

    fn drain_actor_mailbox<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        actor_id: &ActorNodeId,
    ) -> Result<(), SchedulerError> {
        let (slot, cur_turns_elapsed, pending) = {
            let Some(node) = self.nodes.get_mut(actor_id) else {
                return Err(SchedulerError::UnknownActor {
                    actor: actor_id.clone(),
                });
            };
            if node.inbound_mailbox.is_empty() {
                return Ok(());
            }
            (
                node.kv_slot.clone(),
                node.episode.epistemic.turns_elapsed,
                std::mem::take(&mut node.inbound_mailbox),
            )
        };

        self.touch_gpu_slots(worker, std::slice::from_ref(&slot))?;
        worker.select_kv_slot(slot.as_str());

        let mut saw_parent_directive = false;
        for msg in pending {
            if matches!(msg, SupervisorMailboxMsg::FromParent { .. }) {
                saw_parent_directive = true;
            }
            let (role, title, header_tag, body) = format_mailbox_envelope(&msg);
            let header_bpe = encode_plain_internal(self.bpe_encoder.as_ref(), &header_tag)?;
            let body_bpe = encode_plain_internal(self.bpe_encoder.as_ref(), &body)?;
            let framed = FramedWireTokens::frame_exo_role_obs(role, &header_bpe, &body_bpe);
            let wire = format!(
                "{}{header_tag}<|content_text|>{body}<|end_message|>",
                role.token_str()
            );
            prefill_framed_tokens_or_fallback(
                worker,
                CartridgeBank::Base,
                PenOwner::HarnessPen,
                &framed,
                wire.clone(),
                KvPrefillDisposition::AppendIntraTurnKv,
            )?;
            if let Some(node) = self.nodes.get_mut(actor_id) {
                node.episode.context_tree.children.push(RoseTree {
                    label: ContextNode::FoldedSection {
                        title,
                        markdown_body: body,
                        wire_text: wire,
                        tokens: framed,
                        post_node_snapshot: None,
                    },
                    children: Vec::new(),
                });
            }
        }

        if saw_parent_directive {
            self.sandbox
                .advance_actor_rewind_floor(actor_id.actor_id(), TurnId(cur_turns_elapsed));
        }
        Ok(())
    }

    async fn rebase_children_if_parent_advanced(
        &mut self,
        parent_id: &ActorNodeId,
    ) -> Result<(), SchedulerError> {
        let (active_children, prev_scaffold) = {
            let Some(parent_node) = self.nodes.get(parent_id) else {
                return Err(SchedulerError::UnknownActor {
                    actor: parent_id.clone(),
                });
            };
            if parent_node.active_children.is_empty() {
                return Ok(());
            }
            (
                parent_node.active_children.clone(),
                parent_node.last_rebased_scaffold_commit.clone(),
            )
        };

        let current_parent_commit = self
            .sandbox
            .actor_effective_commit(parent_id.actor_id())
            .await?;
        if current_parent_commit == prev_scaffold {
            return Ok(());
        }

        let child_actors: Vec<ActorId> = active_children
            .iter()
            .map(|cid| cid.actor_id().clone())
            .collect();
        // `rebase_children_onto_updated_scaffold` pre-probes mergeability via `jj new --no-edit`
        // + `jj abandon` first, so conflicts never mutate any child workspace or need `jj op restore`!
        let outcomes = self
            .sandbox
            .rebase_children_onto_updated_scaffold(&current_parent_commit, &child_actors)
            .await?;

        let awake_budget = self.supervisor_awake_budget();
        if let Some(conflicted) = outcomes.iter().find(|r| r.has_conflicts) {
            let paths = conflicted
                .conflicted_paths
                .iter()
                .map(WorkspaceRelPath::as_str)
                .collect::<Vec<_>>()
                .join(", ");
            let conflict_child = ActorNodeId(conflicted.child_actor.clone());
            if let Some(parent_node) = self.nodes.get_mut(parent_id) {
                parent_node.last_rebased_scaffold_commit = current_parent_commit.clone();
                parent_node
                    .inbound_mailbox
                    .push(SupervisorMailboxMsg::FromChild {
                        child: conflict_child,
                        request: MsgParentRequest {
                            intent: format!(
                                "[auto-rebase onto updated @scaffold `{current_parent_commit}` conflicted on [{paths}] and was aborted cleanly; coordinate via msg_subagent or resolve at merge time]"
                            ),
                            symbol: None,
                            sig: None,
                            blocking: false,
                        },
                    });
                parent_node.supervisor_awake_turn_budget = awake_budget;
                if parent_node.status == ActorRunStatus::WaitingForChildren {
                    parent_node.status = ActorRunStatus::Runnable;
                }
            }
            return Ok(());
        }

        if let Some(parent_node) = self.nodes.get_mut(parent_id) {
            parent_node.last_rebased_scaffold_commit = current_parent_commit;
        }
        Ok(())
    }

    fn resolve_child_actor_id(
        parent_id: &ActorNodeId,
        raw_name: &str,
    ) -> Result<ActorNodeId, SchedulerError> {
        let clean = raw_name.trim().trim_matches('/');
        let candidate = if parent_id.actor_id() == &ActorId::root() {
            clean.to_string()
        } else {
            format!("{}/{clean}", parent_id.actor_id())
        };
        let actor_id = ActorId::new(candidate).map_err(HarnessInternalError::ActorId)?;
        Ok(ActorNodeId(actor_id))
    }

    async fn handle_fork_request<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        parent_id: &ActorNodeId,
        fork_req: &ForkRequest,
        parent_pre_fork_snapshot: Option<&SnapshotId>,
    ) -> Result<String, SchedulerError> {
        let subtasks = fork_req.subtasks.as_slice();
        if subtasks.len() > self.config.max_children_per_fork {
            return Err(SchedulerError::MaxForkFanoutExceeded {
                requested_children: subtasks.len(),
                max_children_per_fork: self.config.max_children_per_fork,
            });
        }

        let (
            parent_depth,
            parent_slot,
            parent_lease,
            parent_posture,
            parent_turns_elapsed,
            parent_role_stance,
            parent_clause_spans,
            parent_tree,
            parent_dirty_paths,
            parent_dirty_rev,
            existing_active_children,
        ) = {
            let Some(parent) = self.nodes.get(parent_id) else {
                return Err(SchedulerError::UnknownActor {
                    actor: parent_id.clone(),
                });
            };
            (
                parent.depth,
                parent.kv_slot.clone(),
                parent.lease.clone(),
                parent.episode.epistemic.posture,
                parent.episode.epistemic.turns_elapsed,
                parent.episode.epistemic.role_stance,
                parent.episode.clause_token_spans.clone(),
                parent.episode.context_tree.clone(),
                parent.episode.uncommitted_dirty_paths.clone(),
                parent.episode.dirty_base_rev_short.clone(),
                parent.active_children.clone(),
            )
        };

        let requested_depth = parent_depth.saturating_add(1);
        if requested_depth > self.config.max_tree_depth {
            return Err(SchedulerError::MaxTreeDepthExceeded {
                requested_depth,
                max_tree_depth: self.config.max_tree_depth,
            });
        }

        // Resolve child IDs & monotonically attenuated leases (`child ⊆ parent.lease`), checking
        // duplicates and pairwise disjointness across existing and newly requested siblings.
        let mut planned_children: Vec<(ActorNodeId, WorkspaceLease, SubtaskSpec)> =
            Vec::with_capacity(subtasks.len());
        let mut existing_lease_list: Vec<(ActorNodeId, WorkspaceLease)> = Vec::new();
        let mut new_lease_list: Vec<(ActorNodeId, WorkspaceLease)> =
            Vec::with_capacity(subtasks.len());
        let mut existing_sibling_prefix_sets: Vec<OwnedPathSet> = Vec::new();

        for existing_cid in &existing_active_children {
            if let Some(existing_node) = self.nodes.get(existing_cid) {
                existing_lease_list.push((existing_cid.clone(), existing_node.lease.clone()));
                if matches!(existing_node.lease.owned_paths, OwnedPathSet::Prefixes(_)) {
                    existing_sibling_prefix_sets.push(existing_node.lease.owned_paths.clone());
                }
            }
        }

        for sub in subtasks {
            let child_id = Self::resolve_child_actor_id(parent_id, &sub.name)?;
            if self.nodes.contains_key(&child_id)
                || planned_children.iter().any(|(cid, _, _)| cid == &child_id)
            {
                return Err(SchedulerError::DuplicateActor { actor: child_id });
            }

            let attenuated = AttenuatedChildLease::for_fork_subtask(
                parent_id,
                &parent_lease,
                parent_posture,
                &child_id,
                sub.role_stance,
                &sub.owned_paths,
            )?;
            let runtime_lease = attenuated.into_lease();
            new_lease_list.push((child_id.clone(), runtime_lease.clone()));
            planned_children.push((child_id, runtime_lease, sub.clone()));
        }

        validate_disjoint_fork_leases(fork_req.kind, &existing_lease_list, &new_lease_list)?;

        let parent_scaffold_commit = self
            .sandbox
            .actor_effective_commit(parent_id.actor_id())
            .await?;
        let base_git_rev = self.sandbox.base_git_rev().to_string();
        let charter_max_tokens = self
            .config
            .resource_profile
            .doorway_charter_max_tokens
            .max(64);
        let rut_cos_threshold = self
            .config
            .resource_profile
            .breakpoints
            .rut_v41_cos_threshold;

        let fork_batch_id = self.next_fork_batch_id;
        self.next_fork_batch_id = self.next_fork_batch_id.saturating_add(1);

        let mut spawned_labels = Vec::with_capacity(planned_children.len());
        let mut spawned_ids = Vec::with_capacity(planned_children.len());

        for (idx, (child_id, child_lease, subtask)) in planned_children.into_iter().enumerate() {
            let spawned_ws = self
                .sandbox
                .spawn_child_workspace(
                    parent_id.actor_id(),
                    child_id.actor_id(),
                    child_lease.clone(),
                )
                .await?;

            // Collect BOTH co-spawned AND already-active sibling `owned_paths` sets so double-blind
            // children never see sibling files in `@scaffold` diff!
            let mut excluded_sibling_sets: Vec<OwnedPathSet> = existing_sibling_prefix_sets.clone();
            for (sib_idx, sib_spec) in subtasks.iter().enumerate() {
                if sib_idx == idx {
                    continue;
                }
                if matches!(sib_spec.owned_paths, OwnedPathSet::Prefixes(_)) {
                    excluded_sibling_sets.push(sib_spec.owned_paths.clone());
                }
            }

            let filtered_diff = self
                .sandbox
                .diff_between_commits_filtered(
                    &base_git_rev,
                    &spawned_ws.scaffold_commit_id,
                    &excluded_sibling_sets,
                )
                .await?;

            let (access_mode, initial_posture) = if subtask.role_stance == ExoRoleStance::Reviewer {
                self.sandbox
                    .set_actor_comparison_base(child_id.actor_id(), base_git_rev.clone())?;
                self.sandbox
                    .set_actor_lease(child_id.actor_id(), child_lease.clone())?;
                self.sandbox.select_actor(child_id.actor_id())?;
                let rev_digest = self.sandbox.tracked_tree_digest().await?;
                let posture = if rev_digest.non_empty_vs_base {
                    WorktreePosture::DirtyUnverified
                } else {
                    WorktreePosture::Clean
                };
                (SessionAccessMode::ReadWrite, posture)
            } else {
                (SessionAccessMode::ReadWrite, WorktreePosture::Clean)
            };

            let mut charter_subtask = subtask.clone();
            if fork_req.kind == ExoForkKind::Speculative {
                if let Some(first_sub) = subtasks.first() {
                    if first_sub.role_stance == subtask.role_stance
                        && first_sub.owned_paths == subtask.owned_paths
                    {
                        charter_subtask.contract = first_sub.contract.clone();
                    }
                }
            }
            let built_charter = build_subagent_charter_with_bpe(
                parent_id,
                &child_id,
                &charter_subtask,
                fork_req.kind,
                child_lease.read_only,
                &filtered_diff,
                charter_max_tokens,
                self.bpe_encoder.as_ref(),
            );
            if let Some(ref spilled_diff) = built_charter.spilled_scaffold_diff {
                self.sandbox
                    .write_actor_spill_file(child_id.actor_id(), "scaffold.diff", spilled_diff)
                    .await?;
            }
            let charter = built_charter.charter;
            let child_slot = self.config.resolve_actor_kv_slot(&child_id);

            let (mut child_episode, boot_splice_outcome) = match &subtask.boot_mode {
                ForkBootMode::DoorwayFresh => {
                    self.touch_gpu_slots(worker, std::slice::from_ref(&child_slot))?;
                    let ep = boot_doorway_fresh_child(
                        worker,
                        &child_slot,
                        &charter,
                        subtask.role_stance,
                        access_mode,
                        initial_posture,
                        self.bpe_encoder.as_ref(),
                    )?;
                    (ep, None)
                }
                ForkBootMode::CachedClone { boot_trim_script } => {
                    self.touch_gpu_slots(worker, &[child_slot.clone(), parent_slot.clone()])?;
                    let outcome = boot_cached_clone_child(
                        worker,
                        &mut self.sandbox,
                        &parent_slot,
                        parent_role_stance,
                        &parent_clause_spans,
                        parent_pre_fork_snapshot,
                        &child_id,
                        &child_slot,
                        &parent_tree,
                        &charter,
                        boot_trim_script.as_deref(),
                        subtask.role_stance,
                        access_mode,
                        initial_posture,
                        self.bpe_encoder.as_ref(),
                    )
                    .await?;
                    let boot_splice = outcome.lineage.boot_splice_outcome().cloned();
                    (outcome.state, boot_splice)
                }
            };
            child_episode.epistemic.child_fork_kind = Some(fork_req.kind);
            child_episode.epistemic.has_writable_paths = child_lease.has_writable_paths();
            child_episode.apply_resource_profile(&self.config.resource_profile);
            let _ = rut_cos_threshold;
            if subtask.role_stance == ExoRoleStance::Reviewer && !parent_dirty_paths.is_empty() {
                child_episode.uncommitted_dirty_paths = parent_dirty_paths.clone();
                child_episode.dirty_base_rev_short = parent_dirty_rev.clone();
            }
            let child_replay_tape = initial_replay_tape_for_episode(&child_episode);

            spawned_labels.push(format!("{} ({:?})", child_id, subtask.role_stance));
            spawned_ids.push(child_id.clone());
            self.spawn_order.push(child_id.clone());
            self.nodes.insert(
                child_id.clone(),
                ActorNodeState {
                    id: child_id,
                    parent: Some(parent_id.clone()),
                    depth: requested_depth,
                    kv_slot: child_slot,
                    fork_kind: fork_req.kind,
                    fork_batch_id,
                    lease: child_lease,
                    episode: child_episode,
                    status: ActorRunStatus::Runnable,
                    inbound_mailbox: Vec::new(),
                    active_children: Vec::new(),
                    completed_unmerged_children: Vec::new(),
                    last_rebased_scaffold_commit: spawned_ws.scaffold_commit_id,
                    supervisor_awake_turn_budget: 0,
                    charter: Some(charter),
                    boot_splice_outcome,
                    replay_tape: child_replay_tape,
                    last_l23_clause_attn_mass: Vec::new(),
                },
            );
        }

        // RC-2: parent cannot rewind past an active fork boundary.
        self.sandbox
            .advance_actor_rewind_floor(parent_id.actor_id(), TurnId(parent_turns_elapsed));

        if let Some(parent) = self.nodes.get_mut(parent_id) {
            parent.last_rebased_scaffold_commit = parent_scaffold_commit;
            parent.active_children.extend(spawned_ids);
        }
        let budget_slots: Vec<KvSlotId> = self.lru_gpu_slots.clone();
        self.touch_gpu_slots(worker, &budget_slots[..budget_slots.len().min(1)])?;

        Ok(format!(
            "spawned {} subagent(s): {}",
            spawned_labels.len(),
            spawned_labels.join(", ")
        ))
    }

    async fn finalize_ready_child_batch_for_parent(
        &mut self,
        parent_id: &ActorNodeId,
    ) -> Result<bool, SchedulerError> {
        let should_finalize = self.nodes.get(parent_id).is_some_and(|p| {
            p.active_children.is_empty() && !p.completed_unmerged_children.is_empty()
        });
        if !should_finalize {
            return Ok(false);
        }

        let batch = self
            .nodes
            .get_mut(parent_id)
            .map(|p| std::mem::take(&mut p.completed_unmerged_children))
            .unwrap_or_default();

        // Separate 0-edit / `Reviewer` children (`sha == scaffold_commit_id` or `0` writable paths)
        // from children that actually produced tracked commits to merge!
        let mut merge_commit_pairs: Vec<(ActorId, String)> = Vec::new();
        for (cid, _, sha) in &batch {
            let (has_writable, scaffold_sha) = self
                .nodes
                .get(cid)
                .map(|n| {
                    (
                        n.lease.has_writable_paths(),
                        n.last_rebased_scaffold_commit.clone(),
                    )
                })
                .unwrap_or((true, String::new()));
            if has_writable && *sha != scaffold_sha {
                merge_commit_pairs.push((cid.actor_id().clone(), sha.clone()));
            }
        }

        if merge_commit_pairs.is_empty() {
            for (cid, _, _) in &batch {
                self.sandbox
                    .cleanup_child_workspace(cid.actor_id(), None)
                    .await?;
            }
            self.sandbox.select_actor(parent_id.actor_id())?;
            let parent_digest = self.sandbox.tracked_tree_digest().await?;
            if let Some(parent_node) = self.nodes.get_mut(parent_id) {
                parent_node.episode.epistemic = advance(
                    parent_node.episode.epistemic.clone(),
                    &ExoTransitionEvent::SubagentIntegrated {
                        remaining_active_children: 0,
                        tracked_diff_nonempty_vs_base: false,
                    },
                )?;
                parent_node.last_rebased_scaffold_commit = parent_digest.jj_commit_id;
                for (cid, resp, sha) in batch {
                    parent_node
                        .inbound_mailbox
                        .push(SupervisorMailboxMsg::ChildCompleted {
                            child: cid,
                            summary: resp.summary,
                            merged_paths: resp.changed_paths,
                            jj_commit_id: sha,
                        });
                }
                parent_node.supervisor_awake_turn_budget = 0;
                parent_node.status = ActorRunStatus::Runnable;
            }
            return Ok(true);
        }

        let parent_before_digest = self
            .sandbox
            .actor_tracked_tree_digest(parent_id.actor_id())
            .await?;
        let merge_msg = format!(
            "octo-merge {} subagent(s) into {}",
            merge_commit_pairs.len(),
            parent_id
        );
        let merge_out = self
            .sandbox
            .octo_merge_children(parent_id.actor_id(), &merge_commit_pairs, &merge_msg)
            .await?;

        if merge_out.has_conflicts {
            // `octo_merge_children` already rolled back the parent workspace actor-locally!
            for (cid, _, _) in &batch {
                self.sandbox
                    .cleanup_child_workspace_preserving_bookmark(cid.actor_id())
                    .await?;
            }
            self.sandbox.select_actor(parent_id.actor_id())?;
            let parent_digest = self.sandbox.tracked_tree_digest().await?;
            let unmerged_children: Vec<(ActorNodeId, String, String)> = batch
                .into_iter()
                .map(|(cid, resp, sha)| (cid, sha, resp.summary))
                .collect();
            if let Some(parent_node) = self.nodes.get_mut(parent_id) {
                parent_node.episode.epistemic = advance(
                    parent_node.episode.epistemic.clone(),
                    &ExoTransitionEvent::SubagentIntegrated {
                        remaining_active_children: 0,
                        tracked_diff_nonempty_vs_base: true,
                    },
                )?;
                parent_node.last_rebased_scaffold_commit = parent_digest.jj_commit_id;
                parent_node
                    .inbound_mailbox
                    .push(SupervisorMailboxMsg::ChildMergeConflict {
                        children: unmerged_children,
                        conflicted_paths: merge_out.conflicted_paths,
                    });
                parent_node.supervisor_awake_turn_budget = 0;
                parent_node.status = ActorRunStatus::Runnable;
            }
            return Ok(true);
        }

        for (cid, _, _) in &batch {
            self.sandbox
                .cleanup_child_workspace(cid.actor_id(), None)
                .await?;
        }
        self.sandbox.select_actor(parent_id.actor_id())?;
        let parent_after_digest = self.sandbox.tracked_tree_digest().await?;
        let child_changed_parent_tree =
            parent_after_digest.diff_sha256 != parent_before_digest.diff_sha256
                && parent_after_digest.non_empty_vs_base;

        if let Some(parent_node) = self.nodes.get_mut(parent_id) {
            parent_node.episode.epistemic = advance(
                parent_node.episode.epistemic.clone(),
                &ExoTransitionEvent::SubagentIntegrated {
                    remaining_active_children: 0,
                    tracked_diff_nonempty_vs_base: child_changed_parent_tree,
                },
            )?;
            parent_node.last_rebased_scaffold_commit = parent_after_digest.jj_commit_id;
            for (cid, resp, sha) in batch {
                parent_node
                    .inbound_mailbox
                    .push(SupervisorMailboxMsg::ChildCompleted {
                        child: cid,
                        summary: resp.summary,
                        merged_paths: resp.changed_paths,
                        jj_commit_id: sha,
                    });
            }
            parent_node.supervisor_awake_turn_budget = 0;
            parent_node.status = ActorRunStatus::Runnable;
        }
        Ok(true)
    }

    async fn integrate_completed_child<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        child_id: &ActorNodeId,
        response: &RespondRequest,
    ) -> Result<(), SchedulerError> {
        let (parent_id_opt, child_slot, fork_kind, child_fork_batch_id, child_writable, child_posture) = {
            let Some(child_node) = self.nodes.get(child_id) else {
                return Err(SchedulerError::UnknownActor {
                    actor: child_id.clone(),
                });
            };
            (
                child_node.parent.clone(),
                child_node.kv_slot.clone(),
                child_node.fork_kind,
                child_node.fork_batch_id,
                child_node.lease.has_writable_paths(),
                child_node.episode.epistemic.posture,
            )
        };

        if fork_kind == ExoForkKind::Speculative
            && child_writable
            && child_posture != WorktreePosture::VerifiedDiff
        {
            return Err(SchedulerError::Harness(
                HarnessInternalError::InvalidStateTransition {
                    detail: format!(
                        "writable speculative child `{child_id}` attempted to integrate without VerifiedDiff posture ({child_posture:?})"
                    ),
                },
            ));
        }

        let child_commit = self
            .sandbox
            .actor_effective_commit(child_id.actor_id())
            .await?;

        if let Some(child_node) = self.nodes.get_mut(child_id) {
            child_node.status = ActorRunStatus::Completed {
                summary: response.summary.clone(),
                changed_paths: response.changed_paths.clone(),
                jj_commit_id: child_commit.clone(),
            };
        }

        let Some(parent_id) = parent_id_opt else {
            return Ok(());
        };

        self.drop_actor_kv_slot(worker, &child_slot)?;

        // Speculative forks (`B8`): first verified `Respond` wins and cancels ONLY sibling
        // speculative slots sharing the same `fork_batch_id`, preserving independent `Subtasks`
        // and any other speculative groups!
        if fork_kind == ExoForkKind::Speculative {
            let sibling_losers: Vec<(ActorNodeId, KvSlotId)> = {
                let Some(parent_node) = self.nodes.get(&parent_id) else {
                    return Err(SchedulerError::UnknownActor { actor: parent_id });
                };
                parent_node
                    .active_children
                    .iter()
                    .filter(|cid| *cid != child_id)
                    .filter_map(|cid| {
                        let n = self.nodes.get(cid)?;
                        let same_group = n.fork_kind == ExoForkKind::Speculative
                            && n.fork_batch_id == child_fork_batch_id;
                        same_group.then(|| (cid.clone(), n.kv_slot.clone()))
                    })
                    .collect()
            };
            let loser_ids: BTreeSet<ActorNodeId> =
                sibling_losers.iter().map(|(id, _)| id.clone()).collect();
            for (loser_id, loser_slot) in sibling_losers {
                self.cancel_descendant_subtree(worker, &loser_id).await?;
                self.drop_actor_kv_slot(worker, &loser_slot)?;
                if let Some(loser_node) = self.nodes.get_mut(&loser_id) {
                    loser_node.status = ActorRunStatus::Cancelled;
                }
                self.sandbox
                    .cleanup_child_workspace(loser_id.actor_id(), None)
                    .await?;
            }
            let same_group_completed: BTreeSet<ActorNodeId> = self
                .nodes
                .iter()
                .filter(|&(nid, n)| {
                    nid != child_id
                        && n.parent.as_ref() == Some(&parent_id)
                        && n.fork_kind == ExoForkKind::Speculative
                        && n.fork_batch_id == child_fork_batch_id
                })
                .map(|(nid, _)| nid.clone())
                .collect();
            for stale_id in &same_group_completed {
                self.sandbox
                    .cleanup_child_workspace(stale_id.actor_id(), None)
                    .await?;
            }
            if let Some(parent_node) = self.nodes.get_mut(&parent_id) {
                parent_node
                    .active_children
                    .retain(|cid| cid != child_id && !loser_ids.contains(cid));
                parent_node
                    .completed_unmerged_children
                    .retain(|(cid, _, _)| !same_group_completed.contains(cid));
                parent_node.completed_unmerged_children.push((
                    child_id.clone(),
                    response.clone(),
                    child_commit,
                ));
            }
        } else if let Some(parent_node) = self.nodes.get_mut(&parent_id) {
            parent_node.active_children.retain(|cid| cid != child_id);
            parent_node.completed_unmerged_children.push((
                child_id.clone(),
                response.clone(),
                child_commit,
            ));
        }

        let _ = self.finalize_ready_child_batch_for_parent(&parent_id).await?;
        self.refresh_actor_epistemic_pressure(&parent_id);
        Ok(())
    }

    async fn handle_child_escalation<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        child_id: &ActorNodeId,
        escalation: &EscalateRequest,
    ) -> Result<(), SchedulerError> {
        let (parent_id_opt, child_slot) = {
            let Some(child_node) = self.nodes.get_mut(child_id) else {
                return Err(SchedulerError::UnknownActor {
                    actor: child_id.clone(),
                });
            };
            child_node.status = ActorRunStatus::Escalated {
                escalation: escalation.clone(),
            };
            (child_node.parent.clone(), child_node.kv_slot.clone())
        };

        self.cancel_descendant_subtree(worker, child_id).await?;

        let Some(parent_id) = parent_id_opt else {
            return Ok(());
        };
        self.drop_actor_kv_slot(worker, &child_slot)?;
        self.sandbox
            .cleanup_child_workspace(child_id.actor_id(), None)
            .await?;

        let (remaining_active, has_ready_completed_siblings) = {
            let Some(parent_node) = self.nodes.get_mut(&parent_id) else {
                return Err(SchedulerError::UnknownActor { actor: parent_id });
            };
            parent_node.active_children.retain(|cid| cid != child_id);
            parent_node
                .inbound_mailbox
                .push(SupervisorMailboxMsg::ChildEscalated {
                    child: child_id.clone(),
                    escalation: escalation.clone(),
                });
            let rem = u32::try_from(parent_node.active_children.len()).unwrap_or(0);
            (rem, !parent_node.completed_unmerged_children.is_empty())
        };

        // Never strand `completed_unmerged_children` when the last remaining active sibling escalates!
        if remaining_active == 0 && has_ready_completed_siblings {
            let _ = self.finalize_ready_child_batch_for_parent(&parent_id).await?;
        } else {
            let awake_budget = self.supervisor_awake_budget();
            if let Some(parent_node) = self.nodes.get_mut(&parent_id) {
                parent_node.episode.epistemic = advance(
                    parent_node.episode.epistemic.clone(),
                    &ExoTransitionEvent::SubagentIntegrated {
                        remaining_active_children: remaining_active,
                        tracked_diff_nonempty_vs_base: false,
                    },
                )?;
                parent_node.supervisor_awake_turn_budget = if remaining_active > 0 {
                    awake_budget
                } else {
                    0
                };
                parent_node.status = ActorRunStatus::Runnable;
            }
        }
        self.refresh_actor_epistemic_pressure(&parent_id);
        Ok(())
    }

    fn prefill_tool_observation_on_slot<W: WorkerTransport + ?Sized>(
        worker: &mut W,
        kv_slot: &KvSlotId,
        turn_id: TurnId,
        kv_seq_len: usize,
        obs_tokens: &FramedWireTokens,
        outcome: &ExoToolOutcome,
    ) -> Result<(), SchedulerError> {
        let fallback_wire = outcome.format_plate24b_wire_envelope(turn_id, kv_seq_len);
        worker.select_kv_slot(kv_slot.as_str());
        prefill_framed_tokens_or_fallback(
            worker,
            CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs),
            PenOwner::HarnessPen,
            obs_tokens,
            fallback_wire,
            KvPrefillDisposition::AppendIntraTurnKv,
        )?;
        Ok(())
    }

    fn select_runnable_sibling_leaf_batch(&mut self) -> Vec<ActorNodeId> {
        if self.is_root_terminal() {
            return Vec::new();
        }
        let remaining_budget =
            usize::try_from(self.config.max_total_turns.saturating_sub(self.total_turns_executed))
                .unwrap_or(usize::MAX);
        let batch_cap = self
            .config
            .max_sibling_batch_size
            .max(1)
            .min(self.config.max_concurrent_gpu_slots.max(1));
        let max_batch = batch_cap.min(remaining_budget);
        if max_batch < 2 {
            return Vec::new();
        }
        let awake_budget = self.supervisor_awake_budget();

        // Wake any `WaitingForChildren` supervisor that received an inbound mailbox message.
        for id in &self.spawn_order {
            if let Some(node) = self.nodes.get_mut(id) {
                if node.status == ActorRunStatus::WaitingForChildren
                    && !node.inbound_mailbox.is_empty()
                {
                    node.status = ActorRunStatus::Runnable;
                    if !node.active_children.is_empty() {
                        node.supervisor_awake_turn_budget =
                            node.supervisor_awake_turn_budget.max(awake_budget);
                    }
                }
            }
        }

        // Yield to sequential `step_next_turn` whenever a runnable supervisor has active children
        // (e.g. processing `msg_parent(blocking=false)` across `Read -> Edit -> Commit -> MsgSubagent`),
        // pending mail, or a child blocked on `SuspendedOnParent`.
        for id in &self.spawn_order {
            let Some(node) = self.nodes.get(id) else {
                continue;
            };
            if node.status != ActorRunStatus::Runnable {
                continue;
            }
            let has_suspended_child = node.active_children.iter().any(|cid| {
                self.nodes
                    .get(cid)
                    .is_some_and(|c| c.status == ActorRunStatus::SuspendedOnParent)
            });
            if !node.active_children.is_empty()
                || !node.inbound_mailbox.is_empty()
                || has_suspended_child
            {
                return Vec::new();
            }
        }

        // Group runnable leaf actors (`active_children.is_empty()`) by `(parent_id, group_key)`
        // where `Speculative` forks keep their distinct `fork_batch_id` (`B8`).
        let mut groups_by_parent: BTreeMap<(ActorNodeId, u64), (u32, usize, Vec<ActorNodeId>)> =
            BTreeMap::new();
        for (ord_idx, id) in self.spawn_order.iter().enumerate() {
            let Some(node) = self.nodes.get(id) else {
                continue;
            };
            if node.status != ActorRunStatus::Runnable || !node.active_children.is_empty() {
                continue;
            }
            let Some(ref parent_id) = node.parent else {
                continue;
            };
            let group_batch = if node.fork_kind == ExoForkKind::Speculative {
                node.fork_batch_id.max(1)
            } else {
                0
            };
            let entry = groups_by_parent
                .entry((parent_id.clone(), group_batch))
                .or_insert_with(|| (node.depth, ord_idx, Vec::new()));
            entry.2.push(id.clone());
        }

        let mut best_group: Option<(u32, usize, Vec<ActorNodeId>)> = None;
        for (_, (depth, first_ord, members)) in groups_by_parent {
            if members.len() < 2 {
                continue;
            }
            let replace = match &best_group {
                None => true,
                Some((best_depth, best_ord, _)) => {
                    depth > *best_depth || (depth == *best_depth && first_ord < *best_ord)
                }
            };
            if replace {
                best_group = Some((depth, first_ord, members));
            }
        }

        match best_group {
            Some((_, _, mut siblings)) => {
                siblings.truncate(max_batch);
                siblings
            }
            None => Vec::new(),
        }
    }

    async fn prepare_actor_turn_spec<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        actor_id: &ActorNodeId,
    ) -> Result<PreparedActorTurn, SchedulerError> {
        self.sandbox.select_actor(actor_id.actor_id())?;
        self.drain_actor_mailbox(worker, actor_id)?;
        self.refresh_actor_epistemic_pressure(actor_id);

        let pre_digest = self.sandbox.tracked_tree_digest().await?;
        let (
            parent_actor_id,
            kv_slot,
            turn_idx_u32,
            role_stance,
            pre_turn_episode_state,
            mut turn_spec,
        ) = {
            let Some(node) = self.nodes.get_mut(actor_id) else {
                return Err(SchedulerError::UnknownActor {
                    actor: actor_id.clone(),
                });
            };
            revalidate_posture(&self.sandbox, &pre_digest, &mut node.episode.epistemic.posture);
            let t_u32 = node.episode.epistemic.turns_elapsed;
            let t_usize = usize::try_from(t_u32).unwrap_or(usize::MAX);
            let mut spec = node
                .episode
                .open_turn_spec(t_usize)
                .map_err(|err| HarnessInternalError::SchemaLowering {
                    detail: err.to_string(),
                })?;
            let rng_seed = derive_turn_rng_seed(self.base_seed, actor_id.actor_id(), TurnId(t_u32));
            spec.kv_slot = Some(node.kv_slot.clone());
            spec.sampling.seed = Some(rng_seed);
            spec.save_pre_turn_snapshot =
                Some(SnapshotId::new(format!("{}_pre_t{t_u32}", node.kv_slot)));
            spec.save_post_turn_snapshot = None;
            (
                node.parent.as_ref().map(|p| p.actor_id().clone()),
                node.kv_slot.clone(),
                t_u32,
                node.episode.epistemic.role_stance,
                node.episode.clone(),
                spec,
            )
        };

        if let Some(ref vault_dir) = self.deflation_vault_dir {
            if let Some(ref mut def) = turn_spec.visit41_deflator {
                if !def.prior_whitened_vectors.is_empty() {
                    let (sha16, st_path) =
                        persist_deflation_basis_safetensors(vault_dir, &def.prior_whitened_vectors)?;
                    def.prior_whitened_vectors.clear();
                    def.spec_sha16 = Some(sha16);
                    def.safetensors_path = Some(st_path);
                }
            }
        }

        if let Some(ref bundle_dir) = self.config.capture_bundle_dir {
            let bundle_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(bundle_dir);
            if let Some(parent) = bundle_paths
                .states_safetensors
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
            {
                std::fs::create_dir_all(parent).map_err(HarnessInternalError::GuestIo)?;
            }
            if !self.config.capture_anchor_kinds.is_empty() {
                turn_spec.capture_anchor_kinds = self.config.capture_anchor_kinds.clone();
            } else if turn_spec.capture_anchor_kinds.is_empty() {
                turn_spec.capture_anchor_kinds = vec![ExoAnchorKind::CotEndHandoff];
            }
            turn_spec.states_safetensors_out = Some(bundle_paths.states_safetensors);
        }

        let pre_snap = turn_spec.save_pre_turn_snapshot.clone();
        let post_snap = turn_spec.save_post_turn_snapshot.clone();

        Ok(PreparedActorTurn {
            actor_id: actor_id.clone(),
            parent_actor_id,
            kv_slot,
            turn_idx_u32,
            role_stance,
            pre_turn_episode_state,
            pre_digest_op_id: pre_digest.jj_op_id,
            pre_digest_commit_id: pre_digest.jj_commit_id,
            pre_snap,
            post_snap,
            turn_spec,
        })
    }

    async fn finish_actor_turn_output<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        prepared: PreparedActorTurn,
        raw_span_out: ExoIsaTurnOutput,
    ) -> Result<ActorTurnOutcome, SchedulerError> {
        let PreparedActorTurn {
            actor_id,
            parent_actor_id,
            kv_slot,
            turn_idx_u32,
            role_stance,
            pre_turn_episode_state,
            pre_digest_op_id,
            pre_digest_commit_id,
            pre_snap,
            post_snap,
            turn_spec,
        } = prepared;

        let turn_id = TurnId(turn_idx_u32);
        let rng_seed = raw_span_out
            .effective_seed
            .or(turn_spec.sampling.seed)
            .unwrap_or(self.base_seed);
        let deflation_spec_sha16 = raw_span_out
            .deflated_intervention
            .as_ref()
            .and_then(|iv| {
                (!iv.lane_basis_vectors.is_empty())
                    .then(|| iv.lane_basis_sha256.chars().take(16).collect::<String>())
            })
            .or_else(|| {
                turn_spec
                    .visit41_deflator
                    .as_ref()
                    .and_then(|d| d.spec_sha16.clone())
            });
        let visit41_anchor_id = raw_span_out.visit41_anchor_id;
        let v41_whitened_max_lag4_cos = raw_span_out.v41_whitened_max_lag4_cos;
        let l23_clause_attn_mass = raw_span_out.l23_clause_attn_mass.clone();
        let opcode_logits_13 = raw_span_out.opcode_logits_13.clone();
        let anchor_telemetry = ExoTurnAnchorTelemetry::from_turn_output(&raw_span_out);
        let raw_deflated_intervention = raw_span_out.deflated_intervention.clone();
        let raw_thinking_truncated = raw_span_out.thinking_truncated;
        let raw_seq_len_after = raw_span_out.seq_len_after;
        let raw_span_out_for_tape = raw_span_out.clone();

        let completed = InklingExoIsaProtocol::finalize_span_output(
            &worker.bank_resolution_policy(),
            &turn_spec,
            raw_span_out,
        )
        .map_err(HarnessInternalError::CoreProtocol)?;

        let pre_posture = pre_turn_episode_state.epistemic.posture;
        self.last_turn_pre_state = Some(pre_turn_episode_state);
        self.last_turn_tokens = completed
            .spans
            .iter()
            .flat_map(|s| s.token_ids.iter().copied())
            .collect();

        let bank_spans = build_pen_span_windows(&completed.spans);
        let channel = completed.mode;
        let raw_payload = completed.action.raw_payload.clone();
        let payload_truncated = completed.action.payload_truncated;

        let legal_now = {
            let Some(node) = self.nodes.get(&actor_id) else {
                return Err(SchedulerError::UnknownActor { actor: actor_id });
            };
            legal_channels(&node.episode.epistemic)
        };
        let branch_max_payload = turn_spec
            .branches
            .iter()
            .find(|b| b.channel == channel)
            .map(|b| b.max_payload_tokens)
            .unwrap_or(DEFAULT_MAX_TOOL_PAYLOAD_TOKENS);

        let parsed_res = if !legal_now.contains(channel) {
            Err(ModelVisibleToolError::IllegalToolCall {
                tool: channel.as_str().to_string(),
                detail: "channel is epistemically sealed in current state".to_string(),
            })
        } else if payload_truncated {
            Err(ModelVisibleToolError::PayloadTruncated {
                channel: channel.as_str().to_string(),
                max_tokens: branch_max_payload,
            })
        } else {
            parse_channel_payload(channel, &raw_payload)
        };

        let mut scheduler_turn_outcome = ActorTurnOutcome::Continued {
            actor: actor_id.clone(),
        };
        let mut defer_parent_integration: Option<RespondRequest> = None;
        let mut defer_child_escalation: Option<EscalateRequest> = None;
        let mut should_prefill_obs = true;
        let mut append_turn_record = true;
        let mut splice_for_tape: Option<(SpliceKvSlotDemand, SpliceKvSlotReply)> = None;
        let mut replay_for_tape: Option<(ReplayFromSnapshotDemand, ReplayFromSnapshotReply)> = None;

        // ADR-02: snapshot primary `/app` digest before mutating child tool calls so we verify
        // out-of-tree sibling isolation at `H = 0`.
        let root_digest_before_child = if actor_id != self.root_id
            && matches!(
                channel,
                ExoChannel::Edit
                    | ExoChannel::Bash
                    | ExoChannel::Python
                    | ExoChannel::Commit
                    | ExoChannel::Rewind
            ) {
            Some(
                self.sandbox
                    .actor_tracked_tree_digest(self.root_id.actor_id())
                    .await?,
            )
        } else {
            None
        };

        let bpe_enc = Arc::clone(&self.bpe_encoder);
        let awake_budget = self.supervisor_awake_budget();
        let (parsed_call_opt, mut tool_outcome) = match parsed_res {
            Err(model_err) => (
                None,
                ExoToolOutcome::ModelError {
                    channel,
                    error: model_err,
                },
            ),
            Ok(ExoToolCall::Fold(fold_req)) => {
                let call_val = ExoToolCall::Fold(fold_req.clone());
                match parse_fold_program(&fold_req.script) {
                    Err(err) => (
                        Some(call_val),
                        ExoToolOutcome::ModelError {
                            channel: ExoChannel::Fold,
                            error: err,
                        },
                    ),
                    Ok(prog) => {
                        self.sandbox.select_actor(actor_id.actor_id())?;
                        let pin_cache =
                            resolve_fold_pin_cache(&self.sandbox, &prog.statements).await?;
                        let before_tree = self
                            .nodes
                            .get(&actor_id)
                            .map(|n| n.episode.context_tree.clone())
                            .ok_or_else(|| SchedulerError::UnknownActor {
                                actor: actor_id.clone(),
                            })?;
                        let eval_res = evaluate_fold_program(
                            &before_tree,
                            &prog,
                            |spec| {
                                pin_cache
                                    .iter()
                                    .find(|(s, _)| s == spec)
                                    .map(|(_, r)| r.clone())
                                    .unwrap_or_else(|| {
                                        Err(ModelVisibleToolError::PathNotFound {
                                            path: spec.path.to_string(),
                                        })
                                    })
                            },
                            |txt| bpe_enc.encode_plain(txt),
                        );
                        match eval_res {
                            Err(err) => (
                                Some(call_val),
                                ExoToolOutcome::ModelError {
                                    channel: ExoChannel::Fold,
                                    error: err,
                                },
                            ),
                            Ok(mut after_tree) => {
                                let splice_plan =
                                    compute_collar4_splice_plan(&before_tree, &after_tree);
                                let fold_snap =
                                    SnapshotId::new(format!("{kv_slot}_fold_t{turn_idx_u32}"));
                                worker.select_kv_slot(kv_slot.as_str());
                                if let Some(ref ps) = pre_snap {
                                    let pre_sha = compute_token_tape_prefix_sha256(
                                        &before_tree,
                                        splice_plan.old_total_tokens,
                                    );
                                    worker.replay_from_snapshot_with_sha(
                                        ps.clone(),
                                        splice_plan.old_total_tokens,
                                        Some(pre_sha),
                                        Vec::new(),
                                        None,
                                    )?;
                                }
                                let splice_out = worker.splice_kv_slot(
                                    splice_plan.wire_spec,
                                    splice_plan.replacement_spans.clone(),
                                    Some(fold_snap.clone()),
                                )?;
                                splice_for_tape = Some((
                                    SpliceKvSlotDemand {
                                        splice: splice_plan.wire_spec,
                                        replacement_spans: splice_plan.replacement_spans,
                                        save_post_splice_snapshot: Some(fold_snap.clone()),
                                    },
                                    SpliceKvSlotReply {
                                        receipt: splice_out.receipt,
                                        seq_len_after: splice_out.seq_len_after,
                                    },
                                ));
                                stamp_tail_post_replay_snapshot(&mut after_tree, fold_snap);
                                should_prefill_obs = false;
                                append_turn_record = false;
                                if let Some(node) = self.nodes.get_mut(&actor_id) {
                                    node.episode.context_tree = after_tree;
                                }
                                let digest = self.sandbox.tracked_tree_digest().await?;
                                (
                                    Some(call_val),
                                    ExoToolOutcome::Ok {
                                        channel: ExoChannel::Fold,
                                        rendered_wire_body: "context folded".to_string(),
                                        exit_code: None,
                                        tracked_tree_mutated: false,
                                        tracked_diff_nonempty_vs_base: digest.non_empty_vs_base,
                                        verification_passed: false,
                                        touched_paths: Vec::new(),
                                    },
                                )
                            }
                        }
                    }
                }
            }
            Ok(ExoToolCall::Rewind(rewind_req)) => {
                let call_val = ExoToolCall::Rewind(rewind_req.clone());
                self.sandbox.select_actor(actor_id.actor_id())?;
                match execute_exo_tool_call(&mut self.sandbox, turn_id, &call_val).await? {
                    Err(err) => (
                        Some(call_val),
                        ExoToolOutcome::ModelError {
                            channel: ExoChannel::Rewind,
                            error: err,
                        },
                    ),
                    Ok(ok_out) => {
                        let mut before_tree = self
                            .nodes
                            .get(&actor_id)
                            .map(|n| n.episode.context_tree.clone())
                            .ok_or_else(|| SchedulerError::UnknownActor {
                                actor: actor_id.clone(),
                            })?;
                        if let Some(ref ps) = pre_snap {
                            stamp_tail_post_replay_snapshot(&mut before_tree, ps.clone());
                        }
                        let mut rewound_tree = rewind_tree_to_turn_in_sandbox(
                            &self.sandbox,
                            &before_tree,
                            rewind_req.to_turn,
                            bpe_enc.as_ref(),
                        )
                        .await?;
                        let rewind_snap =
                            SnapshotId::new(format!("{kv_slot}_rewind_t{turn_idx_u32}"));
                        let rewind_kv_seq_len = flatten_token_tape(&rewound_tree).total_tokens
                            + self.last_turn_tokens.len();
                        let rec = build_turn_record_for_completed(
                            turn_id,
                            rewind_kv_seq_len,
                            None,
                            Some(rewind_snap.clone()),
                            &completed,
                            raw_deflated_intervention.clone(),
                            Some(call_val.clone()),
                            ok_out.clone(),
                            bpe_enc.as_ref(),
                        )?;
                        rewound_tree.children.push(RoseTree {
                            label: ContextNode::TurnRecord(Box::new(rec)),
                            children: Vec::new(),
                        });
                        worker.select_kv_slot(kv_slot.as_str());
                        if let Ok(replay_plan) =
                            compute_snapshot_replay_plan(&before_tree, &rewound_tree)
                        {
                            let rep_out = worker.replay_from_snapshot_with_sha(
                                replay_plan.snapshot_id.clone(),
                                replay_plan.prefix_unchanged_tokens,
                                Some(replay_plan.expected_prefix_sha256.clone()),
                                replay_plan.suffix_spans.clone(),
                                Some(rewind_snap.clone()),
                            )?;
                            replay_for_tape = Some((
                                ReplayFromSnapshotDemand {
                                    snapshot_id: replay_plan.snapshot_id,
                                    prefix_unchanged_tokens: replay_plan.prefix_unchanged_tokens,
                                    expected_prefix_sha256: Some(
                                        replay_plan.expected_prefix_sha256,
                                    ),
                                    suffix_spans: replay_plan.suffix_spans,
                                    save_post_replay_snapshot: Some(rewind_snap),
                                },
                                ReplayFromSnapshotReply {
                                    snapshot_id: rep_out.snapshot_id,
                                    prefix_unchanged_tokens: rep_out.prefix_unchanged_tokens,
                                    replayed_suffix_tokens: rep_out.replayed_suffix_tokens,
                                    seq_len_after: rep_out.seq_len_after,
                                },
                            ));
                        } else {
                            let splice_plan =
                                compute_collar4_splice_plan(&before_tree, &rewound_tree);
                            if let Some(ref ps) = pre_snap {
                                let pre_sha = compute_token_tape_prefix_sha256(
                                    &before_tree,
                                    splice_plan.old_total_tokens,
                                );
                                worker.replay_from_snapshot_with_sha(
                                    ps.clone(),
                                    splice_plan.old_total_tokens,
                                    Some(pre_sha),
                                    Vec::new(),
                                    None,
                                )?;
                            }
                            let sp_out = worker.splice_kv_slot(
                                splice_plan.wire_spec,
                                splice_plan.replacement_spans.clone(),
                                Some(rewind_snap.clone()),
                            )?;
                            let fallback_snap = pre_snap
                                .clone()
                                .unwrap_or_else(|| SnapshotId::new("rewind_base"));
                            let replayed_toks: usize = splice_plan
                                .replacement_spans
                                .iter()
                                .map(|s| s.token_ids.len())
                                .sum();
                            let expected_sha = compute_token_tape_prefix_sha256(
                                &rewound_tree,
                                splice_plan.wire_spec.prefix_unchanged_tokens,
                            );
                            replay_for_tape = Some((
                                ReplayFromSnapshotDemand {
                                    snapshot_id: fallback_snap.clone(),
                                    prefix_unchanged_tokens: splice_plan
                                        .wire_spec
                                        .prefix_unchanged_tokens,
                                    expected_prefix_sha256: Some(expected_sha),
                                    suffix_spans: splice_plan.replacement_spans,
                                    save_post_replay_snapshot: Some(rewind_snap),
                                },
                                ReplayFromSnapshotReply {
                                    snapshot_id: fallback_snap,
                                    prefix_unchanged_tokens: splice_plan
                                        .wire_spec
                                        .prefix_unchanged_tokens,
                                    replayed_suffix_tokens: replayed_toks,
                                    seq_len_after: sp_out.seq_len_after,
                                },
                            ));
                        }
                        should_prefill_obs = false;
                        append_turn_record = false;
                        if let Some(node) = self.nodes.get_mut(&actor_id) {
                            node.episode.context_tree = rewound_tree;
                        }
                        (Some(call_val), ok_out)
                    }
                }
            }
            Ok(ExoToolCall::Fork(fork_req)) => {
                let call_val = ExoToolCall::Fork(fork_req.clone());
                match self
                    .handle_fork_request(worker, &actor_id, &fork_req, pre_snap.as_ref())
                    .await
                {
                    Ok(summary_body) => {
                        self.sandbox.select_actor(actor_id.actor_id())?;
                        let digest = self.sandbox.tracked_tree_digest().await?;
                        let out = ExoToolOutcome::Ok {
                            channel: ExoChannel::Fork,
                            rendered_wire_body: summary_body,
                            exit_code: None,
                            tracked_tree_mutated: false,
                            tracked_diff_nonempty_vs_base: digest.non_empty_vs_base,
                            verification_passed: false,
                            touched_paths: Vec::new(),
                        };
                        if let Some(node) = self.nodes.get_mut(&actor_id) {
                            node.supervisor_awake_turn_budget = 0;
                            node.status = ActorRunStatus::WaitingForChildren;
                        }
                        scheduler_turn_outcome = ActorTurnOutcome::RequestedFork {
                            parent: actor_id.clone(),
                            request: fork_req,
                        };
                        (Some(call_val), out)
                    }
                    Err(
                        recoverable_err @ (SchedulerError::OverlappingOwnedPaths { .. }
                        | SchedulerError::DuplicateActor { .. }
                        | SchedulerError::MaxForkFanoutExceeded { .. }
                        | SchedulerError::MaxTreeDepthExceeded { .. }
                        | SchedulerError::DirtyParentWritableFork { .. }
                        | SchedulerError::LeaseAttenuationViolation { .. }),
                    ) => (
                        Some(call_val),
                        ExoToolOutcome::ModelError {
                            channel: ExoChannel::Fork,
                            error: ModelVisibleToolError::SupervisionRejected {
                                tool: ExoChannel::Fork.as_str().to_string(),
                                detail: format_recoverable_fork_error(&recoverable_err),
                            },
                        },
                    ),
                    Err(fatal_err) => return Err(fatal_err),
                }
            }
            Ok(ExoToolCall::MsgSubagent(msg_req)) => {
                // First rebase active children if parent sealed an updated `@scaffold` commit!
                self.rebase_children_if_parent_advanced(&actor_id).await?;

                let active_children = self
                    .nodes
                    .get(&actor_id)
                    .map(|n| n.active_children.clone())
                    .ok_or_else(|| SchedulerError::UnknownActor {
                        actor: actor_id.clone(),
                    })?;

                let call_val = ExoToolCall::MsgSubagent(msg_req.clone());
                let mut resolved_targets: Vec<ActorNodeId> =
                    Vec::with_capacity(msg_req.to.as_slice().len());
                let mut target_err: Option<ModelVisibleToolError> = None;

                for target_raw in msg_req.to.as_slice() {
                    let exact = ActorNodeId(target_raw.clone());
                    if active_children.contains(&exact) {
                        resolved_targets.push(exact);
                        continue;
                    }
                    if let Ok(rel_child) =
                        Self::resolve_child_actor_id(&actor_id, target_raw.as_str())
                    {
                        if active_children.contains(&rel_child) {
                            resolved_targets.push(rel_child);
                            continue;
                        }
                    }
                    let active_list = active_children
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", ");
                    target_err = Some(ModelVisibleToolError::SupervisionRejected {
                        tool: ExoChannel::MsgSubagent.as_str().to_string(),
                        detail: format!(
                            "unknown or inactive child subagent `{target_raw}`; active_children=[{active_list}]"
                        ),
                    });
                    break;
                }

                // Validate monotonic `grant_paths` attenuation (`child ⊆ parent.lease`,
                // `!parent_posture.is_dirty()`, non-`Reviewer`) and sibling disjointness before
                // mutating any leases or mailboxes!
                if target_err.is_none() && !msg_req.grant_paths.is_empty() {
                    let (parent_lease, parent_posture) = {
                        let Some(pnode) = self.nodes.get(&actor_id) else {
                            return Err(SchedulerError::UnknownActor { actor: actor_id });
                        };
                        (pnode.lease.clone(), pnode.episode.epistemic.posture)
                    };
                    let mut updated_leases: Vec<(
                        ActorNodeId,
                        ExoForkKind,
                        u64,
                        WorkspaceLease,
                    )> = Vec::new();
                    for sib_id in &active_children {
                        let Some(sib_node) = self.nodes.get(sib_id) else {
                            continue;
                        };
                        let next_lease = if resolved_targets.contains(sib_id) {
                            match AttenuatedChildLease::for_subagent_grant(
                                &actor_id,
                                &parent_lease,
                                parent_posture,
                                sib_id,
                                sib_node.episode.epistemic.role_stance,
                                &sib_node.lease,
                                &msg_req.grant_paths,
                            ) {
                                Ok(att) => att.into_lease(),
                                Err(
                                    att_err @ (SchedulerError::LeaseAttenuationViolation { .. }
                                    | SchedulerError::DirtyParentWritableFork { .. }),
                                ) => {
                                    target_err =
                                        Some(ModelVisibleToolError::SupervisionRejected {
                                            tool: ExoChannel::MsgSubagent.as_str().to_string(),
                                            detail: att_err.to_string(),
                                        });
                                    break;
                                }
                                Err(other) => return Err(other),
                            }
                        } else {
                            sib_node.lease.clone()
                        };
                        updated_leases.push((
                            sib_id.clone(),
                            sib_node.fork_kind,
                            sib_node.fork_batch_id,
                            next_lease,
                        ));
                    }
                    if target_err.is_none() {
                        match validate_disjoint_grouped_sibling_leases(&updated_leases) {
                            Ok(()) => {
                                for (sib_id, _, _, next_lease) in updated_leases {
                                    self.sandbox
                                        .set_actor_lease(sib_id.actor_id(), next_lease.clone())?;
                                    if let Some(sib_node) = self.nodes.get_mut(&sib_id) {
                                        sib_node.episode.epistemic.has_writable_paths =
                                            next_lease.has_writable_paths();
                                        sib_node.lease = next_lease;
                                    }
                                }
                            }
                            Err(SchedulerError::OverlappingOwnedPaths { left, right, path }) => {
                                target_err = Some(ModelVisibleToolError::SupervisionRejected {
                                    tool: ExoChannel::MsgSubagent.as_str().to_string(),
                                    detail: format!(
                                        "`grant_paths` creates overlapping `owned_paths` between `{left}` and `{right}` on `{path}`"
                                    ),
                                });
                            }
                            Err(other) => return Err(other),
                        }
                    }
                }

                if let Some(rej_err) = target_err {
                    (
                        Some(call_val),
                        ExoToolOutcome::ModelError {
                            channel: ExoChannel::MsgSubagent,
                            error: rej_err,
                        },
                    )
                } else {
                    for target_id in &resolved_targets {
                        if let Some(child_node) = self.nodes.get_mut(target_id) {
                            let child_turns = child_node.episode.epistemic.turns_elapsed;
                            child_node
                                .inbound_mailbox
                                .push(SupervisorMailboxMsg::FromParent {
                                    from: actor_id.clone(),
                                    directive: msg_req.directive.clone(),
                                    granted_paths: msg_req.grant_paths.clone(),
                                });
                            if child_node.status == ActorRunStatus::SuspendedOnParent {
                                child_node.status = ActorRunStatus::Runnable;
                            }
                            self.sandbox
                                .advance_actor_rewind_floor(target_id.actor_id(), TurnId(child_turns));
                        }
                    }

                    let still_has_suspended = active_children.iter().any(|cid| {
                        self.nodes
                            .get(cid)
                            .is_some_and(|c| c.status == ActorRunStatus::SuspendedOnParent)
                    });
                    self.sandbox.select_actor(actor_id.actor_id())?;
                    let digest = self.sandbox.tracked_tree_digest().await?;
                    let out = ExoToolOutcome::Ok {
                        channel: ExoChannel::MsgSubagent,
                        rendered_wire_body: format!(
                            "dispatched directive to {} subagent(s)",
                            resolved_targets.len()
                        ),
                        exit_code: None,
                        tracked_tree_mutated: false,
                        tracked_diff_nonempty_vs_base: digest.non_empty_vs_base,
                        verification_passed: false,
                        touched_paths: Vec::new(),
                    };
                    if let Some(parent_node) = self.nodes.get_mut(&actor_id) {
                        parent_node.supervisor_awake_turn_budget = 0;
                        if !parent_node.active_children.is_empty()
                            && !still_has_suspended
                            && parent_node.inbound_mailbox.is_empty()
                        {
                            parent_node.status = ActorRunStatus::WaitingForChildren;
                        }
                    }
                    scheduler_turn_outcome = ActorTurnOutcome::SentSubagentMessages {
                        parent: actor_id.clone(),
                        request: msg_req,
                    };
                    (Some(call_val), out)
                }
            }
            Ok(ExoToolCall::MsgParent(msg_req)) => {
                let parent_id = self
                    .nodes
                    .get(&actor_id)
                    .and_then(|n| n.parent.clone())
                    .ok_or_else(|| {
                        SchedulerError::Harness(HarnessInternalError::InvalidStateTransition {
                            detail: format!("actor `{actor_id}` has no supervisor for MsgParent"),
                        })
                    })?;

                if let Some(parent_node) = self.nodes.get_mut(&parent_id) {
                    parent_node
                        .inbound_mailbox
                        .push(SupervisorMailboxMsg::FromChild {
                            child: actor_id.clone(),
                            request: msg_req.clone(),
                        });
                    parent_node.supervisor_awake_turn_budget = awake_budget;
                    if parent_node.status == ActorRunStatus::WaitingForChildren {
                        parent_node.status = ActorRunStatus::Runnable;
                    }
                }

                self.sandbox.select_actor(actor_id.actor_id())?;
                let digest = self.sandbox.tracked_tree_digest().await?;
                let call_val = ExoToolCall::MsgParent(msg_req.clone());
                let out = ExoToolOutcome::Ok {
                    channel: ExoChannel::MsgParent,
                    rendered_wire_body: format!(
                        "delivered message to supervisor `{parent_id}` (blocking={})",
                        msg_req.blocking
                    ),
                    exit_code: None,
                    tracked_tree_mutated: false,
                    tracked_diff_nonempty_vs_base: digest.non_empty_vs_base,
                    verification_passed: false,
                    touched_paths: Vec::new(),
                };
                if let Some(child_node) = self.nodes.get_mut(&actor_id) {
                    if msg_req.blocking {
                        child_node.status = ActorRunStatus::SuspendedOnParent;
                    }
                }
                self.refresh_actor_epistemic_pressure(&parent_id);
                scheduler_turn_outcome = ActorTurnOutcome::SentParentMessage {
                    child: actor_id.clone(),
                    request: msg_req,
                };
                (Some(call_val), out)
            }
            Ok(ExoToolCall::Escalate(esc_req)) => {
                self.sandbox.select_actor(actor_id.actor_id())?;
                let digest = self.sandbox.tracked_tree_digest().await?;
                let call_val = ExoToolCall::Escalate(esc_req.clone());
                let out = ExoToolOutcome::Ok {
                    channel: ExoChannel::Escalate,
                    rendered_wire_body: esc_req.blocker.clone(),
                    exit_code: None,
                    tracked_tree_mutated: false,
                    tracked_diff_nonempty_vs_base: digest.non_empty_vs_base,
                    verification_passed: false,
                    touched_paths: Vec::new(),
                };
                should_prefill_obs = false;
                defer_child_escalation = Some(esc_req.clone());
                scheduler_turn_outcome = ActorTurnOutcome::Escalated {
                    actor: actor_id.clone(),
                    escalation: esc_req,
                };
                (Some(call_val), out)
            }
            Ok(ExoToolCall::Respond(resp_req)) => {
                self.sandbox.select_actor(actor_id.actor_id())?;
                let exec_res = execute_exo_tool_call(
                    &mut self.sandbox,
                    turn_id,
                    &ExoToolCall::Respond(resp_req.clone()),
                )
                .await?;
                let call_val = ExoToolCall::Respond(resp_req.clone());
                let out = match exec_res {
                    Ok(ExoToolOutcome::Ok { verification_passed: false, .. })
                        if pre_posture == WorktreePosture::VerifiedDiff =>
                    {
                        return Err(HarnessInternalError::InvalidStateTransition {
                            detail: "respond verification receipt no longer matches the workspace tree".to_string(),
                        }.into());
                    }
                    Ok(ok_out) => ok_out,
                    Err(err) => ExoToolOutcome::ModelError {
                        channel: ExoChannel::Respond,
                        error: err,
                    },
                };
                if matches!(out, ExoToolOutcome::Ok { .. }) {
                    should_prefill_obs = false;
                    defer_parent_integration = Some(resp_req.clone());
                    scheduler_turn_outcome = ActorTurnOutcome::Responded {
                        actor: actor_id.clone(),
                        response: resp_req,
                    };
                }
                (Some(call_val), out)
            }
            Ok(
                local_call @ (ExoToolCall::Read(_)
                | ExoToolCall::Rg(_)
                | ExoToolCall::Edit(_)
                | ExoToolCall::Bash(_)
                | ExoToolCall::Python(_)
                | ExoToolCall::Commit(_)),
            ) => {
                self.sandbox.select_actor(actor_id.actor_id())?;
                let exec_res =
                    execute_exo_tool_call(&mut self.sandbox, turn_id, &local_call).await?;
                let ch = local_call.channel();
                let out = match exec_res {
                    Ok(ok_out) => ok_out,
                    Err(err) => ExoToolOutcome::ModelError {
                        channel: ch,
                        error: err,
                    },
                };
                // Auto-rebase active children whenever supervisor seals a `Commit`!
                if matches!(local_call, ExoToolCall::Commit(_))
                    && matches!(out, ExoToolOutcome::Ok { .. })
                {
                    self.rebase_children_if_parent_advanced(&actor_id).await?;
                }
                (Some(local_call), out)
            }
        };

        if let Some(root_before) = root_digest_before_child {
            let root_after = self
                .sandbox
                .actor_tracked_tree_digest(self.root_id.actor_id())
                .await?;
            if root_after.diff_sha256 != root_before.diff_sha256
                || root_after.jj_commit_id != root_before.jj_commit_id
            {
                return Err(SchedulerError::Harness(HarnessInternalError::JjFailure {
                    op: Cow::Borrowed("adr02_root_isolation_invariant"),
                    detail: format!(
                        "child `{actor_id}` turn `{turn_id}` (`{channel}`) mutated primary root workspace ({} -> {})",
                        root_before.jj_commit_id, root_after.jj_commit_id
                    ),
                }));
            }
        }

        let existing_tokens_before_append = self
            .nodes
            .get(&actor_id)
            .map_or(0, |n| flatten_token_tape(&n.episode.context_tree).total_tokens);
        let kv_seq_len = if raw_seq_len_after > 0 {
            raw_seq_len_after
        } else {
            existing_tokens_before_append + self.last_turn_tokens.len()
        };

        let mut built_obs_tokens: Option<FramedWireTokens> = None;
        if append_turn_record {
            if should_prefill_obs {
                self.maybe_inject_soft_high_water_warning(&actor_id, &completed, &mut tool_outcome);
            }
            if let Some(node) = self.nodes.get_mut(&actor_id) {
                let rec = build_turn_record_for_completed(
                    turn_id,
                    kv_seq_len,
                    pre_snap,
                    post_snap,
                    &completed,
                    raw_deflated_intervention,
                    parsed_call_opt.clone(),
                    tool_outcome.clone(),
                    bpe_enc.as_ref(),
                )?;
                built_obs_tokens = Some(rec.obs_tokens.clone());
                node.episode.context_tree.children.push(RoseTree {
                    label: ContextNode::TurnRecord(Box::new(rec)),
                    children: Vec::new(),
                });
            }
        }

        let mut obs_tokens_for_tape: Option<Vec<u32>> = None;
        if should_prefill_obs {
            let obs_tokens = match built_obs_tokens {
                Some(toks) => toks,
                None => {
                    let body = tool_outcome.format_plate24b_payload(turn_id, kv_seq_len);
                    let bpe = encode_plain_internal(bpe_enc.as_ref(), &body)?;
                    match &tool_outcome {
                        ExoToolOutcome::Ok { .. } => {
                            FramedWireTokens::frame_role_text(ExoRoleEnvelope::Tool, &bpe)
                        }
                        ExoToolOutcome::ModelError { .. } => {
                            FramedWireTokens::frame_tool_error(&bpe)
                        }
                    }
                }
            };
            obs_tokens_for_tape = Some(obs_tokens.as_slice().to_vec());
            Self::prefill_tool_observation_on_slot(
                worker,
                &kv_slot,
                turn_id,
                kv_seq_len,
                &obs_tokens,
                &tool_outcome,
            )?;
        }

        // Advance actor's pure coalgebra state + closed-loop L23 / Visit-41 telemetry + ReplayTape!
        self.sandbox.select_actor(actor_id.actor_id())?;
        let sealed_checkpoints = self.sandbox.rewindable_checkpoints_count();
        let rut_cos_threshold = self
            .config
            .resource_profile
            .breakpoints
            .rut_v41_cos_threshold;

        let (posture_after, consecutive_failures_after, detected_clause_drop) = {
            let Some(node) = self.nodes.get_mut(&actor_id) else {
                return Err(SchedulerError::UnknownActor { actor: actor_id });
            };
            let collapsible = count_turn_records_in_tree(&node.episode.context_tree);
            let event = crate::automaton::outcome_to_transition_event(
                parsed_call_opt.as_ref(),
                &tool_outcome,
                sealed_checkpoints,
                collapsible,
            );
            node.episode.epistemic = advance(node.episode.epistemic.clone(), &event)?;
            let next_posture = node.episode.epistemic.posture;
            node.episode.update_uncommitted_dirty_state(
                parsed_call_opt.as_ref(),
                &tool_outcome,
                next_posture,
                Some(&pre_digest_commit_id),
            );

            let newly_neglected = if !l23_clause_attn_mass.is_empty() {
                let neg = detect_neglected_clause_indices(
                    &node.last_l23_clause_attn_mass,
                    &l23_clause_attn_mass,
                );
                node.episode.neglected_clause_indices = neg.clone();
                node.last_l23_clause_attn_mass = l23_clause_attn_mass.clone();
                neg
            } else {
                Vec::new()
            };
            node.episode.last_v41_whitened_max_lag4_cos = v41_whitened_max_lag4_cos;
            node.episode.rut_v41_cos_threshold = rut_cos_threshold;
            let failures = node.episode.epistemic.consecutive_check_failures;
            (next_posture, failures, newly_neglected)
        };
        self.refresh_actor_epistemic_pressure(&actor_id);

        // Append turn effects to `node.replay_tape` AFTER `refresh_actor_epistemic_pressure` so
        // `ExecActionReply.env_state` carries the exact post-turn epistemic pressure & context tree.
        if let Some(node) = self.nodes.get_mut(&actor_id) {
            node.replay_tape
                .0
                .push(RecordedEffectReply::GenerateSpan(raw_span_out_for_tape));
            let mut env_for_tape = node.episode.clone();
            if let Some((ref sp_req, _)) = splice_for_tape {
                env_for_tape.epistemic.pending_kv_splice = Some(sp_req.clone());
            }
            if let Some((ref rp_req, _)) = replay_for_tape {
                env_for_tape.epistemic.pending_snapshot_replay = Some(rp_req.clone());
            }
            node.replay_tape
                .0
                .push(RecordedEffectReply::ExecAction(ExecActionReply {
                    env_state: env_for_tape,
                    observation: tool_outcome.clone(),
                }));
            let coalgebra_terminal = matches!(channel, ExoChannel::Respond | ExoChannel::Escalate)
                && legal_now.contains(channel);
            if !coalgebra_terminal {
                if let Some((_, sp_rep)) = splice_for_tape {
                    node.replay_tape
                        .0
                        .push(RecordedEffectReply::SpliceKvSlot(sp_rep));
                } else if let Some((_, rp_rep)) = replay_for_tape {
                    node.replay_tape
                        .0
                        .push(RecordedEffectReply::ReplayFromSnapshot(rp_rep));
                } else if let Some(obs_toks) = obs_tokens_for_tape {
                    node.replay_tape
                        .0
                        .push(RecordedEffectReply::Prefill(PrefillReply {
                            token_ids: obs_toks,
                            captured_layers: BTreeMap::new(),
                            captured_sites: BTreeMap::new(),
                        }));
                }
            }
        }

        // Record `FlightBreakpointPolicy` triggers observed during this turn!
        let bp = &self.config.resource_profile.breakpoints;
        if bp.break_on_truncated && (raw_thinking_truncated || payload_truncated) {
            self.step_pause_events.push(CheckpointPauseReason::Truncated {
                actor: actor_id.clone(),
                channel,
            });
        }
        if bp.break_on_clause_drop && !detected_clause_drop.is_empty() {
            self.step_pause_events.push(CheckpointPauseReason::ClauseDrop {
                actor: actor_id.clone(),
                neglected_clause_indices: detected_clause_drop,
            });
        }
        let v41_crossed = v41_whitened_max_lag4_cos
            .is_some_and(|cos| cos.is_finite() && cos >= bp.rut_v41_cos_threshold);
        if bp.break_on_rut && (consecutive_failures_after >= 2 || v41_crossed) {
            self.step_pause_events.push(CheckpointPauseReason::Rut {
                actor: actor_id.clone(),
                consecutive_check_failures: consecutive_failures_after,
                v41_whitened_max_lag4_cos,
            });
        }
        if bp.break_before_respond
            && pre_posture != WorktreePosture::VerifiedDiff
            && posture_after == WorktreePosture::VerifiedDiff
        {
            self.step_pause_events
                .push(CheckpointPauseReason::BeforeRespond {
                    actor: actor_id.clone(),
                });
        }

        // Bound woken supervisor local turns (`supervisor_awake_budget`) so a supervisor that
        // forgets `msg_subagent` yields back to its active children (auto-resuming any
        // `SuspendedOnParent` children on budget exhaustion so neither side can deadlock).
        if !matches!(
            scheduler_turn_outcome,
            ActorTurnOutcome::RequestedFork { .. } | ActorTurnOutcome::SentSubagentMessages { .. }
        ) {
            let suspended_children: Vec<ActorNodeId> = self
                .nodes
                .get(&actor_id)
                .map(|n| n.active_children.clone())
                .unwrap_or_default()
                .into_iter()
                .filter(|cid| {
                    self.nodes
                        .get(cid)
                        .is_some_and(|c| c.status == ActorRunStatus::SuspendedOnParent)
                })
                .collect();
            let exhausted_awake_budget = if let Some(node) = self.nodes.get_mut(&actor_id) {
                if node.status == ActorRunStatus::Runnable
                    && !node.active_children.is_empty()
                    && node.inbound_mailbox.is_empty()
                {
                    node.supervisor_awake_turn_budget =
                        node.supervisor_awake_turn_budget.saturating_sub(1);
                    node.supervisor_awake_turn_budget == 0
                } else {
                    false
                }
            } else {
                false
            };
            if exhausted_awake_budget {
                if !suspended_children.is_empty() {
                    self.rebase_children_if_parent_advanced(&actor_id).await?;
                    for cid in &suspended_children {
                        if let Some(child_node) = self.nodes.get_mut(cid) {
                            let child_turns = child_node.episode.epistemic.turns_elapsed;
                            child_node
                                .inbound_mailbox
                                .push(SupervisorMailboxMsg::FromParent {
                                    from: actor_id.clone(),
                                    directive: "[supervisor awake turn budget elapsed without msg_subagent; workspace rebased onto latest supervisor state -- continue]".to_string(),
                                    granted_paths: Vec::new(),
                                });
                            child_node.status = ActorRunStatus::Runnable;
                            self.sandbox
                                .advance_actor_rewind_floor(cid.actor_id(), TurnId(child_turns));
                        }
                    }
                }
                if let Some(node) = self.nodes.get_mut(&actor_id) {
                    node.status = ActorRunStatus::WaitingForChildren;
                }
                self.refresh_actor_epistemic_pressure(&actor_id);
            }
        }

        let post_digest = self.sandbox.tracked_tree_digest().await?;
        let global_step = self.total_turns_executed;
        self.total_turns_executed = self.total_turns_executed.saturating_add(1);

        self.turn_records.push(ActorTurnStreamRecord {
            global_step,
            actor_id: actor_id.actor_id().clone(),
            parent_actor_id,
            turn_id,
            role_stance,
            channel,
            bank_spans,
            pre_turn_jj_op_id: pre_digest_op_id,
            jj_op_id: post_digest.jj_op_id,
            jj_commit_id: post_digest.jj_commit_id,
            rng_seed,
            posture_after,
            outcome_ok: tool_outcome.is_ok(),
            deflation_spec_sha16,
            visit41_anchor_id,
            v41_whitened_max_lag4_cos,
            l23_clause_attn_mass,
            opcode_logits_13,
            anchor_telemetry,
        });

        if let Some(resp_req) = defer_parent_integration {
            self.integrate_completed_child(worker, &actor_id, &resp_req)
                .await?;
        }
        if let Some(esc_req) = defer_child_escalation {
            self.handle_child_escalation(worker, &actor_id, &esc_req)
                .await?;
        }

        // Ensure `sandbox` active actor ends on `root` whenever root is runnable or terminal so
        // callers extracting patches from `sandbox` observe root's integrated workspace directly.
        let _ = self.sandbox.select_actor(self.root_id.actor_id());

        Ok(scheduler_turn_outcome)
    }

    fn effective_catastrophe_turn_cap(&self) -> u32 {
        let cat = self.config.resource_profile.breakpoints.catastrophe_max_turns;
        if cat == 0 {
            self.config.max_total_turns
        } else {
            self.config.max_total_turns.min(cat)
        }
    }

    /// Step a single scheduled actor turn, returning `Ok(None)` when root is terminal or
    /// `max_total_turns` is reached.
    pub async fn step_next_turn<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
    ) -> Result<Option<ActorTurnOutcome>, SchedulerError> {
        if self.total_turns_executed >= self.effective_catastrophe_turn_cap() {
            return Ok(None);
        }
        let Some(actor_id) = self.select_next_actor()? else {
            return Ok(None);
        };

        let prepared = self.prepare_actor_turn_spec(worker, &actor_id).await?;
        self.touch_gpu_slots(worker, std::slice::from_ref(&prepared.kv_slot))?;
        worker.select_kv_slot(prepared.kv_slot.as_str());
        let raw_span_out =
            worker.generate_span(prepared.turn_spec.clone(), &self.capture_request)?;
        let outcome = self
            .finish_actor_turn_output(worker, prepared, raw_span_out)
            .await?;
        Ok(Some(outcome))
    }

    /// Step `>= 2` runnable sibling leaf actors concurrently in **1 batched GPU pass**
    /// (`worker.generate_deflated_siblings` on homogeneous Turn-0 `Fork(Speculative)` batches, or
    /// `worker.generate_span_batch` otherwise, up to `config.max_sibling_batch_size`), executing
    /// each sibling's workspace tool on its disjoint `jj` workspace (`D4`).
    ///
    /// Returns `Ok(Vec::new())` when fewer than `2` runnable sibling leaf actors are eligible.
    pub async fn step_runnable_siblings_batched<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
    ) -> Result<Vec<ActorTurnOutcome>, SchedulerError> {
        if self.total_turns_executed >= self.effective_catastrophe_turn_cap() {
            return Ok(Vec::new());
        }
        let batch_ids = self.select_runnable_sibling_leaf_batch();
        if batch_ids.len() < 2 {
            return Ok(Vec::new());
        }

        let mut prepared_batch = Vec::with_capacity(batch_ids.len());
        for actor_id in &batch_ids {
            prepared_batch.push(self.prepare_actor_turn_spec(worker, actor_id).await?);
        }

        let batch_slots: Vec<KvSlotId> =
            prepared_batch.iter().map(|p| p.kv_slot.clone()).collect();
        self.touch_gpu_slots(worker, &batch_slots)?;

        let capture = if self.capture_request.is_empty() {
            CaptureRequest::none()
        } else {
            self.capture_request.clone()
        };

        let first_batch_group = self
            .nodes
            .get(&prepared_batch[0].actor_id)
            .map_or(0, |n| n.fork_batch_id);
        let eligible_turn0_speculative = prepared_batch.len() <= MAX_DEFLATED_SIBLINGS
            && prepared_batch.iter().all(|p| {
                p.turn_idx_u32 == 0
                    && self.nodes.get(&p.actor_id).is_some_and(|n| {
                        n.fork_kind == ExoForkKind::Speculative
                            && n.fork_batch_id == first_batch_group
                    })
            })
            && {
                let first = &prepared_batch[0];
                let first_prefix =
                    flatten_token_tape(&first.pre_turn_episode_state.context_tree).spans;
                prepared_batch[1..].iter().all(|p| {
                    p.turn_spec.role_stance_bank == first.turn_spec.role_stance_bank
                        && p.turn_spec.orient_bank == first.turn_spec.orient_bank
                        && p.turn_spec.effort == first.turn_spec.effort
                        && p.turn_spec.branches == first.turn_spec.branches
                        && flatten_token_tape(&p.pre_turn_episode_state.context_tree).spans
                            == first_prefix
                })
            };

        if eligible_turn0_speculative {
            let mut base_turn = prepared_batch[0].turn_spec.clone();
            base_turn.save_pre_turn_snapshot = None;
            base_turn.save_post_turn_snapshot = None;
            if !capture.sites.is_empty() && base_turn.capture_sites.is_empty() {
                base_turn.capture_sites = capture.sites.clone();
                base_turn.capture_residual = capture.values.includes_residual();
            }
            let whitener_spec = base_turn.visit41_deflator.take();
            let seed_base = base_turn.sampling.seed;
            let deflated_req = ExoDeflatedSiblingsRequest {
                base_turn,
                k_siblings: prepared_batch.len(),
                stem_tokens: DEFAULT_DEFLATED_SIBLING_STEM_TOKENS,
                gamma: DEFAULT_DEFLATED_SIBLING_GAMMA,
                arm: InklingDiscoveryArm::Deflated,
                whitener_spec,
                basis_safetensors_out: None,
                emit_basis_blob: false,
                seed_base,
                target_kv_slots: batch_slots.clone(),
                baseline_turn_spans: Vec::new(),
            };
            worker.select_kv_slot(prepared_batch[0].kv_slot.as_str());
            let reply = worker.generate_deflated_siblings(deflated_req)?;
            if reply.siblings.len() != prepared_batch.len() {
                return Err(SchedulerError::Harness(
                    HarnessInternalError::InvalidStateTransition {
                        detail: format!(
                            "batched deflated sibling generation returned {} outputs for {} sibling requests",
                            reply.siblings.len(),
                            prepared_batch.len()
                        ),
                    },
                ));
            }

            let pooled_template = if !reply.basis_vectors.is_empty() {
                Some(if let Some(ref vault_dir) = self.deflation_vault_dir {
                    build_deflation_wire_spec_safetensors_with_gamma(
                        vault_dir,
                        &reply.basis_vectors,
                        DEFAULT_DEFLATED_SIBLING_GAMMA,
                    )?
                } else {
                    Visit41DeflationWireSpec {
                        gamma: DEFAULT_DEFLATED_SIBLING_GAMMA,
                        prior_whitened_vectors: reply.basis_vectors,
                        rut_cosine_threshold: Some(0.98),
                        spec_sha16: None,
                        safetensors_path: None,
                        safetensors_blob_sha256: reply.basis_blob_sha256,
                        max_rut_lag: DEFAULT_MAX_RUT_LAG,
                    }
                })
            } else {
                None
            };

            let mut outcomes = Vec::with_capacity(prepared_batch.len());
            for (mut prepared, raw_out) in prepared_batch.into_iter().zip(reply.siblings) {
                if self
                    .nodes
                    .get(&prepared.actor_id)
                    .is_some_and(|n| n.status == ActorRunStatus::Cancelled)
                {
                    continue;
                }

                // B1: Stamp this lane's exact Stage-A basis & seed onto `prepared.turn_spec`
                // (never attributing the final pooled basis to earlier lanes!).
                if let Some(ref interv) = raw_out.deflated_intervention {
                    prepared.turn_spec.sampling.seed = Some(interv.effective_seed);
                    if !interv.lane_basis_vectors.is_empty() {
                        let lane_spec = if let Some(ref vault_dir) = self.deflation_vault_dir {
                            build_deflation_wire_spec_safetensors_with_gamma(
                                vault_dir,
                                &interv.lane_basis_vectors,
                                interv.gamma,
                            )?
                        } else {
                            Visit41DeflationWireSpec {
                                gamma: interv.gamma,
                                prior_whitened_vectors: interv.lane_basis_vectors.clone(),
                                rut_cosine_threshold: Some(0.98),
                                spec_sha16: Some(
                                    interv.lane_basis_sha256.chars().take(16).collect(),
                                ),
                                safetensors_path: None,
                                safetensors_blob_sha256: None,
                                max_rut_lag: DEFAULT_MAX_RUT_LAG,
                            }
                        };
                        prepared.turn_spec.visit41_deflator = Some(lane_spec);
                    } else {
                        prepared.turn_spec.visit41_deflator = None;
                    }
                } else if let Some(eff_seed) = raw_out.effective_seed {
                    prepared.turn_spec.sampling.seed = Some(eff_seed);
                }

                if let Some(ref tmpl) = pooled_template {
                    if let Some(node) = self.nodes.get_mut(&prepared.actor_id) {
                        node.episode.visit41_deflator_template = Some(tmpl.clone());
                        node.episode.force_visit41_deflator = true;
                    }
                }

                // B1: Preserve the live deflated KV cache materialized into `prepared.kv_slot`
                // by the worker; if the transport did not materialize `committed_kv_slot`, replay
                // with `replay_deflated_turn` so numerical state is NEVER rebuilt without Visit-41 intervention!
                let slot_already_committed =
                    raw_out.committed_kv_slot.as_ref() == Some(&prepared.kv_slot);
                if !slot_already_committed {
                    let prefix_len = flatten_token_tape(&prepared.pre_turn_episode_state.context_tree)
                        .total_tokens;
                    let action_replay_spans = pen_spans_to_replay_spans(&raw_out.spans);
                    worker.select_kv_slot(prepared.kv_slot.as_str());
                    worker.splice_kv_slot(
                        Collar4SpliceWireSpec {
                            regime: ExoSpliceRegime::TipOfPhaseExact,
                            prefix_unchanged_tokens: prefix_len,
                            old_suffix_start_token: prefix_len,
                            new_suffix_start_token: prefix_len,
                            collar_tokens: 0,
                        },
                        Vec::new(),
                        prepared.pre_snap.clone(),
                    )?;
                    if let Some(ref ps) = prepared.pre_snap {
                        let expected_sha = compute_token_tape_prefix_sha256(
                            &prepared.pre_turn_episode_state.context_tree,
                            prefix_len,
                        );
                        if let Some(ref interv) = raw_out.deflated_intervention {
                            worker.replay_from_snapshot_with_sha(
                                ps.clone(),
                                prefix_len,
                                Some(expected_sha),
                                Vec::new(),
                                None,
                            )?;
                            worker.replay_deflated_turn(
                                action_replay_spans,
                                interv.clone(),
                                prepared.post_snap.clone(),
                            )?;
                        } else {
                            worker.replay_from_snapshot_with_sha(
                                ps.clone(),
                                prefix_len,
                                Some(expected_sha),
                                action_replay_spans,
                                None,
                            )?;
                        }
                    } else if let Some(ref interv) = raw_out.deflated_intervention {
                        worker.replay_deflated_turn(
                            action_replay_spans,
                            interv.clone(),
                            prepared.post_snap.clone(),
                        )?;
                    }
                }

                let out = self
                    .finish_actor_turn_output(worker, prepared, raw_out)
                    .await?;
                outcomes.push(out);
            }

            let _ = self.sandbox.select_actor(self.root_id.actor_id());
            return Ok(outcomes);
        }

        let specs: Vec<ExoIsaTurnRequestSpec> =
            prepared_batch.iter().map(|p| p.turn_spec.clone()).collect();
        let settled = worker.generate_span_batch_settled(specs, &capture)?;
        if settled.len() != prepared_batch.len() {
            return Err(SchedulerError::Harness(
                HarnessInternalError::InvalidStateTransition {
                    detail: format!(
                        "batched sibling generation returned {} outcomes for {} sibling requests",
                        settled.len(),
                        prepared_batch.len()
                    ),
                },
            ));
        }

        let mut outcomes = Vec::with_capacity(prepared_batch.len());
        let mut first_failed_member: Option<(String, String)> = None;
        for (prepared, member_outcome) in prepared_batch.into_iter().zip(settled) {
            match member_outcome {
                SpanBatchMemberOutcome::Committed { output, .. } => {
                    if self
                        .nodes
                        .get(&prepared.actor_id)
                        .is_some_and(|n| n.status == ActorRunStatus::Cancelled)
                    {
                        continue;
                    }
                    let out = self
                        .finish_actor_turn_output(worker, prepared, *output)
                        .await?;
                    outcomes.push(out);
                }
                SpanBatchMemberOutcome::Failed { slot_id, error } => {
                    if first_failed_member.is_none() {
                        first_failed_member = Some((slot_id, error));
                    }
                }
            }
        }

        let _ = self.sandbox.select_actor(self.root_id.actor_id());
        if let Some((slot_id, error)) = first_failed_member {
            return Err(RuntimeError::WorkerFatal(WorkerFatalError::RemoteWorkerError {
                message: format!(
                    "partial span batch failure on slot `{slot_id}` ({} committed lane(s) applied): {error}",
                    outcomes.len()
                ),
            })
            .into());
        }
        Ok(outcomes)
    }

    /// Drop all actor `kv_slot` caches owned by this scheduler instance on `worker`.
    pub fn drop_all_kv_slots<W: WorkerTransport + ?Sized>(&mut self, worker: &mut W) {
        let mut slots: BTreeSet<KvSlotId> = self.nodes.values().map(|n| n.kv_slot.clone()).collect();
        slots.extend(self.lru_gpu_slots.drain(..));
        for slot in slots {
            let _ = worker.drop_kv_slot(slot.as_str());
        }
    }

    /// Snapshot the current [`SchedulerRunReceipt`] without stepping additional turns (`Beta P2-4b`).
    pub fn run_receipt(&self) -> Result<SchedulerRunReceipt, SchedulerError> {
        let Some(root_node) = self.nodes.get(&self.root_id) else {
            return Err(SchedulerError::UnknownActor {
                actor: self.root_id.clone(),
            });
        };
        let turn_cap = self.effective_catastrophe_turn_cap();
        let exhausted_turn_budget = !self.is_root_terminal()
            && self.last_checkpoint_pause.is_none()
            && self.total_turns_executed >= turn_cap;
        let episode_replay_tapes: BTreeMap<
            ActorId,
            EpisodeReplayTape<ExoToolOutcome, ExoEpisodeState>,
        > = self
            .nodes
            .iter()
            .map(|(nid, node)| (nid.actor_id().clone(), node.replay_tape.clone()))
            .collect();

        Ok(SchedulerRunReceipt {
            root_id: self.root_id.clone(),
            root_status: root_node.status.clone(),
            initial_root_episode_state: self.initial_root_episode_state.clone(),
            final_root_epistemic: root_node.episode.epistemic.clone(),
            final_root_context_tree: root_node.episode.context_tree.clone(),
            total_turns_executed: self.total_turns_executed,
            turn_records: self.turn_records.clone(),
            exhausted_turn_budget,
            paused_at_checkpoint: self.last_checkpoint_pause.clone(),
            last_turn_pre_state: self.last_turn_pre_state.clone(),
            last_turn_tokens: self.last_turn_tokens.clone(),
            episode_replay_tapes,
        })
    }

    /// Drive turns across the actor tree (automatically batching `>= 2` runnable sibling leaf
    /// actors via [`Self::step_runnable_siblings_batched`]) until `root` reaches `Completed` /
    /// `Escalated`, a warm `FlightBreakpointPolicy` checkpoint pause fires, or `max_total_turns`
    /// is exhausted, streaming every turn to `on_turn`.
    pub async fn run_until_root_done_with<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        mut on_turn: impl FnMut(&ActorTurnStreamRecord),
    ) -> Result<SchedulerRunReceipt, SchedulerError> {
        self.last_checkpoint_pause = None;
        self.step_pause_events.clear();
        let turn_cap = self.effective_catastrophe_turn_cap();

        while !self.is_root_terminal() && self.total_turns_executed < turn_cap {
            let prev_len = self.turn_records.len();
            let batched = self.step_runnable_siblings_batched(worker).await?;
            let progressed = if !batched.is_empty() {
                true
            } else {
                self.step_next_turn(worker).await?.is_some()
            };
            if self.turn_records.len() > prev_len {
                for rec in &self.turn_records[prev_len..] {
                    on_turn(rec);
                }
            }
            if !progressed {
                break;
            }
            if !self.is_root_terminal() {
                if let Some(reason) = self.step_pause_events.drain(..).next() {
                    self.turns_at_last_pause = self.total_turns_executed;
                    self.last_checkpoint_pause = Some(reason);
                    break;
                }
                let pause_every = self.config.resource_profile.breakpoints.pause_every_turns;
                if pause_every > 0
                    && self.total_turns_executed.saturating_sub(self.turns_at_last_pause)
                        >= pause_every
                {
                    self.turns_at_last_pause = self.total_turns_executed;
                    self.last_checkpoint_pause = Some(CheckpointPauseReason::Periodic {
                        turns_executed: self.total_turns_executed,
                    });
                    break;
                }
            } else {
                self.step_pause_events.clear();
            }
        }

        let _ = self.sandbox.select_actor(self.root_id.actor_id());
        self.run_receipt()
    }

    /// Drive turns across the actor tree until `root` finishes, pauses on a `FlightBreakpointPolicy`
    /// trigger, or reaches `max_total_turns`.
    pub async fn run_until_root_done<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
    ) -> Result<SchedulerRunReceipt, SchedulerError> {
        self.run_until_root_done_with(worker, |_| {}).await
    }
}
