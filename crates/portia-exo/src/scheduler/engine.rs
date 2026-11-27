//! Coalgebraic recursive `jj` Parent-Hub `ActorScheduler` engine (`Station U3`).
//!
//! Every node in the supervision tree is a full `13`-opcode coding agent over [`WorkerTransport`],
//! [`ExoEpisodeState`], and [`JjSandbox<P>`], acting as an upstream `jj` merge queue (`OctoMerge`
//! and `WorktreePosture::IntegrationUnverified` guard) and `200_042` / `200_044` Parent-Hub router
//! for its children.

use super::boot::{
    boot_cached_clone_child, boot_doorway_fresh_child, boot_root_actor_slot,
    build_subagent_charter_with_bpe, count_turn_records_in_tree, encode_plain_internal,
    extract_clause_token_spans, max_next_turn_id_in_tree, prefill_framed_tokens_or_fallback,
    resolve_fold_pin_cache, validate_disjoint_fork_leases,
    validate_disjoint_grouped_sibling_leases, AttenuatedChildLease, DoorwayCharter,
};
use super::bpe_encoder::PlainBpeEncoder;
use super::{
    ActorNodeId, ActorSchedulerConfig, ActorTurnOutcome, SchedulerError, SupervisorMailboxMsg,
};
use crate::automaton::{
    advance, classify_context_pressure, detect_neglected_clause_indices, legal_channels,
    parse_channel_payload, ExoEpisodeState, ExoEpistemicState, ExoTransitionEvent,
    SessionAccessMode, WorktreePosture, DEFAULT_MAX_TOOL_PAYLOAD_TOKENS,
};
use crate::dom::snapshot_cursor::stamp_tail_post_replay_snapshot;
use crate::dom::{
    compute_collar4_splice_plan, compute_resolved_token_tape_prefix_sha256,
    compute_snapshot_replay_plan, compute_token_tape_prefix_sha256, evaluate_fold_program,
    flatten_token_tape, parse_fold_program, pen_spans_to_replay_spans,
    validate_tree_turn_span_consistency, ContextNode, ContextTree, TurnRecordNode,
};
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::sandbox::{
    execute_exo_tool_call, GuestExecPort, GuestOp, GuestOpReply, JjSandbox, ObservationBudgeter,
    PersistedSandboxState, MAX_OBSERVATION_BYTES, MAX_SINGLE_READ_LINE_BYTES,
};
use crate::types::{
    normalize_exo_wire_body, ActorId, EscalateRequest, ExoToolCall, ExoToolOutcome, ForkBootMode,
    ForkRequest, LineSpanSpec, MsgParentRequest, NonEmptyVec, OwnedPathSet, ReadRequest,
    RespondRequest, SubtaskSpec, TurnId, WorkspaceLease, WorkspaceRelPath,
};
use portia_core::exo::{
    Collar4SpliceWireSpec, ExoAnchorKind, ExoChannel, ExoDeflatedSiblingsRequest, ExoForkKind,
    ExoRoleEnvelope, ExoSpliceRegime, FramedWireTokens, KvSlotId, ParquetSafetensorsBundlePaths,
    ReplaySuffixSpan, SnapshotId, TmlReasoningEffort, Visit41DeflationWireSpec,
    DEFAULT_DEFLATED_SIBLING_GAMMA, DEFAULT_DEFLATED_SIBLING_STEM_TOKENS, DEFAULT_MAX_RUT_LAG,
    MAX_DEFLATED_SIBLINGS,
};
use portia_core::hylo::RoseTree;
use portia_core::machine::{
    PrefillDemand, PrefillReply, ReplayFromSnapshotDemand, SpliceKvSlotDemand,
};
use portia_core::relay::protocol::inkling_exo_isa::{
    ExoDeflatedTurnInterventionSpec, ExoWireAttnSpanRow, ExoWireExpertFireRow, InklingDiscoveryArm,
};
use portia_core::relay::protocol::{
    ExoIsaTurnOutput, ExoIsaTurnRequestSpec, InklingExoIsaProtocol,
};
use portia_core::relay::{BankResolutionPolicy, CompletedRelayTurn, PenSpanRecord, RelayPhase};
use portia_core::{
    CartridgeBank, CoalgebraDomainEnv, EpisodeObservation, ExoRoleStance, KvPrefillDisposition,
    LotlNormalizedWireChunk, PenOwner, PrefillSegmentKind,
};
use portia_runtime::stdio_client::SpanBatchMemberOutcome;
use portia_runtime::{
    replay_episode_from_tape, CaptureRequest, EpisodeConfig, EpisodeReplayTape, EpisodeStep,
    EpisodeWireSpan, ExecActionReply, RecordedEffectReply, ReplayFromSnapshotReply, RuntimeError,
    SessionSummaryReceipt, SpliceKvSlotReply, SplicedKvSlotOutcome,
    WorkerFatalError, WorkerTransport,
};
use safetensors::tensor::{Dtype, TensorView};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Content-address `basis_rows` (`[k, D]` `f32` matrix) by SHA-256 (`spec_sha16` = first 16 hex
/// chars) and write tensor `"basis"` (`Dtype::F32`, shape `[k, D]`) idempotently to
/// `<vault_dir>/deflation_specs/<spec_sha16>.safetensors` (`D1`).
pub fn persist_deflation_basis_safetensors(
    vault_dir: &Path,
    basis_rows: &[Vec<f32>],
) -> Result<(String, PathBuf), HarnessInternalError> {
    let k = basis_rows.len();
    let d = basis_rows.first().map_or(0, Vec::len);
    if k == 0 || d == 0 {
        return Err(HarnessInternalError::SafetensorsSidecar {
            path: vault_dir.display().to_string(),
            detail: format!("cannot persist empty deflation basis of shape [{k}, {d}]"),
        });
    }

    let total_elems = k
        .checked_mul(d)
        .ok_or_else(|| HarnessInternalError::SafetensorsSidecar {
            path: vault_dir.display().to_string(),
            detail: format!("deflation basis shape [{k}, {d}] overflows usize"),
        })?;
    let total_bytes =
        total_elems
            .checked_mul(4)
            .ok_or_else(|| HarnessInternalError::SafetensorsSidecar {
                path: vault_dir.display().to_string(),
                detail: format!("deflation basis byte length overflows for [{k}, {d}]"),
            })?;

    let mut raw_bytes = Vec::with_capacity(total_bytes);
    let mut hasher = Sha256::new();
    hasher.update(b"exo-visit41-basis-f32-v1\0");
    hasher.update((k as u64).to_le_bytes());
    hasher.update((d as u64).to_le_bytes());

    for (r_idx, row) in basis_rows.iter().enumerate() {
        if row.len() != d {
            return Err(HarnessInternalError::SafetensorsSidecar {
                path: vault_dir.display().to_string(),
                detail: format!(
                    "ragged deflation basis row {r_idx}: expected dim {d}, got {}",
                    row.len()
                ),
            });
        }
        for (c_idx, &val) in row.iter().enumerate() {
            if !val.is_finite() {
                return Err(HarnessInternalError::SafetensorsSidecar {
                    path: vault_dir.display().to_string(),
                    detail: format!("non-finite deflation basis element at ({r_idx}, {c_idx})"),
                });
            }
            let canon = if val == 0.0 { 0.0_f32 } else { val };
            raw_bytes.extend_from_slice(&canon.to_le_bytes());
        }
    }
    hasher.update(&raw_bytes);
    let digest_hex = hex::encode(hasher.finalize());
    let spec_sha16 = digest_hex[..16].to_string();

    let specs_dir = vault_dir.join("deflation_specs");
    let target_path = specs_dir.join(format!("{spec_sha16}.safetensors"));
    if target_path.is_file()
        && std::fs::metadata(&target_path).is_ok_and(|meta| meta.len() > 0)
    {
        return Ok((spec_sha16, target_path));
    }

    std::fs::create_dir_all(&specs_dir)?;
    let view = TensorView::new(Dtype::F32, vec![k, d], &raw_bytes).map_err(|err| {
        HarnessInternalError::SafetensorsSidecar {
            path: target_path.display().to_string(),
            detail: format!("invalid TensorView [k={k}, d={d}]: {err}"),
        }
    })?;
    let serialized = safetensors::serialize([("basis", view)], None).map_err(|err| {
        HarnessInternalError::SafetensorsSidecar {
            path: target_path.display().to_string(),
            detail: format!("safetensors serialize failed: {err}"),
        }
    })?;

    let tmp_path = specs_dir.join(format!(
        ".{spec_sha16}.{}.{:?}.tmp",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::write(&tmp_path, &serialized)?;
    if let Err(rename_err) = std::fs::rename(&tmp_path, &target_path) {
        let _ = std::fs::remove_file(&tmp_path);
        if !target_path.is_file() {
            return Err(HarnessInternalError::GuestIo(rename_err));
        }
    }
    Ok((spec_sha16, target_path))
}

/// Persist `basis_rows` to `<vault_dir>/deflation_specs/<spec_sha16>.safetensors` and construct a
/// zero-float-ferry [`Visit41DeflationWireSpec`] (`prior_whitened_vectors: Vec::new()`, `D1`).
pub fn build_deflation_wire_spec_safetensors(
    vault_dir: &Path,
    basis_rows: &[Vec<f32>],
) -> Result<Visit41DeflationWireSpec, HarnessInternalError> {
    build_deflation_wire_spec_safetensors_with_gamma(vault_dir, basis_rows, 1.0)
}

pub(crate) fn build_deflation_wire_spec_safetensors_with_gamma(
    vault_dir: &Path,
    basis_rows: &[Vec<f32>],
    gamma: f64,
) -> Result<Visit41DeflationWireSpec, HarnessInternalError> {
    let (spec_sha16, safetensors_path) = persist_deflation_basis_safetensors(vault_dir, basis_rows)?;
    Ok(Visit41DeflationWireSpec {
        gamma,
        prior_whitened_vectors: Vec::new(),
        rut_cosine_threshold: Some(0.98),
        spec_sha16: Some(spec_sha16),
        safetensors_path: Some(safetensors_path),
        safetensors_blob_sha256: None,
        max_rut_lag: DEFAULT_MAX_RUT_LAG,
    })
}

/// Live per-anchor router, attention, cursor, and Stage-A discovery telemetry retained from
/// [`ExoIsaTurnOutput`] across `turns_stream.jsonl`, SQLite (`exo_turns`), and `D1` publication (`B1`, `B4`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExoTurnAnchorTelemetry {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discovery_arm: Option<InklingDiscoveryArm>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lane_basis_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opcode_margin_logits: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visit41_valid: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub captured_anchor_kinds: Vec<ExoAnchorKind>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anchor_valid_mask: Vec<bool>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub anchor_mask: BTreeMap<ExoAnchorKind, bool>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub anchor_ids_by_kind: BTreeMap<ExoAnchorKind, i64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub anchor_token_indices: BTreeMap<ExoAnchorKind, usize>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub anchor_emitted_token_ids: BTreeMap<ExoAnchorKind, u32>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub anchor_opcode_margins: BTreeMap<ExoAnchorKind, Option<f32>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top8_expert_fires: Vec<ExoWireExpertFireRow>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attn_spans: Vec<ExoWireAttnSpanRow>,
}

impl ExoTurnAnchorTelemetry {
    #[must_use]
    pub fn from_turn_output(out: &ExoIsaTurnOutput) -> Option<Self> {
        let lane_basis_sha256 = out
            .deflated_intervention
            .as_ref()
            .map(|iv| iv.lane_basis_sha256.clone());
        let discovery_arm = out
            .discovery_arm
            .or_else(|| out.deflated_intervention.as_ref().map(|iv| iv.arm));
        let built = Self {
            discovery_arm,
            lane_basis_sha256,
            opcode_margin_logits: out.opcode_margin_logits,
            visit41_valid: out.visit41_valid,
            captured_anchor_kinds: out.captured_anchor_kinds.clone(),
            anchor_valid_mask: out.anchor_valid_mask.clone(),
            anchor_mask: out.anchor_mask.clone(),
            anchor_ids_by_kind: out.anchor_ids_by_kind.clone(),
            anchor_token_indices: out.anchor_token_indices.clone(),
            anchor_emitted_token_ids: out.anchor_emitted_token_ids.clone(),
            anchor_opcode_margins: out.anchor_opcode_margins.clone(),
            top8_expert_fires: out.top8_expert_fires.clone(),
            attn_spans: out.attn_spans.clone(),
        };
        if built == Self::default() {
            None
        } else {
            Some(built)
        }
    }

    /// Rebase local staged `anchor_id` values in-place using `id_remap` after `D1` merge (`B4`, `B12`).
    pub fn rebase_anchor_ids(&mut self, id_remap: &BTreeMap<i64, i64>) {
        for aid in self.anchor_ids_by_kind.values_mut() {
            if let Some(&global_id) = id_remap.get(aid) {
                *aid = global_id;
            }
        }
        for row in &mut self.top8_expert_fires {
            if let Some(&global_id) = id_remap.get(&row.anchor_id) {
                row.anchor_id = global_id;
            }
        }
        for row in &mut self.attn_spans {
            if let Some(&global_id) = id_remap.get(&row.anchor_id) {
                row.anchor_id = global_id;
            }
        }
    }
}

/// Token-indexed `[token_lo, token_hi)` phase/bank span emitted inside [`ActorTurnStreamRecord`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PenSpanWindow {
    pub step_index: usize,
    pub phase: RelayPhase,
    pub pen: PenOwner,
    pub producer_bank: Option<CartridgeBank>,
    pub consumer_bank: CartridgeBank,
    pub token_lo: usize,
    pub token_hi: usize,
}

/// Streaming per-turn telemetry record emitted by [`ActorScheduler`] into `turns_stream.jsonl` and
/// SQLite (`exo_turns`) with zero `2,304`-float vectors (`D1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActorTurnStreamRecord {
    pub global_step: u32,
    pub actor_id: ActorId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_actor_id: Option<ActorId>,
    pub turn_id: TurnId,
    pub role_stance: ExoRoleStance,
    pub channel: ExoChannel,
    pub bank_spans: Vec<PenSpanWindow>,
    pub pre_turn_jj_op_id: String,
    pub jj_op_id: String,
    pub jj_commit_id: String,
    pub rng_seed: u64,
    pub posture_after: WorktreePosture,
    pub outcome_ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deflation_spec_sha16: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visit41_anchor_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v41_whitened_max_lag4_cos: Option<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub l23_clause_attn_mass: Vec<f32>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub opcode_logits_13: BTreeMap<ExoChannel, f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_telemetry: Option<ExoTurnAnchorTelemetry>,
}

/// Sort finite measured `13`-opcode coda logits descending (`(logit_desc, channel_asc)`) and keep top-5 (`M-5a`).
#[must_use]
pub fn top5_opcode_logits_from_map(logits: &BTreeMap<ExoChannel, f32>) -> Vec<(ExoChannel, f32)> {
    let mut finite: Vec<(ExoChannel, f32)> = logits
        .iter()
        .filter_map(|(&ch, &val)| val.is_finite().then_some((ch, val)))
        .collect();
    finite.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    finite.truncate(5);
    finite
}

/// Lifecycle state of an actor node inside [`ActorScheduler`].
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

/// Inspection snapshot of a single actor node inside [`ActorScheduler`].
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
        chunk: LotlNormalizedWireChunk::from_user_prompt_envelope(String::from("<boot>")),
        token_batches: vec![boot_tokens],
        kv_disposition: KvPrefillDisposition::AppendIntraTurnKv,
    };
    let recorded_turns = replay_tape
        .0
        .iter()
        .filter(|eff| matches!(eff, RecordedEffectReply::GenerateSpan(_)))
        .count();
    let ep_cfg = EpisodeConfig {
        max_turns: recorded_turns,
        max_tokens_per_turn: 131_072,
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

/// Terminal, pause, or turn-budget summary returned by [`ActorScheduler::run_until_root_done`].
#[derive(Debug, Clone)]
pub struct SchedulerRunReceipt {
    pub root_id: ActorNodeId,
    pub root_status: ActorRunStatus,
    pub initial_root_episode_state: ExoEpisodeState,
    pub final_root_epistemic: ExoEpistemicState,
    pub final_root_context_tree: ContextTree,
    pub total_turns_executed: u32,
    pub turn_records: Vec<ActorTurnStreamRecord>,
    pub exhausted_turn_budget: bool,
    pub paused_at_checkpoint: Option<CheckpointPauseReason>,
    pub last_turn_pre_state: Option<ExoEpisodeState>,
    pub last_turn_tokens: Vec<u32>,
    pub episode_replay_tapes:
        BTreeMap<ActorId, EpisodeReplayTape<ExoToolOutcome, ExoEpisodeState>>,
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
            self.episode_replay_tapes.get(self.root_id.actor_id()).ok_or_else(|| {
                RuntimeError::invalid_transition("scheduler receipt is missing its root actor tape")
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

/// Only the tree observed in the active workspace can carry a sealed verification.
fn revalidate_posture<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    digest: &crate::sandbox::TrackedTreeDigest,
    posture: &mut WorktreePosture,
) {
    if *posture == WorktreePosture::VerifiedDiff && !sandbox.has_verification_for(digest) {
        *posture = if digest.non_empty_vs_base {
            WorktreePosture::DirtyUnverified
        } else {
            WorktreePosture::Clean
        };
    }
}

fn build_pen_span_windows(spans: &[PenSpanRecord]) -> Vec<PenSpanWindow> {
    let mut cursor = 0usize;
    let mut out = Vec::with_capacity(spans.len());
    for span in spans {
        let lo = cursor;
        let hi = lo.saturating_add(span.token_ids.len());
        cursor = hi;
        out.push(PenSpanWindow {
            step_index: span.step_index,
            phase: span.phase,
            pen: span.pen,
            producer_bank: span.producer_bank,
            consumer_bank: span.consumer_bank,
            token_lo: lo,
            token_hi: hi,
        });
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn build_turn_record_for_completed(
    turn_id: TurnId,
    kv_seq_len: usize,
    pre_turn_snapshot: Option<SnapshotId>,
    post_turn_snapshot: Option<SnapshotId>,
    completed: &CompletedRelayTurn<InklingExoIsaProtocol>,
    deflated_intervention: Option<ExoDeflatedTurnInterventionSpec>,
    call: Option<ExoToolCall>,
    outcome: ExoToolOutcome,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<TurnRecordNode, HarnessInternalError> {
    let has_retained_thinking = completed.spans.iter().any(|s| {
        matches!(
            s.phase,
            RelayPhase::ThinkingBody
                | RelayPhase::PostModePrefill
                | RelayPhase::PlanBody
                | RelayPhase::PostThinkingPrefill
        )
    });
    let retained_thinking_md = if has_retained_thinking {
        let span_cot: String = completed
            .spans
            .iter()
            .filter(|s| {
                matches!(
                    s.phase,
                    RelayPhase::ThinkingBody | RelayPhase::PostModePrefill | RelayPhase::PlanBody
                )
            })
            .map(|s| s.text.strip_suffix("<|end_message|>").unwrap_or(&s.text))
            .collect();
        if span_cot.is_empty() {
            Some(completed.plan.clone())
        } else {
            Some(span_cot)
        }
    } else {
        None
    };
    let raw_payload = completed.action.raw_payload.clone();
    let action_wire_text = if completed.full_wire_text.is_empty() {
        completed.payload.clone()
    } else {
        completed.full_wire_text.clone()
    };
    let raw_span_tokens: Vec<u32> = completed
        .spans
        .iter()
        .flat_map(|s| s.token_ids.iter().copied())
        .collect();
    let action_tokens = FramedWireTokens::try_from_validated(raw_span_tokens)
        .map_err(HarnessInternalError::TokenFraming)?;
    let action_bank = completed
        .spans
        .iter()
        .find(|s| s.phase == RelayPhase::PayloadBody)
        .and_then(|s| s.producer_bank)
        .unwrap_or(CartridgeBank::ExoPayload(completed.mode));

    let plate24b_body = outcome.format_plate24b_payload(turn_id, kv_seq_len);
    let body_bpe = encode_plain_internal(bpe_encoder, &plate24b_body)?;
    let obs_tokens = match &outcome {
        ExoToolOutcome::Ok { .. } => {
            FramedWireTokens::frame_role_text(ExoRoleEnvelope::Tool, &body_bpe)
        }
        ExoToolOutcome::ModelError { .. } => FramedWireTokens::frame_tool_error(&body_bpe),
    };
    let obs_wire_text = plate24b_body;

    let action_spans = pen_spans_to_replay_spans(&completed.spans);

    Ok(TurnRecordNode {
        turn_id,
        pre_turn_snapshot,
        post_turn_snapshot,
        retained_thinking_md,
        raw_payload,
        call,
        action_wire_text,
        action_tokens,
        action_bank,
        action_pen: PenOwner::PayloadPen,
        action_spans,
        deflated_intervention,
        outcome,
        obs_wire_text,
        obs_tokens,
        obs_bank: CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs),
    })
}

async fn rewind_tree_to_turn_in_sandbox<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    tree: &ContextTree,
    to_turn: TurnId,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<ContextTree, HarnessInternalError> {
    let before_children = &tree.children;
    let last_charter_idx = before_children
        .iter()
        .rposition(|c| matches!(c.label, ContextNode::UserGoal { .. }))
        .unwrap_or(0);
    let mut after_children = Vec::with_capacity(before_children.len());

    for (idx, child) in before_children.iter().enumerate() {
        if idx <= last_charter_idx {
            after_children.push(child.clone());
            continue;
        }
        match &child.label {
            ContextNode::RootSession
            | ContextNode::Byte0System { .. }
            | ContextNode::UserGoal { .. }
            | ContextNode::FoldedSection { .. } => {
                after_children.push(child.clone());
            }
            ContextNode::TurnRecord(rec) => {
                if rec.turn_id <= to_turn {
                    after_children.push(child.clone());
                }
            }
            ContextNode::PinnedFileExcerpt {
                path,
                lo,
                hi,
                numbered_excerpt,
                post_node_snapshot,
                ..
            } => {
                let rd = sandbox
                    .exec_active_guest_op(GuestOp::Read(ReadRequest {
                        spans: NonEmptyVec::singleton(LineSpanSpec {
                            path: path.clone(),
                            lo: Some(*lo),
                            hi: Some(*hi),
                        }),
                    }))
                    .await?;
                if let GuestOpReply::ReadDone { excerpts, .. } = rd {
                    if let Some(excerpt) = excerpts.into_iter().next() {
                        let wire_text = normalize_exo_wire_body(&format!(
                            "[pinned {}:{}-{} (of {})]\n{}",
                            excerpt.path,
                            excerpt.lo,
                            excerpt.hi,
                            excerpt.total_lines,
                            excerpt.numbered_text
                        ));
                        let unchanged = excerpt.path == *path
                            && excerpt.lo == *lo
                            && excerpt.hi == *hi
                            && excerpt.numbered_text == *numbered_excerpt;
                        let invoke_bpe = encode_plain_internal(
                            bpe_encoder,
                            &format!(
                                "ctx.pin_file({:?}, {}, {}).build()",
                                excerpt.path.as_str(),
                                excerpt.lo,
                                excerpt.hi
                            ),
                        )?;
                        let obs_bpe = encode_plain_internal(
                            bpe_encoder,
                            &format!("[t0 op=read kv=pinned]\n{wire_text}"),
                        )?;
                        let tokens = FramedWireTokens::frame_exo_channel_invoke(
                            true,
                            ExoChannel::Fold,
                            &invoke_bpe,
                        )
                        .seal_end_sampling()
                        .concat_framed(&FramedWireTokens::frame_role_text(
                            ExoRoleEnvelope::Tool,
                            &obs_bpe,
                        ));
                        after_children.push(RoseTree {
                            label: ContextNode::PinnedFileExcerpt {
                                path: excerpt.path,
                                lo: excerpt.lo,
                                hi: excerpt.hi,
                                numbered_excerpt: excerpt.numbered_text,
                                wire_text,
                                tokens,
                                post_node_snapshot: if unchanged {
                                    post_node_snapshot.clone()
                                } else {
                                    None
                                },
                            },
                            children: Vec::new(),
                        });
                    }
                }
            }
        }
    }

    let first_diff = before_children
        .iter()
        .zip(after_children.iter())
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| before_children.len().min(after_children.len()));

    for child in after_children.iter_mut().skip(first_diff) {
        match &mut child.label {
            ContextNode::TurnRecord(rec) => {
                rec.pre_turn_snapshot = None;
                rec.post_turn_snapshot = None;
            }
            ContextNode::FoldedSection {
                post_node_snapshot, ..
            }
            | ContextNode::PinnedFileExcerpt {
                post_node_snapshot, ..
            } => {
                *post_node_snapshot = None;
            }
            ContextNode::RootSession
            | ContextNode::Byte0System { .. }
            | ContextNode::UserGoal { .. } => {}
        }
    }

    if first_diff == after_children.len() {
        let next_cropped_pre = before_children.get(first_diff).and_then(|c| match &c.label {
            ContextNode::TurnRecord(rec) => rec.pre_turn_snapshot.clone(),
            ContextNode::RootSession
            | ContextNode::Byte0System { .. }
            | ContextNode::UserGoal { .. }
            | ContextNode::FoldedSection { .. }
            | ContextNode::PinnedFileExcerpt { .. } => None,
        });
        if let (Some(pre_snap), Some(last_child)) = (next_cropped_pre, after_children.last_mut()) {
            match &mut last_child.label {
                ContextNode::TurnRecord(last_rec) => {
                    if last_rec.post_turn_snapshot.is_none() {
                        last_rec.post_turn_snapshot = Some(pre_snap);
                    }
                }
                ContextNode::FoldedSection {
                    post_node_snapshot, ..
                }
                | ContextNode::PinnedFileExcerpt {
                    post_node_snapshot, ..
                } => {
                    if post_node_snapshot.is_none() {
                        *post_node_snapshot = Some(pre_snap);
                    }
                }
                ContextNode::RootSession
                | ContextNode::Byte0System { .. }
                | ContextNode::UserGoal { .. } => {}
            }
        }
    }

    Ok(RoseTree {
        label: ContextNode::RootSession,
        children: after_children,
    })
}

fn format_mailbox_envelope(msg: &SupervisorMailboxMsg) -> (ExoRoleEnvelope, String, String, String) {
    let (role, title, tag, raw_body) = match msg {
        SupervisorMailboxMsg::FromParent {
            from,
            directive,
            granted_paths,
        } => {
            let mut body = format!("[from supervisor `{from}`]\n{}", directive.trim());
            if !granted_paths.is_empty() {
                let joined = granted_paths
                    .iter()
                    .map(WorkspaceRelPath::as_str)
                    .collect::<Vec<_>>()
                    .join(", ");
                body.push_str(&format!("\ngranted_paths: [{joined}]"));
            }
            (
                ExoRoleEnvelope::Parent,
                format!("parent:{from}"),
                "msg_parent_directive".to_string(),
                body,
            )
        }
        SupervisorMailboxMsg::FromChild { child, request } => {
            let mut body = format!(
                "[from subagent `{child}` blocking={}]\nintent: {}",
                request.blocking,
                request.intent.trim()
            );
            if let Some(sym) = &request.symbol {
                body.push_str(&format!("\nsymbol: {sym}"));
            }
            if let Some(sig) = &request.sig {
                body.push_str(&format!("\nsig: {sig}"));
            }
            (
                ExoRoleEnvelope::Child,
                format!("child:{child}"),
                "msg_child_request".to_string(),
                body,
            )
        }
        SupervisorMailboxMsg::ChildCompleted {
            child,
            summary,
            merged_paths,
            jj_commit_id,
        } => {
            let paths_txt = if merged_paths.is_empty() {
                "[]".to_string()
            } else {
                merged_paths
                    .iter()
                    .map(WorkspaceRelPath::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let body = format!(
                "[subagent `{child}` integrated commit={jj_commit_id} paths={paths_txt}]\n{}",
                summary.trim()
            );
            (
                ExoRoleEnvelope::Child,
                format!("child_done:{child}"),
                "child_completed".to_string(),
                body,
            )
        }
        SupervisorMailboxMsg::ChildEscalated { child, escalation } => {
            let opts = escalation.options.as_slice().join(" | ");
            let body = format!(
                "[subagent `{child}` escalated]\nblocker: {}\noptions: {opts}",
                escalation.blocker.trim()
            );
            (
                ExoRoleEnvelope::Child,
                format!("child_escalated:{child}"),
                "child_escalated".to_string(),
                body,
            )
        }
        SupervisorMailboxMsg::ChildMergeConflict {
            children,
            conflicted_paths,
        } => {
            let paths_txt = if conflicted_paths.is_empty() {
                "[]".to_string()
            } else {
                conflicted_paths
                    .iter()
                    .map(WorkspaceRelPath::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let commits_txt = children
                .iter()
                .map(|(cid, sha, _)| format!("{cid}={sha}"))
                .collect::<Vec<_>>()
                .join(", ");
            let summaries_txt = children
                .iter()
                .map(|(cid, sha, summary)| format!("- `{cid}` (commit `{sha}`): {}", summary.trim()))
                .collect::<Vec<_>>()
                .join("\n");
            let body = format!(
                "[octo-merge conflict — parent workspace rewound cleanly; conflicted_paths=[{paths_txt}]; unmerged_commits=[{commits_txt}]]\nInspect unmerged child commits (e.g. `jj show <commit>`) or apply changes manually before running checks:\n{summaries_txt}"
            );
            (
                ExoRoleEnvelope::Child,
                "child_merge_conflict".to_string(),
                "child_merge_conflict".to_string(),
                body,
            )
        }
    };
    let budgeted = ObservationBudgeter::budget_inline_text(
        &raw_body,
        MAX_OBSERVATION_BYTES.saturating_sub(256),
        MAX_SINGLE_READ_LINE_BYTES,
    );
    (role, title, tag, normalize_exo_wire_body(&budgeted))
}

fn format_recoverable_fork_error(err: &SchedulerError) -> String {
    match err {
        SchedulerError::OverlappingOwnedPaths { left, right, path } => format!(
            "{err}; assign disjoint `owned_paths` prefixes to `{left}` and `{right}` (collided on `{path}`) or use `kind: \"speculative\"`"
        ),
        SchedulerError::DuplicateActor { actor } => format!(
            "{err}; choose a fresh subtask `name` not already spawned under `{actor}`"
        ),
        SchedulerError::MaxForkFanoutExceeded { .. } | SchedulerError::MaxTreeDepthExceeded { .. } => {
            format!("{err}; reduce subtask fanout/depth or execute the remaining steps directly")
        }
        SchedulerError::DirtyParentWritableFork { .. }
        | SchedulerError::LeaseAttenuationViolation { .. } => err.to_string(),
        SchedulerError::UnknownActor { .. }
        | SchedulerError::DeadlockedActors { .. }
        | SchedulerError::IntegrationConflict { .. }
        | SchedulerError::Harness(_)
        | SchedulerError::Runtime(_) => err.to_string(),
    }
}

fn initial_replay_tape_for_episode(
    episode: &ExoEpisodeState,
) -> EpisodeReplayTape<ExoToolOutcome, ExoEpisodeState> {
    let boot_tokens: Vec<u32> = flatten_token_tape(&episode.context_tree)
        .spans
        .into_iter()
        .flat_map(|s| s.token_ids)
        .collect();
    let mut tape = EpisodeReplayTape::new();
    tape.0.push(RecordedEffectReply::Prefill(PrefillReply {
        token_ids: boot_tokens,
        captured_layers: BTreeMap::new(),
        captured_sites: BTreeMap::new(),
    }));
    tape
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

struct PreparedActorTurn {
    actor_id: ActorNodeId,
    parent_actor_id: Option<ActorId>,
    kv_slot: KvSlotId,
    turn_idx_u32: u32,
    role_stance: ExoRoleStance,
    pre_turn_episode_state: ExoEpisodeState,
    pre_digest_op_id: String,
    pre_digest_commit_id: String,
    pre_snap: Option<SnapshotId>,
    post_snap: Option<SnapshotId>,
    turn_spec: ExoIsaTurnRequestSpec,
}

fn coalesce_replay_spans(raw: &[ReplaySuffixSpan]) -> Vec<ReplaySuffixSpan> {
    let mut coalesced: Vec<ReplaySuffixSpan> = Vec::with_capacity(raw.len());
    for span in raw {
        if span.token_ids.is_empty() {
            continue;
        }
        if let Some(last) = coalesced.last_mut() {
            if last.bank == span.bank && last.pen == span.pen {
                last.token_ids.extend_from_slice(&span.token_ids);
                continue;
            }
        }
        coalesced.push(span.clone());
    }
    coalesced
}

fn slice_replay_spans_from_token_offset(
    spans: &[ReplaySuffixSpan],
    skip_tokens: usize,
) -> Vec<ReplaySuffixSpan> {
    let mut remaining_skip = skip_tokens;
    let mut tail = Vec::new();
    for span in spans {
        if remaining_skip >= span.token_ids.len() {
            remaining_skip -= span.token_ids.len();
            continue;
        }
        if remaining_skip > 0 {
            tail.push(ReplaySuffixSpan {
                bank: span.bank,
                pen: span.pen,
                token_ids: span.token_ids[remaining_skip..].to_vec(),
            });
            remaining_skip = 0;
        } else {
            tail.push(span.clone());
        }
    }
    coalesce_replay_spans(&tail)
}

fn prefill_replay_span_or_fallback<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    span: &ReplaySuffixSpan,
    disposition: KvPrefillDisposition,
) -> Result<(), SchedulerError> {
    if span.token_ids.is_empty() {
        return Ok(());
    }
    match worker.prefill_token_batches(
        span.bank,
        span.pen,
        std::slice::from_ref(&span.token_ids),
        disposition,
    ) {
        Ok(()) => Ok(()),
        Err(RuntimeError::WorkerFatal(WorkerFatalError::UnsupportedTokenBatchReplay)) => {
            worker.prefill(
                span.bank,
                span.pen,
                LotlNormalizedWireChunk::from_user_prompt_envelope(format!(
                    "<replay_span len={}>",
                    span.token_ids.len()
                )),
                disposition,
                &CaptureRequest::none(),
            )?;
            Ok(())
        }
        Err(other) => Err(other.into()),
    }
}

fn tree_has_any_deflated_turn(tree: &ContextTree) -> bool {
    if let ContextNode::TurnRecord(ref rec) = tree.label {
        if rec.deflated_intervention.is_some() {
            return true;
        }
    }
    tree.children.iter().any(tree_has_any_deflated_turn)
}

fn tree_has_deflated_turn_from_offset(tree: &ContextTree, token_offset: usize) -> bool {
    let mut cursor = 0usize;
    for child in &tree.children {
        let node_tokens = flatten_token_tape(child).total_tokens;
        let node_end = cursor.saturating_add(node_tokens);
        if let ContextNode::TurnRecord(ref rec) = child.label {
            if rec.deflated_intervention.is_some() && node_end > token_offset {
                return true;
            }
        } else if tree_has_any_deflated_turn(child) && node_end > token_offset {
            return true;
        }
        cursor = node_end;
    }
    false
}

fn cold_replay_context_tree_on_selected_slot<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    tree: &ContextTree,
) -> Result<(), SchedulerError> {
    if !tree_has_any_deflated_turn(tree) {
        let tape = flatten_token_tape(tree);
        let coalesced_spans = coalesce_replay_spans(&tape.spans);
        worker.reset_session()?;
        for (idx, span) in coalesced_spans.iter().enumerate() {
            let disp = if idx == 0 {
                KvPrefillDisposition::ResetSessionKv
            } else {
                KvPrefillDisposition::AppendIntraTurnKv
            };
            prefill_replay_span_or_fallback(worker, span, disp)?;
        }
        return Ok(());
    }

    worker.reset_session()?;
    let mut flushed_any = false;
    let mut pending_spans: Vec<ReplaySuffixSpan> = Vec::new();

    for child in &tree.children {
        match &child.label {
            ContextNode::TurnRecord(rec) if rec.deflated_intervention.is_some() => {
                let coalesced = coalesce_replay_spans(&pending_spans);
                pending_spans.clear();
                for span in &coalesced {
                    let disp = if !flushed_any {
                        KvPrefillDisposition::ResetSessionKv
                    } else {
                        KvPrefillDisposition::AppendIntraTurnKv
                    };
                    prefill_replay_span_or_fallback(worker, span, disp)?;
                    flushed_any = true;
                }

                if let Some(ref interv) = rec.deflated_intervention {
                    let action_spans = if !rec.action_spans.is_empty() {
                        rec.action_spans.clone()
                    } else {
                        vec![ReplaySuffixSpan {
                            bank: rec.action_bank,
                            pen: rec.action_pen,
                            token_ids: rec.action_tokens.as_slice().to_vec(),
                        }]
                    };
                    let _ = worker.replay_deflated_turn(
                        action_spans,
                        interv.clone(),
                        rec.post_turn_snapshot.clone(),
                    )?;
                    flushed_any = true;
                }

                if !rec.obs_tokens.as_slice().is_empty() {
                    pending_spans.push(ReplaySuffixSpan {
                        bank: rec.obs_bank,
                        pen: PenOwner::HarnessPen,
                        token_ids: rec.obs_tokens.as_slice().to_vec(),
                    });
                }
            }
            ContextNode::RootSession
            | ContextNode::Byte0System { .. }
            | ContextNode::UserGoal { .. }
            | ContextNode::TurnRecord(_)
            | ContextNode::FoldedSection { .. }
            | ContextNode::PinnedFileExcerpt { .. } => {
                pending_spans.extend(flatten_token_tape(child).spans);
            }
        }
    }

    let trailing = coalesce_replay_spans(&pending_spans);
    for span in &trailing {
        let disp = if !flushed_any {
            KvPrefillDisposition::ResetSessionKv
        } else {
            KvPrefillDisposition::AppendIntraTurnKv
        };
        prefill_replay_span_or_fallback(worker, span, disp)?;
        flushed_any = true;
    }
    Ok(())
}

fn infer_goal_clause_spans_if_empty(
    state: &mut ExoEpisodeState,
    bpe_encoder: &dyn PlainBpeEncoder,
) {
    if !state.clause_token_spans.is_empty() {
        return;
    }
    let mut prefix_len = 0usize;
    for child in &state.context_tree.children {
        match &child.label {
            ContextNode::Byte0System { tokens, .. } => {
                prefix_len = prefix_len.saturating_add(tokens.len());
            }
            ContextNode::UserGoal {
                wire_text, tokens, ..
            } => {
                state.clause_token_spans =
                    extract_clause_token_spans(prefix_len.saturating_add(2), wire_text, bpe_encoder);
                let _ = tokens;
                return;
            }
            ContextNode::RootSession
            | ContextNode::TurnRecord(_)
            | ContextNode::FoldedSection { .. }
            | ContextNode::PinnedFileExcerpt { .. } => {
                prefix_len =
                    prefix_len.saturating_add(flatten_token_tape(child).total_tokens);
            }
        }
    }
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sandbox::InProcessGuestPort;
    use crate::scheduler::BytePlusOneBpeEncoder;
    use portia_core::hylo::RoseTree;
    use portia_core::relay::protocol::ExoIsaTurnOutput;
    use portia_core::relay::{GrammarCartridgeSpec, RelayPhase};
    use portia_core::Mode;
    use portia_runtime::{
        ClonedKvSlotOutcome, ConsumeTokenOutcome, PrefillOutcome, SampledTokenOutcome,
    };

    #[derive(Default)]
    struct ResumeProbeWorker {
        active_slot: String,
        slot_tokens: BTreeMap<String, Vec<u32>>,
        slot_spans: BTreeMap<String, Vec<ReplaySuffixSpan>>,
        reset_calls: usize,
        fail_clone_probe: bool,
        scripted_turns: Vec<ExoIsaTurnOutput>,
    }

    impl WorkerTransport for ResumeProbeWorker {
        fn bank_resolution_policy(&self) -> BankResolutionPolicy {
            BankResolutionPolicy::AllRequestedMounted
        }

        fn reset_session(&mut self) -> portia_runtime::Result<()> {
            self.reset_calls += 1;
            self.slot_tokens
                .entry(self.active_slot.clone())
                .or_default()
                .clear();
            self.slot_spans
                .entry(self.active_slot.clone())
                .or_default()
                .clear();
            Ok(())
        }

        fn reset_task_state(&mut self) -> portia_runtime::Result<()> {
            Ok(())
        }

        fn select_kv_slot(&mut self, kv_slot: &str) {
            self.active_slot = kv_slot.to_string();
        }

        fn clone_kv_slot_with_role(
            &mut self,
            src: &str,
            dst: &str,
            _dst_role_bank: Option<CartridgeBank>,
            _reprefill_spans: Vec<ReplaySuffixSpan>,
        ) -> portia_runtime::Result<ClonedKvSlotOutcome> {
            if self.fail_clone_probe {
                return Err(WorkerFatalError::RemoteWorkerError {
                    message: "simulated clone_kv_slot transport failure".to_string(),
                }
                .into());
            }
            let seq_len = self.slot_tokens.get(src).map_or(0, Vec::len);
            let existed = self.slot_tokens.contains_key(src);
            let prefix_sha256 = existed.then(|| {
                let spans = self.slot_spans.get(src).map(Vec::as_slice).unwrap_or(&[]);
                crate::dom::compute_spans_prefix_sha256(spans, seq_len)
            });
            if existed && src != dst {
                let cloned = self.slot_tokens.get(src).cloned().unwrap_or_default();
                self.slot_tokens.insert(dst.to_string(), cloned);
                let cloned_sp = self.slot_spans.get(src).cloned().unwrap_or_default();
                self.slot_spans.insert(dst.to_string(), cloned_sp);
            }
            Ok(ClonedKvSlotOutcome {
                src_kv_slot: src.to_string(),
                dst_kv_slot: dst.to_string(),
                existed,
                reprefilled: false,
                seq_len,
                prefix_sha256,
            })
        }

        fn prefill(
            &mut self,
            bank: CartridgeBank,
            pen: PenOwner,
            chunk: LotlNormalizedWireChunk,
            kv_disposition: KvPrefillDisposition,
            _capture: &CaptureRequest,
        ) -> portia_runtime::Result<PrefillOutcome> {
            let slot = self.slot_tokens.entry(self.active_slot.clone()).or_default();
            let sp_slot = self.slot_spans.entry(self.active_slot.clone()).or_default();
            if matches!(kv_disposition, KvPrefillDisposition::ResetSessionKv) {
                slot.clear();
                sp_slot.clear();
            }
            let fake: Vec<u32> = chunk.as_str().bytes().map(|b| u32::from(b) + 1).collect();
            slot.extend_from_slice(&fake);
            sp_slot.push(ReplaySuffixSpan {
                bank,
                pen,
                token_ids: fake.clone(),
            });
            Ok(PrefillOutcome {
                token_ids: fake,
                ..PrefillOutcome::default()
            })
        }

        fn prefill_token_batches(
            &mut self,
            bank: CartridgeBank,
            pen: PenOwner,
            batches: &[Vec<u32>],
            kv_disposition: KvPrefillDisposition,
        ) -> portia_runtime::Result<()> {
            let slot = self.slot_tokens.entry(self.active_slot.clone()).or_default();
            let sp_slot = self.slot_spans.entry(self.active_slot.clone()).or_default();
            if matches!(kv_disposition, KvPrefillDisposition::ResetSessionKv) {
                slot.clear();
                sp_slot.clear();
            }
            for batch in batches {
                slot.extend_from_slice(batch);
                sp_slot.push(ReplaySuffixSpan {
                    bank,
                    pen,
                    token_ids: batch.clone(),
                });
            }
            Ok(())
        }

        fn sample_token(
            &mut self,
            _bank: CartridgeBank,
            _pen: PenOwner,
            _phase: RelayPhase,
            _allowed_token_ids: Option<Vec<u32>>,
            _grammar_spec: Option<GrammarCartridgeSpec>,
        ) -> portia_runtime::Result<SampledTokenOutcome> {
            Err(WorkerFatalError::ProtocolMismatch("unused".to_string()).into())
        }

        fn consume_token(
            &mut self,
            _bank: CartridgeBank,
            _pen: PenOwner,
            _token_id: u32,
            _capture: &CaptureRequest,
        ) -> portia_runtime::Result<ConsumeTokenOutcome> {
            Err(WorkerFatalError::ProtocolMismatch("unused".to_string()).into())
        }

        fn generate_span(
            &mut self,
            spec: ExoIsaTurnRequestSpec,
            _capture: &CaptureRequest,
        ) -> portia_runtime::Result<ExoIsaTurnOutput> {
            if self.scripted_turns.is_empty() {
                return Err(WorkerFatalError::ProtocolMismatch("no scripted turn".into()).into());
            }
            let mut out = self.scripted_turns.remove(0);
            let slot_name = spec
                .kv_slot
                .as_ref()
                .map_or("root", |s| s.as_str())
                .to_string();
            let slot = self.slot_tokens.entry(slot_name.clone()).or_default();
            for sp in &out.spans {
                slot.extend_from_slice(&sp.token_ids);
            }
            out.seq_len_after = slot.len();
            self.slot_spans
                .entry(slot_name)
                .or_default()
                .extend(pen_spans_to_replay_spans(&out.spans));
            Ok(out)
        }
    }

    fn init_tiny_git_repo(root: &std::path::Path) {
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/lib.rs"), "pub fn v() -> i32 { 1 }\n").unwrap();
        for args in [
            &["init", "-b", "main"][..],
            &["add", "."][..],
            &["commit", "-m", "init"][..],
        ] {
            let st = std::process::Command::new("git")
                .args(args)
                .current_dir(root)
                .env("GIT_AUTHOR_NAME", "Exo")
                .env("GIT_AUTHOR_EMAIL", "exo@portia.local")
                .env("GIT_COMMITTER_NAME", "Exo")
                .env("GIT_COMMITTER_EMAIL", "exo@portia.local")
                .status()
                .unwrap();
            assert!(st.success());
        }
    }

    fn build_read_span_output(enc: &dyn PlainBpeEncoder) -> ExoIsaTurnOutput {
        let role_bank = CartridgeBank::ExoRole(ExoRoleStance::Coordinator);
        let think_md = "check src/lib.rs";
        let think_toks = enc.encode_plain(think_md).unwrap().into_vec();
        let payload = r#"{"spans":[{"path":"src/lib.rs"}]}"#;
        let mut payload_toks = enc.encode_plain(payload).unwrap().into_vec();
        payload_toks.push(portia_core::exo::TOK_END_MESSAGE);
        let spans = vec![
            PenSpanRecord {
                step_index: 0,
                phase: RelayPhase::TurnOpenPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: role_bank,
                token_ids: vec![
                    portia_core::exo::TOK_MESSAGE_MODEL,
                    portia_core::exo::TOK_CONTENT_THINKING,
                ],
                text: "<|message_model|><|content_thinking|>".to_string(),
            },
            PenSpanRecord {
                step_index: 1,
                phase: RelayPhase::ThinkingBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(role_bank),
                consumer_bank: role_bank,
                token_ids: think_toks,
                text: think_md.to_string(),
            },
            PenSpanRecord {
                step_index: 2,
                phase: RelayPhase::PostThinkingPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: CartridgeBank::OrientTrunk,
                token_ids: vec![
                    portia_core::exo::TOK_END_MESSAGE,
                    portia_core::exo::TOK_MESSAGE_MODEL,
                ],
                text: "<|end_message|><|message_model|>".to_string(),
            },
            PenSpanRecord {
                step_index: 3,
                phase: RelayPhase::ModeLabel,
                pen: PenOwner::RouterPen,
                producer_bank: Some(CartridgeBank::OrientTrunk),
                consumer_bank: CartridgeBank::ExoPayload(ExoChannel::Read),
                token_ids: vec![ExoChannel::Read.token_id()],
                text: ExoChannel::Read.token_str().to_string(),
            },
            PenSpanRecord {
                step_index: 4,
                phase: RelayPhase::PayloadBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(CartridgeBank::ExoPayload(ExoChannel::Read)),
                consumer_bank: CartridgeBank::Base,
                token_ids: payload_toks,
                text: format!("{payload}<|end_message|>"),
            },
            PenSpanRecord {
                step_index: 5,
                phase: RelayPhase::TurnComplete,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: CartridgeBank::Base,
                token_ids: vec![portia_core::exo::TOK_MODEL_END_SAMPLING],
                text: "<|content_model_end_sampling|>".to_string(),
            },
        ];
        ExoIsaTurnOutput {
            channel: ExoChannel::Read,
            pre_plan_channel: None,
            orient_thinking_md: think_md.to_string(),
            plan_section_md: None,
            raw_payload: payload.to_string(),
            injected_hud: None,
            thinking_truncated: false,
            payload_truncated: false,
            spans,
            seq_len_after: 0,
            captured_sites: BTreeMap::new(),
            l23_clause_attn_mass: Vec::new(),
            visit41_anchor_id: None,
            v41_whitened_max_lag4_cos: None,
            states_blob_sha256: None,
            opcode_logits_13: BTreeMap::new(),
            ..ExoIsaTurnOutput::default()
        }
    }

    #[tokio::test]
    async fn resume_persisted_root_hardens_cold_fallback_drift_transport_err_dangling_children_and_ui_turns()
    {
        let tmp = tempfile::tempdir().unwrap();
        init_tiny_git_repo(tmp.path());
        let enc: Arc<dyn PlainBpeEncoder> = Arc::new(BytePlusOneBpeEncoder);

        let sb0 = JjSandbox::init_or_attach(
            InProcessGuestPort::new(
                crate::sandbox::DisposableSandboxDir::from_tempdir(&tmp).unwrap(),
            ),
            WorkspaceLease::default(),
        )
        .await
        .unwrap();
        let mut boot_worker = ResumeProbeWorker::default();
        boot_worker
            .scripted_turns
            .push(build_read_span_output(enc.as_ref()));

        let mut cfg = ActorSchedulerConfig::default();
        cfg.resource_profile.breakpoints.pause_every_turns = 1;

        let mut sched0 = ActorScheduler::boot_root(
            &mut boot_worker,
            sb0,
            "Inspect src/lib.rs",
            TmlReasoningEffort::XHigh099,
            cfg.clone(),
            42,
            Arc::clone(&enc),
        )
        .await
        .unwrap();
        let r0 = sched0.run_until_root_done(&mut boot_worker).await.unwrap();
        assert_eq!(r0.total_turns_executed, 1);

        let mut persisted = sched0.node(&ActorNodeId::root()).unwrap().episode.clone();
        // Stamp a snapshot on the tree so we can verify cold fallback clears stale snapshots:
        stamp_tail_post_replay_snapshot(&mut persisted.context_tree, SnapshotId::new("stale_snap"));

        // (d) Dangling live child actors (`active_children > 0` or `has_suspended_children`) fail closed:
        let mut dangling_active = persisted.clone();
        dangling_active.epistemic.active_children = 2;
        let sb_d1 = JjSandbox::init_or_attach(
            InProcessGuestPort::new(
                crate::sandbox::DisposableSandboxDir::from_tempdir(&tmp).unwrap(),
            ),
            WorkspaceLease::default(),
        )
        .await
        .unwrap();
        let err_active = ActorScheduler::resume_persisted_root(
            &mut boot_worker,
            sb_d1,
            dangling_active,
            1,
            cfg.clone(),
            42,
            Arc::clone(&enc),
            true,
        )
        .await
        .err()
        .expect("active_children > 0 must fail closed");
        assert!(matches!(
            err_active,
            SchedulerError::Harness(HarnessInternalError::InvalidStateTransition { .. })
        ));

        let mut dangling_susp = persisted.clone();
        dangling_susp.epistemic.has_suspended_children = true;
        let sb_d2 = JjSandbox::init_or_attach(
            InProcessGuestPort::new(
                crate::sandbox::DisposableSandboxDir::from_tempdir(&tmp).unwrap(),
            ),
            WorkspaceLease::default(),
        )
        .await
        .unwrap();
        let err_susp = ActorScheduler::resume_persisted_root(
            &mut boot_worker,
            sb_d2,
            dangling_susp,
            1,
            cfg.clone(),
            42,
            Arc::clone(&enc),
            true,
        )
        .await
        .err()
        .expect("has_suspended_children must fail closed");
        assert!(matches!(
            err_susp,
            SchedulerError::Harness(HarnessInternalError::InvalidStateTransition { .. })
        ));

        // (c) Transport `Err` from `clone_kv_slot_with_role` propagates fail-closed (`?`):
        let mut failing_worker = ResumeProbeWorker {
            fail_clone_probe: true,
            ..ResumeProbeWorker::default()
        };
        let sb_err = JjSandbox::init_or_attach(
            InProcessGuestPort::new(
                crate::sandbox::DisposableSandboxDir::from_tempdir(&tmp).unwrap(),
            ),
            WorkspaceLease::default(),
        )
        .await
        .unwrap();
        let err_transport = ActorScheduler::resume_persisted_root(
            &mut failing_worker,
            sb_err,
            persisted.clone(),
            1,
            cfg.clone(),
            42,
            Arc::clone(&enc),
            true,
        )
        .await
        .err()
        .expect("transport error must not be swallowed");
        assert!(matches!(err_transport, SchedulerError::Runtime(_)));

        // (a) `!probe.existed` on `warm_kv_already_live == true` falls back cleanly to cold prefill:
        let expected_tokens = flatten_token_tape(&persisted.context_tree).total_tokens;
        let mut restarted_worker = ResumeProbeWorker::default();
        let sb_cold = JjSandbox::init_or_attach(
            InProcessGuestPort::new(
                crate::sandbox::DisposableSandboxDir::from_tempdir(&tmp).unwrap(),
            ),
            WorkspaceLease::default(),
        )
        .await
        .unwrap();
        let mut legacy_state = persisted.clone();
        legacy_state.epistemic.posture = WorktreePosture::VerifiedDiff;
        let sched_restarted = ActorScheduler::resume_persisted_root(
            &mut restarted_worker,
            sb_cold,
            legacy_state,
            1,
            cfg.clone(),
            42,
            Arc::clone(&enc),
            true,
        )
        .await
        .expect("missing KV slot must fall back to cold prefill");
        assert_eq!(
            sched_restarted.node(&ActorNodeId::root()).unwrap().episode.epistemic.posture,
            WorktreePosture::Clean,
            "a legacy verified flag has no receipt for the resumed tree"
        );
        assert_eq!(restarted_worker.reset_calls, 1);
        assert_eq!(restarted_worker.slot_tokens["root"].len(), expected_tokens);
        assert!(
            crate::dom::snapshot_cursor::linearize_dom_tree(
                &sched_restarted
                    .node(&ActorNodeId::root())
                    .unwrap()
                    .episode
                    .context_tree
            )
            .checkpoints
            .is_empty(),
            "stale worker snapshots must be cleared on cold fallback"
        );

        // (b) `probe.seq_len > tape.total_tokens` resets & cold-replays cleanly, plus nested
        //     `RoseTree` `TurnRecord` (`TurnId(9)`) & `replay_root_on_cpu` `base_ui_turn_index`:
        let mut nested_state = persisted.clone();
        if let Some(turn_tree) = nested_state.context_tree.children.pop() {
            if let ContextNode::TurnRecord(mut rec) = turn_tree.label {
                rec.turn_id = TurnId(9);
                let hdr = enc.encode_plain("folded").unwrap();
                let body = enc.encode_plain("nested container").unwrap();
                let toks =
                    FramedWireTokens::frame_exo_role_obs(ExoRoleEnvelope::Tool, &hdr, &body);
                nested_state.context_tree.children.push(RoseTree {
                    label: ContextNode::FoldedSection {
                        title: "nested".to_string(),
                        markdown_body: "nested container".to_string(),
                        wire_text: "nested container".to_string(),
                        tokens: toks,
                        post_node_snapshot: None,
                    },
                    children: vec![RoseTree {
                        label: ContextNode::TurnRecord(rec),
                        children: Vec::new(),
                    }],
                });
            }
        }
        assert_eq!(max_next_turn_id_in_tree(&nested_state.context_tree), 10);
        let nested_expected_tokens = flatten_token_tape(&nested_state.context_tree).total_tokens;

        let mut drifted_worker = ResumeProbeWorker::default();
        drifted_worker
            .slot_tokens
            .insert("root".to_string(), vec![7u32; nested_expected_tokens + 64]);
        drifted_worker
            .scripted_turns
            .push(build_read_span_output(enc.as_ref()));

        let sb_drift = JjSandbox::init_or_attach(
            InProcessGuestPort::new(
                crate::sandbox::DisposableSandboxDir::from_tempdir(&tmp).unwrap(),
            ),
            WorkspaceLease::default(),
        )
        .await
        .unwrap();
        let mut sched_drift = ActorScheduler::resume_persisted_root(
            &mut drifted_worker,
            sb_drift,
            nested_state,
            10,
            cfg,
            42,
            Arc::clone(&enc),
            true,
        )
        .await
        .expect("drifted seq_len > total_tokens must reset and cold-replay");
        assert_eq!(drifted_worker.reset_calls, 1);
        assert_eq!(
            drifted_worker.slot_tokens["root"].len(),
            nested_expected_tokens
        );

        let r_resumed = sched_drift
            .run_until_root_done(&mut drifted_worker)
            .await
            .unwrap();
        assert_eq!(r_resumed.turn_records.len(), 1);
        assert_eq!(r_resumed.turn_records[0].turn_id, TurnId(10));

        let (_final_env, _summary, wire_spans) = r_resumed
            .replay_root_on_cpu(BankResolutionPolicy::AllRequestedMounted)
            .expect("replay_root_on_cpu on resumed receipt");
        let assistant_ui_turns: Vec<usize> = wire_spans
            .iter()
            .filter_map(|sp| match sp.kind {
                portia_runtime::EpisodeSpanKind::AssistantCollapsedSpan { turn_index, .. }
                | portia_runtime::EpisodeSpanKind::AssistantRelaySpan { turn_index, .. } => {
                    Some(turn_index)
                }
                portia_runtime::EpisodeSpanKind::UserPromptSegment { .. }
                | portia_runtime::EpisodeSpanKind::ToolObservation { .. } => None,
            })
            .collect();
        assert!(
            !assistant_ui_turns.is_empty() && assistant_ui_turns.iter().all(|&idx| idx == 10),
            "expected monotonic base_ui_turn_index == 10 on resumed replay, got {assistant_ui_turns:?}"
        );
        let _ = Mode::Read;
    }
}
