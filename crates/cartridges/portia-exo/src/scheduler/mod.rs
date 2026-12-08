//! Typed `ActorScheduler` rail couplers (`ActorNodeId`, `SupervisorMailboxMsg`,
//! `ActorTurnOutcome`, `ActorSchedulerConfig`, `SchedulerError`) and coalgebraic Parent-Hub
//! execution engine for recursive `jj`-isolated supervision (Station `U3`).

pub mod boot;
pub mod bpe_encoder;
pub mod engine;

pub use boot::{
    boot_cached_clone_child, boot_doorway_fresh_child, boot_root_actor_slot,
    build_cross_role_reprefill_spans, build_subagent_charter, count_turn_records_in_tree, estimate_charter_tokens,
    extract_clause_token_spans, find_overlapping_owned_path, max_next_turn_id_in_tree,
    resolve_fold_pin_cache, validate_disjoint_fork_leases,
    validate_disjoint_grouped_sibling_leases, validate_disjoint_sibling_leases,
    AttenuatedChildLease, BuiltSubagentCharter, ChildCloneBootOutcome, ClonedKvLineage,
    DoorwayCharter, EXO_DOORWAY_CHARTER_MAX_TOKENS,
};
pub use bpe_encoder::{
    resolve_tokenizer_json_for_model, resolve_tokenizer_json_in_cache_root, BytePlusOneBpeEncoder,
    HfPlainBpeEncoder, PlainBpeEncoder,
};
pub use engine::{
    build_deflation_wire_spec_safetensors, derive_turn_rng_seed,
    persist_deflation_basis_safetensors, replay_episode_tape_on_cpu, top5_opcode_logits_from_map,
    ActorNodeState, ActorRunStatus, ActorScheduler, AbortedActorTurn, ActorTurnStreamRecord, CheckpointPauseReason,
    ExoTurnAnchorTelemetry, PenSpanWindow, PersistedActorNodeState, PersistedSchedulerState,
    SchedulerRunReceipt,
};

use crate::automaton::WorktreePosture;
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::types::{
    ActorId, EscalateRequest, ForkRequest, MsgParentRequest, MsgSubagentRequest, RespondRequest,
    WorkspaceRelPath,
};
use portia_core::exo::{ExoAnchorKind, KvSlotId, RunResourceProfile};
use portia_runtime::RuntimeError;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use thiserror::Error;

/// Canonical scheduler node handle wrapping a validated [`ActorId`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ActorNodeId(pub ActorId);

impl ActorNodeId {
    #[must_use]
    pub fn root() -> Self {
        Self(ActorId::root())
    }

    #[must_use]
    pub const fn actor_id(&self) -> &ActorId {
        &self.0
    }

    #[must_use]
    pub fn default_kv_slot_id(&self) -> KvSlotId {
        KvSlotId::new(self.0.to_workspace_slug())
    }
}

impl From<ActorId> for ActorNodeId {
    fn from(id: ActorId) -> Self {
        Self(id)
    }
}

impl std::fmt::Display for ActorNodeId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

/// Parent <-> Subagent mailbox message routed solely through the Parent-Hub (`0` peer-to-peer chat).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SupervisorMailboxMsg {
    /// Inbound `<|message_parent|>` directive + optional path lease grants sent to a child actor.
    FromParent {
        from: ActorNodeId,
        directive: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        granted_paths: Vec<WorkspaceRelPath>,
    },
    /// Inbound `<|message_child|>` request or progress report sent from a child to its supervisor.
    FromChild {
        child: ActorNodeId,
        request: MsgParentRequest,
    },
    /// Inbound `<|message_child|>` terminal completion report after child's verified `Respond` + `jj` merge.
    ChildCompleted {
        child: ActorNodeId,
        summary: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        merged_paths: Vec<WorkspaceRelPath>,
        jj_commit_id: String,
    },
    /// Inbound `<|message_child|>` escalation surfaced when a child hits contradictory specs.
    ChildEscalated {
        child: ActorNodeId,
        escalation: EscalateRequest,
    },
    /// Inbound `<|message_child|>` conflict notice when `octo_merge_children` rewinds cleanly to
    /// `pre_merge_op_id`, preserving unmerged child commit SHAs for supervisor inspection/cherry-pick.
    ChildMergeConflict {
        children: Vec<(ActorNodeId, String, String)>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        conflicted_paths: Vec<WorkspaceRelPath>,
    },
}

/// Scheduler-level outcome of executing a single actor turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum ActorTurnOutcome {
    /// Local tool (`Read`, `Rg`, `Edit`, `Bash`, `Python`, `Fold`, `Commit`, `Rewind`) completed; actor remains runnable.
    Continued { actor: ActorNodeId },
    /// Actor requested recursive `Fork` of child subtasks.
    RequestedFork {
        parent: ActorNodeId,
        request: ForkRequest,
    },
    /// Supervisor dispatched `MsgSubagent` directives to active children.
    SentSubagentMessages {
        parent: ActorNodeId,
        request: MsgSubagentRequest,
    },
    /// Subagent dispatched `MsgParent` to its supervisor (`blocking == true` suspends the child).
    SentParentMessage {
        child: ActorNodeId,
        request: MsgParentRequest,
    },
    /// Actor submitted verified `Respond`.
    Responded {
        actor: ActorNodeId,
        response: RespondRequest,
    },
    /// Actor submitted `Escalate`.
    Escalated {
        actor: ActorNodeId,
        escalation: EscalateRequest,
    },
}

pub use portia_core::exo::{DEFAULT_HARD_FOLD_CONTEXT_TOKENS, DEFAULT_SOFT_FOLD_CONTEXT_TOKENS};

const fn default_soft_fold_context_tokens() -> usize {
    DEFAULT_SOFT_FOLD_CONTEXT_TOKENS
}

const fn default_hard_fold_context_tokens() -> usize {
    DEFAULT_HARD_FOLD_CONTEXT_TOKENS
}

const fn default_max_sibling_batch_size() -> usize {
    8
}

/// Bounds governing recursive `jj` `ActorScheduler` fanout, tree depth, VRAM KV-slot residency,
/// decoupled sibling batch size, context-pressure fold thresholds, `RunResourceProfile` +
/// `FlightBreakpointPolicy`, shared-worker `kv_slot` prefixing, and per-episode `D1` capture bundles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActorSchedulerConfig {
    pub max_tree_depth: u32,
    pub max_concurrent_gpu_slots: usize,
    #[serde(default = "default_max_sibling_batch_size")]
    pub max_sibling_batch_size: usize,
    pub max_children_per_fork: usize,
    pub max_total_turns: u32,
    #[serde(default = "default_soft_fold_context_tokens")]
    pub soft_fold_context_tokens: usize,
    #[serde(default = "default_hard_fold_context_tokens")]
    pub hard_fold_context_tokens: usize,
    #[serde(default)]
    pub resource_profile: RunResourceProfile,
    #[serde(default)]
    pub wire_profile: portia_core::exo::ExoWireProfile,
    #[serde(default)]
    pub sampling: portia_core::exo::ExoSamplingParams,
    /// Optional Byte-0 tool declaration for fresh slots. It must describe the selected
    /// `ExoWireProfile`; replacing the legend does not change the active Read grammar.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_byte0_tool_legend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_slot_prefix: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_bundle_dir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capture_anchor_kinds: Vec<ExoAnchorKind>,
}

impl ActorSchedulerConfig {
    /// Construct an [`ActorSchedulerConfig`] directly from a hardware-scaled [`RunResourceProfile`],
    /// decoupling `max_concurrent_gpu_slots` (`16` on H200) from `max_sibling_batch_size` (`8`).
    #[must_use]
    pub fn from_resource_profile(profile: RunResourceProfile) -> Self {
        Self {
            max_tree_depth: profile.max_tree_depth,
            max_concurrent_gpu_slots: profile.max_concurrent_gpu_slots,
            max_sibling_batch_size: profile.max_sibling_batch_size,
            max_children_per_fork: profile.max_children_per_fork,
            max_total_turns: profile.breakpoints.catastrophe_max_turns,
            soft_fold_context_tokens: profile.soft_fold_context_tokens,
            hard_fold_context_tokens: profile.hard_fold_context_tokens,
            resource_profile: profile,
            wire_profile: Default::default(),
            sampling: Default::default(),
            custom_byte0_tool_legend: None,
            kv_slot_prefix: None,
            capture_bundle_dir: None,
            capture_anchor_kinds: Vec::new(),
        }
    }

    pub(crate) fn byte0_legend(&self) -> String {
        self.custom_byte0_tool_legend
            .clone()
            .unwrap_or_else(|| crate::render_byte0_legend_for_profile(self.wire_profile))
    }

    /// Resolve profile-effective sampling parameters, defaulting `TmlNativeBash` and
    /// `TmlNativeTools` to `min_p = 0.0` (`generation_config.json` stock default) whenever
    /// `self.sampling` still holds the stock `ExoSamplingParams::default()`
    /// (`temperature = 1.0, min_p = 0.02`).
    #[must_use]
    pub fn effective_sampling(&self) -> portia_core::exo::ExoSamplingParams {
        let legacy_default = portia_core::exo::ExoSamplingParams::default();
        if matches!(
            self.wire_profile,
            portia_core::exo::ExoWireProfile::TmlNativeBash
                | portia_core::exo::ExoWireProfile::TmlNativeTools
        ) && (self.sampling.temperature - legacy_default.temperature).abs() < f64::EPSILON
            && (self.sampling.min_p - legacy_default.min_p).abs() < f64::EPSILON
        {
            portia_core::exo::ExoSamplingParams {
                min_p: 0.0,
                ..self.sampling.clone()
            }
        } else {
            self.sampling.clone()
        }
    }

    /// Resolve the profile-effective orient thinking budget, upgrading uncustomized
    /// [`portia_core::exo::DEFAULT_MAX_ORIENT_THINKING_TOKENS`] (`1_536`) to
    /// [`portia_core::exo::DEFAULT_EXO_MAX_TURN_TOKENS`] (`16_384`) on
    /// [`portia_core::exo::ExoWireProfile::TmlNativeTools`].
    #[must_use]
    pub const fn effective_max_orient_thinking_tokens(&self) -> usize {
        if matches!(
            self.wire_profile,
            portia_core::exo::ExoWireProfile::TmlNativeTools
        ) && self.resource_profile.max_orient_thinking_tokens
            == portia_core::exo::DEFAULT_MAX_ORIENT_THINKING_TOKENS
        {
            portia_core::exo::DEFAULT_EXO_MAX_TURN_TOKENS
        } else {
            self.resource_profile.max_orient_thinking_tokens
        }
    }

    /// Check the decoded actor configuration and physical Byte-0 frame before restoring KV.
    pub(crate) fn validate_resume(
        &self,
        state: &crate::ExoEpisodeState,
        encoder: &dyn PlainBpeEncoder,
    ) -> Result<(), HarnessInternalError> {
        if state.wire_profile != self.wire_profile
            || state.sampling != self.effective_sampling()
            || state.thinking_budget_policy != self.resource_profile.thinking_budget_policy
        {
            return Err(HarnessInternalError::InvalidStateTransition {
                detail: "persisted actor wire, sampling or budget policy differs from the live configuration".into(),
            });
        }
        let expected = crate::ExoEpisodeState::frame_effort_system_tokens(state.effort, |body| {
            crate::scheduler::boot::encode_plain_internal(encoder, body)
        })?;
        let children = &state.context_tree.children;
        // Byte-0 carries two anonymous `[<|message_system|>, <|content_text|>]` blocks after
        // `tool_declare<|content_xml|>`: the profile kernel card and the trailing effort message.
        // Only the effort frame may appear once, and it must be the exact tail frame.
        let effort_label = crate::scheduler::boot::encode_plain_internal(
            encoder,
            "Thinking effort level:",
        )?;
        let has_effort = children.first().is_some_and(|first| {
            let crate::ContextNode::Byte0System { tokens, .. } = &first.label else {
                return false;
            };
            let ids = tokens.as_slice();
            if !ids.ends_with(expected.as_slice()) {
                return false;
            }
            let prefix = &ids[..ids.len() - expected.len()];
            let needle = effort_label.as_slice();
            !needle.is_empty()
                && !prefix
                    .windows(needle.len())
                    .any(|window| window == needle)
        });
        if !has_effort || children.iter().skip(1).any(|node| {
            matches!(node.label, crate::ContextNode::Byte0System { .. })
        }) {
            return Err(HarnessInternalError::InvalidStateTransition {
                detail: "persisted Byte-0 declaration differs from the actor's thinking effort"
                    .into(),
            });
        }
        Ok(())
    }

    /// Bind the actor's live generation settings for scheduling and deterministic replay.
    pub fn configure_actor(
        &self,
        state: &mut crate::ExoEpisodeState,
        actor: &crate::ActorId,
        seed: u64,
    ) {
        let eff_sampling = self.effective_sampling();
        state.wire_profile = self.wire_profile;
        state.apply_resource_profile(&self.resource_profile);
        state.max_orient_thinking_tokens = self.effective_max_orient_thinking_tokens().max(1);
        state.sampling = eff_sampling.clone();
        state.sampling_seed_source = Some((actor.clone(), eff_sampling.seed.unwrap_or(seed)));
    }

    /// Resolve the isolated worker `KvSlotId` for `id`, prepending `kv_slot_prefix` (`job{slot}_{actor}`)
    /// when multiplexing concurrent episodes over a shared worker.
    #[must_use]
    pub fn resolve_actor_kv_slot(&self, id: &ActorNodeId) -> KvSlotId {
        let base_slot = id.default_kv_slot_id();
        match self.kv_slot_prefix.as_deref().map(str::trim) {
            Some("") | None => base_slot,
            Some(prefix) => KvSlotId::new(format!("{prefix}_{base_slot}")),
        }
    }
}

impl Default for ActorSchedulerConfig {
    fn default() -> Self {
        let mut profile = RunResourceProfile::default();
        // Periodic flight pauses are opt-in via `from_resource_profile` or explicit `breakpoints`.
        profile.breakpoints.pause_every_turns = 0;
        Self {
            max_tree_depth: 3,
            max_concurrent_gpu_slots: 2,
            max_sibling_batch_size: 8,
            max_children_per_fork: 6,
            max_total_turns: 96,
            soft_fold_context_tokens: DEFAULT_SOFT_FOLD_CONTEXT_TOKENS,
            hard_fold_context_tokens: DEFAULT_HARD_FOLD_CONTEXT_TOKENS,
            resource_profile: profile,
            wire_profile: Default::default(),
            sampling: Default::default(),
            custom_byte0_tool_legend: None,
            kv_slot_prefix: None,
            capture_bundle_dir: None,
            capture_anchor_kinds: Vec::new(),
        }
    }
}

/// Typed `thiserror` v2 error hierarchy for the recursive `jj` `ActorScheduler`.
#[derive(Debug, Error)]
pub enum SchedulerError {
    #[error("actor {actor} exhausted its {phase:?} budget of {budget} tokens",
        actor = .attempt.actor_id, phase = .attempt.phase, budget = .attempt.budget)]
    ThinkingBudgetAborted {
        attempt: Box<AbortedActorTurn>,
        additional_attempts: Vec<AbortedActorTurn>,
    },
    #[error("unknown actor node `{actor}`")]
    UnknownActor { actor: ActorNodeId },
    #[error("duplicate actor node `{actor}`")]
    DuplicateActor { actor: ActorNodeId },
    #[error("invalid boot_trim_script for `{child}`: {source}")]
    InvalidBootTrim { child: ActorNodeId, source: ModelVisibleToolError },
    #[error("overlapping owned_paths between `{left}` and `{right}` on `{path}`")]
    OverlappingOwnedPaths {
        left: ActorNodeId,
        right: ActorNodeId,
        path: WorkspaceRelPath,
    },
    #[error("fork depth {requested_depth} exceeds max_tree_depth ({max_tree_depth})")]
    MaxTreeDepthExceeded {
        requested_depth: u32,
        max_tree_depth: u32,
    },
    #[error("fork fanout {requested_children} exceeds max_children_per_fork ({max_children_per_fork})")]
    MaxForkFanoutExceeded {
        requested_children: usize,
        max_children_per_fork: usize,
    },
    #[error("parent workspace has unverified posture `{posture:?}`; verify or commit before forking writable subtasks, or fork a 0-owned-path `Reviewer`")]
    DirtyParentWritableFork { posture: WorktreePosture },
    #[error("monotonic workspace lease violation from `{parent}` to `{child}`: {detail}")]
    LeaseAttenuationViolation {
        parent: ActorNodeId,
        child: ActorNodeId,
        detail: String,
    },
    #[error("deadlocked actor tree: all {suspended_actors} active actors are waiting on mailboxes")]
    DeadlockedActors { suspended_actors: usize },
    #[error("jj merge conflict integrating child `{child}` into `{parent}`: {detail}")]
    IntegrationConflict {
        parent: ActorNodeId,
        child: ActorNodeId,
        detail: String,
    },
    #[error("actor `{actor}` is not runnable for turn injection (status={status:?})")]
    ActorNotRunnableForInjection {
        actor: ActorNodeId,
        status: Box<ActorRunStatus>,
    },
    #[error("no runnable actor available for turn injection")]
    NoRunnableActorForInjection,
    #[error(transparent)]
    GuidedTurnRejected(#[from] crate::automaton::GuidedTurnValidationError),
    #[error(transparent)]
    Harness(#[from] HarnessInternalError),
    #[error(transparent)]
    Runtime(#[from] RuntimeError),
}

impl From<portia_sandbox::SandboxError> for SchedulerError {
    fn from(err: portia_sandbox::SandboxError) -> Self {
        Self::Harness(err.into())
    }
}

#[test]
fn fold_pressure_tracks_default_watermarks() {
    use crate::automaton::classify_context_pressure;
    use crate::automaton::ContextPressure::{HardFoldRequired, Normal, SoftHighWater};
    use portia_core::exo::{HardwareProfilePreset, RunResourceProfile};

    for config in [
        ActorSchedulerConfig::default(),
        ActorSchedulerConfig::from_resource_profile(RunResourceProfile::default()),
        ActorSchedulerConfig::from_resource_profile(RunResourceProfile::from_preset(
            HardwareProfilePreset::DeterministicTest,
        )),
    ] {
        for (tokens, expected) in [
            (65_535, Normal),
            (65_536, SoftHighWater),
            (81_919, SoftHighWater),
            (81_920, HardFoldRequired),
        ] {
            assert_eq!(
                classify_context_pressure(
                    tokens,
                    3,
                    3,
                    0,
                    config.soft_fold_context_tokens,
                    config.hard_fold_context_tokens
                ),
                expected
            );
        }
    }
}
