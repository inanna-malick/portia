//! Prompt-free (`∀prompt` Free Theorem) `ExoEpistemicState` types, `ExoActorRole`,
//! `WorktreePosture`, `LegalExoChannelSet`, causal coalgebra transitions, and Option C
//! `15`-token `ExoIsaBranchSpec` lowering (`0` I/O).

pub mod coalgebra;
pub mod exo_isa_wire;
pub mod guided_turn;

pub use coalgebra::{
    advance, advance_for_profile, legal_channels, legal_channels_for_profile,
    outcome_to_transition_event,
};
pub use exo_isa_wire::{
    build_exo_isa_branches, encode_channel_payload, format_fold_kv_hud, parse_channel_payload,
    ExoBranchOptions, FoldHudTelemetry, DEFAULT_MAX_PLAN_GEAR_TOKENS,
    DEFAULT_MAX_TOOL_PAYLOAD_TOKENS,
};
pub use guided_turn::{
    GuidedTurnValidationError, VerifiedExoTurnActuation, VerifiedGuidedExoTurn,
    VerifiedSeededThink,
};

use crate::dom::snapshot_cursor::{
    pending_collar4_splice_from_tree, pending_snapshot_replay_plan, stamp_tail_post_replay_snapshot,
};
use crate::dom::{
    compute_collar4_splice_plan, evaluate_fold_program, Collar4SplicePlan, ContextTree, FoldProgram,
};
use crate::error::ModelVisibleToolError;
use crate::types::{ExoToolCall, ExoToolOutcome, FileSpanExcerpt, LineSpanSpec, WorkspaceRelPath};
use portia_core::exo::{
    ExoChannel, ExoForkKind, ExoRoleEnvelope, ExoSamplingParams, FramedWireTokens, InklingPlainBpeTokens,
    SnapshotId, TmlReasoningEffort, Visit41DeflationWireSpec, DEFAULT_EXO_MAX_TURN_TOKENS,
};
use portia_core::machine::{ReplayFromSnapshotDemand, SpliceKvSlotDemand};
use portia_core::relay::protocol::{ExoIsaTurnRequestSpec, InklingExoIsaProtocol};
use portia_core::relay::CompletedRelayTurn;
use portia_core::{
    BoxedEnvError, CartridgeBank, CoalgebraDomainEnv, EpisodeObservation, ExoHyloPhase,
    ExoRoleStance, TurnStepDisposition,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Session mutability mode (`ReadOnly` seals mutating tools and allows direct `Respond`;
/// `ReadWrite` opens freeform coding from Turn 0 and requires `VerifiedDiff` before `Respond`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionAccessMode {
    ReadOnly,
    #[default]
    ReadWrite,
}

/// Topological actor role in the Parent-Hub `ActorScheduler` tree.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExoActorRole {
    #[default]
    RootSupervisor,
    Subagent,
}

/// Tracked-tree verification posture computed strictly over non-excluded `jj` paths.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorktreePosture {
    /// Zero tracked diff relative to `base_rev`.
    #[default]
    Clean,
    /// Non-empty tracked diff vs. `base_rev`, awaiting a green non-mutating check.
    DirtyUnverified,
    /// Non-empty tracked diff whose latest check exited non-zero.
    DirtyCheckFailed,
    /// Non-empty tracked tree with a sealed checkpoint verification receipt.
    VerifiedDiff,
    /// Subagent changes merged into parent workspace awaiting integration verification.
    IntegrationUnverified,
}

impl WorktreePosture {
    /// True when the working copy carries unverified or check-failed local mutations
    /// (`DirtyUnverified | DirtyCheckFailed`), sealing `Fork` until committed or verified.
    #[must_use]
    pub const fn is_dirty(self) -> bool {
        matches!(self, Self::DirtyUnverified | Self::DirtyCheckFailed)
    }

    /// True when the working copy is verified ready for clean `Respond` (`VerifiedDiff`).
    #[must_use]
    pub const fn can_respond_cleanly(self) -> bool {
        matches!(self, Self::VerifiedDiff)
    }
}

/// Live context-window occupancy band steering soft fold warnings and hard `H = 0` fold gates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextPressure {
    #[default]
    Normal,
    SoftHighWater,
    HardFoldRequired,
}

/// Classify live context pressure from flattened token tape length and collapsible turn count.
#[must_use]
pub const fn classify_context_pressure(
    total_tokens: usize,
    turns_elapsed: u32,
    collapsible_turns: u32,
    consecutive_folds: u32,
    soft_fold_context_tokens: usize,
    hard_fold_context_tokens: usize,
) -> ContextPressure {
    if turns_elapsed == 0 || collapsible_turns < 2 {
        return ContextPressure::Normal;
    }
    if hard_fold_context_tokens > 0 && total_tokens >= hard_fold_context_tokens {
        if consecutive_folds == 0 {
            return ContextPressure::HardFoldRequired;
        }
        return ContextPressure::SoftHighWater;
    }
    if soft_fold_context_tokens > 0 && total_tokens >= soft_fold_context_tokens {
        return ContextPressure::SoftHighWater;
    }
    ContextPressure::Normal
}

const fn default_has_writable_paths() -> bool {
    true
}

/// Complete prompt-free (`∀prompt`) epistemic & topological state of an `Exo` actor node.
///
/// Freeform coding (`Read, Rg, Bash, Python, Edit, Commit, Escalate`, plus `Fork` when non-dirty)
/// is open from Turn 0 in `ReadWrite` mode with zero `workspace_observed` nanny locks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExoEpistemicState {
    pub access_mode: SessionAccessMode,
    pub actor_role: ExoActorRole,
    pub role_stance: ExoRoleStance,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child_fork_kind: Option<ExoForkKind>,
    #[serde(default = "default_has_writable_paths")]
    pub has_writable_paths: bool,
    pub active_children: u32,
    #[serde(default)]
    pub has_suspended_children: bool,
    pub posture: WorktreePosture,
    pub turns_elapsed: u32,
    #[serde(default)]
    pub mutation_epoch: u64,
    /// Epoch of the most recent successful workspace inspection (Read or Rg).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inspected_epoch: Option<u64>,
    pub collapsible_turns: u32,
    pub consecutive_folds: u32,
    pub sealed_checkpoints_available: u32,
    #[serde(default)]
    pub consecutive_check_failures: u32,
    #[serde(default)]
    pub context_pressure: ContextPressure,
    #[serde(default)]
    pub pending_kv_rollback: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_kv_splice: Option<SpliceKvSlotDemand>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_snapshot_replay: Option<ReplayFromSnapshotDemand>,
}

/// Project the verification status of the actor's tracked mutation epoch. A clean tree
/// alone carries no evidence that a requested code change exists or passes its checks.
impl portia_core::domain::epistemic::EpistemicEvidence for ExoEpistemicState {
    fn epistemic_reading(&self) -> portia_core::domain::epistemic::EpistemicReading {
        use portia_core::domain::epistemic::{
            CognitiveHabit, EpistemicCoords, EpistemicReading, Identifiability, Resolvability, Visibility,
        };
        let (visibility, identifiability, habit) = match self.posture {
            WorktreePosture::Clean =>
                (Visibility::Uninspected, Identifiability::UnderdeterminedSetOrInterval, CognitiveHabit::InspectBeforeCommitting),
            WorktreePosture::DirtyUnverified | WorktreePosture::IntegrationUnverified =>
                (Visibility::StructureDisclosed, Identifiability::UnderdeterminedSetOrInterval, CognitiveHabit::VerifyAfterMutation),
            WorktreePosture::DirtyCheckFailed =>
                (Visibility::EvidenceObserved, Identifiability::ContradictedOrAbsent, CognitiveHabit::VerifyAfterMutation),
            WorktreePosture::VerifiedDiff =>
                (Visibility::EvidenceObserved, Identifiability::PointSettled, CognitiveHabit::VerifyAfterMutation),
        };
        let visibility = if self.inspected_epoch == Some(self.mutation_epoch) {
            Visibility::EvidenceObserved
        } else {
            visibility
        };
        let mut habits = BTreeSet::from([habit]);
        let resolvability = if self.active_children > 0 {
            habits.insert(CognitiveHabit::HoldOnHardBlocker);
            Resolvability::PolicyOrStateBlocked
        } else {
            Resolvability::ToolReachable
        };
        EpistemicReading {
            coords: EpistemicCoords { visibility, identifiability, resolvability },
            habits,
        }
    }
}

impl ExoEpistemicState {
    /// Derive the homogeneous recursive hylomorphism lifecycle phase (`Unfold` / `Solo` / `Merge`)
    /// directly from topological child activity and `WorktreePosture`, avoiding rigid 4-role caste
    /// locks and keeping persisted episode manifests backward-compatible.
    #[must_use]
    pub const fn hylo_phase(&self) -> ExoHyloPhase {
        if matches!(self.posture, WorktreePosture::IntegrationUnverified) {
            ExoHyloPhase::Merge
        } else if self.active_children > 0 || self.has_suspended_children {
            ExoHyloPhase::Unfold
        } else if self.turns_elapsed == 0
            && matches!(self.actor_role, ExoActorRole::RootSupervisor)
            && matches!(self.posture, WorktreePosture::Clean)
        {
            ExoHyloPhase::Unfold
        } else {
            ExoHyloPhase::Solo
        }
    }

    /// Dynamic `<|content_thinking|>` [`CartridgeBank`] projected from [`Self::hylo_phase`].
    #[must_use]
    pub const fn hylo_thinking_bank(&self) -> CartridgeBank {
        self.hylo_phase().nominal_bank()
    }

    /// True when `role_stance` is the nominal (`Coordinator | Implementer`) carrier that the
    /// homogeneous hylo lifecycle (`Unfold` / `Solo` / `Merge`) is allowed to re-project.
    #[must_use]
    pub const fn has_nominal_role_stance(&self) -> bool {
        matches!(
            self.role_stance,
            ExoRoleStance::Coordinator | ExoRoleStance::Implementer
        )
    }

    /// True when `Respond` is epistemically admissible for `self` under the default 15-opcode
    /// profile (`active_children == 0` and verified posture or eligible subagent completion).
    #[must_use]
    pub const fn can_respond_cleanly(&self) -> bool {
        if self.active_children > 0 {
            return false;
        }
        match self.access_mode {
            SessionAccessMode::ReadOnly => true,
            SessionAccessMode::ReadWrite => {
                if !self.has_writable_paths && matches!(self.actor_role, ExoActorRole::Subagent) {
                    self.turns_elapsed >= 1
                } else if matches!(self.actor_role, ExoActorRole::Subagent)
                    && matches!(self.child_fork_kind, Some(ExoForkKind::Speculative))
                {
                    self.posture.can_respond_cleanly()
                } else {
                    self.posture.can_respond_cleanly()
                        || (matches!(self.actor_role, ExoActorRole::Subagent)
                            && self.has_writable_paths
                            && matches!(self.posture, WorktreePosture::Clean)
                            && self.turns_elapsed >= 1
                            && self.consecutive_check_failures == 0)
                }
            }
        }
    }

    /// Profile-aware `Respond` admissibility: 15-opcode profiles require [`Self::can_respond_cleanly`]
    /// (`VerifiedDiff` on `ReadWrite` root because explicit `Commit` seals verification), whereas
    /// [`portia_core::exo::ExoWireProfile::TmlNativeTools`] has no `Commit` tool and permits clean
    /// plain-text `Respond` completion whenever `active_children == 0`.
    #[must_use]
    pub const fn can_respond_cleanly_for_profile(
        &self,
        profile: portia_core::exo::ExoWireProfile,
    ) -> bool {
        match profile {
            portia_core::exo::ExoWireProfile::LegacyJson
            | portia_core::exo::ExoWireProfile::NativeSympathetic => self.can_respond_cleanly(),
            portia_core::exo::ExoWireProfile::TmlNativeBash => false,
            portia_core::exo::ExoWireProfile::TmlNativeTools => self.active_children == 0,
        }
    }
}

impl Default for ExoEpistemicState {
    fn default() -> Self {
        Self {
            access_mode: SessionAccessMode::ReadWrite,
            actor_role: ExoActorRole::RootSupervisor,
            role_stance: ExoRoleStance::Implementer,
            child_fork_kind: None,
            has_writable_paths: true,
            active_children: 0,
            has_suspended_children: false,
            posture: WorktreePosture::Clean,
            turns_elapsed: 0,
            mutation_epoch: 0,
            inspected_epoch: None,
            collapsible_turns: 0,
            consecutive_folds: 0,
            sealed_checkpoints_available: 0,
            consecutive_check_failures: 0,
            context_pressure: ContextPressure::Normal,
            pending_kv_rollback: false,
            pending_kv_splice: None,
            pending_snapshot_replay: None,
        }
    }
}

/// Complete pure episode state pairing [`ExoEpistemicState`], [`ContextTree`], reasoning effort,
/// and optional `Visit-41` QR-deflation template across
/// [`portia_core::CoalgebraDomainEnv<InklingExoIsaProtocol>`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExoEpisodeState {
    pub epistemic: ExoEpistemicState,
    pub context_tree: ContextTree,
    #[serde(default)]
    pub effort: TmlReasoningEffort,
    #[serde(default)]
    pub wire_profile: portia_core::exo::ExoWireProfile,
    #[serde(default)]
    pub sampling: ExoSamplingParams,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling_seed_source: Option<(crate::ActorId, u64)>,
    #[serde(default)]
    pub thinking_budget_policy: portia_core::ThinkingBudgetPolicy,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visit41_deflator_template: Option<Visit41DeflationWireSpec>,
    #[serde(default)]
    pub force_visit41_deflator: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub clause_token_spans: Vec<(usize, usize)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub uncommitted_dirty_paths: Vec<WorkspaceRelPath>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dirty_base_rev_short: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub neglected_clause_indices: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_v41_whitened_max_lag4_cos: Option<f32>,
    #[serde(default = "default_rut_v41_cos_threshold")]
    pub rut_v41_cos_threshold: f32,
    #[serde(default = "default_max_orient_thinking_tokens")]
    pub max_orient_thinking_tokens: usize,
    #[serde(default = "default_max_plan_gear_tokens")]
    pub max_plan_gear_tokens: usize,
    #[serde(default = "default_max_tool_payload_tokens")]
    pub max_tool_payload_tokens: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_turn_actuation: Option<portia_core::exo::ExoTurnActuationWire>,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub consecutive_format_errors: u32,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub tml_bash_terminal: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub tml_tools_empty_ws_bounced: bool,
}

const fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

const fn default_rut_v41_cos_threshold() -> f32 {
    0.85
}

const fn default_max_orient_thinking_tokens() -> usize {
    DEFAULT_EXO_MAX_TURN_TOKENS
}

const fn default_max_plan_gear_tokens() -> usize {
    DEFAULT_MAX_PLAN_GEAR_TOKENS
}

const fn default_max_tool_payload_tokens() -> usize {
    DEFAULT_MAX_TOOL_PAYLOAD_TOKENS
}

/// Identify 0-based goal-clause indices whose `L23` relative attention mass dropped sharply
/// (`<= 0.45 * prev_mass` or `< 0.35 * (1 / N)` across `>= 2` clauses, `D5`).
#[must_use]
pub fn detect_neglected_clause_indices(
    prev_mass: &[f32],
    curr_mass: &[f32],
) -> Vec<usize> {
    if curr_mass.len() < 2 {
        return Vec::new();
    }
    let total: f32 = curr_mass.iter().copied().filter(|v| v.is_finite() && *v > 0.0).sum();
    if total <= 1e-6 {
        return Vec::new();
    }
    let uniform = total / (curr_mass.len() as f32);
    let mut neglected = Vec::new();
    for (idx, &m) in curr_mass.iter().enumerate() {
        if !m.is_finite() {
            continue;
        }
        let sharp_drop = prev_mass
            .get(idx)
            .copied()
            .filter(|p| p.is_finite() && *p > 0.05)
            .is_some_and(|p| m <= 0.45 * p);
        if sharp_drop || m < 0.35 * uniform {
            neglected.push(idx);
        }
    }
    neglected
}

impl ExoEpisodeState {
    #[must_use]
    pub fn new(epistemic: ExoEpistemicState, context_tree: ContextTree) -> Self {
        Self {
            epistemic,
            context_tree,
            effort: TmlReasoningEffort::XHigh099,
            wire_profile: Default::default(),
            sampling: ExoSamplingParams::default(),
            sampling_seed_source: None,
            thinking_budget_policy: portia_core::ThinkingBudgetPolicy::ForceCloseAtBudget,
            visit41_deflator_template: None,
            force_visit41_deflator: false,
            clause_token_spans: Vec::new(),
            uncommitted_dirty_paths: Vec::new(),
            dirty_base_rev_short: None,
            neglected_clause_indices: Vec::new(),
            last_v41_whitened_max_lag4_cos: None,
            rut_v41_cos_threshold: default_rut_v41_cos_threshold(),
            max_orient_thinking_tokens: DEFAULT_EXO_MAX_TURN_TOKENS,
            max_plan_gear_tokens: DEFAULT_MAX_PLAN_GEAR_TOKENS,
            max_tool_payload_tokens: DEFAULT_MAX_TOOL_PAYLOAD_TOKENS,
            pending_turn_actuation: None,
            consecutive_format_errors: 0,
            tml_bash_terminal: false,
            tml_tools_empty_ws_bounced: false,
        }
    }

    /// Bind hardware-scaled per-span token budgets and `Visit-41` rut threshold from
    /// [`portia_core::exo::RunResourceProfile`].
    ///
    /// When `self.wire_profile` is [`portia_core::exo::ExoWireProfile::TmlNativeTools`] and
    /// `profile.max_orient_thinking_tokens` holds the stock preset default
    /// ([`portia_core::exo::DEFAULT_MAX_ORIENT_THINKING_TOKENS`] = `1_536`), upgrade
    /// `self.max_orient_thinking_tokens` to [`DEFAULT_EXO_MAX_TURN_TOKENS`] (`16_384`) so
    /// `effort = 0.99` deliberation is not truncated at `1_536` tokens.
    pub fn apply_resource_profile(&mut self, profile: &portia_core::exo::RunResourceProfile) {
        self.thinking_budget_policy = profile.thinking_budget_policy;
        self.rut_v41_cos_threshold = profile.breakpoints.rut_v41_cos_threshold;
        let eff_orient = if self.wire_profile == portia_core::exo::ExoWireProfile::TmlNativeTools
            && profile.max_orient_thinking_tokens
                == portia_core::exo::DEFAULT_MAX_ORIENT_THINKING_TOKENS
        {
            DEFAULT_EXO_MAX_TURN_TOKENS
        } else {
            profile.max_orient_thinking_tokens
        };
        self.max_orient_thinking_tokens = eff_orient.max(1);
        self.max_plan_gear_tokens = profile.max_plan_gear_tokens.max(1);
        self.max_tool_payload_tokens = profile.max_tool_payload_tokens.max(1);
    }

    /// Evaluate `program` against `self.context_tree`, compute the exact `4`-token `ShortConv`
    /// [`Collar4SplicePlan`] (`before_tree` -> `after_tree`), and stage [`SpliceKvSlotDemand`] for
    /// `EpisodeStep::SpliceKvSlot`!
    pub fn apply_fold_program(
        &mut self,
        program: &FoldProgram,
        pin_resolver: impl FnMut(&LineSpanSpec) -> Result<FileSpanExcerpt, ModelVisibleToolError>,
        encode_plain: impl FnMut(&str) -> Result<InklingPlainBpeTokens, ModelVisibleToolError>,
    ) -> Result<Collar4SplicePlan, ModelVisibleToolError> {
        let after_tree = evaluate_fold_program(&self.context_tree, program, pin_resolver, encode_plain)?;
        let plan = compute_collar4_splice_plan(&self.context_tree, &after_tree);
        self.context_tree = after_tree;
        let post_snap = SnapshotId::new(format!(
            "post_splice_t{}",
            self.epistemic.turns_elapsed.saturating_add(1)
        ));
        self.epistemic.pending_kv_splice = Some(SpliceKvSlotDemand {
            splice: plan.wire_spec,
            replacement_spans: plan.replacement_spans.clone(),
            save_post_splice_snapshot: Some(post_snap),
        });
        Ok(plan)
    }

    /// Frame the canonical Byte-0 thinking-effort system message into [`FramedWireTokens`].
    pub fn frame_effort_system_tokens<E>(
        effort: TmlReasoningEffort,
        mut encode_plain: impl FnMut(&str) -> Result<InklingPlainBpeTokens, E>,
    ) -> Result<FramedWireTokens, E> {
        let body_bpe = encode_plain(&effort.system_body())?;
        Ok(FramedWireTokens::frame_role_text(
            ExoRoleEnvelope::System,
            &body_bpe,
        ))
    }

    /// Track uncommitted working-tree dirty paths (`uncommitted_dirty_paths` and
    /// `dirty_base_rev_short`) across `Edit`, mutating `Bash`, and mutating `Python` turns,
    /// clearing on `Clean`, `Commit`, or `Rewind` while keeping `dom/` `100%` VCS-decoupled (`D6`).
    pub fn update_uncommitted_dirty_state(
        &mut self,
        call: Option<&ExoToolCall>,
        outcome: &ExoToolOutcome,
        posture_after: WorktreePosture,
        pre_turn_commit_id: Option<&str>,
    ) {
        if posture_after == WorktreePosture::Clean {
            self.uncommitted_dirty_paths.clear();
            self.dirty_base_rev_short = None;
            return;
        }
        let ExoToolOutcome::Ok {
            tracked_tree_mutated,
            tracked_diff_nonempty_vs_base,
            touched_paths,
            ..
        } = outcome
        else {
            return;
        };
        if !*tracked_diff_nonempty_vs_base {
            self.uncommitted_dirty_paths.clear();
            self.dirty_base_rev_short = None;
            return;
        }
        match call {
            Some(ExoToolCall::Commit(_) | ExoToolCall::Rewind(_)) => {
                self.uncommitted_dirty_paths.clear();
                self.dirty_base_rev_short = None;
            }
            Some(
                mut_call @ (ExoToolCall::Edit(_) | ExoToolCall::Bash(_) | ExoToolCall::Python(_)),
            ) => {
                let mutated = *tracked_tree_mutated || matches!(mut_call, ExoToolCall::Edit(_));
                if !mutated {
                    return;
                }
                if self.dirty_base_rev_short.is_none() {
                    if let Some(raw_rev) =
                        pre_turn_commit_id.map(str::trim).filter(|s| !s.is_empty())
                    {
                        let short: String = raw_rev.chars().take(8).collect();
                        self.dirty_base_rev_short = Some(short);
                    }
                }
                let mut merged: BTreeSet<WorkspaceRelPath> =
                    self.uncommitted_dirty_paths.iter().cloned().collect();
                for p in touched_paths {
                    merged.insert(p.clone());
                }
                if touched_paths.is_empty() {
                    if let ExoToolCall::Edit(edit_req) = mut_call {
                        for single in edit_req.edits.as_slice() {
                            merged.insert(single.path.clone());
                        }
                    }
                }
                self.uncommitted_dirty_paths = merged.into_iter().collect();
            }
            Some(
                ExoToolCall::Read(_)
                | ExoToolCall::Rg(_)
                | ExoToolCall::Fold(_)
                | ExoToolCall::Fork(_)
                | ExoToolCall::MsgSubagent(_)
                | ExoToolCall::MsgParent(_)
                | ExoToolCall::Escalate(_)
                | ExoToolCall::Respond(_),
            )
            | None => {}
        }
    }
}

impl ExoEpisodeState {
    /// `<|content_thinking|>` bank mounted for this episode's next turn: nominal stances
    /// (`Coordinator | Implementer`) project the homogeneous hylo lifecycle phase
    /// ([`ExoEpistemicState::hylo_thinking_bank`]) on `15`-opcode `Exo` ISA profiles, and couple
    /// [`WorktreePosture`] directly onto `Builder -> Breaker -> Pivot` (`DirtyUnverified ->
    /// SpecTester`, `DirtyCheckFailed -> Reviewer`, `Clean | VerifiedDiff | IntegrationUnverified ->
    /// hylo_thinking_bank`) on first-party `tml_v0` profiles (`TmlNativeBash | TmlNativeTools`),
    /// while explicit `SpecTester | Reviewer` stances stay verbatim for persisted trace compatibility.
    #[must_use]
    pub const fn turn_role_stance_bank(&self) -> CartridgeBank {
        match self.epistemic.role_stance {
            ExoRoleStance::Coordinator | ExoRoleStance::Implementer => {
                if !self.wire_profile.uses_exo_15_opcode_isa() {
                    match self.epistemic.posture {
                        WorktreePosture::DirtyUnverified => {
                            return CartridgeBank::ExoRole(ExoRoleStance::SpecTester);
                        }
                        WorktreePosture::DirtyCheckFailed => {
                            return CartridgeBank::ExoRole(ExoRoleStance::Reviewer);
                        }
                        WorktreePosture::Clean
                        | WorktreePosture::VerifiedDiff
                        | WorktreePosture::IntegrationUnverified => {}
                    }
                }
                self.epistemic.hylo_thinking_bank()
            }
            explicit @ (ExoRoleStance::SpecTester | ExoRoleStance::Reviewer) => {
                CartridgeBank::ExoRole(explicit)
            }
        }
    }
}

impl CoalgebraDomainEnv<InklingExoIsaProtocol> for ExoEpisodeState {
    type Observation = ExoToolOutcome;

    fn state_version(&self) -> u64 {
        self.epistemic.mutation_epoch
    }

    fn open_turn_spec(&self, turn_index: usize) -> Result<ExoIsaTurnRequestSpec, BoxedEnvError> {
        let legal = legal_channels_for_profile(&self.epistemic, self.wire_profile);
        let mut eff_plan_tokens = self.max_plan_gear_tokens;
        let mut eff_payload_tokens = self.max_tool_payload_tokens;
        let mut max_orient_thinking_tokens = if self.effort.opens_thinking_envelope() {
            self.max_orient_thinking_tokens.max(1)
        } else {
            0
        };
        if let Some(ref act) = self.pending_turn_actuation {
            act.validate("ExoEpisodeState.pending_turn_actuation")?;
            match act {
                portia_core::exo::ExoTurnActuationWire::SeededThink(seeded) => {
                    if !self.effort.opens_thinking_envelope()
                        || seeded.stem_token_ids.len() >= max_orient_thinking_tokens
                    {
                        return Err(GuidedTurnValidationError::StemExceedsOrientBudget {
                            stem_tokens: seeded.stem_token_ids.len(),
                            max_orient_thinking_tokens,
                        }
                        .into());
                    }
                }
                portia_core::exo::ExoTurnActuationWire::GuidedReplay(guided) => {
                    if !legal.contains(guided.channel) {
                        return Err(GuidedTurnValidationError::IllegalChannel {
                            channel: guided.channel,
                            legal,
                            posture: self.epistemic.posture,
                            access_mode: self.epistemic.access_mode,
                            turns_elapsed: self.epistemic.turns_elapsed,
                        }
                        .into());
                    }
                    if self.effort.opens_thinking_envelope() {
                        max_orient_thinking_tokens = max_orient_thinking_tokens
                            .max(guided.orient_token_ids.len().saturating_add(1));
                    } else if !guided.orient_thinking_md.is_empty() || guided.plan_body_md.is_some()
                    {
                        return Err(GuidedTurnValidationError::ThinkingEnvelopeDisabled {
                            effort: self.effort,
                        }
                        .into());
                    }
                    eff_plan_tokens =
                        eff_plan_tokens.max(guided.plan_body_token_ids.len().saturating_add(1));
                    eff_payload_tokens =
                        eff_payload_tokens.max(guided.payload_token_ids.len().saturating_add(1));
                }
            }
        }
        let v41_rut = self
            .last_v41_whitened_max_lag4_cos
            .is_some_and(|cos| cos.is_finite() && cos >= self.rut_v41_cos_threshold);
        let arm_visit41 = self.epistemic.consecutive_check_failures >= 2
            || self.force_visit41_deflator
            || v41_rut;
        let branches = build_exo_isa_branches(
            &legal,
            ExoBranchOptions {
                profile: self.wire_profile,
                arm_visit41_deflator: arm_visit41,
                fold_hud: Some(FoldHudTelemetry {
                    context_tree: Some(&self.context_tree),
                    turns_elapsed: self.epistemic.turns_elapsed,
                    collapsible_turns: self.epistemic.collapsible_turns,
                    uncommitted_dirty_paths: &self.uncommitted_dirty_paths,
                    dirty_base_rev_short: self.dirty_base_rev_short.as_deref(),
                    neglected_clause_indices: &self.neglected_clause_indices,
                }),
                max_plan_tokens: eff_plan_tokens,
                max_payload_tokens: eff_payload_tokens,
            },
        )?;
        let visit41_deflator = arm_visit41.then(|| {
            let mut spec = self
                .visit41_deflator_template
                .clone()
                .unwrap_or_default();
            if v41_rut && spec.rut_cosine_threshold.is_none_or(|t| t > f64::from(self.rut_v41_cos_threshold)) {
                spec.rut_cosine_threshold = Some(f64::from(self.rut_v41_cos_threshold));
            }
            spec
        });
        Ok(ExoIsaTurnRequestSpec {
            role_stance_bank: self.turn_role_stance_bank(),
            orient_bank: CartridgeBank::OrientTrunk,
            effort: self.effort,
            wire_profile: self.wire_profile,
            thinking_budget_policy: self.thinking_budget_policy,
            max_orient_thinking_tokens,
            branches,
            visit41_deflator,
            sampling: ExoSamplingParams {
                seed: self.sampling_seed_source.as_ref().map_or(self.sampling.seed, |(actor, seed)| {
                    Some(crate::scheduler::derive_turn_rng_seed(*seed, actor, crate::TurnId(self.epistemic.turns_elapsed)))
                }),
                ..self.sampling.clone()
            },
            kv_slot: None,
            save_pre_turn_snapshot: Some(SnapshotId::new(format!("pre_t{turn_index}"))),
            save_post_turn_snapshot: None,
            capture_sites: Vec::new(),
            capture_residual: false,
            clause_token_spans: self.clause_token_spans.clone(),
            capture_anchor_kinds: Vec::new(),
            states_safetensors_out: None,
            emit_states_blob: false,
            turn_actuation: self.pending_turn_actuation.clone(),
        })
    }

    fn classify_turn(
        &self,
        completed: &CompletedRelayTurn<InklingExoIsaProtocol>,
        _turn_index: usize,
    ) -> TurnStepDisposition {
        if matches!(
            self.wire_profile,
            portia_core::exo::ExoWireProfile::TmlNativeBash
                | portia_core::exo::ExoWireProfile::TmlNativeTools
        ) {
            return if self.tml_bash_terminal {
                TurnStepDisposition::YieldToPrompt
            } else {
                TurnStepDisposition::AutoContinueDb
            };
        }
        let legal = legal_channels_for_profile(&self.epistemic, self.wire_profile);
        if matches!(completed.mode, ExoChannel::Respond | ExoChannel::Escalate)
            && legal.contains(completed.mode)
        {
            TurnStepDisposition::YieldToPrompt
        } else {
            TurnStepDisposition::AutoContinueDb
        }
    }

    fn take_pending_kv_splice(
        &mut self,
        observation: &Self::Observation,
    ) -> Option<SpliceKvSlotDemand> {
        let explicit_rewind = observation.channel() == ExoChannel::Rewind
            && self.epistemic.pending_kv_splice.is_some();
        if !observation.is_ok() || (observation.channel() != ExoChannel::Fold && !explicit_rewind) {
            return None;
        }
        let force_rollback = std::mem::take(&mut self.epistemic.pending_kv_rollback);
        if let Some(explicit) = self.epistemic.pending_kv_splice.take() {
            if let Some(ref post_snap) = explicit.save_post_splice_snapshot {
                stamp_tail_post_replay_snapshot(&mut self.context_tree, post_snap.clone());
            }
            return Some(explicit);
        }
        let plan = pending_collar4_splice_from_tree(&self.context_tree, force_rollback)?;
        let post_snap = SnapshotId::new(format!(
            "post_splice_t{}",
            self.epistemic.turns_elapsed
        ));
        stamp_tail_post_replay_snapshot(&mut self.context_tree, post_snap.clone());
        Some(SpliceKvSlotDemand {
            splice: plan.wire_spec,
            replacement_spans: plan.replacement_spans,
            save_post_splice_snapshot: Some(post_snap),
        })
    }

    fn take_pending_snapshot_replay(
        &mut self,
        observation: &Self::Observation,
    ) -> Option<ReplayFromSnapshotDemand> {
        if !observation.is_ok()
            || !matches!(observation.channel(), ExoChannel::Fold | ExoChannel::Rewind)
        {
            return None;
        }
        let force_rollback = std::mem::take(&mut self.epistemic.pending_kv_rollback);
        if let Some(explicit) = self.epistemic.pending_snapshot_replay.take() {
            if let Some(ref post_snap) = explicit.save_post_replay_snapshot {
                stamp_tail_post_replay_snapshot(&mut self.context_tree, post_snap.clone());
            }
            return Some(explicit);
        }
        let plan = pending_snapshot_replay_plan(&self.context_tree, force_rollback)?;
        let post_snap = SnapshotId::new(format!(
            "post_replay_t{}",
            self.epistemic.turns_elapsed
        ));
        stamp_tail_post_replay_snapshot(&mut self.context_tree, post_snap.clone());
        Some(ReplayFromSnapshotDemand {
            snapshot_id: plan.snapshot_id,
            prefix_unchanged_tokens: plan.prefix_unchanged_tokens,
            expected_prefix_sha256: Some(plan.expected_prefix_sha256),
            suffix_spans: plan.suffix_spans,
            save_post_replay_snapshot: Some(post_snap),
        })
    }
}

/// Execution-verified domain event driving [`coalgebra::advance`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExoTransitionEvent {
    ReadCompleted,
    RgCompleted,
    EditApplied {
        tracked_diff_nonempty_vs_base: bool,
    },
    #[serde(alias = "exploratory_bash_completed")]
    BashCompleted {
        tracked_tree_mutated_during_cmd: bool,
        tracked_diff_nonempty_vs_base: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        exit_code: Option<i32>,
    },
    #[serde(alias = "exploratory_python_completed")]
    PythonCompleted {
        tracked_tree_mutated_during_cmd: bool,
        tracked_diff_nonempty_vs_base: bool,
    },
    FoldCompleted {
        remaining_collapsible_turns: u32,
    },
    CommitSealed {
        tracked_diff_nonempty_vs_base: bool,
        sealed_checkpoints_available: u32,
    },
    RewindRestored {
        restored_posture: WorktreePosture,
        sealed_checkpoints_available: u32,
        remaining_collapsible_turns: u32,
    },
    ForkSpawned {
        spawned_children: u32,
    },
    SubagentIntegrated {
        remaining_active_children: u32,
        tracked_diff_nonempty_vs_base: bool,
    },
    MsgSubagentSent,
    MsgParentSent,
    Escalated,
    RespondSubmitted,
    ModelVisibleError {
        channel: ExoChannel,
    },
}

/// Closed set of epistemically & topologically admissible [`ExoChannel`]s for the current turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegalExoChannelSet {
    channels: BTreeSet<ExoChannel>,
}

impl LegalExoChannelSet {
    #[must_use]
    pub fn new(items: impl IntoIterator<Item = ExoChannel>) -> Self {
        Self {
            channels: items.into_iter().collect(),
        }
    }

    #[must_use]
    pub fn contains(&self, ch: ExoChannel) -> bool {
        self.channels.contains(&ch)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.channels.is_empty()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.channels.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = ExoChannel> + '_ {
        self.channels.iter().copied()
    }
}

#[cfg(test)]
mod evidence_tests {
    use super::{ExoEpistemicState, WorktreePosture};
    use portia_core::domain::epistemic::{CognitiveHabit, EpistemicEvidence, Identifiability, Resolvability};

    #[test]
    fn successful_inspection_supplies_evidence_without_certifying_a_clean_tree() {
        use super::{advance, ExoTransitionEvent, SessionAccessMode};
        use portia_core::{domain::epistemic::Visibility, exo::ExoChannel, ExoRoleStance};
        for access_mode in [SessionAccessMode::ReadWrite, SessionAccessMode::ReadOnly] {
            let cold = ExoEpistemicState {
                access_mode,
                role_stance: ExoRoleStance::Reviewer,
                ..Default::default()
            };
            let failed = advance(
                cold,
                &ExoTransitionEvent::ModelVisibleError {
                    channel: ExoChannel::Read,
                },
            )
            .unwrap();
            assert_eq!(failed.turns_elapsed, 1);
            assert_eq!(
                failed.epistemic_reading().coords.visibility,
                Visibility::Uninspected
            );
            for event in [
                ExoTransitionEvent::ReadCompleted,
                ExoTransitionEvent::RgCompleted,
            ] {
                let observed = advance(failed.clone(), &event).unwrap();
                let coords = observed.epistemic_reading().coords;
                assert_eq!(coords.visibility, Visibility::EvidenceObserved);
                assert_eq!(
                    coords.identifiability,
                    Identifiability::UnderdeterminedSetOrInterval
                );
                if access_mode == SessionAccessMode::ReadWrite {
                    let dirty = advance(
                        observed.clone(),
                        &ExoTransitionEvent::EditApplied {
                            tracked_diff_nonempty_vs_base: true,
                        },
                    )
                    .unwrap();
                    let inspected = advance(dirty, &ExoTransitionEvent::ReadCompleted)
                        .unwrap()
                        .epistemic_reading();
                    assert_eq!(inspected.coords.visibility, Visibility::EvidenceObserved);
                    assert_eq!(
                        inspected.coords.identifiability,
                        Identifiability::UnderdeterminedSetOrInterval
                    );
                    assert!(inspected
                        .habits
                        .contains(&CognitiveHabit::VerifyAfterMutation));
                    let changed = advance(
                        observed,
                        &ExoTransitionEvent::EditApplied {
                            tracked_diff_nonempty_vs_base: false,
                        },
                    )
                    .unwrap();
                    assert_eq!(
                        changed.epistemic_reading().coords.visibility,
                        Visibility::Uninspected
                    );
                }
            }
        }
    }

    #[test]
    fn an_unjoined_child_blocks_a_verified_actor_without_erasing_the_check_receipt() {
        let mut state = ExoEpistemicState { posture: WorktreePosture::DirtyCheckFailed, ..Default::default() };
        assert_eq!(state.epistemic_reading().coords.identifiability, Identifiability::ContradictedOrAbsent);
        state.posture = WorktreePosture::VerifiedDiff;
        state.active_children = 1;
        let reading = state.epistemic_reading();
        assert_eq!(reading.coords.identifiability, Identifiability::PointSettled);
        assert_eq!(reading.coords.resolvability, Resolvability::PolicyOrStateBlocked);
        assert!(reading.habits.contains(&CognitiveHabit::HoldOnHardBlocker));
        assert!(!state.can_respond_cleanly());
    }

    #[test]
    fn tml_native_posture_couples_builder_breaker_pivot_and_wrapup_banks() {
        use super::{advance_for_profile, ExoEpisodeState, ExoTransitionEvent};
        use crate::dom::{ContextNode, ContextTree};
        use portia_core::{exo::ExoWireProfile, CartridgeBank, ExoRoleStance};

        let empty_tree = || ContextTree {
            label: ContextNode::RootSession,
            children: Vec::new(),
        };

        for profile in [ExoWireProfile::TmlNativeTools, ExoWireProfile::TmlNativeBash] {
            let mut ep = ExoEpisodeState::new(ExoEpistemicState::default(), empty_tree());
            ep.wire_profile = profile;

            // Turn 0 Clean -> Coordinator; Turn 1+ Clean (even after failing repro bash on clean tree) -> Implementer
            assert_eq!(
                ep.turn_role_stance_bank(),
                CartridgeBank::ExoRole(ExoRoleStance::Coordinator)
            );
            ep.epistemic = advance_for_profile(
                ep.epistemic,
                profile,
                &ExoTransitionEvent::BashCompleted {
                    tracked_tree_mutated_during_cmd: false,
                    tracked_diff_nonempty_vs_base: false,
                    exit_code: Some(1),
                },
            )
            .unwrap();
            assert_eq!(ep.epistemic.posture, WorktreePosture::Clean);
            assert_eq!(ep.epistemic.consecutive_check_failures, 0);
            assert_eq!(
                ep.turn_role_stance_bank(),
                CartridgeBank::ExoRole(ExoRoleStance::Implementer)
            );

            // Mutation -> DirtyUnverified -> SpecTester (Post-Edit Skeptic / Breaker)
            let mutating_ev = if profile == ExoWireProfile::TmlNativeTools {
                ExoTransitionEvent::EditApplied {
                    tracked_diff_nonempty_vs_base: true,
                }
            } else {
                ExoTransitionEvent::BashCompleted {
                    tracked_tree_mutated_during_cmd: true,
                    tracked_diff_nonempty_vs_base: true,
                    exit_code: Some(0),
                }
            };
            ep.epistemic = advance_for_profile(ep.epistemic, profile, &mutating_ev).unwrap();
            assert_eq!(ep.epistemic.posture, WorktreePosture::DirtyUnverified);
            assert_eq!(
                ep.turn_role_stance_bank(),
                CartridgeBank::ExoRole(ExoRoleStance::SpecTester)
            );

            // Failing check on dirty tree -> DirtyCheckFailed -> Reviewer (Sunk-Cost Pivot)
            ep.epistemic = advance_for_profile(
                ep.epistemic,
                profile,
                &ExoTransitionEvent::BashCompleted {
                    tracked_tree_mutated_during_cmd: false,
                    tracked_diff_nonempty_vs_base: true,
                    exit_code: Some(1),
                },
            )
            .unwrap();
            assert_eq!(ep.epistemic.posture, WorktreePosture::DirtyCheckFailed);
            assert_eq!(ep.epistemic.consecutive_check_failures, 1);
            assert_eq!(
                ep.turn_role_stance_bank(),
                CartridgeBank::ExoRole(ExoRoleStance::Reviewer)
            );

            // Passing check on dirty tree -> VerifiedDiff -> Implementer (clean wrap-up)
            ep.epistemic = advance_for_profile(
                ep.epistemic,
                profile,
                &ExoTransitionEvent::BashCompleted {
                    tracked_tree_mutated_during_cmd: false,
                    tracked_diff_nonempty_vs_base: true,
                    exit_code: Some(0),
                },
            )
            .unwrap();
            assert_eq!(ep.epistemic.posture, WorktreePosture::VerifiedDiff);
            assert_eq!(ep.epistemic.consecutive_check_failures, 0);
            assert_eq!(
                ep.turn_role_stance_bank(),
                CartridgeBank::ExoRole(ExoRoleStance::Implementer)
            );
        }

        // 15-opcode profiles keep homogeneous hylo projection unchanged across DirtyUnverified / DirtyCheckFailed
        let mut legacy = ExoEpisodeState::new(
            ExoEpistemicState {
                turns_elapsed: 2,
                posture: WorktreePosture::DirtyCheckFailed,
                ..Default::default()
            },
            empty_tree(),
        );
        legacy.wire_profile = ExoWireProfile::NativeSympathetic;
        assert_eq!(
            legacy.turn_role_stance_bank(),
            CartridgeBank::ExoRole(ExoRoleStance::Implementer)
        );
    }
}
