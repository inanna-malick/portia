//! Prompt-free (`∀prompt` Free Theorem) `ExoEpistemicState` types, `WorktreePosture`,
//! `LegalExoToolSet`, causal coalgebra transitions, and native `tml_v0` span routing (`ADR-06`, `ADR-07`).

pub mod coalgebra;
pub mod tml_v0_wire;

pub use coalgebra::{advance, legal_tools};
pub use tml_v0_wire::{build_routed_span_branches, parse_tool_invoke_json};

use crate::dom::snapshot_cursor::{pending_snapshot_replay_plan, stamp_tail_post_replay_snapshot};
use crate::dom::ContextTree;
use crate::error::ModelVisibleToolError;
use crate::types::{ExoTool, ExoToolOutcome};
use portia_core::exo::{
    ExoChannel, ExoRoleEnvelope, FramedWireTokens, PlainBpeTokens, SnapshotId, ThinkingSpanSpec,
    TmlReasoningEffort, MAX_INKLING_THINKING_SPAN_TOKENS,
};
use portia_core::machine::ReplayFromSnapshotDemand;
use portia_core::relay::protocol::{InklingTmlV0Protocol, InklingTurnAction, InklingTurnSpec};
use portia_core::relay::CompletedRelayTurn;
use portia_core::{
    BoxedEnvError, CartridgeBank, CoalgebraDomainEnv, EpisodeObservation, RoleStance,
    TurnStepDisposition,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Session mutability mode (`ReadOnly` seals mutating tools and allows direct `Respond`;
/// `ReadWrite` enforces `ADR-07` `VerifiedDiff` before `Respond`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionAccessMode {
    ReadOnly,
    #[default]
    ReadWrite,
}

/// Tracked-tree verification posture computed strictly over non-excluded `jj` paths (`ADR-07`).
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
    /// Non-empty tracked diff verified by a green non-mutating `Bash` or `Commit.verify_cmd`.
    VerifiedDiff,
}

/// Complete prompt-free (`∀prompt`) state of an `Exo` actor node (`ADR-06`, `ADR-07`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExoEpistemicState {
    pub access_mode: SessionAccessMode,
    pub posture: WorktreePosture,
    pub role_stance: RoleStance,
    pub workspace_observed: bool,
    pub turns_elapsed: u32,
    #[serde(default)]
    pub mutation_epoch: u64,
    pub sealed_checkpoints_available: u32,
    pub collapsible_turns: u32,
    pub consecutive_folds: u32,
    #[serde(default)]
    pub pending_kv_rollback: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_snapshot_replay: Option<ReplayFromSnapshotDemand>,
}

impl Default for ExoEpistemicState {
    fn default() -> Self {
        Self {
            access_mode: SessionAccessMode::ReadWrite,
            posture: WorktreePosture::Clean,
            role_stance: RoleStance::Implementer,
            workspace_observed: false,
            turns_elapsed: 0,
            mutation_epoch: 0,
            sealed_checkpoints_available: 0,
            collapsible_turns: 0,
            consecutive_folds: 0,
            pending_kv_rollback: false,
            pending_snapshot_replay: None,
        }
    }
}

/// Complete pure episode state pairing [`ExoEpistemicState`], [`ContextTree`], and reasoning
/// effort across [`portia_core::CoalgebraDomainEnv<InklingTmlV0Protocol>`] (`ADR-05`, `ADR-11`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExoEpisodeState {
    pub epistemic: ExoEpistemicState,
    pub context_tree: ContextTree,
    pub effort: TmlReasoningEffort,
}

impl ExoEpisodeState {
    /// Canonical `tml_v0` Byte-0 thinking-effort system message body (`0` when `effort == 0`,
    /// exact decimal otherwise).
    #[must_use]
    pub fn effort_system_body(effort: TmlReasoningEffort) -> String {
        if effort.milli().get_milli() == 0 {
            "Thinking effort level: 0".to_string()
        } else {
            format!("Thinking effort level: {effort}")
        }
    }

    /// Canonical `tml_v0` Byte-0 thinking-effort system message wire text.
    #[must_use]
    pub fn format_effort_system_wire(effort: TmlReasoningEffort) -> String {
        format!(
            "<|message_system|><|content_text|>{}<|end_message|>",
            Self::effort_system_body(effort)
        )
    }

    /// Frame the canonical Byte-0 thinking-effort system message into [`FramedWireTokens`].
    pub fn frame_effort_system_tokens(
        effort: TmlReasoningEffort,
        mut encode_plain: impl FnMut(&str) -> Result<PlainBpeTokens, ModelVisibleToolError>,
    ) -> Result<FramedWireTokens, ModelVisibleToolError> {
        let body_bpe = encode_plain(&Self::effort_system_body(effort))?;
        Ok(FramedWireTokens::frame_role_text(
            ExoRoleEnvelope::System,
            &body_bpe,
        ))
    }
}

impl CoalgebraDomainEnv<InklingTmlV0Protocol> for ExoEpisodeState {
    type Observation = ExoToolOutcome;

    fn state_version(&self) -> u64 {
        self.epistemic.mutation_epoch
    }

    fn open_turn_spec(&self, turn_index: usize) -> Result<InklingTurnSpec, BoxedEnvError> {
        let legal = legal_tools(&self.epistemic);
        // Leave `header_token_ids` empty so the live Inkling worker encodes `header_prefix_text`
        // directly with the loaded checkpoint's `PlainVocabCodec` (`ADR-06`).
        let routed_branches =
            build_routed_span_branches(&legal, |_hdr| Ok(PlainBpeTokens::empty()))?;
        let thinking_phase = Some(ThinkingSpanSpec::new(
            CartridgeBank::RoleStance(self.epistemic.role_stance),
            self.effort,
            MAX_INKLING_THINKING_SPAN_TOKENS,
        ));
        Ok(InklingTurnSpec {
            orient_bank: CartridgeBank::OrientTrunk,
            thinking_phase,
            routed_branches,
            temperature: None,
            seed: None,
            save_pre_turn_snapshot: Some(SnapshotId::new(format!("pre_t{turn_index}"))),
            save_post_turn_snapshot: Some(SnapshotId::new(format!("post_t{turn_index}"))),
            capture_sites: Vec::new(),
            capture_residual: false,
        })
    }

    fn classify_turn(
        &self,
        completed: &CompletedRelayTurn<InklingTmlV0Protocol>,
        _turn_index: usize,
    ) -> TurnStepDisposition {
        let legal = legal_tools(&self.epistemic);
        match &completed.action {
            InklingTurnAction::AssistantText { .. } => {
                if legal.allows_content_text {
                    TurnStepDisposition::YieldToPrompt
                } else {
                    TurnStepDisposition::AutoContinueDb
                }
            }
            InklingTurnAction::ToolJson { channel, .. }
            | InklingTurnAction::ToolText { channel, .. } => {
                if *channel == ExoChannel::Respond && legal.contains(ExoTool::Respond) {
                    TurnStepDisposition::YieldToPrompt
                } else {
                    TurnStepDisposition::AutoContinueDb
                }
            }
        }
    }

    fn take_pending_snapshot_replay(
        &mut self,
        observation: &Self::Observation,
    ) -> Option<ReplayFromSnapshotDemand> {
        if !observation.is_ok()
            || !matches!(observation.tool(), ExoTool::Fold | ExoTool::Rewind)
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
    BashCompleted {
        exit_ok: bool,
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
    RespondSubmitted,
    ModelVisibleError {
        tool: ExoTool,
    },
}

/// Closed set of epistemically admissible [`ExoTool`]s for the current turn (`ADR-06`, `ADR-07`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegalExoToolSet {
    tools: BTreeSet<ExoTool>,
    pub allows_content_text: bool,
}

impl LegalExoToolSet {
    #[must_use]
    pub fn new(tools: impl IntoIterator<Item = ExoTool>, allows_content_text: bool) -> Self {
        Self {
            tools: tools.into_iter().collect(),
            allows_content_text,
        }
    }

    #[must_use]
    pub fn contains(&self, tool: ExoTool) -> bool {
        self.tools.contains(&tool)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty() && !self.allows_content_text
    }

    pub fn iter(&self) -> impl Iterator<Item = ExoTool> + '_ {
        self.tools.iter().copied()
    }
}
