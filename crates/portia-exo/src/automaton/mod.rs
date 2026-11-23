//! Prompt-free (`∀prompt` Free Theorem) `ExoEpistemicState` types, `WorktreePosture`,
//! `LegalExoToolSet`, causal coalgebra transitions, and native `tml_v0` span routing (`ADR-06`, `ADR-07`).

pub mod coalgebra;
pub mod tml_v0_wire;

pub use coalgebra::{advance, legal_tools};
pub use tml_v0_wire::{build_routed_span_branches, parse_tool_invoke_json};

use crate::types::ExoTool;
use portia_core::RoleStance;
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
    pub turns_elapsed: u32,
    pub sealed_checkpoints_available: u32,
    pub collapsible_turns: u32,
    pub consecutive_folds: u32,
}

impl Default for ExoEpistemicState {
    fn default() -> Self {
        Self {
            access_mode: SessionAccessMode::ReadWrite,
            posture: WorktreePosture::Clean,
            role_stance: RoleStance::Implementer,
            turns_elapsed: 0,
            sealed_checkpoints_available: 0,
            collapsible_turns: 0,
            consecutive_folds: 0,
        }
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
