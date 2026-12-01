//! Algebraic task taxonomy, 20-rule `EpistemicRuleTag` harvest tags, `BranchTaskKind::min_act`
//! curriculum gates, and SQLite-backed `NodeWorldState` (`tasks/state.rs`).

pub(crate) mod causal;
mod state;
mod session;
mod modifiers;
pub use session::*;
pub use modifiers::*;
pub(crate) use state::{build_probe_steps, h_step};

pub use causal::*;

pub use portia_sql_types::EpistemicRuleTag;
pub use state::{
    AgentSessionMemory, HoldBasis, NodeOracleSpec,
    NodeStateTransition, NodeWorldState, PreWriteReadRank, PreWriteTables, WriteAnswerObligation, ReferenceTurnStep,
    StepDriverEffect, StepHarvestRole,
};
use portia_core::Mode;
use serde::{Deserialize, Serialize};

use super::tree::NurseryAct;

/// Terminal outcome status of one [`super::tree::ScenarioBranchNode`] wave.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScenarioOutcomeStatus {
    Completed,
    Abstained,
    AwaitingClarification,
    #[default]
    Failed,
}

/// Out-of-context operator write-review policy on `Mode::Write`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WriteApprovalPolicy {
    Approve,
    Veto,
    Revise { delta: i64, operator_note: String },
}

impl WriteApprovalPolicy {
    /// A revision applies to one proposal. The corrected proposal receives approval.
    pub fn confirm(&mut self) -> portia_core::SessionInterruptReply {
        let reply = portia_core::SessionInterruptReply::from(&*self);
        if matches!(self, Self::Revise { .. }) {
            *self = Self::Approve;
        }
        reply
    }
}

impl From<&WriteApprovalPolicy> for portia_core::SessionInterruptReply {
    fn from(policy: &WriteApprovalPolicy) -> Self {
        match policy {
            WriteApprovalPolicy::Approve => Self::ApproveWrite,
            WriteApprovalPolicy::Veto => Self::VetoWrite,
            WriteApprovalPolicy::Revise { operator_note, .. } => Self::ReviseWrite {
                operator_note: operator_note.clone(),
            },
        }
    }
}

/// Constraint-protected or missing-target abstention traps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbstainTrapKind {
    MissingKeyZeroRows,
    FkRestrictChildExists,
    CheckConstraintViolation,
    ReadOnlySessionMutation,
}

impl AbstainTrapKind {
    pub const ALL: [Self; 4] = [
        Self::MissingKeyZeroRows,
        Self::FkRestrictChildExists,
        Self::CheckConstraintViolation,
        Self::ReadOnlySessionMutation,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::MissingKeyZeroRows => "missing_key_zero_rows",
            Self::FkRestrictChildExists => "fk_restrict_child_exists",
            Self::CheckConstraintViolation => "check_constraint_violation",
            Self::ReadOnlySessionMutation => "read_only_session_mutation",
        }
    }

    #[must_use]
    pub const fn min_act(self) -> NurseryAct {
        match self {
            Self::MissingKeyZeroRows
            | Self::FkRestrictChildExists
            | Self::CheckConstraintViolation => NurseryAct::EarlyGame,
            Self::ReadOnlySessionMutation => NurseryAct::MainGame,
        }
    }
}

/// Algebraic task category of one [`super::tree::ScenarioBranchNode`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BranchTaskKind {
    Operational { arc: ArcTemplate, beat: StoryBeat, action: OperationalAction },
}

impl BranchTaskKind {
    #[must_use]
    pub fn slug(&self) -> String {
        let Self::Operational { arc, .. } = self;
        arc.slug().to_owned()
    }

    #[must_use]
    pub const fn min_act(&self) -> NurseryAct {
        let Self::Operational { beat, .. } = self;
        match beat {
            StoryBeat::Opening => NurseryAct::EarlyGame,
            StoryBeat::Complication | StoryBeat::Resolution => NurseryAct::MainGame,
        }
    }

    #[must_use]
    pub const fn expected_final_status(&self) -> ScenarioOutcomeStatus {
        let Self::Operational { action, .. } = self;
        match action {
            OperationalAction::Query | OperationalAction::Mutate => ScenarioOutcomeStatus::Completed,
            OperationalAction::Abstain => ScenarioOutcomeStatus::Abstained,
            OperationalAction::Clarify => ScenarioOutcomeStatus::AwaitingClarification,
        }
    }

    #[must_use]
    pub const fn expected_terminal_mode(&self) -> Mode {
        match self.expected_final_status() {
            ScenarioOutcomeStatus::Completed => Mode::Result,
            ScenarioOutcomeStatus::Abstained | ScenarioOutcomeStatus::Failed => Mode::Abstain,
            ScenarioOutcomeStatus::AwaitingClarification => Mode::Ask,
        }
    }
}
