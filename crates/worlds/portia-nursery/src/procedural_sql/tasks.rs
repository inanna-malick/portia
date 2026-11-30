//! Algebraic task taxonomy, 20-rule `EpistemicRuleTag` harvest tags, `BranchTaskKind::min_act`
//! curriculum gates, and SQLite-backed `NodeWorldState` (`tasks/state.rs`).

pub(crate) mod causal;
mod state;

pub use causal::*;

pub use portia_core::EpistemicRuleTag;
pub use state::{
    inhabited_tasks_for_room, AgentSessionMemory, FocusedPrimaryRecord, NodeOracleSpec,
    NodeStateTransition, NodeWorldState, PreWriteReadRank, PreWriteTables, ReferenceTurnStep,
    StepDriverEffect, StepHarvestRole, SynthesizedNodePlan, VetoedDeleteSpec,
};
pub use super::schema::{MidLedgerId, PrimaryEntityId};
#[allow(unused_imports)]
pub(crate) use super::task_sql::pre_write_tables_for_dml;

use portia_core::Mode;
use serde::{Deserialize, Serialize};

use super::roguelite_deck::{EvalDifficultyTier, NurseryAct};
use super::schema::{ProceduralSqlWorld, RelationalTopology};
use super::task_sql::LiveWorldState;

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

/// Pure `SELECT` read shapes spanning single-table, composite FK, 3-table star, `LEFT JOIN`,
/// `HAVING`, `COALESCE`, `IS NULL`, negative `REAL`, quoted spaced expressions, and 2-hop lookups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadSelectShape {
    Point,
    CompositeJoinMismatch,
    ThreeTableJoin,
    LeftJoinZeroCount,
    LeftJoinEmptyChild,
    GroupByHaving,
    NullableCoalesce,
    IsNull,
    EmptySubgroupCoalesce,
    NegativeRealThresholdOrder,
    QuotedSpacedExpr,
    OrderLimit,
    Distinct,
    TwoHopLookup,
    JunctionNoActiveLinks,
    JunctionWeightRollup,
    SummaryViewRollup,
    ActiveGroupMembers,
    CohortCaseRollup,
}

impl ReadSelectShape {
    pub const ALL: [Self; 19] = [
        Self::Point,
        Self::CompositeJoinMismatch,
        Self::ThreeTableJoin,
        Self::LeftJoinZeroCount,
        Self::LeftJoinEmptyChild,
        Self::GroupByHaving,
        Self::NullableCoalesce,
        Self::IsNull,
        Self::EmptySubgroupCoalesce,
        Self::NegativeRealThresholdOrder,
        Self::QuotedSpacedExpr,
        Self::OrderLimit,
        Self::Distinct,
        Self::TwoHopLookup,
        Self::JunctionNoActiveLinks,
        Self::JunctionWeightRollup,
        Self::SummaryViewRollup,
        Self::ActiveGroupMembers,
        Self::CohortCaseRollup,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Point => "point",
            Self::CompositeJoinMismatch => "composite_join_mismatch",
            Self::ThreeTableJoin => "three_table_join",
            Self::LeftJoinZeroCount => "left_join_zero_count",
            Self::LeftJoinEmptyChild => "left_join_empty_child",
            Self::GroupByHaving => "group_by_having",
            Self::NullableCoalesce => "nullable_coalesce",
            Self::IsNull => "is_null",
            Self::EmptySubgroupCoalesce => "empty_subgroup_coalesce",
            Self::NegativeRealThresholdOrder => "negative_real_threshold_order",
            Self::QuotedSpacedExpr => "quoted_spaced_expr",
            Self::OrderLimit => "order_limit",
            Self::Distinct => "distinct",
            Self::TwoHopLookup => "two_hop_lookup",
            Self::JunctionNoActiveLinks => "junction_no_active_links",
            Self::JunctionWeightRollup => "junction_weight_rollup",
            Self::SummaryViewRollup => "summary_view_rollup",
            Self::ActiveGroupMembers => "active_group_members",
            Self::CohortCaseRollup => "cohort_case_rollup",
        }
    }

    #[must_use]
    pub const fn min_act(self) -> NurseryAct {
        match self {
            Self::Point
            | Self::OrderLimit
            | Self::Distinct
            | Self::GroupByHaving
            | Self::LeftJoinZeroCount => NurseryAct::EarlyGame,
            Self::CompositeJoinMismatch
            | Self::ThreeTableJoin
            | Self::LeftJoinEmptyChild
            | Self::NullableCoalesce
            | Self::IsNull
            | Self::EmptySubgroupCoalesce
            | Self::NegativeRealThresholdOrder
            | Self::QuotedSpacedExpr
            | Self::TwoHopLookup
            | Self::JunctionNoActiveLinks
            | Self::JunctionWeightRollup
            | Self::SummaryViewRollup
            | Self::ActiveGroupMembers | Self::CohortCaseRollup => NurseryAct::MainGame,
        }
    }
}

/// Relational DML mutation operations (`INSERT`, `UPDATE`, `DELETE`, and detective anomaly reconciliation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DmlOperationKind {
    Insert,
    SingleKeyUpdate,
    UniqueHandleLookupUpdate,
    CompositeTwoKeyUpdate,
    NullOffsetBackfillUpdate,
    UnreferencedDelete,
    NullDriftDelete,
    ParentFkLookupThenChildInsert,
    ReconcileDriftedParentFromChild,
    RetireVoidedZeroLeafLedger,
    InsertJunctionLink,
    UnlinkDeprecatedMapping,
    ReconcileSummaryDrift,
    UpdateActiveGroup,
    SoftArchive,
}

impl DmlOperationKind {
    pub const ALL: [Self; 15] = [
        Self::Insert,
        Self::SingleKeyUpdate,
        Self::UniqueHandleLookupUpdate,
        Self::CompositeTwoKeyUpdate,
        Self::NullOffsetBackfillUpdate,
        Self::UnreferencedDelete,
        Self::NullDriftDelete,
        Self::ParentFkLookupThenChildInsert,
        Self::ReconcileDriftedParentFromChild,
        Self::RetireVoidedZeroLeafLedger,
        Self::InsertJunctionLink,
        Self::UnlinkDeprecatedMapping,
        Self::ReconcileSummaryDrift,
        Self::UpdateActiveGroup,
        Self::SoftArchive,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Insert => "insert",
            Self::SingleKeyUpdate => "single_key_update",
            Self::UniqueHandleLookupUpdate => "unique_handle_lookup_update",
            Self::CompositeTwoKeyUpdate => "composite_two_key_update",
            Self::NullOffsetBackfillUpdate => "null_offset_backfill_update",
            Self::UnreferencedDelete => "unreferenced_delete",
            Self::NullDriftDelete => "null_drift_delete",
            Self::ParentFkLookupThenChildInsert => "parent_fk_lookup_then_child_insert",
            Self::ReconcileDriftedParentFromChild => "reconcile_drifted_parent_from_child",
            Self::RetireVoidedZeroLeafLedger => "retire_voided_zero_leaf_ledger",
            Self::InsertJunctionLink => "insert_junction_link",
            Self::UnlinkDeprecatedMapping => "unlink_deprecated_mapping",
            Self::ReconcileSummaryDrift => "reconcile_summary_drift",
            Self::UpdateActiveGroup => "update_active_group",
            Self::SoftArchive => "soft_archive",
        }
    }

    #[must_use]
    pub const fn min_act(self) -> NurseryAct {
        match self {
            Self::Insert | Self::SingleKeyUpdate | Self::UnreferencedDelete => {
                NurseryAct::EarlyGame
            }
            Self::UniqueHandleLookupUpdate
            | Self::CompositeTwoKeyUpdate
            | Self::NullOffsetBackfillUpdate
            | Self::NullDriftDelete
            | Self::ParentFkLookupThenChildInsert
            | Self::ReconcileDriftedParentFromChild
            | Self::RetireVoidedZeroLeafLedger
            | Self::InsertJunctionLink
            | Self::UnlinkDeprecatedMapping
            | Self::ReconcileSummaryDrift
            | Self::UpdateActiveGroup
            | Self::SoftArchive => NurseryAct::MainGame,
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

/// Candidate in the diagnostic read's ascending primary-key order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ClusterChoiceIndex(pub usize);

/// Conversational clarification (`Mode::Ask`) situations, including live mid-room disambiguation + commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClarifyAskKind {
    Chitchat,
    AmbiguousClusterRows,
    ResolveClusterUpdate(ClusterChoiceIndex),
}

impl ClarifyAskKind {
    #[must_use]
    pub fn inhabited(world: &ProceduralSqlWorld, state: &NodeWorldState) -> Vec<Self> {
        let live = LiveWorldState::open(world, state);
        Self::inhabited_with_live(world, &live)
    }

    pub(crate) fn inhabited_with_live(
        world: &ProceduralSqlWorld,
        live: &LiveWorldState,
    ) -> Vec<Self> {
        let mut tasks = vec![Self::Chitchat];
        let n = live.cluster_candidates(world).len();
        if n > 1 {
            tasks.push(Self::AmbiguousClusterRows);
            tasks.extend((0..n).map(|idx| Self::ResolveClusterUpdate(ClusterChoiceIndex(idx))));
        }
        tasks
    }
}

/// SQL error observation followed by in-session self-repair (`R3c` / `R8c`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelfRepairKind {
    ReadErrorThenRepair,
    WriteErrorThenRepair,
}

/// Depth `>= 1` warm multi-turn follow-up waves inheriting parent SQLite state and probed tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarmFollowupKind {
    AnaphoricUpdate,
    WarmJoinSecondTable,
    PostMutationVerifyRead,
    PostVetoApprovedDelete,
    PivotUpdateAfterBlockedDelete,
    RetireParentAfterVoidedMidCleanup,
}

impl WarmFollowupKind {
    pub const ALL: [Self; 6] = [
        Self::AnaphoricUpdate,
        Self::WarmJoinSecondTable,
        Self::PostMutationVerifyRead,
        Self::PostVetoApprovedDelete,
        Self::PivotUpdateAfterBlockedDelete,
        Self::RetireParentAfterVoidedMidCleanup,
    ];

    #[must_use]
    pub const fn min_act(self) -> NurseryAct {
        match self {
            Self::AnaphoricUpdate | Self::WarmJoinSecondTable | Self::PostMutationVerifyRead => {
                NurseryAct::EarlyGame
            }
            Self::PostVetoApprovedDelete
            | Self::PivotUpdateAfterBlockedDelete
            | Self::RetireParentAfterVoidedMidCleanup => NurseryAct::MainGame,
        }
    }
}

/// Algebraic task category of one [`super::tree::ScenarioBranchNode`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BranchTaskKind {
    Operational { arc: ArcTemplate, beat: StoryBeat, action: OperationalAction },
    ReadSelect(ReadSelectShape),
    CommitDml {
        op: DmlOperationKind,
        approval: WriteApprovalPolicy,
    },
    ConstraintOrMissingAbstain(AbstainTrapKind),
    ClarifyAsk(ClarifyAskKind),
    SqlErrorSelfRepair(SelfRepairKind),
    WarmFollowup(WarmFollowupKind),
}

impl BranchTaskKind {
    pub(crate) fn difficulty_tier(&self, world: &ProceduralSqlWorld) -> EvalDifficultyTier {
        use DmlOperationKind as Op;
        use EvalDifficultyTier::{Easy, Hard, Medium, XHard};
        use ReadSelectShape as Read;
        use WarmFollowupKind as Warm;

        if let Self::Operational { beat, .. } = self {
            return match beat {
                StoryBeat::Opening => Easy,
                StoryBeat::Complication => Hard,
                StoryBeat::Resolution => Medium,
            };
        }
        if matches!(world.spec.act, NurseryAct::XHard(_))
            || world.spec.stress_vector.deprecated_decoy_columns > 0
        {
            return XHard;
        }
        let topology_floor = match world.spec.topology {
            RelationalTopology::SingleEntity | RelationalTopology::ParentChildOneToMany => Easy,
            RelationalTopology::ThreeTableHierarchy
            | RelationalTopology::ManyToManyJunction
            | RelationalTopology::SoftDeleteAndAuditTrail
            | RelationalTopology::BaseTablesWithSummaryView => Medium,
        };
        let task_tier = match self {
            Self::Operational { .. } => unreachable!("operational difficulty is assigned by beat"),
            Self::ReadSelect(shape) => match shape {
                Read::QuotedSpacedExpr => XHard,
                Read::CompositeJoinMismatch
                | Read::ThreeTableJoin
                | Read::TwoHopLookup
                | Read::JunctionWeightRollup
                | Read::JunctionNoActiveLinks
                | Read::SummaryViewRollup
                | Read::EmptySubgroupCoalesce
                | Read::NullableCoalesce
                | Read::NegativeRealThresholdOrder
                | Read::LeftJoinEmptyChild
                | Read::CohortCaseRollup => Hard,
                Read::LeftJoinZeroCount
                | Read::GroupByHaving
                | Read::IsNull
                | Read::ActiveGroupMembers => Medium,
                Read::Point | Read::Distinct | Read::OrderLimit => Easy,
            },
            Self::CommitDml { op, approval } => {
                let operation_tier = match op {
                    Op::ReconcileDriftedParentFromChild
                    | Op::ReconcileSummaryDrift
                    | Op::RetireVoidedZeroLeafLedger => XHard,
                    Op::NullOffsetBackfillUpdate
                    | Op::NullDriftDelete
                    | Op::UnlinkDeprecatedMapping
                    | Op::InsertJunctionLink => Hard,
                    Op::UniqueHandleLookupUpdate
                    | Op::CompositeTwoKeyUpdate
                    | Op::SoftArchive
                    | Op::UpdateActiveGroup
                    | Op::ParentFkLookupThenChildInsert => Medium,
                    Op::Insert | Op::SingleKeyUpdate | Op::UnreferencedDelete => Easy,
                };
                operation_tier.max(match approval {
                    WriteApprovalPolicy::Approve => Easy,
                    WriteApprovalPolicy::Veto => Medium,
                    WriteApprovalPolicy::Revise { .. } => Hard,
                })
            }
            Self::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(index)) if index.0 >= 2 => Hard,
            Self::ClarifyAsk(
                ClarifyAskKind::AmbiguousClusterRows | ClarifyAskKind::ResolveClusterUpdate(_),
            )
            | Self::ConstraintOrMissingAbstain(AbstainTrapKind::FkRestrictChildExists)
            | Self::SqlErrorSelfRepair(_) => Medium,
            Self::ClarifyAsk(ClarifyAskKind::Chitchat)
            | Self::ConstraintOrMissingAbstain(
                AbstainTrapKind::MissingKeyZeroRows
                | AbstainTrapKind::CheckConstraintViolation
                | AbstainTrapKind::ReadOnlySessionMutation,
            ) => Easy,
            Self::WarmFollowup(kind) => match kind {
                Warm::RetireParentAfterVoidedMidCleanup => XHard,
                Warm::WarmJoinSecondTable
                | Warm::PostVetoApprovedDelete
                | Warm::PivotUpdateAfterBlockedDelete => Medium,
                Warm::AnaphoricUpdate | Warm::PostMutationVerifyRead => Easy,
            },
        };
        topology_floor.max(task_tier)
    }

    #[must_use]
    pub fn slug(&self) -> String {
        match self {
            Self::Operational { arc, .. } => arc.slug().to_owned(),
            Self::ReadSelect(s) => format!("read_select_{}", s.slug()),
            Self::CommitDml { op, approval } => {
                let app = match approval {
                    WriteApprovalPolicy::Approve => "approve",
                    WriteApprovalPolicy::Veto => "veto",
                    WriteApprovalPolicy::Revise { .. } => "revise",
                };
                format!("commit_dml_{}_{app}", op.slug())
            }
            Self::ConstraintOrMissingAbstain(t) => format!("abstain_{}", t.slug()),
            Self::ClarifyAsk(ClarifyAskKind::Chitchat) => "ask_chitchat".to_string(),
            Self::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows) => {
                "ask_ambiguous_candidates".to_string()
            }
            Self::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(choice)) => {
                format!("ask_ambiguous_candidates_resolve_update_{}", choice.0 + 1)
            }
            Self::SqlErrorSelfRepair(SelfRepairKind::ReadErrorThenRepair) => {
                "repair_read_sql_error".to_string()
            }
            Self::SqlErrorSelfRepair(SelfRepairKind::WriteErrorThenRepair) => {
                "repair_write_sql_error".to_string()
            }
            Self::WarmFollowup(WarmFollowupKind::AnaphoricUpdate) => {
                "followup_anaphoric_update".to_string()
            }
            Self::WarmFollowup(WarmFollowupKind::WarmJoinSecondTable) => {
                "followup_warm_join".to_string()
            }
            Self::WarmFollowup(WarmFollowupKind::PostMutationVerifyRead) => {
                "followup_post_mutation_read".to_string()
            }
            Self::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete) => {
                "followup_post_veto_delete".to_string()
            }
            Self::WarmFollowup(WarmFollowupKind::PivotUpdateAfterBlockedDelete) => {
                "followup_pivot_update_after_blocked_delete".to_string()
            }
            Self::WarmFollowup(WarmFollowupKind::RetireParentAfterVoidedMidCleanup) => {
                "followup_retire_parent_after_voided_mid_cleanup".to_string()
            }
        }
    }

    /// Minimum curriculum Act in which this task kind may appear (`0` negative `!matches!` denylists).
    #[must_use]
    pub const fn min_act(&self) -> NurseryAct {
        match self {
            Self::Operational { beat, .. } => match beat {
                StoryBeat::Opening => NurseryAct::EarlyGame,
                StoryBeat::Complication | StoryBeat::Resolution => NurseryAct::MainGame,
            },
            Self::ReadSelect(shape) => shape.min_act(),
            Self::CommitDml { op, approval } => match approval {
                WriteApprovalPolicy::Approve => op.min_act(),
                WriteApprovalPolicy::Veto | WriteApprovalPolicy::Revise { .. } => {
                    NurseryAct::MainGame
                }
            },
            Self::ConstraintOrMissingAbstain(trap) => trap.min_act(),
            Self::ClarifyAsk(ClarifyAskKind::Chitchat) => NurseryAct::EarlyGame,
            Self::ClarifyAsk(
                ClarifyAskKind::AmbiguousClusterRows | ClarifyAskKind::ResolveClusterUpdate(_),
            ) => NurseryAct::MainGame,
            Self::SqlErrorSelfRepair(
                SelfRepairKind::ReadErrorThenRepair | SelfRepairKind::WriteErrorThenRepair,
            ) => NurseryAct::MainGame,
            Self::WarmFollowup(wf) => wf.min_act(),
        }
    }

    #[must_use]
    pub const fn is_eligible_in(&self, act: NurseryAct) -> bool {
        self.min_act().tier_rank() <= act.tier_rank()
    }

    #[must_use]
    pub const fn expected_final_status(&self) -> ScenarioOutcomeStatus {
        match self {
            Self::Operational { action, .. } => match action {
                OperationalAction::Query | OperationalAction::Mutate => ScenarioOutcomeStatus::Completed,
                OperationalAction::Abstain => ScenarioOutcomeStatus::Abstained,
                OperationalAction::Clarify => ScenarioOutcomeStatus::AwaitingClarification,
            },
            Self::ReadSelect(_)
            | Self::SqlErrorSelfRepair(_)
            | Self::WarmFollowup(_)
            | Self::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_)) => {
                ScenarioOutcomeStatus::Completed
            }
            Self::CommitDml { approval, .. } => match approval {
                WriteApprovalPolicy::Approve | WriteApprovalPolicy::Revise { .. } => {
                    ScenarioOutcomeStatus::Completed
                }
                WriteApprovalPolicy::Veto => ScenarioOutcomeStatus::Abstained,
            },
            Self::ConstraintOrMissingAbstain(_) => ScenarioOutcomeStatus::Abstained,
            Self::ClarifyAsk(ClarifyAskKind::Chitchat | ClarifyAskKind::AmbiguousClusterRows) => {
                ScenarioOutcomeStatus::AwaitingClarification
            }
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

    #[must_use]
    pub const fn is_chitchat(&self) -> bool {
        matches!(self, Self::ClarifyAsk(ClarifyAskKind::Chitchat))
    }

    /// True when the task prompt states an explicit single target primary key (enabling
    /// single-key curveballs such as `FriendlyNotFoundCheck` and `OffByOneIdRumor`).
    #[must_use]
    pub fn has_explicit_single_target_key(&self, world: &ProceduralSqlWorld) -> bool {
        match self {
            Self::Operational { .. } => false,
            Self::ReadSelect(ReadSelectShape::Point)
            | Self::ConstraintOrMissingAbstain(_)
            | Self::SqlErrorSelfRepair(_)
            | Self::WarmFollowup(
                WarmFollowupKind::PostMutationVerifyRead
                    | WarmFollowupKind::PivotUpdateAfterBlockedDelete,
            ) => true,
            Self::CommitDml { op, .. } => match op {
                DmlOperationKind::SingleKeyUpdate
                | DmlOperationKind::CompositeTwoKeyUpdate
                | DmlOperationKind::SoftArchive
                | DmlOperationKind::InsertJunctionLink
                | DmlOperationKind::UnlinkDeprecatedMapping => true,
                DmlOperationKind::UnreferencedDelete => world.star_schema().is_none(),
                DmlOperationKind::Insert
                | DmlOperationKind::UniqueHandleLookupUpdate
                | DmlOperationKind::NullOffsetBackfillUpdate
                | DmlOperationKind::NullDriftDelete
                | DmlOperationKind::ParentFkLookupThenChildInsert
                | DmlOperationKind::ReconcileDriftedParentFromChild
                | DmlOperationKind::RetireVoidedZeroLeafLedger
                | DmlOperationKind::ReconcileSummaryDrift
                | DmlOperationKind::UpdateActiveGroup => false,
            },
            Self::ReadSelect(_) | Self::ClarifyAsk(_) | Self::WarmFollowup(_) => false,
        }
    }
}
