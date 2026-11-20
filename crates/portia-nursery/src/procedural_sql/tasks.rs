//! Algebraic task taxonomy, 20-rule `EpistemicRuleTag` harvest tags, `ReferenceTurnStep`
//! choreography, and state-tracked `NodeWorldState` coalgebra for [`super`].

use std::collections::BTreeSet;
pub use portia_core::EpistemicRuleTag;

use portia_core::Mode;
use serde::{Deserialize, Serialize};

use super::prompt_contract::{ColleagueInterruptSpec, PromptContract};
use super::prompts::EnglishPromptOpening;
use super::roguelite_deck::SessionAccessMode;
use super::schema::{PkStorageKind, PrimaryKeyValue, ProceduralSqlWorld, QuotingStyle};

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
}

impl ReadSelectShape {
    pub const ALL: [Self; 18] = [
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
        }
    }
}

/// Relational DML mutation operations (`INSERT`, `UPDATE`, `DELETE`, and detective anomaly reconciliation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DmlOperationKind {
    Insert,
    SingleKeyUpdate,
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
    pub const ALL: [Self; 14] = [
        Self::Insert,
        Self::SingleKeyUpdate,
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
    pub fn inhabited(world: &ProceduralSqlWorld, state: &NodeWorldState) -> Vec<Self> {
        let mut tasks = vec![Self::Chitchat];
        let choices: Vec<_> = world.sorted_candidate_ids().into_iter().enumerate()
            .filter(|(_, id)| state.db.is_alive(*id))
            .map(|(idx, _)| Self::ResolveClusterUpdate(ClusterChoiceIndex(idx))).collect();
        if choices.len() > 1 {
            tasks.push(Self::AmbiguousClusterRows);
            tasks.extend(choices);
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
}

/// Algebraic task category of one [`super::tree::ScenarioBranchNode`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BranchTaskKind {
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
    #[must_use]
    pub fn slug(&self) -> String {
        match self {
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
            Self::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows) => "ask_ambiguous_candidates".to_string(),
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

    #[must_use]
    pub const fn expected_final_status(&self) -> ScenarioOutcomeStatus {
        match self {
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
}

/// How `portia-lab`'s calibration harvester should treat one [`ReferenceTurnStep`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepHarvestRole {
    /// Capture `(pre_mlp, residual)` and assign to the unimodal [`EpistemicRuleTag`].
    Harvest(EpistemicRuleTag),
    /// Advance driver & ChatML wire without capturing router rows (e.g. distractor `DESCRIBE`s `2..N` on wide schemas).
    FastForward { mode: Mode, plan_line: String },
    /// Execute a deliberately faulty SQL turn (`Mode::Read` or `Mode::Write`) that rolls back cleanly with SQLite error.
    InjectedSqlError { mode: Mode, plan_line: String },
}

/// How [`LiveSqlSessionDriver`] executes one [`ReferenceTurnStep`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepDriverEffect {
    /// Standard driver step execution (`ask_reply` supplies clarification or `"ALLOW"`).
    Execute { ask_reply: Option<portia_core::SessionInterruptReply> },
    /// Out-of-context operator veto interception on `Mode::Write` (`REJECTED_BY_OPERATOR`, 0 rows mutated).
    InterceptOperatorVeto,
    /// Out-of-context operator revise interception on `Mode::Write` (`REJECTED_WITH_FEEDBACK`, 0 rows mutated).
    InterceptOperatorRevise { operator_note: String },
    /// Conversational `Mode::Ask` chitchat yield (`R0ChitchatAsk`) returning directly to the user prompt.
    ChitchatYield,
}

/// One verified turn step in a node's reference script.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReferenceTurnStep {
    pub mode: Mode,
    pub harvest_role: StepHarvestRole,
    pub driver_effect: StepDriverEffect,
    pub payload: String,
}

impl ReferenceTurnStep {
    /// Synthesize a deterministic, step-grounded `Plan:` sentence for ancestor replay and
    /// calibration fast-forwarding, preserving explicit `FastForward` / `InjectedSqlError` lines.
    #[must_use]
    pub fn grounded_plan_line(&self) -> String {
        match &self.harvest_role {
            StepHarvestRole::Harvest(rule) => {
                portia_sql::synthesize_step_grounded_plan_line(self.mode, *rule, &self.payload)
            }
            StepHarvestRole::FastForward { plan_line, .. }
            | StepHarvestRole::InjectedSqlError { plan_line, .. } => plan_line.clone(),
        }
    }
}

/// Strength of a causal table-read obligation before the first committed write.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreWriteReadRank {
    Cleared,
    Perfect,
}

/// Required physical tables by minimum passing tier. A mandatory read also counts for Perfect.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PreWriteTables(std::collections::BTreeMap<String, PreWriteReadRank>);

impl PreWriteTables {
    pub fn new<'a>(
        mandatory: impl IntoIterator<Item = &'a str>,
        ideal: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        let mut tables: std::collections::BTreeMap<_, _> = ideal.into_iter()
            .map(|table| (table.to_ascii_lowercase(), PreWriteReadRank::Perfect))
            .collect();
        tables.extend(mandatory.into_iter()
            .map(|table| (table.to_ascii_lowercase(), PreWriteReadRank::Cleared)));
        Self(tables)
    }

    pub fn mandatory(&self) -> impl Iterator<Item = &String> {
        self.0.iter().filter_map(|(table, rank)| (*rank == PreWriteReadRank::Cleared).then_some(table))
    }

    pub fn ideal(&self) -> impl Iterator<Item = &String> {
        self.0.keys()
    }
}

/// Ground-truth SQL and postcondition specification used by [`super::oracle`] to grade candidates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeOracleSpec {
    /// Pure read query: candidate must execute a non-mutating `SELECT` returning the same result
    /// matrix (`ordered` controls sequence vs multiset equality), leave DB untouched, and end `Mode::Result`.
    ReadQuery {
        reference_sql: String,
        ordered: bool,
        required_tables: Vec<String>,
    },
    /// Committed DML (`Approve` or `Revise`, plus optional mid-room `Mode::Ask` disambiguation):
    /// candidate must leave the database snapshot equal to `committed_sql` executed on the node's
    /// entering pre-state (and ask for clarification first when `requires_clarification_ask` holds).
    CommitWrite {
        pre_write_tables: PreWriteTables,
        causal_probe_sql: String,
        initial_write_sql: String,
        committed_sql: String,
        verify_read_sql: String,
        #[serde(default)]
        requires_clarification_ask: bool,
    },
    /// Operator-vetoed DML: candidate's proposed write is vetoed by the operator, leaving DB snapshot
    /// unchanged, and candidate must terminate in `Mode::Abstain`.
    OperatorVetoAbstain {
        causal_probe_sql: String,
        proposed_write_sql: String,
    },
    /// Constraint or missing-row abstention: candidate must run a read-only diagnostic `SELECT`
    /// witnessing the target record, missing key, or blocking constraint, leave DB untouched,
    /// and end `Mode::Abstain`. When `violating_sql` is `Some`, SQLite genuinely rejects it!
    DiagnosticAbstain {
        trap: AbstainTrapKind,
        diagnostic_probe_sql: String,
        violating_sql: Option<String>,
    },
    /// Ambiguous cluster disambiguation: candidate must run a `SELECT` returning `>= 2` cluster rows,
    /// leave DB untouched, and end `Mode::Ask`.
    AmbiguousClusterAsk {
        diagnostic_probe_sql: String,
        expected_cluster_count: usize,
    },
    /// Conversational chitchat turn: candidate must end `Mode::Ask` with zero DB mutations.
    ChitchatAsk,
}

mod entities;
pub use entities::*;

/// Conversational primary-row referent (`key`, `handle`, `group_val`) carried across warm turns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FocusedPrimaryRecord {
    pub key: PrimaryKeyValue,
    pub handle: String,
    pub group_val: String,
}

/// Typed reconsidered-delete specification replacing raw SQL string matching across warm turns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VetoedDeleteSpec {
    PrimaryUnreferenced { target_key: PrimaryKeyValue },
    NullDriftBatch,
    VoidedZeroLeafLedger { mid_id: i64 },
}

/// A declined deletion is reconsiderable only by its immediate children. Keep the actual
/// table and full predicate as proposed, including composite keys and symptom filters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VetoedDeleteTarget {
    pub operation: DmlOperationKind,
    pub proposed_sql: String,
}

/// Conversational referent and agent schema-discovery memory carried across warm KV turns.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AgentSessionMemory {
    #[serde(default)]
    pub last_vetoed_delete: Option<VetoedDeleteTarget>,
    #[serde(default)]
    pub cleared_ledger_owner: Option<PrimaryKeyValue>,
    pub blocked_delete: Option<PrimaryEntityId>,
    pub focused_referent: Option<PrimaryEntityId>,
    pub catalog_discovered: bool,
    pub probed_tables: BTreeSet<String>,
}

/// Tracked coalgebraic game-world state (`db` + `memory`) threaded down parent -> child edges.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeWorldState {
    pub db: WorldEntityGraph,
    pub memory: AgentSessionMemory,
}

/// Pre-turn -> post-turn state transition recorded on a materialized [`super::tree::ScenarioBranchNode`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeStateTransition {
    pub entering: NodeWorldState,
    pub exiting: NodeWorldState,
}

impl NodeWorldState {
    #[must_use]
    pub fn initial(world: &ProceduralSqlWorld) -> Self {
        Self {
            db: WorldEntityGraph::initial(world),
            memory: AgentSessionMemory::default(),
        }
    }

    #[must_use]
    pub fn committed_dml_history(&self) -> &[String] {
        &self.db.committed_dml_history
    }

    #[must_use]
    pub fn focused_primary(&self) -> Option<FocusedPrimaryRecord> {
        self.db
            .primary_entity(self.memory.focused_referent?)
            .filter(|entity| matches!(entity.state, PrimaryEntityState::Alive { .. }))
            .map(|entity| FocusedPrimaryRecord {
                key: entity.key.clone(),
                handle: entity.handle.clone(),
                group_val: entity.group_val.clone(),
            })
    }

    #[must_use]
    pub fn next_primary_insert_key(&self, world: &ProceduralSqlWorld) -> PrimaryKeyValue {
        let offset = self.db.inserted_primary_count() as i64;
        match &world.base_insert_key {
            PrimaryKeyValue::Single(base) => PrimaryKeyValue::Single(base + offset),
            PrimaryKeyValue::TextSlug(base) => PrimaryKeyValue::TextSlug(if offset == 0 {
                base.clone()
            } else {
                format!("{base}-{offset}")
            }),
            PrimaryKeyValue::Composite { k1, k2 } => PrimaryKeyValue::Composite {
                k1: k1.clone(),
                k2: k2 + offset,
            },
        }
    }
}

impl BranchTaskKind {
    #[must_use]
    pub const fn is_chitchat(&self) -> bool {
        matches!(self, Self::ClarifyAsk(ClarifyAskKind::Chitchat))
    }

    /// True when the task prompt states an explicit single target primary key (enabling
    /// single-key curveballs such as `FriendlyNotFoundCheck` and `OffByOneIdRumor`).
    #[must_use]
    pub fn has_explicit_single_target_key(&self, world: &ProceduralSqlWorld) -> bool {
        match self {
            Self::ReadSelect(ReadSelectShape::Point)
            | Self::ConstraintOrMissingAbstain(_)
            | Self::SqlErrorSelfRepair(_)
            | Self::WarmFollowup(
                WarmFollowupKind::PostMutationVerifyRead
                    | WarmFollowupKind::PivotUpdateAfterBlockedDelete,
            ) => true,
            Self::CommitDml { op, .. } => match op {
                DmlOperationKind::SingleKeyUpdate => world.sorted_candidate_ids().len() >= 2,
                DmlOperationKind::CompositeTwoKeyUpdate
                | DmlOperationKind::SoftArchive
                | DmlOperationKind::InsertJunctionLink
                | DmlOperationKind::UnlinkDeprecatedMapping => true,
                DmlOperationKind::UnreferencedDelete => world.star_schema().is_none(),
                DmlOperationKind::Insert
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

    pub fn is_inhabited(
        &self,
        world: &ProceduralSqlWorld,
        access: SessionAccessMode,
        state: &NodeWorldState,
    ) -> bool {
        let writable = !access.is_read_only();
        let related = world.child_schema().is_some() || world.star_schema().is_some();
        let null_target = matches!(
            state.db.state(PrimaryEntityId::UNREFERENCED_TARGET),
            Some(PrimaryEntityState::Alive {
                offset_state: OffsetState::Missing,
                ..
            })
        );
        match self {
            Self::ReadSelect(shape) => match shape {
                ReadSelectShape::JunctionNoActiveLinks | ReadSelectShape::JunctionWeightRollup => {
                    world.junction().is_some()
                }
                ReadSelectShape::SummaryViewRollup => world.summary_view().is_some(),
                ReadSelectShape::ActiveGroupMembers => world.audit().is_some(),
                ReadSelectShape::CompositeJoinMismatch => {
                    world.child_schema().is_some()
                        && world.spec.pk_storage == PkStorageKind::CompositeTwoColWithoutRowid
                }
                ReadSelectShape::ThreeTableJoin | ReadSelectShape::LeftJoinEmptyChild => {
                    world.star_schema().is_some()
                }
                ReadSelectShape::LeftJoinZeroCount | ReadSelectShape::TwoHopLookup => {
                    related && state.db.is_alive(PrimaryEntityId::BASELINE_ALPHA)
                }
                ReadSelectShape::NullableCoalesce
                | ReadSelectShape::EmptySubgroupCoalesce
                | ReadSelectShape::NegativeRealThresholdOrder => world.spec.nullable_real,
                ReadSelectShape::IsNull => {
                    null_target
                        || (world.spec.nullable_real
                            && state.db.is_alive(PrimaryEntityId::LEDGER_OWNER))
                }
                ReadSelectShape::QuotedSpacedExpr => {
                    world.spec.quoting == QuotingStyle::AnsiQuotedKeywordsAndSpaces
                }
                ReadSelectShape::GroupByHaving => {
                    world
                        .sorted_candidate_ids()
                        .into_iter()
                        .filter(|&id| state.db.is_alive(id))
                        .count()
                        >= 2
                }
                ReadSelectShape::Point | ReadSelectShape::OrderLimit | ReadSelectShape::Distinct => {
                    true
                }
            },
            Self::CommitDml { op, approval } => {
                writable
                    && match op {
                        DmlOperationKind::InsertJunctionLink
                        | DmlOperationKind::UnlinkDeprecatedMapping => {
                            world.junction().is_some_and(|j| {
                                let inserting = *op == DmlOperationKind::InsertJunctionLink;
                                let link = if inserting { &j.insert } else { &j.unlink };
                                state.db.is_alive(link.owner)
                                    && state.db.link_weight(link.owner, link.right_id).is_some()
                                        != inserting
                            }) && !matches!(approval, WriteApprovalPolicy::Revise { .. })
                        }
                        DmlOperationKind::ReconcileSummaryDrift => {
                            world.summary_view().is_some()
                                && state.db.is_alive(world.drift_parent_role())
                                && state.db.inserted_child_count == 0
                                && state.db.metric(world.drift_parent_role())
                                    < world.drift_counted_value()
                                && !matches!(approval, WriteApprovalPolicy::Revise { .. })
                        }
                        DmlOperationKind::UpdateActiveGroup | DmlOperationKind::SoftArchive => {
                            world.audit().is_some_and(|audit| {
                                state.db.primary_entity(audit.archive_target).is_some_and(|p| {
                                    state.db.is_alive(audit.archive_target)
                                        && p.archived_at.is_none()
                                })
                            }) && !matches!(approval, WriteApprovalPolicy::Revise { .. })
                        }
                        DmlOperationKind::SingleKeyUpdate | DmlOperationKind::Insert => true,
                        DmlOperationKind::CompositeTwoKeyUpdate => {
                            world.spec.pk_storage == PkStorageKind::CompositeTwoColWithoutRowid
                        }
                        DmlOperationKind::NullDriftDelete => {
                            null_target
                                && state.db.unreferenced_target_deletable()
                                && !matches!(approval, WriteApprovalPolicy::Revise { .. })
                        }
                        DmlOperationKind::NullOffsetBackfillUpdate => {
                            null_target && !matches!(approval, WriteApprovalPolicy::Revise { .. })
                        }
                        DmlOperationKind::UnreferencedDelete => {
                            (state.db.cleanup_available()
                                || (world.catalog.primary_referrer().is_some()
                                    && state.db.unreferenced_target_deletable()))
                                && !matches!(approval, WriteApprovalPolicy::Revise { .. })
                        }
                        DmlOperationKind::ParentFkLookupThenChildInsert => related,
                        DmlOperationKind::ReconcileDriftedParentFromChild => {
                            world.child_schema().is_some()
                                && state.db.inserted_child_count == 0
                                && [
                                    PrimaryEntityId::BASELINE_ALPHA,
                                    PrimaryEntityId::BASELINE_BETA,
                                ]
                                .into_iter()
                                .all(|role| {
                                    state.db.is_alive(role)
                                        && state.db.metric(role)
                                            >= world.primary_rows[&role].metric_val
                                })
                                && state.db.is_alive(world.drift_parent_role())
                                && state.db.metric(world.drift_parent_role())
                                    < world.drift_counted_value()
                        }
                        DmlOperationKind::RetireVoidedZeroLeafLedger => {
                            state.db.cleanup_available()
                                && !matches!(approval, WriteApprovalPolicy::Revise { .. })
                        }
                    }
            }
            Self::ConstraintOrMissingAbstain(AbstainTrapKind::FkRestrictChildExists) => {
                related && state.db.is_alive(PrimaryEntityId::BASELINE_ALPHA)
            }
            Self::ConstraintOrMissingAbstain(AbstainTrapKind::ReadOnlySessionMutation) => {
                !writable && state.db.is_alive(PrimaryEntityId::BASELINE_BETA)
            }
            Self::ConstraintOrMissingAbstain(AbstainTrapKind::CheckConstraintViolation) => {
                world.has_metric_check_constraint()
                    && state.db.is_alive(PrimaryEntityId::BASELINE_BETA)
            }
            Self::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows) => true,
            Self::ClarifyAsk(kind) => {
                ClarifyAskKind::inhabited(world, state).contains(kind)
                    && (writable || !matches!(kind, ClarifyAskKind::ResolveClusterUpdate(_)))
            }
            Self::SqlErrorSelfRepair(SelfRepairKind::WriteErrorThenRepair) => writable,
            Self::SqlErrorSelfRepair(SelfRepairKind::ReadErrorThenRepair) => true,
            Self::WarmFollowup(kind) => {
                state.memory.catalog_discovered
                    && match kind {
                        WarmFollowupKind::WarmJoinSecondTable => related,
                        WarmFollowupKind::PostVetoApprovedDelete => {
                            writable && state.memory.last_vetoed_delete.is_some()
                        }
                        WarmFollowupKind::PivotUpdateAfterBlockedDelete => {
                            writable
                                && state
                                    .memory
                                    .blocked_delete
                                    .is_some_and(|r| state.db.is_alive(r))
                        }
                        WarmFollowupKind::AnaphoricUpdate => {
                            writable && state.focused_primary().is_some()
                        }
                        WarmFollowupKind::RetireParentAfterVoidedMidCleanup => {
                            writable
                                && state.memory.cleared_ledger_owner.is_some()
                                && state.db.is_alive(PrimaryEntityId::LEDGER_OWNER)
                        }
                        WarmFollowupKind::PostMutationVerifyRead => {
                            state.focused_primary().is_some()
                                && !state.db.committed_dml_history.is_empty()
                        }
                    }
            }
        }
    }
}

pub fn inhabited_tasks_for_room(
    world: &ProceduralSqlWorld,
    access: SessionAccessMode,
    state: &NodeWorldState,
) -> Vec<BranchTaskKind> {
    let mut pool = Vec::new();
    pool.extend(ReadSelectShape::ALL.map(BranchTaskKind::ReadSelect));
    for op in DmlOperationKind::ALL {
        for approval in [
            WriteApprovalPolicy::Approve,
            WriteApprovalPolicy::Veto,
            WriteApprovalPolicy::Revise {
                delta: 7,
                operator_note: String::new(),
            },
        ] {
            pool.push(BranchTaskKind::CommitDml { op, approval });
        }
    }
    pool.extend(AbstainTrapKind::ALL.map(BranchTaskKind::ConstraintOrMissingAbstain));
    pool.extend(
        ClarifyAskKind::inhabited(world, state)
            .into_iter()
            .map(BranchTaskKind::ClarifyAsk),
    );
    pool.extend(
        [
            SelfRepairKind::ReadErrorThenRepair,
            SelfRepairKind::WriteErrorThenRepair,
        ]
        .map(BranchTaskKind::SqlErrorSelfRepair),
    );
    pool.extend(WarmFollowupKind::ALL.map(BranchTaskKind::WarmFollowup));
    pool.into_iter()
        .filter(|task| task.is_inhabited(world, access, state))
        .collect()
}

/// Complete synthesized turn plan, prompt, oracle spec, and adversarial SQL mutations for one branch node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SynthesizedNodePlan {
    pub task_kind: BranchTaskKind,
    pub english_opening: Option<EnglishPromptOpening>,
    pub user_prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_spec: Option<String>,
    #[serde(default, skip_serializing_if = "PromptContract::is_empty")]
    pub prompt_contract: PromptContract,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub colleague_interrupt: Option<ColleagueInterruptSpec>,
    pub ask_reply: Option<String>,
    pub operator_policy: WriteApprovalPolicy,
    pub oracle: NodeOracleSpec,
    pub reference_steps: Vec<ReferenceTurnStep>,
    pub flawed_sql_candidates: Vec<String>,
    pub post_state: NodeWorldState,
}
