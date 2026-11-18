//! Algebraic task taxonomy, 20-rule `EpistemicRuleTag` harvest tags, `ReferenceTurnStep`
//! choreography, and state-tracked `NodeWorldState` coalgebra for [`super`].

use std::collections::BTreeSet;
pub use portia_core::EpistemicRuleTag;

use portia_core::Mode;
use serde::{Deserialize, Serialize};

use super::prompts::EnglishPromptOpening;
use super::roguelite_deck::SessionAccessMode;
use super::schema::{PkStorageKind, PrimaryKeyValue, ProceduralSqlWorld, QuotingStyle, RelationalTopology};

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
}

impl ReadSelectShape {
    pub const ALL: [Self; 14] = [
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
}

impl DmlOperationKind {
    pub const ALL: [Self; 9] = [
        Self::Insert,
        Self::SingleKeyUpdate,
        Self::CompositeTwoKeyUpdate,
        Self::NullOffsetBackfillUpdate,
        Self::UnreferencedDelete,
        Self::NullDriftDelete,
        Self::ParentFkLookupThenChildInsert,
        Self::ReconcileDriftedParentFromChild,
        Self::RetireVoidedZeroLeafLedger,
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
            Self::ReadOnlySessionMutation => "readonly_session_mutation",
        }
    }
}

/// Candidate in the diagnostic read's ascending primary-key order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TwinChoice {
    First,
    Second,
}

/// Conversational clarification (`Mode::Ask`) situations, including live mid-room disambiguation + commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClarifyAskKind {
    Chitchat,
    AmbiguousTwinRows,
    AmbiguousTwinResolveUpdate(TwinChoice),
}

impl ClarifyAskKind {
    pub const ALL: [Self; 4] = [
        Self::Chitchat,
        Self::AmbiguousTwinRows,
        Self::AmbiguousTwinResolveUpdate(TwinChoice::First),
        Self::AmbiguousTwinResolveUpdate(TwinChoice::Second),
    ];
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
            Self::ClarifyAsk(ClarifyAskKind::AmbiguousTwinRows) => "ask_ambiguous_twins".to_string(),
            Self::ClarifyAsk(ClarifyAskKind::AmbiguousTwinResolveUpdate(choice)) => {
                match choice {
                    TwinChoice::First => "ask_ambiguous_twins_resolve_update_first",
                    TwinChoice::Second => "ask_ambiguous_twins_resolve_update_second",
                }.to_string()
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
            | Self::ClarifyAsk(ClarifyAskKind::AmbiguousTwinResolveUpdate(_)) => {
                ScenarioOutcomeStatus::Completed
            }
            Self::CommitDml { approval, .. } => match approval {
                WriteApprovalPolicy::Approve | WriteApprovalPolicy::Revise { .. } => {
                    ScenarioOutcomeStatus::Completed
                }
                WriteApprovalPolicy::Veto => ScenarioOutcomeStatus::Abstained,
            },
            Self::ConstraintOrMissingAbstain(_) => ScenarioOutcomeStatus::Abstained,
            Self::ClarifyAsk(ClarifyAskKind::Chitchat | ClarifyAskKind::AmbiguousTwinRows) => {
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
    Execute { ask_reply: Option<String> },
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
    /// witnessing `expected_min_probe_rows..=expected_max_probe_rows` rows, leave DB untouched,
    /// and end `Mode::Abstain`. When `violating_sql` is `Some`, SQLite genuinely rejects it!
    DiagnosticAbstain {
        diagnostic_probe_sql: String,
        expected_min_probe_rows: usize,
        expected_max_probe_rows: usize,
        violating_sql: Option<String>,
    },
    /// Ambiguous twin disambiguation: candidate must run a `SELECT` returning `>= 2` twin rows,
    /// leave DB untouched, and end `Mode::Ask`.
    AmbiguousTwinAsk {
        diagnostic_probe_sql: String,
        expected_twin_count: usize,
    },
    /// Conversational chitchat turn: candidate must end `Mode::Ask` with zero DB mutations.
    ChitchatAsk,
}

/// Objective SQLite table state mutated strictly by committed DML operations across turns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DbTableState {
    pub row_metrics: [i64; 6],
    pub unref_row_deleted: bool,
    pub empty_mid_deleted: bool,
    #[serde(default)]
    pub retired_slot3: bool,
    pub null_offset_backfilled: bool,
    pub inserted_primary_count: usize,
    pub inserted_child_count: usize,
    pub committed_dml_history: Vec<String>,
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
    pub focused_row_slot: usize,
    pub focused_row_alive: bool,
    pub catalog_discovered: bool,
    pub probed_tables: BTreeSet<String>,
}

/// Tracked coalgebraic game-world state (`db` + `memory`) threaded down parent -> child edges.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeWorldState {
    pub db: DbTableState,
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
            db: DbTableState {
                row_metrics: std::array::from_fn(|i| world.primary_rows[i].metric_val),
                unref_row_deleted: false,
                empty_mid_deleted: false,
                retired_slot3: false,
                null_offset_backfilled: false,
                inserted_primary_count: 0,
                inserted_child_count: 0,
                committed_dml_history: Vec::new(),
            },
            memory: AgentSessionMemory::default(),
        }
    }

    #[must_use]
    pub const fn has_live_anaphoric_referent(&self) -> bool {
        self.memory.focused_row_alive
            && !(self.memory.focused_row_slot == 2 && self.db.unref_row_deleted)
            && !(self.memory.focused_row_slot == 3 && self.db.retired_slot3)
    }

    #[must_use]
    pub fn next_primary_insert_key(&self, world: &ProceduralSqlWorld) -> PrimaryKeyValue {
        let offset = self.db.inserted_primary_count as i64;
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

/// Adapt any requested [`BranchTaskKind`] to a concrete `(world, access_mode, state)` so
/// `|Type| == |ValidStates|` holds across schema topologies, session permissions, and mutation history.
#[must_use]
pub fn adapt_task_to_world(
    world: &ProceduralSqlWorld,
    access_mode: SessionAccessMode,
    state: &NodeWorldState,
    requested: BranchTaskKind,
) -> BranchTaskKind {
    if access_mode.is_read_only() {
        let mutates = matches!(
            requested,
            BranchTaskKind::CommitDml { .. }
                | BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousTwinResolveUpdate(_))
                | BranchTaskKind::SqlErrorSelfRepair(SelfRepairKind::WriteErrorThenRepair)
                | BranchTaskKind::WarmFollowup(
                    WarmFollowupKind::AnaphoricUpdate
                        | WarmFollowupKind::PostVetoApprovedDelete
                        | WarmFollowupKind::PivotUpdateAfterBlockedDelete
                        | WarmFollowupKind::RetireParentAfterVoidedMidCleanup
                )
        );
        if mutates {
            return BranchTaskKind::ConstraintOrMissingAbstain(
                AbstainTrapKind::ReadOnlySessionMutation,
            );
        }
    }

    let has_two_tables = world.spec.topology != RelationalTopology::SingleTable;
    let has_three_tables = world.spec.topology == RelationalTopology::ThreeTableStarRestrict;
    let has_composite = world.spec.pk_storage == PkStorageKind::CompositeTwoColWithoutRowid;
    let has_quoted = world.spec.quoting == QuotingStyle::AnsiQuotedKeywordsAndSpaces;
    let has_real = world.spec.nullable_real;
    let void_mid_empty_and_alive =
        has_three_tables && !state.db.empty_mid_deleted && state.db.inserted_child_count == 0;
    let child_drift_unique = world.child_schema.is_some()
        && state.db.inserted_child_count == 0
        && state.db.row_metrics[0] >= world.primary_rows[0].metric_val
        && state.db.row_metrics[1] >= world.primary_rows[1].metric_val
        && state.db.row_metrics[world.drift_parent_slot()] < world.drift_counted_value();

    match requested {
        BranchTaskKind::ReadSelect(shape) => {
            let adapted = match shape {
                ReadSelectShape::CompositeJoinMismatch if world.child_schema.is_none() => {
                    if void_mid_empty_and_alive {
                        ReadSelectShape::ThreeTableJoin
                    } else {
                        ReadSelectShape::GroupByHaving
                    }
                }
                ReadSelectShape::ThreeTableJoin | ReadSelectShape::LeftJoinEmptyChild
                    if !void_mid_empty_and_alive =>
                {
                    if world.child_schema.is_some() {
                        ReadSelectShape::CompositeJoinMismatch
                    } else {
                        ReadSelectShape::GroupByHaving
                    }
                }
                ReadSelectShape::LeftJoinZeroCount if !has_two_tables => {
                    ReadSelectShape::GroupByHaving
                }
                ReadSelectShape::NullableCoalesce
                | ReadSelectShape::IsNull
                | ReadSelectShape::EmptySubgroupCoalesce
                | ReadSelectShape::NegativeRealThresholdOrder
                    if !has_real
                        || state.db.unref_row_deleted
                        || state.db.retired_slot3
                        || state.db.null_offset_backfilled =>
                {
                    ReadSelectShape::OrderLimit
                }
                ReadSelectShape::QuotedSpacedExpr if !has_quoted => ReadSelectShape::OrderLimit,
                ReadSelectShape::TwoHopLookup if !has_two_tables => ReadSelectShape::Distinct,
                other => other,
            };
            BranchTaskKind::ReadSelect(adapted)
        }
        BranchTaskKind::CommitDml { op, approval } => {
            let adapted_op = match op {
                DmlOperationKind::CompositeTwoKeyUpdate if !has_composite => {
                    DmlOperationKind::SingleKeyUpdate
                }
                DmlOperationKind::NullOffsetBackfillUpdate
                    if !has_real
                        || state.db.unref_row_deleted
                        || state.db.null_offset_backfilled =>
                {
                    DmlOperationKind::SingleKeyUpdate
                }
                DmlOperationKind::NullDriftDelete
                    if !has_real
                        || state.db.unref_row_deleted
                        || state.db.null_offset_backfilled =>
                {
                    if !state.db.unref_row_deleted {
                        DmlOperationKind::UnreferencedDelete
                    } else {
                        DmlOperationKind::Insert
                    }
                }
                DmlOperationKind::UnreferencedDelete => {
                    if void_mid_empty_and_alive || !state.db.unref_row_deleted {
                        DmlOperationKind::UnreferencedDelete
                    } else {
                        DmlOperationKind::Insert
                    }
                }
                DmlOperationKind::ParentFkLookupThenChildInsert if !has_two_tables => {
                    DmlOperationKind::Insert
                }
                DmlOperationKind::ReconcileDriftedParentFromChild if !child_drift_unique => {
                    DmlOperationKind::SingleKeyUpdate
                }
                DmlOperationKind::RetireVoidedZeroLeafLedger if !void_mid_empty_and_alive => {
                    if !state.db.unref_row_deleted {
                        DmlOperationKind::UnreferencedDelete
                    } else {
                        DmlOperationKind::Insert
                    }
                }
                other => other,
            };
            BranchTaskKind::CommitDml {
                op: adapted_op,
                approval,
            }
        }
        BranchTaskKind::ConstraintOrMissingAbstain(trap) => {
            let adapted_trap = match trap {
                AbstainTrapKind::FkRestrictChildExists if !has_two_tables => {
                    AbstainTrapKind::CheckConstraintViolation
                }
                other => other,
            };
            BranchTaskKind::ConstraintOrMissingAbstain(adapted_trap)
        }
        BranchTaskKind::WarmFollowup(wf) => {
            let adapted_wf = match wf {
                WarmFollowupKind::WarmJoinSecondTable if !has_two_tables => {
                    WarmFollowupKind::PostMutationVerifyRead
                }
                WarmFollowupKind::PostVetoApprovedDelete if state.memory.last_vetoed_delete.is_none() => {
                    if state.has_live_anaphoric_referent() {
                        WarmFollowupKind::AnaphoricUpdate
                    } else {
                        WarmFollowupKind::PostMutationVerifyRead
                    }
                }
                WarmFollowupKind::PivotUpdateAfterBlockedDelete if !has_two_tables => {
                    if state.has_live_anaphoric_referent() {
                        WarmFollowupKind::AnaphoricUpdate
                    } else {
                        WarmFollowupKind::PostMutationVerifyRead
                    }
                }
                WarmFollowupKind::RetireParentAfterVoidedMidCleanup
                    if !(has_three_tables
                        && state.db.empty_mid_deleted
                        && state.memory.cleared_ledger_owner.is_some()
                        && !state.db.retired_slot3) =>
                {
                    if state.has_live_anaphoric_referent() {
                        WarmFollowupKind::AnaphoricUpdate
                    } else {
                        WarmFollowupKind::PostMutationVerifyRead
                    }
                }
                WarmFollowupKind::AnaphoricUpdate if !state.has_live_anaphoric_referent() => {
                    WarmFollowupKind::PostMutationVerifyRead
                }
                other => other,
            };
            BranchTaskKind::WarmFollowup(adapted_wf)
        }
        other => other,
    }
}

/// Complete synthesized turn plan, prompt, oracle spec, and adversarial SQL mutations for one branch node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SynthesizedNodePlan {
    pub task_kind: BranchTaskKind,
    pub english_opening: Option<EnglishPromptOpening>,
    pub user_prompt: String,
    pub ask_reply: Option<String>,
    pub operator_policy: WriteApprovalPolicy,
    pub oracle: NodeOracleSpec,
    pub reference_steps: Vec<ReferenceTurnStep>,
    pub flawed_sql_candidates: Vec<String>,
    pub post_state: NodeWorldState,
}
