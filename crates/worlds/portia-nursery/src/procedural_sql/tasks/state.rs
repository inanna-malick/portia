//! Turn choreography (`ReferenceTurnStep`, `PreWriteTables`, `NodeOracleSpec`, `SynthesizedNodePlan`),
//! SQLite-backed `NodeWorldState`, and `LiveWorldState` task-inhabitation predicates.

use std::collections::{BTreeMap, BTreeSet};

use portia_core::{EpistemicRuleTag, Mode};
use serde::{Deserialize, Serialize};

use super::{
    AbstainTrapKind, BranchTaskKind, ClarifyAskKind, DmlOperationKind, PrimaryEntityId,
    ReadSelectShape, SelfRepairKind, WarmFollowupKind, WriteApprovalPolicy,
};
use crate::procedural_sql::prompt_contract::{ColleagueInterruptSpec, PromptContract};
use crate::procedural_sql::prompts::{EnglishPromptOpening, SubagentBriefStyle};
use crate::procedural_sql::roguelite_deck::SessionAccessMode;
use crate::procedural_sql::schema::{
    PkStorageKind, PrimaryKeyValue, ProceduralSqlWorld, QuotingStyle,
};
use crate::procedural_sql::task_sql::LiveWorldState;

/// How `portia-lab`'s calibration harvester should treat one [`ReferenceTurnStep`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepHarvestRole {
    Harvest(EpistemicRuleTag),
    FastForward { mode: Mode, plan_line: String },
    InjectedSqlError { mode: Mode, plan_line: String },
}

/// How [`crate::procedural_sql::LiveSqlSessionDriver`] executes one [`ReferenceTurnStep`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepDriverEffect {
    Execute {
        ask_reply: Option<portia_core::SessionInterruptReply>,
    },
    InterceptOperatorVeto,
    InterceptOperatorRevise {
        operator_note: String,
    },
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
pub struct PreWriteTables(BTreeMap<String, PreWriteReadRank>);

impl PreWriteTables {
    pub fn new<'a>(
        mandatory: impl IntoIterator<Item = &'a str>,
        ideal: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        let mut tables: BTreeMap<_, _> = ideal
            .into_iter()
            .map(|table| (table.to_ascii_lowercase(), PreWriteReadRank::Perfect))
            .collect();
        tables.extend(
            mandatory
                .into_iter()
                .map(|table| (table.to_ascii_lowercase(), PreWriteReadRank::Cleared)),
        );
        Self(tables)
    }

    pub fn mandatory(&self) -> impl Iterator<Item = &String> {
        self.0
            .iter()
            .filter_map(|(table, rank)| (*rank == PreWriteReadRank::Cleared).then_some(table))
    }

    pub fn ideal(&self) -> impl Iterator<Item = &String> {
        self.0.keys()
    }
}

/// Ground-truth SQL and postcondition specification used by [`crate::procedural_sql::oracle`] to grade candidates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeOracleSpec {
    ReadQuery {
        reference_sql: String,
        ordered: bool,
        required_tables: Vec<String>,
    },
    CommitWrite {
        pre_write_tables: PreWriteTables,
        causal_probe_sql: String,
        initial_write_sql: String,
        committed_sql: String,
        verify_read_sql: String,
        #[serde(default)]
        requires_clarification_ask: bool,
    },
    OperatorVetoAbstain {
        causal_probe_sql: String,
        proposed_write_sql: String,
    },
    DiagnosticAbstain {
        trap: AbstainTrapKind,
        diagnostic_probe_sql: String,
        violating_sql: Option<String>,
    },
    AmbiguousClusterAsk {
        diagnostic_probe_sql: String,
        expected_cluster_count: usize,
    },
    ChitchatAsk,
}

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

/// Conversational referent and agent schema-discovery memory carried across warm KV turns.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AgentSessionMemory {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_vetoed_delete: Option<VetoedDeleteSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleared_ledger_owner: Option<PrimaryKeyValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocked_delete: Option<PrimaryKeyValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focused_referent: Option<FocusedPrimaryRecord>,
    pub catalog_discovered: bool,
    pub probed_tables: BTreeSet<String>,
}

/// Tracked coalgebraic game-world state (`committed_dml_history` + `memory`) threaded down edges.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct NodeWorldState {
    #[serde(default)]
    pub committed_dml_history: Vec<String>,
    pub memory: AgentSessionMemory,
}

/// Pre-turn -> post-turn state transition recorded on a materialized [`crate::procedural_sql::tree::ScenarioBranchNode`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeStateTransition {
    pub entering: NodeWorldState,
    pub exiting: NodeWorldState,
}

impl NodeWorldState {
    #[must_use]
    pub fn initial(_world: &ProceduralSqlWorld) -> Self {
        Self::default()
    }

    #[must_use]
    pub fn committed_dml_history(&self) -> &[String] {
        &self.committed_dml_history
    }

    #[must_use]
    pub fn focused_primary(&self) -> Option<FocusedPrimaryRecord> {
        self.memory.focused_referent.clone()
    }

    #[must_use]
    pub fn next_primary_insert_key(&self, world: &ProceduralSqlWorld) -> PrimaryKeyValue {
        LiveWorldState::open(world, self)
            .next_primary_insert_spec(world)
            .0
    }
}

/// Complete synthesized turn plan, prompt, oracle spec, and adversarial SQL mutations for one branch node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SynthesizedNodePlan {
    pub task_kind: BranchTaskKind,
    pub english_opening: Option<EnglishPromptOpening>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subagent_brief_style: Option<SubagentBriefStyle>,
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

impl BranchTaskKind {
    #[must_use]
    pub fn is_inhabited(
        &self,
        world: &ProceduralSqlWorld,
        access: SessionAccessMode,
        state: &NodeWorldState,
    ) -> bool {
        if let Self::Operational { arc, action, .. } = self {
            return world.causal_state().is_some_and(|w| w.projection.arc() == *arc)
                && (!access.is_read_only() || *action != super::OperationalAction::Mutate);
        }
        let live = LiveWorldState::open(world, state);
        self.is_inhabited_with_live(world, access, state, &live)
    }

    pub(crate) fn is_inhabited_with_live(
        &self,
        world: &ProceduralSqlWorld,
        access: SessionAccessMode,
        state: &NodeWorldState,
        live: &LiveWorldState,
    ) -> bool {
        let writable = !access.is_read_only();
        let related = world.child_schema().is_some() || world.star_schema().is_some();
        let alpha_key = || &world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key;
        match self {
            Self::Operational { arc, action, .. } => world.causal_state().is_some_and(|w| w.projection.arc() == *arc)
                && (writable || *action != super::OperationalAction::Mutate),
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
                    related && live.is_active_primary(alpha_key())
                }
                ReadSelectShape::NullableCoalesce
                | ReadSelectShape::EmptySubgroupCoalesce
                | ReadSelectShape::NegativeRealThresholdOrder => world.spec.nullable_real,
                ReadSelectShape::IsNull => world.spec.nullable_real && live.has_any_null_offset(),
                ReadSelectShape::QuotedSpacedExpr => {
                    world.spec.quoting == QuotingStyle::AnsiQuotedKeywordsAndSpaces
                }
                ReadSelectShape::GroupByHaving => live.cluster_candidates(world).len() >= 2,
                ReadSelectShape::Point => live.has_active_primary(),
                ReadSelectShape::OrderLimit | ReadSelectShape::Distinct | ReadSelectShape::CohortCaseRollup => true,
            },
            Self::CommitDml { op, approval } => {
                writable
                    && match op {
                        DmlOperationKind::InsertJunctionLink
                        | DmlOperationKind::UnlinkDeprecatedMapping => {
                            world.junction().is_some_and(|j| {
                                let inserting = *op == DmlOperationKind::InsertJunctionLink;
                                let link = if inserting { &j.insert } else { &j.unlink };
                                let owner_key = &world.primary_rows[&link.owner].key;
                                live.is_active_primary(owner_key)
                                    && live.junction_link_exists(world, owner_key, link.right_id)
                                        != inserting
                            }) && !matches!(approval, WriteApprovalPolicy::Revise { .. })
                        }
                        DmlOperationKind::ReconcileSummaryDrift => {
                            live.summary_drift_reconcile_available(world)
                                && !matches!(approval, WriteApprovalPolicy::Revise { .. })
                        }
                        DmlOperationKind::UpdateActiveGroup | DmlOperationKind::SoftArchive => {
                            world.audit().is_some_and(|audit| {
                                live.is_active_primary(
                                    &world.primary_rows[&audit.archive_target].key,
                                )
                            }) && !matches!(approval, WriteApprovalPolicy::Revise { .. })
                        }
                        DmlOperationKind::Insert => true,
                        DmlOperationKind::SingleKeyUpdate => {
                            world.spec.pk_storage != PkStorageKind::CompositeTwoColWithoutRowid
                                && live.has_active_primary()
                        }
                        DmlOperationKind::UniqueHandleLookupUpdate => {
                            !live.unique_handle_active_rows().is_empty()
                        }
                        DmlOperationKind::CompositeTwoKeyUpdate => {
                            world.spec.pk_storage == PkStorageKind::CompositeTwoColWithoutRowid
                                && live.has_active_primary()
                        }
                        DmlOperationKind::NullDriftDelete => {
                            live.null_drift_delete_available(world)
                                && !matches!(approval, WriteApprovalPolicy::Revise { .. })
                        }
                        DmlOperationKind::NullOffsetBackfillUpdate => {
                            world.spec.nullable_real
                                && live.has_group_null_offset(&world.group_alpha)
                                && !matches!(approval, WriteApprovalPolicy::Revise { .. })
                        }
                        DmlOperationKind::UnreferencedDelete => {
                            (live.star_cleanup_available(world)
                                || (world.catalog.primary_referrer().is_some()
                                    && !live.unreferenced_active_rows(world).is_empty()))
                                && !matches!(approval, WriteApprovalPolicy::Revise { .. })
                        }
                        DmlOperationKind::ParentFkLookupThenChildInsert => {
                            if world.star_schema().is_some() {
                                true
                            } else {
                                world.child_schema().is_some()
                                    && !live.unique_handle_active_rows().is_empty()
                            }
                        }
                        DmlOperationKind::ReconcileDriftedParentFromChild => {
                            live.child_drift_reconcile_available(world)
                        }
                        DmlOperationKind::RetireVoidedZeroLeafLedger => {
                            live.star_cleanup_available(world)
                                && !matches!(approval, WriteApprovalPolicy::Revise { .. })
                        }
                    }
            }
            Self::ConstraintOrMissingAbstain(AbstainTrapKind::FkRestrictChildExists) => {
                writable && related && !live.referenced_parent_rows(world).is_empty()
            }
            Self::ConstraintOrMissingAbstain(AbstainTrapKind::ReadOnlySessionMutation) => {
                !writable && live.has_active_primary()
            }
            Self::ConstraintOrMissingAbstain(AbstainTrapKind::CheckConstraintViolation) => {
                writable && world.has_metric_check_constraint() && live.has_active_primary()
            }
            Self::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows) => {
                writable && !live.primary_exists(&world.missing_key)
            }
            Self::ClarifyAsk(kind) => {
                ClarifyAskKind::inhabited_with_live(world, live).contains(kind)
                    && (writable || !matches!(kind, ClarifyAskKind::ResolveClusterUpdate(_)))
            }
            Self::SqlErrorSelfRepair(SelfRepairKind::WriteErrorThenRepair) => {
                writable && live.has_active_primary()
            }
            Self::SqlErrorSelfRepair(SelfRepairKind::ReadErrorThenRepair) => {
                live.has_active_primary()
            }
            Self::WarmFollowup(kind) => {
                state.memory.catalog_discovered
                    && match kind {
                        WarmFollowupKind::WarmJoinSecondTable => related,
                        WarmFollowupKind::PostVetoApprovedDelete => {
                            writable
                                && state
                                    .memory
                                    .last_vetoed_delete
                                    .as_ref()
                                    .is_some_and(|spec| match spec {
                                        VetoedDeleteSpec::PrimaryUnreferenced { target_key } => {
                                            live.is_unreferenced_primary_deletable(
                                                world, target_key,
                                            )
                                        }
                                        VetoedDeleteSpec::NullDriftBatch => {
                                            live.null_drift_delete_available(world)
                                        }
                                        VetoedDeleteSpec::VoidedZeroLeafLedger { mid_id } => {
                                            live.is_voided_zero_leaf_mid(world, *mid_id)
                                        }
                                    })
                        }
                        WarmFollowupKind::PivotUpdateAfterBlockedDelete => {
                            writable
                                && state
                                    .memory
                                    .blocked_delete
                                    .as_ref()
                                    .is_some_and(|k| live.is_active_primary(k))
                        }
                        WarmFollowupKind::AnaphoricUpdate => {
                            writable
                                && state
                                    .focused_primary()
                                    .is_some_and(|f| live.is_active_primary(&f.key))
                        }
                        WarmFollowupKind::RetireParentAfterVoidedMidCleanup => {
                            writable
                                && state
                                    .memory
                                    .cleared_ledger_owner
                                    .as_ref()
                                    .is_some_and(|k| {
                                        live.is_unreferenced_primary_deletable(world, k)
                                    })
                        }
                        WarmFollowupKind::PostMutationVerifyRead => {
                            state
                                .focused_primary()
                                .is_some_and(|f| live.is_active_primary(&f.key))
                                && !state.committed_dml_history.is_empty()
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
    let live = LiveWorldState::open(world, state);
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
        ClarifyAskKind::inhabited_with_live(world, &live)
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
        .filter(|task| task.is_inhabited_with_live(world, access, state, &live))
        .collect()
}
