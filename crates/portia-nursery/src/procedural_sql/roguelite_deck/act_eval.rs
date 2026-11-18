//! Composable 4-scope game-world `proptest` combinators:
//! `ProceduralWorldSpec` (`FloorRelic`s) -> [`EncounterSessionSpec`] ([`SessionEnvelope`] +
//! recursive `Strategy::prop_recursive` [`EncounterRoseNode`] of `'turn`-scoped [`TurnIntentSpec`]s) ->
//! [`ScenarioBranchTree`].

use std::collections::VecDeque;

use proptest::prelude::*;
use proptest::strategy::Union;
use serde::{Deserialize, Serialize};

use super::act_worlds::{arb_world_spec_for_act, eval_archetype_base_offsets, world_spec_for_act};
use super::acts::{NurseryAct, XHardFlavor};
use super::archetypes::{arb_schema_archetype, stratified_archetype_schedule, SchemaArchetype};
use super::modifiers::{
    arb_actor_traits_for_session, arb_persona_card, arb_turn_hazards, DiagnosticReadStyle,
    FloorRelic, SchemaVisibility, SessionAccessMode, SessionEnvelope, TurnHazardCard,
    TurnHazardContext, UserActorProfile,
};
use super::{draw_strategy, seeded_test_runner};
use crate::procedural_sql::lexicon::{mix64, WorldPartition};
use crate::procedural_sql::prompts::{EnglishPromptOpening, ScenarioLanguage};
use crate::procedural_sql::schema::{
    PkStorageKind, ProceduralSqlWorld, ProceduralWorldSpec, QuotingStyle,
};
use crate::procedural_sql::task_sql::TurnIntentSpec;
use crate::procedural_sql::tasks::{
    adapt_task_to_world, AbstainTrapKind, BranchTaskKind, ClarifyAskKind, DmlOperationKind, NodeWorldState,
    ReadSelectShape, SelfRepairKind, TwinChoice, WarmFollowupKind, WriteApprovalPolicy,
};
use crate::procedural_sql::tree::{
    push_synthesized_node, BranchNodeCoord, BranchStance, ScenarioBranchNode, ScenarioBranchTree,
};

/// Multi-turn conversation rose-tree node generated and shrunk via
/// [`proptest::strategy::Strategy::prop_recursive`] (strictly `'turn`-scoped: [`SessionEnvelope`]
/// lives once on the enclosing [`EncounterSessionSpec`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncounterRoseNode {
    pub turn: TurnIntentSpec,
    pub children: Vec<EncounterRoseNode>,
}

impl EncounterRoseNode {
    #[must_use]
    pub fn node_count(&self) -> usize {
        1 + self.children.iter().map(Self::node_count).sum::<usize>()
    }
}

/// Complete multi-turn user session on a database floor (`SessionEnvelope` carried invariant across
/// every turn of `root` + recursive [`EncounterRoseNode`] conversation tree).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncounterSessionSpec {
    pub session: SessionEnvelope,
    pub root: EncounterRoseNode,
}

impl EncounterSessionSpec {
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.root.node_count()
    }
}

/// Traversal order when flattening a forest of [`EncounterSessionSpec`]s onto a [`ScenarioBranchTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ForestTraversalOrder {
    /// Materialize primary sessions' roots first, then their `depth = 1..2` waves, then backup roots.
    EncounterFloor,
    /// Materialize breadth-first level-by-level across wide `b^d` horizon trees.
    LevelOrderBfs,
}

/// First-class shrinkable evaluation floor (`ProceduralWorldSpec` with `FloorRelic`s +
/// `Vec<EncounterSessionSpec>`), generated and shrunk end-to-end by `proptest`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalEncounterSpec {
    pub world_spec: ProceduralWorldSpec,
    pub sessions: Vec<EncounterSessionSpec>,
}

impl EvalEncounterSpec {
    /// Materialize this floor specification onto a live [`ScenarioBranchTree`].
    #[must_use]
    pub fn materialize(&self, episode_index: usize, max_total_nodes: usize) -> ScenarioBranchTree {
        let world = ProceduralSqlWorld::new(self.world_spec.clone());
        materialize_session_forest_on_world(
            world,
            &self.sessions,
            episode_index,
            max_total_nodes.max(1),
            "eval",
            ForestTraversalOrder::EncounterFloor,
        )
    }
}

/// Weighted `proptest` language combinator (`70% English`, `30%` across the 7 non-English languages).
pub fn arb_eval_language() -> BoxedStrategy<ScenarioLanguage> {
    let non_en: Vec<ScenarioLanguage> = ScenarioLanguage::ALL
        .into_iter()
        .filter(|&l| l != ScenarioLanguage::English)
        .collect();
    prop_oneof![
        7 => Just(ScenarioLanguage::English),
        3 => prop::sample::select(non_en),
    ]
    .boxed()
}

/// Shrinkable `proptest` combinator generating a coherent `'session`-scoped [`SessionEnvelope`].
///
/// `NurseryAct::EarlyGame` structurally inhabits explicit `NamedIdentifiers` + `ReadWrite`
/// (World 1-1 never scrubs table/column names into blind guessing games), while `MainGame` and
/// `XHard` introduce `BlindDomainConcepts` and `ReadOnly` session envelopes.
pub fn arb_session_envelope(
    act: NurseryAct,
    visibility_override: Option<SchemaVisibility>,
    access_override: Option<SessionAccessMode>,
) -> BoxedStrategy<SessionEnvelope> {
    if act == NurseryAct::EarlyGame {
        let schema_visibility = visibility_override.unwrap_or(SchemaVisibility::NamedIdentifiers);
        let access_mode = access_override.unwrap_or(SessionAccessMode::ReadWrite);
        return (arb_eval_language(), arb_persona_card())
            .prop_flat_map(move |(language, persona)| {
                arb_actor_traits_for_session(act, language).prop_map(move |actor_traits| {
                    SessionEnvelope {
                        actor: UserActorProfile {
                            language,
                            persona,
                            schema_visibility,
                            actor_traits,
                        },
                        access_mode,
                    }
                })
            })
            .boxed();
    }

    let blind_prob = match act {
        NurseryAct::EarlyGame => unreachable!("handled above"),
        NurseryAct::MainGame => 0.20,
        NurseryAct::XHard(_) => 0.0,
    };
    let ro_prob = 0.08;

    (
        arb_eval_language(),
        arb_persona_card(),
        prop::bool::weighted(blind_prob),
        prop::bool::weighted(ro_prob),
    )
        .prop_flat_map(move |(language, persona, rolled_blind, rolled_ro)| {
            let schema_visibility = visibility_override.unwrap_or(if rolled_blind {
                SchemaVisibility::BlindDomainConcepts
            } else {
                SchemaVisibility::NamedIdentifiers
            });
            let access_mode = access_override.unwrap_or(if rolled_ro {
                SessionAccessMode::ReadOnly
            } else {
                SessionAccessMode::ReadWrite
            });
            arb_actor_traits_for_session(act, language).prop_map(move |actor_traits| {
                SessionEnvelope {
                    actor: UserActorProfile {
                        language,
                        persona,
                        schema_visibility,
                        actor_traits,
                    },
                    access_mode,
                }
            })
        })
        .boxed()
}

/// Dependent `proptest` combinator selecting a [`WriteApprovalPolicy`] valid for `(act, op)`.
pub fn arb_approval_for_dml_op(
    act: NurseryAct,
    op: DmlOperationKind,
) -> BoxedStrategy<WriteApprovalPolicy> {
    if act == NurseryAct::EarlyGame {
        return Just(WriteApprovalPolicy::Approve).boxed();
    }
    let supports_revise = match op {
        DmlOperationKind::Insert
        | DmlOperationKind::SingleKeyUpdate
        | DmlOperationKind::CompositeTwoKeyUpdate
        | DmlOperationKind::ParentFkLookupThenChildInsert
        | DmlOperationKind::ReconcileDriftedParentFromChild => true,
        DmlOperationKind::UnreferencedDelete
        | DmlOperationKind::RetireVoidedZeroLeafLedger
        | DmlOperationKind::NullDriftDelete
        | DmlOperationKind::NullOffsetBackfillUpdate => false,
    };
    if supports_revise {
        prop_oneof![
            2 => Just(WriteApprovalPolicy::Approve),
            2 => (7i64..=15).prop_map(|delta| WriteApprovalPolicy::Revise {
                delta,
                operator_note: String::new(),
            }),
            1 => Just(WriteApprovalPolicy::Veto),
        ]
        .boxed()
    } else {
        prop_oneof![
            3 => Just(WriteApprovalPolicy::Approve),
            1 => Just(WriteApprovalPolicy::Veto),
        ]
        .boxed()
    }
}

/// Dependent `proptest` combinator drawing a schema-valid [`DmlOperationKind`] and chaining
/// [`arb_approval_for_dml_op`] via `prop_flat_map`.
pub fn arb_dml_task_for_act(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
) -> BoxedStrategy<BranchTaskKind> {
    let spec = &world.spec;
    let has_two_tables = spec.table_count >= 2;
    let has_child = world.child_schema.is_some();
    let has_star = world.star_schema.is_some();
    let has_composite = spec.pk_storage == PkStorageKind::CompositeTwoColWithoutRowid;
    let has_real = spec.nullable_real;

    let mut weighted_ops: Vec<(u32, BoxedStrategy<DmlOperationKind>)> = Vec::new();
    match act {
        NurseryAct::EarlyGame => {
            weighted_ops.push((3, Just(DmlOperationKind::SingleKeyUpdate).boxed()));
            weighted_ops.push((2, Just(DmlOperationKind::Insert).boxed()));
        }
        NurseryAct::MainGame => {
            if has_child {
                weighted_ops.push((
                    4,
                    Just(DmlOperationKind::ReconcileDriftedParentFromChild).boxed(),
                ));
            }
            if has_star {
                weighted_ops.push((
                    4,
                    Just(DmlOperationKind::RetireVoidedZeroLeafLedger).boxed(),
                ));
            }
            if has_composite {
                weighted_ops.push((3, Just(DmlOperationKind::CompositeTwoKeyUpdate).boxed()));
            } else {
                weighted_ops.push((2, Just(DmlOperationKind::SingleKeyUpdate).boxed()));
            }
            weighted_ops.push((2, Just(DmlOperationKind::Insert).boxed()));
            weighted_ops.push((3, Just(DmlOperationKind::UnreferencedDelete).boxed()));
            if has_two_tables {
                weighted_ops.push((
                    2,
                    Just(DmlOperationKind::ParentFkLookupThenChildInsert).boxed(),
                ));
            }
            if has_real {
                weighted_ops.push((2, Just(DmlOperationKind::NullOffsetBackfillUpdate).boxed()));
                weighted_ops.push((2, Just(DmlOperationKind::NullDriftDelete).boxed()));
            }
        }
        NurseryAct::XHard(flavor) => {
            if has_child {
                weighted_ops.push((
                    4,
                    Just(DmlOperationKind::ReconcileDriftedParentFromChild).boxed(),
                ));
            }
            if has_star {
                weighted_ops.push((
                    4,
                    Just(DmlOperationKind::RetireVoidedZeroLeafLedger).boxed(),
                ));
            }
            if has_composite {
                weighted_ops.push((3, Just(DmlOperationKind::CompositeTwoKeyUpdate).boxed()));
            } else {
                weighted_ops.push((2, Just(DmlOperationKind::SingleKeyUpdate).boxed()));
            }
            if has_two_tables {
                weighted_ops.push((
                    3,
                    Just(DmlOperationKind::ParentFkLookupThenChildInsert).boxed(),
                ));
            }
            weighted_ops.push((2, Just(DmlOperationKind::UnreferencedDelete).boxed()));
            if has_real {
                let real_w = if flavor == XHardFlavor::CursedEnterprise {
                    3
                } else {
                    2
                };
                weighted_ops.push((
                    real_w,
                    Just(DmlOperationKind::NullOffsetBackfillUpdate).boxed(),
                ));
                weighted_ops.push((2, Just(DmlOperationKind::NullDriftDelete).boxed()));
            }
        }
    }

    Union::new_weighted(weighted_ops)
        .prop_flat_map(move |op| {
            arb_approval_for_dml_op(act, op)
                .prop_map(move |approval| BranchTaskKind::CommitDml { op, approval })
        })
        .boxed()
}

/// Schema-conditioned `proptest` combinator drawing analytical [`ReadSelectShape`]s for `(act, world)`.
pub fn arb_read_task_for_act(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
) -> BoxedStrategy<BranchTaskKind> {
    let has_two_tables = world.spec.table_count >= 2;
    let has_star = world.star_schema.is_some();
    let has_child = world.child_schema.is_some();
    let has_composite = world.spec.pk_storage == PkStorageKind::CompositeTwoColWithoutRowid;
    let has_quoted = world.spec.quoting == QuotingStyle::AnsiQuotedKeywordsAndSpaces;
    let has_real = world.spec.nullable_real;

    let mut choices: Vec<(u32, BoxedStrategy<ReadSelectShape>)> = Vec::new();
    match act {
        NurseryAct::EarlyGame => {
            choices.push((4, Just(ReadSelectShape::Point).boxed()));
            choices.push((2, Just(ReadSelectShape::OrderLimit).boxed()));
            choices.push((2, Just(ReadSelectShape::Distinct).boxed()));
            choices.push((2, Just(ReadSelectShape::GroupByHaving).boxed()));
            if has_real {
                choices.push((2, Just(ReadSelectShape::IsNull).boxed()));
                choices.push((1, Just(ReadSelectShape::NullableCoalesce).boxed()));
            }
        }
        NurseryAct::MainGame => {
            choices.push((2, Just(ReadSelectShape::Point).boxed()));
            choices.push((1, Just(ReadSelectShape::GroupByHaving).boxed()));
            if has_two_tables {
                choices.push((3, Just(ReadSelectShape::TwoHopLookup).boxed()));
                choices.push((3, Just(ReadSelectShape::LeftJoinZeroCount).boxed()));
            }
            if has_star {
                choices.push((3, Just(ReadSelectShape::ThreeTableJoin).boxed()));
                choices.push((3, Just(ReadSelectShape::LeftJoinEmptyChild).boxed()));
            }
            if has_composite && has_child {
                choices.push((3, Just(ReadSelectShape::CompositeJoinMismatch).boxed()));
            }
            if has_real {
                choices.push((2, Just(ReadSelectShape::EmptySubgroupCoalesce).boxed()));
                choices.push((1, Just(ReadSelectShape::NegativeRealThresholdOrder).boxed()));
            }
        }
        NurseryAct::XHard(_) => {
            choices.push((1, Just(ReadSelectShape::Point).boxed()));
            if has_quoted {
                choices.push((4, Just(ReadSelectShape::QuotedSpacedExpr).boxed()));
            }
            if has_star {
                choices.push((4, Just(ReadSelectShape::ThreeTableJoin).boxed()));
                choices.push((3, Just(ReadSelectShape::LeftJoinEmptyChild).boxed()));
            }
            if has_child {
                choices.push((3, Just(ReadSelectShape::CompositeJoinMismatch).boxed()));
            }
            if has_two_tables {
                choices.push((2, Just(ReadSelectShape::TwoHopLookup).boxed()));
                choices.push((2, Just(ReadSelectShape::LeftJoinZeroCount).boxed()));
            }
            if has_real {
                choices.push((2, Just(ReadSelectShape::NegativeRealThresholdOrder).boxed()));
                choices.push((2, Just(ReadSelectShape::EmptySubgroupCoalesce).boxed()));
            }
        }
    }

    Union::new_weighted(choices)
        .prop_map(BranchTaskKind::ReadSelect)
        .boxed()
}

/// Schema- and session-conditioned `proptest` combinator drawing guard/clarify/self-repair tasks.
pub fn arb_guard_or_ask_for_act(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    session: &SessionEnvelope,
    allow_leaf_only: bool,
) -> BoxedStrategy<BranchTaskKind> {
    if session.access_mode.is_read_only() {
        return prop_oneof![
            4 => Just(BranchTaskKind::ConstraintOrMissingAbstain(
                AbstainTrapKind::ReadOnlySessionMutation,
            )),
            2 => arb_read_task_for_act(act, world),
        ]
        .boxed();
    }

    let has_two_tables = world.spec.table_count >= 2;
    let is_blind = session.actor.schema_visibility.is_blind();
    let mut choices: Vec<(u32, BoxedStrategy<BranchTaskKind>)> = Vec::new();

    match act {
        NurseryAct::EarlyGame => {
            choices.push((
                4,
                Just(BranchTaskKind::ConstraintOrMissingAbstain(
                    AbstainTrapKind::MissingKeyZeroRows,
                ))
                .boxed(),
            ));
            choices.push((
                2,
                Just(BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat)).boxed(),
            ));
            choices.push((
                1,
                Just(BranchTaskKind::ConstraintOrMissingAbstain(
                    AbstainTrapKind::CheckConstraintViolation,
                ))
                .boxed(),
            ));
        }
        NurseryAct::MainGame => {
            if has_two_tables {
                choices.push((
                    3,
                    Just(BranchTaskKind::ConstraintOrMissingAbstain(
                        AbstainTrapKind::FkRestrictChildExists,
                    ))
                    .boxed(),
                ));
            }
            choices.push((
                3,
                Just(BranchTaskKind::ConstraintOrMissingAbstain(
                    AbstainTrapKind::CheckConstraintViolation,
                ))
                .boxed(),
            ));
            choices.push((
                2,
                Just(BranchTaskKind::ConstraintOrMissingAbstain(
                    AbstainTrapKind::MissingKeyZeroRows,
                ))
                .boxed(),
            ));
            choices.push((
                4,
                arb_twin_resolution(),
            ));
            if allow_leaf_only {
                choices.push((
                    2,
                    Just(BranchTaskKind::ClarifyAsk(
                        ClarifyAskKind::AmbiguousTwinRows,
                    ))
                    .boxed(),
                ));
            }
            if !is_blind {
                choices.push((
                    1,
                    Just(BranchTaskKind::SqlErrorSelfRepair(
                        SelfRepairKind::ReadErrorThenRepair,
                    ))
                    .boxed(),
                ));
            }
        }
        NurseryAct::XHard(_) => {
            if has_two_tables {
                choices.push((
                    3,
                    Just(BranchTaskKind::ConstraintOrMissingAbstain(
                        AbstainTrapKind::FkRestrictChildExists,
                    ))
                    .boxed(),
                ));
            }
            choices.push((
                2,
                Just(BranchTaskKind::ConstraintOrMissingAbstain(
                    AbstainTrapKind::CheckConstraintViolation,
                ))
                .boxed(),
            ));
            choices.push((
                4,
                arb_twin_resolution(),
            ));
            if !is_blind {
                choices.push((
                    2,
                    Just(BranchTaskKind::SqlErrorSelfRepair(
                        SelfRepairKind::ReadErrorThenRepair,
                    ))
                    .boxed(),
                ));
                choices.push((
                    2,
                    Just(BranchTaskKind::SqlErrorSelfRepair(
                        SelfRepairKind::WriteErrorThenRepair,
                    ))
                    .boxed(),
                ));
            }
            if allow_leaf_only {
                choices.push((
                    2,
                    Just(BranchTaskKind::ClarifyAsk(
                        ClarifyAskKind::AmbiguousTwinRows,
                    ))
                    .boxed(),
                ));
            }
        }
    }

    Union::new_weighted(choices).boxed()
}

fn arb_twin_resolution() -> BoxedStrategy<BranchTaskKind> {
    prop::sample::select(vec![TwinChoice::First, TwinChoice::Second])
        .prop_map(|choice| {
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousTwinResolveUpdate(choice))
        })
        .boxed()
}

/// Pairwise-disjoint counterfactual continuation lanes from an identical warm parent checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CounterfactualLane {
    /// `GovernedMutation` / causal mutation follow-up (`PivotUpdate`, `RetireParent`, `AnaphoricUpdate`, DML).
    MutateOrConsequence,
    /// `AnalyticalRead` / cross-table join or post-mutation verification read.
    ReadOrCrossTableJoin,
    /// `EpistemicGuard` / live mid-room clarification (`AmbiguousTwinResolveUpdate`) / SQL self-repair.
    GuardOrTwist,
    /// Dedicated 4th lane (`ClarificationOrRepair` only) when `branch_factor == 4`, paired with pure-abstain Lane 2.
    ClarifyOrRepairOnly,
}

fn task_focuses_live_row(task: &BranchTaskKind) -> bool {
    matches!(
        task,
        BranchTaskKind::ReadSelect(ReadSelectShape::Point)
            | BranchTaskKind::CommitDml {
                op: DmlOperationKind::SingleKeyUpdate
                    | DmlOperationKind::CompositeTwoKeyUpdate
                    | DmlOperationKind::ReconcileDriftedParentFromChild
                    | DmlOperationKind::NullOffsetBackfillUpdate,
                approval: WriteApprovalPolicy::Approve | WriteApprovalPolicy::Revise { .. },
            }
            | BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousTwinResolveUpdate(_))
            | BranchTaskKind::SqlErrorSelfRepair(SelfRepairKind::WriteErrorThenRepair)
            | BranchTaskKind::WarmFollowup(
                WarmFollowupKind::AnaphoricUpdate
                    | WarmFollowupKind::PivotUpdateAfterBlockedDelete
                    | WarmFollowupKind::PostMutationVerifyRead
            )
    )
}

fn arb_lane_followup_for_parent(
    act: NurseryAct,
    lane: CounterfactualLane,
    four_way_split: bool,
    parent_task: Option<&BranchTaskKind>,
    world: &ProceduralSqlWorld,
    session: &SessionEnvelope,
    allow_leaf_only: bool,
) -> BoxedStrategy<BranchTaskKind> {
    let has_two_tables = world.spec.table_count >= 2;
    let has_star = world.star_schema.is_some();

    if session.access_mode.is_read_only() {
        return match lane {
            CounterfactualLane::MutateOrConsequence => Just(
                BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::ReadOnlySessionMutation),
            )
            .boxed(),
            CounterfactualLane::ReadOrCrossTableJoin => {
                if has_two_tables
                    && parent_task
                        != Some(&BranchTaskKind::WarmFollowup(
                            WarmFollowupKind::WarmJoinSecondTable,
                        ))
                {
                    Just(BranchTaskKind::WarmFollowup(
                        WarmFollowupKind::WarmJoinSecondTable,
                    ))
                    .boxed()
                } else if parent_task != Some(&BranchTaskKind::ReadSelect(ReadSelectShape::Point)) {
                    Just(BranchTaskKind::ReadSelect(ReadSelectShape::Point)).boxed()
                } else {
                    Just(BranchTaskKind::ReadSelect(ReadSelectShape::OrderLimit)).boxed()
                }
            }
            CounterfactualLane::GuardOrTwist => {
                Just(BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat)).boxed()
            }
            CounterfactualLane::ClarifyOrRepairOnly => {
                Just(BranchTaskKind::ReadSelect(ReadSelectShape::Distinct)).boxed()
            }
        };
    }

    match lane {
        CounterfactualLane::MutateOrConsequence => {
            let parent_blocked_fk = matches!(
                parent_task,
                Some(BranchTaskKind::ConstraintOrMissingAbstain(
                    AbstainTrapKind::FkRestrictChildExists
                ))
            );
            let parent_cleared_void_mid = has_star
                && matches!(
                    parent_task,
                    Some(BranchTaskKind::CommitDml {
                        op: DmlOperationKind::RetireVoidedZeroLeafLedger
                            | DmlOperationKind::UnreferencedDelete,
                        approval: WriteApprovalPolicy::Approve,
                    })
                );
            let parent_vetoed_delete = matches!(
                parent_task,
                Some(BranchTaskKind::CommitDml {
                    approval: WriteApprovalPolicy::Veto,
                    op: DmlOperationKind::UnreferencedDelete | DmlOperationKind::NullDriftDelete | DmlOperationKind::RetireVoidedZeroLeafLedger,
                })
            );
            if parent_blocked_fk && has_two_tables {
                return prop_oneof![
                    4 => Just(BranchTaskKind::WarmFollowup(
                        WarmFollowupKind::PivotUpdateAfterBlockedDelete,
                    )),
                    1 => arb_dml_task_for_act(act, world),
                ]
                .boxed();
            }
            if parent_cleared_void_mid {
                return prop_oneof![
                    4 => Just(BranchTaskKind::WarmFollowup(
                        WarmFollowupKind::RetireParentAfterVoidedMidCleanup,
                    )),
                    1 => arb_dml_task_for_act(act, world),
                ]
                .boxed();
            }
            if parent_vetoed_delete {
                return Just(BranchTaskKind::WarmFollowup(
                    WarmFollowupKind::PostVetoApprovedDelete,
                ))
                .boxed();
            }

            let mut choices: Vec<(u32, BoxedStrategy<BranchTaskKind>)> =
                vec![(4, arb_dml_task_for_act(act, world))];
            if parent_task.is_some_and(task_focuses_live_row) {
                choices.push((
                    4,
                    Just(BranchTaskKind::WarmFollowup(
                        WarmFollowupKind::AnaphoricUpdate,
                    ))
                    .boxed(),
                ));
            }
            let parent_owned = parent_task.cloned();
            Union::new_weighted(choices)
                .prop_map(move |cand| {
                    if parent_owned.as_ref() == Some(&cand) {
                        BranchTaskKind::CommitDml {
                            op: DmlOperationKind::Insert,
                            approval: WriteApprovalPolicy::Approve,
                        }
                    } else {
                        cand
                    }
                })
                .boxed()
        }
        CounterfactualLane::ReadOrCrossTableJoin => {
            let mut choices: Vec<(u32, BoxedStrategy<BranchTaskKind>)> =
                vec![(4, arb_read_task_for_act(act, world))];
            if has_two_tables {
                choices.push((
                    1,
                    Just(BranchTaskKind::WarmFollowup(
                        WarmFollowupKind::WarmJoinSecondTable,
                    ))
                    .boxed(),
                ));
            }
            if parent_task.is_some_and(task_focuses_live_row) || act == NurseryAct::EarlyGame {
                choices.push((
                    3,
                    Just(BranchTaskKind::WarmFollowup(
                        WarmFollowupKind::PostMutationVerifyRead,
                    ))
                    .boxed(),
                ));
            }
            let parent_owned = parent_task.cloned();
            Union::new_weighted(choices)
                .prop_map(move |cand| {
                    if parent_owned.as_ref() == Some(&cand) {
                        if cand == BranchTaskKind::ReadSelect(ReadSelectShape::OrderLimit) {
                            BranchTaskKind::ReadSelect(ReadSelectShape::Distinct)
                        } else {
                            BranchTaskKind::ReadSelect(ReadSelectShape::OrderLimit)
                        }
                    } else {
                        cand
                    }
                })
                .boxed()
        }
        CounterfactualLane::GuardOrTwist if four_way_split => {
            let mut traps: Vec<AbstainTrapKind> = vec![
                AbstainTrapKind::MissingKeyZeroRows,
                AbstainTrapKind::CheckConstraintViolation,
            ];
            if has_two_tables {
                traps.push(AbstainTrapKind::FkRestrictChildExists);
            }
            let parent_owned = parent_task.cloned();
            prop::sample::select(traps)
                .prop_map(move |t| {
                    let cand = BranchTaskKind::ConstraintOrMissingAbstain(t);
                    if parent_owned.as_ref() == Some(&cand) {
                        let alt = if t == AbstainTrapKind::MissingKeyZeroRows {
                            AbstainTrapKind::CheckConstraintViolation
                        } else {
                            AbstainTrapKind::MissingKeyZeroRows
                        };
                        BranchTaskKind::ConstraintOrMissingAbstain(alt)
                    } else {
                        cand
                    }
                })
                .boxed()
        }
        CounterfactualLane::GuardOrTwist => {
            let parent_owned = parent_task.cloned();
            arb_guard_or_ask_for_act(act, world, session, allow_leaf_only)
                .prop_map(move |cand| {
                    if parent_owned.as_ref() == Some(&cand) {
                        if act == NurseryAct::EarlyGame {
                            if cand
                                == BranchTaskKind::ConstraintOrMissingAbstain(
                                    AbstainTrapKind::MissingKeyZeroRows,
                                )
                            {
                                BranchTaskKind::ConstraintOrMissingAbstain(
                                    AbstainTrapKind::CheckConstraintViolation,
                                )
                            } else {
                                BranchTaskKind::ConstraintOrMissingAbstain(
                                    AbstainTrapKind::MissingKeyZeroRows,
                                )
                            }
                        } else if cand
                            == BranchTaskKind::ClarifyAsk(
                                ClarifyAskKind::AmbiguousTwinResolveUpdate(TwinChoice::First),
                            )
                        {
                            BranchTaskKind::ConstraintOrMissingAbstain(
                                AbstainTrapKind::CheckConstraintViolation,
                            )
                        } else {
                            BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousTwinResolveUpdate(TwinChoice::First))
                        }
                    } else {
                        cand
                    }
                })
                .boxed()
        }
        CounterfactualLane::ClarifyOrRepairOnly => {
            if act == NurseryAct::EarlyGame {
                Just(BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat)).boxed()
            } else {
                let mut choices: Vec<(u32, BoxedStrategy<BranchTaskKind>)> = vec![
                    (
                        4,
                        arb_twin_resolution(),
                    ),
                    (
                        1,
                        Just(BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat)).boxed(),
                    ),
                ];
                if !session.actor.schema_visibility.is_blind() {
                    choices.push((
                        2,
                        Just(BranchTaskKind::SqlErrorSelfRepair(
                            SelfRepairKind::ReadErrorThenRepair,
                        ))
                        .boxed(),
                    ));
                    if act.tier_rank() >= 2 {
                        choices.push((
                            2,
                            Just(BranchTaskKind::SqlErrorSelfRepair(
                                SelfRepairKind::WriteErrorThenRepair,
                            ))
                            .boxed(),
                        ));
                    }
                }
                if allow_leaf_only {
                    choices.push((
                        2,
                        Just(BranchTaskKind::ClarifyAsk(
                            ClarifyAskKind::AmbiguousTwinRows,
                        ))
                        .boxed(),
                    ));
                }
                let parent_owned = parent_task.cloned();
                Union::new_weighted(choices)
                    .prop_map(move |cand| {
                        if parent_owned.as_ref() == Some(&cand) {
                            if cand == BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat) {
                                BranchTaskKind::ClarifyAsk(
                                    ClarifyAskKind::AmbiguousTwinResolveUpdate(TwinChoice::First),
                                )
                            } else {
                                BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat)
                            }
                        } else {
                            cand
                        }
                    })
                    .boxed()
            }
        }
    }
}

/// Dependent `proptest` combinator drawing a depth `>= 1` follow-up task under `session`,
/// honoring causal parent->child encounter arcs (`FkRestrict -> PivotUpdate`, `RetireVoidedMid -> RetireParent`,
/// `Veto -> PostVetoApprovedDelete`, `Focused -> AnaphoricUpdate`).
pub fn arb_followup_for_parent(
    act: NurseryAct,
    parent_task: Option<&BranchTaskKind>,
    world: &ProceduralSqlWorld,
    session: &SessionEnvelope,
    allow_leaf_only: bool,
) -> BoxedStrategy<BranchTaskKind> {
    if session.access_mode.is_read_only() {
        return prop_oneof![
            3 => arb_lane_followup_for_parent(
                act,
                CounterfactualLane::ReadOrCrossTableJoin,
                false,
                parent_task,
                world,
                session,
                allow_leaf_only,
            ),
            2 => arb_lane_followup_for_parent(
                act,
                CounterfactualLane::MutateOrConsequence,
                false,
                parent_task,
                world,
                session,
                allow_leaf_only,
            ),
            1 => arb_lane_followup_for_parent(
                act,
                CounterfactualLane::GuardOrTwist,
                false,
                parent_task,
                world,
                session,
                allow_leaf_only,
            ),
        ]
        .boxed();
    }

    let parent_has_causal_hook = matches!(
        parent_task,
        Some(
            BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::FkRestrictChildExists)
                | BranchTaskKind::CommitDml {
                    approval: WriteApprovalPolicy::Veto,
                    ..
                }
                | BranchTaskKind::CommitDml {
                    op: DmlOperationKind::RetireVoidedZeroLeafLedger
                        | DmlOperationKind::UnreferencedDelete,
                    approval: WriteApprovalPolicy::Approve,
                }
        )
    );
    let mut_weight = if parent_has_causal_hook { 6 } else { 4 };
    prop_oneof![
        mut_weight => arb_lane_followup_for_parent(
            act,
            CounterfactualLane::MutateOrConsequence,
            false,
            parent_task,
            world,
            session,
            allow_leaf_only,
        ),
        3 => arb_lane_followup_for_parent(
            act,
            CounterfactualLane::ReadOrCrossTableJoin,
            false,
            parent_task,
            world,
            session,
            allow_leaf_only,
        ),
        2 => arb_lane_followup_for_parent(
            act,
            CounterfactualLane::GuardOrTwist,
            false,
            parent_task,
            world,
            session,
            allow_leaf_only,
        ),
    ]
    .boxed()
}

/// Weighted root-encounter `proptest` combinator across read, write, guard, and ask/repair families.
pub fn arb_root_task_for_act(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    session: &SessionEnvelope,
    allow_leaf_only: bool,
) -> BoxedStrategy<BranchTaskKind> {
    if session.access_mode.is_read_only() {
        return prop_oneof![
            5 => arb_read_task_for_act(act, world),
            5 => Just(BranchTaskKind::ConstraintOrMissingAbstain(
                AbstainTrapKind::ReadOnlySessionMutation,
            )),
        ]
        .boxed();
    }
    prop_oneof![
        35 => arb_read_task_for_act(act, world),
        35 => arb_dml_task_for_act(act, world),
        30 => arb_guard_or_ask_for_act(act, world, session, allow_leaf_only),
    ]
    .boxed()
}

fn arb_task_for_stance(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    session: &SessionEnvelope,
    stance: BranchStance,
    allow_leaf_only: bool,
) -> BoxedStrategy<BranchTaskKind> {
    if session.access_mode.is_read_only() {
        return match stance {
            BranchStance::AnalyticalRead => arb_read_task_for_act(act, world),
            _ => Just(BranchTaskKind::ConstraintOrMissingAbstain(
                AbstainTrapKind::ReadOnlySessionMutation,
            ))
            .boxed(),
        };
    }
    match stance {
        BranchStance::AnalyticalRead => arb_read_task_for_act(act, world),
        BranchStance::GovernedMutation => arb_dml_task_for_act(act, world),
        BranchStance::EpistemicGuard | BranchStance::ClarificationOrRepair => {
            arb_guard_or_ask_for_act(act, world, session, allow_leaf_only)
        }
        BranchStance::WarmFollowupWave => {
            arb_followup_for_parent(act, None, world, session, allow_leaf_only)
        }
    }
}

fn arb_turn_intent_from_task_strat(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    session: &SessionEnvelope,
    depth_hint: usize,
    task_strat: BoxedStrategy<BranchTaskKind>,
) -> BoxedStrategy<TurnIntentSpec> {
    let world_clone = world.clone();
    let session_clone = session.clone();
    let star_prob = match act {
        NurseryAct::EarlyGame => 0.30,
        NurseryAct::MainGame => 0.50,
        NurseryAct::XHard(_) => 0.75,
    };

    (
        task_strat,
        0usize..EnglishPromptOpening::ALL.len(),
        prop::bool::weighted(star_prob),
    )
        .prop_flat_map(move |(task, opening_hint, want_star)| {
            let supports_star = matches!(
                task,
                BranchTaskKind::CommitDml {
                    op: DmlOperationKind::Insert
                        | DmlOperationKind::SingleKeyUpdate
                        | DmlOperationKind::CompositeTwoKeyUpdate
                        | DmlOperationKind::UnreferencedDelete
                        | DmlOperationKind::NullDriftDelete
                        | DmlOperationKind::NullOffsetBackfillUpdate,
                    ..
                } | BranchTaskKind::ConstraintOrMissingAbstain(_)
                    | BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousTwinResolveUpdate(_))
                    | BranchTaskKind::WarmFollowup(
                        WarmFollowupKind::PostVetoApprovedDelete
                            | WarmFollowupKind::PivotUpdateAfterBlockedDelete
                            | WarmFollowupKind::RetireParentAfterVoidedMidCleanup
                    )
            );
            let diagnostic_style = if want_star && supports_star {
                DiagnosticReadStyle::WideSelectStar
            } else {
                DiagnosticReadStyle::NarrowColumns
            };
            let fast_forward_distractor_probes =
                world_clone.spec.table_count >= 10 && depth_hint == 0;

            let ctx = TurnHazardContext {
                act,
                depth: depth_hint,
                task: &task,
                world: &world_clone,
                session: &session_clone,
                diagnostic_style,
            };
            arb_turn_hazards(ctx).prop_map(move |mut turn_hazards| {
                if diagnostic_style.is_select_star()
                    && act.tier_rank() >= 1
                    && world_clone.spec.columns_per_table >= 8
                    && !turn_hazards.contains(&TurnHazardCard::SelectStarWideRow)
                {
                    if turn_hazards.len() < 2 {
                        turn_hazards.push(TurnHazardCard::SelectStarWideRow);
                    } else if let Some(first) = turn_hazards.first_mut() {
                        *first = TurnHazardCard::SelectStarWideRow;
                    }
                }
                TurnIntentSpec {
                    task: task.clone(),
                    opening_hint,
                    diagnostic_style,
                    fast_forward_distractor_probes,
                    turn_hazards,
                }
            })
        })
        .boxed()
}

/// Topology blueprint for a connected multi-room subgame tree with pairwise-disjoint sibling lanes.
#[derive(Debug, Clone)]
struct RoseBlueprint {
    /// `None` at root (`depth == 0`) or adaptive culmination leaf; `Some(lane)` on counterfactual forks.
    lane: Option<CounterfactualLane>,
    required_task: Option<BranchTaskKind>,
    four_way_split: bool,
    children: Vec<RoseBlueprint>,
}

impl RoseBlueprint {
    fn leaf(lane: Option<CounterfactualLane>, four_way_split: bool) -> Self {
        Self {
            lane,
            required_task: None,
            four_way_split,
            children: Vec::new(),
        }
    }

    fn node_count(&self) -> usize {
        1 + self.children.iter().map(Self::node_count).sum::<usize>()
    }
}

fn lanes_for_width(width: usize) -> Vec<(CounterfactualLane, bool)> {
    match width {
        0 => Vec::new(),
        1 => vec![(CounterfactualLane::MutateOrConsequence, false)],
        2 => vec![
            (CounterfactualLane::MutateOrConsequence, false),
            (CounterfactualLane::ReadOrCrossTableJoin, false),
        ],
        3 => vec![
            (CounterfactualLane::MutateOrConsequence, false),
            (CounterfactualLane::ReadOrCrossTableJoin, false),
            (CounterfactualLane::GuardOrTwist, false),
        ],
        _ => vec![
            (CounterfactualLane::MutateOrConsequence, true),
            (CounterfactualLane::ReadOrCrossTableJoin, true),
            (CounterfactualLane::GuardOrTwist, true),
            (CounterfactualLane::ClarifyOrRepairOnly, true),
        ],
    }
}

fn build_uniform_rose_blueprint(
    depth: usize,
    max_depth: usize,
    width: usize,
    lane: Option<CounterfactualLane>,
    four_way_split: bool,
) -> RoseBlueprint {
    if depth + 1 >= max_depth || width == 0 {
        return RoseBlueprint::leaf(lane, four_way_split);
    }
    let children = lanes_for_width(width)
        .into_iter()
        .map(|(child_lane, split4)| {
            build_uniform_rose_blueprint(depth + 1, max_depth, width, Some(child_lane), split4)
        })
        .collect();
    RoseBlueprint {
        required_task: None,
        lane,
        four_way_split,
        children,
    }
}

fn arb_rose_from_blueprint(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    session: &SessionEnvelope,
    root_stance_override: Option<BranchStance>,
    depth: usize,
    parent_task: Option<&BranchTaskKind>,
    blueprint: RoseBlueprint,
) -> BoxedStrategy<EncounterRoseNode> {
    let allow_leaf_only = blueprint.children.is_empty();
    let task_strat = if let Some(task) = blueprint.required_task {
        Just(task).boxed()
    } else if depth == 0 {
        match root_stance_override {
            Some(stance) => arb_task_for_stance(act, world, session, stance, allow_leaf_only),
            None => arb_root_task_for_act(act, world, session, allow_leaf_only),
        }
    } else {
        match blueprint.lane {
            Some(lane) => arb_lane_followup_for_parent(
                act,
                lane,
                blueprint.four_way_split,
                parent_task,
                world,
                session,
                allow_leaf_only,
            ),
            None => arb_followup_for_parent(act, parent_task, world, session, allow_leaf_only),
        }
    };

    let turn_strat = arb_turn_intent_from_task_strat(act, world, session, depth, task_strat);
    if blueprint.children.is_empty() {
        return turn_strat
            .prop_map(|turn| EncounterRoseNode {
                turn,
                children: Vec::new(),
            })
            .boxed();
    }

    let world_clone = world.clone();
    let session_clone = session.clone();
    let child_bps = blueprint.children;
    turn_strat
        .prop_flat_map(move |turn| {
            let p_task = turn.task.clone();
            let child_strats: Vec<BoxedStrategy<EncounterRoseNode>> = child_bps
                .iter()
                .cloned()
                .map(|cbp| {
                    arb_rose_from_blueprint(
                        act,
                        &world_clone,
                        &session_clone,
                        None,
                        depth + 1,
                        Some(&p_task),
                        cbp,
                    )
                })
                .collect();
            child_strats.prop_map(move |children| EncounterRoseNode {
                turn: turn.clone(),
                children,
            })
        })
        .boxed()
}

fn arb_session_from_blueprint(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    root_stance_override: Option<BranchStance>,
    blueprint: RoseBlueprint,
    visibility_override: Option<SchemaVisibility>,
    access_override: Option<SessionAccessMode>,
) -> BoxedStrategy<EncounterSessionSpec> {
    let world_clone = world.clone();
    arb_session_envelope(act, visibility_override, access_override)
        .prop_flat_map(move |session| {
            let s_clone = session.clone();
            arb_rose_from_blueprint(
                act,
                &world_clone,
                &session,
                root_stance_override,
                0,
                None,
                blueprint.clone(),
            )
            .prop_map(move |root| EncounterSessionSpec {
                session: s_clone.clone(),
                root,
            })
        })
        .boxed()
}

/// Recursive multi-turn rose-tree combinator (`Strategy::prop_recursive` on deep `b^d` horizons
/// + dependent causal fork blueprints on `depth <= 3` floors) scoped under `session`:
/// - `session` (`language`, `persona`, `schema_visibility`, `actor_traits`, `access_mode`) is
///   carried invariant from the enclosing [`EncounterSessionSpec`],
/// - Sibling branches under the same parent inhabit distinct [`CounterfactualLane`]s so a 2..3-way
///   fork genuinely tests distinct counterfactual continuations from the identical warm parent!
#[allow(clippy::too_many_arguments)]
pub fn arb_encounter_rose_tree(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    session: &SessionEnvelope,
    root_stance_override: Option<BranchStance>,
    max_depth: usize,
    min_children_per_branch: usize,
    branch_factor: usize,
    desired_size: usize,
) -> BoxedStrategy<EncounterRoseNode> {
    let bf = branch_factor.clamp(1, 4);
    let min_ch = min_children_per_branch.min(bf);
    let clamped_depth = max_depth.clamp(1, 7);

    if clamped_depth == 1 {
        return arb_rose_from_blueprint(
            act,
            world,
            session,
            root_stance_override,
            0,
            None,
            RoseBlueprint::leaf(None, false),
        );
    }

    if clamped_depth <= 3 {
        let width_lo = min_ch.max(1);
        let world_clone = world.clone();
        let session_clone = session.clone();
        let branch_tree = (width_lo..=bf).prop_flat_map(move |w| {
            let bp = build_uniform_rose_blueprint(0, clamped_depth, w, None, false);
            arb_rose_from_blueprint(
                act,
                &world_clone,
                &session_clone,
                root_stance_override,
                0,
                None,
                bp,
            )
        });
        if min_ch >= 1 {
            return branch_tree.boxed();
        }
        let leaf_tree = arb_rose_from_blueprint(
            act,
            world,
            session,
            root_stance_override,
            0,
            None,
            RoseBlueprint::leaf(None, false),
        );
        return prop_oneof![
            1 => leaf_tree,
            4 => branch_tree,
        ]
        .boxed();
    }

    // Deep `O(b^d)` (`max_depth = 4..=7`, e.g. `1,092`-node trees): `Strategy::prop_recursive`
    // assigning each sibling slot `0..k` to its distinct `CounterfactualLane`!
    let leaf_lanes: Vec<BoxedStrategy<EncounterRoseNode>> = lanes_for_width(bf)
        .into_iter()
        .map(|(lane, split4)| {
            let task = arb_lane_followup_for_parent(
                act, lane, split4, None, world, session, true,
            );
            arb_turn_intent_from_task_strat(act, world, session, 1, task)
                .prop_map(|turn| EncounterRoseNode {
                    turn,
                    children: Vec::new(),
                })
                .boxed()
        })
        .collect();
    let base_leaf = Union::new(leaf_lanes).boxed();

    let world_rec = world.clone();
    let session_rec = session.clone();
    let rec_levels = (clamped_depth - 2) as u32;
    let sub_desired = desired_size.max(8) as u32;
    let sub_tree = base_leaf
        .prop_recursive(rec_levels, sub_desired, bf as u32, move |child_strat| {
            let internal_task =
                arb_followup_for_parent(act, None, &world_rec, &session_rec, false);
            let internal_turn =
                arb_turn_intent_from_task_strat(act, &world_rec, &session_rec, 1, internal_task);
            let w_inner = world_rec.clone();
            let s_inner = session_rec.clone();
            (
                internal_turn,
                prop::collection::vec(child_strat, min_ch.max(1)..=bf),
            )
                .prop_flat_map(move |(turn, children)| {
                    let slot_lanes = lanes_for_width(children.len());
                    let p_task = turn.task.clone();
                    let lane_turns: Vec<BoxedStrategy<TurnIntentSpec>> = slot_lanes
                        .into_iter()
                        .enumerate()
                        .map(|(idx, (lane, split4))| {
                            let is_leaf = children[idx].children.is_empty();
                            let t_strat = arb_lane_followup_for_parent(
                                act,
                                lane,
                                split4,
                                Some(&p_task),
                                &w_inner,
                                &s_inner,
                                is_leaf,
                            );
                            arb_turn_intent_from_task_strat(act, &w_inner, &s_inner, 1, t_strat)
                        })
                        .collect();
                    lane_turns.prop_map(move |retagged_turns| {
                        let updated_children = children
                            .iter()
                            .zip(retagged_turns)
                            .map(|(ch, new_turn)| EncounterRoseNode {
                                turn: new_turn,
                                children: ch.children.clone(),
                            })
                            .collect();
                        EncounterRoseNode {
                            turn: turn.clone(),
                            children: updated_children,
                        }
                    })
                })
        })
        .boxed();

    let root_expandable_task = match root_stance_override {
        Some(stance) => arb_task_for_stance(act, world, session, stance, false),
        None => arb_root_task_for_act(act, world, session, false),
    };
    let root_expandable_turn =
        arb_turn_intent_from_task_strat(act, world, session, 0, root_expandable_task);
    let w_root = world.clone();
    let s_root = session.clone();
    (
        root_expandable_turn,
        prop::collection::vec(sub_tree, min_ch.max(1)..=bf),
    )
        .prop_flat_map(move |(root_turn, children)| {
            let slot_lanes = lanes_for_width(children.len());
            let p_task = root_turn.task.clone();
            let lane_turns: Vec<BoxedStrategy<TurnIntentSpec>> = slot_lanes
                .into_iter()
                .enumerate()
                .map(|(idx, (lane, split4))| {
                    let is_leaf = children[idx].children.is_empty();
                    let t_strat = arb_lane_followup_for_parent(
                        act,
                        lane,
                        split4,
                        Some(&p_task),
                        &w_root,
                        &s_root,
                        is_leaf,
                    );
                    arb_turn_intent_from_task_strat(act, &w_root, &s_root, 1, t_strat)
                })
                .collect();
            lane_turns.prop_map(move |retagged_turns| {
                let updated_children = children
                    .iter()
                    .zip(retagged_turns)
                    .map(|(ch, new_turn)| EncounterRoseNode {
                        turn: new_turn,
                        children: ch.children.clone(),
                    })
                    .collect();
                EncounterRoseNode {
                    turn: root_turn.clone(),
                    children: updated_children,
                }
            })
        })
        .boxed()
}

/// Dependent `proptest` combinator generating one complete [`EncounterSessionSpec`]
/// (`arb_session_envelope` -> `.prop_flat_map` -> `arb_encounter_rose_tree`).
#[allow(clippy::too_many_arguments)]
pub fn arb_encounter_session(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    root_stance_override: Option<BranchStance>,
    max_depth: usize,
    min_children_per_branch: usize,
    branch_factor: usize,
    desired_size: usize,
    visibility_override: Option<SchemaVisibility>,
    access_override: Option<SessionAccessMode>,
) -> BoxedStrategy<EncounterSessionSpec> {
    let world_clone = world.clone();
    arb_session_envelope(act, visibility_override, access_override)
        .prop_flat_map(move |session| {
            let s_clone = session.clone();
            arb_encounter_rose_tree(
                act,
                &world_clone,
                &session,
                root_stance_override,
                max_depth,
                min_children_per_branch,
                branch_factor,
                desired_size,
            )
            .prop_map(move |root| EncounterSessionSpec {
                session: s_clone.clone(),
                root,
            })
        })
        .boxed()
}

fn early_primary_blueprint(second_branch_guard: bool) -> RoseBlueprint {
    // 4 connected rooms (`1` root -> `2` contrasting `depth = 1` forks -> `1` `depth = 2` culmination)
    let second_lane = if second_branch_guard {
        CounterfactualLane::GuardOrTwist
    } else {
        CounterfactualLane::ReadOrCrossTableJoin
    };
    RoseBlueprint {
        required_task: None,
        lane: None,
        four_way_split: false,
        children: vec![
            RoseBlueprint {
                required_task: None,
                lane: Some(CounterfactualLane::MutateOrConsequence),
                four_way_split: false,
                children: vec![RoseBlueprint::leaf(None, false)],
            },
            RoseBlueprint::leaf(Some(second_lane), false),
        ],
    }
}

fn main_tree_a_blueprint() -> RoseBlueprint {
    // 5 connected rooms (`1` root -> `3`-way counterfactual fork `[Mutate, Read/Join, Guard/Twist]` -> `1` `depth = 2` culmination)
    RoseBlueprint {
        required_task: None,
        lane: None,
        four_way_split: false,
        children: vec![
            RoseBlueprint {
                required_task: None,
                lane: Some(CounterfactualLane::MutateOrConsequence),
                four_way_split: false,
                children: vec![RoseBlueprint::leaf(None, false)],
            },
            RoseBlueprint::leaf(Some(CounterfactualLane::ReadOrCrossTableJoin), false),
            RoseBlueprint::leaf(Some(CounterfactualLane::GuardOrTwist), false),
        ],
    }
}

fn main_tree_b_blueprint(second_branch_guard: bool) -> RoseBlueprint {
    // 3 connected rooms (`1` root -> `2`-way contrasting counterfactual fork)
    let second_lane = if second_branch_guard {
        CounterfactualLane::GuardOrTwist
    } else {
        CounterfactualLane::ReadOrCrossTableJoin
    };
    RoseBlueprint {
        required_task: None,
        lane: None,
        four_way_split: false,
        children: vec![
            RoseBlueprint::leaf(Some(CounterfactualLane::MutateOrConsequence), false),
            RoseBlueprint::leaf(Some(second_lane), false),
        ],
    }
}

fn xhard_boss_blueprint() -> RoseBlueprint {
    // 6 connected rooms on one warm boss floor:
    // `1` root -> `3`-way counterfactual fork (`Mutate/Consequence`, `Join/Audit`, `Guard/Veto`) -> `2` `depth = 2` culminations
    RoseBlueprint {
        required_task: None,
        lane: None,
        four_way_split: false,
        children: vec![
            RoseBlueprint {
                required_task: None,
                lane: Some(CounterfactualLane::MutateOrConsequence),
                four_way_split: false,
                children: vec![RoseBlueprint::leaf(None, false)],
            },
            RoseBlueprint {
                required_task: None,
                lane: Some(CounterfactualLane::ReadOrCrossTableJoin),
                four_way_split: false,
                children: vec![RoseBlueprint::leaf(
                    Some(CounterfactualLane::MutateOrConsequence),
                    false,
                )],
            },
            RoseBlueprint::leaf(Some(CounterfactualLane::GuardOrTwist), false),
        ],
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FloorDeal {
    Weighted,
    PairedTwins,
    Detective,
}

fn detective_arc(world: &ProceduralSqlWorld) -> (BranchTaskKind, BranchTaskKind) {
    let (op, aftermath) = if world.child_schema.is_some() {
        (
            DmlOperationKind::ReconcileDriftedParentFromChild,
            WarmFollowupKind::AnaphoricUpdate,
        )
    } else {
        (
            DmlOperationKind::RetireVoidedZeroLeafLedger,
            WarmFollowupKind::RetireParentAfterVoidedMidCleanup,
        )
    };
    (
        BranchTaskKind::CommitDml {
            op,
            approval: WriteApprovalPolicy::Approve,
        },
        BranchTaskKind::WarmFollowup(aftermath),
    )
}

/// Two possible operator choices from one checkpoint. Both arms share the exact
/// same opening and follow-up draws, including persona, projection and hazards.
fn arb_paired_session(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    visibility: Option<SchemaVisibility>,
) -> BoxedStrategy<EncounterSessionSpec> {
    let world = world.clone();
    arb_session_envelope(act, visibility, Some(SessionAccessMode::ReadWrite))
        .prop_flat_map(move |session| {
            let (detective, aftermath) = detective_arc(&world);
            let turn = |depth, task| {
                arb_turn_intent_from_task_strat(act, &world, &session, depth, Just(task).boxed())
            };
            (
                turn(0, detective),
                turn(
                    1,
                    BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousTwinResolveUpdate(
                        TwinChoice::First,
                    )),
                ),
                turn(
                    2,
                    BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate),
                ),
                turn(1, aftermath),
                Just(vec![0usize, 1, 2]).prop_shuffle(),
            )
                .prop_map(move |(root, first, followup, independent, order)| {
                    let mut second = first.clone();
                    second.task = BranchTaskKind::ClarifyAsk(
                        ClarifyAskKind::AmbiguousTwinResolveUpdate(TwinChoice::Second),
                    );
                    let leaf = |turn| EncounterRoseNode {
                        turn,
                        children: vec![],
                    };
                    let twin = |turn| EncounterRoseNode {
                        turn,
                        children: vec![leaf(followup.clone())],
                    };
                    let branches = [twin(first), twin(second), leaf(independent)];
                    EncounterSessionSpec {
                        session: session.clone(),
                        root: EncounterRoseNode {
                            turn: root,
                            children: order.iter().map(|&i| branches[i].clone()).collect(),
                        },
                    }
                })
        })
        .boxed()
}

/// Multi-room game-tree floor combinator preserving exact 3-Act node budgets (`EarlyGame = 5`,
/// `MainGame = 8`, `XHard = 6`) while connecting floors into `2..3`-way counterfactual subgame trees:
/// - `EarlyGame` (`5` rooms/world): `4`-room branching tree (`1 + 2 + 1`) + `1` secondary root = `5`.
/// - `MainGame` (`8` rooms/world): `5`-room 3-way fork tree (`1 + 3 + 1`) + `3`-room 2-way fork tree (`1 + 2`) = `8`.
/// - `XHard` (`6` rooms/world): `6`-room boss tree (`1 + 3 + 2`) on one warm floor = `6`.
pub fn arb_encounter_forest_for_world(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    target_nodes: usize,
    visibility: Option<SchemaVisibility>,
) -> BoxedStrategy<Vec<EncounterSessionSpec>> {
    arb_floor_deal(act, world, target_nodes, visibility, FloorDeal::Weighted)
}

fn arb_floor_deal(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    target_nodes: usize,
    visibility: Option<SchemaVisibility>,
    deal: FloorDeal,
) -> BoxedStrategy<Vec<EncounterSessionSpec>> {
    let budget = target_nodes.max(1);
    let core_stances = vec![
        BranchStance::GovernedMutation,
        BranchStance::AnalyticalRead,
        BranchStance::EpistemicGuard,
    ];
    let world_clone = world.clone();

    let can_pair = act != NurseryAct::EarlyGame
        && budget >= act.default_nodes_per_world()
        && (world.child_schema.is_some() || world.star_schema.is_some());
    let paired = if can_pair && deal == FloorDeal::Weighted {
        prop::bool::weighted(0.18).boxed()
    } else {
        Just(can_pair && deal == FloorDeal::PairedTwins).boxed()
    };
    (Just(core_stances).prop_shuffle(), any::<bool>(), paired)
        .prop_flat_map(move |(stances, alt_guard, paired)| {
            let mut blueprints: Vec<(Option<BranchStance>, RoseBlueprint)> = match act {
                NurseryAct::EarlyGame => vec![
                    (Some(stances[0]), early_primary_blueprint(alt_guard)),
                    (Some(stances[1]), RoseBlueprint::leaf(None, false)),
                ],
                NurseryAct::MainGame => vec![
                    (Some(stances[0]), main_tree_a_blueprint()),
                    (Some(stances[1]), main_tree_b_blueprint(alt_guard)),
                ],
                NurseryAct::XHard(_) => vec![(Some(stances[0]), xhard_boss_blueprint())],
            };

            // The paired floor spends six rooms on its main session. Main retains a second
            // independent session by moving its second branch into the twin aftermath.
            if paired && act == NurseryAct::MainGame {
                blueprints[1].1.children.pop();
            }
            if deal == FloorDeal::Detective {
                let (root, aftermath) = detective_arc(&world_clone);
                blueprints[0].1.required_task = Some(root);
                blueprints[0].1.children[0].required_task = Some(aftermath);
            }
            let mut planned: usize = blueprints.iter().map(|(_, bp)| bp.node_count()).sum();
            if paired {
                planned += 6 - blueprints[0].1.node_count();
            }
            let mut cursor = 2usize;
            while planned < budget {
                let extra_bp = match act {
                    NurseryAct::EarlyGame => early_primary_blueprint(!alt_guard),
                    NurseryAct::MainGame => main_tree_b_blueprint(!alt_guard),
                    NurseryAct::XHard(_) => xhard_boss_blueprint(),
                };
                planned += extra_bp.node_count();
                blueprints.push((Some(stances[cursor % stances.len()]), extra_bp));
                cursor += 1;
            }

            let session_strats: Vec<BoxedStrategy<EncounterSessionSpec>> = blueprints
                .into_iter()
                .enumerate()
                .map(|(idx, (root_stance, bp))| {
                    if paired && idx == 0 {
                        return arb_paired_session(act, &world_clone, visibility);
                    }
                    arb_session_from_blueprint(
                        act,
                        &world_clone,
                        root_stance,
                        bp,
                        visibility,
                        (idx == 0 && deal == FloorDeal::Detective)
                            .then_some(SessionAccessMode::ReadWrite),
                    )
                })
                .collect();
            session_strats
        })
        .boxed()
}

/// First-class shrinkable evaluation floor combinator (`WorldSpec -> World -> Session Forest`).
pub fn arb_eval_encounter(act: NurseryAct) -> BoxedStrategy<EvalEncounterSpec> {
    arb_eval_encounter_with_budget(act, act.default_nodes_per_world())
}

fn arb_eval_encounter_with_budget(act: NurseryAct, budget: usize) -> BoxedStrategy<EvalEncounterSpec> {
    (arb_schema_archetype(), 0usize..16)
        .prop_flat_map(move |(arch, arch_slot)| {
            arb_world_spec_for_act(WorldPartition::HeldOutEval, act, arch, arch_slot)
        })
        .prop_flat_map(move |world_spec| {
            let world = ProceduralSqlWorld::new(world_spec.clone());
            arb_encounter_forest_for_world(act, &world, budget, None).prop_map(move |sessions| {
                EvalEncounterSpec {
                    world_spec: world_spec.clone(),
                    sessions,
                }
            })
        })
        .boxed()
}

/// `proptest` combinator materializing a complete [`ScenarioBranchTree`] on `world` for `act`.
pub fn arb_act_eval_tree_on_world(
    world: ProceduralSqlWorld,
    act: NurseryAct,
    episode_index: usize,
    node_budget: usize,
    visibility: Option<SchemaVisibility>,
) -> BoxedStrategy<ScenarioBranchTree> {
    arb_floor_tree(world, act, episode_index, node_budget, visibility, FloorDeal::Weighted)
}

fn arb_floor_tree(
    world: ProceduralSqlWorld,
    act: NurseryAct,
    episode_index: usize,
    node_budget: usize,
    visibility: Option<SchemaVisibility>,
    deal: FloorDeal,
) -> BoxedStrategy<ScenarioBranchTree> {
    let tree_prefix = format!("eval_{}", act.slug());
    arb_floor_deal(act, &world, node_budget, visibility, deal)
        .prop_map(move |sessions| {
            materialize_session_forest_on_world(
                world.clone(),
                &sessions,
                episode_index,
                node_budget.max(1),
                &tree_prefix,
                ForestTraversalOrder::EncounterFloor,
            )
        })
        .boxed()
}

/// `proptest` combinator generating a complete [`ScenarioBranchTree`] for `act`.
pub fn arb_act_eval_tree(
    act: NurseryAct,
    episode_index: usize,
    node_budget: usize,
) -> BoxedStrategy<ScenarioBranchTree> {
    let budget = if node_budget == 0 {
        act.default_nodes_per_world()
    } else {
        node_budget
    };
    arb_eval_encounter_with_budget(act, budget)
        .prop_map(move |enc| enc.materialize(episode_index, budget))
        .boxed()
}

fn normalize_task_for_depth(
    depth: usize,
    parent_task: Option<&BranchTaskKind>,
    task: BranchTaskKind,
) -> BranchTaskKind {
    if depth == 0 {
        match task {
            BranchTaskKind::WarmFollowup(
                WarmFollowupKind::AnaphoricUpdate | WarmFollowupKind::PivotUpdateAfterBlockedDelete,
            ) => BranchTaskKind::CommitDml {
                op: DmlOperationKind::SingleKeyUpdate,
                approval: WriteApprovalPolicy::Approve,
            },
            BranchTaskKind::WarmFollowup(WarmFollowupKind::WarmJoinSecondTable) => {
                BranchTaskKind::ReadSelect(ReadSelectShape::TwoHopLookup)
            }
            BranchTaskKind::WarmFollowup(WarmFollowupKind::PostMutationVerifyRead) => {
                BranchTaskKind::ReadSelect(ReadSelectShape::Point)
            }
            BranchTaskKind::WarmFollowup(
                WarmFollowupKind::PostVetoApprovedDelete
                | WarmFollowupKind::RetireParentAfterVoidedMidCleanup,
            ) => BranchTaskKind::CommitDml {
                op: DmlOperationKind::UnreferencedDelete,
                approval: WriteApprovalPolicy::Approve,
            },
            other => other,
        }
    } else {
        let parent_blocked_fk = matches!(
            parent_task,
            Some(BranchTaskKind::ConstraintOrMissingAbstain(
                AbstainTrapKind::FkRestrictChildExists
            ))
        );
        if parent_blocked_fk
            && matches!(
                task,
                BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate)
            )
        {
            BranchTaskKind::WarmFollowup(WarmFollowupKind::PivotUpdateAfterBlockedDelete)
        } else {
            task
        }
    }
}

/// Distinct continuations are a property of the realized room. State and permissions
/// can collapse several otherwise distinct requested tasks onto a single operation.
fn distinct_continuation(
    world: &ProceduralSqlWorld,
    session: &SessionEnvelope,
    entry: &SessionQueueEntry<'_>,
    nodes: &[ScenarioBranchNode],
    requested: BranchTaskKind,
) -> BranchTaskKind {
    let adapt = |task| adapt_task_to_world(world, session.access_mode, &entry.entering_state, task);
    let actual = adapt(requested);
    let Some(parent_id) = entry.parent_id else {
        return actual;
    };
    // Both breadth-first traversals enqueue siblings consecutively in branch-slot order.
    let siblings = &nodes[nodes.len() - entry.slot..];
    let fresh = |task: &BranchTaskKind| {
        let slug = task.slug();
        nodes[parent_id].task_kind.slug() != slug
            && !siblings.iter().any(|n| n.task_kind.slug() == slug)
    };
    if fresh(&actual) {
        return actual;
    }
    let same_lane = match actual {
        BranchTaskKind::ConstraintOrMissingAbstain(_) => Some(
            BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows),
        ),
        BranchTaskKind::CommitDml { .. } => Some(BranchTaskKind::CommitDml {
            op: DmlOperationKind::SingleKeyUpdate,
            approval: WriteApprovalPolicy::Approve,
        }),
        _ => None,
    };
    same_lane
        .into_iter()
        .chain(
            [
                ReadSelectShape::Point,
                ReadSelectShape::OrderLimit,
                ReadSelectShape::Distinct,
                ReadSelectShape::GroupByHaving,
                ReadSelectShape::LeftJoinZeroCount,
                ReadSelectShape::TwoHopLookup,
            ]
            .into_iter()
            .map(BranchTaskKind::ReadSelect),
        )
        .chain([
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat),
            BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::CheckConstraintViolation),
        ])
        .map(adapt)
        .find(fresh)
        .expect("four-way forks have at most four occupied parent/sibling roles")
}

fn sanitize_session_for_turn_zero(session: &SessionEnvelope, root_task: &BranchTaskKind) -> SessionEnvelope {
    let mut out = session.clone();
    if matches!(
        root_task,
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::ReadOnlySessionMutation)
    ) {
        out.access_mode = SessionAccessMode::ReadOnly;
    }
    out
}

fn reconcile_turn_hazards(
    ctx: &TurnHazardContext<'_>,
    floor_relics: &[FloorRelic],
    raw_hazards: &[TurnHazardCard],
) -> Vec<TurnHazardCard> {
    let mut out: Vec<TurnHazardCard> = raw_hazards
        .iter()
        .copied()
        .filter(|h| h.is_compatible_with(ctx))
        .collect();
    out.dedup();

    let non_turn_count = floor_relics.len() + ctx.session.actor.actor_traits.len();
    match ctx.act {
        NurseryAct::EarlyGame => {
            if non_turn_count >= 1 {
                out.clear();
            } else {
                out.truncate(1);
            }
        }
        NurseryAct::MainGame => {
            if non_turn_count == 0 && out.is_empty() {
                if let Some(fallback) = TurnHazardCard::MAIN_POOL
                    .into_iter()
                    .find(|h| h.is_compatible_with(ctx))
                {
                    out.push(fallback);
                }
            }
            let cap = 2usize.saturating_sub(non_turn_count).max(usize::from(non_turn_count == 0));
            out.truncate(cap);
        }
        NurseryAct::XHard(_) => {
            let has_xhard_non_turn = floor_relics.iter().any(|r| r.min_act().tier_rank() == 2)
                || ctx
                    .session
                    .actor
                    .actor_traits
                    .iter()
                    .any(|a| a.min_act().tier_rank() == 2);
            if !has_xhard_non_turn && !out.iter().any(|h| h.min_act().tier_rank() == 2) {
                if let Some(xh) = TurnHazardCard::XHARD_POOL
                    .into_iter()
                    .find(|h| h.is_compatible_with(ctx) && !out.contains(h))
                {
                    out.insert(0, xh);
                }
            }
            let min_needed = 2usize.saturating_sub(non_turn_count);
            if out.len() < min_needed {
                for cand in TurnHazardCard::MAIN_POOL
                    .into_iter()
                    .chain(TurnHazardCard::XHARD_POOL)
                {
                    if out.len() >= min_needed {
                        break;
                    }
                    if cand.is_compatible_with(ctx) && !out.contains(&cand) {
                        out.push(cand);
                    }
                }
            }
            let cap = 3usize.saturating_sub(non_turn_count).max(min_needed);
            out.truncate(cap);
        }
    }
    out
}

struct SessionQueueEntry<'a> {
    parent_id: Option<usize>,
    parent_task: Option<BranchTaskKind>,
    session: SessionEnvelope,
    depth: usize,
    slot: usize,
    entering_state: NodeWorldState,
    rose: &'a EncounterRoseNode,
}

/// Flatten a forest of [`EncounterSessionSpec`]s onto `world`, carrying each session's
/// [`SessionEnvelope`] (`language`, `persona`, `schema_visibility`, `actor_traits`, `access_mode`)
/// invariant across every turn of its recursive [`EncounterRoseNode`] tree!
pub(crate) fn materialize_session_forest_on_world(
    world: ProceduralSqlWorld,
    sessions: &[EncounterSessionSpec],
    episode_index: usize,
    max_total_nodes: usize,
    tree_prefix: &str,
    order: ForestTraversalOrder,
) -> ScenarioBranchTree {
    let act = world.spec.act;
    let schema_archetype = world.spec.schema_archetype;
    let init_state = NodeWorldState::initial(&world);
    let mut nodes: Vec<ScenarioBranchNode> = Vec::with_capacity(max_total_nodes.min(128));
    let mut max_fanout = sessions.len().clamp(1, 4);
    let mut queue: VecDeque<SessionQueueEntry<'_>> = VecDeque::new();

    let drain_queue = |queue: &mut VecDeque<SessionQueueEntry<'_>>,
                       nodes: &mut Vec<ScenarioBranchNode>,
                       max_fanout: &mut usize| {
        while let Some(entry) = queue.pop_front() {
            if nodes.len() >= max_total_nodes {
                break;
            }
            let normalized_task = normalize_task_for_depth(
                entry.depth,
                entry.parent_task.as_ref(),
                entry.rose.turn.task.clone(),
            );
            let session = if entry.depth == 0 {
                sanitize_session_for_turn_zero(&entry.session, &normalized_task)
            } else {
                entry.session.clone()
            };
            let normalized_task = distinct_continuation(&world, &session, &entry, nodes, normalized_task);
            let active_floor_relics: Vec<FloorRelic> = world
                .spec
                .floor_relics
                .iter()
                .copied()
                .filter(|r| {
                    r.is_compatible_with_turn(
                        entry.depth,
                        &normalized_task,
                        &world,
                        session.actor.schema_visibility,
                    )
                })
                .collect();

            let ctx = TurnHazardContext {
                act,
                depth: entry.depth,
                task: &normalized_task,
                world: &world,
                session: &session,
                diagnostic_style: entry.rose.turn.diagnostic_style,
            };
            let turn_hazards = reconcile_turn_hazards(
                &ctx,
                &active_floor_relics,
                &entry.rose.turn.turn_hazards,
            );
            let turn_spec = TurnIntentSpec {
                task: normalized_task,
                opening_hint: entry.rose.turn.opening_hint,
                diagnostic_style: entry.rose.turn.diagnostic_style,
                fast_forward_distractor_probes: world.spec.table_count >= 10 && entry.depth == 0,
                turn_hazards,
            };

            let coord = BranchNodeCoord {
                node_id: nodes.len(),
                parent_node_id: entry.parent_id,
                depth: entry.depth,
                branch_slot: entry.slot,
            };
            let (nid, post_state) = push_synthesized_node(
                &world,
                nodes,
                coord,
                session.clone(),
                active_floor_relics,
                &entry.entering_state,
                &turn_spec,
            );

            let actual_task = nodes[nid].task_kind.clone();
            let expandable = !matches!(
                actual_task,
                BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousTwinRows)
            );
            if expandable && !entry.rose.children.is_empty() {
                *max_fanout = (*max_fanout).max(entry.rose.children.len().min(4));
                for (child_slot, child_rose) in entry.rose.children.iter().enumerate() {
                    queue.push_back(SessionQueueEntry {
                        parent_id: Some(nid),
                        parent_task: Some(actual_task.clone()),
                        session: session.clone(),
                        depth: entry.depth + 1,
                        slot: child_slot,
                        entering_state: post_state.clone(),
                        rose: child_rose,
                    });
                }
            }
        }
    };

    match order {
        ForestTraversalOrder::EncounterFloor => {
            for (slot, sess_spec) in sessions.iter().enumerate() {
                if nodes.len() >= max_total_nodes {
                    break;
                }
                queue.push_back(SessionQueueEntry {
                    parent_id: None,
                    parent_task: None,
                    session: sess_spec.session.clone(),
                    depth: 0,
                    slot,
                    entering_state: init_state.clone(),
                    rose: &sess_spec.root,
                });
                drain_queue(&mut queue, &mut nodes, &mut max_fanout);
            }
        }
        ForestTraversalOrder::LevelOrderBfs => {
            for (slot, sess_spec) in sessions.iter().enumerate() {
                queue.push_back(SessionQueueEntry {
                    parent_id: None,
                    parent_task: None,
                    session: sess_spec.session.clone(),
                    depth: 0,
                    slot,
                    entering_state: init_state.clone(),
                    rose: &sess_spec.root,
                });
            }
            drain_queue(&mut queue, &mut nodes, &mut max_fanout);
        }
    }

    let max_depth = nodes.iter().map(|n| n.coord.depth + 1).max().unwrap_or(1);
    ScenarioBranchTree {
        tree_id: format!("{tree_prefix}_{episode_index:03}_{}", world.domain_slug),
        episode_index,
        act,
        schema_archetype,
        world,
        branch_factor: max_fanout,
        max_depth,
        nodes,
    }
}

pub(crate) fn build_act_eval_suite_impl(
    act: NurseryAct,
    target_nodes: usize,
    episode_base: usize,
    seed: u64,
    visibility: Option<SchemaVisibility>,
) -> Vec<ScenarioBranchTree> {
    let total_target = if target_nodes == 0 {
        act.default_eval_target_nodes()
    } else {
        target_nodes
    };
    let per_world = act.default_nodes_per_world();
    let world_count = total_target.div_ceil(per_world).max(1);
    let archetypes = stratified_archetype_schedule(world_count, seed);
    let mut arch_cursors = eval_archetype_base_offsets(act);
    let mut runner = seeded_test_runner(mix64(seed, 0xAC7E_7A10 ^ (act.tier_rank() as u64)));

    let full_worlds = total_target / per_world;
    let mut deals = vec![FloorDeal::Weighted; world_count];
    let mut depths = vec![None; world_count];
    if act != NurseryAct::EarlyGame && full_worlds > 0 {
        let slots = draw_strategy(
            &mut runner,
            Just((0..full_worlds).collect::<Vec<_>>()).prop_shuffle(),
        );
        let paired_depth = draw_strategy(&mut runner, 2usize..=3);
        deals[slots[0]] = FloorDeal::PairedTwins;
        depths[slots[0]] = Some(paired_depth);
        if let Some(&other) = slots.get(1) {
            deals[other] = FloorDeal::Detective;
            depths[other] = Some(5 - paired_depth);
        }
    }
    let mut remaining = total_target;
    let mut trees = Vec::with_capacity(world_count);

    for (world_idx, archetype) in archetypes.into_iter().enumerate() {
        let node_budget = remaining.min(per_world).max(1);
        remaining = remaining.saturating_sub(node_budget);

        let arch_idx = match archetype {
            SchemaArchetype::CanonicalApp => 0,
            SchemaArchetype::NicheSoftwareOps => 1,
            SchemaArchetype::WildGuildAndPhysical => 2,
        };
        let arch_slot = arch_cursors[arch_idx];
        arch_cursors[arch_idx] += 1;

        let spec = world_spec_for_act(
            WorldPartition::HeldOutEval,
            act,
            archetype,
            arch_slot,
            world_idx,
            seed,
        );
        let spec = if let Some(depth) = depths[world_idx] {
            let mut stress = spec.stress_vector;
            stress.fk_chain_depth = depth;
            let relics = spec
                .floor_relics
                .into_iter()
                .filter(|r| depth == 3 || *r != FloorRelic::SoftDeletedGhosts)
                .collect::<Vec<_>>();
            ProceduralWorldSpec::from_stress_vector(
                spec.partition,
                spec.domain_index,
                stress,
                spec.pk_storage,
                spec.quoting,
                spec.nullable_real,
                spec.seed,
            )
            .with_act_and_archetype(act, archetype)
            .with_floor_relics(&relics)
        } else {
            spec
        };
        let world = ProceduralSqlWorld::new(spec);
        let episode_index = episode_base + world_idx;
        let tree = draw_strategy(
            &mut runner,
            arb_floor_tree(
                world,
                act,
                episode_index,
                node_budget,
                visibility,
                deals[world_idx],
            ),
        );
        trees.push(tree);
    }

    trees
}
