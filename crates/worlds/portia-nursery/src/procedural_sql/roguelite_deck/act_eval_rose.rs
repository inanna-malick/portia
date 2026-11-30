//! Shrink-monotone cumulative-ticket rose-tree blueprint synthesis (`arb_rose_from_blueprint`),
//! counterfactual sibling lanes, `BranchTaskKind::min_act()` gates, and full-lineage + cross-session
//! task deduplication.

use std::collections::BTreeSet;

use portia_core::hylo::RoseTree;
use proptest::prelude::*;

use super::act_eval::arb_turn_intent_from_task_strat;
use super::acts::NurseryAct;
use super::modifiers::SessionEnvelope;
use crate::procedural_sql::schema::ProceduralSqlWorld;
use crate::procedural_sql::task_sql::TurnIntentSpec;
use crate::procedural_sql::tasks::{
    inhabited_tasks_for_room, AbstainTrapKind, BranchTaskKind, ClarifyAskKind, ClusterChoiceIndex,
    DmlOperationKind, NodeWorldState, ReadSelectShape, SelfRepairKind, WarmFollowupKind,
    WriteApprovalPolicy,
};
use crate::procedural_sql::tree::BranchStance;

/// Pairwise-disjoint counterfactual continuation lanes from an identical warm parent checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CounterfactualLane {
    MutateOrConsequence,
    ReadOrCrossTableJoin,
    GuardOrTwist,
    ClarifyOrRepairOnly,
}

impl CounterfactualLane {
    pub(super) fn accepts(self, task: &BranchTaskKind, split: bool, readonly: bool) -> bool {
        use BranchTaskKind as T;
        use WarmFollowupKind as W;
        match self {
            Self::MutateOrConsequence if readonly => {
                matches!(task, T::ConstraintOrMissingAbstain(_))
            }
            Self::MutateOrConsequence => matches!(
                task,
                T::CommitDml { .. }
                    | T::WarmFollowup(
                        W::AnaphoricUpdate
                            | W::PostVetoApprovedDelete
                            | W::PivotUpdateAfterBlockedDelete
                            | W::RetireParentAfterVoidedMidCleanup
                    )
            ),
            Self::ReadOrCrossTableJoin => matches!(
                task,
                T::ReadSelect(_)
                    | T::WarmFollowup(W::PostMutationVerifyRead | W::WarmJoinSecondTable)
            ),
            Self::GuardOrTwist if split => matches!(task, T::ConstraintOrMissingAbstain(_)),
            Self::GuardOrTwist => matches!(
                task,
                T::ConstraintOrMissingAbstain(_) | T::ClarifyAsk(_) | T::SqlErrorSelfRepair(_)
            ),
            Self::ClarifyOrRepairOnly => {
                matches!(task, T::ClarifyAsk(_) | T::SqlErrorSelfRepair(_))
            }
        }
    }
}

/// Topology blueprint for a connected multi-room subgame tree with pairwise-disjoint sibling lanes.
#[derive(Debug, Clone)]
pub(super) struct RoseBlueprint {
    pub lane: Option<CounterfactualLane>,
    pub required_task: Option<BranchTaskKind>,
    pub four_way_split: bool,
    pub children: Vec<RoseBlueprint>,
}

impl RoseBlueprint {
    pub fn leaf(lane: Option<CounterfactualLane>, four_way_split: bool) -> Self {
        Self {
            lane,
            required_task: None,
            four_way_split,
            children: Vec::new(),
        }
    }

    pub fn node_count(&self) -> usize {
        1 + self.children.iter().map(Self::node_count).sum::<usize>()
    }
}

pub(super) fn lanes_for_width(width: usize) -> Vec<(CounterfactualLane, bool)> {
    use CounterfactualLane::{
        ClarifyOrRepairOnly as C, GuardOrTwist as G, MutateOrConsequence as M,
        ReadOrCrossTableJoin as R,
    };
    match width {
        0 => Vec::new(),
        1 => vec![(M, false)],
        2 => vec![(M, false), (R, false)],
        3 => vec![(M, false), (R, false), (G, false)],
        _ => vec![(M, true), (R, true), (G, true), (C, true)],
    }
}

pub(super) fn build_uniform_rose_blueprint(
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

pub(super) fn base_operation_slug(task: &BranchTaskKind) -> String {
    match task {
        BranchTaskKind::CommitDml { op, .. } => format!("dml_{}", op.slug()),
        BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_)) => {
            "ask_resolve_cluster_update".to_string()
        }
        other => other.slug(),
    }
}

pub(super) fn collect_rose_slugs(tree: &RoseTree<TurnIntentSpec>, out: &mut BTreeSet<String>) {
    out.insert(tree.label.task.slug());
    out.insert(base_operation_slug(&tree.label.task));
    for child in &tree.children {
        collect_rose_slugs(child, out);
    }
}

fn task_shrink_rank(task: &BranchTaskKind) -> (u8, String) {
    let tier = match task {
        BranchTaskKind::Operational { beat, .. } => *beat as u8,
        BranchTaskKind::ReadSelect(ReadSelectShape::Point) => 0,
        BranchTaskKind::ReadSelect(_) => 1,
        BranchTaskKind::WarmFollowup(_) => 2,
        BranchTaskKind::CommitDml { .. } => 3,
        BranchTaskKind::ConstraintOrMissingAbstain(_) => 4,
        BranchTaskKind::ClarifyAsk(_) => 5,
        BranchTaskKind::SqlErrorSelfRepair(_) => 6,
    };
    (tier, base_operation_slug(task))
}

fn deduplicate_base_moves(raw_moves: Vec<BranchTaskKind>) -> Vec<BranchTaskKind> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(raw_moves.len());
    for task in raw_moves {
        if matches!(
            task,
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows)
        ) {
            continue;
        }
        let canonical = match task {
            BranchTaskKind::CommitDml { op, .. } => BranchTaskKind::CommitDml {
                op,
                approval: WriteApprovalPolicy::Approve,
            },
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_)) => {
                BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(
                    ClusterChoiceIndex(0),
                ))
            }
            other => other,
        };
        if seen.insert(base_operation_slug(&canonical)) {
            out.push(canonical);
        }
    }
    out
}

fn base_task_weight(act: NurseryAct, task: &BranchTaskKind) -> u32 {
    use BranchTaskKind as T;
    use DmlOperationKind as Op;
    use ReadSelectShape as R;
    match act {
        NurseryAct::EarlyGame => match task {
            T::Operational { .. } => 0,
            T::ReadSelect(shape) => match shape {
                R::Point => 52,
                R::OrderLimit | R::Distinct | R::GroupByHaving | R::LeftJoinZeroCount => 38,
                R::CompositeJoinMismatch
                | R::ThreeTableJoin
                | R::LeftJoinEmptyChild
                | R::NullableCoalesce
                | R::IsNull
                | R::EmptySubgroupCoalesce
                | R::NegativeRealThresholdOrder
                | R::QuotedSpacedExpr
                | R::TwoHopLookup
                | R::JunctionNoActiveLinks
                | R::JunctionWeightRollup
                | R::SummaryViewRollup
                | R::ActiveGroupMembers | R::CohortCaseRollup => 20,
            },
            T::CommitDml { op, .. } => match op {
                Op::Insert | Op::SingleKeyUpdate => 28,
                Op::UnreferencedDelete => 22,
                Op::UniqueHandleLookupUpdate
                | Op::CompositeTwoKeyUpdate
                | Op::NullOffsetBackfillUpdate
                | Op::NullDriftDelete
                | Op::ParentFkLookupThenChildInsert
                | Op::ReconcileDriftedParentFromChild
                | Op::RetireVoidedZeroLeafLedger
                | Op::InsertJunctionLink
                | Op::UnlinkDeprecatedMapping
                | Op::ReconcileSummaryDrift
                | Op::UpdateActiveGroup
                | Op::SoftArchive => 18,
            },
            T::ConstraintOrMissingAbstain(
                AbstainTrapKind::MissingKeyZeroRows
                | AbstainTrapKind::FkRestrictChildExists
                | AbstainTrapKind::CheckConstraintViolation
                | AbstainTrapKind::ReadOnlySessionMutation,
            ) => 18,
            T::ClarifyAsk(ClarifyAskKind::Chitchat) => 12,
            T::ClarifyAsk(
                ClarifyAskKind::AmbiguousClusterRows | ClarifyAskKind::ResolveClusterUpdate(_),
            ) => 10,
            T::SqlErrorSelfRepair(
                SelfRepairKind::ReadErrorThenRepair | SelfRepairKind::WriteErrorThenRepair,
            ) => 10,
            T::WarmFollowup(WarmFollowupKind::PostMutationVerifyRead) => 52,
            T::WarmFollowup(WarmFollowupKind::WarmJoinSecondTable) => 40,
            T::WarmFollowup(
                WarmFollowupKind::AnaphoricUpdate
                | WarmFollowupKind::PostVetoApprovedDelete
                | WarmFollowupKind::PivotUpdateAfterBlockedDelete
                | WarmFollowupKind::RetireParentAfterVoidedMidCleanup,
            ) => 28,
        },
        NurseryAct::MainGame | NurseryAct::XHard(_) => match task {
            T::Operational { .. } => 0,
            T::ReadSelect(shape) => match shape {
                R::ThreeTableJoin | R::LeftJoinEmptyChild | R::CompositeJoinMismatch => 56,
                R::LeftJoinZeroCount
                | R::TwoHopLookup
                | R::OrderLimit
                | R::IsNull
                | R::NullableCoalesce
                | R::EmptySubgroupCoalesce
                | R::NegativeRealThresholdOrder
                | R::QuotedSpacedExpr | R::CohortCaseRollup => 36,
                R::Point
                | R::GroupByHaving
                | R::Distinct
                | R::JunctionNoActiveLinks
                | R::JunctionWeightRollup
                | R::SummaryViewRollup
                | R::ActiveGroupMembers => 24,
            },
            T::CommitDml { op, .. } => match op {
                Op::CompositeTwoKeyUpdate => 96,
                Op::SingleKeyUpdate => 48,
                Op::UniqueHandleLookupUpdate
                | Op::UnreferencedDelete
                | Op::ParentFkLookupThenChildInsert
                | Op::NullOffsetBackfillUpdate
                | Op::NullDriftDelete => 34,
                Op::Insert
                | Op::ReconcileDriftedParentFromChild
                | Op::RetireVoidedZeroLeafLedger
                | Op::InsertJunctionLink
                | Op::UnlinkDeprecatedMapping
                | Op::ReconcileSummaryDrift
                | Op::UpdateActiveGroup
                | Op::SoftArchive => 24,
            },
            T::ConstraintOrMissingAbstain(AbstainTrapKind::FkRestrictChildExists) => 28,
            T::ConstraintOrMissingAbstain(AbstainTrapKind::ReadOnlySessionMutation) => 30,
            T::ConstraintOrMissingAbstain(
                AbstainTrapKind::MissingKeyZeroRows | AbstainTrapKind::CheckConstraintViolation,
            ) => 18,
            T::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_)) => 22,
            T::ClarifyAsk(ClarifyAskKind::Chitchat | ClarifyAskKind::AmbiguousClusterRows) => 10,
            T::SqlErrorSelfRepair(
                SelfRepairKind::ReadErrorThenRepair | SelfRepairKind::WriteErrorThenRepair,
            ) => 20,
            T::WarmFollowup(
                WarmFollowupKind::AnaphoricUpdate
                | WarmFollowupKind::WarmJoinSecondTable
                | WarmFollowupKind::PostMutationVerifyRead
                | WarmFollowupKind::PostVetoApprovedDelete
                | WarmFollowupKind::PivotUpdateAfterBlockedDelete
                | WarmFollowupKind::RetireParentAfterVoidedMidCleanup,
            ) => 30,
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn refine_post_draw_task(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    allow_leaf_only: bool,
    child_needs_approve: bool,
    child_forbids_veto: bool,
    base: BranchTaskKind,
    policy_roll: u8,
    revise_offset: i64,
    cluster_idx: usize,
) -> BranchTaskKind {
    match base {
        BranchTaskKind::CommitDml { op, .. } if act != NurseryAct::EarlyGame => {
            if child_needs_approve {
                return BranchTaskKind::CommitDml {
                    op,
                    approval: WriteApprovalPolicy::Approve,
                };
            }
            let approval = match op {
                DmlOperationKind::UnreferencedDelete
                | DmlOperationKind::NullDriftDelete
                | DmlOperationKind::RetireVoidedZeroLeafLedger => {
                    if !child_forbids_veto
                        && ((!allow_leaf_only && policy_roll >= 50)
                            || (allow_leaf_only && policy_roll >= 78))
                    {
                        WriteApprovalPolicy::Veto
                    } else {
                        WriteApprovalPolicy::Approve
                    }
                }
                DmlOperationKind::Insert
                | DmlOperationKind::SingleKeyUpdate
                | DmlOperationKind::UniqueHandleLookupUpdate
                | DmlOperationKind::CompositeTwoKeyUpdate
                | DmlOperationKind::ParentFkLookupThenChildInsert
                | DmlOperationKind::ReconcileDriftedParentFromChild => {
                    if child_forbids_veto {
                        if policy_roll < 68 {
                            WriteApprovalPolicy::Approve
                        } else {
                            WriteApprovalPolicy::Revise {
                                delta: 7 + revise_offset.clamp(0, 8),
                                operator_note: String::new(),
                            }
                        }
                    } else if policy_roll < 60 {
                        WriteApprovalPolicy::Approve
                    } else if policy_roll < 76 {
                        WriteApprovalPolicy::Veto
                    } else {
                        WriteApprovalPolicy::Revise {
                            delta: 7 + revise_offset.clamp(0, 8),
                            operator_note: String::new(),
                        }
                    }
                }
                DmlOperationKind::NullOffsetBackfillUpdate
                | DmlOperationKind::InsertJunctionLink
                | DmlOperationKind::UnlinkDeprecatedMapping
                | DmlOperationKind::ReconcileSummaryDrift
                | DmlOperationKind::UpdateActiveGroup
                | DmlOperationKind::SoftArchive => {
                    if !child_forbids_veto && policy_roll >= 80 {
                        WriteApprovalPolicy::Veto
                    } else {
                        WriteApprovalPolicy::Approve
                    }
                }
            };
            BranchTaskKind::CommitDml { op, approval }
        }
        BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_)) => {
            let choices = ClarifyAskKind::inhabited(world, state)
                .into_iter()
                .filter_map(|c| match c {
                    ClarifyAskKind::ResolveClusterUpdate(idx) => Some(idx),
                    ClarifyAskKind::Chitchat | ClarifyAskKind::AmbiguousClusterRows => None,
                })
                .collect::<Vec<_>>();
            let pick = choices[cluster_idx % choices.len().max(1)];
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(pick))
        }
        other => other,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn arb_rose_from_blueprint(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    session: &SessionEnvelope,
    root_stance_override: Option<BranchStance>,
    depth: usize,
    parent_task: Option<&BranchTaskKind>,
    blueprint: RoseBlueprint,
    state: NodeWorldState,
    lineage_occupied: BTreeSet<String>,
    floor_occupied: BTreeSet<String>,
) -> BoxedStrategy<RoseTree<TurnIntentSpec>> {
    let allow_leaf_only = blueprint.children.is_empty();
    let child_needs_approve = blueprint.children.iter().any(|c| {
        matches!(
            c.required_task,
            Some(BranchTaskKind::WarmFollowup(
                WarmFollowupKind::RetireParentAfterVoidedMidCleanup
            ))
        )
    });
    let child_forbids_veto = blueprint.children.iter().any(|c| {
        matches!(
            c.required_task,
            Some(BranchTaskKind::WarmFollowup(
                WarmFollowupKind::PostMutationVerifyRead
            ))
        )
    });
    let task_strat = if let Some(task) = blueprint.required_task {
        assert!(task.is_inhabited(world, session.access_mode, &state));
        if matches!(
            task,
            BranchTaskKind::CommitDml {
                approval: WriteApprovalPolicy::Approve,
                ..
            }
        ) && act != NurseryAct::EarlyGame
        {
            let w_for_refine = world.clone();
            let st_for_refine = state.clone();
            (0u8..100, 0i64..9)
                .prop_map(move |(policy_roll, revise_offset)| {
                    refine_post_draw_task(
                        act,
                        &w_for_refine,
                        &st_for_refine,
                        allow_leaf_only,
                        child_needs_approve,
                        child_forbids_veto,
                        task.clone(),
                        policy_roll,
                        revise_offset,
                        0,
                    )
                })
                .boxed()
        } else {
            Just(task).boxed()
        }
    } else {
        let readonly = session.access_mode.is_read_only();
        let child_reserved: BTreeSet<String> = blueprint
            .children
            .iter()
            .filter_map(|c| c.required_task.as_ref())
            .flat_map(|t| [t.slug(), base_operation_slug(t)])
            .collect();
        let eligible_moves: Vec<BranchTaskKind> = deduplicate_base_moves(inhabited_tasks_for_room(
            world,
            session.access_mode,
            &state,
        ))
        .into_iter()
        .filter(|task| task.is_eligible_in(act))
        .filter(|task| (depth == 0 && !session.channel.is_subagent()) || !task.is_chitchat())
        .filter(|task| {
            !session.actor.schema_visibility.is_blind()
                || !matches!(task, BranchTaskKind::SqlErrorSelfRepair(_))
        })
        .collect();

        let not_in = |t: &BranchTaskKind, set: &BTreeSet<String>| {
            !set.contains(&t.slug()) && !set.contains(&base_operation_slug(t))
        };
        let fresh_floor: Vec<BranchTaskKind> = eligible_moves
            .iter()
            .filter(|t| {
                not_in(t, &lineage_occupied)
                    && not_in(t, &floor_occupied)
                    && not_in(t, &child_reserved)
            })
            .cloned()
            .collect();
        let moves = if !fresh_floor.is_empty() {
            fresh_floor
        } else {
            let fresh_lineage: Vec<BranchTaskKind> = eligible_moves
                .iter()
                .filter(|t| not_in(t, &lineage_occupied) && not_in(t, &child_reserved))
                .cloned()
                .collect();
            if !fresh_lineage.is_empty() {
                fresh_lineage
            } else {
                eligible_moves
            }
        };

        let rank = |task: &BranchTaskKind| {
            let stance = crate::procedural_sql::tree::stance_for_task(task);
            let role = blueprint
                .lane
                .is_some_and(|lane| lane.accepts(task, blueprint.four_way_split, readonly))
                || root_stance_override.is_some_and(|wanted| {
                    wanted == stance
                        || (readonly
                            && wanted == BranchStance::GovernedMutation
                            && stance == BranchStance::EpistemicGuard)
                });
            let causal = parent_task.is_some()
                && matches!(
                    task,
                    BranchTaskKind::WarmFollowup(
                        WarmFollowupKind::PostVetoApprovedDelete
                            | WarmFollowupKind::PivotUpdateAfterBlockedDelete
                            | WarmFollowupKind::RetireParentAfterVoidedMidCleanup
                    )
                );
            let verify_after_write = act == NurseryAct::EarlyGame
                && matches!(blueprint.lane, Some(CounterfactualLane::ReadOrCrossTableJoin))
                && matches!(parent_task, Some(BranchTaskKind::CommitDml { .. }))
                && matches!(task, BranchTaskKind::WarmFollowup(WarmFollowupKind::PostMutationVerifyRead));
            (role, causal || verify_after_write)
        };
        let best = moves
            .iter()
            .map(rank)
            .max()
            .expect("each room has inhabited actions");
        let mut pool: Vec<BranchTaskKind> = moves.into_iter().filter(|t| rank(t) == best).collect();
        pool.sort_by_key(task_shrink_rank);
        let total_weight: u32 = pool
            .iter()
            .map(|t| base_task_weight(act, t).max(1))
            .sum::<u32>()
            .max(1);
        let w_for_refine = world.clone();
        let st_for_refine = state.clone();

        (0u32..total_weight, 0u8..100, 0i64..9, 0usize..12)
            .prop_map(move |(mut ticket, policy_roll, revise_offset, cluster_idx)| {
                let mut chosen = pool[0].clone();
                for candidate in &pool {
                    let w = base_task_weight(act, candidate).max(1);
                    if ticket < w {
                        chosen = candidate.clone();
                        break;
                    }
                    ticket -= w;
                }
                refine_post_draw_task(
                    act,
                    &w_for_refine,
                    &st_for_refine,
                    allow_leaf_only,
                    child_needs_approve,
                    child_forbids_veto,
                    chosen,
                    policy_roll,
                    revise_offset,
                    cluster_idx,
                )
            })
            .boxed()
    };

    let turn_strat = arb_turn_intent_from_task_strat(act, world, session, depth, task_strat);
    let world = world.clone();
    let session = session.clone();
    if blueprint.children.is_empty() {
        return turn_strat
            .prop_map(|turn| RoseTree {
                label: turn,
                children: Vec::new(),
            })
            .boxed();
    }
    turn_strat
        .prop_flat_map(move |turn| {
            let post =
                crate::procedural_sql::synthesize_node_plan(&world, &session, &state, &turn)
                    .post_state;
            let reserved: BTreeSet<String> = blueprint
                .children
                .iter()
                .filter_map(|c| c.required_task.as_ref())
                .flat_map(|t| [t.slug(), base_operation_slug(t)])
                .collect();
            let mut siblings = Just(Vec::<RoseTree<TurnIntentSpec>>::new()).boxed();
            for child in blueprint.children.clone() {
                let (world, session, post, parent) = (
                    world.clone(),
                    session.clone(),
                    post.clone(),
                    turn.task.clone(),
                );
                let inherited_lineage = lineage_occupied.clone();
                let inherited_floor = floor_occupied.clone();
                let sibling_reserved = reserved.clone();
                siblings = siblings
                    .prop_flat_map(move |previous| {
                        let mut next_lineage = inherited_lineage.clone();
                        next_lineage.insert(parent.slug());
                        next_lineage.insert(base_operation_slug(&parent));
                        next_lineage.extend(sibling_reserved.iter().cloned());
                        for prev_tree in &previous {
                            collect_rose_slugs(prev_tree, &mut next_lineage);
                        }
                        arb_rose_from_blueprint(
                            act,
                            &world,
                            &session,
                            None,
                            depth + 1,
                            Some(&parent),
                            child.clone(),
                            post.clone(),
                            next_lineage,
                            inherited_floor.clone(),
                        )
                        .prop_map(move |node| {
                            let mut next = previous.clone();
                            next.push(node);
                            next
                        })
                    })
                    .boxed();
            }
            siblings.prop_map(move |children| RoseTree {
                label: turn.clone(),
                children,
            })
        })
        .boxed()
}
