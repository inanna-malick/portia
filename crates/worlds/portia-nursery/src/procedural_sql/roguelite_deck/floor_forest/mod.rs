//! Floor-level session-forest blueprints, sequential cross-session deduplication,
//! and `ScenarioBranchTree` materialization (`materialize.rs`).

mod materialize;
mod suite;

pub(crate) use materialize::{materialize_session_forest_on_world, ForestTraversalOrder};
pub(crate) use suite::build_act_eval_suite_impl;

use std::collections::BTreeSet;

use portia_core::hylo::RoseTree;
use proptest::prelude::*;

use super::act_eval::{
    arb_rose_from_blueprint, arb_session_envelope_with_overrides, arb_turn_intent_from_task_strat,
    blind_prob_for_world, collect_rose_slugs, CounterfactualLane, EncounterSessionSpec,
    RoseBlueprint,
};
use super::acts::NurseryAct;
use super::modifiers::{ActorChannelCard, InteractionChannel, SchemaVisibility, SessionAccessMode};
use crate::partition::ScenarioLanguage;
use crate::procedural_sql::schema::ProceduralSqlWorld;
use crate::procedural_sql::tasks::{
    AbstainTrapKind, BranchTaskKind, ClarifyAskKind, ClusterChoiceIndex, DmlOperationKind,
    NodeWorldState, ReadSelectShape, WarmFollowupKind, WriteApprovalPolicy,
};
use crate::procedural_sql::tree::BranchStance;

/// Optional stratified session-level overrides (`channel`, `language`, `visibility`, `access_mode`, `actor_traits`).
#[derive(Debug, Clone, Default)]
pub(super) struct SessionSlotOverride {
    pub channel: InteractionChannel,
    pub language: Option<ScenarioLanguage>,
    pub visibility: Option<SchemaVisibility>,
    pub access_mode: Option<SessionAccessMode>,
    pub actor_traits: Option<Vec<ActorChannelCard>>,
    pub secondary_task_anchor: Option<BranchTaskKind>,
}

#[derive(Debug, Clone)]
pub(super) enum FloorAnchorPlan {
    Weighted,
    Unpaired,
    PairedClusters,
    DetectivePair,
    LightSignature(Vec<BranchTaskKind>),
}

fn early_primary_blueprint(second_branch_guard: bool) -> RoseBlueprint {
    let (second_lane, d2_lane) = if second_branch_guard {
        (CounterfactualLane::GuardOrTwist, None)
    } else {
        (
            CounterfactualLane::ReadOrCrossTableJoin,
            Some(CounterfactualLane::ReadOrCrossTableJoin),
        )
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
                children: vec![RoseBlueprint::leaf(d2_lane, false)],
            },
            RoseBlueprint::leaf(Some(second_lane), false),
        ],
    }
}

fn main_tree_a_blueprint() -> RoseBlueprint {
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

fn xhard_fork_blueprint(alt_guard: bool) -> RoseBlueprint {
    let second_lane = if alt_guard {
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

fn xhard_chain_blueprint(alt_guard: bool, readonly: bool) -> RoseBlueprint {
    let (d1_lane, d2_lane) = if readonly {
        (
            CounterfactualLane::ReadOrCrossTableJoin,
            CounterfactualLane::GuardOrTwist,
        )
    } else if alt_guard {
        (
            CounterfactualLane::MutateOrConsequence,
            CounterfactualLane::GuardOrTwist,
        )
    } else {
        (
            CounterfactualLane::MutateOrConsequence,
            CounterfactualLane::ReadOrCrossTableJoin,
        )
    };
    RoseBlueprint {
        required_task: None,
        lane: None,
        four_way_split: false,
        children: vec![RoseBlueprint {
            required_task: None,
            lane: Some(d1_lane),
            four_way_split: false,
            children: vec![RoseBlueprint::leaf(Some(d2_lane), false)],
        }],
    }
}

fn detective_arc(world: &ProceduralSqlWorld, alt_join: bool) -> (BranchTaskKind, BranchTaskKind) {
    let (op, aftermath) = if world.child_schema().is_some() {
        (
            DmlOperationKind::ReconcileDriftedParentFromChild,
            if alt_join {
                WarmFollowupKind::WarmJoinSecondTable
            } else {
                WarmFollowupKind::PostMutationVerifyRead
            },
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

fn arb_session_from_blueprint(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    root_stance_override: Option<BranchStance>,
    blueprint: RoseBlueprint,
    slot_override: SessionSlotOverride,
    floor_occupied: BTreeSet<String>,
) -> BoxedStrategy<EncounterSessionSpec> {
    let world_clone = world.clone();
    let blind_p = blind_prob_for_world(act, world);
    arb_session_envelope_with_overrides(
        slot_override.channel,
        act,
        blind_p,
        slot_override.language,
        slot_override.visibility,
        slot_override.access_mode,
        slot_override.actor_traits,
    )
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
            NodeWorldState::initial(&world_clone),
            BTreeSet::new(),
            floor_occupied.clone(),
        )
        .prop_map(move |root| EncounterSessionSpec {
            session: s_clone.clone(),
            root,
        })
    })
    .boxed()
}

fn arb_paired_session(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    slot_override: SessionSlotOverride,
    include_independent: bool,
) -> BoxedStrategy<EncounterSessionSpec> {
    let world_clone = world.clone();
    let blind_p = blind_prob_for_world(act, world);
    let k = world.sorted_candidate_ids().len();
    (
        arb_session_envelope_with_overrides(
            slot_override.channel,
            act,
            blind_p,
            slot_override.language,
            slot_override.visibility,
            Some(SessionAccessMode::ReadWrite),
            slot_override.actor_traits,
        ),
        0..k,
        1..k,
        any::<bool>(),
    )
        .prop_flat_map(move |(session, first_idx, delta, alt_join)| {
            let second_choice = ClusterChoiceIndex((first_idx + delta) % k);
            let (detective, aftermath) = detective_arc(&world_clone, alt_join);
            let turn = |depth, task| {
                arb_turn_intent_from_task_strat(
                    act,
                    &world_clone,
                    &session,
                    depth,
                    Just(task).boxed(),
                )
            };
            (
                turn(0, detective),
                turn(
                    1,
                    BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(
                        ClusterChoiceIndex(first_idx),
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
                        ClarifyAskKind::ResolveClusterUpdate(second_choice),
                    );
                    let leaf = |t| RoseTree {
                        label: t,
                        children: vec![],
                    };
                    let cluster = |t| RoseTree {
                        label: t,
                        children: vec![leaf(followup.clone())],
                    };
                    let children = if include_independent {
                        let branches = [cluster(first), cluster(second), leaf(independent)];
                        order.iter().map(|&i| branches[i].clone()).collect()
                    } else {
                        let branches = [cluster(first), cluster(second)];
                        order
                            .iter()
                            .copied()
                            .filter(|&i| i < 2)
                            .map(|i| branches[i].clone())
                            .collect()
                    };
                    EncounterSessionSpec {
                        session: session.clone(),
                        root: RoseTree {
                            label: root,
                            children,
                        },
                    }
                })
        })
        .boxed()
}

pub(super) fn arb_floor_forest_with_anchors(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    target_nodes: usize,
    visibility: Option<SchemaVisibility>,
    anchor_plan: FloorAnchorPlan,
    session_overrides: Vec<SessionSlotOverride>,
) -> BoxedStrategy<Vec<EncounterSessionSpec>> {
    let budget = target_nodes.max(1);
    let core_stances = if act == NurseryAct::EarlyGame {
        vec![
            BranchStance::AnalyticalRead,
            BranchStance::AnalyticalRead,
            BranchStance::GovernedMutation,
            BranchStance::EpistemicGuard,
            BranchStance::EpistemicGuard,
        ]
    } else {
        vec![
            BranchStance::GovernedMutation,
            BranchStance::AnalyticalRead,
            BranchStance::EpistemicGuard,
        ]
    };
    let world_clone = world.clone();
    let any_readonly = session_overrides
        .iter()
        .any(|ov| ov.access_mode == Some(SessionAccessMode::ReadOnly));
    let can_pair = !any_readonly
        && world.sorted_candidate_ids().len() >= 2
        && act != NurseryAct::EarlyGame
        && budget >= act.default_nodes_per_world()
        && (world.child_schema().is_some() || world.star_schema().is_some());
    let paired_strat = match &anchor_plan {
        FloorAnchorPlan::Weighted => {
            if can_pair {
                prop::bool::weighted(0.15).boxed()
            } else {
                Just(false).boxed()
            }
        }
        FloorAnchorPlan::PairedClusters => Just(can_pair).boxed(),
        FloorAnchorPlan::Unpaired
        | FloorAnchorPlan::DetectivePair
        | FloorAnchorPlan::LightSignature(_) => Just(false).boxed(),
    };
    let sig_cards = match &anchor_plan {
        FloorAnchorPlan::LightSignature(cards) => cards.clone(),
        FloorAnchorPlan::Weighted
        | FloorAnchorPlan::Unpaired
        | FloorAnchorPlan::PairedClusters
        | FloorAnchorPlan::DetectivePair => Vec::new(),
    };
    let is_detective_pair = matches!(anchor_plan, FloorAnchorPlan::DetectivePair);
    let force_rw_primary = !matches!(anchor_plan, FloorAnchorPlan::Weighted | FloorAnchorPlan::Unpaired);
    let sec_readonly = session_overrides
        .get(1)
        .is_some_and(|ov| ov.access_mode == Some(SessionAccessMode::ReadOnly));

    (
        Just(core_stances).prop_shuffle(),
        0u8..10,
        paired_strat,
        any::<bool>(),
        Just([0usize, 1, 2].to_vec()).prop_shuffle(),
    )
        .prop_flat_map(move |(stances, branch_roll, paired, sig_at_root, slots)| {
            let alt_guard = if act == NurseryAct::EarlyGame {
                branch_roll >= 6
            } else {
                branch_roll >= 5
            };
            let mut blueprints: Vec<(Option<BranchStance>, RoseBlueprint)> = match act {
                NurseryAct::EarlyGame => vec![
                    (Some(stances[0]), early_primary_blueprint(alt_guard)),
                    (Some(stances[1]), RoseBlueprint::leaf(None, false)),
                ],
                NurseryAct::MainGame => vec![
                    (Some(stances[0]), main_tree_a_blueprint()),
                    (Some(stances[1]), main_tree_b_blueprint(alt_guard)),
                ],
                NurseryAct::XHard(_) => {
                    if paired {
                        vec![
                            (Some(stances[0]), xhard_fork_blueprint(alt_guard)),
                            (Some(stances[1]), RoseBlueprint::leaf(None, false)),
                        ]
                    } else {
                        vec![
                            (Some(stances[0]), xhard_fork_blueprint(alt_guard)),
                            (
                                Some(stances[1]),
                                xhard_chain_blueprint(!alt_guard, sec_readonly),
                            ),
                        ]
                    }
                }
            };

            if paired && act == NurseryAct::MainGame {
                blueprints[1].1.children.pop();
            }

            if !paired && !sig_cards.is_empty() {
                let (ref mut root_stance, ref mut bp) = blueprints[0];
                let mut cards = sig_cards.clone();
                if cards.len() >= 2
                    && matches!(
                        cards[0],
                        BranchTaskKind::CommitDml {
                            op: DmlOperationKind::SoftArchive,
                            ..
                        }
                    )
                {
                    cards.swap(0, 1);
                }
                let can_place_first_at_root = sig_at_root
                    || (cards.len() >= 2
                        && matches!(
                            cards[1],
                            BranchTaskKind::CommitDml {
                                op: DmlOperationKind::SoftArchive,
                                ..
                            }
                        ));
                let mut iter = cards.into_iter();
                if can_place_first_at_root {
                    if let Some(root_card) = iter.next() {
                        bp.required_task = Some(root_card);
                    }
                } else {
                    *root_stance = Some(BranchStance::AnalyticalRead);
                }
                let child_len = bp.children.len();
                for (slot, task) in slots
                    .iter()
                    .copied()
                    .filter(|&s| s < child_len)
                    .zip(iter)
                {
                    bp.children[slot].required_task = Some(task);
                }
            }

            if paired && matches!(act, NurseryAct::XHard(_)) && world_clone.star_schema().is_some()
            {
                blueprints[1].1.required_task =
                    Some(BranchTaskKind::ReadSelect(ReadSelectShape::ThreeTableJoin));
            }

            if !paired && is_detective_pair {
                let (root, aftermath) = detective_arc(&world_clone, sig_at_root);
                blueprints[0].1.required_task = Some(root);
                if !blueprints[0].1.children.is_empty() {
                    blueprints[0].1.children[0].required_task = Some(aftermath);
                }
                if world_clone.star_schema().is_some() && blueprints[0].1.children.len() >= 2 {
                    blueprints[0].1.children[1].required_task =
                        Some(BranchTaskKind::ReadSelect(ReadSelectShape::ThreeTableJoin));
                }
            }

            let paired_root_nodes = if act == NurseryAct::MainGame { 6 } else { 5 };
            let mut planned: usize = blueprints.iter().map(|(_, bp)| bp.node_count()).sum();
            if paired {
                planned = planned + paired_root_nodes - blueprints[0].1.node_count();
            }
            let mut cursor = blueprints.len();
            while planned < budget {
                let extra_bp = match act {
                    NurseryAct::EarlyGame => early_primary_blueprint(!alt_guard),
                    NurseryAct::MainGame => main_tree_b_blueprint(!alt_guard),
                    NurseryAct::XHard(_) => xhard_chain_blueprint(!alt_guard, false),
                };
                planned += extra_bp.node_count();
                blueprints.push((Some(stances[cursor % stances.len()]), extra_bp));
                cursor += 1;
            }

            let include_independent = act == NurseryAct::MainGame;
            let mut seq =
                Just((Vec::<EncounterSessionSpec>::new(), BTreeSet::<String>::new())).boxed();
            for (idx, (root_stance, mut bp)) in blueprints.into_iter().enumerate() {
                let ov = session_overrides.get(idx).cloned().unwrap_or_default();
                let mut eff_ov = SessionSlotOverride {
                    channel: ov.channel,
                    language: ov.language,
                    visibility: ov.visibility.or(visibility),
                    access_mode: ov.access_mode,
                    actor_traits: ov.actor_traits,
                    secondary_task_anchor: ov.secondary_task_anchor.clone(),
                };
                if visibility.is_none()
                    && world_clone.spec.quoting
                        == crate::procedural_sql::schema::QuotingStyle::OpaqueGibberish
                    && eff_ov.visibility == Some(SchemaVisibility::BlindDomainConcepts)
                {
                    eff_ov.visibility = Some(SchemaVisibility::NamedIdentifiers);
                }
                if idx == 0 && force_rw_primary {
                    eff_ov.access_mode = Some(SessionAccessMode::ReadWrite);
                }
                if !paired && idx == 1 && eff_ov.access_mode != Some(SessionAccessMode::ReadOnly) {
                    if let Some(anchor_task) = ov.secondary_task_anchor {
                        if bp.children.is_empty() && bp.required_task.is_none() {
                            bp.required_task = Some(anchor_task);
                        } else if !bp.children.is_empty() && bp.children[0].required_task.is_none()
                        {
                            bp.children[0].required_task = Some(anchor_task);
                        }
                    }
                }
                if eff_ov.access_mode == Some(SessionAccessMode::ReadOnly)
                    && bp.required_task.is_none()
                    && act != NurseryAct::EarlyGame
                {
                    bp.required_task = Some(BranchTaskKind::ConstraintOrMissingAbstain(
                        AbstainTrapKind::ReadOnlySessionMutation,
                    ));
                }
                let w_inner = world_clone.clone();
                seq = seq
                    .prop_flat_map(move |(prev_sessions, occupied)| {
                        let strat = if paired && idx == 0 {
                            arb_paired_session(act, &w_inner, eff_ov.clone(), include_independent)
                        } else {
                            arb_session_from_blueprint(
                                act,
                                &w_inner,
                                root_stance,
                                bp.clone(),
                                eff_ov.clone(),
                                occupied.clone(),
                            )
                        };
                        strat.prop_map(move |sess| {
                            let mut next_occ = occupied.clone();
                            collect_rose_slugs(&sess.root, &mut next_occ);
                            let mut next_sessions = prev_sessions.clone();
                            next_sessions.push(sess);
                            (next_sessions, next_occ)
                        })
                    })
                    .boxed();
            }
            seq.prop_map(|(sessions, _)| sessions).boxed()
        })
        .boxed()
}
