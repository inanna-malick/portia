//! Floor-level session-forest blueprints, sequential cross-session deduplication,
//! inverse-breadth weighted turn-hazard reconciliation, and `ScenarioBranchTree` materialization.

mod suite;

pub(crate) use suite::build_act_eval_suite_impl;

use std::collections::{BTreeSet, VecDeque};

use portia_core::hylo::RoseTree;
use proptest::prelude::*;

use super::act_eval::{
    arb_rose_from_blueprint, arb_session_envelope_with_overrides, arb_turn_intent_from_task_strat,
    blind_prob_for_world, collect_rose_slugs, CounterfactualLane, EncounterSessionSpec,
    RoseBlueprint,
};
use super::acts::NurseryAct;
use super::modifiers::{FloorRelic, SchemaVisibility, SessionAccessMode, SessionEnvelope};
use super::turn_hazards::{TurnHazardCard, TurnHazardContext};
use crate::partition::ScenarioLanguage;
use crate::procedural_sql::lexicon::mix64;
use crate::procedural_sql::schema::ProceduralSqlWorld;
use crate::procedural_sql::task_sql::TurnIntentSpec;
use crate::procedural_sql::tasks::{
    AbstainTrapKind, BranchTaskKind, ClarifyAskKind, ClusterChoiceIndex, DmlOperationKind,
    NodeWorldState, WarmFollowupKind, WriteApprovalPolicy,
};
use crate::procedural_sql::tree::{
    push_synthesized_node, BranchNodeCoord, BranchStance, ScenarioBranchNode, ScenarioBranchTree,
};

/// Traversal order when flattening a forest of [`EncounterSessionSpec`]s onto a [`ScenarioBranchTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ForestTraversalOrder {
    EncounterFloor,
    LevelOrderBfs,
}

/// Optional stratified session-level overrides (`language`, `visibility`, `access_mode`).
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct SessionSlotOverride {
    pub language: Option<ScenarioLanguage>,
    pub visibility: Option<SchemaVisibility>,
    pub access_mode: Option<SessionAccessMode>,
}

#[derive(Debug, Clone)]
pub(super) enum FloorAnchorPlan {
    Weighted,
    PairedClusters,
    DetectivePair,
    LightSignature(Vec<BranchTaskKind>),
}

fn early_primary_blueprint(second_branch_guard: bool) -> RoseBlueprint {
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

fn xhard_primary_blueprint(alt_guard: bool) -> RoseBlueprint {
    let third_lane = if alt_guard {
        CounterfactualLane::ClarifyOrRepairOnly
    } else {
        CounterfactualLane::GuardOrTwist
    };
    RoseBlueprint {
        required_task: None,
        lane: None,
        four_way_split: alt_guard,
        children: vec![
            RoseBlueprint {
                required_task: None,
                lane: Some(CounterfactualLane::MutateOrConsequence),
                four_way_split: alt_guard,
                children: vec![RoseBlueprint::leaf(None, false)],
            },
            RoseBlueprint {
                required_task: None,
                lane: Some(CounterfactualLane::ReadOrCrossTableJoin),
                four_way_split: alt_guard,
                children: vec![RoseBlueprint::leaf(None, false)],
            },
            RoseBlueprint::leaf(Some(third_lane), alt_guard),
        ],
    }
}

fn detective_arc(world: &ProceduralSqlWorld) -> (BranchTaskKind, BranchTaskKind) {
    let (op, aftermath) = if world.child_schema().is_some() {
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
        act,
        blind_p,
        slot_override.language,
        slot_override.visibility,
        slot_override.access_mode,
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
) -> BoxedStrategy<EncounterSessionSpec> {
    let world_clone = world.clone();
    let blind_p = blind_prob_for_world(act, world);
    let k = world.sorted_candidate_ids().len();
    (
        arb_session_envelope_with_overrides(
            act,
            blind_p,
            slot_override.language,
            slot_override.visibility,
            Some(SessionAccessMode::ReadWrite),
        ),
        0..k,
        1..k,
    )
        .prop_flat_map(move |(session, first_idx, delta)| {
            let second_choice = ClusterChoiceIndex((first_idx + delta) % k);
            let (detective, aftermath) = detective_arc(&world_clone);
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
                    let branches = [cluster(first), cluster(second), leaf(independent)];
                    EncounterSessionSpec {
                        session: session.clone(),
                        root: RoseTree {
                            label: root,
                            children: order.iter().map(|&i| branches[i].clone()).collect(),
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
    let core_stances = vec![
        BranchStance::GovernedMutation,
        BranchStance::AnalyticalRead,
        BranchStance::EpistemicGuard,
    ];
    let world_clone = world.clone();
    let can_pair = world.sorted_candidate_ids().len() >= 2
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
        FloorAnchorPlan::DetectivePair | FloorAnchorPlan::LightSignature(_) => Just(false).boxed(),
    };
    let sig_cards = match &anchor_plan {
        FloorAnchorPlan::LightSignature(cards) => cards.clone(),
        FloorAnchorPlan::Weighted
        | FloorAnchorPlan::PairedClusters
        | FloorAnchorPlan::DetectivePair => Vec::new(),
    };
    let is_detective_pair = matches!(anchor_plan, FloorAnchorPlan::DetectivePair);
    let force_rw_primary = !matches!(anchor_plan, FloorAnchorPlan::Weighted);

    (
        Just(core_stances).prop_shuffle(),
        any::<bool>(),
        paired_strat,
        any::<bool>(),
        Just([0usize, 1, 2].to_vec()).prop_shuffle(),
    )
        .prop_flat_map(move |(stances, alt_guard, paired, sig_at_root, slots)| {
            let mut blueprints: Vec<(Option<BranchStance>, RoseBlueprint)> = match act {
                NurseryAct::EarlyGame => vec![
                    (Some(stances[0]), early_primary_blueprint(alt_guard)),
                    (Some(stances[1]), RoseBlueprint::leaf(None, false)),
                ],
                NurseryAct::MainGame => vec![
                    (Some(stances[0]), main_tree_a_blueprint()),
                    (Some(stances[1]), main_tree_b_blueprint(alt_guard)),
                ],
                NurseryAct::XHard(_) => vec![(Some(stances[0]), xhard_primary_blueprint(alt_guard))],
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
                for (slot, task) in slots.iter().copied().zip(iter) {
                    if slot < bp.children.len() {
                        bp.children[slot].required_task = Some(task);
                    }
                }
            }

            if !paired && is_detective_pair {
                let (root, aftermath) = detective_arc(&world_clone);
                blueprints[0].1.required_task = Some(root);
                if !blueprints[0].1.children.is_empty() {
                    blueprints[0].1.children[0].required_task = Some(aftermath);
                }
            }

            let mut planned: usize = blueprints.iter().map(|(_, bp)| bp.node_count()).sum();
            if paired {
                planned = planned + 6 - blueprints[0].1.node_count();
            }
            let mut cursor = blueprints.len();
            while planned < budget {
                let extra_bp = match act {
                    NurseryAct::EarlyGame => early_primary_blueprint(!alt_guard),
                    NurseryAct::MainGame => main_tree_b_blueprint(!alt_guard),
                    NurseryAct::XHard(_) => xhard_primary_blueprint(!alt_guard),
                };
                planned += extra_bp.node_count();
                blueprints.push((Some(stances[cursor % stances.len()]), extra_bp));
                cursor += 1;
            }

            let mut seq = Just((Vec::<EncounterSessionSpec>::new(), BTreeSet::<String>::new())).boxed();
            for (idx, (root_stance, mut bp)) in blueprints.into_iter().enumerate() {
                let ov = session_overrides.get(idx).copied().unwrap_or_default();
                let mut eff_ov = SessionSlotOverride {
                    language: ov.language,
                    visibility: ov.visibility.or(visibility),
                    access_mode: ov.access_mode,
                };
                if world_clone.spec.quoting == crate::procedural_sql::schema::QuotingStyle::OpaqueGibberish
                    && eff_ov.visibility == Some(SchemaVisibility::BlindDomainConcepts)
                {
                    eff_ov.visibility = Some(SchemaVisibility::NamedIdentifiers);
                }
                if idx == 0 && force_rw_primary {
                    eff_ov.access_mode = Some(SessionAccessMode::ReadWrite);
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
                            arb_paired_session(act, &w_inner, eff_ov)
                        } else {
                            arb_session_from_blueprint(
                                act,
                                &w_inner,
                                root_stance,
                                bp.clone(),
                                eff_ov,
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

fn weighted_pick(pool: &[TurnHazardCard], seed: u64) -> TurnHazardCard {
    let total: usize = pool.iter().map(|c| c.ticket_weight()).sum();
    let mut target = (seed as usize) % total.max(1);
    for &card in pool {
        let w = card.ticket_weight();
        if target < w {
            return card;
        }
        target -= w;
    }
    pool[0]
}

fn reconcile_turn_hazards(
    ctx: &TurnHazardContext<'_>,
    floor_relics: &[FloorRelic],
    raw_hazards: &[TurnHazardCard],
    turn_seed: u64,
) -> Vec<TurnHazardCard> {
    if ctx.task.is_chitchat() {
        return Vec::new();
    }
    let mut out: Vec<TurnHazardCard> = raw_hazards
        .iter()
        .copied()
        .filter(|h| h.is_compatible_with(ctx))
        .collect();
    out.dedup();

    let actor_count = ctx.session.actor.actor_traits.len();
    let non_turn_count = floor_relics.len() + actor_count;
    match ctx.act {
        NurseryAct::EarlyGame => {
            if non_turn_count >= 1 {
                out.clear();
            } else {
                out.truncate(1);
            }
        }
        NurseryAct::MainGame => {
            out.truncate(1);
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
                let compat_xh: Vec<TurnHazardCard> = TurnHazardCard::XHARD_POOL
                    .into_iter()
                    .filter(|h| h.is_compatible_with(ctx) && !out.contains(h))
                    .collect();
                if !compat_xh.is_empty() {
                    out.insert(0, weighted_pick(&compat_xh, mix64(turn_seed, 0x88A4_D001)));
                }
            }
            let min_needed = usize::from(non_turn_count <= 1);
            let mut step = 0u64;
            while out.len() < min_needed {
                let compat_all: Vec<TurnHazardCard> = TurnHazardCard::EARLY_POOL
                    .into_iter()
                    .chain(TurnHazardCard::MAIN_POOL)
                    .chain(TurnHazardCard::XHARD_POOL)
                    .filter(|h| h.is_compatible_with(ctx) && !out.contains(h))
                    .collect();
                if compat_all.is_empty() {
                    break;
                }
                out.push(weighted_pick(
                    &compat_all,
                    mix64(turn_seed, 0x88A4_D100 + step),
                ));
                step += 1;
            }
            let cap = if actor_count >= 2 { 1 } else { 2 };
            out.truncate(cap);
        }
    }
    out
}

struct SessionQueueEntry<'a> {
    parent_id: Option<usize>,
    session: SessionEnvelope,
    depth: usize,
    slot: usize,
    entering_state: NodeWorldState,
    rose: &'a RoseTree<TurnIntentSpec>,
}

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
            let session = entry.session.clone();
            let normalized_task = entry.rose.label.task.clone();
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
                diagnostic_style: entry.rose.label.diagnostic_style,
            };
            let hazard_seed = mix64(
                world.spec.seed,
                ((episode_index as u64) << 24)
                    ^ ((entry.depth as u64) << 8)
                    ^ (entry.rose.label.opening_hint as u64),
            );
            let turn_hazards = reconcile_turn_hazards(
                &ctx,
                &active_floor_relics,
                &entry.rose.label.turn_hazards,
                hazard_seed,
            );
            let turn_spec = TurnIntentSpec {
                task: normalized_task,
                opening_hint: entry.rose.label.opening_hint,
                diagnostic_style: entry.rose.label.diagnostic_style,
                fast_forward_distractor_probes: false,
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
                BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows)
            );
            if expandable && !entry.rose.children.is_empty() {
                *max_fanout = (*max_fanout).max(entry.rose.children.len().min(4));
                for (child_slot, child_rose) in entry.rose.children.iter().enumerate() {
                    queue.push_back(SessionQueueEntry {
                        parent_id: Some(nid),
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
