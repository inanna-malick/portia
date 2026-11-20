//! Floor-level session-forest blueprints, light `<= 1..2`-card topology-signature anchoring
//! (replacing rigid `FloorDeal` scripts), uniform pseudorandom turn-hazard reconciliation
//! (`0` `.find()` index-0 bias), and `ScenarioBranchTree` materialization.

use std::collections::{BTreeSet, VecDeque};

use portia_core::hylo::RoseTree;
use proptest::prelude::*;

use super::act_eval::{
    arb_rose_from_blueprint, arb_session_envelope_with_blind_prob, arb_turn_intent_from_task_strat,
    blind_prob_for_world, CounterfactualLane, EncounterSessionSpec, RoseBlueprint,
};
use super::act_worlds::{
    eval_archetype_base_offsets, permuted_eval_archetype_slot, world_spec_for_act,
};
use super::acts::{NurseryAct, XHardFlavor};
use super::archetypes::{stratified_archetype_schedule, SchemaArchetype};
use super::modifiers::{FloorRelic, SchemaVisibility, SessionAccessMode, SessionEnvelope};
use super::turn_hazards::{TurnHazardCard, TurnHazardContext};
use super::{draw_strategy, seeded_test_runner};
use crate::procedural_sql::lexicon::{mix64, WorldPartition};
use crate::procedural_sql::schema::{ProceduralSqlWorld, RelationalTopology};
use crate::procedural_sql::task_sql::TurnIntentSpec;
use crate::procedural_sql::tasks::{
    BranchTaskKind, ClarifyAskKind, ClusterChoiceIndex, DmlOperationKind, NodeWorldState,
    ReadSelectShape, WarmFollowupKind, WriteApprovalPolicy,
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

#[derive(Debug, Clone)]
pub(super) enum FloorAnchorPlan {
    /// Unscripted IIA Weighted Rendezvous floor (optional `18%` paired cluster roll).
    Weighted,
    /// Paired `ResolveClusterUpdate` counterfactual fork + detective opening (`6` rooms).
    PairedClusters,
    /// Single 2-room detective + causal aftermath anchor, leaving remaining rooms unscripted.
    DetectivePair,
    /// Light `1..=2`-card topology-signature anchor, leaving `75%–88%` of floor rooms unscripted!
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

fn xhard_boss_blueprint() -> RoseBlueprint {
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
    visibility_override: Option<SchemaVisibility>,
    access_override: Option<SessionAccessMode>,
) -> BoxedStrategy<EncounterSessionSpec> {
    let world_clone = world.clone();
    let blind_p = blind_prob_for_world(act, world);
    arb_session_envelope_with_blind_prob(act, blind_p, visibility_override, access_override)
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
                Vec::new(),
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
    visibility: Option<SchemaVisibility>,
) -> BoxedStrategy<EncounterSessionSpec> {
    let world_clone = world.clone();
    let blind_p = blind_prob_for_world(act, world);
    let k = world.sorted_candidate_ids().len();
    (
        arb_session_envelope_with_blind_prob(
            act,
            blind_p,
            visibility,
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
        FloorAnchorPlan::Weighted if can_pair => prop::bool::weighted(0.15).boxed(),
        FloorAnchorPlan::PairedClusters => Just(can_pair).boxed(),
        _ => Just(false).boxed(),
    };
    let sig_cards = match &anchor_plan {
        FloorAnchorPlan::LightSignature(cards) => cards.clone(),
        _ => Vec::new(),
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
                NurseryAct::XHard(_) => vec![(Some(stances[0]), xhard_boss_blueprint())],
            };

            if paired && act == NurseryAct::MainGame {
                blueprints[1].1.children.pop();
            }

            if !paired && !sig_cards.is_empty() {
                let (ref mut root_stance, ref mut bp) = blueprints[0];
                let mut cards = sig_cards.clone();
                // Keep `SoftArchive` off root when paired with `ActiveGroupMembers` / `UpdateActiveGroup`
                // so the active `group_beta` witness remains live at `depth = 0`!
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
                    // Keep `state.db` pure across `depth = 0` so child signature writes at
                    // `depth = 1` always inherit intact initial database preconditions!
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
                        (idx == 0 && force_rw_primary).then_some(SessionAccessMode::ReadWrite),
                    )
                })
                .collect();
            session_strats
        })
        .boxed()
}

/// Uniform pseudorandom turn-hazard reconciliation (`0` `.find()` index-0 bias; `0` hazards on
/// `Chitchat`; allows `0` hazards cleanly in `EarlyGame` and `MainGame`).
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
            let cap = 2usize
                .saturating_sub(non_turn_count)
                .max(usize::from(non_turn_count == 0));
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
                let compat_xh: Vec<TurnHazardCard> = TurnHazardCard::XHARD_POOL
                    .into_iter()
                    .filter(|h| h.is_compatible_with(ctx) && !out.contains(h))
                    .collect();
                if !compat_xh.is_empty() {
                    let pick = (mix64(turn_seed, 0x88A4_D001) as usize) % compat_xh.len();
                    out.insert(0, compat_xh[pick]);
                }
            }
            let min_needed = 2usize.saturating_sub(non_turn_count);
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
                let pick = (mix64(turn_seed, 0x88A4_D100 + step) as usize) % compat_all.len();
                out.push(compat_all[pick]);
                step += 1;
            }
            let cap = 3usize.saturating_sub(non_turn_count).max(min_needed);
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
                    ^ ((nodes.len() as u64) << 8)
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

fn light_signature_deck(
    topology: RelationalTopology,
    occ_idx: usize,
    seed: u64,
) -> Vec<BranchTaskKind> {
    use BranchTaskKind::ReadSelect;
    use DmlOperationKind as Op;
    use ReadSelectShape as Read;
    let write = |op| BranchTaskKind::CommitDml {
        op,
        approval: WriteApprovalPolicy::Approve,
    };
    let mut runner = seeded_test_runner(mix64(seed, hash_topo(topology)));
    match topology {
        RelationalTopology::ManyToManyJunction => {
            let full = draw_strategy(
                &mut runner,
                Just(vec![
                    ReadSelect(Read::JunctionNoActiveLinks),
                    write(Op::InsertJunctionLink),
                    ReadSelect(Read::JunctionWeightRollup),
                    write(Op::UnlinkDeprecatedMapping),
                ])
                .prop_shuffle(),
            );
            let start = (occ_idx * 2) % 4;
            vec![full[start].clone(), full[(start + 1) % 4].clone()]
        }
        RelationalTopology::BaseTablesWithSummaryView => {
            let full = draw_strategy(
                &mut runner,
                Just(vec![
                    ReadSelect(Read::SummaryViewRollup),
                    write(Op::ReconcileSummaryDrift),
                ])
                .prop_shuffle(),
            );
            vec![full[occ_idx % 2].clone()]
        }
        RelationalTopology::SoftDeleteAndAuditTrail => {
            let full = draw_strategy(
                &mut runner,
                Just(vec![
                    ReadSelect(Read::ActiveGroupMembers),
                    write(Op::UpdateActiveGroup),
                    write(Op::SoftArchive),
                ])
                .prop_shuffle(),
            );
            if occ_idx.is_multiple_of(2) {
                vec![full[0].clone(), full[1].clone()]
            } else {
                vec![full[2].clone()]
            }
        }
        RelationalTopology::ThreeTableHierarchy => {
            let full = draw_strategy(
                &mut runner,
                Just(vec![
                    ReadSelect(Read::ThreeTableJoin),
                    ReadSelect(Read::LeftJoinEmptyChild),
                ])
                .prop_shuffle(),
            );
            vec![full[occ_idx % 2].clone()]
        }
        RelationalTopology::SingleEntity | RelationalTopology::ParentChildOneToMany => Vec::new(),
    }
}

const fn hash_topo(t: RelationalTopology) -> u64 {
    match t {
        RelationalTopology::SingleEntity => 0x7090_0001,
        RelationalTopology::ParentChildOneToMany => 0x7090_0002,
        RelationalTopology::ThreeTableHierarchy => 0x7090_0003,
        RelationalTopology::ManyToManyJunction => 0x7090_0004,
        RelationalTopology::BaseTablesWithSummaryView => 0x7090_0005,
        RelationalTopology::SoftDeleteAndAuditTrail => 0x7090_0006,
    }
}

pub(crate) fn build_act_eval_suite_impl(
    act: NurseryAct,
    target_nodes: usize,
    episode_base: usize,
    domain_perm_seed: u64,
    seed: u64,
    visibility: Option<SchemaVisibility>,
    exclude_domains: &BTreeSet<String>,
) -> Vec<ScenarioBranchTree> {
    let total_target = if target_nodes == 0 {
        act.default_eval_target_nodes()
    } else {
        target_nodes
    };
    let per_world = act.default_nodes_per_world();
    let world_count = total_target.div_ceil(per_world).max(1);
    let archetypes = stratified_archetype_schedule(world_count, seed);
    let mut arch_cursors = if exclude_domains.is_empty() {
        eval_archetype_base_offsets(act)
    } else {
        [0, 0, 0]
    };
    let act_salt = match act {
        NurseryAct::EarlyGame => 0xEA11_u64,
        NurseryAct::MainGame => 0xAA17_u64,
        NurseryAct::XHard(XHardFlavor::CursedEnterprise) => 0xCE99_u64,
        NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => 0xAD99_u64,
    };
    let mut runner = seeded_test_runner(mix64(seed, 0xAC7E_7A10 ^ act_salt));

    let specs: Vec<_> = archetypes
        .into_iter()
        .enumerate()
        .map(|(world_idx, archetype)| {
            let arch_idx = match archetype {
                SchemaArchetype::CanonicalApp => 0,
                SchemaArchetype::NicheSoftwareOps => 1,
                SchemaArchetype::WildGuildAndPhysical => 2,
            };
            let cursor = arch_cursors[arch_idx];
            arch_cursors[arch_idx] += 1;
            let arch_slot = permuted_eval_archetype_slot(
                archetype,
                cursor,
                domain_perm_seed,
                exclude_domains,
            );
            world_spec_for_act(
                WorldPartition::HeldOutEval,
                act,
                archetype,
                arch_slot,
                world_idx,
                seed,
            )
        })
        .collect();

    let full_worlds = total_target / per_world;
    let paired_floor = (act != NurseryAct::EarlyGame)
        .then(|| {
            specs
                .iter()
                .take(full_worlds)
                .enumerate()
                .filter(|(_, spec)| {
                    matches!(
                        spec.topology,
                        RelationalTopology::ParentChildOneToMany
                            | RelationalTopology::ThreeTableHierarchy
                    )
                })
                .max_by_key(|(_, spec)| spec.stress_vector.ambiguity_cluster_cardinality)
                .map(|(idx, _)| idx)
        })
        .flatten();
    let paired_topo = paired_floor.map(|idx| specs[idx].topology);
    let other_detective_floor = paired_topo.and_then(|pt| {
        let want = if pt == RelationalTopology::ParentChildOneToMany {
            RelationalTopology::ThreeTableHierarchy
        } else {
            RelationalTopology::ParentChildOneToMany
        };
        specs
            .iter()
            .take(full_worlds)
            .enumerate()
            .find(|(idx, s)| Some(*idx) != paired_floor && s.topology == want)
            .map(|(idx, _)| idx)
    });

    // Guarantee `>= 20%` (`1/5`) `BlindDomainConcepts` coverage on `CursedEnterprise` slices when
    // `visibility.is_none()` (alongside the `25%` per-session roll on the remaining worlds).
    let forced_blind_cursed = (act == NurseryAct::XHard(XHardFlavor::CursedEnterprise)
        && visibility.is_none()
        && world_count >= 4)
        .then(|| (mix64(seed, 0xCE25_B114) as usize) % world_count);

    let mut topo_occ = [0usize; 6];
    let mut trees = Vec::with_capacity(world_count);
    for (world_idx, spec) in specs.into_iter().enumerate() {
        let node_budget = (total_target - world_idx * per_world).min(per_world);
        let t_slot = match spec.topology {
            RelationalTopology::SingleEntity => 0,
            RelationalTopology::ParentChildOneToMany => 1,
            RelationalTopology::ThreeTableHierarchy => 2,
            RelationalTopology::ManyToManyJunction => 3,
            RelationalTopology::BaseTablesWithSummaryView => 4,
            RelationalTopology::SoftDeleteAndAuditTrail => 5,
        };
        let occ = topo_occ[t_slot];
        topo_occ[t_slot] += 1;

        let anchor = if act == NurseryAct::EarlyGame || node_budget < per_world {
            FloorAnchorPlan::Weighted
        } else if paired_floor == Some(world_idx) {
            FloorAnchorPlan::PairedClusters
        } else if other_detective_floor == Some(world_idx) {
            FloorAnchorPlan::DetectivePair
        } else {
            let cards = light_signature_deck(spec.topology, occ, mix64(seed, act_salt));
            if cards.is_empty() {
                FloorAnchorPlan::Weighted
            } else {
                FloorAnchorPlan::LightSignature(cards)
            }
        };

        let floor_vis = if forced_blind_cursed == Some(world_idx) {
            Some(SchemaVisibility::BlindDomainConcepts)
        } else {
            visibility
        };
        let world = ProceduralSqlWorld::new(spec);
        let episode_index = episode_base + world_idx;
        let tree_prefix = format!("eval_{}", act.slug());
        let sessions = draw_strategy(
            &mut runner,
            arb_floor_forest_with_anchors(act, &world, node_budget, floor_vis, anchor),
        );
        let tree = materialize_session_forest_on_world(
            world,
            &sessions,
            episode_index,
            node_budget.max(1),
            &tree_prefix,
            ForestTraversalOrder::EncounterFloor,
        );
        trees.push(tree);
    }

    trees
}
