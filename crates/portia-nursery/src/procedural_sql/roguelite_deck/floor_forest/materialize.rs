//! `ScenarioBranchTree` BFS / encounter-floor materializer (`materialize_session_forest_on_world`).

use std::collections::VecDeque;

use portia_core::hylo::RoseTree;

use super::super::act_eval::EncounterSessionSpec;
use super::super::modifiers::{FloorRelic, SessionEnvelope};
use super::super::turn_hazards::{reconcile_turn_hazards, TurnHazardContext};
use crate::procedural_sql::lexicon::mix64;
use crate::procedural_sql::schema::ProceduralSqlWorld;
use crate::procedural_sql::task_sql::TurnIntentSpec;
use crate::procedural_sql::tasks::{BranchTaskKind, ClarifyAskKind, NodeWorldState};
use crate::procedural_sql::tree::{
    push_synthesized_node, BranchNodeCoord, ScenarioBranchNode, ScenarioBranchTree,
};

/// Traversal order when flattening a forest of [`EncounterSessionSpec`]s onto a [`ScenarioBranchTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ForestTraversalOrder {
    EncounterFloor,
    LevelOrderBfs,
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
    let channel = sessions
        .first()
        .map(|s| s.session.channel)
        .unwrap_or_default();
    ScenarioBranchTree {
        tree_id: format!("{tree_prefix}_{episode_index:03}_{}", world.domain_slug),
        episode_index,
        channel,
        act,
        schema_archetype,
        world,
        branch_factor: max_fanout,
        max_depth,
        nodes,
    }
}
