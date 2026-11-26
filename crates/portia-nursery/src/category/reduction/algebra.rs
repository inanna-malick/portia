//! Exact `H = 0` solvers and machine-checkable `Certificate` constructors across all `7`
//! `ReductionAlgebra` variants (`Permutation`, `PartialOrder`, `IntervalSet`, `GroupWalk`,
//! `HornTruth`, `ExactRational`, `OpenNaturalReasoning`).

use std::collections::{BTreeMap, BTreeSet};

use super::dag::{PremiseDag, PremiseNode, PremiseRule, ReductionQuery};
use super::{
    ArithOp, CandidateModel, Certificate, InconsistencyProof, OpenScorePolicy, ReductionAlgebra,
    ReductionWorldSpec,
};
use crate::category::world::{
    CardinalDir, ChoiceOption, DagNodeId, EntityAtom, EntityId, NumberNotation, PropAtomId,
    QuantityUnit, RationalValue, SemanticValue,
};

/// Solve `dag` under `algebra` using `nodes_in_logical_order()`, completely invariant to
/// `presentation_order_key` and `distractors`.
#[must_use]
pub fn solve_reduction_certificate(
    algebra: ReductionAlgebra,
    entities: &[EntityAtom],
    dag: &PremiseDag,
    options: &[ChoiceOption],
) -> Certificate {
    if algebra.is_closed_algebra() {
        if let Some(dm) = &dag.dual_method {
            if !dm.methods_agree {
                return Certificate::Inconsistent {
                    proof: InconsistencyProof::DualMethodDisagreement {
                        primary_nodes: dm.primary_cone_nodes.clone(),
                        secondary_nodes: dm.secondary_cone_nodes.clone(),
                    },
                };
            }
        }
    }

    let active_nodes = dag.nodes_in_logical_order();
    match algebra {
        ReductionAlgebra::Permutation => solve_permutation(entities, &active_nodes, &dag.query),
        ReductionAlgebra::PartialOrder => solve_partial_order(entities, &active_nodes, &dag.query),
        ReductionAlgebra::IntervalSet => solve_interval_set(&active_nodes, &dag.query),
        ReductionAlgebra::GroupWalk => solve_group_walk(&active_nodes, &dag.query),
        ReductionAlgebra::HornTruth => solve_horn_truth(&active_nodes, &dag.query),
        ReductionAlgebra::ExactRational => solve_exact_rational(&active_nodes, dag),
        ReductionAlgebra::OpenNaturalReasoning => {
            solve_open_reasoning(&active_nodes, &dag.query, options)
        }
    }
}

/// Evaluate `spec`'s effective `Certificate`, propagating `spec.upstream_stage` (`TypedStageLink`)
/// into `spec.premise_dag` at `injected_leaf_node` whenever Stage 1 is present.
#[must_use]
pub fn solve_reduction_world_certificate(spec: &ReductionWorldSpec) -> Certificate {
    let Some(stage) = &spec.upstream_stage else {
        return spec.certificate.clone();
    };

    let upstream_cert = solve_reduction_world_certificate(&stage.upstream_spec);
    match upstream_cert {
        Certificate::Inconsistent { proof } => Certificate::Inconsistent { proof },
        Certificate::Underdetermined { model_a, model_b } => {
            let val_a = project_indirect_value(
                &model_a.projected_answer,
                stage.upstream_spec.indirect_projection.as_ref(),
            )
            .unwrap_or_else(|| model_a.projected_answer.clone());
            let val_b = project_indirect_value(
                &model_b.projected_answer,
                stage.upstream_spec.indirect_projection.as_ref(),
            )
            .unwrap_or_else(|| model_b.projected_answer.clone());

            let cert_a = solve_downstream_with_injected(spec, stage.injected_leaf_node, &val_a);
            let cert_b = solve_downstream_with_injected(spec, stage.injected_leaf_node, &val_b);
            match (cert_a, cert_b) {
                (Certificate::Inconsistent { proof }, _)
                | (_, Certificate::Inconsistent { proof }) => Certificate::Inconsistent { proof },
                (Certificate::Unique { value: ua }, Certificate::Unique { value: ub }) => {
                    if ua == ub {
                        Certificate::Unique { value: ua }
                    } else {
                        Certificate::Underdetermined {
                            model_a: CandidateModel {
                                assignments: vec![("upstream".to_owned(), val_a)],
                                projected_answer: ua,
                            },
                            model_b: CandidateModel {
                                assignments: vec![("upstream".to_owned(), val_b)],
                                projected_answer: ub,
                            },
                        }
                    }
                }
                _ => Certificate::Underdetermined { model_a, model_b },
            }
        }
        Certificate::Unique { .. } | Certificate::OpenRoute { .. } => {
            let Some(stage1_val) = solve_reduction_world_expected_answer(&stage.upstream_spec)
            else {
                return upstream_cert;
            };
            solve_downstream_with_injected(spec, stage.injected_leaf_node, &stage1_val)
        }
    }
}

/// Project a world's effective `Certificate` (including `upstream_stage` propagation) through
/// optional `IndirectAttributeProjection` to obtain the final target `SemanticValue` when uniquely
/// determined.
#[must_use]
pub fn solve_reduction_world_expected_answer(spec: &ReductionWorldSpec) -> Option<SemanticValue> {
    let cert = solve_reduction_world_certificate(spec);
    match &cert {
        Certificate::Unique { value } => {
            project_indirect_value(value, spec.indirect_projection.as_ref())
        }
        Certificate::OpenRoute {
            score_policy: OpenScorePolicy::OptionIndexed { correct_label },
            ..
        } => spec
            .options
            .iter()
            .find(|o| o.label == *correct_label)
            .map(|o| o.value.clone()),
        _ => None,
    }
}

fn project_indirect_value(
    value: &SemanticValue,
    projection: Option<&crate::category::morphism::IndirectAttributeProjection>,
) -> Option<SemanticValue> {
    let Some(proj) = projection else {
        return Some(value.clone());
    };
    if proj.table.is_empty() {
        return Some(value.clone());
    }
    proj.table
        .iter()
        .find(|(k, _)| k == value)
        .map(|(_, mapped)| mapped.clone())
}

fn solve_downstream_with_injected(
    spec: &ReductionWorldSpec,
    injected_leaf_node: DagNodeId,
    upstream_val: &SemanticValue,
) -> Certificate {
    let mut staged_dag = spec.premise_dag.clone();
    if let Some(dm) = &staged_dag.dual_method {
        if dm.methods_agree {
            staged_dag.dual_method = None;
        }
    }
    inject_stage_value_into_dag(&mut staged_dag, injected_leaf_node, upstream_val);
    solve_reduction_certificate(spec.algebra, &spec.entities, &staged_dag, &spec.options)
}

fn semantic_value_to_rational(val: &SemanticValue) -> Option<RationalValue> {
    match val {
        SemanticValue::Rational { value, .. } => Some(*value),
        SemanticValue::Integer(v) => Some(RationalValue::from_int(*v)),
        SemanticValue::Residue { value, .. } => Some(RationalValue::from_int(i64::from(*value))),
        SemanticValue::Bool(b) => Some(RationalValue::from_int(i64::from(*b))),
        SemanticValue::Entity(eid) => Some(RationalValue::from_int(i64::from(eid.0))),
        SemanticValue::Interval { start_tick, .. } => Some(RationalValue::from_int(*start_tick)),
        SemanticValue::Coord2D { x, y, .. } => Some(RationalValue::from_int(x.saturating_add(*y))),
        SemanticValue::Symbol(s) => s
            .chars()
            .filter(char::is_ascii_digit)
            .collect::<String>()
            .parse::<i64>()
            .ok()
            .map(RationalValue::from_int),
        SemanticValue::EntitySequence(_) | SemanticValue::TopicTag(_) => None,
    }
}

fn semantic_value_to_i64(val: &SemanticValue) -> Option<i64> {
    let rat = semantic_value_to_rational(val)?;
    i64::try_from(rat.num / rat.den).ok()
}

/// Describe the exact downstream premise node and operand replaced by [`inject_stage_value_into_dag`]
/// so primary and independent two-stage renderers never leave the overridden literal ambiguous.
#[must_use]
pub fn describe_stage_injection_target(
    spec: &ReductionWorldSpec,
    injected_leaf_node: DagNodeId,
) -> String {
    let target_node = spec
        .premise_dag
        .nodes
        .iter()
        .find(|n| n.id == injected_leaf_node)
        .or_else(|| spec.premise_dag.nodes.iter().find(|n| n.depends_on.is_empty()));
    let Some(node) = target_node else {
        return format!(
            "Stage-1 -> Stage-2 handoff: inject Stage-1's solution into Stage-2 leaf [N{}].",
            injected_leaf_node.0
        );
    };
    let nid = node.id.0;
    let step_key = node.presentation_order_key;
    let ent_name = |eid: EntityId| -> &str {
        spec.entities
            .iter()
            .find(|e| e.id == eid)
            .map_or("target_entity", |e| e.surface_ident.as_str())
    };
    match &node.rule {
        PremiseRule::RationalLeaf {
            entity,
            attribute,
            value,
            ..
        } => format!(
            "Stage-1 -> Stage-2 handoff: in Stage-2 premise [N{nid}] (step t={step_key}), replace {}.{}'s starting value ({value}) with Stage-1's solution.",
            ent_name(*entity),
            attribute.slug()
        ),
        PremiseRule::GroupOrigin2D { x, y, heading } => format!(
            "Stage-1 -> Stage-2 handoff: in Stage-2 premise [N{nid}] (step t={step_key}), replace the starting x-coordinate ({x}) with Stage-1's solution (keeping y={y} and heading={heading:?} unchanged)."
        ),
        PremiseRule::GroupMove2D { steps, .. } => format!(
            "Stage-1 -> Stage-2 handoff: in Stage-2 premise [N{nid}] (step t={step_key}), replace the move step count ({steps}) with Stage-1's solution."
        ),
        PremiseRule::GroupOriginMod { modulus, residue } => format!(
            "Stage-1 -> Stage-2 handoff: in Stage-2 premise [N{nid}] (step t={step_key}), replace the starting dial residue ({residue}) with Stage-1's solution (reduced mod {modulus})."
        ),
        PremiseRule::GroupShiftMod { delta } => format!(
            "Stage-1 -> Stage-2 handoff: in Stage-2 premise [N{nid}] (step t={step_key}), replace the modular shift delta ({delta}) with Stage-1's solution."
        ),
        PremiseRule::IntervalUniverse {
            min_tick, max_tick, ..
        } => format!(
            "Stage-1 -> Stage-2 handoff: in Stage-2 premise [N{nid}] (step t={step_key}), replace the universe window [{min_tick}, {max_tick}) starting tick ({min_tick}, preserving width {}) with Stage-1's solution.",
            (*max_tick - *min_tick).max(2)
        ),
        PremiseRule::IntervalDuration { required_ticks } => format!(
            "Stage-1 -> Stage-2 handoff: in Stage-2 premise [N{nid}] (step t={step_key}), replace the required duration ({required_ticks}) with Stage-1's solution."
        ),
        PremiseRule::IntervalPermittedWindow {
            start_tick,
            end_tick,
            ..
        }
        | PremiseRule::IntervalBlockedWindow {
            start_tick,
            end_tick,
            ..
        } => format!(
            "Stage-1 -> Stage-2 handoff: in Stage-2 premise [N{nid}] (step t={step_key}), replace the window [{start_tick}, {end_tick}) starting tick ({start_tick}, preserving width {}) with Stage-1's solution.",
            (*end_tick - *start_tick).max(1)
        ),
        PremiseRule::HornUnitFact { atom, truth } => format!(
            "Stage-1 -> Stage-2 handoff: in Stage-2 premise [N{nid}] (step t={step_key}), replace atom P{}'s initial truth value ({truth}) with Stage-1's solution.",
            atom.0
        ),
        PremiseRule::PermInitialOrder { .. } => format!(
            "Stage-1 -> Stage-2 handoff: in Stage-2 premise [N{nid}] (step t={step_key}), left-rotate the initial slot order by Stage-1's solution (or swap Stage-1's entity to slot 0)."
        ),
        PremiseRule::PermFixSlot { slot, entity } => format!(
            "Stage-1 -> Stage-2 handoff: in Stage-2 premise [N{nid}] (step t={step_key}), replace fixed slot {slot} / entity {} with Stage-1's solution.",
            ent_name(*entity)
        ),
        _ => format!(
            "Stage-1 -> Stage-2 handoff: in Stage-2 premise [N{nid}] (step t={step_key}), replace the leaf operand with Stage-1's solution."
        ),
    }
}

fn inject_stage_value_into_dag(
    dag: &mut PremiseDag,
    injected_leaf_node: DagNodeId,
    upstream_val: &SemanticValue,
) {
    let target_idx = dag
        .nodes
        .iter()
        .position(|n| n.id == injected_leaf_node)
        .or_else(|| dag.nodes.iter().position(|n| n.depends_on.is_empty()));
    let Some(idx) = target_idx else {
        return;
    };
    let as_rat = semantic_value_to_rational(upstream_val);
    let as_int = semantic_value_to_i64(upstream_val);

    match &mut dag.nodes[idx].rule {
        PremiseRule::RationalLeaf { value, .. } => {
            if let Some(r) = as_rat {
                *value = r;
            }
        }
        PremiseRule::IntervalUniverse {
            min_tick, max_tick, ..
        } => {
            if let SemanticValue::Interval {
                start_tick,
                end_tick,
                ..
            } = upstream_val
            {
                *min_tick = *start_tick;
                *max_tick = (*end_tick).max(*start_tick + 1);
            } else if let Some(k) = as_int {
                let span = (*max_tick - *min_tick).max(2);
                *min_tick = k;
                *max_tick = k + span;
            }
        }
        PremiseRule::IntervalDuration { required_ticks } => {
            if let Some(k) = as_int {
                *required_ticks = k.abs().max(1);
            }
        }
        PremiseRule::IntervalPermittedWindow {
            start_tick,
            end_tick,
            ..
        }
        | PremiseRule::IntervalBlockedWindow {
            start_tick,
            end_tick,
            ..
        } => {
            if let SemanticValue::Interval {
                start_tick: s,
                end_tick: e,
                ..
            } = upstream_val
            {
                *start_tick = *s;
                *end_tick = (*e).max(*s + 1);
            } else if let Some(k) = as_int {
                let width = (*end_tick - *start_tick).max(1);
                *start_tick = k;
                *end_tick = k + width;
            }
        }
        PremiseRule::GroupOrigin2D { x, y, heading } => {
            if let SemanticValue::Coord2D {
                x: sx,
                y: sy,
                heading: sh,
            } = upstream_val
            {
                *x = *sx;
                *y = *sy;
                *heading = *sh;
            } else if let Some(k) = as_int {
                *x = k;
            }
        }
        PremiseRule::GroupMove2D { steps, .. } => {
            if let Some(k) = as_int {
                *steps = k;
            }
        }
        PremiseRule::GroupOriginMod { modulus, residue } => {
            if let SemanticValue::Residue {
                modulus: sm,
                value: sv,
            } = upstream_val
            {
                let m = (*sm).max(1);
                *modulus = m;
                *residue = *sv % m;
            } else if let Some(k) = as_int {
                let m = i64::from((*modulus).max(1));
                *residue = k.rem_euclid(m) as u32;
            }
        }
        PremiseRule::GroupShiftMod { delta } => {
            if let Some(k) = as_int {
                *delta = k;
            }
        }
        PremiseRule::HornUnitFact { truth, .. } => match upstream_val {
            SemanticValue::Bool(b) => *truth = *b,
            _ if as_int.is_some() => *truth = as_int != Some(0),
            _ => {}
        },
        PremiseRule::PermInitialOrder { slot_entities } => match upstream_val {
            SemanticValue::EntitySequence(seq) if !seq.is_empty() => {
                *slot_entities = seq.clone();
            }
            SemanticValue::Entity(eid) => {
                if let Some(pos) = slot_entities.iter().position(|e| e == eid) {
                    slot_entities.swap(0, pos);
                }
            }
            _ if as_int.is_some() && !slot_entities.is_empty() => {
                let rot = as_int.unwrap_or(0).rem_euclid(slot_entities.len() as i64) as usize;
                slot_entities.rotate_left(rot);
            }
            _ => {}
        },
        PremiseRule::PermFixSlot { slot, entity } => match upstream_val {
            SemanticValue::Entity(eid) => *entity = *eid,
            _ if as_int.is_some_and(|k| k >= 0) => *slot = as_int.unwrap_or(0) as u8,
            _ => {}
        },
        PremiseRule::OrderFixRank {
            zero_based_rank,
            entity,
        } => match upstream_val {
            SemanticValue::Entity(eid) => *entity = *eid,
            _ if as_int.is_some_and(|k| k >= 0) => *zero_based_rank = as_int.unwrap_or(0) as u8,
            _ => {}
        },
        _ => {}
    }
}

fn solve_permutation(
    entities: &[EntityAtom],
    nodes: &[&PremiseNode],
    query: &ReductionQuery,
) -> Certificate {
    let n = entities.len();
    if n == 0 || n > 8 {
        return Certificate::Inconsistent {
            proof: InconsistencyProof::PermutationSlotCollision {
                conflicting_nodes: Vec::new(),
            },
        };
    }

    // Enumerate initial arrangements (singleton if PermInitialOrder exists, else all S_n).
    let mut base_orders: Vec<Vec<EntityId>> = Vec::new();
    let mut init_found = false;
    for node in nodes {
        if let PremiseRule::PermInitialOrder { slot_entities } = &node.rule {
            base_orders.push(slot_entities.clone());
            init_found = true;
            break;
        }
    }
    if !init_found {
        let ids: Vec<EntityId> = entities.iter().map(|e| e.id).collect();
        permute_all(&ids, 0, &mut base_orders);
    }

    let mut pin_nodes = Vec::new();
    let mut valid_models: Vec<(Vec<EntityId>, SemanticValue)> = Vec::new();

    for init in base_orders {
        let mut cur = init;
        let mut ok = true;
        for node in nodes {
            match &node.rule {
                PremiseRule::PermInitialOrder { .. } => {}
                PremiseRule::PermSwapSlots { slot_a, slot_b } => {
                    let a = usize::from(*slot_a);
                    let b = usize::from(*slot_b);
                    if a < cur.len() && b < cur.len() {
                        cur.swap(a, b);
                    }
                }
                PremiseRule::PermSwapEntities { entity_a, entity_b } => {
                    let pa = cur.iter().position(|e| e == entity_a);
                    let pb = cur.iter().position(|e| e == entity_b);
                    if let (Some(ia), Some(ib)) = (pa, pb) {
                        cur.swap(ia, ib);
                    }
                }
                PremiseRule::PermRotateSpan {
                    slot_lo,
                    slot_hi,
                    steps_right,
                } => {
                    let lo = usize::from(*slot_lo);
                    let hi = usize::from(*slot_hi);
                    if lo <= hi && hi < cur.len() {
                        let span_len = hi - lo + 1;
                        let shift = usize::from(*steps_right) % span_len;
                        cur[lo..=hi].rotate_right(shift);
                    }
                }
                PremiseRule::PermFixSlot { slot, entity } => {
                    if !pin_nodes.contains(&node.id) {
                        pin_nodes.push(node.id);
                    }
                    let s = usize::from(*slot);
                    if cur.get(s) != Some(entity) {
                        ok = false;
                    }
                }
                _ => {}
            }
        }
        if ok {
            let proj = match query {
                ReductionQuery::EntityAtSlot { slot } => cur
                    .get(usize::from(*slot))
                    .copied()
                    .map_or(SemanticValue::Integer(-1), SemanticValue::Entity),
                ReductionQuery::SlotOfEntity { entity } => cur
                    .iter()
                    .position(|e| e == entity)
                    .map_or(SemanticValue::Integer(-1), |idx| {
                        SemanticValue::Integer(idx as i64)
                    }),
                _ => SemanticValue::EntitySequence(cur.clone()),
            };
            valid_models.push((cur, proj));
        }
    }

    finalize_discrete_models(
        valid_models,
        |order| {
            order
                .iter()
                .enumerate()
                .map(|(slot, eid)| (format!("slot_{slot}"), SemanticValue::Entity(*eid)))
                .collect()
        },
        InconsistencyProof::PermutationSlotCollision {
            conflicting_nodes: pin_nodes,
        },
    )
}

fn solve_partial_order(
    entities: &[EntityAtom],
    nodes: &[&PremiseNode],
    query: &ReductionQuery,
) -> Certificate {
    let n = entities.len();
    if n == 0 || n > 8 {
        return Certificate::Inconsistent {
            proof: InconsistencyProof::OrderCycle {
                cycle_entities: Vec::new(),
            },
        };
    }

    let mut edges: Vec<(EntityId, EntityId)> = Vec::new();
    let mut neighbors: Vec<(EntityId, EntityId)> = Vec::new();
    let mut fixed_ranks: Vec<(usize, EntityId)> = Vec::new();

    for node in nodes {
        match &node.rule {
            PremiseRule::OrderStrictPrecedes { before, after } => {
                edges.push((*before, *after));
            }
            PremiseRule::OrderImmediateNeighbor { before, after } => {
                edges.push((*before, *after));
                neighbors.push((*before, *after));
            }
            PremiseRule::OrderFixRank {
                zero_based_rank,
                entity,
            } => {
                fixed_ranks.push((usize::from(*zero_based_rank), *entity));
            }
            _ => {}
        }
    }

    if let Some(cycle) = find_directed_cycle(entities, &edges) {
        return Certificate::Inconsistent {
            proof: InconsistencyProof::OrderCycle {
                cycle_entities: cycle,
            },
        };
    }

    let ids: Vec<EntityId> = entities.iter().map(|e| e.id).collect();
    let mut all_orders = Vec::new();
    permute_all(&ids, 0, &mut all_orders);

    let mut valid_models: Vec<(Vec<EntityId>, SemanticValue)> = Vec::new();
    for ord in all_orders {
        let mut pos_of = BTreeMap::new();
        for (idx, eid) in ord.iter().copied().enumerate() {
            pos_of.insert(eid, idx);
        }
        let edges_ok = edges.iter().all(|(u, v)| {
            pos_of
                .get(u)
                .zip(pos_of.get(v))
                .is_some_and(|(pu, pv)| pu < pv)
        });
        if !edges_ok {
            continue;
        }
        let adj_ok = neighbors.iter().all(|(u, v)| {
            pos_of
                .get(u)
                .zip(pos_of.get(v))
                .is_some_and(|(pu, pv)| *pu + 1 == *pv)
        });
        if !adj_ok {
            continue;
        }
        let rank_ok = fixed_ranks
            .iter()
            .all(|(r, e)| ord.get(*r) == Some(e));
        if !rank_ok {
            continue;
        }

        let proj = match query {
            ReductionQuery::EntityAtRank { zero_based_rank } => ord
                .get(usize::from(*zero_based_rank))
                .copied()
                .map_or(SemanticValue::Integer(-1), SemanticValue::Entity),
            ReductionQuery::SlotOfEntity { entity } => pos_of
                .get(entity)
                .map_or(SemanticValue::Integer(-1), |r| {
                    SemanticValue::Integer(*r as i64)
                }),
            _ => SemanticValue::EntitySequence(ord.clone()),
        };
        valid_models.push((ord, proj));
    }

    let fallback_cycle = entities.iter().map(|e| e.id).collect();
    finalize_discrete_models(
        valid_models,
        |ord| {
            ord.iter()
                .enumerate()
                .map(|(r, eid)| (format!("rank_{r}"), SemanticValue::Entity(*eid)))
                .collect()
        },
        InconsistencyProof::OrderCycle {
            cycle_entities: fallback_cycle,
        },
    )
}

fn find_directed_cycle(
    entities: &[EntityAtom],
    edges: &[(EntityId, EntityId)],
) -> Option<Vec<EntityId>> {
    let mut adj: BTreeMap<EntityId, Vec<EntityId>> = BTreeMap::new();
    for &(u, v) in edges {
        if u == v {
            return Some(vec![u]);
        }
        adj.entry(u).or_default().push(v);
    }
    let mut state: BTreeMap<EntityId, u8> = BTreeMap::new();
    let mut stack: Vec<EntityId> = Vec::new();

    fn dfs(
        u: EntityId,
        adj: &BTreeMap<EntityId, Vec<EntityId>>,
        state: &mut BTreeMap<EntityId, u8>,
        stack: &mut Vec<EntityId>,
    ) -> Option<Vec<EntityId>> {
        state.insert(u, 1);
        stack.push(u);
        if let Some(nexts) = adj.get(&u) {
            for &v in nexts {
                match state.get(&v).copied().unwrap_or(0) {
                    0 => {
                        if let Some(cyc) = dfs(v, adj, state, stack) {
                            return Some(cyc);
                        }
                    }
                    1 => {
                        let pos = stack.iter().position(|x| *x == v).unwrap_or(0);
                        return Some(stack[pos..].to_vec());
                    }
                    _ => {}
                }
            }
        }
        stack.pop();
        state.insert(u, 2);
        None
    }

    for ent in entities {
        if state.get(&ent.id).copied().unwrap_or(0) == 0 {
            if let Some(cyc) = dfs(ent.id, &adj, &mut state, &mut stack) {
                return Some(cyc);
            }
        }
    }
    None
}

fn solve_interval_set(nodes: &[&PremiseNode], query: &ReductionQuery) -> Certificate {
    let mut min_tick = 0i64;
    let mut max_tick = 24i64;
    let mut unit = QuantityUnit::Hours;
    let mut duration = 1i64;
    let mut permitted: Vec<(DagNodeId, i64, i64)> = Vec::new();
    let mut blocked: Vec<(DagNodeId, i64, i64)> = Vec::new();

    for node in nodes {
        match &node.rule {
            PremiseRule::IntervalUniverse {
                min_tick: lo,
                max_tick: hi,
                unit: u,
            } => {
                min_tick = *lo;
                max_tick = *hi;
                unit = *u;
            }
            PremiseRule::IntervalPermittedWindow {
                start_tick,
                end_tick,
                ..
            } => {
                permitted.push((node.id, *start_tick, *end_tick));
            }
            PremiseRule::IntervalBlockedWindow {
                start_tick,
                end_tick,
                ..
            } => {
                blocked.push((node.id, *start_tick, *end_tick));
            }
            PremiseRule::IntervalDuration { required_ticks } => {
                duration = (*required_ticks).max(1);
            }
            _ => {}
        }
    }

    let mut candidate_starts = Vec::new();
    let mut s = min_tick;
    while s + duration <= max_tick {
        let e = s + duration;
        let in_permitted = permitted
            .iter()
            .all(|(_, lo, hi)| s >= *lo && e <= *hi);
        let clear_blocked = blocked
            .iter()
            .all(|(_, lo, hi)| e <= *lo || s >= *hi);
        if in_permitted && clear_blocked {
            candidate_starts.push((s, e));
        }
        s += 1;
    }

    if candidate_starts.is_empty() {
        let mut conflict_ids: Vec<DagNodeId> = permitted.iter().map(|(id, _, _)| *id).collect();
        conflict_ids.extend(blocked.iter().map(|(id, _, _)| *id));
        return Certificate::Inconsistent {
            proof: InconsistencyProof::DisjointIntervals {
                conflicting_nodes: conflict_ids,
            },
        };
    }

    match query {
        ReductionQuery::FeasibleWindowCount => Certificate::Unique {
            value: SemanticValue::Integer(candidate_starts.len() as i64),
        },
        ReductionQuery::EarliestFeasibleWindow => {
            if candidate_starts.len() == 1 {
                let (st, en) = candidate_starts[0];
                Certificate::Unique {
                    value: SemanticValue::Interval {
                        start_tick: st,
                        end_tick: en,
                        unit,
                    },
                }
            } else {
                let (s0, e0) = candidate_starts[0];
                let (s1, e1) = candidate_starts[1];
                let v0 = SemanticValue::Interval {
                    start_tick: s0,
                    end_tick: e0,
                    unit,
                };
                let v1 = SemanticValue::Interval {
                    start_tick: s1,
                    end_tick: e1,
                    unit,
                };
                Certificate::Underdetermined {
                    model_a: CandidateModel {
                        assignments: vec![("window".to_owned(), v0.clone())],
                        projected_answer: v0,
                    },
                    model_b: CandidateModel {
                        assignments: vec![("window".to_owned(), v1.clone())],
                        projected_answer: v1,
                    },
                }
            }
        }
        _ => {
            let (st, en) = candidate_starts[0];
            Certificate::Unique {
                value: SemanticValue::Interval {
                    start_tick: st,
                    end_tick: en,
                    unit,
                },
            }
        }
    }
}

fn solve_group_walk(nodes: &[&PremiseNode], query: &ReductionQuery) -> Certificate {
    let mut x = 0i64;
    let mut y = 0i64;
    let mut orig_x = 0i64;
    let mut orig_y = 0i64;
    let mut heading = CardinalDir::North;
    let mut modulus: u32 = 12;
    let mut residue: i64 = 0;
    let mut seen_origin_2d: Option<(DagNodeId, i64, i64, CardinalDir)> = None;
    let mut seen_origin_mod: Option<(DagNodeId, u32, i64)> = None;

    for node in nodes {
        match &node.rule {
            PremiseRule::GroupOrigin2D {
                x: ox,
                y: oy,
                heading: h,
            } => {
                if let Some((mod_id, _, _)) = seen_origin_mod {
                    return Certificate::Inconsistent {
                        proof: InconsistencyProof::AlgebraicContradiction {
                            conflicting_nodes: vec![mod_id, node.id],
                        },
                    };
                }
                if let Some((prev_id, px, py, ph)) = seen_origin_2d {
                    if (px, py, ph) != (*ox, *oy, *h) {
                        return Certificate::Inconsistent {
                            proof: InconsistencyProof::AlgebraicContradiction {
                                conflicting_nodes: vec![prev_id, node.id],
                            },
                        };
                    }
                } else {
                    seen_origin_2d = Some((node.id, *ox, *oy, *h));
                    x = *ox;
                    y = *oy;
                    orig_x = *ox;
                    orig_y = *oy;
                    heading = *h;
                }
            }
            PremiseRule::GroupMove2D { turn, steps } => {
                heading = heading.apply_turn(*turn);
                let (dx, dy) = heading.unit_delta();
                x += dx * (*steps);
                y += dy * (*steps);
            }
            PremiseRule::GroupOriginMod {
                modulus: m,
                residue: r,
            } => {
                if let Some((id_2d, _, _, _)) = seen_origin_2d {
                    return Certificate::Inconsistent {
                        proof: InconsistencyProof::AlgebraicContradiction {
                            conflicting_nodes: vec![id_2d, node.id],
                        },
                    };
                }
                let clean_m = (*m).max(1);
                let clean_r = i64::from(*r % clean_m);
                if let Some((prev_id, pm, pr)) = seen_origin_mod {
                    if (pm, pr) != (clean_m, clean_r) {
                        return Certificate::Inconsistent {
                            proof: InconsistencyProof::AlgebraicContradiction {
                                conflicting_nodes: vec![prev_id, node.id],
                            },
                        };
                    }
                } else {
                    seen_origin_mod = Some((node.id, clean_m, clean_r));
                    modulus = clean_m;
                    residue = clean_r;
                }
            }
            PremiseRule::GroupShiftMod { delta } => {
                let m = i64::from(modulus.max(1));
                residue = (residue + *delta).rem_euclid(m);
            }
            _ => {}
        }
    }

    let val = match query {
        ReductionQuery::ReturnedToOrigin => SemanticValue::Bool(x == orig_x && y == orig_y),
        ReductionQuery::FinalCoord2D => SemanticValue::Coord2D { x, y, heading },
        ReductionQuery::FinalResidue => SemanticValue::Residue {
            modulus,
            value: residue as u32,
        },
        _ => SemanticValue::Coord2D { x, y, heading },
    };
    Certificate::Unique { value: val }
}

fn solve_horn_truth(nodes: &[&PremiseNode], query: &ReductionQuery) -> Certificate {
    let mut atoms = BTreeSet::new();
    let mut constraint_nodes = Vec::new();

    for node in nodes {
        match &node.rule {
            PremiseRule::HornAtomBinding { atom, .. } => {
                atoms.insert(*atom);
            }
            PremiseRule::HornUnitFact { atom, .. } => {
                atoms.insert(*atom);
                constraint_nodes.push(node.id);
            }
            PremiseRule::HornImplication {
                antecedents,
                consequent,
            } => {
                for (a, _) in antecedents {
                    atoms.insert(*a);
                }
                atoms.insert(consequent.0);
                constraint_nodes.push(node.id);
            }
            PremiseRule::HornBiconditional { left, right, .. } => {
                atoms.insert(*left);
                atoms.insert(*right);
                constraint_nodes.push(node.id);
            }
            _ => {}
        }
    }

    let target_atom = match query {
        ReductionQuery::AtomTruth { atom } => {
            atoms.insert(*atom);
            *atom
        }
        _ => atoms.iter().next().copied().unwrap_or(PropAtomId(0)),
    };

    let atom_vec: Vec<PropAtomId> = atoms.into_iter().collect();
    if atom_vec.len() > 12 {
        return Certificate::Inconsistent {
            proof: InconsistencyProof::UnsatHornCore {
                conflicting_nodes: constraint_nodes,
            },
        };
    }

    let total_masks = 1usize << atom_vec.len();
    let mut valid_models: Vec<(Vec<(PropAtomId, bool)>, SemanticValue)> = Vec::new();

    for mask in 0..total_masks {
        let mut env: BTreeMap<PropAtomId, bool> = BTreeMap::new();
        for (bit, aid) in atom_vec.iter().copied().enumerate() {
            env.insert(aid, ((mask >> bit) & 1) != 0);
        }
        let sat = nodes.iter().all(|node| match &node.rule {
            PremiseRule::HornUnitFact { atom, truth } => env.get(atom) == Some(truth),
            PremiseRule::HornImplication {
                antecedents,
                consequent,
            } => {
                let ants_hold = antecedents
                    .iter()
                    .all(|(a, pol)| env.get(a) == Some(pol));
                !ants_hold || env.get(&consequent.0) == Some(&consequent.1)
            }
            PremiseRule::HornBiconditional {
                left,
                right,
                same_truth,
            } => {
                let lv = env.get(left).copied().unwrap_or(false);
                let rv = env.get(right).copied().unwrap_or(false);
                (lv == rv) == *same_truth
            }
            _ => true,
        });
        if sat {
            let ans = SemanticValue::Bool(env.get(&target_atom).copied().unwrap_or(false));
            let assign: Vec<(PropAtomId, bool)> = env.into_iter().collect();
            valid_models.push((assign, ans));
        }
    }

    finalize_discrete_models(
        valid_models,
        |assign| {
            assign
                .iter()
                .map(|(a, b)| (format!("p_{}", a.0), SemanticValue::Bool(*b)))
                .collect()
        },
        InconsistencyProof::UnsatHornCore {
            conflicting_nodes: constraint_nodes,
        },
    )
}

fn solve_exact_rational(nodes: &[&PremiseNode], dag: &PremiseDag) -> Certificate {
    if let Some(dm) = &dag.dual_method {
        if !dm.methods_agree {
            return Certificate::Inconsistent {
                proof: InconsistencyProof::DualMethodDisagreement {
                    primary_nodes: dm.primary_cone_nodes.clone(),
                    secondary_nodes: dm.secondary_cone_nodes.clone(),
                },
            };
        }
    }

    let mut values: BTreeMap<DagNodeId, (RationalValue, NumberNotation, QuantityUnit)> =
        BTreeMap::new();
    let mut conflict_nodes = Vec::new();

    for node in nodes {
        match &node.rule {
            PremiseRule::RationalLeaf {
                value,
                notation,
                unit,
                ..
            } => {
                values.insert(node.id, (*value, *notation, *unit));
            }
            PremiseRule::RationalBinaryOp {
                op,
                left,
                right,
                notation,
                unit,
                ..
            } => {
                let Some((lv, _, _)) = values.get(left).copied() else {
                    return underdetermined_rational_pair(*notation, *unit);
                };
                let Some((rv, _, _)) = values.get(right).copied() else {
                    return underdetermined_rational_pair(*notation, *unit);
                };
                let computed = match op {
                    ArithOp::Add => lv.checked_add(rv),
                    ArithOp::Sub => lv.checked_sub(rv),
                    ArithOp::Mul => lv.checked_mul(rv),
                    ArithOp::Div => lv.checked_div(rv),
                };
                let Some(val) = computed else {
                    return Certificate::Inconsistent {
                        proof: InconsistencyProof::AlgebraicContradiction {
                            conflicting_nodes: vec![*left, *right, node.id],
                        },
                    };
                };
                values.insert(node.id, (val, *notation, *unit));
            }
            PremiseRule::RationalConstraintEq { left, right } => {
                if let (Some((lv, _, _)), Some((rv, _, _))) =
                    (values.get(left).copied(), values.get(right).copied())
                {
                    if lv != rv {
                        conflict_nodes.push(*left);
                        conflict_nodes.push(*right);
                        conflict_nodes.push(node.id);
                    }
                }
            }
            _ => {}
        }
    }

    if !conflict_nodes.is_empty() {
        conflict_nodes.sort_unstable();
        conflict_nodes.dedup();
        return Certificate::Inconsistent {
            proof: InconsistencyProof::AlgebraicContradiction {
                conflicting_nodes: conflict_nodes,
            },
        };
    }

    match dag.query {
        ReductionQuery::EvaluateNode { target } => {
            if let Some((value, notation, unit)) = values.get(&target).copied() {
                Certificate::Unique {
                    value: SemanticValue::Rational {
                        value,
                        notation,
                        unit,
                    },
                }
            } else {
                underdetermined_rational_pair(NumberNotation::Integer, QuantityUnit::Dimensionless)
            }
        }
        _ => underdetermined_rational_pair(NumberNotation::Integer, QuantityUnit::Dimensionless),
    }
}

fn underdetermined_rational_pair(notation: NumberNotation, unit: QuantityUnit) -> Certificate {
    let va = SemanticValue::Rational {
        value: RationalValue::from_int(1),
        notation,
        unit,
    };
    let vb = SemanticValue::Rational {
        value: RationalValue::from_int(2),
        notation,
        unit,
    };
    Certificate::Underdetermined {
        model_a: CandidateModel {
            assignments: vec![("free_operand".to_owned(), va.clone())],
            projected_answer: va,
        },
        model_b: CandidateModel {
            assignments: vec![("free_operand".to_owned(), vb.clone())],
            projected_answer: vb,
        },
    }
}

fn solve_open_reasoning(
    nodes: &[&PremiseNode],
    query: &ReductionQuery,
    options: &[ChoiceOption],
) -> Certificate {
    let kind = match query {
        ReductionQuery::SelectOpenEntity { kind } => *kind,
        _ => super::OpenReasoningKind::ContextualTradeoff,
    };

    let mut winner: Option<EntityId> = None;
    let mut priority_axis = None;

    for node in nodes {
        if let PremiseRule::OpenContextPriority { prioritized_axis } = &node.rule {
            priority_axis = Some(*prioritized_axis);
        }
    }
    for node in nodes {
        match &node.rule {
            PremiseRule::OpenProfile {
                entity,
                strong_axis,
                ..
            } if priority_axis == Some(*strong_axis) => {
                winner = Some(*entity);
            }
            PremiseRule::OpenExceptionClause {
                baseline_entity,
                override_entity,
                triggered,
                ..
            } => {
                winner = Some(if *triggered {
                    *override_entity
                } else {
                    *baseline_entity
                });
            }
            PremiseRule::OpenAnalogyPair {
                candidate_right,
                holds: true,
                ..
            } => {
                winner = Some(*candidate_right);
            }
            _ => {}
        }
    }

    let score_policy = if let Some(win_id) = winner {
        options
            .iter()
            .find(|o| o.value == SemanticValue::Entity(win_id))
            .map_or(OpenScorePolicy::UnscoredOpen, |opt| {
                OpenScorePolicy::OptionIndexed {
                    correct_label: opt.label,
                }
            })
    } else if let Some(first) = options.first() {
        OpenScorePolicy::OptionIndexed {
            correct_label: first.label,
        }
    } else {
        OpenScorePolicy::UnscoredOpen
    };

    Certificate::OpenRoute { kind, score_policy }
}

fn finalize_discrete_models<M>(
    valid_models: Vec<(M, SemanticValue)>,
    format_assign: impl Fn(&M) -> Vec<(String, SemanticValue)>,
    unsat_proof: InconsistencyProof,
) -> Certificate {
    if valid_models.is_empty() {
        return Certificate::Inconsistent { proof: unsat_proof };
    }
    let (_, ref first_ans) = valid_models[0];
    if let Some(second_idx) = valid_models.iter().position(|(_, ans)| ans != first_ans) {
        let (ref m0, ref a0) = valid_models[0];
        let (ref m1, ref a1) = valid_models[second_idx];
        Certificate::Underdetermined {
            model_a: CandidateModel {
                assignments: format_assign(m0),
                projected_answer: a0.clone(),
            },
            model_b: CandidateModel {
                assignments: format_assign(m1),
                projected_answer: a1.clone(),
            },
        }
    } else {
        Certificate::Unique {
            value: first_ans.clone(),
        }
    }
}

fn permute_all<T: Copy>(items: &[T], start: usize, out: &mut Vec<Vec<T>>) {
    if start == items.len() {
        out.push(items.to_vec());
        return;
    }
    let mut buf = items.to_vec();
    fn backtrack<T: Copy>(buf: &mut [T], idx: usize, out: &mut Vec<Vec<T>>) {
        if idx == buf.len() {
            out.push(buf.to_vec());
            return;
        }
        for swap_i in idx..buf.len() {
            buf.swap(idx, swap_i);
            backtrack(buf, idx + 1, out);
            buf.swap(idx, swap_i);
        }
    }
    backtrack(&mut buf, start, out);
}
