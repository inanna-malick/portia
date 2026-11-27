//! Discrete permutation, partial-order, and interval-set reduction solvers.

use std::collections::BTreeMap;

use crate::category::reduction::dag::{PremiseNode, PremiseRule, ReductionQuery};
use crate::category::reduction::{CandidateModel, Certificate, InconsistencyProof};
use crate::category::world::{DagNodeId, EntityAtom, EntityId, QuantityUnit, SemanticValue};

pub(super) fn solve_permutation(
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

pub(super) fn solve_partial_order(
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

pub(super) fn solve_interval_set(nodes: &[&PremiseNode], query: &ReductionQuery) -> Certificate {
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

pub(super) fn finalize_discrete_models<M>(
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
