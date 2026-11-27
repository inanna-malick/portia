//! Exact `H = 0` solvers and machine-checkable `Certificate` constructors across all `7`
//! `ReductionAlgebra` variants (`Permutation`, `PartialOrder`, `IntervalSet`, `GroupWalk`,
//! `HornTruth`, `ExactRational`, `OpenNaturalReasoning`).


mod order_and_interval;
mod walk_horn_rational;

use order_and_interval::{solve_interval_set, solve_partial_order, solve_permutation};
use walk_horn_rational::{
    solve_exact_rational, solve_group_walk, solve_horn_truth, solve_open_reasoning,
};

use super::dag::{PremiseDag, PremiseRule};
use super::{
    CandidateModel, Certificate, InconsistencyProof, OpenScorePolicy, ReductionAlgebra,
    ReductionWorldSpec,
};
use crate::category::world::{
    ChoiceOption, DagNodeId, EntityAtom, EntityId, RationalValue, SemanticValue,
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
            if let SemanticValue::Residue { value: sv, .. } = upstream_val {
                let m = (*modulus).max(1);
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
