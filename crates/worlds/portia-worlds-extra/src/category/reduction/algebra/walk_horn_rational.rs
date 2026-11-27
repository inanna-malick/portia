//! Group-walk, Horn-clause truth, exact-rational DAG, and open-reasoning solvers.

use std::collections::{BTreeMap, BTreeSet};

use super::order_and_interval::finalize_discrete_models;
use crate::category::reduction::dag::{PremiseDag, PremiseNode, PremiseRule, ReductionQuery};
use crate::category::reduction::{
    ArithOp, CandidateModel, Certificate, InconsistencyProof, OpenReasoningKind, OpenScorePolicy,
};
use crate::category::world::{
    CardinalDir, ChoiceOption, DagNodeId, EntityId, NumberNotation, PropAtomId, QuantityUnit,
    RationalValue, SemanticValue,
};

pub(super) fn solve_group_walk(nodes: &[&PremiseNode], query: &ReductionQuery) -> Certificate {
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

pub(super) fn solve_horn_truth(nodes: &[&PremiseNode], query: &ReductionQuery) -> Certificate {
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

pub(super) fn solve_exact_rational(nodes: &[&PremiseNode], dag: &PremiseDag) -> Certificate {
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

pub(super) fn solve_open_reasoning(
    nodes: &[&PremiseNode],
    query: &ReductionQuery,
    options: &[ChoiceOption],
) -> Certificate {
    let kind = match query {
        ReductionQuery::SelectOpenEntity { kind } => *kind,
        _ => OpenReasoningKind::ContextualTradeoff,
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
