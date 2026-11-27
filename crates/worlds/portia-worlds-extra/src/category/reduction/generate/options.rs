//! Multiple-choice construction and distractors.

use crate::category::reduction::algebra::{
    solve_reduction_certificate, solve_reduction_world_expected_answer,
};
use crate::category::reduction::dag::{PremiseDag, ReductionQuery};
use crate::category::reduction::{
    Certificate, OpenScorePolicy, ReductionAlgebra, ReductionWorldSpec, SurfaceSkin,
};
use crate::category::tape::{ChoiceTape, ShrinkStage};
use crate::category::world::{
    CardinalDir, ChoiceOption, EntityAtom, NumberNotation, OptionLabel, QuantityUnit,
    RationalValue, SemanticValue, TurnStep,
};

pub(super) fn build_options_for_algebra(
    tape: &mut ChoiceTape,
    algebra: ReductionAlgebra,
    entities: &[EntityAtom],
    dag: &PremiseDag,
    skin: SurfaceSkin,
) -> Vec<ChoiceOption> {
    if !skin.has_options() {
        return Vec::new();
    }
    match algebra {
        ReductionAlgebra::Permutation
        | ReductionAlgebra::PartialOrder
        | ReductionAlgebra::OpenNaturalReasoning => {
            let probe_opts: Vec<ChoiceOption> = entities
                .iter()
                .enumerate()
                .take(OptionLabel::ALL.len())
                .map(|(i, ent)| ChoiceOption {
                    label: OptionLabel::ALL[i],
                    value: SemanticValue::Entity(ent.id),
                    display_token: Some(ent.surface_ident.clone()),
                })
                .collect();
            let prelim = solve_reduction_certificate(algebra, entities, dag, &probe_opts);
            let gold = match prelim {
                Certificate::Unique { value } => value,
                Certificate::OpenRoute {
                    score_policy: OpenScorePolicy::OptionIndexed { correct_label },
                    ..
                } => probe_opts
                    .iter()
                    .find(|o| o.label == correct_label)
                    .map_or_else(
                        || SemanticValue::Entity(entities[0].id),
                        |o| o.value.clone(),
                    ),
                _ => SemanticValue::Entity(entities[0].id),
            };
            let mut alts_iter = entities
                .iter()
                .map(|e| SemanticValue::Entity(e.id))
                .filter(|v| v != &gold);
            let alt1 = alts_iter.next().unwrap_or(SemanticValue::Integer(701));
            let alt2 = alts_iter.next().unwrap_or(SemanticValue::Integer(712));
            let alt3 = alts_iter.next().unwrap_or(SemanticValue::Integer(723));
            pack_four_options(tape, gold, [alt1, alt2, alt3], entities)
        }
        ReductionAlgebra::HornTruth => {
            let bool_vals = [
                (SemanticValue::Bool(true), "true"),
                (SemanticValue::Bool(false), "false"),
            ];
            let perm =
                tape.choose_permutation(ShrinkStage::Leaf, "world/leaf/red_bool_opt_perm", 2);
            perm.into_iter()
                .enumerate()
                .map(|(slot, idx)| {
                    let (ref v, tok) = bool_vals[idx];
                    ChoiceOption {
                        label: OptionLabel::ALL[slot],
                        value: v.clone(),
                        display_token: Some(tok.to_owned()),
                    }
                })
                .collect()
        }
        ReductionAlgebra::GroupWalk => match dag.query {
            ReductionQuery::ReturnedToOrigin => {
                let bool_vals = [
                    (SemanticValue::Bool(true), "true"),
                    (SemanticValue::Bool(false), "false"),
                ];
                let perm =
                    tape.choose_permutation(ShrinkStage::Leaf, "world/leaf/red_bool_opt_perm", 2);
                perm.into_iter()
                    .enumerate()
                    .map(|(slot, idx)| {
                        let (ref v, tok) = bool_vals[idx];
                        ChoiceOption {
                            label: OptionLabel::ALL[slot],
                            value: v.clone(),
                            display_token: Some(tok.to_owned()),
                        }
                    })
                    .collect()
            }
            ReductionQuery::FinalResidue => {
                let prelim = solve_reduction_certificate(algebra, entities, dag, &[]);
                let (modulus, val) = match prelim {
                    Certificate::Unique {
                        value: SemanticValue::Residue { modulus, value },
                    } => (modulus.max(4), value),
                    _ => (12, 0),
                };
                let gold = SemanticValue::Residue {
                    modulus,
                    value: val % modulus,
                };
                let alt1 = SemanticValue::Residue {
                    modulus,
                    value: (val + 1) % modulus,
                };
                let alt2 = SemanticValue::Residue {
                    modulus,
                    value: (val + 2) % modulus,
                };
                let alt3 = SemanticValue::Residue {
                    modulus,
                    value: (val + modulus - 1) % modulus,
                };
                pack_four_options(tape, gold, [alt1, alt2, alt3], entities)
            }
            _ => {
                let prelim = solve_reduction_certificate(algebra, entities, dag, &[]);
                let (x, y, heading) = match prelim {
                    Certificate::Unique {
                        value: SemanticValue::Coord2D { x, y, heading },
                    } => (x, y, heading),
                    _ => (0, 0, CardinalDir::North),
                };
                let gold = SemanticValue::Coord2D { x, y, heading };
                let dx = if tape.choose_index(ShrinkStage::Leaf, "leaf/opt/coord_dx_sign", 2) == 0 {
                    2
                } else {
                    -2
                };
                let dy = if tape.choose_index(ShrinkStage::Leaf, "leaf/opt/coord_dy_sign", 2) == 0 {
                    2
                } else {
                    -2
                };
                let alt1 = SemanticValue::Coord2D {
                    x: x + dx,
                    y,
                    heading,
                };
                let alt2 = SemanticValue::Coord2D {
                    x,
                    y: y + dy,
                    heading: heading.apply_turn(TurnStep::TurnAround180),
                };
                let alt3 = SemanticValue::Coord2D {
                    x: x + dx,
                    y: y + dy,
                    heading: heading.apply_turn(TurnStep::TurnAround180),
                };
                pack_four_options(tape, gold, [alt1, alt2, alt3], entities)
            }
        },
        ReductionAlgebra::IntervalSet => {
            let prelim = solve_reduction_certificate(algebra, entities, dag, &[]);
            match prelim {
                Certificate::Unique {
                    value: SemanticValue::Integer(cnt),
                } => {
                    let gold = SemanticValue::Integer(cnt);
                    let alt1 = SemanticValue::Integer(cnt + 1);
                    let alt2 = SemanticValue::Integer(if cnt > 0 { cnt - 1 } else { cnt + 4 });
                    let alt3 = SemanticValue::Integer(cnt + 2);
                    pack_four_options(tape, gold, [alt1, alt2, alt3], entities)
                }
                Certificate::Unique {
                    value:
                        SemanticValue::Interval {
                            start_tick,
                            end_tick,
                            unit,
                        },
                } => {
                    let dur = (end_tick - start_tick).max(1);
                    let gold = SemanticValue::Interval {
                        start_tick,
                        end_tick,
                        unit,
                    };
                    let alt1 = SemanticValue::Interval {
                        start_tick: start_tick - dur,
                        end_tick: start_tick,
                        unit,
                    };
                    let alt2 = SemanticValue::Interval {
                        start_tick: end_tick,
                        end_tick: end_tick + dur,
                        unit,
                    };
                    let alt3 = SemanticValue::Interval {
                        start_tick: end_tick + dur,
                        end_tick: end_tick + 2 * dur,
                        unit,
                    };
                    pack_four_options(tape, gold, [alt1, alt2, alt3], entities)
                }
                _ => {
                    let gold = SemanticValue::Interval {
                        start_tick: 10,
                        end_tick: 11,
                        unit: QuantityUnit::Hours,
                    };
                    let alt1 = SemanticValue::Interval {
                        start_tick: 8,
                        end_tick: 9,
                        unit: QuantityUnit::Hours,
                    };
                    let alt2 = SemanticValue::Interval {
                        start_tick: 16,
                        end_tick: 17,
                        unit: QuantityUnit::Hours,
                    };
                    let alt3 = SemanticValue::Interval {
                        start_tick: 17,
                        end_tick: 18,
                        unit: QuantityUnit::Hours,
                    };
                    pack_four_options(tape, gold, [alt1, alt2, alt3], entities)
                }
            }
        }
        ReductionAlgebra::ExactRational => {
            let prelim = solve_reduction_certificate(algebra, entities, dag, &[]);
            let (base_r, notation, unit) = match prelim {
                Certificate::Unique {
                    value:
                        SemanticValue::Rational {
                            value,
                            notation,
                            unit,
                        },
                } => (value, notation, unit),
                _ => (
                    RationalValue::from_int(10),
                    NumberNotation::Integer,
                    QuantityUnit::Items,
                ),
            };
            let gold = SemanticValue::Rational {
                value: base_r,
                notation,
                unit,
            };
            let d1 = SemanticValue::Rational {
                value: base_r
                    .checked_add(RationalValue::from_int(3))
                    .unwrap_or(base_r),
                notation,
                unit,
            };
            let d2 = SemanticValue::Rational {
                value: base_r
                    .checked_sub(RationalValue::from_int(2))
                    .unwrap_or(base_r),
                notation,
                unit,
            };
            let d3 = SemanticValue::Rational {
                value: base_r
                    .checked_add(RationalValue::from_int(9))
                    .unwrap_or(base_r),
                notation,
                unit,
            };
            pack_four_options(tape, gold, [d1, d2, d3], entities)
        }
    }
}

fn pack_four_options(
    tape: &mut ChoiceTape,
    gold: SemanticValue,
    alts: [SemanticValue; 3],
    entities: &[EntityAtom],
) -> Vec<ChoiceOption> {
    let mut vals = vec![gold];
    for a in alts {
        if !vals.contains(&a) {
            vals.push(a);
        }
    }
    let mut extra = 701i64;
    while vals.len() < 4 {
        vals.push(SemanticValue::Integer(extra));
        extra += 11;
    }
    let perm = tape.choose_permutation(ShrinkStage::Leaf, "world/leaf/red_opt_perm", 4);
    perm.into_iter()
        .enumerate()
        .map(|(slot, idx)| {
            let v = vals[idx].clone();
            ChoiceOption {
                label: OptionLabel::ALL[slot],
                display_token: Some(v.canonical_token(entities)),
                value: v,
            }
        })
        .collect()
}

pub(super) fn gold_option_label_for_world(spec: &ReductionWorldSpec) -> Option<OptionLabel> {
    let expected = solve_reduction_world_expected_answer(spec)?;
    spec.options
        .iter()
        .find(|o| o.value == expected)
        .map(|o| o.label)
}

pub(super) fn distractor_values_for_gold(
    tape: &mut ChoiceTape,
    gold: &SemanticValue,
    entities: &[EntityAtom],
) -> Vec<SemanticValue> {
    match gold {
        SemanticValue::Entity(_) => entities
            .iter()
            .map(|e| SemanticValue::Entity(e.id))
            .filter(|v| v != gold)
            .take(3)
            .collect(),
        SemanticValue::Bool(b) => vec![SemanticValue::Bool(!*b)],
        SemanticValue::Residue { modulus, value } => {
            let m = (*modulus).max(4);
            let v = *value % m;
            vec![
                SemanticValue::Residue {
                    modulus: m,
                    value: (v + 1) % m,
                },
                SemanticValue::Residue {
                    modulus: m,
                    value: (v + 2) % m,
                },
                SemanticValue::Residue {
                    modulus: m,
                    value: (v + m - 1) % m,
                },
            ]
        }
        SemanticValue::Coord2D { x, y, heading } => {
            let dx = if tape.choose_index(ShrinkStage::Leaf, "distractor/coord_dx_sign", 2) == 0 {
                2
            } else {
                -2
            };
            let dy = if tape.choose_index(ShrinkStage::Leaf, "distractor/coord_dy_sign", 2) == 0 {
                2
            } else {
                -2
            };
            vec![
                SemanticValue::Coord2D {
                    x: *x + dx,
                    y: *y,
                    heading: *heading,
                },
                SemanticValue::Coord2D {
                    x: *x,
                    y: *y + dy,
                    heading: heading.apply_turn(TurnStep::TurnAround180),
                },
                SemanticValue::Coord2D {
                    x: *x + dx,
                    y: *y + dy,
                    heading: heading.apply_turn(TurnStep::TurnAround180),
                },
            ]
        }
        SemanticValue::Integer(cnt) => vec![
            SemanticValue::Integer(*cnt + 1),
            SemanticValue::Integer(if *cnt > 0 { *cnt - 1 } else { *cnt + 4 }),
            SemanticValue::Integer(*cnt + 2),
        ],
        SemanticValue::Interval {
            start_tick,
            end_tick,
            unit,
        } => {
            let dur = (*end_tick - *start_tick).max(1);
            vec![
                SemanticValue::Interval {
                    start_tick: *start_tick - dur,
                    end_tick: *start_tick,
                    unit: *unit,
                },
                SemanticValue::Interval {
                    start_tick: *end_tick,
                    end_tick: *end_tick + dur,
                    unit: *unit,
                },
                SemanticValue::Interval {
                    start_tick: *end_tick + dur,
                    end_tick: *end_tick + 2 * dur,
                    unit: *unit,
                },
            ]
        }
        SemanticValue::Rational {
            value: base_r,
            notation,
            unit,
        } => vec![
            SemanticValue::Rational {
                value: base_r
                    .checked_add(RationalValue::from_int(3))
                    .unwrap_or(*base_r),
                notation: *notation,
                unit: *unit,
            },
            SemanticValue::Rational {
                value: base_r
                    .checked_sub(RationalValue::from_int(2))
                    .unwrap_or(*base_r),
                notation: *notation,
                unit: *unit,
            },
            SemanticValue::Rational {
                value: base_r
                    .checked_add(RationalValue::from_int(9))
                    .unwrap_or(*base_r),
                notation: *notation,
                unit: *unit,
            },
        ],
        _ => Vec::new(),
    }
}

pub(super) fn pack_options_avoiding_labels(
    tape: &mut ChoiceTape,
    gold: SemanticValue,
    distractors: Vec<SemanticValue>,
    entities: &[EntityAtom],
    avoid_labels: &[OptionLabel],
    path_prefix: &str,
) -> Vec<ChoiceOption> {
    let mut alts = Vec::new();
    for d in distractors {
        if d != gold && !alts.contains(&d) {
            alts.push(d);
        }
    }
    let target_len = if matches!(gold, SemanticValue::Bool(_)) {
        2
    } else {
        4
    };
    let mut extra = 701i64;
    while 1 + alts.len() < target_len {
        let cand = SemanticValue::Integer(extra);
        extra += 11;
        if cand != gold && !alts.contains(&cand) {
            alts.push(cand);
        }
    }
    alts.truncate(target_len - 1);

    let allowed_slots: Vec<usize> = (0..target_len)
        .filter(|&slot| !avoid_labels.contains(&OptionLabel::ALL[slot]))
        .collect();
    let gold_slot = if allowed_slots.is_empty() {
        tape.choose_index(
            ShrinkStage::Leaf,
            &format!("{path_prefix}/gold_slot"),
            target_len as u64,
        )
    } else {
        let pick = tape.choose_index(
            ShrinkStage::Leaf,
            &format!("{path_prefix}/gold_slot"),
            allowed_slots.len() as u64,
        );
        allowed_slots[pick]
    };

    let alt_perm = tape.choose_permutation(
        ShrinkStage::Leaf,
        &format!("{path_prefix}/alt_perm"),
        alts.len(),
    );
    let mut alt_iter = alt_perm.into_iter().map(|idx| alts[idx].clone());
    (0..target_len)
        .map(|slot| {
            let v = if slot == gold_slot {
                gold.clone()
            } else {
                alt_iter.next().unwrap_or_else(|| gold.clone())
            };
            ChoiceOption {
                label: OptionLabel::ALL[slot],
                display_token: Some(v.canonical_token(entities)),
                value: v,
            }
        })
        .collect()
}
