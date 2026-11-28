//! Premise DAG construction for closed reduction algebras.

use crate::category::lexicon::draw_distinct_entities;
use crate::category::reduction::dag::{
    DualMethodWitness, PremiseNode, PremiseRole, PremiseRule, ReductionQuery,
};
use crate::category::reduction::{ArithOp, PropPredicateTag};
use crate::category::tape::{ChoiceTape, ShrinkStage};
use crate::category::world::{
    AttributeTag, CardinalDir, DagNodeId, EntityAtom, EntityId, EntityRole, NumberNotation,
    PropAtomId, QuantityUnit, RationalValue, SemanticValue, TurnStep,
};

pub(super) fn build_permutation_dag(
    tape: &mut ChoiceTape,
) -> (
    Vec<EntityAtom>,
    Vec<PremiseNode>,
    Option<DualMethodWitness>,
    ReductionQuery,
) {
    let n = tape.choose_range(ShrinkStage::Leaf, "world/leaf/perm_n", 4, 6) as usize;
    let entities = draw_distinct_entities(tape, EntityRole::Artifact, n, "world/perm_ent");
    let init_ids: Vec<EntityId> = entities.iter().map(|e| e.id).collect();
    let mut nodes = vec![PremiseNode {
        id: DagNodeId(0),
        depends_on: Vec::new(),
        logical_step: 0,
        presentation_order_key: 0,
        role: PremiseRole::Essential,
        dimension_exp: 0,
        rule: PremiseRule::PermInitialOrder {
            slot_entities: init_ids,
        },
    }];

    let swaps = tape.choose_range(ShrinkStage::Container, "world/container/perm_swaps", 2, 4) as u16;
    for step in 1..=swaps {
        let a = tape.choose_index(
            ShrinkStage::Leaf,
            &format!("world/leaf/swap_a_{step}"),
            n as u64,
        ) as u8;
        let b_raw = tape.choose_index(
            ShrinkStage::Leaf,
            &format!("world/leaf/swap_b_{step}"),
            (n - 1) as u64,
        ) as u8;
        let b = if b_raw >= a { b_raw + 1 } else { b_raw };
        nodes.push(PremiseNode {
            id: DagNodeId(step),
            depends_on: vec![DagNodeId(step - 1)],
            logical_step: step,
            presentation_order_key: i32::from(step),
            role: PremiseRole::Essential,
            dimension_exp: 0,
            rule: PremiseRule::PermSwapSlots {
                slot_a: a,
                slot_b: b,
            },
        });
    }
    let query_slot =
        tape.choose_index(ShrinkStage::Leaf, "world/leaf/perm_query_slot", n as u64) as u8;
    (
        entities,
        nodes,
        None,
        ReductionQuery::EntityAtSlot { slot: query_slot },
    )
}

pub(super) fn build_partial_order_dag(
    tape: &mut ChoiceTape,
    drop_middle_edge: bool,
) -> (
    Vec<EntityAtom>,
    Vec<PremiseNode>,
    Option<DualMethodWitness>,
    ReductionQuery,
) {
    let n = 5usize;
    let entities = draw_distinct_entities(tape, EntityRole::Agent, n, "world/poset_ent");
    let chain_perm = tape.choose_permutation(ShrinkStage::Leaf, "world/leaf/poset_chain", n);
    let mut nodes = Vec::new();
    let mut step = 0u16;
    for i in 0..(n - 1) {
        if drop_middle_edge && i == 1 {
            continue;
        }
        let u = entities[chain_perm[i]].id;
        let v = entities[chain_perm[i + 1]].id;
        nodes.push(PremiseNode {
            id: DagNodeId(i as u16),
            depends_on: Vec::new(),
            logical_step: step,
            presentation_order_key: i32::from(step),
            role: PremiseRole::Essential,
            dimension_exp: 0,
            rule: PremiseRule::OrderStrictPrecedes {
                before: u,
                after: v,
            },
        });
        step += 1;
    }
    // Optional redundant transitive chord for Phase-A shrinker testing.
    if !drop_middle_edge && tape.choose_bool(ShrinkStage::Container, "world/container/poset_chord")
    {
        nodes.push(PremiseNode {
            id: DagNodeId(10),
            depends_on: vec![DagNodeId(0), DagNodeId(1)],
            logical_step: step + 1,
            presentation_order_key: i32::from(step + 1),
            role: PremiseRole::Redundant,
            dimension_exp: 0,
            rule: PremiseRule::OrderStrictPrecedes {
                before: entities[chain_perm[0]].id,
                after: entities[chain_perm[n - 1]].id,
            },
        });
    }
    (
        entities,
        nodes,
        None,
        ReductionQuery::EntityAtRank { zero_based_rank: 1 },
    )
}

pub(super) fn build_interval_dag(
    tape: &mut ChoiceTape,
) -> (
    Vec<EntityAtom>,
    Vec<PremiseNode>,
    Option<DualMethodWitness>,
    ReductionQuery,
) {
    let entities = draw_distinct_entities(tape, EntityRole::Agent, 2, "world/interval_ent");
    let slot = tape.choose_range(ShrinkStage::Leaf, "world/leaf/interval_slot", 9, 15);
    let units = [
        QuantityUnit::Hours,
        QuantityUnit::Minutes,
        QuantityUnit::Days,
    ];
    let unit = units[tape.choose_index(
        ShrinkStage::Leaf,
        "world/leaf/interval_unit",
        units.len() as u64,
    )];
    let duration = tape.choose_range(ShrinkStage::Leaf, "world/leaf/interval_dur", 1, 2);
    let count_query = tape.choose_bool(ShrinkStage::FixedSemantic, "world/leaf/interval_count_query");
    let extra_span = if count_query {
        tape.choose_range(ShrinkStage::Leaf, "world/leaf/interval_extra_span", 1, 3)
    } else {
        0
    };
    let min_tick = (slot - duration - 2).min(6);
    let max_tick = (slot + duration + extra_span + 3).max(20);
    let nodes = vec![
        PremiseNode {
            id: DagNodeId(0),
            depends_on: Vec::new(),
            logical_step: 0,
            presentation_order_key: 0,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::IntervalUniverse {
                min_tick,
                max_tick,
                unit,
            },
        },
        PremiseNode {
            id: DagNodeId(1),
            depends_on: vec![DagNodeId(0)],
            logical_step: 1,
            presentation_order_key: 10,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::IntervalDuration {
                required_ticks: duration,
            },
        },
        PremiseNode {
            id: DagNodeId(2),
            depends_on: vec![DagNodeId(0)],
            logical_step: 2,
            presentation_order_key: 20,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::IntervalPermittedWindow {
                entity: entities[0].id,
                start_tick: slot - duration,
                end_tick: slot + duration + extra_span,
            },
        },
        PremiseNode {
            id: DagNodeId(3),
            depends_on: vec![DagNodeId(2)],
            logical_step: 3,
            presentation_order_key: 30,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::IntervalBlockedWindow {
                entity: entities[1].id,
                start_tick: slot - duration,
                end_tick: slot,
            },
        },
    ];
    let query = if count_query {
        ReductionQuery::FeasibleWindowCount
    } else {
        ReductionQuery::EarliestFeasibleWindow
    };
    (entities, nodes, None, query)
}

pub(super) fn build_group_walk_dag(
    tape: &mut ChoiceTape,
) -> (
    Vec<EntityAtom>,
    Vec<PremiseNode>,
    Option<DualMethodWitness>,
    ReductionQuery,
) {
    let entities = draw_distinct_entities(tape, EntityRole::Agent, 1, "world/walk_ent");
    let walk_mode = tape.choose_index(ShrinkStage::FixedSemantic, "world/leaf/walk_mode", 3);

    match walk_mode {
        0 => {
            let init_heading = CardinalDir::ALL[tape.choose_index(
                ShrinkStage::Leaf,
                "world/leaf/walk_init_heading",
                CardinalDir::ALL.len() as u64,
            )];
            let s1 = tape.choose_range(ShrinkStage::Leaf, "world/leaf/walk_s1", 2, 9);
            let s2 = tape.choose_range(ShrinkStage::Leaf, "world/leaf/walk_s2", 1, 7);
            let close_loop = tape.choose_bool(ShrinkStage::Leaf, "world/leaf/walk_loop");
            let last_steps = if close_loop { s2 } else { s2 + 1 };
            let nodes = vec![
                PremiseNode {
                    id: DagNodeId(0),
                    depends_on: Vec::new(),
                    logical_step: 0,
                    presentation_order_key: 0,
                    role: PremiseRole::Essential,
                    dimension_exp: 1,
                    rule: PremiseRule::GroupOrigin2D {
                        x: 0,
                        y: 0,
                        heading: init_heading,
                    },
                },
                PremiseNode {
                    id: DagNodeId(1),
                    depends_on: vec![DagNodeId(0)],
                    logical_step: 1,
                    presentation_order_key: 10,
                    role: PremiseRole::Essential,
                    dimension_exp: 1,
                    rule: PremiseRule::GroupMove2D {
                        turn: TurnStep::KeepHeading,
                        steps: s1,
                    },
                },
                PremiseNode {
                    id: DagNodeId(2),
                    depends_on: vec![DagNodeId(1)],
                    logical_step: 2,
                    presentation_order_key: 20,
                    role: PremiseRole::Essential,
                    dimension_exp: 1,
                    rule: PremiseRule::GroupMove2D {
                        turn: TurnStep::TurnRight90,
                        steps: s2,
                    },
                },
                PremiseNode {
                    id: DagNodeId(3),
                    depends_on: vec![DagNodeId(2)],
                    logical_step: 3,
                    presentation_order_key: 30,
                    role: PremiseRole::Essential,
                    dimension_exp: 1,
                    rule: PremiseRule::GroupMove2D {
                        turn: TurnStep::TurnRight90,
                        steps: s1,
                    },
                },
                PremiseNode {
                    id: DagNodeId(4),
                    depends_on: vec![DagNodeId(3)],
                    logical_step: 4,
                    presentation_order_key: 40,
                    role: PremiseRole::Essential,
                    dimension_exp: 1,
                    rule: PremiseRule::GroupMove2D {
                        turn: TurnStep::TurnRight90,
                        steps: last_steps,
                    },
                },
            ];
            (entities, nodes, None, ReductionQuery::ReturnedToOrigin)
        }
        1 => {
            let init_x = tape.choose_range(ShrinkStage::Leaf, "world/leaf/walk_x0", -2, 2);
            let init_y = tape.choose_range(ShrinkStage::Leaf, "world/leaf/walk_y0", -2, 2);
            let init_heading = CardinalDir::ALL[tape.choose_index(
                ShrinkStage::Leaf,
                "world/leaf/walk_init_heading",
                CardinalDir::ALL.len() as u64,
            )];
            let move_count =
                tape.choose_range(ShrinkStage::Container, "world/container/walk_moves", 2, 4)
                    as u16;
            let mut nodes = vec![PremiseNode {
                id: DagNodeId(0),
                depends_on: Vec::new(),
                logical_step: 0,
                presentation_order_key: 0,
                role: PremiseRole::Essential,
                dimension_exp: 1,
                rule: PremiseRule::GroupOrigin2D {
                    x: init_x,
                    y: init_y,
                    heading: init_heading,
                },
            }];
            for k in 1..=move_count {
                let turn = TurnStep::ALL[tape.choose_index(
                    ShrinkStage::Leaf,
                    &format!("world/leaf/walk_turn_{k}"),
                    TurnStep::ALL.len() as u64,
                )];
                let steps = tape.choose_range(
                    ShrinkStage::Leaf,
                    &format!("world/leaf/walk_steps_{k}"),
                    1,
                    6,
                );
                nodes.push(PremiseNode {
                    id: DagNodeId(k),
                    depends_on: vec![DagNodeId(k - 1)],
                    logical_step: k,
                    presentation_order_key: i32::from(k) * 10,
                    role: PremiseRole::Essential,
                    dimension_exp: 1,
                    rule: PremiseRule::GroupMove2D { turn, steps },
                });
            }
            (entities, nodes, None, ReductionQuery::FinalCoord2D)
        }
        _ => {
            let moduli = [7u32, 8, 10, 12, 16, 24];
            let modulus = moduli[tape.choose_index(
                ShrinkStage::Leaf,
                "world/leaf/walk_modulus",
                moduli.len() as u64,
            )];
            let residue = tape.choose_index(
                ShrinkStage::Leaf,
                "world/leaf/walk_init_residue",
                u64::from(modulus),
            ) as u32;
            let shift_count =
                tape.choose_range(ShrinkStage::Container, "world/container/walk_shifts", 2, 4)
                    as u16;
            let mut nodes = vec![PremiseNode {
                id: DagNodeId(0),
                depends_on: Vec::new(),
                logical_step: 0,
                presentation_order_key: 0,
                role: PremiseRole::Essential,
                dimension_exp: 1,
                rule: PremiseRule::GroupOriginMod { modulus, residue },
            }];
            for k in 1..=shift_count {
                let raw_delta = tape.choose_range(
                    ShrinkStage::Leaf,
                    &format!("world/leaf/walk_delta_{k}"),
                    -7,
                    8,
                );
                let delta = if raw_delta >= 0 {
                    raw_delta + 1
                } else {
                    raw_delta
                };
                nodes.push(PremiseNode {
                    id: DagNodeId(k),
                    depends_on: vec![DagNodeId(k - 1)],
                    logical_step: k,
                    presentation_order_key: i32::from(k) * 10,
                    role: PremiseRole::Essential,
                    dimension_exp: 1,
                    rule: PremiseRule::GroupShiftMod { delta },
                });
            }
            (entities, nodes, None, ReductionQuery::FinalResidue)
        }
    }
}

pub(super) fn build_horn_dag(
    tape: &mut ChoiceTape,
) -> (
    Vec<EntityAtom>,
    Vec<PremiseNode>,
    Option<DualMethodWitness>,
    ReductionQuery,
) {
    let entities = draw_distinct_entities(tape, EntityRole::Agent, 3, "world/horn_ent");
    let root_truth = tape.choose_bool(ShrinkStage::Leaf, "world/leaf/horn_root_truth");
    let flip_mid = tape.choose_bool(ShrinkStage::Leaf, "world/leaf/horn_flip_mid");
    let mid_truth = if flip_mid { !root_truth } else { root_truth };
    let final_truth = !mid_truth;

    let nodes = vec![
        PremiseNode {
            id: DagNodeId(0),
            depends_on: Vec::new(),
            logical_step: 0,
            presentation_order_key: 0,
            role: PremiseRole::Essential,
            dimension_exp: 0,
            rule: PremiseRule::HornAtomBinding {
                atom: PropAtomId(0),
                entity: entities[0].id,
                predicate: PropPredicateTag::TruthTeller,
            },
        },
        PremiseNode {
            id: DagNodeId(1),
            depends_on: Vec::new(),
            logical_step: 1,
            presentation_order_key: 10,
            role: PremiseRole::Essential,
            dimension_exp: 0,
            rule: PremiseRule::HornAtomBinding {
                atom: PropAtomId(1),
                entity: entities[1].id,
                predicate: PropPredicateTag::ScheduledActive,
            },
        },
        PremiseNode {
            id: DagNodeId(2),
            depends_on: Vec::new(),
            logical_step: 2,
            presentation_order_key: 20,
            role: PremiseRole::Essential,
            dimension_exp: 0,
            rule: PremiseRule::HornAtomBinding {
                atom: PropAtomId(2),
                entity: entities[2].id,
                predicate: PropPredicateTag::ClearanceHolder,
            },
        },
        PremiseNode {
            id: DagNodeId(3),
            depends_on: vec![DagNodeId(0)],
            logical_step: 3,
            presentation_order_key: 30,
            role: PremiseRole::Essential,
            dimension_exp: 0,
            rule: PremiseRule::HornUnitFact {
                atom: PropAtomId(0),
                truth: root_truth,
            },
        },
        PremiseNode {
            id: DagNodeId(4),
            depends_on: vec![DagNodeId(3), DagNodeId(1)],
            logical_step: 4,
            presentation_order_key: 40,
            role: PremiseRole::Essential,
            dimension_exp: 0,
            rule: PremiseRule::HornBiconditional {
                left: PropAtomId(0),
                right: PropAtomId(1),
                same_truth: !flip_mid,
            },
        },
        PremiseNode {
            id: DagNodeId(5),
            depends_on: vec![DagNodeId(4), DagNodeId(2)],
            logical_step: 5,
            presentation_order_key: 50,
            role: PremiseRole::Essential,
            dimension_exp: 0,
            rule: PremiseRule::HornImplication {
                antecedents: vec![(PropAtomId(1), mid_truth)],
                consequent: (PropAtomId(2), final_truth),
            },
        },
        PremiseNode {
            id: DagNodeId(6),
            depends_on: vec![DagNodeId(4), DagNodeId(2)],
            logical_step: 6,
            presentation_order_key: 60,
            role: PremiseRole::Essential,
            dimension_exp: 0,
            rule: PremiseRule::HornImplication {
                antecedents: vec![(PropAtomId(1), !mid_truth)],
                consequent: (PropAtomId(2), !final_truth),
            },
        },
    ];
    (
        entities,
        nodes,
        None,
        ReductionQuery::AtomTruth {
            atom: PropAtomId(2),
        },
    )
}

pub(super) fn build_exact_rational_dag(
    tape: &mut ChoiceTape,
) -> (
    Vec<EntityAtom>,
    Vec<PremiseNode>,
    Option<DualMethodWitness>,
    ReductionQuery,
) {
    let entities = draw_distinct_entities(tape, EntityRole::MetricBearer, 3, "world/rat_ent");
    let v1 = tape.choose_range(ShrinkStage::Leaf, "world/leaf/rat_v1", 4, 85);
    let v2_raw = tape.choose_range(ShrinkStage::Leaf, "world/leaf/rat_v2", 3, 59);
    let v2 = if v2_raw >= v1 { v2_raw + 1 } else { v2_raw };
    let quadratic = tape.choose_bool(ShrinkStage::Leaf, "world/leaf/rat_quadratic");
    let include_dual = tape.choose_bool(ShrinkStage::Container, "world/container/rat_dual_method");

    let r1 = RationalValue::from_int(v1);
    let r2 = RationalValue::from_int(v2);
    let (op, out_exp, primary_res) = if quadratic {
        (
            ArithOp::Mul,
            2i8,
            r1.checked_mul(r2).unwrap_or(RationalValue::from_int(0)),
        )
    } else {
        (
            ArithOp::Add,
            1i8,
            r1.checked_add(r2).unwrap_or(RationalValue::from_int(0)),
        )
    };

    let mut nodes = vec![
        PremiseNode {
            id: DagNodeId(0),
            depends_on: Vec::new(),
            logical_step: 0,
            presentation_order_key: 0,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::RationalLeaf {
                entity: entities[0].id,
                attribute: AttributeTag::Count,
                value: r1,
                notation: NumberNotation::Integer,
                unit: QuantityUnit::Items,
            },
        },
        PremiseNode {
            id: DagNodeId(1),
            depends_on: Vec::new(),
            logical_step: 1,
            presentation_order_key: 10,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::RationalLeaf {
                entity: entities[1].id,
                attribute: AttributeTag::Count,
                value: r2,
                notation: NumberNotation::Integer,
                unit: QuantityUnit::Items,
            },
        },
        PremiseNode {
            id: DagNodeId(2),
            depends_on: vec![DagNodeId(0), DagNodeId(1)],
            logical_step: 2,
            presentation_order_key: 20,
            role: PremiseRole::Essential,
            dimension_exp: out_exp,
            rule: PremiseRule::RationalBinaryOp {
                op,
                left: DagNodeId(0),
                right: DagNodeId(1),
                owner: Some(entities[2].id),
                attribute: AttributeTag::Capacity,
                notation: NumberNotation::Integer,
                unit: QuantityUnit::Items,
            },
        },
    ];

    let dual_method = if include_dual && !quadratic {
        // Secondary method computes (r2 + r1) via commuted node 3 and asserts equality.
        nodes.push(PremiseNode {
            id: DagNodeId(3),
            depends_on: vec![DagNodeId(0), DagNodeId(1)],
            logical_step: 3,
            presentation_order_key: 30,
            role: PremiseRole::Redundant,
            dimension_exp: out_exp,
            rule: PremiseRule::RationalBinaryOp {
                op: ArithOp::Add,
                left: DagNodeId(1),
                right: DagNodeId(0),
                owner: None,
                attribute: AttributeTag::Capacity,
                notation: NumberNotation::Integer,
                unit: QuantityUnit::Items,
            },
        });
        let sem = SemanticValue::Rational {
            value: primary_res,
            notation: NumberNotation::Integer,
            unit: QuantityUnit::Items,
        };
        Some(DualMethodWitness {
            primary_cone_nodes: vec![DagNodeId(0), DagNodeId(1), DagNodeId(2)],
            secondary_cone_nodes: vec![DagNodeId(0), DagNodeId(1), DagNodeId(3)],
            methods_agree: true,
            primary_value: sem.clone(),
            secondary_value: sem,
        })
    } else {
        None
    };

    (
        entities,
        nodes,
        dual_method,
        ReductionQuery::EvaluateNode {
            target: DagNodeId(2),
        },
    )
}
