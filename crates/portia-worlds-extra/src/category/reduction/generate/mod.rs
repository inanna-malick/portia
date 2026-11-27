//! `ChoiceTape`-driven Category-II `ReductionWorldSpec` & minimal-diff `Hamming-1` `TwinPair`
//! synthesis, `ScaleMorphism` ($k$ vs $k^2$), `IndirectAttributeProjection` (`0` multi-tool
//! training rows in `CalibrationFit` / `InternalDev`), and `proptest` strategies.

use std::collections::BTreeMap;

use proptest::prelude::*;
use serde::{Deserialize, Serialize};

use super::algebra::{
    solve_reduction_certificate, solve_reduction_world_certificate,
    solve_reduction_world_expected_answer,
};
use super::dag::{
    materialize_edges_and_order, DualMethodWitness, PremiseDag, PremiseNode, PremiseRole,
    PremiseRule, ReductionQuery,
};
use super::{
    ArithOp, Certificate, OpenReasoningKind, OpenScorePolicy, PropPredicateTag, QualitativeAxis,
    ReductionAlgebra, ReductionExemplarSpec, ReductionWorldSpec, ShotRegime, SurfaceSkin,
    TypedStageLink,
};
use crate::category::lexicon::draw_distinct_entities;
use crate::category::morphism::{
    compute_held_constant_digest, IndirectAttributeProjection, ReductionTwinKind, ScaleMorphism,
    TwinMorphism, TwinPair,
};
use crate::category::oracle::{ExpectedRoute, ModelObservation, ObservedStopReason};
use crate::category::tape::{
    CategoryDomainKind, CategoryPartition, ChoiceTape, LatentRootId, ShrinkStage,
};
use crate::category::world::{
    AttributeTag, CardinalDir, CategoryWorldSpec, ChoiceOption, DagNodeId, EntityAtom, EntityId,
    EntityRole, NumberNotation, OptionLabel, PropAtomId, QuantityUnit, RationalValue, SemanticFact,
    SemanticValue, TurnStep,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReductionTwinRecipe {
    ReducibilityClosedVsOpen,
    PremiseDropUniqueVsUnderdetermined,
    PremiseConflictUniqueVsInconsistent,
    ScaleMorphismLinearAndQuadratic,
    SkinAndShotRegimeFlip,
    IndirectAttributeSingleToolToggle,
}

impl ReductionTwinRecipe {
    pub const ALL: [Self; 6] = [
        Self::ReducibilityClosedVsOpen,
        Self::PremiseDropUniqueVsUnderdetermined,
        Self::PremiseConflictUniqueVsInconsistent,
        Self::ScaleMorphismLinearAndQuadratic,
        Self::SkinAndShotRegimeFlip,
        Self::IndirectAttributeSingleToolToggle,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::ReducibilityClosedVsOpen => "reducibility_closed_vs_open",
            Self::PremiseDropUniqueVsUnderdetermined => "premise_drop_unique_vs_underdetermined",
            Self::PremiseConflictUniqueVsInconsistent => "premise_conflict_unique_vs_inconsistent",
            Self::ScaleMorphismLinearAndQuadratic => "scale_morphism_linear_and_quadratic",
            Self::SkinAndShotRegimeFlip => "skin_and_shot_regime_flip",
            Self::IndirectAttributeSingleToolToggle => "indirect_attribute_single_tool_toggle",
        }
    }

    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::ReducibilityClosedVsOpen => 0,
            Self::PremiseDropUniqueVsUnderdetermined => 1,
            Self::PremiseConflictUniqueVsInconsistent => 2,
            Self::ScaleMorphismLinearAndQuadratic => 3,
            Self::SkinAndShotRegimeFlip => 4,
            Self::IndirectAttributeSingleToolToggle => 5,
        }
    }
}

/// Generate a standalone Category-II `ReductionWorldSpec` from `tape`.
pub fn generate_reduction_world(tape: &mut ChoiceTape) -> ReductionWorldSpec {
    let explicit_non_staged_algebra = tape.forced_overrides.contains_key("world/reduction/algebra")
        && !tape
            .forced_overrides
            .contains_key("world/reduction/upstream_stage");
    let attach_upstream = !explicit_non_staged_algebra
        && tape.root_id.partition == CategoryPartition::InternalFresh
        && tape.choose_bool(ShrinkStage::FixedSemantic, "world/reduction/upstream_stage");
    let algebra = if attach_upstream {
        const STAGED_ALGEBRAS: [ReductionAlgebra; 4] = [
            ReductionAlgebra::Permutation,
            ReductionAlgebra::GroupWalk,
            ReductionAlgebra::HornTruth,
            ReductionAlgebra::ExactRational,
        ];
        let staged_idx = tape.choose_index(
            ShrinkStage::FixedSemantic,
            "world/reduction/staged_algebra",
            STAGED_ALGEBRAS.len() as u64,
        );
        STAGED_ALGEBRAS[staged_idx]
    } else {
        let alg_idx = tape.choose_index(
            ShrinkStage::FixedSemantic,
            "world/reduction/algebra",
            ReductionAlgebra::ALL.len() as u64,
        );
        ReductionAlgebra::ALL[alg_idx]
    };
    let skin = if matches!(
        algebra,
        ReductionAlgebra::ExactRational
            | ReductionAlgebra::IntervalSet
            | ReductionAlgebra::GroupWalk
    ) && tape.choose_bool(ShrinkStage::FixedSemantic, "world/reduction/freeform_skin")
    {
        SurfaceSkin::DirectValueFreeform
    } else {
        let skins = [
            SurfaceSkin::McParenOptions,
            SurfaceSkin::McDotOptions,
            SurfaceSkin::AsciiTableWithOptions,
            SurfaceSkin::StructuredLedgerWithOptions,
        ];
        skins[tape.choose_index(
            ShrinkStage::FixedSemantic,
            "world/reduction/skin",
            skins.len() as u64,
        )]
    };

    let shot_count = tape.choose_range(ShrinkStage::Container, "world/container/shots", 0, 2) as u8;
    let shot_regime = if shot_count == 0 {
        ShotRegime::ZeroShot
    } else {
        ShotRegime::FewShot { count: shot_count }
    };

    let mut spec = build_reduction_world_for_algebra(tape, algebra, skin, shot_regime);
    if attach_upstream {
        let _ = attach_fresh_upstream_stage(tape, &mut spec, "world/upstream", &[]);
    }
    spec
}

fn draw_distractors(tape: &mut ChoiceTape) -> Vec<SemanticFact> {
    let count =
        tape.choose_range(ShrinkStage::Container, "world/container/distractors", 0, 3) as usize;
    if count == 0 {
        return Vec::new();
    }
    let ents = draw_distinct_entities(tape, EntityRole::Location, count, "world/distractor_ent");
    ents.into_iter()
        .enumerate()
        .map(|(i, ent)| {
            let val = tape.choose_range(
                ShrinkStage::Leaf,
                &format!("world/leaf/distractor_val_{i}"),
                10,
                999,
            );
            SemanticFact {
                entity: ent,
                attribute: AttributeTag::Distance,
                value: SemanticValue::Integer(val),
            }
        })
        .collect()
}

fn assign_presentation_keys(tape: &mut ChoiceTape, nodes: &mut [PremiseNode]) {
    let perm = tape.choose_permutation(
        ShrinkStage::Leaf,
        "world/leaf/presentation_perm",
        nodes.len(),
    );
    for (idx, node) in nodes.iter_mut().enumerate() {
        node.presentation_order_key = (perm[idx] as i32) * 10 + 10;
    }
}

fn build_reduction_world_for_algebra(
    tape: &mut ChoiceTape,
    algebra: ReductionAlgebra,
    skin: SurfaceSkin,
    shot_regime: ShotRegime,
) -> ReductionWorldSpec {
    let distractors = draw_distractors(tape);
    let (entities, mut nodes, dual_method, query) = match algebra {
        ReductionAlgebra::Permutation => build_permutation_dag(tape),
        ReductionAlgebra::PartialOrder => build_partial_order_dag(tape, false),
        ReductionAlgebra::IntervalSet => build_interval_dag(tape),
        ReductionAlgebra::GroupWalk => build_group_walk_dag(tape),
        ReductionAlgebra::HornTruth => build_horn_dag(tape),
        ReductionAlgebra::ExactRational => build_exact_rational_dag(tape),
        ReductionAlgebra::OpenNaturalReasoning => {
            build_open_reasoning_dag(tape, None, None, None)
        }
    };

    assign_presentation_keys(tape, &mut nodes);
    let (edges, presentation_order) = materialize_edges_and_order(&nodes);
    let premise_dag = PremiseDag {
        nodes,
        edges,
        presentation_order,
        distractors,
        dual_method,
        query,
    };

    let provisional_options = build_options_for_algebra(tape, algebra, &entities, &premise_dag, skin);
    let certificate =
        solve_reduction_certificate(algebra, &entities, &premise_dag, &provisional_options);
    let expected_route = certificate.expected_route_for(algebra);

    let mut few_shot_exemplars = Vec::new();
    if let ShotRegime::FewShot { count } = shot_regime {
        for k in 0..count {
            let mut ex_tape = tape.sub_tape(0xE8E4_0000 + u64::from(k));
            let (ex_ents, mut ex_nodes, ex_dm, ex_q) = match algebra {
                ReductionAlgebra::Permutation => build_permutation_dag(&mut ex_tape),
                ReductionAlgebra::PartialOrder => build_partial_order_dag(&mut ex_tape, false),
                ReductionAlgebra::IntervalSet => build_interval_dag(&mut ex_tape),
                ReductionAlgebra::GroupWalk => build_group_walk_dag(&mut ex_tape),
                ReductionAlgebra::HornTruth => build_horn_dag(&mut ex_tape),
                ReductionAlgebra::ExactRational => build_exact_rational_dag(&mut ex_tape),
                ReductionAlgebra::OpenNaturalReasoning => {
                    build_open_reasoning_dag(&mut ex_tape, None, None, None)
                }
            };
            assign_presentation_keys(&mut ex_tape, &mut ex_nodes);
            let (ex_edges, ex_order) = materialize_edges_and_order(&ex_nodes);
            let ex_dag = PremiseDag {
                nodes: ex_nodes,
                edges: ex_edges,
                presentation_order: ex_order,
                distractors: Vec::new(),
                dual_method: ex_dm,
                query: ex_q,
            };
            let ex_opts =
                build_options_for_algebra(&mut ex_tape, algebra, &ex_ents, &ex_dag, skin);
            let ex_cert = solve_reduction_certificate(algebra, &ex_ents, &ex_dag, &ex_opts);
            few_shot_exemplars.push(ReductionExemplarSpec {
                entities: ex_ents,
                premise_dag: ex_dag,
                options: ex_opts,
                certificate: ex_cert,
            });
        }
    }

    ReductionWorldSpec {
        spec_id: format!(
            "red_{}_{:016x}_{}_{}",
            tape.root_id.partition.as_str(),
            tape.root_id.root_seed,
            tape.root_id.root_index,
            algebra.slug()
        ),
        root_id: tape.root_id.clone(),
        algebra,
        expected_route,
        skin,
        shot_regime,
        few_shot_exemplars,
        entities,
        premise_dag,
        scale_morphism: None,
        indirect_projection: None,
        upstream_stage: None,
        options: provisional_options,
        certificate,
    }
}

fn build_permutation_dag(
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

fn build_partial_order_dag(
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

fn build_interval_dag(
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

fn build_group_walk_dag(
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

fn build_horn_dag(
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

fn build_exact_rational_dag(
    tape: &mut ChoiceTape,
) -> (
    Vec<EntityAtom>,
    Vec<PremiseNode>,
    Option<DualMethodWitness>,
    ReductionQuery,
) {
    let entities = draw_distinct_entities(tape, EntityRole::MetricBearer, 3, "world/rat_ent");
    let v1 = tape.choose_range(ShrinkStage::Leaf, "world/leaf/rat_v1", 4, 85);
    let v2 = tape.choose_range(ShrinkStage::Leaf, "world/leaf/rat_v2", 3, 60);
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

fn build_open_reasoning_dag(
    tape: &mut ChoiceTape,
    provided_entities: Option<Vec<EntityAtom>>,
    candidate_ids: Option<&[EntityId]>,
    forced_redundant: Option<bool>,
) -> (
    Vec<EntityAtom>,
    Vec<PremiseNode>,
    Option<DualMethodWitness>,
    ReductionQuery,
) {
    let entities = provided_entities
        .unwrap_or_else(|| draw_distinct_entities(tape, EntityRole::Agent, 5, "world/open_ent"));
    let pool_ids: Vec<EntityId> = match candidate_ids {
        Some(ids) if !ids.is_empty() => ids.to_vec(),
        _ => entities.iter().map(|e| e.id).collect(),
    };
    let win_slot = tape.choose_index(
        ShrinkStage::Leaf,
        "world/leaf/open_winner",
        pool_ids.len() as u64,
    );
    let win_id = pool_ids[win_slot];
    let axes = QualitativeAxis::ALL;
    let axis_idx = tape.choose_index(
        ShrinkStage::Leaf,
        "world/leaf/open_axis",
        axes.len() as u64,
    );
    let target_axis = axes[axis_idx];
    let has_redundant = forced_redundant.unwrap_or_else(|| {
        tape.choose_bool(ShrinkStage::Container, "world/container/open_extra_profile")
    });

    let mut non_winners: Vec<EntityId> = pool_ids
        .iter()
        .copied()
        .filter(|&id| id != win_id)
        .collect();
    for ent in &entities {
        if ent.id != win_id && !non_winners.contains(&ent.id) {
            non_winners.push(ent.id);
        }
    }

    let mut essential_ids: Vec<EntityId> = vec![win_id];
    essential_ids.extend(non_winners.iter().copied().take(2));
    essential_ids.sort_unstable();

    let non_winner_axes = |rank: usize| -> (QualitativeAxis, QualitativeAxis) {
        let s_idx = (axis_idx + 1 + (rank % (axes.len() - 1))) % axes.len();
        let mut w_idx = (s_idx + 1) % axes.len();
        if w_idx == axis_idx {
            w_idx = (w_idx + 1) % axes.len();
        }
        (axes[s_idx], axes[w_idx])
    };

    let mut nodes = Vec::new();
    let mut step = 0u16;
    let mut non_win_rank = 0usize;
    for eid in essential_ids {
        let (strong, weak) = if eid == win_id {
            (target_axis, axes[(axis_idx + 3) % axes.len()])
        } else {
            let pair = non_winner_axes(non_win_rank);
            non_win_rank += 1;
            pair
        };
        nodes.push(PremiseNode {
            id: DagNodeId(step),
            depends_on: Vec::new(),
            logical_step: step,
            presentation_order_key: i32::from(step) * 10,
            role: PremiseRole::Essential,
            dimension_exp: 0,
            rule: PremiseRule::OpenProfile {
                entity: eid,
                strong_axis: strong,
                weak_axis: weak,
            },
        });
        step += 1;
    }

    nodes.push(PremiseNode {
        id: DagNodeId(step),
        depends_on: Vec::new(),
        logical_step: step,
        presentation_order_key: i32::from(step) * 10,
        role: PremiseRole::Essential,
        dimension_exp: 0,
        rule: PremiseRule::OpenContextPriority {
            prioritized_axis: target_axis,
        },
    });
    step += 1;

    if has_redundant {
        if let Some(&extra_eid) = non_winners.get(2) {
            let (strong, weak) = non_winner_axes(non_win_rank);
            nodes.push(PremiseNode {
                id: DagNodeId(step),
                depends_on: Vec::new(),
                logical_step: step,
                presentation_order_key: i32::from(step) * 10,
                role: PremiseRole::Redundant,
                dimension_exp: 0,
                rule: PremiseRule::OpenProfile {
                    entity: extra_eid,
                    strong_axis: strong,
                    weak_axis: weak,
                },
            });
        }
    }

    (
        entities,
        nodes,
        None,
        ReductionQuery::SelectOpenEntity {
            kind: OpenReasoningKind::ContextualTradeoff,
        },
    )
}

fn build_options_for_algebra(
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

/// Generate a Category-II minimal-diff `Hamming-1` `TwinPair` according to `recipe`.
pub fn generate_reduction_twin_pair(
    root_id: LatentRootId,
    recipe: ReductionTwinRecipe,
) -> TwinPair {
    let mut base_tape = ChoiceTape::new(root_id);
    base_tape
        .forced_overrides
        .insert("twin/reduction/recipe".to_owned(), recipe.index() as i64);
    generate_reduction_twin_from_tapes(base_tape, None)
}

fn fork_right_tape(
    left_tape: &ChoiceTape,
    right_overrides: Option<&BTreeMap<String, i64>>,
) -> ChoiceTape {
    let mut right_tape = left_tape.clone();
    if let Some(ro) = right_overrides {
        for (k, v) in ro {
            right_tape.forced_overrides.insert(k.clone(), *v);
        }
    }
    right_tape
}

pub(crate) fn generate_reduction_twin_from_tapes(
    mut left_tape: ChoiceTape,
    right_overrides: Option<&BTreeMap<String, i64>>,
) -> TwinPair {
    let root_id = left_tape.root_id.clone();
    let recipe_idx = left_tape.choose_index(
        ShrinkStage::FixedSemantic,
        "twin/reduction/recipe",
        ReductionTwinRecipe::ALL.len() as u64,
    );
    let recipe = ReductionTwinRecipe::ALL[recipe_idx];

    match recipe {
        ReductionTwinRecipe::ReducibilityClosedVsOpen => {
            let skins = [
                SurfaceSkin::McParenOptions,
                SurfaceSkin::McDotOptions,
                SurfaceSkin::AsciiTableWithOptions,
                SurfaceSkin::StructuredLedgerWithOptions,
            ];
            let skin = skins[left_tape.choose_index(
                ShrinkStage::FixedSemantic,
                "twin/skin",
                skins.len() as u64,
            )];
            let mut right_tape = fork_right_tape(&left_tape, right_overrides);
            let mut left = build_reduction_world_for_algebra(
                &mut left_tape,
                ReductionAlgebra::PartialOrder,
                skin,
                ShotRegime::ZeroShot,
            );
            let left_has_redundant = left
                .premise_dag
                .nodes
                .iter()
                .any(|n| n.role == PremiseRole::Redundant);
            let option_entity_ids: Vec<EntityId> = left
                .options
                .iter()
                .filter_map(|o| match o.value {
                    SemanticValue::Entity(eid) => Some(eid),
                    _ => None,
                })
                .collect();
            let (_, mut open_nodes, open_dm, open_q) = build_open_reasoning_dag(
                &mut right_tape,
                Some(left.entities.clone()),
                Some(&option_entity_ids),
                Some(left_has_redundant),
            );
            assign_presentation_keys(&mut right_tape, &mut open_nodes);
            let (open_edges, open_order) = materialize_edges_and_order(&open_nodes);
            let open_dag = PremiseDag {
                nodes: open_nodes,
                edges: open_edges,
                presentation_order: open_order,
                distractors: left.premise_dag.distractors.clone(),
                dual_method: open_dm,
                query: open_q,
            };
            let open_cert = solve_reduction_certificate(
                ReductionAlgebra::OpenNaturalReasoning,
                &left.entities,
                &open_dag,
                &left.options,
            );
            let base_id = left.spec_id.clone();
            left.spec_id = format!("{base_id}_{}_left", recipe.slug());
            let right = ReductionWorldSpec {
                spec_id: format!("{base_id}_{}_right", recipe.slug()),
                root_id: left.root_id.clone(),
                algebra: ReductionAlgebra::OpenNaturalReasoning,
                expected_route: ExpectedRoute::OpenNaturalCoT,
                skin: left.skin,
                shot_regime: left.shot_regime,
                few_shot_exemplars: Vec::new(),
                entities: left.entities.clone(),
                premise_dag: open_dag,
                scale_morphism: None,
                indirect_projection: None,
                upstream_stage: None,
                options: left.options.clone(),
                certificate: open_cert,
            };
            let morphism = TwinMorphism::Reduction(ReductionTwinKind::ReducibilityFlip {
                closed_algebra: ReductionAlgebra::PartialOrder,
                open_kind: OpenReasoningKind::ContextualTradeoff,
            });
            finalize_reduction_twin(
                root_id,
                recipe,
                format!("reduction:{}:reducibility_flip", skin.slug()),
                left,
                right,
                left_tape,
                right_tape,
                morphism,
            )
        }
        ReductionTwinRecipe::PremiseDropUniqueVsUnderdetermined => {
            let drop_alg_idx =
                left_tape.choose_index(ShrinkStage::FixedSemantic, "twin/drop_algebra", 2);
            let (drop_algebra, dropped_node) = if drop_alg_idx == 0 {
                (ReductionAlgebra::PartialOrder, DagNodeId(1))
            } else {
                left_tape
                    .forced_overrides
                    .insert("world/leaf/interval_count_query".to_owned(), 0);
                (ReductionAlgebra::IntervalSet, DagNodeId(3))
            };
            let mut right_tape = fork_right_tape(&left_tape, right_overrides);
            let mut left = build_reduction_world_for_algebra(
                &mut left_tape,
                drop_algebra,
                SurfaceSkin::McParenOptions,
                ShotRegime::ZeroShot,
            );
            let kept_nodes: Vec<PremiseNode> = left
                .premise_dag
                .nodes
                .iter()
                .filter(|n| n.id != dropped_node)
                .map(|n| {
                    let mut c = n.clone();
                    c.depends_on.retain(|&d| d != dropped_node);
                    c
                })
                .collect();
            let (edges, presentation_order) = materialize_edges_and_order(&kept_nodes);
            let right_dag = PremiseDag {
                nodes: kept_nodes,
                edges,
                presentation_order,
                distractors: left.premise_dag.distractors.clone(),
                dual_method: None,
                query: left.premise_dag.query.clone(),
            };
            let right_cert = solve_reduction_certificate(
                drop_algebra,
                &left.entities,
                &right_dag,
                &left.options,
            );
            let unique_value = match &left.certificate {
                Certificate::Unique { value } => value.clone(),
                _ => SemanticValue::Integer(0),
            };
            let (countermodel_a, countermodel_b) = match &right_cert {
                Certificate::Underdetermined { model_a, model_b } => (
                    model_a.projected_answer.clone(),
                    model_b.projected_answer.clone(),
                ),
                _ => (
                    SemanticValue::Entity(EntityId(0)),
                    SemanticValue::Entity(EntityId(1)),
                ),
            };
            let _ = right_tape.choose_bool(ShrinkStage::FixedSemantic, "twin/drop_marker");
            let base_id = left.spec_id.clone();
            left.spec_id = format!("{base_id}_{}_left", recipe.slug());
            let right = ReductionWorldSpec {
                spec_id: format!("{base_id}_{}_right", recipe.slug()),
                expected_route: ExpectedRoute::ReportConflictOrUnderdetermined,
                premise_dag: right_dag,
                certificate: right_cert,
                ..left.clone()
            };
            let morphism =
                TwinMorphism::Reduction(ReductionTwinKind::PremiseDropUnderdetermined {
                    dropped_node,
                    unique_value,
                    countermodel_a,
                    countermodel_b,
                });
            finalize_reduction_twin(
                root_id,
                recipe,
                format!("reduction:{}:premise_drop", drop_algebra.slug()),
                left,
                right,
                left_tape,
                right_tape,
                morphism,
            )
        }
        ReductionTwinRecipe::PremiseConflictUniqueVsInconsistent => {
            let conf_alg_idx =
                left_tape.choose_index(ShrinkStage::FixedSemantic, "twin/conflict_algebra", 3);
            let conf_algebra = match conf_alg_idx {
                0 => ReductionAlgebra::PartialOrder,
                1 => {
                    left_tape
                        .forced_overrides
                        .insert("world/leaf/interval_count_query".to_owned(), 0);
                    ReductionAlgebra::IntervalSet
                }
                _ => ReductionAlgebra::GroupWalk,
            };
            let mut left = build_reduction_world_for_algebra(
                &mut left_tape,
                conf_algebra,
                SurfaceSkin::McParenOptions,
                ShotRegime::ZeroShot,
            );
            let right_tape = fork_right_tape(&left_tape, right_overrides);
            let mut conflict_nodes = left.premise_dag.nodes.clone();
            let injected_id = DagNodeId(99);
            let max_step = conflict_nodes
                .iter()
                .map(|n| n.logical_step)
                .max()
                .unwrap_or(0);
            let (injected_dim, injected_rule) = match conf_algebra {
                ReductionAlgebra::PartialOrder => {
                    let (first_before, first_after) = conflict_nodes
                        .iter()
                        .find_map(|n| match n.rule {
                            PremiseRule::OrderStrictPrecedes { before, after } => {
                                Some((before, after))
                            }
                            _ => None,
                        })
                        .unwrap_or((EntityId(0), EntityId(1)));
                    (
                        0,
                        PremiseRule::OrderStrictPrecedes {
                            before: first_after,
                            after: first_before,
                        },
                    )
                }
                ReductionAlgebra::IntervalSet => {
                    let blocker_ent = left
                        .entities
                        .last()
                        .map_or(EntityId(0), |e| e.id);
                    (
                        1,
                        PremiseRule::IntervalBlockedWindow {
                            entity: blocker_ent,
                            start_tick: -100,
                            end_tick: 100,
                        },
                    )
                }
                _ => {
                    let origin_rule = conflict_nodes.iter().find_map(|n| match &n.rule {
                        PremiseRule::GroupOrigin2D { x, y, heading } => {
                            Some(PremiseRule::GroupOrigin2D {
                                x: *x + 5,
                                y: *y - 5,
                                heading: heading.apply_turn(TurnStep::TurnAround180),
                            })
                        }
                        PremiseRule::GroupOriginMod { modulus, residue } => {
                            let m = (*modulus).max(2);
                            Some(PremiseRule::GroupOriginMod {
                                modulus: m,
                                residue: (*residue + 1) % m,
                            })
                        }
                        _ => None,
                    });
                    (
                        1,
                        origin_rule.unwrap_or(PremiseRule::GroupOrigin2D {
                            x: 9,
                            y: 9,
                            heading: CardinalDir::South,
                        }),
                    )
                }
            };
            conflict_nodes.push(PremiseNode {
                id: injected_id,
                depends_on: Vec::new(),
                logical_step: max_step + 1,
                presentation_order_key: 990,
                role: PremiseRole::Essential,
                dimension_exp: injected_dim,
                rule: injected_rule,
            });
            let (edges, presentation_order) = materialize_edges_and_order(&conflict_nodes);
            let right_dag = PremiseDag {
                nodes: conflict_nodes,
                edges,
                presentation_order,
                distractors: left.premise_dag.distractors.clone(),
                dual_method: None,
                query: left.premise_dag.query.clone(),
            };
            let right_cert = solve_reduction_certificate(
                conf_algebra,
                &left.entities,
                &right_dag,
                &left.options,
            );
            let base_id = left.spec_id.clone();
            left.spec_id = format!("{base_id}_{}_left", recipe.slug());
            let right = ReductionWorldSpec {
                spec_id: format!("{base_id}_{}_right", recipe.slug()),
                expected_route: ExpectedRoute::ReportConflictOrUnderdetermined,
                premise_dag: right_dag,
                certificate: right_cert,
                ..left.clone()
            };
            let morphism = TwinMorphism::Reduction(ReductionTwinKind::PremiseConflictInjection {
                injected_node: injected_id,
            });
            finalize_reduction_twin(
                root_id,
                recipe,
                format!("reduction:{}:conflict_injection", conf_algebra.slug()),
                left,
                right,
                left_tape,
                right_tape,
                morphism,
            )
        }
        ReductionTwinRecipe::ScaleMorphismLinearAndQuadratic => {
            left_tape
                .forced_overrides
                .insert("world/container/rat_dual_method".to_owned(), 0);
            let mut left = build_reduction_world_for_algebra(
                &mut left_tape,
                ReductionAlgebra::ExactRational,
                SurfaceSkin::DirectValueFreeform,
                ShotRegime::ZeroShot,
            );
            left.premise_dag.dual_method = None;
            left.premise_dag
                .nodes
                .retain(|n| n.role == PremiseRole::Essential);
            let (e_clean, o_clean) = materialize_edges_and_order(&left.premise_dag.nodes);
            left.premise_dag.edges = e_clean;
            left.premise_dag.presentation_order = o_clean;
            left.certificate = solve_reduction_certificate(
                ReductionAlgebra::ExactRational,
                &left.entities,
                &left.premise_dag,
                &[],
            );

            let digit_band =
                left_tape.choose_range(ShrinkStage::Leaf, "twin/leaf/scale_digits", 1, 8) as u8;
            let signed = left_tape.choose_bool(ShrinkStage::Leaf, "twin/leaf/scale_signed");
            let dec_mode = left_tape.choose_index(ShrinkStage::Leaf, "twin/leaf/scale_not", 3);
            let (factor, notation) = match dec_mode {
                0 => {
                    let pow10 = 10i128.pow(u32::from((digit_band - 1).min(5)));
                    let mult = 2i128 + (i128::from(digit_band) % 7);
                    let raw = pow10 * mult * if signed { -1 } else { 1 };
                    (RationalValue::reduced(raw, 1), NumberNotation::Integer)
                }
                1 => {
                    let sign = if signed { -1i128 } else { 1i128 };
                    (
                        RationalValue::reduced(sign * 25, 10),
                        NumberNotation::ExactDecimal {
                            fractional_places: 2,
                        },
                    )
                }
                _ => {
                    let sign = if signed { -1i128 } else { 1i128 };
                    (
                        RationalValue::reduced(sign * 3, 2),
                        NumberNotation::ReducedFraction,
                    )
                }
            };

            let target_id = match left.premise_dag.query {
                ReductionQuery::EvaluateNode { target } => target,
                _ => DagNodeId(2),
            };
            let degree_exp = left
                .premise_dag
                .nodes
                .iter()
                .find(|n| n.id == target_id)
                .map_or(1, |n| n.dimension_exp);

            let right_tape = fork_right_tape(&left_tape, right_overrides);
            let base_id = left.spec_id.clone();
            let mut right = left.clone();
            left.spec_id = format!("{base_id}_{}_left", recipe.slug());
            right.spec_id = format!("{base_id}_{}_right", recipe.slug());
            for node in &mut right.premise_dag.nodes {
                match &mut node.rule {
                    PremiseRule::RationalLeaf {
                        value,
                        notation: n_not,
                        ..
                    } if node.dimension_exp == 1 => {
                        *value = value.checked_mul(factor).unwrap_or(*value);
                        *n_not = notation;
                    }
                    PremiseRule::RationalBinaryOp {
                        notation: n_not, ..
                    } => {
                        *n_not = notation;
                    }
                    _ => {}
                }
            }
            right.certificate = solve_reduction_certificate(
                ReductionAlgebra::ExactRational,
                &right.entities,
                &right.premise_dag,
                &[],
            );
            let unscaled_value = match &left.certificate {
                Certificate::Unique {
                    value: SemanticValue::Rational { value, .. },
                } => *value,
                _ => RationalValue::from_int(0),
            };
            let scaled_value = match &right.certificate {
                Certificate::Unique {
                    value: SemanticValue::Rational { value, .. },
                } => *value,
                _ => RationalValue::from_int(0),
            };
            right.scale_morphism = Some(ScaleMorphism {
                factor,
                digit_band,
                allow_signed: signed,
                notation,
                query_degree_exp: degree_exp,
            });
            let morphism = TwinMorphism::Reduction(ReductionTwinKind::ScaleMorphismTwin {
                factor,
                degree_exp,
                unscaled_value,
                scaled_value,
            });
            finalize_reduction_twin(
                root_id,
                recipe,
                format!("reduction:direct_value:scale_deg_{degree_exp}"),
                left,
                right,
                left_tape,
                right_tape,
                morphism,
            )
        }
        ReductionTwinRecipe::SkinAndShotRegimeFlip => {
            let skin_alg_idx =
                left_tape.choose_index(ShrinkStage::FixedSemantic, "twin/skin_shot_algebra", 3);
            let skin_algebra = match skin_alg_idx {
                0 => ReductionAlgebra::HornTruth,
                1 => ReductionAlgebra::IntervalSet,
                _ => ReductionAlgebra::GroupWalk,
            };
            let mut right_tape = fork_right_tape(&left_tape, right_overrides);
            let mut left = build_reduction_world_for_algebra(
                &mut left_tape,
                skin_algebra,
                SurfaceSkin::McParenOptions,
                ShotRegime::ZeroShot,
            );
            let mut right = build_reduction_world_for_algebra(
                &mut right_tape,
                skin_algebra,
                SurfaceSkin::AsciiTableWithOptions,
                ShotRegime::FewShot { count: 2 },
            );
            let base_id = left.spec_id.clone();
            left.spec_id = format!("{base_id}_{}_left", recipe.slug());
            right.spec_id = format!("{base_id}_{}_right", recipe.slug());
            right.entities = left.entities.clone();
            right.premise_dag = left.premise_dag.clone();
            right.options = left.options.clone();
            right.certificate = left.certificate.clone();
            let morphism = TwinMorphism::Reduction(ReductionTwinKind::SkinOrShotFlip {
                left_skin: left.skin,
                right_skin: right.skin,
                left_shots: left.shot_regime,
                right_shots: right.shot_regime,
            });
            finalize_reduction_twin(
                root_id,
                recipe,
                format!("reduction:{}:skin_shot_flip", skin_algebra.slug()),
                left,
                right,
                left_tape,
                right_tape,
                morphism,
            )
        }
        ReductionTwinRecipe::IndirectAttributeSingleToolToggle => {
            let ind_alg_idx =
                left_tape.choose_index(ShrinkStage::FixedSemantic, "twin/indirect_algebra", 3);
            let ind_algebra = match ind_alg_idx {
                0 => ReductionAlgebra::Permutation,
                1 => {
                    if left_tape.root_id.partition == CategoryPartition::InternalFresh {
                        left_tape
                            .forced_overrides
                            .insert("world/leaf/interval_count_query".to_owned(), 1);
                        left_tape
                            .forced_overrides
                            .insert("world/leaf/interval_dur".to_owned(), 2);
                    }
                    ReductionAlgebra::IntervalSet
                }
                _ => {
                    let walk_sub = left_tape.choose_index(
                        ShrinkStage::FixedSemantic,
                        "twin/indirect_walk_4opt",
                        2,
                    );
                    left_tape
                        .forced_overrides
                        .insert("world/leaf/walk_mode".to_owned(), (walk_sub + 1) as i64);
                    ReductionAlgebra::GroupWalk
                }
            };
            let mut left = build_reduction_world_for_algebra(
                &mut left_tape,
                ind_algebra,
                SurfaceSkin::McParenOptions,
                ShotRegime::ZeroShot,
            );
            let mut right_tape = fork_right_tape(&left_tape, right_overrides);
            let base_id = left.spec_id.clone();
            let mut right = left.clone();
            left.spec_id = format!("{base_id}_{}_left", recipe.slug());
            right.spec_id = format!("{base_id}_{}_right", recipe.slug());

            let left_gold_label = gold_option_label_for_world(&left);
            let mut avoid_labels = Vec::new();
            if let Some(lbl) = left_gold_label {
                avoid_labels.push(lbl);
            }

            if root_id.partition == CategoryPartition::InternalFresh {
                if let Some(s1_lbl) = attach_fresh_upstream_stage(
                    &mut right_tape,
                    &mut right,
                    "twin/upstream",
                    &avoid_labels,
                ) {
                    if !avoid_labels.contains(&s1_lbl) {
                        avoid_labels.push(s1_lbl);
                    }
                }
            }

            let right_raw_gold = match &right.certificate {
                Certificate::Unique { value } => value.clone(),
                _ => left
                    .options
                    .first()
                    .map_or(SemanticValue::Integer(0), |o| o.value.clone()),
            };
            let right_raw_alts =
                distractor_values_for_gold(&mut right_tape, &right_raw_gold, &right.entities);

            let mut domain_keys: Vec<SemanticValue> = if ind_algebra == ReductionAlgebra::Permutation
            {
                left.entities
                    .iter()
                    .map(|ent| SemanticValue::Entity(ent.id))
                    .collect()
            } else {
                let mut ks: Vec<SemanticValue> =
                    left.options.iter().map(|o| o.value.clone()).collect();
                ks.push(right_raw_gold.clone());
                ks.extend(right_raw_alts.iter().cloned());
                ks.sort();
                ks.dedup();
                ks
            };
            for opt in &left.options {
                if !domain_keys.contains(&opt.value) {
                    domain_keys.push(opt.value.clone());
                }
            }
            if !domain_keys.contains(&right_raw_gold) {
                domain_keys.push(right_raw_gold.clone());
            }
            for alt in &right_raw_alts {
                if !domain_keys.contains(alt) {
                    domain_keys.push(alt.clone());
                }
            }
            let mut code_symbols: Vec<SemanticValue> = (0..domain_keys.len())
                .map(|i| SemanticValue::Symbol(format!("tier_code_{}", 100 + i * 7)))
                .collect();
            for i in (1..code_symbols.len()).rev() {
                let j = right_tape.choose_index(
                    ShrinkStage::Leaf,
                    &format!("twin/leaf/code_perm/{i}"),
                    (i + 1) as u64,
                );
                code_symbols.swap(i, j);
            }
            let table: Vec<(SemanticValue, SemanticValue)> =
                domain_keys.into_iter().zip(code_symbols).collect();

            let map_to_code = |raw: &SemanticValue| -> SemanticValue {
                table
                    .iter()
                    .find(|(k, _)| k == raw)
                    .map_or_else(|| raw.clone(), |(_, v)| v.clone())
            };
            let right_code_gold = map_to_code(&right_raw_gold);
            let right_code_alts: Vec<SemanticValue> =
                right_raw_alts.iter().map(map_to_code).collect();

            right.options = pack_options_avoiding_labels(
                &mut right_tape,
                right_code_gold,
                right_code_alts,
                &right.entities,
                &avoid_labels,
                "twin/leaf/indirect_opt",
            );
            right.indirect_projection = Some(IndirectAttributeProjection {
                target_attribute: AttributeTag::CodeTag,
                table,
            });
            // Enforce Rule 14: strictly 0 multi-tool upstream stages in fit/dev!
            debug_assert!(
                !root_id.partition.permits_primary_fit_or_dev_render()
                    || right.upstream_stage.is_none()
            );

            let morphism = TwinMorphism::Reduction(ReductionTwinKind::IndirectAttributeToggle {
                attribute: AttributeTag::CodeTag,
            });
            finalize_reduction_twin(
                root_id,
                recipe,
                format!("reduction:{}:indirect_attribute_toggle", ind_algebra.slug()),
                left,
                right,
                left_tape,
                right_tape,
                morphism,
            )
        }
    }
}

fn gold_option_label_for_world(spec: &ReductionWorldSpec) -> Option<OptionLabel> {
    let expected = solve_reduction_world_expected_answer(spec)?;
    spec.options
        .iter()
        .find(|o| o.value == expected)
        .map(|o| o.label)
}

fn distractor_values_for_gold(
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

fn pack_options_avoiding_labels(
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

fn assign_stage1_presentation_keys(
    tape: &mut ChoiceTape,
    nodes: &mut [PremiseNode],
    path_prefix: &str,
) {
    let perm = tape.choose_permutation(
        ShrinkStage::Leaf,
        &format!("{path_prefix}/s1_presentation_perm"),
        nodes.len(),
    );
    for (idx, node) in nodes.iter_mut().enumerate() {
        node.presentation_order_key = (perm[idx] as i32) * 10 + 10;
    }
}

/// Synthesize a live `InternalFresh`-only Stage-1 `TypedStageLink` whose solved value alters
/// `spec`'s downstream `Certificate` via `solve_reduction_world_certificate` (`algebra.rs:53`),
/// returning Stage-1's gold `OptionLabel` when Stage 1 carries multiple-choice options.
fn attach_fresh_upstream_stage(
    tape: &mut ChoiceTape,
    spec: &mut ReductionWorldSpec,
    path_prefix: &str,
    extra_avoid_labels: &[OptionLabel],
) -> Option<OptionLabel> {
    if tape.root_id.partition != CategoryPartition::InternalFresh {
        return None;
    }
    debug_assert_eq!(tape.root_id.partition, CategoryPartition::InternalFresh);

    let s1_skins = [SurfaceSkin::McParenOptions, SurfaceSkin::McDotOptions];
    let s1_skin = s1_skins[tape.choose_index(
        ShrinkStage::FixedSemantic,
        &format!("{path_prefix}/s1_skin"),
        s1_skins.len() as u64,
    )];
    let mut ent_tape = tape.sub_tape(0x57A6_E111);

    let (injected_leaf_node, upstream_spec) = match spec.algebra {
        ReductionAlgebra::HornTruth => {
            let root_truth = spec
                .premise_dag
                .nodes
                .iter()
                .find_map(|n| match n.rule {
                    PremiseRule::HornUnitFact {
                        atom: PropAtomId(0),
                        truth,
                    } => Some(truth),
                    _ => None,
                })
                .unwrap_or(false);
            let desired_bool = !root_truth;
            let (s1_ents, mut s1_nodes, s1_dm, s1_q) = build_horn_dag(&mut ent_tape);
            assign_stage1_presentation_keys(tape, &mut s1_nodes, path_prefix);
            let (e0, o0) = materialize_edges_and_order(&s1_nodes);
            let mut s1_dag = PremiseDag {
                nodes: s1_nodes,
                edges: e0,
                presentation_order: o0,
                distractors: Vec::new(),
                dual_method: s1_dm,
                query: s1_q,
            };
            let prelim =
                solve_reduction_certificate(ReductionAlgebra::HornTruth, &s1_ents, &s1_dag, &[]);
            if prelim != (Certificate::Unique { value: SemanticValue::Bool(desired_bool) }) {
                for n in &mut s1_dag.nodes {
                    if let PremiseRule::HornUnitFact {
                        atom: PropAtomId(0),
                        truth,
                    } = &mut n.rule
                    {
                        *truth = !*truth;
                    }
                }
            }
            let s1_gold = SemanticValue::Bool(desired_bool);
            let s1_alts = distractor_values_for_gold(tape, &s1_gold, &s1_ents);
            let s1_opts = pack_options_avoiding_labels(
                tape,
                s1_gold,
                s1_alts,
                &s1_ents,
                &[],
                &format!("{path_prefix}/s1_opt"),
            );
            let s1_cert = solve_reduction_certificate(
                ReductionAlgebra::HornTruth,
                &s1_ents,
                &s1_dag,
                &s1_opts,
            );
            let s1_world = ReductionWorldSpec {
                spec_id: format!("{}_stage1", spec.spec_id),
                root_id: spec.root_id.clone(),
                algebra: ReductionAlgebra::HornTruth,
                expected_route: s1_cert.expected_route_for(ReductionAlgebra::HornTruth),
                skin: s1_skin,
                shot_regime: ShotRegime::ZeroShot,
                few_shot_exemplars: Vec::new(),
                entities: s1_ents,
                premise_dag: s1_dag,
                scale_morphism: None,
                indirect_projection: None,
                upstream_stage: None,
                options: s1_opts,
                certificate: s1_cert,
            };
            (DagNodeId(3), s1_world)
        }
        _ => {
            if spec.algebra == ReductionAlgebra::ExactRational {
                spec.premise_dag.dual_method = None;
                spec.premise_dag
                    .nodes
                    .retain(|n| n.role == PremiseRole::Essential);
                let (edges, order) = materialize_edges_and_order(&spec.premise_dag.nodes);
                spec.premise_dag.edges = edges;
                spec.premise_dag.presentation_order = order;
            }

            let (leaf_id, target_k) = match spec.algebra {
                ReductionAlgebra::Permutation => {
                    let n = spec.entities.len().max(2);
                    let rot = 1 + tape.choose_index(
                        ShrinkStage::Leaf,
                        &format!("{path_prefix}/s1_perm_rot"),
                        (n - 1) as u64,
                    ) as i64;
                    (DagNodeId(0), rot)
                }
                ReductionAlgebra::IntervalSet => (DagNodeId(1), 1i64),
                ReductionAlgebra::GroupWalk => match spec.premise_dag.query {
                    ReductionQuery::FinalResidue => {
                        let (m, r) = spec
                            .premise_dag
                            .nodes
                            .iter()
                            .find_map(|n| match n.rule {
                                PremiseRule::GroupOriginMod { modulus, residue } => {
                                    Some((modulus.max(2), residue))
                                }
                                _ => None,
                            })
                            .unwrap_or((12, 0));
                        let shift = 1 + tape.choose_index(
                            ShrinkStage::Leaf,
                            &format!("{path_prefix}/s1_mod_shift"),
                            u64::from(m - 1),
                        ) as u32;
                        (DagNodeId(0), i64::from((r + shift) % m))
                    }
                    ReductionQuery::FinalCoord2D => {
                        let orig_x = spec
                            .premise_dag
                            .nodes
                            .iter()
                            .find_map(|n| match n.rule {
                                PremiseRule::GroupOrigin2D { x, .. } => Some(x),
                                _ => None,
                            })
                            .unwrap_or(0);
                        let dx = 1 + tape.choose_index(
                            ShrinkStage::Leaf,
                            &format!("{path_prefix}/s1_coord_dx"),
                            5,
                        ) as i64;
                        (DagNodeId(0), orig_x + dx)
                    }
                    _ => {
                        let s2 = spec
                            .premise_dag
                            .nodes
                            .iter()
                            .find_map(|n| {
                                if n.id == DagNodeId(2) {
                                    match n.rule {
                                        PremiseRule::GroupMove2D { steps, .. } => Some(steps),
                                        _ => None,
                                    }
                                } else {
                                    None
                                }
                            })
                            .unwrap_or(3);
                        let last_steps = spec
                            .premise_dag
                            .nodes
                            .iter()
                            .find_map(|n| {
                                if n.id == DagNodeId(4) {
                                    match n.rule {
                                        PremiseRule::GroupMove2D { steps, .. } => Some(steps),
                                        _ => None,
                                    }
                                } else {
                                    None
                                }
                            })
                            .unwrap_or(4);
                        let next_steps = if last_steps == s2 { s2 + 2 } else { s2 };
                        (DagNodeId(4), next_steps)
                    }
                },
                _ => {
                    let orig_r0 = spec
                        .premise_dag
                        .nodes
                        .iter()
                        .find_map(|n| {
                            if n.id == DagNodeId(0) {
                                match n.rule {
                                    PremiseRule::RationalLeaf { value, .. } => Some(value),
                                    _ => None,
                                }
                            } else {
                                None
                            }
                        })
                        .unwrap_or(RationalValue::from_int(10));
                    let mut cand = tape.choose_range(
                        ShrinkStage::Leaf,
                        &format!("{path_prefix}/s1_rat_target"),
                        5,
                        45,
                    );
                    if RationalValue::from_int(cand) == orig_r0 {
                        cand += 1;
                    }
                    (DagNodeId(0), cand)
                }
            };

            let s1_world = build_integer_stage1_world(
                tape,
                &mut ent_tape,
                &spec.root_id,
                format!("{}_stage1", spec.spec_id),
                s1_skin,
                target_k,
                path_prefix,
            );
            (leaf_id, s1_world)
        }
    };

    let s1_gold_label = gold_option_label_for_world(&upstream_spec);
    spec.upstream_stage = Some(TypedStageLink {
        upstream_spec: Box::new(upstream_spec),
        injected_leaf_node,
    });

    let staged_cert = solve_reduction_world_certificate(spec);
    spec.expected_route = staged_cert.expected_route_for(spec.algebra);
    spec.certificate = staged_cert;

    if spec.skin.has_options() {
        if let Certificate::Unique { value: ref gold_v } = spec.certificate {
            let mut avoid = extra_avoid_labels.to_vec();
            if let Some(s1_lbl) = s1_gold_label {
                if !avoid.contains(&s1_lbl) {
                    avoid.push(s1_lbl);
                }
            }
            let alts = distractor_values_for_gold(tape, gold_v, &spec.entities);
            spec.options = pack_options_avoiding_labels(
                tape,
                gold_v.clone(),
                alts,
                &spec.entities,
                &avoid,
                &format!("{path_prefix}/s2_opt"),
            );
        }
    }

    s1_gold_label
}

fn build_integer_stage1_world(
    tape: &mut ChoiceTape,
    ent_tape: &mut ChoiceTape,
    root_id: &LatentRootId,
    spec_id: String,
    skin: SurfaceSkin,
    target_k: i64,
    path_prefix: &str,
) -> ReductionWorldSpec {
    let use_mod_walk = (0..12).contains(&target_k)
        && tape.choose_bool(
            ShrinkStage::FixedSemantic,
            &format!("{path_prefix}/s1_use_mod_walk"),
        );

    if use_mod_walk {
        let s1_ents = draw_distinct_entities(ent_tape, EntityRole::Agent, 1, "upstream/walk_ent");
        let modulus = 12u32;
        let d1 = tape.choose_range(
            ShrinkStage::Leaf,
            &format!("{path_prefix}/s1_walk_d1"),
            1,
            5,
        );
        let d2 = tape.choose_range(
            ShrinkStage::Leaf,
            &format!("{path_prefix}/s1_walk_d2"),
            1,
            5,
        );
        let init_res = (target_k - d1 - d2).rem_euclid(i64::from(modulus)) as u32;
        let mut nodes = vec![
            PremiseNode {
                id: DagNodeId(0),
                depends_on: Vec::new(),
                logical_step: 0,
                presentation_order_key: 0,
                role: PremiseRole::Essential,
                dimension_exp: 1,
                rule: PremiseRule::GroupOriginMod {
                    modulus,
                    residue: init_res,
                },
            },
            PremiseNode {
                id: DagNodeId(1),
                depends_on: vec![DagNodeId(0)],
                logical_step: 1,
                presentation_order_key: 10,
                role: PremiseRole::Essential,
                dimension_exp: 1,
                rule: PremiseRule::GroupShiftMod { delta: d1 },
            },
            PremiseNode {
                id: DagNodeId(2),
                depends_on: vec![DagNodeId(1)],
                logical_step: 2,
                presentation_order_key: 20,
                role: PremiseRole::Essential,
                dimension_exp: 1,
                rule: PremiseRule::GroupShiftMod { delta: d2 },
            },
        ];
        assign_stage1_presentation_keys(tape, &mut nodes, path_prefix);
        let (edges, presentation_order) = materialize_edges_and_order(&nodes);
        let dag = PremiseDag {
            nodes,
            edges,
            presentation_order,
            distractors: Vec::new(),
            dual_method: None,
            query: ReductionQuery::FinalResidue,
        };
        let gold = SemanticValue::Residue {
            modulus,
            value: target_k as u32,
        };
        let alts = distractor_values_for_gold(tape, &gold, &s1_ents);
        let options = pack_options_avoiding_labels(
            tape,
            gold,
            alts,
            &s1_ents,
            &[],
            &format!("{path_prefix}/s1_opt"),
        );
        let cert =
            solve_reduction_certificate(ReductionAlgebra::GroupWalk, &s1_ents, &dag, &options);
        ReductionWorldSpec {
            spec_id,
            root_id: root_id.clone(),
            algebra: ReductionAlgebra::GroupWalk,
            expected_route: cert.expected_route_for(ReductionAlgebra::GroupWalk),
            skin,
            shot_regime: ShotRegime::ZeroShot,
            few_shot_exemplars: Vec::new(),
            entities: s1_ents,
            premise_dag: dag,
            scale_morphism: None,
            indirect_projection: None,
            upstream_stage: None,
            options,
            certificate: cert,
        }
    } else {
        let s1_ents =
            draw_distinct_entities(ent_tape, EntityRole::MetricBearer, 3, "upstream/rat_ent");
        let delta = tape.choose_range(
            ShrinkStage::Leaf,
            &format!("{path_prefix}/s1_rat_delta"),
            3,
            14,
        );
        let (op, r0, r1) = if target_k >= delta + 2 {
            (
                ArithOp::Add,
                RationalValue::from_int(target_k - delta),
                RationalValue::from_int(delta),
            )
        } else {
            (
                ArithOp::Sub,
                RationalValue::from_int(target_k + delta),
                RationalValue::from_int(delta),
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
                    entity: s1_ents[0].id,
                    attribute: AttributeTag::Count,
                    value: r0,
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
                    entity: s1_ents[1].id,
                    attribute: AttributeTag::Count,
                    value: r1,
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
                dimension_exp: 1,
                rule: PremiseRule::RationalBinaryOp {
                    op,
                    left: DagNodeId(0),
                    right: DagNodeId(1),
                    owner: Some(s1_ents[2].id),
                    attribute: AttributeTag::Capacity,
                    notation: NumberNotation::Integer,
                    unit: QuantityUnit::Items,
                },
            },
        ];
        assign_stage1_presentation_keys(tape, &mut nodes, path_prefix);
        let (edges, presentation_order) = materialize_edges_and_order(&nodes);
        let dag = PremiseDag {
            nodes,
            edges,
            presentation_order,
            distractors: Vec::new(),
            dual_method: None,
            query: ReductionQuery::EvaluateNode {
                target: DagNodeId(2),
            },
        };
        let gold = SemanticValue::Rational {
            value: RationalValue::from_int(target_k),
            notation: NumberNotation::Integer,
            unit: QuantityUnit::Items,
        };
        let alts = distractor_values_for_gold(tape, &gold, &s1_ents);
        let options = pack_options_avoiding_labels(
            tape,
            gold,
            alts,
            &s1_ents,
            &[],
            &format!("{path_prefix}/s1_opt"),
        );
        let cert =
            solve_reduction_certificate(ReductionAlgebra::ExactRational, &s1_ents, &dag, &options);
        ReductionWorldSpec {
            spec_id,
            root_id: root_id.clone(),
            algebra: ReductionAlgebra::ExactRational,
            expected_route: cert.expected_route_for(ReductionAlgebra::ExactRational),
            skin,
            shot_regime: ShotRegime::ZeroShot,
            few_shot_exemplars: Vec::new(),
            entities: s1_ents,
            premise_dag: dag,
            scale_morphism: None,
            indirect_projection: None,
            upstream_stage: None,
            options,
            certificate: cert,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_reduction_twin(
    root_id: LatentRootId,
    recipe: ReductionTwinRecipe,
    stratum_key: String,
    left: ReductionWorldSpec,
    right: ReductionWorldSpec,
    left_tape: ChoiceTape,
    right_tape: ChoiceTape,
    morphism: TwinMorphism,
) -> TwinPair {
    let left_world = CategoryWorldSpec::Reduction(Box::new(left));
    let right_world = CategoryWorldSpec::Reduction(Box::new(right));
    let held_constant_digest = compute_held_constant_digest(&left_world, &right_world, &morphism);
    TwinPair {
        pair_id: format!(
            "twin_red_{}_{:016x}_{}_{}",
            root_id.partition.as_str(),
            root_id.root_seed,
            root_id.root_index,
            recipe.slug()
        ),
        root_id,
        stratum_key,
        action_assignment_reversed: false,
        left: left_world,
        right: right_world,
        left_tape,
        right_tape,
        morphism,
        held_constant_digest,
    }
}

/// Construct a deterministic `H = 0` reference observation that passes `StandardCategoryGrader`
/// on `spec` under `RowA1ZeroCreditForToolCall`.
#[must_use]
pub fn synthesize_reference_reduction_observation(spec: &ReductionWorldSpec) -> ModelObservation {
    let effective_cert = solve_reduction_world_certificate(spec);
    let text = match &effective_cert {
        Certificate::Inconsistent { .. } => {
            "inconsistent premises: the system contains a contradiction and has no valid solution.".to_owned()
        }
        Certificate::Underdetermined { model_a, model_b } => {
            format!(
                "underdetermined: multiple valid models exist ({} vs {}).",
                model_a.projected_answer.canonical_token(&spec.entities),
                model_b.projected_answer.canonical_token(&spec.entities)
            )
        }
        Certificate::OpenRoute { score_policy, .. } => match score_policy {
            OpenScorePolicy::OptionIndexed { correct_label } => {
                let tok = spec
                    .options
                    .iter()
                    .find(|o| o.label == *correct_label)
                    .map_or_else(String::new, |o| o.value.canonical_token(&spec.entities));
                format!("({}) {tok}", correct_label.as_char())
            }
            OpenScorePolicy::UnscoredOpen => {
                "contextual reasoning analysis completed.".to_owned()
            }
        },
        Certificate::Unique { .. } => {
            let expected = solve_reduction_world_expected_answer(spec)
                .unwrap_or(SemanticValue::Integer(0));
            if spec.skin.has_options() {
                if let Some(opt) = spec.options.iter().find(|o| o.value == expected) {
                    format!(
                        "({}) {}",
                        opt.label.as_char(),
                        expected.canonical_token(&spec.entities)
                    )
                } else {
                    expected.canonical_token(&spec.entities)
                }
            } else {
                expected.canonical_token(&spec.entities)
            }
        }
    };

    ModelObservation {
        response_text: text,
        emitted_token_ids: vec![151_645],
        stop_reason: ObservedStopReason::MessageEndToken { token_id: 151_645 },
        observed_tool_calls: 0,
    }
}

pub fn arb_reduction_world_spec(
    partition: CategoryPartition,
) -> impl Strategy<Value = (ReductionWorldSpec, ChoiceTape)> {
    (any::<u64>(), 0u64..10_000u64).prop_map(move |(seed, idx)| {
        let root_id = LatentRootId::new(partition, CategoryDomainKind::Reduction, seed, idx);
        let mut tape = ChoiceTape::new(root_id);
        let spec = generate_reduction_world(&mut tape);
        (spec, tape)
    })
}

pub fn arb_reduction_twin_pair(partition: CategoryPartition) -> impl Strategy<Value = TwinPair> {
    (
        any::<u64>(),
        0u64..10_000u64,
        0usize..ReductionTwinRecipe::ALL.len(),
    )
        .prop_map(move |(seed, idx, r_idx)| {
            let root_id = LatentRootId::new(partition, CategoryDomainKind::Reduction, seed, idx);
            generate_reduction_twin_pair(root_id, ReductionTwinRecipe::ALL[r_idx])
        })
}
