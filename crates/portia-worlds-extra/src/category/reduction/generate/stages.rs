//! Upstream stage synthesis and presentation order.

use super::options::{
    distractor_values_for_gold, gold_option_label_for_world, pack_options_avoiding_labels,
};
use super::premises::build_horn_dag;
use crate::category::lexicon::draw_distinct_entities;
use crate::category::reduction::algebra::{
    solve_reduction_certificate, solve_reduction_world_certificate,
};
use crate::category::reduction::dag::{
    materialize_edges_and_order, PremiseDag, PremiseNode, PremiseRole, PremiseRule, ReductionQuery,
};
use crate::category::reduction::{
    ArithOp, Certificate, ReductionAlgebra, ReductionWorldSpec, ShotRegime, SurfaceSkin,
    TypedStageLink,
};
use crate::category::tape::{CategoryPartition, ChoiceTape, LatentRootId, ShrinkStage};
use crate::category::world::{
    AttributeTag, DagNodeId, EntityRole, NumberNotation, OptionLabel, PropAtomId, QuantityUnit,
    RationalValue, SemanticValue,
};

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
pub(super) fn attach_fresh_upstream_stage(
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
