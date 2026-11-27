//! Recipe selection and paired-world transformations.

use super::options::{
    distractor_values_for_gold, gold_option_label_for_world, pack_options_avoiding_labels,
};
use super::stages::attach_fresh_upstream_stage;
use super::{
    assign_presentation_keys, build_open_reasoning_dag, build_reduction_world_for_algebra,
    finalize_reduction_twin, ReductionTwinRecipe,
};
use crate::category::morphism::{
    IndirectAttributeProjection, ReductionTwinKind, ScaleMorphism, TwinMorphism, TwinPair,
};
use crate::category::oracle::ExpectedRoute;
use crate::category::reduction::algebra::solve_reduction_certificate;
use crate::category::reduction::dag::{
    materialize_edges_and_order, PremiseDag, PremiseNode, PremiseRole, PremiseRule, ReductionQuery,
};
use crate::category::reduction::{
    Certificate, OpenReasoningKind, ReductionAlgebra, ReductionWorldSpec, ShotRegime, SurfaceSkin,
};
use crate::category::tape::{CategoryPartition, ChoiceTape, ShrinkStage};
use crate::category::world::{
    AttributeTag, CardinalDir, DagNodeId, EntityId, NumberNotation, RationalValue, SemanticValue,
    TurnStep,
};
use std::collections::BTreeMap;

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
