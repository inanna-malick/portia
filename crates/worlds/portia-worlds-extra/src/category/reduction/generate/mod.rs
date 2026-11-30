//! `ChoiceTape`-driven Category-II `ReductionWorldSpec` & minimal-diff `Hamming-1` `TwinPair`
//! synthesis, `ScaleMorphism` ($k$ vs $k^2$), `IndirectAttributeProjection` (`0` multi-tool
//! training rows in `CalibrationFit` / `InternalDev`), and `proptest` strategies.

mod options;
mod premises;
mod stages;
mod twins;

pub(crate) use twins::generate_reduction_twin_from_tapes;

use crate::category::lexicon::draw_distinct_entities;
use crate::category::morphism::{compute_held_constant_digest, TwinMorphism, TwinPair};
use crate::category::oracle::{ModelObservation, ObservedStopReason};
use crate::category::reduction::algebra::{
    solve_reduction_certificate, solve_reduction_world_certificate,
    solve_reduction_world_expected_answer,
};
use crate::category::reduction::dag::{
    materialize_edges_and_order, DualMethodWitness, PremiseDag, PremiseNode, PremiseRole,
    PremiseRule, ReductionQuery,
};
use crate::category::reduction::{
    Certificate, OpenReasoningKind, OpenScorePolicy, QualitativeAxis, ReductionAlgebra,
    ReductionExemplarSpec, ReductionWorldSpec, ShotRegime, SurfaceSkin,
};
use crate::category::tape::{
    CategoryDomainKind, CategoryPartition, ChoiceTape, LatentRootId, ShrinkStage,
};
use crate::category::world::{
    AttributeTag, CategoryWorldSpec, DagNodeId, EntityAtom, EntityId, EntityRole, SemanticFact,
    SemanticValue,
};
use options::build_options_for_algebra;
use premises::{
    build_exact_rational_dag, build_group_walk_dag, build_horn_dag, build_interval_dag,
    build_partial_order_dag, build_permutation_dag,
};
use proptest::prelude::*;
use serde::{Deserialize, Serialize};
use stages::attach_fresh_upstream_stage;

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
        stop_reason: ObservedStopReason::MessageEndToken { token_id: 151_645.into() },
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
