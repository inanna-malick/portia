//! Exact lowering of validated `(WordProblemShell, WordProblemSlotValues)` pairs into prompt-free
//! `ReductionWorldSpec`s (`ReductionAlgebra::ExactRational`) and `0 ms` CPU prompt instantiation.

use super::slots::{draw_slot_values_for_shape, InstantiatedWordProblem};
use super::{
    WordProblemDagShape, WordProblemMagnitudeBand, WordProblemShell, WordProblemShellBank,
    WordProblemSlotValues, WordShellError, LUNA_WORD_SHELL_RENDERER_ID,
};
use crate::category::oracle::{ExpectedRoute, ModelObservation};
use crate::category::reduction::algebra::{
    solve_reduction_certificate, solve_reduction_world_expected_answer,
};
use crate::category::reduction::dag::{
    materialize_edges_and_order, PremiseDag, PremiseNode, PremiseRole, PremiseRule, ReductionQuery,
};
use crate::category::reduction::generate::synthesize_reference_reduction_observation;
use crate::category::reduction::{
    ArithOp, ReductionAlgebra, ReductionWorldSpec, ShotRegime, SurfaceSkin,
};
use crate::category::tape::{ChoiceTape, LatentRootId, ShrinkStage};
use crate::category::world::{
    AttributeTag, ByteSpan, ChoiceOption, DagNodeId, EntityAtom, EntityId, EntityRole,
    NumberNotation, OptionLabel, QuantityUnit, RationalValue, RenderedOptionSpan, RenderedPrompt,
    SemanticFact, SemanticValue,
};

fn leaf_node(id: u16, step: u16, entity: EntityId, val: i64) -> PremiseNode {
    PremiseNode {
        id: DagNodeId(id),
        depends_on: Vec::new(),
        logical_step: step,
        presentation_order_key: i32::from(step) * 10,
        role: PremiseRole::Essential,
        dimension_exp: 1,
        rule: PremiseRule::RationalLeaf {
            entity,
            attribute: AttributeTag::Count,
            value: RationalValue::from_int(val),
            notation: NumberNotation::Integer,
            unit: QuantityUnit::Items,
        },
    }
}

fn op_node(
    id: u16,
    step: u16,
    op: ArithOp,
    left: u16,
    right: u16,
    dim_exp: i8,
    owner: Option<EntityId>,
) -> PremiseNode {
    PremiseNode {
        id: DagNodeId(id),
        depends_on: vec![DagNodeId(left), DagNodeId(right)],
        logical_step: step,
        presentation_order_key: i32::from(step) * 10,
        role: PremiseRole::Essential,
        dimension_exp: dim_exp,
        rule: PremiseRule::RationalBinaryOp {
            op,
            left: DagNodeId(left),
            right: DagNodeId(right),
            owner,
            attribute: AttributeTag::Count,
            notation: NumberNotation::Integer,
            unit: QuantityUnit::Items,
        },
    }
}

fn build_mc_options(
    tape: &mut ChoiceTape,
    expected: i64,
    slots: &WordProblemSlotValues,
    entities: &[EntityAtom],
) -> Vec<ChoiceOption> {
    let gold = SemanticValue::Rational {
        value: RationalValue::from_int(expected),
        notation: NumberNotation::Integer,
        unit: QuantityUnit::Items,
    };
    let trap_wrong_op = slots.a.saturating_add(slots.b).saturating_add(slots.c);
    let trap_red_herring = expected.saturating_add(slots.u_distractor.unwrap_or(7));
    let raw_cands = [
        trap_wrong_op,
        trap_red_herring,
        expected.saturating_add(slots.c.max(3)),
        if expected > 5 {
            expected - 3
        } else {
            expected + 11
        },
        expected.saturating_add(19),
    ];
    let mut vals = vec![gold];
    for cand in raw_cands {
        let sv = SemanticValue::Rational {
            value: RationalValue::from_int(cand),
            notation: NumberNotation::Integer,
            unit: QuantityUnit::Items,
        };
        if !vals.contains(&sv) {
            vals.push(sv);
        }
        if vals.len() == 4 {
            break;
        }
    }
    let mut bump = 23i64;
    while vals.len() < 4 {
        let sv = SemanticValue::Rational {
            value: RationalValue::from_int(expected.saturating_add(bump)),
            notation: NumberNotation::Integer,
            unit: QuantityUnit::Items,
        };
        if !vals.contains(&sv) {
            vals.push(sv);
        }
        bump += 13;
    }
    let perm = tape.choose_permutation(ShrinkStage::Leaf, "word_shell/mc_opt_perm", 4);
    perm.into_iter()
        .enumerate()
        .map(|(slot_idx, val_idx)| {
            let v = vals[val_idx].clone();
            ChoiceOption {
                label: OptionLabel::ALL[slot_idx],
                display_token: Some(v.canonical_token(entities)),
                value: v,
            }
        })
        .collect()
}

/// Lower a validated `(shell, slots)` pair into an exact `ReductionWorldSpec` over
/// `ReductionAlgebra::ExactRational` (`EntityId(0)` = container, `EntityId(1)` = target item,
/// `EntityId(2)` = strictly isolated auxiliary distractor entity).
pub fn lower_word_problem_to_reduction_world(
    root_id: LatentRootId,
    shell: &WordProblemShell,
    slots: &WordProblemSlotValues,
    skin: SurfaceSkin,
    tape: &mut ChoiceTape,
) -> Result<(ReductionWorldSpec, i64), WordShellError> {
    if !root_id.partition.permits_primary_fit_or_dev_render() {
        return Err(WordShellError::ForbiddenPartition {
            partition: root_id.partition,
        });
    }
    let expected = slots.validate_for(shell.dag_shape, shell.has_distractor)?;
    let entities = vec![
        EntityAtom {
            id: EntityId(0),
            role: EntityRole::Artifact,
            surface_ident: shell.noun_triple[0].to_ascii_lowercase(),
        },
        EntityAtom {
            id: EntityId(1),
            role: EntityRole::MetricBearer,
            surface_ident: shell.noun_triple[1].to_ascii_lowercase(),
        },
        EntityAtom {
            id: EntityId(2),
            role: EntityRole::Location,
            surface_ident: shell.noun_triple[2].to_ascii_lowercase(),
        },
    ];

    let (nodes, target_id) = match shell.dag_shape {
        WordProblemDagShape::MulAdd => {
            let ns = vec![
                leaf_node(0, 0, EntityId(0), slots.a),
                leaf_node(1, 1, EntityId(1), slots.b),
                leaf_node(2, 2, EntityId(1), slots.c),
                op_node(3, 3, ArithOp::Mul, 0, 1, 2, None),
                op_node(4, 4, ArithOp::Add, 3, 2, 2, Some(EntityId(1))),
            ];
            (ns, DagNodeId(4))
        }
        WordProblemDagShape::MulSub => {
            let ns = vec![
                leaf_node(0, 0, EntityId(0), slots.a),
                leaf_node(1, 1, EntityId(1), slots.b),
                leaf_node(2, 2, EntityId(1), slots.c),
                op_node(3, 3, ArithOp::Mul, 0, 1, 2, None),
                op_node(4, 4, ArithOp::Sub, 3, 2, 2, Some(EntityId(1))),
            ];
            (ns, DagNodeId(4))
        }
        WordProblemDagShape::TwoTermSum => {
            let d_val = slots.d.unwrap_or(2);
            let ns = vec![
                leaf_node(0, 0, EntityId(0), slots.a),
                leaf_node(1, 1, EntityId(1), slots.b),
                leaf_node(2, 2, EntityId(0), slots.c),
                leaf_node(3, 3, EntityId(1), d_val),
                op_node(4, 4, ArithOp::Mul, 0, 1, 2, None),
                op_node(5, 5, ArithOp::Mul, 2, 3, 2, None),
                op_node(6, 6, ArithOp::Add, 4, 5, 2, Some(EntityId(1))),
            ];
            (ns, DagNodeId(6))
        }
        WordProblemDagShape::DiffMul => {
            let ns = vec![
                leaf_node(0, 0, EntityId(1), slots.a),
                leaf_node(1, 1, EntityId(1), slots.b),
                leaf_node(2, 2, EntityId(0), slots.c),
                op_node(3, 3, ArithOp::Sub, 0, 1, 1, None),
                op_node(4, 4, ArithOp::Mul, 3, 2, 2, Some(EntityId(1))),
            ];
            (ns, DagNodeId(4))
        }
        WordProblemDagShape::MulAddDiv => {
            let d_val = slots.d.unwrap_or(2);
            let ns = vec![
                leaf_node(0, 0, EntityId(0), slots.a),
                leaf_node(1, 1, EntityId(1), slots.b),
                leaf_node(2, 2, EntityId(1), slots.c),
                leaf_node(3, 3, EntityId(0), d_val),
                op_node(4, 4, ArithOp::Mul, 0, 1, 2, None),
                op_node(5, 5, ArithOp::Add, 4, 2, 2, None),
                op_node(6, 6, ArithOp::Div, 5, 3, 1, Some(EntityId(1))),
            ];
            (ns, DagNodeId(6))
        }
        WordProblemDagShape::ChainSub => {
            let ns = vec![
                leaf_node(0, 0, EntityId(1), slots.a),
                leaf_node(1, 1, EntityId(1), slots.b),
                leaf_node(2, 2, EntityId(1), slots.c),
                op_node(3, 3, ArithOp::Sub, 0, 1, 1, None),
                op_node(4, 4, ArithOp::Sub, 3, 2, 1, Some(EntityId(1))),
            ];
            (ns, DagNodeId(4))
        }
    };

    let distractors = match slots.u_distractor {
        Some(uv) => vec![SemanticFact {
            entity: entities[2].clone(),
            attribute: AttributeTag::Count,
            value: SemanticValue::Integer(uv),
        }],
        None => Vec::new(),
    };

    let (edges, presentation_order) = materialize_edges_and_order(&nodes);
    let premise_dag = PremiseDag {
        nodes,
        edges,
        presentation_order,
        distractors,
        dual_method: None,
        query: ReductionQuery::EvaluateNode { target: target_id },
    };

    let options = if skin.has_options() {
        build_mc_options(tape, expected, slots, &entities)
    } else {
        Vec::new()
    };

    let certificate = solve_reduction_certificate(
        ReductionAlgebra::ExactRational,
        &entities,
        &premise_dag,
        &options,
    );
    let spec = ReductionWorldSpec {
        spec_id: format!(
            "luna_ws_{}_{}_{:016x}_{}",
            root_id.partition.as_str(),
            shell.shell_id,
            root_id.root_seed,
            root_id.root_index
        ),
        root_id,
        algebra: ReductionAlgebra::ExactRational,
        expected_route: ExpectedRoute::ClosedAlgebraReduction,
        skin,
        shot_regime: ShotRegime::ZeroShot,
        few_shot_exemplars: Vec::new(),
        entities,
        premise_dag,
        scale_morphism: None,
        indirect_projection: None,
        upstream_stage: None,
        options,
        certificate,
    };

    debug_assert_eq!(
        solve_reduction_world_expected_answer(&spec),
        Some(SemanticValue::Rational {
            value: RationalValue::from_int(expected),
            notation: NumberNotation::Integer,
            unit: QuantityUnit::Items,
        })
    );

    Ok((spec, expected))
}

/// Instantiate a specific `WordProblemShell` with `slots` and `skin` (`0 ms` pure CPU).
pub fn instantiate_word_problem_with_shell(
    root_id: LatentRootId,
    shell: &WordProblemShell,
    magnitude_band: WordProblemMagnitudeBand,
    slots: WordProblemSlotValues,
    skin: SurfaceSkin,
    tape: &mut ChoiceTape,
) -> Result<InstantiatedWordProblem, WordShellError> {
    if shell.partition != root_id.partition {
        return Err(WordShellError::InvalidShell {
            shell_id: shell.shell_id.clone(),
            detail: format!(
                "shell partition {} mismatches root_id partition {}",
                shell.partition, root_id.partition
            ),
        });
    }
    let story_body = shell.render(&slots)?;
    let (world_spec, expected_answer) =
        lower_word_problem_to_reduction_world(root_id.clone(), shell, &slots, skin, tape)?;

    let mut prompt_buf = story_body;
    let focal_end = prompt_buf.len();
    let mut option_spans = Vec::new();
    if skin.has_options() && !world_spec.options.is_empty() {
        prompt_buf.push_str("\nOptions:\n");
        for (i, opt) in world_spec.options.iter().enumerate() {
            if i > 0 {
                prompt_buf.push('\n');
            }
            let start = prompt_buf.len();
            let tok = opt
                .display_token
                .clone()
                .unwrap_or_else(|| opt.value.canonical_token(&world_spec.entities));
            match skin {
                SurfaceSkin::McDotOptions => {
                    prompt_buf.push_str(&format!("{}. {}", opt.label.as_char(), tok));
                }
                _ => {
                    prompt_buf.push_str(&format!("({}) {}", opt.label.as_char(), tok));
                }
            }
            let end = prompt_buf.len();
            option_spans.push(RenderedOptionSpan {
                label: opt.label,
                span: ByteSpan { start, end },
            });
        }
    }

    let rendered_prompt = RenderedPrompt {
        renderer_id: LUNA_WORD_SHELL_RENDERER_ID.to_owned(),
        spec_id: world_spec.spec_id.clone(),
        root_id: root_id.clone(),
        user_prompt: prompt_buf,
        focal_span: Some(ByteSpan {
            start: 0,
            end: focal_end,
        }),
        option_spans,
    };

    Ok(InstantiatedWordProblem {
        root_id,
        shell_id: shell.shell_id.clone(),
        language: shell.language,
        framing: shell.framing,
        dag_shape: shell.dag_shape,
        magnitude_band,
        slots,
        expected_answer,
        rendered_prompt,
        world_spec,
    })
}

/// Deterministically instantiate a word problem from `tape` over the scale-matched `Luna` shell bank
/// (`embedded_high_magnitude` technical/scientific telemetry shells for `5..7`-digit `GSM-Hard` bands,
/// and `embedded` `300`-shell physical workshop/ledger shells for `1..4`-digit bands).
pub fn instantiate_word_problem(
    tape: &mut ChoiceTape,
) -> Result<InstantiatedWordProblem, WordShellError> {
    let band_idx = tape.choose_index(
        ShrinkStage::Leaf,
        "word_shell/magnitude_band",
        WordProblemMagnitudeBand::ALL.len() as u64,
    );
    let band = WordProblemMagnitudeBand::ALL[band_idx];
    let bank = WordProblemShellBank::for_magnitude_band(band);
    let candidates = bank.shells_for_partition(tape.root_id.partition)?;
    if candidates.is_empty() {
        return Err(WordShellError::NoMatchingShell {
            detail: format!("empty bank for partition {}", tape.root_id.partition),
        });
    }
    let shell_idx = tape.choose_index(
        ShrinkStage::FixedSemantic,
        "word_shell/shell_index",
        candidates.len() as u64,
    );
    let shell = candidates[shell_idx];
    let freeform = tape.choose_bool(ShrinkStage::FixedSemantic, "word_shell/freeform_skin");
    let skin = if freeform {
        SurfaceSkin::DirectValueFreeform
    } else {
        SurfaceSkin::McParenOptions
    };
    let slots =
        draw_slot_values_for_shape(tape, shell.dag_shape, band, shell.has_distractor, "word_shell");
    instantiate_word_problem_with_shell(tape.root_id.clone(), shell, band, slots, skin, tape)
}

/// Construct a deterministic `H = 0` reference observation passing `StandardCategoryGrader` on `inst`.
#[must_use]
pub fn synthesize_reference_word_problem_observation(
    inst: &InstantiatedWordProblem,
) -> ModelObservation {
    synthesize_reference_reduction_observation(&inst.world_spec)
}
