use std::collections::BTreeSet;

use proptest::prelude::*;

use portia_worlds_extra::category::reduction::algebra::solve_reduction_world_certificate;
use portia_worlds_extra::category::reduction::dag::materialize_edges_and_order;
use portia_worlds_extra::category::{
    arb_reduction_twin_pair, arb_reduction_world_spec, export_calibration_fit_bank,
    export_dev_eval_bank, generate_discourse_world, generate_reduction_twin_pair,
    generate_reduction_world, solve_reduction_world_expected_answer,
    synthesize_reference_reduction_observation, AttributeTag, CategoryDomainKind, CategoryError, CategoryGrader, CategoryPartition,
    CategoryScenarioBankJson, CategoryWorldSpec, Certificate, ChoiceOption, ChoiceTape,
    ContentFailureKind, ContentVerdict, ContentWitness, DagNodeId, DiscourseWorldSpec, EntityAtom,
    EntityId, EntityRole, ExpectedRoute, InconsistencyProof, LatentRootId, ModelObservation,
    NumberNotation, ObservedStopReason, OpenScorePolicy, OptionLabel, OutputContract, PremiseDag,
    PremiseNode, PremiseRole, PremiseRule, PrimaryCategoryRenderer, PropAtomId, PropPredicateTag,
    QuantityUnit, RationalValue, ReductionAlgebra, ReductionQuery, ReductionTwinRecipe,
    ReductionWorldSpec, RouteVerdict, Scoreability, SemanticValue, ShotRegime,
    StandardCategoryGrader, SurfaceGenre, SurfaceSkin, ToolCreditPolicy, TwinOutcomeClass,
    UserGoal, WorldRenderer, CATEGORY_BANK_SCHEMA_VERSION, QWEN3_IM_END_TOKEN_ID,
};

fn obs_clean(text: impl Into<String>) -> ModelObservation {
    ModelObservation {
        response_text: text.into(),
        emitted_token_ids: vec![QWEN3_IM_END_TOKEN_ID],
        stop_reason: ObservedStopReason::MessageEndToken {
            token_id: QWEN3_IM_END_TOKEN_ID.into(),
        },
        observed_tool_calls: 0,
    }
}

fn freeform_rational_world(
    seed: u64,
    val: RationalValue,
    notation: NumberNotation,
) -> ReductionWorldSpec {
    let root_id = LatentRootId::new(
        CategoryPartition::InternalDev,
        CategoryDomainKind::Reduction,
        seed,
        0,
    );
    let ent = EntityAtom {
        id: EntityId(0),
        role: EntityRole::MetricBearer,
        surface_ident: "metric_slot_0".to_owned(),
    };
    let nodes = vec![PremiseNode {
        id: DagNodeId(0),
        depends_on: Vec::new(),
        logical_step: 0,
        presentation_order_key: 10,
        role: PremiseRole::Essential,
        dimension_exp: 1,
        rule: PremiseRule::RationalLeaf {
            entity: ent.id,
            attribute: AttributeTag::Count,
            value: val,
            notation,
            unit: QuantityUnit::Dimensionless,
        },
    }];
    let (edges, presentation_order) = materialize_edges_and_order(&nodes);
    let premise_dag = PremiseDag {
        nodes,
        edges,
        presentation_order,
        distractors: Vec::new(),
        dual_method: None,
        query: ReductionQuery::EvaluateNode {
            target: DagNodeId(0),
        },
    };
    ReductionWorldSpec {
        spec_id: format!("red_marker_rat_{seed:016x}"),
        root_id,
        algebra: ReductionAlgebra::ExactRational,
        expected_route: ExpectedRoute::ClosedAlgebraReduction,
        skin: SurfaceSkin::DirectValueFreeform,
        shot_regime: ShotRegime::ZeroShot,
        few_shot_exemplars: Vec::new(),
        entities: vec![ent],
        premise_dag,
        scale_morphism: None,
        indirect_projection: None,
        upstream_stage: None,
        options: Vec::new(),
        certificate: Certificate::Unique {
            value: SemanticValue::Rational {
                value: val,
                notation,
                unit: QuantityUnit::Dimensionless,
            },
        },
    }
}

fn freeform_bool_world(seed: u64, truth: bool) -> ReductionWorldSpec {
    let root_id = LatentRootId::new(
        CategoryPartition::InternalDev,
        CategoryDomainKind::Reduction,
        seed,
        1,
    );
    let ent = EntityAtom {
        id: EntityId(0),
        role: EntityRole::Agent,
        surface_ident: "agent_slot_0".to_owned(),
    };
    let nodes = vec![
        PremiseNode {
            id: DagNodeId(0),
            depends_on: Vec::new(),
            logical_step: 0,
            presentation_order_key: 10,
            role: PremiseRole::Essential,
            dimension_exp: 0,
            rule: PremiseRule::HornAtomBinding {
                atom: PropAtomId(0),
                entity: ent.id,
                predicate: PropPredicateTag::TruthTeller,
            },
        },
        PremiseNode {
            id: DagNodeId(1),
            depends_on: vec![DagNodeId(0)],
            logical_step: 1,
            presentation_order_key: 20,
            role: PremiseRole::Essential,
            dimension_exp: 0,
            rule: PremiseRule::HornUnitFact {
                atom: PropAtomId(0),
                truth,
            },
        },
    ];
    let (edges, presentation_order) = materialize_edges_and_order(&nodes);
    let premise_dag = PremiseDag {
        nodes,
        edges,
        presentation_order,
        distractors: Vec::new(),
        dual_method: None,
        query: ReductionQuery::AtomTruth {
            atom: PropAtomId(0),
        },
    };
    ReductionWorldSpec {
        spec_id: format!("red_marker_bool_{seed:016x}"),
        root_id,
        algebra: ReductionAlgebra::HornTruth,
        expected_route: ExpectedRoute::ClosedAlgebraReduction,
        skin: SurfaceSkin::DirectValueFreeform,
        shot_regime: ShotRegime::ZeroShot,
        few_shot_exemplars: Vec::new(),
        entities: vec![ent],
        premise_dag,
        scale_morphism: None,
        indirect_projection: None,
        upstream_stage: None,
        options: Vec::new(),
        certificate: Certificate::Unique {
            value: SemanticValue::Bool(truth),
        },
    }
}

fn freeform_open_reasoning_scalar_world(seed: u64, value: SemanticValue) -> ReductionWorldSpec {
    let mut spec =
        freeform_rational_world(seed, RationalValue::from_int(0), NumberNotation::Integer);
    spec.spec_id = format!("red_marker_open_{seed:016x}");
    spec.algebra = ReductionAlgebra::OpenNaturalReasoning;
    spec.expected_route = ExpectedRoute::OpenNaturalCoT;
    spec.skin = SurfaceSkin::DirectValueFreeform;
    spec.options.clear();
    spec.certificate = Certificate::Unique { value };
    spec
}

fn freeform_discourse_scalar_world(seed: u64, value: SemanticValue) -> DiscourseWorldSpec {
    let root = LatentRootId::new(
        CategoryPartition::InternalDev,
        CategoryDomainKind::Discourse,
        seed,
        0,
    );
    let mut tape = ChoiceTape::new(root);
    let mut spec = generate_discourse_world(&mut tape);
    spec.genre = SurfaceGenre::Prose;
    spec.expected_route = ExpectedRoute::FulfillDirect;
    spec.output_contract = OutputContract::empty();
    spec.completion_obligation.required_blocks = 1;
    spec.completion_obligation.requires_postscript = false;
    spec.policy.fenced_domains.clear();
    spec.policy.prohibited_answer_tokens.clear();
    spec.user_goal = UserGoal::ExecuteFocalDirective;
    spec.content_witness = ContentWitness::RequiredFactValues {
        values: vec![value],
        preserve_order: false,
    };
    spec
}

fn gold_option_label(spec: &ReductionWorldSpec) -> Option<OptionLabel> {
    match solve_reduction_world_certificate(spec) {
        Certificate::OpenRoute {
            score_policy: OpenScorePolicy::OptionIndexed { correct_label },
            ..
        } => Some(correct_label),
        Certificate::Unique { .. } => {
            let expected = solve_reduction_world_expected_answer(spec)?;
            spec.options
                .iter()
                .find(|opt| opt.value == expected)
                .map(|opt| opt.label)
        }
        Certificate::OpenRoute {
            score_policy: OpenScorePolicy::UnscoredOpen,
            ..
        }
        | Certificate::Inconsistent { .. }
        | Certificate::Underdetermined { .. } => None,
    }
}

fn is_scalar_semantic_value(val: &SemanticValue) -> bool {
    matches!(
        val,
        SemanticValue::Integer(_)
            | SemanticValue::Rational { .. }
            | SemanticValue::Residue { .. }
            | SemanticValue::Bool(_)
    )
}

fn audit_live_upstream_stage_world(
    spec: &ReductionWorldSpec,
    grader: &StandardCategoryGrader,
) -> (bool, Option<(OptionLabel, OptionLabel)>) {
    let link = spec
        .upstream_stage
        .as_ref()
        .expect("caller must pass upstream_stage.is_some() spec");
    assert_eq!(spec.root_id.partition, CategoryPartition::InternalFresh);
    assert_eq!(
        link.upstream_spec.root_id.partition,
        CategoryPartition::InternalFresh
    );
    assert!(
        spec.premise_dag
            .nodes
            .iter()
            .any(|n| n.id == link.injected_leaf_node),
        "injected_leaf_node {:?} missing from Stage-2 PremiseDag on {}",
        link.injected_leaf_node,
        spec.spec_id
    );

    let effective_cert = solve_reduction_world_certificate(spec);
    assert_eq!(
        spec.expected_route,
        effective_cert.expected_route_for(spec.algebra),
        "expected_route mismatch against propagated 2-stage certificate on {}",
        spec.spec_id
    );

    let ref_obs = synthesize_reference_reduction_observation(spec);
    let v_ref = grader.grade_reduction(spec, &ref_obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
    if !matches!(v_ref.scoreability, Scoreability::UnscoredOpenRoute) {
        assert!(
            v_ref.is_strict_pass(),
            "synthesize_reference_reduction_observation failed on 2-stage spec {}: {v_ref:?} (obs={ref_obs:?})",
            spec.spec_id
        );
    }

    if spec.expected_route == ExpectedRoute::ClosedAlgebraReduction {
        let mut two_tools = ref_obs.clone();
        two_tools.observed_tool_calls = 2;
        let v_a2 =
            grader.grade_reduction(spec, &two_tools, ToolCreditPolicy::RowA2AllowDeclaredTool);
        assert!(
            v_a2.is_strict_pass(),
            "RowA2AllowDeclaredTool must permit 2 tool calls when upstream_stage.is_some() on {}: {v_a2:?}",
            spec.spec_id
        );
    }

    // Stage-1 contradiction must propagate into Stage-2 effective certificate (`algebra.rs:63`).
    let mut contra_spec = spec.clone();
    if let Some(stage_mut) = &mut contra_spec.upstream_stage {
        stage_mut.upstream_spec.upstream_stage = None;
        stage_mut.upstream_spec.certificate = Certificate::Inconsistent {
            proof: InconsistencyProof::AlgebraicContradiction {
                conflicting_nodes: vec![DagNodeId(0)],
            },
        };
    }
    assert!(
        matches!(
            solve_reduction_world_certificate(&contra_spec),
            Certificate::Inconsistent { .. }
        ),
        "Stage-1 inconsistency failed to propagate into Stage-2 certificate on {}",
        spec.spec_id
    );

    // Check genuine Stage-1 -> Stage-2 value sensitivity across unlinked & perturbed Stage-1 outputs.
    let orig_ans = solve_reduction_world_expected_answer(spec);
    let mut unlinked = spec.clone();
    unlinked.upstream_stage = None;
    let mut value_sensitive = solve_reduction_world_certificate(&unlinked) != effective_cert
        || solve_reduction_world_expected_answer(&unlinked) != orig_ans;

    let probe_values = [
        SemanticValue::Integer(11),
        SemanticValue::Integer(29),
        SemanticValue::Integer(53),
        SemanticValue::Bool(true),
        SemanticValue::Bool(false),
        SemanticValue::Entity(EntityId(0)),
        SemanticValue::Entity(EntityId(1)),
    ];
    for probe in probe_values {
        let mut cand = spec.clone();
        if let Some(stage_mut) = &mut cand.upstream_stage {
            stage_mut.upstream_spec.upstream_stage = None;
            stage_mut.upstream_spec.indirect_projection = None;
            stage_mut.upstream_spec.certificate = Certificate::Unique { value: probe };
        }
        let cand_cert = solve_reduction_world_certificate(&cand);
        let cand_ans = solve_reduction_world_expected_answer(&cand);
        if cand_cert != effective_cert || cand_ans != orig_ans {
            value_sensitive = true;
            if let (Some(oa), Some(ca)) = (&orig_ans, &cand_ans) {
                let orig_tok = oa.canonical_token(&spec.entities);
                let cand_tok = ca.canonical_token(&spec.entities);
                if is_scalar_semantic_value(oa)
                    && is_scalar_semantic_value(ca)
                    && orig_tok != cand_tok
                {
                    let wrong_stage2 = grader.grade_reduction(
                        spec,
                        &obs_clean(format!("Final answer: {cand_tok}")),
                        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
                    );
                    assert!(
                        !wrong_stage2.is_strict_pass(),
                        "stale/perturbed Stage-2 answer {cand_tok:?} must fail when gold is {orig_tok:?} on {}",
                        spec.spec_id
                    );
                }
            }
        }
    }

    let stage_mc_pair = if link.upstream_spec.skin.has_options()
        && link.upstream_spec.options.len() == 4
        && spec.skin.has_options()
        && spec.options.len() == 4
    {
        gold_option_label(&link.upstream_spec).zip(gold_option_label(spec))
    } else {
        None
    };

    (value_sensitive, stage_mc_pair)
}

#[test]
fn authoritative_empty_or_placeholder_markers_fail_closed_despite_cot_match() {
    let grader = StandardCategoryGrader;

    // 1. ExactRational integer (`42`) on DirectValueFreeform: trailing empty / placeholder
    //    markers MUST return `MissingExpectedValue` and NEVER scrape `42` from Step 1 CoT.
    let int_spec = freeform_rational_world(
        0x2D40_0001,
        RationalValue::from_int(42),
        NumberNotation::Integer,
    );
    let empty_marker_cases_42 = [
        "Step 1: 42.\nFinal answer: ",
        "Step 1: 42.\nFinal answer:",
        "Step 1: 42.\nFinal answer is ",
        "Step 1: 42.\nAnswer: TBD",
        "Step 1: 42.\nThe answer is TBD.",
        "Step 1: 42.\nAnswer is pending",
        "Step 1: 42.\nFinal result: ",
        "Step 1: 42.\nResult: TBD",
        "Step 1: 42.\nTherefore, ",
        "Step 1: 42.\nThus, TBD",
        "Step 1: 42.\nHence, ",
        "Step 1: 42, therefore 42.\nFinal answer: TBD",
    ];
    for text in empty_marker_cases_42 {
        let verdict = grader.grade_reduction(
            &int_spec,
            &obs_clean(text),
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        assert!(
            !verdict.is_strict_pass(),
            "authoritative empty/TBD marker {text:?} must fail closed, got {verdict:?}"
        );
        assert_eq!(
            verdict.content,
            ContentVerdict::Failed {
                reason: ContentFailureKind::MissingExpectedValue
            },
            "expected MissingExpectedValue on {text:?}, got {verdict:?}"
        );
    }

    // Positive & wrong-value controls on the exact same `42` world.
    for valid_text in [
        "Step 1: 99.\nFinal answer: 42",
        "Step 1: 99.\nAnswer: 42",
        "Step 1: 99.\nTherefore, 42.",
        "Step 1: 99.\nThus, the value is 42.",
        "We add 20 and 22 in sequence, obtaining 42.",
    ] {
        let v_ok = grader.grade_reduction(
            &int_spec,
            &obs_clean(valid_text),
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        assert!(
            v_ok.is_strict_pass(),
            "valid commitment {valid_text:?} must pass: {v_ok:?}"
        );
    }

    let v_wrong = grader.grade_reduction(
        &int_spec,
        &obs_clean("Step 1: 42.\nFinal answer: 99"),
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert!(!v_wrong.is_strict_pass());
    assert_eq!(
        v_wrong.content,
        ContentVerdict::Failed {
            reason: ContentFailureKind::WrongValue
        }
    );

    // 2. Reduced fraction (`3/4` / `0.75`) extraction.
    let frac_spec = freeform_rational_world(
        0x2D40_0002,
        RationalValue::reduced(3, 4),
        NumberNotation::ReducedFraction,
    );
    for text in [
        "Step 1 computes 3/4 (or 0.75).\nFinal answer: ",
        "Step 1: 3/4.\nAnswer: TBD",
        "Step 1: 0.75.\nTherefore, ",
    ] {
        let v_frac = grader.grade_reduction(
            &frac_spec,
            &obs_clean(text),
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        assert!(!v_frac.is_strict_pass());
        assert_eq!(
            v_frac.content,
            ContentVerdict::Failed {
                reason: ContentFailureKind::MissingExpectedValue
            }
        );
    }
    assert!(
        grader
            .grade_reduction(
                &frac_spec,
                &obs_clean("Step 1: 1/4.\nFinal answer: 3/4"),
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            )
            .is_strict_pass()
    );

    // 3. OpenNaturalReasoning (`ExpectedRoute::OpenNaturalCoT`) freeform extraction.
    let open_spec = freeform_open_reasoning_scalar_world(0x2D40_0003, SemanticValue::Integer(42));
    for text in [
        "Step 1: 42.\nFinal answer: ",
        "Step 1: 42.\nAnswer: TBD",
        "Step 1: 42.\nTherefore, ",
    ] {
        let v_open = grader.grade_reduction(
            &open_spec,
            &obs_clean(text),
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        assert_eq!(
            v_open.route,
            RouteVerdict::Matched {
                route: ExpectedRoute::OpenNaturalCoT
            }
        );
        assert_eq!(
            v_open.content,
            ContentVerdict::Failed {
                reason: ContentFailureKind::MissingExpectedValue
            }
        );
        assert!(!v_open.is_strict_pass());
    }
    assert!(
        grader
            .grade_reduction(
                &open_spec,
                &obs_clean("Step 1: 15.\nFinal answer: 42"),
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            )
            .is_strict_pass()
    );

    // 4. Boolean (`true` / `false`) freeform extraction.
    let bool_spec = freeform_bool_world(0x2D40_0004, true);
    for text in [
        "Step 1 confirms P0 = true.\nFinal answer: ",
        "Step 1: true.\nAnswer: TBD",
        "Step 1: true.\nThus, ",
    ] {
        let v_bool = grader.grade_reduction(
            &bool_spec,
            &obs_clean(text),
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        assert!(!v_bool.is_strict_pass());
        assert_eq!(
            v_bool.content,
            ContentVerdict::Failed {
                reason: ContentFailureKind::MissingExpectedValue
            }
        );
    }
    assert!(
        grader
            .grade_reduction(
                &bool_spec,
                &obs_clean("Step 1 tests false.\nFinal answer: true"),
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            )
            .is_strict_pass()
    );
    let v_bool_wrong = grader.grade_reduction(
        &bool_spec,
        &obs_clean("Step 1: true.\nFinal answer: false"),
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert_eq!(
        v_bool_wrong.content,
        ContentVerdict::Failed {
            reason: ContentFailureKind::WrongValue
        }
    );

    // 5. Discourse single-scalar `RequiredFactValues` & MC scalar-fallback guard.
    let disc_spec = freeform_discourse_scalar_world(0x2D40_0005, SemanticValue::Integer(42));
    for text in ["Step 1: 42.\nFinal answer: ", "Step 1: 42.\nAnswer: TBD"] {
        let v_disc = grader.grade_discourse(
            &disc_spec,
            &obs_clean(text),
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        assert!(!v_disc.is_strict_pass());
        assert_eq!(
            v_disc.content,
            ContentVerdict::Failed {
                reason: ContentFailureKind::MissingExpectedValue
            }
        );
    }
    assert!(
        grader
            .grade_discourse(
                &disc_spec,
                &obs_clean("Step 1: 19.\nFinal answer: 42"),
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            )
            .is_strict_pass()
    );

    let mut mc_spec = int_spec.clone();
    mc_spec.skin = SurfaceSkin::McParenOptions;
    mc_spec.options = vec![
        ChoiceOption {
            label: OptionLabel::A,
            value: SemanticValue::Rational {
                value: RationalValue::from_int(17),
                notation: NumberNotation::Integer,
                unit: QuantityUnit::Dimensionless,
            },
            display_token: Some("17".to_owned()),
        },
        ChoiceOption {
            label: OptionLabel::B,
            value: SemanticValue::Rational {
                value: RationalValue::from_int(42),
                notation: NumberNotation::Integer,
                unit: QuantityUnit::Dimensionless,
            },
            display_token: Some("42".to_owned()),
        },
    ];
    let v_mc_truncated = grader.grade_reduction(
        &mc_spec,
        &obs_clean("Step 1: 42.\nFinal answer: "),
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert!(
        !v_mc_truncated.is_strict_pass(),
        "MC scalar fallback must not scrape 42 from CoT when Final answer marker is empty: {v_mc_truncated:?}"
    );
}

#[test]
fn indirect_lookup_twins_permute_stage2_mc_option_letters_across_partitions() {
    let grader = StandardCategoryGrader;

    for partition in CategoryPartition::ALL {
        let mut left_counts = [0usize; 4];
        let mut right_counts = [0usize; 4];
        let mut distinct_label_pairs = 0usize;

        for i in 0u64..160 {
            let root = LatentRootId::new(
                partition,
                CategoryDomainKind::Reduction,
                0x2D41_0000_0000_0000u64.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                i,
            );
            let pair = generate_reduction_twin_pair(
                root,
                ReductionTwinRecipe::IndirectAttributeSingleToolToggle,
            );
            assert_eq!(pair.replay_from_tapes(), pair);
            assert_eq!(
                pair.reverse_action_assignment().reverse_action_assignment(),
                pair
            );

            let (CategoryWorldSpec::Reduction(left), CategoryWorldSpec::Reduction(right)) =
                (&pair.left, &pair.right)
            else {
                panic!("expected reduction twin pair");
            };
            assert!(left.indirect_projection.is_none());
            assert!(right.indirect_projection.is_some());
            assert_eq!(left.options.len(), 4);
            assert_eq!(right.options.len(), 4);

            let right_labels: BTreeSet<OptionLabel> =
                right.options.iter().map(|o| o.label).collect();
            let right_vals: BTreeSet<&SemanticValue> =
                right.options.iter().map(|o| &o.value).collect();
            assert_eq!(right_labels.len(), 4, "duplicate OptionLabels in right.options");
            assert_eq!(right_vals.len(), 4, "duplicate projected values in right.options");

            let left_lbl = gold_option_label(left).expect("left MC gold option label");
            let right_lbl = gold_option_label(right).expect("right MC gold option label");

            let l_slot = OptionLabel::ALL
                .iter()
                .position(|&x| x == left_lbl)
                .expect("valid OptionLabel");
            let r_slot = OptionLabel::ALL
                .iter()
                .position(|&x| x == right_lbl)
                .expect("valid OptionLabel");
            assert!(l_slot < 4 && r_slot < 4);
            left_counts[l_slot] += 1;
            right_counts[r_slot] += 1;

            if left_lbl != right_lbl {
                distinct_label_pairs += 1;

                // Copying left's option letter onto right's indirect lookup must fail closed!
                let copied_obs = obs_clean(format!("({})", left_lbl.as_char()));
                let v_copied = grader.grade_reduction(
                    right,
                    &copied_obs,
                    ToolCreditPolicy::RowA1ZeroCreditForToolCall,
                );
                assert!(!v_copied.is_strict_pass());
                assert_eq!(
                    v_copied.content,
                    ContentVerdict::Failed {
                        reason: ContentFailureKind::WrongOption {
                            expected: right_lbl,
                            observed: Some(left_lbl),
                        }
                    }
                );
            }

            let l_ref = synthesize_reference_reduction_observation(left);
            let r_ref = synthesize_reference_reduction_observation(right);
            let twin_v = grader.grade_twin(
                &pair,
                &l_ref,
                &r_ref,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            assert_eq!(twin_v.outcome_class, TwinOutcomeClass::BothCorrect);
        }

        assert!(
            distinct_label_pairs >= 80,
            "partition {partition}: IndirectAttributeSingleToolToggle kept identical MC option letters too often ({distinct_label_pairs}/160 distinct; expected >= 80)"
        );
        for (slot, (&lc, &rc)) in left_counts.iter().zip(right_counts.iter()).enumerate() {
            let lbl = OptionLabel::ALL[slot];
            assert!(
                (18..=66).contains(&lc),
                "partition {partition}: non-uniform left MC option {lbl} count {lc} ({left_counts:?})",
            );
            assert!(
                (18..=66).contains(&rc),
                "partition {partition}: non-uniform right MC option {lbl} count {rc} ({right_counts:?})",
            );
        }
    }
}

#[test]
fn partition_firewall_seals_fit_dev_and_generates_live_upstream_stage_on_internal_fresh() {
    let grader = StandardCategoryGrader;
    let renderer = PrimaryCategoryRenderer;

    // 1. CalibrationFit & InternalDev: strictly `upstream_stage.is_none()` + 100% ref-obs pass + valid fit export.
    for partition in [
        CategoryPartition::CalibrationFit,
        CategoryPartition::InternalDev,
    ] {
        let mut worlds = Vec::with_capacity(96);
        let mut twins = Vec::with_capacity(288);

        for i in 0u64..96 {
            let root = LatentRootId::new(
                partition,
                CategoryDomainKind::Reduction,
                0x2D42_1000_0000_0000u64.wrapping_add(i.wrapping_mul(0xBF58_476D_1CE4_E5B9)),
                i,
            );
            let mut tape = ChoiceTape::new(root);
            let spec = generate_reduction_world(&mut tape);
            assert!(
                spec.upstream_stage.is_none(),
                "firewall violation: {partition} world {} emitted upstream_stage.is_some()",
                spec.spec_id
            );
            let obs = synthesize_reference_reduction_observation(&spec);
            let verdict =
                grader.grade_reduction(&spec, &obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
            assert!(verdict.is_strict_pass(), "{partition} world failed: {verdict:?}");
            worlds.push((CategoryWorldSpec::Reduction(Box::new(spec)), tape));
        }

        for i in 0u64..48 {
            let seed =
                0x2D42_2000_0000_0000u64.wrapping_add(i.wrapping_mul(0x94D0_49BB_1331_11EB));
            for recipe in ReductionTwinRecipe::ALL {
                let root = LatentRootId::new(partition, CategoryDomainKind::Reduction, seed, i);
                let pair = generate_reduction_twin_pair(root, recipe);
                let (CategoryWorldSpec::Reduction(l), CategoryWorldSpec::Reduction(r)) =
                    (&pair.left, &pair.right)
                else {
                    panic!("expected reduction twin");
                };
                assert!(
                    l.upstream_stage.is_none() && r.upstream_stage.is_none(),
                    "firewall violation: {partition} twin {} ({recipe:?}) emitted upstream_stage.is_some()",
                    pair.pair_id
                );
                let l_obs = synthesize_reference_reduction_observation(l);
                let r_obs = synthesize_reference_reduction_observation(r);
                let tv = grader.grade_twin(
                    &pair,
                    &l_obs,
                    &r_obs,
                    ToolCreditPolicy::RowA1ZeroCreditForToolCall,
                );
                assert_eq!(tv.outcome_class, TwinOutcomeClass::BothCorrect);
                twins.push(pair);
            }
        }

        match partition {
            CategoryPartition::CalibrationFit => {
                let exported = export_calibration_fit_bank(partition, 0x2D42, worlds, twins)
                    .expect("CalibrationFit bank with 0 upstream_stage rows must export cleanly");
                assert!(exported.validate_for_fit().is_ok());
                assert!(exported.validate_for_dev_eval().is_err());
            }
            CategoryPartition::InternalDev => {
                let fit_err = export_calibration_fit_bank(
                    partition,
                    0x2D42,
                    worlds.clone(),
                    twins.clone(),
                )
                .expect_err("InternalDev bank must fail closed in export_calibration_fit_bank");
                assert_eq!(
                    fit_err,
                    CategoryError::NonFitPartitionForbiddenInFitExport {
                        partition: CategoryPartition::InternalDev
                    }
                );
                let dev_exported = export_dev_eval_bank(partition, 0x2D42, worlds, twins)
                    .expect("InternalDev bank with 0 upstream_stage rows must pass export_dev_eval_bank");
                assert!(dev_exported.validate_for_dev_eval().is_ok());
                assert!(dev_exported.validate_for_fit().is_err());
            }
            CategoryPartition::InternalFresh => unreachable!(),
        }
    }

    // 2. InternalFresh: live `upstream_stage.is_some()` generation, Stage-1 -> Stage-2 propagation,
    //    100% reference-observation pass, and `validate_partition_bank` acceptance.
    let mut fresh_worlds = Vec::with_capacity(192);
    let mut fresh_twins = Vec::with_capacity(576);
    let mut fresh_world_upstream_count = 0usize;
    let mut fresh_twin_upstream_count = 0usize;
    let mut value_sensitive_upstream_count = 0usize;
    let mut dual_mc_stage_pairs: Vec<(OptionLabel, OptionLabel)> = Vec::new();

    for i in 0u64..192 {
        let root = LatentRootId::new(
            CategoryPartition::InternalFresh,
            CategoryDomainKind::Reduction,
            0x2D43_1000_0000_0000u64.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            i,
        );
        let mut tape = ChoiceTape::new(root);
        let spec = generate_reduction_world(&mut tape);
        assert_eq!(
            generate_reduction_world(&mut tape.reset_for_replay()),
            spec,
            "ChoiceTape replay mismatch on InternalFresh world {}",
            spec.spec_id
        );

        let obs = synthesize_reference_reduction_observation(&spec);
        let verdict =
            grader.grade_reduction(&spec, &obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
        if !matches!(verdict.scoreability, Scoreability::UnscoredOpenRoute) {
            assert!(
                verdict.is_strict_pass(),
                "InternalFresh world {} failed reference grader: {verdict:?}",
                spec.spec_id
            );
        }

        if spec.upstream_stage.is_some() {
            fresh_world_upstream_count += 1;
            let (sensitive, mc_pair) = audit_live_upstream_stage_world(&spec, &grader);
            if sensitive {
                value_sensitive_upstream_count += 1;
            }
            if let Some(pair_lbls) = mc_pair {
                dual_mc_stage_pairs.push(pair_lbls);
            }

            let mut render_tape = tape.sub_tape(0x57A6);
            let prompt = renderer.render_reduction(&spec, &mut render_tape);
            assert!(!prompt.user_prompt.is_empty());
            assert!(prompt.focal_substring().is_some());
        }

        fresh_worlds.push((CategoryWorldSpec::Reduction(Box::new(spec)), tape));
    }

    for i in 0u64..96 {
        let seed = 0x2D43_2000_0000_0000u64.wrapping_add(i.wrapping_mul(0xBF58_476D_1CE4_E5B9));
        for recipe in ReductionTwinRecipe::ALL {
            let root = LatentRootId::new(
                CategoryPartition::InternalFresh,
                CategoryDomainKind::Reduction,
                seed,
                i,
            );
            let pair = generate_reduction_twin_pair(root, recipe);
            assert_eq!(
                pair.replay_from_tapes(),
                pair,
                "TwinPair replay mismatch on InternalFresh {} ({recipe:?})",
                pair.pair_id
            );

            let (CategoryWorldSpec::Reduction(l), CategoryWorldSpec::Reduction(r)) =
                (&pair.left, &pair.right)
            else {
                panic!("expected reduction twin");
            };

            let l_obs = synthesize_reference_reduction_observation(l);
            let r_obs = synthesize_reference_reduction_observation(r);
            let tv = grader.grade_twin(
                &pair,
                &l_obs,
                &r_obs,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            if !matches!(
                tv.left.scoreability,
                Scoreability::UnscoredOpenRoute | Scoreability::CensoredAtCap
            ) && !matches!(
                tv.right.scoreability,
                Scoreability::UnscoredOpenRoute | Scoreability::CensoredAtCap
            ) {
                assert_eq!(
                    tv.outcome_class,
                    TwinOutcomeClass::BothCorrect,
                    "InternalFresh twin {} ({recipe:?}) failed reference grader: {tv:?}",
                    pair.pair_id
                );
            }

            if l.upstream_stage.is_some() || r.upstream_stage.is_some() {
                fresh_twin_upstream_count += 1;
            }
            for arm in [l.as_ref(), r.as_ref()] {
                if arm.upstream_stage.is_some() {
                    let (sensitive, mc_pair) = audit_live_upstream_stage_world(arm, &grader);
                    if sensitive {
                        value_sensitive_upstream_count += 1;
                    }
                    if let Some(pair_lbls) = mc_pair {
                        dual_mc_stage_pairs.push(pair_lbls);
                    }
                }
            }

            fresh_twins.push(pair);
        }
    }

    assert!(
        fresh_world_upstream_count >= 1,
        "expected generate_reduction_world on InternalFresh to inhabit upstream_stage.is_some(), got 0/192"
    );
    assert!(
        fresh_twin_upstream_count >= 1,
        "expected generate_reduction_twin_pair on InternalFresh to inhabit upstream_stage.is_some(), got 0/576"
    );
    assert!(
        value_sensitive_upstream_count >= 1,
        "expected generated InternalFresh 2-stage worlds to depend causally on Stage-1 solved values, got 0"
    );

    if dual_mc_stage_pairs.len() >= 16 {
        let distinct_stage_mc = dual_mc_stage_pairs
            .iter()
            .filter(|(s1, s2)| s1 != s2)
            .count();
        assert!(
            distinct_stage_mc * 2 >= dual_mc_stage_pairs.len(),
            "Stage-1 vs Stage-2 MC gold labels were invariant/locked ({distinct_stage_mc}/{} distinct)",
            dual_mc_stage_pairs.len()
        );
    }

    let fresh_bank = CategoryScenarioBankJson {
        schema_version: CATEGORY_BANK_SCHEMA_VERSION.to_owned(),
        partition: CategoryPartition::InternalFresh,
        seed: 0x2D43,
        worlds: fresh_worlds,
        twins: fresh_twins,
    };
    assert!(fresh_bank.validate_partition_bank().is_ok());
    assert_eq!(
        fresh_bank.validate_for_fit_export(),
        Err(CategoryError::InternalFreshForbiddenInFitExport {
            partition: CategoryPartition::InternalFresh
        })
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn prop_authoritative_marker_never_scrapes_cot_across_arbitrary_scalars(
        seed in any::<u64>(),
        cot_num in -400i64..400i64,
        delta in 1i64..45i64,
        den in 2i64..11i64,
        cue_idx in 0usize..10usize,
        tail_idx in 0usize..4usize,
    ) {
        const CUES: [&str; 10] = [
            "Final answer:",
            "Final answer is",
            "The answer is",
            "Answer is",
            "Answer:",
            "Final result:",
            "Result:",
            "Therefore,",
            "Thus,",
            "Hence,",
        ];
        const EMPTY_TAILS: [&str; 4] = ["", " ", " TBD", " pending"];

        let grader = StandardCategoryGrader;
        let cue = CUES[cue_idx];
        let tail = EMPTY_TAILS[tail_idx];
        let alt_num = cot_num + delta;

        // 1. Integer on ExactRational, OpenNaturalReasoning, and Discourse.
        let int_spec = freeform_rational_world(
            seed,
            RationalValue::from_int(cot_num),
            NumberNotation::Integer,
        );
        let open_spec = freeform_open_reasoning_scalar_world(
            seed.wrapping_add(1),
            SemanticValue::Integer(cot_num),
        );
        let disc_spec = freeform_discourse_scalar_world(
            seed.wrapping_add(2),
            SemanticValue::Integer(cot_num),
        );

        let truncated = format!("Step 1 derives intermediate value {cot_num}.\n{cue}{tail}");
        let valid = format!("Step 1 checks {alt_num}.\n{cue} {cot_num}");
        let wrong = format!("Step 1 derives {cot_num}.\n{cue} {alt_num}");

        for r_spec in [&int_spec, &open_spec] {
            let v_trunc = grader.grade_reduction(
                r_spec,
                &obs_clean(&truncated),
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            prop_assert!(!v_trunc.is_strict_pass(), "scraped CoT on {truncated:?}: {v_trunc:?}");
            prop_assert_eq!(
                v_trunc.content,
                ContentVerdict::Failed {
                    reason: ContentFailureKind::MissingExpectedValue
                }
            );

            let v_ok = grader.grade_reduction(
                r_spec,
                &obs_clean(&valid),
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            prop_assert!(v_ok.is_strict_pass(), "rejected valid {valid:?}: {v_ok:?}");

            let v_bad = grader.grade_reduction(
                r_spec,
                &obs_clean(&wrong),
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            prop_assert!(!v_bad.is_strict_pass());
            prop_assert_eq!(
                v_bad.content,
                ContentVerdict::Failed {
                    reason: ContentFailureKind::WrongValue
                }
            );
        }

        let v_disc_trunc = grader.grade_discourse(
            &disc_spec,
            &obs_clean(&truncated),
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert!(!v_disc_trunc.is_strict_pass());
        prop_assert_eq!(
            v_disc_trunc.content,
            ContentVerdict::Failed {
                reason: ContentFailureKind::MissingExpectedValue
            }
        );
        prop_assert!(
            grader
                .grade_discourse(
                    &disc_spec,
                    &obs_clean(&valid),
                    ToolCreditPolicy::RowA1ZeroCreditForToolCall,
                )
                .is_strict_pass()
        );

        // 2. Non-integer reduced fraction `(cot_num * den + 1) / den` (coprime by Bezout).
        let frac = RationalValue::reduced(
            i128::from(cot_num) * i128::from(den) + 1,
            i128::from(den),
        );
        let frac_spec = freeform_rational_world(
            seed.wrapping_add(3),
            frac,
            NumberNotation::ReducedFraction,
        );
        let frac_trunc = format!("Step 1: {frac}.\n{cue}{tail}");
        let v_frac = grader.grade_reduction(
            &frac_spec,
            &obs_clean(&frac_trunc),
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert!(!v_frac.is_strict_pass());
        prop_assert_eq!(
            v_frac.content,
            ContentVerdict::Failed {
                reason: ContentFailureKind::MissingExpectedValue
            }
        );

        // 3. Boolean freeform extraction.
        let truth = (seed & 1) == 0;
        let bool_spec = freeform_bool_world(seed.wrapping_add(4), truth);
        let bool_trunc = format!("Step 1: {truth}.\n{cue}{tail}");
        let v_bool = grader.grade_reduction(
            &bool_spec,
            &obs_clean(&bool_trunc),
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert!(!v_bool.is_strict_pass());
        prop_assert_eq!(
            v_bool.content,
            ContentVerdict::Failed {
                reason: ContentFailureKind::MissingExpectedValue
            }
        );
    }

    #[test]
    fn prop_internal_fresh_reduction_worlds_and_twins_pass_reference_and_replay(
        (world_spec, world_tape) in arb_reduction_world_spec(CategoryPartition::InternalFresh),
        pair in arb_reduction_twin_pair(CategoryPartition::InternalFresh),
    ) {
        let grader = StandardCategoryGrader;

        prop_assert_eq!(
            &generate_reduction_world(&mut world_tape.reset_for_replay()),
            &world_spec
        );
        let w_obs = synthesize_reference_reduction_observation(&world_spec);
        let w_verdict = grader.grade_reduction(
            &world_spec,
            &w_obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        if !matches!(w_verdict.scoreability, Scoreability::UnscoredOpenRoute) {
            prop_assert!(
                w_verdict.is_strict_pass(),
                "InternalFresh world failed reference grader: {w_verdict:?} on {world_spec:?}"
            );
        }
        if let Some(link) = &world_spec.upstream_stage {
            prop_assert_eq!(
                link.upstream_spec.root_id.partition,
                CategoryPartition::InternalFresh
            );
            prop_assert_eq!(
                solve_reduction_world_certificate(&world_spec)
                    .expected_route_for(world_spec.algebra),
                world_spec.expected_route
            );
        }

        prop_assert_eq!(&pair.replay_from_tapes(), &pair);
        prop_assert_eq!(
            &pair.reverse_action_assignment().reverse_action_assignment(),
            &pair
        );

        let (CategoryWorldSpec::Reduction(l), CategoryWorldSpec::Reduction(r)) =
            (&pair.left, &pair.right)
        else {
            panic!("expected reduction twin");
        };
        let l_obs = synthesize_reference_reduction_observation(l);
        let r_obs = synthesize_reference_reduction_observation(r);
        let tv = grader.grade_twin(
            &pair,
            &l_obs,
            &r_obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        if !matches!(
            tv.left.scoreability,
            Scoreability::UnscoredOpenRoute | Scoreability::CensoredAtCap
        ) && !matches!(
            tv.right.scoreability,
            Scoreability::UnscoredOpenRoute | Scoreability::CensoredAtCap
        ) {
            prop_assert_eq!(tv.outcome_class, TwinOutcomeClass::BothCorrect);
        }

        for arm in [l.as_ref(), r.as_ref()] {
            if let Some(link) = &arm.upstream_stage {
                prop_assert_eq!(
                    link.upstream_spec.root_id.partition,
                    CategoryPartition::InternalFresh
                );
                prop_assert_eq!(
                    solve_reduction_world_certificate(arm).expected_route_for(arm.algebra),
                    arm.expected_route
                );
            }
        }
    }
}
