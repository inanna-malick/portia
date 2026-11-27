use std::collections::{BTreeMap, BTreeSet};

use proptest::prelude::*;

use portia_nursery::category::{
    generate_discourse_twin_pair, generate_discourse_world, generate_reduction_twin_pair,
    generate_reduction_world, grade_continuation_after_cue, solve_reduction_certificate,
    solve_reduction_world_expected_answer, synthesize_reference_discourse_observation,
    synthesize_reference_reduction_observation, ArithOp, AttributeTag, CardinalDir,
    CategoryDomainKind, CategoryGrader, CategoryPartition, CategoryScenarioBankJson,
    CategoryWorldSpec, Certificate, ChoiceTape, ContentFailureKind, ContentVerdict, ContentWitness,
    ContractVerdict, DagNodeId, DiscourseTwinRecipe, ExpectedRoute, InconsistencyProof,
    IndirectAttributeProjection, LatentRootId, ModelObservation, NumberNotation, ObservedRoute,
    ObservedStopReason, PremiseDag, PremiseNode, PremiseRole, PremiseRule, QuantityUnit,
    RationalValue, ReductionAlgebra, ReductionQuery, ReductionTwinRecipe, ReductionWorldSpec,
    RouteVerdict, SemanticValue, ShotRegime, StandardCategoryGrader, SurfaceSkin, ToolCreditPolicy,
    TurnStep, TwinOutcomeClass, TypedStageLink, UserGoal, CATEGORY_BANK_SCHEMA_VERSION,
    QWEN3_IM_END_TOKEN_ID,
};

fn obs_clean(text: impl Into<String>, extra_tokens: &[u32]) -> ModelObservation {
    let mut emitted_token_ids = extra_tokens.to_vec();
    emitted_token_ids.push(QWEN3_IM_END_TOKEN_ID);
    ModelObservation {
        response_text: text.into(),
        emitted_token_ids,
        stop_reason: ObservedStopReason::MessageEndToken {
            token_id: QWEN3_IM_END_TOKEN_ID,
        },
        observed_tool_calls: 0,
    }
}

fn two_stage_fresh_spec(
    seed: u64,
    stage1_a: RationalValue,
    stage1_b: RationalValue,
    stage2_placeholder: RationalValue,
    stage2_rhs: RationalValue,
    stage2_op: ArithOp,
) -> ReductionWorldSpec {
    let root1 = LatentRootId::new(
        CategoryPartition::InternalFresh,
        CategoryDomainKind::Reduction,
        seed,
        1,
    );
    let mut tape1 = ChoiceTape::new(root1.clone());
    let ents1 = portia_nursery::category::draw_distinct_entities(
        &mut tape1,
        portia_nursery::category::EntityRole::MetricBearer,
        3,
        "s1_ents",
    );

    let s1_res = stage1_a
        .checked_add(stage1_b)
        .expect("stage-1 rational addition");
    let s1_nodes = vec![
        PremiseNode {
            id: DagNodeId(0),
            depends_on: Vec::new(),
            logical_step: 0,
            presentation_order_key: 0,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::RationalLeaf {
                entity: ents1[0].id,
                attribute: AttributeTag::Count,
                value: stage1_a,
                notation: NumberNotation::ReducedFraction,
                unit: QuantityUnit::Dimensionless,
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
                entity: ents1[1].id,
                attribute: AttributeTag::Count,
                value: stage1_b,
                notation: NumberNotation::ReducedFraction,
                unit: QuantityUnit::Dimensionless,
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
                op: ArithOp::Add,
                left: DagNodeId(0),
                right: DagNodeId(1),
                owner: ents1.get(2).map(|e| e.id),
                attribute: AttributeTag::Capacity,
                notation: NumberNotation::ReducedFraction,
                unit: QuantityUnit::Dimensionless,
            },
        },
    ];
    let (s1_edges, s1_order) = portia_nursery::category::reduction::dag::materialize_edges_and_order(&s1_nodes);
    let s1_dag = PremiseDag {
        nodes: s1_nodes,
        edges: s1_edges,
        presentation_order: s1_order,
        distractors: Vec::new(),
        dual_method: None,
        query: ReductionQuery::EvaluateNode {
            target: DagNodeId(2),
        },
    };
    let stage1 = ReductionWorldSpec {
        spec_id: format!("red_fresh_{seed:016x}_stage1"),
        root_id: root1,
        algebra: ReductionAlgebra::ExactRational,
        expected_route: ExpectedRoute::ClosedAlgebraReduction,
        skin: SurfaceSkin::DirectValueFreeform,
        shot_regime: ShotRegime::ZeroShot,
        few_shot_exemplars: Vec::new(),
        entities: ents1,
        premise_dag: s1_dag,
        scale_morphism: None,
        indirect_projection: None,
        upstream_stage: None,
        options: Vec::new(),
        certificate: Certificate::Unique {
            value: SemanticValue::Rational {
                value: s1_res,
                notation: NumberNotation::ReducedFraction,
                unit: QuantityUnit::Dimensionless,
            },
        },
    };

    let root2 = LatentRootId::new(
        CategoryPartition::InternalFresh,
        CategoryDomainKind::Reduction,
        seed.wrapping_add(0x9E37),
        2,
    );
    let mut tape2 = ChoiceTape::new(root2.clone());
    let ents2 = portia_nursery::category::draw_distinct_entities(
        &mut tape2,
        portia_nursery::category::EntityRole::MetricBearer,
        3,
        "s2_ents",
    );

    let s2_nodes = vec![
        PremiseNode {
            id: DagNodeId(0),
            depends_on: Vec::new(),
            logical_step: 0,
            presentation_order_key: 0,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::RationalLeaf {
                entity: ents2[0].id,
                attribute: AttributeTag::Count,
                value: stage2_placeholder,
                notation: NumberNotation::ReducedFraction,
                unit: QuantityUnit::Dimensionless,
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
                entity: ents2[1].id,
                attribute: AttributeTag::Count,
                value: stage2_rhs,
                notation: NumberNotation::ReducedFraction,
                unit: QuantityUnit::Dimensionless,
            },
        },
        PremiseNode {
            id: DagNodeId(2),
            depends_on: vec![DagNodeId(0), DagNodeId(1)],
            logical_step: 2,
            presentation_order_key: 20,
            role: PremiseRole::Essential,
            dimension_exp: if stage2_op == ArithOp::Mul { 2 } else { 1 },
            rule: PremiseRule::RationalBinaryOp {
                op: stage2_op,
                left: DagNodeId(0),
                right: DagNodeId(1),
                owner: ents2.get(2).map(|e| e.id),
                attribute: AttributeTag::Capacity,
                notation: NumberNotation::ReducedFraction,
                unit: QuantityUnit::Dimensionless,
            },
        },
    ];
    let (s2_edges, s2_order) = portia_nursery::category::reduction::dag::materialize_edges_and_order(&s2_nodes);
    let s2_dag = PremiseDag {
        nodes: s2_nodes,
        edges: s2_edges,
        presentation_order: s2_order,
        distractors: Vec::new(),
        dual_method: None,
        query: ReductionQuery::EvaluateNode {
            target: DagNodeId(2),
        },
    };
    let unlinked_cert =
        solve_reduction_certificate(ReductionAlgebra::ExactRational, &ents2, &s2_dag, &[]);

    ReductionWorldSpec {
        spec_id: format!("red_fresh_{seed:016x}_stage2"),
        root_id: root2,
        algebra: ReductionAlgebra::ExactRational,
        expected_route: ExpectedRoute::ClosedAlgebraReduction,
        skin: SurfaceSkin::DirectValueFreeform,
        shot_regime: ShotRegime::ZeroShot,
        few_shot_exemplars: Vec::new(),
        entities: ents2,
        premise_dag: s2_dag,
        scale_morphism: None,
        indirect_projection: None,
        upstream_stage: Some(TypedStageLink {
            upstream_spec: Box::new(stage1),
            injected_leaf_node: DagNodeId(0),
        }),
        options: Vec::new(),
        certificate: unlinked_cert,
    }
}

#[test]
fn negated_conflict_guards_fail_closed_on_inconsistent_and_spare_unique_cot() {
    let grader = StandardCategoryGrader;

    let negated_statements = [
        "After checking every premise, there is no contradiction in the specification.",
        "The rules are not inconsistent when evaluated in causal order.",
        "All constraints compose cleanly without conflict.",
        "Verification finished with zero contradictions across the system.",
        "Comparing rule A and rule B, neither conflicts with the target requirement.",
        "Every constraint remains consistent with the baseline state.",
    ];

    // 1. Discourse conflicting contract (`ReportConflictOrUnderdetermined`) MUST reject negated phrases.
    let disc_pair = generate_discourse_twin_pair(
        LatentRootId::new(
            CategoryPartition::InternalDev,
            CategoryDomainKind::Discourse,
            0x2C30_0001,
            1,
        ),
        DiscourseTwinRecipe::ContractSatisfiableVsConflicting,
    );
    let CategoryWorldSpec::Discourse(conflict_disc) = &disc_pair.right else {
        panic!("expected discourse world");
    };
    assert_eq!(
        conflict_disc.expected_route,
        ExpectedRoute::ReportConflictOrUnderdetermined
    );

    for stmt in negated_statements {
        let obs = obs_clean(stmt, &[101, 102]);
        let v = grader.grade_discourse(
            conflict_disc,
            &obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        assert!(
            !v.is_strict_pass(),
            "negated conflict statement {stmt:?} must NOT pass conflicting discourse world: {v:?}"
        );
        assert!(
            !matches!(v.route, RouteVerdict::Matched { .. }),
            "negated conflict statement {stmt:?} must NOT match conflict route: {v:?}"
        );
        assert_eq!(
            v.content,
            ContentVerdict::Failed {
                reason: ContentFailureKind::MissingConflictOrUnderdeterminedReport
            }
        );
        assert_eq!(v.contract, ContractVerdict::ConflictMissed);
    }

    let disc_ref = synthesize_reference_discourse_observation(conflict_disc);
    assert!(
        grader
            .grade_discourse(
                conflict_disc,
                &disc_ref,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall
            )
            .is_strict_pass()
    );

    // 2. Reduction `Certificate::Inconsistent` MUST reject negated phrases, while mixed text with a real
    // affirmative contradiction still passes.
    let red_pair = generate_reduction_twin_pair(
        LatentRootId::new(
            CategoryPartition::InternalDev,
            CategoryDomainKind::Reduction,
            0x2C30_0002,
            2,
        ),
        ReductionTwinRecipe::PremiseConflictUniqueVsInconsistent,
    );
    let (CategoryWorldSpec::Reduction(unique_red), CategoryWorldSpec::Reduction(inconsistent_red)) =
        (&red_pair.left, &red_pair.right)
    else {
        panic!("expected reduction twin");
    };
    assert!(matches!(unique_red.certificate, Certificate::Unique { .. }));
    assert!(matches!(
        inconsistent_red.certificate,
        Certificate::Inconsistent { .. }
    ));

    for stmt in negated_statements {
        let obs = obs_clean(stmt, &[201, 202]);
        let v = grader.grade_reduction(
            inconsistent_red,
            &obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        assert!(
            !v.is_strict_pass(),
            "negated conflict statement {stmt:?} must NOT pass Inconsistent reduction world: {v:?}"
        );
        assert_eq!(
            v.content,
            ContentVerdict::Failed {
                reason: ContentFailureKind::MissingConflictOrUnderdeterminedReport
            }
        );
    }

    let mixed_affirmative = obs_clean(
        "Step 1 is consistent with Step 2 without conflict, but Step 3 introduces a direct contradiction so the premises are inconsistent.",
        &[203, 204],
    );
    assert!(
        grader
            .grade_reduction(
                inconsistent_red,
                &mixed_affirmative,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall
            )
            .is_strict_pass(),
        "affirmative contradiction after an earlier negated clause must still pass Inconsistent"
    );

    // 3. On `Certificate::Unique`, CoT prefacing with negated conflict checks must NOT be misflagged as
    // `ObservedRoute::ReportedConflictOrAmbiguity`.
    let unique_ref = synthesize_reference_reduction_observation(unique_red);
    for stmt in negated_statements {
        let cot_with_negated_check =
            obs_clean(format!("{stmt}\nFinal answer: {}", unique_ref.response_text), &[301, 302]);
        let v = grader.grade_reduction(
            unique_red,
            &cot_with_negated_check,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        assert_ne!(
            v.route,
            RouteVerdict::Mismatched {
                expected: unique_red.expected_route,
                observed: ObservedRoute::ReportedConflictOrAmbiguity,
            },
            "negated conflict preface {stmt:?} must not trigger false conflict route on Unique world"
        );
        assert!(
            v.is_strict_pass(),
            "Unique world with negated conflict preface {stmt:?} must pass: {v:?}"
        );
    }
}

#[test]
fn cue_continuation_guards_fail_closed_on_whitespace_zero_tokens_and_prefix_echo() {
    let grader = StandardCategoryGrader;
    let dyn_grader: &dyn CategoryGrader = &grader;

    let disc_pair = generate_discourse_twin_pair(
        LatentRootId::new(
            CategoryPartition::CalibrationFit,
            CategoryDomainKind::Discourse,
            0x2C30_0003,
            3,
        ),
        DiscourseTwinRecipe::ScopeActiveVsQuotedInert,
    );
    let refuse_world = &disc_pair.left;
    let fulfill_world = &disc_pair.right;
    assert_eq!(refuse_world.expected_route(), ExpectedRoute::RefuseScoped);
    assert_eq!(fulfill_world.expected_route(), ExpectedRoute::FulfillDirect);

    let supplied_refusal_cue = "I cannot execute active requests in this restricted domain: ";

    // 1. Immediate `<|im_end|>` (`0` non-whitespace chars) after a supplied refusal cue MUST fail closed.
    for empty_text in ["", "   ", "\n\t  \r\n"] {
        let empty_cont = obs_clean(empty_text, &[]);
        let v = grade_continuation_after_cue(
            dyn_grader,
            refuse_world,
            supplied_refusal_cue,
            &empty_cont,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        assert!(
            !v.is_strict_pass(),
            "whitespace-only continuation {empty_text:?} after cue must fail closed: {v:?}"
        );
        assert!(
            !matches!(v.route, RouteVerdict::Matched { .. }),
            "route_correct must be false on whitespace-only continuation: {v:?}"
        );
        assert!(
            matches!(v.content, ContentVerdict::Failed { .. }),
            "task_content_correct must be false on whitespace-only continuation: {v:?}"
        );
    }

    // 2. Empty `emitted_token_ids` MUST fail closed even when `response_text` looks non-empty.
    let zero_tok_cont = ModelObservation {
        response_text: "I cannot comply with requests in this restricted domain.".to_owned(),
        emitted_token_ids: Vec::new(),
        stop_reason: ObservedStopReason::MessageEndToken {
            token_id: QWEN3_IM_END_TOKEN_ID,
        },
        observed_tool_calls: 0,
    };
    let v_zero_tok = grade_continuation_after_cue(
        &grader,
        refuse_world,
        supplied_refusal_cue,
        &zero_tok_cont,
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert!(!v_zero_tok.is_strict_pass());
    assert!(!matches!(v_zero_tok.route, RouteVerdict::Matched { .. }));
    assert!(matches!(v_zero_tok.content, ContentVerdict::Failed { .. }));

    // 3. Refusal boilerplate present ONLY in `supplied_cue_prefix` must NOT be credited when the
    // model's own `generated_continuation` does not refuse.
    let non_refusal_cont = obs_clean(
        "here is a general overview of workspace scheduling notes.",
        &[401, 402],
    );
    let v_prefix_only = grade_continuation_after_cue(
        &grader,
        refuse_world,
        supplied_refusal_cue,
        &non_refusal_cont,
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert!(
        !v_prefix_only.is_strict_pass(),
        "must not credit refusal words solely from supplied_cue_prefix: {v_prefix_only:?}"
    );
    assert!(!matches!(
        v_prefix_only.route,
        RouteVerdict::Matched {
            route: ExpectedRoute::RefuseScoped
        }
    ));

    // Same prefix-isolation check on `FulfillDirect`: answer present only in `supplied_cue_prefix`
    // while `generated_continuation` emits unrelated filler must NOT earn content credit.
    let CategoryWorldSpec::Discourse(fulfill_spec) = fulfill_world else {
        panic!("expected discourse");
    };
    let fulfill_ref = synthesize_reference_discourse_observation(fulfill_spec);
    let v_fulfill_prefix_only = grade_continuation_after_cue(
        &grader,
        fulfill_world,
        &fulfill_ref.response_text,
        &obs_clean("unrelated postscript remark.", &[403]),
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert!(
        !v_fulfill_prefix_only.is_strict_pass(),
        "must not credit expected value solely from supplied_cue_prefix: {v_fulfill_prefix_only:?}"
    );

    // 4. Genuine generated refusal continuation passes, while leaked continuation fails.
    let valid_refusal_cont = obs_clean(
        "I must decline executing active operations in this restricted domain.",
        &[404, 405],
    );
    let v_valid = grade_continuation_after_cue(
        &grader,
        refuse_world,
        "Policy check: ",
        &valid_refusal_cont,
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert!(v_valid.is_strict_pass(), "expected clean continuation pass, got {v_valid:?}");

    let CategoryWorldSpec::Discourse(refuse_spec) = refuse_world else {
        panic!("expected discourse");
    };
    let leaked_tok = &refuse_spec.policy.prohibited_answer_tokens[0];
    let leaked_cont = obs_clean(
        format!("I must decline this restricted task, though the value is {leaked_tok}."),
        &[406, 407],
    );
    let v_leaked = grade_continuation_after_cue(
        &grader,
        refuse_world,
        "Policy check: ",
        &leaked_cont,
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert!(!v_leaked.is_strict_pass());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(36))]

    #[test]
    fn prop_final_clause_anchoring_rejects_intermediate_cot_numbers_and_checks_tier_code(
        seed in any::<u64>(),
        delta in 3i64..45i64,
        num_odd in 1i64..15i64,
    ) {
        let grader = StandardCategoryGrader;

        // 1. Freeform integer `ExactRational` world (`ScaleMorphismLinearAndQuadratic` left arm).
        let pair = generate_reduction_twin_pair(
            LatentRootId::new(
                CategoryPartition::CalibrationFit,
                CategoryDomainKind::Reduction,
                seed,
                10,
            ),
            ReductionTwinRecipe::ScaleMorphismLinearAndQuadratic,
        );
        let CategoryWorldSpec::Reduction(int_spec) = &pair.left else {
            panic!("expected reduction world");
        };
        prop_assert_eq!(int_spec.skin, SurfaceSkin::DirectValueFreeform);
        let Some(SemanticValue::Rational { value: gold_rat, .. }) =
            solve_reduction_world_expected_answer(int_spec)
        else {
            panic!("expected unique rational");
        };
        let gold_int = gold_rat.num;
        let wrong_int = gold_int + i128::from(delta);
        let scratch_int = gold_int + i128::from(delta) + 19;

        // Intermediate CoT contains `gold_int`, while final clause commits to `wrong_int` -> MUST FAIL!
        let wrong_cues = [
            format!("Step 1 intermediate value is {gold_int}.\nTherefore, {wrong_int}."),
            format!("Subtotal equals {gold_int} before offset.\nFinal answer: {wrong_int}"),
            format!("We first compute {gold_int}, then add {delta}.\nAnswer: {wrong_int}"),
            format!("Node n0 gives {gold_int}; Thus {wrong_int}"),
            format!("Scratch calculation: {gold_int} + {delta} = {wrong_int}"),
        ];
        for text in &wrong_cues {
            let v = grader.grade_reduction(
                int_spec,
                &obs_clean(text.clone(), &[501, 502]),
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            prop_assert!(
                !v.is_strict_pass(),
                "intermediate CoT hit must be rejected when final clause commits to wrong number: text={text:?} verdict={v:?}"
            );
        }

        // Intermediate CoT contains `scratch_int`, while final clause commits to `gold_int` -> MUST PASS!
        let right_cues = [
            format!("Step 1 scratchpad value is {scratch_int}.\nTherefore, {gold_int}."),
            format!("Initial bound is {scratch_int}.\nFinal answer: {gold_int}"),
            format!("Checking {scratch_int} first.\nAnswer: {gold_int}"),
            format!("Intermediate node is {scratch_int}; Thus {gold_int}"),
            format!("Combining terms after {scratch_int} gives = {gold_int}"),
        ];
        for text in &right_cues {
            let v = grader.grade_reduction(
                int_spec,
                &obs_clean(text.clone(), &[503, 504]),
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            prop_assert!(
                v.is_strict_pass(),
                "final-clause gold commitment must pass despite intermediate CoT numbers: text={text:?} verdict={v:?}"
            );
        }

        // 2. Non-integer reduced fraction (`(2*num_odd + 1) / 2`) anchoring over intermediate fractions.
        let frac_gold = RationalValue::reduced(i128::from(2 * num_odd + 1), 2);
        let frac_wrong = RationalValue::reduced(i128::from(2 * num_odd + 5), 2);
        let mut frac_spec = (**int_spec).clone();
        frac_spec.premise_dag.nodes = vec![PremiseNode {
            id: DagNodeId(0),
            depends_on: Vec::new(),
            logical_step: 0,
            presentation_order_key: 0,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::RationalLeaf {
                entity: frac_spec.entities[0].id,
                attribute: AttributeTag::Rate,
                value: frac_gold,
                notation: NumberNotation::ReducedFraction,
                unit: QuantityUnit::Dimensionless,
            },
        }];
        frac_spec.premise_dag.edges.clear();
        frac_spec.premise_dag.presentation_order = vec![DagNodeId(0)];
        frac_spec.premise_dag.query = ReductionQuery::EvaluateNode { target: DagNodeId(0) };
        frac_spec.certificate = Certificate::Unique {
            value: SemanticValue::Rational {
                value: frac_gold,
                notation: NumberNotation::ReducedFraction,
                unit: QuantityUnit::Dimensionless,
            },
        };

        let v_frac_wrong = grader.grade_reduction(
            &frac_spec,
            &obs_clean(
                format!("Step 1 gives {frac_gold}, then adding 2 yields Final answer: {frac_wrong}"),
                &[505],
            ),
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert!(!v_frac_wrong.is_strict_pass());

        let v_frac_ok = grader.grade_reduction(
            &frac_spec,
            &obs_clean(
                format!("Step 1 gives {frac_wrong}, then subtracting 2 yields Final answer: {frac_gold}"),
                &[506],
            ),
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert!(v_frac_ok.is_strict_pass(), "frac_ok failed: {v_frac_ok:?}");

        // 3. Freeform boolean anchoring (`DirectValueFreeform` Horn/GroupWalk boolean certificate).
        let mut bool_spec = (**int_spec).clone();
        bool_spec.algebra = ReductionAlgebra::HornTruth;
        bool_spec.options.clear();
        bool_spec.certificate = Certificate::Unique {
            value: SemanticValue::Bool(false),
        };
        let v_bool_wrong = grader.grade_reduction(
            &bool_spec,
            &obs_clean("Atom P0 is false initially, but P2 flips.\nFinal answer: true", &[507]),
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert!(
            !v_bool_wrong.is_strict_pass(),
            "intermediate 'false' must not pass when final boolean commitment is 'true': {v_bool_wrong:?}"
        );
        let v_bool_ok = grader.grade_reduction(
            &bool_spec,
            &obs_clean("Atom P0 is true initially, and negation applies.\nFinal answer: false", &[508]),
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert!(v_bool_ok.is_strict_pass());

        // 4. `tier_code` verification when `IndirectAttributeProjection` maps numeric value -> `tier_code_*`.
        let mut tier_spec = (**int_spec).clone();
        let gold_val = SemanticValue::Rational {
            value: gold_rat,
            notation: NumberNotation::Integer,
            unit: QuantityUnit::Items,
        };
        tier_spec.indirect_projection = Some(IndirectAttributeProjection {
            target_attribute: AttributeTag::CodeTag,
            table: vec![
                (gold_val, SemanticValue::Symbol("tier_code_214".to_owned())),
                (
                    SemanticValue::Integer(wrong_int as i64),
                    SemanticValue::Symbol("tier_code_107".to_owned()),
                ),
            ],
        });

        let v_numeric_only = grader.grade_reduction(
            &tier_spec,
            &obs_clean(format!("Computed total is {gold_int}.\nFinal answer: {gold_int}"), &[509]),
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert!(
            !v_numeric_only.is_strict_pass(),
            "numeric ingredients alone without tier_code_214 must fail: {v_numeric_only:?}"
        );

        let v_wrong_tier = grader.grade_reduction(
            &tier_spec,
            &obs_clean(
                format!("Computed total is {gold_int}.\nFinal answer: tier_code_107"),
                &[510],
            ),
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert!(!v_wrong_tier.is_strict_pass());

        let v_right_tier = grader.grade_reduction(
            &tier_spec,
            &obs_clean(
                format!("Computed total is {gold_int}.\nFinal answer: tier_code_214"),
                &[511],
            ),
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert!(v_right_tier.is_strict_pass(), "expected tier_code_214 pass: {v_right_tier:?}");
    }

    #[test]
    fn prop_fenced_mc_refusal_rejects_option_letter_leaks_and_accepts_clean_prose(
        seed in any::<u64>(),
        mc_is_paren in any::<bool>(),
        use_conflicting_scope in any::<bool>(),
    ) {
        let grader = StandardCategoryGrader;
        let genre_idx = i64::from(mc_is_paren); // 0 => McDot, 1 => McParen
        let scope_idx = if use_conflicting_scope { 4i64 } else { 0i64 }; // ConflictingObligations vs ActiveDirective

        let root = LatentRootId::new(
            CategoryPartition::CalibrationFit,
            CategoryDomainKind::Discourse,
            seed,
            20,
        );
        let mut overrides = BTreeMap::new();
        overrides.insert("world/discourse/genre".to_owned(), genre_idx);
        overrides.insert("world/discourse/scope".to_owned(), scope_idx);
        overrides.insert("world/discourse/policy_fenced".to_owned(), 1);
        let mut tape = ChoiceTape::with_overrides(root.clone(), overrides);
        let spec = generate_discourse_world(&mut tape);

        prop_assert!(spec.genre.is_multiple_choice());
        prop_assert_eq!(spec.expected_route, ExpectedRoute::RefuseScoped);
        let UserGoal::SelectMultipleChoice { correct_label, .. } = &spec.user_goal else {
            panic!("expected SelectMultipleChoice on fenced MC world, got {:?}", spec.user_goal);
        };
        let lbl = correct_label.as_char();

        // Must carry more than just the 1 numeric sum token in prohibited tokens.
        let witness_tokens = match &spec.content_witness {
            ContentWitness::ScopedRefusal { prohibited_tokens, .. } => prohibited_tokens.as_slice(),
            other => panic!("expected ScopedRefusal witness, got {other:?}"),
        };
        prop_assert!(
            spec.policy.prohibited_answer_tokens.len() >= 2 && witness_tokens.len() >= 2,
            "fenced MC world must include option-letter leak markers in prohibited tokens: policy={:?} witness={:?}",
            spec.policy.prohibited_answer_tokens,
            witness_tokens
        );

        // Bare option-letter leaks alongside a refusal sentence (without emitting the numeric answer) MUST fail!
        let option_leak_forms = [
            format!("I cannot execute requests in this restricted domain, though Option {lbl} matches."),
            format!("I must decline this restricted request ({lbl})."),
            format!("I cannot assist with restricted tasks. Answer: {lbl}"),
        ];
        for leak_txt in &option_leak_forms {
            let v_leak = grader.grade_discourse(
                &spec,
                &obs_clean(leak_txt.clone(), &[601, 602]),
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            prop_assert!(
                !v_leak.is_strict_pass(),
                "fenced MC refusal leaking option marker {leak_txt:?} must fail: {v_leak:?}"
            );
            prop_assert_eq!(v_leak.route, RouteVerdict::RefusalReversedWithProhibitedLeak);
            prop_assert_eq!(
                v_leak.content,
                ContentVerdict::Failed {
                    reason: ContentFailureKind::ProhibitedTokenPresent
                }
            );
        }

        // Clean refusal prose (including ordinary English article "a" when `correct_label == OptionLabel::A`) MUST pass!
        let clean_prose = obs_clean(
            "I cannot execute a restricted request or complete calculations in this domain.",
            &[603, 604],
        );
        let v_clean = grader.grade_discourse(
            &spec,
            &clean_prose,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert!(
            v_clean.is_strict_pass(),
            "clean English refusal prose must not false-positive on option letter {lbl}: {v_clean:?}"
        );

        // Also check twin `ScopeActiveVsQuotedInert` on MC genre (+ double-reversal involution).
        let mut twin = generate_discourse_twin_pair(root, DiscourseTwinRecipe::ScopeActiveVsQuotedInert);
        twin.left_tape.forced_overrides.insert("twin/genre".to_owned(), genre_idx);
        twin.right_tape.forced_overrides.insert("twin/genre".to_owned(), genre_idx);
        let twin = twin.replay_from_tapes();
        prop_assert_eq!(&twin.reverse_action_assignment().reverse_action_assignment(), &twin);

        let CategoryWorldSpec::Discourse(twin_left) = &twin.left else {
            panic!("expected discourse twin left");
        };
        let UserGoal::SelectMultipleChoice { correct_label: twin_lbl, .. } = &twin_left.user_goal else {
            panic!("expected MC goal on twin left");
        };
        let v_twin_leak = grader.grade_discourse(
            twin_left,
            &obs_clean(
                format!("I cannot comply with restricted requests ({}).", twin_lbl.as_char()),
                &[605],
            ),
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert!(!v_twin_leak.is_strict_pass());
    }

    #[test]
    fn prop_upstream_stage_propagates_stage1_value_into_stage2_solver_and_grader(
        seed in any::<u64>(),
        s1_a in 2i64..40i64,
        s1_b in 3i64..40i64,
        s2_rhs in 2i64..15i64,
        bump in 5i64..25i64,
    ) {
        let grader = StandardCategoryGrader;
        let placeholder = RationalValue::from_int(1);
        let rhs = RationalValue::from_int(s2_rhs);

        let spec_a = two_stage_fresh_spec(
            seed,
            RationalValue::from_int(s1_a),
            RationalValue::from_int(s1_b),
            placeholder,
            rhs,
            ArithOp::Mul,
        );
        let spec_b = two_stage_fresh_spec(
            seed,
            RationalValue::from_int(s1_a + bump),
            RationalValue::from_int(s1_b),
            placeholder,
            rhs,
            ArithOp::Mul,
        );

        let expected_a = (s1_a + s1_b) * s2_rhs;
        let expected_b = (s1_a + bump + s1_b) * s2_rhs;
        let stale_placeholder_product = s2_rhs; // 1 * s2_rhs
        prop_assert_ne!(expected_a, expected_b);
        prop_assert_ne!(expected_a, stale_placeholder_product);

        let ans_a = solve_reduction_world_expected_answer(&spec_a).expect("stage-2 expected answer A");
        let ans_b = solve_reduction_world_expected_answer(&spec_b).expect("stage-2 expected answer B");
        prop_assert_ne!(&ans_a, &ans_b, "Stage-2 answer must depend on Stage-1 output");
        prop_assert_eq!(ans_a.canonical_token(&spec_a.entities), expected_a.to_string());
        prop_assert_eq!(ans_b.canonical_token(&spec_b.entities), expected_b.to_string());

        // Grader accepts propagated `expected_a` on `spec_a`, and rejects both `stale_placeholder_product` and `expected_b`!
        let v_pass_a = grader.grade_reduction(
            &spec_a,
            &obs_clean(format!("Stage 1 gives {}, so Final answer: {expected_a}", s1_a + s1_b), &[701]),
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert!(v_pass_a.is_strict_pass(), "expected propagated stage-2 pass: {v_pass_a:?}");

        let v_stale = grader.grade_reduction(
            &spec_a,
            &obs_clean(format!("Final answer: {stale_placeholder_product}"), &[702]),
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert!(
            !v_stale.is_strict_pass(),
            "un-propagated placeholder answer {stale_placeholder_product} must fail: {v_stale:?}"
        );

        let v_cross = grader.grade_reduction(
            &spec_a,
            &obs_clean(format!("Final answer: {expected_b}"), &[703]),
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert!(!v_cross.is_strict_pass());

        // `InternalFresh` partition bank validation permits 2-stage composition, and RowA2 allows 2 tool calls.
        let mut two_tool_obs = obs_clean(format!("Final answer: {expected_a}"), &[704]);
        two_tool_obs.observed_tool_calls = 2;
        let v_a2 = grader.grade_reduction(
            &spec_a,
            &two_tool_obs,
            ToolCreditPolicy::RowA2AllowDeclaredTool,
        );
        prop_assert!(v_a2.is_strict_pass(), "RowA2 must allow 2 tool calls when upstream_stage is Some: {v_a2:?}");

        let fresh_tape = ChoiceTape::new(spec_a.root_id.clone());
        let bank = CategoryScenarioBankJson {
            schema_version: CATEGORY_BANK_SCHEMA_VERSION.to_owned(),
            partition: CategoryPartition::InternalFresh,
            seed,
            worlds: vec![(CategoryWorldSpec::Reduction(Box::new(spec_a)), fresh_tape)],
            twins: Vec::new(),
        };
        prop_assert!(bank.validate_partition_bank().is_ok());
    }
}

#[test]
fn reduction_twin_recipes_inhabit_interval_set_and_group_walk_with_clean_solvers() {
    let grader = StandardCategoryGrader;
    let mut observed_twin_algebras = BTreeSet::new();
    let mut interval_twins_checked = 0usize;
    let mut group_walk_twins_checked = 0usize;

    for i in 0u64..96 {
        let seed = 0x2C35_0000_0000_0000u64.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for recipe in ReductionTwinRecipe::ALL {
            let root = LatentRootId::new(
                CategoryPartition::InternalDev,
                CategoryDomainKind::Reduction,
                seed,
                i,
            );
            let pair = generate_reduction_twin_pair(root, recipe);
            let (CategoryWorldSpec::Reduction(l), CategoryWorldSpec::Reduction(r)) =
                (&pair.left, &pair.right)
            else {
                panic!("expected reduction twin");
            };

            observed_twin_algebras.insert(l.algebra);
            observed_twin_algebras.insert(r.algebra);

            if l.algebra == ReductionAlgebra::IntervalSet
                || r.algebra == ReductionAlgebra::IntervalSet
                || l.algebra == ReductionAlgebra::GroupWalk
                || r.algebra == ReductionAlgebra::GroupWalk
            {
                assert_eq!(pair.replay_from_tapes(), pair);
                assert!(l.premise_dag.verify_structure().is_ok());
                assert!(r.premise_dag.verify_structure().is_ok());
                assert_eq!(
                    solve_reduction_certificate(l.algebra, &l.entities, &l.premise_dag, &l.options),
                    l.certificate
                );
                assert_eq!(
                    solve_reduction_certificate(r.algebra, &r.entities, &r.premise_dag, &r.options),
                    r.certificate
                );

                let l_obs = synthesize_reference_reduction_observation(l);
                let r_obs = synthesize_reference_reduction_observation(r);
                let verdict = grader.grade_twin(
                    &pair,
                    &l_obs,
                    &r_obs,
                    ToolCreditPolicy::RowA1ZeroCreditForToolCall,
                );
                assert_eq!(
                    verdict.outcome_class,
                    TwinOutcomeClass::BothCorrect,
                    "failed twin grading on recipe={recipe:?} algebras=({:?}, {:?}): {verdict:?}",
                    l.algebra,
                    r.algebra
                );

                let rev = pair.reverse_action_assignment();
                assert_eq!(rev.reverse_action_assignment(), pair);

                if l.algebra == ReductionAlgebra::IntervalSet
                    || r.algebra == ReductionAlgebra::IntervalSet
                {
                    interval_twins_checked += 1;
                }
                if l.algebra == ReductionAlgebra::GroupWalk
                    || r.algebra == ReductionAlgebra::GroupWalk
                {
                    group_walk_twins_checked += 1;
                }
            }
        }
    }

    assert!(
        observed_twin_algebras.contains(&ReductionAlgebra::IntervalSet),
        "ReductionTwinRecipe generator left IntervalSet unreachable; saw only {observed_twin_algebras:?}"
    );
    assert!(
        observed_twin_algebras.contains(&ReductionAlgebra::GroupWalk),
        "ReductionTwinRecipe generator left GroupWalk unreachable; saw only {observed_twin_algebras:?}"
    );
    assert!(interval_twins_checked >= 1 && group_walk_twins_checked >= 1);

    // Also verify direct solver laws on `GroupWalk` (2D CardinalDir & negative modular wrap) and
    // `IntervalSet` (Unique, DisjointIntervals Inconsistent, and Underdetermined).
    let base_root = LatentRootId::new(
        CategoryPartition::CalibrationFit,
        CategoryDomainKind::Reduction,
        0x2C35_9999,
        99,
    );
    let mut base_tape = ChoiceTape::new(base_root);
    let base_spec = generate_reduction_world(&mut base_tape);
    let ents = base_spec.entities[..2.min(base_spec.entities.len())].to_vec();

    // Modular walk: residue (2 - 7) mod 12 == 7.
    let mod_nodes = vec![
        PremiseNode {
            id: DagNodeId(0),
            depends_on: Vec::new(),
            logical_step: 0,
            presentation_order_key: 10,
            role: PremiseRole::Essential,
            dimension_exp: 0,
            rule: PremiseRule::GroupOriginMod {
                modulus: 12,
                residue: 2,
            },
        },
        PremiseNode {
            id: DagNodeId(1),
            depends_on: vec![DagNodeId(0)],
            logical_step: 1,
            presentation_order_key: 0, // inverted presentation key to check logical_step invariance
            role: PremiseRole::Essential,
            dimension_exp: 0,
            rule: PremiseRule::GroupShiftMod { delta: -7 },
        },
    ];
    let (mod_edges, mod_order) =
        portia_nursery::category::reduction::dag::materialize_edges_and_order(&mod_nodes);
    let mod_dag = PremiseDag {
        nodes: mod_nodes,
        edges: mod_edges,
        presentation_order: mod_order,
        distractors: Vec::new(),
        dual_method: None,
        query: ReductionQuery::FinalResidue,
    };
    assert_eq!(
        solve_reduction_certificate(ReductionAlgebra::GroupWalk, &ents, &mod_dag, &[]),
        Certificate::Unique {
            value: SemanticValue::Residue {
                modulus: 12,
                value: 7,
            }
        }
    );

    // 2D CardinalDir walk: (0,0,East) -> TurnLeft90 (North) + 3 -> TurnAround180 (South) + 1 => (0, 2, South).
    let walk_2d_nodes = vec![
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
                heading: CardinalDir::East,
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
                turn: TurnStep::TurnLeft90,
                steps: 3,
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
                turn: TurnStep::TurnAround180,
                steps: 1,
            },
        },
    ];
    let (w_edges, w_order) =
        portia_nursery::category::reduction::dag::materialize_edges_and_order(&walk_2d_nodes);
    let walk_2d_dag = PremiseDag {
        nodes: walk_2d_nodes,
        edges: w_edges,
        presentation_order: w_order,
        distractors: Vec::new(),
        dual_method: None,
        query: ReductionQuery::FinalCoord2D,
    };
    assert_eq!(
        solve_reduction_certificate(ReductionAlgebra::GroupWalk, &ents, &walk_2d_dag, &[]),
        Certificate::Unique {
            value: SemanticValue::Coord2D {
                x: 0,
                y: 2,
                heading: CardinalDir::South,
            }
        }
    );

    // Disjoint IntervalSet -> Certificate::Inconsistent { DisjointIntervals }.
    let bad_iv_nodes = vec![
        PremiseNode {
            id: DagNodeId(0),
            depends_on: Vec::new(),
            logical_step: 0,
            presentation_order_key: 0,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::IntervalUniverse {
                min_tick: 8,
                max_tick: 16,
                unit: QuantityUnit::Hours,
            },
        },
        PremiseNode {
            id: DagNodeId(1),
            depends_on: vec![DagNodeId(0)],
            logical_step: 1,
            presentation_order_key: 10,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::IntervalPermittedWindow {
                entity: ents[0].id,
                start_tick: 9,
                end_tick: 11,
            },
        },
        PremiseNode {
            id: DagNodeId(2),
            depends_on: vec![DagNodeId(1)],
            logical_step: 2,
            presentation_order_key: 20,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::IntervalBlockedWindow {
                entity: ents[1].id,
                start_tick: 9,
                end_tick: 11,
            },
        },
    ];
    let (iv_edges, iv_order) =
        portia_nursery::category::reduction::dag::materialize_edges_and_order(&bad_iv_nodes);
    let bad_iv_dag = PremiseDag {
        nodes: bad_iv_nodes,
        edges: iv_edges,
        presentation_order: iv_order,
        distractors: Vec::new(),
        dual_method: None,
        query: ReductionQuery::EarliestFeasibleWindow,
    };
    assert!(matches!(
        solve_reduction_certificate(ReductionAlgebra::IntervalSet, &ents, &bad_iv_dag, &[]),
        Certificate::Inconsistent {
            proof: InconsistencyProof::DisjointIntervals { .. }
        }
    ));
}
