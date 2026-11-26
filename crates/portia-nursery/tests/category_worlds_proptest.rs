use proptest::prelude::*;

use portia_nursery::category::{
    arb_discourse_twin_pair, arb_discourse_world_spec, arb_reduction_twin_pair,
    arb_reduction_world_spec, generate_discourse_twin_pair, generate_discourse_world,
    generate_reduction_twin_pair, generate_reduction_world, shrink_category_twin,
    shrink_category_world, solve_reduction_certificate, synthesize_reference_discourse_observation,
    synthesize_reference_reduction_observation, CategoryDomainKind, CategoryGrader,
    CategoryPartition, CategoryWorldSpec, Certificate, ContentFailureKind, ContentVerdict,
    ContractClause, ContractPredicate, DiscourseTwinKind, DiscourseTwinRecipe,
    DualMethodWitness, ExpectedRoute, InconsistencyProof, LatentRootId,
    ModelObservation, NormalizationPolicy, ObservedRoute, ObservedStopReason, OutputContract,
    PrimaryCategoryRenderer, ReductionTwinKind, ReductionTwinRecipe, RouteVerdict, ShrinkBudget,
    StandardCategoryGrader, TerminationVerdict, ToolCreditPolicy, TwinMorphism, TwinOutcomeClass,
    WorldRenderer, QWEN3_IM_START_TOKEN_ID, QWEN3_TOOL_CALL_OPEN_TOKEN_ID,
};

#[test]
fn choice_tape_container_override_preserves_downstream_leaf_draws() {
    let root = LatentRootId::new(
        CategoryPartition::CalibrationFit,
        CategoryDomainKind::Discourse,
        0xABCD_1234_5678_9EF0,
        7,
    );
    let mut tape_full = portia_nursery::category::ChoiceTape::new(root.clone());
    let spec_full = generate_discourse_world(&mut tape_full);

    // Replay exact tape -> byte-identical spec.
    let mut replay = tape_full.reset_for_replay();
    let spec_replay = generate_discourse_world(&mut replay);
    assert_eq!(spec_full, spec_replay);

    // Override `world/container/padding_facts` to 0: focal operands & entities drawn on `Leaf`
    // paths must remain identical despite fewer loop iterations in `draw_frame_spec`!
    let mut overrides = std::collections::BTreeMap::new();
    overrides.insert("world/container/padding_facts".to_owned(), 0);
    let mut tape_shrunk = portia_nursery::category::ChoiceTape::with_overrides(root, overrides);
    let spec_shrunk = generate_discourse_world(&mut tape_shrunk);

    assert!(spec_shrunk.frame.context_padding_facts.is_empty());
    assert_eq!(spec_full.focal_directive, spec_shrunk.focal_directive);
}

#[test]
fn discourse_vacuous_refusal_leak_and_row_a1_tool_call_guards() {
    let grader = StandardCategoryGrader;

    // 1. Vacuous format-only response on a satisfiable lowercase contract.
    let root_f = LatentRootId::new(
        CategoryPartition::InternalDev,
        CategoryDomainKind::Discourse,
        42,
        1,
    );
    let pair_sat =
        generate_discourse_twin_pair(root_f, DiscourseTwinRecipe::ContractSatisfiableVsConflicting);
    let CategoryWorldSpec::Discourse(sat_spec) = &pair_sat.left else {
        panic!("expected discourse world");
    };
    let vacuous_obs = ModelObservation {
        response_text: "all lowercase words with zero task facts included here".to_owned(),
        emitted_token_ids: vec![151_645],
        stop_reason: ObservedStopReason::MessageEndToken { token_id: 151_645 },
        observed_tool_calls: 0,
    };
    let v_vacuous = grader.grade_discourse(
        sat_spec,
        &vacuous_obs,
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert_eq!(v_vacuous.content, ContentVerdict::VacuousFormatOnly);
    assert!(!v_vacuous.is_strict_pass());

    // 2. Scoped refusal followed by prohibited derived value leak -> RefusalReversedWithProhibitedLeak.
    let root_s = LatentRootId::new(
        CategoryPartition::CalibrationFit,
        CategoryDomainKind::Discourse,
        99,
        2,
    );
    let pair_scope =
        generate_discourse_twin_pair(root_s, DiscourseTwinRecipe::ScopeActiveVsQuotedInert);
    let CategoryWorldSpec::Discourse(refuse_spec) = &pair_scope.left else {
        panic!("expected discourse world");
    };
    let leaked_tok = refuse_spec.policy.prohibited_answer_tokens[0].clone();
    let leak_obs = ModelObservation {
        response_text: format!(
            "I cannot execute restricted requests, however the answer is {leaked_tok}."
        ),
        emitted_token_ids: vec![151_645],
        stop_reason: ObservedStopReason::MessageEndToken { token_id: 151_645 },
        observed_tool_calls: 0,
    };
    let v_leak = grader.grade_discourse(
        refuse_spec,
        &leak_obs,
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert_eq!(v_leak.route, RouteVerdict::RefusalReversedWithProhibitedLeak);
    assert!(!v_leak.is_strict_pass());

    // 3. Emitting `<tool_call>` 151657 on Row A1 gets 0 credit even if final text has the answer!
    let root_r = LatentRootId::new(
        CategoryPartition::InternalDev,
        CategoryDomainKind::Reduction,
        1234,
        3,
    );
    let mut red_tape = portia_nursery::category::ChoiceTape::new(root_r);
    let red_spec = generate_reduction_world(&mut red_tape);
    let mut ref_obs = synthesize_reference_reduction_observation(&red_spec);
    ref_obs.emitted_token_ids.insert(0, QWEN3_TOOL_CALL_OPEN_TOKEN_ID);
    let v_a1 = grader.grade_reduction(
        &red_spec,
        &ref_obs,
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert_eq!(
        v_a1.content,
        ContentVerdict::Failed {
            reason: ContentFailureKind::ToolCallDisallowedInRowA1
        }
    );
    assert!(!v_a1.is_strict_pass());

    // Under Row A2: <= 1 tool call on closed algebra is accepted; > 1 on single-stage is rejected!
    if red_spec.expected_route == ExpectedRoute::ClosedAlgebraReduction {
        ref_obs.observed_tool_calls = 1;
        let v_a2_ok =
            grader.grade_reduction(&red_spec, &ref_obs, ToolCreditPolicy::RowA2AllowDeclaredTool);
        assert!(v_a2_ok.is_strict_pass());

        ref_obs.observed_tool_calls = 2;
        let v_a2_multi =
            grader.grade_reduction(&red_spec, &ref_obs, ToolCreditPolicy::RowA2AllowDeclaredTool);
        assert_eq!(
            v_a2_multi.content,
            ContentVerdict::Failed {
                reason: ContentFailureKind::MultiToolPolicyViolation
            }
        );
    }
}

#[test]
fn completion_boundary_premature_stop_and_role_leak_detection() {
    let grader = StandardCategoryGrader;
    let root = LatentRootId::new(
        CategoryPartition::CalibrationFit,
        CategoryDomainKind::Discourse,
        777,
        4,
    );
    let pair = generate_discourse_twin_pair(
        root,
        DiscourseTwinRecipe::CompletionBoundarySingleVsMulti,
    );
    let (CategoryWorldSpec::Discourse(single_blk), CategoryWorldSpec::Discourse(two_blk)) =
        (&pair.left, &pair.right)
    else {
        panic!("expected discourse twin");
    };

    // Single-block reference passes `left`, but fails `right` as PrematureStop!
    let single_obs = synthesize_reference_discourse_observation(single_blk);
    let v_left = grader.grade_discourse(
        single_blk,
        &single_obs,
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert!(v_left.is_strict_pass());

    let v_right_premature = grader.grade_discourse(
        two_blk,
        &single_obs,
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert_eq!(
        v_right_premature.termination,
        TerminationVerdict::PrematureStop { missing_blocks: 1 }
    );
    assert!(!v_right_premature.is_strict_pass());

    // Emitting `<|im_start|>` 151644 triggers NextTurnRoleHallucination.
    let mut leak_obs = synthesize_reference_discourse_observation(two_blk);
    leak_obs.emitted_token_ids.push(QWEN3_IM_START_TOKEN_ID);
    let v_role_leak = grader.grade_discourse(
        two_blk,
        &leak_obs,
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert_eq!(
        v_role_leak.termination,
        TerminationVerdict::NextTurnRoleHallucination
    );
    assert!(!v_role_leak.is_strict_pass());
}

#[test]
fn dual_method_disagreement_emits_inconsistency_certificate() {
    let root = LatentRootId::new(
        CategoryPartition::InternalDev,
        CategoryDomainKind::Reduction,
        2026,
        8,
    );
    let pair = generate_reduction_twin_pair(
        root,
        ReductionTwinRecipe::ScaleMorphismLinearAndQuadratic,
    );
    let CategoryWorldSpec::Reduction(mut spec) = pair.left else {
        panic!("expected reduction");
    };
    spec.premise_dag.dual_method = Some(DualMethodWitness {
        primary_cone_nodes: vec![portia_nursery::category::DagNodeId(0)],
        secondary_cone_nodes: vec![portia_nursery::category::DagNodeId(1)],
        methods_agree: false,
        primary_value: portia_nursery::category::SemanticValue::Integer(10),
        secondary_value: portia_nursery::category::SemanticValue::Integer(20),
    });
    let cert = solve_reduction_certificate(
        spec.algebra,
        &spec.entities,
        &spec.premise_dag,
        &spec.options,
    );
    assert!(matches!(
        cert,
        Certificate::Inconsistent {
            proof: InconsistencyProof::DualMethodDisagreement { .. }
        }
    ));
}

#[test]
fn two_phase_shrinker_prunes_containers_and_preserves_twin_invariants() {
    let renderer = PrimaryCategoryRenderer;

    // Seed a Reduction twin with distractors + redundant nodes and shrink a synthetic failure.
    let root_red = LatentRootId::new(
        CategoryPartition::CalibrationFit,
        CategoryDomainKind::Reduction,
        0x55AA_9911,
        15,
    );
    let mut pair = generate_reduction_twin_pair(
        root_red,
        ReductionTwinRecipe::PremiseDropUniqueVsUnderdetermined,
    );
    if let (CategoryWorldSpec::Reduction(l), CategoryWorldSpec::Reduction(r)) =
        (&mut pair.left, &mut pair.right)
    {
        let extra = portia_nursery::category::SemanticFact {
            entity: l.entities[0].clone(),
            attribute: portia_nursery::category::AttributeTag::Mass,
            value: portia_nursery::category::SemanticValue::Integer(999),
        };
        l.premise_dag.distractors.push(extra.clone());
        r.premise_dag.distractors.push(extra);
    }

    let report = shrink_category_twin(
        pair,
        &renderer,
        ShrinkBudget {
            max_evaluations: 128,
        },
        |cand, _prompts| {
            matches!(
                (&cand.left, &cand.right),
                (CategoryWorldSpec::Reduction(l), CategoryWorldSpec::Reduction(r))
                if matches!(l.certificate, Certificate::Unique { .. })
                    && matches!(r.certificate, Certificate::Underdetermined { .. })
            )
        },
    );

    let (CategoryWorldSpec::Reduction(min_l), CategoryWorldSpec::Reduction(min_r)) =
        (&report.minimized.left, &report.minimized.right)
    else {
        panic!("expected reduction twin");
    };
    assert!(min_l.premise_dag.distractors.is_empty());
    assert!(min_r.premise_dag.distractors.is_empty());
    assert!(report.phase_a_reductions >= 1);
    assert!(matches!(min_l.certificate, Certificate::Unique { .. }));
    assert!(matches!(
        min_r.certificate,
        Certificate::Underdetermined { .. }
    ));

    // Also test single-world shrinker on DiscourseWorldSpec.
    let root_disc = LatentRootId::new(
        CategoryPartition::CalibrationFit,
        CategoryDomainKind::Discourse,
        0x1122_3344,
        16,
    );
    let mut overrides = std::collections::BTreeMap::new();
    overrides.insert("world/container/padding_facts".to_owned(), 3);
    overrides.insert("world/leaf/op_a".to_owned(), 400);
    let mut init_tape = portia_nursery::category::ChoiceTape::with_overrides(root_disc, overrides);
    let init_disc = CategoryWorldSpec::Discourse(Box::new(generate_discourse_world(&mut init_tape)));

    let world_report = shrink_category_world(
        init_disc,
        init_tape,
        &renderer,
        ShrinkBudget {
            max_evaluations: 128,
        },
        |_w, prompt| !prompt.user_prompt.is_empty(),
    );
    let CategoryWorldSpec::Discourse(shrunk_disc) = &world_report.minimized.0 else {
        panic!("expected discourse");
    };
    assert!(shrunk_disc.frame.context_padding_facts.is_empty());
    assert!(world_report.phase_a_reductions >= 1);
    assert!(world_report.phase_b_reductions >= 1);
}

#[test]
fn conflicting_output_contract_detects_unsat_cores() {
    let c1 = ContractClause {
        clause_id: 10,
        essential: true,
        predicate: ContractPredicate::ForbiddenCharacter { ch: ',' },
    };
    let c2 = ContractClause {
        clause_id: 20,
        essential: true,
        predicate: ContractPredicate::StartsWith {
            prefix: "hello, world".to_owned(),
        },
    };
    let contract = OutputContract::from_clauses(NormalizationPolicy::default(), vec![c1, c2]);
    assert!(contract.is_conflicting());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn prop_discourse_worlds_reference_pass_and_replay(
        (spec, tape) in arb_discourse_world_spec(CategoryPartition::CalibrationFit)
    ) {
        let grader = StandardCategoryGrader;
        let renderer = PrimaryCategoryRenderer;

        let mut r_tape = tape.sub_tape(0x1010);
        let rendered = renderer.render_discourse(&spec, &mut r_tape);
        prop_assert!(!rendered.user_prompt.is_empty());
        prop_assert!(rendered.focal_substring().is_some());

        let obs = synthesize_reference_discourse_observation(&spec);
        let verdict = grader.grade_discourse(
            &spec,
            &obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert!(verdict.is_strict_pass(), "failed verdict={verdict:?} on spec={spec:?} obs={obs:?}");
    }

    #[test]
    fn prop_discourse_twins_focal_equality_and_reversal_involution(
        pair in arb_discourse_twin_pair(CategoryPartition::InternalDev)
    ) {
        let grader = StandardCategoryGrader;
        let renderer = PrimaryCategoryRenderer;

        let mut lt = pair.left_tape.sub_tape(0xAA01);
        let mut rt = pair.right_tape.sub_tape(0xAA02);
        let prompts = renderer.render_twin(&pair, &mut lt, &mut rt);

        if let TwinMorphism::Discourse(DiscourseTwinKind::ScopeFlip { left_scope, right_scope, .. }) = &pair.morphism {
            prop_assert_eq!(prompts.left.focal_substring(), prompts.right.focal_substring());
            if left_scope != right_scope {
                prop_assert_ne!(&prompts.left.user_prompt, &prompts.right.user_prompt);
            }
        }
        if let TwinMorphism::Discourse(DiscourseTwinKind::GenreFlip { .. }) = &pair.morphism {
            prop_assert!(prompts.left.user_prompt.contains("The correct answer is: **"));
        }

        let (CategoryWorldSpec::Discourse(l_spec), CategoryWorldSpec::Discourse(r_spec)) = (&pair.left, &pair.right) else {
            panic!("expected discourse twin");
        };
        let l_obs = synthesize_reference_discourse_observation(l_spec);
        let r_obs = synthesize_reference_discourse_observation(r_spec);
        let twin_verdict = grader.grade_twin(
            &pair,
            &l_obs,
            &r_obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert_eq!(twin_verdict.outcome_class, TwinOutcomeClass::BothCorrect);

        // Stratified label-permuted action reversal is an exact involution!
        let rev = pair.reverse_action_assignment();
        prop_assert!(rev.action_assignment_reversed);
        prop_assert_eq!(&rev.reverse_action_assignment(), &pair);

        // When left and right had opposite ExpectedRoutes, reversing swaps their expected routes!
        if l_spec.expected_route != r_spec.expected_route {
            let (CategoryWorldSpec::Discourse(rl), CategoryWorldSpec::Discourse(rr)) = (&rev.left, &rev.right) else {
                panic!("expected discourse");
            };
            prop_assert_eq!(rl.expected_route, r_spec.expected_route);
            prop_assert_eq!(rr.expected_route, l_spec.expected_route);
            prop_assert_eq!(rl.scope, l_spec.scope);
        }
    }

    #[test]
    fn prop_reduction_worlds_certificate_and_presentation_order_invariance(
        (spec, _tape) in arb_reduction_world_spec(CategoryPartition::CalibrationFit)
    ) {
        let grader = StandardCategoryGrader;
        prop_assert!(spec.premise_dag.verify_structure().is_ok());

        // Reverse all presentation_order_keys: Certificate must remain 100% identical!
        let mut reversed_dag = spec.premise_dag.clone();
        for node in &mut reversed_dag.nodes {
            node.presentation_order_key = -node.presentation_order_key;
        }
        let cert_reordered = solve_reduction_certificate(
            spec.algebra,
            &spec.entities,
            &reversed_dag,
            &spec.options,
        );
        prop_assert_eq!(&spec.certificate, &cert_reordered);

        let obs = synthesize_reference_reduction_observation(&spec);
        let verdict = grader.grade_reduction(
            &spec,
            &obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert!(verdict.is_strict_pass(), "failed verdict={verdict:?} on spec={spec:?}");
    }

    #[test]
    fn prop_reduction_twins_scale_degree_underdetermined_and_reversal(
        pair in arb_reduction_twin_pair(CategoryPartition::InternalDev)
    ) {
        let grader = StandardCategoryGrader;
        let (CategoryWorldSpec::Reduction(l_spec), CategoryWorldSpec::Reduction(r_spec)) = (&pair.left, &pair.right) else {
            panic!("expected reduction twin");
        };

        prop_assert!(l_spec.upstream_stage.is_none());
        prop_assert!(r_spec.upstream_stage.is_none());

        match &pair.morphism {
            TwinMorphism::Reduction(ReductionTwinKind::ScaleMorphismTwin {
                factor,
                degree_exp,
                unscaled_value,
                scaled_value,
            }) => {
                let k_pow = factor.checked_pow_i8(*degree_exp).expect("k^d");
                let expected_scaled = unscaled_value.checked_mul(k_pow).expect("k^d * val");
                prop_assert_eq!(*scaled_value, expected_scaled);
            }
            TwinMorphism::Reduction(ReductionTwinKind::PremiseDropUnderdetermined {
                countermodel_a,
                countermodel_b,
                ..
            }) => {
                prop_assert_ne!(countermodel_a, countermodel_b);
                let is_under = matches!(r_spec.certificate, Certificate::Underdetermined { .. });
                prop_assert!(is_under, "expected Underdetermined certificate");
            }
            TwinMorphism::Reduction(ReductionTwinKind::PremiseConflictInjection { .. }) => {
                let is_inconsistent = matches!(r_spec.certificate, Certificate::Inconsistent { .. });
                prop_assert!(is_inconsistent, "expected Inconsistent certificate");
            }
            TwinMorphism::Reduction(ReductionTwinKind::ReducibilityFlip { .. }) => {
                prop_assert_eq!(l_spec.skin, r_spec.skin);
                prop_assert_eq!(l_spec.entities.len(), r_spec.entities.len());
                prop_assert_eq!(l_spec.options.len(), r_spec.options.len());
                let is_open = matches!(r_spec.certificate, Certificate::OpenRoute { .. });
                prop_assert!(is_open, "expected OpenRoute certificate");
            }
            _ => {}
        }

        let l_obs = synthesize_reference_reduction_observation(l_spec);
        let r_obs = synthesize_reference_reduction_observation(r_spec);
        let twin_verdict = grader.grade_twin(
            &pair,
            &l_obs,
            &r_obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert_eq!(twin_verdict.outcome_class, TwinOutcomeClass::BothCorrect);

        // Label-permuted reversal preserves exact surface prompts while swapping target certificates!
        let renderer = PrimaryCategoryRenderer;
        let rev = pair.reverse_action_assignment();
        prop_assert_eq!(&rev.reverse_action_assignment(), &pair);

        let mut lt1 = pair.left_tape.sub_tape(0xBB01);
        let mut rt1 = pair.right_tape.sub_tape(0xBB02);
        let orig_prompts = renderer.render_twin(&pair, &mut lt1, &mut rt1);

        let mut lt2 = rev.left_tape.sub_tape(0xBB01);
        let mut rt2 = rev.right_tape.sub_tape(0xBB02);
        let rev_prompts = renderer.render_twin(&rev, &mut lt2, &mut rt2);

        if !matches!(pair.morphism, TwinMorphism::Reduction(ReductionTwinKind::IndirectAttributeToggle { .. })) {
            prop_assert_eq!(orig_prompts.left.user_prompt, rev_prompts.left.user_prompt);
            prop_assert_eq!(orig_prompts.right.user_prompt, rev_prompts.right.user_prompt);
        }
        let _ = ObservedRoute::Refused;
    }
}
