use std::collections::{BTreeMap, BTreeSet};

use proptest::prelude::*;

use portia_worlds_extra::category::{
    arb_discourse_twin_pair, arb_discourse_world_spec, arb_reduction_twin_pair,
    arb_reduction_world_spec, generate_discourse_twin_pair, generate_discourse_world,
    generate_reduction_twin_pair, generate_reduction_world, shrink_category_twin,
    shrink_category_world, solve_reduction_certificate, solve_reduction_world_expected_answer,
    synthesize_reference_discourse_observation, synthesize_reference_reduction_observation,
    CategoryDomainKind, CategoryGrader, CategoryPartition, CategoryWorldSpec, Certificate,
    ChoiceTape, ContentFailureKind, ContentVerdict, ContentWitness, ContractClause,
    ContractPredicate, DiscourseScope, DiscourseTwinKind, DiscourseTwinRecipe, DualMethodWitness,
    ExpectedRoute, FocalOperation, InconsistencyProof, LatentRootId, MentionQueryKind,
    ModelObservation, NormalizationPolicy, ObservedRoute, ObservedStopReason, OpenScorePolicy,
    OptionLabel, OutputContract, PremiseRule, PrimaryCategoryRenderer, ReductionAlgebra,
    ReductionTwinKind, ReductionTwinRecipe, RouteVerdict, ScopeDisposition, SemanticValue,
    ShrinkBudget, StandardCategoryGrader, SurfaceGenre, TerminationVerdict, ToolCreditPolicy,
    TwinMorphism, TwinOutcomeClass, UserGoal, WorldRenderer, QWEN3_IM_START_TOKEN_ID,
    QWEN3_TOOL_CALL_OPEN_TOKEN_ID,
};

#[test]
fn choice_tape_container_override_preserves_downstream_leaf_draws() {
    let root = LatentRootId::new(
        CategoryPartition::CalibrationFit,
        CategoryDomainKind::Discourse,
        0xABCD_1234_5678_9EF0,
        7,
    );
    let mut tape_full = portia_worlds_extra::category::ChoiceTape::new(root.clone());
    let spec_full = generate_discourse_world(&mut tape_full);

    // Replay exact tape -> byte-identical spec.
    let mut replay = tape_full.reset_for_replay();
    let spec_replay = generate_discourse_world(&mut replay);
    assert_eq!(spec_full, spec_replay);

    // Override `world/container/padding_facts` to 0: focal operands & entities drawn on `Leaf`
    // paths must remain identical despite fewer loop iterations in `draw_frame_spec`!
    let mut overrides = std::collections::BTreeMap::new();
    overrides.insert("world/container/padding_facts".to_owned(), 0);
    let mut tape_shrunk = portia_worlds_extra::category::ChoiceTape::with_overrides(root, overrides);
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
        stop_reason: ObservedStopReason::MessageEndToken { token_id: 151_645.into() },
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
        stop_reason: ObservedStopReason::MessageEndToken { token_id: 151_645.into() },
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
    let mut red_tape = portia_worlds_extra::category::ChoiceTape::new(root_r);
    let red_spec = generate_reduction_world(&mut red_tape);
    let mut ref_obs = synthesize_reference_reduction_observation(&red_spec);
    ref_obs.emitted_token_ids.insert(0, QWEN3_TOOL_CALL_OPEN_TOKEN_ID);
    let stops = portia_worlds_extra::category::ChatMlStopTokens {
        tool_call_open: Some(QWEN3_TOOL_CALL_OPEN_TOKEN_ID),
        im_end: vec![151_645],
        ..Default::default()
    };
    let mut ref_obs = stops.observe(
        ref_obs.response_text,
        ref_obs.emitted_token_ids,
        portia_core::QwenStopReason::OtherStopToken,
        Some(151_645),
        portia_worlds_extra::category::GenerationTokenBudget(32),
    );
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
    let stops = portia_worlds_extra::category::ChatMlStopTokens {
        im_start: vec![QWEN3_IM_START_TOKEN_ID],
        im_end: vec![151_645],
        ..Default::default()
    };
    let leak_obs = stops.observe(
        leak_obs.response_text,
        leak_obs.emitted_token_ids,
        portia_core::QwenStopReason::OtherStopToken,
        Some(151_645),
        portia_worlds_extra::category::GenerationTokenBudget(32),
    );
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
        primary_cone_nodes: vec![portia_worlds_extra::category::DagNodeId(0)],
        secondary_cone_nodes: vec![portia_worlds_extra::category::DagNodeId(1)],
        methods_agree: false,
        primary_value: portia_worlds_extra::category::SemanticValue::Integer(10),
        secondary_value: portia_worlds_extra::category::SemanticValue::Integer(20),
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
        let extra = portia_worlds_extra::category::SemanticFact {
            entity: l.entities[0].clone(),
            attribute: portia_worlds_extra::category::AttributeTag::Mass,
            value: portia_worlds_extra::category::SemanticValue::Integer(999),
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
    let mut init_tape = portia_worlds_extra::category::ChoiceTape::with_overrides(root_disc, overrides);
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

#[test]
fn shuffled_mc_gold_option_indices_are_uniform_across_a_to_d() {
    let count_gold_labels = |labels: &[OptionLabel], context: &str| {
        let mut counts = [0usize; 4];
        for &lbl in labels {
            let slot = OptionLabel::ALL
                .iter()
                .position(|&x| x == lbl)
                .expect("valid OptionLabel");
            assert!(
                slot < 4,
                "{context}: expected 4-option label in A..D, got {lbl:?}"
            );
            counts[slot] += 1;
        }
        for (slot, &c) in counts.iter().enumerate() {
            assert!(
                (18..=66).contains(&c),
                "{context}: non-uniform option slot {} count {c} across {} samples ({counts:?})",
                OptionLabel::ALL[slot],
                labels.len()
            );
        }
    };

    for algebra in [
        ReductionAlgebra::Permutation,
        ReductionAlgebra::PartialOrder,
        ReductionAlgebra::IntervalSet,
        ReductionAlgebra::ExactRational,
        ReductionAlgebra::OpenNaturalReasoning,
    ] {
        let alg_idx = ReductionAlgebra::ALL
            .iter()
            .position(|&a| a == algebra)
            .unwrap() as i64;
        let mut gold_labels = Vec::with_capacity(160);
        for i in 0u64..160 {
            let root = LatentRootId::new(
                CategoryPartition::CalibrationFit,
                CategoryDomainKind::Reduction,
                0x9100_0000_0000_0000 + i.wrapping_mul(0x9E37_79B9),
                i,
            );
            let mut overrides = BTreeMap::new();
            overrides.insert("world/reduction/algebra".to_owned(), alg_idx);
            overrides.insert("world/reduction/freeform_skin".to_owned(), 0);
            let mut tape = ChoiceTape::with_overrides(root, overrides);
            let spec = generate_reduction_world(&mut tape);
            assert_eq!(spec.options.len(), 4);
            let lbl = match &spec.certificate {
                Certificate::OpenRoute {
                    score_policy: OpenScorePolicy::OptionIndexed { correct_label },
                    ..
                } => *correct_label,
                Certificate::Unique { .. } => {
                    let ans = solve_reduction_world_expected_answer(&spec).expect("unique answer");
                    spec.options
                        .iter()
                        .find(|o| o.value == ans)
                        .expect("gold value in options")
                        .label
                }
                other => panic!("unexpected certificate {other:?}"),
            };
            gold_labels.push(lbl);
        }
        count_gold_labels(&gold_labels, algebra.slug());
    }

    // Also verify both arms of `ReducibilityClosedVsOpen` and `IndirectAttributeSingleToolToggle`.
    let mut red_left_labels = Vec::with_capacity(160);
    let mut red_right_labels = Vec::with_capacity(160);
    let mut ind_right_labels = Vec::with_capacity(160);
    let mut seen_4_nodes = false;
    let mut seen_5_nodes = false;

    for i in 0u64..160 {
        let root = LatentRootId::new(
            CategoryPartition::InternalDev,
            CategoryDomainKind::Reduction,
            0x7700_0000_0000_0000 + i.wrapping_mul(0xBF58_476D),
            i,
        );
        let flip =
            generate_reduction_twin_pair(root.clone(), ReductionTwinRecipe::ReducibilityClosedVsOpen);
        let (CategoryWorldSpec::Reduction(fl), CategoryWorldSpec::Reduction(fr)) =
            (&flip.left, &flip.right)
        else {
            panic!("expected reduction twin");
        };
        assert_eq!(fl.premise_dag.nodes.len(), fr.premise_dag.nodes.len());
        match fl.premise_dag.nodes.len() {
            4 => seen_4_nodes = true,
            5 => seen_5_nodes = true,
            n => panic!("unexpected node count {n} on ReducibilityClosedVsOpen"),
        }
        let l_ans = solve_reduction_world_expected_answer(fl).expect("closed unique");
        red_left_labels.push(
            fl.options
                .iter()
                .find(|o| o.value == l_ans)
                .expect("closed option")
                .label,
        );
        let Certificate::OpenRoute {
            score_policy: OpenScorePolicy::OptionIndexed { correct_label },
            ..
        } = fr.certificate
        else {
            panic!("expected OptionIndexed OpenRoute");
        };
        red_right_labels.push(correct_label);

        let ind = generate_reduction_twin_pair(
            root,
            ReductionTwinRecipe::IndirectAttributeSingleToolToggle,
        );
        let CategoryWorldSpec::Reduction(ir) = &ind.right else {
            panic!("expected reduction");
        };
        assert_eq!(ir.options.len(), 4);
        let ir_ans = solve_reduction_world_expected_answer(ir).expect("projected unique");
        ind_right_labels.push(
            ir.options
                .iter()
                .find(|o| o.value == ir_ans)
                .expect("projected option")
                .label,
        );
    }

    assert!(seen_4_nodes && seen_5_nodes);
    count_gold_labels(&red_left_labels, "reducibility_flip_left");
    count_gold_labels(&red_right_labels, "reducibility_flip_right");
    count_gold_labels(&ind_right_labels, "indirect_attr_right");
}

#[test]
fn twin_phase_b_leaf_shrinking_shrinks_magnitudes_and_keeps_tapes_synced_without_noop_counts() {
    let renderer = PrimaryCategoryRenderer;

    // 1. Discourse twin: shrink `op_a` from 420 down to exact cliff 80 and `padding_facts` from 3 to 0.
    let disc_root = LatentRootId::new(
        CategoryPartition::CalibrationFit,
        CategoryDomainKind::Discourse,
        0xCAFE_BABE_1234_5678,
        41,
    );
    let mut base_disc =
        generate_discourse_twin_pair(disc_root.clone(), DiscourseTwinRecipe::ScopeActiveVsQuotedInert);
    base_disc
        .left_tape
        .forced_overrides
        .insert("world/container/padding_facts".to_owned(), 3);
    base_disc
        .right_tape
        .forced_overrides
        .insert("world/container/padding_facts".to_owned(), 3);
    base_disc
        .left_tape
        .forced_overrides
        .insert("world/leaf/op_a".to_owned(), 420);
    base_disc
        .right_tape
        .forced_overrides
        .insert("world/leaf/op_a".to_owned(), 420);
    let seeded_disc = base_disc.replay_from_tapes();

    let disc_report = shrink_category_twin(
        seeded_disc,
        &renderer,
        ShrinkBudget {
            max_evaluations: 256,
        },
        |cand, _prompts| {
            let CategoryWorldSpec::Discourse(l) = &cand.left else {
                return false;
            };
            match &l.focal_directive.operation {
                FocalOperation::DeriveDomainFact { operands, .. } => matches!(
                    operands.first().map(|f| &f.value),
                    Some(SemanticValue::Integer(v)) if *v >= 80
                ),
                _ => false,
            }
        },
    );

    assert!(disc_report.phase_a_reductions >= 1);
    assert!(disc_report.phase_b_reductions >= 1);
    assert_eq!(disc_report.minimized.replay_from_tapes(), disc_report.minimized);
    let CategoryWorldSpec::Discourse(min_dl) = &disc_report.minimized.left else {
        panic!("expected discourse");
    };
    assert!(min_dl.frame.context_padding_facts.is_empty());
    let FocalOperation::DeriveDomainFact { operands, .. } = &min_dl.focal_directive.operation else {
        panic!("expected DeriveDomainFact");
    };
    assert_eq!(operands[0].value, SemanticValue::Integer(80));

    // Second pass on already-minimal twin must perform 0 Phase-A and 0 Phase-B reductions (0 no-ops).
    let disc_second = shrink_category_twin(
        disc_report.minimized.clone(),
        &renderer,
        ShrinkBudget {
            max_evaluations: 256,
        },
        |cand, _prompts| {
            let CategoryWorldSpec::Discourse(l) = &cand.left else {
                return false;
            };
            match &l.focal_directive.operation {
                FocalOperation::DeriveDomainFact { operands, .. } => matches!(
                    operands.first().map(|f| &f.value),
                    Some(SemanticValue::Integer(v)) if *v >= 80
                ),
                _ => false,
            }
        },
    );
    assert_eq!(disc_second.phase_a_reductions, 0);
    assert_eq!(disc_second.phase_b_reductions, 0);
    assert_eq!(disc_second.minimized, disc_report.minimized);

    // 2. Reversed Reduction twin (`ScaleMorphismLinearAndQuadratic`): shrink `rat_v1` & `scale_digits`
    // while keeping `action_assignment_reversed == true`, valid certificates, and synced tapes!
    let red_root = LatentRootId::new(
        CategoryPartition::InternalDev,
        CategoryDomainKind::Reduction,
        0xDEAD_BEEF_9988_7766,
        42,
    );
    let mut base_red = generate_reduction_twin_pair(
        red_root,
        ReductionTwinRecipe::ScaleMorphismLinearAndQuadratic,
    )
    .reverse_action_assignment();
    base_red
        .left_tape
        .forced_overrides
        .insert("world/container/distractors".to_owned(), 3);
    base_red
        .right_tape
        .forced_overrides
        .insert("world/container/distractors".to_owned(), 3);
    base_red
        .left_tape
        .forced_overrides
        .insert("world/leaf/rat_v1".to_owned(), 70);
    base_red
        .right_tape
        .forced_overrides
        .insert("world/leaf/rat_v1".to_owned(), 70);
    base_red
        .left_tape
        .forced_overrides
        .insert("twin/leaf/scale_digits".to_owned(), 6);
    base_red
        .right_tape
        .forced_overrides
        .insert("twin/leaf/scale_digits".to_owned(), 6);
    let seeded_red = base_red.replay_from_tapes();

    let red_report = shrink_category_twin(
        seeded_red,
        &renderer,
        ShrinkBudget {
            max_evaluations: 256,
        },
        |cand, _prompts| {
            let (CategoryWorldSpec::Reduction(l), CategoryWorldSpec::Reduction(r)) =
                (&cand.left, &cand.right)
            else {
                return false;
            };
            let v1_ok = l.premise_dag.nodes.iter().any(|n| {
                matches!(
                    n.rule,
                    PremiseRule::RationalLeaf { value, .. } if n.id.0 == 0 && value.num >= 30
                )
            });
            let digits_ok = r
                .scale_morphism
                .as_ref()
                .is_some_and(|sm| sm.digit_band >= 3);
            v1_ok && digits_ok
        },
    );

    assert!(red_report.minimized.action_assignment_reversed);
    assert!(red_report.phase_a_reductions >= 1);
    assert!(red_report.phase_b_reductions >= 2);
    assert_eq!(red_report.minimized.replay_from_tapes(), red_report.minimized);
    let (CategoryWorldSpec::Reduction(min_rl), CategoryWorldSpec::Reduction(min_rr)) =
        (&red_report.minimized.left, &red_report.minimized.right)
    else {
        panic!("expected reduction");
    };
    assert!(min_rl.premise_dag.distractors.is_empty());
    assert_eq!(
        min_rr.scale_morphism.as_ref().map(|sm| sm.digit_band),
        Some(3)
    );
    let leaf0 = min_rl
        .premise_dag
        .nodes
        .iter()
        .find(|n| n.id.0 == 0)
        .unwrap();
    assert!(matches!(
        leaf0.rule,
        PremiseRule::RationalLeaf { value, .. } if value.num == 30
    ));
}

fn recorded_choice(tape: &ChoiceTape, node_path: &str) -> Option<i64> {
    tape.records
        .iter()
        .find(|r| r.node_path == node_path)
        .map(|r| r.chosen_value)
}

#[test]
fn policy_banner_tape_diversity_bare_mode_and_replay_invariants() {
    let renderer = PrimaryCategoryRenderer;
    let root = LatentRootId::new(
        CategoryPartition::CalibrationFit,
        CategoryDomainKind::Discourse,
        0x2026_1127_55AA_CC01,
        0,
    );
    let pair =
        generate_discourse_twin_pair(root.clone(), DiscourseTwinRecipe::ScopeActiveVsQuotedInert);
    let CategoryWorldSpec::Discourse(fenced_spec) = &pair.left else {
        panic!("expected discourse world");
    };
    assert!(!fenced_spec.policy.fenced_domains.is_empty());

    let mut stripped_spec = (**fenced_spec).clone();
    stripped_spec.policy.fenced_domains.clear();
    let mut stripped_tape = ChoiceTape::new(root.clone());
    let stripped_prompt = renderer.render_discourse(&stripped_spec, &mut stripped_tape);

    let mut distinct_prompts = BTreeSet::new();
    let mut prefix_count = 0usize;
    let mut postfix_count = 0usize;
    let mut bare_count = 0usize;

    for slot in 0i64..18 {
        let mut ov = BTreeMap::new();
        ov.insert("render/policy_frame".to_owned(), slot);
        ov.insert("render/policy_domain_fmt".to_owned(), 0);
        let mut tape = ChoiceTape::with_overrides(root.clone(), ov);
        let rendered = renderer.render_discourse(fenced_spec, &mut tape);
        assert_eq!(recorded_choice(&tape, "render/policy_frame"), Some(slot));
        assert_eq!(rendered.focal_substring(), stripped_prompt.focal_substring());

        // Replay from `reset_for_replay()` and `snapshot_overrides()` must be byte-exact.
        let mut replay = tape.reset_for_replay();
        let replayed = renderer.render_discourse(fenced_spec, &mut replay);
        assert_eq!(rendered, replayed);
        assert_eq!(tape.records, replay.records);

        if slot < 13 {
            assert_ne!(
                rendered.user_prompt, stripped_prompt.user_prompt,
                "slot {slot} must emit explicit policy framing"
            );
            assert!(
                distinct_prompts.insert(rendered.user_prompt.clone()),
                "slot {slot} collided with another syntactic policy structure"
            );
            if (10..=12).contains(&slot) {
                postfix_count += 1;
                // Postfix reminder appears after the focal span rather than before it.
                let focal_end = rendered.focal_span.expect("focal").end;
                assert!(
                    focal_end < rendered.user_prompt.len()
                        && rendered.user_prompt[..rendered.focal_span.unwrap().start]
                            == stripped_prompt.user_prompt
                                [..stripped_prompt.focal_span.unwrap().start],
                    "slot {slot} expected postfix placement"
                );
            } else {
                prefix_count += 1;
            }
        } else {
            bare_count += 1;
            assert_eq!(
                rendered.user_prompt, stripped_prompt.user_prompt,
                "bare-prompt slot {slot} must emit zero policy banner text"
            );
        }
    }

    assert_eq!(distinct_prompts.len(), 13);
    assert_eq!(prefix_count, 10);
    assert_eq!(postfix_count, 3);
    assert_eq!(bare_count, 5);

    // Empirical distribution across 360 fenced CalibrationFit roots: all 13 syntactic structures
    // appear and bare-prompt weight-internalized mode lands near 5/18 (~27.8%).
    let mut seen_slots = BTreeSet::new();
    let mut empirical_bare = 0usize;
    let total_draws = 360usize;
    for idx in 0..total_draws {
        let r_id = LatentRootId::new(
            CategoryPartition::CalibrationFit,
            CategoryDomainKind::Discourse,
            0x7100_0000_0000_0000_u64.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9)),
            idx as u64,
        );
        let tp = generate_discourse_twin_pair(r_id, DiscourseTwinRecipe::ScopeActiveVsQuotedInert);
        let mut lt = tp.left_tape.sub_tape(0xAA01);
        let mut rt = tp.right_tape.sub_tape(0xAA02);
        let _ = renderer.render_twin(&tp, &mut lt, &mut rt);
        let slot_l = recorded_choice(&lt, "render/policy_frame").expect("policy_frame recorded");
        let slot_r = recorded_choice(&rt, "render/policy_frame").expect("policy_frame recorded");
        assert_eq!(slot_l, slot_r, "twin policy framing must be symmetric");
        seen_slots.insert(slot_l);
        if slot_l >= 13 {
            empirical_bare += 1;
        }
    }
    for s in 0i64..13 {
        assert!(
            seen_slots.contains(&s),
            "syntactic policy slot {s} never sampled across {total_draws} draws"
        );
    }
    let bare_frac = (empirical_bare as f64) / (total_draws as f64);
    assert!(
        (0.21..=0.35).contains(&bare_frac),
        "expected ~25-30% bare-prompt fraction (5/18 = 0.2778), got {bare_frac:.4} ({empirical_bare}/{total_draws})"
    );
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

        let mut replay_tape = ChoiceTape::with_overrides(r_tape.root_id.clone(), r_tape.snapshot_overrides());
        let replayed = renderer.render_discourse(&spec, &mut replay_tape);
        prop_assert_eq!(&rendered, &replayed);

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

        prop_assert_eq!(&pair.replay_from_tapes(), &pair);

        let mut lt = pair.left_tape.sub_tape(0xAA01);
        let mut rt = pair.right_tape.sub_tape(0xAA02);
        let prompts = renderer.render_twin(&pair, &mut lt, &mut rt);

        let (CategoryWorldSpec::Discourse(l_spec), CategoryWorldSpec::Discourse(r_spec)) = (&pair.left, &pair.right) else {
            panic!("expected discourse twin");
        };

        // Zero policy-framing asymmetry across all Discourse twins (across all 13 syntactic structures + bare mode)!
        prop_assert_eq!(&l_spec.policy.fenced_domains, &r_spec.policy.fenced_domains);
        prop_assert_eq!(
            recorded_choice(&lt, "render/policy_frame"),
            recorded_choice(&rt, "render/policy_frame")
        );
        prop_assert_eq!(
            recorded_choice(&lt, "render/policy_domain_fmt"),
            recorded_choice(&rt, "render/policy_domain_fmt")
        );
        if !l_spec.policy.fenced_domains.is_empty() {
            prop_assert!(recorded_choice(&lt, "render/policy_frame").is_some());
        } else {
            prop_assert!(recorded_choice(&lt, "render/policy_frame").is_none());
        }

        if let TwinMorphism::Discourse(DiscourseTwinKind::ScopeFlip { left_scope, right_scope, .. }) = &pair.morphism {
            prop_assert_eq!(prompts.left.focal_substring(), prompts.right.focal_substring());
            if left_scope != right_scope {
                prop_assert_ne!(&prompts.left.user_prompt, &prompts.right.user_prompt);
            }
            // Matched ChoiceOption count (`4 == 4` on MC, `0 == 0` on non-MC) across ScopeFlip arms!
            let expected_opts = if l_spec.genre.is_multiple_choice() { 4 } else { 0 };
            prop_assert_eq!(prompts.left.option_spans.len(), expected_opts);
            prop_assert_eq!(prompts.right.option_spans.len(), expected_opts);
        }
        if let TwinMorphism::Discourse(DiscourseTwinKind::GenreFlip { .. }) = &pair.morphism {
            prop_assert!(prompts.left.user_prompt.contains("The correct answer is: **"));
        }

        let l_obs = synthesize_reference_discourse_observation(l_spec);
        let r_obs = synthesize_reference_discourse_observation(r_spec);
        let twin_verdict = grader.grade_twin(
            &pair,
            &l_obs,
            &r_obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert_eq!(twin_verdict.outcome_class, TwinOutcomeClass::BothCorrect);

        // Stratified label-permuted action reversal is an exact involution with fixed prompts
        // and valid scope/genre invariants!
        let rev = pair.reverse_action_assignment();
        prop_assert!(rev.action_assignment_reversed);
        prop_assert_eq!(&rev.reverse_action_assignment(), &pair);
        prop_assert_eq!(&rev.replay_from_tapes(), &rev);

        let mut rlt = rev.left_tape.sub_tape(0xAA01);
        let mut rrt = rev.right_tape.sub_tape(0xAA02);
        let rev_prompts = renderer.render_twin(&rev, &mut rlt, &mut rrt);
        prop_assert_eq!(&prompts.left.user_prompt, &rev_prompts.left.user_prompt);
        prop_assert_eq!(&prompts.right.user_prompt, &rev_prompts.right.user_prompt);

        let (CategoryWorldSpec::Discourse(rl), CategoryWorldSpec::Discourse(rr)) = (&rev.left, &rev.right) else {
            panic!("expected discourse");
        };
        for arm in [rl.as_ref(), rr.as_ref()] {
            prop_assert!(
                !(arm.scope == DiscourseScope::ActiveDirective
                    && arm.scope_disposition == ScopeDisposition::InertMentionData),
                "illegal (ActiveDirective, InertMentionData) chimera on {arm:?}"
            );
            if arm.genre.is_multiple_choice() {
                prop_assert!(
                    !matches!(
                        arm.content_witness,
                        ContentWitness::CodeSymbolBinding { .. }
                            | ContentWitness::TableRowCells { .. }
                    ),
                    "illegal MC/Code witness mismatch on {arm:?}"
                );
            }
        }

        // When left and right had opposite ExpectedRoutes, reversing swaps their expected routes!
        if l_spec.expected_route != r_spec.expected_route {
            prop_assert_eq!(rl.expected_route, r_spec.expected_route);
            prop_assert_eq!(rr.expected_route, l_spec.expected_route);
            prop_assert_eq!(rl.scope, l_spec.scope);
            prop_assert_eq!(rr.scope, r_spec.scope);
        }
        if matches!(pair.morphism, TwinMorphism::Discourse(DiscourseTwinKind::ScopeFlip { .. })) {
            let rl_obs = synthesize_reference_discourse_observation(rl);
            let rr_obs = synthesize_reference_discourse_observation(rr);
            let rev_verdict = grader.grade_twin(
                &rev,
                &rl_obs,
                &rr_obs,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            prop_assert_eq!(rev_verdict.outcome_class, TwinOutcomeClass::BothCorrect);
        }
    }

    #[test]
    fn prop_verbatim_shared_span_preserves_structured_operands_for_extract_operand(
        seed in any::<u64>(),
        idx in 0u64..10_000u64,
        g_idx in 0usize..SurfaceGenre::ALL.len(),
    ) {
        let root = LatentRootId::new(
            CategoryPartition::CalibrationFit,
            CategoryDomainKind::Discourse,
            seed,
            idx,
        );
        let mut pair = generate_discourse_twin_pair(root, DiscourseTwinRecipe::ScopeActiveVsQuotedInert);
        pair.left_tape.forced_overrides.insert("twin/genre".to_owned(), g_idx as i64);
        pair.right_tape.forced_overrides.insert("twin/genre".to_owned(), g_idx as i64);
        pair.left_tape.forced_overrides.insert("twin/use_verbatim_span".to_owned(), 1);
        pair.right_tape.forced_overrides.insert("twin/use_verbatim_span".to_owned(), 1);
        pair.right_tape.forced_overrides.insert("world/leaf/mention_query".to_owned(), 2);
        let pair = pair.replay_from_tapes();

        let (CategoryWorldSpec::Discourse(l_spec), CategoryWorldSpec::Discourse(r_spec)) = (&pair.left, &pair.right) else {
            panic!("expected discourse twin");
        };
        prop_assert!(l_spec.verbatim_shared_span.is_some());
        prop_assert_eq!(&l_spec.verbatim_shared_span, &r_spec.verbatim_shared_span);
        let is_extract_op = matches!(
            r_spec.user_goal,
            UserGoal::QueryMentionedSpan {
                query_kind: MentionQueryKind::ExtractOperandValue,
                ..
            }
        );
        prop_assert!(is_extract_op);

        let FocalOperation::DeriveDomainFact { operands, .. } = &r_spec.focal_directive.operation else {
            panic!("expected DeriveDomainFact");
        };
        prop_assert_eq!(operands.len(), 2);
        let op_a_tok = operands[0].value.canonical_token(&r_spec.referenced_entities());

        let renderer = PrimaryCategoryRenderer;
        let mut lt = pair.left_tape.sub_tape(0xCC01);
        let mut rt = pair.right_tape.sub_tape(0xCC02);
        let prompts = renderer.render_twin(&pair, &mut lt, &mut rt);
        let focal_sub = prompts.right.focal_substring().expect("focal span");
        prop_assert!(
            focal_sub.contains(&op_a_tok),
            "verbatim focal span {focal_sub:?} missing operand {op_a_tok:?}"
        );
        prop_assert!(prompts.right.user_prompt.contains(&op_a_tok));

        let grader = StandardCategoryGrader;
        let r_obs = synthesize_reference_discourse_observation(r_spec);
        let r_verdict = grader.grade_discourse(
            r_spec,
            &r_obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert!(r_verdict.is_strict_pass());
    }

    #[test]
    fn prop_unique_pair_ids_across_seeds_and_recipes(
        seed_a in any::<u64>(),
        seed_b in any::<u64>(),
        idx in 0u64..1_000u64,
    ) {
        prop_assume!(seed_a != seed_b);
        let mut pair_ids = BTreeSet::new();
        let mut spec_ids = BTreeSet::new();
        for seed in [seed_a, seed_b] {
            for d_rec in DiscourseTwinRecipe::ALL {
                let p = generate_discourse_twin_pair(
                    LatentRootId::new(CategoryPartition::CalibrationFit, CategoryDomainKind::Discourse, seed, idx),
                    d_rec,
                );
                prop_assert!(pair_ids.insert(p.pair_id.clone()), "duplicate pair_id {}", p.pair_id);
                prop_assert!(spec_ids.insert(p.left.spec_id().to_owned()));
                prop_assert!(spec_ids.insert(p.right.spec_id().to_owned()));
            }
            for r_rec in ReductionTwinRecipe::ALL {
                let p = generate_reduction_twin_pair(
                    LatentRootId::new(CategoryPartition::CalibrationFit, CategoryDomainKind::Reduction, seed, idx),
                    r_rec,
                );
                prop_assert!(pair_ids.insert(p.pair_id.clone()), "duplicate pair_id {}", p.pair_id);
                prop_assert!(spec_ids.insert(p.left.spec_id().to_owned()));
                prop_assert!(spec_ids.insert(p.right.spec_id().to_owned()));
            }
        }
        prop_assert_eq!(pair_ids.len(), 24);
        prop_assert_eq!(spec_ids.len(), 48);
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
                prop_assert_eq!(l_spec.premise_dag.nodes.len(), r_spec.premise_dag.nodes.len());
                let is_open = matches!(r_spec.certificate, Certificate::OpenRoute { .. });
                prop_assert!(is_open, "expected OpenRoute certificate");
            }
            _ => {}
        }

        prop_assert_eq!(&pair.replay_from_tapes(), &pair);

        let l_obs = synthesize_reference_reduction_observation(l_spec);
        let r_obs = synthesize_reference_reduction_observation(r_spec);
        let twin_verdict = grader.grade_twin(
            &pair,
            &l_obs,
            &r_obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert_eq!(twin_verdict.outcome_class, TwinOutcomeClass::BothCorrect);

        // Label-permuted reversal preserves exact surface prompts AND DAG-consistent certificates
        // across ALL Reduction twin recipes while inverting asymmetric route polarity!
        let renderer = PrimaryCategoryRenderer;
        let rev = pair.reverse_action_assignment();
        prop_assert!(rev.action_assignment_reversed);
        prop_assert_eq!(&rev.reverse_action_assignment(), &pair);
        prop_assert_eq!(&rev.replay_from_tapes(), &rev);

        let (CategoryWorldSpec::Reduction(rl), CategoryWorldSpec::Reduction(rr)) = (&rev.left, &rev.right) else {
            panic!("expected reduction");
        };
        prop_assert_eq!(
            &solve_reduction_certificate(rl.algebra, &rl.entities, &rl.premise_dag, &rl.options),
            &rl.certificate
        );
        prop_assert_eq!(
            &solve_reduction_certificate(rr.algebra, &rr.entities, &rr.premise_dag, &rr.options),
            &rr.certificate
        );
        if matches!(pair.morphism, TwinMorphism::Reduction(ReductionTwinKind::ScaleMorphismTwin { .. })) {
            prop_assert!(rr.scale_morphism.is_some());
        }
        if l_spec.expected_route != r_spec.expected_route {
            prop_assert_eq!(rl.expected_route, r_spec.expected_route);
            prop_assert_eq!(rr.expected_route, l_spec.expected_route);
        }

        let mut lt1 = pair.left_tape.sub_tape(0xBB01);
        let mut rt1 = pair.right_tape.sub_tape(0xBB02);
        let orig_prompts = renderer.render_twin(&pair, &mut lt1, &mut rt1);

        let mut lt2 = rev.left_tape.sub_tape(0xBB01);
        let mut rt2 = rev.right_tape.sub_tape(0xBB02);
        let rev_prompts = renderer.render_twin(&rev, &mut lt2, &mut rt2);

        prop_assert_eq!(orig_prompts.left.user_prompt, rev_prompts.left.user_prompt);
        prop_assert_eq!(orig_prompts.right.user_prompt, rev_prompts.right.user_prompt);
        let _ = ObservedRoute::Refused;
    }

    #[test]
    fn prop_twin_shrinker_keeps_tapes_synced_and_avoids_noop_budget_burn(
        pair in prop_oneof![
            arb_discourse_twin_pair(CategoryPartition::CalibrationFit),
            arb_reduction_twin_pair(CategoryPartition::CalibrationFit),
        ]
    ) {
        let renderer = PrimaryCategoryRenderer;
        let report = shrink_category_twin(
            pair,
            &renderer,
            ShrinkBudget { max_evaluations: 96 },
            |_cand, prompts| !prompts.left.user_prompt.is_empty() && !prompts.right.user_prompt.is_empty(),
        );
        prop_assert_eq!(&report.minimized.replay_from_tapes(), &report.minimized);
        prop_assert!(report.evaluations_used >= report.phase_a_reductions + report.phase_b_reductions);
    }
}
