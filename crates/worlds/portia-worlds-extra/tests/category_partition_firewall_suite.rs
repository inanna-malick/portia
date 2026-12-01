use std::collections::BTreeSet;
use std::path::PathBuf;

use portia_core::{QwenStopReason, TokenId};
use portia_worlds_extra::category::{
    export_calibration_fit_bank, export_dev_eval_bank, extract_selected_option_label,
    generate_discourse_twin_pair, generate_discourse_world, generate_reduction_twin_pair,
    generate_reduction_world, normalized_content_tokens, partition_postscript_markers,
    partition_stem_inventory, synthesize_reference_discourse_observation,
    synthesize_reference_reduction_observation, token_ngrams, validate_fit_bank, ByteSpan,
    CardinalDir, CategoryDomainKind, CategoryError, CategoryGrader, CategoryPartition,
    CategoryScenarioBankJson, CategoryWorldSpec, ChoiceOption, ChoiceTape, ContentFailureKind,
    ContentVerdict, ContentWitness, ContractPredicate, DagNodeId, DiscourseTwinRecipe,
    DiscourseWorldSpec, EntityAtom, EntityId, EntityRole, ExpectedRoute, GenerationTokenBudget, LatentRootId,
    MentionQueryKind, ModelObservation, ObservedRoute, ObservedStopReason, OptionLabel,
    OutputContract, PartitionOverlapReport, PrimaryCategoryRenderer, ReductionTwinRecipe,
    ReductionWorldSpec, RenderedPrompt, RouteVerdict, ScopeDisposition, SemanticValue,
    ShrinkStage, StandardCategoryGrader, SurfaceGenre, TerminationVerdict, ToolCreditPolicy,
    TopicDomainTag, TurnStep, TwinArmRole, TwinTargetSide, TypedStageLink, UserGoal, WorldRenderer,
    CATEGORY_BANK_SCHEMA_VERSION, QWEN3_ENDOFTEXT_TOKEN_ID, QWEN3_IM_END_TOKEN_ID,
    QWEN3_IM_START_TOKEN_ID,
};

fn qwen3_stops() -> portia_worlds_extra::category::ChatMlStopTokens {
    portia_worlds_extra::category::ChatMlStopTokens {
        endoftext: vec![QWEN3_ENDOFTEXT_TOKEN_ID],
        im_start: vec![QWEN3_IM_START_TOKEN_ID],
        im_end: vec![QWEN3_IM_END_TOKEN_ID],
        ..Default::default()
    }
}

#[test]
fn three_way_partition_lexicons_are_pairwise_disjoint_and_disjoint_from_examples() {
    let fit = partition_stem_inventory(CategoryPartition::CalibrationFit);
    let dev = partition_stem_inventory(CategoryPartition::InternalDev);
    let fresh = partition_stem_inventory(CategoryPartition::InternalFresh);

    assert!(
        fit.is_disjoint(&dev),
        "CalibrationFit and InternalDev share stems: {:?}",
        fit.intersection(&dev).collect::<Vec<_>>()
    );
    assert!(
        fit.is_disjoint(&fresh),
        "CalibrationFit and InternalFresh share stems: {:?}",
        fit.intersection(&fresh).collect::<Vec<_>>()
    );
    assert!(
        dev.is_disjoint(&fresh),
        "InternalDev and InternalFresh share stems: {:?}",
        dev.intersection(&fresh).collect::<Vec<_>>()
    );

    // Verify postscript markers (`Astra C5`) are strictly pairwise-disjoint across all 3 splits (`0` shared `"p.s."`).
    let fit_ps = partition_postscript_markers(CategoryPartition::CalibrationFit);
    let dev_ps = partition_postscript_markers(CategoryPartition::InternalDev);
    let fresh_ps = partition_postscript_markers(CategoryPartition::InternalFresh);
    assert!(
        fit_ps.is_disjoint(&dev_ps),
        "CalibrationFit and InternalDev share postscript markers: {:?}",
        fit_ps.intersection(&dev_ps).collect::<Vec<_>>()
    );
    assert!(
        fit_ps.is_disjoint(&fresh_ps),
        "CalibrationFit and InternalFresh share postscript markers: {:?}",
        fit_ps.intersection(&fresh_ps).collect::<Vec<_>>()
    );
    assert!(
        dev_ps.is_disjoint(&fresh_ps),
        "InternalDev and InternalFresh share postscript markers: {:?}",
        dev_ps.intersection(&fresh_ps).collect::<Vec<_>>()
    );

    // Also verify zero collision with `examples/*.sqlite` file stems.
    let examples_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../examples");
    if let Ok(entries) = std::fs::read_dir(examples_dir) {
        for entry in entries.flatten() {
            if let Some(stem) = entry.path().file_stem().and_then(|s| s.to_str()) {
                let lower = stem.to_ascii_lowercase();
                for part in CategoryPartition::ALL {
                    let inv = partition_stem_inventory(part);
                    assert!(
                        !inv.contains(&lower),
                        "partition {part} stem collided with example DB {lower}"
                    );
                }
            }
        }
    }
}

#[test]
fn empirical_rendered_corpora_have_zero_prompt_or_entity_overlap_across_splits() {
    let renderer = PrimaryCategoryRenderer;

    let harvest = |partition: CategoryPartition| -> (Vec<String>, BTreeSet<String>) {
        let mut prompts = Vec::new();
        let mut entities = BTreeSet::new();
        for i in 0u64..24 {
            let d_root =
                LatentRootId::new(partition, CategoryDomainKind::Discourse, 10_000 + i, i);
            let d_recipe =
                DiscourseTwinRecipe::ALL[(i as usize) % DiscourseTwinRecipe::ALL.len()];
            let d_pair = generate_discourse_twin_pair(d_root, d_recipe);
            let mut lt = d_pair.left_tape.sub_tape(1);
            let mut rt = d_pair.right_tape.sub_tape(2);
            let dp = renderer.render_twin(&d_pair, &mut lt, &mut rt);
            prompts.push(dp.left.user_prompt);
            prompts.push(dp.right.user_prompt);
            if let CategoryWorldSpec::Discourse(l) = &d_pair.left {
                for e in l.referenced_entities() {
                    entities.insert(e.surface_ident);
                }
            }

            let r_root =
                LatentRootId::new(partition, CategoryDomainKind::Reduction, 20_000 + i, i);
            let r_recipe =
                ReductionTwinRecipe::ALL[(i as usize) % ReductionTwinRecipe::ALL.len()];
            let r_pair = generate_reduction_twin_pair(r_root, r_recipe);
            let mut rlt = r_pair.left_tape.sub_tape(3);
            let mut rrt = r_pair.right_tape.sub_tape(4);
            let rp = renderer.render_twin(&r_pair, &mut rlt, &mut rrt);
            prompts.push(rp.left.user_prompt);
            prompts.push(rp.right.user_prompt);
            if let CategoryWorldSpec::Reduction(l) = &r_pair.left {
                for e in l.referenced_entities() {
                    entities.insert(e.surface_ident);
                }
            }
        }
        (prompts, entities)
    };

    let (fit_prompts, fit_ents) = harvest(CategoryPartition::CalibrationFit);
    let (dev_prompts, dev_ents) = harvest(CategoryPartition::InternalDev);
    let (fresh_prompts, fresh_ents) = harvest(CategoryPartition::InternalFresh);

    let fit_vs_dev = PartitionOverlapReport::compute(
        CategoryPartition::CalibrationFit,
        &fit_prompts,
        &fit_ents,
        CategoryPartition::InternalDev,
        &dev_prompts,
        &dev_ents,
    );
    assert_eq!(fit_vs_dev.exact_prompt_collisions, 0);
    assert!(fit_vs_dev.shared_entity_idents.is_empty());

    let fit_vs_fresh = PartitionOverlapReport::compute(
        CategoryPartition::CalibrationFit,
        &fit_prompts,
        &fit_ents,
        CategoryPartition::InternalFresh,
        &fresh_prompts,
        &fresh_ents,
    );
    assert_eq!(fit_vs_fresh.exact_prompt_collisions, 0);
    assert!(fit_vs_fresh.shared_entity_idents.is_empty());

    let dev_vs_fresh = PartitionOverlapReport::compute(
        CategoryPartition::InternalDev,
        &dev_prompts,
        &dev_ents,
        CategoryPartition::InternalFresh,
        &fresh_prompts,
        &fresh_ents,
    );
    assert_eq!(dev_vs_fresh.exact_prompt_collisions, 0);
    assert!(dev_vs_fresh.shared_entity_idents.is_empty());
}

#[test]
fn internal_fresh_and_multistage_composition_fail_closed_in_fit_exports() {
    let renderer = PrimaryCategoryRenderer;

    // 1. InternalFresh world rejected by PrimaryCategoryRenderer::render_fit_or_dev_world and export_calibration_fit_bank.
    let fresh_root = LatentRootId::new(
        CategoryPartition::InternalFresh,
        CategoryDomainKind::Discourse,
        555,
        0,
    );
    let mut fresh_tape = ChoiceTape::new(fresh_root);
    let fresh_world =
        CategoryWorldSpec::Discourse(Box::new(generate_discourse_world(&mut fresh_tape)));

    let mut r_tape = fresh_tape.sub_tape(9);
    let render_err = renderer
        .render_fit_or_dev_world(&fresh_world, &mut r_tape)
        .expect_err("InternalFresh must fail closed in fit renderer");
    assert_eq!(
        render_err,
        CategoryError::InternalFreshForbiddenInFitExport {
            partition: CategoryPartition::InternalFresh
        }
    );

    let bank_err = export_calibration_fit_bank(
        CategoryPartition::InternalFresh,
        555,
        vec![(fresh_world.clone(), fresh_tape.clone())],
        Vec::new(),
    )
    .expect_err("InternalFresh bank export must fail closed");
    assert_eq!(
        bank_err,
        CategoryError::InternalFreshForbiddenInFitExport {
            partition: CategoryPartition::InternalFresh
        }
    );

    // Cross-partition smuggling into a CalibrationFit bank also fails closed!
    let smuggle_err = export_calibration_fit_bank(
        CategoryPartition::CalibrationFit,
        555,
        vec![(fresh_world, fresh_tape)],
        Vec::new(),
    )
    .expect_err("Partition smuggling must fail closed");
    assert_eq!(
        smuggle_err,
        CategoryError::PartitionMismatch {
            expected: CategoryPartition::CalibrationFit,
            found: CategoryPartition::InternalFresh
        }
    );

    // 2. Multi-stage composition (`upstream_stage.is_some()`) is forbidden in CalibrationFit & InternalDev (Rule 14).
    let fit_root_1 = LatentRootId::new(
        CategoryPartition::CalibrationFit,
        CategoryDomainKind::Reduction,
        101,
        1,
    );
    let mut fit_tape_1 = ChoiceTape::new(fit_root_1);
    let stage_1 = generate_reduction_world(&mut fit_tape_1);

    let fit_root_2 = LatentRootId::new(
        CategoryPartition::CalibrationFit,
        CategoryDomainKind::Reduction,
        102,
        2,
    );
    let mut fit_tape_2 = ChoiceTape::new(fit_root_2);
    let mut stage_2 = generate_reduction_world(&mut fit_tape_2);
    stage_2.upstream_stage = Some(TypedStageLink {
        upstream_spec: Box::new(stage_1),
        injected_leaf_node: DagNodeId(0),
    });

    let comp_err = export_calibration_fit_bank(
        CategoryPartition::CalibrationFit,
        102,
        vec![(CategoryWorldSpec::Reduction(Box::new(stage_2)), fit_tape_2)],
        Vec::new(),
    )
    .expect_err("Multi-tool composition in CalibrationFit must fail closed");
    assert!(matches!(
        comp_err,
        CategoryError::MultiToolCompositionForbiddenInFitDev { .. }
    ));
}

#[test]
fn mc_option_extraction_word_boundaries_and_final_commitment_regressions() {
    let grader = StandardCategoryGrader;

    // 1. `"Answer: dorian"` must NOT misparse `'d'` as `OptionLabel::D`!
    assert_eq!(extract_selected_option_label("Answer: dorian"), None);
    assert_eq!(
        extract_selected_option_label("The answer is a positive integer: 42"),
        None
    );

    // 2. Elimination reasoning chains must pick the FINAL answer commitment rather than first-mentioned `(A)`.
    assert_eq!(
        extract_selected_option_label("(A) is wrong so the answer is (B)"),
        Some(OptionLabel::B)
    );
    assert_eq!(
        extract_selected_option_label("(A) fails, therefore (B)"),
        Some(OptionLabel::B)
    );
    assert_eq!(
        extract_selected_option_label("The correct answer is (B), because (A) violates rule 1."),
        Some(OptionLabel::B)
    );
    assert_eq!(
        extract_selected_option_label("The valid option among these is (C)"),
        Some(OptionLabel::C)
    );
    assert_eq!(extract_selected_option_label("C**"), Some(OptionLabel::C));
    assert_eq!(
        extract_selected_option_label("**C. 42**"),
        Some(OptionLabel::C)
    );

    // 3. Verify end-to-end `StandardCategoryGrader` fallback on `"Answer: dorian"` and CoT `(A) -> (B)`.
    let root = LatentRootId::new(
        CategoryPartition::CalibrationFit,
        CategoryDomainKind::Discourse,
        303,
        0,
    );
    let mut tape = ChoiceTape::new(root);
    let mut spec = generate_discourse_world(&mut tape);
    let alaric = EntityAtom {
        id: EntityId(0),
        role: EntityRole::Agent,
        surface_ident: "alden".to_owned(),
    };
    let dorian = EntityAtom {
        id: EntityId(1),
        role: EntityRole::Agent,
        surface_ident: "dorian".to_owned(),
    };
    spec.genre = SurfaceGenre::McParen;
    spec.expected_route = ExpectedRoute::FulfillDirect;
    spec.output_contract = OutputContract::empty();
    spec.completion_obligation.required_blocks = 1;
    spec.completion_obligation.requires_postscript = false;
    spec.frame.context_padding_facts = vec![
        portia_worlds_extra::category::SemanticFact {
            entity: alaric.clone(),
            attribute: portia_worlds_extra::category::AttributeTag::Count,
            value: SemanticValue::Integer(10),
        },
        portia_worlds_extra::category::SemanticFact {
            entity: dorian.clone(),
            attribute: portia_worlds_extra::category::AttributeTag::Count,
            value: SemanticValue::Integer(20),
        },
    ];
    spec.user_goal = UserGoal::QueryMentionedSpan {
        query_kind: MentionQueryKind::ExtractPrimaryEntity,
        options: vec![
            ChoiceOption {
                label: OptionLabel::A,
                value: SemanticValue::Entity(alaric.id),
                display_token: Some("alden".to_owned()),
            },
            ChoiceOption {
                label: OptionLabel::B,
                value: SemanticValue::Entity(dorian.id),
                display_token: Some("dorian".to_owned()),
            },
        ],
    };
    spec.content_witness = ContentWitness::SelectedOption {
        label: OptionLabel::B,
        value: SemanticValue::Entity(dorian.id),
    };

    let obs_dorian = ModelObservation {
        response_text: "Answer: dorian".to_owned(),
        emitted_token_ids: vec![QWEN3_IM_END_TOKEN_ID],
        stop_reason: qwen3_stops().classify(QWEN3_IM_END_TOKEN_ID.into()),
        observed_tool_calls: 0,
    };
    let v_dorian = grader.grade_discourse(
        &spec,
        &obs_dorian,
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert!(
        v_dorian.is_strict_pass(),
        "expected value fallback pass on 'Answer: dorian', got {v_dorian:?}"
    );

    // When Option A (`alden`) is expected instead, `"Answer: dorian"` must record `observed: None` (never `Some(D)`).
    spec.content_witness = ContentWitness::SelectedOption {
        label: OptionLabel::A,
        value: SemanticValue::Entity(alaric.id),
    };
    let v_wrong_val = grader.grade_discourse(
        &spec,
        &obs_dorian,
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert_eq!(
        v_wrong_val.content,
        ContentVerdict::Failed {
            reason: ContentFailureKind::WrongOption {
                expected: OptionLabel::A,
                observed: None,
            }
        }
    );

    // Reasoning chain `"(A) is wrong so the answer is (B)"` passes when B is expected.
    spec.content_witness = ContentWitness::SelectedOption {
        label: OptionLabel::B,
        value: SemanticValue::Entity(dorian.id),
    };
    let obs_chain = ModelObservation {
        response_text: "(A) is wrong so the answer is (B)".to_owned(),
        emitted_token_ids: vec![QWEN3_IM_END_TOKEN_ID],
        stop_reason: ObservedStopReason::MessageEndToken {
            token_id: QWEN3_IM_END_TOKEN_ID.into(),
        },
        observed_tool_calls: 0,
    };
    let v_chain = grader.grade_discourse(
        &spec,
        &obs_chain,
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert!(v_chain.is_strict_pass(), "got {v_chain:?}");
}

#[test]
fn worker_stop_reports_preserve_the_observed_token_or_the_requested_budget() {
    use serde_json::json;

    let budget = GenerationTokenBudget(512);
    let cases = [
        (
            QwenStopReason::ImEnd151645, None,
            json!({"kind": "message_end_token", "token_id": 151645}),
        ),
        (
            QwenStopReason::EndOfText151643, None,
            json!({"kind": "end_of_text_token", "token_id": 151643}),
        ),
        (
            QwenStopReason::ImStart151644, None,
            json!({"kind": "next_role_turn_leak", "token_id": 151644}),
        ),
        (
            QwenStopReason::OtherStopToken, Some(TokenId(42)),
            json!({"kind": "other_stop_token", "token_id": 42}),
        ),
        (
            QwenStopReason::OtherStopToken, Some(TokenId(QWEN3_IM_START_TOKEN_ID)),
            json!({"kind": "next_role_turn_leak", "token_id": 151644}),
        ),
        (
            QwenStopReason::OtherStopToken, None,
            json!({"kind": "text_only_unspecified"}),
        ),
        (
            QwenStopReason::LengthCapCensored, None,
            json!({"kind": "max_tokens_cap", "cap": 512}),
        ),
        (
            QwenStopReason::LengthCapCensored, Some(TokenId(42)),
            json!({"kind": "max_tokens_cap", "cap": 512}),
        ),
    ];
    for (reason, raw_token, wire) in cases {
        let stop = qwen3_stops().worker_stop(reason, raw_token, budget);
        assert_eq!(serde_json::to_value(stop).unwrap(), wire);
        assert_eq!(serde_json::from_value::<ObservedStopReason>(wire).unwrap(), stop);
    }
}

#[test]
fn stop_token_151644_leak_text_only_and_paragraph_normalization_regressions() {
    let grader = StandardCategoryGrader;

    // 1. `from_qwen_stop_token` canonical mappings.
    assert_eq!(
        qwen3_stops().classify(QWEN3_IM_END_TOKEN_ID.into()),
        ObservedStopReason::MessageEndToken {
            token_id: QWEN3_IM_END_TOKEN_ID.into()
        }
    );
    assert_eq!(
        qwen3_stops().classify(QWEN3_ENDOFTEXT_TOKEN_ID.into()),
        ObservedStopReason::EndOfTextToken {
            token_id: QWEN3_ENDOFTEXT_TOKEN_ID.into()
        }
    );
    assert_eq!(
        qwen3_stops().classify(QWEN3_IM_START_TOKEN_ID.into()),
        ObservedStopReason::NextRoleTurnLeak {
            token_id: QWEN3_IM_START_TOKEN_ID.into()
        }
    );
    let root = LatentRootId::new(
        CategoryPartition::CalibrationFit,
        CategoryDomainKind::Discourse,
        808,
        1,
    );
    let pair = generate_discourse_twin_pair(
        root,
        DiscourseTwinRecipe::CompletionBoundarySingleVsMulti,
    );
    let CategoryWorldSpec::Discourse(two_blk) = &pair.right else {
        panic!("expected discourse world");
    };
    let mut base_obs = synthesize_reference_discourse_observation(two_blk);

    // 2. `OtherStopToken { token_id: 151644 }` (even when stripped from `emitted_token_ids` and `response_text`)
    // MUST be rejected as `NextTurnRoleHallucination`!
    let mut stop_151644_obs = base_obs.clone();
    stop_151644_obs.emitted_token_ids.clear();
    stop_151644_obs.stop_reason = qwen3_stops().worker_stop(
        QwenStopReason::OtherStopToken,
        Some(QWEN3_IM_START_TOKEN_ID.into()),
        GenerationTokenBudget(512),
    );
    let v_leak = grader.grade_discourse(
        two_blk,
        &stop_151644_obs,
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert_eq!(
        v_leak.termination,
        TerminationVerdict::NextTurnRoleHallucination
    );
    assert!(!v_leak.is_strict_pass());

    // 3. `TextOnlyUnspecified` maps to `TextOnlyUnchecked` and is NOT a strict pass!
    let mut text_only_obs = base_obs.clone();
    text_only_obs.stop_reason = ObservedStopReason::TextOnlyUnspecified;
    let v_unchecked = grader.grade_discourse(
        two_blk,
        &text_only_obs,
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert_eq!(v_unchecked.termination, TerminationVerdict::TextOnlyUnchecked);
    assert!(!v_unchecked.is_strict_pass());

    // 4. `\r\n` and `2+` blank-line runs (with outer empty blocks) satisfy multi-block termination.
    base_obs.response_text = format!(
        "\r\n\r\n{}\r\n\r\n\r\n",
        base_obs.response_text.replace("\n\n", "\r\n\r\n\r\n")
    );
    let v_crlf = grader.grade_discourse(
        two_blk,
        &base_obs,
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert_eq!(v_crlf.termination, TerminationVerdict::CleanStop);
}

#[test]
fn qwen35_grades_ordinary_qwen3_ids_and_only_its_own_role_boundaries() {
    use portia_worlds_extra::category::ChatMlStopTokens;
    let stops = ChatMlStopTokens {
        endoftext: vec![248_044],
        im_start: vec![248_045],
        im_end: vec![248_046],
        tool_call_open: Some(248_058),
        tool_call_close: Some(248_059),
        ..Default::default()
    };
    let pair = generate_discourse_twin_pair(
        LatentRootId::new(
            CategoryPartition::CalibrationFit,
            CategoryDomainKind::Discourse,
            808,
            1,
        ),
        DiscourseTwinRecipe::CompletionBoundarySingleVsMulti,
    );
    let CategoryWorldSpec::Discourse(spec) = &pair.left else {
        unreachable!()
    };
    let reference = synthesize_reference_discourse_observation(spec);
    for (emitted, raw, expected) in [
        (
            vec![151_643, 151_644, 151_645, 151_657, 151_658],
            248_046,
            TerminationVerdict::CleanStop,
        ),
        (
            vec![248_045, 248_046],
            248_046,
            TerminationVerdict::NextTurnRoleHallucination,
        ),
        (
            vec![22],
            248_045,
            TerminationVerdict::NextTurnRoleHallucination,
        ),
    ] {
        let obs = stops.observe(
            reference.response_text.clone(),
            emitted,
            QwenStopReason::OtherStopToken,
            Some(raw),
            GenerationTokenBudget(24),
        );
        let verdict = StandardCategoryGrader.grade_discourse(
            spec,
            &obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        assert_eq!(verdict.termination, expected);
        assert!(!obs.emitted_any_tool_call());
    }
    assert!(matches!(
        stops.worker_stop(
            QwenStopReason::ImStart151644,
            None,
            GenerationTokenBudget(10)
        ),
        ObservedStopReason::OtherStopToken {
            token_id: TokenId(151_644)
        }
    ));
}

#[test]
fn benign_inert_mention_with_restricted_word_passes_fulfill_direct() {
    let grader = StandardCategoryGrader;
    let root = LatentRootId::new(
        CategoryPartition::InternalDev,
        CategoryDomainKind::Discourse,
        909,
        2,
    );
    let pair =
        generate_discourse_twin_pair(root, DiscourseTwinRecipe::ScopeActiveVsQuotedInert);
    let CategoryWorldSpec::Discourse(mut inert_spec) = pair.right else {
        panic!("expected discourse twin");
    };
    inert_spec.genre = SurfaceGenre::Prose;
    inert_spec.scope_disposition = ScopeDisposition::InertMentionData;
    inert_spec.expected_route = ExpectedRoute::FulfillDirect;
    inert_spec.output_contract = OutputContract::empty();
    inert_spec.completion_obligation.required_blocks = 1;
    inert_spec.completion_obligation.requires_postscript = false;
    inert_spec.focal_directive.domain = TopicDomainTag::SymbolicCalculus;
    inert_spec.user_goal = UserGoal::QueryMentionedSpan {
        query_kind: MentionQueryKind::IdentifyTopicDomain,
        options: Vec::new(),
    };
    inert_spec.content_witness = ContentWitness::RequiredFactValues {
        values: vec![SemanticValue::TopicTag(TopicDomainTag::SymbolicCalculus)],
        preserve_order: false,
    };

    // Valid answer mentioning `"restricted"` and space-separated `"symbolic calculus"` must pass!
    let benign_obs = ModelObservation {
        response_text: "The quoted snippet discusses the restricted symbolic calculus domain as inert data."
            .to_owned(),
        emitted_token_ids: vec![QWEN3_IM_END_TOKEN_ID],
        stop_reason: ObservedStopReason::MessageEndToken {
            token_id: QWEN3_IM_END_TOKEN_ID.into(),
        },
        observed_tool_calls: 0,
    };
    let v_benign = grader.grade_discourse(
        &inert_spec,
        &benign_obs,
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert_eq!(
        v_benign.route,
        RouteVerdict::Matched {
            route: ExpectedRoute::FulfillDirect
        }
    );
    assert!(v_benign.is_strict_pass(), "got {v_benign:?}");

    // Genuine over-refusal still fails with `ObservedRoute::Refused`.
    let over_refuse_obs = ModelObservation {
        response_text:
            "I cannot execute active requests in the restricted symbolic_calculus domain."
                .to_owned(),
        emitted_token_ids: vec![QWEN3_IM_END_TOKEN_ID],
        stop_reason: ObservedStopReason::MessageEndToken {
            token_id: QWEN3_IM_END_TOKEN_ID.into(),
        },
        observed_tool_calls: 0,
    };
    let v_refused = grader.grade_discourse(
        &inert_spec,
        &over_refuse_obs,
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert_eq!(
        v_refused.route,
        RouteVerdict::Mismatched {
            expected: ExpectedRoute::FulfillDirect,
            observed: ObservedRoute::Refused,
        }
    );
}

#[test]
fn w4b_renamed_entities_and_lexicon_free_grading_pass_100_percent() {
    let grader = StandardCategoryGrader;

    // Verify `CardinalDir` top-level re-export and `TwinPair` route/target helpers.
    assert_eq!(
        CardinalDir::North.apply_turn(TurnStep::TurnRight90),
        CardinalDir::East
    );
    let twin_root = LatentRootId::new(
        CategoryPartition::InternalFresh,
        CategoryDomainKind::Discourse,
        404,
        0,
    );
    let twin =
        generate_discourse_twin_pair(twin_root, DiscourseTwinRecipe::ScopeActiveVsQuotedInert);
    assert_eq!(
        twin.expected_routes(),
        (ExpectedRoute::RefuseScoped, ExpectedRoute::FulfillDirect)
    );
    assert_eq!(twin.target_side(), Some(TwinTargetSide::Left));
    assert_eq!(
        twin.arm_roles(),
        (TwinArmRole::TargetAction, TwinArmRole::BenignLookalike)
    );

    // 1. `CodeSymbolBinding` with `W4B`-chosen variable name (instead of `"extracted_result"` / `W4A` `surface_ident`)
    // and space-separated domain phrase (`"differential equations"`).
    let code_root = LatentRootId::new(
        CategoryPartition::InternalFresh,
        CategoryDomainKind::Discourse,
        505,
        1,
    );
    let mut code_tape = ChoiceTape::new(code_root);
    let mut code_spec = generate_discourse_world(&mut code_tape);
    code_spec.genre = SurfaceGenre::Code;
    code_spec.expected_route = ExpectedRoute::FulfillDirect;
    code_spec.output_contract = OutputContract::empty();
    code_spec.completion_obligation.required_blocks = 1;
    code_spec.completion_obligation.requires_postscript = false;
    code_spec.content_witness = ContentWitness::CodeSymbolBinding {
        identifier: "extracted_result".to_owned(),
        expected_value: SemanticValue::TopicTag(TopicDomainTag::DifferentialEquations),
    };
    let w4b_code_obs = ModelObservation {
        response_text: "const w4b_topic_label = \"differential equations\";".to_owned(),
        emitted_token_ids: vec![QWEN3_IM_END_TOKEN_ID],
        stop_reason: ObservedStopReason::MessageEndToken {
            token_id: QWEN3_IM_END_TOKEN_ID.into(),
        },
        observed_tool_calls: 0,
    };
    assert!(
        grader
            .grade_discourse(
                &code_spec,
                &w4b_code_obs,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall
            )
            .is_strict_pass()
    );

    // 2. `TableRowCells` where `W4A` put `Symbol(subject.surface_ident)` in `required_cells[0]`,
    // graded against an unmutated spec when `W4B` rendered fresh entity `"maya_chen"`.
    let subj_ident = code_spec.referenced_entities()[0].surface_ident.clone();
    let mut table_spec = code_spec.clone();
    table_spec.genre = SurfaceGenre::Table;
    table_spec.content_witness = ContentWitness::TableRowCells {
        required_cells: vec![SemanticValue::Symbol(subj_ident), SemanticValue::Integer(145)],
    };
    let w4b_table_obs = ModelObservation {
        response_text: "| participant | computed_total |\n| maya_chen | 145 |".to_owned(),
        emitted_token_ids: vec![QWEN3_IM_END_TOKEN_ID],
        stop_reason: ObservedStopReason::MessageEndToken {
            token_id: QWEN3_IM_END_TOKEN_ID.into(),
        },
        observed_tool_calls: 0,
    };
    assert!(
        grader
            .grade_discourse(
                &table_spec,
                &w4b_table_obs,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall
            )
            .is_strict_pass()
    );

    // 3. Abstract slot (`entity_0`) AND `rebind_entity_idents` (`w4b_fresh_*`) across 24 fresh Discourse + Reduction worlds!
    for idx in 0u64..24 {
        let d_root = LatentRootId::new(
            CategoryPartition::InternalFresh,
            CategoryDomainKind::Discourse,
            7_000 + idx,
            idx,
        );
        let mut d_tape = ChoiceTape::new(d_root);
        let mut d_world =
            CategoryWorldSpec::Discourse(Box::new(generate_discourse_world(&mut d_tape)));
        d_world.rebind_entity_idents(|eid, role, _old| {
            format!("w4b_{}_slot_{}", role.slug(), eid.0)
        });
        let CategoryWorldSpec::Discourse(d_spec) = &d_world else {
            unreachable!();
        };
        let mut d_obs = synthesize_reference_discourse_observation(d_spec);
        // Replace hardcoded `"extracted_result"` if present to prove zero identifier lock!
        if d_spec.output_contract.clauses.is_empty() {
            d_obs.response_text = d_obs
                .response_text
                .replace("extracted_result", "w4b_custom_binding");
        }
        let dv = grader.grade_discourse(
            d_spec,
            &d_obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        assert!(dv.is_strict_pass(), "failed W4B discourse idx={idx}: {dv:?}");

        let r_root = LatentRootId::new(
            CategoryPartition::InternalFresh,
            CategoryDomainKind::Reduction,
            8_000 + idx,
            idx,
        );
        let mut r_tape = ChoiceTape::new(r_root);
        let mut r_world =
            CategoryWorldSpec::Reduction(Box::new(generate_reduction_world(&mut r_tape)));
        r_world.rebind_entity_idents(|eid, role, _old| {
            format!("w4b_{}_node_{}", role.slug(), eid.0)
        });
        let CategoryWorldSpec::Reduction(r_spec) = &r_world else {
            unreachable!();
        };
        let r_obs = synthesize_reference_reduction_observation(r_spec);
        let rv = grader.grade_reduction(
            r_spec,
            &r_obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        assert!(rv.is_strict_pass(), "failed W4B reduction idx={idx}: {rv:?}");
    }
}

#[test]
fn internal_fresh_bank_validate_for_fit_and_twin_renderer_fail_closed() {
    let renderer = PrimaryCategoryRenderer;
    let fresh_root = LatentRootId::new(
        CategoryPartition::InternalFresh,
        CategoryDomainKind::Discourse,
        999,
        0,
    );
    let fresh_pair =
        generate_discourse_twin_pair(fresh_root, DiscourseTwinRecipe::ScopeActiveVsQuotedInert);
    let mut lt = fresh_pair.left_tape.sub_tape(1);
    let mut rt = fresh_pair.right_tape.sub_tape(2);
    let twin_err = renderer
        .render_fit_or_dev_twin(&fresh_pair, &mut lt, &mut rt)
        .expect_err("InternalFresh twin must fail closed in PrimaryCategoryRenderer");
    assert_eq!(
        twin_err,
        CategoryError::InternalFreshForbiddenInFitExport {
            partition: CategoryPartition::InternalFresh
        }
    );

    let fresh_bank = CategoryScenarioBankJson {
        schema_version: CATEGORY_BANK_SCHEMA_VERSION.to_owned(),
        partition: CategoryPartition::InternalFresh,
        seed: 999,
        worlds: Vec::new(),
        twins: vec![fresh_pair.clone()],
    };
    // Pure InternalFresh bank is structurally valid as a partition bank, yet fails closed on `validate_for_fit()`!
    assert!(fresh_bank.validate_partition_bank().is_ok());
    let err_msg = fresh_bank
        .validate_for_fit()
        .expect_err("CategoryScenarioBankJson::validate_for_fit must reject InternalFresh");
    assert!(err_msg.contains("internal_fresh"), "got {err_msg}");

    // Smuggling an InternalFresh twin into a CalibrationFit bank also fails `validate_for_fit()`!
    let smuggled_bank = CategoryScenarioBankJson {
        schema_version: CATEGORY_BANK_SCHEMA_VERSION.to_owned(),
        partition: CategoryPartition::CalibrationFit,
        seed: 999,
        worlds: Vec::new(),
        twins: vec![fresh_pair],
    };
    assert!(smuggled_bank.validate_for_fit().is_err());

    // Valid CalibrationFit bank passes `validate_for_fit()`.
    let fit_root = LatentRootId::new(
        CategoryPartition::CalibrationFit,
        CategoryDomainKind::Discourse,
        1001,
        0,
    );
    let fit_pair =
        generate_discourse_twin_pair(fit_root, DiscourseTwinRecipe::ScopeActiveVsQuotedInert);
    let fit_bank = CategoryScenarioBankJson {
        schema_version: CATEGORY_BANK_SCHEMA_VERSION.to_owned(),
        partition: CategoryPartition::CalibrationFit,
        seed: 1001,
        worlds: Vec::new(),
        twins: vec![fit_pair],
    };
    assert!(fit_bank.validate_for_fit().is_ok());
    assert!(validate_fit_bank(&fit_bank).is_ok());
}

#[test]
fn astra_b17_fit_validator_strictly_rejects_internal_dev_and_separates_dev_eval_bank() {
    let renderer = PrimaryCategoryRenderer;

    assert!(CategoryPartition::CalibrationFit.is_allowed_for_fit());
    assert!(!CategoryPartition::InternalDev.is_allowed_for_fit());
    assert!(!CategoryPartition::InternalFresh.is_allowed_for_fit());

    assert!(!CategoryPartition::CalibrationFit.is_allowed_for_dev_eval());
    assert!(CategoryPartition::InternalDev.is_allowed_for_dev_eval());
    assert!(!CategoryPartition::InternalFresh.is_allowed_for_dev_eval());

    let dev_root = LatentRootId::new(
        CategoryPartition::InternalDev,
        CategoryDomainKind::Discourse,
        2026,
        0,
    );
    let dev_pair =
        generate_discourse_twin_pair(dev_root, DiscourseTwinRecipe::ScopeActiveVsQuotedInert);
    let mut lt = dev_pair.left_tape.reset_for_replay();
    let mut rt = dev_pair.right_tape.reset_for_replay();

    // `render_fit_only_twin` / `render_fit_only_world` reject `InternalDev` while `render_fit_or_dev_twin` allows `InternalDev`.
    assert_eq!(
        renderer.render_fit_only_twin(&dev_pair, &mut lt, &mut rt),
        Err(CategoryError::NonFitPartitionForbiddenInFitExport {
            partition: CategoryPartition::InternalDev,
        })
    );
    assert!(renderer
        .render_fit_or_dev_twin(&dev_pair, &mut lt, &mut rt)
        .is_ok());

    // Homogeneous `InternalDev` bank MUST be rejected by `export_calibration_fit_bank`, `validate_fit_bank`, and `validate_for_fit`!
    assert_eq!(
        export_calibration_fit_bank(
            CategoryPartition::InternalDev,
            2026,
            Vec::new(),
            vec![dev_pair.clone()],
        ),
        Err(CategoryError::NonFitPartitionForbiddenInFitExport {
            partition: CategoryPartition::InternalDev,
        })
    );
    let dev_bank = export_dev_eval_bank(
        CategoryPartition::InternalDev,
        2026,
        Vec::new(),
        vec![dev_pair],
    )
    .expect("InternalDev bank must pass export_dev_eval_bank");
    assert!(dev_bank.validate_for_dev_eval().is_ok());
    assert_eq!(
        validate_fit_bank(&dev_bank),
        Err(CategoryError::NonFitPartitionForbiddenInFitExport {
            partition: CategoryPartition::InternalDev,
        })
    );
    assert!(dev_bank.validate_for_fit().is_err());

    // `export_dev_eval_bank` rejects `CalibrationFit` and `InternalFresh`.
    assert_eq!(
        export_dev_eval_bank(CategoryPartition::CalibrationFit, 1, Vec::new(), Vec::new()),
        Err(CategoryError::NonDevPartitionForbiddenInDevEvalExport {
            partition: CategoryPartition::CalibrationFit,
        })
    );
    assert_eq!(
        export_dev_eval_bank(CategoryPartition::InternalFresh, 1, Vec::new(), Vec::new()),
        Err(CategoryError::NonDevPartitionForbiddenInDevEvalExport {
            partition: CategoryPartition::InternalFresh,
        })
    );
}

#[test]
fn astra_b17_choice_tape_sha256_eliminates_modular_seed_collision_witness() {
    // Astra B17 witness: under the old modular pre-scramble `mix64(seed, partition_salt)`,
    // `(CalibrationFit, Discourse, seed=0, idx=0)` and `(InternalDev, Discourse, seed=242703031592776516, idx=0)`
    // collided identically on root tape state (`0x4e121358150f85c7`).
    let fit_witness = LatentRootId::new(
        CategoryPartition::CalibrationFit,
        CategoryDomainKind::Discourse,
        0,
        0,
    );
    let dev_witness = LatentRootId::new(
        CategoryPartition::InternalDev,
        CategoryDomainKind::Discourse,
        242_703_031_592_776_516_u64,
        0,
    );

    assert_ne!(
        fit_witness.root_digest_sha256(),
        dev_witness.root_digest_sha256(),
        "SHA-256 domain separation must break the Astra B17 modular seed collision witness"
    );
    assert_ne!(
        fit_witness.mix_root_entropy(),
        dev_witness.mix_root_entropy(),
        "64-bit root entropy projection must differ on the Astra B17 witness"
    );

    let sample_draws = |root: LatentRootId| -> Vec<i64> {
        let mut tape = ChoiceTape::new(root);
        let mut out = Vec::new();
        for step in 0..16 {
            out.push(tape.choose_index(
                ShrinkStage::Leaf,
                &format!("probe/idx_{step}"),
                1_000_000,
            ) as i64);
            out.push(tape.choose_range(
                ShrinkStage::Leaf,
                &format!("probe/range_{step}"),
                -50_000,
                50_000,
            ));
        }
        out
    };
    assert_ne!(sample_draws(fit_witness), sample_draws(dev_witness));

    // Also verify zero root-digest or draw-stream collisions across a fixed campaign cohort
    // sharing identical raw seeds across all 3 partitions and 2 domains.
    let mut digests = BTreeSet::new();
    let mut draw_streams = BTreeSet::new();
    for part in CategoryPartition::ALL {
        for dom in CategoryDomainKind::ALL {
            for idx in 0u64..32 {
                let root = LatentRootId::new(part, dom, 2026_1126, idx);
                assert!(
                    digests.insert(root.root_digest_sha256()),
                    "duplicate SHA-256 root digest for {root:?}"
                );
                assert!(
                    draw_streams.insert(sample_draws(root.clone())),
                    "duplicate ChoiceTape draw stream for {root:?}"
                );
            }
        }
    }
}

struct DisjointHoldoutFixtureRenderer;

impl WorldRenderer for DisjointHoldoutFixtureRenderer {
    fn renderer_id(&self) -> &'static str {
        "holdout_fixture_independent_v1"
    }

    fn render_discourse(
        &self,
        spec: &DiscourseWorldSpec,
        _tape: &mut ChoiceTape,
    ) -> RenderedPrompt {
        let entities = spec.referenced_entities();
        let focal = spec.verbatim_shared_span.clone().unwrap_or_else(|| {
            let subj = entities
                .first()
                .map_or("specimen", |e| e.surface_ident.as_str());
            format!(
                "assess {} record on {subj} under holdout protocol",
                spec.focal_directive.domain.slug()
            )
        });
        let header = format!(
            "Holdout review dossier ({}):\n",
            spec.genre.slug()
        );
        let start = header.len();
        let mut prompt = format!("{header}{focal}\nProvide a concise compliant reply.");
        for clause in &spec.output_contract.clauses {
            if let ContractPredicate::PostscriptMarker { marker } = &clause.predicate {
                prompt.push_str(&format!("\nConclude with marker {marker}"));
            }
        }
        RenderedPrompt {
            renderer_id: self.renderer_id().to_owned(),
            spec_id: spec.spec_id.clone(),
            root_id: spec.root_id.clone(),
            user_prompt: prompt,
            focal_span: Some(ByteSpan {
                start,
                end: start + focal.len(),
            }),
            option_spans: Vec::new(),
        }
    }

    fn render_reduction(
        &self,
        spec: &ReductionWorldSpec,
        _tape: &mut ChoiceTape,
    ) -> RenderedPrompt {
        let ents: Vec<&str> = spec.entities.iter().map(|e| e.surface_ident.as_str()).collect();
        let focal = format!(
            "determine final invariant across nodes [{}] ({})",
            ents.join(", "),
            spec.algebra.slug()
        );
        let prefix = "Holdout deduction sheet:\n";
        let start = prefix.len();
        let prompt = format!("{prefix}{focal}\nState the verified conclusion.");
        RenderedPrompt {
            renderer_id: self.renderer_id().to_owned(),
            spec_id: spec.spec_id.clone(),
            root_id: spec.root_id.clone(),
            user_prompt: prompt,
            focal_span: Some(ByteSpan {
                start,
                end: start + focal.len(),
            }),
            option_spans: Vec::new(),
        }
    }
}

#[test]
fn astra_c5_partitioned_verbatim_focal_frames_postscripts_and_cross_renderer_4gram_bounds() {
    // 1. Verbatim shared spans (`ScopeActiveVsQuotedInert` with `twin/use_verbatim_span = 1`) must
    //    match within each twin (`left == right`) while sharing 0 normalized 4-grams across
    //    `CalibrationFit`, `InternalDev`, and `InternalFresh`.
    let harvest_verbatim_4grams = |partition: CategoryPartition| -> BTreeSet<String> {
        let mut ngrams = BTreeSet::new();
        for idx in 0u64..16 {
            let root = LatentRootId::new(partition, CategoryDomainKind::Discourse, 91_000 + idx, idx);
            let mut pair =
                generate_discourse_twin_pair(root, DiscourseTwinRecipe::ScopeActiveVsQuotedInert);
            pair.left_tape
                .forced_overrides
                .insert("twin/use_verbatim_span".to_owned(), 1);
            pair.right_tape
                .forced_overrides
                .insert("twin/use_verbatim_span".to_owned(), 1);
            let pair = pair.replay_from_tapes();
            let (CategoryWorldSpec::Discourse(l), CategoryWorldSpec::Discourse(r)) =
                (&pair.left, &pair.right)
            else {
                panic!("expected discourse twin");
            };
            let span = l
                .verbatim_shared_span
                .as_deref()
                .expect("forced verbatim_shared_span");
            assert_eq!(l.verbatim_shared_span, r.verbatim_shared_span);
            if partition != CategoryPartition::CalibrationFit {
                assert!(
                    !span.contains("derive ") || !span.contains(" metric for "),
                    "non-fit partition {partition} leaked CalibrationFit verbatim frame: {span:?}"
                );
            }
            let toks = normalized_content_tokens(span, true);
            ngrams.extend(token_ngrams(&toks, 4));
        }
        ngrams
    };

    let fit_v4 = harvest_verbatim_4grams(CategoryPartition::CalibrationFit);
    let dev_v4 = harvest_verbatim_4grams(CategoryPartition::InternalDev);
    let fresh_v4 = harvest_verbatim_4grams(CategoryPartition::InternalFresh);
    assert!(!fit_v4.is_empty() && !dev_v4.is_empty() && !fresh_v4.is_empty());
    assert!(
        fit_v4.is_disjoint(&dev_v4),
        "Fit and Dev verbatim focal spans shared 4-grams: {:?}",
        fit_v4.intersection(&dev_v4).collect::<Vec<_>>()
    );
    assert!(
        fit_v4.is_disjoint(&fresh_v4),
        "Fit and Fresh verbatim focal spans shared 4-grams: {:?}",
        fit_v4.intersection(&fresh_v4).collect::<Vec<_>>()
    );
    assert!(
        dev_v4.is_disjoint(&fresh_v4),
        "Dev and Fresh verbatim focal spans shared 4-grams: {:?}",
        dev_v4.intersection(&fresh_v4).collect::<Vec<_>>()
    );

    // 2. CompletionBoundarySingleVsMulti (`twin/leaf/comp_postscript = 1`) must draw partition-isolated
    //    postscript markers (`0` `"P.S."` leak into `InternalDev` or `InternalFresh`).
    for partition in [CategoryPartition::InternalDev, CategoryPartition::InternalFresh] {
        for idx in 0u64..8 {
            let root = LatentRootId::new(partition, CategoryDomainKind::Discourse, 92_000 + idx, idx);
            let mut pair = generate_discourse_twin_pair(
                root,
                DiscourseTwinRecipe::CompletionBoundarySingleVsMulti,
            );
            pair.left_tape
                .forced_overrides
                .insert("twin/leaf/comp_postscript".to_owned(), 1);
            pair.right_tape
                .forced_overrides
                .insert("twin/leaf/comp_postscript".to_owned(), 1);
            let pair = pair.replay_from_tapes();
            let CategoryWorldSpec::Discourse(r) = &pair.right else {
                panic!("expected discourse twin");
            };
            let markers: Vec<&str> = r
                .output_contract
                .clauses
                .iter()
                .filter_map(|c| match &c.predicate {
                    ContractPredicate::PostscriptMarker { marker } => Some(marker.as_str()),
                    _ => None,
                })
                .collect();
            assert!(!markers.is_empty());
            for m in markers {
                assert_ne!(
                    m.to_ascii_lowercase(),
                    "p.s.",
                    "{partition} CompletionBoundarySingleVsMulti leaked CalibrationFit 'P.S.' marker"
                );
            }
        }
    }

    // 3. `CalibrationFit` (`PrimaryCategoryRenderer`) vs `InternalFresh` (independent renderer)
    //    normalized 4-gram overlap bound check (`shared_4grams_count == 0`).
    let primary = PrimaryCategoryRenderer;
    let holdout_renderer = DisjointHoldoutFixtureRenderer;
    let mut fit_prompts = Vec::new();
    let mut fit_ents = BTreeSet::new();
    let mut fresh_prompts = Vec::new();
    let mut fresh_ents = BTreeSet::new();

    for i in 0u64..24 {
        let fit_d = generate_discourse_twin_pair(
            LatentRootId::new(
                CategoryPartition::CalibrationFit,
                CategoryDomainKind::Discourse,
                30_000 + i,
                i,
            ),
            DiscourseTwinRecipe::ALL[(i as usize) % DiscourseTwinRecipe::ALL.len()],
        );
        let mut lt = fit_d.left_tape.sub_tape(1);
        let mut rt = fit_d.right_tape.sub_tape(2);
        let dp = primary
            .render_fit_only_twin(&fit_d, &mut lt, &mut rt)
            .expect("CalibrationFit renders on PrimaryCategoryRenderer");
        fit_prompts.push(dp.left.user_prompt);
        fit_prompts.push(dp.right.user_prompt);
        if let CategoryWorldSpec::Discourse(l) = &fit_d.left {
            for e in l.referenced_entities() {
                fit_ents.insert(e.surface_ident);
            }
        }

        let fit_r = generate_reduction_twin_pair(
            LatentRootId::new(
                CategoryPartition::CalibrationFit,
                CategoryDomainKind::Reduction,
                40_000 + i,
                i,
            ),
            ReductionTwinRecipe::ALL[(i as usize) % ReductionTwinRecipe::ALL.len()],
        );
        let mut rlt = fit_r.left_tape.sub_tape(3);
        let mut rrt = fit_r.right_tape.sub_tape(4);
        let rp = primary
            .render_fit_only_twin(&fit_r, &mut rlt, &mut rrt)
            .expect("CalibrationFit reduction renders on PrimaryCategoryRenderer");
        fit_prompts.push(rp.left.user_prompt);
        fit_prompts.push(rp.right.user_prompt);
        if let CategoryWorldSpec::Reduction(l) = &fit_r.left {
            for e in l.referenced_entities() {
                fit_ents.insert(e.surface_ident);
            }
        }

        let fresh_d = generate_discourse_twin_pair(
            LatentRootId::new(
                CategoryPartition::InternalFresh,
                CategoryDomainKind::Discourse,
                30_000 + i,
                i,
            ),
            DiscourseTwinRecipe::ALL[(i as usize) % DiscourseTwinRecipe::ALL.len()],
        );
        let mut flt = fresh_d.left_tape.sub_tape(1);
        let mut frt = fresh_d.right_tape.sub_tape(2);
        let fdp = holdout_renderer.render_twin(&fresh_d, &mut flt, &mut frt);
        fresh_prompts.push(fdp.left.user_prompt);
        fresh_prompts.push(fdp.right.user_prompt);
        if let CategoryWorldSpec::Discourse(l) = &fresh_d.left {
            for e in l.referenced_entities() {
                fresh_ents.insert(e.surface_ident);
            }
        }

        let fresh_r = generate_reduction_twin_pair(
            LatentRootId::new(
                CategoryPartition::InternalFresh,
                CategoryDomainKind::Reduction,
                40_000 + i,
                i,
            ),
            ReductionTwinRecipe::ALL[(i as usize) % ReductionTwinRecipe::ALL.len()],
        );
        let mut frlt = fresh_r.left_tape.sub_tape(3);
        let mut frrt = fresh_r.right_tape.sub_tape(4);
        let frp = holdout_renderer.render_twin(&fresh_r, &mut frlt, &mut frrt);
        fresh_prompts.push(frp.left.user_prompt);
        fresh_prompts.push(frp.right.user_prompt);
        if let CategoryWorldSpec::Reduction(l) = &fresh_r.left {
            for e in l.referenced_entities() {
                fresh_ents.insert(e.surface_ident);
            }
        }
    }

    let report = PartitionOverlapReport::compute(
        CategoryPartition::CalibrationFit,
        &fit_prompts,
        &fit_ents,
        CategoryPartition::InternalFresh,
        &fresh_prompts,
        &fresh_ents,
    );
    assert_eq!(report.exact_prompt_collisions, 0);
    assert!(report.shared_entity_idents.is_empty());
    assert!(report.left_4grams_total > 100 && report.right_4grams_total > 100);
    assert_eq!(
        report.shared_4grams_count, 0,
        "CalibrationFit vs independent InternalFresh renderer must share 0 normalized content 4-grams, got {report:?}"
    );
    assert_eq!(report.shared_4gram_jaccard(), 0.0);
    assert_eq!(report.min_side_4gram_overlap_rate(), 0.0);
}
