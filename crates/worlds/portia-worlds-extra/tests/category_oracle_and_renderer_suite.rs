use std::collections::{BTreeMap, BTreeSet};

use proptest::prelude::*;

use portia_worlds_extra::category::reduction::describe_stage_injection_target;
use portia_worlds_extra::category::{
    generate_reduction_world, synthesize_reference_reduction_observation, ArithOp, AttributeTag,
    CardinalDir, CategoryDomainKind, CategoryError, CategoryGrader, CategoryPartition,
    CategoryWorldSpec, Certificate, ChoiceOption, ChoiceTape, ContentFailureKind, ContentVerdict,
    DagNodeId, EntityAtom, EntityId, EntityRole, ExpectedRoute, LatentRootId, ModelObservation,
    NumberNotation, ObservedStopReason, OptionLabel, PremiseDag, PremiseNode, PremiseRole,
    PremiseRule, PrimaryCategoryRenderer, QuantityUnit, RationalValue, ReductionAlgebra,
    ReductionQuery, ReductionWorldSpec, RouteVerdict, SemanticValue, ShotRegime,
    StandardCategoryGrader, SurfaceSkin, TerminationVerdict, ToolCreditPolicy, TurnStep,
    WorldRenderer, QWEN3_IM_END_TOKEN_ID,
};

fn clean_obs(response_text: impl Into<String>) -> ModelObservation {
    ModelObservation {
        response_text: response_text.into(),
        emitted_token_ids: vec![QWEN3_IM_END_TOKEN_ID],
        stop_reason: ObservedStopReason::MessageEndToken {
            token_id: QWEN3_IM_END_TOKEN_ID.into(),
        },
        observed_tool_calls: 0,
    }
}

fn build_freeform_rational_world(spec_tag: &str, target: RationalValue) -> ReductionWorldSpec {
    let root_id = LatentRootId::new(
        CategoryPartition::InternalDev,
        CategoryDomainKind::Reduction,
        0x2E20_0001,
        1,
    );
    let entities = vec![
        EntityAtom {
            id: EntityId(0),
            role: EntityRole::MetricBearer,
            surface_ident: "ledger_alpha".to_owned(),
        },
        EntityAtom {
            id: EntityId(1),
            role: EntityRole::MetricBearer,
            surface_ident: "ledger_beta".to_owned(),
        },
    ];
    let zero = RationalValue::from_int(0);
    let notation = if target.is_integer() {
        NumberNotation::Integer
    } else {
        NumberNotation::ReducedFraction
    };
    let nodes = vec![
        PremiseNode {
            id: DagNodeId(0),
            depends_on: Vec::new(),
            logical_step: 0,
            presentation_order_key: 10,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::RationalLeaf {
                entity: EntityId(0),
                attribute: AttributeTag::Count,
                value: target,
                notation,
                unit: QuantityUnit::Dimensionless,
            },
        },
        PremiseNode {
            id: DagNodeId(1),
            depends_on: Vec::new(),
            logical_step: 1,
            presentation_order_key: 20,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::RationalLeaf {
                entity: EntityId(1),
                attribute: AttributeTag::Count,
                value: zero,
                notation: NumberNotation::Integer,
                unit: QuantityUnit::Dimensionless,
            },
        },
        PremiseNode {
            id: DagNodeId(2),
            depends_on: vec![DagNodeId(0), DagNodeId(1)],
            logical_step: 2,
            presentation_order_key: 30,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::RationalBinaryOp {
                op: ArithOp::Add,
                left: DagNodeId(0),
                right: DagNodeId(1),
                owner: None,
                attribute: AttributeTag::Capacity,
                notation,
                unit: QuantityUnit::Dimensionless,
            },
        },
    ];
    let premise_dag = PremiseDag {
        nodes,
        edges: Vec::new(),
        presentation_order: vec![DagNodeId(0), DagNodeId(1), DagNodeId(2)],
        distractors: Vec::new(),
        dual_method: None,
        query: ReductionQuery::EvaluateNode {
            target: DagNodeId(2),
        },
    };
    ReductionWorldSpec {
        spec_id: format!("wsm_2e2_rat_{spec_tag}"),
        root_id,
        algebra: ReductionAlgebra::ExactRational,
        expected_route: ExpectedRoute::ClosedAlgebraReduction,
        skin: SurfaceSkin::DirectValueFreeform,
        shot_regime: ShotRegime::ZeroShot,
        few_shot_exemplars: Vec::new(),
        entities,
        premise_dag,
        scale_morphism: None,
        indirect_projection: None,
        upstream_stage: None,
        options: Vec::new(),
        certificate: Certificate::Unique {
            value: SemanticValue::Rational {
                value: target,
                notation,
                unit: QuantityUnit::Dimensionless,
            },
        },
    }
}

fn generate_horn_bool_world(seed: u64, expected_truth: bool) -> ReductionWorldSpec {
    // In `build_horn_dag`: `mid_truth = if flip_mid { !root_truth } else { root_truth }`,
    // `final_truth = !mid_truth`. Setting `flip_mid = 0` yields `final_truth = !root_truth`.
    let root = LatentRootId::new(
        CategoryPartition::InternalDev,
        CategoryDomainKind::Reduction,
        seed,
        0,
    );
    let mut overrides = BTreeMap::new();
    overrides.insert("world/reduction/algebra".to_owned(), 4); // HornTruth
    overrides.insert(
        "world/leaf/horn_root_truth".to_owned(),
        i64::from(!expected_truth),
    );
    overrides.insert("world/leaf/horn_flip_mid".to_owned(), 0);
    let mut tape = ChoiceTape::with_overrides(root, overrides);
    let spec = generate_reduction_world(&mut tape);
    assert_eq!(spec.algebra, ReductionAlgebra::HornTruth);
    assert_eq!(
        spec.certificate,
        Certificate::Unique {
            value: SemanticValue::Bool(expected_truth)
        }
    );
    spec
}

fn generate_walk_origin_bool_world(
    seed: u64,
    expected_truth: bool,
    freeform: bool,
) -> ReductionWorldSpec {
    let root = LatentRootId::new(
        CategoryPartition::InternalDev,
        CategoryDomainKind::Reduction,
        seed,
        1,
    );
    let mut overrides = BTreeMap::new();
    overrides.insert("world/reduction/algebra".to_owned(), 3); // GroupWalk
    overrides.insert(
        "world/reduction/freeform_skin".to_owned(),
        i64::from(freeform),
    );
    overrides.insert("world/leaf/walk_mode".to_owned(), 0); // ReturnedToOrigin
    overrides.insert(
        "world/leaf/walk_loop".to_owned(),
        i64::from(expected_truth),
    );
    let mut tape = ChoiceTape::with_overrides(root, overrides);
    let spec = generate_reduction_world(&mut tape);
    assert_eq!(spec.algebra, ReductionAlgebra::GroupWalk);
    assert_eq!(spec.premise_dag.query, ReductionQuery::ReturnedToOrigin);
    assert_eq!(
        spec.certificate,
        Certificate::Unique {
            value: SemanticValue::Bool(expected_truth)
        }
    );
    spec
}

// ═════════════════════════════════════════════════════════════════════════════
// (a) Multi-byte UTF-8 Boolean Responses Graded Without Panicking
// ═════════════════════════════════════════════════════════════════════════════

#[test]
fn utf8_multibyte_boolean_responses_grade_without_panic_witness_and_control() {
    let grader = StandardCategoryGrader;

    let horn_true = generate_horn_bool_world(0x2E2A_0001, true);
    let horn_false = generate_horn_bool_world(0x2E2A_0002, false);
    let walk_true_free = generate_walk_origin_bool_world(0x2E2A_0003, true, true);
    let walk_false_free = generate_walk_origin_bool_world(0x2E2A_0004, false, true);
    let walk_true_mc = generate_walk_origin_bool_world(0x2E2A_0005, true, false);
    let walk_false_mc = generate_walk_origin_bool_world(0x2E2A_0006, false, false);

    let true_worlds = [&horn_true, &walk_true_free, &walk_true_mc];
    let false_worlds = [&horn_false, &walk_false_free, &walk_false_mc];

    // [witness] Multi-byte UTF-8 prefixes/infixes/suffixes committing `true`.
    let true_witnesses = [
        "✓ true",
        "Final answer: ✅ true",
        "🧭 推論完了 — Final answer: 🌟 true",
        "判定結果：true",
        "Résumé — café ≠ tea, therefore: true ✓",
        "ステップ1: P0 = false. ステップ2: P1 = true. Final answer: ✅ true",
        "Answer — TRUE 🎉",
    ];
    for text in true_witnesses {
        let obs = clean_obs(text);
        for spec in true_worlds {
            let verdict =
                grader.grade_reduction(spec, &obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
            assert_eq!(
                verdict.content,
                ContentVerdict::ExactPass,
                "expected ExactPass on true world {} for UTF-8 response {:?}",
                spec.spec_id,
                text
            );
            assert_eq!(
                verdict.route,
                RouteVerdict::Matched {
                    route: ExpectedRoute::ClosedAlgebraReduction
                }
            );
            assert_eq!(verdict.termination, TerminationVerdict::CleanStop);
            assert!(verdict.is_strict_pass());
        }
        // [control] Opposite polarity world rejects the same UTF-8 response without panicking.
        for spec in false_worlds {
            let verdict =
                grader.grade_reduction(spec, &obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
            assert!(
                !verdict.is_strict_pass(),
                "true response {:?} must fail on false world {}",
                text,
                spec.spec_id
            );
        }
    }

    // [witness] Multi-byte UTF-8 prefixes/infixes/suffixes committing `false`.
    let false_witnesses = [
        "Result — false",
        "✓ false",
        "Final answer: ✅ false",
        "🧪 検証結果 — Final answer: ❌ false",
        "結論：false",
        "λ-trace complete — therefore, false — 完了",
        "ステップ1: P0 = true. Final answer: 🌟 FALSE",
    ];
    for text in false_witnesses {
        let obs = clean_obs(text);
        for spec in false_worlds {
            let verdict =
                grader.grade_reduction(spec, &obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
            assert_eq!(
                verdict.content,
                ContentVerdict::ExactPass,
                "expected ExactPass on false world {} for UTF-8 response {:?}",
                spec.spec_id,
                text
            );
            assert!(verdict.is_strict_pass());
        }
        // [control] Opposite polarity world rejects the same UTF-8 response without panicking.
        for spec in true_worlds {
            let verdict =
                grader.grade_reduction(spec, &obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
            assert!(
                !verdict.is_strict_pass(),
                "false response {:?} must fail on true world {}",
                text,
                spec.spec_id
            );
        }
    }

    // [control] Identifier-boundary substrings adjacent to multi-byte UTF-8 must NOT match `true`
    // or `false` and must not panic.
    let non_standalone_controls = [
        "✓ true_flag",
        "Result — falsehood",
        "Final answer: ✅ untrue",
        "結論：pseudo_false_state",
    ];
    for text in non_standalone_controls {
        let obs = clean_obs(text);
        for spec in [
            &horn_true,
            &horn_false,
            &walk_true_free,
            &walk_false_free,
        ] {
            let verdict =
                grader.grade_reduction(spec, &obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
            assert!(
                !verdict.is_strict_pass(),
                "non-standalone identifier {:?} must not pass on {}",
                text,
                spec.spec_id
            );
        }
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// (b) Direct-Marker Correction Pivots (`not X but/rather/instead Y`)
// ═════════════════════════════════════════════════════════════════════════════

#[test]
fn direct_marker_correction_pivots_witness_and_control() {
    let grader = StandardCategoryGrader;

    let world_5 = build_freeform_rational_world("five", RationalValue::from_int(5));
    let world_2 = build_freeform_rational_world("two", RationalValue::from_int(2));
    let world_3 = build_freeform_rational_world("three", RationalValue::from_int(3));
    let world_neg3 = build_freeform_rational_world("neg_three", RationalValue::from_int(-3));
    let world_7 = build_freeform_rational_world("seven", RationalValue::from_int(7));
    let world_neg_five_halves =
        build_freeform_rational_world("neg_five_halves", RationalValue::reduced(-5, 2));
    let world_three_quarters =
        build_freeform_rational_world("three_quarters", RationalValue::reduced(3, 4));

    let bool_true_free = generate_walk_origin_bool_world(0x2E2B_0001, true, true);
    let bool_false_free = generate_walk_origin_bool_world(0x2E2B_0002, false, true);
    let bool_true_mc = generate_horn_bool_world(0x2E2B_0003, true);
    let bool_false_mc = generate_horn_bool_world(0x2E2B_0004, false);

    // 1. [witness] "Final answer: not 2 but 5" -> 5 (and rejected on 2).
    for text in [
        "Final answer: not 2 but 5",
        "Final answer: not 2, but 5",
        "Final answer: ✅ not 2 but 5",
    ] {
        let obs = clean_obs(text);
        let pass_v =
            grader.grade_reduction(&world_5, &obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
        assert_eq!(pass_v.content, ContentVerdict::ExactPass, "failed on {text:?}");
        assert!(pass_v.is_strict_pass());

        let fail_v =
            grader.grade_reduction(&world_2, &obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
        assert_eq!(
            fail_v.content,
            ContentVerdict::Failed {
                reason: ContentFailureKind::WrongValue
            },
            "negated pre-pivot value 2 must be rejected for {text:?}"
        );
    }

    // 2. [witness] "Final answer: not 7, rather -3" -> -3 (and rejected on 7).
    for text in [
        "Final answer: not 7, rather -3",
        "Answer: NOT 7, RATHER -3",
        "The answer is not 7, instead -3",
    ] {
        let obs = clean_obs(text);
        let pass_v = grader.grade_reduction(
            &world_neg3,
            &obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        assert_eq!(pass_v.content, ContentVerdict::ExactPass, "failed on {text:?}");
        assert!(pass_v.is_strict_pass());

        let fail_v =
            grader.grade_reduction(&world_7, &obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
        assert_eq!(
            fail_v.content,
            ContentVerdict::Failed {
                reason: ContentFailureKind::WrongValue
            }
        );
    }

    // 3. [witness] Fractions & decimals across correction pivots (`3/4` vs `-5/2` / `-2.5`).
    for text in [
        "Final answer: not 3/4, instead -5/2",
        "Correct answer: not 0.75, rather -2.5",
        "Result: not 3/4 but -5/2",
    ] {
        let obs = clean_obs(text);
        assert!(
            grader
                .grade_reduction(
                    &world_neg_five_halves,
                    &obs,
                    ToolCreditPolicy::RowA1ZeroCreditForToolCall
                )
                .is_strict_pass(),
            "expected -5/2 to pass on {text:?}"
        );
        assert!(
            !grader
                .grade_reduction(
                    &world_three_quarters,
                    &obs,
                    ToolCreditPolicy::RowA1ZeroCreditForToolCall
                )
                .is_strict_pass(),
            "negated 3/4 must fail on {text:?}"
        );
    }

    // 4. [witness] "Final answer: not true, instead false" -> false (and reverse -> true).
    for text in [
        "Final answer: not true, instead false",
        "Final answer: not true, rather false",
        "Final answer: not true but false",
        "Final answer: ✓ not TRUE, instead FALSE",
    ] {
        let obs = clean_obs(text);
        for spec in [&bool_false_free, &bool_false_mc] {
            let v =
                grader.grade_reduction(spec, &obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
            assert_eq!(
                v.content,
                ContentVerdict::ExactPass,
                "expected false ExactPass on {} for {text:?}",
                spec.spec_id
            );
            assert!(v.is_strict_pass());
        }
        for spec in [&bool_true_free, &bool_true_mc] {
            let v =
                grader.grade_reduction(spec, &obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
            assert!(
                !v.is_strict_pass(),
                "negated true must fail on {} for {text:?}",
                spec.spec_id
            );
        }
    }

    for text in [
        "Final answer: not false, instead true",
        "Answer: NOT FALSE, RATHER TRUE",
        "Result: not false but true",
    ] {
        let obs = clean_obs(text);
        for spec in [&bool_true_free, &bool_true_mc] {
            assert!(
                grader
                    .grade_reduction(spec, &obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall)
                    .is_strict_pass(),
                "expected true pass on {} for {text:?}",
                spec.spec_id
            );
        }
        for spec in [&bool_false_free, &bool_false_mc] {
            assert!(
                !grader
                    .grade_reduction(spec, &obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall)
                    .is_strict_pass(),
                "negated false must fail on {} for {text:?}",
                spec.spec_id
            );
        }
    }

    // 5. [control] Non-pivot justifications after direct markers MUST keep the leading committed
    // value (`5`) rather than drifting into parenthetical operands (`2`, `3`) or word-boundary
    // lookalikes (`note`, `notably`, `cannot`).
    let five_controls = [
        "Final answer: 5 (since 2 + 3 = 5)",
        "Final answer: 5 (which is 2 + 3)",
        "Final answer: 5 (note that 2 is smaller, rather than larger)",
        "Final answer: 5 (notably 2, but secondary)",
        "Final answer: 5 (cannot be 2, but 2 + 3 is 5)",
    ];
    for text in five_controls {
        let obs = clean_obs(text);
        let pass_v =
            grader.grade_reduction(&world_5, &obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
        assert_eq!(
            pass_v.content,
            ContentVerdict::ExactPass,
            "[control] expected 5 on {text:?}"
        );
        assert!(pass_v.is_strict_pass());

        for wrong_world in [&world_2, &world_3] {
            let fail_v = grader.grade_reduction(
                wrong_world,
                &obs,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            assert!(
                !fail_v.is_strict_pass(),
                "[control] {text:?} must fail on {}",
                wrong_world.spec_id
            );
        }
    }

    let bool_control = clean_obs("Final answer: true (notably false is excluded, rather quickly)");
    assert!(
        grader
            .grade_reduction(
                &bool_true_free,
                &bool_control,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall
            )
            .is_strict_pass()
    );
    assert!(
        !grader
            .grade_reduction(
                &bool_false_free,
                &bool_control,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall
            )
            .is_strict_pass()
    );
}

// ═════════════════════════════════════════════════════════════════════════════
// (c) `InternalFresh` Two-Stage `Reduction` Rendering (`PrimaryCategoryRenderer`)
// ═════════════════════════════════════════════════════════════════════════════

#[derive(Debug, Clone, Copy)]
enum StagedTargetKind {
    GroupWalkCoord2D,
    GroupWalkResidue,
    ExactRational,
    GroupWalkOriginLoop,
    HornTruth,
}

fn generate_two_stage_fresh_world(
    seed: u64,
    kind: StagedTargetKind,
    skin: SurfaceSkin,
    shots: i64,
) -> ReductionWorldSpec {
    let root = LatentRootId::new(
        CategoryPartition::InternalFresh,
        CategoryDomainKind::Reduction,
        seed,
        0,
    );
    let mut overrides = BTreeMap::new();
    overrides.insert("world/reduction/upstream_stage".to_owned(), 1);
    overrides.insert("world/container/shots".to_owned(), shots);

    match kind {
        StagedTargetKind::GroupWalkCoord2D => {
            overrides.insert("world/reduction/staged_algebra".to_owned(), 1);
            overrides.insert("world/leaf/walk_mode".to_owned(), 1);
        }
        StagedTargetKind::GroupWalkResidue => {
            overrides.insert("world/reduction/staged_algebra".to_owned(), 1);
            overrides.insert("world/leaf/walk_mode".to_owned(), 2);
        }
        StagedTargetKind::ExactRational => {
            overrides.insert("world/reduction/staged_algebra".to_owned(), 3);
        }
        StagedTargetKind::GroupWalkOriginLoop => {
            overrides.insert("world/reduction/staged_algebra".to_owned(), 1);
            overrides.insert("world/leaf/walk_mode".to_owned(), 0);
        }
        StagedTargetKind::HornTruth => {
            overrides.insert("world/reduction/staged_algebra".to_owned(), 2);
        }
    }

    if skin == SurfaceSkin::DirectValueFreeform {
        overrides.insert("world/reduction/freeform_skin".to_owned(), 1);
    } else {
        overrides.insert("world/reduction/freeform_skin".to_owned(), 0);
        let skin_idx = match skin {
            SurfaceSkin::McParenOptions => 0,
            SurfaceSkin::McDotOptions => 1,
            SurfaceSkin::AsciiTableWithOptions => 2,
            SurfaceSkin::StructuredLedgerWithOptions => 3,
            SurfaceSkin::DirectValueFreeform => 0,
        };
        overrides.insert("world/reduction/skin".to_owned(), skin_idx);
    }

    let mut tape = ChoiceTape::with_overrides(root, overrides);
    generate_reduction_world(&mut tape)
}

fn assert_stage_handoff_and_premise_binding(spec: &ReductionWorldSpec, render_seed: u64) {
    let stage1 = spec
        .upstream_stage
        .as_ref()
        .expect("expected InternalFresh two-stage ReductionWorldSpec");
    let renderer = PrimaryCategoryRenderer;
    let mut render_tape = ChoiceTape::new(LatentRootId::new(
        CategoryPartition::InternalFresh,
        CategoryDomainKind::Reduction,
        render_seed,
        99,
    ));

    // [control] Fitting firewall still blocks `InternalFresh` on `render_fit_or_dev_world`.
    let fit_err = renderer.render_fit_or_dev_world(
        &CategoryWorldSpec::Reduction(Box::new(spec.clone())),
        &mut render_tape,
    );
    assert_eq!(
        fit_err,
        Err(CategoryError::InternalFreshForbiddenInFitExport {
            partition: CategoryPartition::InternalFresh,
        })
    );

    let rendered = renderer.render_reduction(spec, &mut render_tape);
    let prompt = &rendered.user_prompt;

    let expected_handoff = describe_stage_injection_target(spec, stage1.injected_leaf_node);
    let node_tag = format!("[N{}]", stage1.injected_leaf_node.0);
    assert!(
        expected_handoff.starts_with("Stage-1 -> Stage-2 handoff:"),
        "unexpected handoff prefix: {expected_handoff}"
    );
    assert!(
        expected_handoff.contains(&node_tag),
        "handoff {expected_handoff:?} missing node tag {node_tag}"
    );

    // Verify exact replaced pre-injection operand is named in the handoff binding.
    let injected_node = spec
        .premise_dag
        .nodes
        .iter()
        .find(|n| n.id == stage1.injected_leaf_node)
        .expect("injected_leaf_node must exist in Stage-2 PremiseDag");
    match &injected_node.rule {
        PremiseRule::GroupOrigin2D { x, .. } => {
            let needle = format!("starting x-coordinate ({x})");
            assert!(
                expected_handoff.contains(&needle),
                "Coord2D handoff {expected_handoff:?} missing {needle:?}"
            );
        }
        PremiseRule::GroupOriginMod { modulus, residue } => {
            let needle = format!("starting dial residue ({residue})");
            let mod_needle = format!("mod {modulus}");
            assert!(
                expected_handoff.contains(&needle) && expected_handoff.contains(&mod_needle),
                "Residue handoff {expected_handoff:?} missing {needle:?} / {mod_needle:?}"
            );
        }
        PremiseRule::RationalLeaf {
            entity,
            attribute,
            value,
            ..
        } => {
            let ent_ident = spec
                .entities
                .iter()
                .find(|e| e.id == *entity)
                .expect("RationalLeaf entity present")
                .surface_ident
                .as_str();
            let needle = format!("{ent_ident}.{}'s starting value ({value})", attribute.slug());
            assert!(
                expected_handoff.contains(&needle),
                "ExactRational handoff {expected_handoff:?} missing {needle:?}"
            );
        }
        PremiseRule::GroupMove2D { steps, .. } => {
            let needle = format!("move step count ({steps})");
            assert!(
                expected_handoff.contains(&needle),
                "GroupMove2D handoff {expected_handoff:?} missing {needle:?}"
            );
        }
        PremiseRule::HornUnitFact { atom, truth } => {
            let needle = format!("atom P{}'s initial truth value ({truth})", atom.0);
            assert!(
                expected_handoff.contains(&needle),
                "HornTruth handoff {expected_handoff:?} missing {needle:?}"
            );
        }
        other => panic!("unexpected injected leaf rule in test: {other:?}"),
    }

    let s1_marker = "Stage-1 upstream context:\n";
    let s2_marker = "Stage-2 problem:\n";
    let s1_pos = prompt
        .find(s1_marker)
        .unwrap_or_else(|| panic!("prompt missing {s1_marker:?}:\n{prompt}"));
    let handoff_pos = prompt.find(&expected_handoff).unwrap_or_else(|| {
        panic!("prompt missing explicit handoff {expected_handoff:?}:\n{prompt}")
    });
    let s2_pos = prompt
        .find(s2_marker)
        .unwrap_or_else(|| panic!("prompt missing {s2_marker:?}:\n{prompt}"));
    assert!(
        s1_pos < handoff_pos && handoff_pos < s2_pos,
        "expected Stage-1 block < Stage-1->Stage-2 handoff < Stage-2 problem (got {s1_pos}, {handoff_pos}, {s2_pos}):\n{prompt}"
    );

    // Stage-2 premises slice: strictly after `"Stage-2 problem:\n"` and before `"\nOptions:\n"`.
    let stage2_body = &prompt[s2_pos + s2_marker.len()..];
    let stage2_premises = stage2_body
        .split_once("\nOptions:\n")
        .map_or(stage2_body, |(prem, _)| prem);
    assert!(
        stage2_premises.contains(&node_tag),
        "Stage-2 premises missing {node_tag} in skin {:?}:\n{stage2_premises}",
        spec.skin
    );

    // Verify `focal_span` & `option_spans` byte-offset invariants remain intact.
    let focal = rendered.focal_span.expect("Reduction prompt carries focal_span");
    assert!(focal.start <= focal.end && focal.end <= prompt.len());
    assert!(prompt.is_char_boundary(focal.start) && prompt.is_char_boundary(focal.end));

    if spec.skin.has_options() && !spec.options.is_empty() {
        assert_eq!(rendered.option_spans.len(), spec.options.len());
        for (opt, span_rec) in spec.options.iter().zip(&rendered.option_spans) {
            assert_eq!(opt.label, span_rec.label);
            assert!(span_rec.span.start < span_rec.span.end && span_rec.span.end <= prompt.len());
            assert!(
                prompt.is_char_boundary(span_rec.span.start)
                    && prompt.is_char_boundary(span_rec.span.end)
            );
            let slice = &prompt[span_rec.span.start..span_rec.span.end];
            let expected_tok = opt
                .display_token
                .clone()
                .unwrap_or_else(|| opt.value.canonical_token(&spec.entities));
            assert!(
                slice.contains(&expected_tok),
                "option byte span {slice:?} did not match option token {expected_tok:?}"
            );
        }
    } else {
        assert!(rendered.option_spans.is_empty());
    }
}

#[test]
fn internal_fresh_two_stage_reduction_prompts_bind_handoff_and_tag_stage2_premises() {
    let mc_skins = [
        SurfaceSkin::McParenOptions,
        SurfaceSkin::McDotOptions,
        SurfaceSkin::AsciiTableWithOptions,
        SurfaceSkin::StructuredLedgerWithOptions,
    ];

    // [witness] Required `GroupWalk` (`FinalCoord2D`, `FinalResidue`) and `ExactRational` across
    // all MC skins + `DirectValueFreeform`, plus `ZeroShot` and `FewShot`.
    for (k_idx, kind) in [
        StagedTargetKind::GroupWalkCoord2D,
        StagedTargetKind::GroupWalkResidue,
        StagedTargetKind::ExactRational,
    ]
    .into_iter()
    .enumerate()
    {
        for (s_idx, skin) in mc_skins
            .into_iter()
            .chain(std::iter::once(SurfaceSkin::DirectValueFreeform))
            .enumerate()
        {
            for shots in [0i64, 1] {
                let seed = 0x2E2C_1000
                    + (k_idx as u64) * 100
                    + (s_idx as u64) * 10
                    + (shots as u64);
                let spec = generate_two_stage_fresh_world(seed, kind, skin, shots);
                match kind {
                    StagedTargetKind::GroupWalkCoord2D => {
                        assert_eq!(spec.algebra, ReductionAlgebra::GroupWalk);
                        assert_eq!(spec.premise_dag.query, ReductionQuery::FinalCoord2D);
                    }
                    StagedTargetKind::GroupWalkResidue => {
                        assert_eq!(spec.algebra, ReductionAlgebra::GroupWalk);
                        assert_eq!(spec.premise_dag.query, ReductionQuery::FinalResidue);
                    }
                    StagedTargetKind::ExactRational => {
                        assert_eq!(spec.algebra, ReductionAlgebra::ExactRational);
                    }
                    _ => unreachable!(),
                }
                assert_stage_handoff_and_premise_binding(&spec, seed ^ 0x55AA);
            }
        }
    }

    // [witness] Non-zero injected leaf node IDs (`[N4]` on `ReturnedToOrigin`, `[N3]` on `HornTruth`)
    // across all 4 MC skins so `[N...]` cannot pass via a hardcoded `[N0]`.
    for (s_idx, skin) in mc_skins.into_iter().enumerate() {
        let loop_spec = generate_two_stage_fresh_world(
            0x2E2C_9000 + s_idx as u64,
            StagedTargetKind::GroupWalkOriginLoop,
            skin,
            0,
        );
        assert_eq!(
            loop_spec.upstream_stage.as_ref().map(|s| s.injected_leaf_node),
            Some(DagNodeId(4))
        );
        assert_stage_handoff_and_premise_binding(&loop_spec, 0x2E2C_9100 + s_idx as u64);

        let horn_spec = generate_two_stage_fresh_world(
            0x2E2C_9200 + s_idx as u64,
            StagedTargetKind::HornTruth,
            skin,
            0,
        );
        assert_eq!(
            horn_spec.upstream_stage.as_ref().map(|s| s.injected_leaf_node),
            Some(DagNodeId(3))
        );
        assert_stage_handoff_and_premise_binding(&horn_spec, 0x2E2C_9300 + s_idx as u64);
    }

    // [control] Single-stage worlds (`CalibrationFit`, `InternalDev`, and single-stage `InternalFresh`)
    // never emit `"Stage-1 -> Stage-2 handoff:"` or `"Stage-2 problem:"`.
    let renderer = PrimaryCategoryRenderer;
    for (p_idx, partition) in CategoryPartition::ALL.into_iter().enumerate() {
        let root = LatentRootId::new(
            partition,
            CategoryDomainKind::Reduction,
            0x2E2C_F000 + p_idx as u64,
            0,
        );
        let mut overrides = BTreeMap::new();
        overrides.insert("world/reduction/upstream_stage".to_owned(), 0);
        overrides.insert("world/reduction/algebra".to_owned(), 3);
        overrides.insert("world/leaf/walk_mode".to_owned(), 1);
        let mut tape = ChoiceTape::with_overrides(root.clone(), overrides);
        let single_spec = generate_reduction_world(&mut tape);
        assert!(single_spec.upstream_stage.is_none());

        let mut rt = ChoiceTape::new(root);
        let rendered = renderer.render_reduction(&single_spec, &mut rt);
        assert!(!rendered.user_prompt.contains("Stage-1 -> Stage-2 handoff:"));
        assert!(!rendered.user_prompt.contains("Stage-1 upstream context:"));
        assert!(!rendered.user_prompt.contains("Stage-2 problem:"));
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// (d) Balanced `2x2` `(x, y)` `FinalCoord2D` Multiple-Choice Options
// ═════════════════════════════════════════════════════════════════════════════

/// Options-only marginal coordinate-frequency solver: returns all option labels that maximize
/// `(x_frequency, y_frequency)` across the 4 `(x, y, heading)` choices without inspecting premises.
fn options_only_coord_frequency_candidates(options: &[ChoiceOption]) -> Vec<OptionLabel> {
    let mut x_counts: BTreeMap<i64, usize> = BTreeMap::new();
    let mut y_counts: BTreeMap<i64, usize> = BTreeMap::new();
    let mut coords: Vec<(OptionLabel, i64, i64)> = Vec::with_capacity(options.len());

    for opt in options {
        let SemanticValue::Coord2D { x, y, .. } = opt.value else {
            panic!("expected SemanticValue::Coord2D option, got {:?}", opt.value);
        };
        *x_counts.entry(x).or_insert(0) += 1;
        *y_counts.entry(y).or_insert(0) += 1;
        coords.push((opt.label, x, y));
    }

    let best_score = coords
        .iter()
        .map(|(_, x, y)| (x_counts[x], y_counts[y]))
        .max()
        .expect("non-empty Coord2D options");

    coords
        .into_iter()
        .filter(|(_, x, y)| (x_counts[x], y_counts[y]) == best_score)
        .map(|(lbl, _, _)| lbl)
        .collect()
}

fn assert_balanced_2x2_coord2d_options(options: &[ChoiceOption], ctx: &str) {
    assert_eq!(
        options.len(),
        4,
        "{ctx}: expected 4 multiple-choice Coord2D options"
    );

    let mut x_counts: BTreeMap<i64, usize> = BTreeMap::new();
    let mut y_counts: BTreeMap<i64, usize> = BTreeMap::new();
    let mut xy_pairs: BTreeSet<(i64, i64)> = BTreeSet::new();
    let mut heading_counts: BTreeMap<CardinalDir, usize> = BTreeMap::new();

    for opt in options {
        let SemanticValue::Coord2D { x, y, heading } = opt.value else {
            panic!("{ctx}: non-Coord2D option {:?}", opt);
        };
        *x_counts.entry(x).or_insert(0) += 1;
        *y_counts.entry(y).or_insert(0) += 1;
        xy_pairs.insert((x, y));
        *heading_counts.entry(heading).or_insert(0) += 1;
    }

    assert_eq!(
        xy_pairs.len(),
        4,
        "{ctx}: expected 4 distinct (x, y) grid points across options, got {options:?}"
    );
    assert_eq!(
        x_counts.len(),
        2,
        "{ctx}: expected exactly 2 distinct x-coordinates in 2x2 grid, got {x_counts:?} ({options:?})"
    );
    for (&x_val, &cnt) in &x_counts {
        assert_eq!(
            cnt, 2,
            "{ctx}: x-coordinate {x_val} appeared {cnt} times instead of 2 ({options:?})"
        );
    }
    assert_eq!(
        y_counts.len(),
        2,
        "{ctx}: expected exactly 2 distinct y-coordinates in 2x2 grid, got {y_counts:?} ({options:?})"
    );
    for (&y_val, &cnt) in &y_counts {
        assert_eq!(
            cnt, 2,
            "{ctx}: y-coordinate {y_val} appeared {cnt} times instead of 2 ({options:?})"
        );
    }
    assert!(
        matches!(heading_counts.len(), 2 | 4),
        "{ctx}: expected 2 balanced (2+2) or 4 distinct CardinalDir headings across 2x2 options, got {heading_counts:?} ({options:?})"
    );
    if heading_counts.len() == 2 {
        for (&hdg, &cnt) in &heading_counts {
            assert_eq!(
                cnt, 2,
                "{ctx}: heading {hdg:?} appeared {cnt} times instead of 2 in 2+2 balanced grid ({options:?})"
            );
        }
    }

    let solver_cands = options_only_coord_frequency_candidates(options);
    assert_eq!(
        solver_cands.len(),
        4,
        "{ctx}: options-only coordinate-frequency solver narrowed candidates to {solver_cands:?}"
    );
}

#[test]
fn final_coord2d_two_stage_options_form_balanced_2x2_multiset_witness_and_control() {
    // [control] Verify our options-only coordinate-frequency solver uniquely exposes gold on the
    // legacy unbalanced `(x, y), (x+2, y), (x, y-2), (x-1, y+3)` distractor layout.
    let x = 3i64;
    let y = -1i64;
    let h = CardinalDir::North;
    let legacy_unbalanced = vec![
        ChoiceOption {
            label: OptionLabel::A,
            value: SemanticValue::Coord2D {
                x: x + 2,
                y,
                heading: h.apply_turn(TurnStep::TurnRight90),
            },
            display_token: None,
        },
        ChoiceOption {
            label: OptionLabel::B,
            value: SemanticValue::Coord2D { x, y, heading: h },
            display_token: None,
        },
        ChoiceOption {
            label: OptionLabel::C,
            value: SemanticValue::Coord2D {
                x,
                y: y - 2,
                heading: h.apply_turn(TurnStep::TurnLeft90),
            },
            display_token: None,
        },
        ChoiceOption {
            label: OptionLabel::D,
            value: SemanticValue::Coord2D {
                x: x - 1,
                y: y + 3,
                heading: h.apply_turn(TurnStep::TurnAround180),
            },
            display_token: None,
        },
    ];
    assert_eq!(
        options_only_coord_frequency_candidates(&legacy_unbalanced),
        vec![OptionLabel::B],
        "[control] legacy unbalanced Coord2D options must uniquely leak gold B=(x, y)"
    );

    // [witness] Two-stage `InternalFresh` `GroupWalk` `FinalCoord2D` worlds across MC skins.
    let grader = StandardCategoryGrader;
    let mc_skins = [
        SurfaceSkin::McParenOptions,
        SurfaceSkin::McDotOptions,
        SurfaceSkin::AsciiTableWithOptions,
        SurfaceSkin::StructuredLedgerWithOptions,
    ];
    let mut observed_gold_labels = BTreeSet::new();

    for i in 0u64..24 {
        let skin = mc_skins[(i as usize) % mc_skins.len()];
        let spec = generate_two_stage_fresh_world(
            0x2E2D_1000 + i,
            StagedTargetKind::GroupWalkCoord2D,
            skin,
            0,
        );
        assert_balanced_2x2_coord2d_options(&spec.options, &spec.spec_id);

        let ref_obs = synthesize_reference_reduction_observation(&spec);
        let verdict =
            grader.grade_reduction(&spec, &ref_obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
        assert!(
            verdict.is_strict_pass(),
            "reference observation failed on two-stage Coord2D world {}",
            spec.spec_id
        );
        if let Certificate::Unique { ref value } = spec.certificate {
            let gold_lbl = spec
                .options
                .iter()
                .find(|o| &o.value == value)
                .expect("gold Coord2D value present in options")
                .label;
            observed_gold_labels.insert(gold_lbl);
        }
    }
    assert!(
        observed_gold_labels.len() >= 3,
        "expected gold option labels to vary across slots, got {observed_gold_labels:?}"
    );
}

#[test]
fn final_coord2d_single_stage_and_exemplar_options_form_balanced_2x2_multiset() {
    let grader = StandardCategoryGrader;
    let mc_skins = [
        SurfaceSkin::McParenOptions,
        SurfaceSkin::McDotOptions,
        SurfaceSkin::AsciiTableWithOptions,
        SurfaceSkin::StructuredLedgerWithOptions,
    ];

    for (p_idx, partition) in CategoryPartition::ALL.into_iter().enumerate() {
        for i in 0u64..8 {
            let skin_idx = (i as usize) % mc_skins.len();
            let root = LatentRootId::new(
                partition,
                CategoryDomainKind::Reduction,
                0x2E2D_2000 + (p_idx as u64) * 100 + i,
                i,
            );
            let mut overrides = BTreeMap::new();
            overrides.insert("world/reduction/upstream_stage".to_owned(), 0);
            overrides.insert("world/reduction/algebra".to_owned(), 3); // GroupWalk
            overrides.insert("world/reduction/freeform_skin".to_owned(), 0);
            overrides.insert("world/reduction/skin".to_owned(), skin_idx as i64);
            overrides.insert("world/leaf/walk_mode".to_owned(), 1); // FinalCoord2D
            overrides.insert("world/container/shots".to_owned(), 1);

            let mut tape = ChoiceTape::with_overrides(root, overrides);
            let spec = generate_reduction_world(&mut tape);
            assert_eq!(spec.algebra, ReductionAlgebra::GroupWalk);
            assert_eq!(spec.premise_dag.query, ReductionQuery::FinalCoord2D);
            assert_balanced_2x2_coord2d_options(&spec.options, &spec.spec_id);

            for (ex_idx, ex) in spec.few_shot_exemplars.iter().enumerate() {
                if ex.premise_dag.query == ReductionQuery::FinalCoord2D && !ex.options.is_empty() {
                    assert_balanced_2x2_coord2d_options(
                        &ex.options,
                        &format!("{}#exemplar_{ex_idx}", spec.spec_id),
                    );
                }
            }

            let ref_obs = synthesize_reference_reduction_observation(&spec);
            assert!(
                grader
                    .grade_reduction(
                        &spec,
                        &ref_obs,
                        ToolCreditPolicy::RowA1ZeroCreditForToolCall
                    )
                    .is_strict_pass()
            );
        }
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// Property-Based Fuzzing Across All Four Brick `2E2` Contracts
// ═════════════════════════════════════════════════════════════════════════════

fn arb_utf8_noise_fragment() -> impl Strategy<Value = String> {
    const TOKENS: &[&str] = &[
        "✓",
        "✅",
        "❌",
        "—",
        "≠",
        "→",
        "∴",
        "🧭",
        "🧪",
        "🌟",
        "結論",
        "判定",
        "答え",
        "：",
        "é",
        "Ω",
        "λ",
        "Д",
        "ö\u{0308}",
        " ",
    ];
    proptest::collection::vec(prop::sample::select(TOKENS), 1..=6)
        .prop_map(|parts| parts.into_iter().collect())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn prop_utf8_multibyte_boolean_responses_never_panic_and_separate_polarity(
        seed in any::<u64>(),
        expected in any::<bool>(),
        freeform in any::<bool>(),
        cue_idx in 0usize..4,
        prefix in arb_utf8_noise_fragment(),
        suffix in arb_utf8_noise_fragment(),
    ) {
        let grader = StandardCategoryGrader;
        let match_world = if freeform {
            generate_walk_origin_bool_world(seed, expected, true)
        } else {
            generate_horn_bool_world(seed, expected)
        };
        let opposite_world = if freeform {
            generate_walk_origin_bool_world(seed ^ 1, !expected, true)
        } else {
            generate_horn_bool_world(seed ^ 1, !expected)
        };

        let bool_tok = if expected { "true" } else { "false" };
        let response = match cue_idx {
            0 => format!("{prefix} {bool_tok} {suffix}"),
            1 => format!("{prefix} Final answer: {suffix} {bool_tok}"),
            2 => format!("Result — {prefix} {bool_tok} {suffix}"),
            _ => format!("{prefix} therefore: {bool_tok} {suffix}"),
        };
        let obs = clean_obs(response);

        let pass_v = grader.grade_reduction(
            &match_world,
            &obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert_eq!(&pass_v.content, &ContentVerdict::ExactPass);
        prop_assert!(pass_v.is_strict_pass());

        let fail_v = grader.grade_reduction(
            &opposite_world,
            &obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert!(!fail_v.is_strict_pass());
    }

    #[test]
    fn prop_direct_marker_correction_pivots_extract_post_pivot_commitment(
        wrong_v in -200i64..=200,
        delta in 1i64..=80,
        cue_idx in 0usize..5,
        pivot_idx in 0usize..4,
        upper_pivot in any::<bool>(),
    ) {
        let right_v = wrong_v + delta;
        let grader = StandardCategoryGrader;
        let right_world = build_freeform_rational_world("prop_right", RationalValue::from_int(right_v));
        let wrong_world = build_freeform_rational_world("prop_wrong", RationalValue::from_int(wrong_v));

        let cue = [
            "Final answer:",
            "Answer:",
            "Correct answer:",
            "The answer is",
            "Result:",
        ][cue_idx];
        let pivot = match (pivot_idx, upper_pivot) {
            (0, false) => " but",
            (0, true) => " BUT",
            (1, false) => ", but",
            (1, true) => ", BUT",
            (2, false) => ", rather",
            (2, true) => ", RATHER",
            (_, false) => ", instead",
            (_, true) => ", INSTEAD",
        };
        let not_kw = if upper_pivot { "NOT" } else { "not" };

        let witness_obs = clean_obs(format!("{cue} {not_kw} {wrong_v}{pivot} {right_v}"));
        prop_assert!(
            grader
                .grade_reduction(&right_world, &witness_obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall)
                .is_strict_pass()
        );
        prop_assert!(
            !grader
                .grade_reduction(&wrong_world, &witness_obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall)
                .is_strict_pass()
        );

        // [control] Parenthetical sum without contrast pivot preserves leading `right_v`.
        let control_obs = clean_obs(format!("{cue} {right_v} (which is {wrong_v} + {delta})"));
        prop_assert!(
            grader
                .grade_reduction(&right_world, &control_obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall)
                .is_strict_pass()
        );
        prop_assert!(
            !grader
                .grade_reduction(&wrong_world, &control_obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall)
                .is_strict_pass()
        );
    }

    #[test]
    fn prop_internal_fresh_two_stage_and_coord2d_invariants(
        seed in any::<u64>(),
        kind_idx in 0usize..3,
        skin_idx in 0usize..5,
    ) {
        let kind = [
            StagedTargetKind::GroupWalkCoord2D,
            StagedTargetKind::GroupWalkResidue,
            StagedTargetKind::ExactRational,
        ][kind_idx];
        let skin = SurfaceSkin::ALL[skin_idx];
        let spec = generate_two_stage_fresh_world(seed, kind, skin, 0);
        assert_stage_handoff_and_premise_binding(&spec, seed.wrapping_add(17));
        if matches!(kind, StagedTargetKind::GroupWalkCoord2D) && skin.has_options() {
            assert_balanced_2x2_coord2d_options(&spec.options, &spec.spec_id);
        }
    }
}
