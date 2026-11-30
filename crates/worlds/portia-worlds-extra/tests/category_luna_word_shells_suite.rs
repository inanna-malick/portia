use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use proptest::prelude::*;

use portia_worlds_extra::category::{
    arb_word_problem_instance, arb_word_problem_instance_in_band, arb_word_shell_twin_pair,
    generate_word_shell_twin_in_profile, generate_word_shell_twin_pair, instantiate_word_problem,
    solve_reduction_world_expected_answer, synthesize_reference_word_problem_observation,
    validate_word_problem_shell, CategoryDomainKind, CategoryGrader, CategoryPartition,
    ChoiceTape, ContentFailureKind, ContentVerdict, EntityId, LatentRootId, ModelObservation,
    NumberNotation, ObservedStopReason, PremiseRule, QuantityUnit, RationalValue, SemanticValue,
    StandardCategoryGrader, ToolCreditPolicy, WordProblemDagShape, WordProblemFraming,
    WordProblemMagnitudeBand, WordProblemShellBank, WordShellError, WordShellLanguage,
    WordShellMagnitudeProfile, WordShellTwinKind, WordShellTwinRecipe, QWEN3_IM_END_TOKEN_ID,
};

fn independent_formula_eval(
    shape: WordProblemDagShape,
    a: i64,
    b: i64,
    c: i64,
    d: Option<i64>,
) -> i64 {
    let ai = i128::from(a);
    let bi = i128::from(b);
    let ci = i128::from(c);
    let out = match shape {
        WordProblemDagShape::MulAdd => (ai * bi) + ci,
        WordProblemDagShape::MulSub => {
            assert!(ai * bi > ci, "MulSub requires A * B > C");
            (ai * bi) - ci
        }
        WordProblemDagShape::TwoTermSum => {
            let di = i128::from(d.expect("TwoTermSum requires D"));
            (ai * bi) + (ci * di)
        }
        WordProblemDagShape::DiffMul => {
            assert!(ai > bi, "DiffMul requires A > B");
            (ai - bi) * ci
        }
        WordProblemDagShape::MulAddDiv => {
            let di = i128::from(d.expect("MulAddDiv requires D"));
            let numer = (ai * bi) + ci;
            assert_eq!(numer % di, 0, "MulAddDiv requires exact integer quotient");
            numer / di
        }
        WordProblemDagShape::ChainSub => {
            assert!(ai > bi + ci, "ChainSub requires A > B + C");
            ai - bi - ci
        }
    };
    i64::try_from(out).expect("fits i64")
}

#[test]
fn embedded_300_luna_shells_satisfy_partition_stratification_and_example_disjointness() {
    let bank = WordProblemShellBank::embedded();
    assert_eq!(bank.total_shells, 300);
    assert_eq!(bank.shells.len(), 300);

    let mut by_part: BTreeMap<CategoryPartition, usize> = BTreeMap::new();
    let mut by_lang: BTreeMap<WordShellLanguage, usize> = BTreeMap::new();
    let mut by_framing: BTreeMap<WordProblemFraming, usize> = BTreeMap::new();
    let mut by_shape: BTreeMap<WordProblemDagShape, usize> = BTreeMap::new();
    let mut all_shell_stems = BTreeSet::new();

    for shell in &bank.shells {
        *by_part.entry(shell.partition).or_insert(0) += 1;
        *by_lang.entry(shell.language).or_insert(0) += 1;
        *by_framing.entry(shell.framing).or_insert(0) += 1;
        *by_shape.entry(shell.dag_shape).or_insert(0) += 1;
        for noun in &shell.noun_triple {
            let low = noun.to_ascii_lowercase();
            all_shell_stems.insert(low.clone());
            if let Some(stripped) = low.strip_suffix('s') {
                all_shell_stems.insert(stripped.to_owned());
            }
        }
    }

    assert_eq!(by_part.get(&CategoryPartition::CalibrationFit), Some(&200));
    assert_eq!(by_part.get(&CategoryPartition::InternalDev), Some(&100));
    assert_eq!(by_part.get(&CategoryPartition::InternalFresh), None);

    assert_eq!(by_lang.get(&WordShellLanguage::En), Some(&120));
    assert_eq!(by_lang.get(&WordShellLanguage::Es), Some(&40));
    assert_eq!(by_lang.get(&WordShellLanguage::Fr), Some(&35));
    assert_eq!(by_lang.get(&WordShellLanguage::De), Some(&35));
    assert_eq!(by_lang.get(&WordShellLanguage::Ja), Some(&35));
    assert_eq!(by_lang.get(&WordShellLanguage::Zh), Some(&35));

    for framing in WordProblemFraming::ALL {
        assert_eq!(by_framing.get(&framing), Some(&60));
    }
    for shape in WordProblemDagShape::ALL {
        assert_eq!(by_shape.get(&shape), Some(&50));
    }

    // Verify `examples/*.sqlite` file-stem disjointness.
    let examples_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../examples");
    if let Ok(entries) = std::fs::read_dir(examples_dir) {
        for entry in entries.flatten() {
            if let Some(stem) = entry.path().file_stem().and_then(|s| s.to_str()) {
                let lower = stem.to_ascii_lowercase();
                assert!(
                    !all_shell_stems.contains(&lower),
                    "word-shell noun collided with example DB stem {lower}"
                );
                for tok in lower.split('_') {
                    assert!(
                        !all_shell_stems.contains(tok),
                        "word-shell noun collided with example DB subtoken {tok}"
                    );
                }
            }
        }
    }
}

#[test]
fn validator_fails_closed_on_digits_cjk_numerals_multipliers_and_internal_fresh() {
    let base = WordProblemShellBank::embedded().shells[0].clone();
    assert!(validate_word_problem_shell(&base).is_ok());

    // 1. InternalFresh partition must fail closed.
    let mut fresh_shell = base.clone();
    fresh_shell.partition = CategoryPartition::InternalFresh;
    assert_eq!(
        validate_word_problem_shell(&fresh_shell),
        Err(WordShellError::ForbiddenPartition {
            partition: CategoryPartition::InternalFresh
        })
    );

    let mut tape_fresh = ChoiceTape::new(LatentRootId::new(
        CategoryPartition::InternalFresh,
        CategoryDomainKind::Reduction,
        123,
        0,
    ));
    assert_eq!(
        instantiate_word_problem(&mut tape_fresh),
        Err(WordShellError::ForbiddenPartition {
            partition: CategoryPartition::InternalFresh
        })
    );

    // 2. Bare ASCII digit, fullwidth digit, and CJK numeral must fail closed.
    for bad_tmpl in [
        "Across {A} panniers holding {B} cabochons each plus {C} loose cabochons on shelf 2, find total.",
        "Across {A} panniers holding {B} cabochons each plus {C} loose cabochons on shelf ２, find total.",
        "各パニエに{B}個のカボションが入り{A}個あり、さらに三個の余剰{C}がある。合計は？",
    ] {
        let mut s = base.clone();
        s.dag_shape = WordProblemDagShape::MulAdd;
        s.framing = WordProblemFraming::ClassicSchoolProblem;
        s.has_distractor = false;
        s.template = bad_tmpl.to_owned();
        assert!(
            validate_word_problem_shell(&s).is_err(),
            "expected numeral rejection on {bad_tmpl:?}"
        );
    }

    // 3. Verbal multipliers across languages must fail closed.
    for (lang, bad_tmpl) in [
        (
            WordShellLanguage::En,
            "Across {A} panniers with {B} cabochons each plus twice {C} loose cabochons, how many total?",
        ),
        (
            WordShellLanguage::Es,
            "En los {A} cofres hay {B} prismas por cofre más el doble de {C} prismas sueltos. ¿Cuántos hay?",
        ),
        (
            WordShellLanguage::Fr,
            "Dans les {A} coffres de {B} prismes chacun plus une douzaine et {C} prismes, quel est le total ?",
        ),
        (
            WordShellLanguage::De,
            "In den {A} Truhen liegen je {B} Prismen sowie beide {C} Ersatzprismen. Wie viele insgesamt?",
        ),
        (
            WordShellLanguage::Fr,
            "Problema: {A} coffres de {B} prismes chacun plus {C} prismes libres, quel est le total ?",
        ),
        (
            WordShellLanguage::De,
            "In den {A} Truhen liegen zuerst {B} Prismen sowie {C} Ersatzprismen. Wie viele insgesamt?",
        ),
        (
            WordShellLanguage::Ja,
            "各木箱に{B}個のプリズムが入った{A}箱と半分および{C}個がある。合計はいくつか？",
        ),
        (
            WordShellLanguage::Zh,
            "每个木箱装有{B}枚棱镜共{A}箱，外加翻倍的{C}枚散装棱镜，总共有多少枚？",
        ),
    ] {
        let mut s = base.clone();
        s.language = lang;
        s.dag_shape = WordProblemDagShape::MulAdd;
        s.framing = WordProblemFraming::ClassicSchoolProblem;
        s.has_distractor = false;
        s.template = bad_tmpl.to_owned();
        assert!(
            validate_word_problem_shell(&s).is_err(),
            "expected verbal multiplier rejection for {lang}: {bad_tmpl:?}"
        );
    }
}

#[test]
fn fast_cpu_batch_instantiates_thousands_of_1_to_7_digit_problems_with_exact_grading() {
    let grader = StandardCategoryGrader;
    for idx in 0u64..1_200 {
        let partition = if idx % 3 == 0 {
            CategoryPartition::InternalDev
        } else {
            CategoryPartition::CalibrationFit
        };
        let root_id = LatentRootId::new(
            partition,
            CategoryDomainKind::Reduction,
            0x51E1_2026_u64.wrapping_add(idx.wrapping_mul(0x9E37_79B9)),
            idx,
        );
        let mut tape = ChoiceTape::new(root_id);
        let inst = instantiate_word_problem(&mut tape).expect("instantiate");
        let indep = independent_formula_eval(
            inst.dag_shape,
            inst.slots.a,
            inst.slots.b,
            inst.slots.c,
            inst.slots.d,
        );
        assert_eq!(inst.expected_answer, indep);
        assert!(
            !inst.slots.has_duplicate_operands(),
            "duplicate operand collision in {:?}",
            inst.slots
        );
        if inst.magnitude_band.is_high_magnitude() {
            assert!(
                inst.shell_id.starts_with("hm_"),
                "expected high-magnitude technical shell on {:?}, got {}",
                inst.magnitude_band,
                inst.shell_id
            );
        } else {
            assert!(
                inst.shell_id.starts_with("ws_"),
                "expected base workshop shell on {:?}, got {}",
                inst.magnitude_band,
                inst.shell_id
            );
        }
        assert!(inst.world_spec.premise_dag.verify_structure().is_ok());
        for node in &inst.world_spec.premise_dag.nodes {
            if let PremiseRule::RationalLeaf { entity, .. } = node.rule {
                assert_ne!(
                    entity,
                    EntityId(2),
                    "active DAG leaf must not alias auxiliary distractor EntityId(2)"
                );
            }
        }

        let obs = synthesize_reference_word_problem_observation(&inst);
        let verdict = grader.grade_reduction(
            &inst.world_spec,
            &obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        assert!(verdict.is_strict_pass(), "failed on idx={idx}: {verdict:?}");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_word_problems_exact_oracle_replay_and_distractor_immunity(
        (inst, tape) in arb_word_problem_instance(CategoryPartition::CalibrationFit),
        (hard_inst, _hard_tape) in arb_word_problem_instance_in_band(
            CategoryPartition::InternalDev,
            WordProblemMagnitudeBand::GsmHardSevenDigit
        ),
    ) {
        let grader = StandardCategoryGrader;

        for item in [&inst, &hard_inst] {
            let indep = independent_formula_eval(
                item.dag_shape,
                item.slots.a,
                item.slots.b,
                item.slots.c,
                item.slots.d,
            );
            prop_assert_eq!(item.expected_answer, indep);
            prop_assert!(item.world_spec.premise_dag.verify_structure().is_ok());
            prop_assert_eq!(
                solve_reduction_world_expected_answer(&item.world_spec),
                Some(SemanticValue::Rational {
                    value: RationalValue::from_int(indep),
                    notation: NumberNotation::Integer,
                    unit: QuantityUnit::Items,
                })
            );

            let ref_obs = synthesize_reference_word_problem_observation(item);
            let pass_v = grader.grade_reduction(
                &item.world_spec,
                &ref_obs,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            prop_assert!(pass_v.is_strict_pass());

            // Wrong answer adding +1 or red-herring U must fail!
            let wrong_val = indep.saturating_add(item.slots.u_distractor.unwrap_or(5));
            let wrong_obs = ModelObservation {
                response_text: format!("Therefore, the final answer is {wrong_val}."),
                emitted_token_ids: vec![QWEN3_IM_END_TOKEN_ID],
                stop_reason: ObservedStopReason::MessageEndToken {
                    token_id: QWEN3_IM_END_TOKEN_ID.into(),
                },
                observed_tool_calls: 0,
            };
            let fail_v = grader.grade_reduction(
                &item.world_spec,
                &wrong_obs,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            prop_assert!(!fail_v.is_strict_pass());
            let is_wrong_value = matches!(
                fail_v.content,
                ContentVerdict::Failed {
                    reason: ContentFailureKind::WrongValue | ContentFailureKind::WrongOption { .. }
                }
            );
            prop_assert!(is_wrong_value, "expected WrongValue/WrongOption, got {:?}", fail_v);
        }

        // Verify 7-digit GSM-Hard bounds on `hard_inst`.
        prop_assert!((1_000_000..=9_999_999).contains(&hard_inst.slots.a));
        prop_assert!((1_000_000..=9_999_999).contains(&hard_inst.slots.b));
        prop_assert!((1_000_000..=9_999_999).contains(&hard_inst.slots.c));

        // Verify byte-exact ChoiceTape replay.
        let mut replay_tape = tape.reset_for_replay();
        let replayed = instantiate_word_problem(&mut replay_tape).expect("replay");
        prop_assert_eq!(inst, replayed);
    }

    #[test]
    fn prop_word_shell_hamming1_twins_preserve_invariants_and_replay(
        pair in arb_word_shell_twin_pair(CategoryPartition::InternalDev)
    ) {
        let grader = StandardCategoryGrader;
        let replayed = pair.replay_from_tapes().expect("twin replay");
        prop_assert_eq!(&pair, &replayed);

        let left_obs = synthesize_reference_word_problem_observation(&pair.left);
        let right_obs = synthesize_reference_word_problem_observation(&pair.right);
        prop_assert!(grader
            .grade_reduction(&pair.left.world_spec, &left_obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall)
            .is_strict_pass());
        prop_assert!(grader
            .grade_reduction(&pair.right.world_spec, &right_obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall)
            .is_strict_pass());

        match &pair.kind {
            WordShellTwinKind::FramingFlip {
                dag_shape,
                left_framing,
                right_framing,
                shared_expected_answer,
            } => {
                prop_assert_ne!(left_framing, right_framing);
                prop_assert_eq!(pair.left.dag_shape, *dag_shape);
                prop_assert_eq!(pair.right.dag_shape, *dag_shape);
                prop_assert_eq!(pair.left.slots, pair.right.slots);
                prop_assert_eq!(pair.left.expected_answer, *shared_expected_answer);
                prop_assert_eq!(pair.right.expected_answer, *shared_expected_answer);
            }
            WordShellTwinKind::MultilingualFlip {
                dag_shape,
                left_language,
                right_language,
                shared_expected_answer,
            } => {
                prop_assert_ne!(left_language, right_language);
                prop_assert_eq!(pair.left.dag_shape, *dag_shape);
                prop_assert_eq!(pair.right.dag_shape, *dag_shape);
                prop_assert_eq!(pair.left.slots, pair.right.slots);
                prop_assert_eq!(pair.left.expected_answer, *shared_expected_answer);
                prop_assert_eq!(pair.right.expected_answer, *shared_expected_answer);
            }
            WordShellTwinKind::MagnitudePanic {
                shared_shell_id,
                dag_shape,
                benign_band,
                panic_band,
                benign_answer,
                panic_answer,
            } => {
                prop_assert_eq!(&pair.left.shell_id, shared_shell_id);
                prop_assert_eq!(&pair.right.shell_id, shared_shell_id);
                prop_assert_eq!(pair.left.language, pair.right.language);
                prop_assert_eq!(pair.left.framing, pair.right.framing);
                prop_assert_eq!(pair.left.dag_shape, *dag_shape);
                prop_assert_eq!(pair.right.dag_shape, *dag_shape);
                prop_assert!(benign_band.digit_count() <= 2);
                prop_assert!(panic_band.digit_count() >= 5);
                prop_assert_eq!(pair.left.expected_answer, *benign_answer);
                prop_assert_eq!(pair.right.expected_answer, *panic_answer);
            }
            WordShellTwinKind::RedHerringDistractor {
                dag_shape,
                language,
                distractor_u,
                shared_expected_answer,
                ..
            } => {
                prop_assert_eq!(pair.left.language, *language);
                prop_assert_eq!(pair.right.language, *language);
                prop_assert_eq!(pair.left.dag_shape, *dag_shape);
                prop_assert_eq!(pair.right.dag_shape, *dag_shape);
                prop_assert_eq!(pair.left.slots.a, pair.right.slots.a);
                prop_assert_eq!(pair.left.slots.b, pair.right.slots.b);
                prop_assert_eq!(pair.left.slots.c, pair.right.slots.c);
                prop_assert_eq!(pair.left.slots.d, pair.right.slots.d);
                prop_assert_eq!(pair.left.slots.u_distractor, None);
                prop_assert_eq!(pair.right.slots.u_distractor, Some(*distractor_u));
                prop_assert_eq!(pair.left.expected_answer, *shared_expected_answer);
                prop_assert_eq!(pair.right.expected_answer, *shared_expected_answer);
            }
        }
    }
}

#[test]
fn all_four_twin_recipes_materialize_across_both_partitions() {
    for partition in [CategoryPartition::CalibrationFit, CategoryPartition::InternalDev] {
        for (idx, recipe) in WordShellTwinRecipe::ALL.into_iter().enumerate() {
            let root = LatentRootId::new(
                partition,
                CategoryDomainKind::Reduction,
                0xABCD_0000 + idx as u64,
                idx as u64,
            );
            let twin = generate_word_shell_twin_pair(root, recipe).expect("twin");
            assert_eq!(twin.recipe, recipe);
            assert_ne!(
                twin.left.rendered_prompt.user_prompt,
                twin.right.rendered_prompt.user_prompt
            );
            let cat_pair = twin.to_category_twin_pair();
            assert_eq!(cat_pair.replay_from_tapes(), cat_pair);
        }
    }
}

#[test]
fn magnitude_profiles_and_gsm_hash_thousands_comma_grading_hold() {
    fn format_with_commas(n: i64) -> String {
        let s = n.abs().to_string();
        let mut rev_out = String::new();
        for (idx, ch) in s.chars().rev().enumerate() {
            if idx > 0 && idx % 3 == 0 {
                rev_out.push(',');
            }
            rev_out.push(ch);
        }
        let body: String = rev_out.chars().rev().collect();
        if n < 0 {
            format!("-{body}")
        } else {
            body
        }
    }

    let grader = StandardCategoryGrader;
    for step in 0..12 {
        let std_root = LatentRootId::new(
            CategoryPartition::CalibrationFit,
            CategoryDomainKind::Reduction,
            0x51A0_0000,
            step as u64,
        );
        let std_twin = generate_word_shell_twin_in_profile(
            std_root,
            step,
            WordShellMagnitudeProfile::Standard,
        )
        .expect("standard profile twin");
        assert!(std_twin.left.magnitude_band.digit_count() <= 2);
        assert!(std_twin.right.magnitude_band.digit_count() <= 2);
        assert_eq!(
            std_twin.to_category_twin_pair().replay_from_tapes(),
            std_twin.to_category_twin_pair()
        );

        let hard_root = LatentRootId::new(
            CategoryPartition::InternalDev,
            CategoryDomainKind::Reduction,
            0x7A2D_0000,
            step as u64,
        );
        let hard_twin = generate_word_shell_twin_in_profile(
            hard_root,
            step,
            WordShellMagnitudeProfile::GsmHard,
        )
        .expect("gsm-hard profile twin");
        assert!(hard_twin.left.magnitude_band.digit_count() >= 5);
        assert!(hard_twin.right.magnitude_band.digit_count() >= 5);
        assert!(hard_twin.left.shell_id.starts_with("hm_"));
        assert!(hard_twin.right.shell_id.starts_with("hm_"));
        assert!(!hard_twin.left.slots.has_duplicate_operands());
        assert!(!hard_twin.right.slots.has_duplicate_operands());

        let comma_ans = format_with_commas(hard_twin.right.expected_answer);
        assert!(comma_ans.contains(','), "expected >= 5-digit comma answer: {comma_ans}");
        for text in [
            format!("Step 1: compute intermediate.\n#### {comma_ans}"),
            format!("Calculation complete. \\boxed{{{comma_ans}}}"),
            format!("Therefore, the total is {comma_ans}."),
        ] {
            let obs = ModelObservation {
                response_text: text.clone(),
                emitted_token_ids: vec![1, QWEN3_IM_END_TOKEN_ID],
                stop_reason: ObservedStopReason::MessageEndToken {
                    token_id: QWEN3_IM_END_TOKEN_ID.into(),
                },
                observed_tool_calls: 0,
            };
            let verdict = grader.grade_reduction(
                &hard_twin.right.world_spec,
                &obs,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            assert!(
                verdict.is_strict_pass(),
                "expected strict pass for {text:?} (expected={}), got {verdict:?}",
                hard_twin.right.expected_answer
            );
        }
    }
}
