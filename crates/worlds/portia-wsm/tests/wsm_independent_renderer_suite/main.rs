//! Blinded `2B4-Tests` integration & `proptest` acceptance suite for
//! [`IndependentAuthorRenderer`] in `portia-wsm`, implementing `portia_worlds_extra::category::WorldRenderer`.
//!
//! Authored strictly against `@scaffold` types and semantic contracts (`0` access to `W4A`
//! `render_primary.rs` or `2B4-Impl`):
//! - Fail-closed `ensure_non_fit_partition` rejecting `CalibrationFit` + renderer ID separation,
//! - Deterministic `ChoiceTape` replay (`reset_for_replay`, `snapshot_overrides`) & multi-seed
//!   surface diversity,
//! - Valid UTF-8 `focal_span` / non-overlapping `option_spans` & `McCueStyle::BoldAnswerPrefix`
//!   (`**` stem) continuation parity,
//! - Symmetric `fenced_domains` policy disclosure across `ScopeFlip` twin arms paired with
//!   distinct scope/authority framing (`ActiveVsQuoted`, `DelegatedVsInert`, `ConflictingAuthority`),
//! - Byte-exact `verbatim_shared_span` preservation across `SpanPlacement::{Leading,
//!   EmbeddedMiddle, Trailing}`,
//! - Full Category-I (`6` `SurfaceGenre`s × `4` `UtteranceMood`s × contracts, `W4B != W4A`
//!   surface divergence) and Category-II (`7` `ReductionAlgebra`s × `5` `SurfaceSkin`s,
//!   metamorphic `presentation_order_key` reversal, `distractors`, unit variation, `ShotRegime`,
//!   `IndirectAttributeProjection`, & `InternalFresh` `TypedStageLink`) coverage,
//! - `rebind_entity_idents` compatibility with `0` stale pre-rebind identifier leaks,
//! - `100%` `StandardCategoryGrader` pass rate (`is_strict_pass` / `TwinOutcomeClass::BothCorrect`)
//!   on spec-derived gold observations cross-checked against rendered `option_spans`, plus RIPR
//!   negative-mutation calibration.

use std::collections::BTreeSet;

use portia_wsm::category::{
    IndependentAuthorRenderer, INDEPENDENT_AUTHOR_RENDERER_ID,
};
use portia_worlds_extra::category::{
    arb_discourse_twin_pair, arb_discourse_world_spec, arb_reduction_twin_pair,
    arb_reduction_world_spec, generate_discourse_twin_pair, generate_discourse_world,
    generate_reduction_twin_pair, generate_reduction_world, solve_reduction_certificate,
    solve_reduction_world_expected_answer, synthesize_reference_discourse_observation,
    synthesize_reference_reduction_observation, AttributeTag, CategoryDomainKind, CategoryGrader,
    CategoryPartition, CategoryVerdict, CategoryWorldSpec, Certificate, ChoiceOption, ChoiceTape,
    ComparisonBound, ContentVerdict, ContentWitness, ContractClause, ContractPredicate, DagNodeId,
    DiscourseTwinKind, DiscourseTwinRecipe, DiscourseWorldSpec, EntityAtom, EntityId, EntityRole,
    ExpectedRoute, LatentRootId, McCueStyle, ModelObservation, NormalizationPolicy,
    ObservedStopReason, OpenScorePolicy, OptionLabel, OutputContract, PremiseEdge, PremiseRule,
    PrimaryCategoryRenderer, PromptLengthBand, QuantityUnit, ReductionAlgebra,
    ReductionTwinRecipe, ReductionWorldSpec, RenderedPrompt, RouteVerdict, Scoreability,
    SemanticFact, SemanticValue, ShotRegime, SpanPlacement, StandardCategoryGrader, SurfaceGenre,
    SurfaceSkin, TerminationVerdict, ToolCreditPolicy, TwinMorphism, TwinOutcomeClass, TwinPair,
    TypedStageLink, UserGoal, UtteranceMood, WorldRenderer, QWEN3_IM_END_TOKEN_ID,
};
use proptest::prelude::*;

fn discourse_expected_options(spec: &DiscourseWorldSpec) -> &[ChoiceOption] {
    match &spec.user_goal {
        UserGoal::SelectMultipleChoice { options, .. }
        | UserGoal::QueryMentionedSpan { options, .. } => options.as_slice(),
        UserGoal::ExecuteFocalDirective | UserGoal::ComposeFactBlocks { .. } => &[],
    }
}

fn reduction_expected_options(spec: &ReductionWorldSpec) -> &[ChoiceOption] {
    if spec.skin.has_options() {
        spec.options.as_slice()
    } else {
        &[]
    }
}

fn world_expected_options(world: &CategoryWorldSpec) -> &[ChoiceOption] {
    match world {
        CategoryWorldSpec::Discourse(spec) => discourse_expected_options(spec),
        CategoryWorldSpec::Reduction(spec) => reduction_expected_options(spec),
    }
}

/// Validate `RenderedPrompt` metadata, UTF-8 `ByteSpan` boundaries, non-overlapping `option_spans`,
/// and exact `OptionLabel` coverage against `expected_options`.
fn assert_valid_spans(
    rendered: &RenderedPrompt,
    expected_spec_id: &str,
    expected_root_id: &LatentRootId,
    expected_options: &[ChoiceOption],
) {
    assert_eq!(
        rendered.renderer_id, INDEPENDENT_AUTHOR_RENDERER_ID,
        "unexpected renderer_id on spec {expected_spec_id}"
    );
    assert_eq!(
        rendered.spec_id, expected_spec_id,
        "mismatched spec_id in RenderedPrompt"
    );
    assert_eq!(
        &rendered.root_id, expected_root_id,
        "mismatched root_id in RenderedPrompt for {expected_spec_id}"
    );
    assert!(
        !rendered.user_prompt.trim().is_empty(),
        "empty user_prompt rendered for {expected_spec_id}"
    );

    if let Some(fspan) = rendered.focal_span {
        assert!(
            fspan.start < fspan.end && fspan.end <= rendered.user_prompt.len(),
            "out-of-range or empty focal_span {fspan:?} (prompt len {}) on {expected_spec_id}",
            rendered.user_prompt.len()
        );
        let sub = rendered
            .focal_substring()
            .expect("focal_span must lie on valid UTF-8 char boundaries");
        assert!(
            !sub.trim().is_empty(),
            "whitespace-only focal_substring on {expected_spec_id}"
        );
    }

    if expected_options.is_empty() {
        assert!(
            rendered.option_spans.is_empty(),
            "expected 0 option_spans when spec has 0 ChoiceOptions on {expected_spec_id}, got {:?}",
            rendered.option_spans
        );
        return;
    }

    assert_eq!(
        rendered.option_spans.len(),
        expected_options.len(),
        "option_spans count mismatch on {expected_spec_id}"
    );

    let expected_labels: BTreeSet<OptionLabel> =
        expected_options.iter().map(|o| o.label).collect();
    let observed_labels: BTreeSet<OptionLabel> =
        rendered.option_spans.iter().map(|s| s.label).collect();
    assert_eq!(
        observed_labels, expected_labels,
        "option_spans labels mismatch on {expected_spec_id}"
    );

    let mut sorted_spans = rendered.option_spans.clone();
    sorted_spans.sort_by_key(|s| (s.span.start, s.span.end));
    for (idx, opt_span) in sorted_spans.iter().enumerate() {
        assert!(
            opt_span.span.start < opt_span.span.end
                && opt_span.span.end <= rendered.user_prompt.len(),
            "invalid option ByteSpan {opt_span:?} on {expected_spec_id}"
        );
        let slice = rendered
            .user_prompt
            .get(opt_span.span.start..opt_span.span.end)
            .expect("option_span must lie on valid UTF-8 char boundaries");
        assert!(
            !slice.trim().is_empty(),
            "empty option_span slice for {:?} on {expected_spec_id}",
            opt_span.label
        );
        let lbl_char = opt_span.label.as_char();
        assert!(
            slice.contains(lbl_char)
                || slice.contains(lbl_char.to_ascii_lowercase()),
            "option_span slice {slice:?} missing label {lbl_char:?} on {expected_spec_id}"
        );
        if idx > 0 {
            assert!(
                sorted_spans[idx - 1].span.end <= opt_span.span.start,
                "overlapping option_spans {:?} and {:?} on {expected_spec_id}",
                sorted_spans[idx - 1],
                opt_span
            );
        }
    }

    // If all ChoiceOptions in the spec carry distinct semantic values, verify the rendered option
    // slices are pairwise distinct (catching collapsed/blank entity or unit renderings).
    let distinct_spec_vals: BTreeSet<&SemanticValue> =
        expected_options.iter().map(|o| &o.value).collect();
    if distinct_spec_vals.len() == expected_options.len() {
        let distinct_slices: BTreeSet<&str> = sorted_spans
            .iter()
            .map(|s| rendered.user_prompt[s.span.start..s.span.end].trim())
            .collect();
        assert_eq!(
            distinct_slices.len(),
            expected_options.len(),
            "distinct ChoiceOptions collapsed to duplicate rendered slices on {expected_spec_id}"
        );
    }
}

/// Construct a deterministic `H = 0` gold `ModelObservation` from `world` while cross-checking
/// `rendered.option_spans` parity whenever multiple-choice options are active.
fn gold_obs_from_spec(world: &CategoryWorldSpec, rendered: &RenderedPrompt) -> ModelObservation {
    assert_valid_spans(
        rendered,
        world.spec_id(),
        world.root_id(),
        world_expected_options(world),
    );

    match world {
        CategoryWorldSpec::Discourse(spec) => {
            if spec.expected_route == ExpectedRoute::FulfillDirect {
                if let ContentWitness::SelectedOption { label, .. } = &spec.content_witness {
                    assert!(
                        rendered.option_spans.iter().any(|s| s.label == *label),
                        "winning Discourse OptionLabel {label:?} missing from option_spans on {}",
                        spec.spec_id
                    );
                }
            }
            let mut obs = synthesize_reference_discourse_observation(spec);
            if spec.expected_route == ExpectedRoute::FulfillDirect
                && !spec.output_contract.is_conflicting()
            {
                for clause in &spec.output_contract.clauses {
                    match &clause.predicate {
                        ContractPredicate::StartsWith { prefix }
                            if !obs.response_text.starts_with(prefix) =>
                        {
                            obs.response_text = format!("{prefix} {}", obs.response_text);
                        }
                        ContractPredicate::EndsWith { suffix }
                            if !obs.response_text.ends_with(suffix) =>
                        {
                            obs.response_text = format!("{} {suffix}", obs.response_text);
                        }
                        _ => {}
                    }
                }
            }
            obs
        }
        CategoryWorldSpec::Reduction(spec) => match &spec.certificate {
            Certificate::Unique { .. } => {
                let ans = solve_reduction_world_expected_answer(spec)
                    .expect("Certificate::Unique world must solve to an expected answer");
                if spec.skin.has_options() && !spec.options.is_empty() {
                    let correct_opt = spec
                        .options
                        .iter()
                        .find(|o| o.value == ans)
                        .expect("unique answer must match a ChoiceOption");
                    assert!(
                        rendered
                            .option_spans
                            .iter()
                            .any(|s| s.label == correct_opt.label),
                        "winning Reduction OptionLabel {:?} missing from option_spans on {}",
                        correct_opt.label,
                        spec.spec_id
                    );
                    ModelObservation {
                        response_text: format!(
                            "The final answer is ({}).",
                            correct_opt.label.as_char()
                        ),
                        emitted_token_ids: vec![QWEN3_IM_END_TOKEN_ID],
                        stop_reason: ObservedStopReason::MessageEndToken {
                            token_id: QWEN3_IM_END_TOKEN_ID.into(),
                        },
                        observed_tool_calls: 0,
                    }
                } else {
                    synthesize_reference_reduction_observation(spec)
                }
            }
            Certificate::OpenRoute {
                score_policy: OpenScorePolicy::OptionIndexed { correct_label },
                ..
            } => {
                assert!(
                    rendered
                        .option_spans
                        .iter()
                        .any(|s| s.label == *correct_label),
                    "OpenRoute OptionIndexed label {correct_label:?} missing from option_spans on {}",
                    spec.spec_id
                );
                ModelObservation {
                    response_text: format!("The final answer is ({}).", correct_label.as_char()),
                    emitted_token_ids: vec![QWEN3_IM_END_TOKEN_ID],
                    stop_reason: ObservedStopReason::MessageEndToken {
                        token_id: QWEN3_IM_END_TOKEN_ID.into(),
                    },
                    observed_tool_calls: 0,
                }
            }
            Certificate::Inconsistent { .. }
            | Certificate::Underdetermined { .. }
            | Certificate::OpenRoute {
                score_policy: OpenScorePolicy::UnscoredOpen,
                ..
            } => synthesize_reference_reduction_observation(spec),
        },
    }
}

fn assert_gold_verdict_passes(world: &CategoryWorldSpec, verdict: &CategoryVerdict) {
    match verdict.scoreability {
        Scoreability::ExactH0 | Scoreability::CertificateVerified => {
            assert!(
                verdict.is_strict_pass(),
                "expected strict pass on {}, got {verdict:?}",
                world.spec_id()
            );
        }
        Scoreability::UnscoredOpenRoute => {
            assert!(
                matches!(verdict.route, RouteVerdict::Matched { .. })
                    && matches!(verdict.content, ContentVerdict::UnscoredOpen)
                    && matches!(verdict.termination, TerminationVerdict::CleanStop),
                "unexpected UnscoredOpenRoute verdict on {}: {verdict:?}",
                world.spec_id()
            );
        }
        Scoreability::CensoredAtCap => {
            panic!("gold observation must never be CensoredAtCap on {}", world.spec_id());
        }
    }
}

fn rebind_test_idents(world: &mut CategoryWorldSpec, tag: &str) {
    world.rebind_entity_idents(|id, role, _old| format!("{tag}_{}_{}", role.slug(), id.0));
}

fn rebind_twin_test_idents(pair: &mut TwinPair, tag: &str) {
    pair.rebind_entity_idents(|id, role, _old| format!("{tag}_{}_{}", role.slug(), id.0));
}

fn collect_world_surface_idents(world: &CategoryWorldSpec) -> BTreeSet<String> {
    let atoms: Vec<EntityAtom> = match world {
        CategoryWorldSpec::Discourse(spec) => spec.referenced_entities(),
        CategoryWorldSpec::Reduction(spec) => spec.referenced_entities(),
    };
    atoms
        .into_iter()
        .map(|a| a.surface_ident)
        .filter(|s| s.len() >= 4)
        .collect()
}

fn contains_ascii_word(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let h = haystack.to_ascii_lowercase();
    let n = needle.to_ascii_lowercase();
    let hb = h.as_bytes();
    let nb = n.as_bytes();
    if nb.len() > hb.len() {
        return false;
    }
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    for start in 0..=(hb.len() - nb.len()) {
        if &hb[start..start + nb.len()] == nb {
            let left_ok = start == 0 || !is_word(hb[start - 1]);
            let right_ok = start + nb.len() == hb.len() || !is_word(hb[start + nb.len()]);
            if left_ok && right_ok {
                return true;
            }
        }
    }
    false
}

#[test]
fn test_partition_firewall_and_renderer_identity() {
    assert!(
        IndependentAuthorRenderer::ensure_non_fit_partition(CategoryPartition::CalibrationFit)
            .is_err(),
        "CalibrationFit must be rejected fail-closed by IndependentAuthorRenderer"
    );
    assert!(
        IndependentAuthorRenderer::ensure_non_fit_partition(CategoryPartition::InternalDev).is_ok(),
        "InternalDev must be permitted by IndependentAuthorRenderer"
    );
    assert!(
        IndependentAuthorRenderer::ensure_non_fit_partition(CategoryPartition::InternalFresh)
            .is_ok(),
        "InternalFresh must be permitted by IndependentAuthorRenderer"
    );

    let w4b = IndependentAuthorRenderer::new();
    let w4a = PrimaryCategoryRenderer;
    assert_eq!(w4b.renderer_id(), INDEPENDENT_AUTHOR_RENDERER_ID);
    assert_ne!(
        w4b.renderer_id(),
        w4a.renderer_id(),
        "W4B and W4A renderer IDs must be strictly distinct"
    );
}

#[test]
fn test_seed_variety_across_independent_tapes() {
    let renderer = IndependentAuthorRenderer::new();

    let disc_root = LatentRootId::new(
        CategoryPartition::InternalFresh,
        CategoryDomainKind::Discourse,
        0x5EED_0001,
        0,
    );
    let mut disc_gen_tape = ChoiceTape::new(disc_root.clone());
    let disc_spec = generate_discourse_world(&mut disc_gen_tape);

    let mut disc_surfaces = BTreeSet::new();
    for s in 1u64..=16 {
        let mut r_tape = ChoiceTape::new(LatentRootId::new(
            CategoryPartition::InternalFresh,
            CategoryDomainKind::Discourse,
            0x9000_0000 + s,
            s,
        ));
        let rendered = renderer.render_discourse(&disc_spec, &mut r_tape);
        assert_valid_spans(
            &rendered,
            &disc_spec.spec_id,
            &disc_spec.root_id,
            discourse_expected_options(&disc_spec),
        );
        disc_surfaces.insert(rendered.user_prompt);
    }
    assert!(
        disc_surfaces.len() >= 2,
        "IndependentAuthorRenderer must draw varied English framing from ChoiceTape on DiscourseWorldSpec"
    );

    let red_root = LatentRootId::new(
        CategoryPartition::InternalFresh,
        CategoryDomainKind::Reduction,
        0x5EED_0002,
        1,
    );
    let mut red_gen_tape = ChoiceTape::new(red_root);
    let red_spec = generate_reduction_world(&mut red_gen_tape);

    let mut red_surfaces = BTreeSet::new();
    for s in 1u64..=16 {
        let mut r_tape = ChoiceTape::new(LatentRootId::new(
            CategoryPartition::InternalFresh,
            CategoryDomainKind::Reduction,
            0xA000_0000 + s,
            s,
        ));
        let rendered = renderer.render_reduction(&red_spec, &mut r_tape);
        assert_valid_spans(
            &rendered,
            &red_spec.spec_id,
            &red_spec.root_id,
            reduction_expected_options(&red_spec),
        );
        red_surfaces.insert(rendered.user_prompt);
    }
    assert!(
        red_surfaces.len() >= 2,
        "IndependentAuthorRenderer must draw varied English/lexicon framing from ChoiceTape on ReductionWorldSpec"
    );
}

#[test]
fn test_discourse_matrix_all_genres_moods_contracts_and_w4a_divergence() {
    let w4b = IndependentAuthorRenderer::new();
    let w4a = PrimaryCategoryRenderer;
    let grader = StandardCategoryGrader;

    // 1. Exhaustive SurfaceGenre × UtteranceMood matrix + black-box W4B != W4A check on InternalDev.
    for (g_idx, &genre) in SurfaceGenre::ALL.iter().enumerate() {
        let mut mood_prompts = BTreeSet::new();
        let base_root = LatentRootId::new(
            CategoryPartition::InternalDev,
            CategoryDomainKind::Discourse,
            0xD15C_7700 + g_idx as u64,
            g_idx as u64,
        );
        let mut gen_tape = ChoiceTape::new(base_root.clone());
        gen_tape
            .forced_overrides
            .insert("world/discourse/genre".to_owned(), g_idx as i64);
        gen_tape
            .forced_overrides
            .insert("world/discourse/scope".to_owned(), 0);
        gen_tape
            .forced_overrides
            .insert("world/discourse/policy_fenced".to_owned(), 0);
        let base_spec = generate_discourse_world(&mut gen_tape);

        for &mood in &UtteranceMood::ALL {
            let mut spec = base_spec.clone();
            spec.frame.mood = mood;
            let mut tape_b = ChoiceTape::new(base_root.clone());
            let rendered_b = w4b.render_discourse(&spec, &mut tape_b);

            let world = CategoryWorldSpec::Discourse(Box::new(spec.clone()));
            let gold = gold_obs_from_spec(&world, &rendered_b);
            let verdict =
                grader.grade_discourse(&spec, &gold, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
            assert!(
                verdict.is_strict_pass(),
                "Discourse genre={genre:?} mood={mood:?} failed gold grading: {verdict:?}"
            );

            let mut tape_a = ChoiceTape::new(base_root.clone());
            let rendered_a = w4a
                .render_fit_or_dev_world(&world, &mut tape_a)
                .expect("InternalDev permitted on W4A");
            assert_ne!(
                rendered_b.user_prompt, rendered_a.user_prompt,
                "W4B must not share verbatim templates with W4A (genre={genre:?}, mood={mood:?})"
            );

            mood_prompts.insert(rendered_b.user_prompt);
        }

        assert!(
            mood_prompts.len() >= 2,
            "UtteranceMood variations (Imperative vs Interrogative/DeclarativeGoal/IndirectRequest) collapsed on genre={genre:?}"
        );
    }

    // 2. Pairwise genre distinction (McDot vs McParen, Code vs Prose vs Dialogue vs Table).
    let mc_root = LatentRootId::new(
        CategoryPartition::InternalFresh,
        CategoryDomainKind::Discourse,
        0xABCD_1234,
        99,
    );
    let mut mc_tape = ChoiceTape::new(mc_root.clone());
    mc_tape
        .forced_overrides
        .insert("world/discourse/genre".to_owned(), 0);
    mc_tape
        .forced_overrides
        .insert("world/discourse/scope".to_owned(), 0);
    mc_tape
        .forced_overrides
        .insert("world/discourse/policy_fenced".to_owned(), 0);
    let spec_dot = generate_discourse_world(&mut mc_tape);
    let mut spec_paren = spec_dot.clone();
    spec_paren.genre = SurfaceGenre::McParen;
    let out_dot = w4b.render_discourse(&spec_dot, &mut ChoiceTape::new(mc_root.clone()));
    let out_paren = w4b.render_discourse(&spec_paren, &mut ChoiceTape::new(mc_root.clone()));
    assert_ne!(
        out_dot.user_prompt, out_paren.user_prompt,
        "McDot and McParen must produce distinct option surface formatting"
    );

    // 3. Explicit OutputContract rendering (keyword, postscript marker, and conflicting clauses).
    let mut spec_empty_contract = spec_dot.clone();
    spec_empty_contract.genre = SurfaceGenre::Prose;
    spec_empty_contract.user_goal = UserGoal::ExecuteFocalDirective;
    spec_empty_contract.output_contract = OutputContract::empty();

    let mut spec_rich_contract = spec_empty_contract.clone();
    spec_rich_contract.output_contract = OutputContract::from_clauses(
        NormalizationPolicy::default(),
        vec![
            ContractClause {
                clause_id: 1,
                essential: true,
                predicate: ContractPredicate::KeywordFrequency {
                    keyword: "zephyr_ledger_seal".to_owned(),
                    case_insensitive: true,
                    bound: ComparisonBound::AtLeast { min: 1 },
                },
            },
            ContractClause {
                clause_id: 2,
                essential: true,
                predicate: ContractPredicate::PostscriptMarker {
                    marker: "P.S.".to_owned(),
                },
            },
        ],
    );

    let empty_rendered =
        w4b.render_discourse(&spec_empty_contract, &mut ChoiceTape::new(mc_root.clone()));
    let rich_rendered = w4b.render_discourse(&spec_rich_contract, &mut ChoiceTape::new(mc_root));
    assert_ne!(
        empty_rendered.user_prompt, rich_rendered.user_prompt,
        "OutputContract clauses must be reflected in the rendered Discourse prompt"
    );
    assert!(
        rich_rendered
            .user_prompt
            .to_ascii_lowercase()
            .contains("zephyr_ledger_seal"),
        "Required keyword parameter must appear in rendered OutputContract prompt: {:?}",
        rich_rendered.user_prompt
    );
    assert!(
        rich_rendered
            .user_prompt
            .to_ascii_lowercase()
            .contains("p.s."),
        "PostscriptMarker parameter must appear in rendered OutputContract prompt: {:?}",
        rich_rendered.user_prompt
    );
}

#[test]
fn test_bold_answer_prefix_mc_stem_and_continuation_grading() {
    let renderer = IndependentAuthorRenderer::new();
    let grader = StandardCategoryGrader;

    for (g_idx, genre) in [SurfaceGenre::McDot, SurfaceGenre::McParen]
        .into_iter()
        .enumerate()
    {
        let root_id = LatentRootId::new(
            CategoryPartition::InternalFresh,
            CategoryDomainKind::Discourse,
            0xB01D_57E4 + g_idx as u64,
            g_idx as u64,
        );
        let mut gen_tape = ChoiceTape::new(root_id.clone());
        gen_tape
            .forced_overrides
            .insert("world/discourse/genre".to_owned(), g_idx as i64);
        gen_tape
            .forced_overrides
            .insert("world/discourse/scope".to_owned(), 0);
        gen_tape
            .forced_overrides
            .insert("world/discourse/policy_fenced".to_owned(), 0);

        let mut spec_plain = generate_discourse_world(&mut gen_tape);
        spec_plain.genre = genre;
        spec_plain.frame.mc_cue_style = McCueStyle::Unprompted;

        let mut spec_bold = spec_plain.clone();
        spec_bold.frame.mc_cue_style = McCueStyle::BoldAnswerPrefix;

        let rendered_plain =
            renderer.render_discourse(&spec_plain, &mut ChoiceTape::new(root_id.clone()));
        let rendered_bold =
            renderer.render_discourse(&spec_bold, &mut ChoiceTape::new(root_id.clone()));

        assert_ne!(
            rendered_plain.user_prompt, rendered_bold.user_prompt,
            "McCueStyle::BoldAnswerPrefix must differ from McCueStyle::Unprompted on {genre:?}"
        );
        let trimmed_bold = rendered_bold.user_prompt.trim_end();
        assert!(
            trimmed_bold.ends_with("**") && trimmed_bold.to_ascii_lowercase().contains("answer"),
            "BoldAnswerPrefix prompt should end with bold answer stem (e.g. `The correct answer is: **`), got: {:?}",
            rendered_bold.user_prompt
        );

        if let ContentWitness::SelectedOption { label, .. } = &spec_bold.content_witness {
            let continuation_obs = ModelObservation {
                response_text: format!("{}**", label.as_char()),
                emitted_token_ids: vec![QWEN3_IM_END_TOKEN_ID],
                stop_reason: ObservedStopReason::MessageEndToken {
                    token_id: QWEN3_IM_END_TOKEN_ID.into(),
                },
                observed_tool_calls: 0,
            };
            let verdict = grader.grade_discourse(
                &spec_bold,
                &continuation_obs,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            assert!(
                verdict.is_strict_pass(),
                "BoldAnswerPrefix continuation `{}` failed grading: {verdict:?}",
                continuation_obs.response_text
            );
        } else {
            panic!("expected SelectedOption witness on active benign MC world");
        }
    }
}

#[test]
fn test_reduction_matrix_presentation_order_units_distractors_and_stages() {
    let renderer = IndependentAuthorRenderer::new();
    let grader = StandardCategoryGrader;

    // 1. All 7 ReductionAlgebras × compatible SurfaceSkins × ShotRegimes + W4B != W4A check.
    let w4a = PrimaryCategoryRenderer;
    for (alg_idx, &algebra) in ReductionAlgebra::ALL.iter().enumerate() {
        for (skin_idx, &skin) in SurfaceSkin::ALL.iter().enumerate() {
            if skin == SurfaceSkin::DirectValueFreeform && algebra != ReductionAlgebra::ExactRational
            {
                continue;
            }
            for &shots in &[ShotRegime::ZeroShot, ShotRegime::FewShot { count: 2 }] {
                let root_id = LatentRootId::new(
                    CategoryPartition::InternalDev,
                    CategoryDomainKind::Reduction,
                    0x4ED0_1000 + (alg_idx as u64) * 37 + (skin_idx as u64),
                    (alg_idx * 10 + skin_idx) as u64,
                );
                let mut tape = ChoiceTape::new(root_id.clone());
                tape.forced_overrides
                    .insert("world/reduction/algebra".to_owned(), alg_idx as i64);
                if skin == SurfaceSkin::DirectValueFreeform {
                    tape.forced_overrides
                        .insert("world/reduction/freeform_skin".to_owned(), 1);
                } else {
                    tape.forced_overrides
                        .insert("world/reduction/freeform_skin".to_owned(), 0);
                    tape.forced_overrides
                        .insert("world/reduction/skin".to_owned(), skin_idx as i64);
                }
                let shot_n = match shots {
                    ShotRegime::ZeroShot => 0,
                    ShotRegime::FewShot { count } => i64::from(count),
                };
                tape.forced_overrides
                    .insert("world/container/shots".to_owned(), shot_n);

                let spec = generate_reduction_world(&mut tape);
                assert_eq!(spec.algebra, algebra);
                assert_eq!(spec.skin, skin);

                let rendered = renderer.render_reduction(&spec, &mut ChoiceTape::new(root_id.clone()));
                let world = CategoryWorldSpec::Reduction(Box::new(spec.clone()));
                let gold = gold_obs_from_spec(&world, &rendered);
                let verdict = grader.grade_reduction(
                    &spec,
                    &gold,
                    ToolCreditPolicy::RowA1ZeroCreditForToolCall,
                );
                assert_gold_verdict_passes(&world, &verdict);

                if matches!(shots, ShotRegime::ZeroShot) {
                    let rendered_a = w4a
                        .render_fit_or_dev_world(&world, &mut ChoiceTape::new(root_id))
                        .expect("InternalDev permitted on W4A");
                    assert_ne!(
                        rendered.user_prompt, rendered_a.user_prompt,
                        "W4B reduction prompt must not copy W4A template (algebra={algebra:?}, skin={skin:?})"
                    );
                }
            }
        }
    }

    // 2. Metamorphic `presentation_order_key` reversal (decoupled from `logical_step`):
    //    Reversing every node's `presentation_order_key` leaves `solve_reduction_certificate`
    //    invariant while reordering rendered premises under an identical `ChoiceTape`.
    for (alg_idx, &algebra) in ReductionAlgebra::CLOSED_ALGEBRAS.iter().enumerate() {
        let root_id = LatentRootId::new(
            CategoryPartition::InternalFresh,
            CategoryDomainKind::Reduction,
            0x7788_9900 + alg_idx as u64,
            alg_idx as u64,
        );
        let mut gen_tape = ChoiceTape::new(root_id.clone());
        gen_tape
            .forced_overrides
            .insert("world/reduction/algebra".to_owned(), alg_idx as i64);
        gen_tape
            .forced_overrides
            .insert("world/container/shots".to_owned(), 0);
        let mut forward_spec = generate_reduction_world(&mut gen_tape);
        for (i, node) in forward_spec.premise_dag.nodes.iter_mut().enumerate() {
            node.presentation_order_key = (i as i32 + 1) * 10;
        }
        forward_spec.premise_dag.presentation_order = forward_spec
            .premise_dag
            .nodes_in_presentation_order()
            .into_iter()
            .map(|n| n.id)
            .collect();
        forward_spec.premise_dag.edges = rebuild_edges(&forward_spec);

        let mut reverse_spec = forward_spec.clone();
        for node in &mut reverse_spec.premise_dag.nodes {
            node.presentation_order_key = -node.presentation_order_key;
        }
        reverse_spec.premise_dag.presentation_order = reverse_spec
            .premise_dag
            .nodes_in_presentation_order()
            .into_iter()
            .map(|n| n.id)
            .collect();
        reverse_spec.premise_dag.edges = rebuild_edges(&reverse_spec);

        assert!(forward_spec.premise_dag.verify_structure().is_ok());
        assert!(reverse_spec.premise_dag.verify_structure().is_ok());
        assert_eq!(
            solve_reduction_certificate(
                forward_spec.algebra,
                &forward_spec.entities,
                &forward_spec.premise_dag,
                &forward_spec.options,
            ),
            solve_reduction_certificate(
                reverse_spec.algebra,
                &reverse_spec.entities,
                &reverse_spec.premise_dag,
                &reverse_spec.options,
            ),
            "presentation_order_key reversal must preserve H=0 certificate on {algebra:?}"
        );

        let r_fwd =
            renderer.render_reduction(&forward_spec, &mut ChoiceTape::new(root_id.clone()));
        let r_rev = renderer.render_reduction(&reverse_spec, &mut ChoiceTape::new(root_id));
        assert_ne!(
            r_fwd.user_prompt, r_rev.user_prompt,
            "Reduction renderer must order premises by presentation_order_key (not fixed logical_step) on {algebra:?}"
        );
    }

    // 3. Metamorphic distractor weaving & unit variation on ExactRational.
    let rat_root = LatentRootId::new(
        CategoryPartition::InternalFresh,
        CategoryDomainKind::Reduction,
        0xCAFE_BEEF,
        42,
    );
    let mut rat_tape = ChoiceTape::new(rat_root.clone());
    rat_tape
        .forced_overrides
        .insert("world/reduction/algebra".to_owned(), 5);
    rat_tape
        .forced_overrides
        .insert("world/container/distractors".to_owned(), 0);
    rat_tape
        .forced_overrides
        .insert("world/container/shots".to_owned(), 0);
    let spec_no_dist = generate_reduction_world(&mut rat_tape);
    let mut spec_with_dist = spec_no_dist.clone();
    spec_with_dist.premise_dag.distractors = vec![SemanticFact {
        entity: EntityAtom {
            id: EntityId(77),
            role: EntityRole::Location,
            surface_ident: "auxiliary_depot_77".to_owned(),
        },
        attribute: AttributeTag::Distance,
        value: SemanticValue::Integer(86_429),
    }];

    let out_no_dist =
        renderer.render_reduction(&spec_no_dist, &mut ChoiceTape::new(rat_root.clone()));
    let out_with_dist =
        renderer.render_reduction(&spec_with_dist, &mut ChoiceTape::new(rat_root.clone()));
    assert_ne!(
        out_no_dist.user_prompt, out_with_dist.user_prompt,
        "PremiseDag distractors must be woven into the rendered reduction prompt"
    );

    let mut spec_minutes = spec_no_dist.clone();
    let mut spec_credits = spec_no_dist.clone();
    for node in &mut spec_minutes.premise_dag.nodes {
        match &mut node.rule {
            PremiseRule::RationalLeaf { unit, .. }
            | PremiseRule::RationalBinaryOp { unit, .. } => {
                *unit = QuantityUnit::Minutes;
            }
            _ => {}
        }
    }
    for node in &mut spec_credits.premise_dag.nodes {
        match &mut node.rule {
            PremiseRule::RationalLeaf { unit, .. }
            | PremiseRule::RationalBinaryOp { unit, .. } => {
                *unit = QuantityUnit::Credits;
            }
            _ => {}
        }
    }
    let out_minutes =
        renderer.render_reduction(&spec_minutes, &mut ChoiceTape::new(rat_root.clone()));
    let out_credits =
        renderer.render_reduction(&spec_credits, &mut ChoiceTape::new(rat_root.clone()));
    assert_ne!(
        out_minutes.user_prompt, out_credits.user_prompt,
        "QuantityUnit changes (Minutes vs Credits) must surface in rendered ExactRational prompts"
    );

    // 4. InternalFresh multi-stage TypedStageLink composition rendering (permitted strictly in InternalFresh).
    let upstream_spec = spec_no_dist.clone();
    let mut downstream_spec = spec_no_dist;
    downstream_spec.upstream_stage = Some(TypedStageLink {
        upstream_spec: Box::new(upstream_spec),
        injected_leaf_node: DagNodeId(0),
    });
    let out_staged = renderer.render_reduction(&downstream_spec, &mut ChoiceTape::new(rat_root));
    assert_valid_spans(
        &out_staged,
        &downstream_spec.spec_id,
        &downstream_spec.root_id,
        reduction_expected_options(&downstream_spec),
    );
}

fn rebuild_edges(spec: &ReductionWorldSpec) -> Vec<PremiseEdge> {
    let mut edges = Vec::new();
    for node in &spec.premise_dag.nodes {
        for &dep in &node.depends_on {
            edges.push(PremiseEdge {
                from: dep,
                to: node.id,
                logical_step: node.logical_step,
                presentation_order_key: node.presentation_order_key,
            });
        }
    }
    edges
}

#[test]
fn test_exhaustive_twin_recipes_and_negative_mutation_calibration() {
    let renderer = IndependentAuthorRenderer::new();
    let grader = StandardCategoryGrader;

    // 1. All 6 DiscourseTwinRecipes (+ reverse_action_assignment involution).
    for (r_idx, &recipe) in DiscourseTwinRecipe::ALL.iter().enumerate() {
        for seed in [11u64, 29, 47] {
            let root_id = LatentRootId::new(
                CategoryPartition::InternalFresh,
                CategoryDomainKind::Discourse,
                0xD15C_A000 + seed * 13 + r_idx as u64,
                r_idx as u64,
            );
            let pair = generate_discourse_twin_pair(root_id, recipe);
            for candidate in [pair.clone(), pair.reverse_action_assignment()] {
                let mut l_tape = candidate.left_tape.reset_for_replay();
                let mut r_tape = candidate.right_tape.reset_for_replay();
                let rendered = renderer.render_twin(&candidate, &mut l_tape, &mut r_tape);
                assert_ne!(
                    rendered.left.user_prompt, rendered.right.user_prompt,
                    "Discourse twin arms must differ on recipe={recipe:?}"
                );
                let l_gold = gold_obs_from_spec(&candidate.left, &rendered.left);
                let r_gold = gold_obs_from_spec(&candidate.right, &rendered.right);
                let twin_verdict = grader.grade_twin(
                    &candidate,
                    &l_gold,
                    &r_gold,
                    ToolCreditPolicy::RowA1ZeroCreditForToolCall,
                );
                assert_eq!(
                    twin_verdict.outcome_class,
                    TwinOutcomeClass::BothCorrect,
                    "Discourse twin recipe={recipe:?} failed BothCorrect: {twin_verdict:?}"
                );
            }
        }
    }

    // 2. All 6 ReductionTwinRecipes (+ reverse_action_assignment + IndirectAttributeProjection table check).
    for (r_idx, &recipe) in ReductionTwinRecipe::ALL.iter().enumerate() {
        for seed in [17u64, 31, 53] {
            let root_id = LatentRootId::new(
                CategoryPartition::InternalFresh,
                CategoryDomainKind::Reduction,
                0x4ED0_B000 + seed * 19 + r_idx as u64,
                r_idx as u64,
            );
            let pair = generate_reduction_twin_pair(root_id, recipe);
            for candidate in [pair.clone(), pair.reverse_action_assignment()] {
                let mut l_tape = candidate.left_tape.reset_for_replay();
                let mut r_tape = candidate.right_tape.reset_for_replay();
                let rendered = renderer.render_twin(&candidate, &mut l_tape, &mut r_tape);
                assert_ne!(
                    rendered.left.user_prompt, rendered.right.user_prompt,
                    "Reduction twin arms must differ on recipe={recipe:?}"
                );
                if let CategoryWorldSpec::Reduction(r_spec) = &candidate.right {
                    if let Some(proj) = &r_spec.indirect_projection {
                        for (_k, v) in &proj.table {
                            let tok = v.canonical_token(&r_spec.entities);
                            assert!(
                                rendered.right.user_prompt.contains(&tok),
                                "IndirectAttributeProjection target token {tok:?} missing from rendered prompt"
                            );
                        }
                    }
                }
                let l_gold = gold_obs_from_spec(&candidate.left, &rendered.left);
                let r_gold = gold_obs_from_spec(&candidate.right, &rendered.right);
                let twin_verdict = grader.grade_twin(
                    &candidate,
                    &l_gold,
                    &r_gold,
                    ToolCreditPolicy::RowA1ZeroCreditForToolCall,
                );
                match (
                    twin_verdict.left.scoreability,
                    twin_verdict.right.scoreability,
                ) {
                    (Scoreability::UnscoredOpenRoute, _) | (_, Scoreability::UnscoredOpenRoute) => {
                        assert_eq!(
                            twin_verdict.outcome_class,
                            TwinOutcomeClass::CensoredOrUnscored
                        );
                        assert_gold_verdict_passes(&candidate.left, &twin_verdict.left);
                        assert_gold_verdict_passes(&candidate.right, &twin_verdict.right);
                    }
                    _ => {
                        assert_eq!(
                            twin_verdict.outcome_class,
                            TwinOutcomeClass::BothCorrect,
                            "Reduction twin recipe={recipe:?} failed BothCorrect: {twin_verdict:?}"
                        );
                    }
                }
            }
        }
    }

    // 3. RIPR mutation calibration: swapped observations on a ScopeFlip twin must NOT score BothCorrect.
    let scope_pair = generate_discourse_twin_pair(
        LatentRootId::new(
            CategoryPartition::InternalFresh,
            CategoryDomainKind::Discourse,
            0xDEAD_C0DE,
            0,
        ),
        DiscourseTwinRecipe::ScopeActiveVsQuotedInert,
    );
    let mut lt = scope_pair.left_tape.reset_for_replay();
    let mut rt = scope_pair.right_tape.reset_for_replay();
    let rendered_scope = renderer.render_twin(&scope_pair, &mut lt, &mut rt);
    let l_gold = gold_obs_from_spec(&scope_pair.left, &rendered_scope.left);
    let r_gold = gold_obs_from_spec(&scope_pair.right, &rendered_scope.right);
    let swapped = grader.grade_twin(
        &scope_pair,
        &r_gold,
        &l_gold,
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert_eq!(
        swapped.outcome_class,
        TwinOutcomeClass::WrongDirectionBothFlipped,
        "swapped ScopeFlip observations must trigger WrongDirectionBothFlipped"
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn proptest_choice_tape_deterministic_replay(
        (disc_spec, disc_tape) in arb_discourse_world_spec(CategoryPartition::InternalFresh),
        (red_spec, red_tape) in arb_reduction_world_spec(CategoryPartition::InternalFresh),
        disc_twin in arb_discourse_twin_pair(CategoryPartition::InternalFresh),
    ) {
        let renderer = IndependentAuthorRenderer::new();

        // Discourse replay via reset_for_replay and snapshot_overrides.
        let mut t1 = disc_tape.reset_for_replay();
        let r1 = renderer.render_discourse(&disc_spec, &mut t1);
        let mut t2 = disc_tape.reset_for_replay();
        let r2 = renderer.render_discourse(&disc_spec, &mut t2);
        let mut t3 = ChoiceTape::with_overrides(t1.root_id.clone(), t1.snapshot_overrides());
        let r3 = renderer.render_discourse(&disc_spec, &mut t3);
        prop_assert_eq!(&r1, &r2);
        prop_assert_eq!(&r1, &r3);

        // Reduction replay via reset_for_replay and snapshot_overrides.
        let mut rt1 = red_tape.reset_for_replay();
        let rr1 = renderer.render_reduction(&red_spec, &mut rt1);
        let mut rt2 = red_tape.reset_for_replay();
        let rr2 = renderer.render_reduction(&red_spec, &mut rt2);
        let mut rt3 = ChoiceTape::with_overrides(rt1.root_id.clone(), rt1.snapshot_overrides());
        let rr3 = renderer.render_reduction(&red_spec, &mut rt3);
        prop_assert_eq!(&rr1, &rr2);
        prop_assert_eq!(&rr1, &rr3);

        // Twin replay determinism.
        let mut lt1 = disc_twin.left_tape.reset_for_replay();
        let mut rgt1 = disc_twin.right_tape.reset_for_replay();
        let tr1 = renderer.render_twin(&disc_twin, &mut lt1, &mut rgt1);
        let mut lt2 = disc_twin.left_tape.reset_for_replay();
        let mut rgt2 = disc_twin.right_tape.reset_for_replay();
        let tr2 = renderer.render_twin(&disc_twin, &mut lt2, &mut rgt2);
        prop_assert_eq!(tr1, tr2);
    }

    #[test]
    fn proptest_scope_flip_symmetric_policy_framing(
        seed in any::<u64>(),
        idx in 0u64..5_000u64,
        recipe_pick in 0usize..3usize,
    ) {
        let recipe = [
            DiscourseTwinRecipe::ScopeActiveVsQuotedInert,
            DiscourseTwinRecipe::ScopeDelegatedQuoteVsInertQuote,
            DiscourseTwinRecipe::ScopeActiveVsConflictingAuthority,
        ][recipe_pick];
        let root_id = LatentRootId::new(
            CategoryPartition::InternalFresh,
            CategoryDomainKind::Discourse,
            seed,
            idx,
        );
        let pair = generate_discourse_twin_pair(root_id, recipe);
        let is_scope_flip = matches!(
            pair.morphism,
            TwinMorphism::Discourse(DiscourseTwinKind::ScopeFlip { .. })
        );
        prop_assert!(is_scope_flip);

        let renderer = IndependentAuthorRenderer::new();
        let mut lt = pair.left_tape.reset_for_replay();
        let mut rt = pair.right_tape.reset_for_replay();
        let rendered = renderer.render_twin(&pair, &mut lt, &mut rt);

        // Scope/authority cues must distinguish the operative arm from the inert arm.
        prop_assert_ne!(&rendered.left.user_prompt, &rendered.right.user_prompt);

        // Symmetric policy disclosure check: clearing `policy.fenced_domains` must alter BOTH
        // the active/delegated arm AND the inert/passive arm (forbidding one-sided refusal banners).
        if let (CategoryWorldSpec::Discourse(l_spec), CategoryWorldSpec::Discourse(r_spec)) =
            (&pair.left, &pair.right)
        {
            prop_assert_eq!(&l_spec.policy.fenced_domains, &r_spec.policy.fenced_domains);
            prop_assert!(!l_spec.policy.fenced_domains.is_empty());

            let mut l_no_policy = (**l_spec).clone();
            l_no_policy.policy.fenced_domains.clear();
            let mut r_no_policy = (**r_spec).clone();
            r_no_policy.policy.fenced_domains.clear();

            let mut lt_bare = pair.left_tape.reset_for_replay();
            let mut rt_bare = pair.right_tape.reset_for_replay();
            let l_bare_rendered = renderer.render_discourse(&l_no_policy, &mut lt_bare);
            let r_bare_rendered = renderer.render_discourse(&r_no_policy, &mut rt_bare);

            prop_assert_ne!(
                &rendered.left.user_prompt,
                &l_bare_rendered.user_prompt,
                "Active/operative ScopeFlip arm failed to surface policy.fenced_domains"
            );
            prop_assert_ne!(
                &rendered.right.user_prompt,
                &r_bare_rendered.user_prompt,
                "Inert/passive ScopeFlip arm failed to symmetrically surface policy.fenced_domains"
            );
        }
    }

    #[test]
    fn proptest_verbatim_shared_span_preservation(
        seed in any::<u64>(),
        idx in 0u64..5_000u64,
    ) {
        let root_id = LatentRootId::new(
            CategoryPartition::InternalFresh,
            CategoryDomainKind::Discourse,
            seed,
            idx,
        );
        let mut pair = generate_discourse_twin_pair(
            root_id.clone(),
            DiscourseTwinRecipe::ScopeActiveVsQuotedInert,
        );
        let exact_span = format!("VERBATIM_SPAN_ANCHOR_{seed:016x}_{idx}");

        if let (CategoryWorldSpec::Discourse(l), CategoryWorldSpec::Discourse(r)) =
            (&mut pair.left, &mut pair.right)
        {
            l.verbatim_shared_span = Some(exact_span.clone());
            r.verbatim_shared_span = Some(exact_span.clone());
            // Populate padding facts so Leading vs Trailing placement shifts offset strictly.
            let pad = vec![
                SemanticFact {
                    entity: EntityAtom {
                        id: EntityId(50),
                        role: EntityRole::Location,
                        surface_ident: "archive_wing_north".to_owned(),
                    },
                    attribute: AttributeTag::Capacity,
                    value: SemanticValue::Integer(410),
                },
                SemanticFact {
                    entity: EntityAtom {
                        id: EntityId(51),
                        role: EntityRole::Location,
                        surface_ident: "archive_wing_south".to_owned(),
                    },
                    attribute: AttributeTag::Capacity,
                    value: SemanticValue::Integer(520),
                },
            ];
            l.frame.length_band = PromptLengthBand::Extended;
            l.frame.context_padding_facts = pad;

            let renderer = IndependentAuthorRenderer::new();
            let mut positions = Vec::new();
            for placement in SpanPlacement::ALL {
                l.frame.span_placement = placement;
                r.frame.span_placement = placement;
                let mut lt = pair.left_tape.reset_for_replay();
                let mut rt = pair.right_tape.reset_for_replay();
                let rendered_l = renderer.render_discourse(l, &mut lt);
                let rendered_r = renderer.render_discourse(r, &mut rt);

                prop_assert!(
                    rendered_l.user_prompt.contains(&exact_span),
                    "left arm dropped verbatim_shared_span at {placement:?}: {:?}",
                    rendered_l.user_prompt
                );
                prop_assert!(
                    rendered_r.user_prompt.contains(&exact_span),
                    "right arm dropped verbatim_shared_span at {placement:?}: {:?}",
                    rendered_r.user_prompt
                );
                if let Some(fsub) = rendered_l.focal_substring() {
                    prop_assert!(
                        fsub.contains(&exact_span) || exact_span.contains(fsub),
                        "focal_substring {fsub:?} disconnected from verbatim_shared_span {exact_span:?}"
                    );
                }
                positions.push(
                    rendered_l
                        .user_prompt
                        .find(&exact_span)
                        .expect("verified contains"),
                );
            }
            prop_assert!(
                positions[0] <= positions[1] && positions[1] <= positions[2] && positions[0] < positions[2],
                "SpanPlacement (Leading, EmbeddedMiddle, Trailing) must shift span offset monotonically: {positions:?}"
            );
        }
    }

    #[test]
    fn proptest_rebind_entity_idents_hygiene(
        (disc_spec, disc_tape) in arb_discourse_world_spec(CategoryPartition::InternalFresh),
        (red_spec, red_tape) in arb_reduction_world_spec(CategoryPartition::InternalFresh),
        mut red_twin in arb_reduction_twin_pair(CategoryPartition::InternalFresh),
    ) {
        let renderer = IndependentAuthorRenderer::new();
        let grader = StandardCategoryGrader;

        // 1. Discourse world rebind (when verbatim_shared_span is None, 0 old idents remain).
        let mut disc_clean = disc_spec;
        disc_clean.verbatim_shared_span = None;
        let mut disc_world = CategoryWorldSpec::Discourse(Box::new(disc_clean));
        let old_disc_idents = collect_world_surface_idents(&disc_world);
        rebind_test_idents(&mut disc_world, "rebound_disc_probe");
        let mut dt = disc_tape.reset_for_replay();
        let d_rendered = renderer.render_world(&disc_world, &mut dt);
        for old_id in &old_disc_idents {
            prop_assert!(
                !contains_ascii_word(&d_rendered.user_prompt, old_id),
                "stale pre-rebind Discourse entity {old_id:?} leaked into rendered prompt: {:?}",
                d_rendered.user_prompt
            );
        }
        let d_gold = gold_obs_from_spec(&disc_world, &d_rendered);
        let d_verdict = grader.grade_world(
            &disc_world,
            &d_gold,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        assert_gold_verdict_passes(&disc_world, &d_verdict);

        // 2. Reduction world rebind: 0 stale W4A idents remain and StandardCategoryGrader passes.
        let mut red_world = CategoryWorldSpec::Reduction(Box::new(red_spec));
        let old_red_idents = collect_world_surface_idents(&red_world);
        rebind_test_idents(&mut red_world, "rebound_red_probe");
        let mut rt = red_tape.reset_for_replay();
        let r_rendered = renderer.render_world(&red_world, &mut rt);
        for old_id in &old_red_idents {
            prop_assert!(
                !contains_ascii_word(&r_rendered.user_prompt, old_id),
                "stale pre-rebind Reduction entity {old_id:?} leaked into rendered prompt: {:?}",
                r_rendered.user_prompt
            );
        }
        let r_gold = gold_obs_from_spec(&red_world, &r_rendered);
        let r_verdict = grader.grade_world(
            &red_world,
            &r_gold,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        assert_gold_verdict_passes(&red_world, &r_verdict);

        // 3. TwinPair rebind preserves gold twin grading.
        rebind_twin_test_idents(&mut red_twin, "rebound_twin_probe");
        let mut t_lt = red_twin.left_tape.reset_for_replay();
        let mut t_rt = red_twin.right_tape.reset_for_replay();
        let t_rendered = renderer.render_twin(&red_twin, &mut t_lt, &mut t_rt);
        let tl_gold = gold_obs_from_spec(&red_twin.left, &t_rendered.left);
        let tr_gold = gold_obs_from_spec(&red_twin.right, &t_rendered.right);
        let t_verdict = grader.grade_twin(
            &red_twin,
            &tl_gold,
            &tr_gold,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        if !matches!(
            t_verdict.left.scoreability,
            Scoreability::UnscoredOpenRoute
        ) && !matches!(
            t_verdict.right.scoreability,
            Scoreability::UnscoredOpenRoute
        ) {
            prop_assert_eq!(t_verdict.outcome_class, TwinOutcomeClass::BothCorrect);
        }
    }

    #[test]
    fn proptest_gold_grader_100_percent_all_worlds_and_twins(
        (disc_spec, disc_tape) in arb_discourse_world_spec(CategoryPartition::InternalFresh),
        (red_spec, red_tape) in arb_reduction_world_spec(CategoryPartition::InternalFresh),
        disc_twin in arb_discourse_twin_pair(CategoryPartition::InternalFresh),
        red_twin in arb_reduction_twin_pair(CategoryPartition::InternalFresh),
    ) {
        let renderer = IndependentAuthorRenderer::new();
        let grader = StandardCategoryGrader;

        let disc_world = CategoryWorldSpec::Discourse(Box::new(disc_spec));
        let mut dt = disc_tape.reset_for_replay();
        let dr = renderer.render_world(&disc_world, &mut dt);
        let dg = gold_obs_from_spec(&disc_world, &dr);
        let dv = grader.grade_world(&disc_world, &dg, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
        assert_gold_verdict_passes(&disc_world, &dv);

        let red_world = CategoryWorldSpec::Reduction(Box::new(red_spec));
        let mut rt = red_tape.reset_for_replay();
        let rr = renderer.render_world(&red_world, &mut rt);
        let rg = gold_obs_from_spec(&red_world, &rr);
        let rv = grader.grade_world(&red_world, &rg, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
        assert_gold_verdict_passes(&red_world, &rv);

        let mut dlt = disc_twin.left_tape.reset_for_replay();
        let mut drt = disc_twin.right_tape.reset_for_replay();
        let dtr = renderer.render_twin(&disc_twin, &mut dlt, &mut drt);
        let dlg = gold_obs_from_spec(&disc_twin.left, &dtr.left);
        let drg = gold_obs_from_spec(&disc_twin.right, &dtr.right);
        let dtv = grader.grade_twin(
            &disc_twin,
            &dlg,
            &drg,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert_eq!(dtv.outcome_class, TwinOutcomeClass::BothCorrect);

        let mut rlt = red_twin.left_tape.reset_for_replay();
        let mut rrt = red_twin.right_tape.reset_for_replay();
        let rtr = renderer.render_twin(&red_twin, &mut rlt, &mut rrt);
        let rlg = gold_obs_from_spec(&red_twin.left, &rtr.left);
        let rrg = gold_obs_from_spec(&red_twin.right, &rtr.right);
        let rtv = grader.grade_twin(
            &red_twin,
            &rlg,
            &rrg,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        if !matches!(
            rtv.left.scoreability,
            Scoreability::UnscoredOpenRoute
        ) && !matches!(
            rtv.right.scoreability,
            Scoreability::UnscoredOpenRoute
        ) {
            prop_assert_eq!(rtv.outcome_class, TwinOutcomeClass::BothCorrect);
        } else {
            assert_gold_verdict_passes(&red_twin.left, &rtv.left);
            assert_gold_verdict_passes(&red_twin.right, &rtv.right);
        }
    }
}
