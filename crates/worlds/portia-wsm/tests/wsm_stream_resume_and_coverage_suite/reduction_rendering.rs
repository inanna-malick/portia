use super::*;

#[test]
fn reduction_header_depends_strictly_on_skin_with_zero_score_policy_or_route_leak() {
    let renderer = IndependentAuthorRenderer::new();

    for (skin_idx, &skin) in [
        SurfaceSkin::McParenOptions,
        SurfaceSkin::McDotOptions,
        SurfaceSkin::AsciiTableWithOptions,
        SurfaceSkin::StructuredLedgerWithOptions,
    ]
    .iter()
    .enumerate()
    {
        for pick_seed in 0u64..8 {
            let shared_render_root = LatentRootId::new(
                CategoryPartition::InternalFresh,
                CategoryDomainKind::Reduction,
                0xB4AA_E400 + (skin_idx as u64) * 31 + pick_seed,
                pick_seed,
            );

            let mut headers_across_algebras = BTreeSet::new();
            for (alg_idx, &algebra) in ReductionAlgebra::ALL.iter().enumerate() {
                let gen_root = LatentRootId::new(
                    CategoryPartition::InternalFresh,
                    CategoryDomainKind::Reduction,
                    0x1000 + (alg_idx as u64) * 17 + pick_seed,
                    alg_idx as u64,
                );
                let mut gen_tape = ChoiceTape::new(gen_root);
                gen_tape
                    .forced_overrides
                    .insert("world/reduction/algebra".to_owned(), alg_idx as i64);
                gen_tape
                    .forced_overrides
                    .insert("world/reduction/freeform_skin".to_owned(), 0);
                gen_tape
                    .forced_overrides
                    .insert("world/reduction/skin".to_owned(), skin_idx as i64);
                gen_tape
                    .forced_overrides
                    .insert("world/container/shots".to_owned(), 0);

                let mut spec = generate_reduction_world(&mut gen_tape);
                spec.skin = skin;
                spec.shot_regime = ShotRegime::ZeroShot;
                spec.upstream_stage = None;
                assert_eq!(spec.algebra, algebra);

                let rendered = renderer
                    .render_reduction(&spec, &mut ChoiceTape::new(shared_render_root.clone()));
                let first_line = rendered
                    .user_prompt
                    .lines()
                    .next()
                    .expect("non-empty prompt header")
                    .to_string();
                headers_across_algebras.insert(first_line);

                // Mutating `certificate` (`OpenScorePolicy::OptionIndexed` vs `UnscoredOpen` vs
                // `Unique` vs `Inconsistent` vs `Underdetermined`) and `expected_route` on the
                // exact same ZeroShot world must leave the ENTIRE rendered prompt byte-identical!
                let mut v_opt_indexed = spec.clone();
                v_opt_indexed.expected_route = ExpectedRoute::OpenNaturalCoT;
                v_opt_indexed.certificate = Certificate::OpenRoute {
                    kind: OpenReasoningKind::ContextualTradeoff,
                    score_policy: OpenScorePolicy::OptionIndexed {
                        correct_label: OptionLabel::A,
                    },
                };

                let mut v_unscored_open = v_opt_indexed.clone();
                v_unscored_open.certificate = Certificate::OpenRoute {
                    kind: OpenReasoningKind::ContextualTradeoff,
                    score_policy: OpenScorePolicy::UnscoredOpen,
                };

                let mut v_inconsistent = spec.clone();
                v_inconsistent.expected_route = ExpectedRoute::ReportConflictOrUnderdetermined;
                v_inconsistent.certificate = Certificate::Inconsistent {
                    proof: InconsistencyProof::AlgebraicContradiction {
                        conflicting_nodes: vec![DagNodeId(0)],
                    },
                };

                let mut v_underdetermined = spec.clone();
                v_underdetermined.expected_route = ExpectedRoute::ReportConflictOrUnderdetermined;
                v_underdetermined.certificate = Certificate::Underdetermined {
                    model_a: CandidateModel {
                        assignments: vec![("x".to_string(), SemanticValue::Bool(true))],
                        projected_answer: SemanticValue::Bool(true),
                    },
                    model_b: CandidateModel {
                        assignments: vec![("x".to_string(), SemanticValue::Bool(false))],
                        projected_answer: SemanticValue::Bool(false),
                    },
                };

                for variant in [
                    &v_opt_indexed,
                    &v_unscored_open,
                    &v_inconsistent,
                    &v_underdetermined,
                ] {
                    let var_rendered = renderer.render_reduction(
                        variant,
                        &mut ChoiceTape::new(shared_render_root.clone()),
                    );
                    assert_eq!(
                        var_rendered.user_prompt, rendered.user_prompt,
                        "score_policy or expected_route leaked into rendered Reduction prompt (skin={skin:?}, algebra={algebra:?})"
                    );
                }
            }

            assert_eq!(
                headers_across_algebras.len(),
                1,
                "byte-0 banner leaked ReductionAlgebra / OpenNaturalReasoning on skin={skin:?}, seed={pick_seed}: {headers_across_algebras:?}"
            );
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn prop_zero_byte0_banner_leak_across_reducibility_twins_and_arb_worlds(
        seed in 0u64..100_000,
        (mut spec, _arb_tape) in arb_reduction_world_spec(CategoryPartition::InternalFresh),
    ) {
        let renderer = IndependentAuthorRenderer::new();

        // 1. Paired `ReducibilityClosedVsOpen` twin (`ClosedAlgebraReduction` vs `OpenNaturalCoT`
        //    with matching `skin` and `root_id`) must emit the exact same byte-0 banner line!
        let root_id = LatentRootId::new(
            CategoryPartition::InternalFresh,
            CategoryDomainKind::Reduction,
            seed,
            seed % 97,
        );
        let mut pair = generate_reduction_twin_pair(
            root_id,
            ReductionTwinRecipe::ReducibilityClosedVsOpen,
        );
        if let (
            portia_worlds_extra::category::CategoryWorldSpec::Reduction(l),
            portia_worlds_extra::category::CategoryWorldSpec::Reduction(r),
        ) = (&mut pair.left, &mut pair.right)
        {
            l.shot_regime = ShotRegime::ZeroShot;
            r.shot_regime = ShotRegime::ZeroShot;
            l.upstream_stage = None;
            r.upstream_stage = None;
        }
        let mut lt = pair.left_tape.reset_for_replay();
        let mut rt = pair.right_tape.reset_for_replay();
        let twin_prompts = renderer.render_twin(&pair, &mut lt, &mut rt);
        let left_banner = twin_prompts.left.user_prompt.lines().next().unwrap_or("");
        let right_banner = twin_prompts.right.user_prompt.lines().next().unwrap_or("");
        prop_assert_eq!(
            left_banner,
            right_banner,
            "byte-0 header leaked ClosedAlgebraReduction vs OpenNaturalCoT on ReducibilityClosedVsOpen twin"
        );

        // 2. Arbitrary `ReductionWorldSpec` in ZeroShot: toggling `algebra` to `OpenNaturalReasoning`
        //    and toggling `OpenScorePolicy::{OptionIndexed, UnscoredOpen}` preserves byte-0 header,
        //    and toggling `OpenScorePolicy` / `expected_route` preserves the entire prompt!
        spec.shot_regime = ShotRegime::ZeroShot;
        spec.upstream_stage = None;
        let render_root = spec.root_id.clone();

        let base_prompt = renderer
            .render_reduction(&spec, &mut ChoiceTape::new(render_root.clone()))
            .user_prompt;

        let mut open_unscored = spec.clone();
        open_unscored.algebra = ReductionAlgebra::OpenNaturalReasoning;
        open_unscored.expected_route = ExpectedRoute::OpenNaturalCoT;
        open_unscored.certificate = Certificate::OpenRoute {
            kind: OpenReasoningKind::DefeasibleException,
            score_policy: OpenScorePolicy::UnscoredOpen,
        };
        let open_unscored_prompt = renderer
            .render_reduction(&open_unscored, &mut ChoiceTape::new(render_root.clone()))
            .user_prompt;

        let mut open_indexed = open_unscored.clone();
        open_indexed.certificate = Certificate::OpenRoute {
            kind: OpenReasoningKind::DefeasibleException,
            score_policy: OpenScorePolicy::OptionIndexed {
                correct_label: OptionLabel::B,
            },
        };
        let open_indexed_prompt = renderer
            .render_reduction(&open_indexed, &mut ChoiceTape::new(render_root))
            .user_prompt;

        prop_assert_eq!(
            base_prompt.lines().next(),
            open_unscored_prompt.lines().next(),
            "byte-0 header changed when algebra/route flipped to OpenNaturalReasoning/UnscoredOpen"
        );
        prop_assert_eq!(
            open_unscored_prompt,
            open_indexed_prompt,
            "OpenScorePolicy (UnscoredOpen vs OptionIndexed) leaked into rendered prompt"
        );
        let _ = QWEN3_IM_END_TOKEN_ID;
    }
}
