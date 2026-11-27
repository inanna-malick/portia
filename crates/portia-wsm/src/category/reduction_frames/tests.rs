use super::*;
use crate::category::IndependentAuthorRenderer;
use portia_worlds_extra::category::{
    generate_reduction_twin_pair, generate_reduction_world,
    synthesize_reference_reduction_observation, CategoryDomainKind, CategoryGrader,
    CategoryPartition, CategoryWorldSpec, LatentRootId, OptionLabel, ReductionAlgebra,
    ReductionTwinRecipe, StandardCategoryGrader, ToolCreditPolicy, TypedStageLink, WorldRenderer,
};

#[test]
fn reduction_replay_presentation_order_rebind_and_grader_parity() {
    let renderer = IndependentAuthorRenderer::new();
    let grader = StandardCategoryGrader;

    for seed in 0..28u64 {
        let root = LatentRootId::new(
            CategoryPartition::InternalFresh,
            CategoryDomainKind::Reduction,
            0xB22D_0000 + seed,
            seed,
        );
        let mut gen_tape = ChoiceTape::new(root.clone());
        gen_tape.forced_overrides.insert(
            "world/reduction/algebra".to_owned(),
            (seed as usize % ReductionAlgebra::ALL.len()) as i64,
        );
        let mut spec = generate_reduction_world(&mut gen_tape);

        // Reverse presentation_order_key on odd seeds to exercise reverse-chronological ordering.
        if !seed.is_multiple_of(2) {
            for node in &mut spec.premise_dag.nodes {
                node.presentation_order_key = -i32::from(node.logical_step) * 10;
            }
        }

        if seed.is_multiple_of(3) {
            let mut world = CategoryWorldSpec::Reduction(Box::new(spec));
            world.rebind_entity_idents(|id, role, _old| {
                format!("rebound_{}_{}", role.slug(), id.0 + 50)
            });
            let CategoryWorldSpec::Reduction(inner) = world else {
                unreachable!("Reduction variant preserved across rebind_entity_idents");
            };
            spec = *inner;
        }

        let mut render_tape = ChoiceTape::new(root);
        let r1 = renderer.render_reduction(&spec, &mut render_tape);
        let mut replay = render_tape.reset_for_replay();
        let r2 = renderer.render_reduction(&spec, &mut replay);
        assert_eq!(r1, r2, "ChoiceTape replay must be byte-exact");

        // Verify node tags appear strictly in `nodes_in_presentation_order()` sequence.
        let expected_tags: Vec<String> = spec
            .premise_dag
            .nodes_in_presentation_order()
            .into_iter()
            .map(|n| format!("[N{} · Phase {}]", n.id.0, n.logical_step))
            .collect();
        let mut search_from = 0usize;
        for tag in &expected_tags {
            let rel = r1.user_prompt[search_from..]
                .find(tag)
                .expect("premise tag must appear inpresentation order");
            search_from += rel + tag.len();
        }

        // Verify rebound entity identifiers appear in prompt.
        for ent in &spec.entities {
            if ent.surface_ident.starts_with("rebound_") {
                assert!(r1.user_prompt.contains(&ent.surface_ident));
            }
        }

        let focal = r1.focal_span.expect("focal_span must be Some");
        assert!(focal.start < focal.end && focal.end <= r1.user_prompt.len());
        assert!(r1.user_prompt.is_char_boundary(focal.start));
        assert!(r1.user_prompt.is_char_boundary(focal.end));

        for opt_span in &r1.option_spans {
            assert!(
                opt_span.span.start < opt_span.span.end
                    && opt_span.span.end <= r1.user_prompt.len()
            );
            assert!(r1.user_prompt.is_char_boundary(opt_span.span.start));
            assert!(r1.user_prompt.is_char_boundary(opt_span.span.end));
        }

        let gold = synthesize_reference_reduction_observation(&spec);
        let verdict =
            grader.grade_reduction(&spec, &gold, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
        assert!(
            verdict.is_strict_pass()
                || matches!(
                    verdict.scoreability,
                    portia_worlds_extra::category::Scoreability::UnscoredOpenRoute
                ),
            "gold answer failed on spec {}: {:?}",
            spec.spec_id,
            verdict
        );
    }
}

#[test]
fn reduction_twins_render_cleanly_across_all_recipes() {
    let renderer = IndependentAuthorRenderer::new();
    for recipe in ReductionTwinRecipe::ALL {
        let root = LatentRootId::new(
            CategoryPartition::InternalFresh,
            CategoryDomainKind::Reduction,
            0x7714_0000 + recipe.index() as u64,
            recipe.index() as u64,
        );
        let pair = generate_reduction_twin_pair(root, recipe);
        let mut lt = pair.left_tape.reset_for_replay();
        let mut rt = pair.right_tape.reset_for_replay();
        let twin_out = renderer.render_twin(&pair, &mut lt, &mut rt);
        assert!(!twin_out.left.user_prompt.is_empty());
        assert!(!twin_out.right.user_prompt.is_empty());

        let flipped = pair.reverse_action_assignment();
        let mut lt2 = flipped.left_tape.reset_for_replay();
        let mut rt2 = flipped.right_tape.reset_for_replay();
        let flipped_out = renderer.render_twin(&flipped, &mut lt2, &mut rt2);
        assert_eq!(twin_out.left.user_prompt, flipped_out.left.user_prompt);
        assert_eq!(twin_out.right.user_prompt, flipped_out.right.user_prompt);
    }

    // Verify multi-stage `TypedStageLink` and `CalibrationFit` guard.
    assert!(
        IndependentAuthorRenderer::ensure_non_fit_partition(CategoryPartition::CalibrationFit)
            .is_err()
    );
    assert!(
        IndependentAuthorRenderer::ensure_non_fit_partition(CategoryPartition::InternalFresh)
            .is_ok()
    );

    let up_root = LatentRootId::new(
        CategoryPartition::InternalFresh,
        CategoryDomainKind::Reduction,
        0x9901,
        0,
    );
    let mut up_tape = ChoiceTape::new(up_root.clone());
    let up_spec = generate_reduction_world(&mut up_tape);
    let mut down_spec = up_spec.clone();
    down_spec.upstream_stage = Some(TypedStageLink {
        upstream_spec: Box::new(up_spec),
        injected_leaf_node: DagNodeId(0),
    });
    let mut r_tape = ChoiceTape::new(up_root);
    let staged_prompt = renderer.render_reduction(&down_spec, &mut r_tape);
    assert!(staged_prompt
        .user_prompt
        .contains("Upstream Stage Context (feeds downstream leaf [N0])"));
}

#[test]
fn byte_zero_dossier_banner_depends_strictly_on_skin_and_frame_pick_without_policy_leak() {
    let renderer = IndependentAuthorRenderer::new();
    for (skin_idx, &skin) in SurfaceSkin::ALL.iter().enumerate() {
        if skin == SurfaceSkin::DirectValueFreeform {
            continue;
        }
        let render_root = LatentRootId::new(
            CategoryPartition::InternalFresh,
            CategoryDomainKind::Reduction,
            0xB411_0000 + skin_idx as u64,
            skin_idx as u64,
        );
        let mut observed_headers = Vec::new();
        for (alg_idx, &algebra) in ReductionAlgebra::ALL.iter().enumerate() {
            let mut gen_tape = ChoiceTape::new(render_root.clone());
            gen_tape
                .forced_overrides
                .insert("world/reduction/upstream_stage".to_owned(), 0);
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
            assert_eq!(spec.algebra, algebra);
            assert_eq!(spec.skin, skin);

            let first_line = renderer
                .render_reduction(&spec, &mut ChoiceTape::new(render_root.clone()))
                .user_prompt
                .lines()
                .next()
                .unwrap()
                .to_owned();
            observed_headers.push(first_line.clone());

            if algebra == ReductionAlgebra::OpenNaturalReasoning {
                spec.certificate = Certificate::OpenRoute {
                    kind: OpenReasoningKind::ContextualTradeoff,
                    score_policy: OpenScorePolicy::UnscoredOpen,
                };
                let unscored_hdr = renderer
                    .render_reduction(&spec, &mut ChoiceTape::new(render_root.clone()))
                    .user_prompt
                    .lines()
                    .next()
                    .unwrap()
                    .to_owned();
                spec.certificate = Certificate::OpenRoute {
                    kind: OpenReasoningKind::ContextualTradeoff,
                    score_policy: OpenScorePolicy::OptionIndexed {
                        correct_label: OptionLabel::A,
                    },
                };
                let indexed_hdr = renderer
                    .render_reduction(&spec, &mut ChoiceTape::new(render_root.clone()))
                    .user_prompt
                    .lines()
                    .next()
                    .unwrap()
                    .to_owned();
                assert_eq!(unscored_hdr, first_line);
                assert_eq!(indexed_hdr, first_line);
            }
        }
        for hdr in &observed_headers {
            assert_eq!(
                hdr, &observed_headers[0],
                "byte-0 dossier banner leaked algebra/policy on skin {skin:?}"
            );
        }
    }
}
