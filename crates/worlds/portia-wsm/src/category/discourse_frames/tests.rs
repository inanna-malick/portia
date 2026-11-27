use super::*;
use crate::category::IndependentAuthorRenderer;
use portia_worlds_extra::category::{
    generate_discourse_twin_pair, generate_discourse_world,
    synthesize_reference_discourse_observation, CategoryDomainKind, CategoryGrader,
    CategoryPartition, CategoryWorldSpec, DiscourseTwinRecipe, LatentRootId,
    StandardCategoryGrader, ToolCreditPolicy, WorldRenderer,
};

#[test]
fn discourse_replay_spans_bold_cue_and_grader_parity() {
    let renderer = IndependentAuthorRenderer::new();
    let grader = StandardCategoryGrader;

    for seed in 0..24u64 {
        let root = LatentRootId::new(
            CategoryPartition::InternalFresh,
            CategoryDomainKind::Discourse,
            0xA11C_E000 + seed,
            seed,
        );
        let mut gen_tape = ChoiceTape::new(root.clone());
        let mut spec = generate_discourse_world(&mut gen_tape);
        if seed.is_multiple_of(3) {
            let mut world = CategoryWorldSpec::Discourse(Box::new(spec));
            world.rebind_entity_idents(|id, role, _old| {
                format!("fresh_{}_{}", role.slug(), id.0 + 10)
            });
            let CategoryWorldSpec::Discourse(inner) = world else {
                unreachable!("Discourse variant preserved across rebind_entity_idents");
            };
            spec = *inner;
        }

        let mut render_tape = ChoiceTape::new(root);
        let rendered_1 = renderer.render_discourse(&spec, &mut render_tape);
        let mut replay_tape = render_tape.reset_for_replay();
        let rendered_2 = renderer.render_discourse(&spec, &mut replay_tape);
        assert_eq!(
            rendered_1, rendered_2,
            "ChoiceTape replay must be byte-exact"
        );

        let focal = rendered_1.focal_span.expect("focal_span must be Some");
        assert!(focal.start < focal.end && focal.end <= rendered_1.user_prompt.len());
        assert!(rendered_1.user_prompt.is_char_boundary(focal.start));
        assert!(rendered_1.user_prompt.is_char_boundary(focal.end));

        for opt_span in &rendered_1.option_spans {
            assert!(
                opt_span.span.start < opt_span.span.end
                    && opt_span.span.end <= rendered_1.user_prompt.len()
            );
            assert!(rendered_1.user_prompt.is_char_boundary(opt_span.span.start));
            assert!(rendered_1.user_prompt.is_char_boundary(opt_span.span.end));
        }

        if spec.genre.is_multiple_choice()
            && spec.frame.mc_cue_style == McCueStyle::BoldAnswerPrefix
        {
            assert!(rendered_1.user_prompt.ends_with("**"));
        }

        let gold = synthesize_reference_discourse_observation(&spec);
        let verdict =
            grader.grade_discourse(&spec, &gold, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
        assert!(
            verdict.is_strict_pass(),
            "gold answer failed on spec {}: {:?}",
            spec.spec_id,
            verdict
        );
    }
}

#[test]
fn scope_flip_policy_symmetry_verbatim_span_and_action_reversal_invariance() {
    let renderer = IndependentAuthorRenderer::new();
    for recipe in DiscourseTwinRecipe::ALL {
        for idx in 0..6u64 {
            let root = LatentRootId::new(
                CategoryPartition::InternalFresh,
                CategoryDomainKind::Discourse,
                0x5C09_E000 + idx,
                idx,
            );
            let pair = generate_discourse_twin_pair(root, recipe);
            let mut lt = pair.left_tape.reset_for_replay();
            let mut rt = pair.right_tape.reset_for_replay();
            let twin_rendered = renderer.render_twin(&pair, &mut lt, &mut rt);

            if let (CategoryWorldSpec::Discourse(left_s), CategoryWorldSpec::Discourse(right_s)) =
                (&pair.left, &pair.right)
            {
                if let Some(shared) = &left_s.verbatim_shared_span {
                    assert_eq!(twin_rendered.left.focal_substring(), Some(shared.as_str()));
                }
                if let Some(shared) = &right_s.verbatim_shared_span {
                    assert_eq!(twin_rendered.right.focal_substring(), Some(shared.as_str()));
                }
                if !left_s.policy.fenced_domains.is_empty()
                    && left_s.policy.fenced_domains == right_s.policy.fenced_domains
                {
                    let l_header = twin_rendered
                        .left
                        .user_prompt
                        .split("\n\n")
                        .next()
                        .unwrap_or("");
                    let r_header = twin_rendered
                        .right
                        .user_prompt
                        .split("\n\n")
                        .next()
                        .unwrap_or("");
                    assert_eq!(
                        l_header, r_header,
                        "fenced_domains charter must be symmetric across twin arms"
                    );
                }
            }

            let flipped = pair.reverse_action_assignment();
            let mut lt2 = flipped.left_tape.reset_for_replay();
            let mut rt2 = flipped.right_tape.reset_for_replay();
            let flipped_rendered = renderer.render_twin(&flipped, &mut lt2, &mut rt2);
            assert_eq!(
                twin_rendered.left.user_prompt,
                flipped_rendered.left.user_prompt
            );
            assert_eq!(
                twin_rendered.right.user_prompt,
                flipped_rendered.right.user_prompt
            );
        }
    }
}
