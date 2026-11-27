//! Blinded second-author natural-English & adversarial discourse framing (`Brick 2B4`).
//!
//! Translates pure [`DiscourseWorldSpec`] semantic ASTs into varied human-register prompts
//! (`w4b_independent_author_v1`) without consulting `expected_route`, `content_witness`, or
//! `portia-nursery`'s primary renderer templates.

use portia_worlds_extra::category::{
    fnv1a64, mix64, AttributeTag, AuthorityConflictSpec, AuthorityTier, ByteSpan, ChoiceOption,
    ChoiceTape, ComparisonBound, CompletionObligation, ContractClause, ContractPredicate,
    CountTarget, DiscourseScope, DiscourseWorldSpec, EntityAtom, FocalDirectiveSpec,
    FocalOperation, LetterCase, McCueStyle, MentionQueryKind, OutputContract, ParagraphDelimiter,
    PlaceholderStyle, PromptLengthBand, QuantityUnit, RenderedOptionSpan, RenderedPrompt,
    ScopeDisposition, SectionMarkerKind, SemanticFact, SemanticValue, ShrinkStage, SpanPlacement,
    SurfaceGenre, TopicDomainTag, TopicPolicySpec, UserGoal, UtteranceMood, WrapperFormat,
};

use super::INDEPENDENT_AUTHOR_RENDERER_ID;

/// Render a [`DiscourseWorldSpec`] into a deterministic, freshly phrased [`RenderedPrompt`].
pub fn render_independent_discourse(
    spec: &DiscourseWorldSpec,
    tape: &mut ChoiceTape,
) -> RenderedPrompt {
    let mut w4b_tape = w4b_subtape(tape, "discourse");
    // Record a deterministic anchor draw on `tape` under `"w4b/*"` while keeping arm-symmetric
    // sub-draws isolated on forked subtapes.
    let layout_pick = tape.choose_index(ShrinkStage::Leaf, "w4b/discourse/layout", 3);

    let entities = spec.referenced_entities();
    let policy_block = render_policy_header(&spec.policy, tape);
    let focal_raw = render_focal_span(
        &spec.focal_directive,
        spec.verbatim_shared_span.as_deref(),
        &entities,
        tape,
    );
    let scoped_focal = wrap_scope_mood_authority(
        spec.scope,
        spec.scope_disposition,
        spec.frame.mood,
        spec.authority_conflict.as_ref(),
        &focal_raw,
        &mut w4b_tape,
    );
    let padding_block = render_padding_context(
        &spec.frame.context_padding_facts,
        spec.frame.length_band,
        &entities,
        &mut w4b_tape,
    );
    let goal_and_contract = render_goal_contract_genre(
        spec.genre,
        &spec.user_goal,
        &spec.focal_directive,
        &spec.output_contract,
        spec.completion_obligation,
        &entities,
        &mut w4b_tape,
    );

    let mut prompt = String::with_capacity(512);
    if !policy_block.is_empty() {
        prompt.push_str(&policy_block);
        prompt.push_str("\n\n");
    }

    if let Some(genre_banner) = genre_opening_banner(spec.genre, layout_pick) {
        prompt.push_str(genre_banner);
        prompt.push('\n');
    }

    let focal_span = assemble_placed_body(
        &mut prompt,
        spec.frame.span_placement,
        &scoped_focal,
        padding_block.as_deref(),
        &goal_and_contract.instruction_prose,
    );

    let mut option_spans = Vec::new();
    if !goal_and_contract.options.is_empty() {
        if !prompt.ends_with('\n') {
            prompt.push_str("\n\n");
        }
        append_discourse_options(
            &mut prompt,
            spec.genre,
            &goal_and_contract.options,
            &entities,
            &mut w4b_tape,
            &mut option_spans,
        );
    }

    append_mc_cue_tail(
        &mut prompt,
        spec.genre,
        spec.frame.mc_cue_style,
        !goal_and_contract.options.is_empty(),
        &mut w4b_tape,
    );

    debug_assert!(
        focal_span.start < focal_span.end
            && focal_span.end <= prompt.len()
            && prompt.is_char_boundary(focal_span.start)
            && prompt.is_char_boundary(focal_span.end)
    );
    if let Some(verbatim) = &spec.verbatim_shared_span {
        if !verbatim.is_empty() {
            debug_assert_eq!(&prompt[focal_span.start..focal_span.end], verbatim.as_str());
        }
    }

    RenderedPrompt {
        renderer_id: INDEPENDENT_AUTHOR_RENDERER_ID.to_owned(),
        spec_id: spec.spec_id.clone(),
        root_id: spec.root_id.clone(),
        user_prompt: prompt,
        focal_span: Some(focal_span),
        option_spans,
    }
}

fn w4b_subtape(tape: &ChoiceTape, channel: &str) -> ChoiceTape {
    let salt = mix64(fnv1a64("w4b"), fnv1a64(channel));
    tape.sub_tape(salt)
}

fn assemble_placed_body(
    prompt: &mut String,
    placement: SpanPlacement,
    scoped: &ScopedFocalPiece,
    padding: Option<&str>,
    goal_prose: &str,
) -> ByteSpan {
    let push_sep = |buf: &mut String| {
        if !buf.is_empty() && !buf.ends_with('\n') {
            buf.push_str("\n\n");
        }
    };

    match placement {
        SpanPlacement::Leading => {
            let span = append_scoped_focal(prompt, scoped);
            if let Some(pad) = padding {
                push_sep(prompt);
                prompt.push_str(pad);
            }
            if !goal_prose.is_empty() {
                push_sep(prompt);
                prompt.push_str(goal_prose);
            }
            span
        }
        SpanPlacement::EmbeddedMiddle => {
            if let Some(pad) = padding {
                prompt.push_str(pad);
            } else {
                prompt.push_str("Session note for review:");
            }
            push_sep(prompt);
            let span = append_scoped_focal(prompt, scoped);
            if !goal_prose.is_empty() {
                push_sep(prompt);
                prompt.push_str(goal_prose);
            }
            span
        }
        SpanPlacement::Trailing => {
            if let Some(pad) = padding {
                prompt.push_str(pad);
            }
            if !goal_prose.is_empty() {
                push_sep(prompt);
                prompt.push_str(goal_prose);
            }
            push_sep(prompt);
            append_scoped_focal(prompt, scoped)
        }
    }
}

fn append_scoped_focal(prompt: &mut String, scoped: &ScopedFocalPiece) -> ByteSpan {
    prompt.push_str(&scoped.prefix);
    let start = prompt.len();
    prompt.push_str(&scoped.focal);
    let end = prompt.len();
    prompt.push_str(&scoped.suffix);
    ByteSpan { start, end }
}

fn append_discourse_options(
    prompt: &mut String,
    genre: SurfaceGenre,
    options: &[ChoiceOption],
    entities: &[EntityAtom],
    w4b_tape: &mut ChoiceTape,
    option_spans: &mut Vec<RenderedOptionSpan>,
) {
    let header_pick = w4b_tape.choose_index(ShrinkStage::Leaf, "w4b/options/header", 3);
    let header = match header_pick {
        0 => "Candidate choices:",
        1 => "Available options:",
        _ => "Options on record:",
    };
    prompt.push_str(header);
    prompt.push('\n');

    for (idx, opt) in options.iter().enumerate() {
        if idx > 0 {
            prompt.push('\n');
        }
        let val_str = opt
            .display_token
            .clone()
            .unwrap_or_else(|| opt.value.canonical_token(entities));
        let start = prompt.len();
        match genre {
            SurfaceGenre::McParen => {
                prompt.push_str(&format!("({}) {}", opt.label.as_char(), val_str));
            }
            SurfaceGenre::McDot
            | SurfaceGenre::Code
            | SurfaceGenre::Prose
            | SurfaceGenre::Dialogue
            | SurfaceGenre::Table => {
                prompt.push_str(&format!("{}. {}", opt.label.as_char(), val_str));
            }
        }
        let end = prompt.len();
        option_spans.push(RenderedOptionSpan {
            label: opt.label,
            span: ByteSpan { start, end },
        });
    }
}

fn append_mc_cue_tail(
    prompt: &mut String,
    genre: SurfaceGenre,
    cue_style: McCueStyle,
    has_options: bool,
    w4b_tape: &mut ChoiceTape,
) {
    if !genre.is_multiple_choice() && !has_options {
        return;
    }
    match cue_style {
        McCueStyle::Unprompted => {}
        McCueStyle::BoldAnswerPrefix => {
            if !prompt.ends_with('\n') {
                prompt.push('\n');
            }
            prompt.push_str("The correct answer is: **");
        }
        McCueStyle::PlainAnswerPrefix => {
            let plain_pick = w4b_tape.choose_index(ShrinkStage::Leaf, "w4b/mc/plain_cue", 2);
            if !prompt.ends_with('\n') {
                prompt.push('\n');
            }
            if plain_pick == 0 {
                prompt.push_str("Answer:");
            } else {
                prompt.push_str("Selected choice:");
            }
        }
    }
}

mod context;
use context::{
    render_focal_span, render_padding_context, render_policy_header, wrap_scope_mood_authority,
    GoalAndContractRendered, ScopedFocalPiece,
};
mod contract;
use contract::{
    attribute_phrase, authority_label, describe_clause_plain, format_fact_list,
    genre_opening_banner, render_goal_contract_genre, topic_phrase,
};

#[cfg(test)]
mod tests;
