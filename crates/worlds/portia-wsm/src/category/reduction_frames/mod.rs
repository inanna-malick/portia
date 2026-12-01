//! Blinded second-author natural-English, unit-varied, & order-permuted reduction framing (`Brick 2B4`).
//!
//! Translates pure [`ReductionWorldSpec`] ASTs into natural field-ledger, retrospective-chronicle,
//! and multi-skin prompts (`w4b_independent_author_v1`) ordered strictly by
//! `presentation_order_key`, with zero dependence on `expected_route` or `portia-nursery`'s
//! primary renderer templates.

use portia_worlds_extra::category::{
    fnv1a64, mix64, AnalogicalRelationKind, ArithOp, AttributeTag, ByteSpan, Certificate,
    ChoiceOption, ChoiceTape, DagNodeId, DualMethodWitness, EntityAtom, EntityId,
    IndirectAttributeProjection, NumberNotation, OpenReasoningKind, OpenScorePolicy, PremiseDag,
    PremiseNode, PremiseRule, PropPredicateTag, QualitativeAxis, QuantityUnit, RationalValue,
    ReductionExemplarSpec, ReductionQuery, ReductionWorldSpec, RenderedOptionSpan, RenderedPrompt,
    ScaleMorphism, SemanticFact, SemanticValue, ShotRegime, ShrinkStage, SurfaceSkin, TurnStep,
};

use super::INDEPENDENT_AUTHOR_RENDERER_ID;

/// Render a [`ReductionWorldSpec`] into a deterministic, freshly phrased [`RenderedPrompt`].
pub fn render_independent_reduction(
    spec: &ReductionWorldSpec,
    tape: &mut ChoiceTape,
) -> RenderedPrompt {
    let mut w4b_tape = w4b_subtape(tape, "reduction");
    let frame_pick = tape.choose_index(ShrinkStage::Leaf, "w4b/reduction/frame_style", 4);

    let mut prompt = String::with_capacity(768);

    if let Some(stage_block) = render_upstream_stage(spec, tape) {
        prompt.push_str(&stage_block);
        prompt.push_str("\n\n");
    }

    if matches!(spec.shot_regime, ShotRegime::FewShot { .. }) && !spec.few_shot_exemplars.is_empty()
    {
        let ex_block = render_exemplars_section(spec.skin, &spec.few_shot_exemplars, tape);
        prompt.push_str(&ex_block);
        prompt.push_str("\n\n");
    }

    prompt.push_str(skin_dossier_banner(spec.skin, frame_pick));
    prompt.push('\n');
    if !spec.entities.is_empty() {
        let roster = spec
            .entities
            .iter()
            .map(|e| e.surface_ident.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        prompt.push_str(&format!(
            "Participating entities ({}): {roster}.\n",
            spec.entities.len()
        ));
    }

    let premises_prose = order_and_weave_premises(&spec.premise_dag, &spec.entities, &mut w4b_tape);
    prompt.push_str(&premises_prose);

    if let Some(dm) = &spec.premise_dag.dual_method {
        prompt.push('\n');
        prompt.push_str(&render_dual_method_note(dm, &spec.entities));
    }

    if let Some(sm) = &spec.scale_morphism {
        prompt.push('\n');
        prompt.push_str(&render_scale_note(sm));
    }

    if let Some(proj) = &spec.indirect_projection {
        prompt.push_str("\n\n");
        prompt.push_str(&render_indirect_table(proj, &spec.entities));
    }

    prompt.push_str("\n\n");
    let mut option_spans = Vec::new();
    let focal_span = render_query_options(
        &mut prompt,
        &spec.premise_dag.query,
        spec.skin,
        &spec.options,
        spec.indirect_projection.as_ref(),
        &spec.entities,
        &mut w4b_tape,
        &mut option_spans,
    );

    debug_assert!(
        focal_span.start < focal_span.end
            && focal_span.end <= prompt.len()
            && prompt.is_char_boundary(focal_span.start)
            && prompt.is_char_boundary(focal_span.end)
    );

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

/// Look up an entity's bound surface identifier (`rebind_entity_idents`-compatible).
fn resolve_entity_ident(entities: &[EntityAtom], id: EntityId) -> String {
    entities
        .iter()
        .find(|e| e.id == id)
        .map_or_else(|| format!("entity_{}", id.0), |e| e.surface_ident.clone())
}

/// Format a rational value with deterministic unit variation (`min`/`hr`, `mL`/`L`, `g`/`kg`, `cm`/`m`)
/// while stating the canonical equivalence so numeric targets remain 100% unambiguous.
fn format_unit_var(
    value: RationalValue,
    notation: NumberNotation,
    unit: QuantityUnit,
    w4b_tape: &mut ChoiceTape,
) -> String {
    let base_tok = value.format_with_notation(notation);
    let convert = w4b_tape.choose_bool(ShrinkStage::Leaf, "w4b/reduction/unit_var");
    match unit {
        QuantityUnit::Quantitative { .. } => format!("{base_tok} {}", unit.symbol()),
        QuantityUnit::Dimensionless => base_tok,
        QuantityUnit::Items => {
            if value.num.abs() >= value.den.saturating_mul(10_000) {
                if convert {
                    format!("{base_tok} telemetry packets (1 telemetry packet = 1 batch unit)")
                } else {
                    format!("{base_tok} batch units")
                }
            } else if convert {
                if let Some(ml) = value.checked_mul(RationalValue::from_int(1000)) {
                    format!(
                        "{} mL ({} L batch units, 1000 mL = 1 L = 1 item)",
                        ml.format_with_notation(NumberNotation::ReducedFraction),
                        base_tok
                    )
                } else {
                    format!("{base_tok} items")
                }
            } else {
                format!("{base_tok} batch units")
            }
        }
        QuantityUnit::Minutes => {
            if convert {
                if let Some(hrs) = value.checked_div(RationalValue::from_int(60)) {
                    format!(
                        "{} hr ({base_tok} min, 1 hr = 60 min)",
                        hrs.format_with_notation(NumberNotation::ReducedFraction)
                    )
                } else {
                    format!("{base_tok} min")
                }
            } else {
                format!("{base_tok} min")
            }
        }
        QuantityUnit::Hours => {
            if convert {
                if let Some(mins) = value.checked_mul(RationalValue::from_int(60)) {
                    format!(
                        "{} min ({base_tok} hr, 60 min = 1 hr)",
                        mins.format_with_notation(NumberNotation::ReducedFraction)
                    )
                } else {
                    format!("{base_tok} hr")
                }
            } else {
                format!("{base_tok} hr")
            }
        }
        QuantityUnit::Days => format!("{base_tok} days"),
        QuantityUnit::Meters => {
            if convert {
                if let Some(cm) = value.checked_mul(RationalValue::from_int(100)) {
                    format!(
                        "{} cm ({base_tok} m, 100 cm = 1 m)",
                        cm.format_with_notation(NumberNotation::ReducedFraction)
                    )
                } else {
                    format!("{base_tok} m")
                }
            } else {
                format!("{base_tok} m")
            }
        }
        QuantityUnit::Kilograms => {
            if convert {
                if let Some(grams) = value.checked_mul(RationalValue::from_int(1000)) {
                    format!(
                        "{} g ({base_tok} kg, 1000 g = 1 kg)",
                        grams.format_with_notation(NumberNotation::ReducedFraction)
                    )
                } else {
                    format!("{base_tok} kg")
                }
            } else {
                format!("{base_tok} kg")
            }
        }
        QuantityUnit::Credits => format!("{base_tok} credits"),
        QuantityUnit::PercentPoints => format!("{base_tok} percentage points"),
    }
}

fn format_tick_with_unit(tick: i64, unit: QuantityUnit, convert: bool) -> String {
    match unit {
        QuantityUnit::Hours if convert => format!("{tick} hr ({} min)", tick.saturating_mul(60)),
        QuantityUnit::Hours => format!("{tick} hr"),
        QuantityUnit::Minutes => format!("{tick} min"),
        QuantityUnit::Days => format!("{tick} days"),
        QuantityUnit::Quantitative { .. } => format!("{tick} {}", unit.symbol()),
        QuantityUnit::Dimensionless => tick.to_string(),
        QuantityUnit::Items => format!("{tick} units"),
        QuantityUnit::Meters => format!("{tick} m"),
        QuantityUnit::Kilograms => format!("{tick} kg"),
        QuantityUnit::Credits => format!("{tick} cr"),
        QuantityUnit::PercentPoints => format!("{tick} pp"),
    }
}

fn render_upstream_stage(spec: &ReductionWorldSpec, tape: &ChoiceTape) -> Option<String> {
    let link = spec.upstream_stage.as_ref()?;
    let mut up_tape = tape.sub_tape(fnv1a64("w4b/reduction/upstream_stage"));
    let up_rendered = render_independent_reduction(&link.upstream_spec, &mut up_tape);
    let handoff_desc = portia_worlds_extra::category::reduction::describe_stage_injection_target(
        spec,
        link.injected_leaf_node,
    );
    Some(format!(
        "=== Upstream Stage Context (feeds downstream leaf [N{}]) ===\n{handoff_desc}\n{}\n=== End Upstream Stage ===",
        link.injected_leaf_node.0, up_rendered.user_prompt
    ))
}

fn render_exemplars_section(
    skin: SurfaceSkin,
    exemplars: &[ReductionExemplarSpec],
    tape: &ChoiceTape,
) -> String {
    let mut blocks = Vec::with_capacity(exemplars.len() + 1);
    blocks.push(format!(
        "Worked Reference Examples ({} solved case(s)):",
        exemplars.len()
    ));

    for (idx, ex) in exemplars.iter().enumerate() {
        let mut ex_tape = tape.sub_tape(mix64(fnv1a64("w4b/reduction/exemplar"), idx as u64));
        let premises = order_and_weave_premises(&ex.premise_dag, &ex.entities, &mut ex_tape);
        let q_line = describe_query(&ex.premise_dag.query, None, &ex.entities);
        let mut ex_buf = format!("Example #{}:\n{}\nQuestion: {}", idx + 1, premises, q_line);
        if skin.has_options() && !ex.options.is_empty() {
            let mut dummy_spans = Vec::new();
            ex_buf.push('\n');
            append_skin_options(
                &mut ex_buf,
                skin,
                &ex.options,
                &ex.entities,
                &mut dummy_spans,
            );
        }
        let solved = format_exemplar_solution(&ex.certificate, &ex.options, skin, &ex.entities);
        ex_buf.push_str(&format!("\nWorked Answer: {solved}"));
        blocks.push(ex_buf);
    }

    blocks.join("\n\n")
}

fn format_exemplar_solution(
    cert: &Certificate,
    options: &[ChoiceOption],
    skin: SurfaceSkin,
    entities: &[EntityAtom],
) -> String {
    match cert {
        Certificate::Unique { value } => {
            if skin.has_options() {
                if let Some(opt) = options.iter().find(|o| &o.value == value) {
                    return format!(
                        "({}) {}",
                        opt.label.as_char(),
                        value.canonical_token(entities)
                    );
                }
            }
            value.canonical_token(entities)
        }
        Certificate::Inconsistent { .. } => {
            "The premises are inconsistent (contradictory constraints admit no valid solution)."
                .to_owned()
        }
        Certificate::Underdetermined { .. } => {
            "The premises are underdetermined (multiple distinct models satisfy the rules)."
                .to_owned()
        }
        Certificate::OpenRoute { score_policy, .. } => match score_policy {
            OpenScorePolicy::OptionIndexed { correct_label } => {
                format!("Option {}", correct_label.as_char())
            }
            OpenScorePolicy::UnscoredOpen => "Open tradeoff assessment.".to_owned(),
        },
    }
}

fn render_dual_method_note(dm: &DualMethodWitness, entities: &[EntityAtom]) -> String {
    let p_nodes = format_node_id_list(&dm.primary_cone_nodes);
    let s_nodes = format_node_id_list(&dm.secondary_cone_nodes);
    if dm.methods_agree {
        format!(
            "- [Cross-Check Audit] Secondary derivation path ({s_nodes}) independently agrees with primary path ({p_nodes})."
        )
    } else {
        format!(
            "- [Cross-Check Audit] Required reconciliation check: primary path ({p_nodes}) yields {}, whereas mandatory secondary path ({s_nodes}) yields {} (both paths are asserted simultaneously).",
            dm.primary_value.canonical_token(entities),
            dm.secondary_value.canonical_token(entities)
        )
    }
}

fn render_scale_note(sm: &ScaleMorphism) -> String {
    let fac_str = sm.factor.format_with_notation(sm.notation);
    let not_desc = match sm.notation {
        NumberNotation::Integer => "integer notation".to_owned(),
        NumberNotation::ExactDecimal { fractional_places } => {
            format!("exact decimal ({fractional_places} fractional places)")
        }
        NumberNotation::ReducedFraction => "reduced fraction (p/q)".to_owned(),
    };
    format!(
        "- [Scale Calibration] Linear inputs carry scale factor {fac_str} (target degree exponent {}, output formatted in {not_desc}).",
        sm.query_degree_exp
    )
}

fn render_indirect_table(proj: &IndirectAttributeProjection, entities: &[EntityAtom]) -> String {
    let rows = proj
        .table
        .iter()
        .map(|(src, dst)| {
            format!(
                "  {}  -->  {}",
                src.canonical_token(entities),
                dst.canonical_token(entities)
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    format!(
        "Attribute Projection Lookup Table (maps solved entity/value to `{}`):\n{}",
        proj.target_attribute.slug(),
        rows
    )
}

mod premises;
use premises::order_and_weave_premises;
mod query;
use query::{
    append_skin_options, attr_label, axis_phrase, describe_query, format_node_id_list,
    predicate_phrase, relation_phrase, render_query_options, skin_dossier_banner, truth_word,
    turn_phrase,
};

#[cfg(test)]
mod tests;
