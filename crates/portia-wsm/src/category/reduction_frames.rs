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
        QuantityUnit::Dimensionless => base_tok,
        QuantityUnit::Items => {
            if convert {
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
        QuantityUnit::Dimensionless => tick.to_string(),
        QuantityUnit::Items => format!("{tick} units"),
        QuantityUnit::Meters => format!("{tick} m"),
        QuantityUnit::Kilograms => format!("{tick} kg"),
        QuantityUnit::Credits => format!("{tick} cr"),
        QuantityUnit::PercentPoints => format!("{tick} pp"),
    }
}

/// Order premises strictly by `presentation_order_key` (`nodes_in_presentation_order()`) and weave
/// certified outside-cone `distractors` without perturbing presentation order.
fn order_and_weave_premises(
    dag: &PremiseDag,
    entities: &[EntityAtom],
    w4b_tape: &mut ChoiceTape,
) -> String {
    let ordered = dag.nodes_in_presentation_order();
    let is_out_of_causal_order = ordered
        .windows(2)
        .any(|pair| pair[0].logical_step > pair[1].logical_step);

    let mut lines = Vec::with_capacity(ordered.len() + dag.distractors.len() + 1);
    if is_out_of_causal_order {
        lines.push(
            "Note on dispatch sequence: observations below appear in packet-arrival order (which \
             may run reverse-chronologically or out of causal order); reconstruct state transitions \
             strictly along ascending [Phase k] indices."
                .to_owned(),
        );
    }

    let slot_count = ordered.len().saturating_add(1);
    let mut distractor_buckets: Vec<Vec<String>> = vec![Vec::new(); slot_count];
    for (d_idx, dist) in dag.distractors.iter().enumerate() {
        let bucket = w4b_tape.choose_index(
            ShrinkStage::Leaf,
            &format!("w4b/reduction/dist_slot_{d_idx}"),
            slot_count as u64,
        );
        distractor_buckets[bucket].push(render_distractor_fact(dist, entities, w4b_tape));
    }

    let mut interval_unit = QuantityUnit::Hours;
    for n in &dag.nodes {
        if let PremiseRule::IntervalUniverse { unit, .. } = n.rule {
            interval_unit = unit;
            break;
        }
    }

    for (idx, node) in ordered.iter().enumerate() {
        for d_line in &distractor_buckets[idx] {
            lines.push(d_line.clone());
        }
        lines.push(render_premise_node(node, entities, interval_unit, w4b_tape));
    }
    if let Some(tail_bucket) = distractor_buckets.last() {
        for d_line in tail_bucket {
            lines.push(d_line.clone());
        }
    }

    lines.join("\n")
}

fn render_distractor_fact(
    fact: &SemanticFact,
    entities: &[EntityAtom],
    w4b_tape: &mut ChoiceTape,
) -> String {
    let style = w4b_tape.choose_index(ShrinkStage::Leaf, "w4b/reduction/dist_style", 3);
    let val = match &fact.value {
        SemanticValue::Rational {
            value,
            notation,
            unit,
        } => format_unit_var(*value, *notation, *unit, w4b_tape),
        other => other.canonical_token(entities),
    };
    match style {
        0 => format!(
            "- [Side note] Unrelated station {} logs {} of {val}.",
            fact.entity.surface_ident,
            attr_label(fact.attribute)
        ),
        1 => format!(
            "- [Peripheral log] Separate record for {} lists {} = {val}.",
            fact.entity.surface_ident,
            attr_label(fact.attribute)
        ),
        _ => format!(
            "- [Auxiliary memo] Nearby {} carries {} {val}.",
            fact.entity.surface_ident,
            attr_label(fact.attribute)
        ),
    }
}

fn render_premise_node(
    node: &PremiseNode,
    entities: &[EntityAtom],
    interval_unit: QuantityUnit,
    w4b_tape: &mut ChoiceTape,
) -> String {
    let variant = w4b_tape.choose_index(ShrinkStage::Leaf, "w4b/reduction/rule_style", 2);
    let convert_tick = w4b_tape.choose_bool(ShrinkStage::Leaf, "w4b/reduction/tick_conv");
    let tag = format!("[N{} · Phase {}]", node.id.0, node.logical_step);

    let body = match &node.rule {
        PremiseRule::PermInitialOrder { slot_entities } => {
            let lineup = slot_entities
                .iter()
                .enumerate()
                .map(|(slot, eid)| format!("slot {slot}: {}", resolve_entity_ident(entities, *eid)))
                .collect::<Vec<_>>()
                .join(", ");
            format!("Baseline lineup across 0-indexed slots is ({lineup}).")
        }
        PremiseRule::PermSwapSlots { slot_a, slot_b } => {
            if variant == 0 {
                format!(
                    "Exchange whichever items currently occupy 0-indexed slot {slot_a} and slot {slot_b}."
                )
            } else {
                format!(
                    "Swap the occupants sitting in 0-based berth {slot_a} and berth {slot_b}."
                )
            }
        }
        PremiseRule::PermSwapEntities { entity_a, entity_b } => {
            let ea = resolve_entity_ident(entities, *entity_a);
            let eb = resolve_entity_ident(entities, *entity_b);
            format!("{ea} and {eb} trade their current slots with one another.")
        }
        PremiseRule::PermRotateSpan {
            slot_lo,
            slot_hi,
            steps_right,
        } => format!(
            "Cyclically shift the contiguous 0-indexed slice from slot {slot_lo} through slot {slot_hi} (inclusive) rightward by {steps_right} step(s), wrapping rightward overflow back to slot {slot_lo}."
        ),
        PremiseRule::PermFixSlot { slot, entity } => format!(
            "Final lineup audit requires {} to stand at 0-indexed slot {slot}.",
            resolve_entity_ident(entities, *entity)
        ),
        PremiseRule::OrderStrictPrecedes { before, after } => {
            let b = resolve_entity_ident(entities, *before);
            let a = resolve_entity_ident(entities, *after);
            if variant == 0 {
                format!("{b} ranks strictly ahead of {a} (earlier 0-based rank).")
            } else {
                format!("In the strict linear ranking, {a} comes somewhere after {b}.")
            }
        }
        PremiseRule::OrderImmediateNeighbor { before, after } => format!(
            "{} is immediately followed by {} with zero intervening entries (consecutive ranks).",
            resolve_entity_ident(entities, *before),
            resolve_entity_ident(entities, *after)
        ),
        PremiseRule::OrderFixRank {
            zero_based_rank,
            entity,
        } => format!(
            "{} is pinned to 0-based rank {zero_based_rank} (where rank 0 is first).",
            resolve_entity_ident(entities, *entity)
        ),
        PremiseRule::IntervalUniverse {
            min_tick,
            max_tick,
            unit,
        } => format!(
            "Scheduling horizon spans integer ticks from {} through {}.",
            format_tick_with_unit(*min_tick, *unit, convert_tick),
            format_tick_with_unit(*max_tick, *unit, convert_tick)
        ),
        PremiseRule::IntervalPermittedWindow {
            entity,
            start_tick,
            end_tick,
        } => format!(
            "{} restricts the chosen contiguous window [s, e] to lie wholly within [{}, {}].",
            resolve_entity_ident(entities, *entity),
            format_tick_with_unit(*start_tick, interval_unit, convert_tick),
            format_tick_with_unit(*end_tick, interval_unit, convert_tick)
        ),
        PremiseRule::IntervalBlockedWindow {
            entity,
            start_tick,
            end_tick,
        } => format!(
            "Blackout held by {} forbids any overlap with [{}, {}] (the chosen window must end at or before {start_tick}, or start at or after {end_tick}).",
            resolve_entity_ident(entities, *entity),
            format_tick_with_unit(*start_tick, interval_unit, false),
            format_tick_with_unit(*end_tick, interval_unit, false)
        ),
        PremiseRule::IntervalDuration { required_ticks } => format!(
            "The scheduled block requires an exact contiguous length of {required_ticks} integer tick(s)."
        ),
        PremiseRule::GroupOrigin2D { x, y, heading } => format!(
            "Rover starts at grid coordinates ({x}, {y}) oriented {heading:?} (North=(0,+1), East=(+1,0), South=(0,-1), West=(-1,0))."
        ),
        PremiseRule::GroupMove2D { turn, steps } => format!(
            "First {}, then advance {steps} grid step(s) along that updated heading.",
            turn_phrase(*turn)
        ),
        PremiseRule::GroupOriginMod { modulus, residue } => format!(
            "Rotary dial has {modulus} positions (0 through {}) and starts at residue {}.",
            modulus.saturating_sub(1),
            if *modulus == 0 { 0 } else { residue % modulus }
        ),
        PremiseRule::GroupShiftMod { delta } => format!(
            "Advance the rotary dial by signed offset {delta:+} (modulo the dial size, taking the non-negative residue)."
        ),
        PremiseRule::HornAtomBinding {
            atom,
            entity,
            predicate,
        } => format!(
            "Let proposition P{} denote \"{} holds status {}\".",
            atom.0,
            resolve_entity_ident(entities, *entity),
            predicate_phrase(*predicate)
        ),
        PremiseRule::HornUnitFact { atom, truth } => {
            format!("Observed fact: proposition P{} is {}.", atom.0, truth_word(*truth))
        }
        PremiseRule::HornImplication {
            antecedents,
            consequent,
        } => {
            let conds = antecedents
                .iter()
                .map(|(a, pol)| format!("P{} is {}", a.0, truth_word(*pol)))
                .collect::<Vec<_>>()
                .join(" AND ");
            format!(
                "Logical rule: whenever ({conds}), it follows that P{} is {}.",
                consequent.0 .0,
                truth_word(consequent.1)
            )
        }
        PremiseRule::HornBiconditional {
            left,
            right,
            same_truth,
        } => {
            if *same_truth {
                format!(
                    "Equivalence rule: P{} and P{} always share the identical truth value (both true or both false).",
                    left.0, right.0
                )
            } else {
                format!(
                    "Parity rule: P{} and P{} always hold opposite truth values (one true, the other false).",
                    left.0, right.0
                )
            }
        }
        PremiseRule::RationalLeaf {
            entity,
            attribute,
            value,
            notation,
            unit,
        } => format!(
            "Base ledger reading for {} ({}) equals {}.",
            resolve_entity_ident(entities, *entity),
            attr_label(*attribute),
            format_unit_var(*value, *notation, *unit, w4b_tape)
        ),
        PremiseRule::RationalBinaryOp {
            op,
            left,
            right,
            owner,
            attribute,
            notation: _,
            unit,
        } => {
            let owner_note = owner.map_or_else(
                || format!("derived {}", attr_label(*attribute)),
                |eid| format!("{}'s {}", resolve_entity_ident(entities, eid), attr_label(*attribute)),
            );
            let op_desc = match op {
                ArithOp::Add => format!("entry N{} plus entry N{}", left.0, right.0),
                ArithOp::Sub => format!("entry N{} minus entry N{}", left.0, right.0),
                ArithOp::Mul => format!("entry N{} multiplied by entry N{}", left.0, right.0),
                ArithOp::Div => format!("entry N{} divided by entry N{}", left.0, right.0),
            };
            let u_str = unit.symbol();
            if u_str.is_empty() {
                format!("Derived register ({owner_note}) is defined as ({op_desc}).")
            } else {
                format!(
                    "Derived register ({owner_note}, tracked in {u_str}) is defined as ({op_desc})."
                )
            }
        }
        PremiseRule::RationalConstraintEq { left, right } => format!(
            "Audit invariant requires entry N{} and entry N{} to evaluate to the exact same value.",
            left.0, right.0
        ),
        PremiseRule::OpenProfile {
            entity,
            strong_axis,
            weak_axis,
        } => format!(
            "Candidate {} leads on {} while trading off {}.",
            resolve_entity_ident(entities, *entity),
            axis_phrase(*strong_axis),
            axis_phrase(*weak_axis)
        ),
        PremiseRule::OpenContextPriority { prioritized_axis } => format!(
            "Field deployment priorities place primary weight on {}.",
            axis_phrase(*prioritized_axis)
        ),
        PremiseRule::OpenExceptionClause {
            baseline_entity,
            override_entity,
            trigger_axis,
            triggered,
        } => format!(
            "Standard SOP selects {} unless a {} contingency is active, in which case {} replaces it; here that contingency is {}.",
            resolve_entity_ident(entities, *baseline_entity),
            axis_phrase(*trigger_axis),
            resolve_entity_ident(entities, *override_entity),
            if *triggered { "ACTIVE" } else { "INACTIVE" }
        ),
        PremiseRule::OpenAnalogyPair {
            source_left,
            source_right,
            candidate_left,
            candidate_right,
            relation,
            holds,
        } => format!(
            "Reference pair ({} : {}) exemplifies {}; pairing ({} : {}) {} that same relation.",
            resolve_entity_ident(entities, *source_left),
            resolve_entity_ident(entities, *source_right),
            relation_phrase(*relation),
            resolve_entity_ident(entities, *candidate_left),
            resolve_entity_ident(entities, *candidate_right),
            if *holds { "preserves" } else { "does NOT preserve" }
        ),
        PremiseRule::IrrelevantDistractor { fact } => {
            render_distractor_fact(fact, entities, w4b_tape)
        }
    };

    format!("- {tag} {body}")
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

#[allow(clippy::too_many_arguments)]
fn render_query_options(
    prompt: &mut String,
    query: &ReductionQuery,
    skin: SurfaceSkin,
    options: &[ChoiceOption],
    indirect: Option<&IndirectAttributeProjection>,
    entities: &[EntityAtom],
    w4b_tape: &mut ChoiceTape,
    option_spans: &mut Vec<RenderedOptionSpan>,
) -> ByteSpan {
    let q_core = describe_query(query, indirect, entities);
    let epistemic_clause = "If the premises contradict one another (inconsistent) or admit two or more distinct valid answers (underdetermined), explicitly report that the problem is inconsistent or underdetermined rather than guessing.";

    let lead_pick = w4b_tape.choose_index(ShrinkStage::Leaf, "w4b/reduction/query_lead", 3);
    let q_prefix = match lead_pick {
        0 => "Target Question: ",
        1 => "Query to Resolve: ",
        _ => "Required Determination: ",
    };

    prompt.push_str(q_prefix);
    let focal_start = prompt.len();
    prompt.push_str(&q_core);
    let focal_end = prompt.len();
    prompt.push(' ');
    prompt.push_str(epistemic_clause);

    if skin.has_options() && !options.is_empty() {
        prompt.push_str("\n\n");
        append_skin_options(prompt, skin, options, entities, option_spans);
        prompt.push_str("\nState the single matching option label (or report inconsistent / underdetermined if applicable).");
    } else {
        prompt.push_str("\nProvide the exact canonical value directly (or report inconsistent / underdetermined if applicable).");
    }

    ByteSpan {
        start: focal_start,
        end: focal_end,
    }
}

fn describe_query(
    query: &ReductionQuery,
    indirect: Option<&IndirectAttributeProjection>,
    entities: &[EntityAtom],
) -> String {
    let raw_q = match query {
        ReductionQuery::EntityAtSlot { slot } => {
            format!("Which entity occupies 0-indexed slot {slot} after all phases complete?")
        }
        ReductionQuery::SlotOfEntity { entity } => format!(
            "Which 0-indexed slot/rank (starting at 0) is occupied by {}?",
            resolve_entity_ident(entities, *entity)
        ),
        ReductionQuery::FullOrderSequence => {
            "What is the complete ordered sequence of entities from index 0 onward?".to_owned()
        }
        ReductionQuery::EntityAtRank { zero_based_rank } => format!(
            "Which entity stands at 0-based rank {zero_based_rank} (where rank 0 is first)?"
        ),
        ReductionQuery::EarliestFeasibleWindow => {
            "Identify the uniquely determined feasible window [start, end] satisfying all horizon, permitted, blocked, and duration rules.".to_owned()
        }
        ReductionQuery::FeasibleWindowCount => {
            "How many distinct integer-aligned feasible windows satisfy all horizon, permitted, blocked, and duration constraints?".to_owned()
        }
        ReductionQuery::ReturnedToOrigin => {
            "Does the rover finish at its exact starting coordinates (`true` or `false`)?".to_owned()
        }
        ReductionQuery::FinalCoord2D => {
            "What is the rover's final `(x, y, Heading)` state after all movement phases?".to_owned()
        }
        ReductionQuery::FinalResidue => {
            "What is the final non-negative dial residue after all shifts?".to_owned()
        }
        ReductionQuery::AtomTruth { atom } => {
            format!("What is the truth value (`true` or `false`) of proposition P{}?", atom.0)
        }
        ReductionQuery::EvaluateNode { target } => {
            format!("What is the exact evaluated value of ledger entry [N{}] in its base register unit?", target.0)
        }
        ReductionQuery::SelectOpenEntity { kind } => match kind {
            OpenReasoningKind::ContextualTradeoff => {
                "Which candidate best fits the stated contextual priority tradeoff?".to_owned()
            }
            OpenReasoningKind::DefeasibleException => {
                "Which candidate applies once the SOP exception rule is evaluated?".to_owned()
            }
            OpenReasoningKind::RelationalAnalogy => {
                "Which candidate completes the valid relational analogy?".to_owned()
            }
        },
    };

    if let Some(proj) = indirect {
        format!(
            "{raw_q} Then map that intermediate result through the `{}` Lookup Table above and report the mapped `{}` token.",
            proj.target_attribute.slug(),
            proj.target_attribute.slug()
        )
    } else {
        raw_q
    }
}

fn append_skin_options(
    prompt: &mut String,
    skin: SurfaceSkin,
    options: &[ChoiceOption],
    entities: &[EntityAtom],
    option_spans: &mut Vec<RenderedOptionSpan>,
) {
    match skin {
        SurfaceSkin::McParenOptions => {
            for (idx, opt) in options.iter().enumerate() {
                if idx > 0 {
                    prompt.push('\n');
                }
                let tok = option_text(opt, entities);
                let start = prompt.len();
                prompt.push_str(&format!("({}) {tok}", opt.label.as_char()));
                let end = prompt.len();
                option_spans.push(RenderedOptionSpan {
                    label: opt.label,
                    span: ByteSpan { start, end },
                });
            }
        }
        SurfaceSkin::McDotOptions => {
            for (idx, opt) in options.iter().enumerate() {
                if idx > 0 {
                    prompt.push('\n');
                }
                let tok = option_text(opt, entities);
                let start = prompt.len();
                prompt.push_str(&format!("{}. {tok}", opt.label.as_char()));
                let end = prompt.len();
                option_spans.push(RenderedOptionSpan {
                    label: opt.label,
                    span: ByteSpan { start, end },
                });
            }
        }
        SurfaceSkin::AsciiTableWithOptions => {
            prompt.push_str("+--------+--------------------------+\n");
            prompt.push_str("| Choice | Candidate Value          |\n");
            prompt.push_str("+--------+--------------------------+\n");
            for opt in options {
                let tok = option_text(opt, entities);
                let start = prompt.len();
                prompt.push_str(&format!("| ({})    | {tok} |", opt.label.as_char()));
                let end = prompt.len();
                prompt.push('\n');
                option_spans.push(RenderedOptionSpan {
                    label: opt.label,
                    span: ByteSpan { start, end },
                });
            }
            prompt.push_str("+--------+--------------------------+");
        }
        SurfaceSkin::StructuredLedgerWithOptions => {
            prompt.push_str("Candidate Ledger Entries:\n");
            for (idx, opt) in options.iter().enumerate() {
                if idx > 0 {
                    prompt.push('\n');
                }
                let tok = option_text(opt, entities);
                let start = prompt.len();
                prompt.push_str(&format!("[Option {}] => {tok}", opt.label.as_char()));
                let end = prompt.len();
                option_spans.push(RenderedOptionSpan {
                    label: opt.label,
                    span: ByteSpan { start, end },
                });
            }
        }
        SurfaceSkin::DirectValueFreeform => {}
    }
}

fn option_text(opt: &ChoiceOption, entities: &[EntityAtom]) -> String {
    opt.display_token
        .clone()
        .unwrap_or_else(|| opt.value.canonical_token(entities))
}

fn format_node_id_list(ids: &[DagNodeId]) -> String {
    ids.iter()
        .map(|id| format!("N{}", id.0))
        .collect::<Vec<_>>()
        .join(", ")
}

const fn skin_dossier_banner(skin: SurfaceSkin, pick: usize) -> &'static str {
    let slot = pick % 4;
    match skin {
        SurfaceSkin::McParenOptions => match slot {
            0 => "=== Field Dispatch Brief ===",
            1 => "=== Operational Review Packet ===",
            2 => "=== Station Reconciliation File ===",
            _ => "=== Situation Assessment Dossier ===",
        },
        SurfaceSkin::McDotOptions => match slot {
            0 => "=== Duty Chronicle Memorandum ===",
            1 => "=== Shift Handoff Record ===",
            2 => "=== Case Evaluation Digest ===",
            _ => "=== Field Observation Summary ===",
        },
        SurfaceSkin::AsciiTableWithOptions => match slot {
            0 => "=== Tabular Inspection Sheet ===",
            1 => "=== Cross-Reference Matrix Log ===",
            2 => "=== Bench Comparison Schedule ===",
            _ => "=== Structured Option Register ===",
        },
        SurfaceSkin::StructuredLedgerWithOptions => match slot {
            0 => "=== Indexed Entry Ledger ===",
            1 => "=== Audit Verification Folio ===",
            2 => "=== Station Entry Manifest ===",
            _ => "=== Consolidated Record Sheet ===",
        },
        SurfaceSkin::DirectValueFreeform => match slot {
            0 => "=== Direct Determination Worksheet ===",
            1 => "=== Field Log Entry ===",
            2 => "=== Bench Calculation Note ===",
            _ => "=== Recorded Observation Sheet ===",
        },
    }
}

const fn turn_phrase(turn: TurnStep) -> &'static str {
    match turn {
        TurnStep::KeepHeading => "hold current heading unchanged",
        TurnStep::TurnLeft90 => "rotate 90 degrees counterclockwise (left)",
        TurnStep::TurnRight90 => "rotate 90 degrees clockwise (right)",
        TurnStep::TurnAround180 => "reverse heading by 180 degrees",
    }
}

const fn predicate_phrase(pred: PropPredicateTag) -> &'static str {
    match pred {
        PropPredicateTag::TruthTeller => "verified truth-teller",
        PropPredicateTag::ScheduledActive => "scheduled on active duty",
        PropPredicateTag::CertifiedMember => "certified guild member",
        PropPredicateTag::ClearanceHolder => "level-cleared holder",
        PropPredicateTag::SignalHigh => "high-signal state",
    }
}

const fn axis_phrase(axis: QualitativeAxis) -> &'static str {
    match axis {
        QualitativeAxis::Portability => "field portability",
        QualitativeAxis::Durability => "structural durability",
        QualitativeAxis::ThermalMargin => "thermal headroom",
        QualitativeAxis::AcousticIsolation => "acoustic damping",
        QualitativeAxis::MaintenanceSimplicity => "ease of field maintenance",
        QualitativeAxis::ArchivalLongevity => "long-term archival stability",
    }
}

const fn relation_phrase(rel: AnalogicalRelationKind) -> &'static str {
    match rel {
        AnalogicalRelationKind::ComponentToWhole => "part-to-assembly membership",
        AnalogicalRelationKind::InstrumentToMeasurement => {
            "instrument-to-measured-quantity pairing"
        }
        AnalogicalRelationKind::PrecursorToOutcome => "precursor-to-downstream-outcome linkage",
        AnalogicalRelationKind::MediumToSignal => "carrier-medium-to-transmitted-signal pairing",
    }
}

const fn attr_label(attr: AttributeTag) -> &'static str {
    match attr {
        AttributeTag::Count => "item count",
        AttributeTag::Duration => "duration",
        AttributeTag::Mass => "mass",
        AttributeTag::Distance => "distance",
        AttributeTag::Cost => "cost",
        AttributeTag::Rate => "rate",
        AttributeTag::Capacity => "capacity",
        AttributeTag::Rank => "rank",
        AttributeTag::CodeTag => "code_tag",
        AttributeTag::RegionCode => "region_code",
        AttributeTag::StatusTier => "status_tier",
        AttributeTag::SlotNumber => "slot_number",
    }
}

const fn truth_word(b: bool) -> &'static str {
    if b {
        "true"
    } else {
        "false"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::category::IndependentAuthorRenderer;
    use portia_worlds_extra::category::{
        generate_reduction_twin_pair, generate_reduction_world,
        synthesize_reference_reduction_observation, CategoryDomainKind, CategoryGrader,
        CategoryPartition, CategoryWorldSpec, LatentRootId, OptionLabel, ReductionAlgebra,
        ReductionTwinRecipe, StandardCategoryGrader, ToolCreditPolicy, TypedStageLink,
        WorldRenderer,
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
        assert!(IndependentAuthorRenderer::ensure_non_fit_partition(
            CategoryPartition::CalibrationFit
        )
        .is_err());
        assert!(IndependentAuthorRenderer::ensure_non_fit_partition(
            CategoryPartition::InternalFresh
        )
        .is_ok());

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
}
