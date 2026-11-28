use super::*;

/// Order premises strictly by `presentation_order_key` (`nodes_in_presentation_order()`) and weave
/// certified outside-cone `distractors` without perturbing presentation order.
pub(super) fn order_and_weave_premises(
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
        } => {
            let s_fmt = format_tick_with_unit(*start_tick, interval_unit, false);
            let e_fmt = format_tick_with_unit(*end_tick, interval_unit, false);
            format!(
                "Blackout held by {} forbids any overlap with [{s_fmt}, {e_fmt}] (the chosen window must end at or before {s_fmt}, or start at or after {e_fmt}).",
                resolve_entity_ident(entities, *entity),
            )
        }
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
