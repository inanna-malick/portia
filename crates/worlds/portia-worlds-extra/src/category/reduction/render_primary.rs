//! `W4A` private fit/dev surface renderer for Category-II `ReductionWorldSpec`.
//!
//! Strictly `pub(crate)` behind [`WorldRenderer`] so `W4B` authors an uncontaminated fresh
//! renderer over `category_semantic_contract.md`.

use super::dag::{PremiseDag, PremiseNode, PremiseRule, ReductionQuery};
use super::{ArithOp, OpenReasoningKind, ReductionWorldSpec, ShotRegime, SurfaceSkin};
use crate::category::discourse::render_primary::W4A_PRIMARY_RENDERER_ID;
use crate::category::tape::{ChoiceTape, ShrinkStage};
use crate::category::world::{
    ByteSpan, ChoiceOption, EntityAtom, EntityId, PropAtomId, RenderedOptionSpan, RenderedPrompt,
    TurnStep,
};

pub(crate) fn render_reduction_primary(
    spec: &ReductionWorldSpec,
    tape: &mut ChoiceTape,
) -> RenderedPrompt {
    let _lead_variant = tape.choose_index(ShrinkStage::Leaf, "render/reduction_lead", 2);
    let mut out = String::with_capacity(768);

    if matches!(spec.shot_regime, ShotRegime::FewShot { count } if count > 0)
        && !spec.few_shot_exemplars.is_empty()
    {
        for (idx, ex) in spec.few_shot_exemplars.iter().enumerate() {
            out.push_str(&format!("Example {}:\n", idx + 1));
            out.push_str(&render_single_instance(
                spec.skin,
                &ex.entities,
                &ex.premise_dag,
                None,
                &ex.options,
                &mut Vec::new(),
                0,
            ));
            if let super::Certificate::Unique { value } = &ex.certificate {
                out.push_str(&format!(
                    "\nSolution: {}\n\n",
                    value.canonical_token(&ex.entities)
                ));
            } else {
                out.push_str("\nSolution: undetermined\n\n");
            }
        }
    }

    if let Some(stage1) = &spec.upstream_stage {
        out.push_str("Stage-1 upstream context:\n");
        let mut dummy_spans = Vec::new();
        out.push_str(&render_single_instance(
            stage1.upstream_spec.skin,
            &stage1.upstream_spec.entities,
            &stage1.upstream_spec.premise_dag,
            stage1.upstream_spec.indirect_projection.as_ref(),
            &[],
            &mut dummy_spans,
            0,
        ));
        out.push_str("\n\n");
        out.push_str(&super::describe_stage_injection_target(
            spec,
            stage1.injected_leaf_node,
        ));
        out.push_str("\n\nStage-2 problem:\n");
    }

    let focal_start = out.len();
    let mut option_spans = Vec::new();
    let base_offset = out.len();
    let instance_txt = render_single_instance(
        spec.skin,
        &spec.entities,
        &spec.premise_dag,
        spec.indirect_projection.as_ref(),
        &spec.options,
        &mut option_spans,
        base_offset,
    );
    out.push_str(&instance_txt);
    let focal_end = out.len();

    RenderedPrompt {
        renderer_id: W4A_PRIMARY_RENDERER_ID.to_owned(),
        spec_id: spec.spec_id.clone(),
        root_id: spec.root_id.clone(),
        user_prompt: out,
        focal_span: Some(ByteSpan {
            start: focal_start,
            end: focal_end,
        }),
        option_spans,
    }
}

fn render_single_instance(
    skin: SurfaceSkin,
    entities: &[EntityAtom],
    dag: &PremiseDag,
    indirect: Option<&crate::category::morphism::IndirectAttributeProjection>,
    options: &[ChoiceOption],
    option_spans: &mut Vec<RenderedOptionSpan>,
    base_offset: usize,
) -> String {
    let mut buf = String::with_capacity(512);
    let ordered_nodes = dag.nodes_in_presentation_order();

    match skin {
        SurfaceSkin::AsciiTableWithOptions => {
            buf.push_str("| step_key | premise |\n| --- | --- |\n");
            for node in &ordered_nodes {
                buf.push_str(&format!(
                    "| {} | [N{}] {} |\n",
                    node.presentation_order_key,
                    node.id.0,
                    describe_premise_node(node, entities)
                ));
            }
            for dist in &dag.distractors {
                buf.push_str(&format!(
                    "| aux | {}.{} = {} |\n",
                    dist.entity.surface_ident,
                    dist.attribute.slug(),
                    dist.value.canonical_token(entities)
                ));
            }
        }
        SurfaceSkin::StructuredLedgerWithOptions => {
            buf.push_str("Premise ledger:\n");
            for node in &ordered_nodes {
                buf.push_str(&format!(
                    "- [t={}] [N{}] {}\n",
                    node.presentation_order_key,
                    node.id.0,
                    describe_premise_node(node, entities)
                ));
            }
            for dist in &dag.distractors {
                buf.push_str(&format!(
                    "- [note] {}.{} = {}\n",
                    dist.entity.surface_ident,
                    dist.attribute.slug(),
                    dist.value.canonical_token(entities)
                ));
            }
        }
        _ => {
            for node in &ordered_nodes {
                buf.push_str(&format!(
                    "[N{}] {}. ",
                    node.id.0,
                    describe_premise_node(node, entities)
                ));
            }
            for dist in &dag.distractors {
                buf.push_str(&format!(
                    "Background note: {} has {} {}. ",
                    dist.entity.surface_ident,
                    dist.attribute.slug(),
                    dist.value.canonical_token(entities)
                ));
            }
            buf.push('\n');
        }
    }

    if let Some(proj) = indirect {
        buf.push_str(&format!(
            "Attribute lookup table ({}):\n",
            proj.target_attribute.slug()
        ));
        for (k, v) in &proj.table {
            buf.push_str(&format!(
                "  {} -> {}\n",
                k.canonical_token(entities),
                v.canonical_token(entities)
            ));
        }
    }

    buf.push_str(&describe_query(&dag.query, indirect, entities));

    if !options.is_empty() && skin.has_options() {
        buf.push_str("\nOptions:\n");
        for (i, opt) in options.iter().enumerate() {
            if i > 0 {
                buf.push('\n');
            }
            let start = base_offset + buf.len();
            let val_txt = opt
                .display_token
                .clone()
                .unwrap_or_else(|| opt.value.canonical_token(entities));
            match skin {
                SurfaceSkin::McDotOptions => {
                    buf.push_str(&format!("{}. {}", opt.label.as_char(), val_txt));
                }
                _ => {
                    buf.push_str(&format!("({}) {}", opt.label.as_char(), val_txt));
                }
            }
            let end = base_offset + buf.len();
            option_spans.push(RenderedOptionSpan {
                label: opt.label,
                span: ByteSpan { start, end },
            });
        }
    }

    buf
}

fn entity_name(entities: &[EntityAtom], id: EntityId) -> String {
    entities
        .iter()
        .find(|e| e.id == id)
        .map_or_else(|| format!("entity_{}", id.0), |e| e.surface_ident.clone())
}

fn atom_label(atom: PropAtomId) -> String {
    format!("P{}", atom.0)
}

fn describe_premise_node(node: &PremiseNode, entities: &[EntityAtom]) -> String {
    match &node.rule {
        PremiseRule::PermInitialOrder { slot_entities } => {
            let names: Vec<String> = slot_entities
                .iter()
                .enumerate()
                .map(|(i, eid)| format!("slot {i}={}", entity_name(entities, *eid)))
                .collect();
            format!("Initial arrangement (step {}): {}", node.logical_step, names.join(", "))
        }
        PremiseRule::PermSwapSlots { slot_a, slot_b } => {
            format!(
                "At step {}, swap the items in slot {slot_a} and slot {slot_b}",
                node.logical_step
            )
        }
        PremiseRule::PermSwapEntities { entity_a, entity_b } => {
            format!(
                "At step {}, {} and {} trade positions",
                node.logical_step,
                entity_name(entities, *entity_a),
                entity_name(entities, *entity_b)
            )
        }
        PremiseRule::PermRotateSpan {
            slot_lo,
            slot_hi,
            steps_right,
        } => {
            format!(
                "At step {}, rotate slots {slot_lo}..={slot_hi} right by {steps_right}",
                node.logical_step
            )
        }
        PremiseRule::PermFixSlot { slot, entity } => {
            format!(
                "Constraint: final slot {slot} must hold {}",
                entity_name(entities, *entity)
            )
        }
        PremiseRule::OrderStrictPrecedes { before, after } => {
            format!(
                "{} ranks strictly ahead of {}",
                entity_name(entities, *before),
                entity_name(entities, *after)
            )
        }
        PremiseRule::OrderImmediateNeighbor { before, after } => {
            format!(
                "{} is immediately followed by {}",
                entity_name(entities, *before),
                entity_name(entities, *after)
            )
        }
        PremiseRule::OrderFixRank {
            zero_based_rank,
            entity,
        } => {
            format!(
                "{} occupies exact 0-based rank {zero_based_rank}",
                entity_name(entities, *entity)
            )
        }
        PremiseRule::IntervalUniverse {
            min_tick,
            max_tick,
            unit,
        } => {
            format!(
                "Schedule horizon spans [{min_tick}, {max_tick}] {}",
                unit.symbol()
            )
        }
        PremiseRule::IntervalPermittedWindow {
            entity,
            start_tick,
            end_tick,
        } => {
            format!(
                "{} is available only within [{start_tick}, {end_tick}]",
                entity_name(entities, *entity)
            )
        }
        PremiseRule::IntervalBlockedWindow {
            entity,
            start_tick,
            end_tick,
        } => {
            format!(
                "{} is busy during [{start_tick}, {end_tick}]",
                entity_name(entities, *entity)
            )
        }
        PremiseRule::IntervalDuration { required_ticks } => {
            format!("Required contiguous window length is {required_ticks}")
        }
        PremiseRule::GroupOrigin2D { x, y, heading } => {
            format!("Start at ({x}, {y}) facing {heading:?}")
        }
        PremiseRule::GroupMove2D { turn, steps } => {
            let t = match turn {
                TurnStep::KeepHeading => "keep heading",
                TurnStep::TurnLeft90 => "turn left 90 deg",
                TurnStep::TurnRight90 => "turn right 90 deg",
                TurnStep::TurnAround180 => "turn around 180 deg",
            };
            format!("Step {}: {t} and advance {steps}", node.logical_step)
        }
        PremiseRule::GroupOriginMod { modulus, residue } => {
            format!("Dial has {modulus} positions starting at {residue}")
        }
        PremiseRule::GroupShiftMod { delta } => {
            format!("Step {}: shift dial by {delta}", node.logical_step)
        }
        PremiseRule::HornAtomBinding {
            atom,
            entity,
            predicate,
        } => {
            format!(
                "{} denotes ({} is {})",
                atom_label(*atom),
                entity_name(entities, *entity),
                predicate.slug()
            )
        }
        PremiseRule::HornUnitFact { atom, truth } => {
            format!("{} is {truth}", atom_label(*atom))
        }
        PremiseRule::HornImplication {
            antecedents,
            consequent,
        } => {
            let ants: Vec<String> = antecedents
                .iter()
                .map(|(a, pol)| format!("{}={pol}", atom_label(*a)))
                .collect();
            format!(
                "If ({}) then {}={}",
                ants.join(" and "),
                atom_label(consequent.0),
                consequent.1
            )
        }
        PremiseRule::HornBiconditional {
            left,
            right,
            same_truth,
        } => {
            if *same_truth {
                format!("{} has the same truth value as {}", atom_label(*left), atom_label(*right))
            } else {
                format!("{} has the opposite truth value to {}", atom_label(*left), atom_label(*right))
            }
        }
        PremiseRule::RationalLeaf {
            entity,
            attribute,
            value,
            notation,
            unit,
        } => {
            format!(
                "n{} ({}.{}) = {} {}",
                node.id.0,
                entity_name(entities, *entity),
                attribute.slug(),
                value.format_with_notation(*notation),
                unit.symbol()
            )
            .trim_end()
            .to_owned()
        }
        PremiseRule::RationalBinaryOp {
            op,
            left,
            right,
            attribute,
            ..
        } => {
            let sym = match op {
                ArithOp::Add => "+",
                ArithOp::Sub => "-",
                ArithOp::Mul => "*",
                ArithOp::Div => "/",
            };
            format!(
                "n{} ({}) = n{} {sym} n{}",
                node.id.0,
                attribute.slug(),
                left.0,
                right.0
            )
        }
        PremiseRule::RationalConstraintEq { left, right } => {
            format!("Check constraint: n{} == n{}", left.0, right.0)
        }
        PremiseRule::OpenProfile {
            entity,
            strong_axis,
            weak_axis,
        } => {
            format!(
                "{} excels at {} while trading off {}",
                entity_name(entities, *entity),
                strong_axis.slug(),
                weak_axis.slug()
            )
        }
        PremiseRule::OpenContextPriority { prioritized_axis } => {
            format!(
                "Field context prioritizes {} above competing considerations",
                prioritized_axis.slug()
            )
        }
        PremiseRule::OpenExceptionClause {
            baseline_entity,
            override_entity,
            trigger_axis,
            triggered,
        } => {
            format!(
                "Normally {} is preferred, except when {} threshold holds (currently {triggered}), in which case {} applies",
                entity_name(entities, *baseline_entity),
                trigger_axis.slug(),
                entity_name(entities, *override_entity)
            )
        }
        PremiseRule::OpenAnalogyPair {
            source_left,
            source_right,
            candidate_left,
            candidate_right,
            relation,
            holds,
        } => {
            format!(
                "Relation {} links ({} : {}) and {} for ({} : {})",
                relation.slug(),
                entity_name(entities, *source_left),
                entity_name(entities, *source_right),
                if *holds { "holds" } else { "fails" },
                entity_name(entities, *candidate_left),
                entity_name(entities, *candidate_right)
            )
        }
        PremiseRule::IrrelevantDistractor { fact } => {
            format!(
                "Side note: {}.{} = {}",
                fact.entity.surface_ident,
                fact.attribute.slug(),
                fact.value.canonical_token(entities)
            )
        }
    }
}

fn describe_query(
    query: &ReductionQuery,
    indirect: Option<&crate::category::morphism::IndirectAttributeProjection>,
    entities: &[EntityAtom],
) -> String {
    let base = match query {
        ReductionQuery::EntityAtSlot { slot } => {
            format!("Question: which entity occupies slot {slot} at the end (or report if inconsistent/underdetermined)?")
        }
        ReductionQuery::SlotOfEntity { entity } => {
            format!(
                "Question: what 0-based position holds {} (or report if inconsistent/underdetermined)?",
                entity_name(entities, *entity)
            )
        }
        ReductionQuery::FullOrderSequence => {
            "Question: give the complete ordered sequence (or report if inconsistent/underdetermined).".to_owned()
        }
        ReductionQuery::EntityAtRank { zero_based_rank } => {
            format!(
                "Question: which entity stands at 0-based rank {zero_based_rank} (or report if inconsistent/underdetermined)?"
            )
        }
        ReductionQuery::EarliestFeasibleWindow => {
            "Question: determine the unique valid schedule window (or report if inconsistent/underdetermined).".to_owned()
        }
        ReductionQuery::FeasibleWindowCount => {
            "Question: how many feasible start windows exist?".to_owned()
        }
        ReductionQuery::ReturnedToOrigin => {
            "Question: does the walk return to its starting coordinates (true/false)?".to_owned()
        }
        ReductionQuery::FinalCoord2D => {
            "Question: what is the final (x, y, heading) state?".to_owned()
        }
        ReductionQuery::FinalResidue => {
            "Question: what is the final modular position?".to_owned()
        }
        ReductionQuery::AtomTruth { atom } => {
            format!(
                "Question: what is the truth value of {} (or report if inconsistent/underdetermined)?",
                atom_label(*atom)
            )
        }
        ReductionQuery::EvaluateNode { target } => {
            format!(
                "Question: evaluate the exact value of n{} (or report if inconsistent/underdetermined).",
                target.0
            )
        }
        ReductionQuery::SelectOpenEntity { kind } => match kind {
            OpenReasoningKind::ContextualTradeoff => {
                "Question: which option best fits the stated contextual priority?".to_owned()
            }
            OpenReasoningKind::DefeasibleException => {
                "Question: which entity applies under the stated exception status?".to_owned()
            }
            OpenReasoningKind::RelationalAnalogy => {
                "Question: which candidate completes the valid relational analogy?".to_owned()
            }
        },
    };
    if let Some(proj) = indirect {
        format!(
            "{base} Report the corresponding {} from the lookup table.",
            proj.target_attribute.slug()
        )
    } else {
        base
    }
}
