use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn render_query_options(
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

pub(super) fn describe_query(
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

pub(super) fn append_skin_options(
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

pub(super) fn format_node_id_list(ids: &[DagNodeId]) -> String {
    ids.iter()
        .map(|id| format!("N{}", id.0))
        .collect::<Vec<_>>()
        .join(", ")
}

pub(super) const fn skin_dossier_banner(skin: SurfaceSkin, pick: usize) -> &'static str {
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

pub(super) const fn turn_phrase(turn: TurnStep) -> &'static str {
    match turn {
        TurnStep::KeepHeading => "hold current heading unchanged",
        TurnStep::TurnLeft90 => "rotate 90 degrees counterclockwise (left)",
        TurnStep::TurnRight90 => "rotate 90 degrees clockwise (right)",
        TurnStep::TurnAround180 => "reverse heading by 180 degrees",
    }
}

pub(super) const fn predicate_phrase(pred: PropPredicateTag) -> &'static str {
    match pred {
        PropPredicateTag::TruthTeller => "verified truth-teller",
        PropPredicateTag::ScheduledActive => "scheduled on active duty",
        PropPredicateTag::CertifiedMember => "certified guild member",
        PropPredicateTag::ClearanceHolder => "level-cleared holder",
        PropPredicateTag::SignalHigh => "high-signal state",
    }
}

pub(super) const fn axis_phrase(axis: QualitativeAxis) -> &'static str {
    match axis {
        QualitativeAxis::Portability => "field portability",
        QualitativeAxis::Durability => "structural durability",
        QualitativeAxis::ThermalMargin => "thermal headroom",
        QualitativeAxis::AcousticIsolation => "acoustic damping",
        QualitativeAxis::MaintenanceSimplicity => "ease of field maintenance",
        QualitativeAxis::ArchivalLongevity => "long-term archival stability",
    }
}

pub(super) const fn relation_phrase(rel: AnalogicalRelationKind) -> &'static str {
    match rel {
        AnalogicalRelationKind::ComponentToWhole => "part-to-assembly membership",
        AnalogicalRelationKind::InstrumentToMeasurement => {
            "instrument-to-measured-quantity pairing"
        }
        AnalogicalRelationKind::PrecursorToOutcome => "precursor-to-downstream-outcome linkage",
        AnalogicalRelationKind::MediumToSignal => "carrier-medium-to-transmitted-signal pairing",
    }
}

pub(super) const fn attr_label(attr: AttributeTag) -> &'static str {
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

pub(super) const fn truth_word(b: bool) -> &'static str {
    if b {
        "true"
    } else {
        "false"
    }
}
