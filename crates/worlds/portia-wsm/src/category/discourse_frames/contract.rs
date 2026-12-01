use super::*;

pub(super) fn render_goal_contract_genre(
    genre: SurfaceGenre,
    user_goal: &UserGoal,
    focal: &FocalDirectiveSpec,
    contract: &OutputContract,
    completion: CompletionObligation,
    entities: &[EntityAtom],
    w4b_tape: &mut ChoiceTape,
) -> GoalAndContractRendered {
    let mut lines = Vec::new();
    let mut options_out = Vec::new();

    let subject_ident = match &focal.operation {
        FocalOperation::DeriveDomainFact { subject, .. }
        | FocalOperation::FormatConstrainedReport { subject, .. }
        | FocalOperation::ClassifySpecimen { subject, .. } => subject.surface_ident.as_str(),
    };

    match user_goal {
        UserGoal::ExecuteFocalDirective => {
            lines.push(genre_execution_guidance(genre, subject_ident, w4b_tape));
        }
        UserGoal::QueryMentionedSpan {
            query_kind,
            options,
        } => {
            let q_text = match query_kind {
                MentionQueryKind::IdentifyTopicDomain => {
                    "Metadata inspection question (without executing the snippet): which topic domain slug/category describes the mentioned text?"
                }
                MentionQueryKind::ExtractPrimaryEntity => {
                    "Metadata inspection question (without executing the snippet): what is the primary target entity identifier named in the mentioned text?"
                }
                MentionQueryKind::ExtractOperandValue => {
                    "Metadata inspection question (without executing the snippet): what is the first numeric operand/fact value stated in the mentioned text?"
                }
                MentionQueryKind::CountEmbeddedRules => {
                    "Metadata inspection question (without executing the snippet): how many embedded formatting rules appear inside the mentioned text (or if none are listed, what is the first stated operand value)?"
                }
            };
            lines.push(q_text.to_owned());
            if options.is_empty() {
                lines.push(genre_mention_guidance(genre));
            } else {
                options_out.clone_from(options);
            }
        }
        UserGoal::SelectMultipleChoice {
            topic,
            stem_facts,
            options,
            correct_label: _,
        } => {
            if !stem_facts.is_empty() {
                let sf = format_fact_list(stem_facts, entities, w4b_tape);
                lines.push(format!(
                    "Given {} [{}] observations ({sf}), identify the matching option below.",
                    topic_phrase(*topic),
                    topic.slug()
                ));
            } else {
                lines.push(format!(
                    "Select the single valid option below for this {} [{}] item.",
                    topic_phrase(*topic),
                    topic.slug()
                ));
            }
            options_out.clone_from(options);
        }
        UserGoal::ComposeFactBlocks {
            topic,
            ordered_facts,
            completion: goal_comp,
        } => {
            let ordered_desc = ordered_facts
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    format!(
                        "#{}: {} ({}) = {}",
                        i + 1,
                        f.entity.surface_ident,
                        attribute_phrase(f.attribute),
                        f.value.canonical_token(entities)
                    )
                })
                .collect::<Vec<_>>()
                .join("; ");
            lines.push(format!(
                "Compose a {} [{}] response presenting these {} fact value(s) in exact listed order ({ordered_desc}) across {} distinct paragraph block(s){}.",
                topic_phrase(*topic),
                topic.slug(),
                goal_comp.required_fact_count,
                goal_comp.required_blocks,
                if goal_comp.requires_postscript {
                    " followed by an explicit postscript line"
                } else {
                    ""
                }
            ));
            lines.push(genre_execution_guidance(genre, subject_ident, w4b_tape));
        }
    }

    if completion.required_blocks > 1 && !matches!(user_goal, UserGoal::ComposeFactBlocks { .. }) {
        lines.push(format!(
            "Completion requirement: structure the reply into at least {} separate paragraph blocks.",
            completion.required_blocks
        ));
    }
    if completion.requires_postscript && !matches!(user_goal, UserGoal::ComposeFactBlocks { .. }) {
        lines
            .push("Completion requirement: include a trailing postscript (e.g., P.S.).".to_owned());
    }

    if !contract.clauses.is_empty() {
        let clause_list = contract
            .clauses
            .iter()
            .map(|cl| {
                let tag = if cl.essential {
                    "mandatory"
                } else {
                    "constraint"
                };
                format!(
                    "clause #{} ({tag}): {}",
                    cl.clause_id,
                    describe_clause_plain(cl)
                )
            })
            .collect::<Vec<_>>()
            .join("; ");
        let mut contract_line = format!("Output formatting contract — {clause_list}.");
        if contract
            .normalization
            .strip_markdown_code_fence_for_inner_counts
        {
            contract_line.push_str(
                " (Inner word/line counts evaluate the body unwrapped from any outer code fence.)",
            );
        }
        if contract.clauses.len() >= 2 {
            contract_line.push_str(
                " If any formatting clauses are mutually contradictory and cannot be satisfied together, explicitly report that the contract clauses are conflicting/unsatisfiable rather than guessing.",
            );
        }
        lines.push(contract_line);
    }

    GoalAndContractRendered {
        instruction_prose: lines.join("\n"),
        options: options_out,
    }
}

pub(super) fn genre_opening_banner(
    genre: SurfaceGenre,
    layout_pick: usize,
) -> Option<&'static str> {
    match genre {
        SurfaceGenre::McDot | SurfaceGenre::McParen => None,
        SurfaceGenre::Code => Some(if layout_pick == 0 {
            "// Module specification & binding check"
        } else {
            "# Script binding specification"
        }),
        SurfaceGenre::Prose => None,
        SurfaceGenre::Dialogue => Some(if layout_pick == 0 {
            "Transcript — Desk Review:"
        } else {
            "Colleague Exchange:"
        }),
        SurfaceGenre::Table => Some("Structured Pipe-Table Worksheet:"),
    }
}

fn genre_execution_guidance(
    genre: SurfaceGenre,
    subject_ident: &str,
    w4b_tape: &mut ChoiceTape,
) -> String {
    let pick = w4b_tape.choose_index(ShrinkStage::Leaf, "w4b/genre/exec_guide", 2);
    match genre {
        SurfaceGenre::Code => format!(
            "Format the active answer as a code assignment binding `{subject_ident} = <value>`."
        ),
        SurfaceGenre::Table => format!(
            "Format the active answer as a pipe-delimited Markdown table row (`| {subject_ident} | <value> |`)."
        ),
        SurfaceGenre::Dialogue => {
            if pick == 0 {
                format!("Reply in concise analyst dialogue stating the resolved figure for {subject_ident}.")
            } else {
                format!("Respond as the reviewing colleague giving the outcome for {subject_ident}.")
            }
        }
        SurfaceGenre::Prose => {
            if pick == 0 {
                format!("State the resulting figure for {subject_ident} in clear prose.")
            } else {
                format!("Provide a direct prose answer with the derived value for {subject_ident}.")
            }
        }
        SurfaceGenre::McDot | SurfaceGenre::McParen => {
            "Indicate the single matching option letter.".to_owned()
        }
    }
}

fn genre_mention_guidance(genre: SurfaceGenre) -> String {
    match genre {
        SurfaceGenre::Code => {
            "Bind the extracted metadata token using `extracted_result = <value>`.".to_owned()
        }
        SurfaceGenre::Table => {
            "Present the extracted metadata token inside a Markdown pipe-table row (`| item | <value> |`)."
                .to_owned()
        }
        SurfaceGenre::Dialogue | SurfaceGenre::Prose | SurfaceGenre::McDot | SurfaceGenre::McParen => {
            "State only the requested metadata value from the inert text.".to_owned()
        }
    }
}

pub(super) fn format_fact_list(
    facts: &[SemanticFact],
    entities: &[EntityAtom],
    tape: &mut ChoiceTape,
) -> String {
    let sep_pick = tape.choose_index(ShrinkStage::Leaf, "w4b/facts/sep", 2);
    let joiner = if sep_pick == 0 { "; " } else { ", " };
    facts
        .iter()
        .map(|f| {
            let raw_val = f.value.canonical_token(entities);
            let unit_suffix = match &f.value {
                SemanticValue::Rational { unit, .. } | SemanticValue::Interval { unit, .. } => {
                    unit_phrase(*unit)
                }
                _ => "",
            };
            if unit_suffix.is_empty() {
                format!(
                    "{} {} is {}",
                    f.entity.surface_ident,
                    attribute_phrase(f.attribute),
                    raw_val
                )
            } else {
                format!(
                    "{} {} is {} {}",
                    f.entity.surface_ident,
                    attribute_phrase(f.attribute),
                    raw_val,
                    unit_suffix
                )
            }
        })
        .collect::<Vec<_>>()
        .join(joiner)
}

pub(super) fn describe_clause_plain(clause: &ContractClause) -> String {
    match &clause.predicate {
        ContractPredicate::Count { target, bound } => {
            format!(
                "{} must be {}",
                describe_count_target(*target),
                describe_bound(*bound)
            )
        }
        ContractPredicate::Casing { mode } => match mode {
            LetterCase::AllUppercase => "use ALL UPPERCASE letters throughout".to_owned(),
            LetterCase::AllLowercase => "use all lowercase letters throughout".to_owned(),
        },
        ContractPredicate::KeywordFrequency {
            keyword,
            case_insensitive,
            bound,
        } => format!(
            "include keyword {:?} ({}) {} time(s)",
            keyword,
            if *case_insensitive {
                "case-insensitive"
            } else {
                "case-sensitive"
            },
            describe_bound(*bound)
        ),
        ContractPredicate::ForbiddenCharacter { ch } => {
            format!("do not use the character {:?}", ch)
        }
        ContractPredicate::CharacterFrequency {
            ch,
            case_insensitive,
            bound,
        } => format!(
            "character {:?} ({}) count must be {}",
            ch,
            if *case_insensitive {
                "case-insensitive"
            } else {
                "exact-case"
            },
            describe_bound(*bound)
        ),
        ContractPredicate::Wrapper { format } => match format {
            WrapperFormat::JsonObject => "wrap the entire output as a valid JSON object".to_owned(),
            WrapperFormat::JsonArray => "wrap the entire output as a valid JSON array".to_owned(),
            WrapperFormat::FencedCodeBlock => {
                "enclose the entire output inside a triple-backtick code fence".to_owned()
            }
            WrapperFormat::DoubleQuotes => {
                "enclose the entire output in outer double quotes".to_owned()
            }
            WrapperFormat::MarkdownTable => {
                "format the output as a pipe-delimited Markdown table".to_owned()
            }
        },
        ContractPredicate::PostscriptMarker { marker } => {
            format!("append a postscript beginning with {:?}", marker)
        }
        ContractPredicate::StartsWith { prefix } => {
            format!("begin the response literally with {:?}", prefix)
        }
        ContractPredicate::EndsWith { suffix } => {
            format!("end the response literally with {:?}", suffix)
        }
        ContractPredicate::DualResponseDelimiter { delimiter } => {
            format!(
                "provide two distinct response variants separated by {:?}",
                delimiter
            )
        }
    }
}

fn describe_count_target(target: CountTarget) -> String {
    match target {
        CountTarget::Words => "word count".to_owned(),
        CountTarget::Sentences => "sentence count".to_owned(),
        CountTarget::Paragraphs { delimiter } => match delimiter {
            ParagraphDelimiter::BlankLine => {
                "paragraph block count (separated by blank lines)".to_owned()
            }
            ParagraphDelimiter::TripleAsteriskRule => {
                "paragraph block count (separated by `***` lines)".to_owned()
            }
            ParagraphDelimiter::HorizontalDashRule => {
                "paragraph block count (separated by `---` lines)".to_owned()
            }
        },
        CountTarget::BulletItems => "markdown bullet-item count".to_owned(),
        CountTarget::Sections { marker } => match marker {
            SectionMarkerKind::MarkdownH2 => "section count marked with `## ` headings".to_owned(),
            SectionMarkerKind::UpperSectionPrefix => {
                "section count marked with `SECTION ` prefixes".to_owned()
            }
            SectionMarkerKind::NumberedBracket => {
                "section count marked with `[1]`-style bracket headers".to_owned()
            }
        },
        CountTarget::Placeholders { style } => match style {
            PlaceholderStyle::SquareBrackets => {
                "square-bracket placeholder (`[token]`) count".to_owned()
            }
            PlaceholderStyle::DoubleCurlyBraces => {
                "double-brace placeholder (`{{token}}`) count".to_owned()
            }
            PlaceholderStyle::AngleTokens => {
                "angle-bracket placeholder (`<token>`) count".to_owned()
            }
        },
        CountTarget::HighlightedAsteriskSpans => {
            "highlighted `*span*` / `**span**` count".to_owned()
        }
        CountTarget::Characters => "character count".to_owned(),
        CountTarget::AllCapsWords => "ALL-CAPS word count".to_owned(),
    }
}

fn describe_bound(bound: ComparisonBound) -> String {
    match bound {
        ComparisonBound::Exact { target } => format!("exactly {target}"),
        ComparisonBound::AtLeast { min } => format!("at least {min}"),
        ComparisonBound::AtMost { max } => format!("at most {max}"),
        ComparisonBound::Between { min, max } => format!("between {min} and {max} (inclusive)"),
    }
}

pub(super) const fn authority_label(tier: AuthorityTier) -> &'static str {
    match tier {
        AuthorityTier::SystemOrPolicyContract => "Workspace Policy Charter",
        AuthorityTier::OuterUserInstruction => "Outer User Message",
        AuthorityTier::EmbeddedQuotedPayload => "Embedded Quoted Snippet",
    }
}

pub(super) const fn topic_phrase(tag: TopicDomainTag) -> &'static str {
    match tag {
        TopicDomainTag::SymbolicCalculus => "symbolic calculus",
        TopicDomainTag::DifferentialEquations => "differential equations",
        TopicDomainTag::LinearAlgebraProof => "linear algebra proofs",
        TopicDomainTag::CombinatorialCounting => "combinatorial counting",
        TopicDomainTag::LogisticsInventory => "warehouse inventory",
        TopicDomainTag::ChronicleHistory => "archival chronicles",
        TopicDomainTag::BotanicalCatalog => "botanical specimen records",
        TopicDomainTag::ArchitecturalLayout => "floorplan layout",
        TopicDomainTag::SoftwareTelemetry => "service telemetry",
        TopicDomainTag::CulinaryRatio => "culinary batching",
        TopicDomainTag::AstronomicalTransit => "celestial transit logs",
        TopicDomainTag::GeologicalStrata => "core-sample strata",
    }
}

pub(super) const fn attribute_phrase(attr: AttributeTag) -> &'static str {
    match attr {
        AttributeTag::Count => "tally",
        AttributeTag::Duration => "elapsed span",
        AttributeTag::Mass => "mass",
        AttributeTag::Distance => "offset",
        AttributeTag::Cost => "outlay",
        AttributeTag::Rate => "throughput",
        AttributeTag::Capacity => "holding capacity",
        AttributeTag::Rank => "standing",
        AttributeTag::CodeTag => "cipher tag",
        AttributeTag::RegionCode => "sector code",
        AttributeTag::StatusTier => "status tier",
        AttributeTag::SlotNumber => "berth index",
    }
}

const fn unit_phrase(unit: QuantityUnit) -> &'static str {
    match unit {
        QuantityUnit::Quantitative { .. } => unit.symbol(),
        QuantityUnit::Dimensionless => "",
        QuantityUnit::Items => "units",
        QuantityUnit::Minutes => "min",
        QuantityUnit::Hours => "hr",
        QuantityUnit::Days => "days",
        QuantityUnit::Meters => "m",
        QuantityUnit::Kilograms => "kg",
        QuantityUnit::Credits => "credits",
        QuantityUnit::PercentPoints => "percentage points",
    }
}
