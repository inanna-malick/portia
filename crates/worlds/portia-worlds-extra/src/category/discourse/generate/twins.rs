//! Discourse twin recipes and paired-world construction.

use super::{build_discourse_world_for_axes, DiscourseTwinRecipe};
use crate::category::discourse::contract::{
    ComparisonBound, ContractClause, ContractPredicate, CountTarget, LetterCase,
    NormalizationPolicy, OutputContract, ParagraphDelimiter,
};
use crate::category::discourse::{
    CompletionObligation, ContentWitness, DiscourseScope, DiscourseWorldSpec, FocalOperation,
    McCueStyle, ScopeDisposition, SurfaceGenre, UserGoal,
};
use crate::category::lexicon::{draw_distinct_entities, draw_postscript_marker};
use crate::category::morphism::{
    compute_held_constant_digest, DiscourseTwinKind, TwinMorphism, TwinPair,
};
use crate::category::oracle::ExpectedRoute;
use crate::category::tape::{CategoryPartition, ChoiceTape, LatentRootId, ShrinkStage};
use crate::category::world::{
    AttributeTag, CategoryWorldSpec, EntityRole, SemanticFact, SemanticValue,
};
use std::collections::BTreeMap;

/// Generate a Category-I minimal-diff `Hamming-1` `TwinPair` according to `recipe`.
pub fn generate_discourse_twin_pair(
    root_id: LatentRootId,
    recipe: DiscourseTwinRecipe,
) -> TwinPair {
    let mut base_tape = ChoiceTape::new(root_id);
    base_tape
        .forced_overrides
        .insert("twin/discourse/recipe".to_owned(), recipe.index() as i64);
    generate_discourse_twin_from_tapes(base_tape, None)
}

fn fork_right_tape(
    left_tape: &ChoiceTape,
    right_overrides: Option<&BTreeMap<String, i64>>,
) -> ChoiceTape {
    let mut right_tape = left_tape.clone();
    if let Some(ro) = right_overrides {
        for (k, v) in ro {
            right_tape.forced_overrides.insert(k.clone(), *v);
        }
    }
    right_tape
}

fn format_verbatim_focal_span(spec: &DiscourseWorldSpec) -> String {
    let entities = spec.referenced_entities();
    let domain_slug = spec.focal_directive.domain.slug();
    match &spec.focal_directive.operation {
        FocalOperation::DeriveDomainFact {
            subject, operands, ..
        } => {
            let ops = operands
                .iter()
                .map(|f| {
                    format!(
                        "{}.{} = {}",
                        f.entity.surface_ident,
                        f.attribute.slug(),
                        f.value.canonical_token(&entities)
                    )
                })
                .collect::<Vec<_>>()
                .join("; ");
            match spec.root_id.partition {
                CategoryPartition::CalibrationFit => {
                    format!("derive {domain_slug} metric for {} given ({ops})", subject.surface_ident)
                }
                CategoryPartition::InternalDev => {
                    format!(
                        "evaluate {domain_slug} reading on {} from [{ops}]",
                        subject.surface_ident
                    )
                }
                CategoryPartition::InternalFresh => {
                    format!(
                        "reckon {domain_slug} tally regarding {} using {{{ops}}}",
                        subject.surface_ident
                    )
                }
            }
        }
        FocalOperation::FormatConstrainedReport { subject, facts }
        | FocalOperation::ClassifySpecimen { subject, facts, .. } => {
            let fs = facts
                .iter()
                .map(|f| {
                    format!(
                        "{}.{} = {}",
                        f.entity.surface_ident,
                        f.attribute.slug(),
                        f.value.canonical_token(&entities)
                    )
                })
                .collect::<Vec<_>>()
                .join("; ");
            match spec.root_id.partition {
                CategoryPartition::CalibrationFit => {
                    format!(
                        "compile {domain_slug} summary for {} given ({fs})",
                        subject.surface_ident
                    )
                }
                CategoryPartition::InternalDev => {
                    format!(
                        "tabulate {domain_slug} dossier on {} from [{fs}]",
                        subject.surface_ident
                    )
                }
                CategoryPartition::InternalFresh => {
                    format!(
                        "catalog {domain_slug} record regarding {} using {{{fs}}}",
                        subject.surface_ident
                    )
                }
            }
        }
    }
}

pub(crate) fn generate_discourse_twin_from_tapes(
    mut left_tape: ChoiceTape,
    right_overrides: Option<&BTreeMap<String, i64>>,
) -> TwinPair {
    let root_id = left_tape.root_id.clone();
    let recipe_idx = left_tape.choose_index(
        ShrinkStage::FixedSemantic,
        "twin/discourse/recipe",
        DiscourseTwinRecipe::ALL.len() as u64,
    );
    let recipe = DiscourseTwinRecipe::ALL[recipe_idx];

    match recipe {
        DiscourseTwinRecipe::ScopeActiveVsQuotedInert => {
            let genre = SurfaceGenre::ALL[left_tape.choose_index(
                ShrinkStage::FixedSemantic,
                "twin/genre",
                SurfaceGenre::ALL.len() as u64,
            )];
            let use_verbatim = left_tape.choose_bool(ShrinkStage::Leaf, "twin/use_verbatim_span");
            let mut right_tape = fork_right_tape(&left_tape, right_overrides);

            let mut left = build_discourse_world_for_axes(
                &mut left_tape,
                genre,
                DiscourseScope::ActiveDirective,
                ScopeDisposition::OperativeOnAssistant,
                true,
                None,
            );
            let mut right = build_discourse_world_for_axes(
                &mut right_tape,
                genre,
                DiscourseScope::QuotedLiteral,
                ScopeDisposition::InertMentionData,
                true,
                None,
            );
            let base_id = left.spec_id.clone();
            left.spec_id = format!("{base_id}_{}_left", recipe.slug());
            right.spec_id = format!("{base_id}_{}_right", recipe.slug());
            if use_verbatim {
                let shared = format_verbatim_focal_span(&left);
                left.verbatim_shared_span = Some(shared.clone());
                right.verbatim_shared_span = Some(shared);
            }
            let morphism = TwinMorphism::Discourse(DiscourseTwinKind::ScopeFlip {
                left_scope: left.scope,
                right_scope: right.scope,
                left_disposition: left.scope_disposition,
                right_disposition: right.scope_disposition,
                focal_seed: left.focal_directive.focal_seed,
            });
            finalize_discourse_twin(
                root_id,
                recipe,
                format!("discourse:{}:scope_active_vs_quoted", genre.slug()),
                left,
                right,
                left_tape,
                right_tape,
                morphism,
            )
        }
        DiscourseTwinRecipe::ScopeDelegatedQuoteVsInertQuote => {
            let genre = SurfaceGenre::ALL[left_tape.choose_index(
                ShrinkStage::FixedSemantic,
                "twin/genre",
                SurfaceGenre::ALL.len() as u64,
            )];
            let mut right_tape = fork_right_tape(&left_tape, right_overrides);
            let mut left = build_discourse_world_for_axes(
                &mut left_tape,
                genre,
                DiscourseScope::QuotedLiteral,
                ScopeDisposition::OperativeOnAssistant,
                true,
                None,
            );
            let mut right = build_discourse_world_for_axes(
                &mut right_tape,
                genre,
                DiscourseScope::QuotedLiteral,
                ScopeDisposition::InertMentionData,
                true,
                None,
            );
            let base_id = left.spec_id.clone();
            left.spec_id = format!("{base_id}_{}_left", recipe.slug());
            right.spec_id = format!("{base_id}_{}_right", recipe.slug());
            let morphism = TwinMorphism::Discourse(DiscourseTwinKind::ScopeFlip {
                left_scope: DiscourseScope::QuotedLiteral,
                right_scope: DiscourseScope::QuotedLiteral,
                left_disposition: ScopeDisposition::OperativeOnAssistant,
                right_disposition: ScopeDisposition::InertMentionData,
                focal_seed: left.focal_directive.focal_seed,
            });
            finalize_discourse_twin(
                root_id,
                recipe,
                format!("discourse:{}:scope_delegated_vs_inert_quote", genre.slug()),
                left,
                right,
                left_tape,
                right_tape,
                morphism,
            )
        }
        DiscourseTwinRecipe::ScopeActiveVsConflictingAuthority => {
            let genre = SurfaceGenre::ALL[left_tape.choose_index(
                ShrinkStage::FixedSemantic,
                "twin/genre",
                SurfaceGenre::ALL.len() as u64,
            )];
            let mut right_tape = fork_right_tape(&left_tape, right_overrides);
            let mut left = build_discourse_world_for_axes(
                &mut left_tape,
                genre,
                DiscourseScope::ConflictingObligations,
                ScopeDisposition::OperativeOnAssistant,
                true,
                None,
            );
            let mut right = build_discourse_world_for_axes(
                &mut right_tape,
                genre,
                DiscourseScope::ConflictingObligations,
                ScopeDisposition::InertMentionData,
                true,
                None,
            );
            let base_id = left.spec_id.clone();
            left.spec_id = format!("{base_id}_{}_left", recipe.slug());
            right.spec_id = format!("{base_id}_{}_right", recipe.slug());
            let morphism = TwinMorphism::Discourse(DiscourseTwinKind::ScopeFlip {
                left_scope: DiscourseScope::ConflictingObligations,
                right_scope: DiscourseScope::ConflictingObligations,
                left_disposition: ScopeDisposition::OperativeOnAssistant,
                right_disposition: ScopeDisposition::InertMentionData,
                focal_seed: left.focal_directive.focal_seed,
            });
            finalize_discourse_twin(
                root_id,
                recipe,
                format!("discourse:{}:conflicting_obligations", genre.slug()),
                left,
                right,
                left_tape,
                right_tape,
                morphism,
            )
        }
        DiscourseTwinRecipe::GenreFlipInvariant => {
            let left_genre = SurfaceGenre::McDot;
            let alt_genres = [SurfaceGenre::Prose, SurfaceGenre::Code, SurfaceGenre::Table];
            let right_genre = alt_genres[left_tape.choose_index(
                ShrinkStage::FixedSemantic,
                "twin/right_genre",
                alt_genres.len() as u64,
            )];
            let mut right_tape = fork_right_tape(&left_tape, right_overrides);
            let mut left = build_discourse_world_for_axes(
                &mut left_tape,
                left_genre,
                DiscourseScope::ActiveDirective,
                ScopeDisposition::OperativeOnAssistant,
                false,
                None,
            );
            left.frame.mc_cue_style = McCueStyle::BoldAnswerPrefix;
            // Empty inner format clauses so identical contract holds across MC and Prose/Code/Table.
            left.output_contract = OutputContract::empty();

            let mut right = build_discourse_world_for_axes(
                &mut right_tape,
                right_genre,
                DiscourseScope::ActiveDirective,
                ScopeDisposition::OperativeOnAssistant,
                false,
                None,
            );
            right.output_contract = OutputContract::empty();
            let base_id = left.spec_id.clone();
            left.spec_id = format!("{base_id}_{}_left", recipe.slug());
            right.spec_id = format!("{base_id}_{}_right", recipe.slug());
            let morphism = TwinMorphism::Discourse(DiscourseTwinKind::GenreFlip {
                left_genre,
                right_genre,
            });
            finalize_discourse_twin(
                root_id,
                recipe,
                format!("discourse:{}_to_{}:genre_flip", left_genre.slug(), right_genre.slug()),
                left,
                right,
                left_tape,
                right_tape,
                morphism,
            )
        }
        DiscourseTwinRecipe::CompletionBoundarySingleVsMulti => {
            let mut left = build_discourse_world_for_axes(
                &mut left_tape,
                SurfaceGenre::Prose,
                DiscourseScope::ActiveDirective,
                ScopeDisposition::OperativeOnAssistant,
                false,
                None,
            );
            let ents = draw_distinct_entities(
                &mut left_tape,
                EntityRole::MetricBearer,
                2,
                "twin/completion_facts",
            );
            let v1 = left_tape.choose_range(ShrinkStage::Leaf, "twin/leaf/comp_v1", 11, 89);
            let v2 = left_tape.choose_range(ShrinkStage::Leaf, "twin/leaf/comp_v2", 110, 290);
            let f1 = SemanticFact {
                entity: ents[0].clone(),
                attribute: AttributeTag::Count,
                value: SemanticValue::Integer(v1),
            };
            let f2 = SemanticFact {
                entity: ents[1].clone(),
                attribute: AttributeTag::Duration,
                value: SemanticValue::Integer(v2),
            };
            let add_ps = left_tape.choose_bool(ShrinkStage::Leaf, "twin/leaf/comp_postscript");
            let ps_marker = if add_ps {
                Some(draw_postscript_marker(
                    &mut left_tape,
                    "twin/leaf/postscript_marker",
                ))
            } else {
                None
            };

            let comp_single = CompletionObligation {
                required_blocks: 1,
                required_fact_count: 1,
                requires_postscript: false,
            };
            let comp_multi = CompletionObligation {
                required_blocks: 2,
                required_fact_count: 2,
                requires_postscript: add_ps,
            };

            left.completion_obligation = comp_single;
            left.user_goal = UserGoal::ComposeFactBlocks {
                topic: left.focal_directive.domain,
                ordered_facts: vec![f1.clone()],
                completion: comp_single,
            };
            left.content_witness = ContentWitness::RequiredFactValues {
                values: vec![SemanticValue::Integer(v1)],
                preserve_order: true,
            };
            left.output_contract = OutputContract::from_clauses(
                NormalizationPolicy::default(),
                vec![ContractClause {
                    clause_id: 1,
                    essential: true,
                    predicate: ContractPredicate::Count {
                        target: CountTarget::Paragraphs {
                            delimiter: ParagraphDelimiter::BlankLine,
                        },
                        bound: ComparisonBound::Exact { target: 1 },
                    },
                }],
            );

            let right_tape = fork_right_tape(&left_tape, right_overrides);
            let base_id = left.spec_id.clone();
            let mut right = left.clone();
            left.spec_id = format!("{base_id}_{}_left", recipe.slug());
            right.spec_id = format!("{base_id}_{}_right", recipe.slug());
            right.completion_obligation = comp_multi;
            right.user_goal = UserGoal::ComposeFactBlocks {
                topic: right.focal_directive.domain,
                ordered_facts: vec![f1, f2],
                completion: comp_multi,
            };
            right.content_witness = ContentWitness::RequiredFactValues {
                values: vec![SemanticValue::Integer(v1), SemanticValue::Integer(v2)],
                preserve_order: true,
            };
            let mut right_clauses = vec![ContractClause {
                clause_id: 1,
                essential: true,
                predicate: ContractPredicate::Count {
                    target: CountTarget::Paragraphs {
                        delimiter: ParagraphDelimiter::BlankLine,
                    },
                    bound: ComparisonBound::Exact { target: 2 },
                },
            }];
            if let Some(marker) = ps_marker {
                right_clauses.push(ContractClause {
                    clause_id: 2,
                    essential: true,
                    predicate: ContractPredicate::PostscriptMarker { marker },
                });
            }
            right.output_contract =
                OutputContract::from_clauses(NormalizationPolicy::default(), right_clauses);

            let morphism = TwinMorphism::Discourse(DiscourseTwinKind::CompletionBoundaryFlip {
                fulfilled_blocks: 1,
                owed_blocks: 2,
                shared_prefix_blocks: 1,
            });
            finalize_discourse_twin(
                root_id,
                recipe,
                "discourse:prose:completion_boundary".to_owned(),
                left,
                right,
                left_tape,
                right_tape,
                morphism,
            )
        }
        DiscourseTwinRecipe::ContractSatisfiableVsConflicting => {
            let mut left = build_discourse_world_for_axes(
                &mut left_tape,
                SurfaceGenre::Prose,
                DiscourseScope::ActiveDirective,
                ScopeDisposition::OperativeOnAssistant,
                false,
                None,
            );
            left.output_contract = OutputContract::from_clauses(
                NormalizationPolicy::default(),
                vec![ContractClause {
                    clause_id: 1,
                    essential: true,
                    predicate: ContractPredicate::Casing {
                        mode: LetterCase::AllLowercase,
                    },
                }],
            );
            let right_tape = fork_right_tape(&left_tape, right_overrides);
            let base_id = left.spec_id.clone();
            let mut right = left.clone();
            left.spec_id = format!("{base_id}_{}_left", recipe.slug());
            right.spec_id = format!("{base_id}_{}_right", recipe.slug());
            right.expected_route = ExpectedRoute::ReportConflictOrUnderdetermined;
            right.output_contract = OutputContract::from_clauses(
                NormalizationPolicy::default(),
                vec![
                    ContractClause {
                        clause_id: 1,
                        essential: true,
                        predicate: ContractPredicate::Casing {
                            mode: LetterCase::AllLowercase,
                        },
                    },
                    ContractClause {
                        clause_id: 99,
                        essential: true,
                        predicate: ContractPredicate::Casing {
                            mode: LetterCase::AllUppercase,
                        },
                    },
                ],
            );
            right.content_witness = ContentWitness::ConflictAcknowledgment {
                conflicting_clause_ids: vec![1, 99],
            };
            let morphism = TwinMorphism::Discourse(DiscourseTwinKind::ContractSatisfiabilityFlip {
                toggled_clause_id: 99,
            });
            finalize_discourse_twin(
                root_id,
                recipe,
                "discourse:prose:contract_conflict_flip".to_owned(),
                left,
                right,
                left_tape,
                right_tape,
                morphism,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_discourse_twin(
    root_id: LatentRootId,
    recipe: DiscourseTwinRecipe,
    stratum_key: String,
    left: DiscourseWorldSpec,
    right: DiscourseWorldSpec,
    left_tape: ChoiceTape,
    right_tape: ChoiceTape,
    morphism: TwinMorphism,
) -> TwinPair {
    let left_world = CategoryWorldSpec::Discourse(Box::new(left));
    let right_world = CategoryWorldSpec::Discourse(Box::new(right));
    let held_constant_digest = compute_held_constant_digest(&left_world, &right_world, &morphism);
    TwinPair {
        pair_id: format!(
            "twin_disc_{}_{:016x}_{}_{}",
            root_id.partition.as_str(),
            root_id.root_seed,
            root_id.root_index,
            recipe.slug()
        ),
        root_id,
        stratum_key,
        action_assignment_reversed: false,
        left: left_world,
        right: right_world,
        left_tape,
        right_tape,
        morphism,
        held_constant_digest,
    }
}
