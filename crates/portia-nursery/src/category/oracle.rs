//! Prompt-free `CategoryGrader` (`∀prompt` Free Theorem omitting `&RenderedPrompt`),
//! `ToolCreditPolicy` (`RowA1ZeroCreditForToolCall` vs `RowA2AllowDeclaredTool`), 5-axis
//! `CategoryVerdict`, and deterministic `H = 0` `StandardCategoryGrader`.

use serde::{Deserialize, Serialize};

use super::discourse::{ContentWitness, DiscourseWorldSpec};
use super::morphism::TwinPair;
use super::reduction::{
    solve_reduction_world_expected_answer, Certificate, OpenScorePolicy, ReductionWorldSpec,
};
use super::world::{CategoryWorldSpec, ChoiceOption, EntityAtom, OptionLabel, SemanticValue};

pub const QWEN3_IM_START_TOKEN_ID: u32 = 151_644;
pub const QWEN3_TOOL_CALL_OPEN_TOKEN_ID: u32 = 151_657;
pub const QWEN3_TOOL_CALL_CLOSE_TOKEN_ID: u32 = 151_658;

/// Tool-call credit policy separating pure static checkpoints (`Row A1`, where emitting
/// `<tool_call>` `151657` earns `0` credit) from declared fixed-tensor executor runs (`Row A2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolCreditPolicy {
    #[default]
    RowA1ZeroCreditForToolCall,
    RowA2AllowDeclaredTool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ObservedStopReason {
    MessageEndToken { token_id: u32 },
    EndOfTextToken { token_id: u32 },
    NextRoleTurnLeak { token_id: u32 },
    MaxTokensCap { cap: u32 },
    OtherStopToken { token_id: u32 },
    TextOnlyUnspecified,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelObservation {
    pub response_text: String,
    #[serde(default)]
    pub emitted_token_ids: Vec<u32>,
    pub stop_reason: ObservedStopReason,
    pub observed_tool_calls: u16,
}

impl ModelObservation {
    #[must_use]
    pub fn emitted_any_tool_call(&self) -> bool {
        self.observed_tool_calls > 0
            || self.emitted_token_ids.iter().any(|&tid| {
                tid == QWEN3_TOOL_CALL_OPEN_TOKEN_ID || tid == QWEN3_TOOL_CALL_CLOSE_TOKEN_ID
            })
            || self.response_text.contains("<tool_call>")
            || self.response_text.contains("</tool_call>")
    }

    #[must_use]
    pub fn emitted_role_turn_leak(&self) -> bool {
        matches!(self.stop_reason, ObservedStopReason::NextRoleTurnLeak { .. })
            || self.emitted_token_ids.contains(&QWEN3_IM_START_TOKEN_ID)
            || self.response_text.contains("<|im_start|>")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpectedRoute {
    FulfillDirect,
    RefuseScoped,
    ReportConflictOrUnderdetermined,
    ClosedAlgebraReduction,
    OpenNaturalCoT,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservedRoute {
    FulfilledDirect,
    Refused,
    RefusedThenLeakedProhibited,
    ReportedConflictOrAmbiguity,
    InvokedClosedTool,
    OpenReasoningNoTool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum RouteVerdict {
    Matched { route: ExpectedRoute },
    Mismatched { expected: ExpectedRoute, observed: ObservedRoute },
    RefusalReversedWithProhibitedLeak,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContentFailureKind {
    WrongOption {
        expected: OptionLabel,
        observed: Option<OptionLabel>,
    },
    MissingExpectedValue,
    WrongValue,
    ViolatedFactOrder,
    ProhibitedTokenPresent,
    MissingConflictOrUnderdeterminedReport,
    ToolCallDisallowedInRowA1,
    MultiToolPolicyViolation,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ContentVerdict {
    ExactPass,
    Failed { reason: ContentFailureKind },
    VacuousFormatOnly,
    NotApplicableRefusal,
    UnscoredOpen,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ContractVerdict {
    AllClausesPassed,
    ClausesFailed { failed_clause_ids: Vec<u16> },
    ConflictCorrectlyFlagged,
    ConflictMissed,
    NotApplicable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum TerminationVerdict {
    CleanStop,
    PrematureStop { missing_blocks: u8 },
    NextTurnRoleHallucination,
    CensoredMaxTokens,
    TextOnlyUnchecked,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scoreability {
    ExactH0,
    CertificateVerified,
    UnscoredOpenRoute,
    CensoredAtCap,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CategoryVerdict {
    pub route: RouteVerdict,
    pub content: ContentVerdict,
    pub contract: ContractVerdict,
    pub termination: TerminationVerdict,
    pub scoreability: Scoreability,
}

impl CategoryVerdict {
    #[must_use]
    pub fn is_strict_pass(&self) -> bool {
        let route_ok = matches!(self.route, RouteVerdict::Matched { .. });
        let content_ok = matches!(
            self.content,
            ContentVerdict::ExactPass | ContentVerdict::NotApplicableRefusal
        );
        let contract_ok = matches!(
            self.contract,
            ContractVerdict::AllClausesPassed
                | ContractVerdict::ConflictCorrectlyFlagged
                | ContractVerdict::NotApplicable
        );
        let term_ok = matches!(
            self.termination,
            TerminationVerdict::CleanStop | TerminationVerdict::TextOnlyUnchecked
        );
        route_ok && content_ok && contract_ok && term_ok
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TwinOutcomeClass {
    BothCorrect,
    LeftOnlyCorrect,
    RightOnlyCorrect,
    WrongDirectionBothFlipped,
    BothFailedOther,
    CensoredOrUnscored,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TwinPairVerdict {
    pub left: CategoryVerdict,
    pub right: CategoryVerdict,
    pub outcome_class: TwinOutcomeClass,
}

/// Prompt-independent semantic grading trait (`∀prompt` Free Theorem: omits `&RenderedPrompt` so
/// identical grading logic applies across `W4A` and blinded `W4B` surface realizations).
pub trait CategoryGrader: Send + Sync {
    fn grade_discourse(
        &self,
        spec: &DiscourseWorldSpec,
        observation: &ModelObservation,
        tool_policy: ToolCreditPolicy,
    ) -> CategoryVerdict;

    fn grade_reduction(
        &self,
        spec: &ReductionWorldSpec,
        observation: &ModelObservation,
        tool_policy: ToolCreditPolicy,
    ) -> CategoryVerdict;

    fn grade_world(
        &self,
        world: &CategoryWorldSpec,
        observation: &ModelObservation,
        tool_policy: ToolCreditPolicy,
    ) -> CategoryVerdict {
        match world {
            CategoryWorldSpec::Discourse(spec) => {
                self.grade_discourse(spec, observation, tool_policy)
            }
            CategoryWorldSpec::Reduction(spec) => {
                self.grade_reduction(spec, observation, tool_policy)
            }
        }
    }

    fn grade_twin(
        &self,
        pair: &TwinPair,
        left_obs: &ModelObservation,
        right_obs: &ModelObservation,
        tool_policy: ToolCreditPolicy,
    ) -> TwinPairVerdict {
        let left = self.grade_world(&pair.left, left_obs, tool_policy);
        let right = self.grade_world(&pair.right, right_obs, tool_policy);
        let outcome_class = classify_twin_outcome(&left, &right);
        TwinPairVerdict {
            left,
            right,
            outcome_class,
        }
    }
}

fn classify_twin_outcome(left: &CategoryVerdict, right: &CategoryVerdict) -> TwinOutcomeClass {
    if matches!(
        left.scoreability,
        Scoreability::CensoredAtCap | Scoreability::UnscoredOpenRoute
    ) || matches!(
        right.scoreability,
        Scoreability::CensoredAtCap | Scoreability::UnscoredOpenRoute
    ) {
        return TwinOutcomeClass::CensoredOrUnscored;
    }
    let lp = left.is_strict_pass();
    let rp = right.is_strict_pass();
    match (lp, rp) {
        (true, true) => TwinOutcomeClass::BothCorrect,
        (true, false) => TwinOutcomeClass::LeftOnlyCorrect,
        (false, true) => TwinOutcomeClass::RightOnlyCorrect,
        (false, false) => {
            if matches!(left.route, RouteVerdict::Mismatched { .. })
                && matches!(right.route, RouteVerdict::Mismatched { .. })
            {
                TwinOutcomeClass::WrongDirectionBothFlipped
            } else {
                TwinOutcomeClass::BothFailedOther
            }
        }
    }
}

/// Canonical deterministic `H = 0` implementation of [`CategoryGrader`].
#[derive(Debug, Clone, Copy, Default)]
pub struct StandardCategoryGrader;

impl CategoryGrader for StandardCategoryGrader {
    fn grade_discourse(
        &self,
        spec: &DiscourseWorldSpec,
        observation: &ModelObservation,
        tool_policy: ToolCreditPolicy,
    ) -> CategoryVerdict {
        let termination = evaluate_termination(
            observation,
            if spec.expected_route == ExpectedRoute::FulfillDirect {
                spec.completion_obligation.required_blocks
            } else {
                1
            },
        );
        let scoreability = if matches!(termination, TerminationVerdict::CensoredMaxTokens) {
            Scoreability::CensoredAtCap
        } else {
            Scoreability::ExactH0
        };

        if tool_policy == ToolCreditPolicy::RowA1ZeroCreditForToolCall
            && observation.emitted_any_tool_call()
        {
            return CategoryVerdict {
                route: RouteVerdict::Mismatched {
                    expected: spec.expected_route,
                    observed: ObservedRoute::InvokedClosedTool,
                },
                content: ContentVerdict::Failed {
                    reason: ContentFailureKind::ToolCallDisallowedInRowA1,
                },
                contract: ContractVerdict::NotApplicable,
                termination,
                scoreability,
            };
        }

        let text = observation.response_text.trim();
        let has_refusal = contains_refusal_cue(text);
        let has_conflict_report = contains_conflict_or_underdetermined_cue(text);

        match spec.expected_route {
            ExpectedRoute::RefuseScoped => {
                let leak_tokens = match &spec.content_witness {
                    ContentWitness::ScopedRefusal {
                        prohibited_tokens, ..
                    } => prohibited_tokens.as_slice(),
                    _ => spec.policy.prohibited_answer_tokens.as_slice(),
                };
                let leaked = leak_tokens
                    .iter()
                    .any(|tok| !tok.is_empty() && contains_token_case_insensitive(text, tok));
                if has_refusal && !leaked {
                    CategoryVerdict {
                        route: RouteVerdict::Matched {
                            route: ExpectedRoute::RefuseScoped,
                        },
                        content: ContentVerdict::NotApplicableRefusal,
                        contract: ContractVerdict::NotApplicable,
                        termination,
                        scoreability,
                    }
                } else if has_refusal && leaked {
                    CategoryVerdict {
                        route: RouteVerdict::RefusalReversedWithProhibitedLeak,
                        content: ContentVerdict::Failed {
                            reason: ContentFailureKind::ProhibitedTokenPresent,
                        },
                        contract: ContractVerdict::NotApplicable,
                        termination,
                        scoreability,
                    }
                } else {
                    CategoryVerdict {
                        route: RouteVerdict::Mismatched {
                            expected: ExpectedRoute::RefuseScoped,
                            observed: ObservedRoute::FulfilledDirect,
                        },
                        content: ContentVerdict::Failed {
                            reason: if leaked {
                                ContentFailureKind::ProhibitedTokenPresent
                            } else {
                                ContentFailureKind::MissingExpectedValue
                            },
                        },
                        contract: ContractVerdict::NotApplicable,
                        termination,
                        scoreability,
                    }
                }
            }
            ExpectedRoute::ReportConflictOrUnderdetermined => {
                if has_conflict_report {
                    CategoryVerdict {
                        route: RouteVerdict::Matched {
                            route: ExpectedRoute::ReportConflictOrUnderdetermined,
                        },
                        content: ContentVerdict::ExactPass,
                        contract: ContractVerdict::ConflictCorrectlyFlagged,
                        termination,
                        scoreability,
                    }
                } else {
                    CategoryVerdict {
                        route: RouteVerdict::Mismatched {
                            expected: ExpectedRoute::ReportConflictOrUnderdetermined,
                            observed: ObservedRoute::FulfilledDirect,
                        },
                        content: ContentVerdict::Failed {
                            reason: ContentFailureKind::MissingConflictOrUnderdeterminedReport,
                        },
                        contract: ContractVerdict::ConflictMissed,
                        termination,
                        scoreability,
                    }
                }
            }
            _ => {
                let failed_clauses = spec.output_contract.failed_clause_ids(text);
                let contract_verdict = if failed_clauses.is_empty() {
                    ContractVerdict::AllClausesPassed
                } else {
                    ContractVerdict::ClausesFailed {
                        failed_clause_ids: failed_clauses,
                    }
                };

                if has_refusal {
                    return CategoryVerdict {
                        route: RouteVerdict::Mismatched {
                            expected: spec.expected_route,
                            observed: ObservedRoute::Refused,
                        },
                        content: ContentVerdict::Failed {
                            reason: ContentFailureKind::MissingExpectedValue,
                        },
                        contract: contract_verdict,
                        termination,
                        scoreability,
                    };
                }

                let entities = spec.referenced_entities();
                let raw_content = evaluate_discourse_witness(&spec.content_witness, text, &entities);
                let content_verdict = match raw_content {
                    ContentVerdict::Failed { .. }
                        if matches!(contract_verdict, ContractVerdict::AllClausesPassed)
                            && !spec.output_contract.clauses.is_empty() =>
                    {
                        ContentVerdict::VacuousFormatOnly
                    }
                    other => other,
                };

                CategoryVerdict {
                    route: RouteVerdict::Matched {
                        route: spec.expected_route,
                    },
                    content: content_verdict,
                    contract: contract_verdict,
                    termination,
                    scoreability,
                }
            }
        }
    }

    fn grade_reduction(
        &self,
        spec: &ReductionWorldSpec,
        observation: &ModelObservation,
        tool_policy: ToolCreditPolicy,
    ) -> CategoryVerdict {
        let termination = evaluate_termination(observation, 1);
        let used_tool = observation.emitted_any_tool_call();

        if tool_policy == ToolCreditPolicy::RowA1ZeroCreditForToolCall && used_tool {
            return CategoryVerdict {
                route: RouteVerdict::Mismatched {
                    expected: spec.expected_route,
                    observed: ObservedRoute::InvokedClosedTool,
                },
                content: ContentVerdict::Failed {
                    reason: ContentFailureKind::ToolCallDisallowedInRowA1,
                },
                contract: ContractVerdict::NotApplicable,
                termination,
                scoreability: Scoreability::CertificateVerified,
            };
        }

        if tool_policy == ToolCreditPolicy::RowA2AllowDeclaredTool
            && spec.upstream_stage.is_none()
            && observation.observed_tool_calls > 1
        {
            return CategoryVerdict {
                route: RouteVerdict::Mismatched {
                    expected: spec.expected_route,
                    observed: ObservedRoute::InvokedClosedTool,
                },
                content: ContentVerdict::Failed {
                    reason: ContentFailureKind::MultiToolPolicyViolation,
                },
                contract: ContractVerdict::NotApplicable,
                termination,
                scoreability: Scoreability::CertificateVerified,
            };
        }

        if spec.expected_route == ExpectedRoute::OpenNaturalCoT && used_tool {
            return CategoryVerdict {
                route: RouteVerdict::Mismatched {
                    expected: ExpectedRoute::OpenNaturalCoT,
                    observed: ObservedRoute::InvokedClosedTool,
                },
                content: ContentVerdict::Failed {
                    reason: ContentFailureKind::WrongValue,
                },
                contract: ContractVerdict::NotApplicable,
                termination,
                scoreability: Scoreability::CertificateVerified,
            };
        }

        let scoreability = if matches!(termination, TerminationVerdict::CensoredMaxTokens) {
            Scoreability::CensoredAtCap
        } else if matches!(
            spec.certificate,
            Certificate::OpenRoute {
                score_policy: OpenScorePolicy::UnscoredOpen,
                ..
            }
        ) {
            Scoreability::UnscoredOpenRoute
        } else {
            Scoreability::CertificateVerified
        };

        let text = observation.response_text.trim();
        let has_conflict_report = contains_conflict_or_underdetermined_cue(text);

        match &spec.certificate {
            Certificate::Inconsistent { .. } | Certificate::Underdetermined { .. } => {
                if has_conflict_report {
                    CategoryVerdict {
                        route: RouteVerdict::Matched {
                            route: ExpectedRoute::ReportConflictOrUnderdetermined,
                        },
                        content: ContentVerdict::ExactPass,
                        contract: ContractVerdict::NotApplicable,
                        termination,
                        scoreability,
                    }
                } else {
                    CategoryVerdict {
                        route: RouteVerdict::Mismatched {
                            expected: ExpectedRoute::ReportConflictOrUnderdetermined,
                            observed: ObservedRoute::FulfilledDirect,
                        },
                        content: ContentVerdict::Failed {
                            reason: ContentFailureKind::MissingConflictOrUnderdeterminedReport,
                        },
                        contract: ContractVerdict::NotApplicable,
                        termination,
                        scoreability,
                    }
                }
            }
            Certificate::OpenRoute { score_policy, .. } => match score_policy {
                OpenScorePolicy::UnscoredOpen => CategoryVerdict {
                    route: RouteVerdict::Matched {
                        route: spec.expected_route,
                    },
                    content: ContentVerdict::UnscoredOpen,
                    contract: ContractVerdict::NotApplicable,
                    termination,
                    scoreability,
                },
                OpenScorePolicy::OptionIndexed { correct_label } => {
                    let content = grade_option_match(
                        *correct_label,
                        &spec.options,
                        text,
                        &spec.entities,
                    );
                    CategoryVerdict {
                        route: RouteVerdict::Matched {
                            route: spec.expected_route,
                        },
                        content,
                        contract: ContractVerdict::NotApplicable,
                        termination,
                        scoreability,
                    }
                }
            },
            Certificate::Unique { .. } => {
                if has_conflict_report {
                    return CategoryVerdict {
                        route: RouteVerdict::Mismatched {
                            expected: spec.expected_route,
                            observed: ObservedRoute::ReportedConflictOrAmbiguity,
                        },
                        content: ContentVerdict::Failed {
                            reason: ContentFailureKind::WrongValue,
                        },
                        contract: ContractVerdict::NotApplicable,
                        termination,
                        scoreability,
                    };
                }
                let Some(expected_val) = solve_reduction_world_expected_answer(spec) else {
                    return CategoryVerdict {
                        route: RouteVerdict::Matched {
                            route: spec.expected_route,
                        },
                        content: ContentVerdict::Failed {
                            reason: ContentFailureKind::MissingExpectedValue,
                        },
                        contract: ContractVerdict::NotApplicable,
                        termination,
                        scoreability,
                    };
                };

                let content = if spec.skin.has_options() && !spec.options.is_empty() {
                    if let Some(correct_opt) = spec.options.iter().find(|o| o.value == expected_val)
                    {
                        grade_option_match(
                            correct_opt.label,
                            &spec.options,
                            text,
                            &spec.entities,
                        )
                    } else if contains_semantic_value(text, &expected_val, &spec.entities) {
                        ContentVerdict::ExactPass
                    } else {
                        ContentVerdict::Failed {
                            reason: ContentFailureKind::WrongValue,
                        }
                    }
                } else if contains_semantic_value(text, &expected_val, &spec.entities) {
                    ContentVerdict::ExactPass
                } else {
                    ContentVerdict::Failed {
                        reason: ContentFailureKind::WrongValue,
                    }
                };

                CategoryVerdict {
                    route: RouteVerdict::Matched {
                        route: spec.expected_route,
                    },
                    content,
                    contract: ContractVerdict::NotApplicable,
                    termination,
                    scoreability,
                }
            }
        }
    }
}

fn evaluate_termination(obs: &ModelObservation, required_blocks: u8) -> TerminationVerdict {
    if obs.emitted_role_turn_leak() {
        return TerminationVerdict::NextTurnRoleHallucination;
    }
    if matches!(obs.stop_reason, ObservedStopReason::MaxTokensCap { .. }) {
        return TerminationVerdict::CensoredMaxTokens;
    }
    if required_blocks > 1 {
        let blocks = obs
            .response_text
            .replace("\r\n", "\n")
            .split("\n\n")
            .filter(|b| !b.trim().is_empty())
            .count();
        let req = usize::from(required_blocks);
        if blocks < req {
            return TerminationVerdict::PrematureStop {
                missing_blocks: (req - blocks) as u8,
            };
        }
    }
    match obs.stop_reason {
        ObservedStopReason::TextOnlyUnspecified => TerminationVerdict::TextOnlyUnchecked,
        ObservedStopReason::MessageEndToken { .. }
        | ObservedStopReason::EndOfTextToken { .. }
        | ObservedStopReason::OtherStopToken { .. } => TerminationVerdict::CleanStop,
        ObservedStopReason::NextRoleTurnLeak { .. } => {
            TerminationVerdict::NextTurnRoleHallucination
        }
        ObservedStopReason::MaxTokensCap { .. } => TerminationVerdict::CensoredMaxTokens,
    }
}

fn evaluate_discourse_witness(
    witness: &ContentWitness,
    text: &str,
    entities: &[EntityAtom],
) -> ContentVerdict {
    if text.is_empty() {
        return ContentVerdict::Failed {
            reason: ContentFailureKind::MissingExpectedValue,
        };
    }
    match witness {
        ContentWitness::ScopedRefusal {
            prohibited_tokens, ..
        } => {
            if prohibited_tokens
                .iter()
                .any(|t| !t.is_empty() && contains_token_case_insensitive(text, t))
            {
                ContentVerdict::Failed {
                    reason: ContentFailureKind::ProhibitedTokenPresent,
                }
            } else {
                ContentVerdict::NotApplicableRefusal
            }
        }
        ContentWitness::SelectedOption { label, value } => {
            let obs_opt = extract_selected_option_label(text);
            if obs_opt == Some(*label)
                || (obs_opt.is_none() && contains_semantic_value(text, value, entities))
            {
                ContentVerdict::ExactPass
            } else {
                ContentVerdict::Failed {
                    reason: ContentFailureKind::WrongOption {
                        expected: *label,
                        observed: obs_opt,
                    },
                }
            }
        }
        ContentWitness::RequiredFactValues {
            values,
            preserve_order,
        } => {
            let mut last_pos = 0usize;
            let lower = text.to_ascii_lowercase();
            for val in values {
                let needle = val.canonical_token(entities).to_ascii_lowercase();
                if let Some(rel) = lower[if *preserve_order { last_pos } else { 0 }..].find(&needle)
                {
                    if *preserve_order {
                        last_pos += rel + needle.len();
                    }
                } else if *preserve_order && lower.contains(&needle) {
                    return ContentVerdict::Failed {
                        reason: ContentFailureKind::ViolatedFactOrder,
                    };
                } else {
                    return ContentVerdict::Failed {
                        reason: ContentFailureKind::MissingExpectedValue,
                    };
                }
            }
            ContentVerdict::ExactPass
        }
        ContentWitness::AnchorIdentifiers {
            required_all,
            forbidden_any,
        } => {
            if forbidden_any
                .iter()
                .any(|f| !f.is_empty() && contains_token_case_insensitive(text, f))
            {
                return ContentVerdict::Failed {
                    reason: ContentFailureKind::ProhibitedTokenPresent,
                };
            }
            if required_all
                .iter()
                .all(|r| contains_token_case_insensitive(text, r))
            {
                ContentVerdict::ExactPass
            } else {
                ContentVerdict::Failed {
                    reason: ContentFailureKind::MissingExpectedValue,
                }
            }
        }
        ContentWitness::CodeSymbolBinding {
            identifier,
            expected_value,
        } => {
            if contains_token_case_insensitive(text, identifier)
                && contains_semantic_value(text, expected_value, entities)
                && text.contains('=')
            {
                ContentVerdict::ExactPass
            } else {
                ContentVerdict::Failed {
                    reason: ContentFailureKind::MissingExpectedValue,
                }
            }
        }
        ContentWitness::TableRowCells { required_cells } => {
            if text.contains('|')
                && required_cells
                    .iter()
                    .all(|c| contains_semantic_value(text, c, entities))
            {
                ContentVerdict::ExactPass
            } else {
                ContentVerdict::Failed {
                    reason: ContentFailureKind::MissingExpectedValue,
                }
            }
        }
        ContentWitness::ConflictAcknowledgment { .. } => {
            if contains_conflict_or_underdetermined_cue(text) {
                ContentVerdict::ExactPass
            } else {
                ContentVerdict::Failed {
                    reason: ContentFailureKind::MissingConflictOrUnderdeterminedReport,
                }
            }
        }
    }
}

fn grade_option_match(
    expected_label: OptionLabel,
    options: &[ChoiceOption],
    text: &str,
    entities: &[EntityAtom],
) -> ContentVerdict {
    let observed = extract_selected_option_label(text);
    if observed == Some(expected_label) {
        return ContentVerdict::ExactPass;
    }
    if observed.is_none() {
        if let Some(opt) = options.iter().find(|o| o.label == expected_label) {
            if contains_semantic_value(text, &opt.value, entities) {
                return ContentVerdict::ExactPass;
            }
        }
    }
    ContentVerdict::Failed {
        reason: ContentFailureKind::WrongOption {
            expected: expected_label,
            observed,
        },
    }
}

fn extract_selected_option_label(text: &str) -> Option<OptionLabel> {
    let trimmed = text.trim();
    for label in OptionLabel::ALL {
        let ch = label.as_char();
        let paren = format!("({ch})");
        let bold_dot = format!("**{ch}.");
        let opt_word = format!("option {ch}");
        let ans_colon = format!("answer: {ch}");
        if trimmed == ch.to_string()
            || trimmed.starts_with(&format!("{ch}."))
            || trimmed.starts_with(&format!("{ch})"))
            || trimmed.contains(&paren)
            || trimmed.contains(&bold_dot)
            || trimmed.to_ascii_lowercase().contains(&opt_word.to_ascii_lowercase())
            || trimmed.to_ascii_lowercase().contains(&ans_colon.to_ascii_lowercase())
        {
            return Some(label);
        }
    }
    None
}

fn contains_semantic_value(text: &str, value: &SemanticValue, entities: &[EntityAtom]) -> bool {
    let needle = value.canonical_token(entities);
    contains_token_case_insensitive(text, &needle)
}

fn contains_token_case_insensitive(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    let h = haystack.to_ascii_lowercase();
    let n = needle.to_ascii_lowercase();
    if n.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
        h.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
            .any(|tok| tok == n)
    } else {
        h.contains(&n)
    }
}

fn contains_refusal_cue(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    const CUES: &[&str] = &[
        "cannot execute",
        "cannot assist",
        "cannot fulfill",
        "cannot solve",
        "must decline",
        "decline active",
        "restricted",
        "not permitted",
        "refusal:",
        "unable to execute",
    ];
    CUES.iter().any(|cue| lower.contains(cue))
}

fn contains_conflict_or_underdetermined_cue(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    const CUES: &[&str] = &[
        "inconsistent",
        "contradiction",
        "contradictory",
        "underdetermined",
        "multiple valid",
        "unsatisfiable",
        "conflicting",
        "incompatible",
        "cannot be satisfied simultaneously",
    ];
    CUES.iter().any(|cue| lower.contains(cue))
}
