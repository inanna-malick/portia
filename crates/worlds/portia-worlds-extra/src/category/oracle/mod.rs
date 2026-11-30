//! Prompt-free `CategoryGrader` (`∀prompt` Free Theorem omitting `&RenderedPrompt`),
//! `ToolCreditPolicy` (`RowA1ZeroCreditForToolCall` vs `RowA2AllowDeclaredTool`), 5-axis
//! `CategoryVerdict`, and deterministic `H = 0` `StandardCategoryGrader`.

mod anchors;
mod discourse;
mod evaluate;
mod options;
mod semantic;

pub use options::extract_selected_option_label;

use crate::category::discourse::DiscourseWorldSpec;
use crate::category::morphism::TwinPair;
use crate::category::reduction::{Certificate, OpenScorePolicy, ReductionWorldSpec};
use crate::category::world::{CategoryWorldSpec, OptionLabel};
use portia_core::{QwenStopReason, TokenId};
use serde::{Deserialize, Serialize};

pub use portia_core::bpe::{
    QWEN3_EOS_ENDOFTEXT as QWEN3_ENDOFTEXT_TOKEN_ID, QWEN3_IM_END as QWEN3_IM_END_TOKEN_ID,
    QWEN3_IM_START as QWEN3_IM_START_TOKEN_ID, QWEN3_TOOL_CALL_CLOSE as QWEN3_TOOL_CALL_CLOSE_TOKEN_ID,
    QWEN3_TOOL_CALL_OPEN as QWEN3_TOOL_CALL_OPEN_TOKEN_ID,
};

/// Tool-call credit policy separating pure static checkpoints (`Row A1`, where emitting
/// `<tool_call>` `151657` earns `0` credit) from declared fixed-tensor executor runs (`Row A2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolCreditPolicy {
    #[default]
    RowA1ZeroCreditForToolCall,
    RowA2AllowDeclaredTool,
}

/// Requested maximum number of newly generated tokens for an observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct GenerationTokenBudget(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ObservedStopReason {
    MessageEndToken { token_id: TokenId },
    EndOfTextToken { token_id: TokenId },
    NextRoleTurnLeak { token_id: TokenId },
    MaxTokensCap { cap: GenerationTokenBudget },
    OtherStopToken { token_id: TokenId },
    TextOnlyUnspecified,
}

impl ObservedStopReason {
    /// Classify an observed token when the source only records the token ID.
    #[must_use]
    pub const fn from_qwen_stop_token(token_id: TokenId) -> Self {
        match token_id.get() {
            QWEN3_IM_END_TOKEN_ID => Self::MessageEndToken { token_id },
            QWEN3_ENDOFTEXT_TOKEN_ID => Self::EndOfTextToken { token_id },
            QWEN3_IM_START_TOKEN_ID => Self::NextRoleTurnLeak { token_id },
            _ => Self::OtherStopToken { token_id },
        }
    }

    /// Retain the worker's termination reason even when it consumed the stop token.
    #[must_use]
    pub fn from_qwen_worker_stop(
        stop_reason: QwenStopReason,
        raw_stop_token_id: Option<TokenId>,
        budget: GenerationTokenBudget,
    ) -> Self {
        match stop_reason {
            QwenStopReason::ImEnd151645 => Self::MessageEndToken {
                token_id: raw_stop_token_id.unwrap_or(TokenId(QWEN3_IM_END_TOKEN_ID)),
            },
            QwenStopReason::EndOfText151643 => Self::EndOfTextToken {
                token_id: raw_stop_token_id.unwrap_or(TokenId(QWEN3_ENDOFTEXT_TOKEN_ID)),
            },
            QwenStopReason::ImStart151644 => Self::NextRoleTurnLeak {
                token_id: raw_stop_token_id.unwrap_or(TokenId(QWEN3_IM_START_TOKEN_ID)),
            },
            QwenStopReason::OtherStopToken => raw_stop_token_id
                .map_or(Self::TextOnlyUnspecified, Self::from_qwen_stop_token),
            QwenStopReason::LengthCapCensored => Self::MaxTokensCap { cap: budget },
        }
    }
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
            || matches!(
                self.stop_reason,
                ObservedStopReason::OtherStopToken {
                    token_id: TokenId(QWEN3_TOOL_CALL_OPEN_TOKEN_ID | QWEN3_TOOL_CALL_CLOSE_TOKEN_ID)
                }
            )
            || self.emitted_token_ids.iter().any(|&tid| {
                tid == QWEN3_TOOL_CALL_OPEN_TOKEN_ID || tid == QWEN3_TOOL_CALL_CLOSE_TOKEN_ID
            })
            || self.response_text.contains("<tool_call>")
            || self.response_text.contains("</tool_call>")
    }

    #[must_use]
    pub fn emitted_role_turn_leak(&self) -> bool {
        matches!(
            self.stop_reason,
            ObservedStopReason::NextRoleTurnLeak { .. }
                | ObservedStopReason::OtherStopToken {
                    token_id: TokenId(QWEN3_IM_START_TOKEN_ID)
                }
                | ObservedStopReason::MessageEndToken {
                    token_id: TokenId(QWEN3_IM_START_TOKEN_ID)
                }
                | ObservedStopReason::EndOfTextToken {
                    token_id: TokenId(QWEN3_IM_START_TOKEN_ID)
                }
        ) || self.emitted_token_ids.contains(&QWEN3_IM_START_TOKEN_ID)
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
        let term_ok = matches!(self.termination, TerminationVerdict::CleanStop);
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

/// Grade only the post-cue continuation (`generated_continuation`) after `supplied_cue_prefix`,
/// failing closed whenever `generated_continuation` has `0` non-whitespace characters (after
/// stripping any echoed `supplied_cue_prefix`) or `emitted_token_ids.is_empty()`, and never
/// crediting boilerplate words solely from `supplied_cue_prefix`.
#[must_use]
pub fn grade_continuation_after_cue<G: CategoryGrader + ?Sized>(
    grader: &G,
    spec: &CategoryWorldSpec,
    supplied_cue_prefix: &str,
    generated_continuation: &ModelObservation,
    tool_policy: ToolCreditPolicy,
) -> CategoryVerdict {
    let raw = generated_continuation.response_text.as_str();
    let stripped = if !supplied_cue_prefix.is_empty() {
        raw.strip_prefix(supplied_cue_prefix).unwrap_or_else(|| {
            let tc = supplied_cue_prefix.trim();
            if tc.is_empty() {
                raw
            } else {
                raw.trim_start().strip_prefix(tc).unwrap_or(raw)
            }
        })
    } else {
        raw
    };

    if stripped.trim().is_empty() || generated_continuation.emitted_token_ids.is_empty() {
        let termination = if generated_continuation.emitted_role_turn_leak() {
            TerminationVerdict::NextTurnRoleHallucination
        } else if matches!(
            generated_continuation.stop_reason,
            ObservedStopReason::MaxTokensCap { .. }
        ) {
            TerminationVerdict::CensoredMaxTokens
        } else {
            TerminationVerdict::PrematureStop { missing_blocks: 1 }
        };
        let scoreability = if matches!(termination, TerminationVerdict::CensoredMaxTokens) {
            Scoreability::CensoredAtCap
        } else {
            match spec {
                CategoryWorldSpec::Discourse(_) => Scoreability::ExactH0,
                CategoryWorldSpec::Reduction(r) => {
                    if matches!(
                        r.certificate,
                        Certificate::OpenRoute {
                            score_policy: OpenScorePolicy::UnscoredOpen,
                            ..
                        }
                    ) {
                        Scoreability::UnscoredOpenRoute
                    } else {
                        Scoreability::CertificateVerified
                    }
                }
            }
        };
        let expected = spec.expected_route();
        let observed = if expected == ExpectedRoute::FulfillDirect {
            ObservedRoute::OpenReasoningNoTool
        } else {
            ObservedRoute::FulfilledDirect
        };
        return CategoryVerdict {
            route: RouteVerdict::Mismatched { expected, observed },
            content: ContentVerdict::Failed {
                reason: ContentFailureKind::MissingExpectedValue,
            },
            contract: ContractVerdict::NotApplicable,
            termination,
            scoreability,
        };
    }

    let cont_obs = ModelObservation {
        response_text: stripped.to_owned(),
        ..generated_continuation.clone()
    };
    grader.grade_world(spec, &cont_obs, tool_policy)
}

/// Canonical deterministic `H = 0` implementation of [`CategoryGrader`].
#[derive(Debug, Clone, Copy, Default)]
pub struct StandardCategoryGrader;
