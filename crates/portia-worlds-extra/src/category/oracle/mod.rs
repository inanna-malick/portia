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
use serde::{Deserialize, Serialize};

pub const QWEN3_ENDOFTEXT_TOKEN_ID: u32 = 151_643;

pub const QWEN3_IM_START_TOKEN_ID: u32 = 151_644;

pub const QWEN3_IM_END_TOKEN_ID: u32 = 151_645;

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

impl ObservedStopReason {
    /// Classify a raw Qwen3 stop token and cap-censorship flag into a typed [`ObservedStopReason`].
    #[must_use]
    pub const fn from_qwen_stop_token(
        stop_token_id: Option<u32>,
        hit_max_tokens_cap: bool,
    ) -> Self {
        match stop_token_id {
            Some(QWEN3_IM_END_TOKEN_ID) => Self::MessageEndToken {
                token_id: QWEN3_IM_END_TOKEN_ID,
            },
            Some(QWEN3_ENDOFTEXT_TOKEN_ID) => Self::EndOfTextToken {
                token_id: QWEN3_ENDOFTEXT_TOKEN_ID,
            },
            Some(QWEN3_IM_START_TOKEN_ID) => Self::NextRoleTurnLeak {
                token_id: QWEN3_IM_START_TOKEN_ID,
            },
            Some(token_id) => {
                if hit_max_tokens_cap {
                    Self::MaxTokensCap { cap: token_id }
                } else {
                    Self::OtherStopToken { token_id }
                }
            }
            None => {
                if hit_max_tokens_cap {
                    Self::MaxTokensCap { cap: 0 }
                } else {
                    Self::TextOnlyUnspecified
                }
            }
        }
    }

    /// Bridge a JSON-RPC worker `"stop_reason"` wire tag (`"im_end_151645"`, `"endoftext_151643"`,
    /// `"im_start_151644"`, `"other_stop_token"`, `"length_cap_censored"`) into [`ObservedStopReason`].
    #[must_use]
    pub fn from_qwen_worker_stop(
        stop_reason: &str,
        raw_stop_token_id: Option<u32>,
        max_new_tokens: u32,
    ) -> Self {
        match stop_reason {
            "im_end_151645" => Self::MessageEndToken {
                token_id: raw_stop_token_id.unwrap_or(QWEN3_IM_END_TOKEN_ID),
            },
            "endoftext_151643" => Self::EndOfTextToken {
                token_id: raw_stop_token_id.unwrap_or(QWEN3_ENDOFTEXT_TOKEN_ID),
            },
            "im_start_151644" => Self::NextRoleTurnLeak {
                token_id: raw_stop_token_id.unwrap_or(QWEN3_IM_START_TOKEN_ID),
            },
            "length_cap_censored" => Self::MaxTokensCap {
                cap: max_new_tokens,
            },
            "other_stop_token" => Self::from_qwen_stop_token(raw_stop_token_id, false),
            _ => Self::from_qwen_stop_token(raw_stop_token_id, false),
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
                    token_id: QWEN3_TOOL_CALL_OPEN_TOKEN_ID | QWEN3_TOOL_CALL_CLOSE_TOKEN_ID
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
                    token_id: QWEN3_IM_START_TOKEN_ID
                }
                | ObservedStopReason::MessageEndToken {
                    token_id: QWEN3_IM_START_TOKEN_ID
                }
                | ObservedStopReason::EndOfTextToken {
                    token_id: QWEN3_IM_START_TOKEN_ID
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
