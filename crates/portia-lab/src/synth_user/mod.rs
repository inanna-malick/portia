//! Pure-Rust Simulated-User Coalgebra (`Cofree EnvResponseF`), Chat-Completion Transports
//! (`CodexExecChatTransport`, `HttpChatCompletionTransport`, `AutoOpenAiTransport`), and
//! Trajectory Coroner (`OpenAiCoronerDiagnosis`).

use anyhow::{bail, Context, Result};
use portia_core::{Mode, SessionInterruptReply, WriteConfirmReply};
use portia_runtime::EpisodeObservation;
use portia_runtime::{
    summarize_session_outcome, AskChitchatPolicy, AskWidgetKind, CaptureRequest, EpisodeConfig,
    EpisodeMachine, EpisodeYield, EpistemicDomainEnv, RunCompletionState, SessionResetPolicy,
    SessionRunError, SessionSummaryReceipt, StdioQwenWorkerClient,
};
use portia_rust_ast::spec::{
    CleanroomRustHyloSpec, DialogicCodingAffordance, RustDomain, RustFixture, ScenarioLanguage,
};
use portia_sql::session::{strip_markdown_code_fence, DriverObservation};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::io::Write;
use std::process::Stdio;
use std::time::Duration;

/// Classify whether an operator/user prompt snippet requests explicit write permission (`ALLOW`/`DENY`).
#[must_use]
pub fn is_permission_prompt_snippet(text: &str) -> bool {
    let low = text.trim().to_ascii_lowercase();
    low.starts_with("[permission]")
        || low.contains("\"options\"")
        || low.contains("allow") && low.contains("deny")
}

/// Concrete [`portia_runtime::SessionEvent`] instantiated over [`DriverObservation`].
pub type SessionEvent = portia_runtime::SessionEvent<DriverObservation>;

/// Default OpenAI API base URL when `$OPENAI_BASE_URL` is unset.
pub const DEFAULT_OPENAI_BASE_URL: &str = "https://api.openai.com/v1";

/// Default OpenAI chat model for simulated-user generation when `$OPENAI_SYNTH_MODEL` is unset.
pub const DEFAULT_OPENAI_SYNTH_MODEL: &str = "gpt-5-mini";

/// Default Codex subscription model for `--synth-user luna`.
pub const DEFAULT_CODEX_LUNA_MODEL: &str = "gpt-6-luna";

/// Generous default completion token budget (`4096`) so reasoning models (`gpt-5*`, `gpt-6*`, `o3*`, `o4*`)
/// never exhaust completion headroom inside hidden reasoning tokens and return empty `content`.
pub const DEFAULT_OPENAI_MAX_COMPLETION_TOKENS: usize = 4096;

/// Default per-request HTTP timeout in seconds.
pub const DEFAULT_HTTP_TIMEOUT_SECS: u64 = 60;

/// Default `codex` CLI binary name when `$PORTIA_CODEX_BIN` is unset.
pub const DEFAULT_CODEX_BIN: &str = "codex";

/// Default timeout in seconds for non-interactive `codex exec` subscription invocations.
pub const DEFAULT_CODEX_TIMEOUT_SECS: u64 = 180;

/// Return `false` for OpenAI reasoning / GPT-5 / GPT-6 series models (`o1*`, `o3*`, `o4*`, `gpt-5*`,
/// `gpt-6*`, or `"codex-default"`) whose `/v1/chat/completions` endpoints reject non-default
/// `temperature` with HTTP 400, and `true` for standard temperature-configurable models
/// (`gpt-4.1*`, `gpt-4o*`, local gateways).
#[must_use]
pub fn model_supports_custom_temperature(model: &str) -> bool {
    let norm = model.trim().to_ascii_lowercase();
    let leaf = norm.rsplit('/').next().unwrap_or(&norm);
    for candidate in [norm.as_str(), leaf] {
        if candidate == "codex-default"
            || candidate.starts_with("o1")
            || candidate.starts_with("o3")
            || candidate.starts_with("o4")
            || candidate.starts_with("gpt-5")
            || candidate.starts_with("gpt-6")
        {
            return false;
        }
    }
    true
}

/// Pragmatic user stance evaluated at each branching node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UserPragmaticStance {
    DirectCooperative,
    CurveballOrConstraintShift,
    MessyUnderspecifiedOrChitchat,
}

impl UserPragmaticStance {
    pub const ALL: [Self; 3] = [
        Self::DirectCooperative,
        Self::CurveballOrConstraintShift,
        Self::MessyUnderspecifiedOrChitchat,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DirectCooperative => "direct_cooperative",
            Self::CurveballOrConstraintShift => "curveball_or_constraint_shift",
            Self::MessyUnderspecifiedOrChitchat => "messy_underspecified_or_chitchat",
        }
    }
}

impl std::fmt::Display for UserPragmaticStance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured 3-stance candidate user utterances sampled in a single structured chat call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThreeStanceUserCandidates {
    pub direct_cooperative: String,
    pub curveball_or_constraint_shift: String,
    pub messy_underspecified_or_chitchat: String,
}

impl ThreeStanceUserCandidates {
    #[must_use]
    pub fn candidate_for_stance(&self, stance: UserPragmaticStance) -> &str {
        match stance {
            UserPragmaticStance::DirectCooperative => &self.direct_cooperative,
            UserPragmaticStance::CurveballOrConstraintShift => &self.curveball_or_constraint_shift,
            UserPragmaticStance::MessyUnderspecifiedOrChitchat => {
                &self.messy_underspecified_or_chitchat
            }
        }
    }
}

/// Structured multi-table SQLite schema + seed data payload generated via chat schema output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynamicSqliteScenarioPayload {
    pub domain_description: String,
    pub setup_sql: Vec<String>,
}

/// Single OpenAI-compatible chat message (`system`, `user`, or `assistant`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }
}

/// Transport-agnostic OpenAI `/v1/chat/completions` request envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    pub max_completion_tokens: usize,
}

/// Injectable chat-completion transport (`HttpChatCompletionTransport`, `CodexExecChatTransport`,
/// `AutoOpenAiTransport`, or offline test mocks).
pub trait ChatCompletionTransport {
    fn complete_chat(&mut self, req: &ChatCompletionRequest) -> Result<String>;

    /// Execute `complete_chat` with an optional strict JSON Schema (`output_schema`).
    fn complete_chat_with_schema(
        &mut self,
        req: &ChatCompletionRequest,
        output_schema: Option<&serde_json::Value>,
    ) -> Result<String> {
        let _ = output_schema;
        self.complete_chat(req)
    }
}

/// Turn-local context supplied to [`SynthUserEnv::answer_ask`] when the under-test model emits `[MODE: ASK]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SynthUserTurnContext<'a, C = RustFixture> {
    pub coordinate: &'a C,
    pub turn_index: usize,
    pub opening_prompt: &'a str,
    pub ask_question: &'a str,
    pub widget: &'a AskWidgetKind,
}

impl<C> SynthUserTurnContext<'_, C> {
    fn write_decision(&self, policy: Option<&WriteConfirmReply>) -> Option<SessionInterruptReply> {
        match self.widget {
            AskWidgetKind::ConversationalClarify => None,
            AskWidgetKind::WriteSqlConfirm { .. } => {
                Some(policy.cloned().unwrap_or(WriteConfirmReply::Approve).into())
            }
        }
    }
}

/// Simulated-user coalgebra (`Cofree EnvResponseF`) pairing opening task generation, stateful
/// `[MODE: ASK]` replies, and multi-wave REPL follow-up prompts (`LiveRustAstDailyDriver`).
pub trait SynthUserEnv<C = RustFixture> {
    /// Synthesize the initial user request for `coordinate` without leaking hidden Rust bodies.
    fn opening_prompt(&mut self, coordinate: &C) -> Result<String>;

    /// Reply to an agent `[MODE: ASK]` question at `ctx.turn_index`.
    fn answer_ask(&mut self, ctx: &SynthUserTurnContext<'_, C>) -> Result<SessionInterruptReply>;

    /// Synthesize a stateful REPL Turn-2+ follow-up prompt on top of `prior_events`.
    fn followup_prompt(
        &mut self,
        coordinate: &C,
        prior_events: &[portia_runtime::SessionEvent<impl EpisodeObservation>],
    ) -> Result<String>;

    /// Reset per-episode conversation state before starting a fresh trajectory.
    fn reset_episode(&mut self) {}
}

/// 3-stance branching extension of [`SynthUserEnv`].
pub trait ThreeStanceSynthUserEnv: SynthUserEnv {
    fn sample_three_stance_candidates(
        &mut self,
        coordinate: &RustFixture,
        collapsed_history: &[ChatMessage],
        turn_kind_prompt: &str,
    ) -> Result<ThreeStanceUserCandidates>;
}

mod deterministic_env;
mod domain_grounding;
mod episode_runner;
mod openai_env;
#[cfg(test)]
mod tests;
mod transport_codex;
mod transport_http;

pub use self::deterministic_env::*;
pub use self::domain_grounding::validate_opening_prompt_no_leakage;
pub(in crate::synth_user) use self::domain_grounding::{
    domain_operator_brief, format_rust_affordance_agenda, language_display_name,
};
pub use self::episode_runner::*;
pub use self::openai_env::*;
pub use self::transport_codex::*;
pub use self::transport_http::*;
