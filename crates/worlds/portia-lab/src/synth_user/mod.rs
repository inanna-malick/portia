//! Pure-Rust Simulated-User Coalgebra (`Cofree EnvResponseF`), Chat-Completion Transports
//! (`CodexExecChatTransport`, `HttpChatCompletionTransport`, `AutoOpenAiTransport`), and
//! Trajectory Coroner (`OpenAiCoronerDiagnosis`).

use anyhow::{bail, Context, Result};
use portia_core::{Mode, SessionInterruptReply, WriteConfirmReply};
use portia_runtime::EpisodeObservation;
use portia_runtime::{
    summarize_session_outcome, AskChitchatPolicy, AskWidgetKind, CaptureRequest, EpistemicDomainEnv,
    EpisodeConfig, EpisodeMachine, EpisodeYield, RunCompletionState, SessionResetPolicy,
    SessionRunError, SessionSummaryReceipt, StdioQwenWorkerClient,
};
use portia_worlds_extra::rust_ast::spec::{
    CleanroomRustHyloSpec, DialogicCodingAffordance, RustDomain, RustFixture, ScenarioLanguage,
};
use portia_sql::session::{strip_markdown_code_fence, DriverObservation};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::io::Write;
use std::process::Stdio;
use std::time::Duration;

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

/// Default process-wide concurrency cap (`3` permits) for live `codex exec` subprocesses.
pub const DEFAULT_CODEX_CONCURRENCY: usize = 3;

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

/// Closed chat-message speaker role (`system`, `user`, or `assistant`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    #[serde(alias = "developer")]
    System,
    User,
    Assistant,
}

/// Single OpenAI-compatible chat message (`system`, `user`, or `assistant`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

impl ChatMessage {
    #[must_use]
    pub fn new(role: ChatRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }

    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self::new(ChatRole::System, content)
    }

    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self::new(ChatRole::User, content)
    }

    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(ChatRole::Assistant, content)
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
