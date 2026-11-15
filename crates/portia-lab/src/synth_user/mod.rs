//! Pure-Rust Simulated-User Coalgebra (`Cofree EnvResponseF`) for Coding-Agent (`RustAstHylo`)
//! and Relational (`SqlSteward`) Generator & Nursery Runs.
//!
//! Uses an external chat model (e.g., OpenAI `/v1/chat/completions` via [`ChatCompletionTransport`])
//! or a deterministic offline coalgebra strictly on the **environment / simulated-user side**
//! (`0` SFT weight distillation into the under-test trunk) to:
//! 1. Generate realistic pair-programming opening prompts (underspecified invariants, casual SRE
//!    requests, ecosystem crate affordances) for any [`ScenarioCoordinate`], and
//! 2. Answer `[MODE: ASK]` turns across dialogic coding affordances (`ClarifyUnderspecifiedInvariant`,
//!    `RequestEcosystemCrate`, `ReviewScaffoldBeforeFanout`), candidate disambiguation, mid-flight
//!    read-only pivots (`MidFlightIntentPivotToReadOnlyM3`), and Steward `ALLOW`/`DENY` permission
//!    choices while driving [`portia_runtime::EpistemicDomainEnv`].

use anyhow::{bail, Context, Result};
use portia_core::{CartridgeBank, Mode, PenOwner};
use portia_nursery::nursery_scenario::{
    AppType, CleanroomRustHyloSpec, DialogicCodingAffordance, DomainSkin, ScenarioCoordinate,
    ScenarioLanguage, SqlStewardCoordinateVocabulary, UnifiedScenarioTrapModifier,
};
use portia_nursery::roguelite_lattice::{
    generate_identifier_swarm, CollisionLocus, StewardAgendaStep,
};
use portia_runtime::{
    summarize_session_outcome, AskChitchatPolicy, CaptureRequest, EpisodeConfig, EpisodeMachine,
    EpisodeYield, EpistemicDomainEnv, RunCompletionState, SessionResetPolicy, SessionRunError,
    SessionSummaryReceipt, StdioQwenWorkerClient,
};
use portia_sql::session::{
    classify_ask_prompt_kind, parse_ask_user_reply_for_kind, strip_markdown_code_fence,
    AskDecision, AskPromptKind, AskUserReply, DriverObservation,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Concrete [`portia_runtime::SessionEvent`] instantiated over [`DriverObservation`].
pub type SessionEvent = portia_runtime::SessionEvent<DriverObservation>;

/// Default OpenAI API base URL when `$OPENAI_BASE_URL` is unset.
pub const DEFAULT_OPENAI_BASE_URL: &str = "https://api.openai.com/v1";

/// Default OpenAI chat model for simulated-user generation when `$OPENAI_SYNTH_MODEL` is unset.
pub const DEFAULT_OPENAI_SYNTH_MODEL: &str = "gpt-5-mini";

/// Default Codex subscription model for 3-stance SQL simulated-user beam trees (`--synth-user luna`).
pub const DEFAULT_CODEX_LUNA_MODEL: &str = "gpt-6-luna";

/// Generous default completion token budget (`4096`) so reasoning models (`gpt-5*`, `gpt-6*`, `o3*`, `o4*`)
/// never exhaust completion headroom inside hidden reasoning tokens and return empty `content`.
pub const DEFAULT_OPENAI_MAX_COMPLETION_TOKENS: usize = 4096;

/// Default per-request `curl --max-time` timeout in seconds.
pub const DEFAULT_CURL_TIMEOUT_SECS: u64 = 60;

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

/// Pragmatic user stance evaluated at each branching node of a 3-stance synthetic-user beam tree.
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

/// Structured 3-stance candidate user utterances sampled in a single `gpt-6-luna` turn before
/// collapsing the chosen branch back down to a plain assistant message in `luna_history`.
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

/// Configuration for the collapsed-history SQL beam-tree runner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchingBeamConfig {
    /// Number of pragmatic stances (`1..=3`) evaluated per active parent node (`1` runs linear `N = 1` mode).
    pub branch_factor: usize,
    /// Optional per-depth beam cap (`None` = unpruned full `3^d` tree; `Some(k)` caps surviving nodes per depth).
    pub beam_width: Option<usize>,
    /// Maximum user-turn depth (`0..max_user_turns`).
    pub max_user_turns: usize,
    /// Maximum Qwen OODA steps (`PROBE`/`READ`/`ASK`/`WRITE`/`RESULT`/`ABSTAIN`) per user turn.
    pub max_agent_steps_per_user_turn: usize,
    /// Hard safety ceiling on total explored branch nodes across the episode (default `750`).
    pub max_total_nodes: usize,
    /// Number of concurrent `gpt-6-luna` sampling workers per tree level via `std::thread::scope` (default `8`).
    pub luna_concurrency: usize,
}

impl Default for BranchingBeamConfig {
    fn default() -> Self {
        Self {
            branch_factor: 3,
            beam_width: None,
            max_user_turns: 6,
            max_agent_steps_per_user_turn: 6,
            max_total_nodes: 750,
            luna_concurrency: 8,
        }
    }
}

/// Exact Pretrain-LOTL wire chunk stored per beam node so `worker.reset_session()` +
/// `prefill_chunk_typed` reconstructs Qwen's exact KV + DeltaNet state when switching branches.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireReplayChunk {
    pub bank: CartridgeBank,
    pub pen: PenOwner,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inferred_mode: Option<Mode>,
    pub raw_text: String,
}

/// Structured multi-table SQLite schema + seed data payload generated by `gpt-6-luna` (`--dynamic-schemas`).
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

/// Injectable chat-completion transport so production generator runs hit `$OPENAI_BASE_URL/chat/completions`
/// or `codex exec` while tests verify full multi-turn `EpistemicDomainEnv` trajectories offline with zero network I/O.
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
pub struct SynthUserTurnContext<'a> {
    pub coordinate: &'a ScenarioCoordinate,
    pub turn_index: usize,
    pub opening_prompt: &'a str,
    pub ask_question: &'a str,
}

/// Simulated-user coalgebra (`Cofree EnvResponseF`) pairing opening task generation, stateful
/// `[MODE: ASK]` replies, and multi-wave REPL follow-up prompts across coding-agent
/// (`LiveRustAstDailyDriver`) and SQL (`LiveSqlSessionDriver`) runs.
pub trait SynthUserEnv {
    /// Synthesize the initial user request for `coordinate` (without leaking hidden ground-truth rows or Rust bodies).
    fn opening_prompt(&mut self, coordinate: &ScenarioCoordinate) -> Result<String>;

    /// Reply to an agent `[MODE: ASK]` question at `ctx.turn_index` according to the hidden scenario agenda.
    fn answer_ask(&mut self, ctx: &SynthUserTurnContext<'_>) -> Result<String>;

    /// Synthesize a stateful REPL Turn-2+ follow-up, refinement, or post-condition verification question
    /// on top of `prior_events` without resetting the under-test model's KV cache.
    fn followup_prompt(
        &mut self,
        coordinate: &ScenarioCoordinate,
        prior_events: &[SessionEvent],
    ) -> Result<String>;

    /// Reset per-episode conversation state before starting a fresh trajectory.
    fn reset_episode(&mut self) {}
}

/// 3-stance branching extension of [`SynthUserEnv`] sampling `[DirectCooperative, CurveballOrConstraintShift,
/// MessyUnderspecifiedOrChitchat]` user utterances at each node of a collapsed-history SQL beam tree.
pub trait ThreeStanceSynthUserEnv: SynthUserEnv {
    fn sample_three_stance_candidates(
        &mut self,
        coordinate: &ScenarioCoordinate,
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
mod transport_curl;

pub use self::deterministic_env::*;
pub use self::domain_grounding::{
    deterministic_sql_requested_balance, deterministic_sql_target_slug,
    validate_opening_prompt_no_leakage,
};
pub(in crate::synth_user) use self::domain_grounding::{
    domain_skin_operator_brief, format_rust_affordance_agenda, language_display_name,
    normalize_reply_for_enforced_decision, resolve_sql_steward_ask_directive,
};
pub use self::episode_runner::*;
pub use self::openai_env::*;
pub use self::transport_codex::*;
pub use self::transport_curl::*;
