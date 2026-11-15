//! Prompt-blind (`∀prompt`) `EpistemicDomainEnv` coalgebra, `EpisodeObservation` contract,
//! interactive `Ask` widget/step dispositions, and fail-closed `CachedTurnGrammar`.

use crate::wire_chunks::ObservationWireChunk;
use anyhow::Result;
use portia_core::relay::TypedTurnAction;
use portia_core::{
    GrammarCartridgeSpec, LegalModeSet, Mode, NonEmptyLiterals, PayloadGrammarAutomaton,
    StewardAuthState,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Ground-truth interactive widget classification for a `[MODE: ASK]` turn, shared across
/// SQL (`LiveSqlSessionDriver`), Rust AST (`LiveRustAstDailyDriver`), TUI, and MCP `gui_form`s
/// with zero `portia-cli` dependency.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AskWidgetKind {
    ConversationalClarify,
    StewardPermissionChoice {
        question: String,
        choices: Vec<String>,
    },
    MultiSelect {
        question: String,
        choices: Vec<String>,
    },
}

impl AskWidgetKind {
    #[must_use]
    pub const fn slug(&self) -> &'static str {
        match self {
            Self::ConversationalClarify => "conversational_clarify",
            Self::StewardPermissionChoice { .. } => "steward_permission_choice",
            Self::MultiSelect { .. } => "multi_select",
        }
    }
}

/// Explicit policy governing how conversational chitchat `[MODE: ASK]` turns behave (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum AskChitchatPolicy {
    /// Interactive CLI / REPL / TUI default: a conversational chitchat `Mode::Ask` (`YieldToPrompt`)
    /// records a terminal `is_chat_continuation` observation and yields back to the user prompt.
    #[default]
    YieldChitchatToPrompt,
    /// External coroutine / MCP JSON-RPC mode: every `Mode::Ask` turn (including `ConversationalClarify`)
    /// suspends via `EpisodeYield::AwaitingAsk` so the caller can supply a reply in the same warm task.
    AlwaysSuspendAsk,
}

/// Exhaustive step disposition of a completed assistant turn (`Free TurnStepDisposition ()`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TurnStepDisposition {
    /// `Mode::Probe | Mode::Read | Mode::Write`: execute domain action, prefill `<tool_response>`, continue OODA loop.
    AutoContinueDb,
    /// `Mode::Ask` requiring a Steward permission or candidate-selection reply before `<tool_response>` prefill.
    SuspendForAsk {
        lead_in_prose: String,
        widget: AskWidgetKind,
    },
    /// `Mode::Result | Mode::Abstain`, or conversational chitchat `Mode::Ask` yielding directly to the prompt.
    YieldToPrompt,
}

/// Domain-agnostic observation contract implemented by `DriverObservation` (in `portia-sql` /
/// `portia-lab`) so `EpisodeMachine`, `summarize_session_outcome`, and `emit_replay_spans_for_episode`
/// run identically across SQL and Rust AST environments without importing `portia-cli`.
pub trait EpisodeObservation: Clone + std::fmt::Debug {
    fn event_id(&self) -> &str;
    fn mode(&self) -> Mode;
    fn is_ok(&self) -> bool;
    fn error_message(&self) -> Option<&str>;
    fn rows_affected(&self) -> usize;
    fn has_ask_reply(&self) -> bool;
    fn is_chat_continuation(&self) -> bool;
    fn format_wire_chunk(&self) -> Result<ObservationWireChunk>;
}

/// Prompt-blind (`∀prompt` Free Theorem) coalgebra unifying external epistemic environments
/// (`LiveSqlSessionDriver`, `LiveRustAstDailyDriver`, and deterministic test harnesses).
///
/// `user_prompt` never enters any method signature on this trait, structurally forbidding
/// prompt-peeking regex heuristics inside `H = 0` legal-mode or grammar construction.
pub trait EpistemicDomainEnv {
    type Observation: EpisodeObservation;

    fn begin_new_task(&mut self);
    fn reset_epistemic_session(&mut self);
    fn state_version(&self) -> u64;
    fn steward_auth(&self) -> StewardAuthState {
        StewardAuthState::NotRequired
    }
    fn legal_modes(&self) -> Result<LegalModeSet>;
    fn payload_grammar_spec(&self, mode: Mode) -> Result<GrammarCartridgeSpec>;
    fn classify_step_disposition(&self, mode: Mode, payload: &str) -> TurnStepDisposition;
    fn execute_action(
        &mut self,
        action: &TypedTurnAction,
        ask_callback: &mut dyn FnMut(&str) -> Result<String>,
    ) -> Self::Observation;
    /// Construct the terminal observation for a conversational `Mode::Ask` turn that yields
    /// directly back to an interactive REPL/TUI prompt (`is_chat_continuation() == true`).
    fn chitchat_ask_observation(&self, ui_turn_index: usize) -> Self::Observation;
}

/// Route-correct empty-payload grammar returned if a sealed mode's grammar is ever queried
/// directly: emits only `"\n</sql>"` or `"\n</to_user>"`, which `RelayMachine` rejects as a
/// typed `BoundaryViolation` (never `Unconstrained`).
#[must_use]
pub fn sealed_mode_empty_payload_spec(mode: Mode) -> GrammarCartridgeSpec {
    GrammarCartridgeSpec::LiteralSet(NonEmptyLiterals::from_nonempty(
        format!("\n{}", mode.route_tag().close_tag()),
        std::iter::empty(),
    ))
}

/// Prompt-blind (`∀prompt`) per-turn grammar cache pre-validated before any token of the turn
/// is sampled, guaranteeing an environment error never falls open to `Unconstrained`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedTurnGrammar {
    pub legal_modes: LegalModeSet,
    specs_by_mode: BTreeMap<Mode, GrammarCartridgeSpec>,
}

impl CachedTurnGrammar {
    /// Pre-compute and validate all legal mode payload grammars upfront (`∀prompt`-parametric,
    /// fail-closed) before a single token is generated.
    pub fn new<E: EpistemicDomainEnv + ?Sized>(env: &E) -> Result<Self> {
        let legal_modes = env.legal_modes()?;
        let mut specs_by_mode = BTreeMap::new();
        for &mode in legal_modes.as_slice() {
            let spec = env.payload_grammar_spec(mode)?;
            specs_by_mode.insert(mode, spec);
        }
        Ok(Self {
            legal_modes,
            specs_by_mode,
        })
    }

    /// Construct directly from an explicit `LegalModeSet` and per-mode grammar map.
    #[must_use]
    pub fn from_parts(
        legal_modes: LegalModeSet,
        specs_by_mode: BTreeMap<Mode, GrammarCartridgeSpec>,
    ) -> Self {
        Self {
            legal_modes,
            specs_by_mode,
        }
    }

    #[must_use]
    pub fn specs_by_mode(&self) -> &BTreeMap<Mode, GrammarCartridgeSpec> {
        &self.specs_by_mode
    }
}

impl PayloadGrammarAutomaton for CachedTurnGrammar {
    fn legal_modes(&self) -> Vec<Mode> {
        self.legal_modes.as_slice().to_vec()
    }

    fn grammar_cartridge_spec(&self, mode: Mode) -> GrammarCartridgeSpec {
        self.specs_by_mode
            .get(&mode)
            .cloned()
            .unwrap_or_else(|| sealed_mode_empty_payload_spec(mode))
    }
}
