//! Prompt-blind (`∀prompt`) `EpistemicDomainEnv<P>` coalgebra, `EpisodeObservation` contract,
//! interactive `Ask` widget/step dispositions, and fail-closed `CachedTurnGrammar` (`ADR-01`).

use crate::error::{BoxedEnvError, Result, RuntimeError};
use crate::wire::ObservationWireChunk;
use portia_core::relay::protocol::{QwenChatMlProtocol, WireProtocol};
use portia_core::{
    GrammarCartridgeSpec, LegalModeSet, Mode, NonEmptyLiterals, PayloadGrammarAutomaton,
    WriteConfirmState,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Ground-truth interactive widget classification shared across SQL (`LiveSqlSessionDriver`),
/// Rust AST (`LiveRustAstDailyDriver`), TUI, and JSON-RPC sessions with zero `portia-cli` dependency.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AskWidgetKind {
    /// `[MODE: ASK]` conversational clarification (`<to_user>...</to_user>` -> free-text reply).
    ConversationalClarify,
    /// Out-of-context `[MODE: WRITE]` confirmation dock showing exact SQL (`Approve | Veto | Revise(note)`).
    WriteSqlConfirm { sql: String },
}

impl AskWidgetKind {
    #[must_use]
    pub const fn slug(&self) -> &'static str {
        match self {
            Self::ConversationalClarify => "conversational_clarify",
            Self::WriteSqlConfirm { .. } => "write_sql_confirm",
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
    /// External coroutine / JSON-RPC mode: every `Mode::Ask` turn (including `ConversationalClarify`)
    /// suspends via `EpisodeYield::AwaitingAsk` so the caller can supply a reply in the same warm task.
    AlwaysSuspendAsk,
}

/// Exhaustive step disposition of a completed assistant turn (`Free TurnStepDisposition ()`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TurnStepDisposition {
    /// `Mode::Probe | Mode::Read`, or `--yolo` `Mode::Write`: execute domain action, prefill `<tool_response>`, continue OODA loop.
    AutoContinueDb,
    /// Out-of-context `Mode::Write` confirmation (`WriteSqlConfirm`) or suspended `Mode::Ask` clarification.
    SuspendForAsk {
        lead_in_prose: String,
        widget: AskWidgetKind,
    },
    /// `Mode::Result | Mode::Abstain`, or conversational chitchat `Mode::Ask` yielding directly to the prompt.
    YieldToPrompt,
}

/// Domain-agnostic observation contract implemented by `DriverObservation` (`portia-sql`),
/// `RustAstObservation` (`portia-rust-ast`), and `ExoToolOutcome` (`portia-exo`).
pub trait EpisodeObservation<P: WireProtocol = QwenChatMlProtocol>:
    Clone + std::fmt::Debug
{
    fn event_id(&self) -> &str;
    fn mode(&self) -> P::ModeId;
    fn is_ok(&self) -> bool;
    fn error_message(&self) -> Option<&str>;
    fn rows_affected(&self) -> usize;
    fn has_ask_reply(&self) -> bool;
    fn is_chat_continuation(&self) -> bool;
    fn format_wire_chunk(&self) -> std::result::Result<ObservationWireChunk, BoxedEnvError>;
}

/// Prompt-blind (`∀prompt` Free Theorem) coalgebra unifying external epistemic environments
/// (`LiveSqlSessionDriver`, `LiveRustAstDailyDriver`, `Exo`, and deterministic test harnesses)
/// over protocol `P: WireProtocol` (defaulting to [`QwenChatMlProtocol`]).
///
/// `user_prompt` never enters any method signature on this trait, structurally forbidding
/// prompt-peeking regex heuristics inside `H = 0` legal-mode or grammar construction.
pub trait EpistemicDomainEnv<P: WireProtocol = QwenChatMlProtocol> {
    type Observation: EpisodeObservation<P>;
    type Error: Into<BoxedEnvError>;

    fn begin_new_task(&mut self);
    fn reset_epistemic_session(&mut self);
    fn state_version(&self) -> u64;
    fn write_confirm_state(&self) -> WriteConfirmState {
        WriteConfirmState::Ready
    }
    fn legal_modes(&self) -> std::result::Result<LegalModeSet, Self::Error>;
    fn payload_grammar_spec(
        &self,
        mode: P::ModeId,
    ) -> std::result::Result<GrammarCartridgeSpec, Self::Error>;
    fn classify_step_disposition(&self, mode: P::ModeId, payload: &str) -> TurnStepDisposition;
    fn execute_action(
        &mut self,
        action: &P::Action,
        ask_callback: &mut dyn FnMut(
            &str,
        ) -> std::result::Result<
            portia_core::SessionInterruptReply,
            BoxedEnvError,
        >,
    ) -> Self::Observation;
    /// Construct the terminal observation for a conversational `Ask` turn that yields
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
    pub fn new<E: EpistemicDomainEnv<QwenChatMlProtocol> + ?Sized>(env: &E) -> Result<Self> {
        let legal_modes = env.legal_modes().map_err(RuntimeError::from_env_error)?;
        let mut specs_by_mode = BTreeMap::new();
        for &mode in legal_modes.as_slice() {
            let spec = env
                .payload_grammar_spec(mode)
                .map_err(RuntimeError::from_env_error)?;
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
