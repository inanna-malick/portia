//! Prompt-blind (`∀prompt`) `EpistemicDomainEnv<P>` coalgebra, `EpisodeObservation` contract,
//! interactive `Ask` widget/step dispositions, and fail-closed `CachedTurnGrammar` (`ADR-01`).

use crate::error::{BoxedEnvError, Result, RuntimeError};
pub use portia_core::{AskWidgetKind, EpisodeObservation, TurnStepDisposition};
use portia_core::relay::protocol::{QwenChatMlProtocol, WireProtocol};
use portia_core::{
    GrammarCartridgeSpec, LegalModeSet, Mode, NonEmptyLiterals, PayloadGrammarAutomaton,
    WriteConfirmState,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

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
    /// Prepare the turn's legal modes and per-mode payload grammars through a single environment
    /// entry point (`∀prompt`-parametric, fail-closed) so backends can discover schema state once.
    fn prepare_turn_legal_grammars(
        &self,
    ) -> std::result::Result<(LegalModeSet, BTreeMap<Mode, GrammarCartridgeSpec>), BoxedEnvError>
    where
        P::ModeId: From<Mode>,
    {
        let legal_modes = self.legal_modes().map_err(Into::into)?;
        let mut specs_by_mode = BTreeMap::new();
        for &mode in legal_modes.as_slice() {
            let spec = self
                .payload_grammar_spec(P::ModeId::from(mode))
                .map_err(Into::into)?;
            specs_by_mode.insert(mode, spec);
        }
        Ok((legal_modes, specs_by_mode))
    }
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
    legal_modes: LegalModeSet,
    specs_by_mode: BTreeMap<Mode, GrammarCartridgeSpec>,
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[error("turn preparation omitted the payload grammar for legal mode {mode:?}")]
pub struct MissingPayloadGrammar {
    pub mode: Mode,
}

impl CachedTurnGrammar {
    /// Pre-compute and validate all legal mode payload grammars upfront (`∀prompt`-parametric,
    /// fail-closed) through [`EpistemicDomainEnv::prepare_turn_legal_grammars`] before a single
    /// token is generated.
    pub fn new<E: EpistemicDomainEnv<QwenChatMlProtocol> + ?Sized>(env: &E) -> Result<Self> {
        let (legal_modes, specs_by_mode) = env
            .prepare_turn_legal_grammars()
            .map_err(RuntimeError::from_env_error)?;
        Self::from_parts(legal_modes, specs_by_mode)
    }

    /// Construct directly from an explicit `LegalModeSet` and per-mode grammar map.
    pub fn from_parts(
        legal_modes: LegalModeSet,
        specs_by_mode: BTreeMap<Mode, GrammarCartridgeSpec>,
    ) -> Result<Self> {
        for mode in legal_modes.as_slice() {
            if !specs_by_mode.contains_key(mode) {
                return Err(RuntimeError::from_env_error(MissingPayloadGrammar { mode: *mode }));
            }
        }
        Ok(Self {
            legal_modes,
            specs_by_mode,
        })
    }

    #[must_use]
    pub fn legal_mode_set(&self) -> &LegalModeSet {
        &self.legal_modes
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_legal_mode_requires_an_explicit_grammar_even_when_unconstrained() {
        let modes = LegalModeSet::new([Mode::Ask]);
        let err = CachedTurnGrammar::from_parts(modes.clone(), BTreeMap::new()).unwrap_err();
        assert_eq!(err.downcast_ref::<MissingPayloadGrammar>(), Some(&MissingPayloadGrammar { mode: Mode::Ask }));
        let grammar = CachedTurnGrammar::from_parts(modes, BTreeMap::from([
            (Mode::Ask, GrammarCartridgeSpec::Unconstrained),
        ])).unwrap();
        assert_eq!(grammar.grammar_cartridge_spec(Mode::Ask), GrammarCartridgeSpec::Unconstrained);
    }
}
