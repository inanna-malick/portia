//! Dialogic `[MODE: ASK]` classification, `CoroutineStepEffect` routing, and
//! [`EpistemicDomainEnv`] implementation for [`LiveRustAstDailyDriver`].

use anyhow::Result;
use portia_core::relay::TypedTurnAction;
use portia_core::{Mode, StewardAuthState};
use portia_nursery::rust_ast_lens::RustAstHoleGrammarCartridge;
use portia_runtime::{EpistemicDomainEnv, TurnStepDisposition};
use portia_sql::session::{
    classify_ask_prompt_kind, ensure_none_of_above_escape_choice, extract_ask_interaction_mode,
    AskInteractionMode, AskPromptKind, CoroutineStepEffect, DriverObservation,
    NONE_OF_ABOVE_ENTER_TEXT_CHOICE,
};

use super::LiveRustAstDailyDriver;

impl LiveRustAstDailyDriver {
    /// Human-readable candidate choices for remaining `todo!("...")` holes in the module.
    pub fn remaining_hole_choices(&self) -> Vec<String> {
        self.remaining_todo_holes()
            .unwrap_or_default()
            .into_iter()
            .map(|h| format!("fn {} — todo!(\"{}\")", h.fn_name, h.intent_message))
            .collect()
    }

    /// Return whether any dialogic `[MODE: ASK]` affordance on the session remains pending.
    pub fn has_pending_dialogic_affordances(&self) -> bool {
        !self.session.asked_clarification
            || !self.session.requested_ecosystem_crate
            || !self.session.reviewed_scaffold_before_fanout
    }

    /// Determine the [`AskInteractionMode`] for `question` purely from AST session state and
    /// structured JSON widget syntax (`∀prompt`: zero `user_prompt` or `plan` peeking).
    pub fn classify_ask_interaction_mode(&self, question: &str) -> AskInteractionMode {
        if let Some(mode) = extract_ask_interaction_mode(question) {
            return mode;
        }
        if self.steward_auth.requires_ask()
            || classify_ask_prompt_kind(question) == AskPromptKind::Permission
        {
            return AskInteractionMode::StewardPermissionChoice {
                question: question.trim().to_string(),
                choices: vec![
                    "ALLOW — Approve Rust AST operation / ecosystem crate".to_string(),
                    "DENY  — Reject and cancel operation".to_string(),
                    NONE_OF_ABOVE_ENTER_TEXT_CHOICE.to_string(),
                ],
            };
        }
        let hole_choices = self.remaining_hole_choices();
        if self.session.probed_ast_outline && hole_choices.len() >= 2 {
            return AskInteractionMode::MultiSelect {
                question: question.trim().to_string(),
                choices: ensure_none_of_above_escape_choice(hole_choices),
            };
        }
        AskInteractionMode::ConversationalClarify
    }

    /// Classify a completed turn into its [`CoroutineStepEffect`] (`AutoContinueDb`,
    /// `SuspendForGuiChoice`, or `YieldToPrompt`) purely from `Mode` and AST observation state.
    pub fn classify_coroutine_step_effect(&self, mode: Mode, payload: &str) -> CoroutineStepEffect {
        match mode {
            Mode::Probe | Mode::Read | Mode::Write => CoroutineStepEffect::AutoContinueDb,
            Mode::Result | Mode::Abstain => CoroutineStepEffect::YieldToPrompt,
            Mode::Ask => {
                let gui_mode = self.classify_ask_interaction_mode(payload);
                match gui_mode {
                    AskInteractionMode::StewardPermissionChoice { .. }
                    | AskInteractionMode::MultiSelect { .. } => {
                        CoroutineStepEffect::SuspendForGuiChoice {
                            lead_in_prose: payload.trim().to_string(),
                            gui_mode,
                        }
                    }
                    AskInteractionMode::ConversationalClarify => CoroutineStepEffect::YieldToPrompt,
                }
            }
        }
    }
}

impl EpistemicDomainEnv for LiveRustAstDailyDriver {
    type Observation = DriverObservation;

    fn begin_new_task(&mut self) {
        LiveRustAstDailyDriver::begin_new_task(self);
    }

    fn reset_epistemic_session(&mut self) {
        self.begin_new_task();
        self.session.probed_ast_outline = false;
        self.session.inspected_fn_holes.clear();
        self.session.wipeout_diagnoses.clear();
    }

    fn state_version(&self) -> u64 {
        self.ast_version
    }

    fn steward_auth(&self) -> StewardAuthState {
        self.steward_auth
    }

    fn legal_modes(&self) -> Result<portia_core::LegalModeSet> {
        if !self.session.probed_ast_outline {
            return Ok(portia_core::LegalModeSet::new([
                Mode::Probe,
                Mode::Ask,
                Mode::Abstain,
            ]));
        }
        let holes_empty = self.remaining_todo_holes()?.is_empty();
        let mut modes = vec![Mode::Probe, Mode::Read, Mode::Ask];
        if !holes_empty {
            modes.push(Mode::Write);
        }
        if holes_empty {
            modes.push(Mode::Result);
        }
        modes.push(Mode::Abstain);
        Ok(portia_core::LegalModeSet::new(modes))
    }

    fn payload_grammar_spec(&self, mode: Mode) -> Result<portia_core::GrammarCartridgeSpec> {
        let mut hole_cart = self.session.hole_grammar_cartridge();
        if matches!(mode, Mode::Probe | Mode::Read) && hole_cart.hole_fn_names.is_empty() {
            hole_cart = RustAstHoleGrammarCartridge::new(
                self.session
                    .spec
                    .todo_holes
                    .iter()
                    .map(|h| h.fn_name.clone())
                    .collect(),
                hole_cart.approved_crate_name,
            );
        }
        Ok(hole_cart.span_grammar_cartridge_spec(mode))
    }

    fn classify_step_disposition(&self, mode: Mode, payload: &str) -> TurnStepDisposition {
        self.classify_coroutine_step_effect(mode, payload).into()
    }

    fn execute_action(
        &mut self,
        action: &TypedTurnAction,
        ask_callback: &mut dyn FnMut(&str) -> Result<String>,
    ) -> DriverObservation {
        self.execute_typed_action(action, ask_callback)
    }

    fn chitchat_ask_observation(&self, ui_turn_index: usize) -> DriverObservation {
        DriverObservation::ok_ask(
            format!("chitchat-{ui_turn_index:04}"),
            self.ast_version,
            self.fn_versions.clone(),
            Vec::new(),
            Vec::new(),
            0,
            None,
            None,
            self.steward_auth,
        )
        .with_chat_continuation(true)
    }
}
