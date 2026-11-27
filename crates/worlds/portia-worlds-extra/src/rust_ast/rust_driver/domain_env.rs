//! Dialogic `[MODE: ASK]` classification, `CoroutineStepEffect` routing, and
//! [`EpistemicDomainEnv`] implementation for [`LiveRustAstDailyDriver`].

use super::{observation::AstTurnEffect, RustAstObservation};
use crate::rust_ast::rust_ast_lens::scenario::{AnsweredAffordance, RustAstSessionPhase};
use crate::rust_ast::rust_ast_lens::RustAstHoleGrammarCartridge;
use crate::rust_ast::spec::DialogicCodingAffordance;
use anyhow::Result;
use portia_core::relay::TypedTurnAction;
use portia_core::{Mode, WriteConfirmState};
use portia_runtime::AskWidgetKind;
use portia_runtime::{EpistemicDomainEnv, TurnStepDisposition};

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

    /// Return whether any dialogic `[MODE: ASK]` affordance configured on the session remains pending.
    pub fn has_pending_dialogic_affordances(&self) -> bool {
        self.session.spec.dialogic_affordances.iter().any(|aff| {
            let kind = match aff {
                DialogicCodingAffordance::ClarifyUnderspecifiedInvariant { .. } => {
                    AnsweredAffordance::Clarification
                }
                DialogicCodingAffordance::RequestEcosystemCrate { .. } => {
                    AnsweredAffordance::CrateRequest
                }
                DialogicCodingAffordance::ReviewScaffoldBeforeFanout { .. } => {
                    AnsweredAffordance::ScaffoldReview
                }
            };
            !self.session.answered.contains(&kind)
        })
    }
}

impl EpistemicDomainEnv for LiveRustAstDailyDriver {
    type Observation = RustAstObservation;
    type Error = anyhow::Error;

    fn begin_new_task(&mut self) {
        LiveRustAstDailyDriver::begin_new_task(self);
    }

    fn reset_epistemic_session(&mut self) {
        self.begin_new_task();
        self.session.phase = RustAstSessionPhase::Unprobed;
        self.session.inspected_fn_holes.clear();
        self.session.wipeout_diagnoses.clear();
    }

    fn state_version(&self) -> u64 {
        self.ast_version
    }

    fn write_confirm_state(&self) -> WriteConfirmState {
        self.write_confirm
    }

    fn legal_modes(&self) -> Result<portia_core::LegalModeSet> {
        match self.write_confirm {
            WriteConfirmState::OperatorVetoed => match self.session.phase {
                RustAstSessionPhase::Unprobed => {
                    Ok(portia_core::LegalModeSet::new([Mode::Probe, Mode::Abstain]))
                }
                RustAstSessionPhase::OutlineObserved => Ok(portia_core::LegalModeSet::new([
                    Mode::Probe,
                    Mode::Read,
                    Mode::Abstain,
                ])),
            },
            WriteConfirmState::Ready => match self.session.phase {
                RustAstSessionPhase::Unprobed => Ok(portia_core::LegalModeSet::new([
                    Mode::Probe,
                    Mode::Ask,
                    Mode::Abstain,
                ])),
                RustAstSessionPhase::OutlineObserved => {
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
            },
        }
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
        match mode {
            Mode::Probe | Mode::Read | Mode::Write => TurnStepDisposition::AutoContinueDb,
            Mode::Ask
                if self.session.phase == RustAstSessionPhase::OutlineObserved
                    && self.has_pending_dialogic_affordances() =>
            {
                TurnStepDisposition::SuspendForAsk {
                    lead_in_prose: payload.trim().into(),
                    widget: AskWidgetKind::ConversationalClarify,
                }
            }
            Mode::Result | Mode::Ask | Mode::Abstain => TurnStepDisposition::YieldToPrompt,
        }
    }

    fn execute_action(
        &mut self,
        action: &TypedTurnAction,
        ask_callback: &mut dyn FnMut(
            &str,
        ) -> std::result::Result<
            portia_core::SessionInterruptReply,
            portia_runtime::BoxedEnvError,
        >,
    ) -> RustAstObservation {
        self.execute_typed_action(action, &mut |q: &str| {
            ask_callback(q).map_err(anyhow::Error::from_boxed)
        })
    }

    fn chitchat_ask_observation(&self, ui_turn_index: usize) -> RustAstObservation {
        RustAstObservation {
            event_id: format!("chitchat-{ui_turn_index:04}"),
            mode: Mode::Ask,
            effect: AstTurnEffect::ChatContinuation,
            ast_version: self.ast_version,
            fn_versions: self.fn_versions.clone(),
        }
    }
}
