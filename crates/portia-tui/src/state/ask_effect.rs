//! Out-of-context `[MODE: WRITE]` confirmation state inspection and coroutine step effects
//! for [`super::TwoPaneTuiState`].

use super::{InteractionItem, TwoPaneTuiState};
use crate::transcript::sql_highlight::strip_wire_route_tags;
use portia_core::{Mode, SessionWritePolicy, WriteConfirmState};
use portia_sql::{AskInteractionMode, CoroutineStepEffect};

impl TwoPaneTuiState {
    /// Return the active [`WriteConfirmState`] observed in the current task (resetting on each `UserPrompt`).
    #[must_use]
    pub fn latest_write_confirm_state(&self) -> WriteConfirmState {
        let mut state = WriteConfirmState::Ready;
        for item in &self.interactions {
            match item {
                InteractionItem::UserPrompt { .. } => {
                    state = WriteConfirmState::Ready;
                }
                InteractionItem::Observation { observation, .. } => {
                    state = observation.write_confirm;
                }
                InteractionItem::AssistantTurn { .. } | InteractionItem::HarnessNote { .. } => {}
            }
        }
        state
    }

    /// Classify the coroutine step effect of `mode` for transcript/trace rendering.
    #[must_use]
    pub fn classify_coroutine_step_effect(
        &self,
        _turn_index: usize,
        mode: Mode,
        payload: &str,
    ) -> CoroutineStepEffect {
        match mode {
            Mode::Probe | Mode::Read => CoroutineStepEffect::AutoContinueDb,
            Mode::Write => match self.write_policy {
                SessionWritePolicy::ReadOnly | SessionWritePolicy::YoloWrites { .. } => {
                    CoroutineStepEffect::AutoContinueDb
                }
                SessionWritePolicy::ConfirmWrites { .. } => {
                    CoroutineStepEffect::SuspendForGuiChoice {
                        lead_in_prose: String::new(),
                        gui_mode: AskInteractionMode::WriteSqlConfirm {
                            sql: strip_wire_route_tags(payload),
                        },
                    }
                }
            },
            Mode::Ask | Mode::Result | Mode::Abstain => CoroutineStepEffect::YieldToPrompt,
        }
    }
}
