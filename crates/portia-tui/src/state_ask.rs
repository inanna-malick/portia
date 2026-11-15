//! Causal `Mode::Ask` interaction classification (`StewardPermissionChoice`, `MultiSelect`,
//! `ConversationalClarify`) and coroutine step effects for [`TwoPaneTuiState`].

use super::state::{InteractionItem, TwoPaneTuiState};
use portia_core::Mode;
use portia_sql::{
    resolve_ask_interaction_mode, summarize_candidate_row_choice, AskInteractionMode,
    AskObservationState, CoroutineStepEffect, ReadObservation,
};

struct TaskAskObservationState {
    saw_steward_ask_row: bool,
    latest_multirow_choices: Option<Vec<String>>,
    latest_read_rows: Vec<Vec<serde_json::Value>>,
    has_task_db_read: bool,
}

impl TwoPaneTuiState {
    #[must_use]
    pub fn has_pending_steward_ask_row(&self) -> bool {
        self.resolve_task_ask_observation_state(usize::MAX)
            .saw_steward_ask_row
    }

    fn resolve_task_ask_observation_state(&self, turn_index: usize) -> TaskAskObservationState {
        let mut task_start_idx = 0usize;
        let mut session_fallback_rows: Vec<Vec<serde_json::Value>> =
            self.session_preview_rows.clone();

        for (idx, item) in self.interactions.iter().enumerate() {
            match item {
                InteractionItem::UserPrompt {
                    turn_index: p_idx, ..
                } => {
                    if *p_idx > turn_index {
                        break;
                    }
                    task_start_idx = idx;
                }
                InteractionItem::Observation {
                    turn_index: obs_turn,
                    observation,
                } => {
                    if *obs_turn > turn_index {
                        break;
                    }
                    if observation.ok
                        && observation.mode == Mode::Read
                        && !observation.rows.is_empty()
                    {
                        session_fallback_rows.clone_from(&observation.rows);
                    }
                }
                InteractionItem::AssistantTurn {
                    turn_index: t_idx, ..
                } => {
                    if *t_idx > turn_index {
                        break;
                    }
                }
                InteractionItem::HarnessNote { .. } => {}
            }
        }

        let mut latest_steward_auth = portia_core::StewardAuthState::NotRequired;
        let mut latest_multirow_choices: Option<Vec<String>> = None;
        let mut latest_read_rows: Vec<Vec<serde_json::Value>> = Vec::new();
        let mut has_task_db_read = false;

        for item in &self.interactions[task_start_idx..] {
            match item {
                InteractionItem::Observation {
                    turn_index: obs_turn,
                    observation,
                } => {
                    if *obs_turn > turn_index {
                        break;
                    }
                    if observation.mode != Mode::Ask || *obs_turn < turn_index {
                        latest_steward_auth = observation.steward_auth;
                    }
                    if observation.ok && matches!(observation.mode, Mode::Probe | Mode::Read) {
                        has_task_db_read = true;
                        if observation.mode == Mode::Read {
                            latest_read_rows.clone_from(&observation.rows);
                            if self.candidate_disambiguation_enabled && observation.rows.len() >= 2
                            {
                                let choices: Vec<String> = observation
                                    .rows
                                    .iter()
                                    .take(6)
                                    .filter_map(|row| summarize_candidate_row_choice(row))
                                    .collect();
                                latest_multirow_choices = (choices.len() >= 2).then_some(choices);
                            } else {
                                latest_multirow_choices = None;
                            }
                        }
                    } else if *obs_turn < turn_index
                        && observation.ok
                        && observation.mode == Mode::Ask
                    {
                        latest_multirow_choices = None;
                    }
                }
                InteractionItem::AssistantTurn {
                    turn_index: t_idx, ..
                } => {
                    if *t_idx > turn_index {
                        break;
                    }
                }
                InteractionItem::UserPrompt { .. } | InteractionItem::HarnessNote { .. } => {}
            }
        }

        if latest_read_rows.is_empty() && !session_fallback_rows.is_empty() {
            latest_read_rows = session_fallback_rows;
        }

        TaskAskObservationState {
            saw_steward_ask_row: latest_steward_auth.requires_ask(),
            latest_multirow_choices,
            latest_read_rows,
            has_task_db_read,
        }
    }

    #[must_use]
    pub fn ask_interaction_mode(&self, question: &str) -> AskInteractionMode {
        self.classify_turn_ask_interaction_mode(usize::MAX, question)
    }

    #[must_use]
    pub fn classify_turn_ask_interaction_mode(
        &self,
        turn_index: usize,
        payload: &str,
    ) -> AskInteractionMode {
        let TaskAskObservationState {
            saw_steward_ask_row,
            latest_multirow_choices,
            latest_read_rows,
            has_task_db_read,
        } = self.resolve_task_ask_observation_state(turn_index);

        let (choices, read): (&[String], ReadObservation<'_>) =
            if self.candidate_disambiguation_enabled {
                let read = if has_task_db_read {
                    ReadObservation::ReadRowsObserved {
                        rows: latest_read_rows.as_slice(),
                    }
                } else {
                    ReadObservation::NoReadYet
                };
                (latest_multirow_choices.as_deref().unwrap_or(&[]), read)
            } else {
                (&[], ReadObservation::NoReadYet)
            };

        resolve_ask_interaction_mode(
            &AskObservationState {
                steward_ask_row_seen: saw_steward_ask_row,
                candidate_choices: choices,
                read,
            },
            payload,
        )
    }

    #[must_use]
    pub fn classify_coroutine_step_effect(
        &self,
        turn_index: usize,
        mode: Mode,
        payload: &str,
    ) -> CoroutineStepEffect {
        match mode {
            Mode::Probe | Mode::Read | Mode::Write => CoroutineStepEffect::AutoContinueDb,
            Mode::Result | Mode::Abstain => CoroutineStepEffect::YieldToPrompt,
            Mode::Ask => {
                let gui_mode = self.classify_turn_ask_interaction_mode(turn_index, payload);
                match gui_mode {
                    AskInteractionMode::StewardPermissionChoice { .. }
                    | AskInteractionMode::MultiSelect { .. } => {
                        CoroutineStepEffect::SuspendForGuiChoice {
                            lead_in_prose: payload.trim().to_string(),
                            gui_mode,
                        }
                    }
                    AskInteractionMode::ConversationalClarify => {
                        CoroutineStepEffect::YieldToPrompt
                    }
                }
            }
        }
    }
}
