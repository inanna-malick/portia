//! Non-blocking, resumable OODA SQL coroutine engine for `ManagedSqlSubagent`
//! backed by [`portia_runtime::EpisodeMachine`].

use super::gui_form::{
    resolve_idle_task_input, resolve_suspended_ask_input, SuspendedAskResolution,
};
use super::subagent::ManagedSqlSubagent;
use super::types::{
    MessageSubagentArgs, PendingOodaTask, SubagentRunState, SuspendedAskState,
};
use crate::tui::InteractionItem;
use crate::worker::session_engine::sync_sql_driver_to_tui_open;
use anyhow::Result;
use portia_runtime::{
    AskChitchatPolicy, CaptureRequest, EpisodeConfig, EpisodeMachine, EpisodeStreamEvent,
    EpisodeYield, SessionResetPolicy,
};
use serde_json::Value;

impl ManagedSqlSubagent {
    /// Drive a new task (`Idle`) or resolve a paused `[MODE: ASK]` `gui_form` (`AwaitingAskReply`).
    pub fn send_message(&mut self, args: MessageSubagentArgs) -> Result<Value> {
        let state = std::mem::take(&mut self.state);
        match state {
            SubagentRunState::Idle => {
                let start = resolve_idle_task_input(self.agent_id.as_str(), &args)?;
                self.begin_new_ooda_task(&start.prompt, start.max_turns)
            }
            SubagentRunState::AwaitingAskReply(suspended) => {
                match resolve_suspended_ask_input(&suspended, &args) {
                    Ok(SuspendedAskResolution::CancelTurn) => {
                        self.cancel_suspended_ask_task(suspended)
                    }
                    Ok(SuspendedAskResolution::SubmitWireReply(wire_reply)) => {
                        self.resume_suspended_ask_task(suspended, &wire_reply, args.max_turns)
                    }
                    Err(validation_err) => {
                        self.state = SubagentRunState::AwaitingAskReply(suspended);
                        Err(validation_err)
                    }
                }
            }
        }
    }

    fn begin_new_ooda_task(
        &mut self,
        user_prompt: &str,
        max_turns_override: Option<usize>,
    ) -> Result<Value> {
        let max_turns = max_turns_override.unwrap_or(self.default_max_turns).max(1);
        let db_version_before = self.driver.db_version();
        let reset_kv = self.needs_session_reset;
        if reset_kv {
            self.clear_kv_tracking();
        }
        let base_ui_turn_index = self.next_interaction_turn_index();
        sync_sql_driver_to_tui_open(&self.driver, &mut self.tui_state);
        self.tui_state.interactions.push(InteractionItem::UserPrompt {
            turn_index: base_ui_turn_index,
            schema_header: String::new(),
            user_text: user_prompt.trim().to_string(),
        });

        let config = EpisodeConfig {
            max_turns,
            max_tokens_per_turn: 512,
            reset_policy: if reset_kv {
                SessionResetPolicy::ResetModelAndEnvSession
            } else {
                SessionResetPolicy::PreserveWarmSessionKv
            },
            ask_chitchat_policy: AskChitchatPolicy::AlwaysSuspendAsk,
            capture: CaptureRequest::none(),
            base_ui_turn_index,
        };
        let task = PendingOodaTask {
            machine: EpisodeMachine::new(user_prompt, config),
            db_version_before,
            recorded_span_cursor: 0,
            synced_event_cursor: 0,
            task_mounted_banks: Vec::new(),
        };
        self.needs_session_reset = false;
        self.task_count += 1;
        self.drive_ooda_task_loop(task)
    }

    fn resume_suspended_ask_task(
        &mut self,
        mut suspended: Box<SuspendedAskState>,
        wire_reply: &str,
        max_turns_override: Option<usize>,
    ) -> Result<Value> {
        let tui_state = &mut self.tui_state;
        if let Err(err) = suspended.task.machine.resume_ask_reply_with(
            &mut self.driver,
            &mut self.worker,
            wire_reply,
            |ev| {
                if let EpisodeStreamEvent::TurnExecuted { ui_turn_index, event, .. } = ev {
                    tui_state.interactions.push(InteractionItem::Observation {
                        turn_index: ui_turn_index,
                        observation: event.observation.clone(),
                    });
                }
            },
        ) {
            if suspended.task.machine.is_awaiting_ask() {
                self.state = SubagentRunState::AwaitingAskReply(suspended);
                return Err(err);
            }
            return self.abort_failed_task(err);
        }
        self.sync_episode_progress(&mut suspended.task);
        if let Some(max_turns) = max_turns_override {
            suspended.task.machine.set_max_turns(max_turns);
        }
        self.drive_ooda_task_loop(suspended.task)
    }

    fn drive_ooda_task_loop(&mut self, mut task: PendingOodaTask) -> Result<Value> {
        let tui_state = &mut self.tui_state;
        let step_res = task.machine.poll_step_with(
            &mut self.driver,
            &mut self.worker,
            None,
            |ev| match ev {
                EpisodeStreamEvent::TurnGenerated {
                    ui_turn_index,
                    completed,
                    ..
                } => {
                    let ok = portia_core::relay::verify_single_pen_schedule(&completed.spans).is_ok();
                    tui_state.interactions.push(InteractionItem::AssistantTurn {
                        turn_index: ui_turn_index,
                        mode: completed.mode,
                        route: completed.route,
                        plan: completed.plan.clone(),
                        payload: completed.payload.clone(),
                        single_pen_verified: crate::tui::PenScheduleVerification::from_check(ok),
                    });
                }
                EpisodeStreamEvent::TurnExecuted {
                    ui_turn_index,
                    event,
                    ..
                } => {
                    tui_state.interactions.push(InteractionItem::Observation {
                        turn_index: ui_turn_index,
                        observation: event.observation.clone(),
                    });
                }
                _ => {}
            },
        );
        self.sync_episode_progress(&mut task);

        match step_res {
            Ok(EpisodeYield::AwaitingAsk {
                ui_turn_index,
                completed_turn,
                ..
            }) => Ok(self.suspend_on_ask_turn(task, *completed_turn, ui_turn_index)),
            Ok(EpisodeYield::Finished { .. }) => {
                let terminated_cleanly = task
                    .machine
                    .events()
                    .last()
                    .is_some_and(|e| {
                        matches!(e.mode, portia_core::Mode::Result | portia_core::Mode::Abstain)
                    });
                if !terminated_cleanly
                    || task.machine.events().len() > task.machine.max_turns()
                {
                    self.needs_session_reset = true;
                }
                self.finalize_completed_task(task, false, None)
            }
            Err(err) => self.abort_failed_task(err),
        }
    }
}
