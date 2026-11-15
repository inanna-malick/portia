//! Non-blocking, resumable OODA SQL coroutine engine for `ManagedSqlSession`
//! backed by [`portia_runtime::EpisodeMachine`].
//!
//! Enforces strict typestate method separation: `prompt` is valid ONLY in `SessionRunState::Idle`,
//! and `resume` is valid ONLY in `SessionRunState::AwaitingAskReply`.

use super::breakpoint::{resolve_suspended_ask_input, SuspendedAskResolution};
use super::session::ManagedSqlSession;
use super::types::{
    PendingOodaTask, PromptSessionArgs, ResumeSessionArgs, SessionRunState, SuspendedAskState,
};
use anyhow::{bail, Result};
use portia_core::Mode;
use portia_runtime::{
    AskChitchatPolicy, CaptureRequest, EpisodeConfig, EpisodeMachine, EpisodeStreamEvent,
    EpisodeYield, RunCompletionState, SessionResetPolicy, DEFAULT_MAX_TOKENS_PER_TURN,
};
use serde_json::Value;

impl ManagedSqlSession {
    /// Start a new SQL task (`session.prompt`). Valid ONLY when `self.state` is `Idle`.
    pub fn prompt(&mut self, args: PromptSessionArgs) -> Result<Value> {
        let state = std::mem::take(&mut self.state);
        match state {
            SessionRunState::Idle => {
                let prompt = args.prompt.trim();
                if prompt.is_empty() {
                    bail!("'prompt' must be non-empty");
                }
                self.begin_new_ooda_task(prompt, args.max_turns)
            }
            SessionRunState::AwaitingAskReply(suspended) => {
                self.state = SessionRunState::AwaitingAskReply(suspended);
                bail!(
                    "session {:?} is 'awaiting_ask_reply' (paused at [MODE: ASK]); call 'session.resume' to answer or cancel the active breakpoint",
                    self.session_id.as_str()
                );
            }
        }
    }

    /// Resolve or `Esc`-cancel a paused `[MODE: ASK]` breakpoint (`session.resume`).
    /// Valid ONLY when `self.state` is `AwaitingAskReply`.
    pub fn resume(&mut self, args: ResumeSessionArgs) -> Result<Value> {
        let state = std::mem::take(&mut self.state);
        match state {
            SessionRunState::Idle => {
                self.state = SessionRunState::Idle;
                bail!(
                    "session {:?} is 'idle' (no active [MODE: ASK] breakpoint); call 'session.prompt' to start a SQL task",
                    self.session_id.as_str()
                );
            }
            SessionRunState::AwaitingAskReply(suspended) => {
                match resolve_suspended_ask_input(&suspended, &args) {
                    Ok(SuspendedAskResolution::CancelTurn) => {
                        self.cancel_suspended_ask_task(suspended)
                    }
                    Ok(SuspendedAskResolution::SubmitWireReply(wire_reply)) => {
                        self.resume_suspended_ask_task(suspended, &wire_reply, args.max_turns)
                    }
                    Err(validation_err) => {
                        self.state = SessionRunState::AwaitingAskReply(suspended);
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
        self.ledger.next_turn_index = base_ui_turn_index + 1;
        if let Ok(fresh_tables) = self.driver.inspect_schema() {
            self.ledger.tables = fresh_tables;
        }
        self.ledger.confirm_columns = self.driver.steward_policy_columns().to_vec();
        self.ledger.candidate_disambiguation_enabled =
            self.driver.candidate_disambiguation_enabled();

        let config = EpisodeConfig {
            max_turns,
            max_tokens_per_turn: DEFAULT_MAX_TOKENS_PER_TURN,
            reset_policy: if reset_kv {
                SessionResetPolicy::ResetModelAndEnvSession
            } else {
                SessionResetPolicy::PreserveWarmSessionKv
            },
            ask_chitchat_policy: AskChitchatPolicy::YieldChitchatToPrompt,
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
        if let Err(err) = suspended.task.machine.resume_ask_reply_with(
            &mut self.driver,
            &mut self.worker,
            wire_reply,
            |ev| match ev {
                EpisodeStreamEvent::UserPromptPrefilled { .. }
                | EpisodeStreamEvent::TurnStarted { .. }
                | EpisodeStreamEvent::RelayEvent { .. }
                | EpisodeStreamEvent::TurnGenerated { .. }
                | EpisodeStreamEvent::TurnExecuted { .. } => {}
            },
        ) {
            if suspended.task.machine.is_awaiting_ask() {
                self.state = SessionRunState::AwaitingAskReply(suspended);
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
        let step_res = task.machine.poll_step_with(
            &mut self.driver,
            &mut self.worker,
            None,
            |ev| match ev {
                EpisodeStreamEvent::UserPromptPrefilled { .. }
                | EpisodeStreamEvent::TurnStarted { .. }
                | EpisodeStreamEvent::RelayEvent { .. }
                | EpisodeStreamEvent::TurnGenerated { .. }
                | EpisodeStreamEvent::TurnExecuted { .. } => {}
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
                    .is_some_and(|e| matches!(e.mode, Mode::Result | Mode::Abstain));
                if !terminated_cleanly || task.machine.events().len() > task.machine.max_turns() {
                    self.needs_session_reset = true;
                }
                self.finalize_completed_task(task, RunCompletionState::Clean, None)
            }
            Err(err) => self.abort_failed_task(err),
        }
    }
}
