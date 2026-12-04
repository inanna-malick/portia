//! Non-blocking, resumable OODA SQL coroutine engine for `ManagedSqlSession`
//! backed by [`portia_runtime::EpisodeMachine`].
//!
//! Enforces strict typestate method separation: `prompt` is valid ONLY in `SessionRunState::Idle`,
//! and `resume` is valid ONLY in `SessionRunState::AwaitingAskReply`.

use super::breakpoint::{resolve_suspended_ask_action, SuspendedAskResolution};
use super::ManagedSqlSession;
use crate::types::{
    PendingOodaTask, PromptSessionArgs, ResumeSessionArgs, SessionRunState, SuspendedAskState,
};
use anyhow::{bail, Result};
use portia_core::{SessionPolicyError, SessionResumeAction};
use portia_runtime::{
    AskChitchatPolicy, CaptureRequest, EpisodeConfig, EpisodeMachine, EpisodeYield,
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
                    "session {:?} is 'awaiting_ask_reply'; call 'session.resume' to answer or cancel the active breakpoint",
                    self.session_id.as_str()
                );
            }
        }
    }

    /// Resolve or `Esc`-cancel a paused breakpoint (`session.resume`).
    /// Valid ONLY when `self.state` is `AwaitingAskReply`.
    pub fn resume(&mut self, args: ResumeSessionArgs) -> Result<Value> {
        let action = args.parse_action().map_err(|e| match e {
            SessionPolicyError::EmptyResumeAction => {
                anyhow::anyhow!("empty session.resume action: {e}")
            }
            other => anyhow::Error::new(other),
        })?;
        self.resume_with_action(action, args.max_turns)
    }

    /// Resolve or `Esc`-cancel a paused breakpoint consuming a boundary-validated
    /// [`SessionResumeAction`] witness directly (`0` raw DTO re-parsing).
    pub fn resume_with_action(
        &mut self,
        action: SessionResumeAction,
        max_turns: Option<usize>,
    ) -> Result<Value> {
        let state = std::mem::take(&mut self.state);
        match state {
            SessionRunState::Idle => {
                self.state = SessionRunState::Idle;
                bail!(
                    "session {:?} is 'idle' (no active breakpoint); call 'session.prompt' to start a SQL task",
                    self.session_id.as_str()
                );
            }
            SessionRunState::AwaitingAskReply(suspended) => {
                match resolve_suspended_ask_action(&suspended, action) {
                    Ok(SuspendedAskResolution::CancelTurn) => {
                        self.cancel_suspended_ask_task(suspended)
                    }
                    Ok(SuspendedAskResolution::SubmitReply(wire_reply)) => {
                        self.resume_suspended_ask_task(suspended, &wire_reply, max_turns)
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
        self.kv_session.bind_socket(Some(self.driver.session_socket()));
        let reset_policy = self.kv_session.reset_policy();
        if reset_policy.resets_kv() {
            self.clear_kv_tracking();
        }
        let base_ui_turn_index = self.next_interaction_turn_index();
        self.ledger.next_turn_index = base_ui_turn_index + 1;

        let config = EpisodeConfig {
            model_family: self.worker.provenance().protocol_family(),
            prior_kv_has_tool_obs: self.kv_session.has_tool_observation(),
            max_turns,
            decode_policy: Default::default(),
            reset_policy,
            ask_chitchat_policy: AskChitchatPolicy::YieldChitchatToPrompt,
            capture: CaptureRequest::none(),
            base_ui_turn_index,
        };
        let task = PendingOodaTask {
            machine: EpisodeMachine::new(user_prompt, config),
            db_version_before,
            recorded_span_cursor: 0,
            settled_span_cursor: 0,
            task_mounted_banks: Vec::new(),
        };
        self.task_count += 1;
        self.drive_ooda_task_loop(task)
    }

    fn resume_suspended_ask_task(
        &mut self,
        mut suspended: Box<SuspendedAskState>,
        wire_reply: &portia_core::SessionInterruptReply,
        max_turns_override: Option<usize>,
    ) -> Result<Value> {
        if let Err(err) = suspended.task.machine.resume_ask_reply(
            &mut self.driver,
            &mut self.worker,
            wire_reply,
        ) {
            if suspended.task.machine.is_awaiting_ask() {
                self.state = SessionRunState::AwaitingAskReply(suspended);
                return Err(err.into());
            }
            self.sync_episode_progress(&mut suspended.task);
            return self.abort_failed_task(suspended.task, err.into());
        }
        self.sync_episode_progress(&mut suspended.task);
        if let Some(max_turns) = max_turns_override {
            suspended.task.machine.set_max_turns(max_turns);
        }
        self.drive_ooda_task_loop(suspended.task)
    }

    fn drive_ooda_task_loop(&mut self, mut task: PendingOodaTask) -> Result<Value> {
        let step_res = task.machine.poll_step(&mut self.driver, &mut self.worker);
        self.sync_episode_progress(&mut task);

        match step_res {
            Ok(EpisodeYield::AwaitingAsk {
                ui_turn_index,
                widget,
                completed_turn,
                ..
            }) => Ok(self.suspend_on_ask_turn(task, widget, *completed_turn, ui_turn_index)),
            Ok(EpisodeYield::Finished { receipt }) => {
                if let Err(err) = self.kv_session.complete(
                    &task.machine,
                    Some(self.driver.session_socket()),
                    &mut self.worker,
                ) {
                    return self.failed_task_receipt(task, err.into());
                }
                if !self.kv_session.is_warm() {
                    self.clear_kv_tracking();
                    if !self.driver.has_unverified_writes() {
                        self.driver.clear_session_candidate_rows();
                    }
                }
                self.finalize_completed_task(task, *receipt)
            }
            Err(err) => self.abort_failed_task(task, err.into()),
        }
    }
}
