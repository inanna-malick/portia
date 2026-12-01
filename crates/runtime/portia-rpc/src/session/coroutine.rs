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
use portia_core::{Mode, SessionPolicyError, SessionResumeAction};
use portia_runtime::{
    AskChitchatPolicy, CaptureRequest, EpisodeConfig, EpisodeMachine, EpisodeObservation,
    EpisodeStreamEvent, EpisodeYield, RunCompletionState, SessionResetPolicy,
    DEFAULT_MAX_TOKENS_PER_TURN,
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
        let reset_kv = self.needs_session_reset;
        if reset_kv {
            self.clear_kv_tracking();
        }
        let base_ui_turn_index = self.next_interaction_turn_index();
        self.ledger.next_turn_index = base_ui_turn_index + 1;

        let config = EpisodeConfig {
            model_family: self.worker.provenance.protocol_family(),
            prior_kv_has_tool_obs: self.ledger.spans.iter().any(|span| {
                matches!(
                    span.kind,
                    crate::SessionSpanKind::ToolResponseEnvelope { .. }
                )
            }),
            max_turns,
            max_tokens_per_turn: DEFAULT_MAX_TOKENS_PER_TURN,
            reset_policy: if reset_kv {
                if self.task_count == 0 && !self.driver.has_unverified_writes() && self.driver.session_writes_committed() == 0 {
                    SessionResetPolicy::ResetModelAndEnvSession
                } else {
                    SessionResetPolicy::ResetKvPreserveDbSession
                }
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
            task_mounted_banks: Vec::new(),
        };
        self.needs_session_reset = false;
        self.task_count += 1;
        self.drive_ooda_task_loop(task)
    }

    fn resume_suspended_ask_task(
        &mut self,
        mut suspended: Box<SuspendedAskState>,
        wire_reply: &portia_core::SessionInterruptReply,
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
                widget,
                completed_turn,
                ..
            }) => Ok(self.suspend_on_ask_turn(task, widget, *completed_turn, ui_turn_index)),
            Ok(EpisodeYield::Finished { .. }) => {
                let terminated_cleanly = task.machine.events().last().is_some_and(|e| {
                    matches!(e.mode, Mode::Result | Mode::Abstain)
                        || e.observation.is_chat_continuation()
                });
                if !terminated_cleanly || task.machine.events().len() > task.machine.max_turns() {
                    let _ = self.worker.reset_session();
                    self.clear_kv_tracking();
                    if !self.driver.has_unverified_writes() {
                        self.driver.clear_session_candidate_rows();
                    }
                    self.needs_session_reset = true;
                }
                self.finalize_completed_task(task, RunCompletionState::Clean, None)
            }
            Err(err) => self.abort_failed_task(task, err.into()),
        }
    }
}
