//! Pure conversational clarification `Mode::Ask` execution and shared observation/cancellation
//! helpers for [`LiveSqlSessionDriver`].

use super::LiveSqlSessionDriver;
use crate::session::ask_protocol::AskUserReply;
use crate::session::observation::{DriverObservation, ObservationOperation};
use anyhow::Result;
use portia_core::{Mode, SessionInterruptReply};
use std::sync::atomic::{AtomicBool, Ordering};

impl LiveSqlSessionDriver {
    pub(super) fn next_event_id(&mut self) -> String {
        self.event_counter += 1;
        format!("obs-{:04}", self.event_counter)
    }

    pub(super) fn rollback_event_id(&mut self) {
        self.event_counter = self.event_counter.saturating_sub(1);
    }

    pub(super) fn fail_obs(
        &self,
        event_id: String,
        mode: Mode,
        error: String,
        operation: Option<ObservationOperation>,
    ) -> DriverObservation {
        self.with_session_facts(DriverObservation::domain_err(
            event_id,
            mode,
            self.db_version,
            self.table_versions.clone(),
            error,
            operation,
            self.task.write_confirm,
        ))
    }

    pub(super) fn with_session_facts(&self, mut obs: DriverObservation) -> DriverObservation {
        obs.session_read_only = matches!(obs.mode, Mode::Probe | Mode::Read) && self.is_read_only();
        if obs.mode == Mode::Read && !self.task.committed_writes.is_empty() {
            obs.task_committed_writes = Some(Box::new(self.task.committed_writes.iter().map(Into::into).collect()));
        }
        obs
    }

    pub(super) fn active_cancel_flag(&self) -> &AtomicBool {
        match &self.cancel_flag {
            Some(cf) if !self.oneshot_interrupt.load(Ordering::Relaxed) => cf.as_ref(),
            Some(_) | None => self.oneshot_interrupt.as_ref(),
        }
    }

    pub(super) fn execute_ask_turn(
        &mut self,
        event_id: String,
        payload: &str,
        ask_callback: &mut dyn FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
    ) -> DriverObservation {
        if self.task.write_confirm.is_vetoed() {
            return self.fail_obs(
                event_id,
                Mode::Ask,
                "WriteConfirmationVetoed: operator vetoed [MODE: WRITE]; Mode::Ask is sealed"
                    .to_string(),
                None,
            );
        }
        let question = payload.trim();
        let reply = match ask_callback(question) {
            Ok(r) => r,
            Err(e) => {
                self.rollback_event_id();
                return self.fail_obs(event_id, Mode::Ask, e.to_string(), None);
            }
        };
        let (clarification, status, outcome) = match reply {
            SessionInterruptReply::YieldTerminalAsk => {
                return DriverObservation::ok_terminal(
                    event_id,
                    Mode::Ask,
                    self.db_version,
                    self.table_versions.clone(),
                    None,
                    self.task.write_confirm,
                )
                .with_ask_reply(Some(AskUserReply::YieldedToUser))
                .with_chat_continuation(true);
            }
            SessionInterruptReply::ClarifyAnswer(text) if !text.trim().is_empty() => {
                self.task.ask_clarified_in_task = true;
                self.task.unchanged_repeat_read_at_version = None;
                self.task.nonverify_reads_at_version = None;
                (
                    text.clone(),
                    "CLARIFIED",
                    AskUserReply::Clarification {
                        clarification: text,
                    },
                )
            }
            SessionInterruptReply::PrematureAskNudge(text) if !text.trim().is_empty() => {
                self.task.ask_nudged_since_last_db_step = true;
                self.task.unchanged_repeat_read_at_version = None;
                self.task.nonverify_reads_at_version = None;
                (
                    text.clone(),
                    "NUDGED",
                    AskUserReply::PrematureNudge { message: text },
                )
            }
            SessionInterruptReply::ClarifyAnswer(_)
            | SessionInterruptReply::PrematureAskNudge(_)
            | SessionInterruptReply::ApproveWrite
            | SessionInterruptReply::VetoWrite
            | SessionInterruptReply::ReviseWrite { .. } => {
                self.rollback_event_id();
                return self.fail_obs(event_id, Mode::Ask, "Invalid or empty clarification reply".into(), None);
            }
        };
        let cols = vec!["clarification".to_string(), "status".to_string()];
        let ask_rows = vec![vec![
            serde_json::Value::String(clarification.clone()),
            serde_json::Value::String(status.to_owned()),
        ]];
        DriverObservation::ok_ask(
            event_id,
            self.db_version,
            self.table_versions.clone(),
            cols,
            ask_rows,
            1,
            Some(clarification),
            Some(outcome),
            self.task.write_confirm,
        )
    }
}
