//! Pure conversational clarification `Mode::Ask` execution and shared observation/cancellation
//! helpers for [`LiveSqlSessionDriver`].

use super::LiveSqlSessionDriver;
use crate::session::ask_protocol::{parse_clarification_reply, AskUserReply};
use crate::session::observation::{DriverObservation, ObservationOperation};
use anyhow::Result;
use portia_core::Mode;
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
        DriverObservation::domain_err(
            event_id,
            mode,
            self.db_version,
            self.table_versions.clone(),
            error,
            operation,
            self.task.write_confirm,
        )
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
        ask_callback: &mut dyn FnMut(&str) -> Result<String>,
    ) -> DriverObservation {
        if self.task.write_confirm.is_vetoed() {
            return self.fail_obs(
                event_id,
                Mode::Ask,
                "WriteConfirmationVetoed: operator vetoed [MODE: WRITE]; Mode::Ask is sealed (use Mode::Abstain)"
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
        let clarification = match parse_clarification_reply(&reply) {
            Ok(c) => c,
            Err(parse_err) => {
                self.rollback_event_id();
                return self.fail_obs(event_id, Mode::Ask, parse_err.to_string(), None);
            }
        };
        let cols = vec!["clarification".to_string(), "status".to_string()];
        let ask_rows = vec![vec![
            serde_json::Value::String(clarification.clone()),
            serde_json::Value::String("CLARIFIED".to_string()),
        ]];
        DriverObservation::ok_ask(
            event_id,
            self.db_version,
            self.table_versions.clone(),
            cols,
            ask_rows,
            1,
            Some(reply),
            Some(AskUserReply::Clarification { clarification }),
            self.task.write_confirm,
        )
    }
}
