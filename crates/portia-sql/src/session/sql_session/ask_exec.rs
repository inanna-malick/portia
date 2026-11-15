//! Steward `Mode::Ask` turn execution and shared observation/cancellation helpers
//! for [`LiveSqlSessionDriver`].

use super::{DenialSource, LiveSqlSessionDriver};
use crate::session::ask_protocol::{
    classify_ask_prompt_kind, parse_ask_user_reply_for_kind,
    resolve_clarification_steward_ask_from_rows_with_scoped_refs, AskDecision, AskPromptKind,
    AskUserReply,
};
use crate::session::observation::{DriverObservation, ObservationOperation};
use anyhow::Result;
use portia_core::{Mode, StewardAuthState, StewardDecision};
use std::sync::atomic::{AtomicBool, Ordering};

impl LiveSqlSessionDriver {
    pub(super) fn next_event_id(&mut self) -> String {
        self.event_counter += 1;
        format!("obs-{:04}", self.event_counter)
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
            self.task.steward_auth,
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
        let question = payload.trim();
        let prompt_kind = if self.task.steward_auth.requires_ask() {
            AskPromptKind::Permission
        } else {
            classify_ask_prompt_kind(question)
        };
        let reply = match ask_callback(question) {
            Ok(r) => r,
            Err(e) => return self.fail_obs(event_id, Mode::Ask, e.to_string(), None),
        };
        let parsed_ask = match parse_ask_user_reply_for_kind(prompt_kind, &reply)
            .or_else(|_| parse_ask_user_reply_for_kind(AskPromptKind::Clarification, &reply))
        {
            Ok(p) => p,
            Err(parse_err) => {
                return self.fail_obs(event_id, Mode::Ask, parse_err.to_string(), None)
            }
        };
        if let Some(ref mut snap) = self.task.last_read {
            snap.candidate_choices.clear();
        }
        let (cols, ask_rows, reported_ask) = match &parsed_ask {
            AskUserReply::Decision {
                decision,
                raw_reply,
            } => {
                let latched_denial = self.task.steward_auth == StewardAuthState::Denied;
                let effective_decision = if latched_denial {
                    AskDecision::Deny
                } else {
                    *decision
                };
                match *decision {
                    AskDecision::Deny => {
                        self.task.steward_auth =
                            self.task.steward_auth.record_decision(StewardDecision::Deny);
                        self.task.denial_source = DenialSource::OperatorVeto;
                    }
                    AskDecision::Allow if !latched_denial => {
                        self.task.steward_auth =
                            self.task.steward_auth.record_decision(StewardDecision::Allow);
                    }
                    AskDecision::Allow => {}
                }
                (
                    vec![
                        "reply".to_string(),
                        "decision".to_string(),
                        "status".to_string(),
                    ],
                    vec![vec![
                        serde_json::Value::String(raw_reply.clone()),
                        serde_json::Value::String(effective_decision.as_str().to_string()),
                        serde_json::Value::String(effective_decision.status_str().to_string()),
                    ]],
                    AskUserReply::Decision {
                        decision: effective_decision,
                        raw_reply: raw_reply.clone(),
                    },
                )
            }
            AskUserReply::Clarification { clarification } => {
                if !self.is_read_only() {
                    let active_read = self
                        .task
                        .last_read
                        .as_ref()
                        .filter(|s| !s.rows.is_empty())
                        .or(self.session_last_read.as_ref());
                    if let Some(snap) = active_read {
                        if resolve_clarification_steward_ask_from_rows_with_scoped_refs(
                            clarification,
                            &snap.columns,
                            &snap.rows,
                            &self.steward_policy_column_refs,
                            &snap.referenced_tables,
                            self.backend.dialect(),
                        ) == Some(true)
                        {
                            self.task.steward_auth = self.task.steward_auth.latch_ask_requirement();
                        }
                    }
                }
                (
                    vec!["clarification".to_string(), "status".to_string()],
                    vec![vec![
                        serde_json::Value::String(clarification.clone()),
                        serde_json::Value::String("CLARIFIED".to_string()),
                    ]],
                    parsed_ask.clone(),
                )
            }
        };
        DriverObservation::ok_ask(
            event_id,
            self.db_version,
            self.table_versions.clone(),
            cols,
            ask_rows,
            1,
            Some(reply),
            Some(reported_ask),
            self.task.steward_auth,
        )
    }
}
