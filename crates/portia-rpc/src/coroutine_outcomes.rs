//! Coroutine suspension (`[MODE: ASK]` `breakpoint` JSON), `Esc` turn-cancellation,
//! failure cleanup, and completion receipts for `ManagedSqlSession`.

use super::breakpoint::{build_ask_context_hint, AskBreakpointView};
use super::session::ManagedSqlSession;
use super::types::{
    PendingOodaTask, SessionRunState, SessionRunStatus, SessionTurnTraceEntry, SuspendedAskState,
};
use anyhow::Result;
use portia_core::relay::CompletedRelayTurn;
use portia_core::Mode;
use portia_runtime::{
    attach_session_error, summarize_session_outcome, RunCompletionState, SessionEvent,
};
use portia_sql::{
    classify_ask_prompt_kind, resolve_ask_interaction_mode, summarize_candidate_row_choice,
    AskInteractionMode, AskObservationState, AskPromptKind, DriverObservation, ReadObservation,
};
use serde_json::{json, Value};

impl ManagedSqlSession {
    fn classify_ask_interaction_mode(
        &self,
        events: &[SessionEvent<DriverObservation>],
        payload: &str,
    ) -> AskInteractionMode {
        let mut latest_confirm_auth = self.driver.steward_auth();
        let mut latest_multirow_choices: Option<Vec<String>> = None;
        let mut latest_read_rows: Vec<Vec<Value>> = Vec::new();
        let mut has_task_db_read = false;

        for ev in events {
            latest_confirm_auth = ev.observation.steward_auth;
            if ev.observation.ok && matches!(ev.mode, Mode::Probe | Mode::Read) {
                has_task_db_read = true;
                if ev.mode == Mode::Read {
                    latest_read_rows.clone_from(&ev.observation.rows);
                    if self.ledger.candidate_disambiguation_enabled
                        && ev.observation.rows.len() >= 2
                    {
                        let choices: Vec<String> = ev
                            .observation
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
            } else if ev.observation.ok && ev.mode == Mode::Ask {
                latest_multirow_choices = None;
            }
        }

        if latest_read_rows.is_empty() && !self.driver.session_last_read_rows().is_empty() {
            latest_read_rows = self.driver.session_last_read_rows().to_vec();
        }

        let (choices, read): (&[String], ReadObservation<'_>) =
            if self.ledger.candidate_disambiguation_enabled {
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
                steward_ask_row_seen: latest_confirm_auth.requires_ask(),
                candidate_choices: choices,
                read,
            },
            payload,
        )
    }

    pub(super) fn suspend_on_ask_turn(
        &mut self,
        task: PendingOodaTask,
        completed: CompletedRelayTurn,
        tui_turn_idx: usize,
    ) -> Value {
        let events = task.machine.events();
        let interaction_mode = self.classify_ask_interaction_mode(events, &completed.payload);
        let prompt_kind = if self.driver.steward_auth().requires_ask()
            || matches!(
                interaction_mode,
                AskInteractionMode::StewardPermissionChoice { .. }
            ) {
            AskPromptKind::Permission
        } else {
            classify_ask_prompt_kind(&completed.payload)
        };
        let context_hint = build_ask_context_hint(&self.driver, &self.ledger.confirm_columns);
        let breakpoint = AskBreakpointView::build(
            prompt_kind,
            &interaction_mode,
            &completed.payload,
            context_hint,
        );
        let sql_trace: Vec<SessionTurnTraceEntry> = events
            .iter()
            .enumerate()
            .map(|(idx, ev)| SessionTurnTraceEntry::from_session_event(idx, ev))
            .collect();
        let turns_so_far = events.len() + 1;

        let out_breakpoint = breakpoint.clone();
        self.state = SessionRunState::AwaitingAskReply(Box::new(SuspendedAskState {
            task,
            pending_ask_turn: completed,
            tui_turn_idx,
            prompt_kind,
            interaction_mode,
            breakpoint,
        }));

        json!({
            "session_id": self.session_id,
            "status": SessionRunStatus::AwaitingAskReply,
            "breakpoint": out_breakpoint,
            "turns_executed_so_far": turns_so_far,
            "db_version": self.driver.db_version(),
            "sql_trace": sql_trace,
        })
    }

    /// `Esc` parity: abort the paused `AwaitingAskReply` turn and reset partial epistemic/worker
    /// KV state while leaving all prior autocommitted SQLite writes intact.
    pub(super) fn cancel_suspended_ask_task(
        &mut self,
        _suspended: Box<SuspendedAskState>,
    ) -> Result<Value> {
        self.driver.begin_new_task();
        self.driver.reset_epistemic_session();
        self.driver.clear_session_candidate_rows();
        self.clear_kv_tracking();
        self.needs_session_reset = true;
        self.state = SessionRunState::Idle;
        self.worker.reset_session()?;
        self.ledger.tables = self.driver.inspect_schema()?;

        Ok(json!({
            "session_id": self.session_id,
            "status": "cancelled",
            "state": self.state.status(),
            "db_version": self.driver.db_version(),
        }))
    }

    pub(super) fn abort_failed_task(&mut self, err: anyhow::Error) -> Result<Value> {
        if let Ok(fresh_tables) = self.driver.inspect_schema() {
            self.ledger.tables = fresh_tables;
        }
        self.needs_session_reset = true;
        self.state = SessionRunState::Idle;
        Err(err)
    }

    pub(super) fn finalize_completed_task(
        &mut self,
        task: PendingOodaTask,
        completion: RunCompletionState,
        err_ref: Option<&anyhow::Error>,
    ) -> Result<Value> {
        if self.driver.db_version() != task.db_version_before {
            if let Ok(fresh_tables) = self.driver.inspect_schema() {
                self.ledger.tables = fresh_tables;
            }
        }
        let events = task.machine.events();
        let mut receipt = summarize_session_outcome(
            events,
            completion,
            task.db_version_before,
            self.driver.db_version(),
        );
        attach_session_error(&mut receipt, err_ref);
        let turns: Vec<SessionTurnTraceEntry> = events
            .iter()
            .enumerate()
            .map(|(idx, ev)| SessionTurnTraceEntry::from_session_event(idx, ev))
            .collect();
        self.state = SessionRunState::Idle;

        Ok(json!({
            "session_id": self.session_id,
            "status": receipt.status.as_str(),
            "final_answer": receipt.final_answer,
            "turns_executed": receipt.turns_executed,
            "writes_attempted": receipt.writes_attempted,
            "writes_committed": receipt.writes_committed,
            "db_version": self.driver.db_version(),
            "turns": turns,
            "cartridge_banks_mounted": task.task_mounted_banks,
        }))
    }
}
