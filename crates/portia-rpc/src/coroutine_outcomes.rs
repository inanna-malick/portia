//! Coroutine suspension (`WriteSqlConfirm` / `ConversationalClarify` `breakpoint` JSON),
//! `Esc` turn-cancellation, failure cleanup, and completion receipts for `ManagedSqlSession`.

use super::breakpoint::AskBreakpointView;
use super::session::ManagedSqlSession;
use super::types::{
    PendingOodaTask, SessionRunState, SessionRunStatus, SessionTurnTraceEntry, SuspendedAskState,
};
use anyhow::Result;
use portia_core::relay::CompletedRelayTurn;
use portia_runtime::{
    attach_session_error, summarize_session_outcome, RunCompletionState,
};
use portia_sql::AskInteractionMode;
use serde_json::{json, Value};

impl ManagedSqlSession {
    pub(super) fn suspend_on_ask_turn(
        &mut self,
        task: PendingOodaTask,
        interaction_mode: AskInteractionMode,
        completed: CompletedRelayTurn,
        tui_turn_idx: usize,
    ) -> Value {
        let events = task.machine.events();
        let breakpoint = AskBreakpointView::build(&interaction_mode, &completed.payload);
        let sql_trace: Vec<SessionTurnTraceEntry> = events
            .iter()
            .enumerate()
            .map(|(idx, ev)| SessionTurnTraceEntry::from_session_event(idx, ev))
            .collect();
        let turns_so_far = events.len() + 1;

        let out_breakpoint = breakpoint.clone();
        let mut resp = serde_json::Map::new();
        resp.insert("session_id".into(), json!(self.session_id));
        resp.insert("status".into(), json!(SessionRunStatus::AwaitingAskReply));
        if let Some(ref sql) = out_breakpoint.sql {
            resp.insert("sql".into(), json!(sql));
            resp.insert("options".into(), json!(out_breakpoint.options));
            resp.insert(
                "accepts_revision_note".into(),
                json!(out_breakpoint.accepts_revision_note),
            );
        }
        resp.insert(
            "breakpoint".into(),
            serde_json::to_value(&out_breakpoint).expect("serializable AskBreakpointView"),
        );
        resp.insert("turns_executed_so_far".into(), json!(turns_so_far));
        resp.insert("db_version".into(), json!(self.driver.db_version()));
        resp.insert(
            "sql_trace".into(),
            serde_json::to_value(sql_trace).expect("serializable sql_trace"),
        );

        self.state = SessionRunState::AwaitingAskReply(Box::new(SuspendedAskState {
            task,
            pending_ask_turn: completed,
            tui_turn_idx,
            interaction_mode,
            breakpoint,
        }));

        Value::Object(resp)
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
            "write_confirm_state": self.driver.write_confirm_state().as_wire_str(),
            "turns": turns,
            "cartridge_banks_mounted": task.task_mounted_banks,
        }))
    }
}
