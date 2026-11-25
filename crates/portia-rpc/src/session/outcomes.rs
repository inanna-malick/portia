//! Coroutine suspension (`WriteSqlConfirm` / `ConversationalClarify` `breakpoint` JSON),
//! `Esc` turn-cancellation, failure cleanup, and completion receipts for `ManagedSqlSession`.

use super::breakpoint::AskBreakpointView;
use super::ManagedSqlSession;
use crate::protocol::RpcDomainErrorWithData;
use crate::types::{
    PendingOodaTask, SessionRunState, SessionRunStatus, SessionTurnTraceEntry, SuspendedAskState,
};
use anyhow::Result;
use portia_core::relay::CompletedRelayTurn;
use portia_runtime::{attach_session_error, summarize_session_outcome, RunCompletionState};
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

    /// `Esc` parity: abort the paused `AwaitingAskReply` turn and reset partial worker KV state
    /// while leaving all prior autocommitted writes and any `unverified_mutated_tables` intact.
    pub(super) fn cancel_suspended_ask_task(
        &mut self,
        suspended: Box<SuspendedAskState>,
    ) -> Result<Value> {
        let events = suspended.task.machine.events();
        let db_ver_after = self.driver.db_version();
        let db_ver_before = suspended.task.db_version_before;
        let receipt = summarize_session_outcome(
            events,
            RunCompletionState::Errored,
            db_ver_before,
            db_ver_after,
        );
        let turns: Vec<SessionTurnTraceEntry> = events
            .iter()
            .enumerate()
            .map(|(idx, ev)| SessionTurnTraceEntry::from_session_event(idx, ev))
            .collect();

        let has_unverified_writes = !self.driver.task().unverified_mutated_tables.is_empty();
        if !has_unverified_writes {
            self.driver.begin_new_task();
            self.driver.reset_epistemic_session();
            self.driver.clear_session_candidate_rows();
        }
        self.clear_kv_tracking();
        self.needs_session_reset = !has_unverified_writes;
        self.state = SessionRunState::Idle;
        self.worker.reset_session()?;
        self.ledger.tables = self.driver.inspect_schema()?;

        let mut out = serde_json::Map::new();
        out.insert("session_id".into(), json!(self.session_id));
        out.insert("status".into(), json!("cancelled"));
        out.insert("state".into(), json!(self.state.status()));
        out.insert("db_version".into(), json!(db_ver_after));
        out.insert("writes_committed".into(), json!(receipt.writes_committed));
        if receipt.writes_committed > 0 || db_ver_after > db_ver_before {
            out.insert("db_version_before".into(), json!(db_ver_before));
            out.insert("turns".into(), serde_json::to_value(turns)?);
        }
        Ok(Value::Object(out))
    }

    pub(super) fn abort_failed_task(
        &mut self,
        task: PendingOodaTask,
        err: anyhow::Error,
    ) -> Result<Value> {
        let _ = self.worker.reset_session();
        self.clear_kv_tracking();
        if let Ok(fresh_tables) = self.driver.inspect_schema() {
            self.ledger.tables = fresh_tables;
        }
        let has_unverified_writes = !self.driver.task().unverified_mutated_tables.is_empty();
        self.needs_session_reset = !has_unverified_writes;
        self.state = SessionRunState::Idle;

        let db_ver_after = self.driver.db_version();
        let events = task.machine.events();
        let mut receipt = summarize_session_outcome(
            events,
            RunCompletionState::Errored,
            task.db_version_before,
            db_ver_after,
        );
        attach_session_error(&mut receipt, Some(&err));
        if receipt.writes_committed > 0 || db_ver_after > task.db_version_before {
            let turns: Vec<SessionTurnTraceEntry> = events
                .iter()
                .enumerate()
                .map(|(idx, ev)| SessionTurnTraceEntry::from_session_event(idx, ev))
                .collect();
            let err_msg = format!(
                "task failed after {} committed write(s) (db_version {} -> {}; committed changes remain durable): {err:#}",
                receipt.writes_committed.max(usize::from(db_ver_after > task.db_version_before)),
                task.db_version_before,
                db_ver_after
            );
            let data = json!({
                "session_id": self.session_id,
                "status": receipt.status.as_str(),
                "turns_executed": receipt.turns_executed,
                "writes_attempted": receipt.writes_attempted,
                "writes_committed": receipt.writes_committed,
                "db_version_before": task.db_version_before,
                "db_version": db_ver_after,
                "write_confirm_state": self.driver.write_confirm_state().as_wire_str(),
                "turns": turns,
                "cartridge_banks_mounted": task.task_mounted_banks,
            });
            return Err(RpcDomainErrorWithData {
                message: err_msg,
                data,
            }
            .into());
        }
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
