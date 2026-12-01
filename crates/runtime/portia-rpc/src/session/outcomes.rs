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
use portia_runtime::{
    attach_session_error, summarize_session_outcome, RunCompletionState, SessionSummaryReceipt,
};
use portia_sql::AskInteractionMode;
use serde_json::{json, Value};

fn add_failure_turns<T: serde::Serialize>(
    data: &mut Value,
    message: &str,
    turns: impl Iterator<Item = T>,
) -> Result<()> {
    struct ByteBudget(usize);
    impl std::io::Write for ByteBudget {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self
                .0
                .checked_sub(bytes.len())
                .ok_or(std::io::ErrorKind::WriteZero)?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let mut budget = ByteBudget(crate::protocol::MAX_RPC_FRAME_BYTES / 2);
    let summary_fits = serde_json::to_writer(&mut budget, &(message, &*data)).is_ok();
    let mut kept = Vec::new();
    for turn in turns {
        if !summary_fits || budget.0 == 0 {
            data["turns_truncated"] = true.into();
            break;
        }
        budget.0 -= 1;
        if serde_json::to_writer(&mut budget, &turn).is_err() {
            data["turns_truncated"] = true.into();
            break;
        }
        kept.push(serde_json::to_value(turn)?);
    }
    data["turns"] = Value::Array(kept);
    Ok(())
}

#[test]
fn oversized_failure_trace_keeps_receipt_and_reports_omission() {
    let mut data = json!({"status":"failed_no_changes", "termination_reason":{"kind":"cancelled"}});
    let small = json!({"rows":[[1]]});
    let large = json!({"rows":[["\"".repeat(crate::protocol::MAX_RPC_FRAME_BYTES)]]});
    add_failure_turns(&mut data, "failed", [small.clone(), large].into_iter()).unwrap();
    assert_eq!(data["turns"], json!([small]));
    assert_eq!(data["turns_truncated"], true);
    assert_eq!(data["termination_reason"]["kind"], "cancelled");
    let reply = crate::protocol::JsonRpcResponse::err_with_data(json!(1), -32000, "failed", data);
    assert!(serde_json::to_vec(&reply).unwrap().len() < crate::protocol::MAX_RPC_FRAME_BYTES);
}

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

        let has_unverified_writes = self.driver.has_unverified_writes();
        if !has_unverified_writes && receipt.writes_committed == 0 {
            self.driver.clear_session_candidate_rows();
        }
        self.clear_kv_tracking();
        self.state = SessionRunState::Idle;
        let reset_result = self.kv_session.invalidate(&mut self.worker);

        let mut out = serde_json::Map::new();
        out.insert("session_id".into(), json!(self.session_id));
        out.insert("status".into(), json!("cancelled"));
        out.insert("state".into(), json!(self.state.status()));
        out.insert("db_version".into(), json!(db_ver_after));
        out.insert("writes_committed".into(), json!(receipt.writes_committed));
        if receipt.writes_committed > 0 {
            out.insert("db_version_before".into(), json!(db_ver_before));
            out.insert("turns".into(), serde_json::to_value(turns)?);
        }
        if let Err(error) = reset_result {
            return Err(RpcDomainErrorWithData {
                message: format!("cancelled task but worker reset failed: {error}"),
                data: Value::Object(out),
            }
            .into());
        }
        Ok(Value::Object(out))
    }

    pub(super) fn abort_failed_task(
        &mut self,
        task: PendingOodaTask,
        err: anyhow::Error,
    ) -> Result<Value> {
        let err = match self.kv_session.invalidate(&mut self.worker) {
            Ok(()) => err,
            Err(reset_err) => err.context(format!("worker reset also failed: {reset_err}")),
        };
        self.failed_task_receipt(task, err)
    }

    pub(super) fn failed_task_receipt(
        &mut self,
        task: PendingOodaTask,
        err: anyhow::Error,
    ) -> Result<Value> {
        self.clear_kv_tracking();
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
        if !self.driver.has_unverified_writes() && receipt.writes_committed == 0 {
            self.driver.clear_session_candidate_rows();
        }
        let turns = events
            .iter()
            .enumerate()
            .map(|(idx, ev)| SessionTurnTraceEntry::from_session_event(idx, ev));
        let message = if receipt.writes_committed == 0 {
            format!("{err:#}")
        } else {
            format!("task failed after {} committed write(s) (db_version {} -> {}; committed changes remain durable): {err:#}",
                receipt.writes_committed, task.db_version_before, db_ver_after)
        };
        receipt.provenance = self.worker.provenance.clone();
        #[derive(serde::Serialize)]
        struct FailureData<'a> {
            #[serde(flatten)]
            receipt: portia_runtime::SessionSummaryReceipt,
            session_id: &'a crate::SessionId,
            db_version_before: u64,
            db_version: u64,
            write_confirm_state: &'a str,
            cartridge_banks_mounted: &'a [String],
        }
        let mut data = serde_json::to_value(FailureData {
            receipt,
            session_id: &self.session_id,
            db_version_before: task.db_version_before,
            db_version: db_ver_after,
            write_confirm_state: self.driver.write_confirm_state().as_wire_str(),
            cartridge_banks_mounted: &task.task_mounted_banks,
        })?;
        add_failure_turns(&mut data, &message, turns)?;
        Err(RpcDomainErrorWithData { message, data }.into())
    }

    pub(super) fn finalize_completed_task(
        &mut self,
        task: PendingOodaTask,
        receipt: SessionSummaryReceipt,
    ) -> Result<Value> {
        let events = task.machine.events();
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
