//! Coroutine suspension (`[MODE: ASK]` `StewardDock` JSON form), `Esc` turn-cancellation,
//! failure cleanup, and completion receipts for `ManagedSqlSubagent`.

use super::gui_form::{build_ask_context_hint, McpAskGuiForm};
use super::subagent::ManagedSqlSubagent;
use super::types::{
    ask_interaction_mode_slug, ask_prompt_kind_wire_str, PendingOodaTask, SubagentRunState,
    SubagentRunStatus, SubagentTurnTraceEntry, SuspendedAskState,
};
use crate::driver::{
    classify_ask_prompt_kind, AskInteractionMode, AskPromptKind, EpistemicDomainEnv,
};
use crate::tui::InteractionItem;
use crate::worker::{attach_session_error, summarize_session_outcome};
use anyhow::Result;
use portia_core::relay::CompletedRelayTurn;
use serde_json::{json, Value};

impl ManagedSqlSubagent {
    pub(super) fn suspend_on_ask_turn(
        &mut self,
        task: PendingOodaTask,
        completed: CompletedRelayTurn,
        tui_turn_idx: usize,
    ) -> Value {
        let interaction_mode = self
            .tui_state
            .classify_turn_ask_interaction_mode(tui_turn_idx, &completed.payload);
        let prompt_kind = if self.driver.steward_auth().requires_ask()
            || matches!(
                interaction_mode,
                AskInteractionMode::StewardPermissionChoice { .. }
            ) {
            AskPromptKind::Permission
        } else {
            classify_ask_prompt_kind(&completed.payload)
        };
        let (question, choices) = match &interaction_mode {
            AskInteractionMode::StewardPermissionChoice { question, choices }
            | AskInteractionMode::MultiSelect { question, choices } => {
                (question.clone(), choices.clone())
            }
            AskInteractionMode::ConversationalClarify => (
                crate::driver::format_ask_payload_for_display(&completed.payload),
                Vec::new(),
            ),
        };
        let context_hint = build_ask_context_hint(&self.driver, &self.tui_state);
        let gui_form = McpAskGuiForm::from_interaction_mode(&interaction_mode);
        let sql_trace: Vec<SubagentTurnTraceEntry> = task
            .task_events
            .iter()
            .enumerate()
            .map(|(idx, ev)| SubagentTurnTraceEntry::from_session_event(idx, ev))
            .collect();
        let turns_so_far = task.task_events.len() + 1;
        let raw_payload = completed.payload.trim().to_string();

        self.state = SubagentRunState::AwaitingAskReply(Box::new(SuspendedAskState {
            task,
            pending_ask_turn: completed,
            tui_turn_idx,
            prompt_kind,
            interaction_mode: interaction_mode.clone(),
            question: question.clone(),
            choices: choices.clone(),
            context_hint: context_hint.clone(),
            gui_form: gui_form.clone(),
        }));

        json!({
            "agent_id": self.agent_id,
            "status": SubagentRunStatus::AwaitingAskReply,
            "ask": {
                "prompt_kind": ask_prompt_kind_wire_str(prompt_kind),
                "interaction_mode": ask_interaction_mode_slug(&interaction_mode),
                "question": question,
                "choices": choices,
                "raw_payload": raw_payload,
                "context_hint": context_hint,
                "gui_form": gui_form,
            },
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
        let _ = self.worker.reset_session();
        self.clear_kv_tracking();
        self.needs_session_reset = true;
        self.tui_state.tables = self.driver.inspect_schema()?;
        self.tui_state.interactions.push(InteractionItem::HarnessNote {
            title: "Turn Cancelled (Esc)".to_string(),
            detail: "Aborted paused [MODE: ASK] turn and reset partial KV without touching committed SQLite data.".to_string(),
        });
        self.state = SubagentRunState::Idle;

        Ok(json!({
            "agent_id": self.agent_id,
            "status": "cancelled",
            "state": self.state.status(),
            "db_version": self.driver.db_version(),
        }))
    }

    pub(super) fn abort_failed_task(&mut self, err: anyhow::Error) -> Result<Value> {
        if let Ok(fresh_tables) = self.driver.inspect_schema() {
            self.tui_state.tables = fresh_tables;
        }
        self.needs_session_reset = true;
        self.state = SubagentRunState::Idle;
        Err(err)
    }

    pub(super) fn finalize_completed_task(
        &mut self,
        task: PendingOodaTask,
        had_error: bool,
        err_ref: Option<&anyhow::Error>,
    ) -> Result<Value> {
        if self.driver.db_version() != task.db_version_before {
            if let Ok(fresh_tables) = self.driver.inspect_schema() {
                self.tui_state.tables = fresh_tables;
            }
        }
        let mut receipt = summarize_session_outcome(
            &task.task_events,
            had_error,
            task.db_version_before,
            self.driver.db_version(),
        );
        attach_session_error(&mut receipt, err_ref);
        let turns: Vec<SubagentTurnTraceEntry> = task
            .task_events
            .iter()
            .enumerate()
            .map(|(idx, ev)| SubagentTurnTraceEntry::from_session_event(idx, ev))
            .collect();
        self.state = SubagentRunState::Idle;

        Ok(json!({
            "agent_id": self.agent_id,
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
