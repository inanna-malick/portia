//! Per-turn OODA step execution (`Probe`, `Read`, `Ask`, `Write`, `Result`, `Abstain`)
//! for [`LiveRustAstDailyDriver`].

use anyhow::Result;
use portia_sql::session::{
    parse_ask_user_reply_for_kind, AskDecision, AskPromptKind, AskUserReply, AstOperation,
    DriverObservation, ObservationOperation, TableName,
};
use portia_core::relay::TypedTurnAction;
use portia_core::Mode;
use portia_nursery::rust_ast_lens::UnifiedRustAstScenarioSession;

use super::LiveRustAstDailyDriver;

impl LiveRustAstDailyDriver {
    /// Execute a semantic [`TypedTurnAction`] against the live Rust AST module.
    pub fn execute_typed_action(
        &mut self,
        action: &TypedTurnAction,
        ask_callback: impl FnMut(&str) -> Result<String>,
    ) -> DriverObservation {
        match action {
            TypedTurnAction::ProbeSchema { sql } => {
                self.execute_turn(Mode::Probe, sql, ask_callback)
            }
            TypedTurnAction::ReadQuery { sql } => self.execute_turn(Mode::Read, sql, ask_callback),
            TypedTurnAction::WriteMutation { sql } => {
                self.execute_turn(Mode::Write, sql, ask_callback)
            }
            TypedTurnAction::AskSteward { question } => {
                self.execute_turn(Mode::Ask, question, ask_callback)
            }
            TypedTurnAction::SubmitResult { report_json } => {
                self.execute_turn(Mode::Result, &report_json.to_string(), ask_callback)
            }
            TypedTurnAction::AbstainTask { abstain_json } => {
                self.execute_turn(Mode::Abstain, &abstain_json.to_string(), ask_callback)
            }
        }
    }

    /// Execute one OODA turn (`Probe`, `Read`, `Ask`, `Write`, `Result`, `Abstain`) against the
    /// live Rust AST session, updating on-disk source (if configured) and returning a [`DriverObservation`].
    pub fn execute_turn(
        &mut self,
        mode: Mode,
        payload: &str,
        mut ask_callback: impl FnMut(&str) -> Result<String>,
    ) -> DriverObservation {
        let event_id = self.next_event_id();
        match mode {
            Mode::Probe => {
                self.task_reads_executed += 1;
                let outcome = self.session.step_turn(Mode::Probe, payload);
                let op = Some(ObservationOperation::Ast(AstOperation::Probe));
                let cols = vec!["module".to_string(), "ast_outline".to_string()];
                if outcome.is_ok() {
                    let outline = outcome.tool_response.clone().unwrap_or_default();
                    let rows = vec![vec![
                        serde_json::Value::String(self.session.spec.module_name.clone()),
                        serde_json::Value::String(outline.clone()),
                    ]];
                    self.last_turn_outcome = Some(outcome);
                    DriverObservation::ok_probe(
                        event_id,
                        self.ast_version,
                        self.fn_versions.clone(),
                        cols,
                        rows,
                        self.steward_auth,
                    )
                    .with_message(Some(outline))
                    .with_operation(op)
                } else {
                    let err = outcome
                        .error_message()
                        .unwrap_or("AST probe failed")
                        .to_string();
                    self.last_turn_outcome = Some(outcome);
                    DriverObservation::domain_err(
                        event_id,
                        Mode::Probe,
                        self.ast_version,
                        self.fn_versions.clone(),
                        err,
                        op,
                        self.steward_auth,
                    )
                    .with_columns_and_rows(cols, vec![])
                }
            }
            Mode::Read => {
                self.task_reads_executed += 1;
                let outcome = self.session.step_turn(Mode::Read, payload);
                let op = Some(ObservationOperation::Ast(AstOperation::ReadFn));
                let cols = vec!["fn_name".to_string(), "fn_window".to_string()];
                if outcome.is_ok() {
                    let window = outcome.tool_response.clone().unwrap_or_default();
                    let rows = vec![vec![
                        serde_json::Value::String(payload.trim().to_string()),
                        serde_json::Value::String(window.clone()),
                    ]];
                    self.last_turn_outcome = Some(outcome);
                    DriverObservation::ok_read(
                        event_id,
                        self.ast_version,
                        self.fn_versions.clone(),
                        cols,
                        rows,
                        op,
                        self.steward_auth,
                    )
                    .with_message(Some(window))
                } else {
                    let err = outcome
                        .error_message()
                        .unwrap_or("AST function read failed")
                        .to_string();
                    self.last_turn_outcome = Some(outcome);
                    DriverObservation::domain_err(
                        event_id,
                        Mode::Read,
                        self.ast_version,
                        self.fn_versions.clone(),
                        err,
                        op,
                        self.steward_auth,
                    )
                    .with_columns_and_rows(cols, vec![])
                }
            }
            Mode::Ask => {
                let question = payload.trim();
                let op = Some(ObservationOperation::Ast(AstOperation::Ask));
                let user_reply = match ask_callback(question) {
                    Ok(r) => r,
                    Err(e) => {
                        return DriverObservation::domain_err(
                            event_id,
                            Mode::Ask,
                            self.ast_version,
                            self.fn_versions.clone(),
                            e.to_string(),
                            op,
                            self.steward_auth,
                        );
                    }
                };
                let parsed_decision =
                    parse_ask_user_reply_for_kind(AskPromptKind::Permission, &user_reply).ok();
                if let Some(AskUserReply::Decision {
                    decision: AskDecision::Deny,
                    raw_reply,
                }) = parsed_decision
                {
                    self.steward_auth = self
                        .steward_auth
                        .record_decision(portia_core::StewardDecision::Deny);
                    return DriverObservation::ok_ask(
                        event_id,
                        self.ast_version,
                        self.fn_versions.clone(),
                        vec!["clarification".to_string(), "status".to_string()],
                        vec![vec![
                            serde_json::Value::String(raw_reply.clone()),
                            serde_json::Value::String("DENIED".to_string()),
                        ]],
                        0,
                        Some(raw_reply.clone()),
                        Some(AskUserReply::Decision {
                            decision: AskDecision::Deny,
                            raw_reply,
                        }),
                        self.steward_auth,
                    )
                    .with_operation(op);
                }
                if matches!(
                    parsed_decision,
                    Some(AskUserReply::Decision {
                        decision: AskDecision::Allow,
                        ..
                    })
                ) {
                    self.steward_auth = self
                        .steward_auth
                        .record_decision(portia_core::StewardDecision::Allow);
                }
                let outcome = if self.is_live_workspace_file {
                    self.session.record_live_user_clarification(question)
                } else {
                    self.session.step_turn(Mode::Ask, question)
                };
                let sim_msg = outcome.tool_response.clone().unwrap_or_default();
                self.last_turn_outcome = Some(outcome);
                let combined_reply = if self.is_live_workspace_file {
                    user_reply.clone()
                } else if user_reply.trim().is_empty() {
                    sim_msg
                } else if sim_msg.is_empty() {
                    user_reply.clone()
                } else {
                    format!("{} ({})", user_reply.trim(), sim_msg)
                };
                let parsed_ask =
                    parse_ask_user_reply_for_kind(AskPromptKind::Permission, &user_reply)
                        .unwrap_or_else(|_| AskUserReply::Clarification {
                            clarification: combined_reply.clone(),
                        });
                DriverObservation::ok_ask(
                    event_id,
                    self.ast_version,
                    self.fn_versions.clone(),
                    vec!["clarification".to_string(), "status".to_string()],
                    vec![vec![
                        serde_json::Value::String(combined_reply.clone()),
                        serde_json::Value::String("CLARIFIED".to_string()),
                    ]],
                    1,
                    Some(combined_reply),
                    Some(parsed_ask),
                    self.steward_auth,
                )
                .with_operation(op)
            }
            Mode::Write => {
                let prev_source = self.session.current_source.clone();
                let outcome = self.session.step_turn(Mode::Write, payload);
                let ok = outcome.is_ok();
                let msg = outcome.tool_response.clone();
                let err = outcome.error_message().map(str::to_owned);
                let remaining = outcome.remaining_todo_holes;
                let op = Some(ObservationOperation::Ast(AstOperation::SpliceHole));
                self.last_turn_outcome = Some(outcome);
                if ok {
                    if let Some(path) = &self.file_path {
                        if let Err(io_err) = std::fs::write(path, &self.session.current_source) {
                            self.session.current_source = prev_source;
                            return DriverObservation::domain_err(
                                event_id,
                                Mode::Write,
                                self.ast_version,
                                self.fn_versions.clone(),
                                format!(
                                    "failed to sync spliced Rust AST to {:?}: {}",
                                    path, io_err
                                ),
                                op,
                                self.steward_auth,
                            );
                        }
                    }
                    self.ast_version += 1;
                    self.task_writes_committed += 1;
                    if let Some((clean_fn, _)) =
                        UnifiedRustAstScenarioSession::parse_write_payload(payload)
                    {
                        let entry = self
                            .fn_versions
                            .entry(TableName::new(clean_fn))
                            .or_insert(0);
                        *entry += 1;
                    }
                }
                let cols = vec!["status".to_string(), "remaining_todo_holes".to_string()];
                if ok {
                    DriverObservation::ok_write(
                        event_id,
                        self.ast_version,
                        self.fn_versions.clone(),
                        1,
                        op,
                        self.steward_auth,
                    )
                    .with_columns_and_rows(
                        cols,
                        vec![vec![
                            serde_json::Value::String("SPLICED".to_string()),
                            serde_json::Value::from(remaining as u64),
                        ]],
                    )
                    .with_message(msg)
                } else {
                    DriverObservation::domain_err(
                        event_id,
                        Mode::Write,
                        self.ast_version,
                        self.fn_versions.clone(),
                        err.unwrap_or_else(|| "AST splice failed".to_string()),
                        op,
                        self.steward_auth,
                    )
                    .with_columns_and_rows(cols, vec![])
                    .with_message(msg)
                }
            }
            Mode::Result | Mode::Abstain => {
                let mut outcome = self.session.step_turn(mode, payload);
                if mode == Mode::Result && outcome.is_ok() && self.verify_rustc_on_result {
                    if let Err(rustc_err) = self.verify_with_rustc() {
                        outcome.fail_with(rustc_err.to_string());
                    }
                }
                let ok = outcome.is_ok();
                let msg = outcome.tool_response.clone();
                let err = outcome.error_message().map(str::to_owned);
                self.last_turn_outcome = Some(outcome);
                let ast_op = if mode == Mode::Result {
                    AstOperation::Result
                } else {
                    AstOperation::Abstain
                };
                let op = Some(ObservationOperation::Ast(ast_op));
                if ok {
                    DriverObservation::ok_terminal(
                        event_id,
                        mode,
                        self.ast_version,
                        self.fn_versions.clone(),
                        msg,
                        self.steward_auth,
                    )
                    .with_operation(op)
                } else {
                    DriverObservation::domain_err(
                        event_id,
                        mode,
                        self.ast_version,
                        self.fn_versions.clone(),
                        err.unwrap_or_else(|| "AST terminal validation failed".to_string()),
                        op,
                        self.steward_auth,
                    )
                    .with_message(msg)
                }
            }
        }
    }
}
