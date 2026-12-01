//! Per-turn OODA step execution (`Probe`, `Read`, `Ask`, `Write`, `Result`, `Abstain`)
//! for [`LiveRustAstDailyDriver`].

use super::observation::AstTurnEffect;
use super::{RustAstObservation, RustFnName};
use crate::rust_ast::rust_ast_lens::UnifiedRustAstScenarioSession;
use anyhow::Result;
use portia_core::relay::TypedTurnAction;
use portia_core::{Mode, SessionInterruptReply, WriteConfirmState};

use super::LiveRustAstDailyDriver;

impl LiveRustAstDailyDriver {
    /// Execute a semantic [`TypedTurnAction`] against the live Rust AST module.
    pub fn execute_typed_action(
        &mut self,
        action: &TypedTurnAction,
        ask_callback: impl FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
    ) -> RustAstObservation {
        match action {
            TypedTurnAction::ProbeSchema { sql } => {
                self.execute_turn(Mode::Probe, sql, ask_callback)
            }
            TypedTurnAction::ReadQuery { sql } => self.execute_turn(Mode::Read, sql, ask_callback),
            TypedTurnAction::WriteMutation { sql } => {
                self.execute_turn(Mode::Write, sql, ask_callback)
            }
            TypedTurnAction::AskUser { question } => {
                self.execute_turn(Mode::Ask, question, ask_callback)
            }
            TypedTurnAction::SubmitResult { payload, row_source } => {
                // Keep the cursor request visible to the same validation used by direct turns.
                let wire = if row_source.uses_last_read_cursor() {
                    format!("RETURN rows\nSummary: {}", payload.summary)
                } else {
                    serde_json::to_string(payload).expect("serializable result payload")
                };
                self.execute_turn(Mode::Result, &wire, ask_callback)
            }
            TypedTurnAction::AbstainTask { abstain_json } => {
                self.execute_turn(Mode::Abstain, &abstain_json.to_string(), ask_callback)
            }
        }
    }

    /// Execute one OODA turn (`Probe`, `Read`, `Ask`, `Write`, `Result`, `Abstain`) against the
    /// live Rust AST session, updating on-disk source (if configured) and returning a [`RustAstObservation`].
    pub fn execute_turn(
        &mut self,
        mode: Mode,
        payload: &str,
        mut ask_callback: impl FnMut(&str) -> Result<portia_core::SessionInterruptReply>,
    ) -> RustAstObservation {
        let event_id = self.next_event_id();
        let effect = match mode {
            Mode::Ask => match ask_callback(payload.trim()) {
                Ok(
                    SessionInterruptReply::ClarifyAnswer(answer) | SessionInterruptReply::PartialClarification(answer)
                    | SessionInterruptReply::PrematureAskNudge(answer),
                ) => {
                    let is_live = self.workspace_source.is_live_workspace_file();
                    let outcome = if is_live {
                        self.session.record_live_user_clarification(payload)
                    } else {
                        self.session.step_turn(mode, payload)
                    };
                    let response = outcome.tool_response.as_deref().unwrap_or_default();
                    let message = if is_live || response.is_empty() {
                        answer
                    } else if answer.trim().is_empty() {
                        response.to_owned()
                    } else {
                        format!("{} ({response})", answer.trim())
                    };
                    self.last_turn_outcome = Some(outcome);
                    AstTurnEffect::Clarified(message)
                }
                Ok(SessionInterruptReply::VetoWrite) => {
                    self.write_confirm = WriteConfirmState::OperatorVetoed;
                    AstTurnEffect::Vetoed
                }
                Ok(SessionInterruptReply::YieldTerminalAsk) => AstTurnEffect::ChatContinuation,
                Ok(
                    SessionInterruptReply::ApproveWrite | SessionInterruptReply::ReviseWrite { .. },
                ) => AstTurnEffect::Failed("expected a clarification answer".into()),
                Err(error) => AstTurnEffect::Failed(error.to_string()),
            },
            Mode::Probe | Mode::Read | Mode::Write | Mode::Result | Mode::Abstain => {
                let previous = (mode == Mode::Write && self.workspace_source.file_path().is_some())
                    .then(|| self.session.clone());
                let mut outcome = self.session.step_turn(mode, payload);
                if mode == Mode::Write && outcome.is_ok() {
                    if let (Some(path), Some(previous)) =
                        (self.workspace_source.file_path(), previous)
                    {
                        if let Err(error) = std::fs::write(path, &self.session.current_source) {
                            self.session = previous;
                            outcome.fail_with(error.to_string());
                        }
                    }
                    if outcome.is_ok() {
                        self.ast_version += 1;
                        self.task_writes_committed += 1;
                        if let Some((name, _)) =
                            UnifiedRustAstScenarioSession::parse_write_payload(payload)
                        {
                            *self.fn_versions.entry(RustFnName(name)).or_default() += 1;
                        }
                    }
                }
                if matches!(mode, Mode::Probe | Mode::Read) {
                    self.task_reads_executed += 1;
                }
                if mode == Mode::Result && outcome.is_ok() {
                    if let Some(isolation) = self.rustc_verification {
                        if let Err(err) = self.verify_with_rustc_isolated(isolation) {
                            outcome.fail_with(err.to_string());
                        }
                    }
                }
                let effect = match outcome.error_message() {
                    Some(error) => AstTurnEffect::Failed(error.to_owned()),
                    None => {
                        let message = outcome.tool_response.clone().unwrap_or_default();
                        match mode {
                            Mode::Probe => AstTurnEffect::Outline {
                                module: self.session.spec.module_name.clone(),
                                outline: message,
                            },
                            Mode::Read => AstTurnEffect::ReadFn {
                                function: payload.trim().into(),
                                window: message,
                            },
                            Mode::Write => AstTurnEffect::Spliced(message),
                            Mode::Result | Mode::Abstain => AstTurnEffect::Terminal(message),
                            Mode::Ask => unreachable!("ask uses the operator reply path"),
                        }
                    }
                };
                self.last_turn_outcome = Some(outcome);
                effect
            }
        };
        RustAstObservation {
            event_id,
            mode,
            effect,
            ast_version: self.ast_version,
            fn_versions: self.fn_versions.clone(),
        }
    }
}
