//! Shared deterministic domain environment + dumb-tensor mock worker transport for
//! `portia-runtime` unit and `proptest` suites (`<= 350` LOC).

#![allow(dead_code)]

pub mod worker;
#[allow(unused_imports)]
pub use self::worker::{mode_tokens, RecordedOp, ScriptedWorker};

use portia_core::relay::TypedTurnAction;
use portia_core::{GrammarCartridgeSpec, LegalModeSet, Mode, WriteConfirmState};
use portia_runtime::{
    AskWidgetKind, BoxedEnvError, EpistemicDomainEnv, EpisodeObservation, ObservationWireChunk,
    RuntimeError, TurnStepDisposition,
};

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MockObs {
    pub id: String,
    pub mode: Mode,
    pub ok: bool,
    pub err: Option<String>,
    pub rows_affected: usize,
    pub ask_reply: Option<String>,
    pub chat_cont: bool,
    pub body_json: String,
}

impl MockObs {
    pub fn ok_json(id: String, mode: Mode, body: serde_json::Value) -> Self {
        Self {
            id,
            mode,
            ok: true,
            err: None,
            rows_affected: 0,
            ask_reply: None,
            chat_cont: false,
            body_json: body.to_string(),
        }
    }

    fn err_msg(id: String, mode: Mode, msg: impl Into<String>, body: serde_json::Value) -> Self {
        Self {
            id,
            mode,
            ok: false,
            err: Some(msg.into()),
            rows_affected: 0,
            ask_reply: None,
            chat_cont: false,
            body_json: body.to_string(),
        }
    }
}

impl EpisodeObservation for MockObs {
    fn event_id(&self) -> &str {
        &self.id
    }
    fn mode(&self) -> Mode {
        self.mode
    }
    fn is_ok(&self) -> bool {
        self.ok
    }
    fn error_message(&self) -> Option<&str> {
        self.err.as_deref()
    }
    fn rows_affected(&self) -> usize {
        self.rows_affected
    }
    fn has_ask_reply(&self) -> bool {
        self.ask_reply.is_some()
    }
    fn is_chat_continuation(&self) -> bool {
        self.chat_cont
    }
    fn format_wire_chunk(&self) -> std::result::Result<ObservationWireChunk, BoxedEnvError> {
        Ok(ObservationWireChunk::from_tool_response_json(
            self.mode,
            &self.body_json,
        ))
    }
}

/// Deterministic epistemic domain environment modelling catalog discovery, row reads,
/// out-of-context `[MODE: Write]` confirmation (`Approve | Veto | Revise(note)` + `yolo`),
/// conversational `[MODE: Ask]` clarification, and post-write verification.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MockDomainEnv {
    #[serde(default)]
    pub socket: Option<portia_sql_types::SqlSessionSocket>,
    #[serde(default)]
    pub last_access: Option<portia_sql_types::SessionAccessMode>,
    pub version: u64,
    pub catalog_probed: bool,
    pub row_read: bool,
    pub write_confirm: WriteConfirmState,
    pub yolo: bool,
    pub write_committed_in_task: bool,
    pub verified_after_write: bool,
    pub next_seq: usize,
    pub fail_result_before_verify: bool,
    #[serde(default)]
    pub return_read_for_write: bool,
}

impl Default for MockDomainEnv {
    fn default() -> Self {
        Self {
            socket: None,
            last_access: None,
            version: 1,
            catalog_probed: false,
            row_read: false,
            write_confirm: WriteConfirmState::Ready,
            yolo: false,
            write_committed_in_task: false,
            verified_after_write: false,
            next_seq: 0,
            fail_result_before_verify: false,
            return_read_for_write: false,
        }
    }
}

impl EpistemicDomainEnv for MockDomainEnv {
    type Observation = MockObs;
    type Error = RuntimeError;

    fn sql_session_socket(&self) -> Option<portia_sql_types::SqlSessionSocket> {
        self.socket
    }
    fn last_disclosed_access(&self) -> Option<portia_sql_types::SessionAccessMode> {
        self.last_access
    }
    fn record_disclosed_access(&mut self, access: portia_sql_types::SessionAccessMode) {
        self.last_access = Some(access);
    }

    fn begin_new_task(&mut self) {
        self.write_committed_in_task = false;
        self.verified_after_write = false;
        self.write_confirm = WriteConfirmState::Ready;
    }

    fn reset_epistemic_session(&mut self) {
        *self = Self {
            yolo: self.yolo,
            socket: self.socket,
            fail_result_before_verify: self.fail_result_before_verify,
            return_read_for_write: self.return_read_for_write,
            ..Self::default()
        };
    }

    fn state_version(&self) -> u64 {
        self.version
    }

    fn write_confirm_state(&self) -> WriteConfirmState {
        self.write_confirm
    }

    fn legal_modes(&self) -> std::result::Result<LegalModeSet, Self::Error> {
        let mut modes = Vec::new();
        if self.write_confirm.is_vetoed() {
            modes.push(Mode::Probe);
            if self.catalog_probed {
                modes.push(Mode::Read);
            }
            modes.push(Mode::Abstain);
        } else if !self.catalog_probed {
            modes.push(Mode::Probe);
            modes.push(Mode::Ask);
            modes.push(Mode::Abstain);
        } else {
            modes.push(Mode::Probe);
            modes.push(Mode::Read);
            modes.push(Mode::Ask);
            modes.push(Mode::Write);
            if !self.write_committed_in_task
                || self.verified_after_write
                || !self.fail_result_before_verify
            {
                modes.push(Mode::Result);
            }
            modes.push(Mode::Abstain);
        }
        Ok(LegalModeSet::new(modes))
    }

    fn payload_grammar_spec(&self, _mode: Mode) -> std::result::Result<GrammarCartridgeSpec, Self::Error> {
        Ok(GrammarCartridgeSpec::Unconstrained)
    }

    fn classify_step_disposition(&self, mode: Mode, payload: &str) -> TurnStepDisposition {
        match mode {
            Mode::Probe | Mode::Read => TurnStepDisposition::AutoContinueDb,
            Mode::Write => {
                if self.yolo {
                    TurnStepDisposition::AutoContinueDb
                } else {
                    TurnStepDisposition::SuspendForAsk {
                        lead_in_prose: String::new(),
                        widget: AskWidgetKind::WriteSqlConfirm {
                            sql: payload.trim().to_string(),
                        },
                    }
                }
            }
            Mode::Ask | Mode::Result | Mode::Abstain => TurnStepDisposition::YieldToPrompt,
        }
    }

    fn execute_action(
        &mut self,
        action: &TypedTurnAction,
        ask_callback: &mut dyn FnMut(&str) -> std::result::Result<portia_core::SessionInterruptReply, BoxedEnvError>,
    ) -> Self::Observation {
        self.next_seq += 1;
        let id = format!("ev-{:04}", self.next_seq);
        match action {
            TypedTurnAction::ProbeSchema { sql } => {
                self.catalog_probed = true;
                MockObs::ok_json(id, Mode::Probe, serde_json::json!({"ok": true, "probe": sql, "tables": ["accounts"]}))
            }
            TypedTurnAction::ReadQuery { sql } => {
                self.row_read = true;
                if self.write_committed_in_task {
                    self.verified_after_write = true;
                }
                MockObs::ok_json(id, Mode::Read, serde_json::json!({"ok": true, "read": sql, "rows": [{"id": 7}]}))
            }
            TypedTurnAction::AskUser { question } => match ask_callback(question) {
                Ok(raw_reply) => {
                    use portia_core::SessionInterruptReply;
                    let trimmed = match &raw_reply {
                        SessionInterruptReply::ClarifyAnswer(text) | SessionInterruptReply::PartialClarification(text) | SessionInterruptReply::PrematureAskNudge(text) => text.trim(),
                        SessionInterruptReply::ApproveWrite | SessionInterruptReply::VetoWrite
                        | SessionInterruptReply::ReviseWrite { .. } | SessionInterruptReply::YieldTerminalAsk => "",
                    };
                    if trimmed.is_empty() {
                        MockObs::err_msg(
                            id,
                            Mode::Ask,
                            "Interactive [MODE: Ask] reply must not be empty",
                            serde_json::json!({"ok": false, "error": "empty reply"}),
                        )
                    } else {
                        let mut obs = MockObs::ok_json(
                            id,
                            Mode::Ask,
                            serde_json::json!({"clarification": trimmed, "status": "CLARIFIED"}),
                        );
                        obs.ask_reply = Some(trimmed.to_string());
                        obs
                    }
                }
                Err(e) => MockObs::err_msg(
                    id,
                    Mode::Ask,
                    e.to_string(),
                    serde_json::json!({"ok": false, "error": e.to_string()}),
                ),
            },
            TypedTurnAction::WriteMutation { sql } => {
                if self.return_read_for_write {
                    return MockObs::ok_json(id, Mode::Read, serde_json::json!({"rows": []}));
                }
                if !self.yolo {
                    let reply = match ask_callback(sql) {
                        Ok(parsed) => parsed,
                        Err(e) => {
                            return MockObs::err_msg(
                                id,
                                Mode::Write,
                                e.to_string(),
                                serde_json::json!({"ok": false}),
                            );
                        }
                    };
                    match reply {
                        portia_core::SessionInterruptReply::ApproveWrite => {}
                        portia_core::SessionInterruptReply::VetoWrite => {
                            self.write_confirm = WriteConfirmState::OperatorVetoed;
                            let mut obs = MockObs::ok_json(
                                id,
                                Mode::Write,
                                serde_json::json!({"rows_affected": 0, "status": "REJECTED_BY_OPERATOR"}),
                            );
                            obs.ask_reply = Some("DENY".to_string());
                            return obs;
                        }
                        portia_core::SessionInterruptReply::ReviseWrite { operator_note: note } => {
                            let mut obs = MockObs::ok_json(
                                id,
                                Mode::Write,
                                serde_json::json!({
                                    "operator_note": note,
                                    "rows_affected": 0,
                                    "status": "REJECTED_WITH_FEEDBACK",
                                }),
                            );
                            obs.ask_reply = Some(note);
                            return obs;
                        }
                        portia_core::SessionInterruptReply::ClarifyAnswer(_) | portia_core::SessionInterruptReply::PartialClarification(_)
                        | portia_core::SessionInterruptReply::PrematureAskNudge(_)
                        | portia_core::SessionInterruptReply::YieldTerminalAsk => panic!("unexpected mock write reply"),
                    }
                }
                if sql.contains("FK_ERROR") {
                    return MockObs::err_msg(
                        id,
                        Mode::Write,
                        "FOREIGN KEY constraint failed",
                        serde_json::json!({"error": "FOREIGN KEY constraint failed", "status": "ERROR"}),
                    );
                }
                if !sql.contains("IDEMPOTENT") {
                    self.version += 1;
                }
                self.write_committed_in_task = true;
                self.verified_after_write = false;
                let mut obs = MockObs::ok_json(id, Mode::Write, serde_json::json!({"rows_affected": 1, "status": "OK"}));
                obs.rows_affected = 1;
                obs
            }
            TypedTurnAction::SubmitResult { payload, .. } => {
                if self.write_committed_in_task && !self.verified_after_write {
                    return MockObs::err_msg(
                        id,
                        Mode::Result,
                        "UnverifiedWriteResult: must READ after WRITE",
                        serde_json::json!({"ok": false}),
                    );
                }
                MockObs {
                    id,
                    mode: Mode::Result,
                    ok: true,
                    err: None,
                    rows_affected: 0,
                    ask_reply: None,
                    chat_cont: false,
                    body_json: serde_json::json!(payload).to_string(),
                }
            }
            TypedTurnAction::AbstainTask { abstain_json } => MockObs {
                id,
                mode: Mode::Abstain,
                ok: true,
                err: None,
                rows_affected: 0,
                ask_reply: None,
                chat_cont: false,
                body_json: abstain_json.to_string(),
            },
        }
    }

    fn chitchat_ask_observation(&self, ui_turn_index: usize) -> Self::Observation {
        MockObs {
            id: format!("chitchat-{ui_turn_index:04}"),
            mode: Mode::Ask,
            ok: true,
            err: None,
            rows_affected: 0,
            ask_reply: None,
            chat_cont: true,
            body_json: serde_json::json!({"ok": true, "chat": true}).to_string(),
        }
    }
}


pub fn calibration_header(mode: Mode) -> portia_runtime::CalibrationTurnTokens {
    portia_runtime::CalibrationTurnTokens::new(mode, mode_tokens(mode).into_iter()
        .map(|(id, piece)| (id, piece.to_owned())).collect(), portia_core::bpe::TOKEN_NEWLINE).unwrap()
}
