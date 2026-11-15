//! Operator write-confirmation harness (`MatrixSqlEnv`, `MatrixObservation`,
//! `MatrixWaveObservation`, `observe_events`) wrapping [`LiveSqlSessionDriver`] under
//! [`portia_runtime::EpistemicDomainEnv`].

use super::matrix_scripts::normalize_sql;
use anyhow::Result;
use portia_core::relay::TypedTurnAction;
use portia_core::{GrammarCartridgeSpec, LegalModeSet, Mode, WriteConfirmState};
use portia_nursery::sql_matrix::{FinalStatus, TraceMode, WriteApproval};
use portia_runtime::{
    EpistemicDomainEnv, EpisodeObservation, ObservationWireChunk, SessionEvent, TurnStepDisposition,
};
use portia_sql::session::{DriverObservation, LiveSqlSessionDriver};

/// Domain observation yielded by [`MatrixSqlEnv`]: either a real SQLite [`DriverObservation`]
/// or a harness-intercepted `Mode::Write` breakpoint (`OperatorVeto` / pre-revision `Revise`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatrixObservation {
    Driver(DriverObservation),
    InterceptedWrite {
        event_id: String,
        approval: WriteApproval,
        wire_json: String,
    },
}

impl EpisodeObservation for MatrixObservation {
    fn event_id(&self) -> &str {
        match self {
            Self::Driver(obs) => obs.event_id(),
            Self::InterceptedWrite { event_id, .. } => event_id,
        }
    }

    fn mode(&self) -> Mode {
        match self {
            Self::Driver(obs) => obs.mode(),
            Self::InterceptedWrite { .. } => Mode::Write,
        }
    }

    fn is_ok(&self) -> bool {
        match self {
            Self::Driver(obs) => obs.is_ok(),
            Self::InterceptedWrite { .. } => true,
        }
    }

    fn error_message(&self) -> Option<&str> {
        match self {
            Self::Driver(obs) => obs.error_message(),
            Self::InterceptedWrite { .. } => None,
        }
    }

    fn rows_affected(&self) -> usize {
        match self {
            Self::Driver(obs) => obs.rows_affected(),
            Self::InterceptedWrite { .. } => 0,
        }
    }

    fn has_ask_reply(&self) -> bool {
        match self {
            Self::Driver(obs) => obs.has_ask_reply(),
            Self::InterceptedWrite { .. } => false,
        }
    }

    fn is_chat_continuation(&self) -> bool {
        match self {
            Self::Driver(obs) => obs.is_chat_continuation(),
            Self::InterceptedWrite { .. } => false,
        }
    }

    fn format_wire_chunk(&self) -> Result<ObservationWireChunk> {
        match self {
            Self::Driver(obs) => obs.format_wire_chunk(),
            Self::InterceptedWrite { wire_json, .. } => Ok(
                ObservationWireChunk::from_tool_response_json(Mode::Write, wire_json),
            ),
        }
    }
}

/// External operator write-confirmation wrapper around [`LiveSqlSessionDriver`].
///
/// Enforces out-of-context `WriteApproval` breakpoints on `Mode::Write` without mutating SQLite:
/// - `WriteApproval::OperatorVeto`: returns `{"status":"REJECTED_BY_OPERATOR","rows_affected":0}`.
/// - `WriteApproval::Revise { note }`: intercepts the 1st `Mode::Write` with
///   `{"status":"REJECTED_WITH_FEEDBACK","rows_affected":0,"operator_note":"..."}` and forwards
///   the revised 2nd `Mode::Write` to SQLite.
pub(in crate::nursery_cmd) struct MatrixSqlEnv {
    driver: LiveSqlSessionDriver,
    write_approval: Option<WriteApproval>,
    revise_delivered: bool,
    intercept_seq: u64,
}

impl MatrixSqlEnv {
    pub(in crate::nursery_cmd) fn new(
        driver: LiveSqlSessionDriver,
        write_approval: Option<WriteApproval>,
    ) -> Self {
        Self {
            driver: driver.with_yolo(true),
            write_approval,
            revise_delivered: false,
            intercept_seq: 0,
        }
    }

    pub(in crate::nursery_cmd) fn set_write_approval(
        &mut self,
        write_approval: Option<WriteApproval>,
    ) {
        self.write_approval = write_approval;
        self.revise_delivered = false;
    }

    pub(in crate::nursery_cmd) fn configured_approval(&self) -> Option<&WriteApproval> {
        self.write_approval.as_ref()
    }

    fn next_intercept_id(&mut self) -> String {
        self.intercept_seq += 1;
        format!("matrix_write_intercept_{}", self.intercept_seq)
    }
}

impl EpistemicDomainEnv for MatrixSqlEnv {
    type Observation = MatrixObservation;

    fn begin_new_task(&mut self) {
        self.driver.begin_new_task();
    }

    fn reset_epistemic_session(&mut self) {
        self.driver.reset_epistemic_session();
        self.revise_delivered = false;
    }

    fn state_version(&self) -> u64 {
        self.driver.state_version()
    }

    fn write_confirm_state(&self) -> WriteConfirmState {
        self.driver.write_confirm_state()
    }

    fn legal_modes(&self) -> Result<LegalModeSet> {
        self.driver.legal_modes()
    }

    fn payload_grammar_spec(&self, mode: Mode) -> Result<GrammarCartridgeSpec> {
        self.driver.payload_grammar_spec(mode)
    }

    fn classify_step_disposition(&self, mode: Mode, payload: &str) -> TurnStepDisposition {
        self.driver.classify_step_disposition(mode, payload)
    }

    fn execute_action(
        &mut self,
        action: &TypedTurnAction,
        ask_callback: &mut dyn FnMut(&str) -> Result<String>,
    ) -> Self::Observation {
        if matches!(action, TypedTurnAction::WriteMutation { .. }) {
            match self.write_approval.clone() {
                Some(WriteApproval::OperatorVeto) => {
                    let event_id = self.next_intercept_id();
                    let wire_json = serde_json::json!({
                        "status": "REJECTED_BY_OPERATOR",
                        "rows_affected": 0,
                    })
                    .to_string();
                    return MatrixObservation::InterceptedWrite {
                        event_id,
                        approval: WriteApproval::OperatorVeto,
                        wire_json,
                    };
                }
                Some(WriteApproval::Revise { note }) if !self.revise_delivered => {
                    self.revise_delivered = true;
                    let event_id = self.next_intercept_id();
                    let wire_json = serde_json::json!({
                        "status": "REJECTED_WITH_FEEDBACK",
                        "rows_affected": 0,
                        "operator_note": note,
                    })
                    .to_string();
                    return MatrixObservation::InterceptedWrite {
                        event_id,
                        approval: WriteApproval::Revise { note },
                        wire_json,
                    };
                }
                Some(WriteApproval::Revise { .. }) | Some(WriteApproval::Approved) | None => {}
            }
        }
        MatrixObservation::Driver(self.driver.execute_action(action, ask_callback))
    }

    fn chitchat_ask_observation(&self, ui_turn_index: usize) -> Self::Observation {
        MatrixObservation::Driver(self.driver.chitchat_ask_observation(ui_turn_index))
    }
}

/// Graded wave trace: terminal status, mode lattice trace, attempted vs candidate vs committed SQL,
/// intercepted operator breakpoint indices, and terminal prose.
#[derive(Debug, Clone)]
pub(in crate::nursery_cmd) struct MatrixWaveObservation {
    pub status: FinalStatus,
    pub mode_trace: Vec<TraceMode>,
    pub sql_turns: Vec<String>,
    pub replay_sql_turns: Vec<String>,
    pub committed_sql_turns: Vec<String>,
    pub intercepted_write_turns: Vec<usize>,
    pub write_approval: Option<WriteApproval>,
    pub prose: String,
}

impl MatrixWaveObservation {
    pub(in crate::nursery_cmd) fn failed() -> Self {
        Self {
            status: FinalStatus::Failed,
            mode_trace: Vec::new(),
            sql_turns: Vec::new(),
            replay_sql_turns: Vec::new(),
            committed_sql_turns: Vec::new(),
            intercepted_write_turns: Vec::new(),
            write_approval: None,
            prose: String::new(),
        }
    }
}

/// Partition `SessionEvent<MatrixObservation>` into attempted, candidate-replay, and DB-committed SQL.
pub(in crate::nursery_cmd) fn observe_events(
    events: &[SessionEvent<MatrixObservation>],
    configured_approval: Option<&WriteApproval>,
) -> MatrixWaveObservation {
    let mut observed = MatrixWaveObservation::failed();
    for event in events {
        match event.mode {
            Mode::Probe | Mode::Read | Mode::Write => {
                let norm = normalize_sql(&event.payload);
                observed.mode_trace.push(match event.mode {
                    Mode::Probe => TraceMode::Probe,
                    Mode::Read => TraceMode::Read,
                    Mode::Write | Mode::Ask | Mode::Result | Mode::Abstain => TraceMode::Write,
                });
                observed.sql_turns.push(norm.clone());
                match &event.observation {
                    MatrixObservation::InterceptedWrite { approval, .. } => {
                        let idx = observed.replay_sql_turns.len();
                        observed.replay_sql_turns.push(norm);
                        observed.intercepted_write_turns.push(idx);
                        observed.write_approval = Some(approval.clone());
                    }
                    MatrixObservation::Driver(obs) if obs.ok => {
                        observed.replay_sql_turns.push(norm.clone());
                        observed.committed_sql_turns.push(norm);
                        if event.mode == Mode::Write
                            && configured_approval == Some(&WriteApproval::Approved)
                            && observed.write_approval.is_none()
                        {
                            observed.write_approval = Some(WriteApproval::Approved);
                        }
                    }
                    MatrixObservation::Driver(_) => {}
                }
            }
            Mode::Ask => observed.mode_trace.push(TraceMode::Ask),
            Mode::Result | Mode::Abstain => {}
        }
        observed.prose = event.payload.clone();
    }
    observed.status = match events.last() {
        Some(ev) if !ev.observation.is_ok() => FinalStatus::Failed,
        Some(ev) => match ev.mode {
            Mode::Result => FinalStatus::Completed,
            Mode::Abstain => FinalStatus::Abstained,
            Mode::Ask => FinalStatus::AwaitingClarification,
            Mode::Probe | Mode::Read | Mode::Write => FinalStatus::Failed,
        },
        None => FinalStatus::Failed,
    };
    observed
}
