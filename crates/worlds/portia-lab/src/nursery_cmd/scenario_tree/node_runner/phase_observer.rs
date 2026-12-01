//! Test-only capture at the native runtime's pre-sampling grammar boundary.

use portia_core::relay::TypedTurnAction;
use portia_core::{
    GrammarCartridgeSpec, LegalModeSet, Mode, PriorReadState, SessionInterruptReply,
    TurnStepDisposition, WriteConfirmState,
};
use portia_runtime::{BoxedEnvError, EpistemicDomainEnv};
use portia_sql::session::{DriverObservation, LiveSqlSessionDriver};
use portia_sql::{DiscoveryPhase, EpistemicPhaseState, PendingWriteObligation};
use serde::Serialize;
use std::{cell::RefCell, collections::BTreeMap};

#[derive(Debug, Serialize)]
pub(in crate::nursery_cmd) struct PhaseObservation {
    pub node_id: usize,
    pub turn_index: usize,
    pub ui_turn_index: usize,
    pub sampling_point: &'static str,
    pub state_version: u64,
    #[serde(with = "Phase")]
    pub phase: EpistemicPhaseState,
    pub legal_modes: Vec<Mode>,
    pub specs_by_mode: BTreeMap<Mode, GrammarCartridgeSpec>,
}

#[derive(Serialize)]
#[serde(remote = "EpistemicPhaseState")]
struct Phase {
    #[serde(with = "Discovery")]
    discovery: DiscoveryPhase,
    #[serde(with = "PendingWrite")]
    pending_write: PendingWriteObligation,
    write_confirm: WriteConfirmState,
    commit: portia_sql::TaskCommitState,
    ask_answered_in_task: bool,
    unchanged_repeat_read_exhausted: bool,
    epoch_relations_saturated: bool,
    prior_read: PriorReadState,
}

#[derive(Serialize)]
#[serde(remote = "DiscoveryPhase", rename_all = "snake_case")]
enum Discovery {
    TaskStart,
    Probing,
    DataObserved,
}

#[derive(Serialize)]
#[serde(remote = "PendingWriteObligation", rename_all = "snake_case")]
enum PendingWrite {
    None,
    UnresolvedRollback,
    PendingOperatorRevise,
}

struct TurnLocation {
    node_id: usize,
    turn_index: usize,
    ui_turn_index: usize,
}

#[derive(Default)]
struct Capture {
    started: Option<TurnLocation>,
    rows: Vec<PhaseObservation>,
}

thread_local! {
    static CAPTURE: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

pub(in crate::nursery_cmd) fn with_phase_observer<T>(
    run: impl FnOnce() -> T,
) -> (T, Vec<PhaseObservation>) {
    // Keep nested fixtures independent and restore the calling scope even on panic.
    struct Restore(Option<Capture>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CAPTURE.set(self.0.take());
        }
    }
    let _restore = Restore(CAPTURE.replace(Some(Capture::default())));
    let result = run();
    let capture = CAPTURE
        .take()
        .expect("phase capture installed by this scope");
    (result, capture.rows)
}

pub(super) fn turn_started(node_id: usize, turn_index: usize, ui_turn_index: usize) {
    CAPTURE.with_borrow_mut(|capture| {
        if let Some(capture) = capture {
            capture.started = Some(TurnLocation {
                node_id,
                turn_index,
                ui_turn_index,
            });
        }
    });
}

pub(super) struct ObservedDriver<'a>(pub(super) &'a mut LiveSqlSessionDriver);

impl EpistemicDomainEnv for ObservedDriver<'_> {
    fn sql_session_socket(&self) -> Option<portia_sql_types::SqlSessionSocket> {
        self.0.sql_session_socket()
    }
    fn last_disclosed_access(&self) -> Option<portia_sql_types::SessionAccessMode> {
        self.0.last_disclosed_access()
    }
    fn record_disclosed_access(&mut self, access: portia_sql_types::SessionAccessMode) {
        self.0.record_disclosed_access(access);
    }

    type Observation = DriverObservation;
    type Error = anyhow::Error;

    fn begin_new_task(&mut self) {
        self.0.begin_new_task();
    }

    fn reset_epistemic_session(&mut self) {
        self.0.reset_epistemic_session();
    }

    fn state_version(&self) -> u64 {
        self.0.state_version()
    }

    fn write_confirm_state(&self) -> WriteConfirmState {
        self.0.write_confirm_state()
    }

    fn legal_modes(&self) -> anyhow::Result<LegalModeSet> {
        self.0.legal_modes()
    }

    fn payload_grammar_spec(&self, mode: Mode) -> anyhow::Result<GrammarCartridgeSpec> {
        self.0.payload_grammar_spec(mode)
    }

    fn prepare_turn_legal_grammars(
        &self,
    ) -> Result<(LegalModeSet, BTreeMap<Mode, GrammarCartridgeSpec>), BoxedEnvError> {
        let (modes, specs) = self.0.prepare_turn_legal_grammars()?;
        CAPTURE.with_borrow_mut(|capture| {
            if let Some(capture) = capture {
                let location = capture
                    .started
                    .take()
                    .expect("native TurnStarted precedes grammar preparation");
                capture.rows.push(PhaseObservation {
                    node_id: location.node_id,
                    turn_index: location.turn_index,
                    ui_turn_index: location.ui_turn_index,
                    sampling_point: "pre_turn",
                    state_version: self.0.state_version(),
                    phase: self.0.task_epistemic_phase(),
                    legal_modes: modes.as_slice().to_vec(),
                    specs_by_mode: specs.clone(),
                });
            }
        });
        Ok((modes, specs))
    }

    fn classify_step_disposition(&self, mode: Mode, payload: &str) -> TurnStepDisposition {
        self.0.classify_step_disposition(mode, payload)
    }

    fn execute_action(
        &mut self,
        action: &TypedTurnAction,
        ask_callback: &mut dyn FnMut(&str) -> Result<SessionInterruptReply, BoxedEnvError>,
    ) -> DriverObservation {
        EpistemicDomainEnv::execute_action(self.0, action, ask_callback)
    }

    fn chitchat_ask_observation(&self, ui_turn_index: usize) -> DriverObservation {
        self.0.chitchat_ask_observation(ui_turn_index)
    }
}

#[test]
fn nested_fixtures_capture_only_their_own_native_grammar() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let mut sql = LiveSqlSessionDriver::open(
        portia_sql::DbTarget::SqliteFile(file.path().into()),
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    let native = sql.prepare_turn_legal_grammars().unwrap();
    let (inner_rows, outer_rows) = with_phase_observer(|| {
        turn_started(0, 0, 0);
        let (prepared, inner_rows) = with_phase_observer(|| {
            turn_started(2, 1, 3);
            ObservedDriver(&mut sql)
                .prepare_turn_legal_grammars()
                .unwrap()
        });
        assert_eq!(prepared, native);
        assert_eq!(
            ObservedDriver(&mut sql)
                .prepare_turn_legal_grammars()
                .unwrap(),
            native
        );
        inner_rows
    });
    let check = |rows: &[super::PhaseObservation], node, turn, ui_turn| {
        let [row] = rows else {
            panic!("expected a single captured turn")
        };
        assert_eq!(row.node_id, node);
        assert_eq!(row.turn_index, turn);
        assert_eq!(row.ui_turn_index, ui_turn);
        assert_eq!(row.phase, sql.task_epistemic_phase());
        assert_eq!(row.legal_modes, native.0.as_slice());
        assert_eq!(row.specs_by_mode, native.1);
    };
    check(&inner_rows, 2, 1, 3);
    check(&outer_rows, 0, 0, 0);
}
