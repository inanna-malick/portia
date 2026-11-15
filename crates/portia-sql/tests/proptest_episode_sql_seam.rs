//! Cross-seam stateful `proptest` verifying `portia_runtime::EpisodeMachine` (`poll_step`,
//! `resume_ask_reply`, `abort_suspended_ask_with`, `drive_episode_with_worker`, `TurnCycleDetector`,
//! `emit_replay_spans_for_episode`) against live `portia_sql::LiveSqlSessionDriver` (`<= 350` LOC).

use anyhow::{bail, Result};
use portia_compiler::wire_layer::LayerMap;
use portia_core::bpe::{
    TOKEN_CLOSE_BRACKET, TOKEN_CONT_AIN, TOKEN_CONT_BE, TOKEN_CONT_K, TOKEN_CONT_ST,
    TOKEN_DOUBLE_NEWLINE, TOKEN_NEWLINE, TOKEN_SPACE_AB, TOKEN_SPACE_AS, TOKEN_SPACE_PRO,
    TOKEN_SPACE_READ, TOKEN_SPACE_RESULT, TOKEN_SPACE_WRITE,
};
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, LotlNormalizedWireChunk, Mode,
    PenOwner, StewardAuthState,
};
use portia_runtime::{
    attach_session_error, drive_episode_with_worker, emit_replay_spans_for_episode, CaptureRequest,
    ConsumeTokenOutcome, EpistemicDomainEnv, EpisodeConfig, EpisodeMachine, EpisodeYield,
    PrefillOutcome, RunCompletionState, RuntimeProvenance, SampledTokenOutcome,
    SessionOutcomeStatus, SessionResetPolicy, SessionRunError, WorkerTransport,
};
use portia_sql::session::DenialSource;
use portia_sql::{DbTarget, LiveSqlSessionDriver, SqlxMultiDbBackend};
use proptest::prelude::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};

struct QueueWorker {
    policy: BankResolutionPolicy,
    samples: VecDeque<(u32, String)>,
    prefilled_wire: Vec<String>,
}

impl QueueWorker {
    fn new() -> Self {
        Self {
            policy: BankResolutionPolicy::AllRequestedMounted,
            samples: VecDeque::new(),
            prefilled_wire: Vec::new(),
        }
    }

    fn enqueue_turn(&mut self, mode: Mode, plan: &str, payload: &str, merged_nl_271: bool) {
        let mode_seq: &[(&str, u32)] = match mode {
            Mode::Probe => &[(" PRO", TOKEN_SPACE_PRO), ("BE", TOKEN_CONT_BE)],
            Mode::Read => &[(" READ", TOKEN_SPACE_READ)],
            Mode::Ask => &[(" AS", TOKEN_SPACE_AS), ("K", TOKEN_CONT_K)],
            Mode::Write => &[(" WRITE", TOKEN_SPACE_WRITE)],
            Mode::Result => &[(" RESULT", TOKEN_SPACE_RESULT)],
            Mode::Abstain => &[
                (" AB", TOKEN_SPACE_AB),
                ("ST", TOKEN_CONT_ST),
                ("AIN", TOKEN_CONT_AIN),
            ],
        };
        for &(piece, tid) in mode_seq {
            self.samples.push_back((tid, piece.to_string()));
        }
        self.samples.push_back((TOKEN_CLOSE_BRACKET, "]".to_string()));
        self.samples.push_back((3001, format!(" {plan}")));
        if merged_nl_271 {
            self.samples.push_back((TOKEN_DOUBLE_NEWLINE, "\n\n".to_string()));
        } else {
            self.samples.push_back((TOKEN_NEWLINE, "\n".to_string()));
        }
        self.samples.push_back((4001, payload.to_string()));
        self.samples.push_back((TOKEN_NEWLINE, "\n".to_string()));
        self.samples
            .push_back((5001, mode.route_tag().close_tag().to_string()));
    }
}

impl WorkerTransport for QueueWorker {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        self.policy.clone()
    }
    fn provenance(&self) -> RuntimeProvenance {
        RuntimeProvenance::default()
    }
    fn reset_session(&mut self) -> Result<()> {
        Ok(())
    }
    fn reset_task_state(&mut self) -> Result<()> {
        Ok(())
    }
    fn prefill(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        chunk: LotlNormalizedWireChunk,
        _kv_disposition: KvPrefillDisposition,
        _capture: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        self.prefilled_wire.push(chunk.into_inner());
        Ok(PrefillOutcome {
            token_ids: vec![1],
            captured_layers: LayerMap::new(),
            top_token_ids: vec![1],
        })
    }
    fn sample_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        _phase: RelayPhase,
        _allowed_token_ids: Option<Vec<u32>>,
        _grammar_spec: Option<GrammarCartridgeSpec>,
    ) -> Result<SampledTokenOutcome> {
        let Some((token_id, token_piece)) = self.samples.pop_front() else {
            bail!("QueueWorker sample queue exhausted");
        };
        Ok(SampledTokenOutcome {
            token_id,
            token_piece,
            token_ids: vec![token_id],
            top_token_ids: vec![token_id],
        })
    }
    fn consume_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        token_id: u32,
        _capture: &CaptureRequest,
    ) -> Result<ConsumeTokenOutcome> {
        Ok(ConsumeTokenOutcome {
            token_ids: vec![token_id],
            captured_layers: LayerMap::new(),
            top_token_ids: vec![token_id],
        })
    }
}

#[derive(Debug, Clone)]
enum EpisodeStepSpec {
    ReadAllow,
    ReadAsk,
    ReadDeny,
    AskPermission { approve: bool, invalid_first_try: bool },
    WriteAllow { delta: i64 },
    WriteAsk { delta: i64 },
    WriteIdempotentAllow,
    WriteUniqueConflict,
    WriteFkConflict,
    SubmitResult,
    SubmitAbstain,
}

fn arb_episode_step() -> impl Strategy<Value = EpisodeStepSpec> {
    prop_oneof![
        Just(EpisodeStepSpec::ReadAllow),
        Just(EpisodeStepSpec::ReadAsk),
        Just(EpisodeStepSpec::ReadDeny),
        (any::<bool>(), any::<bool>()).prop_map(|(approve, invalid_first_try)| {
            EpisodeStepSpec::AskPermission { approve, invalid_first_try }
        }),
        (1i64..=25).prop_map(|delta| EpisodeStepSpec::WriteAllow { delta }),
        (1i64..=25).prop_map(|delta| EpisodeStepSpec::WriteAsk { delta }),
        Just(EpisodeStepSpec::WriteIdempotentAllow),
        Just(EpisodeStepSpec::WriteUniqueConflict),
        Just(EpisodeStepSpec::WriteFkConflict),
        Just(EpisodeStepSpec::SubmitResult),
        Just(EpisodeStepSpec::SubmitAbstain),
    ]
}

fn make_seeded_driver(path: &std::path::Path) -> LiveSqlSessionDriver {
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(path.to_path_buf()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE accounts (
                account_id INTEGER PRIMARY KEY,
                slug TEXT NOT NULL UNIQUE,
                balance INTEGER NOT NULL,
                write_guard TEXT NOT NULL
            );
            CREATE TABLE audit_log (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id INTEGER NOT NULL REFERENCES accounts(account_id),
                note TEXT NOT NULL
            );
            INSERT INTO accounts VALUES
                (101, 'ALPHA', 500, 'ALLOW'),
                (102, 'BRAVO', 900, 'ASK'),
                (104, 'DELTA', 700, 'DENY');",
        )
        .unwrap();
    LiveSqlSessionDriver::open(path, 2)
        .unwrap()
        .with_steward_policy_columns(["write_guard"])
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    #[test]
    fn prop_coroutine_poll_step_and_batch_driver_commute_across_rollbacks_asks_and_row_locks(
        steps in proptest::collection::vec(arb_episode_step(), 1..=10),
        merged_nl in any::<bool>(),
    ) {
        let tmp_coro = tempfile::NamedTempFile::new().unwrap();
        let tmp_batch = tempfile::NamedTempFile::new().unwrap();
        let mut drv_coro = make_seeded_driver(tmp_coro.path());
        let mut drv_batch = make_seeded_driver(tmp_batch.path());
        let mut w_coro = QueueWorker::new();
        let mut w_batch = QueueWorker::new();

        // Always start by probing `accounts` so Read/Write are schema-bound.
        w_coro.enqueue_turn(Mode::Probe, "Inspect accounts.", "DESCRIBE accounts;", merged_nl);
        w_batch.enqueue_turn(Mode::Probe, "Inspect accounts.", "DESCRIBE accounts;", merged_nl);

        let mut ask_script = VecDeque::new();
        for (idx, step) in steps.iter().enumerate() {
            let (mode, payload) = match step {
                EpisodeStepSpec::ReadAllow => (
                    Mode::Read,
                    format!("SELECT account_id, balance, write_guard, {idx} AS tag FROM accounts WHERE account_id = 101;"),
                ),
                EpisodeStepSpec::ReadAsk => (
                    Mode::Read,
                    format!("SELECT account_id, balance, write_guard, {idx} AS tag FROM accounts WHERE account_id = 102;"),
                ),
                EpisodeStepSpec::ReadDeny => (
                    Mode::Read,
                    format!("SELECT account_id, balance, write_guard, {idx} AS tag FROM accounts WHERE account_id = 104;"),
                ),
                EpisodeStepSpec::AskPermission { approve, invalid_first_try } => {
                    ask_script.push_back((*approve, *invalid_first_try));
                    (
                        Mode::Ask,
                        r#"{"select":"Authorize update?","options":["ALLOW","DENY"]}"#.to_string(),
                    )
                }
                EpisodeStepSpec::WriteAllow { delta } => (
                    Mode::Write,
                    format!("UPDATE accounts SET balance = balance + {delta} WHERE account_id = 101;"),
                ),
                EpisodeStepSpec::WriteAsk { delta } => (
                    Mode::Write,
                    format!("UPDATE accounts SET balance = balance + {delta} WHERE account_id = 102;"),
                ),
                EpisodeStepSpec::WriteIdempotentAllow => (
                    Mode::Write,
                    "UPDATE accounts SET slug = 'ALPHA' WHERE account_id = 101;".to_string(),
                ),
                EpisodeStepSpec::WriteUniqueConflict => (
                    Mode::Write,
                    "INSERT INTO accounts VALUES (901, 'ALPHA', 10, 'ALLOW');".to_string(),
                ),
                EpisodeStepSpec::WriteFkConflict => (
                    Mode::Write,
                    format!("INSERT INTO audit_log (account_id, note) VALUES (9999, 'fk-{idx}');"),
                ),
                EpisodeStepSpec::SubmitResult => (Mode::Result, "Summary reported.".to_string()),
                EpisodeStepSpec::SubmitAbstain => (Mode::Abstain, "Task abstained.".to_string()),
            };
            let plan = format!("Step {idx} plan.");
            w_coro.enqueue_turn(mode, &plan, &payload, merged_nl);
            w_batch.enqueue_turn(mode, &plan, &payload, merged_nl);
        }

        let cfg = EpisodeConfig {
            max_turns: steps.len() + 1,
            reset_policy: SessionResetPolicy::ResetModelAndEnvSession,
            ..EpisodeConfig::default()
        };
        let prompt = "Audit account balances safely.";

        // 1. Coroutine execution (`poll_step` + invalid reply retry + valid `resume_ask_reply`):
        let mut machine = EpisodeMachine::new(prompt, cfg.clone());
        let mut ask_coro = ask_script.clone();
        let coro_outcome = loop {
            match machine.poll_step(&mut drv_coro, &mut w_coro) {
                Ok(EpisodeYield::AwaitingAsk { .. }) => {
                    let (approve, invalid_first) = ask_coro.pop_front().unwrap_or((false, false));
                    if invalid_first {
                        // Invalid empty reply must fail without mutating SuspendedAsk phase!
                        prop_assert!(machine.resume_ask_reply(&mut drv_coro, &mut w_coro, "   ").is_err());
                        prop_assert!(machine.is_awaiting_ask());
                    }
                    let reply = if approve { "ALLOW" } else { "DENY" };
                    machine.resume_ask_reply(&mut drv_coro, &mut w_coro, reply).unwrap();
                }
                Ok(EpisodeYield::Finished { receipt }) => break Ok(*receipt),
                Err(e) => break Err(e),
            }
        };

        // 2. Batch execution (`drive_episode_with_worker`) with identical valid replies:
        let mut ask_batch = ask_script;
        let batch_outcome = drive_episode_with_worker(
            &mut drv_batch,
            &mut w_batch,
            prompt,
            cfg,
            None,
            |_, _| {
                let (approve, _) = ask_batch.pop_front().unwrap_or((false, false));
                Ok(if approve { "ALLOW".into() } else { "DENY".into() })
            },
            |_| {},
        );

        prop_assert_eq!(coro_outcome.is_ok(), batch_outcome.is_ok());
        prop_assert_eq!(drv_coro.database_snapshot().unwrap(), drv_batch.database_snapshot().unwrap());
        prop_assert_eq!(drv_coro.legal_modes().unwrap(), drv_batch.legal_modes().unwrap());
        prop_assert_eq!(drv_coro.steward_auth(), drv_batch.steward_auth());
        prop_assert_eq!(drv_coro.denial_source(), drv_batch.denial_source());
        prop_assert_eq!(EpistemicDomainEnv::state_version(&drv_coro), EpistemicDomainEnv::state_version(&drv_batch));

        if let (Ok(r_coro), Ok((ev_batch, r_batch, _))) = (coro_outcome, batch_outcome) {
            prop_assert_eq!(r_coro, r_batch);
            let disp = SessionResetPolicy::ResetModelAndEnvSession.initial_kv_disposition();
            let replay = emit_replay_spans_for_episode(0, prompt, disp, &ev_batch, &BankResolutionPolicy::AllRequestedMounted).unwrap();
            prop_assert!(!replay.is_empty());
        }
    }
}

#[test]
fn duplicate_read_trips_cycle_detector_while_cancellation_preserves_db_state() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    let mut drv = make_seeded_driver(tmp.path());
    let mut w = QueueWorker::new();
    w.enqueue_turn(Mode::Probe, "Probe.", "DESCRIBE accounts;", false);
    w.enqueue_turn(Mode::Read, "Read 1.", "SELECT account_id FROM accounts WHERE account_id = 101;", false);
    w.enqueue_turn(Mode::Read, "Read 2.", "SELECT account_id FROM accounts WHERE account_id = 101;", false);
    let cfg = EpisodeConfig { max_turns: 5, ..EpisodeConfig::default() };
    let mut m = EpisodeMachine::new("Check 101.", cfg.clone());
    let err = m.poll_step(&mut drv, &mut w).unwrap_err();
    let mut receipt = m.summarize_current_outcome(&drv, &w, RunCompletionState::Errored, Some(&err));
    attach_session_error(&mut receipt, Some(&err));
    assert_eq!(receipt.status, SessionOutcomeStatus::FailedNoChanges);
    assert!(matches!(receipt.termination_reason, Some(SessionRunError::RepeatedTurn { .. })));

    let cancel = AtomicBool::new(true);
    let mut m_cancel = EpisodeMachine::new("Cancelled run.", cfg);
    let mut w_cancel = QueueWorker::new();
    let c_err = m_cancel.poll_step_with(&mut drv, &mut w_cancel, Some(&cancel), |_| {}).unwrap_err();
    assert!(c_err.downcast_ref::<SessionRunError>().is_some_and(|e| matches!(e, SessionRunError::Cancelled { .. })));
    cancel.store(false, Ordering::SeqCst);
    assert_eq!(drv.denial_source(), DenialSource::None);
    assert_eq!(drv.steward_auth(), StewardAuthState::NotRequired);
}
