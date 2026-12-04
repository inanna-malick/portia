//! Cross-seam stateful `proptest` verifying `portia_runtime::EpisodeMachine` (`poll_step`,
//! `resume_ask_reply`, `drive_episode_with_worker`, `TurnCycleDetector`, `AskChitchatPolicy`,
//! `emit_replay_spans_for_episode`) against live `portia_sql::LiveSqlSessionDriver` ().

use portia_core::coords::LayerMap;
use portia_core::bpe::{TOKEN_CLOSE_BRACKET, TOKEN_DOUBLE_NEWLINE, TOKEN_NEWLINE, TOKEN_THINK_CLOSE};
use portia_core::proptest_support::qwen_token_fixtures::qwen35_mode_token_id;
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, NormalizedWireChunk, Mode,
    PenOwner, WriteConfirmState,
};
use portia_runtime::{
    drive_episode_with_worker, emit_replay_spans_for_episode, AskChitchatPolicy, AskWidgetKind,
    CaptureRequest, ConsumeTokenOutcome, EpistemicDomainEnv, EpisodeConfig, EpisodeMachine,
    EpisodeYield, PrefillOutcome, RuntimeProvenance, SampledTokenOutcome, SessionResetPolicy,
    SessionRunError, WorkerTransport,
};
use portia_sql::{DbTarget, LiveSqlSessionDriver, SqlxMultiDbBackend};
use proptest::prelude::*;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};

struct QueueWorker {
    policy: BankResolutionPolicy,
    samples: VecDeque<(u32, String)>,
    prefilled_wire: Vec<String>,
    kv_slots: BTreeMap<String, Vec<u32>>,
}

impl QueueWorker {
    fn new() -> Self {
        Self {
            policy: BankResolutionPolicy::AllRequestedMounted,
            samples: VecDeque::new(),
            prefilled_wire: Vec::new(),
            kv_slots: BTreeMap::new(),
        }
    }

    fn enqueue_turn(&mut self, mode: Mode, plan: &str, payload: &str, merged_nl_271: bool) {
        self.samples.push_back((TOKEN_THINK_CLOSE, "</think>".to_owned()));
        self.samples.push_back((qwen35_mode_token_id(mode), format!(" {}", mode.as_str())));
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
    fn bank_resolution_policy(&self) -> BankResolutionPolicy { self.policy.clone() }
    fn provenance(&self) -> RuntimeProvenance { RuntimeProvenance::default() }
    fn reset_session(&mut self) -> portia_runtime::Result<()> {
        self.kv_slots.remove("default");
        Ok(())
    }
    fn clone_kv_slot(&mut self, src: &str, dst: &str) -> portia_runtime::Result<bool> {
        let Some(tokens) = self.kv_slots.get(src).cloned() else { return Ok(false) };
        self.kv_slots.insert(dst.to_owned(), tokens);
        Ok(true)
    }
    fn drop_kv_slot(&mut self, slot: &str) -> portia_runtime::Result<bool> {
        Ok(self.kv_slots.remove(slot).is_some())
    }
    fn reset_task_state(&mut self) -> portia_runtime::Result<()> { Ok(()) }
    fn prefill(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        chunk: NormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
        _capture: &CaptureRequest,
    ) -> portia_runtime::Result<PrefillOutcome> {
        self.prefilled_wire.push(chunk.into_inner());
        let kv = self.kv_slots.entry("default".to_owned()).or_default();
        if kv_disposition.should_reset_kv() {
            kv.clear();
        }
        kv.push(1);
        Ok(PrefillOutcome { token_ids: vec![1], captured_layers: LayerMap::new(), top_token_ids: vec![1], ..PrefillOutcome::default() })
    }
    fn prefill_token_batches(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        batches: &[Vec<u32>],
        kv_disposition: KvPrefillDisposition,
    ) -> portia_runtime::Result<()> {
        let kv = self.kv_slots.get_mut("default").expect("active slot");
        if kv_disposition.should_reset_kv() {
            kv.clear();
        }
        kv.extend(batches.iter().flatten().copied());
        Ok(())
    }
    fn sample_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        _phase: RelayPhase,
        _allowed_token_ids: Option<Vec<u32>>,
        _grammar_spec: Option<GrammarCartridgeSpec>,
        _sampling: Option<portia_runtime::ThinkingSampling>,
    ) -> portia_runtime::Result<SampledTokenOutcome> {
        let Some((token_id, token_piece)) = self.samples.pop_front() else {
            return Err(portia_runtime::WorkerFatalError::ProtocolMismatch("QueueWorker sample queue exhausted".into()).into());
        };
        Ok(SampledTokenOutcome { token_id, token_piece, token_ids: vec![token_id], top_token_ids: vec![token_id] })
    }
    fn consume_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        token_id: u32,
        _capture: &CaptureRequest,
    ) -> portia_runtime::Result<ConsumeTokenOutcome> {
        self.kv_slots.get_mut("default").expect("active slot").push(token_id);
        Ok(ConsumeTokenOutcome { token_ids: vec![token_id], captured_layers: LayerMap::new(), top_token_ids: vec![token_id], ..ConsumeTokenOutcome::default() })
    }
}

#[derive(Debug, Clone, Copy)]
enum ConfirmChoice { Approve, Veto, Revise }

impl ConfirmChoice {
    fn reply(self, idx: usize) -> portia_core::SessionInterruptReply {
        match self {
            Self::Approve => portia_core::SessionInterruptReply::ApproveWrite,
            Self::Veto => portia_core::SessionInterruptReply::VetoWrite,
            Self::Revise => portia_core::SessionInterruptReply::ReviseWrite {operator_note: format!("double-check step {idx}")},
        }
    }
}

#[derive(Debug, Clone)]
enum EpisodeStepSpec {
    ReadRow101,
    ReadRow102,
    AskClarification { invalid_first_try: bool },
    WriteUpdate { delta: i64, choice: ConfirmChoice, invalid_first_try: bool },
    WriteIdempotent { choice: ConfirmChoice },
    WriteUniqueConflict { invalid_first_try: bool },
    WriteFkConflict { invalid_first_try: bool },
    SubmitResult,
    SubmitAbstain,
}

fn arb_confirm_choice() -> impl Strategy<Value = ConfirmChoice> {
    prop_oneof![
        Just(ConfirmChoice::Approve),
        Just(ConfirmChoice::Veto),
        Just(ConfirmChoice::Revise),
    ]
}

fn arb_episode_step() -> impl Strategy<Value = EpisodeStepSpec> {
    prop_oneof![
        Just(EpisodeStepSpec::ReadRow101),
        Just(EpisodeStepSpec::ReadRow102),
        any::<bool>().prop_map(|invalid_first_try| EpisodeStepSpec::AskClarification { invalid_first_try }),
        (1i64..=25, arb_confirm_choice(), any::<bool>()).prop_map(|(delta, choice, invalid_first_try)| {
            EpisodeStepSpec::WriteUpdate { delta, choice, invalid_first_try }
        }),
        arb_confirm_choice().prop_map(|choice| EpisodeStepSpec::WriteIdempotent { choice }),
        any::<bool>().prop_map(|invalid_first_try| EpisodeStepSpec::WriteUniqueConflict { invalid_first_try }),
        any::<bool>().prop_map(|invalid_first_try| EpisodeStepSpec::WriteFkConflict { invalid_first_try }),
        Just(EpisodeStepSpec::SubmitResult),
        Just(EpisodeStepSpec::SubmitAbstain),
    ]
}

fn make_seeded_driver(path: &std::path::Path) -> LiveSqlSessionDriver {
    make_seeded_driver_with_policy(path, portia_core::SessionWritePolicy::ConfirmWrites)
}

fn make_seeded_driver_with_policy(
    path: &std::path::Path,
    policy: portia_core::SessionWritePolicy,
) -> LiveSqlSessionDriver {
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(path.to_path_buf()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE accounts (
                account_id INTEGER PRIMARY KEY,
                slug TEXT NOT NULL UNIQUE,
                balance INTEGER NOT NULL,
                tier_code TEXT NOT NULL
            );
            CREATE TABLE audit_log (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id INTEGER NOT NULL REFERENCES accounts(account_id) ON DELETE RESTRICT,
                note TEXT NOT NULL
            );
            INSERT INTO accounts VALUES
                (101, 'ALPHA', 500, 'OPEN'),
                (102, 'BRAVO', 900, 'VIP');
            INSERT INTO audit_log (account_id, note) VALUES (101, 'seed');",
        )
        .unwrap();
    LiveSqlSessionDriver::open(
        portia_sql::DbTarget::SqliteFile(path.into()),
        policy,
    ).unwrap()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    #[test]
    fn prop_coroutine_poll_step_and_batch_driver_commute_across_write_confirms_and_sql_errors(
        steps in proptest::collection::vec(arb_episode_step(), 1..=10),
        merged_nl in any::<bool>(),
    ) {
        let tmp_coro = tempfile::NamedTempFile::new().unwrap();
        let tmp_batch = tempfile::NamedTempFile::new().unwrap();
        let mut drv_coro = make_seeded_driver(tmp_coro.path());
        let mut drv_batch = make_seeded_driver(tmp_batch.path());
        let mut w_coro = QueueWorker::new();
        let mut w_batch = QueueWorker::new();

        w_coro.enqueue_turn(Mode::Probe, "Inspect accounts.", "DESCRIBE accounts;", merged_nl);
        w_batch.enqueue_turn(Mode::Probe, "Inspect accounts.", "DESCRIBE accounts;", merged_nl);
        w_coro.enqueue_turn(Mode::Probe, "Inspect audit_log.", "DESCRIBE audit_log;", merged_nl);
        w_batch.enqueue_turn(Mode::Probe, "Inspect audit_log.", "DESCRIBE audit_log;", merged_nl);

        // Every generated trace executes a legal prefix, even when a later
        // arbitrary attempt hits the SQL router or the turn cycle detector.
        let baseline_read = "SELECT account_id, balance FROM accounts WHERE account_id = 101;";
        w_coro.enqueue_turn(Mode::Read, "Read the baseline.", baseline_read, merged_nl);
        w_batch.enqueue_turn(Mode::Read, "Read the baseline.", baseline_read, merged_nl);

        let mut reply_script: VecDeque<(portia_core::SessionInterruptReply, bool, bool)> = VecDeque::new();
        let mut sim_vetoed = false;
        for (idx, step) in steps.iter().enumerate() {
            let (mode, payload) = match step {
                EpisodeStepSpec::ReadRow101 => (
                    Mode::Read,
                    format!("SELECT account_id, balance, {idx} AS tag FROM accounts WHERE account_id = 101;"),
                ),
                EpisodeStepSpec::ReadRow102 => (
                    Mode::Read,
                    format!("SELECT account_id, balance, {idx} AS tag FROM accounts WHERE account_id = 102;"),
                ),
                EpisodeStepSpec::AskClarification { invalid_first_try } if !sim_vetoed => {
                    reply_script.push_back((portia_core::SessionInterruptReply::ClarifyAnswer(format!("focus on step {idx}")), *invalid_first_try, false));
                    (Mode::Ask, format!("Which currency applies to step {idx}?"))
                }
                EpisodeStepSpec::WriteUpdate { delta, choice, invalid_first_try } if !sim_vetoed => {
                    if matches!(choice, ConfirmChoice::Veto) {
                        sim_vetoed = true;
                    }
                    reply_script.push_back((choice.reply(idx), *invalid_first_try, true));
                    (Mode::Write, format!("UPDATE accounts SET balance = balance + {delta} WHERE account_id = 101;"))
                }
                EpisodeStepSpec::WriteIdempotent { choice } if !sim_vetoed => {
                    if matches!(choice, ConfirmChoice::Veto) {
                        sim_vetoed = true;
                    }
                    reply_script.push_back((choice.reply(idx), false, true));
                    (Mode::Write, "UPDATE accounts SET slug = 'ALPHA' WHERE account_id = 101;".to_string())
                }
                EpisodeStepSpec::WriteUniqueConflict { invalid_first_try } if !sim_vetoed => {
                    reply_script.push_back((portia_core::SessionInterruptReply::ApproveWrite, *invalid_first_try, true));
                    (Mode::Write, "INSERT INTO accounts VALUES (901, 'ALPHA', 10, 'OPEN');".to_string())
                }
                EpisodeStepSpec::WriteFkConflict { invalid_first_try } if !sim_vetoed => {
                    reply_script.push_back((portia_core::SessionInterruptReply::ApproveWrite, *invalid_first_try, true));
                    (Mode::Write, "DELETE FROM accounts WHERE account_id = 101;".to_string())
                }
                EpisodeStepSpec::SubmitResult if !sim_vetoed => (Mode::Result, r#"{"rows":[],"summary":"Summary reported."}"#.to_string()),
                EpisodeStepSpec::SubmitAbstain
                | EpisodeStepSpec::AskClarification { .. }
                | EpisodeStepSpec::WriteUpdate { .. }
                | EpisodeStepSpec::WriteIdempotent { .. }
                | EpisodeStepSpec::WriteUniqueConflict { .. }
                | EpisodeStepSpec::WriteFkConflict { .. }
                | EpisodeStepSpec::SubmitResult => (Mode::Abstain, "Task abstained.".to_string()),
            };
            let plan = format!("Step {idx} plan.");
            w_coro.enqueue_turn(mode, &plan, &payload, merged_nl);
            w_batch.enqueue_turn(mode, &plan, &payload, merged_nl);
        }

        let cfg = EpisodeConfig {
            max_turns: steps.len() + 3,
            reset_policy: SessionResetPolicy::ResetModelAndEnvSession,
            ask_chitchat_policy: AskChitchatPolicy::AlwaysSuspendAsk,
            ..EpisodeConfig::default()
        };
        let prompt = "Audit account balances safely.";

        let mut machine = EpisodeMachine::new(prompt, cfg.clone());
        let mut coro_replies = reply_script.clone();
        let coro_outcome = loop {
            match machine.poll_step(&mut drv_coro, &mut w_coro) {
                Ok(EpisodeYield::AwaitingAsk { widget, .. }) => {
                    let (reply, invalid_first, expect_write_widget) =
                        coro_replies.pop_front().expect("scripted coroutine reply");
                    prop_assert_eq!(
                        matches!(widget, AskWidgetKind::WriteSqlConfirm { .. }),
                        expect_write_widget
                    );
                    if invalid_first {
                        prop_assert!(machine.resume_ask_reply(&mut drv_coro, &mut w_coro, &portia_core::SessionInterruptReply::ClarifyAnswer("   ".into())).is_err());
                        prop_assert!(machine.is_awaiting_ask());
                    }
                    // Even if SQLite raises UNIQUE or ON DELETE RESTRICT FK error on Approve,
                    // `resume_ask_reply` MUST prefill the `<tool_response>` error and return `Ok(())`!
                    machine.resume_ask_reply(&mut drv_coro, &mut w_coro, &reply).unwrap();
                }
                Ok(EpisodeYield::Finished { receipt }) => break Ok(*receipt),
                Err(e) => break Err(e),
            }
        };

        let mut batch_replies = reply_script;
        let mut batch_events = Vec::new();
        let batch_outcome = drive_episode_with_worker(
            &mut drv_batch,
            &mut w_batch,
            prompt,
            cfg,
            None,
            |_, _| Ok(batch_replies.pop_front().expect("scripted batch reply").0),
            |event| if let portia_runtime::EpisodeStreamEvent::TurnExecuted { event, .. } = event {
                batch_events.push(event.clone());
            },
        );

        prop_assert_eq!(machine.events(), batch_events.as_slice());
        prop_assert!(batch_events.len() >= 3);
        prop_assert!(batch_events[..3].iter().all(|event| event.observation.ok));
        prop_assert_eq!(w_coro.kv_slots.len(), 1);
        prop_assert_eq!(&w_coro.kv_slots, &w_batch.kv_slots);
        prop_assert_eq!(&w_coro.samples, &w_batch.samples);
        prop_assert_eq!(&coro_replies, &batch_replies);
        prop_assert_eq!(drv_coro.database_snapshot().unwrap(), drv_batch.database_snapshot().unwrap());
        prop_assert_eq!(drv_coro.legal_modes().unwrap(), drv_batch.legal_modes().unwrap());
        prop_assert_eq!(drv_coro.write_confirm_state(), drv_batch.write_confirm_state());
        prop_assert_eq!(EpistemicDomainEnv::state_version(&drv_coro), EpistemicDomainEnv::state_version(&drv_batch));
        prop_assert_eq!(&w_coro.prefilled_wire, &w_batch.prefilled_wire);

        if coro_outcome.is_err() && batch_outcome.is_err() {
            // The batch helper returns an error instead of a finish receipt.
            // Compare its executed-prefix summary with the finished coroutine.
            let EpisodeYield::Finished { receipt } = machine.poll_step(&mut drv_coro, &mut w_coro).unwrap() else {
                unreachable!("a failed poll must transition the machine to Finished");
            };
            let batch_receipt = portia_runtime::summarize_session_outcome(
                &batch_events, portia_runtime::RunCompletionState::Errored, 0, drv_batch.state_version(),
            );
            prop_assert_eq!(*receipt, batch_receipt);
        }
        match (coro_outcome, batch_outcome) {
            (Ok(r_coro), Ok((ev_batch, r_batch, _))) => {
                prop_assert_eq!(&batch_events, &ev_batch);
                prop_assert_eq!(r_coro, r_batch);
                let disp = SessionResetPolicy::ResetModelAndEnvSession.initial_kv_disposition();
                let replay = emit_replay_spans_for_episode(0, prompt, disp, &ev_batch, &BankResolutionPolicy::AllRequestedMounted).unwrap();
                prop_assert!(!replay.is_empty());
            }
            (
                Err(portia_runtime::RuntimeError::Protocol(portia_core::CoreProtocolError::IllegalModeForState { mode, legal })),
                Err(portia_runtime::RuntimeError::Protocol(portia_core::CoreProtocolError::IllegalModeForState { mode: batch_mode, legal: batch_legal })),
            ) => {
                prop_assert_eq!(mode, batch_mode);
                prop_assert_eq!(&legal, &batch_legal);
                prop_assert!(!legal.contains(&mode));
                let live_legal = drv_batch.legal_modes().unwrap();
                prop_assert_eq!(legal.as_slice(), live_legal.as_slice());
            }
            (
                Err(portia_runtime::RuntimeError::SessionRun(coro_err @ SessionRunError::RepeatedTurn { .. })),
                Err(portia_runtime::RuntimeError::SessionRun(batch_err @ SessionRunError::RepeatedTurn { .. })),
            ) => prop_assert_eq!(coro_err, batch_err),
            (coro, batch) => prop_assert!(false, "unexpected coroutine/batch results: {coro:?} / {batch:?}"),
        }
    }
}

#[test]
fn duplicate_read_trips_cycle_detector_while_post_write_verification_read_succeeds() {
    // With only accounts disclosed, a repeat can be observed once before Result.
    let tmp_seal = tempfile::NamedTempFile::new().unwrap();
    let mut drv_seal = make_seeded_driver(tmp_seal.path());
    let mut w_seal = QueueWorker::new();
    w_seal.enqueue_turn(Mode::Probe, "Probe.", "DESCRIBE accounts;", false);
    w_seal.enqueue_turn(Mode::Read, "Read 1.", "SELECT account_id FROM accounts WHERE account_id = 101;", false);
    w_seal.enqueue_turn(Mode::Read, "Read 2 (confirm).", "SELECT account_id FROM accounts WHERE account_id = 101;", false);
    w_seal.enqueue_turn(Mode::Result, "Done.", "{\"rows\":[{\"account_id\":101}],\"summary\":\"Found.\"}", false);
    let cfg = EpisodeConfig { max_turns: 8, ..EpisodeConfig::default() };
    let mut m_seal = EpisodeMachine::new("Check 101.", cfg.clone());
    assert!(matches!(m_seal.poll_step(&mut drv_seal, &mut w_seal).unwrap(), EpisodeYield::Finished { .. }));
    assert_eq!(m_seal.events().len(), 4);
    assert!(m_seal.events()[2].observation.repeated_read.is_some());

    // An unread, disclosed table keeps the Read label legal. The scripted
    // worker deliberately ignores the narrowed SQL mask on the third SELECT
    // so the runtime cycle detector gets to reject it independently.
    let query = "SELECT account_id, balance FROM accounts WHERE account_id = 101;";
    let tmp_cycle = tempfile::NamedTempFile::new().unwrap();
    let mut drv_cycle = make_seeded_driver(tmp_cycle.path());
    let mut w_cycle = QueueWorker::new();
    w_cycle.enqueue_turn(Mode::Probe, "Probe accounts.", "DESCRIBE accounts;", false);
    w_cycle.enqueue_turn(Mode::Probe, "Probe audit log.", "DESCRIBE audit_log;", false);
    for _ in 0..3 {
        w_cycle.enqueue_turn(Mode::Read, "Check balance.", query, false);
    }
    let mut m_cycle = EpisodeMachine::new("Check 101.", cfg.clone());
    let err = m_cycle.poll_step(&mut drv_cycle, &mut w_cycle).unwrap_err();
    assert!(matches!(
        err.downcast_ref::<SessionRunError>(),
        Some(SessionRunError::RepeatedTurn {
            first_turn: 2, repeated_turn: 4, mode: Mode::Read, payload, ..
        }) if payload == query
    ), "{err:?}");
    assert_eq!(m_cycle.events().len(), 4);
    assert!(m_cycle.events()[2..].iter().all(|event| event.observation.ok));
    assert_eq!(w_cycle.kv_slots.len(), 1);

    // Commit an idempotent write in the same DB version. The post-write
    // verification read must be admitted even after two identical reads.
    let tmp_verify = tempfile::NamedTempFile::new().unwrap();
    let mut drv_verify = make_seeded_driver(tmp_verify.path());
    let mut w_verify = QueueWorker::new();
    w_verify.enqueue_turn(Mode::Probe, "Probe accounts.", "DESCRIBE accounts;", false);
    w_verify.enqueue_turn(Mode::Probe, "Probe audit log.", "DESCRIBE audit_log;", false);
    for _ in 0..2 {
        w_verify.enqueue_turn(Mode::Read, "Check balance.", query, false);
    }
    w_verify.enqueue_turn(Mode::Write, "Try inserting a duplicate.", "INSERT INTO accounts VALUES (101, 'DUP', 10, 'OPEN');", false);
    w_verify.enqueue_turn(Mode::Write, "Keep the balance.", "UPDATE accounts SET balance = 500 WHERE account_id = 101;", false);
    w_verify.enqueue_turn(Mode::Read, "Verify balance.", query, false);
    let mut confirmations = 0;
    let (events, receipt, _) = drive_episode_with_worker(
        &mut drv_verify, &mut w_verify, "Keep the balance at 500.",
        EpisodeConfig { max_turns: 7, ..cfg.clone() }, None,
        |widget, _| {
            assert!(matches!(widget, AskWidgetKind::WriteSqlConfirm { .. }));
            confirmations += 1;
            Ok(portia_core::SessionInterruptReply::ApproveWrite)
        }, |_| {},
    ).unwrap();
    assert_eq!(confirmations, 2);
    assert_eq!(receipt.writes_attempted, 2);
    assert_eq!(receipt.writes_committed, 1);
    assert_eq!(events.len(), 7);
    assert!(w_verify.samples.is_empty());
    assert_eq!(w_verify.kv_slots.len(), 1);
    let before_write = &events[3].observation;
    let rejected = &events[4].observation;
    assert_eq!(rejected.mode, Mode::Write);
    assert!(!rejected.ok && rejected.error.is_some(), "{rejected:?}");
    let verification = &events[6].observation;
    assert_eq!(before_write.db_version, verification.db_version);
    assert!(verification.ok);
    assert_eq!(
        verification.operation,
        Some(portia_sql::ObservationOperation::SqlRead(portia_sql::ReadPurpose::Verification)),
    );
    assert!(verification.repeated_read.is_none());

    // A duplicate primary key is locally repairable. A restricted parent DELETE
    // additionally identifies the undisclosed incoming FK neighbor.
    let tmp_partial = tempfile::NamedTempFile::new().unwrap();
    let mut drv_partial = make_seeded_driver_with_policy(
        tmp_partial.path(), portia_core::SessionWritePolicy::YoloWrites,
    );
    assert!(drv_partial.execute_turn(Mode::Probe, "DESCRIBE accounts;", |_| unreachable!()).ok);
    assert!(drv_partial.execute_turn(Mode::Read, "SELECT account_id FROM accounts WHERE account_id = 101;", |_| unreachable!()).ok);
    let partial_ins = drv_partial.execute_turn(
        Mode::Write,
        "INSERT INTO accounts VALUES (101, 'DUP', 10, 'OPEN');",
        |_| unreachable!(),
    );
    assert!(!partial_ins.ok);
    assert!(
        drv_partial.legal_modes().unwrap().as_slice().contains(&Mode::Write),
        "a unique-key rejection permits a repaired write"
    );
    drv_partial.begin_new_task();
    assert!(drv_partial.execute_turn(Mode::Read, "SELECT account_id FROM accounts WHERE account_id = 101;", |_| unreachable!()).ok);
    assert!(drv_partial.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let restricted_delete = drv_partial.execute_turn(
        Mode::Write,
        "DELETE FROM accounts WHERE account_id = 101;",
        |_| unreachable!(),
    );
    assert!(!restricted_delete.ok);
    assert!(
        !drv_partial.legal_modes().unwrap().as_slice().contains(&Mode::Write),
        "the failed DELETE has an undisclosed referencing relation"
    );
    assert!(drv_partial.execute_turn(Mode::Probe, "DESCRIBE audit_log;", |_| unreachable!()).ok);
    assert!(
        drv_partial.legal_modes().unwrap().as_slice().contains(&Mode::Write),
        "probing a new table must unseal Mode::Write"
    );

    // 2b. Repeated rolled-back Write at unchanged db_version (once catalog is fully probed) trips TurnCycleDetector:
    let tmp = tempfile::NamedTempFile::new().unwrap();
    let mut drv = make_seeded_driver(tmp.path());
    let mut w = QueueWorker::new();
    w.enqueue_turn(Mode::Probe, "Probe accounts.", "DESCRIBE accounts;", false);
    w.enqueue_turn(Mode::Probe, "Probe audit_log.", "DESCRIBE audit_log;", false);
    w.enqueue_turn(Mode::Read, "Read 101.", "SELECT account_id FROM accounts WHERE account_id = 101;", false);
    w.enqueue_turn(Mode::Write, "Dup PK 1.", "INSERT INTO accounts VALUES (101, 'DUP', 10, 'OPEN');", false);
    w.enqueue_turn(Mode::Write, "Dup PK 2.", "INSERT INTO accounts VALUES (101, 'DUP', 10, 'OPEN');", false);
    w.enqueue_turn(Mode::Write, "Dup PK 3.", "INSERT INTO accounts VALUES (101, 'DUP', 10, 'OPEN');", false);
    let err = drive_episode_with_worker(
        &mut drv,
        &mut w,
        "Check 101.",
        cfg.clone(),
        None,
        |_, _| Ok(portia_core::SessionInterruptReply::ApproveWrite),
        |_| {},
    )
    .unwrap_err();
    assert!(err.downcast_ref::<SessionRunError>().is_some_and(|e| matches!(e, SessionRunError::RepeatedTurn { .. })));

    let cancel = AtomicBool::new(true);
    let mut m_cancel = EpisodeMachine::new("Cancelled run.", cfg);
    let mut w_cancel = QueueWorker::new();
    let c_err = m_cancel.poll_step_with(&mut drv, &mut w_cancel, Some(&cancel), |_| {}).unwrap_err();
    assert!(c_err.downcast_ref::<SessionRunError>().is_some_and(|e| matches!(e, SessionRunError::Cancelled { .. })));
    cancel.store(false, Ordering::SeqCst);
    assert_eq!(drv.write_confirm_state(), WriteConfirmState::Ready);
}
