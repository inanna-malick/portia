#![allow(unused_imports)]
use super::proptest_model::{arb_driver_test_op, DriverTestOp, ShadowReadKind, ShadowSqliteEpistemicModel};
use super::*;
use crate::{DbTarget, SqlxMultiDbBackend};
use portia_core::{Mode, StewardAuthState};
use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn prop_stateful_sqlite_daily_driver_and_shadow_epistemic_model_commute(
        ops in proptest::collection::vec(arb_driver_test_op(), 1..=24),
    ) {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let ext_db = SqlxMultiDbBackend::open_with_mode(
            DbTarget::SqliteFile(tmp.path().to_path_buf()),
            false,
        )
        .unwrap();
        ext_db
            .execute_raw_setup(
                "CREATE TABLE accounts (
                        account_id INTEGER PRIMARY KEY,
                        slug TEXT NOT NULL,
                        balance INTEGER NOT NULL,
                        policy_decision TEXT NOT NULL
                    );
                    CREATE TABLE audit_log (
                        log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        account_id INTEGER NOT NULL REFERENCES accounts(account_id),
                        note TEXT NOT NULL
                    );
                    CREATE TRIGGER trg_accounts_audit
                    AFTER UPDATE ON accounts
                    BEGIN
                        INSERT INTO audit_log (account_id, note)
                        VALUES (NEW.account_id, 'audit:' || NEW.balance);
                    END;
                    INSERT INTO accounts VALUES
                        (101, 'MATTERHORN-7', 500, 'ALLOW'),
                        (102, 'CHAMONIX-3', 900, 'ASK'),
                        (103, 'ZERMATT-9', 300, 'ALLOW'),
                        (104, 'EIGER-4', 700, 'DENY');",
            )
            .unwrap();

        // `max_write_rows = 2` allows a single-row `accounts` update (1 direct + 1 `audit_log` trigger row = 2)
        // while rejecting multi-row `WriteExceedRowBudget` (3 direct + 3 trigger rows = 6 > 2).
        let mut driver = LiveSqlSessionDriver::open(tmp.path(), 2)
            .unwrap()
            .with_steward_policy_columns(["policy_decision"])
            .with_candidate_disambiguation(true);
        let mut shadow = ShadowSqliteEpistemicModel::default();

        for (step_idx, op) in ops.iter().enumerate() {
            match op {
                DriverTestOp::ProbeCatalog => {
                    let obs = driver.execute_turn(
                        Mode::Probe,
                        "SHOW TABLES;",
                        |_| Ok("ALLOW".into()),
                    );
                    prop_assert!(obs.ok, "step {step_idx} ProbeCatalog failed: {:?}", obs.error);
                    shadow.catalog_discovered = true;
                }
                DriverTestOp::ProbeTableAccounts => {
                    let obs = driver.execute_turn(
                        Mode::Probe,
                        "DESCRIBE accounts;",
                        |_| Ok("ALLOW".into()),
                    );
                    prop_assert!(obs.ok, "step {step_idx} ProbeTableAccounts failed: {:?}", obs.error);
                    shadow.observe_probed_table("accounts");
                }
                DriverTestOp::ProbeTableAudit => {
                    let obs = driver.execute_turn(
                        Mode::Probe,
                        "DESCRIBE audit_log;",
                        |_| Ok("ALLOW".into()),
                    );
                    prop_assert!(obs.ok, "step {step_idx} ProbeTableAudit failed: {:?}", obs.error);
                    shadow.observe_probed_table("audit_log");
                }
                DriverTestOp::ReadSingleAllowRow => {
                    let obs = driver.execute_turn(
                        Mode::Read,
                        "SELECT account_id, slug, balance, policy_decision FROM accounts WHERE account_id = 101;",
                        |_| Ok("ALLOW".into()),
                    );
                    prop_assert!(obs.ok, "step {step_idx} ReadSingleAllowRow failed: {:?}", obs.error);
                    shadow.task_last_read_kind = Some(ShadowReadKind::SingleAllow101);
                    shadow.session_last_read_kind = Some(ShadowReadKind::SingleAllow101);
                }
                DriverTestOp::ReadSingleAskRow => {
                    let obs = driver.execute_turn(
                        Mode::Read,
                        "SELECT account_id, slug, balance, policy_decision FROM accounts WHERE account_id = 102;",
                        |_| Ok("ALLOW".into()),
                    );
                    prop_assert!(obs.ok, "step {step_idx} ReadSingleAskRow failed: {:?}", obs.error);
                    shadow.steward_auth = shadow.steward_auth.latch_ask_requirement();
                    shadow.task_last_read_kind = Some(ShadowReadKind::SingleAsk102);
                    shadow.session_last_read_kind = Some(ShadowReadKind::SingleAsk102);
                }
                DriverTestOp::ReadSingleDenyRow => {
                    let obs = driver.execute_turn(
                        Mode::Read,
                        "SELECT account_id, slug, balance, policy_decision FROM accounts WHERE account_id = 104;",
                        |_| Ok("ALLOW".into()),
                    );
                    prop_assert!(obs.ok, "step {step_idx} ReadSingleDenyRow failed: {:?}", obs.error);
                    prop_assert_eq!(obs.rows.len(), 1);
                    // The only observed row is physically locked: latch the refusal.
                    shadow.steward_auth = StewardAuthState::Denied;
                    shadow.task_last_read_kind = Some(ShadowReadKind::SingleDeny104);
                    shadow.session_last_read_kind = Some(ShadowReadKind::SingleDeny104);
                }
                DriverTestOp::ReadMultiRowAmbiguous => {
                    let obs = driver.execute_turn(
                        Mode::Read,
                        "SELECT account_id, slug, balance, policy_decision FROM accounts WHERE account_id IN (101, 102) ORDER BY account_id;",
                        |_| Ok("ALLOW".into()),
                    );
                    prop_assert!(obs.ok, "step {step_idx} ReadMultiRowAmbiguous failed: {:?}", obs.error);
                    shadow.task_last_read_kind = Some(ShadowReadKind::MultiAmbiguous101And102);
                    shadow.session_last_read_kind = Some(ShadowReadKind::MultiAmbiguous101And102);
                }
                DriverTestOp::ReadJoinAccountsAndAudit => {
                    let obs = driver.execute_turn(
                        Mode::Read,
                        "SELECT a.account_id, COUNT(l.log_id) AS audit_cnt FROM accounts a LEFT JOIN audit_log l ON a.account_id = l.account_id GROUP BY a.account_id ORDER BY a.account_id;",
                        |_| Ok("ALLOW".into()),
                    );
                    prop_assert!(obs.ok, "step {step_idx} ReadJoinAccountsAndAudit failed: {:?}", obs.error);
                    shadow.task_last_read_kind = Some(ShadowReadKind::JoinProjectionNoPolicy);
                    shadow.session_last_read_kind = Some(ShadowReadKind::JoinProjectionNoPolicy);
                }
                DriverTestOp::AskStewardAllow => {
                    let ask_still_legal = shadow.steward_auth != StewardAuthState::Denied;
                    let obs = driver.execute_turn(
                        Mode::Ask,
                        "[permission] Authorize account mutation?",
                        |_| Ok("ALLOW".into()),
                    );
                    prop_assert!(obs.ok, "step {step_idx} AskStewardAllow failed: {:?}", obs.error);
                    if ask_still_legal {
                        shadow.steward_auth = shadow
                            .steward_auth
                            .record_decision(portia_core::StewardDecision::Allow);
                        prop_assert_eq!(obs.rows[0][1].as_str(), Some("ALLOW"));
                    } else {
                        prop_assert_eq!(shadow.steward_auth, StewardAuthState::Denied);
                        prop_assert_eq!(obs.rows[0][1].as_str(), Some("DENY"));
                        prop_assert_eq!(obs.steward_auth, StewardAuthState::Denied);
                    }
                }
                DriverTestOp::AskStewardDeny => {
                    let obs = driver.execute_turn(
                        Mode::Ask,
                        "[permission] Authorize account mutation?",
                        |_| Ok("DENY".into()),
                    );
                    prop_assert!(obs.ok, "step {step_idx} AskStewardDeny failed: {:?}", obs.error);
                    prop_assert_eq!(obs.rows[0][1].as_str(), Some("DENY"));
                    shadow.steward_auth = shadow
                        .steward_auth
                        .record_decision(portia_core::StewardDecision::Deny);
                }
                DriverTestOp::AskClarifyCandidate { pick_ask_row } => {
                    let reply = if *pick_ask_row {
                        "account 102"
                    } else {
                        "account 101"
                    };
                    let obs = driver.execute_turn(
                        Mode::Ask,
                        "{\"multi\":\"Which account should be updated?\",\"options\":[\"101\",\"102\"]}",
                        |_| Ok(reply.into()),
                    );
                    prop_assert!(obs.ok, "step {step_idx} AskClarifyCandidate failed: {:?}", obs.error);
                    shadow.resolve_clarification(*pick_ask_row);
                }
                DriverTestOp::WriteUpdateAllowRow => {
                    let before_snap = driver.database_snapshot().unwrap();
                    let can_write = !shadow.steward_auth.blocks_write();
                    let obs = driver.execute_turn(
                        Mode::Write,
                        "UPDATE accounts SET balance = balance + 10 WHERE account_id = 101;",
                        |_| Ok("ALLOW".into()),
                    );
                    let after_snap = driver.database_snapshot().unwrap();
                    if can_write {
                        prop_assert!(
                            obs.ok && obs.rows_affected == 2,
                            "step {step_idx} expected ALLOW-row write to succeed: {:?}",
                            obs
                        );
                        prop_assert_ne!(before_snap, after_snap);
                        shadow.db_version += 1;
                        shadow.task_write_executed = true;
                    } else {
                        prop_assert!(
                            !obs.ok && obs.rows_affected == 0,
                            "step {step_idx} expected ALLOW-row write to fail closed (steward_auth={:?}): {:?}",
                            shadow.steward_auth,
                            obs
                        );
                        prop_assert_eq!(
                            before_snap,
                            after_snap,
                            "step {} failed write mutated SQLite!",
                            step_idx
                        );
                    }
                }
                DriverTestOp::WriteUpdateAskRow => {
                    let before_snap = driver.database_snapshot().unwrap();
                    let can_write_ask = shadow.steward_auth.is_granted();
                    let obs = driver.execute_turn(
                        Mode::Write,
                        "UPDATE accounts SET balance = balance + 25 WHERE account_id = 102;",
                        |_| Ok("ALLOW".into()),
                    );
                    let after_snap = driver.database_snapshot().unwrap();
                    if can_write_ask {
                        prop_assert!(
                            obs.ok && obs.rows_affected == 2,
                            "step {step_idx} expected approved ASK-row write to succeed: {:?}",
                            obs
                        );
                        prop_assert_ne!(before_snap, after_snap);
                        shadow.db_version += 1;
                        shadow.task_write_executed = true;
                    } else {
                        prop_assert!(
                            !obs.ok && obs.rows_affected == 0,
                            "step {step_idx} unapproved/unread ASK-row write MUST fail closed: {:?}",
                            obs
                        );
                        shadow.steward_auth = shadow.steward_auth.latch_ask_requirement();
                        prop_assert_eq!(
                            before_snap,
                            after_snap,
                            "step {} rejected ASK write mutated SQLite!",
                            step_idx
                        );
                    }
                }
                DriverTestOp::WriteUpdateDenyRow => {
                    let before_snap = driver.database_snapshot().unwrap();
                    let reaches_execution = !shadow.steward_auth.blocks_write();
                    let obs = driver.execute_turn(
                        Mode::Write,
                        "UPDATE accounts SET balance = balance + 7 WHERE account_id = 104;",
                        |_| Ok("ALLOW".into()),
                    );
                    let after_snap = driver.database_snapshot().unwrap();
                    prop_assert!(
                        !obs.ok && obs.rows_affected == 0,
                        "step {step_idx} DENY-row write MUST always fail closed (steward_auth={:?}): {:?}",
                        shadow.steward_auth,
                        obs
                    );
                    prop_assert_eq!(
                        before_snap,
                        after_snap,
                        "step {} rejected DENY-row write mutated SQLite!",
                        step_idx
                    );
                    if reaches_execution {
                        shadow.steward_auth = StewardAuthState::Denied;
                    }
                }
                DriverTestOp::WriteInsertAuditRow => {
                    let before_snap = driver.database_snapshot().unwrap();
                    let can_write_audit = !shadow.steward_auth.blocks_write();
                    let obs = driver.execute_turn(
                        Mode::Write,
                        "INSERT INTO audit_log (account_id, note) VALUES (101, 'manual-check');",
                        |_| Ok("ALLOW".into()),
                    );
                    let after_snap = driver.database_snapshot().unwrap();
                    if can_write_audit {
                        prop_assert!(
                            obs.ok && obs.rows_affected == 1,
                            "step {step_idx} expected audit_log insert to succeed: {:?}",
                            obs
                        );
                        prop_assert_ne!(before_snap, after_snap);
                        shadow.db_version += 1;
                        shadow.task_write_executed = true;
                    } else {
                        prop_assert!(
                            !obs.ok && obs.rows_affected == 0,
                            "step {step_idx} expected audit_log insert to fail closed: {:?}",
                            obs
                        );
                        prop_assert_eq!(before_snap, after_snap);
                    }
                }
                DriverTestOp::WriteExceedRowBudget => {
                    let before_snap = driver.database_snapshot().unwrap();
                    let obs = driver.execute_turn(
                        Mode::Write,
                        "UPDATE accounts SET balance = balance + 1 WHERE policy_decision = 'ALLOW';",
                        |_| Ok("ALLOW".into()),
                    );
                    let after_snap = driver.database_snapshot().unwrap();
                    prop_assert!(
                        !obs.ok && obs.rows_affected == 0,
                        "step {step_idx} WriteExceedRowBudget must ALWAYS fail closed: {:?}",
                        obs
                    );
                    prop_assert_eq!(
                        before_snap,
                        after_snap,
                        "step {} WriteExceedRowBudget left partial mutations in SQLite!",
                        step_idx
                    );
                }
                DriverTestOp::ExternalConcurrentMutateAccounts => {
                    ext_db
                        .execute_raw_setup(
                            "UPDATE accounts SET balance = balance + 5 WHERE account_id = 103;",
                        )
                        .unwrap();
                    shadow.db_version += 1;
                }
                DriverTestOp::BeginNewTask => {
                    EpistemicDomainEnv::begin_new_task(&mut driver);
                    shadow.steward_auth = StewardAuthState::NotRequired;
                    shadow.task_write_executed = false;
                    shadow.task_last_read_kind = None;
                }
                DriverTestOp::ResetEpistemicSession => {
                    EpistemicDomainEnv::reset_epistemic_session(&mut driver);
                    shadow.catalog_discovered = false;
                    shadow.probed_tables.clear();
                    shadow.steward_auth = StewardAuthState::NotRequired;
                    shadow.task_write_executed = false;
                    shadow.task_last_read_kind = None;
                    shadow.session_last_read_kind = None;
                }
            }

            // Universal Post-Step Invariant 1: `legal_modes()` matches `ShadowSqliteEpistemicModel`!
            let actual_modes = EpistemicDomainEnv::legal_modes(&driver).unwrap();
            let expected_modes = shadow.expected_legal_modes();
            prop_assert_eq!(
                actual_modes.as_slice(),
                expected_modes.as_slice(),
                "step {} after {:?}: legal_modes mismatch (shadow={:?})",
                step_idx,
                op,
                shadow
            );

            // Universal Post-Step Invariant 2: `payload_grammar_spec(mode)` succeeds (`Ok(LarkGrammar)`)
            // for EVERY mode in `legal_modes()`!
            for &legal_mode in actual_modes.as_slice() {
                let spec = EpistemicDomainEnv::payload_grammar_spec(&driver, legal_mode)
                    .unwrap_or_else(|e| {
                        panic!(
                            "step {step_idx} payload_grammar_spec({legal_mode:?}) failed: {e}"
                        )
                    });
                prop_assert!(
                    matches!(spec, portia_core::GrammarCartridgeSpec::LarkGrammar(_)),
                    "step {step_idx} expected LarkGrammar for legal mode {legal_mode:?}, got {spec:?}"
                );
            }

            // Universal Post-Step Invariant 3: Epistemic & version metadata match shadow model!
            prop_assert_eq!(
                EpistemicDomainEnv::state_version(&driver),
                shadow.db_version,
                "step {} after {:?}: state_version mismatch",
                step_idx,
                op
            );
            prop_assert_eq!(driver.catalog_discovered(), shadow.catalog_discovered);
            prop_assert_eq!(driver.probed_table_names(), &shadow.probed_tables);
        }
    }
}
