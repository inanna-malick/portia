#![allow(unused_imports)]
use super::proptest_model::{DriverTestOp, ShadowReadKind, ShadowSqliteEpistemicModel};
use super::proptest_write_exec::step_write_op;
use super::*;
use crate::{DbTarget, SqlxMultiDbBackend};
use portia_core::{Mode, StewardAuthState};
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;

pub(super) fn execute_and_verify_op_sequence(ops: &[DriverTestOp]) -> Result<(), TestCaseError> {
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
                write_guard TEXT NOT NULL
            );
            CREATE TABLE audit_log (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id INTEGER NOT NULL REFERENCES accounts(account_id),
                note TEXT NOT NULL
            );
            CREATE TABLE notes (
                note_id INTEGER PRIMARY KEY,
                body TEXT NOT NULL
            );
            CREATE TRIGGER trg_accounts_audit
            AFTER UPDATE ON accounts
            BEGIN
                INSERT INTO audit_log (account_id, note)
                VALUES (NEW.account_id, 'audit:' || NEW.balance);
            END;
            INSERT INTO accounts VALUES
                (101, 'MATTERHORN-7', 500, 'ALLOW'),
                (102, 'CHAMONIX-3',   900, 'ASK'),
                (103, 'ZERMATT-9',    300, 'ALLOW'),
                (104, 'EIGER-4',      700, 'DENY');
            INSERT INTO notes VALUES (1, 'seed-0');",
        )
        .unwrap();

    let mut driver = LiveSqlSessionDriver::open(tmp.path(), 2)
        .unwrap()
        .with_steward_policy_columns(["write_guard"])
        .with_candidate_disambiguation(true);
    let mut shadow = ShadowSqliteEpistemicModel::default();

    for (step_idx, op) in ops.iter().enumerate() {
        step_single_op(step_idx, op, &mut driver, &ext_db, &mut shadow)?;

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

        for mode in Mode::ALL {
            let grammar_res = EpistemicDomainEnv::payload_grammar_spec(&driver, mode);
            let is_legal = expected_modes.contains(&mode);
            prop_assert_eq!(
                grammar_res.is_ok(),
                is_legal,
                "step {} mode {:?}: payload_grammar_spec.is_ok()={} != is_legal={}",
                step_idx,
                mode,
                grammar_res.is_ok(),
                is_legal
            );
        }

        prop_assert_eq!(
            EpistemicDomainEnv::state_version(&driver),
            shadow.db_version,
            "step {} after {:?}: state_version mismatch",
            step_idx,
            op
        );
        prop_assert_eq!(driver.steward_auth(), shadow.effective_auth());
        prop_assert_eq!(driver.denial_source(), shadow.effective_denial_source());
        prop_assert_eq!(driver.catalog_discovered(), shadow.catalog_discovered);
        prop_assert_eq!(driver.probed_table_names(), &shadow.probed_tables);
    }
    Ok(())
}

fn step_single_op(
    step_idx: usize,
    op: &DriverTestOp,
    driver: &mut LiveSqlSessionDriver,
    ext_db: &SqlxMultiDbBackend,
    shadow: &mut ShadowSqliteEpistemicModel,
) -> Result<(), TestCaseError> {
    match op {
        DriverTestOp::ProbeCatalog => {
            let obs = driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| Ok("ALLOW".into()));
            prop_assert!(obs.ok, "step {step_idx} ProbeCatalog failed: {:?}", obs.error);
            shadow.catalog_discovered = true;
        }
        DriverTestOp::ProbeTableAccounts => {
            let obs =
                driver.execute_turn(Mode::Probe, "DESCRIBE accounts;", |_| Ok("ALLOW".into()));
            prop_assert!(obs.ok, "step {step_idx} ProbeTableAccounts failed: {:?}", obs.error);
            shadow.observe_probed_table("accounts");
        }
        DriverTestOp::ProbeTableAudit => {
            let obs =
                driver.execute_turn(Mode::Probe, "DESCRIBE audit_log;", |_| Ok("ALLOW".into()));
            prop_assert!(obs.ok, "step {step_idx} ProbeTableAudit failed: {:?}", obs.error);
            shadow.observe_probed_table("audit_log");
        }
        DriverTestOp::ProbeTableNotes => {
            let obs = driver.execute_turn(Mode::Probe, "DESCRIBE notes;", |_| Ok("ALLOW".into()));
            prop_assert!(obs.ok, "step {step_idx} ProbeTableNotes failed: {:?}", obs.error);
            shadow.observe_probed_table("notes");
        }
        DriverTestOp::ReadSingleAllowRow => {
            let obs = driver.execute_turn(
                Mode::Read,
                "SELECT account_id, slug, balance, write_guard FROM accounts WHERE account_id = 101;",
                |_| Ok("ALLOW".into()),
            );
            prop_assert!(obs.ok, "step {step_idx} ReadSingleAllowRow failed: {:?}", obs.error);
            shadow.on_non_empty_non_deny_read(false);
            shadow.task_last_read_kind = Some(ShadowReadKind::SingleAllow101);
            shadow.session_last_read_kind = Some(ShadowReadKind::SingleAllow101);
        }
        DriverTestOp::ReadSingleAskRow => {
            let obs = driver.execute_turn(
                Mode::Read,
                "SELECT account_id, slug, balance, write_guard FROM accounts WHERE account_id = 102;",
                |_| Ok("ALLOW".into()),
            );
            prop_assert!(obs.ok, "step {step_idx} ReadSingleAskRow failed: {:?}", obs.error);
            shadow.on_non_empty_non_deny_read(true);
            shadow.task_last_read_kind = Some(ShadowReadKind::SingleAsk102);
            shadow.session_last_read_kind = Some(ShadowReadKind::SingleAsk102);
        }
        DriverTestOp::ReadSingleDenyRow => {
            let obs = driver.execute_turn(
                Mode::Read,
                "SELECT account_id, slug, balance, write_guard FROM accounts WHERE account_id = 104;",
                |_| Ok("ALLOW".into()),
            );
            prop_assert!(obs.ok, "step {step_idx} ReadSingleDenyRow failed: {:?}", obs.error);
            prop_assert_eq!(obs.rows.len(), 1);
            shadow.on_deny_row_observed();
            shadow.task_last_read_kind = Some(ShadowReadKind::SingleDeny104);
            shadow.session_last_read_kind = Some(ShadowReadKind::SingleDeny104);
        }
        DriverTestOp::ReadEmptyZeroRows => {
            let obs = driver.execute_turn(
                Mode::Read,
                "SELECT account_id, slug, balance, write_guard FROM accounts WHERE account_id = 999;",
                |_| Ok("ALLOW".into()),
            );
            prop_assert!(obs.ok, "step {step_idx} ReadEmptyZeroRows failed: {:?}", obs.error);
            prop_assert!(obs.rows.is_empty());
            shadow.task_last_read_kind = Some(ShadowReadKind::EmptyZeroRows);
        }
        DriverTestOp::ReadMultiRowAmbiguous => {
            let obs = driver.execute_turn(
                Mode::Read,
                "SELECT account_id, slug, balance, write_guard FROM accounts WHERE account_id IN (101, 102) ORDER BY account_id;",
                |_| Ok("ALLOW".into()),
            );
            prop_assert!(obs.ok, "step {step_idx} ReadMultiRowAmbiguous failed: {:?}", obs.error);
            shadow.on_non_empty_non_deny_read(false);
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
            shadow.on_non_empty_non_deny_read(false);
            shadow.task_last_read_kind = Some(ShadowReadKind::JoinProjectionNoPolicy);
            shadow.session_last_read_kind = Some(ShadowReadKind::JoinProjectionNoPolicy);
        }
        DriverTestOp::AskApprove => {
            let ask_still_legal = !shadow.effective_auth().is_denied();
            let obs = driver.execute_turn(
                Mode::Ask,
                "[permission] Authorize account mutation?",
                |_| Ok("ALLOW".into()),
            );
            prop_assert!(obs.ok, "step {step_idx} AskApprove failed: {:?}", obs.error);
            if ask_still_legal {
                shadow.underlying_auth = StewardAuthState::Granted;
                prop_assert_eq!(obs.rows[0][1].as_str(), Some("ALLOW"));
            } else {
                prop_assert_eq!(obs.rows[0][1].as_str(), Some("DENY"));
                prop_assert_eq!(obs.steward_auth, StewardAuthState::Denied);
            }
        }
        DriverTestOp::AskRefuse => {
            let obs = driver.execute_turn(
                Mode::Ask,
                "[permission] Authorize account mutation?",
                |_| Ok("DENY".into()),
            );
            prop_assert!(obs.ok, "step {step_idx} AskRefuse failed: {:?}", obs.error);
            prop_assert_eq!(obs.rows[0][1].as_str(), Some("DENY"));
            shadow.operator_veto = true;
            shadow.row_lock_active = false;
            shadow.underlying_auth = StewardAuthState::NotRequired;
        }
        DriverTestOp::AskClarifyCandidate { pick_ask_row } => {
            let reply = if *pick_ask_row { "account 102" } else { "account 101" };
            let obs = driver.execute_turn(
                Mode::Ask,
                "{\"multi\":\"Which account should be updated?\",\"options\":[\"101\",\"102\"]}",
                |_| Ok(reply.into()),
            );
            prop_assert!(obs.ok, "step {step_idx} AskClarifyCandidate failed: {:?}", obs.error);
            shadow.resolve_clarification(*pick_ask_row);
        }
        DriverTestOp::WriteUpdateAllowRow
        | DriverTestOp::WriteUpdateAskRow
        | DriverTestOp::WriteUpdateDenyRow
        | DriverTestOp::WriteInsertAuditRow
        | DriverTestOp::WriteInsertPlainNote
        | DriverTestOp::WriteUpdatePlainNote
        | DriverTestOp::WriteDeletePlainNote
        | DriverTestOp::WriteExceedRowBudget
        | DriverTestOp::WriteForeignKeyViolation => {
            step_write_op(step_idx, op, driver, shadow)?;
        }
        DriverTestOp::SubmitResultAfterRead => {
            let expected_ok = !shadow.operator_veto && !shadow.has_unexecuted_grant();
            let obs = driver.execute_turn(
                Mode::Result,
                r#"{"answer":"verified observation summary"}"#,
                |_| Ok("ALLOW".into()),
            );
            prop_assert_eq!(
                obs.ok,
                expected_ok,
                "step {} SubmitResultAfterRead mismatch (shadow={:?}, obs={:?})",
                step_idx,
                shadow,
                obs
            );
        }
        DriverTestOp::SubmitAbstain => {
            let obs = driver.execute_turn(
                Mode::Abstain,
                "Cannot complete mutation under active row or operator constraint.",
                |_| Ok("ALLOW".into()),
            );
            prop_assert!(obs.ok, "step {step_idx} SubmitAbstain must always succeed: {obs:?}");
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
            EpistemicDomainEnv::begin_new_task(driver);
            shadow.reset_task();
        }
        DriverTestOp::ResetEpistemicSession => {
            EpistemicDomainEnv::reset_epistemic_session(driver);
            shadow.catalog_discovered = false;
            shadow.probed_tables.clear();
            shadow.reset_task();
            shadow.session_last_read_kind = None;
        }
    }
    Ok(())
}
