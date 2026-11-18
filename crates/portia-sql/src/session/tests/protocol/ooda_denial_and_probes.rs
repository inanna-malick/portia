#![allow(unused_imports)]
use super::*;
use crate::backend::SqlQueryBudget;
use crate::{DbTarget, SqlxMultiDbBackend};
use portia_core::{Mode, WriteConfirmState};

#[test]
fn probe_write_confirm_external_mutation_and_session_reset_enforce_fail_closed_guards() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(tmp.path().to_path_buf()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE accounts (
                account_id INTEGER PRIMARY KEY,
                slug TEXT NOT NULL,
                balance INTEGER NOT NULL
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
                VALUES (NEW.account_id, 'updated:' || NEW.balance);
             END;
             INSERT INTO accounts VALUES
                (101, 'MATTERHORN-7', 500),
                (102, 'CHAMONIX-3', 900),
                (103, 'ZERMATT-9', 300);",
        )
        .unwrap();

    let mut driver = LiveSqlSessionDriver::open(tmp.path(), 2).unwrap();

    let probe_obs = driver.execute_turn(Mode::Probe, "DESCRIBE accounts;", |_| unreachable!());
    assert!(probe_obs.ok);
    assert!(driver
        .probed_table_names()
        .contains(&TableName::from("accounts")));

    // Out-of-context Revise executes 0 SQL statements and triggers 0 side effects:
    let revised = driver.execute_turn(
        Mode::Write,
        "UPDATE accounts SET balance = 999 WHERE account_id = 102;",
        |_| Ok(portia_core::SessionInterruptReply::ReviseWrite { operator_note: "update account 101 first".into() }),
    );
    assert!(revised.ok && revised.rows_affected == 0 && revised.has_ask_reply());
    let check_db =
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(tmp.path().to_path_buf()), false)
            .unwrap();
    let bal_102 = check_db
        .query_readonly(
            "SELECT balance FROM accounts WHERE account_id = 102;",
            SqlQueryBudget::default(),
            None,
        )
        .unwrap()
        .rows[0][0]
        .as_i64()
        .unwrap();
    let audit_cnt = check_db
        .query_readonly(
            "SELECT COUNT(*) FROM audit_log;",
            SqlQueryBudget::default(),
            None,
        )
        .unwrap()
        .rows[0][0]
        .as_i64()
        .unwrap();
    assert_eq!(bal_102, 900);
    assert_eq!(audit_cnt, 0);

    // Approved write commits inside SAVEPOINT and fires trigger cleanly:
    let approved_write = driver.execute_turn(
        Mode::Write,
        "UPDATE accounts SET balance = 550 WHERE account_id = 101;",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(approved_write.ok && approved_write.rows_affected == 2);

    // External concurrent SQLite mutation advances `state_version` immediately:
    let v_before_ext = EpistemicDomainEnv::state_version(&driver);
    check_db
        .execute_raw_setup("UPDATE accounts SET balance = 333 WHERE account_id = 103;")
        .unwrap();
    assert_eq!(EpistemicDomainEnv::state_version(&driver), v_before_ext + 1);
    assert!(driver.sync_external_mutations());
    assert!(driver.task_epistemic_phase().unverified_committed_write);
    let stale_rows = driver.execute_turn(
        Mode::Result, r#"{"rows":[{"balance":500}],"summary":"Updated"}"#, |_| unreachable!(),
    );
    assert!(!stale_rows.ok);
    let post_ext_write = driver.execute_turn(
        Mode::Write,
        "UPDATE accounts SET balance = 510 WHERE account_id = 101;",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(post_ext_write.ok && post_ext_write.rows_affected == 2);

    EpistemicDomainEnv::reset_epistemic_session(&mut driver);
    assert!(!EpistemicDomainEnv::legal_modes(&driver)
        .unwrap()
        .as_slice()
        .contains(&Mode::Write));
    assert_eq!(driver.write_confirm_state(), WriteConfirmState::Ready);
}

#[test]
fn operator_veto_persists_across_reads_until_begin_new_task() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE accounts (
            account_id INTEGER PRIMARY KEY,
            slug TEXT NOT NULL,
            balance INTEGER NOT NULL
         );
         CREATE TABLE notes (
            note_id INTEGER PRIMARY KEY,
            body TEXT NOT NULL
         );
         INSERT INTO accounts VALUES (101, 'MATTERHORN-7', 500), (102, 'CHAMONIX-3', 900);
         INSERT INTO notes VALUES (1, 'initial-note');",
        4,
    )
    .unwrap();

    assert!(driver
        .execute_turn(Mode::Probe, "DESCRIBE accounts;", |_| unreachable!())
        .ok);

    // `Mode::Probe` remains legal for `notes` even after a committed write:
    assert!(driver
        .execute_turn(
            Mode::Write,
            "UPDATE accounts SET balance = 525 WHERE account_id = 101;",
            |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
        )
        .ok);
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Probe));
    assert!(driver
        .execute_turn(Mode::Probe, "DESCRIBE notes;", |_| unreachable!())
        .ok);
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Probe));

    // Plain `notes` supports INSERT / UPDATE / DELETE on a clean task:
    driver.begin_new_task();
    assert!(driver
        .execute_turn(Mode::Write, "INSERT INTO notes VALUES (2, 'added');", |_| Ok(portia_core::SessionInterruptReply::ApproveWrite))
        .ok);
    assert!(driver
        .execute_turn(
            Mode::Write,
            "UPDATE notes SET body = 'edited' WHERE note_id = 2;",
            |_| Ok(portia_core::SessionInterruptReply::ApproveWrite)
        )
        .ok);
    assert!(driver
        .execute_turn(Mode::Write, "DELETE FROM notes WHERE note_id = 1;", |_| Ok(portia_core::SessionInterruptReply::ApproveWrite))
        .ok);

    // Explicit `VETO` on `[MODE: WRITE]` latches `OperatorVetoed`, sealing `Write`, `Ask`, `Result`
    // and refusing to un-latch across subsequent `Mode::Read` calls until `begin_new_task()`:
    driver.begin_new_task();
    let veto = driver.execute_turn(
        Mode::Write,
        "UPDATE accounts SET balance = 0 WHERE account_id = 102;",
        |_| Ok(portia_core::SessionInterruptReply::VetoWrite),
    );
    assert!(veto.ok && veto.has_ask_reply());
    assert_eq!(
        driver.write_confirm_state(),
        WriteConfirmState::OperatorVetoed
    );
    assert_eq!(
        driver.legal_modes().unwrap().as_slice(),
        &[Mode::Read, Mode::Abstain]
    );
    let post_veto_read = driver.execute_turn(
        Mode::Read,
        "SELECT account_id, balance FROM accounts WHERE account_id = 101;",
        |_| unreachable!(),
    );
    assert!(post_veto_read.ok);
    assert_eq!(
        driver.write_confirm_state(),
        WriteConfirmState::OperatorVetoed
    );
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));
    assert!(driver
        .execute_turn(Mode::Abstain, "Mutation vetoed by operator.", |_| unreachable!())
        .ok);

    driver.begin_new_task();
    assert_eq!(driver.write_confirm_state(), WriteConfirmState::Ready);
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
}
