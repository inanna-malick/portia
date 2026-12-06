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

    let mut driver = LiveSqlSessionDriver::open(
        crate::DbTarget::SqliteFile(tmp.path().into()),
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();

    let probe_obs = driver.execute_turn(Mode::Probe, "DESCRIBE accounts;", |_| unreachable!());
    assert!(probe_obs.ok);
    assert!(driver
        .probed_table_names()
        .contains(&TableName::from("accounts")));

    // Out-of-context Revise executes 0 SQL statements and triggers 0 side effects:
    let revised = driver.execute_turn(
        Mode::Write,
        "UPDATE accounts SET balance = 999 WHERE account_id = 102;",
        |_| {
            Ok(portia_core::SessionInterruptReply::ReviseWrite {
                operator_note: "update account 101 first".into(),
            })
        },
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
    assert!(driver.task_epistemic_phase().commit.awaiting_verification());
    let stale_rows = driver.execute_turn(
        Mode::Result,
        r#"{"rows":[{"balance":500}],"summary":"Updated"}"#,
        |_| unreachable!(),
    );
    assert!(!stale_rows.ok);
    assert!(driver.execute_turn(Mode::Read, "SELECT balance FROM accounts WHERE account_id = 101;", |_| unreachable!()).ok);
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE audit_log;", |_| unreachable!()).ok);
    assert!(driver.execute_turn(Mode::Read, "SELECT log_id FROM audit_log;", |_| unreachable!()).ok);
    let post_ext_write = driver.execute_turn(
        Mode::Write,
        "UPDATE accounts SET balance = 510 WHERE account_id = 101;",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(post_ext_write.ok && post_ext_write.rows_affected == 2);

    EpistemicDomainEnv::reset_epistemic_session(&mut driver);
    assert_eq!(
        EpistemicDomainEnv::legal_modes(&driver).unwrap().as_slice(),
        &[Mode::Probe, Mode::Read, Mode::Ask, Mode::Write]
    );
    assert!(!driver.has_unverified_writes());
    assert!(!driver.catalog_discovered());
    assert!(driver.probed_table_names().is_empty());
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
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();

    assert!(
        driver
            .execute_turn(Mode::Probe, "DESCRIBE accounts;", |_| unreachable!())
            .ok
    );

    // `Mode::Probe` remains legal for `notes` even after a committed write:
    assert!(
        driver
            .execute_turn(
                Mode::Write,
                "UPDATE accounts SET balance = 525 WHERE account_id = 101;",
                |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
            )
            .ok
    );
    assert!(driver
        .legal_modes()
        .unwrap()
        .as_slice()
        .contains(&Mode::Probe));
    assert!(
        driver
            .execute_turn(Mode::Probe, "DESCRIBE notes;", |_| unreachable!())
            .ok
    );
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Probe));

    // Plain `notes` supports INSERT / UPDATE / DELETE once prior committed writes are verified via `Mode::Read`:
    driver.begin_new_task();
    // A new task may write notes, but the unverified accounts mutation remains fenced.
    assert!(driver.has_unverified_writes());
    let blocked = driver.execute_turn(Mode::Write,
        "UPDATE accounts SET balance = 10 WHERE account_id = 101;", |_| unreachable!());
    assert!(!blocked.ok);
    assert!(driver
        .legal_modes()
        .unwrap()
        .as_slice()
        .contains(&Mode::Write));
    assert!(
        driver
            .execute_turn(
                Mode::Read,
                "SELECT account_id, balance FROM accounts WHERE account_id = 101;",
                |_| unreachable!()
            )
            .ok
    );
    assert!(driver
        .legal_modes()
        .unwrap()
        .as_slice()
        .contains(&Mode::Write));
    assert!(
        driver
            .execute_turn(
                Mode::Write,
                "INSERT INTO notes VALUES (2, 'added');",
                |_| Ok(portia_core::SessionInterruptReply::ApproveWrite)
            )
            .ok
    );
    assert!(driver.execute_turn(Mode::Read, "SELECT body FROM notes WHERE note_id = 2;", |_| unreachable!()).ok);
    assert!(
        driver
            .execute_turn(
                Mode::Write,
                "UPDATE notes SET body = 'edited' WHERE note_id = 2;",
                |_| Ok(portia_core::SessionInterruptReply::ApproveWrite)
            )
            .ok
    );
    assert!(driver.execute_turn(Mode::Read, "SELECT body FROM notes WHERE note_id = 2;", |_| unreachable!()).ok);
    assert!(
        driver
            .execute_turn(Mode::Write, "DELETE FROM notes WHERE note_id = 1;", |_| Ok(
                portia_core::SessionInterruptReply::ApproveWrite
            ))
            .ok
    );
    assert!(
        driver
            .execute_turn(
                Mode::Read,
                "SELECT note_id, body FROM notes ORDER BY note_id;",
                |_| unreachable!()
            )
            .ok
    );

    // Explicit `VETO` on `[MODE: Write]` latches `OperatorVetoed`, sealing `Write`, `Ask`, `Result`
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
        &[Mode::Abstain]
    );
    let post_veto_read = driver.execute_turn(
        Mode::Read,
        "SELECT account_id, balance FROM accounts WHERE account_id = 101;",
        |_| unreachable!(),
    );
    assert!(!post_veto_read.ok);
    assert_eq!(
        driver.write_confirm_state(),
        WriteConfirmState::OperatorVetoed
    );
    assert!(!driver
        .legal_modes()
        .unwrap()
        .as_slice()
        .contains(&Mode::Result));
    assert!(
        driver
            .execute_turn(
                Mode::Abstain,
                "Mutation vetoed by operator.",
                |_| unreachable!()
            )
            .ok
    );

    driver.begin_new_task();
    assert_eq!(driver.write_confirm_state(), WriteConfirmState::Ready);
    assert!(driver
        .legal_modes()
        .unwrap()
        .as_slice()
        .contains(&Mode::Write));
}

#[test]
fn update_trigger_requires_verifying_both_observed_mutation_targets() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE primary_records (
            record_id INTEGER PRIMARY KEY,
            slug TEXT NOT NULL,
            archived_at INTEGER
         );
         CREATE TABLE audit_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            record_id INTEGER NOT NULL REFERENCES primary_records(record_id),
            event_kind TEXT NOT NULL
         );
         CREATE TRIGGER audit_events_log
         AFTER UPDATE ON primary_records
         BEGIN
            INSERT INTO audit_events (record_id, event_kind)
            VALUES (NEW.record_id, 'soft_archive');
         END;
         INSERT INTO primary_records VALUES (10, 'ARCHIVE-ME', NULL), (11, 'KEEP-LIVE', NULL);",
        portia_core::SessionWritePolicy::YoloWrites,
    )
    .unwrap();

    assert!(
        driver
            .execute_turn(Mode::Probe, "DESCRIBE primary_records;", |_| unreachable!())
            .ok
    );

    let write_obs = driver.execute_turn(
        Mode::Write,
        "UPDATE primary_records SET archived_at = 1700000000 WHERE record_id = 10;",
        |_| unreachable!(),
    );
    assert!(
        write_obs.ok && write_obs.rows_affected == 2,
        "{write_obs:?}"
    );
    assert_eq!(
        write_obs
            .table_versions
            .get(&TableName::from("primary_records")),
        Some(&1)
    );
    assert_eq!(
        write_obs
            .table_versions
            .get(&TableName::from("audit_events")),
        Some(&1)
    );
    assert!(driver.task_epistemic_phase().commit.awaiting_verification());
    assert!(!driver
        .legal_modes()
        .unwrap()
        .as_slice()
        .contains(&Mode::Write));

    // Both the direct target and the observed trigger target require verification.
    let verify_read = driver.execute_turn(
        Mode::Read,
        "SELECT record_id, slug, archived_at FROM primary_records WHERE record_id = 10;",
        |_| unreachable!(),
    );
    assert!(verify_read.ok && verify_read.rows.len() == 1);
    assert_eq!(
        verify_read.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
    assert!(driver.task_epistemic_phase().commit.awaiting_verification());
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));
    let unprobed_audit_verify = driver.execute_turn(
        Mode::Read,
        "SELECT event_id FROM audit_events;",
        |_| unreachable!(),
    );
    assert!(unprobed_audit_verify.ok && unprobed_audit_verify.rows.len() == 1);
    assert_eq!(
        unprobed_audit_verify.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
    assert!(!driver
        .probed_table_names()
        .contains(&TableName::from("audit_events")));
    assert!(!driver.task_epistemic_phase().commit.awaiting_verification());
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE audit_events;", |_| unreachable!()).ok);
    assert!(driver
        .legal_modes()
        .unwrap()
        .as_slice()
        .contains(&Mode::Write));

    let res_obs = driver.execute_turn(
        Mode::Result,
        "RETURN rows\nSummary: Archived record 10.",
        |_| unreachable!(),
    );
    assert!(
        res_obs.ok,
        "non-empty Result must succeed after verifying primary_records: {res_obs:?}"
    );

    let second_write = driver.execute_turn(
        Mode::Write,
        "UPDATE primary_records SET archived_at = 1700000001 WHERE record_id = 11;",
        |_| unreachable!(),
    );
    assert!(
        second_write.ok && second_write.rows_affected == 2,
        "{second_write:?}"
    );
    assert_eq!(
        second_write
            .table_versions
            .get(&TableName::from("primary_records")),
        Some(&2)
    );
    assert_eq!(
        second_write
            .table_versions
            .get(&TableName::from("audit_events")),
        Some(&2)
    );
    assert!(driver.task_epistemic_phase().commit.awaiting_verification());

    let audit_verify = driver.execute_turn(
        Mode::Read,
        "SELECT event_id, record_id, event_kind FROM audit_events;",
        |_| unreachable!(),
    );
    assert!(audit_verify.ok && audit_verify.rows.len() == 2);
    assert_eq!(
        audit_verify.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
    assert!(driver.task_epistemic_phase().commit.awaiting_verification());

    let audit_repeat = driver.execute_turn(
        Mode::Read,
        "SELECT event_id, record_id, event_kind FROM audit_events;",
        |_| unreachable!(),
    );
    assert_eq!(
        audit_repeat.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );
    assert!(audit_repeat.repeated_read.is_some());
    let verify = driver.execute_turn(Mode::Read, "SELECT archived_at FROM primary_records WHERE record_id = 11;", |_| unreachable!());
    assert_eq!(verify.operation, Some(ObservationOperation::SqlRead(ReadPurpose::Verification)));
    assert!(!driver.task_epistemic_phase().commit.awaiting_verification());
}
