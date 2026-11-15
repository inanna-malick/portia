#![allow(unused_imports)]
use super::*;
use crate::backend::SqlQueryBudget;
use crate::{DbTarget, SqlxMultiDbBackend};
use portia_core::relay::TypedTurnAction;
use portia_core::{Mode, StewardAuthState};
use sqlx::sqlite::{SqliteConnectOptions, SqliteConnection};
use sqlx::{Connection as _, Executor as _};
use std::collections::BTreeSet;
use std::fmt::Write as _;

#[test]
fn discovered_empty_tables_allow_insert_and_zero_row_updates_without_reads() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE entries (id INTEGER PRIMARY KEY, value INTEGER);
                            CREATE TABLE hidden (id INTEGER PRIMARY KEY);", 1).unwrap();
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    assert!(
        driver
            .execute_turn(Mode::Probe, "DESCRIBE entries;", |_| Ok(
                String::new()
            ))
            .ok
    );
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let portia_core::GrammarCartridgeSpec::LarkGrammar(grammar) =
        driver.payload_grammar_spec(Mode::Write).unwrap()
    else {
        panic!("expected schema-constrained SQL grammar");
    };
    assert!(grammar.contains("entries"));
    assert!(!grammar.contains("hidden"));
    let empty_read =
        driver.execute_turn(Mode::Read, "SELECT * FROM entries WHERE id = 99;", |_| {
            Ok(String::new())
        });
    assert!(empty_read.ok && empty_read.rows.is_empty());
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let no_match = driver.execute_turn(
        Mode::Write,
        "UPDATE entries SET value = 5 WHERE id = 99;",
        |_| Ok(String::new()),
    );
    assert!(no_match.ok);
    assert_eq!(no_match.rows_affected, 0);
    assert_eq!(driver.db_version(), 0);
    assert_eq!(driver.task_writes_committed(), 0);
    let insert = driver.execute_turn(Mode::Write, "INSERT INTO entries VALUES (99, 5);", |_| {
        Ok(String::new())
    });
    assert!(insert.ok);
    assert_eq!(insert.rows_affected, 1);
    assert_eq!(driver.db_version(), 1);
}

#[test]
fn idempotent_updates_preserve_epochs_and_sqlite_affected_counts() {
    let seed_sql = "CREATE TABLE entries (id INTEGER PRIMARY KEY, value INT, note TEXT, payload BLOB, ratio REAL, optional TEXT);
                    INSERT INTO entries VALUES (1, 10, 'same', X'0001', 1.25, NULL);";
    for in_memory in [true, false] {
        let file = tempfile::NamedTempFile::new().unwrap();
        let mut driver = if in_memory {
            LiveSqlSessionDriver::from_setup_sql(seed_sql, 5).unwrap()
        } else {
            SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(file.path().to_path_buf()), false)
                .unwrap()
                .execute_raw_setup(seed_sql)
                .unwrap();
            LiveSqlSessionDriver::open(file.path(), 5).unwrap()
        };
        for _ in 0..2 {
            let unchanged = driver.execute_turn(
                    Mode::Write,
                    "UPDATE entries SET value = 10, note = note, payload = payload, ratio = ratio, optional = optional WHERE id = 1;",
                    |_| Ok(String::new()),
                );
            assert!(unchanged.ok, "{:?}", unchanged.error);
            assert_eq!(unchanged.rows_affected, 1);
            assert_eq!(driver.db_version(), 0);
            assert_eq!(unchanged.table_versions[&TableName::from("entries")], 0);
        }
        assert_eq!(driver.task_writes_committed(), 2);
        let read = driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| Ok(String::new()));
        assert_eq!(
            read.operation,
            Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
        );
        let changed = driver.execute_turn(
            Mode::Write,
            "UPDATE entries SET value = 11 WHERE id = 1;",
            |_| Ok(String::new()),
        );
        assert!(changed.ok);
        assert_eq!(driver.db_version(), 1);
        let read = driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| Ok(String::new()));
        assert_eq!(
            read.operation,
            Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
        );
        let unchanged = driver.execute_turn(
            Mode::Write,
            "UPDATE entries SET value = 11 WHERE id = 1;",
            |_| Ok(String::new()),
        );
        assert!(unchanged.ok);
        assert_eq!(driver.db_version(), 1);
        let read = driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| Ok(String::new()));
        assert_eq!(
            read.operation,
            Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
        );
        let follow_up_read =
            driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| Ok(String::new()));
        assert_eq!(
            follow_up_read.operation,
            Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
        );
    }
}

#[test]
fn trigger_changes_advance_epoch_even_when_target_values_are_identical() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE entries (id INTEGER PRIMARY KEY, value INT);
             CREATE TABLE counters (id INTEGER PRIMARY KEY, value INT);
             INSERT INTO entries VALUES (1, 10);
             INSERT INTO counters VALUES (1, 0);
             CREATE TRIGGER count_updates AFTER UPDATE ON entries BEGIN
                 UPDATE counters SET value = value + 1 WHERE id = 1;
             END;", 2).unwrap();
    for epoch in 1..=2 {
        let write = driver.execute_turn(
            Mode::Write,
            "UPDATE entries SET value = 10 WHERE id = 1;",
            |_| Ok(String::new()),
        );
        assert!(write.ok, "{:?}", write.error);
        assert_eq!(write.rows_affected, 2);
        assert_eq!(driver.db_version(), epoch);
        assert_eq!(write.table_versions[&TableName::from("entries")], 0);
        assert_eq!(write.table_versions[&TableName::from("counters")], epoch);
    }
    driver.set_max_write_rows(1).unwrap();
    let rollback = driver.execute_turn(
        Mode::Write,
        "UPDATE entries SET value = 10 WHERE id = 1;",
        |_| Ok(String::new()),
    );
    assert!(!rollback.ok);
    assert_eq!(driver.db_version(), 2);
    let read = driver.execute_turn(Mode::Read, "SELECT value FROM counters;", |_| {
        Ok(String::new())
    });
    assert_eq!(read.rows, vec![vec![serde_json::json!(2)]]);
}

#[test]
fn mutation_epochs_cover_without_rowid_blobs_and_trigger_only_rowid_changes() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE tokens (key TEXT PRIMARY KEY, payload BLOB) WITHOUT ROWID;
             INSERT INTO tokens VALUES ('a', X'0001');
             CREATE TABLE entries (id INTEGER PRIMARY KEY, value INT);
             INSERT INTO entries VALUES (1, 10);
             CREATE TABLE labels (label TEXT);
             INSERT INTO labels VALUES ('same');
             CREATE TRIGGER move_row AFTER UPDATE ON entries BEGIN
                 UPDATE labels SET rowid = rowid + 1;
             END;", 2).unwrap();
    let unchanged = driver.execute_turn(
        Mode::Write,
        "UPDATE tokens SET payload = X'0001' WHERE key = 'a';",
        |_| Ok(String::new()),
    );
    assert!(unchanged.ok, "{:?}", unchanged.error);
    assert_eq!(driver.db_version(), 0);
    let changed = driver.execute_turn(
        Mode::Write,
        "UPDATE tokens SET payload = X'0002' WHERE key = 'a';",
        |_| Ok(String::new()),
    );
    assert!(changed.ok, "{:?}", changed.error);
    assert_eq!(driver.db_version(), 1);
    let rowid = driver.execute_turn(
        Mode::Write,
        "UPDATE entries SET value = 10 WHERE id = 1;",
        |_| Ok(String::new()),
    );
    assert!(rowid.ok);
    assert_eq!(driver.db_version(), 2);
    assert_eq!(rowid.table_versions[&TableName::from("labels")], 1);
    assert_eq!(rowid.table_versions[&TableName::from("entries")], 0);
}

#[test]
fn ignored_autoincrement_insert_still_advances_metadata_epoch() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE entries (id INTEGER PRIMARY KEY AUTOINCREMENT, value TEXT UNIQUE);
             INSERT INTO entries (value) VALUES ('same');", 1).unwrap();
    let ignored = driver.execute_turn(
        Mode::Write,
        "INSERT OR IGNORE INTO entries (value) VALUES ('same');",
        |_| Ok(String::new()),
    );
    assert!(ignored.ok, "{:?}", ignored.error);
    assert_eq!(ignored.rows_affected, 0);
    assert_eq!(
        driver.db_version(),
        1,
        "sqlite_sequence changed despite zero inserted rows"
    );
    assert_eq!(ignored.table_versions[&TableName::from("entries")], 0);
    assert_eq!(driver.task_writes_committed(), 0);
}

#[test]
fn read_only_and_verification_purposes_follow_observed_table_versions() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE entries (id INTEGER PRIMARY KEY, value INTEGER);
                            CREATE TABLE unrelated (id INTEGER PRIMARY KEY);
                            INSERT INTO entries VALUES (1, 10);", 1).unwrap();
    driver.set_read_only(true).unwrap();
    let readonly = driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| Ok(String::new()));
    assert_eq!(
        readonly.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::ReadOnly))
    );
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let denied = driver.execute_turn(
        Mode::Write,
        "UPDATE entries SET value = 11 WHERE id = 1;",
        |_| Ok(String::new()),
    );
    assert!(!denied.ok);
    assert!(denied.error.unwrap().contains("ReadOnlySessionViolation"));
    driver.set_read_only(false).unwrap();
    assert!(
        driver
            .execute_turn(
                Mode::Write,
                "UPDATE entries SET value = 11 WHERE id = 1;",
                |_| Ok(String::new())
            )
            .ok
    );
    let other = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM unrelated;",
        |_| Ok(String::new()),
    );
    assert_eq!(
        other.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );
    let verify = driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| Ok(String::new()));
    assert_eq!(
        verify.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
    assert_eq!(verify.rows[0][1], serde_json::json!(11));
    let reread = driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| Ok(String::new()));
    assert_eq!(
        reread.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );
    driver.begin_new_task();
    let next_task =
        driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| Ok(String::new()));
    assert_eq!(
        next_task.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );
}

#[test]
fn unobserved_steward_write_rolls_back_then_structured_allow_resumes() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE entries (id INTEGER PRIMARY KEY, value INTEGER, policy TEXT);
                            CREATE TABLE audit (id INTEGER);
                            INSERT INTO entries VALUES (1, 10, 'ALLOW'), (2, 20, 'ASK');
                            CREATE TRIGGER audit_write AFTER UPDATE ON entries BEGIN INSERT INTO audit VALUES (NEW.id); END;", 2)
        .unwrap()
        .with_steward_policy_columns(["policy"]);
    assert!(
        driver
            .execute_turn(Mode::Probe, "DESCRIBE entries;", |_| Ok(
                String::new()
            ))
            .ok
    );
    assert!(
        driver
            .execute_turn(
                Mode::Write,
                "UPDATE entries SET value = 11 WHERE id = 1;",
                |_| Ok(String::new())
            )
            .ok
    );
    driver.begin_new_task();
    let blocked = driver.execute_turn(
        Mode::Write,
        "UPDATE entries SET value = 21 WHERE id = 2;",
        |_| Ok(String::new()),
    );
    assert!(!blocked.ok);
    assert!(driver.has_pending_steward_ask_row());
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let snap_blocked = driver.database_snapshot().unwrap();
    assert_eq!(snap_blocked["audit"].len(), 1);
    assert_eq!(
        snap_blocked["entries"]
            .iter()
            .find(|r| r.get("id") == Some(&crate::SqlValue::Integer(2)))
            .and_then(|r| r.get("value")),
        Some(&crate::SqlValue::Integer(20))
    );
    let question = r#"{"select":"Authorize the requested change?","options":["ALLOW","DENY"]}"#;
    assert!(matches!(
        driver.classify_coroutine_step_effect(Mode::Ask, question),
        CoroutineStepEffect::SuspendForGuiChoice { .. }
    ));
    let grant = driver.execute_turn(Mode::Ask, question, |_| Ok("ALLOW".into()));
    assert!(grant.ok);
    assert!(driver.task_steward_grant_approved());
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let write = driver.execute_turn(
        Mode::Write,
        "UPDATE entries SET value = 21 WHERE id = 2;",
        |_| Ok(String::new()),
    );
    assert!(write.ok);
    assert_eq!(write.rows_affected, 2);
    let verify = driver.execute_turn(Mode::Read, "SELECT * FROM entries WHERE id = 2;", |_| {
        Ok(String::new())
    });
    assert_eq!(
        verify.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
    assert_eq!(verify.rows[0][1], serde_json::json!(21));
    driver.begin_new_task();
    assert!(!driver.task_steward_grant_approved());
}

#[test]
fn monotonic_steward_auth_latches_on_mixed_read_and_opened_read_only_refuses_unlock() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(tmp.path().to_path_buf()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE entries (id INTEGER PRIMARY KEY, value INT, \"a.b\" TEXT);
             INSERT INTO entries VALUES (1, 10, 'ALLOW'), (2, 20, 'ASK');",
        )
        .unwrap();
    let mut ro = LiveSqlSessionDriver::open_read_only(tmp.path()).unwrap();
    assert!(ro.set_read_only(false).is_err());

    let mut driver = LiveSqlSessionDriver::open(tmp.path(), 2)
        .unwrap()
        .with_steward_policy_columns(["\"a.b\""]);
    let mixed = driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| Ok(String::new()));
    assert!(mixed.ok);
    assert_eq!(mixed.steward_auth, StewardAuthState::PendingAsk);
    assert_eq!(driver.steward_auth(), StewardAuthState::PendingAsk);

    // Subsequent SELECT on ALLOW-only row must NOT clobber PendingAsk back to NotRequired:
    let allow_only = driver.execute_turn(Mode::Read, "SELECT * FROM entries WHERE id = 1;", |_| {
        Ok(String::new())
    });
    assert!(allow_only.ok);
    assert_eq!(allow_only.steward_auth, StewardAuthState::PendingAsk);
    assert_eq!(driver.steward_auth(), StewardAuthState::PendingAsk);
}

#[test]
fn invalid_sql_and_constraint_failures_are_observations() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql("CREATE TABLE entries (id INTEGER PRIMARY KEY, value INTEGER NOT NULL);
                            INSERT INTO entries VALUES (1, 10);", 1).unwrap();
    for sql in [
        "UPDATE entries SET missing = 1;",
        "INSERT INTO entries VALUES (1, 20);",
        "DELETE FROM entries; DELETE FROM entries;",
    ] {
        let action = TypedTurnAction::WriteMutation {
            sql: sql.to_string(),
        };
        let obs = driver.execute_turn_action(&action, &mut |_| Ok(String::new()));
        assert!(!obs.ok, "unexpected success for {sql}");
        assert!(obs.error.is_some());
        assert_eq!(obs.rows_affected, 0);
        assert_eq!(driver.db_version(), 0);
    }
    let read = driver.execute_turn(Mode::Read, "SELECT missing FROM entries;", |_| {
        Ok(String::new())
    });
    assert!(!read.ok && read.error.is_some());
    let snap_invalid = driver.database_snapshot().unwrap();
    assert_eq!(
        snap_invalid["entries"][0].get("value"),
        Some(&crate::SqlValue::Integer(10))
    );
}

