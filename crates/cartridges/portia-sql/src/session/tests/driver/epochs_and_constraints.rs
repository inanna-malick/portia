#![allow(unused_imports)]
use super::*;
use crate::{DbTarget, SqlxMultiDbBackend};
use portia_core::relay::TypedTurnAction;
use portia_core::{Mode, WriteConfirmState};

#[test]
fn warm_payload_rechecks_external_ddl_and_data_under_wal() -> anyhow::Result<()> {
    let file = tempfile::NamedTempFile::new()?;
    let target = DbTarget::SqliteFile(file.path().into());
    let external = SqlxMultiDbBackend::open_with_mode(target.clone(), false)?;
    external.execute_raw_setup(
        "PRAGMA journal_mode=WAL;
         CREATE TABLE accounts (id INTEGER PRIMARY KEY, name TEXT);
         INSERT INTO accounts VALUES (1, 'Delta');
         CREATE TABLE invoices (id INTEGER PRIMARY KEY, cents INTEGER);
         CREATE TABLE pragma_data_version (data_version INTEGER);
         CREATE TABLE pragma_schema_version (schema_version INTEGER);",
    )?;
    let mut driver = LiveSqlSessionDriver::open(target, portia_core::SessionWritePolicy::ConfirmWrites)?;
    driver.mark_all_tables_probed()?;
    let first = driver.payload_grammar_spec(Mode::Read)?;
    assert_eq!(first, driver.payload_grammar_spec(Mode::Read)?);
    assert!(driver.execute_turn(Mode::Read, "SELECT * FROM accounts;", |_| unreachable!()).ok);
    let before = driver.payload_grammar_spec(Mode::Read)?;
    external.execute_batch("UPDATE accounts SET name='Echo' WHERE id=1;")?;
    assert_ne!(driver.payload_grammar_spec(Mode::Read)?, before, "external DML must reopen the fenced read");
    external.execute_batch("ALTER TABLE accounts ADD COLUMN private_balance INTEGER;")?;
    let current = driver.probed_table_names();
    assert!(current.contains(&crate::TableName::for_dialect("invoices", driver.dialect())));
    assert!(!current.contains(&crate::TableName::for_dialect("accounts", driver.dialect())));
    let portia_core::GrammarCartridgeSpec::LarkGrammar(s) = driver.payload_grammar_spec(Mode::Read)? else {
        panic!("expected the READ Lark");
    };
    assert!(!s.contains("private_balance"));
    assert_ne!(first, portia_core::GrammarCartridgeSpec::LarkGrammar(s));
    Ok(())
}

#[test]
fn discovered_empty_tables_allow_insert_and_zero_row_updates_without_reads() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE entries (id INTEGER PRIMARY KEY, value INTEGER);
         CREATE TABLE hidden (id INTEGER PRIMARY KEY);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    assert!(driver
        .execute_turn(Mode::Probe, "DESCRIBE entries;", |_| unreachable!())
        .ok);
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let portia_core::GrammarCartridgeSpec::LarkGrammar(grammar) =
        driver.payload_grammar_spec(Mode::Write).unwrap()
    else {
        panic!("expected schema-constrained SQL grammar");
    };
    assert!(grammar.contains("entries"));
    assert!(!grammar.contains("hidden"));
    let empty_read = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM entries WHERE id = 99;",
        |_| unreachable!(),
    );
    assert!(empty_read.ok && empty_read.rows.is_empty());
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let no_match = driver.execute_turn(
        Mode::Write,
        "UPDATE entries SET value = 5 WHERE id = 99;",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(no_match.ok);
    assert_eq!(no_match.rows_affected, 0);
    assert_eq!(driver.db_version(), 0);
    assert_eq!(driver.task_writes_committed(), 0);
    let insert = driver.execute_turn(Mode::Write, "INSERT INTO entries VALUES (99, 5);", |_| {
        Ok(portia_core::SessionInterruptReply::ApproveWrite)
    });
    assert!(insert.ok);
    assert_eq!(insert.rows_affected, 1);
    assert_eq!(driver.db_version(), 1);
}

#[test]
fn blank_rejected_write_at_another_version_does_not_mutate_the_window() {
    let mut task = TaskEpistemicState::default();
    let sql = "UPDATE entries SET value = 1";
    task.record_rejected_write(7, sql, crate::WriteRejection::Statement);
    let before = task.clone();
    task.record_rejected_write(8, " \t\n", crate::WriteRejection::Statement);
    assert_eq!(task, before);
    assert_eq!(task.rejected_writes_for_version(7).keys().map(String::as_str).collect::<Vec<_>>(), [sql]);
}

#[test]
fn external_sync_discards_all_epoch_observations_before_the_next_turn() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let external =
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(file.path().to_path_buf()), false)
            .unwrap();
    external
        .execute_raw_setup(
            "CREATE TABLE entries(id INTEGER PRIMARY KEY); INSERT INTO entries VALUES (1);
         CREATE TABLE notes(id INTEGER PRIMARY KEY);",
        )
        .unwrap();
    let mut driver = LiveSqlSessionDriver::open(
        crate::DbTarget::SqliteFile(file.path().into()),
        portia_core::SessionWritePolicy::YoloWrites,
    )
    .unwrap();
    let read = "SELECT * FROM entries;";
    let miss = "DELETE FROM entries WHERE id = 2;";
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE entries;", |_| unreachable!()).ok);
    for idx in 1..=5 {
        let q = format!("SELECT * FROM entries WHERE id = {idx};");
        assert!(driver.execute_turn(Mode::Read, &q, |_| unreachable!()).ok);
    }
    for (mode, sql) in [
        (Mode::Read, read),
        (Mode::Read, read),
        (Mode::Write, miss),
    ] {
        let observation = driver.execute_turn(mode, sql, |_| unreachable!());
        assert!(observation.ok, "{observation:?}");
    }
    let old_version = driver.db_version();
    let n_probed = driver.probed_table_names().len();
    let task = driver.task();
    assert!(task.executed_reads_for_version(old_version).contains(&read.to_string()));
    assert_eq!(task.rejected_writes_for_version(old_version).keys().map(String::as_str).collect::<Vec<_>>(), [miss]);
    let phase = task.epistemic_phase_at_version(old_version, driver.write_ledger(), n_probed);
    assert!(phase.unchanged_repeat_read_exhausted && phase.epoch_relations_saturated);

    external
        .execute_raw_setup("INSERT INTO notes VALUES (1);")
        .unwrap();
    assert_eq!(
        driver.task_epistemic_phase().prior_read,
        crate::PriorReadState::Unread
    );
    assert!(driver.session_last_read().is_none());
    assert!(driver.sync_external_mutations());
    assert!(driver.task().last_read.is_none());
    let stale = driver.execute_turn(
        Mode::Result,
        "RETURN rows\nSummary: Old rows.",
        |_| unreachable!(),
    );
    let message = stale.error.unwrap();
    assert!(
        message.contains(&format!("version {old_version} is stale"))
            && message.contains("rerun the SELECT"),
        "{message}"
    );
    let new_version = driver.db_version();
    assert!(new_version > old_version);
    for version in [old_version, new_version] {
        let task = driver.task();
        assert!(task.executed_reads_for_version(version).is_empty());
        assert!(task.rejected_writes_for_version(version).is_empty());
        let phase = task.epistemic_phase_at_version(version, driver.write_ledger(), n_probed);
        assert!(!phase.unchanged_repeat_read_exhausted && !phase.epoch_relations_saturated);
    }
    let fresh = driver.execute_turn(Mode::Read, read, |_| unreachable!());
    assert!(fresh.ok && fresh.repeated_read.is_none(), "{fresh:?}");
}

#[test]
fn recovering_data_version_preserves_read_after_file_counter_detects_commit() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let external =
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(file.path().to_owned()), false)
            .unwrap();
    external
        .execute_raw_setup("PRAGMA journal_mode=DELETE; CREATE TABLE entries(id INTEGER);")
        .unwrap();
    let mut driver = LiveSqlSessionDriver::open(
        crate::DbTarget::SqliteFile(file.path().into()),
        portia_core::SessionWritePolicy::YoloWrites,
    )
    .unwrap();
    assert!(
        driver
            .execute_turn(Mode::Probe, "DESCRIBE entries;", |_| unreachable!())
            .ok
    );
    let baseline = driver.db_version();
    driver.backend.fail_data_version_probe = true;
    external
        .execute_raw_setup("INSERT INTO entries VALUES (1);")
        .unwrap();
    assert!(driver.sync_external_mutations());
    let observed = driver.db_version();
    assert_eq!(observed, baseline + 1);
    assert!(
        driver
            .execute_turn(Mode::Read, "SELECT * FROM entries;", |_| unreachable!())
            .ok
    );
    driver.backend.fail_data_version_probe = false;
    assert_eq!(driver.db_version(), observed);
    assert!(!driver.sync_external_mutations());
    assert_eq!(driver.session_last_read().unwrap().db_version, observed);
    assert!(
        driver
            .execute_turn(
                Mode::Result,
                "RETURN rows\nSummary: Fresh rows.",
                |_| unreachable!()
            )
            .ok
    );
    external
        .execute_raw_setup("INSERT INTO entries VALUES (2);")
        .unwrap();
    let stale = driver.execute_turn(
        Mode::Result,
        "RETURN rows\nSummary: Old rows.",
        |_| unreachable!(),
    );
    assert!(stale
        .error
        .unwrap()
        .contains(&format!("version {observed} is stale")));
    assert!(driver.session_last_read().is_none());
}

#[test]
fn wal_commit_with_failed_probe_cannot_reuse_old_read() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let external =
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(file.path().to_owned()), false)
            .unwrap();
    external.execute_raw_setup("PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=0; CREATE TABLE entries(id INTEGER); INSERT INTO entries VALUES(1);").unwrap();
    let mut driver = LiveSqlSessionDriver::open(
        crate::DbTarget::SqliteFile(file.path().into()),
        portia_core::SessionWritePolicy::YoloWrites,
    )
    .unwrap();
    let read = "SELECT id FROM entries ORDER BY id;";
    assert!(
        driver
            .execute_turn(Mode::Probe, "DESCRIBE entries;", |_| unreachable!())
            .ok
    );
    assert!(driver.execute_turn(Mode::Read, read, |_| unreachable!()).ok);
    let counter = driver.backend.sqlite_file_change_counter().unwrap();
    driver.backend.fail_data_version_probe = true;
    external
        .execute_raw_setup("INSERT INTO entries VALUES(2);")
        .unwrap();
    assert_eq!(driver.backend.sqlite_file_change_counter(), Some(counter));
    assert!(!driver.sync_external_mutations());
    assert!(driver.session_last_read().is_none());
    assert_eq!(
        driver.task_epistemic_phase().prior_read,
        crate::PriorReadState::Unread
    );
    let result = driver.execute_turn(
        Mode::Result,
        "RETURN rows\nSummary: Old rows.",
        |_| unreachable!(),
    );
    assert!(!result.ok && result.resolved_result.is_none());
    assert!(result.error.unwrap().contains("probe is unavailable"));
    driver.backend.fail_data_version_probe = false;
    assert!(driver.sync_external_mutations());
    assert!(driver.session_last_read().is_none());
    assert_eq!(
        driver
            .execute_turn(Mode::Read, read, |_| unreachable!())
            .rows
            .len(),
        2
    );
}

#[test]
fn external_commit_during_approval_invalidates_cursor_even_for_zero_row_write() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let external =
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(file.path().to_owned()), false)
            .unwrap();
    external
        .execute_raw_setup("CREATE TABLE entries(id INTEGER); INSERT INTO entries VALUES(1);")
        .unwrap();
    let mut driver = LiveSqlSessionDriver::open(
        crate::DbTarget::SqliteFile(file.path().into()),
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    assert!(
        driver
            .execute_turn(Mode::Probe, "DESCRIBE entries;", |_| unreachable!())
            .ok
    );
    assert!(
        driver
            .execute_turn(Mode::Read, "SELECT id FROM entries;", |_| unreachable!())
            .ok
    );
    let observed = driver.db_version();
    let write = driver.execute_turn(Mode::Write, "DELETE FROM entries WHERE id = 3;", |_| {
        external.execute_raw_setup("INSERT INTO entries VALUES(2);")?;
        Ok(portia_core::SessionInterruptReply::ApproveWrite)
    });
    assert!(write.ok && write.rows_affected == 0, "{write:?}");
    assert_eq!(driver.db_version(), observed + 1);
    assert!(!driver.sync_external_mutations());
    assert!(driver.session_last_read().is_none());
    let result = driver.execute_turn(
        Mode::Result,
        "RETURN rows\nSummary: Old rows.",
        |_| unreachable!(),
    );
    assert!(result
        .error
        .unwrap()
        .contains(&format!("version {observed} is stale")));
}

#[test]
fn observation_window_distinguishes_new_probes_same_epoch_commits_and_rollover() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE entries(id INTEGER PRIMARY KEY, value INT); INSERT INTO entries VALUES(1, 7);
         CREATE TABLE notes(id INTEGER PRIMARY KEY);",
        portia_core::SessionWritePolicy::YoloWrites,
    )
    .unwrap();
    let read = "SELECT * FROM entries;";
    let miss = "UPDATE entries SET value = 1 WHERE id = 2;";
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE entries;", |_| unreachable!()).ok);
    for idx in 1..=5 {
        let q = format!("SELECT * FROM entries WHERE id = {idx};");
        assert!(driver.execute_turn(Mode::Read, &q, |_| unreachable!()).ok);
    }
    for (mode, sql) in [
        (Mode::Read, read),
        (Mode::Read, read),
        (Mode::Write, miss),
    ] {
        let observation = driver.execute_turn(mode, sql, |_| unreachable!());
        assert!(observation.ok, "{observation:?}");
    }
    let epoch = driver.db_version();
    assert!(driver.task_epistemic_phase().epoch_relations_saturated);
    assert_eq!(driver.task().rejected_writes_for_version(epoch).keys().map(String::as_str).collect::<Vec<_>>(), [miss]);

    assert!(
        driver
            .execute_turn(Mode::Probe, "DESCRIBE notes;", |_| unreachable!())
            .ok
    );
    assert!(driver.task().rejected_writes_for_version(epoch).is_empty());
    assert!(!driver.task_epistemic_phase().epoch_relations_saturated);
    assert!(
        driver
            .task_epistemic_phase()
            .unchanged_repeat_read_exhausted
    );
    assert!(driver.task().executed_reads_for_version(epoch).contains(&read.to_string()));

    assert!(
        driver
            .execute_turn(Mode::Write, miss, |_| unreachable!())
            .ok
    );
    for idx in 1..=5 {
        let q = format!("SELECT * FROM entries WHERE id = {idx};");
        let observation = driver.execute_turn(Mode::Read, &q, |_| unreachable!());
        assert!(observation.ok, "{observation:?}");
        assert_eq!(
            observation.operation,
            Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
        );
    }
    assert!(driver.task_epistemic_phase().epoch_relations_saturated);
    let idempotent = driver.execute_turn(
        Mode::Write,
        "UPDATE entries SET value = 7 WHERE id = 1;",
        |_| unreachable!(),
    );
    assert!(idempotent.write_commit_receipt.is_some());
    assert_eq!(driver.db_version(), epoch);
    assert!(!driver.task_epistemic_phase().epoch_relations_saturated);
    assert!(driver.task().executed_reads_for_version(epoch).is_empty());
    assert!(
        !driver
            .task_epistemic_phase()
            .unchanged_repeat_read_exhausted
    );
    assert_eq!(driver.task().rejected_writes_for_version(epoch).keys().map(String::as_str).collect::<Vec<_>>(), [miss]);

    for idx in 1..=6 {
        let q = format!("SELECT * FROM entries WHERE id = {idx};");
        assert!(driver.execute_turn(Mode::Read, &q, |_| unreachable!()).ok);
    }
    assert!(driver.task_epistemic_phase().epoch_relations_saturated);
    let changed = driver.execute_turn(
        Mode::Write,
        "UPDATE entries SET value = 8 WHERE id = 1;",
        |_| unreachable!(),
    );
    assert!(changed.write_commit_receipt.is_some());
    assert_ne!(driver.db_version(), epoch);
    let n_probed = driver.probed_table_names().len();
    for version in [epoch, driver.db_version()] {
        assert!(driver.task().executed_reads_for_version(version).is_empty());
        assert!(driver
            .task()
            .rejected_writes_for_version(version)
            .is_empty());
        let phase = driver.task().epistemic_phase_at_version(version, driver.write_ledger(), n_probed);
        assert!(!phase.unchanged_repeat_read_exhausted && !phase.epoch_relations_saturated);
    }
}

#[test]
fn idempotent_updates_preserve_epochs_and_sqlite_affected_counts() {
    let seed_sql = "CREATE TABLE entries (id INTEGER PRIMARY KEY, value INT, note TEXT, payload BLOB, ratio REAL, optional TEXT);
                    INSERT INTO entries VALUES (1, 10, 'same', X'0001', 1.25, NULL);";
    for in_memory in [true, false] {
        let file = tempfile::NamedTempFile::new().unwrap();
        let mut driver = if in_memory {
            LiveSqlSessionDriver::from_setup_sql(
                seed_sql,
                portia_core::SessionWritePolicy::ConfirmWrites,
            ).unwrap()
        } else {
            SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(file.path().to_path_buf()), false)
                .unwrap()
                .execute_raw_setup(seed_sql)
                .unwrap();
            LiveSqlSessionDriver::open(
                crate::DbTarget::SqliteFile(file.path().into()),
                portia_core::SessionWritePolicy::ConfirmWrites,
            ).unwrap()
        };
        assert!(driver.execute_turn(Mode::Probe, "DESCRIBE entries;", |_| unreachable!()).ok);
        for _ in 0..2 {
            let unchanged = driver.execute_turn(
                Mode::Write,
                "UPDATE entries SET value = 10, note = note, payload = payload, ratio = ratio, optional = optional WHERE id = 1;",
                |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
            );
            assert!(unchanged.ok, "{:?}", unchanged.error);
            assert_eq!(unchanged.rows_affected, 1);
            assert_eq!(driver.db_version(), 0);
            assert_eq!(unchanged.table_versions[&TableName::from("entries")], 0);
            assert!(driver.task().last_read.is_none());
            assert_eq!(driver.task().prior_read, crate::PriorReadState::Unread);
            let read = driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| unreachable!());
            assert_eq!(read.operation, Some(ObservationOperation::SqlRead(ReadPurpose::Verification)));
        }
        assert_eq!(driver.task_writes_committed(), 2);
        let changed = driver.execute_turn(
            Mode::Write,
            "UPDATE entries SET value = 11 WHERE id = 1;",
            |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
        );
        assert!(changed.ok);
        assert_eq!(driver.db_version(), 1);
        let read = driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| unreachable!());
        assert_eq!(
            read.operation,
            Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
        );
        let unchanged = driver.execute_turn(
            Mode::Write,
            "UPDATE entries SET value = 11 WHERE id = 1;",
            |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
        );
        assert!(unchanged.ok);
        assert_eq!(driver.db_version(), 1);
        let read = driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| unreachable!());
        assert_eq!(
            read.operation,
            Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
        );
        let follow_up_read =
            driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| unreachable!());
        assert_eq!(
            follow_up_read.operation,
            Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
        );
    }
}

#[test]
fn trigger_changes_without_rowid_blobs_and_autoincrement_advance_epochs() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE entries (id INTEGER PRIMARY KEY, value INT);
         CREATE TABLE counters (id INTEGER PRIMARY KEY, value INT);
         INSERT INTO entries VALUES (1, 10);
         INSERT INTO counters VALUES (1, 0);
         CREATE TRIGGER count_updates AFTER UPDATE ON entries BEGIN
             UPDATE counters SET value = value + 1 WHERE id = 1;
         END;",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE entries, counters;", |_| unreachable!()).ok);
    for epoch in 1..=2 {
        let write = driver.execute_turn(
            Mode::Write,
            "UPDATE entries SET value = 10 WHERE id = 1;",
            |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
        );
        assert!(write.ok, "{:?}", write.error);
        assert_eq!(write.rows_affected, 2);
        assert_eq!(driver.db_version(), epoch);
        assert_eq!(write.table_versions[&TableName::from("entries")], 0);
        assert_eq!(write.table_versions[&TableName::from("counters")], epoch);
        assert!(driver.execute_turn(Mode::Read, "SELECT entries.value, counters.value FROM entries JOIN counters ON entries.id = counters.id;", |_| unreachable!()).ok);
    }
    let mut blob_drv = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE tokens (key TEXT PRIMARY KEY, payload BLOB) WITHOUT ROWID;
         INSERT INTO tokens VALUES ('a', X'0001');
         CREATE TABLE auto_t (id INTEGER PRIMARY KEY AUTOINCREMENT, value TEXT UNIQUE);
         INSERT INTO auto_t (value) VALUES ('same');",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    assert!(blob_drv.execute_turn(Mode::Probe, "DESCRIBE tokens, auto_t;", |_| unreachable!()).ok);
    assert!(blob_drv
        .execute_turn(
            Mode::Write,
            "UPDATE tokens SET payload = X'0001' WHERE key = 'a';",
            |_| Ok(portia_core::SessionInterruptReply::ApproveWrite)
        )
        .ok);
    assert_eq!(blob_drv.db_version(), 0);
    assert!(blob_drv.execute_turn(Mode::Read, "SELECT key FROM tokens;", |_| unreachable!()).ok);
    assert!(blob_drv
        .execute_turn(
            Mode::Write,
            "UPDATE tokens SET payload = X'0002' WHERE key = 'a';",
            |_| Ok(portia_core::SessionInterruptReply::ApproveWrite)
        )
        .ok);
    assert_eq!(blob_drv.db_version(), 1);
    assert!(blob_drv.execute_turn(Mode::Read, "SELECT key FROM tokens;", |_| unreachable!()).ok);
    let ignored = blob_drv.execute_turn(
        Mode::Write,
        "INSERT OR IGNORE INTO auto_t (value) VALUES ('same');",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(ignored.ok && ignored.rows_affected == 0);
    assert_eq!(blob_drv.db_version(), 2);
}

#[test]
fn read_only_verification_purposes_and_revise_then_approve_follow_observed_versions() {
    let open = |policy| LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE entries (id INTEGER PRIMARY KEY, value INTEGER);
         CREATE TABLE unrelated (id INTEGER PRIMARY KEY);
         INSERT INTO entries VALUES (1, 10);",
        policy,
    )
    .unwrap();
    let mut driver = open(portia_core::SessionWritePolicy::ReadOnly);
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE entries, unrelated;", |_| unreachable!()).ok);
    let readonly = driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| unreachable!());
    assert_eq!(
        readonly.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::ReadOnly))
    );
    assert!(!driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let denied = driver.execute_turn(
        Mode::Write,
        "UPDATE entries SET value = 11 WHERE id = 1;",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(!denied.ok && denied.error.unwrap().contains("ReadOnlySessionViolation"));
    let mut driver = open(portia_core::SessionWritePolicy::ConfirmWrites);

    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE entries, unrelated;", |_| unreachable!()).ok);

    // Revise keeps WriteConfirmState::Ready without advancing epochs; subsequent Approve commits:
    let revised = driver.execute_turn(
        Mode::Write,
        "UPDATE entries SET value = 999 WHERE id = 1;",
        |_| Ok(portia_core::SessionInterruptReply::ReviseWrite { operator_note: "set value = 11 instead".into() }),
    );
    assert!(revised.ok && revised.rows_affected == 0 && revised.has_ask_reply());
    assert_eq!(driver.write_confirm_state(), WriteConfirmState::Ready);
    assert_eq!(driver.db_version(), 0);

    assert!(driver
        .execute_turn(
            Mode::Write,
            "UPDATE entries SET value = 11 WHERE id = 1;",
            |_| Ok(portia_core::SessionInterruptReply::ApproveWrite)
        )
        .ok);
    let other = driver.execute_turn(Mode::Read, "SELECT * FROM unrelated;", |_| unreachable!());
    assert_eq!(
        other.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );
    let verify = driver.execute_turn(Mode::Read, "SELECT * FROM entries;", |_| unreachable!());
    assert_eq!(
        verify.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Verification))
    );
    assert_eq!(verify.rows[0][1], serde_json::json!(11));
}

#[test]
fn opened_read_only_refuses_unlock_and_invalid_sql_returns_observations() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(tmp.path().to_path_buf()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE entries (id INTEGER PRIMARY KEY, value INTEGER NOT NULL);
             INSERT INTO entries VALUES (1, 10);",
        )
        .unwrap();
    let ro = LiveSqlSessionDriver::open(
        crate::DbTarget::SqliteFile(tmp.path().into()),
        portia_core::SessionWritePolicy::ReadOnly,
    ).unwrap();
    assert!(ro.is_read_only());

    let mut driver = LiveSqlSessionDriver::open(
        crate::DbTarget::SqliteFile(tmp.path().into()),
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    assert!(driver.execute_turn(Mode::Probe, "DESCRIBE entries;", |_| unreachable!()).ok);
    for sql in [
        "UPDATE entries SET missing = 1;",
        "INSERT INTO entries VALUES (1, 20);",
        "DELETE FROM entries; DELETE FROM entries;",
    ] {
        let action = TypedTurnAction::WriteMutation {
            sql: sql.to_string(),
        };
        let obs = driver.execute_turn_action(&action, &mut |_| Ok(portia_core::SessionInterruptReply::ApproveWrite));
        assert!(!obs.ok && obs.error.is_some() && obs.rows_affected == 0);
        assert_eq!(driver.db_version(), 0);
    }
    let read = driver.execute_turn(Mode::Read, "SELECT missing FROM entries;", |_| {
        unreachable!()
    });
    assert!(!read.ok && read.error.is_some());
    let snap_invalid = driver.database_snapshot().unwrap();
    assert_eq!(
        snap_invalid["entries"][0].get("value"),
        Some(&crate::SqlScalar::Int(10))
    );
}

#[test]
fn fk_discovery_follows_the_failed_operation_and_cancel_preserves_retry_state() {
    use crate::{SessionWritePolicy, SqlWriteOp, WriteRejection};
    let mut db = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE parent (id INTEGER PRIMARY KEY);
         CREATE TABLE child (id INTEGER PRIMARY KEY, parent_id INTEGER REFERENCES parent(id));
         CREATE TABLE leaf (id INTEGER PRIMARY KEY, child_id INTEGER REFERENCES child(id));
         INSERT INTO parent VALUES (1); INSERT INTO child VALUES (2, 1); INSERT INTO leaf VALUES (3, 2);",
        SessionWritePolicy::YoloWrites,
    ).unwrap();
    assert!(db.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!()).ok);
    assert!(db.execute_turn(Mode::Probe, "DESCRIBE child;", |_| unreachable!()).ok);
    assert!(db.execute_turn(Mode::Read, "SELECT id FROM child;", |_| unreachable!()).ok);
    let update = "UPDATE child SET parent_id=999 WHERE id=2;";
    assert!(!db.execute_turn(Mode::Write, update, |_| unreachable!()).ok);
    assert!(matches!(db.task().rejected_writes_for_version(db.db_version()).get(update),
        Some(WriteRejection::ForeignKey { op: SqlWriteOp::Update, .. })));
    assert!(!db.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    assert!(db.execute_turn(Mode::Probe, "DESCRIBE parent;", |_| unreachable!()).ok);
    assert!(!db.execute_turn(Mode::Write, update, |_| unreachable!()).ok);
    assert!(db.legal_modes().unwrap().as_slice().contains(&Mode::Write),
        "unprobed incoming leaf does not prevent correcting an outgoing key");
    db.begin_new_task();
    assert!(db.execute_turn(Mode::Read, "SELECT id FROM child;", |_| unreachable!()).ok);
    let del = "DELETE FROM child WHERE id=2;";
    assert!(!db.execute_turn(Mode::Write, del, |_| unreachable!()).ok);
    assert!(!db.legal_modes().unwrap().as_slice().contains(&Mode::Write),
        "the actual FK failure points to an unprobed child of the deletion target");
    assert!(db.execute_turn(Mode::Probe, "DESCRIBE leaf;", |_| unreachable!()).ok);
    let task = db.task().clone();
    db.interrupt_handle().interrupt();
    let cancelled = db.execute_turn(Mode::Write, del, |_| unreachable!());
    assert!(!cancelled.ok && cancelled.error.as_deref().is_some_and(|e| e.contains("SQLITE_INTERRUPT")));
    assert_eq!(&task, db.task());
}
