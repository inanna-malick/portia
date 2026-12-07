//! Unit and live `VACUUM INTO` tests for [`RedactedDbDisplay`], [`DbAccessMode`],
//! [`redact_db_url_credentials`], [`scrub_db_url_error`], and [`SqlxMultiDbBackend::open_session`] ().

use anyhow::anyhow;
use portia_core::WriteConfirmState;

use crate::engine::SqlWriteOp;

use crate::backend::{
    redact_db_url_credentials, scrub_db_url_error, DbAccessMode, DbTarget, SqlQueryBudget,
    SqlxMultiDbBackend,
};

#[test]
fn redacted_db_display_and_error_scrubber_strip_raw_and_percent_encoded_secrets() {
    assert_eq!(
        redact_db_url_credentials("postgres://user:secret@localhost:5432/db?sslmode=disable")
            .as_str(),
        "postgres://user:***@localhost:5432/db?sslmode=disable"
    );
    assert_eq!(
        redact_db_url_credentials("postgres://user:secret@[::1]:5432/db?token=tok").as_str(),
        "postgres://user:***@[::1]:5432/db?token=***"
    );
    assert_eq!(
        redact_db_url_credentials("sqlite:local.db?password=s3cret&mode=ro#frag").as_str(),
        "sqlite:local.db?password=***&mode=ro#frag"
    );
    assert_eq!(
        redact_db_url_credentials(
            "mysql://admin:p@ss:w0rd@10.0.0.5:3306/shop?password=topsecret&timeout=5"
        )
        .as_str(),
        "mysql://admin:***@10.0.0.5:3306/shop?password=***&timeout=5"
    );
    assert_eq!(
        redact_db_url_credentials(
            "postgres://probe:fake_secret@127.0.0.1:1/db.sqlite?%70assword=encoded_key_secret&sslmode=invalid"
        )
        .as_str(),
        "postgres://probe:***@127.0.0.1:1/db.sqlite?%70assword=***&sslmode=invalid"
    );
    assert_eq!(
        redact_db_url_credentials(
            "postgres://localhost/db?%53slPassword=s1&%74oken=s2&access_token=s3&api_key=s4&apikey=s5&%73ecret=s6"
        )
        .as_str(),
        "postgres://localhost/db?%53slPassword=***&%74oken=***&access_token=***&api_key=***&apikey=***&%73ecret=***"
    );

    let url = "postgres://probe:s3cr%40t@127.0.0.1:1/db?%70assword=k%3Aey_secret";
    let err = anyhow!(
        "connect failed for {url}: auth rejected s3cr@t and s3cr%40t plus k:ey_secret and k%3Aey_secret"
    );
    let msg = format!("{:#}", scrub_db_url_error(err, url));
    for forbidden in ["s3cr@t", "s3cr%40t", "k:ey_secret", "k%3Aey_secret"] {
        assert!(!msg.contains(forbidden), "leaked {forbidden:?} in {msg:?}");
    }
}

#[test]
fn open_session_isolates_wal_sqlite_via_vacuum_into_and_never_falls_back_from_remote_urls() {
    let td = tempfile::tempdir().unwrap();
    let src_path = td.path().join("live_wal.sqlite");
    let writer = SqlxMultiDbBackend::open(DbTarget::SqliteFile(src_path.clone())).unwrap();
    writer
        .execute_raw_setup(
            "PRAGMA journal_mode = WAL;
             CREATE TABLE vault (id INTEGER PRIMARY KEY, label TEXT NOT NULL);
             INSERT INTO vault VALUES (1, 'wal_committed');",
        )
        .unwrap();

    let session = SqlxMultiDbBackend::open_session(
        src_path.to_str().unwrap(),
        true,
        DbAccessMode::ReadWrite,
    )
    .unwrap();
    assert!(session.is_isolated_copy());
    assert!(!session.access_mode().is_read_only());
    assert_eq!(
        session.source_db_display().as_str(),
        src_path.display().to_string()
    );
    assert_ne!(
        session.working_db_display().as_str(),
        src_path.display().to_string()
    );

    session
        .execute_guarded_write(
            "INSERT INTO vault VALUES (2, 'sandbox_only')",
            "vault",
            SqlWriteOp::Insert,
            WriteConfirmState::Ready,
            None,
        )
        .unwrap();
    assert_eq!(session
        .execute_guarded_write(
            "UPDATE vault SET label = 'bulk'",
            "vault",
            SqlWriteOp::Update,
            WriteConfirmState::Ready,
            None,
        )
        .unwrap().rows_affected, 2);
    assert_eq!(
        writer
            .query_readonly("SELECT COUNT(*) FROM vault", SqlQueryBudget::default(), None)
            .unwrap()
            .rows,
        vec![vec![serde_json::json!(1)]],
        "isolated sandbox mutation must never touch source WAL database"
    );

    let mem = SqlxMultiDbBackend::open_in_memory().unwrap();
    mem.execute_raw_setup(
        "CREATE TABLE mem_t (k INTEGER PRIMARY KEY); INSERT INTO mem_t VALUES (7);",
    )
    .unwrap();
    let snap_file = td.path().join("mem_snap.sqlite");
    std::fs::write(&snap_file, b"").unwrap();
    mem.clone_sqlite_to_path(&snap_file).unwrap();
    let reopened = SqlxMultiDbBackend::open_session(
        snap_file.to_str().unwrap(),
        false,
        DbAccessMode::ReadOnly,
    )
    .unwrap();
    assert!(reopened.is_read_only());
    assert_eq!(
        reopened
            .query_readonly("SELECT k FROM mem_t", SqlQueryBudget::default(), None)
            .unwrap()
            .rows,
        vec![vec![serde_json::json!(7)]]
    );

    // Also verify multibyte UTF-8 `sqlite://` URL parsing inside `sandbox::parse_local_sqlite_url_path`:
    let utf8_file = td.path().join("🎉_wal.sqlite");
    writer.clone_sqlite_to_path(&utf8_file).unwrap();
    let utf8_url = format!("sqlite://{}", utf8_file.display());
    let utf8_session =
        SqlxMultiDbBackend::open_session(&utf8_url, true, DbAccessMode::ReadOnly).unwrap();
    assert!(utf8_session.is_isolated_copy());
    assert!(
        SqlxMultiDbBackend::open_session("sqlite:🎉_missing.db", true, DbAccessMode::ReadOnly)
            .is_err(),
        "multibyte UTF-8 across byte 9 must return Err cleanly without panicking"
    );

    for non_local in [
        ":memory:",
        "postgres://u:secret_pw@127.0.0.1:1/db",
        "mysql://u:secret_pw@127.0.0.1:1/db",
        "sqlite://u:secret_pw@remote.host/db.sqlite",
    ] {
        let err = SqlxMultiDbBackend::open_session(non_local, true, DbAccessMode::ReadOnly)
            .err()
            .expect("expected isolate_sqlite_copy failure");
        let text = format!("{err:#}");
        assert!(
            text.contains("isolate_db_copy is only supported for local SQLite file paths"),
            "{text}"
        );
        assert!(!text.contains("secret_pw"), "secret leaked in {text}");
    }

    for scheme in ["postgres", "mysql"] {
        let raw = format!(
            "{scheme}://probe:fake_secret@127.0.0.1:1{}?%70assword=encoded_key_secret&sslmode=invalid",
            src_path.display()
        );
        let err = SqlxMultiDbBackend::open_session(&raw, false, DbAccessMode::ReadOnly)
            .err()
            .expect("remote URL must fail closed without falling back to local SQLite");
        let msg = format!("{err:#}");
        assert!(
            !msg.contains("fake_secret") && !msg.contains("encoded_key_secret"),
            "{msg}"
        );
    }
}

#[test]
fn qualified_table_ref_round_trips_mixed_case_writes_across_postgres_mysql_and_sqlite() {
    use crate::backend::connection::target::{
        validate_write_sql_qualified, DbTarget, SqlDialectKind,
    };
    use crate::backend::execution::write_tx::{verify_resolved_target, WriteTxArgs};
    use crate::backend::{GuardedWriteError, SqlxMultiDbBackend};
    use crate::bound_sql::{bind_sql_for_dialect, BoundSqlStatement};
    use crate::engine::{
        parse_single_write_target_table, QualifiedTableRef, SqlAstError, SqlObjectNameError,
        SqlWriteOp,
    };

    let bind_write = |sql: &str, dialect: SqlDialectKind| -> Result<(QualifiedTableRef, SqlWriteOp), SqlAstError> {
        match bind_sql_for_dialect(sql, dialect, None) {
            Ok(BoundSqlStatement::Write(w)) => Ok((w.target, w.op)),
            Ok(BoundSqlStatement::Read(_) | BoundSqlStatement::Probe(_)) => {
                Err(SqlAstError::InvalidWriteSql("expected write".into()))
            }
            Err(e) => Err(e.into_write_ast_error()),
        }
    };

    for (dialect, default_sch) in [
        (SqlDialectKind::Postgres, "public"),
        (SqlDialectKind::MySql, "app"),
    ] {
        for (sql, exp_sch, exp_tbl) in [
            ("UPDATE \"Items\" SET v = 1 WHERE id = 1", None, "Items"),
            ("UPDATE \"Sales\".\"Items\" SET v = 1 WHERE id = 1", Some("Sales"), "Items"),
            ("UPDATE \"Sales\".\"order\" SET v = 1 WHERE id = 1", Some("Sales"), "order"),
            ("UPDATE \"order\" SET v = 1 WHERE id = 1", None, "order"),
        ] {
            let (qref, op) = bind_write(sql, dialect).unwrap();
            assert_eq!(
                (qref.schema.as_deref(), qref.table.as_str(), op),
                (exp_sch, exp_tbl, SqlWriteOp::Update)
            );
            let wire = parse_single_write_target_table(sql).unwrap();
            for encoded in [wire, qref.quoted(dialect)] {
                let parsed_exp = QualifiedTableRef::parse_expected(&encoded, dialect).unwrap();
                let (stmt_ref, _, _probe) = validate_write_sql_qualified(dialect, sql, op).unwrap();
                let args = WriteTxArgs {
                    sql,
                    stmt_ref: &stmt_ref,
                    expected_ref: &parsed_exp,
                };
                let resolved = verify_resolved_target(dialect, default_sch, &args).unwrap();
                assert_eq!(
                    (resolved.schema.as_deref(), resolved.table.as_str()),
                    (Some(exp_sch.unwrap_or(default_sch)), exp_tbl)
                );
            }
        }

        let (stmt_ref, _, _probe) =
            validate_write_sql_qualified(dialect, "UPDATE \"Items\" SET v = 1", SqlWriteOp::Update)
                .unwrap();
        let wrong_case = QualifiedTableRef::parse_expected("items", dialect).unwrap();
        let mismatch = WriteTxArgs {
            sql: "UPDATE \"Items\" SET v = 1",
            stmt_ref: &stmt_ref,
            expected_ref: &wrong_case,
        };
        assert!(matches!(
            verify_resolved_target(dialect, default_sch, &mismatch),
            Err(GuardedWriteError::InvalidWriteSql(_))
        ));

        assert!(bind_write("INSERT INTO sqlite_audit_log VALUES (1)", dialect).is_ok());
        for bad in ["\"Items\" trailing", "\"Sales\".\"Items\" trailing", "items trailing", ""] {
            assert!(QualifiedTableRef::parse_expected(bad, dialect).is_err());
        }
    }

    let sq_err = bind_write(
        "INSERT INTO sqlite_audit_log VALUES (1)",
        SqlDialectKind::Sqlite,
    )
    .unwrap_err();
    assert!(matches!(
        sq_err,
        SqlAstError::InvalidWriteSql(msg)
            if msg.contains(&SqlObjectNameError::SystemTableNotWritable("sqlite_audit_log".into()).to_string())
    ));

    let db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory).unwrap();
    db.execute_raw_setup(
        "CREATE TABLE \"Items\"(id INTEGER PRIMARY KEY, v INTEGER); INSERT INTO \"Items\" VALUES (1, 10);",
    )
    .unwrap();
    let (qref, op) = bind_write(
        "UPDATE \"Items\" SET v = 20 WHERE id = 1",
        SqlDialectKind::Sqlite,
    )
    .unwrap();
    let out = db
        .execute_guarded_write_qualified(
            "UPDATE \"Items\" SET v = 20 WHERE id = 1",
            &qref,
            op,
            WriteConfirmState::Ready,
            None,
        )
        .unwrap();
    assert_eq!((out.rows_affected, out.target_table.as_str()), (1, "\"Items\""));
    assert!(out.mutated_tables.contains(&QualifiedTableRef {
        schema: None,
        table: "Items".to_string()
    }));

    // SQLite and PostgreSQL fold unquoted ASCII uppercase only, preserving non-ASCII case (`Ä`, `Ö`).
    for dialect in [SqlDialectKind::Sqlite, SqlDialectKind::Postgres] {
        let non_ascii = QualifiedTableRef::parse_expected("Örg.ÄB", dialect).unwrap();
        assert_eq!(
            (non_ascii.schema.as_deref(), non_ascii.table.as_str()),
            (Some("Örg"), "Äb")
        );
    }
}
