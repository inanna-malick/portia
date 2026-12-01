//! Streaming budget limits, cooperative cancellation, transactional
//! `WriteConfirmState` guards, and Postgres xact delta / view schema helpers ().

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::anyhow;
use portia_core::{GrammarCartridgeSpec, Mode, WriteConfirmState};
use crate::schema::ColumnConstraint;

use crate::engine::{QualifiedTableRef, SqlWriteOp};
use crate::grammar_trie::compile_portable_lark_grammar_for_schemas_for_dialect;
use crate::relational_ast::{ColumnSchema, TableSchema};

use crate::backend::discovery::append_view_schemas;
use crate::backend::execution::row_decode::decode_exact_decimal_str;
use crate::backend::DbAccessMode;
use crate::backend::execution::write_tx::summarize_pg_xact_table_deltas;
use crate::backend::{
    clone_sqlite_via_sqlx_or_backup, scrub_db_url_error, DbTarget, GuardedWriteError,
    ReadonlyQueryError, SqlDialectKind, SqlQueryBudget, SqlStreamLimitHit, SqlxMultiDbBackend,
};

fn unique_temp_sqlite_path(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "portia_sqlx_backend_{tag}_{}_{nanos}.sqlite",
        std::process::id()
    ))
}

#[test]
fn streaming_budgets_bulk_write_operator_veto_and_wal_backup_clone() {
    let db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory).unwrap();
    db.execute_raw_setup(
        "CREATE TABLE logs (id INTEGER PRIMARY KEY, body TEXT NOT NULL);
         WITH RECURSIVE seq(x) AS (VALUES(1) UNION ALL SELECT x + 1 FROM seq WHERE x < 100)
         INSERT INTO logs SELECT x, printf('%064d', x) FROM seq;",
    )
    .unwrap();

    let row_capped = db
        .query_readonly(
            "SELECT id, body FROM logs ORDER BY id",
            SqlQueryBudget {
                max_materialized_rows: 3,
                max_materialized_bytes: 1_000_000,
                max_elapsed: Duration::from_secs(5),
            },
            None,
        )
        .unwrap();
    assert_eq!(row_capped.rows.len(), 3);
    assert_eq!(
        row_capped.limit_hit,
        Some(SqlStreamLimitHit::MaxRows { limit: 3 })
    );

    let byte_capped = db
        .query_readonly(
            "SELECT id, body FROM logs ORDER BY id",
            SqlQueryBudget {
                max_materialized_rows: 100,
                max_materialized_bytes: 150,
                max_elapsed: Duration::from_secs(5),
            },
            None,
        )
        .unwrap();
    assert_eq!(byte_capped.rows.len(), 2);
    assert!(matches!(
        byte_capped.limit_hit,
        Some(SqlStreamLimitHit::MaxBytes {
            limit_bytes: 150,
            ..
        })
    ));

    let started = Instant::now();
    let timed_out = db
        .query_readonly(
            "WITH RECURSIVE r(x) AS (VALUES(1) UNION ALL SELECT x + 1 FROM r WHERE x < 5000000) SELECT x FROM r",
            SqlQueryBudget {
                max_materialized_rows: 10_000_000,
                max_materialized_bytes: usize::MAX,
                max_elapsed: Duration::from_millis(25),
            },
            None,
        )
        .unwrap();
    assert!(started.elapsed() < Duration::from_millis(500));
    assert!(matches!(
        timed_out.limit_hit,
        Some(SqlStreamLimitHit::MaxElapsed { limit_ms: 25, .. })
    ));

    let cancel = Arc::new(AtomicBool::new(true));
    assert!(matches!(
        db.query_readonly("SELECT id FROM logs", SqlQueryBudget::default(), Some(cancel.as_ref())),
        Err(ReadonlyQueryError::QueryCancelled)
    ));
    assert!(matches!(
        db.execute_guarded_write(
            "INSERT INTO logs VALUES (101, 'x')",
            "logs",
            SqlWriteOp::Insert,
            WriteConfirmState::Ready,
            Some(cancel.as_ref()),
        ),
        Err(GuardedWriteError::QueryCancelled)
    ));
    cancel.store(false, Ordering::SeqCst);
    assert!(matches!(
        db.execute_guarded_write(
            "INSERT INTO logs VALUES (101, 'x')",
            "logs",
            SqlWriteOp::Insert,
            WriteConfirmState::OperatorVetoed,
            None,
        ),
        Err(GuardedWriteError::OperatorVetoed)
    ));

    let src_path = unique_temp_sqlite_path("src_wal");
    let dst_path = unique_temp_sqlite_path("dst_clone");
    let mut wal_db = SqlxMultiDbBackend::open_target_with_access(
        DbTarget::SqliteFile(src_path.clone()),
        DbAccessMode::ReadWrite,
    )
    .unwrap();
    wal_db
        .execute_raw_setup(
            "PRAGMA journal_mode = WAL;
             CREATE TABLE incidents (id INTEGER PRIMARY KEY, status TEXT NOT NULL);
             INSERT INTO incidents VALUES (1, 'open'), (2, 'open');",
        )
        .unwrap();
    wal_db.set_read_only(true).unwrap();
    wal_db.set_read_only(false).unwrap();
    assert_eq!(wal_db.access_mode(), DbAccessMode::ReadWrite);
    assert_eq!(
        wal_db.execute_guarded_write(
            "UPDATE incidents SET status = 'bulk'",
            "incidents",
            SqlWriteOp::Update,
            WriteConfirmState::Ready,
            None,
        ).unwrap().rows_affected,
        2
    );
    wal_db
        .execute_guarded_write(
            "UPDATE incidents SET status = 'resolved' WHERE id = 1",
            "incidents",
            SqlWriteOp::Update,
            WriteConfirmState::Ready,
            None,
        )
        .unwrap();
    clone_sqlite_via_sqlx_or_backup(&src_path, &dst_path).unwrap();
    let ro_clone =
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(dst_path.clone()), true).unwrap();
    assert!(matches!(
        ro_clone.execute_guarded_write(
            "DELETE FROM incidents WHERE id = 1",
            "incidents",
            SqlWriteOp::Delete,
            WriteConfirmState::Ready,
            None,
        ),
        Err(GuardedWriteError::ReadOnlyBackend)
    ));
    assert_eq!(
        decode_exact_decimal_str("9007199254740993".to_string()).0,
        serde_json::json!("9007199254740993")
    );

    drop(ro_clone);
    drop(wal_db);
    for p in [&src_path, &dst_path] {
        let _ = std::fs::remove_file(p);
        let _ = std::fs::remove_file(format!("{}-wal", p.display()));
        let _ = std::fs::remove_file(format!("{}-shm", p.display()));
    }
}

#[test]
fn pg_xact_deltas_mixed_case_views_and_short_secret_url_scrubber() {
    let stmt_ref = QualifiedTableRef {
        schema: None,
        table: "orders".to_string(),
    };
    let before = vec![("public".to_string(), "prior_table".to_string(), 5)];
    let after = vec![
        ("public".to_string(), "prior_table".to_string(), 5),
        ("public".to_string(), "orders".to_string(), 1),
        ("public".to_string(), "order_items".to_string(), 3),
        ("public".to_string(), "AuditLog".to_string(), 1),
        ("security".to_string(), "events".to_string(), 2),
    ];
    let (affected, mutated) =
        summarize_pg_xact_table_deltas("public", &stmt_ref, &before, &after, 1);
    assert_eq!(affected, 7);
    assert_eq!(
        mutated,
        BTreeSet::from([
            QualifiedTableRef { schema: None, table: "orders".into() },
            QualifiedTableRef { schema: None, table: "order_items".into() },
            QualifiedTableRef { schema: None, table: "AuditLog".into() },
            QualifiedTableRef { schema: Some("security".into()), table: "events".into() },
        ])
    );

    let base = TableSchema::new(
        "Items",
        vec![ColumnSchema::with_cid(
            0,
            "ID",
            "INTEGER",
            ColumnConstraint::from_pk_and_notnull(true, true),
        )],
    );
    let view_rows = vec![("items".to_string(), "id".to_string(), "INTEGER".to_string(), false)];
    for dialect in [SqlDialectKind::Postgres, SqlDialectKind::MySql] {
        let mut tables = vec![base.clone()];
        append_view_schemas(&mut tables, view_rows.clone(), dialect);
        assert_eq!(tables.len(), 2);
        assert_eq!(tables[1].row_count, crate::schema::TableRowCount::Unknown);
    }
    let mut both = vec![base];
    append_view_schemas(&mut both, view_rows, SqlDialectKind::Postgres);
    let GrammarCartridgeSpec::LarkGrammar(lark) =
        compile_portable_lark_grammar_for_schemas_for_dialect(&both, Mode::Read, SqlDialectKind::Postgres)
    else {
        panic!("expected LarkGrammar");
    };
    use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};
    let tokens = TokenizerHarness::synthetic_byte_bpe(&[b" FROM ".to_vec()], b"<eos>").unwrap();
    let verifier = GrammarVerifier::new(tokens, GrammarUnderTest::Lark(std::sync::Arc::unwrap_or_clone(lark))).unwrap();
    for (sql, valid) in [
        (r#"SELECT "ID" FROM "Items";"#, true),
        (r#"SELECT "id" FROM "items";"#, true),
        ("SELECT ID FROM ITEMS;", true),
        (r#"SELECT "ID" FROM items;"#, false),
        (r#"SELECT "id" FROM "Items";"#, false),
    ] {
        assert_eq!(verifier.verify_string_greedy(sql).unwrap().is_accepted(), valid, "{sql}");
    }

    let raw_url = "postgres://postgres:a@127.0.0.1:5432/app";
    let err = anyhow!(
        "database connection failed on postgres://postgres:a@127.0.0.1:5432/app: invalid catalog"
    );
    let scrubbed = scrub_db_url_error(err, raw_url).to_string();
    assert!(scrubbed.contains("postgres://postgres:***@127.0.0.1:5432/app"));
    assert!(scrubbed.contains("database connection failed"));
}
