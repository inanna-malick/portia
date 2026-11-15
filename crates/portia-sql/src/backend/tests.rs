//! Unit and live `SqlitePool` (`sqlite::memory:` + WAL temp-file) integration tests for
//! [`SqlxMultiDbBackend`], `sea-schema` discovery, type normalization, streaming budgets, and
//! pure-SQL Steward row governance.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use portia_core::domain::ForeignKeyDeleteRule;
use portia_core::StewardAuthState;
use sea_schema::mysql::def::{NumericAttr as MyNum, StringAttr as MyStr, TimeAttr as MyTime, Type as MyType};
use sea_schema::postgres::def::{
    ArbitraryPrecisionNumericAttr as PgNum, EnumDef as PgEnum, StringAttr as PgStr,
    TimeAttr as PgTime, Type as PgType,
};

use crate::engine::SqlWriteOp;

use super::{
    build_steward_tier_count_sql, clone_sqlite_via_sqlx_or_backup, format_describe_table_rows,
    format_show_tables_rows, format_sql_blob_cell, normalize_sea_mysql_type,
    normalize_sea_postgres_type, normalize_sql_type_name, CanonicalSqlType, DbTarget,
    GuardedWriteError, QualifiedTableRef, ReadonlyQueryError, SqlDialectKind, SqlQueryBudget,
    SqlStreamLimitHit, SqlxMultiDbBackend,
};

fn unique_temp_sqlite_path(tag: &str) -> PathBuf {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    std::env::temp_dir().join(format!("portia_sqlx_backend_{tag}_{}_{nanos}.sqlite", std::process::id()))
}

#[test]
fn db_target_parses_memory_files_and_three_dialect_urls() {
    assert_eq!(DbTarget::parse(":memory:").unwrap(), DbTarget::SqliteMemory);
    assert_eq!(DbTarget::parse("sqlite::memory:").unwrap(), DbTarget::SqliteMemory);
    assert_eq!(DbTarget::parse("examples/bgp_incidents.sqlite").unwrap(), DbTarget::SqliteFile(PathBuf::from("examples/bgp_incidents.sqlite")));
    let sqlite_url = DbTarget::parse("sqlite:///tmp/demo.db?mode=rwc").unwrap();
    assert_eq!(sqlite_url.dialect(), SqlDialectKind::Sqlite);
    assert_eq!(sqlite_url.sqlite_file_path(), Some(PathBuf::from("/tmp/demo.db")));

    let pg = DbTarget::parse("postgresql://alice:pw@localhost:5432/analytics").unwrap();
    assert_eq!(pg.dialect(), SqlDialectKind::Postgres);
    assert!(!pg.is_in_memory());
    assert_eq!(pg.sqlite_file_path(), None);

    let my = DbTarget::parse("mysql://root@127.0.0.1:3306/shop").unwrap();
    assert_eq!(my.dialect(), SqlDialectKind::MySql);
    assert_eq!(SqlDialectKind::MySql.quote_ident("order"), "`order`");
    assert_eq!(SqlDialectKind::Postgres.quote_ident("order"), "\"order\"");
    assert!(DbTarget::parse("   ").is_err());
    assert!(DbTarget::parse("postgres://").is_err());
}

#[test]
fn context_window_type_normalization_converges_across_sqlite_postgres_and_mysql() {
    for int_ty in ["INT2", "INT4", "INT8", "SERIAL", "BIGSERIAL", "BIGINT", "TINYINT UNSIGNED"] {
        assert_eq!(normalize_sql_type_name(int_ty), CanonicalSqlType::Integer, "{int_ty}");
    }
    for real_ty in ["FLOAT4", "FLOAT8", "REAL", "NUMERIC(12,2)", "DECIMAL(10,4)", "DOUBLE PRECISION"] {
        assert_eq!(normalize_sql_type_name(real_ty), CanonicalSqlType::Real, "{real_ty}");
    }
    for bool_ty in ["BOOL", "BOOLEAN"] {
        assert_eq!(normalize_sql_type_name(bool_ty), CanonicalSqlType::Boolean, "{bool_ty}");
    }
    for json_ty in ["JSON", "JSONB"] {
        assert_eq!(normalize_sql_type_name(json_ty), CanonicalSqlType::Json, "{json_ty}");
    }
    for ts_ty in ["DATE", "TIME", "TIMESTAMP", "TIMESTAMPTZ", "TIMESTAMP WITH TIME ZONE", "DATETIME"] {
        assert_eq!(normalize_sql_type_name(ts_ty), CanonicalSqlType::Timestamp, "{ts_ty}");
    }
    for blob_ty in ["BYTEA", "BLOB", "LONGBLOB", "BINARY(16)", "VARBINARY(64)"] {
        assert_eq!(normalize_sql_type_name(blob_ty), CanonicalSqlType::Blob, "{blob_ty}");
    }
    for txt_ty in ["VARCHAR(255)", "CHAR(8)", "TEXT", "UUID", "ENUM('a','b')", ""] {
        assert_eq!(normalize_sql_type_name(txt_ty), CanonicalSqlType::Text, "{txt_ty}");
    }

    assert_eq!(normalize_sea_postgres_type(&PgType::Serial), CanonicalSqlType::Integer);
    assert_eq!(normalize_sea_postgres_type(&PgType::Numeric(PgNum::default())), CanonicalSqlType::Real);
    assert_eq!(normalize_sea_postgres_type(&PgType::Boolean), CanonicalSqlType::Boolean);
    assert_eq!(normalize_sea_postgres_type(&PgType::JsonBinary), CanonicalSqlType::Json);
    assert_eq!(normalize_sea_postgres_type(&PgType::TimestampWithTimeZone(PgTime::default())), CanonicalSqlType::Timestamp);
    assert_eq!(normalize_sea_postgres_type(&PgType::Bytea), CanonicalSqlType::Blob);
    assert_eq!(normalize_sea_postgres_type(&PgType::Uuid), CanonicalSqlType::Text);
    assert_eq!(normalize_sea_postgres_type(&PgType::Enum(PgEnum::default())), CanonicalSqlType::Text);
    assert_eq!(normalize_sea_postgres_type(&PgType::Varchar(PgStr::default())), CanonicalSqlType::Text);

    assert_eq!(normalize_sea_mysql_type(&MyType::BigInt(MyNum::default())), CanonicalSqlType::Integer);
    assert_eq!(normalize_sea_mysql_type(&MyType::Decimal(MyNum::default())), CanonicalSqlType::Real);
    assert_eq!(normalize_sea_mysql_type(&MyType::Bool), CanonicalSqlType::Boolean);
    assert_eq!(normalize_sea_mysql_type(&MyType::Json), CanonicalSqlType::Json);
    assert_eq!(normalize_sea_mysql_type(&MyType::Timestamp(MyTime::default())), CanonicalSqlType::Timestamp);
    assert_eq!(normalize_sea_mysql_type(&MyType::LongBlob), CanonicalSqlType::Blob);
    assert_eq!(normalize_sea_mysql_type(&MyType::Varchar(MyStr::default())), CanonicalSqlType::Text);
}

#[test]
fn live_sqlite_discovery_probe_rows_blob_decode_and_fk_enforcement() {
    let db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory).unwrap();
    db.execute_raw_setup(
        "CREATE TABLE accounts (account_id INTEGER PRIMARY KEY, email VARCHAR(120) NOT NULL, active BOOLEAN NOT NULL, meta JSONB, created_at TIMESTAMPTZ);
         CREATE TABLE ledger_entries (entry_id INTEGER PRIMARY KEY, account_id INT4 NOT NULL REFERENCES accounts ON DELETE CASCADE, amount NUMERIC(10,2) NOT NULL, payload BYTEA);
         CREATE VIEW v_ledger AS SELECT entry_id, amount FROM ledger_entries;
         INSERT INTO accounts VALUES (1, 'ada@ Lovelace.org', 1, '{\"tier\":\"pro\"}', '2026-11-14T19:58:00Z');
         INSERT INTO ledger_entries VALUES (10, 1, 42.5, X'DEADBEEF'), (11, 1, 7.25, X'');",
    ).unwrap();

    let schemas = db.discover_schemas().unwrap();
    let (show_cols, show_rows) = format_show_tables_rows(&schemas);
    assert_eq!(show_cols, vec!["table_name"]);
    assert_eq!(show_rows, vec![vec![serde_json::json!("accounts")], vec![serde_json::json!("ledger_entries")], vec![serde_json::json!("v_ledger")]]);
    assert_eq!(schemas.iter().find(|s| s.table_name == "v_ledger").unwrap().row_count, 0);

    let acct = schemas.iter().find(|s| s.table_name == "accounts").unwrap();
    let (desc_cols, desc_rows) = format_describe_table_rows(acct);
    assert_eq!(desc_cols, vec!["cid", "name", "type", "notnull", "pk"]);
    assert_eq!(desc_rows[0], serde_json::json!([0, "account_id", "INTEGER", 1, 1]).as_array().unwrap().clone());
    assert_eq!(desc_rows[1][2], serde_json::json!("TEXT"));
    assert_eq!(desc_rows[2][2], serde_json::json!("BOOLEAN"));
    assert_eq!(desc_rows[3][2], serde_json::json!("JSON"));
    assert_eq!(desc_rows[4][2], serde_json::json!("TIMESTAMP"));

    let ledger = schemas.iter().find(|s| s.table_name == "ledger_entries").unwrap();
    assert_eq!(ledger.row_count, 2);
    assert_eq!(ledger.foreign_keys.len(), 1);
    assert_eq!(ledger.foreign_keys[0].parent_table, "accounts");
    assert_eq!(ledger.foreign_keys[0].parent_pk_column, "account_id");
    assert_eq!(ledger.foreign_keys[0].on_delete, ForeignKeyDeleteRule::Cascade);

    let out = db.query_readonly("SELECT entry_id, amount, payload FROM ledger_entries ORDER BY entry_id", SqlQueryBudget::default(), None).unwrap();
    assert_eq!(out.columns, vec!["entry_id", "amount", "payload"]);
    assert_eq!(out.rows[0], vec![serde_json::json!(10), serde_json::json!(42.5), serde_json::json!("<blob: 4 bytes, hex=deadbeef>")]);
    assert_eq!(out.rows[1][2], serde_json::json!("<blob: 0 bytes>"));
    assert!(format_sql_blob_cell(&[0xAB; 64]).starts_with("<blob: 64 bytes, sha256_prefix="));

    let zero = db.query_readonly("SELECT entry_id, amount FROM ledger_entries WHERE entry_id < 0", SqlQueryBudget::default(), None).unwrap();
    assert_eq!(zero.columns, vec!["entry_id", "amount"]);
    assert!(zero.rows.is_empty());
    assert!(matches!(db.query_readonly("DELETE FROM ledger_entries", SqlQueryBudget::default(), None), Err(ReadonlyQueryError::InvalidReadSql(_))));
    assert!(matches!(db.query_readonly("PRAGMA foreign_keys = OFF", SqlQueryBudget::default(), None), Err(ReadonlyQueryError::AuthorizerDenied(_))));
    assert!(db.execute_guarded_write("INSERT INTO ledger_entries VALUES (99, 999, 1.0, NULL)", "ledger_entries", SqlWriteOp::Insert, 10, &[], StewardAuthState::NotRequired, None).is_err());
}

#[test]
fn streaming_budgets_enforce_max_rows_max_bytes_deadline_and_atomic_cancel() {
    let db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory).unwrap();
    db.execute_raw_setup(
        "CREATE TABLE logs (id INTEGER PRIMARY KEY, body TEXT NOT NULL);
         WITH RECURSIVE seq(x) AS (VALUES(1) UNION ALL SELECT x + 1 FROM seq WHERE x < 100)
         INSERT INTO logs SELECT x, printf('%064d', x) FROM seq;",
    ).unwrap();

    let row_capped = db.query_readonly("SELECT id, body FROM logs ORDER BY id", SqlQueryBudget { max_materialized_rows: 3, max_materialized_bytes: 1_000_000, max_elapsed: Duration::from_secs(5) }, None).unwrap();
    assert_eq!(row_capped.rows.len(), 3);
    assert_eq!(row_capped.limit_hit, Some(SqlStreamLimitHit::MaxRows { limit: 3 }));

    let byte_capped = db.query_readonly("SELECT id, body FROM logs ORDER BY id", SqlQueryBudget { max_materialized_rows: 100, max_materialized_bytes: 150, max_elapsed: Duration::from_secs(5) }, None).unwrap();
    assert_eq!(byte_capped.rows.len(), 2);
    assert!(matches!(byte_capped.limit_hit, Some(SqlStreamLimitHit::MaxBytes { limit_bytes: 150, .. })));

    let started = Instant::now();
    let timed_out = db.query_readonly("WITH RECURSIVE r(x) AS (VALUES(1) UNION ALL SELECT x + 1 FROM r WHERE x < 5000000) SELECT x FROM r", SqlQueryBudget { max_materialized_rows: 10_000_000, max_materialized_bytes: usize::MAX, max_elapsed: Duration::from_millis(25) }, None).unwrap();
    assert!(started.elapsed() < Duration::from_millis(500));
    assert!(matches!(timed_out.limit_hit, Some(SqlStreamLimitHit::MaxElapsed { limit_ms: 25, .. })));

    let cancel = Arc::new(AtomicBool::new(true));
    assert!(matches!(db.query_readonly("SELECT id FROM logs", SqlQueryBudget::default(), Some(&cancel)), Err(ReadonlyQueryError::QueryCancelled)));
    assert!(matches!(db.execute_guarded_write("INSERT INTO logs VALUES (101, 'x')", "logs", SqlWriteOp::Insert, 5, &[], StewardAuthState::NotRequired, Some(&cancel)), Err(GuardedWriteError::QueryCancelled)));
    cancel.store(false, Ordering::SeqCst);
    assert_eq!(db.query_readonly("SELECT COUNT(*) FROM logs", SqlQueryBudget::default(), Some(&cancel)).unwrap().rows[0][0], serde_json::json!(100));
}

#[test]
fn steward_sql_governance_max_write_rows_and_wal_backup_clone_work_end_to_end() {
    let src_path = unique_temp_sqlite_path("src_wal");
    let dst_path = unique_temp_sqlite_path("dst_clone");
    let db = SqlxMultiDbBackend::open(DbTarget::SqliteFile(src_path.clone())).unwrap();
    db.execute_raw_setup(
        "PRAGMA journal_mode = WAL;
         CREATE TABLE incidents (id INTEGER PRIMARY KEY, status TEXT NOT NULL, policy_state TEXT NOT NULL);
         INSERT INTO incidents VALUES (1, 'open', 'ALLOW'), (2, 'open', 'ASK'), (3, 'open', 'DENY');",
    ).unwrap();
    let pcols = vec!["policy_state".to_string()];

    assert!(db.execute_guarded_write("UPDATE incidents SET status = 'closed' WHERE id = 3", "incidents", SqlWriteOp::Update, 5, &pcols, StewardAuthState::Granted, None).is_err());
    assert!(db.execute_guarded_write("DELETE FROM incidents WHERE id = 3", "incidents", SqlWriteOp::Delete, 5, &pcols, StewardAuthState::Granted, None).is_err());
    assert!(db.execute_guarded_write("INSERT INTO incidents VALUES (4, 'open', 'DENY')", "incidents", SqlWriteOp::Insert, 5, &pcols, StewardAuthState::Granted, None).is_err());

    assert!(db.execute_guarded_write("UPDATE incidents SET status = 'mitigated' WHERE id = 2", "incidents", SqlWriteOp::Update, 5, &pcols, StewardAuthState::PendingAsk, None).is_err());
    let granted = db.execute_guarded_write("UPDATE incidents SET status = 'mitigated' WHERE id = 2", "incidents", SqlWriteOp::Update, 5, &pcols, StewardAuthState::Granted, None).unwrap();
    assert_eq!(granted.rows_affected, 1);

    db.execute_guarded_write("UPDATE incidents SET status = 'resolved' WHERE id = 1", "incidents", SqlWriteOp::Update, 5, &pcols, StewardAuthState::NotRequired, None).unwrap();
    assert!(db.execute_guarded_write("UPDATE incidents SET status = 'bulk' WHERE id IN (1, 2)", "incidents", SqlWriteOp::Update, 1, &pcols, StewardAuthState::Granted, None).is_err());

    clone_sqlite_via_sqlx_or_backup(&src_path, &dst_path).unwrap();
    let ro_clone = SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(dst_path.clone()), true).unwrap();
    let check = ro_clone.query_readonly("SELECT id, status, policy_state FROM incidents ORDER BY id", SqlQueryBudget::default(), None).unwrap();
    assert_eq!(check.rows, vec![
        vec![serde_json::json!(1), serde_json::json!("resolved"), serde_json::json!("ALLOW")],
        vec![serde_json::json!(2), serde_json::json!("mitigated"), serde_json::json!("ASK")],
        vec![serde_json::json!(3), serde_json::json!("open"), serde_json::json!("DENY")],
    ]);
    assert!(matches!(
        ro_clone.execute_guarded_write("DELETE FROM incidents WHERE id = 1", "incidents", SqlWriteOp::Delete, 5, &pcols, StewardAuthState::Granted, None),
        Err(GuardedWriteError::ReadOnlyBackend)
    ));

    for _ in 0..2 {
        assert!(db.query_readonly("SELECT no_such_col FROM incidents", SqlQueryBudget::default(), None).is_err());
    }
    db.execute_guarded_write("UPDATE incidents SET status = 'rechecked_a' WHERE id = 1", "incidents", SqlWriteOp::Update, 5, &pcols, StewardAuthState::NotRequired, None).unwrap();
    db.execute_guarded_write("UPDATE incidents SET status = 'rechecked_b' WHERE id = 1", "incidents", SqlWriteOp::Update, 5, &pcols, StewardAuthState::NotRequired, None).unwrap();

    db.execute_raw_setup("CREATE TABLE other (target_id INTEGER PRIMARY KEY); INSERT INTO other VALUES (3);").unwrap();
    let join_err = db.execute_guarded_write("UPDATE incidents SET status = 'hijacked' FROM other WHERE incidents.id = other.target_id", "incidents", SqlWriteOp::Update, 5, &pcols, StewardAuthState::Granted, None).unwrap_err();
    assert!(matches!(join_err, GuardedWriteError::StewardUnsupportedMultiTableWrite { ref table } if table == "main.incidents"), "{join_err:?}");
    assert_eq!(db.query_readonly("SELECT status FROM incidents WHERE id = 3", SqlQueryBudget::default(), None).unwrap().rows, vec![vec![serde_json::json!("open")]]);
    assert!(matches!(db.execute_guarded_write("INSERT INTO incidents VALUES (4, 'open', 'RED_VETO')", "incidents", SqlWriteOp::Insert, 5, &pcols, StewardAuthState::Granted, None), Err(GuardedWriteError::StewardRowDenied { .. })));
    assert!(matches!(db.execute_guarded_write("INSERT INTO incidents VALUES (5, 'open', 'AMBER_STEWARD')", "incidents", SqlWriteOp::Insert, 5, &pcols, StewardAuthState::PendingAsk, None), Err(GuardedWriteError::StewardApprovalRequired { auth: StewardAuthState::PendingAsk, .. })));
    db.execute_guarded_write("INSERT INTO incidents VALUES (5, 'open', 'AMBER_STEWARD')", "incidents", SqlWriteOp::Insert, 5, &pcols, StewardAuthState::Granted, None).unwrap();

    drop(ro_clone);
    drop(db);
    for p in [&src_path, &dst_path] {
        let _ = std::fs::remove_file(p);
        let _ = std::fs::remove_file(format!("{}-wal", p.display()));
        let _ = std::fs::remove_file(format!("{}-shm", p.display()));
    }
}

#[test]
fn pass4_multiset_upserts_triggers_cascades_schema_qualification_and_pragma_ban() {
    let db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory).unwrap();
    db.execute_raw_setup(
        "CREATE TABLE items(id INTEGER PRIMARY KEY, value TEXT, policy TEXT);
         INSERT INTO items VALUES(1,'original','DENY'),(2,'original','ASK'),(3,'original','ALLOW');",
    ).unwrap();
    let cols = vec!["policy".to_string()];

    // #1a & #1b: UPSERT (`ON CONFLICT`, `REPLACE INTO`, `INSERT OR REPLACE`) is rejected outright in portable DML;
    // regular `UPDATE` on DENY fails even with grant, and `UPDATE` on ASK fails without grant and commits with grant.
    for upsert_sql in [
        "INSERT INTO items VALUES(1,'changed','DENY') ON CONFLICT(id) DO UPDATE SET value=excluded.value",
        "INSERT OR REPLACE INTO items VALUES(1,'changed','DENY')",
        "REPLACE INTO items VALUES(1,'changed','DENY')",
    ] {
        let up_err = db.execute_guarded_write(upsert_sql, "items", SqlWriteOp::Insert, 10, &cols, StewardAuthState::Granted, None).unwrap_err();
        assert!(matches!(up_err, GuardedWriteError::InvalidWriteSql(_)), "{up_err:?}");
    }
    let deny_up = db.execute_guarded_write("UPDATE items SET value='changed' WHERE id=1", "items", SqlWriteOp::Update, 10, &cols, StewardAuthState::Granted, None).unwrap_err();
    assert!(matches!(deny_up, GuardedWriteError::StewardRowDenied { ref table } if table == "items"), "{deny_up:?}");
    let ask_up = db.execute_guarded_write("UPDATE items SET value='changed' WHERE id=2", "items", SqlWriteOp::Update, 10, &cols, StewardAuthState::NotRequired, None).unwrap_err();
    assert!(matches!(ask_up, GuardedWriteError::StewardApprovalRequired { ref table, auth: StewardAuthState::NotRequired } if table == "items"), "{ask_up:?}");
    db.execute_guarded_write("UPDATE items SET value='approved' WHERE id=2", "items", SqlWriteOp::Update, 10, &cols, StewardAuthState::Granted, None).unwrap();

    // #1c: AFTER UPDATE trigger mutating a DENY row rolls back cleanly.
    db.execute_raw_setup("CREATE TRIGGER touch_protected AFTER UPDATE OF value ON items WHEN NEW.id=3 BEGIN UPDATE items SET value='triggered' WHERE id=1; END;").unwrap();
    let trig_err = db.execute_guarded_write("UPDATE items SET value='allowed-trigger' WHERE id=3", "items", SqlWriteOp::Update, 10, &cols, StewardAuthState::NotRequired, None).unwrap_err();
    assert!(matches!(trig_err, GuardedWriteError::StewardRowDenied { ref table } if table == "items"), "{trig_err:?}");
    assert_eq!(db.query_readonly("SELECT value FROM items WHERE id = 1", SqlQueryBudget::default(), None).unwrap().rows, vec![vec![serde_json::json!("original")]]);

    // #1d & #5: ON DELETE CASCADE touching a DENY child row in `children` rolls back; cascade row cap enforced.
    db.execute_raw_setup("CREATE TABLE parents(id INTEGER PRIMARY KEY, policy TEXT); CREATE TABLE children(id INTEGER PRIMARY KEY, parent_id INTEGER REFERENCES parents(id) ON DELETE CASCADE, policy TEXT); INSERT INTO parents VALUES(1,'ALLOW'),(2,'ALLOW'); INSERT INTO children VALUES(1,1,'DENY'),(2,2,'ALLOW'),(3,2,'ALLOW');").unwrap();
    let casc_err = db.execute_guarded_write("DELETE FROM parents WHERE id=1", "parents", SqlWriteOp::Delete, 10, &cols, StewardAuthState::NotRequired, None).unwrap_err();
    assert!(matches!(casc_err, GuardedWriteError::StewardRowDenied { ref table } if table == "children"), "{casc_err:?}");
    assert_eq!(db.query_readonly("SELECT COUNT(*) FROM children WHERE parent_id = 1", SqlQueryBudget::default(), None).unwrap().rows, vec![vec![serde_json::json!(1)]]);
    let cap_err = db.execute_guarded_write("DELETE FROM parents WHERE id=2", "parents", SqlWriteOp::Delete, 1, &cols, StewardAuthState::NotRequired, None).unwrap_err();
    assert!(matches!(cap_err, GuardedWriteError::WriteRowCapExceeded { affected: 3, max_write_rows: 1 }), "{cap_err:?}");

    // #2: Schema-qualified write target mismatch fails closed; resolved QualifiedTableRef quotes schema+table.
    let sch_err = db.execute_guarded_write("UPDATE other.items SET value='x' WHERE id=3", "items", SqlWriteOp::Update, 10, &cols, StewardAuthState::NotRequired, None).unwrap_err();
    assert!(matches!(sch_err, GuardedWriteError::InvalidWriteSql(ref msg) if msg.contains("statement targets other.items, expected main.items")), "{sch_err:?}");
    let qref = QualifiedTableRef::parse_expected("other.accounts", SqlDialectKind::Postgres).unwrap();
    assert!(build_steward_tier_count_sql(SqlDialectKind::Postgres, &qref, &cols, None, None).contains("FROM \"other\".\"accounts\""));

    // #3: ALL PRAGMAs (including comment-disguised & leading-comment) are banned in `query_readonly`.
    db.execute_raw_setup("CREATE TABLE checks(id INTEGER PRIMARY KEY, val INTEGER CHECK(val>0));").unwrap();
    for bad_pragma in ["PRAGMA ignore_check_constraints(ON) /* table_info */", "/* c */ PRAGMA table_info(items)", "/* c */ PRAGMA foreign_keys = OFF"] {
        let err = db.query_readonly(bad_pragma, SqlQueryBudget::default(), None).unwrap_err();
        assert!(err.to_string().contains("SQLReadAuthorizerDenied"), "{bad_pragma}: {err:#}");
    }
    assert!(db.execute_guarded_write("INSERT INTO checks VALUES(1,-9)", "checks", SqlWriteOp::Insert, 10, &[], StewardAuthState::NotRequired, None).is_err());
}

#[test]
fn wave6_lossless_governance_digest_deny_precedence_partial_timeout_and_access_hygiene() {
    use super::row_decode::decode_exact_decimal_str;
    use super::sandbox::DbAccessMode;
    use super::SqlStreamLimitHit;
    use std::time::Duration;

    // 1. Exact decimal string decoding (`> 2^53` integers & high-precision decimals never collapse in f64):
    assert_eq!(
        decode_exact_decimal_str("9007199254740993".to_string()).0,
        serde_json::json!(9007199254740993_i64)
    );
    assert_eq!(
        decode_exact_decimal_str("9007199254740993.25".to_string()).0,
        serde_json::Value::String("9007199254740993.25".to_string())
    );
    assert_eq!(
        decode_exact_decimal_str("42.75".to_string()).0,
        serde_json::json!(42.75)
    );

    // 2. Lossless storage-typed `ProtectedRowMultisetDigest`:
    //    - `BLOB X''` vs `TEXT '<blob: 0 bytes>'` must NOT collide!
    //    - `INTEGER 1` vs `TEXT '1'` vs `REAL 1.0` must NOT collide!
    //    - `> 32`-byte `BLOB` tail mutation at byte 48 must be caught!
    let db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory).unwrap();
    db.execute_raw_setup(
        "CREATE TABLE vault (id INTEGER PRIMARY KEY, cell ANY, policy TEXT NOT NULL) STRICT;
         INSERT INTO vault VALUES
            (1, X'', 'DENY'),
            (2, 1, 'DENY'),
            (3, zeroblob(64), 'DENY'),
            (4, 'ok', 'ALLOW');
         CREATE TRIGGER smuggle_empty_blob_as_text AFTER UPDATE ON vault WHEN NEW.id = 4 AND NEW.cell = 't_blob'
         BEGIN
            UPDATE vault SET cell = '<blob: 0 bytes>' WHERE id = 1;
         END;
         CREATE TRIGGER smuggle_int_as_text AFTER UPDATE ON vault WHEN NEW.id = 4 AND NEW.cell = 't_int'
         BEGIN
            UPDATE vault SET cell = '1' WHERE id = 2;
         END;
         CREATE TRIGGER smuggle_long_blob_tail AFTER UPDATE ON vault WHEN NEW.id = 4 AND NEW.cell = 't_tail'
         BEGIN
            UPDATE vault SET cell = zeroblob(48) || X'01' || zeroblob(15) WHERE id = 3;
         END;",
    )
    .unwrap();
    let pcols = vec!["policy".to_string()];
    for tag in ["t_blob", "t_int", "t_tail"] {
        let err = db
            .execute_guarded_write(
                &format!("UPDATE vault SET cell = '{tag}' WHERE id = 4"),
                "vault",
                SqlWriteOp::Update,
                10,
                &pcols,
                StewardAuthState::Granted,
                None,
            )
            .unwrap_err();
        assert!(
            matches!(err, GuardedWriteError::StewardRowDenied { ref table } if table == "vault"),
            "storage-typed governance digest failed to catch `{tag}`: {err:?}"
        );
    }

    // 3. Bulk write touching a `DENY` or `ASK` row while exceeding `max_write_rows = 1` MUST surface
    //    `StewardRowDenied` / `StewardApprovalRequired` (NEVER masked behind `WriteRowCapExceeded`!):
    let bulk_deny = db
        .execute_guarded_write(
            "UPDATE vault SET cell = 'bulk'",
            "vault",
            SqlWriteOp::Update,
            1,
            &pcols,
            StewardAuthState::NotRequired,
            None,
        )
        .unwrap_err();
    assert!(
        matches!(bulk_deny, GuardedWriteError::StewardRowDenied { .. }),
        "expected StewardRowDenied before WriteRowCapExceeded, got {bulk_deny:?}"
    );

    let ask_db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory).unwrap();
    ask_db
        .execute_raw_setup(
            "CREATE TABLE ledger (id INTEGER PRIMARY KEY, v INT, policy TEXT);
             INSERT INTO ledger VALUES (1, 10, 'ALLOW'), (2, 20, 'ALLOW'), (3, 30, 'ASK');",
        )
        .unwrap();
    let bulk_ask = ask_db
        .execute_guarded_write(
            "UPDATE ledger SET v = 99",
            "ledger",
            SqlWriteOp::Update,
            1,
            &pcols,
            StewardAuthState::NotRequired,
            None,
        )
        .unwrap_err();
    assert!(
        matches!(bulk_ask, GuardedWriteError::StewardApprovalRequired { .. }),
        "expected StewardApprovalRequired before WriteRowCapExceeded, got {bulk_ask:?}"
    );

    // 4. `set_read_only(true) -> set_read_only(false)` preserves original `max_write_rows = 1`
    //    AND `execute_raw_setup` resets `PRAGMA query_only = OFF` cleanly:
    let mut cap_db = SqlxMultiDbBackend::open_target_with_access(
        DbTarget::SqliteMemory,
        DbAccessMode::ReadWrite { max_write_rows: 1 },
    )
    .unwrap();
    cap_db
        .execute_raw_setup(
            "CREATE TABLE items (id INTEGER PRIMARY KEY, v INT);
             INSERT INTO items VALUES (1, 1), (2, 2);",
        )
        .unwrap();
    let _ = cap_db
        .query_readonly("SELECT * FROM items", SqlQueryBudget::default(), None)
        .unwrap();
    cap_db
        .execute_raw_setup("INSERT INTO items VALUES (3, 3);")
        .expect("execute_raw_setup must reset query_only = OFF");
    cap_db.set_read_only(true).unwrap();
    assert!(cap_db.is_read_only());
    cap_db.set_read_only(false).unwrap();
    assert_eq!(cap_db.access_mode().max_write_rows(), 1);
    let over = cap_db
        .execute_guarded_write(
            "UPDATE items SET v = 9",
            "items",
            SqlWriteOp::Update,
            usize::MAX,
            &[],
            StewardAuthState::NotRequired,
            None,
        )
        .unwrap_err();
    assert!(
        matches!(over, GuardedWriteError::WriteRowCapExceeded { affected: 3, max_write_rows: 1 }),
        "expected max_write_rows=1 preserved across RO toggle, got {over:?}"
    );

    // 5. SQLite `MaxElapsed` progress handler preserves already-streamed partial rows when interrupted mid-scan:
    let slow_out = cap_db
        .query_readonly(
            "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 5000000) SELECT x FROM cnt",
            SqlQueryBudget {
                max_materialized_rows: 500_000,
                max_materialized_bytes: 64 * 1024 * 1024,
                max_elapsed: Duration::from_millis(5),
            },
            None,
        )
        .unwrap();
    assert!(
        matches!(slow_out.limit_hit, Some(SqlStreamLimitHit::MaxElapsed { .. })),
        "expected MaxElapsed, got {:?}",
        slow_out.limit_hit
    );
    assert!(
        !slow_out.rows.is_empty(),
        "SQLite MaxElapsed must preserve rows already streamed before deadline"
    );
}
