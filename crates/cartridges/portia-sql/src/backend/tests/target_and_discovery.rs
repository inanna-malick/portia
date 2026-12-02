//! Unit and live `SqlitePool` (`sqlite::memory:`) tests for [`DbTarget`], `sea-schema` discovery,
//! type normalization, blob decoding, and foreign-key enforcement ().

use std::path::PathBuf;

use crate::schema::{ForeignKeyDeleteRule, TableRowCount};
use portia_core::WriteConfirmState;
use sea_schema::mysql::def::{
    NumericAttr as MyNum, StringAttr as MyStr, TimeAttr as MyTime, Type as MyType,
};
use sea_schema::postgres::def::{
    ArbitraryPrecisionNumericAttr as PgNum, EnumDef as PgEnum, StringAttr as PgStr,
    TimeAttr as PgTime, Type as PgType,
};

use crate::engine::SqlWriteOp;

use crate::backend::{
    format_describe_table_rows, format_show_tables_rows, format_sql_blob_cell,
    normalize_sea_mysql_type, normalize_sea_postgres_type, normalize_sql_type_name,
    CanonicalSqlType, DbTarget, ReadonlyQueryError, SqlDialectKind, SqlQueryBudget,
    SqlxMultiDbBackend,
};

#[test]
fn db_target_parses_memory_files_multibyte_utf8_sqlite_paths_and_three_dialect_urls() {
    assert_eq!(DbTarget::parse(":memory:").unwrap(), DbTarget::SqliteMemory);
    assert_eq!(
        DbTarget::parse("sqlite::memory:").unwrap(),
        DbTarget::SqliteMemory
    );
    assert_eq!(
        DbTarget::parse("examples/bgp_incidents.sqlite").unwrap(),
        DbTarget::SqliteFile(PathBuf::from("examples/bgp_incidents.sqlite"))
    );
    let sqlite_url = DbTarget::parse("sqlite:///tmp/demo.db?mode=rwc").unwrap();
    assert_eq!(sqlite_url.dialect(), SqlDialectKind::Sqlite);
    assert_eq!(
        sqlite_url.sqlite_file_path(),
        Some(PathBuf::from("/tmp/demo.db"))
    );

    // Multibyte UTF-8 across byte index 9 (`"sqlite:🎉_test.db"`) must never panic mid-codepoint:
    let utf8_sqlite = DbTarget::parse("sqlite:🎉_test.db").unwrap();
    assert_eq!(utf8_sqlite.dialect(), SqlDialectKind::Sqlite);
    assert_eq!(
        utf8_sqlite.sqlite_file_path(),
        Some(PathBuf::from("🎉_test.db"))
    );
    let utf8_url = DbTarget::parse("sqlite:///tmp/🎉_demo.db?mode=ro").unwrap();
    assert_eq!(
        utf8_url.sqlite_file_path(),
        Some(PathBuf::from("/tmp/🎉_demo.db"))
    );
    let utf8_scheme_adjacent = DbTarget::parse("sqlite:🎉").unwrap();
    assert_eq!(
        utf8_scheme_adjacent.sqlite_file_path(),
        Some(PathBuf::from("🎉"))
    );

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
    for int_ty in [
        "INT2", "INT4", "INT8", "SERIAL", "BIGSERIAL", "BIGINT", "TINYINT UNSIGNED",
    ] {
        assert_eq!(normalize_sql_type_name(int_ty), CanonicalSqlType::Integer, "{int_ty}");
    }
    for real_ty in [
        "FLOAT4", "FLOAT8", "REAL", "NUMERIC(12,2)", "DECIMAL(10,4)", "DOUBLE PRECISION",
    ] {
        assert_eq!(normalize_sql_type_name(real_ty), CanonicalSqlType::Real, "{real_ty}");
    }
    for bool_ty in ["BOOL", "BOOLEAN"] {
        assert_eq!(normalize_sql_type_name(bool_ty), CanonicalSqlType::Boolean, "{bool_ty}");
    }
    for json_ty in ["JSON", "JSONB"] {
        assert_eq!(normalize_sql_type_name(json_ty), CanonicalSqlType::Json, "{json_ty}");
    }
    for ts_ty in [
        "DATE", "TIME", "TIMESTAMP", "TIMESTAMPTZ", "TIMESTAMP WITH TIME ZONE", "DATETIME",
    ] {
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
    assert_eq!(
        normalize_sea_postgres_type(&PgType::TimestampWithTimeZone(PgTime::default())),
        CanonicalSqlType::Timestamp
    );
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
fn sqlite_boolean_affinity_preserves_non_boolean_storage_classes() {
    let db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory).unwrap();
    db.execute_raw_setup(
        "CREATE TABLE flags (flag BOOLEAN);
         INSERT INTO flags VALUES (0), (1), (2), (1.5), ('unknown'), (X'AB'), (NULL);",
    )
    .unwrap();
    let result = db
        .query_readonly("SELECT flag AS value FROM flags ORDER BY rowid", SqlQueryBudget::default(), None)
        .unwrap();
    assert_eq!(
        serde_json::json!(result.rows),
        serde_json::json!([[false], [true], [2], [1.5], ["unknown"], ["<blob: 1 bytes, hex=ab>"], [null]]),
    );
}

#[test]
fn sqlite_discovery_marks_exact_bounded_and_unmeasured_row_counts() {
    let db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory).unwrap();
    db.execute_raw_setup("CREATE TABLE items(id INTEGER PRIMARY KEY);").unwrap();
    let read_count = || db.discover_schemas().unwrap()[0].row_count;
    assert_eq!(read_count(), TableRowCount::Exact(0));
    db.execute_raw_setup(
        "WITH RECURSIVE n(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM n WHERE i < 99999)
         INSERT INTO items SELECT i FROM n;",
    ).unwrap();
    assert_eq!(read_count(), TableRowCount::Exact(99_999));
    db.execute_raw_setup("INSERT INTO items VALUES (100000);").unwrap();
    assert_eq!(read_count(), TableRowCount::Exact(100_000));
    db.execute_raw_setup("INSERT INTO items VALUES (100001);").unwrap();
    assert_eq!(read_count(), TableRowCount::AtLeast(100_000));
    assert_eq!(db.discover_schemas_metadata().unwrap()[0].row_count, TableRowCount::Unknown);
    assert_eq!(db.discover_base_table_schemas().unwrap()[0].row_count, TableRowCount::Unknown);
    assert_eq!(db.discover_table_schema("items").unwrap().row_count, TableRowCount::Unknown);
}

#[test]
fn sqlite_key_nullability_and_rowid_generation_follow_catalog_storage() {
    use crate::schema::{ColumnConstraint as C, ColumnGenerationPolicy as G};
    use crate::session::render_describe_table_ddl_sketch;
    let db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory).unwrap();
    db.execute_raw_setup(
        "CREATE TABLE ordinary(k INTEGER PRIMARY KEY);
         CREATE TABLE table_desc(k INTEGER, PRIMARY KEY(k DESC));
         CREATE TABLE inline_desc(k INTEGER PRIMARY KEY DESC);
         CREATE TABLE short_int(k INT PRIMARY KEY);
         CREATE TABLE explicit(k TEXT NOT NULL PRIMARY KEY);
         CREATE TABLE strict_key(k TEXT PRIMARY KEY) STRICT;
         CREATE TABLE strict_alias(k INTEGER PRIMARY KEY) STRICT;
         CREATE TABLE no_rowid(k INTEGER PRIMARY KEY) WITHOUT ROWID;
         INSERT INTO ordinary VALUES(NULL);
         INSERT INTO table_desc VALUES(NULL);
         INSERT INTO inline_desc VALUES(NULL);
         INSERT INTO short_int VALUES(NULL);
         INSERT INTO strict_alias VALUES(NULL);"
    ).unwrap();
    let schemas = db.discover_schemas().unwrap();
    for (name, constraint, generation) in [
        ("ordinary", C::PrimaryKey, G::GeneratedByDefaultIdentity),
        ("table_desc", C::PrimaryKey, G::GeneratedByDefaultIdentity),
        ("strict_alias", C::PrimaryKey, G::GeneratedByDefaultIdentity),
        ("inline_desc", C::NullablePrimaryKey, G::None),
        ("short_int", C::NullablePrimaryKey, G::None),
        ("explicit", C::PrimaryKey, G::None),
        ("strict_key", C::PrimaryKey, G::None),
        ("no_rowid", C::PrimaryKey, G::None),
    ] {
        let table = schemas.iter().find(|s| s.table_name == name).unwrap();
        let key = &table.columns[0];
        assert!(key.is_primary_key());
        assert_eq!(key.constraint, constraint, "{name}");
        assert_eq!(key.generation, generation, "{name}");
        let ddl = render_describe_table_ddl_sketch(Some(&db), table);
        if key.nullable() {
            assert!(ddl.contains("k INT PRIMARY KEY  -- pk, 0 distinct, 1 null"), "{ddl}");
            assert!(crate::schema_normalizer::render_canonical_table_ddl(table, &[]).contains("k INT PRIMARY KEY"));
        } else if key.generation == G::GeneratedByDefaultIdentity {
            assert!(ddl.contains("-- pk, 1 distinct, 0 nulls"), "{ddl}");
        } else {
            assert!(db.execute_raw_setup(&format!("INSERT INTO {name} VALUES(NULL)")).is_err(), "{name}");
        }
    }
    let legacy: C = serde_json::from_str(r#""primary_key""#).unwrap();
    assert!(legacy.is_primary_key() && legacy.is_not_null() && !legacy.is_nullable());
    assert_eq!(serde_json::to_string(&legacy).unwrap(), r#""primary_key""#);
    let nullable: C = serde_json::from_str(r#""nullable_primary_key""#).unwrap();
    assert!(nullable.is_primary_key() && nullable.is_nullable() && !nullable.is_not_null());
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
    )
    .unwrap();

    let schemas = db.discover_schemas().unwrap();
    let (_, names, _) = crate::session::render_show_tables_catalog_sql_paged(&schemas, None, None, None).unwrap();
    let (show_cols, show_rows) = format_show_tables_rows(names);
    assert_eq!(show_cols, vec!["table_name"]);
    assert_eq!(
        show_rows,
        vec![
            vec![serde_json::json!("accounts")],
            vec![serde_json::json!("ledger_entries")],
            vec![serde_json::json!("v_ledger")],
        ]
    );
    assert_eq!(schemas.iter().find(|s| s.table_name == "v_ledger").unwrap().row_count, TableRowCount::Unknown);

    let acct = schemas.iter().find(|s| s.table_name == "accounts").unwrap();
    let (desc_cols, desc_rows) = format_describe_table_rows(acct);
    assert_eq!(
        desc_cols,
        vec!["cid", "name", "type", "notnull", "pk", "has_default"]
    );
    assert_eq!(
        desc_rows[0],
        serde_json::json!([0, "account_id", "INTEGER", 1, 1, 1]).as_array().unwrap().clone()
    );
    assert_eq!(desc_rows[1][5], serde_json::json!(0));
    assert_eq!(desc_rows[1][2], serde_json::json!("TEXT"));
    assert_eq!(desc_rows[2][2], serde_json::json!("BOOLEAN"));
    assert_eq!(desc_rows[3][2], serde_json::json!("JSON"));
    assert_eq!(desc_rows[4][2], serde_json::json!("TIMESTAMP"));

    let ledger = schemas.iter().find(|s| s.table_name == "ledger_entries").unwrap();
    assert_eq!(ledger.row_count, TableRowCount::Exact(2));
    assert_eq!(ledger.foreign_keys.len(), 1);
    assert_eq!(ledger.foreign_keys[0].parent_table, "accounts");
    assert_eq!(ledger.foreign_keys[0].parent_pk_column, "account_id");
    assert_eq!(ledger.foreign_keys[0].on_delete, ForeignKeyDeleteRule::Cascade);

    let out = db
        .query_readonly(
            "SELECT entry_id, amount, payload FROM ledger_entries ORDER BY entry_id",
            SqlQueryBudget::default(),
            None,
        )
        .unwrap();
    assert_eq!(out.columns, vec!["entry_id", "amount", "payload"]);
    assert_eq!(
        out.rows[0],
        vec![
            serde_json::json!(10),
            serde_json::json!(42.5),
            serde_json::json!("<blob: 4 bytes, hex=deadbeef>"),
        ]
    );
    assert_eq!(out.rows[1][2], serde_json::json!("<blob: 0 bytes>"));
    assert!(format_sql_blob_cell(&[0xAB; 64]).starts_with("<blob: 64 bytes, sha256_prefix="));

    let zero = db
        .query_readonly(
            "SELECT entry_id, amount FROM ledger_entries WHERE entry_id < 0",
            SqlQueryBudget::default(),
            None,
        )
        .unwrap();
    assert_eq!(zero.columns, vec!["entry_id", "amount"]);
    assert!(zero.rows.is_empty());
    assert!(matches!(
        db.query_readonly("DELETE FROM ledger_entries", SqlQueryBudget::default(), None),
        Err(ReadonlyQueryError::InvalidReadSql(_))
    ));
    assert!(matches!(
        db.query_readonly("PRAGMA foreign_keys = OFF", SqlQueryBudget::default(), None),
        Err(ReadonlyQueryError::AuthorizerDenied(_))
    ));
    assert!(db
        .execute_guarded_write(
            "INSERT INTO ledger_entries VALUES (99, 999, 1.0, NULL)",
            "ledger_entries",
            SqlWriteOp::Insert,
            WriteConfirmState::Ready,
            None,
        )
        .is_err());
}

#[test]
fn canonical_discovery_populates_check_constraints_fks_and_skips_broken_sqlite_views() {
    let db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory).unwrap();
    db.execute_raw_setup(
        "CREATE TABLE parents (parent_id INTEGER PRIMARY KEY, slug TEXT NOT NULL UNIQUE);
         CREATE TABLE quotas (
             quota_id INTEGER PRIMARY KEY,
             parent_id INTEGER NOT NULL REFERENCES parents,
             balance INTEGER NOT NULL CHECK (balance >= 0),
             tier TEXT NOT NULL,
             CONSTRAINT chk_tier CHECK (tier IN ('FREE', 'PRO')),
             UNIQUE (parent_id, tier)
         );
         CREATE TRIGGER trg_quotas_guard BEFORE DELETE ON quotas
         BEGIN SELECT RAISE(ABORT, 'locked'); END;
         CREATE VIEW v_quotas AS SELECT quota_id, balance FROM quotas;
         CREATE TABLE drop_me (z INT);
         CREATE VIEW v_broken AS SELECT z FROM drop_me;
         DROP TABLE drop_me;",
    )
    .unwrap();

    let all = db.discover_schemas().unwrap();
    let names: Vec<&str> = all.iter().map(|s| s.table_name.as_str()).collect();
    assert_eq!(names, vec!["parents", "quotas", "v_quotas"]);

    let parents = all.iter().find(|s| s.table_name == "parents").unwrap();
    assert_eq!(parents.referenced_by.len(), 1);
    assert_eq!(parents.referenced_by[0].child_table, "quotas");
    assert_eq!(parents.referenced_by[0].child_fk_column, "parent_id");
    assert_eq!(parents.unique_constraints, vec![vec!["slug".to_string()]]);

    let v_quotas = all.iter().find(|s| s.table_name == "v_quotas").unwrap();
    assert!(v_quotas
        .view_definition
        .as_deref()
        .is_some_and(|d| d.contains("SELECT quota_id, balance FROM quotas")));

    let base_only = db.discover_base_table_schemas().unwrap();
    let base_names: Vec<&str> = base_only.iter().map(|s| s.table_name.as_str()).collect();
    assert_eq!(base_names, vec!["parents", "quotas"]);

    let single = db.discover_table_schema("quotas").unwrap();
    assert_eq!(single.foreign_keys.len(), 1);
    assert_eq!(single.foreign_keys[0].parent_table, "parents");
    assert_eq!(single.foreign_keys[0].parent_pk_column, "parent_id");
    assert_eq!(
        single.unique_constraints,
        vec![vec!["parent_id".to_string(), "tier".to_string()]]
    );
    assert_eq!(single.triggers.len(), 1);
    assert!(single.triggers[0].contains("trg_quotas_guard"));
    let single_parents = db.discover_table_schema("parents").unwrap();
    assert_eq!(single_parents.referenced_by, parents.referenced_by);
    assert_eq!(
        single.check_constraints,
        vec![
            "balance >= 0".to_string(),
            "tier IN ('FREE', 'PRO')".to_string()
        ]
    );
    assert_eq!(
        base_only
            .iter()
            .find(|s| s.table_name == "quotas")
            .unwrap()
            .check_constraints,
        single.check_constraints
    );
}

#[test]
fn guarded_backend_rejects_an_updatable_view_before_any_trigger_runs() {
    let db = SqlxMultiDbBackend::open_in_memory().unwrap();
    db.execute_raw_setup(
        "CREATE TABLE crews(id INTEGER PRIMARY KEY);
         CREATE VIEW public_crews AS SELECT id FROM crews;
         CREATE TRIGGER add_crew INSTEAD OF INSERT ON public_crews
         BEGIN INSERT INTO crews VALUES (NEW.id); END;",
    ).unwrap();
    for relation in ["public_crews", "main.public_crews"] {
        let error = db.execute_guarded_write(
            &format!("INSERT INTO {relation}(id) VALUES (1)"), relation, SqlWriteOp::Insert,
            WriteConfirmState::Ready, None,
        ).unwrap_err();
        assert!(matches!(error, crate::GuardedWriteError::InvalidWriteSql(_)));
    }
    assert!(db.query_readonly("SELECT id FROM crews", Default::default(), None).unwrap().rows.is_empty());
}

#[test]
fn sqlite_view_computed_columns_infer_types_out_of_order_and_preserve_numeric_lark_partition() {
    use portia_core::{GrammarCartridgeSpec, Mode};
    use crate::schema::RelationKind;
    use crate::grammar_trie::compile_portable_lark_grammar_for_schemas_for_dialect;

    let db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory).unwrap();
    db.execute_raw_setup(
        "CREATE TABLE workspaces (
             workspace_id INTEGER PRIMARY KEY,
             slug TEXT NOT NULL,
             seats INTEGER NOT NULL,
             monthly_fee REAL NOT NULL
         );
         CREATE TABLE seat_events (
             event_id INTEGER PRIMARY KEY,
             workspace_id INTEGER NOT NULL REFERENCES workspaces(workspace_id),
             delta_seats INTEGER NOT NULL,
             overage_charge REAL NOT NULL
         );
         -- Alphabetically BEFORE `workspaces` and `seat_events`!
         CREATE VIEW active_rollup AS
             SELECT
                 w.workspace_id,
                 UPPER(TRIM(w.slug)) AS norm_slug,
                 COALESCE(SUM(e.delta_seats), 0) AS seats,
                 COALESCE(SUM(e.overage_charge), 0.0) AS total_overage,
                 COALESCE(SUM(w.monthly_fee), 0) AS total_fee_zero_int,
                 COUNT(*) AS event_count,
                 ROUND(AVG(e.overage_charge), 2) AS avg_overage,
                 w.seats + 1 AS bumped_seats,
                 w.seats + w.monthly_fee AS mixed_arith,
                 CASE WHEN COUNT(*) > 0 THEN MAX(e.delta_seats) ELSE 0 END AS peak_delta,
                 COUNT(*) > 0 AS has_events
             FROM workspaces w
             LEFT JOIN seat_events e ON e.workspace_id = w.workspace_id
             GROUP BY w.workspace_id, w.slug, w.seats, w.monthly_fee;
         -- View-over-view ordered alphabetically BEFORE `active_rollup` AND using CTE + UNION!
         CREATE VIEW aa_chain_summary AS
             WITH unioned AS (
                 SELECT workspace_id, seats, 1 AS weight FROM active_rollup
                 UNION ALL
                 SELECT workspace_id, seats, 2.5 AS weight FROM active_rollup
             )
             SELECT u.*, CAST(u.seats AS REAL) AS seats_as_real
             FROM unioned u;",
    )
    .unwrap();

    let all_schemas = db.discover_schemas().unwrap();
    let active = all_schemas
        .iter()
        .find(|s| s.table_name == "active_rollup")
        .expect("discovered active_rollup");
    assert_eq!(active.relation_kind, RelationKind::View);

    let active_types: Vec<(&str, CanonicalSqlType)> = active
        .columns
        .iter()
        .map(|c| (c.name.as_str(), c.col_type))
        .collect();
    assert_eq!(
        active_types,
        vec![
            ("workspace_id", CanonicalSqlType::Integer),
            ("norm_slug", CanonicalSqlType::Text),
            ("seats", CanonicalSqlType::Integer),
            ("total_overage", CanonicalSqlType::Real),
            ("total_fee_zero_int", CanonicalSqlType::Real),
            ("event_count", CanonicalSqlType::Integer),
            ("avg_overage", CanonicalSqlType::Real),
            ("bumped_seats", CanonicalSqlType::Integer),
            ("mixed_arith", CanonicalSqlType::Real),
            ("peak_delta", CanonicalSqlType::Integer),
            ("has_events", CanonicalSqlType::Boolean),
        ]
    );

    let (_, desc_rows) = format_describe_table_rows(active);
    assert_eq!(desc_rows[2][2], serde_json::json!("INTEGER"));
    assert_eq!(desc_rows[3][2], serde_json::json!("REAL"));
    assert_eq!(desc_rows[5][2], serde_json::json!("INTEGER"));
    assert_eq!(desc_rows[6][2], serde_json::json!("REAL"));

    let chain = all_schemas
        .iter()
        .find(|s| s.table_name == "aa_chain_summary")
        .expect("discovered aa_chain_summary");
    let chain_types: Vec<(&str, CanonicalSqlType)> = chain
        .columns
        .iter()
        .map(|c| (c.name.as_str(), c.col_type))
        .collect();
    assert_eq!(
        chain_types,
        vec![
            ("workspace_id", CanonicalSqlType::Integer),
            ("seats", CanonicalSqlType::Integer),
            ("weight", CanonicalSqlType::Real),
            ("seats_as_real", CanonicalSqlType::Real),
        ]
    );

    // Single-view discovery delegates cleanly so base tables and intermediate views are available:
    let single_active = db.discover_table_schema("active_rollup").unwrap();
    assert_eq!(single_active, *active);
    let single_chain = db.discover_table_schema("aa_chain_summary").unwrap();
    assert_eq!(single_chain, *chain);

    // Verify `numeric_exprs.rs` places `seats` (a homonym shared with `workspaces.seats`) and
    // `total_overage` in `SCHEMA_NUM_COLUMN_IDENT` rather than `SCHEMA_NON_NUM_COLUMN_IDENT`!
    let GrammarCartridgeSpec::LarkGrammar(read_lark) =
        compile_portable_lark_grammar_for_schemas_for_dialect(&all_schemas, Mode::Read, crate::SqlDialectKind::Sqlite)
    else {
        panic!("expected LarkGrammar");
    };
    let num_line = read_lark
        .lines()
        .find(|l| l.starts_with("SCHEMA_NUM_COLUMN_IDENT"))
        .expect("SCHEMA_NUM_COLUMN_IDENT line");
    let non_num_line = read_lark
        .lines()
        .find(|l| l.starts_with("SCHEMA_NON_NUM_COLUMN_IDENT"))
        .expect("SCHEMA_NON_NUM_COLUMN_IDENT line");
    for num_col in ["seats", "total_overage", "event_count", "avg_overage"] {
        assert!(
            num_line.contains(num_col),
            "expected `{num_col}` in SCHEMA_NUM_COLUMN_IDENT: {num_line}"
        );
        assert!(
            !non_num_line.contains(num_col),
            "`{num_col}` must NOT leak into SCHEMA_NON_NUM_COLUMN_IDENT: {non_num_line}"
        );
    }
}

#[test]
fn three_dialect_column_generation_policy_discovery_and_describe_wire_layout_hold() {
    use crate::backend::discovery::{
        classify_mysql_column_generation, classify_postgres_column_generation,
        format_describe_table_rows,
    };
    use crate::schema::ColumnGenerationPolicy;

    let db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory).unwrap();
    db.execute_raw_setup(
        "CREATE TABLE rowid_auto (
             id INTEGER PRIMARY KEY,
             qty INTEGER NOT NULL,
             doubled INTEGER GENERATED ALWAYS AS (qty * 2) VIRTUAL,
             plus_one INTEGER GENERATED ALWAYS AS (qty + 1) STORED,
             tag TEXT DEFAULT 'pending'
         );
         CREATE TABLE int_non_alias (
             id INT PRIMARY KEY,
             label TEXT NOT NULL
         );
         CREATE TABLE wr_items (
             id INTEGER PRIMARY KEY,
             label TEXT NOT NULL
         ) WITHOUT ROWID;
         CREATE TABLE comp_items (
             k1 INTEGER NOT NULL,
             k2 INTEGER NOT NULL,
             PRIMARY KEY (k1, k2)
         );",
    )
    .unwrap();

    let rowid_sc = db.discover_table_schema("rowid_auto").unwrap();
    let gen_by_name = |sc: &crate::schema::TableSchema, col: &str| {
        sc.columns
            .iter()
            .find(|c| c.name == col)
            .unwrap()
            .generation
    };
    assert_eq!(
        gen_by_name(&rowid_sc, "id"),
        ColumnGenerationPolicy::GeneratedByDefaultIdentity
    );
    assert_eq!(gen_by_name(&rowid_sc, "qty"), ColumnGenerationPolicy::None);
    assert_eq!(
        gen_by_name(&rowid_sc, "doubled"),
        ColumnGenerationPolicy::GeneratedExpression { stored: false }
    );
    assert_eq!(
        gen_by_name(&rowid_sc, "plus_one"),
        ColumnGenerationPolicy::GeneratedExpression { stored: true }
    );
    assert_eq!(
        gen_by_name(&rowid_sc, "tag"),
        ColumnGenerationPolicy::DefaultExpr
    );

    // Preserve exact 6-column `<tool_response>` DESCRIBE wire layout (`cid, name, type, notnull, pk, has_default`):
    let (desc_cols, desc_rows) = format_describe_table_rows(&rowid_sc);
    assert_eq!(
        desc_cols,
        vec!["cid", "name", "type", "notnull", "pk", "has_default"]
    );
    assert!(desc_rows.iter().all(|r| r.len() == 6));

    // `INT PRIMARY KEY` (not `"INTEGER"`), `WITHOUT ROWID`, and composite `INTEGER` PKs stay `None`:
    let int_sc = db.discover_table_schema("int_non_alias").unwrap();
    assert_eq!(gen_by_name(&int_sc, "id"), ColumnGenerationPolicy::None);
    let wr_sc = db.discover_table_schema("wr_items").unwrap();
    assert_eq!(gen_by_name(&wr_sc, "id"), ColumnGenerationPolicy::None);
    let comp_sc = db.discover_table_schema("comp_items").unwrap();
    assert_eq!(gen_by_name(&comp_sc, "k1"), ColumnGenerationPolicy::None);
    assert_eq!(gen_by_name(&comp_sc, "k2"), ColumnGenerationPolicy::None);

    // PostgreSQL `pg_attribute` classifier (`attidentity` / `attgenerated` take priority over `atthasdef`):
    assert_eq!(
        classify_postgres_column_generation("a", "", false, false),
        ColumnGenerationPolicy::GeneratedAlwaysIdentity
    );
    assert_eq!(
        classify_postgres_column_generation("d", "", false, false),
        ColumnGenerationPolicy::GeneratedByDefaultIdentity
    );
    assert_eq!(
        classify_postgres_column_generation("", "s", true, true),
        ColumnGenerationPolicy::GeneratedExpression { stored: true }
    );
    assert_eq!(
        classify_postgres_column_generation("", "v", true, false),
        ColumnGenerationPolicy::GeneratedExpression { stored: false }
    );
    assert_eq!(
        classify_postgres_column_generation("", "", true, false),
        ColumnGenerationPolicy::DefaultExpr
    );
    assert_eq!(
        classify_postgres_column_generation("", "", false, false),
        ColumnGenerationPolicy::None
    );

    // MySQL `ColumnExtra` + `information_schema.COLUMNS.EXTRA` classifier:
    assert_eq!(
        classify_mysql_column_generation(true, false, false, Some("auto_increment"), false, false),
        ColumnGenerationPolicy::GeneratedByDefaultIdentity
    );
    assert_eq!(
        classify_mysql_column_generation(false, true, true, Some("STORED GENERATED"), false, false),
        ColumnGenerationPolicy::GeneratedExpression { stored: true }
    );
    assert_eq!(
        classify_mysql_column_generation(
            false,
            true,
            true,
            Some("VIRTUAL GENERATED"),
            false,
            false
        ),
        ColumnGenerationPolicy::GeneratedExpression { stored: false }
    );
    assert_eq!(
        classify_mysql_column_generation(
            false,
            false,
            false,
            Some("DEFAULT_GENERATED"),
            false,
            true
        ),
        ColumnGenerationPolicy::DefaultExpr
    );
    assert_eq!(
        classify_mysql_column_generation(false, false, false, Some(""), false, false),
        ColumnGenerationPolicy::None
    );
}
