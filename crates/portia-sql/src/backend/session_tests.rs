//! Unit and live `VACUUM INTO` tests for [`RedactedDbDisplay`], [`DbAccessMode`],
//! [`redact_db_url_credentials`], [`scrub_db_url_error`], and [`SqlxMultiDbBackend::open_session`].

use anyhow::anyhow;
use portia_core::StewardAuthState;

use crate::engine::SqlWriteOp;

use super::{
    redact_db_url_credentials, scrub_db_url_error, DbAccessMode, DbTarget, SqlQueryBudget,
    SqlxMultiDbBackend,
};

#[test]
fn redacted_db_display_and_error_scrubber_strip_raw_and_percent_encoded_secrets() {
    assert_eq!(
        redact_db_url_credentials("postgres://user:secret@localhost:5432/db?sslmode=disable").as_str(),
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
        redact_db_url_credentials("mysql://admin:p@ss:w0rd@10.0.0.5:3306/shop?password=topsecret&timeout=5").as_str(),
        "mysql://admin:***@10.0.0.5:3306/shop?password=***&timeout=5"
    );
    assert_eq!(
        redact_db_url_credentials("postgres://probe:fake_secret@127.0.0.1:1/db.sqlite?%70assword=encoded_key_secret&sslmode=invalid").as_str(),
        "postgres://probe:***@127.0.0.1:1/db.sqlite?%70assword=***&sslmode=invalid"
    );
    assert_eq!(
        redact_db_url_credentials("postgres://localhost/db?%53slPassword=s1&%74oken=s2&access_token=s3&api_key=s4&apikey=s5&%73ecret=s6").as_str(),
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
        DbAccessMode::ReadWrite { max_write_rows: 1 },
    )
    .unwrap();
    assert!(session.is_isolated_copy());
    assert!(!session.access_mode().is_read_only());
    assert_eq!(session.access_mode().max_write_rows(), 1);
    assert_eq!(session.source_db_display().as_str(), src_path.display().to_string());
    assert_ne!(session.working_db_display().as_str(), src_path.display().to_string());

    session
        .execute_guarded_write(
            "INSERT INTO vault VALUES (2, 'sandbox_only')",
            "vault",
            SqlWriteOp::Insert,
            10,
            &[],
            StewardAuthState::NotRequired,
            None,
        )
        .unwrap();
    assert!(session
        .execute_guarded_write(
            "UPDATE vault SET label = 'bulk'",
            "vault",
            SqlWriteOp::Update,
            10,
            &[],
            StewardAuthState::NotRequired,
            None,
        )
        .is_err());
    assert_eq!(
        writer
            .query_readonly("SELECT COUNT(*) FROM vault", SqlQueryBudget::default(), None)
            .unwrap()
            .rows,
        vec![vec![serde_json::json!(1)]],
        "isolated sandbox mutation must never touch source WAL database"
    );

    let mem = SqlxMultiDbBackend::open_in_memory().unwrap();
    mem.execute_raw_setup("CREATE TABLE mem_t (k INTEGER PRIMARY KEY); INSERT INTO mem_t VALUES (7);")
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
    assert_eq!(reopened.access_mode().max_write_rows(), 0);
    assert_eq!(
        reopened
            .query_readonly("SELECT k FROM mem_t", SqlQueryBudget::default(), None)
            .unwrap()
            .rows,
        vec![vec![serde_json::json!(7)]]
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
        assert!(text.contains("isolate_db_copy is only supported for local SQLite file paths"), "{text}");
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
        assert!(!msg.contains("fake_secret") && !msg.contains("encoded_key_secret"), "{msg}");
    }
}

#[test]
fn dialect_aware_governance_preserves_case_distinct_tables_on_postgres_and_mysql() {
    use std::collections::BTreeMap;
    use crate::engine::QualifiedTableRef;
    use super::governance::{build_governed_specs, find_target_spec, verify_protected_snapshots, SnapshotMap};
    use super::target::SqlDialectKind;
    use super::{GuardedWriteError, ProtectedRowMultisetDigest};
    use portia_core::StewardAuthState;

    for dialect in [SqlDialectKind::Postgres, SqlDialectKind::MySql] {
        let grouped = BTreeMap::from([
            (("public".to_string(), "Foo".to_string()), vec!["id".to_string(), "policy".to_string()]),
            (("public".to_string(), "foo".to_string()), vec!["id".to_string(), "policy".to_string()]),
        ]);
        let specs = build_governed_specs(dialect, grouped, &["policy".to_string()]);
        assert_eq!(specs.len(), 2);
        let upper_ref = QualifiedTableRef { schema: Some("public".to_string()), table: "Foo".to_string() };
        let lower_ref = QualifiedTableRef { schema: Some("public".to_string()), table: "foo".to_string() };
        assert_eq!(find_target_spec(&specs, &upper_ref).unwrap().table, "Foo");
        assert_eq!(find_target_spec(&specs, &lower_ref).unwrap().table, "foo");

        let mut deny_d = ProtectedRowMultisetDigest::default();
        deny_d.insert([0xAA; 32]);
        let empty = ProtectedRowMultisetDigest::default();
        let before: SnapshotMap = BTreeMap::from([
            (specs[0].snapshot_key(), (specs[0].clone(), deny_d, empty)),
            (specs[1].snapshot_key(), (specs[1].clone(), empty, empty)),
        ]);
        assert_eq!(before.len(), 2, "{dialect} must not collapse `Foo` and `foo` into one SnapshotMap key");
        let after_mutated_upper: SnapshotMap = BTreeMap::from([
            (specs[0].snapshot_key(), (specs[0].clone(), empty, empty)),
            (specs[1].snapshot_key(), (specs[1].clone(), empty, empty)),
        ]);
        let err = verify_protected_snapshots(&before, &after_mutated_upper, StewardAuthState::Granted).unwrap_err();
        assert!(matches!(err, GuardedWriteError::StewardRowDenied { ref table } if table == "public.Foo"), "{err:?}");
    }

    let sq_specs = build_governed_specs(
        SqlDialectKind::Sqlite,
        BTreeMap::from([(("main".to_string(), "Foo".to_string()), vec!["id".to_string(), "policy".to_string()])]),
        &["policy".to_string()],
    );
    assert_eq!(sq_specs[0].snapshot_key(), ("main".to_string(), "foo".to_string()));
    assert!(find_target_spec(&sq_specs, &QualifiedTableRef { schema: Some("main".to_string()), table: "foo".to_string() }).is_some());
}

#[test]
fn qualified_table_ref_round_trips_mixed_case_writes_across_postgres_mysql_and_sqlite() {
    use crate::engine::{
        parse_single_write_qualified_target_and_op_for_dialect,
        parse_single_write_statement_target_and_op, QualifiedTableRef, SqlAstError,
        SqlObjectNameError, SqlWriteOp,
    };
    use super::governance::{verify_resolved_target_and_scope, WriteTxArgs};
    use super::target::{validate_write_sql_qualified, DbTarget, SqlDialectKind};
    use super::{GuardedWriteError, SqlxMultiDbBackend};
    use portia_core::StewardAuthState;

    for (dialect, default_sch) in [(SqlDialectKind::Postgres, "public"), (SqlDialectKind::MySql, "app")] {
        for (sql, exp_sch, exp_tbl) in [
            ("UPDATE \"Items\" SET v = 1 WHERE id = 1", None, "Items"),
            ("UPDATE \"Sales\".\"Items\" SET v = 1 WHERE id = 1", Some("Sales"), "Items"),
            ("UPDATE \"Sales\".\"order\" SET v = 1 WHERE id = 1", Some("Sales"), "order"),
            ("UPDATE \"order\" SET v = 1 WHERE id = 1", None, "order"),
        ] {
            let (qref, op) = parse_single_write_qualified_target_and_op_for_dialect(sql, dialect).unwrap();
            assert_eq!((qref.schema.as_deref(), qref.table.as_str(), op), (exp_sch, exp_tbl, SqlWriteOp::Update));
            let (wire, wop) = parse_single_write_statement_target_and_op(sql).unwrap();
            assert_eq!(wop, SqlWriteOp::Update);
            for encoded in [wire, qref.to_sql_qualified(dialect)] {
                let parsed_exp = QualifiedTableRef::parse_expected(&encoded, dialect).unwrap();
                let (stmt_ref, _, probe) = validate_write_sql_qualified(dialect, sql, wop).unwrap();
                let args = WriteTxArgs {
                    sql, stmt_ref: &stmt_ref, expected_ref: &parsed_exp, scope_probe: &probe,
                    max_write_rows: 8, policy_cols: &[], auth: StewardAuthState::NotRequired, cancel_flag: None,
                };
                let resolved = verify_resolved_target_and_scope(dialect, default_sch, &args).unwrap();
                assert_eq!((resolved.schema.as_deref(), resolved.table.as_str()), (Some(exp_sch.unwrap_or(default_sch)), exp_tbl));
            }
        }

        let (stmt_ref, _, probe) = validate_write_sql_qualified(dialect, "UPDATE \"Items\" SET v = 1", SqlWriteOp::Update).unwrap();
        let wrong_case = QualifiedTableRef::parse_expected("items", dialect).unwrap();
        let mismatch = WriteTxArgs {
            sql: "UPDATE \"Items\" SET v = 1", stmt_ref: &stmt_ref, expected_ref: &wrong_case, scope_probe: &probe,
            max_write_rows: 8, policy_cols: &[], auth: StewardAuthState::NotRequired, cancel_flag: None,
        };
        assert!(matches!(verify_resolved_target_and_scope(dialect, default_sch, &mismatch), Err(GuardedWriteError::InvalidWriteSql(_))));

        assert!(parse_single_write_qualified_target_and_op_for_dialect("INSERT INTO sqlite_audit_log VALUES (1)", dialect).is_ok());
        for bad in ["\"Items\" trailing", "\"Sales\".\"Items\" trailing", "items trailing", ""] {
            assert!(QualifiedTableRef::parse_expected(bad, dialect).is_err(), "{bad} must fail closed");
        }
    }

    let sq_err = parse_single_write_qualified_target_and_op_for_dialect("INSERT INTO sqlite_audit_log VALUES (1)", SqlDialectKind::Sqlite).unwrap_err();
    assert!(matches!(sq_err, SqlAstError::InvalidWriteSql(msg) if msg.contains(&SqlObjectNameError::SystemTableNotWritable("sqlite_audit_log".into()).to_string())));

    let db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory).unwrap();
    db.execute_raw_setup("CREATE TABLE \"Items\"(id INTEGER PRIMARY KEY, v INTEGER, policy TEXT); INSERT INTO \"Items\" VALUES (1, 10, 'ALLOW');").unwrap();
    let (qref, op) = parse_single_write_qualified_target_and_op_for_dialect("UPDATE \"Items\" SET v = 20 WHERE id = 1", SqlDialectKind::Sqlite).unwrap();
    let out = db.execute_guarded_write_qualified("UPDATE \"Items\" SET v = 20 WHERE id = 1", &qref, op, 8, &["policy".into()], StewardAuthState::NotRequired, None).unwrap();
    assert_eq!((out.rows_affected, out.target_table.as_str()), (1, "\"Items\""));
    assert!(out.mutated_tables.contains(&QualifiedTableRef { schema: None, table: "Items".to_string() }));
}

#[test]
fn pg_xact_user_tables_delta_tracks_cascades_triggers_and_cross_schema_mutations() {
    use std::collections::BTreeSet;
    use crate::engine::QualifiedTableRef;
    use super::governance::summarize_pg_xact_table_deltas;

    let stmt_ref = QualifiedTableRef { schema: None, table: "orders".to_string() };
    let before = vec![("public".to_string(), "prior_table".to_string(), 5)];
    let after = vec![
        ("public".to_string(), "prior_table".to_string(), 5),
        ("public".to_string(), "orders".to_string(), 1),
        ("public".to_string(), "order_items".to_string(), 3),
        ("public".to_string(), "AuditLog".to_string(), 1),
        ("security".to_string(), "events".to_string(), 2),
    ];
    let (affected, mutated) = summarize_pg_xact_table_deltas("public", &stmt_ref, &before, &after, 1);
    assert_eq!(affected, 7, "must sum cascade + trigger row deltas across all mutated tables");
    assert_eq!(
        mutated,
        BTreeSet::from([
            QualifiedTableRef { schema: None, table: "orders".into() },
            QualifiedTableRef { schema: None, table: "order_items".into() },
            QualifiedTableRef { schema: None, table: "AuditLog".into() },
            QualifiedTableRef { schema: Some("security".into()), table: "events".into() },
        ]),
    );

    let (part_aff, part_mut) = summarize_pg_xact_table_deltas("public", &stmt_ref, &before, &before, 2);
    assert_eq!(
        (part_aff, part_mut),
        (2, BTreeSet::from([QualifiedTableRef { schema: None, table: "orders".to_string() }])),
    );
    let (zero_aff, zero_mut) = summarize_pg_xact_table_deltas("public", &stmt_ref, &before, &before, 0);
    assert_eq!((zero_aff, zero_mut.is_empty()), (0, true));
}

#[test]
fn append_view_schemas_and_lark_specialize_preserve_mixed_case_tables() {
    use crate::grammar_trie::compile_portable_lark_grammar_for_schemas;
    use crate::relational_ast::{ColumnSchema, TableSchema};
    use super::discovery::append_view_schemas;
    use super::target::SqlDialectKind;
    use portia_core::{ColumnConstraint, GrammarCartridgeSpec, Mode};

    let base = TableSchema::new("Items", vec![ColumnSchema::with_cid(0, "ID", "INTEGER", ColumnConstraint::from_pk_and_notnull(true, true))]);
    let view_rows = vec![("items".to_string(), "id".to_string(), "INTEGER".to_string(), false)];
    for dialect in [SqlDialectKind::Postgres, SqlDialectKind::MySql] {
        let mut tables = vec![base.clone()];
        append_view_schemas(&mut tables, view_rows.clone(), dialect);
        assert_eq!(tables.len(), 2, "{dialect} must retain lowercase view `items` alongside base table `Items`");
    }
    let mut sq_tables = vec![base.clone()];
    append_view_schemas(&mut sq_tables, view_rows, SqlDialectKind::Sqlite);
    assert_eq!(sq_tables.len(), 1, "SQLite view deduplication remains ASCII case-insensitive");

    let mut both = vec![base];
    append_view_schemas(&mut both, vec![("items".into(), "id".into(), "INTEGER".into(), false)], SqlDialectKind::Postgres);
    let GrammarCartridgeSpec::LarkGrammar(lark) = compile_portable_lark_grammar_for_schemas(&both, Mode::Read) else {
        panic!("expected LarkGrammar");
    };
    assert!(lark.contains("\\\"(?:Items|items)\\\"") && lark.contains("(?i:items)"), "{lark}");
    assert!(!lark.contains("(?i:Items"), "mixed-case `Items` must not be emitted unquoted: {lark}");
}

#[test]
fn short_secret_url_scrubber_strips_userinfo_without_mangling_error_prose() {
    use super::redaction::scrub_db_url_error;
    use anyhow::anyhow;

    let raw_url = "postgres://postgres:a@127.0.0.1:5432/app";
    let err = anyhow!("database connection failed on postgres://postgres:a@127.0.0.1:5432/app: invalid catalog");
    let scrubbed = scrub_db_url_error(err, raw_url).to_string();
    assert!(
        scrubbed.contains("postgres://postgres:***@127.0.0.1:5432/app"),
        "expected credential scrubbed in `{scrubbed}`"
    );
    assert!(
        scrubbed.contains("database connection failed") && scrubbed.contains("invalid catalog"),
        "1-char password must never replace every `'a'` in English prose: `{scrubbed}`"
    );
}
