use std::collections::BTreeSet;

use portia_core::{GrammarCartridgeSpec, Mode};

use crate::backend::{SqlDialectKind, SqlxMultiDbBackend};
use crate::engine::{parse_read_or_probe_tables, parse_single_write_target_table};
use crate::schema_normalizer::normalize_connection_schema_ddl;

use super::{col_new, verify_lark_suite, *};

#[test]
fn real_world_views_untyped_reserved_and_hyphen_identifiers_align_across_sqlite_lark_and_ast() {
    let empty_conn = SqlxMultiDbBackend::open_in_memory().unwrap();
    let empty_schemas = inspect_all_table_schemas(&empty_conn).unwrap();
    assert!(empty_schemas.is_empty());
    let GrammarCartridgeSpec::LarkGrammar(empty_read_lark) =
        compile_portable_lark_grammar_for_schemas_for_dialect(
            &empty_schemas,
            Mode::Read,
            crate::SqlDialectKind::Sqlite,
        )
    else {
        panic!("expected open Read LarkGrammar on empty schema slice");
    };
    verify_lark_suite(
        "empty_schemas_open_read",
        empty_read_lark,
        vec!["SELECT col FROM user_tbl;".into()],
        vec!["SELECT order FROM user_tbl;".into(), "SELECT * FROM order;".into()],
    );
    let GrammarCartridgeSpec::LarkGrammar(empty_write_lark) =
        compile_portable_lark_grammar_for_schemas_for_dialect(
            &empty_schemas,
            Mode::Write,
            crate::SqlDialectKind::Sqlite,
        )
    else {
        panic!("expected open Write LarkGrammar on empty schema slice");
    };
    verify_lark_suite(
        "empty_schemas_open_write",
        empty_write_lark,
        vec!["INSERT INTO user_tbl (col) VALUES (1);".into()],
        vec!["INSERT INTO order (col) VALUES (1);".into()],
    );

    let conn = SqlxMultiDbBackend::open_in_memory().unwrap();
    conn.execute_raw_setup(
        "CREATE TABLE \"order\" (
            \"index\" INTEGER PRIMARY KEY,
            \"group\" TEXT NOT NULL,
            key TEXT NOT NULL,
            \"user\" TEXT NOT NULL,
            \"check\" INTEGER NOT NULL,
            \"select\" TEXT NOT NULL,
            \"from\" TEXT NOT NULL,
            \"table\" TEXT NOT NULL,
            \"transaction\" TEXT NOT NULL,
            \"user-id\" TEXT NOT NULL,
            \"first name\" TEXT NOT NULL
        ) WITHOUT ROWID;
        CREATE TABLE loose (x, y);
        CREATE VIEW v_order_summary AS
            SELECT \"index\", \"user-id\", \"first name\", key FROM \"order\";
        CREATE TABLE temp_drop_target (z INT);
        CREATE VIEW v_broken_legacy AS SELECT z FROM temp_drop_target;
        DROP TABLE temp_drop_target;",
    )
    .unwrap();

    let schemas = inspect_all_table_schemas(&conn).unwrap();
    let names: Vec<&str> = schemas.iter().map(|s| s.table_name.as_str()).collect();
    assert_eq!(names, vec!["loose", "order", "v_order_summary"]);
    let loose = schemas.iter().find(|s| s.table_name == "loose").unwrap();
    assert_eq!(loose.columns[0].col_type, crate::schema::CanonicalSqlType::Text);

    let view = schemas.iter().find(|s| s.table_name == "v_order_summary").unwrap();
    assert_eq!(view.relation_kind, crate::schema::RelationKind::View);
    assert_eq!(loose.relation_kind, crate::schema::RelationKind::BaseTable);
    let view_sql = "WITH unused AS (SELECT x FROM loose) SELECT \"key\" FROM v_order_summary;";
    assert_eq!(crate::collect_read_tables_via_sqlite_authorizer(&conn, view_sql).unwrap(),
        BTreeSet::from(["order".to_owned()]));
    assert_eq!(parse_read_or_probe_tables(view_sql).unwrap(), BTreeSet::from(["v_order_summary".to_owned()]));

    let view_writes = [
        r#"INSERT INTO v_order_summary ("index") VALUES (1);"#,
        r#"UPDATE v_order_summary SET "index" = 8 WHERE "index" = 1;"#,
        r#"DELETE FROM v_order_summary WHERE "index" = 1;"#,
    ];
    for sql in view_writes {
        for dialect in SqlDialectKind::ALL {
            assert!(matches!(crate::bind_sql_for_dialect(sql, dialect, Some(&schemas)),
                Err(crate::SqlBindError::ReadOnlyView(ref name)) if name == "v_order_summary"), "{sql} on {dialect}");
        }
    }
    let GrammarCartridgeSpec::LarkGrammar(write_lark) = compile_portable_lark_grammar_for_schemas_for_dialect(&schemas, Mode::Write, crate::SqlDialectKind::Sqlite)
        else { panic!("expected DML grammar for catalog with writable base tables"); };
    verify_lark_suite("view_dml", write_lark, vec!["DELETE FROM loose WHERE x IS NULL;".into()],
        view_writes.into_iter().map(String::from).collect());
    let GrammarCartridgeSpec::LarkGrammar(view_only_write_lark) =
        compile_portable_lark_grammar_for_schemas_for_dialect(
            std::slice::from_ref(view),
            Mode::Write,
            crate::SqlDialectKind::Sqlite,
        )
    else {
        panic!("expected open DML grammar excluding probed views");
    };
    verify_lark_suite(
        "view_only_catalog_still_blocks_probed_view_dml",
        view_only_write_lark,
        vec!["DELETE FROM unprobed_tbl WHERE id = 1;".into()],
        view_writes.into_iter().map(String::from).collect(),
    );

    let ddl = normalize_connection_schema_ddl(&conn).unwrap();
    assert!(ddl.contains("CREATE TABLE \"order\""), "got:\n{ddl}");
    assert!(ddl.contains("\"user-id\" TEXT NOT NULL"), "got:\n{ddl}");
    assert!(ddl.contains("\"first name\" TEXT NOT NULL"), "got:\n{ddl}");
    let replay_conn = SqlxMultiDbBackend::open_in_memory().unwrap();
    let inner_ddl = ddl
        .trim_start_matches("<schema>\n")
        .trim_end_matches("\n</schema>");
    replay_conn
        .execute_raw_setup(inner_ddl)
        .unwrap_or_else(|e| panic!("normalized DDL failed to execute in SQLite: {e}\n{inner_ddl}"));

    assert_eq!(
        parse_read_or_probe_tables("SHOW TABLES;").unwrap(),
        BTreeSet::new()
    );
    validate_completed_sql_against_schemas("SHOW TABLES;", &schemas).unwrap();
    for (sql, expected_tbl) in [
        ("DESCRIBE \"order\";", "order"),
        ("DESCRIBE v_order_summary;", "v_order_summary"),
        (
            "SELECT \"user-id\", \"first name\", \"key\", \"user\" FROM \"order\" WHERE \"group\" = 'vip' AND \"check\" > 0;",
            "order",
        ),
        (
            "SELECT \"first name\" FROM v_order_summary WHERE \"user-id\" = 'u-1';",
            "v_order_summary",
        ),
        ("SELECT x, y FROM loose;", "loose"),
    ] {
        assert_eq!(
            parse_read_or_probe_tables(sql).unwrap(),
            BTreeSet::from([expected_tbl.to_string()]),
            "failed table provenance on {sql}"
        );
        for dialect in SqlDialectKind::ALL {
            validate_completed_sql_against_schemas_for_dialect(dialect, sql, &schemas)
                .unwrap_or_else(|e| panic!("validation rejected {sql} on {dialect}: {e}"));
        }
    }
    assert!(parse_read_or_probe_tables("DESCRIBE order;").is_err());
    assert!(parse_read_or_probe_tables("PRAGMA table_info(\"order\");").is_err());
    assert!(parse_read_or_probe_tables("PRAGMA table_info(order);").is_err());
    assert!(parse_single_write_target_table("UPDATE order SET key = 'x';").is_err());
    assert_eq!(
        parse_single_write_target_table(
            "UPDATE \"order\" SET \"transaction\" = 'tx1', \"first name\" = 'Ada' WHERE \"user-id\" = 'u1';"
        )
        .unwrap(),
        "order"
    );

    let GrammarCartridgeSpec::LarkGrammar(probe_lark) =
        compile_portable_lark_grammar_for_schemas_for_dialect(&schemas, Mode::Probe, crate::SqlDialectKind::Sqlite)
    else {
        panic!("expected Probe LarkGrammar");
    };
    let GrammarCartridgeSpec::LarkGrammar(read_lark) =
        compile_portable_lark_grammar_for_schemas_for_dialect(&schemas, Mode::Read, crate::SqlDialectKind::Sqlite)
    else {
        panic!("expected Read LarkGrammar");
    };
    let t_schema = [TableSchema::new(
        "t",
        vec![
            col_new("col_a", "INTEGER", true),
            col_new("col_b", "TEXT", false),
            col_new("active", "BOOLEAN", false),
        ],
    )];
    let GrammarCartridgeSpec::LarkGrammar(t_read_lark) =
        compile_portable_lark_grammar_for_schemas_for_dialect(&t_schema, Mode::Read, crate::SqlDialectKind::Sqlite)
    else {
        panic!("expected t Read LarkGrammar");
    };
    let GrammarCartridgeSpec::LarkGrammar(t_write_lark) =
        compile_portable_lark_grammar_for_schemas_for_dialect(&t_schema, Mode::Write, crate::SqlDialectKind::Sqlite)
    else {
        panic!("expected t Write LarkGrammar");
    };

    verify_lark_suite(
        "gnarly_probe",
        probe_lark,
        vec![
            "SHOW TABLES;".into(),
            "DESCRIBE \"order\";".into(),
            "DESCRIBE v_order_summary;".into(),
            "DESCRIBE loose;".into(),
        ],
        vec![
            "DESCRIBE order;".into(),
            "DESCRIBE `order`;".into(),
            "PRAGMA table_info(\"order\");".into(),
        ],
    );

    verify_lark_suite(
        "gnarly_read",
        read_lark,
        vec![
            "SELECT \"index\", \"group\", \"key\", \"user\", \"select\", \"from\", \"table\", \"transaction\", \"user-id\", \"first name\" FROM \"order\" WHERE \"check\" >= 1;".into(),
            "SELECT \"user-id\", \"first name\" FROM v_order_summary;".into(),
            "SELECT x, y FROM loose;".into(),
        ],
        vec![
            "SELECT select FROM \"order\";".into(),
            "SELECT key FROM \"order\";".into(),
            "SELECT user FROM \"order\";".into(),
            "SELECT `index` FROM \"order\";".into(),
            "SELECT * FROM `order`;".into(),
            "SELECT * FROM order;".into(),
            "SELECT 1 FROM loose;".into(),
            "SELECT 1 AS x FROM loose;".into(),
        ],
    );

    verify_lark_suite(
        "portable_t_read",
        t_read_lark,
        vec![
            "SELECT * FROM t;".into(),
            "SELECT e.* FROM t AS e;".into(),
            "SELECT IFNULL(col_b, 'x') FROM t;".into(),
            "SELECT t.* FROM t;".into(),
            "SELECT col_a, col_b, active FROM t WHERE active = TRUE AND active IS NOT FALSE;".into(),
            "SELECT COUNT(*) FROM t WHERE active = FALSE;".into(),
            "SELECT SUM(col_a) FROM t;".into(),
            "SELECT COALESCE(col_b, 'n/a'), SUBSTRING(col_b, 1, 3) FROM t;".into(),
            "SELECT t.col_a + 1 AS next_v FROM t;".into(),
            "SELECT (t.col_a + 1) * 2 FROM t;".into(),
            "SELECT CASE WHEN active = TRUE THEN 1 ELSE 0 END FROM t;".into(),
            "SELECT CAST(col_a AS TEXT) FROM t LIMIT 10 OFFSET 2;".into(),
        ],
        vec![
            "SELECT col_b, SUM(col_a) FROM t;".into(),
            "SELECT 1 FROM t;".into(),
            "SELECT 1 AS x FROM t;".into(),
            "SELECT 1 + t.col_a AS next_v FROM t;".into(),
            "SELECT counted.* FROM t;".into(),
            "SELECT 'ok' FROM t;".into(),
            "SELECT NULL FROM t;".into(),
            "SELECT TRUE FROM t;".into(),
            "SELECT -1 FROM t;".into(),
            "SELECT (1) FROM t;".into(),
            "SELECT 1 + 2 FROM t;".into(),
            "SELECT col_a FROM t WHERE col_a == 1;".into(),
            "SELECT col_a FROM t WHERE col_b GLOB 'a*';".into(),
            "SELECT col_a FROM t WHERE col_b ISNULL;".into(),
            "SELECT col_a FROM t WHERE col_a = ?1;".into(),
            "SELECT col_a FROM t WHERE col_b = X'ABCD';".into(),
            "SELECT col_a FROM t LIMIT 5, 10;".into(),
            "VALUES (1);".into(),
            "PRAGMA table_info(t);".into(),
        ],
    );

    verify_lark_suite(
        "portable_t_write",
        t_write_lark,
        vec![
            "INSERT INTO t (col_a, col_b, active) VALUES (1, 'ok', TRUE);".into(),
            "UPDATE t SET active = FALSE WHERE col_a = 1;".into(),
            "DELETE FROM t WHERE active IS TRUE;".into(),
        ],
        vec![
            "INSERT OR IGNORE INTO t (col_a, col_b, active) VALUES (1, 'ok', TRUE);".into(),
            "REPLACE INTO t (col_a, col_b, active) VALUES (1, 'ok', TRUE);".into(),
            "UPDATE OR IGNORE t SET active = FALSE WHERE col_a = 1;".into(),
            "UPDATE `t` SET active = FALSE WHERE col_a = 1;".into(),
        ],
    );
}
