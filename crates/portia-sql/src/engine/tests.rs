use std::collections::BTreeSet;

use rusqlite::{Connection, OpenFlags};

use super::*;

#[test]
fn hardened_sqlite_authorizer_whitelist_and_savepoint_rollback_work_on_raw_connection() {
    let conn = Connection::open_in_memory().unwrap();
    configure_hardened_sqlite(&conn).unwrap();
    conn.execute_batch(
        "CREATE TABLE alpine_levain_campaigns (
            campaign_id INTEGER PRIMARY KEY,
            station_code TEXT NOT NULL,
            poster_altitude_m INTEGER NOT NULL
        );
        INSERT INTO alpine_levain_campaigns VALUES
            (101, 'CHAMONIX-04', 1800),
            (102, 'ZERMATT-09', 2100),
            (103, 'GRINDEL-02', 1200);",
    )
    .unwrap();

    assert_eq!(
        list_sqlite_user_tables(&conn).unwrap(),
        vec!["alpine_levain_campaigns".to_string()]
    );

    // Introspection pragma on the whitelist succeeds and extracts table provenance:
    let pragma_tables = collect_read_tables_via_sqlite_authorizer(
        &conn,
        "PRAGMA table_info(alpine_levain_campaigns);",
    )
    .unwrap();
    assert_eq!(
        pragma_tables,
        BTreeSet::from(["alpine_levain_campaigns".to_string()])
    );

    // Mutating / non-whitelisted pragma (`PRAGMA user_version=100`) and DML are rejected by the read authorizer:
    assert!(collect_read_tables_via_sqlite_authorizer(&conn, "PRAGMA user_version=100;").is_err());
    assert!(collect_read_tables_via_sqlite_authorizer(
        &conn,
        "UPDATE alpine_levain_campaigns SET poster_altitude_m = 9999;"
    )
    .is_err());

    // SAVEPOINT rollback restores all rows cleanly:
    conn.execute_batch("SAVEPOINT sp_write_guard;").unwrap();
    let affected = conn
        .execute(
            "UPDATE alpine_levain_campaigns SET poster_altitude_m = 9999;",
            [],
        )
        .unwrap();
    assert_eq!(affected, 3);
    rollback_and_release_savepoint(&conn, "sp_write_guard").unwrap();

    let alt_101: i64 = conn
        .query_row(
            "SELECT poster_altitude_m FROM alpine_levain_campaigns WHERE campaign_id = 101;",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(alt_101, 1800);
}

#[test]
fn composite_primary_keys_and_row_multiplicity_are_preserved_in_shadow_diff() {
    let conn = Connection::open_in_memory().unwrap();
    configure_hardened_sqlite(&conn).unwrap();
    conn.execute_batch(
        "CREATE TABLE composite_items (
            a INTEGER NOT NULL,
            b INTEGER NOT NULL,
            val TEXT NOT NULL,
            PRIMARY KEY (a, b)
        );
        INSERT INTO composite_items VALUES (1, 1, 'x'), (1, 2, 'y');",
    )
    .unwrap();

    let ref_conn = clone_connection_to_memory(&conn).unwrap();
    assert!(verify_shadow_equivalence(&conn, &ref_conn).unwrap());

    conn.execute(
        "UPDATE composite_items SET val = 'z' WHERE a = 1 AND b = 1;",
        [],
    )
    .unwrap();

    let diff = diff_shadow_databases(&conn, &ref_conn).unwrap();
    assert!(!diff.is_equivalent());
    let tdiff = diff.table_diffs.get("composite_items").unwrap();
    assert_eq!(tdiff.modified_rows.len(), 1);
    assert_eq!(tdiff.inserted_rows.len(), 0);
    assert_eq!(tdiff.deleted_rows.len(), 0);
    assert_eq!(
        tdiff.modified_rows[0].expected_row.get("val"),
        Some(&SqlValue::Text("x".to_string()))
    );
    assert_eq!(
        tdiff.modified_rows[0].actual_row.get("val"),
        Some(&SqlValue::Text("z".to_string()))
    );
}

#[test]
fn hylo_visitor_matches_sqlite_cte_forward_shadowing_and_window_trim_tuple_subqueries() {
    let conn = Connection::open_in_memory().unwrap();
    configure_hardened_sqlite(&conn).unwrap();
    conn.execute_batch(
        "CREATE TABLE actual (id INTEGER PRIMARY KEY);
         CREATE TABLE c (id INTEGER PRIMARY KEY);
         CREATE TABLE org_nodes (id INTEGER PRIMARY KEY, parent_id INTEGER);
         CREATE TABLE events_base (a INT, b INT, label TEXT);
         CREATE TABLE win_part_tbl (k INT);
         CREATE TABLE win_ord_tbl (v INT);
         CREATE TABLE trim_cfg_tbl (pad_char TEXT);
         CREATE TABLE tup_tbl_a (x INT);
         CREATE TABLE tup_tbl_b (y INT);
         CREATE TABLE limit_cfg_tbl (cap INT);
         INSERT INTO actual VALUES (7);
         INSERT INTO c VALUES (999);",
    )
    .unwrap();

    // 1. Non-recursive forward sibling CTE reference: `WITH b AS (SELECT id FROM c), c AS (SELECT id FROM actual)`
    //    resolves `c` inside `b` to sibling CTE `c` (NOT physical table `c`!) in SQLite:
    let forward_cte_sql =
        "WITH b AS (SELECT id FROM c), c AS (SELECT id FROM actual) SELECT * FROM b;";
    let val: i64 = conn.query_row(forward_cte_sql, [], |r| r.get(0)).unwrap();
    assert_eq!(val, 7);
    let ast_forward = parse_read_or_probe_tables(forward_cte_sql).unwrap();
    let auth_forward =
        collect_read_tables_via_sqlite_authorizer(&conn, forward_cte_sql).unwrap();
    assert_eq!(ast_forward, BTreeSet::from(["actual".to_string()]));
    assert_eq!(ast_forward, auth_forward);

    // 2. Outer physical table referenced before nested inner CTE of the same name enters scope:
    let outer_inner_sql = "SELECT a.id FROM c a JOIN (
            WITH c AS (SELECT id FROM actual)
            SELECT id FROM c
         ) sub ON a.id != sub.id;";
    let ast_outer_inner = parse_read_or_probe_tables(outer_inner_sql).unwrap();
    let auth_outer_inner =
        collect_read_tables_via_sqlite_authorizer(&conn, outer_inner_sql).unwrap();
    assert_eq!(
        ast_outer_inner,
        BTreeSet::from(["actual".to_string(), "c".to_string()])
    );
    assert_eq!(ast_outer_inner, auth_outer_inner);

    // 3. `WITH RECURSIVE` places `tree` into scope inside `tree`'s own body and agrees with authorizer:
    let recursive_sql = "WITH RECURSIVE tree AS (
            SELECT id, parent_id FROM org_nodes WHERE parent_id IS NULL
            UNION ALL
            SELECT n.id, n.parent_id FROM org_nodes n JOIN tree t ON n.parent_id = t.id
         )
         SELECT * FROM tree;";
    let ast_rec = parse_read_or_probe_tables(recursive_sql).unwrap();
    let auth_rec = collect_read_tables_via_sqlite_authorizer(&conn, recursive_sql).unwrap();
    assert_eq!(ast_rec, BTreeSet::from(["org_nodes".to_string()]));
    assert_eq!(ast_rec, auth_rec);

    // 4. `sqlparser::ast::Visit` walks subqueries inside `OVER (PARTITION BY ... ORDER BY ...)`,
    //    `TRIM(...)`, `Tuple`, and `LIMIT`, matching SQLite's C authorizer 100%:
    let exotic_sql = "SELECT
            ROW_NUMBER() OVER (
                PARTITION BY (SELECT max(k) FROM win_part_tbl)
                ORDER BY (SELECT min(v) FROM win_ord_tbl)
            ) AS rn,
            TRIM((SELECT pad_char FROM trim_cfg_tbl)) AS clean_label
         FROM events_base
         WHERE (a, b) = ((SELECT x FROM tup_tbl_a), (SELECT y FROM tup_tbl_b))
         LIMIT (SELECT cap FROM limit_cfg_tbl);";
    let _ = conn.prepare(exotic_sql).unwrap();
    let ast_exotic = parse_read_or_probe_tables(exotic_sql).unwrap();
    let auth_exotic = collect_read_tables_via_sqlite_authorizer(&conn, exotic_sql).unwrap();
    assert_eq!(
        ast_exotic,
        BTreeSet::from([
            "events_base".to_string(),
            "limit_cfg_tbl".to_string(),
            "trim_cfg_tbl".to_string(),
            "tup_tbl_a".to_string(),
            "tup_tbl_b".to_string(),
            "win_ord_tbl".to_string(),
            "win_part_tbl".to_string(),
        ])
    );
    assert_eq!(ast_exotic, auth_exotic);

    // 5. Reserved unquoted SQLite table inside a window subquery still fails closed:
    let bad = parse_read_or_probe_tables(
        "SELECT ROW_NUMBER() OVER (PARTITION BY (SELECT x FROM order)) FROM events_base;",
    );
    assert!(bad.is_err(), "expected unquoted reserved table inside OVER(...) to fail");
}

#[test]
fn configure_hardened_sqlite_enforces_fk_and_trusted_schema_on_rw_readonly_and_shadow() {
    let dir = std::env::temp_dir().join(format!("portia_policy_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let db_path = dir.join("fk_policy.sqlite");
    let _ = std::fs::remove_file(&db_path);

    {
        let setup = Connection::open(&db_path).unwrap();
        configure_hardened_sqlite(&setup).unwrap();
        setup
            .execute_batch(
                "CREATE TABLE parents (id INTEGER PRIMARY KEY);
                 CREATE TABLE children (
                     id INTEGER PRIMARY KEY,
                     parent_id INTEGER NOT NULL REFERENCES parents(id)
                 );
                 INSERT INTO parents VALUES (1);",
            )
            .unwrap();
        let fk_err = setup.execute("INSERT INTO children VALUES (10, 999);", []);
        assert!(fk_err.is_err(), "RW hardened connection must enforce FK");

        let shadow = clone_connection_to_memory(&setup).unwrap();
        let shadow_fk_err = shadow.execute("INSERT INTO children VALUES (10, 999);", []);
        assert!(shadow_fk_err.is_err(), "shadow clone must enforce identical FK policy");
    }

    let ro_conn =
        Connection::open_with_flags(&db_path, OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
    configure_hardened_sqlite(&ro_conn).unwrap();
    let fk_enabled: i64 = ro_conn
        .query_row("PRAGMA foreign_keys;", [], |r| r.get(0))
        .unwrap();
    let trusted_schema: i64 = ro_conn
        .query_row("PRAGMA trusted_schema;", [], |r| r.get(0))
        .unwrap();
    let query_only: i64 = ro_conn
        .query_row("PRAGMA query_only;", [], |r| r.get(0))
        .unwrap();
    assert_eq!(fk_enabled, 1);
    assert_eq!(trusted_schema, 0);
    assert_eq!(query_only, 1);

    let _ = std::fs::remove_file(&db_path);
    let _ = std::fs::remove_dir(&dir);
}

#[test]
fn normalized_probe_commands_parse_and_extract_table_provenance_cleanly() {
    assert_eq!(
        parse_normalized_probe_command("SHOW TABLES;").unwrap(),
        Some(NormalizedProbeCommand::ShowTables)
    );
    assert_eq!(
        parse_normalized_probe_command("  -- catalog\n  show   tables  ").unwrap(),
        Some(NormalizedProbeCommand::ShowTables)
    );
    assert_eq!(parse_read_or_probe_tables("SHOW TABLES;").unwrap(), BTreeSet::new());

    for (sql, expected_ident, expected_lower) in [
        ("DESCRIBE bgp_incidents;", "bgp_incidents", "bgp_incidents"),
        ("describe \"order\";", "order", "order"),
        ("DESCRIBE `Accounts_Ledger_2`;", "Accounts_Ledger_2", "accounts_ledger_2"),
        ("DESCRIBE [v_order_summary];", "v_order_summary", "v_order_summary"),
        ("/* c */ DESCRIBE \"a;b\";", "a;b", "a;b"),
        ("DESCRIBE \"a\"\"b\";", "a\"b", "a\"b"),
        ("DESCRIBE 'loose';", "loose", "loose"),
    ] {
        assert_eq!(
            parse_normalized_probe_command(sql).unwrap(),
            Some(NormalizedProbeCommand::DescribeTable(expected_ident.to_string())),
            "unexpected command for {sql}"
        );
        assert_eq!(
            parse_read_or_probe_tables(sql).unwrap(),
            BTreeSet::from([expected_lower.to_string()]),
            "unexpected table set for {sql}"
        );
    }

    // Non-probe SQL returns `Ok(None)`:
    assert_eq!(parse_normalized_probe_command("SELECT * FROM show_logs;").unwrap(), None);
    assert_eq!(parse_normalized_probe_command("PRAGMA table_info(bgp_incidents);").unwrap(), None);

    // Malformed SHOW/DESCRIBE, interior semicolons, and unquoted reserved keywords fail closed:
    for bad in [
        "SHOW;",
        "SHOW COLUMNS;",
        "SHOW TABLES EXTRA;",
        "SHOW TABLES; DROP TABLE x;",
        "DESCRIBE;",
        "DESCRIBE order;",
        "DESCRIBE group;",
        "DESCRIBE a b;",
        "DESCRIBE a; DESCRIBE b;",
    ] {
        assert!(parse_normalized_probe_command(bad).is_err(), "accepted bad probe `{bad}`");
        assert!(parse_read_or_probe_tables(bad).is_err(), "parse_read_or_probe_tables accepted `{bad}`");
    }
}

#[test]
fn pass4_unused_ctes_ast_pragma_whitelist_and_schema_qualified_write_targets() {
    let conn = Connection::open_in_memory().unwrap();
    configure_hardened_sqlite(&conn).unwrap();
    conn.execute_batch(
        "CREATE TABLE actual (id INTEGER PRIMARY KEY);
         CREATE TABLE protected (id INTEGER PRIMARY KEY);
         INSERT INTO actual VALUES (1);
         INSERT INTO protected VALUES (9);",
    )
    .unwrap();

    // #11: Unused CTEs do NOT count as observed/referenced tables, matching SQLite's bytecode authorizer,
    // while lexical CTE definition-site scopes, schema-qualified base tables, and reserved words hold:
    let unused_sql = "WITH unused AS (SELECT id FROM protected) SELECT id FROM actual;";
    let ast_unused = parse_read_or_probe_tables(unused_sql).unwrap();
    let auth_unused = collect_read_tables_via_sqlite_authorizer(&conn, unused_sql).unwrap();
    assert_eq!(ast_unused, BTreeSet::from(["actual".to_string()]));
    assert_eq!(ast_unused, auth_unused);

    let lexical_sql = "WITH helper AS (SELECT id FROM protected) SELECT * FROM (WITH protected AS (SELECT 1 AS id) SELECT * FROM helper);";
    assert_eq!(
        parse_read_or_probe_tables(lexical_sql).unwrap(),
        BTreeSet::from(["protected".to_string()])
    );
    assert_eq!(
        parse_read_or_probe_tables("WITH actual AS (SELECT 1 AS id) SELECT * FROM main.actual;").unwrap(),
        BTreeSet::from(["actual".to_string()])
    );
    assert!(
        parse_read_or_probe_tables("WITH unused AS (SELECT * FROM order) SELECT 1;").is_err(),
        "unquoted reserved word inside unused CTE must still fail closed"
    );

    // #3: AST-only PRAGMA in `parse_read_or_probe_tables` rejects comment-smuggled mutators & `is_eq`:
    assert_eq!(
        parse_read_or_probe_tables("/* c */ PRAGMA main.table_xinfo(actual);").unwrap(),
        BTreeSet::from(["actual".to_string()])
    );
    for bad_pragma in [
        "PRAGMA ignore_check_constraints(ON) /* table_info */",
        "/* c */ PRAGMA ignore_check_constraints = ON;",
        "/* c */ PRAGMA foreign_keys = OFF;",
        "PRAGMA table_info = actual;",
        "PRAGMA table_list;",
        "PRAGMA user_version;",
    ] {
        let err = parse_read_or_probe_tables(bad_pragma).unwrap_err();
        assert!(err.contains("SQLReadAuthorizerDenied"), "{bad_pragma}: {err}");
    }

    // #2: Schema-qualified DML target preservation & multi-target DELETE rejection:
    assert_eq!(
        parse_single_write_statement_target_and_op(
            "UPDATE other.accounts SET value = 'changed' WHERE id = 1;"
        )
        .unwrap(),
        ("other.accounts".to_string(), SqlWriteOp::Update)
    );
    assert!(parse_single_write_statement_target_and_op("INSERT INTO a.b.c VALUES (1);").is_err());
    assert!(parse_single_write_statement_target_and_op("DELETE FROM actual, protected;").is_err());
}
