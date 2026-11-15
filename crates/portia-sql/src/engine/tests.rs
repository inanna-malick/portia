use std::collections::BTreeSet;

use portia_core::StewardAuthState;

use crate::backend::{DbAccessMode, DbTarget, SqlQueryBudget, SqlxMultiDbBackend};

use super::*;

#[test]
fn vdbe_authorizer_probe_commands_and_raw_pragma_rejection_work_on_backend() {
    let db = SqlxMultiDbBackend::open_in_memory().unwrap();
    db.execute_raw_setup(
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
        list_sqlite_user_tables(&db).unwrap(),
        vec!["alpine_levain_campaigns".to_string()]
    );

    assert_eq!(
        collect_read_tables_via_sqlite_authorizer(&db, "SHOW TABLES;").unwrap(),
        BTreeSet::new()
    );
    assert_eq!(
        collect_read_tables_via_sqlite_authorizer(&db, "DESCRIBE alpine_levain_campaigns;").unwrap(),
        BTreeSet::from(["alpine_levain_campaigns".to_string()])
    );

    // Raw PRAGMAs (introspection or mutating) and DML are rejected outright:
    assert!(collect_read_tables_via_sqlite_authorizer(&db, "PRAGMA table_info(alpine_levain_campaigns);").is_err());
    assert!(collect_read_tables_via_sqlite_authorizer(&db, "PRAGMA user_version=100;").is_err());
    assert!(collect_read_tables_via_sqlite_authorizer(
        &db,
        "UPDATE alpine_levain_campaigns SET poster_altitude_m = 9999;"
    )
    .is_err());

    // Guarded write cap rolls back cleanly when exceeded:
    assert!(db
        .execute_guarded_write(
            "UPDATE alpine_levain_campaigns SET poster_altitude_m = 9999",
            "alpine_levain_campaigns",
            SqlWriteOp::Update,
            1,
            &[],
            StewardAuthState::NotRequired,
            None,
        )
        .is_err());
    let check = db
        .query_readonly(
            "SELECT poster_altitude_m FROM alpine_levain_campaigns WHERE campaign_id = 101",
            SqlQueryBudget::default(),
            None,
        )
        .unwrap();
    assert_eq!(check.rows, vec![vec![serde_json::json!(1800)]]);
}

#[test]
fn composite_primary_keys_and_row_multiplicity_are_preserved_in_shadow_diff() {
    let db = SqlxMultiDbBackend::open_in_memory().unwrap();
    db.execute_raw_setup(
        "CREATE TABLE composite_items (
            a INTEGER NOT NULL,
            b INTEGER NOT NULL,
            val TEXT NOT NULL,
            PRIMARY KEY (a, b)
        );
        INSERT INTO composite_items VALUES (1, 1, 'x'), (1, 2, 'y');",
    )
    .unwrap();

    let ref_db = clone_backend_to_temp(&db).unwrap();
    assert!(verify_shadow_equivalence(&db, &ref_db).unwrap());

    db.execute_guarded_write(
        "UPDATE composite_items SET val = 'z' WHERE a = 1 AND b = 1",
        "composite_items",
        SqlWriteOp::Update,
        5,
        &[],
        StewardAuthState::NotRequired,
        None,
    )
    .unwrap();

    let diff = diff_shadow_databases(&db, &ref_db).unwrap();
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
    let db = SqlxMultiDbBackend::open_in_memory().unwrap();
    db.execute_raw_setup(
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

    let seq_cte_sql =
        "WITH c AS (SELECT id FROM actual), b AS (SELECT id FROM c) SELECT * FROM b;";
    let out = db.query_readonly(seq_cte_sql, SqlQueryBudget::default(), None).unwrap();
    assert_eq!(out.rows, vec![vec![serde_json::json!(7)]]);
    let ast_seq = parse_read_or_probe_tables(seq_cte_sql).unwrap();
    let auth_seq = collect_read_tables_via_sqlite_authorizer(&db, seq_cte_sql).unwrap();
    assert_eq!(ast_seq, BTreeSet::from(["actual".to_string()]));
    assert_eq!(ast_seq, auth_seq);

    // Non-recursive `WITH actual AS (SELECT id FROM actual)` resolves `actual` inside `cte_0`
    // against physical base table `actual` (matching PostgreSQL/MySQL/ANSI lexical scope):
    let self_shadow_cte = "WITH actual AS (SELECT id FROM actual) SELECT * FROM actual;";
    assert_eq!(
        parse_read_or_probe_tables(self_shadow_cte).unwrap(),
        BTreeSet::from(["actual".to_string()])
    );

    let outer_inner_sql = "SELECT a.id FROM c a JOIN (
            WITH c AS (SELECT id FROM actual)
            SELECT id FROM c
         ) sub ON a.id != sub.id;";
    let ast_outer_inner = parse_read_or_probe_tables(outer_inner_sql).unwrap();
    let auth_outer_inner = collect_read_tables_via_sqlite_authorizer(&db, outer_inner_sql).unwrap();
    assert_eq!(
        ast_outer_inner,
        BTreeSet::from(["actual".to_string(), "c".to_string()])
    );
    assert_eq!(ast_outer_inner, auth_outer_inner);

    let recursive_sql = "WITH RECURSIVE tree AS (
            SELECT id, parent_id FROM org_nodes WHERE parent_id IS NULL
            UNION ALL
            SELECT n.id, n.parent_id FROM org_nodes n JOIN tree t ON n.parent_id = t.id
         )
         SELECT * FROM tree;";
    let ast_rec = parse_read_or_probe_tables(recursive_sql).unwrap();
    let auth_rec = collect_read_tables_via_sqlite_authorizer(&db, recursive_sql).unwrap();
    assert_eq!(ast_rec, BTreeSet::from(["org_nodes".to_string()]));
    assert_eq!(ast_rec, auth_rec);

    let exotic_sql = "SELECT
            ROW_NUMBER() OVER (
                PARTITION BY (SELECT max(k) FROM win_part_tbl)
                ORDER BY (SELECT min(v) FROM win_ord_tbl)
            ) AS rn,
            TRIM((SELECT pad_char FROM trim_cfg_tbl)) AS clean_label
         FROM events_base
         WHERE (a, b) = ((SELECT x FROM tup_tbl_a), (SELECT y FROM tup_tbl_b))
         LIMIT (SELECT cap FROM limit_cfg_tbl);";
    let ast_exotic = parse_read_or_probe_tables(exotic_sql).unwrap();
    let auth_exotic = collect_read_tables_via_sqlite_authorizer(&db, exotic_sql).unwrap();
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

    let bad = parse_read_or_probe_tables(
        "SELECT ROW_NUMBER() OVER (PARTITION BY (SELECT x FROM order)) FROM events_base;",
    );
    assert!(bad.is_err(), "expected unquoted reserved table inside OVER(...) to fail");
}

#[test]
fn sqlx_backend_enforces_fk_and_read_only_across_live_shadow_and_session_handles() {
    let td = tempfile::tempdir().unwrap();
    let db_path = td.path().join("fk_policy.sqlite");
    let setup = SqlxMultiDbBackend::open(DbTarget::SqliteFile(db_path.clone())).unwrap();
    setup
        .execute_raw_setup(
            "CREATE TABLE parents (id INTEGER PRIMARY KEY);
             CREATE TABLE children (
                 id INTEGER PRIMARY KEY,
                 parent_id INTEGER NOT NULL REFERENCES parents(id)
             );
             INSERT INTO parents VALUES (1);",
        )
        .unwrap();
    assert!(setup
        .execute_guarded_write(
            "INSERT INTO children VALUES (10, 999)",
            "children",
            SqlWriteOp::Insert,
            5,
            &[],
            StewardAuthState::NotRequired,
            None,
        )
        .is_err());

    let shadow = clone_backend_to_temp(&setup).unwrap();
    assert!(shadow
        .execute_guarded_write(
            "INSERT INTO children VALUES (10, 999)",
            "children",
            SqlWriteOp::Insert,
            5,
            &[],
            StewardAuthState::NotRequired,
            None,
        )
        .is_err());

    let ro = SqlxMultiDbBackend::open_session(
        db_path.to_str().unwrap(),
        false,
        DbAccessMode::ReadOnly,
    )
    .unwrap();
    assert!(ro.is_read_only());
    assert!(ro
        .execute_guarded_write(
            "INSERT INTO parents VALUES (2)",
            "parents",
            SqlWriteOp::Insert,
            5,
            &[],
            StewardAuthState::NotRequired,
            None,
        )
        .is_err());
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

    assert_eq!(parse_normalized_probe_command("SELECT * FROM show_logs;").unwrap(), None);
    assert_eq!(parse_normalized_probe_command("PRAGMA table_info(bgp_incidents);").unwrap(), None);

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
fn unused_ctes_complete_pragma_purge_and_schema_qualified_write_targets() {
    let db = SqlxMultiDbBackend::open_in_memory().unwrap();
    db.execute_raw_setup(
        "CREATE TABLE actual (id INTEGER PRIMARY KEY);
         CREATE TABLE protected (id INTEGER PRIMARY KEY);
         INSERT INTO actual VALUES (1);
         INSERT INTO protected VALUES (9);",
    )
    .unwrap();

    let unused_sql = "WITH unused AS (SELECT id FROM protected) SELECT id FROM actual;";
    let ast_unused = parse_read_or_probe_tables(unused_sql).unwrap();
    let auth_unused = collect_read_tables_via_sqlite_authorizer(&db, unused_sql).unwrap();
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
    assert!(parse_read_or_probe_tables("WITH unused AS (SELECT * FROM order) SELECT 1;").is_err());

    for raw_pragma in [
        "PRAGMA table_info(actual);",
        "/* c */ PRAGMA main.table_xinfo(actual);",
        "PRAGMA ignore_check_constraints(ON) /* table_info */",
        "/* c */ PRAGMA ignore_check_constraints = ON;",
        "/* c */ PRAGMA foreign_keys = OFF;",
        "PRAGMA table_info = actual;",
        "PRAGMA table_list;",
        "PRAGMA user_version;",
    ] {
        let err = parse_read_or_probe_tables(raw_pragma).unwrap_err();
        assert!(err.contains("SQLReadAuthorizerDenied"), "{raw_pragma}: {err}");
    }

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

#[test]
fn wave6_dialect_provenance_non_recursive_cte_attribution_and_shadow_truncation() {
    use crate::backend::{SqlDialectKind, SqlQueryBudget};
    use crate::engine::{
        dump_all_tables, parse_normalized_probe_command_for_dialect,
        parse_read_or_probe_tables_for_dialect,
    };

    // 1. Mixed-case `"Items"` vs `items` preserved on Postgres & MySQL, folded on SQLite:
    assert_eq!(
        parse_normalized_probe_command_for_dialect("DESCRIBE \"Items\";", SqlDialectKind::Postgres)
            .unwrap(),
        Some(NormalizedProbeCommand::DescribeTable("Items".to_string()))
    );
    assert_eq!(
        parse_normalized_probe_command_for_dialect("DESCRIBE Items;", SqlDialectKind::Postgres)
            .unwrap(),
        Some(NormalizedProbeCommand::DescribeTable("items".to_string()))
    );
    assert_eq!(
        parse_normalized_probe_command_for_dialect("DESCRIBE Items;", SqlDialectKind::MySql)
            .unwrap(),
        Some(NormalizedProbeCommand::DescribeTable("Items".to_string()))
    );
    assert_eq!(
        parse_read_or_probe_tables_for_dialect(
            "SELECT * FROM \"Items\" JOIN items ON \"Items\".id = items.id;",
            SqlDialectKind::Postgres,
        )
        .unwrap(),
        BTreeSet::from(["Items".to_string(), "items".to_string()])
    );

    // 2. Non-recursive `WITH` lexical scope (`outer_ctes ∪ {cte_0 .. cte_{i-1}}`):
    //    `WITH orders AS (SELECT id FROM orders)` attributes physical base table `orders`, and
    //    `WITH c1 AS (SELECT id FROM c2), c2 AS (SELECT id FROM orders)` attributes `{"c2", "orders"}`:
    for dialect in SqlDialectKind::ALL {
        assert_eq!(
            parse_read_or_probe_tables_for_dialect(
                "WITH orders AS (SELECT id FROM orders) SELECT * FROM orders;",
                dialect,
            )
            .unwrap(),
            BTreeSet::from(["orders".to_string()]),
            "non-recursive CTE shadowing base table must still attribute physical `orders` on {dialect}"
        );
        let expected_fwd = match dialect {
            SqlDialectKind::Sqlite => BTreeSet::from(["orders".to_string()]),
            SqlDialectKind::Postgres | SqlDialectKind::MySql => {
                BTreeSet::from(["c2".to_string(), "orders".to_string()])
            }
        };
        assert_eq!(
            parse_read_or_probe_tables_for_dialect(
                "WITH c1 AS (SELECT id FROM c2), c2 AS (SELECT id FROM orders) SELECT * FROM c1 JOIN c2 ON c1.id != c2.id;",
                dialect,
            )
            .unwrap(),
            expected_fwd,
        );
    }
    let db = SqlxMultiDbBackend::open_in_memory().unwrap();
    db.execute_raw_setup(
        "CREATE TABLE orders (id INTEGER PRIMARY KEY);
         CREATE TABLE c2 (id INTEGER PRIMARY KEY);
         INSERT INTO orders VALUES (1), (2), (3);
         INSERT INTO c2 VALUES (10);",
    )
    .unwrap();
    assert_eq!(
        collect_read_tables_via_sqlite_authorizer(
            &db,
            "WITH c2 AS (SELECT id FROM orders), c1 AS (SELECT id FROM c2) SELECT * FROM c1 JOIN c2 ON c1.id = c2.id;"
        )
        .unwrap(),
        BTreeSet::from(["orders".to_string()])
    );
    assert_eq!(
        db.query_readonly(
            "WITH c2 AS (SELECT id FROM orders), c1 AS (SELECT id FROM c2) SELECT * FROM c1 JOIN c2 ON c1.id = c2.id;",
            SqlQueryBudget::default(),
            None,
        )
        .unwrap()
        .referenced_tables,
        BTreeSet::from(["orders".to_string()])
    );

    // 3. `dump_all_tables` succeeds cleanly on intact tables:
    let snap = dump_all_tables(&db).unwrap();
    assert_eq!(snap["orders"].len(), 3);
}
