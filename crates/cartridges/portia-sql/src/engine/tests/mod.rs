//! Unit tests for SQLite VDBE `EXPLAIN` authorizer provenance, shadow relational diffing, and
//! recursive/non-recursive CTE lexical scoping ().

mod provenance;

use std::collections::BTreeSet;

use portia_core::WriteConfirmState;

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
        collect_read_tables_via_sqlite_authorizer(&db, "DESCRIBE alpine_levain_campaigns;")
            .unwrap(),
        BTreeSet::from(["alpine_levain_campaigns".to_string()])
    );

    assert!(collect_read_tables_via_sqlite_authorizer(
        &db,
        "PRAGMA table_info(alpine_levain_campaigns);"
    )
    .is_err());
    assert!(collect_read_tables_via_sqlite_authorizer(&db, "PRAGMA user_version=100;").is_err());
    assert!(collect_read_tables_via_sqlite_authorizer(
        &db,
        "UPDATE alpine_levain_campaigns SET poster_altitude_m = 9999;"
    )
    .is_err());

    let update = db
        .execute_guarded_write(
            "UPDATE alpine_levain_campaigns SET poster_altitude_m = 9999",
            "alpine_levain_campaigns",
            SqlWriteOp::Update,
            WriteConfirmState::Ready,
            None,
        )
        .unwrap();
    assert_eq!(update.rows_affected, 3);
    let check = db
        .query_readonly(
            "SELECT poster_altitude_m FROM alpine_levain_campaigns WHERE campaign_id = 101",
            SqlQueryBudget::default(),
            None,
        )
        .unwrap();
    assert_eq!(check.rows, vec![vec![serde_json::json!(9999)]]);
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
        WriteConfirmState::Ready,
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
        Some(&SqlScalar::Text("x".to_string()))
    );
    assert_eq!(
        tdiff.modified_rows[0].actual_row.get("val"),
        Some(&SqlScalar::Text("z".to_string()))
    );

    // Verify `SqlScalar` canonical `-0.0 == 0.0` `Ord`-sorted snapshot equivalence:
    let f_a = SqlxMultiDbBackend::open_in_memory().unwrap();
    let f_b = SqlxMultiDbBackend::open_in_memory().unwrap();
    f_a.execute_raw_setup("CREATE TABLE metrics(id INT PRIMARY KEY, r REAL); INSERT INTO metrics VALUES (1, -0.0), (2, 3.5);")
        .unwrap();
    f_b.execute_raw_setup("CREATE TABLE metrics(id INT PRIMARY KEY, r REAL); INSERT INTO metrics VALUES (2, 3.5), (1, 0.0);")
        .unwrap();
    assert!(verify_shadow_equivalence(&f_a, &f_b).unwrap());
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

    let seq_cte_sql = "WITH c AS (SELECT id FROM actual), b AS (SELECT id FROM c) SELECT * FROM b;";
    let out = db
        .query_readonly(seq_cte_sql, SqlQueryBudget::default(), None)
        .unwrap();
    assert_eq!(out.rows, vec![vec![serde_json::json!(7)]]);
    let ast_seq = parse_read_or_probe_tables(seq_cte_sql).unwrap();
    let auth_seq = collect_read_tables_via_sqlite_authorizer(&db, seq_cte_sql).unwrap();
    assert_eq!(ast_seq, BTreeSet::from(["actual".to_string()]));
    assert_eq!(ast_seq, auth_seq);

    let self_shadow_cte = "WITH actual AS (SELECT id FROM actual) SELECT * FROM actual;";
    assert!(parse_read_or_probe_tables(self_shadow_cte)
        .unwrap_err()
        .contains("Circular non-recursive CTE reference: actual"));
    let qualified_cte = "WITH actual AS (SELECT id FROM main.actual) SELECT * FROM actual;";
    assert_eq!(
        parse_read_or_probe_tables(qualified_cte).unwrap(),
        BTreeSet::from(["actual".to_string()])
    );
    let result = db
        .query_readonly(qualified_cte, SqlQueryBudget::default(), None)
        .unwrap();
    assert_eq!(result.rows, vec![vec![serde_json::json!(7)]]);
    assert_eq!(result.referenced_tables, BTreeSet::from(["actual".into()]));

    let outer_inner_sql = "SELECT a.id FROM c a JOIN (
            WITH c AS (SELECT id FROM actual)
            SELECT id FROM c
         ) sub ON a.id != sub.id;";
    let ast_outer_inner = parse_read_or_probe_tables(outer_inner_sql).unwrap();
    let auth_outer_inner =
        collect_read_tables_via_sqlite_authorizer(&db, outer_inner_sql).unwrap();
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
    assert!(bad.is_err());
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
            WriteConfirmState::Ready,
            None,
        )
        .is_err());

    let shadow = clone_backend_to_temp(&setup).unwrap();
    assert!(shadow
        .execute_guarded_write(
            "INSERT INTO children VALUES (10, 999)",
            "children",
            SqlWriteOp::Insert,
            WriteConfirmState::Ready,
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
            WriteConfirmState::Ready,
            None,
        )
        .is_err());
}
