use std::collections::BTreeSet;

use crate::backend::{SqlDialectKind, SqlQueryBudget, SqlxMultiDbBackend};
use crate::bound_sql::{bind_sql_for_dialect, BoundSqlStatement};
use crate::engine::{
    collect_read_tables_via_sqlite_authorizer, dump_all_tables,
    parse_normalized_probe_command_typed_for_dialect, parse_read_or_probe_tables,
    parse_single_write_target_table, NormalizedProbeCommand,
};

fn read_or_probe_for_dialect(
    sql: &str,
    dialect: SqlDialectKind,
) -> Result<BTreeSet<String>, String> {
    match bind_sql_for_dialect(sql, dialect, None) {
        Ok(BoundSqlStatement::Probe(NormalizedProbeCommand::ShowTables { .. })) => Ok(BTreeSet::new()),
        Ok(BoundSqlStatement::Probe(NormalizedProbeCommand::DescribeTables(tbls))) => Ok(tbls
            .into_iter()
            .map(|tbl| match dialect {
                SqlDialectKind::Sqlite => tbl.to_lowercase(),
                SqlDialectKind::Postgres | SqlDialectKind::MySql => tbl,
            })
            .collect()),
        Ok(BoundSqlStatement::Read(q)) => Ok(q.referenced_table_strings(dialect)),
        Ok(BoundSqlStatement::Write(w)) => Err(format!("unexpected write {}", w.op)),
        Err(e) => Err(e.into_read_or_probe_ast_error().to_string()),
    }
}

#[test]
fn normalized_probe_commands_parse_and_extract_table_provenance_cleanly() {
    assert_eq!(
        parse_normalized_probe_command_typed_for_dialect("SHOW TABLES;", SqlDialectKind::Sqlite)
            .unwrap(),
        Some(NormalizedProbeCommand::ShowTables { like_pattern: None, limit: None, offset: None })
    );
    assert_eq!(
        parse_normalized_probe_command_typed_for_dialect(
            "  -- catalog\n  show   tables  ",
            SqlDialectKind::Sqlite
        )
        .unwrap(),
        Some(NormalizedProbeCommand::ShowTables { like_pattern: None, limit: None, offset: None })
    );
    assert_eq!(
        parse_read_or_probe_tables("SHOW TABLES;").unwrap(),
        BTreeSet::new()
    );

    for (sql, expected_ident, expected_lower) in [
        ("DESCRIBE bgp_incidents;", "bgp_incidents", "bgp_incidents"),
        ("describe \"order\";", "order", "order"),
        (
            "DESCRIBE `Accounts_Ledger_2`;",
            "Accounts_Ledger_2",
            "accounts_ledger_2",
        ),
        (
            "DESCRIBE [v_order_summary];",
            "v_order_summary",
            "v_order_summary",
        ),
        ("/* c */ DESCRIBE \"a;b\";", "a;b", "a;b"),
        ("DESCRIBE \"a\"\"b\";", "a\"b", "a\"b"),
        ("DESCRIBE 'loose';", "loose", "loose"),
    ] {
        assert_eq!(
            parse_normalized_probe_command_typed_for_dialect(sql, SqlDialectKind::Sqlite).unwrap(),
            Some(NormalizedProbeCommand::DescribeTables(vec![
                expected_ident.to_string()
            ])),
            "unexpected command for {sql}"
        );
        assert_eq!(
            parse_read_or_probe_tables(sql).unwrap(),
            BTreeSet::from([expected_lower.to_string()]),
            "unexpected table set for {sql}"
        );
    }

    assert_eq!(
        parse_normalized_probe_command_typed_for_dialect(
            "SELECT * FROM show_logs;",
            SqlDialectKind::Sqlite
        )
        .unwrap(),
        None
    );
    assert_eq!(
        parse_normalized_probe_command_typed_for_dialect(
            "PRAGMA table_info(bgp_incidents);",
            SqlDialectKind::Sqlite
        )
        .unwrap(),
        None
    );

    assert_eq!(parse_normalized_probe_command_typed_for_dialect(
        "DESCRIBE a; DESCRIBE b; describe \"A\", c;", SqlDialectKind::Sqlite).unwrap(),
        Some(NormalizedProbeCommand::DescribeTables(vec!["a".into(), "b".into(), "c".into()])));
    for bad in [
        "SHOW;",
        "SHOW COLUMNS;",
        "SHOW TABLES EXTRA;",
        "SHOW TABLES; DROP TABLE x;",
        "DESCRIBE;",
        "DESCRIBE order;",
        "DESCRIBE group;",
        "DESCRIBE a b;",
        "DESCRIBE a; DROP TABLE x;",
        "DESCRIBE a; SELECT 1;",
        "SHOW TABLES; DESCRIBE a;",
        "DESCRIBE a; SHOW TABLES;",
        "DESCRIBE a;; DESCRIBE b;",
        "DESCRIBE a; DESCRIBE order;",
        "DESCRIBE a, b; DESCRIBE c, d, a;",
    ] {
        assert!(
            parse_normalized_probe_command_typed_for_dialect(bad, SqlDialectKind::Sqlite).is_err(),
            "accepted bad probe `{bad}`"
        );
        assert!(
            parse_read_or_probe_tables(bad).is_err(),
            "parse_read_or_probe_tables accepted `{bad}`"
        );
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
        parse_read_or_probe_tables("WITH actual AS (SELECT 1 AS id) SELECT * FROM main.actual;")
            .unwrap(),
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
        assert!(
            err.contains("SQLReadAuthorizerDenied"),
            "{raw_pragma}: {err}"
        );
    }

    assert_eq!(
        parse_single_write_target_table(
            "UPDATE other.accounts SET value = 'changed' WHERE id = 1;"
        )
        .unwrap(),
        "other.accounts".to_string()
    );
    assert!(parse_single_write_target_table("INSERT INTO a.b.c VALUES (1);").is_err());
    assert!(parse_single_write_target_table("DELETE FROM actual, protected;").is_err());
}

#[test]
fn dialect_provenance_non_recursive_cte_attribution_and_shadow_truncation() {
    assert_eq!(
        parse_normalized_probe_command_typed_for_dialect(
            "DESCRIBE \"Items\";",
            SqlDialectKind::Postgres
        )
        .unwrap(),
        Some(NormalizedProbeCommand::DescribeTables(vec![
            "Items".to_string()
        ]))
    );
    assert_eq!(
        parse_normalized_probe_command_typed_for_dialect(
            "DESCRIBE Items;",
            SqlDialectKind::Postgres
        )
        .unwrap(),
        Some(NormalizedProbeCommand::DescribeTables(vec![
            "items".to_string()
        ]))
    );
    assert_eq!(
        parse_normalized_probe_command_typed_for_dialect("DESCRIBE Items;", SqlDialectKind::MySql)
            .unwrap(),
        Some(NormalizedProbeCommand::DescribeTables(vec![
            "Items".to_string()
        ]))
    );
    assert_eq!(
        parse_normalized_probe_command_typed_for_dialect(
            "DESCRIBE orders, \"OrderItems\";",
            SqlDialectKind::Postgres
        )
        .unwrap(),
        Some(NormalizedProbeCommand::DescribeTables(vec![
            "orders".to_string(),
            "OrderItems".to_string()
        ]))
    );
    assert_eq!(
        read_or_probe_for_dialect(
            "SELECT * FROM \"Items\" JOIN items ON \"Items\".id = items.id;",
            SqlDialectKind::Postgres,
        )
        .unwrap(),
        BTreeSet::from(["Items".to_string(), "items".to_string()])
    );

    for dialect in SqlDialectKind::ALL {
        let unqualified = "WITH orders AS (SELECT id FROM orders) SELECT * FROM orders;";
        let physical_read = match dialect {
            SqlDialectKind::Sqlite => {
                assert!(read_or_probe_for_dialect(unqualified, dialect)
                    .unwrap_err()
                    .contains("Circular non-recursive CTE reference: orders"));
                "WITH orders AS (SELECT id FROM main.orders) SELECT * FROM orders;"
            }
            SqlDialectKind::Postgres | SqlDialectKind::MySql => unqualified,
        };
        assert_eq!(
            read_or_probe_for_dialect(physical_read, dialect).unwrap(),
            BTreeSet::from(["orders".to_string()]),
        );
        let expected_fwd = match dialect {
            SqlDialectKind::Sqlite => BTreeSet::from(["orders".to_string()]),
            SqlDialectKind::Postgres | SqlDialectKind::MySql => {
                BTreeSet::from(["c2".to_string(), "orders".to_string()])
            }
        };
        assert_eq!(
            read_or_probe_for_dialect(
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

    let snap = dump_all_tables(&db).unwrap();
    assert_eq!(snap["orders"].len(), 3);
}

#[test]
fn wire_rows_bind_composite_keys_counts_and_counterfactual_missing_rows() {
    use crate::{inspect_row_provenance, CandidateObservation, SqlxMultiDbBackend};
    use portia_sql_types::SqlScalar::{Int, Text};
    let db = SqlxMultiDbBackend::open_in_memory().unwrap();
    db.execute_raw_setup(
        "CREATE TABLE pairs (a INTEGER, b INTEGER, label TEXT NOT NULL, PRIMARY KEY (a, b));
         INSERT INTO pairs VALUES (1, 2, 'left'), (1, 3, 'right');",
    )
    .unwrap();
    let schema = db.discover_schemas_metadata().unwrap().remove(0);
    let keys = vec![vec![Int(1), Int(2)], vec![Int(1), Int(3)]];
    let report = inspect_row_provenance(
        &db,
        &schema,
        "SELECT p.label FROM pairs AS p ORDER BY p.b",
        &[vec![Text("left".into())]],
        &keys,
        &["label".into()],
    )
    .unwrap();
    assert_eq!(report.surfaced.len(), 1);
    assert_eq!(
        report.surfaced[&keys[0]],
        CandidateObservation::Distinguished
    );
    let report = inspect_row_provenance(
        &db,
        &schema,
        "SELECT COUNT(*) FROM pairs",
        &[vec![Int(2)]],
        &keys,
        &[],
    )
    .unwrap();
    assert!(report.multiplicity_counted);
    let missing = vec![vec![Int(1), Int(5)]];
    for (sql, witnessed) in [
        (
            "WITH c AS (SELECT * FROM pairs) SELECT label FROM c WHERE a=1 AND b=5",
            true,
        ),
        ("SELECT * FROM pairs WHERE b=9", false),
        ("SELECT * FROM pairs WHERE 1=0", false),
    ] {
        let report = inspect_row_provenance(&db, &schema, sql, &[], &missing, &[]).unwrap();
        assert_eq!(
            report.missing_key_witnesses.contains(&missing[0]),
            witnessed
        );
    }
    assert!(db
        .query_readonly("SELECT * FROM pairs WHERE b=5", Default::default(), None)
        .unwrap()
        .rows
        .is_empty());
}

#[test]
fn cte_alias_projection_preserves_grounding_and_sql_ties() {
    use crate::{inspect_row_provenance_with_handles, reference_order_ranks, CandidateObservation};
    use portia_sql_types::SqlScalar::{Int, Text};
    let db = crate::SqlxMultiDbBackend::open_in_memory().unwrap();
    db.execute_raw_setup(
        "CREATE TABLE t(a INTEGER PRIMARY KEY, crew TEXT, label TEXT);
        INSERT INTO t VALUES(1,'east','same'), (2,'west','same'), (3,'west','other');",
    )
    .unwrap();
    let schema = db.discover_schemas_metadata().unwrap().remove(0);
    let keys = vec![vec![Int(1)], vec![Int(2)]];
    let report = inspect_row_provenance_with_handles(&db,&schema,
        "WITH items AS (SELECT * FROM t WHERE label='same') SELECT k FROM (SELECT crew AS k FROM items) ORDER BY k",
        &[vec![Text("east".into())],vec![Text("west".into())]], &keys, &["crew".into()], &["label".into()]).unwrap();
    assert_eq!(
        report.projected_columns,
        std::collections::BTreeSet::from(["crew".into()])
    );
    assert!(keys
        .iter()
        .all(|k| report.surfaced.get(k) == Some(&CandidateObservation::Distinguished)));
    let constant = inspect_row_provenance_with_handles(
        &db,
        &schema,
        "SELECT 1 FROM t WHERE label='same'",
        &[vec![Int(1)], vec![Int(1)]],
        &keys,
        &["crew".into()],
        &["label".into()],
    )
    .unwrap();
    assert!(constant.surfaced.is_empty() && !constant.multiplicity_counted);
    let grouped = inspect_row_provenance_with_handles(
        &db,
        &schema,
        "SELECT label, COUNT(*) AS total FROM t WHERE label='same' GROUP BY label",
        &[vec![Text("same".into()), Int(2)]],
        &keys,
        &[],
        &["label".into()],
    )
    .unwrap();
    assert!(grouped.multiplicity_counted);
    assert_eq!(
        reference_order_ranks(&db, "SELECT *, 1 FROM t ORDER BY 2 DESC").unwrap(),
        [1, 1, 2]
    );
    assert_eq!(
        reference_order_ranks(&db, "SELECT a, crew AS c FROM t ORDER BY c DESC").unwrap(),
        [1, 1, 2]
    );
}

#[test]
fn same_table_join_preserves_distinguished_physical_keys() {
    use crate::{inspect_row_provenance_with_handles, CandidateObservation};
    use portia_sql_types::SqlScalar::Int;
    let db = SqlxMultiDbBackend::open_in_memory().unwrap();
    db.execute_raw_setup("CREATE TABLE t(id INTEGER PRIMARY KEY); INSERT INTO t VALUES(1),(2),(3)")
        .unwrap();
    let schema = db.discover_table_schema("t").unwrap();
    let keys = vec![vec![Int(1)], vec![Int(2)]];
    let report = inspect_row_provenance_with_handles(
        &db,
        &schema,
        "SELECT a.id FROM t a JOIN t b ON b.id=a.id WHERE a.id IN (1,2) ORDER BY a.id",
        &keys,
        &keys,
        &[],
        &[],
    )
    .unwrap();
    assert!(keys
        .iter()
        .all(|key| report.surfaced.get(key) == Some(&CandidateObservation::Distinguished)));
}

#[test]
fn row_provenance_stmt_guard_ansi_context_quotes_grouped_counts_having_and_null_aggregates() {
    use crate::{
        candidate_removal_matches, inspect_row_provenance, projected_origins,
        with_context_columns, CandidateObservation, CandidateRemovalEffect,
    };
    use portia_sql_types::SqlScalar::{Int, Text};

    let db = SqlxMultiDbBackend::open_in_memory().unwrap();
    db.execute_raw_setup(
        "CREATE TABLE ledger (
             id INTEGER PRIMARY KEY,
             owner_id TEXT NOT NULL,
             amount INTEGER NOT NULL
         );
         INSERT INTO ledger VALUES (1, 'alice', 40), (2, 'bob', 60), (3, 'carol', 100);",
    )
    .unwrap();
    let schema = db.discover_table_schema("ledger").unwrap();

    // 1. `StmtGuard` in `projected_origins` finalizes cleanly on invalid SQL and valid SQL so
    // subsequent DDL / `VACUUM INTO` never sees unfinalized statements:
    assert!(projected_origins(&db, "SELECT nonexistent_col FROM ledger", "ledger").is_err());
    assert_eq!(
        projected_origins(&db, "SELECT owner_id, COUNT(*) FROM ledger GROUP BY owner_id", "ledger")
            .unwrap(),
        vec![Some("owner_id".to_string()), None]
    );
    let _cloned = crate::clone_backend_to_temp(&db).unwrap();

    // 2. `with_context_columns` uses ANSI `"` quotes and bails on shadowing CTE, DISTINCT, & GROUP BY:
    let extended = with_context_columns(
        &db,
        "SELECT l.owner_id FROM ledger AS l WHERE l.amount >= 40",
        Some("ledger"),
        &["id"],
    )
    .expect("plain SELECT extends cleanly");
    assert!(extended.contains("l.\"id\""), "expected ANSI double-quotes, got: {extended}");
    assert!(!extended.contains('`'), "must not emit MySQL backticks: {extended}");

    assert!(
        with_context_columns(
            &db,
            "WITH helper AS (SELECT 1 AS x) SELECT owner_id FROM ledger",
            Some("ledger"),
            &["id"],
        )
        .is_some(),
        "non-shadowing CTE should still extend"
    );
    assert_eq!(
        with_context_columns(
            &db,
            "WITH ledger AS (SELECT id, owner_id FROM ledger) SELECT owner_id FROM ledger",
            Some("ledger"),
            &["id"],
        ),
        None
    );
    assert_eq!(
        with_context_columns(
            &db,
            "SELECT DISTINCT owner_id FROM ledger",
            Some("ledger"),
            &["id"],
        ),
        None
    );
    assert_eq!(
        with_context_columns(
            &db,
            "SELECT owner_id FROM ledger GROUP BY owner_id",
            Some("ledger"),
            &["id"],
        ),
        None
    );

    // 3. `GROUP BY` with `COUNT(*)` and `HAVING` bail to `counterfactual::witness`, populating `report.surfaced`!
    let candidate_keys = vec![vec![Int(1)], vec![Int(2)]];
    let grouped_report = inspect_row_provenance(
        &db,
        &schema,
        "SELECT owner_id, COUNT(*) FROM ledger WHERE id IN (1, 2) GROUP BY owner_id ORDER BY owner_id",
        &[
            vec![Text("alice".into()), Int(1)],
            vec![Text("bob".into()), Int(1)],
        ],
        &candidate_keys,
        &["owner_id".into()],
    )
    .unwrap();
    assert_eq!(
        grouped_report.surfaced.get(&vec![Int(1)]),
        Some(&CandidateObservation::Distinguished)
    );
    assert_eq!(
        grouped_report.surfaced.get(&vec![Int(2)]),
        Some(&CandidateObservation::Distinguished)
    );

    let having_count = inspect_row_provenance(
        &db,
        &schema,
        "SELECT COUNT(*) FROM ledger WHERE id IN (1, 2) HAVING COUNT(*) > 0",
        &[vec![Int(2)]],
        &candidate_keys,
        &[],
    )
    .unwrap();
    assert!(having_count.multiplicity_counted);

    // 4. `CandidateRemovalEffect::EmptyOrFalse` accepts 1-row `[[NULL]]` / `[[0, NULL]]` aggregates!
    let alice_key = vec![vec![Int(1)]];
    for agg_sql in [
        "SELECT SUM(amount) FROM ledger WHERE owner_id = 'alice'",
        "SELECT MIN(amount), MAX(amount) FROM ledger WHERE owner_id = 'alice'",
        "SELECT AVG(amount) FROM ledger WHERE owner_id = 'alice'",
        "SELECT COUNT(*), SUM(amount) FROM ledger WHERE owner_id = 'alice'",
    ] {
        assert!(
            candidate_removal_matches(
                &db,
                &schema,
                &alice_key,
                agg_sql,
                CandidateRemovalEffect::EmptyOrFalse,
            )
            .unwrap(),
            "EmptyOrFalse must match un-grouped NULL/0 aggregate `{agg_sql}`"
        );
        assert!(
            !candidate_removal_matches(
                &db,
                &schema,
                &alice_key,
                agg_sql,
                CandidateRemovalEffect::Empty,
            )
            .unwrap(),
            "Empty must not accept 1-row NULL aggregate `{agg_sql}`"
        );
    }
    assert!(
        !candidate_removal_matches(
            &db,
            &schema,
            &alice_key,
            "SELECT SUM(amount) FROM ledger",
            CandidateRemovalEffect::EmptyOrFalse,
        )
        .unwrap(),
        "remaining non-null rows must not match EmptyOrFalse"
    );
}

#[test]
fn clone_backend_to_temp_succeeds_on_read_only_sqlite_after_query_only_latched_and_restores_guard() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("readonly_source.sqlite");
    {
        let writer =
            SqlxMultiDbBackend::open_with_mode(crate::DbTarget::SqliteFile(db_path.clone()), false)
                .unwrap();
        writer
            .execute_raw_setup(
                "CREATE TABLE ledger (id INTEGER PRIMARY KEY, owner_id TEXT NOT NULL, amount INTEGER NOT NULL);
                 INSERT INTO ledger VALUES (1, 'alice', 40), (2, 'bob', 60);",
            )
            .unwrap();
    }

    let ro_db =
        SqlxMultiDbBackend::open_with_mode(crate::DbTarget::SqliteFile(db_path), true).unwrap();
    assert!(ro_db.is_read_only());
    let out = ro_db
        .query_readonly(
            "SELECT id, owner_id, amount FROM ledger ORDER BY id",
            crate::SqlQueryBudget::default(),
            None,
        )
        .unwrap();
    assert_eq!(out.rows.len(), 2);
    let vdbe_tables = ro_db
        .sqlite_vdbe_read_tables("SELECT id FROM ledger")
        .unwrap();
    assert!(vdbe_tables.contains("ledger"));

    // Even after `query_readonly` and `sqlite_vdbe_read_tables` leave `PRAGMA query_only = ON`
    // latched on `ro_db`, `clone_backend_to_temp` must clear `query_only` for `VACUUM INTO` and
    // restore `PRAGMA query_only = ON` afterward (including on `VACUUM INTO` errors):
    let cloned = crate::clone_backend_to_temp(&ro_db).expect("clone_backend_to_temp on ReadOnly DB");
    assert!(!cloned.is_read_only());
    let cloned_rows = cloned
        .query_readonly(
            "SELECT id, owner_id FROM ledger ORDER BY id",
            crate::SqlQueryBudget::default(),
            None,
        )
        .unwrap();
    assert_eq!(cloned_rows.rows.len(), 2);

    // Force a `VACUUM INTO` error (target is an existing directory) and verify `query_only = ON`
    // remains restored on `ro_db`:
    let bad_dst = dir.path().join("not_a_file_dir");
    std::fs::create_dir_all(&bad_dst).unwrap();
    assert!(ro_db.clone_sqlite_to_path(&bad_dst).is_err());
    let query_only_flag: i64 = ro_db.block_on(async {
        let crate::backend::LiveSqlxPool::Sqlite(pool) = ro_db.pool() else {
            unreachable!()
        };
        sqlx::query_scalar("PRAGMA query_only")
            .fetch_one(pool)
            .await
            .unwrap()
    });
    assert_eq!(query_only_flag, 1, "PRAGMA query_only must be restored to ON");
}
