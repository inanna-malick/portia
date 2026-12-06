use crate::backend::SqlDialectKind;

use super::{col_new, sample_bgp_schema, *};

#[test]
fn validate_completed_sql_uses_sqlparser_ast_across_dml_joins_ctes_and_literals() {
    let bgp_schema = sample_bgp_schema();
    let pop_schema = TableSchema::new(
        "pop_facilities",
        vec![
            col_new("facility_id", "INTEGER", true),
            col_new("pop_code", "TEXT", false),
            col_new("region_name", "TEXT", false),
            col_new("capacity_gbps", "INTEGER", false),
        ],
    );
    let schemas = vec![bgp_schema, pop_schema];

    for valid_sql in [
        "UPDATE bgp_incidents SET lifecycle_state = 'WHERE SET x = 1', mitigation_rule = 'FROM other_table WHERE bad_col = 2' WHERE incident_id = 501;",
        "WITH recent_bgp AS (SELECT incident_id, pop_code FROM bgp_incidents WHERE lifecycle_state = 'ACTIVE') SELECT * FROM recent_bgp;",
        "WITH base_pops AS (SELECT facility_id, pop_code FROM pop_facilities), fwd AS (SELECT * FROM base_pops) SELECT * FROM fwd;",
        "WITH selected_pops AS (SELECT facility_id, pop_code FROM main.pop_facilities) SELECT * FROM selected_pops;",
        "SHOW TABLES;",
        "DESCRIBE bgp_incidents;",
        "DESCRIBE missing_table;",
        "DESCRIBE bgp_incidents; DESCRIBE pop_facilities;",
        "DESCRIBE bgp_incidents; DESCRIBE missing_table;",
        "SELECT * FROM missing_table WHERE incident_id = 501;",
        "SELECT * FROM bgp_incidents JOIN unknown_table ON bgp_incidents.pop_code = unknown_table.pop_code;",
        "SELECT bad_col FROM bad_tbl UNION SELECT 1;",
        "SELECT incident_id FROM bgp_incidents WHERE EXISTS (SELECT 1 FROM bad_tbl);",
        "SELECT COUNT(*) FROM bgp_incidents WHERE drop_rate_bps >= 500;",
        "SELECT incident_id FROM bgp_incidents WHERE EXISTS (SELECT facility_id FROM pop_facilities WHERE pop_facilities.pop_code = bgp_incidents.pop_code);",
        "SELECT bgp_incidents.incident_id, pop_facilities.region_name FROM bgp_incidents JOIN pop_facilities ON bgp_incidents.pop_code = pop_facilities.pop_code WHERE pop_facilities.capacity_gbps >= 100 AND bgp_incidents.lifecycle_state LIKE 'ACT%';",
        "SELECT incident_id, region_name FROM bgp_incidents LEFT JOIN pop_facilities ON bgp_incidents.pop_code = pop_facilities.pop_code ORDER BY capacity_gbps DESC LIMIT 5;",
    ] {
        assert!(
            validate_completed_sql_against_schemas(valid_sql, &schemas).is_ok(),
            "expected valid SQL: {valid_sql}"
        );
        for dialect in SqlDialectKind::ALL {
            assert!(
                validate_completed_sql_against_schemas_for_dialect(dialect, valid_sql, &schemas)
                    .is_ok(),
                "expected valid SQL on {dialect}: {valid_sql}"
            );
        }
    }

    assert!(validate_completed_sql_against_schemas_for_dialect(
        SqlDialectKind::Sqlite,
        "DESCRIBE BGP_INCIDENTS;",
        &schemas,
    )
    .is_ok());
    assert!(validate_completed_sql_against_schemas_for_dialect(
        SqlDialectKind::Postgres,
        "DESCRIBE BGP_INCIDENTS;",
        &schemas,
    )
    .is_ok());
    assert!(validate_completed_sql_against_schemas_for_dialect(
        SqlDialectKind::MySql,
        "DESCRIBE BGP_INCIDENTS;",
        &schemas,
    )
    .is_ok());

    let dup_err = validate_completed_sql_against_schemas(
        "UPDATE bgp_incidents SET lifecycle_state = 'WHERE SET', lifecycle_state = 'ACTIVE' WHERE incident_id = 501;",
        &schemas,
    )
    .unwrap_err();
    assert!(dup_err.contains("Duplicate SET assignment to column `lifecycle_state`"));

    for (invalid_sql, expected_substr) in [
        (
            "WITH pop_facilities AS (SELECT facility_id, pop_code FROM pop_facilities) SELECT * FROM pop_facilities;",
            "shadows physical table",
        ),
        (
            "WITH pop_facilities AS (SELECT facility_id, pop_code FROM main.pop_facilities) SELECT * FROM pop_facilities;",
            "shadows physical table",
        ),
        (
            "UPDATE bgp_incidents SET hallucinated_col = 'SET WHERE' WHERE incident_id = 501;",
            "Hallucinated column `hallucinated_col` in SET clause",
        ),
        (
            "SELECT * FROM bgp_incidents WHERE pop_code = 'WHERE SET' AND non_existent_col = 42;",
            "Unknown column `non_existent_col` in WHERE clause",
        ),
        (
            "INSERT INTO bgp_incidents (incident_id, bogus_col) VALUES (501, 'SET WHERE');",
            "Hallucinated column `bogus_col` in INSERT INTO column list",
        ),
        (
            "SELECT * FROM bgp_incidents ORDER BY hallucinated_col DESC LIMIT 1;",
            "Unknown column `hallucinated_col` in ORDER BY clause",
        ),
        (
            "SELECT * FROM bgp_incidents JOIN unknown_table ON bgp_incidents.bogus_col = unknown_table.pop_code;",
            "Unknown column `bogus_col` in JOIN ON clause",
        ),
        (
            "SELECT * FROM bgp_incidents JOIN pop_facilities ON bgp_incidents.pop_code = pop_facilities.bogus_col;",
            "Unknown column `bogus_col` in JOIN ON clause",
        ),
        (
            "SELECT ghost_table.pop_code FROM bgp_incidents JOIN pop_facilities ON bgp_incidents.pop_code = pop_facilities.pop_code;",
            "Unknown table or alias qualifier `ghost_table`",
        ),
    ] {
        let err =
            validate_completed_sql_against_schemas(invalid_sql, &schemas).expect_err(invalid_sql);
        assert!(
            err.contains(expected_substr),
            "unexpected err `{err}` for `{invalid_sql}`"
        );
    }

    for invalid_subq in [
        "DESCRIBE bgp_incidents; DROP TABLE pop_facilities;",
        "DESCRIBE order;",
        "PRAGMA table_info(BGP_INCIDENTS);",
        "PRAGMA table_info(missing_table);",
        "SELECT bad_col FROM bgp_incidents UNION SELECT 1;",
        "SELECT incident_id FROM bgp_incidents WHERE incident_id IN (SELECT bad_col FROM bgp_incidents);",
        "SELECT incident_id FROM bgp_incidents WHERE EXISTS (SELECT bad_col FROM bgp_incidents);",
        "INSERT INTO bgp_incidents (incident_id, pop_code) SELECT incident_id, bogus_col FROM bgp_incidents;",
    ] {
        assert!(validate_completed_sql_against_schemas(invalid_subq, &schemas).is_err());
    }
}

#[test]
fn expr_visitor_catches_hallucinated_columns_inside_distinct_from_tuple_extract_and_collate() {
    let schemas = vec![TableSchema::new(
        "events",
        vec![
            col_new("id", "INTEGER", true),
            col_new("created_at", "TIMESTAMP", false),
        ],
    )];

    for bad_sql in [
        "SELECT \"id\" FROM events WHERE \"id\" IS DISTINCT FROM bogus_col;",
        "SELECT \"id\" FROM events WHERE \"id\" IS NOT DISTINCT FROM bogus_col;",
        "SELECT \"id\" FROM events WHERE (\"id\", bogus_col) = (1, 2);",
        "SELECT EXTRACT(YEAR FROM bogus_col) FROM events;",
        "SELECT \"id\" FROM events WHERE bogus_col COLLATE NOCASE = 'x';",
    ] {
        for dialect in SqlDialectKind::ALL {
            let err =
                validate_completed_sql_against_schemas_for_dialect(dialect, bad_sql, &schemas)
                    .expect_err("Visitor must reject hallucinated column inside deep Expr variant");
            assert!(
                err.contains("bogus_col"),
                "expected error mentioning `bogus_col` for `{bad_sql}` on {dialect}, got `{err}`"
            );
        }
    }

    for good_sql in [
        "SELECT \"id\" FROM events WHERE \"id\" IS DISTINCT FROM 7;",
        "SELECT \"id\" FROM events WHERE (\"id\", created_at) IS NOT NULL;",
        "SELECT EXTRACT(YEAR FROM created_at) FROM events;",
        "SELECT e.* FROM events AS e;",
    ] {
        for dialect in SqlDialectKind::ALL {
            validate_completed_sql_against_schemas_for_dialect(dialect, good_sql, &schemas)
                .unwrap_or_else(|e| panic!("unexpected error for `{good_sql}` on {dialect}: {e}"));
        }
    }
    for dialect in [SqlDialectKind::Postgres, SqlDialectKind::MySql] {
        validate_completed_sql_against_schemas_for_dialect(
            dialect,
            "SELECT \"id\", created_at FROM events UNION ALL TABLE events;",
            &schemas,
        )
        .unwrap_or_else(|e| {
            panic!("unexpected error for `UNION ALL TABLE events` on {dialect}: {e}")
        });
        let error = validate_completed_sql_against_schemas_for_dialect(
            dialect,
            "SELECT \"id\" FROM events UNION ALL TABLE events;",
            &schemas,
        )
        .expect_err("TABLE expands both disclosed columns in a compound query");
        assert!(error.contains("arity mismatch"), "{dialect}: {error}");
    }

    for dialect in SqlDialectKind::ALL {
        let wild_err = validate_completed_sql_against_schemas_for_dialect(
            dialect,
            "SELECT ghost_alias.* FROM events;",
            &schemas,
        )
        .expect_err("qualified wildcard on out-of-scope alias must fail");
        assert!(wild_err.contains("ghost_alias"), "{wild_err}");
    }
    for dialect in [SqlDialectKind::Postgres, SqlDialectKind::MySql] {
        let tbl_err = validate_completed_sql_against_schemas_for_dialect(
            dialect,
            "SELECT \"id\" FROM events UNION ALL TABLE ghost_table;",
            &schemas,
        )
        .expect_err("TABLE query on unknown table must fail");
        assert!(tbl_err.contains("ghost_table"), "{tbl_err}");
    }
}
