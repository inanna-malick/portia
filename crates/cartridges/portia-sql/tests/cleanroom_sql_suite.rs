//! Comprehensive Cleanroom Test Suite for `portia-sql`:
//! 1. SQLite Bytecode `authorizer` Provenance (`collect_read_tables_via_sqlite_authorizer`) &
//!    `sqlparser::ast` Write Target Validation (`parse_single_write_statement_target_and_op`).
//! 2. Predicate construction, SQL rendering, and CHECK constraint extraction.

use portia_sql::{
    col, collect_read_tables_via_sqlite_authorizer, parse_read_or_probe_tables,
    parse_single_write_target_table, RelationalSchemaGraph, SqlColumnRef,
    SqlPredicateAst, SqlPredicateFrame, SqlxMultiDbBackend,
};
use std::collections::BTreeSet;

#[test]
fn test_sqlite_bytecode_authorizer_table_provenance_and_write_target() {
    let conn = SqlxMultiDbBackend::open_in_memory().expect("in-memory connection");
    conn.execute_raw_setup(
        "CREATE TABLE departments (dept_id INTEGER PRIMARY KEY, dept_name TEXT NOT NULL);
         CREATE TABLE instruments (inst_id INTEGER PRIMARY KEY, dept_id INTEGER NOT NULL, calibration_kpa INTEGER NOT NULL, status TEXT NOT NULL, FOREIGN KEY(dept_id) REFERENCES departments(dept_id));
         INSERT INTO departments VALUES (1, 'Chronometry'), (2, 'Barometry');
         INSERT INTO instruments VALUES (101, 1, 300, 'ACTIVE'), (102, 1, 320, 'ACTIVE'), (201, 2, 150, 'STANDBY');",
    )
    .unwrap();

    // 1. Complex multi-table JOIN + CTE + GROUP BY + COUNT(*) + ORDER BY + LIMIT table provenance via bytecode authorizer
    let complex_sql = "
        WITH active_inst AS (
            SELECT dept_id, calibration_kpa FROM instruments WHERE status = 'ACTIVE'
        )
        SELECT d.dept_name, COUNT(*) AS active_count, SUM(a.calibration_kpa) AS total_kpa
        FROM departments d
        JOIN active_inst a ON d.dept_id = a.dept_id
        GROUP BY d.dept_name
        ORDER BY total_kpa DESC
        LIMIT 5;
    ";
    let read_tables =
        collect_read_tables_via_sqlite_authorizer(&conn, complex_sql).expect("authorizer tables");
    assert_eq!(
        read_tables,
        BTreeSet::from(["departments".to_string(), "instruments".to_string()])
    );

    // 2. Write target parser extracts single table and rejects multi-statement SQL or DDL
    assert_eq!(
        parse_single_write_target_table(
            "UPDATE instruments SET calibration_kpa = 350 WHERE inst_id = 101;"
        )
        .unwrap(),
        "instruments".to_string()
    );
    assert!(parse_single_write_target_table(
        "UPDATE instruments SET calibration_kpa = 0; DROP TABLE instruments;"
    )
    .is_err());
    assert!(parse_single_write_target_table("DROP TABLE instruments;").is_err());

    // 3. `parse_read_or_probe_tables` handles normalized `DESCRIBE` probes and rejects raw `PRAGMA`
    assert_eq!(
        parse_read_or_probe_tables("DESCRIBE \"a;b\";").unwrap(),
        BTreeSet::from(["a;b".to_string()])
    );
    assert_eq!(
        parse_read_or_probe_tables("DESCRIBE [Instruments];").unwrap(),
        BTreeSet::from(["instruments".to_string()])
    );
    assert!(parse_read_or_probe_tables("-- inspect schema\nPRAGMA main.table_info(\"a;b\");").is_err());
    assert!(parse_read_or_probe_tables("/* block */ PRAGMA table_info = [Instruments];").is_err());

    // 4. `SqlColumnRef::parse_sql_binding` distinguishes `"\"a.b\""` from `t."a.b"`
    let dotted_unqual = SqlColumnRef::parse_sql_binding("\"a.b\"").unwrap();
    assert!(dotted_unqual.table_qualifier.is_none());
    assert!(dotted_unqual.matches_strict_table_and_column("instruments", "a.b"));
    assert!(!dotted_unqual.matches_strict_table_and_column("a", "b"));
    let dotted_qual = SqlColumnRef::parse_sql_binding("instruments.\"a.b\"").unwrap();
    assert!(dotted_qual.matches_strict_table_and_column("instruments", "a.b"));
    assert!(!dotted_qual.matches_strict_table_and_column("departments", "a.b"));
}

#[test]
fn test_compositional_sql_predicate_edsl_and_check_constraints() {
    // 1. Build a compositional SQL predicate using `col(...)` and `BitAnd` / `BitOr` / `Not`
    let pred = col("delay_minutes").ge(30)
        & col("review_state").eq_str("OPEN")
        & !col("change_freeze").eq_str("LOCKED");

    assert_eq!(
        pred.render_sql(),
        "delay_minutes >= 30 AND review_state = 'OPEN' AND NOT (change_freeze = 'LOCKED')"
    );
    assert_eq!(
        pred.referenced_columns(),
        BTreeSet::from([
            "delay_minutes".to_string(),
            "review_state".to_string(),
            "change_freeze".to_string(),
        ])
    );

    // Also verify `InList` and `IsNull` inside `SqlPredicateAst`:
    let in_and_null =
        col("review_state").in_strs(["OPEN", "ESCALATED"]) & col("override_note").is_not_null();
    assert_eq!(
        in_and_null.render_sql(),
        "review_state IN ('OPEN', 'ESCALATED') AND override_note IS NOT NULL"
    );

    // Verify `SqlPredicateAst::from_frame` and `SqlPredicateFrame`
    let manual_ast = SqlPredicateAst::new(SqlPredicateFrame::Not(col("flag").eq_int(0)));
    assert_eq!(manual_ast.render_sql(), "NOT (flag = 0)");

    // Verify live SQLite `CHECK (...)` constraint extraction and observable `skipped_check_diagnostics`
    //    inside `RelationalSchemaGraph::inspect_from_connection`
    let check_conn = SqlxMultiDbBackend::open_in_memory().unwrap();
    check_conn
        .execute_raw_setup(
            "CREATE TABLE modules (module_id INTEGER PRIMARY KEY);
             CREATE TABLE cryo_ballast_reservoirs (
                reservoir_id INTEGER PRIMARY KEY,
                module_id INTEGER REFERENCES modules ON DELETE CASCADE,
                cell_code TEXT NOT NULL CHECK (cell_code LIKE 'CELL-%'),
                label TEXT COLLATE NOCASE CONSTRAINT chk_label CHECK (label != 'unknown'),
                reserve_liters INTEGER NOT NULL CHECK (reserve_liters >= 0),
                CONSTRAINT chk_cap CHECK (reserve_liters <= 5000 AND cell_code != 'DECOMMISSIONED')
            );",
        )
        .unwrap();
    let check_graph = RelationalSchemaGraph::inspect_from_connection(&check_conn).unwrap();
    let checks = check_graph.check_constraints_for("cryo_ballast_reservoirs");
    assert_eq!(checks.len(), 2);
    assert_eq!(checks[0], col("reserve_liters").ge(0));
    assert_eq!(
        checks[1],
        col("reserve_liters").le(5000) & col("cell_code").ne_str("DECOMMISSIONED")
    );
    let skipped = check_graph.skipped_checks_for("cryo_ballast_reservoirs");
    assert_eq!(skipped.len(), 2);
    assert_eq!(skipped[0].constraint_name.as_deref(), Some("cell_code"));
    assert!(skipped[0].raw_expr_sql.contains("LIKE"));
    assert_eq!(skipped[1].constraint_name.as_deref(), Some("chk_label"));
    assert!(skipped[1].reason.to_ascii_lowercase().contains("collat"));
}
