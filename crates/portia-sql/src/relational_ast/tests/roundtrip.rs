use std::collections::{BTreeMap, BTreeSet};

use crate::backend::{SqlQueryBudget, SqlxMultiDbBackend};

use super::*;

#[test]
fn from_sqlparser_expr_kleene_three_valued_logic_and_implicit_fk_pk() {
    assert_eq!(
        SqlPredicateAst::parse_sql_where("0 <= reserve_liters").unwrap(),
        col("reserve_liters").ge(0)
    );
    assert_eq!(
        SqlPredicateAst::parse_sql_where("100 > reserve_liters").unwrap(),
        col("reserve_liters").lt(100)
    );
    assert_eq!(
        SqlPredicateAst::parse_sql_where("'OPEN' = status").unwrap(),
        col("status").eq_str("OPEN")
    );
    assert_eq!(
        SqlPredicateAst::parse_sql_where("reserve_liters BETWEEN 10 AND 50").unwrap(),
        col("reserve_liters").ge(10) & col("reserve_liters").le(50)
    );
    assert_eq!(
        SqlPredicateAst::parse_sql_where("reserve_liters NOT BETWEEN 10 AND 50").unwrap(),
        !(col("reserve_liters").ge(10) & col("reserve_liters").le(50))
    );

    let null_row = BTreeMap::from([("x".to_string(), serde_json::Value::Null)]);
    let missing_row: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    let gt_zero = col("x").gt(0);
    assert_eq!(
        gt_zero.evaluate_row_three_valued(&null_row),
        SqlTruthValue::Unknown
    );
    assert!(!gt_zero.evaluate_row(&null_row));
    assert!(gt_zero.evaluate_row_for_check(&null_row));
    assert_eq!(
        col("x").is_null().evaluate_row_three_valued(&missing_row),
        SqlTruthValue::Unknown
    );

    let parsed = SqlPredicateAst::parse_sql_where(
        "WHERE (review_status = 'ACTIVE AND READY' OR poster_altitude_m >= -50) AND glacier_clamp NOT IN ('LOCKED', 'JAMMED') AND condition_note IS NOT NULL;",
    )
    .unwrap();
    let expected = (col("review_status").eq_str("ACTIVE AND READY")
        | col("poster_altitude_m").ge(-50))
        & !col("glacier_clamp").in_strs(["LOCKED", "JAMMED"])
        & col("condition_note").is_not_null();
    assert_eq!(parsed, expected);

    for col_cmp in ["a = \"b\"", "a = `b`", "a = [b]"] {
        assert!(SqlPredicateAst::parse_sql_where(col_cmp).is_err());
    }

    let conn = SqlxMultiDbBackend::open_in_memory().unwrap();
    conn.execute_raw_setup(
        "CREATE TABLE p (id INTEGER PRIMARY KEY, name TEXT);\n\
         CREATE TABLE c (id INTEGER PRIMARY KEY, pid INTEGER REFERENCES p);\n\
         CREATE TABLE t_text_num (x TEXT CHECK(x >= 2));\n\
         CREATE TABLE t_nocase (x TEXT COLLATE NOCASE CHECK(x = 'abc'));\n\
         CREATE TABLE t_backtick_bin (id INTEGER PRIMARY KEY, code TEXT COLLATE `BINARY`, CHECK (code != 'BAD'));",
    )
    .unwrap();
    let graph = RelationalSchemaGraph::inspect_from_connection(&conn).unwrap();
    assert_eq!(graph.foreign_keys.len(), 1);
    assert_eq!(graph.foreign_keys[0].parent_col, "id");
    assert_eq!(graph.skipped_checks_for("t_text_num").len(), 1);
    assert_eq!(graph.skipped_checks_for("t_nocase").len(), 1);
    assert_eq!(graph.check_constraints_for("t_backtick_bin").len(), 1);
    assert_eq!(
        SqlPredicateAst::parse_sql_where("a你你 > 1").unwrap(),
        col("a你你").gt(1)
    );
    assert!(SqlPredicateAst::parse_sql_where("x = 1 garbage").is_err());
}

#[test]
fn structured_sql_ident_column_ref_roundtrip_and_check_domain_errors() {
    use proptest::prelude::*;

    let whitespace_pred = SqlPredicateAst::from_sql_str("\" x \" >= 10").unwrap();
    assert_eq!(whitespace_pred.render_sql(), "\" x \" >= 10");
    assert_eq!(
        SqlPredicateAst::from_sql_str(&whitespace_pred.render_sql()),
        Ok(whitespace_pred.clone())
    );

    let space_and_dot_pred = col("a b").eq_int(7)
        & col("a.b").ge(3)
        & qualified_col("t", "a b").ne_str("LOCKED")
        & qualified_col("my.tbl", "a\"b").is_not_null()
        & col("order").in_ints([1, 2])
        & col("123col").lt(99);
    assert_eq!(
        SqlPredicateAst::from_sql_str(&space_and_dot_pred.render_sql()),
        Ok(space_and_dot_pred)
    );

    let unqual_dot = SqlPredicateAst::from_sql_str("\"a.b\" = 5").unwrap();
    let qual_dot = SqlPredicateAst::from_sql_str("a.b = 5").unwrap();
    assert_ne!(unqual_dot, qual_dot);
    assert_eq!(
        unqual_dot.referenced_column_refs(),
        BTreeSet::from([SqlColumnRef::unqualified(SqlIdent::quoted("a.b"))])
    );

    let conn = SqlxMultiDbBackend::open_in_memory().unwrap();
    conn.execute_raw_setup(
        "CREATE TABLE t (
            id INTEGER PRIMARY KEY,
            \" x \" INTEGER,
            x INTEGER,
            \"a b\" INTEGER,
            \"a.b\" INTEGER,
            \"order\" TEXT,
            \"a\"\"b\" INTEGER
        );
        INSERT INTO t VALUES (1, 12, -5, 7, 3, 'OPEN', 42);
        INSERT INTO t VALUES (2, -5, 12, 7, 3, 'OPEN', 42);",
    )
    .unwrap();
    let live_pred = col(" x ").ge(10)
        & qualified_col("t", "a b").eq_int(7)
        & col("a.b").ge(3)
        & col("order").eq_str("OPEN")
        & col("a\"b").is_not_null();
    let query = format!("SELECT id FROM t WHERE {} ORDER BY id;", live_pred.render_sql());
    let outcome = conn
        .query_readonly(&query, SqlQueryBudget::default(), None)
        .unwrap();
    assert_eq!(outcome.rows, vec![vec![serde_json::json!(1)]]);

    let col_strategy = prop_oneof![
        Just(SqlColumnRef::from("x")),
        Just(SqlColumnRef::from(" x ")),
        Just(SqlColumnRef::from("a b")),
        Just(SqlColumnRef::from("a.b")),
        Just(SqlColumnRef::from("order")),
        Just(SqlColumnRef::from("123col")),
        Just(SqlColumnRef::from("a\"b")),
        Just(SqlColumnRef::qualified("t", "a b")),
        Just(SqlColumnRef::qualified("my.tbl", " x ")),
    ];
    let leaf_strategy = prop_oneof![
        (
            col_strategy.clone(),
            prop_oneof![
                Just(SqlComparisonOp::Eq),
                Just(SqlComparisonOp::Ne),
                Just(SqlComparisonOp::Lt),
                Just(SqlComparisonOp::Le),
                Just(SqlComparisonOp::Gt),
                Just(SqlComparisonOp::Ge),
            ],
            prop_oneof![
                (-5i64..=5i64).prop_map(SqlScalarValue::Int),
                prop_oneof![Just(-2.5), Just(0.0), Just(3.25)].prop_map(SqlScalarValue::Float),
                prop_oneof![Just("OPEN"), Just("A'B"), Just("SELECT WHERE")]
                    .prop_map(|s| SqlScalarValue::Text(s.to_string())),
                any::<bool>().prop_map(SqlScalarValue::Bool),
            ],
        )
            .prop_map(|(c, op, lit)| SqlPredicateAst::comparison(c, op, lit)),
        (col_strategy.clone(), prop::collection::vec(-2i64..=3i64, 1..=3))
            .prop_map(|(c, ns)| col(c).in_ints(ns)),
        (col_strategy, any::<bool>()).prop_map(|(c, neg)| SqlPredicateAst::is_null(c, neg)),
    ];
    let tree_strategy = leaf_strategy.prop_recursive(3, 12, 2, |inner| {
        prop_oneof![
            inner.clone().prop_map(|p| !p),
            (inner.clone(), inner.clone()).prop_map(|(l, r)| l & r),
            (inner.clone(), inner).prop_map(|(l, r)| l | r),
        ]
    });

    let mut runner = proptest::test_runner::TestRunner::new(ProptestConfig::with_cases(96));
    runner
        .run(&tree_strategy, |ast| {
            let sql = ast.render_sql();
            let parsed = SqlPredicateAst::from_sql_str(&sql)
                .map_err(|e| TestCaseError::fail(format!("failed to parse `{sql}`: {e}")))?;
            prop_assert_eq!(parsed, ast);
            Ok(())
        })
        .unwrap();

    let check_pred = SqlPredicateAst::from_sql_str("balance >= 0").unwrap();
    let null_row = BTreeMap::from([("balance".to_string(), serde_json::Value::Null)]);
    assert_eq!(check_pred.try_evaluate_check_constraint(&null_row), Ok(true));
    for bad_val in [
        serde_json::json!("OPEN"),
        serde_json::json!([1, 2]),
        serde_json::json!({"nested": 1}),
    ] {
        let bad_row = BTreeMap::from([("balance".to_string(), bad_val)]);
        assert!(check_pred.try_evaluate_check_constraint(&bad_row).is_err());
        assert!(!check_pred.evaluate_check_constraint(&bad_row));
    }
}
