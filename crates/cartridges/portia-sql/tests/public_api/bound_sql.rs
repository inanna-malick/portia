//! Unit and property tests for single-pass [`bind_sql_for_dialect`] across all 3 dialects.

use std::collections::BTreeSet;

use portia_sql::schema::{ColumnSchema, TableSchema};
use proptest::prelude::*;

use portia_sql::backend::SqlDialectKind;
use portia_sql::TableName;

use portia_sql::{
    bind_sql_for_dialect, parse_normalized_probe_command_typed_for_dialect, BoundSqlStatement, NormalizedProbeCommand, QualifiedTableRef,
    SqlBindError, SqlObjectNameError, SqlWriteOp, WriteScopeProbe,
};

fn sample_schemas() -> Vec<TableSchema> {
    let col = |name: &str| {
        ColumnSchema::new(
            name,
            portia_sql::schema::normalize_sql_type_name("INTEGER"),
            if name == "id" {
                portia_sql::schema::ColumnConstraint::PrimaryKey
            } else {
                portia_sql::schema::ColumnConstraint::NotNull
            },
        )
    };
    vec![
        TableSchema::new("orders", vec![col("id"), col("customer_id"), col("amount")]),
        TableSchema::new("Items", vec![col("id"), col("order_id"), col("qty")]),
        TableSchema::new("items", vec![col("id"), col("legacy_code")]),
    ]
}

#[test]
fn arithmetic_budget_counts_connected_binary_operators_in_read_and_write() {
    let schemas = sample_schemas();
    let allowed = "((1 + 2) * -(3 - 4)) % 5";
    let excess = "((1 + 2 - 3) * -(4 - 5)) % 6";
    for dialect in SqlDialectKind::ALL {
        for catalog in [Some(schemas.as_slice()), None] {
            for sql in [
                format!("SELECT {allowed}, {allowed}"),
                format!("SELECT id FROM orders WHERE {allowed} = {allowed}"),
                format!("SELECT id FROM orders WHERE id IN ({allowed}, {allowed})"),
                format!("SELECT (SELECT {allowed}) + 1 + 2 + 3 + 4"),
                format!("WITH c AS (SELECT {allowed} AS total) SELECT total FROM c"),
                format!("SELECT id FROM orders GROUP BY id HAVING SUM(amount) + 1 + 2 + 3 + 4 > {allowed}"),
                format!("INSERT INTO orders (id, customer_id, amount) VALUES (1, {allowed}, {allowed})"),
                format!("UPDATE orders SET amount = {allowed} WHERE id = {allowed}"),
                format!("DELETE FROM orders WHERE id = {allowed}"),
                "SELECT ('a' || 'b' || 'c') || ('d' || 'e')".into(),
            ] {
                bind_sql_for_dialect(&sql, dialect, catalog)
                    .unwrap_or_else(|error| panic!("{dialect:?}: {sql}: {error}"));
            }
            for sql in [
                format!("SELECT {excess}"),
                "SELECT ((((1 + 2) + 3) + 4) + 5) + 6".into(),
                format!("SELECT (SELECT {excess})"),
                format!("WITH c AS (SELECT {excess} AS total) SELECT total FROM c"),
                "SELECT id FROM orders GROUP BY id HAVING SUM(amount) + 1 + 2 + 3 + 4 + 5 > 0".into(),
                format!("INSERT INTO orders (id, customer_id, amount) VALUES (1, 2, {excess})"),
                format!("UPDATE orders SET amount = {excess} WHERE id = 1"),
                format!("DELETE FROM orders WHERE id = {excess}"),
                "SELECT ('a' || 'b' || 'c') || ('d' || 'e' || 'f')".into(),
            ] {
                let error = bind_sql_for_dialect(&sql, dialect, catalog).unwrap_err();
                assert!(
                    matches!(error, SqlBindError::Schema(ref detail) if detail.contains("at most 4 binary arithmetic or concatenation operators")),
                    "{dialect:?}: {sql}: {error}"
                );
            }
        }
    }
}

#[test]
fn scalar_group_limits_follow_paths_without_counting_sql_delimiters() {
    let schemas = sample_schemas();
    for dialect in SqlDialectKind::ALL {
        let bind = |sql| bind_sql_for_dialect(sql, dialect, Some(&schemas));
        for sql in [
            "SELECT ((amount)) FROM orders",
            "SELECT ((amount)) + -((customer_id)) FROM orders",
            "SELECT ((amount)) FROM orders UNION ALL SELECT ((customer_id)) FROM orders",
            "SELECT ((ABS(((amount))))) FROM orders",
            "SELECT (((SELECT ((amount)) FROM orders LIMIT 1)))",
            "SELECT id FROM orders WHERE (((((amount)) = ((customer_id)))))",
        ] {
            bind(sql).unwrap_or_else(|error| panic!("{dialect:?}: {sql}: {error}"));
        }
        for sql in [
            "SELECT (((amount))) FROM orders",
            "SELECT (1 + -((amount))) FROM orders",
            "SELECT ((amount)) FROM orders UNION ALL SELECT (((customer_id))) FROM orders",
            "SELECT ABS((((amount)))) FROM orders",
            "SELECT (SELECT (((amount))) FROM orders LIMIT 1)",
        ] {
            let error = bind(sql).unwrap_err();
            assert!(
                matches!(error, SqlBindError::Schema(ref detail) if detail.contains("at most 2 nested grouping parentheses")),
                "{dialect:?}: {sql}: {error}"
            );
        }
    }
}

#[test]
fn parsed_read_and_sql_share_expression_validation_and_provenance() {
    use sqlparser::{ast::Statement, parser::Parser};

    let schemas = sample_schemas();
    for dialect in SqlDialectKind::ALL {
        for (sql, valid) in [
            ("WITH c AS (SELECT ((amount)) AS n FROM orders), d AS (SELECT n FROM c) SELECT n FROM d", true),
            ("WITH c AS (SELECT (((amount))) AS n FROM orders) SELECT n FROM c", false),
            ("SELECT amount + 1 + 2 + 3 + 4 + 5 FROM orders", false),
        ] {
            let parsed = Parser::parse_sql(dialect.sqlparser_dialect(), sql).unwrap();
            let [Statement::Query(query)] = parsed.as_slice() else {
                panic!("expected a query for {sql}");
            };
            for catalog in [Some(schemas.as_slice()), None] {
                let ast = portia_sql::bind_query_ast(query, dialect, catalog).map(BoundSqlStatement::Read);
                let text = bind_sql_for_dialect(sql, dialect, catalog);
                assert_eq!(ast, text, "{dialect:?}: {sql}");
                assert_eq!(ast.is_ok(), valid, "{dialect:?}: {sql}: {ast:?}");
                if let Ok(BoundSqlStatement::Read(bound)) = ast {
                    assert_eq!(
                        bound.referenced_tables,
                        BTreeSet::from([TableName::for_dialect("orders", dialect)])
                    );
                }
            }
        }
    }
}

#[test]
fn write_cte_budget_is_shared_by_all_queries_in_the_statement() {
    let schemas = sample_schemas();
    for dialect in SqlDialectKind::ALL {
        for catalog in [Some(schemas.as_slice()), None] {
            for sql in [
                "WITH c AS (SELECT 1 AS n) UPDATE orders SET amount=1 WHERE id IN (SELECT n FROM c)",
                "WITH c AS (SELECT 1 AS n) DELETE FROM orders WHERE id IN (SELECT n FROM c)",
                "INSERT INTO orders (id, customer_id, amount) WITH c AS (SELECT 1 AS n) SELECT n,2,3 FROM c",
            ] {
                bind_sql_for_dialect(sql, dialect, catalog)
                    .unwrap_or_else(|error| panic!("{dialect:?}: {sql}: {error}"));
            }
            for sql in [
                "WITH c AS (SELECT 1 AS n), d AS (SELECT n FROM c) UPDATE orders SET amount=1 WHERE id IN (SELECT n FROM d)",
                "WITH c AS (SELECT 1 AS n), d AS (SELECT n FROM c) DELETE FROM orders WHERE id IN (SELECT n FROM d)",
                "INSERT INTO orders (id, customer_id, amount) WITH c AS (SELECT 1 AS n), d AS (SELECT n FROM c) SELECT n,2,3 FROM d",
                "WITH c AS (SELECT 1 AS n) INSERT INTO orders (id, customer_id, amount) WITH d AS (SELECT n FROM c) SELECT n,2,3 FROM d",
                "WITH c AS (SELECT 1 AS n) UPDATE orders SET amount=1 WHERE EXISTS (WITH d AS (SELECT n FROM c) SELECT n FROM d)",
            ] {
                let error = bind_sql_for_dialect(sql, dialect, catalog).unwrap_err();
                assert!(
                    matches!(error, SqlBindError::Schema(ref detail) if detail.contains("permits at most 1 CTE")),
                    "{dialect:?}: {sql}: {error}"
                );
            }
        }
    }
}

#[test]
fn qualifier_diagnostic_uses_visible_aliases_and_only_disclosed_owners() {
    let ddl = "CREATE TABLE orders(id INTEGER, qty INTEGER);                CREATE TABLE receipts(order_id INTEGER);                CREATE TABLE stock(qty INTEGER);                CREATE TABLE private_inventory(qty INTEGER);";
    let mut driver = portia_sql::session::LiveSqlSessionDriver::from_setup_sql(
        ddl, portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    for sql in ["SHOW TABLES;", "DESCRIBE orders, receipts, stock;"] {
        let reply = driver.execute_probe("probe".into(), sql);
        assert!(reply.ok, "{reply:?}");
    }
    // The name of the catalog-only table is public; ownership of its qty column is not.
    let rejected = driver.execute_read("join".into(),
        "SELECT o.id FROM orders AS o JOIN receipts AS r ON typo.qty = r.order_id;");
    let message = rejected.error.unwrap();
    assert!(message.contains(r#"FROM/JOIN scope: "orders" AS "o", "receipts" AS "r""#), "{message}");
    assert!(message.contains(r#"probed owners of "qty": "orders", "stock""#), "{message}");
    assert!(message.contains("in JOIN ON"), "{message}");
    assert!(!message.contains("private_inventory"), "{message}");

    let missing_key = driver.execute_read("using".into(),
        "SELECT * FROM stock prior, orders o JOIN receipts r USING (qty);").error.unwrap();
    assert!(missing_key.contains("on one side of JOIN USING"), "{missing_key}");
    assert!(missing_key.contains(r#"FROM/JOIN scope: "orders" AS "o", "receipts" AS "r";"#), "{missing_key}");
    assert!(missing_key.contains(r#"probed owners of "qty": "orders", "stock""#), "{missing_key}");
    assert!(!missing_key.contains("private_inventory"), "{missing_key}");
    let pg = SqlDialectKind::Postgres;
    let schemas = sample_schemas();
    let sql = r#"SELECT o."QTY" FROM orders o"#;
    let message = bind_sql_for_dialect(sql, pg, Some(&schemas)).unwrap_err().to_string();
    assert!(message.contains(r#"probed owners of "QTY": (none)"#), "{message}");
    let shadow = "SELECT id FROM orders k WHERE EXISTS (SELECT 1 FROM items k WHERE k.zzz = 1)";
    let message = bind_sql_for_dialect(shadow, pg, Some(&schemas)).unwrap_err().to_string();
    assert!(message.contains(r#"FROM/JOIN scope: "items" AS "k";"#), "{message}");
    assert!(!message.contains(r#""orders" AS "k""#), "{message}");
}

#[test]
fn binds_known_derived_names_and_enforces_alias_scope_and_arity() {
    let schemas = sample_schemas();
    for dialect in SqlDialectKind::ALL {
        for sql in [
            "SELECT d.n FROM (SELECT amount AS n, id + 1 FROM orders) d",
            "WITH c(x,y) AS (SELECT amount, id + 1 FROM orders) SELECT c.y FROM c",
            "SELECT id FROM orders t WHERE EXISTS (SELECT 1 FROM orders t WHERE t.id=1)",
        ] {
            bind_sql_for_dialect(sql, dialect, Some(&schemas)).unwrap_or_else(|e| panic!("{dialect:?}: {sql}: {e}"));
        }
        for sql in [
            "SELECT d.fake FROM (SELECT amount AS n, id + 1 FROM orders) d",
            "SELECT d.fake FROM (SELECT id + 1 FROM orders) d",
            "WITH c(x,y) AS (SELECT id FROM orders) SELECT x FROM c",
            "WITH c(x) AS (SELECT * FROM (SELECT id, amount FROM orders) d) SELECT x FROM c",
            "SELECT x FROM (SELECT amount FROM orders) d(x,y)",
            "SELECT x FROM (SELECT amount, id FROM orders) d(x)",
            "SELECT 1 FROM orders t JOIN orders t ON 1=1",
            "SELECT 1 FROM orders t, (SELECT 1) t",
        ] {
            assert!(bind_sql_for_dialect(sql, dialect, Some(&schemas)).is_err(), "{dialect:?}: {sql}");
        }
    }
}

#[test]
fn pg_insert_values_check_each_target_by_position_and_preserve_default_scope() {
    let schemas = sample_schemas();
    let pg = SqlDialectKind::Postgres;
    for sql in [
        "INSERT INTO orders(id, amount) VALUES (1, DEFAULT), (2, 17.5)",
        "INSERT INTO orders(id, amount) SELECT 1, '17'",
        "INSERT INTO orders(id, amount) SELECT id, amount FROM orders",
    ] {
        bind_sql_for_dialect(sql, pg, Some(&schemas)).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    for sql in [
        "INSERT INTO orders(id, amount) VALUES (1, 1), (2, TRUE)",
        "INSERT INTO orders(id, amount) VALUES (1, CURRENT_TIMESTAMP)",
        "INSERT INTO orders(id, amount) SELECT 1, CAST('5' AS TEXT)",
        "INSERT INTO orders(id, amount) SELECT id, id = 2 FROM orders",
        "INSERT INTO orders(id, amount) VALUES (1, 1 + DEFAULT)",
        "VALUES (DEFAULT)",
    ] {
        assert!(bind_sql_for_dialect(sql, pg, Some(&schemas)).is_err(), "{sql}");
    }
    assert!(bind_sql_for_dialect("INSERT INTO orders(id, amount) VALUES (1, DEFAULT)", SqlDialectKind::Sqlite, Some(&schemas)).is_err());
}

#[test]
fn empty_catalog_accepts_unprobed_identifiers_while_populated_catalogs_validate() {
    for dialect in SqlDialectKind::ALL {
        for sql in [
            "SELECT id FROM missing",
            "INSERT INTO missing(id) VALUES (1)",
            "DESCRIBE missing",
        ] {
            assert!(
                bind_sql_for_dialect(sql, dialect, None).is_ok(),
                "{dialect:?}: {sql}"
            );
            assert!(
                bind_sql_for_dialect(sql, dialect, Some(&[])).is_ok(),
                "{dialect:?}: {sql} is dialect-valid against an empty catalog"
            );
        }
        assert!(bind_sql_for_dialect("SELECT 1", dialect, Some(&[])).is_ok());
    }
}

#[test]
fn show_tables_options_are_ordered_typed_and_bounded() {
    for dialect in [SqlDialectKind::Sqlite, SqlDialectKind::Postgres, SqlDialectKind::MySql] {
        assert_eq!(parse_normalized_probe_command_typed_for_dialect("show tables like 'Bob''s_%' limit 40 offset 100000;", dialect).unwrap(),
            Some(NormalizedProbeCommand::ShowTables { like_pattern: Some("Bob's_%".into()), limit: Some(40), offset: Some(100_000) }));
        for tail in ["LIKE ''", "LIKE 'x\ny'", "LIMIT 0", "LIMIT 41", "OFFSET -1", "OFFSET 100001", "OFFSET 0 LIMIT 1", "LIMIT 1; SHOW TABLES"] {
            assert!(parse_normalized_probe_command_typed_for_dialect(&format!("SHOW TABLES {tail};"), dialect).is_err(), "{dialect:?}: {tail}");
        }
        for pattern in [r"x\q", r"x\\y", r"Bob's\"] {
            let sql = format!("SHOW TABLES LIKE '{}';", pattern.replace('\'', "''"));
            assert_eq!(bind_sql_for_dialect(&sql, dialect, None).unwrap(), BoundSqlStatement::Probe(
                NormalizedProbeCommand::ShowTables { like_pattern: Some(pattern.into()), limit: None, offset: None }));
        }
        for size in [64, 65] {
            let sql = format!("SHOW TABLES LIKE '{}';", "é".repeat(size));
            assert_eq!(parse_normalized_probe_command_typed_for_dialect(&sql, dialect).is_ok(), size == 64);
        }
    }
}

#[test]
fn single_pass_binder_unifies_probe_read_write_and_cte_reachability() {
    let sc = sample_schemas();

    assert_eq!(
        bind_sql_for_dialect(
            "/* comment */ SHOW TABLES;",
            SqlDialectKind::Postgres,
            Some(&sc)
        )
        .unwrap(),
        BoundSqlStatement::Probe(NormalizedProbeCommand::ShowTables { like_pattern: None, limit: None, offset: None })
    );
    assert_eq!(
        bind_sql_for_dialect(
            "-- line comment\nSHOW TABLES;",
            SqlDialectKind::MySql,
            Some(&sc)
        )
        .unwrap(),
        BoundSqlStatement::Probe(NormalizedProbeCommand::ShowTables { like_pattern: None, limit: None, offset: None })
    );
    assert_eq!(
        bind_sql_for_dialect(
            "/* outer /* nested */ comment */",
            SqlDialectKind::Postgres,
            Some(&sc)
        ),
        Err(SqlBindError::EmptySql)
    );
    assert_eq!(
        bind_sql_for_dialect("PRAGMA table_info(orders);", SqlDialectKind::Sqlite, None),
        Err(SqlBindError::PragmaDenied)
    );

    // Unused CTE is schema-validated during the single walk, yet excluded from transitive provenance!
    let BoundSqlStatement::Read(read_unused) = bind_sql_for_dialect(
        "WITH unused AS (SELECT id FROM \"Items\") SELECT id FROM orders;",
        SqlDialectKind::Postgres,
        Some(&sc),
    )
    .unwrap() else {
        panic!("expected Read");
    };
    assert_eq!(
        read_unused.referenced_table_strings(SqlDialectKind::Postgres),
        BTreeSet::from(["orders".to_string()])
    );
    assert!(bind_sql_for_dialect(
        "WITH unused AS (SELECT ghost_col FROM \"Items\") SELECT id FROM orders;",
        SqlDialectKind::Postgres,
        Some(&sc),
    )
    .is_err());

    // Forward sibling CTE: legal on SQLite, lexical-error on Postgres & MySQL when `c2` is not a table.
    let fwd_cte = "WITH c1 AS (SELECT id FROM c2), c2 AS (SELECT id FROM orders) SELECT * FROM c1;";
    assert!(bind_sql_for_dialect(fwd_cte, SqlDialectKind::Sqlite, Some(&sc)).is_ok());
    assert!(bind_sql_for_dialect(fwd_cte, SqlDialectKind::Postgres, Some(&sc)).is_err());
    assert!(bind_sql_for_dialect(fwd_cte, SqlDialectKind::MySql, Some(&sc)).is_err());

    // Write scope probes + sqlite_* write guard strictly on SQLite:
    let BoundSqlStatement::Write(upd) = bind_sql_for_dialect(
        "UPDATE orders AS o SET amount = 42 WHERE o.id = 7;",
        SqlDialectKind::Postgres,
        Some(&sc),
    )
    .unwrap() else {
        panic!("expected Write");
    };
    assert_eq!(upd.op, SqlWriteOp::Update);
    assert_eq!(
        upd.target,
        QualifiedTableRef {
            schema: None,
            table: "orders".to_string()
        }
    );
    assert_eq!(
        upd.scope_probe,
        WriteScopeProbe::SingleTableWhere {
            alias: Some("o".to_string()),
            where_sql: Some("o.id = 7".to_string()),
        }
    );
    assert_eq!(
        bind_sql_for_dialect("DELETE FROM sqlite_audit;", SqlDialectKind::Sqlite, None),
        Err(SqlBindError::ObjectName(
            SqlObjectNameError::SystemTableNotWritable("sqlite_audit".to_string())
        ))
    );
    assert!(
        bind_sql_for_dialect("DELETE FROM sqlite_audit;", SqlDialectKind::Postgres, None).is_ok()
    );
}

#[test]
fn algebraic_bound_relation_cols_handles_correlated_ctes_joins_pg_case_and_reserved_aliases() {
    let col = |name: &str| {
        ColumnSchema::new(
            name,
            portia_sql::schema::normalize_sql_type_name("INTEGER"),
            if name == "id" {
                portia_sql::schema::ColumnConstraint::PrimaryKey
            } else {
                portia_sql::schema::ColumnConstraint::NotNull
            },
        )
    };
    let sc = vec![
        TableSchema::new("orders", vec![col("id"), col("customer_id"), col("Amount")]),
        TableSchema::new("Items", vec![col("id"), col("order_id"), col("qty")]),
        TableSchema::new("members", vec![col("id"), col("tier")]),
    ];

    // 1. Correlated subquery against outer CTE (`t.id`) and derived table (`d.id`) passes cleanly!
    for dialect in SqlDialectKind::ALL {
        let corr_cte = "WITH t AS (SELECT id FROM orders) SELECT t.id FROM t WHERE EXISTS (SELECT 1 FROM members m WHERE m.id = t.id);";
        assert!(
            bind_sql_for_dialect(corr_cte, dialect, Some(&sc)).is_ok(),
            "correlated outer CTE failed on {dialect}"
        );
        let corr_derived = "SELECT d.id FROM (SELECT id FROM orders) AS d WHERE EXISTS (SELECT 1 FROM members m WHERE m.id = d.id);";
        assert!(
            bind_sql_for_dialect(corr_derived, dialect, Some(&sc)).is_ok(),
            "correlated outer derived table failed on {dialect}"
        );

        // 2. Joining physical base table with a CTE STILL validates physical columns & reserved keywords!
        let bad_join_cte =
            "WITH c AS (SELECT * FROM members) SELECT \"Items\".bogus FROM \"Items\" JOIN c ON \"Items\".id = c.id;";
        assert!(
            bind_sql_for_dialect(bad_join_cte, dialect, Some(&sc)).is_err(),
            "expected physical `\"Items\".bogus` joined with CTE to fail on {dialect}"
        );
        let bad_cte_col =
            "WITH c AS (SELECT id FROM members) SELECT c.bogus FROM \"Items\" JOIN c ON \"Items\".id = c.id;";
        assert!(
            bind_sql_for_dialect(bad_cte_col, dialect, Some(&sc)).is_err(),
            "expected `c.bogus` on known-column CTE to fail on {dialect}"
        );
        let bad_reserved_with_cte =
            "WITH c AS (SELECT * FROM members) SELECT order FROM \"Items\" JOIN c ON \"Items\".id = c.id;";
        assert!(
            bind_sql_for_dialect(bad_reserved_with_cte, dialect, Some(&sc)).is_err(),
            "expected unquoted reserved keyword with CTE in scope to fail on {dialect}"
        );

        // 3. SelectItem::ExprWithAlias rejects unquoted reserved keywords!
        let bad_select_alias = "SELECT id AS order FROM members;";
        assert!(
            bind_sql_for_dialect(bad_select_alias, dialect, Some(&sc)).is_err(),
            "expected unquoted `AS order` alias to fail on {dialect}"
        );
        let ok_quoted_alias = "SELECT id AS \"order\" FROM members;";
        assert!(bind_sql_for_dialect(ok_quoted_alias, dialect, Some(&sc)).is_ok());
    }

    // 4. Postgres column case rules (`unquoted -> lowercase`, `quoted -> exact case`) vs SQLite/MySQL case-insensitive!
    assert!(
        bind_sql_for_dialect(
            "SELECT amount FROM orders;",
            SqlDialectKind::Postgres,
            Some(&sc)
        )
        .is_err(),
        "Postgres unquoted `amount` folds lowercase and must not match mixed-case `\"Amount\"`"
    );
    assert!(
        bind_sql_for_dialect(
            "SELECT \"Amount\" FROM orders;",
            SqlDialectKind::Postgres,
            Some(&sc)
        )
        .is_ok(),
        "Postgres quoted `\"Amount\"` must match exact `Amount`"
    );
    assert!(
        bind_sql_for_dialect(
            "SELECT \"ID\" FROM orders;",
            SqlDialectKind::Postgres,
            Some(&sc)
        )
        .is_err(),
        "Postgres quoted `\"ID\"` must not match lowercase `id`"
    );
    assert!(
        bind_sql_for_dialect(
            "SELECT ID FROM orders;",
            SqlDialectKind::Postgres,
            Some(&sc)
        )
        .is_ok(),
        "Postgres unquoted `ID` folds to `id` and must match `id`"
    );
    for ci_dialect in [SqlDialectKind::Sqlite, SqlDialectKind::MySql] {
        assert!(
            bind_sql_for_dialect("SELECT amount, \"ID\" FROM orders;", ci_dialect, Some(&sc))
                .is_ok(),
            "{ci_dialect} columns are case-insensitive"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn prop_single_pass_binder_preserves_unused_cte_exclusion_across_dialects(
        dialect_idx in 0usize..3,
        include_used_cte in any::<bool>(),
        amount_lit in 1i64..10_000,
    ) {
        let dialect = SqlDialectKind::ALL[dialect_idx];
        let sc = sample_schemas();
        let sql = if include_used_cte {
            format!(
                "WITH unused_cte AS (SELECT id FROM \"Items\"), used_cte AS (SELECT id FROM orders WHERE amount > {amount_lit}) SELECT * FROM used_cte;"
            )
        } else {
            format!(
                "WITH unused_cte AS (SELECT id FROM \"Items\") SELECT id FROM orders WHERE amount = {amount_lit};"
            )
        };
        let BoundSqlStatement::Read(bound) = bind_sql_for_dialect(&sql, dialect, Some(&sc)).unwrap() else {
            panic!("expected BoundSqlStatement::Read");
        };
        prop_assert_eq!(
            bound.referenced_tables,
            BTreeSet::from([TableName::for_dialect("orders", dialect)])
        );
    }
}

#[test]
fn physical_columns_keep_wildcards_distinct_and_discard_unused_ctes() {
    let dialect = SqlDialectKind::Postgres;
    let schemas = sample_schemas();
    let table = TableName::for_dialect("orders", dialect);
    let BoundSqlStatement::Read(read) = bind_sql_for_dialect(
        "WITH unused AS (SELECT legacy_code FROM items) SELECT o.* FROM orders o WHERE o.amount > 4",
        dialect, Some(&schemas)).unwrap() else { panic!("expected read") };
    assert_eq!(
        read.column_refs,
        BTreeSet::from([
            (table.clone(), None),
            (table.clone(), Some("amount".into()))
        ])
    );
    let BoundSqlStatement::Write(write) = bind_sql_for_dialect(
        "INSERT INTO orders (id, amount) VALUES (1, 4)",
        dialect,
        Some(&schemas),
    )
    .unwrap() else {
        panic!("expected write")
    };
    let insert = write.insert_columns.unwrap();
    assert_eq!(insert.target_table, table);
    assert_eq!(
        insert.explicit_columns,
        BTreeSet::from(["id".into(), "amount".into()])
    );
}

#[test]
fn with_dml_classification_and_derived_wildcards_keep_physical_lineage() {
    let dialect = SqlDialectKind::Sqlite;
    let schemas = sample_schemas();
    let orders = TableName::for_dialect("orders", dialect);
    for (body, op) in [
        (
            "UPDATE orders SET amount=0 WHERE id IN (SELECT k FROM c)",
            SqlWriteOp::Update,
        ),
        (
            "DELETE FROM orders WHERE id IN (SELECT k FROM c)",
            SqlWriteOp::Delete,
        ),
        (
            "INSERT INTO orders (id) SELECT k FROM c",
            SqlWriteOp::Insert,
        ),
    ] {
        let sql = format!("WITH c AS (SELECT customer_id AS k FROM orders) {body}");
        let BoundSqlStatement::Write(bound) =
            bind_sql_for_dialect(&sql, dialect, Some(&schemas)).unwrap()
        else {
            panic!()
        };
        assert_eq!(bound.op, op);
        assert!(bound
            .column_refs
            .contains(&(orders.clone(), Some("customer_id".into()))));
    }
    let BoundSqlStatement::Read(bound) = bind_sql_for_dialect(
        "WITH c AS (SELECT * FROM orders) SELECT customer_id FROM c",
        dialect,
        Some(&schemas),
    )
    .unwrap() else {
        panic!()
    };
    assert!(bound
        .column_refs
        .contains(&(orders, Some("customer_id".into()))));
    let sql = "INSERT OR REPLACE INTO orders (id) VALUES (1)";
    assert!(bind_sql_for_dialect(sql, dialect, Some(&schemas)).is_err());
    let BoundSqlStatement::Write(bound) =
        portia_sql::inspect_sql_for_dialect(sql, dialect, Some(&schemas)).unwrap()
    else {
        panic!()
    };
    assert!(
        bound
            .insert_columns
            .unwrap()
            .has_destructive_conflict_clause
    );
}

#[test]
fn returning_resolves_target_columns_ctes_and_wildcards() {
    let dialect = SqlDialectKind::Postgres;
    let schemas = sample_schemas();
    let orders = TableName::for_dialect("orders", dialect);
    let items = TableName::for_dialect("items", dialect);
    for dml in [
        "INSERT INTO orders AS o (id) VALUES (1)",
        "UPDATE orders AS o SET id = 1",
        "DELETE FROM orders AS o WHERE id = 1",
    ] {
        let sql = format!(
            "WITH lookup AS (SELECT legacy_code FROM items) {dml} RETURNING o.amount + (SELECT legacy_code FROM lookup) AS total, o.*"
        );
        let BoundSqlStatement::Write(write) =
            bind_sql_for_dialect(&sql, dialect, Some(&schemas)).unwrap()
        else {
            panic!("expected write")
        };
        assert_eq!(
            write.column_refs,
            BTreeSet::from([
                (orders.clone(), Some("id".into())),
                (orders.clone(), Some("amount".into())),
                (orders.clone(), None),
                (items.clone(), Some("legacy_code".into())),
            ])
        );
        assert!(write.referenced_tables.contains(&items));
    }
}

#[test]
fn positional_insert_records_writable_targets_without_claiming_explicit_columns() {
    let db =
        portia_sql::SqlxMultiDbBackend::open_with_mode(portia_sql::DbTarget::SqliteMemory, false).unwrap();
    db.execute_raw_setup("CREATE TABLE amounts(id INTEGER, doubled INTEGER AS (amount * 2), amount INTEGER DEFAULT 5)").unwrap();
    let schemas = db.discover_schemas_metadata().unwrap();
    let dialect = db.dialect();
    let table = TableName::for_dialect("amounts", dialect);
    for (clause, expected) in [
        (
            "VALUES (1, 4)",
            BTreeSet::from([
                (table.clone(), Some("id".into())),
                (table.clone(), Some("amount".into())),
            ]),
        ),
        (
            "SELECT 1, 4",
            BTreeSet::from([
                (table.clone(), Some("id".into())),
                (table.clone(), Some("amount".into())),
            ]),
        ),
        ("DEFAULT VALUES", BTreeSet::new()),
    ] {
        let sql = format!("INSERT INTO amounts {clause}");
        let BoundSqlStatement::Write(write) =
            bind_sql_for_dialect(&sql, dialect, Some(&schemas)).unwrap()
        else {
            panic!("expected write")
        };
        assert_eq!(write.column_refs, expected);
        assert!(write.insert_columns.unwrap().explicit_columns.is_empty());
    }
}

#[test]
fn insert_binds_every_required_catalog_key_before_requesting_consent() {
    let db =
        portia_sql::SqlxMultiDbBackend::open_with_mode(portia_sql::DbTarget::SqliteMemory, false).unwrap();
    for ddl in [
        "CREATE TABLE pairs(a TEXT, b TEXT, c TEXT, d TEXT, e TEXT, issued INTEGER DEFAULT 1, PRIMARY KEY(a,b,c,d,e,issued)) WITHOUT ROWID",
        "CREATE TABLE legacy(key TEXT PRIMARY KEY, label TEXT)",
        "CREATE TABLE automatic(id INTEGER PRIMARY KEY, label TEXT)",
    ] {
        db.execute_raw_setup(ddl).unwrap();
    }
    let schemas = db.discover_schemas_metadata().unwrap();
    let bind = |sql: &str| bind_sql_for_dialect(sql, db.dialect(), Some(&schemas));
    for (missing, sql) in [
        ("d", "INSERT INTO pairs(a,b,c,e) VALUES ('a','b','c','e')"),
        ("e", "INSERT INTO pairs(a,b,c,d) SELECT 'a','b','c','d'"),
        ("a, b, c, d, e", "INSERT INTO pairs DEFAULT VALUES"),
    ] {
        let error = bind(sql).unwrap_err().to_string();
        assert!(error.ends_with(&format!("primary-key columns: {missing}")), "{sql}: {error}");
    }
    for sql in [
        "INSERT INTO pairs(E,c,b,d,a) VALUES ('e','c','b','d','a')",
        "INSERT INTO legacy(label) VALUES ('l')",
        "INSERT INTO automatic(label) VALUES ('a')",
    ] {
        assert!(bind(sql).is_ok(), "{sql}");
    }
}

#[test]
fn physical_source_multiplicity_and_cte_names_follow_select_scope() {
    let events = TableSchema::new(
        "events",
        vec![ColumnSchema::new(
            "acct_id",
            portia_sql::schema::CanonicalSqlType::Integer,
            portia_sql::schema::ColumnConstraint::NotNull,
        )],
    );
    for width in [2, 15, 25, 70] {
        let mut schemas = vec![
            events.clone(),
            TableSchema::new("accounts", events.columns.clone()),
        ];
        schemas
            .extend((2..width).map(|i| TableSchema::new(format!("t{i}"), events.columns.clone())));
        for dialect in SqlDialectKind::ALL {
            let pair = "SELECT e1.acct_id FROM events e1 JOIN events e2 ON e1.acct_id=e2.acct_id";
            for (sql, accept) in [
                (pair.to_owned(), true),
                (
                    format!("{pair} JOIN accounts a ON a.acct_id=e2.acct_id"),
                    true,
                ),
                (
                    format!(
                        "{pair} WHERE EXISTS (SELECT 1 FROM events e3 WHERE e3.acct_id=e2.acct_id)"
                    ),
                    true,
                ),
                (
                    format!("{pair} JOIN events e3 ON e3.acct_id=e2.acct_id"),
                    false,
                ),
                (
                    "SELECT * FROM events JOIN events e2 ON 1=1 JOIN events e3 ON 1=1".into(),
                    false,
                ),
                (format!("WITH q AS ({pair}) SELECT * FROM q"), true),
                (
                    format!("WITH q AS ({pair} JOIN events e3 ON 1=1) SELECT * FROM q"),
                    false,
                ),
                (
                    format!("SELECT * FROM accounts WHERE EXISTS ({pair})"),
                    true,
                ),
                (
                    format!("SELECT * FROM accounts WHERE EXISTS ({pair} JOIN events e3 ON 1=1)"),
                    false,
                ),
                (
                    "WITH events AS (SELECT acct_id FROM accounts) SELECT * FROM events".into(),
                    false,
                ),
                (
                    "WITH summary AS (SELECT acct_id FROM accounts) SELECT * FROM summary".into(),
                    true,
                ),
            ] {
                let result = bind_sql_for_dialect(&sql, dialect, Some(&schemas));
                if accept {
                    result.unwrap_or_else(|err| panic!("{width} {dialect}: {sql}: {err}"));
                } else {
                    let error = result.unwrap_err();
                    let expected = if sql.starts_with("WITH events") {
                        "shadows physical table"
                    } else {
                        "more than twice"
                    };
                    assert!(
                        matches!(error, SqlBindError::Schema(ref detail) if detail.contains(expected)),
                        "{width} {dialect}: {sql}: {error}"
                    );
                }
            }
            if matches!(dialect, SqlDialectKind::Postgres | SqlDialectKind::Sqlite) {
                let sql = "WITH EVENTS AS (SELECT acct_id FROM accounts) SELECT * FROM EVENTS";
                let error = bind_sql_for_dialect(sql, dialect, Some(&schemas)).unwrap_err();
                assert!(
                    matches!(error, SqlBindError::Schema(ref detail) if detail.contains("shadows physical table")),
                    "{width} {dialect}: {sql}: {error}"
                );
            }
        }
    }
}
