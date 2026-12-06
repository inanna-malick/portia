use super::*;

#[test]
fn window_tie_ranks_cover_the_returned_page() {
    let (sqlite, _) = setup_fixture(SchemaProfile::GuardedMixed);
    sqlite
        .execute_raw_setup("INSERT INTO events VALUES (12, 2, -2, 'another');")
        .unwrap();
    for (sql, expected) in [
        ("SELECT ROW_NUMBER() OVER (ORDER BY ev_id) AS ev_id FROM events ORDER BY ev_id;", vec![1, 2, 3]),
        ("SELECT ROW_NUMBER() OVER (ORDER BY ev_id) AS ev_id FROM events ORDER BY ev_id DESC LIMIT 2 OFFSET 1;", vec![1, 2]),
        ("SELECT ROW_NUMBER() OVER (ORDER BY ev_id) AS number FROM events ORDER BY acct_id LIMIT 2 OFFSET 1;", vec![1, 1]),
        ("SELECT DISTINCT DENSE_RANK() OVER (ORDER BY acct_id) AS tier FROM events ORDER BY tier LIMIT 2 OFFSET 1;", vec![1]),
        ("SELECT DISTINCT DENSE_RANK() OVER (ORDER BY acct_id) AS tier FROM events ORDER BY DENSE_RANK() OVER (ORDER BY acct_id) DESC;", vec![1, 2]),
        ("SELECT DISTINCT DENSE_RANK() OVER (ORDER BY acct_id) AS tier, acct_id AS account FROM events ORDER BY -(acct_id + 1);", vec![1, 2]),
        ("SELECT events.*, ROW_NUMBER() OVER (ORDER BY ev_id) AS number FROM events ORDER BY acct_id, 5 DESC;", vec![1, 2, 3]),
    ] {
        assert_eq!(portia_sql::reference_order_ranks(&sqlite, sql).unwrap(), expected, "{sql}");
    }
    let sql = "SELECT DISTINCT DENSE_RANK() OVER (ORDER BY acct_id) AS tier FROM events ORDER BY ev_id LIMIT 2 OFFSET 1;";
    assert_eq!(
        sqlite
            .query_readonly(sql, Default::default(), None)
            .unwrap()
            .rows
            .len(),
        1
    );
    assert!(
        matches!(portia_sql::reference_order_ranks(&sqlite, sql), Err(portia_sql::EngineError::Backend(detail)) if detail.contains("SELECT DISTINCT") && detail.contains("ev_id"))
    );
}

#[test]
fn analytical_output_types_and_having_use_the_bound_query_scope() {
    let (_, schemas) = setup_fixture(SchemaProfile::GuardedMixed);
    let pg = SqlDialectKind::Postgres;
    for function in ["LAG", "LEAD"] {
        let prefix = format!("WITH q AS (SELECT {function}(NULL, 1, a.is_active) OVER (ORDER BY a.acct_id) AS flag FROM accounts a)");
        bind_sql_for_dialect(
            &format!("{prefix} SELECT q.flag FROM q WHERE q.flag;"),
            pg,
            Some(&schemas),
        )
        .unwrap();
        let error = bind_sql_for_dialect(
            &format!("{prefix} SELECT SUM(q.flag) FROM q;"),
            pg,
            Some(&schemas),
        )
        .unwrap_err();
        assert!(error.to_string().contains("BOOLEAN"), "{error}");
    }
    let prefix = "WITH q AS (SELECT ('x') AS flag FROM accounts)";
    bind_sql_for_dialect(
        &format!("{prefix} SELECT q.flag FROM q WHERE q.flag = 'x';"),
        pg,
        Some(&schemas),
    )
    .unwrap();
    assert!(bind_sql_for_dialect(
        &format!("{prefix} SELECT q.flag FROM q WHERE q.flag;"),
        pg,
        Some(&schemas)
    )
    .is_err());
    for dialect in SqlDialectKind::ALL {
        for snapshot in [None, Some(schemas.as_slice())] {
            let base = "SELECT acct_id FROM events GROUP BY acct_id HAVING";
            bind_sql_for_dialect(&format!("{base} COUNT(*) > 1;"), dialect, snapshot).unwrap();
            let error =
                bind_sql_for_dialect(&format!("{base} COUNT(*) OVER () > 1;"), dialect, snapshot)
                    .unwrap_err();
            assert!(error.to_string().contains("HAVING"), "{error}");
        }
    }
}

#[test]
fn using_view_wildcards_merge_only_unqualified_keys() {
    let (sqlite, _) = setup_fixture(SchemaProfile::GuardedMixed);
    sqlite.execute_raw_setup("CREATE VIEW joined AS WITH lhs AS (SELECT 1 AS id, 2 AS count_value), rhs AS (SELECT 1 AS ID, 'ok' AS payload) SELECT * FROM lhs JOIN rhs USING (id);\nCREATE VIEW qualified AS WITH lhs AS (SELECT 1 AS id), rhs AS (SELECT 1 AS ID, 'ok' AS payload) SELECT rhs.* FROM lhs JOIN rhs USING (id);").unwrap();
    let schemas = sqlite.discover_schemas().unwrap();
    for (view_name, expected) in [
        (
            "joined",
            vec![
                CanonicalSqlType::Integer,
                CanonicalSqlType::Integer,
                CanonicalSqlType::Text,
            ],
        ),
        (
            "qualified",
            vec![CanonicalSqlType::Integer, CanonicalSqlType::Text],
        ),
    ] {
        let view = schemas
            .iter()
            .find(|schema| schema.table_name == view_name)
            .unwrap();
        assert_eq!(
            view.columns
                .iter()
                .map(|column| column.col_type)
                .collect::<Vec<_>>(),
            expected,
            "{view_name}"
        );
    }
}

#[test]
fn missing_column_hints_are_quoted_and_bounded() {
    let (_, schemas) = setup_fixture(SchemaProfile::GuardedMixed);
    let long = "z".repeat(160);
    let sql = format!(
        r#"WITH q AS (SELECT ev_id AS "a""b", ev_id AS "{long}" FROM events) SELECT q.nope FROM q;"#
    );
    let error = bind_sql_for_dialect(&sql, SqlDialectKind::Sqlite, Some(&schemas))
        .unwrap_err()
        .to_string();
    assert!(error.contains("Unknown column"), "{error}");
    let (_, hint) = error.split_once("; available: ").unwrap();
    assert_eq!(hint, r#""q"."a""b""#);
    let self_referential = "WITH events AS (SELECT ev_id FROM events) SELECT * FROM events;";
    for (catalog, expected) in [
        (Some(schemas.as_slice()), "CTE `events` shadows physical table"),
        (None, "Circular non-recursive CTE reference: events -> events"),
    ] {
        let error = bind_sql_for_dialect(self_referential, SqlDialectKind::Sqlite, catalog)
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{error}");
    }
}

#[test]
fn analytical_read_rust_specialization_budget() {
    use portia_sql::ReadGrammarTier::{AnalyticalWithCteAndAliases, StrictContextFree};
    use std::time::{Duration, Instant};

    let (_, schemas) = setup_fixture(SchemaProfile::GuardedMixed);
    let debug_scale = if cfg!(debug_assertions) { 8 } else { 1 };
    for (tier, release_budget_ms) in [(StrictContextFree, 5), (AnalyticalWithCteAndAliases, 10)] {
        let budget_ms = release_budget_ms * debug_scale;
        let mut samples = [Duration::ZERO; 5];
        for sample in &mut samples {
            let started = Instant::now();
            let grammar = portia_sql::specialize_portable_lark_for_schemas_with_tier(
                &schemas,
                "start: select_stmt",
                Mode::Read,
                SqlDialectKind::Sqlite,
                &[],
                None,
                tier,
            );
            *sample = started.elapsed();
            assert!(matches!(grammar, GrammarCartridgeSpec::LarkGrammar(_)));
        }
        eprintln!("{tier:?} cold Rust specializations in call order: {samples:?}");
        samples.sort_unstable();
        assert!(
            samples[2] < Duration::from_millis(budget_ms),
            "{tier:?}: {samples:?}"
        );
    }
}

#[test]
fn analytical_read_projections_bind_and_execute() {
    use portia_sql::ReadGrammarTier::{AnalyticalWithCteAndAliases, StrictContextFree};
    let (conn, schemas) = setup_fixture(SchemaProfile::GuardedMixed);
    let ctes = "WITH scored AS (SELECT e.acct_id, CASE WHEN e.delta > 0 THEN 1 ELSE 0 END AS positive, ROW_NUMBER() OVER (PARTITION BY e.acct_id ORDER BY e.ev_id) AS rn FROM events e), top_rows AS (SELECT s.acct_id, s.positive FROM scored AS s WHERE s.rn = 1) SELECT t.positive FROM top_rows t JOIN accounts a ON t.acct_id = a.acct_id ORDER BY a.acct_id;";
    for tier in [StrictContextFree, AnalyticalWithCteAndAliases] {
        let verifier = analytical_read_verifier(&schemas, SqlDialectKind::Sqlite, tier);
        let accepts = |sql| verifier.verify_string_greedy(sql).unwrap().is_accepted();
        for sql in [
            "SELECT SUM(CASE WHEN delta > 0 THEN 1 ELSE 0 END) FROM events;",
            "SELECT CASE delta WHEN 0 THEN 0 ELSE 1 END FROM events ORDER BY CASE WHEN delta < 0 THEN 2 ELSE 3 END;",
            "SELECT acct_id, RANK() OVER (ORDER BY ev_id), DENSE_RANK() OVER (ORDER BY ev_id DESC) FROM events;",
            "SELECT COUNT(*) OVER (), SUM(delta) OVER (PARTITION BY acct_id), ROW_NUMBER() OVER (PARTITION BY acct_id ORDER BY ev_id) FROM events;",
            "SELECT LAG(delta) OVER (ORDER BY ev_id), LEAD(delta, 1, 0) OVER (ORDER BY ev_id) FROM events;",
            "SELECT acct_id, COUNT(*), ROW_NUMBER() OVER (ORDER BY acct_id) FROM events GROUP BY acct_id;",
            "SELECT acct_id, ROW_NUMBER() OVER (ORDER BY acct_id), SUM(delta) FROM events GROUP BY acct_id;",
            "SELECT DATE('2024-02-29'), DATETIME('2024-02-29'), STRFTIME('%Y', '2024-02-29'), JSON_EXTRACT('{\"k\":7}', '$.k') FROM events;",
            "SELECT ev_id FROM events WHERE EXISTS (SELECT ev_id, acct_id FROM events);",
            "SELECT ev_id FROM events WHERE EXISTS (SELECT * FROM events);",
            "SELECT ev_id FROM events WHERE ev_id IN (SELECT MAX(ev_id) FROM events);",
            "SELECT CASE WHEN SUM(delta) < (SELECT COUNT(*) FROM accounts) THEN SUM(delta) ELSE (SELECT COUNT(*) FROM accounts) END FROM events;",
            "SELECT SUM(events.delta * (SELECT accounts.acct_id FROM accounts WHERE accounts.acct_id = events.acct_id ORDER BY accounts.acct_id DESC LIMIT 1)) FROM events;",
            "SELECT ev_id FROM events WHERE ev_id > 0 AND ev_id < 10 AND delta IS NOT NULL AND delta <> 8 AND delta < 30 AND acct_id IS NOT NULL AND acct_id > 0;",
        ] {
            assert!(accepts(sql), "{tier:?}: {sql}");
            assert!(matches!(bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)), Ok(BoundSqlStatement::Read(_))), "{sql}");
            conn.query_readonly(sql, SqlQueryBudget::default(), None).unwrap();
        }
        for sql in [
            "SELECT ROW_NUMBER() OVER () FROM events;",
            "SELECT ev_id FROM events WHERE ev_id IN (SELECT * FROM events);",
            "SELECT ev_id FROM events WHERE ev_id NOT IN (SELECT events.* FROM events);",
            "SELECT ev_id FROM events WHERE ev_id IN (SELECT ev_id, acct_id FROM events);",
            "SELECT CASE WHEN SUM(delta) < (SELECT * FROM accounts) THEN SUM(delta) END FROM events;",
            "SELECT SUM(events.delta * (SELECT accounts.acct_id, accounts.label FROM accounts)) FROM events;",
            "SELECT (SELECT x.delta FROM events x ORDER BY x.invented LIMIT 1) FROM accounts;",
            "SELECT RANK() OVER (PARTITION BY acct_id) FROM events;",
            "SELECT delta FROM events WHERE RANK() OVER (ORDER BY ev_id) = 1;",
            "SELECT delta FROM events GROUP BY RANK() OVER (ORDER BY ev_id);",
            "SELECT delta FROM events GROUP BY delta HAVING COUNT(*) OVER () > 0;",
            "SELECT COUNT(ROW_NUMBER() OVER (ORDER BY ev_id)) OVER () FROM events;",
            "SELECT x.delta AS a FROM events AS x WHERE x.invented = 1;",
            "SELECT a.delta + 1 AS adjusted FROM events AS a ORDER BY a.adjusted + 1;",
            "SELECT a.invented + 1 AS adjusted FROM events AS a ORDER BY adjusted + 1;",
            "WITH q AS (SELECT SUM(delta) FROM events) SELECT * FROM q;",
            "WITH q AS (UPDATE events SET delta = 0) SELECT * FROM q;",
            "WITH q AS (SELECT delta FROM events) DELETE FROM events;",
            "INSERT INTO events (delta) VALUES (0);",
        ] {
            assert!(!accepts(sql), "{tier:?}: {sql}");
        }
        // Training wheels off: a relation that discovery never disclosed is a legal
        // identifier, so these statements leave the mask to the database.
        for sql in [
            "SELECT x.delta AS a FROM events AS x WHERE x.ev_id > 0;",
            "SELECT a.delta + 1 AS adjusted FROM events AS a ORDER BY adjusted + 1;",
            "WITH q AS(SELECT delta AS fresh FROM events) SELECT q.fresh FROM q;",
            ctes,
        ] {
            let verdict = verifier.verify_string_greedy(sql).unwrap();
            assert_eq!(
                verdict.is_accepted(),
                tier == AnalyticalWithCteAndAliases,
                "{tier:?}: {sql}: {verdict:?}"
            );
            if tier == AnalyticalWithCteAndAliases {
                bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)).unwrap();
                conn.query_readonly(sql, SqlQueryBudget::default(), None)
                    .unwrap();
            }
        }
    }
    let rows = conn
        .query_readonly(ctes, SqlQueryBudget::default(), None)
        .unwrap()
        .rows;
    assert_eq!(serde_json::json!(rows), serde_json::json!([[1], [0]]));
    for sql in [
        "WITH q AS (SELECT COUNT(*) AS n FROM events) SELECT q.missing FROM q;",
        "SELECT a.delta FROM events e;",
        "SELECT ROW_NUMBER() OVER (PARTITION BY missing ORDER BY ev_id) FROM events;",
    ] {
        assert!(
            bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)).is_err(),
            "{sql}"
        );
    }
}

#[test]
fn analytical_read_dialect_functions() {
    let (_, schemas) = setup_fixture(SchemaProfile::GuardedMixed);
    for dialect in [
        SqlDialectKind::Sqlite,
        SqlDialectKind::MySql,
        SqlDialectKind::Postgres,
    ] {
        let verifier = analytical_read_verifier(
            &schemas,
            dialect,
            portia_sql::ReadGrammarTier::StrictContextFree,
        );
        for (sql, valid) in [
            (
                "SELECT SUM(CASE WHEN is_active THEN 1 ELSE 0 END) FROM accounts;",
                true,
            ),
            (
                "SELECT STRFTIME('%Y', '2024-02-29') FROM events;",
                dialect == SqlDialectKind::Sqlite,
            ),
            (
                "SELECT DATETIME('2024-02-29') FROM events;",
                dialect == SqlDialectKind::Sqlite,
            ),
            (
                "SELECT JSON_EXTRACT(note, '$.k') FROM events;",
                dialect != SqlDialectKind::Postgres,
            ),
            (
                "SELECT DATE_TRUNC('day', CURRENT_TIMESTAMP) FROM events;",
                dialect == SqlDialectKind::Postgres,
            ),
            (
                "SELECT EXTRACT(YEAR FROM CURRENT_TIMESTAMP) FROM events;",
                dialect == SqlDialectKind::Postgres,
            ),
        ] {
            assert_eq!(
                verifier.verify_string_greedy(sql).unwrap().is_accepted(),
                valid,
                "{dialect:?}: {sql}"
            );
            if valid {
                assert!(
                    bind_sql_for_dialect(sql, dialect, Some(&schemas)).is_ok(),
                    "{sql}"
                );
            }
        }
    }
}

#[test]
fn analytical_read_postgres_checks_resolved_alias_and_window_types() {
    use portia_sql::ReadGrammarTier::{AnalyticalWithCteAndAliases, StrictContextFree};
    let (sqlite, schemas) = setup_fixture(SchemaProfile::GuardedMixed);
    let pg = SqlDialectKind::Postgres;
    let analytical = analytical_read_verifier(&schemas, pg, AnalyticalWithCteAndAliases);
    let strict = analytical_read_verifier(&schemas, pg, StrictContextFree);
    for sql in [
        "SELECT DATE(accounts.is_active) FROM accounts;",
        "SELECT DATE_TRUNC('day', is_active) FROM accounts;",
        "SELECT EXTRACT(YEAR FROM is_active) FROM accounts;",
    ] {
        assert!(
            !strict.verify_string_greedy(sql).unwrap().is_accepted(),
            "{sql}"
        );
    }
    for sql in [
        "SELECT COUNT(a.is_active) OVER () FROM accounts a WHERE a.is_active;",
        "WITH q AS (SELECT a.is_active AS flag, a.acct_id FROM accounts AS a) SELECT SUM(q.acct_id) OVER () FROM q WHERE q.flag;",
        "WITH q AS (SELECT CASE WHEN a.is_active THEN 1 ELSE 0 END AS n FROM accounts a), r AS (SELECT q.n FROM q) SELECT AVG(r.n) OVER () FROM r;",
        "WITH q AS (SELECT CURRENT_TIMESTAMP AS observed FROM accounts) SELECT DATE_TRUNC('day', q.observed) FROM q;",
    ] {
        assert!(analytical.verify_string_greedy(sql).unwrap().is_accepted(), "{sql}");
        assert!(matches!(bind_sql_for_dialect(sql, pg, Some(&schemas)), Ok(BoundSqlStatement::Read(_))), "{sql}");
    }
    // Direct alias operands retain their disclosed catalog types. Computed CTE
    // outputs and predicate result kinds are resolved by the AST binder.
    for (sql, context, mask_accepts) in [
        ("SELECT SUM(a.is_active) OVER () FROM accounts a;", "SUM", false),
        ("SELECT DATE_TRUNC('day', a.is_active) FROM accounts a;", "DATE_TRUNC", false),
        ("SELECT a.acct_id FROM accounts a WHERE a.acct_id;", "WHERE", true),
        ("WITH q AS (SELECT a.is_active AS flag FROM accounts a) SELECT AVG(q.flag) FROM q;", "AVG", true),
        ("WITH q AS (SELECT CASE WHEN a.acct_id > 0 THEN TRUE ELSE FALSE END AS flag FROM accounts a) SELECT SUM(q.flag) OVER () FROM q;", "SUM", true),
        ("WITH q AS (SELECT LAG(a.is_active) OVER (ORDER BY a.acct_id) AS flag FROM accounts a) SELECT DATE(q.flag) FROM q;", "DATE", true),
        ("WITH q AS (SELECT COUNT(*) AS n FROM accounts) SELECT q.n FROM q WHERE q.n;", "WHERE", true),
        ("SELECT a.acct_id FROM accounts a WHERE a.is_active = a.acct_id;", "=", false),
        ("WITH q AS (SELECT CASE WHEN a.acct_id > 0 THEN a.is_active ELSE 0 END AS flag FROM accounts a) SELECT q.flag FROM q;", "CASE result", true),
    ] {
        assert_eq!(analytical.verify_string_greedy(sql).unwrap().is_accepted(), mask_accepts, "{sql}");
        let err = bind_sql_for_dialect(sql, pg, Some(&schemas)).unwrap_err();
        assert!(matches!(err, portia_sql::SqlBindError::Schema(ref msg) if msg.contains(context) && msg.contains("BOOLEAN")), "{sql}: {err}");
    }
    for sql in [
        "SELECT SUM(a.is_active) OVER () FROM accounts a;",
        "WITH q AS (SELECT a.is_active AS flag FROM accounts a) SELECT AVG(q.flag) FROM q;",
    ] {
        bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)).unwrap();
        sqlite
            .query_readonly(sql, SqlQueryBudget::default(), None)
            .unwrap();
    }
}

#[test]
fn analytical_read_sqlite_reachable_ctes_and_lexical_names() {
    let (sqlite, schemas) = setup_fixture(SchemaProfile::GuardedMixed);
    let bind = |sql| bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas));
    for sql in [
        "WITH a AS (SELECT acct_id FROM b JOIN events AS e ON b.event_id = e.ev_id), b AS (SELECT ev_id AS event_id FROM events) SELECT acct_id FROM a ORDER BY acct_id;",
        "WITH a AS (WITH unused AS (SELECT b.acct_id FROM b) SELECT acct_id FROM accounts), b AS (SELECT acct_id FROM a) SELECT acct_id FROM b ORDER BY acct_id;",
        "WITH a AS (WITH used AS (SELECT b.acct_id FROM b) SELECT used.acct_id FROM used), b AS (SELECT acct_id FROM accounts) SELECT a.acct_id FROM a ORDER BY a.acct_id;",
        "WITH q AS (SELECT ev_id FROM events), r AS (WITH q AS (SELECT acct_id FROM accounts) SELECT acct_id FROM q) SELECT acct_id FROM r ORDER BY acct_id;",
    ] {
        bind(sql).unwrap();
        let rows = sqlite.query_readonly(sql, SqlQueryBudget::default(), None).unwrap().rows;
        assert_eq!(serde_json::json!(rows), serde_json::json!([[1], [2]]), "{sql}");
    }
    for (sql, detail) in [
        ("WITH a AS (SELECT * FROM b), b AS (SELECT * FROM a) SELECT * FROM a;", "a -> b -> a; remove a dependency"),
        ("WITH q AS (SELECT COUNT(*) AS cnt FROM events) SELECT q.count FROM q;", r#"available: "q"."cnt""#),
        ("WITH q AS (SELECT acct_id FROM accounts), \"Q\" AS (SELECT ev_id FROM events) SELECT * FROM q;", "Duplicate CTE"),
        ("WITH a AS (WITH used AS (SELECT b.missing FROM b) SELECT * FROM used), b AS (SELECT acct_id FROM accounts) SELECT * FROM a;", "missing"),
    ] {
        assert!(matches!(bind(sql), Err(portia_sql::SqlBindError::Schema(msg)) if msg.contains(detail)), "{sql}");
        assert!(sqlite.query_readonly(sql, SqlQueryBudget::default(), None).is_err(), "{sql}");
    }
}

#[test]
fn analytical_read_sqlite_view_result_types() {
    let (sqlite, _) = setup_fixture(SchemaProfile::GuardedMixed);
    sqlite.execute_raw_setup("CREATE VIEW flags AS SELECT LAG(a.is_active) OVER (ORDER BY a.acct_id) AS previous_flag, CASE WHEN a.acct_id > 0 THEN a.is_active END AS flag, DATE('2025-01-01') AS day_text FROM accounts a;").unwrap();
    let schemas = sqlite.discover_schemas().unwrap();
    let view = schemas
        .iter()
        .find(|table| table.table_name == "flags")
        .unwrap();
    let types: Vec<_> = view.columns.iter().map(|col| col.col_type).collect();
    assert_eq!(
        types,
        [
            CanonicalSqlType::Boolean,
            CanonicalSqlType::Boolean,
            CanonicalSqlType::Text
        ]
    );
}

#[test]
fn analytical_read_strict_pg_operand_positions() {
    let (_, schemas) = setup_fixture(SchemaProfile::GuardedMixed);
    let pg = SqlDialectKind::Postgres;
    for tables in [schemas.as_slice(), &schemas[..1]] {
        let strict =
            analytical_read_verifier(tables, pg, portia_sql::ReadGrammarTier::StrictContextFree);
        for arg in [
            "TRUE",
            "(is_active)",
            "(acct_id = 1)",
            "CAST(acct_id AS BOOLEAN)",
            "CASE WHEN is_active THEN TRUE ELSE FALSE END",
        ] {
            for call in [
                format!("ABS({arg})"),
                format!("ROUND(acct_id, {arg})"),
                format!("SUM({arg})"),
                format!("SUM({arg}) OVER ()"),
                format!("DATE({arg})"),
                format!("EXTRACT(YEAR FROM {arg})"),
                format!("DATE_TRUNC('day', {arg})"),
                format!("JSON_EXTRACT_PATH_TEXT({arg}, 'key')"),
            ] {
                let sql = format!("SELECT {call} FROM accounts;");
                assert!(
                    !strict.verify_string_greedy(&sql).unwrap().is_accepted(),
                    "{sql}"
                );
            }
        }
        for sql in [
            "SELECT EXTRACT(YEAR FROM acct_id) FROM accounts;",
            "SELECT DATE_TRUNC('day', (123)) FROM accounts;",
            "SELECT ABS(COUNT(*) > 0) FROM accounts;",
            "SELECT ABS(CASE WHEN COUNT(*) > 0 THEN TRUE ELSE FALSE END) FROM accounts;",
        ] {
            assert!(
                !strict.verify_string_greedy(sql).unwrap().is_accepted(),
                "{sql}"
            );
        }
        for sql in [
            "SELECT ABS(CASE WHEN COUNT(*) > 0 THEN 1 + COUNT(*) ELSE 0 END) FROM accounts;",
            "SELECT SUM(CASE WHEN is_active THEN 1 ELSE 0 END) FROM accounts;",
            "SELECT SUM(CASE acct_id WHEN 1 THEN 2 ELSE 0 END) OVER () FROM accounts;",
            "SELECT ROUND(ABS((acct_id)), 2) FROM accounts;",
            "SELECT ABS(CASE WHEN COUNT(*) > 0 THEN 1 ELSE 0 END) FROM accounts;",
            "SELECT ROUND(CASE WHEN COUNT(*) > 0 THEN 1 ELSE 0 END, 0) FROM accounts;",
            "SELECT DATE_TRUNC('day', CURRENT_TIMESTAMP) FROM accounts;",
        ] {
            assert!(
                strict.verify_string_greedy(sql).unwrap().is_accepted(),
                "{sql}"
            );
            bind_sql_for_dialect(sql, pg, Some(tables)).unwrap();
        }
    }
    let long_case = format!(
        "CASE {} ELSE FALSE END",
        "WHEN a.is_active AND a.score > 0 THEN TRUE ".repeat(3)
    );
    let err = bind_sql_for_dialect(
        &format!("SELECT SUM({long_case}) FROM accounts a;"),
        pg,
        Some(&schemas),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("SUM requires a non-BOOLEAN operand"), "{err}");
    let excerpt = err.split('`').nth(1).unwrap();
    assert!(
        excerpt.ends_with('…') && excerpt.chars().count() <= 120,
        "{err}"
    );
}

#[test]
fn analytical_names_and_window_offsets_match_the_binder() {
    use portia_sql::ReadGrammarTier::AnalyticalWithCteAndAliases;
    let (_, schemas) = setup_fixture(SchemaProfile::GuardedMixed);
    for dialect in SqlDialectKind::ALL {
        let verifier = analytical_read_verifier(&schemas, dialect, AnalyticalWithCteAndAliases);
        let accepts = |sql: &str| verifier.verify_string_greedy(sql).unwrap().is_accepted();
        for separator in [" ", "\n"] {
            for name in ["SORT", "sort", "PREWHERE"] {
                let sql = format!("SELECT acct_id FROM events{separator}{name};");
                assert!(!accepts(&sql), "{dialect}: {sql}");
            }
            let sql = format!("SELECT sort.ev_id FROM events{separator}AS sort;");
            assert!(accepts(&sql), "{dialect}: {sql}");
            bind_sql_for_dialect(&sql, dialect, Some(&schemas)).unwrap();
        }
        for (offset, expected) in [
            ("0", true),
            ("12", true),
            ("2147483647", true),
            ("0002147483647", true),
            ("2147483648", false),
            ("10000000000", false),
            ("1.5", false),
            ("1e2", false),
            ("-1", false),
            ("delta", false),
        ] {
            for function in ["LAG", "LEAD"] {
                let sql = format!(
                    "SELECT {function}(delta, {offset}) OVER (ORDER BY ev_id) FROM events;"
                );
                assert_eq!(accepts(&sql), expected, "{dialect}: {sql}");
                assert_eq!(
                    bind_sql_for_dialect(&sql, dialect, Some(&schemas)).is_ok(),
                    expected,
                    "{dialect}: {sql}"
                );
            }
        }
        let name = "q".repeat(63);
        let sql = format!("WITH {name} AS (SELECT ev_id FROM events) SELECT * FROM {name};");
        assert!(accepts(&sql), "{dialect}: {sql}");
        bind_sql_for_dialect(&sql, dialect, Some(&schemas)).unwrap();
        let collision = format!("WITH {name} AS (SELECT ev_id FROM events), {name}x AS (SELECT ev_id FROM {name}) SELECT * FROM {name}x;");
        let expect_distinct = dialect != SqlDialectKind::Postgres;
        assert!(accepts(&collision), "{dialect}");
        assert_eq!(
            bind_sql_for_dialect(&collision, dialect, Some(&schemas)).is_ok(),
            expect_distinct,
            "{dialect}"
        );
        for suffix in ["é", "界", "🦀", "\"\""] {
            let decoded = suffix.replace("\"\"", "\"");
            for size in [63, 64] {
                let name = format!("{}{suffix}", "x".repeat(size - decoded.len()));
                let sql = format!(
                    r#"WITH q AS (SELECT COUNT(*) AS "{name}" FROM events) SELECT q."{name}" FROM q;"#
                );
                let valid = size == 63 || dialect != SqlDialectKind::Postgres;
                assert!(accepts(&sql), "{dialect}: {sql}");
                assert_eq!(
                    bind_sql_for_dialect(&sql, dialect, Some(&schemas)).is_ok(),
                    valid,
                    "{dialect}: {sql}"
                );
            }
        }
        let wide = "é".repeat(32);
        for sql in [
            format!("SELECT 1 AS \"{wide}\" FROM events;"),
            format!("SELECT ev_id FROM events AS \"{wide}\";"),
        ] {
            for snapshot in [None, Some(schemas.as_slice())] {
                assert_eq!(
                    bind_sql_for_dialect(&sql, dialect, snapshot).is_ok(),
                    expect_distinct,
                    "{dialect}: {sql}"
                );
            }
        }
    }
}

#[test]
fn analytical_correlated_subqueries_and_using_return_expected_rows() {
    let db = SqlxMultiDbBackend::open_in_memory().unwrap();
    db.execute_raw_setup(
        "CREATE TABLE parent (id INTEGER PRIMARY KEY, kind INTEGER NOT NULL);
        CREATE TABLE junction (id INTEGER PRIMARY KEY, kind INTEGER NOT NULL, pid INTEGER);
        INSERT INTO parent VALUES (1, 4), (2, 5);
        INSERT INTO junction VALUES (2, 5, 1);",
    )
    .unwrap();
    let schemas = db.discover_schemas().unwrap();
    let verifier = analytical_read_verifier(
        &schemas,
        SqlDialectKind::Sqlite,
        portia_sql::ReadGrammarTier::AnalyticalWithCteAndAliases,
    );
    for (sql, id) in [
        ("SELECT p.id FROM parent p WHERE NOT EXISTS (SELECT 1 FROM junction j WHERE j.pid = p.id);", 2),
        ("SELECT p.id FROM parent p WHERE (NOT EXISTS (SELECT j.* FROM junction j WHERE j.pid = p.id));", 2),
        ("SELECT p.id FROM parent p GROUP BY p.id HAVING COUNT(*) > 0 AND (EXISTS (SELECT j.id, j.pid FROM junction j WHERE j.pid = p.id));", 1),
        ("SELECT p.id FROM parent p WHERE p.kind > 0 AND EXISTS (SELECT j.id FROM junction AS j WHERE j.pid = p.id);", 1),
        ("SELECT p.id FROM parent p WHERE p.id NOT IN (SELECT j.pid FROM junction j WHERE j.pid = p.id);", 2),
        ("SELECT p.id FROM parent p WHERE p.id IN (SELECT (j.pid) FROM junction j WHERE j.pid = p.id);", 1),
        ("SELECT p.id FROM parent p WHERE (p.id) IN (SELECT j.pid FROM junction j WHERE j.pid = p.id);", 1),
        ("SELECT p.id FROM parent p WHERE p.id + 0 IN (SELECT j.pid FROM junction j WHERE j.pid = p.id);", 1),
        ("SELECT p.id FROM parent p GROUP BY p.id HAVING COUNT(*) NOT IN (SELECT j.pid FROM junction j WHERE j.pid = p.id);", 2),
        ("SELECT p.id FROM parent p WHERE p.id IN (SELECT j.pid FROM junction j JOIN parent q USING (id, kind) JOIN parent r ON r.id = q.id WHERE j.pid = p.id);", 1),
        ("SELECT a.id FROM parent a JOIN junction b USING (id);", 2),
        ("SELECT EXISTS (SELECT 1 FROM junction j WHERE j.pid = p.id) FROM parent p WHERE p.id = 1;", 1),
        ("SELECT EXISTS (SELECT 1 FROM junction JOIN parent ON junction.pid = parent.id WHERE (parent.id = 1 AND parent.kind = 4) AND (junction.kind = 5 OR junction.id = 9)) FROM parent WHERE id = 1;", 1),
        ("SELECT (SELECT j.pid FROM junction j WHERE j.id = p.id ORDER BY j.pid DESC, j.id LIMIT 1) FROM parent p WHERE p.id = 2;", 1),
        ("SELECT (SELECT j.kind FROM junction j GROUP BY j.kind ORDER BY AVG(j.id) DESC, j.kind LIMIT 1) FROM parent p WHERE p.id = 1;", 5),
        ("SELECT SUM(p.kind - (SELECT j.kind FROM junction j WHERE j.pid = p.id ORDER BY j.id DESC LIMIT 1)) FROM parent p;", -1),
        ("SELECT CASE WHEN COUNT(*) < (SELECT COUNT(*) FROM junction j) THEN COUNT(*) ELSE (SELECT COUNT(*) FROM junction j) END FROM parent p;", 1),
        ("SELECT p.id FROM parent p WHERE p.id > 0 AND p.id IN (1,2) AND p.kind IS NOT NULL AND p.kind <> 2 AND p.kind < 10 AND p.id < 3 AND p.kind >= 4 AND p.id = 1;", 1),
    ] {
        let verdict = verifier.verify_string_greedy(sql).unwrap();
        assert!(verdict.is_accepted(), "{sql}: {verdict:?}");
        assert!(matches!(bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)).unwrap(), BoundSqlStatement::Read(_)));
        let rows = db.query_readonly(sql, SqlQueryBudget::default(), None).unwrap().rows;
        assert_eq!(serde_json::json!(rows), serde_json::json!([[id]]), "{sql}");
    }
}

#[test]
fn analytical_read_join_frames_and_cte_shadowing() {
    let (sqlite, schemas) = setup_fixture(SchemaProfile::GuardedMixed);
    for dialect in [
        SqlDialectKind::Sqlite,
        SqlDialectKind::Postgres,
        SqlDialectKind::MySql,
    ] {
        for sql in [
            "WITH q AS (SELECT ev_id AS n, acct_id AS n FROM events) SELECT q.n FROM q;",
            "SELECT acct_id FROM events e JOIN accounts a ON e.acct_id = a.acct_id;",
            "SELECT acct_id FROM events e JOIN accounts a USING (acct_id) JOIN events f ON f.ev_id = e.ev_id;",
            "SELECT e.ev_id FROM events e JOIN accounts a USING (acct_id) JOIN events f ON acct_id = f.acct_id;",
            "SELECT acct_id FROM events e, accounts a JOIN events f USING (acct_id);",
        ] {
            assert!(matches!(bind_sql_for_dialect(sql, dialect, Some(&schemas)), Err(portia_sql::SqlBindError::Schema(msg)) if msg.contains("Ambiguous")), "{sql}");
        }
        for sql in [
            "SELECT e.acct_id FROM events e JOIN accounts a ON e.acct_id = a.acct_id;",
            "SELECT acct_id FROM events e JOIN accounts a USING (acct_id) JOIN events f USING (acct_id);",
            "WITH q AS (SELECT * FROM events JOIN accounts USING (acct_id)) SELECT q.acct_id FROM q;",
            "SELECT acct_id FROM accounts a WHERE EXISTS (SELECT acct_id FROM events e WHERE a.acct_id = e.acct_id);",
            "SELECT a.acct_id FROM accounts a WHERE EXISTS (SELECT e.ev_id FROM events e WHERE label = a.label);",
        ] {
            bind_sql_for_dialect(sql, dialect, Some(&schemas)).unwrap();
            if dialect == SqlDialectKind::Sqlite { sqlite.query_readonly(sql, SqlQueryBudget::default(), None).unwrap(); }
        }
    }
    let unqualified = "WITH accounts AS (SELECT a.acct_id FROM accounts a) SELECT acct_id FROM accounts;";
    let qualified = "WITH accounts AS (SELECT a.acct_id FROM main.accounts a) SELECT acct_id FROM accounts;";
    for sql in [unqualified, qualified] {
        let error = bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)).unwrap_err();
        assert!(error.to_string().contains("shadows physical table"), "{sql}: {error}");
    }
    let non_shadowing = "WITH chosen AS (SELECT a.acct_id FROM accounts a) SELECT acct_id FROM chosen;";
    bind_sql_for_dialect(non_shadowing, SqlDialectKind::Sqlite, Some(&schemas)).unwrap();
    sqlite.query_readonly(non_shadowing, SqlQueryBudget::default(), None).unwrap();

    assert!(bind_sql_for_dialect(unqualified, SqlDialectKind::Sqlite, None).is_err());
    bind_sql_for_dialect(qualified, SqlDialectKind::Sqlite, None).unwrap();
    assert!(sqlite.query_readonly(unqualified, SqlQueryBudget::default(), None).is_err());
    sqlite.query_readonly(qualified, SqlQueryBudget::default(), None).unwrap();
}

#[test]
fn live_sqlite_grammar_binds_and_executes_analytical_reads_and_writes() {
    let (sqlite, schemas) = setup_fixture(SchemaProfile::GuardedMixed);
    for (mode, statements) in [
        (Mode::Read, &[
            "SELECT IFNULL(note,'?'),IIF(delta>0,'yes','no'),INSTR(CAST(ev_id AS TEXT),'1'),MAX(delta,0),MIN(delta,0) FROM events;",
            "SELECT GROUP_CONCAT(note,','),TOTAL(delta),42,(SELECT MIN(a.score) FROM accounts a) AS floor FROM events HAVING COUNT(*) BETWEEN 1 AND 3;",
            "SELECT TOTAL(delta) FROM events HAVING COUNT(*) IN (1,2);",
            "SELECT LENGTH(COALESCE(note,'?')),LOWER(CAST(delta AS TEXT)),LOWER('TEXT') FROM events;",
        ][..]),
        (Mode::Write, &[
            "UPDATE accounts AS a SET score=0 WHERE EXISTS (SELECT 1 FROM events e WHERE e.acct_id=a.acct_id);",
            "WITH completed(key_id) AS (SELECT acct_id FROM accounts WHERE score=0) UPDATE events AS e SET delta=1 WHERE e.acct_id IN (SELECT key_id FROM completed);",
            "INSERT INTO events (ev_id,acct_id,delta,note) SELECT 12,a.acct_id,3,'new' FROM accounts a WHERE a.acct_id=1;",
            "WITH expired(key_id) AS (SELECT acct_id FROM accounts WHERE score=0) DELETE FROM events AS e WHERE e.acct_id IN (SELECT key_id FROM expired);",
        ][..]),
    ] {
        let verifier = GrammarVerifier::new(
            TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap(),
            GrammarUnderTest::Lark(lark_for(&schemas, mode)),
        ).unwrap();
        for &sql in statements {
            let verdict = verifier.verify_string_greedy(sql).unwrap();
            assert!(verdict.is_accepted(), "{sql}: {verdict:?}");
            bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)).unwrap();
            sqlite.execute_raw_setup(sql).unwrap();
        }
    }
}

#[test]
fn sqlite_function_names_are_also_physical_columns() {
    let sqlite = SqlxMultiDbBackend::open_in_memory().unwrap();
    sqlite.execute_raw_setup(
        "CREATE TABLE Invoice (InvoiceId INTEGER PRIMARY KEY, InvoiceDate TEXT, Total REAL, sum INTEGER, date TEXT, \"Preis €\" REAL, \"PäY\" INTEGER);
         INSERT INTO Invoice VALUES (201, '2024-04-01', 12.5, 1, '2024-04-01', 2.5, 3);"
    ).unwrap();
    let schemas = sqlite.discover_schemas_metadata().unwrap();
    let verifier = GrammarVerifier::new(
        TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap(),
        GrammarUnderTest::Lark(lark_for(&schemas, Mode::Read)),
    ).unwrap();
    for sql in [
        "SELECT InvoiceDate,Total FROM Invoice WHERE Invoice.InvoiceId=201;",
        "SELECT iNvOiCeDaTe, tOtAl FROM iNvOiCe WHERE InVoIcE.iNvOiCeId=201;",
        "SELECT \"pREIS €\", \"päy\" FROM iNvOiCe;",
        "SELECT sum FROM Invoice;",
        "SELECT date FROM Invoice;",
        "SELECT Total+1 AS gross, sum FROM Invoice;",
        "SELECT Total AS gross FROM Invoice;",
        "SELECT Total,InvoiceDate FROM Invoice;",
        "SELECT Total    ,    InvoiceDate FROM Invoice;",
        "SELECT Total +    1 FROM Invoice;",
        "SELECT TOTAL (Total), SUM (sum) FROM Invoice;",
        "SELECT DATE (date) FROM Invoice;",
    ] {
        let verdict = verifier.verify_string_greedy(sql).unwrap();
        assert!(verdict.is_accepted(), "{sql}: {verdict:?}");
        bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)).unwrap();
        assert_eq!(sqlite.query_readonly(sql, Default::default(), None).unwrap().rows.len(), 1);
    }
    for sql in [
        "SELECT TOTAL  (Total) FROM Invoice;",
        "SELECT SUM   (sum) FROM Invoice;",
        "SELECT DATE  (date) FROM Invoice;",
    ] {
        assert!(!verifier.verify_string_greedy(sql).unwrap().is_accepted(), "{sql}");
    }
    let missing = "SELECT TotalMissing FROM Invoice;";
    assert!(!verifier.verify_string_greedy(missing).unwrap().is_accepted());
    assert!(bind_sql_for_dialect(missing, SqlDialectKind::Sqlite, Some(&schemas)).is_err());
    assert!(sqlite.query_readonly(missing, Default::default(), None).is_err());
}

#[test]
fn grouped_calculations_and_projected_sort_keys_bind_on_bare_relations() {
    let sqlite = SqlxMultiDbBackend::open_in_memory().unwrap();
    sqlite.execute_raw_setup(
        "CREATE TABLE Invoice (InvoiceId INTEGER, InvoiceDate TEXT, Total REAL);
         CREATE TABLE InvoiceLine (InvoiceId INTEGER, UnitPrice REAL, Quantity INTEGER);
         INSERT INTO Invoice VALUES (201,'2024-04-01',15);
         INSERT INTO InvoiceLine VALUES (201,4,3);"
    ).unwrap();
    let schemas = sqlite.discover_schemas_metadata().unwrap();
    let verifier = GrammarVerifier::new(
        TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap(),
        GrammarUnderTest::Lark(lark_for(&schemas, Mode::Read)),
    ).unwrap();
    let reconciliation = "SELECT Invoice.Total,ROUND(Invoice.Total-SUM(InvoiceLine.UnitPrice*InvoiceLine.Quantity),2) AS difference FROM Invoice JOIN InvoiceLine ON InvoiceLine.InvoiceId=Invoice.InvoiceId WHERE Invoice.InvoiceId=201 GROUP BY Invoice.InvoiceId,Invoice.Total;";
    for sql in [
        reconciliation,
        "SELECT DISTINCT InvoiceDate AS effective_date,Total AS published FROM Invoice WHERE Total=15 ORDER BY effective_date,published;",
        "SELECT SUM(Total) AS balance FROM Invoice ORDER BY balance;",
    ] {
        let verdict = verifier.verify_string_greedy(sql).unwrap();
        assert!(verdict.is_accepted(), "{sql}: {verdict:?}");
        bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)).unwrap();
        assert_eq!(sqlite.query_readonly(sql, Default::default(), None).unwrap().rows.len(), 1);
    }
    let ungrouped = reconciliation.split(" GROUP BY").next().unwrap().to_owned() + ";";
    assert!(!verifier.verify_string_greedy(&ungrouped).unwrap().is_accepted());
    for ambiguous in [
        reconciliation.replace("InvoiceLine.InvoiceId=Invoice.InvoiceId","InvoiceId=Invoice.InvoiceId"),
        reconciliation.replace("SUM(InvoiceLine.UnitPrice*InvoiceLine.Quantity)", "SUM(InvoiceId)"),
    ] {
        assert!(!verifier.verify_string_greedy(&ambiguous).unwrap().is_accepted(), "{ambiguous}");
        assert!(bind_sql_for_dialect(&ambiguous, SqlDialectKind::Sqlite, Some(&schemas)).is_err());
    }
    let undeclared = "SELECT DISTINCT InvoiceDate AS day FROM Invoice ORDER BY missing_alias;";
    assert!(bind_sql_for_dialect(undeclared, SqlDialectKind::Sqlite, Some(&schemas)).is_err());
}
