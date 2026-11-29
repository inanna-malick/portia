//! Seam B three-recognizer SQL differential `proptest` (`Lark Grammar` <-> `BoundSqlStatement`
//! <-> live `SQLite` execution & bytecode authorizer provenance) across `Mode::Probe`,
//! `Mode::Read`, and `Mode::Write` ().

use lark_bpe_proptest::{
    strategies::{arb_adversarial_bpe_merges, arb_token_partition_for_bytes},
    GrammarUnderTest, GrammarVerifier, TokenizerHarness,
};
use portia_core::{GrammarCartridgeSpec, Mode};
use portia_sql::schema::{CanonicalSqlType, ColumnConstraint, ColumnSchema, TableSchema};
use portia_sql::bound_sql::{bind_sql_for_dialect, BoundSqlStatement};
use portia_sql::grammar_trie::{
    compile_portable_lark_grammar_for_schemas,
    compile_portable_lark_grammar_for_schemas_for_dialect,
};
use portia_sql::{
    collect_read_tables_via_sqlite_authorizer, SqlDialectKind, SqlQueryBudget, SqlxMultiDbBackend,
};
use proptest::prelude::*;
use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy)]
enum SchemaProfile {
    GuardedMixed,
    PlainAllNumeric,
    ReservedAndSpecialIdent,
}

fn setup_fixture(profile: SchemaProfile) -> (SqlxMultiDbBackend, Vec<TableSchema>) {
    let conn = SqlxMultiDbBackend::open_in_memory().expect("open sqlite");
    let ddl = match profile {
        SchemaProfile::GuardedMixed => {
            "PRAGMA foreign_keys = ON;
             CREATE TABLE accounts (acct_id INTEGER PRIMARY KEY, label TEXT NOT NULL, score REAL NOT NULL, is_active BOOLEAN NOT NULL, tier_code TEXT NOT NULL);
             CREATE TABLE events (ev_id INTEGER PRIMARY KEY, acct_id INTEGER NOT NULL REFERENCES accounts(acct_id), delta INTEGER NOT NULL, note TEXT);
             INSERT INTO accounts VALUES (1, 'O''Reilly', 12.5, 1, 'OPEN'), (2, '', -3.25, 0, 'ASK');
             INSERT INTO events VALUES (10, 1, 5, NULL), (11, 2, -2, 'tick');"
        }
        SchemaProfile::PlainAllNumeric => {
            "CREATE TABLE m_left (k_id INTEGER PRIMARY KEY, v_num INTEGER NOT NULL, ratio REAL NOT NULL);
             CREATE TABLE m_right (r_id INTEGER PRIMARY KEY, k_id INTEGER NOT NULL, weight INTEGER NOT NULL);
             INSERT INTO m_left VALUES (1, 10, 1.5), (2, 20, 2.5);
             INSERT INTO m_right VALUES (100, 1, 3), (101, 2, 7);"
        }
        SchemaProfile::ReservedAndSpecialIdent => {
            "CREATE TABLE \"order\" (\"select\" INTEGER PRIMARY KEY, \"group\" TEXT NOT NULL, \"check\" INTEGER NOT NULL);
             CREATE TABLE \"a;b\" (\"select\" INTEGER NOT NULL, tag_txt TEXT);
             INSERT INTO \"order\" VALUES (1, 'alpha', 9), (2, 'beta', 0);
             INSERT INTO \"a;b\" VALUES (1, 'x''y'), (2, NULL);"
        }
    };
    conn.execute_raw_setup(ddl).expect("ddl setup");
    let schemas = conn.discover_schemas().expect("discover schemas");
    (conn, schemas)
}

fn lark_for(schemas: &[TableSchema], mode: Mode) -> String {
    match compile_portable_lark_grammar_for_schemas(schemas, mode) {
        GrammarCartridgeSpec::LarkGrammar(g) => g,
        GrammarCartridgeSpec::Unconstrained
        | GrammarCartridgeSpec::LiteralSet(_)
        | GrammarCartridgeSpec::JsonSchema(_) => {
            panic!("expected LarkGrammar for {mode:?}")
        }
    }
}

fn analytical_read_verifier(
    schemas: &[TableSchema], dialect: SqlDialectKind, tier: portia_sql::ReadGrammarTier,
) -> GrammarVerifier {
    analytical_verifier_with_harness(
        schemas,
        dialect,
        tier,
        TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap(),
    )
}

fn analytical_verifier_with_harness(
    schemas: &[TableSchema],
    dialect: SqlDialectKind,
    tier: portia_sql::ReadGrammarTier,
    harness: TokenizerHarness,
) -> GrammarVerifier {
    let GrammarCartridgeSpec::LarkGrammar(lark) =
        portia_sql::specialize_portable_lark_for_schemas_with_tier(
            schemas,
            "start: select_stmt \";\"",
            Mode::Read,
            dialect,
            &[],
            None,
            tier,
        )
    else {
        panic!("expected read grammar");
    };
    GrammarVerifier::new(harness, GrammarUnderTest::Lark(lark)).unwrap()
}

#[test]
fn analytical_read_rust_specialization_budget() {
    use portia_sql::ReadGrammarTier::{AnalyticalWithCteAndAliases, StrictContextFree};
    use std::time::{Duration, Instant};

    let (_, schemas) = setup_fixture(SchemaProfile::GuardedMixed);
    for (tier, budget_ms) in [(StrictContextFree, 5), (AnalyticalWithCteAndAliases, 10)] {
        let mut samples = [Duration::ZERO; 5];
        for sample in &mut samples {
            let started = Instant::now();
            let grammar = portia_sql::specialize_portable_lark_for_schemas_with_tier(
                &schemas, "start: select_stmt", Mode::Read, SqlDialectKind::Sqlite, &[], None, tier,
            );
            *sample = started.elapsed();
            assert!(matches!(grammar, GrammarCartridgeSpec::LarkGrammar(_)));
        }
        samples.sort_unstable();
        assert!(samples[2] < Duration::from_millis(budget_ms), "{tier:?}: {samples:?}");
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
        ] {
            assert!(accepts(sql), "{tier:?}: {sql}");
            assert!(matches!(bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)), Ok(BoundSqlStatement::Read(_))), "{sql}");
            conn.query_readonly(sql, SqlQueryBudget::default(), None).unwrap();
        }
        for sql in [
            "SELECT ROW_NUMBER() OVER () FROM events;",
            "SELECT RANK() OVER (PARTITION BY acct_id) FROM events;",
            "SELECT delta FROM events WHERE RANK() OVER (ORDER BY ev_id) = 1;",
            "SELECT delta FROM events GROUP BY RANK() OVER (ORDER BY ev_id);",
            "SELECT delta FROM events GROUP BY delta HAVING COUNT(*) OVER () > 0;",
            "SELECT COUNT(ROW_NUMBER() OVER (ORDER BY ev_id)) OVER () FROM events;",
            "WITH q AS (SELECT SUM(delta) FROM events) SELECT * FROM q;",
            "WITH q AS (UPDATE events SET delta = 0) SELECT * FROM q;",
            "WITH q AS (SELECT delta FROM events) DELETE FROM events;",
            "INSERT INTO events (delta) VALUES (0);",
        ] { assert!(!accepts(sql), "{tier:?}: {sql}"); }
        let verdict = verifier.verify_string_greedy(ctes).unwrap();
        assert_eq!(verdict.is_accepted(), tier == AnalyticalWithCteAndAliases, "{verdict:?}: {ctes}");
    }
    assert!(bind_sql_for_dialect(ctes, SqlDialectKind::Sqlite, Some(&schemas)).is_ok());
    let rows = conn.query_readonly(ctes, SqlQueryBudget::default(), None).unwrap().rows;
    assert_eq!(serde_json::json!(rows), serde_json::json!([[1], [0]]));
    for sql in [
        "WITH q AS (SELECT COUNT(*) AS n FROM events) SELECT q.missing FROM q;",
        "SELECT a.delta FROM events e;",
        "SELECT ROW_NUMBER() OVER (PARTITION BY missing ORDER BY ev_id) FROM events;",
    ] { assert!(bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)).is_err(), "{sql}"); }
}

#[test]
fn analytical_read_dialect_functions() {
    let (_, schemas) = setup_fixture(SchemaProfile::GuardedMixed);
    for dialect in [SqlDialectKind::Sqlite, SqlDialectKind::MySql, SqlDialectKind::Postgres] {
        let verifier = analytical_read_verifier(&schemas, dialect, portia_sql::ReadGrammarTier::StrictContextFree);
        for (sql, valid) in [
            ("SELECT SUM(CASE WHEN is_active THEN 1 ELSE 0 END) FROM accounts;", true),
            ("SELECT STRFTIME('%Y', '2024-02-29') FROM events;", dialect == SqlDialectKind::Sqlite),
            ("SELECT DATETIME('2024-02-29') FROM events;", dialect == SqlDialectKind::Sqlite),
            ("SELECT JSON_EXTRACT(note, '$.k') FROM events;", dialect != SqlDialectKind::Postgres),
            ("SELECT DATE_TRUNC('day', CURRENT_TIMESTAMP) FROM events;", dialect == SqlDialectKind::Postgres),
            ("SELECT EXTRACT(YEAR FROM CURRENT_TIMESTAMP) FROM events;", dialect == SqlDialectKind::Postgres),
        ] {
            assert_eq!(verifier.verify_string_greedy(sql).unwrap().is_accepted(), valid, "{dialect:?}: {sql}");
            if valid { assert!(bind_sql_for_dialect(sql, dialect, Some(&schemas)).is_ok(), "{sql}"); }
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
    for (sql, context) in [
        ("SELECT SUM(a.is_active) OVER () FROM accounts a;", "SUM"),
        ("SELECT DATE_TRUNC('day', a.is_active) FROM accounts a;", "DATE_TRUNC"),
        ("SELECT a.acct_id FROM accounts a WHERE a.acct_id;", "WHERE"),
        ("WITH q AS (SELECT a.is_active AS flag FROM accounts a) SELECT AVG(q.flag) FROM q;", "AVG"),
        ("WITH q AS (SELECT CASE WHEN a.acct_id > 0 THEN TRUE ELSE FALSE END AS flag FROM accounts a) SELECT SUM(q.flag) OVER () FROM q;", "SUM"),
        ("WITH q AS (SELECT LAG(a.is_active) OVER (ORDER BY a.acct_id) AS flag FROM accounts a) SELECT DATE(q.flag) FROM q;", "DATE"),
        ("WITH q AS (SELECT COUNT(*) AS n FROM accounts) SELECT q.n FROM q WHERE q.n;", "WHERE"),
        ("SELECT a.acct_id FROM accounts a WHERE a.is_active = a.acct_id;", "="),
        ("WITH q AS (SELECT CASE WHEN a.acct_id > 0 THEN a.is_active ELSE 0 END AS flag FROM accounts a) SELECT q.flag FROM q;", "CASE result"),
    ] {
        assert!(analytical.verify_string_greedy(sql).unwrap().is_accepted(), "{sql}");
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
        ("WITH q AS (SELECT COUNT(*) AS cnt FROM events) SELECT q.count FROM q;", "available: q.cnt"),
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
        "WHEN a.is_active THEN TRUE ".repeat(32)
    );
    let err = bind_sql_for_dialect(
        &format!("SELECT SUM({long_case}) FROM accounts a;"),
        pg,
        Some(&schemas),
    )
    .unwrap_err()
    .to_string();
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
        assert_eq!(accepts(&collision), expect_distinct, "{dialect}");
        assert_eq!(
            bind_sql_for_dialect(&collision, dialect, Some(&schemas)).is_ok(),
            expect_distinct,
            "{dialect}"
        );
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
        assert!(!accepts(
            "WITH q AS (SELECT id FROM unprobed) SELECT * FROM q;"
        ));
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
    for (sql, ok) in [("WITH accounts AS (SELECT a.acct_id FROM accounts a) SELECT acct_id FROM accounts;", false), ("WITH accounts AS (SELECT a.acct_id FROM main.accounts a) SELECT acct_id FROM accounts;", true)] {
        assert_eq!(bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)).is_ok(), ok, "{sql}");
        assert_eq!(sqlite.query_readonly(sql, SqlQueryBudget::default(), None).is_ok(), ok, "{sql}");
    }
}

fn valid_read_case(profile: SchemaProfile, variant: usize, lit_n: u16, str_choice: usize) -> String {
    let s_lit = ["''", "'O''Reilly'", "'OPEN'", "'alpha'"][str_choice % 4];
    match profile {
        SchemaProfile::GuardedMixed => match variant % 8 {
            0 => format!("SELECT acct_id, label FROM accounts WHERE label <> {s_lit} OR is_active IS NOT FALSE ORDER BY acct_id DESC LIMIT 5;"),
            1 => "SELECT acct_id, COUNT(*) AS cnt FROM events GROUP BY acct_id HAVING COUNT(*) >= 1 ORDER BY COUNT(*) DESC;".to_string(),
            2 => format!("SELECT accounts.label, SUM(events.delta) AS total_d FROM accounts JOIN events USING (acct_id) WHERE events.note IS NULL OR events.delta > -{lit_n} GROUP BY accounts.label;"),
            3 => "SELECT accounts.acct_id, accounts.tier_code FROM accounts WHERE accounts.acct_id IN (SELECT events.acct_id FROM events WHERE events.delta > 0) AND accounts.score > -10.5;".to_string(),
            4 => "SELECT acct_id, label FROM accounts UNION SELECT acct_id, tier_code FROM accounts LIMIT 4;".to_string(),
            5 => "SELECT acct_id FROM accounts INTERSECT SELECT acct_id FROM events;".to_string(),
            6 => "SELECT accounts.acct_id, -accounts.score + 1.25 AS adj FROM accounts WHERE EXISTS (SELECT events.ev_id FROM events WHERE events.acct_id = accounts.acct_id);".to_string(),
            7 => "SELECT * FROM accounts WHERE tier_code IN ('OPEN', 'ASK') ORDER BY score ASC LIMIT 3 OFFSET 0;".to_string(),
            8.. => unreachable!(),
        },
        SchemaProfile::PlainAllNumeric => match variant % 5 {
            0 => format!("SELECT k_id, v_num + {lit_n} AS bumped FROM m_left WHERE ratio >= 0.5 ORDER BY v_num + {lit_n} DESC;"),
            1 => "SELECT m_left.k_id, SUM(m_right.weight) AS w_sum FROM m_left JOIN m_right USING (k_id) GROUP BY m_left.k_id HAVING SUM(m_right.weight) > 0;".to_string(),
            2 => "SELECT k_id, v_num FROM m_left EXCEPT SELECT k_id, weight FROM m_right;".to_string(),
            3 => "SELECT m_left.k_id, -m_left.v_num FROM m_left WHERE m_left.k_id IN (SELECT m_right.k_id FROM m_right);".to_string(),
            4 => format!("SELECT COUNT(*), MAX(v_num) FROM m_left WHERE v_num BETWEEN 0 AND {};", u32::from(lit_n) + 50),
            5.. => unreachable!(),
        },
        SchemaProfile::ReservedAndSpecialIdent => match variant % 4 {
            0 => format!("SELECT \"select\", \"group\" FROM \"order\" WHERE \"group\" <> {s_lit} ORDER BY \"select\";"),
            1 => "SELECT \"order\".\"group\", COUNT(*) AS c_cnt FROM \"order\" JOIN \"a;b\" USING (\"select\") WHERE \"a;b\".tag_txt IS NULL OR \"order\".\"check\" >= 0 GROUP BY \"order\".\"group\" HAVING COUNT(*) >= 1;".to_string(),
            2 => "SELECT \"order\".\"select\", \"order\".\"check\" FROM \"order\" WHERE EXISTS (SELECT 1 FROM \"a;b\" WHERE \"a;b\".\"select\" = \"order\".\"select\") ORDER BY \"order\".\"select\" DESC;".to_string(),
            3 => "SELECT \"select\" FROM \"order\" UNION ALL SELECT \"select\" FROM \"a;b\" LIMIT 4;".to_string(),
            4.. => unreachable!(),
        },
    }
}

fn valid_write_case(profile: SchemaProfile, variant: usize, lit_n: u16) -> String {
    let v = i64::from(lit_n % 500) + 10;
    match profile {
        SchemaProfile::GuardedMixed => match variant % 4 {
            0 => format!("INSERT INTO events (ev_id, acct_id, delta, note) VALUES ({}, 1, -{v}, 'O''Reilly');", 500 + v),
            1 => format!("INSERT INTO events (ev_id, acct_id, delta, note) VALUES ({}, 1, {v}, ''), ({}, 2, -{v}, NULL);", 1000 + v, 2000 + v),
            2 => format!("UPDATE accounts SET score = -{v}.5, label = 'O''Reilly' WHERE acct_id = 1;"),
            3 => "DELETE FROM events WHERE note IS NULL AND ev_id = 10;".to_string(),
            4.. => unreachable!(),
        },
        SchemaProfile::PlainAllNumeric => match variant % 3 {
            0 => format!("INSERT INTO m_right (r_id, k_id, weight) VALUES ({}, 1, {v});", 500 + v),
            1 => format!("UPDATE m_left SET v_num = {v}, ratio = 3.25 WHERE k_id = 1;"),
            2 => "DELETE FROM m_right WHERE r_id = 101;".to_string(),
            3.. => unreachable!(),
        },
        SchemaProfile::ReservedAndSpecialIdent => match variant % 3 {
            0 => format!("INSERT INTO \"a;b\" (\"select\", tag_txt) VALUES (1, 'v_{v}');"),
            1 => format!("UPDATE \"order\" SET \"check\" = {v}, \"group\" = 'updated' WHERE \"select\" = 1;"),
            2 => "DELETE FROM \"a;b\" WHERE tag_txt IS NULL;".to_string(),
            3.. => unreachable!(),
        },
    }
}

fn negative_case(profile: SchemaProfile, variant: usize) -> (Mode, String) {
    match profile {
        SchemaProfile::GuardedMixed => match variant % 11 {
            0 => (Mode::Write, "INSERT INTO events (ev_id, acct_id) VALUES (99);".to_string()),
            1 => (Mode::Write, "INSERT INTO events VALUES (99, 1);".to_string()),
            2 => (Mode::Write, "UPDATE accounts SET score = 1.0, score = 2.0 WHERE acct_id = 1;".to_string()),
            3 => (Mode::Write, "UPDATE accounts SET accounts.score = 1.0 WHERE acct_id = 1;".to_string()),
            4 => (Mode::Read, "SELECT acct_id, label FROM accounts UNION SELECT acct_id FROM events;".to_string()),
            5 => (Mode::Read, "SELECT acct_id FROM accounts UNION SELECT acct_id FROM events ORDER BY note;".to_string()),
            6 => (Mode::Read, "WITH c AS (SELECT * FROM accounts) SELECT c.note FROM c;".to_string()),
            7 => (Mode::Read, "SELECT acct_id, COUNT(*) AS cnt FROM events GROUP BY acct_id HAVING bogus_col > 0;".to_string()),
            8 => (Mode::Read, "SELECT acct_id, score FROM accounts WHERE score != COUNT(*);".to_string()),
            9 => (Mode::Read, "SELECT acct_id, score FROM accounts ORDER BY pph_score_typo ASC;".to_string()),
            10 => (Mode::Read, "SELECT acct_id, score FROM accounts ORDER BY ev_id ASC;".to_string()),
            11.. => unreachable!(),
        },
        SchemaProfile::PlainAllNumeric => match variant % 5 {
            0 => (Mode::Write, "INSERT INTO m_left (k_id, v_num) VALUES (9);".to_string()),
            1 => (Mode::Write, "UPDATE m_left SET v_num = 'not_a_number' WHERE k_id = 1;".to_string()),
            2 => (Mode::Write, "UPDATE m_left SET v_num = 1, v_num = 2 WHERE k_id = 1;".to_string()),
            3 => (Mode::Read, "SELECT k_id, v_num FROM m_left INTERSECT SELECT k_id FROM m_right;".to_string()),
            4 => (Mode::Read, "WITH c AS (SELECT m_left.* FROM m_left) SELECT c.weight FROM c;".to_string()),
            5.. => unreachable!(),
        },
        SchemaProfile::ReservedAndSpecialIdent => match variant % 4 {
            0 => (Mode::Read, "SELECT order FROM \"order\";".to_string()),
            1 => (Mode::Write, "INSERT INTO \"a;b\" (\"select\", tag_txt) VALUES (1);".to_string()),
            2 => (Mode::Write, "UPDATE \"order\" SET \"check\" = 1, \"check\" = 2 WHERE \"select\" = 1;".to_string()),
            3 => (Mode::Read, "SELECT \"select\", \"group\" FROM \"order\" EXCEPT SELECT \"select\" FROM \"a;b\";".to_string()),
            4.. => unreachable!(),
        },
    }
}

fn arb_profile() -> impl Strategy<Value = SchemaProfile> {
    prop_oneof![
        Just(SchemaProfile::GuardedMixed),
        Just(SchemaProfile::PlainAllNumeric),
        Just(SchemaProfile::ReservedAndSpecialIdent),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn prop_three_recognizer_positive_congruence_under_straddled_bpe(
        profile in arb_profile(),
        is_write in any::<bool>(),
        variant in 0usize..16,
        lit_n in 0u16..200,
        str_choice in 0usize..4,
        merges in arb_adversarial_bpe_merges(
            vec![b" '';".to_vec(), b"''R".to_vec(), b"\".\"".to_vec(), b" = -".to_vec()],
            10,
        ),
    ) {
        let (conn, schemas) = setup_fixture(profile);
        let harness = TokenizerHarness::synthetic_byte_bpe(&merges, b"<eos>").unwrap();

        let probe_lark = lark_for(&schemas, Mode::Probe);
        let probe_verifier = GrammarVerifier::new(harness.clone(), GrammarUnderTest::Lark(probe_lark)).unwrap();
        let probe_sql = if variant % 2 == 0 {
            "SHOW TABLES;".to_string()
        } else {
            let raw = &schemas[variant % schemas.len()].table_name;
            let quoted = format!("\"{}\"", raw.replace('"', "\"\""));
            format!("DESCRIBE {quoted};")
        };
        let p_part = arb_token_partition_for_bytes(harness.clone(), probe_sql.as_bytes().to_vec())
            .new_tree(&mut proptest::test_runner::TestRunner::deterministic())
            .unwrap()
            .current();
        prop_assert!(
            probe_verifier.verify_string_under_partition(&probe_sql, &p_part).unwrap().is_accepted(),
            "Mode::Probe Lark rejected valid probe `{probe_sql}`"
        );
        prop_assert!(bind_sql_for_dialect(&probe_sql, SqlDialectKind::Sqlite, Some(&schemas)).is_ok());

        if !is_write {
            let sql = valid_read_case(profile, variant, lit_n, str_choice);
            let read_lark = lark_for(&schemas, Mode::Read);
            let verifier = GrammarVerifier::new(harness.clone(), GrammarUnderTest::Lark(read_lark)).unwrap();
            let part = arb_token_partition_for_bytes(harness, sql.as_bytes().to_vec())
                .new_tree(&mut proptest::test_runner::TestRunner::deterministic())
                .unwrap()
                .current();
            let verdict = verifier.verify_string_under_partition(&sql, &part).unwrap();
            prop_assert!(verdict.is_accepted(), "Mode::Read Lark rejected valid SQL `{sql}`: {verdict:?}");

            let bound = bind_sql_for_dialect(&sql, SqlDialectKind::Sqlite, Some(&schemas))
                .unwrap_or_else(|e| panic!("BoundSqlStatement rejected `{sql}`: {e}"));
            let BoundSqlStatement::Read(bound_read) = bound else {
                panic!("expected BoundSqlStatement::Read for `{sql}`");
            };
            let auth_tables = collect_read_tables_via_sqlite_authorizer(&conn, &sql)
                .unwrap_or_else(|e| panic!("SQLite authorizer failed on `{sql}`: {e}"));
            let bound_tables: BTreeSet<String> = bound_read
                .referenced_table_strings(SqlDialectKind::Sqlite)
                .into_iter()
                .collect();
            prop_assert_eq!(bound_tables, auth_tables, "table provenance mismatch on `{}`", sql);
            let exec = conn.query_readonly(&sql, SqlQueryBudget::default(), None);
            prop_assert!(exec.is_ok(), "live SQLite rejected `{sql}`: {exec:?}");
        } else {
            let sql = valid_write_case(profile, variant, lit_n);
            let write_lark = lark_for(&schemas, Mode::Write);
            let verifier = GrammarVerifier::new(harness.clone(), GrammarUnderTest::Lark(write_lark)).unwrap();
            let part = arb_token_partition_for_bytes(harness, sql.as_bytes().to_vec())
                .new_tree(&mut proptest::test_runner::TestRunner::deterministic())
                .unwrap()
                .current();
            let verdict = verifier.verify_string_under_partition(&sql, &part).unwrap();
            prop_assert!(verdict.is_accepted(), "Mode::Write Lark rejected valid SQL `{sql}`: {verdict:?}");

            let bound = bind_sql_for_dialect(&sql, SqlDialectKind::Sqlite, Some(&schemas))
                .unwrap_or_else(|e| panic!("BoundSqlStatement rejected `{sql}`: {e}"));
            prop_assert!(matches!(bound, BoundSqlStatement::Write(_)));
            let exec = conn.execute_raw_setup(&sql);
            prop_assert!(exec.is_ok(), "live SQLite rejected `{sql}`: {exec:?}");
        }
    }

    #[test]
    fn prop_three_recognizer_negative_mutants_fail_closed_before_db(
        profile in arb_profile(),
        variant in 0usize..16,
    ) {
        let (conn, schemas) = setup_fixture(profile);
        let (mode, bad_sql) = negative_case(profile, variant);
        let lark = lark_for(&schemas, mode);
        let harness = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap();
        let verifier = GrammarVerifier::new(harness.clone(), GrammarUnderTest::Lark(lark)).unwrap();
        let part = arb_token_partition_for_bytes(harness, bad_sql.as_bytes().to_vec())
            .new_tree(&mut proptest::test_runner::TestRunner::deterministic())
            .unwrap()
            .current();
        let grammar_ok = verifier.verify_string_under_partition(&bad_sql, &part).unwrap().is_accepted();
        let binder_ok = bind_sql_for_dialect(&bad_sql, SqlDialectKind::Sqlite, Some(&schemas)).is_ok();
        let sqlite_exec = conn.execute_raw_setup(&bad_sql);

        let is_dialect_portability_mutant = bad_sql.contains("v_num = 'not_a_number'")
            || bad_sql.contains("score = 2.0")
            || bad_sql.contains("v_num = 2")
            || bad_sql.contains("\"check\" = 2");
        prop_assert!(
            sqlite_exec.is_err() || is_dialect_portability_mutant,
            "expected invalid or duplicate-SET SQL mutant `{}`",
            bad_sql
        );
        prop_assert!(
            !grammar_ok || !binder_ok,
            "both Lark grammar and BoundSqlStatement accepted invalid SQL `{bad_sql}`!"
        );
        if let Err(err) = sqlite_exec {
            prop_assert!(
                !binder_ok,
                "BoundSqlStatement accepted SQL `{bad_sql}` that failed SQLite with {err:?}!",
            );
        }
    }

    #[test]
    fn analytical_read_straddles_real_window_cte_and_alias_boundaries(
        merges in arb_adversarial_bpe_merges(vec![], 6),
        threshold in 1..5i32,
        dialect in prop::sample::select(SqlDialectKind::ALL.to_vec()),
    ) {
        let (sqlite, schemas) = setup_fixture(SchemaProfile::GuardedMixed);
        let crossings = [") OVER (", "),", "a\nJOIN"];
        let vocab: Vec<_> = crossings.iter().map(|piece| piece.as_bytes().to_vec()).chain(merges).collect();
        let harness = TokenizerHarness::synthetic_byte_bpe(&vocab, b"<eos>").unwrap();
        let verifier = analytical_verifier_with_harness(&schemas, dialect, portia_sql::ReadGrammarTier::AnalyticalWithCteAndAliases, harness.clone());
        let sql = format!("WITH ranked AS (SELECT e.acct_id, ROW_NUMBER() OVER (ORDER BY e.ev_id) AS rn FROM events e), chosen AS (SELECT r.acct_id FROM ranked r WHERE r.rn <= {threshold}) SELECT a.acct_id FROM accounts a\nJOIN chosen c ON a.acct_id = c.acct_id;");
        let mut remainder = sql.as_str();
        let mut tokens = Vec::new();
        for crossing in crossings {
            let (prefix, suffix) = remainder.split_once(crossing).unwrap();
            tokens.extend(harness.tokenize_str(prefix));
            let encoded = harness.tokenize_str(crossing);
            prop_assert_eq!(encoded.len(), 1);
            tokens.extend(encoded);
            remainder = suffix;
        }
        tokens.extend(harness.tokenize_str(remainder));
        prop_assert!(verifier.verify_string_under_partition(&sql, &tokens).unwrap().is_accepted(), "{dialect}: {sql}");
        prop_assert!(bind_sql_for_dialect(&sql, dialect, Some(&schemas)).is_ok(), "{sql}");
        prop_assert!(sqlite.query_readonly(&sql, SqlQueryBudget::default(), None).is_ok());
    }
}

#[test]
fn regression_mysql_mixed_case_numeric_collision_falls_back_untyped_and_binder_catches_arity() {
    let schemas = vec![
        TableSchema::new(
            "t_num",
            vec![ColumnSchema::new(
                "Val",
                CanonicalSqlType::Integer,
                ColumnConstraint::PrimaryKey,
            )],
        ),
        TableSchema::new(
            "t_txt",
            vec![ColumnSchema::new(
                "val",
                CanonicalSqlType::Text,
                ColumnConstraint::NotNull,
            )],
        ),
    ];
    let GrammarCartridgeSpec::LarkGrammar(lark) = compile_portable_lark_grammar_for_schemas_for_dialect(
        &schemas,
        Mode::Write,
        SqlDialectKind::MySql,
    ) else {
        panic!("expected MySQL LarkGrammar");
    };
    let harness = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap();
    let verifier = GrammarVerifier::new(harness.clone(), GrammarUnderTest::Lark(lark)).unwrap();
    let sql = "UPDATE t_txt SET val = 'hello' WHERE val = 'old';";
    let part = arb_token_partition_for_bytes(harness, sql.as_bytes().to_vec())
        .new_tree(&mut proptest::test_runner::TestRunner::deterministic())
        .unwrap()
        .current();
    assert!(
        verifier.verify_string_under_partition(sql, &part).unwrap().is_accepted(),
        "MySQL mixed-case numeric/text column collision must fall back so `val = 'hello'` is derivable"
    );

    let (_conn, sq_schemas) = setup_fixture(SchemaProfile::GuardedMixed);
    assert!(bind_sql_for_dialect("INSERT INTO events (ev_id, acct_id) VALUES (99);", SqlDialectKind::Sqlite, Some(&sq_schemas)).is_err());
    assert!(bind_sql_for_dialect("UPDATE accounts SET accounts.score = 1.0 WHERE acct_id = 1;", SqlDialectKind::Sqlite, Some(&sq_schemas)).is_err());
    assert!(bind_sql_for_dialect("SELECT acct_id, label FROM accounts UNION SELECT acct_id FROM events;", SqlDialectKind::Sqlite, Some(&sq_schemas)).is_err());
    assert!(bind_sql_for_dialect("WITH c AS (SELECT * FROM accounts) SELECT c.note FROM c;", SqlDialectKind::Sqlite, Some(&sq_schemas)).is_err());

    let sq_read_lark = lark_for(&sq_schemas, Mode::Read);
    let sq_read_verifier =
        GrammarVerifier::new(TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap(), GrammarUnderTest::Lark(sq_read_lark)).unwrap();
    for compound_order_sql in [
        "SELECT acct_id FROM accounts UNION SELECT acct_id FROM events ORDER BY note;",
        "SELECT acct_id FROM accounts UNION SELECT acct_id FROM events ORDER BY accounts.acct_id;",
        "SELECT acct_id FROM accounts INTERSECT SELECT acct_id FROM events ORDER BY acct_id;",
    ] {
        assert!(
            !sq_read_verifier.verify_string_greedy(compound_order_sql).unwrap().is_accepted(),
            "COMPOUND_OP ... ORDER BY must be rejected at H = 0 by Lark grammar: `{compound_order_sql}`"
        );
    }
    assert!(
        sq_read_verifier
            .verify_string_greedy("SELECT acct_id FROM accounts UNION SELECT acct_id FROM events LIMIT 4;")
            .unwrap()
            .is_accepted()
    );
}

#[test]
fn self_fk_three_recognizer_congruence_and_non_self_fk_rejection() {
    let conn = SqlxMultiDbBackend::open_in_memory().expect("open sqlite");
    conn.execute_raw_setup(
        "PRAGMA foreign_keys = ON;
         CREATE TABLE employees (
             emp_id INTEGER PRIMARY KEY,
             mgr_id INTEGER REFERENCES employees(emp_id),
             handle TEXT NOT NULL
         );
         INSERT INTO employees VALUES (1, NULL, 'root'), (2, 1, 'leaf');",
    )
    .expect("setup self-fk table");
    let schemas = conn.discover_schemas().expect("discover schemas");
    assert_eq!(schemas.len(), 1);
    assert!(schemas[0]
        .foreign_keys
        .iter()
        .any(|fk| fk.parent_table == "employees"));

    let harness = TokenizerHarness::synthetic_byte_bpe(&[b" AS ".to_vec(), b"self_".to_vec()], b"<eos>").unwrap();
    let self_fk_lark = lark_for(&schemas, Mode::Read);
    let verifier = GrammarVerifier::new(harness.clone(), GrammarUnderTest::Lark(self_fk_lark)).unwrap();

    let self_join_sql = "SELECT self_a.emp_id, self_b.handle FROM employees AS self_a JOIN employees AS self_b ON self_a.mgr_id = self_b.emp_id ORDER BY self_a.emp_id ASC;";
    assert!(
        verifier.verify_string_greedy(self_join_sql).unwrap().is_accepted(),
        "self-FK table must accept closed `AS self_a` / `AS self_b` self-join"
    );
    let bound = bind_sql_for_dialect(self_join_sql, SqlDialectKind::Sqlite, Some(&schemas))
        .expect("binder must accept self_a / self_b self-join");
    let BoundSqlStatement::Read(bound_read) = bound else {
        panic!("expected BoundSqlStatement::Read");
    };
    let auth_tables = collect_read_tables_via_sqlite_authorizer(&conn, self_join_sql).unwrap();
    let bound_tables: BTreeSet<String> = bound_read
        .referenced_table_strings(SqlDialectKind::Sqlite)
        .into_iter()
        .collect();
    assert_eq!(bound_tables, BTreeSet::from(["employees".to_string()]));
    assert_eq!(bound_tables, auth_tables);
    let rows = conn
        .query_readonly(self_join_sql, SqlQueryBudget::default(), None)
        .expect("live SQLite must execute self_a / self_b self-join");
    assert_eq!(rows.rows.len(), 1);

    // Stripping the self-FK closes the `self_a` / `self_b` escape hatch at H = 0:
    let mut no_fk_schemas = schemas;
    no_fk_schemas[0].foreign_keys.clear();
    let no_fk_lark = lark_for(&no_fk_schemas, Mode::Read);
    let no_fk_verifier = GrammarVerifier::new(harness, GrammarUnderTest::Lark(no_fk_lark)).unwrap();
    assert!(
        !no_fk_verifier
            .verify_string_greedy(self_join_sql)
            .unwrap()
            .is_accepted(),
        "`self_a` / `self_b` must be rejected when no self-referencing FK exists"
    );
}

#[test]
fn ask_and_abstain_grammars_reject_wire_hazards_and_subset_wire_safety() {
    use portia_core::relay::validate_terminal_prose_wire_safety;
    use portia_sql::grammar_trie::{
        compile_epistemic_span_grammar, CatalogDiscovery, DiscoveryPhase, EpistemicPhaseState,
        EpistemicSqlGrammarCartridge, SessionMutability,
    };

    let (_conn, schemas) = setup_fixture(SchemaProfile::GuardedMixed);
    let all_names: Vec<String> = schemas.iter().map(|s| s.table_name.clone()).collect();
    let cart = EpistemicSqlGrammarCartridge {
        dialect: SqlDialectKind::Sqlite,
        all_table_names: &all_names,
        catalog: CatalogDiscovery::Discovered { probed: &schemas },
        phase: EpistemicPhaseState {
            discovery: DiscoveryPhase::DataObserved,
            ..EpistemicPhaseState::default()
        },
        mutability: SessionMutability::ReadWrite,
        executed_epoch_reads: &[],
        rejected_epoch_writes: &[],
    };
    let harness =
        TokenizerHarness::synthetic_byte_bpe(&[b"|>" .to_vec(), b"\n</to_user>".to_vec()], b"<eos>")
            .unwrap();

    let must_reject_by_validator = [
        "",
        "   ",
        "\u{00a0}",
        "\u{00a0}{a:1}",
        "{a:1}",
        "  {a:1}",
        "\0",
        "abc\0def",
        "</to_user>",
        "<|im_end|>",
        "a|>b",
        "a<|b",
    ];
    for raw in must_reject_by_validator {
        assert!(
            validate_terminal_prose_wire_safety(raw).is_err(),
            "expected wire validator to reject {raw:?}"
        );
    }
    let must_reject_by_grammar = [
        "",
        "   ",
        "\u{00a0}",
        "\u{00a0}{a:1}",
        "{a:1}",
        "  {a:1}",
        "\0",
        "abc\0def",
        "<tag>",
        "</to_user>",
        "<|im_end|>",
        "a|>b",
        "a<|b",
    ];

    for mode in [Mode::Ask, Mode::Abstain] {
        let GrammarCartridgeSpec::LarkGrammar(lark) =
            compile_epistemic_span_grammar(&cart, mode).unwrap()
        else {
            panic!("expected LarkGrammar for {mode:?}");
        };
        let verifier = GrammarVerifier::new(harness.clone(), GrammarUnderTest::Lark(lark)).unwrap();
        for bad in must_reject_by_grammar {
            let framed = format!("{bad}\n</to_user>");
            assert!(
                !verifier.verify_string_greedy(&framed).unwrap().is_accepted(),
                "{mode:?} grammar accepted wire-unsafe payload {bad:?}"
            );
        }
        for good in [
            "Which account should I update?",
            "Line 1.\nLine 2 {inline braces after prose ok}.",
            "  Indented prose is safe.",
        ] {
            validate_terminal_prose_wire_safety(good).unwrap();
            let framed = format!("{good}\n</to_user>");
            assert!(
                verifier.verify_string_greedy(&framed).unwrap().is_accepted(),
                "{mode:?} grammar rejected safe prose {good:?}"
            );
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_ask_and_abstain_grammars_subset_validate_terminal_prose_wire_safety(
        raw in "([ \\t\\u{00a0}\\x00<>|{}a-zA-Z0-9_.?\\n]{0,80})",
    ) {
        use portia_core::relay::validate_terminal_prose_wire_safety;
        use portia_sql::grammar_trie::{
            compile_epistemic_span_grammar, CatalogDiscovery, DiscoveryPhase, EpistemicPhaseState,
            EpistemicSqlGrammarCartridge, SessionMutability,
        };

        let schemas = vec![TableSchema::new(
            "t",
            vec![ColumnSchema::new("id", CanonicalSqlType::Integer, ColumnConstraint::PrimaryKey)],
        )];
        let names = vec!["t".to_string()];
        let cart = EpistemicSqlGrammarCartridge {
            dialect: SqlDialectKind::Sqlite,
            all_table_names: &names,
            catalog: CatalogDiscovery::Discovered { probed: &schemas },
            phase: EpistemicPhaseState {
                discovery: DiscoveryPhase::DataObserved,
                ..EpistemicPhaseState::default()
            },
            mutability: SessionMutability::ReadWrite,
            executed_epoch_reads: &[],
            rejected_epoch_writes: &[],
        };
        let harness = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap();

        for mode in [Mode::Ask, Mode::Abstain] {
            let GrammarCartridgeSpec::LarkGrammar(lark) =
                compile_epistemic_span_grammar(&cart, mode).unwrap()
            else {
                panic!("expected LarkGrammar for {mode:?}");
            };
            let verifier = GrammarVerifier::new(harness.clone(), GrammarUnderTest::Lark(lark)).unwrap();
            let framed = format!("{raw}\n</to_user>");
            if verifier.verify_string_greedy(&framed).unwrap().is_accepted() {
                prop_assert!(
                    validate_terminal_prose_wire_safety(&raw).is_ok(),
                    "{mode:?} grammar accepted payload rejected by validate_terminal_prose_wire_safety: {raw:?}"
                );
            }
        }
    }
}
