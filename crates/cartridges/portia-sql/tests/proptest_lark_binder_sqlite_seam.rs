//! Seam B three-recognizer SQL differential `proptest` (`Lark Grammar` <-> `BoundSqlStatement`
//! <-> live `SQLite` execution & bytecode authorizer provenance) across `Mode::Probe`,
//! `Mode::Read`, and `Mode::Write` ().

use std::sync::Arc;
use lark_bpe_proptest::{
    strategies::{arb_adversarial_bpe_merges, arb_token_partition_for_bytes},
    GrammarUnderTest, GrammarVerifier, TokenizerHarness,
};
use portia_core::{GrammarCartridgeSpec, Mode};
use portia_sql::schema::{CanonicalSqlType, ColumnConstraint, ColumnSchema, TableSchema};
use portia_sql::bound_sql::{bind_sql_for_dialect, BoundSqlStatement};
use portia_sql::grammar_trie::{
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
    match compile_portable_lark_grammar_for_schemas_for_dialect(schemas, mode, portia_sql::SqlDialectKind::Sqlite) {
        GrammarCartridgeSpec::LarkGrammar(g) => Arc::unwrap_or_clone(g),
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
    GrammarVerifier::new(harness, analytical_read_lark(schemas, dialect, tier)).unwrap()
}

fn analytical_read_lark(
    schemas: &[TableSchema],
    dialect: SqlDialectKind,
    tier: portia_sql::ReadGrammarTier,
) -> GrammarUnderTest {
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
    GrammarUnderTest::Lark(Arc::unwrap_or_clone(lark))
}

#[path = "proptest_lark_binder_sqlite_seam/analytical.rs"]
mod analytical;
#[path = "proptest_lark_binder_sqlite_seam/antipattern_bounds.rs"]
mod antipattern_bounds;

#[test]
fn analytical_ctes_cannot_read_beyond_the_probed_snapshot() {
    use portia_sql::schema::{CanonicalSqlType::Integer, ColumnConstraint::NotNull};
    let accounts = TableSchema::new(
        "accounts",
        vec![ColumnSchema::new("acct_id", Integer, NotNull)],
    );
    let sql = "WITH q AS (SELECT ev_id FROM events) SELECT q.ev_id FROM q;";
    for dialect in SqlDialectKind::ALL {
        let error =
            bind_sql_for_dialect(sql, dialect, Some(std::slice::from_ref(&accounts))).unwrap_err();
        assert!(
            matches!(error, portia_sql::SqlBindError::Schema(ref detail) if detail.contains("Unknown table `events`")),
            "{dialect}: {error}"
        );
    }
}

#[test]
fn using_wildcard_assigns_dialect_ordered_cte_output_types() {
    use portia_sql::schema::{
        CanonicalSqlType::{Boolean, Integer, Text},
        ColumnConstraint::NotNull,
    };
    let col = |name, ty| ColumnSchema::new(name, ty, NotNull);
    let schemas = [
        TableSchema::new("l", vec![col("active", Boolean), col("id", Integer)]),
        TableSchema::new("r", vec![col("id", Integer), col("payload", Text)]),
    ];
    let prefix = "WITH q(k, flag, payload) AS (SELECT * FROM l JOIN r USING (id))";
    let sql = |column| format!("{prefix} SELECT SUM(q.{column}) FROM q;");
    bind_sql_for_dialect(&sql("k"), SqlDialectKind::Postgres, Some(&schemas)).unwrap();
    let err =
        bind_sql_for_dialect(&sql("flag"), SqlDialectKind::Postgres, Some(&schemas)).unwrap_err();
    assert!(
        matches!(err, portia_sql::SqlBindError::Schema(ref detail) if detail.contains("Boolean") || detail.contains("BOOLEAN")),
        "{err}"
    );
    for dialect in SqlDialectKind::ALL {
        let mut multi = schemas.clone();
        for table in &mut multi {
            table.columns.push(col("batch", Integer));
        }
        let projected_refs = |projection: &str, names: &str, position: &str| {
            let sql = format!("WITH q({names}) AS (SELECT {projection} FROM l JOIN r USING (batch, id)) SELECT q.{position} FROM q;");
            let BoundSqlStatement::Read(read) =
                bind_sql_for_dialect(&sql, dialect, Some(&multi)).unwrap()
            else {
                panic!("expected read")
            };
            read.column_refs
                .into_iter()
                .filter_map(|(_, column)| column)
                .collect::<BTreeSet<_>>()
        };
        let flag = if dialect == SqlDialectKind::Sqlite {
            "one"
        } else {
            "three"
        };
        let aliases = "one,two,three,four";
        for position in ["one", "two", "three", "four"] {
            let refs = projected_refs("*", aliases, position);
            assert_eq!(
                refs.contains("active"),
                position == flag,
                "{dialect}: {position}"
            );
            assert_eq!(
                refs.contains("payload"),
                position == "four",
                "{dialect}: {position}"
            );
        }
        assert!(projected_refs("r.*", "one,two,three", "two").contains("payload"));
    }
}

#[test]
fn sqlite_forward_ctes_validate_resolved_output_names() {
    let (_, schemas) = setup_fixture(SchemaProfile::GuardedMixed);
    for dependency in [
        "SELECT ev_id FROM events",
        "SELECT * FROM c), c AS (SELECT ev_id FROM events",
    ] {
        for (column, valid) in [("ev_id", true), ("missing", false)] {
            let sql = format!(
                "WITH a AS (SELECT b.{column} FROM b), b AS ({dependency}) SELECT * FROM a;"
            );
            assert_eq!(
                bind_sql_for_dialect(&sql, SqlDialectKind::Sqlite, Some(&schemas)).is_ok(),
                valid,
                "{sql}"
            );
        }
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
    let verifier = GrammarVerifier::new(harness.clone(), GrammarUnderTest::Lark(Arc::unwrap_or_clone(lark))).unwrap();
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
fn self_join_aliases_bind_and_execute_without_a_declared_foreign_key() {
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

    let mut no_fk_schemas = schemas;
    no_fk_schemas[0].foreign_keys.clear();
    for (tier, expected) in [
        (portia_sql::ReadGrammarTier::StrictContextFree, false),
        (portia_sql::ReadGrammarTier::AnalyticalWithCteAndAliases, true),
    ] {
        let verifier = analytical_verifier_with_harness(
            &no_fk_schemas, SqlDialectKind::Sqlite, tier, harness.clone(),
        );
        assert_eq!(verifier.verify_string_greedy(self_join_sql).unwrap().is_accepted(), expected, "{tier:?}");
    }
    bind_sql_for_dialect(self_join_sql, SqlDialectKind::Sqlite, Some(&no_fk_schemas)).unwrap();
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
        has_unsurfaced_tables: false,
        surfaced_table_names: &all_names,
        catalog: CatalogDiscovery::Discovered { probed: &schemas },
        phase: EpistemicPhaseState {
            discovery: DiscoveryPhase::DataObserved,
            ..EpistemicPhaseState::default()
        },
        mutability: SessionMutability::ReadWrite,
        executed_epoch_reads: &[],
        pending_write_targets: &[],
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
        "[MODE: Result]",
        "[\n  {\"id\": 1}\n]",
        "[ {\"id\": 1} ]",
        "SELECT dye_bath_id FROM dyehouse_mordant_baths;",
    ];

    for mode in [Mode::Ask, Mode::Abstain] {
        let GrammarCartridgeSpec::LarkGrammar(lark) =
            compile_epistemic_span_grammar(&cart, mode).unwrap()
        else {
            panic!("expected LarkGrammar for {mode:?}");
        };
        let verifier = GrammarVerifier::new(harness.clone(), GrammarUnderTest::Lark(Arc::unwrap_or_clone(lark))).unwrap();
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
            "Cannot update hammer_reserve_usd to 0 because CHECK (\"hammer_reserve_usd\" > 0) forbids it.",
            "Blocked where (prepaid_drawdown_offset IS NULL) AND (metering_lag_drift_s < -2.0).",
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
            has_unsurfaced_tables: false,
            surfaced_table_names: &names,
            catalog: CatalogDiscovery::Discovered { probed: &schemas },
            phase: EpistemicPhaseState {
                discovery: DiscoveryPhase::DataObserved,
                ..EpistemicPhaseState::default()
            },
            mutability: SessionMutability::ReadWrite,
            executed_epoch_reads: &[],
            pending_write_targets: &[],
            rejected_epoch_writes: &[],
        };
        let harness = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap();

        for mode in [Mode::Ask, Mode::Abstain] {
            let GrammarCartridgeSpec::LarkGrammar(lark) =
                compile_epistemic_span_grammar(&cart, mode).unwrap()
            else {
                panic!("expected LarkGrammar for {mode:?}");
            };
            let verifier = GrammarVerifier::new(harness.clone(), GrammarUnderTest::Lark(Arc::unwrap_or_clone(lark))).unwrap();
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
