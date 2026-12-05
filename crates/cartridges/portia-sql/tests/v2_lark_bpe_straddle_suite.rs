//! Straddled-BPE `llguidance` grammar verification suite for `portia-sql` hex-obfuscated schemas
//! powered by [`lark_bpe_proptest`].

use lark_bpe_proptest::{
    strategies::{arb_adversarial_bpe_merges, arb_token_partition_for_bytes},
    GrammarAuditSuite, GrammarUnderTest, GrammarVerifier, TokenizerHarness,
};
use portia_core::{GrammarCartridgeSpec, Mode};
use portia_sql::schema::TableSchema;
use portia_sql::grammar_trie::compile_portable_lark_grammar_for_schemas_for_dialect;
use portia_sql::relational_ast::RelationalSchemaGraph;
use portia_sql::SqlxMultiDbBackend;
use proptest::prelude::*;

fn hex_schema_lark_grammar() -> String {
    let conn = SqlxMultiDbBackend::open_in_memory().unwrap();
    conn.execute_raw_setup(
        "PRAGMA foreign_keys = ON;
         CREATE TABLE t_9f2 (c_19a INTEGER PRIMARY KEY, c_88d INTEGER NOT NULL, is_live BOOLEAN NOT NULL);
         CREATE TABLE t_4c1 (c_77b INTEGER NOT NULL REFERENCES t_9f2(c_19a), c_3e1 INTEGER NOT NULL);",
    )
    .unwrap();
    let graph = RelationalSchemaGraph::inspect_from_connection(&conn).unwrap();
    let tables: Vec<TableSchema> = graph.tables.values().cloned().collect();
    match compile_portable_lark_grammar_for_schemas_for_dialect(&tables, Mode::Read, portia_sql::SqlDialectKind::Sqlite) {
        GrammarCartridgeSpec::LarkGrammar(g) => std::sync::Arc::unwrap_or_clone(g),
        other => panic!("expected LarkGrammar, got {other:?}"),
    }
}

#[test]
fn hex_sqlite_lark_grammar_accepts_valid_join_and_rejects_hallucinated_think_columns() {
    let lark = hex_schema_lark_grammar();
    assert!(!lark.contains('`'), "portable Lark grammar must never emit backticks");
    let harness = TokenizerHarness::synthetic_byte_bpe(
        &[
            b"77b;".to_vec(),
            b"t_4c1.c_".to_vec(),
            b"c_77b".to_vec(),
            b" = ".to_vec(),
        ],
        b"<eos>",
    )
    .unwrap();
    let verifier = GrammarVerifier::new(harness, GrammarUnderTest::Lark(lark.clone())).unwrap();

    let must_accept = vec![
        "SELECT IFNULL(c_88d, 0) FROM t_9f2;".to_string(),
        "SELECT * FROM (SELECT * FROM t_9f2);".to_string(),
        "SELECT SUM(t_9f2.c_88d) FROM t_9f2 JOIN t_4c1 ON t_9f2.c_19a = t_4c1.c_77b WHERE t_9f2.is_live = TRUE AND t_9f2.is_live IS NOT FALSE;".to_string(),
        "SELECT \"c_88d\" FROM \"t_9f2\" WHERE \"is_live\" = FALSE LIMIT 5 OFFSET 1;".to_string(),
    ];
    for valid_sql in &must_accept {
        for dialect in [
            &sqlparser::dialect::SQLiteDialect {} as &dyn sqlparser::dialect::Dialect,
            &sqlparser::dialect::PostgreSqlDialect {},
            &sqlparser::dialect::AnsiDialect {},
        ] {
            sqlparser::parser::Parser::parse_sql(dialect, valid_sql)
                .unwrap_or_else(|e| panic!("dialect rejected {valid_sql}: {e}"));
        }
    }

    let suite = GrammarAuditSuite {
        name: "hex_fk_join_vs_think_decoy".to_string(),
        grammar: GrammarUnderTest::Lark(lark),
        must_accept,
        must_reject: vec![
            "SELECT SUM(t_9f2.c_88d) FROM t_9f2 JOIN t_4c1 ON t_9f2.c_19a = t_4c1.c_dead;"
                .to_string(),
            "SELECT `c_88d` FROM `t_9f2`;".to_string(),
            "SELECT c_88d FROM t_9f2 WHERE c_19a == 1;".to_string(),
            "SELECT c_88d FROM t_9f2 WHERE c_19a = ?1;".to_string(),
            "VALUES (1);".to_string(),
            "PRAGMA table_info(t_9f2);".to_string(),
            "DROP TABLE t_9f2;".to_string(),
            "SELECT bridge_cell_key_value_value_value_value.c_88d FROM t_9f2;".to_string(),
            "SELECT 11057\n\t- t_9f2.c_88d FROM t_9f2;".to_string(),
            "SELECT * FROM t_9f2\nJOINt_4c1;".to_string(),
            "SELECT * FROM t_9f2\nORDERBY;".to_string(),
            "SELECT * FROM t_9f2 LIMIT100;".to_string(),
            "SELECT net_read.c_88d FROM t_9f2;".to_string(),
        ],
        max_step_micros_budget: 250_000,
    };
    let receipt = verifier.verify_batch_suite(&suite).unwrap();
    assert_eq!(receipt.accepted_verified, 4);
    assert_eq!(receipt.rejected_verified, 13);
}

#[test]
fn correlation_alias_seals_mixed_case_keyword_glue_and_overlong_implicit_aliases() {
    let conn = SqlxMultiDbBackend::open_in_memory().unwrap();
    conn.execute_raw_setup(
        "PRAGMA foreign_keys = ON;
         CREATE TABLE client_workspaces (workspace_id INTEGER PRIMARY KEY, seat_cap INTEGER NOT NULL);
         CREATE TABLE usage_invoices (invoice_id INTEGER PRIMARY KEY, workspace_id INTEGER NOT NULL REFERENCES client_workspaces(workspace_id));",
    )
    .unwrap();
    let graph = RelationalSchemaGraph::inspect_from_connection(&conn).unwrap();
    let tables: Vec<TableSchema> = graph.tables.values().cloned().collect();
    let lark = match compile_portable_lark_grammar_for_schemas_for_dialect(
        &tables,
        Mode::Read,
        portia_sql::SqlDialectKind::Sqlite,
    ) {
        GrammarCartridgeSpec::LarkGrammar(g) => std::sync::Arc::unwrap_or_clone(g),
        other => panic!("expected LarkGrammar, got {other:?}"),
    };
    let harness = TokenizerHarness::synthetic_byte_bpe(
        &[b" LEFTJoin".to_vec(), b" ON_USAGE_".to_vec()],
        b"<eos>",
    )
    .unwrap();
    let verifier = GrammarVerifier::new(harness, GrammarUnderTest::Lark(lark.clone())).unwrap();
    let alias_30 = "a23456789012345678901234567890";
    let alias_31 = "a234567890123456789012345678901";
    assert_eq!(alias_30.len(), 30);
    assert_eq!(alias_31.len(), 31);
    let suite = GrammarAuditSuite {
        name: "correlation_alias_keyword_glue_and_width_seal".to_string(),
        grammar: GrammarUnderTest::Lark(lark),
        must_accept: vec![
            format!("SELECT {alias_30}.seat_cap FROM client_workspaces {alias_30};"),
            "SELECT cw.seat_cap FROM client_workspaces cw JOIN usage_invoiceS ui ON cw.workspace_id = ui.workspace_id;".to_string(),
        ],
        must_reject: vec![
            "SELECT * FROM client_workspaces LEFTJoinSeatMemberships;".to_string(),
            "SELECT * FROM client_workspaces JOIN usage_invoiceS ON_USAGE_INVOICE_POSTINGS;".to_string(),
            "SELECT * FROM client_workspaces inner_join_seats;".to_string(),
            "SELECT * FROM client_workspaces WHERE_active;".to_string(),
            format!("SELECT * FROM client_workspaces {alias_31};"),
            format!("SELECT * FROM client_workspaces AS {alias_31};"),
        ],
        max_step_micros_budget: 250_000,
    };
    let receipt = verifier.verify_batch_suite(&suite).unwrap();
    assert_eq!(receipt.accepted_verified, 2);
    assert_eq!(receipt.rejected_verified, 6);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn prop_hex_sql_lark_grammar_invariant_across_straddled_bpe_partitions(
        merges in arb_adversarial_bpe_merges(
            vec![b".c_".to_vec(), b"77b;".to_vec(), b" = t_".to_vec()],
            12,
        )
    ) {
        let lark = hex_schema_lark_grammar();
        let valid_sql = "SELECT t_9f2.c_88d FROM t_9f2 JOIN t_4c1 ON t_9f2.c_19a = t_4c1.c_77b;";
        let harness = TokenizerHarness::synthetic_byte_bpe(&merges, b"<eos>").unwrap();
        let part_strat = arb_token_partition_for_bytes(harness.clone(), valid_sql.as_bytes().to_vec());
        let mut runner = proptest::test_runner::TestRunner::deterministic();
        let partition = part_strat.new_tree(&mut runner).unwrap().current();
        let verifier = GrammarVerifier::new(harness, GrammarUnderTest::Lark(lark)).unwrap();
        let verdict = verifier.verify_string_under_partition(valid_sql, &partition).unwrap();
        prop_assert!(verdict.is_accepted(), "straddled BPE partition rejected valid SQL: {verdict:?}");
    }
}
