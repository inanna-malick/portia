//! Pure-Rust `llguidance` + `toktrie` verification of prompt-blind (`∀prompt`) schema-typed
//! numeric vs. string literal comparisons and `UPDATE SET` specialization (`<= 350` LOC).

use lark_bpe_proptest::{GrammarAuditSuite, GrammarUnderTest, GrammarVerifier, TokenizerHarness};
use portia_core::{ColumnConstraint, ColumnSchema, GrammarCartridgeSpec, Mode, TableSchema};

use crate::backend::SqlDialectKind;
use crate::grammar_trie::{
    compile_portable_lark_grammar_for_schemas,
    compile_portable_lark_grammar_for_schemas_for_dialect,
};

fn build_sql_verifier(spec: GrammarCartridgeSpec) -> GrammarVerifier {
    let GrammarCartridgeSpec::LarkGrammar(lark) = spec else {
        panic!("expected LarkGrammar, got {spec:?}");
    };
    let merges = [
        b"SELECT ".to_vec(),
        b"UPDATE ".to_vec(),
        b" WHERE ".to_vec(),
        b" SET ".to_vec(),
        b"record_id".to_vec(),
        b"entity_slug".to_vec(),
        b"balance_credits".to_vec(),
        b"'levain-rye-01a'".to_vec(),
    ];
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(&merges, b"<|im_end|>")
        .expect("build synthetic SQL BPE tokenizer");
    GrammarVerifier::new(tokenizer, GrammarUnderTest::Lark(lark))
        .expect("compile specialized SQL Lark in llguidance")
}

fn fermentation_schema() -> Vec<TableSchema> {
    vec![TableSchema::new(
        "t",
        vec![
            ColumnSchema::new("record_id", "INTEGER", ColumnConstraint::PrimaryKey),
            ColumnSchema::new("entity_slug", "TEXT", ColumnConstraint::NotNull),
            ColumnSchema::new("balance_credits", "INTEGER", ColumnConstraint::NotNull),
            ColumnSchema::new("acidity_ph", "REAL", ColumnConstraint::NotNull),
            ColumnSchema::new("tier_code", "TEXT", ColumnConstraint::NotNull),
        ],
    )]
}

#[test]
fn typed_numeric_columns_reject_string_literal_and_like_while_preserving_valid_sql() {
    let schemas = fermentation_schema();
    for dialect in SqlDialectKind::ALL {
        let read_spec =
            compile_portable_lark_grammar_for_schemas_for_dialect(&schemas, Mode::Read, dialect);
        let read_verifier = build_sql_verifier(read_spec.clone());
        let GrammarCartridgeSpec::LarkGrammar(read_lark) = read_spec else {
            unreachable!()
        };

        let read_suite = GrammarAuditSuite {
            name: format!("typed_numeric_read_{dialect:?}"),
            grammar: GrammarUnderTest::Lark(read_lark),
            must_accept: vec![
                "SELECT * FROM t WHERE entity_slug = 'levain-rye-01a';".to_string(),
                "SELECT * FROM t WHERE record_id = 42;".to_string(),
                "SELECT * FROM t WHERE t.record_id = 42;".to_string(),
                "SELECT * FROM t WHERE record_id = balance_credits;".to_string(),
                "SELECT * FROM t WHERE record_id + 10 > 50;".to_string(),
                "SELECT * FROM t WHERE tier_code = 1;".to_string(),
                "SELECT * FROM t WHERE record_id IS NOT NULL;".to_string(),
                "SELECT * FROM t WHERE record_id IN (1, 2, 3);".to_string(),
                "SELECT * FROM t WHERE record_id BETWEEN 10 AND 20;".to_string(),
                "SELECT * FROM t WHERE entity_slug LIKE 'levain%';".to_string(),
                "SELECT COUNT(*), SUM(balance_credits) FROM t;".to_string(),
                "SELECT * FROM t WHERE record_id = (SELECT MAX(record_id) FROM t);".to_string(),
            ],
            must_reject: vec![
                "SELECT * FROM t WHERE record_id = 'levain-rye-01a';".to_string(),
                "SELECT * FROM t WHERE t.record_id = 'levain-rye-01a';".to_string(),
                "SELECT * FROM t WHERE 'levain-rye-01a' = record_id;".to_string(),
                "SELECT * FROM t WHERE record_id != 'x';".to_string(),
                "SELECT * FROM t WHERE acidity_ph = '4.2';".to_string(),
                "SELECT * FROM t WHERE record_id IN ('a', 'b');".to_string(),
                "SELECT * FROM t WHERE record_id BETWEEN '10' AND '20';".to_string(),
                "SELECT * FROM t WHERE record_id LIKE '10%';".to_string(),
                "SELECT * FROM t WHERE t.record_id NOT LIKE '%a%';".to_string(),
                "SELECT record_id = 'levain-rye-01a' FROM t;".to_string(),
            ],
            max_step_micros_budget: 100_000,
        };
        read_verifier
            .verify_batch_suite(&read_suite)
            .expect("typed numeric Read suite must pass llguidance");

        let write_spec =
            compile_portable_lark_grammar_for_schemas_for_dialect(&schemas, Mode::Write, dialect);
        let write_verifier = build_sql_verifier(write_spec.clone());
        let GrammarCartridgeSpec::LarkGrammar(write_lark) = write_spec else {
            unreachable!()
        };
        let write_suite = GrammarAuditSuite {
            name: format!("typed_numeric_write_{dialect:?}"),
            grammar: GrammarUnderTest::Lark(write_lark),
            must_accept: vec![
                "UPDATE t SET balance_credits = 1750 WHERE entity_slug = 'levain-rye-01a';"
                    .to_string(),
                "UPDATE t SET balance_credits = balance_credits + 50 WHERE record_id = 42;"
                    .to_string(),
                "UPDATE t SET entity_slug = 'levain-rye-02b' WHERE record_id = 42;".to_string(),
                "DELETE FROM t WHERE entity_slug = 'levain-rye-01a';".to_string(),
            ],
            must_reject: vec![
                "UPDATE t SET record_id = 'abc';".to_string(),
                "UPDATE t SET balance_credits = '1750' WHERE entity_slug = 'levain-rye-01a';"
                    .to_string(),
                "UPDATE t SET balance_credits = 1750 WHERE record_id = 'levain-rye-01a';"
                    .to_string(),
                "DELETE FROM t WHERE record_id = 'levain-rye-01a';".to_string(),
            ],
            max_step_micros_budget: 100_000,
        };
        write_verifier
            .verify_batch_suite(&write_suite)
            .expect("typed numeric Write suite must pass llguidance");
    }
}

#[test]
fn cross_table_type_conflict_and_pure_numeric_or_text_schemas_remain_well_formed() {
    let conflicting = vec![
        TableSchema::new(
            "t_num",
            vec![ColumnSchema::new("shared_key", "INTEGER", ColumnConstraint::PrimaryKey)],
        ),
        TableSchema::new(
            "t_txt",
            vec![ColumnSchema::new("shared_key", "TEXT", ColumnConstraint::PrimaryKey)],
        ),
    ];
    let conflict_verifier =
        build_sql_verifier(compile_portable_lark_grammar_for_schemas(&conflicting, Mode::Read));
    assert!(conflict_verifier
        .verify_string_greedy("SELECT * FROM t_txt WHERE shared_key = 'alpha';")
        .unwrap()
        .is_accepted());
    assert!(conflict_verifier
        .verify_string_greedy("SELECT * FROM t_num WHERE shared_key = 7;")
        .unwrap()
        .is_accepted());

    let all_numeric = vec![TableSchema::new(
        "nums",
        vec![
            ColumnSchema::new("id", "INTEGER", ColumnConstraint::PrimaryKey),
            ColumnSchema::new("score", "REAL", ColumnConstraint::NotNull),
        ],
    )];
    let num_read = build_sql_verifier(compile_portable_lark_grammar_for_schemas(&all_numeric, Mode::Read));
    assert!(num_read
        .verify_string_greedy("SELECT id, score + 1 FROM nums WHERE id = 10;")
        .unwrap()
        .is_accepted());
    assert!(!num_read
        .verify_string_greedy("SELECT * FROM nums WHERE id = 'ten';")
        .unwrap()
        .is_accepted());

    let all_text = vec![TableSchema::new(
        "docs",
        vec![ColumnSchema::new("slug", "TEXT", ColumnConstraint::PrimaryKey)],
    )];
    let txt_read = build_sql_verifier(compile_portable_lark_grammar_for_schemas(&all_text, Mode::Read));
    assert!(txt_read
        .verify_string_greedy("SELECT slug, COUNT(*) FROM docs WHERE slug = 'doc-1';")
        .unwrap()
        .is_accepted());
}
