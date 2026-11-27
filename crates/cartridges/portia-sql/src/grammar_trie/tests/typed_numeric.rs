//! Pure-Rust `llguidance` + `toktrie` (synthetic BPE + cached `Qwen3.5` HF `tokenizer.json`)
//! verification of programmatic per-table `UPDATE`/`INSERT` arity & type specialization and
//! homonym-safe cross-table `SELECT`/`WHERE` column partitioning ().

use std::path::PathBuf;
use std::sync::OnceLock;

use lark_bpe_proptest::{
    strategies::{arb_adversarial_bpe_merges, arb_token_partition_for_bytes},
    GrammarAuditSuite, GrammarUnderTest, GrammarVerifier, TokenizerHarness,
};
use portia_core::{GrammarCartridgeSpec, Mode};
use crate::schema::{ColumnConstraint, ColumnSchema, TableSchema};
use proptest::prelude::*;

use crate::backend::SqlDialectKind;
use crate::grammar_trie::{
    compile_portable_lark_grammar_for_schemas,
    compile_portable_lark_grammar_for_schemas_for_dialect,
};

fn col_pk(name: &str, sql_type: &str) -> ColumnSchema {
    ColumnSchema::new(name, sql_type, ColumnConstraint::PrimaryKey)
}

fn col_nn(name: &str, sql_type: &str) -> ColumnSchema {
    ColumnSchema::new(name, sql_type, ColumnConstraint::NotNull)
}

fn synthetic_sql_tokenizer() -> TokenizerHarness {
    let merges = [
        b"SELECT ".to_vec(),
        b"UPDATE ".to_vec(),
        b"INSERT INTO ".to_vec(),
        b" VALUES (".to_vec(),
        b" WHERE ".to_vec(),
        b" SET ".to_vec(),
        b"record_id".to_vec(),
        b"entity_slug".to_vec(),
        b"balance_credits".to_vec(),
        b"'levain-rye-01a'".to_vec(),
        b" = '".to_vec(),
        b", '".to_vec(),
    ];
    TokenizerHarness::synthetic_byte_bpe(&merges, b"<|im_end|>")
        .expect("build synthetic SQL BPE tokenizer")
}

fn discover_qwen35_tokenizer_path() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let hub = PathBuf::from(home).join(".cache/huggingface/hub");
    for model_dir in [
        "models--Qwen--Qwen3.5-0.8B-Base",
        "models--Qwen--Qwen3.5-0.8B",
    ] {
        let Ok(entries) = std::fs::read_dir(hub.join(model_dir).join("snapshots")) else {
            continue;
        };
        let mut paths: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|d| d.path().join("tokenizer.json")))
            .filter(|p| p.is_file())
            .collect();
        paths.sort();
        if let Some(found) = paths.into_iter().next() {
            return Some(found);
        }
    }
    None
}

fn cached_qwen35_tokenizer() -> Option<TokenizerHarness> {
    static QWEN_TOK: OnceLock<Option<TokenizerHarness>> = OnceLock::new();
    QWEN_TOK
        .get_or_init(|| {
            let path = discover_qwen35_tokenizer_path()?;
            Some(
                TokenizerHarness::from_hf_tokenizer_json(&path)
                    .expect("load cached Qwen3.5 tokenizer.json into TokTrie"),
            )
        })
        .clone()
}

fn extract_lark(spec: GrammarCartridgeSpec) -> String {
    let GrammarCartridgeSpec::LarkGrammar(lark) = spec else {
        panic!("expected LarkGrammar, got {spec:?}");
    };
    lark
}

fn build_sql_verifier(spec: GrammarCartridgeSpec) -> GrammarVerifier {
    GrammarVerifier::new(
        synthetic_sql_tokenizer(),
        GrammarUnderTest::Lark(extract_lark(spec)),
    )
    .expect("compile specialized SQL Lark in llguidance")
}

fn verify_suite_on_synthetic_and_qwen35(suite: &GrammarAuditSuite) {
    GrammarVerifier::new(synthetic_sql_tokenizer(), suite.grammar.clone())
        .expect("compile Lark under synthetic BPE")
        .verify_batch_suite(suite)
        .expect("suite must pass under synthetic BPE");

    if let Some(qwen_tok) = cached_qwen35_tokenizer() {
        let mut qwen_suite = suite.clone();
        qwen_suite.max_step_micros_budget = 500_000;
        GrammarVerifier::new(qwen_tok, suite.grammar.clone())
            .expect("compile Lark under Qwen3.5 TokTrie")
            .verify_batch_suite(&qwen_suite)
            .expect("suite must pass under real Qwen3.5 248k TokTrie");
    }
}

fn fermentation_schema() -> Vec<TableSchema> {
    vec![TableSchema::new(
        "t",
        vec![
            col_pk("record_id", "INTEGER"),
            col_nn("entity_slug", "TEXT"),
            col_nn("balance_credits", "INTEGER"),
            col_nn("acidity_ph", "REAL"),
            col_nn("tier_code", "TEXT"),
        ],
    )]
}

#[test]
fn typed_numeric_columns_reject_string_literal_and_like_while_preserving_valid_sql() {
    let schemas = fermentation_schema();
    for dialect in SqlDialectKind::ALL {
        let read_lark = extract_lark(compile_portable_lark_grammar_for_schemas_for_dialect(
            &schemas,
            Mode::Read,
            dialect,
        ));
        let read_suite = GrammarAuditSuite {
            name: format!("typed_numeric_read_{dialect:?}"),
            grammar: GrammarUnderTest::Lark(read_lark),
            must_accept: vec![
                "SELECT * FROM t WHERE entity_slug = 'levain-rye-01a';".into(),
                "SELECT * FROM t WHERE record_id = 42;".into(),
                "SELECT * FROM t WHERE t.record_id = 42;".into(),
                "SELECT * FROM t WHERE record_id = balance_credits;".into(),
                "SELECT * FROM t WHERE record_id + 10 > 50;".into(),
                "SELECT * FROM t WHERE tier_code = 1;".into(),
                "SELECT * FROM t WHERE record_id IS NOT NULL;".into(),
                "SELECT * FROM t WHERE record_id IN (1, 2, 3);".into(),
                "SELECT * FROM t WHERE record_id BETWEEN 10 AND 20;".into(),
                "SELECT * FROM t WHERE entity_slug LIKE 'levain%';".into(),
                "SELECT COUNT(*), SUM(balance_credits) FROM t;".into(),
                "SELECT * FROM t WHERE record_id = (SELECT MAX(record_id) FROM t);".into(),
            ],
            must_reject: vec![
                "SELECT * FROM t WHERE record_id = 'levain-rye-01a';".into(),
                "SELECT * FROM t WHERE t.record_id = 'levain-rye-01a';".into(),
                "SELECT * FROM t WHERE 'levain-rye-01a' = record_id;".into(),
                "SELECT * FROM t WHERE record_id != 'x';".into(),
                "SELECT * FROM t WHERE acidity_ph = '4.2';".into(),
                "SELECT * FROM t WHERE record_id IN ('a', 'b');".into(),
                "SELECT * FROM t WHERE record_id BETWEEN '10' AND '20';".into(),
                "SELECT * FROM t WHERE record_id LIKE '10%';".into(),
                "SELECT * FROM t WHERE t.record_id NOT LIKE '%a%';".into(),
                "SELECT record_id = 'levain-rye-01a' FROM t;".into(),
            ],
            max_step_micros_budget: 100_000,
        };
        GrammarVerifier::new(synthetic_sql_tokenizer(), read_suite.grammar.clone())
            .unwrap()
            .verify_batch_suite(&read_suite)
            .unwrap();

        let write_lark = extract_lark(compile_portable_lark_grammar_for_schemas_for_dialect(
            &schemas,
            Mode::Write,
            dialect,
        ));
        let write_suite = GrammarAuditSuite {
            name: format!("typed_numeric_write_{dialect:?}"),
            grammar: GrammarUnderTest::Lark(write_lark),
            must_accept: vec![
                "UPDATE t SET balance_credits = 1750 WHERE entity_slug = 'levain-rye-01a';".into(),
                "UPDATE t SET balance_credits = balance_credits + 50 WHERE record_id = 42;".into(),
                "UPDATE t SET entity_slug = 'levain-rye-02b' WHERE record_id = 42;".into(),
                "DELETE FROM t WHERE entity_slug = 'levain-rye-01a';".into(),
            ],
            must_reject: vec![
                "UPDATE t SET record_id = 'abc';".into(),
                "UPDATE t SET balance_credits = '1750' WHERE entity_slug = 'levain-rye-01a';"
                    .into(),
                "UPDATE t SET balance_credits = 1750 WHERE record_id = 'levain-rye-01a';".into(),
                "DELETE FROM t WHERE record_id = 'levain-rye-01a';".into(),
            ],
            max_step_micros_budget: 100_000,
        };
        GrammarVerifier::new(synthetic_sql_tokenizer(), write_suite.grammar.clone())
            .unwrap()
            .verify_batch_suite(&write_suite)
            .unwrap();
    }
}

#[test]
fn per_table_insert_arity_positional_typing_and_scoped_columns_verified_on_qwen35_toktrie() {
    if discover_qwen35_tokenizer_path().is_some() {
        assert!(cached_qwen35_tokenizer().is_some());
    }
    for dialect in SqlDialectKind::ALL {
        let c1_gen = if dialect == SqlDialectKind::Sqlite {
            crate::schema::ColumnGenerationPolicy::GeneratedByDefaultIdentity
        } else {
            crate::schema::ColumnGenerationPolicy::None
        };
        let schemas = vec![
            TableSchema::new(
                "t",
                vec![
                    col_pk("c1", "INTEGER").with_generation(c1_gen),
                    col_nn("c2", "TEXT"),
                    col_nn("c3", "INTEGER"),
                ],
            ),
            TableSchema::new(
                "t2",
                vec![col_pk("col_only_in_t2", "INTEGER"), col_nn("label", "TEXT")],
            ),
        ];
        let write_lark = extract_lark(compile_portable_lark_grammar_for_schemas_for_dialect(
            &schemas,
            Mode::Write,
            dialect,
        ));
        let mut must_accept: Vec<String> = vec![
            "INSERT INTO t (c1, c2) VALUES (1, 'ok');".into(),
            "INSERT INTO t (c1, c2) VALUES (1, 'ok'), (2, 'fine');".into(),
            "INSERT INTO t (c1, c2, c3) VALUES (ROUND(1.5, 0), COALESCE('a', 'b'), 3);".into(),
            "INSERT INTO t VALUES (1, 'ok', 3);".into(),
            "INSERT INTO t VALUES (1, 'ok', 3), (4, 'next', NULL);".into(),
            "INSERT INTO t2 VALUES (10, 'alpha');".into(),
            "UPDATE t2 SET col_only_in_t2 = 9, label = 'beta' WHERE col_only_in_t2 = 10;".into(),
        ];
        let mut must_reject: Vec<String> = vec![
            "INSERT INTO t SELECT c1, c2, c3 FROM t;".into(),
            "INSERT INTO t (c1) SELECT col_only_in_t2 FROM t2;".into(),
            "INSERT INTO t (c1, c2) VALUES (1);".into(),
            "INSERT INTO t (c1, c2) VALUES (1, 'ok', 3);".into(),
            "INSERT INTO t (c1, c2) VALUES (1, 'ok'), (2);".into(),
            "INSERT INTO t (c1, c2) VALUES (COALESCE(1, 2));".into(),
            "INSERT INTO t (c1, c2, c3, c1) VALUES (1, 'ok', 3, 4);".into(),
            "INSERT INTO t VALUES (1, 'ok');".into(),
            "INSERT INTO t VALUES (1, 'ok', 3, 4);".into(),
            "INSERT INTO t VALUES ('bad_int', 'ok', 3);".into(),
            "INSERT INTO t VALUES (1, 'ok', 'bad_int');".into(),
            "INSERT INTO t (col_only_in_t2) VALUES (1);".into(),
            "INSERT INTO t (c1, c2, c3) VALUES (1, \"c2\", 3);".into(),
            "INSERT INTO t (c1, c2, c3) VALUES (1, c2, 3);".into(),
            "UPDATE t SET col_only_in_t2 = 1;".into(),
            "UPDATE t2 SET c1 = 1;".into(),
        ];
        if dialect == SqlDialectKind::Sqlite {
            must_accept.push("INSERT INTO t (c2) VALUES ('solo');".into());
        } else {
            must_reject.push("INSERT INTO t (c2) VALUES ('solo');".into());
        }
        let suite = GrammarAuditSuite {
            name: format!("per_table_insert_and_update_{dialect:?}"),
            grammar: GrammarUnderTest::Lark(write_lark),
            must_accept,
            must_reject,
            max_step_micros_budget: 150_000,
        };
        if dialect == SqlDialectKind::Sqlite {
            verify_suite_on_synthetic_and_qwen35(&suite);
        } else {
            GrammarVerifier::new(synthetic_sql_tokenizer(), suite.grammar.clone())
                .unwrap()
                .verify_batch_suite(&suite)
                .unwrap();
        }
    }
}

#[test]
fn cross_table_homonym_preserves_strict_numeric_select_and_per_table_update_typing() {
    let homonym_schemas = vec![
        TableSchema::new("t1", vec![col_pk("id", "INTEGER"), col_nn("v", "INTEGER")]),
        TableSchema::new(
            "t2",
            vec![
                col_pk("id", "INTEGER"),
                col_nn("v", "TEXT"),
                col_nn("col_only_in_t2", "INTEGER"),
            ],
        ),
    ];

    let read_suite = GrammarAuditSuite {
        name: "homonym_read_sqlite".into(),
        grammar: GrammarUnderTest::Lark(extract_lark(compile_portable_lark_grammar_for_schemas(
            &homonym_schemas,
            Mode::Read,
        ))),
        must_accept: vec![
            "SELECT * FROM t1 WHERE id = 42 AND v = 7;".into(),
            "SELECT * FROM t2 WHERE id = 42 AND v = 'slug';".into(),
            "SELECT * FROM t2 WHERE v LIKE 'sl%';".into(),
        ],
        must_reject: vec![
            "SELECT * FROM t1 WHERE id = 'slug';".into(),
            "SELECT * FROM t2 WHERE id = 'slug';".into(),
            "SELECT * FROM t1 WHERE 'slug' = id;".into(),
            "SELECT * FROM t1 WHERE id LIKE '1%';".into(),
        ],
        max_step_micros_budget: 150_000,
    };
    verify_suite_on_synthetic_and_qwen35(&read_suite);

    let write_suite = GrammarAuditSuite {
        name: "homonym_write_sqlite".into(),
        grammar: GrammarUnderTest::Lark(extract_lark(compile_portable_lark_grammar_for_schemas(
            &homonym_schemas,
            Mode::Write,
        ))),
        must_accept: vec![
            "UPDATE t1 SET v = 99 WHERE id = 1;".into(),
            "UPDATE t2 SET v = 'slug' WHERE id = 1;".into(),
            "INSERT INTO t1 VALUES (1, 42);".into(),
            "INSERT INTO t2 VALUES (1, 'slug', 5);".into(),
        ],
        must_reject: vec![
            "UPDATE t1 SET v = 'slug';".into(),
            "UPDATE t2 SET id = 'slug';".into(),
            "UPDATE t1 SET col_only_in_t2 = 1;".into(),
            "UPDATE t1 SET v = 1 WHERE id = 'slug';".into(),
            "INSERT INTO t1 VALUES (1, 'slug');".into(),
            "INSERT INTO t2 VALUES ('bad_id', 'slug', 5);".into(),
        ],
        max_step_micros_budget: 150_000,
    };
    verify_suite_on_synthetic_and_qwen35(&write_suite);

    let wide_cols: Vec<ColumnSchema> = (0..10)
        .map(|k| col_nn(&format!("c{k}"), "INTEGER"))
        .collect();
    let wide = build_sql_verifier(compile_portable_lark_grammar_for_schemas(
        &[TableSchema::new("wide", wide_cols)],
        Mode::Write,
    ));
    assert!(wide
        .verify_string_greedy(
            "INSERT INTO wide (c0,c1,c2,c3,c4,c5,c6,c7,c8) VALUES (1,2,3,4,5,6,7,8,9);"
        )
        .unwrap()
        .is_accepted());
    assert!(!wide
        .verify_string_greedy(
            "INSERT INTO wide (c0,c1,c2,c3,c4,c5,c6,c7,c8) VALUES (1,2,3,4,5,6,7,8);"
        )
        .unwrap()
        .is_accepted());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn prop_per_table_dml_invariant_across_straddled_bpe_partitions(
        merges in arb_adversarial_bpe_merges(
            vec![b") VALUES (".to_vec(), b" = '".to_vec(), b", 'ok');".to_vec()],
            10,
        )
    ) {
        let schemas = vec![
            TableSchema::new("t1", vec![col_pk("id", "INTEGER"), col_nn("v", "INTEGER")]),
            TableSchema::new("t2", vec![col_pk("id", "INTEGER"), col_nn("v", "TEXT")]),
        ];
        let lark = extract_lark(compile_portable_lark_grammar_for_schemas(&schemas, Mode::Write));
        let valid_sql = "INSERT INTO t2 (id, v) VALUES (7, 'ok');";
        let harness = TokenizerHarness::synthetic_byte_bpe(&merges, b"<eos>").unwrap();
        let part_strat = arb_token_partition_for_bytes(harness.clone(), valid_sql.as_bytes().to_vec());
        let mut runner = proptest::test_runner::TestRunner::deterministic();
        let partition = part_strat.new_tree(&mut runner).unwrap().current();
        let verifier = GrammarVerifier::new(harness, GrammarUnderTest::Lark(lark)).unwrap();
        prop_assert!(verifier.verify_string_under_partition(valid_sql, &partition).unwrap().is_accepted());
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]
    #[test]
    fn result_json_accepts_qwen_partitions(
        rows in proptest::collection::vec((-1000i32..1000, proptest::option::of(any::<bool>())), 0..4),
        seed in any::<u64>(),
    ) {
        let body = serde_json::json!({
            "rows": rows.into_iter().map(|(n,b)|serde_json::json!({"rate": f64::from(n)/10.0, "live":b})).collect::<Vec<_>>(),
            "summary": "Résumé \"ok\". 检查完毕。"
        });
        let text = format!("{body}\n</result>");
        let harness = cached_qwen35_tokenizer().unwrap_or_else(synthetic_sql_tokenizer);
        let mut runner = proptest::test_runner::TestRunner::new_with_rng(
            ProptestConfig::default(), proptest::test_runner::TestRng::from_seed(
                proptest::test_runner::RngAlgorithm::ChaCha, &seed.to_le_bytes().repeat(4)));
        let parts = arb_token_partition_for_bytes(harness.clone(), text.as_bytes().to_vec())
            .new_tree(&mut runner).unwrap().current();
        let grammar = extract_lark(portia_core::GrammarCartridgeSpec::result_payload());
        let verifier = GrammarVerifier::new(harness, GrammarUnderTest::Lark(grammar)).unwrap();
        let verdict = verifier.verify_string_under_partition(&text, &parts).unwrap();
        prop_assert!(verdict.is_accepted(), "{verdict:?}");
        if !cfg!(debug_assertions) {
            if let lark_bpe_proptest::TraceVerdict::Accepted {max_step_micros, ..} = verdict {
                prop_assert!(max_step_micros < 2_000, "mask step took {max_step_micros}µs");
            }
        }
    }
}

#[test]
fn result_close_suffix_and_unverified_write_row_limit_are_enforced() {
    let empty = r#"{"rows":[],"summary":"Saved."}"#;
    let stale = r#"{"rows":[{"value":42}],"summary":"Saved."}"#;
    for limit in [None, Some(0)] {
        let grammar = portia_core::GrammarCartridgeSpec::result_payload_with_row_limit(limit);
        let verifier = GrammarVerifier::new(
            synthetic_sql_tokenizer(),
            GrammarUnderTest::Lark(extract_lark(grammar)),
        )
        .unwrap();
        let accepts = |body: &str, suffix: &str| {
            verifier
                .verify_string_greedy(&format!("{body}{suffix}"))
                .unwrap()
                .is_accepted()
        };
        assert!(accepts(empty, "\n</result>"));
        assert_eq!(accepts(stale, "\n</result>"), limit.is_none());
        for malformed in [
            "",
            "</result>",
            " \n</result>",
            "\n\n</result>",
            "\n</sql>",
            "\nextra\n</result>",
            "}\n</result>",
        ] {
            assert!(!accepts(empty, malformed), "accepted suffix {malformed:?}");
        }
        assert!(
            !verifier
                .verify_string_greedy("{\"rows\": [], \"summary\": \"Saved.\"}\n</result>")
                .unwrap()
                .is_accepted(),
            "spaced outer envelope must be rejected"
        );
        assert!(
            !verifier
                .verify_string_greedy("{\"rows\":[{}],\"summary\":\"Saved.\"}\n</result>")
                .unwrap()
                .is_accepted(),
            "empty row object without columns must be rejected"
        );
    }
}

#[test]
fn result_span_grammar_preserves_qwen35_bpe_fork_tokens_64331_and_8631_at_pos2() {
    let grammar = extract_lark(portia_core::GrammarCartridgeSpec::result_payload());
    let non_empty = "{\"rows\":[{\"id\":1}],\"summary\":\"1 row.\"}\n</result>";
    let empty = "{\"rows\":[],\"summary\":\"Change committed and verified.\"}\n</result>";

    // Always verify under synthetic BPE, and additionally assert exact Qwen3.5 token IDs when cached.
    let synth_verifier = GrammarVerifier::new(
        synthetic_sql_tokenizer(),
        GrammarUnderTest::Lark(grammar.clone()),
    )
    .unwrap();
    assert!(synth_verifier
        .verify_string_greedy(non_empty)
        .unwrap()
        .is_accepted());
    assert!(synth_verifier
        .verify_string_greedy(empty)
        .unwrap()
        .is_accepted());

    if let Some(qwen_tok) = cached_qwen35_tokenizer() {
        let non_empty_ids = qwen_tok.tokenize_str(non_empty);
        let empty_ids = qwen_tok.tokenize_str(empty);
        // Pos 0..=2 on Qwen3.5 (vocab = 248,320):
        //   non-empty: [4754 '{"', 1748 'rows', 64331 '":[{"', ...]
        //   empty:     [4754 '{"', 1748 'rows', 8631 '":[', 27573 '],"', ...]
        assert_eq!(&non_empty_ids[..3], &[4754, 1748, 64331]);
        assert_eq!(&empty_ids[..4], &[4754, 1748, 8631, 27573]);

        let qwen_verifier =
            GrammarVerifier::new(qwen_tok.clone(), GrammarUnderTest::Lark(grammar)).unwrap();
        for ids in [&non_empty_ids, &empty_ids] {
            assert!(
                qwen_verifier
                    .verify_token_sequence_canonical(ids)
                    .unwrap()
                    .is_accepted(),
                "canonical Qwen3.5 trace must be accepted across row_obj boundary: {ids:?}"
            );
            assert!(
                qwen_verifier
                    .verify_token_sequence(ids)
                    .unwrap()
                    .is_accepted(),
                "unforced Qwen3.5 trace must be accepted across row_obj boundary: {ids:?}"
            );
        }

        let spin_ids = qwen_tok.tokenize_str(
            "{\"rows\":[{\"attempt_limit\":1000000000000000000000}],\"summary\":\"Spin.\"}\n</result>",
        );
        assert!(!qwen_verifier
            .verify_token_sequence_canonical(&spin_ids)
            .unwrap()
            .is_accepted());

        let min1_lark = extract_lark(portia_core::GrammarCartridgeSpec::result_payload_with_row_bounds(
            1, None,
        ));
        let min1_v =
            GrammarVerifier::new(qwen_tok.clone(), GrammarUnderTest::Lark(min1_lark)).unwrap();
        assert!(min1_v
            .verify_token_sequence_canonical(&non_empty_ids)
            .unwrap()
            .is_accepted());
        assert!(!min1_v
            .verify_token_sequence_canonical(&empty_ids)
            .unwrap()
            .is_accepted());

        let max0_lark = extract_lark(portia_core::GrammarCartridgeSpec::result_payload_with_row_bounds(
            0,
            Some(0),
        ));
        let max0_v = GrammarVerifier::new(qwen_tok, GrammarUnderTest::Lark(max0_lark)).unwrap();
        assert!(max0_v
            .verify_token_sequence_canonical(&empty_ids)
            .unwrap()
            .is_accepted());
        assert!(!max0_v
            .verify_token_sequence_canonical(&non_empty_ids)
            .unwrap()
            .is_accepted());
    }
}

#[test]
fn select_scoping_word_boundaries_dml_aggregates_and_required_text_pk() {
    let schemas = vec![
        TableSchema::new(
            "t1",
            vec![
                col_pk("id", "INTEGER")
                    .with_generation(crate::schema::ColumnGenerationPolicy::GeneratedByDefaultIdentity),
                col_nn("t1_only_num", "INTEGER"),
                col_nn("t1_only_txt", "TEXT"),
            ],
        ),
        TableSchema::new(
            "t2",
            vec![
                col_pk("id", "INTEGER"),
                col_nn("t2_only_num", "INTEGER"),
                col_nn("t2_only_txt", "TEXT"),
            ],
        ),
    ];

    let read_suite = GrammarAuditSuite {
        name: "select_scoping_and_word_boundaries_read".into(),
        grammar: GrammarUnderTest::Lark(extract_lark(compile_portable_lark_grammar_for_schemas(
            &schemas,
            Mode::Read,
        ))),
        must_accept: vec![
            "SELECT id, t1_only_num, t1_only_txt FROM t1 WHERE (id = 1) OR (t1_only_num = 2);".into(),
            "SELECT t1.id, t1_only_num, t2_only_txt FROM t1 JOIN t2 ON t1.id = t2.id WHERE t1.id > 0;".into(),
            "SELECT t1.t1_only_txt, SUM(t2.t2_only_num) FROM t1 JOIN t2 USING (id) GROUP BY t1.t1_only_txt HAVING SUM(t2.t2_only_num) >= 1;".into(),
            "SELECT id FROM t1 WHERE NOT EXISTS (SELECT 1 FROM t2 WHERE t2.id = t1.id);".into(),
            "SELECT id FROM t1 UNION ALL SELECT id FROM t2;".into(),
            "SELECT id FROM t1 WHERE id = 999999999999999999;".into(),
        ],
        must_reject: vec![
            // Cap compound_operator to at most 1 set operator:
            "SELECT id FROM t1 UNION ALL SELECT id FROM t2 UNION ALL SELECT id FROM t1;".into(),
            // Mandatory ON / USING on JOIN (0 comma cross-joins, 0 CROSS/NATURAL/unconstrained JOIN):
            "SELECT t1.id, t2.t2_only_txt FROM t1, t2 WHERE t1.id = t2.id;".into(),
            "SELECT t1.id, t2.t2_only_txt FROM t1 CROSS JOIN t2;".into(),
            "SELECT t1.id, t2.t2_only_txt FROM t1 NATURAL JOIN t2;".into(),
            "SELECT t1.id, t2.t2_only_txt FROM t1 JOIN t2;".into(),
            // Leading literal projections (`proj_lit_lhs`) banned:
            "SELECT 13054 FROM t1;".into(),
            "SELECT 1 + t1_only_num FROM t1;".into(),
            // Fused `FUNC_OPEN`, `CAST_OPEN`, and `EXISTS_OPEN` reject whitespace/SpongeBob spin:
            "SELECT COUNT (*) FROM t1;".into(),
            "SELECT SUM   (t1_only_num) FROM t1;".into(),
            "SELECT cOuNt(*) FROM t1;".into(),
            "SELECT CAST (id AS TEXT) FROM t1;".into(),
            "SELECT cAsT(id AS TEXT) FROM t1;".into(),
            "SELECT id FROM t1 WHERE EXISTS  (SELECT 1 FROM t2 WHERE t2.id = t1.id);".into(),
            // `NUMERIC_LITERAL` >18 integer digits rejected:
            "SELECT * FROM t1 WHERE id = 1000000000000000000;".into(),
            // Open-class table aliases, CTEs, derived tables, and Postgres-invalid HAVING column_alias:
            "SELECT a.id, t1_only_txt, b.t2_only_num FROM t1 a JOIN t2 b ON a.id = b.id;".into(),
            "SELECT net_read.id FROM t1;".into(),
            "SELECT * FROM (SELECT * FROM t1);".into(),
            "SELECT * FROM (t1 JOIN t2 ON t1.id = t2.id);".into(),
            "SELECT COUNT(*) AS cnt FROM t1 GROUP BY 1;".into(),
            "SELECT COUNT(*) AS cnt FROM t1 GROUP BY 'const';".into(),
            "WITH c AS (SELECT * FROM t1) SELECT * FROM c;".into(),
            "SELECT id, COUNT(*) AS cnt FROM t1 GROUP BY id HAVING cnt > 1;".into(),
            // Wildcard ALIAS_DOT_PREFIX "*" ([21] SELECT counted.*, SELECT e.*):
            "SELECT e.* FROM t1 AS e;".into(),
            "SELECT counted.* FROM t1;".into(),
            // Bare literal SELECT 1 outside EXISTS remains banned:
            "SELECT 1 FROM t1;".into(),
            "SELECT (SELECT 1 FROM t2) FROM t1;".into(),
            // Cross-table column mixed into 1-table SELECT / WHERE ([09]):
            "SELECT t1_only_num, t2_only_txt FROM t1;".into(),
            "SELECT * FROM t1 WHERE t2_only_num = 5;".into(),
            // Wrong explicit table qualifier:
            "SELECT t1.t2_only_num FROM t1 JOIN t2 ON t1.id = t2.id;".into(),
            // Unqualified shared column `id` in JOIN ([30]):
            "SELECT id, t1_only_num, t2_only_txt FROM t1 JOIN t2 ON t1.id = t2.id;".into(),
            "SELECT t1.id FROM t1 JOIN t2 ON id = t2.id;".into(),
            // Word-bounded SQL keywords & scannerless lexeme glue:
            "SELECT * FROM t1\nJOINt2;".into(),
            "SELECT * FROM t1\nJOINother;".into(),
            "SELECT * FROM t1\nORDERBY;".into(),
            "SELECT * FROM t1 LIMIT100;".into(),
            "WITH c AS (SELECT * FROM t1) SELECT * FROM c\nUPDATEXCEPT SELECT * FROM c;".into(),
            "SELECT * FROM t1 WHERE id = 1\nORDERBY100.id = 1;".into(),
            "SELECT * FROM t1 WHERE (id = 1)OR(id = 2);".into(),
            "SELECT * FROM t1 WHERE (id = 1)AND(id = 2);".into(),
            // Unbounded digit spin (>20 int digits) & >3 compound ops:
            "SELECT * FROM t1 WHERE id = 1000000000000000000000;".into(),
            "SELECT id FROM t1 UNION ALL SELECT id FROM t1 UNION ALL SELECT id FROM t1 UNION ALL SELECT id FROM t1 UNION ALL SELECT id FROM t1;".into(),
        ],
        max_step_micros_budget: 200_000,
    };
    verify_suite_on_synthetic_and_qwen35(&read_suite);

    // Single-table N == 1 WITHOUT self-FK omits `select_join_multi` and rejects both open aliases and `self_a`/`self_b`:
    let single_no_self_fk = vec![schemas[0].clone()];
    let single_lark = extract_lark(compile_portable_lark_grammar_for_schemas(
        &single_no_self_fk,
        Mode::Read,
    ));
    assert!(
        !single_lark.contains("select_join_multi"),
        "1-table schema without self-FK must emit `select_core : select_single_core` only"
    );
    let no_self_fk_verifier = GrammarVerifier::new(
        synthetic_sql_tokenizer(),
        GrammarUnderTest::Lark(single_lark),
    )
    .unwrap();
    assert!(!no_self_fk_verifier
        .verify_string_greedy("SELECT a.id, b.t1_only_txt FROM t1 a JOIN t1 b ON a.id = b.id;")
        .unwrap()
        .is_accepted());
    assert!(!no_self_fk_verifier
        .verify_string_greedy(
            "SELECT self_a.id, self_b.t1_only_txt FROM t1 AS self_a JOIN t1 AS self_b ON self_a.id = self_b.id;"
        )
        .unwrap()
        .is_accepted());

    // Closed Self-FK Escape Hatch: accepted strictly when `fk.parent_table == sc.table_name`,
    // and `self_a.` / `self_b.` binds strictly to that exact table's columns:
    let self_fk_table = TableSchema::new(
        "emp",
        vec![
            col_pk("emp_id", "INTEGER"),
            col_nn("mgr_id", "INTEGER"),
            col_nn("emp_name", "TEXT"),
        ],
    )
    .with_foreign_keys(vec![crate::schema::ForeignKeyEdge {
        child_table: "emp".into(),
        child_fk_column: "mgr_id".into(),
        parent_table: "emp".into(),
        parent_pk_column: "emp_id".into(),
        on_delete: crate::schema::ForeignKeyDeleteRule::Restrict,
    }]);
    for dialect in SqlDialectKind::ALL {
        let self_fk_suite = GrammarAuditSuite {
            name: format!("closed_self_fk_1tbl_{dialect:?}"),
            grammar: GrammarUnderTest::Lark(extract_lark(
                compile_portable_lark_grammar_for_schemas_for_dialect(
                    std::slice::from_ref(&self_fk_table),
                    Mode::Read,
                    dialect,
                ),
            )),
            must_accept: vec![
                "SELECT emp_id, emp_name FROM emp WHERE mgr_id = 1;".into(),
                "SELECT self_a.emp_id, self_b.emp_name FROM emp AS self_a JOIN emp AS self_b ON self_a.mgr_id = self_b.emp_id;".into(),
                "SELECT self_a.* FROM emp AS self_a LEFT JOIN emp AS self_b ON self_a.mgr_id = self_b.emp_id WHERE self_b.emp_id IS NULL;".into(),
            ],
            must_reject: vec![
                "SELECT emp_id FROM emp AS self_a JOIN emp AS self_b ON self_a.mgr_id = self_b.emp_id;".into(),
                "SELECT emp.emp_id FROM emp AS self_a JOIN emp AS self_b ON self_a.mgr_id = self_b.emp_id;".into(),
                "SELECT emp.emp_id FROM emp JOIN emp ON emp.mgr_id = emp.emp_id;".into(),
                "SELECT a.emp_id, b.emp_name FROM emp AS a JOIN emp AS b ON a.mgr_id = b.emp_id;".into(),
                "SELECT self_a.emp_id FROM emp AS self_a;".into(),
            ],
            max_step_micros_budget: 200_000,
        };
        if dialect == SqlDialectKind::Sqlite {
            verify_suite_on_synthetic_and_qwen35(&self_fk_suite);
        } else {
            GrammarVerifier::new(synthetic_sql_tokenizer(), self_fk_suite.grammar.clone())
                .unwrap()
                .verify_batch_suite(&self_fk_suite)
                .unwrap();
        }
    }

    let mixed_self_fk_schemas = vec![self_fk_table, schemas[1].clone()];
    let mixed_self_fk_verifier = build_sql_verifier(compile_portable_lark_grammar_for_schemas(
        &mixed_self_fk_schemas,
        Mode::Read,
    ));
    assert!(mixed_self_fk_verifier
        .verify_string_greedy(
            "SELECT self_a.emp_name, t2.t2_only_txt FROM emp AS self_a JOIN emp AS self_b ON self_a.mgr_id = self_b.emp_id JOIN t2 ON t2.id = self_a.emp_id;"
        )
        .unwrap()
        .is_accepted());
    assert!(!mixed_self_fk_verifier
        .verify_string_greedy(
            "SELECT self_a.t2_only_txt FROM emp AS self_a JOIN emp AS self_b ON self_a.mgr_id = self_b.emp_id;"
        )
        .unwrap()
        .is_accepted());

    // Mode::Write per-table scalar expressions (0 ALIAS_DOT_PREFIX, 0 top-level aggregates, subquery preserved)
    // + 2-state unseen/seen required non-Integer !has_default PK in INSERT:
    let write_schemas = vec![
        schemas[0].clone(),
        schemas[1].clone(),
        TableSchema::new(
            "text_pk_rules",
            vec![
                col_pk("rule_key", "TEXT"),
                col_nn("owner_slug", "TEXT"),
                col_nn("quota_cap", "INTEGER"),
            ],
        ),
    ];
    let write_suite = GrammarAuditSuite {
        name: "dml_scalar_and_required_text_pk_write".into(),
        grammar: GrammarUnderTest::Lark(extract_lark(compile_portable_lark_grammar_for_schemas(
            &write_schemas,
            Mode::Write,
        ))),
        must_accept: vec![
            "UPDATE t1 SET t1_only_num = t1.t1_only_num + 1 WHERE t1.id = 1;".into(),
            "DELETE FROM t1 WHERE id IN (SELECT MAX(id) FROM t2);".into(),
            "INSERT INTO text_pk_rules (rule_key, owner_slug, quota_cap) VALUES ('rk-1', 'west', 10);".into(),
            "INSERT INTO text_pk_rules (owner_slug, rule_key) VALUES ('west', 'rk-1');".into(),
            "INSERT INTO t1 (t1_only_num, t1_only_txt) VALUES (5, 'auto_rowid_ok');".into(),
        ],
        must_reject: vec![
            "UPDATE t1 SET t1_only_num = a.t1_only_num WHERE id = 1;".into(),
            "UPDATE t1 SET t1_only_num = t2.t2_only_num WHERE id = 1;".into(),
            "UPDATE t1 SET t1_only_num = MIN(t1_only_num);".into(),
            "DELETE FROM t1 WHERE COUNT(*) = 0;".into(),
            "UPDATE t1 SET id = id\nORDERBY100.id = 1;".into(),
            "UPDATE t1 SET t1_only_num = 1;".into(),
            "DELETE FROM t1;".into(),
            "UPDATE t1 SET t1_only_num = ABS (1) WHERE id = 1;".into(),
            "INSERT INTO t1 (t1_only_num, t1_only_txt) VALUES (5, LOWER ('ok'));".into(),
            "UPDATE t1 SET t1_only_num = 1, t1_only_txt = 'a', id = 1, t1_only_num = 2, t1_only_txt = 'b' WHERE id = 1;".into(),
            "INSERT INTO text_pk_rules (owner_slug, quota_cap) VALUES ('west', 10);".into(),
            "INSERT INTO text_pk_rules (owner_slug) VALUES ('west');".into(),
        ],
        max_step_micros_budget: 200_000,
    };
    verify_suite_on_synthetic_and_qwen35(&write_suite);
}

#[test]
fn using_pair_scoping_ungrouped_agg_ban_kleene_bounds_and_postgres_boolean_hold() {
    let three_tables = vec![
        TableSchema::new(
            "accounts",
            vec![
                col_pk("acct_id", "INTEGER"),
                col_nn("label", "TEXT"),
                col_nn("active", "BOOLEAN"),
            ],
        ),
        TableSchema::new(
            "events",
            vec![
                col_pk("evt_id", "INTEGER"),
                col_nn("acct_id", "INTEGER"),
                col_nn("delta", "INTEGER"),
            ],
        ),
        TableSchema::new(
            "unrelated_notes",
            vec![col_pk("note_id", "INTEGER"), col_nn("body", "TEXT")],
        ),
    ];

    let sqlite_read_suite = GrammarAuditSuite {
        name: "room3_three_table_using_agg_and_bounds_sqlite".into(),
        grammar: GrammarUnderTest::Lark(extract_lark(compile_portable_lark_grammar_for_schemas(
            &three_tables,
            Mode::Read,
        ))),
        must_accept: vec![
            // 2-of-3 table USING on shared column `acct_id` (both with and without projecting `acct_id`):
            "SELECT acct_id, label, delta FROM accounts JOIN events USING (acct_id);".into(),
            "SELECT accounts.label, SUM(events.delta) FROM accounts JOIN events USING (acct_id) GROUP BY accounts.label;".into(),
            "SELECT COUNT(*), COUNT(acct_id), COALESCE(SUM(delta), 0.0) AS sum_d FROM accounts JOIN events USING (acct_id);".into(),
            // Ungrouped aggregate wrappers:
            "SELECT COALESCE(SUM(delta), 0), ROUND(100.0 * SUM(delta) / NULLIF(COUNT(*), 0), 2) AS pct FROM events WHERE delta > 0;".into(),
            "SELECT label, COUNT(*) FROM accounts GROUP BY label;".into(),
            // SQLite still allows numeric boolean comparison:
            "SELECT label FROM accounts WHERE active = 1;".into(),
        ],
        must_reject: vec![
            // Arbitrary unshared USING columns rejected across 2-table and 3-table joins:
            "SELECT accounts.label FROM accounts JOIN events USING (label);".into(),
            "SELECT accounts.label FROM accounts JOIN unrelated_notes USING (acct_id);".into(),
            "SELECT accounts.label FROM accounts JOIN unrelated_notes USING (note_id);".into(),
            // Mixing bare columns with aggregates without GROUP BY rejected:
            "SELECT label, COUNT(*) FROM accounts;".into(),
            "SELECT COUNT(*), label FROM accounts;".into(),
            "SELECT COALESCE(label, 'x'), SUM(acct_id) FROM accounts;".into(),
            "SELECT acct_id, SUM(delta) FROM accounts JOIN events USING (acct_id);".into(),
            "SELECT label FROM accounts WHERE acct_id IN (SELECT acct_id, COUNT(*) FROM events);".into(),
            // Runaway Kleene AND (>6 ANDs) and projection (>16 columns) loops rejected:
            "SELECT label FROM accounts WHERE acct_id = 1 AND acct_id = 2 AND acct_id = 3 AND acct_id = 4 AND acct_id = 5 AND acct_id = 6 AND acct_id = 7 AND acct_id = 8;".into(),
            "SELECT label, label, label, label, label, label, label, label, label, label, label, label, label, label, label, label, label, label FROM accounts;".into(),
        ],
        max_step_micros_budget: 250_000,
    };
    verify_suite_on_synthetic_and_qwen35(&sqlite_read_suite);

    let pg_read_suite = GrammarAuditSuite {
        name: "room3_postgres_boolean_read".into(),
        grammar: GrammarUnderTest::Lark(extract_lark(
            compile_portable_lark_grammar_for_schemas_for_dialect(
                &three_tables,
                Mode::Read,
                SqlDialectKind::Postgres,
            ),
        )),
        must_accept: vec![
            "SELECT label, active FROM accounts WHERE active = TRUE AND active IS NOT FALSE;".into(),
            "SELECT label FROM accounts WHERE TRUE = active OR NOT active;".into(),
            "SELECT active, COUNT(active) FROM accounts GROUP BY active ORDER BY active ASC;".into(),
            "SELECT label FROM accounts WHERE active IN (TRUE, FALSE);".into(),
            "SELECT label FROM accounts WHERE EXISTS (SELECT 1 FROM accounts WHERE accounts.active = TRUE);".into(),
        ],
        must_reject: vec![
            "SELECT label FROM accounts WHERE active = 1;".into(),
            "SELECT label FROM accounts WHERE active = 0;".into(),
            "SELECT label FROM accounts WHERE 1 = active;".into(),
            "SELECT label FROM accounts WHERE accounts.active = 1;".into(),
            "SELECT label FROM accounts WHERE active > 0;".into(),
            "SELECT active + 1 FROM accounts;".into(),
            "SELECT SUM(active) FROM accounts;".into(),
            "SELECT label FROM accounts WHERE EXISTS (SELECT 1 FROM accounts WHERE accounts.active = 1);".into(),
        ],
        max_step_micros_budget: 250_000,
    };
    GrammarVerifier::new(synthetic_sql_tokenizer(), pg_read_suite.grammar.clone())
        .unwrap()
        .verify_batch_suite(&pg_read_suite)
        .unwrap();

    let pg_write_suite = GrammarAuditSuite {
        name: "room3_postgres_boolean_write".into(),
        grammar: GrammarUnderTest::Lark(extract_lark(
            compile_portable_lark_grammar_for_schemas_for_dialect(
                &three_tables[..1],
                Mode::Write,
                SqlDialectKind::Postgres,
            ),
        )),
        must_accept: vec![
            "UPDATE accounts SET active = FALSE WHERE acct_id = 1;".into(),
            "UPDATE accounts SET active = NOT active, label = 'x' WHERE active = TRUE;".into(),
            "INSERT INTO accounts VALUES (1, 'ok', TRUE);".into(),
            "DELETE FROM accounts WHERE active IS FALSE;".into(),
        ],
        must_reject: vec![
            "UPDATE accounts SET active = 1 WHERE acct_id = 1;".into(),
            "UPDATE accounts SET active = 'true' WHERE acct_id = 1;".into(),
            "UPDATE accounts SET acct_id = active WHERE acct_id = 1;".into(),
            "UPDATE accounts SET label = 'x' WHERE active = 1;".into(),
            "INSERT INTO accounts VALUES (1, 'ok', 1);".into(),
            "DELETE FROM accounts WHERE active = 0;".into(),
        ],
        max_step_micros_budget: 250_000,
    };
    GrammarVerifier::new(synthetic_sql_tokenizer(), pg_write_suite.grammar.clone())
        .unwrap()
        .verify_batch_suite(&pg_write_suite)
        .unwrap();
}

#[test]
fn using_where_having_scalar_funcs_five_plus_tables_three_table_chains_and_subqueries_hold() {
    let fk_edge = |child: &str, fk_col: &str, parent: &str, pk_col: &str| {
        crate::schema::ForeignKeyEdge {
            child_table: child.into(),
            child_fk_column: fk_col.into(),
            parent_table: parent.into(),
            parent_pk_column: pk_col.into(),
            on_delete: crate::schema::ForeignKeyDeleteRule::Restrict,
        }
    };

    // 6-table schema (`>= 5` probed relations: `left_nodes`, `node_links`, `right_targets`,
    // `leaf_details`, plus 2 distractors) covering `ThreeTableHierarchy`, `ManyToManyJunction`,
    // `MainGame`/`XHard` distractor tables, and `JunctionNoActiveLinks` correlated `NOT EXISTS`:
    let six_tables = vec![
        TableSchema::new(
            "left_nodes",
            vec![
                col_pk("left_id", "INTEGER"),
                col_nn("left_label", "TEXT"),
                col_nn("shared_note", "TEXT"),
            ],
        ),
        TableSchema::new(
            "node_links",
            vec![
                col_pk("left_id", "INTEGER"),
                col_pk("right_id", "INTEGER"),
                col_nn("link_weight", "INTEGER"),
                col_nn("shared_note", "TEXT"),
            ],
        )
        .with_foreign_keys(vec![
            fk_edge("node_links", "left_id", "left_nodes", "left_id"),
            fk_edge("node_links", "right_id", "right_targets", "right_id"),
        ]),
        TableSchema::new(
            "right_targets",
            vec![
                col_pk("right_id", "INTEGER"),
                col_nn("right_slug", "TEXT"),
                col_nn("target_cap", "INTEGER"),
            ],
        ),
        TableSchema::new(
            "leaf_details",
            vec![
                col_pk("leaf_id", "INTEGER"),
                col_nn("right_id", "INTEGER"),
                col_nn("leaf_score", "INTEGER"),
            ],
        )
        .with_foreign_keys(vec![fk_edge(
            "leaf_details",
            "right_id",
            "right_targets",
            "right_id",
        )]),
        TableSchema::new(
            "distractor_alpha",
            vec![col_pk("alpha_id", "INTEGER"), col_nn("alpha_txt", "TEXT")],
        ),
        TableSchema::new(
            "distractor_beta",
            vec![col_pk("beta_id", "INTEGER"), col_nn("beta_val", "INTEGER")],
        ),
    ];

    let read_suite = GrammarAuditSuite {
        name: "using_all_four_dead_ends_6tbl_read".into(),
        grammar: GrammarUnderTest::Lark(extract_lark(compile_portable_lark_grammar_for_schemas(
            &six_tables,
            Mode::Read,
        ))),
        must_accept: vec![
            // (a) & (b): Unqualified `USING (left_id)` in `WHERE`, `HAVING`, `ORDER BY`, and scalar/agg functions with `>= 5` tables probed:
            "SELECT COALESCE(left_id, 0) AS lid, left_label, link_weight FROM left_nodes JOIN node_links USING (left_id) WHERE left_id >= 10 AND COALESCE(left_id, 0) > 0 ORDER BY left_id DESC;".into(),
            "SELECT left_id, COALESCE(SUM(link_weight), 0) AS total_w FROM left_nodes LEFT JOIN node_links USING (left_id) WHERE left_id > 0 GROUP BY left_id HAVING COUNT(left_id) >= 1 AND left_id < 500 ORDER BY left_id ASC;".into(),
            // (c): 3-table join continuation after `USING` (`USING` -> `ON`, `ON` -> `USING`, and `USING` -> `USING` junction chain):
            "SELECT left_id, left_label, right_targets.right_slug FROM left_nodes JOIN node_links USING (left_id) JOIN right_targets ON node_links.right_id = right_targets.right_id WHERE left_id = 1;".into(),
            "SELECT left_nodes.left_label, right_id, right_slug FROM left_nodes JOIN node_links ON left_nodes.left_id = node_links.left_id JOIN right_targets USING (right_id) WHERE right_id = 5;".into(),
            "SELECT left_id, right_id, left_label, right_slug FROM left_nodes JOIN node_links USING (left_id) JOIN right_targets USING (right_id) WHERE left_id = 1 AND right_id = 5;".into(),
            // (d): `USING` on shared FK/PK columns inside `exists_subquery_stmt` and `subquery_stmt` when `>= 3` (here `6`) tables are probed:
            "SELECT left_id, left_label FROM left_nodes WHERE NOT EXISTS (SELECT 1 FROM node_links JOIN right_targets USING (right_id) WHERE node_links.left_id = left_nodes.left_id AND right_targets.target_cap > 0);".into(),
            "SELECT left_id FROM left_nodes WHERE left_id IN (SELECT node_links.left_id FROM node_links JOIN right_targets USING (right_id) WHERE right_targets.right_slug = 'LIVE');".into(),
        ],
        must_reject: vec![
            // Non-USING homonym `shared_note` must remain rejected unqualified even under `USING (left_id)`:
            "SELECT left_id, shared_note FROM left_nodes JOIN node_links USING (left_id);".into(),
            "SELECT left_id FROM left_nodes JOIN node_links USING (left_id) WHERE shared_note = 'x';".into(),
            // Unqualified `left_id` without `USING (left_id)` (`ON` join) must still be rejected:
            "SELECT left_id, left_label FROM left_nodes JOIN node_links ON left_nodes.left_id = node_links.left_id;".into(),
            "SELECT left_nodes.left_label FROM left_nodes JOIN node_links ON left_nodes.left_id = node_links.left_id WHERE left_id = 1;".into(),
            // Unshared `USING` column rejected both top-level and inside `EXISTS` subquery:
            "SELECT left_nodes.left_label FROM left_nodes JOIN right_targets USING (right_id);".into(),
            "SELECT left_id FROM left_nodes WHERE EXISTS (SELECT 1 FROM left_nodes JOIN right_targets USING (right_id));".into(),
            // Numeric typing preserved on unqualified `USING` column (`left_id = 'str'` rejected):
            "SELECT left_id FROM left_nodes JOIN node_links USING (left_id) WHERE left_id = 'not_int';".into(),
        ],
        max_step_micros_budget: 250_000,
    };
    verify_suite_on_synthetic_and_qwen35(&read_suite);
}

#[test]
fn wide_insert_above_32_cols_kleene_values_and_composite_integer_pks_hold() {
    let make_wide_table = |name: &str, ncols: usize| {
        let mut cols = Vec::with_capacity(ncols);
        cols.push(col_pk("row_id", "INTEGER"));
        for idx in 1..ncols {
            cols.push(col_nn(&format!("c{idx:02}"), "INTEGER").with_generation(crate::schema::ColumnGenerationPolicy::DefaultExpr));
        }
        TableSchema::new(name, cols)
    };

    let wide_36 = make_wide_table("deep_dungeon_36", 36);
    let wide_55 = make_wide_table("boss_floor_55", 55);
    let wide_85 = make_wide_table("mega_overflow_85", 85);
    let composite_without_rowid = TableSchema::new(
        "composite_kv",
        vec![
            col_pk("k1_slug", "TEXT"),
            col_pk("k2_epoch", "INTEGER"),
            col_nn("payload", "TEXT").with_generation(crate::schema::ColumnGenerationPolicy::DefaultExpr),
        ],
    );
    let pure_junction = TableSchema::new(
        "link_junction",
        vec![col_pk("left_id", "INTEGER"), col_pk("right_id", "INTEGER")],
    );

    let schemas = vec![
        wide_36,
        wide_55,
        wide_85,
        composite_without_rowid,
        pure_junction,
    ];
    let write_lark = extract_lark(compile_portable_lark_grammar_for_schemas(
        &schemas,
        Mode::Write,
    ));
    assert!(
        !write_lark.contains("{0,15}") && !write_lark.contains("{1,16}"),
        "DML grammar must use Kleene `*` / right-recursive chains instead of `{{0,15}}` counter unrolling"
    );

    let explicit_cols = |n: usize| -> String {
        let mut names = vec!["row_id".to_string()];
        for idx in 1..n {
            names.push(format!("c{idx:02}"));
        }
        names.join(", ")
    };
    let explicit_vals = |n: usize| -> String {
        (1..=n)
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let eighteen_tuples = (1..=18)
        .map(|k| format!("('slug-{k}', {k}, 'ok')"))
        .collect::<Vec<_>>()
        .join(", ");

    let suite = GrammarAuditSuite {
        name: "wide_insert_kleene_and_composite_pk_write".into(),
        grammar: GrammarUnderTest::Lark(write_lark),
        must_accept: vec![
            // 36-col (`DeepDungeon`) & 55-col (`ExtremeBossFloor`) positional and explicit INSERTs:
            format!(
                "INSERT INTO deep_dungeon_36 VALUES ({});",
                explicit_vals(36)
            ),
            format!(
                "INSERT INTO deep_dungeon_36 ({}) VALUES ({});",
                explicit_cols(36),
                explicit_vals(36)
            ),
            format!(
                "INSERT INTO boss_floor_55 ({}) VALUES ({});",
                explicit_cols(52),
                explicit_vals(52)
            ),
            format!("INSERT INTO boss_floor_55 VALUES ({});", explicit_vals(55)),
            // 85-col (`> 80` overflow) explicit & positional INSERTs:
            format!(
                "INSERT INTO mega_overflow_85 ({}) VALUES ({});",
                explicit_cols(85),
                explicit_vals(85)
            ),
            // Kleene `*` multi-row `VALUES` (`18 > 16` rows):
            format!(
                "INSERT INTO composite_kv (k1_slug, k2_epoch, payload) VALUES {eighteen_tuples};"
            ),
            // Composite PK `(k1_slug TEXT, k2_epoch INTEGER)` requires BOTH PK cols in any order:
            "INSERT INTO composite_kv (k1_slug, k2_epoch) VALUES ('a', 1);".into(),
            "INSERT INTO composite_kv (payload, k2_epoch, k1_slug) VALUES ('v', 1, 'a');".into(),
            // Junction `(left_id INTEGER, right_id INTEGER)` requires BOTH integer PK cols:
            "INSERT INTO link_junction (left_id, right_id) VALUES (10, 20);".into(),
            "INSERT INTO link_junction (right_id, left_id) VALUES (20, 10);".into(),
        ],
        must_reject: vec![
            // Exact column/value arity mismatch on `> 32`-col tables (`36` cols vs `35` or `40` vals, `52` cols vs `48` vals):
            format!(
                "INSERT INTO deep_dungeon_36 ({}) VALUES ({});",
                explicit_cols(36),
                explicit_vals(35)
            ),
            format!(
                "INSERT INTO deep_dungeon_36 ({}) VALUES ({});",
                explicit_cols(36),
                explicit_vals(40)
            ),
            format!(
                "INSERT INTO boss_floor_55 ({}) VALUES ({});",
                explicit_cols(52),
                explicit_vals(48)
            ),
            // CompositeWithoutRowid missing `INTEGER` PK member `k2_epoch`, missing `k1_slug`, or duplicating `k1_slug`:
            "INSERT INTO composite_kv (k1_slug, payload) VALUES ('a', 'v');".into(),
            "INSERT INTO composite_kv (k2_epoch, payload) VALUES (1, 'v');".into(),
            "INSERT INTO composite_kv (k1_slug, k1_slug, payload) VALUES ('a', 'b', 'v');".into(),
            // Junction table missing either integer PK column or duplicating one:
            "INSERT INTO link_junction (left_id) VALUES (10);".into(),
            "INSERT INTO link_junction (right_id) VALUES (20);".into(),
            "INSERT INTO link_junction (left_id, left_id) VALUES (10, 10);".into(),
        ],
        max_step_micros_budget: 250_000,
    };
    verify_suite_on_synthetic_and_qwen35(&suite);
}

#[test]
fn four_table_using_left_composite_collision_eight_table_all_shared_and_non_sqlite_int_pk_hold() {
    let fk_edge = |child: &str, fk_col: &str, parent: &str, pk_col: &str| {
        crate::schema::ForeignKeyEdge {
            child_table: child.into(),
            child_fk_column: fk_col.into(),
            parent_table: parent.into(),
            parent_pk_column: pk_col.into(),
            on_delete: crate::schema::ForeignKeyDeleteRule::Restrict,
        }
    };

    // 1. `[P1-4a]` 4-table left-composite duplicate `USING` hazard:
    //    `t_lead(lead_id, c_key)`, `t0(a_key, lead_id)`, `t1(a_key, c_key)`, `t3(c_key, v_num)`:
    //    both `t_lead` and `t1` carry `c_key`, so `(t_lead JOIN t0 ON ... JOIN t1 USING (a_key)) JOIN t3 USING (c_key)`
    //    and `(t0 JOIN t1 USING (a_key) JOIN t_lead ON ...) JOIN t3 USING (c_key)` MUST be rejected!
    let four_tables = vec![
        TableSchema::new(
            "t_lead",
            vec![col_pk("lead_id", "INTEGER"), col_nn("c_key", "INTEGER")],
        ),
        TableSchema::new(
            "t0",
            vec![col_pk("a_key", "INTEGER"), col_nn("lead_id", "INTEGER")],
        )
        .with_foreign_keys(vec![fk_edge("t0", "lead_id", "t_lead", "lead_id")]),
        TableSchema::new(
            "t1",
            vec![col_pk("a_key", "INTEGER"), col_nn("c_key", "INTEGER")],
        )
        .with_foreign_keys(vec![
            fk_edge("t1", "a_key", "t0", "a_key"),
            fk_edge("t1", "c_key", "t3", "c_key"),
        ]),
        TableSchema::new(
            "t3",
            vec![col_pk("c_key", "INTEGER"), col_nn("v_num", "INTEGER")],
        ),
    ];
    let four_suite = GrammarAuditSuite {
        name: "four_table_using_left_composite_collision".into(),
        grammar: GrammarUnderTest::Lark(extract_lark(compile_portable_lark_grammar_for_schemas(
            &four_tables,
            Mode::Read,
        ))),
        must_accept: vec![
            // Non-colliding 3-table 2-USING chain (`t0` lacks `c_key`, `t3` lacks `a_key`):
            "SELECT a_key, c_key, v_num FROM t0 JOIN t1 USING (a_key) JOIN t3 USING (c_key) WHERE v_num > 0;".into(),
            // Same-key 3-table USING chain (`t_lead`, `t1`, `t3` all coalesce `c_key` to 1 copy):
            "SELECT c_key, v_num FROM t_lead JOIN t1 USING (c_key) JOIN t3 USING (c_key);".into(),
            // Subquery 3-table 2-USING chain:
            "SELECT lead_id FROM t_lead WHERE EXISTS (SELECT 1 FROM t0 JOIN t1 USING (a_key) JOIN t3 USING (c_key) WHERE t3.v_num > 0);".into(),
        ],
        must_reject: vec![
            "SELECT t3.v_num FROM t_lead JOIN t0 ON t_lead.lead_id = t0.lead_id JOIN t1 USING (a_key) JOIN t3 USING (c_key);".into(),
            "SELECT t3.v_num FROM t0 JOIN t1 USING (a_key) JOIN t_lead ON t_lead.lead_id = t0.lead_id JOIN t3 USING (c_key);".into(),
            "SELECT lead_id FROM t_lead WHERE EXISTS (SELECT 1 FROM t_lead JOIN t0 ON t_lead.lead_id = t0.lead_id JOIN t1 USING (a_key) JOIN t3 USING (c_key));".into(),
        ],
        max_step_micros_budget: 250_000,
    };
    verify_suite_on_synthetic_and_qwen35(&four_suite);

    // 2. `[P1-4b]` `>= 7` tables (`8` tables, `\binom{8}{2} = 28 > 16`) all sharing `org_id`:
    //    high-index pair `(tbl_6, tbl_7)` works with unqualified & qualified `org_id` and in subqueries,
    //    while `ON` followed by `USING (org_id)` (`(tbl_0 JOIN tbl_1 ON ...) JOIN tbl_2 USING (org_id)`) is rejected:
    let eight_shared: Vec<TableSchema> = (0..8)
        .map(|i| {
            TableSchema::new(
                format!("tbl_{i}"),
                vec![
                    col_pk(&format!("pk_{i}"), "INTEGER"),
                    col_nn("org_id", "INTEGER"),
                    col_nn(&format!("val_{i}"), "INTEGER"),
                ],
            )
        })
        .collect();
    let eight_suite = GrammarAuditSuite {
        name: "eight_tables_all_shared_using".into(),
        grammar: GrammarUnderTest::Lark(extract_lark(compile_portable_lark_grammar_for_schemas(
            &eight_shared,
            Mode::Read,
        ))),
        must_accept: vec![
            "SELECT org_id, val_6, val_7 FROM tbl_6 JOIN tbl_7 USING (org_id) WHERE org_id = 42;".into(),
            "SELECT tbl_6.val_6, tbl_7.val_7, tbl_2.val_2 FROM tbl_6 JOIN tbl_7 USING (org_id) JOIN tbl_2 ON tbl_7.val_7 = tbl_2.val_2;".into(),
            "SELECT pk_0 FROM tbl_0 WHERE EXISTS (SELECT 1 FROM tbl_6 JOIN tbl_7 USING (org_id) WHERE tbl_7.val_7 > 0);".into(),
        ],
        must_reject: vec![
            // `ON` leaves 2 copies of `org_id` in `(tbl_0 ⋈ tbl_1)`, so trailing `USING (org_id)` fails on SQLite/Postgres:
            "SELECT tbl_0.val_0 FROM tbl_0 JOIN tbl_1 ON tbl_0.val_0 = tbl_1.val_1 JOIN tbl_2 USING (org_id);".into(),
            // After a trailing `ON tbl_2`, `org_id` appears in both `(tbl_6 ⋈ tbl_7)` and `tbl_2`, so unqualified `org_id` is ambiguous:
            "SELECT org_id, val_6 FROM tbl_6 JOIN tbl_7 USING (org_id) JOIN tbl_2 ON tbl_7.val_7 = tbl_2.val_2;".into(),
        ],
        max_step_micros_budget: 250_000,
    };
    GrammarVerifier::new(synthetic_sql_tokenizer(), eight_suite.grammar.clone())
        .unwrap()
        .verify_batch_suite(&eight_suite)
        .unwrap();

    // 3. `[P1-5]` Non-SQLite (`Postgres` / `MySql`) single-column `!has_default` `INTEGER PRIMARY KEY`
    //    must NOT be omitted in `INSERT`, while `has_default = true` may be omitted:
    let pg_pk_tables = vec![
        TableSchema::new(
            "manual_items",
            vec![col_pk("id", "INTEGER"), col_nn("label", "TEXT")],
        ),
        TableSchema::new(
            "serial_items",
            vec![
                col_pk("id", "INTEGER").with_generation(crate::schema::ColumnGenerationPolicy::DefaultExpr),
                col_nn("label", "TEXT"),
            ],
        ),
    ];
    for dialect in [SqlDialectKind::Postgres, SqlDialectKind::MySql] {
        let write_suite = GrammarAuditSuite {
            name: format!("non_sqlite_int_pk_insert_{dialect:?}"),
            grammar: GrammarUnderTest::Lark(extract_lark(
                compile_portable_lark_grammar_for_schemas_for_dialect(
                    &pg_pk_tables,
                    Mode::Write,
                    dialect,
                ),
            )),
            must_accept: vec![
                "INSERT INTO manual_items (id, label) VALUES (1, 'explicit');".into(),
                "INSERT INTO manual_items VALUES (1, 'explicit');".into(),
                "INSERT INTO serial_items (label) VALUES ('auto_default');".into(),
            ],
            must_reject: vec!["INSERT INTO manual_items (label) VALUES ('missing_pk');".into()],
            max_step_micros_budget: 250_000,
        };
        GrammarVerifier::new(synthetic_sql_tokenizer(), write_suite.grammar.clone())
            .unwrap()
            .verify_batch_suite(&write_suite)
            .unwrap();
    }
}
