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
use portia_sql::schema::{ColumnConstraint, ColumnSchema, TableSchema};
use proptest::prelude::*;

use portia_sql::backend::SqlDialectKind;
use portia_sql::grammar_trie::{
    compile_portable_lark_grammar_for_schemas_for_dialect,
};

/// Nothing discovered yet, `TaskStart`, `WriteConfirmState::Ready`, writable session.
fn cart_undiscovered<'a>(
    all_table_names: &'a [String],
) -> portia_sql::EpistemicSqlGrammarCartridge<'a> {
    portia_sql::EpistemicSqlGrammarCartridge {
        dialect: SqlDialectKind::Sqlite,
        surfaced_table_names: all_table_names,
        has_unsurfaced_tables: false,
        catalog: portia_sql::CatalogDiscovery::Undiscovered,
        phase: portia_sql::EpistemicPhaseState {
            discovery: portia_sql::DiscoveryPhase::TaskStart,
            ..Default::default()
        },
        mutability: portia_sql::SessionMutability::ReadWrite,
        executed_epoch_reads: &[],
        pending_write_targets: &[],
        rejected_epoch_writes: &[],
    }
}

/// Catalog discovered with `probed` schemas inspected and `DataObserved`, `WriteConfirmState::Ready`, writable session.
fn cart_probed<'a>(
    all_table_names: &'a [String],
    probed: &'a [TableSchema],
) -> portia_sql::EpistemicSqlGrammarCartridge<'a> {
    portia_sql::EpistemicSqlGrammarCartridge {
        catalog: portia_sql::CatalogDiscovery::Discovered { probed },
        phase: portia_sql::EpistemicPhaseState {
            discovery: portia_sql::DiscoveryPhase::DataObserved,
            ..Default::default()
        },
        ..cart_undiscovered(all_table_names)
    }
}

fn col_pk(name: &str, sql_type: &str) -> ColumnSchema {
    ColumnSchema::new(name, sql_type, ColumnConstraint::PrimaryKey)
}

fn col_nn(name: &str, sql_type: &str) -> ColumnSchema {
    ColumnSchema::new(name, sql_type, ColumnConstraint::NotNull)
}

fn synthetic_sql_tokenizer() -> TokenizerHarness {
    let merges = [
        b"SELECT ".to_vec(),
        b" AS".to_vec(),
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
    if let Some(explicit) = std::env::var_os("PORTIA_SQL_PLAN_TEST_TOKENIZER") {
        let path = PathBuf::from(explicit);
        assert!(path.is_file(), "PORTIA_SQL_PLAN_TEST_TOKENIZER must name a tokenizer file: {}", path.display());
        return Some(path);
    }
    let hub = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HF_HOME").map(|home| PathBuf::from(home).join("hub")))
        .or_else(|| {
            std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache/huggingface/hub"))
        })?;
    let snapshots = hub.join("models--Qwen--Qwen3.5-0.8B-Base/snapshots");
    let entries = match std::fs::read_dir(&snapshots) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
        Err(error) => panic!("cannot inspect {}: {error}", snapshots.display()),
    };
    entries
        .map(|entry| {
            entry
                .expect("read Qwen tokenizer snapshot")
                .path()
                .join("tokenizer.json")
        })
        .filter(|path| path.is_file())
        .min()
}

fn cached_qwen35_tokenizer() -> Option<(PathBuf, TokenizerHarness)> {
    static QWEN_TOK: OnceLock<Option<(PathBuf, TokenizerHarness)>> = OnceLock::new();
    QWEN_TOK
        .get_or_init(|| {
            let path = discover_qwen35_tokenizer_path()?;
            let tokenizer = TokenizerHarness::from_hf_tokenizer_json(&path)
                .unwrap_or_else(|err| panic!("cannot load {}: {err}", path.display()));
            Some((path, tokenizer))
        })
        .clone()
}

fn extract_lark(spec: GrammarCartridgeSpec) -> String {
    let GrammarCartridgeSpec::LarkGrammar(lark) = spec else {
        panic!("expected LarkGrammar, got {spec:?}");
    };
    std::sync::Arc::unwrap_or_clone(lark)
}

fn build_sql_verifier(spec: GrammarCartridgeSpec) -> GrammarVerifier {
    GrammarVerifier::with_limits(
        synthetic_sql_tokenizer(),
        GrammarUnderTest::Lark(extract_lark(spec)),
        lark_bpe_proptest::worker_parser_limits(),
    )
    .expect("compile specialized SQL Lark in llguidance")
}

fn verify_suite_on_synthetic_and_qwen35(suite: &GrammarAuditSuite) {
    GrammarVerifier::with_limits(synthetic_sql_tokenizer(), suite.grammar.clone(), lark_bpe_proptest::worker_parser_limits())
        .expect("compile Lark under synthetic BPE")
        .verify_batch_suite(suite)
        .expect("suite must pass under synthetic BPE");

    if let Some((_, qwen_tok)) = cached_qwen35_tokenizer() {
        let mut qwen_suite = suite.clone();
        qwen_suite.max_step_micros_budget = 500_000;
        GrammarVerifier::with_limits(qwen_tok, suite.grammar.clone(), lark_bpe_proptest::worker_parser_limits())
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
fn qwen_whitespace_cannot_loop_at_sql_syntax_boundaries() {
    use portia_sql::grammar_trie::compile_epistemic_span_grammar;
    use lark_bpe_proptest::TraceVerdict;

    let Some((_, tokenizer)) = cached_qwen35_tokenizer() else {
        return;
    };
    let schemas = [
        TableSchema::new(
            "records",
            vec![col_pk("id", "INTEGER"), col_nn("label", "TEXT"), col_nn("Total", "REAL")],
        ),
        TableSchema::new("links", vec![col_pk("id", "INTEGER")]),
    ];
    let names = vec!["records".to_owned(), "links".to_owned()];
    let cart = cart_probed(&names, &schemas);
    let space = tokenizer.tokenize_str(" ");
    assert_eq!(space, [220]);
    for (mode, prefixes, completions) in [
        (
            Mode::Read,
            vec![
                ("", 4),
                ("SELECT id FROM records WHERE id IN", 1),
                ("SELECT TOTAL", 12),
                ("SELECT COUNT", 12),
                ("SELECT CAST", 12),
                ("SELECT records.id FROM records JOIN links USING", 1),
                ("SELECT id FROM", 12),
                ("SELECT id FROM records WHERE (", 12),
                ("SELECT id,", 12),
            ],
            vec![
                "SELECT id FROM records WHERE id IN (1);",
                "SELECT Total FROM records;",
                "SELECT TOTAL(Total),COUNT(*) FROM records;",
                "SELECT TOTAL (Total),COUNT (*) FROM records;",
                "SELECT CAST (Total AS REAL) FROM records;",
                "SELECT records.id FROM records JOIN links USING (id);",
                "SELECT id FROM records WHERE label = 'two        words';",
            ],
        ),
        (
            Mode::Write,
            vec![("INSERT INTO links (id) VALUES", 1)],
            vec!["INSERT INTO links (id) VALUES (1),(2);"],
        ),
    ] {
        let grammar = compile_epistemic_span_grammar(&cart, mode).unwrap();
        let verifier = GrammarVerifier::with_limits(
            tokenizer.clone(),
            GrammarUnderTest::Lark(extract_lark(grammar)),
            lark_bpe_proptest::worker_parser_limits(),
        )
        .unwrap();
        for (prefix, max_spaces) in prefixes {
            let mut tokens = tokenizer.tokenize_str(prefix);
            let prefix_len = tokens.len();
            tokens.extend(std::iter::repeat_n(space[0], max_spaces + 1));
            let verdict = verifier.verify_token_sequence(&tokens).unwrap();
            assert!(
                matches!(verdict, TraceVerdict::MaskRejectedAtStep { step_index, token_id: 220, .. }
                if (prefix_len..=prefix_len + max_spaces).contains(&step_index)),
                "{prefix}: {verdict:?}"
            );
        }
        if mode == Mode::Read {
            for sql in ["SELECT TOTAL  (Total) FROM records;", "SELECT COUNT  (*) FROM records;"] {
                let span = format!("{sql}\n</sql>");
                assert!(!verifier.verify_string_greedy(&span).unwrap().is_accepted(), "{sql}");
            }
        }
        // The column Total and the SQLite aggregate TOTAL compete at this
        // checkpoint alongside single-space IMPLICIT_ALIAS and ungrouped
        // aggregate FROM-tail separation (kept well below the 250,000 worker
        // step_max_items limit).
        let completion_item_ceiling = if mode == Mode::Read { 100_000 } else { 35_000 };
        for sql in completions {
            let span = format!("{sql}\n</sql>");
            assert!(
                verifier
                    .verify_str_with_item_ceiling(&span, completion_item_ceiling)
                    .unwrap()
                    .is_accepted(),
                "{sql}"
            );
        }
    }
}

#[test]
fn explicit_cte_output_columns_bind_and_continue_after_a_correlated_aggregate() {
    let schemas = [
        TableSchema::new(
            "facts",
            vec![col_nn("units", "INTEGER"), col_nn("class_id", "INTEGER")],
        ),
        TableSchema::new(
            "classes",
            vec![col_nn("class_id", "INTEGER"), col_nn("label", "TEXT")],
        ),
        TableSchema::new(
            "tariffs",
            vec![
                col_nn("class_id", "INTEGER"),
                col_nn("unit_price", "INTEGER"),
                col_nn("day", "INTEGER"),
            ],
        ),
    ];
    let prefix = "WITH alternatives(tier,credit) AS (SELECT classes.label,SUM(facts.units*(SELECT tariffs.unit_price FROM tariffs WHERE tariffs.class_id=classes.class_id AND tariffs.day<=10 ORDER BY tariffs.day DESC LIMIT 1)) FROM facts JOIN classes ON classes.class_id IN (SELECT class_id FROM tariffs WHERE day<=facts.units) GROUP BY classes.class_id,classes.label ORDER BY classes.label)";
    let grammar = compile_portable_lark_grammar_for_schemas_for_dialect(&schemas, Mode::Read, portia_sql::SqlDialectKind::Sqlite);
    let verifier = build_sql_verifier(grammar);
    for tail in [
        "SELECT tier,credit FROM alternatives ORDER BY credit;",
        "SELECT MIN(credit),MAX(credit) FROM alternatives;",
        "SELECT credit FROM alternatives WHERE tier='Express';",
    ] {
        let sql = format!("{prefix} {tail}");
        let verdict = verifier.verify_string_greedy(&sql).unwrap();
        assert!(verdict.is_accepted(), "{sql}: {verdict:?}");
        portia_sql::bind_sql_for_dialect(&sql, SqlDialectKind::Sqlite, Some(&schemas)).unwrap();
    }
    for (inner, valid) in [
        ("SELECT class_id FROM tariffs WHERE day<=facts.units", true),
        ("SELECT class_id FROM tariffs JOIN classes ON tariffs.class_id=classes.class_id WHERE tariffs.day<=facts.units", false),
    ] {
        let sql = format!("SELECT facts.units FROM facts WHERE facts.class_id IN ({inner});");
        let verdict = verifier.verify_string_greedy(&sql).unwrap();
        assert_eq!(verdict.is_accepted(), valid, "{sql}: {verdict:?}");
        assert_eq!(
            portia_sql::bind_sql_for_dialect(&sql, SqlDialectKind::Sqlite, Some(&schemas)).is_ok(),
            valid,
            "{sql}",
        );
    }
}

#[test]
fn analytical_correlation_and_ctes_survive_wildcard_discovery() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};
    let schemas = [
        TableSchema::new("parent", vec![col_pk("id", "INTEGER")]),
        TableSchema::new(
            "junction",
            vec![col_pk("id", "INTEGER"), col_nn("pid", "INTEGER")],
        ),
    ];
    let verifier = build_sql_verifier(specialize_portable_lark_for_schemas_with_tier(
        &schemas,
        "start: select_stmt \";\"",
        Mode::Read,
        SqlDialectKind::Sqlite,
        &["SELECT * FROM parent;".into()],
        None,
        ReadGrammarTier::AnalyticalWithCteAndAliases,
    ));
    for (sql, expected) in [
        ("SELECT p.id FROM parent p WHERE NOT EXISTS (SELECT 1 FROM junction j WHERE j.pid = p.id);", true),
        ("SELECT p.id FROM parent p WHERE NOT EXISTS (SELECT 1 FROM junction WHERE pid = p.id);", true),
        ("WITH cte AS (SELECT p.id FROM parent p) SELECT cte.id FROM cte;", true),
        ("WITH cte AS (SELECT p.id FROM parent p) SELECT * FROM cte;", true),
        ("WITH q AS (SELECT id FROM junction), r AS (SELECT id FROM q) SELECT r.* FROM r;", true),
        ("WITH q AS (SELECT id FROM junction), r AS (SELECT id FROM q), s AS (SELECT id FROM r) SELECT s.* FROM s;", true),
        ("WITH numbered(number) AS (SELECT id FROM junction) SELECT numbered.* FROM numbered;", true),
        ("WITH cte AS (SELECT id FROM parent) SELECT p.* FROM junction p;", true),
        ("WITH cte AS (SELECT id FROM junction) SELECT p.* FROM parent p;", false),
        ("WITH parent AS (SELECT id FROM junction) SELECT * FROM parent;", false),
        ("WITH PARENT AS (SELECT id FROM junction) SELECT * FROM parent;", false),
        ("WITH parent(number) AS (SELECT id FROM junction) SELECT * FROM parent;", false),
        ("WITH PaReNt AS (SELECT id FROM junction) SELECT * FROM parent;", false),
        ("WITH parent AS (SELECT j.id FROM junction j) SELECT parent.* FROM parent;", false),
        ("WITH q AS (SELECT id FROM junction), parent AS (SELECT id FROM q) SELECT * FROM parent;", false),
        ("WITH q AS (SELECT id FROM junction), r AS (SELECT id FROM q), parent AS (SELECT id FROM r) SELECT parent.* FROM parent;", false),
        ("WITH other AS (SELECT id FROM junction) SELECT * FROM parent;", false),
        ("WITH cte AS (SELECT id FROM junction) SELECT * FROM PaReNt;", false),
        ("WITH cte AS (SELECT p.* FROM parent p) SELECT id FROM cte;", false),
        ("SELECT p.id FROM parent p JOIN junction j USING (id);", true),
        ("SELECT p.* FROM parent p WHERE p.id = 2;", true),
        ("SELECT * FROM junction;", true),
        ("SELECT * FROM parent;", false),
        ("SELECT p.* FROM parent p LIMIT 1;", false),
        ("SELECT p.id FROM parent p JOIN junction j USING (typo);", false),
        ("SELECT p.id FROM parent p WHERE EXISTS (SELECT j.typo FROM junction j);", false),
        ("SELECT p.id FROM parent p WHERE p.id IN (SELECT j.pid FROM junction j WHERE j.typo = p.id);", false),
        ("SELECT p.id FROM parent p WHERE EXISTS (SELECT 1 FROM junction j WHERE EXISTS (SELECT 1 FROM junction k));", true),
        ("SELECT p.id FROM parent p WHERE p.id IN (SELECT * FROM junction);", false),
        ("SELECT p.id FROM parent p WHERE p.id NOT IN (SELECT junction.* FROM junction);", false),
        ("SELECT p.id FROM parent p WHERE p.id IN (SELECT id, pid FROM junction);", false),
        ("SELECT p.id FROM parent p WHERE p.id IN (SELECT j.id, j.pid FROM junction j);", false),
        ("SELECT p.id FROM parent p WHERE (p.id) IN (SELECT (j.id), j.pid FROM junction j);", false),
        ("SELECT p.id FROM parent p WHERE p.id + 0 IN (SELECT (j.*) FROM junction j);", false),
        ("SELECT p.id FROM parent p WHERE p.id IN (SELECT (j.pid) FROM junction j WHERE j.id IN (SELECT k.id FROM junction k));", true),
        ("SELECT p.id FROM parent p WHERE p.id NOT IN (SELECT * FROM junction j);", false),
    ] {
        let verdict = verifier.verify_string_greedy(sql).unwrap();
        assert_eq!(verdict.is_accepted(), expected, "{sql}: {verdict:?}");
    }
}

#[test]
fn analytical_inner_columns_require_catalog_metadata() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};
    let verifier = build_sql_verifier(specialize_portable_lark_for_schemas_with_tier(
        &[TableSchema::new("parent", vec![]), TableSchema::new("junction", vec![])],
        "start: select_stmt \";\"", Mode::Read, SqlDialectKind::Sqlite, &[], None,
        ReadGrammarTier::AnalyticalWithCteAndAliases,
    ));
    for sql in [
        "SELECT * FROM parent p JOIN junction j USING (made_up);",
        "SELECT * FROM parent p WHERE EXISTS (SELECT j.made_up FROM junction j);",
        "SELECT * FROM parent p WHERE p.made_up IN (SELECT j.made_up FROM junction j);",
    ] {
        assert!(!verifier.verify_string_greedy(sql).unwrap().is_accepted(), "{sql}");
    }
}

#[test]
fn wide_schema_projection_aliases_continue_under_qwen_masks() {
    if let Some((path, tokenizer)) = cached_qwen35_tokenizer() {
        eprintln!("Qwen headroom tokenizer: {}", path.display());
        check_wide_projections(tokenizer, &[(16, 12, false), (20, 15, false), (16, 12, true), (50, 15, true)]);
    } else {
        assert!(
            !std::env::var_os("PORTIA_REQUIRE_QWEN_TOKENIZER")
                .is_some_and(|value| !value.is_empty() && value != "0"),
            "Qwen headroom gate requires tokenizer.json: run `hf download Qwen/Qwen3.5-0.8B-Base tokenizer.json` or set HF_HUB_CACHE to the populated hub cache"
        );
    }
}

#[test]
fn projection_aliases_under_synthetic_masks() {
    check_wide_projections(
        synthetic_sql_tokenizer(),
        &[(2, 3, false), (16, 12, false), (20, 15, false), (16, 12, true)],
    );
}

fn check_wide_projections(tokenizer: TokenizerHarness, shapes: &[(usize, usize, bool)]) {
    // Accommodates Qwen space-prefixed BPE fanout on single-space `" "` `IMPLICIT_ALIAS` and ungrouped `agg_from` split under ScopeClosure3 (16x12 peaks at 94.3k, 50x15 shared=true at 101.1k vs 250k worker step_max_items).
    const ITEM_CEILING: usize = 110_000;
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};
    let alias_token = tokenizer.tokenize_str(" AS");
    assert_eq!(alias_token.len(), 1);
    for &(tables, columns, shared) in shapes {
        let schemas: Vec<_> = (0..tables)
            .map(|table| {
                TableSchema::new(
                    format!("tab_{table}"),
                    (0..columns)
                        .map(|column| match (shared, table, column) {
                            (true, _, 1) => col_nn("id", "INTEGER"),
                            (true, 1, 2) => col_nn("tab_0", "INTEGER"),
                            _ => col_nn(&format!("val_{table}_{column}"), "INTEGER"),
                        })
                        .collect(),
                )
            })
            .collect();
        for tier in [
            ReadGrammarTier::StrictContextFree,
            ReadGrammarTier::AnalyticalWithCteAndAliases,
        ] {
            let case = format!("{tables}x{columns} shared={shared} {tier:?}");
            let grammar = specialize_portable_lark_for_schemas_with_tier(
                &schemas,
                "start: select_stmt \";\"",
                Mode::Read,
                SqlDialectKind::Sqlite,
                &[],
                None,
                tier,
            );
            let lark = extract_lark(grammar);
            let lark_bytes = lark.len();
            let verifier = GrammarVerifier::with_limits(
                tokenizer.clone(),
                GrammarUnderTest::Lark(lark),
                lark_bpe_proptest::worker_parser_limits(),
            )
            .unwrap_or_else(|err| panic!("{case}: {err}"));
            let mut peak_items = 0usize;
            let mut check = |sql: &str, accepted| {
                let verdict = verifier
                    .verify_str_with_item_ceiling(sql, ITEM_CEILING)
                    .unwrap_or_else(|err| {
                        panic!(
                            "Canary tripwire (exists to make Earley item growth visible; adjust ITEM_CEILING with a rationale comment for intentional grammar changes rather than golfing rules): {case}: {sql}: {err}"
                        )
                    });
                if let lark_bpe_proptest::TraceVerdict::Accepted { max_step_items, .. } = &verdict {
                    peak_items = peak_items.max(*max_step_items);
                }
                assert_eq!(verdict.is_accepted(), accepted, "{case}: {sql}: canonical-forcing and forcing-disabled: {verdict:?}");
            };
            if shared {
                for sql in [
                    "SELECT tab_0.id AS source_id FROM tab_0;",
                    "SELECT SUM(tab_0.id) AS total FROM tab_0;",
                    "SELECT COUNT(*) AS cnt FROM tab_0;",
                    "SELECT tab_1.tab_0 AS collision FROM tab_1;",
                ] {
                    assert!(tokenizer.tokenize_str(sql).contains(&alias_token[0]));
                    check(sql, true);
                }
                eprintln!("{case}: {lark_bytes} bytes, peak {peak_items} items");
                continue;
            }
            for (projection, accepted) in [
                ("SUM(val_0_0) AS total_val", true),
                ("COUNT(*) AS cnt", true),
                (
                    "SUM(CASE WHEN val_0_0 IS NOT NULL THEN val_0_0 ELSE 0 END) AS s",
                    true,
                ),
                ("tab_0.val_0_0 AS a", true),
                ("ROUND(COALESCE(val_0_0, 0), 2)", true),
                ("COALESCE(COALESCE(COALESCE(val_0_0, 0), 0), 0)", false),
                ("ROUND(CAST(ABS(val_0_0) AS INTEGER), 2)", false),
                ("CAST(COALESCE(SUM(ABS(val_0_0)), 0) AS INTEGER)", false),
                ("val_0_0 ASalias", false),
                ("val_0_0AS alias", false),
                ("tab_0.invented", false),
            ] {
                let sql = format!("SELECT {projection} FROM tab_0;");
                check(&sql, accepted);
            }
            check("SELECTx.val_0_0 FROM tab_0;", false);
            eprintln!("{case}: {lark_bytes} bytes, peak {peak_items} items");
        }
        if tables >= 16 && !shared {
            let grammar = specialize_portable_lark_for_schemas_with_tier(
                &schemas, "start: select_stmt \";\"", Mode::Read, SqlDialectKind::Sqlite,
                &["SELECT * FROM tab_0;".into()], None, ReadGrammarTier::AnalyticalWithCteAndAliases,
            );
            let verifier = GrammarVerifier::with_limits(
                tokenizer.clone(),
                GrammarUnderTest::Lark(extract_lark(grammar)),
                lark_bpe_proptest::worker_parser_limits(),
            ).unwrap();
            for (case, sql) in [
                ("NOT EXISTS / USING", "SELECT p.val_0_0 FROM tab_0 p WHERE NOT EXISTS (SELECT 1 FROM tab_1 j JOIN tab_1 k USING (val_1_0) WHERE j.val_1_0 = p.val_0_0);"),
                ("scalar IN", "SELECT p.val_0_0 FROM tab_0 p WHERE (p.val_0_0 + 0) IN (SELECT (j.val_1_0) FROM tab_1 j WHERE j.val_1_0 = p.val_0_0);"),
                ("non-shadowing wildcard CTE", "WITH summary AS (SELECT val_1_0 FROM tab_1) SELECT summary.* FROM summary;"),
                ("declared CTE column", "WITH q AS (SELECT val_1_0 AS fresh FROM tab_1) SELECT q.fresh FROM q;"),
            ] {
                let verdict = verifier.verify_str_with_item_ceiling(sql, ITEM_CEILING)
                    .unwrap_or_else(|err| {
                        panic!(
                            "Canary tripwire (exists to make Earley item growth visible; adjust ITEM_CEILING with a rationale comment for intentional grammar changes rather than golfing rules): {tables}x{columns} post-wildcard {case}: {err}"
                        )
                    });
                let lark_bpe_proptest::TraceVerdict::Accepted { max_step_items, .. } = verdict else {
                    panic!("{tables}x{columns} {case}: {verdict:?}");
                };
                eprintln!("{tables}x{columns} post-wildcard {case}: peak {max_step_items} items");
            }
            let shadowing = "WITH tab_0 AS (SELECT val_1_0 FROM tab_1) SELECT tab_0.* FROM tab_0;";
            let verdict = verifier.verify_str_with_item_ceiling(shadowing, ITEM_CEILING).unwrap();
            assert!(!verdict.is_accepted(), "{tables}x{columns} {shadowing}: {verdict:?}");
        }
    }
}

#[test]
fn nested_aggregates_follow_dialect_and_call_layout() {
    let schemas = [TableSchema::new("records", vec![col_nn("weight", "INTEGER"), col_nn("label", "TEXT"), col_nn("enabled", "BOOLEAN")])];
    for dialect in SqlDialectKind::ALL {
        let (aggregate, foreign) = match dialect {
            SqlDialectKind::Sqlite => ("TOTAL(weight)", "GROUP_CONCAT(label SEPARATOR ',')"),
            SqlDialectKind::Postgres => ("STRING_AGG(label, ',')", "TOTAL(weight)"),
            SqlDialectKind::MySql => ("GROUP_CONCAT(label SEPARATOR ',')", "TOTAL(weight)"),
        };
        let grammar = portia_sql::compile_portable_lark_grammar_for_schemas_for_dialect(&schemas, Mode::Read, dialect);
        let mut accepted = vec![
            format!("SELECT COALESCE({aggregate}, NULL) FROM records;"),
            "SELECT ROUND (weight), NULLIF (weight, 0), SUBSTR (label, 1) FROM records;".into(),
        ];
        if dialect == SqlDialectKind::Sqlite {
            accepted.push("SELECT COALESCE(GROUP_CONCAT(label, ','), '') FROM records;".into());
            accepted.push("SELECT (SELECT TOTAL(r.weight) FROM records r);".into());
        }
        let mut rejected = vec![format!("SELECT COALESCE({foreign}, NULL) FROM records;")];
        if dialect == SqlDialectKind::Postgres {
            rejected.push("SELECT SUM(r.enabled) FROM records r;".into());
        }
        verify_suite_on_synthetic_and_qwen35(&GrammarAuditSuite {
            name: format!("nested_dialect_aggregates_{dialect:?}"),
            grammar: GrammarUnderTest::Lark(extract_lark(grammar)),
            must_accept: accepted,
            must_reject: rejected,
            max_step_micros_budget: 500_000,
        });
    }
}

#[test]
fn scalar_depth_is_shared_by_string_calls_cast_and_dml() {
    let mut schemas = fermentation_schema();
    schemas.push(TableSchema::new("notes", vec![col_pk("note_id", "INTEGER")]));
    for (mode, expressions) in [
        (Mode::Read, vec![
            ("SELECT COALESCE(CASE WHEN SUM(balance_credits) > 1 AND COUNT(*) > 0 THEN SUM(balance_credits) ELSE 0 END, 0) FROM t;", true),
            ("SELECT COALESCE(CASE WHEN COUNT(*) > 1 AND COUNT(*) < 5 THEN SUM(balance_credits) ELSE 0 END, 0) FROM t;", true),
            ("SELECT COALESCE(CASE WHEN COUNT(*) > 1 OR COUNT(*) < 5 THEN ABS(ABS(SUM(balance_credits))) ELSE 0 END, 0) FROM t;", false),
            ("SELECT COALESCE(CASE WHEN balance_credits > 1 AND record_id > 0 THEN balance_credits ELSE 0 END, 0) FROM t;", true),
            ("SELECT CAST(balance_credits BETWEEN 1 AND 5 AS INTEGER) FROM t;", true),
            ("SELECT CAST(record_id IN (SELECT record_id FROM t) AS INTEGER) FROM t;", true),
            ("SELECT CAST(EXISTS(SELECT 1 FROM t) AS INTEGER) FROM t;", true),
            ("SELECT CAST(record_id IN (SELECT ABS(record_id) FROM t) AS INTEGER) FROM t;", true),
            ("SELECT CAST(record_id IN (SELECT ABS(ABS(record_id)) FROM t) AS INTEGER) FROM t;", false),
            ("SELECT CAST(CAST(EXISTS(SELECT 1 FROM t WHERE record_id > 0) AS INTEGER) AS INTEGER) FROM t;", true),
            ("SELECT CAST(CAST(EXISTS(SELECT 1 FROM t WHERE ABS(record_id) > 0) AS INTEGER) AS INTEGER) FROM t;", false),
            ("SELECT CAST(CAST(EXISTS(SELECT 1 FROM notes WHERE notes.note_id = t.record_id) AS INTEGER) AS INTEGER) FROM t;", true),
            ("SELECT CAST(CAST(EXISTS(SELECT 1 FROM notes WHERE ABS(notes.note_id) > t.record_id) AS INTEGER) AS INTEGER) FROM t;", false),
            ("SELECT CAST(CAST(EXISTS(SELECT 1 FROM notes WHERE notes.note_id = missing.record_id) AS INTEGER) AS INTEGER) FROM t;", false),
            ("SELECT CAST(EXISTS(SELECT 1 FROM t JOIN notes ON ABS(record_id) = note_id) AS INTEGER) FROM t;", true),
            ("SELECT CAST(EXISTS(SELECT 1 FROM t JOIN notes ON ABS(ABS(record_id)) = note_id) AS INTEGER) FROM t;", false),
            ("SELECT CAST(record_id IN (SELECT 1 FROM t) AS INTEGER) FROM t;", false),
            ("SELECT COALESCE(CASE WHEN record_id < 1 OR ABS(balance_credits) > 5 THEN 1 ELSE 0 END, 0) FROM t;", true),
            ("SELECT COALESCE(CASE WHEN record_id < 1 OR ABS(ABS(balance_credits)) > 5 THEN 1 ELSE 0 END, 0) FROM t;", false),
            ("SELECT LENGTH(TRIM(entity_slug)) FROM t;", true),
            ("SELECT COALESCE(NULLIF(TRIM(entity_slug), ''), 'x') FROM t;", false),
            ("SELECT LENGTH(TRIM(LOWER(entity_slug))) FROM t;", false),
        ]),
        (Mode::Write, vec![
            ("UPDATE t SET balance_credits = ABS(ROUND(balance_credits, 2)) WHERE record_id = 1;", true),
            ("UPDATE t SET balance_credits = ABS(ROUND(CAST(balance_credits AS INTEGER), 2)) WHERE record_id = 1;", false),
            ("INSERT INTO t VALUES (1, 'x', ABS(CAST(1 AS INTEGER)), 0, 'z');", true),
            ("INSERT INTO t VALUES (1, 'x', ABS(CAST(ROUND(1) AS INTEGER)), 0, 'z');", false),
        ]),
    ] {
        let verifier = build_sql_verifier(compile_portable_lark_grammar_for_schemas_for_dialect(&schemas, mode, portia_sql::SqlDialectKind::Sqlite));
        for (sql, accepted) in expressions {
            let verdict = verifier.verify_string_greedy(sql).unwrap();
            assert_eq!(verdict.is_accepted(), accepted, "{sql}: {verdict:?}");
        }
    }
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
            portia_sql::schema::ColumnGenerationPolicy::GeneratedByDefaultIdentity
        } else {
            portia_sql::schema::ColumnGenerationPolicy::None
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
            "INSERT INTO t SELECT c1, c2, c3 FROM t;".into(),
            "INSERT INTO t (c1) SELECT a.c1 FROM t a JOIN t2 b ON a.c1=b.col_only_in_t2;".into(),
            "INSERT INTO t (c1) SELECT col_only_in_t2 FROM t2;".into(),
            "INSERT INTO t VALUES (1, 'ok', 3);".into(),
            "INSERT INTO t VALUES (1, 'ok', 3), (4, 'next', NULL);".into(),
            "INSERT INTO t2 VALUES (10, 'alpha');".into(),
            "UPDATE t2 SET col_only_in_t2 = 9, label = 'beta' WHERE col_only_in_t2 = 10;".into(),
        ];
        let mut must_reject: Vec<String> = vec![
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
        if dialect == SqlDialectKind::Postgres {
            must_reject.extend([
                "INSERT INTO t VALUES (TRUE, 'ok', 3);".into(),
                "INSERT INTO t VALUES (CURRENT_DATE, 'ok', 3);".into(),
                "INSERT INTO t VALUES (CAST(1 AS BOOLEAN), 'ok', 3);".into(),
            ]);
        }
        let with_default = "INSERT INTO t VALUES (1, 'ok', DEFAULT), (2, DEFAULT, 3);".to_owned();
        if dialect == SqlDialectKind::Sqlite {
            must_reject.push(with_default);
        } else {
            must_accept.push(with_default);
            must_reject.push("INSERT INTO t VALUES (1, 'ok', DEFAULT + 1);".into());
        }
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
        grammar: GrammarUnderTest::Lark(extract_lark(compile_portable_lark_grammar_for_schemas_for_dialect(
            &homonym_schemas,
            Mode::Read,
            portia_sql::SqlDialectKind::Sqlite,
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
        grammar: GrammarUnderTest::Lark(extract_lark(compile_portable_lark_grammar_for_schemas_for_dialect(
            &homonym_schemas,
            Mode::Write,
            portia_sql::SqlDialectKind::Sqlite,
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
    let wide = build_sql_verifier(compile_portable_lark_grammar_for_schemas_for_dialect(
        &[TableSchema::new("wide", wide_cols)],
        Mode::Write,
        portia_sql::SqlDialectKind::Sqlite,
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
        let lark = extract_lark(compile_portable_lark_grammar_for_schemas_for_dialect(&schemas, Mode::Write, portia_sql::SqlDialectKind::Sqlite));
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
        let harness = cached_qwen35_tokenizer().map(|(_, tokenizer)| tokenizer).unwrap_or_else(synthetic_sql_tokenizer);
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

    if let Some((_, qwen_tok)) = cached_qwen35_tokenizer() {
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

mod select_scoping;

#[test]
fn bounded_subquery_predicates_preserve_types_scope_and_remaining_calls() {
    let schemas = vec![
        TableSchema::new(
            "t",
            vec![
                col_pk("record_id", "INTEGER"),
                col_nn("balance_credits", "INTEGER"),
                col_nn("entity_slug", "TEXT"),
                col_nn("enabled", "BOOLEAN"),
            ],
        ),
        TableSchema::new("notes", vec![col_pk("note_id", "INTEGER")]),
    ];
    for dialect in [
        SqlDialectKind::Sqlite,
        SqlDialectKind::Postgres,
        SqlDialectKind::MySql,
    ] {
        let cast_type = if dialect == SqlDialectKind::MySql {
            "SIGNED"
        } else {
            "INTEGER"
        };
        let verifier = build_sql_verifier(compile_portable_lark_grammar_for_schemas_for_dialect(
            &schemas,
            Mode::Read,
            dialect,
        ));
        for (source, predicate, no_calls, one_call) in [
            ("FROM t WHERE", "t.balance_credits = 7", true, true),
            (
                "FROM t WHERE",
                "t.balance_credits = 'invalid'",
                false,
                false,
            ),
            (
                "FROM t WHERE",
                "'invalid' = t.balance_credits",
                false,
                false,
            ),
            ("FROM t WHERE", "t.entity_slug = 'active'", true, true),
            (
                "FROM t WHERE",
                "t.balance_credits BETWEEN 1 AND 7",
                true,
                true,
            ),
            (
                "FROM t WHERE",
                "t.balance_credits LIKE 'invalid'",
                false,
                false,
            ),
            (
                "FROM t WHERE",
                "t.balance_credits IN (1, 'invalid')",
                false,
                false,
            ),
            (
                "FROM t WHERE",
                "t.record_id = 1 AND t.balance_credits = 'invalid'",
                false,
                false,
            ),
            (
                "FROM notes WHERE",
                "notes.note_id = t.record_id",
                true,
                true,
            ),
            (
                "FROM notes WHERE",
                "notes.note_id = missing.record_id",
                false,
                false,
            ),
            ("FROM t WHERE", "ABS(t.balance_credits) = 7", false, true),
            (
                "FROM t WHERE",
                "ABS(ABS(t.balance_credits)) = 7",
                false,
                false,
            ),
            (
                "FROM t JOIN notes ON",
                "t.record_id = notes.note_id",
                true,
                true,
            ),
            (
                "FROM t JOIN notes ON",
                "t.balance_credits = 'invalid'",
                false,
                false,
            ),
            (
                "FROM t JOIN notes ON",
                "ABS(t.record_id) = notes.note_id",
                false,
                true,
            ),
            (
                "FROM t JOIN notes ON",
                "ABS(ABS(t.record_id)) = notes.note_id",
                false,
                false,
            ),
            ("FROM t WHERE", "t.enabled = TRUE", true, true),
            ("FROM t JOIN notes ON", "t.enabled = TRUE", true, true),
        ] {
            for (casts, accepted) in [(2, no_calls), (1, one_call)] {
                let mut body = format!("EXISTS(SELECT 1 {source} {predicate})");
                for _ in 0..casts {
                    body = format!("CAST({body} AS {cast_type})");
                }
                let sql = format!("SELECT {body} FROM t;");
                let verdict = verifier.verify_string_greedy(&sql).unwrap();
                assert_eq!(
                    verdict.is_accepted(),
                    accepted,
                    "{dialect:?}: {sql} -> {verdict:?}"
                );
            }
        }
        if dialect == SqlDialectKind::Postgres {
            for (source, predicate) in [
                ("FROM t WHERE", "t.enabled < TRUE"),
                ("FROM t JOIN notes ON", "t.enabled = 1"),
            ] {
                for body in [
                    format!("CAST(EXISTS(SELECT 1 {source} {predicate}) AS INTEGER)"),
                    format!(
                        "CAST(CAST(EXISTS(SELECT 1 {source} {predicate}) AS INTEGER) AS INTEGER)"
                    ),
                ] {
                    let sql = format!("SELECT {body} FROM t;");
                    let verdict = verifier.verify_string_greedy(&sql).unwrap();
                    assert!(!verdict.is_accepted(), "{sql} -> {verdict:?}");
                }
            }
        }
    }
}

#[test]
fn wide_using_paths_only_expose_qualifiers_already_consumed() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};
    use lark_bpe_proptest::TraceVerdict;

    let schemas = [
        ("accounts", vec!["acct_id", "credits"]),
        ("links", vec!["acct_id", "zone_id"]),
        ("zones", vec!["zone_id", "quota"]),
        ("parcels", vec!["weight"]),
        ("bins", vec!["volume"]),
        ("depots", vec!["capacity"]),
        ("routes", vec!["distance"]),
    ].map(|(name, columns)| TableSchema::new(name, columns.into_iter().map(|col| col_nn(col, "INTEGER")).collect()));
    let limits = lark_bpe_proptest::worker_parser_limits();
    let tokenizer = TokenizerHarness::synthetic_byte_bpe(
        &[b"\"ROUTES\".".to_vec(), b"routes.".to_vec(), b"links.".to_vec()], b"<eos>"
    ).unwrap();
    for tier in [ReadGrammarTier::StrictContextFree, ReadGrammarTier::AnalyticalWithCteAndAliases] {
        let grammar = specialize_portable_lark_for_schemas_with_tier(&schemas, "start: select_stmt \";\"", Mode::Read, SqlDialectKind::Sqlite, &[], None, tier);
        let verifier = GrammarVerifier::with_limits(tokenizer.clone(), GrammarUnderTest::Lark(extract_lark(grammar)), limits.clone()).unwrap_or_else(|error| panic!("{tier:?} USING grammar: {error}"));
        for sql in [
            "SELECT acct_id FROM accounts JOIN links USING (acct_id) WHERE links.zone_id = acct_id;",
            "SELECT acct_id FROM parcels JOIN accounts ON parcels.weight = accounts.credits JOIN links USING (acct_id) JOIN bins ON bins.volume = acct_id;",
            "SELECT acct_id,zone_id FROM accounts JOIN links USING (acct_id) JOIN zones USING (zone_id) WHERE zones.quota = acct_id;",
            "SELECT weight FROM parcels WHERE EXISTS (SELECT 1 FROM accounts JOIN links USING (acct_id) WHERE acct_id = parcels.weight);",
            "SELECT weight FROM parcels WHERE EXISTS (SELECT 1 FROM accounts JOIN links USING (acct_id) JOIN zones USING (zone_id) WHERE zone_id = parcels.weight);",
        ] {
            portia_sql::bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)).unwrap();
            let verdict = verifier.verify_str_with_item_ceiling(sql, limits.step_max_items).unwrap();
            assert!(verdict.is_accepted(), "{tier:?} {sql}: {verdict:?}");
        }
        // Joining the second owner with ON keeps both zone_id columns.
        // Only a second USING(zone_id) may introduce that group's bare term.
        for sql in [
            "SELECT acct_id,zone_id FROM accounts JOIN links USING (acct_id) JOIN zones ON links.zone_id=zones.zone_id;",
            "SELECT zone_id,acct_id FROM accounts JOIN links USING (acct_id) JOIN zones ON links.zone_id=zones.zone_id;",
            "SELECT acct_id FROM accounts JOIN links USING (acct_id) JOIN zones ON links.zone_id=zones.zone_id WHERE zone_id = 1;",
            "SELECT weight FROM parcels WHERE EXISTS (SELECT 1 FROM accounts JOIN links USING (acct_id) JOIN zones ON links.zone_id=zones.zone_id WHERE zone_id = 1);",
        ] {
            assert!(portia_sql::bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)).is_err());
            let verdict = verifier.verify_str_with_item_ceiling(sql, limits.step_max_items).unwrap();
            assert!(!verdict.is_accepted(), "{tier:?} {sql}: {verdict:?}");
        }
        for prefix in [
            "SELECT acct_id FROM accounts JOIN links USING (acct_id) WHERE \"ROUTES\".",
            "SELECT acct_id FROM parcels JOIN accounts ON links.",
            "SELECT acct_id FROM accounts JOIN links USING (acct_id) JOIN parcels ON routes.",
            "SELECT acct_id,zone_id FROM accounts JOIN links USING (acct_id) JOIN zones USING (zone_id) GROUP BY routes.",
            "SELECT weight FROM parcels WHERE EXISTS (SELECT 1 FROM accounts JOIN links USING (acct_id) WHERE routes.",
        ] {
            let verdict = verifier.verify_string_greedy(prefix).unwrap();
            assert!(matches!(verdict, TraceVerdict::MaskRejectedAtStep { .. }), "{tier:?} {prefix}: {verdict:?}");
        }
    }
}

#[test]
fn wide_post_from_physical_aliases_retain_the_column_type_partition() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};
    let mut schemas = vec![
        TableSchema::new("events", vec![col_nn("id", "INTEGER"), col_nn("active", "BOOLEAN")]),
        TableSchema::new("orders", vec![col_nn("id", "INTEGER"), col_nn("cost", "INTEGER")]),
    ];
    schemas.extend((0..5).map(|i| TableSchema::new(format!("room{i}"), vec![col_nn("code", "TEXT")])));
    let dialect = SqlDialectKind::Postgres;
    let verifier = build_sql_verifier(specialize_portable_lark_for_schemas_with_tier(
        &schemas, "start: select_stmt \";\"", Mode::Read, dialect, &[], None, ReadGrammarTier::AnalyticalWithCteAndAliases,
    ));
    for (sql, binds) in [
        ("SELECT orders.id FROM events AS orders WHERE orders.active = TRUE;", true),
        ("SELECT orders.id FROM events AS orders WHERE events.active = TRUE;", false),
        ("WITH q AS (SELECT orders.id FROM events AS orders WHERE orders.active = TRUE) SELECT id FROM q;", true),
        ("SELECT e.id FROM events e WHERE e.id IN (SELECT orders.id FROM events AS orders WHERE orders.active = TRUE);", true),
        ("WITH q AS (SELECT orders.id FROM events AS orders WHERE room0.code = 'x') SELECT id FROM q;", false),
        ("SELECT e.id FROM events e WHERE e.id IN (SELECT orders.id FROM events AS orders WHERE room0.code = 'x');", false),
        ("SELECT e.id FROM events e JOIN orders o ON e.id=o.id WHERE o.cost=1;", true),
        ("SELECT e.id FROM events e JOIN orders o ON e.id=o.id WHERE id=1;", false),
        ("SELECT o.id FROM orders o JOIN orders other ON o.id=other.id WHERE o.cost=1;", true),
        ("SELECT o.id FROM orders o JOIN orders other ON o.id=other.id WHERE cost=1;", false),
    ] {
        assert_eq!(portia_sql::bind_sql_for_dialect(sql, dialect, Some(&schemas)).is_ok(), binds, "{sql}");
        let verdict = verifier.verify_string_greedy(sql).unwrap();
        assert_eq!(verdict.is_accepted(), binds, "{sql}: {verdict:?}");
    }
    let sql = "SELECT orders.id FROM events AS orders WHERE orders.active = 1;";
    let verdict = verifier.verify_string_greedy(sql).unwrap();
    assert!(!verdict.is_accepted(), "{sql}: {verdict:?}");
}

#[test]
fn wide_all_shared_using_keeps_nested_prefixes_distinct_from_clause_grades() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};
    let schemas: Vec<_> = (0..7).map(|i| TableSchema::new(format!("src{i}"), vec![
        col_pk("id", "INTEGER"), col_nn(&format!("value{i}"), "INTEGER"),
    ])).collect();
    let grammar = specialize_portable_lark_for_schemas_with_tier(
        &schemas, "start: select_stmt \";\"", Mode::Read, SqlDialectKind::Sqlite, &[], None,
        ReadGrammarTier::StrictContextFree,
    );
    let verifier = build_sql_verifier(grammar);
    for (sql, accepted) in [
        ("SELECT id FROM src0 JOIN src1 USING (id) JOIN src2 USING (id) WHERE src2.value2=id;", true),
        ("SELECT value0 FROM src0 WHERE EXISTS (SELECT 1 FROM src1 JOIN src2 USING (id) JOIN src3 USING (id) WHERE id=src0.id);", true),
        ("SELECT value0 FROM src0 WHERE EXISTS (SELECT 1 FROM src1 JOIN src2 USING (id) JOIN src3 USING (id) WHERE id=src6.id);", false),
    ] {
        assert_eq!(portia_sql::bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)).is_ok(), accepted, "{sql}");
        let result = verifier.verify_string_greedy(sql).unwrap();
        assert_eq!(result.is_accepted(), accepted, "{sql}: {result:?}");
    }
}
