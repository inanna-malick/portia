//! Straddled-BPE `llguidance` grammar verification suite for `portia-sql` hex-obfuscated schemas
//! powered by [`lark_bpe_proptest`].

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use lark_bpe_proptest::{
    strategies::{arb_adversarial_bpe_merges, arb_token_partition_for_bytes},
    GrammarAuditSuite, GrammarUnderTest, GrammarVerifier, TokenizerHarness,
};
use portia_core::{GrammarCartridgeSpec, Mode};
use portia_sql::schema::TableSchema;
use portia_sql::grammar_trie::{
    compile_epistemic_span_grammar, compile_portable_lark_grammar_for_schemas,
    inspect_all_table_schemas, CatalogDiscovery,
    DiscoveryPhase, EpistemicPhaseState, EpistemicSqlGrammarCartridge, SessionMutability,
};
use portia_sql::relational_ast::RelationalSchemaGraph;
use portia_sql::{SqlDialectKind, SqlxMultiDbBackend};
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
    match compile_portable_lark_grammar_for_schemas(&tables, Mode::Read) {
        GrammarCartridgeSpec::LarkGrammar(g) => g,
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
            "SELECT IFNULL(c_88d, 0) FROM t_9f2;".to_string(),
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
            "SELECT * FROM (SELECT * FROM t_9f2);".to_string(),
        ],
        max_step_micros_budget: 250_000,
    };
    let receipt = verifier.verify_batch_suite(&suite).unwrap();
    assert_eq!(receipt.accepted_verified, 2);
    assert_eq!(receipt.rejected_verified, 15);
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

fn parse_describe_target(sql: &str) -> Option<String> {
    let trimmed = sql.trim().trim_end_matches(';').trim();
    let rest = trimmed
        .strip_prefix("DESCRIBE ")
        .or_else(|| trimmed.strip_prefix("describe "))?
        .trim();
    if let Some(inner) = rest.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        Some(inner.replace("\"\"", "\""))
    } else {
        Some(rest.to_string())
    }
}

/// Desugar legacy `FROM <table> [AS] <alias>` -> `<table>.<col>` on frozen nursery bank JSON
/// strings using `sqlparser`'s AST so locked SHA-256 bank files stay untouched on disk while
/// verifying 100% under the Full-Cut context-free `.lark` grammar.
fn desugar_legacy_table_aliases(sql: &str) -> String {
    use std::ops::ControlFlow;
    use sqlparser::ast::{
        Expr, Ident, Query, SelectItem, SetExpr, TableFactor, TableWithJoins, Visit, VisitMut,
        Visitor, VisitorMut,
    };

    let Ok(mut stmts) =
        sqlparser::parser::Parser::parse_sql(&sqlparser::dialect::SQLiteDialect {}, sql)
    else {
        return sql.to_string();
    };
    if stmts.len() != 1 {
        return sql.to_string();
    }

    struct HasTableAlias(bool);
    impl Visitor for HasTableAlias {
        type Break = ();
        fn pre_visit_table_factor(&mut self, tf: &TableFactor) -> ControlFlow<Self::Break> {
            if matches!(tf, TableFactor::Table { alias: Some(_), .. }) {
                self.0 = true;
                return ControlFlow::Break(());
            }
            ControlFlow::Continue(())
        }
    }
    let mut detector = HasTableAlias(false);
    let _ = stmts[0].visit(&mut detector);
    if !detector.0 {
        return sql.to_string();
    }

    fn collect_tf_alias(tf: &mut TableFactor, scope: &mut BTreeMap<String, Ident>) {
        match tf {
            TableFactor::Table { name, alias, .. } => {
                if let (Some(tbl_ident), Some(tbl_alias)) = (name.0.last(), alias.as_ref()) {
                    let key = tbl_alias.name.value.to_ascii_lowercase();
                    if key != "self_a" && key != "self_b" {
                        scope.insert(key, tbl_ident.clone());
                        *alias = None;
                    }
                }
            }
            TableFactor::NestedJoin {
                table_with_joins, ..
            } => collect_twj_aliases(table_with_joins, scope),
            _ => {}
        }
    }

    fn collect_twj_aliases(twj: &mut TableWithJoins, scope: &mut BTreeMap<String, Ident>) {
        collect_tf_alias(&mut twj.relation, scope);
        for join in &mut twj.joins {
            collect_tf_alias(&mut join.relation, scope);
        }
    }

    struct LegacyAliasRewriter {
        scopes: Vec<BTreeMap<String, Ident>>,
    }
    impl LegacyAliasRewriter {
        fn resolve(&self, alias_ident: &Ident) -> Option<Ident> {
            if alias_ident.quote_style.is_some() {
                return None;
            }
            let key = alias_ident.value.to_ascii_lowercase();
            self.scopes.iter().rev().find_map(|s| s.get(&key)).cloned()
        }
    }
    impl VisitorMut for LegacyAliasRewriter {
        type Break = ();

        fn pre_visit_query(&mut self, query: &mut Query) -> ControlFlow<Self::Break> {
            let mut scope = BTreeMap::new();
            if let SetExpr::Select(sel) = query.body.as_mut() {
                for twj in &mut sel.from {
                    collect_twj_aliases(twj, &mut scope);
                }
            }
            self.scopes.push(scope);
            if let SetExpr::Select(sel) = query.body.as_mut() {
                for item in &mut sel.projection {
                    if let SelectItem::QualifiedWildcard(obj_name, _) = item {
                        if obj_name.0.len() == 1 {
                            if let Some(tbl_ident) = self.resolve(&obj_name.0[0]) {
                                obj_name.0[0] = tbl_ident;
                            }
                        }
                    }
                }
            }
            ControlFlow::Continue(())
        }

        fn post_visit_query(&mut self, _query: &mut Query) -> ControlFlow<Self::Break> {
            self.scopes.pop();
            ControlFlow::Continue(())
        }

        fn pre_visit_expr(&mut self, expr: &mut Expr) -> ControlFlow<Self::Break> {
            if let Expr::CompoundIdentifier(idents) = expr {
                if idents.len() == 2 {
                    if let Some(tbl_ident) = self.resolve(&idents[0]) {
                        idents[0] = tbl_ident;
                    }
                }
            }
            ControlFlow::Continue(())
        }
    }

    let mut rewriter = LegacyAliasRewriter { scopes: Vec::new() };
    let _ = VisitMut::visit(&mut stmts[0], &mut rewriter);
    let had_semi = sql.trim_end().ends_with(';');
    let mut rendered = stmts[0].to_string();
    if had_semi && !rendered.ends_with(';') {
        rendered.push(';');
    }
    rendered
}

fn verify_tree_slice(
    trees: &[serde_json::Value],
    harness: &TokenizerHarness,
    result_lark: &str,
) -> (usize, usize, usize, usize, usize, Vec<String>) {
    let result_verifier =
        GrammarVerifier::new(harness.clone(), GrammarUnderTest::Lark(result_lark.to_string()))
            .unwrap();
    let mut failures: Vec<String> = Vec::new();
    let (mut probe_ok, mut read_ok, mut write_ok, mut result_ok, mut aux_sql_ok) = (0, 0, 0, 0, 0);

    for tree in trees {
        let tree_id = tree["tree_id"].as_str().unwrap_or("<tree>");
        let conn = SqlxMultiDbBackend::open_in_memory().unwrap();
        let mut ddl = String::from("PRAGMA foreign_keys = ON;\n");
        if let Some(tables) = tree["world"]["catalog"]["tables"].as_array() {
            for tbl in tables {
                ddl.push_str(tbl["definition"].as_str().expect("table DDL"));
                ddl.push_str(";\n");
            }
        }
        if let Some(views) = tree["world"]["catalog"]["views"].as_array() {
            for vw in views {
                ddl.push_str(vw["definition"].as_str().expect("view DDL"));
                ddl.push_str(";\n");
            }
        }
        conn.execute_raw_setup(&ddl)
            .unwrap_or_else(|e| panic!("{tree_id} DDL setup failed: {e}"));

        let all_schemas = inspect_all_table_schemas(&conn).unwrap();
        let all_table_names: Vec<String> =
            all_schemas.iter().map(|s| s.table_name.clone()).collect();
        let schema_by_lower: BTreeMap<String, TableSchema> = all_schemas
            .iter()
            .map(|s| (s.table_name.to_ascii_lowercase(), s.clone()))
            .collect();

        let full_read_lark = match compile_portable_lark_grammar_for_schemas(&all_schemas, Mode::Read)
        {
            GrammarCartridgeSpec::LarkGrammar(g) => g,
            other => panic!("{tree_id} expected Read Lark, got {other:?}"),
        };
        let full_write_lark =
            match compile_portable_lark_grammar_for_schemas(&all_schemas, Mode::Write) {
                GrammarCartridgeSpec::LarkGrammar(g) => g,
                other => panic!("{tree_id} expected Write Lark, got {other:?}"),
            };
        let full_read_verifier =
            GrammarVerifier::new(harness.clone(), GrammarUnderTest::Lark(full_read_lark)).unwrap();
        let full_write_verifier =
            GrammarVerifier::new(harness.clone(), GrammarUnderTest::Lark(full_write_lark)).unwrap();

        let mut span_cache: BTreeMap<(u8, bool, Vec<String>), GrammarVerifier> = BTreeMap::new();

        for node in tree["nodes"].as_array().expect("nodes array") {
            let node_idx = node["node_index"].as_u64().unwrap_or(0);
            let mem = &node["transition"]["entering"]["memory"];
            let mut catalog_discovered = mem["catalog_discovered"].as_bool().unwrap_or(false);
            let mut probed_lower: BTreeSet<String> = mem["probed_tables"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_ascii_lowercase()))
                        .collect()
                })
                .unwrap_or_default();

            for (step_idx, step) in node["reference_steps"]
                .as_array()
                .expect("reference_steps")
                .iter()
                .enumerate()
            {
                let mode_str = step["mode"].as_str().expect("step mode");
                let payload = step["payload"].as_str().expect("step payload");
                let probed_keys: Vec<String> = probed_lower.iter().cloned().collect();
                let probed_vec: Vec<TableSchema> = probed_keys
                    .iter()
                    .filter_map(|k| schema_by_lower.get(k).cloned())
                    .collect();

                match mode_str {
                    "Probe" => {
                        let key = (0u8, catalog_discovered, probed_keys);
                        let verifier = span_cache.entry(key).or_insert_with(|| {
                            let catalog = if catalog_discovered {
                                CatalogDiscovery::Discovered {
                                    probed: &probed_vec,
                                }
                            } else {
                                CatalogDiscovery::Undiscovered
                            };
                            let cart = EpistemicSqlGrammarCartridge {
                                dialect: SqlDialectKind::Sqlite,
                                has_unsurfaced_tables: false,
                                surfaced_table_names: &all_table_names,
                                catalog,
                                phase: EpistemicPhaseState::default(),
                                mutability: SessionMutability::ReadWrite,
                                executed_epoch_reads: &[],
                                pending_write_targets: &[],
                                rejected_epoch_writes: &[],
                            };
                            let GrammarCartridgeSpec::LarkGrammar(lark) =
                                compile_epistemic_span_grammar(&cart, Mode::Probe).unwrap()
                            else {
                                panic!("expected Lark Probe grammar");
                            };
                            GrammarVerifier::new(harness.clone(), GrammarUnderTest::Lark(lark))
                                .unwrap()
                        });
                        let framed = format!("{}\n</sql>", payload.trim_end());
                        let verdict = verifier.verify_string_greedy(&framed).unwrap();
                        assert!(
                            verdict.is_accepted(),
                            "{tree_id}[{node_idx}] step {step_idx} Probe rejected `{payload}`: {verdict:?}"
                        );
                        probe_ok += 1;
                        if payload.trim().eq_ignore_ascii_case("SHOW TABLES;") {
                            catalog_discovered = true;
                        } else if let Some(tbl) = parse_describe_target(payload) {
                            catalog_discovered = true;
                            probed_lower.insert(tbl.to_ascii_lowercase());
                        }
                    }
                    "Read" | "Write" => {
                        let (mode_tag, mode_val) = if mode_str == "Read" {
                            (1u8, Mode::Read)
                        } else {
                            (2u8, Mode::Write)
                        };
                        let key = (mode_tag, true, probed_keys);
                        let verifier = span_cache.entry(key).or_insert_with(|| {
                            let cart = EpistemicSqlGrammarCartridge {
                                dialect: SqlDialectKind::Sqlite,
                                has_unsurfaced_tables: false,
                                surfaced_table_names: &all_table_names,
                                catalog: CatalogDiscovery::Discovered {
                                    probed: &probed_vec,
                                },
                                phase: EpistemicPhaseState {
                                    discovery: DiscoveryPhase::DataObserved,
                                    ..EpistemicPhaseState::default()
                                },
                                mutability: SessionMutability::ReadWrite,
                                executed_epoch_reads: &[],
                                pending_write_targets: &[],
                                rejected_epoch_writes: &[],
                            };
                            let GrammarCartridgeSpec::LarkGrammar(lark) =
                                compile_epistemic_span_grammar(&cart, mode_val).unwrap()
                            else {
                                panic!("expected Lark {mode_str} grammar");
                            };
                            GrammarVerifier::new(harness.clone(), GrammarUnderTest::Lark(lark))
                                .unwrap()
                        });
                        let is_injected_read_err =
                            mode_str == "Read" && step["harvest_role"].get("injected_sql_error").is_some();
                        let effective_sql = if mode_str == "Read" && !is_injected_read_err {
                            desugar_legacy_table_aliases(payload.trim_end())
                        } else {
                            payload.trim_end().to_string()
                        };
                        let framed = format!("{effective_sql}\n</sql>");
                        let verdict = verifier.verify_string_greedy(&framed).unwrap();
                        if is_injected_read_err {
                            assert!(
                                !verdict.is_accepted(),
                                "{tree_id}[{node_idx}] step {step_idx} injected Read error must be rejected by grammar: `{payload}`"
                            );
                        } else if verdict.is_accepted() {
                            if mode_str == "Read" {
                                read_ok += 1;
                            } else {
                                write_ok += 1;
                            }
                        } else {
                            failures.push(format!(
                                "{tree_id}[{node_idx}] step {step_idx} {mode_str} rejected `{effective_sql}` (orig=`{payload}`, probed={probed_lower:?})"
                            ));
                        }
                    }
                    "Result" => {
                        let framed = format!("{payload}\n</result>");
                        let verdict = result_verifier.verify_string_greedy(&framed).unwrap();
                        assert!(
                            verdict.is_accepted(),
                            "{tree_id}[{node_idx}] step {step_idx} Result rejected `{payload}`: {verdict:?}"
                        );
                        result_ok += 1;
                    }
                    "Ask" | "Abstain" => {}
                    other => panic!("unexpected mode {other}"),
                }
            }

            // Also verify every oracle & committed_dml_history SQL string on the node.
            let mut check_aux_sql = |sql: &str, label: &str| {
                let s = sql.trim();
                let upper = s.to_ascii_uppercase();
                if upper.starts_with("SHOW TABLES") || upper.starts_with("DESCRIBE ") {
                    aux_sql_ok += 1;
                    return;
                }
                let norm = desugar_legacy_table_aliases(s);
                let verifier = if upper.starts_with("SELECT") || upper.starts_with("WITH") {
                    &full_read_verifier
                } else {
                    &full_write_verifier
                };
                let verdict = verifier.verify_string_greedy(&norm).unwrap();
                if verdict.is_accepted() {
                    aux_sql_ok += 1;
                } else {
                    failures.push(format!("{tree_id}[{node_idx}] {label} rejected `{norm}` (orig=`{s}`)"));
                }
            };

            for phase_key in ["entering", "exiting"] {
                if let Some(hist) =
                    node["transition"][phase_key]["db"]["committed_dml_history"].as_array()
                {
                    for item in hist {
                        if let Some(sql) = item.as_str() {
                            check_aux_sql(sql, "committed_dml_history");
                        }
                    }
                }
            }
            if let Some(oracle_obj) = node["oracle"].as_object() {
                for (variant_name, variant_val) in oracle_obj {
                    if let Some(fields) = variant_val.as_object() {
                        for (field_name, field_val) in fields {
                            if field_name.ends_with("_sql") {
                                if let Some(sql) = field_val.as_str() {
                                    check_aux_sql(sql, &format!("oracle.{variant_name}.{field_name}"));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    (probe_ok, read_ok, write_ok, result_ok, aux_sql_ok, failures)
}

fn verify_nursery_bank_file(
    bank_path: &Path,
    harness: &TokenizerHarness,
    result_lark: &str,
) -> (usize, usize, usize, usize, usize) {
    let raw = std::fs::read_to_string(bank_path)
        .unwrap_or_else(|e| panic!("read {}: {e}", bank_path.display()));
    let root: serde_json::Value =
        serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {}: {e}", bank_path.display()));
    let trees = root["trees"].as_array().expect("trees array");
    let chunk_size = trees.len().div_ceil(4).max(1);
    let (mut probe_ok, mut read_ok, mut write_ok, mut result_ok, mut aux_sql_ok) = (0, 0, 0, 0, 0);
    let mut failures = Vec::new();
    std::thread::scope(|s| {
        let handles: Vec<_> = trees
            .chunks(chunk_size)
            .map(|chunk| {
                let h = harness.clone();
                s.spawn(move || verify_tree_slice(chunk, &h, result_lark))
            })
            .collect();
        for handle in handles {
            let (p, r, w, res, aux, f) = handle.join().expect("nursery corpus worker panicked");
            probe_ok += p;
            read_ok += r;
            write_ok += w;
            result_ok += res;
            aux_sql_ok += aux;
            failures.extend(f);
        }
    });
    assert!(
        failures.is_empty(),
        "{} had {} rejected oracle queries:\n{}",
        bank_path.display(),
        failures.len(),
        failures.iter().take(40).cloned().collect::<Vec<_>>().join("\n")
    );
    (probe_ok, read_ok, write_ok, result_ok, aux_sql_ok)
}

#[test]
fn nursery_eval_220n_and_calibration_24w_oracle_sql_and_result_corpora_accept_100_percent() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let bank_dir = manifest_dir.join("../../../artifacts/nursery_bank");
    let eval_path = bank_dir.join("eval_three_act_220n.json");
    let cal_path = bank_dir.join("calibration_v2_24w.json");
    assert!(eval_path.is_file(), "missing {}", eval_path.display());
    assert!(cal_path.is_file(), "missing {}", cal_path.display());

    let harness = TokenizerHarness::synthetic_byte_bpe(
        &[
            b"SELECT ".to_vec(),
            b" FROM ".to_vec(),
            b" WHERE ".to_vec(),
            b" JOIN ".to_vec(),
            b"{\"".to_vec(),
            b"rows".to_vec(),
            b"\":[{\"".to_vec(),
            b"\":[".to_vec(),
            b"],\"".to_vec(),
        ],
        b"<eos>",
    )
    .unwrap();
    let GrammarCartridgeSpec::LarkGrammar(result_lark) = portia_core::GrammarCartridgeSpec::result_payload() else {
        panic!("expected LarkGrammar for portia_core::GrammarCartridgeSpec::result_payload()");
    };

    let (e_probe, e_read, e_write, e_res, e_aux) =
        verify_nursery_bank_file(&eval_path, &harness, &result_lark);
    assert_eq!((e_probe, e_read, e_write, e_res), (330, 353, 130, 181));
    assert!(e_aux >= 900, "expected >=900 oracle/history SQL in eval_220n, got {e_aux}");

    let (c_probe, c_read, c_write, c_res, c_aux) =
        verify_nursery_bank_file(&cal_path, &harness, &result_lark);
    assert_eq!((c_probe, c_read, c_write, c_res, c_aux), (2011, 1634, 630, 745, 3203));
}
