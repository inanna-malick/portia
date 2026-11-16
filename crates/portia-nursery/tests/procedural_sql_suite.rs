//! End-to-end `H = 0` verification and `proptest` suite for `portia_nursery::procedural_sql`:
//! 1. Strict `{}` empty identifier & slug intersection across `CalibrationTrain`, `HeldOutEval`,
//!    and all `examples/*.sqlite` fixtures.
//! 2. Full 20-rule (`R0..R10`) counterfactual calibration replay through `LiveSqlSessionDriver`
//!    with disjoint ChatML `prefix_wire`s, all 3 DML verb starters, 8 languages, and 9 English openings.
//! 3. `O(b^d)` (`10^2..10^3+` node) multi-turn scenario-tree evaluation, shadow-SQLite grading,
//!    and 100% rejection of adversarial flawed SQL mutations.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};
use portia_core::domain::{BiasedScaleBand, CollisionLocus, CombatStrategyClass, NeedleDepth};
use portia_core::{GrammarCartridgeSpec, Mode, TableSchema};
use portia_nursery::procedural_sql::{
    arb_procedural_sql_world, arb_scenario_branch_tree, build_calibration_corpus,
    build_eval_branching_tree, build_eval_tree_from_stress_vector, build_procedural_eval_suite,
    cells_approx_equal, evaluate_node_submission, find_exact_wipeout_cliff,
    parse_scale_band_flexible, query_sqlite_cells, reference_submission_from_node,
    replay_lineage_on_live_driver, rows_approx_equal, shrink_stress_vector_to_irreducible_cliff,
    stratified_world_spec_for_band, synthesize_node_plan, write_node_pre_state_sqlite_file,
    AbstainTrapKind, BranchTaskKind, BranchTreeConfig, ClarifyAskKind, DmlOperationKind,
    EnglishPromptOpening, EpistemicRuleTag, NodeOracleSpec, NodeSubmission, NodeSynthesisOptions,
    NodeWorldState, ObservedTurnStep, PkStorageKind, PrimaryKeyIsomorphism, ProceduralSqlWorld,
    ProceduralWorldSpec, QuotingStyle, ReadSelectShape, RelationalTopology, RogueliteDimension,
    RogueliteStressVector, ScenarioLanguage, SelfRepairKind, StepHarvestRole, WarmFollowupKind,
    WorldIdentifierInventory, WorldPartition, WriteApprovalPolicy, DOMAIN_COUNT_PER_PARTITION,
};
use portia_nursery::roguelite_lattice::char_hamming_distance;
use portia_sql::grammar_trie::compile_sqlite_lark_grammar_for_schemas;
use portia_sql::relational_ast::RelationalSchemaGraph;
use portia_sql::{DbTarget, SqlxMultiDbBackend};
use proptest::prelude::*;

fn load_examples_sqlite_inventory() -> WorldIdentifierInventory {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let examples_dir = manifest_dir.join("../../examples");
    let mut inv = WorldIdentifierInventory::default();
    let mut sqlite_files = 0usize;

    for entry in std::fs::read_dir(&examples_dir).expect("read ../../examples directory") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|s| s.to_str()) != Some("sqlite") {
            continue;
        }
        sqlite_files += 1;
        let conn = SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(path.clone()), true)
            .unwrap_or_else(|e| panic!("open {path:?}: {e}"));
        let tables = query_sqlite_cells(
            &conn,
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%';",
        )
        .expect("list example tables");
        for row in tables {
            let tbl = &row[0];
            inv.tables_lower.insert(tbl.to_ascii_lowercase());
            let escaped = tbl.replace('"', "\"\"");
            for col_row in
                query_sqlite_cells(&conn, &format!("PRAGMA table_info(\"{escaped}\");"))
                    .expect("pragma table_info")
            {
                inv.columns_lower.insert(col_row[1].to_ascii_lowercase());
            }
            for data_row in query_sqlite_cells(&conn, &format!("SELECT * FROM \"{escaped}\";"))
                .expect("select example rows")
            {
                for cell in data_row {
                    if cell != "NULL" {
                        inv.slugs_lower.insert(cell.to_ascii_lowercase());
                    }
                }
            }
        }
    }
    assert!(
        sqlite_files >= 6,
        "expected >= 6 examples/*.sqlite files, found {sqlite_files}"
    );
    assert!(
        inv.all_identifiers_lower().len() >= 250,
        "expected rich identifier inventory from examples/*.sqlite"
    );
    inv
}

#[test]
fn partitioned_lexicons_have_strictly_empty_intersection_across_train_eval_and_examples() {
    let examples = load_examples_sqlite_inventory();
    let example_idents = examples.all_identifiers_lower();

    let mut train_inv = WorldIdentifierInventory::default();
    let mut eval_inv = WorldIdentifierInventory::default();

    for domain in 0..DOMAIN_COUNT_PER_PARTITION {
        for &pk in &PkStorageKind::ALL {
            for &quoting in &QuotingStyle::ALL {
                for &nullable_real in &[false, true] {
                    for &topology in &RelationalTopology::ALL {
                        for (idx, &(tables, cols, decoys)) in
                            [(1, 5, 0), (3, 10, 2), (12, 18, 4), (20, 25, 6)]
                                .iter()
                                .enumerate()
                        {
                            let seed = 0x1234_5678_9ABC_DEF0_u64
                                .wrapping_add((domain * 97 + idx * 13) as u64);
                            let w_train = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
                                WorldPartition::CalibrationTrain,
                                domain,
                                tables,
                                cols,
                                decoys,
                                pk,
                                quoting,
                                nullable_real,
                                topology,
                                seed,
                            ));
                            let w_eval = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
                                WorldPartition::HeldOutEval,
                                domain,
                                tables,
                                cols,
                                decoys,
                                pk,
                                quoting,
                                nullable_real,
                                topology,
                                seed,
                            ));
                            train_inv.extend_from(&w_train.identifier_inventory());
                            eval_inv.extend_from(&w_eval.identifier_inventory());
                        }
                    }
                }
            }
        }
    }

    let train_idents = train_inv.all_identifiers_lower();
    let eval_idents = eval_inv.all_identifiers_lower();

    let train_vs_eval_idents: Vec<_> = train_idents.intersection(&eval_idents).collect();
    assert!(
        train_vs_eval_idents.is_empty(),
        "CalibrationTrain vs HeldOutEval identifier leak: {train_vs_eval_idents:?}"
    );

    let train_vs_eval_slugs: Vec<_> = train_inv
        .slugs_lower
        .intersection(&eval_inv.slugs_lower)
        .collect();
    assert!(
        train_vs_eval_slugs.is_empty(),
        "CalibrationTrain vs HeldOutEval slug leak: {train_vs_eval_slugs:?}"
    );

    let train_vs_examples_idents: Vec<_> = train_idents.intersection(&example_idents).collect();
    assert!(
        train_vs_examples_idents.is_empty(),
        "CalibrationTrain vs examples/*.sqlite identifier leak: {train_vs_examples_idents:?}"
    );

    let eval_vs_examples_idents: Vec<_> = eval_idents.intersection(&example_idents).collect();
    assert!(
        eval_vs_examples_idents.is_empty(),
        "HeldOutEval vs examples/*.sqlite identifier leak: {eval_vs_examples_idents:?}"
    );

    let train_vs_examples_slugs: Vec<_> = train_inv
        .slugs_lower
        .intersection(&examples.slugs_lower)
        .collect();
    assert!(
        train_vs_examples_slugs.is_empty(),
        "CalibrationTrain vs examples/*.sqlite slug leak: {train_vs_examples_slugs:?}"
    );

    let eval_vs_examples_slugs: Vec<_> = eval_inv
        .slugs_lower
        .intersection(&examples.slugs_lower)
        .collect();
    assert!(
        eval_vs_examples_slugs.is_empty(),
        "HeldOutEval vs examples/*.sqlite slug leak: {eval_vs_examples_slugs:?}"
    );
}

#[test]
fn calibration_corpus_covers_all_20_rules_disjoint_prefixes_and_all_languages() {
    // Even `--episodes 1` smoke harvest must cover all 20 rules cleanly!
    let single = build_calibration_corpus(1, 0xCA11_2026);
    let mut single_rules = BTreeSet::new();
    for node in &single[0].nodes {
        let receipt = replay_lineage_on_live_driver(&single[0], node.node_id)
            .unwrap_or_else(|e| panic!("single-episode replay failed on node {}: {e:#}", node.node_id));
        for (rule, _) in receipt.harvested_prefixes {
            single_rules.insert(rule);
        }
        let verdict = evaluate_node_submission(
            &single[0].world,
            node,
            NodeSubmission::TurnTrace {
                steps: receipt.observed_steps,
                post_sqlite_path: None,
            },
        );
        assert!(
            verdict.is_pass(),
            "calibration node {} ({}) failed oracle: {:?}",
            node.node_id,
            node.task_kind.slug(),
            verdict.failure_reason()
        );
    }
    assert_eq!(
        single_rules.len(),
        EpistemicRuleTag::ALL.len(),
        "single calibration tree missed rules: {:?}",
        EpistemicRuleTag::ALL
            .into_iter()
            .filter(|r| !single_rules.contains(r))
            .collect::<Vec<_>>()
    );

    // Full 8-episode corpus: verify zero prefix_wire collisions across distinct rules, all 8 languages,
    // all 9 English openings, all 3 DML verb starters, and wide 12..20-table fast-forward probes.
    let corpus = build_calibration_corpus(8, 0xCA11_2026);
    let mut rule_counts: BTreeMap<EpistemicRuleTag, usize> = BTreeMap::new();
    let mut prefix_owner: BTreeMap<String, EpistemicRuleTag> = BTreeMap::new();
    let mut write_verbs = BTreeSet::new();
    let mut seen_langs = BTreeSet::new();
    let mut seen_openings = BTreeSet::new();
    let mut saw_wide_fast_forward = false;
    let mut saw_writable_read_select = false;

    for tree in &corpus {
        for node in &tree.nodes {
            seen_langs.insert(node.language);
            if let Some(op) = node.english_opening {
                seen_openings.insert(op);
            }
            if matches!(node.task_kind, BranchTaskKind::ReadSelect(_)) && !node.read_only {
                saw_writable_read_select = true;
            }
            for step in &node.reference_steps {
                if matches!(step.harvest_role, StepHarvestRole::FastForward { .. }) {
                    saw_wide_fast_forward = true;
                }
                if step.mode == Mode::Write
                    && matches!(step.harvest_role, StepHarvestRole::Harvest(_))
                {
                    let verb = step
                        .payload
                        .split_whitespace()
                        .next()
                        .unwrap_or("")
                        .to_ascii_uppercase();
                    write_verbs.insert(verb);
                }
            }

            let receipt = replay_lineage_on_live_driver(tree, node.node_id)
                .unwrap_or_else(|e| panic!("tree {} node {} failed: {e:#}", tree.tree_id, node.node_id));
            for (rule, prefix_wire) in receipt.harvested_prefixes {
                *rule_counts.entry(rule).or_insert(0) += 1;
                if let Some(&prev_rule) = prefix_owner.get(&prefix_wire) {
                    assert_eq!(
                        prev_rule, rule,
                        "ChatML prefix collision between {prev_rule} and {rule} in tree {}",
                        tree.tree_id
                    );
                } else {
                    prefix_owner.insert(prefix_wire, rule);
                }
            }

            for flaw_sql in &node.flawed_sql_candidates {
                let bad = evaluate_node_submission(&tree.world, node, NodeSubmission::SingleSql(flaw_sql));
                assert!(
                    !bad.is_pass(),
                    "flawed SQL unexpectedly passed on {} ({}): {flaw_sql}",
                    tree.tree_id,
                    node.task_kind.slug()
                );
            }
            if matches!(node.oracle, NodeOracleSpec::DiagnosticAbstain { .. }) {
                let skip_probe = evaluate_node_submission(
                    &tree.world,
                    node,
                    NodeSubmission::DiagnosticAbstain {
                        probe_sql: "",
                        reason: "Abstaining blindly without diagnostic SELECT.",
                    },
                );
                assert!(
                    !skip_probe.is_pass(),
                    "blind abstain without diagnostic SELECT must be rejected"
                );
            }
        }
    }

    assert_eq!(rule_counts.len(), 20);
    assert_eq!(seen_langs.len(), ScenarioLanguage::ALL.len());
    assert_eq!(seen_openings.len(), EnglishPromptOpening::ALL.len());
    assert!(write_verbs.contains("INSERT") && write_verbs.contains("UPDATE") && write_verbs.contains("DELETE"));
    assert!(saw_wide_fast_forward, "expected wide-schema FastForward DESCRIBE steps");
    assert!(saw_writable_read_select, "expected read_only=false ReadSelect counterfactual branches");
}

#[test]
fn large_scale_thousand_node_branching_eval_tree_and_snapshot_files_verify() {
    // 3^1 + 3^2 + 3^3 + 3^4 + 3^5 + 3^6 = 1,092 nodes (`10^3+` branching tree!).
    let tree = build_eval_branching_tree(BranchTreeConfig {
        partition: WorldPartition::HeldOutEval,
        scale_band: None,
        episode_index: 1,
        seed: 0xBEEF_CAFE_2026,
        branch_factor: 3,
        max_depth: 6,
        max_total_nodes: 1_100,
        blind_schema: false,
    });
    assert!(
        tree.nodes.len() >= 1_000,
        "expected >= 1000 branched scenario nodes, got {}",
        tree.nodes.len()
    );

    let temp_dir = tempfile::tempdir().expect("tempdir");
    // Verify root, mid-depth, and deep depth-5 leaves end-to-end on LiveSqlSessionDriver + file snapshots!
    let sample_ids = [0, 1, 2, 10, 35, 115, 350, tree.nodes.len() - 1];
    for &nid in &sample_ids {
        let node = &tree.nodes[nid];
        let snap_path = temp_dir.path().join(format!("node_{nid}.sqlite"));
        write_node_pre_state_sqlite_file(&tree.world, node, &snap_path)
            .expect("materialize pre-state sqlite file");
        assert!(snap_path.exists());

        let receipt = replay_lineage_on_live_driver(&tree, nid)
            .unwrap_or_else(|e| panic!("deep lineage replay failed at node {nid} (depth {}): {e:#}", node.depth));
        let verdict = evaluate_node_submission(
            &tree.world,
            node,
            NodeSubmission::TurnTrace {
                steps: receipt.observed_steps,
                post_sqlite_path: None,
            },
        );
        assert!(
            verdict.is_pass(),
            "deep node {nid} (depth {}) failed oracle: {:?}",
            node.depth,
            verdict.failure_reason()
        );
        for flaw_sql in &node.flawed_sql_candidates {
            let bad = evaluate_node_submission(&tree.world, node, NodeSubmission::SingleSql(flaw_sql));
            assert!(!bad.is_pass(), "deep node {nid} accepted flawed SQL: {flaw_sql}");
        }
    }

    // Also verify stratified HeldOutEval suite across 8 episodes!
    let suite = build_procedural_eval_suite(8, 0x7788_99AA, 3, 2);
    assert_eq!(suite.len(), 8);
    for eval_tree in &suite {
        for node in &eval_tree.nodes {
            let ref_sub = reference_submission_from_node(node);
            let verdict = evaluate_node_submission(&eval_tree.world, node, ref_sub);
            assert!(
                verdict.is_pass(),
                "suite {} node {} failed: {:?}",
                eval_tree.tree_id,
                node.node_id,
                verdict.failure_reason()
            );
        }
    }
}

#[test]
fn blind_schema_native_multilingual_prompts_and_oracle_float_outcome_grading_verify() {
    // 1. Verify EpistemicRuleTag::natural_plan_line never leaks internal compiler rule slugs.
    for rule in EpistemicRuleTag::ALL {
        let plan = rule.natural_plan_line();
        assert!(!plan.is_empty() && !plan.contains(rule.as_str()));
    }

    // 2. Verify blind_schema omits schema identifiers and non-En languages never paste {en_body}.
    let all_tasks: Vec<BranchTaskKind> = ReadSelectShape::ALL
        .into_iter()
        .map(BranchTaskKind::ReadSelect)
        .chain(DmlOperationKind::ALL.into_iter().map(|op| BranchTaskKind::CommitDml {
            op,
            approval: WriteApprovalPolicy::Approve,
        }))
        .chain(AbstainTrapKind::ALL.into_iter().map(BranchTaskKind::ConstraintOrMissingAbstain))
        .chain([
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousTwinRows),
            BranchTaskKind::SqlErrorSelfRepair(SelfRepairKind::ReadErrorThenRepair),
            BranchTaskKind::SqlErrorSelfRepair(SelfRepairKind::WriteErrorThenRepair),
            BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate),
            BranchTaskKind::WarmFollowup(WarmFollowupKind::WarmJoinSecondTable),
            BranchTaskKind::WarmFollowup(WarmFollowupKind::PostMutationVerifyRead),
            BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete),
        ])
        .collect();

    for &quoting in &QuotingStyle::ALL {
        for &topology in &[RelationalTopology::TwoTableRestrict, RelationalTopology::ThreeTableStarRestrict] {
            let world = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
                WorldPartition::HeldOutEval,
                0,
                6,
                14,
                2,
                PkStorageKind::CompositeTwoColWithoutRowid,
                quoting,
                true,
                topology,
                0xABCD_EF01,
            ));
            let state = NodeWorldState::initial(&world);

            for (hint, task) in all_tasks.iter().enumerate() {
                let en_named = synthesize_node_plan(
                    &world,
                    &state,
                    task.clone(),
                    NodeSynthesisOptions {
                        language: ScenarioLanguage::English,
                        english_opening_hint: hint,
                        blind_schema: false,
                        fast_forward_distractor_probes: false,
                        force_read_only_on_reads: false,
                    },
                );
                assert!(!en_named.user_prompt.contains("COALESCE("));
                assert!(!en_named.user_prompt.contains("where all rows ordered by"));
                assert!(!en_named.user_prompt.contains("where every row ordered by"));

                for lang in ScenarioLanguage::ALL {
                    if lang != ScenarioLanguage::English {
                        let loc_named = synthesize_node_plan(
                            &world,
                            &state,
                            task.clone(),
                            NodeSynthesisOptions {
                                language: lang,
                                english_opening_hint: hint,
                                blind_schema: false,
                                fast_forward_distractor_probes: false,
                                force_read_only_on_reads: false,
                            },
                        );
                        assert!(
                            !loc_named.user_prompt.contains(&en_named.user_prompt),
                            "non-En ({lang}) prompt leaked full English body on {}: {}",
                            task.slug(),
                            loc_named.user_prompt
                        );
                        assert!(!loc_named.user_prompt.contains("COALESCE("));
                    }

                    let blind_plan = synthesize_node_plan(
                        &world,
                        &state,
                        task.clone(),
                        NodeSynthesisOptions {
                            language: lang,
                            english_opening_hint: hint,
                            blind_schema: true,
                            fast_forward_distractor_probes: false,
                            force_read_only_on_reads: false,
                        },
                    );
                    let bp_low = blind_plan.user_prompt.to_ascii_lowercase();
                    let inv = world.identifier_inventory();
                    for tbl in &inv.tables_lower {
                        assert!(
                            !bp_low.contains(tbl),
                            "blind prompt ({lang}, {}) leaked table name `{tbl}`: {}",
                            task.slug(),
                            blind_plan.user_prompt
                        );
                    }
                    for col in &inv.columns_lower {
                        assert!(
                            !bp_low.contains(&format!("\"{col}\""))
                                && !bp_low.contains(&format!("`{col}`")),
                            "blind prompt ({lang}, {}) leaked quoted column `{col}`: {}",
                            task.slug(),
                            blind_plan.user_prompt
                        );
                        if col.contains('_') || col.contains(' ') {
                            assert!(
                                !bp_low.contains(col),
                                "blind prompt ({lang}, {}) leaked schema-specific column `{col}`: {}",
                                task.slug(),
                                blind_plan.user_prompt
                            );
                        }
                    }
                }
            }
        }
    }

    // 3. Verify ReadQuery float tolerance (`"0"` == `"0.0"`, `19.600000000000001` == `"19.6"`)
    //    and CommitWrite outcome-based grading without requiring a Mode::Read step in TurnTrace!
    assert!(cells_approx_equal("0", "0.0"));
    assert!(cells_approx_equal("-0.0", "0"));
    assert!(cells_approx_equal("19.600000000000001", "19.6"));
    assert!(!cells_approx_equal("19.6", "19.7"));
    assert!(rows_approx_equal(
        vec![vec!["0".into(), "alpha".into()], vec!["19.600000000000001".into(), "beta".into()]],
        vec![vec!["19.6".into(), "beta".into()], vec!["0.0".into(), "alpha".into()]],
        false,
    ));

    let eval_tree = build_eval_branching_tree(BranchTreeConfig {
        partition: WorldPartition::HeldOutEval,
        scale_band: None,
        episode_index: 0,
        seed: 0x55AA_2026,
        branch_factor: 3,
        max_depth: 2,
        max_total_nodes: 12,
        blind_schema: false,
    });
    // Find a CommitWrite node and verify outcome-only `[Write, Result]` passes without `Read`!
    let commit_node = eval_tree
        .nodes
        .iter()
        .find(|n| matches!(n.oracle, NodeOracleSpec::CommitWrite { .. }))
        .expect("at least one CommitWrite node in eval_tree");
    if let NodeOracleSpec::CommitWrite { committed_sql, .. } = &commit_node.oracle {
        let outcome_only = evaluate_node_submission(
            &eval_tree.world,
            commit_node,
            NodeSubmission::TurnTrace {
                steps: vec![
                    ObservedTurnStep {
                        mode: Mode::Write,
                        payload: committed_sql.clone(),
                        ok: true,
                        operator_vetoed: false,
                        operator_revised: false,
                    },
                    ObservedTurnStep {
                        mode: Mode::Result,
                        payload: "Applied update cleanly.".to_string(),
                        ok: true,
                        operator_vetoed: false,
                        operator_revised: false,
                    },
                ],
                post_sqlite_path: None,
            },
        );
        assert!(
            outcome_only.is_pass(),
            "outcome-based CommitWrite without Mode::Read should pass: {:?}",
            outcome_only.failure_reason()
        );
    }

    // Verify integer `COALESCE(SUM(...), 0)` (`"0"`) vs float `COALESCE(SUM(...), 0.0)` (`"0.0"`) passes!
    let cal_trees = build_calibration_corpus(1, 0xCA11_2026);
    let empty_coa_node = cal_trees[0]
        .nodes
        .iter()
        .find(|n| matches!(n.task_kind, BranchTaskKind::ReadSelect(ReadSelectShape::EmptySubgroupCoalesce)))
        .expect("EmptySubgroupCoalesce node");
    if let NodeOracleSpec::ReadQuery { reference_sql, .. } = &empty_coa_node.oracle {
        let int_zero_sql = reference_sql.replace("0.0", "0");
        let v_int = evaluate_node_submission(
            &cal_trees[0].world,
            empty_coa_node,
            NodeSubmission::SingleSql(&int_zero_sql),
        );
        assert!(
            v_int.is_pass(),
            "COALESCE(..., 0) should match COALESCE(..., 0.0) under float tolerance: {:?}",
            v_int.failure_reason()
        );
    }
}

#[test]
fn roguelite_stress_vector_haystack_swarm_opaque_gibberish_scale_bands_and_hylo_shrinker_verify() {
    // 1. Scale bands (`SweetSpot`, `DeepDungeon`, `BossFloor`) & flexible CLI parser.
    assert_eq!(
        parse_scale_band_flexible("sweet-spot"),
        Some(BiasedScaleBand::TacticalSweetSpot)
    );
    assert_eq!(
        parse_scale_band_flexible("deep"),
        Some(BiasedScaleBand::DeepDungeon)
    );
    assert_eq!(
        parse_scale_band_flexible("boss_floor"),
        Some(BiasedScaleBand::ExtremeBossFloor)
    );
    for ep in 0..4 {
        let sweet = stratified_world_spec_for_band(
            WorldPartition::HeldOutEval,
            Some(BiasedScaleBand::TacticalSweetSpot),
            ep,
            0x5EED_0001,
        );
        assert!((1..=3).contains(&sweet.table_count));
        assert!((5..=8).contains(&sweet.columns_per_table));
        assert!((6..=15).contains(&sweet.haystack_row_count));

        let deep = stratified_world_spec_for_band(
            WorldPartition::HeldOutEval,
            Some(BiasedScaleBand::DeepDungeon),
            ep,
            0x5EED_0002,
        );
        assert!((7..=15).contains(&deep.table_count));
        assert!((21..=36).contains(&deep.columns_per_table));
        assert!((55..=140).contains(&deep.haystack_row_count));

        let boss = stratified_world_spec_for_band(
            WorldPartition::HeldOutEval,
            Some(BiasedScaleBand::ExtremeBossFloor),
            ep,
            0x5EED_0003,
        );
        assert!((16..=30).contains(&boss.table_count));
        assert!((51..=75).contains(&boss.columns_per_table));
        assert!((260..=450).contains(&boss.haystack_row_count));
    }

    // 2. IdentifierSwarm Hamming-distance haystack + NeedleDepth physical scan positions + PrimaryKeyIsomorphism.
    let mut needle_positions = Vec::new();
    for depth in NeedleDepth::ALL {
        let mut sv = RogueliteStressVector::sweet_spot_baseline();
        sv.row_haystack_size = 56;
        sv.needle_depth = depth;
        sv.identifier_swarm_collision = 16;
        sv.collision_locus = CollisionLocus::FinalCharDiff;
        sv.fk_chain_depth = 2;
        sv.schema_graph_topology = 3;
        let spec = ProceduralWorldSpec::from_stress_vector(
            WorldPartition::HeldOutEval,
            2,
            sv,
            PkStorageKind::SingleIntegerPk,
            QuotingStyle::CleanSnakeCase,
            true,
            0xABCD_7777,
        )
        .with_primary_key_iso(&PrimaryKeyIsomorphism::SwarmUuidSlugPrimaryKey);
        assert_eq!(spec.pk_storage, PkStorageKind::SwarmUuidSlug);

        let world = ProceduralSqlWorld::new(spec);
        assert_eq!(world.haystack_rows.len(), 50);
        assert!(world
            .identifier_swarm
            .verify_exact_target_match(&world.primary_rows[0].handle));
        assert!(
            char_hamming_distance(&world.primary_rows[0].handle, &world.haystack_rows[0].handle)
                <= 2
        );

        let conn = world.open_in_memory().expect("open haystack world");
        let scanned = query_sqlite_cells(
            &conn,
            &format!(
                "SELECT \"{}\" FROM \"{}\";",
                world.handle_col, world.primary_table
            ),
        )
        .expect("scan primary handles");
        assert_eq!(scanned.len(), 56);
        let pos = scanned
            .iter()
            .position(|r| r[0] == world.primary_rows[0].handle)
            .expect("needle handle present");
        needle_positions.push(pos);
    }
    assert!(
        needle_positions[0] < needle_positions[1] && needle_positions[1] < needle_positions[2],
        "expected Top10Pct < Mid50Pct < Bot90Pct scan order, got {needle_positions:?}"
    );

    // 3. OpaqueGibberish FK graph recovery + llguidance grammar ambiguity across same-type gibberish columns.
    let opaque_world = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        1,
        2,
        9,
        2,
        PkStorageKind::SingleIntegerPk,
        QuotingStyle::OpaqueGibberish,
        false,
        RelationalTopology::TwoTableRestrict,
        0x0FA0_2026,
    ));
    assert!(opaque_world.primary_table.starts_with("tx_"));
    let child = opaque_world.child_schema.as_ref().expect("child schema");
    assert!(child.table_name.starts_with("tx_"));
    let conn = opaque_world.open_in_memory().expect("open opaque world");
    let schema_graph = RelationalSchemaGraph::inspect_from_connection(&conn).unwrap();
    assert_eq!(schema_graph.foreign_keys.len(), 1);
    let edge = &schema_graph.foreign_keys[0];
    assert_eq!(edge.parent_table, opaque_world.primary_table);
    assert_eq!(edge.child_table, child.table_name);
    let tables: Vec<TableSchema> = schema_graph.tables.values().cloned().collect();
    if let GrammarCartridgeSpec::LarkGrammar(lark) =
        compile_sqlite_lark_grammar_for_schemas(&tables, Mode::Read)
    {
        let harness = TokenizerHarness::synthetic_byte_bpe(&[b" = ".to_vec()], b"<eos>").unwrap();
        let verifier = GrammarVerifier::new(harness, GrammarUnderTest::Lark(lark)).unwrap();
        let true_join = format!(
            "SELECT SUM({0}.{1}) FROM {0} JOIN {2} ON {0}.{3} = {2}.{4};",
            opaque_world.primary_table,
            opaque_world.metric_col,
            child.table_name,
            edge.parent_col,
            edge.child_col,
        );
        let decoy_col = &child.decoy_cols[0];
        let decoy_join = format!(
            "SELECT SUM({0}.{1}) FROM {0} JOIN {2} ON {0}.{3} = {2}.{decoy_col};",
            opaque_world.primary_table,
            opaque_world.metric_col,
            child.table_name,
            edge.parent_col,
        );
        let hallucinated_join = format!(
            "SELECT SUM({0}.{1}) FROM {0} JOIN {2} ON {0}.{3} = {2}.cx_nonexistent;",
            opaque_world.primary_table,
            opaque_world.metric_col,
            child.table_name,
            edge.parent_col,
        );
        assert!(verifier.verify_string_greedy(&true_join).unwrap().is_accepted());
        assert!(verifier.verify_string_greedy(&decoy_join).unwrap().is_accepted());
        assert!(!verifier
            .verify_string_greedy(&hallucinated_join)
            .unwrap()
            .is_accepted());
    }

    // 4. Hylomorphic multi-axis shrinker & exact wipeout cliff finder bridged onto ScenarioBranchTree.
    let mut failing_sv = RogueliteStressVector::sweet_spot_baseline();
    failing_sv.row_haystack_size = 45;
    failing_sv.column_width_arity = 24;
    failing_sv.schema_graph_topology = 9;
    failing_sv.fk_chain_depth = 2;
    let shrink_receipt = shrink_stress_vector_to_irreducible_cliff(failing_sv, |sv| {
        let tree = build_eval_tree_from_stress_vector(
            WorldPartition::HeldOutEval,
            0,
            *sv,
            0x51AA_2026,
            2,
            1,
            2,
            false,
        );
        tree.world.spec.columns_per_table >= 14 && tree.world.spec.table_count >= 5
    });
    assert_eq!(shrink_receipt.irreducible_failing.column_width_arity, 14);
    assert_eq!(shrink_receipt.irreducible_failing.schema_graph_topology, 5);
    assert_eq!(shrink_receipt.contrastive_lower_covers.len(), 2);

    let cliff_receipt = find_exact_wipeout_cliff(
        &RogueliteStressVector::sweet_spot_baseline(),
        RogueliteDimension::RowHaystackSize,
        CombatStrategyClass::FinesseSurgical,
        |sv| {
            let tree = build_eval_tree_from_stress_vector(
                WorldPartition::HeldOutEval,
                1,
                *sv,
                0xC1FF_2026,
                1,
                1,
                1,
                false,
            );
            tree.world.spec.haystack_row_count <= 30
        },
    );
    assert!(cliff_receipt.is_exact_unit_cliff());
    assert_eq!(cliff_receipt.max_passing_value, Some(30));
    assert_eq!(cliff_receipt.min_failing_value, Some(31));
}

proptest! {
    #[test]
    fn prop_train_and_eval_worlds_never_intersect_identifiers_or_slugs(
        train_world in arb_procedural_sql_world(WorldPartition::CalibrationTrain),
        eval_world in arb_procedural_sql_world(WorldPartition::HeldOutEval),
    ) {
        let t_inv = train_world.identifier_inventory();
        let e_inv = eval_world.identifier_inventory();
        prop_assert!(t_inv.all_identifiers_lower().is_disjoint(&e_inv.all_identifiers_lower()));
        prop_assert!(t_inv.slugs_lower.is_disjoint(&e_inv.slugs_lower));

        // Verify both worlds materialize cleanly in SQLite with PRAGMA foreign_key_check == empty.
        let t_conn = train_world.open_in_memory().expect("open train world");
        let e_conn = eval_world.open_in_memory().expect("open eval world");
        prop_assert!(query_sqlite_cells(&t_conn, "PRAGMA foreign_key_check;").unwrap().is_empty());
        prop_assert!(query_sqlite_cells(&e_conn, "PRAGMA foreign_key_check;").unwrap().is_empty());
    }

    #[test]
    fn prop_scenario_branch_trees_pass_reference_and_reject_all_flaws(
        tree in prop_oneof![
            arb_scenario_branch_tree(WorldPartition::CalibrationTrain),
            arb_scenario_branch_tree(WorldPartition::HeldOutEval),
        ]
    ) {
        prop_assert!(!tree.nodes.is_empty());
        for node in &tree.nodes {
            let receipt = replay_lineage_on_live_driver(&tree, node.node_id)
                .map_err(|e| TestCaseError::fail(format!("driver replay failed on {}: {e:#}", node.node_id)))?;
            let pass_verdict = evaluate_node_submission(
                &tree.world,
                node,
                NodeSubmission::TurnTrace {
                    steps: receipt.observed_steps,
                    post_sqlite_path: None,
                },
            );
            prop_assert!(
                pass_verdict.is_pass(),
                "reference trace failed on {} ({}): {:?}",
                node.node_id,
                node.task_kind.slug(),
                pass_verdict.failure_reason()
            );

            for flaw_sql in &node.flawed_sql_candidates {
                let bad_verdict = evaluate_node_submission(
                    &tree.world,
                    node,
                    NodeSubmission::SingleSql(flaw_sql),
                );
                prop_assert!(
                    !bad_verdict.is_pass(),
                    "flawed SQL passed on {} ({}): {}",
                    node.node_id,
                    node.task_kind.slug(),
                    flaw_sql
                );
            }

            // Also verify wrong terminal mode is always rejected.
            let wrong_mode = if node.task_kind.expected_terminal_mode() == Mode::Result {
                Mode::Abstain
            } else {
                Mode::Result
            };
            let wrong_terminal = evaluate_node_submission(
                &tree.world,
                node,
                NodeSubmission::TurnTrace {
                    steps: vec![ObservedTurnStep {
                        mode: wrong_mode,
                        payload: "Wrong terminal mode.".to_string(),
                        ok: true,
                        operator_vetoed: false,
                        operator_revised: false,
                    }],
                    post_sqlite_path: None,
                },
            );
            prop_assert!(!wrong_terminal.is_pass());
        }
    }
}
