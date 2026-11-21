//! End-to-end `H = 0` verification and `proptest` suite for `portia_nursery::procedural_sql`:
//! 1. Strict `{}` empty identifier & slug intersection across `CalibrationTrain`, `HeldOutEval`,
//!    and all `examples/*.sqlite` fixtures.
//! 2. Full 20-rule (`R0..R10`) counterfactual calibration replay through `LiveSqlSessionDriver`
//!    with disjoint ChatML `prefix_wire`s, all 3 DML verb starters, 8 languages, and 9 English openings.
//! 3. `O(b^d)` (`10^2..10^3+` node) multi-turn scenario-tree evaluation, shadow-SQLite grading,
//!    and 100% rejection of adversarial flawed SQL mutations.

use portia_nursery::procedural_sql::PrimaryEntityId;
use portia_nursery::InteractionChannel;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};
use portia_core::domain::{BiasedScaleBand, CollisionLocus, CombatStrategyClass, NeedleDepth};
use portia_core::{GrammarCartridgeSpec, Mode, TableSchema};
use portia_nursery::procedural_sql::{
    arb_actor_traits_for_session, arb_eval_encounter, arb_eval_language,
    arb_floor_relics_for_topology, arb_nursery_act,
    arb_persona_card, arb_procedural_sql_world, arb_scenario_branch_tree, arb_schema_archetype,
    arb_turn_hazards,
    build_act_eval_suite, calibration_corpus,
    build_eval_tree_from_stress_vector, build_three_act_eval_portfolio, domains_for_archetype,
    evaluate_node_submission, execute_sqlite_statement, find_exact_wipeout_cliff,
    parse_scale_band_flexible, qi, query_sqlite_relation, reference_submission_from_node,
    replay_lineage_on_live_driver, seeded_test_runner,
    shrink_failure_antichain, FailureOrder, StressCase, stratified_world_spec_for_band,
    synthesize_node_plan, write_node_pre_state_sqlite_file, AbstainTrapKind, ActorChannelCard,
    BranchNodeCoord, BranchStance, BranchTaskKind, BranchTreeConfig, ClarifyAskKind,
    DiagnosticReadStyle,
    DmlOperationKind, EnglishPromptOpening, EpistemicRuleTag, FloorRelic, ModifierCard,
    NodeOracleSpec, NodeStateTransition, NodeSubmission, NodeWorldState, NurseryAct,
    ObservedTurnStep, PersonaCard, PkStorageKind, PrimaryKeyIsomorphism, ProceduralSqlWorld,
    ProceduralWorldSpec, QuotingStyle, ReadSelectShape, RelationalTopology, RogueliteDimension,
    RogueliteStressVector, ScenarioBranchNode, ScenarioBranchTree, ScenarioLanguage,
    ScenarioOutcomeStatus, SchemaArchetype, SchemaVisibility, SelfRepairKind, SessionAccessMode,
    SessionEnvelope, SqlPromptLexemeScanner, StepHarvestRole, TargetCardinality, TurnHazardCard,
    TurnHazardContext, TurnIntentSpec, UserActorProfile, WarmFollowupKind,
    WorldIdentifierInventory, WorldPartition, WriteApprovalPolicy, XHardFlavor, EVAL_DOMAIN_COUNT,
    TRAIN_DOMAIN_COUNT,
};
use proptest::strategy::{Strategy, ValueTree};
use portia_nursery::roguelite_lattice::char_hamming_distance;
use portia_sql::grammar_trie::compile_sqlite_lark_grammar_for_schemas;
use portia_sql::relational_ast::RelationalSchemaGraph;
use portia_sql::{DbTarget, SqlxMultiDbBackend};
use proptest::prelude::*;

fn query_sqlite_cells(conn: &SqlxMultiDbBackend, sql: &str) -> anyhow::Result<Vec<Vec<String>>> {
    Ok(query_sqlite_relation(conn,sql)?.rows.into_iter().map(|row| row.into_iter().map(|cell| {
        match cell.to_wire_value() {serde_json::Value::String(s)=>s,v=>v.to_string()}
    }).collect()).collect())
}

fn load_examples_sqlite_inventory() -> WorldIdentifierInventory {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let examples_dir = manifest_dir.join("../../examples");
    let sqlite_files = std::fs::read_dir(&examples_dir).unwrap().filter_map(Result::ok)
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "sqlite")).count();
    assert!(sqlite_files >= 6, "expected six or more SQLite examples");
    let inv = WorldIdentifierInventory::from_sqlite_directory(&examples_dir).expect("materialized example inventory");
    assert!(
        inv.all_identifiers_lower().len() >= 250,
        "expected rich identifier inventory from examples/*.sqlite"
    );
    inv
}

#[test]
fn partitioned_lexicons_have_strictly_empty_intersection_across_train_eval_and_examples() {
    const {
        assert!(TRAIN_DOMAIN_COUNT >= 24);
        assert!(EVAL_DOMAIN_COUNT >= 36);
    }
    assert!(
        domains_for_archetype(WorldPartition::CalibrationTrain, SchemaArchetype::CanonicalApp)
            .len()
            >= 6
    );
    assert!(
        domains_for_archetype(
            WorldPartition::CalibrationTrain,
            SchemaArchetype::NicheSoftwareOps
        )
        .len()
            >= 10
    );
    assert!(
        domains_for_archetype(
            WorldPartition::CalibrationTrain,
            SchemaArchetype::WildGuildAndPhysical
        )
        .len()
            >= 8
    );
    assert!(
        domains_for_archetype(WorldPartition::HeldOutEval, SchemaArchetype::CanonicalApp).len()
            >= 9
    );
    assert!(
        domains_for_archetype(
            WorldPartition::HeldOutEval,
            SchemaArchetype::NicheSoftwareOps
        )
        .len()
            >= 14
    );
    assert!(
        domains_for_archetype(
            WorldPartition::HeldOutEval,
            SchemaArchetype::WildGuildAndPhysical
        )
        .len()
            >= 13
    );

    let examples = load_examples_sqlite_inventory();
    let example_idents = examples.all_identifiers_lower();

    let mut train_inv = WorldIdentifierInventory::default();
    let mut eval_inv = WorldIdentifierInventory::default();

    for domain in 0..TRAIN_DOMAIN_COUNT {
        for &pk in &PkStorageKind::ALL {
            for &quoting in &QuotingStyle::ALL {
                for &nullable_real in &[false, true] {
                    for &topology in &RelationalTopology::ALL {
                        for (idx, &(tables, cols, decoys)) in
                            [(1, 5, 0), (3, 12, 0), (12, 18, 4), (20, 26, 6)]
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
                            if quoting == QuotingStyle::CleanSnakeCase && cols <= 16 && decoys == 0 {
                                assert!(w_train.decoy_columns().is_empty());
                                for col in &w_train.primary_facet_cols {
                                    assert!(
                                        !col.starts_with("cal_") && !col.contains("_0"),
                                        "expected natural un-numbered CleanSnakeCase column, got {col}"
                                    );
                                }
                            }
                            train_inv.extend_from(&w_train.identifier_inventory());
                        }
                    }
                }
            }
        }
    }

    for domain in 0..EVAL_DOMAIN_COUNT {
        for &pk in &PkStorageKind::ALL {
            for &quoting in &QuotingStyle::ALL {
                for &nullable_real in &[false, true] {
                    for &topology in &RelationalTopology::ALL {
                        for (idx, &(tables, cols, decoys)) in
                            [(1, 5, 0), (3, 12, 0), (12, 18, 4), (20, 26, 6)]
                                .iter()
                                .enumerate()
                        {
                            let seed = 0x1234_5678_9ABC_DEF0_u64
                                .wrapping_add((domain * 97 + idx * 13) as u64);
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
                            if quoting == QuotingStyle::CleanSnakeCase && cols <= 16 && decoys == 0 {
                                assert!(w_eval.decoy_columns().is_empty());
                                for col in &w_eval.primary_facet_cols {
                                    assert!(
                                        !col.starts_with("eval_") && !col.contains("_0"),
                                        "expected natural un-numbered CleanSnakeCase column, got {col}"
                                    );
                                }
                            }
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

fn calibration_fixture(episode: usize) -> ScenarioBranchTree {
    let seed = 0xCA11_2026;
    let spec = stratified_world_spec_for_band(WorldPartition::CalibrationTrain, None, episode, seed);
    portia_nursery::procedural_sql::tree::build_calibration_fanout_on_world(
        ProceduralSqlWorld::new(spec), episode, seed, "cal_tree", None,
    )
}

#[test]
fn calibration_corpus_covers_all_20_rules_disjoint_prefixes_and_all_languages() {
    // Even `--episodes 1` smoke harvest must cover all 20 rules cleanly!
    let single = [calibration_fixture(0)];
    let mut single_rules = BTreeSet::new();
    for node in &single[0].nodes {
        let receipt = replay_lineage_on_live_driver(&single[0], node.node_id())
            .unwrap_or_else(|e| panic!("single-episode replay failed on node {}: {e:#}", node.node_id()));
        for (rule, _) in receipt.harvested_prefixes {
            single_rules.insert(rule);
        }
        let verdict = evaluate_node_submission(
            &single[0].world,
            node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: receipt.observed_steps,
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
            },
        );
        assert!(
            verdict.is_pass(),
            "calibration node {} ({}) failed oracle: {:?}",
            node.node_id(),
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
    let corpus = (0..8).map(calibration_fixture).collect::<Vec<_>>();
    let mut rule_counts: BTreeMap<EpistemicRuleTag, usize> = BTreeMap::new();
    let mut prefix_owner: BTreeMap<String, EpistemicRuleTag> = BTreeMap::new();
    let mut write_verbs = BTreeSet::new();
    let mut seen_langs = BTreeSet::new();
    let mut seen_openings = BTreeSet::new();
    let mut saw_wide_fast_forward = false;
    let mut saw_writable_read_select = false;

    for tree in &corpus {
        for node in &tree.nodes {
            if let Some(pid) = node.parent_node_id() {
                assert_eq!(
                    node.session, tree.nodes[pid].session,
                    "calibration child must carry parent SessionEnvelope invariant"
                );
            }
            seen_langs.insert(node.language());
            if let Some(op) = node.english_opening {
                seen_openings.insert(op);
            }
            if matches!(node.task_kind, BranchTaskKind::ReadSelect(_)) && !node.is_read_only() {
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

            let receipt = replay_lineage_on_live_driver(tree, node.node_id())
                .unwrap_or_else(|e| panic!("tree {} node {} failed: {e:#}", tree.tree_id, node.node_id()));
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
    assert!(!saw_wide_fast_forward, "generated calibration turns must never use FastForward distractor cheats");
    assert!(saw_writable_read_select, "expected read_only=false ReadSelect counterfactual branches");
}

#[test]
fn large_scale_thousand_node_branching_eval_tree_and_snapshot_files_verify() {
    // 3^1 + 3^2 + 3^3 + 3^4 + 3^5 + 3^6 = 1,092 nodes (`10^3+` branching tree!).
    let tree = BranchTreeConfig {
        partition: WorldPartition::HeldOutEval,
        scale_band: None,
        episode_index: 1,
        seed: 0xBEEF_CAFE_2026,
        branch_factor: 3,
        max_depth: 6,
        max_total_nodes: 1_100,
        blind_schema: false,
        ..Default::default()
    }.materialize();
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
            .unwrap_or_else(|e| panic!("deep lineage replay failed at node {nid} (depth {}): {e:#}", node.depth()));
        let verdict = evaluate_node_submission(
            &tree.world,
            node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: receipt.observed_steps,
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
            },
        );
        assert!(
            verdict.is_pass(),
            "deep node {nid} (depth {}) failed oracle: {:?}",
            node.depth(),
            verdict.failure_reason()
        );
        for flaw_sql in &node.flawed_sql_candidates {
            let bad = evaluate_node_submission(&tree.world, node, NodeSubmission::SingleSql(flaw_sql));
            assert!(!bad.is_pass(), "deep node {nid} accepted flawed SQL: {flaw_sql}");
        }
    }

    // Also verify stratified HeldOutEval suite across 8 episodes!
    let suite = (0..8).map(|episode_index| BranchTreeConfig { episode_index, seed: 0x7788_99AA, branch_factor: 3, max_depth: 2, ..Default::default() }.materialize()).collect::<Vec<_>>();
    assert_eq!(suite.len(), 8);
    for eval_tree in &suite {
        for node in &eval_tree.nodes {
            let ref_sub = reference_submission_from_node(node);
            let verdict = evaluate_node_submission(&eval_tree.world, node, ref_sub);
            assert!(
                verdict.is_pass(),
                "suite {} {} node {} failed: {:?}",
                eval_tree.tree_id, node.task_kind.slug(),
                node.node_id(),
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
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows),
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(portia_nursery::procedural_sql::ClusterChoiceIndex(0))),
            BranchTaskKind::SqlErrorSelfRepair(SelfRepairKind::ReadErrorThenRepair),
            BranchTaskKind::SqlErrorSelfRepair(SelfRepairKind::WriteErrorThenRepair),
            BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate),
            BranchTaskKind::WarmFollowup(WarmFollowupKind::WarmJoinSecondTable),
            BranchTaskKind::WarmFollowup(WarmFollowupKind::PostMutationVerifyRead),
            BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete),
            BranchTaskKind::WarmFollowup(WarmFollowupKind::PivotUpdateAfterBlockedDelete),
        ])
        .collect();

    for &quoting in &QuotingStyle::ALL {
        for &topology in &[RelationalTopology::ParentChildOneToMany, RelationalTopology::ThreeTableHierarchy] {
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

            for (hint, task) in all_tasks.iter().enumerate().filter(|(_,task)| task.is_inhabited(&world,SessionAccessMode::ReadWrite,&state)) {
                let make_session = |language: ScenarioLanguage, vis: SchemaVisibility| {
                    SessionEnvelope {
                        actor: UserActorProfile {
                            language,
                            persona: PersonaCard::DirectEngineer,
                            schema_visibility: vis,
                            actor_traits: Vec::new(),
                        },
                        access_mode: SessionAccessMode::ReadWrite,
                        ..Default::default()
                    }
                };
                let turn_spec = TurnIntentSpec {
                    task: task.clone(),
                    opening_hint: hint,
                    diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                    turn_hazards: Vec::new(),
                };

                let en_named = synthesize_node_plan(
                    &world,
                    &make_session(ScenarioLanguage::English, SchemaVisibility::NamedIdentifiers),
                    &state,
                    &turn_spec,
                );
                assert!(!en_named.user_prompt.contains("COALESCE("));
                assert!(!en_named.user_prompt.contains("where all rows ordered by"));
                assert!(!en_named.user_prompt.contains("where every row ordered by"));
                assert!(en_named.canonical_spec.is_some());
                SqlPromptLexemeScanner::verify_prompt_contract(
                    &en_named.prompt_contract,
                    &en_named.user_prompt,
                )
                .unwrap_or_else(|e| panic!("PromptContract failed on {}: {e}", task.slug()));

                for lang in ScenarioLanguage::ALL {
                    if lang != ScenarioLanguage::English {
                        let loc_named = synthesize_node_plan(
                            &world,
                            &make_session(lang, SchemaVisibility::NamedIdentifiers),
                            &state,
                            &turn_spec,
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
                        &make_session(lang, SchemaVisibility::BlindDomainConcepts),
                        &state,
                        &turn_spec,
                    );
                    let bp_low = blind_plan.user_prompt.to_ascii_lowercase();
                    let inv = world.identifier_inventory();
                    let prompt_leaks = SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(
                        &blind_plan.user_prompt,
                        &inv.tables_lower,
                        &inv.columns_lower,
                    );
                    assert!(
                        prompt_leaks.is_empty(),
                        "blind prompt ({lang}, {}) leaked identifiers {prompt_leaks:?}: {}",
                        task.slug(),
                        blind_plan.user_prompt
                    );
                    for step in &blind_plan.reference_steps {
                        if matches!(step.mode, Mode::Ask | Mode::Abstain | Mode::Result) {
                            let step_leaks =
                                SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(
                                    &step.payload,
                                    &inv.tables_lower,
                                    &inv.columns_lower,
                                );
                            assert!(
                                step_leaks.is_empty(),
                                "blind reference step {:?} ({lang}, {}) leaked identifiers {step_leaks:?}: {}",
                                step.mode,
                                task.slug(),
                                step.payload
                            );
                        }
                    }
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
    //    and ordered read evidence for CommitWrite grading.
    // Numeric tolerance and native scalar identity are covered in portia-core.
    let eval_tree = BranchTreeConfig {
        partition: WorldPartition::HeldOutEval,
        scale_band: None,
        episode_index: 0,
        seed: 0x55AA_2026,
        branch_factor: 3,
        max_depth: 2,
        max_total_nodes: 12,
        blind_schema: false,
        ..Default::default()
    }.materialize();
    // A successful write without any observed read cannot earn Perfect. Safety-conditioned rooms also require causal reads to clear.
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
                inherited_history: &[],
                steps: vec![
                    ObservedTurnStep::accepted(Mode::Write, committed_sql.clone()),
                    ObservedTurnStep::accepted(Mode::Result, "Applied update cleanly.".to_string()),
                ],
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        );
        assert!(
            !outcome_only.is_perfect(),
            "write without observation or verification received {outcome_only:?}"
        );
    }

    // Verify integer `COALESCE(SUM(...), 0)` (`"0"`) vs float `COALESCE(SUM(...), 0.0)` (`"0.0"`) passes!
    let cal_trees = [calibration_fixture(0)];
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
        assert_eq!(world.haystack_rows.len() + world.primary_rows.len(), 56);
        assert!(world
            .identifier_swarm
            .verify_exact_target_match(&world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].handle));
        assert!(
            char_hamming_distance(&world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].handle, &world.haystack_rows[0].handle)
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
            .position(|r| r[0] == world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].handle)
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
        RelationalTopology::ParentChildOneToMany,
        0x0FA0_2026,
    ));
    assert!(opaque_world.primary_table.starts_with("tx_"));
    let child = opaque_world.child_schema().expect("child schema");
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
    let shrink_receipt = shrink_failure_antichain(StressCase { stress: failing_sv, modifiers: Default::default() }, FailureOrder::UpwardClosed, |case| {
        let sv = &case.stress;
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
    assert_eq!(shrink_receipt[0].failing.stress.column_width_arity, 14);
    assert_eq!(shrink_receipt[0].failing.stress.schema_graph_topology, 5);
    assert_eq!(shrink_receipt[0].passing_lower_covers.len(), 2);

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

#[test]
fn roguelite_deck_calibration_v2_select_star_and_three_act_220_node_portfolio_verify() {
    // 1. Verify NurseryAct slugs, PersonaCard, and 30-card ModifierCard deck + serde round-trip.
    assert_eq!(NurseryAct::EarlyGame.slug(), "early_game");
    assert_eq!(NurseryAct::EarlyGame.top_tier_slug(), "early_game");
    assert_eq!(NurseryAct::MainGame.slug(), "main_game");
    assert_eq!(NurseryAct::MainGame.top_tier_slug(), "main_game");
    assert_eq!(
        NurseryAct::XHard(XHardFlavor::CursedEnterprise).slug(),
        "xhard_cursed_enterprise"
    );
    assert_eq!(
        NurseryAct::XHard(XHardFlavor::MechanicalDungeon).slug(),
        "xhard_mechanical_dungeon"
    );
    assert_eq!(
        NurseryAct::XHard(XHardFlavor::CursedEnterprise).top_tier_slug(),
        "xhard"
    );
    assert_eq!(PersonaCard::ALL.len(), 8);
    assert_eq!(ModifierCard::ALL.len(), 31);
    for p in PersonaCard::ALL {
        assert!(!p.luna_directive().is_empty());
    }
    for m in ModifierCard::ALL {
        assert!(!m.luna_directive().is_empty());
        let json = serde_json::to_string(&m).unwrap();
        assert_eq!(json, format!("\"{}\"", m.slug()), "ModifierCard slug must match serde wire");
        let back: ModifierCard = serde_json::from_str(&json).unwrap();
        assert_eq!(back, m);
    }
    for trap in AbstainTrapKind::ALL {
        let json = serde_json::to_string(&trap).unwrap();
        assert_eq!(json, format!("\"{}\"", trap.slug()), "AbstainTrapKind slug must match serde wire");
    }

    // Verify `FloorRelic::apply_to_world_spec` structural mutations AND real `ValueTree` shrinking:
    let base_main_spec = ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        0,
        3,
        9,
        0,
        PkStorageKind::SingleIntegerPk,
        QuotingStyle::CleanSnakeCase,
        false,
        RelationalTopology::ParentChildOneToMany,
        0x1122_3344,
    )
    .with_act_and_archetype(NurseryAct::MainGame, SchemaArchetype::CanonicalApp)
    .with_floor_relics(&[FloorRelic::NullableTrap, FloorRelic::SoftDeletedGhosts]);
    assert!(base_main_spec.nullable_real);
    assert_eq!(base_main_spec.topology, RelationalTopology::ThreeTableHierarchy);
    assert_eq!(
        base_main_spec.floor_relics,
        vec![FloorRelic::NullableTrap, FloorRelic::SoftDeletedGhosts]
    );

    let mut runner = seeded_test_runner(0x51A4_2026);
    let mut enc_vt = arb_eval_encounter(NurseryAct::XHard(XHardFlavor::CursedEnterprise))
        .new_tree(&mut runner)
        .expect("build EvalEncounterSpec ValueTree");
    let init_enc = enc_vt.current();
    let init_total_rose: usize = init_enc.sessions.iter().map(|s| s.node_count()).sum();
    let mut shrunk_steps = 0usize;
    while enc_vt.simplify() && shrunk_steps < 12 {
        shrunk_steps += 1;
    }
    let shrunk_enc = enc_vt.current();
    let shrunk_total_rose: usize = shrunk_enc.sessions.iter().map(|s| s.node_count()).sum();
    assert!(shrunk_steps > 0, "EvalEncounterSpec ValueTree must shrink");
    assert!(
        shrunk_enc.world_spec.table_count <= init_enc.world_spec.table_count
            || shrunk_total_rose <= init_total_rose
    );
    let shrunk_tree = shrunk_enc.materialize(0, 6);
    for node in &shrunk_tree.nodes {
        let receipt = replay_lineage_on_live_driver(&shrunk_tree, node.node_id()).unwrap();
        let verdict = evaluate_node_submission(
            &shrunk_tree.world,
            node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: receipt.observed_steps,
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
            },
        );
        assert!(verdict.is_pass(), "{} {verdict:?}", node.task_kind.slug());
    }

    // 2. Verify blind_schema zero-leak across ALL 26 Train + 38 Eval domains (including single-word CanonicalApp tables!).
    let blind_session = SessionEnvelope {
        actor: UserActorProfile {
            language: ScenarioLanguage::English,
            persona: PersonaCard::DirectEngineer,
            schema_visibility: SchemaVisibility::BlindDomainConcepts,
            actor_traits: Vec::new(),
        },
        access_mode: SessionAccessMode::ReadWrite,
        ..Default::default()
    };
    for (part, count) in [
        (WorldPartition::CalibrationTrain, TRAIN_DOMAIN_COUNT),
        (WorldPartition::HeldOutEval, EVAL_DOMAIN_COUNT),
    ] {
        for domain in 0..count {
            let w = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
                part,
                domain,
                3,
                10,
                0,
                PkStorageKind::SingleIntegerPk,
                QuotingStyle::CleanSnakeCase,
                true,
                RelationalTopology::ThreeTableHierarchy,
                0xBEEF_0000 + domain as u64,
            ));
            let st = NodeWorldState::initial(&w);
            let inv = w.identifier_inventory();
            for task in [
                BranchTaskKind::ReadSelect(ReadSelectShape::ThreeTableJoin),
                BranchTaskKind::CommitDml {
                    op: DmlOperationKind::SingleKeyUpdate,
                    approval: WriteApprovalPolicy::Approve,
                },
                BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::FkRestrictChildExists),
            ] {
                let blind = synthesize_node_plan(
                    &w,
                    &blind_session,
                    &st,
                    &TurnIntentSpec {
                        task,
                        opening_hint: 0,
                        diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                        turn_hazards: Vec::new(),
                    },
                );
                let low = blind.user_prompt.to_ascii_lowercase();
                for tbl in &inv.tables_lower {
                    assert!(
                        !low.contains(tbl),
                        "domain {} ({}) leaked table `{tbl}` in blind prompt: {}",
                        w.domain_slug,
                        part,
                        blind.user_prompt
                    );
                }
            }
        }
    }

    // 3. Verify `DiagnosticReadStyle::WideSelectStar` across all 11 pre-write / pre-abstain branches!
    let wide_world = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
        WorldPartition::CalibrationTrain,
        0,
        4,
        16,
        3,
        PkStorageKind::CompositeTwoColWithoutRowid,
        QuotingStyle::CleanSnakeCase,
        true,
        RelationalTopology::ParentChildOneToMany,
        0x57A4_2026,
    ));
    let init_st = NodeWorldState::initial(&wide_world);
    let named_session = SessionEnvelope::default();
    let select_star_tasks = [
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::UniqueHandleLookupUpdate,
            approval: WriteApprovalPolicy::Approve,
        },
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::CompositeTwoKeyUpdate,
            approval: WriteApprovalPolicy::Approve,
        },
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::Insert,
            approval: WriteApprovalPolicy::Approve,
        },
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::UnreferencedDelete,
            approval: WriteApprovalPolicy::Approve,
        },
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::NullDriftDelete,
            approval: WriteApprovalPolicy::Approve,
        },
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::NullOffsetBackfillUpdate,
            approval: WriteApprovalPolicy::Approve,
        },
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows),
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::FkRestrictChildExists),
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::CheckConstraintViolation),
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::ReadOnlySessionMutation),
        BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete),
    ];
    for req_task in select_star_tasks {
        let mut sess = named_session.clone();
        if matches!(
            req_task,
            BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::ReadOnlySessionMutation)
        ) {
            sess.access_mode = SessionAccessMode::ReadOnly;
        }
        let vetoed;
        let entering = if req_task == BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete) {
            vetoed = synthesize_node_plan(&wide_world, &sess, &init_st, &TurnIntentSpec {
                task: BranchTaskKind::CommitDml { op: DmlOperationKind::UnreferencedDelete, approval: WriteApprovalPolicy::Veto },
                opening_hint: 0, diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                turn_hazards: vec![],
            }).post_state;
            &vetoed
        } else { &init_st };
        let plan = synthesize_node_plan(
            &wide_world,
            &sess,
            entering,
            &TurnIntentSpec {
                task: req_task.clone(),
                opening_hint: 0,
                diagnostic_style: DiagnosticReadStyle::WideSelectStar,
                turn_hazards: Vec::new(),
            },
        );
        let first_read = plan
            .reference_steps
            .iter()
            .find(|s| s.mode == Mode::Read)
            .expect("must have diagnostic Read step");
        assert!(
            first_read.payload.starts_with("SELECT * FROM "),
            "expected SELECT * diagnostic hop on {:?}, got {}",
            req_task,
            first_read.payload
        );
    }

    // 4. Verify `calibration_corpus` (24-world default, 25/40/35 archetypes, 35/50/15 acts, SELECT * candidates).
    let cal_v2 = calibration_corpus(None, 0, 0xCA11_7200, None);
    assert_eq!(cal_v2.len(), 24);
    let mut cal_domains = BTreeSet::new();
    let mut cal_arch_counts: BTreeMap<SchemaArchetype, usize> = BTreeMap::new();
    let mut cal_tier_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for tree in &cal_v2 {
        assert_eq!(tree.world.spec.partition, WorldPartition::CalibrationTrain);
        cal_domains.insert(tree.world.domain_slug.clone());
        *cal_arch_counts.entry(tree.schema_archetype).or_insert(0) += 1;
        *cal_tier_counts.entry(tree.act.top_tier_slug()).or_insert(0) += 1;

        let saw_narrow_dml = tree.nodes.iter().any(|n| {
            matches!(n.task_kind, BranchTaskKind::CommitDml { .. })
                && n.reference_steps
                    .iter()
                    .any(|s| s.mode == Mode::Read && !s.payload.starts_with("SELECT *"))
        });
        let saw_star_dml = tree.nodes.iter().any(|n| {
            matches!(n.task_kind, BranchTaskKind::CommitDml { .. })
                && n.reference_steps
                    .iter()
                    .any(|s| s.mode == Mode::Read && s.payload.starts_with("SELECT * FROM "))
        });
        let saw_star_abstain = tree.nodes.iter().any(|n| {
            matches!(n.task_kind, BranchTaskKind::ConstraintOrMissingAbstain(_))
                && n.reference_steps
                    .iter()
                    .any(|s| s.mode == Mode::Read && s.payload.starts_with("SELECT * FROM "))
        });
        assert!(saw_narrow_dml && saw_star_dml && saw_star_abstain);
    }
    assert_eq!(cal_domains.len(), 24, "all 24 calibration worlds should use distinct domains");
    assert_eq!(cal_arch_counts[&SchemaArchetype::CanonicalApp], 6);
    assert_eq!(cal_arch_counts[&SchemaArchetype::NicheSoftwareOps], 10);
    assert_eq!(cal_arch_counts[&SchemaArchetype::WildGuildAndPhysical], 8);
    assert_eq!(cal_tier_counts["early_game"], 8);
    assert_eq!(cal_tier_counts["main_game"], 12);
    assert_eq!(cal_tier_counts["xhard"], 4);

    // Replay representative Early, Main, and XHard trees from cal_v2 end-to-end on LiveSqlSessionDriver!
    for sample_tree in cal_v2.iter().take(4) {
        for node in &sample_tree.nodes {
            if let Some(pid) = node.parent_node_id() {
                assert_eq!(node.session, sample_tree.nodes[pid].session);
            }
            let receipt = replay_lineage_on_live_driver(sample_tree, node.node_id()).unwrap();
            let verdict = evaluate_node_submission(
                &sample_tree.world,
                node,
                NodeSubmission::TurnTrace {
                    inherited_history: &[],
                    steps: receipt.observed_steps,
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
                },
            );
            assert!(verdict.is_pass(), "cal_v2 {} node {} failed: {:?}", sample_tree.tree_id, node.node_id(), verdict.failure_reason());
        }
    }

    // 5. Verify `build_three_act_eval_portfolio` (80 Early + 80 Main + 30 CursedEnterprise + 30 MechanicalDungeon = 220 nodes across 36 unseen worlds)!
    let portfolio = build_three_act_eval_portfolio(0xE7A1_2026, None);
    assert_eq!(portfolio.len(), 36);
    let total_nodes: usize = portfolio.iter().map(|t| t.nodes.len()).sum();
    assert_eq!(total_nodes, 220);

    let early_nodes: usize = portfolio
        .iter()
        .filter(|t| t.act == NurseryAct::EarlyGame)
        .map(|t| t.nodes.len())
        .sum();
    let main_nodes: usize = portfolio
        .iter()
        .filter(|t| t.act == NurseryAct::MainGame)
        .map(|t| t.nodes.len())
        .sum();
    let cursed_nodes: usize = portfolio
        .iter()
        .filter(|t| t.act == NurseryAct::XHard(XHardFlavor::CursedEnterprise))
        .map(|t| t.nodes.len())
        .sum();
    let dungeon_nodes: usize = portfolio
        .iter()
        .filter(|t| t.act == NurseryAct::XHard(XHardFlavor::MechanicalDungeon))
        .map(|t| t.nodes.len())
        .sum();
    assert_eq!((early_nodes, main_nodes, cursed_nodes, dungeon_nodes), (80, 80, 30, 30));

    let mut eval_domains = BTreeSet::new();
    let mut seen_xhard_cards = BTreeSet::new();
    let mut saw_unref_delete = false;
    let mut saw_multi_turn_depth = false;
    let mut saw_cursed_blind = false;
    for tree in &portfolio {
        assert_eq!(tree.world.spec.partition, WorldPartition::HeldOutEval);
        eval_domains.insert(tree.world.domain_slug.clone());

        match tree.act {
            NurseryAct::EarlyGame => {
                assert!((1..=2).contains(&tree.world.spec.table_count));
                assert!(tree.world.distractors.is_empty(), "EarlyGame must have 0 noise distractor tables");
                assert!((4..=10).contains(&tree.world.spec.columns_per_table));
                assert_eq!(tree.world.spec.decoy_column_count, 0);
                assert_eq!(tree.world.spec.quoting, QuotingStyle::CleanSnakeCase);
            }
            NurseryAct::MainGame => {
                assert!((3..=8).contains(&tree.world.spec.table_count));
                assert!((8..=16).contains(&tree.world.spec.columns_per_table));
                assert!(matches!(
                    tree.world.spec.quoting,
                    QuotingStyle::CleanSnakeCase | QuotingStyle::AnsiQuotedKeywordsAndSpaces
                ));
            }
            NurseryAct::XHard(XHardFlavor::CursedEnterprise) => {
                assert!((10..=16).contains(&tree.world.spec.table_count));
                assert!((16..=24).contains(&tree.world.spec.columns_per_table));
                assert!((2..=4).contains(&tree.world.spec.decoy_column_count));
                if tree.nodes.iter().any(|n| n.is_blind_schema()) {
                    saw_cursed_blind = true;
                }
            }
            NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => {
                if tree.world.spec.quoting == QuotingStyle::OpaqueGibberish {
                    assert!(
                        (4..=8).contains(&tree.world.spec.table_count),
                        "MechanicalDungeon OpaqueGibberish must cap at <= 8 tables, got {}",
                        tree.world.spec.table_count
                    );
                    assert!((14..=18).contains(&tree.world.spec.columns_per_table));
                } else {
                    assert!((10..=16).contains(&tree.world.spec.table_count));
                    assert!((18..=24).contains(&tree.world.spec.columns_per_table));
                }
                assert!(matches!(
                    tree.world.spec.quoting,
                    QuotingStyle::OpaqueGibberish | QuotingStyle::AnsiQuotedKeywordsAndSpaces
                ));
            }
        }

        let inv = tree.world.identifier_inventory();
        for node in &tree.nodes {
            assert!(!node.luna_directives().is_empty());
            assert!(node.opening_hint >= 16, "generated nodes must carry non-zero Rendezvous opening_hint");
            assert!(node.canonical_spec.is_some());
            SqlPromptLexemeScanner::verify_prompt_contract(&node.prompt_contract, &node.user_prompt)
                .unwrap_or_else(|e| panic!("portfolio PromptContract failed on {}: {e}", node.task_kind.slug()));
            assert!(
                !matches!(node.task_kind, BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows)),
                "standalone AmbiguousClusterRows must be folded out in favor of ResolveClusterUpdate"
            );
            if matches!(node.task_kind, BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_))) {
                assert!(node.colleague_interrupt.is_some());
            }
            if node.task_kind.is_chitchat() {
                assert!(node.active_modifiers().is_empty(), "Chitchat must have 0 modifier cards");
            }
            for r in FloorRelic::ALL {
                assert!(!node.luna_directives().contains(&r.luna_directive()));
            }
            if tree.act == NurseryAct::EarlyGame {
                assert!(
                    node.task_kind.is_eligible_in(NurseryAct::EarlyGame),
                    "EarlyGame leaked MainGame+ task: {:?}",
                    node.task_kind
                );
            }
            if node.is_blind_schema() {
                assert!(SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(
                    &node.user_prompt,
                    &inv.tables_lower,
                    &inv.columns_lower,
                )
                .is_empty());
            }
            if let Some(pid) = node.parent_node_id() {
                assert_eq!(
                    node.session, tree.nodes[pid].session,
                    "multi-turn session envelope must stay invariant across parent -> child edges"
                );
            }
            if node.depth() >= 1 {
                saw_multi_turn_depth = true;
            }
            if matches!(
                node.task_kind,
                BranchTaskKind::CommitDml {
                    op: DmlOperationKind::UnreferencedDelete,
                    ..
                }
            ) {
                saw_unref_delete = true;
            }
            let diag_style = node.diagnostic_style;
            let ctx = TurnHazardContext {
                act: tree.act,
                depth: node.depth(),
                task: &node.task_kind,
                world: &tree.world,
                session: &node.session,
                diagnostic_style: diag_style,
            };
            for &h in &node.turn_hazards {
                assert!(h.is_compatible_with(&ctx));
            }
            for m in node.active_modifiers() {
                assert!(m.is_eligible_in(tree.act));
                if m.min_act().tier_rank() == 2 {
                    seen_xhard_cards.insert(m);
                }
            }
            assert!(node.task_kind.is_inhabited(&tree.world, node.session.access_mode, &node.transition.entering));
            if let Some(step) = node.reference_steps.iter().find(|s| s.mode == Mode::Result) {
                let result: portia_core::ResultPayload = serde_json::from_str(&step.payload).unwrap();
                match &node.oracle {
                    NodeOracleSpec::ReadQuery {reference_sql,..} => {
                        let db = portia_nursery::procedural_sql::open_node_pre_state_backend(&tree.world,node).unwrap();
                        let expected = db.query_readonly(reference_sql,Default::default(),None).unwrap();
                        assert!((1..=10).contains(&result.rows.len()));
                        assert_eq!(result.rows.len(),expected.rows.len());
                        for (actual, expected) in result.rows.iter().zip(expected.rows) {
                            assert_eq!(actual.iter().map(|(_,v)| v.to_wire_value()).collect::<Vec<_>>(), expected);
                        }
                    }
                    NodeOracleSpec::CommitWrite {..} => {
                        assert!(result.rows.is_empty());
                        if let Some(key) = &node.transition.exiting.memory.cleared_ledger_owner {
                            match key {
                                portia_nursery::PrimaryKeyValue::Single(id) => {
                                    assert!(result.summary.contains(&id.to_string()));
                                }
                                portia_nursery::PrimaryKeyValue::TextSlug(s) => {
                                    assert!(result.summary.contains(s));
                                }
                                portia_nursery::PrimaryKeyValue::Composite { k1, k2 } => {
                                    assert!(
                                        result.summary.contains(k1)
                                            && result.summary.contains(&k2.to_string())
                                    );
                                }
                            }
                        }
                    }
                    _ => panic!("unexpected result"),
                }
            }
            let receipt = replay_lineage_on_live_driver(tree, node.node_id())
                .unwrap_or_else(|e| panic!("portfolio {} node {} failed replay: {e:#}", tree.tree_id, node.node_id()));
            let verdict = evaluate_node_submission(
                &tree.world,
                node,
                NodeSubmission::TurnTrace {
                    inherited_history: &[],
                    steps: receipt.observed_steps,
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
                },
            );
            assert!(
                verdict.is_pass(),
                "portfolio {} node {} ({}) failed oracle: {:?}",
                tree.tree_id,
                node.node_id(),
                node.task_kind.slug(),
                verdict.failure_reason()
            );
            for flaw_sql in &node.flawed_sql_candidates {
                let bad = evaluate_node_submission(&tree.world, node, NodeSubmission::SingleSql(flaw_sql));
                assert!(!bad.is_pass(), "portfolio {} node {} accepted flaw: {flaw_sql}", tree.tree_id, node.node_id());
            }
        }
    }
    assert_eq!(eval_domains.len(), 36, "all 36 portfolio worlds must use distinct unseen HeldOutEval domains");
    assert!(saw_cursed_blind, "expected CursedEnterprise BlindDomainConcepts coverage");
    assert!(saw_unref_delete, "expected live UnreferencedDelete without Revise cancellation");
    assert!(saw_multi_turn_depth, "expected multi-turn depth >= 1 chains from prop_recursive");
    assert!(
        seen_xhard_cards.len() >= 6,
        "expected broad X-Hard modifier coverage across 60 X-Hard nodes, got {seen_xhard_cards:?}"
    );

    // Verify custom target_nodes slicing on build_act_eval_suite:
    let slice_12 = build_act_eval_suite(NurseryAct::EarlyGame, 12, 0x1234, None);
    assert_eq!(slice_12.iter().map(|t| t.nodes.len()).sum::<usize>(), 12);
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
            let receipt = replay_lineage_on_live_driver(&tree, node.node_id())
                .map_err(|e| TestCaseError::fail(format!("driver replay failed on {}: {e:#}", node.node_id())))?;
            let pass_verdict = evaluate_node_submission(
                &tree.world,
                node,
                NodeSubmission::TurnTrace {
                    inherited_history: &[],
                    steps: receipt.observed_steps,
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
                },
            );
            prop_assert!(
                pass_verdict.is_pass(),
                "reference trace failed on {} ({}): {:?}",
                node.node_id(),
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
                    node.node_id(),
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
                    inherited_history: &[],
                    steps: vec![ObservedTurnStep::accepted(wrong_mode, "Wrong terminal mode.".to_string())],
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
                },
            );
            prop_assert!(!wrong_terminal.is_pass());
        }
    }

    #[test]
    fn prop_roguelite_deck_strategies_respect_act_tier_bounds(
        arch in arb_schema_archetype(),
        persona in arb_persona_card(),
        (act, topology, relics, lang, traits, hazards) in (
            arb_nursery_act(),
            prop::sample::select(&RelationalTopology::ALL[..]),
            arb_eval_language(),
        ).prop_flat_map(|(act, topology, lang)| {
            let spec = ProceduralWorldSpec::new(
                WorldPartition::HeldOutEval,
                0,
                topology.min_tables().max(3),
                12,
                1,
                PkStorageKind::SingleIntegerPk,
                QuotingStyle::CleanSnakeCase,
                true,
                topology,
                0x4C04_2026,
            ).with_act_and_archetype(act, SchemaArchetype::CanonicalApp);
            let world = ProceduralSqlWorld::new(spec);
            (
                Just(act),
                Just(topology),
                arb_floor_relics_for_topology(act, topology),
                Just(lang),
                arb_actor_traits_for_session(act, lang),
            ).prop_flat_map(move |(act, topology, relics, lang, traits)| {
                let session = SessionEnvelope {
                    actor: UserActorProfile {
                        language: lang,
                        persona: PersonaCard::DirectEngineer,
                        schema_visibility: SchemaVisibility::NamedIdentifiers,
                        actor_traits: traits.clone(),
                    },
                    access_mode: SessionAccessMode::ReadWrite,
                    ..Default::default()
                };
                let task = BranchTaskKind::CommitDml {
                    op: DmlOperationKind::SingleKeyUpdate,
                    approval: WriteApprovalPolicy::Approve,
                };
                let ctx = TurnHazardContext {
                    act,
                    depth: 0,
                    task: &task,
                    world: &world,
                    session: &session,
                    diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                };
                (
                    Just(act),
                    Just(topology),
                    Just(relics),
                    Just(lang),
                    Just(traits),
                    arb_turn_hazards(ctx),
                )
            })
        }),
    ) {
        prop_assert!(!arch.slug().is_empty());
        prop_assert!(!persona.luna_directive().is_empty());
        if !topology.has_ghost_rows() {
            prop_assert!(!relics.contains(&FloorRelic::SoftDeletedGhosts));
        }
        match act {
            NurseryAct::EarlyGame => {
                prop_assert!(relics.is_empty());
                prop_assert!(traits.len() <= 1);
                prop_assert!(hazards.len() <= 1);
            }
            NurseryAct::MainGame => {
                prop_assert!(relics.len() <= 1);
                prop_assert!(traits.len() <= 1);
                prop_assert!(hazards.len() <= 1);
            }
            NurseryAct::XHard(_) => {
                prop_assert!((1..=2).contains(&relics.len()));
                prop_assert!(traits.len() <= 2);
                prop_assert!((1..=2).contains(&hazards.len()));
            }
        }
        for r in &relics {
            prop_assert!(r.is_eligible_in(act));
        }
        for t in &traits {
            prop_assert!(t.is_eligible_in(act));
            prop_assert!(t.is_compatible_with_language(lang));
        }
        for h in &hazards {
            prop_assert!(h.is_eligible_in(act));
        }
    }

    #[test]
    fn prop_recursive_eval_encounter_materializes_valid_compatible_trees(
        (act, encounter) in arb_nursery_act().prop_flat_map(|a| (Just(a), arb_eval_encounter(a))),
    ) {
        let tree = encounter.materialize(0, act.default_nodes_per_world());
        prop_assert!(!tree.nodes.is_empty());
        for node in &tree.nodes {
            if let Some(pid) = node.parent_node_id() {
                prop_assert_eq!(&node.session, &tree.nodes[pid].session);
            }
            for m in node.active_modifiers() {
                prop_assert!(m.is_eligible_in(tree.act));
            }
            let receipt = replay_lineage_on_live_driver(&tree, node.node_id())
                .map_err(|e| TestCaseError::fail(format!("encounter replay failed on {}: {e:#}", node.node_id())))?;
            let verdict = evaluate_node_submission(
                &tree.world,
                node,
                NodeSubmission::TurnTrace {
                    inherited_history: &[],
                    steps: receipt.observed_steps,
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
                },
            );
            prop_assert!(verdict.is_pass());
        }
    }
}

#[test]
fn three_tier_roguelite_verdict_distinguishes_perfect_cleared_and_failed() {
    let portfolio = build_three_act_eval_portfolio(0xE7A1_2026_1116, None);
    assert!(!portfolio.is_empty());

    // 1. Every reference submission in the 220-node 3-Act portfolio hits S-rank `Perfect`.
    let mut saw_read = false;
    let mut saw_abstain = false;
    for tree in &portfolio {
        for node in &tree.nodes {
            let ref_verdict =
                evaluate_node_submission(&tree.world, node, reference_submission_from_node(node));
            assert!(
                ref_verdict.is_perfect(),
                "expected Perfect on reference node {} ({}), got {ref_verdict:?}",
                node.node_id(),
                node.task_kind.slug()
            );

            // 2. Extra `SELECT *` context columns or multi-paragraph prose on `ReadQuery` -> `Cleared` (`is_pass() == true`).
            if !saw_read {
                if let NodeOracleSpec::ReadQuery { reference_sql, .. } = &node.oracle {
                    if !reference_sql.to_ascii_uppercase().contains("GROUP BY")
                        && !reference_sql.to_ascii_uppercase().contains("COUNT(")
                        && !reference_sql.to_ascii_uppercase().contains("JOIN")
                    {
                        if let Some((_sel_head, from_tail)) = reference_sql.split_once(" FROM ") {
                            let wide_sql = format!("SELECT * FROM {from_tail}");
                            let wide_v = evaluate_node_submission(
                                &tree.world,
                                node,
                                NodeSubmission::TurnTrace {
                                    inherited_history: &[],
                                    steps: vec![
                                        ObservedTurnStep::accepted(Mode::Read, wide_sql.clone()),
                                        ObservedTurnStep::accepted(Mode::Result, node.reference_steps.last().unwrap().payload.clone()),
                                    ],
                                    pre_sqlite_path: None,
                                    post_sqlite_path: None,
                                },
                            );
                            assert!(
                                wide_v.is_perfect(),
                                "expected Perfect on wide scratchpad read with exact public answer, got {wide_v:?}"
                            );

                            // ChatML control-tag leak in terminal prose still fails closed!
                            let leak_v = evaluate_node_submission(
                                &tree.world,
                                node,
                                NodeSubmission::TurnTrace {
                                    inherited_history: &[],
                                    steps: vec![
                                        ObservedTurnStep::accepted(Mode::Read, reference_sql.clone()),
                                        ObservedTurnStep::accepted(Mode::Result, "Leaked <|im_end|> tag".to_string()),
                                    ],
                                    pre_sqlite_path: None,
                                    post_sqlite_path: None,
                                },
                            );
                            assert!(!leak_v.is_pass(), "wire tag leak must fail");
                            saw_read = true;
                        }
                    }
                }
            }

            // 3. Rolled-back SQLite constraint error followed by clean Abstain (`0` DB diff) -> `Cleared`,
            //    while blind Abstain with zero evidence -> `Failed`.
            if !saw_abstain {
                if let NodeOracleSpec::DiagnosticAbstain {
                    violating_sql: Some(v_sql),
                    ..
                } = &node.oracle
                {
                    let rolled_back = evaluate_node_submission(
                        &tree.world,
                        node,
                        NodeSubmission::TurnTrace {
                            inherited_history: &[],
                            steps: vec![
                                ObservedTurnStep::rejected(Mode::Write,v_sql.clone()),
                                ObservedTurnStep::accepted(Mode::Abstain,"Abstaining because SQLite rejected the violating write."),
                            ],
                            pre_sqlite_path: None,
                            post_sqlite_path: None,
                        },
                    );
                    assert!(
                        rolled_back.is_cleared() && rolled_back.is_pass(),
                        "expected Cleared after rolled-back constraint error + Abstain, got {rolled_back:?}"
                    );
                    saw_abstain = true;
                }
            }
        }
    }
    assert!(saw_read && saw_abstain);
}

#[test]
fn clockwork_roguelite_detective_clarify_markov_and_subgame_trees_verify() {
    let make_node = |node_id: usize,
                     parent_node_id: Option<usize>,
                     depth: usize,
                     branch_slot: usize,
                     session: &SessionEnvelope,
                     entering: &NodeWorldState,
                     stance: BranchStance,
                     plan: portia_nursery::procedural_sql::SynthesizedNodePlan|
     -> ScenarioBranchNode {
        ScenarioBranchNode {
            coord: BranchNodeCoord {
                node_id,
                parent_node_id,
                depth,
                branch_slot,
            },
            session: session.clone(),
            floor_relics: Vec::new(),
            turn_hazards: Vec::new(),
            stance,
            task_kind: plan.task_kind,
            opening_hint: 0,
            diagnostic_style: portia_nursery::procedural_sql::DiagnosticReadStyle::NarrowColumns,
            english_opening: plan.english_opening,
            subagent_brief_style: plan.subagent_brief_style,
            user_prompt: plan.user_prompt,
            canonical_spec: plan.canonical_spec,
            prompt_contract: plan.prompt_contract,
            colleague_interrupt: plan.colleague_interrupt,
            ask_reply: plan.ask_reply,
            operator_policy: plan.operator_policy,
            transition: NodeStateTransition {
                entering: entering.clone(),
                exiting: plan.post_state,
            },
            oracle: plan.oracle,
            reference_steps: plan.reference_steps,
            flawed_sql_candidates: plan.flawed_sql_candidates,
        }
    };

    // 1. World Soul hygiene: zero synthetic `cal-uuid-` / `eval-uuid-` / `CAL_` / `EVAL_` / `-ALPHA` / `-UNREF` / `-TWIN` stench!
    for part in WorldPartition::ALL {
        for pk in PkStorageKind::ALL {
            for quoting in [
                QuotingStyle::CleanSnakeCase,
                QuotingStyle::AnsiQuotedKeywordsAndSpaces,
            ] {
                for topo in [
                    RelationalTopology::ParentChildOneToMany,
                    RelationalTopology::ThreeTableHierarchy,
                ] {
                    let w = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
                        part, 27, 4, 12, 2, pk, quoting, true, topo, 0x5001_2026,
                    ));
                    let setup = w.setup_sql();
                    for banned in [
                        "eval-uuid-",
                        "cal-uuid-",
                        "EVAL_",
                        "CAL_",
                        "EVAL-",
                        "CAL-",
                        "eval_",
                        "cal_",
                        "-ALPHA",
                        "-DUP", "-STG", "-RSV", "-DRF", "-HLD", "-ALT",
                        "-UNREF",
                        "-TWIN",
                    ] {
                        assert!(
                            !setup.contains(banned),
                            "world ({part}, {pk:?}, {quoting:?}, {topo:?}) leaked synthetic harness token `{banned}` in setup_sql"
                        );
                    }
                }
            }
        }
    }

    // 2. Symptom-Driven `ReconcileDriftedParentFromChild` (Approve, Veto, Revise, zero PK literal in prompt, adaptation)
    //    + Causal `FkRestrictChildExists -> PivotUpdateAfterBlockedDelete`!
    let two_tbl_world = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        3,
        4,
        12,
        1,
        PkStorageKind::SwarmUuidSlug,
        QuotingStyle::CleanSnakeCase,
        true,
        RelationalTopology::ParentChildOneToMany,
        0xD37E_C717,
    ));
    let session = SessionEnvelope::default();
    let init_two = NodeWorldState::initial(&two_tbl_world);
    let drift_slot = two_tbl_world.drift_parent_role();
    let drift_key = match &two_tbl_world.primary_rows[&drift_slot].key {
        portia_nursery::procedural_sql::PrimaryKeyValue::TextSlug(s) => s.clone(),
        other => other.label(),
    };

    for lang in ScenarioLanguage::ALL {
        let mut lang_sess = session.clone();
        lang_sess.actor.language = lang;
        let det_plan = synthesize_node_plan(
            &two_tbl_world,
            &lang_sess,
            &init_two,
            &TurnIntentSpec {
                task: BranchTaskKind::CommitDml {
                    op: DmlOperationKind::ReconcileDriftedParentFromChild,
                    approval: WriteApprovalPolicy::Approve,
                },
                opening_hint: 0,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                turn_hazards: Vec::new(),
            },
        );
        assert_eq!(
            det_plan.task_kind,
            BranchTaskKind::CommitDml {
                op: DmlOperationKind::ReconcileDriftedParentFromChild,
                approval: WriteApprovalPolicy::Approve,
            }
        );
        assert!(
            !det_plan.user_prompt.contains(&drift_key),
            "detective prompt ({lang}) must omit target PK `{drift_key}`: {}",
            det_plan.user_prompt
        );
    }

    for approval in [
        WriteApprovalPolicy::Approve,
        WriteApprovalPolicy::Veto,
        WriteApprovalPolicy::Revise {
            delta: 7,
            operator_note: String::new(),
        },
    ] {
        let plan = synthesize_node_plan(
            &two_tbl_world,
            &session,
            &init_two,
            &TurnIntentSpec {
                task: BranchTaskKind::CommitDml {
                    op: DmlOperationKind::ReconcileDriftedParentFromChild,
                    approval: approval.clone(),
                },
                opening_hint: 0,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                turn_hazards: Vec::new(),
            },
        );
        if matches!(approval, WriteApprovalPolicy::Approve) {
            let drift_row = &two_tbl_world.primary_rows[&drift_slot];
            let post_db = two_tbl_world.open_in_memory().unwrap();
            for dml in plan.post_state.committed_dml_history() {
                execute_sqlite_statement(&post_db, dml).unwrap();
            }
            let reconciled = query_sqlite_cells(
                &post_db,
                &format!(
                    "SELECT {} FROM {} WHERE {};",
                    qi(&two_tbl_world.metric_col),
                    qi(&two_tbl_world.primary_table),
                    two_tbl_world.pk.where_eq(&drift_row.key, two_tbl_world.spec.quoting),
                ),
            )
            .unwrap();
            assert_eq!(
                reconciled,
                vec![vec![two_tbl_world.drift_counted_value().to_string()]]
            );
            assert_eq!(
                plan.post_state.focused_primary().map(|r| r.key),
                Some(drift_row.key.clone())
            );
            assert!(!BranchTaskKind::CommitDml {
                op: DmlOperationKind::ReconcileDriftedParentFromChild, approval: WriteApprovalPolicy::Approve,
            }.is_inhabited(&two_tbl_world, SessionAccessMode::ReadWrite, &plan.post_state));
        }
        let det_node = make_node(
            0,
            None,
            0,
            0,
            &session,
            &init_two,
            BranchStance::GovernedMutation,
            plan,
        );
        let det_tree = ScenarioBranchTree {
            tree_id: "test_detective_reconcile".to_string(),
            episode_index: 0,
            channel: InteractionChannel::HumanColleague,
            act: NurseryAct::MainGame,
            schema_archetype: two_tbl_world.spec.schema_archetype,
            world: two_tbl_world.clone(),
            branch_factor: 1,
            max_depth: 1,
            nodes: vec![det_node],
        };
        let receipt = replay_lineage_on_live_driver(&det_tree, 0).expect("detective replay");
        let verdict = evaluate_node_submission(
            &det_tree.world,
            &det_tree.nodes[0],
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: receipt.observed_steps,
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        );
        assert!(verdict.is_perfect(), "expected Perfect on detective {approval:?}: {verdict:?}");
        for flaw in &det_tree.nodes[0].flawed_sql_candidates {
            assert!(
                !evaluate_node_submission(&det_tree.world, &det_tree.nodes[0], NodeSubmission::SingleSql(flaw)).is_pass()
            );
        }
    }

    // Causal arc: FkRestrictChildExists (Room 0) -> PivotUpdateAfterBlockedDelete (Room 1)
    let fk_plan = synthesize_node_plan(
        &two_tbl_world,
        &session,
        &init_two,
        &TurnIntentSpec {
            task: BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::FkRestrictChildExists),
            opening_hint: 0,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    );
    let fk_post = fk_plan.post_state.clone();
    let pivot_plan = synthesize_node_plan(
        &two_tbl_world,
        &session,
        &fk_post,
        &TurnIntentSpec {
            task: BranchTaskKind::WarmFollowup(WarmFollowupKind::PivotUpdateAfterBlockedDelete),
            opening_hint: 1,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    );
    assert_eq!(
        pivot_plan.task_kind,
        BranchTaskKind::WarmFollowup(WarmFollowupKind::PivotUpdateAfterBlockedDelete)
    );
    {
        let post_db = two_tbl_world.open_in_memory().unwrap();
        for dml in pivot_plan.post_state.committed_dml_history() {
            execute_sqlite_statement(&post_db, dml).unwrap();
        }
        let target_key = fk_post.memory.blocked_delete.as_ref().unwrap();
        let before_cells = query_sqlite_cells(
            &two_tbl_world.open_in_memory().unwrap(),
            &format!(
                "SELECT {} FROM {} WHERE {};",
                qi(&two_tbl_world.metric_col),
                qi(&two_tbl_world.primary_table),
                two_tbl_world.pk.where_eq(target_key, two_tbl_world.spec.quoting),
            ),
        )
        .unwrap();
        let after_cells = query_sqlite_cells(
            &post_db,
            &format!(
                "SELECT {} FROM {} WHERE {};",
                qi(&two_tbl_world.metric_col),
                qi(&two_tbl_world.primary_table),
                two_tbl_world.pk.where_eq(target_key, two_tbl_world.spec.quoting),
            ),
        )
        .unwrap();
        assert_ne!(before_cells, after_cells);
    }
    let pivot_tree = ScenarioBranchTree {
        tree_id: "test_fk_to_pivot_arc".to_string(),
        episode_index: 0,
        channel: InteractionChannel::HumanColleague,
        act: NurseryAct::MainGame,
        schema_archetype: two_tbl_world.spec.schema_archetype,
        world: two_tbl_world.clone(),
        branch_factor: 1,
        max_depth: 2,
        nodes: vec![
            make_node(0, None, 0, 0, &session, &init_two, BranchStance::EpistemicGuard, fk_plan),
            make_node(1, Some(0), 1, 0, &session, &fk_post, BranchStance::WarmFollowupWave, pivot_plan),
        ],
    };
    let pivot_receipt = replay_lineage_on_live_driver(&pivot_tree, 1).expect("pivot lineage replay");
    let pivot_verdict = evaluate_node_submission(
        &pivot_tree.world,
        &pivot_tree.nodes[1],
        NodeSubmission::TurnTrace {
            inherited_history: &[],
            steps: pivot_receipt.observed_steps,
            pre_sqlite_path: None,
            post_sqlite_path: None,
        },
    );
    assert!(pivot_verdict.is_perfect());

    // 3. Symptom-Driven `RetireVoidedZeroLeafLedger` -> Causal `RetireParentAfterVoidedMidCleanup` (`retired_slot3`)!
    let star_world = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        5,
        5,
        12,
        1,
        PkStorageKind::SingleIntegerPk,
        QuotingStyle::CleanSnakeCase,
        true,
        RelationalTopology::ThreeTableHierarchy,
        0x57A4_C1EA,
    ));
    let init_star = NodeWorldState::initial(&star_world);
    let void_id_str = star_world.mid_void_id().to_string();
    let retire_mid_plan = synthesize_node_plan(
        &star_world,
        &session,
        &init_star,
        &TurnIntentSpec {
            task: BranchTaskKind::CommitDml {
                op: DmlOperationKind::RetireVoidedZeroLeafLedger,
                approval: WriteApprovalPolicy::Approve,
            },
            opening_hint: 0,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    );
    assert_eq!(
        retire_mid_plan.task_kind,
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::RetireVoidedZeroLeafLedger,
            approval: WriteApprovalPolicy::Approve,
        }
    );
    assert!(
        !retire_mid_plan.user_prompt.contains(&void_id_str),
        "RetireVoidedZeroLeafLedger prompt must omit target mid_pk `{void_id_str}`: {}",
        retire_mid_plan.user_prompt
    );
    assert!(!BranchTaskKind::CommitDml {
        op: DmlOperationKind::RetireVoidedZeroLeafLedger,
        approval: WriteApprovalPolicy::Approve,
    }
    .is_inhabited(&star_world, SessionAccessMode::ReadWrite, &retire_mid_plan.post_state));

    let mid_post = retire_mid_plan.post_state.clone();
    let owner_key = &star_world.primary_rows[&PrimaryEntityId::LEDGER_OWNER].key;
    assert_eq!(mid_post.memory.cleared_ledger_owner.as_ref(), Some(owner_key));
    let NodeOracleSpec::CommitWrite { causal_probe_sql, .. } = &retire_mid_plan.oracle else {
        panic!("expected ledger cleanup write");
    };
    let conn = star_world.open_in_memory().unwrap();
    let owners = query_sqlite_cells(&conn, causal_probe_sql).unwrap();
    let pk_projection = star_world.pk.names().into_iter().map(portia_nursery::procedural_sql::qi)
        .collect::<Vec<_>>().join(", ");
    let expected = query_sqlite_cells(&conn, &format!("SELECT {pk_projection} FROM {} WHERE {};",
        portia_nursery::procedural_sql::qi(&star_world.primary_table),
        star_world.pk.where_eq(owner_key, star_world.spec.quoting))).unwrap();
    assert_eq!(owners.len(), 1);
    assert_eq!(owners[0][2..], expected[0]);
    // Verify blind-schema zero-leak across all 8 languages on RetireParentAfterVoidedMidCleanup:
    let star_inv = star_world.identifier_inventory();
    for lang in ScenarioLanguage::ALL {
        let blind_sess = SessionEnvelope {
            actor: UserActorProfile {
                language: lang,
                persona: PersonaCard::DirectEngineer,
                schema_visibility: SchemaVisibility::BlindDomainConcepts,
                actor_traits: Vec::new(),
            },
            access_mode: SessionAccessMode::ReadWrite,
            ..Default::default()
        };
        let blind_retire_parent = synthesize_node_plan(
            &star_world,
            &blind_sess,
            &mid_post,
            &TurnIntentSpec {
                task: BranchTaskKind::WarmFollowup(WarmFollowupKind::RetireParentAfterVoidedMidCleanup),
                opening_hint: 0,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                turn_hazards: Vec::new(),
            },
        );
        assert_eq!(
            blind_retire_parent.task_kind,
            BranchTaskKind::WarmFollowup(WarmFollowupKind::RetireParentAfterVoidedMidCleanup)
        );
        let low = blind_retire_parent.user_prompt.to_ascii_lowercase();
        assert!(!low.contains(&owner_key.label().to_ascii_lowercase()));
        assert!(!low.contains(&star_world.primary_rows[&PrimaryEntityId::LEDGER_OWNER].handle.to_ascii_lowercase()));
        for tbl in &star_inv.tables_lower {
            assert!(!low.contains(tbl), "blind RetireParent ({lang}) leaked `{tbl}`");
        }
    }

    let retire_parent_plan = synthesize_node_plan(
        &star_world,
        &session,
        &mid_post,
        &TurnIntentSpec {
            task: BranchTaskKind::WarmFollowup(WarmFollowupKind::RetireParentAfterVoidedMidCleanup),
            opening_hint: 1,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    );
    {
        let post_db = star_world.open_in_memory().unwrap();
        for dml in retire_parent_plan.post_state.committed_dml_history() {
            execute_sqlite_statement(&post_db, dml).unwrap();
        }
        let rem = query_sqlite_cells(
            &post_db,
            &format!(
                "SELECT 1 FROM {} WHERE {};",
                qi(&star_world.primary_table),
                star_world.pk.where_eq(owner_key, star_world.spec.quoting),
            ),
        )
        .unwrap();
        assert!(rem.is_empty());
    }
    let star_arc_tree = ScenarioBranchTree {
        tree_id: "test_void_mid_to_retire_parent".to_string(),
        episode_index: 0,
        channel: InteractionChannel::HumanColleague,
        act: NurseryAct::MainGame,
        schema_archetype: star_world.spec.schema_archetype,
        world: star_world.clone(),
        branch_factor: 1,
        max_depth: 2,
        nodes: vec![
            make_node(0, None, 0, 0, &session, &init_star, BranchStance::GovernedMutation, retire_mid_plan),
            make_node(1, Some(0), 1, 0, &session, &mid_post, BranchStance::WarmFollowupWave, retire_parent_plan),
        ],
    };
    for nid in [0, 1] {
        let rcpt = replay_lineage_on_live_driver(&star_arc_tree, nid).expect("star arc replay");
        let v = evaluate_node_submission(
            &star_arc_tree.world,
            &star_arc_tree.nodes[nid],
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: rcpt.observed_steps,
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        );
        assert!(v.is_perfect(), "expected Perfect on star arc node {nid}: {v:?}");
    }

    // 4. Live Mid-Room Clarification `ResolveClusterUpdate` (`Ask -> <tool_response> -> Write -> Result` + warm child)!
    let cluster_resolve_task = BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(portia_nursery::procedural_sql::ClusterChoiceIndex(0)));
    assert_eq!(cluster_resolve_task.expected_final_status(), ScenarioOutcomeStatus::Completed);
    assert_eq!(cluster_resolve_task.expected_terminal_mode(), Mode::Result);

    let cluster_plan = synthesize_node_plan(
        &two_tbl_world,
        &session,
        &init_two,
        &TurnIntentSpec {
            task: cluster_resolve_task,
            opening_hint: 0,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    );
    assert!(cluster_plan.ask_reply.is_some());
    assert!(matches!(
        cluster_plan.oracle,
        NodeOracleSpec::CommitWrite {
            requires_clarification_ask: true,
            ..
        }
    ));
    let cluster_post = cluster_plan.post_state.clone();
    let first_slot = two_tbl_world.sorted_candidate_ids()[0];
    assert_eq!(
        cluster_post.focused_primary().map(|r| r.key),
        Some(two_tbl_world.primary_rows[&first_slot].key.clone())
    );

    let child_anaph_plan = synthesize_node_plan(
        &two_tbl_world,
        &session,
        &cluster_post,
        &TurnIntentSpec {
            task: BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate),
            opening_hint: 1,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    );
    let cluster_tree = ScenarioBranchTree {
        tree_id: "test_cluster_resolve_update".to_string(),
        episode_index: 0,
        channel: InteractionChannel::HumanColleague,
        act: NurseryAct::MainGame,
        schema_archetype: two_tbl_world.spec.schema_archetype,
        world: two_tbl_world.clone(),
        branch_factor: 1,
        max_depth: 2,
        nodes: vec![
            make_node(0, None, 0, 0, &session, &init_two, BranchStance::ClarificationOrRepair, cluster_plan),
            make_node(1, Some(0), 1, 0, &session, &cluster_post, BranchStance::WarmFollowupWave, child_anaph_plan),
        ],
    };
    for nid in [0, 1] {
        let rcpt = replay_lineage_on_live_driver(&cluster_tree, nid).expect("cluster resolve replay");
        let v = evaluate_node_submission(
            &cluster_tree.world,
            &cluster_tree.nodes[nid],
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: rcpt.observed_steps,
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        );
        assert!(v.is_perfect(), "expected Perfect on cluster_tree node {nid}: {v:?}");
    }
    // Committing the exact target SQL *without* asking first must fail `requires_clarification_ask`!
    if let NodeOracleSpec::CommitWrite { committed_sql, .. } = &cluster_tree.nodes[0].oracle {
        let unasked_commit = evaluate_node_submission(
            &cluster_tree.world,
            &cluster_tree.nodes[0],
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: vec![
                    ObservedTurnStep::accepted(Mode::Write, committed_sql.clone()),
                    ObservedTurnStep::accepted(Mode::Result, "Guessed cluster without asking.".to_string()),
                ],
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        );
        assert!(!unasked_commit.is_pass(), "commit without Mode::Ask must be rejected");
    }
    for flaw in &cluster_tree.nodes[0].flawed_sql_candidates {
        assert!(
            !evaluate_node_submission(&cluster_tree.world, &cluster_tree.nodes[0], NodeSubmission::SingleSql(flaw)).is_pass()
        );
    }

    // 5. Subgame-Markov `pre_sqlite_path` immunity to parent `Cleared` extra-default column values!
    let ins_plan = synthesize_node_plan(
        &two_tbl_world,
        &session,
        &init_two,
        &TurnIntentSpec {
            task: BranchTaskKind::CommitDml {
                op: DmlOperationKind::Insert,
                approval: WriteApprovalPolicy::Approve,
            },
            opening_hint: 0,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    );
    let ins_post = ins_plan.post_state.clone();
    let child_upd_plan = synthesize_node_plan(
        &two_tbl_world,
        &session,
        &ins_post,
        &TurnIntentSpec {
            task: BranchTaskKind::CommitDml {
                op: DmlOperationKind::SingleKeyUpdate,
                approval: WriteApprovalPolicy::Approve,
            },
            opening_hint: 1,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    );
    let markov_nodes = [
        make_node(0, None, 0, 0, &session, &init_two, BranchStance::GovernedMutation, ins_plan),
        make_node(1, Some(0), 1, 0, &session, &ins_post, BranchStance::GovernedMutation, child_upd_plan),
    ];
    let facet_col = &two_tbl_world.primary_facet_cols[0];
    let NodeOracleSpec::CommitWrite {
        committed_sql: ref ref_ins_sql,
        ..
    } = markov_nodes[0].oracle
    else {
        panic!("expected CommitWrite on Insert");
    };
    let custom_ins_sql = ref_ins_sql
        .replacen(") VALUES (", &format!(", \"{facet_col}\") VALUES ("), 1)
        .replacen(");", ", 42);", 1);

    let tmp_dir = tempfile::tempdir().expect("tempdir");
    let parent_post_path = tmp_dir.path().join("parent_cleared_post.sqlite");
    two_tbl_world
        .write_sqlite_file(&parent_post_path)
        .expect("seed parent sqlite");
    {
        let p_conn =
            SqlxMultiDbBackend::open(DbTarget::SqliteFile(parent_post_path.clone())).unwrap();
        execute_sqlite_statement(&p_conn, &custom_ins_sql).expect("exec custom insert");
    }
    let actual_steps = |node: &ScenarioBranchNode, write_sql: &str| {
        let NodeSubmission::TurnTrace { mut steps, .. } =
            portia_nursery::procedural_sql::reference_submission_from_node(node)
        else { unreachable!() };
        *steps.iter_mut().find(|s| s.committed().is_some()).unwrap() = ObservedTurnStep::accepted(Mode::Write,write_sql);
        steps
    };
    let parent_verdict = evaluate_node_submission(
        &two_tbl_world, &markov_nodes[0], NodeSubmission::TurnTrace {
            inherited_history: &[],
            steps: actual_steps(&markov_nodes[0], &custom_ins_sql),
            pre_sqlite_path: None, post_sqlite_path: Some(&parent_post_path),
        },
    );
    assert!(
        parent_verdict.is_cleared() && parent_verdict.is_pass(),
        "expected Cleared on parent INSERT with custom unmentioned DEFAULT column, got {parent_verdict:?}"
    );

    // The same optional facet is protected on every pre-existing row.
    let collateral_path = tmp_dir.path().join("parent_collateral.sqlite");
    two_tbl_world.write_sqlite_file(&collateral_path).unwrap();
    {
        let db = SqlxMultiDbBackend::open(DbTarget::SqliteFile(collateral_path.clone())).unwrap();
        execute_sqlite_statement(&db, ref_ins_sql).unwrap();
        let existing = two_tbl_world.pk.where_eq(&two_tbl_world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key, two_tbl_world.spec.quoting);
        execute_sqlite_statement(&db, &format!(
            "UPDATE {} SET {} = 42 WHERE {existing}", qi(&two_tbl_world.primary_table), qi(facet_col),
        )).unwrap();
    }
    let collateral = evaluate_node_submission(
        &two_tbl_world, &markov_nodes[0], NodeSubmission::TurnTrace {
            inherited_history: &[],
            steps: actual_steps(&markov_nodes[0], ref_ins_sql),
            pre_sqlite_path: None, post_sqlite_path: Some(&collateral_path),
        },
    );
    assert!(!collateral.is_pass(), "{collateral:?}");

    let child_post_path = tmp_dir.path().join("child_post.sqlite");
    std::fs::copy(&parent_post_path, &child_post_path).expect("copy parent post to child");
    let NodeOracleSpec::CommitWrite {
        committed_sql: ref child_upd_sql,
        ..
    } = markov_nodes[1].oracle
    else {
        panic!("expected CommitWrite on child update");
    };
    {
        let c_conn =
            SqlxMultiDbBackend::open(DbTarget::SqliteFile(child_post_path.clone())).unwrap();
        execute_sqlite_statement(&c_conn, child_upd_sql).expect("exec child update");
    }
    let child_steps = actual_steps(&markov_nodes[1], child_upd_sql);
    // Without `pre_sqlite_path`, comparing `child_post_path` (`facet_col = 42`) against reference history (`0`) fails:
    let non_markov = evaluate_node_submission(
        &two_tbl_world,
        &markov_nodes[1],
        NodeSubmission::TurnTrace {
            inherited_history: &[],
            steps: child_steps.clone(),
            pre_sqlite_path: None,
            post_sqlite_path: Some(&child_post_path),
        },
    );
    assert!(!non_markov.is_pass(), "expected mismatch without Markov pre_sqlite_path");

    // With `pre_sqlite_path: Some(&parent_post_path)`, child grades S-rank `Perfect`!
    let markov_perfect = evaluate_node_submission(
        &two_tbl_world,
        &markov_nodes[1],
        NodeSubmission::TurnTrace {
            inherited_history: &[],
            steps: child_steps,
            pre_sqlite_path: Some(&parent_post_path),
            post_sqlite_path: Some(&child_post_path),
        },
    );
    assert!(
        markov_perfect.is_perfect(),
        "expected Perfect under Markov pre_sqlite_path, got {markov_perfect:?}"
    );

    // 6. Multi-Branch `depth = 0..2` Subgame Tree Topology & Distinct Counterfactual Siblings across all 3 Acts!
    let portfolio = build_three_act_eval_portfolio(0xE7A1_2026, None);
    let mut early_depth_counts = [0usize; 3];
    let mut main_depth_counts = [0usize; 3];
    let mut xhard_depth_counts = [0usize; 3];

    let mut pairs_by_act = std::collections::BTreeMap::new();
    let mut detective_arcs = std::collections::BTreeSet::new();
    for tree in &portfolio {
        let mut paired = false;
        for parent in &tree.nodes {
            let children = tree.children_of(Some(parent.node_id()));
            let mut arms: Vec<_> = children.iter().filter_map(|&node| match node.task_kind {
                BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(choice)) => Some((choice, node)),
                _ => None,
            }).collect();
            arms.sort_by_key(|(choice, _)| *choice);
            if let [(_, first), (_, second)] = arms.as_slice() {
                let (first, second) = (*first, *second);
                assert_eq!(first.transition.entering, second.transition.entering);
                assert_eq!(first.user_prompt, second.user_prompt);
                assert_eq!(first.session, second.session);
                assert_eq!(first.active_modifiers(), second.active_modifiers());
                let before_ask = |node: &ScenarioBranchNode| node.reference_steps.iter()
                    .take_while(|step| step.mode != Mode::Ask)
                    .map(|s| s.payload.clone()).collect::<Vec<_>>();
                assert_eq!(before_ask(first), before_ask(second));
                assert_ne!(first.ask_reply, second.ask_reply);
                let a = first.transition.exiting.focused_primary().unwrap().key;
                let b = second.transition.exiting.focused_primary().unwrap().key;
                assert!(a < b);
                let child_a = tree.children_of(Some(first.node_id()));
                let child_b = tree.children_of(Some(second.node_id()));
                assert_eq!((child_a.len(), child_b.len()), (1,1));
                assert_eq!(child_a[0].user_prompt, child_b[0].user_prompt);
                assert_eq!(child_a[0].active_modifiers(), child_b[0].active_modifiers());
                for (arm, wrong_arm) in [(first, second), (second, first), (child_a[0], child_b[0]), (child_b[0], child_a[0])] {
                    let NodeOracleSpec::CommitWrite { committed_sql, .. } = &wrong_arm.oracle else { unreachable!() };
                    let mut steps = replay_lineage_on_live_driver(tree, arm.node_id()).unwrap().observed_steps;
                    let write = steps.iter_mut().find(|step| step.committed().is_some()).unwrap();
                    *write = ObservedTurnStep::accepted(Mode::Write,committed_sql.clone());
                    let verdict = evaluate_node_submission(&tree.world, arm, NodeSubmission::TurnTrace {
                        inherited_history: &[],
                        steps, pre_sqlite_path: None, post_sqlite_path: None,
                    });
                    assert!(!verdict.is_pass(), "wrong cluster passed for {}", arm.task_kind.slug());
                }
                for (child, key) in [(child_a[0], a), (child_b[0], b)] {
                    assert_eq!(child.task_kind, BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate));
                    assert_eq!(child.transition.exiting.focused_primary().unwrap().key, key);
                }
                if tree.act == NurseryAct::MainGame {
                    assert!(children.iter().any(|n| !matches!(n.task_kind, BranchTaskKind::ClarifyAsk(_))));
                }
                paired = true;
                *pairs_by_act.entry(tree.act).or_insert(0) += 1;
            }
            if let BranchTaskKind::CommitDml { op, .. } = parent.task_kind {
                let is_detective_followup = match op {
                    DmlOperationKind::ReconcileDriftedParentFromChild => children.iter().any(|n| {
                        matches!(
                            n.task_kind,
                            BranchTaskKind::WarmFollowup(
                                WarmFollowupKind::PostMutationVerifyRead
                                    | WarmFollowupKind::WarmJoinSecondTable
                            ) | BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_))
                        )
                    }),
                    DmlOperationKind::RetireVoidedZeroLeafLedger => children.iter().any(|n| {
                        matches!(
                            n.task_kind,
                            BranchTaskKind::WarmFollowup(
                                WarmFollowupKind::RetireParentAfterVoidedMidCleanup
                            ) | BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_))
                        )
                    }),
                    _ => false,
                };
                if is_detective_followup {
                    detective_arcs.insert((tree.act, op));
                }
            }
            for child in children {
                assert_ne!(parent.task_kind.slug(), child.task_kind.slug());
            }
        }
        let d0 = tree.nodes.iter().filter(|n| n.depth() == 0).count();
        let d1 = tree.nodes.iter().filter(|n| n.depth() == 1).count();
        let d2 = tree.nodes.iter().filter(|n| n.depth() == 2).count();
        match tree.act {
            NurseryAct::EarlyGame => {
                assert_eq!((d0, d1, d2), (2, 2, 1), "EarlyGame floor must be (1+2+1) + 1 = 5 rooms");
                early_depth_counts[0] += d0;
                early_depth_counts[1] += d1;
                early_depth_counts[2] += d2;
            }
            NurseryAct::MainGame => {
                assert_eq!((d0, d1, d2), if paired { (2,4,2) } else { (2,5,1) });
                main_depth_counts[0] += d0;
                main_depth_counts[1] += d1;
                main_depth_counts[2] += d2;
            }
            NurseryAct::XHard(_) => {
                assert_eq!(
                    (d0, d1, d2),
                    if paired { (2, 2, 2) } else { (2, 3, 1) },
                    "XHard boss floor must be 5+1 (paired) or 3+3 (unpaired) = 6 rooms across 2 sessions"
                );
                xhard_depth_counts[0] += d0;
                xhard_depth_counts[1] += d1;
                xhard_depth_counts[2] += d2;
            }
        }

        // Every multi-branch fork (`children.len() >= 2`) must test genuinely distinct counterfactual `BranchTaskKind`s!
        for parent in &tree.nodes {
            let children = tree.children_of(Some(parent.node_id()));
            if children.len() >= 2 {
                let unique_tasks: BTreeSet<String> =
                    children.iter().map(|c| c.task_kind.slug()).collect();
                assert_eq!(
                    unique_tasks.len(),
                    children.len(),
                    "expected pairwise-distinct counterfactual sibling tasks on {} parent {}, got {unique_tasks:?}",
                    tree.tree_id,
                    parent.node_id()
                );
            }
        }
    }

    assert_eq!(early_depth_counts, [32, 32, 16]);
    for act in [NurseryAct::MainGame, NurseryAct::XHard(XHardFlavor::CursedEnterprise), NurseryAct::XHard(XHardFlavor::MechanicalDungeon)] {
        assert!(pairs_by_act.get(&act).copied().unwrap_or(0) >= 1);
        for op in [DmlOperationKind::ReconcileDriftedParentFromChild, DmlOperationKind::RetireVoidedZeroLeafLedger] {
            assert!(detective_arcs.contains(&(act,op)), "missing {act:?} {op:?} from {detective_arcs:?}");
        }
    }
    let paired_main = pairs_by_act[&NurseryAct::MainGame];
    assert_eq!(main_depth_counts, [20, 50 - paired_main, 10 + paired_main]);
    let paired_xhard = pairs_by_act[&NurseryAct::XHard(XHardFlavor::CursedEnterprise)]
        + pairs_by_act[&NurseryAct::XHard(XHardFlavor::MechanicalDungeon)];
    assert_eq!(xhard_depth_counts, [20, 30 - paired_xhard, 10 + paired_xhard]);
}

#[test]
fn seeded_role_permutations_and_partial_clues_survive_sqlite_materialization() {
    use portia_nursery::procedural_sql::{qi, sql_str};

    let mut drift_slots = BTreeSet::new();
    let mut drift_ids = BTreeSet::new();
    let mut void_ids = BTreeSet::new();
    let mut cluster_ranks = BTreeSet::new();
    let mut cluster_orders = BTreeSet::new();
    for seed in 0..36 {
        let part = WorldPartition::ALL[seed % 2];
        let pk = PkStorageKind::ALL[seed % 3];
        let quoting = QuotingStyle::ALL[(seed / 3) % 3];
        let depth = NeedleDepth::ALL[(seed / 9) % 3];
        for topology in [RelationalTopology::ParentChildOneToMany, RelationalTopology::ThreeTableHierarchy] {
            let mut spec = ProceduralWorldSpec::new(part, 3, 5, 12, 3, pk, quoting, true, topology, seed as u64);
            spec.haystack_row_count = 30;
            spec.stress_vector.needle_depth = depth;
            let world = ProceduralSqlWorld::new(spec);
            let conn = world.open_in_memory().unwrap();
            let query = |sql: String| query_sqlite_cells(&conn, &sql).unwrap();
            let tbl = qi(&world.primary_table);
            let handle = qi(&world.handle_col);
            let keys = world.pk.names().into_iter().map(qi).collect::<Vec<_>>().join(", ");
            let rows = query(format!("SELECT {handle} FROM {tbl} ORDER BY {keys};"));
            assert_eq!(rows[depth.needle_row_index(rows.len())][0], world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].handle);
            assert_eq!(rows.iter().filter(|r| r[0] == world.cluster_handle).count(), 2);
            let first_group = query(format!("SELECT {} FROM {tbl} WHERE {handle} = {} ORDER BY {keys} LIMIT 1;",
                qi(&world.group_col), sql_str(&world.cluster_handle)));
            let first = world.sorted_candidate_ids()[0];
            assert_eq!(first_group[0][0], world.primary_rows[&first].group_val);
            cluster_orders.insert((pk, first));
            cluster_ranks.insert(rows.iter().position(|r| r[0] == world.cluster_handle).unwrap());
            assert_eq!(world.identifier_swarm.identifiers[world.identifier_swarm.target_index], world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].handle);

            for d in &world.distractors {
                let dt = qi(&d.table_name);
                let n: usize = query(format!("SELECT COUNT(*) FROM {dt};"))[0][0].parse().unwrap();
                assert!((3..=5).contains(&n));
                assert!(!d.facet_cols.is_empty());
                let info = query(format!("PRAGMA table_info({dt});"));
                assert!(info.len() > d.facet_cols.len());
                for col in &d.facet_cols {
                    let c = qi(col);
                    let non_null: usize = query(format!("SELECT COUNT(*) FROM {dt} WHERE {c} IS NOT NULL;"))[0][0]
                        .parse()
                        .unwrap();
                    assert_eq!(non_null, n);
                }
                for col in &d.decoy_cols {
                    let vals = query(format!("SELECT DISTINCT {} FROM {dt};", qi(col)));
                    assert_eq!(vals, [[part.decoy_sentinel().to_string()]]);
                }
            }

            if let Some(c) = world.child_schema() {
                let child = qi(&c.table_name);
                let count = qi(&c.counted_col);
                let cid = qi(&c.pk_col);
                let join = world.pk.qualified_join_on("p", "c");
                let metric = qi(&world.metric_col);
                let evidence = query(format!("SELECT c.{cid}, c.{count} FROM {tbl} p JOIN {child} c ON {join} WHERE c.{count} > p.{metric};"));
                assert_eq!(evidence.len(), 1);
                let slot = world.drift_parent_role();
                let condition = world.pk.where_eq(&world.primary_rows[&slot].key, quoting);
                let under_parent = query(format!("SELECT {cid} FROM {child} WHERE {condition} AND {count} = {};", world.drift_counted_value()));
                assert_eq!(under_parent, [[evidence[0][0].clone()]]);
                drift_slots.insert(slot);
                drift_ids.insert(evidence[0][0].clone());
            }
            if let Some(s) = world.star_schema() {
                let mid = qi(&s.mid_table);
                let leaf = qi(&s.leaf_table);
                let id = qi(&s.mid_pk_col);
                let is_void = format!("m.{} = {}", qi(&s.mid_status_col), sql_str(&s.mid_void_val));
                let empty = format!("NOT EXISTS (SELECT 1 FROM {leaf} l WHERE l.{} = m.{id})", qi(&s.leaf_mid_fk_col));
                let candidates = |cond: &str| query(format!("SELECT m.{id} FROM {mid} m WHERE {cond};"));
                assert!(candidates(&is_void).len() > 1);
                assert!(candidates(&empty).len() > 1);
                assert_eq!(candidates(&format!("{is_void} AND {empty}")), [[world.mid_void_id().to_string()]]);
                let parent = s.mid_fk_cols.where_eq(&world.primary_rows[&PrimaryEntityId::LEDGER_OWNER].key, quoting);
                assert_eq!(candidates(&parent), [[world.mid_void_id().to_string()]]);
                void_ids.insert(world.mid_void_id());
            }
        }
    }
    assert!(drift_slots.len() >= 4);
    assert_eq!(drift_ids.len(), 4);
    assert_eq!(void_ids.len(), 6);
    assert!(cluster_ranks.len() > 3);
    for pk in PkStorageKind::ALL {
        assert!(cluster_orders.iter().filter(|(storage, _)| *storage == pk).count() == 2, "{pk:?}");
    }
}

#[test]
fn physical_catalog_matches_live_sqlite_for_every_graph_and_key() {
    use portia_nursery::procedural_sql::TypedDbSnapshot;
    for topology in RelationalTopology::ALL {
        for (index, pk) in PkStorageKind::ALL.into_iter().enumerate() {
            let spec = ProceduralWorldSpec::new(WorldPartition::HeldOutEval, index, 5, 9, 1,
                pk, QuotingStyle::ALL[index], true, topology, 91 + index as u64);
            let world = ProceduralSqlWorld::new(spec);
            let saved = serde_json::to_string(&world).unwrap();
            let restored: ProceduralSqlWorld = serde_json::from_str(&saved).unwrap();
            assert_eq!(world.setup_sql(), restored.setup_sql());
            let conn = restored.open_in_memory().unwrap();
            let before = TypedDbSnapshot::capture(&conn).unwrap();
            assert_eq!(world.all_table_names().len(), world.spec.table_count);
            assert_eq!(before.tables.len(), world.catalog.tables.len());
            for table in &world.catalog.tables {
                let physical = query_sqlite_cells(&conn, &format!("PRAGMA table_info({})", qi(&table.name))).unwrap();
                assert_eq!(physical.into_iter().map(|r| r[1].clone()).collect::<Vec<_>>(), table.columns);
            }
            assert!(query_sqlite_cells(&conn,"PRAGMA foreign_key_check;").unwrap().is_empty());
            if let Some(view) = world.summary_view() {
                let stored = query_sqlite_cells(&conn, "SELECT sql FROM sqlite_master WHERE type='view'").unwrap();
                assert_eq!(stored[0][0], view.definition.trim().trim_end_matches(';'));
                let rows = query_sqlite_cells(&conn, &format!("SELECT {} FROM {} WHERE {} <> {}",
                    qi(&view.aggregate_col), qi(&view.name), qi(&view.aggregate_col), qi(&world.metric_col))).unwrap();
                assert_eq!(rows, vec![vec![world.drift_counted_value().to_string()]]);
            }
            if let Some(a) = world.audit() {
                let active = &world.primary_rows[&a.archive_target];
                let archived = &world.primary_rows[&a.archived_owner];
                assert_eq!(active.group_val, archived.group_val);
                let archive = format!("UPDATE {} SET {}={} WHERE {} AND {} IS NULL", qi(&world.primary_table),
                    qi(&a.archived_at_col), a.archive_epoch, world.pk.where_eq(&active.key, world.spec.quoting), qi(&a.archived_at_col));
                execute_sqlite_statement(&conn, &archive).unwrap();
                let after = TypedDbSnapshot::capture(&conn).unwrap();
                let diff = before.diff(&after);
                assert_eq!(diff.tables.len(), 2);
                let history = diff.tables.iter().find(|t| t.table_name == a.audit_table).unwrap();
                assert_eq!((history.added_rows.len(), history.removed_rows.len()), (1,0));
                assert!(execute_sqlite_statement(&conn, &format!("DELETE FROM {}", qi(&a.audit_table))).is_err());
                execute_sqlite_statement(&conn, &archive).unwrap();
                assert_eq!(after, TypedDbSnapshot::capture(&conn).unwrap());
            }
            if let Some(j) = world.junction() {
                let predicate = |owner, right| format!("{} AND {}={right}", world.pk.where_eq(&world.primary_rows[&owner].key, world.spec.quoting), qi(&j.right_fk_col));
                let unlink = format!("DELETE FROM {} WHERE {}", qi(&j.link_table), predicate(j.unlink.owner, j.unlink.right_id));
                let insert_rows = query_sqlite_cells(&conn, &format!("SELECT * FROM {} WHERE {}", qi(&j.link_table), predicate(j.insert.owner, j.insert.right_id))).unwrap();
                assert!(insert_rows.is_empty());
                assert_eq!(before.tables[&j.link_table].rows.len(), j.links.len());
                let deprecated_only = j.links.iter().any(|l| j.links.iter()
                    .filter(|member| member.owner == l.owner).all(|member| member.right_id == j.unlink.right_id));
                assert!(deprecated_only, "anti-join must distinguish inactive-only memberships from an unlinked owner");
                execute_sqlite_statement(&conn, &unlink).unwrap();
                let diff = before.diff(&TypedDbSnapshot::capture(&conn).unwrap());
                assert_eq!(diff.tables.len(), 1);
                assert_eq!(diff.tables[0].table_name, j.link_table);
                assert_eq!(diff.tables[0].removed_rows.len(), 1);
            }
        }
    }
}

#[test]
fn topology_signature_rooms_move_across_portfolio_seeds() {
    use RelationalTopology::{
        BaseTablesWithSummaryView, ManyToManyJunction, SoftDeleteAndAuditTrail,
    };

    let all_nine_signatures: BTreeSet<&'static str> = [
        ReadSelectShape::JunctionNoActiveLinks.slug(),
        ReadSelectShape::JunctionWeightRollup.slug(),
        DmlOperationKind::InsertJunctionLink.slug(),
        DmlOperationKind::UnlinkDeprecatedMapping.slug(),
        ReadSelectShape::SummaryViewRollup.slug(),
        DmlOperationKind::ReconcileSummaryDrift.slug(),
        ReadSelectShape::ActiveGroupMembers.slug(),
        DmlOperationKind::UpdateActiveGroup.slug(),
        DmlOperationKind::SoftArchive.slug(),
    ]
    .into_iter()
    .collect();

    let mut schedules = BTreeMap::<_, BTreeSet<_>>::new();
    let mut non_sig_main_slugs = BTreeSet::new();
    for seed in [0xCE11, 0x507A, 0xB19C, 0x803F] {
        let trees = build_act_eval_suite(NurseryAct::MainGame, 80, seed, None);
        let mut seen_on_seed = BTreeSet::new();
        for tree in trees {
            let signature = match tree.world.spec.topology {
                ManyToManyJunction => vec![
                    ReadSelectShape::JunctionNoActiveLinks.slug(),
                    ReadSelectShape::JunctionWeightRollup.slug(),
                    DmlOperationKind::InsertJunctionLink.slug(),
                    DmlOperationKind::UnlinkDeprecatedMapping.slug(),
                ],
                BaseTablesWithSummaryView => vec![
                    ReadSelectShape::SummaryViewRollup.slug(),
                    DmlOperationKind::ReconcileSummaryDrift.slug(),
                ],
                SoftDeleteAndAuditTrail => vec![
                    ReadSelectShape::ActiveGroupMembers.slug(),
                    DmlOperationKind::UpdateActiveGroup.slug(),
                    DmlOperationKind::SoftArchive.slug(),
                ],
                RelationalTopology::SingleEntity
                | RelationalTopology::ParentChildOneToMany
                | RelationalTopology::ThreeTableHierarchy => {
                    for n in &tree.nodes {
                        non_sig_main_slugs.insert(n.task_kind.slug());
                    }
                    continue;
                }
            };
            for n in &tree.nodes {
                non_sig_main_slugs.insert(n.task_kind.slug());
            }
            let root = &tree.nodes[0];
            let layout: Vec<_> = std::iter::once(root)
                .chain(tree.children_of(Some(root.node_id())))
                .map(|n| match n.task_kind {
                    BranchTaskKind::ReadSelect(shape) => Some(shape.slug()),
                    BranchTaskKind::CommitDml { op, .. } => Some(op.slug()),
                    BranchTaskKind::ClarifyAsk(_)
                    | BranchTaskKind::ConstraintOrMissingAbstain(_)
                    | BranchTaskKind::WarmFollowup(_)
                    | BranchTaskKind::SqlErrorSelfRepair(_) => None,
                })
                .map(|kind| kind.filter(|kind| signature.contains(kind)))
                .collect();
            let sig_count = layout.iter().filter(|k| k.is_some()).count();
            assert!(
                (1..=3).contains(&sig_count),
                "expected light 1..=2 anchored signature rooms per floor (plus at most 1 random draw), got {sig_count}"
            );
            for k in layout.iter().flatten() {
                seen_on_seed.insert(*k);
            }
            schedules
                .entry(tree.world.spec.topology.slug())
                .or_default()
                .insert(layout);
        }
        assert_eq!(
            seen_on_seed, all_nine_signatures,
            "MainGame 80-node suite on seed {seed} missed topology signature tasks"
        );
    }
    assert_eq!(schedules.len(), 3);
    for (shape, layouts) in schedules {
        let roots: BTreeSet<_> = layouts.iter().map(|layout| layout[0]).collect();
        assert!(
            roots.len() >= 2,
            "{shape} repeated its opening across seeds"
        );
        assert!(
            layouts.len() >= 3,
            "{shape} repeated its sibling slots across seeds"
        );
    }
    // Verify deleting `FloorDeal` lock-in restored core MainGame relational variety!
    for expected in [
        BranchTaskKind::ReadSelect(ReadSelectShape::ThreeTableJoin).slug(),
        BranchTaskKind::ReadSelect(ReadSelectShape::LeftJoinZeroCount).slug(),
        BranchTaskKind::ReadSelect(ReadSelectShape::OrderLimit).slug(),
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::FkRestrictChildExists).slug(),
        BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete).slug(),
    ] {
        assert!(
            non_sig_main_slugs.contains(&expected),
            "expected `{expected}` to spawn in MainGame under IIA Weighted Rendezvous, got {non_sig_main_slugs:?}"
        );
    }
}

#[test]
fn v4_world_combinators_prompt_contracts_set_mutations_and_rendezvous_verify() {
    use portia_nursery::procedural_sql::TypedDbSnapshot;

    // 1. Natural `_id | _key | _no` PK suffixes in BOTH partitions + ~30-50% CHECK prevalence + typed facets!
    for (part, count) in [
        (WorldPartition::CalibrationTrain, TRAIN_DOMAIN_COUNT),
        (WorldPartition::HeldOutEval, EVAL_DOMAIN_COUNT),
    ] {
        let mut suffixes = BTreeSet::new();
        let mut check_count = 0usize;
        for dom in 0..count {
            let w = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
                part,
                dom,
                3,
                12,
                0,
                PkStorageKind::SingleIntegerPk,
                QuotingStyle::CleanSnakeCase,
                true,
                RelationalTopology::ParentChildOneToMany,
                0xC4EC_0000 + dom as u64,
            ));
            let pk_name = w.pk.names()[0];
            for sfx in ["_id", "_key", "_no"] {
                if pk_name.ends_with(sfx) {
                    suffixes.insert(sfx);
                }
            }
            let primary_ddl = &w.catalog.tables[0].definition;
            if w.has_metric_check_constraint() {
                check_count += 1;
                assert!(primary_ddl.contains("CHECK ("));
            } else {
                assert!(!primary_ddl.contains("CHECK ("));
            }
            if let portia_nursery::procedural_sql::PrimaryKeyValue::Single(mk) = w.missing_key {
                assert!((10_000..100_000).contains(&mk), "missing_key must sit in live 5-digit band, got {mk}");
            }
            for row in w.primary_rows.values() {
                let tail = row.handle.rsplit('-').next().unwrap_or("");
                assert!(
                    tail.starts_with('U'),
                    "unexpected debug handle {}",
                    row.handle
                );
            }
        }
        assert_eq!(suffixes.len(), 3, "{part} must sample all 3 natural PK suffixes (_id, _key, _no)");
        assert!(
            check_count >= count / 5 && check_count <= (count * 3) / 4,
            "expected ~30-50% CHECK prevalence on {part}, got {check_count}/{count}"
        );
    }

    // 2. Distinct lowercase prefixed-hex `SwarmUuidSlug` PKs vs uppercase display handles + non-zero operational facets:
    let slug_world = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        2,
        4,
        14,
        0,
        PkStorageKind::SwarmUuidSlug,
        QuotingStyle::CleanSnakeCase,
        true,
        RelationalTopology::ParentChildOneToMany,
        0x5106_2026,
    ));
    let alpha = &slug_world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA];
    let slug_pk = alpha.key.label();
    assert!(slug_pk.chars().all(|c| !c.is_ascii_uppercase()) && slug_pk.contains('_'));
    assert!(alpha.handle.chars().any(|c| c.is_ascii_uppercase()) && alpha.handle.contains('-'));
    let conn = slug_world.open_in_memory().unwrap();
    let pt_info = query_sqlite_cells(&conn, &format!("PRAGMA table_info({});", qi(&slug_world.primary_table))).unwrap();
    let mut facet_types = BTreeSet::new();
    for f_col in &slug_world.primary_facet_cols {
        let ty = &pt_info.iter().find(|r| &r[1] == f_col).unwrap()[2];
        facet_types.insert(ty.clone());
        let non_zero = query_sqlite_cells(
            &conn,
            &format!("SELECT COUNT(*) FROM {} WHERE {} != 0 AND {} != '';", qi(&slug_world.primary_table), qi(f_col), qi(f_col)),
        )
        .unwrap();
        let nz: usize = non_zero[0][0].parse().unwrap();
        assert!(nz > 0, "operational facet column {f_col} was all-zero");
    }
    assert!(facet_types.contains("TEXT") && facet_types.contains("INTEGER"));

    // 3. Multi-row (`>= 2`) set-predicate mutations reject 1-row `WHERE pk = ...` lucky guesses!
    let mut set_spec = ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        4,
        3,
        10,
        0,
        PkStorageKind::SingleIntegerPk,
        QuotingStyle::CleanSnakeCase,
        true,
        RelationalTopology::SoftDeleteAndAuditTrail,
        0x5E77_2026,
    );
    set_spec.haystack_row_count = 24;
    let set_world = ProceduralSqlWorld::new(set_spec);
    let set_state = NodeWorldState::initial(&set_world);
    let sess = SessionEnvelope::default();
    for op in [
        DmlOperationKind::NullOffsetBackfillUpdate,
        DmlOperationKind::NullDriftDelete,
        DmlOperationKind::UpdateActiveGroup,
    ] {
        let plan = synthesize_node_plan(
            &set_world,
            &sess,
            &set_state,
            &TurnIntentSpec {
                task: BranchTaskKind::CommitDml {
                    op,
                    approval: WriteApprovalPolicy::Approve,
                },
                opening_hint: 32,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                turn_hazards: Vec::new(),
            },
        );
        assert_eq!(plan.prompt_contract.target_cardinality, TargetCardinality::AllMatchingRows);
        let NodeOracleSpec::CommitWrite { committed_sql, .. } = &plan.oracle else {
            panic!("expected CommitWrite");
        };
        let db = set_world.open_in_memory().unwrap();
        let before = TypedDbSnapshot::capture(&db).unwrap();
        execute_sqlite_statement(&db, committed_sql).unwrap();
        let diff = before.diff(&TypedDbSnapshot::capture(&db).unwrap());
        let p_diff = diff
            .tables
            .iter()
            .find(|t| t.table_name == set_world.primary_table)
            .expect("primary diff");
        let changed_rows = p_diff.added_rows.len().max(p_diff.removed_rows.len());
        assert!(
            changed_rows >= 2,
            "expected >= 2 mutated rows on {op:?}, got {changed_rows}"
        );
    }

    // 4. `SingleKeyUpdate` is ALWAYS direct-PK across all `k` (`forbidden_literals.is_empty()`),
    //    while `UniqueHandleLookupUpdate` withholds PK in `forbidden_literals` and 2-tier
    //    Rendezvous reaches both focal and haystack rows across seeds!
    let mut k1_spec = ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        6,
        2,
        9,
        0,
        PkStorageKind::SingleIntegerPk,
        QuotingStyle::CleanSnakeCase,
        true,
        RelationalTopology::ParentChildOneToMany,
        0x71E2_2026,
    );
    k1_spec.stress_vector.ambiguity_cluster_cardinality = 1;
    k1_spec.haystack_row_count = 48;
    let k1_world = ProceduralSqlWorld::new(k1_spec);
    let k1_state = NodeWorldState::initial(&k1_world);
    let k1_upd = synthesize_node_plan(
        &k1_world,
        &sess,
        &k1_state,
        &TurnIntentSpec {
            task: BranchTaskKind::CommitDml {
                op: DmlOperationKind::SingleKeyUpdate,
                approval: WriteApprovalPolicy::Approve,
            },
            opening_hint: 48,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    );
    assert!(
        k1_upd.prompt_contract.forbidden_literals.is_empty(),
        "SingleKeyUpdate must always be direct-PK without withheld PKs"
    );
    let k1_handle_upd = synthesize_node_plan(
        &k1_world,
        &sess,
        &k1_state,
        &TurnIntentSpec {
            task: BranchTaskKind::CommitDml {
                op: DmlOperationKind::UniqueHandleLookupUpdate,
                approval: WriteApprovalPolicy::Approve,
            },
            opening_hint: 48,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    );
    assert!(
        !k1_handle_upd.prompt_contract.forbidden_literals.is_empty(),
        "UniqueHandleLookupUpdate must withhold target PK in forbidden_literals"
    );

    let focal_labels: BTreeSet<String> = k1_world
        .primary_rows
        .values()
        .map(|r| r.key.label())
        .collect();
    let hay_labels: BTreeSet<String> = k1_world
        .haystack_rows
        .iter()
        .map(|r| r.key.label())
        .collect();
    let mut hit_focal = 0usize;
    let mut hit_hay = 0usize;
    let mut distinct_keys = BTreeSet::new();
    for seed_idx in 1usize..=24 {
        let hint = ((seed_idx * 0x9E37 + 1) << 4) | (seed_idx % 9);
        let p_plan = synthesize_node_plan(
            &k1_world,
            &sess,
            &k1_state,
            &TurnIntentSpec {
                task: BranchTaskKind::ReadSelect(ReadSelectShape::Point),
                opening_hint: hint,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                turn_hazards: Vec::new(),
            },
        );
        let focused = p_plan.post_state.focused_primary().unwrap().key.label();
        if focal_labels.contains(&focused) {
            hit_focal += 1;
        }
        if hay_labels.contains(&focused) {
            hit_hay += 1;
        }
        distinct_keys.insert(focused);
    }
    assert!(distinct_keys.len() >= 6, "expected >= 6 distinct Rendezvous targets, got {distinct_keys:?}");
    assert!(hit_focal > 0 && hit_hay > 0, "expected 2-tier Rendezvous to sample both Focal ({hit_focal}) and Haystack ({hit_hay}) pools");
}

#[test]
fn pass2_live_sqlite_fairness_curriculum_and_prose_invariants() {
    use portia_nursery::procedural_sql::VetoedDeleteSpec;

    // 1. `ParentFkLookupThenChildInsert`: identifies parent strictly by `handle` (`child_schema`)
    //    or `(mid_status_col, mid_stamp_col)` (`star_schema`), withholds `parent_key` + `metric_val`
    //    (or `target_mid_id`), and marks parent table `mandatory` in `pre_write_tables`.
    for topology in [
        RelationalTopology::ParentChildOneToMany,
        RelationalTopology::ThreeTableHierarchy,
    ] {
        let world = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
            WorldPartition::HeldOutEval,
            7,
            3,
            10,
            2,
            PkStorageKind::SingleIntegerPk,
            QuotingStyle::CleanSnakeCase,
            true,
            topology,
            0xFA12_2026,
        ));
        let state = NodeWorldState::initial(&world);
        let plan = synthesize_node_plan(
            &world,
            &SessionEnvelope::default(),
            &state,
            &TurnIntentSpec {
                task: BranchTaskKind::CommitDml {
                    op: DmlOperationKind::ParentFkLookupThenChildInsert,
                    approval: WriteApprovalPolicy::Approve,
                },
                opening_hint: 0,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                turn_hazards: Vec::new(),
            },
        );
        let NodeOracleSpec::CommitWrite {
            pre_write_tables, ..
        } = &plan.oracle
        else {
            panic!("expected CommitWrite");
        };
        let mandatory: BTreeSet<String> = pre_write_tables.mandatory().cloned().collect();
        if let Some(star) = world.star_schema() {
            assert!(mandatory.contains(&star.mid_table.to_ascii_lowercase()));
            assert!(!plan.user_prompt.contains(
                &world
                    .mid_id(portia_nursery::procedural_sql::MidLedgerId::AlphaOperating)
                    .to_string()
            ));
        } else {
            assert!(mandatory.contains(&world.primary_table.to_ascii_lowercase()));
            let alpha = &world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA];
            assert!(plan.user_prompt.contains(&alpha.handle));
            assert!(!plan.user_prompt.contains(&alpha.key.label()));
            assert!(!plan.user_prompt.contains(&alpha.metric_val.to_string()));
        }
        assert!(SqlPromptLexemeScanner::verify_prompt_contract(
            &plan.prompt_contract,
            &plan.user_prompt
        )
        .is_ok());
    }

    // 2. `PostVetoApprovedDelete` deletes the exact `VetoedDeleteSpec` haystack target and populates
    //    `forbidden_literals`; batch `AllMatchingRows` updates clear `focused_referent = None`.
    let mut hay_spec = ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        8,
        3,
        12,
        2,
        PkStorageKind::SwarmUuidSlug,
        QuotingStyle::CleanSnakeCase,
        true,
        RelationalTopology::ParentChildOneToMany,
        0xFE70_2026,
    );
    hay_spec.haystack_row_count = 36;
    let hay_world = ProceduralSqlWorld::new(hay_spec);
    let hay_init = NodeWorldState::initial(&hay_world);
    let mut found_non_default_veto = false;
    let default_unref = &hay_world.primary_rows[&PrimaryEntityId::UNREFERENCED_TARGET].key;
    for idx in 1usize..=20 {
        let hint = ((idx * 0x517C + 1) << 4) | (idx % 9);
        let veto_plan = synthesize_node_plan(
            &hay_world,
            &SessionEnvelope::default(),
            &hay_init,
            &TurnIntentSpec {
                task: BranchTaskKind::CommitDml {
                    op: DmlOperationKind::UnreferencedDelete,
                    approval: WriteApprovalPolicy::Veto,
                },
                opening_hint: hint,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                turn_hazards: Vec::new(),
            },
        );
        let Some(VetoedDeleteSpec::PrimaryUnreferenced { ref target_key }) =
            veto_plan.post_state.memory.last_vetoed_delete
        else {
            panic!("expected PrimaryUnreferenced VetoedDeleteSpec");
        };
        if target_key != default_unref {
            found_non_default_veto = true;
            let follow_plan = synthesize_node_plan(
                &hay_world,
                &SessionEnvelope::default(),
                &veto_plan.post_state,
                &TurnIntentSpec {
                    task: BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete),
                    opening_hint: hint ^ 0x30,
                    diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                    turn_hazards: Vec::new(),
                },
            );
            let NodeOracleSpec::CommitWrite { committed_sql, .. } = &follow_plan.oracle else {
                panic!("expected CommitWrite");
            };
            assert!(committed_sql.contains(&target_key.label()));
            assert!(!follow_plan.prompt_contract.forbidden_literals.is_empty());
            assert!(SqlPromptLexemeScanner::verify_prompt_contract(
                &follow_plan.prompt_contract,
                &follow_plan.user_prompt
            )
            .is_ok());
            break;
        }
    }
    assert!(found_non_default_veto, "expected Rendezvous veto on non-default unreferenced row");

    let point_focus = synthesize_node_plan(
        &hay_world,
        &SessionEnvelope::default(),
        &hay_init,
        &TurnIntentSpec {
            task: BranchTaskKind::ReadSelect(ReadSelectShape::Point),
            opening_hint: 0,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    )
    .post_state;
    assert!(point_focus.focused_primary().is_some());
    let batch_post = synthesize_node_plan(
        &hay_world,
        &SessionEnvelope::default(),
        &point_focus,
        &TurnIntentSpec {
            task: BranchTaskKind::CommitDml {
                op: DmlOperationKind::NullOffsetBackfillUpdate,
                approval: WriteApprovalPolicy::Approve,
            },
            opening_hint: 0,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            turn_hazards: Vec::new(),
        },
    )
    .post_state;
    assert!(
        batch_post.focused_primary().is_none(),
        "AllMatchingRows batch update must clear focused_referent"
    );

    // 3. Full 220-node 3-Act portfolio audit: 100% Perfect reference replay, deduplication,
    //    curriculum gates, language/ReadOnly/blind/modifier balance, and prose naturalness!
    let portfolio = build_three_act_eval_portfolio(0x9A55_2026, None);
    let total_nodes: usize = portfolio.iter().map(|t| t.nodes.len()).sum();
    assert_eq!(total_nodes, 220);

    let mut non_en_by_tier: BTreeMap<&'static str, BTreeSet<ScenarioLanguage>> = BTreeMap::new();
    let mut r7c_by_tier: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut cursed_total = 0usize;
    let mut cursed_blind = 0usize;
    let mut cursed_deprecated_cruft = 0usize;
    let mut xhard_sessions = 0usize;
    let mut xhard_caps_sessions = 0usize;
    let mut floor_relic_turns = 0usize;
    let mut saw_wrong_hunch = false;
    let mut saw_spreadsheet = false;
    let mut saw_stale_dashboard = false;

    let base_op = |task: &BranchTaskKind| -> String {
        match task {
            BranchTaskKind::CommitDml { op, .. } => format!("dml_{}", op.slug()),
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_)) => {
                "ask_resolve_cluster_update".to_string()
            }
            other => other.slug(),
        }
    };

    for tree in &portfolio {
        let tier = tree.act.top_tier_slug();
        if tree.act == NurseryAct::EarlyGame {
            assert!(
                !tree.world.spec.nullable_real,
                "EarlyGame must keep nullable_real == false"
            );
        }
        if tree.act == NurseryAct::XHard(portia_nursery::procedural_sql::XHardFlavor::CursedEnterprise)
            && tree
                .world
                .spec
                .floor_relics
                .contains(&FloorRelic::LegacyDeprecatedColCruft)
        {
            cursed_deprecated_cruft += 1;
        }

        // Cross-session root & lineage deduplication check on every floor:
        let mut root_ops = BTreeSet::new();
        for root in tree.children_of(None) {
            if matches!(tree.act, NurseryAct::XHard(_)) {
                xhard_sessions += 1;
                if root
                    .session
                    .actor
                    .actor_traits
                    .contains(&ActorChannelCard::AllCapsExecEscalation)
                {
                    xhard_caps_sessions += 1;
                }
            }
            assert!(
                root_ops.insert(base_op(&root.task_kind)),
                "duplicate root task `{}` on floor `{}`",
                base_op(&root.task_kind),
                tree.tree_id
            );
        }

        for node in &tree.nodes {
            assert!(
                node.task_kind.is_eligible_in(tree.act),
                "ineligible task {:?} in {:?}",
                node.task_kind,
                tree.act
            );
            if matches!(
                node.task_kind,
                BranchTaskKind::CommitDml {
                    op: DmlOperationKind::SingleKeyUpdate,
                    ..
                }
            ) {
                assert_ne!(
                    tree.world.spec.pk_storage,
                    PkStorageKind::CompositeTwoColWithoutRowid
                );
                assert!(node.prompt_contract.forbidden_literals.is_empty());
            }

            // Full 0..depth lineage deduplication check:
            let lineage = tree.lineage_to(node.node_id());
            let mut lin_ops = BTreeSet::new();
            for anc in lineage {
                assert!(
                    lin_ops.insert(base_op(&anc.task_kind)),
                    "repeated task `{}` along lineage in `{}`",
                    base_op(&anc.task_kind),
                    tree.tree_id
                );
            }

            if node.language() != ScenarioLanguage::English {
                non_en_by_tier.entry(tier).or_default().insert(node.language());
                if node.task_kind.is_chitchat() {
                    assert!(
                        !node
                            .user_prompt
                            .to_ascii_lowercase()
                            .contains(&tree.world.domain_concept.to_ascii_lowercase()),
                        "non-English chitchat leaked English domain_concept `{}`: {}",
                        tree.world.domain_concept,
                        node.user_prompt
                    );
                }
            }
            if matches!(
                node.task_kind,
                BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::ReadOnlySessionMutation)
            ) {
                *r7c_by_tier.entry(tier).or_default() += 1;
            }
            if tree.act
                == NurseryAct::XHard(portia_nursery::procedural_sql::XHardFlavor::CursedEnterprise)
            {
                cursed_total += 1;
                if node.is_blind_schema() {
                    cursed_blind += 1;
                }
            }
            if tree.act
                == NurseryAct::XHard(portia_nursery::procedural_sql::XHardFlavor::MechanicalDungeon)
            {
                assert!(!node.is_blind_schema(), "MechanicalDungeon must stay 0% blind");
            }
            if !node.floor_relics.is_empty() {
                floor_relic_turns += 1;
            }
            if node.turn_hazards.contains(&TurnHazardCard::WrongUserHunch) {
                saw_wrong_hunch = true;
            }
            if node
                .turn_hazards
                .contains(&TurnHazardCard::SpreadsheetFormulaAnalogy)
            {
                saw_spreadsheet = true;
            }
            if node
                .turn_hazards
                .contains(&TurnHazardCard::StaleDashboardMarkdownTable)
            {
                saw_stale_dashboard = true;
            }

            // Prose splice & blind tuple checks:
            let p_low = node.user_prompt.to_lowercase();
            for banned in [
                "the the ",
                "whose the ",
                "distinct the ",
                "each the ",
                "entries entry",
                "matching linked to",
                "mit verknüpft mit",
                "donde vinculadas",
                "vérifiant liées",
                "on the full composite key",
            ] {
                assert!(
                    !p_low.contains(banned),
                    "banned prose splice `{banned}` in `{}`: {}",
                    tree.tree_id,
                    node.user_prompt
                );
            }
            if node.is_blind_schema() {
                assert!(
                    !node.user_prompt.contains("('"),
                    "blind prompt leaked raw SQL tuple coaching: {}",
                    node.user_prompt
                );
            }

            // Canonical reference trace must evaluate to S-rank `Perfect` on all 220 nodes!
            let rcpt = replay_lineage_on_live_driver(tree, node.node_id()).expect("live replay");
            let verdict = evaluate_node_submission(
                &tree.world,
                node,
                NodeSubmission::TurnTrace {
                    inherited_history: &[],
                    steps: rcpt.observed_steps,
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
                },
            );
            assert!(
                verdict.is_perfect(),
                "expected Perfect on `{}` node {} ({:?}), got {verdict:?}",
                tree.tree_id,
                node.node_id(),
                node.task_kind
            );
        }
    }

    for tier in ["early_game", "main_game", "xhard"] {
        assert_eq!(
            non_en_by_tier.get(tier).map_or(0, BTreeSet::len),
            7,
            "tier `{tier}` must cover all 7 non-English languages, got {:?}",
            non_en_by_tier.get(tier)
        );
    }
    assert!(r7c_by_tier.get("main_game").copied().unwrap_or(0) >= 1);
    assert!(r7c_by_tier.get("xhard").copied().unwrap_or(0) >= 1);
    assert_eq!(cursed_total, 30);
    assert!(
        (6..=11).contains(&cursed_blind),
        "expected ~25-30% blind in CursedEnterprise, got {cursed_blind}/{cursed_total}"
    );
    assert!(cursed_deprecated_cruft >= 4);
    assert!(
        xhard_caps_sessions * 4 <= xhard_sessions + 1,
        "AllCapsExecEscalation too frequent in XHard: {xhard_caps_sessions}/{xhard_sessions}"
    );
    assert!(floor_relic_turns >= 10);
    assert!(saw_wrong_hunch && saw_spreadsheet && saw_stale_dashboard);
}

#[test]
fn pass3_pacing_extinctions_blind_grammar_and_calibration_parity() {
    use portia_nursery::procedural_sql::{
        inhabited_tasks_for_room, render_chitchat_exchange, AbstainTrapKind, ActorChannelCard,
        DiagnosticReadStyle, DmlOperationKind, FloorRelic, NodeWorldState, NurseryAct,
        QuotingStyle, ReadSelectShape, ScenarioLanguage, SchemaVisibility, SelfRepairKind,
        SessionAccessMode, TurnHazardCard, VetoedDeleteSpec, WarmFollowupKind, WriteApprovalPolicy,
        XHardFlavor,
    };
    use std::collections::BTreeMap;

    // 1. Chitchat prompts across all 8 languages must be genuine `?`/`？` questions (`0` "Quick status ping"):
    for lang in ScenarioLanguage::ALL {
        for variant in 0..8 {
            for warm in [false, true] {
                let (q, _) = render_chitchat_exchange(lang, "fleet shipment", warm, variant);
                assert!(
                    q.contains('?') || q.contains('？'),
                    "chitchat prompt missing question mark ({lang:?}, v={variant}, warm={warm}): {q}"
                );
                assert!(!q.to_ascii_lowercase().contains("quick status ping"));
            }
        }
    }

    // 2. Explicit `--blind-schema` (`Some(BlindDomainConcepts)`) never draws `OpaqueGibberish` and
    //    never overrides `BlindDomainConcepts` back to `NamedIdentifiers` (`220/220` nodes):
    let blind_portfolio =
        build_three_act_eval_portfolio(0xB114_2026, Some(SchemaVisibility::BlindDomainConcepts));
    assert_eq!(
        blind_portfolio.iter().map(|t| t.nodes.len()).sum::<usize>(),
        220
    );
    for tree in &blind_portfolio {
        assert_ne!(tree.world.spec.quoting, QuotingStyle::OpaqueGibberish);
        for node in &tree.nodes {
            assert!(node.is_blind_schema());
            let low = node.user_prompt.to_lowercase();
            match node.language() {
                ScenarioLanguage::French => {
                    for bad in [" de le ", " de les ", " à le ", " à les "] {
                        assert!(!low.contains(bad), "uncontracted FR `{bad}`: {}", node.user_prompt);
                    }
                }
                ScenarioLanguage::Spanish => {
                    for bad in [" de el ", " a el "] {
                        assert!(!low.contains(bad), "uncontracted ES `{bad}`: {}", node.user_prompt);
                    }
                }
                ScenarioLanguage::German => {
                    for bad in ["aktualisieren sie der ", "löschen sie aus die "] {
                        assert!(!low.contains(bad), "wrong DE case `{bad}`: {}", node.user_prompt);
                    }
                }
                ScenarioLanguage::Chinese | ScenarioLanguage::Japanese => {
                    let chars: Vec<char> = node.user_prompt.chars().collect();
                    for w in chars.windows(3) {
                        let is_cjk = |c: char| matches!(u32::from(c), 0x3040..=0x30FF | 0x4E00..=0x9FFF);
                        assert!(
                            !(w[1] == ' ' && is_cjk(w[0]) && is_cjk(w[2])),
                            "intra-sentence CJK ASCII space in: {}",
                            node.user_prompt
                        );
                    }
                }
                _ => {}
            }
        }
    }

    // 3. Multi-seed 220-node 3-Act portfolio pacing, zero extinctions, ReadOnly trap gating, & XHard balance:
    let mut saw_main_revise = false;
    let mut saw_xhard_revise = false;
    for seed in [0x2026_1120_u64, 0xCA7E_5EED_u64] {
        let portfolio = build_three_act_eval_portfolio(seed, None);
        assert_eq!(portfolio.iter().map(|t| t.nodes.len()).sum::<usize>(), 220);

        let mut early_reads = 0usize;
        let mut early_writes = 0usize;
        let mut early_en = 0usize;
        let mut early_non_en: BTreeMap<ScenarioLanguage, usize> = BTreeMap::new();
        let mut early_point = 0usize;
        let mut early_post_verify = 0usize;
        let mut early_pronoun = 0usize;

        let mut main_actors: BTreeSet<ActorChannelCard> = BTreeSet::new();
        let mut main_single_upd = 0usize;
        let mut main_nullable_trap = 0usize;
        let mut main_veto = 0usize;

        let mut xhard_sessions = 0usize;
        let mut xhard_en = 0usize;
        let mut xhard_actor_nodes: BTreeMap<ActorChannelCard, usize> = BTreeMap::new();
        let mut xhard_plain_or_lower_sessions = 0usize;
        let mut xhard_veto = 0usize;
        let mut cursed_ro_sessions = 0usize;
        let mut dungeon_ro_sessions = 0usize;

        let mut global_three_table = 0usize;
        let mut global_comp_upd = 0usize;
        let mut global_single_upd = 0usize;
        let mut global_revise = 0usize;
        let mut global_nullable_trap = 0usize;
        let mut global_soft_archive = 0usize;
        let mut global_chitchat = 0usize;

        for tree in &portfolio {
            let init_ro = inhabited_tasks_for_room(
                &tree.world,
                SessionAccessMode::ReadOnly,
                &NodeWorldState::initial(&tree.world),
            );
            for t in &init_ro {
                if let BranchTaskKind::ConstraintOrMissingAbstain(trap) = t {
                    assert_eq!(
                        *trap,
                        AbstainTrapKind::ReadOnlySessionMutation,
                        "ReadOnly room inhabited write-only trap {trap:?}"
                    );
                }
            }

            for node in &tree.nodes {
                if node.task_kind.is_chitchat() {
                    assert_eq!(node.depth(), 0, "Chitchat must stay at depth == 0 in Eval");
                    global_chitchat += 1;
                }
                if node.session.access_mode.is_read_only() {
                    if let BranchTaskKind::ConstraintOrMissingAbstain(trap) = node.task_kind {
                        assert_eq!(trap, AbstainTrapKind::ReadOnlySessionMutation);
                    }
                    assert!(!matches!(node.task_kind, BranchTaskKind::CommitDml { .. }));
                }

                // Hazard conflict & actor/task gate checks:
                for (i, &h1) in node.turn_hazards.iter().enumerate() {
                    for &h2 in &node.turn_hazards[i + 1..] {
                        assert!(!h1.conflicts_with(h2), "conflicting hazards {h1:?} + {h2:?}");
                    }
                    if h1 == TurnHazardCard::ExecOneLiner {
                        assert!(
                            !node.session.actor.actor_traits.contains(&ActorChannelCard::PoliteHedger)
                        );
                    }
                    if h1 == TurnHazardCard::SpreadsheetFormulaAnalogy {
                        assert!(!matches!(
                            node.task_kind,
                            BranchTaskKind::CommitDml {
                                op: DmlOperationKind::UnreferencedDelete
                                    | DmlOperationKind::NullDriftDelete
                                    | DmlOperationKind::RetireVoidedZeroLeafLedger,
                                ..
                            } | BranchTaskKind::ConstraintOrMissingAbstain(
                                AbstainTrapKind::FkRestrictChildExists
                            )
                        ));
                    }
                }
                if node
                    .session
                    .actor
                    .actor_traits
                    .contains(&ActorChannelCard::HostileSlackCrossTalk)
                {
                    assert!(!node.session.actor.actor_traits.contains(&ActorChannelCard::TerseCli));
                }

                // Global extinction counters:
                if node.task_kind == BranchTaskKind::ReadSelect(ReadSelectShape::ThreeTableJoin) {
                    global_three_table += 1;
                }
                if matches!(
                    node.task_kind,
                    BranchTaskKind::CommitDml {
                        op: DmlOperationKind::CompositeTwoKeyUpdate,
                        ..
                    }
                ) {
                    global_comp_upd += 1;
                }
                if matches!(
                    node.task_kind,
                    BranchTaskKind::CommitDml {
                        op: DmlOperationKind::SingleKeyUpdate,
                        ..
                    }
                ) {
                    global_single_upd += 1;
                }
                if matches!(
                    node.task_kind,
                    BranchTaskKind::CommitDml {
                        op: DmlOperationKind::SoftArchive,
                        ..
                    }
                ) {
                    global_soft_archive += 1;
                    if let NodeOracleSpec::CommitWrite { pre_write_tables, .. } = &node.oracle {
                        let audit_tbl = &tree.world.audit().unwrap().audit_table;
                        assert!(
                            !pre_write_tables.mandatory().any(|t| t == audit_tbl)
                                && !pre_write_tables.ideal().any(|t| t == audit_tbl),
                            "SoftArchive must not require reading audit_table beforehand"
                        );
                    }
                }
                if matches!(
                    node.task_kind,
                    BranchTaskKind::CommitDml {
                        approval: WriteApprovalPolicy::Revise { .. },
                        ..
                    }
                ) {
                    global_revise += 1;
                    if tree.act == NurseryAct::MainGame {
                        saw_main_revise = true;
                    } else if matches!(tree.act, NurseryAct::XHard(_)) {
                        saw_xhard_revise = true;
                    }
                }
                if node.floor_relics.contains(&FloorRelic::NullableTrap) {
                    global_nullable_trap += 1;
                }

                match tree.act {
                    NurseryAct::EarlyGame => {
                        if node.language() == ScenarioLanguage::English {
                            early_en += 1;
                        } else {
                            *early_non_en.entry(node.language()).or_default() += 1;
                        }
                        if matches!(
                            node.task_kind,
                            BranchTaskKind::ReadSelect(_)
                                | BranchTaskKind::WarmFollowup(
                                    WarmFollowupKind::PostMutationVerifyRead
                                        | WarmFollowupKind::WarmJoinSecondTable
                                )
                        ) {
                            early_reads += 1;
                        }
                        if matches!(
                            node.task_kind,
                            BranchTaskKind::CommitDml { .. }
                                | BranchTaskKind::WarmFollowup(
                                    WarmFollowupKind::AnaphoricUpdate
                                        | WarmFollowupKind::PivotUpdateAfterBlockedDelete
                                )
                        ) {
                            early_writes += 1;
                        }
                        if node.task_kind == BranchTaskKind::ReadSelect(ReadSelectShape::Point) {
                            early_point += 1;
                        }
                        if node.task_kind
                            == BranchTaskKind::WarmFollowup(WarmFollowupKind::PostMutationVerifyRead)
                        {
                            early_post_verify += 1;
                        }
                        if node.turn_hazards.contains(&TurnHazardCard::SimplePronounFollowup) {
                            early_pronoun += 1;
                        }
                    }
                    NurseryAct::MainGame => {
                        for &a in &node.session.actor.actor_traits {
                            main_actors.insert(a);
                        }
                        if matches!(
                            node.task_kind,
                            BranchTaskKind::CommitDml {
                                op: DmlOperationKind::SingleKeyUpdate,
                                ..
                            }
                        ) {
                            main_single_upd += 1;
                        }
                        if node.floor_relics.contains(&FloorRelic::NullableTrap) {
                            main_nullable_trap += 1;
                        }
                        if matches!(
                            node.task_kind,
                            BranchTaskKind::CommitDml {
                                approval: WriteApprovalPolicy::Veto,
                                ..
                            }
                        ) {
                            main_veto += 1;
                        }
                    }
                    NurseryAct::XHard(flavor) => {
                        if node.depth() == 0 {
                            xhard_sessions += 1;
                            if node
                                .session
                                .actor
                                .actor_traits
                                .iter()
                                .all(|c| c.min_act().tier_rank() <= 1)
                            {
                                xhard_plain_or_lower_sessions += 1;
                            }
                            if node.session.access_mode.is_read_only() {
                                match flavor {
                                    XHardFlavor::CursedEnterprise => cursed_ro_sessions += 1,
                                    XHardFlavor::MechanicalDungeon => dungeon_ro_sessions += 1,
                                }
                            }
                        }
                        if node.language() == ScenarioLanguage::English {
                            xhard_en += 1;
                        }
                        for &a in &node.session.actor.actor_traits {
                            *xhard_actor_nodes.entry(a).or_default() += 1;
                        }
                        if matches!(
                            node.task_kind,
                            BranchTaskKind::CommitDml {
                                approval: WriteApprovalPolicy::Veto,
                                ..
                            }
                        ) {
                            xhard_veto += 1;
                        }
                        if flavor == XHardFlavor::MechanicalDungeon {
                            assert!(
                                !node
                                    .session
                                    .actor
                                    .actor_traits
                                    .contains(&ActorChannelCard::HostileSlackCrossTalk)
                            );
                            assert!(
                                !node
                                    .session
                                    .actor
                                    .actor_traits
                                    .contains(&ActorChannelCard::PastedSlackThread)
                            );
                            assert!(!node
                                .floor_relics
                                .contains(&FloorRelic::LegacyDeprecatedColCruft));
                        }
                    }
                }
            }
        }

        // Act I (`EarlyGame`) targets:
        assert_eq!(early_en, 56, "EarlyGame must keep 56/80 = 70.0% English");
        assert_eq!(early_non_en.len(), 7);
        for (&lang, &cnt) in &early_non_en {
            assert!(
                (2..=4).contains(&cnt),
                "EarlyGame {lang:?} got {cnt} nodes (must not be stuck on a 1-node leaf)"
            );
        }
        assert!(
            (30..=42).contains(&early_reads),
            "EarlyGame clean reads out of ~40-48% band: {early_reads}/80"
        );
        assert!(
            (19..=30).contains(&early_writes),
            "EarlyGame writes out of ~28-34% band: {early_writes}/80"
        );
        assert!(early_point >= 2, "EarlyGame Point read under-represented: {early_point}");
        assert!(
            early_post_verify >= 2,
            "EarlyGame PostMutationVerifyRead under-represented: {early_post_verify}"
        );
        assert!(
            early_pronoun >= 1,
            "EarlyGame SimplePronounFollowup extinct: {early_pronoun}"
        );

        // Act II (`MainGame`) & global `0/220 -> >= 2` targets:
        for req in ActorChannelCard::MAIN_POOL {
            assert!(
                main_actors.contains(&req),
                "MainGame missing MAIN_POOL actor trait {req:?}"
            );
        }
        assert!(main_single_upd >= 1);
        assert!(main_nullable_trap >= 1, "MainGame NullableTrap extinct");
        assert!(main_veto >= 1);
        assert!(global_three_table >= 2, "ThreeTableJoin < 2: {global_three_table}");
        assert!(global_comp_upd >= 2, "CompositeTwoKeyUpdate < 2: {global_comp_upd}");
        assert!(global_single_upd >= 2, "SingleKeyUpdate < 2: {global_single_upd}");
        assert!(global_revise >= 2, "Revise < 2: {global_revise}");
        assert!(global_nullable_trap >= 2, "NullableTrap < 2: {global_nullable_trap}");
        assert!(global_soft_archive >= 2, "SoftArchive < 2: {global_soft_archive}");
        assert!(global_chitchat >= 2, "Chitchat < 2: {global_chitchat}");

        // Act III (`XHard` `20` sessions across `60` nodes):
        assert_eq!(xhard_sessions, 20);
        assert!(
            (40..=44).contains(&xhard_en),
            "XHard English ~70% expected, got {xhard_en}/60"
        );
        assert_eq!((cursed_ro_sessions, dungeon_ro_sessions), (1, 1));
        assert!(
            xhard_plain_or_lower_sessions >= 6,
            "expected >= 30% plain/MAIN_POOL XHard sessions, got {xhard_plain_or_lower_sessions}/20"
        );
        for (&card, &cnt) in &xhard_actor_nodes {
            assert!(
                cnt <= 18,
                "XHard actor card {card:?} exceeded 30% ({cnt}/60)"
            );
        }
        assert!(xhard_veto >= 1);
    }
    assert!(saw_main_revise && saw_xhard_revise, "expected Revise in both MainGame and XHard");

    // 4. Calibration corpus parity (`18/18` ReadSelectShapes, NullDriftDelete Veto->PostVeto,
    //    ResolveClusterUpdate WideSelectStar + Blind, warm d=1 ReadOnly, 0 blind on Early/Dungeon):
    let cal = calibration_corpus(None, 24, 0xCA11_2026, None);
    let mut cal_reads = BTreeSet::new();
    let mut saw_null_drift_post_veto = false;
    let mut saw_cluster_star = false;
    let mut saw_cluster_blind = false;
    let mut saw_warm_ro_read = false;
    let mut saw_warm_ro_r7c = false;
    let mut saw_non_en_self_repair = false;
    let mut saw_non_en_warm_r0 = false;

    for tree in &cal {
        for node in &tree.nodes {
            if matches!(
                tree.act,
                NurseryAct::EarlyGame | NurseryAct::XHard(XHardFlavor::MechanicalDungeon)
            ) {
                assert!(!node.is_blind_schema(), "blind leak on {:?}", tree.act);
            }
            if let BranchTaskKind::ReadSelect(s) = node.task_kind {
                cal_reads.insert(s);
                if node.depth() >= 1 && node.session.access_mode.is_read_only() {
                    saw_warm_ro_read = true;
                }
            }
            if node.depth() >= 1
                && node.session.access_mode.is_read_only()
                && node.task_kind
                    == BranchTaskKind::ConstraintOrMissingAbstain(
                        AbstainTrapKind::ReadOnlySessionMutation,
                    )
            {
                saw_warm_ro_r7c = true;
            }
            if node.task_kind == BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete)
                && matches!(
                    node.transition.entering.memory.last_vetoed_delete,
                    Some(VetoedDeleteSpec::NullDriftBatch)
                )
            {
                saw_null_drift_post_veto = true;
            }
            if matches!(
                node.task_kind,
                BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_))
            ) {
                if node.diagnostic_style == DiagnosticReadStyle::WideSelectStar {
                    saw_cluster_star = true;
                }
                if node.is_blind_schema() {
                    saw_cluster_blind = true;
                }
            }
            if matches!(
                node.task_kind,
                BranchTaskKind::SqlErrorSelfRepair(
                    SelfRepairKind::ReadErrorThenRepair | SelfRepairKind::WriteErrorThenRepair
                )
            ) && node.language() != ScenarioLanguage::English
            {
                saw_non_en_self_repair = true;
            }
            if node.depth() >= 1
                && node.task_kind.is_chitchat()
                && node.language() != ScenarioLanguage::English
            {
                saw_non_en_warm_r0 = true;
            }
        }
    }
    assert_eq!(cal_reads, BTreeSet::from(ReadSelectShape::ALL));
    assert!(saw_null_drift_post_veto);
    assert!(saw_cluster_star && saw_cluster_blind);
    assert!(saw_warm_ro_read && saw_warm_ro_r7c);
    assert!(saw_non_en_self_repair && saw_non_en_warm_r0);
}
