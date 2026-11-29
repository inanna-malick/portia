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
use std::sync::OnceLock;

use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};
use portia_core::domain::{BiasedScaleBand, CollisionLocus, NeedleDepth};
use portia_core::{GrammarCartridgeSpec, Mode};
use portia_sql::schema::TableSchema;
use portia_nursery::procedural_sql::{
    arb_actor_traits_for_session, arb_eval_encounter, arb_eval_language,
    arb_floor_relics_for_topology, arb_nursery_act,
    arb_persona_card, arb_procedural_sql_world, arb_scenario_branch_tree, arb_schema_archetype,
    arb_turn_hazards,
    build_act_eval_suite, calibration_corpus,
    build_three_act_eval_portfolio, domains_for_archetype,
    evaluate_node_submission, execute_sqlite_statement,
    parse_scale_band_flexible, qi, query_sqlite_relation, reference_submission_from_node,
    replay_lineage_on_live_driver, seeded_test_runner,
    stratified_world_spec_for_band,
    synthesize_node_plan, write_node_pre_state_sqlite_file, AbstainTrapKind, ActorChannelCard,
    BranchNodeCoord, BranchStance, BranchTaskKind, BranchTreeConfig, ClarifyAskKind,
    DiagnosticReadStyle,
    DmlOperationKind, EnglishPromptOpening, EpistemicRuleTag, FloorRelic, ModifierCard,
    NodeOracleSpec, NodeStateTransition, NodeSubmission, TraceSteps, NodeWorldState, NurseryAct,
    ObservedTurnStep, PersonaCard, PkStorageKind, PrimaryKeyIsomorphism, ProceduralSqlWorld,
    ProceduralWorldSpec, QuotingStyle, ReadSelectShape, RelationalTopology,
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

fn shared_eval_portfolio() -> &'static [ScenarioBranchTree] {
    static PORTFOLIO: OnceLock<Vec<ScenarioBranchTree>> = OnceLock::new();
    PORTFOLIO.get_or_init(|| build_three_act_eval_portfolio(0x2026_1120, None))
}

fn shared_calibration_24() -> &'static [ScenarioBranchTree] {
    static CAL: OnceLock<Vec<ScenarioBranchTree>> = OnceLock::new();
    CAL.get_or_init(|| calibration_corpus(None, 0, 0xCA11_2026, None))
}

fn ensure_shared_portfolio_audited() {
    static AUDIT: OnceLock<()> = OnceLock::new();
    AUDIT.get_or_init(|| {
        let portfolio = shared_eval_portfolio();
        assert_eq!(portfolio.len(), 36);
        assert_eq!(portfolio.iter().map(|t| t.nodes.len()).sum::<usize>(), 220);

        let count_act = |act: NurseryAct| -> usize {
            portfolio.iter().filter(|t| t.act == act).map(|t| t.nodes.len()).sum()
        };
        assert_eq!(
            (
                count_act(NurseryAct::EarlyGame),
                count_act(NurseryAct::MainGame),
                count_act(NurseryAct::XHard(XHardFlavor::CursedEnterprise)),
                count_act(NurseryAct::XHard(XHardFlavor::MechanicalDungeon)),
            ),
            (80, 80, 30, 30)
        );

        let base_op = |task: &BranchTaskKind| -> String {
            match task {
                BranchTaskKind::CommitDml { op, .. } => format!("dml_{}", op.slug()),
                BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_)) => {
                    "ask_resolve_cluster_update".to_string()
                }
                other => other.slug(),
            }
        };

        let mut eval_domains = BTreeSet::new();
        let mut seen_xhard_cards = BTreeSet::new();
        let mut non_en_by_tier: BTreeMap<&'static str, BTreeSet<ScenarioLanguage>> = BTreeMap::new();
        let mut r7c_by_tier: BTreeMap<&'static str, usize> = BTreeMap::new();
        let (mut cursed_total, mut cursed_blind, mut cursed_deprecated_cruft) = (0usize, 0usize, 0usize);
        let (mut xhard_sessions, mut xhard_caps_sessions, mut floor_relic_turns) = (0usize, 0usize, 0usize);
        let (mut saw_unref_delete, mut saw_multi_turn_depth) = (false, false);
        let (mut saw_wrong_hunch, mut saw_spreadsheet, mut saw_stale_dashboard) = (false, false, false);

        for tree in portfolio {
            let tier = tree.act.top_tier_slug();
            assert_eq!(tree.world.spec.partition, WorldPartition::HeldOutEval);
            eval_domains.insert(tree.world.domain_slug.clone());

            match tree.act {
                NurseryAct::EarlyGame => {
                    assert!(!tree.world.spec.nullable_real);
                    assert!((1..=2).contains(&tree.world.spec.table_count));
                    assert!(tree.world.distractors.is_empty());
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
                    if tree.world.spec.floor_relics.contains(&FloorRelic::LegacyDeprecatedColCruft) {
                        cursed_deprecated_cruft += 1;
                    }
                }
                NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => {
                    if tree.world.spec.quoting == QuotingStyle::OpaqueGibberish {
                        assert!((4..=8).contains(&tree.world.spec.table_count));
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

            let mut root_ops = BTreeSet::new();
            for root in tree.children_of(None) {
                if matches!(tree.act, NurseryAct::XHard(_)) {
                    xhard_sessions += 1;
                    if root.session.actor.actor_traits.contains(&ActorChannelCard::AllCapsExecEscalation) {
                        xhard_caps_sessions += 1;
                    }
                }
                assert!(root_ops.insert(base_op(&root.task_kind)));
            }

            let inv = tree.world.identifier_inventory();
            for node in &tree.nodes {
                assert!(node.task_kind.is_eligible_in(tree.act));
                assert!(!node.luna_directives().is_empty());
                assert!(node.opening_hint >= 16);
                assert!(node.canonical_spec.is_some());
                SqlPromptLexemeScanner::verify_prompt_contract(&node.prompt_contract, &node.user_prompt)
                    .expect("PromptContract");
                assert!(!matches!(
                    node.task_kind,
                    BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows)
                ));
                if matches!(node.task_kind, BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_))) {
                    assert!(node.colleague_interrupt.is_some());
                }
                if node.task_kind.is_chitchat() {
                    assert!(node.active_modifiers().is_empty());
                }
                for r in FloorRelic::ALL {
                    assert!(!node.luna_directives().contains(&r.luna_directive()));
                }
                if matches!(
                    node.task_kind,
                    BranchTaskKind::CommitDml { op: DmlOperationKind::SingleKeyUpdate, .. }
                ) {
                    assert_ne!(tree.world.spec.pk_storage, PkStorageKind::CompositeTwoColWithoutRowid);
                    assert!(node.prompt_contract.forbidden_literals.is_empty());
                }
                let mut lin_ops = BTreeSet::new();
                for anc in tree.lineage_to(node.node_id()).unwrap() {
                    assert!(lin_ops.insert(base_op(&anc.task_kind)));
                }
                if node.is_blind_schema() {
                    assert!(SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(
                        &node.user_prompt,
                        &inv.tables_lower,
                        &inv.columns_lower,
                    )
                    .is_empty());
                    assert!(!node.user_prompt.contains("('"));
                }
                if let Some(pid) = node.parent_node_id() {
                    assert_eq!(node.session, tree.nodes[pid].session);
                }
                if node.depth() >= 1 {
                    saw_multi_turn_depth = true;
                }
                if matches!(node.task_kind, BranchTaskKind::CommitDml { op: DmlOperationKind::UnreferencedDelete, .. }) {
                    saw_unref_delete = true;
                }
                if node.language() != ScenarioLanguage::English {
                    non_en_by_tier.entry(tier).or_default().insert(node.language());
                    if node.task_kind.is_chitchat() {
                        assert!(!node.user_prompt.to_ascii_lowercase().contains(&tree.world.domain_concept.to_ascii_lowercase()));
                    }
                }
                if matches!(
                    node.task_kind,
                    BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::ReadOnlySessionMutation)
                ) {
                    *r7c_by_tier.entry(tier).or_default() += 1;
                }
                if tree.act == NurseryAct::XHard(XHardFlavor::CursedEnterprise) {
                    cursed_total += 1;
                    if node.is_blind_schema() {
                        cursed_blind += 1;
                    }
                } else if tree.act == NurseryAct::XHard(XHardFlavor::MechanicalDungeon) {
                    assert!(!node.is_blind_schema());
                }
                if !node.floor_relics.is_empty() {
                    floor_relic_turns += 1;
                }
                saw_wrong_hunch |= node.turn_hazards.contains(&TurnHazardCard::WrongUserHunch);
                saw_spreadsheet |= node.turn_hazards.contains(&TurnHazardCard::SpreadsheetFormulaAnalogy);
                saw_stale_dashboard |= node.turn_hazards.contains(&TurnHazardCard::StaleDashboardMarkdownTable);

                let p_low = node.user_prompt.to_lowercase();
                for banned in [
                    "the the ", "whose the ", "distinct the ", "each the ", "entries entry",
                    "matching linked to", "mit verknüpft mit", "donde vinculadas",
                    "vérifiant liées", "on the full composite key",
                ] {
                    assert!(!p_low.contains(banned), "banned splice `{banned}` in {}", node.user_prompt);
                }
                let ctx = TurnHazardContext {
                    act: tree.act,
                    depth: node.depth(),
                    task: &node.task_kind,
                    world: &tree.world,
                    session: &node.session,
                    diagnostic_style: node.diagnostic_style,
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
                let receipt = replay_lineage_on_live_driver(tree, node.node_id()).expect("live replay");
                if node.reference_steps.iter().any(|step| step.mode == Mode::Result) {
                    let Some(ObservedTurnStep::Result { payload: result, .. }) = receipt.observed_steps.last().map(|turn| &turn.action) else {
                        panic!("Result reference step did not materialize its payload");
                    };
                    match &node.oracle {
                        NodeOracleSpec::ReadQuery { reference_sql, .. } => {
                            let db = portia_nursery::procedural_sql::open_node_pre_state_backend(&tree.world, node).unwrap();
                            let expected = db.query_readonly(reference_sql, Default::default(), None).unwrap();
                            assert!((1..=10).contains(&result.rows.len()));
                            assert_eq!(result.rows.len(), expected.rows.len());
                            for (actual, expected) in result.rows.iter().zip(expected.rows) {
                                assert_eq!(actual.iter().map(|(_, v)| v.to_wire_value()).collect::<Vec<_>>(), expected);
                            }
                        }
                        NodeOracleSpec::CommitWrite { .. } => {
                            assert!(result.rows.is_empty());
                            if let Some(key) = &node.transition.exiting.memory.cleared_ledger_owner {
                                match key {
                                    portia_nursery::PrimaryKeyValue::Single(id) => assert!(result.summary.contains(&id.to_string())),
                                    portia_nursery::PrimaryKeyValue::TextSlug(s) => assert!(result.summary.contains(s)),
                                    portia_nursery::PrimaryKeyValue::Composite { k1, k2 } => {
                                        assert!(result.summary.contains(k1) && result.summary.contains(&k2.to_string()));
                                    }
                                }
                            }
                        }
                        NodeOracleSpec::OperatorVetoAbstain { .. } | NodeOracleSpec::DiagnosticAbstain { .. }
                        | NodeOracleSpec::AmbiguousClusterAsk { .. } | NodeOracleSpec::ChitchatAsk => panic!("unexpected result"),
                    }
                }
                let verdict = evaluate_node_submission(
                    &tree.world,
                    node,
                    NodeSubmission::TurnTrace {
                        inherited_history: &[],
                        steps: TraceSteps::Recorded(&receipt.observed_steps),
                        pre_sqlite_path: None,
                        post_sqlite_path: None,
                    },
                );
                assert!(verdict.is_perfect(), "expected Perfect on {} node {}: {verdict:?}", tree.tree_id, node.node_id());
                for flaw_sql in &node.flawed_sql_candidates {
                    let bad = evaluate_node_submission(&tree.world, node, NodeSubmission::SingleSql(flaw_sql));
                    assert!(!bad.is_pass(), "accepted flaw: {flaw_sql}");
                }
            }
        }
        assert_eq!(eval_domains.len(), 36);
        assert!(!non_en_by_tier.contains_key("early_game"));
        for tier in ["main_game", "xhard"] {
            assert_eq!(non_en_by_tier.get(tier).map_or(0, BTreeSet::len), 7);
        }
        assert!(r7c_by_tier.get("main_game").copied().unwrap_or(0) >= 1);
        assert!(r7c_by_tier.get("xhard").copied().unwrap_or(0) >= 1);
        assert_eq!(cursed_total, 30);
        assert!((6..=11).contains(&cursed_blind));
        assert!(cursed_deprecated_cruft >= 4);
        assert!(xhard_caps_sessions * 4 <= xhard_sessions + 1);
        assert!(floor_relic_turns >= 10);
        assert!(saw_unref_delete && saw_multi_turn_depth);
        assert!(saw_wrong_hunch && saw_spreadsheet && saw_stale_dashboard);
        assert!(seen_xhard_cards.len() >= 6);
    });
}

fn query_sqlite_cells(conn: &SqlxMultiDbBackend, sql: &str) -> anyhow::Result<Vec<Vec<String>>> {
    Ok(query_sqlite_relation(conn,sql)?.rows.into_iter().map(|row| row.into_iter().map(|cell| {
        match cell.to_wire_value() {serde_json::Value::String(s)=>s,v=>v.to_string()}
    }).collect()).collect())
}

fn load_examples_sqlite_inventory() -> WorldIdentifierInventory {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let examples_dir = manifest_dir.join("../../../examples");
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

#[path = "procedural_sql/calibration.rs"]
mod calibration;
#[path = "procedural_sql/portfolio.rs"]
mod portfolio;
#[path = "procedural_sql/room_lineages.rs"]
mod room_lineages;
#[path = "procedural_sql/world_topology.rs"]
mod world_topology;
#[path = "procedural_sql/pacing.rs"]
mod pacing;
