//! End-to-end `H = 0` verification and `proptest` suite for `portia_nursery::procedural_sql`:
//! 1. Strict `{}` empty identifier & slug intersection across `CalibrationTrain`, `HeldOutEval`,
//!    and all `examples/*.sqlite` fixtures.
//! 2. Graded SQLite lineage replay across all 216 scored operational rooms.
//! 3. Independently sampled development rooms, paired IPC, and bounded calibration trees.

use portia_nursery::procedural_sql::PrimaryEntityId;
use portia_nursery::InteractionChannel;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::OnceLock;

use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};
use portia_core::domain::{BiasedScaleBand, CollisionLocus, NeedleDepth};
use portia_core::{GrammarCartridgeSpec, Mode};
use portia_nursery::procedural_sql::{
    arb_procedural_sql_world, arb_scenario_branch_tree, build_act_eval_suite,
    build_three_act_eval_portfolio, domains_for_archetype, evaluate_node_submission,
    execute_sqlite_statement, parse_scale_band_flexible, qi, query_sqlite_relation,
    replay_lineage_on_live_driver, stratified_world_spec_for_band, BranchNodeCoord, BranchTaskKind,
    DmlOperationKind, NodeSubmission, NurseryAct, ObservedTurnStep, PkStorageKind,
    PrimaryKeyIsomorphism, ProceduralSqlWorld, ProceduralWorldSpec, QuotingStyle, ReadSelectShape,
    RelationalTopology, RogueliteStressVector, ScenarioBranchTree, ScenarioLanguage,
    SchemaArchetype, TraceSteps, WorldIdentifierInventory, WorldPartition, WriteApprovalPolicy,
    XHardFlavor, EVAL_DOMAIN_COUNT, TRAIN_DOMAIN_COUNT,
};
use portia_nursery::roguelite_lattice::char_hamming_distance;
use portia_sql::grammar_trie::compile_sqlite_lark_grammar_for_schemas;
use portia_sql::relational_ast::RelationalSchemaGraph;
use portia_sql::schema::TableSchema;
use portia_sql::SqlxMultiDbBackend;
use proptest::prelude::*;

fn shared_eval_portfolio() -> &'static [ScenarioBranchTree] {
    static PORTFOLIO: OnceLock<Vec<ScenarioBranchTree>> = OnceLock::new();
    PORTFOLIO.get_or_init(|| build_three_act_eval_portfolio(0x2026_1120, None))
}

fn ensure_shared_portfolio_audited() {
    use portia_nursery::procedural_sql::{ArcTemplate, OperationalWorldPurpose, StoryBeat};
    static AUDIT: OnceLock<()> = OnceLock::new();
    AUDIT.get_or_init(|| {
        let trees = shared_eval_portfolio();
        assert_eq!(trees.len(), 72);
        let mut families = BTreeMap::new();
        let mut acts = BTreeMap::new();
        let mut seeds = BTreeSet::new();
        for tree in trees {
            let physical = tree.world.operational().expect("scored world is physical");
            assert_eq!(physical.purpose, OperationalWorldPurpose::Standard);
            assert!(seeds.insert(physical.seed));
            assert_eq!(tree.nodes.len(), 3);
            tree.validate_topology().unwrap();
            *families.entry(physical.state.projection.arc()).or_insert(0) += 1;
            *acts.entry(tree.act.slug()).or_insert(0) += tree.nodes.len();
            for (depth, (node, beat)) in tree.nodes.iter().zip(StoryBeat::ALL).enumerate() {
                let turn = node.scenario.as_ref().unwrap();
                assert_eq!(turn.arc, physical.state.projection.arc());
                assert_eq!(turn.beat, beat);
                assert_eq!(node.parent_node_id(), depth.checked_sub(1));
                assert!(!node.reference_steps.is_empty());
                assert!(!turn.mutants.is_empty());
                let receipt = replay_lineage_on_live_driver(tree, node.node_id())
                    .unwrap_or_else(|e| panic!("{} {beat:?}: {e:#}", tree.tree_id));
                let grade = evaluate_node_submission(
                    &tree.world,
                    node,
                    NodeSubmission::TurnTrace {
                        steps: TraceSteps::Recorded(&receipt.observed_steps),
                        inherited_history: &receipt.inherited_history,
                        pre_sqlite_path: None,
                        post_sqlite_path: None,
                    },
                );
                assert!(grade.is_pass(), "{} {beat:?}: {grade:?}", tree.tree_id);
            }
        }
        assert_eq!(
            families,
            ArcTemplate::REPORTED
                .into_iter()
                .map(|family| (family, 12))
                .collect()
        );
        assert_eq!(acts.values().sum::<usize>(), 216);
        let dev = portia_nursery::procedural_sql::build_development_eval_portfolio_for_channel(
            InteractionChannel::HumanColleague,
            0x2026_1120,
        );
        assert_eq!(dev.iter().map(|tree| tree.nodes.len()).sum::<usize>(), 12);
        for tree in dev {
            let physical = tree.world.operational().unwrap();
            assert_eq!(physical.purpose, OperationalWorldPurpose::Development);
            assert!(seeds.insert(physical.seed));
        }
    });
}

fn query_sqlite_cells(conn: &SqlxMultiDbBackend, sql: &str) -> anyhow::Result<Vec<Vec<String>>> {
    Ok(query_sqlite_relation(conn, sql)?
        .rows
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|cell| match cell.to_wire_value() {
                    serde_json::Value::String(s) => s,
                    v => v.to_string(),
                })
                .collect()
        })
        .collect())
}

fn load_examples_sqlite_inventory() -> WorldIdentifierInventory {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let examples_dir = manifest_dir.join("../../../examples");
    let sqlite_files = std::fs::read_dir(&examples_dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "sqlite"))
        .count();
    assert!(sqlite_files >= 6, "expected six or more SQLite examples");
    let inv = WorldIdentifierInventory::from_sqlite_directory(&examples_dir)
        .expect("materialized example inventory");
    assert!(
        inv.all_identifiers_lower().len() >= 250,
        "expected rich identifier inventory from examples/*.sqlite"
    );
    inv
}

#[path = "procedural_sql/calibration.rs"]
mod calibration;
#[path = "procedural_sql/pacing.rs"]
mod pacing;
#[path = "procedural_sql/portfolio.rs"]
mod portfolio;
#[path = "procedural_sql/room_lineages.rs"]
mod room_lineages;
#[path = "procedural_sql/world_topology.rs"]
mod world_topology;
