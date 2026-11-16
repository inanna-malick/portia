//! Unified procedural SQL world, partitioned lexicon (`CalibrationTrain` $\perp$ `HeldOutEval`),
//! `RogueliteStressVector` + `IdentifierSwarm` + `OpaqueGibberish` + `BiasedScaleBand` axes,
//! counterfactual + $O(b^d)$ branching scenario-tree generator, and shadow-SQLite reference
//! oracle (`portia_nursery::procedural_sql`).

pub mod lexicon;
pub mod oracle;
pub mod prompts;
pub mod schema;
pub mod task_sql;
pub mod tasks;
pub mod tree;

use proptest::prelude::*;

pub use crate::nursery_scenario::{parse_scale_band_flexible, ScenarioLanguage, WorldPartition};
pub use crate::roguelite_lattice::{
    find_exact_wipeout_cliff, generate_identifier_swarm, roguelite_stress_vector_strategy,
    shrink_stress_vector_to_irreducible_cliff, IdentifierSwarm, PrimaryKeyIsomorphism,
    RogueliteDimension, RogueliteStressVector,
};
pub use lexicon::{
    domain_pack, mix64, opaque_gibberish_ident, quoted_column_pack, DomainLexiconPack,
    QuotedColumnPack, WorldIdentifierInventory, DOMAIN_COUNT_PER_PARTITION,
};
pub use oracle::{
    cells_approx_equal, evaluate_node_submission, execute_sqlite_statement, is_mutating_sql,
    open_node_pre_state_backend, query_sqlite_cells, reference_submission_from_node,
    references_sql_identifier, replay_lineage_on_live_driver, rows_approx_equal,
    write_node_pre_state_sqlite_file, DbDiff, DbSnapshot, LineageReplayReceipt, NodeEvalVerdict,
    NodeSubmission, ObservedTurnStep, TableDiff,
};
pub use portia_core::domain::{BiasedScaleBand, CollisionLocus, NeedleDepth};
pub use prompts::{
    render_abstain_prose, render_chitchat_exchange, render_operator_revise_note,
    render_result_prose, render_twin_clarify_prose, sanitize_terminal_line,
    validate_terminal_prose_contract, EnglishPromptOpening,
};
pub use schema::{
    qi, sql_ident, sql_str, ChildTableSchema, DistractorTableSchema, NullableRealColumns,
    PkStorageKind, PrimaryKeyColumns, PrimaryKeyValue, ProceduralSqlWorld, ProceduralWorldSpec,
    QuotedKeywordExtraColumns, QuotingStyle, RelationalTopology, SeededPrimaryRow, StarChainSchema,
    DEFAULT_DRIVER_MAX_WRITE_ROWS, MAX_PROCEDURAL_COLUMNS, MAX_PROCEDURAL_DECOYS,
    MAX_PROCEDURAL_HAYSTACK_ROWS, MAX_PROCEDURAL_TABLES, MIN_PROCEDURAL_COLUMNS,
    MIN_PROCEDURAL_TABLES,
};
pub use task_sql::{synthesize_node_plan, NodeSynthesisOptions};
pub use tasks::{
    adapt_task_to_world, AbstainTrapKind, BranchTaskKind, ClarifyAskKind, DmlOperationKind,
    EpistemicRuleTag, NodeOracleSpec, NodeWorldState, ReadSelectShape, ReferenceTurnStep,
    ScenarioOutcomeStatus, SelfRepairKind, StepDriverEffect, StepHarvestRole, SynthesizedNodePlan,
    WarmFollowupKind, WriteApprovalPolicy,
};
pub use tree::{
    build_calibration_corpus, build_calibration_corpus_for_band,
    build_calibration_world_and_fanout, build_calibration_world_and_fanout_for_band,
    build_eval_branching_tree, build_eval_tree_from_stress_vector, build_procedural_eval_suite,
    build_procedural_eval_suite_for_band, stratified_world_spec, stratified_world_spec_for_band,
    BranchStance, BranchTreeConfig, ScenarioBranchNode, ScenarioBranchTree,
};

/// `proptest` strategy sampling [`WorldPartition`].
pub fn arb_world_partition() -> impl Strategy<Value = WorldPartition> {
    prop_oneof![
        Just(WorldPartition::CalibrationTrain),
        Just(WorldPartition::HeldOutEval),
    ]
}

/// `proptest` strategy sampling [`ProceduralWorldSpec`] within `partition` directly from
/// [`roguelite_stress_vector_strategy`] (`65% / 25% / 10%` across `SweetSpot`, `DeepDungeon`,
/// and `BossFloor`) paired with [`PkStorageKind`], [`QuotingStyle`] (including `OpaqueGibberish`),
/// and `nullable_real`.
pub fn arb_procedural_world_spec(
    partition: WorldPartition,
) -> impl Strategy<Value = ProceduralWorldSpec> {
    (
        0usize..DOMAIN_COUNT_PER_PARTITION,
        roguelite_stress_vector_strategy(),
        prop::sample::select(PkStorageKind::ALL.to_vec()),
        prop::sample::select(QuotingStyle::ALL.to_vec()),
        any::<bool>(),
        any::<u64>(),
    )
        .prop_map(
            move |(domain, stress_vector, pk, quoting, nullable_real, seed)| {
                ProceduralWorldSpec::from_stress_vector(
                    partition,
                    domain,
                    stress_vector,
                    pk,
                    quoting,
                    nullable_real,
                    seed,
                )
            },
        )
}

/// `proptest` strategy materializing [`ProceduralSqlWorld`] within `partition`.
pub fn arb_procedural_sql_world(
    partition: WorldPartition,
) -> impl Strategy<Value = ProceduralSqlWorld> {
    arb_procedural_world_spec(partition).prop_map(ProceduralSqlWorld::new)
}

/// `proptest` strategy generating multi-turn [`ScenarioBranchTree`]s within `partition` across
/// scale bands (`None`, `TacticalSweetSpot`, `DeepDungeon`).
pub fn arb_scenario_branch_tree(
    partition: WorldPartition,
) -> impl Strategy<Value = ScenarioBranchTree> {
    let band_strat = prop_oneof![
        Just(None),
        Just(Some(BiasedScaleBand::TacticalSweetSpot)),
        Just(Some(BiasedScaleBand::DeepDungeon)),
    ];
    (
        band_strat,
        0usize..32,
        any::<u64>(),
        1usize..=3,
        1usize..=2,
        any::<bool>(),
    )
        .prop_map(
            move |(scale_band, episode_index, seed, branch_factor, max_depth, blind_schema)| {
                build_eval_branching_tree(BranchTreeConfig {
                    partition,
                    scale_band,
                    episode_index,
                    seed,
                    branch_factor,
                    max_depth,
                    max_total_nodes: 9,
                    blind_schema,
                })
            },
        )
}
