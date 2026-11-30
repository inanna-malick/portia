//! Unified procedural SQL world, partitioned lexicon (`CalibrationTrain` $\perp$ `HeldOutEval`),
//! 3-Act Roguelite Curriculum deck (`SchemaArchetype`, `NurseryAct`, `PersonaCard`, `ModifierCard`),
//! `RogueliteStressVector` + `IdentifierSwarm` + `OpaqueGibberish` + `BiasedScaleBand` axes,
//! counterfactual + `SELECT *` + $O(b^d)$ branching scenario-tree generator, and shadow-SQLite
//! reference oracle (`portia_nursery::procedural_sql`).

pub mod lexicon;
pub mod oracle;
pub mod prompt_contract;
pub mod prompts;
pub mod roguelite_deck;
pub mod schema;
pub mod task_sql;
pub mod tasks;
pub mod tree;

pub use schema::{ExternalTransferCase, ExternalTransferFixture, ClassicSqlWorld, OperationalSqlWorld, OperationalWorldPurpose, ScenarioControl, CausalWorldState, DbProjectionOp, DispatchFrontier, ReceiptEvidence};
pub use tasks::{AlgebraicBoundLaw, ArcTemplate, AskGrounding, AskObservedFact, DisclosedColumnConflict, BoundWitness, CalibrationExercise, CausalTurn, ObservationFork, ReadObligation, ThresholdComparison, PredicateBoundary, PredicateMutant, ResolutionLocus, SharpBoundSpec, StoryBeat};

use proptest::prelude::*;

pub use crate::partition::{
    parse_scale_band_flexible, InteractionChannel, ScenarioLanguage, WorldPartition,
};
pub use crate::roguelite_lattice::{
    generate_identifier_swarm, roguelite_stress_vector_strategy,
    IdentifierSwarm, PrimaryKeyIsomorphism,
    RogueliteDimension, RogueliteStressVector,
};
pub use lexicon::{
    domain_count, domain_index_for_archetype, domain_pack, domains_for_archetype,
    extra_facet_column_name, extra_facet_column_name_for_quoting, mix64, opaque_gibberish_ident,
    quoted_column_pack, DomainLexiconPack, QuotedColumnPack, WorldIdentifierInventory,
    DOMAIN_COUNT_PER_PARTITION, EVAL_DOMAIN_COUNT, TRAIN_DOMAIN_COUNT,
};
pub use oracle::*;
pub use prompt_contract::{
    ColleagueInterruptSpec, PromptContract, RequiredIdent, SqlLiteralToken,
    SqlPromptLexemeScanner, TargetCardinality,
};
pub use portia_core::domain::{BiasedScaleBand, CollisionLocus, NeedleDepth};
pub use prompts::{
    render_abstain_prose, render_chitchat_exchange, render_cluster_clarify_answer,
    render_cluster_clarify_prose, render_operator_revise_note, sanitize_terminal_line,
    validate_terminal_prose_contract, validate_terminal_prose_wire_safety, AbstainReason,
    EnglishPromptOpening, SubagentBriefStyle,
};
pub use roguelite_deck::{
    arb_act_eval_tree, arb_act_eval_tree_on_world, arb_actor_traits_for_session,
    arb_encounter_forest_for_world,
    arb_encounter_rose_tree, arb_encounter_session, arb_encounter_session_for_channel,
    arb_eval_encounter, arb_eval_language,
    arb_floor_relics_for_act, arb_floor_relics_for_topology,
    arb_nursery_act, arb_persona_card,
    arb_schema_archetype, arb_session_envelope, arb_turn_hazards,
    arb_world_spec_for_act, arb_world_spec_for_band, arb_xhard_flavor, draw_strategy,
    eval_archetype_base_offsets, roll_actor_traits, roll_turn_hazards,
    sample_schema_archetype, seeded_test_runner, stratified_archetype_schedule,
    stratified_calibration_act_schedule, world_spec_for_act, ActorChannelCard, DiagnosticReadStyle,
    EncounterSessionSpec, EvalDifficultyTier, EvalEncounterSpec, FloorRelic, ModifierCard,
    NurseryAct, PersonaCard, SchemaArchetype, SchemaVisibility, SessionAccessMode, SessionEnvelope,
    TurnHazardCard, TurnHazardContext, UserActorProfile, XHardFlavor,
};
pub use schema::{
    qi, sql_ident, sql_str, AuditTrailSchema, ChildTableSchema, DistractorTableSchema,
    JunctionLink, JunctionSchema, MidLedgerId, MidStatus, NullableRealColumns, PkStorageKind,
    PrimaryEntityId, PrimaryKeyColumns, PrimaryKeyValue, PrimaryReferrer, ProceduralSqlWorld,
    ProceduralWorldSpec, QuotedKeywordExtraColumns, QuotingStyle, RelationalTopology,
    SeededPrimaryRow, StarChainSchema, TableBlueprint, ViewBlueprint, WorldCatalog,
    MAX_PROCEDURAL_COLUMNS, MAX_PROCEDURAL_DECOYS,
    MAX_PROCEDURAL_HAYSTACK_ROWS, MAX_PROCEDURAL_TABLES, MIN_PROCEDURAL_COLUMNS,
    MIN_PROCEDURAL_TABLES,
};
pub use task_sql::{synthesize_node_plan, TurnIntentSpec};
pub use tasks::{
    inhabited_tasks_for_room, AbstainTrapKind, AgentSessionMemory, BranchTaskKind, ClarifyAskKind,
    ClusterChoiceIndex, DmlOperationKind, EpistemicRuleTag, FocusedPrimaryRecord, NodeOracleSpec,
    NodeStateTransition, NodeWorldState, PreWriteReadRank, PreWriteTables, ReadSelectShape,
    ReferenceTurnStep, ScenarioOutcomeStatus, SelfRepairKind, StepDriverEffect, StepHarvestRole,
    SynthesizedNodePlan, VetoedDeleteSpec, WarmFollowupKind, WriteApprovalPolicy,
};
pub use tree::{
    build_act_eval_suite, build_act_eval_suite_excluding_domains,
    build_act_eval_suite_excluding_domains_for_channel, build_act_eval_suite_for_channel,
    build_calibration_fanout_on_world, build_calibration_fanout_on_world_for_channel,
    build_control_eval_portfolio_for_channel, build_development_eval_portfolio_for_channel, build_eval_tree_from_stress_vector, build_three_act_eval_portfolio,
    build_transfer_eval_portfolio_for_channel, build_three_act_eval_portfolio_for_channel, build_twinned_eval_portfolio, calibration_corpus,
    calibration_corpus_for_channel, stratified_world_spec, stratified_world_spec_for_band,
    BranchNodeCoord, BranchStance, BranchTreeConfig, ScenarioBranchNode, ScenarioBranchTree,
    DEFAULT_CALIBRATION_V2_WORLD_COUNT,
};

/// `proptest` strategy sampling [`WorldPartition`].
pub fn arb_world_partition() -> impl Strategy<Value = WorldPartition> {
    prop_oneof![
        Just(WorldPartition::CalibrationTrain),
        Just(WorldPartition::HeldOutEval),
    ]
}

/// Weighted `proptest` strategy sampling [`PkStorageKind`] (`65% SingleIntegerPk`,
/// `25% SwarmUuidSlug`, `10% CompositeTwoColWithoutRowid`).
pub fn arb_pk_storage_kind() -> impl Strategy<Value = PkStorageKind> {
    prop_oneof![
        65 => Just(PkStorageKind::SingleIntegerPk),
        25 => Just(PkStorageKind::SwarmUuidSlug),
        10 => Just(PkStorageKind::CompositeTwoColWithoutRowid),
    ]
}

/// Weighted `proptest` strategy sampling [`QuotingStyle`] (`70% CleanSnakeCase`,
/// `20% AnsiQuotedKeywordsAndSpaces`, `10% OpaqueGibberish`).
pub fn arb_quoting_style() -> impl Strategy<Value = QuotingStyle> {
    prop_oneof![
        70 => Just(QuotingStyle::CleanSnakeCase),
        20 => Just(QuotingStyle::AnsiQuotedKeywordsAndSpaces),
        10 => Just(QuotingStyle::OpaqueGibberish),
    ]
}

/// `proptest` strategy sampling [`ProceduralWorldSpec`] within `partition` using weighted
/// [`arb_schema_archetype`] (`25% / 40% / 35%`), [`roguelite_stress_vector_strategy`],
/// [`arb_pk_storage_kind`] (`65% / 25% / 10%`), and [`arb_quoting_style`] (`70% / 20% / 10%`).
pub fn arb_procedural_world_spec(
    partition: WorldPartition,
) -> impl Strategy<Value = ProceduralWorldSpec> {
    (
        arb_schema_archetype(),
        prop::sample::select(&RelationalTopology::ALL[..]),
        0usize..64,
        roguelite_stress_vector_strategy(),
        arb_pk_storage_kind(),
        arb_quoting_style(),
        any::<bool>(),
        any::<u64>(),
    )
        .prop_map(
            move |(archetype, topology, arch_slot, stress_vector, pk, quoting, nullable_real, seed)| {
                let domain = domain_index_for_archetype(partition, archetype, arch_slot);
                ProceduralWorldSpec::from_stress_vector(
                    partition,
                    domain,
                    stress_vector,
                    pk,
                    quoting,
                    nullable_real,
                    seed,
                ).with_topology(topology)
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
        0usize..64,
        any::<u64>(),
        1usize..=3,
        1usize..=2,
        any::<bool>(),
    )
        .prop_map(
            move |(scale_band, episode_index, seed, branch_factor, max_depth, blind_schema)| {
                BranchTreeConfig {
                    partition,
                    channel: InteractionChannel::HumanColleague,
                    scale_band,
                    episode_index,
                    seed,
                    branch_factor,
                    max_depth,
                    max_total_nodes: 9,
                    blind_schema,
                }.materialize()
            },
        )
}
