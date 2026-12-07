//! Operational SQLite story generation, localized requests, reference trajectories, and grading.

pub mod lexicon;
pub mod oracle;
pub mod prompt_contract;
pub mod prompts;
pub mod schema;
pub mod tasks;
pub mod tree;

pub use schema::{EntityNameStyle, PhysicalLexiconPack, ExternalTransferCase, ExternalTransferFixture, OperationalSqlWorld, OperationalWorldPurpose, ScenarioControl, ShrinkCoordinate, CausalWorldState, OperationalDisturbances, OperationalAnswerModifier, DbProjectionOp, DispatchFrontier, ReceiptEvidence, RemittanceAllocation, StatementRecipientStorage};
pub use tasks::{AlgebraicBoundLaw, ArcTemplate, AskGrounding, AskObservedFact, DisclosedColumnConflict, BoundValue, BoundWitness, CalibrationExercise, CausalTurn, ObservationFork, ObservationForkFamily, ReadObligation, ThresholdComparison, PredicateBoundary, PredicateMutant, ResolutionLocus, SharpBoundSpec, StoryBeat};

use proptest::prelude::*;

pub use crate::partition::{
    parse_scale_band_flexible, InteractionChannel, ScenarioLanguage, WorldPartition,
};
pub use crate::roguelite_lattice::{
    generate_identifier_swarm, roguelite_stress_vector_strategy,
    IdentifierSwarm, PrimaryKeyIsomorphism,
    RogueliteDimension, RogueliteStressVector,
};
pub use lexicon::{mix64, WorldIdentifierInventory};
pub use oracle::*;
pub use prompt_contract::{
    PromptContract, RequiredIdent, SqlLiteralToken,
    SqlPromptLexemeScanner, TargetCardinality,
};
pub use portia_core::domain::{BiasedScaleBand, CollisionLocus, NeedleDepth};
pub use prompts::{
    render_abstain_prose, render_chitchat_exchange, render_cluster_clarify_answer,
    render_cluster_clarify_prose, render_operator_revise_note, sanitize_terminal_line,
    validate_terminal_prose_contract, validate_terminal_prose_wire_safety, AbstainReason,
    EnglishPromptOpening, SubagentBriefStyle,
};
pub use crate::roguelite_lattice::sampling::proptest_support::{draw_value_tree, draw_strategy, seeded_test_runner};
pub use tasks::{AddressForm, ActorChannelCard, DiagnosticReadStyle, FloorRelic, ModifierCard, PersonaCard,
    SchemaVisibility, SessionAccessMode, SessionEnvelope, TurnHazardCard, UserActorProfile};
pub use tree::{ScenarioTreeValueTree, RowShrinkPolicy, CausalStateValueTree, EvalDifficultyTier,
    NurseryAct, SchemaArchetype, XHardFlavor};
pub use schema::{qi, sql_str, FrozenRoom, NurseryDatabaseSweep, NurseryDialect, ProceduralSqlWorld, RoomClock, RoomDatabase};
pub use tasks::{
    AbstainTrapKind, AgentSessionMemory, BranchTaskKind, EpistemicRuleTag, HoldBasis, NodeOracleSpec,
    NodeStateTransition, NodeWorldState, PreWriteReadRank, PreWriteTables, WriteAnswerObligation, ReferenceTurnStep, ScenarioOutcomeStatus, StepDriverEffect, StepHarvestRole,
    WriteApprovalPolicy,
};
pub use tree::{
    build_act_eval_suite, build_act_eval_suite_excluding_domains,
    build_act_eval_suite_excluding_domains_for_channel, build_act_eval_suite_for_channel,
    build_control_eval_portfolio_for_channel, build_development_eval_portfolio_for_channel,
    build_three_act_eval_portfolio, build_three_act_eval_portfolio_for_channel,
    build_transfer_eval_portfolio_for_channel, build_twinned_eval_portfolio, calibration_corpus,
    calibration_corpus_for_channel, BranchNodeCoord, BranchStance, BranchTreeConfig,
    ScenarioBranchNode, ScenarioBranchTree, DEFAULT_CALIBRATION_WORLD_COUNT,
};

/// `proptest` strategy sampling [`WorldPartition`].
pub fn arb_world_partition() -> impl Strategy<Value = WorldPartition> {
    prop_oneof![
        Just(WorldPartition::CalibrationTrain),
        Just(WorldPartition::HeldOutEval),
    ]
}

/// Generate a physical projection from the same family schedule used by the corpus.
pub fn arb_procedural_sql_world(partition: WorldPartition) -> impl Strategy<Value = ProceduralSqlWorld> {
    arb_scenario_branch_tree(partition).prop_map(|tree| tree.world)
}

/// `proptest` strategy generating multi-turn [`ScenarioBranchTree`]s within `partition` across
/// scale bands (`None`, `TacticalSweetSpot`, `DeepDungeon`).
pub fn arb_scenario_branch_tree(partition: WorldPartition) -> ScenarioBranchTreeStrategy {
    ScenarioBranchTreeStrategy { partition }
}

#[derive(Clone, Copy, Debug)]
pub struct ScenarioBranchTreeStrategy {
    partition: WorldPartition,
}

impl Strategy for ScenarioBranchTreeStrategy {
    type Tree = ScenarioTreeValueTree;
    type Value = ScenarioBranchTree;

    fn new_tree(
        &self,
        runner: &mut proptest::test_runner::TestRunner,
    ) -> proptest::strategy::NewTree<Self> {
        let partition = self.partition;
        let band_strat = prop_oneof![
            Just(None),
            Just(Some(BiasedScaleBand::TacticalSweetSpot)),
            Just(Some(BiasedScaleBand::DeepDungeon)),
        ];
        let (scale_band, episode_index, seed, branch_factor, max_depth, blind_schema) = draw_strategy(
            runner,
            (band_strat, 0usize..64, any::<u64>(), 1usize..=3, 1usize..=2, any::<bool>()),
        );
        let tree = BranchTreeConfig {
            partition,
            channel: InteractionChannel::HumanColleague,
            scale_band,
            episode_index,
            seed,
            branch_factor,
            max_depth,
            max_total_nodes: 9,
            blind_schema,
            entity_names: EntityNameStyle::RealisticCorporate,
        }.materialize();
        Ok(ScenarioTreeValueTree::sampled(tree))
    }
}
