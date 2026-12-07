//! Procedural SQL worlds, Category I & II worlds, scenario trees and stress lattices.

pub use portia_worlds_extra::category;
pub mod partition;
pub mod procedural_sql;
pub mod roguelite_lattice;

pub use partition::{
    parse_scale_band_flexible, InteractionChannel, ScenarioLanguage, WorldPartition,
};
pub use portia_core::domain::{BiasedScaleBand, CollisionLocus, CombatStrategyClass, NeedleDepth};
pub use procedural_sql::{
    draw_value_tree, ScenarioTreeValueTree, RowShrinkPolicy, CausalStateValueTree, ShrinkCoordinate, EntityNameStyle,
    arb_procedural_sql_world, arb_scenario_branch_tree, arb_world_partition, build_act_eval_suite, build_act_eval_suite_excluding_domains,
    build_act_eval_suite_excluding_domains_for_channel, build_act_eval_suite_for_channel,
    build_three_act_eval_portfolio,
    build_transfer_eval_portfolio_for_channel, build_three_act_eval_portfolio_for_channel, build_twinned_eval_portfolio, calibration_corpus,
    calibration_corpus_for_channel, evaluate_node_submission,
    open_node_pre_state_backend, reference_submission_from_node, replay_lineage_on_live_driver,
    write_node_pre_state_sqlite_file, AbstainTrapKind, BranchStance, BranchTaskKind,
    BranchTreeConfig, EnglishPromptOpening, EpistemicRuleTag,
    EvalDifficultyTier, LineageReplayReceipt, ModifierCard, NodeEvalVerdict, NodeOracleSpec, NodeSubmission, TraceSteps,
    NurseryAct, ObservedTurnStep, OutcomeFact, PersonaCard, ProceduralSqlWorld, PromptContract, ReferenceTurnStep,
    RequiredIdent, ScenarioBranchNode, ScenarioBranchTree, ScenarioOutcomeStatus,
    SchemaArchetype, SqlLiteralToken, SqlPromptLexemeScanner, StepDriverEffect, StepHarvestRole,
    SubagentBriefStyle, TargetCardinality, WorldIdentifierInventory, WriteApprovalPolicy, XHardFlavor,
    ClientAssistantReply, ClientInteractivePrompt, ClientVisibleRoom, ClientVisibleSession,
    ColleagueBlockerFact, ColleagueFrictionKind, ColleagueMisledKind, ColleagueReaction,
    ColleagueRubricEvaluator, CompactFieldDelta, CompactRowDelta, MentionedObservedRow,
};
pub use roguelite_lattice::{
    arb_biased_three_band_range, arb_needle_depth,
    generate_identifier_swarm, roguelite_stress_vector_strategy,
    IdentifierSwarm, PrimaryKeyIsomorphism,
    RogueliteDimension, RogueliteStressVector,
};
