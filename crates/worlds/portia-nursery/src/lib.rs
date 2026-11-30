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
    arb_nursery_act, arb_persona_card, arb_pk_storage_kind,
    arb_procedural_sql_world, arb_procedural_world_spec, arb_quoting_style,
    arb_scenario_branch_tree, arb_schema_archetype, arb_world_partition, arb_xhard_flavor,
    build_act_eval_suite, build_act_eval_suite_excluding_domains,
    build_act_eval_suite_excluding_domains_for_channel, build_act_eval_suite_for_channel,
    build_eval_tree_from_stress_vector, build_three_act_eval_portfolio,
    build_transfer_eval_portfolio_for_channel, build_three_act_eval_portfolio_for_channel, build_twinned_eval_portfolio, calibration_corpus,
    calibration_corpus_for_channel, evaluate_node_submission,
    open_node_pre_state_backend, reference_submission_from_node, replay_lineage_on_live_driver,
    stratified_world_spec, stratified_world_spec_for_band,
    write_node_pre_state_sqlite_file, AbstainTrapKind, BranchStance, BranchTaskKind,
    BranchTreeConfig, ClarifyAskKind, DmlOperationKind, EnglishPromptOpening, EpistemicRuleTag,
    EvalDifficultyTier, LineageReplayReceipt, ModifierCard, NodeEvalVerdict, NodeOracleSpec, NodeSubmission, TraceSteps,
    NurseryAct, ObservedTurnStep, OutcomeFact, PersonaCard, PkStorageKind, PrimaryKeyColumns, PrimaryKeyValue,
    ProceduralSqlWorld, ProceduralWorldSpec, PromptContract, QuotingStyle, ReadSelectShape, ReferenceTurnStep,
    RelationalTopology, RequiredIdent, ScenarioBranchNode, ScenarioBranchTree, ScenarioOutcomeStatus,
    SchemaArchetype, SelfRepairKind, SqlLiteralToken, SqlPromptLexemeScanner, StepDriverEffect, StepHarvestRole,
    SubagentBriefStyle, TargetCardinality, WarmFollowupKind,
    WorldIdentifierInventory, WriteApprovalPolicy, XHardFlavor,
    ClientAssistantReply, ClientInteractivePrompt, ClientVisibleRoom, ClientVisibleSession,
    ColleagueBlockerFact, ColleagueFrictionKind, ColleagueInterruptSpec, ColleagueMisledKind, ColleagueReaction,
    ColleagueRubricEvaluator, CompactFieldDelta, CompactRowDelta, MentionedObservedRow,
};
pub use roguelite_lattice::{
    arb_biased_three_band_range, arb_needle_depth,
    generate_identifier_swarm, roguelite_stress_vector_strategy,
    IdentifierSwarm, PrimaryKeyIsomorphism,
    RogueliteDimension, RogueliteStressVector,
};
