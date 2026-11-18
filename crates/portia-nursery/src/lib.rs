//! `portia-nursery` — Unified Procedural SQL Worlds, Partitioned Scenario Trees, Roguelite Stress
//! Lattices, & Verified Rust AST Hylomorphism Lenses (`nursery_scenario`, `roguelite_lattice`,
//! `procedural_sql`, `rust_ast_lens`, `v2_ternary_hylo`).
//!
//! Keeps procedural `proptest` shrinkers (`RogueliteStressVector`, `ScenarioCoordinate`),
//! partitioned `CalibrationTrain` vs `HeldOutEval` SQL scenario trees (`ScenarioBranchTree`), and
//! `tree-sitter-rust` / `syn` AST hole lenses cleanly decoupled from `portia-core`'s minimal
//! wire-protocol and single-pen relay kernel.

pub mod nursery_scenario;
pub mod procedural_sql;
pub mod roguelite_lattice;
pub mod rust_ast_lens;
pub mod v2_ternary_hylo;

pub use nursery_scenario::{
    arb_app_type, arb_domain_skin, arb_scenario_coordinate, arb_scenario_language,
    parse_scale_band_flexible, AppType, DomainSkin, ScenarioCoordinate, ScenarioLanguage,
    WorldPartition,
};
pub use portia_core::domain::{BiasedScaleBand, CollisionLocus, CombatStrategyClass, NeedleDepth};
pub use procedural_sql::{
    arb_modifiers_for_act, arb_nursery_act, arb_persona_card, arb_pk_storage_kind,
    arb_procedural_sql_world, arb_procedural_world_spec, arb_quoting_style,
    arb_scenario_branch_tree, arb_schema_archetype, arb_world_partition, arb_xhard_flavor,
    build_act_eval_suite, build_calibration_corpus, build_calibration_corpus_for_band,
    build_calibration_corpus_v2, build_calibration_world_and_fanout,
    build_calibration_world_and_fanout_for_band, build_eval_branching_tree,
    build_eval_tree_from_stress_vector, build_procedural_eval_suite,
    build_procedural_eval_suite_for_band, build_three_act_eval_portfolio, evaluate_node_submission,
    open_node_pre_state_backend, reference_submission_from_node, replay_lineage_on_live_driver,
    roll_modifiers_for_act, stratified_world_spec, stratified_world_spec_for_band,
    write_node_pre_state_sqlite_file, AbstainTrapKind, BranchStance, BranchTaskKind,
    BranchTreeConfig, ClarifyAskKind, DmlOperationKind, EnglishPromptOpening, EpistemicRuleTag,
    LineageReplayReceipt, ModifierCard, NodeEvalVerdict, NodeOracleSpec, NodeSubmission,
    NurseryAct, ObservedTurnStep, PersonaCard, PkStorageKind, PrimaryKeyColumns, PrimaryKeyValue,
    ProceduralSqlWorld, ProceduralWorldSpec, QuotingStyle, ReadSelectShape, ReferenceTurnStep,
    RelationalTopology, ScenarioBranchNode, ScenarioBranchTree, ScenarioOutcomeStatus,
    SchemaArchetype, SelfRepairKind, StepDriverEffect, StepHarvestRole, WarmFollowupKind,
    WorldIdentifierInventory, WriteApprovalPolicy, XHardFlavor,
};
pub use roguelite_lattice::{
    arb_biased_three_band_range, arb_needle_depth, find_exact_wipeout_cliff,
    generate_identifier_swarm, roguelite_stress_vector_strategy,
    shrink_stress_vector_to_irreducible_cliff, IdentifierSwarm, PrimaryKeyIsomorphism,
    RogueliteDimension, RogueliteStressVector,
};
pub use rust_ast_lens::ByteSpan;
