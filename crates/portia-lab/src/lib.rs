//! `portia-lab` — Unified Branching Scenario-Tree Evaluator (`portia-lab nursery`),
//! Procedural Counterfactual Calibration Harvester (`--oracle-capture-out`),
//! Synthetic User Transports & Coroner (`luna`, `openai`), & `LiveRustAstDailyDriver`.

pub mod lab_cli;
pub mod nursery_cmd;
pub mod rust_driver;
pub mod synth_user;
pub(crate) mod worker_pool;

pub use portia_core::EpistemicRuleTag;
pub use lab_cli::{
    execute_lab_command, CombinedNurseryAllReport, LabCli, LabCommands, RustAstLiveSweepSummary,
    RustAstSweepRunConfig,
};
pub use nursery_cmd::{
    build_act_trees_for_filter, build_calibration_scenario_bank, build_eval_scenario_bank,
    build_nursery_sweep_coordinates, build_oracle_nursery_policy_for_coordinate,
    diagnose_failed_scenario_packet, format_scale_band_cli_slug, load_scenario_bank_json,
    parse_nursery_act_filter, parse_nursery_scale_band, rewrite_scenario_branch_tree,
    rewrite_single_scenario_node, run_nursery_batch_sweep, run_oracle_capture_harvest,
    run_procedural_nursery_tree_sweep, save_verified_scenario_bank_json,
    validate_rewritten_utterance, verify_scenario_bank_sqlite_h0, AncestorWaveSummary, BucketStats,
    CompactNodeTranscriptTurn, ForensicFailurePacket, ForensicTurnRecord, MidTurnAbortDiagnostic,
    NurseryActFilter, NurseryAppFilter, NurseryCoordPartition, NurseryScenarioBankJson,
    NurserySynthMode, OracleCaptureHarvestConfig, OracleCaptureHarvestReceipt,
    OracleCaptureHarvestStatus, ProceduralTreeRunConfig, ProceduralTreeSweepReport,
    ScenarioEpisodeTreeReceipt, ScenarioNodeReceipt, SharedRewriteTransport,
    DEFAULT_CODEX_LUNA_MODEL, DEFAULT_NURSERY_NODE_MAX_TURNS, DEFAULT_NURSERY_TREE_DEPTH,
    DEFAULT_NURSERY_TREE_SEED, DEFAULT_ORACLE_CAPTURE_SEED, MAX_ORACLE_TRAIN_EPISODES,
    NURSERY_SCENARIO_BANK_SCHEMA_V2,
};
pub use rust_driver::{
    parse_domain_skin_flexible, parse_scenario_language_flexible, LiveRustAstDailyDriver,
};
pub use synth_user::{
    AutoOpenAiTransport, CodexExecChatTransport, DeterministicStewardUserEnv,
    OpenAiChatSynthUserEnv,
};
