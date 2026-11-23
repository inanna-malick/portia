//! `portia-lab` — Unified Branching Scenario-Tree Evaluator (`portia-lab nursery`),
//! Procedural Counterfactual Calibration Harvester (`--oracle-capture-out`),
//! Synthetic User Transports & Coroner (`luna`, `openai`), & `LiveRustAstDailyDriver`.

pub mod gym_cmd;
pub mod lab_cli;
pub mod nursery_cmd;

pub mod synth_user;
pub(crate) mod worker_pool;

pub use gym_cmd::{
    build_gym_forensic_packet, compute_dev_split_sha256, compute_tests_dir_sha16,
    ensure_cached_verifier_image, extract_ctrf_failed_tests, import_deepswe_manifest,
    load_gym_manifest_json, parse_verifier_reward_strict, run_gym_command,
    run_separate_verifier_container, CtrfFailedTest, DeepSweTaskManifest, DeepSweTaskSpec,
    FinalizedPatchReceipt, GymEpisodeFinalizer, GymEpisodeForensicPacket, GymError,
    GymFinalizerError, GymManifestError, GymRunConfig, GymSuiteFilter, GymSweepReport,
    GymVerifierError, GymVerifierReceipt, GymVerifierVerdict, CANARY_5_TASK_IDS,
    DEEPSWE_MANIFEST_SCHEMA_VERSION, FROZEN_DEEPSWE_DEV30_SHA256, GYM_SWEEP_REPORT_SCHEMA_VERSION,
};

pub use lab_cli::{
    execute_lab_command, CombinedNurseryAllReport, LabCli, LabCommands, RustAstLiveSweepSummary,
    RustAstSweepRunConfig,
};
pub use nursery_cmd::{
    build_act_trees_for_filter, build_calibration_scenario_bank, build_eval_scenario_bank,
    build_rust_sweep_fixtures, diagnose_failed_scenario_packet, format_scale_band_cli_slug,
    load_scenario_bank_json, parse_nursery_act_filter, parse_nursery_scale_band,
    rewrite_scenario_branch_tree, rewrite_single_scenario_node, run_oracle_capture_harvest,
    run_procedural_nursery_tree_sweep, save_verified_scenario_bank_json,
    validate_rewritten_utterance, verify_scenario_bank_sqlite_h0, AbortKind, AncestorWaveSummary,
    BucketStats, CompactNodeTranscriptTurn, ForensicFailurePacket, ForensicTurnRecord,
    MidTurnAbortDiagnostic, NurseryActFilter, NurseryActTier, NurseryAppFilter,
    NurseryScenarioBankJson, NurserySynthMode, OracleCaptureHarvestConfig,
    OracleCaptureHarvestReceipt, OracleCaptureHarvestStatus, ProceduralTreeRunConfig,
    ProceduralTreeSweepReport, ScenarioEpisodeTreeReceipt, ScenarioNodeReceipt,
    SharedRewriteTransport, DEFAULT_CODEX_LUNA_MODEL, DEFAULT_NURSERY_NODE_MAX_TURNS,
    DEFAULT_NURSERY_TREE_DEPTH, DEFAULT_NURSERY_TREE_SEED, DEFAULT_ORACLE_CAPTURE_SEED,
    MAX_ORACLE_TRAIN_EPISODES, NURSERY_SCENARIO_BANK_SCHEMA_V3,
};
pub use portia_core::EpistemicRuleTag;

pub use synth_user::{
    AutoOpenAiTransport, CodexExecChatTransport, DeterministicStewardUserEnv,
    OpenAiChatSynthUserEnv,
};
