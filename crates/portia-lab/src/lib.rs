//! `portia-lab` — Culture Mind Nursery Sweeps, `sql-matrix` Composable Benchmark Runner,
//! Synthetic User Coalgebras (`oracle`, `deterministic`, `luna`, `openai`), & `LiveRustAstDailyDriver`.

pub mod lab_cli;
mod lab_cli_runner;
#[cfg(test)]
mod lab_cli_tests;
pub mod nursery_cmd;
pub mod rust_driver;
pub mod synth_user;

pub use lab_cli::{execute_lab_command, LabCli, LabCommands};
pub use nursery_cmd::{
    build_nursery_sweep_coordinates, build_oracle_nursery_policy_for_coordinate,
    build_sql_nursery_initial_user_prompt, run_live_openai_generator_sweep,
    run_live_sql_beam_tree_sweep, run_live_synth_user_generator_sweep, run_nursery_batch_sweep,
    run_oracle_capture_harvest, run_sql_matrix, BranchingBeamConfig, LiveGeneratorSweepConfig,
    NurseryAppFilter, NurseryCoordPartition, NurserySynthMode, OracleCaptureHarvestConfig,
    OracleCaptureHarvestReceipt, OracleCaptureHarvestStatus, SqlMatrixReport, SqlMatrixRunConfig,
    DEFAULT_CODEX_LUNA_MODEL, DEFAULT_SQL_MATRIX_MAX_TURNS, DEFAULT_SQL_MATRIX_SEED,
};
pub use rust_driver::{
    parse_domain_skin_flexible, parse_scenario_language_flexible, LiveRustAstDailyDriver,
};
pub use synth_user::{
    AutoOpenAiTransport, CodexExecChatTransport, DeterministicStewardUserEnv,
    OpenAiChatSynthUserEnv,
};
