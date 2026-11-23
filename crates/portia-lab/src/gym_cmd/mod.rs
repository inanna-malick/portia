//! `portia-lab gym` — Pure-Rust `DeepSWE v1.1` Containerized `Exo` Benchmark Runner (`ADR-04`).

pub mod error;
pub mod finalizer;
pub mod forensics;
pub mod manifest;
pub mod verifier;

pub use error::{GymError, GymFinalizerError, GymManifestError, GymVerifierError};
pub use finalizer::{FinalizedPatchReceipt, GymEpisodeFinalizer};
pub use forensics::{build_gym_forensic_packet, GymEpisodeForensicPacket};
pub use manifest::{
    import_deepswe_manifest, load_gym_manifest_json, DeepSweTaskManifest, DeepSweTaskSpec,
    GymSuiteFilter, CANARY_5_TASK_IDS, FROZEN_DEEPSWE_DEV30_SHA256,
};
pub use verifier::{
    parse_verifier_reward_strict, run_separate_verifier_container, GymVerifierReceipt,
    GymVerifierVerdict,
};

use portia_core::TmlReasoningEffort;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// CLI execution configuration for `portia-lab gym`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GymRunConfig {
    pub manifest_json: Option<PathBuf>,
    pub import_from_deepswe: Option<PathBuf>,
    pub deepswe_split_json: Option<PathBuf>,
    pub suite: GymSuiteFilter,
    pub model: String,
    pub cartridge: Option<PathBuf>,
    pub worker_cmd: Option<String>,
    pub effort: TmlReasoningEffort,
    pub max_turns: usize,
    pub jobs: usize,
    pub out_json: Option<PathBuf>,
    pub failures_jsonl: Option<PathBuf>,
    pub trace_jsonl: Option<PathBuf>,
    pub visit48_sidecar_dir: Option<PathBuf>,
}

/// Aggregate `portia-lab gym` sweep report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GymSweepReport {
    pub schema_version: String,
    pub model: String,
    pub suite: GymSuiteFilter,
    pub total_tasks: usize,
    pub passed_tasks: usize,
    pub pass_rate: f64,
    pub episodes: Vec<GymEpisodeForensicPacket>,
}

/// Execute `portia-lab gym` (`--import-from-deepswe` offline manifest export or containerized task sweep).
pub fn run_gym_command(_cfg: &GymRunConfig) -> Result<GymSweepReport, GymError> {
    todo!("@scaffold: Station 3")
}
