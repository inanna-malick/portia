//! Offline `DeepSWE v1.1` task manifest schema, frozen `Dev-30` / `Canary-5` selectors,
//! and `--import-from-deepswe` importer (`ADR-04`).

use super::error::GymManifestError;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Frozen SHA-256 of `"\n".join(sorted(dev_task_ids))` for the 30-task `DeepSWE v1.1` dev split (`seed = 42`).
pub const FROZEN_DEEPSWE_DEV30_SHA256: &str =
    "e09cd82bb8dc646c65532a00e2e551cd6ccd15ae55c7bfb9c532e87a70f1ff16";

/// Canonical 5-task canary subset covering Python, Rust/TS, and XML repositories (`ADR-04`).
pub const CANARY_5_TASK_IDS: [&str; 5] = [
    "boa-hierarchical-evaluation-cancellation",
    "bandit-incremental-cache-control",
    "mashumaro-flattened-dataclass-fields",
    "aiomonitor-task-snapshots-diff",
    "etree-xml-diff-patch",
];

/// Suite filter passed via `portia-lab gym --suite <filter>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum GymSuiteFilter {
    Canary5,
    Dev30,
    SingleTask(String),
}

impl GymSuiteFilter {
    #[must_use]
    pub fn parse_cli(raw: &str) -> Self {
        match raw.trim() {
            "canary5" | "canary-5" => Self::Canary5,
            "dev30" | "dev-30" => Self::Dev30,
            other => Self::SingleTask(other.to_string()),
        }
    }
}

/// Containerized `DeepSWE v1.1` task specification (`WORKDIR /app`, `--network none`, `ADR-04`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeepSweTaskSpec {
    pub task_id: String,
    pub task_image: String,
    pub verifier_image: Option<String>,
    pub workdir: String,
    pub base_git_rev: Option<String>,
    pub instruction_markdown: String,
    pub agent_timeout_secs: u64,
    pub verifier_timeout_secs: u64,
    pub cpus: u32,
    pub memory_mb: u64,
}

/// Frozen JSON manifest of imported `DeepSWE v1.1` tasks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeepSweTaskManifest {
    pub schema_version: String,
    pub split_sha256: String,
    pub tasks: Vec<DeepSweTaskSpec>,
}

/// Import a `DeepSWE v1.1` checkout directory and split file into a validated [`DeepSweTaskManifest`].
pub fn import_deepswe_manifest(
    _deepswe_root: &Path,
    _split_json: Option<&Path>,
) -> Result<DeepSweTaskManifest, GymManifestError> {
    todo!("@scaffold: Station 3")
}

/// Load and validate a pre-imported [`DeepSweTaskManifest`] JSON file.
pub fn load_gym_manifest_json(_path: &Path) -> Result<DeepSweTaskManifest, GymManifestError> {
    todo!("@scaffold: Station 3")
}
