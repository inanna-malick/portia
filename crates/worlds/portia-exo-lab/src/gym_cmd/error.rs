//! Typed `thiserror` v2 hierarchy for `portia-lab gym` (`ADR-04`).

use thiserror::Error;

#[derive(Debug, Error)]
pub enum GymManifestError {
    #[error("manifest I/O error at {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("manifest JSON/TOML parse error at {path}: {detail}")]
    Parse { path: String, detail: String },
    #[error("DeepSWE Dev-30 split SHA-256 mismatch: expected {expected}, got {actual}")]
    Dev30SplitDigestMismatch { expected: String, actual: String },
    #[error("task {task_id:?} violates workspace/network contract: {detail}")]
    InvalidTaskContract { task_id: String, detail: String },
    #[error("suite filter {filter:?} matched zero tasks")]
    EmptySuiteSelection { filter: String },
    #[error("Blind-83 holdout vault is sealed for {target:?} (pass `--unseal-blind-83` explicitly to unseal)")]
    BlindVaultSealed { target: String },
}

#[derive(Debug, Error)]
pub enum GymFinalizerError {
    #[error("failed to export model.patch from container {container_id}: {detail}")]
    PatchExportFailed {
        container_id: String,
        detail: String,
    },
    #[error("container cleanup `docker rm -f -v {container_id}` failed: {detail}")]
    ContainerCleanupFailed {
        container_id: String,
        detail: String,
    },
    #[error("jj replay archive error at {path}: {detail}")]
    ReplayArchiveFailed { path: String, detail: String },
}

#[derive(Debug, Error)]
pub enum GymVerifierError {
    #[error("verifier container launch or execution failed for {task_id}: {detail}")]
    ContainerExec { task_id: String, detail: String },
    #[error("verifier produced crash sentinel (`reward = -1`) for {task_id}: {stderr_preview}")]
    CrashSentinel {
        task_id: String,
        stderr_preview: String,
    },
    #[error("missing or malformed reward artifact (`reward.json` / `reward.txt`) for {task_id}: {detail}")]
    MalformedReward { task_id: String, detail: String },
}

#[derive(Debug, Error)]
pub enum GymError {
    #[error("turn {turn} has no usable recorded jj operation for rewind (raw: {raw:?})")]
    UnusableRewindCoordinate {
        turn: portia_exo::TurnId,
        raw: Option<String>,
    },
    #[error(transparent)]
    Manifest(#[from] GymManifestError),
    #[error(transparent)]
    Finalizer(#[from] GymFinalizerError),
    #[error(transparent)]
    Verifier(#[from] GymVerifierError),
    #[error(transparent)]
    ExoHarness(#[from] portia_exo::HarnessInternalError),
    #[error(transparent)]
    ExoScheduler(#[from] portia_exo::SchedulerError),
    #[error(transparent)]
    Runtime(#[from] portia_runtime::RuntimeError),
    #[error("missing or unreadable tokenizer.json for model {model:?}: {detail}")]
    TokenizerResolution { model: String, detail: String },
    #[error("invalid or missing static-musl /opt/exo/bin bundle at {path}: {detail}")]
    InvalidStaticBinsBundle { path: String, detail: String },
    #[error("failed writing D1 Parquet capture bundle at {path}: {detail}")]
    ParquetBundleWrite { path: String, detail: String },
    #[error("Visit-41 capture ({site}) missing, empty, or non-finite at turn {turn_id} sibling {sibling_index}: {detail}")]
    MissingVisit41Capture {
        turn_id: portia_exo::TurnId,
        sibling_index: usize,
        site: portia_core::coords::LoopSiteCoord,
        detail: String,
    },
    #[error("SQLite trace deck error: {0}")]
    Sqlite(#[from] sqlx::Error),
    #[error("gym I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

impl From<portia_exo::SandboxError> for GymError {
    fn from(err: portia_exo::SandboxError) -> Self {
        Self::ExoHarness(err.into())
    }
}
