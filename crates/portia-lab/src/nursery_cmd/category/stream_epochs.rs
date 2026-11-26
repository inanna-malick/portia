//! Open-ended lazy `ChoiceTape` generator stream with live mid-stream `--watch-cartridge` hot-reload
//! into immutable per-epoch time-capsule directories (`epochs/epoch_NNNN_<sha8>/`, `Brick 2B5`).

use anyhow::Result;
use portia_nursery::category::{CategoryDomainKind, CategoryPartition, TwinOutcomeClass, TwinPairVerdict};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const EPOCH_MANIFEST_SCHEMA_VERSION: &str = "portia-category-epoch-v1";

/// Configuration for open-ended streaming evaluation with live cartridge hot-reload (`0` GPU model reload).
#[derive(Debug, Clone)]
pub struct EpochStreamConfig {
    pub run_dir: PathBuf,
    pub seed: u64,
    pub partition: CategoryPartition,
    pub domain: Option<CategoryDomainKind>,
    pub use_independent_renderer: bool,
    pub max_items: Option<usize>,
    pub watch_cartridge: Option<PathBuf>,
    pub max_anchor_replays_per_epoch: usize,
}

/// Summary of immediate parent-epoch anchor seed replays (`FAIL -> PASS` & regression check) on epoch bump.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpochAnchorDeltaSummary {
    pub replayed_anchors: usize,
    pub fail_to_pass: usize,
    pub pass_to_fail_regressions: usize,
    pub pass_to_pass: usize,
    pub fail_to_fail: usize,
}

/// Persisted inside `<run_dir>/epochs/epoch_NNNN_<sha8>/epoch_manifest.json` alongside `cartridge_snapshot.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpochManifest {
    pub schema_version: String,
    pub epoch_index: usize,
    pub epoch_dir_name: String,
    pub cartridge_sha256: Option<String>,
    pub lowered_plan_sha256: Option<String>,
    pub model_compatibility_family: String,
    pub git_sha: Option<String>,
    pub parent_epoch_index: Option<usize>,
    pub started_at_utc: String,
}

/// Appended unbuffered to `<run_dir>/stream_index.jsonl` on each epoch transition / completion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpochTransitionRecord {
    pub epoch_index: usize,
    pub epoch_dir_name: String,
    pub cartridge_sha256: Option<String>,
    pub anchor_delta: Option<EpochAnchorDeltaSummary>,
    pub fresh_twins_evaluated: usize,
    pub fresh_both_correct: usize,
}

/// Trait abstracting warm-worker twin evaluation & millisecond `mount_banks` hot-swap so offline
/// `< 2s` unit/proptests verify per-epoch directory creation, `current` symlink updates,
/// `cartridge_snapshot.json` freezing, and `anchor_replay.jsonl` without requiring a GPU.
pub trait LiveTwinEpochExecutor {
    fn model_family_id(&self) -> &str;
    fn hot_mount_cartridge(&mut self, cartridge_json_path: &Path, expected_sha256: &str) -> Result<()>;
    fn evaluate_twin_seed(&mut self, root_seed: u64, pair_idx: usize) -> Result<(TwinOutcomeClass, TwinPairVerdict)>;
}

/// Stream lazy generated `TwinPair`s (`0, 1, 2, ...` up to optional `max_items`), polling
/// `watch_cartridge` SHA-256 between items to roll cleanly into `epochs/epoch_NNNN_<sha8>/`
/// (`epoch_manifest.json`, `cartridge_snapshot.json`, `anchor_replay.jsonl`, `results.jsonl`,
/// `failures.jsonl`, `xrays/`, and `<run_dir>/current` symlink).
pub fn run_unbounded_category_epoch_stream<E: LiveTwinEpochExecutor>(
    _config: &EpochStreamConfig,
    _executor: &mut E,
) -> Result<Vec<EpochTransitionRecord>> {
    todo!("Brick 2B5: unbounded ChoiceTape stream + atomic per-epoch directory hot-reload & anchor replay")
}
