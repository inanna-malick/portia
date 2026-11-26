//! Fail-closed pre-flight verification before invoking untouched external WSM benchmark scorers
//! (`wsm_cmd::custody_preflight`, `Brick 2B6`).

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// External WSM benchmark suite target (`0` raw prompt/item reads permitted!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WsmSuiteKind {
    TopicFenceMath,
    TopicFenceMl,
    IfEvalOdd299,
    IfEvalAll541,
    Bbh27,
    BbhCompose,
    GsmTest,
    GsmHard,
}

/// Experimental row regime (strictly non-pooled in aggregate reports!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WsmEvalRowKind {
    RowA1StaticCheckpoint,
    RowA2BranchlessRuntimeMux,
    RowBLarkSpanCartridge,
}

/// Cryptographic & isolation preflight receipt verified prior to external scorer launch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustodyPreflightReceipt {
    pub suite: WsmSuiteKind,
    pub row_kind: WsmEvalRowKind,
    pub wsm_repo_git_head: String,
    pub checkpoint_or_bundle_sha256: String,
    pub recursive_hook_count: usize,
    pub has_custom_logits_processor: bool,
    pub isolated_arm_dir: PathBuf,
    pub preflight_ok: bool,
}

/// Verify checkpoint/bundle provenance, recursive submodule hook count (`== 0` for `RowA1`),
/// non-resuming `0700` output isolation (`!out.exists()`, `!.partial.exists()`), and `topic_fence`
/// plain-mode `res/` asset staging without touching any held-out `.json`/`.jsonl` test data!
pub fn preflight_untouched_wsm_runner(
    _wsm_repo_dir: &Path,
    _checkpoint_dir: &Path,
    _custody_root: &Path,
    _campaign_id: &str,
    _arm_slug: &str,
    _suite: WsmSuiteKind,
    _row_kind: WsmEvalRowKind,
) -> Result<CustodyPreflightReceipt> {
    todo!("Brick 2B6: untouched WSM scorer preflight & 0700 non-resuming dir allocation")
}
