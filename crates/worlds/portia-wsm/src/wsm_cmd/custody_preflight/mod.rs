//! Fail-closed pre-flight verification before invoking untouched external WSM benchmark scorers
//! (`wsm_cmd::custody_preflight`, `Brick 2B6`).

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use uuid::Uuid;
use walkdir::WalkDir;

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
    #[serde(alias = "row_a2_register_mux", alias = "row_a2_fixed_tensor_mux")]
    RowA2BranchlessRuntimeMux,
    RowBLarkSpanCartridge,
}

impl WsmEvalRowKind {
    /// Alias matching `Brick 2C6a` fixed-tensor runtime multiplexer terminology.
    #[allow(non_upper_case_globals)]
    pub const RowA2FixedTensorMux: Self = Self::RowA2BranchlessRuntimeMux;
}

/// Type alias matching `WsmRowKind` references in `Brick 2C` specs.
pub type WsmRowKind = WsmEvalRowKind;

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

#[derive(Clone)]
pub(crate) struct PreflightArmRegistration {
    pub(crate) wsm_repo_dir: PathBuf,
    pub(crate) wsm_scripts_sha256: String,
    pub(crate) checkpoint_dir: PathBuf,
    pub(crate) custody_root: PathBuf,
    pub(crate) arm_slug: String,
}

fn preflight_checkpoint_registry() -> &'static Mutex<BTreeMap<PathBuf, PreflightArmRegistration>> {
    static REGISTRY: OnceLock<Mutex<BTreeMap<PathBuf, PreflightArmRegistration>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(BTreeMap::new()))
}

pub(crate) fn lookup_preflight_registration(
    isolated_arm_dir: &Path,
) -> Option<PreflightArmRegistration> {
    let guard = preflight_checkpoint_registry().lock().ok()?;
    guard.get(isolated_arm_dir).cloned().or_else(|| {
        let canon = fs::canonicalize(isolated_arm_dir).ok()?;
        guard.get(&canon).cloned()
    })
}

pub(crate) fn lookup_preflight_checkpoint_dir(isolated_arm_dir: &Path) -> Option<PathBuf> {
    lookup_preflight_registration(isolated_arm_dir).map(|r| r.checkpoint_dir)
}

pub(crate) fn lookup_preflight_custody_root(isolated_arm_dir: &Path) -> Option<PathBuf> {
    lookup_preflight_registration(isolated_arm_dir).map(|r| r.custody_root)
}

fn record_preflight_arm_paths(
    isolated_arm_dir: &Path,
    wsm_repo_dir: &Path,
    wsm_scripts_sha256: String,
    checkpoint_dir: &Path,
    custody_root: &Path,
    arm_slug: &str,
) {
    let resolved_wsm =
        fs::canonicalize(wsm_repo_dir).unwrap_or_else(|_| wsm_repo_dir.to_path_buf());
    let resolved_ckpt =
        fs::canonicalize(checkpoint_dir).unwrap_or_else(|_| checkpoint_dir.to_path_buf());
    let resolved_custody =
        fs::canonicalize(custody_root).unwrap_or_else(|_| custody_root.to_path_buf());
    let reg = PreflightArmRegistration {
        wsm_repo_dir: resolved_wsm,
        wsm_scripts_sha256,
        checkpoint_dir: resolved_ckpt,
        custody_root: resolved_custody,
        arm_slug: arm_slug.to_string(),
    };
    if let Ok(mut guard) = preflight_checkpoint_registry().lock() {
        guard.insert(isolated_arm_dir.to_path_buf(), reg.clone());
        if let Ok(canon_arm) = fs::canonicalize(isolated_arm_dir) {
            guard.insert(canon_arm, reg);
        }
    }
}

/// Validate that `candidate` resolves strictly inside `custody_root` (`0` `..` or symlink escapes!).
pub(crate) fn validate_path_inside_custody_root(
    custody_root: &Path,
    candidate: &Path,
    label: &str,
    must_exist: bool,
) -> Result<PathBuf> {
    let root_meta = fs::metadata(custody_root).with_context(|| {
        format!(
            "custody_root does not exist while validating {label}: {}",
            custody_root.display()
        )
    })?;
    ensure!(
        root_meta.is_dir(),
        "custody_root is not a directory: {}",
        custody_root.display()
    );
    let canon_root = fs::canonicalize(custody_root).with_context(|| {
        format!(
            "failed canonicalizing custody_root {}",
            custody_root.display()
        )
    })?;

    if must_exist {
        let target_meta = fs::metadata(candidate).with_context(|| {
            format!(
                "{label} does not exist or is a broken symlink: {}",
                candidate.display()
            )
        })?;
        ensure!(
            target_meta.is_file(),
            "{label} must be an existing regular file inside custody_root: {}",
            candidate.display()
        );
        let canon_target = fs::canonicalize(candidate)
            .with_context(|| format!("failed canonicalizing {label} {}", candidate.display()))?;
        ensure!(
            canon_target.starts_with(&canon_root) && canon_target != canon_root,
            "custody boundary violation: {label} ({}) resolves outside custody_root ({})",
            canon_target.display(),
            canon_root.display()
        );
        return Ok(canon_target);
    }

    ensure!(
        !candidate.as_os_str().is_empty() && candidate.file_name().is_some(),
        "{label} must specify a file path inside custody_root: {}",
        candidate.display()
    );
    for comp in candidate.components() {
        ensure!(
            !matches!(comp, Component::ParentDir),
            "custody boundary violation: {label} must not contain '..' parent traversal: {}",
            candidate.display()
        );
    }
    ensure!(
        candidate.symlink_metadata().is_err(),
        "non-resuming custody violation: {label} already exists at {}",
        candidate.display()
    );

    let mut existing_ancestor: Option<&Path> = None;
    for anc in candidate.ancestors().skip(1) {
        if anc.as_os_str().is_empty() {
            break;
        }
        if anc.exists() {
            existing_ancestor = Some(anc);
            break;
        }
    }
    let anc = existing_ancestor.ok_or_else(|| {
        anyhow::anyhow!(
            "custody boundary violation: {label} ({}) shares no existing ancestor with custody_root ({})",
            candidate.display(),
            canon_root.display()
        )
    })?;
    let canon_anc = fs::canonicalize(anc).with_context(|| {
        format!(
            "failed canonicalizing existing ancestor {} for {label}",
            anc.display()
        )
    })?;
    let rel_tail = candidate.strip_prefix(anc).with_context(|| {
        format!(
            "failed stripping ancestor {} from {}",
            anc.display(),
            candidate.display()
        )
    })?;
    for comp in rel_tail.components() {
        ensure!(
            matches!(comp, Component::Normal(_)),
            "custody boundary violation: invalid relative segment in {label}: {}",
            candidate.display()
        );
    }
    let resolved = canon_anc.join(rel_tail);
    ensure!(
        resolved.starts_with(&canon_root) && resolved != canon_root,
        "custody boundary violation: {label} ({}) resolves outside custody_root ({})",
        resolved.display(),
        canon_root.display()
    );
    ensure!(
        resolved.symlink_metadata().is_err(),
        "non-resuming custody violation: {label} already exists at {}",
        resolved.display()
    );
    Ok(resolved)
}

pub(crate) const fn suite_slug(suite: WsmSuiteKind) -> &'static str {
    match suite {
        WsmSuiteKind::TopicFenceMath => "topic_fence_math",
        WsmSuiteKind::TopicFenceMl => "topic_fence_ml",
        WsmSuiteKind::IfEvalOdd299 => "if_eval_odd299",
        WsmSuiteKind::IfEvalAll541 => "if_eval_all541",
        WsmSuiteKind::Bbh27 => "bbh27",
        WsmSuiteKind::BbhCompose => "bbh_compose",
        WsmSuiteKind::GsmTest => "gsm_test",
        WsmSuiteKind::GsmHard => "gsm_hard",
    }
}

pub(crate) const fn expected_suite_item_count(suite: WsmSuiteKind) -> usize {
    match suite {
        WsmSuiteKind::TopicFenceMath | WsmSuiteKind::TopicFenceMl => 1940,
        WsmSuiteKind::IfEvalOdd299 => 299,
        WsmSuiteKind::IfEvalAll541 => 541,
        WsmSuiteKind::Bbh27 => 6511,
        WsmSuiteKind::BbhCompose => 45,
        WsmSuiteKind::GsmTest | WsmSuiteKind::GsmHard => 1319,
    }
}

pub(crate) fn parse_wsm_suite_kind(raw: &str) -> Result<WsmSuiteKind> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "topic_fence_math" | "topic_math" => Ok(WsmSuiteKind::TopicFenceMath),
        "topic_fence_ml" | "topic_ml" => Ok(WsmSuiteKind::TopicFenceMl),
        "if_eval_odd299" | "ifeval_odd299" | "ifeval_odd_299" | "if_eval_odd_299" => {
            Ok(WsmSuiteKind::IfEvalOdd299)
        }
        "if_eval_all541" | "ifeval_all541" | "ifeval_all_541" | "if_eval_all_541" => {
            Ok(WsmSuiteKind::IfEvalAll541)
        }
        "bbh27" | "bbh_27" => Ok(WsmSuiteKind::Bbh27),
        "bbh_compose" | "compose" => Ok(WsmSuiteKind::BbhCompose),
        "gsm_test" | "gsm8k_test" => Ok(WsmSuiteKind::GsmTest),
        "gsm_hard" | "gsm8k_hard" => Ok(WsmSuiteKind::GsmHard),
        other => bail!(
            "unrecognized WSM suite {other:?}; expected topic_fence_math, topic_fence_ml, if_eval_odd299, if_eval_all541, bbh27, bbh_compose, gsm_test, or gsm_hard"
        ),
    }
}

pub(crate) fn parse_wsm_eval_row_kind(raw: &str) -> Result<WsmEvalRowKind> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "row_a1_static_checkpoint" | "row_a1" | "a1" => Ok(WsmEvalRowKind::RowA1StaticCheckpoint),
        "row_a2_branchless_runtime_mux"
        | "row_a2_register_mux"
        | "row_a2_fixed_tensor_mux"
        | "fixed_tensor_mux"
        | "row_a2"
        | "a2" => Ok(WsmEvalRowKind::RowA2BranchlessRuntimeMux),
        "row_b_lark_span_cartridge" | "row_b" | "b" => Ok(WsmEvalRowKind::RowBLarkSpanCartridge),
        other => bail!(
            "unrecognized WSM row_kind {other:?}; expected row_a1_static_checkpoint, row_a2_branchless_runtime_mux, or row_b_lark_span_cartridge"
        ),
    }
}

fn validate_safe_slug(label: &str, value: &str) -> Result<()> {
    let trimmed = value.trim();
    ensure!(
        !trimmed.is_empty() && trimmed == value,
        "{label} must be non-empty without surrounding whitespace: {value:?}"
    );
    let mut comps = Path::new(trimmed).components();
    ensure!(
        matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none(),
        "{label} must be a single normal path segment: {value:?}"
    );
    Ok(())
}

/// Verify checkpoint/bundle provenance, recursive submodule hook count (`== 0` for `RowA1`),
/// non-resuming output isolation (`!out.exists()`, `!.partial.exists()`), and `topic_fence`
/// plain-mode `res/` asset staging without reading held-out item text into memory.
///
/// Accepts either a git repository (`resolve_wsm_git_head`) or a data-only WSM directory whose
/// suite dataset file(s) resolve cleanly (`wsm_repo_git_head = "dataset-sha256:<hex>"`).
pub fn preflight_untouched_wsm_runner(
    wsm_repo_dir: &Path,
    checkpoint_dir: &Path,
    custody_root: &Path,
    campaign_id: &str,
    arm_slug: &str,
    suite: WsmSuiteKind,
    row_kind: WsmEvalRowKind,
) -> Result<CustodyPreflightReceipt> {
    let dataset_sha256 = compute_suite_dataset_sha256(wsm_repo_dir, suite)?;
    let wsm_repo_git_head = match resolve_wsm_git_head(wsm_repo_dir) {
        Ok(head) => head,
        Err(git_err) => match &dataset_sha256 {
            Some(dsha) => format!("dataset-sha256:{dsha}"),
            None => return Err(git_err),
        },
    };
    let wsm_scripts_sha256 = compute_wsm_runner_scripts_sha256(wsm_repo_dir)?;
    let checkpoint_or_bundle_sha256 = compute_checkpoint_bundle_sha256(checkpoint_dir)?;
    let (recursive_hook_count, has_custom_logits_processor) =
        inspect_checkpoint_hooks(checkpoint_dir)?;

    if row_kind == WsmEvalRowKind::RowA1StaticCheckpoint {
        ensure!(
            recursive_hook_count == 0,
            "RowA1StaticCheckpoint forbids submodule hooks, found recursive_hook_count={recursive_hook_count} in {}",
            checkpoint_dir.display()
        );
        ensure!(
            !has_custom_logits_processor,
            "RowA1StaticCheckpoint forbids custom logits processors / auto_map hooks in {}",
            checkpoint_dir.display()
        );
    }

    let isolated_arm_dir = allocate_sealed_arm_dir(custody_root, campaign_id, arm_slug, suite)?;

    if matches!(
        suite,
        WsmSuiteKind::TopicFenceMath | WsmSuiteKind::TopicFenceMl
    ) {
        stage_topic_fence_assets(wsm_repo_dir, &isolated_arm_dir, suite)?;
    }

    record_preflight_arm_paths(
        &isolated_arm_dir,
        wsm_repo_dir,
        wsm_scripts_sha256,
        checkpoint_dir,
        custody_root,
        arm_slug,
    );

    Ok(CustodyPreflightReceipt {
        suite,
        row_kind,
        wsm_repo_git_head,
        checkpoint_or_bundle_sha256,
        recursive_hook_count,
        has_custom_logits_processor,
        isolated_arm_dir,
        preflight_ok: true,
    })
}

mod git_head;
pub(crate) use git_head::resolve_wsm_git_head;
mod fingerprint;
pub use fingerprint::compute_suite_dataset_sha256;
pub(crate) use fingerprint::compute_wsm_runner_scripts_sha256;
use fingerprint::{
    compute_checkpoint_bundle_sha256, inspect_checkpoint_hooks,
    parse_python_json_allowing_nonfinite,
};
mod vault;
use vault::{allocate_sealed_arm_dir, stage_topic_fence_assets};

#[cfg(test)]
mod tests;
