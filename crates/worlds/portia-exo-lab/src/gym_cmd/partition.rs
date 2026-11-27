//! Stratified repo-disjoint `Dev-30 ⊥ Blind-83` vault partition (`5`-fold leave-repo-out group CV
//! with `0` shared repos across folds and the `--unseal-blind-83` guard).

use super::error::GymManifestError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

/// Number of leave-repo-out cross-validation folds across `Dev-30` (`Spec 02 §1`).
pub const LEAVE_REPO_OUT_FOLD_COUNT: usize = 5;

/// Default deterministic seed for repo-disjoint `Dev-30 ⊥ Blind-83` partitioning.
pub const DEFAULT_VAULT_SPLIT_SEED: u64 = 42;

#[derive(Deserialize)]
struct SplitAsset {
    schema_version: String,
    seed: u64,
    frozen_deepswe_dev30_sha256: String,
    canary5_task_ids: [String; 5],
    tasks: Vec<SplitEntry>,
}

#[derive(Deserialize)]
struct SplitEntry {
    task_id: String,
    repo_slug: String,
    ecosystem: RepoEcosystem,
    #[serde(flatten)]
    assignment: SplitAssignment,
}

#[derive(Deserialize)]
#[serde(tag = "partition")]
enum SplitAssignment {
    #[serde(rename = "dev30")]
    Dev { cv_fold: usize },
    #[serde(rename = "blind83")]
    Blind,
}

fn split_asset() -> &'static SplitAsset {
    static SPLIT: std::sync::LazyLock<SplitAsset> = std::sync::LazyLock::new(|| {
        let split: SplitAsset = serde_json::from_str(include_str!(
            "../../../../../scripts/inkling_lab/assets/deepswe_113_split.json"
        )).expect("invalid embedded DeepSWE split");
        assert_eq!(split.schema_version, "portia-deepswe-split-v1");
        split
    });
    &SPLIT
}

pub fn all_deepswe_113_task_ids() -> impl ExactSizeIterator<Item = &'static str> {
    split_asset().tasks.iter().map(|entry| entry.task_id.as_str())
}

pub fn canary_5_task_ids() -> [&'static str; 5] {
    split_asset().canary5_task_ids.each_ref().map(String::as_str)
}

pub fn frozen_deepswe_dev30_sha256() -> &'static str {
    &split_asset().frozen_deepswe_dev30_sha256
}

/// Extract the canonical upstream repository slug for a `DeepSWE` `task_id`
/// (e.g. `"happy-dom-abort-pending-body-reads"` -> `"happy-dom"`,
/// `"bandit-incremental-cache-control"` -> `"bandit"`), delegating to the single
/// canonical [`portia_core::RepoSlug::infer_from_task_id`] definition.
#[must_use]
pub fn extract_repo_slug(task_id: &str) -> String {
    portia_core::RepoSlug::infer_from_task_id(task_id).into()
}

/// Ecosystem stratum used for stratified `Dev-30 ⊥ Blind-83` repo group sampling (`Spec 02 §1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RepoEcosystem {
    Python,
    TypeScriptJs,
    Go,
    RustOrSystems,
}

#[must_use]
pub fn classify_repo_ecosystem(repo_slug: &str) -> RepoEcosystem {
    split_asset().tasks.iter()
        .find(|entry| entry.repo_slug == repo_slug)
        .map_or(RepoEcosystem::RustOrSystems, |entry| entry.ecosystem)
}

fn hash_repo_key(seed: u64, repo_slug: &str) -> u64 {
    let mut h = Sha256::new();
    h.update(seed.to_le_bytes());
    h.update(repo_slug.as_bytes());
    let out = h.finalize();
    let mut buf = [0u8; 8];
    buf.copy_from_slice(&out[..8]);
    u64::from_le_bytes(buf)
}

/// Deterministic repo-disjoint `Dev ⊥ Blind` vault split paired with `5`-fold leave-repo-out CV.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepoDisjointVaultPartition {
    pub seed: u64,
    pub dev_task_ids: Vec<String>,
    pub blind_vault_task_ids: Vec<String>,
    pub dev_repo_slugs: BTreeSet<String>,
    pub blind_repo_slugs: BTreeSet<String>,
    /// `dev_folds[fold_idx]` (`0..5`) holds sorted `dev_task_ids` in fold `fold_idx`;
    /// repos across distinct folds are strictly pairwise disjoint.
    pub dev_folds: [Vec<String>; LEAVE_REPO_OUT_FOLD_COUNT],
    pub repo_to_fold: BTreeMap<String, usize>,
}

impl RepoDisjointVaultPartition {
    /// Verify `Dev ⊥ Blind` repo disjointness and pairwise `5`-fold repo disjointness (`0` leaks).
    #[must_use]
    pub fn has_zero_repo_leakage(&self) -> bool {
        if !self.dev_repo_slugs.is_disjoint(&self.blind_repo_slugs) {
            return false;
        }
        let mut fold_repos: [BTreeSet<String>; LEAVE_REPO_OUT_FOLD_COUNT] = Default::default();
        for (fold_idx, fold_tasks) in self.dev_folds.iter().enumerate() {
            for tid in fold_tasks {
                fold_repos[fold_idx].insert(extract_repo_slug(tid));
            }
        }
        for i in 0..LEAVE_REPO_OUT_FOLD_COUNT {
            for j in (i + 1)..LEAVE_REPO_OUT_FOLD_COUNT {
                if !fold_repos[i].is_disjoint(&fold_repos[j]) {
                    return false;
                }
            }
        }
        true
    }

    /// Return `(train_task_ids, val_task_ids)` for leave-repo-out fold `val_fold` (`0..5`).
    #[must_use]
    pub fn leave_repo_out_split(&self, val_fold: usize) -> (Vec<String>, Vec<String>) {
        let clamped = val_fold % LEAVE_REPO_OUT_FOLD_COUNT;
        let mut train = Vec::new();
        for (idx, tasks) in self.dev_folds.iter().enumerate() {
            if idx != clamped {
                train.extend(tasks.iter().cloned());
            }
        }
        train.sort();
        (train, self.dev_folds[clamped].clone())
    }

    /// Gate access to `Blind-83` tasks behind an explicit `--unseal-blind-83` flag.
    pub fn check_blind_vault_guard(
        &self,
        target_task_or_suite: &str,
        is_blind_suite: bool,
        unseal_blind_83: bool,
    ) -> Result<(), GymManifestError> {
        if unseal_blind_83 {
            return Ok(());
        }
        if is_blind_suite
            || self
                .blind_vault_task_ids
                .iter()
                .any(|tid| tid == target_task_or_suite)
        {
            return Err(GymManifestError::BlindVaultSealed {
                target: target_task_or_suite.to_string(),
            });
        }
        Ok(())
    }
}

/// Partition arbitrary task IDs into a repo-disjoint `(Dev, Blind)` split targeting
/// `target_dev_tasks` (`30` on `DeepSWE-113`) and assign `Dev` repos across `5` balanced
/// leave-repo-out folds with zero shared repositories across folds.
#[must_use]
pub fn partition_tasks_leave_repo_out(
    task_ids: &[String],
    target_dev_tasks: usize,
    seed: u64,
) -> RepoDisjointVaultPartition {
    let mut unique_ids: Vec<String> = task_ids
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    unique_ids.sort();
    unique_ids.dedup();

    let mut groups_by_repo: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for tid in &unique_ids {
        groups_by_repo
            .entry(extract_repo_slug(tid))
            .or_default()
            .push(tid.clone());
    }

    let canary_repos: BTreeSet<String> = canary_5_task_ids()
        .iter()
        .map(|id| extract_repo_slug(id))
        .collect();

    // Order candidate repo groups round-robin across ecosystem strata for stratified representation.
    let mut by_stratum: BTreeMap<RepoEcosystem, Vec<(u64, String, Vec<String>)>> = BTreeMap::new();
    let mut pinned_dev_repos: Vec<(String, Vec<String>)> = Vec::new();

    for (repo, tasks) in groups_by_repo {
        if canary_repos.contains(&repo) && tasks.len() <= target_dev_tasks {
            pinned_dev_repos.push((repo, tasks));
        } else {
            let eco = classify_repo_ecosystem(&repo);
            let h = hash_repo_key(seed, &repo);
            by_stratum.entry(eco).or_default().push((h, repo, tasks));
        }
    }
    for vec in by_stratum.values_mut() {
        vec.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    }

    let mut ordered_candidates: Vec<(String, Vec<String>)> = Vec::new();
    let strata = [
        RepoEcosystem::Python,
        RepoEcosystem::TypeScriptJs,
        RepoEcosystem::Go,
        RepoEcosystem::RustOrSystems,
    ];
    let mut cursor = 0usize;
    loop {
        let mut pushed_any = false;
        for eco in strata {
            if let Some(list) = by_stratum.get(&eco) {
                if let Some((_, repo, tasks)) = list.get(cursor) {
                    ordered_candidates.push((repo.clone(), tasks.clone()));
                    pushed_any = true;
                }
            }
        }
        if !pushed_any {
            break;
        }
        cursor += 1;
    }

    let mut dev_groups: Vec<(String, Vec<String>)> = Vec::new();
    let mut blind_groups: Vec<(String, Vec<String>)> = Vec::new();
    let mut current_dev_count = 0usize;

    for (repo, tasks) in pinned_dev_repos {
        if current_dev_count + tasks.len() <= target_dev_tasks {
            current_dev_count += tasks.len();
            dev_groups.push((repo, tasks));
        } else {
            blind_groups.push((repo, tasks));
        }
    }

    for (repo, tasks) in ordered_candidates {
        if current_dev_count + tasks.len() <= target_dev_tasks {
            current_dev_count += tasks.len();
            dev_groups.push((repo, tasks));
        } else {
            blind_groups.push((repo, tasks));
        }
    }

    // Assign `dev_groups` across `5` leave-repo-out folds via largest-group-first min-load packing
    // so every repo stays intact inside a single fold and fold task counts remain balanced.
    let mut fold_packing = dev_groups.clone();
    fold_packing.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));

    let mut dev_folds: [Vec<String>; LEAVE_REPO_OUT_FOLD_COUNT] = Default::default();
    let mut fold_loads = [0usize; LEAVE_REPO_OUT_FOLD_COUNT];
    let mut repo_to_fold = BTreeMap::new();

    for (repo, tasks) in fold_packing {
        let best_fold = (0..LEAVE_REPO_OUT_FOLD_COUNT)
            .min_by_key(|&f| (fold_loads[f], f))
            .unwrap_or(0);
        fold_loads[best_fold] += tasks.len();
        repo_to_fold.insert(repo, best_fold);
        dev_folds[best_fold].extend(tasks);
    }
    for fold_vec in &mut dev_folds {
        fold_vec.sort();
    }

    let mut dev_task_ids = Vec::new();
    let mut dev_repo_slugs = BTreeSet::new();
    for (repo, tasks) in dev_groups {
        dev_repo_slugs.insert(repo);
        dev_task_ids.extend(tasks);
    }
    dev_task_ids.sort();

    let mut blind_vault_task_ids = Vec::new();
    let mut blind_repo_slugs = BTreeSet::new();
    for (repo, tasks) in blind_groups {
        blind_repo_slugs.insert(repo);
        blind_vault_task_ids.extend(tasks);
    }
    blind_vault_task_ids.sort();

    RepoDisjointVaultPartition {
        seed,
        dev_task_ids,
        blind_vault_task_ids,
        dev_repo_slugs,
        blind_repo_slugs,
        dev_folds,
        repo_to_fold,
    }
}

/// Canonical repo-disjoint `Dev-30 ⊥ Blind-83` vault partition over all `113` `DeepSWE v1.1` tasks.
#[must_use]
pub fn canonical_deepswe_113_vault() -> RepoDisjointVaultPartition {
    let asset = split_asset();
    let mut vault = RepoDisjointVaultPartition {
        seed: asset.seed,
        dev_task_ids: Vec::new(),
        blind_vault_task_ids: Vec::new(),
        dev_repo_slugs: BTreeSet::new(),
        blind_repo_slugs: BTreeSet::new(),
        dev_folds: Default::default(),
        repo_to_fold: BTreeMap::new(),
    };
    for entry in &asset.tasks {
        match entry.assignment {
            SplitAssignment::Dev { cv_fold } => {
                vault.dev_task_ids.push(entry.task_id.clone());
                vault.dev_repo_slugs.insert(entry.repo_slug.clone());
                vault.dev_folds[cv_fold].push(entry.task_id.clone());
                vault.repo_to_fold.insert(entry.repo_slug.clone(), cv_fold);
            }
            SplitAssignment::Blind => {
                vault.blind_vault_task_ids.push(entry.task_id.clone());
                vault.blind_repo_slugs.insert(entry.repo_slug.clone());
            }
        }
    }
    vault
}
