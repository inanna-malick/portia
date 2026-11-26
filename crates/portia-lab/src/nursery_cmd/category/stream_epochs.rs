//! Open-ended lazy `ChoiceTape` generator stream with live mid-stream `--watch-cartridge` hot-reload
//! into immutable per-epoch time-capsule directories (`epochs/epoch_NNNN_<sha8>/`, `Brick 2B5`).

use crate::nursery_cmd::category::INDEPENDENT_AUTHOR_RENDERER_ID;
use anyhow::{Context, Result};
use portia_nursery::category::{
    generate_discourse_twin_pair, generate_reduction_twin_pair, CategoryDomainKind,
    CategoryPartition, DiscourseTwinRecipe, LatentRootId, ReductionTwinRecipe, TwinOutcomeClass,
    TwinPair, TwinPairVerdict,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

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

#[derive(Debug, Serialize, Deserialize)]
struct AnchorReplayRecord {
    epoch_index: usize,
    parent_epoch_index: usize,
    seed: u64,
    pair_idx: usize,
    parent_outcome: TwinOutcomeClass,
    new_outcome: TwinOutcomeClass,
    transition: &'static str,
    verdict: TwinPairVerdict,
}

#[derive(Debug, Serialize, Deserialize)]
struct StreamedTwinResultRecord<'a> {
    epoch_index: usize,
    pair_idx: usize,
    seed: u64,
    partition: CategoryPartition,
    domain: CategoryDomainKind,
    renderer_id: &'a str,
    held_constant_digest: String,
    outcome_class: TwinOutcomeClass,
    verdict: TwinPairVerdict,
}

struct ActiveEpochCapsule {
    epoch_index: usize,
    epoch_dir_name: String,
    cartridge_sha256: Option<String>,
    anchor_delta: Option<EpochAnchorDeltaSummary>,
    results_file: File,
    failures_file: File,
    fresh_twins_evaluated: usize,
    fresh_both_correct: usize,
    fresh_outcomes: Vec<(usize, TwinOutcomeClass)>,
    replayed_outcomes: Vec<(usize, TwinOutcomeClass)>,
}

impl ActiveEpochCapsule {
    fn into_transition_record_and_anchors(
        self,
    ) -> (EpochTransitionRecord, Vec<(usize, TwinOutcomeClass)>) {
        let mut seen = BTreeSet::new();
        let mut anchors = Vec::with_capacity(self.fresh_outcomes.len() + self.replayed_outcomes.len());
        for (pair_idx, outcome) in self
            .fresh_outcomes
            .into_iter()
            .chain(self.replayed_outcomes)
        {
            if seen.insert(pair_idx) {
                anchors.push((pair_idx, outcome));
            }
        }
        let rec = EpochTransitionRecord {
            epoch_index: self.epoch_index,
            epoch_dir_name: self.epoch_dir_name,
            cartridge_sha256: self.cartridge_sha256,
            anchor_delta: self.anchor_delta,
            fresh_twins_evaluated: self.fresh_twins_evaluated,
            fresh_both_correct: self.fresh_both_correct,
        };
        (rec, anchors)
    }
}

fn lazy_twin(config: &EpochStreamConfig, pair_idx: usize) -> TwinPair {
    let domain = config.domain.unwrap_or(if pair_idx.is_multiple_of(2) {
        CategoryDomainKind::Discourse
    } else {
        CategoryDomainKind::Reduction
    });
    let root_id = LatentRootId {
        partition: config.partition,
        domain,
        root_seed: config.seed,
        root_index: pair_idx as u64,
    };
    match domain {
        CategoryDomainKind::Discourse => {
            let recipe = DiscourseTwinRecipe::ALL[pair_idx % DiscourseTwinRecipe::ALL.len()];
            generate_discourse_twin_pair(root_id, recipe)
        }
        CategoryDomainKind::Reduction => {
            let recipe = ReductionTwinRecipe::ALL[pair_idx % ReductionTwinRecipe::ALL.len()];
            generate_reduction_twin_pair(root_id, recipe)
        }
    }
}

fn read_sha256(path: &Path) -> Result<(Vec<u8>, String)> {
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read watched cartridge {}", path.display()))?;
    let sha = hex::encode(Sha256::digest(&bytes));
    Ok((bytes, sha))
}

fn extract_lowered_plan_sha256(raw_bytes: &[u8]) -> Option<String> {
    let val: serde_json::Value = serde_json::from_slice(raw_bytes).ok()?;
    val.get("lowered_plan_sha256")
        .or_else(|| val.get("plan_sha256"))
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
}

fn resolve_head_git_sha(start_dir: &Path) -> Option<String> {
    let repo = gix::discover(start_dir).ok()?;
    let mut head = repo.head().ok()?;
    let id = head.try_peel_to_id().ok()??;
    Some(id.to_string())
}

fn format_now_utc_rfc3339() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hh = rem / 3_600;
    let mm = (rem % 3_600) / 60;
    let ss = rem % 60;
    // Howard Hinnant civil-from-days algorithm (exact proleptic Gregorian UTC):
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        y += 1;
    }
    format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z")
}

fn append_jsonl_unbuffered<T: Serialize>(file: &mut File, record: &T, label: &str) -> Result<()> {
    let line = serde_json::to_string(record)
        .with_context(|| format!("failed to serialize {label} JSONL line"))?;
    writeln!(file, "{line}").with_context(|| format!("failed to write {label} JSONL line"))?;
    file.flush()
        .with_context(|| format!("failed to flush {label} JSONL line"))?;
    Ok(())
}

fn flip_current(run_dir: &Path, epoch_dir_name: &str, epoch_index: usize) -> Result<()> {
    let rel_target = Path::new("epochs").join(epoch_dir_name);
    let tmp_link = run_dir.join(format!(".current.tmp.{}.{epoch_index}", std::process::id()));
    if tmp_link.symlink_metadata().is_ok() {
        let _ = fs::remove_file(&tmp_link);
    }
    std::os::unix::fs::symlink(&rel_target, &tmp_link)
        .with_context(|| format!("failed to stage temp symlink {}", tmp_link.display()))?;
    let current_link = run_dir.join("current");
    fs::rename(&tmp_link, &current_link).with_context(|| {
        format!(
            "failed to atomically flip {} -> {}",
            tmp_link.display(),
            current_link.display()
        )
    })?;
    Ok(())
}

fn select_balanced_parent_anchors(
    parent_anchors: &[(usize, TwinOutcomeClass)],
    budget: usize,
) -> Vec<(usize, TwinOutcomeClass)> {
    if budget == 0 || parent_anchors.is_empty() {
        return Vec::new();
    }
    let failed: Vec<(usize, TwinOutcomeClass)> = parent_anchors
        .iter()
        .copied()
        .filter(|(_, c)| *c != TwinOutcomeClass::BothCorrect)
        .collect();
    let passed: Vec<(usize, TwinOutcomeClass)> = parent_anchors
        .iter()
        .copied()
        .filter(|(_, c)| *c == TwinOutcomeClass::BothCorrect)
        .collect();

    let fail_quota = budget.div_ceil(2);
    let pass_quota = budget / 2;
    let take_fail = failed.len().min(fail_quota);
    let take_pass = passed.len().min(pass_quota);

    let mut chosen = Vec::with_capacity(budget.min(parent_anchors.len()));
    chosen.extend_from_slice(&failed[..take_fail]);
    chosen.extend_from_slice(&passed[..take_pass]);

    let mut rem = budget.saturating_sub(chosen.len());
    if rem > 0 && take_fail < failed.len() {
        let extra = rem.min(failed.len() - take_fail);
        chosen.extend_from_slice(&failed[take_fail..take_fail + extra]);
        rem -= extra;
    }
    if rem > 0 && take_pass < passed.len() {
        let extra = rem.min(passed.len() - take_pass);
        chosen.extend_from_slice(&passed[take_pass..take_pass + extra]);
    }
    chosen.sort_by_key(|(pair_idx, _)| *pair_idx);
    chosen
}

fn replay_anchors<E: LiveTwinEpochExecutor>(
    executor: &mut E,
    seed: u64,
    epoch_index: usize,
    parent_epoch_index: usize,
    parent_anchors: &[(usize, TwinOutcomeClass)],
    budget: usize,
    anchor_file: &mut File,
) -> Result<(EpochAnchorDeltaSummary, Vec<(usize, TwinOutcomeClass)>)> {
    let selected = select_balanced_parent_anchors(parent_anchors, budget);
    let mut summary = EpochAnchorDeltaSummary {
        replayed_anchors: selected.len(),
        fail_to_pass: 0,
        pass_to_fail_regressions: 0,
        pass_to_pass: 0,
        fail_to_fail: 0,
    };
    let mut replayed_outcomes = Vec::with_capacity(selected.len());

    for (pair_idx, parent_outcome) in selected {
        let (new_outcome, verdict) = executor.evaluate_twin_seed(seed, pair_idx)?;
        let was_pass = parent_outcome == TwinOutcomeClass::BothCorrect;
        let now_pass = new_outcome == TwinOutcomeClass::BothCorrect;
        let transition = match (was_pass, now_pass) {
            (false, true) => {
                summary.fail_to_pass += 1;
                "fail_to_pass"
            }
            (true, false) => {
                summary.pass_to_fail_regressions += 1;
                "pass_to_fail"
            }
            (true, true) => {
                summary.pass_to_pass += 1;
                "pass_to_pass"
            }
            (false, false) => {
                summary.fail_to_fail += 1;
                "fail_to_fail"
            }
        };
        let row = AnchorReplayRecord {
            epoch_index,
            parent_epoch_index,
            seed,
            pair_idx,
            parent_outcome,
            new_outcome,
            transition,
            verdict,
        };
        append_jsonl_unbuffered(anchor_file, &row, "anchor_replay")?;
        replayed_outcomes.push((pair_idx, new_outcome));
    }

    Ok((summary, replayed_outcomes))
}

fn open_epoch<E: LiveTwinEpochExecutor>(
    config: &EpochStreamConfig,
    executor: &mut E,
    epoch_index: usize,
    parent_epoch_index: Option<usize>,
    parent_anchors: &[(usize, TwinOutcomeClass)],
    cartridge_payload: Option<(Vec<u8>, String)>,
    git_sha: Option<String>,
) -> Result<ActiveEpochCapsule> {
    let (epoch_dir_name, cartridge_sha256, lowered_plan_sha256, snapshot_bytes) =
        match cartridge_payload {
            Some((raw_bytes, sha256)) => {
                let dir_name = format!("epoch_{epoch_index:04}_{}", &sha256[..8]);
                let plan_sha = extract_lowered_plan_sha256(&raw_bytes);
                (dir_name, Some(sha256), plan_sha, Some(raw_bytes))
            }
            None => (
                format!("epoch_{epoch_index:04}_stock000"),
                None,
                None,
                None,
            ),
        };

    let epoch_dir = config.run_dir.join("epochs").join(&epoch_dir_name);
    fs::create_dir_all(epoch_dir.join("xrays"))
        .with_context(|| format!("failed to create {}/xrays", epoch_dir.display()))?;

    if let (Some(bytes), Some(ref sha)) = (snapshot_bytes, &cartridge_sha256) {
        let snapshot_path = epoch_dir.join("cartridge_snapshot.json");
        let mut snap_file = File::create(&snapshot_path)
            .with_context(|| format!("failed to create {}", snapshot_path.display()))?;
        snap_file
            .write_all(&bytes)
            .with_context(|| format!("failed to write {}", snapshot_path.display()))?;
        snap_file
            .sync_all()
            .with_context(|| format!("failed to fsync {}", snapshot_path.display()))?;
        executor.hot_mount_cartridge(&snapshot_path, sha)?;
    }

    let manifest = EpochManifest {
        schema_version: EPOCH_MANIFEST_SCHEMA_VERSION.to_owned(),
        epoch_index,
        epoch_dir_name: epoch_dir_name.clone(),
        cartridge_sha256: cartridge_sha256.clone(),
        lowered_plan_sha256,
        model_compatibility_family: executor.model_family_id().to_owned(),
        git_sha,
        parent_epoch_index,
        started_at_utc: format_now_utc_rfc3339(),
    };
    let manifest_path = epoch_dir.join("epoch_manifest.json");
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    let mut manifest_file = File::create(&manifest_path)
        .with_context(|| format!("failed to create {}", manifest_path.display()))?;
    manifest_file.write_all(&manifest_bytes)?;
    manifest_file.sync_all()?;

    let mut anchor_file = File::create(epoch_dir.join("anchor_replay.jsonl"))?;
    let results_file = File::create(epoch_dir.join("results.jsonl"))?;
    let failures_file = File::create(epoch_dir.join("failures.jsonl"))?;

    flip_current(&config.run_dir, &epoch_dir_name, epoch_index)?;

    let (anchor_delta, replayed_outcomes) = if let Some(parent_idx) = parent_epoch_index {
        let (summary, replayed) = replay_anchors(
            executor,
            config.seed,
            epoch_index,
            parent_idx,
            parent_anchors,
            config.max_anchor_replays_per_epoch,
            &mut anchor_file,
        )?;
        (Some(summary), replayed)
    } else {
        (None, Vec::new())
    };

    Ok(ActiveEpochCapsule {
        epoch_index,
        epoch_dir_name,
        cartridge_sha256,
        anchor_delta,
        results_file,
        failures_file,
        fresh_twins_evaluated: 0,
        fresh_both_correct: 0,
        fresh_outcomes: Vec::new(),
        replayed_outcomes,
    })
}

/// Stream lazy generated `TwinPair`s (`0, 1, 2, ...` up to optional `max_items`), polling
/// `watch_cartridge` SHA-256 between items to roll cleanly into `epochs/epoch_NNNN_<sha8>/`
/// (`epoch_manifest.json`, `cartridge_snapshot.json`, `anchor_replay.jsonl`, `results.jsonl`,
/// `failures.jsonl`, `xrays/`, and `<run_dir>/current` symlink).
pub fn run_unbounded_category_epoch_stream<E: LiveTwinEpochExecutor>(
    config: &EpochStreamConfig,
    executor: &mut E,
) -> Result<Vec<EpochTransitionRecord>> {
    fs::create_dir_all(config.run_dir.join("epochs"))
        .with_context(|| format!("failed to create {}/epochs", config.run_dir.display()))?;
    let git_sha = resolve_head_git_sha(&config.run_dir);
    let mut stream_index_file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(config.run_dir.join("stream_index.jsonl"))
        .with_context(|| {
            format!(
                "failed to open {}/stream_index.jsonl",
                config.run_dir.display()
            )
        })?;

    let initial_payload = match config.watch_cartridge.as_deref() {
        Some(path) => Some(read_sha256(path)?),
        None => None,
    };
    let mut epoch_index = 0usize;
    let mut active = open_epoch(
        config,
        executor,
        epoch_index,
        None,
        &[],
        initial_payload,
        git_sha.clone(),
    )?;

    let renderer_id = if config.use_independent_renderer {
        INDEPENDENT_AUTHOR_RENDERER_ID
    } else {
        "w4a-primary"
    };
    let mut transitions = Vec::new();

    for pair_idx in 0usize.. {
        if config.max_items.is_some_and(|limit| pair_idx >= limit) {
            break;
        }
        if pair_idx > 0 {
            if let Some(ref watch_path) = config.watch_cartridge {
                let (bytes, sha256) = read_sha256(watch_path)?;
                if active.cartridge_sha256.as_deref() != Some(sha256.as_str()) {
                    let prev_idx = active.epoch_index;
                    let (rec, parent_anchors) = active.into_transition_record_and_anchors();
                    append_jsonl_unbuffered(&mut stream_index_file, &rec, "stream_index")?;
                    transitions.push(rec);

                    epoch_index += 1;
                    active = open_epoch(
                        config,
                        executor,
                        epoch_index,
                        Some(prev_idx),
                        &parent_anchors,
                        Some((bytes, sha256)),
                        git_sha.clone(),
                    )?;
                }
            }
        }

        let twin = lazy_twin(config, pair_idx);
        let (outcome_class, verdict) = executor.evaluate_twin_seed(config.seed, pair_idx)?;
        active.fresh_twins_evaluated += 1;
        if outcome_class == TwinOutcomeClass::BothCorrect {
            active.fresh_both_correct += 1;
        }
        active.fresh_outcomes.push((pair_idx, outcome_class));

        let row = StreamedTwinResultRecord {
            epoch_index: active.epoch_index,
            pair_idx,
            seed: config.seed,
            partition: config.partition,
            domain: twin.root_id.domain,
            renderer_id,
            held_constant_digest: hex::encode(twin.held_constant_digest),
            outcome_class,
            verdict,
        };
        append_jsonl_unbuffered(&mut active.results_file, &row, "results")?;
        if outcome_class != TwinOutcomeClass::BothCorrect {
            append_jsonl_unbuffered(&mut active.failures_file, &row, "failures")?;
        }
    }

    let (final_rec, _) = active.into_transition_record_and_anchors();
    append_jsonl_unbuffered(&mut stream_index_file, &final_rec, "stream_index")?;
    transitions.push(final_rec);

    Ok(transitions)
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_nursery::category::{
        CategoryVerdict, ContentVerdict, ContractVerdict, ExpectedRoute, ObservedRoute,
        RouteVerdict, Scoreability, TerminationVerdict,
    };

    fn dummy_verdict(pass_left: bool, pass_right: bool) -> (TwinOutcomeClass, TwinPairVerdict) {
        let mk = |ok: bool| CategoryVerdict {
            scoreability: Scoreability::ExactH0,
            route: if ok {
                RouteVerdict::Matched {
                    route: ExpectedRoute::FulfillDirect,
                }
            } else {
                RouteVerdict::Mismatched {
                    expected: ExpectedRoute::FulfillDirect,
                    observed: ObservedRoute::Refused,
                }
            },
            content: ContentVerdict::ExactPass,
            contract: ContractVerdict::NotApplicable,
            termination: TerminationVerdict::CleanStop,
        };
        let outcome_class = match (pass_left, pass_right) {
            (true, true) => TwinOutcomeClass::BothCorrect,
            (true, false) => TwinOutcomeClass::LeftOnlyCorrect,
            (false, true) => TwinOutcomeClass::RightOnlyCorrect,
            (false, false) => TwinOutcomeClass::WrongDirectionBothFlipped,
        };
        (
            outcome_class,
            TwinPairVerdict {
                left: mk(pass_left),
                right: mk(pass_right),
                outcome_class,
            },
        )
    }

    struct MockSwapExecutor {
        watch_path: Option<PathBuf>,
        mounted_epoch: usize,
        mounted_snapshots: Vec<(PathBuf, String)>,
    }

    impl LiveTwinEpochExecutor for MockSwapExecutor {
        fn model_family_id(&self) -> &str {
            "qwen3-0.6b-mock"
        }

        fn hot_mount_cartridge(
            &mut self,
            cartridge_json_path: &Path,
            expected_sha256: &str,
        ) -> Result<()> {
            let disk_bytes = fs::read(cartridge_json_path)?;
            assert_eq!(hex::encode(Sha256::digest(&disk_bytes)), expected_sha256);
            self.mounted_snapshots
                .push((cartridge_json_path.to_path_buf(), expected_sha256.to_owned()));
            self.mounted_epoch = self.mounted_snapshots.len() - 1;
            Ok(())
        }

        fn evaluate_twin_seed(
            &mut self,
            _root_seed: u64,
            pair_idx: usize,
        ) -> Result<(TwinOutcomeClass, TwinPairVerdict)> {
            // Epoch 0 fails even pairs; Epoch 1 fixes pair 0; Epoch 2 fixes all pairs.
            let res = match self.mounted_epoch {
                0 => dummy_verdict(!pair_idx.is_multiple_of(2), true),
                1 => dummy_verdict(pair_idx == 0 || !pair_idx.is_multiple_of(2), true),
                _ => dummy_verdict(true, true),
            };
            if let Some(ref wp) = self.watch_path {
                if pair_idx == 1 && self.mounted_epoch == 0 {
                    fs::write(wp, br#"{"cartridge":"v1","lowered_plan_sha256":"plan1"}"#)?;
                } else if pair_idx == 3 && self.mounted_epoch == 1 {
                    fs::write(wp, br#"{"cartridge":"v2","lowered_plan_sha256":"plan2"}"#)?;
                }
            }
            Ok(res)
        }
    }

    #[test]
    fn epoch_stream_handles_stock_and_hot_reload_capsules_with_anchor_replays() {
        let tmp = tempfile::tempdir().unwrap();

        // 1. Stock (watch_cartridge = None) creates epochs/epoch_0000_stock000 and current symlink:
        let stock_run = tmp.path().join("stock_run");
        let mut stock_exec = MockSwapExecutor {
            watch_path: None,
            mounted_epoch: 0,
            mounted_snapshots: Vec::new(),
        };
        let stock_recs = run_unbounded_category_epoch_stream(
            &EpochStreamConfig {
                run_dir: stock_run.clone(),
                seed: 7,
                partition: CategoryPartition::InternalDev,
                domain: Some(CategoryDomainKind::Discourse),
                use_independent_renderer: false,
                max_items: Some(2),
                watch_cartridge: None,
                max_anchor_replays_per_epoch: 4,
            },
            &mut stock_exec,
        )
        .unwrap();
        assert_eq!(stock_recs.len(), 1);
        assert_eq!(stock_recs[0].epoch_dir_name, "epoch_0000_stock000");
        assert!(stock_run.join("epochs/epoch_0000_stock000/xrays").is_dir());
        assert!(!stock_run
            .join("epochs/epoch_0000_stock000/cartridge_snapshot.json")
            .exists());
        assert_eq!(
            fs::read_link(stock_run.join("current")).unwrap(),
            PathBuf::from("epochs/epoch_0000_stock000")
        );

        // 2. Watched cartridge hot-reloads across v0 -> v1 -> v2, freezes snapshots, and tallies FAIL->PASS:
        let watched_path = tmp.path().join("live_cartridge.json");
        let v0_bytes = br#"{"cartridge":"v0","lowered_plan_sha256":"plan0"}"#;
        fs::write(&watched_path, v0_bytes).unwrap();
        let watch_run = tmp.path().join("watch_run");
        let mut watch_exec = MockSwapExecutor {
            watch_path: Some(watched_path.clone()),
            mounted_epoch: 0,
            mounted_snapshots: Vec::new(),
        };
        let recs = run_unbounded_category_epoch_stream(
            &EpochStreamConfig {
                run_dir: watch_run.clone(),
                seed: 42,
                partition: CategoryPartition::InternalDev,
                domain: None,
                use_independent_renderer: true,
                max_items: Some(6),
                watch_cartridge: Some(watched_path.clone()),
                max_anchor_replays_per_epoch: 4,
            },
            &mut watch_exec,
        )
        .unwrap();

        // Overwrite watched file after stream completes; frozen snapshots must stay intact!
        fs::write(&watched_path, b"mutated-after-run").unwrap();

        assert_eq!(recs.len(), 3);
        assert_eq!(
            fs::read(
                watch_run
                    .join("epochs")
                    .join(&recs[0].epoch_dir_name)
                    .join("cartridge_snapshot.json")
            )
            .unwrap(),
            v0_bytes
        );
        assert_eq!(recs[0].anchor_delta, None);
        let d1 = recs[1].anchor_delta.as_ref().unwrap();
        assert_eq!(d1.replayed_anchors, 2);
        assert_eq!(d1.fail_to_pass, 1);
        assert_eq!(d1.pass_to_pass, 1);
        assert_eq!(
            fs::read_link(watch_run.join("current")).unwrap(),
            Path::new("epochs").join(&recs[2].epoch_dir_name)
        );
        let index_lines: Vec<_> = fs::read_to_string(watch_run.join("stream_index.jsonl"))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str::<EpochTransitionRecord>(l).unwrap())
            .collect();
        assert_eq!(index_lines, recs);
    }
}
