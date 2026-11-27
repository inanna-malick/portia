//! Open-ended lazy `ChoiceTape` generator stream with live mid-stream `--watch-cartridge` hot-reload
//! into immutable per-epoch time-capsule directories (`epochs/epoch_NNNN_<sha8>/`, `Brick 2B5` / `2C4`).

use crate::nursery_cmd::category::IndependentAuthorRenderer;
use anyhow::{bail, ensure, Context, Result};
use portia_core::CartridgeBank;
use portia_nursery::category::{
    generate_discourse_twin_pair, generate_reduction_twin_pair, CategoryDomainKind,
    CategoryPartition, CategoryWorldSpec, ChoiceTape, DiscourseTwinRecipe, LatentRootId,
    PrimaryCategoryRenderer, ReductionTwinRecipe, RenderedTwinPrompts, TwinOutcomeClass, TwinPair,
    TwinPairVerdict, WorldRenderer,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const EPOCH_MANIFEST_SCHEMA_VERSION: &str = "portia-category-epoch-v1";
pub const EVIDENCE_TIER_FROZEN_HOLDOUT: &str = "frozen_holdout";
pub const EVIDENCE_TIER_ADAPTIVE_DEV_STREAM: &str = "adaptive_dev_stream";
const MAX_CACHED_STREAM_PAIRS: usize = 256;

fn default_adaptive_dev_evidence_tier() -> String {
    EVIDENCE_TIER_ADAPTIVE_DEV_STREAM.to_owned()
}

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

impl EpochStreamConfig {
    /// `InternalFresh` always enforces the mutually-blinded `IndependentAuthorRenderer` (`Astra A14`).
    #[must_use]
    pub const fn effective_use_independent_renderer(&self) -> bool {
        self.use_independent_renderer || matches!(self.partition, CategoryPartition::InternalFresh)
    }

    /// `InternalFresh` disables parent-epoch anchor failure replay feedback (`Astra A14`).
    #[must_use]
    pub const fn effective_max_anchor_replays(&self) -> usize {
        if matches!(self.partition, CategoryPartition::InternalFresh) {
            0
        } else {
            self.max_anchor_replays_per_epoch
        }
    }

    /// Evidence provenance tier (`"frozen_holdout"` on single-epoch `InternalFresh` without
    /// `--watch-cartridge`, vs `"adaptive_dev_stream"` on `InternalDev` or watched streams).
    #[must_use]
    pub const fn evidence_tier(&self) -> &'static str {
        if matches!(self.partition, CategoryPartition::InternalFresh)
            && self.watch_cartridge.is_none()
        {
            EVIDENCE_TIER_FROZEN_HOLDOUT
        } else {
            EVIDENCE_TIER_ADAPTIVE_DEV_STREAM
        }
    }
}

/// Summary of immediate parent-epoch anchor seed replays (`FAIL -> PASS` & regression check) on epoch bump.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpochAnchorDeltaSummary {
    pub replayed_anchors: usize,
    pub fail_to_pass: usize,
    pub pass_to_fail_regressions: usize,
    pub pass_to_pass: usize,
    pub fail_to_fail: usize,
    #[serde(default)]
    pub censored_or_unscored_count: usize,
}

/// Persisted inside `<run_dir>/epochs/epoch_NNNN_<sha8>/epoch_manifest.json` alongside `cartridge_snapshot.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpochManifest {
    pub schema_version: String,
    pub epoch_index: usize,
    pub epoch_dir_name: String,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub partition: Option<CategoryPartition>,
    #[serde(default)]
    pub renderer_id: Option<String>,
    #[serde(default = "default_adaptive_dev_evidence_tier")]
    pub evidence_tier: String,
    pub cartridge_sha256: Option<String>,
    pub lowered_plan_sha256: Option<String>,
    pub model_compatibility_family: String,
    pub git_sha: Option<String>,
    pub parent_epoch_index: Option<usize>,
    pub started_at_utc: String,
    #[serde(default)]
    pub anchor_delta: Option<EpochAnchorDeltaSummary>,
    #[serde(default)]
    pub censored_or_unscored_count: usize,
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
    #[serde(default)]
    pub censored_or_unscored_count: usize,
}

/// Optional per-side token trajectory captured by a live worker so `<epoch_dir>/failures.jsonl`
/// supports direct `branch_tree_xray.py` replay without re-running generation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TwinSideTokenIds {
    #[serde(default)]
    pub prompt_token_ids: Vec<u32>,
    #[serde(default)]
    pub emitted_token_ids: Vec<u32>,
    #[serde(default)]
    pub raw_stop_token_id: Option<u32>,
    #[serde(default)]
    pub active_bank: Option<CartridgeBank>,
    #[serde(default)]
    pub register_mux_sha256: Option<String>,
}

/// Persisted as `1` JSONL row per failed `TwinPair` inside `<epoch_dir>/failures.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamedTwinFailureRecord {
    pub epoch_index: usize,
    pub pair_idx: usize,
    pub pair_id: String,
    pub seed: u64,
    pub partition: CategoryPartition,
    pub domain: CategoryDomainKind,
    pub renderer_id: String,
    #[serde(default = "default_adaptive_dev_evidence_tier")]
    pub evidence_tier: String,
    #[serde(default)]
    pub holdout_prompt_and_tokens_withheld: bool,
    pub held_constant_digest: String,
    pub outcome_class: TwinOutcomeClass,
    pub failed_side: String,
    pub user_prompt: String,
    #[serde(default)]
    pub prompt_token_ids: Vec<u32>,
    #[serde(default)]
    pub emitted_token_ids: Vec<u32>,
    #[serde(default)]
    pub raw_stop_token_id: Option<u32>,
    #[serde(default)]
    pub active_bank: Option<CartridgeBank>,
    #[serde(default)]
    pub register_mux_sha256: Option<String>,
    pub left_user_prompt: String,
    #[serde(default)]
    pub left_prompt_token_ids: Vec<u32>,
    #[serde(default)]
    pub left_emitted_token_ids: Vec<u32>,
    #[serde(default)]
    pub left_raw_stop_token_id: Option<u32>,
    #[serde(default)]
    pub left_active_bank: Option<CartridgeBank>,
    #[serde(default)]
    pub left_register_mux_sha256: Option<String>,
    pub right_user_prompt: String,
    #[serde(default)]
    pub right_prompt_token_ids: Vec<u32>,
    #[serde(default)]
    pub right_emitted_token_ids: Vec<u32>,
    #[serde(default)]
    pub right_raw_stop_token_id: Option<u32>,
    #[serde(default)]
    pub right_active_bank: Option<CartridgeBank>,
    #[serde(default)]
    pub right_register_mux_sha256: Option<String>,
    pub verdict: TwinPairVerdict,
}

/// Trait abstracting warm-worker twin evaluation & millisecond `mount_banks` hot-swap so offline
/// `< 2s` unit/proptests verify per-epoch directory creation, `current` symlink updates,
/// `cartridge_snapshot.json` freezing, and `anchor_replay.jsonl` without requiring a GPU.
pub trait LiveTwinEpochExecutor {
    fn model_family_id(&self) -> &str;
    fn hot_mount_cartridge(&mut self, cartridge_json_path: &Path, expected_sha256: &str) -> Result<()>;
    fn evaluate_twin_seed(&mut self, root_seed: u64, pair_idx: usize) -> Result<(TwinOutcomeClass, TwinPairVerdict)>;
    fn take_last_twin_token_ids(&mut self) -> Option<(TwinSideTokenIds, TwinSideTokenIds)> {
        None
    }
}

/// Single-pass `TwinPair` cache ensuring each `pair_idx` is synthesized once across `side = 0` (`left`),
/// `side = 1` (`right`), failure prompt rendering, and parent-epoch anchor replays.
#[derive(Debug, Default)]
pub struct TwinPairStreamCache {
    pairs: BTreeMap<usize, TwinPair>,
    generated_count: usize,
}

impl TwinPairStreamCache {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get_or_generate(&mut self, config: &EpochStreamConfig, pair_idx: usize) -> &TwinPair {
        if !self.pairs.contains_key(&pair_idx) {
            if self.pairs.len() >= MAX_CACHED_STREAM_PAIRS {
                let _ = self.pairs.pop_first();
            }
            let pair = generate_stream_twin_pair(config, pair_idx);
            self.generated_count += 1;
            self.pairs.insert(pair_idx, pair);
        }
        &self.pairs[&pair_idx]
    }

    pub fn world_and_tape_for_side(
        &mut self,
        config: &EpochStreamConfig,
        pair_idx: usize,
        side: usize,
    ) -> (&CategoryWorldSpec, ChoiceTape) {
        let pair = self.get_or_generate(config, pair_idx);
        if side == 0 {
            (&pair.left, pair.left_tape.reset_for_replay())
        } else {
            (&pair.right, pair.right_tape.reset_for_replay())
        }
    }

    #[must_use]
    pub const fn generated_pair_count(&self) -> usize {
        self.generated_count
    }
}

/// Resumable `<run_dir>` stream driver scanning existing `epochs/epoch_NNNN_*` directories and
/// opening `stream_index.jsonl` strictly in non-truncating append mode.
pub struct EpochStreamDriver {
    config: EpochStreamConfig,
    git_sha: Option<String>,
    stream_index_file: File,
    next_epoch_index: usize,
    resume_parent_epoch_index: Option<usize>,
    resume_parent_anchors: Vec<(usize, TwinOutcomeClass)>,
    start_pair_idx: usize,
    pair_cache: TwinPairStreamCache,
}

impl EpochStreamDriver {
    pub fn new(config: EpochStreamConfig) -> Result<Self> {
        if config.partition == CategoryPartition::InternalFresh {
            ensure!(
                config.use_independent_renderer,
                "InternalFresh holdout stream requires use_independent_renderer = true (primary fit renderer reuse is forbidden on InternalFresh)"
            );
            ensure!(
                config.watch_cartridge.is_none(),
                "InternalFresh holdout stream forbids --watch-cartridge multi-epoch hot-reload"
            );
        }
        let epochs_dir = config.run_dir.join("epochs");
        fs::create_dir_all(&epochs_dir)
            .with_context(|| format!("failed to create {}", epochs_dir.display()))?;
        let resume = scan_existing_epochs(&epochs_dir, &config)?;
        if config.partition == CategoryPartition::InternalFresh {
            ensure!(
                resume.next_epoch_index == 0,
                "InternalFresh frozen holdout stream forbids multi-epoch resume on an already-evaluated run_dir ({})",
                epochs_dir.display()
            );
        }
        let git_sha = resolve_head_git_sha(&config.run_dir);
        let stream_index_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(config.run_dir.join("stream_index.jsonl"))
            .with_context(|| {
                format!(
                    "failed to open {}/stream_index.jsonl in append mode",
                    config.run_dir.display()
                )
            })?;

        Ok(Self {
            config,
            git_sha,
            stream_index_file,
            next_epoch_index: resume.next_epoch_index,
            resume_parent_epoch_index: resume.parent_epoch_index,
            resume_parent_anchors: resume.parent_anchors,
            start_pair_idx: resume.next_pair_idx,
            pair_cache: TwinPairStreamCache::new(),
        })
    }

    #[must_use]
    pub const fn next_epoch_index(&self) -> usize {
        self.next_epoch_index
    }

    #[must_use]
    pub const fn pair_cache(&self) -> &TwinPairStreamCache {
        &self.pair_cache
    }

    pub fn run<E: LiveTwinEpochExecutor>(
        &mut self,
        executor: &mut E,
    ) -> Result<Vec<EpochTransitionRecord>> {
        let initial_payload = match self.config.watch_cartridge.as_deref() {
            Some(path) => Some(read_sha256(path)?),
            None => None,
        };
        let mut epoch_index = self.next_epoch_index;
        let mut active = open_epoch(
            &self.config,
            executor,
            epoch_index,
            self.resume_parent_epoch_index,
            &self.resume_parent_anchors,
            initial_payload,
            self.git_sha.clone(),
        )?;

        let use_indep = self.config.effective_use_independent_renderer();
        let renderer_id = active_renderer_id(use_indep);
        let evidence_tier = self.config.evidence_tier();
        let mut transitions = Vec::new();

        for step in 0usize.. {
            if self.config.max_items.is_some_and(|limit| step >= limit) {
                break;
            }
            let pair_idx = self.start_pair_idx + step;

            if step > 0 {
                if let Some(ref watch_path) = self.config.watch_cartridge {
                    ensure!(
                        self.config.partition != CategoryPartition::InternalFresh,
                        "InternalFresh holdout stream forbids mid-stream cartridge hot-reload"
                    );
                    let (bytes, sha256) = read_sha256(watch_path)?;
                    if active.cartridge_sha256.as_deref() != Some(sha256.as_str()) {
                        let prev_idx = active.epoch_index;
                        let (rec, parent_anchors) = active.seal_and_into_transition_record()?;
                        append_jsonl_unbuffered(&mut self.stream_index_file, &rec, "stream_index")?;
                        transitions.push(rec);

                        epoch_index += 1;
                        active = open_epoch(
                            &self.config,
                            executor,
                            epoch_index,
                            Some(prev_idx),
                            &parent_anchors,
                            Some((bytes, sha256)),
                            self.git_sha.clone(),
                        )?;
                    }
                }
            }

            let (pair_id, domain, held_constant_digest, rendered_for_failure) = {
                let twin = self.pair_cache.get_or_generate(&self.config, pair_idx);
                (
                    twin.pair_id.clone(),
                    twin.root_id.domain,
                    hex::encode(twin.held_constant_digest),
                    twin.clone(),
                )
            };

            let (outcome_class, verdict) =
                executor.evaluate_twin_seed(self.config.seed, pair_idx)?;
            let captured_tokens = executor.take_last_twin_token_ids();

            active.fresh_twins_evaluated += 1;
            match outcome_class {
                TwinOutcomeClass::BothCorrect => {
                    active.fresh_both_correct += 1;
                }
                TwinOutcomeClass::CensoredOrUnscored => {
                    active.censored_or_unscored_count += 1;
                }
                TwinOutcomeClass::LeftOnlyCorrect
                | TwinOutcomeClass::RightOnlyCorrect
                | TwinOutcomeClass::WrongDirectionBothFlipped
                | TwinOutcomeClass::BothFailedOther => {}
            }
            active.fresh_outcomes.push((pair_idx, outcome_class));

            let row = StreamedTwinResultRecord {
                epoch_index: active.epoch_index,
                pair_idx,
                seed: self.config.seed,
                partition: self.config.partition,
                domain,
                renderer_id,
                evidence_tier,
                held_constant_digest: held_constant_digest.clone(),
                outcome_class,
                verdict: verdict.clone(),
            };

            if !matches!(
                outcome_class,
                TwinOutcomeClass::BothCorrect | TwinOutcomeClass::CensoredOrUnscored
            ) {
                let is_holdout = self.config.partition == CategoryPartition::InternalFresh;
                let left_failed = !verdict.left.is_strict_pass();
                let failed_side = if left_failed { "left" } else { "right" };
                let failure_row = if is_holdout {
                    let (left_toks, right_toks) = captured_tokens.unwrap_or_default();
                    let (active_bank, register_mux_sha256) = if left_failed {
                        (left_toks.active_bank, left_toks.register_mux_sha256.clone())
                    } else {
                        (right_toks.active_bank, right_toks.register_mux_sha256.clone())
                    };
                    StreamedTwinFailureRecord {
                        epoch_index: active.epoch_index,
                        pair_idx,
                        pair_id,
                        seed: self.config.seed,
                        partition: self.config.partition,
                        domain,
                        renderer_id: renderer_id.to_owned(),
                        evidence_tier: evidence_tier.to_owned(),
                        holdout_prompt_and_tokens_withheld: true,
                        held_constant_digest,
                        outcome_class,
                        failed_side: failed_side.to_owned(),
                        user_prompt: String::new(),
                        prompt_token_ids: Vec::new(),
                        emitted_token_ids: Vec::new(),
                        raw_stop_token_id: None,
                        active_bank,
                        register_mux_sha256,
                        left_user_prompt: String::new(),
                        left_prompt_token_ids: Vec::new(),
                        left_emitted_token_ids: Vec::new(),
                        left_raw_stop_token_id: None,
                        left_active_bank: left_toks.active_bank,
                        left_register_mux_sha256: left_toks.register_mux_sha256,
                        right_user_prompt: String::new(),
                        right_prompt_token_ids: Vec::new(),
                        right_emitted_token_ids: Vec::new(),
                        right_raw_stop_token_id: None,
                        right_active_bank: right_toks.active_bank,
                        right_register_mux_sha256: right_toks.register_mux_sha256,
                        verdict,
                    }
                } else {
                    let rendered =
                        render_twin_with_active_renderer(&rendered_for_failure, use_indep);
                    let (left_toks, right_toks) = captured_tokens.unwrap_or_default();
                    let (
                        user_prompt,
                        prompt_token_ids,
                        emitted_token_ids,
                        raw_stop_token_id,
                        active_bank,
                        register_mux_sha256,
                    ) = if left_failed {
                        (
                            rendered.left.user_prompt.clone(),
                            left_toks.prompt_token_ids.clone(),
                            left_toks.emitted_token_ids.clone(),
                            left_toks.raw_stop_token_id,
                            left_toks.active_bank,
                            left_toks.register_mux_sha256.clone(),
                        )
                    } else {
                        (
                            rendered.right.user_prompt.clone(),
                            right_toks.prompt_token_ids.clone(),
                            right_toks.emitted_token_ids.clone(),
                            right_toks.raw_stop_token_id,
                            right_toks.active_bank,
                            right_toks.register_mux_sha256.clone(),
                        )
                    };
                    StreamedTwinFailureRecord {
                        epoch_index: active.epoch_index,
                        pair_idx,
                        pair_id,
                        seed: self.config.seed,
                        partition: self.config.partition,
                        domain,
                        renderer_id: renderer_id.to_owned(),
                        evidence_tier: evidence_tier.to_owned(),
                        holdout_prompt_and_tokens_withheld: false,
                        held_constant_digest,
                        outcome_class,
                        failed_side: failed_side.to_owned(),
                        user_prompt,
                        prompt_token_ids,
                        emitted_token_ids,
                        raw_stop_token_id,
                        active_bank,
                        register_mux_sha256,
                        left_user_prompt: rendered.left.user_prompt,
                        left_prompt_token_ids: left_toks.prompt_token_ids,
                        left_emitted_token_ids: left_toks.emitted_token_ids,
                        left_raw_stop_token_id: left_toks.raw_stop_token_id,
                        left_active_bank: left_toks.active_bank,
                        left_register_mux_sha256: left_toks.register_mux_sha256,
                        right_user_prompt: rendered.right.user_prompt,
                        right_prompt_token_ids: right_toks.prompt_token_ids,
                        right_emitted_token_ids: right_toks.emitted_token_ids,
                        right_raw_stop_token_id: right_toks.raw_stop_token_id,
                        right_active_bank: right_toks.active_bank,
                        right_register_mux_sha256: right_toks.register_mux_sha256,
                        verdict,
                    }
                };
                // Persist and fsync `failures.jsonl` BEFORE `results.jsonl` so crash-recovery
                // never advances `results.jsonl` past an unrecorded failed pair.
                append_jsonl_synced(&mut active.failures_file, &failure_row, "failures")?;
            }

            append_jsonl_synced(&mut active.results_file, &row, "results")?;
        }

        let final_epoch_index = active.epoch_index;
        let (final_rec, final_anchors) = active.seal_and_into_transition_record()?;
        append_jsonl_unbuffered(&mut self.stream_index_file, &final_rec, "stream_index")?;
        transitions.push(final_rec);

        self.next_epoch_index = final_epoch_index + 1;
        self.resume_parent_epoch_index = Some(final_epoch_index);
        self.resume_parent_anchors = final_anchors;
        self.start_pair_idx += transitions
            .iter()
            .map(|r| r.fresh_twins_evaluated)
            .sum::<usize>();

        Ok(transitions)
    }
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
    evidence_tier: &'a str,
    held_constant_digest: String,
    outcome_class: TwinOutcomeClass,
    verdict: TwinPairVerdict,
}

#[derive(Debug, Deserialize)]
struct StoredResultMinimal {
    pair_idx: usize,
    outcome_class: TwinOutcomeClass,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    partition: Option<CategoryPartition>,
    #[serde(default)]
    renderer_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct StoredAnchorMinimal {
    pair_idx: usize,
    new_outcome: TwinOutcomeClass,
}

struct ResumeScanState {
    next_epoch_index: usize,
    parent_epoch_index: Option<usize>,
    parent_anchors: Vec<(usize, TwinOutcomeClass)>,
    next_pair_idx: usize,
}

struct ActiveEpochCapsule {
    epoch_dir: PathBuf,
    manifest: EpochManifest,
    epoch_index: usize,
    epoch_dir_name: String,
    cartridge_sha256: Option<String>,
    anchor_delta: Option<EpochAnchorDeltaSummary>,
    results_file: File,
    failures_file: File,
    fresh_twins_evaluated: usize,
    fresh_both_correct: usize,
    censored_or_unscored_count: usize,
    fresh_outcomes: Vec<(usize, TwinOutcomeClass)>,
    replayed_outcomes: Vec<(usize, TwinOutcomeClass)>,
}

impl ActiveEpochCapsule {
    fn seal_and_into_transition_record(
        mut self,
    ) -> Result<(EpochTransitionRecord, Vec<(usize, TwinOutcomeClass)>)> {
        let total_censored = self.censored_or_unscored_count
            + self
                .anchor_delta
                .as_ref()
                .map_or(0, |d| d.censored_or_unscored_count);
        self.manifest.censored_or_unscored_count = total_censored;
        write_epoch_manifest_atomic(&self.epoch_dir, &self.manifest)?;

        let mut seen = BTreeSet::new();
        let mut anchors =
            Vec::with_capacity(self.fresh_outcomes.len() + self.replayed_outcomes.len());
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
            censored_or_unscored_count: self.censored_or_unscored_count,
        };
        Ok((rec, anchors))
    }
}

/// Canonical renderer ID resolved directly from the active `WorldRenderer` implementation.
#[must_use]
pub fn active_renderer_id(use_independent_renderer: bool) -> &'static str {
    if use_independent_renderer {
        IndependentAuthorRenderer.renderer_id()
    } else {
        PrimaryCategoryRenderer.renderer_id()
    }
}

fn render_twin_with_active_renderer(
    pair: &TwinPair,
    use_independent_renderer: bool,
) -> RenderedTwinPrompts {
    let mut left_tape = pair.left_tape.reset_for_replay();
    let mut right_tape = pair.right_tape.reset_for_replay();
    if use_independent_renderer {
        IndependentAuthorRenderer.render_twin(pair, &mut left_tape, &mut right_tape)
    } else {
        PrimaryCategoryRenderer.render_twin(pair, &mut left_tape, &mut right_tape)
    }
}

/// Synthesize a single `TwinPair` for `pair_idx`, stepping `domain = pair_idx % 2` and
/// `recipe_idx = (pair_idx / 2) % N` when `config.domain` is `None` so `12` consecutive pairs
/// (`24` worlds) visit all `6` `DiscourseTwinRecipe`s and all `6` `ReductionTwinRecipe`s uniformly.
#[must_use]
pub fn generate_stream_twin_pair(config: &EpochStreamConfig, pair_idx: usize) -> TwinPair {
    let (domain, recipe_step) = match config.domain {
        Some(fixed_domain) => (fixed_domain, pair_idx),
        None => (
            if pair_idx.is_multiple_of(2) {
                CategoryDomainKind::Discourse
            } else {
                CategoryDomainKind::Reduction
            },
            pair_idx / 2,
        ),
    };
    let root_id = LatentRootId {
        partition: config.partition,
        domain,
        root_seed: config.seed,
        root_index: pair_idx as u64,
    };
    match domain {
        CategoryDomainKind::Discourse => {
            let recipe = DiscourseTwinRecipe::ALL[recipe_step % DiscourseTwinRecipe::ALL.len()];
            generate_discourse_twin_pair(root_id, recipe)
        }
        CategoryDomainKind::Reduction => {
            let recipe = ReductionTwinRecipe::ALL[recipe_step % ReductionTwinRecipe::ALL.len()];
            generate_reduction_twin_pair(root_id, recipe)
        }
    }
}

fn parse_epoch_dir_index(dir_name: &str) -> Option<usize> {
    let rest = dir_name.strip_prefix("epoch_")?;
    let digits = rest.split('_').next()?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<usize>().ok()
}

fn scan_existing_epochs(epochs_dir: &Path, config: &EpochStreamConfig) -> Result<ResumeScanState> {
    let mut epoch_dirs: Vec<(usize, PathBuf)> = Vec::new();
    if epochs_dir.is_dir() {
        for entry in fs::read_dir(epochs_dir)
            .with_context(|| format!("failed reading {}", epochs_dir.display()))?
        {
            let entry = entry?;
            if !entry.file_type().is_ok_and(|ft| ft.is_dir()) {
                continue;
            }
            let file_name = entry.file_name();
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            if let Some(idx) = parse_epoch_dir_index(name_str) {
                epoch_dirs.push((idx, entry.path()));
            }
        }
    }
    epoch_dirs.sort_by_key(|(idx, _)| *idx);

    let Some((max_idx, latest_dir)) = epoch_dirs.last().cloned() else {
        return Ok(ResumeScanState {
            next_epoch_index: 0,
            parent_epoch_index: None,
            parent_anchors: Vec::new(),
            next_pair_idx: 0,
        });
    };

    let expected_renderer_id = active_renderer_id(config.effective_use_independent_renderer());
    let mut max_seen_pair_idx: Option<usize> = None;
    for (_, dir_path) in &epoch_dirs {
        let manifest_path = dir_path.join("epoch_manifest.json");
        if manifest_path.is_file() {
            let raw_manifest = fs::read(&manifest_path)
                .with_context(|| format!("failed reading {}", manifest_path.display()))?;
            let prior_manifest: EpochManifest = serde_json::from_slice(&raw_manifest)
                .with_context(|| format!("invalid JSON in {}", manifest_path.display()))?;
            if let Some(prior_seed) = prior_manifest.seed {
                if prior_seed != config.seed {
                    bail!(
                        "resume mismatch on {}: prior epoch_manifest.json has seed={prior_seed}, requested seed={}",
                        manifest_path.display(),
                        config.seed
                    );
                }
            }
            if let Some(prior_partition) = prior_manifest.partition {
                if prior_partition != config.partition {
                    bail!(
                        "resume mismatch on {}: prior epoch_manifest.json has partition={prior_partition}, requested partition={}",
                        manifest_path.display(),
                        config.partition
                    );
                }
            }
            if let Some(ref prior_renderer) = prior_manifest.renderer_id {
                if prior_renderer != expected_renderer_id {
                    bail!(
                        "resume mismatch on {}: prior epoch_manifest.json has renderer_id={prior_renderer:?}, requested renderer_id={expected_renderer_id:?}",
                        manifest_path.display()
                    );
                }
            }
        }

        let res_path = dir_path.join("results.jsonl");
        if let Ok(f) = File::open(&res_path) {
            for line in BufReader::new(f).lines().map_while(Result::ok) {
                if let Ok(rec) = serde_json::from_str::<StoredResultMinimal>(&line) {
                    if let Some(s) = rec.seed {
                        ensure!(
                            s == config.seed,
                            "resume seed mismatch in {}: found {s}, requested {}",
                            res_path.display(),
                            config.seed
                        );
                    }
                    if let Some(p) = rec.partition {
                        ensure!(
                            p == config.partition,
                            "resume partition mismatch in {}: found {p}, requested {}",
                            res_path.display(),
                            config.partition
                        );
                    }
                    if let Some(ref r) = rec.renderer_id {
                        ensure!(
                            r == expected_renderer_id,
                            "resume renderer_id mismatch in {}: found {r:?}, requested {expected_renderer_id:?}",
                            res_path.display()
                        );
                    }
                    max_seen_pair_idx =
                        Some(max_seen_pair_idx.map_or(rec.pair_idx, |m| m.max(rec.pair_idx)));
                }
            }
        }
    }

    let mut seen = BTreeSet::new();
    let mut parent_anchors = Vec::new();
    if let Ok(f) = File::open(latest_dir.join("results.jsonl")) {
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            if let Ok(rec) = serde_json::from_str::<StoredResultMinimal>(&line) {
                if seen.insert(rec.pair_idx) {
                    parent_anchors.push((rec.pair_idx, rec.outcome_class));
                }
            }
        }
    }
    if let Ok(f) = File::open(latest_dir.join("anchor_replay.jsonl")) {
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            if let Ok(rec) = serde_json::from_str::<StoredAnchorMinimal>(&line) {
                if seen.insert(rec.pair_idx) {
                    parent_anchors.push((rec.pair_idx, rec.new_outcome));
                }
            }
        }
    }

    Ok(ResumeScanState {
        next_epoch_index: max_idx + 1,
        parent_epoch_index: Some(max_idx),
        parent_anchors,
        next_pair_idx: max_seen_pair_idx.map_or(0, |m| m + 1),
    })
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

fn append_jsonl_synced<T: Serialize>(file: &mut File, record: &T, label: &str) -> Result<()> {
    append_jsonl_unbuffered(file, record, label)?;
    file.sync_all()
        .with_context(|| format!("failed to fsync {label} JSONL line"))?;
    Ok(())
}

fn write_epoch_manifest_atomic(epoch_dir: &Path, manifest: &EpochManifest) -> Result<()> {
    let manifest_path = epoch_dir.join("epoch_manifest.json");
    let tmp_path = epoch_dir.join(format!(
        ".epoch_manifest.json.tmp.{}",
        std::process::id()
    ));
    let manifest_bytes = serde_json::to_vec_pretty(manifest)?;
    let mut manifest_file = File::create(&tmp_path)
        .with_context(|| format!("failed to create {}", tmp_path.display()))?;
    manifest_file
        .write_all(&manifest_bytes)
        .with_context(|| format!("failed to write {}", tmp_path.display()))?;
    manifest_file
        .sync_all()
        .with_context(|| format!("failed to fsync {}", tmp_path.display()))?;
    drop(manifest_file);
    fs::rename(&tmp_path, &manifest_path).with_context(|| {
        format!(
            "failed to persist {} -> {}",
            tmp_path.display(),
            manifest_path.display()
        )
    })?;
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
        .filter(|(_, c)| {
            !matches!(
                *c,
                TwinOutcomeClass::BothCorrect | TwinOutcomeClass::CensoredOrUnscored
            )
        })
        .collect();
    let passed: Vec<(usize, TwinOutcomeClass)> = parent_anchors
        .iter()
        .copied()
        .filter(|(_, c)| *c == TwinOutcomeClass::BothCorrect)
        .collect();
    let censored: Vec<(usize, TwinOutcomeClass)> = parent_anchors
        .iter()
        .copied()
        .filter(|(_, c)| *c == TwinOutcomeClass::CensoredOrUnscored)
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
        rem -= extra;
    }
    if rem > 0 && !censored.is_empty() {
        let extra = rem.min(censored.len());
        chosen.extend_from_slice(&censored[..extra]);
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
        censored_or_unscored_count: 0,
    };
    let mut replayed_outcomes = Vec::with_capacity(selected.len());

    for (pair_idx, parent_outcome) in selected {
        let (new_outcome, verdict) = executor.evaluate_twin_seed(seed, pair_idx)?;
        let _ = executor.take_last_twin_token_ids();
        let transition = if parent_outcome == TwinOutcomeClass::CensoredOrUnscored
            || new_outcome == TwinOutcomeClass::CensoredOrUnscored
        {
            summary.censored_or_unscored_count += 1;
            "censored_or_unscored"
        } else {
            let was_pass = parent_outcome == TwinOutcomeClass::BothCorrect;
            let now_pass = new_outcome == TwinOutcomeClass::BothCorrect;
            match (was_pass, now_pass) {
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

    let init_res = (|| -> Result<ActiveEpochCapsule> {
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

        let mut anchor_file = File::create(epoch_dir.join("anchor_replay.jsonl"))?;
        let results_file = File::create(epoch_dir.join("results.jsonl"))?;
        let failures_file = File::create(epoch_dir.join("failures.jsonl"))?;

        let effective_anchor_budget = config.effective_max_anchor_replays();
        let (anchor_delta, replayed_outcomes) = if config.partition
            == CategoryPartition::InternalFresh
        {
            (None, Vec::new())
        } else if let Some(parent_idx) = parent_epoch_index {
            let (summary, replayed) = replay_anchors(
                executor,
                config.seed,
                epoch_index,
                parent_idx,
                parent_anchors,
                effective_anchor_budget,
                &mut anchor_file,
            )?;
            (Some(summary), replayed)
        } else {
            (None, Vec::new())
        };

        let anchor_censored = anchor_delta
            .as_ref()
            .map_or(0, |d| d.censored_or_unscored_count);
        let manifest = EpochManifest {
            schema_version: EPOCH_MANIFEST_SCHEMA_VERSION.to_owned(),
            epoch_index,
            epoch_dir_name: epoch_dir_name.clone(),
            seed: Some(config.seed),
            partition: Some(config.partition),
            renderer_id: Some(
                active_renderer_id(config.effective_use_independent_renderer()).to_owned(),
            ),
            evidence_tier: config.evidence_tier().to_owned(),
            cartridge_sha256: cartridge_sha256.clone(),
            lowered_plan_sha256,
            model_compatibility_family: executor.model_family_id().to_owned(),
            git_sha,
            parent_epoch_index,
            started_at_utc: format_now_utc_rfc3339(),
            anchor_delta: anchor_delta.clone(),
            censored_or_unscored_count: anchor_censored,
        };
        write_epoch_manifest_atomic(&epoch_dir, &manifest)?;

        // Flip `<run_dir>/current` strictly AFTER `hot_mount_cartridge`, `replay_anchors`, and
        // `epoch_manifest.json` succeed so `current` never targets a failed or half-initialized epoch.
        flip_current(&config.run_dir, &epoch_dir_name, epoch_index)?;

        Ok(ActiveEpochCapsule {
            epoch_dir: epoch_dir.clone(),
            manifest,
            epoch_index,
            epoch_dir_name,
            cartridge_sha256,
            anchor_delta,
            results_file,
            failures_file,
            fresh_twins_evaluated: 0,
            fresh_both_correct: 0,
            censored_or_unscored_count: 0,
            fresh_outcomes: Vec::new(),
            replayed_outcomes,
        })
    })();

    if init_res.is_err() {
        let _ = fs::remove_dir_all(&epoch_dir);
    }
    init_res
}

/// Stream lazy generated `TwinPair`s (`0, 1, 2, ...` up to optional `max_items`), polling
/// `watch_cartridge` SHA-256 between items to roll cleanly into `epochs/epoch_NNNN_<sha8>/`
/// (`epoch_manifest.json`, `cartridge_snapshot.json`, `anchor_replay.jsonl`, `results.jsonl`,
/// `failures.jsonl`, `xrays/`, and `<run_dir>/current` symlink).
pub fn run_unbounded_category_epoch_stream<E: LiveTwinEpochExecutor>(
    config: &EpochStreamConfig,
    executor: &mut E,
) -> Result<Vec<EpochTransitionRecord>> {
    let mut driver = EpochStreamDriver::new(config.clone())?;
    driver.run(executor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nursery_cmd::category::INDEPENDENT_AUTHOR_RENDERER_ID;
    use portia_nursery::category::{
        CategoryVerdict, ContentVerdict, ContractVerdict, DiscourseTwinKind, ExpectedRoute,
        ObservedRoute, ReductionTwinKind, RouteVerdict, Scoreability, TerminationVerdict,
        TwinMorphism,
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

    fn unscored_verdict() -> (TwinOutcomeClass, TwinPairVerdict) {
        let mk_open = || CategoryVerdict {
            scoreability: Scoreability::UnscoredOpenRoute,
            route: RouteVerdict::Matched {
                route: ExpectedRoute::OpenNaturalCoT,
            },
            content: ContentVerdict::UnscoredOpen,
            contract: ContractVerdict::NotApplicable,
            termination: TerminationVerdict::CleanStop,
        };
        (
            TwinOutcomeClass::CensoredOrUnscored,
            TwinPairVerdict {
                left: mk_open(),
                right: mk_open(),
                outcome_class: TwinOutcomeClass::CensoredOrUnscored,
            },
        )
    }

    struct MockSwapExecutor {
        run_dir: PathBuf,
        watch_path: Option<PathBuf>,
        mounted_epoch: usize,
        mounted_snapshots: Vec<(PathBuf, String)>,
        fail_mount_on_call: Option<usize>,
        last_tokens: Option<(TwinSideTokenIds, TwinSideTokenIds)>,
        seen_current_during_mount_or_replay: Vec<Option<PathBuf>>,
        fresh_seen: BTreeSet<usize>,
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
            self.seen_current_during_mount_or_replay
                .push(fs::read_link(self.run_dir.join("current")).ok());
            if self.fail_mount_on_call == Some(self.mounted_snapshots.len()) {
                anyhow::bail!("simulated hot_mount_cartridge failure");
            }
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
            let is_fresh = self.fresh_seen.insert(pair_idx);
            if !is_fresh {
                // Anchor replay: `<run_dir>/current` must still point to parent epoch!
                self.seen_current_during_mount_or_replay
                    .push(fs::read_link(self.run_dir.join("current")).ok());
            }
            self.last_tokens = Some((
                TwinSideTokenIds {
                    prompt_token_ids: vec![10, 20, pair_idx as u32],
                    emitted_token_ids: vec![100, 151_645],
                    raw_stop_token_id: Some(151_645),
                    active_bank: Some(CartridgeBank::Base),
                    register_mux_sha256: None,
                },
                TwinSideTokenIds {
                    prompt_token_ids: vec![30, 40, pair_idx as u32],
                    emitted_token_ids: vec![200, 151_645],
                    raw_stop_token_id: Some(151_645),
                    active_bank: Some(CartridgeBank::Base),
                    register_mux_sha256: None,
                },
            ));
            let res = if pair_idx == 2 {
                unscored_verdict()
            } else {
                match self.mounted_epoch {
                    0 => dummy_verdict(!pair_idx.is_multiple_of(2), true),
                    1 => dummy_verdict(pair_idx == 0 || !pair_idx.is_multiple_of(2), true),
                    _ => dummy_verdict(true, true),
                }
            };
            if is_fresh {
                if let Some(ref wp) = self.watch_path {
                    if pair_idx == 2 && self.mounted_epoch == 0 {
                        fs::write(wp, br#"{"cartridge":"v1","lowered_plan_sha256":"plan1"}"#)?;
                    } else if pair_idx == 4 && self.mounted_epoch == 1 {
                        fs::write(wp, br#"{"cartridge":"v2","lowered_plan_sha256":"plan2"}"#)?;
                    }
                }
            }
            Ok(res)
        }

        fn take_last_twin_token_ids(&mut self) -> Option<(TwinSideTokenIds, TwinSideTokenIds)> {
            self.last_tokens.take()
        }
    }

    #[test]
    fn twelve_consecutive_pairs_cover_all_twelve_recipes_and_cache_single_pass() {
        let cfg = EpochStreamConfig {
            run_dir: PathBuf::from("/tmp/unused"),
            seed: 2026,
            partition: CategoryPartition::InternalFresh,
            domain: None,
            use_independent_renderer: true,
            max_items: Some(12),
            watch_cartridge: None,
            max_anchor_replays_per_epoch: 4,
        };
        let mut cache = TwinPairStreamCache::new();
        let mut disc_kinds = BTreeSet::new();
        let mut red_kinds = BTreeSet::new();

        for pair_idx in 0..12usize {
            let left_domain = cache
                .world_and_tape_for_side(&cfg, pair_idx, 0)
                .0
                .root_id()
                .domain;
            let right_domain = cache
                .world_and_tape_for_side(&cfg, pair_idx, 1)
                .0
                .root_id()
                .domain;
            assert_eq!(left_domain, right_domain);
            let pair = cache.get_or_generate(&cfg, pair_idx);
            match &pair.morphism {
                TwinMorphism::Discourse(kind) => {
                    let tag = match kind {
                        DiscourseTwinKind::ScopeFlip {
                            left_scope,
                            right_scope,
                            left_disposition,
                            right_disposition,
                            ..
                        } => format!(
                            "scope:{left_scope:?}/{left_disposition:?}->{right_scope:?}/{right_disposition:?}"
                        ),
                        DiscourseTwinKind::GenreFlip { .. } => "genre_flip".to_owned(),
                        DiscourseTwinKind::CompletionBoundaryFlip { .. } => {
                            "completion_boundary_flip".to_owned()
                        }
                        DiscourseTwinKind::ContractSatisfiabilityFlip { .. } => {
                            "contract_satisfiability_flip".to_owned()
                        }
                    };
                    disc_kinds.insert(tag);
                }
                TwinMorphism::Reduction(kind) => {
                    let tag = match kind {
                        ReductionTwinKind::ReducibilityFlip { .. } => "reducibility_flip",
                        ReductionTwinKind::PremiseDropUnderdetermined { .. } => "premise_drop",
                        ReductionTwinKind::PremiseConflictInjection { .. } => "premise_conflict",
                        ReductionTwinKind::ScaleMorphismTwin { .. } => "scale_swap",
                        ReductionTwinKind::SkinOrShotFlip { .. } => "skin_or_shot_flip",
                        ReductionTwinKind::IndirectAttributeToggle { .. } => "indirect_toggle",
                    };
                    red_kinds.insert(tag);
                }
            }
        }
        assert_eq!(
            cache.generated_pair_count(),
            12,
            "24 side lookups across 12 pairs must generate each TwinPair once"
        );
        assert_eq!(disc_kinds.len(), DiscourseTwinRecipe::ALL.len());
        assert_eq!(red_kinds.len(), ReductionTwinRecipe::ALL.len());
        assert_eq!(active_renderer_id(false), "w4a_primary_v1");
        assert_eq!(active_renderer_id(true), INDEPENDENT_AUTHOR_RENDERER_ID);
    }

    #[test]
    fn epoch_stream_handles_resume_post_replay_flip_censored_counts_and_failure_tokens() {
        let tmp = tempfile::tempdir().unwrap();

        // 1. Stock run + non-truncating resume on the same `<run_dir>`:
        let stock_run = tmp.path().join("stock_run");
        let mut stock_exec = MockSwapExecutor {
            run_dir: stock_run.clone(),
            watch_path: None,
            mounted_epoch: 0,
            mounted_snapshots: Vec::new(),
            fail_mount_on_call: None,
            last_tokens: None,
            seen_current_during_mount_or_replay: Vec::new(),
            fresh_seen: BTreeSet::new(),
        };
        let stock_recs_1 = run_unbounded_category_epoch_stream(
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
        assert_eq!(stock_recs_1.len(), 1);
        assert_eq!(stock_recs_1[0].epoch_dir_name, "epoch_0000_stock000");

        let stock_recs_2 = run_unbounded_category_epoch_stream(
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
        assert_eq!(stock_recs_2.len(), 1);
        assert_eq!(stock_recs_2[0].epoch_index, 1);
        assert_eq!(stock_recs_2[0].epoch_dir_name, "epoch_0001_stock000");

        let resumed_index: Vec<EpochTransitionRecord> =
            fs::read_to_string(stock_run.join("stream_index.jsonl"))
                .unwrap()
                .lines()
                .map(|l| serde_json::from_str(l).unwrap())
                .collect();
        assert_eq!(
            resumed_index.len(),
            2,
            "resuming on existing run_dir must append to stream_index.jsonl without truncating"
        );
        assert_eq!(resumed_index[0].epoch_index, 0);
        assert_eq!(resumed_index[1].epoch_index, 1);

        // 2. Watched cartridge hot-reload: verify post-replay `current` flip, CensoredOrUnscored
        //    tallies, and `failures.jsonl` token persistence:
        let watched_path = tmp.path().join("live_cartridge.json");
        let v0_bytes = br#"{"cartridge":"v0","lowered_plan_sha256":"plan0"}"#;
        fs::write(&watched_path, v0_bytes).unwrap();
        let watch_run = tmp.path().join("watch_run");
        let mut watch_exec = MockSwapExecutor {
            run_dir: watch_run.clone(),
            watch_path: Some(watched_path.clone()),
            mounted_epoch: 0,
            mounted_snapshots: Vec::new(),
            fail_mount_on_call: None,
            last_tokens: None,
            seen_current_during_mount_or_replay: Vec::new(),
            fresh_seen: BTreeSet::new(),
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

        // During Epoch 0 mount, `current` did not exist yet; during Epoch 1 mount & anchor replays,
        // `current` still pointed to Epoch 0 (never flipped prematurely before replay finished!).
        assert_eq!(watch_exec.seen_current_during_mount_or_replay[0], None);
        let ep0_rel = Path::new("epochs").join(&recs[0].epoch_dir_name);
        assert_eq!(
            watch_exec.seen_current_during_mount_or_replay[1],
            Some(ep0_rel.clone())
        );
        assert_eq!(
            watch_exec.seen_current_during_mount_or_replay[2],
            Some(ep0_rel.clone())
        );

        assert_eq!(recs.len(), 3);
        assert_eq!(recs[0].censored_or_unscored_count, 1);
        let ep0_manifest: EpochManifest = serde_json::from_slice(
            &fs::read(
                watch_run
                    .join(&ep0_rel)
                    .join("epoch_manifest.json"),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(ep0_manifest.censored_or_unscored_count, 1);

        let ep0_failures: Vec<StreamedTwinFailureRecord> =
            fs::read_to_string(watch_run.join(&ep0_rel).join("failures.jsonl"))
                .unwrap()
                .lines()
                .map(|l| serde_json::from_str(l).unwrap())
                .collect();
        // Epoch 0 evaluated pairs 0 (fail left), 1 (pass), 2 (CensoredOrUnscored -> NOT a binary failure!).
        assert_eq!(ep0_failures.len(), 1);
        assert_eq!(ep0_failures[0].pair_idx, 0);
        assert_eq!(ep0_failures[0].failed_side, "left");
        assert_eq!(ep0_failures[0].renderer_id, INDEPENDENT_AUTHOR_RENDERER_ID);
        assert_eq!(ep0_failures[0].prompt_token_ids, vec![10, 20, 0]);
        assert_eq!(ep0_failures[0].emitted_token_ids, vec![100, 151_645]);
        assert_eq!(ep0_failures[0].right_prompt_token_ids, vec![30, 40, 0]);

        let d1 = recs[1].anchor_delta.as_ref().unwrap();
        assert_eq!(d1.censored_or_unscored_count, 1);
        assert_eq!(d1.pass_to_fail_regressions, 0);

        // 3. Failed `hot_mount_cartridge` on resume leaves `<run_dir>/current` intact at Epoch 2:
        fs::write(&watched_path, br#"{"cartridge":"v_broken"}"#).unwrap();
        let mut fail_exec = MockSwapExecutor {
            run_dir: watch_run.clone(),
            watch_path: Some(watched_path),
            mounted_epoch: 0,
            mounted_snapshots: Vec::new(),
            fail_mount_on_call: Some(0),
            last_tokens: None,
            seen_current_during_mount_or_replay: Vec::new(),
            fresh_seen: BTreeSet::new(),
        };
        assert!(run_unbounded_category_epoch_stream(
            &EpochStreamConfig {
                run_dir: watch_run.clone(),
                seed: 42,
                partition: CategoryPartition::InternalDev,
                domain: None,
                use_independent_renderer: true,
                max_items: Some(1),
                watch_cartridge: fail_exec.watch_path.clone(),
                max_anchor_replays_per_epoch: 4,
            },
            &mut fail_exec,
        )
        .is_err());
        assert_eq!(
            fs::read_link(watch_run.join("current")).unwrap(),
            Path::new("epochs").join(&recs[2].epoch_dir_name)
        );
    }

    #[test]
    fn wsm_astra_a14_internal_fresh_enforces_independent_renderer_blocks_watch_resume_and_redacts_flares(
    ) {
        let tmp = tempfile::tempdir().unwrap();
        let watched = tmp.path().join("cart.json");
        fs::write(&watched, br#"{"cartridge":"v0"}"#).unwrap();

        // 1. Primary renderer reuse (`use_independent_renderer: false`) rejected on `InternalFresh`.
        let err_primary = EpochStreamDriver::new(EpochStreamConfig {
            run_dir: tmp.path().join("fresh_bad_renderer"),
            seed: 101,
            partition: CategoryPartition::InternalFresh,
            domain: None,
            use_independent_renderer: false,
            max_items: Some(1),
            watch_cartridge: None,
            max_anchor_replays_per_epoch: 16,
        })
        .err()
        .expect("InternalFresh with PrimaryCategoryRenderer must fail closed");
        assert!(
            err_primary
                .to_string()
                .contains("use_independent_renderer = true"),
            "got {err_primary}"
        );

        // 2. `--watch-cartridge` multi-epoch hot-reload rejected on `InternalFresh`.
        let err_watch = EpochStreamDriver::new(EpochStreamConfig {
            run_dir: tmp.path().join("fresh_bad_watch"),
            seed: 101,
            partition: CategoryPartition::InternalFresh,
            domain: None,
            use_independent_renderer: true,
            max_items: Some(1),
            watch_cartridge: Some(watched),
            max_anchor_replays_per_epoch: 16,
        })
        .err()
        .expect("InternalFresh with watch_cartridge must fail closed");
        assert!(
            err_watch.to_string().contains("watch-cartridge"),
            "got {err_watch}"
        );

        // 3. Single-epoch `InternalFresh` holdout stream stamps `evidence_tier = "frozen_holdout"`,
        //    sets `effective_max_anchor_replays = 0`, withholds raw prompt/token text from
        //    `failures.jsonl`, and blocks subsequent resume on the same `run_dir`.
        let fresh_dir = tmp.path().join("fresh_holdout_run");
        let fresh_cfg = EpochStreamConfig {
            run_dir: fresh_dir.clone(),
            seed: 202,
            partition: CategoryPartition::InternalFresh,
            domain: Some(CategoryDomainKind::Discourse),
            use_independent_renderer: true,
            max_items: Some(2),
            watch_cartridge: None,
            max_anchor_replays_per_epoch: 16,
        };
        assert_eq!(fresh_cfg.effective_max_anchor_replays(), 0);
        assert_eq!(fresh_cfg.evidence_tier(), EVIDENCE_TIER_FROZEN_HOLDOUT);

        let mut exec = MockSwapExecutor {
            run_dir: fresh_dir.clone(),
            watch_path: None,
            mounted_epoch: 0,
            mounted_snapshots: Vec::new(),
            fail_mount_on_call: None,
            last_tokens: None,
            seen_current_during_mount_or_replay: Vec::new(),
            fresh_seen: BTreeSet::new(),
        };
        let recs = run_unbounded_category_epoch_stream(&fresh_cfg, &mut exec).unwrap();
        assert_eq!(recs.len(), 1);
        assert!(recs[0].anchor_delta.is_none());

        let ep_dir = fresh_dir.join("epochs").join(&recs[0].epoch_dir_name);
        let manifest: EpochManifest =
            serde_json::from_slice(&fs::read(ep_dir.join("epoch_manifest.json")).unwrap()).unwrap();
        assert_eq!(manifest.evidence_tier, EVIDENCE_TIER_FROZEN_HOLDOUT);
        assert_eq!(
            manifest.renderer_id.as_deref(),
            Some(INDEPENDENT_AUTHOR_RENDERER_ID)
        );

        let failures: Vec<StreamedTwinFailureRecord> =
            fs::read_to_string(ep_dir.join("failures.jsonl"))
                .unwrap()
                .lines()
                .map(|l| serde_json::from_str(l).unwrap())
                .collect();
        assert_eq!(failures.len(), 1);
        let f0 = &failures[0];
        assert_eq!(f0.evidence_tier, EVIDENCE_TIER_FROZEN_HOLDOUT);
        assert!(f0.holdout_prompt_and_tokens_withheld);
        assert!(f0.user_prompt.is_empty());
        assert!(f0.left_user_prompt.is_empty());
        assert!(f0.right_user_prompt.is_empty());
        assert!(f0.prompt_token_ids.is_empty());
        assert!(f0.emitted_token_ids.is_empty());
        assert!(f0.left_prompt_token_ids.is_empty());
        assert!(f0.left_emitted_token_ids.is_empty());
        assert!(f0.right_prompt_token_ids.is_empty());
        assert!(f0.right_emitted_token_ids.is_empty());
        assert_eq!(f0.raw_stop_token_id, None);
        assert_eq!(f0.left_raw_stop_token_id, None);
        assert_eq!(f0.right_raw_stop_token_id, None);

        // Second evaluation/resume on an already-evaluated `InternalFresh` `run_dir` fails closed!
        let err_resume = run_unbounded_category_epoch_stream(&fresh_cfg, &mut exec)
            .expect_err("resuming InternalFresh holdout run_dir must fail closed");
        assert!(
            err_resume.to_string().contains("forbids multi-epoch resume"),
            "got {err_resume}"
        );
    }

    #[test]
    fn wsm_astra_c5_calibration_fit_primary_vs_internal_fresh_independent_renderer_4gram_bounds() {
        use portia_nursery::category::PartitionOverlapReport;

        let primary = PrimaryCategoryRenderer;
        let independent = IndependentAuthorRenderer::new();
        let mut fit_prompts = Vec::new();
        let mut fit_ents = BTreeSet::new();
        let mut fresh_prompts = Vec::new();
        let mut fresh_ents = BTreeSet::new();

        for i in 0u64..24 {
            let fit_d = generate_discourse_twin_pair(
                LatentRootId::new(
                    CategoryPartition::CalibrationFit,
                    CategoryDomainKind::Discourse,
                    50_000 + i,
                    i,
                ),
                DiscourseTwinRecipe::ALL[(i as usize) % DiscourseTwinRecipe::ALL.len()],
            );
            let mut lt = fit_d.left_tape.sub_tape(1);
            let mut rt = fit_d.right_tape.sub_tape(2);
            let dp = primary
                .render_fit_only_twin(&fit_d, &mut lt, &mut rt)
                .expect("CalibrationFit renders on PrimaryCategoryRenderer");
            fit_prompts.push(dp.left.user_prompt);
            fit_prompts.push(dp.right.user_prompt);
            if let CategoryWorldSpec::Discourse(l) = &fit_d.left {
                for e in l.referenced_entities() {
                    fit_ents.insert(e.surface_ident);
                }
            }

            let fit_r = generate_reduction_twin_pair(
                LatentRootId::new(
                    CategoryPartition::CalibrationFit,
                    CategoryDomainKind::Reduction,
                    60_000 + i,
                    i,
                ),
                ReductionTwinRecipe::ALL[(i as usize) % ReductionTwinRecipe::ALL.len()],
            );
            let mut rlt = fit_r.left_tape.sub_tape(3);
            let mut rrt = fit_r.right_tape.sub_tape(4);
            let rp = primary
                .render_fit_only_twin(&fit_r, &mut rlt, &mut rrt)
                .expect("CalibrationFit reduction renders on PrimaryCategoryRenderer");
            fit_prompts.push(rp.left.user_prompt);
            fit_prompts.push(rp.right.user_prompt);
            if let CategoryWorldSpec::Reduction(l) = &fit_r.left {
                for e in l.referenced_entities() {
                    fit_ents.insert(e.surface_ident);
                }
            }

            let fresh_d = generate_discourse_twin_pair(
                LatentRootId::new(
                    CategoryPartition::InternalFresh,
                    CategoryDomainKind::Discourse,
                    50_000 + i,
                    i,
                ),
                DiscourseTwinRecipe::ALL[(i as usize) % DiscourseTwinRecipe::ALL.len()],
            );
            let mut flt = fresh_d.left_tape.sub_tape(1);
            let mut frt = fresh_d.right_tape.sub_tape(2);
            let fdp = independent.render_twin(&fresh_d, &mut flt, &mut frt);
            fresh_prompts.push(fdp.left.user_prompt);
            fresh_prompts.push(fdp.right.user_prompt);
            if let CategoryWorldSpec::Discourse(l) = &fresh_d.left {
                for e in l.referenced_entities() {
                    fresh_ents.insert(e.surface_ident);
                }
            }

            let fresh_r = generate_reduction_twin_pair(
                LatentRootId::new(
                    CategoryPartition::InternalFresh,
                    CategoryDomainKind::Reduction,
                    60_000 + i,
                    i,
                ),
                ReductionTwinRecipe::ALL[(i as usize) % ReductionTwinRecipe::ALL.len()],
            );
            let mut frlt = fresh_r.left_tape.sub_tape(3);
            let mut frrt = fresh_r.right_tape.sub_tape(4);
            let frp = independent.render_twin(&fresh_r, &mut frlt, &mut frrt);
            fresh_prompts.push(frp.left.user_prompt);
            fresh_prompts.push(frp.right.user_prompt);
            if let CategoryWorldSpec::Reduction(l) = &fresh_r.left {
                for e in l.referenced_entities() {
                    fresh_ents.insert(e.surface_ident);
                }
            }
        }

        let report = PartitionOverlapReport::compute(
            CategoryPartition::CalibrationFit,
            &fit_prompts,
            &fit_ents,
            CategoryPartition::InternalFresh,
            &fresh_prompts,
            &fresh_ents,
        );
        assert_eq!(report.exact_prompt_collisions, 0);
        assert!(report.shared_entity_idents.is_empty());
        assert!(report.left_4grams_total >= 400 && report.right_4grams_total >= 400);
        assert!(
            report.min_side_4gram_overlap_rate() <= 0.01 && report.shared_4gram_jaccard() <= 0.005,
            "CalibrationFit (PrimaryCategoryRenderer) vs InternalFresh (IndependentAuthorRenderer) exceeded 4-gram overlap bound: {report:?}"
        );
    }
}
