//! Open-ended lazy `ChoiceTape` generator stream with live mid-stream `--watch-cartridge` hot-reload
//! into immutable per-epoch time-capsule directories (`epochs/epoch_NNNN_<sha8>/`, `Brick 2B5` / `2C4`).

use crate::category::IndependentAuthorRenderer;
use anyhow::{bail, ensure, Context, Result};
use portia_core::CartridgeBank;
use portia_worlds_extra::category::reduction::quantitative::{
    generate_quantitative_twin, Domain as QuantitativeDomain, MagnitudeProfile, QUANTITATIVE_RENDERER_ID,
};
use portia_worlds_extra::category::{
    generate_discourse_twin_pair, generate_reduction_twin_pair,
    CategoryDomainKind, CategoryPartition, CategoryWorldSpec,
    ChoiceTape, DiscourseTwinRecipe, LatentRootId, PrimaryCategoryRenderer, ReductionTwinRecipe,
    RenderedTwinPrompts, TwinOutcomeClass, TwinPair, TwinPairVerdict, WorldRenderer,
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

/// Procedural world generator source for `wsm export-fit-bank`, `wsm harvest`, and `wsm stream`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WsmWorldSource {
    /// Default Category I (`Discourse`) & Category II (`Reduction`) twin generators.
    #[default]
    Category,
    /// Coherent quantitative twins with disjoint Fit, Dev and Fresh domains.
    Quantitative,
}

impl WsmWorldSource {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Category => "category",
            Self::Quantitative => "quantitative",
        }
    }

    pub(crate) fn validate_stream(self, config: &EpochStreamConfig) -> Result<()> {
        if self == Self::Quantitative {
            ensure!(
                !config.use_independent_renderer,
                "--world-source quantitative cannot be combined with --independent-renderer"
            );
            ensure!(
                config.domain != Some(CategoryDomainKind::Discourse),
                "--world-source quantitative produces reduction worlds only"
            );
        }
        Ok(())
    }

    #[must_use]
    pub fn from_cli_slug(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "category" | "default" | "all" => Some(Self::Category),
            "quantitative" => Some(Self::Quantitative),
            _ => None,
        }
    }
}

impl std::fmt::Display for WsmWorldSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The renderer that supplies the actual prompt pair to a worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamRenderer {
    CategoryPrimary,
    CategoryIndependent,
    Quantitative,
}

impl StreamRenderer {
    pub fn for_stream(source: WsmWorldSource, config: &EpochStreamConfig) -> Self {
        match source {
            WsmWorldSource::Category if config.effective_use_independent_renderer() => Self::CategoryIndependent,
            WsmWorldSource::Category => Self::CategoryPrimary,
            WsmWorldSource::Quantitative => Self::Quantitative,
        }
    }
}

/// A pinned weight file is mounted once. Only a watched file can advance an epoch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamCartridge {
    Stock,
    Pinned(PathBuf),
    Watch(PathBuf),
}

impl StreamCartridge {
    pub fn initial_path(&self) -> Option<&Path> {
        match self {
            Self::Stock => None,
            Self::Pinned(path) | Self::Watch(path) => Some(path),
        }
    }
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
    pub cartridge: StreamCartridge,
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
            && !matches!(self.cartridge, StreamCartridge::Watch(_))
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CategoryDomainSelection {
    Alternating,
    Fixed(CategoryDomainKind),
}

impl EpochStreamConfig {
    fn domain_selection(&self) -> CategoryDomainSelection {
        self.domain.map_or(
            CategoryDomainSelection::Alternating,
            CategoryDomainSelection::Fixed,
        )
    }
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub magnitude_band: Option<MagnitudeProfile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantitative_domains: Option<[QuantitativeDomain; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain_selection: Option<CategoryDomainSelection>,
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

#[derive(Debug)]
pub struct StreamTwin {
    pub pair: TwinPair,
    pub rendered: RenderedTwinPrompts,
}

pub struct TwinEvaluation {
    pub verdict: TwinPairVerdict,
    pub tokens: Option<(TwinSideTokenIds, TwinSideTokenIds)>,
}

/// Trait abstracting warm-worker twin evaluation & millisecond `mount_banks` hot-swap so offline
/// `< 2s` unit/proptests verify per-epoch directory creation, `current` symlink updates,
/// `cartridge_snapshot.json` freezing, and `anchor_replay.jsonl` without requiring a GPU.
pub trait LiveTwinEpochExecutor {
    fn model_family_id(&self) -> &str;
    /// Manifest digest acknowledged by the resident worker at its initial mount.
    fn mounted_cartridge_sha256(&self) -> Option<&str> { None }
    fn hot_mount_cartridge(
        &mut self,
        cartridge_json_path: &Path,
        expected_sha256: &str,
    ) -> Result<()>;
    fn evaluate_twin(&mut self, twin: &StreamTwin) -> Result<TwinEvaluation>;
}

/// Single-pass `TwinPair` cache ensuring each `pair_idx` is synthesized once across `side = 0` (`left`),
/// `side = 1` (`right`), failure prompt rendering, and parent-epoch anchor replays.
#[derive(Debug, Default)]
pub struct TwinPairStreamCache {
    pairs: BTreeMap<TwinCacheKey, StreamTwin>,
    generated_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct TwinCacheKey {
    pair_idx: usize,
    seed: u64,
    partition: CategoryPartition,
    domain: Option<CategoryDomainKind>,
    renderer: &'static str,
    world_source: WsmWorldSource,
    magnitude_band: MagnitudeProfile,
}

impl TwinPairStreamCache {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get_or_generate(&mut self, config: &EpochStreamConfig, pair_idx: usize) -> &TwinPair {
        &self
            .get_or_generate_with_source(
                config,
                WsmWorldSource::Category,
                MagnitudeProfile::Mixed,
                pair_idx,
            )
            .expect("Category generation covers all partitions")
            .pair
    }

    pub fn get_or_generate_with_source(
        &mut self,
        config: &EpochStreamConfig,
        world_source: WsmWorldSource,
        magnitude_band: MagnitudeProfile,
        pair_idx: usize,
    ) -> Result<&StreamTwin> {
        world_source.validate_stream(config)?;
        let key = TwinCacheKey {
            pair_idx,
            seed: config.seed,
            partition: config.partition,
            domain: config.domain,
            renderer: active_renderer_id_for_source(config, world_source),
            world_source,
            magnitude_band,
        };
        if !self.pairs.contains_key(&key) {
            if self.pairs.len() >= MAX_CACHED_STREAM_PAIRS {
                let _ = self.pairs.pop_first();
            }
            let pair =
                generate_stream_twin_pair_with_source(config, world_source, magnitude_band, pair_idx)?;
            self.generated_count += 1;
            self.pairs.insert(key, pair);
        }
        Ok(&self.pairs[&key])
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
    world_source: WsmWorldSource,
    magnitude_band: MagnitudeProfile,
    git_sha: Option<String>,
    stream_index_file: File,
    next_epoch_index: usize,
    resume_parent_epoch_index: Option<usize>,
    resume_parent_anchors: Vec<(usize, TwinOutcomeClass)>,
    start_pair_idx: usize,
    pair_cache: TwinPairStreamCache,
    needs_rescan: bool,
}

impl EpochStreamDriver {
    pub fn new(config: EpochStreamConfig) -> Result<Self> {
        Self::new_with_source(
            config,
            WsmWorldSource::Category,
            MagnitudeProfile::Mixed,
        )
    }

    pub fn new_with_source(
        config: EpochStreamConfig,
        world_source: WsmWorldSource,
        magnitude_band: MagnitudeProfile,
    ) -> Result<Self> {
        world_source.validate_stream(&config)?;
        if config.partition == CategoryPartition::InternalFresh {
            ensure!(
                world_source == WsmWorldSource::Quantitative || config.use_independent_renderer,
                "InternalFresh holdout stream requires use_independent_renderer = true (primary fit renderer reuse is forbidden on InternalFresh)"
            );
            ensure!(
                !matches!(config.cartridge, StreamCartridge::Watch(_)),
                "InternalFresh holdout stream forbids --watch-cartridge multi-epoch hot-reload"
            );
        }
        let epochs_dir = config.run_dir.join("epochs");
        fs::create_dir_all(&epochs_dir)
            .with_context(|| format!("failed to create {}", epochs_dir.display()))?;
        let resume = scan_existing_epochs(&epochs_dir, &config, world_source, magnitude_band)?;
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
            world_source,
            magnitude_band,
            git_sha,
            stream_index_file,
            next_epoch_index: resume.next_epoch_index,
            resume_parent_epoch_index: resume.parent_epoch_index,
            resume_parent_anchors: resume.parent_anchors,
            start_pair_idx: resume.next_pair_idx,
            pair_cache: TwinPairStreamCache::new(),
            needs_rescan: false,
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
        ensure!(
            !self.needs_rescan,
            "epoch run interrupted; reopen the driver to rescan committed evidence"
        );
        let initial_payload = match self.config.cartridge.initial_path() {
            Some(path) => Some(read_sha256(path)?),
            None => None,
        };
        let mut epoch_index = self.next_epoch_index;
        let mut next_epoch_index = epoch_index
            .checked_add(1)
            .context("epoch index exhausted")?;
        let mut next_pair_idx = self.start_pair_idx;
        next_pair_idx
            .checked_add(self.config.max_items.unwrap_or(1))
            .context("pair index exhausted")?;
        let parent_anchors = self.resume_parent_anchors.clone();
        let epochs_dir = self.config.run_dir.join("epochs");
        let _lock = storage::reserve_epoch_writer(&epochs_dir)?;
        ensure!(self.config.partition != CategoryPartition::InternalFresh || epoch_index == 0,
            "InternalFresh permits one frozen epoch per run directory");
        self.needs_rescan = true;
        ensure!(
            storage::list_epoch_dirs(&epochs_dir)?.0 == epoch_index,
            "stale epoch cursor; reopen the driver to rescan committed evidence"
        );
        let mut active = open_epoch(
            self,
            executor,
            epoch_index,
            self.resume_parent_epoch_index,
            &parent_anchors,
            initial_payload,
        )?;

        let renderer_id = active_renderer_id_for_source(&self.config, self.world_source);
        let evidence_tier = self.config.evidence_tier();
        let mut transitions = Vec::new();

        while self
            .config
            .max_items
            .is_none_or(|limit| next_pair_idx - self.start_pair_idx < limit)
        {
            let pair_idx = next_pair_idx;
            next_pair_idx = pair_idx.checked_add(1).context("pair index exhausted")?;

            if pair_idx != self.start_pair_idx {
                if let StreamCartridge::Watch(ref watch_path) = self.config.cartridge {
                    ensure!(
                        self.config.partition != CategoryPartition::InternalFresh,
                        "InternalFresh holdout stream forbids mid-stream cartridge hot-reload"
                    );
                    let (bytes, sha256) = read_sha256(watch_path)?;
                    if active.cartridge_sha256.as_deref() != Some(sha256.as_str()) {
                        epoch_index = next_epoch_index;
                        next_epoch_index = epoch_index
                            .checked_add(1)
                            .context("epoch index exhausted")?;
                        let prev_idx = active.epoch_index;
                        let (rec, parent_anchors) = active.seal_and_into_transition_record()?;
                        append_jsonl_unbuffered(&mut self.stream_index_file, &rec, "stream_index")?;
                        transitions.push(rec);

                        active = open_epoch(
                            self,
                            executor,
                            epoch_index,
                            Some(prev_idx),
                            &parent_anchors,
                            Some((bytes, sha256)),
                        )?;
                    }
                }
            }

            let twin = self.pair_cache.get_or_generate_with_source(
                &self.config,
                self.world_source,
                self.magnitude_band,
                pair_idx,
            )?;
            let pair_id = twin.pair.pair_id.clone();
            let domain = twin.pair.root_id.domain;
            let held_constant_digest = hex::encode(twin.pair.held_constant_digest);
            let TwinEvaluation {
                verdict,
                tokens: captured_tokens,
            } = executor.evaluate_twin(twin)?;
            let outcome_class = verdict.outcome_class;
            let rendered = &twin.rendered;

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
                renderer_id: renderer_id.to_owned(),
                evidence_tier: evidence_tier.to_owned(),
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
                        (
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
                        left_user_prompt: rendered.left.user_prompt.clone(),
                        left_prompt_token_ids: left_toks.prompt_token_ids,
                        left_emitted_token_ids: left_toks.emitted_token_ids,
                        left_raw_stop_token_id: left_toks.raw_stop_token_id,
                        left_active_bank: left_toks.active_bank,
                        left_register_mux_sha256: left_toks.register_mux_sha256,
                        right_user_prompt: rendered.right.user_prompt.clone(),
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

        self.next_epoch_index = next_epoch_index;
        self.resume_parent_epoch_index = Some(final_epoch_index);
        self.resume_parent_anchors = final_anchors;
        self.start_pair_idx = next_pair_idx;
        self.needs_rescan = false;

        Ok(transitions)
    }
}

mod twins;
pub use twins::{
    active_renderer_id, active_renderer_id_for_source, generate_stream_twin_pair,
    generate_stream_twin_pair_with_source,
};

/// Stream lazy generated `TwinPair`s (`0, 1, 2, ...` up to optional `max_items`), polling
/// `watch_cartridge` SHA-256 between items to roll cleanly into `epochs/epoch_NNNN_<sha8>/`
/// (`epoch_manifest.json`, `cartridge_snapshot.json`, `anchor_replay.jsonl`, `results.jsonl`,
/// `failures.jsonl`, `xrays/`, and `<run_dir>/current` symlink).
pub fn run_unbounded_category_epoch_stream<E: LiveTwinEpochExecutor>(
    config: &EpochStreamConfig,
    executor: &mut E,
) -> Result<Vec<EpochTransitionRecord>> {
    run_unbounded_category_epoch_stream_with_source(
        config,
        WsmWorldSource::Category,
        MagnitudeProfile::Mixed,
        executor,
    )
}

/// Stream lazy generated `TwinPair`s with explicit [`WsmWorldSource`] (`Category` or `Quantitative`)
/// and [`MagnitudeProfile`] (`Standard`, `GsmHard`, `Mixed`).
pub fn run_unbounded_category_epoch_stream_with_source<E: LiveTwinEpochExecutor>(
    config: &EpochStreamConfig,
    world_source: WsmWorldSource,
    magnitude_band: MagnitudeProfile,
    executor: &mut E,
) -> Result<Vec<EpochTransitionRecord>> {
    let mut driver =
        EpochStreamDriver::new_with_source(config.clone(), world_source, magnitude_band)?;
    driver.run(executor)
}

mod records;
use records::{ActiveEpochCapsule, AnchorReplayRecord, ResumeScanState, StreamedTwinResultRecord};
mod storage;
use storage::{
    append_jsonl_synced, append_jsonl_unbuffered, extract_lowered_plan_sha256, flip_current,
    format_now_utc_rfc3339, read_sha256, resolve_head_git_sha, scan_existing_epochs,
    write_epoch_manifest_atomic,
};
mod anchors;
use anchors::open_epoch;

#[cfg(test)]
mod tests;
