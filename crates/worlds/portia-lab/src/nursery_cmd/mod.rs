//! Culture Mind Nursery Runner (`portia-lab nursery`) — Unified Procedural SQL Scenario-Tree
//! Evaluator, Counterfactual Calibration Harvester, & `RustAstHylo` Coordinate Harness.

pub use crate::synth_user::DEFAULT_CODEX_LUNA_MODEL;
use anyhow::{bail, ensure, Result};
use portia_core::domain::BiasedScaleBand;

use portia_nursery::procedural_sql::{parse_scale_band_flexible, NurseryAct, XHardFlavor};

use serde::{Deserialize, Serialize};

use std::str::FromStr;

/// Parse `--scale-band` (`stratified` -> `None`, or `sweet-spot` / `deep-dungeon` / `boss-floor` -> `Some(...)`).
pub fn parse_nursery_scale_band(raw: &str) -> Result<Option<BiasedScaleBand>> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("stratified")
        || trimmed.eq_ignore_ascii_case("all")
        || trimmed.eq_ignore_ascii_case("mixed")
    {
        return Ok(None);
    }
    parse_scale_band_flexible(trimmed).map(Some).ok_or_else(|| {
        anyhow::anyhow!(
            "unrecognized --scale-band {raw:?}; expected `stratified`, `sweet-spot`, `deep-dungeon`, or `boss-floor`"
        )
    })
}

/// Format an optional [`BiasedScaleBand`] as its canonical CLI token.
#[must_use]
pub const fn format_scale_band_cli_slug(band: BiasedScaleBand) -> &'static str {
    match band {
        BiasedScaleBand::SubSweetSpotFloor => "sub-sweet-spot",
        BiasedScaleBand::TacticalSweetSpot => "sweet-spot",
        BiasedScaleBand::DeepDungeon => "deep-dungeon",
        BiasedScaleBand::ExtremeBossFloor => "boss-floor",
    }
}

/// 3-Act Roguelite curriculum filter for `portia-lab nursery --act <ACT>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NurseryActFilter {
    #[serde(alias = "early-game")]
    Early,
    #[serde(alias = "main-game")]
    Main,
    #[serde(alias = "x-hard")]
    XHard,
    #[serde(alias = "xhard-enterprise")]
    XHardEnterprise,
    #[serde(alias = "xhard-dungeon")]
    XHardDungeon,
    #[serde(alias = "three-act", alias = "all-acts", alias = "all_acts", alias = "three_act", rename = "standard")]
    ThreeAct,
    Development,
    Controls,
    Transfer,
}

impl NurseryActFilter {
    #[must_use]
    pub const fn as_cli_slug(self) -> &'static str {
        match self {
            Self::Early => "early",
            Self::Main => "main",
            Self::XHard => "xhard",
            Self::XHardEnterprise => "xhard-enterprise",
            Self::XHardDungeon => "xhard-dungeon",
            Self::ThreeAct => "standard",
            Self::Development => "development",
            Self::Controls => "controls",
            Self::Transfer => "transfer",
        }
    }

    #[must_use]
    pub fn matches_tree(self, tree: &portia_nursery::ScenarioBranchTree) -> bool {
        use portia_nursery::procedural_sql::OperationalWorldPurpose;
        let purpose = tree.world.operational().purpose;
        let standard_act = (purpose == OperationalWorldPurpose::Standard).then_some(tree.act);
        match self {
            Self::Early => standard_act == Some(NurseryAct::EarlyGame),
            Self::Main => standard_act == Some(NurseryAct::MainGame),
            Self::XHard => matches!(standard_act, Some(NurseryAct::XHard(_))),
            Self::XHardEnterprise => standard_act == Some(NurseryAct::XHard(XHardFlavor::CursedEnterprise)),
            Self::XHardDungeon => standard_act == Some(NurseryAct::XHard(XHardFlavor::MechanicalDungeon)),
            Self::ThreeAct => matches!(purpose, OperationalWorldPurpose::Standard),
            Self::Development => matches!(purpose, OperationalWorldPurpose::Development),
            Self::Controls => matches!(purpose, OperationalWorldPurpose::Control(_)),
            Self::Transfer => matches!(purpose, OperationalWorldPurpose::Transfer),
        }
    }
}

impl std::fmt::Display for NurseryActFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_cli_slug())
    }
}

impl FromStr for NurseryActFilter {
    type Err = anyhow::Error;

    fn from_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "early" | "early-game" | "early_game" => Ok(Self::Early),
            "main" | "main-game" | "main_game" => Ok(Self::Main),
            "xhard" | "x-hard" => Ok(Self::XHard),
            "xhard-enterprise"
            | "xhard_enterprise"
            | "xhard-cursed-enterprise"
            | "xhard_cursed_enterprise"
            | "cursed-enterprise"
            | "cursed_enterprise" => Ok(Self::XHardEnterprise),
            "xhard-dungeon"
            | "xhard_dungeon"
            | "xhard-mechanical-dungeon"
            | "xhard_mechanical_dungeon"
            | "mechanical-dungeon"
            | "mechanical_dungeon" => Ok(Self::XHardDungeon),
            "standard" | "three-act" | "three_act" | "all-acts" | "all_acts" => Ok(Self::ThreeAct),
            "development" | "dev" => Ok(Self::Development),
            "controls" => Ok(Self::Controls),
            "transfer" => Ok(Self::Transfer),
            other => bail!(
                "unrecognized --act {other:?}; expected `early`, `main`, `xhard`, `xhard-enterprise`, `xhard-dungeon`, `standard` (`three-act`), `development`, or `controls`"
            ),
        }
    }
}

/// Parse optional `--act <ACT>` CLI argument.
pub fn parse_nursery_act_filter(raw: Option<&str>) -> Result<Option<NurseryActFilter>> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    s.parse::<NurseryActFilter>().map(Some)
}

/// Simulated-user execution mode for `portia-lab nursery --synth-user <MODE>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NurserySynthMode {
    Oracle,
    Deterministic,
    Luna,
    OpenAi,
}

impl NurserySynthMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Oracle => "oracle",
            Self::Deterministic => "deterministic",
            Self::Luna => "luna",
            Self::OpenAi => "openai",
        }
    }
}

impl std::fmt::Display for NurserySynthMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for NurserySynthMode {
    type Err = anyhow::Error;
    fn from_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "oracle" => Ok(Self::Oracle),
            "deterministic" | "offline" => Ok(Self::Deterministic),
            "luna" | "gpt-6-luna" | "gpt6-luna" => Ok(Self::Luna),
            "openai" | "oai" | "codex" => Ok(Self::OpenAi),
            other => bail!("unrecognized --synth-user mode {other:?}; expected `oracle`, `deterministic`, `luna`, or `openai`"),
        }
    }
}

/// Application domain filter for `portia-lab nursery --app <APP>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NurseryAppFilter {
    All,
    Sql,
    RustAstHylo,
    Category,
}

impl NurseryAppFilter {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Sql => "sql",
            Self::RustAstHylo => "rust-ast",
            Self::Category => "category",
        }
    }
}

impl std::fmt::Display for NurseryAppFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for NurseryAppFilter {
    type Err = anyhow::Error;
    fn from_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "all" => Ok(Self::All),
            "sql" | "sql-steward" | "sql_steward" => Ok(Self::Sql),
            "rust" | "rust-ast" | "rust_ast" | "rust-ast-hylo" | "rust_ast_hylo" | "hylo" => {
                Ok(Self::RustAstHylo)
            }
            "category" | "wsm-category" | "wsm_category" => Ok(Self::Category),
            other => bail!("unrecognized --app filter {other:?}; expected `all`, `sql`, `rust`, or `category`"),
        }
    }
}

/// Enumerate deterministic Rust fixtures across all languages and domains.
pub fn build_rust_sweep_fixtures(partition: WorldPartition, episodes: usize) -> Vec<RustFixture> {
    let (start, count) = match partition {
        WorldPartition::CalibrationTrain => (0, episodes.clamp(1, MAX_ORACLE_TRAIN_EPISODES)),
        WorldPartition::HeldOutEval => (MAX_ORACLE_TRAIN_EPISODES, episodes.max(1)),
    };
    (start..start + count)
        .map(|idx| {
            RustFixture::new(
                ScenarioLanguage::ALL[idx % ScenarioLanguage::ALL.len()],
                RustDomain::ALL[(idx / 2) % RustDomain::ALL.len()],
                8,
                0x4100_0001u64.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9)),
            )
        })
        .collect()
}
pub use self::oracle_capture::*;
pub use self::scenario_tree::*;
use portia_nursery::WorldPartition;
use portia_worlds_extra::rust_ast::spec::{RustDomain, RustFixture, ScenarioLanguage};

pub use portia_wsm::category;

/// Physical Qwen worker allocation for the active SQL evaluation or capture jobs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WorkerSharing {
    /// Use frontier batching for multiple jobs when the worker advertises support.
    #[default]
    Auto,
    /// Share a model process and serialize operations on isolated KV slots.
    SharedVram,
    /// Require a worker with named-slot frontier batching.
    FrontierBatch,
    /// Load a separate model process for each active job.
    ProcessPerJob,
}

/// Physical widths reported by the frontier worker, not requested or queued lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrontierBatchReceipt {
    pub effective_max_batch_size: usize,
    pub actual_max_batch_size: usize,
    pub actual_by_operation: portia_runtime::FrontierBatchWidths,
}

impl From<&portia_runtime::FrontierStdioWorker> for FrontierBatchReceipt {
    fn from(worker: &portia_runtime::FrontierStdioWorker) -> Self {
        let actual_by_operation = worker.actual_max_batch_size_by_operation();
        Self {
            effective_max_batch_size: worker.effective_max_batch_size(),
            actual_max_batch_size: actual_by_operation.prefill.max(actual_by_operation.raw).max(actual_by_operation.constrained),
            actual_by_operation,
        }
    }
}

type QwenSlots = Vec<(usize, portia_runtime::SharedStdioWorkerHandle)>;

/// Share a capable worker; workers without isolated slots use independent processes.
async fn prewarm_qwen_slots<F>(
    jobs: usize,
    sharing: WorkerSharing,
    max_batch_size: Option<usize>,
    trace: Option<std::path::PathBuf>,
    spawn: F,
) -> Result<(QwenSlots, Option<portia_runtime::FrontierStdioWorker>)>
where
    F: Fn(usize, usize) -> Result<portia_runtime::StdioQwenWorkerClient> + Send + Sync + 'static,
{
    use crate::worker_pool::{prewarm_workers, worker_slot_trace_jsonl};
    use portia_runtime::{FrontierStdioWorker, SharedStdioWorkerHandle};
    use std::sync::{Arc, Mutex};

    ensure!(max_batch_size != Some(0), "frontier batch size must be positive");
    if jobs == 0 {
        return Ok((Vec::new(), None));
    }
    let spawn = Arc::new(spawn);
    let mut slots = Vec::with_capacity(jobs);
    let mut frontier = None;
    if sharing != WorkerSharing::ProcessPerJob {
        let first_spawn = Arc::clone(&spawn);
        let first = tokio::task::spawn_blocking(move || first_spawn(0, jobs)).await??;
        let shared = first.measured_hello().is_some_and(|hello|
            hello.capabilities.contains("isolated_kv_slots"));
        let first = Arc::new(Mutex::new(first));
        if shared && (sharing == WorkerSharing::FrontierBatch || (sharing == WorkerSharing::Auto && jobs >= 2)) {
            frontier = FrontierStdioWorker::new(Arc::clone(&first), jobs, max_batch_size)?;
        }
        ensure!(sharing != WorkerSharing::FrontierBatch || frontier.is_some(),
            "--worker-sharing frontier-batch requires a worker advertising frontier_slot_batch and isolated_kv_slots");
        if let Some(batch) = &frontier {
            slots.extend((0..jobs).map(|job| (job, batch.qwen_job(job))));
        } else if shared {
            slots.extend((0..jobs).map(|job| (job, SharedStdioWorkerHandle::qwen_job(Arc::clone(&first), job))));
        } else {
            slots.push((0, SharedStdioWorkerHandle::new(first, "default")));
        }
    }
    let allocated = slots.len();
    for (offset, worker) in prewarm_workers(jobs - allocated, move |offset, _| spawn(allocated + offset, jobs)).await? {
        slots.push((allocated + offset, SharedStdioWorkerHandle::new(Arc::new(Mutex::new(worker)), "default")));
    }
    for (job, slot) in &slots {
        if let Some(path) = worker_slot_trace_jsonl(trace.as_deref(), *job, jobs) {
            slot.set_trace_jsonl(&path)?;
            slot.trace_record(serde_json::json!({
                "event": "worker_slot_ready", "kv_slot": slot.kv_slot(),
                "worker_pid": slot.with_physical(|worker| worker.worker_pid()),
            }))?;
        }
    }
    Ok((slots, frontier))
}

mod oracle_capture;
pub mod scenario_tree;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::bank_distribution::assert_bank_distribution;
