//! Culture Mind Nursery Runner (`portia-lab nursery`) — Unified Procedural SQL Scenario-Tree
//! Evaluator, Counterfactual Calibration Harvester, & `RustAstHylo` Coordinate Harness.

pub use crate::synth_user::DEFAULT_CODEX_LUNA_MODEL;
use anyhow::{bail, Result};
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
    #[serde(alias = "x-hard", alias = "xhard")]
    XHard,
    #[serde(alias = "xhard-enterprise", alias = "x-hard-enterprise")]
    XHardEnterprise,
    #[serde(alias = "xhard-dungeon", alias = "x-hard-dungeon")]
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
            "xhard" | "x-hard" | "x_hard" => Ok(Self::XHard),
            "xhard-enterprise"
            | "xhard_enterprise"
            | "x-hard-enterprise"
            | "x_hard_enterprise"
            | "xhard-cursed-enterprise"
            | "xhard_cursed_enterprise"
            | "cursed-enterprise"
            | "cursed_enterprise" => Ok(Self::XHardEnterprise),
            "xhard-dungeon"
            | "xhard_dungeon"
            | "x-hard-dungeon"
            | "x_hard_dungeon"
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
    #[serde(alias = "offline")]
    Deterministic,
    #[serde(alias = "gpt-6-luna", alias = "gpt_6_luna", alias = "gpt6-luna")]
    Luna,
    #[serde(alias = "openai", alias = "open-ai", alias = "oai", alias = "codex")]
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
            "luna" | "gpt-6-luna" | "gpt_6_luna" | "gpt6-luna" => Ok(Self::Luna),
            "openai" | "open_ai" | "open-ai" | "oai" | "codex" => Ok(Self::OpenAi),
            other => bail!("unrecognized --synth-user mode {other:?}; expected `oracle`, `deterministic`, `luna`, or `openai`"),
        }
    }
}

/// Application domain filter for `portia-lab nursery --app <APP>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NurseryAppFilter {
    All,
    #[serde(alias = "sql-steward", alias = "sql_steward")]
    Sql,
    #[serde(alias = "rust", alias = "rust-ast", alias = "rust_ast", alias = "rust-ast-hylo", alias = "hylo")]
    RustAstHylo,
    #[serde(alias = "wsm-category", alias = "wsm_category")]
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
pub(crate) use self::oracle_capture::activation_sidecar_name;
pub use self::oracle_capture::{
    is_compiled_structural_payload_boundary, open_capture_tokenizer, rebind_oracle_capture_bundle,
    run_oracle_capture_harvest, run_oracle_capture_harvest_configured,
    run_oracle_capture_harvest_with_factory, validate_calibration_payload,
    CalibrationTrajectoryVariant, OracleCaptureHarvestConfig, OracleCaptureHarvestReceipt,
    OracleCaptureHarvestStatus, OracleCaptureRebindConfig, RuleSupport, ValidatedCalibrationPayload,
    DEFAULT_ORACLE_CAPTURE_SEED, MAX_ORACLE_TRAIN_EPISODES,
};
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
    #[value(alias = "shared-slots")]
    SharedVram,
    /// Require a worker with named-slot frontier batching.
    FrontierBatch,
    /// Load a separate model process for each active job.
    ProcessPerJob,
}

impl WorkerSharing {
    pub(crate) fn validate_endpoint(self, endpoint: &portia_core::WorkerEndpointSpec) -> anyhow::Result<()> {
        anyhow::ensure!(!endpoint.is_http() || self != Self::ProcessPerJob,
            "--worker-sharing process-per-job cannot use a resident --worker-url");
        Ok(())
    }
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

pub(crate) mod worker_slots;
pub(crate) use worker_slots::prewarm_qwen_slots;

pub(crate) mod canary_gate;
pub use canary_gate::{
    classify_canary_regime, evaluate_canary_gate, select_stratified_canary_slice, CanaryGateMode,
    CanaryGateReceipt, CanaryRegime, CanaryRegimeSummary, CanarySlicePlan, CanaryTarget,
    CanaryThresholds,
    CANARY_ROOM_COUNT,
};

pub(crate) mod oracle_capture;
pub mod scenario_tree;
pub mod sql_flight;
pub use sql_flight::{
    grade_sibling_candidate_h0, load_flight_config_from_report, run_sql_flight_deflate,
    run_sql_flight_deflate_on_worker, SqlContrastiveWitness, SqlDeflateAnchor,
    SqlFlightDeflateConfig, SqlFlightDeflateReport, SqlFlightReportQuery, SqlSiblingGradeReceipt,
};
#[cfg(test)]
mod tests;
