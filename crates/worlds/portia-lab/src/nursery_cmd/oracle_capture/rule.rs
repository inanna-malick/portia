//! Sealed pure-SQL `1C` `EpistemicRuleTag` algebra (`|EpistemicRuleTag| == 20`), procedural harvest config,
//! and receipt types for [`super::oracle_capture`].

use portia_sql_types::EpistemicRuleTag;
use crate::nursery_cmd::scenario_tree::SharedRewriteTransport;
use anyhow::{Context, Result};
use portia_core::domain::BiasedScaleBand;
use portia_core::{CartridgeRequestSpec, Mode};
use portia_nursery::procedural_sql::{
    EntityNameStyle, InteractionChannel, ScenarioBranchTree, DEFAULT_CALIBRATION_WORLD_COUNT,
};
use portia_runtime::CaptureBoundary;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Maximum `CalibrationTrain` episode count allowed during `--oracle-capture-out` (`<= 26`,
/// matching `TRAIN_DOMAIN_COUNT = 26`).
pub const MAX_ORACLE_TRAIN_EPISODES: usize = 26;

/// Default deterministic seed for procedural `CalibrationTrain` scenario-tree harvesting.
pub const DEFAULT_ORACLE_CAPTURE_SEED: u64 = 0xCA11_B000_2026_1116;

const fn default_oracle_capture_luna_concurrency() -> usize {
    8
}

const fn default_oracle_capture_seed() -> u64 {
    DEFAULT_ORACLE_CAPTURE_SEED
}

fn read_rollout_reports<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Vec<(PathBuf, String)>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Reports {
        Many(Vec<(PathBuf, String)>),
        One((PathBuf, String)),
    }
    Ok(match Option::<Reports>::deserialize(deserializer)? {
        None => Vec::new(),
        Some(Reports::Many(reports)) => reports,
        Some(Reports::One(report)) => vec![report],
    })
}

#[must_use]
pub const fn is_compiled_structural_payload_boundary(
    mode: Mode,
    boundary: &CaptureBoundary,
) -> bool {
    (!matches!(mode, Mode::Result) && matches!(boundary, CaptureBoundary::CloseTag { subtoken_index: 0 }))
        || (matches!(mode, Mode::Write) && matches!(boundary, CaptureBoundary::Opener))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OracleCaptureHarvestConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stance_probe: Option<PathBuf>,
    /// Measured rollout reports and the independently opened CalibrationTrain bank identity.
    #[serde(default, alias = "rollout_report", deserialize_with = "read_rollout_reports", skip_serializing_if = "Vec::is_empty")]
    pub rollout_reports: Vec<(PathBuf, String)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_bank_sha256: Option<String>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub precommitment_files:Option<PathBuf>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub receiver_rails: Option<PathBuf>,
    pub model_family: String,
    #[serde(default)]
    pub cartridge: CartridgeRequestSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_dir: Option<PathBuf>,
    pub episodes: usize,
    #[serde(default)]
    pub channel: InteractionChannel,
    #[serde(default = "default_oracle_capture_seed")]
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_band: Option<BiasedScaleBand>,
    #[serde(default)]
    pub blind_schema: bool,
    #[serde(default, skip_serializing_if = "EntityNameStyle::is_realistic")]
    pub entity_names: EntityNameStyle,
    #[serde(default)]
    pub shrink_failures: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_bank_trees: Option<Vec<ScenarioBranchTree>>,
    pub target_layer: Option<usize>,
    pub max_plan_tokens: usize,
    /// Optional Post reference body limit. Zero closes immediately.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_thinking_tokens: Option<usize>,
    pub widened_slots: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jobs: Option<usize>,
    #[serde(default)]
    pub worker_endpoint: portia_core::WorkerEndpointSpec,
    #[serde(default)]
    pub worker_sharing: crate::WorkerSharing,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_batch_size: Option<usize>,
    #[serde(skip)]
    pub rewriter: Option<SharedRewriteTransport>,
    #[serde(default = "default_oracle_capture_luna_concurrency")]
    pub luna_concurrency: usize,
}

impl Default for OracleCaptureHarvestConfig {
    fn default() -> Self {
        Self {
            stance_probe: None,
            precommitment_files:None,
            rollout_reports: Vec::new(),
            reference_bank_sha256: None,
            receiver_rails: None,
            model_family: "Qwen/Qwen3.5-0.8B-Base".to_string(),
            cartridge: CartridgeRequestSpec::AutoDefaultForModel,
            checkpoint_dir: None,
            episodes: DEFAULT_CALIBRATION_WORLD_COUNT,
            channel: InteractionChannel::HumanColleague,
            seed: DEFAULT_ORACLE_CAPTURE_SEED,
            scale_band: None,
            blind_schema: false,
            entity_names: EntityNameStyle::RealisticCorporate,
            shrink_failures: false,
            load_bank_trees: None,
            target_layer: None,
            max_plan_tokens: 160,
            max_thinking_tokens: None,
            widened_slots: 128,
            jobs: None,
            worker_endpoint: Default::default(),
            worker_sharing: crate::WorkerSharing::default(),
            max_batch_size: None,
            rewriter: None,
            luna_concurrency: default_oracle_capture_luna_concurrency(),
        }
    }
}

/// Closed status witness for [`OracleCaptureHarvestReceipt`] (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OracleCaptureHarvestStatus {
    #[serde(rename = "ORACLE_CAPTURE_OK")]
    Ok,
}

impl OracleCaptureHarvestStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ORACLE_CAPTURE_OK",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OracleCaptureHarvestReceipt {
    pub status: OracleCaptureHarvestStatus,
    #[serde(default)]
    pub channel: InteractionChannel,
    pub model_family: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cartridge_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cartridge_sha256: Option<String>,
    pub target_layer: usize,
    pub base_intermediate_size: usize,
    pub widened_slots: usize,
    pub seed: u64,
    pub train_episodes_harvested: usize,
    #[serde(default)]
    pub reference_trees_acquired: usize,
    #[serde(default)]
    pub reference_trees_reused: usize,
    /// Sealed trees repeated as batch peers of incomplete acquisitions. Their saved rows are reused.
    #[serde(default)]
    pub reference_companion_trees_replayed: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_frontier_batch: Option<crate::FrontierBatchReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frontier_batch: Option<crate::FrontierBatchReceipt>,
    pub branch_nodes_harvested: usize,
    #[serde(default)]
    pub trajectory_counts: BTreeMap<super::CalibrationTrajectoryVariant, usize>,
    #[serde(default)]
    pub diagnostic: bool,
    #[serde(default)]
    pub verified_observation_pairs: usize,
    #[serde(default)]
    pub rule_support: BTreeMap<EpistemicRuleTag, super::RuleSupport>,
    pub total_captured_states: usize,
    pub rule_positive_counts: BTreeMap<EpistemicRuleTag, usize>,
    pub payload_positive_counts: BTreeMap<String, usize>,
    pub rule_distinct_positive_rows: usize,
    pub payload_distinct_positive_rows: usize,
    pub output_path: PathBuf,
}

impl OracleCaptureHarvestReceipt {
    pub fn to_json_pretty(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .context("failed to serialize OracleCaptureHarvestReceipt")
    }
}
