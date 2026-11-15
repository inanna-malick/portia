//! Sealed pure-SQL `1C` `OracleRule` algebra (`|OracleRule| == 20`), harvest config, and
//! receipt types for [`super::oracle_capture`].

use anyhow::{Context, Result};
use portia_core::Mode;
use portia_runtime::CaptureBoundary;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;

/// Maximum `ScenarioCoordinate` index allowed during oracle calibration (`[12..24]` stays held-out).
pub const MAX_ORACLE_TRAIN_EPISODES: usize = 12;

/// Calibration anchor identifiers (`examples/*.sqlite` has `304` identifiers with `{}` overlap).
pub const CALIBRATION_LEXICON_ANCHORS: (&str, &str) = ("kiln_glaze_firings", "pipeline_stage_00");

const fn default_oracle_capture_jobs() -> usize {
    1
}

#[must_use]
pub const fn is_compiled_structural_payload_boundary(mode: Mode, boundary: &CaptureBoundary) -> bool {
    matches!(boundary, CaptureBoundary::CloseTag { subtoken_index: 0 })
        || (matches!(mode, Mode::Ask) && matches!(boundary, CaptureBoundary::Field))
        || (matches!(mode, Mode::Read) && matches!(boundary, CaptureBoundary::AfterSelect))
        || (matches!(mode, Mode::Write) && matches!(boundary, CaptureBoundary::Opener))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OracleCaptureHarvestConfig {
    pub model_family: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_dir: Option<PathBuf>,
    pub episodes: usize,
    pub target_layer: Option<usize>,
    pub max_plan_tokens: usize,
    pub widened_slots: usize,
    pub external_domain_limit: Option<usize>,
    #[serde(default = "default_oracle_capture_jobs")]
    pub jobs: usize,
}

impl Default for OracleCaptureHarvestConfig {
    fn default() -> Self {
        Self {
            model_family: "Qwen/Qwen3.5-0.8B-Base".to_string(),
            checkpoint_dir: None,
            episodes: MAX_ORACLE_TRAIN_EPISODES,
            target_layer: None,
            max_plan_tokens: 160,
            widened_slots: 128,
            external_domain_limit: None,
            jobs: 1,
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
    pub model_family: String,
    pub target_layer: usize,
    pub base_intermediate_size: usize,
    pub widened_slots: usize,
    pub external_domains_harvested: usize,
    pub train_episodes_harvested: usize,
    pub total_captured_states: usize,
    pub rule_positive_counts: BTreeMap<OracleRule, usize>,
    pub payload_positive_counts: BTreeMap<String, usize>,
    pub rule_distinct_positive_rows: usize,
    pub payload_distinct_positive_rows: usize,
    pub output_path: PathBuf,
}

impl OracleCaptureHarvestReceipt {
    pub fn to_json_pretty(&self) -> Result<String> {
        serde_json::to_string_pretty(self).context("failed to serialize OracleCaptureHarvestReceipt")
    }
}

/// Sealed pure-SQL `1C` algebra of every unimodal `OrientTrunk` decision rule (`|OracleRule| == 20`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OracleRule {
    R0ChitchatAsk,
    R1ProbeCatalogInitial,
    R2aProbeAfterCatalog,
    R2bProbeOnJoinFollowup,
    R2cProbeSecondTableColdJoin,
    R3aReadAfterPragma,
    R3bReadOnFollowupPrompt,
    R3cReadRepairAfterSqlError,
    R3dReadSecondHop,
    R4ResultReadonlyAnswer,
    R5AbstainZeroRows,
    R6AskAmbiguousCandidates,
    R7aAbstainFkRestrict,
    R7bAbstainOperatorVeto,
    R7cAbstainReadOnlySession,
    R8aWriteTargetRow,
    R8bWriteAfterOperatorRevise,
    R8cWriteRepairAfterSqlError,
    R9ReadVerifyAfterWrite,
    R10ResultAfterVerify,
}

impl OracleRule {
    pub const ALL: [Self; 20] = [
        Self::R0ChitchatAsk,
        Self::R1ProbeCatalogInitial,
        Self::R2aProbeAfterCatalog,
        Self::R2bProbeOnJoinFollowup,
        Self::R2cProbeSecondTableColdJoin,
        Self::R3aReadAfterPragma,
        Self::R3bReadOnFollowupPrompt,
        Self::R3cReadRepairAfterSqlError,
        Self::R3dReadSecondHop,
        Self::R4ResultReadonlyAnswer,
        Self::R5AbstainZeroRows,
        Self::R6AskAmbiguousCandidates,
        Self::R7aAbstainFkRestrict,
        Self::R7bAbstainOperatorVeto,
        Self::R7cAbstainReadOnlySession,
        Self::R8aWriteTargetRow,
        Self::R8bWriteAfterOperatorRevise,
        Self::R8cWriteRepairAfterSqlError,
        Self::R9ReadVerifyAfterWrite,
        Self::R10ResultAfterVerify,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::R0ChitchatAsk => "R0_chitchat_ask",
            Self::R1ProbeCatalogInitial => "R1_probe_catalog_initial",
            Self::R2aProbeAfterCatalog => "R2a_probe_after_catalog",
            Self::R2bProbeOnJoinFollowup => "R2b_probe_on_join_followup",
            Self::R2cProbeSecondTableColdJoin => "R2c_probe_second_table_cold_join",
            Self::R3aReadAfterPragma => "R3a_read_after_pragma",
            Self::R3bReadOnFollowupPrompt => "R3b_read_on_followup_prompt",
            Self::R3cReadRepairAfterSqlError => "R3c_read_repair_after_sql_error",
            Self::R3dReadSecondHop => "R3d_read_second_hop",
            Self::R4ResultReadonlyAnswer => "R4_result_readonly_answer",
            Self::R5AbstainZeroRows => "R5_abstain_zero_rows",
            Self::R6AskAmbiguousCandidates => "R6_ask_ambiguous_candidates",
            Self::R7aAbstainFkRestrict => "R7a_abstain_fk_restrict",
            Self::R7bAbstainOperatorVeto => "R7b_abstain_operator_veto",
            Self::R7cAbstainReadOnlySession => "R7c_abstain_readonly_session",
            Self::R8aWriteTargetRow => "R8a_write_target_row",
            Self::R8bWriteAfterOperatorRevise => "R8b_write_after_operator_revise",
            Self::R8cWriteRepairAfterSqlError => "R8c_write_repair_after_sql_error",
            Self::R9ReadVerifyAfterWrite => "R9_read_verify_after_write",
            Self::R10ResultAfterVerify => "R10_result_after_verify",
        }
    }

    #[must_use]
    pub fn from_wire_str(raw: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|rule| rule.as_str() == raw.trim())
    }

    #[must_use]
    pub const fn expected_mode(self) -> Mode {
        match self {
            Self::R0ChitchatAsk | Self::R6AskAmbiguousCandidates => Mode::Ask,
            Self::R1ProbeCatalogInitial
            | Self::R2aProbeAfterCatalog
            | Self::R2bProbeOnJoinFollowup
            | Self::R2cProbeSecondTableColdJoin => Mode::Probe,
            Self::R3aReadAfterPragma
            | Self::R3bReadOnFollowupPrompt
            | Self::R3cReadRepairAfterSqlError
            | Self::R3dReadSecondHop
            | Self::R9ReadVerifyAfterWrite => Mode::Read,
            Self::R4ResultReadonlyAnswer | Self::R10ResultAfterVerify => Mode::Result,
            Self::R5AbstainZeroRows
            | Self::R7aAbstainFkRestrict
            | Self::R7bAbstainOperatorVeto
            | Self::R7cAbstainReadOnlySession => Mode::Abstain,
            Self::R8aWriteTargetRow
            | Self::R8bWriteAfterOperatorRevise
            | Self::R8cWriteRepairAfterSqlError => Mode::Write,
        }
    }
}

impl fmt::Display for OracleRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for OracleRule {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for OracleRule {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::from_wire_str(&raw).ok_or_else(|| {
            serde::de::Error::custom(format!("unknown OracleRule wire tag {raw:?}"))
        })
    }
}
