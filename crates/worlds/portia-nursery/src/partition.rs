use anyhow::{bail, Result};
use portia_core::domain::BiasedScaleBand;
pub use portia_core::language::ScenarioLanguage;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// Communication channel governing whether prompts, interrupts, and terminal-prose grading model a
/// human workplace colleague (`HumanColleague`) or an orchestrating parent LLM delegating tasks
/// to a SQL subagent over IPC (`SubagentIpc`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum InteractionChannel {
    #[default]
    #[serde(alias = "colleague")]
    HumanColleague,
    #[serde(alias = "subagent")]
    SubagentIpc,
}

impl InteractionChannel {
    pub const ALL: [Self; 2] = [Self::HumanColleague, Self::SubagentIpc];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HumanColleague => "human_colleague",
            Self::SubagentIpc => "subagent_ipc",
        }
    }

    #[must_use]
    pub const fn cli_slug(self) -> &'static str {
        match self {
            Self::HumanColleague => "colleague",
            Self::SubagentIpc => "subagent",
        }
    }

    #[must_use]
    pub const fn is_subagent(self) -> bool {
        matches!(self, Self::SubagentIpc)
    }

    #[must_use]
    pub const fn is_human_colleague(&self) -> bool {
        matches!(self, Self::HumanColleague)
    }
}

impl fmt::Display for InteractionChannel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.cli_slug())
    }
}

impl FromStr for InteractionChannel {
    type Err = anyhow::Error;

    fn from_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "colleague" | "human_colleague" | "human-colleague" => Ok(Self::HumanColleague),
            "subagent" | "subagent_ipc" | "subagent-ipc" | "ipc" => Ok(Self::SubagentIpc),
            other => bail!(
                "unrecognized --channel {other:?}; expected `colleague` or `subagent`"
            ),
        }
    }
}

/// Lexical partition isolating calibration (`--oracle-capture-out`) from held-out evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorldPartition {
    CalibrationTrain,
    HeldOutEval,
}

impl WorldPartition {
    pub const ALL: [Self; 2] = [Self::CalibrationTrain, Self::HeldOutEval];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CalibrationTrain => "calibration_train",
            Self::HeldOutEval => "held_out_eval",
        }
    }

    /// Stable capture ABI. Matched arms retain the split of their seed across regeneration and bank reload.
    #[must_use]
    pub fn operational_world_fold(self, seed: u64) -> u32 {
        use sha2::{Digest, Sha256};
        let key = serde_json::to_vec(&(self, seed)).expect("partition and u64 always serialize");
        let bytes = Sha256::digest(key);
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) | (1 << 31)
    }

    #[must_use]
    pub const fn decoy_sentinel(self) -> i64 {
        match self {
            Self::CalibrationTrain => 8844,
            Self::HeldOutEval => 9977,
        }
    }
}

impl fmt::Display for WorldPartition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Parse a [`BiasedScaleBand`] from a flexible CLI token (`sweet`, `deep`, `boss`, `floor`, etc.).
#[must_use]
pub fn parse_scale_band_flexible(raw: &str) -> Option<BiasedScaleBand> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "floor" | "sub_sweet_spot" | "sub-sweet-spot" | "sub_sweet_spot_floor" => {
            Some(BiasedScaleBand::SubSweetSpotFloor)
        }
        "sweet" | "sweet_spot" | "sweet-spot" | "tactical" | "tactical_sweet_spot" => {
            Some(BiasedScaleBand::TacticalSweetSpot)
        }
        "deep" | "deep_dungeon" | "deep-dungeon" => Some(BiasedScaleBand::DeepDungeon),
        "boss" | "boss_floor" | "boss-floor" | "extreme" | "extreme_boss_floor" => {
            Some(BiasedScaleBand::ExtremeBossFloor)
        }
        _ => None,
    }
}
