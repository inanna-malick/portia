use portia_core::domain::BiasedScaleBand;
pub use portia_core::language::ScenarioLanguage;
use serde::{Deserialize, Serialize};
use std::fmt;

pub use portia_sql_types::InteractionChannel;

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

    /// The originating procedural draw is shared by its physical observation and schema variants.
    #[must_use]
    pub fn operational_world_digest(self, seed: u64) -> sha2::digest::Output<sha2::Sha256> {
        use sha2::{Digest, Sha256};
        let key = serde_json::to_vec(&(self, seed)).expect("partition and u64 always serialize");
        Sha256::digest(key)
    }

    /// Stable capture ABI. Matched arms retain the split of their seed across regeneration and bank reload.
    #[must_use]
    pub fn operational_world_fold(self, seed: u64) -> u32 {
        let bytes = self.operational_world_digest(seed);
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
