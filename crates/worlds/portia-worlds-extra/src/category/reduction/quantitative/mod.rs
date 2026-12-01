//! Coherent quantitative worlds. Both endpoints use one typed computation and independent
//! choices for magnitude, posting order, nonparticipating identifiers and unit representation.
mod dag;
mod evidence;
pub use evidence::QuantitativeEvidence;
mod render;
mod seed;
mod shrinking;
pub use shrinking::QuantitativeFamilyBoundary;
#[cfg(test)]
mod tests;
pub(crate) use shrinking::{shrink_pair, shrink_world};
mod twins;

use crate::category::{CategoryPartition, LatentRootId};
pub use seed::QuantitativeSeed;
use serde::{Deserialize, Serialize};
use std::fmt;
pub(crate) use twins::rebuild_pair;
pub use twins::{generate_quantitative_twin, replay_quantitative_twin};

pub const QUANTITATIVE_RENDERER_ID: &str = "portia-quantitative-v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Domain {
    CloudUsageAndBilling,
    WarehouseAndFreight,
    ClinicalAndLabReagents,
    FleetAndTransitDispatch,
    BatchManufacturing,
    TreasuryAndSettlement,
    SolarAndGridTelemetry,
    RetailPromotionsAndInventory,
}

impl Domain {
    pub const FIT: [Self; 4] = [
        Self::CloudUsageAndBilling,
        Self::WarehouseAndFreight,
        Self::ClinicalAndLabReagents,
        Self::FleetAndTransitDispatch,
    ];
    pub const DEV: [Self; 4] = [
        Self::BatchManufacturing,
        Self::TreasuryAndSettlement,
        Self::SolarAndGridTelemetry,
        Self::RetailPromotionsAndInventory,
    ];
    pub fn inventory(
        partition: CategoryPartition,
    ) -> Result<&'static [Self; 4], QuantitativeError> {
        match partition {
            CategoryPartition::CalibrationFit => Ok(&Self::FIT),
            CategoryPartition::InternalDev => Ok(&Self::DEV),
            CategoryPartition::InternalFresh => Err(QuantitativeError::Sealed),
        }
    }
    pub const fn symbol(self, scale: UnitScale) -> &'static str {
        let (large, small) = match self {
            Self::CloudUsageAndBilling => ("vCPU·h", "vCPU·min"),
            Self::WarehouseAndFreight => ("kg", "g"),
            Self::ClinicalAndLabReagents => ("mL", "µL"),
            Self::FleetAndTransitDispatch => ("bus·h", "bus·min"),
            Self::BatchManufacturing => ("tray", "die"),
            Self::TreasuryAndSettlement => ("USD", "¢"),
            Self::SolarAndGridTelemetry => ("kWh", "Wh"),
            Self::RetailPromotionsAndInventory => ("case", "bottle"),
        };
        match scale {
            UnitScale::Native => large,
            UnitScale::Subdivision => small,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnitScale {
    Native,
    Subdivision,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Language {
    En,
    Es,
    Fr,
    De,
    Ja,
    Zh,
}
impl Language {
    pub const ALL: [Self; 6] = [Self::En, Self::Es, Self::Fr, Self::De, Self::Ja, Self::Zh];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Framing {
    Report,
    Question,
}
impl Framing {
    pub const ALL: [Self; 2] = [Self::Report, Self::Question];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputationDag {
    Accumulation,
    TwoBranchDifference,
    SignedLedger,
    RateScaling,
    EqualLot,
    Retention,
}
impl ComputationDag {
    pub const ALL: [Self; 6] = [
        Self::Accumulation,
        Self::TwoBranchDifference,
        Self::SignedLedger,
        Self::RateScaling,
        Self::EqualLot,
        Self::Retention,
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantitativeTwinFamily {
    MagnitudeFlinch,
    ClauseOrderAndSign,
    RelevantDistractor,
    UnitScale,
}
impl QuantitativeTwinFamily {
    pub const ALL: [Self; 4] = [
        Self::MagnitudeFlinch,
        Self::ClauseOrderAndSign,
        Self::RelevantDistractor,
        Self::UnitScale,
    ];
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MagnitudeProfile {
    Standard,
    GsmHard,
    #[default]
    Mixed,
}
impl MagnitudeProfile {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::GsmHard => "gsm-hard",
            Self::Mixed => "mixed",
        }
    }
    pub fn from_cli_slug(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "standard" | "gsm" | "gsm8k" => Some(Self::Standard),
            "gsm-hard" | "hard" => Some(Self::GsmHard),
            "mixed" | "all" => Some(Self::Mixed),
            _ => None,
        }
    }
}
impl fmt::Display for MagnitudeProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Eq, PartialEq, thiserror::Error)]
pub enum QuantitativeError {
    #[error("InternalFresh is sealed; no quantitative domain inventory is available")]
    Sealed,
    #[error("quantitative domain does not belong to root partition {0:?}")]
    DomainMismatch(LatentRootId),
    #[error("invalid quantitative tape or pair: {0}")]
    Invalid(&'static str),
}

#[derive(Debug, Clone, Copy)]
struct Operands {
    opening: i64,
    credit: i64,
    debit: i64,
    extra: i64,
    inbound_count: i64,
    outbound_count: i64,
    divisor: i64,
    percent: i64,
}
