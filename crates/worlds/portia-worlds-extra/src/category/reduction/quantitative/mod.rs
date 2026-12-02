//! Coherent quantitative worlds. Both endpoints use one typed computation and independent
//! choices for magnitude, posting order, nonparticipating identifiers and unit representation.
mod dag;
mod evidence;
pub use evidence::{HabitEndpoint, MatchedHabitWorld, QuantitativeEvidence};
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
    CadastralSurvey,
    MusicEngraving,
    Bookbinding,
    Typesetting,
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
    pub const FRESH: [Self; 4] = [
        Self::CadastralSurvey,
        Self::MusicEngraving,
        Self::Bookbinding,
        Self::Typesetting,
    ];
    pub const fn inventory(partition: CategoryPartition) -> &'static [Self; 4] {
        match partition {
            CategoryPartition::CalibrationFit => &Self::FIT,
            CategoryPartition::InternalDev => &Self::DEV,
            CategoryPartition::InternalFresh => &Self::FRESH,
        }
    }
    pub const fn entity_slugs(self) -> [&'static str; 3] {
        match self {
            Self::CloudUsageAndBilling => ["reserved_compute_time", "virtual_machine", "invoice_id"],
            Self::WarehouseAndFreight => ["dispatch_mass", "pallet", "dock_bay_id"],
            Self::ClinicalAndLabReagents => ["reagent_volume", "assay_plate", "vial_id"],
            Self::FleetAndTransitDispatch => ["service_hours", "relief_route", "depot_id"],
            Self::BatchManufacturing => ["inspected_tray", "wafer_lot", "etcher_id"],
            Self::TreasuryAndSettlement => ["settlement_amount", "wire_batch", "clearing_id"],
            Self::SolarAndGridTelemetry => ["metered_energy", "inverter_string", "substation_id"],
            Self::RetailPromotionsAndInventory => ["beverage_case", "store_display", "promotion_id"],
            Self::CadastralSurvey => ["survey_traverse", "boundary_chain", "cairn_mark"],
            Self::MusicEngraving => ["engraved_duration", "motif_voice", "barline_mark"],
            Self::Bookbinding => ["folio_gathering", "binding_quire", "quiremark"],
            Self::Typesetting => ["typeset_depth", "galley_measure", "compositor_slug"],
        }
    }

    pub const fn conversion_factor(self) -> i64 {
        match self {
            Self::CloudUsageAndBilling | Self::FleetAndTransitDispatch => 60,
            Self::WarehouseAndFreight | Self::ClinicalAndLabReagents | Self::SolarAndGridTelemetry => 1000,
            Self::BatchManufacturing | Self::TreasuryAndSettlement => 100,
            Self::RetailPromotionsAndInventory => 12,
            Self::CadastralSurvey => 22,
            Self::MusicEngraving => 16,
            Self::Bookbinding => 25,
            Self::Typesetting => 20,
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
            Self::CadastralSurvey => ("chain", "yard"),
            Self::MusicEngraving => ("semibreve", "semiquaver"),
            Self::Bookbinding => ("quire", "sheet"),
            Self::Typesetting => ("point", "twip"),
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

/// Presentation of identical domain events; orthogonal to question/report order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NarrativeSkin { Ledger, Handover }
impl NarrativeSkin {
    pub const ALL: [Self; 2] = [Self::Ledger, Self::Handover];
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
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Accumulation => "accumulation",
            Self::TwoBranchDifference => "two_branch_difference",
            Self::SignedLedger => "signed_ledger",
            Self::RateScaling => "rate_scaling",
            Self::EqualLot => "equal_lot",
            Self::Retention => "retention",
        }
    }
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
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MagnitudeFlinch => "magnitude_flinch",
            Self::ClauseOrderAndSign => "clause_order_and_sign",
            Self::RelevantDistractor => "relevant_distractor",
            Self::UnitScale => "unit_scale",
        }
    }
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
    #[error("InternalFresh quantitative worlds are reserved for frozen evaluation")]
    FreshAcquisitionForbidden,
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
