//! Replayable choices behind the database projection of an operational world.

use std::num::NonZeroU16;

pub(crate) mod tracers;

use serde::{Deserialize, Serialize};

use super::super::tasks::ArcTemplate;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DispatchFrontier { ShiftComplete, IngestLagging }

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReceiptEvidence { LinkedPosted, LinkedMissing, UnlinkedMovement, OffDatabase }

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DbProjectionOp {
    Dispatch { frontier: DispatchFrontier, observed_miss: bool },
    Receiving { evidence: ReceiptEvidence },
    Billing { retained_history: bool },
    Cohort { unfinished_jobs: bool },
    Rollup { retry_fanout: bool },
    Workspace { open_invoice: bool },
}

impl DbProjectionOp {
    /// A calibration intervention changes exactly one physical input in the same arc.
    pub fn differs_on_one_axis(self, other: Self) -> bool {
        match self {
            Self::Dispatch { frontier, observed_miss } => matches!(other,
                Self::Dispatch { frontier: f, observed_miss: m }
                    if (frontier != f) ^ (observed_miss != m)),
            Self::Receiving { evidence } => matches!(other, Self::Receiving { evidence: e } if e != evidence),
            Self::Billing { retained_history } => matches!(other, Self::Billing { retained_history: h } if h != retained_history),
            Self::Cohort { unfinished_jobs } => matches!(other, Self::Cohort { unfinished_jobs: u } if u != unfinished_jobs),
            Self::Rollup { retry_fanout } => matches!(other, Self::Rollup { retry_fanout: r } if r != retry_fanout),
            Self::Workspace { open_invoice } => matches!(other, Self::Workspace { open_invoice: i } if i != open_invoice),
        }
    }

    pub const fn arc(self) -> ArcTemplate {
        match self {
            Self::Dispatch { .. } => ArcTemplate::DispatchWatermark,
            Self::Receiving { .. } => ArcTemplate::PalletReconciliation,
            Self::Billing { .. } => ArcTemplate::BitemporalBilling,
            Self::Cohort { .. } => ArcTemplate::CensoredCohort,
            Self::Rollup { .. } => ArcTemplate::RollupCleanup,
            Self::Workspace { .. } => ArcTemplate::GovernedRemediation,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CausalWorldState {
    pub projection: DbProjectionOp,
    pub operational_rows: NonZeroU16,
}
