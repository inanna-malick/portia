//! Replayable choices behind the database projection of an operational world.

pub(crate) mod domains;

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
    CohortRollup { window_scoped_cap: bool },
    Rollup { retry_fanout: bool },
    Workspace { open_invoice: bool },
}

impl DbProjectionOp {
    pub const fn arc(self) -> ArcTemplate {
        match self {
            Self::Dispatch { .. } => ArcTemplate::DispatchWatermark,
            Self::Receiving { .. } => ArcTemplate::PalletReconciliation,
            Self::Billing { .. } => ArcTemplate::BitemporalBilling,
            Self::Cohort { .. } | Self::CohortRollup { .. } => ArcTemplate::CensoredCohort,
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
