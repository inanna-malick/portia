//! Contracts carried by live scenario nodes and their recorded reference trajectories.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArcTemplate {
    DispatchWatermark,
    PalletReconciliation,
    BitemporalBilling,
    CensoredCohort,
    RollupCleanup,
    GovernedRemediation,
    LivingDatabase,
    ContextSwitchHygiene,
}

impl ArcTemplate {
    pub const REPORTED: [Self; 6] = [
        Self::DispatchWatermark, Self::PalletReconciliation, Self::BitemporalBilling,
        Self::CensoredCohort, Self::RollupCleanup, Self::GovernedRemediation,
    ];
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoryBeat { Opening, Complication, Resolution }

impl StoryBeat {
    pub const ALL: [Self; 3] = [Self::Opening, Self::Complication, Self::Resolution];
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResolutionLocus {
    DbSettled,
    HumanIntentChoice,
    OffDbLinkingWitness,
    EvidenceStraddlesTarget,
}

/// Values are integral in the unit declared by the task (for example, elapsed seconds).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SharpBoundSpec {
    Point { value: i64, law: AlgebraicBoundLaw },
    ClosedInterval { lo: i64, hi: i64, law: AlgebraicBoundLaw },
    LowerBoundedRay { lo: i64, law: AlgebraicBoundLaw },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlgebraicBoundLaw {
    CertifiedAppendOnlyCoverage,
    ReceiptConservation,
    EligiblePopulation,
    NonNegativeElapsedFloor,
    RecordedHistory,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PredicateBoundary {
    MissingFilter, OmittedLimit, EmptyParent, JoinFanout, NullExclusion,
    WindowBoundary, MissingLineage, CensoredElapsed, EffectiveTime,
}

/// SQLite perturbation replayed on a disposable copy of the exact node prestate.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PredicateMutant {
    pub kind: PredicateBoundary,
    pub sql: String,
}

/// Index of the reference SQL whose reply is intended to separate matched worlds.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ObservationFork {
    pub target_sql_step: usize,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CausalTurn {
    pub arc: ArcTemplate,
    pub beat: StoryBeat,
    pub resolution: ResolutionLocus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_fork: Option<ObservationFork>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub before_turn_sql: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mutants: Vec<PredicateMutant>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound: Option<SharpBoundSpec>,
}

impl CausalTurn {
    #[must_use]
    pub const fn with_observation_fork(mut self, target_sql_step: usize) -> Self {
        self.observation_fork = Some(ObservationFork { target_sql_step });
        self
    }

    pub const fn new(arc: ArcTemplate, beat: StoryBeat, resolution: ResolutionLocus) -> Self {
        Self { arc, beat, resolution, observation_fork: None, before_turn_sql: Vec::new(), mutants: Vec::new(), bound: None }
    }
}
