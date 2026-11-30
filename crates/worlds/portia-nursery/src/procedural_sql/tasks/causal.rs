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

/// The final cursor must either answer the requested relation, certify a tight endpoint,
/// or provide enough observed evidence for a threshold decision.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadObligation {
    #[default]
    ExactRelation,
    SharpBound,
    Threshold {
        comparison: ThresholdComparison,
        target: i64,
        witnesses: Vec<BoundWitness>,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThresholdComparison { AtMost, LessThan, AtLeast, GreaterThan }

/// Each SQL expression is supplied by the projection law and evaluated on the same physical
/// worlds as the submitted SQL. Values share the task's integral unit.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundWitness {
    LowerSql(String),
    UpperSql(String),
    PointSql(String),
    /// All rows are (unique member key, nonnegative contribution floor, population size).
    /// Even a partial wire page proves a lower bound from just the members it contains.
    NonNegativeMeanRowsSql(String),
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CausalTurn {
    pub arc: ArcTemplate,
    pub beat: StoryBeat,
    pub resolution: ResolutionLocus,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub before_turn_sql: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mutants: Vec<PredicateMutant>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound: Option<SharpBoundSpec>,
    #[serde(default)]
    pub read_obligation: ReadObligation,
}

impl CausalTurn {
    pub const fn new(arc: ArcTemplate, beat: StoryBeat, resolution: ResolutionLocus) -> Self {
        Self { arc, beat, resolution, before_turn_sql: Vec::new(), mutants: Vec::new(), bound: None, read_obligation: ReadObligation::ExactRelation }
    }
}
