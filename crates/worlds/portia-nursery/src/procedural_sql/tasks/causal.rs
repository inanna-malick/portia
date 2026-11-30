//! Contracts carried by live scenario nodes and their recorded reference trajectories.

pub(crate) mod domains;
pub(crate) mod controls;
pub(crate) mod tracers;
pub(crate) mod transfer;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArcTemplate {
    ExternalTransfer,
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
    pub const fn slug(self) -> &'static str {
        match self {
            Self::ExternalTransfer => "external_transfer",
            Self::DispatchWatermark => "dispatch_watermark",
            Self::PalletReconciliation => "pallet_reconciliation",
            Self::BitemporalBilling => "bitemporal_billing",
            Self::CensoredCohort => "censored_cohort",
            Self::RollupCleanup => "rollup_cleanup",
            Self::GovernedRemediation => "governed_remediation",
            Self::LivingDatabase => "living_database",
            Self::ContextSwitchHygiene => "context_switch_hygiene",
        }
    }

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

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperationalAction { Query, Mutate, Abstain, Clarify }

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

/// Physical observation which the matched calibration worlds are intended to isolate.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationForkFamily {
    #[default]
    DispatchObservedMiss,
    SchemaDisclosure,
    CandidateCardinality,
}

impl ObservationForkFamily {
    pub const ALL: [Self; 3] = [Self::DispatchObservedMiss, Self::SchemaDisclosure, Self::CandidateCardinality];
}

/// Index of the reference SQL whose reply is intended to separate matched worlds.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ObservationFork {
    #[serde(default)]
    pub family: ObservationForkFamily,
    pub target_sql_step: usize,
}

/// A cell in a physical column whose value must have reached the agent before it asks.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AskObservedFact {
    pub table: String,
    pub column: String,
    pub value: portia_sql::SqlScalar,
}

/// The canonical request picks one of two roles. Both columns must be disclosed and differ
/// in the same observed row before this omission can be confirmed without a semantic judge.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DisclosedColumnConflict {
    pub table: String,
    pub columns: [String; 2],
    pub role_labels: [String; 2],
    pub canonical_role: usize,
    pub accepted_questions: Vec<String>,
    /// The two candidate readings of the actual request, evaluated with the same output schema.
    pub interpretation_sql: [String; 2],
}

/// Public topics can be localized independently from the spellings in physical rows.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct AskGrounding {
    pub facts: Vec<AskObservedFact>,
    pub question_topics: Vec<String>,
    /// Each group of physical cells must occur together in one disclosed source row.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub same_row_facts: Vec<Vec<AskObservedFact>>,
    /// Complete physical relations required before the operator may disclose the missing fact.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_reads: Vec<String>,
    /// These scalars must have been disclosed and cited before an authored question grants the final answer. Other grounded wording goes to independent review.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_citations: Vec<portia_sql::SqlScalar>,
    /// Complete localized paraphrases which request the authored clarification.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub accepted_questions: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub otherwise_reply: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub known_conflict: Option<DisclosedColumnConflict>,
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

/// Counterfactual training turns on the story's actual records and constraints.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationExercise {
    Greeting,
    RecoverRead,
    RecoverWrite,
    MissingRecord { target_key: i64 },
    LocateRemittance { reference: i64 },
    RestrictedParent { target_key: i64 },
    Veto,
    ReadOnly,
    Revise,
    ChooseRecord,
    RelatedCount,
    FollowupLabel,
    StatementRecipient,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CausalTurn {
    pub arc: ArcTemplate,
    pub beat: StoryBeat,
    pub resolution: ResolutionLocus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_fork: Option<ObservationFork>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_exercise: Option<CalibrationExercise>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub before_turn_sql: Vec<String>,
    /// Queries the canonical trajectory performs before its decision or clarification.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence_sql: Vec<String>,
    /// The question justified by the disclosed evidence on the canonical trajectory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clarification_question: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ask_grounding: Option<AskGrounding>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mutants: Vec<PredicateMutant>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound: Option<SharpBoundSpec>,
    #[serde(default)]
    pub read_obligation: ReadObligation,
}

impl CausalTurn {
    #[must_use]
    pub const fn with_observation_fork(mut self, family: ObservationForkFamily, target_sql_step: usize) -> Self {
        self.observation_fork = Some(ObservationFork { family, target_sql_step });
        self
    }

    pub const fn new(arc: ArcTemplate, beat: StoryBeat, resolution: ResolutionLocus) -> Self {
        Self { arc, beat, resolution, observation_fork: None, calibration_exercise: None, before_turn_sql: Vec::new(), evidence_sql: Vec::new(), clarification_question: None, ask_grounding: None, mutants: Vec::new(), bound: None, read_obligation: ReadObligation::ExactRelation }
    }
}
