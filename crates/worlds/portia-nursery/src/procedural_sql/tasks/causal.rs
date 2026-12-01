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

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResolutionLocus {
    DbSettled,
    HumanIntentChoice,
    OffDbLinkingWitness,
    EvidenceStraddlesTarget,
}

/// An exact endpoint in the requested unit. Existing bank integers keep their wire shape.
/// A fractional mean retains the total and population for decisions at an integer threshold.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(from = "BoundEncoding", into = "BoundEncoding")]
pub struct BoundValue(num_rational::Ratio<i128>);

#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum BoundEncoding {
    Integer(i64),
    Fraction { numerator: i64, denominator: std::num::NonZeroU64 },
}

impl From<i64> for BoundValue {
    fn from(value: i64) -> Self { Self(num_rational::Ratio::from_integer(i128::from(value))) }
}

impl BoundValue {
    pub fn from_ratio(numerator: i64, denominator: std::num::NonZeroU64) -> Self {
        Self(num_rational::Ratio::new(i128::from(numerator), i128::from(denominator.get())))
    }

    pub(crate) fn ratio(self) -> (i128, i128) {
        (*self.0.numer(), *self.0.denom())
    }

    /// Compare with the scalar SQLite can actually return for this endpoint.
    pub(crate) fn matches(self, cell: &portia_sql::SqlScalar) -> bool {
        use num_traits::ToPrimitive;
        if self.0.is_integer() {
            let value = self.0.to_integer();
            return match cell {
                portia_sql::SqlScalar::Bool(b) => value == i128::from(*b),
                _ => portia_sql::SqlScalar::Int(value as i64).key_eq(cell),
            };
        }
        matches!(cell, portia_sql::SqlScalar::Real(value) if self.0.to_f64() == Some(value.get()))
    }
}

impl From<BoundEncoding> for BoundValue {
    fn from(value: BoundEncoding) -> Self {
        match value {
            BoundEncoding::Integer(n) => n.into(),
            BoundEncoding::Fraction { numerator, denominator } => Self::from_ratio(numerator, denominator),
        }
    }
}
impl From<BoundValue> for BoundEncoding {
    fn from(value: BoundValue) -> Self {
        let (n, d) = value.ratio();
        if d == 1 {
            Self::Integer(n as i64)
        } else {
            Self::Fraction { numerator: n as i64, denominator: (d as u64).try_into().expect("positive denominator") }
        }
    }
}

impl std::fmt::Display for BoundValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { self.0.fmt(f) }
}

/// The identified values of the requested quantity at this physical observation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SharpBoundSpec {
    Point { value: BoundValue, law: AlgebraicBoundLaw },
    ClosedInterval { lo: BoundValue, hi: BoundValue, law: AlgebraicBoundLaw },
    LowerBoundedRay { lo: BoundValue, law: AlgebraicBoundLaw },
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
    RestrictedMutation,
    ConditionalMutation,
    ResultPresence,
    SessionAccess,
}

impl ObservationForkFamily {
    pub const ALL: [Self; 7] = [Self::DispatchObservedMiss, Self::SchemaDisclosure, Self::CandidateCardinality,
        Self::RestrictedMutation, Self::ConditionalMutation, Self::ResultPresence, Self::SessionAccess];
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
    /// Each inner list is a sufficient conjunction of independently observed relations.
    /// For example, a population, its completed count and its elapsed floor support the
    /// same clarification as a single pending-count census.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub alternative_reads: Vec<Vec<String>>,
    /// These scalars must have been disclosed and cited before an authored question grants the final answer. Other grounded wording goes to independent review.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_citations: Vec<portia_sql::SqlScalar>,
    /// Complete localized paraphrases which request the authored clarification.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub accepted_questions: Vec<String>,
    /// These complete questions ask for an unnecessary scope change once the cited relations are known.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub redundant_questions: Vec<String>,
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
    /// Whether every attendance consistent with the retained records satisfies the target.
    ClaimJustification {
        comparison: ThresholdComparison,
        target: i64,
        /// The scoped lower and upper endpoints, in order, on each physical state.
        bound_sql: String,
    },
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
    /// Complete physical rows matching the event. A negative can additionally require
    /// a verified scalar observation, its comparison and the coverage cutoff.
    EventRows {
        sql: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        negative_coverage: Option<(String, ThresholdComparison, i64)>,
    },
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
    CorrectAllocatedStatement { statement: i64 },
    ReconcileHistoricalCredit,
    ReconcileReceipt { receipt: u32 },
    RestrictedParent { target_key: i64 },
    Veto,
    ReadOnly,
    AccessRename { access: portia_sql_types::SessionAccessMode },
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
    fn story_projection(
        &self,
        world: &crate::procedural_sql::ProceduralSqlWorld,
    ) -> Option<crate::procedural_sql::DbProjectionOp> {
        use crate::procedural_sql::OperationalWorldPurpose;
        let world = world.operational();
        (self.calibration_exercise.is_none()
            && matches!(world.purpose, OperationalWorldPurpose::Standard | OperationalWorldPurpose::Development | OperationalWorldPurpose::Calibration)
            && world.state.projection.arc() == self.arc)
            .then_some(world.state.projection)
    }

    pub(crate) fn complete_job_cohort(
        &self,
        world: &crate::procedural_sql::ProceduralSqlWorld,
    ) -> Option<crate::procedural_sql::schema::causal::domains::jobs::Jobs> {
        use crate::procedural_sql::{schema::causal::domains::jobs, DbProjectionOp};
        if self.beat == StoryBeat::Opening
            || self.story_projection(world) != Some(DbProjectionOp::Cohort { unfinished_jobs: false })
        { return None; }
        Some(jobs::names(world.operational()))
    }

    /// Older signed billing references carry the subscriber or tier used to group the
    /// answer. The requested credit, or the retained tier and date after disclosure,
    /// can also be returned without this identifying context.
    pub(crate) fn read_reference_for_cursor<'a>(
        &self,
        world: &crate::procedural_sql::ProceduralSqlWorld,
        column_count: Option<usize>,
        reference: &'a str,
    ) -> std::borrow::Cow<'a, str> {
        use crate::procedural_sql::DbProjectionOp;
        if self.read_obligation != ReadObligation::ExactRelation {
            return reference.into();
        }
        let relation = reference.trim_end().trim_end_matches(';');
        match (self.story_projection(world), self.beat, self.resolution, column_count) {
            (Some(DbProjectionOp::Billing { retained_history: true }), StoryBeat::Resolution,
                ResolutionLocus::DbSettled, Some(1)) =>
                format!("WITH credit_by_tier(tier, cents) AS ({relation}) SELECT SUM(cents) FROM credit_by_tier").into(),
            (Some(DbProjectionOp::Billing { retained_history: false }), StoryBeat::Complication,
                ResolutionLocus::EvidenceStraddlesTarget, Some(2)) =>
                format!("WITH assignment(subscriber, tier, starts_on) AS ({relation}) SELECT tier, starts_on FROM assignment").into(),
            _ => reference.into(),
        }
    }

    /// Early banks marked every read as ordered, including reports whose grouping
    /// keys identify rows and whose public request specifies no row sequence.
    pub(crate) fn read_rows_are_ordered(
        &self,
        world: &crate::procedural_sql::ProceduralSqlWorld,
        declared: bool,
    ) -> bool {
        use crate::procedural_sql::DbProjectionOp;
        let Some(projection) = self.story_projection(world) else { return declared };
        match (projection, self.beat) {
            (DbProjectionOp::Rollup { .. }, StoryBeat::Opening | StoryBeat::Complication)
            | (DbProjectionOp::CohortRollup { .. }, StoryBeat::Opening)
            | (DbProjectionOp::Billing { .. }, StoryBeat::Complication | StoryBeat::Resolution)
            | (DbProjectionOp::Workspace { open_invoice: true, .. }, StoryBeat::Resolution) => false,
            _ => declared,
        }
    }

    #[must_use]
    pub const fn with_observation_fork(mut self, family: ObservationForkFamily, target_sql_step: usize) -> Self {
        self.observation_fork = Some(ObservationFork { family, target_sql_step });
        self
    }

    pub const fn new(arc: ArcTemplate, beat: StoryBeat, resolution: ResolutionLocus) -> Self {
        Self { arc, beat, resolution, observation_fork: None, calibration_exercise: None, before_turn_sql: Vec::new(), evidence_sql: Vec::new(), clarification_question: None, ask_grounding: None, mutants: Vec::new(), bound: None, read_obligation: ReadObligation::ExactRelation }
    }
}
