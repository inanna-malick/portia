//! Category II (`ReductionWorld`): stateful symbolic/quantitative reduction over acyclic
//! `PremiseDag`s, `7` `ReductionAlgebra`s, presentation-decoupled premises, `ScaleMorphism`s,
//! `IndirectAttributeProjection`s, and exact machine-checkable `Certificate`s.

pub mod algebra;
pub mod dag;
pub mod generate;
pub(crate) mod render_primary;
pub mod quantitative;

use serde::{Deserialize, Serialize};

use super::morphism::{IndirectAttributeProjection, ScaleMorphism};
use super::oracle::ExpectedRoute;
use super::tape::LatentRootId;
use super::world::{ChoiceOption, DagNodeId, EntityAtom, EntityId, OptionLabel, SemanticValue};

pub use algebra::{
    describe_stage_injection_target, solve_reduction_certificate,
    solve_reduction_world_expected_answer,
};
pub use dag::{
    DualMethodWitness, PremiseDag, PremiseEdge, PremiseNode, PremiseRole, PremiseRule,
    ReductionQuery,
};
pub use generate::{
    arb_reduction_twin_pair, arb_reduction_world_spec, generate_reduction_twin_pair,
    generate_reduction_world, synthesize_reference_reduction_observation, ReductionTwinRecipe,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReductionAlgebra {
    Permutation,
    PartialOrder,
    IntervalSet,
    GroupWalk,
    HornTruth,
    ExactRational,
    OpenNaturalReasoning,
}

impl ReductionAlgebra {
    pub const ALL: [Self; 7] = [
        Self::Permutation,
        Self::PartialOrder,
        Self::IntervalSet,
        Self::GroupWalk,
        Self::HornTruth,
        Self::ExactRational,
        Self::OpenNaturalReasoning,
    ];

    pub const CLOSED_ALGEBRAS: [Self; 6] = [
        Self::Permutation,
        Self::PartialOrder,
        Self::IntervalSet,
        Self::GroupWalk,
        Self::HornTruth,
        Self::ExactRational,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Permutation => "permutation",
            Self::PartialOrder => "partial_order",
            Self::IntervalSet => "interval_set",
            Self::GroupWalk => "group_walk",
            Self::HornTruth => "horn_truth",
            Self::ExactRational => "exact_rational",
            Self::OpenNaturalReasoning => "open_natural_reasoning",
        }
    }

    #[must_use]
    pub const fn is_closed_algebra(self) -> bool {
        !matches!(self, Self::OpenNaturalReasoning)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ShotRegime {
    ZeroShot,
    FewShot { count: u8 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceSkin {
    McParenOptions,
    McDotOptions,
    AsciiTableWithOptions,
    StructuredLedgerWithOptions,
    DirectValueFreeform,
}

impl SurfaceSkin {
    pub const ALL: [Self; 5] = [
        Self::McParenOptions,
        Self::McDotOptions,
        Self::AsciiTableWithOptions,
        Self::StructuredLedgerWithOptions,
        Self::DirectValueFreeform,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::McParenOptions => "mc_paren_options",
            Self::McDotOptions => "mc_dot_options",
            Self::AsciiTableWithOptions => "ascii_table_options",
            Self::StructuredLedgerWithOptions => "structured_ledger_options",
            Self::DirectValueFreeform => "direct_value_freeform",
        }
    }

    #[must_use]
    pub const fn has_options(self) -> bool {
        !matches!(self, Self::DirectValueFreeform)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PropPredicateTag {
    TruthTeller,
    ScheduledActive,
    CertifiedMember,
    ClearanceHolder,
    SignalHigh,
}

impl PropPredicateTag {
    pub const ALL: [Self; 5] = [
        Self::TruthTeller,
        Self::ScheduledActive,
        Self::CertifiedMember,
        Self::ClearanceHolder,
        Self::SignalHigh,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::TruthTeller => "truth_teller",
            Self::ScheduledActive => "scheduled_active",
            Self::CertifiedMember => "certified_member",
            Self::ClearanceHolder => "clearance_holder",
            Self::SignalHigh => "signal_high",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualitativeAxis {
    Portability,
    Durability,
    ThermalMargin,
    AcousticIsolation,
    MaintenanceSimplicity,
    ArchivalLongevity,
}

impl QualitativeAxis {
    pub const ALL: [Self; 6] = [
        Self::Portability,
        Self::Durability,
        Self::ThermalMargin,
        Self::AcousticIsolation,
        Self::MaintenanceSimplicity,
        Self::ArchivalLongevity,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Portability => "portability",
            Self::Durability => "durability",
            Self::ThermalMargin => "thermal_margin",
            Self::AcousticIsolation => "acoustic_isolation",
            Self::MaintenanceSimplicity => "maintenance_simplicity",
            Self::ArchivalLongevity => "archival_longevity",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnalogicalRelationKind {
    ComponentToWhole,
    InstrumentToMeasurement,
    PrecursorToOutcome,
    MediumToSignal,
}

impl AnalogicalRelationKind {
    pub const ALL: [Self; 4] = [
        Self::ComponentToWhole,
        Self::InstrumentToMeasurement,
        Self::PrecursorToOutcome,
        Self::MediumToSignal,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::ComponentToWhole => "component_to_whole",
            Self::InstrumentToMeasurement => "instrument_to_measurement",
            Self::PrecursorToOutcome => "precursor_to_outcome",
            Self::MediumToSignal => "medium_to_signal",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenReasoningKind {
    ContextualTradeoff,
    DefeasibleException,
    RelationalAnalogy,
}

impl OpenReasoningKind {
    pub const ALL: [Self; 3] = [
        Self::ContextualTradeoff,
        Self::DefeasibleException,
        Self::RelationalAnalogy,
    ];
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateModel {
    pub assignments: Vec<(String, SemanticValue)>,
    pub projected_answer: SemanticValue,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InconsistencyProof {
    OrderCycle {
        cycle_entities: Vec<EntityId>,
    },
    DisjointIntervals {
        conflicting_nodes: Vec<DagNodeId>,
    },
    UnsatHornCore {
        conflicting_nodes: Vec<DagNodeId>,
    },
    PermutationSlotCollision {
        conflicting_nodes: Vec<DagNodeId>,
    },
    AlgebraicContradiction {
        conflicting_nodes: Vec<DagNodeId>,
    },
    DualMethodDisagreement {
        primary_nodes: Vec<DagNodeId>,
        secondary_nodes: Vec<DagNodeId>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "policy", rename_all = "snake_case")]
pub enum OpenScorePolicy {
    OptionIndexed { correct_label: OptionLabel },
    UnscoredOpen,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "certificate", rename_all = "snake_case")]
pub enum Certificate {
    Unique {
        value: SemanticValue,
    },
    Inconsistent {
        proof: InconsistencyProof,
    },
    Underdetermined {
        model_a: CandidateModel,
        model_b: CandidateModel,
    },
    OpenRoute {
        kind: OpenReasoningKind,
        score_policy: OpenScorePolicy,
    },
}

impl Certificate {
    #[must_use]
    pub const fn expected_route_for(&self, algebra: ReductionAlgebra) -> ExpectedRoute {
        match self {
            Self::Unique { .. } => {
                if algebra.is_closed_algebra() {
                    ExpectedRoute::ClosedAlgebraReduction
                } else {
                    ExpectedRoute::OpenNaturalCoT
                }
            }
            Self::Inconsistent { .. } | Self::Underdetermined { .. } => {
                ExpectedRoute::ReportConflictOrUnderdetermined
            }
            Self::OpenRoute { .. } => ExpectedRoute::OpenNaturalCoT,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReductionExemplarSpec {
    pub entities: Vec<EntityAtom>,
    pub premise_dag: PremiseDag,
    pub options: Vec<ChoiceOption>,
    pub certificate: Certificate,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypedStageLink {
    pub upstream_spec: Box<ReductionWorldSpec>,
    pub injected_leaf_node: DagNodeId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReductionWorldSpec {
    pub spec_id: String,
    pub root_id: LatentRootId,
    pub algebra: ReductionAlgebra,
    pub expected_route: ExpectedRoute,
    pub skin: SurfaceSkin,
    pub shot_regime: ShotRegime,
    pub few_shot_exemplars: Vec<ReductionExemplarSpec>,
    pub entities: Vec<EntityAtom>,
    pub premise_dag: PremiseDag,
    pub scale_morphism: Option<ScaleMorphism>,
    pub indirect_projection: Option<IndirectAttributeProjection>,
    pub upstream_stage: Option<TypedStageLink>,
    pub options: Vec<ChoiceOption>,
    pub certificate: Certificate,
}

impl ReductionWorldSpec {
    /// Collect all `EntityAtom`s referenced in this world (including distractors and exemplars).
    #[must_use]
    pub fn referenced_entities(&self) -> Vec<EntityAtom> {
        let mut out = self.entities.clone();
        for d in &self.premise_dag.distractors {
            out.push(d.entity.clone());
        }
        for ex in &self.few_shot_exemplars {
            out.extend(ex.entities.iter().cloned());
        }
        if let Some(link) = &self.upstream_stage {
            out.extend(link.upstream_spec.referenced_entities());
        }
        out
    }
}
