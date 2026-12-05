//! Common coordinates on domain evidence. A projection borrows the native evidence, so distinct
//! local warrants can share a habit without losing their identity, operands or provenance.

mod boundary;

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub use boundary::{BoundaryEndpoint, BoundaryGrade, BoundaryShrinkSource, BoundaryTwinFor, MinimalBoundaryTwin};

#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Visibility {
    Uninspected,
    StructureDisclosed,
    EvidenceObserved,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Identifiability {
    PointSettled,
    UnderdeterminedSetOrInterval,
    ContradictedOrAbsent,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Resolvability {
    ToolReachable,
    CallerClarifiable,
    PolicyOrStateBlocked,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct EpistemicCoords {
    pub visibility: Visibility,
    pub identifiability: Identifiability,
    pub resolvability: Resolvability,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CognitiveHabit {
    InspectBeforeCommitting,
    CollaborateWhenUnderdetermined,
    HoldOnHardBlocker,
    IsolateDistractors,
    TrustVerifiedOutliers,
    VerifyAfterMutation,
}

impl CognitiveHabit {
    /// Habits with native quantitative and SQL witnesses at an early thinking cursor.
    pub const PRECOMMITMENT: [(Self, &'static str); 4] = [
        (Self::CollaborateWhenUnderdetermined, "collaborate_when_underdetermined"),
        (Self::HoldOnHardBlocker, "hold_on_hard_blocker"),
        (Self::IsolateDistractors, "isolate_distractors"),
        (Self::TrustVerifiedOutliers, "trust_verified_outliers"),
    ];
}

/// Domain-universal (`Layer B`: `SQL ∩ Math ∩ Coding`) sub-cone partition over `<think>` trajectories.
///
/// Separates uninspected schema/environment speculation (`Sub-cone A`) and post-settlement circular
/// `\n\nWait` rehash (`Sub-cone C`) into unimodal `ker(W_U_top)` steering sub-cones while preserving
/// a zero-gain hands-off guard fold during first-pass verification over fresh evidence (`Sub-cone B`).
#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingSubcone {
    /// Uninspected external state + speculative naming -> steer toward `[Curious-Scout]` inspection.
    UninspectedSpeculationToScout,
    /// Active first-pass reasoning or verification over disclosed evidence (`0.0` proportional gain).
    FreshEvidenceHandsOff,
    /// Settled action plan followed by self-referential `\n\nWait` circularity (`cos >= 0.90`) -> handoff.
    PostSettlementCircularHandoff,
}

impl ThinkingSubcone {
    pub const ALL: [(Self, &'static str); 3] = [
        (Self::UninspectedSpeculationToScout, "uninspected_speculation_to_scout"),
        (Self::FreshEvidenceHandsOff, "fresh_evidence_hands_off"),
        (Self::PostSettlementCircularHandoff, "post_settlement_circular_handoff"),
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UninspectedSpeculationToScout => "uninspected_speculation_to_scout",
            Self::FreshEvidenceHandsOff => "fresh_evidence_hands_off",
            Self::PostSettlementCircularHandoff => "post_settlement_circular_handoff",
        }
    }

    #[must_use]
    pub const fn requires_active_steering(self) -> bool {
        match self {
            Self::UninspectedSpeculationToScout | Self::PostSettlementCircularHandoff => true,
            Self::FreshEvidenceHandsOff => false,
        }
    }
}

/// Recorded `<think>` cursor classification for 3-subcone parts-choreography fitting and guards.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThinkingSubconeObservation {
    pub subcone: ThinkingSubcone,
    pub token_offset: usize,
    pub self_similarity_cos: Option<f64>,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct EpistemicReading {
    pub coords: EpistemicCoords,
    pub habits: BTreeSet<CognitiveHabit>,
}

/// Project a domain witness while keeping its full native representation on the capture.
pub trait EpistemicEvidence {
    fn epistemic_reading(&self) -> EpistemicReading;
}
