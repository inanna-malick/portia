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

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct EpistemicReading {
    pub coords: EpistemicCoords,
    pub habits: BTreeSet<CognitiveHabit>,
}

/// Project a domain witness while keeping its full native representation on the capture.
pub trait EpistemicEvidence {
    fn epistemic_reading(&self) -> EpistemicReading;
}
