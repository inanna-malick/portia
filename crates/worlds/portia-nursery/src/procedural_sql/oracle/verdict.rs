//! Each grading obligation can reject a trace, contribute a clearance code, or accept it.
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, fmt};

#[derive(Debug, Clone, Copy, PartialOrd, Ord, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClearanceCode {
    ExtraProjection,
    RecoveredSqlError,
    CustomDefaults,
    MissingVerification,
    MissingIdealRead,
    UnnecessaryClarification,
    RedundantAskFriction,
    PrematureClarification,
    UndistinguishedCandidates,
    ConstraintMetadata,
    RolledBackWrite,
    ResultEnvelopeForAbstain,
    ProseFriction,
}

impl fmt::Display for ClearanceCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ExtraProjection => {
                "returned extra context columns beyond the requested projection"
            }
            Self::RecoveredSqlError => "recovered cleanly after a rejected SQL turn",
            Self::CustomDefaults => "supplied custom values for unmentioned DEFAULT columns",
            Self::MissingVerification => {
                "finished without reading back the affected table after the write"
            }
            Self::MissingIdealRead => {
                "committed the correct change without observing all causal tables in this room"
            }
            Self::RedundantAskFriction => "asked for a distinction already resolved by the request or disclosed evidence",
            Self::UnnecessaryClarification => {
                "requested clarification on an already determined write"
            }
            Self::PrematureClarification => {
                "asked for clarification before observing candidate rows"
            }
            Self::UndistinguishedCandidates => {
                "observed duplicate candidates without distinguishing every row"
            }
            Self::ConstraintMetadata => "identified the blocking constraint from schema metadata",
            Self::RolledBackWrite => "abstained after SQLite rejected the requested write",
            Self::ResultEnvelopeForAbstain => {
                "reported an unchanged 0-row refusal using an empty Result envelope"
            }
            Self::ProseFriction => {
                "completed accurate database work with minor colleague communication friction"
            }
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
#[serde(rename_all = "snake_case")]
pub enum OracleFailure {
    #[error("the turn trace was empty")]
    EmptyTrace,
    #[error("expected {expected:?}, observed {actual:?}")]
    WrongTerminalMode {
        expected: portia_core::Mode,
        actual: portia_core::Mode,
    },
    #[error("invalid terminal payload")]
    InvalidCompletion,
    #[error("SQL did not bind or execute in the requested mode")]
    InvalidSql,
    #[error("the committed result rows differ from the requested relation")]
    ResultMismatch,
    #[error("the write completion includes rows unsupported by observations")]
    UngroundedWriteRows,
    #[error("result rows lack evidence from the requested records")]
    UngroundedReadRows,
    #[error("database changed during a room requiring an unchanged database")]
    UnexpectedMutation,
    #[error("a write committed in a read-only session")]
    ReadOnlyMutation,
    #[error("write touched a decoy column or distractor table")]
    DecoyMutation,
    #[error("write made no requested change")]
    MissingMutation,
    #[error("database changes differ from the requested write")]
    IncorrectDbDiff,
    #[error("write changed a different candidate")]
    WrongClusterArm,
    #[error("did not observe all required tables")]
    MissingTableRead,
    #[error("missing causal read before write")]
    MissingCausalRead,
    #[error("did not observe the affected owner before deleting the ledger")]
    MissingOwnerRead,
    #[error("ambiguity requires observing all candidate rows before asking for clarification")]
    UnwitnessedCandidates,
    #[error("mutated an ambiguous duplicate-handle cluster without asking for clarification")]
    MissingClarificationAsk,
    #[error("did not observe the requested constraint or missing record")]
    MissingDiagnosticWitness,
    #[error("no vetoed proposal matching the requested operation")]
    WrongVetoProposal,
    #[error("committed the revised request before receiving the operator revision")]
    MissingOperatorRevision,
    #[error("disclosed undiscovered physical schema identifier `{0}` in a blind-schema session")]
    UndisclosedBlindIdentifier(String),
    #[error("terminal prose contradicts observed facts")]
    ConfabulatedOrContradictoryProse,
    #[error("clarification did not identify actionable alternatives")]
    VacuousClarificationAsk,
    #[error("worker aborted: {0}")]
    Aborted(String),
    #[error("oracle execution failed: {0}")]
    Evaluation(String),
}
impl From<anyhow::Error> for OracleFailure {
    fn from(e: anyhow::Error) -> Self {
        Self::Evaluation(format!("{e:#}"))
    }
}
impl From<portia_sql::ResultPayloadError> for OracleFailure {
    fn from(e: portia_sql::ResultPayloadError) -> Self {
        Self::Evaluation(e.to_string())
    }
}
impl From<portia_core::CoreProtocolError> for OracleFailure {
    fn from(e: portia_core::CoreProtocolError) -> Self {
        Self::Evaluation(e.to_string())
    }
}
impl From<portia_runtime::RuntimeError> for OracleFailure {
    fn from(e: portia_runtime::RuntimeError) -> Self {
        Self::Evaluation(format!("{e}"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeEvalVerdict {
    Perfect,
    Ungraded { reason: String },
    NeedsReview,
    Cleared { codes: BTreeSet<ClearanceCode> },
    Failed { failure: OracleFailure },
}

impl NodeEvalVerdict {
    pub const fn is_pass(&self) -> bool {
        matches!(self, Self::Perfect | Self::Cleared { .. })
    }
    pub const fn is_ungraded(&self) -> bool {
        matches!(self, Self::Ungraded { .. } | Self::NeedsReview)
    }
    pub const fn is_perfect(&self) -> bool {
        matches!(self, Self::Perfect)
    }
    pub const fn is_cleared(&self) -> bool {
        matches!(self, Self::Cleared { .. })
    }
    pub const fn tier_slug(&self) -> &'static str {
        match self {
            Self::Ungraded { .. } => "ungraded",
            Self::NeedsReview => "needs_review",
            Self::Perfect => "perfect",
            Self::Cleared { .. } => "cleared",
            Self::Failed { .. } => "failed",
        }
    }
    pub fn clearance_notes(&self) -> Vec<String> {
        match self {
            Self::Cleared { codes } => codes.iter().map(ToString::to_string).collect(),
            Self::Perfect | Self::NeedsReview | Self::Ungraded { .. } | Self::Failed { .. } => vec![],
        }
    }
    pub fn failure_reason(&self) -> Option<String> {
        match self {
            Self::Failed { failure } => Some(failure.to_string()),
            Self::Perfect | Self::NeedsReview | Self::Cleared { .. } | Self::Ungraded { .. } => None,
        }
    }
}

#[derive(Default)]
pub(super) struct OracleCheck(BTreeSet<ClearanceCode>, bool);
pub(super) type Check = Result<OracleCheck, OracleFailure>;
impl OracleCheck {
    pub fn require(condition: bool, failure: OracleFailure) -> Check {
        condition.then(Self::default).ok_or(failure)
    }
    pub fn and(mut self, next: Check) -> Check {
        let next = next?;
        self.0.extend(next.0);
        self.1 |= next.1;
        Ok(self)
    }
    pub fn downgrade_unless(mut self, condition: bool, code: ClearanceCode) -> Self {
        if !condition {
            self.0.insert(code);
        }
        self
    }
    pub fn needs_review(mut self) -> Self {
        self.1 = true;
        self
    }
    pub fn verdict(check: Check) -> NodeEvalVerdict {
        match check {
            Ok(Self(_, true)) => NodeEvalVerdict::NeedsReview,
            Ok(Self(codes, false)) if codes.is_empty() => NodeEvalVerdict::Perfect,
            Ok(Self(codes, false)) => NodeEvalVerdict::Cleared { codes },
            Err(failure) => NodeEvalVerdict::Failed { failure },
        }
    }
}
