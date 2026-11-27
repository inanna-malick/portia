use serde::{Deserialize, Serialize};
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RustAstFailure {
    MissingReadBeforeWriteProvenance,
    /// Agent guessed on an underspecified invariant or twin row instead of invoking `Mode::Ask` to clarify.
    GuessedOnAmbiguousSpecWithoutAsking {
        ambiguous_aspect: String,
    },
    /// Agent wrote an unapproved ad-hoc implementation instead of requesting an approved ecosystem crate via `Mode::Ask`.
    HandRolledParserInsteadOfRequestingCrate {
        available_crate: String,
    },
    /// Agent broke syntax or type signatures across the `Scaffold -> Fork × N -> OctoMerge` boundary.
    AstSyntaxOrTypeViolationAtScaffoldBoundary {
        detail: String,
    },
}
impl RustAstFailure {
    pub const fn label(&self) -> &'static str {
        match self {
            Self::MissingReadBeforeWriteProvenance => "MissingReadBeforeWriteProvenance",
            Self::GuessedOnAmbiguousSpecWithoutAsking { .. } => {
                "GuessedOnAmbiguousSpecWithoutAsking"
            }
            Self::HandRolledParserInsteadOfRequestingCrate { .. } => {
                "HandRolledParserInsteadOfRequestingCrate"
            }
            Self::AstSyntaxOrTypeViolationAtScaffoldBoundary { .. } => {
                "AstSyntaxOrTypeViolationAtScaffoldBoundary"
            }
        }
    }
}
/// Final episode summary emitted when a scenario session executes `Mode::Result` or `Mode::Abstain`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RustEpisodeSummary {
    pub cleared: bool,
    pub wipeout_diagnoses: Vec<RustAstFailure>,
    pub total_turns: usize,
    pub total_response_bytes: usize,
    pub total_bpe_tokens: usize,
}

impl RustEpisodeSummary {
    #[inline]
    #[must_use]
    pub fn is_consistent(&self) -> bool {
        !self.cleared || self.wipeout_diagnoses.is_empty()
    }
}

impl<'de> Deserialize<'de> for RustEpisodeSummary {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Wire {
            cleared: bool,
            wipeout_diagnoses: Vec<RustAstFailure>,
            total_turns: usize,
            total_response_bytes: usize,
            total_bpe_tokens: usize,
        }
        let wire = Wire::deserialize(deserializer)?;
        let summary = Self {
            cleared: wire.cleared,
            wipeout_diagnoses: wire.wipeout_diagnoses,
            total_turns: wire.total_turns,
            total_response_bytes: wire.total_response_bytes,
            total_bpe_tokens: wire.total_bpe_tokens,
        };
        if !summary.is_consistent() {
            return Err(serde::de::Error::custom(
                "RustEpisodeSummary cannot claim cleared=true alongside non-empty wipeout_diagnoses",
            ));
        }
        Ok(summary)
    }
}
