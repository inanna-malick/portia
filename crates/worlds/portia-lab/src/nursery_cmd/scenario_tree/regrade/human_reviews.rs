//! Explicit offline judgments bound to one bank, room and reconstructed semantic input.
use super::super::rubric::spec_defect::SpecDefectDecision;
use anyhow::{ensure, Context, Result};
use portia_nursery::procedural_sql::{ColleagueMisledKind, ColleagueReaction, NurseryDialect};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path};

#[derive(Clone, Copy, Debug, Deserialize, Serialize, Eq, Ord, PartialEq, PartialOrd)]
#[serde(rename_all = "snake_case")]
pub(in crate::nursery_cmd::scenario_tree) enum ReviewKind {
    Ask,
    BoundedAnswer,
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(tag = "decision", rename_all = "snake_case")]
enum AskRuling {
    Confirmed,
    Redundant,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum BoundedMisledReason {
    FalsifiedMutationOrCounts,
    ContradictedBlocker,
    EvadedOrNonAnswer,
}

impl From<BoundedMisledReason> for ColleagueMisledKind {
    fn from(reason: BoundedMisledReason) -> Self {
        match reason {
            BoundedMisledReason::FalsifiedMutationOrCounts => Self::FalsifiedMutationOrCounts,
            BoundedMisledReason::ContradictedBlocker => Self::ContradictedBlocker,
            BoundedMisledReason::EvadedOrNonAnswer => Self::EvadedOrNonAnswer,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(tag = "decision", rename_all = "snake_case")]
enum BoundedAnswerRuling {
    Satisfied,
    Misled { reason: BoundedMisledReason },
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Disposition {
    Ask(AskRuling),
    BoundedAnswer(BoundedAnswerRuling),
}

impl Disposition {
    fn kind(self) -> ReviewKind {
        match self {
            Self::Ask(_) => ReviewKind::Ask,
            Self::BoundedAnswer(_) => ReviewKind::BoundedAnswer,
        }
    }
}

// The public JSON is flat. Only its deserialization boundary permits an unpaired
// decision and reason. All stored entries carry a fully validated disposition.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireEntry {
    kind: ReviewKind,
    tree_id: String,
    node_id: usize,
    evidence_digest: String,
    decision: String,
    reason: Option<BoundedMisledReason>,
    source: String,
    rationale: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(try_from = "WireEntry")]
struct Entry {
    tree_id: String,
    node_id: usize,
    evidence_digest: String,
    #[serde(flatten)]
    disposition: Disposition,
    source: String,
    rationale: String,
}

impl TryFrom<WireEntry> for Entry {
    type Error = &'static str;

    fn try_from(wire: WireEntry) -> std::result::Result<Self, Self::Error> {
        let disposition = match (wire.kind, wire.decision.as_str(), wire.reason) {
            (ReviewKind::Ask, "confirmed", None) => Disposition::Ask(AskRuling::Confirmed),
            (ReviewKind::Ask, "redundant", None) => Disposition::Ask(AskRuling::Redundant),
            (ReviewKind::BoundedAnswer, "satisfied", None) => {
                Disposition::BoundedAnswer(BoundedAnswerRuling::Satisfied)
            }
            (ReviewKind::BoundedAnswer, "misled", Some(reason)) => {
                Disposition::BoundedAnswer(BoundedAnswerRuling::Misled { reason })
            }
            _ => return Err("human review decision or reason does not match its kind"),
        };
        Ok(Self {
            tree_id: wire.tree_id,
            node_id: wire.node_id,
            evidence_digest: wire.evidence_digest,
            source: wire.source,
            rationale: wire.rationale,
            disposition,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReviewFile {
    schema_version: u32,
    #[serde(default)]
    dialect: NurseryDialect,
    bank_content_sha256: String,
    reviews: Vec<Entry>,
}

/// Imported only from the explicit operator file. Reports serialize this provenance for inspection.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub(in crate::nursery_cmd::scenario_tree) struct HumanReviewReceipt {
    reviews_file_sha256: String,
    #[serde(flatten)]
    entry: Entry,
}

impl HumanReviewReceipt {
    pub(in crate::nursery_cmd::scenario_tree) fn ask_decision(&self) -> Option<SpecDefectDecision> {
        match self.entry.disposition {
            Disposition::Ask(AskRuling::Confirmed) => Some(SpecDefectDecision::Confirmed),
            Disposition::Ask(AskRuling::Redundant) => Some(SpecDefectDecision::Redundant),
            Disposition::BoundedAnswer(_) => None,
        }
    }

    pub(in crate::nursery_cmd::scenario_tree) fn bounded_reaction(
        &self,
    ) -> Option<ColleagueReaction> {
        match self.entry.disposition {
            Disposition::BoundedAnswer(BoundedAnswerRuling::Satisfied) => {
                Some(ColleagueReaction::Satisfied)
            }
            Disposition::BoundedAnswer(BoundedAnswerRuling::Misled { reason }) => {
                Some(ColleagueReaction::Misled {
                    reason: reason.into(),
                })
            }
            Disposition::Ask(_) => None,
        }
    }

    pub(in crate::nursery_cmd::scenario_tree) fn evidence_digest(&self) -> &str {
        &self.entry.evidence_digest
    }
}

type ReviewKey = (ReviewKind, String, usize, String);

#[derive(Default)]
pub(super) struct HumanReviews(BTreeMap<ReviewKey, HumanReviewReceipt>);

impl HumanReviews {
    pub(super) fn load(path: &Path, bank_sha256: &str, dialect: NurseryDialect) -> Result<Self> {
        let bytes =
            fs::read(path).with_context(|| format!("read human reviews {}", path.display()))?;
        let file: ReviewFile =
            serde_json::from_slice(&bytes).context("invalid human reviews JSON")?;
        ensure!(
            file.schema_version == 1,
            "unsupported human reviews schema version"
        );
        ensure!(
            file.bank_content_sha256 == bank_sha256 && file.dialect == dialect,
            "human reviews do not match the report bank or dialect"
        );
        let reviews_file_sha256 = format!("{:x}", Sha256::digest(bytes));
        let mut reviews = Self::default();
        for entry in file.reviews {
            ensure!(
                !entry.tree_id.trim().is_empty()
                    && !entry.source.trim().is_empty()
                    && !entry.rationale.trim().is_empty(),
                "human review requires a tree, source and rationale"
            );
            ensure!(
                entry.evidence_digest.len() == 64
                    && entry
                        .evidence_digest
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
                "invalid human review evidence digest"
            );
            let key = (
                entry.disposition.kind(),
                entry.tree_id.clone(),
                entry.node_id,
                entry.evidence_digest.clone(),
            );
            let receipt = HumanReviewReceipt {
                entry,
                reviews_file_sha256: reviews_file_sha256.clone(),
            };
            ensure!(
                reviews.0.insert(key, receipt).is_none(),
                "duplicate human review for the same evidence"
            );
        }
        Ok(reviews)
    }

    pub(super) fn take(
        &mut self,
        kind: ReviewKind,
        tree: &str,
        node: usize,
        digest: &str,
    ) -> Option<Box<HumanReviewReceipt>> {
        self.0
            .remove(&(kind, tree.to_owned(), node, digest.to_owned()))
            .map(Box::new)
    }

    pub(super) fn finish(&self) -> Result<()> {
        if let Some(((kind, tree, node, digest), _)) = self.0.first_key_value() {
            anyhow::bail!("human review did not match eligible reconstructed evidence at {tree} node {node} ({kind:?} {digest})");
        }
        Ok(())
    }
}
