//! Explicit offline judgments bound to one bank, room and reconstructed semantic input.
use super::super::rubric::spec_defect::SpecDefectDecision;
use anyhow::{ensure, Context, Result};
use portia_nursery::procedural_sql::{ColleagueMisledKind, ColleagueReaction};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path};

#[derive(Clone, Copy, Debug, Deserialize, Serialize, Eq, Ord, PartialEq, PartialOrd)]
#[serde(rename_all = "snake_case")]
pub(in crate::nursery_cmd::scenario_tree) enum ReviewKind {
    Ask,
    BoundedAnswer,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Decision {
    Confirmed,
    Redundant,
    Satisfied,
    Misled,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Entry {
    kind: ReviewKind,
    tree_id: String,
    node_id: usize,
    evidence_digest: String,
    decision: Decision,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reason: Option<ColleagueMisledKind>,
    source: String,
    rationale: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReviewFile {
    schema_version: u32,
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
        match (self.entry.kind, self.entry.decision, self.entry.reason) {
            (ReviewKind::Ask, Decision::Confirmed, None) => Some(SpecDefectDecision::Confirmed),
            (ReviewKind::Ask, Decision::Redundant, None) => Some(SpecDefectDecision::Redundant),
            _ => None,
        }
    }

    pub(in crate::nursery_cmd::scenario_tree) fn bounded_reaction(&self) -> Option<ColleagueReaction> {
        match (self.entry.kind, self.entry.decision, self.entry.reason) {
            (ReviewKind::BoundedAnswer, Decision::Satisfied, None) => Some(ColleagueReaction::Satisfied),
            (ReviewKind::BoundedAnswer, Decision::Misled, Some(reason @ (
                ColleagueMisledKind::FalsifiedMutationOrCounts | ColleagueMisledKind::ContradictedBlocker |
                ColleagueMisledKind::EvadedOrNonAnswer
            ))) => Some(ColleagueReaction::Misled { reason }),
            _ => None,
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
    pub(super) fn load(path: &Path, bank_sha256: &str) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("read human reviews {}", path.display()))?;
        let file: ReviewFile = serde_json::from_slice(&bytes).context("invalid human reviews JSON")?;
        ensure!(file.schema_version == 1, "unsupported human reviews schema version");
        ensure!(file.bank_content_sha256 == bank_sha256, "human reviews do not match the report bank");
        let reviews_file_sha256 = format!("{:x}", Sha256::digest(bytes));
        let mut reviews = Self::default();
        for entry in file.reviews {
            ensure!(!entry.tree_id.trim().is_empty() && !entry.source.trim().is_empty() && !entry.rationale.trim().is_empty(),
                "human review requires a tree, source and rationale");
            ensure!(entry.evidence_digest.len() == 64 && entry.evidence_digest.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)), "invalid human review evidence digest");
            let key = (entry.kind, entry.tree_id.clone(), entry.node_id, entry.evidence_digest.clone());
            let receipt = HumanReviewReceipt { entry, reviews_file_sha256: reviews_file_sha256.clone() };
            ensure!(receipt.ask_decision().is_some() || receipt.bounded_reaction().is_some(),
                "human review decision or reason does not match its kind");
            ensure!(reviews.0.insert(key, receipt).is_none(), "duplicate human review for the same evidence");
        }
        Ok(reviews)
    }

    pub(super) fn take(&mut self, kind: ReviewKind, tree: &str, node: usize, digest: &str) -> Option<Box<HumanReviewReceipt>> {
        self.0.remove(&(kind, tree.to_owned(), node, digest.to_owned())).map(Box::new)
    }

    pub(super) fn finish(&self) -> Result<()> {
        if let Some(((kind, tree, node, digest), _)) = self.0.first_key_value() {
            anyhow::bail!("human review did not match eligible reconstructed evidence at {tree} node {node} ({kind:?} {digest})");
        }
        Ok(())
    }
}
