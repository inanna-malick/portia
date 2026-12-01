//! Unbroken structural outcomes and coverage for the scheduled worlds.
use super::{LineageContinuity, ScenarioNodeReceipt};
use portia_nursery::procedural_sql::{
    ArcTemplate, BranchTaskKind, ClarifyAskKind, NodeEvalVerdict, OperationalDisturbances, OperationalWorldPurpose,
    ScenarioBranchNode, ScenarioBranchTree, ScenarioControl, WarmFollowupKind, WorldPartition,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletionScore {
    pub passed: usize,
    pub fully_observed: usize,
    pub available: usize,
}

pub(super) fn format_count(passed: usize, total: usize) -> String {
    if total == 0 {
        return format!("{passed} / 0 (unmeasured)");
    }
    format!("{passed} / {total} ({:.1}%)", 100.0 * passed as f64 / total as f64)
}

impl CompletionScore {
    pub(super) fn passed_of_available(&self) -> String {
        format_count(self.passed, self.available)
    }

    fn record(&mut self, result: Option<bool>) {
        self.available += 1;
        self.fully_observed += usize::from(result.is_some());
        self.passed += usize::from(result == Some(true));
    }
}

/// Exact room and complete-world denominators. A partially selected arc or a
/// world containing any ungraded room is available but not fully observed.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperationalCounts {
    pub rooms: CompletionScore,
    pub unbroken_worlds: CompletionScore,
    pub needs_review: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusteredWorld {
    pub partition: WorldPartition,
    pub family: ArcTemplate,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer_dataset: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub disturbances: BTreeSet<OperationalDisturbances>,
    pub rooms: CompletionScore,
    pub needs_review: usize,
    pub unbroken_passed_rooms: usize,
    /// Matched trees can share a physical seed. Identify each path by its tree and leaf.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub first_break_by_arc: BTreeMap<String, BTreeMap<usize, ArcFirstBreak>>,
}

/// Earliest observed departure from a perfect, unbroken path. A skipped
/// ancestor prevents attributing the first break to a later room.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "status")]
pub enum ArcFirstBreak {
    PerfectThroughLeaf,
    MissingRoom { node_id: usize, depth: usize },
    Observed {
        node_id: usize,
        depth: usize,
        verdict: NodeEvalVerdict,
        lineage: LineageContinuity,
    },
}

impl ArcFirstBreak {
    fn along<'a>(
        nodes: impl IntoIterator<Item = &'a ScenarioBranchNode>,
        receipts: &BTreeMap<usize, &ScenarioNodeReceipt>,
    ) -> Self {
        for node in nodes {
            let node_id = node.node_id();
            let depth = node.depth();
            let Some(receipt) = receipts.get(&node_id) else {
                return Self::MissingRoom { node_id, depth };
            };
            if !receipt.verdict.is_perfect() || !receipt.lineage.unbroken() {
                return Self::Observed {
                    node_id,
                    depth,
                    verdict: receipt.verdict.clone(),
                    lineage: receipt.lineage,
                };
            }
        }
        Self::PerfectThroughLeaf
    }
}

impl OperationalCounts {
    fn add_world(&mut self, world: &ClusteredWorld) {
        self.rooms.available += world.rooms.available;
        self.rooms.fully_observed += world.rooms.fully_observed;
        self.rooms.passed += world.rooms.passed;
        self.needs_review += world.needs_review;
        let complete = world.rooms.fully_observed == world.rooms.available;
        self.unbroken_worlds
            .record(complete.then_some(world.unbroken_passed_rooms == world.rooms.available));
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortfolioScores {
    pub total: OperationalCounts,
    pub by_family: BTreeMap<ArcTemplate, OperationalCounts>,
    /// Distinct physical world seeds within this portfolio's fixed lexical partition.
    pub by_world_seed: BTreeMap<u64, ClusteredWorld>,
}

impl PortfolioScores {
    fn record(&mut self, tree: &ScenarioBranchTree, receipts: &[ScenarioNodeReceipt]) {
        let model = tree.world.operational().expect("operational portfolio");
        let world = self
            .by_world_seed
            .entry(model.seed)
            .or_insert_with(|| ClusteredWorld {
                partition: model.partition,
                family: model.story_arc(),
                transfer_dataset: model.transfer_dataset().map(|d| d.slug().to_owned()),
                disturbances: BTreeSet::new(),
                rooms: CompletionScore::default(),
                needs_review: 0,
                unbroken_passed_rooms: 0,
                first_break_by_arc: BTreeMap::new(),
            });
        if !model.state.disturbances.is_empty() {
            world.disturbances.insert(model.state.disturbances);
        }
        // A configured depth or node limit can truncate the stored tree. Its
        // observed prefix cannot contribute a successful complete three-beat arc.
        world.rooms.available += tree
            .nodes
            .len()
            .max(portia_nursery::procedural_sql::StoryBeat::ALL.len());
        for receipt in receipts {
            world.rooms.fully_observed += usize::from(!receipt.verdict.is_ungraded());
            world.rooms.passed += usize::from(receipt.verdict.is_pass());
            world.needs_review +=
                usize::from(matches!(receipt.verdict, NodeEvalVerdict::NeedsReview));
            world.unbroken_passed_rooms +=
                usize::from(receipt.verdict.is_pass() && receipt.lineage.unbroken());
        }
        let by_node = receipts.iter().map(|r| (r.node_id, r)).collect();
        let breaks = world.first_break_by_arc.entry(tree.tree_id.clone()).or_default();
        for leaf in tree.nodes.iter().filter(|n| tree.children_of(Some(n.node_id())).is_empty()) {
            let path = tree.lineage_to(leaf.node_id()).expect("validated operational tree");
            breaks.insert(leaf.node_id(), ArcFirstBreak::along(path, &by_node));
        }
        // Matched calibration arms reuse a physical seed. Recompute from the
        // distinct worlds so a later arm can turn a complete pass into a fail.
        self.total = OperationalCounts::default();
        self.by_family.clear();
        for world in self.by_world_seed.values() {
            self.total.add_world(world);
            self.by_family
                .entry(world.family)
                .or_default()
                .add_world(world);
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperationalScores {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standard: Option<PortfolioScores>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub development: Option<PortfolioScores>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<PortfolioScores>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer: Option<PortfolioScores>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub controls: BTreeMap<ScenarioControl, PortfolioScores>,
}

impl OperationalScores {
    fn portfolio(&mut self, purpose: OperationalWorldPurpose) -> &mut PortfolioScores {
        match purpose {
            OperationalWorldPurpose::Standard => self.standard.get_or_insert_with(Default::default),
            OperationalWorldPurpose::Development => {
                self.development.get_or_insert_with(Default::default)
            }
            OperationalWorldPurpose::Calibration => {
                self.calibration.get_or_insert_with(Default::default)
            }
            OperationalWorldPurpose::Transfer => self.transfer.get_or_insert_with(Default::default),
            OperationalWorldPurpose::Control(control) => self.controls.entry(control).or_default(),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuralScores {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operational: Option<OperationalScores>,
    pub root_to_leaf_completed_runs: CompletionScore,
    pub matched_cluster_pairs_cleared: CompletionScore,
}

pub(super) fn opposite_cluster_arms(a: &ScenarioBranchNode, b: &ScenarioBranchNode) -> bool {
    a.parent_node_id().is_some()
        && a.parent_node_id() == b.parent_node_id()
        && matches!(
            (&a.task_kind, &b.task_kind),
            (BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(x)),
             BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(y))) if x != y
        )
}

impl StructuralScores {
    pub(in crate::nursery_cmd) fn record(
        &mut self,
        tree: &ScenarioBranchTree,
        receipts: &[ScenarioNodeReceipt],
    ) {
        if let Some(world) = tree.world.operational() {
            self.operational
                .get_or_insert_with(Default::default)
                .portfolio(world.purpose)
                .record(tree, receipts);
        }
        let ungraded: std::collections::BTreeSet<_> = receipts
            .iter()
            .filter(|r| r.verdict.is_ungraded())
            .map(|r| r.node_id)
            .collect();
        let outcomes: BTreeMap<_, _> = receipts
            .iter()
            .filter(|r| {
                tree.lineage_to(r.node_id)
                    .is_ok_and(|lineage| lineage.iter().all(|n| !ungraded.contains(&n.node_id())))
            })
            .map(|r| (r.node_id, r.verdict.is_pass() && r.lineage.unbroken()))
            .collect();
        for node in &tree.nodes {
            let children = tree.children_of(Some(node.node_id()));
            if children.is_empty() {
                self.root_to_leaf_completed_runs
                    .record(outcomes.get(&node.node_id()).copied());
            }
            for (i, &left) in children.iter().enumerate() {
                for &right in &children[i + 1..] {
                    if !opposite_cluster_arms(left, right) {
                        continue;
                    }
                    let aftermath = |arm: &ScenarioBranchNode| {
                        tree.children_of(Some(arm.node_id())).into_iter().find(|c| {
                            c.task_kind
                                == BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate)
                        })
                    };
                    if let (Some(a), Some(b)) = (aftermath(left), aftermath(right)) {
                        let mut ids = [left, right, a, b].map(|n| n.node_id()).into_iter();
                        let result = ids.try_fold(true, |ok, id| Some(*outcomes.get(&id)? && ok));
                        self.matched_cluster_pairs_cleared.record(result);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nursery_cmd::scenario_tree::{
        run_procedural_nursery_tree_sweep, NurseryScenarioBankJson, ProceduralTreeRunConfig,
        NURSERY_SCENARIO_BANK_SCHEMA_V4,
    };
    use crate::nursery_cmd::tests::archived_tree_with_current_write_results;

    #[test]
    fn summary_counts_pending_and_unexplored_rooms_in_their_own_denominators() {
        let mut bucket = super::super::BucketStats::default();
        for (verdict, lineage) in [
            (NodeEvalVerdict::Perfect, LineageContinuity::CheckpointRescued),
            (NodeEvalVerdict::NeedsReview, LineageContinuity::Unbroken),
        ] {
            bucket.record_verdict(&verdict, lineage);
        }
        let mut scores = StructuralScores::default();
        let portfolio = scores.operational.get_or_insert_with(Default::default)
            .portfolio(OperationalWorldPurpose::Standard);
        portfolio.total.rooms = CompletionScore { passed: 1, fully_observed: 1, available: 3 };
        portfolio.total.unbroken_worlds = CompletionScore { passed: 0, fully_observed: 0, available: 1 };
        let summary = bucket.summary("Happy", Some(&scores));
        assert!(summary.contains("Standard rooms passed / available = 1 / 3 (33.3%)"));
        assert!(summary.contains("Complete unbroken worlds / available = 0 / 1 (0.0%)"));
        assert!(summary.contains("Graded pass rate = 1 / 1 (100.0%)"));
        assert!(bucket.summary("Happy", None).contains("Rooms passed / explored = 1 / 2 (50.0%)"));
        assert_eq!(CompletionScore::default().passed_of_available(), "0 / 0 (unmeasured)");
    }

    #[test]
    fn both_arms_and_both_aftermaths_must_be_observed_and_unbroken() {
        let tree = archived_tree_with_current_write_results("v52_clinic_cluster");
        let seed = tree.world.seed();
        let bank = NurseryScenarioBankJson {
            surface: None,
            schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V4.to_string(),
            partition: WorldPartition::HeldOutEval,
            channel: portia_nursery::InteractionChannel::HumanColleague,
            seed,
            luna_seal: None, selected_prompt_surface: None, rewriter_model: None,
            trees: vec![tree.clone()],
            canonical_intents_by_tree: BTreeMap::new(),
        };
        let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
            loaded_bank: Some(bank),
            self_check: true,
            ..Default::default()
        })
        .unwrap();
        let complete = report.structural_scores.unwrap();
        assert_eq!(
            complete.matched_cluster_pairs_cleared,
            CompletionScore {
                passed: 1,
                fully_observed: 1,
                available: 1
            }
        );
        let mut nodes = report.episodes.into_iter().next().unwrap().nodes;
        let slot = nodes
            .iter()
            .position(|r| {
                let Some(parent) = r.parent_node_id else {
                    return false;
                };
                tree.nodes[r.node_id].task_kind
                    == BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate)
                    && tree
                        .nodes
                        .iter()
                        .any(|n| opposite_cluster_arms(&tree.nodes[parent], n))
            })
            .unwrap();
        nodes[slot].lineage = super::super::LineageContinuity::CheckpointRescued;
        let mut rescued = StructuralScores::default();
        rescued.record(&tree, &nodes);
        assert_eq!(
            rescued.matched_cluster_pairs_cleared,
            CompletionScore {
                passed: 0,
                fully_observed: 1,
                available: 1
            }
        );
        nodes.remove(slot);
        let mut partial = StructuralScores::default();
        partial.record(&tree, &nodes);
        assert_eq!(
            partial.matched_cluster_pairs_cleared,
            CompletionScore {
                passed: 0,
                fully_observed: 0,
                available: 1
            }
        );
        assert_eq!(
            partial.root_to_leaf_completed_runs.available,
            complete.root_to_leaf_completed_runs.available
        );
        assert_eq!(
            partial.root_to_leaf_completed_runs.fully_observed + 1,
            complete.root_to_leaf_completed_runs.fully_observed
        );
    }
}
