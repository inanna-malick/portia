//! Unbroken structural outcomes and coverage for the scheduled worlds.
use super::ScenarioNodeReceipt;
use portia_nursery::procedural_sql::{
    BranchTaskKind, ClarifyAskKind, ScenarioBranchNode, ScenarioBranchTree, WarmFollowupKind,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletionScore {
    pub passed: usize,
    pub fully_observed: usize,
    pub available: usize,
}

impl CompletionScore {
    fn record(&mut self, result: Option<bool>) {
        self.available += 1;
        self.fully_observed += usize::from(result.is_some());
        self.passed += usize::from(result == Some(true));
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuralScores {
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
    pub(in crate::nursery_cmd) fn record(&mut self, tree: &ScenarioBranchTree, receipts: &[ScenarioNodeReceipt]) {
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
        NURSERY_SCENARIO_BANK_SCHEMA_V3,
    };
    use portia_nursery::procedural_sql::{build_three_act_eval_portfolio, WorldPartition};

    #[test]
    fn both_arms_and_both_aftermaths_must_be_observed_and_unbroken() {
        let seed = 7;
        let tree = build_three_act_eval_portfolio(seed, None)
            .into_iter()
            .find(|tree| {
                let mut score = StructuralScores::default();
                score.record(tree, &[]);
                score.matched_cluster_pairs_cleared.available == 1
            })
            .unwrap();
        let bank = NurseryScenarioBankJson {
            surface: None,
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V3.to_string(),
            partition: WorldPartition::HeldOutEval,
            channel: portia_nursery::InteractionChannel::HumanColleague,
            seed,
            rewriter_model: None,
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
