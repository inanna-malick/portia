//! Verify the paired portfolio before rewriting; verify both results before publishing either.

use super::bank_io::{rewrite_trees_into_bank, verify_scenario_bank_sqlite_h0};
use super::{NurseryScenarioBankJson, SharedRewriteTransport};
use anyhow::{ensure, Result};
use portia_nursery::{
    BranchTaskKind, InteractionChannel, ScenarioBranchTree, WorldPartition, WriteApprovalPolicy,
};
use std::path::Path;

pub(in crate::nursery_cmd) fn same_twin_task(human: &BranchTaskKind, ipc: &BranchTaskKind) -> bool {
    if let (
        BranchTaskKind::CommitDml {
            op: human_op,
            approval:
                WriteApprovalPolicy::Revise {
                    delta: human_delta,
                    operator_note: _,
                },
        },
        BranchTaskKind::CommitDml {
            op: ipc_op,
            approval:
                WriteApprovalPolicy::Revise {
                    delta: ipc_delta,
                    operator_note: _,
                },
        },
    ) = (human, ipc)
    {
        human_op == ipc_op && human_delta == ipc_delta
    } else {
        human == ipc
    }
}

pub(crate) fn save_twinned_eval_banks(
    (human, ipc): (Vec<ScenarioBranchTree>, Vec<ScenarioBranchTree>),
    seed: u64,
    rewriter: Option<&SharedRewriteTransport>,
    concurrency: usize,
    human_path: &Path,
    ipc_path: &Path,
) -> Result<NurseryScenarioBankJson> {
    ensure!(
        human.len() == ipc.len(),
        "twinned portfolios differ in tree count"
    );
    for (tree, twin) in human.iter().zip(&ipc) {
        ensure!(
            tree.channel == InteractionChannel::HumanColleague
                && twin.channel == InteractionChannel::SubagentIpc
                && tree.world == twin.world
                && tree.tree_id == twin.tree_id
                && tree.episode_index == twin.episode_index
                && tree.nodes.len() == twin.nodes.len(),
            "mismatched twinned tree {}",
            tree.tree_id
        );
        for (node, peer) in tree.nodes.iter().zip(&twin.nodes) {
            ensure!(
                node.coord == peer.coord
                    && same_twin_task(&node.task_kind, &peer.task_kind)
                    && node.difficulty_tier(&tree.world) == peer.difficulty_tier(&twin.world),
                "mismatched twin in tree {} at node {}",
                tree.tree_id,
                node.node_id()
            );
        }
    }
    let rewrite = |channel, trees| {
        rewrite_trees_into_bank(
            WorldPartition::HeldOutEval,
            channel,
            seed,
            trees,
            rewriter,
            concurrency,
        )
    };
    let human = rewrite(InteractionChannel::HumanColleague, human)?;
    let ipc = rewrite(InteractionChannel::SubagentIpc, ipc)?;
    verify_scenario_bank_sqlite_h0(&human)?;
    verify_scenario_bank_sqlite_h0(&ipc)?;
    crate::write_json_atomic_persist(human_path, &human)?;
    crate::write_json_atomic_persist(ipc_path, &ipc)?;
    Ok(human)
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_nursery::procedural_sql::{DmlOperationKind, ReadSelectShape};

    #[test]
    fn twin_task_identity_excludes_only_revision_prose() {
        let revise = |op, delta, note: &str| BranchTaskKind::CommitDml {
            op,
            approval: WriteApprovalPolicy::Revise {
                delta,
                operator_note: note.to_owned(),
            },
        };
        let op = DmlOperationKind::SingleKeyUpdate;
        let human = revise(op, 13, "Set this to 29 instead.");
        assert!(same_twin_task(
            &human,
            &revise(op, 13, "Revision: value = 29.")
        ));
        for other in [
            revise(op, 14, "Set this to 29 instead."),
            revise(DmlOperationKind::Insert, 13, "Set this to 29 instead."),
            BranchTaskKind::CommitDml {
                op,
                approval: WriteApprovalPolicy::Approve,
            },
            BranchTaskKind::CommitDml {
                op,
                approval: WriteApprovalPolicy::Veto,
            },
            BranchTaskKind::ReadSelect(ReadSelectShape::Point),
        ] {
            assert!(!same_twin_task(&human, &other));
            assert!(same_twin_task(&other, &other));
        }
    }
}
