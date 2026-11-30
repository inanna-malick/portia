//! Verify the paired portfolio before rewriting; verify both results before publishing either.

use super::bank_io::{rewrite_trees_into_bank, verify_scenario_bank_sqlite_h0_with_worlds};
use super::{NurseryScenarioBankJson, ScenarioPromptSurface, SharedRewriteTransport};
use anyhow::{ensure, Result};
use portia_nursery::{
    BranchTaskKind, InteractionChannel, ScenarioBranchTree, WriteApprovalPolicy,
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

/// Compare every authored causal property except the public clarification spellings
/// replaced by the language/channel overlay. Witness rows, SQL and required replies
/// to be grounded remain part of equality.
fn same_twin_scenario(left: &Option<portia_nursery::procedural_sql::CausalTurn>, right: &Option<portia_nursery::procedural_sql::CausalTurn>) -> bool {
    fn semantic(mut turn: portia_nursery::procedural_sql::CausalTurn) -> portia_nursery::procedural_sql::CausalTurn {
        if let Some(grounding) = turn.ask_grounding.as_mut() {
            grounding.accepted_questions.clear();
            grounding.otherwise_reply = None;
        }
        turn
    }
    left.clone().map(semantic) == right.clone().map(semantic)
}

fn verify_twins(human: &[ScenarioBranchTree], ipc: &[ScenarioBranchTree], channel: InteractionChannel) -> Result<()> {
        ensure!(
            human.len() == ipc.len(),
            "twinned portfolios differ in tree count"
        );
        for (tree, twin) in human.iter().zip(ipc) {
            ensure!(
                tree.channel == InteractionChannel::HumanColleague
                    && twin.channel == channel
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
                        && same_twin_scenario(&node.scenario, &peer.scenario)
                        && same_twin_task(&node.task_kind, &peer.task_kind)
                        && node.difficulty_tier(&tree.world) == peer.difficulty_tier(&twin.world),
                    "mismatched twin in tree {} at node {}",
                    tree.tree_id,
                    node.node_id()
                );
            }
        }
        Ok(())
    }

fn render_bank(mut bank: NurseryScenarioBankJson, surface: Option<ScenarioPromptSurface>, rewriter: Option<&SharedRewriteTransport>, concurrency: usize) -> Result<NurseryScenarioBankJson> {
    if let Some(surface) = surface {
        for tree in &mut bank.trees {
            portia_nursery::procedural_sql::prompts::apply_operational_prompt_overlay(tree, bank.channel, surface.language, surface.flavor)?;
        }
        bank.surface = Some(surface);
        bank.rewriter_model = None;
        bank.canonical_intents_by_tree.clear();
    }
    if rewriter.is_some() && bank.rewriter_model.is_none() {
        let saved_surface = bank.surface;
        bank = rewrite_trees_into_bank(bank.partition, bank.channel, bank.seed, bank.trees, rewriter, concurrency)?;
        bank.surface = saved_surface;
    }
    Ok(bank)
}

/// Materialize every requested arm from one source, validate the entire group,
/// then publish each destination atomically. All arms share the world witness checks.
pub(crate) fn finish_eval_bank(
    bank: NurseryScenarioBankJson, surface: Option<ScenarioPromptSurface>,
    primary: Option<&Path>, ipc: Option<(Vec<ScenarioBranchTree>, &Path)>, surface_twin: Option<&Path>,
    rewriter: Option<&SharedRewriteTransport>, concurrency: usize,
) -> Result<NurseryScenarioBankJson> {
    let mut twins = Vec::new();
    if let Some((trees, path)) = ipc {
        verify_twins(&bank.trees, &trees, InteractionChannel::SubagentIpc)?;
        let peer = rewrite_trees_into_bank(bank.partition, InteractionChannel::SubagentIpc, bank.seed, trees, rewriter, concurrency)?;
        twins.push((peer, path));
    }
    if let Some(path) = surface_twin {
        let peer = render_bank(bank.clone(), surface, rewriter, concurrency)?;
        twins.push((peer, path));
    }
    let bank = render_bank(bank, if surface_twin.is_some() { Some(ScenarioPromptSurface::default()) } else { surface }, rewriter, concurrency)?;
    for (peer, _) in &twins { verify_twins(&bank.trees, &peer.trees, peer.channel)?; }
    if let Some(path) = primary {
        let mut checked = std::collections::BTreeSet::new();
        let documents = std::iter::once((&bank, path)).chain(twins.iter().map(|(b, p)| (b, *p)))
            .map(|(b, p)| { verify_scenario_bank_sqlite_h0_with_worlds(b, &mut checked)?; Ok((b.published_document()?, p)) })
            .collect::<Result<Vec<_>>>()?;
        for (document, path) in documents { crate::write_json_atomic_persist(path, &document)?; }
    }
    Ok(bank)
}

#[cfg(test)]
pub(crate) fn save_twinned_eval_banks(
    (human, ipc): (Vec<ScenarioBranchTree>, Vec<ScenarioBranchTree>),
    seed: u64, rewriter: Option<&SharedRewriteTransport>, concurrency: usize, human_path: &Path, ipc_path: &Path,
) -> Result<NurseryScenarioBankJson> {
    let source = rewrite_trees_into_bank(portia_nursery::WorldPartition::HeldOutEval, InteractionChannel::HumanColleague, seed, human, None, concurrency)?;
    finish_eval_bank(source, None, Some(human_path), Some((ipc, ipc_path)), None, rewriter, concurrency)
}
#[cfg(test)]
mod tests {
    use super::*;
    use portia_nursery::procedural_sql::{DmlOperationKind, ReadSelectShape};

    #[test]
    fn twin_publication_rejects_different_causal_contracts_before_replacing_files() {
        use portia_nursery::procedural_sql::{
            ArcTemplate, BranchTreeConfig, CausalTurn, ResolutionLocus, StoryBeat,
        };
        let mut tree = BranchTreeConfig {
            max_total_nodes: 1,
            ..Default::default()
        }
        .materialize();
        let twin = tree.project_subagent_twin().unwrap();
        tree.nodes[0].scenario = Some(CausalTurn::new(
            ArcTemplate::DispatchWatermark,
            StoryBeat::Opening,
            ResolutionLocus::DbSettled,
        ));
        let dir = tempfile::tempdir().unwrap();
        let human_path = dir.path().join("human.json");
        let ipc_path = dir.path().join("ipc.json");
        for path in [&human_path, &ipc_path] {
            std::fs::write(path, "previous bank").unwrap();
        }
        let err = save_twinned_eval_banks(
            (vec![tree], vec![twin]),
            42,
            None,
            1,
            &human_path,
            &ipc_path,
        )
        .unwrap_err();
        assert!(err.to_string().contains("mismatched twin"));
        for path in [&human_path, &ipc_path] {
            assert_eq!(std::fs::read_to_string(path).unwrap(), "previous bank");
        }
    }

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
