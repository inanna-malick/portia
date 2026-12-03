//! A controlled availability schedule for the same production room executor.
use super::{Fixture, FAMILY};
use crate::nursery_cmd::scenario_tree::{
    node_runner::{execute_single_scenario_node, NodeParentFrontier, ResidentSnapshot},
    RecordedSqlSource, ScenarioNodeReceipt,
};
use crate::worker_pool::run_on_lab_runtime;
use crate::WorkerSharing;
use anyhow::{Context, Result};
use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_nursery::procedural_sql::{NurseryDatabaseSweep, NurseryDialect};
use portia_runtime::{
    spawn_configured_worker, FrontierBatchWidths, FrontierStdioWorker, ThinkingSampling,
};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

pub(super) fn run(
    fixture: &Fixture,
    sampling: ThinkingSampling,
    bank_sha: String,
) -> Result<(Vec<ScenarioNodeReceipt>, FrontierBatchWidths)> {
    let mut physical = spawn_configured_worker(
        FAMILY,
        &fixture.cartridge,
        Some(&fixture.command),
        "deterministic frontier fixture",
        false,
        &WorkerLaunchOptions {
            model_family: None,
            allow_cartridge_model_mismatch: false,
            trace_jsonl: None,
        },
    )?;
    let (source, _) = RecordedSqlSource::acquire(&mut physical, &mut BTreeMap::new())?;
    let source = Arc::new(source);
    let mut cfg = fixture.config(8, WorkerSharing::FrontierBatch, sampling);
    cfg.review_bank_sha256 = Some(bank_sha);
    let cfg = Arc::new(cfg);
    let sweep = Arc::new(NurseryDatabaseSweep::start(NurseryDialect::Sqlite)?);
    let trees: Vec<_> = fixture.bank.trees.iter().cloned().map(Arc::new).collect();
    let physical = Arc::new(Mutex::new(physical));
    let frontier = FrontierStdioWorker::new(Arc::clone(&physical), 8, Some(8))?
        .context("measured Qwen worker did not negotiate frontier batching")?;

    run_on_lab_runtime(async move {
        let mut completed = BTreeMap::<(usize, usize), NodeParentFrontier>::new();
        let mut receipts = Vec::new();
        // A depth wave declares every runnable test lane before any RPC arrives.
        // Waiting for requests/lease completion exercises the same worker dispatch
        // without treating a particular OS arrival interval as an invariant.
        for depth in 0..3 {
            let ready: Vec<_> = trees
                .iter()
                .enumerate()
                .flat_map(|(idx, tree)| {
                    tree.nodes
                        .iter()
                        .filter(move |node| node.depth() == depth)
                        .map(move |node| (idx, node.node_id()))
                })
                .collect();
            let jobs: Vec<_> = (0..ready.len()).collect();
            let handles = frontier.qwen_cohort(&jobs)?;
            let mut pending = Vec::new();
            for (((tree_idx, id), mut worker), slot) in ready.into_iter().zip(handles).zip(jobs) {
                let tree = Arc::clone(&trees[tree_idx]);
                let original = &tree.nodes[id];
                let mut parent = match original.parent_node_id() {
                    Some(parent) => completed
                        .get(&(tree_idx, parent))
                        .context("unreleased fixture parent")?
                        .clone(),
                    None => NodeParentFrontier::root(),
                };
                let sweep = Arc::clone(&sweep);
                let cfg = Arc::clone(&cfg);
                let source = Arc::clone(&source);
                pending.push(tokio::task::spawn_blocking(move || -> Result<_> {
                    if let Some(snapshot) = parent.resident_snapshot.take() {
                        assert!(snapshot.fork(&worker)?);
                        parent
                            .resident_prefix
                            .as_mut()
                            .context("snapshot without resident owner")?
                            .pool_slot = slot;
                    }
                    let mut outcome = execute_single_scenario_node(
                        &tree,
                        &tree.nodes[id],
                        None,
                        &parent,
                        &sweep,
                        &cfg,
                        Some(&mut worker),
                        slot,
                        Some(&source),
                    )?;
                    let receipt = &mut outcome.receipt;
                    assert!(
                        receipt.verdict.is_pass(),
                        "controlled room {tree_idx}:{id}: {:?}",
                        receipt.verdict
                    );
                    if !tree.children_of(Some(id)).is_empty() {
                        outcome.next_frontier.resident_snapshot = Some(Arc::new(
                            ResidentSnapshot::save(&worker, tree_idx, id)?
                                .context("could not retain physical parent")?,
                        ));
                    }
                    receipt.worker_slot = 0;
                    receipt.elapsed_ms = 0;
                    // Dropping this handle relinquishes exactly this lane's round permit.
                    Ok(((tree_idx, id), outcome))
                }));
            }
            for task in pending {
                let (key, outcome) = task.await??;
                completed.insert(key, outcome.next_frontier);
                receipts.push(outcome.receipt);
            }
        }
        receipts.sort_by_key(|room| (room.episode_index, room.node_id));
        Ok((receipts, frontier.actual_max_batch_size_by_operation()))
    })
}
