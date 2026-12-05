//! Stable reference batches. A lane owns a root lineage (or a shared-prefix isobar sibling group)
//! and its native prefix cache. The order and width of the cohorts are part of the measured reference source.

use super::super::procedural::partition_isobar_unit_groups;
use super::super::{checkpoint::Checkpoints, HarvestGeometrySetup, OracleCaptureHarvestConfig};
use super::{
    execute_work_unit_into_shard, merge_shards_in_canonical_order, HarvesterShard,
    OnPolicyOracleHarvester, ProceduralHarvestWorkUnit,
};
use crate::worker_pool::worker_slot_trace_jsonl;
use anyhow::{ensure, Context, Result};
use portia_nursery::procedural_sql::StepHarvestRole;
use portia_runtime::{FrontierStdioWorker, SharedStdioWorkerHandle};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(in crate::nursery_cmd::oracle_capture) struct ReferenceLane {
    trees: Vec<usize>,
    nodes: Vec<Vec<usize>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(in crate::nursery_cmd::oracle_capture) enum ReferenceAcquisition {
    Scalar,
    FrontierBatch {
        effective_max_batch_size: usize,
        cohorts: Vec<Vec<ReferenceLane>>,
    },
}

impl ReferenceAcquisition {
    pub(super) fn frontier(
        units: &[ProceduralHarvestWorkUnit],
        live_lanes: usize,
        effective_max_batch_size: usize,
    ) -> Result<Self> {
        let width = live_lanes.min(effective_max_batch_size);
        ensure!(width > 0, "frontier capture cohort width must be positive");
        let mut lanes = Vec::new();
        for group in partition_isobar_unit_groups(units) {
            if let [tree] = group.as_slice() {
                let unit = &units[*tree];
                let mut roots = BTreeMap::<usize, Vec<usize>>::new();
                for &node in &unit.node_ids {
                    let lineage = unit.tree.lineage_to(node)?;
                    let root = lineage
                        .first()
                        .context("capture node has no root")?
                        .node_id();
                    roots.entry(root).or_default().push(node);
                }
                lanes.extend(roots.into_values().map(|nodes| ReferenceLane {
                    trees: vec![*tree],
                    nodes: vec![nodes],
                }));
            } else {
                let nodes = group
                    .iter()
                    .map(|&tree| units[tree].node_ids.clone())
                    .collect();
                lanes.push(ReferenceLane {
                    trees: group,
                    nodes,
                });
            }
        }
        Ok(Self::FrontierBatch {
            effective_max_batch_size,
            cohorts: lanes.chunks(width).map(<[_]>::to_vec).collect(),
        })
    }
}

enum LaneShard {
    Tree(usize, Box<HarvesterShard>),
    TreeGroup(Vec<(usize, HarvesterShard)>),
    Rooms(usize, Vec<(usize, HarvesterShard)>),
}

fn capture_lane(
    setup: &HarvestGeometrySetup,
    worker: &mut SharedStdioWorkerHandle,
    units: &[ProceduralHarvestWorkUnit],
    lane: &ReferenceLane,
    decode: (usize, Option<usize>),
) -> Result<(Option<usize>, LaneShard)> {
    let (max_plan_tokens, max_thinking_tokens) = decode;
    if let ([tree], [lane_nodes]) = (lane.trees.as_slice(), lane.nodes.as_slice()) {
        let unit = &units[*tree];
        if lane_nodes == &unit.node_ids {
            return execute_work_unit_into_shard(
                setup,
                worker,
                unit,
                max_plan_tokens,
                max_thinking_tokens,
            )
            .map(|shard| (None, LaneShard::Tree(*tree, Box::new(shard))))
            .map_err(|e| {
                anyhow::Error::from(e).context(format!(
                    "frontier single-tree capture failed on tree {tree}"
                ))
            });
        }

        let mut harvester = OnPolicyOracleHarvester::new_with_aux_layer(
            &setup.tokenizer.harness,
            worker,
            setup.aux_layer,
            setup.resolved_layer,
            setup.expected_hidden_dim,
            max_plan_tokens,
        )?
        .with_wire_style(setup.wire_style)
        .with_max_thinking_tokens(max_thinking_tokens);
        harvester.reset_world_prefix_cache()?;
        let mut shards = Vec::with_capacity(lane_nodes.len());
        let mut turn = 0;
        for (node, count) in unit.node_ids.iter().map(|&node| {
            let count = unit.tree.nodes[node]
                .reference_steps
                .iter()
                .filter(|step| matches!(step.harvest_role, StepHarvestRole::Harvest(_)))
                .count();
            (node, count)
        }) {
            if lane_nodes.binary_search(&node).is_ok() {
                harvester.turn_counter = turn;
                super::harvest_single_procedural_node(&mut harvester, &unit.tree, node)?;
                harvester.turn_counter -= turn;
                shards.push((node, HarvesterShard::take_from(&mut harvester)));
            }
            turn += count;
        }
        harvester.reset_world_prefix_cache()?;
        return Ok((None, LaneShard::Rooms(*tree, shards)));
    }

    let mut harvester = OnPolicyOracleHarvester::new_with_aux_layer(
        &setup.tokenizer.harness,
        worker,
        setup.aux_layer,
        setup.resolved_layer,
        setup.expected_hidden_dim,
        max_plan_tokens,
    )?
    .with_wire_style(setup.wire_style)
    .with_max_thinking_tokens(max_thinking_tokens);
    harvester.reset_world_prefix_cache()?;
    let mut group_out = Vec::with_capacity(lane.trees.len());
    let mut failed_tree = None;
    let run_res = (|| -> Result<()> {
        for (&tree, tree_nodes) in lane.trees.iter().zip(&lane.nodes) {
            failed_tree = Some(tree);
            harvester.begin_isobar_sibling_tree();
            let unit = &units[tree];
            ensure!(
                tree_nodes == &unit.node_ids,
                "isobar frontier lane must cover complete sibling tree {tree}"
            );
            for &node_id in tree_nodes {
                super::harvest_single_procedural_node(&mut harvester, &unit.tree, node_id)?;
            }
            group_out.push((tree, HarvesterShard::take_from(&mut harvester)));
        }
        Ok(())
    })();
    let reset_res = harvester.reset_world_prefix_cache();
    if let Err(err) = run_res {
        let _ = reset_res;
        return Err(err);
    }
    reset_res?;
    Ok((failed_tree, LaneShard::TreeGroup(group_out)))
}

struct CohortInputs<'a> {
    frontier: &'a FrontierStdioWorker,
    checkpoints: &'a Checkpoints,
    setup: &'a Arc<HarvestGeometrySetup>,
    units: &'a [ProceduralHarvestWorkUnit],
    trace: Option<&'a Path>,
    jobs: usize,
    decode: (usize, Option<usize>),
}

impl CohortInputs<'_> {
    async fn run(&self, cohort: &[ReferenceLane]) -> Result<Vec<LaneShard>> {
        let jobs: Vec<_> = (0..cohort.len()).collect();
        let handles = self.frontier.qwen_cohort(&jobs)?;
        let shared_units: Arc<[ProceduralHarvestWorkUnit]> = self.units.into();
        for (job, worker) in handles.iter().enumerate() {
            if let Some(path) = worker_slot_trace_jsonl(self.trace, job, self.jobs) {
                worker.set_trace_jsonl(&path)?;
            }
        }
        let mut pending = Vec::with_capacity(cohort.len());
        for (lane, mut worker) in cohort.iter().cloned().zip(handles) {
            let setup = Arc::clone(self.setup);
            let units = Arc::clone(&shared_units);
            let decode = self.decode;
            pending.push(tokio::task::spawn_blocking(move || {
                capture_lane(&setup, &mut worker, &units, &lane, decode)
            }));
        }
        let mut shards = Vec::with_capacity(cohort.len());
        let mut first_error = None;
        for (slot, (task, lane)) in pending.into_iter().zip(cohort).enumerate() {
            match task
                .await
                .context("oracle capture frontier lane panicked")
                .and_then(|r| r)
            {
                Ok((_, shard)) => shards.push(shard),
                Err(error) => {
                    let err_tree = lane.trees[0];
                    let logged = self.checkpoints.record_rejected_thinking(
                        err_tree,
                        slot,
                        &self.units[err_tree],
                        &error,
                    );
                    if first_error.is_none() {
                        first_error = Some(
                            match logged {
                                Ok(()) => error,
                                Err(write_error) => error.context(format!(
                                    "persisting rejected thinking observation: {write_error:#}"
                                )),
                            }
                            .context(format!(
                                "oracle capture frontier trees {:?} lane {:?}",
                                lane.trees,
                                lane.nodes.first().and_then(|n| n.first())
                            )),
                        );
                    }
                }
            }
        }
        first_error.map_or(Ok(shards), Err)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn acquire(
    frontier: &FrontierStdioWorker,
    schedule: &ReferenceAcquisition,
    checkpoints: &Checkpoints,
    setup: &Arc<HarvestGeometrySetup>,
    units: &[ProceduralHarvestWorkUnit],
    cfg: &OracleCaptureHarvestConfig,
    trace: Option<&Path>,
    jobs: usize,
) -> Result<Vec<HarvesterShard>> {
    let ReferenceAcquisition::FrontierBatch { cohorts, .. } = schedule else {
        anyhow::bail!("frontier capture requires a fixed cohort schedule");
    };
    let mut ordered = (0..units.len())
        .map(|index| checkpoints.recover(index))
        .collect::<Result<Vec<_>>>()?;
    let mut outstanding = vec![0usize; units.len()];
    for lane in cohorts.iter().flatten() {
        for &tree in &lane.trees {
            outstanding[tree] += 1;
        }
    }
    let mut partial: Vec<_> = units.iter().map(|_| Vec::new()).collect();
    let mut companions = BTreeSet::<usize>::new();
    let inputs = CohortInputs {
        frontier,
        checkpoints,
        setup,
        units,
        trace,
        jobs,
        decode: (cfg.max_plan_tokens, cfg.max_thinking_tokens),
    };
    for cohort in cohorts {
        if cohort
            .iter()
            .flat_map(|lane| &lane.trees)
            .all(|&tree| ordered[tree].is_some())
        {
            continue;
        }
        let sealed: BTreeSet<_> = cohort
            .iter()
            .flat_map(|lane| &lane.trees)
            .copied()
            .filter(|&tree| ordered[tree].is_some())
            .collect();
        companions.extend(&sealed);
        let shards = inputs.run(cohort).await?;
        for shard in shards {
            match shard {
                LaneShard::Tree(index, shard) => {
                    if sealed.contains(&index) {
                        continue;
                    }
                    outstanding[index] -= 1;
                    ordered[index] = Some(checkpoints.run(index, 0, &units[index], || Ok(*shard))?);
                }
                LaneShard::TreeGroup(items) => {
                    for (index, shard) in items {
                        if sealed.contains(&index) {
                            continue;
                        }
                        outstanding[index] -= 1;
                        ordered[index] =
                            Some(checkpoints.run(index, 0, &units[index], || Ok(shard))?);
                    }
                }
                LaneShard::Rooms(index, rooms) => {
                    if sealed.contains(&index) {
                        continue;
                    }
                    partial[index].extend(rooms);
                    outstanding[index] -= 1;
                    if outstanding[index] != 0 {
                        continue;
                    }
                    let mut rooms = std::mem::take(&mut partial[index]);
                    rooms.sort_unstable_by_key(|(node, _)| *node);
                    let unit = &units[index];
                    ensure!(
                        rooms.iter().map(|(node, _)| node).eq(&unit.node_ids),
                        "frontier capture room inventory changed for tree {index}"
                    );
                    let mut tree = OnPolicyOracleHarvester::new_merge_sink(
                        &setup.tokenizer.harness,
                        setup.aux_layer,
                        setup.resolved_layer,
                        setup.expected_hidden_dim,
                        cfg.max_plan_tokens,
                    )?;
                    merge_shards_in_canonical_order(
                        &mut tree,
                        rooms.into_iter().map(|(_, shard)| shard).collect(),
                        true,
                    )?;
                    let merged = HarvesterShard::take_from(&mut tree);
                    ordered[index] = Some(checkpoints.run(index, 0, &units[index], || Ok(merged))?);
                }
            }
        }
    }
    if !companions.is_empty() {
        eprintln!(
            "[oracle-capture] replayed {} sealed companion trees to preserve reference cohort shape",
            companions.len()
        );
    }
    checkpoints.record_companion_replay_count(companions.len());
    ordered
        .into_iter()
        .enumerate()
        .map(|(index, shard)| shard.with_context(|| format!("missing frontier reference tree {index}")))
        .collect()
}
