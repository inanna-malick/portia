//! Stable reference batches. A lane owns a root lineage and its native prefix cache.
//! The order and width of the cohorts are part of the measured reference source.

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
    tree: usize,
    nodes: Vec<usize>,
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
        for (tree, unit) in units.iter().enumerate() {
            let mut roots = BTreeMap::<usize, Vec<usize>>::new();
            for &node in &unit.node_ids {
                let lineage = unit.tree.lineage_to(node)?;
                let root = lineage
                    .first()
                    .context("capture node has no root")?
                    .node_id();
                roots.entry(root).or_default().push(node);
            }
            lanes.extend(
                roots
                    .into_values()
                    .map(|nodes| ReferenceLane { tree, nodes }),
            );
        }
        Ok(Self::FrontierBatch {
            effective_max_batch_size,
            cohorts: lanes.chunks(width).map(<[_]>::to_vec).collect(),
        })
    }
}

enum LaneShard {
    Tree(Box<HarvesterShard>),
    Rooms(Vec<(usize, HarvesterShard)>),
}

fn capture_lane(
    setup: &HarvestGeometrySetup,
    worker: &mut SharedStdioWorkerHandle,
    unit: &ProceduralHarvestWorkUnit,
    lane: &ReferenceLane,
    decode: (usize, Option<usize>),
) -> Result<LaneShard> {
    let (max_plan_tokens, max_thinking_tokens) = decode;
    if lane.nodes == unit.node_ids {
        return execute_work_unit_into_shard(
            setup,
            worker,
            unit,
            max_plan_tokens,
            max_thinking_tokens,
        )
        .map(|shard| LaneShard::Tree(Box::new(shard)));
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
    let mut shards = Vec::with_capacity(lane.nodes.len());
    let mut turn = 0;
    for (node, count) in unit.node_ids.iter().map(|&node| {
        let count = unit.tree.nodes[node]
            .reference_steps
            .iter()
            .filter(|step| matches!(step.harvest_role, StepHarvestRole::Harvest(_)))
            .count();
        (node, count)
    }) {
        if lane.nodes.binary_search(&node).is_ok() {
            harvester.turn_counter = turn;
            super::harvest_single_procedural_node(&mut harvester, &unit.tree, node)?;
            harvester.turn_counter -= turn;
            shards.push((node, HarvesterShard::take_from(&mut harvester)));
        }
        turn += count;
    }
    harvester.reset_world_prefix_cache()?;
    Ok(LaneShard::Rooms(shards))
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
        // Prepare traces before dispatch. Once a lane starts, every peer must either
        // submit operations or drop its permit to advance the deterministic rounds.
        for (job, worker) in handles.iter().enumerate() {
            if let Some(path) = worker_slot_trace_jsonl(self.trace, job, self.jobs) {
                worker.set_trace_jsonl(&path)?;
            }
        }
        let mut pending = Vec::with_capacity(cohort.len());
        for (lane, mut worker) in cohort.iter().cloned().zip(handles) {
            let setup = Arc::clone(self.setup);
            let unit = self.units[lane.tree].clone();
            let decode = self.decode;
            pending.push(tokio::task::spawn_blocking(move || {
                capture_lane(&setup, &mut worker, &unit, &lane, decode)
            }));
        }
        // Await every lane even if a peer fails. Dropping its handle releases its
        // permit immediately, while the others can still finish and close their slots.
        let mut shards = Vec::with_capacity(cohort.len());
        let mut first_error = None;
        for (slot, (task, lane)) in pending.into_iter().zip(cohort).enumerate() {
            match task
                .await
                .context("oracle capture frontier lane panicked")
                .and_then(|r| r)
            {
                Ok(shard) => shards.push(shard),
                Err(error) => {
                    let logged = self.checkpoints.record_rejected_thinking(
                        lane.tree,
                        slot,
                        &self.units[lane.tree],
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
                                "oracle capture frontier tree {} lane {}",
                                lane.tree, lane.nodes[0]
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
    let mut outstanding = vec![0; units.len()];
    for lane in cohorts.iter().flatten() {
        outstanding[lane.tree] += 1;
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
        if cohort.iter().all(|lane| ordered[lane.tree].is_some()) {
            continue;
        }
        // Keep the original lane set (and order) for a partial recovery. Batch
        // shapes can affect BF16 bytes, so sealed peers cannot simply be omitted.
        let sealed: BTreeSet<_> = cohort
            .iter()
            .filter(|lane| ordered[lane.tree].is_some())
            .map(|lane| lane.tree)
            .collect();
        companions.extend(&sealed);
        let shards = inputs.run(cohort).await?;
        for (lane, shard) in cohort.iter().zip(shards) {
            let index = lane.tree;
            if sealed.contains(&index) {
                continue;
            }
            outstanding[index] -= 1;
            let shard = match shard {
                LaneShard::Tree(shard) => *shard,
                LaneShard::Rooms(rooms) => {
                    partial[index].extend(rooms);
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
                    HarvesterShard::take_from(&mut tree)
                }
            };
            ordered[index] = Some(checkpoints.run(index, 0, &units[index], || Ok(shard))?);
        }
    }
    if !companions.is_empty() {
        eprintln!("[oracle-capture] replayed {} sealed companion trees to preserve reference cohort shape", companions.len());
    }
    checkpoints.record_companion_replay_count(companions.len());
    ordered
        .into_iter()
        .enumerate()
        .map(|(index, shard)| {
            shard.with_context(|| format!("missing frontier reference tree {index}"))
        })
        .collect()
}
