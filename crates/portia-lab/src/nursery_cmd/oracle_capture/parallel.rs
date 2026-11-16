//! Canonical procedural work-unit partitioning (`ProceduralHarvestWorkUnit`) and multi-worker
//! `--jobs <N>` parallel execution + deterministic shard rebasing over [`crate::worker_pool`].

use super::harvester::OnPolicyOracleHarvester;
use super::procedural::{
    build_procedural_work_units, harvest_single_procedural_node, ProceduralHarvestWorkUnit,
};
use super::{OracleCaptureHarvestConfig, OracleCaptureHarvestReceipt, OracleRule};
use crate::worker_pool::{
    prewarm_workers, run_on_lab_runtime, run_with_prewarmed_workers, worker_slot_trace_jsonl,
};
use anyhow::{anyhow, Context, Result};
use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_core::{Mode, WireBankKey};
use portia_runtime::{
    resolve_default_cartridge_label_for_model, spawn_configured_worker, CaptureBoundary,
    StdioQwenWorkerClient,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub(super) struct HarvesterShard {
    turn_counter: usize,
    pre_rows: Vec<Vec<f64>>,
    res_rows: Vec<Vec<f64>>,
    groups: BTreeMap<OracleRule, Vec<usize>>,
    plan_positive_rows: BTreeMap<Mode, Vec<(usize, u32)>>,
    plan_scope_rows: BTreeMap<Mode, BTreeSet<usize>>,
    payload_groups: BTreeMap<(Mode, CaptureBoundary, u32), Vec<(usize, u32)>>,
    read_after_select_rows: Vec<(usize, u32, u32)>,
    payload_scope_rows: BTreeMap<Mode, BTreeSet<usize>>,
    row_banks: Vec<WireBankKey>,
    router_background_rows: Vec<usize>,
}

pub(super) fn execute_work_unit_into_shard(
    worker: &mut StdioQwenWorkerClient,
    unit: &ProceduralHarvestWorkUnit,
    resolved_layer: usize,
    expected_hidden_dim: usize,
    max_plan_tokens: usize,
) -> Result<HarvesterShard> {
    let mut harvester = OnPolicyOracleHarvester::new(
        worker,
        resolved_layer,
        expected_hidden_dim,
        max_plan_tokens,
    );
    for &node_id in &unit.node_ids {
        harvest_single_procedural_node(&mut harvester, &unit.tree, node_id)?;
    }
    Ok(HarvesterShard {
        turn_counter: harvester.turn_counter,
        pre_rows: harvester.pre_rows,
        res_rows: harvester.res_rows,
        groups: harvester.groups,
        plan_positive_rows: harvester.plan_positive_rows,
        plan_scope_rows: harvester.plan_scope_rows,
        payload_groups: harvester.payload_groups,
        read_after_select_rows: harvester.read_after_select_rows,
        payload_scope_rows: harvester.payload_scope_rows,
        row_banks: harvester.row_banks,
        router_background_rows: harvester.router_background_rows,
    })
}

pub(super) fn merge_shards_in_canonical_order(
    target: &mut OnPolicyOracleHarvester<'_>,
    shards: Vec<HarvesterShard>,
) {
    for shard in shards {
        let base = target.pre_rows.len();
        target.turn_counter += shard.turn_counter;
        target.pre_rows.extend(shard.pre_rows);
        target.res_rows.extend(shard.res_rows);
        target.row_banks.extend(shard.row_banks);
        for (rule, idxs) in shard.groups {
            target
                .groups
                .entry(rule)
                .or_default()
                .extend(idxs.into_iter().map(|i| base + i));
        }
        for (mode, rows) in shard.plan_positive_rows {
            target
                .plan_positive_rows
                .entry(mode)
                .or_default()
                .extend(rows.into_iter().map(|(i, c)| (base + i, c)));
        }
        for (mode, set) in shard.plan_scope_rows {
            target
                .plan_scope_rows
                .entry(mode)
                .or_default()
                .extend(set.into_iter().map(|i| base + i));
        }
        for (key, rows) in shard.payload_groups {
            target
                .payload_groups
                .entry(key)
                .or_default()
                .extend(rows.into_iter().map(|(i, c)| (base + i, c)));
        }
        target.read_after_select_rows.extend(
            shard
                .read_after_select_rows
                .into_iter()
                .map(|(i, t, c)| (base + i, t, c)),
        );
        for (mode, set) in shard.payload_scope_rows {
            target
                .payload_scope_rows
                .entry(mode)
                .or_default()
                .extend(set.into_iter().map(|i| base + i));
        }
        target
            .router_background_rows
            .extend(shard.router_background_rows.into_iter().map(|i| base + i));
    }
}

pub fn run_oracle_capture_harvest_with_factory<F>(
    config: &OracleCaptureHarvestConfig,
    output_path: &Path,
    spawn_worker_slot: F,
) -> Result<OracleCaptureHarvestReceipt>
where
    F: Fn(usize, usize) -> Result<StdioQwenWorkerClient> + Send + Sync + 'static,
{
    if config.episodes == 0 || config.episodes > super::MAX_ORACLE_TRAIN_EPISODES {
        anyhow::bail!(
            "--oracle-capture-out requires --episodes in 1..={} (got {})",
            super::MAX_ORACLE_TRAIN_EPISODES,
            config.episodes
        );
    }
    let (units, train_episodes_harvested, branch_nodes_harvested) = build_procedural_work_units(
        config.scale_band,
        config.episodes,
        config.seed,
        config.rewriter.as_ref(),
        config.luna_concurrency,
    )?;
    let worker_count = config.jobs.max(1).min(units.len().max(1));
    if worker_count <= 1 {
        let mut worker = spawn_worker_slot(0, 1)?;
        let setup = super::prepare_harvest_geometry(&worker, config)?;
        return super::run_oracle_capture_harvest_with_units(
            &mut worker,
            &setup,
            config,
            &units,
            train_episodes_harvested,
            branch_nodes_harvested,
            output_path,
        );
    }

    let cfg_snapshot = config.clone();
    let indexed_units: Vec<(usize, ProceduralHarvestWorkUnit)> =
        units.into_iter().enumerate().collect();

    let (setup, ordered_shards, mut combine_worker) = run_on_lab_runtime(async move {
        let workers = prewarm_workers(worker_count, spawn_worker_slot)
            .await
            .context("parallel oracle capture worker pre-warm failed")?;
        let anchor_ref = &workers
            .first()
            .ok_or_else(|| anyhow!("parallel oracle capture pre-warmed zero workers"))?
            .1;
        let setup = super::prepare_harvest_geometry(anchor_ref, &cfg_snapshot)?;
        let (layer, hidden_dim, max_plan) = (
            setup.resolved_layer,
            setup.expected_hidden_dim,
            cfg_snapshot.max_plan_tokens,
        );

        let (shards, mut returned) =
            run_with_prewarmed_workers(workers, indexed_units, move |worker, _slot, (idx, unit)| {
                execute_work_unit_into_shard(worker, &unit, layer, hidden_dim, max_plan)
                    .with_context(|| format!("parallel oracle capture unit {idx} failed"))
            })
            .await?;

        let (_, anchor_worker) = returned
            .drain(..1)
            .next()
            .ok_or_else(|| anyhow!("parallel oracle capture worker pool returned empty"))?;
        Ok((setup, shards, anchor_worker))
    })?;

    let mut combined = OnPolicyOracleHarvester::new(
        &mut combine_worker,
        setup.resolved_layer,
        setup.expected_hidden_dim,
        config.max_plan_tokens,
    );
    merge_shards_in_canonical_order(&mut combined, ordered_shards);
    super::finalize_oracle_capture_harvest(
        combined,
        &setup,
        config,
        train_episodes_harvested,
        branch_nodes_harvested,
        output_path,
    )
}

pub fn run_oracle_capture_harvest_configured(
    model: &str,
    cartridge: Option<&Path>,
    worker_cmd: Option<&str>,
    launch_options: &WorkerLaunchOptions,
    config: &OracleCaptureHarvestConfig,
    output_path: &Path,
) -> Result<OracleCaptureHarvestReceipt> {
    let effective_cartridge = cartridge
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("none"));
    let cart_label =
        resolve_default_cartridge_label_for_model(model, Some(effective_cartridge.as_path()));
    let model_owned = model.to_string();
    let worker_cmd_owned = worker_cmd.map(ToOwned::to_owned);
    let launch_opts = launch_options.clone();

    run_oracle_capture_harvest_with_factory(config, output_path, move |slot, jobs| {
        let slot_opts = WorkerLaunchOptions {
            model_family: launch_opts.model_family.clone(),
            allow_cartridge_model_mismatch: launch_opts.allow_cartridge_model_mismatch,
            trace_jsonl: worker_slot_trace_jsonl(launch_opts.trace_jsonl.as_deref(), slot, jobs),
        };
        spawn_configured_worker(
            &model_owned,
            Some(effective_cartridge.as_path()),
            worker_cmd_owned.as_deref(),
            &cart_label,
            false,
            &slot_opts,
        )
    })
}
