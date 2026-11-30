//! Canonical procedural work-unit partitioning (`ProceduralHarvestWorkUnit`) and multi-worker
//! `--jobs <N>` parallel execution + deterministic shard rebasing over [`crate::worker_pool`].

use super::harvester::OnPolicyOracleHarvester;
use super::procedural::{
    build_procedural_work_units, harvest_single_procedural_node, ProceduralHarvestWorkUnit,
};
use super::{OracleCaptureHarvestConfig, OracleCaptureHarvestReceipt};
use crate::worker_pool::{
    prewarm_workers, run_on_lab_runtime, run_with_prewarmed_workers, worker_slot_trace_jsonl,
};
use anyhow::{anyhow, Context, Result};
use portia_compiler::model_identity::{normalize_model_identifier, WorkerLaunchOptions};
use portia_core::{CartridgeRequestSpec, EpistemicRuleTag, Mode, WireBankKey};
use portia_runtime::{
    resolve_and_inspect_worker_cartridge, spawn_configured_worker_with_resolved, CaptureBoundary,
    StdioQwenWorkerClient,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

pub(super) struct HarvesterShard {
    evidence: super::harvester::evidence::DecisionEvidence,
    turn_counter: usize,
    trajectory_counts: BTreeMap<super::CalibrationTrajectoryVariant, usize>,
    aux_pre_rows: Vec<Vec<f64>>,
    aux_res_rows: Vec<Vec<f64>>,
    pre_rows: Vec<Vec<f64>>,
    res_rows: Vec<Vec<f64>>,
    row_trajectory_ids: Vec<u32>,
    row_trajectory_variants: Vec<super::CalibrationTrajectoryVariant>,
    groups: BTreeMap<EpistemicRuleTag, Vec<usize>>,
    plan_positive_rows: BTreeMap<Mode, Vec<(usize, Option<u32>)>>,
    plan_scope_rows: BTreeMap<Mode, BTreeSet<usize>>,
    plan_probe_post_catalog_pos: Vec<usize>,
    plan_probe_post_catalog_neg: Vec<usize>,
    payload_groups: BTreeMap<(Mode, CaptureBoundary, u32), Vec<(usize, u32)>>,
    payload_scope_rows: BTreeMap<Mode, BTreeSet<usize>>,
    row_banks: Vec<WireBankKey>,
    row_token_ids: Vec<u32>,
    empty_result_pos2_indices: Vec<usize>,
    nonempty_result_pos2_indices: Vec<usize>,
    router_background_rows: Vec<usize>,
}

pub(super) fn execute_work_unit_into_shard(
    worker: &mut StdioQwenWorkerClient,
    unit: &ProceduralHarvestWorkUnit,
    aux_layer: Option<usize>,
    resolved_layer: usize,
    expected_hidden_dim: usize,
    max_plan_tokens: usize,
) -> Result<HarvesterShard> {
    let mut harvester = OnPolicyOracleHarvester::new_with_aux_layer(
        worker,
        aux_layer,
        resolved_layer,
        expected_hidden_dim,
        max_plan_tokens,
    );
    harvester.reset_world_prefix_cache()?;
    for &node_id in &unit.node_ids {
        harvest_single_procedural_node(&mut harvester, &unit.tree, node_id)?;
    }
    harvester.reset_world_prefix_cache()?;
    Ok(HarvesterShard {
        evidence: harvester.evidence,
        turn_counter: harvester.turn_counter,
        trajectory_counts: harvester.trajectory_counts,
        aux_pre_rows: harvester.aux_pre_rows,
        aux_res_rows: harvester.aux_res_rows,
        pre_rows: harvester.pre_rows,
        res_rows: harvester.res_rows,
        row_trajectory_ids: harvester.row_trajectory_ids,
        row_trajectory_variants: harvester.row_trajectory_variants,
        groups: harvester.groups,
        plan_positive_rows: harvester.plan_positive_rows,
        plan_scope_rows: harvester.plan_scope_rows,
        plan_probe_post_catalog_pos: harvester.plan_probe_post_catalog_pos,
        plan_probe_post_catalog_neg: harvester.plan_probe_post_catalog_neg,
        payload_groups: harvester.payload_groups,
        payload_scope_rows: harvester.payload_scope_rows,
        row_banks: harvester.row_banks,
        row_token_ids: harvester.row_token_ids,
        empty_result_pos2_indices: harvester.empty_result_pos2_indices,
        nonempty_result_pos2_indices: harvester.nonempty_result_pos2_indices,
        router_background_rows: harvester.router_background_rows,
    })
}

pub(super) fn merge_shards_in_canonical_order(
    target: &mut OnPolicyOracleHarvester<'_>,
    shards: Vec<HarvesterShard>,
) {
    for shard in shards {
        let base = target.pre_rows.len();
        target.evidence.append(shard.evidence, base);
        target.turn_counter += shard.turn_counter;
        for (variant, count) in shard.trajectory_counts {
            *target.trajectory_counts.entry(variant).or_default() += count;
        }
        target.aux_pre_rows.extend(shard.aux_pre_rows);
        target.aux_res_rows.extend(shard.aux_res_rows);
        target.pre_rows.extend(shard.pre_rows);
        target.res_rows.extend(shard.res_rows);
        target.row_trajectory_ids.extend(shard.row_trajectory_ids);
        target
            .row_trajectory_variants
            .extend(shard.row_trajectory_variants);
        target.row_banks.extend(shard.row_banks);
        target.row_token_ids.extend(shard.row_token_ids);
        target
            .empty_result_pos2_indices
            .extend(shard.empty_result_pos2_indices.into_iter().map(|i| base + i));
        target.nonempty_result_pos2_indices.extend(
            shard
                .nonempty_result_pos2_indices
                .into_iter()
                .map(|i| base + i),
        );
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
        target.plan_probe_post_catalog_pos.extend(
            shard
                .plan_probe_post_catalog_pos
                .into_iter()
                .map(|i| base + i),
        );
        target.plan_probe_post_catalog_neg.extend(
            shard
                .plan_probe_post_catalog_neg
                .into_iter()
                .map(|i| base + i),
        );
        for (key, rows) in shard.payload_groups {
            target
                .payload_groups
                .entry(key)
                .or_default()
                .extend(rows.into_iter().map(|(i, c)| (base + i, c)));
        }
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
    let effective_episodes = config
        .load_bank_trees
        .as_deref().map(super::calibration_world_count).transpose()?.unwrap_or(config.episodes);
    if effective_episodes == 0 || effective_episodes > super::MAX_ORACLE_TRAIN_EPISODES {
        anyhow::bail!(
            "--oracle-capture-out requires --episodes in 1..={} (got {})",
            super::MAX_ORACLE_TRAIN_EPISODES,
            effective_episodes
        );
    }
    let (units, train_episodes_harvested, branch_nodes_harvested) = build_procedural_work_units(
        config.channel,
        config.scale_band,
        config.episodes,
        config.seed,
        config.load_bank_trees.as_deref(),
        config.rewriter.as_ref(),
        config.luna_concurrency,
        config.blind_schema,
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
        units.iter().cloned().enumerate().collect();

    let (setup, ordered_shards, mut replay_worker) = run_on_lab_runtime(async move {
        let workers = prewarm_workers(worker_count, spawn_worker_slot)
            .await
            .context("parallel oracle capture worker pre-warm failed")?;
        let anchor_ref = &workers
            .first()
            .ok_or_else(|| anyhow!("parallel oracle capture pre-warmed zero workers"))?
            .1;
        let setup = super::prepare_harvest_geometry(anchor_ref, &cfg_snapshot)?;
        let (aux_l, layer, hidden_dim, max_plan) = (
            setup.aux_layer,
            setup.resolved_layer,
            setup.expected_hidden_dim,
            cfg_snapshot.max_plan_tokens,
        );

        let (shards, mut returned) =
            run_with_prewarmed_workers(workers, indexed_units, move |worker, _slot, (idx, unit)| {
                execute_work_unit_into_shard(worker, &unit, aux_l, layer, hidden_dim, max_plan)
                    .with_context(|| format!("parallel oracle capture unit {idx} failed"))
            })
            .await?;

        // A requested joint replay uses one original worker. Release every other slot.
        let replay_worker = cfg_snapshot.shrink_failures.then(|| returned.pop()).flatten().map(|(_, worker)| worker);
        drop(returned);
        Ok((setup, shards, replay_worker))
    })?;

    let mut combined = OnPolicyOracleHarvester::new_merge_sink(
        setup.aux_layer,
        setup.resolved_layer,
        setup.expected_hidden_dim,
        config.max_plan_tokens,
    )
    .with_wire_style(setup.wire_style);
    combined.worker = replay_worker.as_mut();
    merge_shards_in_canonical_order(&mut combined, ordered_shards);
    super::finalize_oracle_capture_harvest(
        combined,
        &setup,
        config,
        &units,
        train_episodes_harvested,
        branch_nodes_harvested,
        output_path,
    )
}

pub fn run_oracle_capture_harvest_configured(
    model: &str,
    cartridge: &CartridgeRequestSpec,
    worker_cmd: Option<&str>,
    launch_options: &WorkerLaunchOptions,
    config: &OracleCaptureHarvestConfig,
    output_path: &Path,
) -> Result<OracleCaptureHarvestReceipt> {
    let normalized_model = normalize_model_identifier(model);
    let resolved = Arc::new(resolve_and_inspect_worker_cartridge(
        &normalized_model,
        cartridge,
        launch_options,
    )?);
    let report_cart_path = resolved.report_cartridge_path();
    let report_cart_sha = resolved.expected_sha256.clone();
    let model_owned = normalized_model;
    let worker_cmd_owned = worker_cmd.map(ToOwned::to_owned);
    let launch_opts = launch_options.clone();
    let resolved_for_spawn = Arc::clone(&resolved);

    let mut receipt = run_oracle_capture_harvest_with_factory(config, output_path, move |slot, jobs| {
        let slot_opts = WorkerLaunchOptions {
            model_family: launch_opts.model_family.clone(),
            allow_cartridge_model_mismatch: launch_opts.allow_cartridge_model_mismatch,
            trace_jsonl: worker_slot_trace_jsonl(launch_opts.trace_jsonl.as_deref(), slot, jobs),
        };
        Ok(spawn_configured_worker_with_resolved(
            &model_owned,
            &resolved_for_spawn,
            worker_cmd_owned.as_deref(),
            &resolved_for_spawn.display_label,
            false,
            &slot_opts,
        )?)
    })?;
    receipt.cartridge_path = report_cart_path;
    receipt.cartridge_sha256 = report_cart_sha;
    Ok(receipt)
}
