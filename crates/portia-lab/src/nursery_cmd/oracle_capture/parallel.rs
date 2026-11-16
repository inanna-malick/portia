//! Canonical work-unit partitioning (`OracleWorkUnit`) and multi-worker `--jobs <N>` parallel
//! execution + deterministic shard rebasing over [`crate::worker_pool`].

use super::domains::EXTERNAL_CALIBRATION_DOMAINS;
use super::harvester::OnPolicyOracleHarvester;
use super::trajectories::cold::{
    capture_external_cold_trajectory, capture_external_operator_feedback_trajectory,
    COLD_MUTATING_TASKS, COLD_READONLY_TASKS,
};
use super::trajectories::realworld::capture_domain_realworld_roots;
use super::trajectories::repl::{
    capture_warm_repl_task_boundary_trajectory, capture_wide_probed_schema_trajectory,
    WIDE_CALIBRATION_SHAPES,
};
use super::trajectories::train::{
    build_calibration_train_sql_coordinates, capture_single_train_episode_trajectory,
};
use super::trajectories::warm::capture_external_warm_repl_prompts;
use super::{OracleCaptureHarvestConfig, OracleCaptureHarvestReceipt, OracleRule};
use crate::nursery_cmd::ScenarioCoordinate;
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

#[derive(Clone)]
pub(super) enum OracleWorkUnit {
    ExternalDomain {
        domain_index: usize,
    },
    WideSchema {
        shape_index: usize,
    },
    TrainEpisode {
        episode_index: usize,
        coord: ScenarioCoordinate,
    },
}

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

pub(super) fn build_canonical_work_units(
    domain_count: usize,
    episodes: usize,
) -> (Vec<OracleWorkUnit>, usize) {
    let train_coords = build_calibration_train_sql_coordinates(episodes);
    let train_len = train_coords.len();
    let mut units = Vec::with_capacity(domain_count + WIDE_CALIBRATION_SHAPES.len() + train_len);
    units.extend((0..domain_count).map(|domain_index| OracleWorkUnit::ExternalDomain { domain_index }));
    units.extend(
        (0..WIDE_CALIBRATION_SHAPES.len())
            .map(|shape_index| OracleWorkUnit::WideSchema { shape_index }),
    );
    for (episode_index, coord) in train_coords.into_iter().enumerate() {
        units.push(OracleWorkUnit::TrainEpisode {
            episode_index,
            coord,
        });
    }
    (units, train_len)
}

pub(super) fn execute_work_unit_into_shard(
    worker: &mut StdioQwenWorkerClient,
    unit: &OracleWorkUnit,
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
    match unit {
        OracleWorkUnit::ExternalDomain { domain_index } => {
            let d = &EXTERNAL_CALIBRATION_DOMAINS[*domain_index];
            for task in COLD_READONLY_TASKS {
                capture_external_cold_trajectory(&mut harvester, d, *domain_index, task, true, true)?;
            }
            for task in COLD_MUTATING_TASKS {
                capture_external_cold_trajectory(
                    &mut harvester,
                    d,
                    *domain_index,
                    task,
                    false,
                    true,
                )?;
            }
            for veto in [true, false] {
                capture_external_operator_feedback_trajectory(&mut harvester, d, veto)?;
            }
            capture_warm_repl_task_boundary_trajectory(&mut harvester, d, *domain_index)?;
            capture_external_warm_repl_prompts(&mut harvester, d)?;
            capture_domain_realworld_roots(&mut harvester, d, *domain_index)?;
            eprintln!(
                "[oracle-capture] domain={} shard_states={}",
                d.main_table,
                harvester.pre_rows.len()
            );
        }
        OracleWorkUnit::WideSchema { shape_index } => {
            let (table_count, cols_per_table) = WIDE_CALIBRATION_SHAPES[*shape_index];
            capture_wide_probed_schema_trajectory(&mut harvester, table_count, cols_per_table)?;
            eprintln!(
                "[oracle-capture] wide_tables={table_count} cols={cols_per_table} shard_states={}",
                harvester.pre_rows.len()
            );
        }
        OracleWorkUnit::TrainEpisode {
            episode_index,
            coord,
        } => {
            capture_single_train_episode_trajectory(&mut harvester, *episode_index, coord)?;
        }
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
    let domain_count = config
        .external_domain_limit
        .unwrap_or(EXTERNAL_CALIBRATION_DOMAINS.len())
        .clamp(1, EXTERNAL_CALIBRATION_DOMAINS.len());
    let (units, train_episodes_harvested) =
        build_canonical_work_units(domain_count, config.episodes.max(1));
    let worker_count = config.jobs.max(1).min(units.len().max(1));
    if worker_count <= 1 {
        let mut worker = spawn_worker_slot(0, 1)?;
        return super::run_oracle_capture_harvest(&mut worker, config, output_path);
    }

    let cfg_snapshot = config.clone();
    let indexed_units: Vec<(usize, OracleWorkUnit)> = units.into_iter().enumerate().collect();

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
        domain_count,
        train_episodes_harvested,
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
