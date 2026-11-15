//! Canonical work-unit partitioning (`OracleWorkUnit`) and multi-worker `--jobs <N>` parallel
//! execution + deterministic shard rebasing (`<= 350` LOC) for [`super`].

use super::super::oracle_capture_cold::{
    capture_external_cold_trajectory, capture_external_rollback_trajectory, COLD_MUTATING_TASKS,
    COLD_READONLY_TASKS,
};
use super::super::oracle_capture_domains::EXTERNAL_CALIBRATION_DOMAINS;
use super::super::oracle_capture_harvester::OnPolicyOracleHarvester;
use super::super::oracle_capture_repl::{
    capture_warm_repl_task_boundary_trajectory, capture_wide_probed_schema_trajectory,
    WIDE_CALIBRATION_SHAPES,
};
use super::super::oracle_capture_train::capture_single_train_episode_trajectory;
use super::super::oracle_capture_warm::capture_external_warm_repl_prompts;
use super::super::sql_matrix_runner::worker_slot_trace_jsonl;
use super::super::{
    build_nursery_sweep_coordinates, NurseryAppFilter, NurseryCoordPartition, ScenarioCoordinate,
};
use super::realworld::capture_domain_realworld_roots;
use super::{OracleCaptureHarvestConfig, OracleCaptureHarvestReceipt, OracleRule};
use anyhow::{bail, Result};
use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_core::{Mode, WireBankKey};
use portia_runtime::{
    resolve_default_cartridge_label_for_model, spawn_configured_worker, CaptureBoundary,
    StdioQwenWorkerClient,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;
use std::sync::Mutex;

#[derive(Clone)]
pub(super) enum OracleWorkUnit {
    ExternalDomain { domain_index: usize },
    WideSchema { shape_index: usize },
    TrainEpisode { episode_index: usize, coord: ScenarioCoordinate },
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
    let train_coords = build_nursery_sweep_coordinates(
        NurseryCoordPartition::CalibrationTrain,
        episodes,
        NurseryAppFilter::SqlSteward,
    );
    let train_len = train_coords.len();
    let mut units = Vec::with_capacity(domain_count + WIDE_CALIBRATION_SHAPES.len() + train_len);
    units.extend((0..domain_count).map(|domain_index| OracleWorkUnit::ExternalDomain { domain_index }));
    units.extend((0..WIDE_CALIBRATION_SHAPES.len()).map(|shape_index| OracleWorkUnit::WideSchema { shape_index }));
    for (episode_index, coord) in train_coords.into_iter().enumerate() {
        units.push(OracleWorkUnit::TrainEpisode { episode_index, coord });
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
                capture_external_cold_trajectory(&mut harvester, d, *domain_index, task, false, true)?;
            }
            for reply in ["ALLOW", "DENY"] {
                capture_external_rollback_trajectory(&mut harvester, d, reply)?;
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
            shard.read_after_select_rows.into_iter().map(|(i, t, c)| (base + i, t, c)),
        );
        for (mode, set) in shard.payload_scope_rows {
            target.payload_scope_rows.entry(mode).or_default().extend(set.into_iter().map(|i| base + i));
        }
        target.router_background_rows.extend(shard.router_background_rows.into_iter().map(|i| base + i));
    }
}

/// Parallel `--jobs <N>` oracle capture pool using `spawn_worker_slot(slot_idx, jobs)`.
/// When `config.jobs <= 1`, reuses a single worker; when `config.jobs > 1`, spawns up to
/// `jobs.min(units.len())` persistent workers and merges shards in canonical `0..units.len()` order.
pub fn run_oracle_capture_harvest_with_factory<F>(
    config: &OracleCaptureHarvestConfig,
    output_path: &Path,
    spawn_worker_slot: F,
) -> Result<OracleCaptureHarvestReceipt>
where
    F: Fn(usize, usize) -> Result<StdioQwenWorkerClient> + Sync,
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

    let anchor_worker = spawn_worker_slot(0, worker_count)?;
    let setup = super::prepare_harvest_geometry(&anchor_worker, config)?;
    let slots: Mutex<Vec<Option<HarvesterShard>>> =
        Mutex::new((0..units.len()).map(|_| None).collect());
    let queue: Mutex<VecDeque<usize>> = Mutex::new((0..units.len()).collect());
    let first_error: Mutex<Option<String>> = Mutex::new(None);
    let anchor_slot = Mutex::new(Some(anchor_worker));

    std::thread::scope(|scope| {
        for slot in 0..worker_count {
            let (slots, queue, first_error, anchor_slot, units) =
                (&slots, &queue, &first_error, &anchor_slot, &units);
            let spawn_ref = &spawn_worker_slot;
            let (layer, hidden_dim, max_plan) =
                (setup.resolved_layer, setup.expected_hidden_dim, config.max_plan_tokens);
            scope.spawn(move || {
                let mut worker = if slot == 0 {
                    match anchor_slot.lock().unwrap_or_else(|p| p.into_inner()).take() {
                        Some(w) => w,
                        None => return,
                    }
                } else {
                    match spawn_ref(slot, worker_count) {
                        Ok(w) => w,
                        Err(err) => {
                            let mut g = first_error.lock().unwrap_or_else(|p| p.into_inner());
                            if g.is_none() {
                                *g = Some(format!("{err:#}"));
                            }
                            return;
                        }
                    }
                };
                loop {
                    if first_error.lock().unwrap_or_else(|p| p.into_inner()).is_some() {
                        break;
                    }
                    let Some(unit_idx) =
                        queue.lock().unwrap_or_else(|p| p.into_inner()).pop_front()
                    else {
                        break;
                    };
                    match execute_work_unit_into_shard(
                        &mut worker,
                        &units[unit_idx],
                        layer,
                        hidden_dim,
                        max_plan,
                    ) {
                        Ok(shard) => {
                            slots.lock().unwrap_or_else(|p| p.into_inner())[unit_idx] = Some(shard);
                        }
                        Err(err) => {
                            let mut g = first_error.lock().unwrap_or_else(|p| p.into_inner());
                            if g.is_none() {
                                *g = Some(format!("unit {unit_idx} failed: {err:#}"));
                            }
                            break;
                        }
                    }
                }
                if slot == 0 {
                    *anchor_slot.lock().unwrap_or_else(|p| p.into_inner()) = Some(worker);
                }
            });
        }
    });

    if let Some(err) = first_error.into_inner().unwrap_or_else(|p| p.into_inner()) {
        bail!("parallel oracle capture failed: {err}");
    }
    let ordered_shards: Vec<HarvesterShard> = slots
        .into_inner()
        .unwrap_or_else(|p| p.into_inner())
        .into_iter()
        .enumerate()
        .map(|(i, opt)| opt.ok_or_else(|| anyhow::anyhow!("missing shard for unit {i}")))
        .collect::<Result<Vec<_>>>()?;

    let mut combine_worker = anchor_slot
        .into_inner()
        .unwrap_or_else(|p| p.into_inner())
        .map(Ok)
        .unwrap_or_else(|| spawn_worker_slot(0, 1))?;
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
    let effective_cartridge = cartridge.or_else(|| Some(Path::new("none")));
    let cart_label = resolve_default_cartridge_label_for_model(model, effective_cartridge);
    run_oracle_capture_harvest_with_factory(config, output_path, |slot, jobs| {
        let slot_opts = WorkerLaunchOptions {
            model_family: launch_options.model_family.clone(),
            allow_cartridge_model_mismatch: launch_options.allow_cartridge_model_mismatch,
            trace_jsonl: worker_slot_trace_jsonl(launch_options.trace_jsonl.as_deref(), slot, jobs),
        };
        spawn_configured_worker(
            model,
            effective_cartridge,
            worker_cmd,
            &cart_label,
            false,
            &slot_opts,
        )
    })
}
