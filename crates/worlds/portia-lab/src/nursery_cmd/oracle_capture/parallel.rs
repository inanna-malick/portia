//! Canonical procedural work-unit partitioning (`ProceduralHarvestWorkUnit`) and multi-worker
//! `--jobs <N>` parallel execution + deterministic shard rebasing over [`crate::worker_pool`].

pub(super) mod frontier;

use portia_sql_types::EpistemicRuleTag;
use super::harvester::OnPolicyOracleHarvester;
use super::procedural::{
    build_procedural_work_units, harvest_single_procedural_node,
    partition_isobar_unit_groups, ProceduralHarvestWorkUnit,
};
use super::{OracleCaptureHarvestConfig, OracleCaptureHarvestReceipt};
use crate::nursery_cmd::{prewarm_qwen_slots, worker_slots::wants_frontier};
use crate::worker_pool::{run_on_lab_runtime, run_with_prewarmed_workers, worker_slot_trace_jsonl};
use anyhow::{Context, Result};
use portia_compiler::model_identity::{normalize_model_identifier, WorkerLaunchOptions};
use portia_core::{CartridgeRequestSpec, Mode, WireBankKey};
use portia_runtime::{
    resolve_and_inspect_worker_cartridge, connect_qwen_worker_endpoint, CaptureBoundary,
    PhysicalQwenWorker, SharedStdioWorkerHandle, StdioQwenWorkerClient, WorkerTransport,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Per-tree recording state. Four matrix files are authenticated and attached by the
/// checkpoint store. Everything else required to rebase and finalize the tree lives here.
#[derive(Serialize, Deserialize)]
#[cfg_attr(test, derive(Default))]
#[serde(deny_unknown_fields)]
pub(super) struct HarvesterShard {
    evidence: super::harvester::evidence::DecisionEvidence,
    turn_counter: usize,
    trajectory_counts: BTreeMap<super::CalibrationTrajectoryVariant, usize>,
    #[serde(skip)]
    pub(super) aux_pre_rows: portia_compiler::CaptureRows,
    #[serde(skip)]
    pub(super) aux_res_rows: portia_compiler::CaptureRows,
    #[serde(skip)]
    pub(super) pre_rows: portia_compiler::CaptureRows,
    #[serde(skip)]
    pub(super) res_rows: portia_compiler::CaptureRows,
    row_trajectory_ids: Vec<u32>,
    groups: BTreeMap<EpistemicRuleTag, Vec<usize>>,
    plan_positive_rows: BTreeMap<Mode, Vec<(usize, Option<u32>)>>,
    plan_scope_rows: BTreeMap<Mode, BTreeSet<usize>>,
    plan_probe_post_catalog_pos: Vec<usize>,
    plan_probe_post_catalog_neg: Vec<usize>,
    #[serde(serialize_with = "serialize_payload_groups", deserialize_with = "deserialize_payload_groups")]
    payload_groups: PayloadGroups,
    payload_scope_rows: BTreeMap<Mode, BTreeSet<usize>>,
    row_banks: Vec<WireBankKey>,
    row_token_ids: Vec<u32>,
    empty_result_fork_rows: Vec<usize>,
    nonempty_result_fork_rows: Vec<usize>,
    router_background_rows: Vec<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    isobar_prefixes: Vec<(super::harvester::IsobarForkKey, super::harvester::SharedIsobarPrefix)>,
}

type PayloadGroups = BTreeMap<(Mode, CaptureBoundary, u32), Vec<(usize, u32)>>;

fn serialize_payload_groups<S: serde::Serializer>(
    groups: &PayloadGroups,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serializer.collect_seq(groups.iter())
}

fn deserialize_payload_groups<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<PayloadGroups, D::Error> {
    let entries = Vec::deserialize(deserializer)?;
    let mut groups = PayloadGroups::new();
    for (key, rows) in entries {
        if groups.insert(key, rows).is_some() {
            return Err(serde::de::Error::custom("duplicate payload group in capture shard"));
        }
    }
    Ok(groups)
}

impl HarvesterShard {
    pub(super) fn write_metadata(&self, dir: &Path) -> Result<()> {
        let path = dir.join("metadata.json");
        let mut output = BufWriter::new(File::create_new(&path)
            .with_context(|| format!("creating shard metadata {}", path.display()))?);
        serde_json::to_writer(&mut output, self)
            .with_context(|| format!("serializing shard metadata {}", path.display()))?;
        output.flush()?;
        output.get_ref().sync_all()?;
        Ok(())
    }

    /// The recovery store verifies the committed file digests and attaches the matrix
    /// files before canonical merge. A restored completed tree never resumes recording.
    pub(super) fn read_metadata(dir: &Path) -> Result<Self> {
        let path = dir.join("metadata.json");
        let input = File::open(&path)
            .with_context(|| format!("opening shard metadata {}", path.display()))?;
        serde_json::from_reader(BufReader::new(input))
            .with_context(|| format!("decoding shard metadata {}", path.display()))
    }
}

#[test]
fn roundtrip_preserves_compound_groups_and_excludes_matrix_bytes() -> Result<()> {
    let mut shard = HarvesterShard::default();
    shard.pre_rows.push(vec![0.5, -0.0]);
    shard.row_token_ids.push(37);
    shard.payload_groups.insert((Mode::Read, CaptureBoundary::CloseTag { subtoken_index: 2 }, 37), vec![(0, 4)]);
    let dir = tempfile::tempdir()?;
    shard.write_metadata(dir.path())?;
    let restored = HarvesterShard::read_metadata(dir.path())?;
    assert!(restored.pre_rows.is_empty());
    assert_eq!(restored.row_token_ids, shard.row_token_ids);
    assert_eq!(restored.payload_groups, shard.payload_groups);
    assert_eq!(serde_json::to_vec(&restored)?, serde_json::to_vec(&shard)?);
    assert!(shard.write_metadata(dir.path()).is_err());
    Ok(())
}

pub(super) fn execute_work_unit_into_shard(
    setup: &super::HarvestGeometrySetup,
    worker: &mut dyn WorkerTransport,
    unit: &ProceduralHarvestWorkUnit,
    max_plan_tokens: usize,
    max_thinking_tokens: Option<usize>,
) -> Result<HarvesterShard> {
    let mut harvester = OnPolicyOracleHarvester::new_with_aux_layer(
        &setup.tokenizer.harness, worker,
        setup.aux_layer,
        setup.resolved_layer,
        setup.expected_hidden_dim,
        max_plan_tokens,
    )?
    .with_wire_style(setup.wire_style)
    .with_max_thinking_tokens(max_thinking_tokens);
    harvester.reset_world_prefix_cache()?;
    for &node_id in &unit.node_ids {
        harvest_single_procedural_node(&mut harvester, &unit.tree, node_id)?;
    }
    harvester.reset_world_prefix_cache()?;
    Ok(HarvesterShard::take_from(&mut harvester))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_unit_group_with_checkpoints(
    checkpoints: &super::checkpoint::Checkpoints,
    setup: &super::HarvestGeometrySetup,
    worker: &mut dyn WorkerTransport,
    worker_slot: usize,
    units: &[ProceduralHarvestWorkUnit],
    group: &[usize],
    max_plan_tokens: usize,
    max_thinking_tokens: Option<usize>,
) -> Result<Vec<(usize, HarvesterShard)>> {
    if let [idx] = group {
        let shard = checkpoints.run(*idx, worker_slot, &units[*idx], || {
            execute_work_unit_into_shard(
                setup,
                worker,
                &units[*idx],
                max_plan_tokens,
                max_thinking_tokens,
            )
        })?;
        return Ok(vec![(*idx, shard)]);
    }
    let recovered: Vec<Option<HarvesterShard>> = group
        .iter()
        .map(|&idx| checkpoints.recover(idx))
        .collect::<Result<_>>()?;
    if recovered.iter().all(Option::is_some) {
        return Ok(group
            .iter()
            .copied()
            .zip(recovered.into_iter().map(|s| s.expect("checked Some")))
            .collect());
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
    let mut out = Vec::with_capacity(group.len());
    let run_res = (|| -> Result<()> {
        for (&idx, existing) in group.iter().zip(recovered) {
            harvester.begin_isobar_sibling_tree();
            if let Some(sealed) = existing {
                for (key, shared) in &sealed.isobar_prefixes {
                    if !harvester.isobar_prefixes.contains_key(key) {
                        harvester.prime_isobar_prefix(&shared.slot_name, &shared.pre_obs_history)?;
                        harvester.isobar_prefixes.insert(key.clone(), shared.clone());
                    }
                }
                out.push((idx, sealed));
                continue;
            }
            let unit = &units[idx];
            for &node_id in &unit.node_ids {
                if let Err(err) = harvest_single_procedural_node(&mut harvester, &unit.tree, node_id) {
                    if let Err(write_err) =
                        checkpoints.record_rejected_thinking(idx, worker_slot, unit, &err)
                    {
                        return Err(err.context(format!(
                            "persisting rejected thinking observation: {write_err:#}"
                        )));
                    }
                    return Err(err);
                }
            }
            let fresh = HarvesterShard::take_from(&mut harvester);
            let sealed = checkpoints.run(idx, worker_slot, unit, || Ok(fresh))?;
            out.push((idx, sealed));
        }
        Ok(())
    })();
    let reset_res = harvester.reset_world_prefix_cache();
    run_res?;
    reset_res?;
    Ok(out)
}

impl HarvesterShard {
    fn take_from(harvester: &mut OnPolicyOracleHarvester<'_>) -> Self {
        Self {
            evidence: std::mem::take(&mut harvester.evidence),
            turn_counter: std::mem::take(&mut harvester.turn_counter),
            trajectory_counts: std::mem::take(&mut harvester.trajectory_counts),
            aux_pre_rows: std::mem::take(&mut harvester.aux_pre_rows),
            aux_res_rows: std::mem::take(&mut harvester.aux_res_rows),
            pre_rows: std::mem::take(&mut harvester.pre_rows),
            res_rows: std::mem::take(&mut harvester.res_rows),
            row_trajectory_ids: std::mem::take(&mut harvester.row_trajectory_ids),
            groups: std::mem::take(&mut harvester.groups),
            plan_positive_rows: std::mem::take(&mut harvester.plan_positive_rows),
            plan_scope_rows: std::mem::take(&mut harvester.plan_scope_rows),
            plan_probe_post_catalog_pos: std::mem::take(&mut harvester.plan_probe_post_catalog_pos),
            plan_probe_post_catalog_neg: std::mem::take(&mut harvester.plan_probe_post_catalog_neg),
            payload_groups: std::mem::take(&mut harvester.payload_groups),
            payload_scope_rows: std::mem::take(&mut harvester.payload_scope_rows),
            row_banks: std::mem::take(&mut harvester.row_banks),
            row_token_ids: std::mem::take(&mut harvester.row_token_ids),
            empty_result_fork_rows: std::mem::take(&mut harvester.empty_result_fork_rows),
            nonempty_result_fork_rows: std::mem::take(&mut harvester.nonempty_result_fork_rows),
            router_background_rows: std::mem::take(&mut harvester.router_background_rows),
            isobar_prefixes: harvester
                .isobar_prefixes
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        }
    }
}

pub(super) fn merge_shards_in_canonical_order(
    target: &mut OnPolicyOracleHarvester<'_>,
    shards: Vec<HarvesterShard>,
    within_tree: bool,
) -> Result<()> {
    for shard in shards {
        let base = target.pre_rows.len();
        target.evidence.append(shard.evidence, base, within_tree)?;
        target.turn_counter += shard.turn_counter;
        for (variant, count) in shard.trajectory_counts {
            *target.trajectory_counts.entry(variant).or_default() += count;
        }
        target.aux_pre_rows.append(shard.aux_pre_rows);
        target.aux_res_rows.append(shard.aux_res_rows);
        target.pre_rows.append(shard.pre_rows);
        target.res_rows.append(shard.res_rows);
        target.row_trajectory_ids.extend(shard.row_trajectory_ids);
        target.row_banks.extend(shard.row_banks);
        target.row_token_ids.extend(shard.row_token_ids);
        target
            .empty_result_fork_rows
            .extend(shard.empty_result_fork_rows.into_iter().map(|i| base + i));
        target.nonempty_result_fork_rows.extend(
            shard
                .nonempty_result_fork_rows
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
    Ok(())
}

pub fn run_oracle_capture_harvest_with_factory<F>(
    config: &OracleCaptureHarvestConfig,
    output_path: &Path,
    spawn_worker_slot: F,
) -> Result<OracleCaptureHarvestReceipt>
where
    F: Fn(usize, usize) -> Result<StdioQwenWorkerClient> + Send + Sync + 'static,
{
    run_harvest_with_pool(config, output_path, None, move |slot, jobs| spawn_worker_slot(slot, jobs).map(Into::into))
}

fn run_harvest_with_pool<F>(
    config: &OracleCaptureHarvestConfig,
    output_path: &Path,
    trace: Option<PathBuf>,
    spawn_worker_slot: F,
) -> Result<OracleCaptureHarvestReceipt>
where
    F: Fn(usize, usize) -> Result<PhysicalQwenWorker> + Send + Sync + 'static,
{
    let (units, train_episodes_harvested, branch_nodes_harvested) =
        build_procedural_work_units(
            config.channel,
            config.scale_band,
            config.episodes,
            config.seed,
            config.load_bank_trees.as_deref(),
            config.rewriter.as_ref(),
            config.luna_concurrency,
            config.blind_schema,
            config.entity_names,
        )?;
    anyhow::ensure!(config.max_batch_size != Some(0), "frontier batch size must be positive");
    let root_count = units.iter().flat_map(|unit| &unit.tree.nodes)
        .filter(|node| node.parent_node_id().is_none()).count();
    let available = match config.worker_sharing {
        crate::WorkerSharing::Auto | crate::WorkerSharing::FrontierBatch => root_count,
        crate::WorkerSharing::SharedVram | crate::WorkerSharing::ProcessPerJob => units.len(),
    };
    anyhow::ensure!(config.jobs != Some(0), "worker count must be positive");
    let worker_count = config.jobs.unwrap_or(1).min(available.max(1));
    if worker_count <= 1 && !wants_frontier(config.worker_sharing, config.jobs, available) {
        let physical = spawn_worker_slot(0, 1)?;
        let mut worker = if physical.is_http() {
            let lane = SharedStdioWorkerHandle::qwen_job(physical, 0);
            if let Some(path) = trace.as_deref() { lane.set_trace_jsonl(path)?; }
            lane
        } else {
            SharedStdioWorkerHandle::new(physical, "default")
        };
        let setup = super::prepare_harvest_geometry([&mut worker], config)?;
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
    let capture_units = units.clone();

    let output = output_path.to_path_buf();
    let spawn_family = config.model_family.clone();
    let spawn_measured_worker = move |slot, jobs| {
        let worker = spawn_worker_slot(slot, jobs)?;
        worker.capture_provenance(&spawn_family)?;
        Ok(worker)
    };
    let (setup, ordered_shards, mut replay_worker, checkpoints, frontier) = run_on_lab_runtime(async move {
        let (mut workers, frontier) = prewarm_qwen_slots(
            cfg_snapshot.jobs, available.max(1), cfg_snapshot.worker_sharing, cfg_snapshot.max_batch_size, trace.clone(), spawn_measured_worker,
        )
            .await
            .context("parallel oracle capture worker pre-warm failed")?;
        let worker_count = workers.len();
        let setup = Arc::new(super::prepare_harvest_geometry(
            workers.iter_mut().map(|(_, worker)| worker),
            &cfg_snapshot,
        )?);
        let schedule = frontier.as_ref().map(|frontier|
            frontier::ReferenceAcquisition::frontier(&capture_units, worker_count, frontier.effective_max_batch_size()))
            .transpose()?.unwrap_or(frontier::ReferenceAcquisition::Scalar);
        let checkpoints = Arc::new(super::checkpoint::Checkpoints::open(
            &output, &setup, &cfg_snapshot, &capture_units, &schedule,
            workers.iter_mut().map(|(slot, worker)| (*slot, worker)))?);
        let needs_replay = cfg_snapshot.shrink_failures || cfg_snapshot.stance_probe.is_some() || !cfg_snapshot.rollout_reports.is_empty();

        let (shards, replay_worker) = if let Some(frontier) = &frontier {
            // Deterministic cohorts own the participating slot names exclusively.
            drop(workers);
            let shards = frontier::acquire(frontier, &schedule, &checkpoints, &setup, &capture_units,
                &cfg_snapshot, trace.as_deref(), worker_count).await?;
            let worker = needs_replay.then(|| frontier.qwen_job(0));
            if let (Some(worker), Some(path)) = (&worker, worker_slot_trace_jsonl(trace.as_deref(), 0, worker_count)) {
                worker.set_trace_jsonl(&path)?;
            }
            (shards, worker)
        } else {
            let worker_checkpoints = Arc::clone(&checkpoints);
            let unit_groups = partition_isobar_unit_groups(&capture_units);
            let shared_units = Arc::new(capture_units);
            let worker_units = Arc::clone(&shared_units);
            let capture_setup = Arc::clone(&setup);
            let max_plan_tokens = cfg_snapshot.max_plan_tokens;
            let max_thinking_tokens = cfg_snapshot.max_thinking_tokens;
            let (group_shards, mut returned) =
                run_with_prewarmed_workers(workers, unit_groups, move |worker, slot, group| {
                    execute_unit_group_with_checkpoints(
                        &worker_checkpoints,
                        &capture_setup,
                        worker,
                        slot,
                        &worker_units,
                        &group,
                        max_plan_tokens,
                        max_thinking_tokens,
                    )
                    .with_context(|| format!("parallel oracle capture group {:?} failed", group))
                })
                .await?;
            let mut ordered: Vec<Option<HarvesterShard>> =
                (0..shared_units.len()).map(|_| None).collect();
            for pairs in group_shards {
                for (idx, shard) in pairs {
                    ordered[idx] = Some(shard);
                }
            }
            let shards = ordered
                .into_iter()
                .enumerate()
                .map(|(idx, s)| s.with_context(|| format!("missing scalar shard {idx}")))
                .collect::<Result<Vec<_>>>()?;
            (shards, if needs_replay { returned.pop().map(|(_, worker)| worker) } else { None })
        };
        Ok((setup, shards, replay_worker, checkpoints, frontier))
    })?;

    let mut combined = OnPolicyOracleHarvester::new_merge_sink(
        &setup.tokenizer.harness,
        setup.aux_layer,
        setup.resolved_layer,
        setup.expected_hidden_dim,
        config.max_plan_tokens,
    )?
    .with_wire_style(setup.wire_style)
    .with_max_thinking_tokens(config.max_thinking_tokens);
    combined.worker = replay_worker.as_mut().map(|worker| worker as &mut dyn WorkerTransport);
    merge_shards_in_canonical_order(&mut combined, ordered_shards, false)?;
    let result = super::finalize_oracle_capture_harvest(
        combined,
        &setup,
        config,
        &units,
        train_episodes_harvested,
        branch_nodes_harvested,
        &checkpoints,
        frontier.as_ref(),
    )?;
    checkpoints.finish()?;
    Ok(result)
}

pub fn run_oracle_capture_harvest_configured(
    model: &str,
    cartridge: &CartridgeRequestSpec,
    launch_options: &WorkerLaunchOptions,
    config: &OracleCaptureHarvestConfig,
    output_path: &Path,
) -> Result<OracleCaptureHarvestReceipt> {
    config.worker_sharing.validate_endpoint(&config.worker_endpoint)?;
    let normalized_model = normalize_model_identifier(model);
    let resolved = Arc::new(resolve_and_inspect_worker_cartridge(
        &normalized_model,
        cartridge,
        launch_options,
    )?);
    let report_cart_path = resolved.report_cartridge_path();
    let report_cart_sha = resolved.expected_sha256.clone();
    let model_owned = normalized_model;
    let worker_endpoint = config.worker_endpoint.clone();
    let launch_opts = launch_options.clone();
    let resolved_for_spawn = Arc::clone(&resolved);

    let mut config = config.clone();
    if let Some(path) = &resolved.resolved_path {
        config.cartridge = CartridgeRequestSpec::ExplicitFile(path.clone());
    }
    let mut receipt = run_harvest_with_pool(&config, output_path, launch_opts.trace_jsonl.clone(), move |slot, jobs| {
        let slot_opts = WorkerLaunchOptions {
            model_family: launch_opts.model_family.clone(),
            allow_cartridge_model_mismatch: launch_opts.allow_cartridge_model_mismatch,
            trace_jsonl: worker_slot_trace_jsonl(launch_opts.trace_jsonl.as_deref(), slot, jobs),
        };
        Ok(connect_qwen_worker_endpoint(
            &model_owned,
            &resolved_for_spawn,
            &worker_endpoint,
            &slot_opts,
        )?)
    })?;
    receipt.cartridge_path = report_cart_path.or(receipt.cartridge_path);
    receipt.cartridge_sha256 = report_cart_sha.or(receipt.cartridge_sha256);
    Ok(receipt)
}
