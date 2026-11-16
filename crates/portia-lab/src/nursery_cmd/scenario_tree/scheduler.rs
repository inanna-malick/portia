//! BFS frontier-level `--jobs` worker-pool scheduler for [`super::ProceduralTreeRunConfig`].

use super::forensics::{write_failures_jsonl, ForensicFailurePacket};
use super::luna_rewriter::{diagnose_failed_scenario_packet, rewrite_scenario_branch_tree};
use super::node_runner::{execute_single_scenario_node, NodeParentFrontier};
use super::{
    BucketStats, ProceduralTreeRunConfig, ProceduralTreeSweepReport, ScenarioEpisodeTreeReceipt,
    ScenarioNodeReceipt,
};
use crate::worker_pool::{
    prewarm_workers, run_on_lab_runtime, run_with_prewarmed_workers, worker_slot_trace_jsonl,
};
use anyhow::{bail, Context, Result};
use portia_compiler::model_identity::{normalize_model_identifier, WorkerLaunchOptions};
use portia_nursery::procedural_sql::{
    build_eval_branching_tree, BranchTreeConfig, ScenarioBranchTree, WorldPartition,
};
use portia_runtime::{
    resolve_default_cartridge_label_for_model, spawn_configured_worker, StdioQwenWorkerClient,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

struct ScheduledTreeEntry {
    tree: Arc<ScenarioBranchTree>,
    allowed_nodes: Option<BTreeSet<usize>>,
    canonical_intents: Arc<BTreeMap<usize, String>>,
}

impl Clone for ScheduledTreeEntry {
    fn clone(&self) -> Self {
        Self {
            tree: Arc::clone(&self.tree),
            allowed_nodes: self.allowed_nodes.clone(),
            canonical_intents: Arc::clone(&self.canonical_intents),
        }
    }
}

fn spawn_tree_worker_slot(
    cfg: &ProceduralTreeRunConfig,
    slot: usize,
    total_jobs: usize,
) -> Result<Option<StdioQwenWorkerClient>> {
    if cfg.self_check {
        return Ok(None);
    }
    let model = normalize_model_identifier(&cfg.model);
    let effective_cartridge = cfg
        .cartridge
        .clone()
        .unwrap_or_else(|| PathBuf::from("none"));
    let label = resolve_default_cartridge_label_for_model(&model, cfg.cartridge.as_deref());
    let slot_opts = WorkerLaunchOptions {
        model_family: cfg.launch_options.model_family.clone(),
        allow_cartridge_model_mismatch: cfg.launch_options.allow_cartridge_model_mismatch,
        trace_jsonl: worker_slot_trace_jsonl(
            cfg.launch_options.trace_jsonl.as_deref(),
            slot,
            total_jobs,
        ),
    };
    spawn_configured_worker(
        &model,
        Some(effective_cartridge.as_path()),
        cfg.worker_cmd.as_deref(),
        &label,
        false,
        &slot_opts,
    )
    .map(Some)
    .context("failed spawning scenario-tree worker slot")
}

fn build_scheduled_trees(cfg: &ProceduralTreeRunConfig) -> Result<Vec<ScheduledTreeEntry>> {
    let indices: Vec<usize> = match cfg.only_episode {
        Some(ep_idx) => vec![ep_idx],
        None => (0..cfg.episodes.max(1)).collect(),
    };
    let mut out = Vec::with_capacity(indices.len());
    for ep_idx in indices {
        let base_tree = build_eval_branching_tree(BranchTreeConfig {
            partition: WorldPartition::HeldOutEval,
            scale_band: cfg.scale_band,
            episode_index: ep_idx,
            seed: cfg.seed,
            branch_factor: cfg.branch_factor.clamp(1, 4),
            max_depth: cfg.max_depth.clamp(1, 7),
            max_total_nodes: cfg.max_total_nodes.max(1),
            blind_schema: cfg.blind_schema,
        });
        let allowed_nodes = if let Some(target_nid) = cfg.only_node {
            let lineage = base_tree.lineage_to(target_nid);
            if lineage.is_empty() {
                bail!(
                    "--only-node {target_nid} does not exist in episode {ep_idx} ({}, {} nodes)",
                    base_tree.tree_id,
                    base_tree.nodes.len()
                );
            }
            Some(lineage.into_iter().map(|n| n.node_id).collect())
        } else {
            None
        };
        let (final_tree, canonical_map) = if let Some(ref rw) = cfg.rewriter {
            rewrite_scenario_branch_tree(
                &base_tree,
                allowed_nodes.as_ref(),
                rw,
                cfg.luna_concurrency,
            )?
        } else {
            (base_tree, BTreeMap::new())
        };
        out.push(ScheduledTreeEntry {
            tree: Arc::new(final_tree),
            allowed_nodes,
            canonical_intents: Arc::new(canonical_map),
        });
    }
    Ok(out)
}

/// Execute the procedural $O(b^d)$ branching scenario-tree sweep across `--jobs` prewarmed
/// workers (or CPU `--self-check`), optionally rewriting prompts via `luna` / `openai`, grading
/// every explored node against shadow-SQLite, and retaining [`ForensicFailurePacket`]s.
pub fn run_procedural_nursery_tree_sweep(
    config: &ProceduralTreeRunConfig,
) -> Result<ProceduralTreeSweepReport> {
    let started = Instant::now();
    let scheduled_trees = build_scheduled_trees(config)?;
    let max_depth = scheduled_trees
        .iter()
        .map(|e| e.tree.max_depth)
        .max()
        .unwrap_or(1);
    let total_upper_bound: usize = scheduled_trees.iter().map(|e| e.tree.nodes.len()).sum();
    let jobs = config.jobs.max(1).min(total_upper_bound.max(1));

    let temp_dir = tempfile::Builder::new()
        .prefix("portia_nursery_tree_")
        .tempdir()
        .context("failed allocating temporary directory for scenario-tree SQLite snapshots")?;
    let snapshot_root = temp_dir.path().to_path_buf();

    let spawn_cfg = config.clone();
    let exec_cfg = Arc::new(config.clone());
    let async_trees = scheduled_trees.clone();

    let (per_tree_receipts, mut retained_failures, (worker_cart_path, cartridge_sha256)) =
        run_on_lab_runtime(async move {
            let mut workers = prewarm_workers(jobs, move |slot, total| {
                spawn_tree_worker_slot(&spawn_cfg, slot, total)
            })
            .await?;

            let provenance = workers
                .iter()
                .find_map(|(_, w)| {
                    w.as_ref().map(|live| {
                        (
                            live.provenance.cartridge_path.clone(),
                            live.provenance.cartridge_sha256.clone(),
                        )
                    })
                })
                .unwrap_or((None, None));

            let tree_count = async_trees.len();
            let mut active_frontiers: Vec<BTreeMap<Option<usize>, NodeParentFrontier>> = (0
                ..tree_count)
                .map(|_| BTreeMap::from([(None, NodeParentFrontier::root())]))
                .collect();
            let mut node_receipts_by_tree: Vec<Vec<ScenarioNodeReceipt>> =
                vec![Vec::new(); tree_count];
            let mut all_failures: Vec<ForensicFailurePacket> = Vec::new();

            for depth in 0..max_depth {
                let mut depth_work = Vec::new();
                for (t_pos, entry) in async_trees.iter().enumerate() {
                    let parent_map = &active_frontiers[t_pos];
                    if parent_map.is_empty() {
                        continue;
                    }
                    for node in entry.tree.nodes.iter().filter(|n| n.depth == depth) {
                        if let Some(ref allowed) = entry.allowed_nodes {
                            if !allowed.contains(&node.node_id) {
                                continue;
                            }
                        }
                        if let Some(parent_state) = parent_map.get(&node.parent_node_id) {
                            let canonical = entry.canonical_intents.get(&node.node_id).cloned();
                            depth_work.push((
                                t_pos,
                                Arc::clone(&entry.tree),
                                node.clone(),
                                canonical,
                                parent_state.clone(),
                            ));
                        }
                    }
                }
                if depth_work.is_empty() {
                    break;
                }

                let snap_dir = snapshot_root.clone();
                let cfg_ref = Arc::clone(&exec_cfg);
                let (level_outcomes, returned_workers) = run_with_prewarmed_workers(
                    workers,
                    depth_work,
                    move |worker_opt, slot, (t_pos, tree, node, canonical, parent_state)| {
                        let out = execute_single_scenario_node(
                            &tree,
                            &node,
                            canonical,
                            &parent_state,
                            &snap_dir,
                            &cfg_ref,
                            worker_opt.as_mut(),
                            slot,
                        )?;
                        Ok((t_pos, out))
                    },
                )
                .await?;
                workers = returned_workers;

                let mut next_by_tree: Vec<Vec<(bool, usize, NodeParentFrontier)>> =
                    vec![Vec::new(); tree_count];
                for (t_pos, outcome) in level_outcomes {
                    let nid = outcome.receipt.node_id;
                    let ok = outcome.receipt.passed;
                    if let Some(pkt) = outcome.failure_packet {
                        all_failures.push(pkt);
                    }
                    node_receipts_by_tree[t_pos].push(outcome.receipt);
                    next_by_tree[t_pos].push((ok, nid, outcome.next_frontier));
                }

                for (t_pos, candidates) in next_by_tree.into_iter().enumerate() {
                    let kept = if let Some(cap_k) = exec_cfg.beam_width.filter(|&k| k > 0) {
                        let mut passing = Vec::new();
                        let mut failing = Vec::new();
                        for item in candidates {
                            if item.0 {
                                passing.push(item);
                            } else {
                                failing.push(item);
                            }
                        }
                        passing.extend(failing);
                        passing.truncate(cap_k);
                        passing
                    } else {
                        candidates
                    };
                    active_frontiers[t_pos] = kept
                        .into_iter()
                        .map(|(_, nid, st)| (Some(nid), st))
                        .collect();
                }
            }

            Ok((node_receipts_by_tree, all_failures, provenance))
        })?;

    let mut coroner_diagnoses = Vec::new();
    if config.run_coroner {
        if let Some(ref rw) = config.rewriter {
            for pkt in &mut retained_failures {
                let diag = diagnose_failed_scenario_packet(rw, pkt)?;
                pkt.coroner_diagnosis = Some(diag.clone());
                coroner_diagnoses.push(diag);
            }
        }
    }

    if let Some(ref jsonl_path) = config.failures_jsonl {
        write_failures_jsonl(jsonl_path, &retained_failures)?;
    }

    let mut overall = BucketStats::default();
    let mut by_schema_trait: BTreeMap<String, BucketStats> = BTreeMap::new();
    let mut by_task_kind: BTreeMap<String, BucketStats> = BTreeMap::new();
    let mut by_language: BTreeMap<String, BucketStats> = BTreeMap::new();
    let mut by_depth: BTreeMap<usize, BucketStats> = BTreeMap::new();
    let mut episodes = Vec::with_capacity(scheduled_trees.len());

    for (entry, node_receipts) in scheduled_trees.into_iter().zip(per_tree_receipts) {
        let tree = entry.tree;
        let mut ep_passed = 0usize;
        for rec in &node_receipts {
            ep_passed += usize::from(rec.passed);
            overall.record(rec.passed);
            by_schema_trait
                .entry(rec.schema_trait.clone())
                .or_default()
                .record(rec.passed);
            by_task_kind
                .entry(rec.task_kind.clone())
                .or_default()
                .record(rec.passed);
            by_language
                .entry(rec.language.clone())
                .or_default()
                .record(rec.passed);
            by_depth
                .entry(rec.depth)
                .or_default()
                .record(rec.passed);
        }
        let explored = node_receipts.len();
        episodes.push(ScenarioEpisodeTreeReceipt {
            episode_index: tree.episode_index,
            tree_id: tree.tree_id.clone(),
            domain_slug: tree.world.domain_slug.clone(),
            schema_trait: tree.world.spec.schema_trait_slug(),
            table_count: tree.world.spec.table_count,
            columns_per_table: tree.world.spec.columns_per_table,
            explored_nodes: explored,
            passed_nodes: ep_passed,
            failed_nodes: explored.saturating_sub(ep_passed),
            nodes: node_receipts,
        });
    }

    Ok(ProceduralTreeSweepReport {
        model_id: normalize_model_identifier(&config.model),
        cartridge_path: worker_cart_path
            .or_else(|| config.cartridge.as_ref().map(|p| p.display().to_string())),
        cartridge_sha256,
        rewriter_model: config.rewriter.as_ref().map(|r| r.model_label().to_string()),
        scale_band: config.scale_band,
        seed: config.seed,
        jobs,
        branch_factor: config.branch_factor.clamp(1, 4),
        max_depth: config.max_depth.clamp(1, 7),
        beam_width: config.beam_width.filter(|&k| k > 0),
        self_check: config.self_check,
        elapsed_sec: started.elapsed().as_secs(),
        total_episodes: episodes.len(),
        overall,
        by_schema_trait,
        by_task_kind,
        by_language,
        by_depth,
        episodes,
        retained_failures,
        coroner_diagnoses,
    })
}
