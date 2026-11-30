//! BFS frontier-level `--jobs` worker-pool scheduler for [`super::ProceduralTreeRunConfig`].

use super::bank_io::build_act_trees_for_filter_and_channel;
use super::forensics::{write_failures_jsonl, ForensicFailurePacket};
use super::luna_rewriter::{diagnose_failed_scenario_packet, rewrite_scenario_branch_tree};
use super::node_runner::{execute_single_scenario_node, NodeParentFrontier};
use super::{
    ProceduralTreeRunConfig, ProceduralTreeSweepReport, ScenarioEpisodeTreeReceipt,
    ScenarioNodeReceipt,
};
use crate::worker_pool::{
    prewarm_workers, run_on_lab_runtime, run_with_prewarmed_workers, worker_slot_trace_jsonl,
};
use anyhow::{ensure, Context, Result};
use portia_compiler::model_identity::{normalize_model_identifier, WorkerLaunchOptions};
use portia_nursery::procedural_sql::{
    BranchTreeConfig, ScenarioBranchTree, WorldPartition,
};
use portia_runtime::{
    resolve_and_inspect_worker_cartridge, spawn_configured_worker_with_resolved,
    ResolvedWorkerCartridge, StdioQwenWorkerClient,
};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Write};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone)]
struct ScheduledTreeEntry {
    tree: Arc<ScenarioBranchTree>,
    allowed_nodes: Option<BTreeSet<usize>>,
    canonical_intents: Arc<BTreeMap<usize, String>>,
}

fn spawn_tree_worker_slot(
    cfg: &ProceduralTreeRunConfig,
    resolved_cartridge: Option<&ResolvedWorkerCartridge>,
    slot: usize,
    total_jobs: usize,
) -> Result<Option<StdioQwenWorkerClient>> {
    let Some(resolved) = resolved_cartridge else {
        return Ok(None);
    };
    let model = normalize_model_identifier(&cfg.model);
    let slot_opts = WorkerLaunchOptions {
        model_family: cfg.launch_options.model_family.clone(),
        allow_cartridge_model_mismatch: cfg.launch_options.allow_cartridge_model_mismatch,
        trace_jsonl: worker_slot_trace_jsonl(
            cfg.launch_options.trace_jsonl.as_deref(),
            slot,
            total_jobs,
        ),
    };
    spawn_configured_worker_with_resolved(
        &model,
        resolved,
        cfg.worker_cmd.as_deref(),
        &resolved.display_label,
        false,
        &slot_opts,
    )
    .map(Some)
    .context("failed spawning scenario-tree worker slot")
}

fn candidate_trees(cfg: &ProceduralTreeRunConfig) -> Result<Vec<ScenarioBranchTree>> {
    if let Some(ref bank) = cfg.loaded_bank {
        ensure!(
            bank.partition == WorldPartition::HeldOutEval,
            "--load-bank-json for scenario-tree evaluation requires a HeldOutEval bank (got {:?}; pass --oracle-capture-out for CalibrationTrain banks)",
            bank.partition
        );
        ensure!(
            bank.channel == cfg.channel,
            "--load-bank-json has channel `{}`, which does not match `--channel {}`",
            bank.channel.cli_slug(),
            cfg.channel.cli_slug()
        );
        let candidate_trees: Vec<ScenarioBranchTree> = bank
            .trees
            .iter()
            .filter(|t| {
                cfg.act_filter.is_none_or(|act| act.matches_act(t.act))
                    && cfg.only_episode.is_none_or(|ep| t.episode_index == ep)
            })
            .cloned()
            .collect();
        ensure!(
            !candidate_trees.is_empty(),
            "loaded scenario bank matched zero trees for act={:?} only_episode={:?}",
            cfg.act_filter,
            cfg.only_episode
        );
        return Ok(candidate_trees);
    }
    if let Some(act_filter) = cfg.act_filter {
        let mut candidate_trees = build_act_trees_for_filter_and_channel(
            cfg.channel,
            act_filter,
            cfg.seed,
            cfg.blind_schema,
        );
        if let Some(ep_idx) = cfg.only_episode {
            candidate_trees.retain(|t| t.episode_index == ep_idx);
            ensure!(
                !candidate_trees.is_empty(),
                "--only-episode {ep_idx} does not exist in --act {act_filter} suite"
            );
        }
        return Ok(candidate_trees);
    }
    let indices: Vec<usize> = match cfg.only_episode {
        Some(ep_idx) => vec![ep_idx],
        None => (0..cfg.episodes.max(1)).collect(),
    };
    let mut out = Vec::with_capacity(indices.len());
    for ep_idx in indices {
        let base_tree = BranchTreeConfig {
            partition: WorldPartition::HeldOutEval,
            channel: cfg.channel,
            scale_band: cfg.scale_band,
            episode_index: ep_idx,
            seed: cfg.seed,
            branch_factor: cfg.branch_factor.clamp(1, 4),
            max_depth: cfg.max_depth.clamp(1, 7),
            max_total_nodes: cfg.max_total_nodes.max(1),
            blind_schema: cfg.blind_schema,
        }.materialize();
        out.push(base_tree);
    }
    Ok(out)
}

fn build_scheduled_trees(cfg: &ProceduralTreeRunConfig) -> Result<(Vec<ScheduledTreeEntry>, super::ScenarioBankIdentity)> {
    let candidates = candidate_trees(cfg)?;
    // A filtered sweep still binds the complete input. Run-time rewrites and the
    // actual words received by the worker are retained separately in each receipt.
    let (bank_identity, candidates) = if let Some(bank) = &cfg.loaded_bank {
        (bank.content_identity()?, candidates)
    } else {
        let bank = super::NurseryScenarioBankJson {
            schema_version: super::NURSERY_SCENARIO_BANK_SCHEMA_V4.into(),
            partition: WorldPartition::HeldOutEval, channel: cfg.channel, seed: cfg.seed,
            rewriter_model: None, trees: candidates, canonical_intents_by_tree: BTreeMap::new(),
        };
        (bank.content_identity()?, bank.trees)
    };
    let mut scheduled = Vec::new();
    for base_tree in candidates {
        if let Some(id) = cfg.only_node {
            ensure!(id < base_tree.nodes.len(),
                "--only-node {id} does not exist in episode {} ({}, {} nodes)",
                base_tree.episode_index, base_tree.tree_id, base_tree.nodes.len());
        }
        let allowed_nodes = if cfg.only_node.is_some() || !cfg.difficulty_tiers.is_empty() {
            let mut ids = BTreeSet::new();
            for node in base_tree.nodes.iter().filter(|node| is_selected(cfg, node.node_id(), node.difficulty_tier(&base_tree.world))) {
                ids.extend(base_tree.lineage_to(node.node_id())?.iter().map(|ancestor| ancestor.node_id()));
            }
            if ids.is_empty() { continue; }
            Some(ids)
        } else {
            None
        };
        let (tree, canonical) = if let Some(bank) = &cfg.loaded_bank {
            bank.prepare_tree(base_tree, allowed_nodes.as_ref(), cfg.blind_schema,
                cfg.rewriter.as_ref(), cfg.luna_concurrency, cfg.load_bank_path.as_deref())?
        } else if let Some(rewriter) = &cfg.rewriter {
            rewrite_scenario_branch_tree(&base_tree, allowed_nodes.as_ref(), rewriter, cfg.luna_concurrency)?
        } else {
            (base_tree, BTreeMap::new())
        };
        scheduled.push(ScheduledTreeEntry {
            tree: Arc::new(tree), allowed_nodes, canonical_intents: Arc::new(canonical),
        });
    }
    Ok((scheduled, bank_identity))
}

fn is_selected(cfg: &ProceduralTreeRunConfig, id: usize, tier: portia_nursery::EvalDifficultyTier) -> bool {
    cfg.only_node.is_none_or(|target| target == id)
        && (cfg.difficulty_tiers.is_empty() || cfg.difficulty_tiers.contains(&tier))
}

/// Execute the procedural $O(b^d)$ branching scenario-tree sweep across `--jobs` prewarmed
/// workers (or CPU `--self-check`), optionally rewriting prompts via `luna` / `openai`, grading
/// every explored node against shadow-SQLite, and retaining [`ForensicFailurePacket`]s.
pub fn run_procedural_nursery_tree_sweep(
    config: &ProceduralTreeRunConfig,
) -> Result<ProceduralTreeSweepReport> {
    let started = Instant::now();
    super::rubric::preflight_verify_official_sweep_judge(
        config.self_check,
        config.structural_only,
    )?;
    let (scheduled_trees, bank_identity) = build_scheduled_trees(config)?;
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

    let resolved_cartridge = if config.self_check || scheduled_trees.is_empty() {
        None
    } else {
        let normalized_model = normalize_model_identifier(&config.model);
        Some(Arc::new(resolve_and_inspect_worker_cartridge(
            &normalized_model,
            &config.cartridge,
            &config.launch_options,
        )?))
    };
    let report_cartridge_path = resolved_cartridge
        .as_ref()
        .and_then(|r| r.report_cartridge_path());
    let report_cartridge_sha256 = resolved_cartridge
        .as_ref()
        .and_then(|r| r.expected_sha256.clone());

    let spawn_cfg = config.clone();
    let spawn_resolved = resolved_cartridge.clone();
    let mut execution_config = config.clone();
    execution_config.review_bank_sha256 = Some(bank_identity.bank_content_sha256.clone());
    let exec_cfg = Arc::new(execution_config);
    let async_trees = scheduled_trees.clone();

    let run_sweep = |progress: &super::progress::SweepProgress| {
        run_on_lab_runtime(async move {
            let mut workers = prewarm_workers(jobs, move |slot, total| {
                spawn_tree_worker_slot(&spawn_cfg, spawn_resolved.as_deref(), slot, total)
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
                    for node in entry.tree.nodes.iter().filter(|n| n.depth() == depth) {
                        let nid = node.node_id();
                        if let Some(ref allowed) = entry.allowed_nodes {
                            if !allowed.contains(&nid) {
                                continue;
                            }
                        }
                        if let Some(parent_state) = parent_map.get(&node.parent_node_id()) {
                            let canonical = entry.canonical_intents.get(&nid).cloned();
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
                let slots = progress.wave(depth, depth_work.len());
                let (level_outcomes, returned_workers) = run_with_prewarmed_workers(
                    workers,
                    depth_work,
                    move |worker_opt, slot, (t_pos, tree, node, canonical, parent_state)| {
                        slots.started(slot, tree.episode_index, node.node_id());
                        let out = execute_single_scenario_node(
                            &tree,
                            &node,
                            canonical,
                            &parent_state,
                            &snap_dir,
                            &cfg_ref,
                            worker_opt.as_mut(),
                            slot,
                        );
                        slots.finished(slot, out.as_ref().ok().map(|out| &out.receipt.verdict));
                        out.map(|out| (t_pos, out))
                    },
                ).await?;
                workers = returned_workers;

                let mut next_by_tree: Vec<Vec<(bool, usize, NodeParentFrontier)>> =
                    vec![Vec::new(); tree_count];
                let mut depth_pass = 0usize;
                let mut depth_happy = 0usize;
                let mut depth_total = 0usize;
                let mut depth_ungraded = 0usize;
                for (t_pos, outcome) in level_outcomes {
                    let nid = outcome.receipt.node_id;
                    let ok = outcome.receipt.verdict.is_pass();
                    let happy = outcome.receipt.is_colleague_satisfied();
                    let scored = exec_cfg.difficulty_tiers.is_empty()
                        || is_selected(&exec_cfg, nid, outcome.receipt.difficulty_tier);
                    if scored {
                        depth_total += 1;
                        depth_pass += usize::from(ok);
                        depth_happy += usize::from(happy);
                        depth_ungraded += usize::from(outcome.receipt.verdict.is_ungraded());
                        if let Some(pkt) = outcome.failure_packet {
                            all_failures.push(pkt);
                        }
                    }
                    node_receipts_by_tree[t_pos].push(outcome.receipt);
                    next_by_tree[t_pos].push((ok, nid, outcome.next_frontier));
                }
                if let Some(ref jsonl_path) = exec_cfg.failures_jsonl {
                    write_failures_jsonl(jsonl_path, &all_failures)?;
                }
                let happy_key = if exec_cfg.channel.is_subagent() {
                    "fully_happy_parent_agent"
                } else {
                    "fully_happy_colleague"
                };
                progress.line(format!(
                    "[nursery] depth={depth} nodes={depth_total} passed={depth_pass} {happy_key}={depth_happy} failed={} ungraded={depth_ungraded} cumulative_failures={}",
                    depth_total.saturating_sub(depth_pass + depth_ungraded),
                    all_failures.len()
                ));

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
        })
    };
    let (per_tree_receipts, mut retained_failures, (worker_cart_path, worker_cart_sha256)) =
        super::progress::observe(config.progress_file.as_deref(), run_sweep)?;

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

    let mut structural_scores = super::StructuralScores::default();
    let mut buckets = super::StratifiedBucketAccumulator::default();
    let mut episodes = Vec::with_capacity(scheduled_trees.len());

    for (entry, node_receipts) in scheduled_trees.into_iter().zip(per_tree_receipts) {
        let tree = entry.tree;
        let (node_receipts, lineage_setup): (Vec<_>, Vec<_>) = node_receipts.into_iter()
            .partition(|rec| config.difficulty_tiers.is_empty() || is_selected(config, rec.node_id, rec.difficulty_tier));
        let mut ep_passed = 0usize;
        let mut ep_happy = 0usize;
        for rec in &node_receipts {
            ep_passed += usize::from(rec.verdict.is_pass());
            ep_happy += usize::from(rec.is_colleague_satisfied());
            buckets.record(rec);
        }
        structural_scores.record(&tree, &node_receipts);
        let explored = node_receipts.len();
        let ungraded_nodes = node_receipts.iter().filter(|rec| rec.verdict.is_ungraded()).count();
        episodes.push(ScenarioEpisodeTreeReceipt {
            episode_index: tree.episode_index,
            tree_id: tree.tree_id.clone(),
            domain_slug: tree.world.domain_slug.clone(),
            schema_trait: tree.world.spec.schema_trait_slug(),
            table_count: tree.world.spec.table_count,
            columns_per_table: tree.world.spec.columns_per_table,
            explored_nodes: explored,
            passed_nodes: ep_passed,
            colleague_satisfied_nodes: ep_happy,
            failed_nodes: explored.saturating_sub(ep_passed + ungraded_nodes),
            ungraded_nodes,
            nodes: node_receipts,
            lineage_setup,
        });
    }

    let happy_summary_label = if config.channel.is_subagent() {
        "Fully Happy Parent Agent %"
    } else {
        "Fully Happy Colleague %"
    };
    let _ = writeln!(io::stderr().lock(),
        "[nursery] summary: Pass % = {}/{} ({:.1}%) | {happy_summary_label} = {}/{} ({:.1}%) | Perfect/Cleared = {}/{} | Unbroken = {}/{} ({:.1}%) | Ungraded = {}",
        buckets.overall.passed,
        buckets.overall.graded_nodes(),
        buckets.overall.pass_rate * 100.0,
        buckets.overall.colleague_satisfied,
        buckets.overall.graded_nodes(),
        buckets.overall.colleague_satisfied_rate * 100.0,
        buckets.overall.perfect,
        buckets.overall.cleared,
        buckets.overall.unbroken_passed,
        buckets.overall.graded_nodes(),
        buckets.overall.unbroken_pass_rate * 100.0,
        buckets.overall.ungraded,
    );

    let report_rewriter_model = config
        .rewriter
        .as_ref()
        .map(|r| r.model_label().to_string())
        .or_else(|| {
            config
                .loaded_bank
                .as_ref()
                .and_then(|b| b.rewriter_model.clone())
        });
    let report_max_depth = if config.act_filter.is_some() || config.loaded_bank.is_some() {
        max_depth.clamp(1, 7)
    } else {
        config.max_depth.clamp(1, 7)
    };

    Ok(ProceduralTreeSweepReport {
        schema_version: super::ReportSchemaVersion::V3,
        bank_identity: Some(bank_identity),
        channel: config.channel,
        model_id: normalize_model_identifier(&config.model),
        cartridge_path: report_cartridge_path.or(worker_cart_path),
        cartridge_sha256: report_cartridge_sha256.or(worker_cart_sha256),
        rewriter_model: report_rewriter_model,
        scale_band: config.scale_band,
        act_filter: config.act_filter,
        seed: config.seed,
        jobs,
        branch_factor: config.branch_factor.clamp(1, 4),
        max_depth: report_max_depth,
        beam_width: config.beam_width.filter(|&k| k > 0),
        self_check: config.self_check,
        elapsed_sec: started.elapsed().as_secs(),
        total_episodes: episodes.len(),
        by_difficulty_tier: buckets.difficulty_buckets(),
        overall: buckets.overall,
        structural_scores: Some(structural_scores),
        by_act: buckets.by_act,
        by_act_flavor: buckets.by_act_flavor,
        by_archetype: buckets.by_archetype,
        by_schema_trait: buckets.by_schema_trait,
        by_task_kind: buckets.by_task_kind,
        by_language: buckets.by_language,
        by_depth: buckets.by_depth,
        episodes,
        retained_failures,
        coroner_diagnoses,
    })
}
