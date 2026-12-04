//! Dependency-ready `--jobs` worker-pool scheduler for [`super::ProceduralTreeRunConfig`].

use super::bank_io::{build_act_trees_for_filter_and_channel, BankSchemaRequest};
use super::forensics::{write_failures_jsonl, ForensicFailurePacket};
use super::luna_rewriter::{diagnose_failed_scenario_packet, rewrite_scenario_branch_tree};
use super::node_runner::{execute_single_scenario_node, ExecutedNodeOutcome, NodeParentFrontier, ResidentSnapshot};
use super::{
    ProceduralTreeRunConfig, ProceduralTreeSweepReport, ScenarioEpisodeTreeReceipt,
    ScenarioNodeReceipt,
};
use crate::nursery_cmd::prewarm_qwen_slots;
use crate::worker_pool::{run_on_lab_runtime, run_with_ready_workers, worker_slot_trace_jsonl};
use anyhow::{ensure, Context, Result};
use portia_compiler::model_identity::{normalize_model_identifier, WorkerLaunchOptions};
use portia_nursery::procedural_sql::{BranchTreeConfig, NurseryDatabaseSweep, NurseryDialect, ScenarioBranchTree, WorldPartition};
use portia_runtime::{
    resolve_and_inspect_worker_cartridge, spawn_configured_worker_with_resolved,
    ResolvedWorkerCartridge, StdioQwenWorkerClient, WorkerTransport,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{self, Write};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone)]
struct ScheduledTreeEntry {
    tree: Arc<ScenarioBranchTree>,
    allowed_nodes: Option<BTreeSet<usize>>,
    canonical_intents: Arc<BTreeMap<usize, String>>,
    parents: BTreeSet<usize>,
}

/// Children are indexed once by parent. A positive beam ranks all parents at a depth
/// within this tree. Unpruned sweeps can release a parent's children immediately.
struct TreeFrontier {
    children: BTreeMap<Option<usize>, Vec<usize>>,
    beam_width: Option<usize>,
    cold_nodes: BTreeSet<usize>,
    remaining_in_beam: usize,
    candidates: Vec<(bool, usize, NodeParentFrontier)>,
}

struct ReadyNode {
    tree_index: usize,
    node_id: usize,
    parent_node_id: Option<usize>,
    parent: Arc<NodeParentFrontier>,
}

impl ReadyNode {
    fn matches_resident(&self, occupant: Option<(usize, usize)>) -> bool {
        self.parent.resident_prefix.is_some()
            && (self.parent.resident_snapshot.is_some()
                || self.parent_node_id.is_some_and(|id| occupant == Some((self.tree_index, id))))
    }
}

impl TreeFrontier {
    fn new(entry: &ScheduledTreeEntry, beam_width: Option<usize>) -> Self {
        let mut children = BTreeMap::<_, Vec<_>>::new();
        for node in &entry.tree.nodes {
            if entry
                .allowed_nodes
                .as_ref()
                .is_none_or(|ids| ids.contains(&node.node_id()))
            {
                children
                    .entry(node.parent_node_id())
                    .or_default()
                    .push(node.node_id());
            }
        }
        Self {
            children,
            beam_width: beam_width.filter(|&width| width > 0),
            cold_nodes: entry.tree.nodes.iter().filter(|node| super::node_runner::changes_session_access(&entry.tree, node))
                .map(|node| node.node_id()).collect(),
            remaining_in_beam: 0,
            candidates: Vec::new(),
        }
    }

    fn release(
        &mut self,
        tree_index: usize,
        parent_id: Option<usize>,
        parent: NodeParentFrontier,
    ) -> Vec<ReadyNode> {
        let ids = self.children.remove(&parent_id).unwrap_or_default();
        let cold_parent = ids.iter().any(|id| self.cold_nodes.contains(id)).then(|| {
            let mut cold = parent.clone();
            cold.resident_snapshot = None;
            cold.resident_prefix = None;
            cold.wire_history = Default::default();
            cold.ancestor_probes.clear();
            cold.write_ledger = None;
            Arc::new(cold)
        });
        let parent = Arc::new(parent);
        ids.into_iter()
            .map(|node_id| ReadyNode {
                tree_index,
                node_id,
                parent_node_id: parent_id,
                parent: Arc::clone(if self.cold_nodes.contains(&node_id) {
                    cold_parent.as_ref().expect("cold child has a nonresident frontier")
                } else {
                    &parent
                }),
            })
            .collect()
    }

    fn roots(&mut self, tree_index: usize) -> Vec<ReadyNode> {
        let roots = self.release(tree_index, None, NodeParentFrontier::root());
        self.remaining_in_beam = roots.len();
        roots
    }

    fn completed(
        &mut self,
        tree_index: usize,
        node_id: usize,
        passed: bool,
        state: NodeParentFrontier,
    ) -> Vec<ReadyNode> {
        let Some(width) = self.beam_width else {
            return self.release(tree_index, Some(node_id), state);
        };
        self.candidates.push((passed, node_id, state));
        self.remaining_in_beam -= 1;
        if self.remaining_in_beam > 0 {
            return Vec::new();
        }
        let mut candidates = std::mem::take(&mut self.candidates);
        candidates.sort_unstable_by_key(|(passed, id, _)| (!passed, *id));
        let mut next = Vec::new();
        for (_, id, state) in candidates.into_iter().take(width) {
            next.extend(self.release(tree_index, Some(id), state));
        }
        self.remaining_in_beam = next.len();
        next
    }
}

#[derive(Default)]
struct DepthResults {
    outstanding: usize,
    observed: usize,
    scored: usize,
    passed: usize,
    happy: usize,
    ungraded: usize,
    failures: BTreeMap<(usize, usize), ForensicFailurePacket>,
}

/// Only this tree's beam may hold a completed parent's descendants. The shared pool can
/// dispatch any other ready node as soon as a slot returns.
async fn run_ready_trees<W: Send + 'static>(
    workers: Vec<(usize, W)>,
    mut frontiers: Vec<TreeFrontier>,
    roots: VecDeque<ReadyNode>,
    execute: impl Fn(&mut W, usize, ReadyNode) -> Result<ExecutedNodeOutcome> + Send + Sync + 'static,
    mut record: impl FnMut(
        usize,
        ScenarioNodeReceipt,
        Option<ForensicFailurePacket>,
        usize,
    ) -> Result<()>,
) -> Result<()> {
    let mut first_error = None;
    run_with_ready_workers(
        workers.into_iter().map(|(slot, worker)| (slot, (worker, None))).collect(),
        roots,
        Some(|work, _, (_, occupant)| work.matches_resident(*occupant)),
        move |(worker, occupant), slot, mut work| {
            if work.parent.resident_prefix.is_some() && !work.matches_resident(*occupant) {
                Arc::make_mut(&mut work.parent).resident_prefix = None;
            }
            let tree = work.tree_index;
            let node = work.node_id;
            *occupant = None;
            let outcome = execute(worker, slot, work)?;
            if outcome.next_frontier.resident_prefix.is_some() {
                *occupant = Some((tree, node));
            }
            Ok((tree, outcome))
        },
        |_, result, ready| {
            if first_error.is_some() {
                return Ok(());
            }
            let next = result.and_then(|(tree, outcome)| {
                let receipt = outcome.receipt;
                let children = frontiers[tree].completed(
                    tree,
                    receipt.node_id,
                    receipt.verdict.is_pass(),
                    outcome.next_frontier,
                );
                record(tree, receipt, outcome.failure_packet, children.len())?;
                Ok(children)
            });
            match next {
                Ok(children) => ready.extend(children),
                Err(err) => {
                    // Stop releasing work but join active blocking tasks. They still own
                    // live database connections and snapshots from the shared postmaster.
                    ready.clear();
                    first_error = Some(err);
                }
            }
            Ok(())
        },
    )
    .await?;
    first_error.map_or(Ok(()), Err)
}

fn spawn_tree_worker_slot(
    cfg: &ProceduralTreeRunConfig,
    resolved: &ResolvedWorkerCartridge,
    slot: usize,
    total_jobs: usize,
) -> Result<StdioQwenWorkerClient> {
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
    .context("failed spawning scenario-tree worker slot")
}

fn candidate_trees(cfg: &ProceduralTreeRunConfig) -> Result<Vec<ScenarioBranchTree>> {
    if cfg.record_calibration_rollout {
        ensure!(!cfg.self_check && cfg.loaded_bank.is_some() && cfg.rewriter.is_none() && cfg.act_filter.is_none(),
            "recording requires a live worker and the stored CalibrationTrain bank");
    }
    if let Some(ref bank) = cfg.loaded_bank {
        let partition = if cfg.record_calibration_rollout { WorldPartition::CalibrationTrain } else { WorldPartition::HeldOutEval };
        ensure!(
            bank.partition == partition && bank.trees.iter().all(|tree| tree.world.partition() == partition),
            "this scenario-tree run requires {partition:?} bank and worlds (got {:?})",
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
            .filter(|tree| cfg.act_filter.is_none_or(|act| act.matches_tree(tree)))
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
        return Ok(build_act_trees_for_filter_and_channel(
            cfg.channel, act_filter, cfg.seed, cfg.blind_schema,
        ));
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

fn build_scheduled_trees(cfg: &ProceduralTreeRunConfig) -> Result<(Vec<ScheduledTreeEntry>, super::ScenarioBankIdentity, String)> {
    let mut candidates = candidate_trees(cfg)?;
    if cfg.loaded_bank.is_none() { super::bank_io::apply_bank_personas(&mut candidates)?; }
    // A filtered sweep still binds the complete input. Run-time rewrites and the
    // actual words received by the worker are retained separately in each receipt.
    let (bank_identity, realization_sha256, mut candidates) = if let Some(bank) = &cfg.loaded_bank {
        let (identity, realization) = bank.execution_identity(cfg.dialect)?;
        (identity, realization, candidates)
    } else {
        let bank = super::NurseryScenarioBankJson {
            surface: None,
        schema_version: super::NURSERY_SCENARIO_BANK_SCHEMA_V4.into(),
            partition: WorldPartition::HeldOutEval, channel: cfg.channel, seed: if cfg.act_filter == Some(crate::nursery_cmd::NurseryActFilter::Transfer) { 0 } else { cfg.seed },
            luna_seal: None, selected_prompt_surface: None, rewriter_model: None, trees: candidates, canonical_intents_by_tree: BTreeMap::new(),
        };
        let (identity, realization) = bank.execution_identity(cfg.dialect)?;
        (identity, realization, bank.trees)
    };
    // Filtering the execution does not replace the replay source. The default
    // portfolio and its saved equivalent now give the same content binding.
    if let Some(episode) = cfg.only_episode {
        candidates.retain(|tree| tree.episode_index == episode);
        ensure!(!candidates.is_empty(), "--only-episode {episode} does not exist in the selected scenario bank or act");
    }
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
            bank.prepare_tree(base_tree, allowed_nodes.as_ref(), BankSchemaRequest::for_bound_tree(cfg.blind_schema),
                cfg.rewriter.as_ref(), cfg.luna_concurrency, cfg.load_bank_path.as_deref())?
        } else if let Some(rewriter) = &cfg.rewriter {
            ensure!(base_tree.world.operational().transfer_dataset().is_none(),
                "external transfer requests are frozen and cannot be rewritten");
            rewrite_scenario_branch_tree(&base_tree, allowed_nodes.as_ref(), rewriter, cfg.luna_concurrency)?
        } else {
            (base_tree, BTreeMap::new())
        };
        let parents = tree.nodes.iter()
            .filter(|node| allowed_nodes.as_ref().is_none_or(|ids| ids.contains(&node.node_id())))
            .filter(|node| !super::node_runner::changes_session_access(&tree, node))
            .filter_map(|node| node.parent_node_id())
            .collect();
        scheduled.push(ScheduledTreeEntry {
            parents,
            tree: Arc::new(tree.for_dialect(cfg.dialect)?), allowed_nodes, canonical_intents: Arc::new(canonical),
        });
    }
    Ok((scheduled, bank_identity, realization_sha256))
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
    let (scheduled_trees, bank_identity, realization_sha256) = build_scheduled_trees(config)?;
    let database_sweep = NurseryDatabaseSweep::start(config.dialect)?;
    let max_depth = scheduled_trees
        .iter()
        .map(|e| e.tree.max_depth)
        .max()
        .unwrap_or(1);
    let total_upper_bound: usize = scheduled_trees.iter().map(|e| e.tree.nodes.len()).sum();
    let jobs = config.jobs.max(1).min(total_upper_bound.max(1));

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
    execution_config.review_bank_sha256 = Some(match config.dialect {
        NurseryDialect::Sqlite => bank_identity.bank_content_sha256.clone(),
        NurseryDialect::Postgres => realization_sha256.clone(),
    });
    let exec_cfg = Arc::new(execution_config);
    let async_trees = scheduled_trees.clone();

    let run_sweep = |progress: &super::progress::SweepProgress| {
        run_on_lab_runtime(async move {
            let (workers, frontier): (Vec<_>, _) = match spawn_resolved {
                Some(resolved) => {
                    let (slots, frontier) = prewarm_qwen_slots(
                        jobs, spawn_cfg.worker_sharing, spawn_cfg.max_batch_size,
                        spawn_cfg.launch_options.trace_jsonl.clone(), move |slot, total| {
                            spawn_tree_worker_slot(&spawn_cfg, &resolved, slot, total)
                        },
                    ).await?;
                    (slots.into_iter().map(|(slot, worker)| (slot, Some(worker))).collect(), frontier)
                }
                None => ((0..jobs).map(|slot| (slot, None)).collect(), None),
            };

            // Hash a shared installed snapshot once while retaining every worker's own measured source.
            let mut rollout_sources = BTreeMap::new();
            if exec_cfg.record_calibration_rollout {
                let mut checkpoints = BTreeMap::new();
                let mut processes = BTreeMap::<u32, super::RecordedSqlSource>::new();
                for (slot, lane) in &workers {
                    let lane = lane.as_ref().context("missing live rollout worker")?;
                    let source = lane.with_physical(|worker| -> Result<_> {
                        let entry = match processes.entry(worker.worker_pid()) {
                            std::collections::btree_map::Entry::Occupied(entry) => return Ok(entry.get().clone()),
                            std::collections::btree_map::Entry::Vacant(entry) => entry,
                        };
                        let (source, _) = super::RecordedSqlSource::acquire(worker, &mut checkpoints)?;
                        Ok(entry.insert(source).clone())
                    })?;
                    rollout_sources.insert(*slot, source);
                }
            }
            let provenance = workers
                .iter()
                .find_map(|(_, w)| {
                    w.as_ref().map(|live| {
                        let provenance = live.provenance();
                        (provenance.cartridge_path, provenance.cartridge_sha256)
                    })
                })
                .unwrap_or((None, None));

            let mut frontiers: Vec<_> = async_trees
                .iter()
                .map(|entry| TreeFrontier::new(entry, exec_cfg.beam_width))
                .collect();
            let roots: VecDeque<_> = frontiers
                .iter_mut()
                .enumerate()
                .flat_map(|(index, frontier)| frontier.roots(index))
                .collect();
            let depth_count = max_depth.clamp(1, total_upper_bound.max(1));
            let mut depths: Vec<_> = (0..depth_count).map(|_| DepthResults::default()).collect();
            depths[0].outstanding = roots.len();
            let slots = Arc::new(
                depths
                    .iter()
                    .enumerate()
                    .map(|(depth, level)| progress.wave(depth, level.outstanding))
                    .collect::<Vec<_>>(),
            );
            let worker_slots = Arc::clone(&slots);
            let worker_cfg = Arc::clone(&exec_cfg);
            let mut node_receipts_by_tree: Vec<Vec<ScenarioNodeReceipt>> =
                vec![Vec::new(); async_trees.len()];
            let mut all_failures = Vec::new();
            let mut next_summary = 0;
            let happy_key = if exec_cfg.channel.is_subagent() {
                "fully_happy_parent_agent"
            } else {
                "fully_happy_colleague"
            };
            run_ready_trees(
                workers,
                frontiers,
                roots,
                move |worker, slot, mut work| {
                    let entry = &async_trees[work.tree_index];
                    let node = &entry.tree.nodes[work.node_id];
                    let events = &worker_slots[node.depth()];
                    events.started(slot, entry.tree.episode_index, work.node_id);
                    let outcome = (|| {
                        if let Some(snapshot) = work.parent.resident_snapshot.as_ref() {
                            let forked = worker.as_ref().map(|worker| snapshot.fork(worker)).transpose()?.unwrap_or(false);
                            let parent = Arc::make_mut(&mut work.parent);
                            parent.resident_snapshot = None;
                            if forked {
                                if let Some(resident) = parent.resident_prefix.as_mut() { resident.pool_slot = slot; }
                            } else {
                                parent.resident_prefix = None;
                            }
                        }
                        let mut outcome = execute_single_scenario_node(
                            &entry.tree,
                            node,
                            entry.canonical_intents.get(&work.node_id).cloned(),
                            &work.parent,
                            &database_sweep,
                            &worker_cfg,
                            worker.as_mut().map(|w| w as &mut dyn WorkerTransport),
                            slot,
                            rollout_sources.get(&slot),
                        )?;
                        // A process-private slot can be reused in place. In the shared model, keep
                        // a parent's immutable prefix until every child has forked it.
                        if let Some(worker) = worker.as_ref().filter(|worker| worker.kv_slot() != "default") {
                            if entry.parents.contains(&work.node_id) && outcome.next_frontier.resident_prefix.is_some() {
                                outcome.next_frontier.resident_snapshot = ResidentSnapshot::save(worker, work.tree_index, work.node_id)?
                                    .map(Arc::new);
                            }
                        }
                        Ok(outcome)
                    })();
                    events.finished(slot, outcome.as_ref().ok().map(|out| &out.receipt.verdict));
                    outcome
                },
                |tree_index, receipt, failure_packet, child_count| {
                    let depth = receipt.depth;
                    let node = receipt.node_id;
                    let passed = receipt.verdict.is_pass();
                    let level = &mut depths[depth];
                    level.outstanding -= 1;
                    level.observed += 1;
                    if exec_cfg.difficulty_tiers.is_empty()
                        || is_selected(&exec_cfg, node, receipt.difficulty_tier)
                    {
                        level.scored += 1;
                        level.passed += usize::from(passed);
                        level.happy += usize::from(receipt.is_colleague_satisfied());
                        level.ungraded += usize::from(receipt.verdict.is_ungraded());
                        if let Some(packet) = failure_packet {
                            level.failures.insert((tree_index, node), packet);
                        }
                    }
                    node_receipts_by_tree[tree_index].push(receipt);
                    if child_count > 0 {
                        depths[depth + 1].outstanding += child_count;
                        slots[depth + 1].add(child_count);
                    }

                    // Publish closed depths in order without gating work on unrelated trees.
                    while next_summary < depths.len()
                        && depths[next_summary].observed > 0
                        && depths[next_summary].outstanding == 0
                    {
                        let level = &mut depths[next_summary];
                        all_failures.extend(std::mem::take(&mut level.failures).into_values());
                        if let Some(path) = &exec_cfg.failures_jsonl {
                            write_failures_jsonl(path, &all_failures)?;
                        }
                        progress.line(format!(
                            "[nursery] depth={} nodes={} passed={} {happy_key}={} failed={} ungraded={} cumulative_failures={}",
                            next_summary, level.scored, level.passed, level.happy,
                            level.scored - level.passed - level.ungraded, level.ungraded, all_failures.len(),
                        ));
                        next_summary += 1;
                    }
                    Ok(())
                },
            )
            .await?;
            for receipts in &mut node_receipts_by_tree {
                receipts.sort_unstable_by_key(|receipt| receipt.node_id);
            }

            Ok((node_receipts_by_tree, all_failures, provenance, frontier.as_ref().map(crate::FrontierBatchReceipt::from)))
        })
    };
    let (per_tree_receipts, mut retained_failures, (worker_cart_path, worker_cart_sha256), frontier_batch) =
        super::progress::observe(config.progress_file.as_deref(), run_sweep)?;

    let mut parent_kv = super::ParentKvCounts::default();
    for entry in per_tree_receipts.iter().flatten().filter_map(|node| node.kv_entry) {
        match entry {
            super::ParentKvEntry::Cold => parent_kv.cold += 1,
            super::ParentKvEntry::Resident => parent_kv.resident += 1,
            super::ParentKvEntry::Replayed => parent_kv.replayed += 1,
        }
    }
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
            domain_slug: tree.world.domain_slug().to_owned(),
            schema_trait: tree.world.schema_trait_slug(),
            table_count: tree.world.table_count(),
            columns_per_table: tree.world.columns_per_table(),
            explored_nodes: explored,
            passed_nodes: ep_passed,
            colleague_satisfied_nodes: ep_happy,
            failed_nodes: explored.saturating_sub(ep_passed + ungraded_nodes),
            ungraded_nodes,
            nodes: node_receipts,
            lineage_setup,
        });
    }

    let happy_summary_label = if config.self_check {
        "Reference responses accepted %"
    } else if config.channel.is_subagent() {
        "Fully Happy Parent Agent %"
    } else {
        "Fully Happy Colleague %"
    };
    let _ = writeln!(io::stderr().lock(), "[nursery] summary: {}",
        buckets.overall.summary(happy_summary_label, Some(&structural_scores)));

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
    Ok(ProceduralTreeSweepReport {
        schema_version: super::ReportSchemaVersion::V3,
        source_tree_shape: Some(bank_identity.source_tree_shape()),
        bank_identity: Some(bank_identity),
        dialect: config.dialect,
        realization_sha256: Some(realization_sha256),
        source_bank_sha256: None,
        channel: config.channel,
        decode_policy: (!config.self_check).then(|| config.decode_policy()),
        model_id: normalize_model_identifier(&config.model),
        cartridge_path: report_cartridge_path.or(worker_cart_path),
        cartridge_sha256: report_cartridge_sha256.or(worker_cart_sha256),
        rewriter_model: report_rewriter_model,
        prompt_surface: config.loaded_bank.as_ref().and_then(|bank| bank.selected_prompt_surface.or(bank.luna_seal.as_ref().map(|_| super::StoredPromptSurface::Luna))),
        scale_band: config.scale_band,
        act_filter: config.act_filter,
        seed: config.seed,
        jobs,
        branch_factor: config.branch_factor.clamp(1, 4),
        max_depth: config.max_depth.clamp(1, 7),
        beam_width: config.beam_width.filter(|&k| k > 0),
        self_check: config.self_check,
        elapsed_sec: started.elapsed().as_secs(),
        parent_kv: (!config.self_check).then_some(parent_kv),
        frontier_batch,
        total_episodes: episodes.len(),
        by_difficulty_tier: buckets.difficulty_buckets(),
        overall: buckets.overall,
        structural_scores: Some(structural_scores),
        by_act: buckets.by_act,
        by_act_flavor: buckets.by_act_flavor,
        by_archetype: Default::default(),
        by_schema_trait: buckets.by_schema_trait,
        by_task_kind: buckets.by_task_kind,
        by_language: buckets.by_language,
        by_depth: buckets.by_depth,
        by_lineage: buckets.by_lineage,
        episodes,
        retained_failures,
        coroner_diagnoses,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn postgres_self_check_completes_the_development_controls_and_external_portfolios() -> Result<()> {
        use crate::{execute_lab_command, LabCli};
        use clap::Parser;
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("sweep.json");
        for (act, worlds) in [("development", 4), ("controls", 5), ("transfer", 12)] {
            let cli = LabCli::try_parse_from(["portia-lab", "nursery", "--app", "sql", "--dialect", "postgres",
                "--self-check", "--act", act, "--jobs", "2", "--out-json", path.to_str().unwrap()])?;
            execute_lab_command(cli.command)?;
            let report: ProceduralTreeSweepReport = serde_json::from_slice(&std::fs::read(&path)?)?;
            assert_eq!(report.dialect, NurseryDialect::Postgres);
            assert_eq!(report.episodes.len(), worlds);
            let inventory = &report.bank_identity.as_ref().context("missing bank inventory")?.bank_inventory;
            let expected: usize = inventory.values().map(|tree| tree.nodes.len()).sum();
            assert!(expected > 0);
            assert_eq!(report.overall.nodes, expected);
            assert_eq!(report.overall.passed, expected, "{act}: {:?}", report.retained_failures.first());
            assert_eq!(report.overall.ungraded, 0);
            assert!(report.episodes.iter().flat_map(|episode| &episode.nodes).all(|node| node.lineage.unbroken()));
            if act == "transfer" {
                assert_eq!(expected, 36);
                let datasets: BTreeSet<_> = inventory.values().filter_map(|tree| tree.transfer_dataset.as_deref()).collect();
                assert_eq!(datasets, BTreeSet::from(["chinook", "sakila"]));
            }
        }
        Ok(())
    }

    fn frontier(parents: &[Option<usize>], width: Option<usize>) -> TreeFrontier {
        let mut children = BTreeMap::<_, Vec<_>>::new();
        for (node, parent) in parents.iter().enumerate() {
            children.entry(*parent).or_default().push(node);
        }
        TreeFrontier {
            children,
            beam_width: width,
            cold_nodes: BTreeSet::new(),
            remaining_in_beam: 0,
            candidates: Vec::new(),
        }
    }

    #[test]
    fn failed_room_drains_running_siblings_and_skips_queued_roots() {
        let (started, running) = mpsc::channel();
        let (release, hold) = mpsc::channel();
        let (done, completed) = mpsc::channel();
        let hold = std::sync::Mutex::new(hold);
        std::thread::scope(|scope| {
            scope.spawn(move || {
                let mut frontier = frontier(&[None, None, None], None);
                let roots = frontier.roots(0);
                let err = run_on_lab_runtime(run_ready_trees(
                    vec![(0, ()), (1, ())], vec![frontier], roots.into(),
                    move |_, _, work| {
                        started.send(work.node_id)?;
                        match work.node_id {
                            0 => anyhow::bail!("failed room"),
                            1 => {
                                hold.lock().unwrap().recv_timeout(Duration::from_secs(10))?;
                                anyhow::bail!("sibling finished")
                            }
                            _ => anyhow::bail!("queued sibling executed"),
                        }
                    },
                    |_, _, _, _| Ok(()),
                )).unwrap_err();
                done.send(err.to_string()).unwrap();
            });
            let entered: BTreeSet<_> = (0..2).map(|_| running.recv_timeout(Duration::from_secs(10)).unwrap()).collect();
            assert_eq!(entered, BTreeSet::from([0, 1]));
            assert_eq!(completed.recv_timeout(Duration::from_millis(100)), Err(mpsc::RecvTimeoutError::Timeout));
            release.send(()).unwrap();
            assert_eq!(completed.recv_timeout(Duration::from_secs(10)).unwrap(), "failed room");
            assert!(running.try_recv().is_err());
        });
    }

    #[test]
    fn fast_tree_passes_its_frontier_to_grandchild_while_slow_root_is_blocked() {
        for width in [None, Some(1)] {
            let config = ProceduralTreeRunConfig {
                self_check: true,
                episodes: 2,
                max_depth: 3,
                branch_factor: 1,
                beam_width: width,
                ..Default::default()
            };
            let (entries, _, _) = build_scheduled_trees(&config).unwrap();
            let mut frontiers: Vec<_> = entries
                .iter()
                .map(|entry| TreeFrontier::new(entry, width))
                .collect();
            let roots = frontiers
                .iter_mut()
                .enumerate()
                .flat_map(|(i, f)| f.roots(i))
                .collect();
            let (release, gate) = mpsc::channel();
            let gate = std::sync::Mutex::new(gate);
            let database_sweep = NurseryDatabaseSweep::start(config.dialect).unwrap();
            let mut completed = Vec::new();

            run_on_lab_runtime(run_ready_trees(
                vec![(0, ()), (1, ())],
                frontiers,
                roots,
                move |_, slot, work| {
                    if work.tree_index == 0 && work.node_id == 0 {
                        gate.lock().unwrap().recv_timeout(Duration::from_secs(10))?;
                    }
                    let tree = &entries[work.tree_index].tree;
                    let node = &tree.nodes[work.node_id];
                    let outcome = execute_single_scenario_node(
                        tree,
                        node,
                        None,
                        &work.parent,
                        &database_sweep,
                        &config,
                        None,
                        slot,
                        None,
                    )?;
                    if work.tree_index == 1 && node.depth() == 2 {
                        assert!(outcome.receipt.lineage.unbroken());
                        assert_eq!(outcome.receipt.inherited_history.len(), 2);
                        release.send(())?;
                    }
                    Ok(outcome)
                },
                |tree, receipt, _, _| {
                    completed.push((tree, receipt.depth));
                    Ok(())
                },
            ))
            .unwrap();
            completed.sort_unstable();
            assert_eq!(completed, [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]);
        }
    }

    #[test]
    fn beam_selects_passes_then_node_ids_independent_of_completion_order() {
        let parents = [None, None, None, None, Some(0), Some(1), Some(2), Some(3)];
        for (width, expected) in [(1, vec![5]), (2, vec![5, 7]), (3, vec![5, 7, 4])] {
            let mut frontier = frontier(&parents, Some(width));
            assert_eq!(frontier.roots(0).len(), 4);
            let mut released = Vec::new();
            for id in [3, 2, 1, 0] {
                assert!(released.is_empty());
                released =
                    frontier.completed(0, id, id == 1 || id == 3, NodeParentFrontier::root());
            }
            assert_eq!(
                released.iter().map(|node| node.node_id).collect::<Vec<_>>(),
                expected
            );
        }
    }

    #[test]
    fn serial_and_parallel_sweeps_report_the_same_ordered_lineages() {
        let config = ProceduralTreeRunConfig {
            self_check: true,
            episodes: 3,
            max_depth: 3,
            branch_factor: 2,
            beam_width: Some(1),
            jobs: 1,
            ..Default::default()
        };
        let serial = run_procedural_nursery_tree_sweep(&config).unwrap();
        let parallel =
            run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig { jobs: 3, ..config })
                .unwrap();
        assert_eq!(parallel.episodes.len(), serial.episodes.len());
        for (left, right) in serial.episodes.iter().zip(&parallel.episodes) {
            assert_eq!(left.tree_id, right.tree_id);
            assert_eq!(left.nodes.len(), right.nodes.len());
            assert!(right.nodes.windows(2).all(|w| w[0].node_id < w[1].node_id));
            for (a, b) in left.nodes.iter().zip(&right.nodes) {
                assert_eq!(
                    (a.node_id, a.lineage, &a.verdict, &a.inherited_history),
                    (b.node_id, b.lineage, &b.verdict, &b.inherited_history)
                );
            }
        }
    }
}
