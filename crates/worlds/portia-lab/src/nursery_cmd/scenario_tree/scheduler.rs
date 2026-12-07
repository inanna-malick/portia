//! Dependency-ready `--jobs` worker-pool scheduler for [`super::ProceduralTreeRunConfig`].

mod gate;
use gate::CanaryFrontier;
use crate::nursery_cmd::canary_gate::{CanaryGateMode, CanarySlicePlan, select_stratified_canary_slice, select_stratified_canary_slice_where};
use super::bank_io::{
    build_act_trees_for_filter_and_channel, BankSchemaRequest,
};
use super::forensics::{write_failures_jsonl, ForensicFailurePacket};
use super::luna_rewriter::{diagnose_failed_scenario_packet, rewrite_scenario_branch_tree, SharedRewriteTransport};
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
    resolve_and_inspect_worker_cartridge, connect_qwen_worker_endpoint,
    ResolvedWorkerCartridge, PhysicalQwenWorker, WorkerTransport,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{self, Write};
use std::sync::{Arc, OnceLock};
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
    mut roots: VecDeque<ReadyNode>,
    mut gate: Option<&mut CanaryFrontier<'_>>,
    mut activate: impl FnMut() -> Result<()>,
    execute: impl Fn(&mut W, usize, ReadyNode) -> Result<ExecutedNodeOutcome> + Send + Sync + 'static,
    mut record: impl FnMut(
        usize,
        ScenarioNodeReceipt,
        Option<ForensicFailurePacket>,
        usize,
    ) -> Result<()>,
) -> Result<()> {
    if let Some(gate) = gate.as_deref_mut() {
        for root in std::mem::take(&mut roots) {
            gate.enqueue(root, &mut roots);
        }
    }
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
                let child_count = children.len();
                if let Some(gate) = gate.as_deref_mut() {
                    for child in children {
                        gate.enqueue(child, ready);
                    }
                    if gate.completed(&receipt, ready) { activate()?; }
                } else {
                    ready.extend(children);
                }
                record(tree, receipt, outcome.failure_packet, child_count)
            });
            if let Err(err) = next {
                // Join active tasks before releasing their database connections and snapshots.
                ready.clear();
                first_error = Some(err);
            }
            Ok(())
        },
    )
    .await?;
    first_error.map_or(Ok(()), Err)
}

pub(in crate::nursery_cmd) fn spawn_tree_worker_slot(
    cfg: &ProceduralTreeRunConfig,
    resolved: &ResolvedWorkerCartridge,
    slot: usize,
    total_jobs: usize,
) -> Result<PhysicalQwenWorker> {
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
    connect_qwen_worker_endpoint(
        &model,
        resolved,
        &cfg.worker_endpoint,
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
            cfg.channel,
            act_filter,
            cfg.seed,
            cfg.blind_schema,
            cfg.entity_names,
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
            entity_names: cfg.entity_names,
        }.materialize();
        out.push(base_tree);
    }
    Ok(out)
}

struct ScheduledSweep {
    trees: Vec<ScheduledTreeEntry>,
    bank_identity: super::ScenarioBankIdentity,
    realization_sha256: String,
    canary_plan: Option<CanarySlicePlan>,
    deferred_sources: BTreeMap<usize, ScenarioBranchTree>,
    live_rewriter: Option<SharedRewriteTransport>,
}

fn prepare_prompts(
    cfg: &ProceduralTreeRunConfig,
    tree: ScenarioBranchTree,
    selected: Option<&BTreeSet<usize>>,
    rewriter: Option<&SharedRewriteTransport>,
) -> Result<(ScenarioBranchTree, BTreeMap<usize, String>)> {
    if let Some(bank) = &cfg.loaded_bank {
        bank.prepare_tree(tree, selected, BankSchemaRequest::for_bound_tree(cfg.blind_schema),
            rewriter, cfg.luna_concurrency, cfg.load_bank_path.as_deref())
    } else if let Some(rewriter) = rewriter {
        ensure!(tree.world.operational().transfer_dataset().is_none(),
            "external transfer requests are frozen and cannot be rewritten");
        rewrite_scenario_branch_tree(&tree, selected, rewriter, cfg.luna_concurrency)
    } else {
        Ok((tree, BTreeMap::new()))
    }
}

fn build_scheduled_trees(cfg: &ProceduralTreeRunConfig) -> Result<ScheduledSweep> {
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
    let canary_plan = if matches!(cfg.canary_gate_mode, CanaryGateMode::Disabled) {
        None
    } else {
        ensure!(cfg.beam_width.unwrap_or(0) == 0, "beam pruning can exclude required canary rooms");
        ensure!(cfg.only_node.is_none() && cfg.only_episode.is_none() && !cfg.record_calibration_rollout,
            "canary execution requires an evaluation sweep without explicit room selection");
        Some(if cfg.difficulty_tiers.is_empty() {
            select_stratified_canary_slice(&candidates)?
        } else {
            select_stratified_canary_slice_where(&candidates, |tree, node| {
                is_selected(cfg, node.node_id(), node.difficulty_tier(&tree.world))
            })?
        })
    };
    // Sealed and already rewritten banks use their existing offline preparation path.
    let live_rewriter = cfg.rewriter.as_ref()
        .filter(|_| matches!(cfg.canary_gate_mode, CanaryGateMode::BeforeFullSweep(_))
            && cfg.loaded_bank.as_ref().is_none_or(|bank| bank.rewriter_model.is_none()))
        .map(SharedRewriteTransport::with_commission_cache);
    let mut deferred_sources = BTreeMap::new();
    let mut scheduled = Vec::new();
    for base_tree in candidates {
        if let Some(id) = cfg.only_node {
            ensure!(id < base_tree.nodes.len(),
                "--only-node {id} does not exist in episode {} ({}, {} nodes)",
                base_tree.episode_index, base_tree.tree_id, base_tree.nodes.len());
        }
        let allowed_nodes = if let (CanaryGateMode::GateOnly(_), Some(plan)) = (cfg.canary_gate_mode, &canary_plan) {
            let ids = gate::required_lineage(&base_tree, plan)?;
            if ids.is_empty() { continue; }
            Some(ids)
        } else if cfg.only_node.is_some() || !cfg.difficulty_tiers.is_empty() {
            let mut ids = BTreeSet::new();
            for node in base_tree.nodes.iter().filter(|node| is_selected(cfg, node.node_id(), node.difficulty_tier(&base_tree.world))) {
                ids.extend(base_tree.lineage_to(node.node_id())?.iter().map(|ancestor| ancestor.node_id()));
            }
            if ids.is_empty() { continue; }
            Some(ids)
        } else {
            None
        };
        let full_ids = allowed_nodes.as_ref();
        let phase = live_rewriter.as_ref().zip(canary_plan.as_ref())
            .map(|(_, plan)| gate::required_lineage(&base_tree, plan)).transpose()?;
        let initial_ids = phase.as_ref().or(full_ids);
        if phase.as_ref().is_some_and(|ids| ids.len() < full_ids.map_or(base_tree.nodes.len(), BTreeSet::len)) {
            deferred_sources.insert(scheduled.len(), base_tree.clone());
        }
        let (tree, canonical) = if initial_ids.is_some_and(BTreeSet::is_empty) {
            (base_tree, BTreeMap::new())
        } else {
            prepare_prompts(cfg, base_tree, initial_ids, live_rewriter.as_ref().or(cfg.rewriter.as_ref()))?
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
    Ok(ScheduledSweep { trees: scheduled, bank_identity, realization_sha256, canary_plan, deferred_sources, live_rewriter })
}

fn is_selected(cfg: &ProceduralTreeRunConfig, id: usize, tier: portia_nursery::EvalDifficultyTier) -> bool {
    cfg.only_node.is_none_or(|target| target == id)
        && (cfg.difficulty_tiers.is_empty() || cfg.difficulty_tiers.contains(&tier))
}

fn scores_receipt(config: &ProceduralTreeRunConfig, partial_plan: Option<&CanarySlicePlan>, room: &ScenarioNodeReceipt) -> bool {
    if let Some(plan) = partial_plan {
        plan.targets.contains_key(&(room.episode_index, room.node_id))
    } else {
        config.difficulty_tiers.is_empty() || is_selected(config, room.node_id, room.difficulty_tier)
    }
}

/// Execute the procedural $O(b^d)$ branching scenario-tree sweep across `--jobs` prewarmed
/// workers (or CPU `--self-check`), optionally rewriting prompts via `luna` / `openai`, grading
/// every explored node against shadow-SQLite, and retaining [`ForensicFailurePacket`]s.
pub fn run_procedural_nursery_tree_sweep(
    config: &ProceduralTreeRunConfig,
) -> Result<ProceduralTreeSweepReport> {
    run_procedural_nursery_tree_sweep_with_trace_preflight(config, |_, _| Ok(()))
}

pub(crate) fn run_procedural_nursery_tree_sweep_with_trace_preflight(
    config: &ProceduralTreeRunConfig,
    validate_trace: impl FnOnce(usize, Option<&std::path::Path>) -> Result<()>,
) -> Result<ProceduralTreeSweepReport> {
    config.worker_sharing.validate_endpoint(&config.worker_endpoint)?;
    let started = Instant::now();
    super::rubric::preflight_verify_official_sweep_judge(
        config.self_check,
        config.structural_only,
    )?;
    let ScheduledSweep { trees: scheduled_trees, bank_identity, realization_sha256, canary_plan, deferred_sources, live_rewriter } = build_scheduled_trees(config)?;
    let database_sweep = NurseryDatabaseSweep::start(config.dialect)?;
    let max_depth = scheduled_trees
        .iter()
        .map(|e| e.tree.max_depth)
        .max()
        .unwrap_or(1);
    let total_upper_bound: usize = scheduled_trees.iter()
        .map(|entry| entry.allowed_nodes.as_ref().map_or(entry.tree.nodes.len(), BTreeSet::len))
        .sum();
    anyhow::ensure!(config.jobs != Some(0), "worker count must be positive");
    let preflight_jobs = config.jobs.unwrap_or(1).min(total_upper_bound.max(1));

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
    if let Some(resolved) = &resolved_cartridge {
        validate_trace(preflight_jobs, resolved.resolved_path.as_deref())?;
    }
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
    let async_trees = Arc::new(scheduled_trees.clone());
    let resumed = Arc::new(OnceLock::<Vec<ScheduledTreeEntry>>::new());
    let worker_resumed = Arc::clone(&resumed);

    let plan_ref = canary_plan.as_ref();
    let gate_only = plan_ref.filter(|_| matches!(config.canary_gate_mode, CanaryGateMode::GateOnly(_)));
    let run_sweep = |progress: &super::progress::SweepProgress| {
        run_on_lab_runtime(async move {
            let (mut workers, frontier): (Vec<_>, _) = match spawn_resolved {
                Some(resolved) => {
                    let (slots, frontier) = prewarm_qwen_slots(
                        spawn_cfg.jobs, total_upper_bound, spawn_cfg.worker_sharing, spawn_cfg.max_batch_size,
                        spawn_cfg.launch_options.trace_jsonl.clone(), move |slot, total| {
                            spawn_tree_worker_slot(&spawn_cfg, &resolved, slot, total)
                        },
                    ).await?;
                    (slots.into_iter().map(|(slot, worker)| (slot, Some(worker))).collect(), frontier)
                }
                None => {
                    let jobs = spawn_cfg.jobs.unwrap_or(1).min(total_upper_bound);
                    ((0..jobs).map(|slot| (slot, None)).collect(), None)
                }
            };

            let jobs = workers.len();
            // Hash a shared installed snapshot once while retaining every worker's own measured source.
            let mut rollout_sources = BTreeMap::new();
            if exec_cfg.record_calibration_rollout {
                let mut checkpoints = BTreeMap::new();
                let mut processes = BTreeMap::<u32, super::RecordedSqlSource>::new();
                for (slot, lane) in &mut workers {
                    let lane = lane.as_mut().context("missing live rollout worker")?;
                    let pid = lane.worker_pid().context("rollout worker lacks physical PID")?;
                    let source = match processes.entry(pid) {
                        std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                        std::collections::btree_map::Entry::Vacant(entry) => {
                            let (source, _) = super::RecordedSqlSource::acquire(lane, &mut checkpoints)?;
                            entry.insert(source)
                        }
                    };
                    rollout_sources.insert(*slot, source.clone());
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
            let mut gate = plan_ref.map(|plan| CanaryFrontier::new(exec_cfg.canary_gate_mode, plan, &async_trees)).transpose()?;
            let initial_trees = Arc::clone(&async_trees);
            let mut pending = deferred_sources;
            let resumed_surfaces = Arc::clone(&worker_resumed);
            run_ready_trees(
                workers,
                frontiers,
                roots,
                gate.as_mut(),
                || {
                    if !pending.is_empty() {
                        let mut entries = initial_trees.as_ref().clone();
                        for (index, source) in std::mem::take(&mut pending) {
                            let entry = &mut entries[index];
                            let (tree, canonical) = prepare_prompts(&exec_cfg, source, entry.allowed_nodes.as_ref(), live_rewriter.as_ref())?;
                            entry.tree = Arc::new(tree.for_dialect(exec_cfg.dialect)?);
                            entry.canonical_intents = Arc::new(canonical);
                        }
                        ensure!(resumed_surfaces.set(entries).is_ok(), "canary deferred rooms already activated");
                    }
                    Ok(())
                },
                move |worker, slot, mut work| {
                    let entry = &worker_resumed.get().unwrap_or(&async_trees)[work.tree_index];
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
                    if scores_receipt(&exec_cfg, gate_only, &receipt) {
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
            let canary_receipt = gate.map(|g| g.receipt.context("canary frontier exhausted before all selected rooms completed")).transpose()?;
            for level in depths {
                all_failures.extend(level.failures.into_values());
            }
            if let (Some(plan), Some(receipt)) = (plan_ref, &canary_receipt) {
                progress.line(format!("[nursery] canary {} passed={}/{} forced_close_turns={}",
                    if receipt.passed { "passed" } else { "rejected" },
                    receipt.passed_rooms, receipt.scored_rooms, receipt.forced_close_turns));
                if !receipt.passed || matches!(exec_cfg.canary_gate_mode, CanaryGateMode::GateOnly(_)) {
                    all_failures.retain(|p| plan.targets.contains_key(&(p.episode_index, p.node_id)));
                }
            }
            for receipts in &mut node_receipts_by_tree {
                receipts.sort_unstable_by_key(|receipt| receipt.node_id);
            }

            Ok((node_receipts_by_tree, canary_receipt, all_failures, provenance, jobs, frontier.as_ref().map(crate::FrontierBatchReceipt::from)))
        })
    };
    let (per_tree_receipts, canary_gate, mut retained_failures, (worker_cart_path, worker_cart_sha256), jobs, frontier_batch) =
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
                let diag = match diagnose_failed_scenario_packet(rw, pkt) {
                    Ok(diagnosis) => diagnosis,
                    Err(err) if canary_gate.as_ref().is_some_and(|gate| !gate.passed) => {
                        let _ = writeln!(io::stderr().lock(), "[nursery] coroner failed for episode {} node {}: {err:#}", pkt.episode_index, pkt.node_id);
                        break;
                    }
                    Err(err) => return Err(err),
                };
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

    let partial_plan = canary_plan.as_ref().filter(|_| matches!(config.canary_gate_mode, CanaryGateMode::GateOnly(_))
        || canary_gate.as_ref().is_some_and(|gate| !gate.passed));
    for (entry, node_receipts) in resumed.get().unwrap_or(&scheduled_trees).iter().zip(per_tree_receipts) {
        if partial_plan.is_some() && node_receipts.is_empty() { continue; }
        let tree = &entry.tree;
        let (node_receipts, lineage_setup): (Vec<_>, Vec<_>) = node_receipts.into_iter()
            .partition(|rec| scores_receipt(config, partial_plan, rec));
        let mut ep_passed = 0usize;
        let mut ep_happy = 0usize;
        for rec in &node_receipts {
            ep_passed += usize::from(rec.verdict.is_pass());
            ep_happy += usize::from(rec.is_colleague_satisfied());
            buckets.record(rec);
        }
        structural_scores.record(tree, &node_receipts);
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
    let report_entity_names = if config.loaded_bank.is_some() {
        let mut styles = bank_identity
            .bank_inventory
            .values()
            .filter(|inv| inv.transfer_dataset.is_none())
            .map(|inv| inv.entity_names);
        match styles.next() {
            Some(first) if styles.all(|s| s == first) => first,
            _ => config.entity_names,
        }
    } else {
        config.entity_names
    };
    Ok(ProceduralTreeSweepReport {
        canary_gate,
        schema_version: super::ReportSchemaVersion::V3,
        source_tree_shape: Some(bank_identity.source_tree_shape()),
        bank_identity: Some(bank_identity),
        dialect: config.dialect,
        realization_sha256: Some(realization_sha256),
        source_bank_sha256: None,
        channel: config.channel,
        decode_policy: (!config.self_check).then(|| config.decode_policy()),
        max_turns: Some(config.max_turns),
        model_id: normalize_model_identifier(&config.model),
        cartridge_path: report_cartridge_path.or(worker_cart_path),
        cartridge_sha256: report_cartridge_sha256.or(worker_cart_sha256),
        rewriter_model: report_rewriter_model,
        prompt_surface: config.loaded_bank.as_ref().and_then(|bank| bank.selected_prompt_surface.or(bank.luna_seal.as_ref().map(|_| super::StoredPromptSurface::Luna))),
        scale_band: config.scale_band,
        act_filter: config.act_filter,
        entity_names: report_entity_names,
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
                    vec![(0, ()), (1, ())], vec![frontier], roots.into(), None, || Ok(()),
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
            let entries = build_scheduled_trees(&config).unwrap().trees;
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
                None,
                || Ok(()),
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
            jobs: Some(1),
            ..Default::default()
        };
        let serial = run_procedural_nursery_tree_sweep(&config).unwrap();
        let parallel =
            run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig { jobs: Some(3), ..config })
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

    #[test]
    fn fast_branching_tree_completes_depths_one_and_two_before_blocked_root_with_byte_deterministic_report() {
        let base = ProceduralTreeRunConfig {
            self_check: true,
            episodes: 2,
            max_depth: 3,
            branch_factor: 2,
            jobs: Some(1),
            ..Default::default()
        };
        let serial_report = run_procedural_nursery_tree_sweep(&base).unwrap();

        let entries = build_scheduled_trees(&base).unwrap().trees;
        let mut frontiers: Vec<_> = entries
            .iter()
            .map(|entry| TreeFrontier::new(entry, None))
            .collect();
        let roots = frontiers
            .iter_mut()
            .enumerate()
            .flat_map(|(i, f)| f.roots(i))
            .collect();
        let (release, gate) = mpsc::channel();
        let gate = std::sync::Mutex::new(gate);
        let fast_leaf_target = entries[1]
            .tree
            .nodes
            .iter()
            .filter(|n| n.depth() == 2)
            .count();
        let fast_leaves_seen = std::sync::atomic::AtomicUsize::new(0);
        let database_sweep = NurseryDatabaseSweep::start(base.dialect).unwrap();
        let mut completion_order = Vec::new();
        let mut receipts_by_tree: Vec<Vec<ScenarioNodeReceipt>> = vec![Vec::new(); entries.len()];

        run_on_lab_runtime(run_ready_trees(
            vec![(0, ()), (1, ()), (2, ())],
            frontiers,
            roots,
            None,
            || Ok(()),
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
                    &base,
                    None,
                    slot,
                    None,
                )?;
                if work.tree_index == 1 && node.depth() == 2 {
                    let prev = fast_leaves_seen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    if prev + 1 == fast_leaf_target {
                        release.send(())?;
                    }
                }
                Ok(outcome)
            },
            |tree, receipt, _, _| {
                completion_order.push((tree, receipt.depth, receipt.node_id));
                receipts_by_tree[tree].push(receipt);
                Ok(())
            },
        ))
        .unwrap();

        let slow_root_pos = completion_order
            .iter()
            .position(|&(tree, depth, id)| tree == 0 && depth == 0 && id == 0)
            .expect("slow root completed");
        let fast_d2_positions: Vec<_> = completion_order
            .iter()
            .enumerate()
            .filter_map(|(pos, &(tree, depth, _))| (tree == 1 && depth == 2).then_some(pos))
            .collect();
        assert_eq!(fast_d2_positions.len(), fast_leaf_target);
        assert!(
            fast_d2_positions.iter().all(|&pos| pos < slow_root_pos),
            "all depth=2 leaves of fast tree must finish before blocked sibling root: {completion_order:?}"
        );

        for receipts in &mut receipts_by_tree {
            receipts.sort_unstable_by_key(|r| r.node_id);
        }
        for (serial_ep, mut streamed_nodes) in serial_report.episodes.iter().zip(receipts_by_tree) {
            assert_eq!(serial_ep.nodes.len(), streamed_nodes.len());
            for (s, p) in serial_ep.nodes.iter().zip(&mut streamed_nodes) {
                p.elapsed_ms = s.elapsed_ms;
                p.worker_slot = s.worker_slot;
            }
            assert_eq!(
                serde_json::to_string(&serial_ep.nodes).unwrap(),
                serde_json::to_string(&streamed_nodes).unwrap(),
            );
        }
    }

    #[test]
    fn canary_before_full_runs_six_canary_rooms_then_streams_remaining_forest_with_deterministic_receipts() {
        use crate::nursery_cmd::canary_gate::CanaryThresholds;
        use crate::nursery_cmd::NurseryActFilter;

        let serial_cfg = ProceduralTreeRunConfig {
            self_check: true,
            act_filter: Some(NurseryActFilter::Development),
            canary_gate_mode: CanaryGateMode::BeforeFullSweep(CanaryThresholds::default()),
            jobs: Some(1),
            ..Default::default()
        };
        let parallel_cfg = ProceduralTreeRunConfig {
            jobs: Some(4),
            ..serial_cfg.clone()
        };
        let mut serial = run_procedural_nursery_tree_sweep(&serial_cfg).unwrap();
        let mut parallel = run_procedural_nursery_tree_sweep(&parallel_cfg).unwrap();
        assert_eq!(serial.canary_gate.as_ref().map(|g| g.passed), Some(true));
        assert_eq!(serial.canary_gate, parallel.canary_gate);

        serial.elapsed_sec = 0;
        parallel.elapsed_sec = 0;
        serial.jobs = 0;
        parallel.jobs = 0;
        for (s_ep, p_ep) in serial.episodes.iter_mut().zip(&mut parallel.episodes) {
            for (s_n, p_n) in s_ep.nodes.iter_mut().zip(&mut p_ep.nodes) {
                s_n.elapsed_ms = 0;
                p_n.elapsed_ms = 0;
                s_n.worker_slot = 0;
                p_n.worker_slot = 0;
            }
            for (s_n, p_n) in s_ep.lineage_setup.iter_mut().zip(&mut p_ep.lineage_setup) {
                s_n.elapsed_ms = 0;
                p_n.elapsed_ms = 0;
                s_n.worker_slot = 0;
                p_n.worker_slot = 0;
            }
        }
        assert_eq!(
            serde_json::to_string(&serial).unwrap(),
            serde_json::to_string(&parallel).unwrap(),
        );
    }
}
