//! Standalone `portia-lab nursery --diagnose-failures-from <REPORT.json>` pass over stdio or
//! resident `--worker-url http://127.0.0.1:PORT`.

use super::reconstruct::reconstruct_recorded_events;
use super::{
    diagnose_failed_room_on_worker, ClaimCDiagnosisReport, ClaimCDiagnosisSummary,
    DiagnosedRoomEntry,
};
use crate::nursery_cmd::scenario_tree::forensics::{AbortKind, MidTurnAbortDiagnostic};
use crate::nursery_cmd::scenario_tree::node_runner::{
    apply_node_events, changes_session_access, effective_node_turn_budget, prepare_node_prestate,
    review, synthesize_checkpoint_lineage_on, NodeParentFrontier,
};
use crate::nursery_cmd::scenario_tree::{
    bank_io, build_act_trees_for_filter_and_channel, regrade, rubric, ProceduralTreeRunConfig,
    ProceduralTreeSweepReport, ReportSchemaVersion,
};
use anyhow::{ensure, Context, Result};
use portia_compiler::model_identity::normalize_model_identifier;
use portia_nursery::procedural_sql::{
    BranchTreeConfig, NodeEvalVerdict, NurseryDatabaseSweep, NurseryDialect, OracleFailure,
    RoomClock, ScenarioBranchTree, WorldPartition,
};
use portia_runtime::WorkerTransport;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

trait DiagnosisWorkerSource {
    fn acquire(&mut self, cfg: &ProceduralTreeRunConfig) -> Result<&mut dyn WorkerTransport>;
}

struct LazyPrewarmedSource {
    session: Option<(
        portia_runtime::SharedStdioWorkerHandle,
        Option<portia_runtime::FrontierStdioWorker>,
    )>,
}

impl DiagnosisWorkerSource for LazyPrewarmedSource {
    fn acquire(&mut self, cfg: &ProceduralTreeRunConfig) -> Result<&mut dyn WorkerTransport> {
        if self.session.is_none() {
            rubric::preflight_verify_official_sweep_judge(false, cfg.structural_only)?;
            let resolved = portia_runtime::resolve_and_inspect_worker_cartridge(
                &normalize_model_identifier(&cfg.model),
                &cfg.cartridge,
                &cfg.launch_options,
            )?;
            let spawn_cfg = cfg.clone();
            let (mut lanes, frontier) = crate::worker_pool::run_on_lab_runtime(
                crate::nursery_cmd::prewarm_qwen_slots(
                    Some(1),
                    1,
                    cfg.worker_sharing,
                    cfg.max_batch_size,
                    cfg.launch_options.trace_jsonl.clone(),
                    move |slot, total| {
                        crate::nursery_cmd::scenario_tree::scheduler::spawn_tree_worker_slot(
                            &spawn_cfg, &resolved, slot, total,
                        )
                    },
                ),
            )?;
            let worker = lanes.pop().context("missing prewarmed diagnosis worker")?.1;
            self.session = Some((worker, frontier));
        }
        Ok(&mut self.session.as_mut().expect("initialized above").0)
    }
}

#[cfg(any(test, feature = "test-support"))]
struct BorrowedWorkerSource<'a, W: WorkerTransport>(&'a mut W);

#[cfg(any(test, feature = "test-support"))]
impl<W: WorkerTransport> DiagnosisWorkerSource for BorrowedWorkerSource<'_, W> {
    fn acquire(&mut self, _cfg: &ProceduralTreeRunConfig) -> Result<&mut dyn WorkerTransport> {
        Ok(self.0)
    }
}

pub fn diagnose_failures_from_report(
    config: &ProceduralTreeRunConfig,
    report_path: &Path,
    out_diagnosis_path: Option<&Path>,
) -> Result<ClaimCDiagnosisReport> {
    let mut source = LazyPrewarmedSource { session: None };
    run_report_diagnosis(config, report_path, out_diagnosis_path, &mut source)
}

#[cfg(any(test, feature = "test-support"))]
pub fn diagnose_failures_from_report_with_worker<W: WorkerTransport>(
    config: &ProceduralTreeRunConfig,
    report_path: &Path,
    out_diagnosis_path: Option<&Path>,
    worker: &mut W,
) -> Result<ClaimCDiagnosisReport> {
    let mut source = BorrowedWorkerSource(worker);
    run_report_diagnosis(config, report_path, out_diagnosis_path, &mut source)
}

fn run_report_diagnosis(
    config: &ProceduralTreeRunConfig,
    report_path: &Path,
    out_diagnosis_path: Option<&Path>,
    worker_source: &mut dyn DiagnosisWorkerSource,
) -> Result<ClaimCDiagnosisReport> {
    config.worker_sharing.validate_endpoint(&config.worker_endpoint)?;
    let bytes = std::fs::read(report_path)
        .with_context(|| format!("reading source report {}", report_path.display()))?;
    let report: ProceduralTreeSweepReport =
        serde_json::from_slice(&bytes).context("invalid source sweep report")?;
    let source_report_sha256 = format!("{:x}", Sha256::digest(&bytes));
    drop(bytes);
    ensure!(report.schema_version == ReportSchemaVersion::V3, "--diagnose-failures-from requires a v3 SQL report");
    ensure!(report.dialect == config.dialect, "requested dialect {:?} differs from report dialect {:?}", config.dialect, report.dialect);

    let projected;
    let effective_bank = if let Some(bank) = &config.loaded_bank {
        projected = regrade::projected_report_bank(&report, bank)?;
        let bank = projected.as_ref().unwrap_or(bank);
        bank.content_identity()?.verify_report(&report, bank)?;
        Some(bank)
    } else {
        None
    };
    let source_bank_sha256 = report.source_bank_sha256.clone().or_else(|| {
        effective_bank.and_then(|b| b.content_identity().ok()).map(|id| id.bank_content_sha256)
    });

    let effective_entity_names = if !report.entity_names.is_realistic() {
        ensure!(
            config.entity_names.is_realistic() || config.entity_names == report.entity_names,
            "requested entity_names {:?} differs from report entity_names {:?}",
            config.entity_names,
            report.entity_names,
        );
        report.entity_names
    } else {
        config.entity_names
    };
    let effective_act_filter = config.act_filter.or(report.act_filter);
    let mut reconstructed_trees = BTreeMap::new();
    if effective_bank.is_none() {
        if let Some(act_filter) = effective_act_filter {
            for tree in build_act_trees_for_filter_and_channel(
                report.channel,
                act_filter,
                report.seed,
                config.blind_schema,
                effective_entity_names,
            ) {
                reconstructed_trees.insert(tree.episode_index, tree);
            }
        } else {
            for ep in &report.episodes {
                let tree = BranchTreeConfig {
                    partition: WorldPartition::HeldOutEval,
                    channel: report.channel,
                    scale_band: config.scale_band.or(report.scale_band),
                    episode_index: ep.episode_index,
                    seed: report.seed,
                    branch_factor: config.branch_factor,
                    max_depth: config.max_depth,
                    max_total_nodes: config.max_total_nodes,
                    blind_schema: config.blind_schema,
                    entity_names: effective_entity_names,
                }
                .materialize();
                reconstructed_trees.insert(ep.episode_index, tree);
            }
        }
    }
    let bank_trees: BTreeMap<usize, &ScenarioBranchTree> = effective_bank
        .map(|b| b.trees.iter().map(|t| (t.episode_index, t)).collect())
        .unwrap_or_default();

    let mut cfg = config.clone();
    cfg.channel = report.channel;
    cfg.seed = report.seed;
    cfg.entity_names = effective_entity_names;
    cfg.decode_policy_override = Some(report.decode_policy.unwrap_or_else(|| config.decode_policy()));
    let max_turns = report.max_turns.unwrap_or(config.max_turns);
    let grading_mode = rubric::GradingMode::sweep(false, cfg.structural_only);
    let mut sweep_opt: Option<NurseryDatabaseSweep> = None;
    let mut summary = ClaimCDiagnosisSummary::default();
    let mut rooms = Vec::new();

    for episode in &report.episodes {
        if cfg.only_episode.is_some_and(|only| only != episode.episode_index) {
            continue;
        }
        let failed_receipts: Vec<_> = episode
            .nodes
            .iter()
            .filter(|n| matches!(n.verdict, NodeEvalVerdict::Failed { .. }) && cfg.only_node.is_none_or(|only| only == n.node_id))
            .collect();
        if failed_receipts.is_empty() {
            continue;
        }
        let raw_tree = match bank_trees.get(&episode.episode_index) {
            Some(&t) => t.clone(),
            None => reconstructed_trees.get(&episode.episode_index).cloned().with_context(|| {
                format!("missing scenario tree for episode {}; supply --load-bank-json", episode.episode_index)
            })?,
        };
        let (mut tree, intents) = if let Some(bank) = effective_bank {
            bank.prepare_tree(raw_tree, None, bank_io::BankSchemaRequest::for_bound_tree(cfg.blind_schema), None, 1, cfg.load_bank_path.as_deref())?
        } else {
            (raw_tree, BTreeMap::new())
        };
        for rec in episode.nodes.iter().chain(&episode.lineage_setup) {
            if let Some(node_mut) = tree.nodes.get_mut(rec.node_id) {
                node_mut.user_prompt.clone_from(&rec.user_prompt);
            }
        }
        let projected_dialect;
        let physical = match cfg.dialect {
            NurseryDialect::Sqlite => &tree,
            NurseryDialect::Postgres => {
                projected_dialect = tree.for_dialect(cfg.dialect)?;
                &projected_dialect
            }
        };
        let worker = worker_source.acquire(&cfg)?;
        let bank_policy = worker.bank_resolution_policy();
        let sweep = match sweep_opt.as_mut() {
            Some(s) => s,
            None => sweep_opt.insert(NurseryDatabaseSweep::start(cfg.dialect)?),
        };
        let turn_budget = effective_node_turn_budget(max_turns, physical.world.table_count());

        for receipt in failed_receipts {
            let node = physical.nodes.get(receipt.node_id).context("failed receipt references missing node")?;
            let inherited = if node.depth() == 0 {
                NodeParentFrontier::root()
            } else {
                synthesize_checkpoint_lineage_on(physical, node.node_id(), &bank_policy, sweep)?
            };
            let cold_access = changes_session_access(physical, node);
            let pre = if cold_access {
                prepare_node_prestate(sweep, &physical.world, node)?
            } else if let Some(parent_room) = &inherited.physical {
                apply_node_events(parent_room, node, RoomClock::for_turn(node.node_id())?)?
            } else {
                prepare_node_prestate(sweep, &physical.world, node)?
            };
            let (ancestor_wire, ancestor_probes, write_ledger) = if cold_access {
                (Default::default(), Vec::new(), None)
            } else {
                (inherited.wire_history, inherited.ancestor_probes, inherited.write_ledger)
            };
            let (events, replies, socket) = reconstruct_recorded_events(
                physical, node, &pre, &ancestor_probes, write_ledger.as_deref(), &receipt.turns,
            )?;
            let abort_diag = matches!(&receipt.verdict, NodeEvalVerdict::Failed { failure: OracleFailure::Aborted(msg) } if !msg.is_empty())
                .then(|| MidTurnAbortDiagnostic {
                    abort_kind: AbortKind::SessionAbort,
                    message: String::new(),
                    in_flight_mode: None,
                    offending_payload_preview: String::new(),
                });
            let live_spans = receipt.rollout.as_ref().map_or(&[][..], |r| r.spans.as_slice());
            let settled_live_spans =
                receipt.rollout.as_ref().map_or(&[][..], |r| r.settled_spans.as_slice());
            let canonical_intent = receipt.canonical_intent.as_deref().or_else(|| intents.get(&node.node_id()).map(String::as_str));
            let ask_context = review::AskReviewContext {
                official: matches!(grading_mode, rubric::GradingMode::Official),
                bank_sha256: source_bank_sha256.as_deref(),
                canonical_intent,
            };
            let diagnosis = diagnose_failed_room_on_worker(
                physical, node, &pre, &ancestor_wire, &ancestor_probes, write_ledger.as_deref(),
                &receipt.inherited_history, socket, &events, &replies, abort_diag.as_ref(),
                live_spans, settled_live_spans, receipt.kv_entry, turn_budget,
                cfg.decode_policy(), grading_mode,
                ask_context, worker,
            )?;
            summary.record(diagnosis.fault_class);
            rooms.push(DiagnosedRoomEntry {
                episode_index: episode.episode_index,
                tree_id: physical.tree_id.clone(),
                node_id: node.node_id(),
                depth: node.depth(),
                diagnosis,
            });
        }
    }

    let out = ClaimCDiagnosisReport {
        source_report_sha256,
        source_bank_sha256,
        model_id: report.model_id,
        cartridge_sha256: report.cartridge_sha256,
        summary,
        rooms,
    };
    if let Some(path) = out_diagnosis_path {
        crate::write_json_atomic_persist(path, &out)?;
    }
    Ok(out)
}
