//! Replay failed rooms against fixed-seed ValueTree candidates and publish witnessed boundaries.
mod walk;

use super::{bank_io, node_runner, ProceduralTreeRunConfig, ProceduralTreeSweepReport};
use anyhow::{ensure, Context, Result};
use portia_compiler::model_identity::normalize_model_identifier;
use portia_nursery::procedural_sql::{
    NodeEvalVerdict, NurseryDatabaseSweep, NurseryDialect, RowShrinkPolicy, ScenarioBranchTree,
};
use portia_runtime::WorkerTransport;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, path::Path};
pub use walk::{CandidateEvaluation, CandidateGrade, ShrinkTargetOutcome, ShrinkTargetReport};

#[derive(Debug, Serialize)]
pub struct BoundaryTwinShrinkReport {
    pub source_report_sha256: String,
    pub source_bank_sha256: String,
    pub issued_bank_sha256: String,
    pub out_bank_sha256: Option<String>,
    pub source_max_turns: Option<usize>,
    pub max_turns: usize,
    pub prompt_surface: Option<super::StoredPromptSurface>,
    pub outcomes: Vec<ShrinkTargetReport>,
}

pub fn shrink_failures(
    config: &ProceduralTreeRunConfig,
    report_path: &Path,
    out_bank_path: &Path,
    out_report_path: Option<&Path>,
    row_policy: RowShrinkPolicy,
    max_evals: usize,
) -> Result<BoundaryTwinShrinkReport> {
    let mut session = None;
    run(
        config,
        report_path,
        out_bank_path,
        out_report_path,
        row_policy,
        max_evals,
        |tree, node, cfg, intents, report, sweep| {
            if session.is_none() {
                super::rubric::preflight_verify_official_sweep_judge(false, cfg.structural_only)?;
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
                            super::scheduler::spawn_tree_worker_slot(
                                &spawn_cfg, &resolved, slot, total,
                            )
                        },
                    ),
                )?;
                session = Some((
                    lanes.pop().context("missing prewarmed shrink worker")?.1,
                    frontier,
                ));
            }
            evaluate(
                tree,
                node,
                cfg,
                intents,
                report,
                sweep,
                &mut session.as_mut().unwrap().0,
            )
        },
    )
}

/// Scripted transports execute the same lineage, session restoration and room grader as live workers.
#[cfg(any(test, feature = "test-support"))]
pub fn shrink_failures_with_worker<W: WorkerTransport>(
    config: &ProceduralTreeRunConfig,
    report_path: &Path,
    out_bank_path: &Path,
    out_report_path: Option<&Path>,
    row_policy: RowShrinkPolicy,
    max_evals: usize,
    mut make_worker: impl FnMut(&ScenarioBranchTree, usize) -> Result<W>,
) -> Result<BoundaryTwinShrinkReport> {
    run(
        config,
        report_path,
        out_bank_path,
        out_report_path,
        row_policy,
        max_evals,
        |tree, node, cfg, intents, report, sweep| {
            evaluate(
                tree,
                node,
                cfg,
                intents,
                report,
                sweep,
                &mut make_worker(tree, node)?,
            )
        },
    )
}

fn evaluate(
    tree: &ScenarioBranchTree,
    node_id: usize,
    config: &ProceduralTreeRunConfig,
    intents: &BTreeMap<usize, String>,
    report: &ProceduralTreeSweepReport,
    sweep: &NurseryDatabaseSweep,
    worker: &mut dyn WorkerTransport,
) -> Result<CandidateEvaluation> {
    ensure!(
        report.cartridge_sha256 == worker.provenance().cartridge_sha256,
        "worker cartridge differs from source report"
    );
    let mut parent = node_runner::NodeParentFrontier::root();
    let projected;
    let physical = match config.dialect {
        NurseryDialect::Sqlite => tree,
        NurseryDialect::Postgres => {
            projected = tree.for_dialect(config.dialect)?;
            &projected
        }
    };
    for node in physical.lineage_to(node_id)? {
        let result = node_runner::execute_single_scenario_node(
            physical,
            node,
            intents.get(&node.node_id()).cloned(),
            &parent,
            sweep,
            config,
            Some(worker),
            0,
            None,
        )?;
        let infra_abort = result
            .failure_packet
            .as_ref()
            .and_then(|packet| packet.abort_diagnostic.as_ref())
            .filter(|abort| {
                matches!(
                    abort.abort_kind,
                    super::AbortKind::SessionAbort
                        | super::AbortKind::Cancelled { .. }
                        | super::AbortKind::SinglePenViolation
                        | super::AbortKind::BoundaryViolation
                )
            });
        if node.node_id() == node_id || infra_abort.is_some() {
            let verdict = result.receipt.verdict;
            return Ok(CandidateEvaluation {
                state: *tree.world.causal_state(),
                grade: if infra_abort.is_some() {
                    CandidateGrade::Inapplicable
                } else if matches!(verdict, NodeEvalVerdict::Failed { .. }) {
                    CandidateGrade::Fail
                } else if verdict.is_pass() {
                    CandidateGrade::Pass
                } else {
                    CandidateGrade::Inapplicable
                },
                invalid_reason: infra_abort.map(|abort| {
                    format!(
                        "node {} {:?}: {}",
                        node.node_id(),
                        abort.abort_kind,
                        abort.message
                    )
                }),
                modes: result
                    .receipt
                    .turns
                    .iter()
                    .map(|turn| turn.action.mode())
                    .collect(),
            });
        }
        parent = result.next_frontier;
    }
    anyhow::bail!("missing target {node_id} in materialized lineage")
}

fn run(
    config: &ProceduralTreeRunConfig,
    report_path: &Path,
    out_bank_path: &Path,
    out_report_path: Option<&Path>,
    row_policy: RowShrinkPolicy,
    max_evals: usize,
    mut evaluate: impl FnMut(
        &ScenarioBranchTree,
        usize,
        &ProceduralTreeRunConfig,
        &BTreeMap<usize, String>,
        &ProceduralTreeSweepReport,
        &NurseryDatabaseSweep,
    ) -> Result<CandidateEvaluation>,
) -> Result<BoundaryTwinShrinkReport> {
    ensure!(max_evals > 0, "shrink evaluation budget must be positive");
    config.worker_sharing.validate_endpoint(&config.worker_endpoint)?;
    let cartridge_path = match &config.cartridge {
        portia_core::CartridgeRequestSpec::ExplicitFile(path) => Some(path.as_path()),
        portia_core::CartridgeRequestSpec::AutoDefaultForModel
        | portia_core::CartridgeRequestSpec::UnpatchedBase => None,
    };
    let installed = portia_runtime::find_worker_cartridge_path(
        &config.model,
        &config.cartridge,
        &config.launch_options,
    )?;
    let model_path = Path::new(&config.model);
    let inputs: Vec<_> = [
        Some(report_path),
        config.load_bank_path.as_deref(),
        cartridge_path,
        installed.as_deref(),
        model_path.exists().then_some(model_path),
    ]
    .into_iter()
    .flatten()
    .collect();
    let outputs: Vec<_> = [
        ("--out-bank-json", Some(out_bank_path)),
        ("--out-shrink-report-json", out_report_path),
        (
            "--trace-jsonl",
            config.launch_options.trace_jsonl.as_deref(),
        ),
    ]
    .into_iter()
    .filter_map(|(flag, path)| path.map(|path| (flag, path)))
    .collect();
    crate::lab_cli::verify_shrink_paths(&inputs, &outputs)?;
    ensure!(
        !config.self_check && !config.record_calibration_rollout && config.rewriter.is_none(),
        "failure shrinking requires a live rollout on the recorded prompt surface"
    );
    let bank = config
        .loaded_bank
        .as_ref()
        .context("failure shrinking requires a loaded scenario bank")?;
    let bytes = std::fs::read(report_path)
        .with_context(|| format!("reading source report {}", report_path.display()))?;
    let report: ProceduralTreeSweepReport =
        serde_json::from_slice(&bytes).context("invalid source sweep report")?;
    let source_report_sha256 = format!("{:x}", Sha256::digest(&bytes));
    drop(bytes);
    ensure!(
        report.schema_version == super::ReportSchemaVersion::V3,
        "failure shrinking requires a v3 SQL report"
    );
    let projected = super::regrade::projected_report_bank(&report, bank)?;
    let bank = projected.as_ref().unwrap_or(bank);
    let identity = bank.content_identity()?;
    let source_bank_sha256 = report
        .source_bank_sha256
        .clone()
        .unwrap_or_else(|| identity.bank_content_sha256.clone());
    identity.verify_report(&report, bank)?;
    ensure!(
        report.dialect == config.dialect
            && report.prompt_surface
                == bank.selected_prompt_surface.or(bank
                    .luna_seal
                    .as_ref()
                    .map(|_| super::StoredPromptSurface::Luna)),
        "replay dialect or selected prompt surface differs from source report"
    );
    ensure!(
        normalize_model_identifier(&report.model_id) == normalize_model_identifier(&config.model),
        "configured model differs from source report model {}",
        report.model_id
    );
    ensure!(
        report.channel == bank.channel && config.channel == bank.channel,
        "source report or configured channel differs from bank"
    );
    let max_turns = report.max_turns.unwrap_or(config.max_turns);
    let mut cfg = ProceduralTreeRunConfig {
        dialect: config.dialect,
        channel: bank.channel,
        seed: report.seed,
        model: config.model.clone(),
        cartridge: config.cartridge.clone(),
        launch_options: config.launch_options.clone(),
        worker_endpoint: config.worker_endpoint.clone(),
        worker_sharing: config.worker_sharing,
        max_batch_size: config.max_batch_size,
        load_bank_path: config.load_bank_path.clone(),
        decode_preset: config.decode_preset,
        blind_schema: config.blind_schema,
        decode_policy_override: Some(
            report
                .decode_policy
                .unwrap_or_else(|| config.decode_policy()),
        ),
        structural_only: config.structural_only,
        ..Default::default()
    };
    let root_review_sha256 = match report.dialect {
        NurseryDialect::Sqlite => Some(identity.bank_content_sha256.clone()),
        NurseryDialect::Postgres => report.realization_sha256.clone(),
    };
    let trees: BTreeMap<_, _> = bank
        .trees
        .iter()
        .map(|tree| (tree.episode_index, tree))
        .collect();
    let mut targets = BTreeMap::new();
    for episode in &report.episodes {
        if config
            .only_episode
            .is_some_and(|id| id != episode.episode_index)
        {
            continue;
        }
        let mut failed = Vec::new();
        for node in &episode.nodes {
            if matches!(node.verdict, NodeEvalVerdict::Failed { .. })
                && config.only_node.is_none_or(|id| id == node.node_id)
            {
                failed.push(node.node_id);
            }
        }
        if !failed.is_empty() {
            failed.sort_unstable();
            targets.insert(episode.episode_index, (episode, failed));
        }
    }
    let mut arms = Vec::new();
    let mut outcomes = Vec::new();
    let mut runtime_intents = BTreeMap::new();
    // Stored rewrites retain their original seal and canonical mappings.
    let runtime_rewrite = report.rewriter_model.is_some()
        && bank.rewriter_model.is_none()
        && report.prompt_surface.is_none();
    for (ep, (episode, failed)) in targets {
        let original = trees[&ep];
        let (mut tree, mut intents) = bank.prepare_tree(
            original.clone(),
            None,
            bank_io::BankSchemaRequest::for_bound_tree(config.blind_schema),
            None,
            1,
            config.load_bank_path.as_deref(),
        )?;
        for receipt in episode.nodes.iter().chain(&episode.lineage_setup) {
            let node = &mut tree.nodes[receipt.node_id];
            if let Some(canonical) = receipt
                .canonical_intent
                .as_ref()
                .filter(|_| runtime_rewrite)
            {
                ensure!(
                    canonical == intents.get(&receipt.node_id).unwrap_or(&node.user_prompt),
                    "recorded rewrite has a different canonical request in {} node {}",
                    tree.tree_id,
                    receipt.node_id
                );
                ensure!(
                    node.public_commission_source.is_none() || node.user_prompt == receipt.user_prompt,
                    "an unsealed replacement for an authored public prompt cannot be published in {} node {}",
                    tree.tree_id,
                    receipt.node_id
                );
                intents.insert(receipt.node_id, canonical.clone());
                node.user_prompt.clone_from(&receipt.user_prompt);
            } else {
                ensure!(
                    node.user_prompt == receipt.user_prompt
                        && intents.get(&receipt.node_id) == receipt.canonical_intent.as_ref(),
                    "recorded prompt or canonical request differs from source in {} node {}",
                    tree.tree_id,
                    receipt.node_id
                );
            }
        }
        let previous_arms = arms.len();
        let root_invalid = std::cell::OnceCell::new();
        cfg.max_turns =
            node_runner::effective_node_turn_budget(max_turns, tree.world.table_count());
        for node_id in failed {
            let mut database = None;
            outcomes.push(walk::shrink_target(
                &tree,
                node_id,
                row_policy,
                walk::EvaluationLimits {
                    candidates: max_evals,
                    turns_per_room: cfg.max_turns,
                },
                &mut arms,
                |candidate| {
                    if (bank.rewriter_model.is_some() || runtime_rewrite)
                        && candidate.world.causal_state().entity_names
                            != original.world.causal_state().entity_names
                    {
                        anyhow::bail!(
                            "rewritten or Luna-sealed bank cannot rebind entity names offline"
                        );
                    }
                    let verify = || {
                        bank_io::verify_tree_sqlite_h0(
                            candidate,
                            Some(&intents),
                            bank.rewriter_model.is_some(),
                        )
                    };
                    if candidate.world.causal_state() == original.world.causal_state() {
                        match root_invalid
                            .get_or_init(|| verify().err().map(|err| format!("{err:#}")))
                        {
                            None => Ok(()),
                            Some(detail) => anyhow::bail!("{detail}"),
                        }
                    } else {
                        verify()
                    }
                },
                |candidate| {
                    // Interventions are unpublished during measurement. Only the observed root
                    // can claim the source bank's identity in an Ask review.
                    cfg.review_bank_sha256 =
                        if candidate.world.causal_state() == original.world.causal_state() {
                            root_review_sha256.clone()
                        } else {
                            None
                        };
                    let sweep = match database.as_mut() {
                        Some(sweep) => sweep,
                        None => database.insert(NurseryDatabaseSweep::start(cfg.dialect)?),
                    };
                    evaluate(candidate, node_id, &cfg, &intents, &report, sweep)
                },
            )?);
        }
        if runtime_rewrite {
            for (_, arm) in &arms[previous_arms..] {
                runtime_intents.insert(arm.tree_id.clone(), intents.clone());
            }
        }
    }
    let out_bank_sha256 = if arms.is_empty() {
        None
    } else {
        let mut twins = bank_io::boundary_twin_bank(bank, arms)?;
        if !runtime_intents.is_empty() {
            twins.rewriter_model.clone_from(&report.rewriter_model);
            twins.canonical_intents_by_tree.extend(runtime_intents);
        }
        Some(bank_io::save_verified_scenario_bank_with_digest(
            &twins,
            out_bank_path,
        )?)
    };
    let result = BoundaryTwinShrinkReport {
        source_report_sha256,
        source_bank_sha256,
        issued_bank_sha256: identity.bank_content_sha256,
        source_max_turns: report.max_turns,
        max_turns,
        prompt_surface: report.prompt_surface,
        out_bank_sha256,
        outcomes,
    };
    if let Some(path) = out_report_path {
        crate::write_json_atomic_persist(path, &result)?;
    }
    Ok(result)
}
