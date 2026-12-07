//! Interactive SQL Flight Microscope & `CGS2` `V_pin^perp` Deflation Workflow (`Deflated@K`).
//!
//! Forks a warm SQL session prefix on `:18880`/`:18881` (or stdio worker) at `<think>`, `[MODE:`,
//! `Plan:`, or `<sql>`, runs `Deflated@K` (`K = 4..8`) whitened `CGS2` + `V_pin^perp` trajectories,
//! grades each candidate against Kripke mutant fibers at `H = 0` in `< 50 ms`, and exports
//! zero-teacher `(h_pass - h_fail)` contrastive witnesses at `k_div`.

mod continuation;
mod grading;
mod witnesses;

pub use grading::grade_sibling_candidate_h0;

use self::continuation::{complete_sibling_turn, prepare_anchor_prefix_and_opener};
use self::witnesses::extract_contrastive_witnesses;
use crate::nursery_cmd::scenario_tree::node_runner::{
    apply_node_events, changes_session_access, node_write_policy, prepare_node_prestate,
    synthesize_checkpoint_lineage_on, warm_driver_for_node,
};
use crate::nursery_cmd::{
    load_scenario_bank_json, prewarm_qwen_slots, CompactNodeTranscriptTurn,
    ProceduralTreeRunConfig, ProceduralTreeSweepReport,
};
use anyhow::{ensure, Context, Result};
use portia_compiler::discovery::sibling_cov::SiblingPairObservation;
use portia_compiler::model_identity::normalize_model_identifier;
use portia_core::exo::KvSlotId;
use portia_core::relay::protocol::{
    LayerHookPoint, QwenDeflatedSiblingsRequest, QwenDeflationArm, QwenInterventionSiteSpec,
    QwenPinSubspaceSpec, QwenSiblingTurnSpec, WhitenerArtifactRef,
};
use portia_core::{
    CartridgeBank, KvPrefillDisposition, Mode, NormalizedWireChunk, PenOwner,
    SessionInterruptReply,
};
use portia_nursery::procedural_sql::{
    NodeEvalVerdict, NurseryDatabaseSweep, NurseryDialect, OracleFailure, RoomClock,
    ScenarioBranchTree,
};
use portia_runtime::wire::{
    emit_active_replay_spans_for_turn, partition_task_prompt_prefill_spans,
    replay_wire_spans_into_worker,
};
use portia_runtime::{
    CachedTurnGrammar, CaptureRequest, EpisodeObservation, TurnDecodePolicy, WorkerTransport,
};
use portia_sql::session::{parse_sql_tool_response_wire, LiveSqlSessionDriver, ParsedSqlToolResponse};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SqlDeflateAnchor {
    Thinking,
    Mode,
    Plan,
    #[default]
    Payload,
}

#[derive(Debug, Clone)]
pub struct SqlFlightDeflateConfig {
    pub dialect: NurseryDialect,
    pub tree: ScenarioBranchTree,
    pub node_id: usize,
    pub prior_turns: Vec<CompactNodeTranscriptTurn>,
    pub anchor: SqlDeflateAnchor,
    pub baseline_thinking: String,
    pub baseline_mode: Option<Mode>,
    pub baseline_plan: String,
    pub k_siblings: usize,
    pub gamma: f64,
    pub layer: usize,
    pub stem_hi: usize,
    pub seed: u64,
    pub whitener_ref: Option<WhitenerArtifactRef>,
    pub decode_policy: TurnDecodePolicy,
    pub witness_out_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SqlSiblingGradeReceipt {
    pub lane_index: usize,
    pub is_unperturbed_reference: bool,
    pub mode: Option<Mode>,
    pub plan: String,
    pub payload: String,
    pub verdict: NodeEvalVerdict,
    pub passed: bool,
    pub grading_elapsed_us: u64,
    pub abort_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SqlContrastiveWitness {
    pub tree_id: String,
    pub node_id: usize,
    pub turn_index: usize,
    pub anchor: SqlDeflateAnchor,
    pub pass_lane: usize,
    pub fail_lane: usize,
    pub k_div: usize,
    pub pass_payload: String,
    pub fail_payload: String,
    pub delta_l2_norm: f64,
    pub observation: SiblingPairObservation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SqlFlightDeflateReport {
    pub tree_id: String,
    pub node_id: usize,
    pub turn_index: usize,
    pub anchor: SqlDeflateAnchor,
    pub pin_subspace_rank: Option<usize>,
    pub max_pin_basis_abs_cos: Option<f32>,
    pub candidates: Vec<SqlSiblingGradeReceipt>,
    pub witnesses: Vec<SqlContrastiveWitness>,
    pub witness_bundle_path: Option<PathBuf>,
}

struct SiblingSlotGuard<'a, W: WorkerTransport + ?Sized> {
    worker: &'a mut W,
    prefix: String,
}

impl<W: WorkerTransport + ?Sized> Drop for SiblingSlotGuard<'_, W> {
    fn drop(&mut self) {
        let _ = self.worker.drop_kv_slots_prefix(&self.prefix);
    }
}

#[derive(Debug, Clone)]
pub struct SqlFlightReportQuery<'a> {
    pub bank_path: &'a Path,
    pub report_path: &'a Path,
    pub episode_index: Option<usize>,
    pub node_id: Option<usize>,
    pub turn_index: Option<usize>,
    pub anchor: SqlDeflateAnchor,
    pub k_siblings: usize,
    pub gamma: f64,
    pub layer: usize,
    pub stem_hi: usize,
    pub seed: u64,
    pub decode_policy: TurnDecodePolicy,
    pub witness_out_dir: Option<PathBuf>,
}

pub(super) fn prior_turn_interrupt_reply(prior: &CompactNodeTranscriptTurn) -> SessionInterruptReply {
    if let Some(ref reply) = prior.operator_reply {
        return reply.clone();
    }
    if prior.action.mode() == Mode::Ask {
        if let Ok(ParsedSqlToolResponse::AskClarified { clarification }) =
            parse_sql_tool_response_wire(&prior.observation)
        {
            return SessionInterruptReply::ClarifyAnswer(clarification);
        }
    }
    SessionInterruptReply::ApproveWrite
}

pub fn load_flight_config_from_report(
    query: SqlFlightReportQuery<'_>,
) -> Result<SqlFlightDeflateConfig> {
    let SqlFlightReportQuery {
        bank_path,
        report_path,
        episode_index,
        node_id,
        turn_index,
        anchor,
        k_siblings,
        gamma,
        layer,
        stem_hi,
        seed,
        decode_policy,
        witness_out_dir,
    } = query;
    let bank = load_scenario_bank_json(bank_path)?;
    let report: ProceduralTreeSweepReport =
        serde_json::from_str(&std::fs::read_to_string(report_path)?)?;
    let receipt = report
        .episodes
        .iter()
        .flat_map(|ep| ep.nodes.iter())
        .find(|n| {
            episode_index.is_none_or(|e| n.episode_index == e)
                && node_id.is_none_or(|id| n.node_id == id)
                && (node_id.is_some() || !n.verdict.is_pass())
        })
        .context("no matching failed room receipt found in sweep report")?;
    let tree = bank
        .trees
        .iter()
        .find(|t| t.episode_index == receipt.episode_index)
        .context("episode_index from report missing in scenario bank")?
        .for_dialect(report.dialect)?;
    let target_turn = turn_index.unwrap_or_else(|| receipt.turns.len().saturating_sub(1));
    ensure!(
        target_turn <= receipt.turns.len(),
        "turn_index {target_turn} exceeds recorded turns ({})",
        receipt.turns.len()
    );
    let baseline = receipt.turns.get(target_turn);
    let prior_turns = receipt.turns[..target_turn.min(receipt.turns.len())].to_vec();
    Ok(SqlFlightDeflateConfig {
        dialect: report.dialect,
        tree,
        node_id: receipt.node_id,
        prior_turns,
        anchor,
        baseline_thinking: baseline.map(|t| t.thinking.clone()).unwrap_or_default(),
        baseline_mode: baseline.map(|t| t.action.mode()),
        baseline_plan: baseline.map(|t| t.plan.clone()).unwrap_or_default(),
        k_siblings,
        gamma,
        layer,
        stem_hi,
        seed,
        whitener_ref: None,
        decode_policy,
        witness_out_dir,
    })
}

pub fn run_sql_flight_deflate(
    run_cfg: &ProceduralTreeRunConfig,
    flight_cfg: &SqlFlightDeflateConfig,
) -> Result<SqlFlightDeflateReport> {
    let resolved = portia_runtime::resolve_and_inspect_worker_cartridge(
        &normalize_model_identifier(&run_cfg.model),
        &run_cfg.cartridge,
        &run_cfg.launch_options,
    )?;
    let spawn_cfg = run_cfg.clone();
    let (mut lanes, _frontier) = crate::worker_pool::run_on_lab_runtime(prewarm_qwen_slots(
        Some(1),
        1,
        run_cfg.worker_sharing,
        run_cfg.max_batch_size,
        run_cfg.launch_options.trace_jsonl.clone(),
        move |slot, total| {
            crate::nursery_cmd::scenario_tree::scheduler::spawn_tree_worker_slot(
                &spawn_cfg, &resolved, slot, total,
            )
        },
    ))?;
    let mut handle = lanes.pop().context("missing prewarmed Qwen worker slot")?.1;
    let res = run_sql_flight_deflate_on_worker(&mut handle, flight_cfg);
    handle.close_slot();
    res
}

pub fn run_sql_flight_deflate_on_worker<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    cfg: &SqlFlightDeflateConfig,
) -> Result<SqlFlightDeflateReport> {
    ensure!((1..=8).contains(&cfg.k_siblings), "k_siblings must be in 1..=8");
    let node = cfg
        .tree
        .nodes
        .iter()
        .find(|n| n.node_id() == cfg.node_id)
        .context("target node_id not found in ScenarioBranchTree")?;
    let sweep = NurseryDatabaseSweep::start(cfg.dialect)?;
    let bank_policy = worker.bank_resolution_policy();
    let cold_access = changes_session_access(&cfg.tree, node);
    let inherited = if node.depth() > 0 {
        synthesize_checkpoint_lineage_on(&cfg.tree, node.node_id(), &bank_policy, &sweep)?
    } else {
        crate::nursery_cmd::scenario_tree::node_runner::NodeParentFrontier::root()
    };
    let room_pre = if cold_access {
        prepare_node_prestate(&sweep, &cfg.tree.world, node)?
    } else if let Some(ref phys) = inherited.physical {
        phys.clone()
    } else {
        apply_node_events(
            &sweep.world(&cfg.tree.world)?,
            node,
            RoomClock::for_turn(node.node_id())?,
        )?
    };

    let setup_fork = room_pre.fork()?;
    let mut setup_driver = LiveSqlSessionDriver::open(setup_fork.target(), node_write_policy(node))?;
    let mut setup_probes = if cold_access {
        Vec::new()
    } else {
        inherited.ancestor_probes.clone()
    };
    warm_driver_for_node(&mut setup_driver, node, &mut setup_probes)?;
    if !cold_access {
        if let Some(ref ledger) = inherited.write_ledger {
            setup_driver.restore_write_ledger((**ledger).clone())?;
        }
    }
    setup_driver.set_interaction_channel(cfg.tree.channel);
    setup_driver.set_current_date(cfg.tree.world.session_date());
    let mut prior_obs_ok = Vec::with_capacity(cfg.prior_turns.len());
    for prior in &cfg.prior_turns {
        let reply = prior_turn_interrupt_reply(prior);
        let obs = setup_driver.execute_turn(prior.action.mode(), prior.action.text(), |_| {
            Ok(reply.clone())
        });
        prior_obs_ok.push(obs.is_ok());
    }
    let grammar = CachedTurnGrammar::new(&setup_driver)?;
    let socket = setup_driver.session_socket();

    let slot_prefix = format!("sql_flight_{}_{:04x}", node.node_id(), cfg.seed & 0xffff);
    let guard = SiblingSlotGuard {
        worker,
        prefix: format!("{slot_prefix}:"),
    };
    let prefix_slot = format!("{slot_prefix}:prefix");
    guard.worker.select_kv_slot(&prefix_slot);
    let disp = if cold_access || inherited.wire_history.is_empty() {
        guard.worker.reset_session()?;
        KvPrefillDisposition::ResetSessionKv
    } else {
        let _ = inherited.wire_history.restore(guard.worker, None)?;
        KvPrefillDisposition::PreserveStatefulSessionKv
    };
    let sock_opt = disp.should_reset_kv().then_some(socket);
    for planned in
        partition_task_prompt_prefill_spans(&node.user_prompt, disp, &bank_policy, sock_opt)
    {
        guard.worker.prefill(
            planned.resolved_bank,
            PenOwner::HarnessPen,
            planned.chunk,
            planned.kv_disposition,
            &CaptureRequest::none(),
        )?;
    }
    for (t_idx, (prior, &prior_is_ok)) in
        cfg.prior_turns.iter().zip(&prior_obs_ok).enumerate()
    {
        let turn_spans = emit_active_replay_spans_for_turn(
            node.depth() + t_idx,
            prior.action.mode(),
            &prior.thinking,
            &prior.plan,
            prior.action.text(),
            &bank_policy,
        );
        replay_wire_spans_into_worker(
            guard.worker,
            &turn_spans,
            KvPrefillDisposition::AppendIntraTurnKv,
        )?;
        let tool_obs_bank =
            bank_policy.resolve(CartridgeBank::tool_observation(prior_is_ok));
        guard.worker.prefill(
            tool_obs_bank,
            PenOwner::HarnessPen,
            NormalizedWireChunk::from_user_prompt_envelope(&prior.observation),
            KvPrefillDisposition::AppendIntraTurnKv,
            &CaptureRequest::none(),
        )?;
    }

    let anchor_pre =
        prepare_anchor_prefix_and_opener(guard.worker, cfg, &grammar, &bank_policy)?;
    let opener_slot = format!("{slot_prefix}:opener");
    guard.worker.select_kv_slot(&opener_slot);
    let opener_ids = guard
        .worker
        .prefill(
            anchor_pre.bank,
            PenOwner::HarnessPen,
            NormalizedWireChunk::normalize(&anchor_pre.opener_text, cfg.baseline_mode),
            KvPrefillDisposition::ResetSessionKv,
            &CaptureRequest::none(),
        )?
        .token_ids;
    ensure!(!opener_ids.is_empty(), "anchor opener tokenized to 0 tokens");

    let total_lanes = cfg.k_siblings + 1;
    let need_continuation = cfg.anchor != SqlDeflateAnchor::Payload;
    let persist_slots: Vec<Option<String>> = if need_continuation {
        (0..total_lanes)
            .map(|i| Some(format!("{slot_prefix}:sib_{i}")))
            .collect()
    } else {
        Vec::new()
    };
    let tmp_dir = tempfile::tempdir()?;
    let sidecar_path = match &cfg.witness_out_dir {
        Some(dir) => {
            std::fs::create_dir_all(dir)?;
            dir.join(format!("sql_flight_n{}_sidecar.safetensors", node.node_id()))
        }
        None => tmp_dir.path().join("sidecar.safetensors"),
    };
    let req = QwenDeflatedSiblingsRequest {
        qwen_turn: QwenSiblingTurnSpec {
            prompt_token_ids: opener_ids.clone(),
            prefix_kv_slot: Some(KvSlotId::new(&prefix_slot)),
            prefix_spans: Vec::new(),
            persist_lane_kv_slots: persist_slots,
            phase: Some(anchor_pre.phase),
            grammar_spec: anchor_pre.grammar.clone(),
            pin_subspace: Some(QwenPinSubspaceSpec::SqlUserPrompt { max_rank: None }),
            max_new_tokens: anchor_pre.max_new,
            temperature: 0.6,
            top_p: 0.95,
            min_p: 0.0,
            seed: cfg.seed,
            stop_token_ids: guard.worker.provenance().qwen_thinking_tokens().stop_ids(),
            bank: anchor_pre.bank,
            kv_slot: None,
            capture_layers: vec![cfg.layer],
            capture_residual: true,
            record_post_eos_final_forward: false,
            sidecar_safetensors_out: Some(sidecar_path.clone()),
            emit_sidecar_blob: true,
        },
        k_siblings: cfg.k_siblings,
        include_unperturbed_reference: true,
        arm: QwenDeflationArm::Deflated,
        gamma: cfg.gamma,
        intervention_site: QwenInterventionSiteSpec {
            layer: cfg.layer,
            stem_lo: 0,
            stem_hi: cfg.stem_hi.max(1),
            hook_point: LayerHookPoint::PreMlpNormalized,
        },
        whitener_ref: cfg.whitener_ref.clone(),
        basis_safetensors_out: None,
        emit_basis_blob: false,
    };
    let reply = guard.worker.generate_qwen_deflated_siblings(req)?;

    let mut candidates = Vec::with_capacity(reply.qwen_siblings.len());
    for lane in &reply.qwen_siblings {
        let turn_res = complete_sibling_turn(
            guard.worker,
            cfg,
            lane,
            &opener_ids,
            &anchor_pre,
            &grammar,
            &bank_policy,
        );
        match turn_res {
            Ok(completed) => {
                let t0 = Instant::now();
                let verdict = grade_sibling_candidate_h0(
                    &cfg.tree,
                    node,
                    &room_pre,
                    &setup_probes,
                    if cold_access {
                        None
                    } else {
                        inherited.write_ledger.as_deref()
                    },
                    &inherited.inherited_history,
                    &cfg.prior_turns,
                    &completed,
                )?;
                let elapsed_us = t0.elapsed().as_micros() as u64;
                candidates.push(SqlSiblingGradeReceipt {
                    lane_index: lane.lane_index,
                    is_unperturbed_reference: lane.is_unperturbed_reference,
                    mode: Some(completed.mode),
                    plan: completed.plan,
                    payload: completed.payload,
                    passed: verdict.is_pass(),
                    verdict,
                    grading_elapsed_us: elapsed_us,
                    abort_error: None,
                });
            }
            Err(err) => candidates.push(SqlSiblingGradeReceipt {
                lane_index: lane.lane_index,
                is_unperturbed_reference: lane.is_unperturbed_reference,
                mode: None,
                plan: String::new(),
                payload: lane.text.clone(),
                passed: false,
                verdict: NodeEvalVerdict::Failed {
                    failure: OracleFailure::Aborted(err.to_string()),
                },
                grading_elapsed_us: 0,
                abort_error: Some(err.to_string()),
            }),
        }
    }

    let sidecar_bytes = match reply.sidecar_safetensors_path.as_deref() {
        Some(p) => Some(
            std::fs::read(p)
                .with_context(|| format!("failed reading sibling sidecar {}", p.display()))?,
        ),
        None if sidecar_path.exists() => Some(
            std::fs::read(&sidecar_path).with_context(|| {
                format!("failed reading sibling sidecar {}", sidecar_path.display())
            })?,
        ),
        None => None,
    };
    let witnesses = extract_contrastive_witnesses(
        cfg,
        &reply,
        &candidates,
        sidecar_bytes.as_deref(),
    )?;
    let witness_bundle_path =
        if let (Some(dir), false) = (&cfg.witness_out_dir, witnesses.is_empty()) {
            let out_p = dir.join(format!("sql_flight_n{}_witnesses.json", node.node_id()));
            std::fs::write(&out_p, serde_json::to_string_pretty(&witnesses)?)?;
            Some(out_p)
        } else {
            None
        };

    Ok(SqlFlightDeflateReport {
        tree_id: cfg.tree.tree_id.clone(),
        node_id: cfg.node_id,
        turn_index: cfg.prior_turns.len(),
        anchor: cfg.anchor,
        pin_subspace_rank: reply.pin_subspace_rank,
        max_pin_basis_abs_cos: reply.max_pin_basis_abs_cos,
        candidates,
        witnesses,
        witness_bundle_path,
    })
}

#[cfg(test)]
mod tests;
