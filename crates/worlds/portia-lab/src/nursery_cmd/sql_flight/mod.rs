//! Interactive SQL Flight Microscope & `CGS2` `V_pin^perp` Deflation Workflow (`Deflated@K`).
//!
//! Forks a warm SQL session prefix on `:18880`/`:18881` (or stdio worker) at `<think>`, `[MODE:`,
//! `Plan:`, or `<sql>`, runs `Deflated@K` (`K = 4..8`) whitened `CGS2` + `V_pin^perp` trajectories,
//! grades each candidate against Kripke mutant fibers at `H = 0` in `< 50 ms`, and exports
//! zero-teacher `(h_pass - h_fail)` contrastive witnesses at `k_div`.

use crate::nursery_cmd::scenario_tree::node_runner::{
    apply_node_events, changes_session_access, confirm_write_with_savepoint_guard,
    node_write_policy, observed_action, prepare_node_prestate, synthesize_checkpoint_lineage_on,
    warm_driver_for_node,
};
use crate::nursery_cmd::{
    load_scenario_bank_json, prewarm_qwen_slots, CompactNodeTranscriptTurn,
    ProceduralTreeRunConfig, ProceduralTreeSweepReport,
};
use anyhow::{bail, ensure, Context, Result};
use half::{bf16, f16};
use portia_compiler::discovery::sibling_cov::{
    PostDivergenceMeanPair, SiblingCapture, SiblingPairObservation, StrictPreDecisionPair,
};
use portia_compiler::model_identity::normalize_model_identifier;
use portia_core::coords::LayerIndex;
use portia_core::exo::KvSlotId;
use portia_core::relay::protocol::{
    GenerationStopReason, LayerHookPoint, QwenDeflatedSiblingsReply, QwenDeflatedSiblingsRequest,
    QwenDeflationArm, QwenInterventionSiteSpec, QwenPinSubspaceSpec, QwenSiblingLaneOutput,
    QwenSiblingTurnSpec, SiblingPairVerdictKind, WhitenerArtifactRef,
};
use portia_core::relay::{
    CompletedRelayTurn, NonEmptyLiterals, QwenTurnWireStyle, RelayMachine, RelayPhase,
    PLAN_BODY_SINGLE_LINE_LARK, POST_MODE_FRAMING, POST_THINK_MODE_OPEN_FRAMING,
    POST_THINK_TURN_OPEN_PREFILL,
};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, Mode, NormalizedWireChunk,
    PayloadGrammarAutomaton, PenOwner, PrefillSegmentKind, PriorReadState, ResultRowPresence,
    SessionInterruptReply,
};
use portia_nursery::procedural_sql::{
    evaluate_node_submission_with_reviewed_asks, EvidenceTurn, FrozenRoom, NodeEvalVerdict,
    NodeSubmission, NurseryDatabaseSweep, NurseryDialect, PublicRoomEvidence, RoomClock,
    ScenarioBranchNode, ScenarioBranchTree, TraceSteps,
};
use portia_runtime::wire::{
    emit_active_replay_spans_for_turn, partition_task_prompt_prefill_spans,
    replay_wire_spans_into_worker,
};
use portia_runtime::{
    CachedTurnGrammar, CaptureRequest, TurnDecodePolicy, WorkerTransport,
};
use portia_sql::session::{format_observation_wire_chunk, LiveSqlSessionDriver};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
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
    run_sql_flight_deflate_on_worker(&mut handle, flight_cfg)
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
        apply_node_events(&sweep.world(&cfg.tree.world)?, node, RoomClock::for_turn(node.node_id())?)?
    };

    let setup_fork = room_pre.fork()?;
    let mut setup_driver = LiveSqlSessionDriver::open(setup_fork.target(), node_write_policy(node))?;
    let mut setup_probes = if cold_access { Vec::new() } else { inherited.ancestor_probes.clone() };
    warm_driver_for_node(&mut setup_driver, node, &mut setup_probes)?;
    if !cold_access {
        if let Some(ref ledger) = inherited.write_ledger {
            setup_driver.restore_write_ledger((**ledger).clone())?;
        }
    }
    setup_driver.set_interaction_channel(cfg.tree.channel);
    setup_driver.set_current_date(cfg.tree.world.session_date());
    for prior in &cfg.prior_turns {
        let mode = prior.action.mode();
        let reply = prior.operator_reply.clone().unwrap_or(SessionInterruptReply::ApproveWrite);
        let _ = setup_driver.execute_turn(mode, prior.action.text(), |_| Ok(reply.clone()));
    }
    let grammar = CachedTurnGrammar::new(&setup_driver)?;
    let socket = setup_driver.session_socket();

    let slot_prefix = format!("sql_flight_{}_{:04x}", node.node_id(), cfg.seed & 0xffff);
    let guard = SiblingSlotGuard { worker, prefix: format!("{slot_prefix}:") };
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
    for planned in partition_task_prompt_prefill_spans(&node.user_prompt, disp, &bank_policy, sock_opt) {
        guard.worker.prefill(
            planned.resolved_bank,
            PenOwner::HarnessPen,
            planned.chunk,
            planned.kv_disposition,
            &CaptureRequest::none(),
        )?;
    }
    let tool_obs_bank = bank_policy.resolve(CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs));
    for (t_idx, prior) in cfg.prior_turns.iter().enumerate() {
        let turn_spans = emit_active_replay_spans_for_turn(
            node.depth() + t_idx,
            prior.action.mode(),
            &prior.thinking,
            &prior.plan,
            prior.action.text(),
            &bank_policy,
        );
        replay_wire_spans_into_worker(guard.worker, &turn_spans, KvPrefillDisposition::AppendIntraTurnKv)?;
        guard.worker.prefill(
            tool_obs_bank,
            PenOwner::HarnessPen,
            NormalizedWireChunk::from_user_prompt_envelope(&prior.observation),
            KvPrefillDisposition::AppendIntraTurnKv,
            &CaptureRequest::none(),
        )?;
    }

    let (anchor_phase, anchor_bank, opener_text, anchor_grammar, max_new) =
        prepare_anchor_prefix_and_opener(guard.worker, cfg, &grammar, &bank_policy)?;
    let opener_slot = format!("{slot_prefix}:opener");
    guard.worker.select_kv_slot(&opener_slot);
    let opener_ids = guard
        .worker
        .prefill(
            anchor_bank,
            PenOwner::HarnessPen,
            NormalizedWireChunk::normalize(&opener_text, cfg.baseline_mode),
            KvPrefillDisposition::ResetSessionKv,
            &CaptureRequest::none(),
        )?
        .token_ids;
    ensure!(!opener_ids.is_empty(), "anchor opener tokenized to 0 tokens");

    let total_lanes = cfg.k_siblings + 1;
    let need_continuation = cfg.anchor != SqlDeflateAnchor::Payload;
    let persist_slots: Vec<Option<String>> = if need_continuation {
        (0..total_lanes).map(|i| Some(format!("{slot_prefix}:sib_{i}"))).collect()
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
            persist_lane_kv_slots: persist_slots.clone(),
            phase: Some(anchor_phase),
            grammar_spec: anchor_grammar,
            pin_subspace: Some(QwenPinSubspaceSpec::SqlUserPrompt { max_rank: None }),
            max_new_tokens: max_new,
            temperature: 0.6,
            top_p: 0.95,
            min_p: 0.0,
            seed: cfg.seed,
            stop_token_ids: guard.worker.provenance().qwen_thinking_tokens().stop_ids(),
            bank: anchor_bank,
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
                    if cold_access { None } else { inherited.write_ledger.as_deref() },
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
                    failure: portia_nursery::procedural_sql::OracleFailure::Aborted(err.to_string()),
                },
                grading_elapsed_us: 0,
                abort_error: Some(err.to_string()),
            }),
        }
    }

    let sidecar_bytes = reply
        .sidecar_safetensors_path
        .as_deref()
        .or(Some(sidecar_path.as_path()))
        .filter(|p| p.is_file())
        .and_then(|p| std::fs::read(p).ok());
    let witnesses = extract_contrastive_witnesses(
        cfg,
        &reply,
        &candidates,
        sidecar_bytes.as_deref(),
    )?;
    let witness_bundle_path = if let (Some(dir), false) = (&cfg.witness_out_dir, witnesses.is_empty()) {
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

fn prepare_anchor_prefix_and_opener<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    cfg: &SqlFlightDeflateConfig,
    grammar: &CachedTurnGrammar,
    policy: &portia_core::relay::BankResolutionPolicy,
) -> Result<(RelayPhase, CartridgeBank, String, Option<GrammarCartridgeSpec>, usize)> {
    let think_bank = policy.resolve(CartridgeBank::ThinkingStance);
    let orient_bank = policy.resolve(CartridgeBank::OrientTrunk);
    match cfg.anchor {
        SqlDeflateAnchor::Thinking => Ok((
            RelayPhase::ThinkingBody,
            think_bank,
            POST_THINK_TURN_OPEN_PREFILL.to_string(),
            None,
            cfg.decode_policy.max_thinking_tokens.min(256),
        )),
        SqlDeflateAnchor::Mode => {
            worker.prefill(
                think_bank,
                PenOwner::PayloadPen,
                NormalizedWireChunk::normalize(
                    &format!("{POST_THINK_TURN_OPEN_PREFILL}{}</think>", cfg.baseline_thinking),
                    None,
                ),
                KvPrefillDisposition::AppendIntraTurnKv,
                &CaptureRequest::none(),
            )?;
            let mut lits = grammar.legal_modes().into_iter().map(|m| format!(" {}]", m.as_str()));
            let first = lits.next().context("no legal SQL modes")?;
            Ok((
                RelayPhase::ModeLabel,
                orient_bank,
                POST_THINK_MODE_OPEN_FRAMING.to_string(),
                Some(GrammarCartridgeSpec::LiteralSet(NonEmptyLiterals::from_nonempty(first, lits))),
                4,
            ))
        }
        SqlDeflateAnchor::Plan => {
            let mode = cfg.baseline_mode.context("Plan anchor requires baseline_mode")?;
            let plan_bank = policy.resolve(CartridgeBank::ModePlan(mode));
            worker.prefill(
                think_bank,
                PenOwner::PayloadPen,
                NormalizedWireChunk::normalize(
                    &format!("{POST_THINK_TURN_OPEN_PREFILL}{}</think>", cfg.baseline_thinking),
                    None,
                ),
                KvPrefillDisposition::AppendIntraTurnKv,
                &CaptureRequest::none(),
            )?;
            worker.prefill(
                orient_bank,
                PenOwner::RouterPen,
                NormalizedWireChunk::normalize(
                    &format!("{POST_THINK_MODE_OPEN_FRAMING} {}]", mode.as_str()),
                    Some(mode),
                ),
                KvPrefillDisposition::AppendIntraTurnKv,
                &CaptureRequest::none(),
            )?;
            Ok((
                RelayPhase::PlanBody,
                plan_bank,
                POST_MODE_FRAMING.to_string(),
                Some(GrammarCartridgeSpec::lark(PLAN_BODY_SINGLE_LINE_LARK)),
                64,
            ))
        }
        SqlDeflateAnchor::Payload => {
            let mode = cfg.baseline_mode.context("Payload anchor requires baseline_mode")?;
            ensure!(!cfg.baseline_plan.trim().is_empty(), "Payload anchor requires non-empty baseline_plan");
            let plan_bank = policy.resolve(CartridgeBank::ModePlan(mode));
            let payload_bank = policy.resolve(CartridgeBank::ModePayload(mode));
            worker.prefill(
                think_bank,
                PenOwner::PayloadPen,
                NormalizedWireChunk::normalize(
                    &format!("{POST_THINK_TURN_OPEN_PREFILL}{}</think>", cfg.baseline_thinking),
                    None,
                ),
                KvPrefillDisposition::AppendIntraTurnKv,
                &CaptureRequest::none(),
            )?;
            worker.prefill(
                orient_bank,
                PenOwner::RouterPen,
                NormalizedWireChunk::normalize(
                    &format!("{POST_THINK_MODE_OPEN_FRAMING} {}]", mode.as_str()),
                    Some(mode),
                ),
                KvPrefillDisposition::AppendIntraTurnKv,
                &CaptureRequest::none(),
            )?;
            worker.prefill(
                plan_bank,
                PenOwner::PayloadPen,
                NormalizedWireChunk::normalize(
                    &format!("{POST_MODE_FRAMING} {}\n", cfg.baseline_plan.trim()),
                    Some(mode),
                ),
                KvPrefillDisposition::AppendIntraTurnKv,
                &CaptureRequest::none(),
            )?;
            Ok((
                RelayPhase::PayloadBody,
                payload_bank,
                format!("{}\n", mode.route_tag().open_tag()),
                Some(grammar.grammar_cartridge_spec(mode)),
                cfg.decode_policy.max_payload_tokens.min(256),
            ))
        }
    }
}

fn complete_sibling_turn<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    cfg: &SqlFlightDeflateConfig,
    lane: &QwenSiblingLaneOutput,
    opener_ids: &[u32],
    grammar: &CachedTurnGrammar,
    policy: &portia_core::relay::BankResolutionPolicy,
) -> Result<CompletedRelayTurn> {
    if cfg.anchor == SqlDeflateAnchor::Payload {
        let mode = cfg.baseline_mode.context("missing baseline_mode")?;
        let close_tag = mode.route_tag().close_tag();
        let body = lane
            .text
            .trim_end()
            .strip_suffix(close_tag)
            .with_context(|| format!("sibling payload did not close with {close_tag}: {:?}", lane.text))?
            .strip_suffix('\n')
            .unwrap_or_else(|| lane.text.trim_end().strip_suffix(close_tag).unwrap())
            .to_string();
        let action = portia_core::relay::TypedTurnAction::parse_for_mode(mode, &body)?;
        return Ok(CompletedRelayTurn {
            mode,
            route: mode.route_tag(),
            thinking: cfg.baseline_thinking.clone(),
            plan: cfg.baseline_plan.clone(),
            payload: body,
            action,
            full_wire_text: lane.text.clone(),
            spans: Vec::new(),
        });
    }

    let slot = lane
        .persisted_kv_slot
        .as_deref()
        .context("non-Payload anchor requires persisted_kv_slot")?;
    worker.select_kv_slot(slot);
    let thinking_tokens = worker.provenance().qwen_thinking_tokens();
    let mut relay = RelayMachine::for_qwen_turn(
        policy.clone(),
        QwenTurnWireStyle::PostThinkDirect,
        thinking_tokens,
        portia_sql_types::lexer::sql_has_unclosed_quote,
    );
    relay.bind_legal_modes(grammar);
    let _ = relay.flush_harness_prefill(|_| opener_ids.to_vec())?;

    match cfg.anchor {
        SqlDeflateAnchor::Thinking => {
            let think_bank = relay.resolve_bank(CartridgeBank::ThinkingStance);
            match lane.stop_reason {
                GenerationStopReason::StopDelimiter => {
                    relay.step_thinking_body_span(lane.emitted_token_ids.clone(), &lane.text, None, "")?;
                }
                GenerationStopReason::StopToken { token_id } if token_id == thinking_tokens.think_close => {
                    relay.step_thinking_body_span(
                        lane.emitted_token_ids.clone(),
                        &lane.text,
                        Some(token_id),
                        "</think>",
                    )?;
                    worker.consume_token(think_bank, PenOwner::PayloadPen, token_id, &CaptureRequest::none())?;
                }
                GenerationStopReason::LengthCapCensored => {
                    relay.step_open_thinking_span(lane.emitted_token_ids.clone(), lane.text.clone())?;
                    let span = relay.force_thinking_close()?;
                    worker.consume_token(span.consumer_bank, span.pen, thinking_tokens.think_close, &CaptureRequest::none())?;
                }
                other => bail!("unexpected Thinking stop_reason {other:?}"),
            }
        }
        SqlDeflateAnchor::Mode => {
            relay.step_thinking_body_span(vec![1], &format!("{}</think>", cfg.baseline_thinking), None, "")?;
            let _ = relay.flush_harness_prefill(|_| opener_ids.to_vec())?;
            relay.step_trunk_token_under_grammar(lane.emitted_token_ids[0], &lane.text, grammar)?;
        }
        SqlDeflateAnchor::Plan => {
            let mode = cfg.baseline_mode.context("missing baseline_mode")?;
            relay.step_thinking_body_span(vec![1], &format!("{}</think>", cfg.baseline_thinking), None, "")?;
            let _ = relay.flush_harness_prefill(|_| vec![1])?;
            relay.step_trunk_token_under_grammar(1, &format!(" {}]", mode.as_str()), grammar)?;
            let _ = relay.flush_harness_prefill(|_| opener_ids.to_vec())?;
            relay.step_trunk_token_under_grammar(lane.emitted_token_ids[0], &lane.text, grammar)?;
        }
        SqlDeflateAnchor::Payload => unreachable!(),
    }

    let mut mounted_phase = None;
    let mut steps = 0usize;
    while relay.phase() != RelayPhase::TurnComplete {
        if relay.active_pen() == PenOwner::HarnessPen {
            mounted_phase = None;
            let bank = relay.active_cartridge_bank();
            let mode = relay.selected_mode();
            let mut prefill_err = None;
            let _ = relay.flush_harness_prefill(|text| {
                match worker.prefill(
                    bank,
                    PenOwner::HarnessPen,
                    NormalizedWireChunk::normalize(text, mode),
                    KvPrefillDisposition::AppendIntraTurnKv,
                    &CaptureRequest::none(),
                ) {
                    Ok(out) => out.token_ids,
                    Err(e) => {
                        prefill_err = Some(e);
                        Vec::new()
                    }
                }
            })?;
            if let Some(e) = prefill_err {
                return Err(e.into());
            }
        } else {
            steps += 1;
            ensure!(steps <= 256, "sibling tail decode exceeded 256 tokens");
            let (phase, pen) = (relay.phase(), relay.active_pen());
            let cart = relay.active_span_cartridge(grammar);
            let g_spec = (mounted_phase != Some(phase)).then(|| {
                mounted_phase = Some(phase);
                cart.grammar
            });
            let sampled = worker.sample_token(cart.weight_bank, pen, phase, None, g_spec, None)?;
            let planned = relay.plan_sampled_trunk_token_under_grammar(
                sampled.token_id,
                &sampled.token_piece,
                grammar,
            )?;
            worker.consume_token(
                planned.consume_bank,
                planned.span.pen,
                planned.span.token_ids[0],
                &CaptureRequest::none(),
            )?;
        }
    }
    Ok(relay.into_completed_turn(|_| vec![1])?)
}

#[allow(clippy::too_many_arguments)]
pub fn grade_sibling_candidate_h0(
    tree: &ScenarioBranchTree,
    node: &ScenarioBranchNode,
    room_pre: &FrozenRoom,
    ancestor_probes: &[String],
    inherited_ledger: Option<&portia_sql::session::SessionDbWriteLedger>,
    inherited_history: &[PublicRoomEvidence],
    prior_turns: &[CompactNodeTranscriptTurn],
    completed: &CompletedRelayTurn,
) -> Result<NodeEvalVerdict> {
    let child = room_pre.fork()?;
    let mut driver = LiveSqlSessionDriver::open(child.target(), node_write_policy(node))?;
    let mut probes = ancestor_probes.to_vec();
    warm_driver_for_node(&mut driver, node, &mut probes)?;
    if let Some(ledger) = inherited_ledger {
        driver.restore_write_ledger(ledger.clone())?;
    }
    driver.set_interaction_channel(tree.channel);
    driver.set_current_date(tree.world.session_date());

    let mut evidence: Vec<EvidenceTurn> = Vec::with_capacity(prior_turns.len() + 3);
    for prior in prior_turns {
        let reply = prior.operator_reply.clone().unwrap_or(SessionInterruptReply::ApproveWrite);
        let _ = driver.execute_turn(prior.action.mode(), prior.action.text(), |_| Ok(reply.clone()));
        evidence.push(prior.evidence());
    }

    let obs = if completed.mode == Mode::Write {
        let reply = if node.is_read_only() {
            SessionInterruptReply::VetoWrite
        } else {
            confirm_write_with_savepoint_guard(
                driver.backend(),
                room_pre,
                node,
                &node.operator_policy,
                driver.task_epistemic_phase().commit.has_commit(),
                &completed.payload,
            )?
        };
        driver.execute_turn(Mode::Write, &completed.payload, |_| Ok(reply.clone()))
    } else if completed.mode == Mode::Ask {
        driver.chitchat_ask_observation(prior_turns.len())
    } else {
        driver.execute_turn(completed.mode, &completed.payload, |_| {
            Ok(SessionInterruptReply::ApproveWrite)
        })
    };
    evidence.push(EvidenceTurn::from_recorded(
        observed_action(completed.mode, &completed.payload, &obs),
        format_observation_wire_chunk(&obs)?.as_str(),
    ));

    if obs.ok && completed.mode == Mode::Write && !driver.legal_modes()?.as_slice().contains(&Mode::Result) {
        if let Some(verify_read) = node.reference_steps.iter().find(|s| s.mode == Mode::Read) {
            let r_obs = driver.execute_turn(Mode::Read, &verify_read.payload, |_| {
                Ok(SessionInterruptReply::ApproveWrite)
            });
            evidence.push(EvidenceTurn::from_recorded(
                observed_action(Mode::Read, &verify_read.payload, &r_obs),
                format_observation_wire_chunk(&r_obs)?.as_str(),
            ));
        }
    }
    if obs.ok && matches!(completed.mode, Mode::Read | Mode::Write) && driver.legal_modes()?.as_slice().contains(&Mode::Result) {
        let sel = match driver.task_epistemic_phase().prior_read {
            PriorReadState::Read(ResultRowPresence::Empty) => "empty",
            _ => "rows",
        };
        let res_payload = format!("RETURN {sel}\nSummary: Verified result.");
        let res_obs = driver.execute_turn(Mode::Result, &res_payload, |_| {
            Ok(SessionInterruptReply::ApproveWrite)
        });
        evidence.push(EvidenceTurn::from_recorded(
            observed_action(Mode::Result, &res_payload, &res_obs),
            format_observation_wire_chunk(&res_obs)?.as_str(),
        ));
    }

    drop(driver);
    let post = child.freeze()?;
    Ok(evaluate_node_submission_with_reviewed_asks(
        &tree.world,
        node,
        NodeSubmission::TurnTrace {
            inherited_history,
            steps: TraceSteps::Recorded(&evidence),
            pre_state: Some(room_pre),
            post_state: Some(&post),
        },
        &tree.ancestors_of(node.node_id())?,
        &BTreeMap::new(),
    ))
}

fn extract_contrastive_witnesses(
    cfg: &SqlFlightDeflateConfig,
    reply: &QwenDeflatedSiblingsReply,
    candidates: &[SqlSiblingGradeReceipt],
    sidecar_bytes: Option<&[u8]>,
) -> Result<Vec<SqlContrastiveWitness>> {
    let Some(ref_cand) = candidates.first().filter(|c| !c.passed) else {
        return Ok(Vec::new());
    };
    let mats = sidecar_bytes.map(decode_sidecar_f64_rows).transpose()?;
    let lk = LayerIndex::new(cfg.layer);
    let mut witnesses = Vec::new();
    let mut non_ident_ord = 0usize;

    for pw in &reply.pairwise_cursors {
        let is_div = pw.verdict != SiblingPairVerdictKind::IdenticalNoDivergence && pw.k_div.is_some();
        let cur_ord = non_ident_ord;
        if is_div {
            non_ident_ord += 1;
        } else {
            continue;
        }
        if pw.lane_a != 0 {
            continue;
        }
        let Some(pass_cand) = candidates.get(pw.lane_b).filter(|c| c.passed) else {
            continue;
        };
        let k_div = pw.k_div.unwrap_or(0);
        let pre_key = format!("pre_divergence.{}", cfg.layer);
        let pe_key = format!("prompt_end.{}", cfg.layer);
        let post_key = format!("post_divergence_mean.{}", cfg.layer);
        let cursor = pw.pre_divergence_cursor.as_ref().filter(|c| c.k_div == k_div);

        let h_fail = mats
            .as_ref()
            .and_then(|m| m.get(&pre_key).and_then(|r| r.get(2 * cur_ord)).cloned())
            .or_else(|| cursor.and_then(|c| c.lane_a_layers.get(&lk)).map(|s| s.pre_mlp.clone()))
            .or_else(|| (k_div == 0).then(|| mats.as_ref()?.get(&pe_key)?.first().cloned()).flatten());
        let h_pass = mats
            .as_ref()
            .and_then(|m| m.get(&pre_key).and_then(|r| r.get(2 * cur_ord + 1)).cloned())
            .or_else(|| cursor.and_then(|c| c.lane_b_layers.get(&lk)).map(|s| s.pre_mlp.clone()))
            .or_else(|| (k_div == 0).then(|| mats.as_ref()?.get(&pe_key)?.get(pw.lane_b).cloned()).flatten());
        let (Some(h_pass), Some(h_fail)) = (h_pass, h_fail) else {
            continue;
        };
        ensure!(h_pass.len() == h_fail.len(), "mismatched witness hidden dim");
        let delta_l2_norm = h_pass
            .iter()
            .zip(&h_fail)
            .map(|(p, f)| (p - f) * (p - f))
            .sum::<f64>()
            .sqrt();
        let post_a = pw.post_divergence_span.as_ref().and_then(|sp| {
            sp.sidecar_row_range
                .and_then(|(lo, _)| mats.as_ref()?.get(&post_key)?.get(lo).cloned())
                .or_else(|| sp.mean_feature_by_layer.get(&lk).cloned())
        });
        let post_b = pw.post_divergence_span_b.as_ref().and_then(|sp| {
            sp.sidecar_row_range
                .and_then(|(lo, _)| mats.as_ref()?.get(&post_key)?.get(lo).cloned())
                .or_else(|| sp.mean_feature_by_layer.get(&lk).cloned())
        });
        let post_means = post_b.zip(post_a).map(|(positive, negative)| PostDivergenceMeanPair {
            positive,
            negative,
        });
        let observation = SiblingPairObservation {
            pair_id: format!(
                "{}:n{}:t{}:{:?}:sib{}_vs_ref0@k{k_div}",
                cfg.tree.tree_id,
                cfg.node_id,
                cfg.prior_turns.len(),
                cfg.anchor,
                pw.lane_b
            ),
            world_weight: 1.0,
            layer_idx: Some(cfg.layer),
            hook_point: Some(LayerHookPoint::PreMlpNormalized),
            capture: SiblingCapture::PreDecision(StrictPreDecisionPair {
                offset: k_div,
                positive: h_pass,
                negative: h_fail,
            }),
            post_means,
        };
        witnesses.push(SqlContrastiveWitness {
            tree_id: cfg.tree.tree_id.clone(),
            node_id: cfg.node_id,
            turn_index: cfg.prior_turns.len(),
            anchor: cfg.anchor,
            pass_lane: pw.lane_b,
            fail_lane: 0,
            k_div,
            pass_payload: pass_cand.payload.clone(),
            fail_payload: ref_cand.payload.clone(),
            delta_l2_norm,
            observation,
        });
    }
    Ok(witnesses)
}

fn decode_sidecar_f64_rows(bytes: &[u8]) -> Result<BTreeMap<String, Vec<Vec<f64>>>> {
    let st = SafeTensors::deserialize(bytes)?;
    let mut out = BTreeMap::new();
    for (name, view) in st.tensors() {
        if view.shape().len() != 2 {
            continue;
        }
        let (rows, cols) = (view.shape()[0], view.shape()[1]);
        let data = view.data();
        let flat: Vec<f64> = match view.dtype() {
            Dtype::F32 => data.chunks_exact(4).map(|c| f64::from(f32::from_le_bytes(c.try_into().unwrap()))).collect(),
            Dtype::BF16 => data.chunks_exact(2).map(|c| f64::from(bf16::from_le_bytes(c.try_into().unwrap()).to_f32())).collect(),
            Dtype::F16 => data.chunks_exact(2).map(|c| f64::from(f16::from_le_bytes(c.try_into().unwrap()).to_f32())).collect(),
            Dtype::F64 => data.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect(),
            _ => continue,
        };
        out.insert(
            name.to_string(),
            flat.chunks_exact(cols).take(rows).map(<[f64]>::to_vec).collect(),
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
