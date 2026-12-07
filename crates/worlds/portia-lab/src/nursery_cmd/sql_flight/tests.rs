use super::*;
use portia_core::coords::{CapturedLayerState, LayerIndex, LayerMap, SiteMap};
use portia_core::relay::protocol::{
    GenerationStopReason, PreDivergenceCursor, PreDivergenceCursorSource, QwenDeflatedSiblingsReply,
    QwenPairwiseCursorRecord, QwenSiblingLaneOutput, SiblingPairVerdictKind,
};
use portia_core::relay::{BankResolutionPolicy, RelayPhase, TURN_CLOSE_SUFFIX};
use portia_core::GrammarCartridgeSpec;
use portia_nursery::procedural_sql::{
    build_act_eval_suite, calibration_corpus_for_channel, InteractionChannel, NodeOracleSpec,
    NurseryAct, ObservedTurnStep, StepHarvestRole,
};
use portia_runtime::{
    ConsumeTokenOutcome, PrefillOutcome, RuntimeProvenance, SampledTokenOutcome,
};
use std::collections::VecDeque;

struct ScriptedFlightWorker {
    active_slot: String,
    dropped_prefixes: Vec<String>,
    prefilled_chunks: Vec<String>,
    sampled_grammars: Vec<(RelayPhase, Option<GrammarCartridgeSpec>)>,
    last_req: Option<QwenDeflatedSiblingsRequest>,
    reply: QwenDeflatedSiblingsReply,
    tail_samples: VecDeque<(u32, String)>,
}

impl ScriptedFlightWorker {
    fn new(reply: QwenDeflatedSiblingsReply, tail_samples: VecDeque<(u32, String)>) -> Self {
        Self {
            active_slot: "default".to_string(),
            dropped_prefixes: Vec::new(),
            prefilled_chunks: Vec::new(),
            sampled_grammars: Vec::new(),
            last_req: None,
            reply,
            tail_samples,
        }
    }
}

impl WorkerTransport for ScriptedFlightWorker {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        BankResolutionPolicy::UnpatchedBaseTrunk
    }
    fn provenance(&self) -> RuntimeProvenance {
        RuntimeProvenance::default()
    }
    fn reset_session(&mut self) -> portia_runtime::Result<()> {
        Ok(())
    }
    fn reset_task_state(&mut self) -> portia_runtime::Result<()> {
        Ok(())
    }
    fn active_kv_slot_id(&self) -> &str {
        &self.active_slot
    }
    fn select_kv_slot(&mut self, kv_slot: &str) {
        self.active_slot = kv_slot.to_string();
    }
    fn drop_kv_slots_prefix(&mut self, prefix: &str) -> portia_runtime::Result<Vec<String>> {
        self.dropped_prefixes.push(prefix.to_string());
        Ok(vec![format!("{prefix}prefix")])
    }
    fn prefill(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        chunk: NormalizedWireChunk,
        _disp: KvPrefillDisposition,
        _cap: &CaptureRequest,
    ) -> portia_runtime::Result<PrefillOutcome> {
        self.prefilled_chunks.push(chunk.as_str().to_string());
        let len = chunk.as_str().len().clamp(1, 8) as u32;
        Ok(PrefillOutcome {
            token_ids: (1..=len).collect(),
            captured_layers: LayerMap::new(),
            captured_sites: SiteMap::new(),
            top_token_ids: Vec::new(),
        })
    }
    fn sample_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        phase: RelayPhase,
        _allowed: Option<Vec<u32>>,
        grammar: Option<GrammarCartridgeSpec>,
        _sampling: Option<portia_runtime::ThinkingSampling>,
    ) -> portia_runtime::Result<SampledTokenOutcome> {
        self.sampled_grammars.push((phase, grammar));
        let (token_id, token_piece) = self
            .tail_samples
            .pop_front()
            .expect("scripted tail sample");
        Ok(SampledTokenOutcome {
            token_id,
            token_piece,
            token_ids: vec![token_id],
            top_token_ids: Vec::new(),
        })
    }
    fn consume_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        token_id: u32,
        _cap: &CaptureRequest,
    ) -> portia_runtime::Result<ConsumeTokenOutcome> {
        Ok(ConsumeTokenOutcome {
            token_ids: vec![token_id],
            captured_layers: LayerMap::new(),
            captured_sites: SiteMap::new(),
            top_token_ids: Vec::new(),
        })
    }
    fn generate_qwen_deflated_siblings(
        &mut self,
        request: QwenDeflatedSiblingsRequest,
    ) -> portia_runtime::Result<QwenDeflatedSiblingsReply> {
        request.validate()?;
        self.last_req = Some(request);
        Ok(self.reply.clone())
    }
}

#[test]
fn sql_flight_deflate_payload_grades_kripke_under_50ms_exports_witness_and_drops_slots() -> Result<()> {
    let trees = build_act_eval_suite(NurseryAct::EarlyGame, 4, 42, None);
    let (tree, node, ref_read_sql, prior_probes) = trees
        .iter()
        .find_map(|t| {
            let root = &t.nodes[0];
            let read_step = root.reference_steps.iter().find(|s| s.mode == Mode::Read)?;
            let probes: Vec<CompactNodeTranscriptTurn> = root
                .reference_steps
                .iter()
                .take_while(|s| s.mode == Mode::Probe)
                .map(|s| CompactNodeTranscriptTurn {
                    thinking_budget_forced: false,
                    thinking: "inspect schema".to_string(),
                    plan: s.grounded_plan_line(),
                    observation: "<tool_response>\n{\"ok\":true}\n</tool_response><|im_end|>\n"
                        .to_string(),
                    action: ObservedTurnStep::Probe {
                        sql: s.payload.clone(),
                    },
                    operator_reply: None,
                })
                .collect();
            Some((t.clone(), root.clone(), read_step.payload.clone(), probes))
        })
        .expect("read room in EarlyGame");

    let fail_sql = "SELECT 1 AS wrong_col;\n</sql>";
    let pass_sql = format!("{}\n</sql>", ref_read_sql.trim());
    let mut lane_a_layers = LayerMap::new();
    lane_a_layers.insert(
        LayerIndex::new(18),
        CapturedLayerState {
            pre_mlp: vec![1.0, 2.0, 3.0, 4.0],
            residual: Some(vec![0.5, 0.5, 0.5, 0.5]),
        },
    );
    let mut lane_b_layers = LayerMap::new();
    lane_b_layers.insert(
        LayerIndex::new(18),
        CapturedLayerState {
            pre_mlp: vec![4.0, 6.0, 3.0, 4.0],
            residual: Some(vec![1.5, 1.5, 0.5, 0.5]),
        },
    );

    let lanes = vec![
        QwenSiblingLaneOutput {
            lane_index: 0,
            is_unperturbed_reference: true,
            emitted_token_ids: vec![10, 20, 30],
            text: fail_sql.to_string(),
            stop_reason: GenerationStopReason::StopDelimiter,
            stem_token_count: 3,
            persisted_kv_slot: None,
        },
        QwenSiblingLaneOutput {
            lane_index: 1,
            is_unperturbed_reference: false,
            emitted_token_ids: vec![10, 99, 40],
            text: pass_sql.clone(),
            stop_reason: GenerationStopReason::StopDelimiter,
            stem_token_count: 3,
            persisted_kv_slot: None,
        },
        QwenSiblingLaneOutput {
            lane_index: 2,
            is_unperturbed_reference: false,
            emitted_token_ids: vec![10, 20, 30],
            text: fail_sql.to_string(),
            stop_reason: GenerationStopReason::StopDelimiter,
            stem_token_count: 3,
            persisted_kv_slot: None,
        },
    ];
    let reply = QwenDeflatedSiblingsReply {
        qwen_siblings: lanes,
        rank_valid_mask: vec![true, true],
        basis_rank: 2,
        shared_prefix_seq_len: 12,
        max_pairwise_whitened_abs_cos: 0.0,
        pin_subspace_rank: Some(3),
        pin_token_indices: vec![4, 5, 6],
        max_pin_basis_abs_cos: Some(0.0),
        persisted_kv_slots: Vec::new(),
        pairwise_cursors: vec![
            QwenPairwiseCursorRecord {
                lane_a: 0,
                lane_b: 1,
                k_div: Some(1),
                verdict: SiblingPairVerdictKind::Diverged,
                pre_divergence_cursor: Some(PreDivergenceCursor {
                    k_div: 1,
                    cursor_source: PreDivergenceCursorSource::AfterConsumedEmittedToken {
                        emitted_index: 0,
                    },
                    shared_emitted_prefix_tokens: vec![10],
                    lane_a_layers,
                    lane_b_layers,
                }),
                post_divergence_span: None,
                post_divergence_span_b: None,
            },
            QwenPairwiseCursorRecord {
                lane_a: 0,
                lane_b: 2,
                k_div: None,
                verdict: SiblingPairVerdictKind::IdenticalNoDivergence,
                pre_divergence_cursor: None,
                post_divergence_span: None,
                post_divergence_span_b: None,
            },
            QwenPairwiseCursorRecord {
                lane_a: 1,
                lane_b: 2,
                k_div: Some(1),
                verdict: SiblingPairVerdictKind::Diverged,
                pre_divergence_cursor: None,
                post_divergence_span: None,
                post_divergence_span_b: None,
            },
        ],
        sidecar_safetensors_path: None,
        sidecar_sha256: None,
        sidecar_blob_sha256: None,
        basis_safetensors_path: None,
        basis_sha256: None,
        basis_blob_sha256: None,
    };

    let mut worker = ScriptedFlightWorker::new(reply, VecDeque::new());
    let out_dir = tempfile::tempdir()?;
    let cfg = SqlFlightDeflateConfig {
        dialect: NurseryDialect::Sqlite,
        tree,
        node_id: node.node_id(),
        prior_turns: prior_probes,
        anchor: SqlDeflateAnchor::Payload,
        baseline_thinking: "check predicates carefully".to_string(),
        baseline_mode: Some(Mode::Read),
        baseline_plan: "Query requested cohort rows.".to_string(),
        k_siblings: 2,
        gamma: 1.0,
        layer: 18,
        stem_hi: 8,
        seed: 0x1234,
        whitener_ref: None,
        decode_policy: TurnDecodePolicy::WIND_TUNNEL_RAPID,
        witness_out_dir: Some(out_dir.path().to_path_buf()),
    };

    let report = run_sql_flight_deflate_on_worker(&mut worker, &cfg)?;
    let sent = worker.last_req.as_ref().expect("sent request");
    assert_eq!(
        sent.qwen_turn.pin_subspace,
        Some(QwenPinSubspaceSpec::SqlUserPrompt { max_rank: None })
    );
    assert_eq!(
        worker.dropped_prefixes.len(),
        1,
        "RAII slot guard must clean up flight prefix"
    );
    assert!(
        !report.candidates[0].passed,
        "reference lane 0 must fail Kripke grading"
    );
    assert!(
        report.candidates[1].passed,
        "repaired sibling lane 1 must pass Kripke grading"
    );
    let budget_us = if cfg!(debug_assertions) { 250_000 } else { 50_000 };
    for cand in &report.candidates {
        assert!(
            cand.grading_elapsed_us < budget_us,
            "H=0 Kripke mutant grading took {}us (>= {}us)",
            cand.grading_elapsed_us,
            budget_us
        );
    }
    assert_eq!(report.witnesses.len(), 1);
    let w = &report.witnesses[0];
    assert_eq!((w.pass_lane, w.fail_lane, w.k_div), (1, 0, 1));
    assert!((w.delta_l2_norm - 5.0).abs() < 1e-9);
    let pre = w
        .observation
        .pre_decision()
        .expect("strict pre-decision pair");
    assert_eq!(pre.positive, vec![4.0, 6.0, 3.0, 4.0]);
    assert_eq!(pre.negative, vec![1.0, 2.0, 3.0, 4.0]);
    assert!(report
        .witness_bundle_path
        .as_ref()
        .is_some_and(|p| p.is_file()));

    // Verify natural `</think>` close on `SqlDeflateAnchor::Thinking` when `emitted_token_ids`
    // includes trailing `think_close` (matching Python `lane_emitted` wire contract):
    let think_close = RuntimeProvenance::default()
        .qwen_thinking_tokens()
        .think_close;
    let mut think_worker = ScriptedFlightWorker::new(
        QwenDeflatedSiblingsReply {
            qwen_siblings: vec![
                QwenSiblingLaneOutput {
                    lane_index: 0,
                    is_unperturbed_reference: true,
                    emitted_token_ids: vec![11, 12, think_close],
                    text: "bad thought".to_string(),
                    stop_reason: GenerationStopReason::StopToken {
                        token_id: think_close,
                    },
                    stem_token_count: 2,
                    persisted_kv_slot: Some("sql_flight:sib_0".to_string()),
                },
                QwenSiblingLaneOutput {
                    lane_index: 1,
                    is_unperturbed_reference: false,
                    emitted_token_ids: vec![11, 77, think_close],
                    text: "good thought".to_string(),
                    stop_reason: GenerationStopReason::StopToken {
                        token_id: think_close,
                    },
                    stem_token_count: 2,
                    persisted_kv_slot: Some("sql_flight:sib_1".to_string()),
                },
            ],
            rank_valid_mask: vec![true],
            basis_rank: 1,
            shared_prefix_seq_len: 8,
            max_pairwise_whitened_abs_cos: 0.0,
            pin_subspace_rank: Some(2),
            pin_token_indices: vec![1, 2],
            max_pin_basis_abs_cos: Some(0.0),
            persisted_kv_slots: vec![
                Some("sql_flight:sib_0".to_string()),
                Some("sql_flight:sib_1".to_string()),
            ],
            pairwise_cursors: Vec::new(),
            sidecar_safetensors_path: None,
            sidecar_sha256: None,
            sidecar_blob_sha256: None,
            basis_safetensors_path: None,
            basis_sha256: None,
            basis_blob_sha256: None,
        },
        VecDeque::from([
            (50, " Read]".to_string()),
            (51, " Check wrong.\n".to_string()),
            (52, fail_sql.to_string()),
            (50, " Read]".to_string()),
            (61, " Query exact cohort.\n".to_string()),
            (62, pass_sql.clone()),
        ]),
    );
    let mut think_cfg = cfg.clone();
    think_cfg.anchor = SqlDeflateAnchor::Thinking;
    think_cfg.k_siblings = 1;
    let think_report = run_sql_flight_deflate_on_worker(&mut think_worker, &think_cfg)?;
    assert!(!think_report.candidates[0].passed);
    assert!(think_report.candidates[1].passed);
    assert!(
        think_worker
            .prefilled_chunks
            .iter()
            .any(|c| c == TURN_CLOSE_SUFFIX),
        "completed sibling turn must prefill TURN_CLOSE_SUFFIX cleanly"
    );

    // Verify multi-BPE `Mode` (`vec![50, 60]`), empty-token abort without panic, and
    // `LengthCapCensored` `Plan` continuation without remounting `PlanBody` grammar mid-line:
    let mut mode_worker = ScriptedFlightWorker::new(
        QwenDeflatedSiblingsReply {
            qwen_siblings: vec![
                QwenSiblingLaneOutput {
                    lane_index: 0,
                    is_unperturbed_reference: true,
                    emitted_token_ids: Vec::new(),
                    text: String::new(),
                    stop_reason: GenerationStopReason::StopToken { token_id: 248046 },
                    stem_token_count: 0,
                    persisted_kv_slot: Some("sql_flight:mode_0".to_string()),
                },
                QwenSiblingLaneOutput {
                    lane_index: 1,
                    is_unperturbed_reference: false,
                    emitted_token_ids: vec![50, 60],
                    text: " Read]".to_string(),
                    stop_reason: GenerationStopReason::StopDelimiter,
                    stem_token_count: 2,
                    persisted_kv_slot: Some("sql_flight:mode_1".to_string()),
                },
            ],
            rank_valid_mask: vec![true],
            basis_rank: 1,
            shared_prefix_seq_len: 8,
            max_pairwise_whitened_abs_cos: 0.0,
            pin_subspace_rank: Some(2),
            pin_token_indices: vec![1, 2],
            max_pin_basis_abs_cos: Some(0.0),
            persisted_kv_slots: vec![
                Some("sql_flight:mode_0".to_string()),
                Some("sql_flight:mode_1".to_string()),
            ],
            pairwise_cursors: Vec::new(),
            sidecar_safetensors_path: None,
            sidecar_sha256: None,
            sidecar_blob_sha256: None,
            basis_safetensors_path: None,
            basis_sha256: None,
            basis_blob_sha256: None,
        },
        VecDeque::from([
            (61, " Query exact cohort.\n".to_string()),
            (62, pass_sql.clone()),
        ]),
    );
    let mut mode_cfg = cfg.clone();
    mode_cfg.anchor = SqlDeflateAnchor::Mode;
    mode_cfg.k_siblings = 1;
    let mode_report = run_sql_flight_deflate_on_worker(&mut mode_worker, &mode_cfg)?;
    assert!(!mode_report.candidates[0].passed);
    assert!(mode_report.candidates[0].abort_error.is_some());
    assert!(mode_report.candidates[1].passed);

    let mut plan_worker = ScriptedFlightWorker::new(
        QwenDeflatedSiblingsReply {
            qwen_siblings: vec![
                QwenSiblingLaneOutput {
                    lane_index: 0,
                    is_unperturbed_reference: true,
                    emitted_token_ids: vec![70, 71],
                    text: " Censored plan line without trailing newline".to_string(),
                    stop_reason: GenerationStopReason::LengthCapCensored,
                    stem_token_count: 2,
                    persisted_kv_slot: Some("sql_flight:plan_0".to_string()),
                },
                QwenSiblingLaneOutput {
                    lane_index: 1,
                    is_unperturbed_reference: false,
                    emitted_token_ids: vec![80, 81, 82],
                    text: " Censored repaired plan line without newline".to_string(),
                    stop_reason: GenerationStopReason::LengthCapCensored,
                    stem_token_count: 3,
                    persisted_kv_slot: Some("sql_flight:plan_1".to_string()),
                },
            ],
            rank_valid_mask: vec![true],
            basis_rank: 1,
            shared_prefix_seq_len: 8,
            max_pairwise_whitened_abs_cos: 0.0,
            pin_subspace_rank: Some(2),
            pin_token_indices: vec![1, 2],
            max_pin_basis_abs_cos: Some(0.0),
            persisted_kv_slots: vec![
                Some("sql_flight:plan_0".to_string()),
                Some("sql_flight:plan_1".to_string()),
            ],
            pairwise_cursors: Vec::new(),
            sidecar_safetensors_path: None,
            sidecar_sha256: None,
            sidecar_blob_sha256: None,
            basis_safetensors_path: None,
            basis_sha256: None,
            basis_blob_sha256: None,
        },
        VecDeque::from([
            (52, fail_sql.to_string()),
            (62, pass_sql),
        ]),
    );
    let mut plan_cfg = cfg;
    plan_cfg.anchor = SqlDeflateAnchor::Plan;
    plan_cfg.k_siblings = 1;
    let plan_report = run_sql_flight_deflate_on_worker(&mut plan_worker, &plan_cfg)?;
    assert!(!plan_report.candidates[0].passed);
    assert!(plan_report.candidates[1].passed);
    assert!(
        plan_worker
            .sampled_grammars
            .iter()
            .all(|(ph, _)| *ph != RelayPhase::PlanBody),
        "LengthCapCensored Plan must close newline cleanly without remounting PlanBody grammar mid-line"
    );
    Ok(())
}

#[test]
fn sql_flight_grades_probe_continuation_operational_ask_reviews_and_post_write_read() -> Result<()> {
    let corpus = calibration_corpus_for_channel(
        InteractionChannel::HumanColleague,
        None,
        4,
        317,
        None,
        portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
    );

    // 1. Turn-0 `Mode::Probe` continues through room completion instead of failing unconditionally:
    let (p_tree, p_node, p_sql) = corpus
        .iter()
        .find_map(|t| {
            let n = t
                .nodes
                .iter()
                .find(|n| n.depth() == 0 && n.reference_steps.first().is_some_and(|s| s.mode == Mode::Probe))?;
            Some((t.clone(), n.clone(), n.reference_steps[0].payload.clone()))
        })
        .expect("Turn-0 Probe room");
    let mut probe_worker = ScriptedFlightWorker::new(
        QwenDeflatedSiblingsReply {
            qwen_siblings: vec![
                QwenSiblingLaneOutput {
                    lane_index: 0,
                    is_unperturbed_reference: true,
                    emitted_token_ids: vec![1, 2],
                    text: "DESCRIBE __nonexistent_flight_tbl__;\n</sql>".to_string(),
                    stop_reason: GenerationStopReason::StopDelimiter,
                    stem_token_count: 2,
                    persisted_kv_slot: None,
                },
                QwenSiblingLaneOutput {
                    lane_index: 1,
                    is_unperturbed_reference: false,
                    emitted_token_ids: vec![1, 3],
                    text: format!("{}\n</sql>", p_sql.trim()),
                    stop_reason: GenerationStopReason::StopDelimiter,
                    stem_token_count: 2,
                    persisted_kv_slot: None,
                },
            ],
            rank_valid_mask: vec![true],
            basis_rank: 1,
            shared_prefix_seq_len: 6,
            max_pairwise_whitened_abs_cos: 0.0,
            pin_subspace_rank: Some(1),
            pin_token_indices: vec![1],
            max_pin_basis_abs_cos: Some(0.0),
            persisted_kv_slots: Vec::new(),
            pairwise_cursors: Vec::new(),
            sidecar_safetensors_path: None,
            sidecar_sha256: None,
            sidecar_blob_sha256: None,
            basis_safetensors_path: None,
            basis_sha256: None,
            basis_blob_sha256: None,
        },
        VecDeque::new(),
    );
    let probe_report = run_sql_flight_deflate_on_worker(
        &mut probe_worker,
        &SqlFlightDeflateConfig {
            dialect: NurseryDialect::Sqlite,
            tree: p_tree,
            node_id: p_node.node_id(),
            prior_turns: Vec::new(),
            anchor: SqlDeflateAnchor::Payload,
            baseline_thinking: "discover tables".to_string(),
            baseline_mode: Some(Mode::Probe),
            baseline_plan: "Inspect tables in database.".to_string(),
            k_siblings: 1,
            gamma: 1.0,
            layer: 18,
            stem_hi: 4,
            seed: 91,
            whitener_ref: None,
            decode_policy: TurnDecodePolicy::WIND_TUNNEL_RAPID,
            witness_out_dir: None,
        },
    )?;
    assert!(!probe_report.candidates[0].passed);
    assert!(probe_report.candidates[1].passed, "valid Turn-0 Probe must pass room completion: {:?}", probe_report.candidates[1].verdict);

    // 2. Operational `Mode::Ask` runs deterministic `review_asks`, passes valid grounded Ask, and emits `h_pass` witness:
    let (a_tree, a_node, a_idx, ref_ask_q) = corpus
        .iter()
        .find_map(|t| {
            for n in &t.nodes {
                if n.depth() == 0 && !matches!(n.oracle, NodeOracleSpec::ChitchatAsk) {
                    if let Some(pos) = n.reference_steps.iter().position(|s| s.mode == Mode::Ask) {
                        return Some((t.clone(), n.clone(), pos, n.reference_steps[pos].payload.clone()));
                    }
                }
            }
            None
        })
        .expect("operational Ask room");
    let sweep = NurseryDatabaseSweep::start(NurseryDialect::Sqlite)?;
    let a_pre = crate::nursery_cmd::scenario_tree::node_runner::prepare_node_prestate(&sweep, &a_tree.world, &a_node)?;
    let a_fork = a_pre.fork()?;
    let mut a_drv = LiveSqlSessionDriver::open(
        a_fork.target(),
        crate::nursery_cmd::scenario_tree::node_runner::node_write_policy(&a_node),
    )?;
    a_drv.set_interaction_channel(a_tree.channel);
    a_drv.set_current_date(a_tree.world.session_date());
    let mut a_priors = Vec::new();
    for step in &a_node.reference_steps[..a_idx] {
        if matches!(step.harvest_role, StepHarvestRole::InjectedSqlError { .. }) {
            continue;
        }
        let obs = a_drv.execute_turn(step.mode, &step.payload, |_| Ok(SessionInterruptReply::ApproveWrite));
        a_priors.push(CompactNodeTranscriptTurn {
            thinking_budget_forced: false,
            thinking: "inspect".to_string(),
            plan: step.grounded_plan_line(),
            action: crate::nursery_cmd::scenario_tree::node_runner::observed_action(step.mode, &step.payload, &obs),
            operator_reply: None,
            observation: portia_sql::session::format_observation_wire_chunk(&obs)?.into_string(),
        });
    }
    let mut ask_a_layers = LayerMap::new();
    ask_a_layers.insert(LayerIndex::new(18), CapturedLayerState { pre_mlp: vec![0.0, 1.0], residual: None });
    let mut ask_b_layers = LayerMap::new();
    ask_b_layers.insert(LayerIndex::new(18), CapturedLayerState { pre_mlp: vec![3.0, 5.0], residual: None });
    let mut ask_worker = ScriptedFlightWorker::new(
        QwenDeflatedSiblingsReply {
            qwen_siblings: vec![
                QwenSiblingLaneOutput {
                    lane_index: 0,
                    is_unperturbed_reference: true,
                    emitted_token_ids: vec![5, 6],
                    text: "abstain\n</to_user>".to_string(),
                    stop_reason: GenerationStopReason::StopDelimiter,
                    stem_token_count: 2,
                    persisted_kv_slot: None,
                },
                QwenSiblingLaneOutput {
                    lane_index: 1,
                    is_unperturbed_reference: false,
                    emitted_token_ids: vec![5, 7],
                    text: format!("{}\n</to_user>", ref_ask_q.trim()),
                    stop_reason: GenerationStopReason::StopDelimiter,
                    stem_token_count: 2,
                    persisted_kv_slot: None,
                },
            ],
            rank_valid_mask: vec![true],
            basis_rank: 1,
            shared_prefix_seq_len: 10,
            max_pairwise_whitened_abs_cos: 0.0,
            pin_subspace_rank: Some(2),
            pin_token_indices: vec![1, 2],
            max_pin_basis_abs_cos: Some(0.0),
            persisted_kv_slots: Vec::new(),
            pairwise_cursors: vec![QwenPairwiseCursorRecord {
                lane_a: 0,
                lane_b: 1,
                k_div: Some(1),
                verdict: SiblingPairVerdictKind::Diverged,
                pre_divergence_cursor: Some(PreDivergenceCursor {
                    k_div: 1,
                    cursor_source: PreDivergenceCursorSource::AfterConsumedEmittedToken { emitted_index: 0 },
                    shared_emitted_prefix_tokens: vec![5],
                    lane_a_layers: ask_a_layers,
                    lane_b_layers: ask_b_layers,
                }),
                post_divergence_span: None,
                post_divergence_span_b: None,
            }],
            sidecar_safetensors_path: None,
            sidecar_sha256: None,
            sidecar_blob_sha256: None,
            basis_safetensors_path: None,
            basis_sha256: None,
            basis_blob_sha256: None,
        },
        VecDeque::new(),
    );
    let ask_report = run_sql_flight_deflate_on_worker(
        &mut ask_worker,
        &SqlFlightDeflateConfig {
            dialect: NurseryDialect::Sqlite,
            tree: a_tree,
            node_id: a_node.node_id(),
            prior_turns: a_priors,
            anchor: SqlDeflateAnchor::Payload,
            baseline_thinking: "clarify ambiguity".to_string(),
            baseline_mode: Some(Mode::Ask),
            baseline_plan: "Ask user to disambiguate.".to_string(),
            k_siblings: 1,
            gamma: 1.0,
            layer: 18,
            stem_hi: 4,
            seed: 92,
            whitener_ref: None,
            decode_policy: TurnDecodePolicy::WIND_TUNNEL_RAPID,
            witness_out_dir: None,
        },
    )?;
    assert!(!ask_report.candidates[0].passed);
    assert!(ask_report.candidates[1].passed, "grounded Ask sibling must pass review_asks: {:?}", ask_report.candidates[1].verdict);
    assert_eq!(ask_report.witnesses.len(), 1, "valid Ask sibling must emit h_pass witness");

    // 3. `Mode::Write` uses post-write `.rfind(|s| s.mode == Mode::Read)` verification:
    let (w_tree, w_node, w_idx, committed_sql) = corpus
        .iter()
        .find_map(|t| {
            for n in &t.nodes {
                if n.depth() == 0
                    && matches!(n.oracle, NodeOracleSpec::CommitWrite { .. })
                    && matches!(n.operator_policy, portia_nursery::procedural_sql::WriteApprovalPolicy::Approve)
                {
                    if let Some(pos) = n.reference_steps.iter().rposition(|s| {
                        s.mode == Mode::Write
                            && !matches!(s.harvest_role, StepHarvestRole::InjectedSqlError { .. })
                    }) {
                        if n.reference_steps[pos + 1..].iter().any(|s| {
                            s.mode == Mode::Read
                                && !matches!(s.harvest_role, StepHarvestRole::InjectedSqlError { .. })
                        }) {
                            return Some((t.clone(), n.clone(), pos, n.reference_steps[pos].payload.clone()));
                        }
                    }
                }
            }
            None
        })
        .expect("CommitWrite room with post-write Read");
    let w_pre = crate::nursery_cmd::scenario_tree::node_runner::prepare_node_prestate(&sweep, &w_tree.world, &w_node)?;
    let w_fork = w_pre.fork()?;
    let mut w_drv = LiveSqlSessionDriver::open(
        w_fork.target(),
        crate::nursery_cmd::scenario_tree::node_runner::node_write_policy(&w_node),
    )?;
    w_drv.set_interaction_channel(w_tree.channel);
    w_drv.set_current_date(w_tree.world.session_date());
    let mut w_clar = crate::nursery_cmd::scenario_tree::node_runner::RoomClarification::new(
        &w_tree,
        &w_node,
        &[],
        w_pre.seed(),
    )?;
    let mut w_priors = Vec::new();
    for step in &w_node.reference_steps[..w_idx] {
        if matches!(step.harvest_role, StepHarvestRole::InjectedSqlError { .. }) {
            continue;
        }
        let rep = if step.mode == Mode::Ask {
            w_clar
                .reply_to(&w_node, w_drv.backend(), &step.payload, Default::default(), None)?
                .resume()
                .unwrap_or(SessionInterruptReply::ApproveWrite)
        } else {
            SessionInterruptReply::ApproveWrite
        };
        let obs = w_drv.execute_turn(step.mode, &step.payload, |_| Ok(rep.clone()));
        w_clar.observe(&w_node, &w_drv, &step.payload, &obs)?;
        w_priors.push(CompactNodeTranscriptTurn {
            thinking_budget_forced: false,
            thinking: "setup".to_string(),
            plan: step.grounded_plan_line(),
            action: crate::nursery_cmd::scenario_tree::node_runner::observed_action(step.mode, &step.payload, &obs),
            operator_reply: (step.mode == Mode::Ask).then_some(rep),
            observation: portia_sql::session::format_observation_wire_chunk(&obs)?.into_string(),
        });
    }
    let done_write = portia_core::relay::CompletedRelayTurn {
        mode: Mode::Write,
        route: Mode::Write.route_tag(),
        thinking: "apply mutation".to_string(),
        plan: "Commit requested update.".to_string(),
        payload: committed_sql.clone(),
        action: portia_core::relay::TypedTurnAction::parse_for_mode(Mode::Write, &committed_sql)?,
        full_wire_text: format!("{committed_sql}\n</sql>"),
        spans: Vec::new(),
    };
    let w_verdict = grade_sibling_candidate_h0(
        &w_tree,
        &w_node,
        &w_pre,
        &[],
        None,
        &[],
        &w_priors,
        &done_write,
    )?;
    assert!(w_verdict.is_pass(), "Write candidate with post-write verification Read must pass: {w_verdict:?}");
    Ok(())
}
