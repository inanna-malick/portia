use super::*;
use portia_core::coords::{CapturedLayerState, LayerMap, SiteMap};
use portia_core::relay::protocol::{
    PreDivergenceCursor, PreDivergenceCursorSource, QwenPairwiseCursorRecord,
};
use portia_core::relay::BankResolutionPolicy;
use portia_nursery::procedural_sql::{build_act_eval_suite, NurseryAct, ObservedTurnStep};
use portia_runtime::{
    ConsumeTokenOutcome, PrefillOutcome, RuntimeProvenance, SampledTokenOutcome,
};
use std::collections::VecDeque;

struct ScriptedFlightWorker {
    active_slot: String,
    dropped_prefixes: Vec<String>,
    last_req: Option<QwenDeflatedSiblingsRequest>,
    reply: QwenDeflatedSiblingsReply,
    tail_samples: VecDeque<(u32, String)>,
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
        _phase: RelayPhase,
        _allowed: Option<Vec<u32>>,
        _grammar: Option<GrammarCartridgeSpec>,
        _sampling: Option<portia_runtime::ThinkingSampling>,
    ) -> portia_runtime::Result<SampledTokenOutcome> {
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
                    observation: "<tool_response>\n{\"ok\":true}\n</tool_response><|im_end|>\n".to_string(),
                    action: ObservedTurnStep::Probe { sql: s.payload.clone() },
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
                    cursor_source: PreDivergenceCursorSource::AfterConsumedEmittedToken { emitted_index: 0 },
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

    let mut worker = ScriptedFlightWorker {
        active_slot: "default".to_string(),
        dropped_prefixes: Vec::new(),
        last_req: None,
        reply,
        tail_samples: VecDeque::new(),
    };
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
    assert_eq!(worker.dropped_prefixes.len(), 1, "RAII slot guard must clean up flight prefix");
    assert!(!report.candidates[0].passed, "reference lane 0 must fail Kripke grading");
    assert!(report.candidates[1].passed, "repaired sibling lane 1 must pass Kripke grading");
    for cand in &report.candidates {
        assert!(
            cand.grading_elapsed_us < 50_000,
            "H=0 Kripke mutant grading took {}us (>= 50ms)",
            cand.grading_elapsed_us
        );
    }
    assert_eq!(report.witnesses.len(), 1);
    let w = &report.witnesses[0];
    assert_eq!((w.pass_lane, w.fail_lane, w.k_div), (1, 0, 1));
    assert!((w.delta_l2_norm - 5.0).abs() < 1e-9);
    let pre = w.observation.pre_decision().expect("strict pre-decision pair");
    assert_eq!(pre.positive, vec![4.0, 6.0, 3.0, 4.0]);
    assert_eq!(pre.negative, vec![1.0, 2.0, 3.0, 4.0]);
    assert!(report.witness_bundle_path.as_ref().is_some_and(|p| p.is_file()));

    // Also verify non-Payload `Thinking` anchor continues each persisted sibling KV slot through
    // `RelayMachine<QwenChatMlProtocol>` (`ModeLabel -> PlanBody -> PayloadBody`) and grades at H=0:
    let think_close = RuntimeProvenance::default().qwen_thinking_tokens().think_close;
    let mut think_worker = ScriptedFlightWorker {
        active_slot: "default".to_string(),
        dropped_prefixes: Vec::new(),
        last_req: None,
        reply: QwenDeflatedSiblingsReply {
            qwen_siblings: vec![
                QwenSiblingLaneOutput {
                    lane_index: 0,
                    is_unperturbed_reference: true,
                    emitted_token_ids: vec![11, 12],
                    text: "bad thought".to_string(),
                    stop_reason: GenerationStopReason::StopToken { token_id: think_close },
                    stem_token_count: 2,
                    persisted_kv_slot: Some("sql_flight:sib_0".to_string()),
                },
                QwenSiblingLaneOutput {
                    lane_index: 1,
                    is_unperturbed_reference: false,
                    emitted_token_ids: vec![11, 77],
                    text: "good thought".to_string(),
                    stop_reason: GenerationStopReason::StopToken { token_id: think_close },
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
        tail_samples: VecDeque::from([
            (50, " Read]".to_string()),
            (51, " Check wrong.\n".to_string()),
            (52, fail_sql.to_string()),
            (50, " Read]".to_string()),
            (61, " Query exact cohort.\n".to_string()),
            (62, pass_sql),
        ]),
    };
    let mut think_cfg = cfg;
    think_cfg.anchor = SqlDeflateAnchor::Thinking;
    think_cfg.k_siblings = 1;
    let think_report = run_sql_flight_deflate_on_worker(&mut think_worker, &think_cfg)?;
    assert!(!think_report.candidates[0].passed);
    assert!(think_report.candidates[1].passed);
    Ok(())
}
