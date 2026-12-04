//! Integration and `proptest` verification for `QwenTurnWireStyle::PostThinkDirect` across
//! `drive_single_relay_turn` (1-RTT `generate_raw_tokens` fast path + `UnknownOp` token-stepped
//! fallback), five-span replay parity, and `drive_calibration_turn_with_prefix_cache`.

mod common;

use portia_core::bpe::{QWEN3_IM_END, QWEN3_THINK_CLOSE, TOKEN_CLOSE_BRACKET, TOKEN_IM_END, TOKEN_NEWLINE, TOKEN_THINK_CLOSE};
use portia_core::proptest_support::qwen_token_fixtures::TOKEN_SPACE_PROBE;
use portia_core::coords::LayerMap;
use portia_core::relay::{
    verify_single_pen_schedule, BankResolutionPolicy, GenerateRawTokensReply,
    GenerateRawTokensRequest, GenerationStopReason, QwenTurnWireStyle, RelayMachine, RelayPhase,
    UnconstrainedGrammarCartridge,
    POST_THINK_MODE_OPEN_FRAMING, POST_THINK_TURN_OPEN_PREFILL,
};
use portia_core::{
    CartridgeBank, CoreProtocolError, GrammarCartridgeSpec, KvPrefillDisposition, LayerIndex, Mode,
    NormalizedWireChunk, PenOwner,
};
use portia_runtime::{
    drive_calibration_turn_with_prefix_cache, drive_single_relay_turn,
    drive_teacher_forced_or_on_policy_capture_turn, emit_replay_spans_for_completed_turn,
    emit_replay_spans_for_episode, emit_active_replay_spans_for_turn,
    format_user_prompt_envelope, validate_alternating_chatml_roles, CalibrationHistoryEntry,
    CalibrationPlanMode, CalibrationPrefixSlotCache, CaptureRequest, CaptureValues,
    CapturedLayerState, ConsumeTokenOutcome, EpisodeConfig, EpisodeMachine,
    ForcedPayloadSpec, ObservationWireChunk, PrefillOutcome, Result, RuntimeProvenance,
    SampledTokenOutcome, SessionEvent, SessionResetPolicy, SessionRunError, WorkerFatalError,
    WorkerRequest, WorkerTransport,
};
use portia_runtime::calibration::{CalibrationThinkingClose, CalibrationThinkingTrace};
use proptest::prelude::*;
use std::collections::{BTreeMap, VecDeque};

enum RawMode {
    Unsupported,
    Reply(GenerateRawTokensReply),
}

struct PostThinkMockWorker {
    policy: BankResolutionPolicy,
    provenance: RuntimeProvenance,
    active_slot: String,
    raw_mode: RawMode,
    last_raw_req: Option<GenerateRawTokensRequest>,
    sample_settings: Vec<(RelayPhase, Option<portia_runtime::ThinkingSampling>)>,
    sampled_queue: VecDeque<(RelayPhase, u32, String)>,
    prefills: Vec<(CartridgeBank, PenOwner, String, bool)>,
    prefill_ids: Vec<Vec<u32>>,
    consumes: Vec<(CartridgeBank, PenOwner, u32, bool)>,
    cloned_slots: BTreeMap<String, Vec<(CartridgeBank, String)>>,
    step_counter: u32,
}

impl PostThinkMockWorker {
    fn new_post_think(policy: BankResolutionPolicy, raw_mode: RawMode) -> Self {
        Self {
            policy,
            provenance: RuntimeProvenance {
                requested_model: "Qwen/Qwen3.5-4B".to_string(),
                resolved_model_family: Some("Qwen/Qwen3.5-4B".parse().unwrap()),
                ..RuntimeProvenance::default()
            },
            active_slot: "default".to_string(),
            raw_mode,
            last_raw_req: None,
            sample_settings: Vec::new(),
            sampled_queue: VecDeque::new(),
            prefills: Vec::new(),
            prefill_ids: Vec::new(),
            consumes: Vec::new(),
            cloned_slots: BTreeMap::new(),
            step_counter: 0,
        }
    }

    fn layer_state(&mut self, tag: f64) -> LayerMap<CapturedLayerState> {
        self.step_counter += 1;
        let mut m = LayerMap::new();
        m.insert(
            LayerIndex(22),
            CapturedLayerState {
                pre_mlp: vec![tag, f64::from(self.step_counter)],
                residual: Some(vec![tag * 10.0, 1.0]),
            },
        );
        m
    }
}

impl WorkerTransport for PostThinkMockWorker {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        self.policy.clone()
    }
    fn provenance(&self) -> RuntimeProvenance {
        self.provenance.clone()
    }
    fn active_kv_slot_id(&self) -> &str {
        &self.active_slot
    }
    fn select_kv_slot(&mut self, kv_slot: &str) {
        self.active_slot = if kv_slot.trim().is_empty() {
            "default".to_string()
        } else {
            kv_slot.trim().to_string()
        };
    }
    fn clone_kv_slot(&mut self, src_slot: &str, dst_slot: &str) -> Result<bool> {
        if src_slot == self.active_slot || self.cloned_slots.contains_key(src_slot) {
            self.cloned_slots.insert(dst_slot.to_owned(), vec![]);
            return Ok(true);
        }
        Ok(false)
    }
    fn prefill_token_batches(
        &mut self, _bank: CartridgeBank, _pen: PenOwner, _batches: &[Vec<u32>],
        _disposition: KvPrefillDisposition,
    ) -> Result<()> {
        Ok(())
    }
    fn drop_kv_slot(&mut self, kv_slot: &str) -> Result<bool> {
        Ok(self.cloned_slots.remove(kv_slot.trim()).is_some())
    }
    fn reset_session(&mut self) -> Result<()> {
        self.prefills.clear();
        self.prefill_ids.clear();
        self.consumes.clear();
        Ok(())
    }
    fn reset_task_state(&mut self) -> Result<()> {
        Ok(())
    }
    fn prefill(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: NormalizedWireChunk,
        _kv_disposition: KvPrefillDisposition,
        capture: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        let traced = !capture.is_empty();
        let text = chunk.as_str().to_string();
        self.prefills.push((bank, pen, text.clone(), traced));
        let captured_layers = if traced {
            let tag = if text == POST_THINK_MODE_OPEN_FRAMING {
                100.0
            } else {
                200.0
            };
            self.layer_state(tag)
        } else {
            LayerMap::new()
        };
        let token_ids = match text.as_str() {
            POST_THINK_TURN_OPEN_PREFILL => vec![100, TOKEN_NEWLINE],
            "<|im_start|>assistant\n<think>\n</think>" => vec![100, TOKEN_NEWLINE, TOKEN_THINK_CLOSE],
            "</think>" => vec![TOKEN_THINK_CLOSE],
            "\n</think>" => vec![TOKEN_NEWLINE, TOKEN_THINK_CLOSE],
            _ => vec![text.len() as u32],
        };
        self.prefill_ids.push(token_ids.clone());
        Ok(PrefillOutcome {
            token_ids,
            captured_layers,
            top_token_ids: vec![77, 88],
            ..PrefillOutcome::default()
        })
    }
    fn sample_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        phase: RelayPhase,
        _allowed_token_ids: Option<Vec<u32>>,
        _grammar_spec: Option<GrammarCartridgeSpec>,
        sampling: Option<portia_runtime::ThinkingSampling>,
    ) -> Result<SampledTokenOutcome> {
        self.sample_settings.push((phase, sampling));
        if phase == RelayPhase::PlanBody && !self.sampled_queue.front().is_some_and(|(next, ..)| *next == phase) {
            self.sampled_queue.push_front((RelayPhase::PlanBody, TOKEN_NEWLINE, "\n".into()));
            self.sampled_queue.push_front((RelayPhase::PlanBody, 605, " Check.".into()));
        }
        let (exp_phase, tid, piece) = self
            .sampled_queue
            .pop_front()
            .unwrap_or((RelayPhase::ThinkingBody, 555, " step".to_string()));
        assert_eq!(phase, exp_phase, "unexpected phase at sample_token");
        Ok(SampledTokenOutcome {
            token_id: tid,
            token_piece: piece,
            token_ids: vec![tid],
            top_token_ids: vec![tid, 99],
        })
    }
    fn consume_token(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        token_id: u32,
        capture: &CaptureRequest,
    ) -> Result<ConsumeTokenOutcome> {
        let traced = !capture.is_empty();
        self.consumes.push((bank, pen, token_id, traced));
        let captured_layers = if traced {
            self.layer_state(300.0)
        } else {
            LayerMap::new()
        };
        Ok(ConsumeTokenOutcome {
            token_ids: vec![token_id],
            captured_layers,
            top_token_ids: vec![77, 88],
            ..ConsumeTokenOutcome::default()
        })
    }
    fn generate_raw_tokens(
        &mut self,
        request: GenerateRawTokensRequest,
    ) -> Result<GenerateRawTokensReply> {
        request.validate()?;
        self.last_raw_req = Some(request);
        match &self.raw_mode {
            RawMode::Unsupported => Err(WorkerFatalError::UnknownOp {
                op: "generate_raw_tokens".to_string(),
            }
            .into()),
            RawMode::Reply(reply) => Ok(reply.clone()),
        }
    }
}

#[test]
fn drive_single_relay_turn_post_think_1rtt_fast_path_and_token_stepped_fallback_match() {
    // 1. 1-RTT fast path with 8,192 budget (un-clamped!) and non-default active KV slot:
    let policy = portia_runtime::TurnDecodePolicy {
        max_thinking_tokens: 8192,
        max_payload_tokens: 7,
        thinking_budget_policy: portia_runtime::ThinkingBudgetPolicy::AbortOnBudget,
        thinking_sampling: portia_runtime::ThinkingSampling::new(0.7, 0.91, 0.04).unwrap().with_seed(612),
    };
    let mut fast_worker = PostThinkMockWorker::new_post_think(
        BankResolutionPolicy::AllRequestedMounted,
        RawMode::Reply(GenerateRawTokensReply {
            emitted_token_ids: vec![QWEN3_THINK_CLOSE, QWEN3_IM_END, 303],
            text: "Inspect tables first.\nVerify column types.\n".to_string(),
            stop_reason: GenerationStopReason::StopToken { token_id: TOKEN_THINK_CLOSE },
            seq_len_after: 12,
            final_mux_state: None,
            tensor_vm_any_active: None,
        }),
    );
    fast_worker.select_kv_slot("branch_node_7");
    fast_worker.sampled_queue = VecDeque::from([
        (RelayPhase::ModeLabel, TOKEN_SPACE_PROBE, " Probe".to_string()),
        (RelayPhase::ModeLabel, TOKEN_CLOSE_BRACKET, "]".to_string()),
        (RelayPhase::PayloadBody, 601, "SHOW TABLES;".to_string()),
        (RelayPhase::PayloadBody, 602, "\n</sql>".to_string()),
    ]);

    let (fast_turn, fast_wire_spans) = drive_single_relay_turn(
        &mut fast_worker,
        0,
        policy,
        &UnconstrainedGrammarCartridge,
        &CaptureRequest::none(),
        None,
        |_| {},
    )
    .expect("1-RTT PostThinkDirect turn");

    let raw_req = fast_worker.last_raw_req.as_ref().expect("1-RTT called");
    assert_eq!(
        raw_req.max_new_tokens, 8_192,
        "8,192 per-turn budget must pass through without 3,072 clamping"
    );
    assert_eq!((raw_req.temperature, raw_req.top_p, raw_req.min_p), (0.7, 0.91, 0.04));
    assert_eq!(raw_req.seed, Some(612));
    assert_eq!(raw_req.prefix_slot_id.as_deref(), Some("branch_node_7"));
    assert_eq!(raw_req.bank, CartridgeBank::ThinkingStance);
    assert_eq!(raw_req.phase, Some(RelayPhase::ThinkingBody));
    assert!(raw_req.stop_token_ids.contains(&TOKEN_THINK_CLOSE));
    assert_eq!(
        raw_req.stop_token_ids,
        [TOKEN_THINK_CLOSE, TOKEN_IM_END, 248_044]
    );
    // Closing </think> token must be consumed under ThinkingStance before \n[MODE: is prefilled!
    assert_eq!(
        fast_worker.consumes[0],
        (CartridgeBank::ThinkingStance, PenOwner::PayloadPen, TOKEN_THINK_CLOSE, false)
    );
    assert_eq!(fast_turn.spans.len(), fast_wire_spans.len());
    verify_single_pen_schedule(&fast_turn.spans, portia_sql_types::lexer::sql_has_unclosed_quote).unwrap();

    // 2. Token-stepped fallback when generate_raw_tokens returns WorkerFatalError::UnknownOp:
    let mut fallback_worker = PostThinkMockWorker::new_post_think(
        BankResolutionPolicy::AllRequestedMounted,
        RawMode::Unsupported,
    );
    fallback_worker.sampled_queue = VecDeque::from([
        (
            RelayPhase::ThinkingBody,
            QWEN3_THINK_CLOSE,
            "Inspect tables first.\n".to_string(),
        ),
        (
            RelayPhase::ThinkingBody,
            QWEN3_IM_END,
            "Verify column types.\n".to_string(),
        ),
        (
            RelayPhase::ThinkingBody,
            TOKEN_THINK_CLOSE,
            "</think>".to_string(),
        ),
        (RelayPhase::ModeLabel, TOKEN_SPACE_PROBE, " Probe".to_string()),
        (RelayPhase::ModeLabel, TOKEN_CLOSE_BRACKET, "]".to_string()),
        (RelayPhase::PayloadBody, 601, "SHOW TABLES;".to_string()),
        (RelayPhase::PayloadBody, 602, "\n</sql>".to_string()),
    ]);

    let (fallback_turn, fallback_wire_spans) = drive_single_relay_turn(
        &mut fallback_worker,
        0,
        policy,
        &UnconstrainedGrammarCartridge,
        &CaptureRequest::none(),
        None,
        |_| {},
    )
    .expect("fallback PostThinkDirect turn");

    assert_eq!(fallback_turn.mode, fast_turn.mode);
    assert_eq!(fallback_turn.plan, fast_turn.plan);
    assert_eq!(fallback_turn.thinking, fast_turn.thinking);
    assert_eq!(fallback_turn.payload, fast_turn.payload);
    assert_eq!(fallback_turn.action, fast_turn.action);
    assert_eq!(fallback_turn.full_wire_text, fast_turn.full_wire_text);
    assert_eq!(fallback_turn.spans.len(), fallback_wire_spans.len());
    verify_single_pen_schedule(&fallback_turn.spans, portia_sql_types::lexer::sql_has_unclosed_quote).unwrap();

    assert!(fallback_worker.sample_settings.iter().any(|(phase, _)| *phase == RelayPhase::ThinkingBody));
    for (phase, sampled) in &fallback_worker.sample_settings {
        assert_eq!(*sampled, (*phase == RelayPhase::ThinkingBody).then_some(policy.thinking_sampling));
    }

    // Replay parity check:
    let replay = emit_replay_spans_for_completed_turn(0, &fast_turn, &BankResolutionPolicy::AllRequestedMounted).unwrap();
    let replay_concat: String = replay.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(replay_concat, fast_turn.full_wire_text);
    assert_eq!(replay[0].requested_bank, CartridgeBank::ThinkingStance);
    assert_eq!(replay[1].requested_bank, CartridgeBank::OrientTrunk);
    assert_eq!(
        replay[2].requested_bank,
        CartridgeBank::ModePlan(Mode::Probe)
    );
    assert_eq!(replay[3].requested_bank, CartridgeBank::ModePayload(Mode::Probe));
    assert_eq!(replay[4].requested_bank, CartridgeBank::Base);
}

#[test]
fn drive_single_relay_turn_post_think_enforces_budget_and_unclosed_think_eos_errors() {
    // Length-cap censorship without </think> -> TokenBudgetExceeded
    let mut cap_worker = PostThinkMockWorker::new_post_think(
        BankResolutionPolicy::AllRequestedMounted,
        RawMode::Reply(GenerateRawTokensReply {
            emitted_token_ids: vec![1, 2, 3, 4],
            text: "endless rambling...".to_string(),
            stop_reason: GenerationStopReason::LengthCapCensored,
            seq_len_after: 9,
            final_mux_state: None,
            tensor_vm_any_active: None,
        }),
    );
    let err = drive_single_relay_turn(
        &mut cap_worker,
        0,
        portia_runtime::TurnDecodePolicy::with_equal_limits(4),
        &UnconstrainedGrammarCartridge,
        &CaptureRequest::none(),
        None,
        |_| {},
    )
    .unwrap_err();
    assert!(err.downcast_ref::<SessionRunError>().is_some_and(|e| {
        matches!(e, SessionRunError::TokenBudgetExceeded { phase_at_exhaustion, .. } if phase_at_exhaustion == "ThinkingBody")
    }));

    // Premature <|im_end|> inside <think> -> CoreProtocolError::BoundaryViolation
    for eos_tid in [TOKEN_IM_END, QWEN3_IM_END] {
        let mut eos_worker = PostThinkMockWorker::new_post_think(
            BankResolutionPolicy::AllRequestedMounted,
            RawMode::Reply(GenerateRawTokensReply {
                emitted_token_ids: vec![10, 11],
                text: "aborted thought".to_string(),
                stop_reason: GenerationStopReason::StopToken { token_id: eos_tid },
                seq_len_after: 7,
                final_mux_state: None,
                tensor_vm_any_active: None,
            }),
        );
        let eos_err = drive_single_relay_turn(
            &mut eos_worker,
            0,
            portia_runtime::TurnDecodePolicy::with_equal_limits(256),
            &UnconstrainedGrammarCartridge,
            &CaptureRequest::none(),
            None,
            |_| {},
        )
        .unwrap_err();
        assert!(eos_err
            .downcast_ref::<CoreProtocolError>()
            .is_some_and(|e| matches!(e, CoreProtocolError::BoundaryViolation(_))));
    }
}

#[test]
fn drive_calibration_turn_post_think_captures_router_after_budgeted_thinking() {
    let capture_req = CaptureRequest {
        layers: vec![22],
        sites: Vec::new(),
        values: CaptureValues::PreMlpAndResidual,
    };

    // ThinkingStance captures the opener before sampling. OrientTrunk captures the mode decision.
    let mut worker = PostThinkMockWorker::new_post_think(
        BankResolutionPolicy::AllRequestedMounted,
        RawMode::Reply(GenerateRawTokensReply {
            emitted_token_ids: vec![401, 402],
            text: "Need table list before querying.\n".to_string(),
            stop_reason: GenerationStopReason::StopToken { token_id: TOKEN_THINK_CLOSE },
            seq_len_after: 10,
            final_mux_state: None,
            tensor_vm_any_active: None,
        }),
    );
    let mut cache = CalibrationPrefixSlotCache::new();
    let hist_t0 = [CalibrationHistoryEntry::UserPrompt(
        "Count active incidents.".to_string(),
    )];
    let cap0 = drive_calibration_turn_with_prefix_cache(
        &mut worker,
        Some(&mut cache),
        0,
        &hist_t0,
        common::calibration_header(Mode::Probe),
        CalibrationPlanMode::OnPolicy { decode_policy: portia_runtime::TurnDecodePolicy::with_equal_limits(48) },
        ForcedPayloadSpec {
            body_tokens: vec![(701, "SHOW TABLES;".to_string())],
            close_tag_tokens: vec![
                (TOKEN_NEWLINE, "\n".to_string()),
                (702, "</sql>".to_string()),
            ],
        },
        &capture_req,
    )
    .expect("PostThinkDirect calibration turn 0");

    assert_eq!(
        cap0.post_think.as_ref().unwrap().model_emission.as_ref().unwrap().text,
        "Need table list before querying.\n"
    );
    assert_eq!(cap0.plan_rows.len(), 2);
    assert_eq!(cap0.thinking_entry_layers[&LayerIndex(22)].pre_mlp[0], 200.0);
    assert_eq!(
        cap0.router_decision_layers[&LayerIndex(22)].pre_mlp[0],
        100.0
    );
    assert!(worker
        .prefills
        .iter()
        .any(|(b, _, t, traced)| *b == CartridgeBank::ThinkingStance
            && t == POST_THINK_TURN_OPEN_PREFILL
            && *traced));
    assert!(worker.prefills.iter().any(|(_, _, t, _)| t == "\nPlan:"));
    assert!(worker
        .consumes
        .iter()
        .any(|(b, _, tid, traced)| *b == CartridgeBank::ThinkingStance
            && *tid == TOKEN_THINK_CLOSE
            && !*traced));

    worker.raw_mode = RawMode::Reply(GenerateRawTokensReply {
        emitted_token_ids: vec![501; 8],
        text: "Verbose multi-table analysis without closing tag".to_string(),
        stop_reason: GenerationStopReason::LengthCapCensored,
        seq_len_after: 50,
        final_mux_state: None,
        tensor_vm_any_active: None,
    });
    let obs0 = ObservationWireChunk::from_tool_response_json(Mode::Probe, "{\"tables\":[\"incidents\"]}");
    let hist_t1 = [
        hist_t0[0].clone(),
        CalibrationHistoryEntry::AssistantTurn {
            mode: Mode::Probe,
            plan: cap0.generated_plan_line.clone(),
            payload: "SHOW TABLES;".to_string(),
        },
        CalibrationHistoryEntry::ToolObs(obs0.clone()),
    ];
    let cap1 = drive_calibration_turn_with_prefix_cache(
        &mut worker,
        Some(&mut cache),
        1,
        &hist_t1,
        common::calibration_header(Mode::Result),
        CalibrationPlanMode::OnPolicy { decode_policy: portia_runtime::TurnDecodePolicy { max_thinking_tokens: 8, ..Default::default() } },
        ForcedPayloadSpec {
            body_tokens: vec![(801, r#"{"rows":[],"summary":"Zero."}"#.to_string())],
            close_tag_tokens: vec![
                (TOKEN_NEWLINE, "\n".to_string()),
                (802, "</result>".to_string()),
            ],
        },
        &capture_req,
    )
    .expect("PostThinkDirect calibration turn 1 with verbose think truncation");

    assert_eq!(cap1.plan_rows.len(), 2);
    let emitted = cap1.post_think.as_ref().unwrap().model_emission.as_ref().unwrap();
    assert_eq!(emitted.text, "Verbose multi-table analysis without closing tag");
    assert_eq!(emitted.token_ids, vec![501; 8]);
    let [lo, hi] = emitted.span_tokens.expect("sampled worker range");
    assert!(lo > 0 && hi < cap1.spans[0].token_ids.len());
    assert_eq!(&cap1.spans[0].token_ids[lo..hi], &emitted.token_ids);
    assert_eq!(
        cap1.generated_plan_line,
        "Check."
    );
    assert!(cap1.spans[0].thinking_budget_forced);
    assert_eq!(&cap1.spans[0].token_ids[hi..], &[TOKEN_THINK_CLOSE]);
    assert!(worker
        .consumes
        .iter()
        .any(|(b, p, t, traced)| *b == CartridgeBank::ThinkingStance && *p == PenOwner::HarnessPen && *t == TOKEN_THINK_CLOSE && !*traced));

    let expected_prefix_t1 = format!("{}{}{}", format_user_prompt_envelope("Count active incidents."),
        portia_runtime::emit_settled_replay_spans_for_turn(0, Mode::Probe, "Check.", "SHOW TABLES;", &worker.policy).iter().map(|s| s.text.as_str()).collect::<String>(), obs0.as_str());
    assert!(cap1.full_turn_wire.starts_with(&expected_prefix_t1));
    let full_dialogue = format!("{}<|im_start|>user\ndone<|im_end|>\n", cap1.full_turn_wire);
    validate_alternating_chatml_roles(&full_dialogue).unwrap();

    // Also verify UnknownOp mock fallback in calibration turn:
    let mut mock_fallback = PostThinkMockWorker::new_post_think(
        BankResolutionPolicy::AllRequestedMounted,
        RawMode::Unsupported,
    );
    mock_fallback.provenance.resolved_model_family = Some("Qwen/Qwen3-4B".parse().unwrap());
    mock_fallback.sampled_queue = VecDeque::from([
        (
            RelayPhase::ThinkingBody,
            901,
            "Fallback thought.\n".to_string(),
        ),
        (
            RelayPhase::ThinkingBody,
            QWEN3_THINK_CLOSE,
            "</think>".to_string(),
        ),
    ]);
    let cap_fb = drive_teacher_forced_or_on_policy_capture_turn(
        &mut mock_fallback,
        0,
        &hist_t0,
        common::calibration_header(Mode::Read),
        CalibrationPlanMode::OnPolicy { decode_policy: portia_runtime::TurnDecodePolicy::with_equal_limits(16) },
        ForcedPayloadSpec {
            body_tokens: vec![
                (910, "SELECT".into()),
                (912, " country".into()),
                (913, " FROM t;".into()),
            ],
            close_tag_tokens: vec![
                (TOKEN_NEWLINE, "\n".to_string()),
                (911, "</sql>".to_string()),
            ],
        },
        &capture_req,
    )
    .expect("mock fallback calibration");
    assert_eq!(cap_fb.post_think.as_ref().unwrap().model_emission.as_ref().unwrap().text, "Fallback thought.\n");
    assert_eq!(cap_fb.plan_rows.len(), 2);
    let column = cap_fb
        .payload_rows
        .iter()
        .find(|row| row.boundary == portia_runtime::CaptureBoundary::AfterSelect)
        .expect("direct projection capture on the post-think schedule");
    assert_eq!((column.position, column.target_token_id), (1, 912));
    let raw_req = mock_fallback.last_raw_req.unwrap();
    assert_eq!(raw_req.phase, Some(RelayPhase::ThinkingBody));
    assert_eq!(
        raw_req.stop_token_ids,
        [QWEN3_THINK_CLOSE, QWEN3_IM_END, 151_643]
    );
}

#[test]
fn first_relay_turn_always_thinks_across_kv_policies() {
    let policy = BankResolutionPolicy::AllRequestedMounted;
    for (reset_policy, prior_obs) in [
        (SessionResetPolicy::ResetModelAndEnvSession, false),
        (SessionResetPolicy::ResetKvPreserveDbSession, true),
        (SessionResetPolicy::PreserveWarmSessionKv, false),
        (SessionResetPolicy::PreserveWarmSessionKv, true),
    ] {
        let mut worker = PostThinkMockWorker::new_post_think(policy.clone(), RawMode::Unsupported);
        {
            worker.sampled_queue.push_back((
                RelayPhase::ThinkingBody,
                QWEN3_THINK_CLOSE,
                "خبار".into(),
            ));
            worker.sampled_queue.push_back((
                RelayPhase::ThinkingBody,
                TOKEN_THINK_CLOSE,
                "</think>".into(),
            ));
        }
        worker.sampled_queue.extend([
            (RelayPhase::ModeLabel, TOKEN_SPACE_PROBE, " Probe".into()),
            (RelayPhase::ModeLabel, TOKEN_CLOSE_BRACKET, "]".into()),
            (RelayPhase::PayloadBody, 601, "SHOW TABLES;".into()),
            (RelayPhase::PayloadBody, 602, "\n</sql>".into()),
        ]);
        let mut machine = EpisodeMachine::new(
            "Inspect.",
            EpisodeConfig {
                prior_kv_has_tool_obs: prior_obs,
                reset_policy,
                max_turns: 1,
                decode_policy: portia_runtime::TurnDecodePolicy::with_equal_limits(7),
                ..Default::default()
            },
        );
        machine
            .poll_step(&mut common::MockDomainEnv::default(), &mut worker)
            .unwrap();
        assert!(machine.kv_has_tool_obs());
        assert!(worker.last_raw_req.is_some());
        assert_eq!(machine.events()[0].thinking, "خبار");
        assert_eq!(machine.events()[0].plan, "Check.");
        {
            let open = (
                CartridgeBank::ThinkingStance,
                PenOwner::HarnessPen,
                POST_THINK_TURN_OPEN_PREFILL.to_owned(),
                false,
            );
            assert_eq!(worker.prefills[1], open);
            assert_eq!(worker.prefills[2].2, POST_THINK_MODE_OPEN_FRAMING);
            assert!(!machine.settled_spans().iter().any(|span| span.text.contains("خبار")));
        }
    }
}

#[test]
fn forced_close_survives_a_later_payload_budget_abort_in_the_measured_transcript() {
    let mut worker = PostThinkMockWorker::new_post_think(BankResolutionPolicy::UnpatchedBaseTrunk,
        RawMode::Reply(GenerateRawTokensReply {
            emitted_token_ids: vec![808], text: "Inspect".into(),
            stop_reason: GenerationStopReason::LengthCapCensored, seq_len_after: 3,
            final_mux_state: None, tensor_vm_any_active: None,
        }));
    worker.sampled_queue.extend([
        (RelayPhase::ModeLabel, TOKEN_SPACE_PROBE, " Probe".into()),
        (RelayPhase::ModeLabel, TOKEN_CLOSE_BRACKET, "]".into()),
        // The label, bracket, and two plan tokens leave one token for the payload before the budget abort.
        (RelayPhase::PayloadBody, 601, "SHOW TABLES;".into()),
    ]);
    let mut machine = EpisodeMachine::new("Inspect.", EpisodeConfig {
        decode_policy: portia_runtime::TurnDecodePolicy { max_thinking_tokens: 1, max_payload_tokens: 5, ..Default::default() },
        ..Default::default()
    });
    let err = machine.poll_step(&mut common::MockDomainEnv::default(), &mut worker).unwrap_err();
    assert!(matches!(err.downcast_ref::<SessionRunError>(), Some(SessionRunError::TokenBudgetExceeded {
        token_budget: 5, phase_at_exhaustion, .. }) if phase_at_exhaustion == "PayloadBody"));
    let forced: Vec<_> = machine.spans().iter().filter(|s| s.thinking_budget_forced).collect();
    assert_eq!(forced.len(), 1);
    assert_eq!(forced[0].token_ids, [TOKEN_THINK_CLOSE]);
    assert!(machine.events().is_empty());
}

#[test]
fn cold_framing_leaves_first_token_for_thinking() {
    let mut worker = PostThinkMockWorker::new_post_think(
        BankResolutionPolicy::AllRequestedMounted,
        RawMode::Unsupported,
    );
    worker
        .sampled_queue
        .push_back((RelayPhase::ThinkingBody, 808, "Think".into()));
    let mut machine = EpisodeMachine::new(
        "Inspect.",
        EpisodeConfig {
            decode_policy: portia_runtime::TurnDecodePolicy::with_equal_limits(1),
            ..Default::default()
        },
    );
    let err = machine
        .poll_step(&mut common::MockDomainEnv::default(), &mut worker)
        .unwrap_err();
    assert!(matches!(
        err.downcast_ref::<SessionRunError>(),
        Some(SessionRunError::TokenBudgetExceeded {
            tokens_generated: 1,
            ..
        })
    ));
    assert_eq!(
        worker.consumes,
        [(
            CartridgeBank::ThinkingStance,
            PenOwner::PayloadPen,
            808,
            false
        )]
    );
}

#[test]
fn calibration_records_who_closed_identical_batched_and_stepped_thinking() {
    let mut transcripts = Vec::new();
    for forced in [false, true] {
        let budget = if forced { 1 } else { 2 };
        let stop = if forced {
            GenerationStopReason::LengthCapCensored
        } else {
            GenerationStopReason::StopToken { token_id: TOKEN_THINK_CLOSE }
        };
        for batched in [false, true] {
            let raw_mode = if batched {
                RawMode::Reply(GenerateRawTokensReply {
                    emitted_token_ids: vec![401],
                    text: "Inspect.".into(),
                    stop_reason: stop,
                    seq_len_after: 10,
                    final_mux_state: None,
                    tensor_vm_any_active: None,
                })
            } else {
                RawMode::Unsupported
            };
            let mut worker = PostThinkMockWorker::new_post_think(BankResolutionPolicy::AllRequestedMounted, raw_mode);
            if !batched {
                worker.sampled_queue.push_back((RelayPhase::ThinkingBody, 401, "Inspect.".into()));
                if !forced {
                    worker.sampled_queue.push_back((RelayPhase::ThinkingBody, TOKEN_THINK_CLOSE, "</think>".into()));
                }
            }
            let capture = drive_teacher_forced_or_on_policy_capture_turn(
                &mut worker, 0, &[CalibrationHistoryEntry::UserPrompt("Check.".into())],
                common::calibration_header(Mode::Probe),
                CalibrationPlanMode::OnPolicy {
                    decode_policy: portia_runtime::TurnDecodePolicy {
                        max_thinking_tokens: budget,
                        ..portia_runtime::TurnDecodePolicy::WIND_TUNNEL_RAPID
                    },
                },
                probe_payload(), &CaptureRequest::none(),
            ).unwrap();
            let trace = capture.post_think.as_ref().unwrap();
            assert_eq!(trace.token_ids, [100, TOKEN_NEWLINE, 401, TOKEN_THINK_CLOSE]);
            assert_eq!(trace.token_ids, capture.spans[0].token_ids);
            let emission = trace.model_emission.as_ref().unwrap();
            assert_eq!(emission.stop_reason, Some(stop));
            assert_eq!(emission.span_tokens, Some([2, 3]));
            assert_eq!(emission.token_ids, [401]);
            assert_eq!(emission.text, "Inspect.");
            let (close, pen) = if forced {
                (CalibrationThinkingClose::HarnessForced {
                    max_thinking_tokens: budget, token_id: TOKEN_THINK_CLOSE, span_token_index: 3,
                }, PenOwner::HarnessPen)
            } else {
                (CalibrationThinkingClose::ModelGenerated, PenOwner::PayloadPen)
            };
            assert_eq!(trace.close, Some(close));
            assert_eq!(capture.spans[0].thinking_budget_forced, forced);
            let consumed: Vec<_> = worker.consumes.iter().copied()
                .filter(|(_, _, id, _)| *id == TOKEN_THINK_CLOSE).collect();
            assert_eq!(consumed, [(CartridgeBank::ThinkingStance, pen, TOKEN_THINK_CLOSE, false)]);
            transcripts.push((capture.full_turn_wire, capture.spans.map(|span| span.token_ids)));
        }
    }
    assert!(transcripts.windows(2).all(|pair| pair[0] == pair[1]));
}

#[test]
fn calibration_honors_fallback_budget_and_cold_chunk_boundary() {
    let history = [CalibrationHistoryEntry::UserPrompt("Inspect.".into())];
    for max_plan_tokens in [0, 3] {
        let mut worker = PostThinkMockWorker::new_post_think(
            BankResolutionPolicy::AllRequestedMounted,
            RawMode::Unsupported,
        );
        let capture = drive_teacher_forced_or_on_policy_capture_turn(
            &mut worker,
            0,
            &history,
            common::calibration_header(Mode::Probe),
            CalibrationPlanMode::OnPolicy { decode_policy: portia_runtime::TurnDecodePolicy {
                max_thinking_tokens: max_plan_tokens, ..Default::default()
            } },
            probe_payload(),
            &CaptureRequest::none(),
        );
        if max_plan_tokens == 0 {
            assert!(worker.last_raw_req.is_none());
            assert!(worker.sample_settings.iter().all(|(phase, _)| *phase != RelayPhase::ThinkingBody));
        }
        let capture = capture.unwrap();
        assert_eq!(capture.post_think.as_ref().unwrap().model_emission.as_ref().unwrap().text, " step".repeat(max_plan_tokens));
        assert!(capture.spans[0].thinking_budget_forced);
        let trace = capture.post_think.as_ref().unwrap();
        let end = 2 + max_plan_tokens;
        assert_eq!(trace.model_emission.as_ref().unwrap().span_tokens, Some([2, end]));
        assert_eq!(trace.close, Some(CalibrationThinkingClose::HarnessForced {
            max_thinking_tokens: max_plan_tokens, token_id: TOKEN_THINK_CLOSE, span_token_index: end,
        }));
        assert_eq!(&trace.token_ids[end..], &[TOKEN_THINK_CLOSE]);
    }
    let mut worker = PostThinkMockWorker::new_post_think(
        BankResolutionPolicy::AllRequestedMounted,
        RawMode::Unsupported,
    );
    let capture = drive_teacher_forced_or_on_policy_capture_turn(
        &mut worker,
        0,
        &history,
        common::calibration_header(Mode::Probe),
        CalibrationPlanMode::TeacherForced { thinking: "\n".into(), thinking_tokens: vec![],
            plan_line: "Check.".into(),
            plan_tokens: vec![(605, " Check.".into()), (TOKEN_NEWLINE, "\n".into())],
        },
        probe_payload(),
        &CaptureRequest::none(),
    )
    .unwrap();
    let trace = capture.post_think.as_ref().unwrap();
    assert_eq!(trace.close, Some(CalibrationThinkingClose::TeacherForced));
    assert!(trace.model_emission.is_none());
    let mut archived = serde_json::to_value(trace).unwrap();
    assert!(archived.as_object_mut().unwrap().remove("close").is_some());
    let restored: CalibrationThinkingTrace = serde_json::from_value(archived).unwrap();
    assert_eq!(restored, CalibrationThinkingTrace { close: None, ..trace.clone() });
    assert_eq!(capture.spans[0].text, format!("{POST_THINK_TURN_OPEN_PREFILL}\n</think>"));
    assert_eq!(worker.prefills[1].2, POST_THINK_TURN_OPEN_PREFILL);
    assert_eq!(worker.prefills[2].2, "\n</think>");
    assert_eq!(worker.prefills[3].2, POST_THINK_MODE_OPEN_FRAMING);
}

fn probe_payload() -> ForcedPayloadSpec {
    ForcedPayloadSpec {
        body_tokens: vec![(601, "SHOW TABLES;".into())],
        close_tag_tokens: vec![(602, "\n</sql>".into())],
    }
}

#[test]
fn calibration_rejects_crossing_before_prefill_or_consume() {
    for tokens in [vec![(TOKEN_THINK_CLOSE, "note")], vec![(TOKEN_THINK_CLOSE, "</think>"), (301, "")], vec![(302, "</think>"), (301, "")]] {
        let mut worker = PostThinkMockWorker::new_post_think(BankResolutionPolicy::AllRequestedMounted, RawMode::Unsupported);
        let plan = CalibrationPlanMode::TeacherForced { thinking: "note".into(), thinking_tokens: tokens.into_iter().map(|(id, piece)| (id, piece.into())).collect(), plan_line: "Check.".into(), plan_tokens: vec![(605, " Check.".into()), (TOKEN_NEWLINE, "\n".into())] };
        let err = drive_teacher_forced_or_on_policy_capture_turn(&mut worker, 0, &[CalibrationHistoryEntry::UserPrompt("Inspect".into())],
            common::calibration_header(Mode::Probe), plan, probe_payload(), &CaptureRequest::none()).unwrap_err();
        assert!(matches!(err.downcast_ref::<CoreProtocolError>(), Some(CoreProtocolError::BoundaryViolation(_))));
        assert!(worker.consumes.is_empty());
    }
    for tail in ["\n", "\n[MODE:"] {
        let crossing = format!("note</think>{tail}");
        for plan_mode in [
            CalibrationPlanMode::TeacherForced { thinking: crossing.clone(), thinking_tokens: vec![], plan_line: "Check.".into(), plan_tokens: vec![(605, " Check.".into()), (TOKEN_NEWLINE, "\n".into())] },
            CalibrationPlanMode::TeacherForced { thinking: "note".into(), thinking_tokens: vec![(301, crossing.clone())], plan_line: "Check.".into(), plan_tokens: vec![(605, " Check.".into()), (TOKEN_NEWLINE, "\n".into())] },
            CalibrationPlanMode::OnPolicy { decode_policy: portia_runtime::TurnDecodePolicy::with_equal_limits(1) },
        ] {
            let mut worker = PostThinkMockWorker::new_post_think(BankResolutionPolicy::AllRequestedMounted, RawMode::Unsupported);
            worker.sampled_queue.push_back((RelayPhase::ThinkingBody, 301, crossing.clone()));
            let on_policy = matches!(plan_mode, CalibrationPlanMode::OnPolicy { .. });
            let err = drive_teacher_forced_or_on_policy_capture_turn(&mut worker, 0,
                &[CalibrationHistoryEntry::UserPrompt("Inspect".into())], common::calibration_header(Mode::Probe), plan_mode, probe_payload(), &CaptureRequest::none()).unwrap_err();
            assert!(matches!(err.downcast_ref::<CoreProtocolError>(), Some(CoreProtocolError::BoundaryViolation(_))));
            if on_policy {
                let Some(portia_runtime::CalibrationError::RejectedThinking { observation, .. }) = err.downcast_ref::<portia_runtime::CalibrationError>() else { panic!("missing rejected scalar sample: {err}") };
                assert_eq!(observation.unconsumed_sample, Some((301, crossing.clone())));
                assert!(observation.emission.token_ids.is_empty());
                assert!(observation.emission.stop_reason.is_none());
            }
            assert!(worker.consumes.is_empty());
            assert!(worker.prefills.iter().all(|(bank, _, text, _)| *bank != CartridgeBank::OrientTrunk && !text.contains("note")));
        }
    }
}

#[test]
fn rejected_own_thinking_preserves_acknowledged_history_without_advancing_to_router() {
    let reply = GenerateRawTokensReply {
        emitted_token_ids: vec![501, 502], text: "two tokens".into(),
        stop_reason: GenerationStopReason::LengthCapCensored, seq_len_after: 8,
        final_mux_state: None, tensor_vm_any_active: None,
    };
    let mut worker = PostThinkMockWorker::new_post_think(
        BankResolutionPolicy::UnpatchedBaseTrunk, RawMode::Reply(reply),
    );
    let err = drive_teacher_forced_or_on_policy_capture_turn(
        &mut worker, 3, &[CalibrationHistoryEntry::UserPrompt("Inspect".into())],
        common::calibration_header(Mode::Probe),
        CalibrationPlanMode::OnPolicy {decode_policy: portia_runtime::TurnDecodePolicy::with_equal_limits(1)},
        probe_payload(), &CaptureRequest::none(),
    ).unwrap_err();
    let Some(portia_runtime::CalibrationError::RejectedThinking { observation, .. }) =
        err.downcast_ref::<portia_runtime::CalibrationError>() else { panic!("missing rejected attempt: {err}") };
    assert!(matches!(err.downcast_ref::<SessionRunError>(), Some(SessionRunError::TokenBudgetExceeded{ tokens_generated:2, token_budget:1, ..})));
    assert_eq!(observation.turn_index, 3);
    assert!(!observation.history_spans.is_empty());
    assert!(observation.history_spans.iter().all(|span| span.resolved_bank == CartridgeBank::Base && !span.token_ids.is_empty()));
    assert_eq!((observation.requested_bank,observation.resolved_bank),(CartridgeBank::ThinkingStance,CartridgeBank::Base));
    let [lo,hi]=observation.emission.span_tokens.unwrap();
    assert!(lo > 0);
    assert_eq!(hi,observation.thinking_token_ids.len());
    assert_eq!(&observation.thinking_token_ids[lo..hi], &[501,502]);
    assert_eq!(observation.emission.token_ids, [501,502]);
    assert_eq!(observation.emission.stop_reason,Some(GenerationStopReason::LengthCapCensored));
    assert!(worker.consumes.is_empty());
    assert!(worker.prefills.iter().all(|(_,_,text,_)| !text.contains("[MODE:")));
}

#[test]
fn empty_eos_capture_preserves_rejected_terminal_before_routing() {
    let mut worker = PostThinkMockWorker::new_post_think(BankResolutionPolicy::AllRequestedMounted, RawMode::Reply(GenerateRawTokensReply {
        emitted_token_ids: vec![], text: String::new(), stop_reason: GenerationStopReason::StopToken { token_id: TOKEN_IM_END }, seq_len_after: 3, final_mux_state: None, tensor_vm_any_active: None,
    }));
    let err = drive_teacher_forced_or_on_policy_capture_turn(&mut worker,
        0, &[CalibrationHistoryEntry::UserPrompt("Inspect".into())], common::calibration_header(Mode::Probe),
        CalibrationPlanMode::OnPolicy { decode_policy: Default::default() }, probe_payload(), &CaptureRequest::none()).unwrap_err();
    assert!(matches!(err.downcast_ref::<portia_runtime::CalibrationError>(), Some(
        portia_runtime::CalibrationError::RejectedThinking { observation, .. }) if
        observation.emission.stop_reason == Some(GenerationStopReason::StopToken { token_id: TOKEN_IM_END })));
    assert!(worker.consumes.is_empty());
    assert!(worker.prefills.iter().all(|(_, _, text, _)| !text.contains("[MODE:")));
}

#[test]
fn literal_close_requires_exact_end_of_raw_batch_for_both_drivers() {
    use GenerationStopReason::{LengthCapCensored, StopDelimiter, StopToken};
    const BODY: &str = "خبار</think>";
    const IDS: &[u32] = &[151_668, 101];
    let native_end = StopToken { token_id: TOKEN_IM_END };
    for (ids, text, budget, stop, valid) in [
        (IDS, BODY, 16, StopDelimiter, true),
        (IDS, BODY, 16, LengthCapCensored, true),
        (IDS, "خبار", 16, StopDelimiter, false),
        (IDS, "خبار</think>\n", 16, StopDelimiter, false),
        (IDS, "خبار</think>\n[MODE:", 16, StopDelimiter, false),
        (IDS, "خبار</think>x", 16, StopDelimiter, false),
        (IDS, "خبار</think></think>", 16, StopDelimiter, false),
        (&[], BODY, 16, StopDelimiter, false),
        (&[151_668, TOKEN_THINK_CLOSE], BODY, 16, StopDelimiter, false),
        (&[portia_core::bpe::TOKEN_IM_START, 101], BODY, 16, StopDelimiter, false),
        (IDS, BODY, 16, native_end, false),
        (IDS, BODY, 16, StopToken { token_id: TOKEN_THINK_CLOSE }, false),
        (IDS, BODY, 16, StopToken { token_id: 301 }, false),
        (IDS, BODY, 2, native_end, false),
    ] {
        let reply = GenerateRawTokensReply {
            emitted_token_ids: ids.to_vec(),
            text: text.to_owned(),
            stop_reason: stop,
            seq_len_after: 10,
            final_mux_state: None,
            tensor_vm_any_active: None,
        };
        let mut worker = PostThinkMockWorker::new_post_think(
            BankResolutionPolicy::AllRequestedMounted,
            RawMode::Reply(reply),
        );
        let result = drive_teacher_forced_or_on_policy_capture_turn(
            &mut worker,
            0,
            &[CalibrationHistoryEntry::UserPrompt("Inspect.".into())],
            common::calibration_header(Mode::Probe),
            CalibrationPlanMode::OnPolicy { decode_policy: portia_runtime::TurnDecodePolicy::with_equal_limits(budget) },
            probe_payload(),
            &CaptureRequest::none(),
        );
        worker.sampled_queue.extend([
            (RelayPhase::ModeLabel, TOKEN_SPACE_PROBE, " Probe".into()),
            (RelayPhase::ModeLabel, TOKEN_CLOSE_BRACKET, "]".into()),
            (RelayPhase::PayloadBody, 601, "SHOW TABLES;".into()),
            (RelayPhase::PayloadBody, 602, "\n</sql>".into()),
        ]);
        let live = drive_single_relay_turn(
            &mut worker,
            0,
            portia_runtime::TurnDecodePolicy::with_equal_limits(budget),
            &UnconstrainedGrammarCartridge,
            &CaptureRequest::none(),
            None,
            |_| {},
        );
        if valid {
            let capture = result.unwrap();
            assert_eq!(capture.generated_plan_line, "Check.");
            let trace = capture.post_think.unwrap();
            assert_eq!(trace.close, Some(CalibrationThinkingClose::ModelGenerated));
            let emission = trace.model_emission.unwrap();
            assert_eq!(emission.stop_reason, Some(stop));
            assert_eq!(emission.text, BODY);
            assert_eq!(emission.token_ids, IDS);
            assert_eq!(emission.span_tokens, Some([2, 4]));
            assert_eq!(trace.text, format!("{POST_THINK_TURN_OPEN_PREFILL}{BODY}"));
            assert_eq!(trace.token_ids, [100, TOKEN_NEWLINE, 151_668, 101]);
            assert_eq!(capture.spans[0].text, trace.text);
            assert_eq!(capture.spans[0].token_ids, trace.token_ids);
            assert!(!capture.spans[0].thinking_budget_forced);
            let (turn, _) = live.unwrap();
            assert_eq!(turn.thinking, "خبار");
            let replay = emit_replay_spans_for_completed_turn(0, &turn, &worker.policy).unwrap();
            assert_eq!(replay[0].text, trace.text);
            assert_eq!(replay[0].token_ids, trace.token_ids);
            assert_eq!(turn.full_wire_text, capture.spans.iter().map(|span| span.text.as_str()).collect::<String>());
            let mut target = common::ScriptedWorker::new(worker.policy.clone());
            portia_runtime::replay_wire_spans_into_worker(&mut target, &replay, KvPrefillDisposition::ResetSessionKv).unwrap();
            assert!(matches!(&target.ops[0], common::RecordedOp::ReplayBatches { bank: CartridgeBank::ThinkingStance, batches, .. }
                if batches == &[vec![100, TOKEN_NEWLINE, 151_668, 101]]));
            assert!(worker.consumes.iter().all(|entry| entry.2 != TOKEN_IM_END && entry.2 != TOKEN_THINK_CLOSE));
        } else {
            for err in [result.unwrap_err(), live.unwrap_err()] {
                assert!(err.to_string().contains("restore the pre-turn prefix or reset KV"));
                if budget == 2 {
                    assert!(matches!(err.downcast_ref::<SessionRunError>(), Some(SessionRunError::TokenBudgetExceeded { tokens_generated: 3, token_budget: 2, .. })));
                } else {
                    assert!(matches!(err.downcast_ref::<CoreProtocolError>(), Some(CoreProtocolError::BoundaryViolation(_))));
                }
            }
            assert!(worker.consumes.is_empty());
            assert!(!worker
                .prefills
                .iter()
                .any(|entry| entry.2 == POST_THINK_MODE_OPEN_FRAMING));
        }
    }
}

#[test]
fn stepped_and_batched_ordinary_bpe_closers_record_the_same_stop_delimiter() {
    let ids = [151_668, 301, 101];
    let mut captures = Vec::new();
    for raw in [
        RawMode::Unsupported,
        RawMode::Reply(GenerateRawTokensReply {
            emitted_token_ids: ids.to_vec(),
            text: "خبار</think>".into(),
            stop_reason: GenerationStopReason::StopDelimiter,
            seq_len_after: 10,
            final_mux_state: None,
            tensor_vm_any_active: None,
        }),
    ] {
        let stepped = matches!(raw, RawMode::Unsupported);
        let mut worker = PostThinkMockWorker::new_post_think(BankResolutionPolicy::AllRequestedMounted, raw);
        if stepped {
            worker.sampled_queue.extend(ids.into_iter().zip(["خبار", "</th", "ink>"])
                .map(|(id, piece)| (RelayPhase::ThinkingBody, id, piece.to_owned())));
        }
        let capture = drive_teacher_forced_or_on_policy_capture_turn(
            &mut worker, 0, &[CalibrationHistoryEntry::UserPrompt("Inspect.".into())],
            common::calibration_header(Mode::Probe),
            CalibrationPlanMode::OnPolicy { decode_policy: portia_runtime::TurnDecodePolicy::with_equal_limits(3) },
            probe_payload(), &CaptureRequest::none(),
        ).unwrap();
        let trace = capture.post_think.unwrap();
        assert_eq!(capture.generated_plan_line, "Check.");
        assert_eq!(trace.close, Some(CalibrationThinkingClose::ModelGenerated));
        let emission = trace.model_emission.as_ref().unwrap();
        assert_eq!(emission.stop_reason, Some(GenerationStopReason::StopDelimiter));
        assert_eq!(emission.text, "خبار</think>");
        assert_eq!(emission.token_ids, ids);
        assert_eq!(emission.span_tokens, Some([2, 5]));
        assert_eq!(trace.token_ids, [100, TOKEN_NEWLINE, 151_668, 301, 101]);
        assert!(!capture.spans[0].thinking_budget_forced);
        captures.push((capture.full_turn_wire, trace));
    }
    assert_eq!(captures[0], captures[1]);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn prop_post_think_replay_spans_match_completed_turn_and_episode_wire_byte_for_byte(
        mode_idx in 0usize..6usize,
        think_body in prop_oneof![
            Just(String::new()),
            Just("Check constraints.".to_string()),
            Just("Line 1 東京.\nLine 2 </sql> in thought.\n".to_string()),
            "[A-Za-z0-9_ ,.:;\\n]{0,60}",
        ],
        col in "[a-z_]{2,10}",
    ) {
        let mode = Mode::ALL[mode_idx];
        let payload = match mode {
            Mode::Probe | Mode::Read | Mode::Write => format!("SELECT {col} FROM t;"),
            Mode::Ask => format!("Confirm {col}?"),
            Mode::Result => serde_json::json!({"rows": [], "summary": col}).to_string(),
            Mode::Abstain => format!("{{\"reason\": \"{col}\"}}"),
        };

        let policy = BankResolutionPolicy::AllRequestedMounted;
        let mut relay = RelayMachine::with_wire_style(policy.clone(), QwenTurnWireStyle::PostThinkDirect, portia_sql_types::lexer::sql_has_unclosed_quote);
        relay.flush_harness_prefill(|_| vec![1]).unwrap();
        relay
            .step_thinking_body_span(vec![2], &think_body, Some(TOKEN_THINK_CLOSE), "</think>")
            .unwrap();
        relay.flush_harness_prefill(|_| vec![3]).unwrap();
        relay
            .step_trunk_token(100, &format!(" {}]", mode.as_str()))
            .unwrap();
        relay.flush_harness_prefill(|_| vec![4]).unwrap();
        relay.step_trunk_token(41, " Check.").unwrap();
        relay.step_trunk_token(TOKEN_NEWLINE, "\n").unwrap();
        relay.flush_harness_prefill(|_| vec![42]).unwrap();
        relay
            .step_trunk_token(5, &format!("{payload}\n{}", mode.route_tag().close_tag()))
            .unwrap();
        let completed = relay.into_completed_turn(|_| vec![6]).unwrap();

        let spans = emit_active_replay_spans_for_turn(
            0,
            completed.mode,
            &completed.thinking,
            &completed.plan,
            &completed.payload,
            &policy,
        );
        let concat: String = spans.iter().map(|s| s.text.as_str()).collect();
        prop_assert_eq!(&concat, &completed.full_wire_text);
        let recorded = emit_replay_spans_for_completed_turn(0, &completed, &policy).unwrap();
        let live_ids: Vec<_> = completed.spans.iter().flat_map(|span| span.token_ids.iter().map(|id| (span.consumer_bank, id))).collect();
        let replay_ids: Vec<_> = recorded.iter().flat_map(|span| span.token_ids.iter().map(|id| (span.resolved_bank, id))).collect();
        prop_assert_eq!(live_ids, replay_ids);
        prop_assert_eq!(recorded.iter().map(|span| span.text.as_str()).collect::<String>(), &completed.full_wire_text[..]);
        let mut partial = completed.clone();
        partial.spans[0].token_ids.clear();
        let error = emit_replay_spans_for_completed_turn(0, &partial, &policy).unwrap_err();
        prop_assert!(
            matches!(&error, portia_runtime::RuntimeError::InvalidCoroutineTransition { message }
                if message == "missing token IDs for nonempty record 0 (TurnOpenPrefill)"),
            "unexpected replay rejection: {error:?}"
        );

        // Verify JSON-RPC WorkerRequest::Prefill round-trip preserves every PostThinkDirect span verbatim!
        for s in &spans {
            let req = WorkerRequest::Prefill {
                token_batches: Vec::new(),
                bank: s.resolved_bank,
                pen: s.pen,
                text: s.to_wire_chunk(),
                reset_kv: false,
                capture_layers: Vec::new(),
                capture_sites: Vec::new(),
                capture_residual: false,
            };
            let wire_json = serde_json::to_string(&req).unwrap();
            let back: WorkerRequest = serde_json::from_str(&wire_json).unwrap();
            let WorkerRequest::Prefill { text, bank, pen, .. } = back else { unreachable!() };
            prop_assert_eq!(text.as_str(), s.text.as_str());
            prop_assert_eq!(bank, s.resolved_bank);
            prop_assert_eq!(pen, s.pen);
        }

        // Episode-level replay parity:
        let mut events = vec![SessionEvent {
            mode: completed.mode,
            route: completed.route,
            thinking: completed.thinking.clone(),
            plan: completed.plan.clone(),
            payload: completed.payload.clone(),
            action: completed.action.clone(),
            observation: common::MockObs::ok_json("ev-0".into(), completed.mode, serde_json::json!({"ok":true})),
            ask_widget: None,
        }];
        if !matches!(mode, Mode::Result | Mode::Abstain) {
            let res_payload = r#"{"rows":[],"summary":"Done."}"#.to_string();
            events.push(SessionEvent {
                mode: Mode::Result,
                route: Mode::Result.route_tag(),
                thinking: String::new(),
                plan: "All verified.".to_string(),
                payload: res_payload.clone(),
                action: portia_core::relay::TypedTurnAction::parse_for_mode(Mode::Result, &res_payload).unwrap(),
                observation: common::MockObs::ok_json("ev-1".into(), Mode::Result, serde_json::json!({})),
                ask_widget: None,
            });
        }
        let prompt = "Inspect t.";
        let ep_spans = emit_replay_spans_for_episode(
            0,
            prompt,
            KvPrefillDisposition::ResetSessionKv,
            &events,
            &policy,
        )
        .unwrap();
        let ep_wire: String = ep_spans.iter().map(|s| s.text.as_str()).collect();
        prop_assert!(ep_wire.starts_with(&format_user_prompt_envelope(prompt)));
        let closed_chat = format!("{ep_wire}<|im_start|>user\nnext<|im_end|>\n");
        validate_alternating_chatml_roles(&closed_chat).unwrap();
    }
}

#[test]
fn qwen3_straddled_mode_token_replays_under_next_bank() {
    let family = "Qwen/Qwen3-0.6B".parse().unwrap();
    let tokens = portia_core::bpe::QwenThinkingTokens::for_family(Some(&family));
    for policy in [BankResolutionPolicy::AllRequestedMounted, BankResolutionPolicy::UnpatchedBaseTrunk] {
        let mut relay = RelayMachine::for_qwen_turn(policy.clone(), QwenTurnWireStyle::PostThinkDirect, tokens, portia_sql_types::lexer::sql_has_unclosed_quote);
        relay.flush_harness_prefill(|_| vec![100]).unwrap();
        relay.step_trunk_token(QWEN3_THINK_CLOSE, "</think>").unwrap();
        relay.flush_harness_prefill(|_| vec![271, 58, 22808, 25]).unwrap();
        relay.step_trunk_token(4457, " Read").unwrap();
        let handoff = relay.plan_sampled_trunk_token(921, "]\n").unwrap();
        let bank = CartridgeBank::ModePlan(Mode::Read);
        assert_eq!(handoff.requested_producer_bank, CartridgeBank::OrientTrunk);
        assert_eq!(handoff.requested_consume_bank, bank);
        assert_eq!(handoff.consume_bank, policy.resolve(bank));
        let suffix = relay.flush_harness_prefill(|_| vec![50]).unwrap().unwrap();
        assert_eq!(suffix.text, "Plan:");
        relay.step_trunk_token(42, " Check.").unwrap();
        let end = relay.plan_sampled_trunk_token(4710, " \n\n").unwrap();
        assert_eq!((end.span.text.as_str(), end.span.token_ids.as_slice()), (" \n\n", [4710].as_slice()));
        relay.flush_harness_prefill(|_| vec![99]).unwrap();
        relay.step_trunk_token(55, "SELECT 1;").unwrap();
        relay.step_trunk_token(88, "\n</sql>").unwrap();
        let turn = relay.into_completed_turn(|_| vec![151645, 198]).unwrap();
        let spans = emit_replay_spans_for_completed_turn(0, &turn, &policy).unwrap();
        let next = &spans[2];
        assert_eq!(next.token_ids.first(), Some(&921));
        assert_eq!(next.requested_bank, bank);
        assert!(next.text.starts_with("]\n"));
        assert_eq!(spans.iter().map(|s| s.text.as_str()).collect::<String>(), turn.full_wire_text);
    }
}

#[test]
fn on_policy_capture_preserves_checkpoint_plan_token_ids_and_bytes() {
    use common::{RecordedOp, ScriptedWorker};
    for (model, original, piece) in [
        ("Qwen/Qwen3.5-4B-Base", 4558, " \n\n"),
        ("Qwen/Qwen3.5-4B-Base", 1358, "\n\n\n"),
        ("Qwen/Qwen3-4B-Base", 4710, " \n\n"),
        ("Qwen/Qwen3-4B-Base", 1406, "\n\n\n"),
    ] {
        let mut worker = ScriptedWorker::new(BankResolutionPolicy::AllRequestedMounted);
        worker.provenance.resolved_model_family = Some(model.parse().unwrap());
        let think = portia_core::bpe::QwenThinkingTokens::for_family(worker.provenance.resolved_model_family.as_ref()).think_close;
        worker.samples.extend([(think, "</think>".into(), vec![]), (71, " Check".to_owned(), vec![]), (original, piece.to_owned(), vec![])]);
        let capture = drive_teacher_forced_or_on_policy_capture_turn(
            &mut worker,
            0,
            &[CalibrationHistoryEntry::UserPrompt("Inspect.".into())],
            common::calibration_header(Mode::Probe),
            CalibrationPlanMode::OnPolicy { decode_policy: portia_runtime::TurnDecodePolicy::with_equal_limits(2) },
            probe_payload(),
            &CaptureRequest::none(),
        ).unwrap();
        let close = capture.plan_rows.last().unwrap();
        assert!(close.is_close_boundary);
        assert_eq!((close.sampled_token_id, close.target_token_id, close.token_piece.as_str()), (original, original, piece));
        assert_eq!(capture.spans[2].token_ids.last(), Some(&original));
        assert!(capture.spans[2].text.ends_with(piece));
        assert!(worker.ops.iter().any(|op| matches!(op, RecordedOp::ConsumeToken { bank: CartridgeBank::ModePlan(Mode::Probe), token_id, .. } if *token_id == original)));
    }
}
