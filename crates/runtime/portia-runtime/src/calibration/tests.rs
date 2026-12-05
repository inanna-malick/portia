//! Unit tests for [`super::drive_teacher_forced_or_on_policy_capture_turn`] over typed
//! [`super::CalibrationHistoryEntry`] slices (`calibration_tests`).

use super::*;
use crate::stdio_client::{ConsumeTokenOutcome, PrefillOutcome, SampledTokenOutcome};
use crate::wire::ObservationWireChunk;
use portia_core::bpe::{TOKEN_CLOSE_BRACKET, TOKEN_NEWLINE};

fn fixture_header(mode: Mode) -> CalibrationTurnTokens {
    let pieces = match mode {
        Mode::Probe => vec![(74636, " Probe")],
        Mode::Read => vec![(4310, " Read")],
        Mode::Result => vec![(5536, " Result")],
        _ => unreachable!("unused fixture mode"),
    };
    CalibrationTurnTokens::new(mode, pieces.into_iter().chain([(TOKEN_CLOSE_BRACKET, "]")])
        .map(|(id, text)| (id, text.to_owned())).collect(), TOKEN_NEWLINE).unwrap()
}
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{GrammarCartridgeSpec, Mode, PrefillSegmentKind};
use std::collections::VecDeque;

struct BudgetExhaustedPlanWorker {
    policy: BankResolutionPolicy,
    sampled_plan: VecDeque<(u32, &'static str)>,
    consumed_log: Vec<(CartridgeBank, u32)>,
    prefill_log: Vec<(CartridgeBank, KvPrefillDisposition, String)>,
}

impl WorkerTransport for BudgetExhaustedPlanWorker {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        self.policy.clone()
    }
    fn reset_session(&mut self) -> Result<()> {
        Ok(())
    }
    fn reset_task_state(&mut self) -> Result<()> {
        Ok(())
    }
    fn prefill(
        &mut self,
        bank: CartridgeBank,
        _pen: PenOwner,
        chunk: NormalizedWireChunk,
        kv: KvPrefillDisposition,
        _cap: &CaptureRequest,
    ) -> Result<PrefillOutcome> {
        self.prefill_log
            .push((bank, kv, chunk.as_str().to_string()));
        Ok(PrefillOutcome {
            token_ids: vec![10, 11],
            top_token_ids: vec![77, 88],
            ..PrefillOutcome::default()
        })
    }
    fn prefill_token_batches(
        &mut self, bank: CartridgeBank, _pen: PenOwner, batches: &[Vec<u32>], _kv: KvPrefillDisposition,
    ) -> Result<()> {
        self.consumed_log.extend(batches.iter().flatten().map(|&token| (bank, token)));
        Ok(())
    }
    fn sample_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        phase: RelayPhase,
        _allowed: Option<Vec<u32>>,
        _grammar: Option<GrammarCartridgeSpec>,
        _sampling: Option<crate::ThinkingSampling>,
    ) -> Result<SampledTokenOutcome> {
        if phase == RelayPhase::ThinkingBody {
            let id = portia_core::bpe::TOKEN_THINK_CLOSE;
            return Ok(SampledTokenOutcome { token_id: id, token_piece: "</think>".into(), token_ids: vec![id], top_token_ids: vec![id] });
        }
        assert_eq!(phase, RelayPhase::PlanBody, "unexpected sample phase");
        let (tid, piece) = self.sampled_plan.pop_front().expect("queued plan token");
        Ok(SampledTokenOutcome {
            token_id: tid,
            token_piece: piece.to_string(),
            token_ids: vec![tid],
            top_token_ids: vec![tid, 99],
        })
    }
    fn consume_token(
        &mut self,
        bank: CartridgeBank,
        _pen: PenOwner,
        token_id: u32,
        _cap: &CaptureRequest,
    ) -> Result<ConsumeTokenOutcome> {
        self.consumed_log.push((bank, token_id));
        Ok(ConsumeTokenOutcome {
            token_ids: vec![token_id],
            top_token_ids: vec![77, 88],
            ..ConsumeTokenOutcome::default()
        })
    }
}


#[test]
fn batched_payload_replay_matches_per_token_state_and_cuts_worker_calls() {
    struct PayloadReplayWorker {
        policy: BankResolutionPolicy,
        forwarded: u32,
        consume_calls: usize,
        batch_calls: usize,
    }

    impl PayloadReplayWorker {
        fn new() -> Self {
            Self {
                policy: BankResolutionPolicy::AllRequestedMounted,
                forwarded: 0,
                consume_calls: 0,
                batch_calls: 0,
            }
        }
        fn total_calls(&self) -> usize {
            self.consume_calls + self.batch_calls
        }
        fn state(&self) -> Vec<u32> {
            vec![self.forwarded * 7 + 1, self.forwarded * 7 + 2]
        }
    }

    impl WorkerTransport for PayloadReplayWorker {
        fn bank_resolution_policy(&self) -> BankResolutionPolicy {
            self.policy.clone()
        }
        fn reset_session(&mut self) -> Result<()> {
            Ok(())
        }
        fn reset_task_state(&mut self) -> Result<()> {
            Ok(())
        }
        fn prefill(
            &mut self,
            _bank: CartridgeBank,
            _pen: PenOwner,
            _chunk: NormalizedWireChunk,
            _kv: KvPrefillDisposition,
            _cap: &CaptureRequest,
        ) -> Result<PrefillOutcome> {
            unreachable!("forced payload replay forwards token IDs only")
        }
        fn prefill_token_batches_with_capture(
            &mut self,
            _bank: CartridgeBank,
            _pen: PenOwner,
            batches: &[Vec<u32>],
            _kv: KvPrefillDisposition,
            _cap: &CaptureRequest,
        ) -> Result<PrefillOutcome> {
            self.batch_calls += 1;
            let ids: Vec<u32> = batches.iter().flatten().copied().collect();
            self.forwarded += ids.len() as u32;
            Ok(PrefillOutcome { token_ids: ids, top_token_ids: self.state(), ..PrefillOutcome::default() })
        }
        fn sample_token(
            &mut self,
            _bank: CartridgeBank,
            _pen: PenOwner,
            _phase: RelayPhase,
            _allowed: Option<Vec<u32>>,
            _grammar: Option<GrammarCartridgeSpec>,
            _sampling: Option<crate::ThinkingSampling>,
        ) -> Result<SampledTokenOutcome> {
            unreachable!("forced payload replay samples nothing")
        }
        fn consume_token(
            &mut self,
            _bank: CartridgeBank,
            _pen: PenOwner,
            token_id: u32,
            _cap: &CaptureRequest,
        ) -> Result<ConsumeTokenOutcome> {
            self.consume_calls += 1;
            self.forwarded += 1;
            Ok(ConsumeTokenOutcome {
                token_ids: vec![token_id],
                top_token_ids: self.state(),
                ..ConsumeTokenOutcome::default()
            })
        }
    }

    let mut body: Vec<(u32, String)> = vec![(900, "INSERT".to_string())];
    for index in 0..38u32 {
        body.push((901 + index, format!(" v{index},")));
    }
    body.push((999, ";".to_string()));
    let close = vec![(198, "\n".to_string()), (7000, "</sql>".to_string())];
    let total_tokens = body.len() + close.len();
    let mut worker = PayloadReplayWorker::new();
    let mut layers = Default::default();
    let mut tops: Vec<u32> = worker.state();
    let (body_steps, close_steps, boundaries) = super::forced::resolve_forced_payload_tokens(
        &mut worker,
        Mode::Probe,
        ForcedPayloadSpec { body_tokens: body.clone(), close_tag_tokens: close.clone() },
        &CaptureRequest::none(),
        &mut layers,
        &mut tops,
    )
    .expect("forced payload replay");
    let rows: Vec<(usize, u32, Option<u32>, u32)> = boundaries
        .keys()
        .map(|&pos| {
            let step = if pos < body_steps.steps.len() {
                body_steps.steps[pos].as_ref()
            } else {
                close_steps.steps[pos - body_steps.steps.len()].as_ref()
            }
            .expect("boundary position records a forced step");
            (pos, step.target_token_id, step.unmasked_top_token_id, step.competitor_token_id)
        })
        .collect();
    // Position `pos` observes the state left by the single forward ending just before it, so the
    // canonical replay must reproduce the mock's `7 * pos + 1` / `7 * pos + 2` exactly.
    let expected: Vec<(usize, u32, Option<u32>, u32)> = boundaries
        .keys()
        .map(|&pos| {
            let target = body.iter().chain(&close).nth(pos).expect("boundary inside payload").0;
            (pos, target, Some(pos as u32 * 7 + 1), pos as u32 * 7 + 1)
        })
        .collect();
    let calls = worker.total_calls();
    let boundary_count = boundaries.len();

    assert_eq!(rows, expected, "boundary rows must equal per-token forward states");
    assert_eq!(calls, boundary_count, "one worker call per captured segment");
    assert!(
        calls * 3 <= total_tokens,
        "batching must cut worker calls at least threefold: {calls} vs {total_tokens}"
    );
}

#[test]
fn on_policy_plan_budget_exhaustion_consumes_token_newline_for_kv_replay_parity() {
    let mut worker = BudgetExhaustedPlanWorker {
        policy: BankResolutionPolicy::UnpatchedBaseTrunk,
        sampled_plan: VecDeque::from([(501, " Inspect"), (502, " catalog")]),
        consumed_log: Vec::new(),
        prefill_log: Vec::new(),
    };
    let history = [CalibrationHistoryEntry::UserPrompt("Show tables.".into())];
    let cap = drive_teacher_forced_or_on_policy_capture_turn(
        &mut worker,
        0,
        &history,
        fixture_header(Mode::Probe),
        CalibrationPlanMode::OnPolicy { decode_policy: crate::TurnDecodePolicy::with_equal_limits(2) },
        ForcedPayloadSpec {
            body_tokens: vec![(700, "SHOW TABLES;".to_string())],
            close_tag_tokens: vec![(198, "\n".to_string()), (701, "</sql>".to_string())],
        },
        &CaptureRequest::none(),
    )
    .expect("capture turn");

    assert_eq!(cap.generated_plan_line, "Inspect catalog");
    assert_eq!(cap.spans[2].text, "\nPlan: Inspect catalog\n");
    assert_eq!(
        cap.spans[2].token_ids,
        vec![10, 11, 501, 502, TOKEN_NEWLINE]
    );
    assert!(worker.consumed_log.windows(3).any(|w| {
        w == [
            (CartridgeBank::Base, 501),
            (CartridgeBank::Base, 502),
            (CartridgeBank::Base, TOKEN_NEWLINE),
        ]
    }));
}

#[test]
fn capture_preserves_mode_straddle_and_double_newline_across_settled_tail() {
    let mut worker = BudgetExhaustedPlanWorker {
        policy: BankResolutionPolicy::AllRequestedMounted,
        sampled_plan: VecDeque::new(),
        consumed_log: Vec::new(),
        prefill_log: Vec::new(),
    };
    let header = CalibrationTurnTokens::new(
        Mode::Read, vec![(4310, " Read".into()), (901, "]\n".into())], TOKEN_NEWLINE,
    ).unwrap();
    let capture = drive_teacher_forced_or_on_policy_capture_turn(
        &mut worker, 0, &[CalibrationHistoryEntry::UserPrompt("Count rows.".into())], header,
        CalibrationPlanMode::TeacherForced {
            thinking: "Find rows".into(), thinking_tokens: vec![(701, "Find rows".into())],
            plan_line: "Count rows.".into(), plan_tokens: vec![(801, " Count rows.".into()), (271, "\n\n".into())],
        },
        ForcedPayloadSpec {
            body_tokens: vec![(802, "SELECT 1;".into())],
            close_tag_tokens: vec![(803, "\n</sql>".into())],
        },
        &CaptureRequest::none(),
    ).unwrap();
    assert_eq!(capture.spans[1].token_ids, [10, 11, 4310]);
    assert_eq!(capture.router_background.len(), 1);
    assert_eq!(capture.plan_token_start, Some(3));
    assert_eq!(capture.spans[2].token_ids, [901, 10, 11, 801, 271]);
    assert_eq!(capture.spans[2].text, "]\nPlan: Count rows.\n\n");
    assert_eq!(capture.plan_rows[1].target_token_id, 271);
    assert!(capture.plan_rows[1].is_close_boundary);
    assert_eq!(capture.generated_plan_line, "Count rows.");
    assert_eq!(capture.settled_tail_spans[0].token_ids, [4310]);
    assert_eq!(capture.spans[2..], capture.settled_tail_spans[1..]);
    let settled = capture.into_history_entry();
    let CalibrationHistoryEntry::RecordedAssistantTurn { spans } = &settled else { unreachable!() };
    assert!(spans[0].token_ids.is_empty());
    assert_eq!(spans[4].token_ids, [803, 10, 11]);
    let expected_tail: Vec<_> = spans[1..].iter()
        .flat_map(|s| s.token_ids.iter().map(|&id| (s.resolved_bank, id))).collect();
    worker.consumed_log.clear();
    worker.prefill_log.clear();
    let tape = history::prefill_history(&mut worker, None, &[
        CalibrationHistoryEntry::UserPrompt("Count rows.".into()), settled,
        CalibrationHistoryEntry::UserPrompt("Again.".into()),
    ]).unwrap();
    assert_eq!(worker.consumed_log, expected_tail);
    assert_eq!(worker.prefill_log.len(), 3);
    assert_eq!(worker.prefill_log[1].2, portia_core::relay::SETTLED_TURN_OPEN_MODE_FRAMING);
    assert_eq!(tape[1].token_ids, [10, 11]);
    assert_eq!(tape[2].token_ids, [4310]);
}

#[test]
fn sentence_end_plan_capture_typed_history_prefill_parity_and_after_select_boundaries_hold() {
    assert!(plan_ended_complete_sentence(" Inspect primary table schema."));
    assert!(plan_ended_complete_sentence(" 対象のテーブル構造を安全に確認してから検索を実行する。"));
    assert!(!plan_ended_complete_sentence(" Short plan."));
    assert!(!plan_ended_complete_sentence(" Step 1. Inspect table 2."));

    let history = [
        CalibrationHistoryEntry::UserPrompt("<schema>t(id)</schema>\nCheck t.".into()),
        CalibrationHistoryEntry::AssistantTurn {
            mode: Mode::Probe,
            plan: "Inspect.".into(),
            payload: "SHOW TABLES;".into(),
        },
        CalibrationHistoryEntry::ToolObs(ObservationWireChunk::from_tool_response_json(
            Mode::Probe,
            "{\"ok\":true}",
        )),
    ];
    let mut worker = BudgetExhaustedPlanWorker {
        policy: BankResolutionPolicy::AllRequestedMounted,
        sampled_plan: VecDeque::from([
            (510, " Inspect primary table schema."),
            (511, " Now keep rambling forever"),
        ]),
        consumed_log: Vec::new(),
        prefill_log: Vec::new(),
    };
    let cap = drive_teacher_forced_or_on_policy_capture_turn(
        &mut worker,
        1,
        &history,
        fixture_header(Mode::Read),
        CalibrationPlanMode::OnPolicy { decode_policy: crate::TurnDecodePolicy::with_equal_limits(8) },
        ForcedPayloadSpec {
            body_tokens: vec![
                (700, "SELECT".into()),
                (701, " country".into()),
                (702, " FROM t;".into()),
            ],
            close_tag_tokens: vec![(198, "\n".into()), (703, "</sql>".into())],
        },
        &CaptureRequest::none(),
    )
    .expect("ramble stop");
    assert_eq!(cap.generated_plan_line, "Inspect primary table schema.");
    assert_eq!(cap.plan_rows.len(), 2);
    assert!(!cap.plan_rows[0].is_close_boundary && cap.plan_rows[1].is_close_boundary);
    assert_eq!(cap.plan_rows[1].target_token_id, TOKEN_NEWLINE);
    assert_eq!(cap.plan_rows[1].competitor_token_id, 511);

    let b_tags: Vec<String> = cap
        .payload_rows
        .iter()
        .map(|r| r.boundary.to_string())
        .collect();
    assert_eq!(
        b_tags,
        vec!["opener", "after_select", "background", "close_0", "close_1"]
    );
    assert!(worker.prefill_log[0].1.should_reset_kv());
    assert!(worker
        .prefill_log
        .iter()
        .skip(1)
        .all(|(_, kv, _)| !kv.should_reset_kv()));
    assert!(!worker.prefill_log.iter().any(|(b, _, _)| *b
        == CartridgeBank::PrefillSegment(PrefillSegmentKind::Schema)));
    assert!(worker.prefill_log.iter().any(|(b, _, _)| *b
        == CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs)));
    validate_alternating_chatml_roles(&format!(
        "{}<|im_start|>user\ndone<|im_end|>\n",
        cap.full_turn_wire
    ))
    .unwrap();
}

#[test]
fn after_select_uses_the_first_bpe_step_of_a_direct_projection() {
    fn check(pieces: &[&str], target: Option<usize>, omitted: &[usize], background: &[usize]) {
        let tokens: Vec<_> = pieces.iter().map(|p| (1, (*p).to_owned())).collect();
        let close = [(2, "\n".into()), (3, "</sql>".into())];
        let bounds = classify_payload_capture_boundaries(&tokens, &close);
        let targets: Vec<_> = bounds
            .iter()
            .filter_map(|(i, b)| (b == &CaptureBoundary::AfterSelect).then_some(*i))
            .collect();
        assert_eq!(targets, target.into_iter().collect::<Vec<_>>(), "{pieces:?}");
        assert_eq!(bounds.get(&0), Some(&CaptureBoundary::Opener));
        for &index in omitted {
            assert!(!bounds.contains_key(&index), "{pieces:?} step {index}");
        }
        for &index in background {
            assert_eq!(bounds.get(&index), Some(&CaptureBoundary::Background), "{pieces:?}");
        }
        for subtoken_index in 0..close.len() {
            assert_eq!(
                bounds.get(&(pieces.len() + subtoken_index)),
                Some(&CaptureBoundary::CloseTag { subtoken_index })
            );
        }
    }

    for column in [" country", " counted_items", " Count", " \"COUNT\"", " `COUNT`"] {
        check(&["SELECT", column, " FROM t;"], Some(1), &[], &[2]);
    }
    check(&["SELECT", " co", "untry", " FROM t;"], Some(1), &[], &[2, 3]);
    check(&["sE", "lEcT", " ", " co", "untry", " FROM t;"], Some(3), &[1, 2], &[4, 5]);
    check(&["SELECT ", "", "国", "名", " FROM t;"], Some(1), &[], &[2, 3, 4]);
    check(&["/*ä*/\n", "SELECT", " t", ".", "\"é\"", " AS x FROM t;"], Some(2), &[1], &[3, 4, 5]);
    check(&["SELECT co", "untry", " FROM t;"], None, &[1], &[2]);
    check(&["SEL", "ECT co", "untry", " FROM t;"], None, &[1, 2], &[3]);
    check(&["SELECT", " /* SELECT */ ", "country", " FROM t;"], Some(2), &[1], &[3]);
    check(&["SELECT", " t", ".", "*", " FROM t;"], None, &[1], &[2, 3, 4]);
    check(&["SELECT", " CO", "UNT", "(", "*", ");"], None, &[1], &[2, 3, 4, 5]);
    check(&["SELECT", " CO", "UNT", " /*x*/ ", "(a) FROM t;"], None, &[1], &[2, 3, 4]);
    for expr in [" SUM(a)", " *", " DISTINCT a", " ALL a", " 1", " a+b", " 'abc'"] {
        check(&["SELECT", expr, " FROM t;"], None, &[1], &[2]);
    }
    let prose = [(1, "SELECT".into()), (2, " country".into()), (3, " from the menu.".into())];
    let close = [(4, "\n</to_user>".into())];
    assert_eq!(
        classify_payload_capture_boundaries(&prose, &close).get(&1),
        Some(&CaptureBoundary::Background),
    );
}

#[test]
fn select_cursor_disjointness_split_utf8_wire_forcing_and_straddled_post_plan_framing_hold() {
    // 1. `SELECT COUNT(*)` and `SELECT *` never dump `pos = 1` (`AfterSelect` cursor) into `Background`:
    let close = vec![(198, "\n".to_string()), (703, "</sql>".to_string())];
    let count_bounds = classify_payload_capture_boundaries(
        &[
            (4703, "SELECT".into()),
            (23241, " COUNT".into()),
            (27733, "(*)".into()),
            (4154, " FROM t;".into()),
        ],
        &close,
    );
    assert_eq!(count_bounds.get(&0), Some(&CaptureBoundary::Opener));
    assert_eq!(count_bounds.get(&1), None, "pos=1 on SELECT COUNT(*) must stay omitted, never Background");
    assert_eq!(count_bounds.get(&2), Some(&CaptureBoundary::Background));

    let star_bounds = classify_payload_capture_boundaries(
        &[
            (4703, "SELECT".into()),
            (219, " *".into()),
            (4154, " FROM t;".into()),
        ],
        &close,
    );
    assert_eq!(star_bounds.get(&1), None, "pos=1 on SELECT * must stay omitted, never Background");
    assert_eq!(star_bounds.get(&2), Some(&CaptureBoundary::Background));

    let quoted_col_bounds = classify_payload_capture_boundaries(
        &[
            (4703, "SELECT".into()),
            (328, " \"".into()),
            (1310, "order\"".into()),
            (4154, " FROM t;".into()),
        ],
        &close,
    );
    assert_eq!(quoted_col_bounds.get(&1), Some(&CaptureBoundary::AfterSelect));

    let probe_bounds = classify_payload_capture_boundaries(
        &[
            (900, "SHOW".into()),
            (901, " TABLES".into()),
            (26, ";".into()),
        ],
        &close,
    );
    assert_eq!(probe_bounds.get(&1), Some(&CaptureBoundary::Background));

    // 2. `ForcedPayloadSpec` handles split multibyte UTF-8 tokens emitting `""` intermediate pieces
    //    AND `step_calibration_plan` handles straddled post-plan framing without duplicating `</think>\n`:
    struct SplitUtf8AndStraddledPlanWorker {
        samples: VecDeque<(RelayPhase, u32, &'static str)>,
        prefills: Vec<(CartridgeBank, String)>,
        consumed: Vec<(CartridgeBank, u32)>,
    }
    impl WorkerTransport for SplitUtf8AndStraddledPlanWorker {
        fn bank_resolution_policy(&self) -> BankResolutionPolicy {
            BankResolutionPolicy::AllRequestedMounted
        }
        fn reset_session(&mut self) -> Result<()> {
            Ok(())
        }
        fn reset_task_state(&mut self) -> Result<()> {
            Ok(())
        }
        fn prefill(
            &mut self,
            bank: CartridgeBank,
            _pen: PenOwner,
            chunk: NormalizedWireChunk,
            _kv: KvPrefillDisposition,
            _cap: &CaptureRequest,
        ) -> Result<PrefillOutcome> {
            self.prefills.push((bank, chunk.as_str().to_string()));
            Ok(PrefillOutcome {
                token_ids: vec![1],
                top_token_ids: vec![88, 99],
                ..PrefillOutcome::default()
            })
        }
        fn prefill_token_batches_with_capture(
            &mut self,
            bank: CartridgeBank,
            _pen: PenOwner,
            batches: &[Vec<u32>],
            _kv: KvPrefillDisposition,
            _cap: &CaptureRequest,
        ) -> Result<PrefillOutcome> {
            let token_ids: Vec<u32> = batches.iter().flatten().copied().collect();
            self.consumed.extend(token_ids.iter().map(|&tid| (bank, tid)));
            Ok(PrefillOutcome {
                token_ids,
                top_token_ids: vec![88, 99],
                ..PrefillOutcome::default()
            })
        }
        fn sample_token(
            &mut self,
            _bank: CartridgeBank,
            _pen: PenOwner,
            phase: RelayPhase,
            _allowed: Option<Vec<u32>>,
            _grammar: Option<GrammarCartridgeSpec>,
            _sampling: Option<crate::ThinkingSampling>,
        ) -> Result<SampledTokenOutcome> {
            let (exp_phase, tid, piece) = self.samples.pop_front().expect("queued sample");
            assert_eq!(phase, exp_phase);
            Ok(SampledTokenOutcome {
                token_id: tid,
                token_piece: piece.to_string(),
                token_ids: vec![tid],
                top_token_ids: vec![tid, 77],
            })
        }
        fn consume_token(
            &mut self,
            bank: CartridgeBank,
            _pen: PenOwner,
            token_id: u32,
            _cap: &CaptureRequest,
        ) -> Result<ConsumeTokenOutcome> {
            self.consumed.push((bank, token_id));
            Ok(ConsumeTokenOutcome {
                token_ids: vec![token_id],
                top_token_ids: vec![88, 99],
                ..ConsumeTokenOutcome::default()
            })
        }
    }

    let mut w = SplitUtf8AndStraddledPlanWorker {
        samples: VecDeque::from([
            (RelayPhase::ThinkingBody, portia_core::bpe::TOKEN_THINK_CLOSE, "</think>"),
            (RelayPhase::PlanBody, 601, " Inspect squid.\n<"),
        ]),
        prefills: Vec::new(),
        consumed: Vec::new(),
    };
    let history = [CalibrationHistoryEntry::UserPrompt("Find squid.".into())];
    let out = drive_teacher_forced_or_on_policy_capture_turn(
        &mut w,
        0,
        &history,
        fixture_header(Mode::Read),
        CalibrationPlanMode::OnPolicy { decode_policy: crate::TurnDecodePolicy::with_equal_limits(4) },
        ForcedPayloadSpec {
            body_tokens: vec![(701, "SELECT '".into()), (702, "".into()), (703, "🦑';".into())],
            close_tag_tokens: vec![(198, "\n".into()), (704, "</sql>".into())],
        },
        &CaptureRequest::none(),
    )
    .expect("split UTF-8 & straddled plan capture");
    assert_eq!(out.generated_plan_line, "Inspect squid.");
    assert_eq!(out.spans[2].resolved_bank, CartridgeBank::ModePlan(Mode::Read));
    assert_eq!(out.spans[2].text, "\nPlan: Inspect squid.\n<");
    assert_eq!(out.spans[2].token_ids, [1, 601]);
    assert_eq!(out.spans[3].resolved_bank, CartridgeBank::ModePayload(Mode::Read));
    assert_eq!(out.spans[3].text, "sql>\nSELECT '🦑';\n");
    assert_eq!(out.spans[3].token_ids, [1, 701, 702, 703, 198]);
    // The opening bracket was already consumed with the final plan token.
    assert!(w
        .prefills
        .contains(&(CartridgeBank::ModePayload(Mode::Read), "sql>\n".to_string())));
    assert!(!w
        .prefills
        .contains(&(CartridgeBank::ModePayload(Mode::Read), "</think>\n<sql>\n".to_string())));
    assert_eq!(w.consumed.last(), Some(&(CartridgeBank::Base, 704)));
}

#[test]
fn calibration_prefix_slot_cache_reuses_longest_prefix_evicts_lru_at_6_slots_and_resets_world() {
    use std::collections::BTreeMap;

    #[derive(Default)]
    struct KvSlotMockWorker {
        active_slot: String,
        slots: BTreeMap<String, String>,
        untraced_prefill_calls: usize,
        clones: Vec<(String, String)>,
        drops: Vec<String>,
        resets: usize,
    }

    impl KvSlotMockWorker {
        fn new() -> Self {
            Self {
                active_slot: "default".to_string(),
                slots: BTreeMap::from([("default".to_string(), String::new())]),
                ..Self::default()
            }
        }
    }

    impl WorkerTransport for KvSlotMockWorker {
        fn bank_resolution_policy(&self) -> BankResolutionPolicy {
            BankResolutionPolicy::UnpatchedBaseTrunk
        }
        fn reset_session(&mut self) -> Result<()> {
            self.resets += 1;
            self.slots.insert(self.active_slot.clone(), String::new());
            Ok(())
        }
        fn reset_task_state(&mut self) -> Result<()> {
            Ok(())
        }
        fn select_kv_slot(&mut self, kv_slot: &str) {
            let trimmed = kv_slot.trim();
            self.active_slot = if trimmed.is_empty() {
                "default".to_string()
            } else {
                trimmed.to_string()
            };
            self.slots.entry(self.active_slot.clone()).or_default();
        }
        fn clone_kv_slot(&mut self, src_slot: &str, dst_slot: &str) -> Result<bool> {
            self.clones
                .push((src_slot.to_string(), dst_slot.to_string()));
            let Some(buf) = self.slots.get(src_slot).cloned() else {
                return Ok(false);
            };
            self.slots.insert(dst_slot.to_string(), buf);
            Ok(true)
        }
        fn drop_kv_slot(&mut self, kv_slot: &str) -> Result<bool> {
            self.drops.push(kv_slot.to_string());
            Ok(self.slots.remove(kv_slot).is_some())
        }
        fn prefill(
            &mut self,
            _bank: CartridgeBank,
            _pen: PenOwner,
            chunk: NormalizedWireChunk,
            kv: KvPrefillDisposition,
            _cap: &CaptureRequest,
        ) -> Result<PrefillOutcome> {
            let buf = self.slots.entry(self.active_slot.clone()).or_default();
            if kv.should_reset_kv() {
                buf.clear();
            }
            buf.push_str(chunk.as_str());
            Ok(PrefillOutcome {
                token_ids: vec![10],
                top_token_ids: vec![80, 81],
                ..PrefillOutcome::default()
            })
        }
        fn prefill_untraced(
            &mut self,
            bank: CartridgeBank,
            pen: PenOwner,
            chunk: NormalizedWireChunk,
            kv: KvPrefillDisposition,
        ) -> Result<PrefillOutcome> {
            if chunk.as_str() != TURN_CLOSE_SUFFIX && !chunk.as_str().ends_with("</think>") {
                self.untraced_prefill_calls += 1;
            }
            self.prefill(bank, pen, chunk, kv, &CaptureRequest::none())
        }
        fn sample_token(
            &mut self,
            _bank: CartridgeBank,
            _pen: PenOwner,
            _phase: RelayPhase,
            _allowed: Option<Vec<u32>>,
            _grammar: Option<GrammarCartridgeSpec>,
            _sampling: Option<crate::ThinkingSampling>,
        ) -> Result<SampledTokenOutcome> {
            unreachable!("teacher-forced test should not sample")
        }
        fn consume_token(
            &mut self,
            _bank: CartridgeBank,
            _pen: PenOwner,
            token_id: u32,
            _cap: &CaptureRequest,
        ) -> Result<ConsumeTokenOutcome> {
            let piece = match token_id {
                x if x == TOKEN_CLOSE_BRACKET => "]",
                x if x == TOKEN_NEWLINE => "\n",
                74636 => " Probe",
                4310 => " Read",
                301 => " Inspect.",
                401 => "SHOW TABLES;",
                402 => "</sql>",
                403 => "SELECT 1;",
                _ => "?",
            };
            self.slots
                .entry(self.active_slot.clone())
                .or_default()
                .push_str(piece);
            Ok(ConsumeTokenOutcome {
                token_ids: vec![token_id],
                top_token_ids: vec![80, 81],
                ..ConsumeTokenOutcome::default()
            })
        }
    }

    let forced_plan = CalibrationPlanMode::TeacherForced {
            thinking: "Check.".into(), thinking_tokens: vec![],
        plan_line: "Inspect.".into(),
        plan_tokens: vec![(301, " Inspect.".into()), (TOKEN_NEWLINE, "\n".into())],
    };
    let forced_probe = ForcedPayloadSpec {
        body_tokens: vec![(401, "SHOW TABLES;".into())],
        close_tag_tokens: vec![(TOKEN_NEWLINE, "\n".into()), (402, "</sql>".into())],
    };
    let forced_read = ForcedPayloadSpec {
        body_tokens: vec![(403, "SELECT 1;".into())],
        close_tag_tokens: vec![(TOKEN_NEWLINE, "\n".into()), (402, "</sql>".into())],
    };

    let hist_t0 = vec![CalibrationHistoryEntry::UserPrompt("Check schema.".into())];
    let mut hist_t1 = hist_t0.clone();
    hist_t1.push(CalibrationHistoryEntry::AssistantTurn {
        mode: Mode::Probe,
        plan: "Inspect.".into(),
        payload: "SHOW TABLES;".into(),
    });
    hist_t1.push(CalibrationHistoryEntry::ToolObs(
        ObservationWireChunk::from_tool_response_json(Mode::Probe, "{\"tables\":[\"t\"]}"),
    ));

    let mut uncached_w = KvSlotMockWorker::new();
    let ref_t1 = drive_teacher_forced_or_on_policy_capture_turn(
        &mut uncached_w,
        1,
        &hist_t1,
        fixture_header(Mode::Read),
        forced_plan.clone(),
        forced_read.clone(),
        &CaptureRequest::none(),
    )
    .expect("uncached reference turn");

    let mut cached_w = KvSlotMockWorker::new();
    let mut cache = CalibrationPrefixSlotCache::new();

    // Turn 0 misses cache, prefills `hist_t0` (1 RPC), and snapshots `"default"` -> `"cal_pfx_0"`.
    let _ = drive_calibration_turn_with_prefix_cache(
        &mut cached_w,
        Some(&mut cache),
        0,
        &hist_t0,
        fixture_header(Mode::Probe),
        forced_plan.clone(),
        forced_probe.clone(),
        &CaptureRequest::none(),
    )
    .expect("cached turn 0");
    assert_eq!(cache.len(), 1);
    assert_eq!(cached_w.resets, 1);
    assert_eq!(cached_w.untraced_prefill_calls, 1);
    assert_eq!(
        cache.slot_entries("cal_pfx_0"),
        Some(hist_t0.as_slice())
    );

    // Turn 1 hits `"cal_pfx_0"` (`k = 1`), skips `hist_t0` prefill (0 RPCs for `0..1`),
    // prefills only `AssistantTurn` (5 spans) + `ToolObs` (1 span) = 6 RPCs (vs 7 uncached!),
    // snapshots `"cal_pfx_1"`, and produces byte-identical `full_turn_wire`!
    cached_w.untraced_prefill_calls = 0;
    let hit_t1 = drive_calibration_turn_with_prefix_cache(
        &mut cached_w,
        Some(&mut cache),
        1,
        &hist_t1,
        fixture_header(Mode::Read),
        forced_plan.clone(),
        forced_read.clone(),
        &CaptureRequest::none(),
    )
    .expect("cached turn 1");
    assert_eq!(cached_w.resets, 1, "prefix hit must not reset_session");
    assert_eq!(cached_w.untraced_prefill_calls, 6);
    assert_eq!(hit_t1.full_turn_wire, ref_t1.full_turn_wire);
    assert_eq!(
        cached_w.slots.get("default"),
        uncached_w.slots.get("default"),
        "worker KV wire buffer after cached suffix must match full uncached prefill byte-for-byte"
    );
    assert_eq!(cache.len(), 2);

    // Sibling branch with identical `hist_t1` (`k == history.len() == 3`) hits `"cal_pfx_1"` with
    // ZERO history prefill RPCs and does not allocate a duplicate slot!
    cached_w.untraced_prefill_calls = 0;
    let sibling_t1 = drive_calibration_turn_with_prefix_cache(
        &mut cached_w,
        Some(&mut cache),
        1,
        &hist_t1,
        fixture_header(Mode::Read),
        forced_plan.clone(),
        forced_read,
        &CaptureRequest::none(),
    )
    .expect("exact-length sibling hit");
    assert_eq!(cached_w.untraced_prefill_calls, 0);
    assert_eq!(cache.len(), 2);
    assert_eq!(sibling_t1.full_turn_wire, ref_t1.full_turn_wire);

    // Fill slots `2..6` and push a 7th distinct root prompt -> evicts LRU (`"cal_pfx_0"`, keeping `"cal_pfx_1"` warm!).
    for idx in 0..5 {
        let h = [CalibrationHistoryEntry::UserPrompt(format!("Distinct root {idx}"))];
        let _ = drive_calibration_turn_with_prefix_cache(
            &mut cached_w,
            Some(&mut cache),
            0,
            &h,
            fixture_header(Mode::Probe),
            forced_plan.clone(),
            forced_probe.clone(),
            &CaptureRequest::none(),
        )
        .expect("fill and evict LRU");
    }
    assert_eq!(cache.len(), MAX_CALIBRATION_PREFIX_SLOTS);
    assert_eq!(
        cache.slot_entries("cal_pfx_1"),
        Some(hist_t1.as_slice()),
        "recently touched cal_pfx_1 must survive while older cal_pfx_0 is evicted"
    );
    assert_ne!(cache.slot_entries("cal_pfx_0"), Some(hist_t0.as_slice()));

    // `reset_world_cache` drops all 6 `"cal_pfx_*"` slots and clears the table.
    cache
        .reset_world_cache(&mut cached_w)
        .expect("reset world cache");
    assert!(cache.is_empty());
    for i in 0..MAX_CALIBRATION_PREFIX_SLOTS {
        let name = format!("cal_pfx_{i}");
        assert!(cached_w.drops.contains(&name));
        assert!(!cached_w.slots.contains_key(&name));
    }

    // `prime_named_prefix` pins a shared pre-observation prefix (`"cal_iso_0"`) outside the
    // 6-slot `"cal_pfx_*"` LRU pool so all 4 counterfactual `ToolObs` arms fork in 1 RPC each.
    let pre_obs = vec![
        CalibrationHistoryEntry::UserPrompt("Check remittance.".into()),
        CalibrationHistoryEntry::AssistantTurn {
            mode: Mode::Read,
            plan: "Inspect.".into(),
            payload: "SELECT 1;".into(),
        },
    ];
    assert!(!cache
        .prime_named_prefix(&mut cached_w, "cal_iso_0", &pre_obs)
        .expect("prime cal_iso_0")
        .is_empty());
    for idx in 0..(MAX_CALIBRATION_PREFIX_SLOTS + 2) {
        let h = [CalibrationHistoryEntry::UserPrompt(format!("Churn {idx}"))];
        let _ = drive_calibration_turn_with_prefix_cache(
            &mut cached_w,
            Some(&mut cache),
            0,
            &h,
            fixture_header(Mode::Probe),
            forced_plan.clone(),
            forced_probe.clone(),
            &CaptureRequest::none(),
        )
        .expect("churn LRU");
    }
    assert_eq!(cache.slot_entries("cal_iso_0"), Some(pre_obs.as_slice()));
    for arm in ["{\"rows\":[]}", "{\"rows\":[[1]]}", "{\"rows\":[[1],[2]]}", "{\"rows\":[[1,\"hold\"]]}"] {
        let mut arm_hist = pre_obs.clone();
        arm_hist.push(CalibrationHistoryEntry::ToolObs(
            ObservationWireChunk::from_tool_response_json(Mode::Read, arm),
        ));
        cached_w.untraced_prefill_calls = 0;
        let _ = drive_calibration_turn_with_prefix_cache(
            &mut cached_w,
            Some(&mut cache),
            1,
            &arm_hist,
            fixture_header(Mode::Probe),
            forced_plan.clone(),
            forced_probe.clone(),
            &CaptureRequest::none(),
        )
        .expect("fork counterfactual ToolObs arm");
        assert_eq!(
            cached_w.untraced_prefill_calls, 1,
            "each counterfactual arm must prefill only its single ToolObs span"
        );
    }
    cache
        .reset_world_cache(&mut cached_w)
        .expect("reset world drops pinned cal_iso_0");
    assert!(!cached_w.slots.contains_key("cal_iso_0"));
}

#[test]
fn result_close_predicted_before_newline_and_detached_on_final_subtoken() {
    let mut worker = BudgetExhaustedPlanWorker {
        policy: BankResolutionPolicy::AllRequestedMounted,
        sampled_plan: VecDeque::new(),
        consumed_log: vec![],
        prefill_log: vec![],
    };
    let capture = drive_teacher_forced_or_on_policy_capture_turn(
        &mut worker,
        0,
        &[CalibrationHistoryEntry::UserPrompt("Summarize.".into())],
        fixture_header(Mode::Result),
        CalibrationPlanMode::TeacherForced {
            thinking: "Check.".into(), thinking_tokens: vec![],
            plan_line: "Finish.".into(),
            plan_tokens: vec![(501, " Finish.".into()), (TOKEN_NEWLINE, "\n".into())],
        },
        ForcedPayloadSpec {
            body_tokens: vec![(601, r#"{"rows":[],"summary":"Done."}"#.into())],
            close_tag_tokens: vec![
                (701, "\n</".into()),
                (702, "result".into()),
                (703, ">".into()),
            ],
        },
        &CaptureRequest::none(),
    )
    .unwrap();
    let close = capture
        .payload_rows
        .iter()
        .find(|r| r.boundary == CaptureBoundary::CloseTag { subtoken_index: 0 })
        .unwrap();
    assert_eq!((close.position, close.target_token_id), (1, 701));
    let bank = CartridgeBank::ModePayload(Mode::Result);
    assert!(worker.consumed_log.ends_with(&[
        (bank, 601),
        (bank, 701),
        (bank, 702),
        (CartridgeBank::Base, 703)
    ]));
    assert!(capture.spans[3].text.ends_with("\n</result"));
    assert!(capture.spans[3].token_ids.ends_with(&[601, 701, 702]));
    assert_eq!(capture.spans[4].text, "><|im_end|>\n");
    assert_eq!(capture.spans[4].token_ids[0], 703);
}

#[test]
fn sentence_close_supports_ascii_and_fullwidth_terminal_punctuation() {
    for end in [".", "。", "!", "?", "！", "？"] {
        assert!(super::plan::plan_ended_complete_sentence(&format!("核实用户指定的所有数据库记录{end}")));
    }
    assert!(super::plan::plan_ended_complete_sentence("列出数据库中的所有可用表。"));
    assert!(super::plan::plan_ended_complete_sentence("检查 'orders' 表。"));
    assert!(super::plan::plan_ended_complete_sentence("対象テーブルを確認。"));
    assert!(!super::plan::plan_ended_complete_sentence("列出。"));
    assert!(!super::plan::plan_ended_complete_sentence("1. 列出。"));
    assert!(!super::plan::plan_ended_complete_sentence("v1.2."));
    assert!(!super::plan::plan_ended_complete_sentence("核实用户指定的所有数据库记录；"));
}


#[test]
fn result_selector_tracks_its_physical_byte_across_checkpoint_partitions() {
    let close = [(99, "\n</result>".to_owned())];
    for (pieces, expected) in [
        (vec!["RETURN rows", "\nSummary: ok"], 0),
        (vec!["RET", "URN", " ", "r", "ows", "\nSummary: ok"], 3),
        (vec![" ", "RETURN", " e", "mpty\n", "Summary: ok"], 2),
    ] {
        let body: Vec<_> = pieces.into_iter().enumerate().map(|(i, p)| (i as u32, p.to_owned())).collect();
        let positions = classify_payload_capture_boundaries(&body, &close);
        assert_eq!(positions.get(&expected), Some(&CaptureBoundary::Field));
        assert_eq!(positions.iter().filter(|(_, boundary)| **boundary == CaptureBoundary::Field).count(), 1);
    }
}
