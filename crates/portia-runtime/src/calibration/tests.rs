//! Unit tests for [`super::drive_teacher_forced_or_on_policy_capture_turn`] over typed
//! [`super::CalibrationHistoryEntry`] slices (`calibration_tests`).

use super::*;
use crate::stdio_client::{ConsumeTokenOutcome, PrefillOutcome, SampledTokenOutcome};
use crate::wire::ObservationWireChunk;
use portia_core::bpe::TOKEN_NEWLINE;
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{GrammarCartridgeSpec, PrefillSegmentKind};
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
        chunk: LotlNormalizedWireChunk,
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
    fn sample_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        phase: RelayPhase,
        _allowed: Option<Vec<u32>>,
        _grammar: Option<GrammarCartridgeSpec>,
    ) -> Result<SampledTokenOutcome> {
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
        Mode::Probe,
        CalibrationPlanMode::OnPolicy { max_plan_tokens: 2 },
        ForcedPayloadSpec::PreTokenized {
            body_tokens: vec![(700, "SHOW TABLES;".to_string())],
            close_tag_tokens: vec![(198, "\n".to_string()), (701, "</sql>".to_string())],
        },
        &CaptureRequest::none(),
    )
    .expect("capture turn");

    assert_eq!(cap.generated_plan_line, "Inspect catalog");
    assert_eq!(cap.spans[1].text, "\nPlan: Inspect catalog\n");
    assert_eq!(
        cap.spans[1].token_ids,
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
        Mode::Read,
        CalibrationPlanMode::OnPolicy { max_plan_tokens: 8 },
        ForcedPayloadSpec::PreTokenized {
            body_tokens: vec![
                (700, "SELECT".into()),
                (701, " record_id".into()),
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
    assert!(worker.prefill_log.iter().any(|(b, _, _)| *b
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

    // 2. `ForcedPayloadSpec::WireText` handles split multibyte UTF-8 tokens emitting `""` intermediate pieces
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
            chunk: LotlNormalizedWireChunk,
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
        fn sample_token(
            &mut self,
            _bank: CartridgeBank,
            _pen: PenOwner,
            phase: RelayPhase,
            _allowed: Option<Vec<u32>>,
            _grammar: Option<GrammarCartridgeSpec>,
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
            // Plan token straddles `\n` and `</think>\n` prefix of `</think>\n<sql>\n`:
            (RelayPhase::PlanBody, 601, " Inspect squid.\n</think>\n"),
            // `WireText` body `"SELECT '🦑';"` with 4-byte emoji split across 3 BPE tokens (1 empty `""` step):
            (RelayPhase::PayloadBody, 701, "SELECT '"),
            (RelayPhase::PayloadBody, 702, ""),
            (RelayPhase::PayloadBody, 703, "🦑';"),
            // Close literal `"\n</sql>"`:
            (RelayPhase::PayloadBody, 198, "\n"),
            (RelayPhase::PayloadBody, 704, "</sql>"),
        ]),
        prefills: Vec::new(),
        consumed: Vec::new(),
    };
    let history = [CalibrationHistoryEntry::UserPrompt("Find squid.".into())];
    let out = drive_teacher_forced_or_on_policy_capture_turn(
        &mut w,
        0,
        &history,
        Mode::Read,
        CalibrationPlanMode::OnPolicy { max_plan_tokens: 4 },
        ForcedPayloadSpec::WireText {
            payload_body: "SELECT '🦑';".into(),
        },
        &CaptureRequest::none(),
    )
    .expect("split UTF-8 & straddled plan capture");
    assert_eq!(out.generated_plan_line, "Inspect squid.");
    // Post-plan prefill sent ONLY `<sql>\n` (not duplicating `</think>\n`!):
    assert!(w
        .prefills
        .contains(&(CartridgeBank::ModePayload(Mode::Read), "<sql>\n".to_string())));
    assert!(!w
        .prefills
        .contains(&(CartridgeBank::ModePayload(Mode::Read), "</think>\n<sql>\n".to_string())));
    assert_eq!(w.consumed.last(), Some(&(CartridgeBank::Base, 704)));
}
