//! Unit tests for [`super::drive_teacher_forced_or_on_policy_capture_turn`] over typed
//! [`super::CalibrationHistoryEntry`] slices (`calibration_tests`).

use super::*;
use crate::protocol::{ConsumeTokenOutcome, PrefillOutcome, SampledTokenOutcome};
use crate::wire_chunks::ObservationWireChunk;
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
