//! Rust-driven calibration harvester (`drive_teacher_forced_or_on_policy_capture_turn`)
//! over dumb-tensor `Prefill` / `SampleToken` / `ConsumeToken` worker RPCs.

pub use crate::calibration_plan::plan_ended_complete_sentence;
pub use crate::calibration_types::{
    canonical_mode_header_tokens_with_pieces, classify_payload_capture_boundaries,
    validate_alternating_chatml_roles, CalibrationPlanMode, CalibrationTurnCapture,
    CaptureBoundary, CapturedPayloadBoundaryRow, CapturedPlanStepRow, ForcedPayloadSpec,
    RouterBackgroundStep,
};

use crate::calibration_forced::resolve_forced_payload_tokens;
use crate::calibration_plan::step_calibration_plan;
use crate::protocol::{CaptureRequest, WorkerTransport};
use crate::replay::emit_replay_spans_for_turn;
use crate::spans::EpisodeSpanKind;
use crate::wire_chunks::partition_calibration_prefix_wire;
use anyhow::Result;
use portia_core::bpe::TOKEN_CLOSE_BRACKET;
use portia_core::relay::{TURN_CLOSE_SUFFIX, TURN_OPEN_PREFILL};
use portia_core::{
    CartridgeBank, KvPrefillDisposition, LotlNormalizedWireChunk, Mode, PenOwner,
};

/// Drive a single calibration capture turn (`[MODE:` -> forced `" <MODE>]"` incl. `]` `tid=60` under
/// `OrientTrunk` -> on-policy or teacher-forced `Plan:` under `ModePlan(mode)` -> forced payload
/// under `ModePayload(mode)` -> close-tag + `<|im_end|>\n` under `Base`) purely from Rust over
/// dumb `Prefill` / `SampleToken` / `ConsumeToken` RPCs!
pub fn drive_teacher_forced_or_on_policy_capture_turn<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    turn_index: usize,
    prefix_wire: &str,
    oracle_mode: Mode,
    plan_mode: CalibrationPlanMode,
    forced_payload: ForcedPayloadSpec,
    capture: &CaptureRequest,
) -> Result<CalibrationTurnCapture> {
    validate_alternating_chatml_roles(prefix_wire)?;
    let policy = worker.bank_resolution_policy();
    let no_capture = CaptureRequest::none();
    worker.reset_session()?;

    // 1. Prefill history using runtime-symmetric `PrefillSegment` chunks (no capture), then
    //    `[MODE:` under `OrientTrunk` WITH capture!
    for seg in partition_calibration_prefix_wire(
        prefix_wire,
        KvPrefillDisposition::ResetSessionKv,
        &policy,
    ) {
        worker.prefill(
            seg.resolved_bank,
            seg.pen,
            seg.chunk,
            seg.kv_disposition,
            &no_capture,
        )?;
    }
    let orient_res = policy.resolve(CartridgeBank::OrientTrunk);
    let open_out = worker.prefill(
        orient_res,
        PenOwner::HarnessPen,
        LotlNormalizedWireChunk::normalize(TURN_OPEN_PREFILL, None),
        KvPrefillDisposition::AppendIntraTurnKv,
        capture,
    )?;
    let router_decision_layers = open_out.captured_layers;
    let mut span0_tids = open_out.token_ids;

    // 2. Consume `<space><MODE>]` INCLUDING closing `]` (`tid = 60`) under `OrientTrunk`!
    let mode_header = canonical_mode_header_tokens_with_pieces(oracle_mode);
    debug_assert_eq!(mode_header.last().map(|&(t, _)| t), Some(TOKEN_CLOSE_BRACKET));
    let mut router_background = Vec::with_capacity(mode_header.len());
    for (tid, piece) in mode_header {
        let out = worker.consume_token(orient_res, PenOwner::RouterPen, tid, capture)?;
        span0_tids.push(tid);
        router_background.push(RouterBackgroundStep {
            token_id: tid,
            token_piece: piece.to_string(),
            captured_layers: out.captured_layers,
        });
    }

    // 3. Switch to `ModePlan(oracle_mode)` at `\nPlan:` (`tid = 198`) and capture `PlanBody` states.
    let plan_res = policy.resolve(CartridgeBank::ModePlan(oracle_mode));
    let plan_open = worker.prefill(
        plan_res,
        PenOwner::HarnessPen,
        LotlNormalizedWireChunk::normalize("\nPlan:", Some(oracle_mode)),
        KvPrefillDisposition::AppendIntraTurnKv,
        capture,
    )?;
    let mut span1_tids = plan_open.token_ids;
    let (generated_plan_line, plan_rows) = step_calibration_plan(
        worker,
        oracle_mode,
        plan_res,
        plan_mode,
        capture,
        plan_open.captured_layers,
        plan_open.top_token_ids,
        &mut span1_tids,
    )?;

    // 4. Prefill `</think>\n<{sql|to_user}>\n` under `ModePayload(oracle_mode)` WITH capture (pos 0 = `Opener`).
    let route = oracle_mode.route_tag();
    let payload_res = policy.resolve(CartridgeBank::ModePayload(oracle_mode));
    let post_plan_text = format!("</think>\n{}\n", route.open_tag());
    let post_plan_out = worker.prefill(
        payload_res,
        PenOwner::HarnessPen,
        LotlNormalizedWireChunk::normalize(&post_plan_text, Some(oracle_mode)),
        KvPrefillDisposition::AppendIntraTurnKv,
        capture,
    )?;
    let mut span2_tids = post_plan_out.token_ids;
    let mut prev_layers = post_plan_out.captured_layers;
    let mut prev_top_ids = post_plan_out.top_token_ids;

    // 5. Force payload body under `ModePayload(oracle_mode)` and `\n<close_tag>` detaching to `Base`!
    let (body_tokens, close_tag_tokens) = resolve_forced_payload_tokens(
        worker,
        oracle_mode,
        payload_res,
        forced_payload,
        capture,
        &mut prev_layers,
        &mut prev_top_ids,
        &mut span2_tids,
    )?;
    let boundaries = classify_payload_capture_boundaries(&body_tokens.tokens, &close_tag_tokens.tokens);
    let mut payload_rows = Vec::with_capacity(boundaries.len());
    for (pos, boundary) in boundaries {
        let step = if pos < body_tokens.steps.len() {
            &body_tokens.steps[pos]
        } else {
            &close_tag_tokens.steps[pos - body_tokens.steps.len()]
        };
        payload_rows.push(CapturedPayloadBoundaryRow {
            boundary,
            position: pos,
            target_token_id: step.target_token_id,
            competitor_token_id: step.competitor_token_id,
            captured_layers: step.preceding_layers.clone(),
        });
    }

    // 6. Prefill `<|im_end|>\n` under `Base` to close the assistant turn cleanly.
    let base_res = policy.resolve(CartridgeBank::Base);
    let close_out = worker.prefill(
        base_res,
        PenOwner::HarnessPen,
        LotlNormalizedWireChunk::normalize(TURN_CLOSE_SUFFIX, Some(oracle_mode)),
        KvPrefillDisposition::AppendIntraTurnKv,
        &no_capture,
    )?;
    let mut span3_tids = close_tag_tokens.span3_close_tids;
    span3_tids.extend(close_out.token_ids);

    let payload_body_str: String = body_tokens.tokens.iter().map(|(_, p)| p.as_str()).collect();
    let mut spans = emit_replay_spans_for_turn(turn_index, oracle_mode, &generated_plan_line, &payload_body_str, &policy);
    for (idx, span_tids) in [span0_tids, span1_tids, span2_tids, span3_tids].into_iter().enumerate() {
        spans[idx].kind = EpisodeSpanKind::AssistantCollapsedSpan { turn_index, collapsed_index: idx };
        spans[idx].token_ids = span_tids;
    }
    spans[0].captured_layers = router_decision_layers.clone();
    let full_turn_wire = format!(
        "{prefix_wire}{}{}{}{}",
        spans[0].text, spans[1].text, spans[2].text, spans[3].text
    );

    Ok(CalibrationTurnCapture {
        oracle_mode,
        generated_plan_line,
        router_decision_layers,
        router_background,
        plan_rows,
        payload_rows,
        full_turn_wire,
        spans,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{ConsumeTokenOutcome, PrefillOutcome, SampledTokenOutcome};
    use portia_core::bpe::TOKEN_NEWLINE;
    use portia_core::relay::{BankResolutionPolicy, RelayPhase};
    use portia_core::{GrammarCartridgeSpec, PrefillSegmentKind};
    use std::collections::VecDeque;

    struct BudgetExhaustedPlanWorker {
        sampled_plan: VecDeque<(u32, &'static str)>,
        consumed_log: Vec<(CartridgeBank, u32)>,
        prefill_chunks: Vec<String>,
    }

    impl WorkerTransport for BudgetExhaustedPlanWorker {
        fn bank_resolution_policy(&self) -> BankResolutionPolicy {
            BankResolutionPolicy::UnpatchedBaseTrunk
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
            chunk: LotlNormalizedWireChunk,
            _kv: KvPrefillDisposition,
            _cap: &CaptureRequest,
        ) -> Result<PrefillOutcome> {
            self.prefill_chunks.push(chunk.as_str().to_string());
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
            sampled_plan: VecDeque::from([(501, " Inspect"), (502, " catalog")]),
            consumed_log: Vec::new(),
            prefill_chunks: Vec::new(),
        };
        let cap = drive_teacher_forced_or_on_policy_capture_turn(
            &mut worker,
            0,
            "<|im_start|>user\nShow tables.<|im_end|>\n",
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
        assert_eq!(cap.spans[1].token_ids, vec![10, 11, 501, 502, TOKEN_NEWLINE]);
        assert!(
            worker
                .consumed_log
                .windows(3)
                .any(|w| w == [(CartridgeBank::Base, 501), (CartridgeBank::Base, 502), (CartridgeBank::Base, TOKEN_NEWLINE)]),
            "worker KV must consume TOKEN_NEWLINE right after budget-exhausted Plan tokens: {:?}",
            worker.consumed_log
        );
    }

    #[test]
    fn sentence_end_plan_capture_prefill_parity_and_after_select_boundaries_hold() {
        assert!(plan_ended_complete_sentence(" Inspect primary table schema."));
        assert!(plan_ended_complete_sentence(" 対象のテーブル構造を安全に確認してから検索を実行する。"));
        assert!(!plan_ended_complete_sentence(" Short plan."));
        assert!(!plan_ended_complete_sentence(" Step 1. Inspect table 2."));

        let mut worker = BudgetExhaustedPlanWorker {
            sampled_plan: VecDeque::from([
                (510, " Inspect primary table schema."),
                (511, " Now keep rambling forever"),
            ]),
            consumed_log: Vec::new(),
            prefill_chunks: Vec::new(),
        };
        let cap = drive_teacher_forced_or_on_policy_capture_turn(
            &mut worker, 0, "<|im_start|>user\nShow tables.<|im_end|>\n", Mode::Probe,
            CalibrationPlanMode::OnPolicy { max_plan_tokens: 8 },
            ForcedPayloadSpec::PreTokenized {
                body_tokens: vec![(700, "SELECT".into()), (701, " record_id".into()), (702, " FROM t;".into())],
                close_tag_tokens: vec![(198, "\n".into()), (703, "</sql>".into())],
            },
            &CaptureRequest::none(),
        ).expect("ramble stop");
        assert_eq!(cap.generated_plan_line, "Inspect primary table schema.");
        assert_eq!(cap.plan_rows.len(), 2);
        assert!(!cap.plan_rows[0].is_close_boundary);
        assert!(cap.plan_rows[1].is_close_boundary);
        assert_eq!(cap.plan_rows[1].target_token_id, TOKEN_NEWLINE);
        assert_eq!(cap.plan_rows[1].competitor_token_id, 511);

        let b_tags: Vec<String> = cap.payload_rows.iter().map(|r| r.boundary.to_string()).collect();
        assert_eq!(b_tags, vec!["opener", "after_select", "background", "close_0", "close_1"]);
        let star = classify_payload_capture_boundaries(
            &[(700, "SELECT".into()), (799, " *".into()), (702, " FROM t;".into())],
            &[(198, "\n".into())],
        );
        assert_eq!(star.get(&1), None);
        assert_eq!(star.get(&2), Some(&CaptureBoundary::Background));

        let multi_wire = "<|im_start|>user\n<schema>t(id)</schema>\nCheck t.<|im_end|>\n\
            <|im_start|>assistant\n<think>\n[MODE: PROBE]\nPlan: Inspect.\n</think>\n<sql>\nSHOW TABLES;\n</sql><|im_end|>\n\
            <|im_start|>user\n<tool_response>\n{\"ok\":true}\n</tool_response><|im_end|>\n";
        let chunks = partition_calibration_prefix_wire(
            multi_wire,
            KvPrefillDisposition::ResetSessionKv,
            &BankResolutionPolicy::AllRequestedMounted,
        );
        assert!(chunks[0].kv_disposition.should_reset_kv());
        assert!(chunks.iter().skip(1).all(|c| !c.kv_disposition.should_reset_kv()));
        assert!(chunks.iter().any(|c| c.resolved_bank == CartridgeBank::PrefillSegment(PrefillSegmentKind::Schema)));
        assert!(chunks.iter().any(|c| c.resolved_bank == CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs)));
        let concat: String = chunks.iter().map(|c| c.chunk.as_str()).collect();
        assert_eq!(concat, multi_wire);
    }
}
