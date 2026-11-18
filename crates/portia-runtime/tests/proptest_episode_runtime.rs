//! Stateful `proptest` suites for `portia-runtime`:
//! 1. Coroutine equivalence: stepping via `EpisodeMachine::poll_step` + `resume_ask_reply`
//!    produces identical `(events, receipt, spans)` to batch `drive_episode_with_worker`.
//! 2. 4-span replay byte-exactness & `BankResolutionPolicy` resolution invariants across all 6
//!    modes and arbitrary subsets of mounted dynamic `CartridgeBank`s.
//! 3. 6-mode calibration capture invariants (`]` `tid = 60` under `OrientTrunk`, close-tag
//!    detached to `Base`, and strict ChatML alternation).

mod common;

use common::{MockDomainEnv, RecordedOp, ScriptedWorker};
use portia_core::bpe::{TOKEN_CLOSE_BRACKET, TOKEN_NEWLINE};
use portia_core::relay::BankResolutionPolicy;
use portia_core::{CartridgeBank, KvPrefillDisposition, Mode, PenOwner, PrefillSegmentKind};
use portia_runtime::{
    drive_episode_with_worker, drive_teacher_forced_or_on_policy_capture_turn,
    emit_replay_spans_for_episode, emit_replay_spans_for_turn, validate_alternating_chatml_roles,
    AskChitchatPolicy, CalibrationHistoryEntry, CalibrationPlanMode, CaptureRequest, EpisodeConfig,
    EpisodeMachine, EpisodeYield, ForcedPayloadSpec, SessionOutcomeStatus, SessionResetPolicy,
};
use proptest::prelude::*;
use std::collections::BTreeSet;

fn arb_mode() -> impl Strategy<Value = Mode> {
    prop_oneof![
        Just(Mode::Probe),
        Just(Mode::Read),
        Just(Mode::Ask),
        Just(Mode::Write),
        Just(Mode::Result),
        Just(Mode::Abstain),
    ]
}

fn arb_bank_policy() -> impl Strategy<Value = BankResolutionPolicy> {
    prop_oneof![
        Just(BankResolutionPolicy::UnpatchedBaseTrunk),
        Just(BankResolutionPolicy::AllRequestedMounted),
        proptest::collection::vec(0usize..15, 0..10).prop_map(|indices| {
            let candidates = [
                CartridgeBank::OrientTrunk,
                CartridgeBank::PrefillSegment(PrefillSegmentKind::Schema),
                CartridgeBank::PrefillSegment(PrefillSegmentKind::User),
                CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs),
                CartridgeBank::ModePlan(Mode::Probe),
                CartridgeBank::ModePlan(Mode::Read),
                CartridgeBank::ModePlan(Mode::Ask),
                CartridgeBank::ModePlan(Mode::Write),
                CartridgeBank::ModePlan(Mode::Result),
                CartridgeBank::ModePayload(Mode::Probe),
                CartridgeBank::ModePayload(Mode::Read),
                CartridgeBank::ModePayload(Mode::Ask),
                CartridgeBank::ModePayload(Mode::Write),
                CartridgeBank::ModePayload(Mode::Result),
                CartridgeBank::ModePayload(Mode::Abstain),
            ];
            let set: BTreeSet<CartridgeBank> = indices.into_iter().map(|i| candidates[i]).collect();
            BankResolutionPolicy::ManifestMounted(set)
        }),
    ]
}

fn safe_text_line() -> impl Strategy<Value = String> {
    "[A-Za-z0-9_ ,.=]{4,32}"
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn prop_poll_resume_coroutine_matches_batch_driver_and_four_span_replay(
        policy in arb_bank_policy(),
        yolo_mode in any::<bool>(),
        operator_approves in any::<bool>(),
        double_nl_flags in proptest::collection::vec(any::<bool>(), 6),
        plan_text in safe_text_line(),
    ) {
        let build_script = |w: &mut ScriptedWorker| {
            w.push_turn(Mode::Probe, &plan_text, "SHOW TABLES;", double_nl_flags[0]);
            w.push_turn(Mode::Read, &plan_text, "SELECT id FROM accounts WHERE id = 7;", double_nl_flags[1]);
            w.push_turn(Mode::Write, &plan_text, "UPDATE accounts SET v = 2 WHERE id = 7;", double_nl_flags[2]);
            if yolo_mode || operator_approves {
                w.push_turn(Mode::Read, &plan_text, "SELECT id FROM accounts WHERE id = 7;", double_nl_flags[3]);
                w.push_turn(Mode::Result, &plan_text, r#"{"rows":[],"summary":"updated"}"#, double_nl_flags[4]);
            } else {
                w.push_turn(Mode::Abstain, &plan_text, r#"{"reason":"vetoed"}"#, double_nl_flags[3]);
            }
        };

        let reply = if operator_approves { portia_core::SessionInterruptReply::ApproveWrite } else { portia_core::SessionInterruptReply::VetoWrite };
        let cfg = EpisodeConfig {
            max_turns: 8,
            max_tokens_per_turn: 128,
            base_ui_turn_index: 0,
            reset_policy: SessionResetPolicy::ResetModelAndEnvSession,
            ask_chitchat_policy: AskChitchatPolicy::AlwaysSuspendAsk,
            capture: CaptureRequest::none(),
        };

        // Run 1: Batch `drive_episode_with_worker`
        let mut env_batch = MockDomainEnv { yolo: yolo_mode, ..MockDomainEnv::default() };
        let mut w_batch = ScriptedWorker::new(policy.clone());
        build_script(&mut w_batch);
        let (batch_events, batch_receipt, batch_spans) = drive_episode_with_worker(
            &mut env_batch,
            &mut w_batch,
            "<schema>accounts(id)</schema>\nMutate row 7.",
            cfg.clone(),
            None,
            |_, _| Ok(reply.clone()),
            |_| {},
        ).expect("batch episode succeeds");

        // Run 2: External resumable `poll_step` + `resume_ask_reply`
        let mut env_coro = MockDomainEnv { yolo: yolo_mode, ..MockDomainEnv::default() };
        let mut w_coro = ScriptedWorker::new(policy.clone());
        build_script(&mut w_coro);
        let mut machine = EpisodeMachine::new("<schema>accounts(id)</schema>\nMutate row 7.", cfg);
        let coro_receipt = loop {
            match machine.poll_step(&mut env_coro, &mut w_coro).expect("coro poll") {
                EpisodeYield::AwaitingAsk { .. } => {
                    machine.resume_ask_reply(&mut env_coro, &mut w_coro, &reply).expect("coro resume");
                }
                EpisodeYield::Finished { receipt } => break *receipt,
            }
        };

        prop_assert_eq!(&batch_events, machine.events());
        prop_assert_eq!(&batch_receipt, &coro_receipt);
        prop_assert_eq!(&batch_spans, machine.spans());
        prop_assert_eq!(&w_batch.ops, &w_coro.ops);

        if yolo_mode || operator_approves {
            prop_assert_eq!(coro_receipt.status, SessionOutcomeStatus::Completed);
        } else {
            prop_assert_eq!(coro_receipt.status, SessionOutcomeStatus::Abstained);
        }

        // Verify 4-span replay byte-for-byte parity with live spans!
        let replay = emit_replay_spans_for_episode(
            0,
            "<schema>accounts(id)</schema>\nMutate row 7.",
            KvPrefillDisposition::ResetSessionKv,
            machine.events(),
            &policy,
        ).expect("replay spans");
        let live_text: String = machine.spans().iter().map(|s| s.text.as_str()).collect();
        let replay_text: String = replay.iter().map(|s| s.text.as_str()).collect();
        prop_assert_eq!(&live_text, &replay_text);
        validate_alternating_chatml_roles(&format!("{replay_text}<|im_start|>user\ndone<|im_end|>\n")).ok();
    }

    #[test]
    fn prop_four_span_turn_replay_and_calibration_boundaries_hold_for_all_modes(
        mode in arb_mode(),
        policy in arb_bank_policy(),
        plan in safe_text_line(),
        body in safe_text_line(),
    ) {
        let spans = emit_replay_spans_for_turn(0, mode, &plan, &body, &policy);
        prop_assert_eq!(spans[0].requested_bank, CartridgeBank::OrientTrunk);
        prop_assert_eq!(spans[1].requested_bank, CartridgeBank::ModePlan(mode));
        prop_assert_eq!(spans[2].requested_bank, CartridgeBank::ModePayload(mode));
        prop_assert_eq!(spans[3].requested_bank, CartridgeBank::Base);
        for s in &spans {
            prop_assert_eq!(s.resolved_bank, policy.resolve(s.requested_bank));
        }

        // Calibration capture invariant: `]` (`tid = 60`) runs under resolved `OrientTrunk`,
        // and final close-tag token detaches to resolved `Base`.
        let mut worker = ScriptedWorker::new(policy.clone());
        let history = [CalibrationHistoryEntry::UserPrompt(
            "Check calibration invariant.".to_string(),
        )];
        let cap = drive_teacher_forced_or_on_policy_capture_turn(
            &mut worker,
            0,
            &history,
            mode,
            CalibrationPlanMode::TeacherForced {
                plan_line: plan.clone(),
                plan_tokens: vec![(3001, format!(" {}", plan.trim())), (TOKEN_NEWLINE, "\n".to_string())],
            },
            ForcedPayloadSpec::PreTokenized {
                body_tokens: vec![(7001, body.trim().to_string())],
                close_tag_tokens: vec![
                    (TOKEN_NEWLINE, "\n".to_string()),
                    (8001, mode.route_tag().close_tag().to_string()),
                ],
            },
            &CaptureRequest::pre_mlp([18]),
        ).expect("prop calibration capture");

        let expected_orient = policy.resolve(CartridgeBank::OrientTrunk);
        let expected_base = policy.resolve(CartridgeBank::Base);
        prop_assert_eq!(cap.router_background.last().map(|s| s.token_id), Some(TOKEN_CLOSE_BRACKET));
        let saw_60_on_orient = worker.ops.iter().any(|op| {
            matches!(
                op,
                RecordedOp::ConsumeToken { bank, pen: PenOwner::RouterPen, token_id: TOKEN_CLOSE_BRACKET, .. }
                if *bank == expected_orient
            )
        });
        prop_assert!(saw_60_on_orient);
        let saw_close_on_base = worker.ops.iter().any(|op| {
            matches!(
                op,
                RecordedOp::ConsumeToken { bank, token_id: 8001, .. }
                if *bank == expected_base
            )
        });
        prop_assert!(saw_close_on_base);
        validate_alternating_chatml_roles(&format!("{}<|im_start|>user\nnext<|im_end|>\n", cap.full_turn_wire))
            .expect("calibration turn wire closes assistant block cleanly");
    }
}
