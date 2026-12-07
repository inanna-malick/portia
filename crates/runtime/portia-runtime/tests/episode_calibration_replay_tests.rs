//! Consolidated `EpisodeMachine`, `TurnCycleDetector`, settled replay, calibration harvester,
//! prompt/wire seam, and `8 MiB` stdio safety suite.

mod common;

#[test]
fn recorded_calibration_validates_history_before_reset_and_cache_restore_across_families() {
    use portia_runtime::{drive_calibration_turn_with_prefix_cache, CalibrationPrefixSlotCache};
    let base = "Qwen/Qwen3.5-4B-Base";
    let instruct = "Qwen/Qwen3.5-4B";
    for (source, target) in [(base, instruct), (instruct, base)] {
        let mut worker = ScriptedWorker::new(BankResolutionPolicy::UnpatchedBaseTrunk);
        worker.provenance.resolved_model_family = Some(source.parse().unwrap());
        let capture = |worker: &mut ScriptedWorker, cache: Option<&mut CalibrationPrefixSlotCache>, history: &[CalibrationHistoryEntry]| {
            drive_calibration_turn_with_prefix_cache(worker, cache, history.len() / 2, history, common::calibration_header(Mode::Probe),
                CalibrationPlanMode::TeacherForced { thinking: String::new(), thinking_tokens: vec![], plan_line: " Inspect.".into(), plan_tokens: vec![(801, " Inspect.".into()), (TOKEN_NEWLINE, "\n".into())] },
                ForcedPayloadSpec { body_tokens: vec![(601, "SHOW TABLES;".into())], close_tag_tokens: vec![(602, "\n</sql>".into())] },
                &CaptureRequest::none())
        };
        let mut history = vec![CalibrationHistoryEntry::UserPrompt("Inspect".into())];
        let turn = capture(&mut worker, None, &history).unwrap();
        assert!(turn.spans.iter().all(|span| span.resolved_bank == CartridgeBank::Base));
        history.extend([turn.into_history_entry(), CalibrationHistoryEntry::ToolObs(
            ObservationWireChunk::from_tool_response_json(Mode::Probe, "{}"))]);
        let mut cache = CalibrationPrefixSlotCache::new();
        capture(&mut worker, Some(&mut cache), &history).unwrap();
        assert_eq!(cache.slot_entries("cal_pfx_0"), Some(history.as_slice()));
        worker.ops.clear();
        worker.active_kv_slot = "untouched".into();
        let slots = worker.slot_step_counters.clone();
        let corruptions: &[fn(&mut [portia_runtime::EpisodeWireSpan; 5])] = &[
            |spans| spans.swap(0, 1),
            |spans| spans[1].requested_bank = CartridgeBank::ModePlan(Mode::Write),
            |spans| { spans[1].resolved_bank = CartridgeBank::OrientTrunk; spans[1].producer_bank = Some(CartridgeBank::OrientTrunk); },
            |spans| spans[2].text.clear(),
            |spans| spans[2].token_ids.clear(),
            |spans| spans[0].text.replace_range(..1, "!"),
            |spans| spans[4].text.push(' '),
            |spans| { spans[3].text.push_str("<|im_"); spans[4].text.insert_str(0, "end|>\n"); },
        ];
        for corrupt in corruptions {
            let mut malformed = history.clone();
            let CalibrationHistoryEntry::RecordedAssistantTurn { spans, .. } = &mut malformed[1] else { unreachable!() };
            corrupt(std::sync::Arc::make_mut(spans));
            assert!(capture(&mut worker, Some(&mut cache), &malformed).is_err());
            assert!(worker.ops.is_empty());
            assert_eq!(worker.active_kv_slot, "untouched");
            assert_eq!(worker.slot_step_counters, slots);
            assert_eq!(cache.len(), 1);
        }
        worker.provenance.resolved_model_family = Some(target.parse().unwrap());
        let cross_family = capture(&mut worker, None, &history).unwrap();
        assert_eq!(cross_family.oracle_mode, Mode::Probe);
        assert!(cross_family.history_spans.iter().all(|span| !span.token_ids.is_empty()));
    }
}

#[test]
fn warm_capture_history_replays_exact_ids_and_distinguishes_equal_text_cache_keys() {
    use portia_core::bpe::TOKEN_THINK_CLOSE;
    use portia_runtime::{drive_calibration_turn_with_prefix_cache, CalibrationPrefixSlotCache};

    let mut worker = ScriptedWorker::new(BankResolutionPolicy::AllRequestedMounted);
    worker.provenance.resolved_model_family = Some("Qwen/Qwen3.5-4B".parse().unwrap());
    let mut cache = CalibrationPrefixSlotCache::new();
    let obs = CalibrationHistoryEntry::ToolObs(ObservationWireChunk::from_tool_response_json(Mode::Probe, "{}"));
    let prefix = vec![CalibrationHistoryEntry::UserPrompt("Inspect".into()), CalibrationHistoryEntry::AssistantTurn {
        mode: Mode::Probe, plan: "List tables.".into(), payload: "SHOW TABLES;".into(),
    }, obs.clone()];
    let capture = |worker: &mut ScriptedWorker, cache: &mut CalibrationPrefixSlotCache, history: &[CalibrationHistoryEntry], plan_mode| {
        drive_calibration_turn_with_prefix_cache(worker, Some(cache), history.len() / 2, history, common::calibration_header(Mode::Probe), plan_mode,
            ForcedPayloadSpec { body_tokens: vec![(601, "SHOW TABLES;".into())], close_tag_tokens: vec![(602, "\n</sql>".into())] },
            &CaptureRequest::none()).unwrap()
    };

    let mut branches = Vec::new();
    let mut first_tape = None;
    for plan_id in [801, 991] {
        worker.samples.extend([(TOKEN_NEWLINE, "\n".into(), vec![]), (TOKEN_THINK_CLOSE, "</think>".into(), vec![]), (plan_id, " Verify.".into(), vec![]), (TOKEN_NEWLINE, "\n".into(), vec![])]);
        let turn = capture(&mut worker, &mut cache, &prefix, CalibrationPlanMode::OnPolicy { decode_policy: portia_runtime::TurnDecodePolicy::with_equal_limits(2) });
        assert_eq!(turn.spans[0].token_ids, [100, TOKEN_NEWLINE, TOKEN_NEWLINE, TOKEN_THINK_CLOSE]);
        let thought = turn.post_think.as_ref().unwrap();
        assert!(!thought.teacher_forced);
        assert_eq!(thought.token_ids, turn.spans[0].token_ids);
        assert_eq!(thought.text, turn.spans[0].text);
        assert_eq!(turn.router_top_token_ids, [777, 888]);
        assert!(turn.history_spans.iter().all(|span| !span.token_ids.is_empty()));
        assert!(matches!(turn.history_spans.last().unwrap().kind, EpisodeSpanKind::ToolObservation { .. }));
        assert_eq!(turn.history_spans.last().unwrap().resolved_bank, CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs));
        if let Some(first) = first_tape.as_ref() {
            assert_eq!(&turn.history_spans, first, "a KV clone must retain the exact original receipts");
        } else {
            first_tape = Some(turn.history_spans.clone());
        }
        let expected: Vec<_> = turn.settled_tail_spans.iter().map(|span| (span.resolved_bank, span.token_ids.clone())).collect();
        let mut history = prefix.clone();
        let text = turn.full_turn_wire.clone();
        history.extend([turn.into_history_entry(), obs.clone()]);
        branches.push((text, history, expected));
    }
    assert_eq!(branches[0].0, branches[1].0);
    for (_, history, expected) in &branches {
        worker.ops.clear();
        let followup = CalibrationPlanMode::TeacherForced { thinking: String::new(), thinking_tokens: vec![], plan_line: "verify".into(), plan_tokens: vec![(801, " verify".into()), (TOKEN_NEWLINE, "\n".into())] };
        let turn = capture(&mut worker, &mut cache, history, followup);
        let cached_prefix = first_tape.as_ref().unwrap();
        assert_eq!(&turn.history_spans[..cached_prefix.len()], cached_prefix);
        let suffix = &turn.history_spans[cached_prefix.len()..];
        let recorded: Vec<_> = suffix[1..5].iter().map(|span| (span.resolved_bank, span.token_ids.clone())).collect();
        assert_eq!(&recorded, expected);
        assert!(matches!(suffix[5].kind, EpisodeSpanKind::ToolObservation { .. }));
        assert!(turn.post_think.unwrap().teacher_forced);
        let replayed: Vec<_> = worker.ops.iter().filter_map(|op| {
            if let RecordedOp::ReplayBatches { bank, batches, .. } = op { Some(batches.iter().map(|ids| (*bank, ids.clone()))) } else { None }
        }).flatten().collect();
        assert_eq!(&replayed, expected);
    }
    assert_eq!(cache.len(), 3);
}

use common::{MockDomainEnv, RecordedOp, ScriptedWorker};
use portia_core::bpe::{TOKEN_CLOSE_BRACKET, TOKEN_DOUBLE_NEWLINE, TOKEN_NEWLINE};
use portia_core::relay::{
    has_completed_close_tag_outside_literals, normalize_wire_chunk,
    verify_single_pen_schedule, BankResolutionPolicy, RelayMachine, RelayPhase, TypedTurnAction,
    UnconstrainedGrammarCartridge,
};
use portia_core::{
    CartridgeBank, KvPrefillDisposition, LayerIndex, NormalizedWireChunk, Mode, PenOwner,
    PrefillSegmentKind, SessionInterruptReply, WriteConfirmState,
};
use portia_runtime::{
    allocate_unique_json_column_keys, drive_episode_with_worker,
    drive_teacher_forced_or_on_policy_capture_turn, emit_replay_spans_for_episode,
    emit_settled_replay_spans_for_turn, fast_forward_turn_in_env, format_user_prompt_envelope,
    partition_user_prompt_prefill_spans, replay_wire_spans_into_worker, truncate_wire_cell_value,
    validate_alternating_chatml_roles, validate_calibration_history, AskChitchatPolicy,
    AskWidgetKind, CalibrationHistoryEntry, CalibrationPlanMode, CaptureBoundary, CaptureRequest,
    EpisodeConfig, EpisodeMachine, EpisodeSpanKind, EpisodeYield, ForcedPayloadSpec,
    ObservationWireChunk, RunCompletionState, SessionOutcomeStatus, SessionResetPolicy,
    SessionRunError, StdioQwenWorkerClient, WorkerTransport, MAX_WORKER_LINE_BYTES,
};
use proptest::prelude::*;
use std::collections::BTreeSet;
use std::time::Duration;

impl portia_core::CoalgebraDomainEnv<portia_core::relay::protocol::QwenChatMlProtocol>
    for MockDomainEnv
{
    type Observation = common::MockObs;
    fn sql_session_socket(&self) -> Option<portia_sql_types::SqlSessionSocket> {
        self.socket
    }

    fn state_version(&self) -> u64 {
        self.version
    }

    fn open_turn_spec(
        &self,
        _: usize,
    ) -> Result<portia_core::relay::protocol::QwenTurnGrammarSpec, portia_runtime::BoxedEnvError>
    {
        use portia_runtime::EpistemicDomainEnv;
        let (legal_modes, payload_grammars) = self.prepare_turn_legal_grammars()?;
        Ok(portia_core::relay::protocol::QwenTurnGrammarSpec::try_new(
            legal_modes,
            payload_grammars,
        )?)
    }

    fn classify_turn(
        &self,
        turn: &portia_core::relay::CompletedRelayTurn,
        _: usize,
    ) -> portia_core::TurnStepDisposition {
        portia_runtime::EpistemicDomainEnv::classify_step_disposition(
            self,
            turn.mode,
            &turn.payload,
        )
    }
}

#[test]
fn nonapproved_write_witness_cannot_publish_a_commit() {
    use portia_core::relay::{CompletedRelayTurn, TypedTurnAction};
    use portia_runtime::episode::coalgebra::{EpisodeLedger, EpisodeSuspendedAskCont};
    use portia_runtime::{replay_episode_from_tape, EpisodeReplayTape, EpisodeStep, EpistemicDomainEnv, ExecActionReply, RecordedEffectReply};

    let sql = "UPDATE accounts SET v = 1;";
    let widget = AskWidgetKind::WriteSqlConfirm { sql: sql.into() };
    let turn: CompletedRelayTurn = CompletedRelayTurn {
        mode: Mode::Write, route: Mode::Write.route_tag(), thinking: String::new(), plan: "Update.".into(), payload: sql.into(),
        action: TypedTurnAction::parse_for_mode(Mode::Write, sql).unwrap(), full_wire_text: String::new(), spans: vec![],
    };
    let env = MockDomainEnv::default();
    for decision in [SessionInterruptReply::VetoWrite, SessionInterruptReply::ReviseWrite { operator_note: "Use 2".into() }] {
        let mut after_commit = env.clone();
        let committed = after_commit.execute_action(&turn.action, &mut |_| Ok(SessionInterruptReply::ApproveWrite));
        let mut tape = EpisodeReplayTape(vec![RecordedEffectReply::SuspendedAsk {
            ui_turn_index: 0, widget: widget.clone(), prompt: sql.into(), reply: decision.clone(),
        }]);
        let refused_commit = ExecActionReply { env_state: after_commit, observation: committed.clone() };
        let err = tape.record_exec_action(0, &turn, Some(&decision), refused_commit).unwrap_err();
        assert!(err.to_string().contains("without operator approval"));
        assert_eq!(tape.0.len(), 1);

        let mut after_refusal = env.clone();
        let refused = after_refusal.execute_action(&turn.action, &mut |_| Ok(decision.clone()));
        tape.record_exec_action(0, &turn, Some(&decision), ExecActionReply { env_state: after_refusal, observation: refused }).unwrap();
        let RecordedEffectReply::ExecAction { observation, .. } = &mut tape.0[1] else { panic!("expected action") };
        *observation = committed;
        let initial = EpisodeStep::SuspendedAsk {
            widget: widget.clone(), ask_payload: sql.into(), cont: EpisodeSuspendedAskCont {
                turn_index: 0, ui_turn_index: 0, widget: widget.clone(), env_state: env.clone(),
                ledger: EpisodeLedger::new(EpisodeConfig::default()), completed_turn: turn.clone(),
            },
        };
        let err = replay_episode_from_tape(initial, &tape).unwrap_err();
        assert!(err.to_string().contains("without operator approval at UI turn 0"), "{err}");
    }
}

#[test]
fn live_write_mode_mismatch_is_rejected_before_prefill_or_publication() {
    for yolo in [true, false] {
        let mut env = MockDomainEnv { catalog_probed: true, row_read: true, yolo, return_read_for_write: true, ..Default::default() };
        let mut worker = ScriptedWorker::new(BankResolutionPolicy::AllRequestedMounted);
        worker.push_turn(Mode::Write, "Update.", "UPDATE accounts SET v = 1;", false);
        let mut machine = EpisodeMachine::new("Update.", EpisodeConfig {
            reset_policy: SessionResetPolicy::PreserveWarmSessionKv, ..Default::default()
        });
        let result = machine.poll_step(&mut env, &mut worker);
        let err = if yolo { result.unwrap_err() } else {
            assert!(matches!(result.unwrap(), EpisodeYield::AwaitingAsk { .. }));
            machine.resume_ask_reply(&mut env, &mut worker, &SessionInterruptReply::ApproveWrite).unwrap_err()
        };
        assert!(err.to_string().contains("observation mode mismatch"), "{err}");
        assert!(machine.events().is_empty());
        assert!(!machine.spans().iter().any(|span| matches!(span.kind, EpisodeSpanKind::ToolObservation { .. })));
    }
}

#[test]
fn swapped_identical_demands_and_wrong_mode_observations_fail_before_resume() {
    use portia_runtime::{
        drive_episode_sync, replay_episode_from_tape, EpisodeReplayTape, EpisodeStep,
        EpistemicDomainEnv, RecordedEffectReply,
    };
    let policy = BankResolutionPolicy::AllRequestedMounted;
    let mut worker = ScriptedWorker::new(policy.clone());
    for (mode, payload) in [
        (Mode::Read, "SELECT id FROM accounts;"),
        (Mode::Ask, "Which account?"),
        (Mode::Write, "UPDATE accounts SET v = 1;"),
        (Mode::Read, "SELECT id FROM accounts;"),
        (Mode::Ask, "Which account?"),
        (Mode::Result, r#"{"rows":[{"a":1,"b":2}],"summary":"done"}"#),
    ] {
        worker.push_turn(mode, "Check.", payload, false);
    }
    let env = MockDomainEnv {
        catalog_probed: true,
        yolo: true,
        ..Default::default()
    };
    let cfg = EpisodeConfig {
        base_ui_turn_index: 10,
        max_turns: 6,
        ask_chitchat_policy: AskChitchatPolicy::AlwaysSuspendAsk,
        ..Default::default()
    };
    let prompt = partition_user_prompt_prefill_spans(
        "Update.",
        cfg.reset_policy.initial_kv_disposition(),
        &policy,
    )
    .remove(0);
    let initial = EpisodeStep::begin_with_bank_resolution(
        env,
        portia_core::machine::PrefillDemand {
            requested_bank: prompt.requested_bank,
            resolved_bank: prompt.resolved_bank,
            pen: PenOwner::HarnessPen,
            chunk: prompt.chunk,
            token_batches: vec![],
            kv_disposition: prompt.kv_disposition,
        },
        cfg,
        policy,
    )
    .unwrap();
    let mut tape = EpisodeReplayTape::new();
    drive_episode_sync(
        initial.clone(),
        &mut worker,
        |mut env, req| {
            let observation = env.execute_action(&req.completed_turn.action, &mut |_| {
                Ok(req.interrupt_reply.clone().unwrap())
            });
            Ok((env, observation))
        },
        |_, _| Ok(SessionInterruptReply::ClarifyAnswer("one".into())),
        Some(&mut tape),
    )
    .unwrap();
    replay_episode_from_tape(initial.clone(), &tape).unwrap();
    let reads: Vec<_> = tape.0.iter().enumerate().filter_map(|(index, effect)| {
        matches!(effect, RecordedEffectReply::ExecAction { observation, .. } if observation.mode == Mode::Read).then_some(index)
    }).collect();
    let asks: Vec<_> = tape
        .0
        .iter()
        .enumerate()
        .filter_map(|(index, effect)| {
            matches!(effect, RecordedEffectReply::SuspendedAsk { .. }).then_some(index)
        })
        .collect();
    let wire = serde_json::to_value(&tape).unwrap();
    let mut boundary = initial.clone();
    let EpisodeStep::Prefill { cont, .. } = &mut boundary else { panic!("initial prefill") };
    cont.ledger.config.base_ui_turn_index = usize::MAX;
    let mut unwitnessed = tape.clone();
    let RecordedEffectReply::ExecAction { witness, .. } = &mut unwitnessed.0[reads[0]] else { panic!("read demand") };
    *witness = None;
    assert!(matches!(replay_episode_from_tape(boundary, &unwitnessed), Err(portia_runtime::RuntimeError::WireFormat(
        portia_runtime::WireFormatError::TurnIndexOverflow { base: usize::MAX, offset: 1 }))));

    let mut short_worker = ScriptedWorker::new(BankResolutionPolicy::AllRequestedMounted);
    for (mode, payload) in [(Mode::Read, "SELECT id FROM accounts;"), (Mode::Ask, "Which account?")] {
        short_worker.push_turn(mode, "Check.", payload, false);
    }
    let mut yielded = EpisodeReplayTape::new();
    drive_episode_sync(initial.clone(), &mut short_worker, |mut env, req| {
        let obs = if req.interrupt_reply == Some(SessionInterruptReply::YieldTerminalAsk) {
            env.chitchat_ask_observation(req.ui_turn_index)
        } else {
            env.execute_action(&req.completed_turn.action, &mut |_| unreachable!())
        };
        Ok((env, obs))
    }, |_, _| Ok(SessionInterruptReply::YieldTerminalAsk), Some(&mut yielded)).unwrap();
    replay_episode_from_tape(initial.clone(), &yielded).unwrap();
    let mut clarified = tape.clone();
    let first_ask = |candidate: &EpisodeReplayTape<common::MockObs, MockDomainEnv>| candidate.0.iter().position(|entry|
        matches!(entry, RecordedEffectReply::ExecAction { observation, .. } if observation.mode == Mode::Ask)).unwrap();
    let (terminal_index, clarification_index) = (first_ask(&yielded), first_ask(&clarified));
    let (RecordedEffectReply::ExecAction { observation: terminal, .. }, RecordedEffectReply::ExecAction { observation: answer, .. }) =
        (&mut yielded.0[terminal_index], &mut clarified.0[clarification_index]) else { unreachable!() };
    std::mem::swap(terminal, answer);
    for swapped in [yielded, clarified] {
        assert!(replay_episode_from_tape(initial.clone(), &swapped).unwrap_err().to_string()
            .contains("interactive Ask observation disagrees with operator yield at UI turn 11"));
    }
    let entry = serde_json::to_string(&tape.0[reads[0]]).unwrap();
    let duplicate = entry.replacen(r#""sql":"#, r#""sql":"discarded","sql":"#, 1);
    assert_ne!(entry, duplicate);
    let error = serde_json::from_str::<RecordedEffectReply<common::MockObs, MockDomainEnv>>(&duplicate).unwrap_err();
    assert!(error.to_string().contains("duplicate JSON object key \"sql\""));
    for (indices, message, witness_path) in [
        (
            &reads,
            "exec_action demand mismatch: ui_turn_index at UI turn 10",
            "/reply/witness",
        ),
        (
            &asks,
            "suspended_ask demand mismatch: ui_turn_index at UI turn 11",
            "/reply",
        ),
    ] {
        assert_eq!(indices.len(), 2);
        let mut swapped = tape.clone();
        swapped.0.swap(indices[0], indices[1]);
        assert!(replay_episode_from_tape(initial.clone(), &swapped)
            .unwrap_err()
            .to_string()
            .contains(message));
        for remove in [false, true] {
            let mut stripped = wire.clone();
            for &index in indices {
                let witness = stripped[index].pointer_mut(witness_path).unwrap();
                if remove {
                    witness.as_object_mut().unwrap().remove("ui_turn_index");
                } else {
                    witness["ui_turn_index"] = serde_json::Value::Null;
                }
            }
            stripped
                .as_array_mut()
                .unwrap()
                .swap(indices[0], indices[1]);
            assert!(
                serde_json::from_value::<EpisodeReplayTape<common::MockObs, MockDomainEnv>>(
                    stripped
                )
                .is_err()
            );
        }
    }
    let mut null_witness = wire.clone();
    for &index in &reads {
        null_witness[index]["reply"]["witness"] = serde_json::Value::Null;
    }
    null_witness.as_array_mut().unwrap().swap(reads[0], reads[1]);
    assert!(serde_json::from_value::<EpisodeReplayTape<common::MockObs, MockDomainEnv>>(null_witness).is_err());

    let result_index = tape
        .0
        .iter()
        .position(|entry| {
            matches!(entry,
        RecordedEffectReply::ExecAction { observation, .. } if observation.mode == Mode::Result)
        })
        .unwrap();
    let mut reordered = wire.clone();
    let row = reordered[result_index]
        .pointer_mut("/reply/witness/action/SubmitResult/payload/rows/0")
        .unwrap();
    assert_eq!(
        row.as_object().unwrap().keys().collect::<Vec<_>>(),
        ["a", "b"]
    );
    *row = serde_json::from_str(r#"{"b":2,"a":1}"#).unwrap();
    let replay_wire =
        |wire| replay_episode_from_tape(initial.clone(), &serde_json::from_value(wire).unwrap());
    assert!(replay_wire(reordered)
        .unwrap_err()
        .to_string()
        .contains("action at UI turn 15"));

    for (index, path, value, expected) in [
        (
            reads[0],
            "/reply/witness/mode",
            serde_json::json!("private-input"),
            "mode at UI turn 10",
        ),
        (
            reads[0],
            "/reply/witness/interrupt_reply",
            serde_json::to_value(SessionInterruptReply::ClarifyAnswer("private-input".into()))
                .unwrap(),
            "interrupt_reply at UI turn 10",
        ),
        (
            asks[0],
            "/reply/widget",
            serde_json::to_value(AskWidgetKind::WriteSqlConfirm {
                sql: "private-input".into(),
            })
            .unwrap(),
            "widget at UI turn 11",
        ),
        (
            asks[0],
            "/reply/prompt",
            serde_json::json!("private-input"),
            "prompt at UI turn 11",
        ),
    ] {
        let mut changed = wire.clone();
        *changed[index].pointer_mut(path).unwrap() = value;
        let error = replay_wire(changed).unwrap_err().to_string();
        assert!(
            error.contains(expected) && !error.contains("private-input"),
            "{error}"
        );
    }

    let mut legacy = tape.clone();
    for entry in &mut legacy.0 {
        if let RecordedEffectReply::ExecAction { witness, .. } = entry {
            *witness = None;
        } else if let RecordedEffectReply::SuspendedAsk { reply, .. } = entry {
            *entry = RecordedEffectReply::Interrupt(reply.clone());
        }
    }
    replay_wire(serde_json::to_value(legacy).unwrap()).unwrap();
    let result = tape
        .0
        .iter()
        .find_map(|entry| {
            if let RecordedEffectReply::ExecAction { observation, .. } = entry {
                (observation.mode == Mode::Result).then(|| observation.clone())
            } else {
                None
            }
        })
        .unwrap();
    let RecordedEffectReply::ExecAction { observation, .. } = &mut tape.0[reads[0]] else {
        unreachable!()
    };
    *observation = result.clone();
    assert!(replay_episode_from_tape(initial.clone(), &tape)
        .unwrap_err()
        .to_string()
        .contains("observation mode mismatch"));
    for asynchronous in [false, true] {
        let mut worker = ScriptedWorker::new(BankResolutionPolicy::AllRequestedMounted);
        worker.push_turn(Mode::Read, "Check.", "SELECT id FROM accounts;", false);
        let mut rejected_tape = EpisodeReplayTape::new();
        let error = if asynchronous {
            futures::executor::block_on(portia_runtime::drive_episode_async(
                initial.clone(),
                &mut worker,
                |env, _| std::future::ready(Ok((env, result.clone()))),
                |_, _| async { unreachable!() },
                Some(&mut rejected_tape),
            ))
        } else {
            drive_episode_sync(
                initial.clone(),
                &mut worker,
                |env, _| Ok((env, result.clone())),
                |_, _| unreachable!(),
                Some(&mut rejected_tape),
            )
        }
        .unwrap_err();
        assert!(error
            .to_string()
            .contains("observation mode mismatch at UI turn 10"));
        assert!(!rejected_tape
            .0
            .iter()
            .any(|entry| matches!(entry, RecordedEffectReply::ExecAction { .. })));
    }
}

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

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn prop_poll_resume_coroutine_matches_batch_driver_and_settled_replay(
        policy in arb_bank_policy(),
        yolo_mode in any::<bool>(),
        operator_approves in any::<bool>(),
        double_nl_flags in proptest::collection::vec(any::<bool>(), 5),
        plan_text in "[A-Za-z0-9_ ,.=]{4,32}",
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

        let reply = if operator_approves { SessionInterruptReply::ApproveWrite } else { SessionInterruptReply::VetoWrite };
        let cfg = EpisodeConfig {
            max_turns: 8,
            decode_policy: portia_runtime::TurnDecodePolicy::with_equal_limits(128),
            model_family: None,
            prior_kv_has_tool_obs: false,
            base_ui_turn_index: 0,
            reset_policy: SessionResetPolicy::ResetModelAndEnvSession,
            ask_chitchat_policy: AskChitchatPolicy::AlwaysSuspendAsk,
            capture: CaptureRequest::none(),
        };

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
        prop_assert_eq!(
            coro_receipt.status,
            if yolo_mode || operator_approves { SessionOutcomeStatus::Completed } else { SessionOutcomeStatus::Abstained }
        );

        let replay = emit_replay_spans_for_episode(
            0,
            "<schema>accounts(id)</schema>\nMutate row 7.",
            KvPrefillDisposition::ResetSessionKv,
            machine.events(),
            &policy,
        ).expect("replay spans");
        let replay_text: String = replay.iter().map(|span| span.text.as_str()).collect();
        prop_assert!(!replay_text.contains("<think>"));
        prop_assert_eq!(&w_batch.slots, &w_coro.slots);
        validate_alternating_chatml_roles(&format!("{replay_text}<|im_start|>user\ndone<|im_end|>\n"))?;
    }

    #[test]
    fn prop_five_span_turn_replay_and_calibration_boundaries_hold_for_all_modes(
        mode in arb_mode(),
        policy in arb_bank_policy(),
        plan in "[A-Za-z0-9_ ,.=]{4,32}",
        body in "[A-Za-z0-9_ ,.=]{4,32}",
    ) {
        let spans = emit_settled_replay_spans_for_turn(0, mode, &plan, &body, &policy);
        prop_assert_eq!(spans[0].requested_bank, CartridgeBank::Base);
        prop_assert_eq!(spans[1].requested_bank, CartridgeBank::OrientTrunk);
        prop_assert_eq!(spans[2].requested_bank, CartridgeBank::ModePlan(mode));
        prop_assert_eq!(spans[3].requested_bank, CartridgeBank::ModePayload(mode));
        prop_assert_eq!(spans[4].requested_bank, CartridgeBank::Base);
        for s in &spans {
            prop_assert_eq!(s.resolved_bank, policy.resolve(s.requested_bank));
        }

        let mut worker = ScriptedWorker::new(policy.clone());
        let history = [CalibrationHistoryEntry::UserPrompt("Check calibration invariant.".into())];
        let cap = drive_teacher_forced_or_on_policy_capture_turn(
            &mut worker,
            0,
            &history,
            common::calibration_header(mode),
            CalibrationPlanMode::TeacherForced { thinking: String::new(), thinking_tokens: vec![],
                plan_line: plan.clone(),
                plan_tokens: vec![(3001, format!(" {}", plan.trim())), (TOKEN_NEWLINE, "\n".into())],
            },
            ForcedPayloadSpec {
                body_tokens: vec![(7001, body.trim().to_string())],
                close_tag_tokens: vec![(TOKEN_NEWLINE, "\n".into()), (8001, mode.route_tag().close_tag().into())],
            },
            &CaptureRequest::pre_mlp([18]),
        ).expect("prop calibration capture");

        let expected_orient = policy.resolve(CartridgeBank::OrientTrunk);
        let expected_base = policy.resolve(CartridgeBank::Base);
        prop_assert_eq!(cap.router_background.last().map(|s| s.token_id), Some(TOKEN_CLOSE_BRACKET));
        let saw_60_on_orient = worker.ops.iter().any(|op| matches!(
            op,
            RecordedOp::ConsumeToken { bank, pen: PenOwner::RouterPen, token_id: TOKEN_CLOSE_BRACKET, .. }
            if *bank == expected_orient
        ));
        prop_assert!(saw_60_on_orient);
        let saw_close_on_base = worker.ops.iter().any(|op| matches!(
            op,
            RecordedOp::ConsumeToken { bank, token_id: 8001, .. }
            if *bank == expected_base
        ));
        prop_assert!(saw_close_on_base);
        validate_alternating_chatml_roles(&format!("{}<|im_start|>user\nnext<|im_end|>\n", cap.full_turn_wire))?;
    }
}

#[test]
fn write_confirm_cycle_detector_double_newline_and_wire_seam_regressions() {
    // 1. Out-of-context WriteSqlConfirm (`Revise`, `FK_ERROR` on `Approve`, `Approve`, and `Veto`):
    let mut env = MockDomainEnv::default();
    let mut worker = ScriptedWorker::new(BankResolutionPolicy::AllRequestedMounted);
    let select_sql = "SELECT id, balance FROM accounts WHERE id = 7;";
    worker.push_turn(Mode::Probe, "Inspect schema tables.", "SHOW TABLES;", false);
    worker.push_turn(Mode::Read, "Read target row 7.", select_sql, false);
    worker.push_turn(Mode::Write, "First draft.", "UPDATE accounts SET balance = 800 WHERE id = 7;", false);
    worker.push_turn(Mode::Write, "FK error draft.", "UPDATE accounts SET balance = 900 /* FK_ERROR */ WHERE id = 7;", false);
    worker.push_turn(Mode::Write, "Clean update.", "UPDATE accounts SET balance = 900 WHERE id = 7;", false);
    worker.push_turn(Mode::Read, "Verify row 7.", select_sql, false);
    worker.push_turn(Mode::Result, "Report balance.", r#"{"rows":[],"summary":"Updated to 900."}"#, false);

    let mut machine = EpisodeMachine::new(
        "<schema>accounts(id)</schema>\nUpdate account 7 to 900.",
        EpisodeConfig {
            max_turns: 10,
            decode_policy: portia_runtime::TurnDecodePolicy::with_equal_limits(128),
            model_family: None,
            prior_kv_has_tool_obs: false,
            base_ui_turn_index: 0,
            reset_policy: SessionResetPolicy::ResetModelAndEnvSession,
            ask_chitchat_policy: AskChitchatPolicy::AlwaysSuspendAsk,
            capture: CaptureRequest::pre_mlp([22]),
        },
    );
    let EpisodeYield::AwaitingAsk { turn_index, widget, completed_turn, spans_so_far, .. } =
        machine.poll_step(&mut env, &mut worker).expect("poll to Write 1")
    else {
        panic!("expected EpisodeYield::AwaitingAsk");
    };
    assert_eq!(turn_index, 2);
    assert_eq!(widget, AskWidgetKind::WriteSqlConfirm { sql: "UPDATE accounts SET balance = 800 WHERE id = 7;".into() });
    verify_single_pen_schedule(&completed_turn.spans, portia_sql_types::lexer::sql_has_unclosed_quote).expect("single-pen schedule");
    assert!(!spans_so_far.iter().any(|s| matches!(
        s.kind,
        EpisodeSpanKind::UserPromptSegment { segment: PrefillSegmentKind::Schema, .. }
    )));
    assert!(machine.resume_ask_reply(&mut env, &mut worker, &SessionInterruptReply::ClarifyAnswer("   ".into())).is_err());
    assert!(machine.is_awaiting_ask());

    let rev_obs = machine
        .resume_ask_reply(&mut env, &mut worker, &SessionInterruptReply::ReviseWrite { operator_note: "set balance to 900".into() })
        .expect("revise");
    assert!(rev_obs.ok && rev_obs.rows_affected == 0 && rev_obs.body_json.contains("REJECTED_WITH_FEEDBACK"));
    assert_eq!(env.write_confirm, WriteConfirmState::Ready);

    let _ = machine.poll_step(&mut env, &mut worker).expect("poll to Write 2");
    let fk_obs = machine.resume_ask_reply(&mut env, &mut worker, &SessionInterruptReply::ApproveWrite).expect("fk error");
    assert!(!fk_obs.ok && fk_obs.body_json.contains("FOREIGN KEY constraint failed"));

    let _ = machine.poll_step(&mut env, &mut worker).expect("poll to Write 3");
    let ok_obs = machine.resume_ask_reply(&mut env, &mut worker, &SessionInterruptReply::ApproveWrite).expect("approve");
    assert!(ok_obs.ok && ok_obs.rows_affected == 1);
    let EpisodeYield::Finished { receipt } = machine.poll_step(&mut env, &mut worker).expect("finish") else {
        panic!("expected Finished");
    };
    assert_eq!((receipt.status, receipt.writes_committed), (SessionOutcomeStatus::Completed, 1));

    // 2. TurnCycleDetector (`Read` max 2 per epoch; idempotent `Write` disarms verification `Read` while keeping duplicate `Write` armed):
    let mut c_env = MockDomainEnv { yolo: true, ..MockDomainEnv::default() };
    let mut c_worker = ScriptedWorker::new(BankResolutionPolicy::UnpatchedBaseTrunk);
    c_worker.push_turn(Mode::Probe, "Probe.", "SHOW TABLES;", false);
    for _ in 0..3 {
        c_worker.push_turn(Mode::Read, "Read.", "SELECT * FROM accounts WHERE id = 7;", false);
    }
    let mut c_machine = EpisodeMachine::new("Inspect 7.", EpisodeConfig::default());
    let err = c_machine.poll_step(&mut c_env, &mut c_worker).expect_err("3rd Read loops");
    assert!(matches!(err.downcast_ref::<SessionRunError>(), Some(SessionRunError::RepeatedTurn { first_turn: 1, repeated_turn: 3, mode: Mode::Read, .. })));
    let err_rcpt = c_machine.summarize_current_outcome(&c_env, &c_worker, RunCompletionState::Errored, Some(&err));
    assert_eq!((err_rcpt.status, err_rcpt.turns_executed), (SessionOutcomeStatus::FailedNoChanges, 3));

    let mut idem_env = MockDomainEnv { yolo: true, ..MockDomainEnv::default() };
    let mut idem_w = ScriptedWorker::new(BankResolutionPolicy::UnpatchedBaseTrunk);
    let r_sql = "SELECT id, val FROM accounts WHERE id = 7;";
    let w_sql = "UPDATE accounts SET val = 10 WHERE id = 7 /* IDEMPOTENT */;";
    idem_w.push_turn(Mode::Probe, "Probe.", "SHOW TABLES;", false);
    idem_w.push_turn(Mode::Read, "Read.", r_sql, false);
    idem_w.push_turn(Mode::Write, "Write.", w_sql, false);
    idem_w.push_turn(Mode::Read, "Verify.", r_sql, false);
    idem_w.push_turn(Mode::Write, "Dup write.", w_sql, false);
    let err2 = EpisodeMachine::new("Ensure val=10.", EpisodeConfig::default())
        .poll_step(&mut idem_env, &mut idem_w)
        .expect_err("dup write");
    assert!(matches!(err2.downcast_ref::<SessionRunError>(), Some(SessionRunError::RepeatedTurn { first_turn: 2, repeated_turn: 4, mode: Mode::Write, .. })));

    // 3. Preserve the sampled double-newline token across live stdio pipe:
    let py_script = r#"python3 -u -c '
import json, sys
samples = [(248069,"</think>"),(74636," Probe"),(60,"]"),(3001," Check."),(271,"\n\n"),(4001,"SHOW TABLES;"),(198,"\n"),(5001,"</sql>"),(248069,"</think>"),(5536," Result"),(60,"]"),(3002," Done."),(271,"\n\n"),(4002,"{\"rows\":[],\"summary\":\"ok\"}"),(198,"\n"),(5002,"</result>")]
for raw in sys.stdin:
    req = json.loads(raw); op = req["op"]
    if op in ("reset_session", "prefill"): print(json.dumps({"status":"prefilled","token_ids":sum(req.get("token_batches", []), []) or [1]}))
    elif op == "generate_raw_tokens": print(json.dumps({"status":"unknown_op","op":"generate_raw_tokens"}))
    elif op == "clone_kv_slot": print(json.dumps({"status":"kv_slot_cloned","src_kv_slot":req["src_kv_slot"],"dst_kv_slot":req["dst_kv_slot"],"existed":True,"seq_len":0}))
    elif op == "drop_kv_slot": print(json.dumps({"status":"kv_slot_dropped","kv_slot":req["kv_slot"],"existed":True}))
    elif op == "sample_token": tid, p = samples.pop(0); print(json.dumps({"status":"sampled_token","token_id":tid,"token_piece":p,"token_ids":[tid]}))
    elif op == "consume_token": assert req["token_id"] == tid; print(json.dumps({"status":"consumed_token","token_ids":[req["token_id"]]}))
'"#;
    let mut stdio_w = StdioQwenWorkerClient::spawn_shell(py_script).expect("spawn python");
    let (_, rcpt2, _) = drive_episode_with_worker(
        &mut MockDomainEnv { yolo: true, ..MockDomainEnv::default() },
        &mut stdio_w,
        "List tables.",
        EpisodeConfig::default(),
        None,
        |_, _| unreachable!(),
        |_| {},
    ).expect("stdio sampled token identity");
    assert_eq!(rcpt2.status, SessionOutcomeStatus::Completed);

    // 4. Deterministic wire/scanner seams (`'abc\'`, `<schema>` newline, `<tool_response>` literal, `Mode::Ask` JSON/brace):
    assert!(!portia_sql_types::lexer::sql_has_unclosed_quote("SELECT 'abc\\'"));
    assert!(has_completed_close_tag_outside_literals("SELECT 'abc\\';\n</sql>", Mode::Read, portia_sql_types::lexer::sql_has_unclosed_quote));
    let prompt = "<schema>CREATE TABLE t(id INT);</schema>\n";
    let rebuilt: String = partition_user_prompt_prefill_spans(
        prompt,
        KvPrefillDisposition::ResetSessionKv,
        &BankResolutionPolicy::AllRequestedMounted,
    )
    .iter()
    .map(|p| serde_json::from_str::<NormalizedWireChunk>(&serde_json::to_string(&p.chunk).unwrap()).unwrap().into_inner())
    .collect();
    assert_eq!(rebuilt, format_user_prompt_envelope(prompt));
    let sql_chunk = "<sql>\nSELECT '<tool_response>\n{\"b\": 1}\n</tool_response>';\n";
    assert_eq!(normalize_wire_chunk(sql_chunk, Some(Mode::Read)), sql_chunk);
    let ask_prose = "{Context}: 24\" rack — proceed?\n</to_user>";
    assert!(has_completed_close_tag_outside_literals(ask_prose, Mode::Ask, portia_sql_types::lexer::sql_has_unclosed_quote));
    assert!(!has_completed_close_tag_outside_literals(ask_prose, Mode::Result, portia_sql_types::lexer::sql_has_unclosed_quote));
    assert!(TypedTurnAction::parse_for_mode(Mode::Result, "{Summary}: 24\" rack offline").is_err());

    let mut m = RelayMachine::with_bank_resolution(BankResolutionPolicy::AllRequestedMounted, portia_sql_types::lexer::sql_has_unclosed_quote);
    let _ = m.flush_harness_prefill(|t| vec![t.len() as u32]).unwrap();
    m.step_trunk_token(portia_core::bpe::TOKEN_THINK_CLOSE, "</think>").unwrap();
    m.flush_harness_prefill(|t| vec![t.len() as u32]).unwrap();
    for (tid, p) in common::mode_tokens(Mode::Ask) {
        m.step_trunk_token_under_grammar(tid, p, &UnconstrainedGrammarCartridge).unwrap();
    }
    let _ = m.flush_harness_prefill(|t| vec![t.len() as u32]).unwrap();
    m.step_trunk_token_under_grammar(3100, " Ask operator. ", &UnconstrainedGrammarCartridge).unwrap();
    m.step_trunk_token_under_grammar(TOKEN_NEWLINE, "\n", &UnconstrainedGrammarCartridge).unwrap();
    let _ = m.flush_harness_prefill(|t| vec![t.len() as u32]).unwrap();
    let json_payload = "{\"question\":\"Confirm \\\"</to_user>\\\" rack id?\"}";
    m.step_trunk_token_under_grammar(4100, &json_payload[..20], &UnconstrainedGrammarCartridge).unwrap();
    assert_eq!(m.phase(), RelayPhase::PayloadBody);
    m.step_trunk_token_under_grammar(4101, &format!("{}\n</to_user>", &json_payload[20..]), &UnconstrainedGrammarCartridge).unwrap();
    assert_eq!(m.into_completed_turn(|t| vec![t.len() as u32]).unwrap().payload, json_payload);
}

#[test]
fn calibration_harvester_settled_replay_and_stdio_8mib_safety_contracts() {
    // 1. On-policy and teacher-forced calibration capture + history validation:
    let mut worker = ScriptedWorker::new(BankResolutionPolicy::AllRequestedMounted);
    worker.samples.push_back((portia_core::bpe::TOKEN_THINK_CLOSE, "</think>".into(), vec![]));
    worker.samples.push_back((3101, " Query row 7 safely.".into(), vec![3101, 3102]));
    worker.samples.push_back((TOKEN_DOUBLE_NEWLINE, "\n\n".into(), vec![TOKEN_DOUBLE_NEWLINE, TOKEN_NEWLINE]));
    let prompt = "Read row 7 from accounts.";
    let history = [CalibrationHistoryEntry::UserPrompt(prompt.into())];
    let captured = drive_teacher_forced_or_on_policy_capture_turn(
        &mut worker,
        0,
        &history,
        common::calibration_header(Mode::Result),
        CalibrationPlanMode::OnPolicy { decode_policy: portia_runtime::TurnDecodePolicy::with_equal_limits(16) },
        ForcedPayloadSpec {
            body_tokens: vec![(7001, "{\"rows\":[],\"summary\":\"".into()), (7002, "ok".into()), (7003, "\"}".into())],
            close_tag_tokens: vec![(TOKEN_NEWLINE, "\n".into()), (8001, "</result>".into())],
        },
        &CaptureRequest::pre_mlp_and_residual([10, 22]),
    ).expect("on-policy capture");
    assert_eq!((captured.oracle_mode, captured.generated_plan_line.as_str()), (Mode::Result, "Query row 7 safely."));
    assert!(captured.router_decision_layers.contains_key(&LayerIndex(10)) && captured.router_decision_layers[&LayerIndex(22)].residual.is_some());
    assert_eq!(
        captured.payload_rows.iter().map(|r| r.boundary.to_string()).collect::<Vec<_>>(),
        vec!["opener", "value", "close_0", "close_1"]
    );
    assert!(validate_calibration_history(&[]).is_err());
    assert!(validate_calibration_history(&[CalibrationHistoryEntry::UserPrompt("a".into()), CalibrationHistoryEntry::UserPrompt("b".into())]).is_err());

    let mut worker_wire = ScriptedWorker::new(BankResolutionPolicy::AllRequestedMounted);
    let wire_cap = EpisodeMachine::<common::MockObs>::capture_calibration_turn(
        &mut worker_wire,
        0,
        &history,
        common::calibration_header(Mode::Probe),
        CalibrationPlanMode::TeacherForced { thinking: String::new(), thinking_tokens: vec![],
            plan_line: "Inspect tables.".into(),
            plan_tokens: vec![(3201, " Inspect tables.".into()), (TOKEN_NEWLINE, "\n".into())],
        },
        ForcedPayloadSpec { body_tokens: vec![(5210, "SHOW TABLES;".into())], close_tag_tokens: vec![(5211, "\n</sql>".into())] },
        &CaptureRequest::pre_mlp([22]),
    ).expect("teacher-forced capture");
    assert_eq!(
        wire_cap.full_turn_wire,
        format!("{}<|im_start|>assistant\n<think>\n</think>\n\n[MODE: Probe]\nPlan: Inspect tables.\n<sql>\nSHOW TABLES;\n</sql><|im_end|>\n", format_user_prompt_envelope(prompt))
    );

    // 2. Unmounted PrefillSegment -> Base collapse & straddled close-tag replay:
    let policy = BankResolutionPolicy::ManifestMounted(BTreeSet::from([CartridgeBank::OrientTrunk, CartridgeBank::ModePayload(Mode::Read)]));
    let mut env = MockDomainEnv { yolo: true, ..MockDomainEnv::default() };
    let mut l_worker = ScriptedWorker::new(policy.clone());
    l_worker.push_turn(Mode::Probe, "Check catalog.", "SHOW TABLES;", false);
    l_worker.push_turn(Mode::Read, "Read row 7.", "SELECT id FROM accounts;", true);
    l_worker.samples.pop_back().unwrap();
    l_worker.samples.push_back((5002, "</sql".into(), vec![5002]));
    l_worker.samples.push_back((5003, ">".into(), vec![5003]));
    l_worker.push_turn(Mode::Result, "Summarize.", r#"{"rows":[],"summary":"done"}"#, false);

    let (events, _, live_spans) = drive_episode_with_worker(&mut env, &mut l_worker, "Inspect accounts.", EpisodeConfig::default(), None, |_, _| unreachable!(), |_| {}).expect("live");
    for s in &live_spans {
        let part = match s.kind {
            EpisodeSpanKind::UserPromptSegment { segment, .. } => segment,
            EpisodeSpanKind::ToolObservation { .. } => portia_core::PrefillSegmentKind::ToolObs,
            _ => continue,
        };
        assert_eq!(s.requested_bank, CartridgeBank::PrefillSegment(part));
        assert_eq!(s.resolved_bank, CartridgeBank::Base);
    }
    let mut exact_worker = ScriptedWorker::new(policy.clone());
    replay_wire_spans_into_worker(&mut exact_worker, &live_spans, KvPrefillDisposition::ResetSessionKv).unwrap();
    let replay_spans = emit_replay_spans_for_episode(0, "Inspect accounts.", KvPrefillDisposition::ResetSessionKv, &events, &policy).unwrap();
    assert_eq!(replay_spans.len(), 18);
    let prefills = |spans: &[portia_runtime::EpisodeWireSpan]| {
        spans.iter().filter(|span| matches!(span.kind,
            EpisodeSpanKind::UserPromptSegment { .. } | EpisodeSpanKind::ToolObservation { .. }))
            .map(|span| (span.requested_bank, span.resolved_bank, span.text.clone()))
            .collect::<Vec<_>>()
    };
    assert_eq!(prefills(&replay_spans), prefills(&live_spans));
    let plan = "Fast-forward.";
    let (event, ff_spans) = fast_forward_turn_in_env(
        &mut MockDomainEnv::default(), 0, Mode::Probe, plan, "SHOW TABLES;", None, &policy,
    ).unwrap();
    let emitted = emit_settled_replay_spans_for_turn(0, event.mode, &event.plan, &event.payload, &policy);
    assert_eq!(&ff_spans[..5], &emitted);
    assert!(event.thinking.is_empty());
    validate_alternating_chatml_roles(&format!("{}{}", format_user_prompt_envelope("Check."), ff_spans.iter().map(|s| s.text.as_str()).collect::<String>())).unwrap();

    // 3. Stdio 8 MiB line cap, crash stderr tail, timeout, wire helpers, & untraced `<tool_response>` history guard:
    assert_eq!(MAX_WORKER_LINE_BYTES, 8 * 1024 * 1024);
    let mut over_w = StdioQwenWorkerClient::spawn_shell(
        "python3 -u -c 'import sys; sys.stdin.readline(); sys.stdout.write(\"x\" * (8 * 1024 * 1024 + 64) + \"\\n\"); sys.stdout.flush()'",
    ).unwrap();
    assert!(format!("{:#}", over_w.reset_session().unwrap_err()).contains("MAX_WORKER_LINE_BYTES"));

    let mut crash_w = StdioQwenWorkerClient::spawn_shell(
        "python3 -u -c 'import sys; sys.stdin.readline(); sys.stderr.write(\"FATAL_CUDA_OOM_TEST\\n\"); sys.stderr.flush(); sys.exit(1)'",
    ).unwrap();
    assert!(format!("{:#}", crash_w.reset_session().unwrap_err()).contains("FATAL_CUDA_OOM_TEST"));

    let mut hang_w = StdioQwenWorkerClient::spawn_shell("python3 -u -c 'import time, sys; sys.stdin.readline(); time.sleep(10)'").unwrap();
    hang_w.set_rpc_timeout(Duration::from_millis(80));
    assert!(format!("{:#}", hang_w.reset_session().unwrap_err()).contains("timed out"));

    assert_eq!(allocate_unique_json_column_keys(&["x".into(), "x#3".into(), "x".into()]), vec!["x", "x#3", "x#4"]);
    assert!(truncate_wire_cell_value(&serde_json::Value::String("é".repeat(600))).as_str().unwrap().contains("total 600 chars"));
    for b in [CaptureBoundary::RouterDecision, CaptureBoundary::Opener, CaptureBoundary::Value, CaptureBoundary::CloseTag { subtoken_index: 0 }] {
        assert_eq!(serde_json::from_str::<CaptureBoundary>(&serde_json::to_string(&b).unwrap()).unwrap(), b);
    }

    let mut empty_reset = ScriptedWorker::new(BankResolutionPolicy::UnpatchedBaseTrunk);
    replay_wire_spans_into_worker(&mut empty_reset, &[], KvPrefillDisposition::ResetSessionKv).unwrap();
    assert_eq!(empty_reset.ops, vec![RecordedOp::ResetSession]);
    let mut empty_warm = ScriptedWorker::new(BankResolutionPolicy::UnpatchedBaseTrunk);
    replay_wire_spans_into_worker(&mut empty_warm, &[], KvPrefillDisposition::PreserveStatefulSessionKv).unwrap();
    assert_eq!(empty_warm.ops, vec![RecordedOp::ResetTaskState]);

    let trace_guard_cmd = concat!(
        "python3 -u -c 'import json, sys\n",
        "for line in sys.stdin:\n",
        "    req = json.loads(line); op = req.get(\"op\"); cap = req.get(\"capture_layers\") or []\n",
        "    layers = {str(l): {\"pre_mlp\": [1.0, 2.0]} for l in cap}\n",
        "    if op in (\"reset_session\", \"reset_task_state\"): resp = {\"status\": \"prefilled\", \"token_ids\": []}\n",
        "    elif op == \"prefill\":\n",
        "        assert not req.get(\"text\", \"\").startswith(\"<|im_start|>user\\n<tool_response>\\n\") or not cap, \"leaked capture on tool_response!\"\n",
        "        resp = {\"status\": \"prefilled\", \"token_ids\": [10], \"captured_layers\": layers, \"top_token_ids\": [50, 51]}\n",
        "    elif op == \"consume_token\": resp = {\"status\": \"consumed_token\", \"token_ids\": [req[\"token_id\"]], \"captured_layers\": layers, \"top_token_ids\": [50, 51]}\n",
        "    else: resp = {\"status\": \"sampled_token\", \"token_id\": 50, \"token_piece\": \"x\", \"token_ids\": [50], \"top_token_ids\": [50, 51]}\n",
        "    sys.stdout.write(json.dumps(resp) + \"\\n\"); sys.stdout.flush()\n'"
    );
    let mut live_client = StdioQwenWorkerClient::spawn_shell(trace_guard_cmd).unwrap();
    live_client.set_capture_layer(Some(22));
    let multi_turn_hist = [
        CalibrationHistoryEntry::UserPrompt("Check t.".into()),
        CalibrationHistoryEntry::AssistantTurn { mode: Mode::Probe, plan: "Probe.".into(), payload: "SHOW TABLES;".into() },
        CalibrationHistoryEntry::ToolObs(ObservationWireChunk::from_tool_response_json(Mode::Probe, "{\"tables\":[\"t\"]}")),
    ];
    let captured = drive_teacher_forced_or_on_policy_capture_turn(
        &mut live_client,
        1,
        &multi_turn_hist,
        common::calibration_header(Mode::Read),
        CalibrationPlanMode::TeacherForced { thinking: String::new(), thinking_tokens: vec![],
            plan_line: "Read t.".into(),
            plan_tokens: vec![(301, " Read t.".into()), (TOKEN_NEWLINE, "\n".into())],
        },
        ForcedPayloadSpec {
            body_tokens: vec![(401, "SELECT 1;".into())],
            close_tag_tokens: vec![(TOKEN_NEWLINE, "\n".into()), (402, "</sql>".into())],
        },
        &CaptureRequest::pre_mlp([22]),
    ).unwrap();
    let layer = LayerIndex(22);
    assert_eq!(captured.router_decision_layers[&layer].pre_mlp, [1.0, 2.0]);
    assert!(!captured.router_background.is_empty());
    assert_eq!(captured.plan_rows.len(), 2);
    assert!(!captured.payload_rows.is_empty());
    for layers in captured.router_background.iter().map(|row| &row.captured_layers)
        .chain(captured.plan_rows.iter().map(|row| &row.preceding_layers))
        .chain(captured.payload_rows.iter().map(|row| &row.captured_layers))
    {
        assert_eq!(layers[&layer].pre_mlp, [1.0, 2.0]);
    }
}

#[test]
fn sql_task_prefix_matches_live_coalgebra_and_fails_closed_on_mismatched_tape() {
    use portia_core::machine::PrefillDemand;
    use portia_sql_types::{InteractionChannel, SessionAccessMode, SqlDialectKind, SqlSessionSocket};
    use portia_runtime::{
        drive_episode_sync, replay_episode_from_tape, EpisodeReplayTape, EpisodeStep,
        EpistemicDomainEnv,
    };
    let socket = SqlSessionSocket::new(
        SqlDialectKind::Sqlite,
        SessionAccessMode::ReadOnly,
        InteractionChannel::SubagentIpc,
    );
    for reset_policy in [
        SessionResetPolicy::ResetModelAndEnvSession,
        SessionResetPolicy::ResetKvPreserveDbSession,
        SessionResetPolicy::PreserveWarmSessionKv,
    ] {
        let env = MockDomainEnv {
            socket: Some(socket),
            ..Default::default()
        };
        let policy = BankResolutionPolicy::AllRequestedMounted;
        let config = EpisodeConfig {
            reset_policy,
            ..Default::default()
        };
        let prompt = "Hello";
        let prefill = PrefillDemand {
            requested_bank: CartridgeBank::Base,
            resolved_bank: CartridgeBank::Base,
            pen: PenOwner::HarnessPen,
            chunk: NormalizedWireChunk::from_user_prompt_envelope(format_user_prompt_envelope(
                prompt,
            )),
            token_batches: vec![],
            kv_disposition: reset_policy.initial_kv_disposition(),
        };
        let initial = EpisodeStep::begin_with_bank_resolution(
            env.clone(),
            prefill,
            config.clone(),
            policy.clone(),
        )
        .unwrap();
        let mut tape = EpisodeReplayTape::new();
        let worker = || {
            let mut w = ScriptedWorker::new(policy.clone());
            w.push_turn(
                Mode::Abstain,
                "Decline.",
                "I cannot perform this request.",
                false,
            );
            w
        };
        let (_, _, pure) = drive_episode_sync(
            initial.clone(),
            &mut worker(),
            |mut env, r| {
                let obs = env.execute_action(&r.completed_turn.action, &mut |_| unreachable!());
                Ok((env, obs))
            },
            |_, _| Ok(SessionInterruptReply::ClarifyAnswer("Hello".into())),
            Some(&mut tape),
        )
        .unwrap();
        let (_, _, replayed) = replay_episode_from_tape(initial.clone(), &tape).unwrap();
        assert_eq!(pure, replayed);
        let mut live = EpisodeMachine::new(prompt, config);
        let mut env = env;
        let mut w = worker();
        let _ = live.poll_step(&mut env, &mut w).unwrap();
        let prefix = if reset_policy.resets_kv() { 2 } else { 1 };
        assert_eq!(&pure[..prefix], &live.spans()[..prefix]);
        let portia_runtime::RecordedEffectReply::SqlPrefill { demand, .. } = &mut tape.0[0] else {
            panic!("missing request witness")
        };
        demand.chunk = NormalizedWireChunk::from_user_prompt_envelope("forged");
        assert!(replay_episode_from_tape(initial, &tape)
            .unwrap_err()
            .to_string()
            .contains("prefill demand mismatch"));
    }
}

fn queue_two_turn_samples(worker: &mut ScriptedWorker) {
    use portia_core::bpe::TOKEN_THINK_CLOSE;

    worker.samples.extend([
        (711, "Private reasoning.".into(), vec![]),
        (TOKEN_THINK_CLOSE, "</think>".into(), vec![]),
        (common::mode_tokens(Mode::Probe)[0].0, " Probe".into(), vec![]),
        (921, "]\n".into(), vec![]),
        (713, " Inspect.".into(), vec![]),
        (TOKEN_DOUBLE_NEWLINE, "\n\n".into(), vec![]),
        (714, "SHOW TABLES;".into(), vec![]),
        (715, "\n</s".into(), vec![]),
        (716, "ql>".into(), vec![]),
    ]);
    worker.push_turn(Mode::Read, "Read a row.", "SELECT id FROM accounts;", false);
    worker.samples.pop_back().unwrap();
    worker.samples.pop_back().unwrap();
    worker.samples.push_back((717, "\n</sql>".into(), vec![]));
}

#[test]
fn two_live_turns_fold_to_verbatim_banked_batches() {

    for policy in [BankResolutionPolicy::AllRequestedMounted, BankResolutionPolicy::UnpatchedBaseTrunk] {
        let mut worker = ScriptedWorker::new(policy.clone());
        worker.select_kv_slot("room");
        queue_two_turn_samples(&mut worker);
        let mut machine = EpisodeMachine::new("Inspect accounts.", EpisodeConfig {
            max_turns: 2,
            capture: CaptureRequest::pre_mlp([22]),
            ..Default::default()
        });
        machine.poll_step(&mut MockDomainEnv::default(), &mut worker).unwrap();

        assert_eq!(machine.events().len(), 2);
        assert_eq!(machine.events()[0].thinking, "Private reasoning.");
        assert_eq!(machine.events()[0].plan, "Inspect.");
        let settled = machine.settled_spans();
        assert_eq!(worker.created_snapshots, 2);
        assert!(machine.spans().iter().any(|span| !span.captured_layers.is_empty()));
        assert!(settled.iter().all(|span| span.captured_layers.is_empty() && span.captured_sites.is_empty()));
        assert!(settled.iter().all(|span| !span.token_ids.is_empty()));
        let recorded_turn_tokens: Vec<_> = machine.spans().iter().filter(|span| matches!(span.kind,
            EpisodeSpanKind::AssistantRelaySpan { phase: RelayPhase::ModeLabel | RelayPhase::PostModePrefill
                | RelayPhase::PlanBody | RelayPhase::PostPlanPrefill | RelayPhase::PayloadBody | RelayPhase::TurnComplete, .. }
        )).flat_map(|span| span.token_ids.iter().map(|id| (span.resolved_bank, *id))).collect();
        let settled_tail_tokens: Vec<_> = settled.iter().filter(|span| matches!(span.kind,
            EpisodeSpanKind::AssistantCollapsedSpan { collapsed_index: 1..=4, .. }
        )).flat_map(|span| span.token_ids.iter().map(|id| (span.resolved_bank, *id))).collect();
        assert_eq!(settled_tail_tokens, recorded_turn_tokens);
        assert_eq!(settled.iter().filter(|span| span.text == "<|im_start|>assistant\n[MODE:").count(), 2);
        assert!(!settled.iter().any(|span| span.text.contains("<think>") || span.text.contains("Private reasoning.")));
        for (tid, requested) in [
            (921, CartridgeBank::ModePlan(Mode::Probe)),
            (TOKEN_DOUBLE_NEWLINE, CartridgeBank::ModePlan(Mode::Probe)),
            (715, CartridgeBank::ModePayload(Mode::Probe)),
            (716, CartridgeBank::Base),
            (717, CartridgeBank::Base),
        ] {
            let live = machine.spans().iter().find(|span| span.token_ids == [tid]).unwrap();
            let retained = settled.iter().find(|span| span.token_ids.contains(&tid)).unwrap();
            assert_eq!(live.requested_bank, requested);
            assert_eq!(live.resolved_bank, retained.resolved_bank);
            assert!(retained.text.contains(&live.text));
            assert!(matches!(live.kind, EpisodeSpanKind::AssistantRelaySpan { .. }));
        }

        let expected: Vec<_> = settled.iter().map(|span| (span.resolved_bank, span.token_ids.clone())).collect();
        assert_eq!(worker.slots["room"], expected);
        assert_eq!(worker.slots.keys().map(String::as_str).collect::<Vec<_>>(), ["default", "room"]);
        let mut cold = ScriptedWorker::new(policy);
        replay_wire_spans_into_worker(&mut cold, settled, KvPrefillDisposition::ResetSessionKv).unwrap();
        assert_eq!(cold.slots["default"], expected);
        assert!(cold.ops.iter().all(|op| matches!(op, RecordedOp::ReplayBatches { .. })));
    }
}

#[test]
fn pre_turn_snapshot_is_dropped_on_ask_error_budget_and_mid_turn_cancel() {
    use portia_runtime::EpisodeStreamEvent;
    use std::sync::atomic::{AtomicBool, Ordering};
    let policy = BankResolutionPolicy::AllRequestedMounted;

    let mut worker = ScriptedWorker::new(policy.clone());
    worker.push_turn(Mode::Ask, "Clarify.", "Which account?", false);
    let mut machine = EpisodeMachine::new("Inspect.", EpisodeConfig {
        ask_chitchat_policy: AskChitchatPolicy::AlwaysSuspendAsk,
        ..Default::default()
    });
    assert!(matches!(machine.poll_step(&mut MockDomainEnv::default(), &mut worker).unwrap(), EpisodeYield::AwaitingAsk { .. }));
    assert_eq!(worker.slots.len(), 1);
    assert_eq!(worker.created_snapshots, 1);
    assert!(machine.settled_spans().iter().any(|span| span.text.contains("Which account?")));

    for outcome in ["worker error", "budget", "cancel"] {
        let mut worker = ScriptedWorker::new(policy.clone());
        worker.push_turn(Mode::Probe, "Inspect.", "SHOW TABLES;", false);
        if outcome == "worker error" {
            worker.samples.truncate(1);
        }
        let mut machine = EpisodeMachine::new("Inspect.", EpisodeConfig {
            decode_policy: if outcome == "budget" { portia_runtime::TurnDecodePolicy::with_equal_limits(2) } else { Default::default() },
            ..Default::default()
        });
        let cancelled = AtomicBool::new(false);
        let err = machine.poll_step_with(&mut MockDomainEnv::default(), &mut worker, Some(&cancelled), |event| {
            if outcome == "cancel" && matches!(event, EpisodeStreamEvent::RelayEvent { .. }) {
                cancelled.store(true, Ordering::Relaxed);
            }
        }).unwrap_err();
        match outcome {
            "worker error" => assert!(err.to_string().contains("ran out of queued tokens")),
            "budget" => assert!(matches!(err.downcast_ref::<SessionRunError>(), Some(SessionRunError::TokenBudgetExceeded { .. }))),
            "cancel" => assert!(matches!(err.downcast_ref::<SessionRunError>(), Some(SessionRunError::Cancelled { .. }))),
            _ => unreachable!(),
        }
        assert_eq!(worker.slots.len(), 1, "{outcome}");
        assert_eq!(worker.created_snapshots, 1, "{outcome}");
        let settled = machine.settled_spans();
        let expected: Vec<_> = settled.iter().map(|span| (span.resolved_bank, span.token_ids.clone())).collect();
        assert_eq!(worker.slots["default"], expected, "{outcome}");
        assert!(settled.iter().all(|span| matches!(span.kind, EpisodeSpanKind::UserPromptSegment { .. })), "{outcome}");
    }

    for during_replay in [false, true] {
        let cancelled = std::sync::Arc::new(AtomicBool::new(false));
        let mut worker = ScriptedWorker::new(policy.clone());
        let caller_slot = "room.__pre_turn_0";
        let caller_state = vec![(CartridgeBank::Base, vec![90210])];
        worker.select_kv_slot(caller_slot);
        worker.slots.insert(caller_slot.into(), caller_state.clone());
        worker.select_kv_slot("room");
        worker.push_turn(Mode::Write, "Update.", "UPDATE accounts SET balance = 1;", false);
        let generated_tokens = worker.samples.len();
        if during_replay {
            worker.cancel_during_replay = Some(cancelled.clone());
        }
        let mut env = MockDomainEnv { catalog_probed: true, yolo: true, ..Default::default() };
        let mut machine = EpisodeMachine::new("Update accounts.", EpisodeConfig {
            reset_policy: SessionResetPolicy::ResetKvPreserveDbSession,
            max_turns: 1,
            ..Default::default()
        });
        let err = machine.poll_step_with(&mut env, &mut worker, Some(&cancelled), |event| {
            match event {
                EpisodeStreamEvent::TurnGenerated { .. } if !during_replay => cancelled.store(true, Ordering::SeqCst),
                EpisodeStreamEvent::TurnSettled { .. } => panic!("cancelled Write settled"),
                _ => {}
            }
        }).unwrap_err();
        assert!(matches!(err.downcast_ref::<SessionRunError>(),
            Some(SessionRunError::Cancelled { tokens_generated, .. }) if *tokens_generated == generated_tokens), "{err}");
        assert_eq!(worker.ops.iter().any(|op| matches!(op, RecordedOp::ReplayBatches { .. })), during_replay);
        assert_eq!(env.next_seq, 0);
        assert!(machine.events().is_empty());
        let EpisodeYield::Finished { receipt } = machine.poll_step(&mut env, &mut worker).unwrap() else {
            panic!("cancelled episode resumed");
        };
        assert_eq!(receipt.status, SessionOutcomeStatus::FailedNoChanges);
        assert_eq!((receipt.turns_executed, receipt.writes_attempted), (0, 0));
        let settled = machine.settled_spans();
        assert!(settled.iter().all(|span| matches!(span.kind, EpisodeSpanKind::UserPromptSegment { .. })));
        let prefix: Vec<_> = settled.iter().map(|s| (s.resolved_bank, s.token_ids.clone())).collect();
        assert_eq!(worker.slots["room"], prefix);
        assert_eq!(worker.slots[caller_slot], caller_state);
        assert_eq!(worker.slots.len(), 3);
        assert_eq!(worker.created_snapshots, 1);
    }

    let cancelled = std::sync::Arc::new(AtomicBool::new(false));
    let mut worker = ScriptedWorker::new(policy);
    worker.push_turn(Mode::Probe, "Inspect.", "SHOW TABLES;", false);
    worker.cancel_during_replay = Some(cancelled.clone());
    let err = portia_runtime::drive_single_relay_turn(
        &mut worker, 0, Default::default(), &UnconstrainedGrammarCartridge,
        &CaptureRequest::none(), Some(&cancelled), |_| {},
    ).unwrap_err();
    assert!(matches!(err.downcast_ref::<SessionRunError>(), Some(SessionRunError::Cancelled { .. })));
    assert_eq!(worker.slots.len(), 1);
    assert!(worker.slots["default"].is_empty());
}

fn physical_two_turn_fold(cache: &str) {
    use portia_core::relay::POST_THINK_TURN_OPEN_PREFILL;
    use portia_runtime::MountedCartridgeState;

    let scripts = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts");
    let dir = tempfile::tempdir().unwrap();
    let mut script = ScriptedWorker::new(BankResolutionPolicy::AllRequestedMounted);
    queue_two_turn_samples(&mut script);
    let args = [
        scripts
            .join("tests/frontier/episode_bf16_worker.py")
            .display()
            .to_string(),
        cache.to_owned(),
        serde_json::to_string(&script.samples).unwrap(),
        dir.path().display().to_string(),
    ];
    let mut worker = StdioQwenWorkerClient::spawn_argv(
        &std::env::var("PORTIA_PYTHON").unwrap_or_else(|_| "python3".into()),
        &args,
        MountedCartridgeState::LoadedManifest {
            available_banks: BTreeSet::from([
                CartridgeBank::ThinkingStance,
                CartridgeBank::OrientTrunk,
                CartridgeBank::ModePlan(Mode::Probe),
                CartridgeBank::ModePayload(Mode::Probe),
                CartridgeBank::ModePlan(Mode::Read),
                CartridgeBank::ModePayload(Mode::Read),
            ]),
        },
        Default::default(),
        Default::default(),
    )
    .unwrap();
    worker.select_kv_slot("live");
    let mut machine = EpisodeMachine::new(
        "Inspect accounts.",
        EpisodeConfig {
            max_turns: 2,
            capture: CaptureRequest::pre_mlp([1]),
            ..Default::default()
        },
    );
    machine
        .poll_step(&mut MockDomainEnv::default(), &mut worker)
        .unwrap_or_else(|err| panic!("{err}: {:?}", worker.stderr_tail()));
    assert_eq!(machine.events().len(), 2);
    let opener = |worker: &mut StdioQwenWorkerClient| {
        worker
            .prefill_untraced(
                CartridgeBank::ThinkingStance,
                PenOwner::HarnessPen,
                NormalizedWireChunk::normalize(POST_THINK_TURN_OPEN_PREFILL, None),
                KvPrefillDisposition::AppendIntraTurnKv,
            )
            .unwrap_or_else(|err| panic!("{err}: {:?}", worker.stderr_tail()))
            .token_ids
    };
    let next_opener = opener(&mut worker);
    let interturn_opener = &machine
        .spans()
        .iter()
        .find(|span| {
            matches!(
                span.kind,
                EpisodeSpanKind::AssistantRelaySpan {
                    turn_index: 1,
                    phase: RelayPhase::TurnOpenPrefill,
                    ..
                }
            )
        })
        .unwrap()
        .token_ids;
    let settled = machine.settled_spans();
    let first_obs = settled
        .iter()
        .position(|span| {
            matches!(
                span.kind,
                EpisodeSpanKind::ToolObservation { turn_index: 0, .. }
            )
        })
        .unwrap();
    for (id, bank) in [
        (921, CartridgeBank::ModePlan(Mode::Probe)),
        (TOKEN_DOUBLE_NEWLINE, CartridgeBank::ModePlan(Mode::Probe)),
        (715, CartridgeBank::ModePayload(Mode::Probe)),
        (716, CartridgeBank::Base),
        (717, CartridgeBank::Base),
    ] {
        assert!(settled
            .iter()
            .any(|span| span.resolved_bank == bank && span.token_ids.contains(&id)));
    }
    for (slot, spans, opener_ids) in [
        ("cold_first", &settled[..=first_obs], interturn_opener),
        ("cold", settled, &next_opener),
    ] {
        worker.select_kv_slot(slot);
        worker
            .prefill_token_batches(
                CartridgeBank::Base,
                PenOwner::HarnessPen,
                &[vec![51]],
                KvPrefillDisposition::ResetSessionKv,
            )
            .unwrap();
        replay_wire_spans_into_worker(&mut worker, spans, KvPrefillDisposition::ResetSessionKv)
            .unwrap();
        assert_eq!(opener(&mut worker), *opener_ids);
        let physical: Vec<(CartridgeBank, Vec<u32>)> = serde_json::from_slice(
            &std::fs::read(dir.path().join(format!("{slot}.json"))).unwrap(),
        )
        .unwrap();
        let expected: Vec<_> = spans
            .iter()
            .map(|s| (s.resolved_bank, s.token_ids.clone()))
            .chain(std::iter::once((
                CartridgeBank::ThinkingStance,
                opener_ids.clone(),
            )))
            .collect();
        assert_eq!(physical, expected);
    }
}

#[test]
fn bf16_two_turn_fold_matches_cold_replay_dense() {
    physical_two_turn_fold("dense");
}

#[test]
fn bf16_two_turn_fold_matches_cold_replay_hybrid() {
    physical_two_turn_fold("hybrid");
}

#[test]
fn tool_obs_error_routes_to_first_class_prefill_bank_and_falls_back_to_base() {
    use portia_core::EpisodeObservation;
    let ok_bank = CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs);
    let err_bank = CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObsError);

    for (mounted_err, expected_resolved_err) in [
        (false, CartridgeBank::Base),
        (true, err_bank),
    ] {
        let mut mounted = BTreeSet::from([
            CartridgeBank::OrientTrunk,
            CartridgeBank::ModePayload(Mode::Probe),
            CartridgeBank::ModePayload(Mode::Write),
            CartridgeBank::ModePayload(Mode::Abstain),
            ok_bank,
        ]);
        if mounted_err {
            mounted.insert(err_bank);
        }
        let policy = BankResolutionPolicy::ManifestMounted(mounted);
        let mut env = MockDomainEnv {
            yolo: true,
            ..MockDomainEnv::default()
        };
        let mut worker = ScriptedWorker::new(policy.clone());
        // Turn 0: Probe succeeds -> `Prefill:ToolObs`.
        worker.push_turn(Mode::Probe, "Probe schema.", "SHOW TABLES;", false);
        // Turn 1: Write fails with SQL foreign-key error (`!obs.is_ok()`) -> `Prefill:ToolObsError`.
        worker.push_turn(Mode::Write, "Try write.", "UPDATE accounts SET v = 1 /* FK_ERROR */;", false);
        // Turn 2: Abstain finishes cleanly after SQL error.
        worker.push_turn(Mode::Abstain, "Stop after SQL error.", r#"{"reason":"fk constraint failed"}"#, false);

        let (events, _, spans) = drive_episode_with_worker(
            &mut env,
            &mut worker,
            "Test ToolObsError bank routing.",
            EpisodeConfig::default(),
            None,
            |_, _| unreachable!(),
            |_| {},
        )
        .expect("episode completes");

        let obs_spans: Vec<_> = spans
            .iter()
            .filter(|s| matches!(s.kind, EpisodeSpanKind::ToolObservation { .. }))
            .collect();
        assert_eq!(obs_spans.len(), 2);
        assert!(events[0].observation.is_ok());
        assert!(!events[1].observation.is_ok());
        assert_eq!(obs_spans[0].requested_bank, ok_bank);
        assert_eq!(obs_spans[0].resolved_bank, ok_bank);
        assert_eq!(obs_spans[1].requested_bank, err_bank);
        assert_eq!(obs_spans[1].resolved_bank, expected_resolved_err);

        let replayed = emit_replay_spans_for_episode(
            0,
            "Test ToolObsError bank routing.",
            KvPrefillDisposition::ResetSessionKv,
            &events,
            &policy,
        )
        .expect("replay spans");
        let replayed_obs: Vec<_> = replayed
            .iter()
            .filter(|s| matches!(s.kind, EpisodeSpanKind::ToolObservation { .. }))
            .collect();
        assert_eq!(replayed_obs.len(), 2);
        assert_eq!(replayed_obs[0].requested_bank, ok_bank);
        assert_eq!(replayed_obs[0].resolved_bank, ok_bank);
        assert_eq!(replayed_obs[1].requested_bank, err_bank);
        assert_eq!(replayed_obs[1].resolved_bank, expected_resolved_err);
    }
}
