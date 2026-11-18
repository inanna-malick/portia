//! Calibration harvester (`CalibrationHistoryEntry`), 4-span replay parity, `Base` collapse on
//! unmounted `PrefillSegment`s, and `8 MiB` stdio worker safety tests (`<= 350` LOC).

mod common;

use common::{MockDomainEnv, RecordedOp, ScriptedWorker};
use portia_core::bpe::{TOKEN_CLOSE_BRACKET, TOKEN_DOUBLE_NEWLINE, TOKEN_NEWLINE};
use portia_core::relay::BankResolutionPolicy;
use portia_core::{CartridgeBank, KvPrefillDisposition, LayerIndex, Mode, PenOwner};
use portia_runtime::{
    allocate_unique_json_column_keys, drive_episode_with_worker,
    drive_teacher_forced_or_on_policy_capture_turn, emit_replay_spans_for_completed_turn,
    emit_replay_spans_for_episode, emit_replay_spans_for_turn, fast_forward_turn_in_env,
    format_lotl_user_prompt_envelope, partition_user_prompt_prefill_spans,
    replay_wire_spans_into_worker, truncate_wire_cell_value, validate_calibration_history,
    CalibrationHistoryEntry, CalibrationPlanMode, CaptureBoundary, CaptureRequest, EpisodeConfig,
    EpisodeMachine, EpisodeSpanKind, ForcedPayloadSpec, SessionOutcomeStatus,
    StdioQwenWorkerClient, MAX_WORKER_LINE_BYTES,
};
use std::collections::BTreeSet;
use std::time::Duration;

#[test]
fn calibration_harvester_runs_closing_bracket_60_under_orient_and_detaches_close_tag_to_base() {
    let mut worker = ScriptedWorker::new(BankResolutionPolicy::AllRequestedMounted);
    worker
        .samples
        .push_back((3101, " Query row 7 safely.".to_string(), vec![3101, 3102]));
    worker.samples.push_back((
        TOKEN_DOUBLE_NEWLINE,
        "\n\n".to_string(),
        vec![TOKEN_DOUBLE_NEWLINE, TOKEN_NEWLINE],
    ));

    let prompt = "Read row 7 from accounts.";
    let history = [CalibrationHistoryEntry::UserPrompt(prompt.to_string())];
    let capture_spec = CaptureRequest::pre_mlp_and_residual([10, 22]);
    let body_tokens = vec![
        (7001, "{\"rows\":[],\"summary\":\"".to_string()),
        (7002, "row_7_ok".to_string()),
        (7003, "\"}".to_string()),
    ];
    let close_tokens = vec![
        (TOKEN_NEWLINE, "\n".to_string()),
        (8001, "</result>".to_string()),
    ];

    let captured = drive_teacher_forced_or_on_policy_capture_turn(
        &mut worker,
        0,
        &history,
        Mode::Result,
        CalibrationPlanMode::OnPolicy { max_plan_tokens: 16 },
        ForcedPayloadSpec::PreTokenized {
            body_tokens,
            close_tag_tokens: close_tokens,
        },
        &capture_spec,
    )
    .expect("calibration capture turn");

    assert_eq!(captured.oracle_mode, Mode::Result);
    assert_eq!(captured.generated_plan_line, "Query row 7 safely.");
    assert!(captured.router_decision_layers.contains_key(&LayerIndex(10)));
    assert!(captured.router_decision_layers[&LayerIndex(22)]
        .residual
        .is_some());
    assert_eq!(
        captured.router_background.last().map(|s| s.token_id),
        Some(TOKEN_CLOSE_BRACKET)
    );
    assert!(worker.ops.iter().any(|op| {
        matches!(
            op,
            RecordedOp::ConsumeToken {
                bank: CartridgeBank::OrientTrunk,
                pen: PenOwner::RouterPen,
                token_id: TOKEN_CLOSE_BRACKET,
                ..
            }
        )
    }));
    assert!(worker.ops.iter().any(|op| {
        matches!(
            op,
            RecordedOp::ConsumeToken {
                bank: CartridgeBank::Base,
                token_id: 8001,
                ..
            }
        )
    }));
    let boundary_tags: Vec<String> = captured
        .payload_rows
        .iter()
        .map(|r| r.boundary.to_string())
        .collect();
    assert_eq!(boundary_tags, vec!["opener", "value", "close_0", "close_1"]);

    // Verify `validate_calibration_history` rejects empty or non-alternating histories:
    assert!(validate_calibration_history(&[]).is_err());
    assert!(validate_calibration_history(&[
        CalibrationHistoryEntry::UserPrompt("a".into()),
        CalibrationHistoryEntry::UserPrompt("b".into()),
    ])
    .is_err());

    let mut worker_wire = ScriptedWorker::new(BankResolutionPolicy::AllRequestedMounted);
    let wire_cap = EpisodeMachine::<common::MockObs>::capture_calibration_turn(
        &mut worker_wire,
        0,
        &history,
        Mode::Probe,
        CalibrationPlanMode::TeacherForced {
            plan_line: "Inspect tables.".to_string(),
            plan_tokens: vec![
                (3201, " Inspect tables.".to_string()),
                (TOKEN_NEWLINE, "\n".to_string()),
            ],
        },
        ForcedPayloadSpec::WireText {
            payload_body: "SHOW TABLES;".to_string(),
        },
        &CaptureRequest::pre_mlp([22]),
    )
    .expect("WireText calibration capture");
    let prefix = format_lotl_user_prompt_envelope(prompt);
    assert_eq!(
        wire_cap.full_turn_wire,
        format!(
            "{prefix}<|im_start|>assistant\n<think>\n[MODE: PROBE]\nPlan: Inspect tables.\n</think>\n<sql>\nSHOW TABLES;\n</sql><|im_end|>\n"
        )
    );
}

#[test]
fn four_span_replay_and_unmounted_prefill_segment_base_collapse_match_live_turns() {
    let mounted = BTreeSet::from([
        CartridgeBank::OrientTrunk,
        CartridgeBank::ModePayload(Mode::Read),
    ]);
    let policy = BankResolutionPolicy::ManifestMounted(mounted);
    let mut env = MockDomainEnv {
        yolo: true,
        ..MockDomainEnv::default()
    };
    let mut worker = ScriptedWorker::new(policy.clone());
    worker.push_turn(Mode::Probe, "Check catalog.", "SHOW TABLES;", false);
    worker.push_turn(Mode::Read, "Read row 7.", "SELECT id FROM accounts;", true);
    worker.samples.pop_back().unwrap();
    worker.samples.push_back((5002, "</sql".into(), vec![5002]));
    worker.samples.push_back((5003, ">".into(), vec![5003]));
    worker.push_turn(Mode::Result, "Summarize.", r#"{"rows":[],"summary":"done"}"#, false);

    let (events, receipt, live_spans) = drive_episode_with_worker(
        &mut env,
        &mut worker,
        "Inspect accounts.",
        EpisodeConfig::default(),
        None,
        |_, _| unreachable!(),
        |_| {},
    )
    .expect("live episode");
    assert_eq!(receipt.status, SessionOutcomeStatus::Completed);

    // Root 2A: When `PrefillSegment` is NOT mounted in a 13-bank SQL cartridge, both
    // `requested_bank` AND `resolved_bank` collapse cleanly to `CartridgeBank::Base`!
    for s in &live_spans {
        if matches!(
            s.kind,
            EpisodeSpanKind::UserPromptSegment { .. } | EpisodeSpanKind::ToolObservation { .. }
        ) {
            assert_eq!(s.requested_bank, CartridgeBank::Base);
            assert_eq!(s.resolved_bank, CartridgeBank::Base);
        }
    }

    let mut exact_worker = ScriptedWorker::new(policy.clone());
    replay_wire_spans_into_worker(
        &mut exact_worker,
        &live_spans,
        KvPrefillDisposition::ResetSessionKv,
    )
    .unwrap();
    let mut replay_forwards = Vec::new();
    let mut previous = None;
    for (i, op) in exact_worker.ops.iter().enumerate() {
        let RecordedOp::ReplayBatches { bank, pen, batches, reset_kv } = op else {
            panic!("live history must replay its recorded IDs");
        };
        assert_eq!(*reset_kv, i == 0);
        assert_ne!(previous.replace((*bank, *pen)), Some((*bank, *pen)));
        replay_forwards.extend(batches.iter().map(|ids| (*bank, *pen, ids.clone())));
    }
    let live_forwards: Vec<_> = worker.ops.iter().filter_map(|op| match op {
        RecordedOp::Prefill { bank, pen, text, .. } => {
            Some((*bank, *pen, text.bytes().take(8).map(u32::from).collect()))
        }
        RecordedOp::ConsumeToken { bank, pen, token_id, .. } => Some((*bank, *pen, vec![*token_id])),
        _ => None,
    }).collect();
    assert_eq!(replay_forwards, live_forwards);
    assert!(replay_forwards.windows(2).any(|pair|
        pair[0] == (CartridgeBank::ModePayload(Mode::Read), PenOwner::PayloadPen, vec![5002])
            && pair[1] == (CartridgeBank::Base, PenOwner::PayloadPen, vec![5003])
    ));

    let replay_spans = emit_replay_spans_for_episode(
        0,
        "Inspect accounts.",
        KvPrefillDisposition::ResetSessionKv,
        &events,
        &policy,
    )
    .expect("emit replay spans");
    assert_eq!(replay_spans.len(), 15);
    assert_eq!(
        live_spans.iter().map(|s| s.text.as_str()).collect::<String>(),
        replay_spans.iter().map(|s| s.text.as_str()).collect::<String>(),
    );
    for (live, rep) in live_spans.iter().filter(|s| !matches!(s.kind, EpisodeSpanKind::AssistantRelaySpan { .. })).zip(
        replay_spans.iter().filter(|s| !matches!(s.kind, EpisodeSpanKind::AssistantCollapsedSpan { .. }))
    ) {
        assert_eq!(live.requested_bank, rep.requested_bank);
        assert_eq!(live.resolved_bank, rep.resolved_bank);
    }

    let read_spans =
        emit_replay_spans_for_turn(1, Mode::Read, "Read row 7.", "SELECT id FROM accounts;", &policy);
    assert_eq!(read_spans[0].requested_bank, CartridgeBank::OrientTrunk);
    assert_eq!(read_spans[1].requested_bank, CartridgeBank::ModePlan(Mode::Read));
    assert_eq!(read_spans[1].resolved_bank, CartridgeBank::Base);
    assert_eq!(read_spans[2].requested_bank, CartridgeBank::ModePayload(Mode::Read));
    assert_eq!(read_spans[2].resolved_bank, CartridgeBank::ModePayload(Mode::Read));
    assert_eq!(read_spans[3].requested_bank, CartridgeBank::Base);

    let mut child_worker = ScriptedWorker::new(policy.clone());
    replay_wire_spans_into_worker(
        &mut child_worker,
        &replay_spans,
        KvPrefillDisposition::ResetSessionKv,
    )
    .expect("replay into worker");
    assert_eq!(child_worker.ops.len(), 15);

    let mut ff_env = MockDomainEnv::default();
    let (_, ff_spans) = fast_forward_turn_in_env(
        &mut ff_env,
        0,
        Mode::Probe,
        "Fast-forward probe.",
        "SHOW TABLES;",
        None,
        &policy,
    )
    .expect("fast-forward turn");
    let ff_wire = format!(
        "{}{}",
        format_lotl_user_prompt_envelope("Check schema."),
        ff_spans.iter().map(|s| s.text.as_str()).collect::<String>()
    );
    portia_runtime::validate_alternating_chatml_roles(&ff_wire).unwrap();
    let _ = emit_replay_spans_for_completed_turn;
}

#[test]
fn stdio_worker_enforces_8_mib_line_cap_timeout_stderr_tail_and_wire_helpers() {
    assert_eq!(MAX_WORKER_LINE_BYTES, 8 * 1024 * 1024);

    let oversize_cmd =
        "python3 -u -c 'import sys; sys.stdin.readline(); sys.stdout.write(\"x\" * (8 * 1024 * 1024 + 64) + \"\\n\"); sys.stdout.flush()'";
    let mut over_worker = StdioQwenWorkerClient::spawn_shell(oversize_cmd).expect("spawn oversize");
    let over_err = over_worker.reset_session().expect_err("line > 8 MiB must fail");
    assert!(format!("{over_err:#}").contains("MAX_WORKER_LINE_BYTES"));

    let crash_cmd =
        "python3 -u -c 'import sys; sys.stdin.readline(); sys.stderr.write(\"FATAL_CUDA_OOM_TEST\\n\"); sys.stderr.flush(); sys.exit(1)'";
    let mut crash_worker = StdioQwenWorkerClient::spawn_shell(crash_cmd).expect("spawn crash");
    let crash_err = crash_worker.reset_session().expect_err("crash must surface");
    assert!(format!("{crash_err:#}").contains("FATAL_CUDA_OOM_TEST"));

    let hang_cmd = "python3 -u -c 'import time, sys; sys.stdin.readline(); time.sleep(10)'";
    let mut hang_worker = StdioQwenWorkerClient::spawn_shell(hang_cmd).expect("spawn hang");
    hang_worker.set_rpc_timeout(Duration::from_millis(80));
    let hang_err = hang_worker.reset_session().expect_err("hang must time out");
    assert!(format!("{hang_err:#}").contains("timed out"));

    assert_eq!(
        allocate_unique_json_column_keys(&["x".into(), "x#3".into(), "x".into()]),
        vec!["x", "x#3", "x#4"]
    );
    let long_str = serde_json::Value::String("é".repeat(600));
    assert!(truncate_wire_cell_value(&long_str)
        .as_str()
        .unwrap()
        .contains("total 600 chars"));

    for b in [
        CaptureBoundary::RouterDecision,
        CaptureBoundary::Opener,
        CaptureBoundary::Value,
        CaptureBoundary::CloseTag { subtoken_index: 0 },
        CaptureBoundary::CloseTag { subtoken_index: 3 },
    ] {
        let json = serde_json::to_string(&b).unwrap();
        assert_eq!(serde_json::from_str::<CaptureBoundary>(&json).unwrap(), b);
    }

    let unpatched_parts = partition_user_prompt_prefill_spans(
        "<schema>t(a)</schema>\nhi",
        KvPrefillDisposition::ResetSessionKv,
        &BankResolutionPolicy::UnpatchedBaseTrunk,
    );
    assert_eq!(unpatched_parts.len(), 1);
    assert_eq!(unpatched_parts[0].requested_bank, CartridgeBank::Base);
    assert_eq!(unpatched_parts[0].resolved_bank, CartridgeBank::Base);

    // Verify `replay_wire_spans_into_worker` on empty root slice resets session/task state cleanly,
    // and `StdioQwenWorkerClient` with `set_capture_layer` armed never leaks `<tool_response>` history
    // prefills into `captured_layer_trace` during `drive_teacher_forced_or_on_policy_capture_turn`!
    let mut empty_reset_worker = ScriptedWorker::new(BankResolutionPolicy::UnpatchedBaseTrunk);
    replay_wire_spans_into_worker(
        &mut empty_reset_worker,
        &[],
        KvPrefillDisposition::ResetSessionKv,
    )
    .expect("empty reset replay");
    assert_eq!(empty_reset_worker.ops, vec![RecordedOp::ResetSession]);

    let mut empty_warm_worker = ScriptedWorker::new(BankResolutionPolicy::UnpatchedBaseTrunk);
    replay_wire_spans_into_worker(
        &mut empty_warm_worker,
        &[],
        KvPrefillDisposition::PreserveStatefulSessionKv,
    )
    .expect("empty warm replay");
    assert_eq!(empty_warm_worker.ops, vec![RecordedOp::ResetTaskState]);

    let trace_guard_cmd = concat!(
        "python3 -u -c 'import json, sys\n",
        "for line in sys.stdin:\n",
        "    req = json.loads(line)\n",
        "    op = req.get(\"op\")\n",
        "    cap = req.get(\"capture_layers\") or []\n",
        "    layers = {str(l): {\"pre_mlp\": [1.0, 2.0]} for l in cap}\n",
        "    if op in (\"reset_session\", \"begin_task\", \"reset_task_state\"):\n",
        "        resp = {\"status\": \"prefilled\", \"token_ids\": []}\n",
        "    elif op == \"prefill\":\n",
        "        assert \"<tool_response>\" not in req.get(\"text\", \"\") or not cap, \"leaked capture on tool_response!\"\n",
        "        resp = {\"status\": \"prefilled\", \"token_ids\": [10], \"captured_layers\": layers, \"top_token_ids\": [50, 51]}\n",
        "    elif op == \"consume_token\":\n",
        "        resp = {\"status\": \"consumed_token\", \"token_ids\": [req[\"token_id\"]], \"captured_layers\": layers, \"top_token_ids\": [50, 51]}\n",
        "    else:\n",
        "        resp = {\"status\": \"sampled_token\", \"token_id\": 50, \"token_piece\": \"x\", \"token_ids\": [50], \"top_token_ids\": [50, 51]}\n",
        "    sys.stdout.write(json.dumps(resp) + \"\\n\"); sys.stdout.flush()\n'"
    );
    let mut live_client =
        StdioQwenWorkerClient::spawn_shell(trace_guard_cmd).expect("spawn trace guard worker");
    live_client.set_capture_layer(Some(22));
    let multi_turn_hist = [
        CalibrationHistoryEntry::UserPrompt("Check t.".into()),
        CalibrationHistoryEntry::AssistantTurn {
            mode: Mode::Probe,
            plan: "Probe.".into(),
            payload: "SHOW TABLES;".into(),
        },
        CalibrationHistoryEntry::ToolObs(
            portia_runtime::ObservationWireChunk::from_tool_response_json(
                Mode::Probe,
                "{\"tables\":[\"t\"]}",
            ),
        ),
    ];
    let _ = drive_teacher_forced_or_on_policy_capture_turn(
        &mut live_client,
        1,
        &multi_turn_hist,
        Mode::Read,
        CalibrationPlanMode::TeacherForced {
            plan_line: "Read t.".into(),
            plan_tokens: vec![(301, " Read t.".into()), (TOKEN_NEWLINE, "\n".into())],
        },
        ForcedPayloadSpec::PreTokenized {
            body_tokens: vec![(401, "SELECT 1;".into())],
            close_tag_tokens: vec![(TOKEN_NEWLINE, "\n".into()), (402, "</sql>".into())],
        },
        &CaptureRequest::pre_mlp([22]),
    )
    .expect("live client turn-local capture");
    // Exact turn-local trace count:
    // 1 (`[MODE:`) + 2 (`" READ"`, `"]"`) + 1 (`\nPlan:`) + 2 (plan tokens) + 1 (`</think>\n<sql>\n`) + 3 (body + close) = 10!
    // Zero earlier-turn UserPrompt / AssistantTurn / `<tool_response>` / `<|im_end|>` rows!
    assert_eq!(live_client.take_captured_layer_trace().len(), 10);
}
