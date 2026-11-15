//! Comprehensive unit tests for `portia-runtime` covering:
//! (a) multi-turn `Probe -> Read -> Ask (suspend & resume + invalid-reply retry) -> Write -> Verify Read -> Result`,
//! (b) `TurnCycleDetector` & duplicate-turn unexecuted error accounting,
//! (c) double-newline `tid = 271 -> 198` BPE healing across both mock and live OS-pipe `StdioQwenWorkerClient`,
//! (d) teacher-forced + on-policy `Plan:` calibration capture asserting `]` (`tid = 60`) under `OrientTrunk`,
//! (e) exact 4-span replay parity + `8 MiB` pipe cap + `<= 350` LOC per-file source budget.

mod common;

use common::{MockDomainEnv, RecordedOp, ScriptedWorker};
use portia_core::bpe::{TOKEN_CLOSE_BRACKET, TOKEN_DOUBLE_NEWLINE, TOKEN_NEWLINE};
use portia_core::relay::{verify_single_pen_schedule, BankResolutionPolicy};
use portia_core::{
    CartridgeBank, KvPrefillDisposition, LayerIndex, Mode, PenOwner, PrefillSegmentKind,
};
use portia_runtime::{
    allocate_unique_json_column_keys, drive_episode_with_worker,
    drive_teacher_forced_or_on_policy_capture_turn, emit_replay_spans_for_completed_turn,
    emit_replay_spans_for_episode, emit_replay_spans_for_turn, fast_forward_turn_in_env,
    format_lotl_user_prompt_envelope, partition_user_prompt_prefill_spans,
    replay_wire_spans_into_worker, truncate_wire_cell_value, AskChitchatPolicy, AskWidgetKind,
    CalibrationPlanMode, CaptureBoundary, CaptureRequest, EpisodeConfig, EpisodeMachine,
    EpisodeSpanKind, EpisodeYield, ForcedPayloadSpec, RunCompletionState, SessionOutcomeStatus,
    SessionResetPolicy, SessionRunError, StdioQwenWorkerClient, WorkerTransport,
    MAX_WORKER_LINE_BYTES,
};
use std::collections::BTreeSet;
use std::path::Path;
use std::time::Duration;

#[test]
fn all_portia_runtime_source_files_stay_strictly_at_or_below_350_loc() {
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut checked = 0usize;
    let mut stack = vec![src_dir];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).expect("read src dir") {
            let entry = entry.expect("dir entry");
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
                let raw = std::fs::read_to_string(&path).expect("read rs file");
                let loc = raw.lines().count();
                assert!(
                    loc <= 350,
                    "Source file {} is {} LOC, exceeding the strict <= 350 LOC budget!",
                    path.display(),
                    loc
                );
                checked += 1;
            }
        }
    }
    assert!(checked >= 8, "expected at least 8 source files, found {checked}");
}

#[test]
fn multi_turn_probe_read_suspend_ask_write_verify_result_preserves_state_and_single_pen() {
    let mut env = MockDomainEnv::default();
    let mut worker = ScriptedWorker::new(BankResolutionPolicy::AllRequestedMounted);

    // 6-turn canonical trajectory: Probe -> Read -> Ask (suspends!) -> Write -> Verify Read -> Result
    let select_sql = "SELECT id, balance, policy FROM accounts WHERE id = 7;";
    worker.push_turn(Mode::Probe, "Inspect schema tables.", "SHOW TABLES;", false);
    worker.push_turn(Mode::Read, "Read target row 7.", select_sql, false);
    worker.push_turn(
        Mode::Ask,
        "Request Steward approval for row 7.",
        r#"{"select":"Authorize balance update on id=7?","options":["ALLOW","DENY"]}"#,
        false,
    );
    worker.push_turn(
        Mode::Write,
        "Apply authorized update.",
        "UPDATE accounts SET balance = 900 WHERE id = 7;",
        false,
    );
    // Note: identical `select_sql` after Write must succeed because `allow_post_write_verification_reads` disarms Read!
    worker.push_turn(Mode::Read, "Verify updated row 7.", select_sql, false);
    worker.push_turn(
        Mode::Result,
        "Report verified balance.",
        r#"{"summary":"Updated account 7 balance to 900."}"#,
        false,
    );

    let cfg = EpisodeConfig {
        max_turns: 8,
        max_tokens_per_turn: 128,
        base_ui_turn_index: 0,
        reset_policy: SessionResetPolicy::ResetModelAndEnvSession,
        ask_chitchat_policy: AskChitchatPolicy::AlwaysSuspendAsk,
        capture: CaptureRequest::pre_mlp([22]),
    };
    let mut machine = EpisodeMachine::new("<schema>accounts(id)</schema>\nUpdate account 7 to 900.", cfg);

    // First poll runs Probe -> Read -> suspends at Ask!
    let yield_1 = machine.poll_step(&mut env, &mut worker).expect("poll to Ask");
    let EpisodeYield::AwaitingAsk {
        turn_index,
        plan,
        ask_payload,
        widget,
        completed_turn,
        spans_so_far,
        ..
    } = yield_1
    else {
        panic!("expected EpisodeYield::AwaitingAsk, got {yield_1:?}");
    };
    assert_eq!(turn_index, 2);
    assert_eq!(plan.trim(), "Request Steward approval for row 7.");
    assert!(ask_payload.contains("Authorize balance update"));
    assert!(matches!(widget, AskWidgetKind::StewardPermissionChoice { .. }));
    verify_single_pen_schedule(&completed_turn.spans).expect("single-pen schedule valid");
    // `<schema>...</schema>` was partitioned into its own `Prefill:Schema` span under `AllRequestedMounted`!
    assert!(spans_so_far.iter().any(|s| matches!(
        s.kind,
        EpisodeSpanKind::UserPromptSegment {
            segment: PrefillSegmentKind::Schema,
            ..
        }
    )));
    assert!(machine.is_awaiting_ask());
    assert_eq!(machine.events().len(), 2);

    // Calling `poll_step` before `resume_ask_reply` fails closed without losing `AwaitingAsk`.
    assert!(machine.poll_step(&mut env, &mut worker).is_err());
    assert!(machine.is_awaiting_ask());

    // Supplying an invalid Steward reply returns Err while keeping `AwaitingAsk` + warm KV intact!
    let bad = machine.resume_ask_reply(&mut env, &mut worker, "MAYBE_LATER");
    assert!(bad.is_err());
    assert!(machine.is_awaiting_ask());
    assert_eq!(machine.events().len(), 2);

    // Supplying `"ALLOW"` resumes cleanly and prefills `<tool_response>` under `Prefill:ToolObs`.
    let ask_obs = machine
        .resume_ask_reply(&mut env, &mut worker, "ALLOW")
        .expect("valid ALLOW reply");
    assert!(ask_obs.ok);
    assert!(!machine.is_awaiting_ask());
    assert_eq!(machine.events().len(), 3);

    // Second poll runs Write -> Verify Read -> Result -> Finished!
    let yield_2 = machine.poll_step(&mut env, &mut worker).expect("poll to Result");
    let EpisodeYield::Finished { receipt } = yield_2 else {
        panic!("expected EpisodeYield::Finished, got {yield_2:?}");
    };
    let receipt = *receipt;
    assert_eq!(receipt.status, SessionOutcomeStatus::Completed);
    assert_eq!(receipt.turns_executed, 6);
    assert_eq!(receipt.writes_attempted, 1);
    assert_eq!(receipt.writes_committed, 1);
    assert_eq!(
        receipt.final_answer,
        Some(serde_json::json!({"summary": "Updated account 7 balance to 900."}))
    );
    assert!(machine
        .spans()
        .iter()
        .any(|s| s.captured_pre_mlp_l2_norm(22).is_some()));
}

#[test]
fn turn_cycle_detector_aborts_duplicate_read_without_counting_unexecuted_turn() {
    let mut env = MockDomainEnv {
        require_steward_ask: false,
        ..MockDomainEnv::default()
    };
    let mut worker = ScriptedWorker::new(BankResolutionPolicy::UnpatchedBaseTrunk);
    worker.push_turn(Mode::Probe, "Probe catalog.", "SHOW TABLES;", false);
    worker.push_turn(Mode::Read, "Read row 7.", "SELECT * FROM accounts WHERE id = 7;", false);
    worker.push_turn(Mode::Read, "Repeat same read.", "  SELECT * FROM accounts WHERE id = 7; ", false);

    let mut machine = EpisodeMachine::new("Inspect account 7.", EpisodeConfig::default());
    let err = machine
        .poll_step(&mut env, &mut worker)
        .expect_err("duplicate Read must trigger SessionRunError::RepeatedTurn");
    let run_err = err
        .downcast_ref::<SessionRunError>()
        .expect("downcast SessionRunError");
    assert!(matches!(
        run_err,
        SessionRunError::RepeatedTurn {
            first_turn: 1,
            repeated_turn: 2,
            mode: Mode::Read,
            ..
        }
    ));

    let receipt =
        machine.summarize_current_outcome(&env, &worker, RunCompletionState::Errored, Some(&err));
    assert_eq!(receipt.status, SessionOutcomeStatus::FailedNoChanges);
    // Unexecuted duplicate turn 2 MUST NOT increment `turns_executed`!
    assert_eq!(receipt.turns_executed, 2);
    assert_eq!(receipt.termination_reason, Some(run_err.clone()));
}

#[test]
fn idempotent_write_allows_post_write_verification_read_but_blocks_duplicate_write() {
    let mut env = MockDomainEnv {
        require_steward_ask: false,
        ..MockDomainEnv::default()
    };
    let mut worker = ScriptedWorker::new(BankResolutionPolicy::UnpatchedBaseTrunk);
    let read_sql = "SELECT id, val FROM accounts WHERE id = 7;";
    let write_sql = "UPDATE accounts SET val = 10 WHERE id = 7 /* IDEMPOTENT */;";
    worker.push_turn(Mode::Probe, "Probe tables.", "SHOW TABLES;", false);
    worker.push_turn(Mode::Read, "Initial read.", read_sql, false);
    worker.push_turn(Mode::Write, "Idempotent update.", write_sql, false);
    // Even though `state_version` stayed 1 (`IDEMPOTENT`), post-write verification Read is allowed:
    worker.push_turn(Mode::Read, "Post-write verify read.", read_sql, false);
    // Repeating the exact same Write at unchanged `state_version` is still caught!
    worker.push_turn(Mode::Write, "Accidental duplicate write.", write_sql, false);

    let mut machine = EpisodeMachine::new("Ensure val=10.", EpisodeConfig::default());
    let err = machine
        .poll_step(&mut env, &mut worker)
        .expect_err("duplicate idempotent Write must still fail closed");
    let run_err = err.downcast_ref::<SessionRunError>().expect("SessionRunError");
    assert!(matches!(
        run_err,
        SessionRunError::RepeatedTurn {
            first_turn: 2,
            repeated_turn: 4,
            mode: Mode::Write,
            ..
        }
    ));
}

#[test]
fn double_newline_tid_271_heals_to_198_on_both_mock_and_live_stdio_worker() {
    let mut env = MockDomainEnv {
        require_steward_ask: false,
        ..MockDomainEnv::default()
    };
    let mut worker = ScriptedWorker::new(BankResolutionPolicy::AllRequestedMounted);
    worker.push_turn(Mode::Probe, "Check catalog.", "SHOW TABLES;", true);
    worker.push_turn(
        Mode::Result,
        "Finish cleanly.",
        r#"{"summary":"ok"}"#,
        true,
    );

    let (events, receipt, _) = drive_episode_with_worker(
        &mut env,
        &mut worker,
        "List tables.",
        EpisodeConfig::default(),
        None,
        |_, _| unreachable!(),
        |_| {},
    )
    .expect("271 double-newline healing succeeds");
    assert_eq!(receipt.status, SessionOutcomeStatus::Completed);
    assert_eq!(events.len(), 2);

    // Assert `ConsumeToken` NEVER received `tid = 271` — only healed `tid = 198` (`\n`)!
    let consumed_271 = worker.ops.iter().any(|op| {
        matches!(
            op,
            RecordedOp::ConsumeToken { token_id, .. } if *token_id == TOKEN_DOUBLE_NEWLINE
        )
    });
    assert!(!consumed_271, "worker must consume healed tid=198, never raw tid=271");
    let consumed_198_plan = worker.ops.iter().any(|op| {
        matches!(
            op,
            RecordedOp::ConsumeToken {
                bank: CartridgeBank::ModePlan(Mode::Probe),
                token_id: TOKEN_NEWLINE,
                ..
            }
        )
    });
    assert!(consumed_198_plan, "ModePlan(Probe) must consume healed tid=198");

    // Also verify over a real OS-pipe subprocess via `StdioQwenWorkerClient::spawn_shell`!
    let py_script = r#"python3 -u -c '
import json, sys
samples = [
    (5140, " PRO"), (11261, "BE"), (60, "]"),
    (3001, " Inspect tables."), (271, "\n\n"),
    (4001, "SHOW TABLES;"), (198, "\n"), (5001, "</sql>"),
    (27604, " RESULT"), (60, "]"),
    (3002, " Done."), (271, "\n\n"),
    (4002, "{\"summary\":\"ok\"}"), (198, "\n"), (5002, "</to_user>"),
]
consumed = []
for raw in sys.stdin:
    req = json.loads(raw)
    op = req["op"]
    if op == "reset_session":
        print(json.dumps({"status": "prefilled", "token_ids": []}))
    elif op == "prefill":
        assert isinstance(req["reset_kv"], bool)
        print(json.dumps({"status": "prefilled", "token_ids": [1, 2]}))
    elif op == "sample_token":
        tid, piece = samples.pop(0)
        print(json.dumps({"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": [tid]}))
    elif op == "consume_token":
        assert req["token_id"] != 271, "received unhealed 271!"
        consumed.append(req["token_id"])
        print(json.dumps({"status": "consumed_token", "token_ids": [req["token_id"]]}))
'"#;
    let mut stdio_worker = StdioQwenWorkerClient::spawn_shell(py_script).expect("spawn python mock");
    let mut env2 = MockDomainEnv {
        require_steward_ask: false,
        ..MockDomainEnv::default()
    };
    let (_, receipt2, _) = drive_episode_with_worker(
        &mut env2,
        &mut stdio_worker,
        "List tables.",
        EpisodeConfig::default(),
        None,
        |_, _| unreachable!(),
        |_| {},
    )
    .expect("live stdio pipe episode with 271->198 healing");
    assert_eq!(receipt2.status, SessionOutcomeStatus::Completed);
}

#[test]
fn calibration_harvester_runs_closing_bracket_60_under_orient_and_detaches_close_tag_to_base() {
    let mut worker = ScriptedWorker::new(BankResolutionPolicy::AllRequestedMounted);
    // Queue on-policy Plan tokens (ending with healed `tid = 271` `"\n\n"`!).
    worker
        .samples
        .push_back((3101, " Query row 7 safely.".to_string(), vec![3101, 3102]));
    worker.samples.push_back((
        TOKEN_DOUBLE_NEWLINE,
        "\n\n".to_string(),
        vec![TOKEN_DOUBLE_NEWLINE, TOKEN_NEWLINE],
    ));

    let prefix = format_lotl_user_prompt_envelope("Read row 7 from accounts.");
    let capture_spec = CaptureRequest::pre_mlp_and_residual([10, 22]);
    let body_tokens = vec![
        (7001, "{\"summary\":\"".to_string()),
        (7002, "row_7_ok".to_string()),
        (7003, "\"}".to_string()),
    ];
    let close_tokens = vec![
        (TOKEN_NEWLINE, "\n".to_string()),
        (8001, "</to_user>".to_string()),
    ];

    let captured = drive_teacher_forced_or_on_policy_capture_turn(
        &mut worker,
        0,
        &prefix,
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
    assert!(captured.router_decision_layers.contains_key(&LayerIndex(22)));
    assert!(captured.router_decision_layers[&LayerIndex(22)]
        .residual
        .is_some());

    // Assert closing `]` (`tid = 60`) was consumed under `CartridgeBank::OrientTrunk`!
    assert_eq!(
        captured.router_background.last().map(|s| s.token_id),
        Some(TOKEN_CLOSE_BRACKET)
    );
    let bracket_under_orient = worker.ops.iter().any(|op| {
        matches!(
            op,
            RecordedOp::ConsumeToken {
                bank: CartridgeBank::OrientTrunk,
                pen: PenOwner::RouterPen,
                token_id: TOKEN_CLOSE_BRACKET,
                ..
            }
        )
    });
    assert!(
        bracket_under_orient,
        "closing `]` (tid=60) MUST be consumed under CartridgeBank::OrientTrunk"
    );

    // Assert closing `</to_user>` (`tid = 8001`) detached to `CartridgeBank::Base`!
    let close_detached_to_base = worker.ops.iter().any(|op| {
        matches!(
            op,
            RecordedOp::ConsumeToken {
                bank: CartridgeBank::Base,
                token_id: 8001,
                ..
            }
        )
    });
    assert!(
        close_detached_to_base,
        "closing route tag token MUST detach to CartridgeBank::Base on consumption"
    );

    // Verify JSON payload structural boundary classification (`opener`, `field`, `value` overrides `field` at idx 1, `close_0`, `close_1`).
    let boundary_tags: Vec<String> = captured
        .payload_rows
        .iter()
        .map(|r| r.boundary.to_string())
        .collect();
    assert_eq!(boundary_tags, vec!["opener", "value", "close_0", "close_1"]);

    // Also test `ForcedPayloadSpec::WireText` (two separate `LiteralSet` spans so `;` and `\n` never merge).
    let mut worker_wire = ScriptedWorker::new(BankResolutionPolicy::AllRequestedMounted);
    let wire_cap = EpisodeMachine::<common::MockObs>::capture_calibration_turn(
        &mut worker_wire,
        0,
        &prefix,
        Mode::Probe,
        CalibrationPlanMode::TeacherForced {
            plan_line: "Inspect tables.".to_string(),
            plan_tokens: vec![(3201, " Inspect tables.".to_string()), (TOKEN_NEWLINE, "\n".to_string())],
        },
        ForcedPayloadSpec::WireText {
            payload_body: "SHOW TABLES;".to_string(),
        },
        &CaptureRequest::pre_mlp([22]),
    )
    .expect("WireText calibration capture");
    assert_eq!(
        wire_cap.full_turn_wire,
        format!(
            "{prefix}<|im_start|>assistant\n<think>\n[MODE: PROBE]\nPlan: Inspect tables.\n</think>\n<sql>\nSHOW TABLES;\n</sql><|im_end|>\n"
        )
    );
}

#[test]
fn four_span_replay_matches_live_relay_turn_and_fast_forward_alternates_chatml_roles() {
    let mounted = BTreeSet::from([
        CartridgeBank::OrientTrunk,
        CartridgeBank::ModePayload(Mode::Read),
    ]);
    let policy = BankResolutionPolicy::ManifestMounted(mounted);
    let mut env = MockDomainEnv {
        require_steward_ask: false,
        ..MockDomainEnv::default()
    };
    let mut worker = ScriptedWorker::new(policy.clone());
    worker.push_turn(Mode::Probe, "Check catalog.", "SHOW TABLES;", false);
    worker.push_turn(Mode::Read, "Read row 7.", "SELECT id FROM accounts;", false);
    worker.push_turn(Mode::Result, "Summarize.", r#"{"summary":"done"}"#, false);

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

    let replay_spans = emit_replay_spans_for_episode(
        0,
        "Inspect accounts.",
        KvPrefillDisposition::ResetSessionKv,
        &events,
        &policy,
    )
    .expect("emit replay spans");

    // User(1) + Probe(4 + 1 obs) + Read(4 + 1 obs) + Result(4, no obs) = 15 spans!
    assert_eq!(replay_spans.len(), 15);
    let live_concat: String = live_spans.iter().map(|s| s.text.as_str()).collect();
    let replay_concat: String = replay_spans.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(live_concat, replay_concat, "4-span replay wire must match live turn byte-for-byte");

    // Verify `ModePlan(Read)` resolves to `Base` when absent from manifest while `ModePayload(Read)` resolves to itself:
    let read_spans = emit_replay_spans_for_turn(1, Mode::Read, "Read row 7.", "SELECT id FROM accounts;", &policy);
    assert_eq!(read_spans[0].requested_bank, CartridgeBank::OrientTrunk);
    assert_eq!(read_spans[0].resolved_bank, CartridgeBank::OrientTrunk);
    assert_eq!(read_spans[1].requested_bank, CartridgeBank::ModePlan(Mode::Read));
    assert_eq!(read_spans[1].resolved_bank, CartridgeBank::Base);
    assert_eq!(read_spans[2].requested_bank, CartridgeBank::ModePayload(Mode::Read));
    assert_eq!(read_spans[2].resolved_bank, CartridgeBank::ModePayload(Mode::Read));
    assert_eq!(read_spans[3].requested_bank, CartridgeBank::Base);
    assert_eq!(read_spans[3].resolved_bank, CartridgeBank::Base);

    // Replay into a fresh worker and verify exact bank mounts:
    let mut child_worker = ScriptedWorker::new(policy.clone());
    replay_wire_spans_into_worker(
        &mut child_worker,
        &replay_spans,
        KvPrefillDisposition::ResetSessionKv,
    )
    .expect("replay into worker");
    assert_eq!(child_worker.ops.len(), 15);

    // Fast-forward step helper emits valid alternating ChatML roles:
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
    portia_runtime::validate_alternating_chatml_roles(&ff_wire)
        .expect("fast-forward wire alternates user/assistant cleanly");
    let _ = emit_replay_spans_for_completed_turn;
}

#[test]
fn stdio_worker_enforces_8_mib_line_cap_timeout_stderr_tail_and_wire_helpers() {
    assert_eq!(MAX_WORKER_LINE_BYTES, 8 * 1024 * 1024);

    // 1. Oversized (> 8 MiB) stdout line is rejected deterministically without unbounded allocation:
    let oversize_cmd =
        "python3 -u -c 'import sys; sys.stdin.readline(); sys.stdout.write(\"x\" * (8 * 1024 * 1024 + 64) + \"\\n\"); sys.stdout.flush()'";
    let mut over_worker = StdioQwenWorkerClient::spawn_shell(oversize_cmd).expect("spawn oversize");
    let over_err = over_worker
        .reset_session()
        .expect_err("line > 8 MiB must fail closed");
    assert!(
        format!("{over_err:#}").contains("MAX_WORKER_LINE_BYTES"),
        "unexpected error: {over_err:#}"
    );

    // 2. Stderr tail drain surfaces crash diagnostics when stdout closes:
    let crash_cmd =
        "python3 -u -c 'import sys; sys.stdin.readline(); sys.stderr.write(\"FATAL_CUDA_OOM_TEST\\n\"); sys.stderr.flush(); sys.exit(1)'";
    let mut crash_worker = StdioQwenWorkerClient::spawn_shell(crash_cmd).expect("spawn crash");
    let crash_err = crash_worker.reset_session().expect_err("crash must surface");
    assert!(format!("{crash_err:#}").contains("FATAL_CUDA_OOM_TEST"));

    // 3. Per-RPC timeout kills hung worker cleanly:
    let hang_cmd = "python3 -u -c 'import time, sys; sys.stdin.readline(); time.sleep(10)'";
    let mut hang_worker = StdioQwenWorkerClient::spawn_shell(hang_cmd).expect("spawn hang");
    hang_worker.set_rpc_timeout(Duration::from_millis(80));
    let hang_err = hang_worker.reset_session().expect_err("hang must time out");
    assert!(format!("{hang_err:#}").contains("timed out"));

    // 4. Wire helpers (`allocate_unique_json_column_keys`, `truncate_wire_cell_value`, `CaptureBoundary` serde, `partition_user_prompt_prefill_spans`):
    assert_eq!(
        allocate_unique_json_column_keys(&["x".into(), "x#3".into(), "x".into()]),
        vec!["x", "x#3", "x#4"]
    );
    let long_str = serde_json::Value::String("é".repeat(600));
    let trunc = truncate_wire_cell_value(&long_str);
    assert!(trunc.as_str().expect("str").contains("total 600 chars"));

    for b in [
        CaptureBoundary::RouterDecision,
        CaptureBoundary::RouterBackground,
        CaptureBoundary::Opener,
        CaptureBoundary::Field,
        CaptureBoundary::Value,
        CaptureBoundary::Background,
        CaptureBoundary::CloseTag { subtoken_index: 0 },
        CaptureBoundary::CloseTag { subtoken_index: 3 },
    ] {
        let json = serde_json::to_string(&b).expect("serialize boundary");
        let back: CaptureBoundary = serde_json::from_str(&json).expect("deserialize boundary");
        assert_eq!(back, b);
    }

    let unpatched_parts = partition_user_prompt_prefill_spans(
        "<schema>t(a)</schema>\nhi",
        KvPrefillDisposition::ResetSessionKv,
        &BankResolutionPolicy::UnpatchedBaseTrunk,
    );
    assert_eq!(unpatched_parts.len(), 1, "UnpatchedBaseTrunk issues 1 single prefill span");
}
