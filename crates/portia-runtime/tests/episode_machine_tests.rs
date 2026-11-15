//! Unit tests for `EpisodeMachine` covering:
//! (a) out-of-context `Mode::Write` confirmation (`WriteSqlConfirm`: `Approve`, `Veto`, `Revise`,
//!     empty-reply rejection, and SQL execution error after `Approve` without bailing!),
//! (b) `TurnCycleDetector` & duplicate-turn unexecuted error accounting,
//! (c) double-newline `tid = 271 -> 198` BPE healing across mock and live OS-pipe `StdioQwenWorkerClient`.

mod common;

use common::{MockDomainEnv, RecordedOp, ScriptedWorker};
use portia_core::bpe::{TOKEN_DOUBLE_NEWLINE, TOKEN_NEWLINE};
use portia_core::relay::{verify_single_pen_schedule, BankResolutionPolicy};
use portia_core::{CartridgeBank, Mode, PrefillSegmentKind, WriteConfirmState};
use portia_runtime::{
    drive_episode_with_worker, AskChitchatPolicy, AskWidgetKind, CaptureRequest, EpisodeConfig,
    EpisodeMachine, EpisodeSpanKind, EpisodeYield, RunCompletionState, SessionOutcomeStatus,
    SessionResetPolicy, SessionRunError, StdioQwenWorkerClient,
};
use std::path::Path;

#[test]
fn all_portia_runtime_files_stay_strictly_at_or_below_350_loc() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut checked = 0usize;
    let mut stack = vec![manifest_dir.join("src"), manifest_dir.join("tests")];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).expect("read dir") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
                let loc = std::fs::read_to_string(&path).expect("read rs").lines().count();
                assert!(
                    loc <= 350,
                    "File {} is {} LOC, exceeding the strict <= 350 LOC budget!",
                    path.display(),
                    loc
                );
                checked += 1;
            }
        }
    }
    assert!(checked >= 12, "expected at least 12 rs files, found {checked}");
}

#[test]
fn out_of_context_write_confirm_supports_revise_fk_error_on_approve_and_veto_seal() {
    let mut env = MockDomainEnv::default();
    let mut worker = ScriptedWorker::new(BankResolutionPolicy::AllRequestedMounted);

    let select_sql = "SELECT id, balance FROM accounts WHERE id = 7;";
    worker.push_turn(Mode::Probe, "Inspect schema tables.", "SHOW TABLES;", false);
    worker.push_turn(Mode::Read, "Read target row 7.", select_sql, false);
    worker.push_turn(
        Mode::Write,
        "First draft update.",
        "UPDATE accounts SET balance = 800 WHERE id = 7;",
        false,
    );
    worker.push_turn(
        Mode::Write,
        "Attempt write hitting FK constraint.",
        "UPDATE accounts SET balance = 900 /* FK_ERROR */ WHERE id = 7;",
        false,
    );
    worker.push_turn(
        Mode::Write,
        "Apply revised clean update.",
        "UPDATE accounts SET balance = 900 WHERE id = 7;",
        false,
    );
    worker.push_turn(Mode::Read, "Verify updated row 7.", select_sql, false);
    worker.push_turn(
        Mode::Result,
        "Report verified balance.",
        r#"{"summary":"Updated account 7 balance to 900."}"#,
        false,
    );

    let cfg = EpisodeConfig {
        max_turns: 10,
        max_tokens_per_turn: 128,
        base_ui_turn_index: 0,
        reset_policy: SessionResetPolicy::ResetModelAndEnvSession,
        ask_chitchat_policy: AskChitchatPolicy::AlwaysSuspendAsk,
        capture: CaptureRequest::pre_mlp([22]),
    };
    let mut machine = EpisodeMachine::new("<schema>accounts(id)</schema>\nUpdate account 7 to 900.", cfg);

    // 1. Poll runs Probe -> Read -> suspends at out-of-context WriteSqlConfirm!
    let yield_1 = machine.poll_step(&mut env, &mut worker).expect("poll to Write 1");
    let EpisodeYield::AwaitingAsk {
        turn_index,
        widget,
        completed_turn,
        spans_so_far,
        ..
    } = yield_1
    else {
        panic!("expected EpisodeYield::AwaitingAsk");
    };
    assert_eq!(turn_index, 2);
    assert_eq!(
        widget,
        AskWidgetKind::WriteSqlConfirm {
            sql: "UPDATE accounts SET balance = 800 WHERE id = 7;".to_string()
        }
    );
    verify_single_pen_schedule(&completed_turn.spans).expect("single-pen schedule valid");
    assert!(spans_so_far.iter().any(|s| matches!(
        s.kind,
        EpisodeSpanKind::UserPromptSegment {
            segment: PrefillSegmentKind::Schema,
            ..
        }
    )));

    // Empty operator reply returns Err while preserving `SuspendedAsk` + warm KV!
    assert!(machine.resume_ask_reply(&mut env, &mut worker, "   ").is_err());
    assert!(machine.is_awaiting_ask());

    // `Revise(note)` executes 0 SQL statements, keeps `Ready`, and prefills `REJECTED_WITH_FEEDBACK`!
    let rev_obs = machine
        .resume_ask_reply(&mut env, &mut worker, "REVISE: set balance to 900")
        .expect("revise reply");
    assert!(rev_obs.ok && rev_obs.rows_affected == 0);
    assert!(rev_obs.body_json.contains("REJECTED_WITH_FEEDBACK"));
    assert_eq!(env.write_confirm, WriteConfirmState::Ready);

    // 2. Next Write hits `FK_ERROR` after `Approve` — `resume_ask_reply` MUST NOT bail,
    //    it prefills the SQL error `<tool_response>` and advances cleanly!
    let _ = machine.poll_step(&mut env, &mut worker).expect("poll to Write 2");
    let fk_obs = machine
        .resume_ask_reply(&mut env, &mut worker, "APPROVE")
        .expect("SQL domain error on Approve must prefill observation without bailing");
    assert!(!fk_obs.ok);
    assert!(fk_obs.body_json.contains("FOREIGN KEY constraint failed"));
    assert!(!machine.is_awaiting_ask());

    // 3. Third Write succeeds on `Approve` -> Verify Read -> Result!
    let _ = machine.poll_step(&mut env, &mut worker).expect("poll to Write 3");
    let ok_obs = machine.resume_ask_reply(&mut env, &mut worker, "Y").expect("approve");
    assert!(ok_obs.ok && ok_obs.rows_affected == 1);
    let EpisodeYield::Finished { receipt } = machine.poll_step(&mut env, &mut worker).expect("finish") else {
        panic!("expected Finished");
    };
    assert_eq!(receipt.status, SessionOutcomeStatus::Completed);
    assert_eq!(receipt.writes_committed, 1);

    // 4. Verify `Veto` latches `OperatorVetoed` and seals `Write` / `Result` / `Ask`!
    let mut veto_env = MockDomainEnv::default();
    let mut veto_worker = ScriptedWorker::new(BankResolutionPolicy::UnpatchedBaseTrunk);
    veto_worker.push_turn(Mode::Probe, "Probe catalog.", "SHOW TABLES;", false);
    veto_worker.push_turn(Mode::Write, "Try write.", "DELETE FROM accounts WHERE id = 7;", false);
    veto_worker.push_turn(Mode::Abstain, "Respect operator veto.", r#"{"reason":"vetoed"}"#, false);
    let (_, veto_rcpt, _) = drive_episode_with_worker(
        &mut veto_env,
        &mut veto_worker,
        "Delete row 7.",
        EpisodeConfig::default(),
        None,
        |_, _| Ok("VETO".to_string()),
        |_| {},
    )
    .expect("veto episode");
    assert_eq!(veto_env.write_confirm, WriteConfirmState::OperatorVetoed);
    assert_eq!(veto_rcpt.status, SessionOutcomeStatus::Abstained);
}

#[test]
fn turn_cycle_detector_and_post_write_verification_reads_enforce_epochs() {
    let mut env = MockDomainEnv {
        yolo: true,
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
    let run_err = err.downcast_ref::<SessionRunError>().expect("SessionRunError");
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
    assert_eq!(receipt.turns_executed, 2);

    // Idempotent write disarms verification Read while keeping duplicate Write armed:
    let mut env2 = MockDomainEnv { yolo: true, ..MockDomainEnv::default() };
    let mut worker2 = ScriptedWorker::new(BankResolutionPolicy::UnpatchedBaseTrunk);
    let read_sql = "SELECT id, val FROM accounts WHERE id = 7;";
    let write_sql = "UPDATE accounts SET val = 10 WHERE id = 7 /* IDEMPOTENT */;";
    worker2.push_turn(Mode::Probe, "Probe tables.", "SHOW TABLES;", false);
    worker2.push_turn(Mode::Read, "Initial read.", read_sql, false);
    worker2.push_turn(Mode::Write, "Idempotent update.", write_sql, false);
    worker2.push_turn(Mode::Read, "Post-write verify read.", read_sql, false);
    worker2.push_turn(Mode::Write, "Accidental duplicate write.", write_sql, false);

    let mut machine2 = EpisodeMachine::new("Ensure val=10.", EpisodeConfig::default());
    let err2 = machine2
        .poll_step(&mut env2, &mut worker2)
        .expect_err("duplicate idempotent Write must still fail closed");
    assert!(matches!(
        err2.downcast_ref::<SessionRunError>(),
        Some(SessionRunError::RepeatedTurn {
            first_turn: 2,
            repeated_turn: 4,
            mode: Mode::Write,
            ..
        })
    ));
}

#[test]
fn double_newline_tid_271_heals_to_198_on_both_mock_and_live_stdio_worker() {
    let mut env = MockDomainEnv { yolo: true, ..MockDomainEnv::default() };
    let mut worker = ScriptedWorker::new(BankResolutionPolicy::AllRequestedMounted);
    worker.push_turn(Mode::Probe, "Check catalog.", "SHOW TABLES;", true);
    worker.push_turn(Mode::Result, "Finish cleanly.", r#"{"summary":"ok"}"#, true);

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
    assert!(!worker.ops.iter().any(|op| {
        matches!(op, RecordedOp::ConsumeToken { token_id, .. } if *token_id == TOKEN_DOUBLE_NEWLINE)
    }));
    assert!(worker.ops.iter().any(|op| {
        matches!(
            op,
            RecordedOp::ConsumeToken {
                bank: CartridgeBank::ModePlan(Mode::Probe),
                token_id: TOKEN_NEWLINE,
                ..
            }
        )
    }));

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
for raw in sys.stdin:
    req = json.loads(raw)
    op = req["op"]
    if op == "reset_session":
        print(json.dumps({"status": "prefilled", "token_ids": []}))
    elif op == "prefill":
        print(json.dumps({"status": "prefilled", "token_ids": [1, 2]}))
    elif op == "sample_token":
        tid, piece = samples.pop(0)
        print(json.dumps({"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": [tid]}))
    elif op == "consume_token":
        assert req["token_id"] != 271, "received unhealed 271!"
        print(json.dumps({"status": "consumed_token", "token_ids": [req["token_id"]]}))
'"#;
    let mut stdio_worker = StdioQwenWorkerClient::spawn_shell(py_script).expect("spawn python mock");
    let mut env2 = MockDomainEnv { yolo: true, ..MockDomainEnv::default() };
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
