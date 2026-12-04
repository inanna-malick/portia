use super::{make_test_session_event, spawn_test_stdio_worker_for_turns};
use crate::*;
use portia_core::Mode;

#[test]
fn stdio_qwen_worker_bridge_executes_full_6_step_session_over_real_os_pipes() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL, locked INT NOT NULL);
             INSERT INTO wallets VALUES (101, 'Inanna', 500, 1);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();

    let mut worker = spawn_test_stdio_worker_for_turns(&[
        (
            Mode::Probe,
            "Inspect wallets table schema via PRAGMA.",
            "DESCRIBE wallets;",
        ),
        (
            Mode::Read,
            "Read Inanna wallet row before mutating.",
            "SELECT wallet_id, holder, credits, locked FROM wallets WHERE holder = 'Inanna'",
        ),
        (
            Mode::Write,
            "Draft +25 credit update on wallet 101.",
            "UPDATE wallets SET credits = credits + 25 WHERE wallet_id = 101",
        ),
        (
            Mode::Write,
            "Apply revised +50 credit update on wallet 101.",
            "UPDATE wallets SET credits = credits + 50 WHERE wallet_id = 101",
        ),
        (
            Mode::Read,
            "Verify updated wallet 101 balance after write.",
            "SELECT wallet_id, holder, credits, locked FROM wallets WHERE wallet_id = 101",
        ),
        (
            Mode::Result,
            "Report verified post-write balance.",
            r#"{"rows":[{"wallet_id":101,"credits":550}],"summary":"Balance verified."}"#,
        ),
    ]);
    let wire_prompt =
        build_initial_prompt(&driver, "Add 50 credits to Inanna's wallet.").unwrap();
    assert_eq!(wire_prompt.matches("<|im_start|>system\n").count(), 1);
    assert!(!wire_prompt.contains("[Table "));
    assert_eq!(
        wire_prompt,
        format!(
            "{}<|im_start|>user\nAdd 50 credits to Inanna's wallet.<|im_end|>\n",
            driver.session_socket().system_envelope()
        )
    );

    let mut confirm_calls = 0usize;
    let events = run_live_worker_session(
        &mut driver,
        &mut worker,
        "Add 50 credits to Inanna's wallet.",
        10,
        |sql| {
            confirm_calls += 1;
            assert!(sql.contains("101"));
            if confirm_calls == 1 {
                Ok(portia_core::SessionInterruptReply::ReviseWrite { operator_note: "add 50 credits instead of 25".into() })
            } else {
                Ok(portia_core::SessionInterruptReply::ApproveWrite)
            }
        },
    )
    .unwrap();

    assert_eq!(events.len(), 6);
    assert_eq!(events[0].mode, Mode::Probe);
    assert_eq!(events[1].mode, Mode::Read);
    assert_eq!(events[2].mode, Mode::Write);
    assert_eq!(events[2].observation.rows_affected, 0);
    assert_eq!(
        events[2].observation.ask_reply,
        Some(AskUserReply::WriteRevised {
            operator_note: "add 50 credits instead of 25".to_string()
        })
    );
    assert_eq!(events[3].mode, Mode::Write);
    assert!(events[3].observation.ok);
    assert_eq!(events[3].observation.rows_affected, 1);
    assert_eq!(events[4].mode, Mode::Read);
    assert_eq!(events[4].observation.rows[0][2], 550);
    assert_eq!(events[5].mode, Mode::Result);
    match &events[5].action {
        portia_core::relay::TypedTurnAction::SubmitResult { payload, .. } => {
            assert_eq!(serde_json::json!(payload.rows[0])["credits"], 550);
        }
        other => panic!("expected SubmitResult, got {other:?}"),
    }
}

#[test]
fn generate_turn_mounts_span_cartridge_lark_grammar_once_per_trunk_phase_in_payload_body() {
    let driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE bgp_incidents (
                incident_id TEXT PRIMARY KEY,
                pop_code TEXT NOT NULL,
                lifecycle_state TEXT NOT NULL,
                drop_rate_bps INT NOT NULL
             );
             INSERT INTO bgp_incidents VALUES ('inc-01', 'NRT-TOKYO-04', 'ACTIVE', 450);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    let schemas = driver.inspect_grammar_trie_schemas().unwrap();

    let captured_reqs = tempfile::NamedTempFile::new().unwrap();
    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r#"import json, sys
log_path = sys.argv[1]
tokens = [
    (4310, " Read"),
    (60, "]"),
    (1001, " Inspect active row.\n"),
    (2001, "SELECT * FROM "),
    (2002, "bgp_incidents"),
    (2003, " WHERE "),
    (2004, "lifecycle_state"),
    (2005, " = "),
    (2006, "'ACTIVE'"),
    (2007, ";\n</sql>"),
    (4310, " Read"),
    (60, "]"),
    (1001, " Fallback trie turn.\n"),
    (2001, "SELECT * FROM "),
    (2002, "bgp_incidents"),
    (2007, ";\n</sql>")
]
idx = 0
with open(log_path, "w", encoding="utf-8") as log_f:
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        log_f.write(json.dumps(req) + "\n")
        log_f.flush()
        op = req.get("op")
        if op in ("reset_session", "prefill"):
            resp = {"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [1, 2]}
        elif op == "generate_raw_tokens":
            resp = {"status": "unknown_op", "op": "generate_raw_tokens"}
        elif op == "clone_kv_slot":
            resp = {"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}
        elif op == "drop_kv_slot":
            resp = {"status": "kv_slot_dropped", "kv_slot": req["kv_slot"], "existed": True}
        elif op == "sample_token" and req.get("phase") == "ThinkingBody":
            resp = {"status": "sampled_token", "token_id": 248069, "token_piece": "</think>"}
        elif op == "sample_token":
            tid, piece = tokens[idx]
            idx += 1
            resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece}
        elif op == "consume_token":
            resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
        else:
            resp = {"status": "unknown_op", "op": str(op)}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
"#;
    std::fs::write(mock_worker.path(), mock_py_code).unwrap();
    let cmd = format!(
        "python3 {:?} {:?}",
        mock_worker.path(),
        captured_reqs.path()
    );
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).unwrap();

    let discovery = portia_sql::CatalogDiscovery::Discovered { probed: &schemas };
    let grammar = portia_sql::EpistemicSqlGrammarCartridge {
        dialect: portia_sql::SqlDialectKind::Sqlite,
        has_unsurfaced_tables: false,
        surfaced_table_names: &["bgp_incidents".to_string()],
        catalog: discovery,
        phase: portia_sql::EpistemicPhaseState { discovery: portia_sql::DiscoveryPhase::Probing, ..Default::default() },
        mutability: portia_sql::SessionMutability::ReadWrite,
        executed_epoch_reads: &[],
        pending_write_targets: &[],
        rejected_epoch_writes: &[],
    };
    let completed = worker
        .generate_turn_streaming_with_grammar(portia_runtime::TurnDecodePolicy::with_equal_limits(32), &grammar, |_| {})
        .unwrap();
    assert_eq!(completed.mode, Mode::Read);
    assert_eq!(
        completed.payload,
        "SELECT * FROM bgp_incidents WHERE lifecycle_state = 'ACTIVE';"
    );

    let raw_log = std::fs::read_to_string(captured_reqs.path()).unwrap();
    let logged_reqs: Vec<serde_json::Value> = raw_log
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    for req in &logged_reqs {
        assert!(req.get("table_name").is_none());
        assert!(req.get("columns").is_none());
        assert!(req.get("tables").is_none());
    }

    let payload_step_reqs: Vec<&serde_json::Value> = logged_reqs
        .iter()
        .filter(|r| r["op"] == "sample_token" && r["phase"] == "PayloadBody")
        .collect();
    assert_eq!(payload_step_reqs.len(), 7);
    assert_eq!(payload_step_reqs[0]["grammar_spec"]["kind"], "lark_grammar");
    let lark_str = payload_step_reqs[0]["grammar_spec"]["spec"]
        .as_str()
        .expect("expected LarkGrammar spec string on PayloadBody step 0");
    assert!(lark_str.contains("bgp_incidents"));
    assert!(lark_str.contains("lifecycle_state"));
    for (step_idx, req) in payload_step_reqs.iter().enumerate().take(7) {
        if step_idx > 0 {
            assert!(req["grammar_spec"].is_null());
        }
    }
}

#[test]
fn summarize_session_outcome_classifies_all_five_outcome_states_and_extracts_final_answer() {
    use portia_core::relay::TypedTurnAction;

    // 1. Completed: terminal Result with 1 committed write:
    let completed_events = vec![
        make_test_session_event(
            Mode::Read,
            "SELECT * FROM wallets WHERE wallet_id = 101;",
            TypedTurnAction::ReadQuery {
                sql: "SELECT * FROM wallets WHERE wallet_id = 101;".to_string(),
            },
            true,
            1,
        ),
        make_test_session_event(
            Mode::Write,
            "UPDATE wallets SET credits = 550 WHERE wallet_id = 101;",
            TypedTurnAction::WriteMutation {
                sql: "UPDATE wallets SET credits = 550 WHERE wallet_id = 101;".to_string(),
            },
            true,
            1,
        ),
        make_test_session_event(
            Mode::Result,
            r#"{"rows":[{"wallet_id":101,"credits":550}],"summary":"Balance verified."}"#,
            TypedTurnAction::SubmitResult {
                payload: serde_json::from_value(serde_json::json!({"rows":[{"wallet_id":101,"credits":550}],"summary":"Balance verified."})).unwrap(),
                row_source: portia_core::ResultRowSource::ExplicitRows,
            },
            true,
            0,
        ),
    ];
    let r_completed = summarize_session_outcome(&completed_events, false, 0, 1);
    assert_eq!(r_completed.status, SessionOutcomeStatus::Completed);
    assert_eq!(r_completed.status.as_str(), "completed");
    assert_eq!(r_completed.turns_executed, 3);
    assert_eq!(r_completed.writes_attempted, 1);
    assert_eq!(r_completed.writes_committed, 1);
    assert_eq!(
        r_completed.final_answer,
        Some(serde_json::json!({"rows":[{"wallet_id":101,"credits":550}],"summary":"Balance verified."}))
    );

    // 2. Abstained: terminal Abstain with 1 blocked write attempt (0 committed):
    let abstained_events = vec![
        make_test_session_event(
            Mode::Write,
            "UPDATE wallets SET credits = 999 WHERE wallet_id = 101;",
            TypedTurnAction::WriteMutation {
                sql: "UPDATE wallets SET credits = 999 WHERE wallet_id = 101;".to_string(),
            },
            false,
            0,
        ),
        make_test_session_event(
            Mode::Abstain,
            "{\"reason\":\"read_only_mode\"}",
            TypedTurnAction::AbstainTask {
                abstain_json: serde_json::json!({ "reason": "read_only_mode" }),
            },
            true,
            0,
        ),
    ];
    let r_abstained = summarize_session_outcome(&abstained_events, false, 0, 0);
    assert_eq!(r_abstained.status, SessionOutcomeStatus::Abstained);
    assert_eq!(r_abstained.status.as_str(), "abstained");
    assert_eq!(r_abstained.turns_executed, 2);
    assert_eq!(r_abstained.writes_attempted, 1);
    assert_eq!(r_abstained.writes_committed, 0);
    assert_eq!(
        r_abstained.final_answer,
        Some(serde_json::json!({"reason": "read_only_mode"}))
    );

    // 3. IncompleteTurnLimit: exhausted turns without terminal mode and without DB mutations:
    let incomplete_events = vec![make_test_session_event(
        Mode::Read,
        "SELECT * FROM wallets;",
        TypedTurnAction::ReadQuery {
            sql: "SELECT * FROM wallets;".to_string(),
        },
        true,
        1,
    )];
    let r_incomplete = summarize_session_outcome(&incomplete_events, false, 0, 0);
    assert_eq!(
        r_incomplete.status,
        SessionOutcomeStatus::IncompleteTurnLimit
    );
    assert_eq!(r_incomplete.status.as_str(), "incomplete_turn_limit");
    assert_eq!(r_incomplete.writes_committed, 0);
    assert_eq!(r_incomplete.final_answer, None);

    // 4. FailedAfterChanges: committed a write, then either exhausted turns or hit an error:
    let partial_write_events = vec![
        make_test_session_event(
            Mode::Read,
            "SELECT * FROM wallets;",
            TypedTurnAction::ReadQuery {
                sql: "SELECT * FROM wallets;".to_string(),
            },
            true,
            1,
        ),
        make_test_session_event(
            Mode::Write,
            "UPDATE wallets SET credits = 600 WHERE wallet_id = 101;",
            TypedTurnAction::WriteMutation {
                sql: "UPDATE wallets SET credits = 600 WHERE wallet_id = 101;".to_string(),
            },
            true,
            1,
        ),
    ];
    let r_failed_after_changes = summarize_session_outcome(&partial_write_events, true, 0, 1);
    assert_eq!(
        r_failed_after_changes.status,
        SessionOutcomeStatus::FailedAfterChanges
    );
    assert_eq!(
        r_failed_after_changes.status.as_str(),
        "failed_after_changes"
    );
    assert_eq!(r_failed_after_changes.writes_attempted, 1);
    assert_eq!(r_failed_after_changes.writes_committed, 1);
    assert_eq!(r_failed_after_changes.final_answer, None);

    // 5. FailedNoChanges: runtime error with 0 DB mutations:
    let r_failed_no_changes = summarize_session_outcome(&incomplete_events, true, 0, 0);
    assert_eq!(
        r_failed_no_changes.status,
        SessionOutcomeStatus::FailedNoChanges
    );
    assert_eq!(r_failed_no_changes.status.as_str(), "failed_no_changes");
    assert_eq!(r_failed_no_changes.writes_committed, 0);
    assert_eq!(r_failed_no_changes.final_answer, None);
}
