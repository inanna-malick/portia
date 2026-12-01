use crate::*;
use portia_core::Mode;

#[test]
fn stateful_multi_prompt_turn_sequence_preserves_model_context_until_explicit_reset() {
    let mut kv_has_tool_obs = false;
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL);
             INSERT INTO wallets VALUES (101, 'Inanna', 500);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    let mut tui_state = TwoPaneTuiState::new(
        ":memory:",
        "Qwen/Qwen3.5-0.8B-Base",
        "portia_v3_unified_cartridge_08b.json",
        driver.inspect_schema().unwrap(),
    );

    let captured_reqs = tempfile::NamedTempFile::new().unwrap();
    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r#"import json, sys
log_path = sys.argv[1]
turns = [
    [
        (5140, " PROBE"),
        (60, "]"),
        (1001, "Probe wallets schema.\n"),
        (2001, "DESCRIBE wallets;\n</sql>"),
    ],
    [
        (18104, " READ"),
        (60, "]"),
        (1002, "Read wallet 101.\n"),
        (2002, "SELECT wallet_id, credits FROM wallets WHERE wallet_id = 101;\n</sql>"),
    ],
    [
        (27604, " RESULT"),
        (60, "]"),
        (1003, "Report balance.\n"),
        (2003, "{\"rows\":[{\"wallet_id\":101,\"credits\":500}],\"summary\":\"Verified.\"}\n</result>"),
    ],
    [
        (18104, " READ"),
        (60, "]"),
        (1004, "Read holder on follow-up.\n"),
        (2004, "SELECT holder FROM wallets WHERE wallet_id = 101;\n</sql>"),
    ],
    [
        (27604, " RESULT"),
        (60, "]"),
        (1005, "Answer follow-up from preserved session memory.\n"),
        (2005, "{\"rows\":[{\"holder\":\"Inanna\",\"from_memory\":true}],\"summary\":\"Verified.\"}\n</result>"),
    ],
    [
        (5140, " PROBE"),
        (60, "]"),
        (1006, "Re-probe after explicit session reset.\n"),
        (2006, "DESCRIBE wallets;\n</sql>"),
    ],
    [
        (18104, " READ"),
        (60, "]"),
        (1007, "Read wallets after reset.\n"),
        (2007, "SELECT wallet_id FROM wallets;\n</sql>"),
    ],
    [
        (27604, " RESULT"),
        (60, "]"),
        (1008, "Answer after explicit session reset.\n"),
        (2008, "{\"rows\":[{\"reset\":true}],\"summary\":\"Verified.\"}\n</result>"),
    ],
]
turn_idx = 0
tok_idx = 0
with open(log_path, "w", encoding="utf-8") as log_f:
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        log_f.write(json.dumps(req) + "\n")
        log_f.flush()
        op = req.get("op")
        if op in ("reset_session", "prefill"):
            resp = {"status": "prefilled", "token_ids": [1, 2]}
        elif op == "sample_token":
            tid, piece = turns[turn_idx][tok_idx]
            tok_idx += 1
            if tok_idx >= len(turns[turn_idx]):
                turn_idx += 1
                tok_idx = 0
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

    // Prompt 1 (initial prompt in REPL/TUI: reset_model_session == true):
    let mut events_p1 = Vec::new();
    run_live_worker_turn_sequence_into(
        &mut driver,
        &mut worker,
        "Inspect wallet 101.",
        4,
        true,
        &mut kv_has_tool_obs,
        Some(&mut tui_state),
        &mut events_p1,
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    )
    .unwrap();
    assert_eq!(events_p1.len(), 3);

    // Prompt 2 (follow-up prompt in REPL/TUI: reset_model_session == false):
    let mut events_p2 = Vec::new();
    run_live_worker_turn_sequence_into(
        &mut driver,
        &mut worker,
        "Who was the holder on that wallet?",
        4,
        false,
        &mut kv_has_tool_obs,
        Some(&mut tui_state),
        &mut events_p2,
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    )
    .unwrap();
    assert_eq!(events_p2.len(), 2);
    assert!(tui_state.interactions.len() >= 5);

    // Explicit reset (user types `reset` in REPL/TUI) followed by Prompt 3 (`reset_model_session == true`):
    tui_state.reset_conversation_context();
    assert!(tui_state.interactions.is_empty());
    assert_eq!(tui_state.total_context_tokens, 0);

    let mut events_p3 = Vec::new();
    run_live_worker_turn_sequence_into(
        &mut driver,
        &mut worker,
        "Fresh question after reset.",
        4,
        true,
        &mut kv_has_tool_obs,
        Some(&mut tui_state),
        &mut events_p3,
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    )
    .unwrap();
    assert_eq!(events_p3.len(), 3);
    assert_eq!(events_p3[0].mode, Mode::Probe);
    assert_eq!(events_p3[1].mode, Mode::Read);
    assert_eq!(events_p3[2].mode, Mode::Result);

    let raw_log = std::fs::read_to_string(captured_reqs.path()).unwrap();
    let logged_reqs: Vec<serde_json::Value> = raw_log
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    let reset_indices: Vec<usize> = logged_reqs
        .iter()
        .enumerate()
        .filter(|(_, r)| r["op"] == "reset_session")
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        reset_indices.len(),
        2,
        "expected reset_session on Prompt 1 and Prompt 3 only, got {:?}",
        reset_indices
    );

    for &index in &reset_indices {
        assert_eq!(logged_reqs[index + 1]["text"], driver.session_socket().system_envelope());
    }
    let first_user_prefill = logged_reqs[reset_indices[0] + 2]["text"].as_str().unwrap();
    assert!(!first_user_prefill.contains("[Table \"wallets\""));
    assert!(!first_user_prefill.contains("[Table `wallets`"));
    assert!(first_user_prefill.contains("Inspect wallet 101."));

    let followup_prefill = logged_reqs
        .iter()
        .filter_map(|r| r.get("text").and_then(|t| t.as_str()))
        .find(|t| t.contains("Who was the holder on that wallet?"))
        .expect("missing follow-up prefill");
    assert_eq!(
        followup_prefill,
        "<|im_start|>user\nWho was the holder on that wallet?<|im_end|>\n"
    );
}
