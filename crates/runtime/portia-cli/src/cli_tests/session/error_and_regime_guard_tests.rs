use super::spawn_test_stdio_worker_for_turns;
use crate::*;
use portia_core::Mode;

#[test]
fn error_ordering_preserves_committed_write_on_prefill_failure_and_halts_ask_before_write() {
    // 1. Out-of-context `[MODE: Write]` confirmation failure (e.g. stdin EOF) must halt immediately and NEVER commit SQL:
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL);
             INSERT INTO wallets VALUES (101, 'Inanna', 500);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    let mut ask_worker = spawn_test_stdio_worker_for_turns(&[
        (
            Mode::Probe,
            "Probe wallets schema.",
            "DESCRIBE wallets;",
        ),
        (
            Mode::Write,
            "Propose wallet 101 update requiring operator confirmation.",
            "UPDATE wallets SET credits = 999 WHERE wallet_id = 101;",
        ),
    ]);
    let mut ask_events = Vec::new();
    let ask_err = run_headless_worker_session_into(
        &mut driver,
        &mut ask_worker,
        "Update wallet 101.",
        6,
        &mut ask_events,
        |_| anyhow::bail!("stdin EOF on interactive WRITE confirmation"),
    )
    .unwrap_err();
    assert!(ask_err
        .to_string()
        .contains("stdin EOF on interactive WRITE confirmation"));
    assert_eq!(ask_events.len(), 2);
    assert_eq!(ask_events[0].mode, Mode::Probe);
    assert_eq!(ask_events[1].mode, Mode::Write);
    assert!(!ask_events[1].observation.ok);
    assert_eq!(driver.db_version(), 0);

    // 2. Live worker session where WRITE commits in SQLite and then worker.prefill_observation fails:
    let mut driver2 = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL);
                 INSERT INTO wallets VALUES (101, 'Inanna', 500);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r#"import json, sys
turns = [
    [
        (74636, " Probe"),
        (60, "]"),
        (1001, " Probe wallets schema.\n"),
        (2001, "DESCRIBE wallets;\n</sql>"),
    ],
    [
        (9357, " Write"),
        (60, "]"),
        (1002, " Update wallet 101.\n"),
        (2002, "UPDATE wallets SET credits = 550 WHERE wallet_id = 101;\n</sql>"),
    ],
]
turn_idx = 0
tok_idx = 0
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "reset_session":
        resp = {"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [1]}
    elif op == "prefill":
        text = req.get("text", "")
        if "UPDATE 1 (APPLIED)" in text:
            resp = {"status": "error", "message": "simulated worker crash during post-write observation prefill"}
        else:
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
    let cmd = format!("python3 {:?}", mock_worker.path());
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).unwrap();
    let mut live_events = Vec::new();
    let db_ver_before = driver2.db_version();
    let live_res = run_headless_worker_session_into(
        &mut driver2,
        &mut worker,
        "Add 50 credits to wallet 101.",
        5,
        &mut live_events,
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    let failure = live_res.unwrap_err();
    assert!(format!("{failure:#}").contains("simulated worker crash during post-write observation prefill"), "{failure:#}");
    assert_eq!(live_events.len(), 2);
    assert_eq!(live_events[1].mode, Mode::Write);
    assert_eq!(live_events[1].observation.rows_affected, 1);
    let receipt = summarize_session_outcome(
        &live_events,
        true,
        db_ver_before,
        driver2.db_version(),
    );
    assert_eq!(receipt.status, SessionOutcomeStatus::FailedAfterChanges);
    assert_eq!(receipt.writes_attempted, 1);
    assert_eq!(receipt.writes_committed, 1);

}
