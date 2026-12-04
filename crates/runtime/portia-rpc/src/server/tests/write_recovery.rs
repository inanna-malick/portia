use super::*;

#[test]
fn post_approve_generation_and_reset_failures_preserve_committed_write_in_next_cold_task() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("durable.sqlite");
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE ledger (id INTEGER PRIMARY KEY, balance INTEGER NOT NULL);
             INSERT INTO ledger VALUES (1, 100);",
        )
        .unwrap();

    let resets_log = dir.path().join("resets.log");
    let cleanup_failure = dir.path().join("fail_reset");
    let prefill_log = dir.path().join("prefills.jsonl");
    let worker_py = dir.path().join("fail_after_approve_worker.py");
    std::fs::write(
        &worker_py,
        format!(
            r#"import json, pathlib, sys
def turn(m_tid, m_str, p_tid, plan, y_tid, pay, tag):
    return [(m_tid, f" {{m_str}}", [m_tid]), (60, "]", [60]), (p_tid, f" {{plan}}\n", [p_tid, 198]), (y_tid, pay, [y_tid]), (198, f"\n{{tag}}", [198, 523])]

SCRIPT = [
    turn(74636, "Probe", 100, "Probe ledger.", 200, "DESCRIBE ledger;", "</sql>"),
    turn(4310, "Read", 101, "Read ledger.", 201, "SELECT id, balance FROM ledger WHERE id = 1", "</sql>"),
    turn(9357, "Write", 102, "Credit +50.", 202, "UPDATE ledger SET balance = 150 WHERE id = 1", "</sql>"),
]
t_idx = k_idx = 0
fail_next_sample = False

for line in sys.stdin:
    if not line.strip(): continue
    req = json.loads(line)
    op = req.get("op")
    text = req.get("text", "")
    if op == "runtime_metadata":
        resp = {{"status": "runtime_metadata", "provenance": {{"cartridge_mounted": False, "cartridge_sha256": None}}}}
    elif op == "reset_session":
        pathlib.Path({resets_log:?}).open("a").write("reset_session\n")
        t_idx = k_idx = 0
        fail_next_sample = False
        resp = ({{"status": "error", "message": "synthetic cleanup failure"}}
                if pathlib.Path({cleanup_failure:?}).exists() else {{"status": "prefilled", "token_ids": []}})
    elif op == "begin_task":
        t_idx = k_idx = 0
        fail_next_sample = False
        resp = {{"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else []}}
    elif op == "prefill":
        pathlib.Path({prefill_log:?}).open("a").write(json.dumps([text, req["reset_kv"]]) + "\n")
        if "fail before SQL" in text:
            fail_next_sample = True
        if "<tool_response>\nUPDATE 1 (APPLIED)\n</tool_response>" in text:
            fail_next_sample = True
        resp = {{"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [1, 2]}}
    elif op == "generate_raw_tokens":
        resp = {{"status": "unknown_op", "op": "generate_raw_tokens"}}
    elif op == "clone_kv_slot":
        resp = {{"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}}
    elif op == "sample_token" and req.get("phase") == "ThinkingBody":
        resp = {{"status": "sampled_token", "token_id": 248069, "token_piece": "</think>"}}
    elif op == "sample_token":
        if fail_next_sample:
            resp = {{"status": "error", "message": "synthetic post-approve generation crash"}}
        else:
            tid, piece, tids = SCRIPT[t_idx][k_idx]
            k_idx += 1
            if k_idx >= len(SCRIPT[t_idx]):
                t_idx += 1; k_idx = 0
            resp = {{"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}}
    elif op == "consume_token":
        resp = {{"status": "consumed_token", "token_ids": [int(req["token_id"])]}}
    elif op == "drop_kv_slot":
        resp = {{"status": "kv_slot_dropped", "kv_slot": req.get("kv_slot", "default"), "existed": True}}
    else:
        resp = {{"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else []}}
    print(json.dumps(resp), flush=True)
"#,
        ),
    )
    .unwrap();

    let server = SessionFleetServer::new(RpcServerCliArgs {
        default_model: "0.8b-base".to_string(),
        default_cartridge: Default::default(),
        worker_cmd: Some(format!("python3 -u {}", worker_py.display())),
        model_family: None,
        allow_cartridge_model_mismatch: false,
    });

    let open = server.dispatch_rpc_request(
        json!(1),
        "session.open",
        Some(json!({ "db": db_path.display().to_string(), "cartridge": "none" })),
    );
    assert!(matches!(open.outcome, JsonRpcOutcome::Result(_)));

    let prewrite = server.dispatch_rpc_request(
        json!(10),
        "session.prompt",
        Some(json!({ "session_id": "s-1", "prompt": "fail before SQL" })),
    );
    let JsonRpcOutcome::Error(prewrite) = prewrite.outcome else {
        panic!("expected worker failure")
    };
    let receipt: portia_runtime::SessionSummaryReceipt =
        serde_json::from_value(prewrite.data.expect("no-write failure receipt")).unwrap();
    assert_eq!(
        receipt.status,
        portia_runtime::SessionOutcomeStatus::FailedNoChanges
    );
    assert_eq!(receipt.writes_committed, 0);

    let paused = server.dispatch_rpc_request(
        json!(2),
        "session.prompt",
        Some(json!({ "session_id": "s-1", "prompt": "Credit +50 to id 1." })),
    );
    let JsonRpcOutcome::Result(p_val) = paused.outcome else {
        panic!("expected write breakpoint: {paused:?}");
    };
    assert_eq!(p_val["status"], json!("awaiting_ask_reply"));

    let resets_before = std::fs::read_to_string(&resets_log)
        .unwrap_or_default()
        .lines()
        .count();

    std::fs::write(&cleanup_failure, "").unwrap();
    let failed_resume = server.dispatch_rpc_request(
        json!(3),
        "session.resume",
        Some(json!({ "session_id": "s-1", "decision": "ALLOW" })),
    );
    let JsonRpcOutcome::Error(err) = failed_resume.outcome else {
        panic!("expected post-approve error, got: {failed_resume:?}");
    };
    assert_eq!(err.code, JSONRPC_DOMAIN_ERROR);
    assert!(err.message.contains("synthetic cleanup failure"), "{err:?}");
    assert!(err.message.contains("synthetic post-approve generation crash"), "{err:?}");
    assert!(
        err.message.contains("committed write(s)"),
        "error message must highlight committed write: {}",
        err.message
    );
    let data = err
        .data
        .expect("error.data must preserve committed write receipt");
    let receipt: portia_runtime::SessionSummaryReceipt =
        serde_json::from_value(data.clone()).unwrap();
    assert_eq!(
        receipt.status,
        portia_runtime::SessionOutcomeStatus::FailedAfterChanges
    );
    assert_eq!(receipt.writes_committed, 1);
    assert_eq!(data["db_version_before"], json!(0));
    assert_eq!(data["db_version"], json!(1));
    assert_eq!(data["turns"].as_array().unwrap().len(), 3);

    let resets_after = std::fs::read_to_string(&resets_log)
        .unwrap_or_default()
        .lines()
        .count();
    assert!(
        resets_after > resets_before,
        "post-approve step failure must call worker.reset_session()"
    );

    let entry = server.lookup_entry(&SessionId::new("s-1")).unwrap();
    let socket = {
        let guard = entry.session.lock().unwrap();
        assert!(guard.driver.has_unverified_writes());
        assert_eq!(guard.driver.session_writes_committed(), 1);
        assert_eq!(guard.ledger.total_context_tokens, 0);
        guard.driver.session_socket().system_envelope()
    };

    std::fs::remove_file(cleanup_failure).unwrap();
    std::fs::write(&prefill_log, "").unwrap();
    let descendant = server.dispatch_rpc_request(
        json!(4),
        "session.prompt",
        Some(json!({ "session_id": "s-1", "prompt": "fail before SQL" })),
    );
    let JsonRpcOutcome::Error(error) = descendant.outcome else {
        panic!("expected descendant generation failure");
    };
    let receipt: portia_runtime::SessionSummaryReceipt =
        serde_json::from_value(error.data.expect("descendant failure receipt")).unwrap();
    assert_eq!(receipt.writes_committed, 0);
    let wire = std::fs::read_to_string(prefill_log).unwrap();
    let first: serde_json::Value = serde_json::from_str(wire.lines().next().unwrap()).unwrap();
    assert_eq!(first, json!([socket, true]));
    let guard = entry.session.lock().unwrap();
    assert!(guard.driver.has_unverified_writes());
    assert_eq!(guard.driver.session_writes_committed(), 1);
}

#[test]
fn rpc_cancel_and_reset_preserve_write_verification_seal_and_ignore_external_sqlite_writers() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("orders_rpc.sqlite");
    let mode_mask_log = dir.path().join("mode_masks.jsonl");
    let worker_ops_log = dir.path().join("worker_ops.txt");
    let worker_py = dir.path().join("rpc_ledger_worker.py");

    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE orders (order_id INTEGER PRIMARY KEY, status TEXT NOT NULL);
             INSERT INTO orders VALUES (1, 'pending'), (2, 'pending');",
        )
        .unwrap();

    std::fs::write(
        &worker_py,
        format!(
            r#"import json, pathlib, sys

mask_log = pathlib.Path({mask_log:?})
ops_log = pathlib.Path({ops_log:?})

def turn(mode_tid, mode_str, plan, payload, close_tag):
    return [
        (mode_tid, f" {{mode_str}}", [mode_tid]),
        (60, "]", [60]),
        (1001, f" {{plan}}\n", [1001, 198]),
        (2001, payload, [2001]),
        (198, f"\n{{close_tag}}", [198, 523]),
    ]

SCRIPTS = {{
    "ext_ask_cancel": [
        turn(19814, "Ask", "Clarify filter.", "Which status should I inspect?", "</to_user>"),
    ],
    "write_then_pause": [
        turn(74636, "Probe", "Show tables.", "SHOW TABLES;", "</sql>"),
        turn(74636, "Probe", "Describe orders.", "DESCRIBE orders;", "</sql>"),
        turn(4310, "Read", "Read orders.", "SELECT order_id, status FROM orders;", "</sql>"),
        turn(9357, "Write", "Ship order 1.", "UPDATE orders SET status = 'shipped' WHERE order_id = 1;", "</sql>"),
        turn(19814, "Ask", "Ask follow-up before verification.", "Should order 2 stay pending?", "</to_user>"),
    ],
    "repeated_probe": [turn(74636, "Probe", "Show tables.", "SHOW TABLES;", "</sql>")] * 2,
    "two_writes": [
        turn(74636, "Probe", "Show tables.", "SHOW TABLES;", "</sql>"),
        turn(74636, "Probe", "Describe orders.", "DESCRIBE orders;", "</sql>"),
        turn(4310, "Read", "Read orders.", "SELECT order_id, status FROM orders;", "</sql>"),
        turn(9357, "Write", "Ship order 2.", "UPDATE orders SET status = 'shipped' WHERE order_id = 2;", "</sql>"),
        turn(4310, "Read", "Verify order 2.", "SELECT order_id, status FROM orders WHERE order_id = 2;", "</sql>"),
        turn(9357, "Write", "Return order 2.", "UPDATE orders SET status = 'returned' WHERE order_id = 2;", "</sql>"),
    ],
    "verify_after_cancel": [
        turn(4310, "Read", "Verify orders after cancel.", "SELECT order_id, status FROM orders WHERE order_id = 1;", "</sql>"),
        turn(5536, "Result", "Return verified order.", '{{"rows":[{{"order_id":1,"status":"shipped"}}],"summary":"Verified shipped."}}', "</result>"),
    ],
}}

active = SCRIPTS["ext_ask_cancel"]
t_idx = 0
tok_idx = 0

for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    ops_log.open("a").write(f"{{op}}\n")
    blob = json.dumps(req)
    for k, script in SCRIPTS.items():
        if k in blob:
            active = script
            t_idx = 0
            tok_idx = 0
    if op == "runtime_metadata":
        resp = {{"status": "runtime_metadata", "provenance": {{"cartridge_mounted": False, "cartridge_sha256": None}}}}
    elif op == "reset_session" and ops_log.with_suffix(".fail_reset").exists():
        resp = {{"status": "error", "message": "reset failed"}}
    elif op in ("reset_session", "begin_task"):
        t_idx = 0
        tok_idx = 0
        resp = {{"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else []}}
    elif op == "prefill":
        resp = {{"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [11, 12]}}
    elif op == "generate_raw_tokens":
        resp = {{"status": "unknown_op", "op": "generate_raw_tokens"}}
    elif op == "clone_kv_slot":
        resp = {{"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}}
    elif op == "sample_token" and req.get("phase") == "ThinkingBody":
        resp = {{"status": "sampled_token", "token_id": 248069, "token_piece": "</think>"}}
    elif op == "sample_token":
        if req.get("phase") in ("ModeLabel", "mode_label") and req.get("grammar_spec") is not None:
            mask_log.open("a").write(json.dumps({{"turn": t_idx, "grammar": req.get("grammar_spec")}}) + "\n")
        tid, piece, tids = active[t_idx][tok_idx]
        tok_idx += 1
        if tok_idx >= len(active[t_idx]):
            t_idx += 1
            tok_idx = 0
        resp = {{"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}}
    elif op == "consume_token":
        resp = {{"status": "consumed_token", "token_ids": [int(req["token_id"])]}}
    elif op == "drop_kv_slot":
        resp = {{"status": "kv_slot_dropped", "kv_slot": req.get("kv_slot", "default"), "existed": True}}
    else:
        resp = {{"status": "error", "message": f"unexpected op: {{op}}"}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
            mask_log = mode_mask_log,
            ops_log = worker_ops_log,
        ),
    )
    .unwrap();

    let server = SessionFleetServer::new(RpcServerCliArgs {
        default_model: "0.8b-base".to_string(),
        default_cartridge: Default::default(),
        worker_cmd: Some(format!("python3 -u {}", worker_py.display())),
        model_family: None,
        allow_cartridge_model_mismatch: false,
    });

    let open = server.dispatch_rpc_request(
        json!(10),
        "session.open",
        Some(json!({
            "db": db_path.display().to_string(),
            "cartridge": "none",
            "yolo": true
        })),
    );
    let JsonRpcOutcome::Result(open_yolo_val) = open.outcome else {
        panic!("open yolo session failed: {open:?}");
    };
    let sid_yolo = open_yolo_val["session_id"].as_str().unwrap().to_string();

    // Part A: External writer commits on a second SQLite connection while Portia pauses on a
    // WriteSqlConfirm breakpoint (non-yolo session `s-2`), then caller cancels (`cancel: true`):
    let open_confirm = server.dispatch_rpc_request(
        json!(11),
        "session.open",
        Some(json!({
            "db": db_path.display().to_string(),
            "cartridge": "none"
        })),
    );
    let JsonRpcOutcome::Result(open_c_val) = open_confirm.outcome else {
        panic!("open s-2 failed: {open_confirm:?}");
    };
    let sid_confirm = open_c_val["session_id"].as_str().unwrap().to_string();

    // Pause s-2 on WriteSqlConfirm (first probe+read+write):
    let p_confirm = server.dispatch_rpc_request(
        json!(12),
        "session.prompt",
        Some(json!({ "session_id": sid_confirm, "prompt": "write_then_pause" })),
    );
    let JsonRpcOutcome::Result(pc_val) = p_confirm.outcome else {
        panic!("expected breakpoint on s-2: {p_confirm:?}");
    };
    assert_eq!(pc_val["status"], json!("awaiting_ask_reply"));

    // Concurrent external writer inserts row 99 (bumping SQLite `PRAGMA data_version`) BEFORE Portia commits anything:
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), false)
        .unwrap()
        .execute_raw_setup("INSERT INTO orders VALUES (99, 'external');")
        .unwrap();

    let cancelled_ext = server.dispatch_rpc_request(
        json!(13),
        "session.resume",
        Some(json!({ "session_id": sid_confirm, "cancel": true })),
    );
    let JsonRpcOutcome::Result(c_ext_val) = cancelled_ext.outcome else {
        panic!("expected cancel receipt: {cancelled_ext:?}");
    };
    assert_eq!(c_ext_val["writes_committed"], json!(0));
    assert!(
        c_ext_val.get("db_version_before").is_none(),
        "external writer bump must NOT attach durable-write fields on cancelled 0-write turn: {c_ext_val}"
    );

    // Part B: On yolo session `s-1`, Prompt 1 commits `Mode::Write` on `orders` and errors when
    // mock script runs out before verifying -> Prompt 2 starts and Turn 0 MUST seal `Mode::Write` (9357)
    // and `Mode::Result` (5536) while keeping `Mode::Read` (4310) legal!
    let p1 = server.dispatch_rpc_request(
        json!(20),
        "session.prompt",
        Some(json!({ "session_id": sid_yolo, "prompt": "write_then_pause" })),
    );
    // Note: in Yolo mode with YieldChitchatToPrompt, Turn 4 (`Ask`) yields cleanly BEFORE verifying `orders`!
    assert!(matches!(p1.outcome, JsonRpcOutcome::Result(_)), "{p1:?}");
    {
        let entry = server.lookup_entry(&SessionId::new(&sid_yolo)).unwrap();
        let guard = entry.session.lock().unwrap();
        assert!(guard.driver.has_unverified_writes());
        assert!(guard.driver.task_epistemic_phase().commit.awaiting_verification());
        let modes = guard.driver.legal_modes().unwrap();
        assert!(!modes.as_slice().contains(&portia_core::Mode::Write));
    }

    // Even if caller runs `session.reset`, `SessionDbWriteLedger` MUST stay armed!
    let rst = server.dispatch_rpc_request(
        json!(21),
        "session.reset",
        Some(json!({ "session_id": sid_yolo })),
    );
    assert!(matches!(rst.outcome, JsonRpcOutcome::Result(_)), "{rst:?}");
    {
        let entry = server.lookup_entry(&SessionId::new(&sid_yolo)).unwrap();
        let mut guard = entry.session.lock().unwrap();
        assert!(
            guard.driver.has_unverified_writes(),
            "session.reset must preserve SessionDbWriteLedger"
        );
        // Re-mark probed so Prompt 2 can immediately verify via Mode::Read and check Turn-0 mode mask:
        guard.driver.mark_all_tables_probed().unwrap();
        let modes = guard.driver.legal_modes().unwrap();
        assert!(!modes.as_slice().contains(&portia_core::Mode::Write));
        assert!(!modes.as_slice().contains(&portia_core::Mode::Result));
    }

    let _ = std::fs::remove_file(&mode_mask_log);
    let p2 = server.dispatch_rpc_request(
        json!(22),
        "session.prompt",
        Some(json!({ "session_id": sid_yolo, "prompt": "verify_after_cancel" })),
    );
    let JsonRpcOutcome::Result(p2_val) = p2.outcome else {
        panic!("Prompt 2 verification failed: {p2:?}");
    };
    assert_eq!(p2_val["status"], json!("completed"));
    let masks: Vec<serde_json::Value> = std::fs::read_to_string(&mode_mask_log)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let turn0_grammar = masks[0]["grammar"].to_string();
    assert!(
        !turn0_grammar.contains("Write") && !turn0_grammar.contains("Result"),
        "Turn 0 of Prompt 2 must seal Mode::Write and Mode::Result in mounted grammar: {turn0_grammar}"
    );
    assert!(
        turn0_grammar.contains("Read"),
        "Turn 0 of Prompt 2 must allow Mode::Read in mounted grammar: {turn0_grammar}"
    );

    // A capped Read ends the warm verified task stream. Even if cleanup fails, the
    // following task must re-emit the physical socket at byte zero.
    std::fs::write(&worker_ops_log, "").unwrap();
    let cleanup_failure = worker_ops_log.with_extension("fail_reset");
    std::fs::write(&cleanup_failure, "").unwrap();
    let capped = server.dispatch_rpc_request(
        json!(23),
        "session.prompt",
        Some(json!({ "session_id": sid_yolo, "prompt": "verify_after_cancel", "max_turns": 1 })),
    );
    let JsonRpcOutcome::Error(err) = capped.outcome else {
        panic!("expected turn-cap cleanup failure: {capped:?}");
    };
    assert!(err.message.contains("reset failed"), "{err:?}");
    let failed = err.data.unwrap();
    assert_eq!(failed["turns"].as_array().unwrap().len(), 1);
    assert_eq!(failed["writes_committed"], 0);
    let ops = std::fs::read_to_string(&worker_ops_log).unwrap();
    assert_eq!(ops.lines().next(), Some("begin_task"));
    assert_eq!(ops.lines().last(), Some("reset_session"));
    std::fs::remove_file(&cleanup_failure).unwrap();
    std::fs::write(&worker_ops_log, "").unwrap();
    let restarted = server.dispatch_rpc_request(
        json!(24),
        "session.prompt",
        Some(json!({ "session_id": sid_yolo, "prompt": "ext_ask_cancel" })),
    );
    assert!(matches!(restarted.outcome, JsonRpcOutcome::Result(_)), "{restarted:?}");
    let ops = std::fs::read_to_string(&worker_ops_log).unwrap();
    assert_eq!(ops.lines().next(), Some("reset_session"));
    let entry = server.lookup_entry(&SessionId::new(&sid_yolo)).unwrap();
    let guard = entry.session.lock().unwrap();
    let socket = guard.ledger.spans.first().unwrap();
    assert_eq!(socket.token_start, 0);
    assert_eq!(socket.raw_text, guard.driver.session_socket().system_envelope());
    assert_eq!(guard.driver.session_writes_committed(), 1);
    drop(guard);

    std::fs::write(&cleanup_failure, "").unwrap();
    let repeated = server.dispatch_rpc_request(
        json!(25),
        "session.prompt",
        Some(json!({ "session_id": sid_yolo, "prompt": "repeated_probe" })),
    );
    let JsonRpcOutcome::Error(err) = repeated.outcome else {
        panic!("expected repeated probe failure: {repeated:?}");
    };
    assert!(err.message.contains("reset failed"), "{err:?}");
    let receipt: portia_runtime::SessionSummaryReceipt =
        serde_json::from_value(err.data.unwrap()).unwrap();
    assert!(matches!(
        receipt.termination_reason,
        Some(portia_runtime::SessionRunError::RepeatedTurn {
            first_turn: 0, repeated_turn: 1, ..
        })
    ));
    std::fs::remove_file(&cleanup_failure).unwrap();

    // Once one write has committed, a failure resetting the worker on cancellation must
    // preserve its receipt in error.data, even though the second write never executes.
    let first = server.dispatch_rpc_request(
        json!(30),
        "session.prompt",
        Some(json!({ "session_id": sid_confirm, "prompt": "two_writes" })),
    );
    assert!(matches!(first.outcome, JsonRpcOutcome::Result(ref v) if v["status"] == "awaiting_ask_reply"), "{first:?}");
    let second = server.dispatch_rpc_request(
        json!(31),
        "session.resume",
        Some(json!({ "session_id": sid_confirm, "decision": "ALLOW" })),
    );
    assert!(matches!(second.outcome, JsonRpcOutcome::Result(ref v) if v["status"] == "awaiting_ask_reply"), "{second:?}");
    std::fs::write(worker_ops_log.with_extension("fail_reset"), "").unwrap();
    let cancelled = server.dispatch_rpc_request(
        json!(32),
        "session.resume",
        Some(json!({ "session_id": sid_confirm, "cancel": true })),
    );
    let JsonRpcOutcome::Error(err) = cancelled.outcome else {
        panic!("expected cleanup error: {cancelled:?}");
    };
    let data = err.data.expect("cleanup error carries cancellation receipt");
    assert_eq!(data["writes_committed"], json!(1));
    let receipt = data["turns"].as_array().unwrap().iter()
        .find_map(|turn| turn.get("write_commit_receipt"))
        .expect("approved write carries its typed receipt");
    assert_eq!(receipt["rows_affected"], json!(1));
    assert_eq!(receipt["mutated_tables"], json!(["orders"]));
}
