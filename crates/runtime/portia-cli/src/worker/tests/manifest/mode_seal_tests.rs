use super::*;
use crate::driver::LiveSqlSessionDriver;
use portia_core::Mode;

#[test]
fn live_turn_loop_seals_a_sampled_mode_outside_the_mounted_grammar() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL);
         INSERT INTO wallets VALUES (101, 'Inanna');",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    assert_eq!(
        driver.legal_modes().unwrap().as_slice(),
        &[Mode::Probe, Mode::Read, Mode::Ask, Mode::Write]
    );

    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r#"import json, sys
turns = [
    [(34, " Result", [34]), (60, "]", [60]), (1001, " Result.\n", [1001]), (2001, "RETURN empty\nSummary: Done.\n", [2001])],
]
turn_idx = 0
tok_idx = 0
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op in ("reset_session", "prefill", "begin_task"):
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
        tid, piece, tids = turns[turn_idx][tok_idx]
        tok_idx += 1
        if tok_idx >= len(turns[turn_idx]):
            turn_idx += 1
            tok_idx = 0
        resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}
    elif op == "consume_token":
        resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
    else:
        resp = {"status": "unknown_op", "op": str(op)}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;
    std::fs::write(mock_worker.path(), mock_py_code).unwrap();
    let mut worker =
        StdioQwenWorkerClient::spawn_shell(&format!("python3 {:?}", mock_worker.path())).unwrap();

    let mut events = Vec::new();
    let err = run_headless_epistemic_turn_sequence_into(
        &mut driver,
        &mut worker,
        "Inspect wallet 101.",
        4,
        &mut portia_runtime::WarmKvSessionState::default(),
        &mut events,
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    )
    .expect_err("a sealed mode must abort the turn");
    let err_text = format!("{err:#}");
    assert!(
        err_text.contains("sealed for the current state"),
        "expected the mode seal to fire, got: {err_text}"
    );
    assert!(events.is_empty(), "the sealed turn must execute nothing");
}
