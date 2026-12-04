use super::*;
use crate::driver::LiveSqlSessionDriver;

#[test]
fn live_turn_sequence_emits_normalized_wire_chunks_and_explicit_kv_disposition() {
    let mut kv = portia_runtime::WarmKvSessionState::default();
    let open = |policy| LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL);
         INSERT INTO wallets VALUES (101, 'Inanna', 500);",
        policy,
    ).unwrap();
    let mut driver = open(portia_core::SessionWritePolicy::ConfirmWrites);
    let writable_socket = driver.session_socket().system_envelope();

    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let captured_reqs = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r#"import json, sys
log_path = sys.argv[1]
turns = [
    [
        (74636, " Probe", [74636]),
        (60, "]", [60]),
        (1001, " Probe wallets schema.\n", [1001, 198]),
        (2001, "DESCRIBE wallets;", [2001]),
        (522, "\n</", [522]),
        (998, "sql>", [998]),
    ],
    [
        (4310, " Read", [4310]),
        (60, "]", [60]),
        (1005, " Read wallet 101.\n", [1005, 198]),
        (2005, "SELECT wallet_id, credits FROM wallets WHERE wallet_id = 101;", [2005]),
        (198, "\n</sql>", [198]),
    ],
    [
        (5536, " Result", [5536]),
        (60, "]", [60]),
        (1010, " Report balance.\n", [1010, 198]),
        (2010, '{"rows":[{"wallet_id":101,"credits":500}],"summary":"Verified."}', [2010]),
        (198, "\n</result>", [198]),
    ],
    [
        (4310, " Read", [4310]),
        (60, "]", [60]),
        (1015, " Read holder on follow-up.\n", [1015, 198]),
        (2015, "SELECT holder FROM wallets WHERE wallet_id = 101;", [2015]),
        (198, "\n</sql>", [198]),
    ],
    [
        (5536, " Result", [5536]),
        (60, "]", [60]),
        (1020, " Stateful follow-up.\n", [1020, 198]),
        (2020, '{"rows":[{"holder":"Inanna"}],"summary":"Verified."}', [2020]),
        (198, "\n</result>", [198]),
    ],
    [
        (22041, " Hold", [22041]),
        (60, "]", [60]),
        (1030, " Abstain on stateful prompt.\n", [1030, 198]),
        (2030, "Cannot mutate.", [2030]),
        (198, "\n</to_user>", [198]),
    ],
    [
        (74636, " Probe", [74636]),
        (60, "]", [60]),
        (1040, " Fresh reset session: rediscover the catalog only.\n", [1040, 198]),
        (2040, "SHOW TABLES;", [2040]),
        (198, "\n</sql>", [198]),
    ],
    [
        (22041, " Hold", [22041]),
        (60, "]", [60]),
        (1050, " Nothing to report before a schema probe.\n", [1050, 198]),
        (2050, "Cannot report before probing.", [2050]),
        (198, "\n</to_user>", [198]),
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
    let cmd = format!(
        "python3 {:?} {:?}",
        mock_worker.path(),
        captured_reqs.path()
    );
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).unwrap();

    let trace = tempfile::NamedTempFile::new().unwrap();
    worker.load_manifest_from_cartridge_path(None).unwrap();
    worker.set_trace_jsonl(trace.path()).unwrap();
    let mut events = Vec::new();
    run_headless_epistemic_turn_sequence_into(
        &mut driver,
        &mut worker,
        "Inspect wallet 101.",
        4,
        &mut kv,
        &mut events,
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    )
    .unwrap();
    assert!(driver
        .probed_table_names()
        .contains(&crate::driver::TableName::from("wallets")));

    run_headless_epistemic_turn_sequence_into(
        &mut driver,
        &mut worker,
        "Who was on it?",
        4,
        &mut kv,
        &mut events,
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    )
    .unwrap();

    let mut driver = open(portia_core::SessionWritePolicy::ReadOnly);
    let read_only_socket = driver.session_socket().system_envelope();
    assert!(driver.probed_table_names().is_empty());
    run_headless_epistemic_turn_sequence_into(
        &mut driver,
        &mut worker,
        "Delete wallet 101.",
        4,
        &mut kv,
        &mut events,
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    )
    .unwrap();
    assert!(driver.probed_table_names().is_empty());

    driver.clear_session_candidate_rows();
    kv.invalidate(&mut worker).unwrap();
    run_headless_epistemic_turn_sequence_into(
        &mut driver,
        &mut worker,
        "Start fresh.",
        4,
        &mut kv,
        &mut events,
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    )
    .unwrap();
    assert!(driver.probed_table_names().is_empty());

    let records: Vec<serde_json::Value> = std::fs::read_to_string(trace.path()).unwrap()
        .lines().map(|line| serde_json::from_str(line).unwrap()).collect();
    let turn = records.iter().find(|r| r["event"] == "turn").unwrap();
    let spans = turn["spans"].as_array().unwrap();
    assert!(spans.iter().all(|s| s["consumer_bank"] == "Base"));
    assert_eq!(spans[0]["requested_bank"], "ThinkingStance");
    let requested_for = |token: u32| {
        let span = spans.iter().find(|s| s["token_ids"][0] == token).unwrap();
        &span["requested_bank"]
    };
    assert_eq!(requested_for(522), &serde_json::json!("ModePayload:Probe"));
    assert_eq!(requested_for(998), "Base");
    let settled = turn["settled_spans"].as_array().unwrap();
    assert_eq!(settled.len(), portia_runtime::SETTLED_ASSISTANT_TURN_SPAN_COUNT);
    assert_eq!(settled[0]["text"], "<|im_start|>assistant\n[MODE:");
    assert_eq!(settled[0]["resolved_bank"], "Base");
    let recorded_tail: Vec<_> = spans.iter()
        .skip_while(|span| span["phase"] != "ModeLabel")
        .flat_map(|span| span["token_ids"].as_array().unwrap().iter().cloned())
        .collect();
    let settled_tail: Vec<_> = settled[1..].iter()
        .flat_map(|span| span["token_ids"].as_array().unwrap().iter().cloned())
        .collect();
    assert_eq!(settled_tail, recorded_tail);
    let observation = &turn["observation_span"];
    assert_eq!(observation["requested_bank"], "Prefill:ToolObs");
    assert_eq!(observation["resolved_bank"], "Base");

    let raw_log = std::fs::read_to_string(captured_reqs.path()).unwrap();
    let prefill_reqs: Vec<serde_json::Value> = raw_log
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
        .filter(|r| r["op"] == "prefill")
        .collect();
    let tool_prefill = prefill_reqs.iter().find(|r| r["text"] == observation["text"])
        .expect("worker must receive the recorded tool observation");
    assert_eq!(tool_prefill["bank"], observation["resolved_bank"]);

    for req in &prefill_reqs {
        assert!(
            req["reset_kv"].is_boolean(),
            "expected explicit boolean reset_kv on prefill RPC: {req}"
        );
        let txt = req["text"].as_str().unwrap();
        assert_ne!(txt, "\nPlan: ");
        assert_ne!(txt, "\n<|im_end|>\n");
        assert!(!txt.contains("<to_database>"));
        assert!(!txt.contains("<to_inquirer>"));
    }

    let texts: Vec<&str> = prefill_reqs
        .iter()
        .map(|r| r["text"].as_str().unwrap())
        .collect();
    assert!(texts.contains(&"<|im_start|>assistant\n<think>\n"));
    assert!(texts.contains(&"<|im_start|>assistant\n[MODE:"));
    assert!(texts.contains(&"\nPlan:"));
    assert!(texts.contains(&"<sql>\n"));
    assert!(texts.contains(&"<to_user>\n"));
    assert!(texts.contains(&"<|im_end|>\n"));

    let user_prompt_reqs: Vec<&serde_json::Value> = prefill_reqs
        .iter()
        .filter(|r| {
            let t = r["text"].as_str().unwrap();
            t.starts_with("<|im_start|>user\n")
                && portia_core::ObservationWireChunk::extract_tool_response_body(t).is_err()
        })
        .collect();
    assert_eq!(user_prompt_reqs.len(), 4);
    assert!(user_prompt_reqs.iter().all(|r| r["reset_kv"] == false));
    assert_eq!(user_prompt_reqs[2]["text"],
        "<|im_start|>user\nDelete wallet 101.<|im_end|>\n");
    let resets: Vec<_> = prefill_reqs.iter().filter(|r| r["reset_kv"] == true)
        .map(|r| r["text"].as_str().unwrap()).collect();
    assert_eq!(resets, [
        writable_socket.as_str(),
        read_only_socket.as_str(),
        read_only_socket.as_str(),
    ]);
}
