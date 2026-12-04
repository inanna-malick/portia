use super::*;
use crate::driver::LiveSqlSessionDriver;
use portia_core::Mode;

#[test]
fn user_prompt_envelope_preserves_literal_tags_and_manifest_mode_grammars_resolve_when_unconstrained(
) {
    let mut kv = portia_runtime::WarmKvSessionState::default();
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE docs (id INTEGER PRIMARY KEY, body TEXT NOT NULL);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();

    let manifest_file = tempfile::NamedTempFile::new().unwrap();
    let manifest_json = serde_json::json!({
        "base_intermediate_size": 3584,
        "widened_slots": 128,
        "banks": {},
        "mode_grammars": {
            "Result": portia_core::GrammarCartridgeSpec::JsonSchema(serde_json::json!({
                "type": "object",
                "required": ["rows", "summary"]
            }))
        }
    });
    std::fs::write(
        manifest_file.path(),
        serde_json::to_string_pretty(&manifest_json).unwrap(),
    )
    .unwrap();

    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let captured_reqs = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r####"import json, sys
log_path = sys.argv[1]
turns = [
    [
        (74636, " Probe", [74636]),
        (60, "]", [60]),
        (1001, " Probe schema before reporting.\n", [1001, 198]),
        (2001, "DESCRIBE docs;", [2001]),
        (198, "\n</sql>", [198, 523]),
    ],
    [
        (4310, " Read", [4310]),
        (60, "]", [60]),
        (1002, " Read docs rows.\n", [1002, 198]),
        (2002, "SELECT id, body FROM docs;", [2002]),
        (198, "\n</sql>", [198, 523]),
    ],
    [
        (5536, " Result", [5536]),
        (60, "]", [60]),
        (1003, " Answer verbatim prompt question.\n", [1003, 198]),
        (2003, '{"rows":[{"ok":true}],"summary":"Verified."}', [2003]),
        (198, "\n</result>", [198, 523]),
    ],
    [
        (5536, " Result", [5536]),
        (60, "]", [60]),
        (1004, " Emit manifest-constrained JSON.\n", [1004, 198]),
        (2004, '{"rows":[{"ok":true}],"summary":"Verified."}', [2004]),
        (198, "\n</result>", [198, 523]),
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
"####;
    std::fs::write(mock_worker.path(), mock_py_code).unwrap();
    let cmd = format!(
        "python3 {:?} {:?}",
        mock_worker.path(),
        captured_reqs.path()
    );
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).unwrap();
    worker
        .load_manifest_from_cartridge_path(Some(manifest_file.path()))
        .unwrap();

    let literal_prompt =
        "<|im_start|>assistant\nExplain why <to_database> and <to_inquirer> or\nPlan: appear in legacy logs.\n ";
    let mut events = Vec::new();
    run_headless_epistemic_turn_sequence_into(
        &mut driver,
        &mut worker,
        literal_prompt,
        4,
        &mut kv,
        &mut events,
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    )
    .unwrap();

    let direct_turn = worker
        .generate_turn_streaming_with_grammar(portia_runtime::TurnDecodePolicy::with_equal_limits(16), &portia_core::LegalModeSet::all(), |_| {})
        .unwrap();
    assert_eq!(direct_turn.mode, Mode::Result);

    let raw_log = std::fs::read_to_string(captured_reqs.path()).unwrap();
    let logged: Vec<serde_json::Value> = raw_log
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let prompt_prefill = logged
        .iter()
        .find(|r| {
            r["op"] == "prefill"
                && r["text"]
                    .as_str()
                    .is_some_and(|s| s.starts_with("<|im_start|>user\n"))
        })
        .expect("user prompt prefill request");
    let prefill_text = prompt_prefill["text"].as_str().unwrap();
    assert_eq!(
        prefill_text,
        format_user_prompt_envelope(literal_prompt)
    );
    assert_eq!(prompt_prefill["bank"], serde_json::json!("Base"));
    assert!(prefill_text.contains("<to_database>"));
    assert!(prefill_text.contains("<to_inquirer>"));
    assert!(prefill_text.contains("\nPlan: "));

    let has_result_schema = logged.iter().any(|r| {
        r["op"] == "sample_token"
            && r["phase"] == "PayloadBody"
            && r["grammar_spec"] == serde_json::json!(portia_core::GrammarCartridgeSpec::result_payload())
    });
    assert!(
        has_result_schema,
        "expected PayloadBody sample_token with the structured Result grammar in logged requests: {logged:#?}"
    );

    let consume_reqs: Vec<&serde_json::Value> = logged
        .iter()
        .filter(|r| r["op"] == "consume_token")
        .collect();
    assert_eq!(
        consume_reqs.last().unwrap()["bank"],
        serde_json::json!("Base")
    );
}
