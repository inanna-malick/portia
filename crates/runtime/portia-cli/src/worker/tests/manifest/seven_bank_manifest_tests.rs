#![allow(unused_imports)]
use super::*;
use crate::driver::{DriverObservation, LiveSqlSessionDriver};
use crate::model_identity::ModelIdentityError;
use portia_core::relay::{RelayMachine, RelayPhase, RelayStreamEvent, TypedTurnAction};
use portia_core::{CartridgeBank, Mode, PenOwner, RouteTag, WriteConfirmState};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

#[test]
fn seven_bank_manifest_routes_prefill_segments_and_mode_plan_with_per_mode_fallback() {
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
        "banks": {
            "Prefill:Schema": {},
            "Prefill:User": {},
            "Prefill:ToolObs": {},
            "ModePlan:Probe": {},
            "ModePayload:Probe": {}
        },
        "mode_grammars": {}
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
        (1001, " Inspect docs schema.\n", [1001, 198]),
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
        (1003, " Summarize docs.\n", [1003, 198]),
        (2003, '{"rows":[{"ok":true}],"summary":"Verified."}', [2003]),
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

    let prompt_with_schema =
        "<schema>CREATE TABLE docs (id INTEGER PRIMARY KEY, body TEXT NOT NULL);</schema>\nList docs.";
    let mut events = Vec::new();
    run_headless_epistemic_turn_sequence_into(
        &mut driver,
        &mut worker,
        prompt_with_schema,
        4,
        &mut kv,
        &mut events,
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    )
    .unwrap();

    let raw_log = std::fs::read_to_string(captured_reqs.path()).unwrap();
    let logged: Vec<serde_json::Value> = raw_log
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    assert!(logged.iter().all(|row| row["op"] != "prefill" || row["bank"] != "Prefill:Schema"));

    let user_body_prefill = logged
        .iter()
        .find(|r| {
            r["op"] == "prefill"
                && r["text"]
                    .as_str()
                    .is_some_and(|s| s.contains("List docs."))
        })
        .expect("expected user prompt body prefill chunk");
    assert_eq!(
        user_body_prefill["bank"],
        serde_json::json!("Prefill:User")
    );

    assert!(user_body_prefill["text"].as_str().unwrap().contains(prompt_with_schema));

    // 2. Turn 0 (`Probe`): `ModePlan:Probe` active during `PlanBody`, swapped at the route opener to `ModePayload:Probe`:
    let plan_samples: Vec<&serde_json::Value> = logged
        .iter()
        .filter(|r| r["op"] == "sample_token" && r["phase"] == "PlanBody")
        .collect();
    assert_eq!(plan_samples.len(), 3);
    assert_eq!(
        plan_samples[0]["bank"],
        serde_json::json!("ModePlan:Probe")
    );
    // Turns 1 (`Read`) and 2 (`Result`) omit `ModePlan:*` in manifest -> fall back cleanly to `Base`!
    assert_eq!(plan_samples[1]["bank"], serde_json::json!("Base"));
    assert_eq!(plan_samples[2]["bank"], serde_json::json!("Base"));

    let payload_samples: Vec<&serde_json::Value> = logged
        .iter()
        .filter(|r| r["op"] == "sample_token" && r["phase"] == "PayloadBody")
        .collect();
    assert_eq!(
        payload_samples[0]["bank"],
        serde_json::json!("ModePayload:Probe")
    );

    // 3. `<tool_response>` observation prefilled under `Prefill:ToolObs`:
    let tool_obs_prefill = logged
        .iter()
        .find(|r| {
            r["op"] == "prefill"
                && r["text"]
                    .as_str()
                    .is_some_and(|s| portia_core::ObservationWireChunk::extract_tool_response_body(s).is_ok())
        })
        .expect("expected <tool_response> observation prefill");
    assert_eq!(
        tool_obs_prefill["bank"],
        serde_json::json!("Prefill:ToolObs")
    );
}
