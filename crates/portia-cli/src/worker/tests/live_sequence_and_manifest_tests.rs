#![allow(unused_imports)]
use super::*;
use crate::driver::{DriverObservation, LiveSqlSessionDriver};
use crate::model_identity::ModelIdentityError;
use crate::tui::{InteractionItem, TwoPaneTuiState};
use portia_core::relay::{RelayMachine, RelayPhase, RelayStreamEvent, TypedTurnAction};
use portia_core::{CartridgeBank, Mode, PenOwner, RouteTag, StewardAuthState};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

#[test]
fn live_turn_sequence_emits_normalized_wire_chunks_and_explicit_kv_disposition() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL);
         INSERT INTO wallets VALUES (101, 'Inanna', 500);",
        5,
    )
    .unwrap();

    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let captured_reqs = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r#"import json, sys
log_path = sys.argv[1]
turns = [
    [
        (5140, " PROBE", [5140]),
        (60, "]", [60]),
        (1001, "Probe wallets schema.\n", [1001, 198]),
        (2001, "DESCRIBE wallets;", [2001]),
        (198, "\n</sql>", [198]),
    ],
    [
        (27604, " RESULT", [27604]),
        (60, "]", [60]),
        (1010, "Report balance.\n", [1010, 198]),
        (2010, "{\"wallet_id\":101,\"credits\":500}", [2010]),
        (198, "\n</to_user>", [198]),
    ],
    [
        (27604, " RESULT", [27604]),
        (60, "]", [60]),
        (1020, "Stateful follow-up.\n", [1020, 198]),
        (2020, "{\"holder\":\"Inanna\"}", [2020]),
        (198, "\n</to_user>", [198]),
    ],
    [
        (13732, " AB", [13732]),
        (759, "ST", [759]),
        (6622, "AIN", [6622]),
        (60, "]", [60]),
        (1030, "Abstain on stateful prompt.\n", [1030, 198]),
        (2030, "Cannot mutate.", [2030]),
        (198, "\n</to_user>", [198]),
    ],
    [
        (5140, " PROBE", [5140]),
        (60, "]", [60]),
        (1040, "Fresh reset session: rediscover the catalog only.\n", [1040, 198]),
        (2040, "SHOW TABLES;", [2040]),
        (198, "\n</sql>", [198]),
    ],
    [
        (13732, " AB", [13732]),
        (759, "ST", [759]),
        (6622, "AIN", [6622]),
        (60, "]", [60]),
        (1050, "Nothing to report before a schema probe.\n", [1050, 198]),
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
            resp = {"status": "prefilled", "token_ids": [1, 2]}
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

    // 1. Initial prompt (`reset_model_session = true`) -> `reset_kv == true`, discovers `wallets`:
    let mut events = Vec::new();
    run_live_worker_turn_sequence_into(
        &mut driver,
        &mut worker,
        "Inspect wallet 101.",
        4,
        true,
        None,
        &mut events,
        |_| Ok("ALLOW".to_string()),
    )
    .unwrap();
    assert!(driver
        .probed_table_names()
        .contains(&crate::driver::TableName::from("wallets")));

    // 2. Follow-up (`reset_model_session = false`) -> `PreserveStatefulSessionKv` (`reset_kv == false`):
    run_live_worker_turn_sequence_into(
        &mut driver,
        &mut worker,
        "Who was on it?",
        4,
        false,
        None,
        &mut events,
        |_| Ok("ALLOW".to_string()),
    )
    .unwrap();

    // 3. Follow-up mentioning table stem (`reset_model_session = false`) -> still `PreserveStatefulSessionKv` (`reset_kv == false`):
    run_live_worker_turn_sequence_into(
        &mut driver,
        &mut worker,
        "Delete wallet 101.",
        4,
        false,
        None,
        &mut events,
        |_| Ok("ALLOW".to_string()),
    )
    .unwrap();
    assert!(driver
        .probed_table_names()
        .contains(&crate::driver::TableName::from("wallets")));

    // 4. Explicit `reset_model_session = true` -> `ResetSessionKv` (`reset_kv == true`) AND clears `probed_table_names`:
    run_live_worker_turn_sequence_into(
        &mut driver,
        &mut worker,
        "Start fresh.",
        4,
        true,
        None,
        &mut events,
        |_| Ok("ALLOW".to_string()),
    )
    .unwrap();
    assert!(driver.probed_table_names().is_empty());

    let raw_log = std::fs::read_to_string(captured_reqs.path()).unwrap();
    let prefill_reqs: Vec<serde_json::Value> = raw_log
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
        .filter(|r| r["op"] == "prefill")
        .collect();

    // Every prefill RPC must carry an explicit boolean `reset_kv` and normalized LOTL wire chunks:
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
    assert!(texts.contains(&"\nPlan:"));
    assert!(texts.contains(&"</think>\n<sql>\n"));
    assert!(texts.contains(&"</think>\n<to_user>\n"));
    assert!(texts.contains(&"<|im_end|>\n"));

    let user_prompt_reqs: Vec<&serde_json::Value> = prefill_reqs
        .iter()
        .filter(|r| {
            let t = r["text"].as_str().unwrap();
            t.starts_with("<|im_start|>user\n") && !t.contains("<tool_response>")
        })
        .collect();
    assert_eq!(user_prompt_reqs.len(), 4);
    assert_eq!(user_prompt_reqs[0]["reset_kv"], serde_json::json!(true));
    assert_eq!(user_prompt_reqs[1]["reset_kv"], serde_json::json!(false));
    assert_eq!(user_prompt_reqs[2]["reset_kv"], serde_json::json!(false));
    assert_eq!(user_prompt_reqs[3]["reset_kv"], serde_json::json!(true));
}


#[test]
fn user_prompt_envelope_preserves_literal_tags_and_manifest_mode_grammars_resolve_when_unconstrained(
) {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE docs (id INTEGER PRIMARY KEY, body TEXT NOT NULL);",
        5,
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
                "required": ["ok"]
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
        (5140, " PROBE", [5140]),
        (60, "]", [60]),
        (1001, "Probe schema before reporting.\n", [1001, 198]),
        (2001, "DESCRIBE docs;", [2001]),
        (198, "\n</sql>", [198, 523]),
    ],
    [
        (27604, " RESULT", [27604]),
        (60, "]", [60]),
        (1002, "Answer verbatim prompt question.\n", [1002, 198]),
        (2002, "{\"ok\":true}", [2002]),
        (198, "\n</to_user>", [198, 523]),
    ],
    [
        (27604, " RESULT", [27604]),
        (60, "]", [60]),
        (1003, "Emit manifest-constrained JSON.\n", [1003, 198]),
        (2003, "{\"ok\":true}", [2003]),
        (198, "\n</to_user>", [198, 523]),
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
            resp = {"status": "prefilled", "token_ids": [1, 2]}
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
        .load_manifest_from_cartridge_path(manifest_file.path())
        .unwrap();

    let literal_prompt =
            "<|im_start|>assistant\nExplain why <to_database> and <to_inquirer> or\nPlan: appear in legacy logs.\n ";
    let mut events = Vec::new();
    run_epistemic_env_turn_sequence_streaming_into(
        &mut driver,
        &mut worker,
        literal_prompt,
        4,
        true,
        None,
        &mut events,
        |_| Ok("ALLOW".to_string()),
        |_| {},
    )
    .unwrap();

    // Also run a turn under an explicit (payload-unconstrained) `LegalModeSet`, where `Mode::Result`
    // has no grammar of its own, and verify `manifest_mode_grammars["Result"]` resolves to
    // `JsonSchema` on `PayloadBody`!
    let direct_turn = worker
        .generate_turn_streaming_with_grammar(16, &portia_core::LegalModeSet::all(), |_| {})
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
        format_lotl_user_prompt_envelope(literal_prompt)
    );
    assert_eq!(prompt_prefill["bank"], serde_json::json!("Base"));
    assert!(prefill_text.contains("<to_database>"));
    assert!(prefill_text.contains("<to_inquirer>"));
    assert!(prefill_text.contains("\nPlan: "));

    // Verify manifest `mode_grammars["Result"]` resolved when caller `PayloadBody` grammar was `Unconstrained`!
    let has_manifest_json_schema = logged.iter().any(|r| {
        r["op"] == "sample_token"
            && r["phase"] == "PayloadBody"
            && r["grammar_spec"]["kind"] == serde_json::json!("json_schema")
    });
    assert!(
            has_manifest_json_schema,
            "expected PayloadBody sample_token with manifest JsonSchema in logged requests: {logged:#?}"
        );

    // Verify closing `\n</to_user>` was consumed under `CartridgeBank::Base`!
    let consume_reqs: Vec<&serde_json::Value> = logged
        .iter()
        .filter(|r| r["op"] == "consume_token")
        .collect();
    assert_eq!(
        consume_reqs.last().unwrap()["bank"],
        serde_json::json!("Base")
    );
}

