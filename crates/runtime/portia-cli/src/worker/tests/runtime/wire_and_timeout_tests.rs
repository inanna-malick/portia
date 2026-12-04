#![allow(unused_imports)]
use super::*;
use crate::driver::{DriverObservation, LiveSqlSessionDriver};
use crate::model_identity::ModelIdentityError;
#[cfg(feature = "tui")]
use crate::tui::{InteractionItem, TwoPaneTuiState};
use portia_core::relay::{RelayMachine, RelayPhase, RelayStreamEvent, TypedTurnAction};
use portia_core::{CartridgeBank, Mode, PenOwner, RouteTag, WriteConfirmState};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

fn assert_tool_response(obs: &DriverObservation, expected: &str) {
    let wire = format_observation_wire_chunk(obs).unwrap();
    assert_eq!(ObservationWireChunk::extract_tool_response_body(&wire).unwrap(), expected);
}

#[test]
fn format_observation_wire_chunk_encodes_insert_delete_operations_and_write_confirm_decisions() {
    let commit = |op| DriverObservation::ok_committed_write(
        "obs-0001", BTreeMap::new(), Some(ObservationOperation::SqlWrite(op)), WriteConfirmState::Ready,
        portia_sql::WriteCommitReceipt {
            op: Some(op), target_table: None, db_version_before: 0, db_version_after: 1,
            rows_affected: 1, effect_coverage: Default::default(), mutated_tables: Default::default(),
        },
    );
    let insert_obs = commit(portia_sql::SqlWriteOp::Insert);
    assert_tool_response(&insert_obs, "INSERT 1 (APPLIED)");

    let delete_obs = commit(portia_sql::SqlWriteOp::Delete);
    assert_tool_response(&delete_obs, "DELETE 1 (APPLIED)");

    let veto_obs = DriverObservation::ok_write_vetoed(
        "obs-0002",
        0,
        BTreeMap::new(),
        Some(ObservationOperation::SqlWrite(
            portia_sql::SqlWriteOp::Update,
        )),
    );
    assert_eq!(veto_obs.write_confirm, WriteConfirmState::OperatorVetoed);
    assert_tool_response(&veto_obs, "WRITE 0 (REJECTED_BY_OPERATOR)");

    let revise_obs = DriverObservation::ok_write_revised(
        "obs-0003",
        0,
        BTreeMap::new(),
        Some(ObservationOperation::SqlWrite(
            portia_sql::SqlWriteOp::Update,
        )),
        "Scope UPDATE to wallet_id = 102".to_string(),
    );
    assert_eq!(revise_obs.write_confirm, WriteConfirmState::Ready);
    assert_tool_response(&revise_obs, "WRITE 0 (REJECTED_WITH_FEEDBACK): Scope UPDATE to wallet_id = 102");

    let clarify_obs = DriverObservation::ok_ask(
        "obs-0004",
        0,
        BTreeMap::new(),
        vec![],
        vec![],
        0,
        Some("wallet 102".to_string()),
        AskUserReply::Clarification {
            clarification: "wallet 102".to_string(),
        },
        WriteConfirmState::Ready,
    );
    assert_tool_response(&clarify_obs, "CLARIFIED: wallet 102");

    // Verify comma-joined multi-select replies and JSON `{"clarification": ...}` / `{"selected": [...]}`:
    let multi_clar_raw = "101 (MATTERHORN-STARTER-7 · ACTIVE), 102 (ZERMATT-RYE-4 · ACTIVE)";
    let multi_clar_obs = DriverObservation::ok_ask(
        "obs-0005",
        0,
        BTreeMap::new(),
        vec![],
        vec![],
        0,
        Some(multi_clar_raw.to_string()),
        portia_sql::parse_ask_user_reply(multi_clar_raw).unwrap(),
        WriteConfirmState::Ready,
    );
    assert_tool_response(&multi_clar_obs, &format!("CLARIFIED: {multi_clar_raw}"));

    let json_multi_raw = r#"{"selected": ["101", "102"]}"#;
    let json_multi_obs = DriverObservation::ok_ask(
        "obs-0006",
        0,
        BTreeMap::new(),
        vec![],
        vec![],
        0,
        Some(json_multi_raw.to_string()),
        portia_sql::parse_ask_user_reply(json_multi_raw).unwrap(),
        WriteConfirmState::Ready,
    );
    assert_tool_response(&json_multi_obs, "CLARIFIED: 101, 102");
}

#[test]
fn format_observation_wire_chunk_preserves_duplicate_column_names_and_per_task_read_purpose() {
    let dup_obs = DriverObservation::ok_read(
        "obs-dup-01",
        1,
        BTreeMap::new(),
        vec!["x".to_string(), "x".to_string()],
        vec![vec![serde_json::json!(1), serde_json::json!(2)]],
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate)),
        WriteConfirmState::Ready,
    );
    assert_eq!(dup_obs.operation, Some(ObservationOperation::SqlRead(ReadPurpose::Candidate)));
    assert_tool_response(&dup_obs, " x | x \n---+---\n 1 | 2 \n(1 row)");

    let ordered_obs = DriverObservation::ok_read(
        "obs-order-01",
        0,
        BTreeMap::new(),
        vec![
            "z_col".to_string(),
            "a_col".to_string(),
            "m_col".to_string(),
        ],
        vec![vec![
            serde_json::json!(10),
            serde_json::json!(20),
            serde_json::json!(30),
        ]],
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate)),
        WriteConfirmState::Ready,
    );
    assert_tool_response(
        &ordered_obs,
        " z_col | a_col | m_col \n-------+-------+-------\n 10 | 20 | 30 \n(1 row)",
    );
}

#[test]
fn explicit_cartridge_validation_and_stdio_worker_rpc_timeout_fail_cleanly() {
    let missing = Path::new("/tmp/portia_nonexistent_cartridge_999999.json");
    let err = StdioQwenWorkerClient::spawn_default("Qwen/Qwen3.5-0.8B-Base", &portia_core::CartridgeRequestSpec::ExplicitFile(missing.into()))
        .err()
        .expect("missing explicit cartridge must fail before spawning");
    assert!(err.downcast_ref::<ModelIdentityError>().is_some());

    // Spawn a hung shell worker that sleeps without replying, and verify rpc_timeout terminates it:
    let mut hung = StdioQwenWorkerClient::spawn_shell("sleep 10").unwrap();
    hung.set_rpc_timeout(Duration::from_millis(80));
    let timeout_err = hung
        .reset_session()
        .expect_err("hung worker must time out cleanly");
    assert!(
        timeout_err.to_string().contains("timed out"),
        "unexpected error: {timeout_err}"
    );
}

#[cfg(feature = "tui")]
#[test]
fn generate_turn_records_multi_token_ids_and_followup_turn_indices_increase_monotonically() {
    let mut kv = portia_runtime::WarmKvSessionState::default();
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

    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r#"import json, sys
turns = [
    [
        (74636, " Probe", [74636]),
        (60, "]", [60]),
        (1001, " Probe wallets schema.\n", [1001, 1002, 198]),
        (2001, "DESCRIBE wallets;", [2001, 2002, 2003, 2004]),
        (198, "\n", [198]), (522, "</", [522]), (998, "sql", [998]), (29, ">", [29]),
    ],
    [
        (4310, " Read", [4310]),
        (60, "]", [60]),
        (1005, " Read wallet 101.\n", [1005, 198]),
        (2005, "SELECT wallet_id, credits FROM wallets WHERE wallet_id = 101;", [2005, 2006]),
        (198, "\n", [198]), (522, "</", [522]), (998, "sql", [998]), (29, ">", [29]),
    ],
    [
        (5536, " Result", [5536]),
        (60, "]", [60]),
        (1010, " Report balance.\n", [1010, 198]),
        (2010, '{"rows":[{"wallet_id":101,"credits":500}],"summary":"Verified."}', [2010, 2011, 2012]),
        (198, "\n", [198]), (522, "</", [522]), (999, "result", [999]), (29, ">", [29]),
    ],
    [
        (4310, " Read", [4310]),
        (60, "]", [60]),
        (1015, " Read holder.\n", [1015, 198]),
        (2015, "SELECT holder FROM wallets WHERE wallet_id = 101;", [2015]),
        (198, "\n", [198]), (522, "</", [522]), (998, "sql", [998]), (29, ">", [29]),
    ],
    [
        (5536, " Result", [5536]),
        (60, "]", [60]),
        (1020, " Follow-up answer.\n", [1020, 198]),
        (2020, '{"rows":[{"holder":"Inanna"}],"summary":"Verified."}', [2020, 2021]),
        (198, "\n", [198]), (522, "</", [522]), (999, "result", [999]), (29, ">", [29]),
    ],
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
    let cmd = format!("python3 {:?}", mock_worker.path());
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).unwrap();

    let mut events_p1 = Vec::new();
    run_live_worker_turn_sequence_into(
        &mut driver,
        &mut worker,
        "Inspect wallet 101.",
        4,
        &mut kv,
        Some(&mut tui_state),
        &mut events_p1,
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    )
    .unwrap();

    let mut events_p2 = Vec::new();
    run_live_worker_turn_sequence_into(
        &mut driver,
        &mut worker,
        "Who holds wallet 101?",
        4,
        &mut kv,
        Some(&mut tui_state),
        &mut events_p2,
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    )
    .unwrap();

    // Multi-token spans must preserve full `token_ids` lists (4 tokens for `\n</sql>`, etc.):
    let consumed: Vec<_> = tui_state.context_spans.iter().flat_map(|s|s.token_ids.iter().copied()).collect();
    assert!(consumed.windows(4).any(|ids| ids == [198, 522, 998, 29]));
    assert!(consumed.windows(4).any(|ids| ids == [198, 522, 999, 29]));
    let sum_span_tids: usize = tui_state
        .context_spans
        .iter()
        .map(|s| s.token_ids.len())
        .sum();
    assert_eq!(tui_state.total_context_tokens, sum_span_tids);

    // Turn indices across Prompt 1 (turns 0, 1) and Prompt 2 (turn 2) must be monotonic:
    let turn_indices: Vec<usize> = tui_state
        .interactions
        .iter()
        .filter_map(|item| match item {
            InteractionItem::UserPrompt { turn_index, .. }
            | InteractionItem::AssistantTurn { turn_index, .. }
            | InteractionItem::Observation { turn_index, .. } => Some(*turn_index),
            InteractionItem::HarnessNote { .. } => None,
        })
        .collect();
    // Prompt 1: UserPrompt(0), Assistant(0), Obs(0), Assistant(1), Obs(1), Assistant(2), Obs(2)
    // Prompt 2: UserPrompt(3), Assistant(3), Obs(3), Assistant(4), Obs(4)
    assert_eq!(turn_indices, vec![0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 4]);
}
