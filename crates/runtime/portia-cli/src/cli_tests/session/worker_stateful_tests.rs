use crate::*;
use portia_core::{Mode, SessionInterruptReply};
use portia_runtime::WarmKvSessionState;
use portia_tui::reset_interactive_sql_session;
use serde_json::Value;
use std::path::Path;

fn run_prompt(
    driver: &mut LiveSqlSessionDriver,
    worker: &mut StdioQwenWorkerClient,
    kv: &mut WarmKvSessionState,
    tui: Option<&mut TwoPaneTuiState>,
    requests: &Path,
    prompt: &str,
    max_turns: usize,
) -> (Vec<SessionEvent>, Vec<Value>) {
    std::fs::write(requests, "").unwrap();
    let mut events = Vec::new();
    let approve = |_: &str| Ok(SessionInterruptReply::ApproveWrite);
    if let Some(tui) = tui {
        run_live_worker_turn_sequence_into(
            driver,
            worker,
            prompt,
            max_turns,
            kv,
            Some(tui),
            &mut events,
            approve,
        )
        .unwrap();
    } else {
        run_headless_epistemic_turn_sequence_into(
            driver,
            worker,
            prompt,
            max_turns,
            kv,
            &mut events,
            approve,
        )
        .unwrap();
    }
    let requests = std::fs::read_to_string(requests)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    (events, requests)
}

fn assert_cold_prefill(requests: &[Value], socket: &str, prompt: &str) {
    assert_eq!(requests[0]["op"], "reset_session");
    assert_eq!(requests[1]["op"], "prefill");
    assert_eq!(requests[1]["reset_kv"], true);
    assert_eq!(requests[1]["text"], socket);
    assert_eq!(requests[2]["text"], format_user_prompt_envelope(prompt));
}

fn check_stateful_worker(with_tui: bool) {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT, credits INTEGER);
         INSERT INTO wallets VALUES (101, 'Inanna', 500);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    let mut tui = with_tui.then(|| {
        TwoPaneTuiState::new(
            ":memory:",
            "Qwen/Qwen3.5-0.8B-Base",
            "unpatched",
            driver.inspect_schema().unwrap(),
        )
    });
    let socket = driver.session_socket().system_envelope();
    let mut kv = WarmKvSessionState::default();
    let dir = tempfile::tempdir().unwrap();
    let requests = dir.path().join("requests.jsonl");
    let mock_worker = dir.path().join("worker.py");
    std::fs::write(&mock_worker, r#"import json, sys

def turn(mode_id, label, plan, payload, closer):
    return [
        (mode_id, " " + label, [mode_id]), (60, "]", [60]),
        (1001, " " + plan + "\n", [1001, 198]), (2001, payload, [2001]),
        (198, "\n" + closer, [198, 523]),
    ]

probe = turn(74636, "Probe", "Inspect wallets.", "DESCRIBE wallets;", "</sql>")
read = turn(4310, "Read", "Read balance.", "SELECT credits FROM wallets WHERE wallet_id = 101;", "</sql>")
report = turn(5536, "Result", "Report verified balance.", '{"rows":[{"credits":550}],"summary":"Verified."}', "</result>")
turns = [
    probe, read, turn(9357, "Write", "Update balance.", "UPDATE wallets SET credits = 550 WHERE wallet_id = 101;", "</sql>"),
    read, report,
    turn(4310, "Read", "Read holder.", "SELECT holder FROM wallets WHERE wallet_id = 101;", "</sql>"),
    turn(5536, "Result", "Report holder.", '{"rows":[{"holder":"Inanna"}],"summary":"Verified."}', "</result>"),
    probe, read, report,
]
tokens = iter(token for turn in turns for token in turn)
for line in sys.stdin:
    req = json.loads(line)
    op = req["op"]
    with open(sys.argv[1], "a") as log:
        log.write(json.dumps(req) + "\n")
    if op in ("reset_session", "begin_task", "prefill"):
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
        tid, piece, tids = next(tokens)
        resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}
    elif op == "consume_token":
        resp = {"status": "consumed_token", "token_ids": [req["token_id"]]}
    else:
        resp = {"status": "error", "message": "unexpected op " + op}
    print(json.dumps(resp), flush=True)
"#).unwrap();
    let mut worker =
        StdioQwenWorkerClient::spawn_shell(&format!("python3 {mock_worker:?} {requests:?}"))
            .unwrap();

    let deposit = "Credit wallet 101 with 50.";
    let (events, wire) = run_prompt(
        &mut driver,
        &mut worker,
        &mut kv,
        tui.as_mut(),
        &requests,
        deposit,
        3,
    );
    assert_cold_prefill(&wire, &socket, deposit);
    assert_eq!(events.len(), 3);
    assert_eq!(events.last().unwrap().mode, Mode::Write);
    assert_eq!(wire.last().unwrap()["op"], "reset_session");
    assert_eq!(kv, WarmKvSessionState::NeedsReset);
    assert_eq!(driver.session_writes_committed(), 1);
    assert!(driver.has_unverified_writes());
    if let Some(tui) = &tui {
        assert!(!tui.interactions.is_empty());
        assert_eq!(tui.total_context_tokens, 0);
        assert!(tui.context_spans.is_empty());
    }

    let verify = "Verify the new balance.";
    let (verified, wire) = run_prompt(
        &mut driver,
        &mut worker,
        &mut kv,
        tui.as_mut(),
        &requests,
        verify,
        2,
    );
    assert_cold_prefill(&wire, &socket, verify);
    assert_eq!(verified[0].mode, Mode::Read);
    assert_eq!(verified[0].observation.rows[0][0], 550);
    assert_eq!(verified[1].mode, Mode::Result);
    assert_eq!(
        kv,
        WarmKvSessionState::Warm {
            socket: Some(driver.session_socket()),
            has_tool_observation: true
        }
    );
    assert_eq!(driver.session_writes_committed(), 1);
    assert!(!driver.has_unverified_writes());
    if let Some(tui) = &tui {
        assert_eq!(tui.context_spans[0].token_start, 0);
        assert_eq!(tui.context_spans[0].raw_text, socket);
    }

    let followup = "Who holds that wallet?";
    let (events, wire) = run_prompt(
        &mut driver,
        &mut worker,
        &mut kv,
        tui.as_mut(),
        &requests,
        followup,
        2,
    );
    assert_eq!(wire[0]["op"], "begin_task");
    assert_eq!(wire[1]["text"], format_user_prompt_envelope(followup));
    assert!(!wire
        .iter()
        .any(|req| req["op"] == "reset_session" || req["reset_kv"] == true));
    assert_eq!(events[0].observation.rows[0][0], "Inanna");
    assert_eq!(events[1].mode, Mode::Result);

    if let Some(tui) = &mut tui {
        reset_interactive_sql_session(&mut driver, &mut worker, tui, &mut kv).unwrap();
        assert!(tui.interactions.is_empty());
        assert_eq!(tui.total_context_tokens, 0);
        let fresh = "Read the balance after reset.";
        let (events, wire) = run_prompt(
            &mut driver,
            &mut worker,
            &mut kv,
            Some(tui),
            &requests,
            fresh,
            3,
        );
        assert_cold_prefill(&wire, &socket, fresh);
        assert_eq!(events[0].mode, Mode::Probe);
        assert_eq!(events[1].mode, Mode::Read);
        assert_eq!(events[2].mode, Mode::Result);
        assert_eq!(driver.session_writes_committed(), 1);
    }
}

#[test]
fn headless_resets_incomplete_kv_and_verifies_the_committed_write_before_warm_followup() {
    check_stateful_worker(false);
}

#[test]
fn tui_resets_incomplete_kv_and_verifies_the_committed_write_before_warm_followup() {
    check_stateful_worker(true);
}
