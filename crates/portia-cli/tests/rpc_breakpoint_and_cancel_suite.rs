//! End-to-end OS-pipe integration suite for `portia-cli rpc --stdio` out-of-context
//! `[MODE: WRITE]` confirmation (`write_sql_confirm`), `[MODE: ASK]` warm-KV chitchat yield,
//! `ALLOW` / `DENY` / `REVISE: <note>` validation & retry, `cancel: true` (`Esc` parity),
//! immediate SQLite autocommit durability, and native SQL result grids.

use portia_sql::backend::SqlQueryBudget;
use portia_sql::{DbTarget, SqlxMultiDbBackend};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

const MOCK_BREAKPOINT_WORKER_PY: &str = r#"import json, sys

def turn(mode_tid, mode_str, plan_tid, plan, pay_tid, payload, close_tag):
    return [
        (mode_tid, f" {mode_str}", [mode_tid]),
        (60, "]", [60]),
        (plan_tid, f"{plan}\n", [plan_tid, 198]),
        (pay_tid, payload, [pay_tid]),
        (198, f"\n{close_tag}", [198, 523]),
    ]

CLARIFY_STEP_1_TASK = [
    turn(5140, "PROBE", 1001, "Inspect tickets schema.", 2001, "DESCRIBE tickets;", "</sql>"),
    turn(18104, "READ", 1002, "Read open tickets.", 2002, "SELECT ticket_id, service, severity FROM tickets WHERE status_tag = 'OPEN' ORDER BY ticket_id", "</sql>"),
    turn(5574, "ASK", 1003, "Disambiguate target services.", 2003, "Which open ticket IDs should be escalated to severity 0?", "</to_user>"),
]

CLARIFY_STEP_2_TASK = [
    turn(37272, "WRITE", 1004, "Escalate selected tickets 1 and 2.", 2004, "UPDATE tickets SET severity = 0 WHERE ticket_id IN (1, 2)", "</sql>"),
    turn(18104, "READ", 1005, "Verify escalated tickets.", 2005, "SELECT ticket_id, service, severity FROM tickets WHERE ticket_id IN (1, 2) ORDER BY ticket_id", "</sql>"),
    turn(27604, "RESULT", 1006, "Report escalated services.", 2006, '{"rows": [{"escalated_id": 1}, {"escalated_id": 2}], "summary": "Verified."}', "</result>"),
]

VAULT_DENY_TASK = [
    turn(18104, "READ", 1102, "Read ticket 3.", 2102, "SELECT ticket_id, service, severity FROM tickets WHERE ticket_id = 3", "</sql>"),
    turn(37272, "WRITE", 1103, "Escalate vault-core ticket 3.", 2103, "UPDATE tickets SET severity = 0 WHERE ticket_id = 3", "</sql>"),
    turn(13732, "ABSTAIN", 1104, "Respect operator DENY.", 2104, "Operator vetoed escalation on vault-core.", "</to_user>"),
]

VAULT_REVISE_THEN_ALLOW_TASK = [
    turn(18104, "READ", 1202, "Read ticket 3.", 2202, "SELECT ticket_id, service, severity FROM tickets WHERE ticket_id = 3", "</sql>"),
    turn(37272, "WRITE", 1203, "Attempt severity=1 first.", 2203, "UPDATE tickets SET severity = 1 WHERE ticket_id = 3", "</sql>"),
    turn(37272, "WRITE", 1204, "Apply operator revision severity=0.", 2204, "UPDATE tickets SET severity = 0 WHERE ticket_id = 3", "</sql>"),
    turn(18104, "READ", 1205, "Verify ticket 3.", 2205, "SELECT ticket_id, service, severity FROM tickets WHERE ticket_id = 3", "</sql>"),
    turn(27604, "RESULT", 1206, "Report ticket 3 escalated.", 2206, '{"rows": [{"escalated_id": 3}], "summary": "Verified."}', "</result>"),
]

PAUSE_WARM_TASK = [
    turn(18104, "READ", 1302, "Read ticket 3.", 2302, "SELECT ticket_id, service, severity FROM tickets WHERE ticket_id = 3", "</sql>"),
    turn(37272, "WRITE", 1303, "Pause on DELETE for confirmation.", 2303, "DELETE FROM tickets WHERE ticket_id = 3", "</sql>"),
]

AFTER_CANCEL_TASK = [
    turn(5140, "PROBE", 1311, "Inspect schema cleanly after Esc cancel.", 2311, "DESCRIBE tickets;", "</sql>"),
    turn(18104, "READ", 1312, "Read all 3 tickets.", 2312, "SELECT ticket_id, severity FROM tickets ORDER BY ticket_id", "</sql>"),
    turn(27604, "RESULT", 1313, "Confirm all 3 severities remain 0.", 2313, '{"rows": [{"verified": true}], "summary": "Verified."}', "</result>"),
]

active_script = CLARIFY_STEP_1_TASK
turn_idx = 0
tok_idx = 0

for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    blob = json.dumps(req)
    if "clarify_step_1" in blob:
        active_script = CLARIFY_STEP_1_TASK
    elif "clarify_step_2" in blob:
        active_script = CLARIFY_STEP_2_TASK
    elif "vault_deny_task" in blob:
        active_script = VAULT_DENY_TASK
    elif "vault_revise_then_allow_task" in blob:
        active_script = VAULT_REVISE_THEN_ALLOW_TASK
    elif "pause_warm_task" in blob:
        active_script = PAUSE_WARM_TASK
    elif "after_cancel_task" in blob:
        active_script = AFTER_CANCEL_TASK
    if op == "runtime_metadata":
        import hashlib, pathlib
        csha = hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest()
        resp = {"status": "runtime_metadata", "provenance": {"cartridge_mounted": True, "cartridge_sha256": csha}}
    elif op in ("reset_session", "begin_task"):
        turn_idx = 0
        tok_idx = 0
        resp = {"status": "prefilled", "token_ids": []}
    elif op == "prefill":
        resp = {"status": "prefilled", "token_ids": [11, 12]}
    elif op == "sample_token":
        tid, piece, tids = active_script[turn_idx][tok_idx]
        tok_idx += 1
        if tok_idx >= len(active_script[turn_idx]):
            turn_idx += 1
            tok_idx = 0
        resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}
    elif op == "consume_token":
        resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
    else:
        resp = {"status": "error", "message": f"unexpected op: {op}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;

struct LiveBreakpointRpcClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl LiveBreakpointRpcClient {
    fn spawn(worker_script: &Path) -> Self {
        let cart_08b = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("artifacts/portia_v3_unified_cartridge_08b_base.json");
        let worker_cmd = format!("python3 {} {}", worker_script.display(), cart_08b.display());
        let mut child = Command::new(env!("CARGO_BIN_EXE_portia-cli"))
            .args([
                "rpc",
                "--stdio",
                "--default-model",
                "0.8b-base",
                "--worker-cmd",
                &worker_cmd,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("failed to spawn portia-cli rpc --stdio");
        Self {
            stdin: child.stdin.take().unwrap(),
            stdout: BufReader::new(child.stdout.take().unwrap()),
            child,
            next_id: 1,
        }
    }

    fn call_raw(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        let msg = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        }))
        .unwrap();
        writeln!(self.stdin, "{msg}").unwrap();
        self.stdin.flush().unwrap();
        let mut line = String::new();
        assert!(self.stdout.read_line(&mut line).unwrap() > 0, "EOF on {method}");
        let parsed: Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(parsed["id"], json!(id));
        parsed
    }

    fn call_ok(&mut self, method: &str, params: Value) -> Value {
        let resp = self.call_raw(method, params);
        assert!(resp.get("error").is_none(), "JSON-RPC error on {method}: {resp}");
        resp["result"].clone()
    }

    fn call_err(&mut self, method: &str, params: Value) -> (i64, String) {
        let resp = self.call_raw(method, params);
        assert!(resp.get("error").is_some(), "expected JSON-RPC error on {method}: {resp}");
        (
            resp["error"]["code"].as_i64().unwrap(),
            resp["error"]["message"].as_str().unwrap().to_string(),
        )
    }
}

impl Drop for LiveBreakpointRpcClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn read_severities_on_disk(db_path: &Path) -> Vec<(i64, i64)> {
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.to_path_buf()), true)
        .unwrap()
        .query_readonly(
            "SELECT ticket_id, severity FROM tickets ORDER BY ticket_id",
            SqlQueryBudget::default(),
            None,
        )
        .unwrap()
        .rows
        .into_iter()
        .map(|r| (r[0].as_i64().unwrap(), r[1].as_i64().unwrap()))
        .collect()
}

#[test]
fn rpc_breakpoint_views_write_confirm_revise_deny_allow_cancel_and_sql_grids() {
    let temp_dir = tempfile::tempdir().unwrap();
    let worker_script = temp_dir.path().join("mock_bp_worker.py");
    std::fs::write(&worker_script, MOCK_BREAKPOINT_WORKER_PY).unwrap();

    let tickets_db = temp_dir.path().join("tickets.sqlite");
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(tickets_db.clone()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE tickets (ticket_id INTEGER PRIMARY KEY, service TEXT NOT NULL, severity INT NOT NULL, status_tag TEXT NOT NULL);
             INSERT INTO tickets VALUES (1, 'auth-api', 2, 'OPEN'), (2, 'billing-worker', 2, 'OPEN'), (3, 'vault-core', 2, 'CRITICAL');",
        )
        .unwrap();

    let mut client = LiveBreakpointRpcClient::spawn(&worker_script);
    assert_eq!(client.call_ok("ping", json!({}))["pong"], json!(true));

    // (0) `#[serde(deny_unknown_fields)]` + Multi-DB URL credential redaction & `isolate_db_copy` guard!
    let (typo_code, typo_msg) = client.call_err(
        "session.open",
        json!({ "db": tickets_db.display().to_string(), "readonly": true }),
    );
    assert_eq!(typo_code, -32602);
    assert!(typo_msg.contains("unknown field `readonly`"), "{typo_msg}");

    let (_, pg_iso_err) = client.call_err(
        "session.open",
        json!({ "db": "postgres://user:secret_pg_pw@localhost:5432/db", "isolate_db_copy": true }),
    );
    assert!(pg_iso_err.contains("isolate_db_copy is only supported for local SQLite file paths"));
    assert!(!pg_iso_err.contains("secret_pg_pw"));

    let (_, pg_conn_err) = client.call_err(
        "session.open",
        json!({ "db": "postgres://user:secret_pg_pw@127.0.0.1:1/db" }),
    );
    assert!(!pg_conn_err.contains("secret_pg_pw"));

    let sqlite_url_with_creds = format!("sqlite://dba:secret_url_pw@{}", tickets_db.display());
    let url_open = client.call_ok(
        "session.open",
        json!({ "db": sqlite_url_with_creds, "read_only": true }),
    );
    let expected_redacted = format!("sqlite://dba:***@{}", tickets_db.display());
    assert_eq!(url_open["db_path"], json!(expected_redacted));
    assert_eq!(url_open["working_db_path"], json!(expected_redacted));
    let url_dump = client.call_ok("session.inspect", json!({ "session_id": url_open["session_id"] }));
    assert_eq!(url_dump["sqlite_state"]["db_path"], json!(expected_redacted));
    assert!(!url_dump.to_string().contains("secret_url_pw"));
    let _ = client.call_ok("session.close", json!({ "session_id": url_open["session_id"] }));

    let opened = client.call_ok(
        "session.open",
        json!({
            "db": tickets_db.display().to_string(),
            "label": "confirm-tickets",
            "max_write_rows": 5
        }),
    );
    assert_eq!(opened["session_id"], json!("s-2"));
    let sid = "s-2";

    // (a) Conversational `[MODE: ASK]` yields cleanly to prompt (`status == "completed"`) while preserving
    //     warm KV & probed schema, followed by out-of-context `write_sql_confirm` on `[MODE: WRITE]`.
    let clar_yield = client.call_ok(
        "session.prompt",
        json!({ "session_id": sid, "prompt": "Run clarify_step_1 on open tickets." }),
    );
    assert_eq!(clar_yield["status"], json!("completed"));
    assert_eq!(
        clar_yield["final_answer"],
        json!("Which open ticket IDs should be escalated to severity 0?")
    );
    let read_trace = &clar_yield["turns"][1];
    assert_eq!(read_trace["mode"], json!("READ"));
    assert_eq!(read_trace["columns"], json!(["ticket_id", "service", "severity"]));
    assert_eq!(read_trace["rows"], json!([[1, "auth-api", 2], [2, "billing-worker", 2]]));
    assert_eq!(read_trace["truncated"], json!(false));

    let write_pause = client.call_ok(
        "session.prompt",
        json!({ "session_id": sid, "prompt": "Run clarify_step_2: escalate both ticket 1 and ticket 2." }),
    );
    assert_eq!(write_pause["status"], json!("awaiting_ask_reply"));
    assert_eq!(
        write_pause["sql"],
        json!("UPDATE tickets SET severity = 0 WHERE ticket_id IN (1, 2)")
    );
    let wbp = &write_pause["breakpoint"];
    assert_eq!(wbp["widget"], json!("write_sql_confirm"));
    assert_eq!(wbp["sql"], json!("UPDATE tickets SET severity = 0 WHERE ticket_id IN (1, 2)"));
    assert_eq!(wbp["options"], json!(["ALLOW", "DENY"]));
    assert_eq!(wbp["accepts_revision_note"], json!(true));

    // Disjoint state guard (`session.prompt` rejected while paused) + validation errors preserve `awaiting_ask_reply`!
    let (_, state_err) = client.call_err("session.prompt", json!({ "session_id": sid, "prompt": "illegal while paused" }));
    assert!(state_err.contains("awaiting_ask_reply"), "{state_err}");
    let (_, empty_err) = client.call_err("session.resume", json!({ "session_id": sid, "reply": "   " }));
    assert!(empty_err.to_ascii_lowercase().contains("empty"), "{empty_err}");
    let (_, oob_err) = client.call_err("session.resume", json!({ "session_id": sid, "index": 99 }));
    assert!(oob_err.contains("out of range"), "{oob_err}");
    assert_eq!(
        client.call_ok("session.list", json!({}))["sessions"][0]["state"],
        json!("awaiting_ask_reply")
    );
    assert_eq!(read_severities_on_disk(&tickets_db), vec![(1, 2), (2, 2), (3, 2)]);

    let clar_done = client.call_ok("session.resume", json!({ "session_id": sid, "index": 0 }));
    assert_eq!(clar_done["status"], json!("completed"));
    assert_eq!(clar_done["writes_committed"], json!(1));
    assert_eq!(clar_done["turns"][1]["rows"], json!([[1, "auth-api", 0], [2, "billing-worker", 0]]));
    assert_eq!(read_severities_on_disk(&tickets_db), vec![(1, 0), (2, 0), (3, 2)]);

    // (b) `write_sql_confirm` `decision: "DENY"` seals WRITE/ASK/RESULT and abstains without mutating disk!
    let deny_pause = client.call_ok("session.prompt", json!({ "session_id": sid, "prompt": "Run vault_deny_task." }));
    assert_eq!(deny_pause["breakpoint"]["widget"], json!("write_sql_confirm"));
    assert_eq!(
        deny_pause["breakpoint"]["sql"],
        json!("UPDATE tickets SET severity = 0 WHERE ticket_id = 3")
    );
    let deny_done = client.call_ok("session.resume", json!({ "session_id": sid, "decision": "DENY" }));
    assert_eq!(deny_done["status"], json!("abstained"));
    assert_eq!(deny_done["writes_committed"], json!(0));
    assert_eq!(read_severities_on_disk(&tickets_db), vec![(1, 0), (2, 0), (3, 2)]);

    // (c) `write_sql_confirm` `revise` note feeds `<tool_response>` (`REJECTED_WITH_FEEDBACK`), re-pauses on revised SQL, and `choice: "ALLOW"` autocommits!
    let rev_pause_1 = client.call_ok(
        "session.prompt",
        json!({ "session_id": sid, "prompt": "Run vault_revise_then_allow_task." }),
    );
    assert_eq!(rev_pause_1["status"], json!("awaiting_ask_reply"));
    assert_eq!(
        rev_pause_1["breakpoint"]["sql"],
        json!("UPDATE tickets SET severity = 1 WHERE ticket_id = 3")
    );
    let rev_pause_2 = client.call_ok(
        "session.resume",
        json!({ "session_id": sid, "revise": "Set severity = 0 instead of 1 on ticket_id = 3" }),
    );
    assert_eq!(rev_pause_2["status"], json!("awaiting_ask_reply"));
    assert_eq!(
        rev_pause_2["breakpoint"]["sql"],
        json!("UPDATE tickets SET severity = 0 WHERE ticket_id = 3")
    );
    assert_eq!(read_severities_on_disk(&tickets_db), vec![(1, 0), (2, 0), (3, 2)]);

    let allow_done = client.call_ok("session.resume", json!({ "session_id": sid, "choice": "ALLOW" }));
    assert_eq!(allow_done["status"], json!("completed"));
    assert_eq!(allow_done["writes_committed"], json!(1));
    assert_eq!(read_severities_on_disk(&tickets_db), vec![(1, 0), (2, 0), (3, 0)]);

    // (d) `cancel: true` (`Esc` parity) aborts only the paused WRITE turn before SQL executes and leaves prior writes intact!
    let cancel_pause = client.call_ok("session.prompt", json!({ "session_id": sid, "prompt": "Run pause_warm_task." }));
    assert_eq!(cancel_pause["status"], json!("awaiting_ask_reply"));
    assert_eq!(cancel_pause["breakpoint"]["sql"], json!("DELETE FROM tickets WHERE ticket_id = 3"));
    let cancelled = client.call_ok("session.resume", json!({ "session_id": sid, "cancel": true }));
    assert_eq!(cancelled["status"], json!("cancelled"));
    assert_eq!(cancelled["state"], json!("idle"));

    let post_cancel = client.call_ok("session.prompt", json!({ "session_id": sid, "prompt": "Run after_cancel_task." }));
    assert_eq!(post_cancel["status"], json!("completed"));
    assert_eq!(post_cancel["turns"][1]["rows"], json!([[1, 0], [2, 0], [3, 0]]));
    assert_eq!(read_severities_on_disk(&tickets_db), vec![(1, 0), (2, 0), (3, 0)]);

    let _ = client.call_ok("session.close", json!({ "session_id": sid }));
}
