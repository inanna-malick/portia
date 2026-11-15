//! End-to-end OS-pipe integration suite for `portia-cli mcp` structured `StewardDock` GUI JSON
//! forms (`permission_buttons`, `multi_select_checkboxes`, `context_hint`), `selected_indices` /
//! `decision` validation & retry, `cancel: true` (`Esc` parity), immediate SQLite autocommit
//! durability, and native SQL result grids.

use portia_sql::backend::SqlQueryBudget;
use portia_sql::{DbTarget, SqlxMultiDbBackend};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

const MOCK_GUI_WORKER_PY: &str = r#"import json, sys

def turn(mode_tid, mode_str, plan_tid, plan, pay_tid, payload, close_tag):
    return [
        (mode_tid, f" {mode_str}", [mode_tid]),
        (60, "]", [60]),
        (plan_tid, f"{plan}\n", [plan_tid, 198]),
        (pay_tid, payload, [pay_tid]),
        (198, f"\n{close_tag}", [198, 523]),
    ]

MULTI_SELECT_TASK = [
    turn(5140, "PROBE", 1001, "Inspect tickets schema.", 2001, "DESCRIBE tickets;", "</sql>"),
    turn(18104, "READ", 1002, "Read open tickets.", 2002, "SELECT ticket_id, service, severity FROM tickets WHERE policy = 'OPEN' ORDER BY ticket_id", "</sql>"),
    turn(5574, "ASK", 1003, "Disambiguate target services.", 2003, '{"multiselect": "Which services should be escalated to severity 0?", "options": ["ticket_id=1 · auth-api", "ticket_id=2 · billing-worker", "None of the above — enter custom filter"]}', "</to_user>"),
    turn(37272, "WRITE", 1004, "Escalate selected tickets 1 and 2.", 2004, "UPDATE tickets SET severity = 0 WHERE ticket_id IN (1, 2)", "</sql>"),
    turn(18104, "READ", 1005, "Verify escalated tickets.", 2005, "SELECT ticket_id, service, severity FROM tickets WHERE ticket_id IN (1, 2) ORDER BY ticket_id", "</sql>"),
    turn(27604, "RESULT", 1006, "Report escalated services.", 2006, '{"escalated_ids": [1, 2]}', "</to_user>"),
]

VAULT_DENY_TASK = [
    turn(18104, "READ", 1102, "Read locked ticket 3.", 2102, "SELECT ticket_id, service, severity, policy FROM tickets WHERE ticket_id = 3", "</sql>"),
    turn(5574, "ASK", 1103, "Request Steward permission for ticket 3.", 2103, '{"select": "Approve severity=0 escalation on vault-core?", "options": ["ALLOW", "DENY"]}', "</to_user>"),
    turn(13732, "ABSTAIN", 1104, "Respect Steward DENY.", 2104, "Steward denied escalation on vault-core.", "</to_user>"),
]

VAULT_ALLOW_TASK = [
    turn(18104, "READ", 1202, "Read locked ticket 3.", 2202, "SELECT ticket_id, service, severity, policy FROM tickets WHERE ticket_id = 3", "</sql>"),
    turn(5574, "ASK", 1203, "Request Steward permission for ticket 3.", 2203, '{"select": "Approve severity=0 escalation on vault-core?", "options": ["ALLOW", "DENY"]}', "</to_user>"),
    turn(37272, "WRITE", 1204, "Escalate vault-core after ALLOW.", 2204, "UPDATE tickets SET severity = 0 WHERE ticket_id = 3", "</sql>"),
    turn(18104, "READ", 1205, "Verify ticket 3.", 2205, "SELECT ticket_id, service, severity FROM tickets WHERE ticket_id = 3", "</sql>"),
    turn(27604, "RESULT", 1206, "Report ticket 3 escalated.", 2206, '{"escalated_ids": [3]}', "</to_user>"),
]

PAUSE_WARM_TASK = [
    turn(18104, "READ", 1302, "Read locked ticket 3.", 2302, "SELECT ticket_id, service, severity, policy FROM tickets WHERE ticket_id = 3", "</sql>"),
    turn(5574, "ASK", 1303, "Pause for Steward permission.", 2303, '{"select": "Delete vault-core ticket 3?", "options": ["ALLOW", "DENY"]}', "</to_user>"),
]

AFTER_CANCEL_TASK = [
    turn(5140, "PROBE", 1311, "Inspect schema cleanly after Esc cancel.", 2311, "DESCRIBE tickets;", "</sql>"),
    turn(18104, "READ", 1312, "Read all 3 tickets.", 2312, "SELECT ticket_id, severity FROM tickets ORDER BY ticket_id", "</sql>"),
    turn(27604, "RESULT", 1313, "Confirm all 3 severities remain 0.", 2313, '{"verified": true}', "</to_user>"),
]

active_script = MULTI_SELECT_TASK
turn_idx = 0
tok_idx = 0

for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    blob = json.dumps(req)
    if "multi_select_task" in blob:
        active_script = MULTI_SELECT_TASK
    elif "vault_deny_task" in blob:
        active_script = VAULT_DENY_TASK
    elif "vault_allow_task" in blob:
        active_script = VAULT_ALLOW_TASK
    elif "pause_warm_task" in blob:
        active_script = PAUSE_WARM_TASK
    elif "after_cancel_task" in blob:
        active_script = AFTER_CANCEL_TASK
    if op in ("reset_session", "begin_task"):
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

struct LiveGuiMcpClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl LiveGuiMcpClient {
    fn spawn(worker_script: &Path) -> Self {
        let worker_cmd = format!("python3 {}", worker_script.display());
        let mut child = Command::new(env!("CARGO_BIN_EXE_portia-cli"))
            .args(["mcp", "--default-model", "0.8b-base", "--worker-cmd", &worker_cmd])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("failed to spawn portia-cli mcp");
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
        let msg = serde_json::to_string(&json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params })).unwrap();
        writeln!(self.stdin, "{msg}").unwrap();
        self.stdin.flush().unwrap();
        let mut line = String::new();
        assert!(self.stdout.read_line(&mut line).unwrap() > 0, "EOF on {method}");
        let parsed: Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(parsed["id"], json!(id));
        parsed
    }

    fn call_tool_ok(&mut self, name: &str, arguments: Value) -> Value {
        let resp = self.call_raw("tools/call", json!({ "name": name, "arguments": arguments }));
        assert!(resp.get("error").is_none(), "JSON-RPC error on {name}: {resp}");
        assert_eq!(resp["result"]["isError"], json!(false), "unexpected tool error on {name}: {resp}");
        resp["result"]["structuredContent"].clone()
    }

    fn call_tool_err(&mut self, name: &str, arguments: Value) -> String {
        let resp = self.call_raw("tools/call", json!({ "name": name, "arguments": arguments }));
        assert!(resp.get("error").is_none(), "expected domain tool error, got RPC error: {resp}");
        assert_eq!(resp["result"]["isError"], json!(true), "expected isError=true on {name}: {resp}");
        resp["result"]["structuredContent"]["error"]
            .as_str()
            .unwrap()
            .to_string()
    }
}

impl Drop for LiveGuiMcpClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn read_severities_on_disk(db_path: &Path) -> Vec<(i64, i64)> {
    let db =
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.to_path_buf()), true)
            .unwrap();
    let out = db
        .query_readonly(
            "SELECT ticket_id, severity FROM tickets ORDER BY ticket_id",
            SqlQueryBudget::default(),
            None,
        )
        .unwrap();
    out.rows
        .into_iter()
        .map(|r| (r[0].as_i64().unwrap(), r[1].as_i64().unwrap()))
        .collect()
}

#[test]
fn mcp_steward_dock_gui_json_multiselect_validation_decisions_cancel_and_sql_grids() {
    let temp_dir = tempfile::tempdir().unwrap();
    let worker_script = temp_dir.path().join("mock_gui_worker.py");
    std::fs::write(&worker_script, MOCK_GUI_WORKER_PY).unwrap();

    let tickets_db = temp_dir.path().join("tickets.sqlite");
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(tickets_db.clone()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE tickets (ticket_id INTEGER PRIMARY KEY, service TEXT NOT NULL, severity INT NOT NULL, policy TEXT NOT NULL);
             INSERT INTO tickets VALUES (1, 'auth-api', 2, 'OPEN'), (2, 'billing-worker', 2, 'OPEN'), (3, 'vault-core', 2, 'ASK');",
        )
        .unwrap();

    let mut client = LiveGuiMcpClient::spawn(&worker_script);
    let _ = client.call_raw("initialize", json!({ "protocolVersion": "2025-03-26" }));

    // (0) `#[serde(deny_unknown_fields)]` + Multi-DB URL credential redaction & `isolate_db_copy` guard!
    let typo_ro = client.call_raw(
        "tools/call",
        json!({
            "name": "spawn_subagent",
            "arguments": { "db": tickets_db.display().to_string(), "readonly": true }
        }),
    );
    assert_eq!(typo_ro["error"]["code"], json!(-32602), "misspelled 'readonly' must fail with -32602: {typo_ro}");
    assert!(typo_ro["error"]["message"].as_str().unwrap().contains("unknown field `readonly`"));

    let pg_iso_err = client.call_tool_err(
        "spawn_subagent",
        json!({ "db": "postgres://user:secret_pg_pw@localhost:5432/db", "isolate_db_copy": true }),
    );
    assert!(pg_iso_err.contains("isolate_db_copy is only supported for local SQLite file paths"));
    assert!(!pg_iso_err.contains("secret_pg_pw"), "must never leak password: {pg_iso_err}");

    let pg_conn_err = client.call_tool_err(
        "spawn_subagent",
        json!({ "db": "postgres://user:secret_pg_pw@127.0.0.1:1/db" }),
    );
    assert!(!pg_conn_err.contains("secret_pg_pw"), "error must redact password: {pg_conn_err}");

    let sqlite_url_with_creds = format!("sqlite://dba:secret_url_pw@{}", tickets_db.display());
    let url_spawn = client.call_tool_ok(
        "spawn_subagent",
        json!({ "db": sqlite_url_with_creds, "read_only": true }),
    );
    let expected_redacted = format!("sqlite://dba:***@{}", tickets_db.display());
    assert_eq!(url_spawn["db_path"], json!(expected_redacted));
    assert_eq!(url_spawn["working_db_path"], json!(expected_redacted));
    let url_dump = client.call_tool_ok("dump_context_window", json!({ "agent_id": url_spawn["agent_id"] }));
    assert_eq!(url_dump["sqlite_state"]["db_path"], json!(expected_redacted));
    assert!(!url_dump.to_string().contains("secret_url_pw"));
    let _ = client.call_tool_ok("kill_subagent", json!({ "agent_id": url_spawn["agent_id"] }));

    let spawned = client.call_tool_ok(
        "spawn_subagent",
        json!({
            "db": tickets_db.display().to_string(),
            "label": "steward-tickets",
            "steward_columns": ["policy"],
            "disambiguate_candidates": true
        }),
    );
    assert_eq!(spawned["agent_id"], json!("agent-2"));
    let aid = "agent-2";

    // (a) & (e): MultiSelect `gui_form` JSON + `context_hint` + native SQL `columns`/`rows`/`truncated` in `sql_trace`.
    let ms_pause = client.call_tool_ok(
        "message_subagent",
        json!({ "agent_id": aid, "message": "Run multi_select_task on open tickets." }),
    );
    assert_eq!(ms_pause["status"], json!("awaiting_ask_reply"));
    assert_eq!(ms_pause["ask"]["interaction_mode"], json!("multi_select"));
    let ctx_hint = ms_pause["ask"]["context_hint"].as_str().unwrap();
    assert!(ctx_hint.contains("policy_cols=[policy]") && ctx_hint.contains("candidate_rows="));

    let gui = &ms_pause["ask"]["gui_form"];
    assert_eq!(gui["widget"], json!("multi_select_checkboxes"));
    assert_eq!(gui["allow_multiple"], json!(true));
    assert_eq!(gui["allow_custom_text"], json!(true));
    let opts = gui["options"].as_array().unwrap();
    assert_eq!(opts.len(), 3);
    assert_eq!(opts[0]["is_custom_escape"], json!(false));
    assert_eq!(opts[2]["is_custom_escape"], json!(true));

    let read_trace = &ms_pause["sql_trace"][1];
    assert_eq!(read_trace["mode"], json!("READ"));
    assert_eq!(read_trace["columns"], json!(["ticket_id", "service", "severity"]));
    assert_eq!(read_trace["rows"], json!([[1, "auth-api", 2], [2, "billing-worker", 2]]));
    assert_eq!(read_trace["truncated"], json!(false));

    // (b): Out-of-range `selected_indices` & bare escape option preserve `awaiting_ask_reply`; retry `[0, 1]` succeeds!
    let oob_err = client.call_tool_err(
        "message_subagent",
        json!({ "agent_id": aid, "selected_indices": [99] }),
    );
    assert!(oob_err.contains("out of range"), "unexpected error: {oob_err}");
    let esc_err = client.call_tool_err(
        "message_subagent",
        json!({ "agent_id": aid, "selected_indices": [2] }),
    );
    assert!(esc_err.contains("escape option"), "unexpected error: {esc_err}");
    assert_eq!(
        client.call_tool_ok("list_subagents", json!({}))["subagents"][0]["state"],
        json!("awaiting_ask_reply")
    );

    let ms_done = client.call_tool_ok(
        "message_subagent",
        json!({ "agent_id": aid, "selected_indices": [0, 1] }),
    );
    assert_eq!(ms_done["status"], json!("completed"));
    assert_eq!(ms_done["writes_committed"], json!(1));
    assert!(ms_done.get("undo_depth").is_none());
    assert_eq!(ms_done["turns"][4]["rows"], json!([[1, "auth-api", 0], [2, "billing-worker", 0]]));
    // Immediately durable on disk while subagent is alive:
    assert_eq!(read_severities_on_disk(&tickets_db), vec![(1, 0), (2, 0), (3, 2)]);

    // (c): Steward `permission_buttons` `decision: "DENY"` (abstains) then `decision: "ALLOW"` (autocommits immediately).
    let deny_pause = client.call_tool_ok(
        "message_subagent",
        json!({ "agent_id": aid, "message": "Run vault_deny_task." }),
    );
    assert_eq!(deny_pause["ask"]["gui_form"]["widget"], json!("permission_buttons"));
    assert_eq!(deny_pause["ask"]["gui_form"]["allow_multiple"], json!(false));
    let deny_done = client.call_tool_ok(
        "message_subagent",
        json!({ "agent_id": aid, "decision": "DENY" }),
    );
    assert_eq!(deny_done["status"], json!("abstained"));
    assert_eq!(read_severities_on_disk(&tickets_db), vec![(1, 0), (2, 0), (3, 2)]);

    let allow_pause = client.call_tool_ok(
        "message_subagent",
        json!({ "agent_id": aid, "message": "Run vault_allow_task." }),
    );
    assert_eq!(allow_pause["status"], json!("awaiting_ask_reply"));
    let allow_done = client.call_tool_ok(
        "message_subagent",
        json!({ "agent_id": aid, "decision": "ALLOW" }),
    );
    assert_eq!(allow_done["status"], json!("completed"));
    assert_eq!(read_severities_on_disk(&tickets_db), vec![(1, 0), (2, 0), (3, 0)]);

    // (d): `cancel: true` (`Esc` parity) aborts only the paused turn, resets KV, and leaves autocommitted writes intact!
    let cancel_pause = client.call_tool_ok(
        "message_subagent",
        json!({ "agent_id": aid, "message": "Run pause_warm_task before Esc cancel." }),
    );
    assert_eq!(cancel_pause["status"], json!("awaiting_ask_reply"));
    let cancelled = client.call_tool_ok(
        "message_subagent",
        json!({ "agent_id": aid, "cancel": true }),
    );
    assert_eq!(cancelled["status"], json!("cancelled"));
    assert_eq!(cancelled["state"], json!("idle"));
    assert!(cancelled.get("undo_depth").is_none());

    let post_cancel = client.call_tool_ok(
        "message_subagent",
        json!({ "agent_id": aid, "message": "Run after_cancel_task." }),
    );
    assert_eq!(post_cancel["status"], json!("completed"));
    assert_eq!(post_cancel["turns"][1]["rows"], json!([[1, 0], [2, 0], [3, 0]]));
    assert_eq!(read_severities_on_disk(&tickets_db), vec![(1, 0), (2, 0), (3, 0)]);

    let _ = client.call_tool_ok("kill_subagent", json!({ "agent_id": aid }));
}
