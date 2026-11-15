//! End-to-end OS-pipe integration suite for `portia-cli mcp`: 6-tool surface, concurrent
//! stateful SQL subagents, `[MODE: ASK]` coroutine pause/resume, immediate SQLite autocommit
//! durability while subagents remain alive, WAL-safe `VACUUM INTO` sandbox isolation with
//! uncheckpointed `-wal` frames, and forensic `CartridgeBank` dumps.

use portia_sql::backend::SqlQueryBudget;
use portia_sql::{DbTarget, SqlxMultiDbBackend};
use serde_json::{json, Value};
use sqlx::sqlite::{SqliteConnectOptions, SqliteConnection};
use sqlx::{Connection as _, Executor as _};
use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

const MOCK_WORKER_PY: &str = r#"import json, sys

def turn(mode_tid, mode_str, plan_tid, plan, pay_tid, payload, close_tag):
    return [
        (mode_tid, f" {mode_str}", [mode_tid]),
        (60, "]", [60]),
        (plan_tid, f"{plan}\n", [plan_tid, 198]),
        (pay_tid, payload, [pay_tid]),
        (198, f"\n{close_tag}", [198, 523]),
    ]

WALLETS_TASK = [
    turn(5140, "PROBE", 1001, "Inspect wallets schema.", 2001, "DESCRIBE wallets;", "</sql>"),
    turn(18104, "READ", 1002, "Read Inanna wallet 101.", 2002, "SELECT wallet_id, holder, credits, policy FROM wallets WHERE wallet_id = 101", "</sql>"),
    turn(5574, "ASK", 1003, "Request Steward approval.", 2003, '{"select": "Approve +50 credits on locked wallet 101?", "options": ["ALLOW", "DENY"]}', "</to_user>"),
    turn(37272, "WRITE", 1004, "Apply approved +50 update.", 2004, "UPDATE wallets SET credits = credits + 50 WHERE wallet_id = 101", "</sql>"),
    turn(18104, "READ", 1005, "Verify wallet 101 balance.", 2005, "SELECT wallet_id, holder, credits, policy FROM wallets WHERE wallet_id = 101", "</sql>"),
    turn(27604, "RESULT", 1006, "Report 550 balance.", 2006, '{"wallet_id": 101, "credits": 550}', "</to_user>"),
]

INVENTORY_TASK = [
    turn(5140, "PROBE", 1101, "Inspect inventory.", 2101, "DESCRIBE inventory;", "</sql>"),
    turn(18104, "READ", 1102, "Read all WAL-cloned stock.", 2102, "SELECT item_id, sku, qty FROM inventory ORDER BY item_id", "</sql>"),
    turn(37272, "WRITE", 1103, "Restock +10 in sandbox.", 2103, "UPDATE inventory SET qty = qty + 10 WHERE item_id = 1", "</sql>"),
    turn(18104, "READ", 1104, "Verify stock.", 2104, "SELECT item_id, sku, qty FROM inventory ORDER BY item_id", "</sql>"),
    turn(27604, "RESULT", 1105, "Report sandbox stock.", 2105, '{"item_id": 1, "qty": 30}', "</to_user>"),
]

active_script = WALLETS_TASK
turn_idx = 0
tok_idx = 0

for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    blob = json.dumps(req)
    if "inventory" in blob:
        active_script = INVENTORY_TASK
    elif "wallets" in blob:
        active_script = WALLETS_TASK
    has_cap = bool(req.get("capture_layers")) or (req.get("capture_layer") is not None)
    if op in ("reset_session", "begin_task"):
        turn_idx = 0
        tok_idx = 0
        resp = {"status": "prefilled", "token_ids": []}
    elif op == "prefill":
        resp = {"status": "prefilled", "token_ids": [101, 102, 103]}
        if has_cap:
            resp["captured_pre_mlp"] = [3.0, 4.0]
    elif op == "sample_token":
        tid, piece, tids = active_script[turn_idx][tok_idx]
        tok_idx += 1
        if tok_idx >= len(active_script[turn_idx]):
            turn_idx += 1
            tok_idx = 0
        resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}
    elif op == "consume_token":
        resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
        if has_cap:
            resp["captured_pre_mlp"] = [3.0, 4.0]
    else:
        resp = {"status": "error", "message": f"unexpected op: {op}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;

struct LiveMcpClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl LiveMcpClient {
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

    fn send_notification(&mut self, method: &str, params: Value) {
        let msg = serde_json::to_string(&json!({ "jsonrpc": "2.0", "method": method, "params": params })).unwrap();
        writeln!(self.stdin, "{msg}").unwrap();
        self.stdin.flush().unwrap();
    }

    fn request_jsonl(&mut self, method: &str, params: Value) -> Value {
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

    fn request_content_length(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        let body = serde_json::to_string(&json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params })).unwrap();
        write!(self.stdin, "Content-Length: {}\r\n\r\n{}", body.len(), body).unwrap();
        self.stdin.flush().unwrap();
        let (mut hdr, mut sep) = (String::new(), String::new());
        self.stdout.read_line(&mut hdr).unwrap();
        let byte_len: usize = hdr.trim().strip_prefix("Content-Length:").unwrap().trim().parse().unwrap();
        self.stdout.read_line(&mut sep).unwrap();
        assert!(sep.trim().is_empty());
        let mut buf = vec![0u8; byte_len];
        self.stdout.read_exact(&mut buf).unwrap();
        let parsed: Value = serde_json::from_slice(&buf).unwrap();
        assert_eq!(parsed["id"], json!(id));
        parsed
    }

    fn call_tool_ok(&mut self, name: &str, arguments: Value) -> Value {
        let resp = self.request_jsonl("tools/call", json!({ "name": name, "arguments": arguments }));
        assert!(resp.get("error").is_none(), "JSON-RPC error on {name}: {resp}");
        assert_eq!(resp["result"]["isError"], json!(false), "tool error on {name}: {resp}");
        resp["result"]["structuredContent"].clone()
    }
}

impl Drop for LiveMcpClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn mcp_stdio_server_manages_concurrent_subagents_autocommit_wal_backup_and_forensics() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let temp_dir = tempfile::tempdir().unwrap();
    let worker_script = temp_dir.path().join("mock_mcp_worker.py");
    std::fs::write(&worker_script, MOCK_WORKER_PY).unwrap();

    let wallets_db = temp_dir.path().join("wallets.sqlite");
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(wallets_db.clone()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL, policy TEXT NOT NULL);
             INSERT INTO wallets VALUES (101, 'Inanna', 500, 'ASK');",
        )
        .unwrap();

    // Prepare a WAL-mode database with uncheckpointed `-wal` frames pinned by an active reader!
    let inventory_db = temp_dir.path().join("inventory.sqlite");
    let (writer_conn, pinned_reader) = rt.block_on(async {
        let opts = SqliteConnectOptions::new()
            .filename(&inventory_db)
            .create_if_missing(true);
        let mut writer = SqliteConnection::connect_with(&opts).await.unwrap();
        writer
            .execute(
                "PRAGMA journal_mode = WAL;
                 PRAGMA wal_autocheckpoint = 0;
                 CREATE TABLE inventory (item_id INTEGER PRIMARY KEY, sku TEXT NOT NULL, qty INT NOT NULL);
                 INSERT INTO inventory VALUES (1, 'relay-valve', 20);
                 PRAGMA wal_checkpoint(FULL);",
            )
            .await
            .unwrap();
        let mut reader = SqliteConnection::connect_with(&opts).await.unwrap();
        reader.execute("BEGIN DEFERRED;").await.unwrap();
        let pinned_count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM inventory")
            .fetch_one(&mut reader)
            .await
            .unwrap();
        assert_eq!(pinned_count, 1);
        writer
            .execute(
                "INSERT INTO inventory VALUES (2, 'deltanet-spool', 75), (3, 'bpe-prism', 42);",
            )
            .await
            .unwrap();
        (writer, reader)
    });
    let wal_path = temp_dir.path().join("inventory.sqlite-wal");
    assert!(
        std::fs::metadata(&wal_path).map(|m| m.len()).unwrap_or(0) > 0,
        "expected uncheckpointed WAL frames on disk"
    );

    let mut client = LiveMcpClient::spawn(&worker_script);

    // 1. Handshake + 6-tool catalog check (`undo_subagent` strictly absent!).
    let init = client.request_jsonl("initialize", json!({ "protocolVersion": "2025-03-26" }));
    assert_eq!(init["result"]["protocolVersion"], json!("2025-03-26"));
    client.send_notification("notifications/initialized", json!({}));
    assert_eq!(client.request_content_length("ping", json!({}))["result"], json!({}));

    let tools_resp = client.request_jsonl("tools/list", json!({}));
    let tool_names: BTreeSet<String> = tools_resp["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap().to_string())
        .collect();
    let expected: BTreeSet<String> = [
        "spawn_subagent",
        "message_subagent",
        "dump_context_window",
        "list_subagents",
        "reset_subagent",
        "kill_subagent",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(tool_names, expected, "MCP catalog must expose exact 6-tool surface");
    let removed_undo = client.request_jsonl("tools/call", json!({ "name": "undo_subagent", "arguments": { "agent_id": "agent-1" } }));
    assert!(removed_undo.get("error").is_some(), "undo_subagent must be rejected as unknown tool");

    // 2. Spawn `agent-1` (direct) and `agent-2` (`isolate_db_copy: true` via WAL-safe `VACUUM INTO`).
    let sub1 = client.call_tool_ok(
        "spawn_subagent",
        json!({
            "db": wallets_db.display().to_string(),
            "label": "steward-wallets",
            "steward_columns": ["policy"],
            "capture_layer": 22
        }),
    );
    assert_eq!(sub1["agent_id"], json!("agent-1"));

    let sub2 = client.call_tool_ok(
        "spawn_subagent",
        json!({
            "db": inventory_db.display().to_string(),
            "label": "sandbox-inventory",
            "isolate_db_copy": true
        }),
    );
    let sub2_working_path = PathBuf::from(sub2["working_db_path"].as_str().unwrap());
    assert!(sub2_working_path.exists() && sub2_working_path != inventory_db);
    let cloned_out = SqlxMultiDbBackend::open_with_mode(
        DbTarget::SqliteFile(sub2_working_path.clone()),
        true,
    )
    .unwrap()
    .query_readonly(
        "SELECT item_id, sku, qty FROM inventory ORDER BY item_id",
        SqlQueryBudget::default(),
        None,
    )
    .unwrap();
    let cloned_rows: Vec<(i64, String, i64)> = cloned_out
        .rows
        .into_iter()
        .map(|r| {
            (
                r[0].as_i64().unwrap(),
                r[1].as_str().unwrap().to_string(),
                r[2].as_i64().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        cloned_rows,
        vec![
            (1, "relay-valve".to_string(), 20),
            (2, "deltanet-spool".to_string(), 75),
            (3, "bpe-prism".to_string(), 42),
        ],
        "VACUUM INTO clone must capture 100% of uncheckpointed WAL frames"
    );
    drop(pinned_reader);
    drop(writer_conn);

    // 3. Pause `agent-1` at `[MODE: ASK]`, run `agent-2` concurrently in sandbox, resume `agent-1` -> immediate disk durability!
    let ask_pause = client.call_tool_ok(
        "message_subagent",
        json!({
            "agent_id": "agent-1",
            "message": "<schema>CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT, credits INT, policy TEXT);</schema>\nAdd 50 credits to Inanna's wallet 101."
        }),
    );
    assert_eq!(ask_pause["status"], json!("awaiting_ask_reply"));

    let agent2_done = client.call_tool_ok(
        "message_subagent",
        json!({ "agent_id": "agent-2", "message": "Restock 10 relay valves in sandbox." }),
    );
    assert_eq!(agent2_done["status"], json!("completed"));
    assert_eq!(agent2_done["turns"][1]["rows"].as_array().unwrap().len(), 3);
    let orig_inv_qty = SqlxMultiDbBackend::open_with_mode(
        DbTarget::SqliteFile(inventory_db.clone()),
        true,
    )
    .unwrap()
    .query_readonly(
        "SELECT qty FROM inventory WHERE item_id = 1",
        SqlQueryBudget::default(),
        None,
    )
    .unwrap()
    .rows[0][0]
        .as_i64()
        .unwrap();
    assert_eq!(orig_inv_qty, 20, "isolated sandbox must leave source inventory.sqlite untouched");

    let agent1_done = client.call_tool_ok(
        "message_subagent",
        json!({ "agent_id": "agent-1", "message": "ALLOW" }),
    );
    assert_eq!(agent1_done["status"], json!("completed"));
    assert_eq!(agent1_done["writes_committed"], json!(1));

    // CRITICAL DURABILITY CHECK: While `agent-1` is STILL ALIVE, an external SQLite connection sees `550` immediately & writes without lock contention!
    let ext_db =
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(wallets_db.clone()), false)
            .unwrap();
    let live_credits = ext_db
        .query_readonly(
            "SELECT credits FROM wallets WHERE wallet_id = 101",
            SqlQueryBudget::default(),
            None,
        )
        .unwrap()
        .rows[0][0]
        .as_i64()
        .unwrap();
    assert_eq!(live_credits, 550, "autocommitted write must be immediately visible on disk while subagent is alive");
    ext_db
        .execute_raw_setup("INSERT INTO wallets VALUES (102, 'Astra', 900, 'OPEN');")
        .expect("idle subagent must hold zero SQLite write locks");
    drop(ext_db);

    // 4. Forensic `dump_context_window`, `reset_subagent`, & `kill_subagent`.
    let dump = client.call_tool_ok(
        "dump_context_window",
        json!({ "agent_id": "agent-1", "include_token_ids": true, "include_captured_norms": true }),
    );
    assert!(dump["sqlite_state"].get("undo_depth").is_none());
    let mounted_banks: BTreeSet<String> = dump["spans"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["mounted_bank"].as_str().unwrap().to_string())
        .collect();
    for bank in [
        "Prefill:User",
        "Prefill:Schema",
        "Prefill:ToolObs",
        "OrientTrunk",
        "ModePayload:Probe",
        "ModePayload:Read",
        "ModePayload:Ask",
        "ModePayload:Write",
        "ModePayload:Result",
        "Base",
    ] {
        assert!(mounted_banks.contains(bank), "missing CartridgeBank {bank}");
    }
    assert_eq!(dump["spans"][0]["captured_pre_mlp_l2_norms"], json!([5.0]));

    let reset2 = client.call_tool_ok("reset_subagent", json!({ "agent_id": "agent-2" }));
    assert_eq!(reset2["total_tokens_in_kv"], json!(0));
    assert_eq!(client.call_tool_ok("kill_subagent", json!({ "agent_id": "agent-1" }))["status"], json!("killed"));
    assert_eq!(client.call_tool_ok("kill_subagent", json!({ "agent_id": "agent-2" }))["remaining_subagents"], json!(0));
    assert!(!sub2_working_path.exists(), "kill_subagent must remove isolated sandbox copy");
}
