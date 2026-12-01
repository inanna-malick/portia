//! End-to-end OS-pipe integration suite for `portia-cli rpc --stdio`: concurrent stateful SQL
//! sessions (`s-1`, `s-2`), `[MODE: ASK]` coroutine pause/resume, immediate SQLite autocommit
//! durability while sessions remain alive, WAL-safe `VACUUM INTO` sandbox isolation with
//! uncheckpointed `-wal` frames, and forensic `CartridgeBank` + L2-norm dumps.

use portia_sql::backend::SqlQueryBudget;
use portia_sql::{DbTarget, SqlxMultiDbBackend};
use serde_json::{json, Value};
use sqlx::sqlite::{SqliteConnectOptions, SqliteConnection};
use sqlx::{Connection as _, Executor as _};
use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

const MOCK_MULTI_WORKER_PY: &str = r#"import json, os, pathlib, sys

PID_LOG = os.environ.get("MOCK_WORKER_PID_LOG")
if PID_LOG:
    with pathlib.Path(PID_LOG).open("a") as f:
        f.write(f"{os.getpid()}\n")

def turn(mode_tid, mode_str, plan_tid, plan, pay_tid, payload, close_tag):
    return [(mode_tid, f" {mode_str}", [mode_tid]), (60, "]", [60]),
            (plan_tid, f"{plan}\n", [plan_tid, 198]), (pay_tid, payload, [pay_tid]),
            (198, f"\n{close_tag}", [198, 523])]

WALLETS_ASK_TASK = [
    turn(5140, "PROBE", 1001, "Inspect wallets schema.", 2001, "DESCRIBE wallets;", "</sql>"),
    turn(18104, "READ", 1002, "Read Inanna wallet 101.", 2002, "SELECT wallet_id, holder, credits FROM wallets WHERE wallet_id = 101", "</sql>"),
    turn(5574, "ASK", 1003, "Clarify credit increment.", 2003, "Should we add 50 credits to wallet 101?", "</to_user>"),
]

WALLETS_WRITE_TASK = [
    turn(37272, "WRITE", 1004, "Apply +50 update.", 2004, "UPDATE wallets SET credits = credits + 50 WHERE wallet_id = 101", "</sql>"),
    turn(18104, "READ", 1005, "Verify wallet 101 balance.", 2005, "SELECT wallet_id, holder, credits FROM wallets WHERE wallet_id = 101", "</sql>"),
    turn(27604, "RESULT", 1006, "Report 550 balance.", 2006, '{"rows": [{"wallet_id": 101, "credits": 550}], "summary": "Verified."}', "</result>"),
]

INVENTORY_TASK = [
    turn(5140, "PROBE", 1101, "Inspect inventory.", 2101, "DESCRIBE inventory;", "</sql>"),
    turn(18104, "READ", 1102, "Read all WAL-cloned stock.", 2102, "SELECT item_id, sku, qty FROM inventory ORDER BY item_id", "</sql>"),
    turn(37272, "WRITE", 1103, "Restock +10 in sandbox.", 2103, "UPDATE inventory SET qty = qty + 10 WHERE item_id = 1", "</sql>"),
    turn(18104, "READ", 1104, "Verify stock.", 2104, "SELECT item_id, sku, qty FROM inventory ORDER BY item_id", "</sql>"),
    turn(27604, "RESULT", 1105, "Report sandbox stock.", 2105, '{"rows": [{"item_id": 1, "qty": 30}], "summary": "Verified."}', "</result>"),
]

slots = {}

def slot_state(slot_id):
    if slot_id not in slots:
        slots[slot_id] = {"script": WALLETS_ASK_TASK, "turn_idx": 0, "tok_idx": 0, "tids": []}
    return slots[slot_id]

for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    slot_id = req.get("kv_slot") or "default"
    if op == "runtime_metadata":
        import hashlib, pathlib
        csha = hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest()
        all_banks = [
            "Prefill:User", "Prefill:Schema", "Prefill:ToolObs", "OrientTrunk",
            "ModePayload:Probe", "ModePayload:Read", "ModePayload:Ask",
            "ModePayload:Write", "ModePayload:Result",
        ]
        sys.stdout.write(json.dumps({"status": "runtime_metadata", "provenance": {"cartridge_mounted": True, "cartridge_sha256": csha}, "available_banks": all_banks}) + "\n")
        sys.stdout.flush()
        continue
    if op == "drop_kv_slot":
        existed = slots.pop(slot_id, None) is not None
        sys.stdout.write(json.dumps({"status": "kv_slot_dropped", "kv_slot": slot_id, "existed": existed}) + "\n")
        sys.stdout.flush()
        continue
    st = slot_state(slot_id)
    if op == "prefill" and req.get("bank") == "Prefill:User":
        blob = req["text"]
        if "inventory" in blob:
            st["script"] = INVENTORY_TASK
        elif "wallets_write" in blob:
            st["script"] = WALLETS_WRITE_TASK
        elif "wallets" in blob:
            st["script"] = WALLETS_ASK_TASK
    cap_layers = req.get("capture_layers") or []
    slot_base = 100 if slot_id == "s-1" else 500
    if op in ("reset_session", "begin_task"):
        st["turn_idx"] = st["tok_idx"] = 0
        if op == "reset_session":
            st["tids"] = []
        resp = {"status": "prefilled", "token_ids": []}
    elif op == "prefill":
        if req.get("reset_kv"):
            st["tids"] = []
        batch = [slot_base + 1, slot_base + 2, slot_base + 3]
        st["tids"].extend(batch)
        resp = {"status": "prefilled", "token_ids": batch}
        if cap_layers:
            resp["captured_layers"] = {str(l): {"pre_mlp": [3.0, 4.0]} for l in cap_layers}
    elif op == "sample_token":
        script = st["script"]
        t_i, k_i = st["turn_idx"], st["tok_idx"]
        tid, piece, tids = script[t_i][k_i]
        st["tok_idx"] = k_i + 1
        if st["tok_idx"] >= len(script[t_i]):
            st["turn_idx"], st["tok_idx"] = t_i + 1, 0
        resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}
    elif op == "consume_token":
        tid = int(req["token_id"])
        st["tids"].append(tid)
        resp = {"status": "consumed_token", "token_ids": [tid]}
        if cap_layers:
            resp["captured_layers"] = {str(l): {"pre_mlp": [3.0, 4.0]} for l in cap_layers}
    else:
        resp = {"status": "error", "message": f"unexpected op: {op}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;

struct LiveMultiRpcClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl LiveMultiRpcClient {
    fn spawn(worker_script: &Path, pid_log: &Path) -> Self {
        let cart_08b = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors().nth(3)
            .unwrap()
            .join("artifacts/portia_v3_unified_cartridge_08b_base.json");
        let worker_cmd = format!("python3 -u {} {}", worker_script.display(), cart_08b.display());
        let mut child = Command::new(env!("CARGO_BIN_EXE_portia-cli"))
            .args(["rpc", "--stdio", "--default-model", "0.8b-base", "--worker-cmd", &worker_cmd])
            .env("MOCK_WORKER_PID_LOG", pid_log)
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

    fn call_ok(&mut self, method: &str, params: Value) -> Value {
        let resp = self.request_jsonl(method, params);
        assert!(resp.get("error").is_none(), "JSON-RPC error on {method}: {resp}");
        resp["result"].clone()
    }
}

impl Drop for LiveMultiRpcClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn rpc_stdio_server_manages_concurrent_sessions_autocommit_wal_backup_and_forensics() {
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let temp_dir = tempfile::tempdir().unwrap();
    let worker_script = temp_dir.path().join("mock_rpc_worker.py");
    std::fs::write(&worker_script, MOCK_MULTI_WORKER_PY).unwrap();

    let wallets_db = temp_dir.path().join("wallets.sqlite");
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(wallets_db.clone()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT NOT NULL, credits INT NOT NULL);
             INSERT INTO wallets VALUES (101, 'Inanna', 500);",
        )
        .unwrap();

    let inventory_db = temp_dir.path().join("inventory.sqlite");
    let (writer_conn, pinned_reader) = rt.block_on(async {
        let opts = SqliteConnectOptions::new().filename(&inventory_db).create_if_missing(true);
        let mut writer = SqliteConnection::connect_with(&opts).await.unwrap();
        writer
            .execute(
                "PRAGMA journal_mode = WAL; PRAGMA wal_autocheckpoint = 0;
                 CREATE TABLE inventory (item_id INTEGER PRIMARY KEY, sku TEXT NOT NULL, qty INT NOT NULL);
                 INSERT INTO inventory VALUES (1, 'relay-valve', 20); PRAGMA wal_checkpoint(FULL);",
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
            .execute("INSERT INTO inventory VALUES (2, 'deltanet-spool', 75), (3, 'bpe-prism', 42);")
            .await
            .unwrap();
        (writer, reader)
    });
    let wal_path = temp_dir.path().join("inventory.sqlite-wal");
    assert!(std::fs::metadata(&wal_path).map(|m| m.len()).unwrap_or(0) > 0);

    let pid_log = temp_dir.path().join("worker_pids.log");
    let mut client = LiveMultiRpcClient::spawn(&worker_script, &pid_log);
    assert_eq!(client.call_ok("ping", json!({})), json!({ "pong": true }));
    assert_eq!(client.request_jsonl("session.nonexistent", json!({}))["error"]["code"], json!(-32601));

    let s1 = client.call_ok(
        "session.open",
        json!({
            "db": wallets_db.display().to_string(),
            "label": "wallets-live",
            "capture_layer": 22
        }),
    );
    assert_eq!(s1["session_id"], json!("s-1"));
    assert_eq!(s1["shared_worker_sessions"], json!(1));

    let s2 = client.call_ok(
        "session.open",
        json!({
            "db": inventory_db.display().to_string(),
            "label": "sandbox-inventory",
            "isolate_db_copy": true,
            "yolo": true
        }),
    );
    assert_eq!(s2["session_id"], json!("s-2"));
    assert_eq!(s2["shared_worker_sessions"], json!(2));
    let spawned_pids: Vec<String> = std::fs::read_to_string(&pid_log)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(spawned_pids.len(), 1, "s-1 and s-2 must share one Python worker OS process");
    let s2_working_path = PathBuf::from(s2["working_db_path"].as_str().unwrap());
    assert!(s2_working_path.exists() && s2_working_path != inventory_db);
    let cloned_rows: Vec<(i64, String, i64)> = SqlxMultiDbBackend::open_with_mode(
        DbTarget::SqliteFile(s2_working_path.clone()),
        true,
    )
    .unwrap()
    .query_readonly("SELECT item_id, sku, qty FROM inventory ORDER BY item_id", SqlQueryBudget::default(), None)
    .unwrap()
    .rows
    .into_iter()
    .map(|r| (r[0].as_i64().unwrap(), r[1].as_str().unwrap().to_string(), r[2].as_i64().unwrap()))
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
    assert_eq!(client.call_ok("session.list", json!({}))["count"], json!(2));

    let ask_yield = client.call_ok(
        "session.prompt",
        json!({
            "session_id": "s-1",
            "prompt": "<schema>CREATE TABLE wallets (wallet_id INTEGER PRIMARY KEY, holder TEXT, credits INT);</schema>\nAdd 50 credits to Inanna's wallet 101."
        }),
    );
    assert_eq!(ask_yield["status"], json!("completed"));
    assert_eq!(
        ask_yield["final_answer"],
        json!("Should we add 50 credits to wallet 101?")
    );

    // Follow-up user reply on warm `s-1` pauses on out-of-context `[MODE: WRITE]` confirmation while `s-2` runs concurrently!
    let s1_write_pause = client.call_ok(
        "session.prompt",
        json!({ "session_id": "s-1", "prompt": "wallets_write: Yes, add +50 credits to wallet 101." }),
    );
    assert_eq!(s1_write_pause["status"], json!("awaiting_ask_reply"));
    assert_eq!(s1_write_pause["breakpoint"]["widget"], json!("write_sql_confirm"));
    assert_eq!(
        s1_write_pause["breakpoint"]["sql"],
        json!("UPDATE wallets SET credits = credits + 50 WHERE wallet_id = 101")
    );

    let s2_done = client.call_ok(
        "session.prompt",
        json!({ "session_id": "s-2", "prompt": "Restock 10 relay valves in inventory sandbox." }),
    );
    assert_eq!(s2_done["status"], json!("completed"));
    assert_eq!(s2_done["turns"][1]["rows"].as_array().unwrap().len(), 3);
    let orig_inv_qty = SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(inventory_db), true)
        .unwrap()
        .query_readonly("SELECT qty FROM inventory WHERE item_id = 1", SqlQueryBudget::default(), None)
        .unwrap()
        .rows[0][0]
        .as_i64()
        .unwrap();
    assert_eq!(orig_inv_qty, 20);

    let s1_done = client.call_ok("session.resume", json!({ "session_id": "s-1", "decision": "ALLOW" }));
    assert_eq!(s1_done["status"], json!("completed"));
    assert_eq!(s1_done["writes_committed"], json!(1));
    assert_eq!(s1_done["turns"][2]["mode"], json!("RESULT"));

    let ext_db = SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(wallets_db), false).unwrap();
    let live_credits = ext_db
        .query_readonly("SELECT credits FROM wallets WHERE wallet_id = 101", SqlQueryBudget::default(), None)
        .unwrap()
        .rows[0][0]
        .as_i64()
        .unwrap();
    assert_eq!(live_credits, 550);
    ext_db
        .execute_raw_setup("INSERT INTO wallets VALUES (102, 'Astra', 900);")
        .expect("idle session must hold zero SQLite write locks");
    drop(ext_db);

    let dump = client.call_ok(
        "session.inspect",
        json!({ "session_id": "s-1", "include_token_ids": true, "include_captured_norms": true }),
    );
    let mounted_banks: BTreeSet<String> = dump["spans"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["mounted_bank"].as_str().unwrap().to_string())
        .collect();
    for bank in [
        "Prefill:User",
        "Prefill:ToolObs",
        "OrientTrunk",
        "ModePayload:Probe",
        "ModePayload:Read",
        "ModePayload:Ask",
        "ModePayload:Write",
        "ModePayload:Result",
        "Base",
    ] {
        assert!(mounted_banks.contains(bank), "missing CartridgeBank {bank}: {mounted_banks:?}");
    }
    // Literal schema markup in an operator message must retain user provenance.
    assert!(!mounted_banks.contains("Prefill:Schema"));
    assert!(dump["spans"].as_array().unwrap().iter().any(|span|
        span["mounted_bank"] == "Prefill:User"
            && span["raw_text"].as_str().is_some_and(|text| text.contains("<schema>CREATE TABLE wallets"))));
    assert_eq!(dump["spans"][0]["captured_pre_mlp_l2_norms"], json!([5.0]));
    assert_eq!(dump["spans"][0]["token_ids"], json!([101, 102, 103]));
    let dump2 = client.call_ok(
        "session.inspect",
        json!({ "session_id": "s-2", "include_token_ids": true, "include_captured_norms": true }),
    );
    assert_eq!(dump2["spans"][0]["token_ids"], json!([501, 502, 503]));
    assert_eq!(dump2["spans"][0]["captured_pre_mlp_l2_norms"], json!([]));

    let s2_ground_truth = client.call_ok(
        "session.query",
        json!({ "session_id": "s-2", "sql": "SELECT item_id, qty FROM inventory WHERE item_id = 1" }),
    );
    assert_eq!(s2_ground_truth["rows"], json!([[1, 30]]));

    let reset2 = client.call_ok("session.reset", json!({ "session_id": "s-2" }));
    assert_eq!(reset2["total_tokens_in_kv"], json!(0));
    assert_eq!(client.call_ok("session.close", json!({ "session_id": "s-1" }))["status"], json!("closed"));
    assert_eq!(client.call_ok("session.close", json!({ "session_id": "s-2" }))["remaining_sessions"], json!(0));
    assert!(!s2_working_path.exists(), "session.close must remove isolated sandbox copy");
}
