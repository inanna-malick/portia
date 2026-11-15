//! Real-World Gnarly SQLite Integration Suite (`workmanlike_real_sqlite_suite`, `<= 350` LOC).
//!
//! Exercises `portia-sql` (`compile_sqlite_lark_grammar_for_schemas`, `discover_schemas_metadata`,
//! `parse_read_or_probe_tables`, `parse_single_write_target_table`, `validate_completed_sql_against_schemas`)
//! AND live `portia-cli` (`inspect` + `mcp` subagents + `dump_context_window` `<tool_response>` wire
//! chunks) against real on-disk `.sqlite` files (`2,500` rows, `32 KB` UTF-8 cells, `8 KB` + `16 B`
//! `BLOB`s, reserved/hyphen/space identifiers, `WITHOUT ROWID`, untyped columns, `VIEW`s, `0`-table
//! files, and concurrent WAL writer locks cleared via `busy_timeout(5000ms)`).

use portia_core::{GrammarCartridgeSpec, Mode};
use portia_sql::backend::SqlQueryBudget;
use portia_sql::schema_normalizer::render_canonical_table_ddl;
use portia_sql::{
    compile_sqlite_lark_grammar_for_schemas, parse_read_or_probe_tables,
    parse_single_write_target_table, validate_completed_sql_against_schemas, DbTarget,
    SqlxMultiDbBackend,
};
use serde_json::{json, Value};
use sqlx::sqlite::{SqliteConnectOptions, SqliteConnection};
use sqlx::{Connection as _, Executor as _};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Barrier};
use std::time::Duration;

const MOCK_GNARLY_WORKER_PY: &str = r#"import json, sys

def turn(mode_tid, mode_str, plan_tid, plan, pay_tid, payload, close_tag):
    return [(mode_tid, f" {mode_str}", [mode_tid]), (60, "]", [60]),
            (plan_tid, f"{plan}\n", [plan_tid, 198]), (pay_tid, payload, [pay_tid]),
            (198, f"\n{close_tag}", [198, 523])]

SCRIPTS = {
    "RUN_BIG_SCAN": [
        turn(5140, "PROBE", 1001, "Probe big_events.", 2001, "DESCRIBE big_events;", "</sql>"),
        turn(18104, "READ", 1002, "Scan all 2500 rows.", 2002, "SELECT event_id, note_utf8, uuid_blob, raw_blob FROM big_events ORDER BY event_id", "</sql>"),
        turn(27604, "RESULT", 1003, "Report truncated scan.", 2003, "Observed 2500 events cleanly.", "</to_user>"),
    ],
    "RUN_GNARLY_SCHEMA": [
        turn(5140, "PROBE", 1101, "Probe reserved order table.", 2101, 'DESCRIBE "order";', "</sql>"),
        turn(5140, "PROBE", 1109, "Attempt forbidden FK disable pragma.", 2109, "PRAGMA foreign_keys = OFF", "</sql>"),
        turn(5140, "PROBE", 1102, "Probe untyped loose table.", 2102, "DESCRIBE loose;", "</sql>"),
        turn(5140, "PROBE", 1103, "Probe SQLite view.", 2103, "DESCRIBE v_order_digest;", "</sql>"),
        turn(18104, "READ", 1104, "Read view cols.", 2104, 'SELECT "index", "user-id", "first name", key FROM v_order_digest', "</sql>"),
        turn(18104, "READ", 1105, "Read 0-row untyped result.", 2105, "SELECT x, y FROM loose WHERE x = 'nonexistent'", "</sql>"),
        turn(37272, "WRITE", 1106, "Update reserved order table.", 2106, 'UPDATE "order" SET "transaction" = \'settled\' WHERE "user-id" = \'usr-7\'', "</sql>"),
        turn(27604, "RESULT", 1107, "Report gnarly schema result.", 2107, "Updated order usr-7.", "</to_user>"),
    ],
    "RUN_EMPTY_DB": [
        turn(5140, "PROBE", 1201, "Discover empty catalog.", 2201, "SHOW TABLES;", "</sql>"),
        turn(27604, "RESULT", 1202, "Report 0 tables.", 2202, "Database has zero tables.", "</to_user>"),
    ],
    "RUN_WAL_LOCK": [
        turn(5140, "PROBE", 1301, "Probe wal_ledger.", 2301, "DESCRIBE wal_ledger;", "</sql>"),
        turn(37272, "WRITE", 1302, "Insert after concurrent WAL lock.", 2302, "INSERT INTO wal_ledger VALUES (2, 'subagent-write')", "</sql>"),
        turn(27604, "RESULT", 1303, "Report WAL write.", 2303, "Committed row 2.", "</to_user>"),
    ],
}

active = SCRIPTS["RUN_BIG_SCAN"]
t_idx, k_idx = 0, 0
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op, blob = req.get("op"), json.dumps(req)
    for key, script in SCRIPTS.items():
        if key in blob:
            active = script
    if op in ("reset_session", "begin_task"):
        t_idx, k_idx = 0, 0
        resp = {"status": "prefilled", "token_ids": []}
    elif op == "prefill":
        resp = {"status": "prefilled", "token_ids": [11, 12]}
    elif op == "sample_token":
        tid, piece, tids = active[t_idx][k_idx]
        k_idx += 1
        if k_idx >= len(active[t_idx]):
            t_idx, k_idx = t_idx + 1, 0
        resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}
    elif op == "consume_token":
        resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
    else:
        resp = {"status": "error", "message": f"unexpected op {op}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;

struct McpHarness {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl McpHarness {
    fn spawn(worker_py: &Path) -> Self {
        let worker_cmd = format!("python3 {}", worker_py.display());
        let mut child = Command::new(env!("CARGO_BIN_EXE_portia-cli"))
            .args(["mcp", "--default-model", "0.8b-base", "--worker-cmd", &worker_cmd])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn portia-cli mcp");
        let mut h = Self {
            stdin: child.stdin.take().unwrap(),
            stdout: BufReader::new(child.stdout.take().unwrap()),
            child,
            next_id: 1,
        };
        let init = h.rpc("initialize", json!({ "protocolVersion": "2025-03-26" }));
        assert_eq!(init["result"]["protocolVersion"], json!("2025-03-26"));
        writeln!(h.stdin, "{}", json!({ "jsonrpc": "2.0", "method": "notifications/initialized", "params": {} })).unwrap();
        h.stdin.flush().unwrap();
        h
    }

    fn rpc(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        writeln!(self.stdin, "{}", json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params })).unwrap();
        self.stdin.flush().unwrap();
        let mut line = String::new();
        assert!(self.stdout.read_line(&mut line).unwrap() > 0, "EOF on {method}");
        serde_json::from_str(line.trim()).unwrap()
    }

    fn tool(&mut self, name: &str, arguments: Value) -> Value {
        let resp = self.rpc("tools/call", json!({ "name": name, "arguments": arguments }));
        assert!(resp.get("error").is_none(), "JSON-RPC error on {name}: {resp}");
        assert_eq!(resp["result"]["isError"], json!(false), "tool error on {name}: {resp}");
        resp["result"]["structuredContent"].clone()
    }
}

impl Drop for McpHarness {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn extract_tool_response_jsons(raw_ctx: &str) -> Vec<Value> {
    raw_ctx
        .split("<tool_response>\n")
        .skip(1)
        .map(|seg| serde_json::from_str(seg.split("\n</tool_response>").next().unwrap()).unwrap())
        .collect()
}

fn hex_literal(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(3 + bytes.len() * 2);
    s.push_str("X'");
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s.push('\'');
    s
}

#[test]
fn big_2500_rows_32kb_utf8_and_8kb_blob_stay_bounded_in_mcp_context_window() {
    let tmp = tempfile::tempdir().unwrap();
    let worker_py = tmp.path().join("mock_worker.py");
    std::fs::write(&worker_py, MOCK_GNARLY_WORKER_PY).unwrap();
    let db_path = tmp.path().join("big_events.sqlite");

    {
        let huge_note = format!("{}🦀{}", "x".repeat(511), "y".repeat(32_768));
        let uuid_hex = hex_literal(&[0xca, 0xfe, 0xba, 0xbe, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
        let raw_8k: Vec<u8> = (0..8192).map(|i| ((i * 131 + 0xfe) & 0xff) as u8).collect();
        let raw_8k_hex = hex_literal(&raw_8k);
        let mut setup = String::with_capacity(220_000);
        setup.push_str("CREATE TABLE big_events (event_id INTEGER PRIMARY KEY, note_utf8 TEXT, uuid_blob BLOB, raw_blob BLOB); BEGIN; ");
        let _ = write!(
            setup,
            "INSERT INTO big_events VALUES (1, '{huge_note}', {uuid_hex}, {raw_8k_hex}); "
        );
        for id in 2..=2500i64 {
            let _ = write!(
                setup,
                "INSERT INTO big_events VALUES ({id}, 'steady-row', {uuid_hex}, X''); "
            );
        }
        setup.push_str("COMMIT;");
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), false)
            .unwrap()
            .execute_raw_setup(&setup)
            .unwrap();
    }

    let mut mcp = McpHarness::spawn(&worker_py);
    let spawned = mcp.tool("spawn_subagent", json!({ "db": db_path.display().to_string() }));
    let agent_id = spawned["agent_id"].as_str().unwrap().to_string();
    let done = mcp.tool(
        "message_subagent",
        json!({ "agent_id": agent_id, "message": "RUN_BIG_SCAN: summarize big_events." }),
    );
    assert_eq!(done["status"], json!("completed"));

    let dump = mcp.tool("dump_context_window", json!({ "agent_id": agent_id }));
    let raw_ctx = dump["concatenated_raw_context"].as_str().unwrap();
    assert!(raw_ctx.len() < 48_000, "context window exploded: {} bytes", raw_ctx.len());

    let tool_jsons = extract_tool_response_jsons(raw_ctx);
    assert_eq!(tool_jsons.len(), 2);
    let read_obs = &tool_jsons[1];
    assert_eq!(read_obs["row_count"], json!(2500));
    assert_eq!(read_obs["total_rows_matched"], json!(2500));
    assert_eq!(read_obs["returned_rows"], json!(50));
    assert_eq!(read_obs["rows_truncated"], json!(true));
    assert!(read_obs["hint"].as_str().unwrap().contains("Showing first 50 of 2500 rows"));

    let rows = read_obs["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 50);
    let cell_text = rows[0]["note_utf8"].as_str().unwrap();
    assert!(cell_text.starts_with(&format!("{}🦀… [truncated, total ", "x".repeat(511))));
    assert_eq!(rows[0]["uuid_blob"], json!("<blob: 16 bytes, hex=cafebabe000102030405060708090a0b>"));
    let blob8k = rows[0]["raw_blob"].as_str().unwrap();
    assert!(blob8k.starts_with("<blob: 8192 bytes, sha256_prefix=") && blob8k.ends_with('>'));
    assert_eq!(rows[1]["raw_blob"], json!("<blob: 0 bytes>"));
}

#[test]
fn reserved_words_hyphen_space_untyped_views_without_rowid_empty_db_and_wal_busy_timeout() {
    let tmp = tempfile::tempdir().unwrap();
    let worker_py = tmp.path().join("mock_worker.py");
    std::fs::write(&worker_py, MOCK_GNARLY_WORKER_PY).unwrap();

    // 1. Gnarly SQLite DB: reserved words, hyphens/spaces, WITHOUT ROWID, untyped `loose(x, y)`, and VIEW:
    let gnarly_db = tmp.path().join("gnarly_schema.sqlite");
    {
        let db =
            SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(gnarly_db.clone()), false)
                .unwrap();
        db.execute_raw_setup(
            "CREATE TABLE \"order\" (
                \"index\" INTEGER PRIMARY KEY, \"group\" TEXT NOT NULL, key TEXT NOT NULL,
                \"user\" TEXT NOT NULL, \"check\" INTEGER NOT NULL, \"select\" TEXT NOT NULL,
                \"from\" TEXT NOT NULL, \"table\" TEXT NOT NULL, \"transaction\" TEXT NOT NULL,
                \"user-id\" TEXT NOT NULL, \"first name\" TEXT NOT NULL
            ) WITHOUT ROWID;
            CREATE TABLE loose (x, y);
            CREATE VIEW v_order_digest AS
                SELECT \"index\", \"user-id\", \"first name\", key FROM \"order\" WHERE \"group\" = 'vip';
            INSERT INTO \"order\" VALUES (7, 'vip', 'k-7', 'ada', 1, 'sel', 'frm', 'tbl', 'pending', 'usr-7', 'Ada Lovelace');
            INSERT INTO loose VALUES (NULL, 42);",
        )
        .unwrap();

        let schemas = db.discover_schemas_metadata().unwrap();
        assert_eq!(schemas.len(), 3);
        for mode in [Mode::Probe, Mode::Read, Mode::Write] {
            assert!(matches!(compile_sqlite_lark_grammar_for_schemas(&schemas, mode), GrammarCartridgeSpec::LarkGrammar(_)));
        }
        let order_schema = schemas.iter().find(|s| s.table_name == "order").unwrap();
        assert!(render_canonical_table_ddl(order_schema, &[]).contains("CREATE TABLE \"order\""));
        assert_eq!(
            parse_read_or_probe_tables("SELECT \"user-id\", `first name` FROM v_order_digest;").unwrap(),
            BTreeSet::from(["v_order_digest".to_string()])
        );
        let fwd_cte = "WITH b AS (SELECT x FROM loose), loose AS (SELECT \"index\" AS x FROM \"order\")
                 SELECT ROW_NUMBER() OVER (PARTITION BY (SELECT max(x) FROM b)) FROM b;";
        assert_eq!(
            parse_read_or_probe_tables(fwd_cte).unwrap(),
            BTreeSet::from(["order".to_string()])
        );
        let cte_out = db
            .query_readonly(fwd_cte, SqlQueryBudget::default(), None)
            .unwrap();
        assert_eq!(cte_out.referenced_tables, BTreeSet::from(["order".to_string()]));
        assert_eq!(
            parse_single_write_target_table("UPDATE \"order\" SET \"transaction\" = 'ok' WHERE \"index\" = 7;").unwrap(),
            "order"
        );
        assert!(validate_completed_sql_against_schemas(
            "SELECT \"select\", \"from\", \"table\", \"transaction\", key, user FROM \"order\" WHERE \"check\" = 1;",
            &schemas
        ).is_ok());
    }

    // 2. Empty `0`-table `.sqlite` file + `portia-cli inspect` + `portia-cli mcp`:
    let empty_db = tmp.path().join("empty.sqlite");
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(empty_db.clone()), false)
        .unwrap()
        .execute_raw_setup("PRAGMA user_version = 1;")
        .unwrap();
    let inspect_empty = Command::new(env!("CARGO_BIN_EXE_portia-cli"))
        .args(["inspect", "--db", &empty_db.display().to_string()])
        .output()
        .unwrap();
    assert!(inspect_empty.status.success());

    let mut mcp = McpHarness::spawn(&worker_py);
    let g_sub = mcp.tool("spawn_subagent", json!({ "db": gnarly_db.display().to_string() }));
    let g_res = mcp.tool("message_subagent", json!({ "agent_id": g_sub["agent_id"], "message": "RUN_GNARLY_SCHEMA" }));
    assert_eq!(g_res["status"], json!("completed"));
    assert_eq!(g_res["writes_committed"], json!(1));
    let g_dump = mcp.tool("dump_context_window", json!({ "agent_id": g_sub["agent_id"] }));
    let g_jsons = extract_tool_response_jsons(g_dump["concatenated_raw_context"].as_str().unwrap());
    assert_eq!(g_jsons[1]["status"], json!("ERROR"));
    assert!(g_jsons[1]["error"].as_str().unwrap().starts_with("InvalidProbeSQL:"));
    let _ = mcp.tool("kill_subagent", json!({ "agent_id": g_sub["agent_id"] }));
    let tx_state = SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(gnarly_db.clone()), true)
        .unwrap()
        .query_readonly(
            "SELECT \"transaction\" FROM \"order\" WHERE \"index\" = 7",
            SqlQueryBudget::default(),
            None,
        )
        .unwrap()
        .rows[0][0]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(tx_state, "settled");

    let e_sub = mcp.tool("spawn_subagent", json!({ "db": empty_db.display().to_string() }));
    let e_res = mcp.tool("message_subagent", json!({ "agent_id": e_sub["agent_id"], "message": "RUN_EMPTY_DB" }));
    assert_eq!(e_res["status"], json!("completed"));

    // 3. Concurrent WAL-mode writer holding `BEGIN IMMEDIATE` lock for 250ms while MCP subagent opens & writes:
    let wal_db = tmp.path().join("wal_busy.sqlite");
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(wal_db.clone()), false)
        .unwrap()
        .execute_raw_setup(
            "PRAGMA journal_mode = WAL;
             CREATE TABLE wal_ledger (id INT PRIMARY KEY, tag TEXT);
             INSERT INTO wal_ledger VALUES (1, 'seed');",
        )
        .unwrap();
    let barrier = Arc::new(Barrier::new(2));
    let (barrier_bg, wal_bg) = (Arc::clone(&barrier), wal_db.clone());
    let writer = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let opts = SqliteConnectOptions::new().filename(&wal_bg);
            let mut c = SqliteConnection::connect_with(&opts).await.unwrap();
            c.execute("BEGIN IMMEDIATE; UPDATE wal_ledger SET tag = 'writer-held' WHERE id = 1;")
                .await
                .unwrap();
            barrier_bg.wait();
            tokio::time::sleep(Duration::from_millis(250)).await;
            c.execute("COMMIT;").await.unwrap();
        });
    });
    barrier.wait();
    let w_sub = mcp.tool("spawn_subagent", json!({ "db": wal_db.display().to_string() }));
    let w_res = mcp.tool("message_subagent", json!({ "agent_id": w_sub["agent_id"], "message": "RUN_WAL_LOCK" }));
    writer.join().unwrap();
    assert_eq!(w_res["status"], json!("completed"));
    assert_eq!(w_res["writes_committed"], json!(1));
    let _ = mcp.tool("kill_subagent", json!({ "agent_id": w_sub["agent_id"] }));
    let count = SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(wal_db.clone()), true)
        .unwrap()
        .query_readonly("SELECT COUNT(*) FROM wal_ledger", SqlQueryBudget::default(), None)
        .unwrap()
        .rows[0][0]
        .as_i64()
        .unwrap();
    assert_eq!(count, 2);
}
