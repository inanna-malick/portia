//! Live-fire PostgreSQL 17 end-to-end integration suite verifying
//! `SqlxMultiDbBackend` + `sea-schema` discovery + `portia-cli rpc --stdio` out-of-context
//! `[MODE: WRITE]` confirmation (`ALLOW`, `DENY`, `REVISE`) and multi-row commits
//! over a real local PostgreSQL server (`initdb` + `pg_ctl`). Skips cleanly when absent.

mod pg_support;

use pg_support::PostgresTestCluster;
use serde_json::{json, Value};
use sqlx::{postgres::PgPoolOptions, Row};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

const MOCK_PG_WORKER_PY: &str = r#"import json, sys

def turn(mode_tid, mode_str, plan_tid, plan, pay_tid, payload, close_tag):
    return [(mode_tid, f" {mode_str}", [mode_tid]), (60, "]", [60]), (plan_tid, f"{plan}\n", [plan_tid, 198]),
            (pay_tid, payload, [pay_tid]), (198, f"\n{close_tag}", [198, 523])]

CONFIRM_ALLOW_TASK = [
    turn(5140, "PROBE", 1001, "List PostgreSQL relations.", 2001, "SHOW TABLES;", "</sql>"),
    turn(5140, "PROBE", 1002, "Describe bgp_routers.", 2002, "DESCRIBE bgp_routers;", "</sql>"),
    turn(5140, "PROBE", 1003, "Describe bgp_flap_events.", 2003, "DESCRIBE bgp_flap_events;", "</sql>"),
    turn(18104, "READ", 1004, "Join routers and flap event 10.", 2004,
         "SELECT r.hostname, r.asn, e.flap_id, e.drop_pct, e.active, e.bgp_attrs, e.observed_at, e.raw_pdu, e.mitigation_note FROM bgp_routers r JOIN bgp_flap_events e ON r.router_id = e.router_id WHERE e.flap_id = 10", "</sql>"),
    turn(37272, "WRITE", 1006, "Drain flap_id=10.", 2006,
         "UPDATE bgp_flap_events SET active = FALSE, mitigation_note = 'drained-via-rpc' WHERE flap_id = 10", "</sql>"),
    turn(18104, "READ", 1007, "Verify committed PostgreSQL update.", 2007,
         "SELECT flap_id, active, mitigation_note FROM bgp_flap_events WHERE flap_id = 10", "</sql>"),
    turn(27604, "RESULT", 1008, "Report drained flap.", 2008, '{"rows": [{"drained_flap_id": 10}], "summary": "Verified."}', "</result>"),
]

OPERATOR_VETO_TASK = [
    turn(37272, "WRITE", 1101, "Propose update on flap_id=20.", 2101,
         "UPDATE bgp_flap_events SET mitigation_note = 'vetoed-mutation' WHERE flap_id = 20", "</sql>"),
    turn(13732, "ABSTAIN", 1102, "Respect operator DENY on flap_id=20.", 2102, "Operator denied update on flap_id=20.", "</to_user>"),
]

BULK_UPDATE_TASK = [
    turn(37272, "WRITE", 1201, "Apply the approved multi-row update.", 2201,
         "UPDATE bgp_routers SET hostname = 'bulk-overwrite'", "</sql>"),
    turn(18104, "READ", 1202, "Verify both hostnames.", 2202,
         "SELECT hostname FROM bgp_routers ORDER BY router_id", "</sql>"),
    turn(27604, "RESULT", 1203, "Report updated hostnames.", 2203,
         '{"rows":[{"hostname":"bulk-overwrite"},{"hostname":"bulk-overwrite"}],"summary":"Verified."}', "</result>"),
]

active_script = CONFIRM_ALLOW_TASK
turn_idx = 0
tok_idx = 0
for line in sys.stdin:
    if not line.strip(): continue
    req = json.loads(line)
    op, blob = req.get("op"), json.dumps(req)
    if "pg_confirm_allow_task" in blob: active_script = CONFIRM_ALLOW_TASK
    elif "pg_operator_veto_task" in blob: active_script = OPERATOR_VETO_TASK
    elif "pg_bulk_update_task" in blob: active_script = BULK_UPDATE_TASK
    if op == "runtime_metadata":
        import hashlib, pathlib
        csha = hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest()
        resp = {"status": "runtime_metadata", "provenance": {"cartridge_mounted": True, "cartridge_sha256": csha}}
    elif op in ("reset_session", "begin_task"):
        turn_idx = tok_idx = 0
        resp = {"status": "prefilled", "token_ids": []}
    elif op == "prefill":
        resp = {"status": "prefilled", "token_ids": [11, 12]}
    elif op == "sample_token":
        tid, piece, tids = active_script[turn_idx][tok_idx]
        tok_idx += 1
        if tok_idx >= len(active_script[turn_idx]):
            turn_idx += 1; tok_idx = 0
        resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}
    elif op == "consume_token":
        resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
    else:
        resp = {"status": "error", "message": f"unexpected op: {op}"}
    sys.stdout.write(json.dumps(resp) + "\n"); sys.stdout.flush()
"#;

struct LivePgRpcClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl LivePgRpcClient {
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

    fn call_err(&mut self, method: &str, params: Value) -> String {
        let resp = self.call_raw(method, params);
        assert!(resp.get("error").is_some(), "expected JSON-RPC error on {method}: {resp}");
        resp["error"]["message"].as_str().unwrap().to_string()
    }
}

impl Drop for LivePgRpcClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn live_postgres_17_rpc_discovery_ooda_write_confirmation_end_to_end() {
    let Some(cluster) = PostgresTestCluster::try_start() else {
        eprintln!("SKIP live_postgres_multi_db_suite: `initdb`/`pg_ctl` not on PATH");
        return;
    };
    let secret = "test_secret_pw";
    let (pg_url, expected_redacted) = (cluster.url_with_secret(secret), cluster.redacted_url());

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let ext_pool = rt.block_on(async {
        let pool = PgPoolOptions::new().max_connections(2).connect(&pg_url).await.unwrap();
        sqlx::raw_sql(
            "CREATE TABLE bgp_routers (router_id SERIAL PRIMARY KEY, hostname TEXT NOT NULL, asn INT8 NOT NULL);
             CREATE TABLE bgp_flap_events (
                flap_id SERIAL PRIMARY KEY,
                router_id INTEGER NOT NULL REFERENCES bgp_routers(router_id) ON DELETE CASCADE,
                drop_pct NUMERIC(10, 2) NOT NULL, active BOOLEAN NOT NULL, bgp_attrs JSONB NOT NULL,
                observed_at TIMESTAMPTZ NOT NULL, raw_pdu BYTEA NOT NULL,
                mitigation_note TEXT NOT NULL
             );
             CREATE VIEW active_flaps_view AS SELECT flap_id, router_id, drop_pct FROM bgp_flap_events WHERE active = TRUE;
             INSERT INTO bgp_routers (router_id, hostname, asn) VALUES (1, 'edge-nrt-01', 65101), (2, 'edge-fra-02', 65102);
             INSERT INTO bgp_flap_events (flap_id, router_id, drop_pct, active, bgp_attrs, observed_at, raw_pdu, mitigation_note) VALUES
                (10, 1, 42.75, TRUE, '{\"peer\":\"198.51.100.1\",\"med\":120,\"nested\":[12345678901234567890.12345678901234567890,null],\"$serde_json::private::Number\":\"literal key\"}'::jsonb, '2026-11-14T12:00:00Z', decode('deadbeef', 'hex'), 'untouched-ask'),
                (20, 2, 99.50, TRUE, '{\"peer\":\"203.0.113.9\",\"med\":900}'::jsonb, '2026-11-14T12:05:00Z', decode('cafebabe', 'hex'), 'untouched-veto');",
        )
        .execute(&pool)
        .await
        .unwrap();
        pool
    });

    let worker_dir = tempfile::tempdir().unwrap();
    let worker_script = worker_dir.path().join("mock_pg_worker.py");
    std::fs::write(&worker_script, MOCK_PG_WORKER_PY).unwrap();

    let mut client = LivePgRpcClient::spawn(&worker_script);
    assert_eq!(client.call_ok("ping", json!({}))["pong"], json!(true));

    let iso_err = client.call_err("session.open", json!({ "db": pg_url, "isolate_db_copy": true }));
    assert!(iso_err.contains("isolate_db_copy is only supported for local SQLite file paths"), "{iso_err}");
    assert!(!iso_err.contains(secret), "leaked secret in error: {iso_err}");

    let opened = client.call_ok(
        "session.open",
        json!({ "db": pg_url, "label": "pg17-live" }),
    );
    let sid = opened["session_id"].as_str().unwrap().to_string();
    assert_eq!(opened["db_path"], json!(expected_redacted));
    assert_eq!(opened["working_db_path"], json!(expected_redacted));
    assert!(!opened.to_string().contains(secret));

    let listed = client.call_ok("session.list", json!({}));
    assert!(!listed.to_string().contains(secret));
    assert_eq!(listed["sessions"][0]["dialect"], json!("postgres"));
    assert_eq!(listed["sessions"][0]["db_path"], json!(expected_redacted));

    let dump = client.call_ok("session.inspect", json!({ "session_id": sid }));
    assert!(!dump.to_string().contains(secret));
    assert_eq!(dump["sqlite_state"]["db_path"], json!(expected_redacted));
    let tables = dump["sqlite_state"]["tables"].as_array().unwrap();
    let table_names: Vec<&str> = tables.iter().map(|t| t["table_name"].as_str().unwrap()).collect();
    assert_eq!(table_names, vec!["active_flaps_view", "bgp_flap_events", "bgp_routers"]);

    let view_schema = tables.iter().find(|t| t["table_name"] == "active_flaps_view").unwrap();
    let view_types: Vec<(&str, &str)> = view_schema["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| (c["name"].as_str().unwrap(), c["col_type"].as_str().unwrap()))
        .collect();
    assert_eq!(view_types, vec![("flap_id", "INTEGER"), ("router_id", "INTEGER"), ("drop_pct", "REAL")]);

    let flaps_schema = tables.iter().find(|t| t["table_name"] == "bgp_flap_events").unwrap();
    let col_types: BTreeMap<&str, &str> = flaps_schema["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| (c["name"].as_str().unwrap(), c["col_type"].as_str().unwrap()))
        .collect();
    for (col, expected_ty) in [
        ("flap_id", "INTEGER"),
        ("drop_pct", "REAL"),
        ("active", "BOOLEAN"),
        ("bgp_attrs", "JSON"),
        ("observed_at", "TIMESTAMP"),
        ("raw_pdu", "BLOB"),
        ("mitigation_note", "TEXT"),
    ] {
        assert_eq!(col_types[col], expected_ty);
    }
    assert_eq!(flaps_schema["foreign_keys"][0]["parent_table"], json!("bgp_routers"));
    assert_eq!(flaps_schema["foreign_keys"][0]["on_delete"], json!("Cascade"));

    // 1. Out-of-context WriteSqlConfirm pause + ALLOW commit on PG17:
    let paused = client.call_ok("session.prompt", json!({ "session_id": sid, "prompt": "Run pg_confirm_allow_task" }));
    assert_eq!(paused["status"], json!("awaiting_ask_reply"));
    assert_eq!(paused["breakpoint"]["widget"], json!("write_sql_confirm"));
    assert_eq!(
        paused["breakpoint"]["sql"],
        json!("UPDATE bgp_flap_events SET active = FALSE, mitigation_note = 'drained-via-rpc' WHERE flap_id = 10")
    );
    assert_eq!(paused["sql_trace"][0]["rows"], json!([["active_flaps_view"], ["bgp_flap_events"], ["bgp_routers"]]));
    let join_row = &paused["sql_trace"][3]["rows"][0];
    assert_eq!(join_row[0], json!("edge-nrt-01"));
    assert_eq!(join_row[1], json!(65101));
    assert_eq!(join_row[3], json!("42.75"));
    assert_eq!(join_row[4], json!(true));
    assert_eq!(serde_json::from_str::<serde_json::Value>(join_row[5].as_str().unwrap()).unwrap()["peer"], json!("198.51.100.1"));
    let document = join_row[5].as_str().unwrap();
    assert!(document.contains("12345678901234567890.12345678901234567890"));
    assert!(document.contains("$serde_json::private::Number"));
    assert!(join_row[6].as_str().unwrap().contains("2026-11-14"));
    assert!(join_row[7].as_str().unwrap().starts_with("<blob: 4 bytes, hex=deadbeef"));

    let resumed = client.call_ok("session.resume", json!({ "session_id": sid, "decision": "ALLOW" }));
    assert_eq!(resumed["status"], json!("completed"));
    let terminal = resumed["turns"].as_array().unwrap().last().unwrap();
    assert_eq!(terminal["result"], json!({"rows":[{"drained_flap_id":10}],"summary":"Verified."}));
    let ext_row: (bool, String) = rt.block_on(async {
        let r = sqlx::query("SELECT active, mitigation_note FROM bgp_flap_events WHERE flap_id = 10")
            .fetch_one(&ext_pool)
            .await
            .unwrap();
        (r.get(0), r.get(1))
    });
    assert_eq!(ext_row, (false, "drained-via-rpc".to_string()));

    // 2. Out-of-context WriteSqlConfirm DENY prevents SQL execution and seals WRITE/ASK/RESULT -> ABSTAIN:
    let veto_pause = client.call_ok("session.prompt", json!({ "session_id": sid, "prompt": "Run pg_operator_veto_task" }));
    assert_eq!(veto_pause["status"], json!("awaiting_ask_reply"));
    assert_eq!(veto_pause["breakpoint"]["widget"], json!("write_sql_confirm"));
    let veto_res = client.call_ok("session.resume", json!({ "session_id": sid, "decision": "DENY" }));
    assert_eq!(veto_res["status"], json!("abstained"));
    assert_eq!(veto_res["writes_committed"], json!(0));

    // 3. Approved multi-row update commits to PostgreSQL.
    let bulk_pause = client.call_ok("session.prompt", json!({ "session_id": sid, "prompt": "Run pg_bulk_update_task" }));
    assert_eq!(bulk_pause["status"], json!("awaiting_ask_reply"));
    let bulk_res = client.call_ok("session.resume", json!({ "session_id": sid, "decision": "ALLOW" }));
    assert_eq!(bulk_res["status"], json!("completed"));
    assert_eq!(bulk_res["writes_committed"], json!(1));
    assert_eq!(bulk_res["turns"][0]["ok"], json!(true));
    assert_eq!(bulk_res["turns"][0]["rows_affected"], json!(2));

    let (veto_note, hosts): (String, Vec<String>) = rt.block_on(async {
        let note = sqlx::query_scalar("SELECT mitigation_note FROM bgp_flap_events WHERE flap_id = 20")
            .fetch_one(&ext_pool)
            .await
            .unwrap();
        let hosts = sqlx::query_scalar("SELECT hostname FROM bgp_routers ORDER BY router_id")
            .fetch_all(&ext_pool)
            .await
            .unwrap();
        (note, hosts)
    });
    assert_eq!(veto_note, "untouched-veto");
    assert_eq!(hosts, vec!["bulk-overwrite", "bulk-overwrite"]);

    let _ = client.call_ok("session.close", json!({ "session_id": sid }));
    rt.block_on(async {
        ext_pool.close().await;
    });
}
