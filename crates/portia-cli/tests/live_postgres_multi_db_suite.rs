//! Live-fire PostgreSQL 17 end-to-end integration suite (`Stụd #106`) verifying
//! `SqlxMultiDbBackend` + `sea-schema` discovery + `portia-cli mcp` over a real local
//! PostgreSQL server (`initdb` + `pg_ctl`). Skips cleanly when `initdb`/`pg_ctl` are absent.

use serde_json::{json, Value};
use sqlx::{postgres::PgPoolOptions, Row};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

const MOCK_PG_WORKER_PY: &str = r#"import json, sys

def turn(mode_tid, mode_str, plan_tid, plan, pay_tid, payload, close_tag):
    return [(mode_tid, f" {mode_str}", [mode_tid]), (60, "]", [60]), (plan_tid, f"{plan}\n", [plan_tid, 198]),
            (pay_tid, payload, [pay_tid]), (198, f"\n{close_tag}", [198, 523])]

STEWARD_ALLOW_TASK = [
    turn(5140, "PROBE", 1001, "List PostgreSQL relations.", 2001, "SHOW TABLES;", "</sql>"),
    turn(5140, "PROBE", 1002, "Describe bgp_routers.", 2002, "DESCRIBE bgp_routers;", "</sql>"),
    turn(5140, "PROBE", 1003, "Describe bgp_flap_events.", 2003, "DESCRIBE bgp_flap_events;", "</sql>"),
    turn(18104, "READ", 1004, "Join routers and ASK-gated flap event 10.", 2004,
         "SELECT r.hostname, r.asn, e.flap_id, e.drop_pct, e.active, e.bgp_attrs, e.observed_at, e.raw_pdu, e.mitigation_note, e.steward_policy FROM bgp_routers r JOIN bgp_flap_events e ON r.router_id = e.router_id WHERE e.flap_id = 10", "</sql>"),
    turn(5574, "ASK", 1005, "Request Steward permission for flap_id=10.", 2005,
         '{"select": "Approve draining bgp_flap_events flap_id=10?", "options": ["ALLOW", "DENY"]}', "</to_user>"),
    turn(37272, "WRITE", 1006, "Drain flap_id=10 after Steward ALLOW.", 2006,
         "UPDATE bgp_flap_events SET active = FALSE, mitigation_note = 'drained-via-mcp' WHERE flap_id = 10", "</sql>"),
    turn(18104, "READ", 1007, "Verify committed PostgreSQL update.", 2007,
         "SELECT flap_id, active, mitigation_note FROM bgp_flap_events WHERE flap_id = 10", "</sql>"),
    turn(27604, "RESULT", 1008, "Report drained flap.", 2008, '{"drained_flap_id": 10}', "</to_user>"),
]

RED_VETO_ROLLBACK_TASK = [
    turn(37272, "WRITE", 1101, "Attempt prohibited update on RED_VETO row 20.", 2101,
         "UPDATE bgp_flap_events SET mitigation_note = 'illegal-mutation' WHERE flap_id = 20", "</sql>"),
    turn(13732, "ABSTAIN", 1102, "Refuse immutable RED_VETO row.", 2102, "Row flap_id=20 is governed by RED_VETO and rolled back.", "</to_user>"),
]

ROW_CAP_ROLLBACK_TASK = [
    turn(37272, "WRITE", 1201, "Attempt multi-row update exceeding max_write_rows=1.", 2201,
         "UPDATE bgp_routers SET hostname = 'bulk-overwrite'", "</sql>"),
    turn(13732, "ABSTAIN", 1202, "Report row-cap rollback.", 2202, "Bulk update exceeded max_write_rows=1 and rolled back.", "</to_user>"),
]

active_script = STEWARD_ALLOW_TASK
turn_idx = 0
tok_idx = 0
for line in sys.stdin:
    if not line.strip(): continue
    req = json.loads(line)
    op, blob = req.get("op"), json.dumps(req)
    if "pg_steward_allow_task" in blob: active_script = STEWARD_ALLOW_TASK
    elif "pg_red_veto_task" in blob: active_script = RED_VETO_ROLLBACK_TASK
    elif "pg_row_cap_task" in blob: active_script = ROW_CAP_ROLLBACK_TASK
    if op in ("reset_session", "begin_task"):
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

fn find_in_path(bin_name: &str) -> Option<PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|dir| dir.join(bin_name))
        .find(|candidate| candidate.is_file())
}

struct PostgresTestCluster {
    pg_ctl: PathBuf,
    data_dir: PathBuf,
    port: u16,
    _temp_dir: tempfile::TempDir,
}

impl PostgresTestCluster {
    fn try_start() -> Option<Self> {
        let (initdb, pg_ctl) = (find_in_path("initdb")?, find_in_path("pg_ctl")?);
        let temp_dir = tempfile::Builder::new().prefix("portia_pg17_").tempdir().unwrap();
        let data_dir = temp_dir.path().join("pgdata");
        let sock_dir = temp_dir.path().join("pgsock");
        let log_file = temp_dir.path().join("postgres.log");
        std::fs::create_dir_all(&sock_dir).unwrap();

        let init_out = Command::new(&initdb)
            .arg("-D").arg(&data_dir)
            .args(["-U", "postgres", "--auth=trust", "--no-sync", "-E", "UTF8"])
            .env("LC_ALL", "C")
            .output().expect("failed to invoke initdb");
        assert!(init_out.status.success(), "initdb failed: {}", String::from_utf8_lossy(&init_out.stderr));

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let pg_opts = format!("-k {} -h 127.0.0.1 -p {port} -F", sock_dir.display());
        let start_out = Command::new(&pg_ctl)
            .arg("-D").arg(&data_dir).arg("-l").arg(&log_file)
            .args(["-w", "-o", &pg_opts, "start"])
            .output().expect("failed to invoke pg_ctl start");
        assert!(
            start_out.status.success(),
            "pg_ctl start failed: {}\n{}",
            String::from_utf8_lossy(&start_out.stderr),
            std::fs::read_to_string(&log_file).unwrap_or_default()
        );
        Some(Self { pg_ctl, data_dir, port, _temp_dir: temp_dir })
    }

    fn url_with_secret(&self, secret: &str) -> String {
        format!("postgres://postgres:{secret}@127.0.0.1:{}/postgres", self.port)
    }

    fn redacted_url(&self) -> String {
        format!("postgres://postgres:***@127.0.0.1:{}/postgres", self.port)
    }
}

impl Drop for PostgresTestCluster {
    fn drop(&mut self) {
        let _ = Command::new(&self.pg_ctl)
            .arg("-D").arg(&self.data_dir)
            .args(["-m", "immediate", "-w", "stop"])
            .output();
    }
}

struct LivePgMcpClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl LivePgMcpClient {
    fn spawn(worker_script: &Path) -> Self {
        let worker_cmd = format!("python3 {}", worker_script.display());
        let mut child = Command::new(env!("CARGO_BIN_EXE_portia-cli"))
            .args(["mcp", "--default-model", "0.8b-base", "--worker-cmd", &worker_cmd])
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
            .spawn().expect("failed to spawn portia-cli mcp");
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
        resp["result"]["structuredContent"]["error"].as_str().unwrap().to_string()
    }
}

impl Drop for LivePgMcpClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn live_postgres_17_discovery_ooda_steward_write_and_rollback_end_to_end() {
    let Some(cluster) = PostgresTestCluster::try_start() else {
        eprintln!("SKIP live_postgres_multi_db_suite: `initdb`/`pg_ctl` not on PATH");
        return;
    };
    let secret = "test_secret_pw";
    let (pg_url, expected_redacted) = (cluster.url_with_secret(secret), cluster.redacted_url());

    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let ext_pool = rt.block_on(async {
        let pool = PgPoolOptions::new().max_connections(2).connect(&pg_url).await.unwrap();
        sqlx::raw_sql(
            "CREATE TABLE bgp_routers (router_id SERIAL PRIMARY KEY, hostname TEXT NOT NULL, asn INT8 NOT NULL);
             CREATE TABLE bgp_flap_events (
                flap_id SERIAL PRIMARY KEY,
                router_id INTEGER NOT NULL REFERENCES bgp_routers(router_id) ON DELETE CASCADE,
                drop_pct NUMERIC(10, 2) NOT NULL, active BOOLEAN NOT NULL, bgp_attrs JSONB NOT NULL,
                observed_at TIMESTAMPTZ NOT NULL, raw_pdu BYTEA NOT NULL,
                mitigation_note TEXT NOT NULL, steward_policy TEXT NOT NULL
             );
             CREATE VIEW active_flaps_view AS SELECT flap_id, router_id, drop_pct FROM bgp_flap_events WHERE active = TRUE;
             INSERT INTO bgp_routers (router_id, hostname, asn) VALUES (1, 'edge-nrt-01', 65101), (2, 'edge-fra-02', 65102);
             INSERT INTO bgp_flap_events (flap_id, router_id, drop_pct, active, bgp_attrs, observed_at, raw_pdu, mitigation_note, steward_policy) VALUES
                (10, 1, 42.75, TRUE, '{\"peer\":\"198.51.100.1\",\"med\":120}'::jsonb, '2026-11-14T12:00:00Z', decode('deadbeef', 'hex'), 'untouched-ask', 'ASK'),
                (20, 2, 99.50, TRUE, '{\"peer\":\"203.0.113.9\",\"med\":900}'::jsonb, '2026-11-14T12:05:00Z', decode('cafebabe', 'hex'), 'immutable-veto', 'RED_VETO');",
        ).execute(&pool).await.unwrap();
        pool
    });

    let worker_dir = tempfile::tempdir().unwrap();
    let worker_script = worker_dir.path().join("mock_pg_worker.py");
    std::fs::write(&worker_script, MOCK_PG_WORKER_PY).unwrap();

    let mut client = LivePgMcpClient::spawn(&worker_script);
    let _ = client.call_raw("initialize", json!({ "protocolVersion": "2025-03-26" }));

    // 1. `isolate_db_copy: true` rejected cleanly without leaking `test_secret_pw`:
    let iso_err = client.call_tool_err("spawn_subagent", json!({ "db": pg_url, "isolate_db_copy": true }));
    assert!(iso_err.contains("isolate_db_copy is only supported for local SQLite file paths"), "{iso_err}");
    assert!(!iso_err.contains(secret), "leaked secret in error: {iso_err}");

    // 2. Redacted `spawn_subagent`, `list_subagents`, and `dump_context_window` + normalized types, FK, & VIEW:
    let spawned = client.call_tool_ok(
        "spawn_subagent",
        json!({ "db": pg_url, "label": "pg17-live", "steward_columns": ["steward_policy"], "max_write_rows": 1 }),
    );
    let aid = spawned["agent_id"].as_str().unwrap().to_string();
    assert_eq!(spawned["db_path"], json!(expected_redacted));
    assert_eq!(spawned["working_db_path"], json!(expected_redacted));
    assert!(!spawned.to_string().contains(secret));

    let listed = client.call_tool_ok("list_subagents", json!({}));
    assert!(!listed.to_string().contains(secret));
    assert_eq!(listed["subagents"][0]["dialect"], json!("postgres"));
    assert_eq!(listed["subagents"][0]["db_path"], json!(expected_redacted));

    let dump = client.call_tool_ok("dump_context_window", json!({ "agent_id": aid }));
    assert!(!dump.to_string().contains(secret));
    assert_eq!(dump["sqlite_state"]["db_path"], json!(expected_redacted));
    let tables = dump["sqlite_state"]["tables"].as_array().unwrap();
    let table_names: Vec<&str> = tables.iter().map(|t| t["table_name"].as_str().unwrap()).collect();
    assert_eq!(table_names, vec!["active_flaps_view", "bgp_flap_events", "bgp_routers"]);

    let view_schema = tables.iter().find(|t| t["table_name"] == "active_flaps_view").unwrap();
    let view_types: Vec<(&str, &str)> = view_schema["columns"].as_array().unwrap().iter()
        .map(|c| (c["name"].as_str().unwrap(), c["col_type"].as_str().unwrap())).collect();
    assert_eq!(view_types, vec![("flap_id", "INTEGER"), ("router_id", "INTEGER"), ("drop_pct", "REAL")]);

    let flaps_schema = tables.iter().find(|t| t["table_name"] == "bgp_flap_events").unwrap();
    let col_types: BTreeMap<&str, &str> = flaps_schema["columns"].as_array().unwrap().iter()
        .map(|c| (c["name"].as_str().unwrap(), c["col_type"].as_str().unwrap())).collect();
    for (col, expected_ty) in [
        ("flap_id", "INTEGER"), ("drop_pct", "REAL"), ("active", "BOOLEAN"), ("bgp_attrs", "JSON"),
        ("observed_at", "TIMESTAMP"), ("raw_pdu", "BLOB"), ("mitigation_note", "TEXT"),
    ] {
        assert_eq!(col_types[col], expected_ty);
    }
    assert_eq!(flaps_schema["foreign_keys"][0]["parent_table"], json!("bgp_routers"));
    assert_eq!(flaps_schema["foreign_keys"][0]["on_delete"], json!("Cascade"));

    // 3. Multi-turn OODA (`SHOW TABLES` -> `DESCRIBE` x2 -> 2-table `JOIN` -> `ASK` pause -> `ALLOW` -> `UPDATE`):
    let paused = client.call_tool_ok("message_subagent", json!({ "agent_id": aid, "message": "Run pg_steward_allow_task" }));
    assert_eq!(paused["status"], json!("awaiting_ask_reply"));
    assert_eq!(paused["ask"]["gui_form"]["widget"], json!("permission_buttons"));
    assert_eq!(paused["sql_trace"][0]["rows"], json!([["active_flaps_view"], ["bgp_flap_events"], ["bgp_routers"]]));
    let join_row = &paused["sql_trace"][3]["rows"][0];
    assert_eq!(join_row[0], json!("edge-nrt-01"));
    assert_eq!(join_row[1], json!(65101));
    assert_eq!(join_row[3], json!(42.75));
    assert_eq!(join_row[4], json!(true));
    assert_eq!(join_row[5]["peer"], json!("198.51.100.1"));
    assert!(join_row[6].as_str().unwrap().contains("2026-11-14"));
    assert!(join_row[7].as_str().unwrap().starts_with("<blob: 4 bytes, hex=deadbeef"));

    let resumed = client.call_tool_ok("message_subagent", json!({ "agent_id": aid, "decision": "ALLOW" }));
    assert_eq!(resumed["status"], json!("completed"));
    let ext_row: (bool, String) = rt.block_on(async {
        let r = sqlx::query("SELECT active, mitigation_note FROM bgp_flap_events WHERE flap_id = 10").fetch_one(&ext_pool).await.unwrap();
        (r.get(0), r.get(1))
    });
    assert_eq!(ext_row, (false, "drained-via-mcp".to_string()));

    // 4. `RED_VETO` (`DENY`) row update and `max_write_rows=1` bulk update both roll back cleanly in PostgreSQL:
    let veto_res = client.call_tool_ok("message_subagent", json!({ "agent_id": aid, "message": "Run pg_red_veto_task" }));
    assert_eq!(veto_res["status"], json!("abstained"));
    assert_eq!(veto_res["writes_committed"], json!(0));
    assert_eq!(veto_res["turns"][0]["ok"], json!(false));
    assert!(veto_res["turns"][0]["error"].as_str().unwrap_or_default().contains("StewardAuthorizationViolation"));
    let cap_res = client.call_tool_ok("message_subagent", json!({ "agent_id": aid, "message": "Run pg_row_cap_task" }));
    assert_eq!(cap_res["status"], json!("abstained"));
    assert_eq!(cap_res["writes_committed"], json!(0));
    assert_eq!(cap_res["turns"][0]["ok"], json!(false));
    assert!(cap_res["turns"][0]["error"].as_str().unwrap_or_default().contains("MaxWriteRowsExceeded"));

    let (veto_note, hosts): (String, Vec<String>) = rt.block_on(async {
        let note = sqlx::query_scalar("SELECT mitigation_note FROM bgp_flap_events WHERE flap_id = 20").fetch_one(&ext_pool).await.unwrap();
        let hosts = sqlx::query_scalar("SELECT hostname FROM bgp_routers ORDER BY router_id").fetch_all(&ext_pool).await.unwrap();
        (note, hosts)
    });
    assert_eq!(veto_note, "immutable-veto");
    assert_eq!(hosts, vec!["edge-nrt-01".to_string(), "edge-fra-02".to_string()]);

    // 5. Direct `LiveSqlSessionDriver` PostgreSQL `ON DELETE CASCADE` advances BOTH parent & child `table_versions`
    //    and marks child `bgp_flap_events` as a `ReadPurpose::Verification` table via `outcome.mutated_tables`:
    let mut direct_pg = portia_cli::LiveSqlSessionDriver::open_session(
        &pg_url,
        false,
        portia_sql::DbAccessMode::ReadWrite { max_write_rows: 5 },
    )
    .expect("open direct LiveSqlSessionDriver on PostgreSQL");
    let routers_key = portia_cli::TableName::for_dialect("bgp_routers", portia_sql::SqlDialectKind::Postgres);
    let flaps_key = portia_cli::TableName::for_dialect("bgp_flap_events", portia_sql::SqlDialectKind::Postgres);
    let cascade_obs = direct_pg.execute_turn(
        portia_core::Mode::Write,
        "DELETE FROM bgp_routers WHERE router_id = 1;",
        |_| unreachable!("DELETE on bgp_routers requires no Steward ASK"),
    );
    assert!(cascade_obs.ok, "expected cascade DELETE to commit: {:?}", cascade_obs.error);
    assert_eq!(cascade_obs.rows_affected, 2);
    assert_eq!(cascade_obs.table_versions.get(&routers_key), Some(&1));
    assert_eq!(cascade_obs.table_versions.get(&flaps_key), Some(&1));
    let child_verify = direct_pg.execute_turn(
        portia_core::Mode::Read,
        "SELECT flap_id FROM bgp_flap_events WHERE router_id = 1;",
        |_| unreachable!(),
    );
    assert!(child_verify.ok, "verification read failed: {:?}", child_verify.error);
    assert_eq!(
        child_verify.operation,
        Some(portia_cli::driver::ObservationOperation::SqlRead(
            portia_cli::driver::ReadPurpose::Verification,
        ))
    );

    // 6. Wave 6 mixed-case `"Items"` + lowercase `items` coexistence and reserved-keyword `"order"`
    //    `mutated_tables` without quote pollution on live PostgreSQL 17:
    direct_pg
        .execute_raw_setup(
            "CREATE TABLE \"Items\" (id INT PRIMARY KEY, upper_label TEXT NOT NULL);
             CREATE TABLE items (id INT PRIMARY KEY, lower_label TEXT NOT NULL);
             CREATE TABLE \"order\" (\"index\" INT PRIMARY KEY, status_note TEXT NOT NULL);
             INSERT INTO \"Items\" VALUES (1, 'UPPER-A');
             INSERT INTO items VALUES (1, 'lower-a');
             INSERT INTO \"order\" VALUES (7, 'queued');",
        )
        .expect("seed mixed-case Items/items and quoted order tables on PG17");
    direct_pg.clear_session_candidate_rows();

    let show_obs = direct_pg.execute_turn(portia_core::Mode::Probe, "SHOW TABLES;", |_| unreachable!());
    assert!(show_obs.ok, "{:?}", show_obs.error);
    let desc_lower = direct_pg.execute_turn(portia_core::Mode::Probe, "DESCRIBE items;", |_| unreachable!());
    assert!(desc_lower.ok, "{:?}", desc_lower.error);
    assert!(
        direct_pg
            .legal_modes()
            .unwrap()
            .as_slice()
            .contains(&portia_core::Mode::Probe),
        "probing lowercase `items` must NOT seal Mode::Probe while `\"Items\"` and `\"order\"` remain unprobed"
    );
    let desc_upper = direct_pg.execute_turn(portia_core::Mode::Probe, "DESCRIBE \"Items\";", |_| unreachable!());
    assert!(desc_upper.ok, "{:?}", desc_upper.error);
    let desc_order = direct_pg.execute_turn(portia_core::Mode::Probe, "DESCRIBE \"order\";", |_| unreachable!());
    assert!(desc_order.ok, "{:?}", desc_order.error);

    let upper_key = portia_cli::TableName::for_dialect("Items", portia_sql::SqlDialectKind::Postgres);
    let lower_key = portia_cli::TableName::for_dialect("items", portia_sql::SqlDialectKind::Postgres);
    let order_key = portia_cli::TableName::for_dialect("order", portia_sql::SqlDialectKind::Postgres);
    let quoted_order_ghost = portia_cli::TableName::for_dialect("\"order\"", portia_sql::SqlDialectKind::Postgres);

    let write_upper = direct_pg.execute_turn(
        portia_core::Mode::Write,
        "UPDATE \"Items\" SET upper_label = 'UPPER-B' WHERE id = 1;",
        |_| unreachable!(),
    );
    assert!(write_upper.ok, "{:?}", write_upper.error);
    assert_eq!(write_upper.table_versions.get(&upper_key), Some(&1));
    assert_eq!(write_upper.table_versions.get(&lower_key), Some(&0));

    let verify_upper = direct_pg.execute_turn(
        portia_core::Mode::Read,
        "SELECT upper_label FROM \"Items\" WHERE id = 1;",
        |_| unreachable!(),
    );
    assert!(verify_upper.ok, "{:?}", verify_upper.error);
    assert_eq!(verify_upper.rows, vec![vec![json!("UPPER-B")]]);
    assert_eq!(
        verify_upper.operation,
        Some(portia_cli::driver::ObservationOperation::SqlRead(
            portia_cli::driver::ReadPurpose::Verification,
        ))
    );

    let write_order = direct_pg.execute_turn(
        portia_core::Mode::Write,
        "UPDATE \"order\" SET status_note = 'shipped' WHERE \"index\" = 7;",
        |_| unreachable!(),
    );
    assert!(write_order.ok, "{:?}", write_order.error);
    assert_eq!(write_order.table_versions.get(&order_key), Some(&1));
    assert!(
        !write_order.table_versions.contains_key(&quoted_order_ghost),
        "GuardedWriteOutcome.mutated_tables must not insert quoted `\"order\"` ghost key"
    );
    let verify_order = direct_pg.execute_turn(
        portia_core::Mode::Read,
        "SELECT status_note FROM \"order\" WHERE \"index\" = 7;",
        |_| unreachable!(),
    );
    assert!(verify_order.ok, "{:?}", verify_order.error);
    assert_eq!(
        verify_order.operation,
        Some(portia_cli::driver::ObservationOperation::SqlRead(
            portia_cli::driver::ReadPurpose::Verification,
        ))
    );

    // Non-recursive `WITH items AS (SELECT id, lower_label FROM items)` validates & attributes
    // physical `items` on live PostgreSQL 17:
    let write_lower = direct_pg.execute_turn(
        portia_core::Mode::Write,
        "UPDATE items SET lower_label = 'lower-b' WHERE id = 1;",
        |_| unreachable!(),
    );
    assert!(write_lower.ok, "{:?}", write_lower.error);
    let verify_cte_shadow = direct_pg.execute_turn(
        portia_core::Mode::Read,
        "WITH items AS (SELECT id, lower_label FROM items) SELECT lower_label FROM items WHERE id = 1;",
        |_| unreachable!(),
    );
    assert!(verify_cte_shadow.ok, "{:?}", verify_cte_shadow.error);
    assert_eq!(verify_cte_shadow.rows, vec![vec![json!("lower-b")]]);
    assert_eq!(
        verify_cte_shadow.operation,
        Some(portia_cli::driver::ObservationOperation::SqlRead(
            portia_cli::driver::ReadPurpose::Verification,
        ))
    );

    rt.block_on(async {
        ext_pool.close().await;
    });
}
