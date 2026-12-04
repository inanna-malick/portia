//! End-to-end OS-process integration suite for `portia-cli session <SUBCOMMAND>` over a local
//! Unix domain socket: verifies `session open` auto-spawns a detached background
//! `portia-cli rpc --unix-socket <sock>` daemon when none is running, drives `list`, `prompt`,
//! `resume --revise`, `resume --approve`, `--yolo --isolate-copy`, `inspect --tokens --norms`,
//! `reset`, `close`, and `shutdown-daemon` (unlinking `<sock>` cleanly on exit).

use portia_sql::backend::SqlQueryBudget;
use portia_sql::{DbTarget, SqlxMultiDbBackend};
use serde_json::{json, Value};
use std::path::Path;
use std::process::Command;

const MOCK_UNIX_SESSION_WORKER_PY: &str = r#"import json, sys

def turn(mode_tid, mode_str, plan_tid, plan, pay_tid, payload, close_tag):
    return [
        (3110, "Weigh the database evidence.", [3110]),
        (248069, "</think>", [248069]),
        (mode_tid, f" {mode_str}", [mode_tid]),
        (60, "]", [60]),
        (plan_tid, f" {plan}\n", [plan_tid, 198]),
        (pay_tid, payload, [pay_tid]),
        (198, f"\n{close_tag}", [198, 523]),
    ]

SCRIPT = [
    turn(74636, "Probe", 1001, "Inspect accounts.", 2001, "DESCRIBE accounts;", "</sql>"),
    turn(4310, "Read", 1002, "Read account 1.", 2002, "SELECT id, owner, balance FROM accounts WHERE id = 1", "</sql>"),
    turn(9357, "Write", 1003, "Draft +10 credit.", 2003, "UPDATE accounts SET balance = balance + 10 WHERE id = 1", "</sql>"),
    turn(9357, "Write", 1004, "Apply revised +25 credit.", 2004, "UPDATE accounts SET balance = balance + 25 WHERE id = 1", "</sql>"),
    turn(4310, "Read", 1005, "Verify balance.", 2005, "SELECT id, balance FROM accounts WHERE id = 1", "</sql>"),
    turn(5536, "Result", 1006, "Return updated balance.", 2006, '{"rows": [{"id": 1, "balance": 125}], "summary": "Verified."}', "</result>"),
]

YOLO_SCRIPT = [
    turn(74636, "Probe", 1100, "Inspect accounts.", 2100, "DESCRIBE accounts;", "</sql>"),
    turn(9357, "Write", 1101, "Apply +50 credit in yolo sandbox.", 2101, "UPDATE accounts SET balance = balance + 50 WHERE id = 1", "</sql>"),
    turn(4310, "Read", 1103, "Verify the sandbox balance.", 2103, "SELECT balance FROM accounts WHERE id = 1", "</sql>"),
    turn(5536, "Result", 1102, "Return sandbox balance.", 2102, '{"rows": [{"balance": 175}], "summary": "Applied the sandbox credit."}', "</result>"),
]

slots = {}

def get_slot(sid):
    if sid not in slots:
        slots[sid] = {"script": SCRIPT, "t_idx": 0, "k_idx": 0, "tokens": []}
    return slots[sid]

for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    blob = json.dumps(req)
    sid = req.get("kv_slot") or "default"
    if op == "runtime_metadata":
        import hashlib, pathlib
        csha = hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest()
        sys.stdout.write(json.dumps({"status": "runtime_metadata", "provenance": {"cartridge_mounted": True, "cartridge_sha256": csha}}) + "\n")
        sys.stdout.flush()
        continue
    if op == "drop_kv_slot":
        existed = slots.pop(sid, None) is not None
        sys.stdout.write(json.dumps({"status": "kv_slot_dropped", "kv_slot": sid, "existed": existed}) + "\n")
        sys.stdout.flush()
        continue
    st = get_slot(sid)
    if "yolo_sandbox_credit" in blob:
        st["script"] = YOLO_SCRIPT
    cap_layers = req.get("capture_layers") or []
    if op in ("reset_session", "begin_task"):
        st["t_idx"] = st["k_idx"] = 0
        st["tokens"].clear()
        resp = {"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else []}
    elif op == "prefill":
        resp = {"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [21, 22]}
        if req.get("reset_kv"):
            st["tokens"].clear()
        if req["text"] == "<|im_start|>assistant\n[MODE:":
            assert 3110 not in st["tokens"], "settled opener must follow rollback"
        st["tokens"].extend(resp["token_ids"])
        if cap_layers:
            resp["captured_layers"] = {str(l): {"pre_mlp": [6.0, 8.0]} for l in cap_layers}
    elif op == "generate_raw_tokens":
        resp = {"status": "unknown_op", "op": "generate_raw_tokens"}
    elif op == "clone_kv_slot":
        src, dst = req["src_kv_slot"], req["dst_kv_slot"]
        # Sampling script position advances independently from the simulated KV.
        get_slot(dst)["tokens"] = get_slot(src)["tokens"].copy()
        resp = {"status": "kv_slot_cloned", "src_kv_slot": src, "dst_kv_slot": dst, "existed": True}
    elif op == "sample_token":
        sc = st["script"]
        tid, piece, tids = sc[st["t_idx"]][st["k_idx"]]
        st["k_idx"] += 1
        if st["k_idx"] >= len(sc[st["t_idx"]]):
            st["t_idx"], st["k_idx"] = st["t_idx"] + 1, 0
        resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}
    elif op == "consume_token":
        st["tokens"].append(req["token_id"])
        resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
        if cap_layers:
            resp["captured_layers"] = {str(l): {"pre_mlp": [6.0, 8.0]} for l in cap_layers}
    else:
        resp = {"status": "error", "message": f"unexpected op: {op}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;

fn run_session_cli(sock: &Path, args: &[&str]) -> Value {
    run_session_cli_in(Path::new("."), sock, args)
}

fn run_session_cli_in(cwd: &Path, sock: &Path, args: &[&str]) -> Value {
    let out = Command::new(env!("CARGO_BIN_EXE_portia-cli"))
        .current_dir(cwd)
        .arg("session")
        .arg("--socket")
        .arg(sock)
        .args(args)
        .output()
        .expect("invoke portia-cli session");
    assert!(
        out.status.success(),
        "portia-cli session {:?} failed:\nstdout: {}\nstderr: {}",
        args,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "invalid JSON stdout on {:?}: {:?} ({e})",
            args,
            String::from_utf8_lossy(&out.stdout)
        )
    })
}

struct DaemonGuard {
    sock: std::path::PathBuf,
}

impl Drop for DaemonGuard {
    fn drop(&mut self) {
        if self.sock.exists() {
            let _ = Command::new(env!("CARGO_BIN_EXE_portia-cli"))
                .arg("session")
                .arg("--socket")
                .arg(&self.sock)
                .arg("shutdown-daemon")
                .output();
        }
        let _ = std::fs::remove_file(&self.sock);
        let mut lock1 = self.sock.as_os_str().to_os_string();
        lock1.push(".lock");
        let _ = std::fs::remove_file(std::path::PathBuf::from(lock1));
        let mut lock2 = self.sock.as_os_str().to_os_string();
        lock2.push(".spawn.lock");
        let _ = std::fs::remove_file(std::path::PathBuf::from(lock2));
    }
}

#[test]
fn unrepresentable_cartridges_are_rejected_before_daemon_contact_or_spawn() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::net::UnixListener;

    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let warm = dir.path().join("warm.sock");
    let cold = dir.path().join("cold.sock");
    let listener = UnixListener::bind(&warm).unwrap();
    listener.set_nonblocking(true).unwrap();
    for (bad, lookalike, reason) in [
        (
            OsStr::from_bytes(b"cart-\xff.json"),
            "cart-\u{fffd}.json",
            "UTF-8",
        ),
        (OsStr::new("cart.json "), "cart.json", "round-trip"),
    ] {
        let path = dir.path().join(bad);
        std::fs::write(&path, b"original").unwrap();
        std::fs::write(dir.path().join(lookalike), b"different").unwrap();
        for socket in [&warm, &cold] {
            let output = Command::new(env!("CARGO_BIN_EXE_portia-cli"))
                .args(["session", "--socket"])
                .arg(socket)
                .args(["open", "--db", ":memory:", "--cartridge"])
                .arg(&path)
                .output()
                .unwrap();
            assert!(!output.status.success());
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(stderr.contains(reason), "{stderr}");
        }
    }
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
    assert!(!cold.exists());
    assert!(!dir.path().join("cold.sock.spawn.lock").exists());
}

#[test]
fn cli_session_subcommands_autospawn_unix_socket_daemon_and_drive_full_lifecycle() {
    let td = tempfile::tempdir().unwrap();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos();
    let sock =
        std::path::PathBuf::from(format!("/tmp/prt-e2e-{}-{nanos}.sock", std::process::id()));
    assert!(
        sock.as_os_str().as_encoded_bytes().len() <= 60,
        "test socket path must stay well under Darwin 103-byte SUN_LEN ceiling"
    );
    let _guard = DaemonGuard { sock: sock.clone() };

    let worker_py = td.path().join("mock_unix_worker.py");
    std::fs::write(&worker_py, MOCK_UNIX_SESSION_WORKER_PY).unwrap();
    let cart_08b = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .unwrap()
        .join("artifacts/portia_v3_unified_cartridge_08b_base.json");
    let worker_cmd = format!("python3 {} {}", worker_py.display(), cart_08b.display());

    let db_path = td.path().join("accounts.sqlite");
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE accounts (id INTEGER PRIMARY KEY, owner TEXT NOT NULL, balance INT NOT NULL);
             INSERT INTO accounts VALUES (1, 'Inanna', 100);",
        )
        .unwrap();

    assert!(
        !sock.exists(),
        "socket must not exist before `session open`"
    );

    // 1. `session open` auto-spawns detached `portia-cli rpc --unix-socket <sock>` and opens `s-1`!
    let catalog_id = "Qwen/Qwen3.5-0.8B-Base";
    std::fs::create_dir_all(td.path().join(catalog_id)).unwrap();
    let opened = run_session_cli_in(
        td.path(),
        &sock,
        &[
            "open",
            "--db",
            &db_path.display().to_string(),
            "--label",
            "unix-accounts",
            "--model",
            "0.8b-base",
            "--cartridge",
            cart_08b.to_str().unwrap(),
            "--capture-layer",
            "22",
            "--worker-cmd",
            &worker_cmd,
        ],
    );
    assert!(
        sock.exists(),
        "daemon socket must exist after `session open`"
    );
    assert_eq!(opened["session_id"], json!("s-1"));
    assert_eq!(opened["model"], catalog_id);
    assert_eq!(opened["label"], json!("unix-accounts"));
    assert_eq!(opened["state"], json!("idle"));

    // 2. `session list` shows `s-1` on the warm background daemon.
    let listed = run_session_cli(&sock, &["list"]);
    assert_eq!(listed["count"], json!(1));
    assert_eq!(listed["sessions"][0]["session_id"], json!("s-1"));

    // 3. `session prompt s-1 ...` pauses on `[MODE: Write]` (`write_sql_confirm`),
    //    `session resume s-1 --revise ...` re-pauses on revised SQL, and `session resume s-1 --approve` commits!
    let paused = run_session_cli(&sock, &["prompt", "s-1", "Credit +25 to account 1."]);
    assert_eq!(paused["status"], json!("awaiting_ask_reply"));
    assert_eq!(paused["breakpoint"]["widget"], json!("write_sql_confirm"));
    assert_eq!(
        paused["breakpoint"]["sql"],
        json!("UPDATE accounts SET balance = balance + 10 WHERE id = 1")
    );

    let revised_pause = run_session_cli(
        &sock,
        &[
            "resume",
            "s-1",
            "--revise",
            "Use +25 instead of +10 on account 1",
        ],
    );
    assert_eq!(revised_pause["status"], json!("awaiting_ask_reply"));
    assert_eq!(
        revised_pause["breakpoint"]["widget"],
        json!("write_sql_confirm")
    );
    assert_eq!(
        revised_pause["breakpoint"]["sql"],
        json!("UPDATE accounts SET balance = balance + 25 WHERE id = 1")
    );

    let resumed = run_session_cli(&sock, &["resume", "s-1", "--approve"]);
    assert_eq!(resumed["status"], json!("completed"));
    assert_eq!(resumed["writes_committed"], json!(1));

    let disk_bal = SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), true)
        .unwrap()
        .query_readonly(
            "SELECT balance FROM accounts WHERE id = 1",
            SqlQueryBudget::default(),
            None,
        )
        .unwrap()
        .rows[0][0]
        .as_i64()
        .unwrap();
    assert_eq!(disk_bal, 125);

    // 4. `session query s-1 "<SQL>"` verifies live ground-truth rows without touching KV,
    //    plus `--isolate-copy --yolo` sandbox execution without confirmation pause:
    let queried = run_session_cli(
        &sock,
        &[
            "query",
            "s-1",
            "SELECT id, owner, balance FROM accounts WHERE id = 1",
        ],
    );
    assert_eq!(queried["session_id"], json!("s-1"));
    assert_eq!(queried["columns"], json!(["id", "owner", "balance"]));
    assert_eq!(queried["row_count"], json!(1));
    assert_eq!(queried["rows"], json!([[1, "Inanna", 125]]));

    let mutating_out = Command::new(env!("CARGO_BIN_EXE_portia-cli"))
        .args([
            "session",
            "--socket",
            sock.to_str().unwrap(),
            "query",
            "s-1",
            "DELETE FROM accounts",
        ])
        .output()
        .expect("invoke mutating session query");
    assert!(
        !mutating_out.status.success(),
        "session query must reject mutating SQL"
    );

    let s2_open = run_session_cli(
        &sock,
        &[
            "open",
            "--db",
            &db_path.display().to_string(),
            "--cartridge",
            cart_08b.to_str().unwrap(),
            "--isolate-copy",
            "--yolo",
            "--caller",
            "subagent",
        ],
    );
    assert_eq!(s2_open["session_id"], json!("s-2"));
    assert_eq!(s2_open["model"], catalog_id);
    assert_eq!(s2_open["shared_worker_sessions"], json!(2));
    let s2_yolo_done = run_session_cli(&sock, &["prompt", "s-2", "Run yolo_sandbox_credit"]);
    assert_eq!(s2_yolo_done["status"], json!("completed"));
    assert_eq!(s2_yolo_done["writes_committed"], json!(1));
    let ipc = run_session_cli(&sock, &["inspect", "s-2"]);
    let (ipc_socket, ipc_rest) = portia_sql_types::SqlSessionSocket::strip_system_envelope(
        ipc["spans"][0]["raw_text"].as_str().unwrap(),
    )
    .expect("valid IPC session socket");
    assert_eq!(ipc_rest, "");
    assert!(ipc_socket.current_date.is_some());
    assert_eq!(
        ipc_socket,
        portia_sql_types::SqlSessionSocket {
            dialect: portia_sql_types::SqlDialectKind::Sqlite,
            access: portia_sql_types::SessionAccessMode::ReadWrite,
            caller: portia_sql_types::InteractionChannel::SubagentIpc,
            current_date: ipc_socket.current_date,
        }
    );
    let s2_q = run_session_cli(
        &sock,
        &["query", "s-2", "SELECT balance FROM accounts WHERE id = 1"],
    );
    assert_eq!(s2_q["rows"], json!([[175]]));
    assert_eq!(
        run_session_cli(&sock, &["close", "s-2"])["status"],
        json!("closed")
    );

    // Original database remains at 125 after `--isolate-copy --yolo` sandbox closes:
    let orig_after_s2 = run_session_cli(
        &sock,
        &["query", "s-1", "SELECT balance FROM accounts WHERE id = 1"],
    );
    assert_eq!(orig_after_s2["rows"], json!([[125]]));

    // 5. `session inspect s-1 --tokens --norms`, `session reset s-1`, `session close s-1`, `session shutdown-daemon`.
    let inspected = run_session_cli(&sock, &["inspect", "s-1", "--tokens", "--norms"]);
    assert_eq!(inspected["session_id"], json!("s-1"));
    let (s1_socket, s1_rest) = portia_sql_types::SqlSessionSocket::strip_system_envelope(
        inspected["spans"][0]["raw_text"].as_str().unwrap(),
    )
    .expect("valid colleague session socket");
    assert_eq!(s1_rest, "");
    assert!(s1_socket.current_date.is_some());
    assert_eq!(
        s1_socket,
        portia_sql_types::SqlSessionSocket {
            dialect: portia_sql_types::SqlDialectKind::Sqlite,
            access: portia_sql_types::SessionAccessMode::ReadWrite,
            caller: portia_sql_types::InteractionChannel::HumanColleague,
            current_date: s1_socket.current_date,
        }
    );
    let context = inspected["concatenated_raw_context"].as_str().unwrap();
    assert_eq!(context.matches("<|im_start|>system\n").count(), 1);
    assert!(!context.contains("<|im_start|>assistant\n<think>"));
    assert!(!context.contains("Weigh the database evidence."));
    assert!(context.contains("\nPlan: Inspect accounts.\n"));
    let active_spans = inspected["spans"].as_array().unwrap();
    assert!(active_spans
        .iter()
        .any(|span| span["phase"] == "ThinkingBody"
            && span["raw_text"] == "Weigh the database evidence."));
    let active_tokens: u64 = active_spans
        .iter()
        .map(|span| span["token_count"].as_u64().unwrap())
        .sum();
    assert_eq!(inspected["total_tokens_in_trace"], json!(active_tokens));
    let settled_tokens = inspected["total_tokens_in_kv"].as_u64().unwrap();
    assert!(settled_tokens > 0 && settled_tokens < active_tokens);
    assert_eq!(
        inspected["spans"][0]["captured_pre_mlp_l2_norms"],
        json!([10.0])
    );
    assert!(inspected["spans"][0]["token_ids"].as_array().is_some());

    let reset = run_session_cli(&sock, &["reset", "s-1"]);
    assert_eq!(reset["status"], json!("reset"));
    assert_eq!(reset["total_tokens_in_kv"], json!(0));

    let closed = run_session_cli(&sock, &["close", "s-1"]);
    assert_eq!(closed["status"], json!("closed"));
    assert_eq!(closed["remaining_sessions"], json!(0));

    let shut = run_session_cli(&sock, &["shutdown-daemon"]);
    assert_eq!(shut["status"], json!("shutting_down"));

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while sock.exists() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(
        !sock.exists(),
        "Unix socket must be unlinked after `shutdown-daemon`"
    );
}
