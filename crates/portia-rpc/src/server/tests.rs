use super::*;
use crate::protocol::{JsonRpcOutcome, JSONRPC_DOMAIN_ERROR};
use portia_sql::{DbTarget, SqlxMultiDbBackend};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[test]
fn session_open_pools_shared_worker_and_enforces_max_fleet_sessions() {
    let dir = tempfile::tempdir().unwrap();
    let pid_log = dir.path().join("pids.txt");
    let mock_worker = dir.path().join("mock_worker.py");
    std::fs::write(
        &mock_worker,
        format!(
            r#"import json, os, pathlib, sys
pathlib.Path({:?}).open("a").write(f"{{os.getpid()}}\n")
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "drop_kv_slot":
        resp = {{"status": "kv_slot_dropped", "kv_slot": req.get("kv_slot", "default"), "existed": True}}
    elif op in ("reset_session", "begin_task", "prefill"):
        resp = {{"status": "prefilled", "token_ids": []}}
    else:
        resp = {{"status": "unknown_op", "op": str(op)}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
            pid_log.display().to_string()
        ),
    )
    .unwrap();

    let server = SessionFleetServer::new(RpcServerCliArgs {
        default_model: "0.8b-base".to_string(),
        default_cartridge: None,
        worker_cmd: Some(format!("python3 -u {}", mock_worker.display())),
        model_family: None,
        allow_cartridge_model_mismatch: false,
    });

    let ping = server.dispatch_rpc_request(json!(0), "ping", Some(json!({})));
    assert_eq!(ping.outcome, JsonRpcOutcome::Result(json!({"pong": true})));

    for idx in 1..=MAX_FLEET_SESSIONS {
        let resp = server.dispatch_rpc_request(
            json!(idx),
            "session.open",
            Some(json!({ "db": ":memory:", "cartridge": "none" })),
        );
        match resp.outcome {
            JsonRpcOutcome::Result(val) => {
                assert_eq!(val["session_id"], json!(format!("s-{idx}")));
                assert_eq!(val["shared_worker_sessions"], json!(idx));
            }
            JsonRpcOutcome::Error(err) => panic!("unexpected RPC error at {idx}: {err:?}"),
        }
    }

    let pids: Vec<String> = std::fs::read_to_string(&pid_log)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(
        pids.len(),
        1,
        "all 8 sessions on same model/cartridge must share 1 worker process"
    );

    let over_cap = server.dispatch_rpc_request(
        json!(99),
        "session.open",
        Some(json!({ "db": ":memory:", "cartridge": "none" })),
    );
    match over_cap.outcome {
        JsonRpcOutcome::Error(err) => {
            assert_eq!(err.code, JSONRPC_DOMAIN_ERROR);
            assert!(err.message.contains("session.close"));
        }
        JsonRpcOutcome::Result(val) => panic!("expected cap error, got result: {val}"),
    }

    let close_resp = server.dispatch_rpc_request(
        json!(100),
        "session.close",
        Some(json!({ "session_id": "s-1" })),
    );
    assert!(matches!(close_resp.outcome, JsonRpcOutcome::Result(_)));

    let listed = server.dispatch_rpc_request(json!(101), "session.list", Some(json!({})));
    let JsonRpcOutcome::Result(list_val) = listed.outcome else {
        panic!("expected list result")
    };
    assert_eq!(list_val["count"], json!(7));
    assert_eq!(list_val["sessions"][0]["shared_worker_sessions"], json!(7));

    let reopen = server.dispatch_rpc_request(
        json!(102),
        "session.open",
        Some(json!({ "db": ":memory:", "cartridge": "none" })),
    );
    match reopen.outcome {
        JsonRpcOutcome::Result(val) => {
            assert_eq!(val["session_id"], json!("s-9"));
            assert_eq!(val["shared_worker_sessions"], json!(8));
        }
        JsonRpcOutcome::Error(err) => panic!("session.open after session.close failed: {err:?}"),
    }
}

#[test]
fn session_query_executes_readonly_ground_truth_and_rejects_mutations() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("items.sqlite");
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE widgets (id INTEGER PRIMARY KEY, name TEXT, qty INTEGER);
             INSERT INTO widgets VALUES (1, 'valve', 12), (2, 'gasket', 30);",
        )
        .unwrap();
    let mock_worker = dir.path().join("noop_worker.py");
    std::fs::write(
        &mock_worker,
        "import json, sys\nfor line in sys.stdin:\n    if line.strip(): print(json.dumps({'status':'prefilled','token_ids':[]}), flush=True)\n",
    )
    .unwrap();

    let server = SessionFleetServer::new(RpcServerCliArgs {
        default_model: "0.8b-base".to_string(),
        default_cartridge: None,
        worker_cmd: Some(format!("python3 -u {}", mock_worker.display())),
        model_family: None,
        allow_cartridge_model_mismatch: false,
    });
    let open = server.dispatch_rpc_request(
        json!(1),
        "session.open",
        Some(
            json!({ "db": db_path.display().to_string(), "cartridge": "none", "isolate_db_copy": true }),
        ),
    );
    assert!(matches!(open.outcome, JsonRpcOutcome::Result(_)));

    let q_resp = server.dispatch_rpc_request(
        json!(2),
        "session.query",
        Some(
            json!({ "session_id": "s-1", "sql": "SELECT name, qty FROM widgets ORDER BY id" }),
        ),
    );
    let JsonRpcOutcome::Result(q_val) = q_resp.outcome else {
        panic!("expected session.query result: {q_resp:?}");
    };
    assert_eq!(q_val["session_id"], json!("s-1"));
    assert_eq!(q_val["columns"], json!(["name", "qty"]));
    assert_eq!(q_val["row_count"], json!(2));
    assert_eq!(q_val["rows"], json!([["valve", 12], ["gasket", 30]]));
    assert_eq!(q_val["db_version"], json!(0));

    let bad = server.dispatch_rpc_request(
        json!(3),
        "session.query",
        Some(json!({ "session_id": "s-1", "sql": "DELETE FROM widgets WHERE id = 1" })),
    );
    assert!(
        matches!(bad.outcome, JsonRpcOutcome::Error(ref e) if e.code == JSONRPC_DOMAIN_ERROR)
    );

    let inspect = server.dispatch_rpc_request(
        json!(4),
        "session.inspect",
        Some(json!({ "session_id": "s-1" })),
    );
    let JsonRpcOutcome::Result(insp) = inspect.outcome else {
        panic!("inspect failed")
    };
    assert_eq!(insp["total_tokens_in_kv"], json!(0));
    assert_eq!(insp["task_count"], json!(0));
}

#[test]
fn fine_grained_session_locking_and_dead_worker_eviction_keep_fleet_responsive() {
    let dir = tempfile::tempdir().unwrap();
    let gate_file = dir.path().join("release_s1.flag");
    let pid_file = dir.path().join("worker_pids.log");
    let worker_py = dir.path().join("blocking_and_crash_worker.py");
    std::fs::write(
        &worker_py,
        format!(
            r#"import json, os, pathlib, sys, time
pid_p = pathlib.Path({:?})
gate_p = pathlib.Path({:?})
with pid_p.open("a") as f:
    f.write(f"{{os.getpid()}}\n")
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    slot = req.get("kv_slot") or "default"
    if op == "prefill" and slot == "s-1" and "CRASH_NOW" in req.get("text", ""):
        sys.exit(137)
    if op == "prefill" and slot == "s-1" and "HOLD_GATE" in req.get("text", ""):
        deadline = time.time() + 5.0
        while not gate_p.exists() and time.time() < deadline:
            time.sleep(0.01)
        sys.exit(1)
    if op == "drop_kv_slot":
        resp = {{"status": "kv_slot_dropped", "kv_slot": slot, "existed": True}}
    else:
        resp = {{"status": "prefilled", "token_ids": [1]}}
    print(json.dumps(resp), flush=True)
"#,
            pid_file.display().to_string(),
            gate_file.display().to_string()
        ),
    )
    .unwrap();

    let db_path = dir.path().join("fleet.sqlite");
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), false)
        .unwrap()
        .execute_raw_setup("CREATE TABLE t (x INTEGER); INSERT INTO t VALUES (42);")
        .unwrap();

    let server = Arc::new(SessionFleetServer::new(RpcServerCliArgs {
        default_model: "0.8b-base".to_string(),
        default_cartridge: None,
        worker_cmd: Some(format!("python3 -u {}", worker_py.display())),
        model_family: None,
        allow_cartridge_model_mismatch: false,
    }));

    for label in ["one", "two"] {
        let r = server.dispatch_rpc_request(
            json!(label),
            "session.open",
            Some(
                json!({ "db": db_path.display().to_string(), "cartridge": "none", "label": label }),
            ),
        );
        assert!(matches!(r.outcome, JsonRpcOutcome::Result(_)));
    }

    let srv_bg = Arc::clone(&server);
    let s1_handle = std::thread::spawn(move || {
        srv_bg.dispatch_rpc_request(
            json!("p1"),
            "session.prompt",
            Some(json!({ "session_id": "s-1", "prompt": "HOLD_GATE please" })),
        )
    });
    std::thread::sleep(Duration::from_millis(80));

    let t0 = Instant::now();
    let pong = server.dispatch_rpc_request(json!("ping"), "ping", Some(json!({})));
    assert_eq!(pong.outcome, JsonRpcOutcome::Result(json!({"pong": true})));
    let list_during = server.dispatch_rpc_request(json!("list"), "session.list", Some(json!({})));
    let JsonRpcOutcome::Result(lv) = list_during.outcome else {
        panic!("list blocked/failed")
    };
    assert_eq!(lv["count"], json!(2));
    let s2_q = server.dispatch_rpc_request(
        json!("q2"),
        "session.query",
        Some(json!({ "session_id": "s-2", "sql": "SELECT x FROM t" })),
    );
    let JsonRpcOutcome::Result(qv) = s2_q.outcome else {
        panic!("s-2 query failed")
    };
    assert_eq!(qv["rows"], json!([[42]]));
    assert!(
        t0.elapsed() < Duration::from_millis(500),
        "fleet calls must not block on s-1 prompt"
    );

    std::fs::write(&gate_file, "go").unwrap();
    let s1_res = s1_handle.join().unwrap();
    assert!(matches!(s1_res.outcome, JsonRpcOutcome::Error(_)));

    let open_s3 = server.dispatch_rpc_request(
        json!("s3"),
        "session.open",
        Some(
            json!({ "db": db_path.display().to_string(), "cartridge": "none", "label": "three" }),
        ),
    );
    let JsonRpcOutcome::Result(s3_val) = open_s3.outcome else {
        panic!("expected dead pooled worker to be evicted cleanly on s-3 open: {open_s3:?}");
    };
    assert_eq!(s3_val["session_id"], json!("s-3"));
    let pids: Vec<String> = std::fs::read_to_string(&pid_file)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(
        pids.len(),
        2,
        "dead worker must be evicted and replaced on next session.open"
    );
    assert_ne!(pids[0], pids[1]);
}

#[test]
fn rpc_door_rejects_contradictory_open_and_resume_params_and_normalizes_pool_keys_and_site_probes() {
    use crate::inspect::CartridgeTopologyProbe;
    use crate::protocol::JSONRPC_INVALID_PARAMS;
    use portia_core::{CartridgeRequestSpec, LayerIndex, LoopSiteCoord, VisitIndex};

    let server = SessionFleetServer::new(RpcServerCliArgs {
        default_model: "2b-base".to_string(),
        default_cartridge: None,
        worker_cmd: Some("true".to_string()),
        model_family: None,
        allow_cartridge_model_mismatch: false,
    });

    // 1. Bug #2: `session.open` fails closed at the JSON-RPC door (`-32602`) on contradictory write policy flags:
    for invalid_open in [
        json!({ "db": ":memory:", "read_only": true, "yolo": true }),
        json!({ "db": ":memory:", "read_only": true, "max_write_rows": 10 }),
        json!({ "db": ":memory:", "max_write_rows": 0 }),
    ] {
        let resp = server.dispatch_rpc_request(json!(1), "session.open", Some(invalid_open.clone()));
        match resp.outcome {
            JsonRpcOutcome::Error(err) => {
                assert_eq!(
                    err.code, JSONRPC_INVALID_PARAMS,
                    "expected -32602 on {invalid_open}: {err:?}"
                );
            }
            JsonRpcOutcome::Result(val) => {
                panic!("expected invalid-params rejection on {invalid_open}, got {val}");
            }
        }
    }

    // 2. `session.resume` fails closed at the JSON-RPC door (`-32602`) on conflicting, empty,
    //    or invalid decision labels (`[witness]`):
    for invalid_resume in [
        json!({ "session_id": "s-1", "cancel": true, "decision": "ALLOW" }),
        json!({ "session_id": "s-1", "revise": "x", "reply": "y" }),
        json!({ "session_id": "s-1", "decision": "ALLOW", "choice": "DENY" }),
        json!({ "session_id": "s-1" }),
        json!({ "session_id": "s-1", "selected_indices": [] }),
        json!({ "session_id": "s-1", "decision": "BOGUS" }),
    ] {
        let resp =
            server.dispatch_rpc_request(json!(2), "session.resume", Some(invalid_resume.clone()));
        match resp.outcome {
            JsonRpcOutcome::Error(err) => {
                assert_eq!(
                    err.code, JSONRPC_INVALID_PARAMS,
                    "expected -32602 on {invalid_resume}: {err:?}"
                );
            }
            JsonRpcOutcome::Result(val) => {
                panic!("expected invalid-params rejection on {invalid_resume}, got {val}");
            }
        }
    }

    // 2b. `[control]`: witness-carrying `RpcMethodCall::parse_wire` accepts `index: 0` alongside
    //     empty companion DTO containers (`selected_indices: []`, `reply: ""`) as `SelectSingleIndex(0)`,
    //     and `revise: "use WHERE id = 5"` as `WriteConfirm(Revise("use WHERE id = 5"))`:
    match RpcMethodCall::parse_wire(
        "session.resume",
        Some(json!({
            "session_id": "s-1",
            "index": 0,
            "selected_indices": [],
            "reply": ""
        })),
    ) {
        Ok(RpcMethodCall::SessionResume {
            session_id,
            action,
            max_turns,
        }) => {
            assert_eq!(session_id.as_str(), "s-1");
            assert_eq!(
                action,
                portia_core::SessionResumeAction::SelectSingleIndex(0)
            );
            assert_eq!(max_turns, None);
        }
        _ => panic!("expected SessionResume(SelectSingleIndex(0))"),
    }

    match RpcMethodCall::parse_wire(
        "session.resume",
        Some(json!({
            "session_id": "s-1",
            "revise": "use WHERE id = 5"
        })),
    ) {
        Ok(RpcMethodCall::SessionResume {
            session_id,
            action,
            ..
        }) => {
            assert_eq!(session_id.as_str(), "s-1");
            assert_eq!(
                action,
                portia_core::SessionResumeAction::WriteConfirm(
                    portia_core::WriteConfirmReply::Revise("use WHERE id = 5".to_string())
                )
            );
        }
        _ => panic!("expected SessionResume(WriteConfirm(Revise(...)))"),
    }

    // Over `dispatch_rpc_request`, both `[control]` payloads pass `-32602` wire validation cleanly
    // and reach domain session lookup (`JSONRPC_DOMAIN_ERROR` because `s-1` is not open on `server`):
    for valid_control in [
        json!({ "session_id": "s-1", "index": 0, "selected_indices": [], "reply": "" }),
        json!({ "session_id": "s-1", "revise": "use WHERE id = 5" }),
    ] {
        let resp =
            server.dispatch_rpc_request(json!(3), "session.resume", Some(valid_control.clone()));
        match resp.outcome {
            JsonRpcOutcome::Error(err) => {
                assert_eq!(
                    err.code, JSONRPC_DOMAIN_ERROR,
                    "expected valid control {valid_control} to clear -32602 and reach domain lookup: {err:?}"
                );
            }
            other => panic!("expected domain error on unopened s-1, got {other:?}"),
        }
    }

    // 3. `WorkerPoolKey` canonicalizes `"2b-base"` and `"Qwen/Qwen3.5-2B-Base"` to the identical pool key:
    let defaults = RpcServerCliArgs {
        default_model: "2b-base".to_string(),
        default_cartridge: None,
        worker_cmd: None,
        model_family: Some("2b-base".to_string()),
        allow_cartridge_model_mismatch: false,
    };
    let defaults_canon = RpcServerCliArgs {
        model_family: Some("Qwen/Qwen3.5-2B-Base".to_string()),
        ..defaults.clone()
    };
    let key_alias = WorkerPoolKey::resolve_from_spec(
        "2b-base",
        &CartridgeRequestSpec::AutoDefaultForModel,
        &defaults,
    );
    let key_canon = WorkerPoolKey::resolve_from_spec(
        "Qwen/Qwen3.5-2B-Base",
        &CartridgeRequestSpec::AutoDefaultForModel,
        &defaults_canon,
    );
    assert_eq!(key_alias, key_canon);
    assert_eq!(key_alias.normalized_model, "Qwen/Qwen3.5-2B-Base");

    // 4. Unified `CartridgeTopologyProbe` parses both `"22"` layer keys and `"17@2"` site keys natively:
    let site_manifest = json!({
        "model_id": "thinkingmachines/Inkling-2-Mini",
        "base_intermediate_size": 1152,
        "widened_slots": 64,
        "banks": {
            "ExoRole:implementer": {
                "17@2": [{ "slot_lo": 1152, "slot_hi": 1168, "w_gate": [[1, 2]] }]
            },
            "ExoPayload:edit": {
                "17@2": [{ "slot_lo": 1168, "slot_hi": 1184 }],
                "23": [{ "slot_lo": 1184, "slot_hi": 1200 }]
            }
        },
        "permanent_static": {
            "12@1": [{ "slot_lo": 1200, "slot_hi": 1216 }]
        }
    });
    let probe: CartridgeTopologyProbe = serde_json::from_value(site_manifest).unwrap();
    let v17_2 = LoopSiteCoord::new(LayerIndex::new(17), VisitIndex::new(2));
    let v12_1 = LoopSiteCoord::new(LayerIndex::new(12), VisitIndex::new(1));
    let l23 = LoopSiteCoord::from_layer(LayerIndex::new(23));
    assert_eq!(probe.orient_site_and_range(), Some((v17_2, (1152, 1168))));
    assert_eq!(
        probe.payload_site_ranges(),
        vec![(v17_2, 1168, 1184), (l23, 1184, 1200)]
    );
    assert_eq!(
        probe.permanent_static_site_ranges(),
        vec![(v12_1, 1200, 1216)]
    );
}
