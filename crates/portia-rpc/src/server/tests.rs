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
    if op == "runtime_metadata":
        resp = {{"status": "runtime_metadata", "provenance": {{"cartridge_mounted": False, "cartridge_sha256": None}}}}
    elif op == "drop_kv_slot":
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
fn session_inspect_uses_the_manifest_profile_pinned_at_open() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = dir.path().join("cartridge.json");
    std::fs::write(
        &manifest,
        json!({
            "model_id": "Qwen/Qwen3.5-2B-Base",
            "base_intermediate_size": 6144,
            "widened_slots": 17
        })
        .to_string(),
    )
    .unwrap();

    let mock_worker = dir.path().join("profile_worker.py");
    std::fs::write(
        &mock_worker,
        r#"import hashlib, json, pathlib, sys
sha = hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest()
for line in sys.stdin:
    op = json.loads(line)["op"]
    if op == "runtime_metadata":
        reply = {"status": "runtime_metadata", "provenance": {
            "cartridge_mounted": False,
            "cartridge_sha256": sha,
            "cartridge_path": sys.argv[1],
            "resolved_model_family": "Qwen/Qwen3.5-2B-Base"
        }}
    elif op == "drop_kv_slot":
        reply = {"status": "kv_slot_dropped", "kv_slot": "s-1", "existed": True}
    else:
        reply = {"status": "prefilled", "token_ids": []}
    print(json.dumps(reply), flush=True)
"#,
    )
    .unwrap();

    let server = SessionFleetServer::new(RpcServerCliArgs {
        default_model: "acme/custom-4b".to_owned(),
        default_cartridge: None,
        worker_cmd: Some(format!(
            "python3 -u {} {}",
            mock_worker.display(),
            manifest.display()
        )),
        model_family: None,
        allow_cartridge_model_mismatch: true,
    });
    let open = server.dispatch_rpc_request(
        json!(1),
        "session.open",
        Some(json!({ "db": ":memory:", "cartridge": manifest })),
    );
    assert!(matches!(open.outcome, JsonRpcOutcome::Result(_)), "{open:?}");

    std::fs::remove_file(&manifest).unwrap();
    let inspect = server.dispatch_rpc_request(
        json!(2),
        "session.inspect",
        Some(json!({ "session_id": "s-1" })),
    );
    let JsonRpcOutcome::Result(value) = inspect.outcome else {
        panic!("expected inspect result: {inspect:?}");
    };
    let provenance = &value["runtime_provenance"];
    assert_eq!(provenance["architecture_profile"], "Qwen35Hybrid");
    assert_eq!(provenance["base_intermediate_size"], 6144);
    assert_eq!(provenance["widened_slots"], 17);
}

#[test]
fn epoch_mount_reason_only_labels_qwen35_newline_ids() {
    use crate::inspect::{
        describe_epoch_mount_trigger, ModelScaleSpec, RecordedContextSpan, SessionSpanKind,
    };
    use portia_core::relay::RelayPhase;
    use portia_core::{CartridgeBank, Mode, PenOwner};

    let bank = CartridgeBank::ModePayload(Mode::Read);
    let span = RecordedContextSpan {
        global_span_index: 0,
        kind: SessionSpanKind::RelayPenSpan {
            turn_index: 1,
            span_index: 0,
            phase: RelayPhase::PostModePrefill,
        },
        pen: PenOwner::HarnessPen,
        producer_bank: None,
        mounted_bank: bank,
        phase_bank: bank,
        token_start: 0,
        token_end: 1,
        token_ids: vec![portia_core::bpe::TOKEN_NEWLINE],
        raw_text: "\n".into(),
        captured_norms: Vec::new(),
    };
    for (model, show_token_id) in [
        ("2b-base", true),
        ("Qwen/Qwen3-32B", false),
        ("thinkingmachines/Inkling-2-Mini", false),
        ("acme-4b", false),
    ] {
        let scale = ModelScaleSpec::from_model_name(model);
        let reason = describe_epoch_mount_trigger(&span, None, &scale);
        assert_eq!(reason.contains("tid=198"), show_token_id, "{reason}");
        assert!(reason.contains("Switched"), "{reason}");
    }
}

#[test]
fn model_scale_only_assigns_geometry_to_supported_families() {
    use crate::inspect::{ArchitectureProfileKind, ModelScaleSpec};

    for identity in [
        "",
        "acme-4b",
        "acme/custom-4b",
        "acme/Qwen3.5-4B",
        "Qwen/Qwen3.5-5B",
    ] {
        let profile = ModelScaleSpec::from_model_name(identity);
        assert_eq!(
            profile.architecture_profile,
            ArchitectureProfileKind::Unknown,
            "{identity}"
        );
        assert_eq!(profile.num_layers, 0);
        assert_eq!(profile.widened_slots, 0);
        assert!(profile.orient_site_coord.is_none());
        assert!(profile.payload_site_ranges.is_empty());
    }

    let hybrid = ModelScaleSpec::from_model_name("4b-base");
    assert_eq!(
        hybrid.architecture_profile,
        ArchitectureProfileKind::Qwen35Hybrid
    );
    assert_eq!(hybrid.num_layers, 32);
    let dense = ModelScaleSpec::from_model_name("Qwen/Qwen3-32B");
    assert_eq!(dense.architecture_profile, ArchitectureProfileKind::Qwen3Dense);
    assert_eq!(dense.deltanet_layers, 0);
    assert_eq!(dense.gqa_layers, 64);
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
        "import json, sys\nfor line in sys.stdin:\n    if not line.strip(): continue\n    req = json.loads(line)\n    if req.get('op') == 'runtime_metadata': print(json.dumps({'status':'runtime_metadata','provenance':{'cartridge_mounted':False,'cartridge_sha256':None}}), flush=True)\n    else: print(json.dumps({'status':'prefilled','token_ids':[]}), flush=True)\n",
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
    assert_eq!(
        q_val["completeness"],
        json!({ "status": "complete_rows", "count": 2 })
    );
    assert!(q_val.get("limit_hit").is_none());
    assert_eq!(q_val["db_version"], json!(0));

    let empty_resp = server.dispatch_rpc_request(
        json!(21),
        "session.query",
        Some(json!({ "session_id": "s-1", "sql": "SELECT name FROM widgets WHERE id = 999" })),
    );
    let JsonRpcOutcome::Result(empty_val) = empty_resp.outcome else {
        panic!("expected empty session.query result: {empty_resp:?}");
    };
    assert_eq!(empty_val["row_count"], json!(0));
    assert_eq!(
        empty_val["completeness"],
        json!({ "status": "complete_empty" })
    );
    assert!(empty_val.get("limit_hit").is_none());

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
    if op == "runtime_metadata":
        resp = {{"status": "runtime_metadata", "provenance": {{"cartridge_mounted": False, "cartridge_sha256": None}}}}
    elif op == "drop_kv_slot":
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
    let invalid_open = json!({ "db": ":memory:", "read_only": true, "yolo": true });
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

#[test]
fn wire_rejects_relative_paths_with_32602_and_preserves_distinct_local_snapshot_revs() {
    use crate::inspect::ModelScaleSpec;
    use crate::protocol::JSONRPC_INVALID_PARAMS;
    use crate::session::canonicalize_client_db_target_with_base;
    use portia_core::CartridgeRequestSpec;
    use std::path::Path;

    let dir = tempfile::tempdir().unwrap();
    let rev_a = dir
        .path()
        .join("models--Qwen--Qwen3.5-2B-Base/snapshots/1111111111111111111111111111111111111111");
    let rev_b = dir
        .path()
        .join("models--Qwen--Qwen3.5-2B-Base/snapshots/2222222222222222222222222222222222222222");
    std::fs::create_dir_all(&rev_a).unwrap();
    std::fs::create_dir_all(&rev_b).unwrap();

    let model_log = dir.path().join("models_seen.txt");
    let mock_py = dir.path().join("snap_worker.py");
    std::fs::write(
        &mock_py,
        format!(
            r#"import json, os, pathlib, sys
pathlib.Path({:?}).open("a").write(f"{{os.getpid()}}\n")
for line in sys.stdin:
    if not line.strip(): continue
    req = json.loads(line)
    op = req.get("op")
    if op == "runtime_metadata":
        resp = {{"status": "runtime_metadata", "provenance": {{"cartridge_mounted": False, "cartridge_sha256": None}}}}
    elif op == "drop_kv_slot":
        resp = {{"status": "kv_slot_dropped", "kv_slot": req.get("kv_slot", "default"), "existed": True}}
    else:
        resp = {{"status": "prefilled", "token_ids": []}}
    print(json.dumps(resp), flush=True)
"#,
            model_log.display().to_string()
        ),
    )
    .unwrap();

    let server = SessionFleetServer::new(RpcServerCliArgs {
        default_model: "2b-base".to_string(),
        default_cartridge: None,
        worker_cmd: Some(format!("python3 -u {}", mock_py.display())),
        model_family: None,
        allow_cartridge_model_mismatch: false,
    });

    for non_canonical in [
        json!({ "db": "relative.sqlite", "cartridge": "none" }),
        json!({ "db": "sqlite:relative.sqlite", "cartridge": "none" }),
        json!({ "db": "sqlite://relative.sqlite", "cartridge": "none" }),
        json!({ "db": "/tmp/../unnormalized.sqlite", "cartridge": "none" }),
        json!({ "db": ":memory:", "cartridge": "artifacts/rel.json" }),
        json!({ "db": ":memory:", "cartridge": "none", "model": "./models--Qwen--Qwen3.5-2B-Base/snapshots/1111111111111111111111111111111111111111" }),
    ] {
        let resp = server.dispatch_rpc_request(json!(1), "session.open", Some(non_canonical.clone()));
        match resp.outcome {
            JsonRpcOutcome::Error(err) => {
                assert_eq!(
                    err.code, JSONRPC_INVALID_PARAMS,
                    "expected -32602 on {non_canonical}: {err:?}"
                );
            }
            JsonRpcOutcome::Result(val) => {
                panic!("expected -32602 rejection on {non_canonical}, got {val}");
            }
        }
    }

    assert_eq!(
        canonicalize_client_db_target_with_base("sub/local.sqlite", Path::new("/work/proj"))
            .unwrap(),
        "/work/proj/sub/local.sqlite"
    );
    assert_eq!(
        canonicalize_client_db_target_with_base(
            "sqlite:sub/local.sqlite?mode=rwc",
            Path::new("/work/proj")
        )
        .unwrap(),
        "sqlite:///work/proj/sub/local.sqlite?mode=rwc"
    );
    assert_eq!(
        canonicalize_client_db_target_with_base(":memory:", Path::new("/work/proj")).unwrap(),
        ":memory:"
    );

    let defaults = RpcServerCliArgs {
        default_model: "2b-base".to_string(),
        default_cartridge: None,
        worker_cmd: None,
        model_family: None,
        allow_cartridge_model_mismatch: false,
    };
    let rev_a_str = rev_a.display().to_string();
    let rev_b_str = rev_b.display().to_string();
    let key_a = WorkerPoolKey::resolve_from_spec(
        &rev_a_str,
        &CartridgeRequestSpec::AutoDefaultForModel,
        &defaults,
    );
    let key_b = WorkerPoolKey::resolve_from_spec(
        &rev_b_str,
        &CartridgeRequestSpec::AutoDefaultForModel,
        &defaults,
    );
    assert_ne!(
        key_a, key_b,
        "distinct local checkpoint snapshot directories must never collide in WorkerPoolKey"
    );
    assert_eq!(key_a.normalized_model, rev_a_str);
    assert_eq!(key_b.normalized_model, rev_b_str);

    let scale_a = ModelScaleSpec::from_model_name(&rev_a_str);
    assert_eq!(scale_a.canonical_family, "Qwen/Qwen3.5-2B-Base");
    assert_eq!(scale_a.scale_badge, "2B-Base");

    let open_a = server.dispatch_rpc_request(
        json!(10),
        "session.open",
        Some(json!({ "db": ":memory:", "cartridge": "none", "model": rev_a_str })),
    );
    let JsonRpcOutcome::Result(val_a) = open_a.outcome else {
        panic!("open revA failed: {open_a:?}");
    };
    assert_eq!(val_a["model"], json!(rev_a_str));

    let open_b = server.dispatch_rpc_request(
        json!(11),
        "session.open",
        Some(json!({ "db": ":memory:", "cartridge": "none", "model": rev_b_str })),
    );
    let JsonRpcOutcome::Result(val_b) = open_b.outcome else {
        panic!("open revB failed: {open_b:?}");
    };
    assert_eq!(val_b["model"], json!(rev_b_str));

    let spawned_pids: Vec<String> = std::fs::read_to_string(&model_log)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(
        spawned_pids.len(),
        2,
        "revA and revB must spawn distinct worker processes rather than collapsing to one pool slot"
    );
}

#[test]
fn post_approve_failure_and_cancel_preserve_committed_write_receipt_and_unverified_tables() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("durable.sqlite");
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE ledger (id INTEGER PRIMARY KEY, balance INTEGER NOT NULL);
             INSERT INTO ledger VALUES (1, 100);",
        )
        .unwrap();

    let resets_log = dir.path().join("resets.log");
    let worker_py = dir.path().join("fail_after_approve_worker.py");
    std::fs::write(
        &worker_py,
        format!(
            r#"import json, pathlib, sys
def turn(m_tid, m_str, p_tid, plan, y_tid, pay, tag):
    return [(m_tid, f" {{m_str}}", [m_tid]), (60, "]", [60]), (p_tid, f"{{plan}}\n", [p_tid, 198]), (y_tid, pay, [y_tid]), (198, f"\n{{tag}}", [198, 523])]

SCRIPT = [
    turn(5140, "PROBE", 100, "Probe ledger.", 200, "DESCRIBE ledger;", "</sql>"),
    turn(18104, "READ", 101, "Read ledger.", 201, "SELECT id, balance FROM ledger WHERE id = 1", "</sql>"),
    turn(37272, "WRITE", 102, "Credit +50.", 202, "UPDATE ledger SET balance = 150 WHERE id = 1", "</sql>"),
]
t_idx = k_idx = 0
fail_next_sample = False

for line in sys.stdin:
    if not line.strip(): continue
    req = json.loads(line)
    op = req.get("op")
    text = req.get("text", "")
    if op == "runtime_metadata":
        resp = {{"status": "runtime_metadata", "provenance": {{"cartridge_mounted": False, "cartridge_sha256": None}}}}
    elif op == "reset_session":
        pathlib.Path({:?}).open("a").write("reset_session\n")
        t_idx = k_idx = 0
        fail_next_sample = False
        resp = {{"status": "prefilled", "token_ids": []}}
    elif op == "begin_task":
        t_idx = k_idx = 0
        fail_next_sample = False
        resp = {{"status": "prefilled", "token_ids": []}}
    elif op == "prefill":
        if '"rows_affected":1' in text or '"rows_affected": 1' in text:
            fail_next_sample = True
        resp = {{"status": "prefilled", "token_ids": [1, 2]}}
    elif op == "sample_token":
        if fail_next_sample:
            resp = {{"status": "error", "message": "synthetic post-approve generation crash"}}
        else:
            tid, piece, tids = SCRIPT[t_idx][k_idx]
            k_idx += 1
            if k_idx >= len(SCRIPT[t_idx]):
                t_idx += 1; k_idx = 0
            resp = {{"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}}
    elif op == "consume_token":
        resp = {{"status": "consumed_token", "token_ids": [int(req["token_id"])]}}
    elif op == "drop_kv_slot":
        resp = {{"status": "kv_slot_dropped", "kv_slot": req.get("kv_slot", "default"), "existed": True}}
    else:
        resp = {{"status": "prefilled", "token_ids": []}}
    print(json.dumps(resp), flush=True)
"#,
            resets_log.display().to_string()
        ),
    )
    .unwrap();

    let server = SessionFleetServer::new(RpcServerCliArgs {
        default_model: "0.8b-base".to_string(),
        default_cartridge: None,
        worker_cmd: Some(format!("python3 -u {}", worker_py.display())),
        model_family: None,
        allow_cartridge_model_mismatch: false,
    });

    let open = server.dispatch_rpc_request(
        json!(1),
        "session.open",
        Some(json!({ "db": db_path.display().to_string(), "cartridge": "none" })),
    );
    assert!(matches!(open.outcome, JsonRpcOutcome::Result(_)));

    let paused = server.dispatch_rpc_request(
        json!(2),
        "session.prompt",
        Some(json!({ "session_id": "s-1", "prompt": "Credit +50 to id 1." })),
    );
    let JsonRpcOutcome::Result(p_val) = paused.outcome else {
        panic!("expected write breakpoint: {paused:?}");
    };
    assert_eq!(p_val["status"], json!("awaiting_ask_reply"));

    let resets_before = std::fs::read_to_string(&resets_log)
        .unwrap_or_default()
        .lines()
        .count();

    let failed_resume = server.dispatch_rpc_request(
        json!(3),
        "session.resume",
        Some(json!({ "session_id": "s-1", "decision": "ALLOW" })),
    );
    let JsonRpcOutcome::Error(err) = failed_resume.outcome else {
        panic!("expected post-approve error, got: {failed_resume:?}");
    };
    assert_eq!(err.code, JSONRPC_DOMAIN_ERROR);
    assert!(
        err.message.contains("committed write(s)"),
        "error message must highlight committed write: {}",
        err.message
    );
    let data = err.data.expect("error.data must preserve committed write receipt");
    assert_eq!(data["writes_committed"], json!(1));
    assert_eq!(data["db_version_before"], json!(0));
    assert_eq!(data["db_version"], json!(1));
    assert_eq!(data["turns"].as_array().unwrap().len(), 3);

    let resets_after = std::fs::read_to_string(&resets_log)
        .unwrap_or_default()
        .lines()
        .count();
    assert!(
        resets_after > resets_before,
        "post-approve step failure must call worker.reset_session()"
    );

    let entry = server.lookup_entry(&SessionId::new("s-1")).unwrap();
    {
        let guard = entry.session.lock().unwrap();
        assert!(
            !guard.driver.write_ledger().unverified_mutated_tables.is_empty(),
            "unverified_mutated_tables must remain populated when post-approve turn fails before verification Read"
        );
    }
}

#[test]
fn rpc_cancel_and_reset_preserve_write_verification_seal_and_ignore_external_sqlite_writers() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("orders_rpc.sqlite");
    let mode_mask_log = dir.path().join("mode_masks.jsonl");
    let worker_ops_log = dir.path().join("worker_ops.txt");
    let worker_py = dir.path().join("rpc_ledger_worker.py");

    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE orders (order_id INTEGER PRIMARY KEY, status TEXT NOT NULL);
             INSERT INTO orders VALUES (1, 'pending'), (2, 'pending');",
        )
        .unwrap();

    std::fs::write(
        &worker_py,
        format!(
            r#"import json, pathlib, sys

mask_log = pathlib.Path({mask_log:?})
ops_log = pathlib.Path({ops_log:?})

def turn(mode_tid, mode_str, plan, payload, close_tag):
    return [
        (mode_tid, f" {{mode_str}}", [mode_tid]),
        (60, "]", [60]),
        (1001, f"{{plan}}\n", [1001, 198]),
        (2001, payload, [2001]),
        (198, f"\n{{close_tag}}", [198, 523]),
    ]

SCRIPTS = {{
    "ext_ask_cancel": [
        turn(5574, "ASK", "Clarify filter.", "Which status should I inspect?", "</to_user>"),
    ],
    "write_then_pause": [
        turn(5140, "PROBE", "Show tables.", "SHOW TABLES;", "</sql>"),
        turn(5140, "PROBE", "Describe orders.", "DESCRIBE orders;", "</sql>"),
        turn(18104, "READ", "Read orders.", "SELECT order_id, status FROM orders;", "</sql>"),
        turn(37272, "WRITE", "Ship order 1.", "UPDATE orders SET status = 'shipped' WHERE order_id = 1;", "</sql>"),
        turn(5574, "ASK", "Ask follow-up before verification.", "Should order 2 stay pending?", "</to_user>"),
    ],
    "two_writes": [
        turn(5140, "PROBE", "Show tables.", "SHOW TABLES;", "</sql>"),
        turn(5140, "PROBE", "Describe orders.", "DESCRIBE orders;", "</sql>"),
        turn(18104, "READ", "Read orders.", "SELECT order_id, status FROM orders;", "</sql>"),
        turn(37272, "WRITE", "Ship order 2.", "UPDATE orders SET status = 'shipped' WHERE order_id = 2;", "</sql>"),
        turn(18104, "READ", "Verify order 2.", "SELECT order_id, status FROM orders WHERE order_id = 2;", "</sql>"),
        turn(37272, "WRITE", "Return order 2.", "UPDATE orders SET status = 'returned' WHERE order_id = 2;", "</sql>"),
    ],
    "verify_after_cancel": [
        turn(18104, "READ", "Verify orders after cancel.", "SELECT order_id, status FROM orders WHERE order_id = 1;", "</sql>"),
        turn(27604, "RESULT", "Return verified order.", '{{"rows":[{{"order_id":1,"status":"shipped"}}],"summary":"Verified shipped."}}', "</result>"),
    ],
}}

active = SCRIPTS["ext_ask_cancel"]
t_idx = 0
tok_idx = 0

for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    ops_log.open("a").write(f"{{op}}\n")
    blob = json.dumps(req)
    for k, script in SCRIPTS.items():
        if k in blob:
            active = script
            t_idx = 0
            tok_idx = 0
    if op == "runtime_metadata":
        resp = {{"status": "runtime_metadata", "provenance": {{"cartridge_mounted": False, "cartridge_sha256": None}}}}
    elif op == "reset_session" and ops_log.with_suffix(".fail_reset").exists():
        resp = {{"status": "error", "message": "reset failed"}}
    elif op in ("reset_session", "begin_task"):
        t_idx = 0
        tok_idx = 0
        resp = {{"status": "prefilled", "token_ids": []}}
    elif op == "prefill":
        resp = {{"status": "prefilled", "token_ids": [11, 12]}}
    elif op == "sample_token":
        if req.get("phase") in ("ModeLabel", "mode_label") and req.get("grammar_spec") is not None:
            mask_log.open("a").write(json.dumps({{"turn": t_idx, "grammar": req.get("grammar_spec")}}) + "\n")
        tid, piece, tids = active[t_idx][tok_idx]
        tok_idx += 1
        if tok_idx >= len(active[t_idx]):
            t_idx += 1
            tok_idx = 0
        resp = {{"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}}
    elif op == "consume_token":
        resp = {{"status": "consumed_token", "token_ids": [int(req["token_id"])]}}
    elif op == "drop_kv_slot":
        resp = {{"status": "kv_slot_dropped", "kv_slot": req.get("kv_slot", "default"), "existed": True}}
    else:
        resp = {{"status": "error", "message": f"unexpected op: {{op}}"}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
            mask_log = mode_mask_log,
            ops_log = worker_ops_log,
        ),
    )
    .unwrap();

    let server = SessionFleetServer::new(RpcServerCliArgs {
        default_model: "0.8b-base".to_string(),
        default_cartridge: None,
        worker_cmd: Some(format!("python3 -u {}", worker_py.display())),
        model_family: None,
        allow_cartridge_model_mismatch: false,
    });

    let open = server.dispatch_rpc_request(
        json!(10),
        "session.open",
        Some(json!({
            "db": db_path.display().to_string(),
            "cartridge": "none",
            "yolo": true
        })),
    );
    let JsonRpcOutcome::Result(open_yolo_val) = open.outcome else {
        panic!("open yolo session failed: {open:?}");
    };
    let sid_yolo = open_yolo_val["session_id"].as_str().unwrap().to_string();

    // Part A: External writer commits on a second SQLite connection while Portia pauses on a
    // WriteSqlConfirm breakpoint (non-yolo session `s-2`), then caller cancels (`cancel: true`):
    let open_confirm = server.dispatch_rpc_request(
        json!(11),
        "session.open",
        Some(json!({
            "db": db_path.display().to_string(),
            "cartridge": "none"
        })),
    );
    let JsonRpcOutcome::Result(open_c_val) = open_confirm.outcome else {
        panic!("open s-2 failed: {open_confirm:?}");
    };
    let sid_confirm = open_c_val["session_id"].as_str().unwrap().to_string();

    // Pause s-2 on WriteSqlConfirm (first probe+read+write):
    let p_confirm = server.dispatch_rpc_request(
        json!(12),
        "session.prompt",
        Some(json!({ "session_id": sid_confirm, "prompt": "write_then_pause" })),
    );
    let JsonRpcOutcome::Result(pc_val) = p_confirm.outcome else {
        panic!("expected breakpoint on s-2: {p_confirm:?}");
    };
    assert_eq!(pc_val["status"], json!("awaiting_ask_reply"));

    // Concurrent external writer inserts row 99 (bumping SQLite `PRAGMA data_version`) BEFORE Portia commits anything:
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), false)
        .unwrap()
        .execute_raw_setup("INSERT INTO orders VALUES (99, 'external');")
        .unwrap();

    let cancelled_ext = server.dispatch_rpc_request(
        json!(13),
        "session.resume",
        Some(json!({ "session_id": sid_confirm, "cancel": true })),
    );
    let JsonRpcOutcome::Result(c_ext_val) = cancelled_ext.outcome else {
        panic!("expected cancel receipt: {cancelled_ext:?}");
    };
    assert_eq!(c_ext_val["writes_committed"], json!(0));
    assert!(
        c_ext_val.get("db_version_before").is_none(),
        "external writer bump must NOT attach durable-write fields on cancelled 0-write turn: {c_ext_val}"
    );

    // Part B: On yolo session `s-1`, Prompt 1 commits `Mode::Write` on `orders` and errors when
    // mock script runs out before verifying -> Prompt 2 starts and Turn 0 MUST seal `Mode::Write` (37272)
    // and `Mode::Result` (27604) while keeping `Mode::Read` (18104) legal!
    let p1 = server.dispatch_rpc_request(
        json!(20),
        "session.prompt",
        Some(json!({ "session_id": sid_yolo, "prompt": "write_then_pause" })),
    );
    // Note: in Yolo mode with YieldChitchatToPrompt, Turn 4 (`Ask`) yields cleanly BEFORE verifying `orders`!
    assert!(matches!(p1.outcome, JsonRpcOutcome::Result(_)), "{p1:?}");
    {
        let entry = server.lookup_entry(&SessionId::new(&sid_yolo)).unwrap();
        let guard = entry.session.lock().unwrap();
        assert!(guard.driver.has_unverified_writes());
        assert!(guard.driver.task_epistemic_phase().unverified_committed_write);
        let modes = guard.driver.legal_modes().unwrap();
        assert!(!modes.as_slice().contains(&portia_core::Mode::Write));
    }

    // Even if caller runs `session.reset`, `SessionDbWriteLedger` MUST stay armed!
    let rst = server.dispatch_rpc_request(
        json!(21),
        "session.reset",
        Some(json!({ "session_id": sid_yolo })),
    );
    assert!(matches!(rst.outcome, JsonRpcOutcome::Result(_)), "{rst:?}");
    {
        let entry = server.lookup_entry(&SessionId::new(&sid_yolo)).unwrap();
        let mut guard = entry.session.lock().unwrap();
        assert!(
            guard.driver.has_unverified_writes(),
            "session.reset must preserve SessionDbWriteLedger"
        );
        // Re-mark probed so Prompt 2 can immediately verify via Mode::Read and check Turn-0 mode mask:
        guard.driver.mark_all_tables_probed().unwrap();
        let modes = guard.driver.legal_modes().unwrap();
        assert!(!modes.as_slice().contains(&portia_core::Mode::Write));
        assert!(!modes.as_slice().contains(&portia_core::Mode::Result));
    }

    let _ = std::fs::remove_file(&mode_mask_log);
    let p2 = server.dispatch_rpc_request(
        json!(22),
        "session.prompt",
        Some(json!({ "session_id": sid_yolo, "prompt": "verify_after_cancel" })),
    );
    let JsonRpcOutcome::Result(p2_val) = p2.outcome else {
        panic!("Prompt 2 verification failed: {p2:?}");
    };
    assert_eq!(p2_val["status"], json!("completed"));
    let masks: Vec<serde_json::Value> = std::fs::read_to_string(&mode_mask_log)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let turn0_grammar = masks[0]["grammar"].to_string();
    assert!(
        !turn0_grammar.contains("WRITE") && !turn0_grammar.contains("RESULT"),
        "Turn 0 of Prompt 2 must seal Mode::Write and Mode::Result in mounted grammar: {turn0_grammar}"
    );
    assert!(
        turn0_grammar.contains("READ"),
        "Turn 0 of Prompt 2 must allow Mode::Read in mounted grammar: {turn0_grammar}"
    );

    // Once one write has committed, a failure resetting the worker on cancellation must
    // preserve its receipt in error.data, even though the second write never executes.
    let first = server.dispatch_rpc_request(
        json!(30),
        "session.prompt",
        Some(json!({ "session_id": sid_confirm, "prompt": "two_writes" })),
    );
    assert!(matches!(first.outcome, JsonRpcOutcome::Result(ref v) if v["status"] == "awaiting_ask_reply"), "{first:?}");
    let second = server.dispatch_rpc_request(
        json!(31),
        "session.resume",
        Some(json!({ "session_id": sid_confirm, "decision": "ALLOW" })),
    );
    assert!(matches!(second.outcome, JsonRpcOutcome::Result(ref v) if v["status"] == "awaiting_ask_reply"), "{second:?}");
    std::fs::write(worker_ops_log.with_extension("fail_reset"), "").unwrap();
    let cancelled = server.dispatch_rpc_request(
        json!(32),
        "session.resume",
        Some(json!({ "session_id": sid_confirm, "cancel": true })),
    );
    let JsonRpcOutcome::Error(err) = cancelled.outcome else {
        panic!("expected cleanup error: {cancelled:?}");
    };
    let data = err.data.expect("cleanup error carries cancellation receipt");
    assert_eq!(data["writes_committed"], json!(1));
    let receipt = data["turns"].as_array().unwrap().iter()
        .find_map(|turn| turn.get("write_commit_receipt"))
        .expect("approved write carries its typed receipt");
    assert_eq!(receipt["rows_affected"], json!(1));
    assert_eq!(receipt["mutated_tables"], json!(["orders"]));
}

#[test]
fn qwen3_dense_scale_profiles_and_worker_pool_digest_invalidation() {
    use crate::inspect::{ArchitectureProfileKind, ModelScaleSpec};
    use portia_core::CartridgeRequestSpec;

    let expected_qwen3 = [
        ("Qwen/Qwen3-0.6B-Base", 28usize, 1024usize, 3072usize, 26usize, "Qwen3-0.6B-Base"),
        ("Qwen/Qwen3-1.7B", 28, 2048, 6144, 26, "Qwen3-1.7B"),
        ("Qwen/Qwen3-4B-Base", 36, 2560, 9728, 34, "Qwen3-4B-Base"),
        ("Qwen/Qwen3-8B", 36, 4096, 12288, 34, "Qwen3-8B"),
        ("Qwen/Qwen3-14B-Base", 40, 5120, 17408, 38, "Qwen3-14B-Base"),
        ("Qwen/Qwen3-32B", 64, 5120, 25600, 62, "Qwen3-32B"),
    ];
    for (name, layers, d_model, inter, router, badge) in expected_qwen3 {
        let spec = ModelScaleSpec::from_model_name(name);
        assert_eq!(spec.architecture_profile, ArchitectureProfileKind::Qwen3Dense, "{name}");
        assert_eq!(spec.num_layers, layers, "{name}");
        assert_eq!(spec.hidden_dim, d_model, "{name}");
        assert_eq!(spec.base_intermediate_size, inter, "{name}");
        assert_eq!(spec.deltanet_layers, 0, "{name}");
        assert_eq!(spec.gqa_layers, layers, "{name}");
        assert_eq!(spec.router_layer, router, "{name}");
        assert_eq!(spec.scale_badge, badge, "{name}");
    }

    // Unprefixed `"4b-base"` stays strictly `Qwen3.5-4B-Base` (`32L, M=9216, 24 DeltaNet + 8 GQA`),
    // distinct from `"qwen3-4b-base"` (`36L, M=9728, 36 GQA`):
    let q35_4b = ModelScaleSpec::from_model_name("4b-base");
    let q3_4b = ModelScaleSpec::from_model_name("qwen3-4b-base");
    assert_eq!(q35_4b.architecture_profile, ArchitectureProfileKind::Qwen35Hybrid);
    assert_eq!((q35_4b.num_layers, q35_4b.base_intermediate_size), (32, 9216));
    assert_eq!(q3_4b.architecture_profile, ArchitectureProfileKind::Qwen3Dense);
    assert_eq!((q3_4b.num_layers, q3_4b.base_intermediate_size), (36, 9728));

    // In-place cartridge file mutation at an identical path must alter `WorkerPoolKey` (`cartridge_sha256`):
    let dir = tempfile::tempdir().unwrap();
    let cart_path = dir.path().join("mutable_cartridge.json");
    std::fs::write(&cart_path, r#"{"model_id":"Qwen/Qwen3-0.6B-Base","banks":{}}"#).unwrap();
    let defaults = RpcServerCliArgs {
        default_model: "Qwen/Qwen3-0.6B-Base".to_string(),
        default_cartridge: None,
        worker_cmd: None,
        model_family: None,
        allow_cartridge_model_mismatch: false,
    };
    let spec_file = CartridgeRequestSpec::ExplicitFile(cart_path.clone());
    let key_v1 = WorkerPoolKey::resolve_from_spec("Qwen/Qwen3-0.6B-Base", &spec_file, &defaults);
    assert!(key_v1.cartridge_sha256.is_some());

    std::fs::write(
        &cart_path,
        r#"{"model_id":"Qwen/Qwen3-0.6B-Base","widened_slots":4,"banks":{}}"#,
    )
    .unwrap();
    let key_v2 = WorkerPoolKey::resolve_from_spec("Qwen/Qwen3-0.6B-Base", &spec_file, &defaults);
    assert_ne!(
        key_v1, key_v2,
        "in-place cartridge rewrite must invalidate stale WorkerPoolKey via cartridge_sha256"
    );
}
