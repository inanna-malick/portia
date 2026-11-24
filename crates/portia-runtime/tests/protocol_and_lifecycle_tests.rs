//! Protocol wire serialization, token-budget/cancellation termination, warm-session KV
//! preservation (`ResetTaskState`), JSONL trace logging, and `Drop` subprocess reaping tests.

mod common;

use common::{MockDomainEnv, RecordedOp, ScriptedWorker};
use portia_compiler::model_identity::{
    default_cartridge_filename, normalize_model_identifier, resolve_worker_python_bin,
};
use portia_compiler::wire_layer::LayerMap;
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{
    CartridgeBank, KvPrefillDisposition, LayerIndex, LotlNormalizedWireChunk, Mode, PenOwner,
};
use portia_runtime::stdio_client::SharedStdioWorkerHandle;
use portia_runtime::{
    drive_episode_with_worker, CaptureRequest, CapturedLayerState, CartridgeSelection,
    EpisodeConfig, EpisodeMachine, EpisodeYield, MountedCartridgeState, RunCompletionState,
    SessionOutcomeStatus, SessionResetPolicy, SessionRunError, StdioQwenWorkerClient,
    WorkerRequest, WorkerResponse, WorkerTransport,
};
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

#[test]
fn worker_request_and_response_serde_roundtrip_multi_layer_capture_and_aliases() {
    let prefill_req = WorkerRequest::Prefill {
        token_batches: Vec::new(),
        bank: CartridgeBank::OrientTrunk,
        pen: PenOwner::HarnessPen,
        text: LotlNormalizedWireChunk::normalize("<|im_start|>assistant\n<think>\n[MODE:", None),
        reset_kv: true,
        capture_layers: vec![10, 22],
        capture_sites: Vec::new(),
        capture_residual: true,
    };
    let json = serde_json::to_value(&prefill_req).expect("serialize prefill");
    assert_eq!(json["op"], "prefill");
    assert_eq!(json["reset_kv"], true);
    assert_eq!(json["capture_layers"], serde_json::json!([10, 22]));
    assert!(json.get("capture_sites").is_none());
    assert_eq!(json["capture_residual"], true);
    let decoded: WorkerRequest = serde_json::from_value(json).expect("deserialize prefill");
    assert_eq!(decoded, prefill_req);

    // When `capture_layers` is empty and `capture_residual` is false, wire JSON stays minimal:
    let minimal_consume = WorkerRequest::ConsumeToken {
        bank: CartridgeBank::Base,
        pen: PenOwner::PayloadPen,
        token_id: 198,
        capture_layers: Vec::new(),
        capture_sites: Vec::new(),
        capture_residual: false,
    };
    let min_val = serde_json::to_value(&minimal_consume).expect("serialize minimal consume");
    assert!(min_val.get("capture_layers").is_none());
    assert!(min_val.get("capture_residual").is_none());

    // Legacy `begin_task` wire alias deserializes cleanly to `WorkerRequest::ResetTaskState`:
    let legacy_begin: WorkerRequest =
        serde_json::from_str(r#"{"op":"begin_task"}"#).expect("begin_task alias");
    assert_eq!(legacy_begin, WorkerRequest::ResetTaskState);

    // `WorkerResponse::RuntimeMetadata` wire keys (`"OrientTrunk"`, `"ModePayload:Read"`, `"Base"` stripped):
    let meta: WorkerResponse = serde_json::from_value(serde_json::json!({
        "status": "runtime_metadata",
        "provenance": { "requested_model": "Qwen/Qwen3.5-0.8B-Base", "cartridge_mounted": true },
        "available_banks": ["Base", "OrientTrunk", "ModePayload:Read", "Prefill:Schema"]
    }))
    .expect("runtime_metadata deserialize");
    let WorkerResponse::RuntimeMetadata {
        available_banks, ..
    } = &meta
    else {
        panic!("expected RuntimeMetadata");
    };
    assert!(!available_banks.contains(&CartridgeBank::Base));
    assert!(available_banks.contains(&CartridgeBank::OrientTrunk));
    assert!(available_banks.contains(&CartridgeBank::ModePayload(Mode::Read)));
    let meta_roundtrip: WorkerResponse =
        serde_json::from_str(&serde_json::to_string(&meta).expect("ser")).expect("de");
    assert_eq!(meta_roundtrip, meta);

    // Multi-layer `captured_layers` roundtrip on `WorkerResponse::Prefilled`:
    let mut layers = LayerMap::new();
    layers.insert(
        LayerIndex(22),
        CapturedLayerState {
            pre_mlp: vec![1.5, -2.0],
            residual: Some(vec![0.25, 0.75]),
        },
    );
    let mut sites = portia_compiler::wire_layer::SiteMap::new();
    sites.insert(
        portia_core::LoopSiteCoord::new(LayerIndex(17), portia_core::VisitIndex(2)),
        CapturedLayerState {
            pre_mlp: vec![0.5],
            residual: None,
        },
    );
    let resp = WorkerResponse::Prefilled {
        token_ids: vec![58, 22098, 25],
        captured_layers: layers,
        captured_sites: sites,
        captured_pre_mlp: None,
        top_token_ids: vec![18104, 5140],
    };
    let resp_json = serde_json::to_value(&resp).expect("ser resp");
    assert_eq!(resp_json["captured_layers"]["22"]["pre_mlp"], serde_json::json!([1.5, -2.0]));
    assert_eq!(resp_json["captured_sites"]["17@2"]["pre_mlp"], serde_json::json!([0.5]));
    let resp_back: WorkerResponse = serde_json::from_value(resp_json).expect("de resp");
    assert_eq!(resp_back, resp);

    // `WorkerRequest::CloneKvSlot` and `WorkerResponse::KvSlotCloned` wire roundtrip:
    let clone_req = WorkerRequest::CloneKvSlot {
        src_kv_slot: "trunk".to_string(),
        dst_kv_slot: "branch_a".to_string(),
        dst_role_bank: None,
        reprefill_spans: Vec::new(),
    };
    let clone_wire = clone_req
        .to_wire_json_with_slot(Some("ambient_ignored"))
        .expect("serialize clone_kv_slot");
    let clone_val: serde_json::Value = serde_json::from_str(&clone_wire).expect("parse clone json");
    assert_eq!(
        clone_val,
        serde_json::json!({
            "op": "clone_kv_slot",
            "src_kv_slot": "trunk",
            "dst_kv_slot": "branch_a"
        })
    );
    let clone_req_back: WorkerRequest = serde_json::from_value(clone_val).expect("de clone req");
    assert_eq!(clone_req_back, clone_req);

    let clone_resp = WorkerResponse::KvSlotCloned {
        src_kv_slot: "trunk".to_string(),
        dst_kv_slot: "branch_a".to_string(),
        existed: true,
        reprefilled: false,
        seq_len: 0,
    };
    let clone_resp_json = serde_json::to_value(&clone_resp).expect("ser clone resp");
    assert_eq!(
        clone_resp_json,
        serde_json::json!({
            "status": "kv_slot_cloned",
            "src_kv_slot": "trunk",
            "dst_kv_slot": "branch_a",
            "existed": true,
            "reprefilled": false,
            "seq_len": 0
        })
    );
    let clone_resp_back: WorkerResponse =
        serde_json::from_value(clone_resp_json).expect("de clone resp");
    assert_eq!(clone_resp_back, clone_resp);
}

#[test]
fn token_budget_exhaustion_cancellation_and_warm_session_reset_policy() {
    // 1. Token budget exhaustion returns typed `SessionRunError::TokenBudgetExceeded`:
    let mut env = MockDomainEnv::default();
    let mut worker = ScriptedWorker::new(BankResolutionPolicy::UnpatchedBaseTrunk);
    worker.push_turn(Mode::Probe, "Long plan.", "SHOW TABLES;", false);
    let tight_cfg = EpisodeConfig {
        max_tokens_per_turn: 2, // Mode::Probe alone needs 3 tokens (" PRO", "BE", "]") + Plan + Payload!
        ..EpisodeConfig::default()
    };
    let mut machine = EpisodeMachine::new("List tables.", tight_cfg);
    let err = machine
        .poll_step(&mut env, &mut worker)
        .expect_err("must exhaust 2-token budget");
    let budget_err = err.downcast_ref::<SessionRunError>().expect("SessionRunError");
    assert!(matches!(
        budget_err,
        SessionRunError::TokenBudgetExceeded {
            tokens_generated: 2,
            token_budget: 2,
            ..
        }
    ));

    // 2. Cancellation flag aborts cleanly with `SessionRunError::Cancelled`:
    let cancel_flag = AtomicBool::new(true);
    let mut env2 = MockDomainEnv::default();
    let mut worker2 = ScriptedWorker::new(BankResolutionPolicy::UnpatchedBaseTrunk);
    worker2.push_turn(Mode::Probe, "Plan.", "SHOW TABLES;", false);
    let cancel_err = drive_episode_with_worker(
        &mut env2,
        &mut worker2,
        "List tables.",
        EpisodeConfig::default(),
        Some(&cancel_flag),
        |_, _| unreachable!(),
        |_| {},
    )
    .expect_err("must cancel");
    assert!(matches!(
        cancel_err.downcast_ref::<SessionRunError>(),
        Some(SessionRunError::Cancelled { .. })
    ));

    // 3. `SessionResetPolicy::PreserveWarmSessionKv` issues `ResetTaskState` (`reset_kv: false`),
    //    preserving catalog discovery from task 1 across task 2!
    let mut warm_env = MockDomainEnv {
        yolo: true,
        catalog_probed: true,
        version: 5,
        ..MockDomainEnv::default()
    };
    let mut warm_worker = ScriptedWorker::new(BankResolutionPolicy::AllRequestedMounted);
    warm_worker.push_turn(
        Mode::Write,
        "Mutate row on warm session.",
        "UPDATE accounts SET balance = 50 WHERE id = 7;",
        false,
    );
    warm_worker.push_turn(
        Mode::Read,
        "Verify row on warm session.",
        "SELECT balance FROM accounts WHERE id = 7;",
        false,
    );
    warm_worker.push_turn(
        Mode::Result,
        "Done.",
        r#"{"rows":[],"summary":"warm task ok"}"#,
        false,
    );
    let warm_cfg = EpisodeConfig {
        base_ui_turn_index: 4,
        reset_policy: SessionResetPolicy::PreserveWarmSessionKv,
        ..EpisodeConfig::default()
    };
    let mut warm_machine = EpisodeMachine::new("Follow-up task.", warm_cfg);
    let EpisodeYield::Finished { receipt } = warm_machine
        .poll_step(&mut warm_env, &mut warm_worker)
        .expect("warm task")
    else {
        panic!("expected Finished");
    };
    assert_eq!(receipt.status, SessionOutcomeStatus::Completed);
    assert_eq!(warm_worker.ops[0], RecordedOp::ResetTaskState);
    assert!(matches!(
        &warm_worker.ops[1],
        RecordedOp::Prefill { reset_kv: false, .. }
    ));

    // 4. IncompleteTurnLimit when `max_turns` is reached after a committed write -> `FailedAfterChanges`:
    let mut limit_env = MockDomainEnv {
        yolo: true,
        catalog_probed: true,
        ..MockDomainEnv::default()
    };
    let mut limit_worker = ScriptedWorker::new(BankResolutionPolicy::UnpatchedBaseTrunk);
    limit_worker.push_turn(
        Mode::Write,
        "Mutate without time left to verify/report.",
        "UPDATE accounts SET balance = 1 WHERE id = 7;",
        false,
    );
    let mut limit_machine = EpisodeMachine::new(
        "Update.",
        EpisodeConfig {
            max_turns: 1,
            reset_policy: SessionResetPolicy::PreserveWarmSessionKv,
            ..EpisodeConfig::default()
        },
    );
    let EpisodeYield::Finished { receipt: lim_rec } = limit_machine
        .poll_step(&mut limit_env, &mut limit_worker)
        .expect("reaches max_turns cleanly")
    else {
        panic!("expected Finished");
    };
    assert_eq!(lim_rec.status, SessionOutcomeStatus::FailedAfterChanges);
    let _ = RunCompletionState::Clean;
}

#[test]
fn stdio_client_drop_reaps_child_and_writes_jsonl_trace() {
    let dir = tempfile::tempdir().expect("tempdir");
    let pid_file = dir.path().join("worker.pid");
    let trace_file = dir.path().join("session_trace.jsonl");
    let cmd = format!(
        "python3 -u -c 'import json, os, pathlib, sys, time; pathlib.Path({:?}).write_text(str(os.getpid())); line = sys.stdin.readline(); print(json.dumps({{\"status\":\"runtime_metadata\",\"provenance\":{{\"requested_model\":\"m\"}},\"available_banks\":[\"OrientTrunk\"]}}), flush=True); time.sleep(30)'",
        pid_file.display().to_string()
    );
    let pid: u32 = {
        let mut client = StdioQwenWorkerClient::spawn_shell(&cmd).expect("spawn worker");
        client.set_trace_jsonl(&trace_file).expect("open trace");
        client
            .handshake_runtime_metadata("Qwen/Qwen3.5-0.8B-Base")
            .expect("handshake");
        assert!(client.has_manifest_bank(CartridgeBank::OrientTrunk));
        assert_eq!(
            client.mounted_cartridge(),
            &MountedCartridgeState::LoadedManifest {
                available_banks: BTreeSet::from([CartridgeBank::OrientTrunk]),
            }
        );
        client
            .trace_record(serde_json::json!({"event": "ready"}))
            .expect("write trace");
        std::fs::read_to_string(&pid_file)
            .expect("read pid")
            .trim()
            .parse()
            .expect("parse pid")
    };
    // `client` dropped (`kill()` + `wait()`): verify JSONL trace written and child reaped.
    let trace_raw = std::fs::read_to_string(&trace_file).expect("read trace");
    let trace_val: serde_json::Value = serde_json::from_str(trace_raw.trim()).expect("json trace");
    assert_eq!(trace_val["event"], "ready");
    assert_eq!(trace_val["task_id"], 0);
    assert!(!Path::new(&format!("/proc/{pid}")).exists() || {
        std::fs::read_to_string(format!("/proc/{pid}/stat"))
            .map(|s| s.contains(" Z "))
            .unwrap_or(true)
    });

    assert!(CartridgeSelection::from_optional_str(Some("none")).is_unpatched_base());
    assert_eq!(
        CartridgeSelection::from_optional_str(None),
        CartridgeSelection::DefaultForModel
    );
    let _ = RelayPhase::ModeLabel;
}

#[test]
fn shared_stdio_worker_handle_multiplexes_kv_slots_and_resolves_venv_and_9b_cartridge() {
    assert_eq!(normalize_model_identifier("9b-base"), "Qwen/Qwen3.5-9B-Base");
    assert_eq!(
        default_cartridge_filename(Some("Qwen/Qwen3.5-9B-Base")),
        Some("portia_v3_unified_cartridge_9b_base.json")
    );
    assert_eq!(
        default_cartridge_filename(Some("9b-base")),
        Some("portia_v3_unified_cartridge_9b_base.json")
    );

    let fake_repo = tempfile::tempdir().expect("tempdir");
    let venv_bin = fake_repo.path().join(".venv/bin");
    let scripts_dir = fake_repo.path().join("scripts");
    std::fs::create_dir_all(&venv_bin).unwrap();
    std::fs::create_dir_all(&scripts_dir).unwrap();
    let py_path = venv_bin.join("python");
    std::fs::write(&py_path, "#!/bin/sh\nexit 0\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&py_path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let script_path = scripts_dir.join("portia_qwen_stdio_worker.py");
    std::fs::write(&script_path, "").unwrap();
    assert_eq!(
        resolve_worker_python_bin(None, Some(&script_path), None, None, None),
        py_path.display().to_string()
    );
    assert_eq!(
        resolve_worker_python_bin(Some("/custom/py"), Some(&script_path), None, None, None),
        "/custom/py"
    );

    let log_file = fake_repo.path().join("ops.jsonl");
    let worker_py = fake_repo.path().join("mock_slot_worker.py");
    std::fs::write(
        &worker_py,
        format!(
            "import json, pathlib, sys\nlog_p = pathlib.Path({:?})\nslots = {{}}\nfor line in sys.stdin:\n    if not line.strip(): continue\n    req = json.loads(line)\n    with log_p.open('a') as f: f.write(json.dumps(req) + '\\n')\n    slot, op = req.get('kv_slot') or 'default', req.get('op')\n    if op == 'drop_kv_slot':\n        resp = {{'status':'kv_slot_dropped','kv_slot':slot,'existed':slots.pop(slot, None) is not None}}\n    elif op == 'reset_session':\n        slots[slot] = []; resp = {{'status':'prefilled','token_ids':[]}}\n    elif op == 'prefill' and 'token_batches' in req:\n        resp = {{'status':'prefilled', 'token_ids':[tid for batch in req['token_batches'] for tid in batch]}}\n    elif op == 'prefill':\n        tid = 100 + len(slots.setdefault(slot, [])); slots[slot].append(tid)\n        layers = {{'22':{{'pre_mlp':[float(tid)]}}}} if req.get('capture_layers') else {{}}\n        resp = {{'status':'prefilled','token_ids':[tid],'captured_layers':layers}}\n    else:\n        resp = {{'status':'prefilled','token_ids':[]}}\n    print(json.dumps(resp), flush=True)\n",
            log_file.display().to_string()
        ),
    ).unwrap();

    let client = Arc::new(Mutex::new(
        StdioQwenWorkerClient::spawn_shell(&format!("python3 {}", worker_py.display())).unwrap(),
    ));
    let batches = [vec![31, 42], vec![19]];
    {
        let mut direct = client.lock().unwrap();
        direct.set_capture_layer(Some(22));
        direct.select_kv_slot("direct-replay");
        direct.prefill_token_batches(
            CartridgeBank::Base, PenOwner::PayloadPen, &batches, KvPrefillDisposition::ResetSessionKv,
        ).unwrap();
    }
    let mut s1 = SharedStdioWorkerHandle::new(Arc::clone(&client), "s-1");
    let mut s2 = SharedStdioWorkerHandle::new(client, "s-2");
    s1.set_capture_layer(Some(22));
    assert_eq!(s1.shared_session_count(), 2);
    s1.reset_session().unwrap();
    s2.reset_session().unwrap();
    let out1 = s1.prefill(
        CartridgeBank::Base, PenOwner::HarnessPen,
        LotlNormalizedWireChunk::normalize("alpha", None),
        KvPrefillDisposition::AppendIntraTurnKv, &CaptureRequest::none(),
    ).unwrap();
    assert_eq!(out1.token_ids, vec![100]);
    assert_eq!(s1.take_captured_layer_trace().len(), 1);
    assert!(s2.take_captured_layer_trace().is_empty());
    s1.prefill_token_batches(
        CartridgeBank::Base, PenOwner::PayloadPen, &batches, KvPrefillDisposition::AppendIntraTurnKv,
    ).unwrap();
    drop(s1);
    assert_eq!(s2.shared_session_count(), 1);
    drop(s2);

    let logged: Vec<serde_json::Value> = std::fs::read_to_string(&log_file)
        .unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let replay: Vec<_> = logged.iter().filter(|req| req.get("token_batches").is_some()).collect();
    assert_eq!(replay.len(), 2);
    for (req, slot, reset) in [(replay[0], "direct-replay", true), (replay[1], "s-1", false)] {
        assert_eq!(req["token_batches"], serde_json::json!(batches));
        assert_eq!(req["kv_slot"], slot);
        assert_eq!(req["reset_kv"], reset);
        assert!(req.get("capture_layers").is_none());
    }
    assert!(logged.iter().any(|r| r["op"] == "drop_kv_slot" && r["kv_slot"] == "s-1"));
    assert!(!logged.iter().any(|r| r["op"] == "drop_kv_slot" && r["kv_slot"] == "s-2"));
}

#[test]
fn stdio_client_and_scripted_worker_select_clone_and_drop_kv_slots_with_branch_isolation() {
    let dir = tempfile::tempdir().expect("tempdir");
    let log_file = dir.path().join("clone_ops.jsonl");
    let worker_py = dir.path().join("mock_clone_worker.py");
    std::fs::write(
        &worker_py,
        format!(
            concat!(
                "import json, pathlib, sys\n",
                "log_p = pathlib.Path({:?})\n",
                "slots = {{'default': []}}\n",
                "for line in sys.stdin:\n",
                "    if not line.strip(): continue\n",
                "    req = json.loads(line)\n",
                "    with log_p.open('a') as f: f.write(json.dumps(req) + '\\n')\n",
                "    op = req.get('op')\n",
                "    if op == 'clone_kv_slot':\n",
                "        src = (req.get('src_kv_slot') or 'default').strip() or 'default'\n",
                "        dst = req['dst_kv_slot'].strip()\n",
                "        if src == dst:\n",
                "            existed = src in slots\n",
                "        elif src in slots:\n",
                "            slots[dst] = list(slots[src])\n",
                "            existed = True\n",
                "        else:\n",
                "            slots[dst] = []\n",
                "            existed = False\n",
                "        resp = {{'status': 'kv_slot_cloned', 'src_kv_slot': src, 'dst_kv_slot': dst, 'existed': existed}}\n",
                "    elif op == 'drop_kv_slot':\n",
                "        s = (req.get('kv_slot') or 'default').strip() or 'default'\n",
                "        resp = {{'status': 'kv_slot_dropped', 'kv_slot': s, 'existed': slots.pop(s, None) is not None}}\n",
                "    elif op == 'prefill':\n",
                "        s = (req.get('kv_slot') or 'default').strip() or 'default'\n",
                "        hist = [] if req.get('reset_kv') else list(slots.get(s, []))\n",
                "        toks = [ord(c) for c in req.get('text', '')]\n",
                "        hist.extend(toks)\n",
                "        slots[s] = hist\n",
                "        layers = {{'22': {{'pre_mlp': [float(sum(hist)), float(len(hist))]}}}} if req.get('capture_layers') else {{}}\n",
                "        resp = {{'status': 'prefilled', 'token_ids': toks, 'captured_layers': layers}}\n",
                "    else:\n",
                "        resp = {{'status': 'prefilled', 'token_ids': []}}\n",
                "    print(json.dumps(resp), flush=True)\n"
            ),
            log_file.display().to_string()
        ),
    )
    .unwrap();

    let mut client =
        StdioQwenWorkerClient::spawn_shell(&format!("python3 {}", worker_py.display())).unwrap();

    // 1. Default `active_kv_slot` is `None`: outgoing requests omit `"kv_slot"` cleanly.
    assert_eq!(client.active_kv_slot(), None);
    client
        .prefill_untraced(
            CartridgeBank::Base,
            PenOwner::HarnessPen,
            LotlNormalizedWireChunk::normalize("hi", None),
            KvPrefillDisposition::ResetSessionKv,
        )
        .unwrap();

    // 2. Select `"trunk"`, prefill shared multi-turn prefix, and fork `"branch_a"` + `"branch_b"`:
    client.select_kv_slot("trunk");
    assert_eq!(client.active_kv_slot(), Some("trunk"));
    client
        .prefill_untraced(
            CartridgeBank::Base,
            PenOwner::HarnessPen,
            LotlNormalizedWireChunk::normalize("TRUNK:", None),
            KvPrefillDisposition::ResetSessionKv,
        )
        .unwrap();
    assert!(client.clone_kv_slot("trunk", "branch_a").unwrap());
    assert!(client.clone_kv_slot("trunk", "branch_b").unwrap());
    assert!(!client.clone_kv_slot("missing_src", "empty_branch").unwrap());
    assert!(client.clone_kv_slot("trunk", "   ").is_err());

    // 3. Mutate `"branch_a"`, then step `"branch_b"` and compare against `"oracle"` single-slot prefill:
    client.select_kv_slot("branch_a");
    client
        .prefill_untraced(
            CartridgeBank::Base,
            PenOwner::HarnessPen,
            LotlNormalizedWireChunk::normalize("SELECT_STAR", None),
            KvPrefillDisposition::AppendIntraTurnKv,
        )
        .unwrap();

    client.select_kv_slot("branch_b");
    let cap = CaptureRequest::pre_mlp([22]);
    let branch_b_out = client
        .prefill(
            CartridgeBank::Base,
            PenOwner::HarnessPen,
            LotlNormalizedWireChunk::normalize("NARROW", None),
            KvPrefillDisposition::AppendIntraTurnKv,
            &cap,
        )
        .unwrap();

    client.select_kv_slot("oracle");
    client
        .prefill_untraced(
            CartridgeBank::Base,
            PenOwner::HarnessPen,
            LotlNormalizedWireChunk::normalize("TRUNK:", None),
            KvPrefillDisposition::ResetSessionKv,
        )
        .unwrap();
    let oracle_out = client
        .prefill(
            CartridgeBank::Base,
            PenOwner::HarnessPen,
            LotlNormalizedWireChunk::normalize("NARROW", None),
            KvPrefillDisposition::AppendIntraTurnKv,
            &cap,
        )
        .unwrap();
    assert_eq!(branch_b_out, oracle_out);

    // Dropping the active slot resets `active_kv_slot` back to `None`:
    assert!(client.drop_kv_slot("oracle").unwrap());
    assert_eq!(client.active_kv_slot(), None);
    drop(client);

    let logged: Vec<serde_json::Value> = std::fs::read_to_string(&log_file)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(logged[0].get("kv_slot").is_none());
    assert_eq!(logged[1]["kv_slot"], "trunk");
    assert_eq!(logged[2]["op"], "clone_kv_slot");
    assert!(logged[2].get("kv_slot").is_none());

    // 4. Verify `WorkerTransport` slot cloning and isolation on `ScriptedWorker`:
    let mut mock = ScriptedWorker::new(BankResolutionPolicy::UnpatchedBaseTrunk);
    mock.select_kv_slot("trunk");
    let _ = mock
        .prefill(
            CartridgeBank::Base,
            PenOwner::HarnessPen,
            LotlNormalizedWireChunk::normalize("PFX", None),
            KvPrefillDisposition::ResetSessionKv,
            &cap,
        )
        .unwrap();
    assert!(mock.clone_kv_slot("trunk", "b1").unwrap());
    assert!(mock.clone_kv_slot("trunk", "b2").unwrap());
    mock.select_kv_slot("b1");
    let _ = mock
        .prefill(
            CartridgeBank::Base,
            PenOwner::HarnessPen,
            LotlNormalizedWireChunk::normalize("NOISE", None),
            KvPrefillDisposition::AppendIntraTurnKv,
            &cap,
        )
        .unwrap();
    mock.select_kv_slot("b2");
    let b2_cap = mock
        .prefill(
            CartridgeBank::Base,
            PenOwner::HarnessPen,
            LotlNormalizedWireChunk::normalize("TARGET", None),
            KvPrefillDisposition::AppendIntraTurnKv,
            &cap,
        )
        .unwrap();
    assert_eq!(b2_cap.captured_layers[&LayerIndex(22)].pre_mlp[0], 2202.0 + 11.0 * 0.1);
    assert!(mock.drop_kv_slot("b2").unwrap());
    assert_eq!(mock.active_kv_slot, "default");
}

#[test]
fn inkling_launcher_defaults_and_site_aware_cartridge_probe_validate_cleanly() {
    let (_py, argv) = portia_runtime::resolve_default_worker_argv("inkling-2-mini", None)
        .expect("Inkling must default to unpatched Base W_0 without --cartridge");
    assert!(
        argv[0].ends_with("scripts/portia_inkling_stdio_worker.py"),
        "expected Inkling stdio worker script, got {:?}",
        argv
    );
    assert_eq!(argv[2], "thinkingmachines/Inkling-2-Mini");
    assert_eq!(argv[4], "none");

    let dir = tempfile::tempdir().expect("tempdir");
    let valid_site_cart = dir.path().join("inkling_site_cart.json");
    std::fs::write(
        &valid_site_cart,
        serde_json::json!({
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 4,
            "widened_slots": 2,
            "banks": {
                "OrientTrunk": {
                    "17@2": [{
                        "slot_lo": 4,
                        "slot_hi": 5,
                        "w_gate": [[1.0, 0.0, 0.0, 0.0]],
                        "w_up": [[0.0, 1.0, 0.0, 0.0]],
                        "w_down": [[0.0], [0.0], [1.0], [0.0]]
                    }]
                },
                "ExoPayload:rg": {
                    "5": [{
                        "slot_lo": 5,
                        "slot_hi": 6,
                        "w_gate": [[0.5, 0.0, 0.0, 0.0]],
                        "w_up": [[0.0, 0.5, 0.0, 0.0]],
                        "w_down": [[0.0], [0.0], [0.5], [0.0]]
                    }]
                }
            }
        })
        .to_string(),
    )
    .unwrap();
    portia_runtime::validate_explicit_cartridge_path(&valid_site_cart)
        .expect("17@2 and ExoPayload:rg site manifest must validate cleanly");

    let invalid_zero_visit = dir.path().join("bad_zero_visit.json");
    std::fs::write(
        &invalid_zero_visit,
        serde_json::json!({
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 4,
            "widened_slots": 2,
            "banks": {
                "OrientTrunk": {
                    "17@0": [{
                        "slot_lo": 4,
                        "slot_hi": 5,
                        "w_gate": [[1.0, 0.0, 0.0, 0.0]],
                        "w_up": [[0.0, 1.0, 0.0, 0.0]],
                        "w_down": [[0.0], [0.0], [1.0], [0.0]]
                    }]
                }
            }
        })
        .to_string(),
    )
    .unwrap();
    assert!(
        portia_runtime::validate_explicit_cartridge_path(&invalid_zero_visit).is_err(),
        "non-canonical 17@0 site key must fail closed"
    );
}

#[test]
fn http_inkling_worker_client_falls_back_v1_rpc_to_rpc_resolves_banks_and_drops_forked_slots() {
    use portia_compiler::model_identity::WorkerLaunchOptions;
    use portia_runtime::{
        connect_configured_http_worker, is_http_worker_url, is_remote_worker_target,
        ConfiguredWorkerClient, HttpInklingWorkerClient, DEFAULT_INKLING_SPAN_RPC_TIMEOUT_SECS,
    };
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;

    assert_eq!(DEFAULT_INKLING_SPAN_RPC_TIMEOUT_SECS, 1_800);
    assert!(is_http_worker_url("http://127.0.0.1:18880"));
    assert!(is_http_worker_url("https://worker.internal:18880/rpc"));
    assert!(!is_http_worker_url("python3 scripts/portia_inkling_stdio_worker.py"));
    assert!(!is_remote_worker_target(None, Some("http://127.0.0.1:18880/rpc")));
    assert!(!is_remote_worker_target(None, Some("http://localhost:18880")));
    assert!(is_remote_worker_target(None, Some("http://10.24.0.9:18880/rpc")));
    assert!(is_remote_worker_target(Some("ssh gpu-box python3 worker.py"), None));

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock http daemon");
    let addr = listener.local_addr().expect("local_addr");
    let seen_paths_and_ops: Arc<Mutex<Vec<(String, serde_json::Value)>>> =
        Arc::new(Mutex::new(Vec::new()));
    let fail_metadata = Arc::new(AtomicBool::new(false));

    let seen_clone = Arc::clone(&seen_paths_and_ops);
    let fail_meta_clone = Arc::clone(&fail_metadata);
    let server_handle = std::thread::spawn(move || {
        while let Ok((mut stream, _)) = listener.accept() {
            let mut reader = BufReader::new(&stream);
            let mut req_line = String::new();
            if reader.read_line(&mut req_line).unwrap_or(0) == 0 || req_line.trim().is_empty() {
                continue;
            }
            let parts: Vec<&str> = req_line.split_whitespace().collect();
            if parts.len() < 2 {
                continue;
            }
            let path = parts[1].to_string();
            let mut content_len = 0usize;
            loop {
                let mut hdr = String::new();
                if reader.read_line(&mut hdr).unwrap_or(0) == 0 || hdr == "\r\n" || hdr == "\n" {
                    break;
                }
                if let Some((k, v)) = hdr.split_once(':') {
                    if k.trim().eq_ignore_ascii_case("content-length") {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                }
            }
            let mut body_bytes = vec![0u8; content_len];
            if content_len > 0 && reader.read_exact(&mut body_bytes).is_err() {
                continue;
            }
            if path == "/shutdown" {
                let resp = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
                let _ = stream.write_all(resp);
                return;
            }
            let val: serde_json::Value =
                serde_json::from_slice(&body_bytes).unwrap_or(serde_json::Value::Null);
            seen_clone.lock().unwrap().push((path.clone(), val.clone()));

            if path == "/v1/rpc" {
                let not_found = b"HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: 23\r\nConnection: close\r\n\r\n{\"error\":\"not_found\"}\r\n";
                let _ = stream.write_all(not_found);
                continue;
            }

            let op = val.get("op").and_then(|v| v.as_str()).unwrap_or("");
            let out_json = match op {
                "runtime_metadata" => {
                    if fail_meta_clone.load(std::sync::atomic::Ordering::Relaxed) {
                        serde_json::json!({
                            "status": "error",
                            "message": "handshake failure simulated"
                        })
                    } else {
                        serde_json::json!({
                            "jsonrpc": "2.0",
                            "id": 1,
                            "result": {
                                "status": "runtime_metadata",
                                "provenance": { "requested_model": "thinkingmachines/Inkling-2-Mini" },
                                "available_banks": ["OrientTrunk", "ExoPayload:rg"]
                            }
                        })
                    }
                }
                "drop_kv_slot" => serde_json::json!({
                    "status": "kv_slot_dropped",
                    "kv_slot": val.get("kv_slot").and_then(|s| s.as_str()).unwrap_or("default"),
                    "existed": true
                }),
                _ => serde_json::json!({
                    "status": "prefilled",
                    "token_ids": [11, 22]
                }),
            };
            let body_str = out_json.to_string();
            let http_resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body_str.len(),
                body_str
            );
            let _ = stream.write_all(http_resp.as_bytes());
        }
    });

    // 1. Explicit `/v1/rpc` URL automatically falls back to `/rpc` on HTTP 404 and updates
    //    `ShellWorkerAllBanks` -> `LoadedManifest` from `RuntimeMetadata.available_banks`:
    let launch_opts = WorkerLaunchOptions {
        model_family: Some("inkling".to_string()),
        allow_cartridge_model_mismatch: false,
        trace_jsonl: None,
    };
    let base_client: HttpInklingWorkerClient = connect_configured_http_worker(
        "thinkingmachines/Inkling-2-Mini",
        None,
        &format!("http://{addr}/v1/rpc"),
        "none",
        false,
        &launch_opts,
    )
    .expect("connect_configured_http_worker via /v1/rpc -> /rpc fallback");

    assert_eq!(
        base_client.mounted_cartridge(),
        &MountedCartridgeState::LoadedManifest {
            available_banks: BTreeSet::from([
                CartridgeBank::OrientTrunk,
                CartridgeBank::ExoPayload(portia_core::exo::ExoChannel::Rg),
            ]),
        }
    );

    // 2. Forked slot handle stamps `job0_root` on requests and emits `drop_kv_slot` when dropped:
    {
        let mut forked = ConfiguredWorkerClient::Http(base_client.fork_kv_slot("job0_root"));
        let out = forked
            .prefill(
                CartridgeBank::OrientTrunk,
                PenOwner::HarnessPen,
                LotlNormalizedWireChunk::normalize("hello", None),
                KvPrefillDisposition::ResetSessionKv,
                &CaptureRequest::none(),
            )
            .expect("forked http prefill");
        assert_eq!(out.token_ids, vec![11, 22]);
    }
    let _ = base_client.active_kv_slot();

    // 3. Fail-closed `RuntimeMetadata` handshake error on `inkling` workers:
    fail_metadata.store(true, std::sync::atomic::Ordering::Relaxed);
    let handshake_err = connect_configured_http_worker(
        "thinkingmachines/Inkling-2-Mini",
        None,
        &format!("http://{addr}/rpc"),
        "none",
        false,
        &launch_opts,
    )
    .expect_err("inkling worker must fail closed when describe_runtime errors");
    assert!(
        handshake_err.to_string().contains("handshake")
            || handshake_err.to_string().contains("error"),
        "unexpected error: {handshake_err:#}"
    );

    if let Ok(mut stop_sock) = std::net::TcpStream::connect(addr) {
        let _ = stop_sock.write_all(b"POST /shutdown HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
    }
    let _ = server_handle.join();

    let recorded = seen_paths_and_ops.lock().unwrap();
    assert!(
        recorded.iter().any(|(p, _)| p == "/v1/rpc"),
        "must try /v1/rpc first when explicitly passed"
    );
    assert!(
        recorded
            .iter()
            .any(|(p, v)| p == "/rpc" && v["op"] == "prefill" && v["kv_slot"] == "job0_root"),
        "must latch onto /rpc and tag kv_slot=job0_root: {recorded:?}"
    );
    assert!(
        recorded
            .iter()
            .any(|(p, v)| p == "/rpc" && v["op"] == "drop_kv_slot" && v["kv_slot"] == "job0_root"),
        "forked HttpInklingWorkerClient must drop job0_root on Drop: {recorded:?}"
    );
}

#[cfg(unix)]
#[test]
fn stdio_spawn_shell_process_group_reaps_spawned_grandchild_on_drop() {
    let dir = tempfile::tempdir().expect("tempdir");
    let grandchild_pid_file = dir.path().join("grandchild.pid");
    let cmd = format!(
        concat!(
            "python3 -u -c '",
            "import json, pathlib, subprocess, sys, time; ",
            "gc = subprocess.Popen([\"sleep\", \"60\"]); ",
            "pathlib.Path({:?}).write_text(str(gc.pid)); ",
            "sys.stdin.readline(); ",
            "print(json.dumps({{\"status\":\"runtime_metadata\",\"provenance\":{{\"requested_model\":\"m\"}},\"available_banks\":[]}}), flush=True); ",
            "time.sleep(60)'"
        ),
        grandchild_pid_file.display().to_string()
    );

    let gc_pid: i32 = {
        let mut client = StdioQwenWorkerClient::spawn_shell(&cmd).expect("spawn_shell");
        client
            .handshake_runtime_metadata("Qwen/Qwen3.5-0.8B-Base")
            .expect("handshake");
        assert_eq!(
            client.mounted_cartridge(),
            &MountedCartridgeState::UnpatchedBaseTrunk
        );
        std::fs::read_to_string(&grandchild_pid_file)
            .expect("read grandchild pid")
            .trim()
            .parse()
            .expect("parse grandchild pid")
    };

    // Wait briefly for kernel process-group SIGKILL delivery and verify grandchild is gone.
    for _ in 0..20 {
        let alive = Path::new(&format!("/proc/{gc_pid}")).exists()
            && !std::fs::read_to_string(format!("/proc/{gc_pid}/stat"))
                .map(|s| s.contains(" Z "))
                .unwrap_or(true);
        if !alive {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    let still_running = Path::new(&format!("/proc/{gc_pid}")).exists()
        && !std::fs::read_to_string(format!("/proc/{gc_pid}/stat"))
            .map(|s| s.contains(" Z "))
            .unwrap_or(true);
    assert!(
        !still_running,
        "process_group(0) + killpg(SIGKILL) must reap grandchild pid {gc_pid} on Drop"
    );
}
