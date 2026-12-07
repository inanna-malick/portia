//! Protocol wire serialization, token-budget/cancellation termination, warm-session KV
//! preservation (`ResetTaskState`), JSONL trace logging, and `Drop` subprocess reaping tests.

mod common;
#[path = "protocol_and_lifecycle_tests/frontier.rs"]
mod frontier;

use common::{MockDomainEnv, RecordedOp, ScriptedWorker};
use portia_arch::model_identity::{normalize_model_identifier, resolve_worker_python_bin};
use portia_core::coords::LayerMap;
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, LayerIndex, LegalModeSet,
    NormalizedWireChunk, Mode, PayloadGrammarAutomaton, PenOwner,
};
use portia_runtime::stdio_client::SharedStdioWorkerHandle;
use portia_runtime::{
    drive_episode_with_worker, resolve_cartridge_request_spec_with_env, BoxedEnvError,
    CachedTurnGrammar, CaptureRequest, CapturedLayerState, CartridgeRequestSpec,
    EpistemicDomainEnv, EpisodeConfig, EpisodeMachine, EpisodeYield, MountedCartridgeState,
    RunCompletionState, SessionOutcomeStatus, SessionResetPolicy, SessionRunError,
    StdioQwenWorkerClient, TurnStepDisposition, WorkerRequest, WorkerResponse, WorkerTransport,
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
        text: NormalizedWireChunk::normalize("<|im_start|>assistant\n<think>\n[MODE:", None),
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

    for (operation, target) in [
        ("reload_cartridge", "cartridge_path"),
        ("reload_cartridge_bundle", "cartridge_blob_sha256"),
    ] {
        let missing = serde_json::json!({"op": operation});
        assert!(serde_json::from_value::<WorkerRequest>(missing).is_err());
        let unmount = serde_json::json!({"op": operation, target: null});
        let request: WorkerRequest = serde_json::from_value(unmount.clone()).unwrap();
        assert_eq!(serde_json::to_value(request).unwrap(), unmount);
    }

    // Legacy `begin_task` wire alias deserializes cleanly to `WorkerRequest::ResetTaskState`:
    let legacy_begin: WorkerRequest =
        serde_json::from_str(r#"{"op":"begin_task"}"#).expect("begin_task alias");
    assert_eq!(legacy_begin, WorkerRequest::ResetTaskState);

    // `WorkerResponse::RuntimeMetadata` wire keys (`"OrientTrunk"`, `"ModePayload:Read"`, `"Base"` stripped):
    let policy = serde_json::json!({
        "protocol": "qwen_post_think_direct", "steered_banks": ["OrientTrunk", "ModePayload:Write"],
        "declared_base_passthrough_banks": ["Base"]
    });
    let hash = "1".repeat(64);
    let meta: WorkerResponse = serde_json::from_value(serde_json::json!({
        "status": "runtime_metadata",
        "provenance": { "requested_model": "Qwen/Qwen3.5-0.8B", "cartridge_mounted": true, "bank_release": {
            "protocol": "qwen_post_think_direct", "steered_banks": ["OrientTrunk"],
            "declared_base_passthrough_banks": ["Base", "ModePayload:Write"],
            "rapid_projection": { "declared": policy, "plan_sha256": hash, "allocation_sha256": hash,
                "omitted_banks": {"ModePayload:Write": {"23": {"write_opener": "missing_measurements"}}} },
            "mode": "wind_tunnel_rapid", "compute_dtype": "bfloat16", "widened_slots": 2,
            "installed_substrate": {"base_intermediate_size": 32, "files": {},
                "worker_tokenizer_sha256": hash, "sha256": hash},
            "bank_payloads_sha256": hash, "replay_sha256": hash
        }},
        "available_banks": ["Base", "OrientTrunk", "ModePayload:Read", "Prefill:Schema"]
    }))
    .expect("runtime_metadata deserialize");
    let WorkerResponse::RuntimeMetadata {
        available_banks, provenance, ..
    } = &meta
    else {
        panic!("expected RuntimeMetadata");
    };
    assert!(!available_banks.contains(&CartridgeBank::Base));
    assert!(available_banks.contains(&CartridgeBank::OrientTrunk));
    assert!(available_banks.contains(&CartridgeBank::ModePayload(Mode::Read)));
    let projection = provenance.bank_release.as_ref().unwrap().rapid_projection.as_ref().unwrap();
    assert_eq!(projection.omitted_banks[&CartridgeBank::ModePayload(Mode::Write)][&23]["write_opener"],
        portia_arch::wire::fitting::FitOmission::MissingMeasurements);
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
    let mut sites = portia_core::coords::SiteMap::new();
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
        top_token_ids: vec![4310, 74636],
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
        prefix_sha256: None,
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
        decode_policy: portia_runtime::TurnDecodePolicy::with_equal_limits(2), // Probe and its bracket fill the budget before Plan.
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

    assert_eq!(
        CartridgeRequestSpec::from_optional_cli_path(Some(Path::new("none"))),
        CartridgeRequestSpec::UnpatchedBase
    );
    assert_eq!(
        CartridgeRequestSpec::from_optional_cli_path(Some(Path::new("stock"))),
        CartridgeRequestSpec::UnpatchedBase
    );
    assert_eq!(
        resolve_cartridge_request_spec_with_env(&CartridgeRequestSpec::AutoDefaultForModel, None),
        CartridgeRequestSpec::AutoDefaultForModel
    );
    let _ = RelayPhase::ModeLabel;
}

#[test]
fn cached_turn_grammar_prepares_legal_modes_and_grammars_in_single_env_pass() {
    use std::collections::BTreeMap;
    use std::sync::atomic::Ordering;

    struct SinglePassCountingEnv {
        inner: MockDomainEnv,
        prepare_calls: std::sync::atomic::AtomicUsize,
        individual_calls: std::sync::atomic::AtomicUsize,
    }

    impl EpistemicDomainEnv for SinglePassCountingEnv {
        type Observation = common::MockObs;
        type Error = portia_runtime::RuntimeError;

        fn begin_new_task(&mut self) {
            self.inner.begin_new_task();
        }
        fn reset_epistemic_session(&mut self) {
            self.inner.reset_epistemic_session();
        }
        fn state_version(&self) -> u64 {
            self.inner.state_version()
        }
        fn legal_modes(&self) -> Result<LegalModeSet, Self::Error> {
            self.individual_calls.fetch_add(1, Ordering::SeqCst);
            self.inner.legal_modes()
        }
        fn payload_grammar_spec(&self, mode: Mode) -> Result<GrammarCartridgeSpec, Self::Error> {
            self.individual_calls.fetch_add(1, Ordering::SeqCst);
            self.inner.payload_grammar_spec(mode)
        }
        fn prepare_turn_legal_grammars(
            &self,
        ) -> Result<(LegalModeSet, BTreeMap<Mode, GrammarCartridgeSpec>), BoxedEnvError> {
            self.prepare_calls.fetch_add(1, Ordering::SeqCst);
            let modes = self.inner.legal_modes()?;
            let mut map = BTreeMap::new();
            for &m in modes.as_slice() {
                map.insert(m, self.inner.payload_grammar_spec(m)?);
            }
            Ok((modes, map))
        }
        fn classify_step_disposition(
            &self,
            mode: Mode,
            payload: &str,
        ) -> TurnStepDisposition {
            self.inner.classify_step_disposition(mode, payload)
        }
        fn execute_action(
            &mut self,
            action: &portia_core::relay::TypedTurnAction,
            ask_callback: &mut dyn FnMut(
                &str,
            ) -> Result<
                portia_core::SessionInterruptReply,
                BoxedEnvError,
            >,
        ) -> Self::Observation {
            self.inner.execute_action(action, ask_callback)
        }
        fn chitchat_ask_observation(&self, ui_turn_index: usize) -> Self::Observation {
            self.inner.chitchat_ask_observation(ui_turn_index)
        }
    }

    let env = SinglePassCountingEnv {
        inner: MockDomainEnv::default(),
        prepare_calls: std::sync::atomic::AtomicUsize::new(0),
        individual_calls: std::sync::atomic::AtomicUsize::new(0),
    };
    let cached = CachedTurnGrammar::new(&env).expect("single-pass grammar prep");
    assert_eq!(env.prepare_calls.load(Ordering::SeqCst), 1);
    assert_eq!(env.individual_calls.load(Ordering::SeqCst), 0);
    assert!(!PayloadGrammarAutomaton::legal_modes(&cached).is_empty());
}

#[test]
fn stdio_first_worker_poison_reply_invalidates_direct_and_shared_slots() {
    use portia_runtime::WorkerFatalError;

    let dir = tempfile::tempdir().unwrap();
    let script = dir.path().join("worker.py");
    std::fs::write(&script, r#"
import json, sys
fatal = json.loads(sys.argv[1])
for line in sys.stdin:
    req = json.loads(line)
    op = req["op"]
    if req.get("kv_slot") == "nursery.1.default" and op == "begin_task":
        reply = {"status":"error", "message":"forward failed", "error_kind":"slot_poisoned"}
    elif op == "reset_session":
        reply = {"status":"error", "message":"worker_poisoned: ordinary input", "error_kind":"request_error"}
    elif op == "generate_span_batch":
        reply = fatal
    else:
        reply = {"status":"prefilled", "token_ids":[]}
    print(json.dumps(reply), flush=True)
"#).unwrap();

    for fatal in [
        serde_json::json!({"status":"error", "message":"rollback fault", "error_kind":"worker_poisoned"}),
        serde_json::json!({"status":"error", "message":"Worker poisoned: bank mount failed (copy) and slice rollback failed (restore)"}),
        serde_json::json!({"status":"error", "message":"worker_poisoned: unrecoverable bank mount failure"}),
        serde_json::json!({"status":"error", "message":"worker_poisoned"}),
        serde_json::json!({"status":"error", "message":"prefill failed (worker_poisoned: rollback fault)"}),
        serde_json::json!({"status":"error", "message":"mount failed (RuntimeError: Worker poisoned: rollback fault)"}),
    ] {
        for from_shared in [false, true] {
            let client = StdioQwenWorkerClient::spawn_argv(
                "python3",
                &[script.display().to_string(), fatal.to_string()],
                MountedCartridgeState::ShellWorkerAllBanks,
                Default::default(),
                Default::default(),
            )
            .unwrap();
            let client = Arc::new(Mutex::new(client));
            let mut peer = SharedStdioWorkerHandle::new(Arc::clone(&client), "peer");
            let mut lane = SharedStdioWorkerHandle::qwen_job(Arc::clone(&client), 1);
            assert!(matches!(lane.reset_task_state(), Err(portia_runtime::RuntimeError::SlotPoisoned { .. })));
            peer.reset_task_state().unwrap();
            assert!(lane.is_worker_healthy());
            let ordinary = peer.reset_session().unwrap_err();
            assert!(matches!(
                ordinary.downcast_ref::<WorkerFatalError>(),
                Some(WorkerFatalError::RemoteWorkerError { .. })
            ));
            assert!(peer.is_worker_healthy());
            client
                .lock()
                .unwrap()
                .query_stdio_worker(&WorkerRequest::RuntimeMetadata { include_installed_substrate: false })
                .unwrap();

            let specs = vec![portia_core::relay::protocol::ExoIsaTurnRequestSpec::default()];
            let error = if from_shared {
                peer.generate_span_batch_settled(specs, &CaptureRequest::none())
            } else {
                client.lock().unwrap().generate_span_batch_settled(specs, &CaptureRequest::none())
            }
            .unwrap_err();
            assert!(matches!(
                error.downcast_ref::<WorkerFatalError>(),
                Some(WorkerFatalError::WorkerPoisoned { .. })
            ));
            assert!(!client.lock().unwrap().is_healthy());
            assert!(!peer.is_worker_healthy());
            assert!(matches!(lane.reset_task_state(),
                Err(portia_runtime::RuntimeError::WorkerFatal(WorkerFatalError::WorkerPoisoned { .. }))));
            let retired = peer.reset_session().unwrap_err();
            assert!(matches!(
                retired.downcast_ref::<WorkerFatalError>(),
                Some(WorkerFatalError::WorkerPoisoned { .. })
            ));
        }
    }
}

#[test]
fn shared_stdio_worker_handle_multiplexes_kv_slots_and_resolves_venv_and_9b_cartridge() {
    assert_eq!(normalize_model_identifier("9b-base"), "Qwen/Qwen3.5-9B-Base");
    for alias in ["Qwen/Qwen3.5-9B-Base", "9b-base"] {
        let family = portia_core::ModelFamily::parse_flexible(alias).unwrap();
        assert_eq!(family.default_sql_cartridge_filename(portia_core::SqlCartridgeLookup::IncludeUserInstalled),
            Some("portia_v3_unified_cartridge_9b_base.json"));
        assert_eq!(family.default_sql_cartridge_filename(portia_core::SqlCartridgeLookup::ShippedOnly), None);
    }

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
            "import json, pathlib, sys\nlog_p = pathlib.Path({:?})\nslots = {{}}\nfor line in sys.stdin:\n    if not line.strip(): continue\n    req = json.loads(line)\n    with log_p.open('a') as f: f.write(json.dumps(req) + '\\n')\n    slot, op = req.get('kv_slot') or 'default', req.get('op')\n    if op == 'drop_kv_slot':\n        resp = {{'status':'kv_slot_dropped','kv_slot':slot,'existed':slots.pop(slot, None) is not None}}\n    elif op == 'reset_session':\n        slots[slot] = []; resp = {{'status':'prefilled','token_ids':[]}}\n    elif op == 'prefill' and 'token_batches' in req:\n        ids = [tid for batch in req['token_batches'] for tid in batch]\n        layers = {{str(l):{{'pre_mlp':[float(ids[-1])]}} for l in req.get('capture_layers', [])}}\n        resp = {{'status':'prefilled', 'token_ids':ids, 'captured_layers':layers, 'top_token_ids':[17]}}\n    elif op == 'prefill':\n        tid = 100 + len(slots.setdefault(slot, [])); slots[slot].append(tid)\n        layers = {{'22':{{'pre_mlp':[float(tid)]}}}} if req.get('capture_layers') else {{}}\n        resp = {{'status':'prefilled','token_ids':[tid],'captured_layers':layers}}\n    else:\n        resp = {{'status':'prefilled','token_ids':[]}}\n    print(json.dumps(resp), flush=True)\n",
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
    {
        let mut a = SharedStdioWorkerHandle::qwen_job(Arc::clone(&client), 1);
        let mut b = SharedStdioWorkerHandle::qwen_job(Arc::clone(&client), 10);
        let traces = [fake_repo.path().join("a.jsonl"), fake_repo.path().join("b.jsonl")];
        a.set_trace_jsonl(&traces[0]).unwrap();
        b.set_trace_jsonl(&traces[1]).unwrap();
        a.select_kv_slot("cal_pfx_0");
        b.select_kv_slot("cal_pfx_0");
        a.advance_trace_task_id();
        a.trace_record(serde_json::json!({"slot": a.kv_slot()})).unwrap();
        b.trace_record(serde_json::json!({"slot": b.kv_slot()})).unwrap();
        for (i, (path, expected)) in traces.iter().zip(["nursery.1.cal_pfx_0", "nursery.10.cal_pfx_0"]).enumerate() {
            let row: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
            assert_eq!(row["slot"], expected);
            assert_eq!(row["task_id"], if i == 0 { 1 } else { 0 });
        }
    }
    let mut s1 = SharedStdioWorkerHandle::new(Arc::clone(&client), "s-1");
    let mut s2 = SharedStdioWorkerHandle::new(client, "s-2");
    s1.set_capture_layer(Some(22));
    assert_eq!(s1.shared_session_count(), 2);
    s1.reset_session().unwrap();
    s2.reset_session().unwrap();
    let out1 = s1.prefill(
        CartridgeBank::Base, PenOwner::HarnessPen,
        NormalizedWireChunk::normalize("alpha", None),
        KvPrefillDisposition::AppendIntraTurnKv, &CaptureRequest::none(),
    ).unwrap();
    assert_eq!(out1.token_ids, vec![100]);
    assert_eq!(out1.captured_layers[&LayerIndex(22)].pre_mlp, [100.0]);
    let out2 = s2.prefill(
        CartridgeBank::Base, PenOwner::HarnessPen,
        NormalizedWireChunk::normalize("beta", None),
        KvPrefillDisposition::AppendIntraTurnKv, &CaptureRequest::none(),
    ).unwrap();
    assert_eq!(out2.token_ids, vec![100]);
    assert!(out2.captured_layers.is_empty());
    s1.prefill_token_batches(
        CartridgeBank::Base, PenOwner::PayloadPen, &batches, KvPrefillDisposition::AppendIntraTurnKv,
    ).unwrap();
    let captured = s1.prefill_token_batches_with_capture(
        CartridgeBank::Base, PenOwner::HarnessPen, &batches,
        KvPrefillDisposition::AppendIntraTurnKv, &CaptureRequest::pre_mlp([9]),
    ).unwrap();
    assert_eq!(captured.token_ids, [31, 42, 19]);
    assert_eq!(captured.captured_layers[&LayerIndex(9)].pre_mlp, [19.0]);
    assert_eq!(captured.top_token_ids, [17]);
    drop(s1);
    assert_eq!(s2.shared_session_count(), 1);
    drop(s2);

    let logged: Vec<serde_json::Value> = std::fs::read_to_string(&log_file)
        .unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let replay: Vec<_> = logged.iter().filter(|req| req.get("token_batches").is_some()).collect();
    assert_eq!(replay.len(), 3);
    assert_eq!(replay[2]["capture_layers"], serde_json::json!([9]));
    assert_eq!(replay[2]["token_batches"], serde_json::json!(batches));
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
            NormalizedWireChunk::normalize("hi", None),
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
            NormalizedWireChunk::normalize("TRUNK:", None),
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
            NormalizedWireChunk::normalize("SELECT_STAR", None),
            KvPrefillDisposition::AppendIntraTurnKv,
        )
        .unwrap();

    client.select_kv_slot("branch_b");
    let cap = CaptureRequest::pre_mlp([22]);
    let branch_b_out = client
        .prefill(
            CartridgeBank::Base,
            PenOwner::HarnessPen,
            NormalizedWireChunk::normalize("NARROW", None),
            KvPrefillDisposition::AppendIntraTurnKv,
            &cap,
        )
        .unwrap();

    client.select_kv_slot("oracle");
    client
        .prefill_untraced(
            CartridgeBank::Base,
            PenOwner::HarnessPen,
            NormalizedWireChunk::normalize("TRUNK:", None),
            KvPrefillDisposition::ResetSessionKv,
        )
        .unwrap();
    let oracle_out = client
        .prefill(
            CartridgeBank::Base,
            PenOwner::HarnessPen,
            NormalizedWireChunk::normalize("NARROW", None),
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
            NormalizedWireChunk::normalize("PFX", None),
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
            NormalizedWireChunk::normalize("NOISE", None),
            KvPrefillDisposition::AppendIntraTurnKv,
            &cap,
        )
        .unwrap();
    mock.select_kv_slot("b2");
    let b2_cap = mock
        .prefill(
            CartridgeBank::Base,
            PenOwner::HarnessPen,
            NormalizedWireChunk::normalize("TARGET", None),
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
    let (_py, argv) = portia_runtime::resolve_default_worker_argv("inkling-2-mini", &CartridgeRequestSpec::AutoDefaultForModel)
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
    portia_runtime::validate_cartridge_request(&CartridgeRequestSpec::ExplicitFile(valid_site_cart.clone()))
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
        portia_runtime::validate_cartridge_request(&CartridgeRequestSpec::ExplicitFile(invalid_zero_visit.clone())).is_err(),
        "non-canonical 17@0 site key must fail closed"
    );
}

#[test]
fn http_inkling_worker_client_falls_back_v1_rpc_to_rpc_resolves_banks_and_drops_forked_slots() {
    use portia_arch::model_identity::WorkerLaunchOptions;
    use portia_runtime::{
        connect_configured_http_worker, is_http_worker_url, is_remote_worker_target,
        ConfiguredWorkerClient, HttpInklingWorkerClient, DEFAULT_INKLING_CONTROL_RPC_TIMEOUT_SECS,
        DEFAULT_INKLING_SPAN_RPC_TIMEOUT_SECS,
    };
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;

    assert_eq!(DEFAULT_INKLING_CONTROL_RPC_TIMEOUT_SECS, 900);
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
                            "status": "runtime_metadata",
                            "provenance": { "requested_model": "thinkingmachines/Inkling-2-Mini" },
                            "available_banks": ["OrientTrunk", "ExoPayload:rg"],
                            "executable_ready": true
                        })
                    }
                }
                "reload_cartridge_bundle" => serde_json::json!({
                    "status": "runtime_metadata",
                    "provenance": {
                        "requested_model": "thinkingmachines/Inkling-2-Mini",
                        "cartridge_mounted": false
                    },
                    "available_banks": []
                }),
                "generate_raw_tokens" => serde_json::json!({
                    "status": "raw_tokens_generated", "emitted_token_ids": [42],
                    "stop_reason": {"kind": "stop_token", "token_id": 42}
                }),
                "begin_task" => serde_json::json!({
                    "status": "error", "message": "rollback fault", "error_kind": "worker_poisoned"
                }),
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
            let status = if op == "begin_task" { "503 Service Unavailable" } else { "200 OK" };
            let http_resp = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body_str.len(),
                body_str
            );
            let _ = stream.write_all(http_resp.as_bytes());
        }
    });

    // Two runs can attach to the same resident daemon with identical scheduler job IDs.
    let open_lane = || {
        let worker = HttpInklingWorkerClient::new_unhandshaken(
            &format!("http://{addr}/rpc"), MountedCartridgeState::UnpatchedBaseTrunk,
            Default::default(), Default::default(),
        ).unwrap();
        portia_runtime::SharedStdioWorkerHandle::qwen_job(portia_runtime::PhysicalQwenWorker::from(worker), 0)
    };
    let (left, right) = (open_lane(), open_lane());
    let slots = [left.kv_slot().to_owned(), right.kv_slot().to_owned()];
    assert_ne!(slots[0], slots[1]);
    assert_ne!(left.snapshot_slot("parent"), right.snapshot_slot("parent"));
    drop((left, right));
    for slot in slots {
        assert_eq!(seen_paths_and_ops.lock().unwrap().iter().filter(|(_, req)|
            req["op"] == "drop_kv_slot" && req["kv_slot"] == slot).count(), 1);
    }

    // 1. Explicit `/v1/rpc` URL automatically falls back to `/rpc` on HTTP 404; direct handshake
    //    resolves `RuntimeMetadata.available_banks`, while `connect_configured_http_worker` with
    //    `cartridge: None` on Inkling enforces unpatched `"stock"` trunk (`UnpatchedBaseTrunk`):
    let mut raw_handshaken = HttpInklingWorkerClient::new_unhandshaken(
        &format!("http://{addr}/v1/rpc"),
        MountedCartridgeState::ShellWorkerAllBanks,
        std::collections::BTreeMap::new(),
        portia_runtime::RuntimeProvenance::default(),
    )
    .expect("new_unhandshaken");
    raw_handshaken
        .handshake_runtime_metadata("thinkingmachines/Inkling-2-Mini")
        .expect("handshake via /v1/rpc -> /rpc fallback");
    assert_eq!(
        raw_handshaken.mounted_cartridge(),
        &MountedCartridgeState::LoadedManifest {
            available_banks: BTreeSet::from([
                CartridgeBank::OrientTrunk,
                CartridgeBank::ExoPayload(portia_core::exo::ExoChannel::Rg),
            ]),
        }
    );

    let launch_opts = WorkerLaunchOptions {
        model_family: Some("inkling".to_string()),
        allow_cartridge_model_mismatch: false,
        trace_jsonl: None,
    };
    let mut base_client: HttpInklingWorkerClient = connect_configured_http_worker(
        "thinkingmachines/Inkling-2-Mini",
        &portia_core::CartridgeRequestSpec::AutoDefaultForModel,
        &format!("http://{addr}/v1/rpc"),
        "none",
        false,
        &launch_opts,
    )
    .expect("connect_configured_http_worker via /v1/rpc -> /rpc fallback");

    assert_eq!(
        base_client.mounted_cartridge(),
        &MountedCartridgeState::UnpatchedBaseTrunk
    );

    // 2. Forked slot handle stamps `job0_root` on requests and emits `drop_kv_slot` when dropped:
    {
        let mut forked = ConfiguredWorkerClient::Http(base_client.fork_kv_slot("job0_root"));
        let out = forked
            .prefill(
                CartridgeBank::OrientTrunk,
                PenOwner::HarnessPen,
                NormalizedWireChunk::normalize("hello", None),
                KvPrefillDisposition::ResetSessionKv,
                &CaptureRequest::none(),
            )
            .expect("forked http prefill");
        assert_eq!(out.token_ids, vec![11, 22]);
    }
    let mut final_slot = base_client.fork_kv_slot("last-named-slot");
    final_slot.generate_raw_tokens(portia_core::relay::protocol::GenerateRawTokensRequest {
        slot_id: Some("explicit-child".into()), prefix_slot_id: Some("peer-parent".into()),
        ..Default::default()
    }).unwrap();
    base_client.generate_raw_tokens(portia_core::relay::protocol::GenerateRawTokensRequest {
        slot_id: Some("base-explicit-child".into()), prefix_slot_id: Some("peer-parent".into()),
        ..Default::default()
    }).unwrap();
    final_slot.generate_raw_tokens(portia_core::relay::protocol::GenerateRawTokensRequest {
        slot_id: Some("default".into()), prompt_token_ids: vec![1], ..Default::default()
    }).unwrap();
    let mut read_only = base_client.fork_kv_slot("read-only-slot");
    for slot_id in ["default", "read-only-output"] {
        read_only.generate_raw_tokens(portia_core::relay::protocol::GenerateRawTokensRequest {
            slot_id: Some(slot_id.into()), prefix_slot_id: Some("peer-parent".into()),
            kv_persistence: portia_core::RawKvPersistence::DiscardEphemeral,
            ..Default::default()
        }).unwrap();
    }
    let first_close = seen_paths_and_ops.lock().unwrap().len();
    drop(base_client);
    drop(final_slot);
    drop(read_only);
    let recorded = seen_paths_and_ops.lock().unwrap();
    let cleanup: Vec<_> = recorded[first_close..].iter()
        .map(|(_, req)| (req["op"].as_str().unwrap(), req["kv_slot"].as_str().unwrap()))
        .collect();
    assert_eq!(cleanup, [
        ("drop_kv_slot", "base-explicit-child"),
        ("reset_session", "default"),
        ("drop_kv_slot", "explicit-child"),
        ("drop_kv_slot", "last-named-slot"),
        ("drop_kv_slot", "read-only-slot"),
    ]);
    drop(recorded);

    // 3. Fail-closed `RuntimeMetadata` handshake error on `inkling` workers:
    fail_metadata.store(true, std::sync::atomic::Ordering::Relaxed);
    let handshake_err = connect_configured_http_worker(
        "thinkingmachines/Inkling-2-Mini",
        &portia_core::CartridgeRequestSpec::AutoDefaultForModel,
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

    let mut peer = raw_handshaken.fork_kv_slot("poison-peer");
    assert!(peer.is_executable_ready());
    let first_error = peer.reset_task_state().unwrap_err();
    assert!(matches!(first_error.downcast_ref::<portia_runtime::WorkerFatalError>(),
        Some(portia_runtime::WorkerFatalError::WorkerPoisoned { message }) if message == "rollback fault"));
    assert!(!raw_handshaken.is_executable_ready());
    assert!(!peer.is_executable_ready());
    let followup = raw_handshaken.reset_task_state().unwrap_err();
    assert!(matches!(followup.downcast_ref::<portia_runtime::WorkerFatalError>(),
        Some(portia_runtime::WorkerFatalError::WorkerPoisoned { .. })));
    assert_eq!(seen_paths_and_ops.lock().unwrap().iter().filter(|(_, v)| v["op"] == "begin_task").count(), 1);
    drop(peer);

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

#[test]
fn generate_deflated_siblings_wire_contract_slot_binding_remote_hydration_and_transports() {
    use portia_core::exo::{
        ExoChannel, ExoDeflatedSiblingsReply, ExoDeflatedSiblingsRequest, ExoIsaBranchSpec,
        KvSlotId, Visit41DeflationWireSpec, DEFAULT_DEFLATED_SIBLING_STEM_TOKENS,
        TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_MODEL_END_SAMPLING,
    };
    use portia_core::relay::protocol::{ExoIsaTurnOutput, ExoIsaTurnRequestSpec};
    use portia_core::relay::PenSpanRecord;
    use portia_core::GrammarCartridgeSpec;
    use portia_runtime::{ConfiguredWorkerClient, HttpInklingWorkerClient};
    use std::collections::BTreeMap;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;

    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Exact JSON wire contract (`"op": "generate_deflated_siblings"`, outer `"kv_slot"` iff
    //    `request.base_turn.kv_slot.is_none()`, and `"status": "generated_deflated_siblings"`):
    let make_valid_spans = |ch: ExoChannel, payload_txt: &str, payload_tok: u32| -> Vec<PenSpanRecord> {
        vec![
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 0,
                phase: RelayPhase::TurnOpenPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: CartridgeBank::Base,
                text: "<|message_model|><|content_thinking|>".to_string(),
                token_ids: vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 1,
                phase: RelayPhase::ThinkingBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(CartridgeBank::Base),
                consumer_bank: CartridgeBank::Base,
                text: "stem".to_string(),
                token_ids: vec![101, 102],
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 2,
                phase: RelayPhase::PostThinkingPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: CartridgeBank::OrientTrunk,
                text: "<|end_message|><|message_model|>".to_string(),
                token_ids: vec![TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 3,
                phase: RelayPhase::ModeLabel,
                pen: PenOwner::RouterPen,
                producer_bank: Some(CartridgeBank::OrientTrunk),
                consumer_bank: CartridgeBank::ExoPayload(ch),
                text: ch.token_str().to_string(),
                token_ids: vec![ch.token_id()],
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 4,
                phase: RelayPhase::PayloadBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(CartridgeBank::ExoPayload(ch)),
                consumer_bank: CartridgeBank::Base,
                text: format!("{payload_txt}<|end_message|>"),
                token_ids: vec![payload_tok, TOK_END_MESSAGE],
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 5,
                phase: RelayPhase::TurnComplete,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: CartridgeBank::Base,
                text: "<|content_model_end_sampling|>".to_string(),
                token_ids: vec![TOK_MODEL_END_SAMPLING],
            },
        ]
    };

    let base_turn = ExoIsaTurnRequestSpec {
        role_stance_bank: CartridgeBank::Base,
        orient_bank: CartridgeBank::OrientTrunk,
        branches: vec![ExoIsaBranchSpec {
            channel: ExoChannel::Rg,
            plan_gear_shift: None,
            payload_bank: CartridgeBank::ExoPayload(ExoChannel::Rg),
            payload_grammar: GrammarCartridgeSpec::Unconstrained,
            max_payload_tokens: 64,
            prefill_hud_text: None,
        }],
        ..ExoIsaTurnRequestSpec::default()
    };

    let basis_in_path = tmp.path().join("prior_v41.safetensors");
    let raw_f32: Vec<u8> = [1.0_f32, 0.0, 0.0, 1.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let hdr = br#"{"basis":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
    let mut st_bytes = Vec::with_capacity(8 + hdr.len() + raw_f32.len());
    st_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    st_bytes.extend_from_slice(hdr);
    st_bytes.extend_from_slice(&raw_f32);
    std::fs::write(&basis_in_path, st_bytes).expect("write prior_v41.safetensors");

    let req_spec = ExoDeflatedSiblingsRequest {
        base_turn: ExoIsaTurnRequestSpec {
            visit41_deflator: Some(Visit41DeflationWireSpec {
                gamma: 1.0,
                prior_whitened_vectors: Vec::new(),
                safetensors_path: Some(basis_in_path.clone()),
                spec_sha16: Some("0123456789abcdef".to_string()),
                ..Visit41DeflationWireSpec::default()
            }),
            ..base_turn.clone()
        },
        k_siblings: 2,
        stem_tokens: DEFAULT_DEFLATED_SIBLING_STEM_TOKENS,
        gamma: 1.0,
        whitener_spec: Some(Visit41DeflationWireSpec {
            gamma: 1.0,
            prior_whitened_vectors: Vec::new(),
            safetensors_path: Some(basis_in_path.clone()),
            spec_sha16: Some("0123456789abcdef".to_string()),
            ..Visit41DeflationWireSpec::default()
        }),
        basis_safetensors_out: Some(tmp.path().join("host_local_out.safetensors")),
        emit_basis_blob: false,
        seed_base: Some(777),
        ..ExoDeflatedSiblingsRequest::default()
    };

    let wire_outer_slot = WorkerRequest::GenerateDeflatedSiblings {
        request: portia_core::DeflatedSiblingsWireRequest::Inkling(req_spec.clone()),
    }
    .to_wire_json_with_slot(Some("job3_root"))
    .expect("serialize with outer slot");
    let wire_val: serde_json::Value = serde_json::from_str(&wire_outer_slot).expect("json");
    assert_eq!(wire_val["op"], "generate_deflated_siblings");
    assert_eq!(wire_val["kv_slot"], "job3_root");
    assert_eq!(wire_val["k_siblings"], 2);
    assert_eq!(wire_val["stem_tokens"], 32);

    let mut inner_slotted = req_spec.clone();
    inner_slotted.base_turn.kv_slot = Some(KvSlotId::new("explicit_inner"));
    let wire_inner_only = WorkerRequest::GenerateDeflatedSiblings {
        request: portia_core::DeflatedSiblingsWireRequest::Inkling(inner_slotted),
    }
    .to_wire_json_with_slot(Some("job3_root"))
    .expect("serialize with inner slot");
    let inner_val: serde_json::Value = serde_json::from_str(&wire_inner_only).expect("json");
    assert!(
        inner_val.get("kv_slot").is_none(),
        "outer kv_slot must be omitted when base_turn.kv_slot is already populated: {inner_val}"
    );
    assert_eq!(inner_val["base_turn"]["kv_slot"], "explicit_inner");

    let valid_reply = ExoDeflatedSiblingsReply {
        siblings: vec![
            ExoIsaTurnOutput {
                channel: ExoChannel::Rg,
                pre_plan_channel: None,
                orient_thinking_md: "stem".to_string(),
                plan_section_md: None,
                raw_payload: r#"{"pat":"a"}"#.to_string(),
                injected_hud: None,
                thinking_truncated: false,
                payload_truncated: false,
                spans: make_valid_spans(ExoChannel::Rg, r#"{"pat":"a"}"#, 201),
                seq_len_after: 40,
                captured_sites: BTreeMap::new(),
                l23_clause_attn_mass: Vec::new(),
                v41_whitened_max_lag4_cos: Some(0.12),
                visit41_anchor_id: Some(0),
                states_blob_sha256: None,
                opcode_logits_13: std::collections::BTreeMap::new(),
                ..ExoIsaTurnOutput::default()
            },
            ExoIsaTurnOutput {
                channel: ExoChannel::Rg,
                pre_plan_channel: None,
                orient_thinking_md: "stem".to_string(),
                plan_section_md: None,
                raw_payload: r#"{"pat":"b"}"#.to_string(),
                injected_hud: None,
                thinking_truncated: false,
                payload_truncated: false,
                spans: make_valid_spans(ExoChannel::Rg, r#"{"pat":"b"}"#, 202),
                seq_len_after: 40,
                captured_sites: BTreeMap::new(),
                l23_clause_attn_mass: Vec::new(),
                v41_whitened_max_lag4_cos: Some(0.05),
                visit41_anchor_id: Some(1),
                states_blob_sha256: None,
                opcode_logits_13: std::collections::BTreeMap::new(),
                ..ExoIsaTurnOutput::default()
            },
        ],
        stem_token_counts: vec![16, 16],
        basis_rank: 2,
        shared_prefix_seq_len: 32,
        max_pairwise_whitened_abs_cos: 0.05,
        basis_safetensors_path: None,
        basis_vectors: Vec::new(),
        basis_blob_sha256: None,
        ..ExoDeflatedSiblingsReply::default()
    };
    let resp_json = serde_json::to_string(&WorkerResponse::GeneratedDeflatedSiblings {
        reply: portia_core::DeflatedSiblingsWireReply::Inkling(valid_reply.clone()),
    })
    .expect("serialize response");
    let resp_val: serde_json::Value = serde_json::from_str(&resp_json).expect("resp json");
    assert_eq!(resp_val["status"], "generated_deflated_siblings");
    let resp_rt: WorkerResponse = serde_json::from_str(&resp_json).expect("deserialize response");
    assert_eq!(
        resp_rt,
        WorkerResponse::GeneratedDeflatedSiblings {
            reply: portia_core::DeflatedSiblingsWireReply::Inkling(valid_reply.clone())
        }
    );

    // 2. End-to-end `StdioQwenWorkerClient` (`spawn_shell` -> `is_remote == true`) + `SharedStdioWorkerHandle`
    //    verifying remote `.safetensors` inline-vector hydration, clearing `basis_safetensors_out`,
    //    and `request.validate()` / `reply.validate_against()` guards:
    let mock_py = tmp.path().join("mock_deflated_worker.py");
    let reply_payload_str = resp_json.clone();
    std::fs::write(
        &mock_py,
        format!(
            concat!(
                "import json, sys\n",
                "CANNED = json.loads({:?})\n",
                "for raw in sys.stdin:\n",
                "    msg = json.loads(raw)\n",
                "    assert msg['op'] == 'generate_deflated_siblings', msg\n",
                "    assert 'basis_safetensors_out' not in msg, f'remote request leaked local path: {{msg}}'\n",
                "    ws = msg.get('whitener_spec') or {{}}\n",
                "    assert ws.get('prior_whitened_vectors') == [[1.0, 0.0], [0.0, 1.0]], ws\n",
                "    assert 'safetensors_path' not in ws, ws\n",
                "    vd = (msg.get('base_turn') or {{}}).get('visit41_deflator') or {{}}\n",
                "    assert vd.get('prior_whitened_vectors') == [[1.0, 0.0], [0.0, 1.0]], vd\n",
                "    assert 'safetensors_path' not in vd, vd\n",
                "    out = dict(CANNED)\n",
                "    if msg.get('seed_base') == 999:\n",
                "        out['basis_rank'] = 99\n",
                "    print(json.dumps(out), flush=True)\n"
            ),
            reply_payload_str
        ),
    )
    .expect("write mock_deflated_worker.py");

    let stdio_client =
        StdioQwenWorkerClient::spawn_shell(&format!("python3 -u {:?}", mock_py)).expect("spawn");
    assert!(stdio_client.is_remote());
    let shared = Arc::new(Mutex::new(stdio_client));
    let mut shared_handle = ConfiguredWorkerClient::SharedStdio(SharedStdioWorkerHandle::new(
        Arc::clone(&shared),
        "slot_sib",
    ));

    let got_reply = shared_handle
        .generate_deflated_siblings(req_spec.clone())
        .expect("SharedStdio generate_deflated_siblings with remote hydration");
    assert_eq!(got_reply, valid_reply);

    // Invalid `k_siblings = 0` rejected client-side BEFORE send:
    let mut bad_req = req_spec.clone();
    bad_req.k_siblings = 0;
    assert!(shared_handle.generate_deflated_siblings(bad_req).is_err());

    // Invalid `reply.basis_rank = 99 > k_siblings` rejected fail-closed on receipt:
    let mut trigger_bad_reply = req_spec.clone();
    trigger_bad_reply.seed_base = Some(999);
    assert!(shared_handle
        .generate_deflated_siblings(trigger_bad_reply)
        .is_err());

    // 3. `HttpInklingWorkerClient` over `ConfiguredWorkerClient::Http`:
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let reply_http_str = resp_json;
    let http_srv = std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut reader = BufReader::new(&stream);
            let mut req_line = String::new();
            let _ = reader.read_line(&mut req_line);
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
            let mut body = vec![0u8; content_len];
            let _ = reader.read_exact(&mut body);
            let msg: serde_json::Value = serde_json::from_slice(&body).expect("req json");
            assert_eq!(msg["op"], "generate_deflated_siblings");
            assert_eq!(msg["kv_slot"], "http_slot_0");
            let hdr_resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                reply_http_str.len(),
                reply_http_str
            );
            let _ = stream.write_all(hdr_resp.as_bytes());
        }
    });

    let http_base = HttpInklingWorkerClient::new_unhandshaken(
        &format!("http://{addr}/rpc"),
        MountedCartridgeState::UnpatchedBaseTrunk,
        BTreeMap::new(),
        portia_runtime::RuntimeProvenance::default(),
    )
    .expect("http client");
    let mut http_forked = ConfiguredWorkerClient::Http(http_base.fork_kv_slot("http_slot_0"));
    let mut local_http_req = req_spec;
    local_http_req.whitener_spec = None;
    local_http_req.base_turn.visit41_deflator = None;
    let http_reply = http_forked
        .generate_deflated_siblings(local_http_req)
        .expect("HTTP generate_deflated_siblings");
    assert_eq!(http_reply.siblings.len(), 2);
    let _ = http_srv.join();
}

mod http_cas_and_resilience_suite {
    use super::*;
    use portia_arch::model_identity::WorkerLaunchOptions;
    use portia_core::coords::VisitStepIndex;
    use portia_core::exo::{
        ExoChannel, ExoIsaBranchSpec, ReplaySuffixSpan, Visit41DeflationWireSpec,
        DEFAULT_DEFLATED_SIBLING_STEM_TOKENS, TOK_CONTENT_THINKING, TOK_END_MESSAGE,
        TOK_MESSAGE_MODEL, TOK_MODEL_END_SAMPLING,
    };
    use portia_core::relay::protocol::inkling_exo_isa::{
        ExoDeflatedSiblingsReply, ExoDeflatedSiblingsRequest, ExoIsaTurnOutput,
        ExoIsaTurnRequestSpec,
    };
    use portia_core::relay::{GrammarCartridgeSpec, PenSpanRecord};
    use portia_runtime::{
        connect_configured_http_worker, hash_local_file_sha256, ConfiguredWorkerClient,
        HttpInklingWorkerClient, RuntimeProvenance,
    };
    use sha2::{Digest, Sha256};
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader as TokioBufReader};
    use tokio::net::TcpListener as TokioTcpListener;
    use tokio_util::sync::CancellationToken;

    struct ParsedHttpRequest {
        method: String,
        path: String,
        headers: BTreeMap<String, String>,
        body: Vec<u8>,
    }

    async fn read_one_http_request(
        stream: &mut tokio::net::TcpStream,
    ) -> std::io::Result<Option<ParsedHttpRequest>> {
        let mut reader = TokioBufReader::new(stream);
        let mut req_line = String::new();
        let n = reader.read_line(&mut req_line).await?;
        if n == 0 {
            return Ok(None);
        }
        let mut parts = req_line.split_whitespace();
        let method = parts.next().unwrap_or("").to_uppercase();
        let path = parts.next().unwrap_or("").to_string();

        let mut headers = BTreeMap::new();
        loop {
            let mut line = String::new();
            let k = reader.read_line(&mut line).await?;
            if k == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((name, val)) = line.split_once(':') {
                headers.insert(name.trim().to_ascii_lowercase(), val.trim().to_string());
            }
        }

        let is_chunked = headers
            .get("transfer-encoding")
            .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
        let mut body = Vec::new();
        if is_chunked {
            loop {
                let mut size_line = String::new();
                reader.read_line(&mut size_line).await?;
                let hex_part = size_line
                    .trim()
                    .split(';')
                    .next()
                    .unwrap_or("0")
                    .trim();
                let chunk_len = usize::from_str_radix(hex_part, 16).unwrap_or(0);
                if chunk_len == 0 {
                    let mut trailer = String::new();
                    let _ = reader.read_line(&mut trailer).await;
                    break;
                }
                let mut chunk = vec![0u8; chunk_len];
                reader.read_exact(&mut chunk).await?;
                body.extend_from_slice(&chunk);
                let mut crlf = [0u8; 2];
                reader.read_exact(&mut crlf).await?;
            }
        } else if let Some(cl) = headers
            .get("content-length")
            .and_then(|v| v.parse::<usize>().ok())
        {
            if cl > 0 {
                body.resize(cl, 0);
                reader.read_exact(&mut body).await?;
            }
        }

        Ok(Some(ParsedHttpRequest {
            method,
            path,
            headers,
            body,
        }))
    }

    async fn write_http_response(
        stream: &mut tokio::net::TcpStream,
        status: u16,
        reason: &str,
        content_type: &str,
        body: &[u8],
    ) {
        let hdr = format!(
            "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let _ = stream.write_all(hdr.as_bytes()).await;
        if !body.is_empty() {
            let _ = stream.write_all(body).await;
        }
        let _ = stream.flush().await;
    }

    fn valid_option_c_spans(payload: &str) -> Vec<PenSpanRecord> {
        vec![
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 0,
                phase: RelayPhase::TurnOpenPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: CartridgeBank::Base,
                text: "<|message_model|><|content_thinking|>".to_string(),
                token_ids: vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 1,
                phase: RelayPhase::ThinkingBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(CartridgeBank::Base),
                consumer_bank: CartridgeBank::Base,
                text: "check".to_string(),
                token_ids: vec![101],
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 2,
                phase: RelayPhase::PostThinkingPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: CartridgeBank::OrientTrunk,
                text: "<|end_message|><|message_model|>".to_string(),
                token_ids: vec![TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 3,
                phase: RelayPhase::ModeLabel,
                pen: PenOwner::RouterPen,
                producer_bank: Some(CartridgeBank::OrientTrunk),
                consumer_bank: CartridgeBank::OrientTrunk,
                text: ExoChannel::Rg.token_str().to_string(),
                token_ids: vec![ExoChannel::Rg.token_id()],
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 4,
                phase: RelayPhase::PayloadBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(CartridgeBank::ExoPayload(ExoChannel::Rg)),
                consumer_bank: CartridgeBank::Base,
                text: format!("{payload}<|end_message|>"),
                token_ids: vec![205, TOK_END_MESSAGE],
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 5,
                phase: RelayPhase::TurnComplete,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: CartridgeBank::Base,
                text: "<|content_model_end_sampling|>".to_string(),
                token_ids: vec![TOK_MODEL_END_SAMPLING],
            },
        ]
    }

    fn build_mock_states_slab_bytes(fill_u16: u16, k_rows: usize) -> Vec<u8> {
        let n_sites = 2usize;
        let d_model = 4usize;
        let elem_count = k_rows * n_sites * d_model;
        let mut z_bytes = Vec::with_capacity(elem_count * 2);
        let mut h_bytes = Vec::with_capacity(elem_count * 2);
        for i in 0..elem_count {
            z_bytes.extend_from_slice(&(fill_u16.wrapping_add(i as u16)).to_le_bytes());
            h_bytes.extend_from_slice(&(fill_u16.wrapping_add(100 + i as u16)).to_le_bytes());
        }
        let sv_bytes: Vec<u8> = [5i16, 41i16]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        let z_end = z_bytes.len();
        let h_end = z_end + h_bytes.len();
        let sv_end = h_end + sv_bytes.len();
        let hdr = serde_json::json!({
            "mlp_in": {"dtype": "BF16", "shape": [k_rows, n_sites, d_model], "data_offsets": [0, z_end]},
            "resid_post": {"dtype": "BF16", "shape": [k_rows, n_sites, d_model], "data_offsets": [z_end, h_end]},
            "site_visits": {"dtype": "I16", "shape": [n_sites], "data_offsets": [h_end, sv_end]},
        })
        .to_string();
        let pad = (8 - (hdr.len() % 8)) % 8;
        let mut out = Vec::with_capacity(8 + hdr.len() + pad + sv_end);
        out.extend_from_slice(&((hdr.len() + pad) as u64).to_le_bytes());
        out.extend_from_slice(hdr.as_bytes());
        out.extend(std::iter::repeat_n(b' ', pad));
        out.extend_from_slice(&z_bytes);
        out.extend_from_slice(&h_bytes);
        out.extend_from_slice(&sv_bytes);
        out
    }

    fn read_safetensors_mlp_in_shape_and_bytes(raw: &[u8]) -> (Vec<usize>, Vec<u8>) {
        let mut lb = [0u8; 8];
        lb.copy_from_slice(&raw[..8]);
        let hlen = u64::from_le_bytes(lb) as usize;
        let hdr: serde_json::Value = serde_json::from_slice(&raw[8..8 + hlen]).expect("hdr");
        let shape: Vec<usize> = hdr["mlp_in"]["shape"]
            .as_array()
            .expect("shape")
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let offs = hdr["mlp_in"]["data_offsets"].as_array().expect("offs");
        let lo = 8 + hlen + (offs[0].as_u64().unwrap() as usize);
        let hi = 8 + hlen + (offs[1].as_u64().unwrap() as usize);
        (shape, raw[lo..hi].to_vec())
    }

    #[test]
    fn http_cas_blobs_head_dedup_atomic_download_sha256_verify_and_zero_path_rpcs() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let v41_path = tmp.path().join("visit41_whitener.safetensors");
        let v41_bytes = b"synthetic-visit41-safetensors-payload-bytes-0123456789";
        std::fs::write(&v41_path, v41_bytes).expect("write v41");
        let (expected_v41_sha, _) = hash_local_file_sha256(&v41_path).expect("sha256");

        let states_out_bytes = build_mock_states_slab_bytes(10, 1);
        let states_out_sha = hex::encode(Sha256::digest(&states_out_bytes));
        let basis_out_bytes = b"remote-generated-basis-safetensors-blob";
        let basis_out_sha = hex::encode(Sha256::digest(basis_out_bytes));
        let sidecar_out_bytes = b"remote-visit48-sidecar-safetensors-blob";
        let sidecar_out_sha = hex::encode(Sha256::digest(sidecar_out_bytes));
        let corrupt_sha = "f".repeat(64);

        let blobs: Arc<Mutex<BTreeMap<String, Vec<u8>>>> = Arc::new(Mutex::new(BTreeMap::from([
            (states_out_sha.clone(), states_out_bytes.clone()),
            (basis_out_sha.clone(), basis_out_bytes.to_vec()),
            (sidecar_out_sha.clone(), sidecar_out_bytes.to_vec()),
            (corrupt_sha.clone(), b"tampered-bytes-not-matching-fff".to_vec()),
        ])));
        let head_count = Arc::new(AtomicUsize::new(0));
        let put_count = Arc::new(AtomicUsize::new(0));
        let delete_shas: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("tokio rt");
        let listener = rt
            .block_on(TokioTcpListener::bind("127.0.0.1:0"))
            .expect("bind");
        let addr = listener.local_addr().expect("addr");

        let blobs_srv = Arc::clone(&blobs);
        let head_srv = Arc::clone(&head_count);
        let put_srv = Arc::clone(&put_count);
        let del_srv = Arc::clone(&delete_shas);
        let expected_v41_srv = expected_v41_sha.clone();
        let states_sha_srv = states_out_sha.clone();
        let basis_sha_srv = basis_out_sha.clone();
        let sidecar_sha_srv = sidecar_out_sha.clone();

        rt.spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let blobs = Arc::clone(&blobs_srv);
                let head_c = Arc::clone(&head_srv);
                let put_c = Arc::clone(&put_srv);
                let del_v = Arc::clone(&del_srv);
                let exp_v41 = expected_v41_srv.clone();
                let st_sha = states_sha_srv.clone();
                let bs_sha = basis_sha_srv.clone();
                let sc_sha = sidecar_sha_srv.clone();

                tokio::spawn(async move {
                    let Ok(Some(req)) = read_one_http_request(&mut stream).await else {
                        return;
                    };
                    if let Some(sha) = req.path.strip_prefix("/blobs/") {
                        match req.method.as_str() {
                            "HEAD" => {
                                head_c.fetch_add(1, Ordering::SeqCst);
                                let exists = blobs.lock().unwrap().contains_key(sha);
                                if exists {
                                    write_http_response(
                                        &mut stream,
                                        200,
                                        "OK",
                                        "application/octet-stream",
                                        b"",
                                    )
                                    .await;
                                } else {
                                    write_http_response(
                                        &mut stream,
                                        404,
                                        "Not Found",
                                        "application/json",
                                        b"",
                                    )
                                    .await;
                                }
                            }
                            "PUT" => {
                                put_c.fetch_add(1, Ordering::SeqCst);
                                let got_sha = hex::encode(Sha256::digest(&req.body));
                                assert_eq!(got_sha, sha, "uploaded blob digest mismatch");
                                blobs.lock().unwrap().insert(sha.to_string(), req.body);
                                write_http_response(
                                    &mut stream,
                                    201,
                                    "Created",
                                    "application/json",
                                    br#"{"stored":true}"#,
                                )
                                .await;
                            }
                            "GET" => {
                                let found = blobs.lock().unwrap().get(sha).cloned();
                                match found {
                                    Some(bytes) => {
                                        write_http_response(
                                            &mut stream,
                                            200,
                                            "OK",
                                            "application/octet-stream",
                                            &bytes,
                                        )
                                        .await;
                                    }
                                    None => {
                                        write_http_response(
                                            &mut stream,
                                            404,
                                            "Not Found",
                                            "application/json",
                                            br#"{"error":"missing"}"#,
                                        )
                                        .await;
                                    }
                                }
                            }
                            "DELETE" => {
                                del_v.lock().unwrap().push(sha.to_string());
                                blobs.lock().unwrap().remove(sha);
                                write_http_response(
                                    &mut stream,
                                    200,
                                    "OK",
                                    "application/json",
                                    br#"{"deleted":true}"#,
                                )
                                .await;
                            }
                            other => panic!("unexpected /blobs method {other}"),
                        }
                        return;
                    }

                    assert_eq!(req.path, "/rpc");
                    let val: serde_json::Value =
                        serde_json::from_slice(&req.body).expect("rpc json");
                    let op = val["op"].as_str().expect("op");
                    let out_val = match op {
                        "generate_span" => {
                            let def = &val["visit41_deflator"];
                            assert!(
                                def.get("safetensors_path").is_none(),
                                "HTTP generate_span must never leak host safetensors_path: {val}"
                            );
                            assert_eq!(def["safetensors_blob_sha256"], exp_v41);
                            assert_eq!(def["rut_cosine_threshold"], serde_json::json!(0.85));
                            assert!(val.get("states_safetensors_out").is_none());
                            let emit_states = val
                                .get("emit_states_blob")
                                .and_then(serde_json::Value::as_bool)
                                .unwrap_or(false);
                            let out = ExoIsaTurnOutput {
                                channel: ExoChannel::Rg,
                                pre_plan_channel: None,
                                orient_thinking_md: "check".to_string(),
                                plan_section_md: None,
                                raw_payload: r#"{"pat":"x"}"#.to_string(),
                                injected_hud: None,
                                thinking_truncated: false,
                                payload_truncated: false,
                                spans: valid_option_c_spans(r#"{"pat":"x"}"#),
                                seq_len_after: 24,
                                captured_sites: BTreeMap::new(),
                                l23_clause_attn_mass: Vec::new(),
                                v41_whitened_max_lag4_cos: None,
                                visit41_anchor_id: None,
                                states_blob_sha256: emit_states.then(|| st_sha.clone()),
                                opcode_logits_13: std::collections::BTreeMap::new(),
                                ..ExoIsaTurnOutput::default()
                            };
                            serde_json::to_value(WorkerResponse::GeneratedSpan { output: out })
                                .expect("ser")
                        }
                        "generate_deflated_siblings" => {
                            let ws = &val["whitener_spec"];
                            assert!(ws.get("safetensors_path").is_none());
                            assert_eq!(ws["safetensors_blob_sha256"], exp_v41);
                            assert!(val.get("basis_safetensors_out").is_none());
                            assert_eq!(val["emit_basis_blob"], true);
                            let sib = ExoIsaTurnOutput {
                                channel: ExoChannel::Rg,
                                pre_plan_channel: None,
                                orient_thinking_md: "check".to_string(),
                                plan_section_md: None,
                                raw_payload: r#"{"pat":"a"}"#.to_string(),
                                injected_hud: None,
                                thinking_truncated: false,
                                payload_truncated: false,
                                spans: valid_option_c_spans(r#"{"pat":"a"}"#),
                                seq_len_after: 24,
                                captured_sites: BTreeMap::new(),
                                l23_clause_attn_mass: Vec::new(),
                                v41_whitened_max_lag4_cos: Some(0.05),
                                visit41_anchor_id: Some(0),
                                states_blob_sha256: None,
                                opcode_logits_13: std::collections::BTreeMap::new(),
                                ..ExoIsaTurnOutput::default()
                            };
                            let rep = ExoDeflatedSiblingsReply {
                                siblings: vec![sib],
                                stem_token_counts: vec![8],
                                basis_rank: 1,
                                shared_prefix_seq_len: 12,
                                max_pairwise_whitened_abs_cos: 0.0,
                                basis_safetensors_path: None,
                                basis_vectors: Vec::new(),
                                basis_blob_sha256: Some(bs_sha.clone()),
                                ..ExoDeflatedSiblingsReply::default()
                            };
                            serde_json::to_value(WorkerResponse::GeneratedDeflatedSiblings {
                                reply: portia_core::DeflatedSiblingsWireReply::Inkling(rep),
                            })
                            .expect("ser")
                        }
                        "capture_visit48_sidecar" => {
                            assert!(val.get("output_safetensors_path").is_none());
                            assert_eq!(val["emit_output_blob"], true);
                            serde_json::json!({
                                "status": "captured_visit48_sidecar",
                                "output_safetensors_path": null,
                                "output_blob_sha256": sc_sha,
                                "schema_version": "inkling-visit48-sidecar-v1",
                                "num_tokens": 4,
                                "num_visit_steps": 2,
                                "sha256": sc_sha,
                            })
                        }
                        "drop_kv_slots_prefix" => {
                            let pfx = val["prefix"].as_str().expect("prefix");
                            serde_json::to_value(WorkerResponse::DroppedKvSlots {
                                dropped_slots: vec![
                                    format!("{pfx}root"),
                                    format!("{pfx}impl+probe"),
                                ],
                            })
                            .expect("ser")
                        }
                        "reload_cartridge_bundle" => serde_json::json!({
                            "status": "runtime_metadata",
                            "provenance": {
                                "requested_model": "thinkingmachines/Inkling-2-Mini",
                                "cartridge_mounted": false
                            },
                            "available_banks": []
                        }),
                "drop_kv_slot" => serde_json::json!({
                            "status": "kv_slot_dropped",
                            "kv_slot": val["kv_slot"],
                            "existed": true
                        }),
                        other => panic!("unexpected rpc op {other}"),
                    };
                    let body = serde_json::to_vec(&out_val).expect("vec");
                    write_http_response(&mut stream, 200, "OK", "application/json", &body).await;
                });
            }
        });

        let mut client = HttpInklingWorkerClient::new_unhandshaken(
            &format!("http://{addr}/rpc"),
            MountedCartridgeState::UnpatchedBaseTrunk,
            BTreeMap::new(),
            RuntimeProvenance::default(),
        )
        .expect("http client");

        let make_turn_spec = |states_out: Option<std::path::PathBuf>| ExoIsaTurnRequestSpec {
            role_stance_bank: CartridgeBank::Base,
            orient_bank: CartridgeBank::OrientTrunk,
            branches: vec![ExoIsaBranchSpec {
                channel: ExoChannel::Rg,
                plan_gear_shift: None,
                payload_bank: CartridgeBank::ExoPayload(ExoChannel::Rg),
                payload_grammar: GrammarCartridgeSpec::Unconstrained,
                max_payload_tokens: 32,
                prefill_hud_text: None,
            }],
            visit41_deflator: Some(Visit41DeflationWireSpec {
                gamma: 1.0,
                safetensors_path: Some(v41_path.clone()),
                rut_cosine_threshold: Some(0.85),
                ..Visit41DeflationWireSpec::default()
            }),
            states_safetensors_out: states_out,
            ..ExoIsaTurnRequestSpec::default()
        };

        // Turn 1: HEAD 404 -> PUT (1x) -> RPC -> GET states_blob (row 0, 0 DELETE!):
        let states_dest = tmp.path().join("out_dir/turn1_states.safetensors");
        let out1 = client
            .generate_span(make_turn_spec(Some(states_dest.clone())), &CaptureRequest::none())
            .expect("turn 1 generate_span");
        assert_eq!(out1.visit41_anchor_id, Some(0));
        assert_eq!(head_count.load(Ordering::SeqCst), 1);
        assert_eq!(put_count.load(Ordering::SeqCst), 1);
        let (sh1, z1) =
            read_safetensors_mlp_in_shape_and_bytes(&std::fs::read(&states_dest).expect("read t1"));
        assert_eq!(sh1, vec![1, 2, 4]);

        // Turn 2 (same client, same whitener file, SAME states_dest & states_out_sha!):
        // `confirmed_remote_blobs` skips HEAD & PUT, CAS blob was NOT deleted on Turn 1 (`S2-2C`),
        // and `states_dest` appends `[1, 2, 4] -> [2, 2, 4]` instead of overwriting Turn 1!
        let out2 = client
            .generate_span(make_turn_spec(Some(states_dest.clone())), &CaptureRequest::none())
            .expect("turn 2 generate_span append");
        assert_eq!(out2.visit41_anchor_id, Some(1));
        assert_eq!(head_count.load(Ordering::SeqCst), 1);
        assert_eq!(put_count.load(Ordering::SeqCst), 1);
        let (sh2, z2) =
            read_safetensors_mlp_in_shape_and_bytes(&std::fs::read(&states_dest).expect("read t2"));
        assert_eq!(sh2, vec![2, 2, 4]);
        assert_eq!(&z2[..z1.len()], z1.as_slice());
        assert_eq!(&z2[z1.len()..], z1.as_slice());

        // Turn 3 (fresh client against warm remote CAS): HEAD returns 200 -> 0 additional PUTs!
        let mut fresh_client = HttpInklingWorkerClient::new_unhandshaken(
            &format!("http://{addr}/rpc"),
            MountedCartridgeState::UnpatchedBaseTrunk,
            BTreeMap::new(),
            RuntimeProvenance::default(),
        )
        .expect("fresh client");
        let basis_dest = tmp.path().join("out_dir/deflated_basis.safetensors");
        let sib_reply = fresh_client
            .generate_deflated_siblings(ExoDeflatedSiblingsRequest {
                base_turn: ExoIsaTurnRequestSpec {
                    visit41_deflator: None,
                    ..make_turn_spec(None)
                },
                k_siblings: 1,
                stem_tokens: DEFAULT_DEFLATED_SIBLING_STEM_TOKENS,
                gamma: 1.0,
                whitener_spec: Some(Visit41DeflationWireSpec {
                    gamma: 1.0,
                    safetensors_path: Some(v41_path.clone()),
                    ..Visit41DeflationWireSpec::default()
                }),
                basis_safetensors_out: Some(basis_dest.clone()),
                emit_basis_blob: false,
                seed_base: Some(42),
                ..ExoDeflatedSiblingsRequest::default()
            })
            .expect("fresh client generate_deflated_siblings");
        assert_eq!(head_count.load(Ordering::SeqCst), 2);
        assert_eq!(
            put_count.load(Ordering::SeqCst),
            1,
            "warm remote blob must NOT be re-uploaded on HEAD 200"
        );
        assert_eq!(
            sib_reply.basis_safetensors_path.as_deref(),
            Some(basis_dest.as_path())
        );
        assert_eq!(std::fs::read(&basis_dest).expect("read basis"), basis_out_bytes);

        // Visit48 sidecar over HTTP (`output_safetensors_path: null` + `output_blob_sha256`):
        let sidecar_dest = tmp.path().join("out_dir/ep0.visit48.safetensors");
        let sc_out = fresh_client
            .capture_visit48_sidecar(
                sidecar_dest.clone(),
                vec![VisitStepIndex::new(0), VisitStepIndex::new(47)],
                vec![ReplaySuffixSpan {
                    bank: CartridgeBank::Base,
                    pen: PenOwner::HarnessPen,
                    token_ids: vec![1, 2, 3, 4],
                }],
                16,
            )
            .expect("capture_visit48_sidecar over HTTP");
        assert_eq!(sc_out.output_safetensors_path, sidecar_dest);
        assert_eq!(std::fs::read(&sidecar_dest).expect("read sidecar"), sidecar_out_bytes);

        // A checked download remains locally recoverable when its visit order cannot be appended.
        use portia_arch::inkling::d1_bundle::states_io::{
            append_d1_states_safetensors, write_states_safetensors_atomic, D1StatesTensors,
        };
        let recovery_dir = tmp.path().join("retained");
        let incompatible = recovery_dir.join("states.safetensors");
        let reversed = D1StatesTensors::zeros(vec![41, 5], 1, 4).unwrap();
        write_states_safetensors_atomic(&reversed, &incompatible).unwrap();
        let before = std::fs::read(&incompatible).unwrap();
        let error = client
            .generate_span(
                make_turn_spec(Some(incompatible.clone())),
                &CaptureRequest::none(),
            )
            .expect_err("mismatched tensor visit order")
            .to_string();
        assert_eq!(std::fs::read(&incompatible).unwrap(), before);
        let retained = std::fs::read_dir(&recovery_dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|p| {
                p.file_name().unwrap().to_string_lossy().starts_with(".states.safetensors.slab.")
            })
            .expect("retained verified download");
        assert!(error.contains(retained.to_str().unwrap()), "{error}");
        assert_eq!(std::fs::read(&retained).unwrap(), states_out_bytes);
        let retried = append_d1_states_safetensors(&recovery_dir.join("retry.safetensors"), &retained);
        assert_eq!(retried.unwrap(), (0, 1));

        // Prefix KV drop RPC:
        let dropped = fresh_client
            .drop_kv_slots_prefix("job2_")
            .expect("drop_kv_slots_prefix");
        assert_eq!(dropped, vec!["job2_root", "job2_impl+probe"]);

        // Immutable CAS rule (`S2-2C`): client NEVER issues `DELETE /blobs/{sha}`!
        let deleted = delete_shas.lock().unwrap().clone();
        assert!(
            deleted.is_empty(),
            "immutable CAS client must never DELETE /blobs/{{sha}}, got {deleted:?}"
        );

        // Tampered blob download MUST fail SHA-256 verification and leave zero file at `corrupt_dest`:
        let corrupt_dest = tmp.path().join("out_dir/must_not_exist.safetensors");
        let corrupt_err = fresh_client
            .blob_client()
            .download_blob_to_path(&corrupt_sha, &corrupt_dest, false)
            .expect_err("tampered blob must fail SHA-256 check");
        assert!(
            corrupt_err.to_string().contains("SHA-256 mismatch"),
            "unexpected error: {corrupt_err:#}"
        );
        assert!(!corrupt_dest.exists(), "corrupt temp file must not be persisted");

        rt.shutdown_background();
    }

    #[test]
    fn http_backon_retry_preserves_idempotency_key_across_socket_drop_and_503_without_retrying_409() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("tokio rt");
        let listener = rt
            .block_on(TokioTcpListener::bind("127.0.0.1:0"))
            .expect("bind");
        let addr = listener.local_addr().expect("addr");

        let attempt_counter = Arc::new(AtomicUsize::new(0));
        let seen_keys: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
        let return_409 = Arc::new(AtomicBool::new(false));
        let count_409 = Arc::new(AtomicUsize::new(0));

        let ac_srv = Arc::clone(&attempt_counter);
        let keys_srv = Arc::clone(&seen_keys);
        let r409_srv = Arc::clone(&return_409);
        let c409_srv = Arc::clone(&count_409);

        rt.spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let ac = Arc::clone(&ac_srv);
                let keys = Arc::clone(&keys_srv);
                let r409 = Arc::clone(&r409_srv);
                let c409 = Arc::clone(&c409_srv);

                tokio::spawn(async move {
                    let Ok(Some(req)) = read_one_http_request(&mut stream).await else {
                        return;
                    };
                    if r409.load(Ordering::SeqCst) {
                        c409.fetch_add(1, Ordering::SeqCst);
                        write_http_response(
                            &mut stream,
                            409,
                            "Conflict",
                            "application/json",
                            br#"{"message":"slot busy conflict"}"#,
                        )
                        .await;
                        return;
                    }

                    let idem = req
                        .headers
                        .get("idempotency-key")
                        .cloned()
                        .unwrap_or_default();
                    let xreq = req
                        .headers
                        .get("x-portia-request-id")
                        .cloned()
                        .unwrap_or_default();
                    keys.lock().unwrap().push((idem, xreq));

                    let n = ac.fetch_add(1, Ordering::SeqCst);
                    match n {
                        0 => {
                            // Simulate abrupt TCP reset / EOF mid-flight:
                            drop(stream);
                        }
                        1 => {
                            write_http_response(
                                &mut stream,
                                503,
                                "Service Unavailable",
                                "text/plain",
                                b"gateway warming",
                            )
                            .await;
                        }
                        _ => {
                            write_http_response(
                                &mut stream,
                                200,
                                "OK",
                                "application/json",
                                br#"{"status":"prefilled","token_ids":[7,8]}"#,
                            )
                            .await;
                        }
                    }
                });
            }
        });

        let mut client = HttpInklingWorkerClient::new_unhandshaken(
            &format!("http://{addr}/rpc"),
            MountedCartridgeState::UnpatchedBaseTrunk,
            BTreeMap::new(),
            RuntimeProvenance::default(),
        )
        .expect("http client");

        let prefill_out = client
            .prefill(
                CartridgeBank::Base,
                PenOwner::HarnessPen,
                NormalizedWireChunk::normalize("retry probe", None),
                KvPrefillDisposition::ResetSessionKv,
                &CaptureRequest::none(),
            )
            .expect("prefill must succeed on 3rd attempt via backon");
        assert_eq!(prefill_out.token_ids, vec![7, 8]);
        assert_eq!(attempt_counter.load(Ordering::SeqCst), 3);

        let recorded = seen_keys.lock().unwrap().clone();
        assert_eq!(recorded.len(), 3);
        let first_idem = &recorded[0].0;
        assert_eq!(first_idem.len(), 36, "expected UUIDv4 Idempotency-Key");
        for (idem, xreq) in &recorded {
            assert_eq!(idem, first_idem, "Idempotency-Key MUST remain identical across retries");
            assert_eq!(xreq, first_idem, "X-Portia-Request-Id MUST match Idempotency-Key");
        }

        // Non-transient HTTP 409 MUST fail immediately without retrying:
        return_409.store(true, Ordering::SeqCst);
        let err_409 = client
            .prefill(
                CartridgeBank::Base,
                PenOwner::HarnessPen,
                NormalizedWireChunk::normalize("conflict probe", None),
                KvPrefillDisposition::ResetSessionKv,
                &CaptureRequest::none(),
            )
            .expect_err("HTTP 409 must fail closed");
        assert_eq!(
            count_409.load(Ordering::SeqCst),
            1,
            "HTTP 409 must NOT be retried by backon (got {err_409:#})"
        );

        rt.shutdown_background();
    }

    #[test]
    fn http_fallback_poison_retires_forks_before_the_next_retry() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let listener = rt.block_on(TokioTcpListener::bind("127.0.0.1:0")).unwrap();
        let addr = listener.local_addr().unwrap();
        let retry_posts = Arc::new(AtomicUsize::new(0));
        let (arrived, first_retry_post) = std::sync::mpsc::channel();
        let release = Arc::new(tokio::sync::Notify::new());
        let server_count = Arc::clone(&retry_posts);
        let server_release = Arc::clone(&release);
        rt.spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let count = Arc::clone(&server_count);
                let release = Arc::clone(&server_release);
                let arrived = arrived.clone();
                tokio::spawn(async move {
                    let Some(req) = read_one_http_request(&mut stream).await.unwrap() else { return };
                    let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
                    let (status, reason, content_type, reply): (_, _, _, &[u8]) = match body["op"].as_str() {
                        Some("reset_session") if count.fetch_add(1, Ordering::SeqCst) == 0 => {
                            arrived.send(()).unwrap();
                            release.notified().await;
                            (503, "Unavailable", "text/plain", b"retry")
                        }
                        Some("begin_task") if req.path == "/rpc" => {
                            (404, "Not Found", "text/plain", b"missing endpoint")
                        }
                        Some("begin_task") => {
                            (404, "Not Found", "application/json", br#"{"status":"error","message":"rollback fault","error_kind":"worker_poisoned"}"#)
                        }
                        _ => (200, "OK", "application/json", br#"{"status":"prefilled","token_ids":[]}"#),
                    };
                    write_http_response(&mut stream, status, reason, content_type, reply).await;
                });
            }
        });

        let mut client = HttpInklingWorkerClient::new_unhandshaken(
            &format!("http://{addr}/rpc"),
            MountedCartridgeState::UnpatchedBaseTrunk,
            BTreeMap::new(),
            RuntimeProvenance::default(),
        )
        .unwrap();
        let mut retrying = client.fork_kv_slot("waiting");
        let pending = std::thread::spawn(move || retrying.reset_session());
        first_retry_post
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        let first = client.reset_task_state();
        release.notify_one();
        let second = pending.join().unwrap();
        for outcome in [first, second] {
            assert!(
                matches!(outcome.unwrap_err().downcast_ref::<portia_runtime::WorkerFatalError>(),
                Some(portia_runtime::WorkerFatalError::WorkerPoisoned { message }) if message == "rollback fault")
            );
        }
        assert_eq!(retry_posts.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn http_cancellation_token_and_episode_deadline_fire_post_cancel_under_200ms() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("tokio rt");
        let listener = rt
            .block_on(TokioTcpListener::bind("127.0.0.1:0"))
            .expect("bind");
        let addr = listener.local_addr().expect("addr");

        let cancel_paths: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let cancel_srv = Arc::clone(&cancel_paths);

        rt.spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let c_paths = Arc::clone(&cancel_srv);
                tokio::spawn(async move {
                    let Ok(Some(req)) = read_one_http_request(&mut stream).await else {
                        return;
                    };
                    if req.path == "/cancel-slots" {
                        let parsed: serde_json::Value =
                            serde_json::from_slice(&req.body).expect("cancel-slots json");
                        let slots: Vec<String> = parsed["slot_ids"]
                            .as_array()
                            .expect("slot_ids array")
                            .iter()
                            .map(|v| v.as_str().expect("slot str").to_string())
                            .collect();
                        c_paths
                            .lock()
                            .unwrap()
                            .push(format!("/cancel-slots:{}", slots.join(",")));
                        write_http_response(
                            &mut stream,
                            200,
                            "OK",
                            "application/json",
                            br#"{"status":"ok","cancelled":true}"#,
                        )
                        .await;
                        return;
                    }
                    if req.path.starts_with("/cancel/") {
                        c_paths.lock().unwrap().push(req.path.clone());
                        write_http_response(
                            &mut stream,
                            200,
                            "OK",
                            "application/json",
                            br#"{"cancelled":true}"#,
                        )
                        .await;
                        return;
                    }
                    // Simulate a stalled GPU decode (`30s`) unless client aborts!
                    let val: serde_json::Value =
                        serde_json::from_slice(&req.body).unwrap_or_default();
                    if val.get("op").and_then(serde_json::Value::as_str) == Some("drop_kv_slot") {
                        write_http_response(
                            &mut stream,
                            200,
                            "OK",
                            "application/json",
                            br#"{"status":"kv_slot_dropped","kv_slot":"x","existed":true}"#,
                        )
                        .await;
                        return;
                    }
                    tokio::time::sleep(Duration::from_secs(30)).await;
                });
            }
        });

        let base = HttpInklingWorkerClient::new_unhandshaken(
            &format!("http://{addr}/rpc"),
            MountedCartridgeState::UnpatchedBaseTrunk,
            BTreeMap::new(),
            RuntimeProvenance::default(),
        )
        .expect("http client");

        // 1. Explicit `CancellationToken` aborts stalled RPC and fires `POST /cancel-slots` in < 200ms!
        let mut slot_a = ConfiguredWorkerClient::Http(base.fork_kv_slot("slot_cancel_a"));
        let tok = CancellationToken::new();
        slot_a.set_cancellation_token(tok.clone());
        let tok_trigger = tok.clone();
        let cancel_delay = Duration::from_millis(30);
        std::thread::spawn(move || {
            std::thread::sleep(cancel_delay);
            tok_trigger.cancel();
        });
        let t0 = Instant::now();
        let cancel_err = slot_a
            .prefill(
                CartridgeBank::Base,
                PenOwner::HarnessPen,
                NormalizedWireChunk::normalize("hang a", None),
                KvPrefillDisposition::ResetSessionKv,
                &CaptureRequest::none(),
            )
            .expect_err("cancelled prefill must abort");
        let after_cancel = t0.elapsed().saturating_sub(cancel_delay);
        assert!(
            after_cancel < Duration::from_millis(200),
            "CancellationToken took {:?} after cancel (> 200ms): {cancel_err:#}",
            after_cancel
        );
        assert!(cancel_paths
            .lock()
            .unwrap()
            .contains(&"/cancel-slots:slot_cancel_a".to_string()));
        slot_a.set_cancellation_token(CancellationToken::new());

        // 2. `episode_deadline` clamps RPC timeout and fires `POST /cancel-slots` in < 200ms!
        let mut slot_b = ConfiguredWorkerClient::Http(base.fork_kv_slot("slot_deadline_b"));
        let budget = Duration::from_millis(45);
        slot_b.set_episode_deadline(Some(Instant::now() + budget));
        let t1 = Instant::now();
        let dl_err = slot_b
            .prefill(
                CartridgeBank::Base,
                PenOwner::HarnessPen,
                NormalizedWireChunk::normalize("hang b", None),
                KvPrefillDisposition::ResetSessionKv,
                &CaptureRequest::none(),
            )
            .expect_err("expired episode_deadline must abort");
        let over_deadline = t1.elapsed().saturating_sub(budget);
        assert!(
            over_deadline < Duration::from_millis(200),
            "episode_deadline took {:?} past deadline (> 200ms): {dl_err:#}",
            over_deadline
        );
        assert!(cancel_paths
            .lock()
            .unwrap()
            .contains(&"/cancel-slots:slot_deadline_b".to_string()));
        slot_b.set_episode_deadline(None);

        // 3. Episode-teardown prefix cancel continues to route to `POST /cancel/{prefix}`:
        slot_b.cancel_slot_or_prefix("ep_prefix_");
        assert!(cancel_paths
            .lock()
            .unwrap()
            .contains(&"/cancel/ep_prefix_".to_string()));

        rt.shutdown_background();
    }

    #[test]
    fn raw_prefix_timeout_cancels_only_the_output_and_allows_sibling_recovery() {
        let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
        let listener = rt.block_on(TokioTcpListener::bind("127.0.0.1:0")).unwrap();
        let addr = listener.local_addr().unwrap();
        let warm = Arc::new(Mutex::new(BTreeSet::from([
            "parent".to_owned(), "child".to_owned(), "sibling".to_owned(),
        ])));
        let server_slots = Arc::clone(&warm);
        rt.spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let slots_in = Arc::clone(&server_slots);
                tokio::spawn(async move {
                    let Some(req) = read_one_http_request(&mut stream).await.unwrap() else { return };
                    let row: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
                    let reply = if req.path == "/cancel-slots" {
                        for slot in row["slot_ids"].as_array().unwrap() {
                            slots_in.lock().unwrap().remove(slot.as_str().unwrap());
                        }
                        serde_json::json!({"status": "ok"})
                    } else if row["op"] == "generate_raw_tokens" {
                        tokio::time::sleep(Duration::from_millis(350)).await;
                        return;
                    } else if row["op"] == "clone_kv_slot" {
                        let src = row["src_kv_slot"].as_str().unwrap();
                        let dst = row["dst_kv_slot"].as_str().unwrap();
                        let mut slots = slots_in.lock().unwrap();
                        let existed = slots.contains(src);
                        if existed {
                            slots.insert(dst.to_owned());
                        }
                        serde_json::json!({"status": "kv_slot_cloned", "src_kv_slot": src, "dst_kv_slot": dst,
                            "existed": existed, "reprefilled": false, "seq_len": 1})
                    } else {
                        serde_json::json!({"status": "kv_slot_dropped", "kv_slot": row["kv_slot"], "existed": true})
                    };
                    write_http_response(&mut stream, 200, "OK", "application/json", &serde_json::to_vec(&reply).unwrap()).await;
                });
            }
        });

        let mut base = HttpInklingWorkerClient::new_unhandshaken(
            &format!("http://{addr}/rpc"), MountedCartridgeState::UnpatchedBaseTrunk,
            BTreeMap::new(), RuntimeProvenance::default(),
        ).unwrap();
        // Pre-send deadline expiry MUST NOT fire `/cancel-slots`:
        let mut pre_expired = base.fork_kv_slot("child").with_episode_deadline(Some(Instant::now()));
        let pre_err = pre_expired.generate_raw_tokens(portia_core::relay::protocol::GenerateRawTokensRequest {
            prefix_slot_id: Some("parent".into()), ..Default::default()
        }).unwrap_err();
        assert!(matches!(pre_err, portia_runtime::RuntimeError::WorkerFatal(portia_runtime::WorkerFatalError::Timeout(_))));
        assert!(warm.lock().unwrap().contains("child"), "pre-send deadline expiry must not cancel warm slot");

        // Post-send in-flight deadline expiry MUST fire `/cancel-slots` on writable output slot only:
        let mut child = pre_expired.with_episode_deadline(Some(Instant::now() + Duration::from_millis(80)));
        let error = child.generate_raw_tokens(portia_core::relay::protocol::GenerateRawTokensRequest {
            prefix_slot_id: Some("parent".into()), ..Default::default()
        }).unwrap_err();
        assert!(matches!(error, portia_runtime::RuntimeError::WorkerFatal(portia_runtime::WorkerFatalError::Timeout(_))));
        assert!(!warm.lock().unwrap().contains("child"));
        assert!(warm.lock().unwrap().contains("parent"));
        assert!(base.clone_kv_slot("parent", "child").unwrap());
        child.set_episode_deadline(Some(Instant::now() + Duration::from_millis(80)));
        let error = child.generate_raw_tokens(portia_core::relay::protocol::GenerateRawTokensRequest {
            prefix_slot_id: Some("parent".into()),
            kv_persistence: portia_core::RawKvPersistence::DiscardEphemeral,
            ..Default::default()
        }).unwrap_err();
        assert!(matches!(error, portia_runtime::RuntimeError::WorkerFatal(portia_runtime::WorkerFatalError::Timeout(_))));
        assert!(warm.lock().unwrap().contains("child"));
        assert!(base.clone_kv_slot("sibling", "next").unwrap());
    }

    #[test]
    fn http_frontier_timeout_releases_owned_slots_after_handle_close() {
        assert_http_frontier_transport_loss_releases_owned_slots(false);
    }

    #[test]
    fn http_frontier_cancellation_releases_owned_slots_after_handle_close() {
        assert_http_frontier_transport_loss_releases_owned_slots(true);
    }

    fn assert_http_frontier_transport_loss_releases_owned_slots(cancel_after_admission: bool) {
        use portia_core::provenance::{
            ComputeDtype, MeasuredWorkerHello, QueryLayout, RmsNormWeightConvention,
        };
        use portia_core::relay::GenerateRawTokensRequest;
        use portia_core::RawKvPersistence;
        use portia_runtime::{FrontierStdioWorker, PhysicalQwenWorker, RuntimeError, WorkerFatalError};
        const MODEL: &str = "Qwen/Qwen3-0.6B-Base";
        let hello = MeasuredWorkerHello {
            canonical_model_family: MODEL.into(),
            config_sha256: "11".repeat(32),
            tokenizer_sha256: "22".repeat(32),
            compute_dtype: ComputeDtype::Bfloat16,
            rmsnorm_convention: RmsNormWeightConvention::DirectWeight,
            rms_norm_eps: 1e-6,
            query_layout: QueryLayout::Plain,
            tie_word_embeddings: true,
            hidden_size: 1024,
            intermediate_size: 3072,
            num_hidden_layers: 28,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            vocab_size: 151_936,
            resident_pin_sha256: None,
            recurrent_shutter_sha256: None,
            mounted_banks_sha256: None,
            eos_token_ids: Vec::new(),
            capabilities: BTreeSet::from(["frontier_slot_batch".into()]),
        };
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2).enable_all().build().unwrap();
        let listener = rt.block_on(TokioTcpListener::bind("127.0.0.1:0")).unwrap();
        let url = format!("http://{}/rpc", listener.local_addr().unwrap());
        let warm = Arc::new(Mutex::new(BTreeSet::new()));
        let server_warm = Arc::clone(&warm);
        let (saw_batch, batch_received) = std::sync::mpsc::channel();
        rt.spawn(async move {
            let mut epoch = 73;
            let mut withheld_reply = None;
            while let Ok((mut stream, _)) = listener.accept().await {
                let Some(req) = read_one_http_request(&mut stream).await.unwrap() else { continue };
                let row: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
                let op = row["op"].as_str().unwrap_or("");
                let mut status = 200;
                let reply = if op == "runtime_metadata" {
                    serde_json::json!({
                        "status": "runtime_metadata", "mount_epoch": epoch, "worker_pid": 321,
                        "executable_ready": true, "frontier_max_batch_size": 2,
                        "provenance": {"measured_hello": hello}
                    })
                } else if req.headers.get("x-portia-mount-epoch") != Some(&epoch.to_string())
                    || req.headers.get("x-portia-bank-release").map(String::as_str) != Some("unreleased")
                {
                    status = 409;
                    serde_json::json!({"status": "error", "error_kind": "stale_mount_epoch", "message": "stale"})
                } else if req.path == "/cancel-slots" {
                    for slot in row["slot_ids"].as_array().unwrap() {
                        server_warm.lock().unwrap().remove(slot.as_str().unwrap());
                    }
                    drop(withheld_reply.take());
                    serde_json::json!({"status": "ok"})
                } else if op == "frontier_slot_batch" {
                    saw_batch.send(row).unwrap();
                    withheld_reply = Some(stream);
                    continue;
                } else if op == "clone_kv_slot" {
                    let src = row["src_kv_slot"].as_str().unwrap();
                    let dst = row["dst_kv_slot"].as_str().unwrap();
                    let mut warm = server_warm.lock().unwrap();
                    let existed = warm.contains(src);
                    if existed { warm.insert(dst.into()); }
                    serde_json::json!({"status": "kv_slot_cloned", "src_kv_slot": src,
                        "dst_kv_slot": dst, "existed": existed, "seq_len": usize::from(existed)})
                } else if op == "drop_kv_slot" {
                    let slot = row["kv_slot"].as_str().unwrap();
                    let existed = server_warm.lock().unwrap().remove(slot);
                    serde_json::json!({"status": "kv_slot_dropped", "kv_slot": slot, "existed": existed})
                } else if op == "reload_cartridge_bundle" && server_warm.lock().unwrap().is_empty() {
                    epoch += 1;
                    serde_json::json!({"status": "runtime_metadata", "mount_epoch": epoch})
                } else {
                    status = 409;
                    serde_json::json!({"status": "error", "message": "busy"})
                };
                write_http_response(&mut stream, status, if status == 200 { "OK" } else { "Conflict" },
                    "application/json", &serde_json::to_vec(&reply).unwrap()).await;
            }
        });

        let connect = || {
            let mut client = HttpInklingWorkerClient::new_unhandshaken(
                &url, MountedCartridgeState::UnpatchedBaseTrunk, BTreeMap::new(),
                RuntimeProvenance::default(),
            ).unwrap();
            client.handshake_runtime_metadata(MODEL).unwrap();
            client
        };
        let mut old = connect();
        let cancellation = CancellationToken::new();
        if cancel_after_admission {
            old.set_cancellation_token(cancellation.clone());
        } else {
            old.set_rpc_timeout(Duration::from_secs(2));
        }
        let physical = PhysicalQwenWorker::from(old);
        let frontier = FrontierStdioWorker::new(physical.clone(), 2, None).unwrap().unwrap();
        let mut lanes = frontier.qwen_cohort(&[0, 1]).unwrap();
        let peer = SharedStdioWorkerHandle::qwen_job(connect(), 1);
        let stale = frontier.qwen_job(2);
        let committed = lanes[0].kv_slot().to_owned();
        let discarded = lanes[1].kv_slot().to_owned();
        let parent = lanes[1].snapshot_slot("nursery_parent.0.0");
        warm.lock().unwrap().extend([committed.clone(), discarded.clone(), peer.kv_slot().into()]);
        assert!(lanes[1].clone_kv_slot("default", "pre_turn").unwrap());
        let source = discarded.strip_suffix("default").unwrap().to_owned() + "pre_turn";
        assert!(physical.clone_kv_slot(&discarded, &parent).unwrap());

        let batch = std::thread::scope(|scope| {
            for (lane, kv_persistence) in lanes.iter_mut().zip([
                RawKvPersistence::CommitSlot, RawKvPersistence::DiscardEphemeral,
            ]) {
                scope.spawn(move || {
                    assert!(matches!(
                        lane.generate_raw_tokens(GenerateRawTokensRequest {
                            prefix_slot_id: Some(match kv_persistence {
                                RawKvPersistence::CommitSlot => "default",
                                RawKvPersistence::DiscardEphemeral => "pre_turn",
                            }.into()),
                            kv_persistence,
                            ..Default::default()
                        }),
                        Err(RuntimeError::WorkerFatal(WorkerFatalError::WorkerPoisoned { .. }))
                    ));
                });
            }
            let batch = batch_received.recv_timeout(Duration::from_secs(5));
            if cancel_after_admission {
                cancellation.cancel();
            }
            batch.expect("frontier batch was admitted")
        });
        assert_eq!(batch["requests"][1]["prefix_slot_id"], source);
        assert_eq!(batch["requests"][1]["kv_slot"], discarded);
        assert_eq!(batch["requests"][1]["kv_persistence"], "discard_ephemeral");
        assert_eq!(*warm.lock().unwrap(), BTreeSet::from([
            source, discarded, parent.clone(), peer.kv_slot().to_owned(),
        ]));
        assert!(!lanes[0].is_worker_healthy());
        assert!(matches!(lanes[0].reset_session(),
            Err(RuntimeError::WorkerFatal(WorkerFatalError::WorkerPoisoned { .. }))));
        assert!(matches!(physical.drop_kv_slot(peer.kv_slot()),
            Err(RuntimeError::WorkerFatal(WorkerFatalError::WorkerPoisoned { .. }))));
        drop(lanes);
        assert!(physical.drop_kv_slot(&parent).unwrap());
        assert_eq!(*warm.lock().unwrap(), BTreeSet::from([peer.kv_slot().to_owned()]));
        drop(peer);

        let remounted_epoch: u64 = rt.block_on(async {
            reqwest::Client::new().post(&url)
                .header("X-Portia-Mount-Epoch", "73")
                .header("X-Portia-Bank-Release", "unreleased")
                .json(&serde_json::json!({"op": "reload_cartridge_bundle", "cartridge_blob_sha256": null}))
                .send().await.unwrap().error_for_status().unwrap()
                .json::<serde_json::Value>().await.unwrap()["mount_epoch"].as_u64().unwrap()
        });
        assert_eq!(connect().mount_epoch(), Some(remounted_epoch));
        let reused = stale.kv_slot().to_owned();
        warm.lock().unwrap().insert(reused.clone());
        drop(stale);
        assert!(warm.lock().unwrap().contains(&reused));
    }

    #[test]
    fn http_reload_cartridge_bundle_autosyncs_mismatched_sha_and_unmounts_none() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let cart_path = tmp.path().join("hot_swap_cartridge.json");
        let w_down_orient: Vec<Vec<f64>> = (0..64)
            .map(|r| if r % 2 == 0 { vec![0.15, 0.15] } else { vec![0.0, 0.0] })
            .collect();
        let cart_json = serde_json::json!({
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 32,
            "widened_slots": 2,
            "mode_grammars": {"Probe": GrammarCartridgeSpec::Unconstrained},
            "banks": {
                "OrientTrunk": {
                    "17@2": [{
                        "slot_lo": 32,
                        "slot_hi": 34,
                        "w_gate": [vec![0.2f64; 64], vec![-0.2f64; 64]],
                        "w_up": [vec![0.3f64; 64], vec![0.3f64; 64]],
                        "w_down": w_down_orient,
                        "pass_scale": [1.0, 1.0, 0.0]
                    }]
                }
            }
        });
        std::fs::write(
            &cart_path,
            serde_json::to_vec_pretty(&cart_json).expect("ser"),
        )
        .expect("write cart");
        let (local_sha, _) = hash_local_file_sha256(&cart_path).expect("local sha");

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("tokio rt");
        let listener = rt
            .block_on(TokioTcpListener::bind("127.0.0.1:0"))
            .expect("bind");
        let addr = listener.local_addr().expect("addr");

        let server_cart_sha: Arc<Mutex<Option<String>>> =
            Arc::new(Mutex::new(Some("0".repeat(64))));
        let uploaded_blobs: Arc<Mutex<BTreeMap<String, Vec<u8>>>> =
            Arc::new(Mutex::new(BTreeMap::new()));
        let reload_calls: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));

        let stale_requests = Arc::new(Mutex::new(Vec::new()));
        let guarded_requests = Arc::clone(&stale_requests);
        let srv_sha = Arc::clone(&server_cart_sha);
        let srv_blobs = Arc::clone(&uploaded_blobs);
        let srv_reloads = Arc::clone(&reload_calls);

        rt.spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let cur_sha = Arc::clone(&srv_sha);
                let blobs = Arc::clone(&srv_blobs);
                let reloads = Arc::clone(&srv_reloads);
                let guarded_requests = Arc::clone(&guarded_requests);
                tokio::spawn(async move {
                    let Ok(Some(req)) = read_one_http_request(&mut stream).await else {
                        return;
                    };
                    if let Some(sha) = req.path.strip_prefix("/blobs/") {
                        match req.method.as_str() {
                            "HEAD" => {
                                let has = blobs.lock().unwrap().contains_key(sha);
                                write_http_response(
                                    &mut stream,
                                    if has { 200 } else { 404 },
                                    if has { "OK" } else { "Not Found" },
                                    "application/octet-stream",
                                    b"",
                                )
                                .await;
                            }
                            "PUT" => {
                                blobs.lock().unwrap().insert(sha.to_string(), req.body);
                                write_http_response(
                                    &mut stream,
                                    201,
                                    "Created",
                                    "application/json",
                                    br#"{"stored":true}"#,
                                )
                                .await;
                            }
                            other => panic!("unexpected blob method {other}"),
                        }
                        return;
                    }

                    let val: serde_json::Value =
                        serde_json::from_slice(&req.body).expect("rpc json");
                    let op = val["op"].as_str().unwrap_or(&req.path);
                    let epoch_header = req.headers.get("x-portia-mount-epoch").cloned();
                    if matches!(op, "reset_session" | "drop_kv_slot" | "/cancel/obsolete" | "/cancel-slots") {
                        guarded_requests.lock().unwrap().push((
                            op.to_owned(), epoch_header.clone(), req.headers.get("x-portia-bank-release").cloned(),
                        ));
                    }
                    let epoch = reloads.lock().unwrap().len() as u64;
                    if op != "runtime_metadata" && req.headers.get("x-portia-mount-epoch") != Some(&epoch.to_string()) {
                        write_http_response(&mut stream, 409, "Conflict", "application/json",
                            br#"{"status":"error","message":"epoch changed","error_kind":"stale_mount_epoch"}"#).await;
                        return;
                    }
                    let resp = match op {
                        "runtime_metadata" => {
                            let active = cur_sha.lock().unwrap().clone();
                            serde_json::json!({
                                "status": "runtime_metadata",
                                "mount_epoch": epoch,
                                "provenance": {
                                    "requested_model": "thinkingmachines/Inkling-2-Mini",
                                    "cartridge_mounted": active.is_some(),
                                    "cartridge_sha256": active,
                                },
                                "available_banks": if active.is_some() { vec!["OrientTrunk"] } else { Vec::<&str>::new() }
                            })
                        }
                        "reload_cartridge_bundle" => {
                            let req_blob = val
                                .get("cartridge_blob_sha256")
                                .and_then(serde_json::Value::as_str)
                                .map(str::to_owned);
                            reloads.lock().unwrap().push(req_blob.clone());
                            if let Some(ref s) = req_blob {
                                assert!(
                                    blobs.lock().unwrap().contains_key(s),
                                    "server must receive blob upload before reload_cartridge_bundle"
                                );
                            }
                            *cur_sha.lock().unwrap() = req_blob.clone();
                            serde_json::json!({
                                "status": "runtime_metadata",
                                "mount_epoch": epoch + 1,
                                "provenance": {
                                    "requested_model": "thinkingmachines/Inkling-2-Mini",
                                    "cartridge_mounted": req_blob.is_some(),
                                    "cartridge_sha256": req_blob,
                                },
                                "available_banks": if req_blob.is_some() { vec!["OrientTrunk"] } else { Vec::<&str>::new() }
                            })
                        }
                        other => panic!("unexpected op {other}"),
                    };
                    let body = serde_json::to_vec(&resp).expect("vec");
                    write_http_response(&mut stream, 200, "OK", "application/json", &body).await;
                });
            }
        });

        let launch_opts = WorkerLaunchOptions {
            model_family: Some("inkling".to_string()),
            allow_cartridge_model_mismatch: false,
            trace_jsonl: None,
        };
        let url = format!("http://{addr}/rpc");

        // 1. Mismatched remote `cartridge_sha256` uploads `cart_path` and hot-swaps via `reload_cartridge_bundle`:
        let synced = connect_configured_http_worker(
            "thinkingmachines/Inkling-2-Mini",
            &portia_core::CartridgeRequestSpec::ExplicitFile(cart_path.clone()),
            &url,
            "hot_swap_cartridge.json",
            false,
            &launch_opts,
        )
        .expect("hot-swap cartridge connect");
        assert_eq!(
            synced.provenance().cartridge_sha256.as_deref(),
            Some(local_sha.as_str())
        );
        assert!(synced.provenance().cartridge_mounted);
        assert_eq!(synced.manifest_mode_grammar(Mode::Probe), Some(GrammarCartridgeSpec::Unconstrained));
        assert!(synced.mounted_cartridge().has_manifest_bank(CartridgeBank::OrientTrunk));
        assert_eq!(reload_calls.lock().unwrap().len(), 1);

        // 2. Reconnecting with the SAME cartridge hits matching SHA -> 0 extra reload calls!
        let _already_synced = connect_configured_http_worker(
            "thinkingmachines/Inkling-2-Mini",
            &portia_core::CartridgeRequestSpec::ExplicitFile(cart_path.clone()),
            &url,
            "hot_swap_cartridge.json",
            false,
            &launch_opts,
        )
        .expect("already-synced cartridge connect");
        assert_eq!(reload_calls.lock().unwrap().len(), 1);

        // 3. Connecting with `--cartridge none` unmounts the remote cartridge (`cartridge_blob_sha256: None`):
        let unmounted = connect_configured_http_worker(
            "thinkingmachines/Inkling-2-Mini",
            &portia_core::CartridgeRequestSpec::UnpatchedBase,
            &url,
            "none",
            false,
            &launch_opts,
        )
        .expect("unmount cartridge connect");
        assert!(!unmounted.provenance().cartridge_mounted);
        assert!(unmounted.mounted_cartridge().is_unpatched_base_trunk());
        assert_eq!(
            reload_calls.lock().unwrap().as_slice(),
            &[Some(local_sha.clone()), None]
        );

        // 4. Re-mount `cart_path`, then connect with `cartridge: None` (`"stock"` arm /
        //    `CartridgeRequestSpec::AutoDefaultForModel`) via `connect_worker_from_specs` and verify
        //    it ALWAYS sends `reload_cartridge_bundle(None)` to unmount the resident `:18880` cartridge!
        let remounted = connect_configured_http_worker(
            "thinkingmachines/Inkling-2-Mini",
            &portia_core::CartridgeRequestSpec::ExplicitFile(cart_path.clone()),
            &url,
            "hot_swap_cartridge.json",
            false,
            &launch_opts,
        )
        .expect("remount cartridge connect");
        assert!(remounted.provenance().cartridge_mounted);

        let stock_client = portia_runtime::connect_worker_from_specs(
            "thinkingmachines/Inkling-2-Mini",
            &portia_core::CartridgeRequestSpec::AutoDefaultForModel,
            &portia_core::WorkerEndpointSpec::ResidentHttp(url.clone()),
            "none (Base W_0, default)",
            false,
            &launch_opts,
        )
        .expect("connect_worker_from_specs stock unmount");
        assert!(!stock_client.provenance().cartridge_mounted);
        assert_eq!(
            stock_client.bank_resolution_policy(),
            portia_core::relay::BankResolutionPolicy::UnpatchedBaseTrunk
        );
        assert_eq!(
            reload_calls.lock().unwrap().as_slice(),
            &[Some(local_sha.clone()), None, Some(local_sha), None]
        );

        assert_eq!(synced.mount_epoch(), Some(1));
        assert_eq!(unmounted.mount_epoch(), Some(2));
        assert_eq!(remounted.mount_epoch(), Some(3));
        let mut old_slot = synced.fork_kv_slot("obsolete");
        let stale = old_slot.reset_session();
        assert!(matches!(stale, Err(portia_runtime::RuntimeError::StaleMountEpoch { .. })));
        old_slot.cancel_remote_slot_or_prefix("obsolete");
        old_slot.cancel_remote_slots(&["obsolete".into()]);
        drop(old_slot);
        let guarded_requests = stale_requests.lock().unwrap().clone();
        let expected: Vec<_> = ["reset_session", "/cancel/obsolete", "/cancel-slots", "drop_kv_slot"]
            .map(|op| (op.to_owned(), Some("1".into()), Some("unreleased".into())))
            .into_iter().collect();
        assert_eq!(guarded_requests, expected);
        rt.shutdown_background();
    }

    #[test]
    fn http_lease_heartbeat_keepalive_and_configured_worker_trace_task_id_advance() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("tokio rt");
        let listener = rt
            .block_on(TokioTcpListener::bind("127.0.0.1:0"))
            .expect("bind");
        let addr = listener.local_addr().expect("addr");

        let heartbeats: Arc<Mutex<Vec<serde_json::Value>>> = Arc::new(Mutex::new(Vec::new()));
        let hb_srv = Arc::clone(&heartbeats);
        rt.spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let hb_vec = Arc::clone(&hb_srv);
                tokio::spawn(async move {
                    let Ok(Some(req)) = read_one_http_request(&mut stream).await else {
                        return;
                    };
                    if req.method == "POST" && req.path == "/lease/heartbeat" {
                        if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&req.body) {
                            hb_vec.lock().unwrap().push(val);
                        }
                        write_http_response(
                            &mut stream,
                            200,
                            "OK",
                            "application/json",
                            br#"{"ok":true}"#,
                        )
                        .await;
                    } else {
                        write_http_response(
                            &mut stream,
                            200,
                            "OK",
                            "application/json",
                            br#"{"status":"kv_slot_dropped","kv_slot":"x","existed":false}"#,
                        )
                        .await;
                    }
                });
            }
        });

        let tmp = tempfile::tempdir().expect("tempdir");
        let trace_path = tmp.path().join("http_trace.jsonl");
        let mut http_client = HttpInklingWorkerClient::new_unhandshaken(
            &format!("http://{addr}/rpc"),
            MountedCartridgeState::UnpatchedBaseTrunk,
            BTreeMap::new(),
            RuntimeProvenance::default(),
        )
        .expect("http client")
        .with_lease_heartbeat_interval(Duration::from_millis(35));
        WorkerTransport::select_kv_slot(&mut http_client, "job0_root");

        std::thread::sleep(Duration::from_millis(120));
        let count_live = {
            let guard = heartbeats.lock().unwrap();
            assert!(
                guard.len() >= 2,
                "expected >= 2 background POST /lease/heartbeat ticks, got {}",
                guard.len()
            );
            assert_eq!(guard.last().unwrap()["active_slots"], serde_json::json!(["job0_root"]));
            guard.len()
        };

        let mut configured = ConfiguredWorkerClient::Http(http_client);
        configured.set_trace_jsonl(&trace_path).expect("set_trace_jsonl");
        configured
            .trace_record(serde_json::json!({"event": "t0"}))
            .expect("trace t0");
        configured.advance_trace_task_id();
        configured
            .trace_record(serde_json::json!({"event": "t1"}))
            .expect("trace t1");
        drop(configured);

        // Once the last handle drops, background heartbeat task exits immediately:
        std::thread::sleep(Duration::from_millis(100));
        let count_after_drop = heartbeats.lock().unwrap().len();
        assert!(
            count_after_drop <= count_live + 1,
            "heartbeat task must stop on handle drop (live={count_live}, after={count_after_drop})"
        );

        let lines: Vec<serde_json::Value> = std::fs::read_to_string(&trace_path)
            .expect("read trace")
            .lines()
            .map(|l| serde_json::from_str(l).expect("json line"))
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["task_id"], 0);
        assert_eq!(lines[1]["task_id"], 1);

        rt.shutdown_background();
    }

    #[test]
    fn episode_exec_cont_partial_eq_distinguishes_post_exec_yield_policy_and_inkling_family_fails_closed() {
        use portia_arch::model_identity::WorkerLaunchOptions;
        use portia_core::relay::{CompletedRelayTurn, TypedTurnAction};
        use portia_core::{Mode, PostExecYieldPolicy, QwenChatMlProtocol, RouteTag};
        use portia_runtime::{
            is_inkling_worker_model, EpisodeConfig, EpisodeExecCont, EpisodeLedger,
        };

        let ledger: EpisodeLedger<QwenChatMlProtocol, ()> =
            EpisodeLedger::new(EpisodeConfig::default());
        let completed = CompletedRelayTurn::<QwenChatMlProtocol> {
            mode: Mode::Probe,
            route: RouteTag::ToDatabase,
            thinking: String::new(),
            plan: "inspect tables.".to_string(),
            payload: "SHOW TABLES;".to_string(),
            action: TypedTurnAction::ProbeSchema {
                sql: "SHOW TABLES;".to_string(),
            },
            full_wire_text: String::new(),
            spans: Vec::new(),
        };

        let force_yield: EpisodeExecCont<QwenChatMlProtocol, (), ()> =
            EpisodeExecCont::with_yield_policy(
                ledger.clone(),
                completed.clone(),
                None,
                PostExecYieldPolicy::ForceYield,
            );
        let force_continue: EpisodeExecCont<QwenChatMlProtocol, (), ()> =
            EpisodeExecCont::with_yield_policy(
                ledger.clone(),
                completed.clone(),
                None,
                PostExecYieldPolicy::ForceContinue,
            );
        let classify_env: EpisodeExecCont<QwenChatMlProtocol, (), ()> =
            EpisodeExecCont::new(ledger, completed, None);

        assert_ne!(force_yield, force_continue);
        assert_ne!(force_yield, classify_env);
        assert_ne!(force_continue, classify_env);
        assert_eq!(force_yield, force_yield.clone());

        let invalid_opts = WorkerLaunchOptions {
            model_family: Some("not-a-valid-repo-family".to_string()),
            allow_cartridge_model_mismatch: false,
            trace_jsonl: None,
        };
        assert!(
            is_inkling_worker_model("thinkingmachines/Inkling-2-Mini", &invalid_opts).is_err(),
            "explicit invalid model_family must fail closed instead of swallowing errors"
        );

        let conflict_opts = WorkerLaunchOptions {
            model_family: Some("inkling".to_string()),
            allow_cartridge_model_mismatch: false,
            trace_jsonl: None,
        };
        assert!(
            is_inkling_worker_model("2b-base", &conflict_opts).is_err(),
            "contradictory model_family (`inkling` vs `2b-base`) must fail closed"
        );
        assert!(
            is_inkling_worker_model("thinkingmachines/Inkling-2-Mini", &conflict_opts)
                .expect("inkling shorthand valid")
        );


    }
}

#[test]
fn qwen_deflated_siblings_preserves_whitener_ref_r2_19_measured_hello_and_post_ack_clone_ownership()
{
    use portia_core::provenance::{
        ComputeDtype, MeasuredWorkerHello, QueryLayout, RmsNormWeightConvention,
    };
    use portia_core::relay::protocol::{
        Bf16LayerForwardInspection, GenerateRawTokensRequest, InspectBf16ForwardRequest,
        LayerHookPoint, QwenDeflatedSiblingsReply, QwenDeflatedSiblingsRequest, QwenDeflationArm,
        QwenInterventionSiteSpec, QwenPairwiseCursorRecord, QwenSiblingLaneOutput,
        QwenSiblingTurnSpec, GenerationStopReason, SiblingPairVerdictKind, TopTokenLogit,
        WhitenerArtifactRef,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let whitener_path = tmp.path().join("qwen_whitener_l18.safetensors");
    let whitener_sha = "ab".repeat(32);
    let dropped_log = tmp.path().join("dropped_slots.log");
    let mock_py = tmp.path().join("mock_qwen_wsm_worker.py");

    let lane_a = QwenSiblingLaneOutput {
        lane_index: 0,
        is_unperturbed_reference: false,
        emitted_token_ids: vec![10, 20, 30],
        text: "alpha".to_string(),
        stop_reason: GenerationStopReason::StopToken { token_id: 151_645 },
        stem_token_count: 2,
        persisted_kv_slot: None,
    };
    let lane_b = QwenSiblingLaneOutput {
        lane_index: 1,
        is_unperturbed_reference: false,
        emitted_token_ids: vec![10, 99, 40],
        text: "beta".to_string(),
        stop_reason: GenerationStopReason::StopToken { token_id: 151_645 },
        stem_token_count: 2,
        persisted_kv_slot: None,
    };
    let pair_div = QwenPairwiseCursorRecord {
        lane_a: 0,
        lane_b: 1,
        k_div: Some(1),
        verdict: SiblingPairVerdictKind::Diverged,
        pre_divergence_cursor: None,
        post_divergence_span: None,
        post_divergence_span_b: None,
    };
    let qwen_reply = QwenDeflatedSiblingsReply {
        qwen_siblings: vec![lane_a, lane_b],
        rank_valid_mask: vec![true, true],
        pairwise_cursors: vec![pair_div],
        basis_rank: 2,
        shared_prefix_seq_len: 3,
        max_pairwise_whitened_abs_cos: 0.02,
        pin_subspace_rank: None,
        pin_token_indices: Vec::new(),
        max_pin_basis_abs_cos: None,
        persisted_kv_slots: Vec::new(),
        basis_safetensors_path: None,
        basis_sha256: None,
        basis_blob_sha256: None,
        sidecar_safetensors_path: None,
        sidecar_sha256: None,
        sidecar_blob_sha256: None,
    };
    let qwen_reply_json = serde_json::to_string(&WorkerResponse::GeneratedDeflatedSiblings {
        reply: portia_core::DeflatedSiblingsWireReply::Qwen(qwen_reply),
    })
    .expect("ser qwen reply");

    let mut inspected_layers = LayerMap::new();
    inspected_layers.insert(
        LayerIndex(18),
        Bf16LayerForwardInspection {
            gate_max: 1.5,
            gate_min: -8.0,
            up_l2: 2.0,
            down_write_l2: 0.25,
            exact_zero_fraction: 0.5,
            signed_neg_zero_fraction: Some(0.25),
            appended_slot_gate_max: None,
            appended_slot_down_write_l2: None,
            layer_inputs_f32: Vec::new(),
        },
    );
    let valid_hello = MeasuredWorkerHello {
        canonical_model_family: "Qwen/Qwen3-0.6B-Base".to_string(),
        config_sha256: "11".repeat(32),
        tokenizer_sha256: "22".repeat(32),
        compute_dtype: ComputeDtype::Bfloat16,
        rmsnorm_convention: RmsNormWeightConvention::DirectWeight,
        rms_norm_eps: 1e-6,
        query_layout: QueryLayout::Plain,
        tie_word_embeddings: true,
        hidden_size: 1024,
        intermediate_size: 3072,
        num_hidden_layers: 28,
        num_attention_heads: 16,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 151_936,
        resident_pin_sha256: None,
        recurrent_shutter_sha256: None,
        mounted_banks_sha256: None,
        eos_token_ids: Vec::new(),
        capabilities: BTreeSet::new(),
    };
    let valid_hello_json = serde_json::to_string(&valid_hello).expect("ser hello");

    std::fs::write(
        &mock_py,
        format!(
            concat!(
                "import json, pathlib, sys\n",
                "QWEN_REPLY = json.loads({qwen_reply_json:?})\n",
                "HELLO = json.loads({valid_hello_json:?})\n",
                "DROP_LOG = pathlib.Path({drop_log:?})\n",
                "EXP_WHITENER = {exp_whitener:?}\n",
                "EXP_SHA = {exp_sha:?}\n",
                "for raw in sys.stdin:\n",
                "    msg = json.loads(raw)\n",
                "    op = msg['op']\n",
                "    if op == 'runtime_metadata':\n",
                "        print(json.dumps({{'status':'runtime_metadata','executable_ready':True,'provenance':{{'requested_model':'Qwen/Qwen3-0.6B-Base','measured_hello':HELLO}}}}), flush=True)\n",
                "    elif op == 'generate_deflated_siblings':\n",
                "        assert 'qwen_turn' in msg, msg\n",
                "        assert msg['whitener_ref']['safetensors_path'] == EXP_WHITENER, msg\n",
                "        assert msg['whitener_ref']['sha256'] == EXP_SHA, msg\n",
                "        print(json.dumps(QWEN_REPLY), flush=True)\n",
                "    elif op == 'generate_raw_tokens':\n",
                "        print(json.dumps({{'status':'raw_tokens_generated','emitted_token_ids':[42,99],'text':'ok','stop_reason':{{'kind':'stop_token','token_id':151645}},'seq_len_after':6}}), flush=True)\n",
                "    elif op == 'inspect_bf16_forward':\n",
                "        print(json.dumps({{'status':'bf16_forward_inspected','layers':{{'18':{{'gate_max':1.5,'gate_min':-8.0,'up_l2':2.0,'down_write_l2':0.25,'exact_zero_fraction':0.5}}}},'next_token_top_logits':[{{'token_id':42,'logit':9.5}}],'full_logits_sha256':'33'*32,'full_logits_linf':9.5,'argmax_token_id':42}}), flush=True)\n",
                "    elif op == 'clone_kv_slot':\n",
                "        dst = msg['dst_kv_slot']\n",
                "        if dst == 'victim_unowned':\n",
                "            print(json.dumps({{'status':'kv_slot_cloned','src_kv_slot':msg['src_kv_slot'],'dst_kv_slot':dst,'existed':False}}), flush=True)\n",
                "        elif dst == 'spoofed_echo':\n",
                "            print(json.dumps({{'status':'kv_slot_cloned','src_kv_slot':msg['src_kv_slot'],'dst_kv_slot':'wrong_slot','existed':True}}), flush=True)\n",
                "        else:\n",
                "            print(json.dumps({{'status':'kv_slot_cloned','src_kv_slot':msg['src_kv_slot'],'dst_kv_slot':dst,'existed':True,'seq_len':5}}), flush=True)\n",
                "    elif op == 'drop_kv_slot':\n",
                "        with DROP_LOG.open('a') as fh:\n",
                "            fh.write(msg['kv_slot'] + '\\n')\n",
                "        print(json.dumps({{'status':'kv_slot_dropped','kv_slot':msg['kv_slot'],'existed':True}}), flush=True)\n",
            ),
            qwen_reply_json = qwen_reply_json,
            valid_hello_json = valid_hello_json,
            drop_log = dropped_log.display().to_string(),
            exp_whitener = whitener_path.display().to_string(),
            exp_sha = whitener_sha,
        ),
    )
    .expect("write mock worker");

    let cmd = format!("python3 -u {:?}", mock_py.display().to_string());
    let mut client = StdioQwenWorkerClient::spawn_shell(&cmd).expect("spawn mock worker");
    client.set_remote_worker(true);

    // 1. R2-19 fail-closed spoofed model check: worker reports Qwen3-0.6B-Base, so requesting Qwen3-4B-Base MUST fail!
    let mismatch_err = client
        .handshake_runtime_metadata("Qwen/Qwen3-4B-Base")
        .expect_err("spoofed measured_hello family must fail closed");
    assert!(
        matches!(
            mismatch_err.downcast_ref::<portia_runtime::WorkerLaunchError>(),
            Some(portia_runtime::WorkerLaunchError::MeasuredHelloMismatch { .. })
        ),
        "expected MeasuredHelloMismatch, got {mismatch_err:?}"
    );

    // Requesting matching Qwen3-0.6B-Base succeeds and records `executable_ready == true`:
    client
        .handshake_runtime_metadata("Qwen/Qwen3-0.6B-Base")
        .expect("matching measured_hello handshake");
    assert!(client.is_executable_ready());

    // 2. Qwen `generate_qwen_deflated_siblings` preserves `whitener_ref` even when `is_remote == true`,
    //    and `generate_raw_tokens` + `inspect_bf16_forward` deserialize status aliases cleanly:
    let qwen_req = QwenDeflatedSiblingsRequest {
        qwen_turn: QwenSiblingTurnSpec {
            prompt_token_ids: vec![1, 2, 3, 4],
            max_new_tokens: 16,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 42,
            stop_token_ids: vec![151_645],
            bank: CartridgeBank::Base,
            kv_slot: None,
            capture_layers: Vec::new(),
            capture_residual: false,
            record_post_eos_final_forward: false,
            sidecar_safetensors_out: None,
            emit_sidecar_blob: false,
            ..Default::default()
        },
        k_siblings: 2,
        include_unperturbed_reference: false,
        arm: QwenDeflationArm::Random,
        gamma: 0.0,
        intervention_site: QwenInterventionSiteSpec {
            layer: 18,
            stem_lo: 0,
            stem_hi: 4,
            hook_point: LayerHookPoint::PreMlpNormalized,
        },
        whitener_ref: Some(WhitenerArtifactRef {
            safetensors_path: Some(whitener_path),
            sha256: whitener_sha,
            blob_sha256: None,
            canonical_model_family: Some("Qwen/Qwen3-0.6B-Base".into()),
            fit_split_id: None,
            rank_cutoff_tau: None,
        }),
        basis_safetensors_out: None,
        emit_basis_blob: false,
    };
    let qwen_out = client
        .generate_qwen_deflated_siblings(qwen_req)
        .expect("qwen deflated siblings");
    assert_eq!(qwen_out.qwen_siblings.len(), 2);

    let raw_out = client
        .generate_raw_tokens(GenerateRawTokensRequest {
            phase: None,
            slot_id: None,
            prompt_token_ids: vec![10, 20],
            prefix_slot_id: None,
            append_token_ids: Vec::new(),
            max_new_tokens: 8,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: Some(1),
            stop_token_ids: vec![151_645],
            bank: CartridgeBank::Base,
            register_mux: None,
            kv_persistence: Default::default(),
            tensor_vm_bundle_dir: None,
        })
        .expect("generate_raw_tokens");
    assert_eq!(raw_out.emitted_token_ids, vec![42, 99]);

    let bf16_out = client
        .inspect_bf16_forward(InspectBf16ForwardRequest {
            token_ids: vec![10, 20],
            inspect_layers: vec![18],
            bank: CartridgeBank::Base,
            restore_layer_inputs: LayerMap::new(),
            restore_sidecar_path: None,
            record_sidecar_out: None,
            return_layer_inputs_inline: false,
            top_k_logits: 4,
        })
        .expect("inspect_bf16_forward");
    assert_eq!(bf16_out.argmax_token_id, 42);
    let _ = TopTokenLogit {
        token_id: 42,
        logit: 9.5,
    };

    // 3. Post-ack `CloneKvSlot` ownership transfer: failed (`existed: false`) or spoofed-echo clones
    //    MUST NOT register `victim_unowned` or `spoofed_echo` in `owned_kv_slots` when dropped!
    let shared = Arc::new(Mutex::new(client));
    let anchor = SharedStdioWorkerHandle::new(Arc::clone(&shared), "anchor_alive");
    {
        let mut h = SharedStdioWorkerHandle::new(Arc::clone(&shared), "ephemeral_h");
        assert!(
            !h.clone_kv_slot("anchor_alive", "victim_unowned")
                .expect("existed==false is Ok(false)")
        );
        assert!(
            h.clone_kv_slot("anchor_alive", "spoofed_echo").is_err(),
            "mismatched echoed dst_kv_slot must fail closed"
        );
        assert!(
            h.clone_kv_slot("anchor_alive", "owned_branch")
                .expect("valid clone succeeds")
        );
    }
    let dropped_text = std::fs::read_to_string(&dropped_log).expect("read drop log");
    let dropped_lines: Vec<&str> = dropped_text.lines().collect();
    assert!(dropped_lines.contains(&"ephemeral_h"));
    assert!(dropped_lines.contains(&"owned_branch"));
    assert!(
        !dropped_lines.contains(&"victim_unowned"),
        "failed clone (existed==false) must never transfer dst_slot ownership: {dropped_lines:?}"
    );
    assert!(
        !dropped_lines.contains(&"spoofed_echo") && !dropped_lines.contains(&"wrong_slot"),
        "spoofed clone echo must never transfer dst_slot ownership: {dropped_lines:?}"
    );
    drop(anchor);
}

#[test]
fn http_batch_partial_outcomes_exact_slot_cancel_404_non_retry_and_anchor_rebase() {
    use portia_core::exo::{ExoAnchorKind, ExoChannel, ExoIsaBranchSpec, KvSlotId};
    use portia_core::relay::protocol::inkling_exo_isa::{
        ExoIsaTurnOutput, ExoIsaTurnRequestSpec, ExoWireAttnSpanRow, ExoWireExpertFireRow,
    };
    use portia_core::relay::GrammarCartridgeSpec;
    use portia_runtime::stdio_client::SpanBatchMemberOutcome;
    use portia_runtime::HttpInklingWorkerClient;
    use sha2::{Digest, Sha256};
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader as TokioBufReader};
    use tokio::net::TcpListener as TokioTcpListener;

    fn build_two_row_states_slab() -> Vec<u8> {
        let k_rows = 2usize;
        let n_sites = 2usize;
        let d_model = 4usize;
        let elems = k_rows * n_sites * d_model;
        let z_bytes: Vec<u8> = (0..elems).flat_map(|i| (i as u16).to_le_bytes()).collect();
        let h_bytes: Vec<u8> = (0..elems)
            .flat_map(|i| ((i + 100) as u16).to_le_bytes())
            .collect();
        let sv_bytes: Vec<u8> = [5i16, 41i16]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        let z_end = z_bytes.len();
        let h_end = z_end + h_bytes.len();
        let sv_end = h_end + sv_bytes.len();
        let hdr = serde_json::json!({
            "mlp_in": {"dtype": "BF16", "shape": [k_rows, n_sites, d_model], "data_offsets": [0, z_end]},
            "resid_post": {"dtype": "BF16", "shape": [k_rows, n_sites, d_model], "data_offsets": [z_end, h_end]},
            "site_visits": {"dtype": "I16", "shape": [n_sites], "data_offsets": [h_end, sv_end]},
        })
        .to_string();
        let pad = (8 - (hdr.len() % 8)) % 8;
        let mut out = Vec::with_capacity(8 + hdr.len() + pad + sv_end);
        out.extend_from_slice(&((hdr.len() + pad) as u64).to_le_bytes());
        out.extend_from_slice(hdr.as_bytes());
        out.extend(std::iter::repeat_n(b' ', pad));
        out.extend_from_slice(&z_bytes);
        out.extend_from_slice(&h_bytes);
        out.extend_from_slice(&sv_bytes);
        out
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let slab = build_two_row_states_slab();
    let slab_sha = hex::encode(Sha256::digest(&slab));

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("tokio rt");
    let listener = rt
        .block_on(TokioTcpListener::bind("127.0.0.1:0"))
        .expect("bind");
    let addr = listener.local_addr().expect("addr");

    let cancel_slots_seen: Arc<Mutex<Vec<Vec<String>>>> = Arc::new(Mutex::new(Vec::new()));
    let prefix_cancels_seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let v1_rpc_hits = Arc::new(AtomicUsize::new(0));

    let cancel_slots_srv = Arc::clone(&cancel_slots_seen);
    let prefix_cancels_srv = Arc::clone(&prefix_cancels_seen);
    let v1_hits_srv = Arc::clone(&v1_rpc_hits);
    let slab_srv = slab.clone();
    let slab_sha_srv = slab_sha.clone();

    rt.spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let cs = Arc::clone(&cancel_slots_srv);
            let pc = Arc::clone(&prefix_cancels_srv);
            let v1h = Arc::clone(&v1_hits_srv);
            let slab_bytes = slab_srv.clone();
            let s_sha = slab_sha_srv.clone();

            tokio::spawn(async move {
                let mut reader = TokioBufReader::new(&mut stream);
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).await.unwrap_or(0) == 0 {
                    return;
                }
                let path = req_line
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("")
                    .to_string();
                let mut cl = 0usize;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).await.unwrap_or(0) == 0
                        || line == "\r\n"
                        || line == "\n"
                    {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            cl = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                let mut body = vec![0u8; cl];
                if cl > 0 {
                    let _ = reader.read_exact(&mut body).await;
                }

                let respond = |code: u16, reason: &str, payload: Vec<u8>| {
                    let hdr = format!(
                        "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        payload.len()
                    );
                    let mut out = hdr.into_bytes();
                    out.extend_from_slice(&payload);
                    out
                };

                if path == format!("/blobs/{s_sha}") {
                    let out = respond(200, "OK", slab_bytes);
                    let _ = stream.write_all(&out).await;
                    return;
                }
                if path == "/cancel-slots" {
                    let val: serde_json::Value = serde_json::from_slice(&body).expect("json");
                    let slots: Vec<String> = val["slot_ids"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_str().unwrap().to_string())
                        .collect();
                    cs.lock().unwrap().push(slots);
                    let out = respond(200, "OK", br#"{"status":"ok"}"#.to_vec());
                    let _ = stream.write_all(&out).await;
                    return;
                }
                if let Some(pfx) = path.strip_prefix("/cancel/") {
                    pc.lock().unwrap().push(pfx.to_string());
                    let out = respond(200, "OK", br#"{"status":"ok"}"#.to_vec());
                    let _ = stream.write_all(&out).await;
                    return;
                }
                if path == "/v1/rpc" {
                    v1h.fetch_add(1, Ordering::SeqCst);
                    let out = respond(
                        200,
                        "OK",
                        br#"{"status":"error","message":"unexpected fallback hit"}"#.to_vec(),
                    );
                    let _ = stream.write_all(&out).await;
                    return;
                }

                let val: serde_json::Value = serde_json::from_slice(&body).expect("rpc json");
                if val["op"].as_str().unwrap_or("") == "generate_span_batch" {
                    let specs = val["specs"].as_array().unwrap();
                    if specs
                        .iter()
                        .any(|s| s["kv_slot"].as_str() == Some("hang_slot_a"))
                    {
                        tokio::time::sleep(Duration::from_millis(500)).await;
                        return;
                    }
                    if specs
                        .iter()
                        .any(|s| s["kv_slot"].as_str() == Some("missing_blob_404"))
                    {
                        let out = respond(
                            404,
                            "Not Found",
                            br#"{"status":"error","message":"Blob not found for missing_blob_404"}"#.to_vec(),
                        );
                        let _ = stream.write_all(&out).await;
                        return;
                    }
                    let mut anchor_ids_by_kind = BTreeMap::new();
                    anchor_ids_by_kind.insert(ExoAnchorKind::TurnOpenThink, 500);
                    anchor_ids_by_kind.insert(ExoAnchorKind::CotEndHandoff, 501);
                    let committed_out = ExoIsaTurnOutput {
                        channel: ExoChannel::Read,
                        raw_payload: r#"{"path":"a.py"}"#.to_string(),
                        seq_len_after: 18,
                        visit41_anchor_id: Some(500),
                        visit41_valid: Some(true),
                        captured_anchor_kinds: vec![
                            ExoAnchorKind::TurnOpenThink,
                            ExoAnchorKind::CotEndHandoff,
                        ],
                        anchor_ids_by_kind,
                        top8_expert_fires: vec![ExoWireExpertFireRow {
                            anchor_id: 501,
                            anchor_kind: ExoAnchorKind::CotEndHandoff,
                            visit_idx: 41,
                            layer: 17,
                            top8_ids: [0, 1, 2, 3, 4, 5, 6, 7],
                            top8_weights: [0.5, 0.2, 0.1, 0.05, 0.05, 0.04, 0.03, 0.03],
                        }],
                        attn_spans: vec![ExoWireAttnSpanRow {
                            anchor_id: 501,
                            anchor_kind: ExoAnchorKind::CotEndHandoff,
                            visit_idx: 47,
                            head_id: 3,
                            span_kind: "goal_clause_0".to_string(),
                            attn_mass: 0.75,
                        }],
                        states_blob_sha256: Some(s_sha.clone()),
                        ..ExoIsaTurnOutput::default()
                    };
                    let resp = WorkerResponse::GeneratedSpanBatchPartial {
                        outcomes: vec![
                            SpanBatchMemberOutcome::Committed {
                                slot_id: "ep1_child_0".to_string(),
                                output: Box::new(committed_out),
                            },
                            SpanBatchMemberOutcome::Failed {
                                slot_id: "ep1_child_1".to_string(),
                                error: "simulated grammar failure on child_1".to_string(),
                            },
                        ],
                    };
                    let out = respond(200, "OK", serde_json::to_vec(&resp).unwrap());
                    let _ = stream.write_all(&out).await;
                }
            });
        }
    });

    let mut client = HttpInklingWorkerClient::new_unhandshaken(
        &format!("http://{addr}"),
        MountedCartridgeState::UnpatchedBaseTrunk,
        BTreeMap::new(),
        portia_runtime::RuntimeProvenance::default(),
    )
    .expect("http client");

    let mk_spec = |slot: &str, states_out: Option<std::path::PathBuf>| ExoIsaTurnRequestSpec {
        kv_slot: Some(KvSlotId::new(slot)),
        branches: vec![ExoIsaBranchSpec {
            channel: ExoChannel::Read,
            plan_gear_shift: None,
            payload_bank: CartridgeBank::Base,
            payload_grammar: GrammarCartridgeSpec::Unconstrained,
            max_payload_tokens: 16,
            prefill_hud_text: None,
        }],
        capture_anchor_kinds: vec![
            ExoAnchorKind::TurnOpenThink,
            ExoAnchorKind::CotMidRealization,
            ExoAnchorKind::CotEndHandoff,
        ],
        states_safetensors_out: states_out,
        ..ExoIsaTurnRequestSpec::default()
    };

    // 1. Pre-populate 2 rows (`0..2`) in `states.safetensors`, then run partial batch where lane 0
    //    commits 2 captured anchors (`500, 501 -> rebased to 2, 3`) and lane 1 fails:
    let states_path = tmp.path().join("states.safetensors");
    std::fs::write(&states_path, &slab).expect("seed 2 rows");
    let settled = client
        .generate_span_batch_settled(
            vec![
                mk_spec("ep1_child_0", Some(states_path.clone())),
                mk_spec("ep1_child_1", None),
            ],
            &CaptureRequest::none(),
        )
        .expect("settled partial batch");
    assert_eq!(settled.len(), 2);
    match &settled[0] {
        SpanBatchMemberOutcome::Committed { slot_id, output } => {
            assert_eq!(slot_id, "ep1_child_0");
            assert_eq!(output.visit41_anchor_id, Some(2));
            assert_eq!(
                output.anchor_ids_by_kind.get(&ExoAnchorKind::TurnOpenThink),
                Some(&2)
            );
            assert_eq!(
                output.anchor_ids_by_kind.get(&ExoAnchorKind::CotEndHandoff),
                Some(&3)
            );
            assert_eq!(output.top8_expert_fires[0].anchor_id, 3);
            assert_eq!(output.attn_spans[0].anchor_id, 3);
        }
        other => panic!("expected Committed on lane 0, got {other:?}"),
    }
    match &settled[1] {
        SpanBatchMemberOutcome::Failed { slot_id, error } => {
            assert_eq!(slot_id, "ep1_child_1");
            assert!(error.contains("child_1"), "got {error}");
        }
        other => panic!("expected Failed on lane 1, got {other:?}"),
    }

    // 2. Daemon JSON 404 (`BlobNotFoundError`) MUST NOT trigger duplicate dispatch to `/v1/rpc`:
    let err_404 = client
        .generate_span_batch_settled(
            vec![mk_spec("missing_blob_404", None)],
            &CaptureRequest::none(),
        )
        .expect_err("404 blob error must fail");
    assert!(err_404.to_string().contains("Blob not found"));
    assert_eq!(
        v1_rpc_hits.load(Ordering::SeqCst),
        0,
        "daemon JSON 404 error must NOT retry fallback /v1/rpc"
    );

    // 3. Batch RPC timeout MUST fire `POST /cancel-slots` with exact member `slot_ids` (`0` prefix synthesis!):
    client.set_rpc_timeout(Duration::from_millis(80));
    let _ = client.generate_span_batch_settled(
        vec![
            mk_spec("hang_slot_a", None),
            mk_spec("hang_slot_b", None),
        ],
        &CaptureRequest::none(),
    );
    assert!(
        prefix_cancels_seen.lock().unwrap().is_empty(),
        "request timeout must NOT fire prefix /cancel/*: {:?}",
        prefix_cancels_seen.lock().unwrap()
    );
    let exact_batches = cancel_slots_seen.lock().unwrap().clone();
    assert!(
        exact_batches
            .iter()
            .any(|b| b == &vec!["hang_slot_a".to_string(), "hang_slot_b".to_string()]),
        "expected exact /cancel-slots [hang_slot_a, hang_slot_b], got {exact_batches:?}"
    );
}

#[test]
fn stdio_stray_stdout_line_poisons_worker_and_heavy_invalid_utf8_stderr_never_deadlocks() {
    let desync_py = concat!(
        "import json, sys\n",
        "n = 0\n",
        "for line in sys.stdin:\n",
        "    if not line.strip(): continue\n",
        "    n += 1\n",
        "    if n == 1:\n",
        "        sys.stdout.write('stray debug print before json\\n')\n",
        "        sys.stdout.write(json.dumps({'status':'prefilled','token_ids':[10]}) + '\\n')\n",
        "    else:\n",
        "        sys.stdout.write(json.dumps({'status':'prefilled','token_ids':[20]}) + '\\n')\n",
        "    sys.stdout.flush()\n",
    );
    let mut desync_worker = StdioQwenWorkerClient::spawn_argv(
        "python3",
        &["-u".into(), "-c".into(), desync_py.into()],
        MountedCartridgeState::ShellWorkerAllBanks,
        std::collections::BTreeMap::new(),
        portia_runtime::RuntimeProvenance::default(),
    )
    .expect("spawn desync worker");
    let first_err = desync_worker
        .prefill(
            CartridgeBank::Base,
            PenOwner::HarnessPen,
            NormalizedWireChunk::from_user_prompt_envelope("turn-1"),
            KvPrefillDisposition::ResetSessionKv,
            &CaptureRequest::none(),
        )
        .expect_err("non-JSON stdout line must error");
    assert!(
        matches!(
            first_err,
            portia_runtime::RuntimeError::WorkerFatal(
                portia_runtime::WorkerFatalError::InvalidWireJson { .. }
            )
        ),
        "expected InvalidWireJson, got {first_err:?}"
    );
    assert!(!desync_worker.is_healthy());
    let second_err = desync_worker
        .prefill(
            CartridgeBank::Base,
            PenOwner::HarnessPen,
            NormalizedWireChunk::from_user_prompt_envelope("turn-2"),
            KvPrefillDisposition::ResetSessionKv,
            &CaptureRequest::none(),
        )
        .expect_err("poisoned worker must refuse subsequent RPCs instead of shifting replies");
    assert!(
        matches!(
            second_err,
            portia_runtime::RuntimeError::WorkerFatal(
                portia_runtime::WorkerFatalError::WorkerPoisoned { .. }
            )
        ),
        "expected WorkerPoisoned, got {second_err:?}"
    );

    let stderr_py = concat!(
        "import json, sys\n",
        "for k in range(800):\n",
        "    sys.stderr.buffer.write(b'\\x80\\xfftqdm ' + str(k).encode() + b'\\r')\n",
        "sys.stderr.buffer.write(b'B' * 196608 + b'\\xff\\nfinal-stderr-sentinel\\n')\n",
        "sys.stderr.buffer.flush()\n",
        "for line in sys.stdin:\n",
        "    if not line.strip(): continue\n",
        "    sys.stdout.write(json.dumps({'status':'prefilled','token_ids':[99]}) + '\\n')\n",
        "    sys.stdout.flush()\n",
    );
    let mut noisy_worker = StdioQwenWorkerClient::spawn_argv(
        "python3",
        &["-u".into(), "-c".into(), stderr_py.into()],
        MountedCartridgeState::ShellWorkerAllBanks,
        std::collections::BTreeMap::new(),
        portia_runtime::RuntimeProvenance::default(),
    )
    .expect("spawn noisy stderr worker");
    noisy_worker.set_rpc_timeout(std::time::Duration::from_secs(5));
    let out = noisy_worker
        .prefill(
            CartridgeBank::Base,
            PenOwner::HarnessPen,
            NormalizedWireChunk::from_user_prompt_envelope("after-stderr-flood"),
            KvPrefillDisposition::ResetSessionKv,
            &CaptureRequest::none(),
        )
        .expect("stderr invalid UTF-8 + \\r flood must never block worker pipe");
    assert_eq!(out.token_ids, vec![99]);
}

#[cfg(target_os = "linux")]
#[test]
fn linux_stdio_worker_survives_spawning_thread_exit_and_installs_sigkill_pdeathsig() {
    let probe_py = concat!(
        "import ctypes, json, sys\n",
        "libc = ctypes.CDLL(None)\n",
        "sig = ctypes.c_int(-1)\n",
        "rc = libc.prctl(2, ctypes.byref(sig), 0, 0, 0)\n",
        "pdeath = sig.value if rc == 0 else -1\n",
        "for line in sys.stdin:\n",
        "    if not line.strip(): continue\n",
        "    sys.stdout.write(json.dumps({'status':'prefilled','token_ids':[pdeath]}) + '\\n')\n",
        "    sys.stdout.flush()\n",
    );
    // Spawn on a short-lived OS thread and join immediately: if `PR_SET_PDEATHSIG` were bound
    // to the caller thread (`tokio::task::spawn_blocking`), exiting this thread would SIGKILL the child!
    let mut worker = std::thread::spawn(move || {
        StdioQwenWorkerClient::spawn_argv(
            "python3",
            &["-u".into(), "-c".into(), probe_py.into()],
            MountedCartridgeState::ShellWorkerAllBanks,
            std::collections::BTreeMap::new(),
            portia_runtime::RuntimeProvenance::default(),
        )
        .expect("spawn stdio worker from transient thread")
    })
    .join()
    .expect("join transient spawner thread");

    std::thread::sleep(std::time::Duration::from_millis(50));
    assert!(
        worker.is_healthy(),
        "stdio child must remain alive after caller thread exits"
    );
    let out = worker
        .prefill(
            CartridgeBank::Base,
            PenOwner::HarnessPen,
            NormalizedWireChunk::from_user_prompt_envelope("probe-pdeathsig"),
            KvPrefillDisposition::ResetSessionKv,
            &CaptureRequest::none(),
        )
        .expect("query PR_GET_PDEATHSIG from live stdio child");
    assert_eq!(
        out.token_ids,
        vec![nix::libc::SIGKILL as u32],
        "expected Linux kernel PR_GET_PDEATHSIG == SIGKILL (9), got {:?}",
        out.token_ids
    );
}
