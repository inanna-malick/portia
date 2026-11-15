//! Protocol wire serialization, token-budget/cancellation termination, warm-session KV
//! preservation (`ResetTaskState`), JSONL trace logging, and `Drop` subprocess reaping tests.

mod common;

use common::{MockDomainEnv, RecordedOp, ScriptedWorker};
use portia_compiler::wire_layer::LayerMap;
use portia_core::relay::{BankResolutionPolicy, RelayPhase};
use portia_core::{CartridgeBank, LayerIndex, LotlNormalizedWireChunk, Mode, PenOwner};
use portia_runtime::{
    drive_episode_with_worker, CapturedLayerState, CartridgeSelection, EpisodeConfig,
    EpisodeMachine, EpisodeYield, MountedCartridgeState, RunCompletionState, SessionOutcomeStatus,
    SessionResetPolicy, SessionRunError, StdioQwenWorkerClient, WorkerRequest, WorkerResponse,
};
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::atomic::AtomicBool;

#[test]
fn worker_request_and_response_serde_roundtrip_multi_layer_capture_and_aliases() {
    let prefill_req = WorkerRequest::Prefill {
        bank: CartridgeBank::OrientTrunk,
        pen: PenOwner::HarnessPen,
        text: LotlNormalizedWireChunk::normalize("<|im_start|>assistant\n<think>\n[MODE:", None),
        reset_kv: true,
        capture_layers: vec![10, 22],
        capture_residual: true,
    };
    let json = serde_json::to_value(&prefill_req).expect("serialize prefill");
    assert_eq!(json["op"], "prefill");
    assert_eq!(json["reset_kv"], true);
    assert_eq!(json["capture_layers"], serde_json::json!([10, 22]));
    assert_eq!(json["capture_residual"], true);
    let decoded: WorkerRequest = serde_json::from_value(json).expect("deserialize prefill");
    assert_eq!(decoded, prefill_req);

    // When `capture_layers` is empty and `capture_residual` is false, wire JSON stays minimal:
    let minimal_consume = WorkerRequest::ConsumeToken {
        bank: CartridgeBank::Base,
        pen: PenOwner::PayloadPen,
        token_id: 198,
        capture_layers: Vec::new(),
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
    let resp = WorkerResponse::Prefilled {
        token_ids: vec![58, 22098, 25],
        captured_layers: layers,
        captured_pre_mlp: None,
        top_token_ids: vec![18104, 5140],
    };
    let resp_json = serde_json::to_value(&resp).expect("ser resp");
    assert_eq!(resp_json["captured_layers"]["22"]["pre_mlp"], serde_json::json!([1.5, -2.0]));
    let resp_back: WorkerResponse = serde_json::from_value(resp_json).expect("de resp");
    assert_eq!(resp_back, resp);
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
        require_steward_ask: false,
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
        r#"{"summary":"warm task ok"}"#,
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
        require_steward_ask: false,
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
