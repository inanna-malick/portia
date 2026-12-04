use portia_core::provenance::{
    ComputeDtype, MeasuredWorkerHello, QueryLayout, RmsNormWeightConvention,
};
use portia_core::relay::{RelayPhase, protocol::GenerateRawTokensRequest};
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, KvPrefillDisposition, LayerIndex, Mode,
    NormalizedWireChunk, PenOwner,
};
use portia_runtime::{
    CaptureRequest, FrontierBatchWidths, FrontierStdioWorker, MountedCartridgeState, RuntimeError,
    SharedStdioWorkerHandle, StdioQwenWorkerClient, WorkerFatalError, WorkerTransport,
};
use serde_json::Value;
use std::sync::{Arc, Mutex};
use std::time::Duration;

const WORKER: &str = r#"
import json, sys
hello, fault, log = json.loads(sys.argv[1]), sys.argv[2], sys.argv[3]
def run(req):
    op = req["op"]
    if op == "prefill":
        if req["text"] == "poison":
            return dict(status="error", error_kind="slot_poisoned", message="one lane failed")
        tids = [t for batch in req.get("token_batches", [[41]]) for t in batch]
        return dict(status="prefilled", token_ids=tids, captured_layers={
            str(layer): {"pre_mlp": [0.5]} for layer in req.get("capture_layers", [])
        })
    if op == "generate_raw_tokens":
        assert req["prefix_slot_id"] == req["kv_slot"], req
        assert req["seed"] == 37 and req["bank"] == "ThinkingStance", req
        return dict(status="generated_raw_tokens", emitted_token_ids=[42], text="think",
                    stop_reason=dict(kind="length_cap_censored"), seq_len_after=2)
    if op == "sample_token":
        assert req["phase"] == "PayloadBody" and req["grammar_spec"]["kind"] == "lark_grammar", req
        return dict(status="sampled_token", token_id=43, token_piece="x")
    if op == "consume_token":
        return dict(status="consumed_token", token_ids=[req["token_id"]])
    raise AssertionError(req)

for line in sys.stdin:
    req = json.loads(line)
    with open(log, "a") as out:
        out.write(json.dumps(req) + "\n")
    op = req["op"]
    if op == "runtime_metadata":
        reply = dict(status="runtime_metadata", executable_ready=True,
                     frontier_max_batch_size=16, provenance=dict(measured_hello=hello))
    elif op == "frontier_slot_batch":
        assert "kv_slot" not in req, req
        lanes = req["requests"]
        widths = dict(prefill=sum(r["op"]=="prefill" for r in lanes),
                      raw=sum(r["op"]=="generate_raw_tokens" for r in lanes),
                      constrained=sum(r["op"] in ("sample_token", "consume_token") for r in lanes))
        outcomes = [dict(kv_slot=r["kv_slot"], response=run(r)) for r in lanes]
        reply = dict(status="frontier_slot_batch", outcomes=outcomes,
                     actual_max_batch_size=max(widths.values()), actual_max_batch_size_by_operation=widths)
        if fault == "rollback":
            outcomes[-1]["response"] = dict(status="error", error_kind="worker_poisoned",
                                            message="mux rollback failed")
        elif fault == "stale_envelope":
            reply = dict(status="error", error_kind="stale_mount_epoch", message="mount changed")
        elif fault == "stale_lanes":
            for row in outcomes:
                row["response"] = dict(status="error", error_kind="stale_mount_epoch", message="mount changed")
        elif fault == "wrong_slot":
            outcomes[-1]["kv_slot"] = "wrong_slot"
        elif fault == "unknown":
            reply = dict(status="unknown_op", op="frontier_slot_batch")
    elif op in ("begin_task", "reset_session"):
        reply = dict(status="prefilled", token_ids=[])
    elif op == "drop_kv_slot":
        reply = dict(status="kv_slot_dropped", kv_slot=req["kv_slot"], existed=True)
    else:
        reply = run(req)
    print(json.dumps(reply), flush=True)
"#;

type Worker = Arc<Mutex<StdioQwenWorkerClient>>;

fn fixture(fault: &str, capable: bool) -> (tempfile::TempDir, Worker) {
    let dir = tempfile::tempdir().unwrap();
    let script = dir.path().join("frontier_mock.py");
    std::fs::write(&script, WORKER).unwrap();
    let model = "Qwen/Qwen3-0.6B-Base";
    let hello = MeasuredWorkerHello {
        canonical_model_family: model.into(),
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
        capabilities: capable
            .then(|| "frontier_slot_batch".into())
            .into_iter()
            .collect(),
    };
    let mut client = StdioQwenWorkerClient::spawn_argv(
        "python3",
        &[
            script.display().to_string(),
            serde_json::to_string(&hello).unwrap(),
            fault.to_string(),
            dir.path().join("wire.jsonl").display().to_string(),
        ],
        MountedCartridgeState::ShellWorkerAllBanks,
        Default::default(),
        Default::default(),
    )
    .unwrap();
    client.set_rpc_timeout(Duration::from_secs(5));
    client.handshake_runtime_metadata(model).unwrap();
    (dir, Arc::new(Mutex::new(client)))
}

fn prefill(
    worker: &mut SharedStdioWorkerHandle,
    text: &str,
) -> portia_runtime::Result<portia_runtime::PrefillOutcome> {
    worker.prefill(
        CartridgeBank::Base,
        PenOwner::HarnessPen,
        NormalizedWireChunk::from_user_prompt_envelope(text),
        KvPrefillDisposition::AppendIntraTurnKv,
        &CaptureRequest::pre_mlp(vec![0]),
    )
}

fn raw(
    worker: &mut SharedStdioWorkerHandle,
) -> portia_runtime::Result<portia_runtime::GeneratedRawTokensOutcome> {
    worker.generate_raw_tokens(GenerateRawTokensRequest {
        phase: Some(RelayPhase::ThinkingBody),
        prefix_slot_id: Some("cal_aux".into()),
        seed: Some(37),
        bank: CartridgeBank::ThinkingStance,
        ..Default::default()
    })
}

fn payload(worker: &mut SharedStdioWorkerHandle) {
    let bank = CartridgeBank::ModePayload(Mode::Read);
    let sampled = worker
        .sample_token(
            bank,
            PenOwner::PayloadPen,
            RelayPhase::PayloadBody,
            Some(vec![43]),
            Some(GrammarCartridgeSpec::lark("start: \"x\"")),
            None,
        )
        .unwrap();
    assert_eq!(sampled.token_ids, [43]);
    let consumed = worker
        .consume_token(
            bank,
            PenOwner::PayloadPen,
            sampled.token_id,
            &CaptureRequest::none(),
        )
        .unwrap();
    assert_eq!(consumed.token_ids, [43]);
}

fn wire(dir: &tempfile::TempDir) -> Vec<Value> {
    std::fs::read_to_string(dir.path().join("wire.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[test]
fn frontier_capability_controls_effective_width_and_scalar_lane() {
    let (_dir, old) = fixture("", false);
    assert!(FrontierStdioWorker::new(old, 4, None).unwrap().is_none());
    let (dir, capable) = fixture("", true);
    assert_eq!(capable.lock().unwrap().frontier_max_batch_size(), Some(16));
    let frontier = FrontierStdioWorker::new(Arc::clone(&capable), 32, None)
        .unwrap()
        .unwrap();
    assert_eq!(frontier.effective_max_batch_size(), 16);
    assert!(FrontierStdioWorker::new(Arc::clone(&capable), 1, Some(0)).is_err());
    assert!(frontier.qwen_cohort(&[0, 0]).is_err());
    let mut scalar = SharedStdioWorkerHandle::qwen_job(capable, 0);
    assert_eq!(scalar.frontier_max_batch_size(), None);
    assert_eq!(prefill(&mut scalar, "ok").unwrap().token_ids, [41]);
    assert_eq!(wire(&dir)[1]["op"], "prefill");
    assert_eq!(frontier.actual_max_batch_size(), 0);
}

#[test]
fn frontier_cohort_orders_lanes_and_settles_a_slot_fault_without_losing_peers() {
    let (dir, capable) = fixture("", true);
    let frontier = FrontierStdioWorker::new(capable, 4, Some(2))
        .unwrap()
        .unwrap();
    let mut jobs = frontier.qwen_cohort(&[11, 2]).unwrap().into_iter();
    let mut a = jobs.next().unwrap();
    let mut b = jobs.next().unwrap();
    assert_eq!(a.frontier_max_batch_size(), Some(2));
    std::thread::scope(|scope| {
        scope.spawn(move || {
            a.select_kv_slot("cal_aux");
            let out = prefill(&mut a, "ok").unwrap();
            assert_eq!(out.captured_layers[&LayerIndex(0)].pre_mlp, [0.5]);
            assert_eq!(raw(&mut a).unwrap().emitted_token_ids, [42]);
            payload(&mut a);
            // B drops here after its last request. A must not wait for a
            // now-absent participant when acknowledging this extra replay.
            a.prefill_token_batches(
                CartridgeBank::Base,
                PenOwner::HarnessPen,
                &[vec![1, 2], vec![3]],
                KvPrefillDisposition::AppendIntraTurnKv,
            )
            .unwrap();
        });
        scope.spawn(move || {
            std::thread::sleep(Duration::from_millis(10));
            b.select_kv_slot("cal_aux");
            assert!(matches!(
                prefill(&mut b, "poison"),
                Err(RuntimeError::SlotPoisoned { .. })
            ));
            b.reset_session().unwrap();
            assert_eq!(raw(&mut b).unwrap().emitted_token_ids, [42]);
            payload(&mut b);
        });
    });
    assert_eq!(
        frontier.actual_max_batch_size_by_operation(),
        FrontierBatchWidths {
            prefill: 2,
            raw: 2,
            constrained: 2
        }
    );
    let requests = wire(&dir);
    let batches: Vec<_> = requests
        .iter()
        .filter(|request| request["op"] == "frontier_slot_batch")
        .collect();
    assert_eq!(batches.len(), 5);
    for (batch, op) in batches.iter().zip([
        "prefill",
        "generate_raw_tokens",
        "sample_token",
        "consume_token",
    ]) {
        let lanes = batch["requests"].as_array().unwrap();
        assert_eq!(lanes.len(), 2);
        assert_eq!(lanes[0]["kv_slot"], "nursery.2.cal_aux");
        assert_eq!(lanes[1]["kv_slot"], "nursery.11.cal_aux");
        assert!(lanes.iter().all(|lane| lane["op"] == op));
    }
    assert_eq!(
        batches[4]["requests"][0]["token_batches"],
        serde_json::json!([[1, 2], [3]])
    );
}

#[test]
fn frontier_live_job_can_flush_while_a_registered_peer_is_still_off_worker() {
    let (dir, capable) = fixture("", true);
    let frontier = FrontierStdioWorker::new(capable, 2, None).unwrap().unwrap();
    let mut ready = frontier.qwen_job(0);
    let idle = frontier.qwen_job(1);
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            tx.send(prefill(&mut ready, "ok").map(|out| out.token_ids))
                .unwrap();
        });
        let first = rx.recv_timeout(Duration::from_secs(5));
        // Drop even on timeout so a broken gather loop cannot deadlock the test.
        drop(idle);
        assert_eq!(first.unwrap().unwrap(), [41]);
    });
    let requests = wire(&dir);
    let batch = requests
        .iter()
        .find(|req| req["op"] == "frontier_slot_batch")
        .unwrap();
    assert_eq!(batch["requests"].as_array().unwrap().len(), 1);
    assert_eq!(batch["requests"][0]["kv_slot"], "nursery.0.default");
}

#[test]
fn frontier_bad_batch_acknowledgement_retires_every_lane_without_a_scalar_retry() {
    for fault in ["rollback", "wrong_slot", "unknown"] {
        let (dir, capable) = fixture(fault, true);
        let frontier = FrontierStdioWorker::new(Arc::clone(&capable), 2, None)
            .unwrap()
            .unwrap();
        let jobs = frontier.qwen_cohort(&[0, 1]).unwrap();
        std::thread::scope(|scope| {
            for mut job in jobs {
                scope.spawn(move || {
                    job.select_kv_slot("cal_aux");
                    assert!(matches!(
                        raw(&mut job),
                        Err(RuntimeError::WorkerFatal(
                            WorkerFatalError::WorkerPoisoned { .. }
                        ))
                    ));
                });
            }
        });
        let mut peer = frontier.qwen_job(9);
        assert!(!peer.is_worker_healthy());
        assert!(matches!(
            peer.reset_session(),
            Err(RuntimeError::WorkerFatal(
                WorkerFatalError::WorkerPoisoned { .. }
            ))
        ));
        let requests = wire(&dir);
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[1]["op"], "frontier_slot_batch");
    }
}

#[test]
fn frontier_stale_mount_rejects_each_lane_and_preserves_worker_health() {
    for fault in ["stale_envelope", "stale_lanes"] {
        let (dir, physical) = fixture(fault, true);
        let frontier = FrontierStdioWorker::new(physical, 2, None).unwrap().unwrap();
        let jobs = frontier.qwen_cohort(&[0, 1]).unwrap();
        std::thread::scope(|scope| {
            for mut job in jobs {
                scope.spawn(move || {
                    assert!(matches!(prefill(&mut job, "ok"),
                        Err(RuntimeError::StaleMountEpoch { message }) if message == "mount changed"));
                    assert!(job.is_worker_healthy());
                });
            }
        });
        let requests = wire(&dir);
        assert_eq!(requests.iter().filter(|req| req["op"] == "frontier_slot_batch").count(), 1);
        assert!(requests.iter().all(|req| req["op"] != "prefill"));
    }
}
