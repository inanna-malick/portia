use super::*;
use crate::stdio_client::{hash_local_file_sha256, MountedCartridgeState, RuntimeProvenance, TEST_ENV_LOCK};
use portia_core::exo::KvSlotId;
use portia_core::relay::protocol::{
    CausalSwapArmWireResult, DeflatedSiblingsWireReply, DirectionalDonorSwapWireSummary,
    GenerationStopReason,
    LayerHookPoint, QwenDeflatedSiblingsReply, QwenDeflationArm, QwenInterventionSiteSpec,
    QwenPinSubspaceSpec, QwenSiblingLaneOutput, QwenSiblingTurnSpec,
    VerifyCausalForkSwapReply, VerifyCausalForkSwapRequest, WhitenerArtifactRef,
};
use portia_core::CartridgeBank;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;

#[test]
fn http_qwen_deflated_loopback_remote_tunnel_stages_blobs_protects_prefix_slot_and_swaps() {
    let _env_guard = TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = tempfile::tempdir().expect("tempdir");
    let whitener_path = tmp.path().join("whitener.safetensors");
    let whitener_bytes = b"synthetic-whitener-blob".to_vec();
    std::fs::write(&whitener_path, &whitener_bytes).expect("write whitener");
    let (whitener_sha, _) = hash_local_file_sha256(&whitener_path).expect("hash whitener");

    let sidecar_bytes = b"synthetic-sidecar-safetensors".to_vec();
    let sidecar_tmp = tmp.path().join("server_sidecar.bin");
    std::fs::write(&sidecar_tmp, &sidecar_bytes).expect("write sidecar");
    let (sidecar_sha, _) = hash_local_file_sha256(&sidecar_tmp).expect("hash sidecar");

    let basis_bytes = b"synthetic-basis-safetensors".to_vec();
    let basis_tmp = tmp.path().join("server_basis.bin");
    std::fs::write(&basis_tmp, &basis_bytes).expect("write basis");
    let (basis_sha, _) = hash_local_file_sha256(&basis_tmp).expect("hash basis");

    let put_blobs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let cancel_batches: Arc<Mutex<Vec<Vec<String>>>> = Arc::new(Mutex::new(Vec::new()));
    let dropped_slots: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("rt");
    let listener = rt.block_on(TcpListener::bind("127.0.0.1:0")).expect("bind");
    let addr = listener.local_addr().expect("addr");

    let put_cl = Arc::clone(&put_blobs);
    let cancel_cl = Arc::clone(&cancel_batches);
    let drop_cl = Arc::clone(&dropped_slots);
    let w_sha_srv = whitener_sha.clone();
    let s_sha_srv = sidecar_sha.clone();
    let b_sha_srv = basis_sha.clone();

    rt.spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let put_inner = Arc::clone(&put_cl);
            let cancel_inner = Arc::clone(&cancel_cl);
            let drop_inner = Arc::clone(&drop_cl);
            let w_sha = w_sha_srv.clone();
            let s_sha = s_sha_srv.clone();
            let b_sha = b_sha_srv.clone();
            let s_bytes = sidecar_bytes.clone();
            let b_bytes = basis_bytes.clone();
            tokio::spawn(async move {
                let mut reader = BufReader::new(&mut stream);
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).await.unwrap_or(0) == 0 {
                    return;
                }
                let mut parts = req_line.split_whitespace();
                let method = parts.next().unwrap_or("").to_string();
                let path = parts.next().unwrap_or("").to_string();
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
                let respond = |code: u16, ctype: &str, payload: Vec<u8>| {
                    let hdr = format!(
                        "HTTP/1.1 {code} OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        payload.len()
                    );
                    let mut out = hdr.into_bytes();
                    out.extend_from_slice(&payload);
                    out
                };
                if let Some(sha) = path.strip_prefix("/blobs/") {
                    if method == "HEAD" {
                        let hdr = b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(hdr).await;
                        return;
                    }
                    if method == "PUT" {
                        put_inner.lock().unwrap().push(sha.to_string());
                        let out = respond(201, "application/json", br#"{"status":"stored"}"#.to_vec());
                        let _ = stream.write_all(&out).await;
                        return;
                    }
                    if method == "GET" && sha == s_sha {
                        let out = respond(200, "application/octet-stream", s_bytes);
                        let _ = stream.write_all(&out).await;
                        return;
                    }
                    if method == "GET" && sha == b_sha {
                        let out = respond(200, "application/octet-stream", b_bytes);
                        let _ = stream.write_all(&out).await;
                        return;
                    }
                }
                if path == "/cancel-slots" {
                    let val: serde_json::Value = serde_json::from_slice(&body).expect("cancel json");
                    let slots: Vec<String> = val["slot_ids"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_str().unwrap().to_string())
                        .collect();
                    cancel_inner.lock().unwrap().push(slots);
                    let out = respond(200, "application/json", br#"{"status":"ok"}"#.to_vec());
                    let _ = stream.write_all(&out).await;
                    return;
                }
                let val: serde_json::Value = serde_json::from_slice(&body).expect("rpc json");
                match val["op"].as_str().unwrap_or("") {
                    "generate_deflated_siblings" => {
                        let qt = &val["qwen_turn"];
                        if qt["prefix_kv_slot"].as_str() == Some("hang_readonly_prefix") {
                            tokio::time::sleep(Duration::from_millis(400)).await;
                            return;
                        }
                        assert!(val["whitener_ref"].get("safetensors_path").is_none(), "HTTP client must always strip safetensors_path: {val}");
                        assert!(val.get("basis_safetensors_out").is_none(), "HTTP client must strip basis_safetensors_out: {val}");
                        assert_eq!(val["whitener_ref"]["blob_sha256"].as_str(), Some(w_sha.as_str()));
                        assert_eq!(val["emit_basis_blob"].as_bool(), Some(true));
                        assert_eq!(qt["emit_sidecar_blob"].as_bool(), Some(true));
                        assert!(qt.get("sidecar_safetensors_out").is_none());
                        assert_eq!(qt["pin_subspace"]["mode"].as_str(), Some("sql_user_prompt"));

                        let echoed_slots: Vec<Option<String>> = qt["persist_lane_kv_slots"]
                            .as_array()
                            .map(|arr| {
                                arr.iter()
                                    .map(|v| v.as_str().map(str::to_string))
                                    .collect()
                            })
                            .unwrap_or_else(|| vec![None, None]);

                        let rep = WorkerResponse::GeneratedDeflatedSiblings {
                            reply: DeflatedSiblingsWireReply::Qwen(QwenDeflatedSiblingsReply {
                                qwen_siblings: vec![
                                    QwenSiblingLaneOutput {
                                        lane_index: 0,
                                        is_unperturbed_reference: false,
                                        emitted_token_ids: vec![11, 12],
                                        text: "SELECT 1".to_string(),
                                        stop_reason: GenerationStopReason::StopToken { token_id: 151_645 },
                                        stem_token_count: 2,
                                        persisted_kv_slot: echoed_slots.first().cloned().flatten(),
                                    },
                                    QwenSiblingLaneOutput {
                                        lane_index: 1,
                                        is_unperturbed_reference: false,
                                        emitted_token_ids: vec![11, 99],
                                        text: "SELECT 2".to_string(),
                                        stop_reason: GenerationStopReason::StopToken { token_id: 151_645 },
                                        stem_token_count: 2,
                                        persisted_kv_slot: echoed_slots.get(1).cloned().flatten(),
                                    },
                                ],
                                rank_valid_mask: vec![true, true],
                                basis_rank: 2,
                                shared_prefix_seq_len: 8,
                                max_pairwise_whitened_abs_cos: 0.0,
                                pin_subspace_rank: Some(2),
                                pin_token_indices: vec![3, 4],
                                max_pin_basis_abs_cos: Some(0.0),
                                persisted_kv_slots: echoed_slots,
                                pairwise_cursors: Vec::new(),
                                sidecar_safetensors_path: None,
                                sidecar_sha256: Some(s_sha.clone()),
                                sidecar_blob_sha256: Some(s_sha),
                                basis_safetensors_path: None,
                                basis_sha256: Some(b_sha.clone()),
                                basis_blob_sha256: Some(b_sha),
                            }),
                        };
                        let out = respond(200, "application/json", serde_json::to_vec(&rep).unwrap());
                        let _ = stream.write_all(&out).await;
                    }
                    "verify_causal_fork_swap" => {
                        let mut arms = BTreeMap::new();
                        arms.insert(
                            "stock".to_string(),
                            CausalSwapArmWireResult {
                                arm_name: "stock".to_string(),
                                next_action_margin: 3.0,
                                margin_shift_vs_stock: 0.0,
                                next_action_argmax_id: 12,
                                perturbation_l2_norm: 0.0,
                                emitted_token_ids: vec![12],
                                stop_reason: GenerationStopReason::StopToken { token_id: 151_645 },
                                forced_first_action_tail_ids: Vec::new(),
                                forced_tail_matches_stock: true,
                            },
                        );
                        let mk = |lbl: &str| DirectionalDonorSwapWireSummary {
                            direction_label: lbl.to_string(),
                            layer_idx: 12,
                            action_window_positions: vec![3],
                            filler_window_positions: vec![0],
                            stock_state_repeatable_max_abs_diff: 0.0,
                            arms: arms.clone(),
                            causal_selectivity_passed: true,
                        };
                        let rep = WorkerResponse::CausalForkSwapVerified {
                            reply: VerifyCausalForkSwapReply {
                                layer_idx: 12,
                                is_verified_causal_fork: true,
                                a_from_b: mk("recipient_A_from_donor_B"),
                                b_from_a: mk("recipient_B_from_donor_A"),
                            },
                        };
                        let out = respond(200, "application/json", serde_json::to_vec(&rep).unwrap());
                        let _ = stream.write_all(&out).await;
                    }
                    "drop_kv_slot" => {
                        if let Some(slot) = val["kv_slot"].as_str() {
                            drop_inner.lock().unwrap().push(slot.to_string());
                        }
                        let rep = WorkerResponse::KvSlotDropped {
                            kv_slot: val["kv_slot"].as_str().unwrap_or("").to_string(),
                            existed: true,
                        };
                        let out = respond(200, "application/json", serde_json::to_vec(&rep).unwrap());
                        let _ = stream.write_all(&out).await;
                    }
                    _ => {}
                }
            });
        }
    });

    struct EnvRestore(Option<String>);
    impl Drop for EnvRestore {
        fn drop(&mut self) {
            match self.0.take() {
                Some(v) => std::env::set_var("PORTIA_REMOTE_WORKER", v),
                None => std::env::remove_var("PORTIA_REMOTE_WORKER"),
            }
        }
    }
    let _restore = EnvRestore(std::env::var("PORTIA_REMOTE_WORKER").ok());
    // Explicitly UNSET `PORTIA_REMOTE_WORKER` so loopback `127.0.0.1` SSH-tunnel safety is proven!
    std::env::remove_var("PORTIA_REMOTE_WORKER");

    let mut client = HttpInklingWorkerClient::new_unhandshaken(
        &format!("http://{addr}"),
        MountedCartridgeState::UnpatchedBaseTrunk,
        BTreeMap::new(),
        RuntimeProvenance::default(),
    )
    .expect("http client");

    let local_sidecar_out = tmp.path().join("downloaded_sidecar.safetensors");
    let local_basis_out = tmp.path().join("downloaded_basis.safetensors");
    let req = QwenDeflatedSiblingsRequest {
        qwen_turn: QwenSiblingTurnSpec {
            prompt_token_ids: vec![10],
            prefix_kv_slot: Some(KvSlotId::new("readonly_prefix_anchor")),
            persist_lane_kv_slots: vec![
                Some("sib_lane_0".to_string()),
                Some("sib_lane_1".to_string()),
            ],
            pin_subspace: Some(QwenPinSubspaceSpec::SqlUserPrompt { max_rank: Some(4) }),
            max_new_tokens: 8,
            stop_token_ids: vec![151_645],
            sidecar_safetensors_out: Some(local_sidecar_out.clone()),
            ..Default::default()
        },
        k_siblings: 2,
        include_unperturbed_reference: false,
        arm: QwenDeflationArm::Deflated,
        gamma: 1.0,
        intervention_site: QwenInterventionSiteSpec {
            layer: 12,
            stem_lo: 0,
            stem_hi: 4,
            hook_point: LayerHookPoint::PreMlpNormalized,
        },
        whitener_ref: Some(WhitenerArtifactRef {
            safetensors_path: Some(whitener_path),
            sha256: whitener_sha.clone(),
            blob_sha256: None,
            canonical_model_family: None,
            fit_split_id: None,
            rank_cutoff_tau: None,
        }),
        basis_safetensors_out: Some(local_basis_out.clone()),
        emit_basis_blob: false,
    };

    let reply = client
        .generate_qwen_deflated_siblings(req.clone())
        .expect("remote loopback qwen deflated");
    assert!(client.active_registry_slots_snapshot().contains("sib_lane_0"));
    assert_eq!(put_blobs.lock().unwrap().as_slice(), &[whitener_sha]);
    assert_eq!(reply.sidecar_safetensors_path.as_deref(), Some(local_sidecar_out.as_path()));
    assert_eq!(reply.basis_safetensors_path.as_deref(), Some(local_basis_out.as_path()));
    assert_eq!(std::fs::read(&local_sidecar_out).unwrap(), b"synthetic-sidecar-safetensors");
    assert_eq!(std::fs::read(&local_basis_out).unwrap(), b"synthetic-basis-safetensors");

    // Also exercise `SharedStdioWorkerHandle` over `PhysicalQwenWorker::Http` (the exact
    // `portia-lab sql-flight deflate --worker-url http://127.0.0.1:...` transport path):
    let shared_http = HttpInklingWorkerClient::new_unhandshaken(
        &format!("http://{addr}"),
        MountedCartridgeState::UnpatchedBaseTrunk,
        BTreeMap::new(),
        RuntimeProvenance::default(),
    )
    .expect("shared http client");
    let phys = crate::stdio_client::PhysicalQwenWorker::from(shared_http);
    let mut shared_handle = crate::stdio_client::SharedStdioWorkerHandle::qwen_job(phys, 0);
    let shared_sidecar_out = tmp.path().join("shared_handle_sidecar.safetensors");
    let shared_basis_out = tmp.path().join("shared_handle_basis.safetensors");
    let mut shared_req = req.clone();
    shared_req.qwen_turn.sidecar_safetensors_out = Some(shared_sidecar_out.clone());
    shared_req.qwen_turn.emit_sidecar_blob = false;
    shared_req.basis_safetensors_out = Some(shared_basis_out.clone());
    shared_req.emit_basis_blob = false;
    let shared_reply = shared_handle
        .generate_qwen_deflated_siblings(shared_req)
        .expect("SharedStdioWorkerHandle HTTP qwen deflated");
    assert_eq!(
        shared_reply.sidecar_safetensors_path.as_deref(),
        Some(shared_sidecar_out.as_path())
    );
    assert_eq!(
        shared_reply.basis_safetensors_path.as_deref(),
        Some(shared_basis_out.as_path())
    );
    assert_eq!(std::fs::read(&shared_sidecar_out).unwrap(), b"synthetic-sidecar-safetensors");
    assert_eq!(std::fs::read(&shared_basis_out).unwrap(), b"synthetic-basis-safetensors");
    assert!(
        shared_reply.persisted_kv_slots.iter().flatten().all(|s| s.contains(".nursery.0.")),
        "expected namespace-qualified persisted_kv_slots, got {:?}",
        shared_reply.persisted_kv_slots
    );
    shared_handle.close_slot();
    let dropped = dropped_slots.lock().unwrap().clone();
    assert!(
        dropped.iter().any(|s| s.ends_with(".nursery.0.sib_lane_0"))
            && dropped.iter().any(|s| s.ends_with(".nursery.0.sib_lane_1")),
        "expected SharedStdioWorkerHandle::close_slot() to drop persisted sibling slots, got {dropped:?}"
    );

    let swap_out = client
        .verify_causal_fork_swap(VerifyCausalForkSwapRequest {
            layer_idx: 12,
            prefix_a_ids: vec![1, 2, 3, 4],
            prefix_b_ids: vec![1, 2, 3, 5],
            same_as_a_donor_ids: vec![1, 2, 3, 4],
            same_as_b_donor_ids: vec![1, 2, 3, 5],
            action_a_token_ids: vec![12],
            action_b_token_ids: vec![99],
            action_window_len: 1,
            filler_window_positions_a: Some(vec![0]),
            filler_window_positions_b: Some(vec![0]),
            max_continuation_tokens: 4,
            stop_token_ids: vec![151_645],
            temperature: 0.0,
            seed: Some(7),
            alpha: 1.0,
            bank: CartridgeBank::Base,
            donor_bank: None,
        })
        .expect("verify_causal_fork_swap over HTTP");
    assert!(swap_out.is_verified_causal_fork);

    // Timeout cancellation MUST cancel writable `persist_lane_kv_slots` ONLY, NEVER `prefix_kv_slot`!
    client.set_rpc_timeout(Duration::from_millis(80));
    let mut hang_req = req;
    hang_req.qwen_turn.prefix_kv_slot = Some(KvSlotId::new("hang_readonly_prefix"));
    hang_req.qwen_turn.persist_lane_kv_slots = vec![
        Some("hang_sib_0".to_string()),
        Some("hang_sib_1".to_string()),
    ];
    hang_req.whitener_ref = None;
    hang_req.basis_safetensors_out = None;
    hang_req.qwen_turn.sidecar_safetensors_out = None;
    let _ = client.generate_qwen_deflated_siblings(hang_req);
    let seen = cancel_batches.lock().unwrap().clone();
    assert!(
        seen.iter().any(|b| b == &vec!["hang_sib_0".to_string(), "hang_sib_1".to_string()]),
        "expected /cancel-slots [hang_sib_0, hang_sib_1], got {seen:?}"
    );
    assert!(
        !seen.iter().flatten().any(|s| s == "hang_readonly_prefix"),
        "read-only prefix_kv_slot MUST NEVER be cancelled: {seen:?}"
    );
}

#[test]
fn http_hot_swap_stock_to_pure_k1_recurrent_span_gate_releases_registered_slots_and_cancels_post_send_503() {
    use crate::stdio_client::connect_configured_http_worker;
    use portia_arch::model_identity::WorkerLaunchOptions;
    use portia_core::provenance::{
        ComputeDtype, MeasuredWorkerHello, QueryLayout, RmsNormWeightConvention,
    };
    use portia_core::CartridgeRequestSpec;
    use std::collections::BTreeSet;
    use std::time::Instant;

    let _env_guard = TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = tempfile::tempdir().expect("tempdir");

    const MODEL: &str = "Qwen/Qwen3.5-0.8B-Base";
    let k1_path = tmp.path().join("pure_k1_mmu.json");
    let k1_json = serde_json::json!({
        "model_id": MODEL,
        "base_intermediate_size": 3584,
        "widened_slots": 0,
        "banks": {},
        "recurrent_span_gates": {
            "ThinkingStance": {
                "0": {
                    "in_proj_a_bias": vec![-6.0_f32; 16],
                    "in_proj_b_bias": vec![-4.0_f32; 16],
                }
            }
        }
    });
    std::fs::write(&k1_path, serde_json::to_vec_pretty(&k1_json).unwrap()).expect("write k1");
    let (k1_sha, _) = hash_local_file_sha256(&k1_path).expect("hash k1");

    let hello = MeasuredWorkerHello {
        canonical_model_family: MODEL.into(),
        config_sha256: "33".repeat(32),
        tokenizer_sha256: "44".repeat(32),
        compute_dtype: ComputeDtype::Bfloat16,
        rmsnorm_convention: RmsNormWeightConvention::OnePlusOffset,
        rms_norm_eps: 1e-6,
        query_layout: QueryLayout::InterleavedOutputGate,
        tie_word_embeddings: true,
        hidden_size: 1024,
        intermediate_size: 3584,
        num_hidden_layers: 24,
        num_attention_heads: 8,
        num_key_value_heads: 2,
        head_dim: 256,
        vocab_size: 248_320,
        resident_pin_sha256: None,
        recurrent_shutter_sha256: None,
        mounted_banks_sha256: None,
        eos_token_ids: vec![248_044],
        capabilities: BTreeSet::new(),
    };

    let blobs: Arc<Mutex<BTreeSet<String>>> = Arc::new(Mutex::new(BTreeSet::new()));
    let warm_slots: Arc<Mutex<BTreeSet<String>>> = Arc::new(Mutex::new(BTreeSet::new()));
    let dropped_slots: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let cancel_batches: Arc<Mutex<Vec<Vec<String>>>> = Arc::new(Mutex::new(Vec::new()));
    let reload_history: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
    let state: Arc<Mutex<(u64, Option<String>)>> = Arc::new(Mutex::new((1, None)));

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("rt");
    let listener = rt.block_on(TcpListener::bind("127.0.0.1:0")).expect("bind");
    let addr = listener.local_addr().expect("addr");

    let blobs_srv = Arc::clone(&blobs);
    let warm_srv = Arc::clone(&warm_slots);
    let dropped_srv = Arc::clone(&dropped_slots);
    let cancel_srv = Arc::clone(&cancel_batches);
    let reload_srv = Arc::clone(&reload_history);
    let state_srv = Arc::clone(&state);
    let hello_srv = hello.clone();

    rt.spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let blobs_in = Arc::clone(&blobs_srv);
            let warm_in = Arc::clone(&warm_srv);
            let dropped_in = Arc::clone(&dropped_srv);
            let cancel_in = Arc::clone(&cancel_srv);
            let reload_in = Arc::clone(&reload_srv);
            let state_in = Arc::clone(&state_srv);
            let hello_in = hello_srv.clone();
            tokio::spawn(async move {
                let mut reader = BufReader::new(&mut stream);
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).await.unwrap_or(0) == 0 {
                    return;
                }
                let mut parts = req_line.split_whitespace();
                let method = parts.next().unwrap_or("").to_string();
                let path = parts.next().unwrap_or("").to_string();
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
                let respond = |code: u16, ctype: &str, payload: Vec<u8>| {
                    let hdr = format!(
                        "HTTP/1.1 {code} OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        payload.len()
                    );
                    let mut out = hdr.into_bytes();
                    out.extend_from_slice(&payload);
                    out
                };
                if let Some(sha) = path.strip_prefix("/blobs/") {
                    if method == "HEAD" {
                        let code = if blobs_in.lock().unwrap().contains(sha) { 200 } else { 404 };
                        let _ = stream.write_all(&respond(code, "application/octet-stream", Vec::new())).await;
                        return;
                    }
                    if method == "PUT" {
                        blobs_in.lock().unwrap().insert(sha.to_string());
                        let _ = stream.write_all(&respond(201, "application/json", br#"{"status":"stored"}"#.to_vec())).await;
                        return;
                    }
                }
                if path == "/lease-heartbeat" {
                    let _ = stream.write_all(&respond(200, "application/json", br#"{"status":"ok"}"#.to_vec())).await;
                    return;
                }
                if path == "/cancel-slots" {
                    let val: serde_json::Value = serde_json::from_slice(&body).expect("cancel json");
                    let slots: Vec<String> = val["slot_ids"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_str().unwrap().to_string())
                        .collect();
                    cancel_in.lock().unwrap().push(slots);
                    let _ = stream.write_all(&respond(200, "application/json", br#"{"status":"ok"}"#.to_vec())).await;
                    return;
                }
                let val: serde_json::Value = serde_json::from_slice(&body).expect("rpc json");
                match val["op"].as_str().unwrap_or("") {
                    "runtime_metadata" => {
                        let (epoch, active_sha) = state_in.lock().unwrap().clone();
                        let banks = if active_sha.is_some() {
                            vec![CartridgeBank::ThinkingStance]
                        } else {
                            Vec::new()
                        };
                        let rep = serde_json::json!({
                            "status": "runtime_metadata",
                            "mount_epoch": epoch,
                            "worker_pid": 4242,
                            "executable_ready": true,
                            "provenance": {
                                "requested_model": MODEL,
                                "actual_model_loaded": true,
                                "cartridge_mounted": active_sha.is_some(),
                                "cartridge_sha256": active_sha,
                                "measured_hello": hello_in,
                            },
                            "available_banks": banks,
                        });
                        let _ = stream.write_all(&respond(200, "application/json", serde_json::to_vec(&rep).unwrap())).await;
                    }
                    "reload_cartridge_bundle" => {
                        let req_sha = val["cartridge_blob_sha256"].as_str().map(str::to_string);
                        if let Some(ref s) = req_sha {
                            assert!(blobs_in.lock().unwrap().contains(s));
                        }
                        // Lease-only switch gate: warm non-default slots without active leases MUST NOT return 409!
                        warm_in.lock().unwrap().clear();
                        reload_in.lock().unwrap().push(req_sha.clone());
                        let next_epoch = {
                            let mut st = state_in.lock().unwrap();
                            st.0 += 1;
                            st.1 = req_sha.clone();
                            st.0
                        };
                        let banks = if req_sha.is_some() {
                            vec![CartridgeBank::ThinkingStance]
                        } else {
                            Vec::new()
                        };
                        let rep = serde_json::json!({
                            "status": "runtime_metadata",
                            "mount_epoch": next_epoch,
                            "worker_pid": 4242,
                            "executable_ready": true,
                            "provenance": {
                                "requested_model": MODEL,
                                "actual_model_loaded": true,
                                "cartridge_mounted": req_sha.is_some(),
                                "cartridge_sha256": req_sha,
                                "measured_hello": hello_in,
                            },
                            "available_banks": banks,
                        });
                        let _ = stream.write_all(&respond(200, "application/json", serde_json::to_vec(&rep).unwrap())).await;
                    }
                    "drop_kv_slot" => {
                        let slot = val["kv_slot"].as_str().unwrap_or("").to_string();
                        warm_in.lock().unwrap().remove(&slot);
                        dropped_in.lock().unwrap().push(slot.clone());
                        let rep = WorkerResponse::KvSlotDropped { kv_slot: slot, existed: true };
                        let _ = stream.write_all(&respond(200, "application/json", serde_json::to_vec(&rep).unwrap())).await;
                    }
                    "reset_session" => {
                        if val["kv_slot"].as_str() == Some("transient_503_slot") {
                            let _ = stream.write_all(&respond(503, "application/json", br#"{"error":"overloaded"}"#.to_vec())).await;
                            return;
                        }
                        let rep = WorkerResponse::Prefilled {
                            token_ids: Vec::new(),
                            captured_layers: Default::default(),
                            captured_sites: Default::default(),
                            top_token_ids: Vec::new(),
                        };
                        let _ = stream.write_all(&respond(200, "application/json", serde_json::to_vec(&rep).unwrap())).await;
                    }
                    other => panic!("unexpected op {other}"),
                }
            });
        }
    });

    let url = format!("http://{addr}/rpc");
    let opts = WorkerLaunchOptions::default();

    // 1. Stock connect + `&self` `register_generation_slots_on_slot` records into `owned_kv_slots`
    //    and releases warm slots cleanly on Drop:
    let stock_client = connect_configured_http_worker(
        MODEL,
        &CartridgeRequestSpec::UnpatchedBase,
        &url,
        "none",
        false,
        &opts,
    )
    .expect("connect stock");
    assert!(!stock_client.provenance.cartridge_mounted);
    warm_slots.lock().unwrap().insert("warm_gen_slot_0".into());
    warm_slots.lock().unwrap().insert("residual_warm_slot".into());
    let reg = (&stock_client)
        .register_generation_slots_on_slot(Some("warm_gen_slot_0"), &WorkerRequest::ResetSession);
    assert_eq!(reg, vec!["warm_gen_slot_0".to_string()]);
    assert!(stock_client.owned_kv_slots_snapshot().contains("warm_gen_slot_0"));
    drop(stock_client);
    assert_eq!(dropped_slots.lock().unwrap().as_slice(), &["warm_gen_slot_0".to_string()]);
    assert!(warm_slots.lock().unwrap().contains("residual_warm_slot"));

    // 2. Idle hot-swap `Stock -> pure RecurrentSpanGate k=1` succeeds with 0 `409` despite warm slot,
    //    and agrees with Python worker on `cartridge_mounted == true` + `ThinkingStance`:
    let k1_client = connect_configured_http_worker(
        MODEL,
        &CartridgeRequestSpec::ExplicitFile(k1_path),
        &url,
        "pure_k1_mmu.json",
        false,
        &opts,
    )
    .expect("hot-swap pure k=1 RecurrentSpanGate");
    assert!(k1_client.provenance.cartridge_mounted);
    assert_eq!(k1_client.provenance.cartridge_sha256.as_deref(), Some(k1_sha.as_str()));
    assert!(k1_client.mounted_cartridge.has_manifest_bank(CartridgeBank::ThinkingStance));

    // 3. Hot-swap `pure k=1 -> Stock`:
    let back_to_stock = connect_configured_http_worker(
        MODEL,
        &CartridgeRequestSpec::UnpatchedBase,
        &url,
        "none",
        false,
        &opts,
    )
    .expect("hot-swap back to stock");
    assert!(!back_to_stock.provenance.cartridge_mounted);
    assert_eq!(
        reload_history.lock().unwrap().as_slice(),
        &[Some(k1_sha), None]
    );

    // 4. Pre-send deadline expiry fires 0 `/cancel-slots`; post-send `503` retry exhaustion DOES fire `/cancel-slots`:
    let mut pre_expired = back_to_stock.fork_kv_slot("pre_expired_slot");
    pre_expired.set_episode_deadline(Some(Instant::now() - Duration::from_millis(20)));
    assert!(pre_expired.send_raw_rpc_on_slot(Some("pre_expired_slot"), &WorkerRequest::ResetSession).is_err());
    assert!(
        cancel_batches.lock().unwrap().is_empty(),
        "pre-send deadline expiry must NOT fire /cancel-slots"
    );

    let transient_slot = back_to_stock.fork_kv_slot("transient_503_slot");
    let err = transient_slot
        .send_raw_rpc_on_slot(Some("transient_503_slot"), &WorkerRequest::ResetSession)
        .expect_err("503 retries must fail with HttpTransport");
    assert!(
        matches!(
            err,
            crate::RuntimeError::WorkerFatal(crate::WorkerFatalError::HttpTransport(_))
        ),
        "expected HttpTransport error on 503 exhaustion, got {err:?}"
    );
    let cancels = cancel_batches.lock().unwrap().clone();
    assert_eq!(cancels, vec![vec!["transient_503_slot".to_string()]]);
    rt.shutdown_background();
}

#[test]
fn http_worker_drop_sends_drop_kv_slot_by_default_and_zero_after_retain_owned_kv_slots_on_drop() {
    let _env_guard = TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dropped_slots: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let reset_count: Arc<Mutex<usize>> = Arc::new(Mutex::new(0));

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("rt");
    let listener = rt.block_on(TcpListener::bind("127.0.0.1:0")).expect("bind");
    let addr = listener.local_addr().expect("addr");

    let dropped_srv = Arc::clone(&dropped_slots);
    let reset_srv = Arc::clone(&reset_count);
    rt.spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let dropped_in = Arc::clone(&dropped_srv);
            let reset_in = Arc::clone(&reset_srv);
            tokio::spawn(async move {
                let mut reader = BufReader::new(&mut stream);
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).await.unwrap_or(0) == 0 {
                    return;
                }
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
                let respond = |code: u16, payload: Vec<u8>| {
                    let hdr = format!(
                        "HTTP/1.1 {code} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        payload.len()
                    );
                    let mut out = hdr.into_bytes();
                    out.extend_from_slice(&payload);
                    out
                };
                if req_line.contains(" /lease/heartbeat ") {
                    let _ = stream.write_all(&respond(200, br#"{"status":"ok"}"#.to_vec())).await;
                    return;
                }
                let val: serde_json::Value = serde_json::from_slice(&body).expect("rpc json");
                match val["op"].as_str().unwrap_or("") {
                    "prefill" => {
                        let rep = WorkerResponse::Prefilled {
                            token_ids: vec![1, 2],
                            captured_layers: Default::default(),
                            captured_sites: Default::default(),
                            top_token_ids: Vec::new(),
                        };
                        let _ = stream
                            .write_all(&respond(200, serde_json::to_vec(&rep).unwrap()))
                            .await;
                    }
                    "drop_kv_slot" => {
                        let slot = val["kv_slot"].as_str().unwrap_or("").to_string();
                        dropped_in.lock().unwrap().push(slot.clone());
                        let rep = WorkerResponse::KvSlotDropped {
                            kv_slot: slot,
                            existed: true,
                        };
                        let _ = stream
                            .write_all(&respond(200, serde_json::to_vec(&rep).unwrap()))
                            .await;
                    }
                    "reset_session" => {
                        *reset_in.lock().unwrap() += 1;
                        let rep = WorkerResponse::Prefilled {
                            token_ids: Vec::new(),
                            captured_layers: Default::default(),
                            captured_sites: Default::default(),
                            top_token_ids: Vec::new(),
                        };
                        let _ = stream
                            .write_all(&respond(200, serde_json::to_vec(&rep).unwrap()))
                            .await;
                    }
                    other => panic!("unexpected op {other}"),
                }
            });
        }
    });

    let url = format!("http://{addr}/rpc");
    let mk_client = || {
        HttpInklingWorkerClient::new_unhandshaken(
            &url,
            MountedCartridgeState::UnpatchedBaseTrunk,
            BTreeMap::new(),
            RuntimeProvenance::default(),
        )
        .expect("new_unhandshaken")
        .with_lease_heartbeat_interval(Duration::ZERO)
    };

    // 1. Default Drop sends `DropKvSlot` for every owned named KV slot:
    let mut default_drop = mk_client();
    default_drop.select_kv_slot("flight_default_drop_root");
    default_drop
        .prefill_token_batches(
            CartridgeBank::Base,
            PenOwner::HarnessPen,
            &[vec![1, 2]],
            KvPrefillDisposition::ResetSessionKv,
        )
        .expect("prefill named slot");
    assert!(default_drop
        .owned_kv_slots_snapshot()
        .contains("flight_default_drop_root"));
    drop(default_drop);
    assert_eq!(
        dropped_slots.lock().unwrap().as_slice(),
        &["flight_default_drop_root".to_string()]
    );
    dropped_slots.lock().unwrap().clear();

    // 2. Calling `retain_owned_kv_slots_on_drop()` (both directly and through
    //    `ConfiguredWorkerClient::Http`) disarms Drop: 0 `DropKvSlot` and 0 `ResetSession` sent!
    let mut retained_http = mk_client();
    // Touch `"default"` first to dirty `default_dirty`, then switch to a named flight slot:
    retained_http
        .prefill_token_batches(
            CartridgeBank::Base,
            PenOwner::HarnessPen,
            &[vec![1, 2]],
            KvPrefillDisposition::AppendIntraTurnKv,
        )
        .expect("prefill default slot");
    retained_http.select_kv_slot("flight_keep_warm_root");
    retained_http
        .prefill_token_batches(
            CartridgeBank::Base,
            PenOwner::HarnessPen,
            &[vec![1, 2]],
            KvPrefillDisposition::ResetSessionKv,
        )
        .expect("prefill keep-warm slot");
    assert!(retained_http
        .owned_kv_slots_snapshot()
        .contains("flight_keep_warm_root"));

    let mut configured = crate::ConfiguredWorkerClient::Http(retained_http);
    configured.retain_owned_kv_slots_on_drop();
    if let crate::ConfiguredWorkerClient::Http(ref inner) = configured {
        assert!(inner.owned_kv_slots_snapshot().is_empty());
        assert!(inner.active_registry_slots_snapshot().is_empty());
    }
    drop(configured);

    assert!(
        dropped_slots.lock().unwrap().is_empty(),
        "retain_owned_kv_slots_on_drop must send 0 DropKvSlot requests on Drop"
    );
    assert_eq!(
        *reset_count.lock().unwrap(),
        0,
        "retain_owned_kv_slots_on_drop must clear default_dirty and send 0 ResetSession requests on Drop"
    );
    rt.shutdown_background();
}
