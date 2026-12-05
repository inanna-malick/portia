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
