use super::*;
use crate::bpe::{QWEN3_EOS_ENDOFTEXT, QWEN3_IM_END, QWEN3_IM_START};
use crate::coords::LayerIndex;
use crate::provenance::{
    ComputeDtype, LayerAttentionKind, MeasuredWorkerHello, OutputHeadBinding, QueryLayout,
    RmsNormWeightConvention,
};
use proptest::prelude::*;
use std::collections::BTreeSet;

fn sample_qwen_request(arm: QwenDeflationArm, gamma: f64) -> QwenDeflatedSiblingsRequest {
    QwenDeflatedSiblingsRequest {
        qwen_turn: QwenSiblingTurnSpec {
            prompt_token_ids: vec![QWEN3_IM_START, 872, 198, 791, QWEN3_IM_END, 198, QWEN3_IM_START, 77091, 198],
            max_new_tokens: 32,
            temperature: 0.7,
            top_p: 0.95,
            min_p: 0.0,
            seed: 42,
            stop_token_ids: vec![QWEN3_IM_END, QWEN3_EOS_ENDOFTEXT],
            bank: CartridgeBank::Base,
            kv_slot: Some(KvSlotId::new("slot-main")),
            capture_layers: vec![12, 18],
            capture_residual: true,
            ..Default::default()
        },
        k_siblings: 4,
        include_unperturbed_reference: true,
        arm,
        gamma,
        intervention_site: QwenInterventionSiteSpec {
            layer: 18,
            stem_lo: 0,
            stem_hi: 16,
            hook_point: LayerHookPoint::PreMlpNormalized,
        },
        whitener_ref: Some(WhitenerArtifactRef {
            safetensors_path: Some(PathBuf::from("/tmp/whitener_l18.safetensors")),
            sha256: "a".repeat(64),
            blob_sha256: None,
            canonical_model_family: Some("Qwen/Qwen3-0.6B-Base".into()),
            fit_split_id: Some("calib_v1".into()),
            rank_cutoff_tau: Some(1e-4),
        }),
        basis_safetensors_out: None,
        emit_basis_blob: false,
    }
}

#[test]
fn qwen_deflation_wire_roundtrip_and_zero_gamma_arm_gate() {
    let random_zero = sample_qwen_request(QwenDeflationArm::Random, 0.0);
    random_zero.validate().unwrap();

    let deflated_zero = sample_qwen_request(QwenDeflationArm::Deflated, 0.0);
    assert!(deflated_zero.validate().is_err());

    let sham_zero = sample_qwen_request(QwenDeflationArm::ShamDeflate, 0.0);
    assert!(sham_zero.validate().is_err());

    let wire = DeflatedSiblingsWireRequest::Qwen(sample_qwen_request(QwenDeflationArm::Deflated, 1.25));
    let json = serde_json::to_string(&wire).unwrap();
    assert!(json.contains("\"qwen_turn\""));
    assert!(json.contains("\"whitener_ref\""));
    let decoded: DeflatedSiblingsWireRequest = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, wire);

    let reply = QwenDeflatedSiblingsReply {
        qwen_siblings: (0..5)
            .map(|idx| QwenSiblingLaneOutput {
                lane_index: idx,
                is_unperturbed_reference: idx == 0,
                emitted_token_ids: vec![100 + idx as u32, 200],
                text: format!("lane-{idx}"),
                stop_reason: GenerationStopReason::StopToken { token_id: QWEN3_IM_END },
                stem_token_count: 2,
                persisted_kv_slot: None,
            })
            .collect(),
        rank_valid_mask: vec![true, true, true, false],
        basis_rank: 3,
        shared_prefix_seq_len: 8,
        max_pairwise_whitened_abs_cos: 1e-6,
        pin_subspace_rank: None,
        pin_token_indices: Vec::new(),
        max_pin_basis_abs_cos: None,
        persisted_kv_slots: Vec::new(),
        pairwise_cursors: Vec::new(),
        sidecar_safetensors_path: Some(PathBuf::from("/tmp/sidecar.safetensors")),
        sidecar_sha256: Some("b".repeat(64)),
        sidecar_blob_sha256: None,
        basis_safetensors_path: None,
        basis_sha256: None,
        basis_blob_sha256: None,
    };
    if let DeflatedSiblingsWireRequest::Qwen(ref qreq) = wire {
        reply.validate_against(qreq).unwrap();
        for lane in 0..reply.qwen_siblings.len() {
            let mut forged = reply.clone();
            forged.qwen_siblings[lane].is_unperturbed_reference = lane != 0;
            assert!(forged.validate_against(qreq).is_err());
        }
    }
    let wire_reply = DeflatedSiblingsWireReply::Qwen(reply);
    let reply_json = serde_json::to_string(&wire_reply).unwrap();
    let reply_back: DeflatedSiblingsWireReply = serde_json::from_str(&reply_json).unwrap();
    assert_eq!(reply_back, wire_reply);
}

#[test]
fn supplied_sibling_cursors_require_the_emitted_lcp_suffix_and_sidecar_order() {
    use serde_json::{json, Value};
    let mut req = sample_qwen_request(QwenDeflationArm::Random, 0.0);
    req.k_siblings = 3;
    req.include_unperturbed_reference = false;
    let prompt = req.qwen_turn.prompt_token_ids.len();
    let mut reply = json!({
        "qwen_siblings": [
            {"lane_index":0,"emitted_token_ids":[5,6],"stop_reason":{"kind":"stop_delimiter"}},
            {"lane_index":1,"emitted_token_ids":[5,6],"stop_reason":{"kind":"length_cap_censored"}},
            {"lane_index":2,"emitted_token_ids":[5,6,7],"stop_reason":{"kind":"length_cap_censored"}}
        ],
        "pairwise_cursors": [{"lane_a":0,"lane_b":1,"verdict":"identical_no_divergence"}]
    });
    for a in 0..2 {
        let stop = reply["qwen_siblings"][a]["stop_reason"].clone();
        reply["pairwise_cursors"].as_array_mut().unwrap().push(json!({
            "lane_a":a,"lane_b":2,"verdict":"strict_prefix","k_div":2,
            "pre_divergence_cursor":{
                "k_div":2,"cursor_source":{"source":"after_consumed_emitted_token","emitted_index":1},
                "shared_emitted_prefix_tokens":[5,6]
            },
            "post_divergence_span":{"lane_index":a,"start_emitted_offset":2,"token_ids":[],"stop_reason":stop},
            "post_divergence_span_b":{"lane_index":2,"start_emitted_offset":2,"token_ids":[7],
                "absolute_positions":[prompt + 2],"stop_reason":{"kind":"length_cap_censored"},
                "sidecar_row_range":[a,a+1]}
        }));
    }
    let check = |wire: Value| serde_json::from_value::<QwenDeflatedSiblingsReply>(wire)
        .unwrap().validate_against(&req);
    check(reply.clone()).unwrap();
    let mut forged_reference = reply.clone();
    forged_reference["qwen_siblings"][0]["is_unperturbed_reference"] = json!(true);
    assert!(check(forged_reference).is_err());
    for (pointer, forged) in [
        ("/qwen_siblings/0/lane_index", json!(1)),
        ("/pairwise_cursors/0/verdict", json!("diverged")),
        ("/pairwise_cursors/1/k_div", json!(0)),
        ("/pairwise_cursors/1/lane_b", json!(1)),
        ("/pairwise_cursors/1/pre_divergence_cursor/cursor_source/emitted_index", json!(0)),
        ("/pairwise_cursors/1/pre_divergence_cursor/shared_emitted_prefix_tokens", json!([5,9])),
        ("/pairwise_cursors/1/post_divergence_span_b/token_ids", json!([8])),
        ("/pairwise_cursors/1/post_divergence_span_b/lane_index", json!(0)),
        ("/pairwise_cursors/1/post_divergence_span_b/start_emitted_offset", json!(1)),
        ("/pairwise_cursors/1/post_divergence_span_b/absolute_positions", json!([prompt+1])),
        ("/pairwise_cursors/1/post_divergence_span_b/stop_reason", json!({"kind":"stop_delimiter"})),
        ("/pairwise_cursors/2/post_divergence_span_b/sidecar_row_range", json!([0,1])),
    ] {
        let mut bad = reply.clone();
        *bad.pointer_mut(pointer).unwrap() = forged;
        assert!(check(bad).is_err(), "accepted forged {pointer}");
    }
    let mut empty_mean = reply.clone();
    empty_mean["pairwise_cursors"][1]["post_divergence_span"]["mean_feature_by_layer"] = json!({"18":[0.5]});
    assert!(check(empty_mean).is_err());
    let mut partial = reply.clone();
    partial["pairwise_cursors"].as_array_mut().unwrap().pop();
    assert!(check(partial).is_err());
    reply["pairwise_cursors"] = json!([]);
    check(reply).unwrap();
}

#[test]
fn raw_kv_persistence_defaults_to_commit_and_roundtrips_ephemeral() {
    let mut request = GenerateRawTokensRequest {
        prefix_slot_id: Some("active".into()),
        append_token_ids: vec![71],
        ..Default::default()
    };
    let commit = serde_json::to_value(&request).unwrap();
    assert!(commit.get("kv_persistence").is_none());
    assert_eq!(
        serde_json::from_value::<GenerateRawTokensRequest>(commit)
            .unwrap()
            .kv_persistence,
        RawKvPersistence::CommitSlot
    );
    request.kv_persistence = RawKvPersistence::DiscardEphemeral;
    let ephemeral = serde_json::to_value(&request).unwrap();
    assert_eq!(ephemeral["kv_persistence"], "discard_ephemeral");
    assert_eq!(
        serde_json::from_value::<GenerateRawTokensRequest>(ephemeral.clone()).unwrap(),
        request
    );
    let mut invalid = ephemeral;
    invalid["kv_persistence"] = serde_json::json!("discard_slot");
    assert!(serde_json::from_value::<GenerateRawTokensRequest>(invalid).is_err());
}

#[test]
fn raw_tokens_and_bf16_forward_inspection_validation_and_serde() {
    assert_eq!(GenerateRawTokensRequest::default().tensor_vm_bundle_dir, None);
    let mut bad = GenerateRawTokensRequest {
        phase: None,
        slot_id: Some("raw-0".into()),
        prompt_token_ids: Vec::new(),
        prefix_slot_id: None,
        append_token_ids: Vec::new(),
        max_new_tokens: 16,
        temperature: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        seed: Some(7),
        stop_token_ids: vec![QWEN3_IM_END],
        bank: CartridgeBank::Base,
        register_mux: None,
        kv_persistence: Default::default(),
        tensor_vm_bundle_dir: None,
    };
    assert!(bad.validate().is_err());
    bad.prompt_token_ids = vec![1, 2, 3];
    bad.validate().unwrap();
    let none_json = serde_json::to_string(&bad).unwrap();
    assert!(!none_json.contains("tensor_vm_bundle_dir"));
    assert!(!none_json.contains("phase"));
    let none_back: GenerateRawTokensRequest = serde_json::from_str(&none_json).unwrap();
    assert_eq!(none_back, bad);
    bad.phase = Some(crate::relay::RelayPhase::ThinkingBody);
    bad.validate().unwrap();
    assert_eq!(serde_json::to_value(&bad).unwrap()["phase"], "ThinkingBody");
    bad.phase = Some(crate::relay::RelayPhase::ModeLabel);
    assert!(bad.validate().is_err());
    bad.phase = None;

    for empty_dir in ["", "   ", "\t\n "] {
        bad.tensor_vm_bundle_dir = Some(PathBuf::from(empty_dir));
        assert!(matches!(
            bad.validate(),
            Err(CoreProtocolError::BoundaryViolation(_))
        ));
    }
    bad.tensor_vm_bundle_dir = Some(PathBuf::from("/tmp/tensor_vm_bundle"));
    bad.validate().unwrap();
    let some_json = serde_json::to_string(&bad).unwrap();
    assert!(some_json.contains("tensor_vm_bundle_dir"));
    let some_back: GenerateRawTokensRequest = serde_json::from_str(&some_json).unwrap();
    assert_eq!(some_back, bad);
    bad.tensor_vm_bundle_dir = None;

    bad.prefix_slot_id = Some("parent-slot".into());
    assert!(bad.validate().is_err());

    let mut raw_reply = GenerateRawTokensReply {
        emitted_token_ids: vec![42],
        text: "ok".into(),
        stop_reason: GenerationStopReason::StopToken { token_id: QWEN3_IM_END },
        seq_len_after: 4,
        final_mux_state: None,
        tensor_vm_any_active: None,
    };
    let reply_none_json = serde_json::to_string(&raw_reply).unwrap();
    assert!(!reply_none_json.contains("tensor_vm_any_active"));
    let reply_none_back: GenerateRawTokensReply = serde_json::from_str(&reply_none_json).unwrap();
    assert_eq!(reply_none_back, raw_reply);

    raw_reply.tensor_vm_any_active = Some(true);
    let reply_some_json = serde_json::to_string(&raw_reply).unwrap();
    assert!(reply_some_json.contains("\"tensor_vm_any_active\":true"));
    let reply_some_back: GenerateRawTokensReply = serde_json::from_str(&reply_some_json).unwrap();
    assert_eq!(reply_some_back, raw_reply);

    let mut layers = LayerMap::new();
    layers.insert(
        LayerIndex::new(0),
        vec![vec![0.25_f32, -0.5_f32], vec![1.0_f32, 2.0_f32]],
    );
    let inspect = InspectBf16ForwardRequest {
        token_ids: vec![10, 20],
        inspect_layers: vec![0, 12],
        bank: CartridgeBank::Base,
        restore_layer_inputs: layers,
        restore_sidecar_path: None,
        record_sidecar_out: None,
        return_layer_inputs_inline: false,
        top_k_logits: 8,
    };
    inspect.validate().unwrap();
    let json = serde_json::to_string(&inspect).unwrap();
    let back: InspectBf16ForwardRequest = serde_json::from_str(&json).unwrap();
    assert_eq!(back, inspect);

    let mut batch_req = GenerateRawTokensBatchRequest {
        prompts_token_ids: Some(vec![vec![1, 2, 3], vec![4, 5]]),
        prompts_text: None,
        max_new_tokens: 320,
        temperature: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        seed: Some(20261126),
        stop_token_ids: vec![11],
        stop_text_delimiters: Vec::new(),
        bank: CartridgeBank::Base,
        register_mux: None,
        tensor_vm_bundle_dir: None,
    };
    batch_req.validate().unwrap();
    assert_eq!(batch_req.expected_batch_len().unwrap(), 2);
    let batch_tok_json = serde_json::to_string(&batch_req).unwrap();
    assert!(batch_tok_json.contains("\"prompts_token_ids\""));
    assert!(!batch_tok_json.contains("\"prompts_text\""));
    assert!(!batch_tok_json.contains("\"stop_text_delimiters\""));
    let batch_tok_back: GenerateRawTokensBatchRequest = serde_json::from_str(&batch_tok_json).unwrap();
    assert_eq!(batch_tok_back, batch_req);

    // Mutual exclusion & non-empty validation on `prompts_token_ids` XOR `prompts_text`:
    batch_req.prompts_text = Some(vec!["Q: 2+2?\nA:".to_owned()]);
    assert!(batch_req.validate().is_err());
    batch_req.prompts_token_ids = None;
    batch_req.stop_text_delimiters = vec!["\n\nQ".to_owned()];
    batch_req.validate().unwrap();
    let batch_txt_json = serde_json::to_string(&batch_req).unwrap();
    assert!(batch_txt_json.contains("\"prompts_text\""));
    assert!(!batch_txt_json.contains("\"prompts_token_ids\""));
    assert!(batch_txt_json.contains("\"stop_text_delimiters\":[\"\\n\\nQ\"]"));
    let batch_txt_back: GenerateRawTokensBatchRequest = serde_json::from_str(&batch_txt_json).unwrap();
    assert_eq!(batch_txt_back, batch_req);

    batch_req.stop_text_delimiters = vec![String::new()];
    assert!(batch_req.validate().is_err());
    batch_req.stop_text_delimiters.clear();

    let batch_reply = GenerateRawTokensBatchReply {
        items: vec![raw_reply],
    };
    batch_reply.validate_against(&batch_req).unwrap();
    let batch_reply_json = serde_json::to_string(&batch_reply).unwrap();
    let batch_reply_back: GenerateRawTokensBatchReply = serde_json::from_str(&batch_reply_json).unwrap();
    assert_eq!(batch_reply_back, batch_reply);
    assert!(GenerateRawTokensBatchReply::default()
        .validate_against(&batch_req)
        .is_err());
}

#[test]
fn measured_worker_hello_and_geometry_enums_validate() {
    assert_eq!(QueryLayout::Plain.expected_q_proj_rows(16, 128), Some(2048));
    assert_eq!(QueryLayout::Plain.expected_q_proj_rows(32, 128), Some(4096));
    assert_eq!(
        QueryLayout::InterleavedOutputGate.expected_q_proj_rows(16, 256),
        Some(8192)
    );
    assert_eq!(RmsNormWeightConvention::DirectWeight.effective_gain(0.75), 0.75);
    assert_eq!(RmsNormWeightConvention::OnePlusOffset.effective_gain(0.75), 1.75);
    assert_eq!(
        LayerAttentionKind::from_config_str("full_attention"),
        Some(LayerAttentionKind::FullGqa)
    );
    assert!(OutputHeadBinding::TiedToEmbed.is_tied());
    assert!(!OutputHeadBinding::Untied.is_tied());

    let mut hello = MeasuredWorkerHello {
        canonical_model_family: "Qwen/Qwen3-0.6B-Base".into(),
        config_sha256: "1".repeat(64),
        tokenizer_sha256: "2".repeat(64),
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
        eos_token_ids: vec![QWEN3_IM_END, QWEN3_EOS_ENDOFTEXT],
        capabilities: BTreeSet::from(["generate_raw_tokens".into()]),
    };
    hello.validate().unwrap();
    let s = serde_json::to_string(&hello).unwrap();
    let back: MeasuredWorkerHello = serde_json::from_str(&s).unwrap();
    assert_eq!(back, hello);

    hello.num_key_value_heads = 7;
    assert!(hello.validate().is_err());
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 128, failure_persistence: None, ..ProptestConfig::default() })]
    #[test]
    fn prop_partition_qwen_sibling_tokens_exact_lcp(
        prompt_len in 1usize..64,
        toks_a in prop::collection::vec(0u32..500, 0..24),
        toks_b in prop::collection::vec(0u32..500, 0..24),
    ) {
        let lane_a = QwenSiblingLaneOutput {
            lane_index: 0,
            is_unperturbed_reference: false,
            emitted_token_ids: toks_a.clone(),
            text: String::new(),
            stop_reason: GenerationStopReason::StopToken { token_id: QWEN3_IM_END },
            stem_token_count: toks_a.len(),
            persisted_kv_slot: None,
        };
        let lane_b = QwenSiblingLaneOutput {
            lane_index: 1,
            is_unperturbed_reference: false,
            emitted_token_ids: toks_b.clone(),
            text: String::new(),
            stop_reason: GenerationStopReason::StopToken { token_id: QWEN3_EOS_ENDOFTEXT },
            stem_token_count: toks_b.len(),
            persisted_kv_slot: None,
        };
        let verdict = partition_qwen_sibling_tokens(prompt_len, &lane_a, &lane_b);
        match verdict {
            SiblingDivergenceVerdict::IdenticalNoDivergence { shared_emitted_tokens, .. } => {
                prop_assert_eq!(&toks_a, &toks_b);
                prop_assert_eq!(&shared_emitted_tokens, &toks_a);
            }
            SiblingDivergenceVerdict::StrictPrefix { cursor, shorter_lane, branch_a, branch_b } => {
                prop_assert_ne!(&toks_a, &toks_b);
                prop_assert_eq!(cursor.k_div, toks_a.len().min(toks_b.len()));
                let mut recon_a = cursor.shared_emitted_prefix_tokens.clone();
                recon_a.extend_from_slice(&branch_a.token_ids);
                let mut recon_b = cursor.shared_emitted_prefix_tokens;
                recon_b.extend_from_slice(&branch_b.token_ids);
                prop_assert_eq!(&recon_a, &toks_a);
                prop_assert_eq!(&recon_b, &toks_b);
                if toks_a.len() < toks_b.len() {
                    prop_assert_eq!(shorter_lane, 0);
                    prop_assert!(!branch_a.has_nonempty_suffix());
                    prop_assert!(branch_b.has_nonempty_suffix());
                } else {
                    prop_assert_eq!(shorter_lane, 1);
                    prop_assert!(branch_a.has_nonempty_suffix());
                    prop_assert!(!branch_b.has_nonempty_suffix());
                }
            }
            SiblingDivergenceVerdict::Diverged { cursor, branch_a, branch_b } => {
                prop_assert!(cursor.k_div < toks_a.len() && cursor.k_div < toks_b.len());
                prop_assert_ne!(toks_a[cursor.k_div], toks_b[cursor.k_div]);
                prop_assert_eq!(&toks_a[..cursor.k_div], &toks_b[..cursor.k_div]);
                prop_assert_eq!(branch_a.absolute_positions.first().copied(), Some(prompt_len + cursor.k_div));
                prop_assert_eq!(branch_b.absolute_positions.first().copied(), Some(prompt_len + cursor.k_div));
                if cursor.k_div == 0 {
                    prop_assert_eq!(cursor.cursor_source, PreDivergenceCursorSource::PromptEndAtZero);
                } else {
                    prop_assert_eq!(
                        cursor.cursor_source,
                        PreDivergenceCursorSource::AfterConsumedEmittedToken { emitted_index: cursor.k_div - 1 }
                    );
                }
            }
        }
    }
}
