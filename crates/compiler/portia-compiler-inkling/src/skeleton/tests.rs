use super::*;
use safetensors::tensor::serialize;
use std::collections::HashMap;

#[test]
fn streaming_skeleton_extractor_matches_in_memory_safetensors_byte_for_byte_across_256kib_chunks() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let ckpt_dir = tmp.path().join("ckpt");
    std::fs::create_dir_all(&ckpt_dir).expect("mkdir");

    // Choose dimensions so router gate weight (`128 * 1536 * 2 = 393,216 B > 256 KiB`) spans multiple chunks!
    let d = 1536usize;
    let n_exp = 128usize;
    let vocab_sz = 128usize;

    std::fs::write(
        ckpt_dir.join("config.json"),
        serde_json::json!({
            "model_type": "inkling2_loop",
            "hidden_size": d,
            "num_hidden_layers": 2,
            "n_routed_experts": n_exp,
            "moe_intermediate_size": 768,
            "vocab_size": vocab_sz,
            "unpadded_vocab_size": vocab_sz
        })
        .to_string(),
    )
    .expect("write config");

    let mk_bf16 = |len: usize, seed: u64| -> Vec<u8> {
        let mut out = Vec::with_capacity(len * 2);
        for i in 0..len {
            let v = (((i as u64).wrapping_mul(6364136223846793005).wrapping_add(seed) >> 40)
                as f32)
                * 1e-8
                - 0.05;
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    };
    let mk_f32 = |len: usize, seed: u64| -> Vec<u8> {
        let mut out = Vec::with_capacity(len * 4);
        for i in 0..len {
            let v = (((i as u64).wrapping_mul(2862933555777941757).wrapping_add(seed) >> 40)
                as f32)
                * 1e-8
                - 0.02;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };

    let mut raw_tensors: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    raw_tensors.insert(
        "model.embed_tokens.weight".to_owned(),
        (Dtype::BF16, vec![vocab_sz, d], mk_bf16(vocab_sz * d, 1)),
    );
    raw_tensors.insert(
        "lm_head.weight".to_owned(),
        (Dtype::BF16, vec![vocab_sz, d], mk_bf16(vocab_sz * d, 2)),
    );
    raw_tensors.insert(
        "model.norm.weight".to_owned(),
        (Dtype::BF16, vec![d], mk_bf16(d, 3)),
    );
    raw_tensors.insert(
        "model.final_input.query".to_owned(),
        (Dtype::F32, vec![d], mk_f32(d, 4)),
    );
    raw_tensors.insert(
        "model.middle_cycle_cross_pass_queries".to_owned(),
        (Dtype::F32, vec![4, d], mk_f32(4 * d, 5)),
    );
    raw_tensors.insert(
        "model.middle_cycle_cross_pass_kv_queries".to_owned(),
        (Dtype::F32, vec![4, d], mk_f32(4 * d, 6)),
    );
    for l in 0..2 {
        raw_tensors.insert(
            format!("model.layers.{l}.mlp.gate.weight"),
            (Dtype::BF16, vec![n_exp, d], mk_bf16(n_exp * d, 10 + l as u64)),
        );
        raw_tensors.insert(
            format!("model.layers.{l}.mlp.gate.e_score_correction_bias"),
            (Dtype::F32, vec![n_exp], mk_f32(n_exp, 20 + l as u64)),
        );
        raw_tensors.insert(
            format!("model.layers.{l}.post_attention_convolution.weight"),
            (Dtype::BF16, vec![d, 4], mk_bf16(d * 4, 30 + l as u64)),
        );
        raw_tensors.insert(
            format!("model.layers.{l}.post_mlp_convolution.weight"),
            (Dtype::BF16, vec![d, 4], mk_bf16(d * 4, 40 + l as u64)),
        );
        raw_tensors.insert(
            format!("model.layers.{l}.mlp_input.query"),
            (Dtype::F32, vec![d], mk_f32(d, 50 + l as u64)),
        );
        raw_tensors.insert(
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            (Dtype::BF16, vec![d], mk_bf16(d, 60 + l as u64)),
        );
        if l > 0 {
            raw_tensors.insert(
                format!("model.layers.{l}.attention_input.query"),
                (Dtype::F32, vec![d], mk_f32(d, 70 + l as u64)),
            );
        }
        // Skipped 3D MoE experts tensor:
        raw_tensors.insert(
            format!("model.layers.{l}.mlp.experts.gate_up_proj"),
            (Dtype::BF16, vec![4, 16, d], mk_bf16(4 * 16 * d, 80 + l as u64)),
        );
    }

    let shard_views: Vec<(&str, TensorView<'_>)> = raw_tensors
        .iter()
        .map(|(k, (dt, shp, b))| (k.as_str(), TensorView::new(*dt, shp.clone(), b).unwrap()))
        .collect();
    let shard_bytes = serialize(shard_views, None).expect("serialize shard");
    std::fs::write(ckpt_dir.join("model.safetensors"), &shard_bytes).expect("write shard");

    let out_dir = tmp.path().join("out");
    let skel_path = out_dir.join("inkling_skeleton.safetensors");
    let receipt = extract_inkling_skeleton(&ckpt_dir, &skel_path).expect("extract skeleton");
    assert!(receipt.skeleton_bytes > (SKELETON_STREAM_CHUNK_BYTES as u64) * 2);
    assert_eq!(receipt.expert_tensors_skipped, 2);

    // Ensure zero residual `.tmp` files remain in `out_dir`:
    let entries: Vec<_> = std::fs::read_dir(&out_dir)
        .expect("read out_dir")
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["inkling_skeleton.safetensors".to_string()]);

    // Re-serialize decoded tensors via stock `safetensors::serialize` and assert exact byte-for-byte payload & offset parity:
    let streamed_bytes = std::fs::read(&skel_path).expect("read streamed skeleton");
    let (_, streamed_hdr) = SafeTensors::read_metadata(&streamed_bytes).expect("read metadata");
    let streamed_st = SafeTensors::deserialize(&streamed_bytes).expect("deserialize streamed");

    let mut ref_meta = HashMap::new();
    for (k, v) in streamed_hdr.metadata().as_ref().expect("metadata present") {
        ref_meta.insert(k.clone(), v.clone());
    }
    let streamed_tensors = streamed_st.tensors();
    let ref_views: Vec<(&str, TensorView<'_>)> = streamed_tensors
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let ref_bytes = serialize(ref_views, Some(ref_meta)).expect("reference serialize");
    let (_, ref_hdr) = SafeTensors::read_metadata(&ref_bytes).expect("read ref metadata");
    let ref_st = SafeTensors::deserialize(&ref_bytes).expect("deserialize ref");

    // Header byte length, 8-byte alignment, data payload section, and every tensor's data_offsets & bytes match 100%:
    let streamed_hlen = u64::from_le_bytes(streamed_bytes[..8].try_into().unwrap()) as usize;
    let ref_hlen = u64::from_le_bytes(ref_bytes[..8].try_into().unwrap()) as usize;
    assert!(streamed_hlen.is_multiple_of(8));
    assert_eq!(streamed_hlen, ref_hlen);
    assert_eq!(
        &streamed_bytes[8 + streamed_hlen..],
        &ref_bytes[8 + ref_hlen..],
        "2-pass streamed binary tensor payload must match safetensors::serialize byte-for-byte"
    );
    let s_meta_map: BTreeMap<_, _> = streamed_hdr
        .tensors()
        .into_iter()
        .map(|(k, v)| (k, (v.dtype, v.shape.clone(), v.data_offsets)))
        .collect();
    let r_meta_map: BTreeMap<_, _> = ref_hdr
        .tensors()
        .into_iter()
        .map(|(k, v)| (k, (v.dtype, v.shape.clone(), v.data_offsets)))
        .collect();
    assert_eq!(s_meta_map, r_meta_map);
    for (name, s_view) in streamed_st.tensors() {
        let r_view = ref_st.tensor(&name).expect("ref tensor");
        assert_eq!(s_view.dtype(), r_view.dtype());
        assert_eq!(s_view.shape(), r_view.shape());
        assert_eq!(s_view.data(), r_view.data());
    }
}
