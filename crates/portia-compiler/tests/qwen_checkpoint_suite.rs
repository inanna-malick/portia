//! Centralized Qwen3.5 `.safetensors` Checkpoint Reader, `bf16` Layer Evaluators,
//! & Pure-Rust Weight Geometry Extractor Verification Suite.

use half::bf16;
use portia_compiler::{
    apply_partial_rope_in_place, apply_qwen35_rmsnorm_1p_weight,
    extract_compiler_weight_geometry_from_checkpoint, extract_compiler_weight_geometry_with_options,
    find_latest_hf_snapshot, load_qwen35_gqa_eval_block, load_selective_bf16_rows,
    qwen35_rmsnorm_1p_scale, rms_norm_qwen35_1p, rotate_chordal_submerged,
    CheckpointGeometryOptions, LayerExtractionScope, Qwen35GatedDeltaNetLayer, Qwen35GqaEvalBlock,
};
use portia_compiler::numerics::{dot_f64, l2_norm, StateMatrix};
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_core::Mode;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn make_temp_checkpoint_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "portia_wave7_ckpt_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    dir
}

fn write_bf16_safetensors(path: &Path, tensors: &[(&str, Vec<usize>, Vec<f64>)]) {
    use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
    let encoded: Vec<(&str, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(name, shape, values)| {
            let mut buf = Vec::with_capacity(values.len() * 2);
            for &v in values {
                buf.extend_from_slice(&bf16::from_f64(v).to_bits().to_le_bytes());
            }
            (*name, shape.clone(), buf)
        })
        .collect();
    let views: Vec<(&str, TensorView<'_>)> = encoded
        .iter()
        .map(|(name, shape, buf)| (*name, TensorView::new(Dtype::BF16, shape.clone(), buf).unwrap()))
        .collect();
    serialize_to_file(views, None, path).expect("serialize bf16 safetensors");
}

#[test]
fn test_rmsnorm_1p_chordal_rotator_and_partial_rope_invariants() {
    let raw_w = vec![0.25, -0.5, 0.0, 1.0];
    assert_eq!(qwen35_rmsnorm_1p_scale(&raw_w), vec![1.25, 0.5, 1.0, 2.0]);
    let vec = vec![2.0, 4.0, -3.0, 1.5];
    assert_eq!(
        apply_qwen35_rmsnorm_1p_weight(&vec, &raw_w),
        vec![2.5, 2.0, -3.0, 3.0]
    );
    let normed = rms_norm_qwen35_1p(&vec, &raw_w, 1e-6);
    assert!(normed.iter().all(|v| v.is_finite()));

    let q_mat = StateMatrix::from_rows("q", &[vec![1.0, 0.0, 0.0, 0.0]]).expect("q");
    let q_sub = OrthonormalSubspace::from_row_space_svd("q", &q_mat, 1e-8, 1).expect("svd");
    let h = vec![0.4, 1.2, -0.8, 0.6];
    let dir = vec![0.9, -0.3, 0.5, 1.1];
    let (h_rot, delta_tan) = rotate_chordal_submerged(&h, &dir, 0.35, Some(&q_sub));
    assert!((l2_norm(&h_rot) - l2_norm(&h)).abs() < 1e-12);
    assert!(dot_f64(&delta_tan, q_sub.basis_col(0)).abs() < 1e-12);

    let mut rope_v = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let orig_norm = l2_norm(&rope_v);
    apply_partial_rope_in_place(&mut rope_v, 4, 7, 10_000_000.0);
    assert!((l2_norm(&rope_v) - orig_norm).abs() < 1e-12);
    assert_eq!(&rope_v[4..6], &[5.0, 6.0], "tail past rotary_dim stays untouched");
}

#[test]
fn test_synthetic_untied_sharded_checkpoint_geometry_and_evaluators() {
    let dir = make_temp_checkpoint_dir("untied");
    let d = 8usize;
    let m = 12usize;
    let vocab = 16usize;
    let cfg = json!({
        "model_type": "qwen3_5",
        "text_config": {
            "hidden_size": d,
            "intermediate_size": m,
            "num_hidden_layers": 4,
            "vocab_size": vocab,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "tie_word_embeddings": false,
            "rope_parameters": { "rope_theta": 10000000.0, "partial_rotary_factor": 0.5 },
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
        }
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

    let det = |len: usize, seed: usize, scale: f64| -> Vec<f64> {
        (0..len)
            .map(|i| ((((i * 17 + seed * 31 + 5) % 53) as f64) - 26.0) * scale)
            .collect()
    };
    let emb = det(vocab * d, 1, 0.05);
    let lm_head = det(vocab * d, 9, 0.08);
    let mut tensors: Vec<(&str, Vec<usize>, Vec<f64>)> = vec![
        ("model.language_model.norm.weight", vec![d], vec![0.125; d]),
        ("model.language_model.embed_tokens.weight", vec![vocab, d], emb.clone()),
        ("lm_head.weight", vec![vocab, d], lm_head.clone()),
        // Layer 1 & 2: DeltaNet (2 heads, dk=2, dv=2 -> conv_dim=12, z_dim=4)
        ("model.language_model.layers.1.input_layernorm.weight", vec![d], vec![0.0; d]),
        ("model.language_model.layers.1.linear_attn.in_proj_qkv.weight", vec![12, d], det(12 * d, 2, 0.04)),
        ("model.language_model.layers.1.linear_attn.conv1d.weight", vec![12, 1, 4], det(48, 3, 0.05)),
        ("model.language_model.layers.1.linear_attn.in_proj_z.weight", vec![4, d], det(4 * d, 4, 0.04)),
        ("model.language_model.layers.1.linear_attn.in_proj_a.weight", vec![2, d], det(2 * d, 5, 0.05)),
        ("model.language_model.layers.1.linear_attn.in_proj_b.weight", vec![2, d], det(2 * d, 6, 0.05)),
        ("model.language_model.layers.1.linear_attn.A_log", vec![2], vec![0.5, 1.2]),
        ("model.language_model.layers.1.linear_attn.dt_bias", vec![2], vec![-0.2, 0.3]),
        ("model.language_model.layers.1.linear_attn.norm.weight", vec![2], vec![1.0, 1.0]),
        ("model.language_model.layers.1.linear_attn.out_proj.weight", vec![d, 4], det(d * 4, 7, 0.04)),
        ("model.language_model.layers.2.input_layernorm.weight", vec![d], vec![0.05; d]),
        ("model.language_model.layers.2.post_attention_layernorm.weight", vec![d], vec![0.375; d]),
        ("model.language_model.layers.2.linear_attn.in_proj_a.weight", vec![2, d], det(2 * d, 8, 0.05)),
        ("model.language_model.layers.2.linear_attn.in_proj_b.weight", vec![2, d], det(2 * d, 10, 0.05)),
        ("model.language_model.layers.2.linear_attn.in_proj_z.weight", vec![4, d], det(4 * d, 11, 0.04)),
        ("model.language_model.layers.2.linear_attn.A_log", vec![2], vec![0.4, 0.9]),
        ("model.language_model.layers.2.linear_attn.dt_bias", vec![2], vec![0.1, -0.1]),
        // Layer 3: GQA (n_q=2, n_kv=1, hd=4 -> q_proj=[16, d], k/v=[4, d], o=[d, 8]) + downstream MLP
        ("model.language_model.layers.3.input_layernorm.weight", vec![d], vec![0.1; d]),
        ("model.language_model.layers.3.self_attn.q_norm.weight", vec![4], vec![0.0; 4]),
        ("model.language_model.layers.3.self_attn.k_norm.weight", vec![4], vec![0.0; 4]),
        ("model.language_model.layers.3.self_attn.q_proj.weight", vec![16, d], det(16 * d, 12, 0.05)),
        ("model.language_model.layers.3.self_attn.k_proj.weight", vec![4, d], det(4 * d, 13, 0.05)),
        ("model.language_model.layers.3.self_attn.v_proj.weight", vec![4, d], det(4 * d, 14, 0.05)),
        ("model.language_model.layers.3.self_attn.o_proj.weight", vec![d, 8], det(d * 8, 15, 0.05)),
        ("model.language_model.layers.3.post_attention_layernorm.weight", vec![d], vec![0.25; d]),
        ("model.language_model.layers.3.mlp.gate_proj.weight", vec![m, d], det(m * d, 16, 0.06)),
        ("model.language_model.layers.3.mlp.up_proj.weight", vec![m, d], det(m * d, 17, 0.06)),
        ("model.language_model.layers.3.mlp.down_proj.weight", vec![d, m], det(d * m, 18, 0.06)),
    ];
    write_bf16_safetensors(&dir.join("shard_a.safetensors"), &tensors.drain(..3).collect::<Vec<_>>());
    write_bf16_safetensors(&dir.join("shard_b.safetensors"), &tensors);
    let mut weight_map = BTreeMap::new();
    for k in [
        "model.language_model.norm.weight",
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
    ] {
        weight_map.insert(k, "shard_a.safetensors");
    }
    for (k, _, _) in &tensors {
        weight_map.insert(*k, "shard_b.safetensors");
    }
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({ "weight_map": weight_map })).unwrap(),
    )
    .unwrap();

    // Verify untied lm_head vs embed_tokens separation + OOB row fail-closed
    let wu_row3 = load_selective_bf16_rows(&dir, "lm_head.weight", &[3]).unwrap();
    let emb_row3 = load_selective_bf16_rows(&dir, "model.language_model.embed_tokens.weight", &[3]).unwrap();
    assert_ne!(wu_row3[&3], emb_row3[&3], "untied lm_head and embed_tokens must not alias");
    assert!(load_selective_bf16_rows(&dir, "lm_head.weight", &[99]).is_err());

    assert_eq!(CheckpointGeometryOptions::new(None, &[]).wu_top_k, 96);
    let default_geom = extract_compiler_weight_geometry_from_checkpoint(&dir, None, &[2, 5, 9]).unwrap();
    assert_eq!(default_geom.target_post_attention_layernorm_weight, vec![0.375; d]);
    let mut spec_geom =
        portia_compiler::cartridge_compile::CompilerWeightGeometrySpec::from_extracted(&default_geom);
    assert_eq!(spec_geom.target_post_attention_layernorm_weight, vec![0.375; d]);
    let taken = spec_geom.take_safetensors_matrices();
    assert!(!taken.contains_key("geometry.target_post_attention_layernorm_weight"));
    assert_eq!(spec_geom.target_post_attention_layernorm_weight, vec![0.375; d]);
    let spec_json = serde_json::to_string(&spec_geom).unwrap();
    assert!(spec_json.len() < 35_000);
    assert!(spec_json.contains("\"target_post_attention_layernorm_weight\""));
    assert!(
        default_geom.gqa_layers.is_empty() && default_geom.deltanet_layers.is_empty(),
        "default CheckpointGeometryOptions::new must use LayerExtractionScope::None"
    );
    let explicit_geom = extract_compiler_weight_geometry_with_options(
        &dir,
        &CheckpointGeometryOptions::new(None, &[2, 5, 9]).with_explicit_layers([3], [2]),
    )
    .unwrap();
    assert_eq!(explicit_geom.gqa_layers.keys().copied().collect::<Vec<_>>(), vec![3]);
    assert_eq!(explicit_geom.deltanet_layers.keys().copied().collect::<Vec<_>>(), vec![2]);

    let geom = extract_compiler_weight_geometry_with_options(
        &dir,
        &CheckpointGeometryOptions::new(None, &[2, 5, 9]).with_all_schedule_layers(),
    )
    .unwrap();
    assert_eq!(geom.d_model, d);
    assert_eq!(geom.base_intermediate_size, m);
    assert_eq!(geom.num_hidden_layers, 4);
    assert_eq!(geom.resolved_router_layer, 2);
    assert_eq!(geom.named_token_unembeddings["5"], wu_row3.get(&5).cloned().unwrap_or_else(|| {
        load_selective_bf16_rows(&dir, "lm_head.weight", &[5]).unwrap()[&5].clone()
    }));
    assert!(geom.downstream_mlp.is_some());
    assert!(geom.downstream_anti_echo_slice.is_some());
    assert_eq!(geom.gqa_layers.keys().copied().collect::<Vec<_>>(), vec![3]);
    assert_eq!(geom.deltanet_layers.keys().copied().collect::<Vec<_>>(), vec![1, 2]);
    let tables = geom.to_model_geometry_tables("synth-qwen35", 8);
    assert_eq!(tables.downstream_mlps.len(), 1);

    // Evaluate hoisted Qwen35GatedDeltaNetLayer & Qwen35GqaEvalBlock on synthetic shard
    let dn1 = Qwen35GatedDeltaNetLayer::load_from_safetensors(&dir, 1).unwrap();
    let mut state = dn1.zero_state();
    let dn_out = dn1.step_token(&mut state, &[0.2; 8]).unwrap();
    assert_eq!(dn_out.len(), d);
    assert_eq!(dn1.gate_layer_view().num_heads(), 2);

    let gqa3 = Qwen35GqaEvalBlock::load_from_safetensors(&dir, 3, 0.5, 10_000_000.0).unwrap();
    let (copy_h, _dist_h, _) = gqa3.discover_ov_copy_and_distractor_heads(1, 1);
    let fwd = gqa3.eval_multi_candidate_forward(
        &[0.3; 8],
        4,
        &[(1, vec![0.1; 8]), (2, vec![-0.2; 8])],
        &copy_h,
        &[&wu_row3[&3]],
    );
    assert_eq!(fwd.candidate_logits.len(), 1);
    assert!((fwd.mean_all_head_attn.iter().sum::<f64>() - 1.0).abs() < 1e-12);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_real_cached_qwen35_08b_base_checkpoint_geometry_and_layer_evaluators() {
    let Some(snap) = find_latest_hf_snapshot("Qwen/Qwen3.5-0.8B-Base") else {
        eprintln!("skipping real Qwen3.5-0.8B-Base test: snapshot not cached locally");
        return;
    };
    if !snap.join("config.json").exists() {
        return;
    }

    let lean_geom = extract_compiler_weight_geometry_from_checkpoint(&snap, None, &[4463, 63373])
        .expect("extract lean Qwen3.5-0.8B-Base readout geometry");
    assert_eq!(CheckpointGeometryOptions::new(None, &[]).gqa_layers, LayerExtractionScope::None);
    assert!(lean_geom.gqa_layers.is_empty());
    assert!(lean_geom.deltanet_layers.is_empty());

    let geom = extract_compiler_weight_geometry_with_options(
        &snap,
        &CheckpointGeometryOptions::new(None, &[4463, 63373]).with_all_schedule_layers(),
    )
    .expect("extract full Qwen3.5-0.8B-Base schedule geometry");
    assert_eq!(geom.d_model, 1024);
    assert_eq!(geom.base_intermediate_size, 3584);
    assert_eq!(geom.num_hidden_layers, 24);
    assert_eq!(geom.resolved_router_layer, 22);
    assert_eq!(geom.vocab_rows, 248_320);
    assert_eq!(geom.tokenizer_len, 248_077);
    assert!(geom.mean_natural_token_norm > 0.1 && geom.mean_natural_token_norm.is_finite());
    assert_eq!(geom.target_post_attention_layernorm_weight.len(), 1024);
    assert_eq!(geom.w_u_top_basis.rank(), 96);
    assert_eq!(geom.vocab_top_k_eigvecs.len(), 96);
    for mode in Mode::ALL {
        let tid_key = mode.qwen35_first_token_id().to_string();
        let dbg_key = format!("{mode:?}");
        assert_eq!(geom.named_token_unembeddings[&tid_key].len(), 1024);
        assert_eq!(geom.named_token_unembeddings[&dbg_key], geom.named_token_unembeddings[&tid_key]);
    }
    assert_eq!(geom.named_token_unembeddings["4463"].len(), 1024);
    assert_eq!(geom.named_token_unembeddings["63373"].len(), 1024);
    assert!(geom.downstream_mlp.is_some());
    assert!(geom.downstream_anti_echo_slice.is_some());
    assert_eq!(
        geom.gqa_layers.keys().copied().collect::<Vec<_>>(),
        vec![3, 7, 11, 15, 19, 23]
    );
    assert_eq!(geom.deltanet_layers.len(), 17);

    let gqa15 = load_qwen35_gqa_eval_block(&snap, 15, 1024, 8, 2, 10_000_000.0)
        .expect("load real L15 Qwen35GqaEvalBlock");
    let (copy_heads, _, _) = gqa15.discover_ov_copy_and_distractor_heads(2, 2);
    let fwd = gqa15.eval_multi_candidate_forward(
        &vec![0.02; 1024],
        8,
        &[(2, vec![0.01; 1024]), (5, vec![-0.01; 1024])],
        &copy_heads,
        &[&geom.named_token_unembeddings["4463"], &geom.named_token_unembeddings["63373"]],
    );
    assert_eq!(fwd.candidate_logits.len(), 2);
    assert!(fwd.candidate_logits.iter().all(|x| x.is_finite()));

    let dn18 = Qwen35GatedDeltaNetLayer::load_from_safetensors(&snap, 18)
        .expect("load real L18 Qwen35GatedDeltaNetLayer");
    let mut state = dn18.zero_state();
    let y18 = dn18.step_token(&mut state, &vec![0.01; 1024]).expect("step L18");
    assert_eq!(y18.len(), 1024);
    assert!(y18.iter().all(|x| x.is_finite()));
}
