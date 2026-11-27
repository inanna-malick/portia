use super::*;
use safetensors::tensor::{serialize_to_file, TensorView};
use serde_json::json;

fn write_tied_or_untied_vocab_ckpt(
    dir: &Path,
    tie: bool,
    embed_vals: &[f32],
    lm_head_vals: Option<&[f32]>,
) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&json!({
            "model_type": "qwen3",
            "hidden_size": 4,
            "intermediate_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "vocab_size": 4,
            "tie_word_embeddings": tie
        }))
        .unwrap(),
    )
    .unwrap();

    let enc = |xs: &[f32]| -> Vec<u8> {
        xs.iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect()
    };
    let embed_bytes = enc(embed_vals);
    let norm_bytes = enc(&[1.0; 4]);
    let head_bytes_opt = lm_head_vals.map(enc);

    let mut views = vec![
        (
            "model.embed_tokens.weight",
            TensorView::new(Dtype::BF16, vec![4, 4], &embed_bytes).unwrap(),
        ),
        (
            "model.norm.weight",
            TensorView::new(Dtype::BF16, vec![4], &norm_bytes).unwrap(),
        ),
    ];
    if let Some(ref hb) = head_bytes_opt {
        views.push((
            "lm_head.weight",
            TensorView::new(Dtype::BF16, vec![4, 4], hb).unwrap(),
        ));
    }
    serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
}

#[test]
fn tied_duplicate_lm_head_verifies_exact_byte_equality_and_rejects_divergence() {
    let tmp = tempfile::tempdir().unwrap();
    let base_vals: Vec<f32> = (0..16).map(|i| (i as f32) * 0.125).collect();

    // 1. `[control]` Tied checkpoint with identical `model.embed_tokens.weight` & `lm_head.weight` passes.
    let ok_dir = tmp.path().join("tied_equal");
    write_tied_or_untied_vocab_ckpt(&ok_dir, true, &base_vals, Some(&base_vals));
    let ok_cfg = Qwen35CheckpointConfig::from_checkpoint_dir(&ok_dir).unwrap();
    let ok_layout = resolve_checkpoint_layout(&ok_dir, &ok_cfg).unwrap();
    assert_eq!(
        ok_layout.output_head_binding,
        OutputHeadBinding::TiedToEmbed
    );
    assert!(load_safetensor_f64(&ok_dir, "lm_head.weight").is_ok());

    // 2. `[witness B2]` Tied checkpoint with 1-element / 1-byte divergence on `lm_head.weight` MUST fail closed.
    let mut div_vals = base_vals.clone();
    div_vals[9] += 0.25;
    let bad_dir = tmp.path().join("tied_divergent");
    write_tied_or_untied_vocab_ckpt(&bad_dir, true, &base_vals, Some(&div_vals));
    let bad_cfg = Qwen35CheckpointConfig::from_checkpoint_dir(&bad_dir).unwrap();
    let err = resolve_checkpoint_layout(&bad_dir, &bad_cfg).unwrap_err();
    assert!(err.to_string().contains("diverges"), "{err}");
    assert!(load_safetensor_f64(&bad_dir, "lm_head.weight").is_err());
    assert!(load_safetensor_f64(&bad_dir, "model.embed_tokens.weight").is_err());

    // 3. `[untied control]` Untied (`tie_word_embeddings: false`) allows distinct `embed_tokens` vs `lm_head`.
    let untied_dir = tmp.path().join("untied_distinct");
    write_tied_or_untied_vocab_ckpt(&untied_dir, false, &base_vals, Some(&div_vals));
    let untied_cfg = Qwen35CheckpointConfig::from_checkpoint_dir(&untied_dir).unwrap();
    let untied_layout = resolve_checkpoint_layout(&untied_dir, &untied_cfg).unwrap();
    assert_eq!(untied_layout.output_head_binding, OutputHeadBinding::Untied);
    assert_eq!(untied_layout.output_head_tensor_key, "lm_head.weight");
    let (_, loaded_head) = load_safetensor_f64(&untied_dir, "lm_head.weight").unwrap();
    let (_, loaded_emb) = load_safetensor_f64(&untied_dir, "model.embed_tokens.weight").unwrap();
    assert_ne!(loaded_head[9], loaded_emb[9]);
}
