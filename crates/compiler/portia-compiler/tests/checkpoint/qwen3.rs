//! Qwen3 checkpoint shared by the native replacement, guard, and export tests.
use half::bf16;
use portia_compiler::cartridge_compile::category_v2::CategoryNativeMlpBlockSpec;
use portia_compiler::ir::PlanTopologyWitness;
use portia_compiler::model_identity::compute_snapshot_compatibility_key;
use portia_compiler::QwenCheckpointConfig;
use portia_core::{
    CheckpointCompatibilityKey, ComputeDtype, LayerAttentionKind, QueryLayout,
    RmsNormWeightConvention,
};
use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
use serde_json::json;
use std::path::Path;

#[path = "qwen3_tokenizer.rs"]
mod tokenizer;

const VOCAB_SIZE: usize = 151_936;

pub fn topology(num_layers: usize, config_sha: &str, tokenizer_sha: &str) -> PlanTopologyWitness {
    PlanTopologyWitness {
        compatibility: CheckpointCompatibilityKey::new(
            "Qwen/Qwen3-4B-Base",
            config_sha,
            tokenizer_sha,
            ComputeDtype::Bfloat16,
            None,
        )
        .expect("valid Qwen3 compatibility key"),
        rmsnorm_convention: RmsNormWeightConvention::DirectWeight,
        query_layout: QueryLayout::Plain,
        layer_attention_kinds: vec![LayerAttentionKind::FullGqa; num_layers],
        tie_word_embeddings: true,
        passthrough_rotary_dim: 0,
    }
}

pub fn installed_topology(dir: &Path) -> PlanTopologyWitness {
    let compatibility = compute_snapshot_compatibility_key(
        dir,
        Some("Qwen/Qwen3-4B-Base"),
        ComputeDtype::Bfloat16,
        None,
    )
    .expect("checkpoint compatibility key");
    let config = QwenCheckpointConfig::from_checkpoint_dir(dir).expect("checkpoint config");
    PlanTopologyWitness::from_checkpoint_config(compatibility, &config)
}

pub enum Backbone<'a> {
    Zero,
    Seeded {
        embedding_rows: usize,
        embedding_step: f64,
        tool_open: &'a [f64],
    },
}

pub fn seeded_weight(index: usize, seed: usize) -> f64 {
    (((index * 13 + seed * 29 + 3) % 41) as f64 - 20.0) * 0.03125
}

fn encode(values: impl IntoIterator<Item = f64>) -> Vec<u8> {
    values
        .into_iter()
        .flat_map(|v| bf16::from_f64(v).to_bits().to_le_bytes())
        .collect()
}

impl Backbone<'_> {
    fn embeddings(&self, width: usize) -> Vec<u8> {
        let row_bytes = width * 2;
        let mut bytes = vec![0; VOCAB_SIZE * row_bytes];
        if let Self::Seeded {
            embedding_rows,
            embedding_step,
            tool_open,
        } = self
        {
            let mut set_row = |row: usize, values: Vec<u8>| {
                bytes[row * row_bytes..(row + 1) * row_bytes].copy_from_slice(&values);
            };
            for row in 0..*embedding_rows {
                set_row(
                    row,
                    encode((0..width).map(|col| (row + col + 1) as f64 * embedding_step)),
                );
            }
            set_row(151_657, encode(tool_open.iter().copied()));
            for row in [151_658, 151_665, 151_666] {
                set_row(row, encode(vec![-0.25; width]));
            }
            for row in 151_659..=151_664 {
                set_row(row, encode(vec![(row - 151_658) as f64 * 0.125; width]));
            }
        }
        bytes
    }

    fn attention(&self, len: usize, seed: usize) -> Vec<u8> {
        match self {
            Self::Zero => vec![0; len * 2],
            Self::Seeded { .. } => encode((0..len).map(|i| seeded_weight(i, seed))),
        }
    }
}

/// The shard and the capture both use the checkpoint's BF16 values. The down
/// projection is stored as [hidden, intermediate] and certified by slot column.
pub fn native_block(
    layer_idx: usize,
    norm: f64,
    max_allowed_ablation_delta_l2: f64,
    gate: Vec<Vec<f64>>,
    up: Vec<Vec<f64>>,
    down_cols: Vec<Vec<f64>>,
) -> CategoryNativeMlpBlockSpec {
    let width = gate[0].len();
    let quantize = |mut rows: Vec<Vec<f64>>| {
        for value in rows.iter_mut().flatten() {
            *value = bf16::from_f64(*value).to_f64();
        }
        rows
    };
    let w_down_cols = quantize(down_cols);
    let w_down_raw = (0..width)
        .map(|i| w_down_cols.iter().map(|col| col[i]).collect())
        .collect();
    CategoryNativeMlpBlockSpec {
        layer_idx,
        post_attn_norm_weight: vec![norm; width],
        w_gate: quantize(gate),
        w_up: quantize(up),
        w_down_cols,
        w_down_raw,
        max_allowed_ablation_delta_l2,
    }
}

pub fn write(dir: &Path, blocks: &[CategoryNativeMlpBlockSpec], backbone: Backbone<'_>) {
    let width = blocks[0].post_attn_norm_weight.len();
    let intermediate = blocks[0].w_gate.len();
    let head_dim = width / 2;
    let query_width = 2 * head_dim;
    std::fs::create_dir_all(dir).unwrap();
    let config = json!({
        "_name_or_path": "Qwen/Qwen3-4B-Base",
        "model_type": "qwen3",
        "hidden_size": width,
        "intermediate_size": intermediate,
        "num_hidden_layers": blocks.len(),
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": head_dim,
        "vocab_size": VOCAB_SIZE,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true,
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();
    tokenizer::write(dir);
    let norm =
        |block: &CategoryNativeMlpBlockSpec| encode(block.post_attn_norm_weight.iter().copied());
    let mut tensors = vec![
        (
            "model.embed_tokens.weight".into(),
            vec![VOCAB_SIZE, width],
            backbone.embeddings(width),
        ),
        ("model.norm.weight".into(), vec![width], norm(&blocks[0])),
    ];
    for (layer, block) in blocks.iter().enumerate() {
        assert_eq!(block.layer_idx, layer);
        let mut push = |name: &str, shape, bytes| {
            tensors.push((format!("model.layers.{layer}.{name}.weight"), shape, bytes));
        };
        for name in ["input_layernorm", "post_attention_layernorm"] {
            push(name, vec![width], norm(block));
        }
        for name in ["self_attn.q_norm", "self_attn.k_norm"] {
            push(name, vec![head_dim], encode(vec![1.0; head_dim]));
        }
        for (name, output, input, seed) in [
            ("self_attn.q_proj", query_width, width, 10),
            ("self_attn.k_proj", head_dim, width, 20),
            ("self_attn.v_proj", head_dim, width, 30),
            ("self_attn.o_proj", width, query_width, 40),
        ] {
            push(
                name,
                vec![output, input],
                backbone.attention(output * input, seed + layer),
            );
        }
        for (name, rows, cols, weights) in [
            ("mlp.gate_proj", intermediate, width, &block.w_gate),
            ("mlp.up_proj", intermediate, width, &block.w_up),
            ("mlp.down_proj", width, intermediate, &block.w_down_raw),
        ] {
            push(
                name,
                vec![rows, cols],
                encode(weights.iter().flatten().copied()),
            );
        }
    }
    let views = tensors.iter().map(|(name, shape, bytes)| {
        (
            name.as_str(),
            TensorView::new(Dtype::BF16, shape.clone(), bytes).unwrap(),
        )
    });
    serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
}
