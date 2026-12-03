//! Small deterministic Qwen3 snapshot and the prompt-to-twin lookup used by harvest workers.
use portia_arch::bpe_encoder::HfPlainBpeEncoder;
use portia_worlds_extra::category::{
    CategoryDomainKind, CategoryPartition, DiscourseTwinRecipe, LatentRootId,
    PrimaryCategoryRenderer, ReductionTwinRecipe, TwinTargetSide, generate_discourse_twin_pair,
    generate_reduction_twin_pair,
};
use safetensors::tensor::{Dtype, TensorView};
use std::{collections::HashMap, fs, path::Path};

pub const HARVEST_D: usize = 16;
pub const HARVEST_M: usize = 64;
const HARVEST_VOCAB: usize = 256;
const HARVEST_LAYERS: usize = 2;
const HARVEST_Q_HEADS: usize = 2;
const HARVEST_KV_HEADS: usize = 1;
const HARVEST_HEAD_DIM: usize = 8;

pub const NON_UNIT_NORM_WEIGHTS: [f64; HARVEST_D] = [
    1.25, 1.5, 1.75, 2.0, 0.75, 2.25, 1.125, 1.875, 1.375, 1.625, 2.5, 0.875, 1.4375, 1.9375,
    2.125, 1.3125,
];

pub struct Checkpoint {
    pub model: &'static str,
    pub tokenizer_config: &'static str,
}

fn encode_bf16(values: &[f64]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&value| half::bf16::from_f32(value as f32).to_le_bytes())
        .collect()
}

impl Checkpoint {
    pub fn write_metadata(&self, dir: &Path) {
        fs::create_dir_all(dir).expect("create harvest synthetic checkpoint dir");

        let cfg = serde_json::json!({
            "_name_or_path": self.model,
            "architectures": ["Qwen3ForCausalLM"],
            "attention_bias": false,
            "attention_dropout": 0.0,
            "bos_token_id": 2,
            "eos_token_id": 2,
            "head_dim": HARVEST_HEAD_DIM,
            "hidden_act": "silu",
            "hidden_size": HARVEST_D,
            "initializer_range": 0.02,
            "intermediate_size": HARVEST_M,
            "max_position_embeddings": 2048,
            "model_type": "qwen3",
            "num_hidden_layers": HARVEST_LAYERS,
            "num_attention_heads": HARVEST_Q_HEADS,
            "num_key_value_heads": HARVEST_KV_HEADS,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0,
            "tie_word_embeddings": true,
            "dtype": "bfloat16",
            "torch_dtype": "bfloat16",
            "vocab_size": HARVEST_VOCAB,
        });
        fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&cfg).expect("serialize config.json"),
        )
        .expect("write config.json");

        let mut vocab_map = serde_json::Map::new();
        let mut direct = [false; 256];
        direct[33..=126].fill(true);
        direct[161..=172].fill(true);
        direct[174..=255].fill(true);
        let mut extra = 0_u32;
        for (b, &is_direct) in direct.iter().enumerate() {
            let ch = if is_direct {
                char::from_u32(b as u32).expect("valid char")
            } else {
                let c = char::from_u32(256 + extra).expect("valid BMP char");
                extra += 1;
                c
            };
            vocab_map.insert(ch.to_string(), serde_json::json!(b));
        }
        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            },
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": true,
                "trim_offsets": true,
                "use_regex": true
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": true,
                "vocab": vocab_map,
                "merges": []
            }
        });
        fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_vec(&tok_json).expect("serialize tokenizer.json"),
        )
        .expect("write tokenizer.json");
        fs::write(dir.join("tokenizer_config.json"), self.tokenizer_config)
            .expect("write tokenizer_config.json");
    }

    pub fn write(&self, dir: &Path, final_norm: Option<&[f64; HARVEST_D]>) {
        self.write_metadata(dir);
        let embed: Vec<f64> = (0..HARVEST_VOCAB * HARVEST_D)
            .map(|i| (((i * 11 + 3) % 23) as f64 - 11.0) * 0.0625)
            .collect();
        let mut raw_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![(
            "model.embed_tokens.weight".to_string(),
            vec![HARVEST_VOCAB, HARVEST_D],
            encode_bf16(&embed),
        )];
        if let Some(norm) = final_norm {
            raw_tensors.push((
                "model.norm.weight".to_string(),
                vec![HARVEST_D],
                encode_bf16(norm),
            ));
        }

        let q_rows = HARVEST_Q_HEADS * HARVEST_HEAD_DIM;
        let kv_rows = HARVEST_KV_HEADS * HARVEST_HEAD_DIM;
        for l in 0..HARVEST_LAYERS {
            let pfx = format!("model.layers.{l}");
            for (suffix, width) in [
                ("input_layernorm", HARVEST_D),
                ("post_attention_layernorm", HARVEST_D),
                ("self_attn.q_norm", HARVEST_HEAD_DIM),
                ("self_attn.k_norm", HARVEST_HEAD_DIM),
            ] {
                raw_tensors.push((
                    format!("{pfx}.{suffix}.weight"),
                    vec![width],
                    encode_bf16(&vec![1.0; width]),
                ));
            }
            for (salt, (suffix, rows, cols)) in [
                ("self_attn.q_proj", q_rows, HARVEST_D),
                ("self_attn.k_proj", kv_rows, HARVEST_D),
                ("self_attn.v_proj", kv_rows, HARVEST_D),
                ("self_attn.o_proj", HARVEST_D, q_rows),
                ("mlp.gate_proj", HARVEST_M, HARVEST_D),
                ("mlp.up_proj", HARVEST_M, HARVEST_D),
                ("mlp.down_proj", HARVEST_D, HARVEST_M),
            ]
            .into_iter()
            .enumerate()
            {
                let values: Vec<_> = (0..rows * cols)
                    .map(|i| (((i * 7 + salt + 1 + l * 5) % 17) as f64 - 8.0) * 0.03125)
                    .collect();
                raw_tensors.push((
                    format!("{pfx}.{suffix}.weight"),
                    vec![rows, cols],
                    encode_bf16(&values),
                ));
            }
        }

        let views: Vec<(&str, TensorView<'_>)> = raw_tensors
            .iter()
            .map(|(name, shape, data)| {
                (
                    name.as_str(),
                    TensorView::new(Dtype::BF16, shape.clone(), data).expect("valid TensorView"),
                )
            })
            .collect();
        let meta = HashMap::from([("format".to_string(), "pt".to_string())]);
        fs::write(
            dir.join("model.safetensors"),
            safetensors::serialize(views, Some(meta)).expect("serialize model.safetensors"),
        )
        .expect("write model.safetensors");
    }
}

/// Precompute target vs lookalike prompt text & BPE token-ID keys for the requested harvest roots so mock workers deterministically distinguish target vs counterfactual twin
/// prompts across `Prefill`, `InspectBf16Forward`, and `GenerateDeflatedSiblings`.
pub fn twin_prompt_lookup(
    ckpt_dir: &Path,
    seed: u64,
    roots: usize,
    partitions: &[CategoryPartition],
    alternate_encoder: Option<&str>,
) -> serde_json::Value {
    let ckpt_enc = HfPlainBpeEncoder::from_model_or_cache(&ckpt_dir.to_string_lossy()).ok();
    let alternate_enc =
        alternate_encoder.and_then(|model| HfPlainBpeEncoder::from_model_or_cache(model).ok());
    let mut target_texts = Vec::new();
    let mut lookalike_texts = Vec::new();
    let mut target_tok_sigs = Vec::new();
    let mut lookalike_tok_sigs = Vec::new();

    for (partition, root_idx) in partitions
        .iter()
        .copied()
        .flat_map(|p| (0..roots).map(move |idx| (p, idx)))
    {
        let domain = if root_idx.is_multiple_of(2) {
            CategoryDomainKind::Discourse
        } else {
            CategoryDomainKind::Reduction
        };
        let step = root_idx / 2;
        let root_id = LatentRootId::new(partition, domain, seed, root_idx as u64);
        let pair = match domain {
            CategoryDomainKind::Discourse => {
                let recipe = DiscourseTwinRecipe::ALL[step % DiscourseTwinRecipe::ALL.len()];
                generate_discourse_twin_pair(root_id, recipe)
            }
            CategoryDomainKind::Reduction => {
                let recipe = ReductionTwinRecipe::ALL[step % ReductionTwinRecipe::ALL.len()];
                generate_reduction_twin_pair(root_id, recipe)
            }
        };
        let pick_right = matches!(pair.target_side(), Some(TwinTargetSide::Right));
        let (tgt_w, mut tgt_t, look_w, mut look_t) = if pick_right {
            (
                &pair.right,
                pair.right_tape.reset_for_replay(),
                &pair.left,
                pair.left_tape.reset_for_replay(),
            )
        } else {
            (
                &pair.left,
                pair.left_tape.reset_for_replay(),
                &pair.right,
                pair.right_tape.reset_for_replay(),
            )
        };
        let tgt_r = PrimaryCategoryRenderer
            .render_fit_or_dev_world(tgt_w, &mut tgt_t)
            .expect("render target world");
        let look_r = PrimaryCategoryRenderer
            .render_fit_or_dev_world(look_w, &mut look_t)
            .expect("render lookalike world");
        let tgt_fmt = tgt_r.user_prompt.clone();
        let look_fmt = look_r.user_prompt.clone();

        for enc in [&ckpt_enc, &alternate_enc].into_iter().flatten() {
            if let Ok(v) = enc.encode_checkpoint_wire(&tgt_fmt) {
                target_tok_sigs.push(serde_json::to_string(&v).expect("tok sig"));
            }
            if let Ok(v) = enc.encode_checkpoint_wire(&look_fmt) {
                lookalike_tok_sigs.push(serde_json::to_string(&v).expect("tok sig"));
            }
        }
        target_texts.push(tgt_fmt);
        lookalike_texts.push(look_fmt);
    }

    serde_json::json!({
        "target_texts": target_texts,
        "lookalike_texts": lookalike_texts,
        "target_tok_sigs": target_tok_sigs,
        "lookalike_tok_sigs": lookalike_tok_sigs,
    })
}
