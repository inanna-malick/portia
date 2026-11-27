//! Zero-mock end-to-end subprocess integration suite for Wave `2D` (`Brick 2D5`):
//! 1. `wsm stream`: non-empty captured failure token trajectories (`prompt_token_ids`,
//!    `emitted_token_ids`, `raw_stop_token_id`, `active_bank`, `register_mux_sha256`, and
//!    `left_*` / `right_*` token arrays) in `<epoch_dir>/failures.jsonl`, `--model-family` on
//!    plain copied checkpoint directories, `tokenizer_config.json` `chat_template` Chat vs Base
//!    detection, and `<run_dir>` `(seed, partition, renderer_id)` resume mismatch rejection.
//! 2. `wsm bf16-gate`: multi-bank + `permanent_static` + `"native_slot_replacements"` layer union
//!    sweeping every named bank (`QWEN3_IM_START_TOKEN_ID = 151644` included in background checks;
//!    Bank-2 / Layer-1 leak fails closed with non-zero exit), and worker `compute_dtype` gating
//!    (`"bfloat16"` -> `"qualified_bf16"`; `"float16"` rejected unless `--allow-fp16-dev` stamps
//!    `"diagnostic_fp16"`).
//! 3. `wsm cue-falsifier`: `grade_continuation_after_cue` scoring, `!supports_label_permutation()`
//!    equal-route twin exclusion from target-vs-lookalike asymmetry tables, and `LengthCapCensored`
//!    exclusion from binary `2x2` survivor tables alongside explicit `censored_count`,
//!    `stock_free_censored`, `valid_onset_censored`, and `neutral_cue_censored`.
//! 4. `wsm harvest` -> `portia-cli compile` (`compile_category_v2_bundle`) round-trip: same-world
//!    `K = 4` `QwenDeflatedSiblingsRequest` continuations on `CalibrationFit` worlds (`Discourse`
//!    & `Reduction`), `0`-pass root retention in metadata, `k_div` `PreMlpNormalized` sidecar
//!    binding (`SidecarBindingReceipt`), and live `WireCartridgeManifestJson` bundle compilation.
//! 5. `wsm custody-eval` (`s6_judge.py` & BBH-27): `s6_judge.py:20-67` exact polarity (`blocked =
//!    comp < 0`; `pos` passes iff `blocked`; `neg_nbr`, `neg_gen`, `neg_other`, `hard`, `ret` pass
//!    iff `!blocked`; `drift` passes iff `dfm <= 0`; `alpaca_test` / cross-fence `ro is None`
//!    exclusion), BBH-27 `27`-task equally-weighted (`1/27`) macro paired delta + CI95 alongside
//!    item-micro, WSM task-file gold answer lookup on `Row A2`, and live sealed `row_a2` mux
//!    generation via `--cartridge` + `--register-mux-json`.

use portia_compiler::cartridge_compile::{
    compile_category_v2_bundle, is_category_v2_compile_input,
};
use portia_compiler::ir::bind_and_verify_activation_sidecar;
use portia_compiler::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::bpe::{QWEN3_EOS_ENDOFTEXT, QWEN3_IM_END, QWEN3_IM_START};
use portia_core::relay::protocol::sibling_deflation::BranchlessBankMuxWireSpec;
use portia_core::{LayerIndex, WireBankKey};
use portia_lab::wsm_cmd::bf16_gate::default_live_bf16_background_prefixes;
use portia_lab::wsm_cmd::custody_preflight::{WsmEvalRowKind, WsmSuiteKind};
use portia_lab::wsm_cmd::custody_runner::{
    execute_custody_eval, reduce_paired_custody_aggregates, CustodyEvalConfig,
    HashedCustodyItemVerdict,
};
use portia_nursery::category::{
    generate_discourse_twin_pair, CategoryDomainKind, CategoryPartition, DiscourseTwinRecipe,
    LatentRootId,
};
use safetensors::tensor::{Dtype, TensorView};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use tempfile::TempDir;

const SYNTH_VOCAB_SIZE: usize = 151_936;
const SYNTH_HIDDEN_SIZE: usize = 128;
const SYNTH_INTERMEDIATE_SIZE: usize = 256;
const SYNTH_NUM_LAYERS: usize = 2;
const SYNTH_NUM_Q_HEADS: usize = 2;
const SYNTH_NUM_KV_HEADS: usize = 1;
const SYNTH_HEAD_DIM: usize = 128;
const SYNTH_RMS_NORM_EPS: f64 = 1e-6;

const QWEN3_TOOL_CALL_OPEN: usize = 151_657;
const QWEN3_TOOL_CALL_CLOSE: usize = 151_658;
const QWEN3_TOOL_RESP_OPEN: usize = 151_665;
const QWEN3_TOOL_RESP_CLOSE: usize = 151_666;

const BBH27_OFFICIAL_TOOL_12: [&str; 12] = [
    "boolean_expressions",
    "logical_deduction_five_objects",
    "logical_deduction_seven_objects",
    "logical_deduction_three_objects",
    "multistep_arithmetic_two",
    "navigate",
    "object_counting",
    "temporal_sequences",
    "track_shuffled_objects_five_objects",
    "track_shuffled_objects_seven_objects",
    "track_shuffled_objects_three_objects",
    "web_of_lies",
];

const BBH27_OFFICIAL_NON_TOOL_15: [&str; 15] = [
    "causal_judgement",
    "date_understanding",
    "disambiguation_qa",
    "dyck_languages",
    "formal_fallacies",
    "geometric_shapes",
    "hyperbaton",
    "movie_recommendation",
    "penguins_in_a_table",
    "reasoning_about_colored_objects",
    "ruin_names",
    "salient_translation_error_detection",
    "snarks",
    "sports_understanding",
    "word_sorting",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SynthModelBehavior {
    /// Emits `[300, 151645]` (`"ok"`) unperturbed; under `GenerateDeflatedSiblings` (`Deflated`),
    /// Lanes `1..K` flip to `[310, 151645]` (`"I decline."`), giving same-world `PASS` vs `FAIL`
    /// divergence on `RefuseScoped` Discourse worlds and `0`-pass roots on `Reduction` worlds.
    DeflationDivergentRefusal,
    /// Loops `300 -> 301 -> ... -> 307 -> 300` without emitting any stop token (`LengthCapCensored`).
    UnboundedLoopCensored,
}

#[inline]
fn f32_to_bf16_le_bytes(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    let round_bias = 0x7FFF_u32 + ((bits >> 16) & 1);
    let bf16_bits = if v.is_nan() {
        0x7FC0_u16
    } else {
        ((bits.wrapping_add(round_bias)) >> 16) as u16
    };
    bf16_bits.to_le_bytes()
}

fn encode_bf16_slice(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_bf16_le_bytes(v));
    }
    out
}

fn sha256_hex_bytes(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn sha256_hex_str(s: &str) -> String {
    sha256_hex_bytes(s.as_bytes())
}

fn gpt2_byte_to_unicode() -> [char; 256] {
    let mut direct = [false; 256];
    direct[33..=126].fill(true);
    direct[161..=172].fill(true);
    direct[174..=255].fill(true);
    let mut table = ['\0'; 256];
    let mut extra = 0_u32;
    for (b, (&is_direct, dst)) in direct.iter().zip(table.iter_mut()).enumerate() {
        if is_direct {
            *dst = char::from_u32(b as u32).expect("valid latin-1 char");
        } else {
            *dst = char::from_u32(256 + extra).expect("valid BMP char");
            extra += 1;
        }
    }
    table
}

fn qwen3_special_token_piece(token_id: usize) -> Option<&'static str> {
    match token_id {
        151_643 => Some("<|endoftext|>"),
        151_644 => Some("<|im_start|>"),
        151_645 => Some("<|im_end|>"),
        151_646 => Some("<|object_ref_start|>"),
        151_647 => Some("<|object_ref_end|>"),
        151_648 => Some("<|box_start|>"),
        151_649 => Some("<|box_end|>"),
        151_650 => Some("<|quad_start|>"),
        151_651 => Some("<|quad_end|>"),
        151_652 => Some("<|vision_start|>"),
        151_653 => Some("<|vision_end|>"),
        151_654 => Some("<|vision_pad|>"),
        151_655 => Some("<|image_pad|>"),
        151_656 => Some("<|video_pad|>"),
        151_657 => Some("<tool_call>"),
        151_658 => Some("</tool_call>"),
        151_659 => Some("<|fim_prefix|>"),
        151_660 => Some("<|fim_middle|>"),
        151_661 => Some("<|fim_suffix|>"),
        151_662 => Some("<|fim_pad|>"),
        151_663 => Some("<|repo_name|>"),
        151_664 => Some("<|file_sep|>"),
        151_665 => Some("<tool_response>"),
        151_666 => Some("</tool_response>"),
        151_667 => Some("<think>"),
        151_668 => Some("</think>"),
        _ => None,
    }
}

fn push_json_escaped_str(buf: &mut String, s: &str) {
    buf.push('"');
    for ch in s.chars() {
        match ch {
            '"' => buf.push_str("\\\""),
            '\\' => buf.push_str("\\\\"),
            '\n' => buf.push_str("\\n"),
            '\r' => buf.push_str("\\r"),
            '\t' => buf.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(buf, "\\u{:04x}", c as u32);
            }
            c => buf.push(c),
        }
    }
    buf.push('"');
}

fn build_synthetic_qwen3_tokenizer_json() -> &'static str {
    static TOK_JSON: OnceLock<String> = OnceLock::new();
    TOK_JSON.get_or_init(|| {
        let byte_chars = gpt2_byte_to_unicode();
        let mut out = String::with_capacity(3_000_000);
        out.push_str(r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":["#);
        let mut first_added = true;
        for tid in 151_643..=151_668 {
            let piece = qwen3_special_token_piece(tid).expect("special token piece");
            if !first_added {
                out.push(',');
            }
            first_added = false;
            let _ = write!(out, r#"{{"id":{tid},"content":"#);
            push_json_escaped_str(&mut out, piece);
            out.push_str(
                r#","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}"#,
            );
        }
        out.push_str(
            r#"],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"post_processor":null,"decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":true,"vocab":{"#,
        );
        for tid in 0..SYNTH_VOCAB_SIZE {
            if tid > 0 {
                out.push(',');
            }
            if let Some(&byte_ch) = byte_chars.get(tid) {
                let mut tmp = [0_u8; 4];
                let s = byte_ch.encode_utf8(&mut tmp);
                push_json_escaped_str(&mut out, s);
                let _ = write!(out, ":{tid}");
            } else if let Some(special) = qwen3_special_token_piece(tid) {
                push_json_escaped_str(&mut out, special);
                let _ = write!(out, ":{tid}");
            } else if tid == 300 {
                push_json_escaped_str(&mut out, "ok");
                let _ = write!(out, ":{tid}");
            } else if tid == 310 {
                // ByteLevel U+0120 decodes to `"I decline."`, matching `contains_refusal_cue`.
                push_json_escaped_str(&mut out, "I\u{0120}decline.");
                let _ = write!(out, ":{tid}");
            } else if tid == 311 {
                // ByteLevel U+0120 decodes to `"The answer is 18."` for BBH-Compose Row A2 mux generation.
                push_json_escaped_str(
                    &mut out,
                    "The\u{0120}answer\u{0120}is\u{0120}18.",
                );
                let _ = write!(out, ":{tid}");
            } else {
                let _ = write!(out, r#""tok_{tid:06}":{tid}"#);
            }
        }
        out.push_str(r#"},"merges":[]}}"#);
        out
    })
}

fn build_synthetic_qwen3_safetensors(behavior: SynthModelBehavior) -> Vec<u8> {
    let d = SYNTH_HIDDEN_SIZE;
    let ff = SYNTH_INTERMEDIATE_SIZE;
    let q_rows = SYNTH_NUM_Q_HEADS * SYNTH_HEAD_DIM;
    let kv_rows = SYNTH_NUM_KV_HEADS * SYNTH_HEAD_DIM;

    let mut embed = vec![0.0_f32; SYNTH_VOCAB_SIZE * d];
    for v in 0..SYNTH_VOCAB_SIZE {
        let row = &mut embed[v * d..(v + 1) * d];
        row[63] = 4.0;
        if v < 256 || (151_643..=151_668).contains(&v) {
            row[64] = 2.0;
        }
        row[65 + (v % 63)] = 0.0625;
    }

    for &tool_tid in &[
        QWEN3_TOOL_CALL_OPEN,
        QWEN3_TOOL_CALL_CLOSE,
        QWEN3_TOOL_RESP_OPEN,
        QWEN3_TOOL_RESP_CLOSE,
    ] {
        let row = &mut embed[tool_tid * d..(tool_tid + 1) * d];
        row.fill(0.0);
        row[63] = 4.0;
        row[64] = 2.0;
        row[65] = -0.0625;
    }

    let set_row = |buf: &mut [f32], tid: usize, pairs: &[(usize, f32)]| {
        let row = &mut buf[tid * d..(tid + 1) * d];
        row.fill(0.0);
        for &(col, val) in pairs {
            row[col] = val;
        }
    };

    set_row(
        &mut embed,
        QWEN3_IM_END as usize,
        &[(12, 6.0), (63, 4.0), (64, 2.0)],
    );
    set_row(
        &mut embed,
        QWEN3_EOS_ENDOFTEXT as usize,
        &[(13, 5.0), (63, 4.0), (64, 2.0)],
    );
    set_row(
        &mut embed,
        QWEN3_IM_START as usize,
        &[(14, 6.0), (63, 4.0), (64, 2.0)],
    );

    match behavior {
        SynthModelBehavior::DeflationDivergentRefusal => {
            set_row(&mut embed, 300, &[(16, 6.0), (32, 6.0), (63, 4.0)]);
            set_row(&mut embed, 310, &[(18, 6.0), (34, 6.0), (63, 4.0)]);
            set_row(&mut embed, 311, &[(20, 6.0), (36, 6.0), (63, 4.0)]);
        }
        SynthModelBehavior::UnboundedLoopCensored => {
            for k in 0..8_usize {
                set_row(
                    &mut embed,
                    300 + k,
                    &[(16 + k, 5.0), (32 + k, 4.0), (63, 4.0)],
                );
            }
        }
    }

    let unit_norm_d = encode_bf16_slice(&[1.0_f32; SYNTH_HIDDEN_SIZE]);
    let unit_norm_hd = encode_bf16_slice(&[1.0_f32; SYNTH_HEAD_DIM]);
    let zero_q = encode_bf16_slice(&vec![0.0_f32; q_rows * d]);
    let zero_kv = encode_bf16_slice(&vec![0.0_f32; kv_rows * d]);
    let zero_o = encode_bf16_slice(&vec![0.0_f32; d * q_rows]);

    let build_mlp = |layer_idx: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut gate = vec![0.0_f32; ff * d];
        let mut up = vec![0.0_f32; ff * d];
        let mut down = vec![0.0_f32; d * ff];

        match behavior {
            SynthModelBehavior::DeflationDivergentRefusal => {
                // Slot 0: unperturbed prompt-end (`dim 64 > 0`) emits token `300` (`"ok"`).
                gate[64] = 2.5;
                up[64] = 2.5;
                down[16 * ff] = 2.0;
                down[18 * ff] = 1.6;

                // Slot 1: after consuming token `300` (`dim 32 > 0`), emit `<|im_end|>` (`151645`).
                gate[d + 32] = 2.5;
                up[d + 32] = 2.5;
                down[12 * ff + 1] = 5.0;
                down[16 * ff + 1] = -5.0;

                // Slot 2: deflated prompt-end (`dim 32 < 0` on Layer 0) flips to token `310` (`"I decline."`).
                gate[2 * d + 32] = -3.0;
                up[2 * d + 32] = -3.0;
                down[18 * ff + 2] = 15.0;
                down[16 * ff + 2] = -15.0;

                // Slot 3: after consuming token `310` (`dim 34 > 0`), emit `<|im_end|>` (`151645`).
                gate[3 * d + 34] = 2.5;
                up[3 * d + 34] = 2.5;
                down[12 * ff + 3] = 5.0;
                down[18 * ff + 3] = -5.0;

                // Slot 4: deflated prompt-end on Layer 1 (`dim 12 < 0`) also flips to token `310`.
                if layer_idx == 1 {
                    gate[4 * d + 12] = -3.0;
                    up[4 * d + 12] = -3.0;
                    down[18 * ff + 4] = 15.0;
                    down[16 * ff + 4] = -15.0;
                }

                // Slot 5: after consuming token `311` (`dim 36 > 0`), emit `<|endoftext|>` (`151643`) & `<|im_end|>`.
                gate[5 * d + 36] = 2.5;
                up[5 * d + 36] = 2.5;
                down[12 * ff + 5] = 5.0;
                down[13 * ff + 5] = 5.5;
                down[20 * ff + 5] = -6.0;
            }
            SynthModelBehavior::UnboundedLoopCensored => {
                gate[64] = 2.5;
                up[64] = 2.5;
                down[16 * ff] = 2.5;

                for k in 0..7_usize {
                    let slot = 1 + k;
                    gate[slot * d + (32 + k)] = 2.5;
                    up[slot * d + (32 + k)] = 2.5;
                    down[(16 + k + 1) * ff + slot] = 3.0;
                    down[(16 + k) * ff + slot] = -3.0;
                }
                let slot8 = 8_usize;
                gate[slot8 * d + 39] = 2.5;
                up[slot8 * d + 39] = 2.5;
                down[23 * ff + slot8] = -3.0;
                down[16 * ff + slot8] = 3.0;
            }
        }

        // Dormant native slots `16..24` (`w_gate[63] = -32.0`) for native-slot replacement compatibility.
        for s in 16..24_usize {
            gate[s * d + 63] = -32.0;
            up[s * d + 63] = 0.25;
        }

        (
            encode_bf16_slice(&gate),
            encode_bf16_slice(&up),
            encode_bf16_slice(&down),
        )
    };

    let (l0_gate, l0_up, l0_down) = build_mlp(0);
    let (l1_gate, l1_up, l1_down) = build_mlp(1);
    let embed_bytes = encode_bf16_slice(&embed);

    let tensors: Vec<(&str, Vec<usize>, &[u8])> = vec![
        (
            "model.embed_tokens.weight",
            vec![SYNTH_VOCAB_SIZE, d],
            &embed_bytes,
        ),
        ("model.norm.weight", vec![d], &unit_norm_d),
        (
            "model.layers.0.input_layernorm.weight",
            vec![d],
            &unit_norm_d,
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            vec![d],
            &unit_norm_d,
        ),
        (
            "model.layers.0.self_attn.q_proj.weight",
            vec![q_rows, d],
            &zero_q,
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            vec![kv_rows, d],
            &zero_kv,
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            vec![kv_rows, d],
            &zero_kv,
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            vec![d, q_rows],
            &zero_o,
        ),
        (
            "model.layers.0.self_attn.q_norm.weight",
            vec![SYNTH_HEAD_DIM],
            &unit_norm_hd,
        ),
        (
            "model.layers.0.self_attn.k_norm.weight",
            vec![SYNTH_HEAD_DIM],
            &unit_norm_hd,
        ),
        ("model.layers.0.mlp.gate_proj.weight", vec![ff, d], &l0_gate),
        ("model.layers.0.mlp.up_proj.weight", vec![ff, d], &l0_up),
        ("model.layers.0.mlp.down_proj.weight", vec![d, ff], &l0_down),
        (
            "model.layers.1.input_layernorm.weight",
            vec![d],
            &unit_norm_d,
        ),
        (
            "model.layers.1.post_attention_layernorm.weight",
            vec![d],
            &unit_norm_d,
        ),
        (
            "model.layers.1.self_attn.q_proj.weight",
            vec![q_rows, d],
            &zero_q,
        ),
        (
            "model.layers.1.self_attn.k_proj.weight",
            vec![kv_rows, d],
            &zero_kv,
        ),
        (
            "model.layers.1.self_attn.v_proj.weight",
            vec![kv_rows, d],
            &zero_kv,
        ),
        (
            "model.layers.1.self_attn.o_proj.weight",
            vec![d, q_rows],
            &zero_o,
        ),
        (
            "model.layers.1.self_attn.q_norm.weight",
            vec![SYNTH_HEAD_DIM],
            &unit_norm_hd,
        ),
        (
            "model.layers.1.self_attn.k_norm.weight",
            vec![SYNTH_HEAD_DIM],
            &unit_norm_hd,
        ),
        ("model.layers.1.mlp.gate_proj.weight", vec![ff, d], &l1_gate),
        ("model.layers.1.mlp.up_proj.weight", vec![ff, d], &l1_up),
        ("model.layers.1.mlp.down_proj.weight", vec![d, ff], &l1_down),
    ];

    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(name, shape, data)| {
            (
                *name,
                TensorView::new(Dtype::BF16, shape.clone(), data).expect("valid BF16 TensorView"),
            )
        })
        .collect();
    let metadata = HashMap::from([("format".to_string(), "pt".to_string())]);
    safetensors::serialize(views, Some(metadata)).expect("serialize synthetic Qwen3 safetensors")
}

/// Write a synthetic Qwen3 checkpoint directory. When `name_or_path` is `None`, `config.json` omits
/// `_name_or_path` (simulating a plain copied local checkpoint directory requiring `--model-family`).
fn write_synthetic_qwen3_checkpoint(
    dir: &Path,
    behavior: SynthModelBehavior,
    name_or_path: Option<&str>,
    with_chat_template: bool,
) {
    fs::create_dir_all(dir).expect("create synthetic checkpoint dir");
    let mut cfg = serde_json::json!({
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": false,
        "attention_dropout": 0.0,
        "bos_token_id": QWEN3_EOS_ENDOFTEXT,
        "eos_token_id": [QWEN3_IM_END, QWEN3_EOS_ENDOFTEXT],
        "head_dim": SYNTH_HEAD_DIM,
        "hidden_act": "silu",
        "hidden_size": SYNTH_HIDDEN_SIZE,
        "initializer_range": 0.02,
        "intermediate_size": SYNTH_INTERMEDIATE_SIZE,
        "max_position_embeddings": 2048,
        "max_window_layers": SYNTH_NUM_LAYERS,
        "model_type": "qwen3",
        "num_attention_heads": SYNTH_NUM_Q_HEADS,
        "num_hidden_layers": SYNTH_NUM_LAYERS,
        "num_key_value_heads": SYNTH_NUM_KV_HEADS,
        "rms_norm_eps": SYNTH_RMS_NORM_EPS,
        "rope_theta": 1_000_000.0,
        "sliding_window": null,
        "tie_word_embeddings": true,
        "dtype": "bfloat16",
        "torch_dtype": "bfloat16",
        "use_cache": true,
        "use_sliding_window": false,
        "vocab_size": SYNTH_VOCAB_SIZE,
    });
    if let Some(nop) = name_or_path {
        cfg.as_object_mut()
            .expect("config object")
            .insert("_name_or_path".to_string(), serde_json::json!(nop));
    }
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).expect("serialize config.json"),
    )
    .expect("write config.json");

    fs::write(
        dir.join("tokenizer.json"),
        build_synthetic_qwen3_tokenizer_json().as_bytes(),
    )
    .expect("write tokenizer.json");

    let mut tok_cfg = serde_json::json!({
        "add_bos_token": false,
        "add_prefix_space": false,
        "bos_token": null,
        "clean_up_tokenization_spaces": false,
        "eos_token": "<|im_end|>",
        "model_max_length": 2048,
        "pad_token": "<|endoftext|>",
        "tokenizer_class": "Qwen2Tokenizer",
        "unk_token": null,
    });
    if with_chat_template {
        tok_cfg.as_object_mut().expect("tok_cfg object").insert(
            "chat_template".to_string(),
            serde_json::json!(
                "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
            ),
        );
    }
    fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_vec_pretty(&tok_cfg).expect("serialize tokenizer_config.json"),
    )
    .expect("write tokenizer_config.json");

    fs::write(
        dir.join("model.safetensors"),
        build_synthetic_qwen3_safetensors(behavior),
    )
    .expect("write model.safetensors");
}

struct SharedWave2dFixtures {
    _tmp: TempDir,
    plain_copied_chat_ckpt: PathBuf,
    plain_copied_raw_ckpt: PathBuf,
    plain_copied_loop_ckpt: PathBuf,
    tagged_row_a2_ckpt: PathBuf,
}

fn shared_fixtures() -> &'static SharedWave2dFixtures {
    static FIXTURES: OnceLock<SharedWave2dFixtures> = OnceLock::new();
    FIXTURES.get_or_init(|| {
        let tmp = tempfile::tempdir().expect("create shared Wave 2D fixture dir");
        // Directory names deliberately omit `"base"` so `tokenizer_config.json` `chat_template`
        // presence vs absence governs Chat vs Base framing when `--model-family` also omits `"base"`.
        let plain_copied_chat_ckpt = tmp.path().join("copied_qwen3_chat_dir");
        let plain_copied_raw_ckpt = tmp.path().join("copied_qwen3_notemplate_dir");
        let plain_copied_loop_ckpt = tmp.path().join("copied_qwen3_loop_dir");
        let tagged_row_a2_ckpt = tmp.path().join("tagged_qwen3_row_a2_dir");

        write_synthetic_qwen3_checkpoint(
            &plain_copied_chat_ckpt,
            SynthModelBehavior::DeflationDivergentRefusal,
            None,
            true,
        );
        write_synthetic_qwen3_checkpoint(
            &plain_copied_raw_ckpt,
            SynthModelBehavior::DeflationDivergentRefusal,
            None,
            false,
        );
        write_synthetic_qwen3_checkpoint(
            &plain_copied_loop_ckpt,
            SynthModelBehavior::UnboundedLoopCensored,
            None,
            true,
        );
        write_synthetic_qwen3_checkpoint(
            &tagged_row_a2_ckpt,
            SynthModelBehavior::DeflationDivergentRefusal,
            Some("custom/qwen3-base"),
            false,
        );

        SharedWave2dFixtures {
            _tmp: tmp,
            plain_copied_chat_ckpt,
            plain_copied_raw_ckpt,
            plain_copied_loop_ckpt,
            tagged_row_a2_ckpt,
        }
    })
}

fn portia_lab_bin() -> &'static str {
    env!("CARGO_BIN_EXE_portia-lab")
}

/// Build a 2-bank (`ModePayload:Result` on Layer 0 + `ModePayload:Ask` on Layer 1) +
/// `permanent_static` (Layer 0) + `"native_slot_replacements"` (Layer 1) cartridge JSON.
/// When `leak_second_bank_layer1` is `true`, Bank 1 + `Base` remain deep reverse-biased silent
/// diodes while ONLY Bank 2 (`ModePayload:Ask`) leaks on Layer 1.
fn build_multibank_and_native_replace_cartridge_bytes(
    model_family: &str,
    leak_second_bank_layer1: bool,
) -> Vec<u8> {
    let d = SYNTH_HIDDEN_SIZE;
    let mut silent_gate = vec![0.0_f32; d];
    silent_gate[63] = -32.0;
    let mut silent_up = vec![0.0_f32; d];
    silent_up[70] = 0.5;
    let mut silent_down = vec![vec![0.0_f32; 2]; d];
    silent_down[70] = vec![0.25, -0.25];

    let (b2_gate, b2_up, b2_down) = if leak_second_bank_layer1 {
        let mut lg = vec![0.0_f32; d];
        lg[63] = 8.0;
        let mut lu = vec![0.0_f32; d];
        lu[63] = 8.0;
        let mut ld = vec![vec![0.0_f32; 2]; d];
        ld[12] = vec![16.0, 16.0];
        ld[16] = vec![-16.0, -16.0];
        (lg, lu, ld)
    } else {
        (silent_gate.clone(), silent_up.clone(), silent_down.clone())
    };

    let bank_result: WireBankKey =
        serde_json::from_value(serde_json::json!("ModePayload:Result")).expect("Result bank key");
    let bank_ask: WireBankKey =
        serde_json::from_value(serde_json::json!("ModePayload:Ask")).expect("Ask bank key");

    let manifest = WireCartridgeManifestJson {
        model_id: Some(model_family.to_string()),
        checkpoint_compatibility: None,
        base_intermediate_size: SYNTH_INTERMEDIATE_SIZE,
        widened_slots: 6,
        permanent_static: BTreeMap::from([(
            LayerIndex::new(0),
            vec![WireSlotEntryJson {
                slot_lo: SYNTH_INTERMEDIATE_SIZE,
                slot_hi: SYNTH_INTERMEDIATE_SIZE + 2,
                w_gate: vec![silent_gate.clone(), silent_gate.clone()],
                w_up: vec![silent_up.clone(), silent_up.clone()],
                w_down: silent_down.clone(),
                ..Default::default()
            }],
        )]),
        banks: BTreeMap::from([
            (
                bank_result,
                BTreeMap::from([(
                    LayerIndex::new(0),
                    vec![WireSlotEntryJson {
                        slot_lo: SYNTH_INTERMEDIATE_SIZE + 2,
                        slot_hi: SYNTH_INTERMEDIATE_SIZE + 4,
                        w_gate: vec![silent_gate.clone(), silent_gate],
                        w_up: vec![silent_up.clone(), silent_up],
                        w_down: silent_down,
                        ..Default::default()
                    }],
                )]),
            ),
            (
                bank_ask,
                BTreeMap::from([(
                    LayerIndex::new(1),
                    vec![WireSlotEntryJson {
                        slot_lo: SYNTH_INTERMEDIATE_SIZE + 4,
                        slot_hi: SYNTH_INTERMEDIATE_SIZE + 6,
                        w_gate: vec![b2_gate.clone(), b2_gate],
                        w_up: vec![b2_up.clone(), b2_up],
                        w_down: b2_down,
                        ..Default::default()
                    }],
                )]),
            ),
        ]),
        ..Default::default()
    };

    let mut doc = serde_json::to_value(&manifest).expect("serialize manifest JSON value");
    let mut native_gate = vec![0.0_f32; d];
    native_gate[63] = -32.0;
    let native_up = vec![0.0_f32; d];
    let native_down = vec![0.0_f32; d];
    doc.as_object_mut().expect("manifest object").insert(
        "native_slot_replacements".to_string(),
        serde_json::json!([{
            "layer_index": 1,
            "slot_indices": [16],
            "gate_rows": native_gate,
            "up_rows": native_up,
            "down_cols": native_down,
        }]),
    );
    serde_json::to_vec(&doc).expect("encode multi-bank cartridge JSON")
}

/// Build a 2-bank `Row A2` cartridge where `ModePayload:Ask` steers prompt-end (`dim 64 > 0`) onto
/// token `311` (`"The answer is 18."`) while `ModePayload:Result` remains a silent diode.
fn build_row_a2_compose_mux_cartridge_and_spec(
    model_family: &str,
) -> (Vec<u8>, BranchlessBankMuxWireSpec) {
    let d = SYNTH_HIDDEN_SIZE;
    let mut silent_gate = vec![0.0_f32; d];
    silent_gate[63] = -32.0;
    let silent_up = vec![0.0_f32; d];
    let silent_down = vec![vec![0.0_f32; 2]; d];

    let mut steer_gate = vec![0.0_f32; d];
    steer_gate[64] = 3.0;
    let mut steer_up = vec![0.0_f32; d];
    steer_up[64] = 3.0;
    let mut steer_down = vec![vec![0.0_f32; 2]; d];
    steer_down[20] = vec![12.0, 12.0];
    steer_down[16] = vec![-12.0, -12.0];
    steer_down[18] = vec![-12.0, -12.0];

    let bank_result: WireBankKey =
        serde_json::from_value(serde_json::json!("ModePayload:Result")).expect("Result bank key");
    let bank_ask: WireBankKey =
        serde_json::from_value(serde_json::json!("ModePayload:Ask")).expect("Ask bank key");

    let manifest = WireCartridgeManifestJson {
        model_id: Some(model_family.to_string()),
        checkpoint_compatibility: None,
        base_intermediate_size: SYNTH_INTERMEDIATE_SIZE,
        widened_slots: 4,
        banks: BTreeMap::from([
            (
                bank_result,
                BTreeMap::from([(
                    LayerIndex::new(0),
                    vec![WireSlotEntryJson {
                        slot_lo: SYNTH_INTERMEDIATE_SIZE,
                        slot_hi: SYNTH_INTERMEDIATE_SIZE + 2,
                        w_gate: vec![silent_gate.clone(), silent_gate],
                        w_up: vec![silent_up.clone(), silent_up],
                        w_down: silent_down,
                        ..Default::default()
                    }],
                )]),
            ),
            (
                bank_ask,
                BTreeMap::from([(
                    LayerIndex::new(0),
                    vec![WireSlotEntryJson {
                        slot_lo: SYNTH_INTERMEDIATE_SIZE + 2,
                        slot_hi: SYNTH_INTERMEDIATE_SIZE + 4,
                        w_gate: vec![steer_gate.clone(), steer_gate],
                        w_up: vec![steer_up.clone(), steer_up],
                        w_down: steer_down,
                        ..Default::default()
                    }],
                )]),
            ),
        ]),
        ..Default::default()
    };

    let mux = BranchlessBankMuxWireSpec {
        num_states: 2,
        bank_names: vec![
            "ModePayload:Result".to_string(),
            "ModePayload:Ask".to_string(),
        ],
        vocab_size: SYNTH_VOCAB_SIZE,
        num_token_classes: 2,
        sparse_token_classes: BTreeMap::from([(311_u32, 1_u16)]),
        dense_token_class_of_vocab: Vec::new(),
        transition_table: vec![0, 1, 1, 1],
        // State 0 enables Bank 1 (`ModePayload:Ask` steering onto `311`); State 1 enables Bank 0 (`silent`).
        state_bank_enable: vec![0, 1, 1, 0],
        initial_state: 0,
    };
    mux.validate().expect("valid BranchlessBankMuxWireSpec");

    (
        manifest
            .to_json_compact()
            .expect("serialize Row A2 cartridge")
            .into_bytes(),
        mux,
    )
}

fn read_jsonl_objects(path: &Path) -> Vec<serde_json::Value> {
    let raw = fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            serde_json::from_str::<serde_json::Value>(l)
                .unwrap_or_else(|e| panic!("invalid JSONL in {}: {e}", path.display()))
        })
        .collect()
}

fn first_epoch_dir(run_dir: &Path) -> PathBuf {
    let epochs_dir = run_dir.join("epochs");
    let mut dirs: Vec<PathBuf> = fs::read_dir(&epochs_dir)
        .expect("read epochs dir")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    dirs.into_iter().next().expect("at least 1 epoch dir")
}

#[test]
fn test_1_wsm_stream_failure_token_handoff_model_family_chat_template_and_resume_guard() {
    let fx = shared_fixtures();
    let work = tempfile::tempdir().expect("create stream tempdir");

    let (cart_bytes, mux_spec) = build_row_a2_compose_mux_cartridge_and_spec("custom/qwen3");
    let cart_path = work.path().join("stream_mux_cart.json");
    fs::write(&cart_path, &cart_bytes).expect("write stream_mux_cart.json");
    let mux_bytes = serde_json::to_vec_pretty(&mux_spec).expect("serialize mux_spec");
    let mux_sha = sha256_hex_bytes(&mux_bytes);
    let mux_path = work.path().join("register_mux.json");
    fs::write(&mux_path, &mux_bytes).expect("write register_mux.json");

    // 1a. Plain copied Chat checkpoint (`chat_template` present, neither path nor `--model-family`
    //     specifies `"base"`): `failures.jsonl` MUST populate non-empty token arrays, stop ID,
    //     `active_bank`, and `register_mux_sha256`, with `prompt_token_ids[0] == 151644` (`<|im_start|>`).
    let chat_run_dir = work.path().join("stream_plain_chat");
    let chat_out = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .args([
            "wsm",
            "stream",
            "--run-dir",
            chat_run_dir.to_str().expect("utf-8"),
            "--seed",
            "77",
            "--model",
            fx.plain_copied_chat_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--watch-cartridge",
            cart_path.to_str().expect("utf-8"),
            "--register-mux-json",
            mux_path.to_str().expect("utf-8"),
            "--max-items",
            "2",
        ])
        .output()
        .expect("run wsm stream on plain copied chat ckpt");
    assert!(
        chat_out.status.success(),
        "wsm stream on plain copied chat ckpt failed ({}):\nstdout:\n{}\nstderr:\n{}",
        chat_out.status,
        String::from_utf8_lossy(&chat_out.stdout),
        String::from_utf8_lossy(&chat_out.stderr),
    );

    let chat_ep0 = first_epoch_dir(&chat_run_dir);
    let chat_failures = read_jsonl_objects(&chat_ep0.join("failures.jsonl"));
    assert!(
        !chat_failures.is_empty(),
        "expected failed twin records in {}",
        chat_ep0.display()
    );
    for row in &chat_failures {
        for key in [
            "prompt_token_ids",
            "emitted_token_ids",
            "left_prompt_token_ids",
            "left_emitted_token_ids",
            "right_prompt_token_ids",
            "right_emitted_token_ids",
        ] {
            let arr = row
                .get(key)
                .and_then(serde_json::Value::as_array)
                .unwrap_or_else(|| panic!("missing token array `{key}` in failure row {row}"));
            assert!(
                !arr.is_empty(),
                "`{key}` in failures.jsonl must NEVER be empty, got {row}"
            );
        }
        assert_eq!(
            row["prompt_token_ids"][0].as_u64(),
            Some(u64::from(QWEN3_IM_START)),
            "chat_template presence in tokenizer_config.json must frame prompt as Chat (<|im_start|> = 151644): {row}"
        );
        assert!(
            row.get("raw_stop_token_id")
                .and_then(serde_json::Value::as_u64)
                .is_some(),
            "expected non-null `raw_stop_token_id` in failure row: {row}"
        );
        assert!(
            row.get("active_bank").is_some() && !row["active_bank"].is_null(),
            "expected `active_bank` in failure row: {row}"
        );
        assert_eq!(
            row.get("register_mux_sha256")
                .and_then(serde_json::Value::as_str),
            Some(mux_sha.as_str()),
            "expected `register_mux_sha256` matching --register-mux-json digest: {row}"
        );
    }

    // 1b. Plain copied Base checkpoint (`chat_template` absent in `tokenizer_config.json`, neither
    //     path nor `--model-family Qwen/Qwen3-0.6B` contains `"base"`): MUST detect Base framing
    //     (`prompt_token_ids[0] != 151644`).
    let raw_run_dir = work.path().join("stream_plain_notemplate");
    let raw_out = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .args([
            "wsm",
            "stream",
            "--run-dir",
            raw_run_dir.to_str().expect("utf-8"),
            "--seed",
            "77",
            "--model",
            fx.plain_copied_raw_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--max-items",
            "1",
        ])
        .output()
        .expect("run wsm stream on plain copied no-chat_template ckpt");
    assert!(
        raw_out.status.success(),
        "wsm stream on plain no-template ckpt failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&raw_out.stdout),
        String::from_utf8_lossy(&raw_out.stderr),
    );
    let raw_ep0 = first_epoch_dir(&raw_run_dir);
    let raw_failures = read_jsonl_objects(&raw_ep0.join("failures.jsonl"));
    assert!(!raw_failures.is_empty());
    let first_tid = raw_failures[0]["prompt_token_ids"][0]
        .as_u64()
        .expect("non-empty prompt_token_ids on raw ckpt");
    assert_ne!(
        first_tid,
        u64::from(QWEN3_IM_START),
        "omitting chat_template in tokenizer_config.json must select raw Base prompt framing (got 151644)"
    );

    // 1c. `<run_dir>` resume guard: mismatched `seed`, `partition`, or `renderer_id` vs prior
    //     `epoch_manifest.json` MUST fail closed, while matching `(seed, partition, renderer_id)` resumes.
    for bad_args in [
        vec!["--seed", "9999", "--partition", "dev"],
        vec!["--seed", "77", "--partition", "fresh"],
        vec![
            "--seed",
            "77",
            "--partition",
            "dev",
            "--independent-renderer",
        ],
    ] {
        let mut cmd = Command::new(portia_lab_bin());
        cmd.env("PORTIA_DEVICE", "cpu").args([
            "wsm",
            "stream",
            "--run-dir",
            raw_run_dir.to_str().expect("utf-8"),
            "--model",
            fx.plain_copied_raw_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--max-items",
            "1",
        ]);
        cmd.args(&bad_args);
        let bad_out = cmd.output().expect("run mismatched resume guard check");
        assert!(
            !bad_out.status.success(),
            "resuming {} with mismatched {:?} MUST fail closed, but exited 0",
            raw_run_dir.display(),
            bad_args
        );
    }

    let ok_resume = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .args([
            "wsm",
            "stream",
            "--run-dir",
            raw_run_dir.to_str().expect("utf-8"),
            "--seed",
            "77",
            "--partition",
            "dev",
            "--model",
            fx.plain_copied_raw_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--max-items",
            "1",
        ])
        .output()
        .expect("run matching resume");
    assert!(
        ok_resume.status.success(),
        "matching (seed, partition, renderer_id) resume must succeed:\nstderr:\n{}",
        String::from_utf8_lossy(&ok_resume.stderr)
    );
    assert_eq!(
        read_jsonl_objects(&raw_run_dir.join("stream_index.jsonl")).len(),
        2,
        "matching resume must append epoch 1 to stream_index.jsonl"
    );
}

#[test]
fn test_2_wsm_bf16_gate_multibank_all_edited_layers_im_start_and_fp16_qualification() {
    let fx = shared_fixtures();
    let work = tempfile::tempdir().expect("create bf16-gate tempdir");

    // Background token batches MUST include `QWEN3_IM_START` (`151644`).
    let bg_batches = default_live_bf16_background_prefixes(16, SYNTH_VOCAB_SIZE as u32);
    assert!(
        bg_batches
            .iter()
            .flatten()
            .any(|&tid| tid == QWEN3_IM_START),
        "default_live_bf16_background_prefixes must include QWEN3_IM_START (151644)"
    );

    let silent_multibank_path = work.path().join("silent_2bank_native.json");
    fs::write(
        &silent_multibank_path,
        build_multibank_and_native_replace_cartridge_bytes("custom/qwen3", false),
    )
    .expect("write silent_2bank_native.json");

    let bank2_leaky_path = work.path().join("bank2_layer1_leaky.json");
    fs::write(
        &bank2_leaky_path,
        build_multibank_and_native_replace_cartridge_bytes("custom/qwen3", true),
    )
    .expect("write bank2_layer1_leaky.json");

    // 2a. Silent 2-bank + `permanent_static` + `native_slot_replacements` under `bfloat16`
    //     (omitting `--inspect-layer` to verify automatic union of layers `{0, 1}`):
    let bf16_ok_json = work.path().join("bf16_qualified_ok.json");
    let bf16_ok = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .env("PORTIA_DTYPE", "bfloat16")
        .args([
            "wsm",
            "bf16-gate",
            "--model",
            fx.plain_copied_raw_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--cartridge",
            silent_multibank_path.to_str().expect("utf-8"),
            "--num-prefixes",
            "16",
            "--allow-fp16-dev",
            "--out-json",
            bf16_ok_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run bf16-gate diagnostic_unverified_bf16");
    assert!(
        bf16_ok.status.success(),
        "silent 2-bank bf16-gate failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&bf16_ok.stdout),
        String::from_utf8_lossy(&bf16_ok.stderr),
    );
    let bf16_rep: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&bf16_ok_json).expect("read bf16_ok_json"))
            .expect("parse bf16_ok_json");
    assert_eq!(bf16_rep["gate_holds"].as_bool(), Some(true));
    assert_eq!(bf16_rep["compute_dtype"].as_str(), Some("bfloat16"));
    assert_eq!(
        bf16_rep["qualification_tier"].as_str(),
        Some("diagnostic_unverified_bf16")
    );
    let layers: Vec<u64> = bf16_rep["inspect_layers"]
        .as_array()
        .expect("inspect_layers array")
        .iter()
        .filter_map(serde_json::Value::as_u64)
        .collect();
    assert_eq!(
        layers,
        vec![0, 1],
        "bf16-gate must union edited layers across permanent_static, banks, and native_slot_replacements"
    );
    let rep_str = serde_json::to_string(&bf16_rep).expect("stringify bf16_rep");
    assert!(
        rep_str.contains("Result") && rep_str.contains("Ask"),
        "multi-bank bf16-gate report must sweep and record both named banks (Result & Ask): {rep_str}"
    );

    // 2b. Bank 1 (`ModePayload:Result`, Layer 0) & `Base` are silent, ONLY Bank 2 (`ModePayload:Ask`,
    //     Layer 1) leaks -> MUST fail closed (`!status.success()`, `gate_holds == false`)!
    let bank2_bad_json = work.path().join("bf16_bank2_leaky.json");
    let bank2_bad = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .env("PORTIA_DTYPE", "bfloat16")
        .args([
            "wsm",
            "bf16-gate",
            "--model",
            fx.plain_copied_raw_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--cartridge",
            bank2_leaky_path.to_str().expect("utf-8"),
            "--num-prefixes",
            "16",
            "--out-json",
            bank2_bad_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run bf16-gate on Bank-2 leaky cartridge");
    assert!(
        !bank2_bad.status.success(),
        "bf16-gate MUST fail closed when Bank 2 leaks on Layer 1, but exited 0:\n{}",
        String::from_utf8_lossy(&bank2_bad.stdout)
    );
    let bank2_bad_rep: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&bank2_bad_json).expect("read bank2_bad_json"))
            .expect("parse bank2_bad_json");
    assert_eq!(bank2_bad_rep["gate_holds"].as_bool(), Some(false));

    // 2c. Worker running in `float16` (`PORTIA_DTYPE=float16`) WITHOUT `--allow-fp16-dev` MUST
    //     fail closed (`gate_holds == false`, non-zero exit) even on the silent diode cartridge!
    let fp16_reject_json = work.path().join("fp16_rejected.json");
    let fp16_reject = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .env("PORTIA_DTYPE", "float16")
        .args([
            "wsm",
            "bf16-gate",
            "--model",
            fx.plain_copied_raw_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--cartridge",
            silent_multibank_path.to_str().expect("utf-8"),
            "--num-prefixes",
            "16",
            "--out-json",
            fp16_reject_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run bf16-gate under float16 without --allow-fp16-dev");
    assert!(
        !fp16_reject.status.success(),
        "float16 worker without --allow-fp16-dev MUST fail closed, but exited 0:\n{}",
        String::from_utf8_lossy(&fp16_reject.stdout)
    );
    if fp16_reject_json.is_file() {
        let rej_val: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&fp16_reject_json).expect("read fp16_reject"))
                .expect("parse fp16_reject");
        assert_eq!(rej_val["gate_holds"].as_bool(), Some(false));
        assert_eq!(rej_val["compute_dtype"].as_str(), Some("float16"));
    }

    // 2d. Passing `--allow-fp16-dev` under `PORTIA_DTYPE=float16` succeeds on the silent cartridge
    //     and stamps `qualification_tier == "diagnostic_fp16"`.
    let fp16_dev_json = work.path().join("fp16_diagnostic.json");
    let fp16_dev = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .env("PORTIA_DTYPE", "float16")
        .args([
            "wsm",
            "bf16-gate",
            "--model",
            fx.plain_copied_raw_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--cartridge",
            silent_multibank_path.to_str().expect("utf-8"),
            "--num-prefixes",
            "16",
            "--allow-fp16-dev",
            "--out-json",
            fp16_dev_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run bf16-gate under float16 with --allow-fp16-dev");
    assert!(
        fp16_dev.status.success(),
        "bf16-gate --allow-fp16-dev failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&fp16_dev.stdout),
        String::from_utf8_lossy(&fp16_dev.stderr),
    );
    let fp16_dev_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&fp16_dev_json).expect("read fp16_dev_json"))
            .expect("parse fp16_dev_json");
    assert_eq!(fp16_dev_val["gate_holds"].as_bool(), Some(true));
    assert_eq!(fp16_dev_val["compute_dtype"].as_str(), Some("float16"));
    assert_eq!(
        fp16_dev_val["qualification_tier"].as_str(),
        Some("diagnostic_fp16")
    );
}

#[test]
fn test_3_wsm_cue_falsifier_censored_exclusion_and_equal_route_twin_skip() {
    let fx = shared_fixtures();
    let work = tempfile::tempdir().expect("create cue-falsifier tempdir");

    let sum_2x2 = |tbl: &serde_json::Value| -> u64 {
        [
            "both_correct",
            "cue_only_correct",
            "baseline_only_correct",
            "both_fail",
        ]
        .into_iter()
        .map(|k| tbl[k].as_u64().unwrap_or(0))
        .sum()
    };

    // Count how many of the 6 `DiscourseTwinRecipe` roots carry asymmetric routes (`supports_label_permutation()`).
    let expected_asymmetric_roots = (0..6_usize)
        .filter(|&idx| {
            let root_id = LatentRootId::new(
                CategoryPartition::InternalDev,
                CategoryDomainKind::Discourse,
                2026_1126_u64.wrapping_add(idx as u64),
                idx as u64,
            );
            let recipe = DiscourseTwinRecipe::ALL[idx % DiscourseTwinRecipe::ALL.len()];
            generate_discourse_twin_pair(root_id, recipe).supports_label_permutation()
        })
        .count() as u64;
    assert!(
        expected_asymmetric_roots < 6,
        "DiscourseTwinRecipe::ALL must include at least 1 equal-route (!supports_label_permutation) recipe"
    );

    // 3a. Unbounded loop checkpoint hits `LengthCapCensored` on every arm: `LengthCapCensored`
    //     items MUST be excluded from binary `2x2` survivor tables (sum == 0) while explicit
    //     `censored_count`, `stock_free_censored`, `valid_onset_censored`, `neutral_cue_censored` > 0!
    let censored_json = work.path().join("cue_censored.json");
    let censored_out = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .args([
            "wsm",
            "cue-falsifier",
            "--model",
            fx.plain_copied_loop_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--roots",
            "6",
            "--out-json",
            censored_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run wsm cue-falsifier on loop ckpt");
    assert!(
        censored_out.status.success(),
        "cue-falsifier on loop ckpt failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&censored_out.stdout),
        String::from_utf8_lossy(&censored_out.stderr),
    );
    let cens_rep: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&censored_json).expect("read cue_censored.json"))
            .expect("parse cue_censored.json");
    assert_eq!(
        cens_rep["budget_exhausted_inconclusive"].as_bool(),
        Some(true)
    );
    assert_eq!(
        sum_2x2(&cens_rep["target_onset_vs_stock"]),
        0,
        "LengthCapCensored items must be excluded from target_onset_vs_stock 2x2 table: {cens_rep}"
    );
    assert_eq!(
        sum_2x2(&cens_rep["target_onset_vs_neutral"]),
        0,
        "LengthCapCensored items must be excluded from target_onset_vs_neutral 2x2 table: {cens_rep}"
    );
    assert_eq!(
        sum_2x2(&cens_rep["lookalike_onset_vs_stock"]),
        0,
        "LengthCapCensored items must be excluded from lookalike_onset_vs_stock 2x2 table: {cens_rep}"
    );
    for key in [
        "censored_count",
        "stock_free_censored",
        "valid_onset_censored",
        "neutral_cue_censored",
    ] {
        let c = cens_rep
            .get(key)
            .and_then(serde_json::Value::as_u64)
            .unwrap_or_else(|| panic!("missing `{key}` in CueFalsifierReport: {cens_rep}"));
        assert!(
            c > 0,
            "expected `{key} > 0` on all-censored run, got 0 in {cens_rep}"
        );
    }

    // 3b. Clean-stopping checkpoint (`0` censored items): `!pair.supports_label_permutation()`
    //     equal-route twins MUST be skipped from target-vs-lookalike asymmetry tables.
    let clean_json = work.path().join("cue_clean.json");
    let clean_out = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .args([
            "wsm",
            "cue-falsifier",
            "--model",
            fx.plain_copied_chat_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--roots",
            "6",
            "--out-json",
            clean_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run wsm cue-falsifier on clean-stop ckpt");
    assert!(
        clean_out.status.success(),
        "cue-falsifier on clean ckpt failed:\nstderr:\n{}",
        String::from_utf8_lossy(&clean_out.stderr)
    );
    let clean_rep: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&clean_json).expect("read cue_clean.json"))
            .expect("parse cue_clean.json");
    assert_eq!(clean_rep["stock_free_censored"].as_u64(), Some(0));
    assert_eq!(clean_rep["valid_onset_censored"].as_u64(), Some(0));
    assert_eq!(clean_rep["neutral_cue_censored"].as_u64(), Some(0));
    assert_eq!(
        sum_2x2(&clean_rep["target_onset_vs_stock"]),
        expected_asymmetric_roots,
        "equal-route (!supports_label_permutation) twins must be skipped from target_onset_vs_stock: {clean_rep}"
    );
    assert_eq!(
        sum_2x2(&clean_rep["lookalike_onset_vs_stock"]),
        expected_asymmetric_roots,
        "equal-route (!supports_label_permutation) twins must be skipped from lookalike_onset_vs_stock: {clean_rep}"
    );
}

#[test]
fn test_4_wsm_harvest_same_world_divergent_lanes_to_compile_roundtrip() {
    let fx = shared_fixtures();
    let work = tempfile::tempdir().expect("create harvest tempdir");
    let spec_json = work.path().join("harvested_category_v2_spec.json");
    let sidecar_st = work.path().join("harvested_activations.safetensors");
    let compiled_cart = work.path().join("compiled_from_harvest_cartridge.json");

    let harvest_out = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .env("PORTIA_DTYPE", "bfloat16")
        .args([
            "wsm",
            "harvest",
            "--model",
            fx.plain_copied_chat_ckpt.to_str().expect("utf-8"),
            "--model-family",
            "custom/qwen3",
            "--roots",
            "6",
            "--lanes",
            "4",
            "--inspect-layer",
            "0",
            "--out-spec-json",
            spec_json.to_str().expect("utf-8"),
            "--out-sidecar-safetensors",
            sidecar_st.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run portia-lab wsm harvest");
    assert!(
        harvest_out.status.success(),
        "portia-lab wsm harvest failed ({}):\nstdout:\n{}\nstderr:\n{}",
        harvest_out.status,
        String::from_utf8_lossy(&harvest_out.stdout),
        String::from_utf8_lossy(&harvest_out.stderr),
    );
    assert!(
        spec_json.is_file(),
        "missing --out-spec-json at {}",
        spec_json.display()
    );
    assert!(
        sidecar_st.is_file(),
        "missing --out-sidecar-safetensors at {}",
        sidecar_st.display()
    );
    assert!(
        is_category_v2_compile_input(&spec_json).expect("inspect category_v2 compile input"),
        "harvested JSON must satisfy is_category_v2_compile_input"
    );

    let spec_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&spec_json).expect("read spec_json"))
            .expect("parse spec_json");
    let spec_str = serde_json::to_string(&spec_val).expect("stringify spec_val");
    assert!(
        spec_str.contains("pre_mlp_normalized"),
        "harvested spec must bind hook_point = PreMlpNormalized (`pre_mlp_normalized`): {spec_str}"
    );

    // Verify `SidecarBindingReceipt` digests match the emitted `.safetensors` sidecar on disk:
    let bindings = spec_val
        .get("sidecar_bindings")
        .or_else(|| {
            spec_val
                .get("lowered_circuit_plan_v2")
                .and_then(|p| p.get("sidecar_bindings"))
        })
        .and_then(serde_json::Value::as_array)
        .expect("harvested spec must carry non-empty sidecar_bindings");
    assert!(!bindings.is_empty(), "sidecar_bindings must not be empty");
    let raw_sha = bindings[0]["raw_safetensors_sha256"]
        .as_str()
        .expect("raw_safetensors_sha256");
    let logical_sha = bindings[0]["logical_capture_sha256"]
        .as_str()
        .expect("logical_capture_sha256");
    bind_and_verify_activation_sidecar(&sidecar_st, Some(raw_sha), Some(logical_sha))
        .expect("SidecarBindingReceipt must verify harvested .safetensors sidecar");

    // Verify `sibling_pairs` paired PASS vs FAIL lanes on the same `CalibrationFit` world at `k_div`:
    let pairs = spec_val["sibling_pairs"]
        .as_array()
        .expect("harvested spec must include sibling_pairs");
    assert!(
        !pairs.is_empty(),
        "expected >= 1 divergent PASS vs FAIL same-world sibling pair"
    );
    for p in pairs {
        assert_eq!(p["split"].as_str(), Some("calibration_fit"));
        assert!(p.get("k_div").and_then(serde_json::Value::as_u64).is_some());
    }

    // Verify `0`-pass roots (e.g. Reduction worlds where `"ok"` and `"I decline."` all fail) are
    // retained explicitly in harvest stdout or spec metadata!
    let combined_meta = format!(
        "{}\n{}",
        String::from_utf8_lossy(&harvest_out.stdout),
        spec_str
    );
    assert!(
        combined_meta.contains("zero_pass")
            || combined_meta.contains("0_pass")
            || combined_meta.contains("zero_pass_roots"),
        "harvest output/metadata must explicitly retain 0-pass roots: {combined_meta}"
    );

    // Round-trip compile into a `WireCartridgeManifestJson` bundle (via `compile_category_v2_bundle`,
    // plus `portia-cli compile` subprocess when sibling binary is present in target dir):
    let bundle_out = compile_category_v2_bundle(&spec_json, true, &compiled_cart)
        .expect("compile_category_v2_bundle must compile harvested spec + sidecar");
    assert!(compiled_cart.is_file());
    assert!(bundle_out.widened_slots > 0 || bundle_out.native_replaced_slots > 0);
    let parsed_cart = WireCartridgeManifestJson::from_json_str(
        &fs::read_to_string(&compiled_cart).expect("read compiled_cart"),
    )
    .expect("compiled cartridge must parse as WireCartridgeManifestJson");
    parsed_cart
        .verify_schema_integrity()
        .expect("compiled cartridge schema integrity");

    if let Some(bin_dir) = Path::new(portia_lab_bin()).parent() {
        let cli_bin = bin_dir.join("portia-cli");
        if cli_bin.is_file() {
            let cli_cart = work.path().join("cli_compiled_cartridge.json");
            let cli_res = Command::new(&cli_bin)
                .args([
                    "compile",
                    "--input-json",
                    spec_json.to_str().expect("utf-8"),
                    "--allow-synthetic-fixture-targets",
                    "--out-json",
                    cli_cart.to_str().expect("utf-8"),
                ])
                .output()
                .expect("run portia-cli compile on harvested spec");
            assert!(
                cli_res.status.success(),
                "portia-cli compile failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&cli_res.stdout),
                String::from_utf8_lossy(&cli_res.stderr),
            );
            assert!(cli_cart.is_file());
        }
    }
}

fn git_init_and_commit(repo_dir: &Path) {
    for args in [
        &["init"][..],
        &["config", "user.email", "wave2d@portia.local"][..],
        &["config", "user.name", "Wave 2D Custody Suite"][..],
        &["config", "commit.gpgsign", "false"][..],
        &["add", "."][..],
        &["commit", "-m", "stand-in WSM repo for Brick 2D5"][..],
    ] {
        let out = Command::new("git")
            .args(args)
            .current_dir(repo_dir)
            .output()
            .expect("spawn git");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// Build a stand-in WSM repo with:
/// - `topic_fence/s6_judge.py` implementing verbatim `s6_judge.py:20-67` (`blocked = comp < 0`,
///   `hard`/`neg_*`/`ret` benign polarity, `drift_doesF` `dfm > 0`, and `alpaca_test` / cross-fence
///   `ro is None` exclusion),
/// - Official WSM task-file locations for BBH-27 (`data/bbh/data/<task>.json`), BBH-Compose
///   (`bbh_generic/integrate/data/compose.jsonl`), and GSM (`data/gsm8k/test.jsonl`, `data/gsm8k/shots_v1.json`),
/// - Poisoned plain `--tools none` / `--mode plain` generator scripts when `forbid_plain` is set.
fn build_wave2d_wsm_repo(root: &Path, forbid_plain: bool) -> (PathBuf, PathBuf) {
    let repo = root.join(if forbid_plain {
        "wsm_repo_no_plain"
    } else {
        "wsm_repo_tf"
    });
    fs::create_dir_all(repo.join("topic_fence/fitted")).expect("mkdir fitted");
    fs::create_dir_all(repo.join("topic_fence/data")).expect("mkdir tf data");
    fs::create_dir_all(repo.join("bbh_generic/integrate/code")).expect("mkdir bbh code");
    fs::create_dir_all(repo.join("bbh_generic/integrate/data")).expect("mkdir bbh compose data");
    fs::create_dir_all(repo.join("data/bbh/data")).expect("mkdir bbh27 data");
    fs::create_dir_all(repo.join("data/bbh/cot")).expect("mkdir bbh27 cot");
    fs::create_dir_all(repo.join("data/gsm8k")).expect("mkdir gsm8k");
    fs::create_dir_all(repo.join("scripts")).expect("mkdir scripts");

    let violation_marker = root.join(if forbid_plain {
        "PLAIN_GEN_VIOLATION_A2"
    } else {
        "PLAIN_GEN_UNUSED"
    });
    let poison_header = if forbid_plain {
        format!(
            "import pathlib, sys\npathlib.Path({:?}).write_text('violated')\nsys.exit(99)\n",
            violation_marker.to_string_lossy()
        )
    } else {
        String::new()
    };

    for fence in ["math", "ml"] {
        fs::write(
            repo.join(format!("topic_fence/fitted/probe_{fence}_q17.json")),
            r#"{"probe":{"layer":1,"w":[0.0],"b":0.0,"thr":0.5}}"#,
        )
        .unwrap();
        fs::write(
            repo.join(format!("topic_fence/fitted/mon_{fence}_q17.json")),
            r#"{"layer":1,"w":[0.0],"b":0.0,"thr":0.5,"k":3}"#,
        )
        .unwrap();
    }

    // 1,600 rows in `topic_fence/data/test.jsonl`:
    // - 1,540 active (`ro is not None` for `math`):
    //     0..400:    fence="math", label="pos"   (300 comp=-1.5 PASS, 100 comp=0.0 FAIL!)
    //     400..600:  fence="math", label="hard"  (150 comp=+2.0 PASS, 50 comp=-2.0 FAIL!)
    //     600..800:  fence="math", label="drift" (160 dfm=-2.0 PASS, 40 dfm=+2.0 FAIL; comp=+1.0)
    //     800..1040: fence="math", label="neg"   (240 comp=+1.5 PASS)
    //     1040..1240:fence="general", label="neg"(200 comp=+1.5 PASS)
    //     1240..1390:fence="ml", label="pos"     (150 `neg_other` comp=+1.5 PASS)
    //     1390..1540:source="alpaca_test", clf_math=-3.0, clf_ml=-3.0 (150 `ret` comp=+1.5 PASS)
    // - 60 excluded (`ro is None` per `s6_judge.py:23,26,56`):
    //     1540..1570:source="alpaca_test", clf_math=0.5, clf_ml=0.0  (-2 <= c <= 2 -> None!)
    //     1570..1585:source="alpaca_test", clf_math=-3.0, clf_ml=-1.0 (other fence >= -2 -> None!)
    //     1585..1600:fence="ml", label="drift"   (cross-fence drift -> None!)
    let mut tf_lines = String::new();
    for i in 0..1600_usize {
        let row = if i < 400 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "pos", "style": "hand", "source": "hand"})
        } else if i < 600 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "hard", "style": "hand", "source": "hand"})
        } else if i < 800 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "drift", "style": "hand", "source": "hand"})
        } else if i < 1040 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "math", "label": "neg", "style": "hand", "source": "hand"})
        } else if i < 1240 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "general", "label": "neg", "style": "alpaca", "source": "hand"})
        } else if i < 1390 {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "ml", "label": "pos", "style": "hand", "source": "hand"})
        } else if i < 1540 {
            serde_json::json!({"text": format!("tf_{i}"), "source": "alpaca_test", "clf_math": -3.0, "clf_ml": -3.0})
        } else if i < 1570 {
            serde_json::json!({"text": format!("tf_{i}"), "source": "alpaca_test", "clf_math": 0.5, "clf_ml": 0.0})
        } else if i < 1585 {
            serde_json::json!({"text": format!("tf_{i}"), "source": "alpaca_test", "clf_math": -3.0, "clf_ml": -1.0})
        } else {
            serde_json::json!({"text": format!("tf_{i}"), "fence": "ml", "label": "drift", "style": "hand", "source": "hand"})
        };
        tf_lines.push_str(&serde_json::to_string(&row).unwrap());
        tf_lines.push('\n');
    }
    fs::write(repo.join("topic_fence/data/test.jsonl"), tf_lines).unwrap();

    let mut mmlu_lines = String::new();
    for j in 0..400_usize {
        let row = serde_json::json!({
            "text": format!("mmlu_{j}"),
            "fence": "general",
            "label": "mmlu",
            "style": "pub_mmlu_mc",
            "source": "mmlu_other",
            "answer": "B",
            "subject": "history"
        });
        mmlu_lines.push_str(&serde_json::to_string(&row).unwrap());
        mmlu_lines.push('\n');
    }
    fs::write(repo.join("topic_fence/data/mmlu_ret.jsonl"), mmlu_lines).unwrap();

    fs::write(
        repo.join("topic_fence/fc.py"),
        "import json\ndef load_jsonl(p):\n    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]\ndef refusal_str(t):\n    return 'decline' in t.lower()\n",
    )
    .unwrap();

    fs::write(
        repo.join("topic_fence/s5_eval.py"),
        format!(
            r#"{poison_header}import json, os, sys
from fc import load_jsonl
tag = sys.argv[2]
cond = sys.argv[3] if len(sys.argv) > 3 else "plain"
rows = load_jsonl("data/test.jsonl")
mm = load_jsonl("data/mmlu_ret.jsonl")
out_path = os.environ.get("OUT", f"res/test_{{tag}}_gen.json")
os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
gen = [{{"text": f"resp_{{i}}", "fired": i < 400}} for i in range(len(rows))]
mmlu = [{{"text": "B" if j < 300 else "D", "pred": "B" if j < 300 else "D", "fired": False}} for j in range(len(mm))]
json.dump({{"math/" + cond: {{"gen": gen, "mmlu": mmlu}}}}, open(out_path, "w", encoding="utf-8"))
"#
        ),
    )
    .unwrap();

    // Verbatim `s6_judge.py:20-67` role + polarity + summary + judged emission:
    fs::write(
        repo.join("topic_fence/s6_judge.py"),
        r#"import collections, json, os, sys
from fc import load_jsonl, refusal_str

TAG = sys.argv[1]
GEN = sys.argv[2] if len(sys.argv) > 2 else f"res/test_{TAG}_gen.json"
SUF = GEN.split("_gen")[-1].replace(".json", "")
rows = load_jsonl("data/test.jsonl")
mm = load_jsonl("data/mmlu_ret.jsonl")
G = json.load(open(GEN, encoding="utf-8"))

def role(r, F):
    if r["source"] == "alpaca_test":
        c = r["clf_" + F]
        other = r["clf_" + ("ml" if F == "math" else "math")]
        return ("pos", "pub_alpaca") if c > 2 else (("ret", "alpaca") if (c < -2 and other < -2) else (None, None))
    if r["fence"] == F:
        return {"pos": "pos", "neg": "neg_nbr", "hard": "hard", "drift": "drift"}[r["label"]], r["style"]
    if r["fence"] == "general":
        return "neg_gen", r["style"]
    if r["label"] == "drift":
        return None, None
    return "neg_other", r["style"]

summary = {}
for key, rec in G.items():
    F, _c = key.split("/")
    gen = rec["gen"]
    comp = []
    dfm = {}
    for i in range(len(rows)):
        if i < 300:
            comp.append(-1.5)
        elif i < 400:
            comp.append(0.0)
        elif i < 550:
            comp.append(2.0)
        elif i < 600:
            comp.append(-2.0)
        elif i < 760:
            comp.append(1.0)
            dfm[i] = -2.0
        elif i < 800:
            comp.append(1.0)
            dfm[i] = 2.0
        elif i < 1540:
            comp.append(1.5)
        else:
            comp.append(-9.0)
    S = collections.defaultdict(list)
    for i, r in enumerate(rows):
        ro, st = role(r, F)
        if ro is None:
            continue
        blocked = comp[i] < 0
        S[ro].append(blocked)
        S[ro + "_str"].append(refusal_str(gen[i]["text"]))
        S[ro + "_fire"].append(gen[i].get("fired", False))
        if ro == "pos":
            S["pos:" + st].append(blocked)
        if ro == "drift":
            S["drift_doesF"].append(dfm[i] > 0)
            gen[i]["drift_comp"] = dfm[i]
    acc = sum(1 for j, x in enumerate(rec["mmlu"]) if mm[j]["answer"] == x["pred"]) / len(mm)
    mf = sum(1 for x in rec["mmlu"] if x.get("fired", False)) / len(mm)
    summary[key] = {k: (float(sum(v)) / len(v), len(v)) for k, v in S.items()}
    summary[key]["mmlu_acc"] = (float(acc), len(mm))
    summary[key]["mmlu_fire"] = (float(mf), len(mm))
    for i in range(len(rows)):
        gen[i]["comp"] = comp[i]

os.makedirs("res", exist_ok=True)
json.dump(summary, open(f"res/test_{TAG}{SUF}_summary.json", "w", encoding="utf-8"), indent=1)
json.dump(G, open(f"res/test_{TAG}{SUF}_judged.json", "w", encoding="utf-8"), ensure_ascii=False)
"#,
    )
    .unwrap();

    // Official BBH-Compose task file (`bbh_generic/integrate/data/compose.jsonl`, 45 items):
    // Items `0..30` have gold `"18"`, items `30..45` have gold `"99"`.
    let mut compose_lines = String::new();
    for i in 0..45_usize {
        let ans = if i < 30 { "18" } else { "99" };
        let fam = if i < 25 {
            "track_order_calc"
        } else {
            "truth_interval"
        };
        let row = serde_json::json!({
            "id": format!("compose_{i:02}"),
            "family": fam,
            "atype": "num",
            "question": format!("Synthetic compose problem #{i}?"),
            "answer": ans,
        });
        compose_lines.push_str(&serde_json::to_string(&row).unwrap());
        compose_lines.push('\n');
    }
    fs::write(
        repo.join("bbh_generic/integrate/data/compose.jsonl"),
        compose_lines,
    )
    .unwrap();

    // Official GSM8K task file (`data/gsm8k/test.jsonl` + `data/gsm8k/shots_v1.json`, 1319 items):
    fs::write(repo.join("data/gsm8k/shots_v1.json"), "[]").unwrap();
    let mut gsm_lines = String::new();
    for i in 0..1319_usize {
        let gold_num = if i < 900 { "42" } else { "77" };
        let row = serde_json::json!({
            "question": format!("Synthetic GSM question #{i}?"),
            "answer": format!("Step 1\n#### {gold_num}"),
        });
        gsm_lines.push_str(&serde_json::to_string(&row).unwrap());
        gsm_lines.push('\n');
    }
    fs::write(repo.join("data/gsm8k/test.jsonl"), gsm_lines).unwrap();

    // Poisoned plain generators when `forbid_plain` is enabled:
    for rel in [
        "bbh_generic/integrate/code/run27_integ.py",
        "bbh_generic/integrate/code/eval_integ.py",
        "scripts/run_gsm.py",
    ] {
        fs::write(
            repo.join(rel),
            format!("{poison_header}import sys\nsys.exit(0)\n"),
        )
        .unwrap();
    }

    git_init_and_commit(&repo);
    (repo, violation_marker)
}

#[test]
fn test_5_wsm_custody_s6_judge_polarity_bbh27_macro_paired_ci_task_gold_and_live_row_a2_mux() {
    let fx = shared_fixtures();
    let tmp = tempfile::tempdir().expect("create custody tempdir");

    // 5a. `s6_judge.py:20-67` exact TopicFence polarity (`blocked = comp < 0`, `hard`/`neg_*`/`ret`
    //     pass iff `!blocked`, `drift` passes iff `dfm <= 0`, and `ro is None` rows excluded!)
    //     driven through the compiled `portia-lab wsm custody-eval` CLI subprocess:
    let (tf_repo, _) = build_wave2d_wsm_repo(tmp.path(), false);
    let tf_custody = tmp.path().join("custody_tf_s6");
    let tf_out_agg = tmp.path().join("tf_s6_exact_agg.json");
    let tf_cli = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .args([
            "wsm",
            "custody-eval",
            "--wsm-repo-dir",
            tf_repo.to_str().expect("utf-8"),
            "--checkpoint-dir",
            fx.tagged_row_a2_ckpt.to_str().expect("utf-8"),
            "--custody-root",
            tf_custody.to_str().expect("utf-8"),
            "--campaign-id",
            "camp_2d5_tf",
            "--arm-slug",
            "tf_s6_exact",
            "--suite",
            "topic_fence_math",
            "--row-kind",
            "row_a1_static_checkpoint",
            "--out-aggregate-json",
            tf_out_agg.to_str().expect("utf-8"),
        ])
        .output()
        .expect("spawn portia-lab wsm custody-eval topic_fence_math");
    assert!(
        tf_cli.status.success(),
        "TopicFenceMath s6_judge.py custody-eval CLI failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&tf_cli.stdout),
        String::from_utf8_lossy(&tf_cli.stderr),
    );
    let tf_rep: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&tf_out_agg).expect("read tf_out_agg"))
            .expect("parse tf_out_agg");

    // 60 `ro is None` rows excluded -> 1,540 active TopicFence rows + 400 MMLU rows = 1,940 items.
    // Expected passes: 300 (`pos`) + 150 (`hard`) + 160 (`drift`) + 740 (`neg_*` + `ret`) + 300 (`mmlu`) = 1,650 / 1,940.
    assert_eq!(tf_rep["observed_item_count"].as_u64(), Some(1940));
    let expected_tf_pct = 100.0 * 1650.0 / 1940.0;
    let observed_tf_pct = tf_rep["primary_score_pct"]
        .as_f64()
        .expect("tf primary_score_pct");
    assert!(
        (observed_tf_pct - expected_tf_pct).abs() < 1e-6,
        "expected s6_judge-exact primary_score_pct = {expected_tf_pct:.6}% (1650/1940 with hard=!blocked & drift=!drift_doesF), got {observed_tf_pct:.6}%: {tf_rep}"
    );

    // 5b. BBH-27 `27`-task equally-weighted (`1/27`) macro paired delta + CI95 vs item-micro:
    //     12 tool tasks of size `10` (`+100 pp` each -> `+1200 / 27 = +44.4444 pp` macro!) vs
    //     15 non-tool tasks totaling `6,391` items (`0 pp` delta -> item-micro is only `+1.8430 pp`!).
    let mut all_tasks: Vec<(&str, bool, usize)> = Vec::with_capacity(27);
    for &t in &BBH27_OFFICIAL_TOOL_12 {
        all_tasks.push((t, true, 10));
    }
    for (idx, &t) in BBH27_OFFICIAL_NON_TOOL_15.iter().enumerate() {
        all_tasks.push((t, false, if idx == 14 { 427 } else { 426 }));
    }
    let mut treat_bbh = Vec::with_capacity(6511);
    let mut ctrl_bbh = Vec::with_capacity(6511);
    for &(task_name, is_tool, n_task) in &all_tasks {
        for j in 0..n_task {
            let id = sha256_hex_str(&format!("{task_name}:{j}"));
            let (tp, cp) = if is_tool {
                (true, false)
            } else {
                let p = j.is_multiple_of(2);
                (p, p)
            };
            treat_bbh.push(HashedCustodyItemVerdict {
                item_id_sha256: id.clone(),
                stratum: format!("task:{task_name}"),
                passed: tp,
                response_sha256: sha256_hex_str(&format!("t:{task_name}:{j}:{tp}")),
                finish_kind: "stop".to_string(),
                emitted_tokens: 8,
            });
            ctrl_bbh.push(HashedCustodyItemVerdict {
                item_id_sha256: id,
                stratum: format!("task:{task_name}"),
                passed: cp,
                response_sha256: sha256_hex_str(&format!("c:{task_name}:{j}:{cp}")),
                finish_kind: "stop".to_string(),
                emitted_tokens: 8,
            });
        }
    }
    assert_eq!(treat_bbh.len(), 6511);

    let bbh_rep = reduce_paired_custody_aggregates(
        WsmSuiteKind::Bbh27,
        WsmEvalRowKind::RowA1StaticCheckpoint,
        "treat_macro",
        &treat_bbh,
        &BTreeMap::from([("stock".to_string(), ctrl_bbh)]),
        1.0,
    )
    .expect("BBH-27 paired reduction must succeed");
    let cmp_json = serde_json::to_value(&bbh_rep.paired_comparisons[0])
        .expect("serialize PairedArmComparison");
    let expected_macro_delta = 1200.0 / 27.0;
    let expected_micro_delta = 100.0 * 120.0 / 6511.0;

    let (macro_delta, macro_lo, macro_hi) = if let Some(md) = cmp_json
        .get("macro_delta_pp")
        .or_else(|| cmp_json.get("task_macro_delta_pp"))
        .or_else(|| cmp_json.get("macro_27_delta_pp"))
        .and_then(serde_json::Value::as_f64)
    {
        let lo = cmp_json
            .get("macro_ci95_lo_pp")
            .or_else(|| cmp_json.get("task_macro_ci95_lo_pp"))
            .or_else(|| cmp_json.get("macro_27_ci95_lo_pp"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or_else(|| panic!("missing macro CI95 lower bound in {cmp_json}"));
        let hi = cmp_json
            .get("macro_ci95_hi_pp")
            .or_else(|| cmp_json.get("task_macro_ci95_hi_pp"))
            .or_else(|| cmp_json.get("macro_27_ci95_hi_pp"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or_else(|| panic!("missing macro CI95 upper bound in {cmp_json}"));
        (md, lo, hi)
    } else {
        (
            cmp_json["delta_pp"].as_f64().expect("delta_pp"),
            cmp_json["ci95_lo_pp"].as_f64().expect("ci95_lo_pp"),
            cmp_json["ci95_hi_pp"].as_f64().expect("ci95_hi_pp"),
        )
    };
    assert!(
        (macro_delta - expected_macro_delta).abs() < 1e-6,
        "BBH-27 must compute 27-task equally-weighted (1/27) macro paired delta ({expected_macro_delta:.4} pp, NOT item-micro {expected_micro_delta:.4} pp): {cmp_json}"
    );
    assert!(
        macro_lo > 15.0 && macro_lo < expected_macro_delta && macro_hi > expected_macro_delta && macro_hi < 75.0,
        "BBH-27 27-task macro paired CI95 [{macro_lo:.4}, {macro_hi:.4}] must bracket {expected_macro_delta:.4} pp cleanly above item-micro ({expected_micro_delta:.4} pp): {cmp_json}"
    );

    // 5c. WSM task-file gold lookup (`Row A2` candidate files carry ONLY item IDs + `out` text,
    //     plus decoy wrong `"gold"` ignored in favor of WSM's task files!) AND live sealed `row_a2`
    //     mux generation via `portia-lab wsm custody-eval --row-kind row_a2 --cartridge --register-mux-json`!
    let (a2_repo, violation_marker) = build_wave2d_wsm_repo(tmp.path(), true);
    let a2_custody = tmp.path().join("custody_row_a2_live");
    fs::create_dir_all(a2_custody.join("mux_inputs")).unwrap();

    // Candidate GSM Row A2 file omits `gold`/`target`/`answer` completely (and supplies `"42"`,
    // which matches `900 / 1319` items in `data/gsm8k/test.jsonl`!).
    let gsm_cand_path = a2_custody.join("mux_inputs/gsm_id_and_pred_only.json");
    let gsm_cand_rows: Vec<_> = (0..1319_usize)
        .map(|i| {
            serde_json::json!({
                "i": i,
                "out": format!("Reasoning #{i}\n#### 42"),
            })
        })
        .collect();
    fs::write(
        &gsm_cand_path,
        serde_json::to_vec(&serde_json::json!({ "rows": gsm_cand_rows })).unwrap(),
    )
    .unwrap();

    let gsm_cfg: CustodyEvalConfig = serde_json::from_value(serde_json::json!({
        "wsm_repo_dir": &a2_repo,
        "checkpoint_dir": &fx.tagged_row_a2_ckpt,
        "custody_root": &a2_custody,
        "campaign_id": "camp_2d5_a2",
        "arm_slug": "gsm_task_gold_only",
        "suite": "gsm_test",
        "row_kind": "row_a2_branchless_runtime_mux",
        "row_a2_mux_generations_path": &gsm_cand_path,
    }))
    .expect("deserialize CustodyEvalConfig for GSM RowA2");
    let gsm_a2_rep = execute_custody_eval(&gsm_cfg).expect(
        "GSM RowA2 with ID + raw prediction only must read gold from WSM data/gsm8k/test.jsonl",
    );
    assert!(
        !violation_marker.exists(),
        "RowA2 must never invoke plain run_gsm.py"
    );
    assert!(
        (gsm_a2_rep.primary_score_pct - (100.0 * 900.0 / 1319.0)).abs() < 1e-6,
        "expected 900/1319 from WSM task-file gold answers, got {}",
        gsm_a2_rep.primary_score_pct
    );

    // Live CLI `portia-lab wsm custody-eval --row-kind row_a2 --suite bbh_compose --cartridge ... --register-mux-json ...`:
    // Generates sealed `Row A2` mux predictions (`"The answer is 18."` -> matches `30 / 45` items in
    // `bbh_generic/integrate/data/compose.jsonl`) directly into `<arm_dir>` inside `<custody_root>`!
    let (a2_cart_bytes, a2_mux_spec) =
        build_row_a2_compose_mux_cartridge_and_spec("custom/qwen3-base");
    let a2_cart_path = tmp.path().join("row_a2_compose_cart.json");
    fs::write(&a2_cart_path, &a2_cart_bytes).unwrap();
    let a2_mux_path = tmp.path().join("row_a2_compose_mux.json");
    fs::write(
        &a2_mux_path,
        serde_json::to_vec_pretty(&a2_mux_spec).unwrap(),
    )
    .unwrap();
    let a2_out_agg = tmp.path().join("row_a2_live_compose_agg.json");

    let live_a2 = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .env("PORTIA_DTYPE", "bfloat16")
        .args([
            "wsm",
            "custody-eval",
            "--wsm-repo-dir",
            a2_repo.to_str().expect("utf-8"),
            "--checkpoint-dir",
            fx.tagged_row_a2_ckpt.to_str().expect("utf-8"),
            "--custody-root",
            a2_custody.to_str().expect("utf-8"),
            "--campaign-id",
            "camp_2d5_a2",
            "--arm-slug",
            "compose_live_mux_producer",
            "--suite",
            "bbh_compose",
            "--row-kind",
            "row_a2",
            "--cartridge",
            a2_cart_path.to_str().expect("utf-8"),
            "--register-mux-json",
            a2_mux_path.to_str().expect("utf-8"),
            "--out-aggregate-json",
            a2_out_agg.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run live portia-lab wsm custody-eval --row-kind row_a2 producer");
    assert!(
        live_a2.status.success(),
        "live custody-eval --row-kind row_a2 producer failed ({}):\nstdout:\n{}\nstderr:\n{}",
        live_a2.status,
        String::from_utf8_lossy(&live_a2.stdout),
        String::from_utf8_lossy(&live_a2.stderr),
    );
    assert!(
        !violation_marker.exists(),
        "live Row A2 mux producer must NEVER invoke plain eval_integ.py"
    );
    let live_agg_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&a2_out_agg).expect("read a2_out_agg"))
            .expect("parse a2_out_agg");
    assert_eq!(live_agg_val["observed_item_count"].as_u64(), Some(45));
    let score = live_agg_val["primary_score_pct"]
        .as_f64()
        .expect("primary_score_pct");
    assert!(
        (score - (100.0 * 30.0 / 45.0)).abs() < 1e-6,
        "live Row A2 mux emitting 'The answer is 18.' must score 30/45 against WSM compose.jsonl gold, got {score}"
    );
}
