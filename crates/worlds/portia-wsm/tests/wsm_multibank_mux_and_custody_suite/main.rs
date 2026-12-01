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
//! 4. `wsm harvest` -> `portia-cli compile` round-trip: same-world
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
    category_v2::realize_native_category, is_category_v2_compile_input, TargetReadoutPolicy,
};
use portia_compiler::ir::bind_and_verify_activation_sidecar;
use portia_compiler::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::bpe::{QWEN3_EOS_ENDOFTEXT, QWEN3_IM_END, QWEN3_IM_START};
use portia_core::relay::protocol::sibling_deflation::BranchlessBankMuxWireSpec;
use portia_core::{LayerIndex, WireBankKey};
use portia_wsm::wsm_cmd::bf16_gate::default_live_bf16_background_prefixes;
use portia_wsm::wsm_cmd::custody_preflight::{WsmEvalRowKind, WsmSuiteKind};
use portia_wsm::wsm_cmd::custody_runner::{
    execute_custody_eval, reduce_paired_custody_aggregates, CustodyEvalConfig,
    HashedCustodyItemVerdict,
};
use portia_worlds_extra::category::{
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
    env!("CARGO_BIN_EXE_portia-wsm")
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

mod stream_and_harvest;
mod custody;
