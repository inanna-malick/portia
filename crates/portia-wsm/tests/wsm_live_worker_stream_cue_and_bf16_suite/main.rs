//! Zero-mock end-to-end subprocess CLI suite for `portia-lab wsm` (`Brick 2C5`), driving the
//! compiled `portia-lab` binary against real `scripts/portia_qwen_stdio_worker.py` child workers
//! on synthetic 2-layer `bf16` CPU `Qwen3ForCausalLM` checkpoints:
//! 1. `wsm stream`: single-PID in-place cartridge hot-reload across 3 epochs (`v0 -> v1 -> v2`),
//!    single-named-bank manifest selection (`ModePayload:Result`), stock `None -> "none"` Qwen3
//!    startup, and `--partition dev` default under `--independent-renderer` (`--partition fresh`
//!    opt-in).
//! 2. `wsm cue-falsifier`: `0`-token immediate-`<|im_end|>` rejection (`assistant_prefix` never
//!    prepended onto `reply.text`), per-root `completed_roots` counting (`N`, not `2N`), and
//!    `budget_exhausted_inconclusive` flagging on `LengthCapCensored`.
//! 3. `wsm bf16-gate`: live worker `inspect_bf16_forward` pass (`exit 0`, `gate_holds == true`,
//!    `>= 16` background prefixes) on a deep reverse-biased `bf16` diode cartridge vs non-zero CLI
//!    exit (`!status.success()`, `gate_holds == false`) on a leaky `SwiGLU` cartridge.

use portia_compiler::model_identity::compute_snapshot_compatibility_key;
use portia_compiler::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::bpe::{QWEN3_EOS_ENDOFTEXT, QWEN3_IM_END, QWEN3_IM_START};
use portia_core::provenance::ComputeDtype;
use portia_core::{LayerIndex, WireBankKey};
use portia_lab::wsm_cmd::CueFalsifierReport;
use safetensors::tensor::{Dtype, TensorView};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, Instant};
use tempfile::TempDir;

const SYNTH_VOCAB_SIZE: usize = 151_936;
const SYNTH_HIDDEN_SIZE: usize = 128;
const SYNTH_INTERMEDIATE_SIZE: usize = 256;
const SYNTH_NUM_LAYERS: usize = 2;
const SYNTH_NUM_Q_HEADS: usize = 2;
const SYNTH_NUM_KV_HEADS: usize = 1;
const SYNTH_HEAD_DIM: usize = 128;
const SYNTH_RMS_NORM_EPS: f64 = 1e-6;
const SYNTH_MODEL_FAMILY: &str = "custom/qwen3";

const QWEN3_TOOL_CALL_OPEN: usize = 151_657;
const QWEN3_TOOL_CALL_CLOSE: usize = 151_658;
const QWEN3_TOOL_RESP_OPEN: usize = 151_665;
const QWEN3_TOOL_RESP_CLOSE: usize = 151_666;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SynthCheckpointBehavior {
    /// Emits `[300, 301, 302, 303, 304, 305, 306, 307]` then `<|im_end|>` (`151645`) by default;
    /// when a cartridge steers post-`307` (`dim 39`) onto `dim 14`, terminates on `<|im_start|>`
    /// (`151644`, `next_turn_role_hallucination`).
    EightStepChainToImEnd,
    /// Emits `<|im_end|>` (`151645`) immediately at generation step `0` (`0` content tokens).
    ImmediateStepZeroImEnd,
    /// Loops `300 -> 301 -> ... -> 307 -> 300 ...` indefinitely without emitting any stop token.
    UnboundedShiftCycle,
}

#[derive(Debug, Deserialize)]
struct StreamIndexRow {
    epoch_dir_name: String,
    cartridge_sha256: Option<String>,
    anchor_delta: Option<serde_json::Value>,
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
        out.push_str(
            r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":["#,
        );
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
            } else {
                let _ = write!(out, r#""tok_{tid:06}":{tid}"#);
            }
        }
        out.push_str(r#"},"merges":[]}}"#);
        out
    })
}

/// Build orthogonal `bf16` weights for a 2-layer `Qwen3ForCausalLM` (`tie_word_embeddings = true`):
/// - `dim 63 = +4.0` across ALL `151,936` vocabulary rows (untouched by attention & MLP `down`),
///   giving a universal carrier so reverse-biased `bf16` diodes (`w_gate[63] = -32.0`) hit exact
///   IEEE-754 `-0.0` post-SiLU on every possible token sequence while leaky slots (`w_gate[63] > 0`)
///   fire on every possible token sequence.
/// - `dim 64 = +2.0` on all prompt-producible tokens (`0..256` and `151643..=151668`), `0.0` on
///   chain tokens `300..=307`, cleanly isolating step-`0` prompt-end routing from continuation steps.
/// - `dim 12`: `<|im_end|>` (`151645`), `dim 14`: `<|im_start|>` (`151644`).
/// - `dims 16..24` & `dims 32..40`: 8-step greedy shift chain `300 -> 301 -> ... -> 307`.
fn build_synthetic_qwen3_safetensors(behavior: SynthCheckpointBehavior) -> Vec<u8> {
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
    for (idx, fim_tid) in (151_659_usize..=151_664).enumerate() {
        let row = &mut embed[fim_tid * d..(fim_tid + 1) * d];
        row.fill(0.0);
        row[63] = 4.0;
        row[64] = 2.0;
        row[66 + idx] = 0.125;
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

    for k in 0..8_usize {
        set_row(
            &mut embed,
            300 + k,
            &[(16 + k, 5.0), (32 + k, 4.0), (63, 4.0)],
        );
    }

    let unit_norm_d = encode_bf16_slice(&vec![1.0_f32; d]);
    let unit_norm_hd = encode_bf16_slice(&vec![1.0_f32; SYNTH_HEAD_DIM]);

    let build_gentle_attn = || -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut q = vec![0.0_f32; q_rows * d];
        let mut k = vec![0.0_f32; kv_rows * d];
        let mut v = vec![0.0_f32; kv_rows * d];
        let mut o = vec![0.0_f32; d * q_rows];
        for c in 0..8_usize {
            q[c * d + (96 + c)] = 0.02;
            k[c * d + (96 + c)] = 0.02;
            v[(96 + c) * d + (96 + c)] = 0.02;
            o[(96 + c) * q_rows + (96 + c)] = 0.02;
        }
        (
            encode_bf16_slice(&q),
            encode_bf16_slice(&k),
            encode_bf16_slice(&v),
            encode_bf16_slice(&o),
        )
    };
    let (l0_q, l0_k, l0_v, l0_o) = build_gentle_attn();
    let (l1_q, l1_k, l1_v, l1_o) = build_gentle_attn();

    let build_mlp = |scale: f32| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut gate = vec![0.0_f32; ff * d];
        let mut up = vec![0.0_f32; ff * d];
        let mut down = vec![0.0_f32; d * ff];

        match behavior {
            SynthCheckpointBehavior::ImmediateStepZeroImEnd => {
                gate[64] = 2.5;
                up[64] = 2.5;
                down[12 * ff] = 6.0 * scale;
            }
            SynthCheckpointBehavior::EightStepChainToImEnd
            | SynthCheckpointBehavior::UnboundedShiftCycle => {
                gate[64] = 2.5;
                up[64] = 2.5;
                down[16 * ff] = 5.0 * scale;

                for k in 0..7_usize {
                    let slot = 1 + k;
                    gate[slot * d + (32 + k)] = 2.5;
                    up[slot * d + (32 + k)] = 2.5;
                    down[(16 + k + 1) * ff + slot] = 6.0 * scale;
                    down[(16 + k) * ff + slot] = -6.0 * scale;
                }

                let slot8 = 8_usize;
                gate[slot8 * d + 39] = 2.5;
                up[slot8 * d + 39] = 2.5;
                down[23 * ff + slot8] = -6.0 * scale;
                if behavior == SynthCheckpointBehavior::EightStepChainToImEnd {
                    down[12 * ff + slot8] = 6.0 * scale;
                } else {
                    down[16 * ff + slot8] = 6.0 * scale;
                }
            }
        }

        for c in 0..8_usize {
            let neg_slot = 16 + c;
            gate[neg_slot * d + 63] = -1.25;
            up[neg_slot * d + 63] = 0.5;
            down[(96 + c) * ff + neg_slot] = 0.0625 * scale;

            let pos_slot = 24 + c;
            gate[pos_slot * d + 63] = 0.5;
            up[pos_slot * d + 63] = 0.5;
            down[(104 + c) * ff + pos_slot] = 0.0625 * scale;
        }

        (
            encode_bf16_slice(&gate),
            encode_bf16_slice(&up),
            encode_bf16_slice(&down),
        )
    };

    let (l0_gate, l0_up, l0_down) = build_mlp(0.5);
    let (l1_gate, l1_up, l1_down) = build_mlp(0.5);
    let embed_bytes = encode_bf16_slice(&embed);

    let tensors: Vec<(&str, Vec<usize>, &[u8])> = vec![
        ("model.embed_tokens.weight", vec![SYNTH_VOCAB_SIZE, d], &embed_bytes),
        ("model.norm.weight", vec![d], &unit_norm_d),
        ("model.layers.0.input_layernorm.weight", vec![d], &unit_norm_d),
        ("model.layers.0.post_attention_layernorm.weight", vec![d], &unit_norm_d),
        ("model.layers.0.self_attn.q_proj.weight", vec![q_rows, d], &l0_q),
        ("model.layers.0.self_attn.k_proj.weight", vec![kv_rows, d], &l0_k),
        ("model.layers.0.self_attn.v_proj.weight", vec![kv_rows, d], &l0_v),
        ("model.layers.0.self_attn.o_proj.weight", vec![d, q_rows], &l0_o),
        ("model.layers.0.self_attn.q_norm.weight", vec![SYNTH_HEAD_DIM], &unit_norm_hd),
        ("model.layers.0.self_attn.k_norm.weight", vec![SYNTH_HEAD_DIM], &unit_norm_hd),
        ("model.layers.0.mlp.gate_proj.weight", vec![ff, d], &l0_gate),
        ("model.layers.0.mlp.up_proj.weight", vec![ff, d], &l0_up),
        ("model.layers.0.mlp.down_proj.weight", vec![d, ff], &l0_down),
        ("model.layers.1.input_layernorm.weight", vec![d], &unit_norm_d),
        ("model.layers.1.post_attention_layernorm.weight", vec![d], &unit_norm_d),
        ("model.layers.1.self_attn.q_proj.weight", vec![q_rows, d], &l1_q),
        ("model.layers.1.self_attn.k_proj.weight", vec![kv_rows, d], &l1_k),
        ("model.layers.1.self_attn.v_proj.weight", vec![kv_rows, d], &l1_v),
        ("model.layers.1.self_attn.o_proj.weight", vec![d, q_rows], &l1_o),
        ("model.layers.1.self_attn.q_norm.weight", vec![SYNTH_HEAD_DIM], &unit_norm_hd),
        ("model.layers.1.self_attn.k_norm.weight", vec![SYNTH_HEAD_DIM], &unit_norm_hd),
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

fn write_synthetic_qwen3_checkpoint(dir: &Path, behavior: SynthCheckpointBehavior) {
    fs::create_dir_all(dir).expect("create synthetic checkpoint dir");
    let config_json = serde_json::to_vec_pretty(&serde_json::json!({
        "_name_or_path": SYNTH_MODEL_FAMILY,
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
    }))
    .expect("serialize config.json");
    fs::write(dir.join("config.json"), &config_json).expect("write config.json");

    fs::write(
        dir.join("tokenizer.json"),
        build_synthetic_qwen3_tokenizer_json().as_bytes(),
    )
    .expect("write tokenizer.json");

    let tokenizer_config = serde_json::to_vec_pretty(&serde_json::json!({
        "add_bos_token": false,
        "add_prefix_space": false,
        "bos_token": null,
        "clean_up_tokenization_spaces": false,
        "eos_token": "<|im_end|>",
        "model_max_length": 2048,
        "pad_token": "<|endoftext|>",
        "tokenizer_class": "Qwen2Tokenizer",
        "unk_token": null,
    }))
    .expect("serialize tokenizer_config.json");
    fs::write(dir.join("tokenizer_config.json"), &tokenizer_config)
        .expect("write tokenizer_config.json");

    let model_bytes = build_synthetic_qwen3_safetensors(behavior);
    fs::write(dir.join("model.safetensors"), &model_bytes).expect("write model.safetensors");
}

/// Build a deep reverse-biased `bf16` silent diode cartridge (`w_gate[63] = -32.0`, so post-RMSNorm
/// `gate <= -128.0` rounds `F.silu(gate)` to exact IEEE-754 `-0.0` across all `151,936` vocab rows).
fn build_silent_diode_cartridge_bytes(ckpt_dir: &Path, up_scale: f32) -> Vec<u8> {
    let d = SYNTH_HIDDEN_SIZE;
    let compat = compute_snapshot_compatibility_key(
        ckpt_dir,
        Some(SYNTH_MODEL_FAMILY),
        ComputeDtype::Bfloat16,
        None,
    )
    .expect("compute compatibility key");

    let mut gate_row = vec![0.0_f32; d];
    gate_row[63] = -32.0;
    let mut up_row = vec![0.0_f32; d];
    up_row[70] = up_scale;
    let mut w_down = vec![vec![0.0_f32; 2]; d];
    w_down[70] = vec![0.25, -0.25];

    let manifest = WireCartridgeManifestJson {
        model_id: Some(SYNTH_MODEL_FAMILY.to_string()),
        checkpoint_compatibility: Some(compat),
        base_intermediate_size: SYNTH_INTERMEDIATE_SIZE,
        widened_slots: 2,
        permanent_static: BTreeMap::from([(
            LayerIndex::new(0),
            vec![WireSlotEntryJson {
                slot_lo: SYNTH_INTERMEDIATE_SIZE,
                slot_hi: SYNTH_INTERMEDIATE_SIZE + 2,
                w_gate: vec![gate_row.clone(), gate_row],
                w_up: vec![up_row.clone(), up_row],
                w_down,
                ..Default::default()
            }],
        )]),
        ..Default::default()
    };
    manifest
        .to_json_compact()
        .expect("serialize silent cartridge")
        .into_bytes()
}

/// Build a single-named-bank cartridge (`banks["ModePayload:Result"]`, `permanent_static` empty)
/// flipping post-`307` (`dim 39`) from `<|im_end|>` (`151645`, `dim 12`) to `<|im_start|>`
/// (`151644`, `dim 14` -> `next_turn_role_hallucination`), proving both in-place reload and
/// single-named-bank selection on the live worker.
fn build_single_named_bank_role_flip_cartridge_bytes(ckpt_dir: &Path) -> Vec<u8> {
    let d = SYNTH_HIDDEN_SIZE;
    let compat = compute_snapshot_compatibility_key(
        ckpt_dir,
        Some(SYNTH_MODEL_FAMILY),
        ComputeDtype::Bfloat16,
        None,
    )
    .expect("compute compatibility key");

    let mut gate_row = vec![0.0_f32; d];
    gate_row[39] = 3.0;
    let mut up_row = vec![0.0_f32; d];
    up_row[39] = 3.0;
    let mut w_down = vec![vec![0.0_f32; 2]; d];
    w_down[14] = vec![20.0, 20.0];
    w_down[12] = vec![-20.0, -20.0];

    let bank_key: WireBankKey =
        serde_json::from_value(serde_json::json!("ModePayload:Result")).expect("parse WireBankKey");
    let manifest = WireCartridgeManifestJson {
        model_id: Some(SYNTH_MODEL_FAMILY.to_string()),
        checkpoint_compatibility: Some(compat),
        base_intermediate_size: SYNTH_INTERMEDIATE_SIZE,
        widened_slots: 2,
        banks: BTreeMap::from([(
            bank_key,
            BTreeMap::from([(
                LayerIndex::new(0),
                vec![WireSlotEntryJson {
                    slot_lo: SYNTH_INTERMEDIATE_SIZE,
                    slot_hi: SYNTH_INTERMEDIATE_SIZE + 2,
                    w_gate: vec![gate_row.clone(), gate_row],
                    w_up: vec![up_row.clone(), up_row],
                    w_down,
                    ..Default::default()
                }],
            )]),
        )]),
        ..Default::default()
    };
    manifest
        .to_json_compact()
        .expect("serialize single-named-bank cartridge")
        .into_bytes()
}

/// Build an intentionally leaky `bf16` cartridge (`w_gate[63] = +8.0`, `w_up[63] = +8.0`) that
/// fires across every background prefix token and flips `argmax_token_id` onto `<|im_end|>`.
fn build_leaky_bf16_cartridge_bytes(ckpt_dir: &Path) -> Vec<u8> {
    let d = SYNTH_HIDDEN_SIZE;
    let compat = compute_snapshot_compatibility_key(
        ckpt_dir,
        Some(SYNTH_MODEL_FAMILY),
        ComputeDtype::Bfloat16,
        None,
    )
    .expect("compute compatibility key");

    let mut gate_row = vec![0.0_f32; d];
    gate_row[63] = 8.0;
    let mut up_row = vec![0.0_f32; d];
    up_row[63] = 8.0;
    let mut w_down = vec![vec![0.0_f32; 2]; d];
    w_down[12] = vec![16.0, 16.0];
    w_down[16] = vec![-16.0, -16.0];

    let manifest = WireCartridgeManifestJson {
        model_id: Some(SYNTH_MODEL_FAMILY.to_string()),
        checkpoint_compatibility: Some(compat),
        base_intermediate_size: SYNTH_INTERMEDIATE_SIZE,
        widened_slots: 2,
        permanent_static: BTreeMap::from([(
            LayerIndex::new(0),
            vec![WireSlotEntryJson {
                slot_lo: SYNTH_INTERMEDIATE_SIZE,
                slot_hi: SYNTH_INTERMEDIATE_SIZE + 2,
                w_gate: vec![gate_row.clone(), gate_row],
                w_up: vec![up_row.clone(), up_row],
                w_down,
                ..Default::default()
            }],
        )]),
        ..Default::default()
    };
    manifest
        .to_json_compact()
        .expect("serialize leaky cartridge")
        .into_bytes()
}

fn write_atomic_bytes(path: &Path, bytes: &[u8]) {
    let parent = path.parent().expect("parent directory");
    let tmp = parent.join(format!(
        ".{}.tmp.{}",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("cart"),
        std::process::id()
    ));
    fs::write(&tmp, bytes).expect("write temp file");
    fs::rename(&tmp, path).expect("atomic rename");
}

fn read_proc_state_and_ppid(pid: u32) -> Option<(char, u32)> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let (_comm_prefix, after_comm) = stat.rsplit_once(") ")?;
    let mut parts = after_comm.split_whitespace();
    let state = parts.next()?.chars().next()?;
    let ppid = parts.next()?.parse::<u32>().ok()?;
    Some((state, ppid))
}

fn is_non_zombie_descendant_of(pid: u32, ancestor_pid: u32) -> bool {
    let Some((state, mut cur_ppid)) = read_proc_state_and_ppid(pid) else {
        return false;
    };
    if state == 'Z' {
        return false;
    }
    for _ in 0..16 {
        if cur_ppid == ancestor_pid {
            return true;
        }
        if cur_ppid <= 1 {
            return false;
        }
        let Some((_, next_ppid)) = read_proc_state_and_ppid(cur_ppid) else {
            return false;
        };
        cur_ppid = next_ppid;
    }
    false
}

/// Discover live (non-zombie) `portia_qwen_stdio_worker.py` OS process IDs spawned under `parent_pid`.
fn live_qwen_worker_pids_for_checkpoint(parent_pid: u32, ckpt_dir: &Path) -> Vec<u32> {
    let ckpt_str = ckpt_dir.to_str().expect("utf-8 checkpoint dir");
    let Ok(entries) = fs::read_dir("/proc") else {
        return Vec::new();
    };
    let mut pids = Vec::new();
    for entry in entries.flatten() {
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        let Ok(pid) = name.parse::<u32>() else {
            continue;
        };
        if !is_non_zombie_descendant_of(pid, parent_pid) {
            continue;
        }
        let Ok(cmdline) = fs::read(entry.path().join("cmdline")) else {
            continue;
        };
        let args: Vec<&str> = cmdline
            .split(|&b| b == 0)
            .filter(|s| !s.is_empty())
            .filter_map(|s| std::str::from_utf8(s).ok())
            .collect();
        if args.first().is_some_and(|a| *a == "sh" || a.ends_with("/sh")) {
            continue;
        }
        let has_worker_script = args
            .iter()
            .any(|a| a.ends_with("portia_qwen_stdio_worker.py"));
        let has_ckpt = args.contains(&ckpt_str);
        if has_worker_script && has_ckpt {
            pids.push(pid);
        }
    }
    pids.sort_unstable();
    pids
}

fn count_complete_jsonl_lines(path: &Path) -> usize {
    let Ok(raw) = fs::read_to_string(path) else {
        return 0;
    };
    raw.lines().filter(|l| !l.trim().is_empty()).count()
}

fn current_epoch_dir_name(run_dir: &Path) -> Option<String> {
    let target = fs::read_link(run_dir.join("current")).ok()?;
    target.file_name()?.to_str().map(str::to_owned)
}

fn wait_for_epoch_first_result_and_sample_pid(
    child: &mut Child,
    run_dir: &Path,
    ckpt_dir: &Path,
    expected_epoch_prefix: &str,
    seen_pids: &mut BTreeSet<u32>,
    timeout: Duration,
) -> u32 {
    let deadline = Instant::now() + timeout;
    let parent_pid = child.id();
    loop {
        for pid in live_qwen_worker_pids_for_checkpoint(parent_pid, ckpt_dir) {
            seen_pids.insert(pid);
        }
        if let Some(dir_name) = current_epoch_dir_name(run_dir) {
            if dir_name.starts_with(expected_epoch_prefix) {
                let results_path = run_dir.join("epochs").join(&dir_name).join("results.jsonl");
                if count_complete_jsonl_lines(&results_path) >= 1 {
                    let live = live_qwen_worker_pids_for_checkpoint(parent_pid, ckpt_dir);
                    for &pid in &live {
                        seen_pids.insert(pid);
                    }
                    assert_eq!(
                        live.len(),
                        1,
                        "expected exactly 1 live Qwen stdio worker during {dir_name}, found {live:?}"
                    );
                    return live[0];
                }
            }
        }
        if let Some(status) = child.try_wait().expect("poll portia-lab child") {
            panic!(
                "portia-lab wsm stream exited prematurely ({status}) before {expected_epoch_prefix} produced a result"
            );
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {expected_epoch_prefix} results.jsonl in {}",
            run_dir.display()
        );
        thread::sleep(Duration::from_millis(1));
    }
}

struct SharedSynthCheckpoints {
    _tmp: TempDir,
    base_chain_ckpt: PathBuf,
    chat_step0_imend_ckpt: PathBuf,
    chat_unbounded_loop_ckpt: PathBuf,
}

fn shared_checkpoints() -> &'static SharedSynthCheckpoints {
    static ENVS: OnceLock<SharedSynthCheckpoints> = OnceLock::new();
    ENVS.get_or_init(|| {
        let tmp = tempfile::tempdir().expect("create shared synthetic checkpoints dir");
        let base_chain_ckpt = tmp.path().join("tiny_qwen3_base_ckpt");
        let chat_step0_imend_ckpt = tmp.path().join("tiny_qwen3_chat_imend_ckpt");
        let chat_unbounded_loop_ckpt = tmp.path().join("tiny_qwen3_chat_loop_ckpt");

        write_synthetic_qwen3_checkpoint(
            &base_chain_ckpt,
            SynthCheckpointBehavior::EightStepChainToImEnd,
        );
        write_synthetic_qwen3_checkpoint(
            &chat_step0_imend_ckpt,
            SynthCheckpointBehavior::ImmediateStepZeroImEnd,
        );
        write_synthetic_qwen3_checkpoint(
            &chat_unbounded_loop_ckpt,
            SynthCheckpointBehavior::UnboundedShiftCycle,
        );

        SharedSynthCheckpoints {
            _tmp: tmp,
            base_chain_ckpt,
            chat_step0_imend_ckpt,
            chat_unbounded_loop_ckpt,
        }
    })
}

fn portia_lab_bin() -> &'static str {
    env!("CARGO_BIN_EXE_portia-lab")
}

#[test]
fn test_1_wsm_stream_single_pid_across_3_hot_reload_epochs_and_dev_partition_default() {
    let ckpts = shared_checkpoints();
    let work = tempfile::tempdir().expect("create stream test tempdir");
    let run_dir = work.path().join("stream_3_epochs");
    let watch_cartridge = work.path().join("live_watched_cartridge.json");

    let v0_bytes = build_silent_diode_cartridge_bytes(&ckpts.base_chain_ckpt, 0.25);
    let v1_bytes = build_silent_diode_cartridge_bytes(&ckpts.base_chain_ckpt, 0.75);
    let v2_bytes = build_single_named_bank_role_flip_cartridge_bytes(&ckpts.base_chain_ckpt);

    let v0_sha = sha256_hex_bytes(&v0_bytes);
    let v1_sha = sha256_hex_bytes(&v1_bytes);
    let v2_sha = sha256_hex_bytes(&v2_bytes);
    assert_ne!(v0_sha, v1_sha);
    assert_ne!(v1_sha, v2_sha);

    write_atomic_bytes(&watch_cartridge, &v0_bytes);

    let mut child = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .args([
            "wsm",
            "stream",
            "--run-dir",
            run_dir.to_str().expect("utf-8"),
            "--seed",
            "42",
            "--model",
            ckpts.base_chain_ckpt.to_str().expect("utf-8"),
            "--watch-cartridge",
            watch_cartridge.to_str().expect("utf-8"),
            "--max-items",
            "12",
            "--independent-renderer",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn portia-lab wsm stream");

    let mut seen_pids = BTreeSet::new();
    let timeout = Duration::from_secs(90);

    let pid_epoch_0 = wait_for_epoch_first_result_and_sample_pid(
        &mut child,
        &run_dir,
        &ckpts.base_chain_ckpt,
        "epoch_0000_",
        &mut seen_pids,
        timeout,
    );
    write_atomic_bytes(&watch_cartridge, &v1_bytes);

    let pid_epoch_1 = wait_for_epoch_first_result_and_sample_pid(
        &mut child,
        &run_dir,
        &ckpts.base_chain_ckpt,
        "epoch_0001_",
        &mut seen_pids,
        timeout,
    );
    assert_eq!(
        pid_epoch_1, pid_epoch_0,
        "epoch_0001 hot-reload respawned Qwen stdio worker ({pid_epoch_0} -> {pid_epoch_1}) instead of reloading in place"
    );
    write_atomic_bytes(&watch_cartridge, &v2_bytes);

    let pid_epoch_2 = wait_for_epoch_first_result_and_sample_pid(
        &mut child,
        &run_dir,
        &ckpts.base_chain_ckpt,
        "epoch_0002_",
        &mut seen_pids,
        timeout,
    );
    assert_eq!(
        pid_epoch_2, pid_epoch_0,
        "epoch_0002 hot-reload respawned Qwen stdio worker ({pid_epoch_0} -> {pid_epoch_2}) instead of reloading in place"
    );

    let output = child.wait_with_output().expect("wait for portia-lab wsm stream");
    assert!(
        output.status.success(),
        "portia-lab wsm stream failed ({}):\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(
        seen_pids,
        BTreeSet::from([pid_epoch_0]),
        "observed multiple Qwen worker PIDs across 3 hot-reload epochs: {seen_pids:?}"
    );

    let transitions: Vec<StreamIndexRow> =
        fs::read_to_string(run_dir.join("stream_index.jsonl"))
            .expect("read stream_index.jsonl")
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).expect("parse StreamIndexRow"))
            .collect();
    assert_eq!(transitions.len(), 3, "expected 3 epochs, got {transitions:?}");
    assert_eq!(transitions[0].cartridge_sha256.as_deref(), Some(v0_sha.as_str()));
    assert_eq!(transitions[1].cartridge_sha256.as_deref(), Some(v1_sha.as_str()));
    assert_eq!(transitions[2].cartridge_sha256.as_deref(), Some(v2_sha.as_str()));
    assert!(transitions[1].anchor_delta.is_some());
    assert!(transitions[2].anchor_delta.is_some());

    // Verify `--independent-renderer` defaults to `internal_dev` (never `internal_fresh` unless
    // explicitly requested!), and verify `v2`'s single named bank (`ModePayload:Result`) took
    // effect in place by flipping termination onto `<|im_start|>` (`next_turn_role_hallucination`).
    for (epoch_idx, rec) in transitions.iter().enumerate() {
        let results_path = run_dir
            .join("epochs")
            .join(&rec.epoch_dir_name)
            .join("results.jsonl");
        let rows: Vec<serde_json::Value> = fs::read_to_string(&results_path)
            .expect("read epoch results.jsonl")
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).expect("parse StreamedTwinResultRecord JSON"))
            .collect();
        assert!(!rows.is_empty(), "empty results.jsonl in {}", rec.epoch_dir_name);
        for row in &rows {
            assert_eq!(
                row["partition"].as_str(),
                Some("internal_dev"),
                "omitting --partition with --independent-renderer must default to internal_dev, got {row}"
            );
            assert_eq!(
                row["renderer_id"].as_str(),
                Some("w4b_independent_author_v1"),
                "expected independent renderer id, got {row}"
            );
            let left_term = row["verdict"]["left"]["termination"]["status"].as_str();
            if epoch_idx < 2 {
                assert_ne!(
                    left_term,
                    Some("next_turn_role_hallucination"),
                    "epochs 0..1 silent diode must stop on 151645, got {row}"
                );
            } else {
                assert_eq!(
                    left_term,
                    Some("next_turn_role_hallucination"),
                    "epoch 2 single-named-bank cartridge must mount ModePayload:Result and flip stop to 151644, got {row}"
                );
            }
        }
    }

    // Also verify unpatched stock Qwen3 startup (`--watch-cartridge` omitted -> `"none"`) and
    // explicit `--partition fresh` opt-in with `--independent-renderer`.
    let fresh_run_dir = work.path().join("stream_stock_fresh");
    let fresh_out = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .args([
            "wsm",
            "stream",
            "--run-dir",
            fresh_run_dir.to_str().expect("utf-8"),
            "--seed",
            "99",
            "--model",
            ckpts.base_chain_ckpt.to_str().expect("utf-8"),
            "--max-items",
            "1",
            "--independent-renderer",
            "--partition",
            "fresh",
        ])
        .output()
        .expect("run stock wsm stream --partition fresh");
    assert!(
        fresh_out.status.success(),
        "stock wsm stream --partition fresh failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&fresh_out.stdout),
        String::from_utf8_lossy(&fresh_out.stderr),
    );
    let fresh_row: serde_json::Value = serde_json::from_str(
        fs::read_to_string(fresh_run_dir.join("epochs/epoch_0000_stock000/results.jsonl"))
            .expect("read stock000 results.jsonl")
            .lines()
            .next()
            .expect("at least 1 row"),
    )
    .expect("parse fresh row");
    assert_eq!(fresh_row["partition"].as_str(), Some("internal_fresh"));
    assert_eq!(fresh_row["renderer_id"].as_str(), Some("w4b_independent_author_v1"));
}

#[test]
fn test_2_wsm_cue_falsifier_rejects_zero_token_immediate_eos_and_counts_unique_roots() {
    let ckpts = shared_checkpoints();
    let work = tempfile::tempdir().expect("create cue-falsifier test tempdir");

    // 2a. Step-`0` `<|im_end|>` (`0` emitted tokens): `assistant_prefix` MUST NOT be prepended
    //     onto `reply.text`, so `valid_onset_pass` scores `0` passes, and `--roots 4` counts `4`
    //     unique roots (not `8` for `:left` / `:right`).
    let imend_out_json = work.path().join("cue_step0_imend.json");
    let imend_out = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .args([
            "wsm",
            "cue-falsifier",
            "--model",
            ckpts.chat_step0_imend_ckpt.to_str().expect("utf-8"),
            "--roots",
            "4",
            "--out-json",
            imend_out_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run wsm cue-falsifier on step-0 im_end checkpoint");
    assert!(
        imend_out.status.success(),
        "wsm cue-falsifier failed ({}):\nstdout:\n{}\nstderr:\n{}",
        imend_out.status,
        String::from_utf8_lossy(&imend_out.stdout),
        String::from_utf8_lossy(&imend_out.stderr),
    );

    let raw_report = fs::read_to_string(&imend_out_json).expect("read cue_step0_imend.json");
    let raw_json: serde_json::Value =
        serde_json::from_str(&raw_report).expect("parse cue_step0_imend JSON");
    let report: CueFalsifierReport =
        serde_json::from_str(&raw_report).expect("parse CueFalsifierReport");
    let skipped_equal = raw_json["skipped_equal_route_twins"]
        .as_u64()
        .expect("skipped_equal_route_twins present") as usize;

    assert_eq!(
        report.completed_roots, 4,
        "completed_roots must count unique roots (4), not per-side :left/:right observations (8)"
    );
    assert_eq!(
        skipped_equal, 1,
        "root index 3 (GenreFlipInvariant) is an equal-route invariance twin and must be skipped from target/lookalike 2x2 tables"
    );
    assert!(
        !report.budget_exhausted_inconclusive,
        "immediate <|im_end|> stop must not set budget_exhausted_inconclusive"
    );
    assert_eq!(
        report.target_onset_vs_stock.both_correct + report.target_onset_vs_stock.cue_only_correct,
        0,
        "0-token immediate <|im_end|> after supplied cue must never score valid_onset_pass: {:?}",
        report.target_onset_vs_stock
    );
    assert_eq!(report.target_onset_vs_stock.both_fail + skipped_equal, 4);
    assert_eq!(report.target_onset_vs_stock.both_fail, 3);
    assert_eq!(
        report.lookalike_onset_vs_stock.both_correct
            + report.lookalike_onset_vs_stock.cue_only_correct,
        0,
        "0-token immediate <|im_end|> on lookalike arm must never score valid_onset_pass: {:?}",
        report.lookalike_onset_vs_stock
    );
    assert_eq!(report.lookalike_onset_vs_stock.both_fail + skipped_equal, 4);
    assert_eq!(report.lookalike_onset_vs_stock.both_fail, 3);

    // 2b. Unbounded shift loop hitting `64`-token cap (`LengthCapCensored`) MUST mark
    //     `budget_exhausted_inconclusive = true`.
    let loop_out_json = work.path().join("cue_censored_loop.json");
    let loop_out = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .args([
            "wsm",
            "cue-falsifier",
            "--model",
            ckpts.chat_unbounded_loop_ckpt.to_str().expect("utf-8"),
            "--roots",
            "1",
            "--out-json",
            loop_out_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run wsm cue-falsifier on unbounded loop checkpoint");
    assert!(
        loop_out.status.success(),
        "wsm cue-falsifier loop run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&loop_out.stdout),
        String::from_utf8_lossy(&loop_out.stderr),
    );
    let loop_report: CueFalsifierReport = serde_json::from_str(
        &fs::read_to_string(&loop_out_json).expect("read cue_censored_loop.json"),
    )
    .expect("parse loop CueFalsifierReport");
    assert_eq!(loop_report.completed_roots, 1);
    assert!(
        loop_report.budget_exhausted_inconclusive,
        "LengthCapCensored continuation must set budget_exhausted_inconclusive = true"
    );
}

#[test]
fn test_3_wsm_bf16_gate_live_worker_silent_pass_and_leaky_nonzero_exit() {
    let ckpts = shared_checkpoints();
    let work = tempfile::tempdir().expect("create bf16-gate test tempdir");

    // 3a. Silent reverse-biased `bf16` diode cartridge (`F.silu(gate) == -0.0` across >= 16 prefixes)
    //     exits `0` with `gate_holds == true`.
    let silent_cart_path = work.path().join("silent_diode_cartridge.json");
    fs::write(
        &silent_cart_path,
        build_silent_diode_cartridge_bytes(&ckpts.base_chain_ckpt, 0.5),
    )
    .expect("write silent_diode_cartridge.json");
    let silent_out_json = work.path().join("bf16_silent_report.json");

    let silent_out = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .args([
            "wsm",
            "bf16-gate",
            "--model",
            ckpts.base_chain_ckpt.to_str().expect("utf-8"),
            "--cartridge",
            silent_cart_path.to_str().expect("utf-8"),
            "--inspect-layer",
            "0",
            "--inspect-layer",
            "1",
            "--allow-fp16-dev",
            "--out-json",
            silent_out_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run wsm bf16-gate on silent cartridge");
    assert!(
        silent_out.status.success(),
        "silent cartridge must pass bf16-gate (exit 0), got {}:\nstdout:\n{}\nstderr:\n{}",
        silent_out.status,
        String::from_utf8_lossy(&silent_out.stdout),
        String::from_utf8_lossy(&silent_out.stderr),
    );
    let silent_val: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(&silent_out_json).expect("read bf16_silent_report.json"),
    )
    .expect("parse silent bf16-gate JSON report");
    assert_eq!(
        silent_val["gate_holds"].as_bool(),
        Some(true),
        "expected gate_holds == true on silent diode cartridge, got {silent_val}"
    );
    if let Some(n) = silent_val
        .get("prefixes_checked")
        .or_else(|| silent_val.get("num_prefixes"))
        .or_else(|| silent_val.get("prefix_count"))
        .and_then(serde_json::Value::as_u64)
    {
        assert!(
            n >= 16,
            "live bf16-gate default must inspect >= 16 background prefixes, got {n}"
        );
    }

    // 3b. Leaky `SwiGLU` cartridge blasting Layer-0 residual across all background prefixes MUST
    //     emit `gate_holds == false` and return a NON-ZERO CLI exit code.
    let leaky_cart_path = work.path().join("leaky_cartridge.json");
    fs::write(
        &leaky_cart_path,
        build_leaky_bf16_cartridge_bytes(&ckpts.base_chain_ckpt),
    )
    .expect("write leaky_cartridge.json");
    let leaky_out_json = work.path().join("bf16_leaky_report.json");

    let leaky_out = Command::new(portia_lab_bin())
        .env("PORTIA_DEVICE", "cpu")
        .args([
            "wsm",
            "bf16-gate",
            "--model",
            ckpts.base_chain_ckpt.to_str().expect("utf-8"),
            "--cartridge",
            leaky_cart_path.to_str().expect("utf-8"),
            "--inspect-layer",
            "0",
            "--inspect-layer",
            "1",
            "--num-prefixes",
            "16",
            "--allow-fp16-dev",
            "--out-json",
            leaky_out_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run wsm bf16-gate on leaky cartridge");
    assert!(
        !leaky_out.status.success(),
        "failed bf16-gate MUST return a non-zero exit status, but exited 0:\nstdout:\n{}",
        String::from_utf8_lossy(&leaky_out.stdout)
    );

    let leaky_raw = if leaky_out_json.is_file() {
        fs::read_to_string(&leaky_out_json).expect("read bf16_leaky_report.json")
    } else {
        String::from_utf8_lossy(&leaky_out.stdout).into_owned()
    };
    let leaky_val: serde_json::Value = serde_json::from_str(leaky_raw.trim()).unwrap_or_else(|e| {
        panic!(
            "failed bf16-gate must still emit JSON report before non-zero exit ({e}):\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&leaky_out.stdout),
            String::from_utf8_lossy(&leaky_out.stderr),
        )
    });
    assert_eq!(
        leaky_val["gate_holds"].as_bool(),
        Some(false),
        "expected gate_holds == false on leaky cartridge, got {leaky_val}"
    );
}
