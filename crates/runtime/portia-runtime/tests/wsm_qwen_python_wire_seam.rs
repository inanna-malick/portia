//! Blinded end-to-end `Rust <-> Python` live subprocess wire & lifecycle suite for Qwen3 / WSM
//! (`R2-19` `MeasuredWorkerHello`, unframed `generate_raw_tokens`, `inspect_bf16_forward`
//! sidecar record/restore, `generate_deflated_siblings` across `Random` / `Deflated` /
//! `ShamDeflate` with preserved `whitener_ref`, and failed `CloneKvSlot` `dst` atomicity).

use portia_arch::model_identity::{compute_snapshot_compatibility_key, WorkerLaunchOptions};
use portia_core::bpe::{QWEN3_EOS_ENDOFTEXT, QWEN3_IM_END, QWEN3_IM_START};
use portia_core::coords::{LayerIndex, LayerMap};
use portia_core::exo::KvSlotId;
use portia_core::provenance::{
    is_valid_sha256_hex, ComputeDtype, OutputHeadBinding, QueryLayout, RmsNormWeightConvention,
};
use portia_core::relay::protocol::{
    partition_qwen_sibling_tokens, DeflatedSiblingsWireRequest, GenerateRawTokensRequest,
    InspectBf16ForwardRequest, LayerHookPoint, PreDivergenceCursorSource,
    QwenDeflatedSiblingsRequest, QwenDeflationArm, QwenInterventionSiteSpec, QwenSiblingTurnSpec,
    GenerationStopReason, SiblingDivergenceVerdict, SiblingPairVerdictKind, WhitenerArtifactRef,
};
use portia_core::{CartridgeBank, KvPrefillDisposition, PenOwner};
use portia_runtime::stdio_client::SharedStdioWorkerHandle;
use portia_runtime::{
    StdioQwenWorkerClient, WorkerRequest, WorkerResponse, WorkerTransport,
};
use safetensors::tensor::{Dtype, TensorView};
use safetensors::SafeTensors;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use tempfile::TempDir;

const SYNTH_VOCAB_SIZE: usize = 151_936;
const SYNTH_HIDDEN_SIZE: usize = 128;
const SYNTH_INTERMEDIATE_SIZE: usize = 256;
const SYNTH_NUM_LAYERS: usize = 2;
const SYNTH_NUM_Q_HEADS: usize = 2;
const SYNTH_NUM_KV_HEADS: usize = 1;
const SYNTH_HEAD_DIM: usize = 128;
const SYNTH_RMS_NORM_EPS: f64 = 1e-6;
const SYNTH_MODEL_FAMILY: &str = "portia-test/tiny-qwen3-cpu";

const QWEN3_TOOL_CALL_OPEN: usize = 151_657;
const QWEN3_TOOL_CALL_CLOSE: usize = 151_658;
const QWEN3_TOOL_RESP_OPEN: usize = 151_665;
const QWEN3_TOOL_RESP_CLOSE: usize = 151_666;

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

fn encode_f32_slice(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn sha256_hex_bytes(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// Standard GPT-2 / Qwen `ByteLevel` byte-to-unicode table covering all 256 single-byte tokens.
fn gpt2_byte_to_unicode() -> [char; 256] {
    let mut direct = [false; 256];
    direct[33..=126].fill(true);
    direct[161..=172].fill(true);
    direct[174..=255].fill(true);
    let mut table = ['\0'; 256];
    let mut extra = 0_u32;
    for b in 0_usize..256 {
        if direct[b] {
            table[b] = char::from_u32(b as u32).expect("valid latin-1 char");
        } else {
            table[b] = char::from_u32(256 + extra).expect("valid BMP char");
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

/// Build a self-contained `ByteLevel` BPE `tokenizer.json` with `151,936` tokens matching Qwen3's
/// vocabulary size and special/tool/FIM token IDs so `AutoTokenizer` and `llguidance` load offline.
fn build_synthetic_qwen3_tokenizer_json() -> String {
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
}

/// Construct orthogonal `bf16` weights for a 2-layer `Qwen3ForCausalLM` (`tie_word_embeddings=true`,
/// `head_dim=128`, `DirectWeight` RMSNorm, rectangular `q_proj` `[256, 128]` & `o_proj` `[128, 256]`).
///
/// Subspace layout across `D = 128`:
/// - `dims 0..3`: prefix payload channels (`60 -> dim 0`, `61 -> dim 1`, `70 -> dim 2`)
/// - `dims 4..6`: RoPE-aligned prefix key (`dim 4`) vs query (`dim 5`) attention beacons
/// - `dims 8..16`: unembedding readout channels written by MLP (`10->11->12->13->14`, `50->151645`,
///   `51->151643`, `52->151644`, `80->300..316`)
/// - `dims 16..19`: causal prefix memory channels written by Layer 0 `self_attn` (`160`, `161`, `170`)
/// - `dims 32..42`: MLP SwiGLU gate/up input channels (`40..42` spanned by `whitener_ref` `"basis"`)
/// - `dims 48..50`: 16-way ring logit plane coupled to `dims 40..42` for sibling deflation
/// - `dims 64..128`: small background norms for default vocabulary rows
fn build_synthetic_qwen3_model_safetensors() -> Vec<u8> {
    let d = SYNTH_HIDDEN_SIZE;
    let ff = SYNTH_INTERMEDIATE_SIZE;
    let q_rows = SYNTH_NUM_Q_HEADS * SYNTH_HEAD_DIM;
    let kv_rows = SYNTH_NUM_KV_HEADS * SYNTH_HEAD_DIM;

    // 1. Tied `model.embed_tokens.weight` `[151_936, 128]`
    let mut embed = vec![0.0_f32; SYNTH_VOCAB_SIZE * d];
    for v in 0..SYNTH_VOCAB_SIZE {
        embed[v * d + 64 + (v % 64)] = 0.0625;
    }

    // Qwen3 0.6B-Base tool-token equivalence class (`1` shared BF16 row across all 4 tool tokens)
    // and distinct non-zero FIM rows (`151659..=151664`).
    for &tool_tid in &[
        QWEN3_TOOL_CALL_OPEN,
        QWEN3_TOOL_CALL_CLOSE,
        QWEN3_TOOL_RESP_OPEN,
        QWEN3_TOOL_RESP_CLOSE,
    ] {
        let row = &mut embed[tool_tid * d..(tool_tid + 1) * d];
        row.fill(0.0);
        row[64] = 0.0625;
        row[65] = -0.0625;
    }
    for (idx, fim_tid) in (151_659_usize..=151_664).enumerate() {
        let row = &mut embed[fim_tid * d..(fim_tid + 1) * d];
        row.fill(0.0);
        row[66 + idx] = 0.125;
    }

    let clear_and_set = |buf: &mut [f32], tid: usize, pairs: &[(usize, f32)]| {
        let row = &mut buf[tid * d..(tid + 1) * d];
        row.fill(0.0);
        for &(col, val) in pairs {
            row[col] = val;
        }
    };

    // Family 1: deterministic greedy shift chain `10 -> 11 -> 12 -> 13 -> 14 -> 11 ...`
    clear_and_set(&mut embed, 10, &[(32, 3.0), (64, 0.25)]);
    clear_and_set(&mut embed, 11, &[(8, 3.0), (33, 3.0), (64, 0.25)]);
    clear_and_set(&mut embed, 12, &[(9, 3.0), (34, 3.0), (64, 0.25)]);
    clear_and_set(&mut embed, 13, &[(10, 3.0), (35, 3.0), (64, 0.25)]);
    clear_and_set(&mut embed, 14, &[(11, 3.0), (32, 3.0), (64, 0.25)]);

    // Family 2: deterministic stop-token triggers (`50 -> 151645`, `51 -> 151643`, `52 -> 151644`)
    clear_and_set(&mut embed, 50, &[(36, 3.0), (64, 0.25)]);
    clear_and_set(&mut embed, 51, &[(37, 3.0), (64, 0.25)]);
    clear_and_set(&mut embed, 52, &[(38, 3.0), (64, 0.25)]);
    clear_and_set(
        &mut embed,
        QWEN3_IM_END as usize,
        &[(12, 5.0), (32, 3.0), (64, 0.125)],
    );
    clear_and_set(
        &mut embed,
        QWEN3_EOS_ENDOFTEXT as usize,
        &[(13, 5.0), (33, 3.0), (64, 0.125)],
    );
    clear_and_set(
        &mut embed,
        QWEN3_IM_START as usize,
        &[(14, 5.0), (34, 3.0), (64, 0.125)],
    );

    // Family 3: causal prefix-memory witness (`[60, 70] -> 160`, `[61, 70] -> 161`, `[70] -> 170`)
    clear_and_set(&mut embed, 60, &[(0, 6.0), (4, 2.0), (64, 0.25)]);
    clear_and_set(&mut embed, 61, &[(1, 6.0), (4, 2.0), (64, 0.25)]);
    clear_and_set(&mut embed, 70, &[(2, 6.0), (5, 2.0), (64, 0.25)]);
    clear_and_set(
        &mut embed,
        160,
        &[(16, 8.0), (17, -8.0), (18, -2.0), (32, 3.0)],
    );
    clear_and_set(
        &mut embed,
        161,
        &[(17, 8.0), (16, -8.0), (18, -2.0), (33, 3.0)],
    );
    clear_and_set(
        &mut embed,
        170,
        &[(18, 6.0), (16, -10.0), (17, -10.0), (34, 3.0)],
    );

    // Family 4: 16-way competitive ring (`80 -> 300..316`) coupled to whitener plane `dims 40..42`
    clear_and_set(
        &mut embed,
        80,
        &[(39, 3.0), (40, 1.5), (41, 1.5), (64, 0.25)],
    );
    for j in 0..16_usize {
        let angle = (j as f32) * std::f32::consts::TAU / 16.0;
        clear_and_set(
            &mut embed,
            300 + j,
            &[
                (15, 5.0),
                (39, 3.0),
                (40, 1.0 + 0.25 * angle.cos()),
                (41, 1.0 + 0.25 * angle.sin()),
                (48, 0.5 * angle.cos()),
                (49, 0.5 * angle.sin()),
            ],
        );
    }

    let unit_norm_d = encode_bf16_slice(&vec![1.0_f32; d]);
    let unit_norm_hd = encode_bf16_slice(&vec![1.0_f32; SYNTH_HEAD_DIM]);

    // Layer 0 attention: RoPE-aligned prefix beacon (`dim 5` query attends to `dim 4` prefix key)
    // copying `dims 0..3` into `dims 16..19`.
    let mut l0_q = vec![0.0_f32; q_rows * d];
    let mut l0_k = vec![0.0_f32; kv_rows * d];
    let mut l0_v = vec![0.0_f32; kv_rows * d];
    let mut l0_o = vec![0.0_f32; d * q_rows];
    for r in 0..SYNTH_HEAD_DIM {
        l0_q[r * d + 5] = 1.0;
        l0_q[(SYNTH_HEAD_DIM + r) * d + (r % d)] = 0.01;
        l0_k[r * d + 4] = 1.0;
        l0_k[r * d + 5] = -1.0;
    }
    for c in 0..3_usize {
        l0_v[(16 + c) * d + c] = 1.0;
        l0_o[(16 + c) * q_rows + (16 + c)] = 4.0;
    }

    // Layer 1 attention: gentle background projection on `dims 64..72` keeping `0..64` invariant.
    let mut l1_q = vec![0.0_f32; q_rows * d];
    let mut l1_k = vec![0.0_f32; kv_rows * d];
    let mut l1_v = vec![0.0_f32; kv_rows * d];
    let mut l1_o = vec![0.0_f32; d * q_rows];
    for c in 0..8_usize {
        l1_q[c * d + (64 + c)] = 0.05;
        l1_k[c * d + (64 + c)] = 0.05;
        l1_v[(64 + c) * d + (64 + c)] = 0.05;
        l1_o[(64 + c) * q_rows + (64 + c)] = 0.05;
    }

    // Shared SwiGLU MLP structure for Layers 0 & 1 (`gate_max > 0`, `gate_min < 0`, `down_write_l2 > 0`).
    let build_mlp = |scale: f32| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut gate = vec![0.0_f32; ff * d];
        let mut up = vec![0.0_f32; ff * d];
        let mut down = vec![0.0_f32; d * ff];

        // Slots 0..4: Family 1 shift chain (`32..36 -> 8..12`, suppressing prior step channel)
        for c in 0..4_usize {
            gate[c * d + (32 + c)] = 2.0;
            up[c * d + (32 + c)] = 2.0;
            down[(8 + c) * ff + c] = 4.0 * scale;
            let prev_readout = if c == 0 { 11 } else { 8 + c - 1 };
            down[prev_readout * ff + c] = -4.0 * scale;
        }
        // Slots 4..7: Family 2 stop triggers (`36..39 -> 12..15`)
        for c in 0..3_usize {
            let slot = 4 + c;
            gate[slot * d + (36 + c)] = 2.0;
            up[slot * d + (36 + c)] = 2.0;
            down[(12 + c) * ff + slot] = 4.0 * scale;
        }
        // Slot 7: Family 4 ring carrier (`39 -> 15`)
        gate[7 * d + 39] = 2.0;
        up[7 * d + 39] = 2.0;
        down[15 * ff + 7] = 4.0 * scale;

        // Slots 8..12: Bidirectional deflection channels (`dims 40..42 -> dims 48..50`)
        for c in 0..2_usize {
            let pos_slot = 8 + c;
            let neg_slot = 10 + c;
            gate[pos_slot * d + (40 + c)] = 1.5;
            up[pos_slot * d + (40 + c)] = 1.5;
            down[(48 + c) * ff + pos_slot] = 1.5 * scale;

            gate[neg_slot * d + (40 + c)] = -1.5;
            up[neg_slot * d + (40 + c)] = 1.5;
            down[(48 + c) * ff + neg_slot] = -1.5 * scale;
        }

        // Slots 16..24: negative-gate probes + background activity so `gate_min < 0 < gate_max`
        // and `down_write_l2 > 0` across every inspected prompt.
        for c in 0..8_usize {
            let neg_probe = 16 + c;
            gate[neg_probe * d + (32 + c)] = -1.25;
            up[neg_probe * d + (32 + c)] = 0.5;
            down[(72 + c) * ff + neg_probe] = 0.125 * scale;

            let bg_slot = 24 + c;
            gate[bg_slot * d + (64 + c)] = 1.0;
            up[bg_slot * d + (64 + c)] = 1.0;
            down[(80 + c) * ff + bg_slot] = 0.25 * scale;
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
    let l0_q_b = encode_bf16_slice(&l0_q);
    let l0_k_b = encode_bf16_slice(&l0_k);
    let l0_v_b = encode_bf16_slice(&l0_v);
    let l0_o_b = encode_bf16_slice(&l0_o);
    let l1_q_b = encode_bf16_slice(&l1_q);
    let l1_k_b = encode_bf16_slice(&l1_k);
    let l1_v_b = encode_bf16_slice(&l1_v);
    let l1_o_b = encode_bf16_slice(&l1_o);

    let tensors: Vec<(&str, Vec<usize>, &[u8])> = vec![
        ("model.embed_tokens.weight", vec![SYNTH_VOCAB_SIZE, d], &embed_bytes),
        ("model.norm.weight", vec![d], &unit_norm_d),
        ("model.layers.0.input_layernorm.weight", vec![d], &unit_norm_d),
        ("model.layers.0.post_attention_layernorm.weight", vec![d], &unit_norm_d),
        ("model.layers.0.self_attn.q_proj.weight", vec![q_rows, d], &l0_q_b),
        ("model.layers.0.self_attn.k_proj.weight", vec![kv_rows, d], &l0_k_b),
        ("model.layers.0.self_attn.v_proj.weight", vec![kv_rows, d], &l0_v_b),
        ("model.layers.0.self_attn.o_proj.weight", vec![d, q_rows], &l0_o_b),
        ("model.layers.0.self_attn.q_norm.weight", vec![SYNTH_HEAD_DIM], &unit_norm_hd),
        ("model.layers.0.self_attn.k_norm.weight", vec![SYNTH_HEAD_DIM], &unit_norm_hd),
        ("model.layers.0.mlp.gate_proj.weight", vec![ff, d], &l0_gate),
        ("model.layers.0.mlp.up_proj.weight", vec![ff, d], &l0_up),
        ("model.layers.0.mlp.down_proj.weight", vec![d, ff], &l0_down),
        ("model.layers.1.input_layernorm.weight", vec![d], &unit_norm_d),
        ("model.layers.1.post_attention_layernorm.weight", vec![d], &unit_norm_d),
        ("model.layers.1.self_attn.q_proj.weight", vec![q_rows, d], &l1_q_b),
        ("model.layers.1.self_attn.k_proj.weight", vec![kv_rows, d], &l1_k_b),
        ("model.layers.1.self_attn.v_proj.weight", vec![kv_rows, d], &l1_v_b),
        ("model.layers.1.self_attn.o_proj.weight", vec![d, q_rows], &l1_o_b),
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

/// Write a 2-row orthonormal `whitener.safetensors` (`basis`, `rank_valid_mask`, `mu_bg`,
/// `sigma_inv_sqrt`, `sigma_sqrt`, `retained_mask`) spanning `dims 40..42` and return `(path, sha256)`.
fn write_synthetic_whitener_safetensors(dir: &Path) -> (PathBuf, String) {
    let d = SYNTH_HIDDEN_SIZE;
    let k = 2_usize;
    let mut basis = vec![0.0_f32; k * d];
    basis[40] = 1.0;
    basis[d + 41] = 1.0;
    let basis_bytes = encode_f32_slice(&basis);
    let rank_valid_mask = [1_u8, 1_u8];
    let mu_bg_bytes = encode_f32_slice(&vec![0.0_f32; d]);
    let ones_bytes = encode_f32_slice(&vec![1.0_f32; d]);
    let retained_mask = vec![1_u8; d];

    let views = vec![
        (
            "basis",
            TensorView::new(Dtype::F32, vec![k, d], &basis_bytes).expect("basis TensorView"),
        ),
        (
            "rank_valid_mask",
            TensorView::new(Dtype::U8, vec![k], &rank_valid_mask)
                .expect("rank_valid_mask TensorView"),
        ),
        (
            "mu_bg",
            TensorView::new(Dtype::F32, vec![d], &mu_bg_bytes).expect("mu_bg TensorView"),
        ),
        (
            "sigma_inv_sqrt",
            TensorView::new(Dtype::F32, vec![d], &ones_bytes).expect("sigma_inv_sqrt TensorView"),
        ),
        (
            "sigma_sqrt",
            TensorView::new(Dtype::F32, vec![d], &ones_bytes).expect("sigma_sqrt TensorView"),
        ),
        (
            "retained_mask",
            TensorView::new(Dtype::U8, vec![d], &retained_mask).expect("retained_mask TensorView"),
        ),
    ];
    let metadata = HashMap::from([("format".to_string(), "pt".to_string())]);
    let bytes = safetensors::serialize(views, Some(metadata)).expect("serialize whitener");
    let sha = sha256_hex_bytes(&bytes);
    let path = dir.join("whitener_l1.safetensors");
    std::fs::write(&path, &bytes).expect("write whitener_l1.safetensors");
    (path, sha)
}

struct SharedQwen3WorkerEnv {
    _temp_dir: TempDir,
    checkpoint_dir: PathBuf,
    unframed_tokenizer_json_sha256: String,
    whitener_path: PathBuf,
    whitener_sha256: String,
    worker: Option<Arc<Mutex<StdioQwenWorkerClient>>>,
}

impl SharedQwen3WorkerEnv {
    fn init() -> Self {
        let temp_dir = tempfile::tempdir().expect("create temp dir for synthetic Qwen3");
        let checkpoint_dir = temp_dir
            .path()
            .join("models--portia-test--tiny-qwen3-cpu")
            .join("snapshots")
            .join("0123456789abcdef0123456789abcdef01234567");
        std::fs::create_dir_all(&checkpoint_dir).expect("create snapshot dir");

        let config_json = serde_json::to_vec_pretty(&serde_json::json!({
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
        std::fs::write(checkpoint_dir.join("config.json"), &config_json)
            .expect("write config.json");

        let tokenizer_json = build_synthetic_qwen3_tokenizer_json();
        let unframed_tokenizer_json_sha256 = sha256_hex_bytes(tokenizer_json.as_bytes());
        std::fs::write(checkpoint_dir.join("tokenizer.json"), tokenizer_json.as_bytes())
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
        std::fs::write(checkpoint_dir.join("tokenizer_config.json"), &tokenizer_config)
            .expect("write tokenizer_config.json");

        let model_bytes = build_synthetic_qwen3_model_safetensors();
        std::fs::write(checkpoint_dir.join("model.safetensors"), &model_bytes)
            .expect("write model.safetensors");

        let (whitener_path, whitener_sha256) =
            write_synthetic_whitener_safetensors(temp_dir.path());

        Self {
            _temp_dir: temp_dir,
            checkpoint_dir,
            unframed_tokenizer_json_sha256,
            whitener_path,
            whitener_sha256,
            worker: None,
        }
    }

    fn spawn_fresh_worker(&self) -> StdioQwenWorkerClient {
        let model_str = self.checkpoint_dir.to_str().expect("utf-8 checkpoint path");
        let opts = WorkerLaunchOptions {
            model_family: Some(SYNTH_MODEL_FAMILY.to_string()),
            allow_cartridge_model_mismatch: false,
            trace_jsonl: None,
        };
        StdioQwenWorkerClient::spawn_default_with_options(
            model_str,
            &portia_core::CartridgeRequestSpec::UnpatchedBase,
            &opts,
        )
        .unwrap_or_else(|err| {
            panic!("failed spawning live Qwen3 stdio worker on {model_str}: {err:#}")
        })
    }

    fn ensure_healthy_worker(&mut self) -> Arc<Mutex<StdioQwenWorkerClient>> {
        let needs_respawn = match &self.worker {
            None => true,
            Some(arc) => !arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_healthy(),
        };
        if needs_respawn {
            self.worker = Some(Arc::new(Mutex::new(self.spawn_fresh_worker())));
        }
        Arc::clone(self.worker.as_ref().expect("worker initialized"))
    }
}

fn shared_env() -> &'static Mutex<SharedQwen3WorkerEnv> {
    static ENV: OnceLock<Mutex<SharedQwen3WorkerEnv>> = OnceLock::new();
    ENV.get_or_init(|| Mutex::new(SharedQwen3WorkerEnv::init()))
}

#[test]
fn test_1_live_qwen3_runtime_metadata_and_measured_worker_hello_r2_19() {
    let mut env = shared_env()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // R2-19 negative guard: claiming a 2-layer synthetic checkpoint is `Qwen/Qwen3-0.6B-Base` (28 layers) MUST fail closed!
    let Err(spoof_err) = StdioQwenWorkerClient::spawn_default_with_options(
        env.checkpoint_dir.to_str().expect("utf-8"),
        &portia_core::CartridgeRequestSpec::UnpatchedBase,
        &WorkerLaunchOptions {
            model_family: Some("Qwen/Qwen3-0.6B-Base".to_string()),
            allow_cartridge_model_mismatch: false,
            trace_jsonl: None,
        },
    ) else {
        panic!("R2-19 must reject 2-layer checkpoint masquerading as Qwen/Qwen3-0.6B-Base");
    };
    let spoof_msg = format!("{spoof_err:#}");
    assert!(
        spoof_msg.contains("ModelFamilyConflict") || spoof_msg.contains("measured_hello"),
        "unexpected R2-19 spoof error: {spoof_msg}"
    );
    let expected_compat = compute_snapshot_compatibility_key(
        &env.checkpoint_dir,
        Some(SYNTH_MODEL_FAMILY),
        ComputeDtype::Bfloat16,
        None,
    )
    .expect("compute_snapshot_compatibility_key on synthetic Qwen3 dir");
    assert!(is_valid_sha256_hex(
        expected_compat.checkpoint_config_sha256()
    ));
    assert_ne!(
        expected_compat.tokenizer_sha256(),
        env.unframed_tokenizer_json_sha256,
        "framed multi-file tokenizer_sha256 must differ from raw single-file tokenizer.json SHA-256"
    );

    let worker_arc = env.ensure_healthy_worker();
    let mut worker = worker_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    assert!(
        worker.is_executable_ready(),
        "StdioQwenWorkerClient must record executable_ready == true after startup handshake"
    );
    assert!(
        worker.provenance.actual_model_loaded,
        "worker handshake provenance must set actual_model_loaded == true"
    );
    assert!(
        !worker.provenance.cartridge_mounted,
        "unpatched base worker must report cartridge_mounted == false"
    );

    let startup_hello = worker
        .provenance
        .measured_hello
        .clone()
        .expect("R2-19 startup RuntimeMetadata must populate provenance.measured_hello");
    startup_hello
        .validate()
        .expect("MeasuredWorkerHello::validate must succeed");

    let (expected_raw_cfg_sha, expected_framed_tok_sha) =
        portia_arch::model_identity::compute_raw_config_and_tokenizer_digests(
            &env.checkpoint_dir,
        )
        .expect("compute_raw_config_and_tokenizer_digests");

    assert_eq!(startup_hello.canonical_model_family, SYNTH_MODEL_FAMILY);
    assert_eq!(
        worker.provenance.compatibility_key.as_deref(),
        Some(&expected_compat),
        "worker RuntimeProvenance.compatibility_key must match compute_snapshot_compatibility_key"
    );
    assert_eq!(
        startup_hello.config_sha256,
        expected_raw_cfg_sha,
        "MeasuredWorkerHello.config_sha256 must match raw config.json SHA-256"
    );
    assert_eq!(
        startup_hello.tokenizer_sha256,
        expected_framed_tok_sha,
        "MeasuredWorkerHello.tokenizer_sha256 must match framed multi-file tokenizer SHA-256"
    );
    assert_ne!(
        startup_hello.tokenizer_sha256,
        env.unframed_tokenizer_json_sha256
    );
    assert_eq!(startup_hello.compute_dtype, ComputeDtype::Bfloat16);
    assert_eq!(
        startup_hello.rmsnorm_convention,
        RmsNormWeightConvention::DirectWeight
    );
    assert!((startup_hello.rms_norm_eps - SYNTH_RMS_NORM_EPS).abs() < 1e-12);
    assert_eq!(startup_hello.query_layout, QueryLayout::Plain);
    assert!(
        startup_hello.tie_word_embeddings,
        "MeasuredWorkerHello.tie_word_embeddings must be true on tied Qwen3 checkpoint"
    );
    let derived_binding = if startup_hello.tie_word_embeddings {
        OutputHeadBinding::TiedToEmbed
    } else {
        OutputHeadBinding::Untied
    };
    assert_eq!(derived_binding, OutputHeadBinding::TiedToEmbed);
    assert_eq!(startup_hello.hidden_size, SYNTH_HIDDEN_SIZE);
    assert_eq!(startup_hello.intermediate_size, SYNTH_INTERMEDIATE_SIZE);
    assert_eq!(startup_hello.num_hidden_layers, SYNTH_NUM_LAYERS);
    assert_eq!(startup_hello.num_attention_heads, SYNTH_NUM_Q_HEADS);
    assert_eq!(startup_hello.num_key_value_heads, SYNTH_NUM_KV_HEADS);
    assert_eq!(startup_hello.head_dim, SYNTH_HEAD_DIM);
    assert_eq!(startup_hello.vocab_size, SYNTH_VOCAB_SIZE);
    assert_eq!(startup_hello.mounted_banks_sha256, None);

    // Explicit live `runtime_metadata` RPC round-trip over JSON-stdio (`0` serde errors).
    match worker
        .query_stdio_worker(&WorkerRequest::RuntimeMetadata { include_installed_substrate: false })
        .expect("explicit RuntimeMetadata RPC must deserialize cleanly")
    {
        WorkerResponse::RuntimeMetadata {
            provenance,
            available_banks,
            executable_ready,
            installed_substrate: None,
            ..
        } => {
            assert!(executable_ready, "explicit RuntimeMetadata must keep executable_ready == true");
            assert!(available_banks.is_empty());
            assert_eq!(provenance.measured_hello.as_ref(), Some(&startup_hello));
        }
        other => panic!("expected WorkerResponse::RuntimeMetadata, got {other:?}"),
    }
    let installed = worker.measured_installed_substrate().expect("full worker checkpoint receipt");
    assert_eq!(installed, portia_arch::wire::deployment::InstalledSubstrate::read(&env.checkpoint_dir).unwrap());
    let effective = worker.provenance.effective_tokenizer_sha256.replace("0".repeat(64));
    let changed = worker.measured_installed_substrate();
    worker.provenance.effective_tokenizer_sha256 = effective;
    assert!(changed.is_err(), "opt-in measurement must match the original tokenizer handshake");
}

#[test]
fn test_2_live_generate_raw_tokens_and_inspect_bf16_forward_roundtrip() {
    let mut env = shared_env()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let sidecar_dir = env._temp_dir.path().to_path_buf();
    let worker_arc = env.ensure_healthy_worker();
    let mut worker = worker_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    // 2a. Explicit empty `stop_token_ids: vec![]` (`seed = 0`): must NOT fall back to default
    //     ChatML stops (`151645`); decodes all `max_new_tokens` and reports `LengthCapCensored`.
    let empty_stops_reply = worker
        .generate_raw_tokens(GenerateRawTokensRequest {
            phase: None,
            slot_id: Some("t2_raw_empty_stops".to_string()),
            prompt_token_ids: vec![50],
            prefix_slot_id: None,
            append_token_ids: Vec::new(),
            max_new_tokens: 3,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: Some(0),
            stop_token_ids: Vec::new(),
            bank: CartridgeBank::Base,
            register_mux: None,
            kv_persistence: Default::default(),
            tensor_vm_bundle_dir: None,
        })
        .expect("generate_raw_tokens with empty stop_token_ids");
    assert_eq!(empty_stops_reply.emitted_token_ids.len(), 3);
    assert_eq!(
        empty_stops_reply.emitted_token_ids[0],
        QWEN3_IM_END,
        "prompt [50] emits 151645 first, proving empty stop_token_ids did not censor 151645"
    );
    assert_eq!(empty_stops_reply.stop_reason, GenerationStopReason::LengthCapCensored);
    assert_eq!(empty_stops_reply.seq_len_after, 4);

    let explicit_stops = vec![QWEN3_IM_END, QWEN3_EOS_ENDOFTEXT, QWEN3_IM_START];
    for (prompt_tok, expected_stop_id) in (50u32..).zip(explicit_stops.iter().copied()) {
        let rep = worker
            .generate_raw_tokens(GenerateRawTokensRequest {
                phase: None,
                slot_id: Some(format!("t2_raw_stop_{prompt_tok}")),
                prompt_token_ids: vec![prompt_tok],
                prefix_slot_id: None,
                append_token_ids: Vec::new(),
                max_new_tokens: 4,
                temperature: 0.0,
                top_p: 1.0,
                min_p: 0.0,
                seed: Some(0),
                stop_token_ids: explicit_stops.clone(),
                bank: CartridgeBank::Base,
                register_mux: None,
                kv_persistence: Default::default(),
                tensor_vm_bundle_dir: None,
            })
            .unwrap_or_else(|e| panic!("generate_raw_tokens stop case {prompt_tok} failed: {e:#}"));
        assert!(
            rep.emitted_token_ids.is_empty(),
            "immediate stop token {expected_stop_id} must not leak into emitted_token_ids"
        );
        assert_eq!(rep.stop_reason, GenerationStopReason::StopToken { token_id: expected_stop_id });
    }

    // 2c. Incremental `prefix_slot_id` + `append_token_ids` (`seed = 0`) matches full-prompt KV exactly.
    worker.select_kv_slot("t2_prefix_60");
    WorkerTransport::prefill_token_batches(
        &mut *worker,
        CartridgeBank::Base,
        PenOwner::HarnessPen,
        &[vec![60]],
        KvPrefillDisposition::ResetSessionKv,
    )
    .expect("prefill_token_batches on t2_prefix_60");
    worker.select_kv_slot("");

    let from_prefix = worker
        .generate_raw_tokens(GenerateRawTokensRequest {
            phase: None,
            slot_id: Some("t2_from_prefix_60".to_string()),
            prompt_token_ids: Vec::new(),
            prefix_slot_id: Some("t2_prefix_60".to_string()),
            append_token_ids: vec![70],
            max_new_tokens: 2,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: Some(0),
            stop_token_ids: explicit_stops.clone(),
            bank: CartridgeBank::Base,
            register_mux: None,
            kv_persistence: Default::default(),
            tensor_vm_bundle_dir: None,
        })
        .expect("generate_raw_tokens from prefix_slot_id");

    let full_prompt_ref = worker
        .generate_raw_tokens(GenerateRawTokensRequest {
            phase: None,
            slot_id: Some("t2_full_ref_60_70".to_string()),
            prompt_token_ids: vec![60, 70],
            prefix_slot_id: None,
            append_token_ids: Vec::new(),
            max_new_tokens: 2,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: Some(0),
            stop_token_ids: explicit_stops,
            bank: CartridgeBank::Base,
            register_mux: None,
            kv_persistence: Default::default(),
            tensor_vm_bundle_dir: None,
        })
        .expect("generate_raw_tokens full prompt reference");

    assert_eq!(
        from_prefix.emitted_token_ids.first().copied(),
        Some(160),
        "prefix [60] + append [70] must attend to prefix token 60 and emit 160 (not unprefixed 170)"
    );
    assert_eq!(from_prefix.emitted_token_ids, full_prompt_ref.emitted_token_ids);
    assert_eq!(from_prefix.seq_len_after, full_prompt_ref.seq_len_after);

    // 2d. `inspect_bf16_forward`: `record_sidecar_out` -> `restore_sidecar_path` round-trip.
    let sidecar_path = sidecar_dir.join("t2_bf16_forward_sidecar.safetensors");
    let recorded = worker
        .inspect_bf16_forward(InspectBf16ForwardRequest {
            token_ids: vec![10, 11, 12],
            inspect_layers: vec![0, 1],
            bank: CartridgeBank::Base,
            restore_layer_inputs: LayerMap::new(),
            restore_sidecar_path: None,
            record_sidecar_out: Some(sidecar_path.clone()),
            return_layer_inputs_inline: false,
            top_k_logits: 8,
        })
        .expect("inspect_bf16_forward with record_sidecar_out");

    let sidecar_bytes =
        std::fs::read(&sidecar_path).expect("record_sidecar_out must materialize sidecar file");
    assert!(!sidecar_bytes.is_empty());
    let parsed_sidecar =
        SafeTensors::deserialize(&sidecar_bytes).expect("recorded sidecar must be valid safetensors");
    assert!(!parsed_sidecar.names().is_empty());

    assert!(
        is_valid_sha256_hex(&recorded.full_logits_sha256),
        "full_logits_sha256 must be canonical 64-char lowercase hex, got {:?}",
        recorded.full_logits_sha256
    );
    assert!(recorded.full_logits_linf.is_finite() && recorded.full_logits_linf > 0.0);
    assert_eq!(
        recorded.argmax_token_id, 13,
        "teacher-forced [10, 11, 12] must predict next shift-chain token 13"
    );
    assert!(!recorded.next_token_top_logits.is_empty());
    assert_eq!(
        recorded.next_token_top_logits[0].token_id,
        recorded.argmax_token_id
    );

    for lyr in [0_usize, 1_usize] {
        let stats = recorded
            .layers
            .get(&LayerIndex(lyr))
            .unwrap_or_else(|| panic!("missing inspected layer {lyr} in reply"));
        assert!(stats.gate_max.is_finite() && stats.gate_min.is_finite());
        assert!(stats.gate_max > 0.0 && stats.gate_min < 0.0);
        assert!(stats.up_l2.is_finite() && stats.up_l2 > 0.0);
        assert!(stats.down_write_l2.is_finite() && stats.down_write_l2 > 0.0);
        assert!((0.0..=1.0).contains(&stats.exact_zero_fraction));
    }

    let restored = worker
        .inspect_bf16_forward(InspectBf16ForwardRequest {
            token_ids: vec![10, 11, 12],
            inspect_layers: vec![0, 1],
            bank: CartridgeBank::Base,
            restore_layer_inputs: LayerMap::new(),
            restore_sidecar_path: Some(sidecar_path),
            record_sidecar_out: None,
            return_layer_inputs_inline: false,
            top_k_logits: 8,
        })
        .expect("inspect_bf16_forward with restore_sidecar_path");

    assert_eq!(restored.argmax_token_id, recorded.argmax_token_id);
    assert_eq!(restored.full_logits_sha256, recorded.full_logits_sha256);
    for lyr in [0_usize, 1_usize] {
        let r_stat = &restored.layers[&LayerIndex(lyr)];
        let c_stat = &recorded.layers[&LayerIndex(lyr)];
        assert!((r_stat.down_write_l2 - c_stat.down_write_l2).abs() <= 1e-6);
        assert!((r_stat.up_l2 - c_stat.up_l2).abs() <= 1e-6);
    }

    // Missing `restore_sidecar_path` must fail closed rather than being silently ignored.
    let missing_restore = worker.inspect_bf16_forward(InspectBf16ForwardRequest {
        token_ids: vec![10, 11, 12],
        inspect_layers: vec![0, 1],
        bank: CartridgeBank::Base,
        restore_layer_inputs: LayerMap::new(),
        restore_sidecar_path: Some(sidecar_dir.join("nonexistent_sidecar_404.safetensors")),
        record_sidecar_out: None,
        return_layer_inputs_inline: false,
        top_k_logits: 8,
    });
    assert!(
        missing_restore.is_err(),
        "non-existent restore_sidecar_path must fail closed"
    );
    assert!(worker.is_healthy(), "worker must remain alive after error reply");
}

#[test]
fn test_3_live_qwen_generate_deflated_siblings_arms_whitener_ref_and_cursors() {
    let mut env = shared_env()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let whitener_path = env.whitener_path.clone();
    let whitener_sha256 = env.whitener_sha256.clone();
    let worker_arc = env.ensure_healthy_worker();
    let mut worker = worker_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let whitener_ref = WhitenerArtifactRef {
        safetensors_path: Some(whitener_path.clone()),
        sha256: whitener_sha256.clone(),
        blob_sha256: None,
        canonical_model_family: Some(SYNTH_MODEL_FAMILY.to_string()),
        fit_split_id: Some("calib_synthetic_v1".to_string()),
        rank_cutoff_tau: Some(1e-4),
    };

    // 3a. `arm = Random` with `gamma = 0.0`.
    let random_req = QwenDeflatedSiblingsRequest {
        qwen_turn: QwenSiblingTurnSpec {
            prompt_token_ids: vec![10, 80],
            max_new_tokens: 6,
            temperature: 0.85,
            top_p: 1.0,
            min_p: 0.0,
            seed: 17,
            stop_token_ids: vec![QWEN3_IM_END, QWEN3_EOS_ENDOFTEXT],
            bank: CartridgeBank::Base,
            kv_slot: Some(KvSlotId::new("t3_sib_random")),
            capture_layers: Vec::new(),
            capture_residual: false,
            record_post_eos_final_forward: false,
            sidecar_safetensors_out: None,
            emit_sidecar_blob: false,
            ..Default::default()
        },
        k_siblings: 3,
        include_unperturbed_reference: false,
        arm: QwenDeflationArm::Random,
        gamma: 0.0,
        intervention_site: QwenInterventionSiteSpec {
            layer: 1,
            stem_lo: 1,
            stem_hi: 4,
            hook_point: LayerHookPoint::PreMlpNormalized,
        },
        whitener_ref: None,
        basis_safetensors_out: None,
        emit_basis_blob: false,
    };
    let random_reply = worker
        .generate_qwen_deflated_siblings(random_req.clone())
        .expect("generate_qwen_deflated_siblings with arm=Random, gamma=0.0");
    random_reply
        .validate_against(&random_req)
        .expect("random_reply.validate_against");
    assert_eq!(random_reply.qwen_siblings.len(), 3);
    for (idx, lane) in random_reply.qwen_siblings.iter().enumerate() {
        assert_eq!(lane.lane_index, idx);
        assert!(!lane.emitted_token_ids.is_empty());
    }

    // 3b. `arm = Deflated` with `whitener_ref` path preserved without inline float expansion.
    let deflated_req = QwenDeflatedSiblingsRequest {
        qwen_turn: QwenSiblingTurnSpec {
            prompt_token_ids: vec![10, 80],
            max_new_tokens: 6,
            temperature: 0.8,
            top_p: 1.0,
            min_p: 0.0,
            seed: 29,
            stop_token_ids: vec![QWEN3_IM_END, QWEN3_EOS_ENDOFTEXT],
            bank: CartridgeBank::Base,
            kv_slot: Some(KvSlotId::new("t3_sib_deflated")),
            capture_layers: vec![1],
            capture_residual: false,
            record_post_eos_final_forward: false,
            sidecar_safetensors_out: None,
            emit_sidecar_blob: false,
            ..Default::default()
        },
        k_siblings: 2,
        include_unperturbed_reference: true,
        arm: QwenDeflationArm::Deflated,
        gamma: 3.0,
        intervention_site: QwenInterventionSiteSpec {
            layer: 1,
            stem_lo: 0,
            stem_hi: 4,
            hook_point: LayerHookPoint::PreMlpNormalized,
        },
        whitener_ref: Some(whitener_ref.clone()),
        basis_safetensors_out: None,
        emit_basis_blob: false,
    };

    let wire_json = WorkerRequest::GenerateDeflatedSiblings {
        request: DeflatedSiblingsWireRequest::Qwen(deflated_req.clone()),
    }
    .to_wire_json_with_slot(None)
    .expect("serialize Qwen GenerateDeflatedSiblings wire JSON");
    assert!(
        wire_json.len() < 2_048 && !wire_json.contains("prior_whitened_vectors"),
        "whitener_ref must cross stdio as a path+sha256 reference without inline float expansion"
    );
    let wire_val: serde_json::Value = serde_json::from_str(&wire_json).expect("parse wire JSON");
    assert_eq!(
        wire_val["whitener_ref"]["safetensors_path"].as_str(),
        whitener_path.to_str()
    );
    assert_eq!(
        wire_val["whitener_ref"]["sha256"].as_str(),
        Some(whitener_sha256.as_str())
    );

    let deflated_reply = worker
        .generate_qwen_deflated_siblings(deflated_req.clone())
        .expect("generate_qwen_deflated_siblings with arm=Deflated and whitener_ref");
    deflated_reply
        .validate_against(&deflated_req)
        .expect("deflated_reply.validate_against");
    assert_eq!(deflated_reply.qwen_siblings.len(), 3);
    assert_eq!(
        deflated_reply
            .qwen_siblings
            .iter()
            .filter(|l| l.is_unperturbed_reference)
            .count(),
        1
    );
    for (idx, lane) in deflated_reply.qwen_siblings.iter().enumerate() {
        assert_eq!(lane.lane_index, idx);
    }

    // Tampered `whitener_ref.sha256` must fail closed on the worker.
    let mut bad_sha_req = deflated_req.clone();
    bad_sha_req.whitener_ref.as_mut().expect("whitener_ref").sha256 = "0".repeat(64);
    assert!(
        worker.generate_qwen_deflated_siblings(bad_sha_req).is_err(),
        "mismatched whitener_ref.sha256 must fail closed"
    );
    assert!(worker.is_healthy());

    // 3c. `arm = ShamDeflate`: verify `[stem_lo, stem_hi)` half-open interval, `lane_index`,
    //     `pre_divergence_cursor`, and `post_divergence_span` against `partition_qwen_sibling_tokens`.
    let prompt_tokens = vec![10_u32, 80_u32];
    let stem_lo = 1_usize;
    let stem_hi = 4_usize;
    let sham_req = QwenDeflatedSiblingsRequest {
        qwen_turn: QwenSiblingTurnSpec {
            prompt_token_ids: prompt_tokens.clone(),
            max_new_tokens: 6,
            temperature: 0.9,
            top_p: 1.0,
            min_p: 0.0,
            seed: 43,
            stop_token_ids: vec![QWEN3_IM_END, QWEN3_EOS_ENDOFTEXT],
            bank: CartridgeBank::Base,
            kv_slot: Some(KvSlotId::new("t3_sib_sham")),
            capture_layers: vec![1],
            capture_residual: false,
            record_post_eos_final_forward: false,
            sidecar_safetensors_out: None,
            emit_sidecar_blob: false,
            ..Default::default()
        },
        k_siblings: 3,
        include_unperturbed_reference: false,
        arm: QwenDeflationArm::ShamDeflate,
        gamma: 3.0,
        intervention_site: QwenInterventionSiteSpec {
            layer: 1,
            stem_lo,
            stem_hi,
            hook_point: LayerHookPoint::PreMlpNormalized,
        },
        whitener_ref: Some(whitener_ref),
        basis_safetensors_out: None,
        emit_basis_blob: false,
    };
    let sham_reply = worker
        .generate_qwen_deflated_siblings(sham_req.clone())
        .expect("generate_qwen_deflated_siblings with arm=ShamDeflate");
    sham_reply
        .validate_against(&sham_req)
        .expect("sham_reply.validate_against");
    assert_eq!(sham_reply.qwen_siblings.len(), 3);

    for (idx, lane) in sham_reply.qwen_siblings.iter().enumerate() {
        assert_eq!(lane.lane_index, idx);
        let expected_half_open_stem = lane
            .emitted_token_ids
            .len()
            .min(stem_hi)
            .saturating_sub(stem_lo);
        assert_eq!(
            lane.stem_token_count, expected_half_open_stem,
            "ShamDeflate lane {idx} must intervene strictly on half-open [stem_lo={stem_lo}, stem_hi={stem_hi})"
        );
    }

    assert!(
        !sham_reply.pairwise_cursors.is_empty(),
        "pairwise_cursors must be populated for k_siblings == 3"
    );
    let mut saw_diverged_with_cursor_and_span = false;
    for rec in &sham_reply.pairwise_cursors {
        assert!(rec.lane_a < rec.lane_b);
        let lane_a = &sham_reply.qwen_siblings[rec.lane_a];
        let lane_b = &sham_reply.qwen_siblings[rec.lane_b];
        let oracle = partition_qwen_sibling_tokens(prompt_tokens.len(), lane_a, lane_b);
        match &oracle {
            SiblingDivergenceVerdict::IdenticalNoDivergence { .. } => {
                assert_eq!(rec.verdict, SiblingPairVerdictKind::IdenticalNoDivergence);
                assert_eq!(rec.k_div, None);
            }
            SiblingDivergenceVerdict::StrictPrefix {
                cursor: exp_cur,
                branch_a: exp_a,
                branch_b: exp_b,
                ..
            }
            | SiblingDivergenceVerdict::Diverged {
                cursor: exp_cur,
                branch_a: exp_a,
                branch_b: exp_b,
            } => {
                let exp_kind = if matches!(oracle, SiblingDivergenceVerdict::Diverged { .. }) {
                    SiblingPairVerdictKind::Diverged
                } else {
                    SiblingPairVerdictKind::StrictPrefix
                };
                assert_eq!(rec.verdict, exp_kind);
                assert_eq!(rec.k_div, Some(exp_cur.k_div));

                let cur = rec
                    .pre_divergence_cursor
                    .as_ref()
                    .expect("non-identical sibling pair must carry pre_divergence_cursor");
                assert_eq!(cur.k_div, exp_cur.k_div);
                assert_eq!(cur.cursor_source, exp_cur.cursor_source);
                if cur.k_div == 0 {
                    assert_eq!(cur.cursor_source, PreDivergenceCursorSource::PromptEndAtZero);
                }
                assert_eq!(
                    cur.shared_emitted_prefix_tokens,
                    exp_cur.shared_emitted_prefix_tokens
                );

                let span_a = rec
                    .post_divergence_span
                    .as_ref()
                    .expect("non-identical sibling pair must carry post_divergence_span");
                assert_eq!(span_a.lane_index, exp_a.lane_index);
                assert_eq!(span_a.start_emitted_offset, exp_a.start_emitted_offset);
                assert_eq!(span_a.token_ids, exp_a.token_ids);
                assert_eq!(span_a.stop_reason, exp_a.stop_reason);

                if let Some(ref span_b) = rec.post_divergence_span_b {
                    assert_eq!(span_b.lane_index, exp_b.lane_index);
                    assert_eq!(span_b.start_emitted_offset, exp_b.start_emitted_offset);
                    assert_eq!(span_b.token_ids, exp_b.token_ids);
                    assert_eq!(span_b.stop_reason, exp_b.stop_reason);
                }
                saw_diverged_with_cursor_and_span = true;
            }
        }
    }
    assert!(
        saw_diverged_with_cursor_and_span,
        "16-way competitive ring must produce >= 1 diverged pair exercising pre_divergence_cursor & post_divergence_span"
    );
}

#[test]
fn test_4_live_failed_clone_kv_slot_preserves_prepopulated_dst_atomically() {
    let mut env = shared_env()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let worker_arc = env.ensure_healthy_worker();

    let dst_slot = "t4_atomic_dst_slot";
    let missing_src = "t4_missing_src_slot_404";
    let stops = vec![QWEN3_IM_END, QWEN3_EOS_ENDOFTEXT];

    // 1. Pre-populate `dst_slot` via an owning `SharedStdioWorkerHandle` with prefix token `[60]`.
    let mut dst_handle = SharedStdioWorkerHandle::new(Arc::clone(&worker_arc), dst_slot);
    WorkerTransport::prefill_token_batches(
        &mut dst_handle,
        CartridgeBank::Base,
        PenOwner::HarnessPen,
        &[vec![60]],
        KvPrefillDisposition::ResetSessionKv,
    )
    .expect("pre-populate dst_slot with [60]");

    let baseline = dst_handle
        .generate_raw_tokens(GenerateRawTokensRequest {
            phase: None,
            slot_id: Some("t4_probe_before_failed_clone".to_string()),
            prompt_token_ids: Vec::new(),
            prefix_slot_id: Some(dst_slot.to_string()),
            append_token_ids: vec![70],
            max_new_tokens: 2,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: Some(0),
            stop_token_ids: stops.clone(),
            bank: CartridgeBank::Base,
            register_mux: None,
            kv_persistence: Default::default(),
            tensor_vm_bundle_dir: None,
        })
        .expect("baseline continuation from pre-populated dst_slot");
    assert_eq!(
        baseline.emitted_token_ids.first().copied(),
        Some(160),
        "pre-populated dst_slot [60] + [70] must emit 160"
    );

    // 2. Attempt clone from non-existent `missing_src` into `dst_slot` from a foreign session handle,
    //    then drop the foreign handle (verifying neither the failed clone RPC nor foreign handle Drop
    //    clobbers or drops `dst_slot`!).
    {
        let mut foreign_handle =
            SharedStdioWorkerHandle::new(Arc::clone(&worker_arc), "t4_foreign_caller_slot");
        if let Ok(outcome) =
            foreign_handle.clone_kv_slot_with_role(missing_src, dst_slot, None, Vec::new())
        {
            assert!(
                !outcome.existed,
                "cloning from non-existent {missing_src:?} must never report existed == true"
            );
        }
    }

    assert!(
        dst_handle.is_worker_healthy(),
        "worker must remain healthy after failed clone from missing_src"
    );

    // 3. Also test direct `StdioQwenWorkerClient::clone_kv_slot` from non-existent `src` -> `dst_slot`.
    {
        let mut guard = worker_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Ok(existed) = guard.clone_kv_slot(missing_src, dst_slot) {
            assert!(!existed, "missing src clone must report existed == false");
        }
        assert!(guard.is_healthy());
    }

    // 4. Verify `dst_slot` remains 100% intact and usable (`[60] + [70] -> 160`, NOT wiped `170`!).
    let after_failed_clone = dst_handle
        .generate_raw_tokens(GenerateRawTokensRequest {
            phase: None,
            slot_id: Some("t4_probe_after_failed_clone".to_string()),
            prompt_token_ids: Vec::new(),
            prefix_slot_id: Some(dst_slot.to_string()),
            append_token_ids: vec![70],
            max_new_tokens: 2,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: Some(0),
            stop_token_ids: stops,
            bank: CartridgeBank::Base,
            register_mux: None,
            kv_persistence: Default::default(),
            tensor_vm_bundle_dir: None,
        })
        .expect("dst_slot must remain intact and usable after failed clone");

    assert_eq!(
        after_failed_clone.emitted_token_ids, baseline.emitted_token_ids,
        "failed clone from missing src corrupted or cleared pre-populated dst_slot"
    );
    assert_eq!(after_failed_clone.seq_len_after, baseline.seq_len_after);
}
