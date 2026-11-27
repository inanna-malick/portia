//! Physical `bf16` silent-prefix & `Delta x_0 + W_1(x_1 - x_0)` layer-restoration gate (`Brick 2B5` / `2C5`).

use anyhow::{bail, ensure, Context, Result};
use half::bf16;
use portia_compiler::discovery::DownstreamSwigluBlock;
use portia_compiler::export_safetensors::{
    export_cartridge_to_safetensors_dir_with_receipt, export_zero_widen_checkpoint_with_family,
    ExportSafetensorsOptions, ExportSafetensorsReceipt, PORTIA_EXPORT_RECEIPT_SCHEMA_V1,
};
use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_compiler::numerics::StateMatrix;
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_compiler::{
    apply_partial_rope_in_place, effective_rmsnorm_scale, find_latest_hf_snapshot,
    inspect_exact_safetensor_matrix_2d_shape, load_downstream_swiglu_block_with_convention,
    load_exact_safetensor_f64, load_exact_selective_bf16_rows, load_qwen_attention_layer,
    resolve_checkpoint_layout, LayerAttentionKind, QueryLayout, Qwen35CheckpointConfig,
    Qwen35GatedDeltaNetLayer, QwenAttentionLayerWeights, ResolvedCheckpointLayout,
};
use portia_core::bpe::QWEN3_IM_START;
use portia_core::relay::protocol::{InspectBf16ForwardReply, InspectBf16ForwardRequest};
use portia_core::{CartridgeBank, LayerIndex};
use portia_runtime::{spawn_configured_worker, StdioQwenWorkerClient, WorkerTransport};
use safetensors::tensor::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

pub const MIN_LIVE_BF16_SILENCE_PREFIXES: usize = 16;
const DEFAULT_LIVE_SILENT_PREFIX_LEN: usize = 8;

const NUM_SILENT_PREFIXES: usize = 4;
const SILENT_PREFIX_LEN: usize = 4;
const WU_STREAM_CHUNK_ROWS: usize = 4096;
const POS0_EXACT_ZERO_TOL: f64 = 1e-5;
const ZERO_WIDEN_MAX_LOGIT_TOL: f64 = 1e-5;
const ACTIVE_SILENT_MAX_LOGIT_TOL: f64 = 5e-2;
const PROTECTED_PROJ_FROB_TOL: f64 = 5e-2;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bf16PhysicalGateArmReceipt {
    pub arm_name: String,
    pub max_abs_logit_diff_vs_control: f64,
    pub argmax_match_fraction: f64,
    pub pos0_exact_zero_fraction: f64,
    pub max_protected_proj_frob: f64,
    pub restored_input_direct_delta_l2: f64,
    pub upstream_drift_mediated_l2: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bf16PhysicalGateReport {
    pub prefixes_checked: usize,
    pub zero_widen_vs_stock: Bf16PhysicalGateArmReceipt,
    pub active_vs_zero_widen: Bf16PhysicalGateArmReceipt,
    pub sham_vs_zero_widen: Option<Bf16PhysicalGateArmReceipt>,
    pub gate_holds: bool,
}

#[inline]
fn round_bf16(v: f64) -> f64 {
    bf16::from_f64(v).to_f64()
}

fn round_vec_bf16(xs: &[f64]) -> Vec<f64> {
    xs.iter().copied().map(round_bf16).collect()
}

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn l2_norm(xs: &[f64]) -> f64 {
    dot_f64(xs, xs).sqrt()
}

#[inline]
fn silu_bf16(x: f64) -> f64 {
    let xb = round_bf16(x);
    round_bf16(xb / (1.0 + (-xb).exp()))
}

fn rms_norm_bf16_vec(x: &[f64], eff_scale: &[f64], eps: f64) -> Vec<f64> {
    let d = x.len().max(1) as f64;
    let mean_sq = x.iter().map(|&v| v * v).sum::<f64>() / d;
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    x.iter()
        .zip(eff_scale.iter())
        .map(|(&xi, &si)| round_bf16(xi * inv_rms * si))
        .collect()
}

fn verify_optional_export_receipt(
    dir: &Path,
    expected_placement_prefix: Option<&str>,
) -> Result<Option<ExportSafetensorsReceipt>> {
    let receipt_path = dir.join("portia_export_receipt.json");
    if !receipt_path.exists() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&receipt_path)
        .with_context(|| format!("failed to read {}", receipt_path.display()))?;
    let receipt: ExportSafetensorsReceipt = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse {}", receipt_path.display()))?;
    if receipt.schema_version != PORTIA_EXPORT_RECEIPT_SCHEMA_V1 {
        bail!(
            "unsupported export receipt schema_version {:?} in {}",
            receipt.schema_version,
            receipt_path.display()
        );
    }
    if let Some(expected) = expected_placement_prefix {
        if !receipt.placement_kind.starts_with(expected) {
            bail!(
                "unexpected placement_kind {:?} in {} (expected prefix {expected:?})",
                receipt.placement_kind,
                receipt_path.display()
            );
        }
    }
    if receipt.patch_receipt.shards.is_empty() {
        bail!(
            "empty patch_receipt.shards in {}",
            receipt_path.display()
        );
    }
    for shard in &receipt.patch_receipt.shards {
        let shard_path = dir.join(&shard.filename);
        let bytes = fs::read(&shard_path).with_context(|| {
            format!(
                "missing shard {} referenced by {}",
                shard_path.display(),
                receipt_path.display()
            )
        })?;
        let digest = hex::encode(Sha256::digest(&bytes));
        if digest != shard.sha256 {
            bail!(
                "shard SHA-256 mismatch for {}: receipt={} disk={digest}",
                shard_path.display(),
                shard.sha256
            );
        }
    }
    Ok(Some(receipt))
}

fn orthonormal_basis_from_vectors(vecs: &[Vec<f64>], cols: usize) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for v in vecs {
        if v.len() != cols {
            continue;
        }
        let mut r = v.clone();
        for pass in 0..2 {
            let _ = pass;
            for q in &basis {
                let proj = dot_f64(&r, q);
                for (ri, &qi) in r.iter_mut().zip(q.iter()) {
                    *ri -= proj * qi;
                }
            }
        }
        let norm = l2_norm(&r);
        if norm > 1e-8 {
            for ri in &mut r {
                *ri /= norm;
            }
            basis.push(r);
        }
    }
    basis
}

/// Compute `||(W_arm - W_ctrl) * Q_prot^T||_F` across overlapping `[min_rows, min_cols]` and any
/// widened rows/cols when `q_basis` has orthonormal rows of length `arm_cols` (or `min_cols`).
fn proj_frob_state_matrix_delta(
    w_ctrl: &StateMatrix,
    w_arm: &StateMatrix,
    q_basis: &[Vec<f64>],
) -> f64 {
    if q_basis.is_empty() {
        return 0.0;
    }
    let q_cols = q_basis[0].len();
    let max_rows = w_ctrl.nrows().max(w_arm.nrows());
    let mut sum_sq = 0.0_f64;
    for r in 0..max_rows {
        let mut diff_row = vec![0.0_f64; q_cols];
        if r < w_arm.nrows() {
            let arm_r = w_arm.row(r);
            for c in 0..q_cols.min(arm_r.len()) {
                diff_row[c] += arm_r[c];
            }
        }
        if r < w_ctrl.nrows() {
            let ctrl_r = w_ctrl.row(r);
            for c in 0..q_cols.min(ctrl_r.len()) {
                diff_row[c] -= ctrl_r[c];
            }
        }
        for q in q_basis {
            let d = dot_f64(&diff_row, q);
            sum_sq += d * d;
        }
    }
    sum_sq.sqrt()
}

/// Transpose `w_down_cols` (`[m, d]` where row `m` is column `m` of `W_down`) on the fly to
/// evaluate `||(W_down_arm - W_down_ctrl) * Q_act^T||_F` for `Q_act` of width `m_max`.
fn proj_frob_w_down_cols_delta(
    down_ctrl: &StateMatrix,
    down_arm: &StateMatrix,
    d_model: usize,
    q_act_basis: &[Vec<f64>],
) -> f64 {
    if q_act_basis.is_empty() {
        return 0.0;
    }
    let m_q = q_act_basis[0].len();
    let mut sum_sq = 0.0_f64;
    for r_d in 0..d_model {
        let mut diff_row = vec![0.0_f64; m_q];
        for (m, dst) in diff_row.iter_mut().enumerate().take(m_q.min(down_arm.nrows())) {
            *dst += down_arm.row(m)[r_d];
        }
        for (m, dst) in diff_row.iter_mut().enumerate().take(m_q.min(down_ctrl.nrows())) {
            *dst -= down_ctrl.row(m)[r_d];
        }
        for q in q_act_basis {
            let d = dot_f64(&diff_row, q);
            sum_sq += d * d;
        }
    }
    sum_sq.sqrt()
}

enum LoadedAttnSubblock {
    FullGqa {
        attn: QwenAttentionLayerWeights,
        rope_theta: f64,
    },
    LinearDeltaNet(Qwen35GatedDeltaNetLayer),
}

struct LayerForwardTrace {
    out_seq: Vec<Vec<f64>>,
    pos0_attn_norm_in: Vec<f64>,
    pos0_o_proj_in: Vec<f64>,
    pos0_mlp_act_in: Vec<f64>,
}

fn forward_gqa_seq(
    attn: &QwenAttentionLayerWeights,
    rope_theta: f64,
    in_seq: &[Vec<f64>],
) -> (Vec<Vec<f64>>, Vec<f64>, Vec<f64>) {
    let seq_len = in_seq.len();
    let d = attn.hidden_dim;
    let hd = attn.head_dim;
    let n_q = attn.num_q_heads;
    let n_kv = attn.num_kv_heads;
    let grp = attn.kv_group_size();
    let eps = attn.rms_norm_eps;
    let inv_sqrt_hd = 1.0 / (hd as f64).sqrt();

    let normed_seq: Vec<Vec<f64>> = in_seq
        .iter()
        .map(|h| rms_norm_bf16_vec(h, &attn.input_norm_scale, eps))
        .collect();

    let mut k_seq = vec![vec![vec![0.0_f64; hd]; n_kv]; seq_len];
    let mut v_seq = vec![vec![vec![0.0_f64; hd]; n_kv]; seq_len];
    for pos in 0..seq_len {
        let k_in = &normed_seq[pos];
        for g in 0..n_kv {
            let r0 = g * hd;
            let mut k_vec: Vec<f64> = (0..hd)
                .map(|i| round_bf16(dot_f64(attn.w_k_proj.row(r0 + i), k_in)))
                .collect();
            if let Some(ref kn) = attn.k_norm_scale {
                k_vec = rms_norm_bf16_vec(&k_vec, kn, eps);
            }
            apply_partial_rope_in_place(&mut k_vec, attn.rotary_dim, pos, rope_theta);
            k_seq[pos][g] = round_vec_bf16(&k_vec);
            v_seq[pos][g] = (0..hd)
                .map(|i| round_bf16(dot_f64(attn.w_v_proj.row(r0 + i), k_in)))
                .collect();
        }
    }

    let mut deltas = Vec::with_capacity(seq_len);
    let mut pos0_concat = vec![0.0_f64; n_q * hd];

    for (q_pos, q_in) in normed_seq.iter().enumerate() {
        let mut concat_heads = vec![0.0_f64; n_q * hd];
        for h in 0..n_q {
            let g = h / grp;
            let q_r0 = attn.query_layout.head_query_row_offset(h, hd);
            let mut q_vec: Vec<f64> = (0..hd)
                .map(|i| round_bf16(dot_f64(attn.w_q_proj.row(q_r0 + i), q_in)))
                .collect();
            if let Some(ref qn) = attn.q_norm_scale {
                q_vec = rms_norm_bf16_vec(&q_vec, qn, eps);
            }
            apply_partial_rope_in_place(&mut q_vec, attn.rotary_dim, q_pos, rope_theta);
            q_vec = round_vec_bf16(&q_vec);

            let scores: Vec<f64> = (0..=q_pos)
                .map(|j| dot_f64(&q_vec, &k_seq[j][g]) * inv_sqrt_hd)
                .collect();
            let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let denom = exps.iter().sum::<f64>().max(1e-30);

            let mut head_val = vec![0.0_f64; hd];
            for (j, &e) in exps.iter().enumerate() {
                let p = e / denom;
                for i in 0..hd {
                    head_val[i] += p * v_seq[j][g][i];
                }
            }
            for hv in &mut head_val {
                *hv = round_bf16(*hv);
            }

            match attn.query_layout {
                QueryLayout::Plain => {
                    concat_heads[h * hd..(h + 1) * hd].copy_from_slice(&head_val);
                }
                QueryLayout::InterleavedOutputGate => {
                    let gate_r0 = q_r0 + hd;
                    for i in 0..hd {
                        let z_gate = dot_f64(attn.w_q_proj.row(gate_r0 + i), q_in);
                        let sig = round_bf16(1.0 / (1.0 + (-z_gate).exp()));
                        concat_heads[h * hd + i] = round_bf16(sig * head_val[i]);
                    }
                }
            }
        }
        if q_pos == 0 {
            pos0_concat.clone_from(&concat_heads);
        }
        let o_out: Vec<f64> = (0..d)
            .map(|r| round_bf16(dot_f64(attn.w_o_proj.row(r), &concat_heads)))
            .collect();
        deltas.push(o_out);
    }

    (deltas, normed_seq[0].clone(), pos0_concat)
}

fn forward_swiglu_mlp(
    mlp: &DownstreamSwigluBlock,
    eps: f64,
    h_post_attn: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let x_norm = rms_norm_bf16_vec(h_post_attn, &mlp.post_attn_norm_scale, eps);
    let m = mlp.intermediate_size;
    let d = mlp.hidden_dim;
    let mut act = vec![0.0_f64; m];
    let mut out = vec![0.0_f64; d];
    for (slot, act_slot) in act.iter_mut().enumerate() {
        let g = silu_bf16(dot_f64(mlp.w_gate.row(slot), &x_norm));
        let u = round_bf16(dot_f64(mlp.w_up.row(slot), &x_norm));
        let a = round_bf16(g * u);
        *act_slot = a;
        if a != 0.0 {
            let col = mlp.w_down_cols.row(slot);
            for (out_r, &col_r) in out.iter_mut().zip(col.iter()) {
                *out_r += a * col_r;
            }
        }
    }
    for v in &mut out {
        *v = round_bf16(*v);
    }
    (out, act)
}

fn forward_layer_seq(
    attn: &LoadedAttnSubblock,
    mlp: &DownstreamSwigluBlock,
    eps: f64,
    in_seq: &[Vec<f64>],
) -> Result<LayerForwardTrace> {
    let (attn_deltas, pos0_attn_norm_in, pos0_o_proj_in) = match attn {
        LoadedAttnSubblock::FullGqa { attn, rope_theta } => {
            forward_gqa_seq(attn, *rope_theta, in_seq)
        }
        LoadedAttnSubblock::LinearDeltaNet(dn) => {
            let mut state = dn.zero_state();
            let mut deltas = Vec::with_capacity(in_seq.len());
            for h in in_seq {
                let d_vec = dn.step_token(&mut state, h)?;
                deltas.push(round_vec_bf16(&d_vec));
            }
            let norm0 =
                rms_norm_bf16_vec(&in_seq[0], dn.gate_layer_view().input_norm_scale(), eps);
            (deltas, norm0, Vec::new())
        }
    };

    let mut out_seq = Vec::with_capacity(in_seq.len());
    let mut pos0_mlp_act_in = Vec::new();
    for (pos, (h_in, d_attn)) in in_seq.iter().zip(attn_deltas.iter()).enumerate() {
        let h_mid: Vec<f64> = h_in
            .iter()
            .zip(d_attn.iter())
            .map(|(&a, &b)| round_bf16(a + b))
            .collect();
        let (d_mlp, act) = forward_swiglu_mlp(mlp, eps, &h_mid);
        if pos == 0 {
            pos0_mlp_act_in = act;
        }
        let h_out: Vec<f64> = h_mid
            .iter()
            .zip(d_mlp.iter())
            .map(|(&a, &b)| round_bf16(a + b))
            .collect();
        out_seq.push(h_out);
    }

    Ok(LayerForwardTrace {
        out_seq,
        pos0_attn_norm_in,
        pos0_o_proj_in,
        pos0_mlp_act_in,
    })
}

fn load_layer_subblock(
    dir: &Path,
    cfg: &Qwen35CheckpointConfig,
    layout: &ResolvedCheckpointLayout,
    layer_idx: usize,
) -> Result<(LoadedAttnSubblock, DownstreamSwigluBlock)> {
    let kind = cfg
        .layer_schedule
        .get(layer_idx)
        .copied()
        .unwrap_or(LayerAttentionKind::FullGqa);
    let attn = match kind {
        LayerAttentionKind::FullGqa => {
            let weights = load_qwen_attention_layer(dir, layer_idx, cfg, layout)?;
            LoadedAttnSubblock::FullGqa {
                attn: weights,
                rope_theta: cfg.rope_theta,
            }
        }
        LayerAttentionKind::GatedDeltaNet => {
            let dn = Qwen35GatedDeltaNetLayer::load_from_safetensors(dir, layer_idx)?;
            LoadedAttnSubblock::LinearDeltaNet(dn)
        }
    };
    let mlp = load_downstream_swiglu_block_with_convention(
        dir,
        &layout.layer_prefix,
        layer_idx,
        cfg.rmsnorm_convention,
    )?;
    Ok((attn, mlp))
}

fn build_silent_prefixes(vocab_rows: usize) -> Vec<Vec<usize>> {
    let usable = vocab_rows.max(1);
    let mut prefixes: Vec<Vec<usize>> = (0..NUM_SILENT_PREFIXES)
        .map(|p| {
            (0..SILENT_PREFIX_LEN)
                .map(|t| (p * 7 + t * 3 + 1) % usable)
                .collect()
        })
        .collect();
    let im_start = QWEN3_IM_START as usize;
    if vocab_rows > im_start && !prefixes.is_empty() && !prefixes[0].is_empty() {
        prefixes[0][0] = im_start;
    }
    prefixes
}

fn load_prefix_embeddings(
    dir: &Path,
    embed_key: &str,
    prefixes: &[Vec<usize>],
) -> Result<Vec<Vec<Vec<f64>>>> {
    let unique_ids: Vec<usize> = prefixes
        .iter()
        .flatten()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let table = load_exact_selective_bf16_rows(dir, embed_key, &unique_ids)?;
    prefixes
        .iter()
        .map(|seq| {
            seq.iter()
                .map(|tok| {
                    table
                        .get(tok)
                        .map(|v| round_vec_bf16(v))
                        .ok_or_else(|| anyhow::anyhow!("missing embedding row {tok}"))
                })
                .collect()
        })
        .collect()
}

fn eval_bf16_arm(
    arm_name: &str,
    ctrl_dir: &Path,
    ctrl_cfg: &Qwen35CheckpointConfig,
    ctrl_layout: &ResolvedCheckpointLayout,
    arm_dir: &Path,
    prefixes: &[Vec<usize>],
) -> Result<(Bf16PhysicalGateArmReceipt, f64)> {
    let arm_cfg = Qwen35CheckpointConfig::from_checkpoint_dir(arm_dir)?;
    let arm_layout = resolve_checkpoint_layout(arm_dir, &arm_cfg)?;
    if arm_cfg.d_model != ctrl_cfg.d_model || arm_cfg.num_hidden_layers != ctrl_cfg.num_hidden_layers
    {
        bail!(
            "arm {arm_name} topology (d={}, L={}) mismatches control (d={}, L={})",
            arm_cfg.d_model,
            arm_cfg.num_hidden_layers,
            ctrl_cfg.d_model,
            ctrl_cfg.num_hidden_layers
        );
    }

    let mut x0_seqs = load_prefix_embeddings(ctrl_dir, &ctrl_layout.embed_tensor_key, prefixes)?;
    let mut x1_seqs = load_prefix_embeddings(arm_dir, &arm_layout.embed_tensor_key, prefixes)?;

    let mut max_protected_proj_frob = 0.0_f64;
    let mut restored_input_direct_delta_l2 = 0.0_f64;
    let mut upstream_drift_mediated_l2 = 0.0_f64;

    for layer_idx in 0..ctrl_cfg.num_hidden_layers {
        let (ctrl_attn, ctrl_mlp) = load_layer_subblock(ctrl_dir, ctrl_cfg, ctrl_layout, layer_idx)?;
        let (arm_attn, arm_mlp) = load_layer_subblock(arm_dir, &arm_cfg, &arm_layout, layer_idx)?;

        let mut pos0_attn_in_vecs = Vec::with_capacity(prefixes.len());
        let mut pos0_o_in_vecs = Vec::with_capacity(prefixes.len());
        let mut pos0_mlp_act_vecs = Vec::with_capacity(prefixes.len());

        let m_max = ctrl_mlp.intermediate_size.max(arm_mlp.intermediate_size);

        for p in 0..prefixes.len() {
            let y00 = forward_layer_seq(&ctrl_attn, &ctrl_mlp, ctrl_cfg.rms_norm_eps, &x0_seqs[p])?;
            let y10 = forward_layer_seq(&arm_attn, &arm_mlp, arm_cfg.rms_norm_eps, &x0_seqs[p])?;
            let y11 = forward_layer_seq(&arm_attn, &arm_mlp, arm_cfg.rms_norm_eps, &x1_seqs[p])?;

            for pos in 0..x0_seqs[p].len() {
                // Direct restored-input delta: (F_1(x_0) - x_0) - (F_0(x_0) - x_0) = y10 - y00
                let direct_vec: Vec<f64> = y10.out_seq[pos]
                    .iter()
                    .zip(y00.out_seq[pos].iter())
                    .map(|(&a, &b)| a - b)
                    .collect();
                restored_input_direct_delta_l2 =
                    restored_input_direct_delta_l2.max(l2_norm(&direct_vec));

                // Upstream-drift-mediated term: (F_1(x_1) - x_1) - (F_1(x_0) - x_0)
                let drift_vec: Vec<f64> = y11.out_seq[pos]
                    .iter()
                    .zip(x1_seqs[p][pos].iter())
                    .zip(y10.out_seq[pos].iter().zip(x0_seqs[p][pos].iter()))
                    .map(|((&y11_i, &x1_i), (&y10_i, &x0_i))| (y11_i - x1_i) - (y10_i - x0_i))
                    .collect();
                upstream_drift_mediated_l2 = upstream_drift_mediated_l2.max(l2_norm(&drift_vec));
            }

            pos0_attn_in_vecs.push(y00.pos0_attn_norm_in);
            if !y00.pos0_o_proj_in.is_empty() {
                pos0_o_in_vecs.push(y00.pos0_o_proj_in);
            }
            let mut padded_act = vec![0.0_f64; m_max];
            for (slot, &v) in y10.pos0_mlp_act_in.iter().enumerate() {
                padded_act[slot] = v;
            }
            pos0_mlp_act_vecs.push(padded_act);

            x0_seqs[p] = y00.out_seq;
            x1_seqs[p] = y11.out_seq;
        }

        let q_attn = orthonormal_basis_from_vectors(&pos0_attn_in_vecs, ctrl_cfg.d_model);
        if let (
            LoadedAttnSubblock::FullGqa { attn: c_a, .. },
            LoadedAttnSubblock::FullGqa { attn: a_a, .. },
        ) = (&ctrl_attn, &arm_attn)
        {
            max_protected_proj_frob = max_protected_proj_frob
                .max(proj_frob_state_matrix_delta(&c_a.w_q_proj, &a_a.w_q_proj, &q_attn))
                .max(proj_frob_state_matrix_delta(&c_a.w_k_proj, &a_a.w_k_proj, &q_attn))
                .max(proj_frob_state_matrix_delta(&c_a.w_v_proj, &a_a.w_v_proj, &q_attn));
            let o_cols = c_a.num_q_heads * c_a.head_dim;
            let q_o = orthonormal_basis_from_vectors(&pos0_o_in_vecs, o_cols);
            max_protected_proj_frob = max_protected_proj_frob
                .max(proj_frob_state_matrix_delta(&c_a.w_o_proj, &a_a.w_o_proj, &q_o));
        }

        let q_act = orthonormal_basis_from_vectors(&pos0_mlp_act_vecs, m_max);
        max_protected_proj_frob = max_protected_proj_frob.max(proj_frob_w_down_cols_delta(
            &ctrl_mlp.w_down_cols,
            &arm_mlp.w_down_cols,
            ctrl_cfg.d_model,
            &q_act,
        ));
    }

    // Final RMSNorm + streamed W_U logits & W_U protected-projection Frobenius check:
    let (_, ctrl_norm_raw) = load_exact_safetensor_f64(ctrl_dir, &ctrl_layout.final_norm_tensor_key)?;
    let (_, arm_norm_raw) = load_exact_safetensor_f64(arm_dir, &arm_layout.final_norm_tensor_key)?;
    let ctrl_final_scale = effective_rmsnorm_scale(ctrl_cfg.rmsnorm_convention, &ctrl_norm_raw);
    let arm_final_scale = effective_rmsnorm_scale(arm_cfg.rmsnorm_convention, &arm_norm_raw);

    let total_positions: usize = prefixes.iter().map(Vec::len).sum();
    let mut ctrl_final_states = Vec::with_capacity(total_positions);
    let mut arm_final_states = Vec::with_capacity(total_positions);
    let mut pos_is_zero = Vec::with_capacity(total_positions);
    let mut pos0_final_norm_vecs = Vec::with_capacity(prefixes.len());

    for p in 0..prefixes.len() {
        for pos in 0..prefixes[p].len() {
            let cf = rms_norm_bf16_vec(&x0_seqs[p][pos], &ctrl_final_scale, ctrl_cfg.rms_norm_eps);
            let af = rms_norm_bf16_vec(&x1_seqs[p][pos], &arm_final_scale, arm_cfg.rms_norm_eps);
            if pos == 0 {
                pos0_final_norm_vecs.push(cf.clone());
            }
            ctrl_final_states.push(cf);
            arm_final_states.push(af);
            pos_is_zero.push(pos == 0);
        }
    }

    let q_final = orthonormal_basis_from_vectors(&pos0_final_norm_vecs, ctrl_cfg.d_model);
    let mut ctrl_best = vec![(f64::NEG_INFINITY, 0usize); total_positions];
    let mut arm_best = vec![(f64::NEG_INFINITY, 0usize); total_positions];
    let mut pos_max_diff = vec![0.0_f64; total_positions];

    let (vocab_rows, d_u) =
        inspect_exact_safetensor_matrix_2d_shape(ctrl_dir, &ctrl_layout.output_head_tensor_key)?;
    let (arm_vocab_rows, arm_d_u) =
        inspect_exact_safetensor_matrix_2d_shape(arm_dir, &arm_layout.output_head_tensor_key)?;
    if vocab_rows != arm_vocab_rows || d_u != arm_d_u {
        bail!(
            "output head shape mismatch between control ({vocab_rows}, {d_u}) and arm {arm_name} ({arm_vocab_rows}, {arm_d_u})"
        );
    }

    // Stream both output heads in aligned row windows to bound peak memory on 151k-vocab models:
    let mut wu_proj_sq = 0.0_f64;
    let mut row_cursor = 0usize;
    while row_cursor < vocab_rows {
        let take = WU_STREAM_CHUNK_ROWS.min(vocab_rows - row_cursor);
        let row_ids: Vec<usize> = (row_cursor..row_cursor + take).collect();
        let ctrl_chunk =
            load_exact_selective_bf16_rows(ctrl_dir, &ctrl_layout.output_head_tensor_key, &row_ids)?;
        let arm_chunk =
            load_exact_selective_bf16_rows(arm_dir, &arm_layout.output_head_tensor_key, &row_ids)?;

        for &v_id in &row_ids {
            let c_row = &ctrl_chunk[&v_id];
            let a_row = &arm_chunk[&v_id];
            if !q_final.is_empty() && c_row != a_row {
                let diff_row: Vec<f64> = a_row
                    .iter()
                    .zip(c_row.iter())
                    .map(|(&a, &b)| a - b)
                    .collect();
                for q in &q_final {
                    let d = dot_f64(&diff_row, q);
                    wu_proj_sq += d * d;
                }
            }
            for idx in 0..total_positions {
                let lc = round_bf16(dot_f64(c_row, &ctrl_final_states[idx]));
                let la = round_bf16(dot_f64(a_row, &arm_final_states[idx]));
                if lc > ctrl_best[idx].0 {
                    ctrl_best[idx] = (lc, v_id);
                }
                if la > arm_best[idx].0 {
                    arm_best[idx] = (la, v_id);
                }
                let diff = (la - lc).abs();
                if diff > pos_max_diff[idx] {
                    pos_max_diff[idx] = diff;
                }
            }
        }
        row_cursor += take;
    }
    max_protected_proj_frob = max_protected_proj_frob.max(wu_proj_sq.sqrt());

    let max_abs_logit_diff_vs_control = pos_max_diff.iter().copied().fold(0.0_f64, f64::max);
    let argmax_matches = (0..total_positions)
        .filter(|&idx| ctrl_best[idx].1 == arm_best[idx].1)
        .count();
    let argmax_match_fraction = if total_positions > 0 {
        (argmax_matches as f64) / (total_positions as f64)
    } else {
        1.0
    };

    let pos0_total = pos_is_zero.iter().filter(|&&z| z).count();
    let pos0_zeros = (0..total_positions)
        .filter(|&idx| pos_is_zero[idx] && pos_max_diff[idx] <= POS0_EXACT_ZERO_TOL)
        .count();
    let pos0_exact_zero_fraction = if pos0_total > 0 {
        (pos0_zeros as f64) / (pos0_total as f64)
    } else {
        1.0
    };

    let mut pos_cursor = 0usize;
    let mut exact_prefix_sha_matches = 0usize;
    for p_seq in prefixes {
        let end = pos_cursor + p_seq.len();
        if pos_max_diff[pos_cursor..end].iter().all(|&d| d == 0.0) {
            exact_prefix_sha_matches += 1;
        }
        pos_cursor = end;
    }
    let exact_sha_match_fraction = if !prefixes.is_empty() {
        (exact_prefix_sha_matches as f64) / (prefixes.len() as f64)
    } else {
        1.0
    };

    Ok((
        Bf16PhysicalGateArmReceipt {
            arm_name: arm_name.to_owned(),
            max_abs_logit_diff_vs_control,
            argmax_match_fraction,
            pos0_exact_zero_fraction,
            max_protected_proj_frob,
            restored_input_direct_delta_l2,
            upstream_drift_mediated_l2,
        },
        exact_sha_match_fraction,
    ))
}

fn run_bf16_physical_gate_with_sha_fraction(
    stock_dir: &Path,
    zero_widen_dir: &Path,
    active_dir: &Path,
    sham_dir: Option<&Path>,
) -> Result<(Bf16PhysicalGateReport, f64)> {
    verify_optional_export_receipt(stock_dir, None)?;
    verify_optional_export_receipt(zero_widen_dir, Some("zero_widen"))?;
    verify_optional_export_receipt(active_dir, None)?;
    if let Some(sd) = sham_dir {
        verify_optional_export_receipt(sd, None)?;
    }

    let stock_cfg = Qwen35CheckpointConfig::from_checkpoint_dir(stock_dir)?;
    let stock_layout = resolve_checkpoint_layout(stock_dir, &stock_cfg)?;
    let (vocab_rows, _) =
        inspect_exact_safetensor_matrix_2d_shape(stock_dir, &stock_layout.embed_tensor_key)?;
    let prefixes = build_silent_prefixes(vocab_rows);

    let zw_cfg = Qwen35CheckpointConfig::from_checkpoint_dir(zero_widen_dir)?;
    let zw_layout = resolve_checkpoint_layout(zero_widen_dir, &zw_cfg)?;

    let (zero_widen_vs_stock, zw_sha_frac) = eval_bf16_arm(
        "zero_widen_vs_stock",
        stock_dir,
        &stock_cfg,
        &stock_layout,
        zero_widen_dir,
        &prefixes,
    )?;
    let (active_vs_zero_widen, active_sha_frac) = eval_bf16_arm(
        "active_vs_zero_widen",
        zero_widen_dir,
        &zw_cfg,
        &zw_layout,
        active_dir,
        &prefixes,
    )?;
    let sham_vs_zero_widen = match sham_dir {
        Some(sd) => Some(
            eval_bf16_arm(
                "sham_vs_zero_widen",
                zero_widen_dir,
                &zw_cfg,
                &zw_layout,
                sd,
                &prefixes,
            )?
            .0,
        ),
        None => None,
    };

    let zw_ok = zero_widen_vs_stock.max_abs_logit_diff_vs_control <= ZERO_WIDEN_MAX_LOGIT_TOL
        && (zero_widen_vs_stock.argmax_match_fraction - 1.0).abs() <= 1e-12
        && (zero_widen_vs_stock.pos0_exact_zero_fraction - 1.0).abs() <= 1e-12
        && zero_widen_vs_stock.max_protected_proj_frob <= ZERO_WIDEN_MAX_LOGIT_TOL;

    let active_ok = active_vs_zero_widen.max_abs_logit_diff_vs_control <= ACTIVE_SILENT_MAX_LOGIT_TOL
        && active_vs_zero_widen.argmax_match_fraction >= 0.99
        && (active_vs_zero_widen.pos0_exact_zero_fraction - 1.0).abs() <= 1e-12
        && active_vs_zero_widen.max_protected_proj_frob <= PROTECTED_PROJ_FROB_TOL;

    let sham_ok = sham_vs_zero_widen.as_ref().is_none_or(|s| {
        s.pos0_exact_zero_fraction >= 1.0 - 1e-12
            && s.max_protected_proj_frob <= PROTECTED_PROJ_FROB_TOL
    });

    Ok((
        Bf16PhysicalGateReport {
            prefixes_checked: prefixes.len(),
            zero_widen_vs_stock,
            active_vs_zero_widen,
            sham_vs_zero_widen,
            gate_holds: zw_ok && active_ok && sham_ok,
        },
        active_sha_frac.min(zw_sha_frac),
    ))
}

pub fn run_bf16_physical_gate(
    stock_dir: &Path,
    zero_widen_dir: &Path,
    active_dir: &Path,
    sham_dir: Option<&Path>,
) -> Result<Bf16PhysicalGateReport> {
    run_bf16_physical_gate_with_sha_fraction(stock_dir, zero_widen_dir, active_dir, sham_dir)
        .map(|(rep, _)| rep)
}

/// Physical silence tolerances for [`run_live_worker_bf16_silence_gate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bf16SilenceGateThresholds {
    pub max_direct_slot_down_write_l2: f64,
    pub max_end_to_end_slot_down_write_l2: f64,
    pub max_abs_logit_diff: f64,
    pub min_argmax_match_fraction: f64,
}

impl Default for Bf16SilenceGateThresholds {
    fn default() -> Self {
        Self {
            max_direct_slot_down_write_l2: ACTIVE_SILENT_MAX_LOGIT_TOL,
            max_end_to_end_slot_down_write_l2: ACTIVE_SILENT_MAX_LOGIT_TOL,
            max_abs_logit_diff: ACTIVE_SILENT_MAX_LOGIT_TOL,
            min_argmax_match_fraction: 0.99,
        }
    }
}

/// Per-layer real-kernel `bf16` silence and restored-input (`x_0` vs `x_1`) summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bf16SilenceLayerSummary {
    pub layer: usize,
    pub max_stock_down_write_l2: f64,
    pub max_restored_direct_slot_down_write_l2: f64,
    pub max_end_to_end_slot_down_write_l2: f64,
    pub max_upstream_mediated_drift_l2: f64,
    pub max_appended_slot_gate: Option<f64>,
    pub min_exact_zero_fraction: f64,
}

/// Per-bank live-worker `bf16` silence summary across all inspected layers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bf16SilenceBankSummary {
    pub bank: CartridgeBank,
    pub max_direct_slot_down_write_l2: f64,
    pub max_end_to_end_slot_down_write_l2: f64,
    pub max_upstream_mediated_drift_l2: f64,
    pub max_abs_logit_diff: f64,
    pub argmax_match_fraction: f64,
    pub exact_logits_sha256_match_fraction: f64,
    pub per_layer: Vec<Bf16SilenceLayerSummary>,
    pub bank_holds: bool,
}

/// Live-worker `bf16` silence gate report across `>= 16` background prefixes (`Brick 2C5` / `2D5`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bf16SilenceGateReport {
    pub worker_pid: u32,
    pub cartridge_sha256: String,
    pub active_bank: CartridgeBank,
    #[serde(default)]
    pub swept_banks: Vec<CartridgeBank>,
    #[serde(default)]
    pub per_bank: Vec<Bf16SilenceBankSummary>,
    pub compute_dtype: String,
    pub qualification_tier: String,
    pub prefixes_checked: usize,
    pub inspect_layers: Vec<usize>,
    pub max_direct_slot_down_write_l2: f64,
    pub max_end_to_end_slot_down_write_l2: f64,
    pub max_upstream_mediated_drift_l2: f64,
    pub max_abs_logit_diff: f64,
    pub argmax_match_fraction: f64,
    pub exact_logits_sha256_match_fraction: f64,
    pub per_layer: Vec<Bf16SilenceLayerSummary>,
    pub thresholds: Bf16SilenceGateThresholds,
    pub gate_holds: bool,
}

/// Synthesize deterministic natural-vocabulary background token prefixes (`>= 16` batches,
/// explicitly covering `QWEN3_IM_START` `151644` at `pos == 0` and mid-context when inside vocab).
#[must_use]
pub fn default_live_bf16_background_prefixes(count: usize, vocab_rows: u32) -> Vec<Vec<u32>> {
    let n = count.max(MIN_LIVE_BF16_SILENCE_PREFIXES);
    let safe_vocab = vocab_rows.clamp(16, 151_600);
    let span = (safe_vocab - 1).max(1);
    let mut state = 0x2026_1126_02C5_BF16_u64;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let has_im_start = vocab_rows > QWEN3_IM_START;
    (0..n)
        .map(|idx| {
            let mut seq: Vec<u32> = (0..DEFAULT_LIVE_SILENT_PREFIX_LEN)
                .map(|_| 1 + (next_u64() % u64::from(span)) as u32)
                .collect();
            if has_im_start && !seq.is_empty() {
                if idx % 2 == 0 {
                    seq[0] = QWEN3_IM_START;
                } else if idx % 4 == 1 && seq.len() > 4 {
                    seq[4] = QWEN3_IM_START;
                }
            }
            seq
        })
        .collect()
}

fn extract_native_replacement_layers(raw_doc: &serde_json::Value, path: &Path) -> Result<BTreeSet<usize>> {
    let mut layers = BTreeSet::new();
    for candidate in [
        raw_doc.get("native_slot_replacements"),
        raw_doc.get("manifest").and_then(|m| m.get("native_slot_replacements")),
    ]
    .into_iter()
    .flatten()
    {
        if candidate.is_null() {
            continue;
        }
        let arr = candidate.as_array().ok_or_else(|| {
            anyhow::anyhow!(
                "`native_slot_replacements` in {} must be a JSON array",
                path.display()
            )
        })?;
        for (idx, item) in arr.iter().enumerate() {
            let layer_u64 = item
                .get("layer_index")
                .or_else(|| item.get("layer_idx"))
                .or_else(|| item.get("layer"))
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "`native_slot_replacements[{idx}]` in {} missing integer `layer_index`",
                        path.display()
                    )
                })?;
            layers.insert(usize::try_from(layer_u64)?);
        }
    }
    Ok(layers)
}

struct ParsedGateManifest {
    sha256: String,
    raw_doc: serde_json::Value,
    manifest: WireCartridgeManifestJson,
    layers: Vec<usize>,
    swept_banks: Vec<CartridgeBank>,
    has_widened_mlp_slots: bool,
    has_native_slot_replacements: bool,
    has_vocab_patches: bool,
    has_projected_dense_edits: bool,
}

impl ParsedGateManifest {
    fn needs_static_physical_gate(&self) -> bool {
        self.manifest.widened_slots == 0
            || self.has_native_slot_replacements
            || self.has_vocab_patches
            || self.has_projected_dense_edits
    }
}

fn extract_json_array_non_empty(raw_doc: &serde_json::Value, key: &str, path: &Path) -> Result<bool> {
    let mut non_empty = false;
    for candidate in [
        raw_doc.get(key),
        raw_doc.get("manifest").and_then(|m| m.get(key)),
    ]
    .into_iter()
    .flatten()
    {
        if candidate.is_null() {
            continue;
        }
        let arr = candidate.as_array().ok_or_else(|| {
            anyhow::anyhow!("`{key}` in {} must be a JSON array", path.display())
        })?;
        if !arr.is_empty() {
            non_empty = true;
        }
    }
    Ok(non_empty)
}

fn parse_gate_manifest(cartridge_path: &Path) -> Result<ParsedGateManifest> {
    let bytes = fs::read(cartridge_path)
        .with_context(|| format!("failed reading cartridge {}", cartridge_path.display()))?;
    let sha256 = hex::encode(Sha256::digest(&bytes));
    let raw_doc: serde_json::Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed parsing JSON in {}", cartridge_path.display()))?;
    let manifest_val = raw_doc.get("manifest").unwrap_or(&raw_doc);
    let manifest: WireCartridgeManifestJson = serde_json::from_value(manifest_val.clone())
        .with_context(|| format!("failed parsing cartridge {}", cartridge_path.display()))?;

    let mut layers = BTreeSet::new();
    for &lk in manifest.permanent_static.keys() {
        layers.insert(lk.get());
    }
    let native_layers = extract_native_replacement_layers(&raw_doc, cartridge_path)?;
    let has_native_slot_replacements =
        extract_json_array_non_empty(&raw_doc, "native_slot_replacements", cartridge_path)?;
    let has_projected_dense_edits =
        extract_json_array_non_empty(&raw_doc, "projected_dense_edits", cartridge_path)?;
    layers.extend(native_layers.iter().copied());

    let mut has_explicit_base_bank = false;
    let mut named_banks = BTreeSet::new();
    for (bk, layer_map) in &manifest.banks {
        let bank = bk.bank();
        if bank == CartridgeBank::Base {
            has_explicit_base_bank = true;
        } else {
            named_banks.insert(bank);
        }
        for &lk in layer_map.keys() {
            layers.insert(lk.get());
        }
    }

    let has_vocab_patches = !manifest.vocab_patches.is_empty();
    let has_widened_mlp_slots = manifest.widened_slots > 0;

    let has_base_edits = !manifest.permanent_static.is_empty()
        || has_native_slot_replacements
        || has_vocab_patches
        || has_projected_dense_edits
        || has_explicit_base_bank;
    let mut swept_banks = Vec::new();
    if has_base_edits || named_banks.is_empty() {
        swept_banks.push(CartridgeBank::Base);
    }
    swept_banks.extend(named_banks);

    Ok(ParsedGateManifest {
        sha256,
        raw_doc,
        manifest,
        layers: layers.into_iter().collect(),
        swept_banks,
        has_widened_mlp_slots,
        has_native_slot_replacements,
        has_vocab_patches,
        has_projected_dense_edits,
    })
}

fn normalize_worker_compute_dtype(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bfloat16" | "torch.bfloat16" | "bf16" => "bfloat16".to_string(),
        "float16" | "torch.float16" | "fp16" | "half" | "torch.half" => "float16".to_string(),
        "float32" | "torch.float32" | "fp32" | "float" => "float32".to_string(),
        other => other.to_string(),
    }
}

struct ReplyDtypeAccumulator {
    saw_reply: bool,
    any_missing_dtype: bool,
    consistent_dtype: Option<String>,
    dtype_conflict: bool,
    all_native_true: bool,
    any_native_false: bool,
}

impl ReplyDtypeAccumulator {
    const fn new() -> Self {
        Self {
            saw_reply: false,
            any_missing_dtype: false,
            consistent_dtype: None,
            dtype_conflict: false,
            all_native_true: true,
            any_native_false: false,
        }
    }

    fn observe(&mut self, reply: &InspectBf16ForwardReply) {
        self.saw_reply = true;
        match reply
            .compute_dtype
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(raw_dt) => {
                let norm = normalize_worker_compute_dtype(raw_dt);
                match &self.consistent_dtype {
                    None => self.consistent_dtype = Some(norm),
                    Some(prev) if prev != &norm => self.dtype_conflict = true,
                    Some(_) => {}
                }
            }
            None => {
                self.any_missing_dtype = true;
            }
        }
        match reply.native_bf16_supported {
            Some(true) => {}
            Some(false) => {
                self.all_native_true = false;
                self.any_native_false = true;
            }
            None => {
                self.all_native_true = false;
            }
        }
    }

    fn finish(&self) -> (Option<String>, Option<bool>) {
        let eff_dtype = if !self.saw_reply || self.any_missing_dtype {
            None
        } else if self.dtype_conflict {
            Some("inconsistent_dtype".to_string())
        } else {
            self.consistent_dtype.clone()
        };
        let eff_native = if !self.saw_reply {
            None
        } else if self.any_native_false {
            Some(false)
        } else if self.all_native_true {
            Some(true)
        } else {
            None
        };
        (eff_dtype, eff_native)
    }
}

fn classify_dtype_qualification(
    observed_dtype: Option<&str>,
    observed_native_bf16: Option<bool>,
    allow_fp16_dev: bool,
) -> (bool, String) {
    let Some(compute_dtype) = observed_dtype.map(str::trim).filter(|s| !s.is_empty()) else {
        return (false, "unqualified_missing_dtype".to_string());
    };
    match compute_dtype {
        "bfloat16" => match observed_native_bf16 {
            Some(true) => (true, "qualified_bf16".to_string()),
            None if allow_fp16_dev => (true, "diagnostic_unverified_bf16".to_string()),
            None => (false, "unqualified_unverified_bf16".to_string()),
            Some(false) if allow_fp16_dev => (true, "diagnostic_emulated_bf16".to_string()),
            Some(false) => (false, "unqualified_emulated_bf16".to_string()),
        },
        "float16" if allow_fp16_dev => (true, "diagnostic_fp16".to_string()),
        "float16" => (false, "unqualified_fp16".to_string()),
        other => (false, format!("unqualified_{other}")),
    }
}

fn sidecar_bf16_max_abs_diff(path_a: &Path, path_b: &Path, tensor_name: &str) -> Option<f64> {
    let bytes_a = fs::read(path_a).ok()?;
    let bytes_b = fs::read(path_b).ok()?;
    let st_a = SafeTensors::deserialize(&bytes_a).ok()?;
    let st_b = SafeTensors::deserialize(&bytes_b).ok()?;
    let ta = st_a.tensor(tensor_name).ok()?;
    let tb = st_b.tensor(tensor_name).ok()?;
    if ta.dtype() != Dtype::BF16
        || tb.dtype() != Dtype::BF16
        || ta.shape() != tb.shape()
        || ta.shape().len() != 2
        || ta.shape()[0] == 0
        || ta.shape()[1] == 0
    {
        return None;
    }
    let expected_bytes = ta.shape()[0].checked_mul(ta.shape()[1])?.checked_mul(2)?;
    if ta.data().len() != expected_bytes || tb.data().len() != expected_bytes {
        return None;
    }
    let mut max_diff = 0.0_f64;
    for (ca, cb) in ta.data().chunks_exact(2).zip(tb.data().chunks_exact(2)) {
        let va = bf16::from_le_bytes([ca[0], ca[1]]).to_f64();
        let vb = bf16::from_le_bytes([cb[0], cb[1]]).to_f64();
        if !va.is_finite() || !vb.is_finite() {
            return None;
        }
        let diff = (va - vb).abs();
        if !diff.is_finite() {
            return None;
        }
        max_diff = max_diff.max(diff);
    }
    Some(max_diff)
}

fn sidecar_bf16_max_row_l2_diff(path_a: &Path, path_b: &Path, tensor_name: &str) -> Option<f64> {
    let bytes_a = fs::read(path_a).ok()?;
    let bytes_b = fs::read(path_b).ok()?;
    let st_a = SafeTensors::deserialize(&bytes_a).ok()?;
    let st_b = SafeTensors::deserialize(&bytes_b).ok()?;
    let ta = st_a.tensor(tensor_name).ok()?;
    let tb = st_b.tensor(tensor_name).ok()?;
    if ta.dtype() != Dtype::BF16
        || tb.dtype() != Dtype::BF16
        || ta.shape() != tb.shape()
        || ta.shape().len() != 2
        || ta.shape()[0] == 0
        || ta.shape()[1] == 0
    {
        return None;
    }
    let cols = ta.shape()[1];
    let row_bytes = cols.checked_mul(2)?;
    let expected_bytes = ta.shape()[0].checked_mul(row_bytes)?;
    if ta.data().len() != expected_bytes || tb.data().len() != expected_bytes {
        return None;
    }
    let mut max_l2 = 0.0_f64;
    for (ra, rb) in ta
        .data()
        .chunks_exact(row_bytes)
        .zip(tb.data().chunks_exact(row_bytes))
    {
        let mut sum_sq = 0.0_f64;
        for (ca, cb) in ra.chunks_exact(2).zip(rb.chunks_exact(2)) {
            let va = bf16::from_le_bytes([ca[0], ca[1]]).to_f64();
            let vb = bf16::from_le_bytes([cb[0], cb[1]]).to_f64();
            if !va.is_finite() || !vb.is_finite() {
                return None;
            }
            let d = va - vb;
            sum_sq += d * d;
        }
        let row_l2 = sum_sq.sqrt();
        if !row_l2.is_finite() {
            return None;
        }
        max_l2 = max_l2.max(row_l2);
    }
    Some(max_l2)
}

fn verified_optional_mlp_input_row_l2_diff(
    stock_sidecar: &Path,
    active_sidecar: &Path,
    tensor_name: &str,
) -> Result<Option<f64>> {
    let bytes_a = fs::read(stock_sidecar)
        .with_context(|| format!("failed reading stock sidecar {}", stock_sidecar.display()))?;
    let bytes_b = fs::read(active_sidecar)
        .with_context(|| format!("failed reading active sidecar {}", active_sidecar.display()))?;
    let st_a = SafeTensors::deserialize(&bytes_a)
        .map_err(|e| anyhow::anyhow!("corrupt stock sidecar {}: {e}", stock_sidecar.display()))?;
    let st_b = SafeTensors::deserialize(&bytes_b)
        .map_err(|e| anyhow::anyhow!("corrupt active sidecar {}: {e}", active_sidecar.display()))?;
    let has_a = st_a.names().contains(&tensor_name);
    let has_b = st_b.names().contains(&tensor_name);
    if !has_a && !has_b {
        return Ok(None);
    }
    let l2 = sidecar_bf16_max_row_l2_diff(stock_sidecar, active_sidecar, tensor_name).ok_or_else(
        || {
            anyhow::anyhow!(
                "invalid, shape-mismatched, or non-finite `{tensor_name}` bf16 tensor between {} and {}",
                stock_sidecar.display(),
                active_sidecar.display()
            )
        },
    )?;
    Ok(Some(l2))
}

fn resolve_bf16_gate_checkpoint_dir(
    worker: &StdioQwenWorkerClient,
    model_hint: Option<&str>,
    manifest: &WireCartridgeManifestJson,
) -> Result<PathBuf> {
    if let Some(raw_resolved) = worker
        .provenance
        .resolved_model_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let p = PathBuf::from(raw_resolved);
        ensure!(
            p.join("config.json").is_file(),
            "worker resolved_model_path {} is missing config.json",
            p.display()
        );
        return Ok(p);
    }
    for cand in [model_hint, Some(worker.provenance.requested_model.as_str())]
        .into_iter()
        .flatten()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let p = Path::new(cand);
        if p.join("config.json").is_file() {
            return Ok(p.to_path_buf());
        }
        if let Some(snap) = find_latest_hf_snapshot(cand) {
            return Ok(snap);
        }
    }
    if let Ok(Some(fam)) = manifest.model_family() {
        if let Some(snap) = find_latest_hf_snapshot(fam) {
            return Ok(snap);
        }
    }
    bail!("bf16-gate requires a resolvable local checkpoint directory (`config.json` + `.safetensors`) to physically verify static/native/vocab cartridge edits")
}

#[allow(clippy::too_many_arguments)]
fn run_static_export_physical_gate_for_manifest(
    stock_ckpt_dir: &Path,
    cartridge_path: &Path,
    parsed: &ParsedGateManifest,
    model_family_hint: Option<&str>,
    prefix_token_batches: &[Vec<u32>],
    effective_layers: &[usize],
    stock_replies: &[InspectBf16ForwardReply],
    stock_sidecars: &[PathBuf],
    dtype_acc: &mut ReplyDtypeAccumulator,
) -> Result<(Bf16PhysicalGateReport, f64)> {
    let export_tmp = tempfile::tempdir().context("failed creating bf16 physical export tempdir")?;
    let zw_dir = export_tmp.path().join("zero_widen_ref");
    let active_dir = export_tmp.path().join("active_static_export");

    let zw_slots = NonZeroUsize::new(parsed.manifest.widened_slots.max(1)).expect("non-zero");
    export_zero_widen_checkpoint_with_family(
        stock_ckpt_dir,
        &zw_dir,
        zw_slots,
        true,
        model_family_hint,
    )
    .with_context(|| {
        format!(
            "failed exporting zero-widen reference checkpoint from {}",
            stock_ckpt_dir.display()
        )
    })?;

    let has_any_widened_entries = parsed.manifest.permanent_static.values().any(|v| !v.is_empty())
        || parsed
            .manifest
            .banks
            .values()
            .any(|m| m.values().any(|v| !v.is_empty()));
    let effective_cart_json = if has_any_widened_entries && parsed.has_native_slot_replacements {
        // Dynamic widened MLP slots are verified on the live worker; isolate the non-widened
        // native/vocab/projected-dense slice so `NativeSlotReplace` export can verify it cleanly.
        let mut base_obj = parsed
            .raw_doc
            .get("manifest")
            .unwrap_or(&parsed.raw_doc)
            .clone();
        let obj = base_obj.as_object_mut().ok_or_else(|| {
            anyhow::anyhow!("cartridge manifest in {} must be a JSON object", cartridge_path.display())
        })?;
        obj.insert("widened_slots".to_string(), serde_json::json!(0));
        obj.insert("banks".to_string(), serde_json::json!({}));
        obj.insert("permanent_static".to_string(), serde_json::json!({}));
        for top_key in ["native_slot_replacements", "projected_dense_edits"] {
            if !obj.contains_key(top_key) {
                if let Some(v) = parsed.raw_doc.get(top_key) {
                    obj.insert(top_key.to_string(), v.clone());
                }
            }
        }
        let slice_path = export_tmp.path().join("static_native_vocab_slice.json");
        fs::write(&slice_path, serde_json::to_vec(&base_obj)?)
            .context("failed writing static native/vocab slice cartridge JSON")?;
        slice_path
    } else if parsed.raw_doc.get("manifest").is_some() {
        let mut base_obj = parsed.raw_doc["manifest"].clone();
        if let Some(obj) = base_obj.as_object_mut() {
            for top_key in ["native_slot_replacements", "projected_dense_edits"] {
                if !obj.contains_key(top_key) {
                    if let Some(v) = parsed.raw_doc.get(top_key) {
                        obj.insert(top_key.to_string(), v.clone());
                    }
                }
            }
        }
        let unwrapped_path = export_tmp.path().join("unwrapped_manifest.json");
        fs::write(&unwrapped_path, serde_json::to_vec(&base_obj)?)
            .context("failed writing unwrapped cartridge JSON")?;
        unwrapped_path
    } else {
        cartridge_path.to_path_buf()
    };

    let export_opts = ExportSafetensorsOptions {
        static_only: true,
        launch_options: WorkerLaunchOptions {
            model_family: model_family_hint.map(str::to_owned),
            allow_cartridge_model_mismatch: false,
            ..Default::default()
        },
        ..Default::default()
    };
    export_cartridge_to_safetensors_dir_with_receipt(
        stock_ckpt_dir,
        &effective_cart_json,
        &active_dir,
        &[],
        true,
        &export_opts,
    )
    .with_context(|| {
        format!(
            "failed exporting static/native/vocab cartridge {} onto {}",
            cartridge_path.display(),
            stock_ckpt_dir.display()
        )
    })?;

    let (mut phys_rep, mut phys_sha_frac) =
        run_bf16_physical_gate_with_sha_fraction(stock_ckpt_dir, &zw_dir, &active_dir, None)?;

    // Also evaluate the exported checkpoint directly on a real worker across the full requested
    // `prefix_token_batches` so hardware qualification and input-token coverage come from the
    // active exported artifact itself (`ASTRA Wave 2F #5`).
    let active_model_str = active_dir.to_string_lossy();
    let launch_opts = WorkerLaunchOptions {
        model_family: model_family_hint.map(str::to_owned),
        ..Default::default()
    };
    let mut active_worker = spawn_configured_worker(
        active_model_str.as_ref(),
        Some(Path::new("none")),
        None,
        "none",
        true,
        &launch_opts,
    )
    .with_context(|| {
        format!(
            "failed spawning worker on exported static checkpoint {}",
            active_dir.display()
        )
    })?;
    let mut exp_argmax_matches = 0usize;
    let mut exp_sha_matches = 0usize;
    let mut exp_max_logit_diff = 0.0_f64;
    for (idx, batch) in prefix_token_batches.iter().enumerate() {
        let exp_sc = export_tmp
            .path()
            .join(format!("exported_active_p{idx:04}.safetensors"));
        let exp_reply = WorkerTransport::inspect_bf16_forward(
            &mut active_worker,
            InspectBf16ForwardRequest {
                token_ids: batch.clone(),
                inspect_layers: effective_layers.to_vec(),
                bank: CartridgeBank::Base,
                restore_layer_inputs: BTreeMap::new(),
                restore_sidecar_path: None,
                record_sidecar_out: Some(exp_sc.clone()),
                return_layer_inputs_inline: false,
                top_k_logits: 16,
            },
        )
        .with_context(|| {
            format!("exported active inspect_bf16_forward failed on prefix {idx}")
        })?;
        dtype_acc.observe(&exp_reply);
        let diff = sidecar_bf16_max_abs_diff(&stock_sidecars[idx], &exp_sc, "logits").ok_or_else(
            || {
                anyhow::anyhow!(
                    "exported active bf16 `logits` sidecar mismatch or non-finite values on prefix {idx}"
                )
            },
        )?;
        exp_max_logit_diff = exp_max_logit_diff.max(diff);
        if exp_reply.argmax_token_id == stock_replies[idx].argmax_token_id {
            exp_argmax_matches += 1;
        }
        if !stock_replies[idx].full_logits_sha256.is_empty()
            && exp_reply.full_logits_sha256 == stock_replies[idx].full_logits_sha256
        {
            exp_sha_matches += 1;
        }
    }
    let n_f64 = prefix_token_batches.len().max(1) as f64;
    let exp_argmax_frac = (exp_argmax_matches as f64) / n_f64;
    let exp_sha_frac = (exp_sha_matches as f64) / n_f64;
    phys_rep.active_vs_zero_widen.max_abs_logit_diff_vs_control = phys_rep
        .active_vs_zero_widen
        .max_abs_logit_diff_vs_control
        .max(exp_max_logit_diff);
    phys_rep.active_vs_zero_widen.argmax_match_fraction = phys_rep
        .active_vs_zero_widen
        .argmax_match_fraction
        .min(exp_argmax_frac);
    if exp_max_logit_diff > ACTIVE_SILENT_MAX_LOGIT_TOL || exp_argmax_frac < 0.99 {
        phys_rep.gate_holds = false;
    }
    phys_sha_frac = phys_sha_frac.min(exp_sha_frac);

    Ok((phys_rep, phys_sha_frac))
}

/// Run the live-worker `bf16` silent-prefix & restored-input (`record_sidecar_out` ->
/// `restore_sidecar_path`) gate on a single worker PID (`0` subprocess respawn), requiring
/// qualified `"bfloat16"` worker compute dtype (`allow_fp16_dev == false`).
pub fn run_live_worker_bf16_silence_gate(
    worker: &mut StdioQwenWorkerClient,
    cartridge_path: &Path,
    inspect_layers: &[usize],
    prefix_token_batches: &[Vec<u32>],
    thresholds: &Bf16SilenceGateThresholds,
) -> Result<Bf16SilenceGateReport> {
    run_live_worker_bf16_silence_gate_with_options(
        worker,
        cartridge_path,
        inspect_layers,
        prefix_token_batches,
        thresholds,
        false,
    )
}

/// Run the live-worker `bf16` silent-prefix & restored-input gate across **all** edited layers
/// (`permanent_static ∪ banks ∪ native_slot_replacements ∪ inspect_layers`) and **all** target
/// banks, verifying worker `compute_dtype` (`--allow-fp16-dev` stamps `"diagnostic_fp16"`).
pub fn run_live_worker_bf16_silence_gate_with_options(
    worker: &mut StdioQwenWorkerClient,
    cartridge_path: &Path,
    inspect_layers: &[usize],
    prefix_token_batches: &[Vec<u32>],
    thresholds: &Bf16SilenceGateThresholds,
    allow_fp16_dev: bool,
) -> Result<Bf16SilenceGateReport> {
    run_live_worker_bf16_silence_gate_with_model_and_options(
        worker,
        cartridge_path,
        inspect_layers,
        prefix_token_batches,
        thresholds,
        allow_fp16_dev,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_live_worker_bf16_silence_gate_with_model_and_options(
    worker: &mut StdioQwenWorkerClient,
    cartridge_path: &Path,
    inspect_layers: &[usize],
    prefix_token_batches: &[Vec<u32>],
    thresholds: &Bf16SilenceGateThresholds,
    allow_fp16_dev: bool,
    model_hint: Option<&str>,
    model_family_hint: Option<&str>,
) -> Result<Bf16SilenceGateReport> {
    ensure!(
        prefix_token_batches.len() >= MIN_LIVE_BF16_SILENCE_PREFIXES,
        "run_live_worker_bf16_silence_gate requires >= {} background token prefixes, got {}",
        MIN_LIVE_BF16_SILENCE_PREFIXES,
        prefix_token_batches.len()
    );
    ensure!(
        prefix_token_batches.iter().all(|b| !b.is_empty()),
        "run_live_worker_bf16_silence_gate requires non-empty token prefix batches"
    );

    let parsed = parse_gate_manifest(cartridge_path)?;
    let cartridge_sha256 = parsed.sha256.clone();
    let swept_banks = parsed.swept_banks.clone();
    let mut layer_union: BTreeSet<usize> = parsed.layers.iter().copied().collect();
    layer_union.extend(inspect_layers.iter().copied());
    if layer_union.is_empty() {
        layer_union.insert(0);
    }
    let effective_layers: Vec<usize> = layer_union.into_iter().collect();

    let mut dtype_acc = ReplyDtypeAccumulator::new();

    let initial_pid = worker.worker_pid();
    let stock_reload = worker
        .reload_cartridge_in_place(Some(Path::new("none")), None)
        .context("failed unmounting worker to stock 'none' in place")?;
    ensure!(
        stock_reload.worker_pid == initial_pid,
        "worker PID changed during stock in-place reload: expected {initial_pid}, got {}",
        stock_reload.worker_pid
    );
    ensure!(
        !stock_reload.cartridge_mounted,
        "expected cartridge_mounted=false after reloading 'none'"
    );

    let sidecar_tmp = tempfile::tempdir().context("failed creating bf16 sidecar tempdir")?;
    let mut stock_replies = Vec::with_capacity(prefix_token_batches.len());
    let mut stock_sidecars = Vec::with_capacity(prefix_token_batches.len());

    for (idx, batch) in prefix_token_batches.iter().enumerate() {
        let sidecar_path = sidecar_tmp.path().join(format!("stock_p{idx:04}.safetensors"));
        let reply = WorkerTransport::inspect_bf16_forward(
            worker,
            InspectBf16ForwardRequest {
                token_ids: batch.clone(),
                inspect_layers: effective_layers.clone(),
                bank: CartridgeBank::Base,
                restore_layer_inputs: BTreeMap::new(),
                restore_sidecar_path: None,
                record_sidecar_out: Some(sidecar_path.clone()),
                return_layer_inputs_inline: false,
                top_k_logits: 16,
            },
        )
        .with_context(|| format!("stock inspect_bf16_forward failed on prefix {idx}"))?;
        dtype_acc.observe(&reply);
        ensure!(
            sidecar_path.is_file(),
            "stock inspect_bf16_forward did not emit required sidecar file {} on prefix {idx}",
            sidecar_path.display()
        );
        let _ = sidecar_bf16_max_abs_diff(&sidecar_path, &sidecar_path, "logits").ok_or_else(
            || {
                anyhow::anyhow!(
                    "stock bf16 `logits` sidecar {} is invalid, non-2D, or contains non-finite values on prefix {idx}",
                    sidecar_path.display()
                )
            },
        )?;
        for &layer in &effective_layers {
            let lk = LayerIndex::new(layer);
            let stock_l = reply.layers.get(&lk).ok_or_else(|| {
                anyhow::anyhow!(
                    "stock inspect_bf16_forward reply missing required edited/inspected layer {layer} on prefix {idx}"
                )
            })?;
            ensure!(
                stock_l.down_write_l2.is_finite() && stock_l.exact_zero_fraction.is_finite(),
                "non-finite stock layer inspection telemetry at layer {layer} on prefix {idx}"
            );
            let _ = verified_optional_mlp_input_row_l2_diff(
                &sidecar_path,
                &sidecar_path,
                &format!("mlp_input.{layer}"),
            )?;
        }
        stock_replies.push(reply);
        stock_sidecars.push(sidecar_path);
    }

    let new_layer_map = || -> BTreeMap<usize, Bf16SilenceLayerSummary> {
        effective_layers
            .iter()
            .copied()
            .map(|layer| {
                (
                    layer,
                    Bf16SilenceLayerSummary {
                        layer,
                        max_stock_down_write_l2: 0.0,
                        max_restored_direct_slot_down_write_l2: 0.0,
                        max_end_to_end_slot_down_write_l2: 0.0,
                        max_upstream_mediated_drift_l2: 0.0,
                        max_appended_slot_gate: None,
                        min_exact_zero_fraction: 1.0,
                    },
                )
            })
            .collect()
    };

    let mut global_layer_acc = new_layer_map();
    let mut max_direct_slot_down_write_l2 = 0.0_f64;
    let mut max_end_to_end_slot_down_write_l2 = 0.0_f64;
    let mut max_upstream_mediated_drift_l2 = 0.0_f64;
    let mut max_abs_logit_diff = 0.0_f64;
    let mut min_argmax_match_fraction = 1.0_f64;
    let mut min_sha_match_fraction = 1.0_f64;
    let mut all_banks_hold = true;
    let mut per_bank = Vec::with_capacity(swept_banks.len());

    if parsed.has_widened_mlp_slots {
        let active_reload = worker
            .reload_cartridge_in_place(Some(cartridge_path), Some(&cartridge_sha256))
            .with_context(|| {
                format!(
                    "failed mounting cartridge {} in place",
                    cartridge_path.display()
                )
            })?;
        ensure!(
            active_reload.worker_pid == initial_pid,
            "worker PID changed during cartridge in-place reload: expected {initial_pid}, got {}",
            active_reload.worker_pid
        );

        let n_f64 = prefix_token_batches.len() as f64;
        for (bank_ord, &bank) in swept_banks.iter().enumerate() {
            let mut bank_layer_acc = new_layer_map();
            let mut bank_direct_l2 = 0.0_f64;
            let mut bank_e2e_l2 = 0.0_f64;
            let mut bank_drift_l2 = 0.0_f64;
            let mut bank_logit_diff = 0.0_f64;
            let mut bank_argmax_matches = 0usize;
            let mut bank_sha_matches = 0usize;

            for (idx, batch) in prefix_token_batches.iter().enumerate() {
                let stock_reply = &stock_replies[idx];
                let stock_sidecar = &stock_sidecars[idx];
                let active_sidecar = sidecar_tmp
                    .path()
                    .join(format!("active_b{bank_ord:02}_p{idx:04}.safetensors"));

                let restored_reply = WorkerTransport::inspect_bf16_forward(
                    worker,
                    InspectBf16ForwardRequest {
                        token_ids: batch.clone(),
                        inspect_layers: effective_layers.clone(),
                        bank,
                        restore_layer_inputs: BTreeMap::new(),
                        restore_sidecar_path: Some(stock_sidecar.clone()),
                        record_sidecar_out: None,
                        return_layer_inputs_inline: false,
                        top_k_logits: 16,
                    },
                )
                .with_context(|| {
                    format!(
                        "restored-input inspect_bf16_forward failed on bank {} prefix {idx}",
                        bank.wire_key()
                    )
                })?;
                dtype_acc.observe(&restored_reply);

                let active_reply = WorkerTransport::inspect_bf16_forward(
                    worker,
                    InspectBf16ForwardRequest {
                        token_ids: batch.clone(),
                        inspect_layers: effective_layers.clone(),
                        bank,
                        restore_layer_inputs: BTreeMap::new(),
                        restore_sidecar_path: None,
                        record_sidecar_out: Some(active_sidecar.clone()),
                        return_layer_inputs_inline: false,
                        top_k_logits: 16,
                    },
                )
                .with_context(|| {
                    format!(
                        "active inspect_bf16_forward failed on bank {} prefix {idx}",
                        bank.wire_key()
                    )
                })?;
                dtype_acc.observe(&active_reply);

                ensure!(
                    stock_sidecar.is_file() && active_sidecar.is_file(),
                    "missing required bf16 sidecar file(s) on bank {} prefix {idx}: stock={} (is_file={}), active={} (is_file={})",
                    bank.wire_key(),
                    stock_sidecar.display(),
                    stock_sidecar.is_file(),
                    active_sidecar.display(),
                    active_sidecar.is_file()
                );

                if active_reply.argmax_token_id == stock_reply.argmax_token_id {
                    bank_argmax_matches += 1;
                }
                if !stock_reply.full_logits_sha256.is_empty()
                    && active_reply.full_logits_sha256 == stock_reply.full_logits_sha256
                {
                    bank_sha_matches += 1;
                }

                let prefix_logit_diff =
                    sidecar_bf16_max_abs_diff(stock_sidecar, &active_sidecar, "logits")
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "failed computing exact finite 2D `[seq, vocab]` bf16 `logits` max_abs_diff between sidecars {} and {} on bank {} prefix {idx}",
                                stock_sidecar.display(),
                                active_sidecar.display(),
                                bank.wire_key()
                            )
                        })?;
                bank_logit_diff = bank_logit_diff.max(prefix_logit_diff);

                for &layer in &effective_layers {
                    let lk = LayerIndex::new(layer);
                    let stock_l = stock_reply.layers.get(&lk).ok_or_else(|| {
                        anyhow::anyhow!(
                            "stock inspect_bf16_forward reply missing required layer {layer} on prefix {idx}"
                        )
                    })?;
                    let restored_l = restored_reply.layers.get(&lk).ok_or_else(|| {
                        anyhow::anyhow!(
                            "restored inspect_bf16_forward reply missing required layer {layer} on bank {} prefix {idx}",
                            bank.wire_key()
                        )
                    })?;
                    let active_l = active_reply.layers.get(&lk).ok_or_else(|| {
                        anyhow::anyhow!(
                            "active inspect_bf16_forward reply missing required layer {layer} on bank {} prefix {idx}",
                            bank.wire_key()
                        )
                    })?;
                    ensure!(
                        restored_l.down_write_l2.is_finite()
                            && active_l.down_write_l2.is_finite()
                            && active_l.exact_zero_fraction.is_finite()
                            && restored_l
                                .appended_slot_down_write_l2
                                .is_none_or(f64::is_finite)
                            && active_l
                                .appended_slot_down_write_l2
                                .is_none_or(f64::is_finite)
                            && active_l.appended_slot_gate_max.is_none_or(f64::is_finite),
                        "non-finite bf16 layer inspection scalar on bank {} layer {layer} prefix {idx}",
                        bank.wire_key()
                    );

                    let stock_write = stock_l.down_write_l2;
                    let direct_write = restored_l
                        .appended_slot_down_write_l2
                        .unwrap_or(0.0)
                        .max((restored_l.down_write_l2 - stock_write).abs());
                    let end_to_end_write = active_l
                        .appended_slot_down_write_l2
                        .unwrap_or(0.0)
                        .max((active_l.down_write_l2 - stock_write).abs());
                    let sidecar_drift_opt = verified_optional_mlp_input_row_l2_diff(
                        stock_sidecar,
                        &active_sidecar,
                        &format!("mlp_input.{layer}"),
                    )?;
                    let mediated_drift = sidecar_drift_opt
                        .unwrap_or_else(|| (end_to_end_write - direct_write).abs())
                        .max((end_to_end_write - direct_write).abs());

                    bank_direct_l2 = bank_direct_l2.max(direct_write);
                    bank_e2e_l2 = bank_e2e_l2.max(end_to_end_write);
                    bank_drift_l2 = bank_drift_l2.max(mediated_drift);

                    for acc_map in [&mut bank_layer_acc, &mut global_layer_acc] {
                        if let Some(acc) = acc_map.get_mut(&layer) {
                            acc.max_stock_down_write_l2 =
                                acc.max_stock_down_write_l2.max(stock_write);
                            acc.max_restored_direct_slot_down_write_l2 =
                                acc.max_restored_direct_slot_down_write_l2.max(direct_write);
                            acc.max_end_to_end_slot_down_write_l2 =
                                acc.max_end_to_end_slot_down_write_l2.max(end_to_end_write);
                            acc.max_upstream_mediated_drift_l2 =
                                acc.max_upstream_mediated_drift_l2.max(mediated_drift);
                            acc.min_exact_zero_fraction =
                                acc.min_exact_zero_fraction.min(active_l.exact_zero_fraction);
                            if let Some(g) = active_l.appended_slot_gate_max {
                                acc.max_appended_slot_gate =
                                    Some(acc.max_appended_slot_gate.map_or(g, |prev| prev.max(g)));
                            }
                        }
                    }
                }
            }

            let bank_argmax_frac = (bank_argmax_matches as f64) / n_f64;
            let bank_sha_frac = (bank_sha_matches as f64) / n_f64;
            let bank_holds = bank_direct_l2 <= thresholds.max_direct_slot_down_write_l2
                && bank_e2e_l2 <= thresholds.max_end_to_end_slot_down_write_l2
                && bank_logit_diff <= thresholds.max_abs_logit_diff
                && bank_argmax_frac >= thresholds.min_argmax_match_fraction;

            max_direct_slot_down_write_l2 = max_direct_slot_down_write_l2.max(bank_direct_l2);
            max_end_to_end_slot_down_write_l2 =
                max_end_to_end_slot_down_write_l2.max(bank_e2e_l2);
            max_upstream_mediated_drift_l2 = max_upstream_mediated_drift_l2.max(bank_drift_l2);
            max_abs_logit_diff = max_abs_logit_diff.max(bank_logit_diff);
            min_argmax_match_fraction = min_argmax_match_fraction.min(bank_argmax_frac);
            min_sha_match_fraction = min_sha_match_fraction.min(bank_sha_frac);
            all_banks_hold &= bank_holds;

            per_bank.push(Bf16SilenceBankSummary {
                bank,
                max_direct_slot_down_write_l2: bank_direct_l2,
                max_end_to_end_slot_down_write_l2: bank_e2e_l2,
                max_upstream_mediated_drift_l2: bank_drift_l2,
                max_abs_logit_diff: bank_logit_diff,
                argmax_match_fraction: bank_argmax_frac,
                exact_logits_sha256_match_fraction: bank_sha_frac,
                per_layer: bank_layer_acc.into_values().collect(),
                bank_holds,
            });
        }
    } else {
        for stock_reply in &stock_replies {
            for &layer in &effective_layers {
                if let Some(stock_l) = stock_reply.layers.get(&LayerIndex::new(layer)) {
                    if let Some(acc) = global_layer_acc.get_mut(&layer) {
                        acc.max_stock_down_write_l2 =
                            acc.max_stock_down_write_l2.max(stock_l.down_write_l2);
                    }
                }
            }
        }
    }

    if parsed.needs_static_physical_gate() {
        let stock_ckpt_dir =
            resolve_bf16_gate_checkpoint_dir(worker, model_hint, &parsed.manifest)?;
        let (phys_rep, phys_sha_frac) = run_static_export_physical_gate_for_manifest(
            &stock_ckpt_dir,
            cartridge_path,
            &parsed,
            model_family_hint,
            prefix_token_batches,
            &effective_layers,
            &stock_replies,
            &stock_sidecars,
            &mut dtype_acc,
        )?;

        let phys_direct_l2 = phys_rep
            .active_vs_zero_widen
            .restored_input_direct_delta_l2
            .max(phys_rep.zero_widen_vs_stock.restored_input_direct_delta_l2);
        let phys_drift_l2 = phys_rep
            .active_vs_zero_widen
            .upstream_drift_mediated_l2
            .max(phys_rep.zero_widen_vs_stock.upstream_drift_mediated_l2);
        let phys_e2e_l2 = phys_direct_l2.max(phys_drift_l2);
        let phys_logit_diff = phys_rep
            .active_vs_zero_widen
            .max_abs_logit_diff_vs_control
            .max(phys_rep.zero_widen_vs_stock.max_abs_logit_diff_vs_control);
        let phys_argmax_frac = phys_rep
            .active_vs_zero_widen
            .argmax_match_fraction
            .min(phys_rep.zero_widen_vs_stock.argmax_match_fraction);
        let phys_pos0_zero_frac = phys_rep
            .active_vs_zero_widen
            .pos0_exact_zero_fraction
            .min(phys_rep.zero_widen_vs_stock.pos0_exact_zero_fraction);

        let phys_thresholds_ok = phys_rep.gate_holds
            && phys_direct_l2 <= thresholds.max_direct_slot_down_write_l2
            && phys_e2e_l2 <= thresholds.max_end_to_end_slot_down_write_l2
            && phys_logit_diff <= thresholds.max_abs_logit_diff
            && phys_argmax_frac >= thresholds.min_argmax_match_fraction;

        max_direct_slot_down_write_l2 = max_direct_slot_down_write_l2.max(phys_direct_l2);
        max_end_to_end_slot_down_write_l2 = max_end_to_end_slot_down_write_l2.max(phys_e2e_l2);
        max_upstream_mediated_drift_l2 = max_upstream_mediated_drift_l2.max(phys_drift_l2);
        max_abs_logit_diff = max_abs_logit_diff.max(phys_logit_diff);
        min_argmax_match_fraction = min_argmax_match_fraction.min(phys_argmax_frac);
        min_sha_match_fraction = min_sha_match_fraction.min(phys_sha_frac);
        all_banks_hold &= phys_thresholds_ok;

        for acc in global_layer_acc.values_mut() {
            acc.max_restored_direct_slot_down_write_l2 =
                acc.max_restored_direct_slot_down_write_l2.max(phys_direct_l2);
            acc.max_end_to_end_slot_down_write_l2 =
                acc.max_end_to_end_slot_down_write_l2.max(phys_e2e_l2);
            acc.max_upstream_mediated_drift_l2 =
                acc.max_upstream_mediated_drift_l2.max(phys_drift_l2);
            acc.min_exact_zero_fraction = acc.min_exact_zero_fraction.min(phys_pos0_zero_frac);
        }

        if per_bank.is_empty() {
            for &bank in &swept_banks {
                per_bank.push(Bf16SilenceBankSummary {
                    bank,
                    max_direct_slot_down_write_l2: phys_direct_l2,
                    max_end_to_end_slot_down_write_l2: phys_e2e_l2,
                    max_upstream_mediated_drift_l2: phys_drift_l2,
                    max_abs_logit_diff: phys_logit_diff,
                    argmax_match_fraction: phys_argmax_frac,
                    exact_logits_sha256_match_fraction: phys_sha_frac,
                    per_layer: global_layer_acc.values().cloned().collect(),
                    bank_holds: phys_thresholds_ok,
                });
            }
        } else {
            for b in &mut per_bank {
                b.max_direct_slot_down_write_l2 = b.max_direct_slot_down_write_l2.max(phys_direct_l2);
                b.max_end_to_end_slot_down_write_l2 =
                    b.max_end_to_end_slot_down_write_l2.max(phys_e2e_l2);
                b.max_upstream_mediated_drift_l2 =
                    b.max_upstream_mediated_drift_l2.max(phys_drift_l2);
                b.max_abs_logit_diff = b.max_abs_logit_diff.max(phys_logit_diff);
                b.argmax_match_fraction = b.argmax_match_fraction.min(phys_argmax_frac);
                b.exact_logits_sha256_match_fraction =
                    b.exact_logits_sha256_match_fraction.min(phys_sha_frac);
                for acc in &mut b.per_layer {
                    acc.max_restored_direct_slot_down_write_l2 =
                        acc.max_restored_direct_slot_down_write_l2.max(phys_direct_l2);
                    acc.max_end_to_end_slot_down_write_l2 =
                        acc.max_end_to_end_slot_down_write_l2.max(phys_e2e_l2);
                    acc.max_upstream_mediated_drift_l2 =
                        acc.max_upstream_mediated_drift_l2.max(phys_drift_l2);
                    acc.min_exact_zero_fraction =
                        acc.min_exact_zero_fraction.min(phys_pos0_zero_frac);
                }
                b.bank_holds &= phys_thresholds_ok;
            }
        }
    }

    let (observed_dtype, observed_native_bf16) = dtype_acc.finish();
    let (dtype_ok, qualification_tier) = classify_dtype_qualification(
        observed_dtype.as_deref(),
        observed_native_bf16,
        allow_fp16_dev,
    );
    let compute_dtype = observed_dtype.unwrap_or_else(|| "missing".to_string());
    let active_bank = per_bank
        .iter()
        .find(|b| !b.bank_holds)
        .or_else(|| per_bank.first())
        .map_or(CartridgeBank::Base, |b| b.bank);
    let gate_holds = all_banks_hold && dtype_ok;

    Ok(Bf16SilenceGateReport {
        worker_pid: initial_pid,
        cartridge_sha256,
        active_bank,
        swept_banks,
        per_bank,
        compute_dtype,
        qualification_tier,
        prefixes_checked: prefix_token_batches.len(),
        inspect_layers: effective_layers,
        max_direct_slot_down_write_l2,
        max_end_to_end_slot_down_write_l2,
        max_upstream_mediated_drift_l2,
        max_abs_logit_diff,
        argmax_match_fraction: min_argmax_match_fraction,
        exact_logits_sha256_match_fraction: min_sha_match_fraction,
        per_layer: global_layer_acc.into_values().collect(),
        thresholds: thresholds.clone(),
        gate_holds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_compiler::export_safetensors::{
        export_cartridge_to_safetensors_dir_with_receipt, export_zero_widen_checkpoint,
        ExportSafetensorsOptions,
    };
    use portia_compiler::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
    use portia_core::LayerIndex;
    use safetensors::tensor::{Dtype, TensorView};
    use std::collections::BTreeMap;
    use std::num::NonZeroUsize;

    fn bf16_bytes(vals: &[f64]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&bf16::from_f64(v).to_le_bytes());
        }
        out
    }

    fn write_tiny_qwen3_checkpoint(dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        let d = 8usize;
        let m = 16usize;
        let vocab = 32usize;
        let n_q = 2usize;
        let n_kv = 1usize;
        let hd = 4usize;

        let cfg = serde_json::json!({
            "model_type": "qwen3",
            "hidden_size": d,
            "intermediate_size": m,
            "num_hidden_layers": 2,
            "vocab_size": vocab,
            "num_attention_heads": n_q,
            "num_key_value_heads": n_kv,
            "head_dim": hd,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true
        });
        fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();

        let mut raw_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let embed: Vec<f64> = (0..vocab * d)
            .map(|i| (((i * 13 + 5) % 29) as f64 - 14.0) * 0.05)
            .collect();
        raw_tensors.push(("model.embed_tokens.weight".into(), vec![vocab, d], bf16_bytes(&embed)));
        raw_tensors.push(("model.norm.weight".into(), vec![d], bf16_bytes(&vec![1.0; d])));

        for l in 0..2 {
            let pfx = format!("model.layers.{l}");
            raw_tensors.push((
                format!("{pfx}.input_layernorm.weight"),
                vec![d],
                bf16_bytes(&vec![1.0; d]),
            ));
            raw_tensors.push((
                format!("{pfx}.post_attention_layernorm.weight"),
                vec![d],
                bf16_bytes(&vec![1.0; d]),
            ));
            raw_tensors.push((
                format!("{pfx}.self_attn.q_norm.weight"),
                vec![hd],
                bf16_bytes(&vec![1.0; hd]),
            ));
            raw_tensors.push((
                format!("{pfx}.self_attn.k_norm.weight"),
                vec![hd],
                bf16_bytes(&vec![1.0; hd]),
            ));
            let mk_mat = |rows: usize, cols: usize, salt: usize| -> Vec<u8> {
                let vals: Vec<f64> = (0..rows * cols)
                    .map(|i| (((i * 7 + salt + l * 3) % 19) as f64 - 9.0) * 0.03)
                    .collect();
                bf16_bytes(&vals)
            };
            raw_tensors.push((
                format!("{pfx}.self_attn.q_proj.weight"),
                vec![n_q * hd, d],
                mk_mat(n_q * hd, d, 1),
            ));
            raw_tensors.push((
                format!("{pfx}.self_attn.k_proj.weight"),
                vec![n_kv * hd, d],
                mk_mat(n_kv * hd, d, 2),
            ));
            raw_tensors.push((
                format!("{pfx}.self_attn.v_proj.weight"),
                vec![n_kv * hd, d],
                mk_mat(n_kv * hd, d, 3),
            ));
            raw_tensors.push((
                format!("{pfx}.self_attn.o_proj.weight"),
                vec![d, n_q * hd],
                mk_mat(d, n_q * hd, 4),
            ));
            raw_tensors.push((
                format!("{pfx}.mlp.gate_proj.weight"),
                vec![m, d],
                mk_mat(m, d, 5),
            ));
            raw_tensors.push((
                format!("{pfx}.mlp.up_proj.weight"),
                vec![m, d],
                mk_mat(m, d, 6),
            ));
            raw_tensors.push((
                format!("{pfx}.mlp.down_proj.weight"),
                vec![d, m],
                mk_mat(d, m, 7),
            ));
        }

        let views: Vec<(&str, TensorView<'_>)> = raw_tensors
            .iter()
            .map(|(name, shape, bytes)| {
                (
                    name.as_str(),
                    TensorView::new(Dtype::BF16, shape.clone(), bytes).unwrap(),
                )
            })
            .collect();
        safetensors::tensor::serialize_to_file(views, None, &dir.join("model.safetensors"))
            .unwrap();
    }

    #[test]
    fn bf16_physical_gate_passes_silent_antipodal_diode_and_flags_leaky_edit() {
        let tmp = tempfile::tempdir().unwrap();
        let stock = tmp.path().join("stock");
        write_tiny_qwen3_checkpoint(&stock);

        let zw = tmp.path().join("zero_widen");
        export_zero_widen_checkpoint(&stock, &zw, NonZeroUsize::new(2).unwrap(), true).unwrap();

        // Silent antipodal slot pair (+w_down and -w_down with identical gate/up -> exact 0 residual write):
        let silent_cart = WireCartridgeManifestJson {
            model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
            base_intermediate_size: 16,
            widened_slots: 2,
            permanent_static: BTreeMap::from([(
                LayerIndex::new(0),
                vec![WireSlotEntryJson {
                    slot_lo: 16,
                    slot_hi: 18,
                    w_gate: vec![vec![0.25; 8], vec![0.25; 8]],
                    w_up: vec![vec![0.5; 8], vec![0.5; 8]],
                    w_down: vec![[0.25, -0.25].to_vec(); 8],
                    ..Default::default()
                }],
            )]),
            ..Default::default()
        };
        let silent_json = tmp.path().join("silent.json");
        fs::write(&silent_json, silent_cart.to_json_compact().unwrap()).unwrap();
        let active_ok_dir = tmp.path().join("active_silent");
        export_cartridge_to_safetensors_dir_with_receipt(
            &stock,
            &silent_json,
            &active_ok_dir,
            &[],
            true,
            &ExportSafetensorsOptions {
                launch_options: portia_compiler::model_identity::WorkerLaunchOptions {
                    allow_cartridge_model_mismatch: true,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();

        let report_ok = run_bf16_physical_gate(&stock, &zw, &active_ok_dir, None).unwrap();
        assert_eq!(report_ok.prefixes_checked, NUM_SILENT_PREFIXES);
        assert_eq!(report_ok.zero_widen_vs_stock.max_abs_logit_diff_vs_control, 0.0);
        assert_eq!(report_ok.zero_widen_vs_stock.pos0_exact_zero_fraction, 1.0);
        assert!(report_ok.gate_holds);

        // Leaky edit that blasts +4.0 across Layer-0 MLP on every prefix must trip gate_holds = false:
        let leaky_cart = WireCartridgeManifestJson {
            model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
            base_intermediate_size: 16,
            widened_slots: 2,
            permanent_static: BTreeMap::from([(
                LayerIndex::new(0),
                vec![WireSlotEntryJson {
                    slot_lo: 16,
                    slot_hi: 18,
                    w_gate: vec![vec![2.0; 8], vec![2.0; 8]],
                    w_up: vec![vec![2.0; 8], vec![2.0; 8]],
                    w_down: vec![vec![2.0, 2.0]; 8],
                    ..Default::default()
                }],
            )]),
            ..Default::default()
        };
        let leaky_json = tmp.path().join("leaky.json");
        fs::write(&leaky_json, leaky_cart.to_json_compact().unwrap()).unwrap();
        let active_bad_dir = tmp.path().join("active_leaky");
        export_cartridge_to_safetensors_dir_with_receipt(
            &stock,
            &leaky_json,
            &active_bad_dir,
            &[],
            true,
            &ExportSafetensorsOptions {
                launch_options: portia_compiler::model_identity::WorkerLaunchOptions {
                    allow_cartridge_model_mismatch: true,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();

        let report_bad = run_bf16_physical_gate(&stock, &zw, &active_bad_dir, None).unwrap();
        assert!(!report_bad.gate_holds);
        assert!(report_bad.active_vs_zero_widen.restored_input_direct_delta_l2 > 0.1);
        assert!(report_bad.active_vs_zero_widen.upstream_drift_mediated_l2 > 0.0);
    }

    #[test]
    fn live_worker_bf16_silence_gate_isolates_direct_leakage_on_single_pid() {
        let tmp = tempfile::tempdir().unwrap();
        let mock_py = tmp.path().join("mock_worker.py");
        fs::write(
            &mock_py,
            r#"import json, os, pathlib, struct, sys
mounted = None
for line in sys.stdin:
    req = json.loads(line)
    op = req.get("op")
    if op == "reload_cartridge":
        cp = req.get("cartridge_path")
        mounted = cp
        is_mounted = bool(cp)
        resp = {
            "status": "reloaded_cartridge",
            "worker_pid": os.getpid(),
            "cartridge_mounted": is_mounted,
            "mounted_banks_sha256": req.get("expected_sha256") if is_mounted else None,
            "available_banks": [],
            "has_permanent_static": is_mounted,
        }
    elif op == "inspect_bf16_forward":
        leaky = mounted and "leaky" in str(mounted)
        rec = req.get("record_sidecar_out")
        res = req.get("restore_sidecar_path")
        if rec:
            seq_len = max(1, len(req.get("token_ids", [1])))
            val_bf16 = struct.pack("<f", 8.0 if leaky else 5.0)[2:4] * seq_len
            hdr = json.dumps({"logits": {"dtype": "BF16", "shape": [seq_len, 1], "data_offsets": [0, len(val_bf16)]}}).encode("utf-8")
            hdr += b" " * ((8 - len(hdr) % 8) % 8)
            pathlib.Path(rec).write_bytes(struct.pack("<Q", len(hdr)) + hdr + val_bf16)
        if res:
            assert pathlib.Path(res).is_file(), f"missing sidecar {res}"
        layers = {}
        for lid in req.get("inspect_layers", [0]):
            layers[str(lid)] = {
                "gate_max": 1.5 if leaky else -8.5,
                "gate_min": -9.0,
                "up_l2": 1.0,
                "down_write_l2": 2.5 if leaky else 1.0,
                "exact_zero_fraction": 0.0 if leaky else 1.0,
                "appended_slot_gate_max": 1.5 if leaky else -8.5,
                "appended_slot_down_write_l2": 0.75 if leaky else 0.0,
            }
        resp = {
            "status": "inspected_bf16_forward",
            "compute_dtype": "bfloat16",
            "native_bf16_supported": True,
            "layers": layers,
            "next_token_top_logits": [{"token_id": 42, "logit": 5.0 if not leaky else 8.0}],
            "full_logits_sha256": "f" * 64 if not leaky else "e" * 64,
            "full_logits_linf": 5.0 if not leaky else 8.0,
            "argmax_token_id": 42 if not leaky else 99,
        }
    else:
        resp = {"status": "error", "message": f"unexpected {op}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
        )
        .unwrap();

        let silent_cart = WireCartridgeManifestJson {
            model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
            base_intermediate_size: 16,
            widened_slots: 2,
            permanent_static: BTreeMap::from([(
                LayerIndex::new(3),
                vec![WireSlotEntryJson {
                    slot_lo: 16,
                    slot_hi: 18,
                    w_gate: vec![vec![0.0; 8], vec![0.0; 8]],
                    w_up: vec![vec![0.0; 8], vec![0.0; 8]],
                    w_down: vec![vec![0.0, 0.0]; 8],
                    ..Default::default()
                }],
            )]),
            ..Default::default()
        };
        let silent_path = tmp.path().join("silent_cart.json");
        fs::write(&silent_path, silent_cart.to_json_compact().unwrap()).unwrap();
        let leaky_path = tmp.path().join("leaky_cart.json");
        fs::write(&leaky_path, silent_cart.to_json_compact().unwrap()).unwrap();

        let mut worker = StdioQwenWorkerClient::spawn_shell(&format!(
            "exec python3 -u {:?}",
            mock_py.display()
        ))
        .unwrap();
        let pid0 = worker.worker_pid();
        let thresholds = Bf16SilenceGateThresholds::default();

        // Fewer than 16 background prefixes must fail closed:
        let too_few = vec![vec![10u32, 11, 12]; 8];
        assert!(
            run_live_worker_bf16_silence_gate(&mut worker, &silent_path, &[], &too_few, &thresholds)
                .is_err()
        );

        let prefixes = default_live_bf16_background_prefixes(16, 151_936);
        assert_eq!(prefixes.len(), 16);

        let ok_rep = run_live_worker_bf16_silence_gate(
            &mut worker,
            &silent_path,
            &[],
            &prefixes,
            &thresholds,
        )
        .unwrap();
        assert_eq!(ok_rep.worker_pid, pid0);
        assert_eq!(ok_rep.inspect_layers, vec![3]);
        assert!(ok_rep.gate_holds);
        assert_eq!(ok_rep.max_direct_slot_down_write_l2, 0.0);

        let bad_rep = run_live_worker_bf16_silence_gate(
            &mut worker,
            &leaky_path,
            &[],
            &prefixes,
            &thresholds,
        )
        .unwrap();
        assert_eq!(bad_rep.worker_pid, pid0);
        assert!(!bad_rep.gate_holds);
        assert!(bad_rep.max_direct_slot_down_write_l2 > thresholds.max_direct_slot_down_write_l2);
    }
}
