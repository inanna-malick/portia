//! Pure-Rust `bf16` layer forward simulation (`FullGqa`, `GatedDeltaNet`, `SwiGLU`) and
//! orthonormal protected-subspace Frobenius norm helpers.

use anyhow::Result;
use half::bf16;
use portia_compiler::discovery::DownstreamSwigluBlock;
use portia_compiler::numerics::StateMatrix;
use portia_compiler::{
    apply_partial_rope_in_place, load_downstream_swiglu_block_with_convention,
    load_qwen_attention_layer, LayerAttentionKind, QueryLayout, Qwen35CheckpointConfig,
    Qwen35GatedDeltaNetLayer, QwenAttentionLayerWeights, ResolvedCheckpointLayout,
};
use std::path::Path;

#[inline]
pub(super) fn round_bf16(v: f64) -> f64 {
    bf16::from_f64(v).to_f64()
}

pub(super) fn round_vec_bf16(xs: &[f64]) -> Vec<f64> {
    xs.iter().copied().map(round_bf16).collect()
}

#[inline]
pub(super) fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
pub(super) fn l2_norm(xs: &[f64]) -> f64 {
    dot_f64(xs, xs).sqrt()
}

#[inline]
fn silu_bf16(x: f64) -> f64 {
    let xb = round_bf16(x);
    round_bf16(xb / (1.0 + (-xb).exp()))
}

pub(super) fn rms_norm_bf16_vec(x: &[f64], eff_scale: &[f64], eps: f64) -> Vec<f64> {
    let d = x.len().max(1) as f64;
    let mean_sq = x.iter().map(|&v| v * v).sum::<f64>() / d;
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    x.iter()
        .zip(eff_scale.iter())
        .map(|(&xi, &si)| round_bf16(xi * inv_rms * si))
        .collect()
}

pub(super) fn orthonormal_basis_from_vectors(vecs: &[Vec<f64>], cols: usize) -> Vec<Vec<f64>> {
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
pub(super) fn proj_frob_state_matrix_delta(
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
pub(super) fn proj_frob_w_down_cols_delta(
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

pub(super) enum LoadedAttnSubblock {
    FullGqa {
        attn: QwenAttentionLayerWeights,
        rope_theta: f64,
    },
    LinearDeltaNet(Qwen35GatedDeltaNetLayer),
}

pub(super) struct LayerForwardTrace {
    pub out_seq: Vec<Vec<f64>>,
    pub pos0_attn_norm_in: Vec<f64>,
    pub pos0_o_proj_in: Vec<f64>,
    pub pos0_mlp_act_in: Vec<f64>,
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

pub(super) fn forward_layer_seq(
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

pub(super) fn load_layer_subblock(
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
