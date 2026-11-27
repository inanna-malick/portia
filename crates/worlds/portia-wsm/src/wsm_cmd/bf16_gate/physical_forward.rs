//! Pure-Rust `bf16` layer forward simulation (`FullGqa`, `GatedDeltaNet`, `SwiGLU`) and
//! orthonormal protected-subspace Frobenius norm helpers.

use anyhow::{ensure, Result};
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

pub(super) fn round_vec_bf16_checked(xs: &[f64], ctx: &str) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(xs.len());
    for (idx, &v) in xs.iter().enumerate() {
        ensure!(v.is_finite(), "non-finite f64 input ({v}) at {ctx}[{idx}]");
        let rb = round_bf16(v);
        ensure!(
            rb.is_finite(),
            "non-finite bf16 rounded value ({rb} from {v}) at {ctx}[{idx}]"
        );
        out.push(rb);
    }
    Ok(out)
}

#[inline]
pub(super) fn ensure_finite_slice(xs: &[f64], ctx: &str) -> Result<()> {
    for (idx, &v) in xs.iter().enumerate() {
        ensure!(v.is_finite(), "non-finite value ({v}) at {ctx}[{idx}]");
    }
    Ok(())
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
fn silu_bf16_checked(x: f64, slot: usize) -> Result<f64> {
    ensure!(
        x.is_finite(),
        "non-finite pre-SiLU gate dot product ({x}) at SwiGLU slot {slot}"
    );
    let xb = round_bf16(x);
    ensure!(
        xb.is_finite(),
        "non-finite bf16 pre-SiLU gate ({xb} from f64 {x}) at SwiGLU slot {slot}"
    );
    let out = round_bf16(xb / (1.0 + (-xb).exp()));
    ensure!(
        out.is_finite(),
        "non-finite bf16 SiLU activation ({out}) at SwiGLU slot {slot}"
    );
    Ok(out)
}

pub(super) fn rms_norm_bf16_vec(x: &[f64], eff_scale: &[f64], eps: f64) -> Result<Vec<f64>> {
    ensure!(
        eps.is_finite() && eps >= 0.0,
        "invalid non-finite or negative rms_norm eps ({eps})"
    );
    ensure!(
        x.len() == eff_scale.len() && !x.is_empty(),
        "rms_norm_bf16_vec dimension mismatch: input len {} vs scale len {}",
        x.len(),
        eff_scale.len()
    );
    ensure_finite_slice(x, "rms_norm_bf16_vec(input)")?;
    ensure_finite_slice(eff_scale, "rms_norm_bf16_vec(scale)")?;
    let d = x.len() as f64;
    let mean_sq = x.iter().map(|&v| v * v).sum::<f64>() / d;
    ensure!(
        mean_sq.is_finite(),
        "non-finite rms_norm mean_sq ({mean_sq})"
    );
    let denom = (mean_sq + eps).sqrt();
    ensure!(
        denom.is_finite() && denom > 0.0,
        "invalid rms_norm denominator ({denom})"
    );
    let inv_rms = 1.0 / denom;
    ensure!(
        inv_rms.is_finite(),
        "non-finite rms_norm inv_rms ({inv_rms})"
    );
    let mut out = Vec::with_capacity(x.len());
    for (idx, (&xi, &si)) in x.iter().zip(eff_scale.iter()).enumerate() {
        let prod = xi * inv_rms * si;
        ensure!(
            prod.is_finite(),
            "non-finite rms_norm pre-bf16 value ({prod}) at index {idx}"
        );
        let rb = round_bf16(prod);
        ensure!(
            rb.is_finite(),
            "non-finite rms_norm bf16 output ({rb} from {prod}) at index {idx}"
        );
        out.push(rb);
    }
    Ok(out)
}

pub(super) fn orthonormal_basis_from_vectors(
    vecs: &[Vec<f64>],
    cols: usize,
) -> Result<Vec<Vec<f64>>> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for (v_idx, v) in vecs.iter().enumerate() {
        ensure_finite_slice(v, "orthonormal_basis_from_vectors(vec)")?;
        if v.len() != cols {
            continue;
        }
        let mut r = v.clone();
        for _pass in 0..2 {
            for q in &basis {
                let proj = dot_f64(&r, q);
                ensure!(
                    proj.is_finite(),
                    "non-finite Gram-Schmidt projection ({proj}) at vector {v_idx}"
                );
                for (ri, &qi) in r.iter_mut().zip(q.iter()) {
                    *ri -= proj * qi;
                }
            }
        }
        let norm = l2_norm(&r);
        ensure!(
            norm.is_finite(),
            "non-finite Gram-Schmidt residual norm ({norm}) at vector {v_idx}"
        );
        if norm > 1e-8 {
            for ri in &mut r {
                *ri /= norm;
                ensure!(
                    ri.is_finite(),
                    "non-finite orthonormal basis coordinate at vector {v_idx}"
                );
            }
            basis.push(r);
        }
    }
    Ok(basis)
}

/// Compute `||(W_arm - W_ctrl) * Q_prot^T||_F` across overlapping `[min_rows, min_cols]` and any
/// widened rows/cols when `q_basis` has orthonormal rows of length `arm_cols` (or `min_cols`).
pub(super) fn proj_frob_state_matrix_delta(
    w_ctrl: &StateMatrix,
    w_arm: &StateMatrix,
    q_basis: &[Vec<f64>],
) -> Result<f64> {
    if q_basis.is_empty() {
        return Ok(0.0);
    }
    let q_cols = q_basis[0].len();
    let max_rows = w_ctrl.nrows().max(w_arm.nrows());
    let mut sum_sq = 0.0_f64;
    for r in 0..max_rows {
        let mut diff_row = vec![0.0_f64; q_cols];
        if r < w_arm.nrows() {
            let arm_r = w_arm.row(r);
            ensure_finite_slice(arm_r, "proj_frob_state_matrix_delta(arm_row)")?;
            for c in 0..q_cols.min(arm_r.len()) {
                diff_row[c] += arm_r[c];
            }
        }
        if r < w_ctrl.nrows() {
            let ctrl_r = w_ctrl.row(r);
            ensure_finite_slice(ctrl_r, "proj_frob_state_matrix_delta(ctrl_row)")?;
            for c in 0..q_cols.min(ctrl_r.len()) {
                diff_row[c] -= ctrl_r[c];
            }
        }
        for q in q_basis {
            let d = dot_f64(&diff_row, q);
            ensure!(
                d.is_finite(),
                "non-finite protected projection dot product ({d}) at row {r}"
            );
            sum_sq += d * d;
        }
    }
    let frob = sum_sq.sqrt();
    ensure!(
        frob.is_finite(),
        "non-finite protected projection Frobenius norm ({frob})"
    );
    Ok(frob)
}

/// Transpose `w_down_cols` (`[m, d]` where row `m` is column `m` of `W_down`) on the fly to
/// evaluate `||(W_down_arm - W_down_ctrl) * Q_act^T||_F` for `Q_act` of width `m_max`.
pub(super) fn proj_frob_w_down_cols_delta(
    down_ctrl: &StateMatrix,
    down_arm: &StateMatrix,
    d_model: usize,
    q_act_basis: &[Vec<f64>],
) -> Result<f64> {
    if q_act_basis.is_empty() {
        return Ok(0.0);
    }
    let m_q = q_act_basis[0].len();
    let mut sum_sq = 0.0_f64;
    for r_d in 0..d_model {
        let mut diff_row = vec![0.0_f64; m_q];
        for (m, dst) in diff_row.iter_mut().enumerate().take(m_q.min(down_arm.nrows())) {
            let v = down_arm.row(m)[r_d];
            ensure!(
                v.is_finite(),
                "non-finite arm w_down_cols entry ({v}) at slot {m}, row {r_d}"
            );
            *dst += v;
        }
        for (m, dst) in diff_row.iter_mut().enumerate().take(m_q.min(down_ctrl.nrows())) {
            let v = down_ctrl.row(m)[r_d];
            ensure!(
                v.is_finite(),
                "non-finite control w_down_cols entry ({v}) at slot {m}, row {r_d}"
            );
            *dst -= v;
        }
        for q in q_act_basis {
            let d = dot_f64(&diff_row, q);
            ensure!(
                d.is_finite(),
                "non-finite w_down protected projection dot product ({d}) at row {r_d}"
            );
            sum_sq += d * d;
        }
    }
    let frob = sum_sq.sqrt();
    ensure!(
        frob.is_finite(),
        "non-finite w_down protected projection Frobenius norm ({frob})"
    );
    Ok(frob)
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

type GqaSeqForwardOut = (Vec<Vec<f64>>, Vec<f64>, Vec<f64>);

fn forward_gqa_seq(
    attn: &QwenAttentionLayerWeights,
    rope_theta: f64,
    in_seq: &[Vec<f64>],
) -> Result<GqaSeqForwardOut> {
    let seq_len = in_seq.len();
    ensure!(seq_len > 0, "forward_gqa_seq requires non-empty input sequence");
    let d = attn.hidden_dim;
    let hd = attn.head_dim;
    let n_q = attn.num_q_heads;
    let n_kv = attn.num_kv_heads;
    let grp = attn.kv_group_size();
    let eps = attn.rms_norm_eps;
    ensure!(
        hd > 0 && rope_theta.is_finite() && rope_theta > 0.0,
        "invalid GQA head_dim ({hd}) or rope_theta ({rope_theta})"
    );
    let inv_sqrt_hd = 1.0 / (hd as f64).sqrt();

    let mut normed_seq = Vec::with_capacity(seq_len);
    for h in in_seq {
        normed_seq.push(rms_norm_bf16_vec(h, &attn.input_norm_scale, eps)?);
    }

    let mut k_seq = vec![vec![vec![0.0_f64; hd]; n_kv]; seq_len];
    let mut v_seq = vec![vec![vec![0.0_f64; hd]; n_kv]; seq_len];
    for pos in 0..seq_len {
        let k_in = &normed_seq[pos];
        for g in 0..n_kv {
            let r0 = g * hd;
            let mut k_raw = Vec::with_capacity(hd);
            for i in 0..hd {
                let row = attn.w_k_proj.row(r0 + i);
                ensure_finite_slice(row, "w_k_proj")?;
                k_raw.push(dot_f64(row, k_in));
            }
            let mut k_vec = round_vec_bf16_checked(&k_raw, "gqa k_proj")?;
            if let Some(ref kn) = attn.k_norm_scale {
                k_vec = rms_norm_bf16_vec(&k_vec, kn, eps)?;
            }
            apply_partial_rope_in_place(&mut k_vec, attn.rotary_dim, pos, rope_theta);
            k_seq[pos][g] = round_vec_bf16_checked(&k_vec, "gqa k_rope")?;

            let mut v_raw = Vec::with_capacity(hd);
            for i in 0..hd {
                let row = attn.w_v_proj.row(r0 + i);
                ensure_finite_slice(row, "w_v_proj")?;
                v_raw.push(dot_f64(row, k_in));
            }
            v_seq[pos][g] = round_vec_bf16_checked(&v_raw, "gqa v_proj")?;
        }
    }

    let mut deltas = Vec::with_capacity(seq_len);
    let mut pos0_concat = vec![0.0_f64; n_q * hd];

    for (q_pos, q_in) in normed_seq.iter().enumerate() {
        let mut concat_heads = vec![0.0_f64; n_q * hd];
        for h in 0..n_q {
            let g = h / grp;
            let q_r0 = attn.query_layout.head_query_row_offset(h, hd);
            let mut q_raw = Vec::with_capacity(hd);
            for i in 0..hd {
                let row = attn.w_q_proj.row(q_r0 + i);
                ensure_finite_slice(row, "w_q_proj")?;
                q_raw.push(dot_f64(row, q_in));
            }
            let mut q_vec = round_vec_bf16_checked(&q_raw, "gqa q_proj")?;
            if let Some(ref qn) = attn.q_norm_scale {
                q_vec = rms_norm_bf16_vec(&q_vec, qn, eps)?;
            }
            apply_partial_rope_in_place(&mut q_vec, attn.rotary_dim, q_pos, rope_theta);
            q_vec = round_vec_bf16_checked(&q_vec, "gqa q_rope")?;

            let mut scores = Vec::with_capacity(q_pos + 1);
            let mut max_s = f64::NEG_INFINITY;
            for (j, k_pos) in k_seq.iter().enumerate().take(q_pos + 1) {
                let s = dot_f64(&q_vec, &k_pos[g]) * inv_sqrt_hd;
                ensure!(
                    s.is_finite(),
                    "non-finite attention score ({s}) at head {h}, q_pos {q_pos}, k_pos {j}"
                );
                if s > max_s {
                    max_s = s;
                }
                scores.push(s);
            }
            ensure!(
                max_s.is_finite(),
                "non-finite max attention score ({max_s}) at head {h}, q_pos {q_pos}"
            );
            let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            ensure_finite_slice(&exps, "gqa softmax exp")?;
            let denom = exps.iter().sum::<f64>();
            ensure!(
                denom.is_finite() && denom > 0.0,
                "invalid non-finite or zero attention softmax denominator ({denom})"
            );

            let mut head_val = vec![0.0_f64; hd];
            for (j, &e) in exps.iter().enumerate() {
                let p = e / denom;
                for i in 0..hd {
                    head_val[i] += p * v_seq[j][g][i];
                }
            }
            head_val = round_vec_bf16_checked(&head_val, "gqa head_val")?;

            match attn.query_layout {
                QueryLayout::Plain => {
                    concat_heads[h * hd..(h + 1) * hd].copy_from_slice(&head_val);
                }
                QueryLayout::InterleavedOutputGate => {
                    let gate_r0 = q_r0 + hd;
                    for i in 0..hd {
                        let gate_row = attn.w_q_proj.row(gate_r0 + i);
                        ensure_finite_slice(gate_row, "w_q_proj_gate")?;
                        let z_gate = dot_f64(gate_row, q_in);
                        ensure!(
                            z_gate.is_finite(),
                            "non-finite GQA output gate logit ({z_gate}) at head {h}, dim {i}"
                        );
                        let sig = round_bf16(1.0 / (1.0 + (-z_gate).exp()));
                        ensure!(
                            sig.is_finite(),
                            "non-finite GQA output gate sigmoid ({sig}) at head {h}, dim {i}"
                        );
                        let gated = round_bf16(sig * head_val[i]);
                        ensure!(
                            gated.is_finite(),
                            "non-finite GQA gated head value ({gated}) at head {h}, dim {i}"
                        );
                        concat_heads[h * hd + i] = gated;
                    }
                }
            }
        }
        if q_pos == 0 {
            pos0_concat.clone_from(&concat_heads);
        }
        let mut o_raw = Vec::with_capacity(d);
        for r in 0..d {
            let row = attn.w_o_proj.row(r);
            ensure_finite_slice(row, "w_o_proj")?;
            o_raw.push(dot_f64(row, &concat_heads));
        }
        deltas.push(round_vec_bf16_checked(&o_raw, "gqa o_proj")?);
    }

    Ok((deltas, normed_seq[0].clone(), pos0_concat))
}

fn forward_swiglu_mlp(
    mlp: &DownstreamSwigluBlock,
    eps: f64,
    h_post_attn: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    ensure_finite_slice(h_post_attn, "forward_swiglu_mlp(h_post_attn)")?;
    let x_norm = rms_norm_bf16_vec(h_post_attn, &mlp.post_attn_norm_scale, eps)?;
    let m = mlp.intermediate_size;
    let d = mlp.hidden_dim;
    let mut act = vec![0.0_f64; m];
    let mut out = vec![0.0_f64; d];
    for (slot, act_slot) in act.iter_mut().enumerate() {
        let g_row = mlp.w_gate.row(slot);
        let u_row = mlp.w_up.row(slot);
        let col = mlp.w_down_cols.row(slot);
        ensure_finite_slice(g_row, "swiglu w_gate")?;
        ensure_finite_slice(u_row, "swiglu w_up")?;
        ensure_finite_slice(col, "swiglu w_down_cols")?;

        let g = silu_bf16_checked(dot_f64(g_row, &x_norm), slot)?;
        let u_raw = dot_f64(u_row, &x_norm);
        ensure!(
            u_raw.is_finite(),
            "non-finite SwiGLU up dot product ({u_raw}) at slot {slot}"
        );
        let u = round_bf16(u_raw);
        ensure!(
            u.is_finite(),
            "non-finite bf16 SwiGLU up projection ({u} from {u_raw}) at slot {slot}"
        );
        let a_raw = g * u;
        ensure!(
            a_raw.is_finite(),
            "non-finite SwiGLU intermediate product ({a_raw} = {g} * {u}) at slot {slot}"
        );
        let a = round_bf16(a_raw);
        ensure!(
            a.is_finite(),
            "non-finite bf16 SwiGLU intermediate activation ({a} from {a_raw}) at slot {slot}"
        );
        *act_slot = a;
        if a != 0.0 {
            for (r_idx, (out_r, &col_r)) in out.iter_mut().zip(col.iter()).enumerate() {
                let contrib = a * col_r;
                ensure!(
                    contrib.is_finite(),
                    "non-finite SwiGLU down contribution ({contrib}) at slot {slot}, row {r_idx}"
                );
                *out_r += contrib;
                ensure!(
                    out_r.is_finite(),
                    "non-finite SwiGLU down accumulator ({out_r}) at slot {slot}, row {r_idx}"
                );
            }
        }
    }
    let out_bf16 = round_vec_bf16_checked(&out, "swiglu down_out")?;
    Ok((out_bf16, act))
}

pub(super) fn forward_layer_seq(
    attn: &LoadedAttnSubblock,
    mlp: &DownstreamSwigluBlock,
    eps: f64,
    in_seq: &[Vec<f64>],
) -> Result<LayerForwardTrace> {
    ensure!(!in_seq.is_empty(), "forward_layer_seq requires non-empty in_seq");
    for h in in_seq {
        ensure_finite_slice(h, "forward_layer_seq(in_seq)")?;
    }
    let (attn_deltas, pos0_attn_norm_in, pos0_o_proj_in) = match attn {
        LoadedAttnSubblock::FullGqa { attn, rope_theta } => {
            forward_gqa_seq(attn, *rope_theta, in_seq)?
        }
        LoadedAttnSubblock::LinearDeltaNet(dn) => {
            let mut state = dn.zero_state();
            let mut deltas = Vec::with_capacity(in_seq.len());
            for h in in_seq {
                let d_vec = dn.step_token(&mut state, h)?;
                deltas.push(round_vec_bf16_checked(&d_vec, "deltanet step_token")?);
            }
            let norm0 =
                rms_norm_bf16_vec(&in_seq[0], dn.gate_layer_view().input_norm_scale(), eps)?;
            (deltas, norm0, Vec::new())
        }
    };

    let mut out_seq = Vec::with_capacity(in_seq.len());
    let mut pos0_mlp_act_in = Vec::new();
    for (pos, (h_in, d_attn)) in in_seq.iter().zip(attn_deltas.iter()).enumerate() {
        let mut h_mid_raw = Vec::with_capacity(h_in.len());
        for (&a, &b) in h_in.iter().zip(d_attn.iter()) {
            h_mid_raw.push(a + b);
        }
        let h_mid = round_vec_bf16_checked(&h_mid_raw, "layer post_attn residual")?;
        let (d_mlp, act) = forward_swiglu_mlp(mlp, eps, &h_mid)?;
        if pos == 0 {
            pos0_mlp_act_in = act;
        }
        let mut h_out_raw = Vec::with_capacity(h_mid.len());
        for (&a, &b) in h_mid.iter().zip(d_mlp.iter()) {
            h_out_raw.push(a + b);
        }
        let h_out = round_vec_bf16_checked(&h_out_raw, "layer post_mlp residual")?;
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
