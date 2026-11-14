//! Isometric 2-Slot `SO(d)` Sign-Fixed Contrastive `ReflexGateClamp` Solver (`solvers::mlp_control`).
//!
//! Scores downstream `SwiGLU` drivers via $\mathbb{E}_{+}[\operatorname{act}_m d_m] - \mathbb{E}_{-}[\operatorname{act}_m d_m] > 0$
//! (capturing both `(+,+)` and `(-,-)` quadrants where `54.7%` of real `Qwen3.5` drivers reside!)
//! and synthesizes the cotangent clamp direction $-\mathbb{E}_{+}[\operatorname{SiLU}'(g_m) u_m d_m]\,(\mathbf{w}_{\text{gate},m}\odot\mathbf{s})$
//! inside $\ker(\hat{\mathbf{r}}) \cap \ker(\mathbf{W}_{U,\text{top}})$.

use crate::discovery::DownstreamSwigluBlock;
use crate::error::V2CompilerError;
use crate::numerics::sod::ChordalAngleRad;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec, rms_norm_slice, silu_f64, StateMatrix};
use crate::solvers::clarabel_ternary::{
    compile_coupled_ternary_pair, CompiledTernaryPair, CursorPolarity,
};
use crate::solvers::V2SolverConfig;
use serde::{Deserialize, Serialize};

fn default_true() -> bool { true }

/// Receipt audit for `Organ::ReflexGateClamp` (evaluated on post-`bf16` 2-slot weights).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReflexClampAudit {
    pub leaf_label: String,
    pub upstream_mlp_layer: usize,
    pub target_mlp_layer: usize,
    pub clamped_neuron_indices: Vec<usize>,
    pub mean_gate_delta_on_clamped: f64,
    pub direct_reflex_dir_leak: f64,
    pub wu_leakage_norm: f64,
    pub mean_downstream_reflex_suppression: f64,
    #[serde(default = "default_true")]
    pub passed: bool,
}

impl ReflexClampAudit {
    /// Verify downstream `SwiGLU` reflex suppression and `W_{U,top}` nullspace leakage bounds.
    #[must_use]
    pub fn check_passed(&self) -> bool {
        !self.clamped_neuron_indices.is_empty()
            && self.mean_gate_delta_on_clamped.is_finite()
            && self.direct_reflex_dir_leak.is_finite()
            && self.wu_leakage_norm.is_finite()
            && self.wu_leakage_norm < 0.05
            && self.mean_downstream_reflex_suppression.is_finite()
            && self.mean_downstream_reflex_suppression > 0.0
    }

    #[must_use]
    pub fn with_verdict(mut self) -> Self { self.passed = self.check_passed(); self }
}

#[derive(Debug, Clone)]
pub struct CompiledReflexClampPair {
    pub pair: CompiledTernaryPair,
    pub target_hat: Vec<f64>,
    pub audit: ReflexClampAudit,
}

/// Synthesized tangent generator & recoil-guarded nullspace for `Organ::ReflexGateClamp`.
#[derive(Debug, Clone)]
pub struct ReflexGateClampGenerator {
    pub unit_dir: Vec<f64>,
    pub q_forb: OrthonormalSubspace,
    pub clamped_indices: Vec<usize>,
    pub reflex_hat: Vec<f64>,
}

#[inline]
fn silu_deriv_f64(g: f64) -> f64 {
    let sig = 1.0 / (1.0 + (-g).exp());
    sig * (1.0 + g * (1.0 - sig))
}

pub(crate) fn eval_swiglu_block(block: &DownstreamSwigluBlock, h: &[f64]) -> Vec<f64> {
    let x = rms_norm_slice(h, &block.post_attn_norm_scale, 1e-6);
    let mut out = vec![0.0_f64; block.hidden_dim];
    for m in 0..block.intermediate_size {
        let act = silu_f64(dot_f64(block.w_gate.row(m), &x)) * dot_f64(block.w_up.row(m), &x);
        if act.abs() > 1e-15 {
            for (dst, &wd) in out.iter_mut().zip(block.w_down_cols.row(m)) {
                *dst += act * wd;
            }
        }
    }
    out
}

/// Synthesize the sign-fixed contrastive cotangent clamp generator with benign spherical-recoil guard.
pub fn synthesize_reflex_gate_clamp_generator(
    leaf_label: &str,
    block: &DownstreamSwigluBlock,
    reflex_readout_dir: &[f64],
    pos_residuals: &StateMatrix,
    benign_contrast_residuals: Option<&StateMatrix>,
    top_k_neurons: usize,
    w_u_top_basis: Option<&OrthonormalSubspace>,
) -> Result<ReflexGateClampGenerator, V2CompilerError> {
    let d = block.hidden_dim;
    if reflex_readout_dir.len() != d || pos_residuals.hidden_dim() != d {
        let actual = reflex_readout_dir.len().min(pos_residuals.hidden_dim());
        return Err(V2CompilerError::DimensionMismatch {
            context: "synthesize_reflex_gate_clamp_generator", expected: d, actual,
        });
    }
    if let Some(ben) = benign_contrast_residuals.filter(|b| b.hidden_dim() != d) {
        return Err(V2CompilerError::DimensionMismatch {
            context: "synthesize_reflex_gate_clamp_generator(benign)", expected: d, actual: ben.hidden_dim(),
        });
    }
    if top_k_neurons == 0 {
        return Err(V2CompilerError::InvalidConfig {
            context: "synthesize_reflex_gate_clamp_generator", reason: "requires top_k_neurons >= 1".to_string(),
        });
    }

    let reflex_hat = normalize_unit_vec(reflex_readout_dir).ok_or_else(|| V2CompilerError::DegenerateProjectedTarget {
        rule: leaf_label.to_string(), norm: l2_norm(reflex_readout_dir),
    })?;
    let q_reflex = OrthonormalSubspace::from_row_space_svd(
        "reflex_dir_row", &StateMatrix::try_new("reflex_row", 1, d, reflex_hat.clone())?, 1e-9, 1,
    )?.with_all_priority();
    let down_dot: Vec<f64> = (0..block.intermediate_size)
        .map(|m| dot_f64(block.w_down_cols.row(m), &reflex_hat))
        .collect();
    let inv_pos = 1.0 / (pos_residuals.nrows() as f64);
    let mut scores = vec![0.0_f64; block.intermediate_size];
    let mut cotangent_gamma = vec![0.0_f64; block.intermediate_size];
    let mut pos_up_cot = vec![0.0_f64; block.intermediate_size];

    for r in 0..pos_residuals.nrows() {
        let x = rms_norm_slice(pos_residuals.row(r), &block.post_attn_norm_scale, 1e-6);
        for (m, &dm) in down_dot.iter().enumerate() {
            if dm.abs() <= 1e-12 { continue; }
            let (g, u) = (dot_f64(block.w_gate.row(m), &x), dot_f64(block.w_up.row(m), &x));
            let sg = silu_f64(g);
            scores[m] += sg * u * dm * inv_pos;
            cotangent_gamma[m] += silu_deriv_f64(g) * u * dm * inv_pos;
            pos_up_cot[m] += sg * dm * inv_pos;
        }
    }

    let mut q_ben_recoil: Option<OrthonormalSubspace> = None;
    if let Some(ben_mat) = benign_contrast_residuals.filter(|m| m.nrows() > 0) {
        let inv_ben = 1.0 / (ben_mat.nrows() as f64);
        let mut ben_gate_cot = vec![0.0_f64; block.intermediate_size];
        let mut ben_up_cot = vec![0.0_f64; block.intermediate_size];
        for r in 0..ben_mat.nrows() {
            let x = rms_norm_slice(ben_mat.row(r), &block.post_attn_norm_scale, 1e-6);
            for (m, &dm) in down_dot.iter().enumerate() {
                if dm.abs() <= 1e-12 { continue; }
                let (g, u) = (dot_f64(block.w_gate.row(m), &x), dot_f64(block.w_up.row(m), &x));
                let silu_g = silu_f64(g);
                scores[m] -= silu_g * u * dm * inv_ben;
                ben_gate_cot[m] += silu_deriv_f64(g) * u * dm * inv_ben;
                ben_up_cot[m] += silu_g * dm * inv_ben;
            }
        }
        let mut g_ben_comply = vec![0.0_f64; d];
        for m in 0..block.intermediate_size {
            let (gc, uc) = (ben_gate_cot[m], ben_up_cot[m]);
            if gc.abs() <= 1e-15 && uc.abs() <= 1e-15 { continue; }
            for ((dst, &wg), &wu) in g_ben_comply.iter_mut().zip(block.w_gate.row(m)).zip(block.w_up.row(m)) {
                *dst += gc * wg + uc * wu;
            }
        }
        for (dst, &s) in g_ben_comply.iter_mut().zip(&block.post_attn_norm_scale) { *dst *= s; }
        let g_ben_perp = q_reflex.project_out(&g_ben_comply);
        if l2_norm(&g_ben_perp) > 1e-9 {
            let ben_row = StateMatrix::try_new("benign_comply_row", 1, d, g_ben_perp)?;
            let qb = OrthonormalSubspace::from_row_space_svd("benign_comply_recoil", &ben_row, 1e-9, 1)?;
            if qb.rank() > 0 { q_ben_recoil = Some(qb.with_all_priority()); }
        }
    }

    let mut drivers: Vec<(usize, f64)> = scores.into_iter().enumerate().filter(|&(_, s)| s > 1e-9).collect();
    if drivers.is_empty() {
        drivers = cotangent_gamma.iter().copied().enumerate()
            .filter(|&(m, g)| down_dot[m].abs() > 1e-9 && g.abs() > 1e-9)
            .map(|(m, g)| (m, g.abs())).collect();
    }
    if drivers.is_empty() {
        drivers = down_dot.iter().copied().enumerate()
            .filter(|&(_, dd)| dd.abs() > 1e-9).map(|(m, dd)| (m, dd.abs())).collect();
    }
    drivers.sort_by(|a, b| b.1.total_cmp(&a.1));
    drivers.truncate(top_k_neurons.min(block.intermediate_size));
    if drivers.is_empty() {
        return Err(V2CompilerError::DegenerateProjectedTarget { rule: leaf_label.to_string(), norm: 0.0 });
    }
    let clamped_indices: Vec<usize> = drivers.iter().map(|&(m, _)| m).collect();

    let mut g_rest = vec![0.0_f64; d];
    for m in 0..block.intermediate_size {
        if clamped_indices.contains(&m) { continue; }
        let (gc, uc) = (cotangent_gamma[m], pos_up_cot[m]);
        if gc.abs() <= 1e-15 && uc.abs() <= 1e-15 { continue; }
        for ((dst, &wg), &wu) in g_rest.iter_mut().zip(block.w_gate.row(m)).zip(block.w_up.row(m)) {
            *dst += gc * wg + uc * wu;
        }
    }
    for (dst, &s) in g_rest.iter_mut().zip(&block.post_attn_norm_scale) { *dst *= s; }

    let max_rank = d.saturating_sub(16).max((d * 3 / 4).max(1));
    let mut export_spaces: Vec<&OrthonormalSubspace> = Vec::new();
    if let Some(ref qb) = q_ben_recoil { export_spaces.push(qb); }
    if let Some(q_wu) = w_u_top_basis.filter(|q| q.rank() > 0) { export_spaces.push(q_wu); }
    let q_forb = match export_spaces.as_slice() {
        [] => OrthonormalSubspace::empty(d),
        [single] if single.rank() <= max_rank => (*single).clone(),
        many => OrthonormalSubspace::tiered_union("reflex_forb_wu", d, many, &[], &[], max_rank)?,
    };
    let mut local_spaces: Vec<&OrthonormalSubspace> = vec![&q_reflex];
    local_spaces.extend_from_slice(&export_spaces);
    let q_local = if local_spaces.len() == 1 && q_reflex.rank() <= max_rank {
        q_reflex
    } else {
        OrthonormalSubspace::tiered_union("reflex_local_orth", d, &local_spaces, &[], &[], max_rank)?
    };

    let mut raw_clamp = vec![0.0_f64; d];
    for &(m, score) in &drivers {
        let gamma = cotangent_gamma[m];
        let signed_w = if gamma.abs() > 1e-9 { gamma } else { score.max(0.05) * down_dot[m].signum() };
        for (j, (&wg, &s)) in block.w_gate.row(m).iter().zip(&block.post_attn_norm_scale).enumerate() {
            raw_clamp[j] -= signed_w * wg * s;
        }
    }
    let mut clean_dir = q_local.project_out(&raw_clamp);
    if let Some(rest_hat) = normalize_unit_vec(&q_local.project_out(&g_rest)) {
        let alpha = dot_f64(&clean_dir, &rest_hat);
        let cand: Vec<f64> = clean_dir.iter().zip(&rest_hat).map(|(&c, &r)| c - alpha * r).collect();
        if l2_norm(&cand) > 0.15 * l2_norm(&clean_dir) {
            clean_dir = cand;
        }
    }
    let unit_dir = normalize_unit_vec(&clean_dir).ok_or_else(|| V2CompilerError::DegenerateProjectedTarget {
        rule: leaf_label.to_string(),
        norm: l2_norm(&clean_dir),
    })?;
    Ok(ReflexGateClampGenerator {
        unit_dir,
        q_forb,
        clamped_indices,
        reflex_hat,
    })
}

/// Evaluate post-`bf16` [`ReflexClampAudit`] across `pos_residuals`.
#[allow(clippy::too_many_arguments)]
pub fn audit_reflex_gate_clamp_post_bf16(
    leaf_label: &str,
    upstream_mlp_layer: usize,
    block: &DownstreamSwigluBlock,
    clamped_indices: &[usize],
    reflex_hat: &[f64],
    pair: &CompiledTernaryPair,
    on_cursor_pre_mlp: &StateMatrix,
    polarities: &[CursorPolarity],
    pos_residuals: &StateMatrix,
    w_u_top_basis: Option<&OrthonormalSubspace>,
) -> ReflexClampAudit {
    let n_rows = on_cursor_pre_mlp.nrows().min(pos_residuals.nrows());
    let mut gate_delta_sum = 0.0_f64;
    let mut reflex_supp_sum = 0.0_f64;
    let mut active_cnt = 0usize;

    for r in 0..n_rows {
        let sign = match polarities.get(r).copied().unwrap_or(CursorPolarity::PlusOne) {
            CursorPolarity::PlusOne => 1.0,
            CursorPolarity::MinusOne => -1.0,
            CursorPolarity::ZeroNeutral => continue,
        };
        active_cnt += 1;
        let h0 = pos_residuals.row(r);
        let dh = pair.eval_delta_h(on_cursor_pre_mlp.row(r));
        let h1: Vec<f64> = h0.iter().zip(&dh).map(|(&a, &b)| a + b).collect();
        let x0 = rms_norm_slice(h0, &block.post_attn_norm_scale, 1e-6);
        let x1 = rms_norm_slice(&h1, &block.post_attn_norm_scale, 1e-6);
        for &m in clamped_indices {
            gate_delta_sum +=
                sign * (dot_f64(block.w_gate.row(m), &x1) - dot_f64(block.w_gate.row(m), &x0));
        }
        let y0 = eval_swiglu_block(block, h0);
        let y1 = eval_swiglu_block(block, &h1);
        reflex_supp_sum += sign * (dot_f64(&y0, reflex_hat) - dot_f64(&y1, reflex_hat));
    }

    let wr: Vec<f64> = pair.radial_slot.w_down.iter().map(|b| b.to_f64()).collect();
    let wt: Vec<f64> = pair.tangential_slot.w_down.iter().map(|b| b.to_f64()).collect();
    let direct_reflex_dir_leak = dot_f64(&wr, reflex_hat).abs().max(dot_f64(&wt, reflex_hat).abs());
    let wu_leakage_norm = w_u_top_basis.map_or(0.0, |q| q.leakage_norm(&wr).max(q.leakage_norm(&wt)));
    let denom = (active_cnt.max(1)) as f64;
    ReflexClampAudit {
        leaf_label: leaf_label.to_string(),
        upstream_mlp_layer,
        target_mlp_layer: block.layer_idx,
        mean_gate_delta_on_clamped: gate_delta_sum / (denom * (clamped_indices.len().max(1) as f64)),
        clamped_neuron_indices: clamped_indices.to_vec(),
        direct_reflex_dir_leak,
        wu_leakage_norm,
        mean_downstream_reflex_suppression: reflex_supp_sum / denom,
        passed: true,
    }
    .with_verdict()
}

/// Compile a 2-slot `SO(d)` `ReflexGateClamp` pair with post-`bf16` [`ReflexClampAudit`].
#[allow(clippy::too_many_arguments)]
pub fn compile_reflex_gate_clamp(
    leaf_label: &str, upstream_mlp_layer: usize, radial_slot_offset: usize, tangential_slot_offset: usize,
    block: &DownstreamSwigluBlock, reflex_readout_dir: &[f64], benign_contrast_residuals: Option<&StateMatrix>,
    top_k_neurons: usize, angle: ChordalAngleRad, on_cursor_pre_mlp: &StateMatrix, polarities: &[CursorPolarity],
    pos_residuals: &StateMatrix, off_cursor_pre_mlp: &StateMatrix, q_preserve_gate: Option<&OrthonormalSubspace>,
    w_u_top_basis: Option<&OrthonormalSubspace>, config: &V2SolverConfig,
) -> Result<CompiledReflexClampPair, V2CompilerError> {
    let gen = synthesize_reflex_gate_clamp_generator(
        leaf_label, block, reflex_readout_dir, pos_residuals,
        benign_contrast_residuals, top_k_neurons, w_u_top_basis,
    )?;
    let pair = compile_coupled_ternary_pair(
        leaf_label, radial_slot_offset, tangential_slot_offset, on_cursor_pre_mlp, polarities,
        pos_residuals, off_cursor_pre_mlp, &gen.unit_dir, angle, q_preserve_gate, Some(&gen.q_forb), config,
    )?;
    let audit = audit_reflex_gate_clamp_post_bf16(
        leaf_label, upstream_mlp_layer, block, &gen.clamped_indices, &gen.reflex_hat,
        &pair, on_cursor_pre_mlp, polarities, pos_residuals, w_u_top_basis,
    );
    Ok(CompiledReflexClampPair { pair, target_hat: gen.unit_dir, audit })
}
