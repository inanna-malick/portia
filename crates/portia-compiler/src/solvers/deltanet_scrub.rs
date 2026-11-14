//! Isometric 2-Slot `SO(d)` `Gated DeltaNet-1` `DecayScrub` Solver & Layer Geometry (`solvers::deltanet_scrub`).
//!
//! Weights `flush_heads` / `lock_heads` by the active retention Jacobian slope
//! $A_h\,\sigma(\bar{a}_h + b_{\text{dt},h})$ when `A_log` and `dt_bias` are present, guarding
//! `in_proj_b`, neutral `in_proj_a`, `in_proj_z` head means, and `W_U_top` across both `bf16` slots.

use crate::error::V2CompilerError;
use crate::numerics::sod::ChordalAngleRad;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec, rms_norm_slice, StateMatrix};
use crate::solvers::clarabel_ternary::{
    compile_coupled_ternary_pair, CompiledTernaryPair, CursorPolarity,
};
use crate::solvers::V2SolverConfig;
use faer::prelude::Solve;
use faer::Mat;

/// Gate-projection weights and retention schedule parameters of a `Qwen3_5GatedDeltaNet` sublayer.
#[derive(Debug, Clone)]
pub struct DeltaNetGateLayer {
    pub layer_idx: usize,
    pub hidden_dim: usize,
    pub num_heads: usize,
    pub input_norm_scale: Vec<f64>,
    /// `(num_heads, hidden_dim)` `in_proj_a` weights (retention decay $\alpha$).
    pub w_a_proj: StateMatrix,
    /// `(num_heads, hidden_dim)` `in_proj_b` weights (scalar erase+write $\beta$).
    pub w_b_proj: StateMatrix,
    /// Optional `(num_heads,)` `A_log` vector ($A_h = \exp(\text{A\_log}_h)$).
    pub a_log: Option<Vec<f64>>,
    /// Optional `(num_heads,)` `dt_bias` vector ($g_h = -A_h \operatorname{softplus}(a_h + b_{\text{dt},h})$).
    pub dt_bias: Option<Vec<f64>>,
    /// Optional `(num_heads, hidden_dim)` head-averaged `in_proj_z.weight` rows guarding output gates.
    pub w_z_head_means: Option<StateMatrix>,
}

impl DeltaNetGateLayer {
    #[must_use]
    pub fn new_basic(
        layer_idx: usize,
        hidden_dim: usize,
        num_heads: usize,
        input_norm_scale: Vec<f64>,
        w_a_proj: StateMatrix,
        w_b_proj: StateMatrix,
    ) -> Self {
        Self {
            layer_idx,
            hidden_dim,
            num_heads,
            input_norm_scale,
            w_a_proj,
            w_b_proj,
            a_log: None,
            dt_bias: None,
            w_z_head_means: None,
        }
    }

    /// Active retention Jacobian weight $|\partial \alpha_h / \partial a_h| = \alpha_h\,A_h\,\sigma(\bar{a}_h + b_{\text{dt},h})$.
    #[must_use]
    pub fn retention_jacobian_slope(&self, head: usize, mean_normed_x: &[f64]) -> f64 {
        match (&self.a_log, &self.dt_bias) {
            (Some(alog), Some(dtb)) if head < alog.len() && head < dtb.len() => {
                let z = dot_f64(self.w_a_proj.row(head), mean_normed_x) + dtb[head];
                let a_exp = alog[head].exp();
                let sig = 1.0 / (1.0 + (-z).exp());
                let softplus = z.max(0.0) + (-z.abs()).exp().ln_1p();
                let alpha_h = (-a_exp * softplus).exp();
                (alpha_h * a_exp * sig).clamp(1e-4, 50.0)
            }
            _ => 1.0,
        }
    }

    pub(crate) fn wz_subspace(&self) -> Result<OrthonormalSubspace, V2CompilerError> {
        let Some(wz) = &self.w_z_head_means else {
            return Ok(OrthonormalSubspace::empty(self.hidden_dim));
        };
        let d = self.hidden_dim;
        let mut rows = Vec::with_capacity(wz.nrows() * d);
        for r in 0..wz.nrows() {
            for (&w, &s) in wz.row(r).iter().zip(&self.input_norm_scale) {
                rows.push(w * s);
            }
        }
        let mat = StateMatrix::try_new("deltanet_wz_scaled", wz.nrows(), d, rows)?;
        OrthonormalSubspace::from_row_space_svd("deltanet_wz_scaled", &mat, 1e-6, wz.nrows())
    }
}

#[derive(Debug, Clone)]
pub struct CompiledDeltaNetScrubPair {
    pub pair: CompiledTernaryPair,
    pub target_deltanet_layer: usize,
    pub min_flush_head_da: f64,
    pub max_lock_head_da: f64,
    pub max_beta_crosstalk: f64,
    pub target_hat: Vec<f64>,
}

/// Synthesize the unit tangent generator and tiered forbidden subspace for `DecayScrub`.
pub fn synthesize_decay_scrub_generator(
    rule_name: &str,
    deltanet: &DeltaNetGateLayer,
    flush_heads: &[usize],
    lock_heads: &[usize],
    pos_residuals: &StateMatrix,
    w_u_top_basis: Option<&OrthonormalSubspace>,
) -> Result<(Vec<f64>, OrthonormalSubspace), V2CompilerError> {
    let d = deltanet.hidden_dim;
    let h_total = deltanet.num_heads;
    if flush_heads.is_empty() {
        return Err(V2CompilerError::InvalidConfig {
            context: "synthesize_decay_scrub_generator",
            reason: "requires >= 1 flush_head".to_string(),
        });
    }
    for &h in flush_heads.iter().chain(lock_heads) {
        if h >= h_total {
            return Err(V2CompilerError::HeadOutOfRange {
                head: h,
                num_q_heads: h_total,
            });
        }
    }

    let mut forb_rows = Vec::new();
    let mut n_forb = 0usize;
    for h in 0..h_total {
        for (&wb, &s) in deltanet
            .w_b_proj
            .row(h)
            .iter()
            .zip(&deltanet.input_norm_scale)
        {
            forb_rows.push(wb * s);
        }
        n_forb += 1;
        if !flush_heads.contains(&h) && !lock_heads.contains(&h) {
            for (&wa, &s) in deltanet
                .w_a_proj
                .row(h)
                .iter()
                .zip(&deltanet.input_norm_scale)
            {
                forb_rows.push(wa * s);
            }
            n_forb += 1;
        }
    }
    let forb_mat = StateMatrix::try_new("deltanet_forb_rows", n_forb, d, forb_rows)?;
    let q_gates =
        OrthonormalSubspace::from_row_space_svd("deltanet_b_basis", &forb_mat, 1e-6, n_forb)?;
    let q_wz = deltanet.wz_subspace()?;
    let mut hi: Vec<&OrthonormalSubspace> = vec![&q_gates];
    if let Some(q_wu) = w_u_top_basis {
        hi.push(q_wu);
    }
    let mid: &[&OrthonormalSubspace] = if q_wz.rank() > 0 { &[&q_wz] } else { &[] };
    let max_rank = d.saturating_sub(16).max((d * 3 / 4).max(1));
    let q_forb = OrthonormalSubspace::tiered_union("decay_scrub_forb", d, &hi, mid, &[], max_rank)?;

    let mean_h = pos_residuals.mean_row();
    let mean_x = rms_norm_slice(&mean_h, &deltanet.input_norm_scale, 1e-6);
    let raw_flush_slopes: Vec<f64> = flush_heads
        .iter()
        .map(|&h| deltanet.retention_jacobian_slope(h, &mean_x))
        .collect();
    let max_flush_slope = raw_flush_slopes.iter().copied().fold(1e-4_f64, f64::max);
    let flush_floor = 0.20 * max_flush_slope;

    let mut active_rows: Vec<Vec<f64>> = Vec::with_capacity(flush_heads.len() + lock_heads.len());
    let mut targets: Vec<f64> = Vec::with_capacity(flush_heads.len() + lock_heads.len());
    for (&h, &sl) in flush_heads.iter().zip(&raw_flush_slopes) {
        let scaled: Vec<f64> = deltanet
            .w_a_proj
            .row(h)
            .iter()
            .zip(&deltanet.input_norm_scale)
            .map(|(&wa, &s)| wa * s)
            .collect();
        active_rows.push(q_forb.project_out(&scaled));
        targets.push(sl.max(flush_floor) / max_flush_slope);
    }
    for &h in lock_heads {
        if flush_heads.contains(&h) {
            continue;
        }
        let scaled: Vec<f64> = deltanet
            .w_a_proj
            .row(h)
            .iter()
            .zip(&deltanet.input_norm_scale)
            .map(|(&wa, &s)| wa * s)
            .collect();
        let rel = (deltanet.retention_jacobian_slope(h, &mean_x) / max_flush_slope).clamp(0.25, 0.85);
        active_rows.push(q_forb.project_out(&scaled));
        targets.push(-rel);
    }

    let k = active_rows.len();
    let mean_diag = (active_rows.iter().map(|r| dot_f64(r, r)).sum::<f64>() / (k.max(1) as f64)).max(1e-9);
    let ridge = 1e-4 * mean_diag;
    let gram = Mat::<f64>::from_fn(k, k, |p, q| {
        dot_f64(&active_rows[p], &active_rows[q]) + if p == q { ridge } else { 0.0 }
    });
    let rhs = Mat::<f64>::from_fn(k, 1, |p, _| targets[p]);
    let weights = gram.partial_piv_lu().solve(&rhs);
    let mut raw_dir = vec![0.0_f64; d];
    for p in 0..k {
        let w = weights[(p, 0)];
        for (dst, &gv) in raw_dir.iter_mut().zip(&active_rows[p]) {
            *dst += w * gv;
        }
    }
    let clean_dir = q_forb.project_out(&raw_dir);
    let unit_dir = normalize_unit_vec(&clean_dir).ok_or_else(|| {
        V2CompilerError::DegenerateProjectedTarget {
            rule: rule_name.to_string(),
            norm: l2_norm(&clean_dir),
        }
    })?;
    Ok((unit_dir, q_forb))
}

/// Evaluate post-`bf16`, `rms_norm_slice`-exact `DecayScrub` telemetry across `pos_residuals`.
#[allow(clippy::too_many_arguments)]
pub fn audit_decay_scrub_post_bf16(
    deltanet: &DeltaNetGateLayer,
    flush_heads: &[usize],
    lock_heads: &[usize],
    pair: &CompiledTernaryPair,
    on_cursor_pre_mlp: &StateMatrix,
    polarities: &[CursorPolarity],
    pos_residuals: &StateMatrix,
    w_u_top_basis: Option<&OrthonormalSubspace>,
) -> (f64, f64, f64, f64) {
    let n_rows = on_cursor_pre_mlp.nrows().min(pos_residuals.nrows());
    let mut sum_flush_da = vec![0.0_f64; flush_heads.len()];
    let mut sum_lock_da = vec![0.0_f64; lock_heads.len()];
    let mut max_beta_xtalk = 0.0_f64;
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
        let x0 = rms_norm_slice(h0, &deltanet.input_norm_scale, 1e-6);
        let x1 = rms_norm_slice(&h1, &deltanet.input_norm_scale, 1e-6);

        for (idx, &h) in flush_heads.iter().enumerate() {
            sum_flush_da[idx] +=
                sign * (dot_f64(deltanet.w_a_proj.row(h), &x1) - dot_f64(deltanet.w_a_proj.row(h), &x0));
        }
        for (idx, &h) in lock_heads.iter().enumerate() {
            sum_lock_da[idx] +=
                sign * (dot_f64(deltanet.w_a_proj.row(h), &x1) - dot_f64(deltanet.w_a_proj.row(h), &x0));
        }
        for h in 0..deltanet.num_heads {
            let db = (dot_f64(deltanet.w_b_proj.row(h), &x1) - dot_f64(deltanet.w_b_proj.row(h), &x0)).abs();
            max_beta_xtalk = max_beta_xtalk.max(db);
        }
    }

    let denom = (active_cnt.max(1)) as f64;
    let min_flush = sum_flush_da
        .into_iter()
        .map(|s| s / denom)
        .fold(f64::INFINITY, f64::min);
    let max_lock = if lock_heads.is_empty() {
        0.0
    } else {
        sum_lock_da
            .into_iter()
            .map(|s| s / denom)
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let wu_leak = w_u_top_basis.map_or(0.0, |q| {
        let wr: Vec<f64> = pair.radial_slot.w_down.iter().map(|b| b.to_f64()).collect();
        let wt: Vec<f64> = pair.tangential_slot.w_down.iter().map(|b| b.to_f64()).collect();
        q.leakage_norm(&wr).max(q.leakage_norm(&wt))
    });
    (min_flush, max_lock, max_beta_xtalk, wu_leak)
}

/// Synthesize a 2-slot isometric `SO(d)` `DecayScrub` pair at `upstream_mlp_layer` targeting `deltanet`.
#[allow(clippy::too_many_arguments)]
pub fn compile_deltanet_head_partition_scrubber(
    rule_name: &str,
    radial_slot_offset: usize,
    tangential_slot_offset: usize,
    deltanet: &DeltaNetGateLayer,
    flush_heads: &[usize],
    lock_heads: &[usize],
    angle: ChordalAngleRad,
    on_cursor_pre_mlp: &StateMatrix,
    polarities: &[CursorPolarity],
    pos_residuals: &StateMatrix,
    off_cursor_pre_mlp: &StateMatrix,
    q_preserve_gate: Option<&OrthonormalSubspace>,
    w_u_top_basis: Option<&OrthonormalSubspace>,
    config: &V2SolverConfig,
) -> Result<CompiledDeltaNetScrubPair, V2CompilerError> {
    let (unit_dir, q_forb) = synthesize_decay_scrub_generator(
        rule_name, deltanet, flush_heads, lock_heads, pos_residuals, w_u_top_basis,
    )?;
    let pair = compile_coupled_ternary_pair(
        rule_name, radial_slot_offset, tangential_slot_offset, on_cursor_pre_mlp, polarities,
        pos_residuals, off_cursor_pre_mlp, &unit_dir, angle, q_preserve_gate, Some(&q_forb), config,
    )?;
    let (min_flush_head_da, max_lock_head_da, max_beta_crosstalk, _) = audit_decay_scrub_post_bf16(
        deltanet, flush_heads, lock_heads, &pair, on_cursor_pre_mlp, polarities, pos_residuals, w_u_top_basis,
    );
    Ok(CompiledDeltaNetScrubPair {
        pair, target_deltanet_layer: deltanet.layer_idx,
        min_flush_head_da, max_lock_head_da, max_beta_crosstalk, target_hat: unit_dir,
    })
}
