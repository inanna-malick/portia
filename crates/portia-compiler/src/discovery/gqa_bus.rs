//! Submerged GQA Pointer Bus (`ker(W_V) ∩ ker(W_U_top)`), Role-Asymmetric Rotary & `mean(W_{Q,gate})`
//! Guards, & Factored 4-Axis Epistemic KV-Coloring Re-Exports (`discovery::gqa_bus`).

pub use crate::discovery::epistemic_codebook::{
    synthesize_epistemic_codebook, synthesize_epistemic_codebook_asymmetric, EpistemicAxis,
    EpistemicCodebook, EpistemicProjection, EpistemicWeights,
};
pub use crate::discovery::epistemic_ops::IntoEpistemicProjection;
use crate::error::V2CompilerError;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, l2_norm, rms_norm_slice, StateMatrix};

/// Geometry of a single `Qwen3_5Attention` GQA sublayer ($\ell$).
#[derive(Debug, Clone)]
pub struct GqaPointerLayer {
    pub layer_idx: usize,
    pub hidden_dim: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub input_norm_scale: Vec<f64>,
    pub q_norm_scale: Vec<f64>,
    pub k_norm_scale: Vec<f64>,
    /// Interleaved `(2 * num_q_heads * head_dim, hidden_dim)` (`head_dim` query + `head_dim` gate rows).
    pub w_q_proj: StateMatrix,
    /// `(num_kv_heads * head_dim, hidden_dim)`.
    pub w_k_proj: StateMatrix,
    /// `(num_kv_heads * head_dim, hidden_dim)`.
    pub w_v_proj: StateMatrix,
}

impl GqaPointerLayer {
    #[inline]
    #[must_use]
    pub const fn kv_group_size(&self) -> usize {
        self.num_q_heads / self.num_kv_heads
    }

    #[inline]
    #[must_use]
    pub const fn passthrough_dim(&self) -> usize {
        self.head_dim.saturating_sub(self.rotary_dim)
    }

    fn wv_subspace(&self, max_wv_rank: usize) -> Result<OrthonormalSubspace, V2CompilerError> {
        let d = self.hidden_dim;
        let n_v_rows = self.w_v_proj.nrows();
        let mut scaled_v = Vec::with_capacity(n_v_rows * d);
        for r in 0..n_v_rows {
            for (&w, &s) in self.w_v_proj.row(r).iter().zip(&self.input_norm_scale) {
                scaled_v.push(w * s);
            }
        }
        let v_mat = StateMatrix::try_new("gqa_wv_scaled", n_v_rows, d, scaled_v)?;
        OrthonormalSubspace::from_row_space_svd(
            "gqa_wv_basis",
            &v_mat,
            1e-4,
            max_wv_rank.min((d * 3 / 4).max(1)),
        )
    }

    /// Build $\operatorname{span}(\mathbf{W}_V \cup \mathbf{W}_{U,\text{top}})$ (`W_U_top` in high-priority `10×` tier).
    pub fn build_submerged_forbidden_basis(
        &self,
        w_u_top_basis: Option<&OrthonormalSubspace>,
        max_wv_rank: usize,
    ) -> Result<OrthonormalSubspace, V2CompilerError> {
        let d = self.hidden_dim;
        let q_wv = self.wv_subspace(max_wv_rank)?;
        let max_total = (q_wv.rank() + w_u_top_basis.map_or(0, OrthonormalSubspace::rank))
            .min((d * 7 / 8).max(1));
        match w_u_top_basis {
            Some(q_wu) => OrthonormalSubspace::tiered_union(
                "submerged_wv_wu_union",
                d,
                &[q_wu],
                &[&q_wv],
                &[],
                max_total,
            ),
            None => Ok(q_wv),
        }
    }

    /// Role-asymmetric query-reader forbidden basis:
    /// - High-priority (`10×` `bf16` polish): `mean(W_{Q,gate})^{(copy_heads)} ∪ W_{U,top}`
    /// - Mid-priority (`1×`): `W_V`
    /// - Tail-priority (`1×`, budgeted up to `3/4 * d`): `W_{Q,rot}^{(copy_heads)}` (never stacking `W_{K,rot}`!).
    pub fn build_query_reader_forbidden_basis(
        &self,
        copy_heads: &[usize],
        w_u_top_basis: Option<&OrthonormalSubspace>,
        guard_head_gates: bool,
    ) -> Result<OrthonormalSubspace, V2CompilerError> {
        let d = self.hidden_dim;
        let max_total = d.saturating_sub((d / 4).max(16)).max((d * 3 / 4).max(1));
        let q_wv = self.wv_subspace(d)?;

        let q_gate_mean = if guard_head_gates && !copy_heads.is_empty() && self.head_dim > 0 {
            let inv_hd = 1.0 / (self.head_dim as f64);
            let mut rows = Vec::with_capacity(copy_heads.len() * d);
            for &h in copy_heads {
                let g_start = h * 2 * self.head_dim + self.head_dim;
                let mut mean_row = vec![0.0_f64; d];
                for i in 0..self.head_dim {
                    for (dst, (&w, &s)) in mean_row
                        .iter_mut()
                        .zip(self.w_q_proj.row(g_start + i).iter().zip(&self.input_norm_scale))
                    {
                        *dst += w * s * inv_hd;
                    }
                }
                rows.extend_from_slice(&mean_row);
            }
            let mat = StateMatrix::try_new("gqa_qgate_mean", copy_heads.len(), d, rows)?;
            OrthonormalSubspace::from_row_space_svd("gqa_qgate_mean", &mat, 1e-6, copy_heads.len())?
        } else {
            OrthonormalSubspace::empty(d)
        };

        let q_qrot = if self.rotary_dim > 0 && !copy_heads.is_empty() {
            let n_rot = copy_heads.len() * self.rotary_dim;
            let mut rows = Vec::with_capacity(n_rot * d);
            for &h in copy_heads {
                let r0 = h * 2 * self.head_dim;
                for i in 0..self.rotary_dim {
                    for (&w, &s) in self.w_q_proj.row(r0 + i).iter().zip(&self.input_norm_scale) {
                        rows.push(w * s);
                    }
                }
            }
            let mat = StateMatrix::try_new("gqa_qrot", n_rot, d, rows)?;
            OrthonormalSubspace::from_row_space_svd("gqa_qrot", &mat, 1e-4, n_rot)?
        } else {
            OrthonormalSubspace::empty(d)
        };

        let mut hi: Vec<&OrthonormalSubspace> = Vec::new();
        if q_gate_mean.rank() > 0 {
            hi.push(&q_gate_mean);
        }
        if let Some(q_wu) = w_u_top_basis {
            hi.push(q_wu);
        }
        let tail: &[&OrthonormalSubspace] = if q_qrot.rank() > 0 { &[&q_qrot] } else { &[] };
        OrthonormalSubspace::tiered_union("query_reader_forb", d, &hi, &[&q_wv], tail, max_total)
    }

    /// Role-asymmetric key-stamp forbidden basis:
    /// - High-priority (`10×` `bf16` polish): `W_{U,top}`
    /// - Mid-priority (`1×`): `W_V`
    /// - Tail-priority (`1×`, budgeted up to `3/4 * d`): `W_{K,rot}^{(copy_kv)}` (zero `W_{Q,*}` stacking!).
    pub fn build_key_stamp_forbidden_basis(
        &self,
        copy_heads: &[usize],
        w_u_top_basis: Option<&OrthonormalSubspace>,
    ) -> Result<OrthonormalSubspace, V2CompilerError> {
        let d = self.hidden_dim;
        let max_total = d.saturating_sub((d / 4).max(16)).max((d * 3 / 4).max(1));
        let q_wv = self.wv_subspace(d)?;

        let mut kv_heads = Vec::new();
        let grp = self.kv_group_size().max(1);
        for &h in copy_heads {
            let kv = h / grp;
            if !kv_heads.contains(&kv) {
                kv_heads.push(kv);
            }
        }
        let q_krot = if self.rotary_dim > 0 && !kv_heads.is_empty() {
            let n_rot = kv_heads.len() * self.rotary_dim;
            let mut rows = Vec::with_capacity(n_rot * d);
            for &kv in &kv_heads {
                let r0 = kv * self.head_dim;
                for i in 0..self.rotary_dim {
                    for (&w, &s) in self.w_k_proj.row(r0 + i).iter().zip(&self.input_norm_scale) {
                        rows.push(w * s);
                    }
                }
            }
            let mat = StateMatrix::try_new("gqa_krot", n_rot, d, rows)?;
            OrthonormalSubspace::from_row_space_svd("gqa_krot", &mat, 1e-4, n_rot)?
        } else {
            OrthonormalSubspace::empty(d)
        };

        let hi: Vec<&OrthonormalSubspace> = w_u_top_basis.into_iter().collect();
        let tail: &[&OrthonormalSubspace] = if q_krot.rank() > 0 { &[&q_krot] } else { &[] };
        OrthonormalSubspace::tiered_union("key_stamp_forb", d, &hi, &[&q_wv], tail, max_total)
    }

    #[must_use]
    pub fn pullback_query_passthrough(&self, head_idx: usize, delta_pass: &[f64]) -> Vec<f64> {
        debug_assert_eq!(delta_pass.len(), self.passthrough_dim());
        let d = self.hidden_dim;
        let r_start = head_idx * 2 * self.head_dim + self.rotary_dim;
        let mut out = vec![0.0; d];
        for (p_idx, &dp) in delta_pass.iter().enumerate() {
            if dp.abs() <= 1e-15 {
                continue;
            }
            let weight = dp * self.q_norm_scale[self.rotary_dim + p_idx];
            let q_row = self.w_q_proj.row(r_start + p_idx);
            for j in 0..d {
                out[j] += weight * q_row[j] * self.input_norm_scale[j];
            }
        }
        out
    }

    #[must_use]
    pub fn pullback_key_passthrough(&self, kv_head_idx: usize, delta_pass: &[f64]) -> Vec<f64> {
        debug_assert_eq!(delta_pass.len(), self.passthrough_dim());
        let d = self.hidden_dim;
        let r_start = kv_head_idx * self.head_dim + self.rotary_dim;
        let mut out = vec![0.0; d];
        for (p_idx, &dp) in delta_pass.iter().enumerate() {
            if dp.abs() <= 1e-15 {
                continue;
            }
            let weight = dp * self.k_norm_scale[self.rotary_dim + p_idx];
            let k_row = self.w_k_proj.row(r_start + p_idx);
            for j in 0..d {
                out[j] += weight * k_row[j] * self.input_norm_scale[j];
            }
        }
        out
    }

    #[must_use]
    pub fn pullback_head_gate(&self, head_idx: usize, cursor_h: &[f64]) -> Vec<f64> {
        let d = self.hidden_dim;
        let c_norm = rms_norm_slice(cursor_h, &self.input_norm_scale, 1e-6);
        let g_start = head_idx * 2 * self.head_dim + self.head_dim;
        let mut out = vec![0.0; d];
        for i in 0..self.head_dim {
            let g_row = self.w_q_proj.row(g_start + i);
            let raw = dot_f64(g_row, &c_norm);
            let sig = 1.0 / (1.0 + (-raw).exp());
            let dsig = sig * (1.0 - sig);
            for j in 0..d {
                out[j] += dsig * g_row[j] * self.input_norm_scale[j];
            }
        }
        out
    }

    /// Linearized RoPE-passthrough `QK` coupling on unit tangent directions.
    #[must_use]
    pub fn passthrough_qk_coupling(
        &self,
        copy_heads: &[usize],
        query_res: &[f64],
        key_res: &[f64],
    ) -> f64 {
        let q_in: Vec<f64> = query_res
            .iter()
            .zip(&self.input_norm_scale)
            .map(|(&x, &s)| x * s)
            .collect();
        let k_in: Vec<f64> = key_res
            .iter()
            .zip(&self.input_norm_scale)
            .map(|(&x, &s)| x * s)
            .collect();
        let grp = self.kv_group_size();
        let inv_sqrt_hd = 1.0 / (self.head_dim as f64).sqrt();
        let mut sum_logit = 0.0_f64;
        for &h in copy_heads {
            let kv_h = h / grp;
            let q_r0 = h * 2 * self.head_dim;
            let k_r0 = kv_h * self.head_dim;
            let mut dot_qk = 0.0_f64;
            for i in self.rotary_dim..self.head_dim {
                let q_i = self.q_norm_scale[i] * dot_f64(self.w_q_proj.row(q_r0 + i), &q_in);
                let k_i = self.k_norm_scale[i] * dot_f64(self.w_k_proj.row(k_r0 + i), &k_in);
                dot_qk += q_i * k_i;
            }
            sum_logit += dot_qk * inv_sqrt_hd;
        }
        sum_logit / (copy_heads.len().max(1) as f64)
    }

    /// Exact nonlinear RoPE-passthrough attention logit (`input_layernorm` + per-head `q_norm` / `k_norm`
    /// `1 / (rms(q_raw) * rms(k_raw))`) evaluated on actual residual vectors `query_h` and `key_h`.
    #[must_use]
    pub fn nonlinear_passthrough_qk_logit(
        &self,
        copy_heads: &[usize],
        query_h: &[f64],
        key_h: &[f64],
    ) -> f64 {
        let q_in = rms_norm_slice(query_h, &self.input_norm_scale, 1e-6);
        let k_in = rms_norm_slice(key_h, &self.input_norm_scale, 1e-6);
        let grp = self.kv_group_size().max(1);
        let inv_sqrt_hd = 1.0 / (self.head_dim as f64).sqrt();
        let mut sum_logit = 0.0_f64;
        for &h in copy_heads {
            let kv_h = h / grp;
            let q_r0 = h * 2 * self.head_dim;
            let k_r0 = kv_h * self.head_dim;
            let q_raw: Vec<f64> = (0..self.head_dim)
                .map(|i| dot_f64(self.w_q_proj.row(q_r0 + i), &q_in))
                .collect();
            let k_raw: Vec<f64> = (0..self.head_dim)
                .map(|i| dot_f64(self.w_k_proj.row(k_r0 + i), &k_in))
                .collect();
            let q_n = rms_norm_slice(&q_raw, &self.q_norm_scale, 1e-6);
            let k_n = rms_norm_slice(&k_raw, &self.k_norm_scale, 1e-6);
            let dot_pass: f64 = (self.rotary_dim..self.head_dim)
                .map(|i| q_n[i] * k_n[i])
                .sum();
            sum_logit += dot_pass * inv_sqrt_hd;
        }
        sum_logit / (copy_heads.len().max(1) as f64)
    }

    #[must_use]
    pub fn wv_linear_leakage_norm(&self, delta_h: &[f64]) -> f64 {
        let scaled: Vec<f64> = delta_h
            .iter()
            .zip(&self.input_norm_scale)
            .map(|(&x, &s)| x * s)
            .collect();
        let v_out: Vec<f64> = (0..self.w_v_proj.nrows())
            .map(|r| dot_f64(self.w_v_proj.row(r), &scaled))
            .collect();
        l2_norm(&v_out)
    }
}
