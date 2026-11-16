//! GQA query/key/gate linear pullbacks and nonlinear RoPE-passthrough `QK` coupling metrics.

use crate::discovery::gqa_bus::GqaPointerLayer;
use crate::numerics::{dot_f64, l2_norm, rms_norm_slice};

impl GqaPointerLayer {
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
