//! Downstream (`L_total - 1`) MLP anti-echo slice (`compile::input_specs`).

use anyhow::{bail, Result};
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::StateMatrix;
use serde::{Deserialize, Serialize};

fn default_top_k_anti_echo() -> usize {
    16
}

/// Compact downstream (`L_total - 1`) MLP anti-echo slice extracted from the loaded checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DownstreamMlpAntiEchoSpec {
    pub w_gate: Vec<Vec<f64>>,
    pub w_up: Vec<Vec<f64>>,
    pub w_down: Vec<Vec<f64>>,
    pub post_attn_norm_weight: Vec<f64>,
    #[serde(default = "default_top_k_anti_echo")]
    pub top_k_anti_echo_neurons: usize,
}

impl DownstreamMlpAntiEchoSpec {
    pub fn build_anti_echo_subspace(
        &self,
        d: usize,
        u_promote_mean: &[f64],
        u_suppress_mean: &[f64],
    ) -> Result<Option<OrthonormalSubspace>> {
        let m = self.w_gate.len();
        if m == 0 || self.w_up.len() != m || self.w_down.len() != d {
            bail!(
                "DownstreamMlpAntiEchoSpec shape mismatch: gate_rows={m}, up_rows={}, down_rows={}, d={d}",
                self.w_up.len(),
                self.w_down.len()
            );
        }
        if self.post_attn_norm_weight.len() != d {
            bail!("DownstreamMlpAntiEchoSpec post_attn_norm_weight length mismatch");
        }
        let oppose: Vec<f64> = u_suppress_mean
            .iter()
            .zip(u_promote_mean)
            .map(|(s, p)| s - p)
            .collect();
        let mut scored: Vec<(usize, f64)> = Vec::new();
        for j in 0..m {
            let mut s = 0.0;
            for (r, (&opp, row)) in oppose.iter().zip(&self.w_down).enumerate() {
                if row.len() != m {
                    bail!("DownstreamMlpAntiEchoSpec w_down row {r} len != {m}");
                }
                s += opp * row[j];
            }
            if s > 0.0 && s.is_finite() {
                scored.push((j, s));
            }
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(self.top_k_anti_echo_neurons.max(1));
        if scored.is_empty() {
            return Ok(None);
        }

        let mut rows = Vec::with_capacity(2 * scored.len());
        for &(j, _) in &scored {
            if self.w_gate[j].len() != d || self.w_up[j].len() != d {
                bail!("DownstreamMlpAntiEchoSpec gate/up row {j} len != {d}");
            }
            let g_scaled: Vec<f64> = (0..d)
                .map(|c| self.w_gate[j][c] * (1.0 + self.post_attn_norm_weight[c]))
                .collect();
            let u_scaled: Vec<f64> = (0..d)
                .map(|c| self.w_up[j][c] * (1.0 + self.post_attn_norm_weight[c]))
                .collect();
            rows.push(g_scaled);
            rows.push(u_scaled);
        }
        let mat = StateMatrix::from_rows("anti_echo_rows", &rows)?;
        Ok(Some(OrthonormalSubspace::from_row_space_svd(
            "anti_echo_basis",
            &mat,
            1e-9,
            d.saturating_sub(1).max(1),
        )?))
    }
}
