//! QK routing direction resolution for upstream MLP layers (`cartridge_compile::input_specs`).

use crate::numerics::{effective_rmsnorm_scale, l2_norm, normalize_unit_vec};
use anyhow::{bail, Result};
use portia_core::RmsNormWeightConvention;
use serde::{Deserialize, Serialize};

/// Pre-attention QK routing direction vectors (`SET` and `WHERE`) for an upstream MLP layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct QkLayerVectorsSpec {
    #[serde(default, alias = "set_vector", alias = "v_dir_set", alias = "set")]
    pub v_set: Vec<f64>,
    #[serde(
        default,
        alias = "where_vector",
        alias = "v_dir_where",
        alias = "where"
    )]
    pub v_where: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v_pos_gate: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v_neg_gate: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v_qk_set: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v_qk_where: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub w_q: Option<Vec<Vec<f64>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub w_k: Option<Vec<Vec<f64>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub w_v: Option<Vec<Vec<f64>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_q_heads: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_kv_heads: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_dim: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotary_dim: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q_norm_weight: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_norm_weight: Option<Vec<f64>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "input_layernorm_weight"
    )]
    pub ln_gamma: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rmsnorm_convention: Option<RmsNormWeightConvention>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_set: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_where: Option<Vec<f64>>,
}

impl QkLayerVectorsSpec {
    pub fn resolve_directions(&self, d: usize) -> Result<(Vec<f64>, Vec<f64>)> {
        self.resolve_directions_with_convention(d, self.rmsnorm_convention.unwrap_or_default())
    }

    pub fn resolve_directions_with_convention(
        &self,
        d: usize,
        fallback_convention: RmsNormWeightConvention,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        if self.v_set.len() == d && self.v_where.len() == d {
            return Ok((self.v_set.clone(), self.v_where.clone()));
        }
        if let (Some(pg), Some(ng), Some(qs), Some(qw)) = (
            &self.v_pos_gate,
            &self.v_neg_gate,
            &self.v_qk_set,
            &self.v_qk_where,
        ) {
            if pg.len() == d && ng.len() == d && qs.len() == d && qw.len() == d {
                let diff: Vec<f64> = pg.iter().zip(ng).map(|(a, b)| a - b).collect();
                let gc_n = l2_norm(&diff).max(1e-12);
                let qs_n = l2_norm(qs).max(1e-12);
                let qw_n = l2_norm(qw).max(1e-12);
                let vs_raw: Vec<f64> = (0..d)
                    .map(|i| 0.55 * (diff[i] / gc_n) + 0.45 * (qs[i] / qs_n))
                    .collect();
                let vw_raw: Vec<f64> = (0..d)
                    .map(|i| 0.55 * (diff[i] / gc_n) + 0.45 * (qw[i] / qw_n))
                    .collect();
                let vs_n = l2_norm(&vs_raw).max(1e-12);
                let vw_n = l2_norm(&vw_raw).max(1e-12);
                return Ok((
                    vs_raw.into_iter().map(|x| x / vs_n).collect(),
                    vw_raw.into_iter().map(|x| x / vw_n).collect(),
                ));
            }
        }
        if let (Some(wq), Some(wk), Some(gamma), Some(ks), Some(kw)) = (
            &self.w_q,
            &self.w_k,
            &self.ln_gamma,
            &self.k_set,
            &self.k_where,
        ) {
            if !wq.is_empty() && !wk.is_empty() && gamma.len() == d {
                let conv = self.rmsnorm_convention.unwrap_or(fallback_convention);
                let eff_gamma = effective_rmsnorm_scale(conv, gamma);
                let proj = |vec_h: &[f64]| -> Vec<f64> {
                    let mut raw = vec![0.0; d];
                    if vec_h.len() == wk.len() {
                        for (r, row) in wk.iter().enumerate() {
                            for (c, &w) in row.iter().take(d).enumerate() {
                                raw[c] += w * vec_h[r];
                            }
                        }
                    }
                    if vec_h.len() == wq.len() {
                        for (r, row) in wq.iter().enumerate() {
                            for (c, &w) in row.iter().take(d).enumerate() {
                                raw[c] += w * vec_h[r];
                            }
                        }
                    }
                    let scaled: Vec<f64> = raw
                        .iter()
                        .zip(&eff_gamma)
                        .map(|(&v, &s)| v * s)
                        .collect();
                    let nrm = l2_norm(&scaled).max(1e-12);
                    scaled.into_iter().map(|x| x / nrm).collect()
                };
                return Ok((proj(ks), proj(kw)));
            }
        }
        bail!("QkLayerVectorsSpec missing valid direction vectors of length {d}")
    }

    pub fn resolve_combined_direction(&self, pre_mlp_layer: usize, d: usize) -> Result<Vec<f64>> {
        self.resolve_combined_direction_with_convention(
            pre_mlp_layer,
            d,
            self.rmsnorm_convention.unwrap_or_default(),
        )
    }

    pub fn resolve_combined_direction_with_convention(
        &self,
        pre_mlp_layer: usize,
        d: usize,
        fallback_convention: RmsNormWeightConvention,
    ) -> Result<Vec<f64>> {
        let (v_set, v_where) = self.resolve_directions_with_convention(d, fallback_convention)?;
        let sum: Vec<f64> = v_set.iter().zip(&v_where).map(|(a, b)| a + b).collect();
        normalize_unit_vec(&sum)
            .or_else(|| normalize_unit_vec(&v_set))
            .ok_or_else(|| anyhow::anyhow!("degenerate QK direction at L{pre_mlp_layer}"))
    }
}
