//! Factored 4-Axis Submerged Epistemic KV-Coloring Codebook (`discovery::epistemic_codebook`).
//!
//! Carves 4 mutually orthogonal blocks inside `[rotary_dim .. head_dim)` with role-asymmetric
//! key (`ker(W_V ∪ W_U ∪ W_{K,rot})`) and query (`ker(W_V ∪ W_U ∪ mean(W_{Q,gate}) ∪ W_{Q,rot})`)
//! nullspace guarantees.

pub use portia_arch::wire::audit::{axes as types, ops};


pub use self::types::{EpistemicAxis, EpistemicProjection, EpistemicWeights};

pub mod stance;

use crate::discovery::gqa_bus::GqaPointerLayer;
use crate::error::V2CompilerError;
use crate::ir::NonEmptyHeads;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{l2_norm, normalize_unit_vec};
use faer::prelude::Solve;
use faer::Mat;
use serde::{Deserialize, Serialize};

/// Paired 4-axis write-key (`W_K`) & biorthogonal read-query (`W_Q`) epistemic codebook.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpistemicCodebook {
    pub gqa_layer: usize,
    pub axis_head_blocks: [Vec<f64>; 4],
    pub axis_write_key_tags: [Vec<f64>; 4],
    axis_read_basis: [Vec<f64>; 4],
    pub matched_qk_gain: [f64; 4],
    pub max_cross_axis_crosstalk: f64,
    pub max_wv_leakage: f64,
}

impl EpistemicCodebook {
    #[inline]
    #[must_use]
    pub fn write_key_tag(&self, axis: EpistemicAxis) -> &[f64] {
        &self.axis_write_key_tags[axis.index()]
    }

    #[must_use]
    pub fn min_matched_qk_gain_for<'a>(
        &self,
        axes: impl IntoIterator<Item = &'a EpistemicAxis>,
    ) -> f64 {
        let min_g = axes
            .into_iter()
            .map(|ax| self.matched_qk_gain[ax.index()])
            .fold(f64::INFINITY, f64::min);
        if min_g.is_finite() { min_g } else { 0.0 }
    }

    /// Project a validated [`EpistemicProjection`] into a unit query vector inside `query_forbidden^⊥`.
    pub fn project_read_query(
        &self,
        gqa: &GqaPointerLayer,
        copy_heads: &NonEmptyHeads,
        projection: &EpistemicProjection,
        query_forbidden: &OrthonormalSubspace,
    ) -> Result<Vec<f64>, V2CompilerError> {
        gqa.ensure_submerged_pointer_supported("EpistemicRead")?;
        copy_heads.validate_for(gqa.num_q_heads)?;
        projection.validate()?;
        let mut raw_q = vec![0.0_f64; gqa.hidden_dim];
        for (axis, weight) in projection.iter() {
            let basis_q = &self.axis_read_basis[axis.index()];
            for (dst, &src) in raw_q.iter_mut().zip(basis_q) {
                *dst += weight * src;
            }
        }
        let submerged_q = query_forbidden.project_out(&raw_q);
        normalize_unit_vec(&submerged_q).ok_or_else(|| V2CompilerError::DegenerateProjectedTarget {
            rule: "epistemic_read_query".to_string(),
            norm: l2_norm(&submerged_q),
        })
    }
}

/// Synthesize a 4-axis [`EpistemicCodebook`] with symmetric `submerged_forbidden` on keys and queries.
pub fn synthesize_epistemic_codebook(
    gqa: &GqaPointerLayer,
    copy_heads: &NonEmptyHeads,
    submerged_forbidden: &OrthonormalSubspace,
) -> Result<EpistemicCodebook, V2CompilerError> {
    synthesize_epistemic_codebook_asymmetric(
        gqa,
        copy_heads,
        submerged_forbidden,
        submerged_forbidden,
    )
}

/// Synthesize a 4-axis [`EpistemicCodebook`] with role-asymmetric `key_forbidden` and `query_forbidden`.
pub fn synthesize_epistemic_codebook_asymmetric(
    gqa: &GqaPointerLayer,
    copy_heads: &NonEmptyHeads,
    key_forbidden: &OrthonormalSubspace,
    query_forbidden: &OrthonormalSubspace,
) -> Result<EpistemicCodebook, V2CompilerError> {
    gqa.ensure_submerged_pointer_supported("EpistemicCodebook")?;
    copy_heads.validate_for(gqa.num_q_heads)?;
    let pass_d = gqa.passthrough_dim();
    if pass_d < 8 {
        return Err(V2CompilerError::InvalidConfig {
            context: "synthesize_epistemic_codebook",
            reason: format!("requires passthrough_dim >= 8, got {pass_d}"),
        });
    }

    let block_w = (pass_d / 8).max(2);
    let base_idx = pass_d - 4 * block_w;
    let mut head_blocks: Vec<Vec<f64>> = Vec::with_capacity(4);
    for a in 0..4 {
        let mut t = vec![0.0_f64; pass_d];
        let val = 1.0 / (block_w as f64).sqrt();
        for k in 0..block_w {
            t[base_idx + a * block_w + k] = val;
        }
        head_blocks.push(t);
    }

    let mut write_tags: Vec<Vec<f64>> = Vec::with_capacity(4);
    let mut raw_q_units: Vec<Vec<f64>> = Vec::with_capacity(4);
    let mut max_wv_leak = 0.0_f64;

    for (a, block) in head_blocks.iter().enumerate() {
        let mut raw_k = vec![0.0_f64; gqa.hidden_dim];
        let mut seen_kv = Vec::new();
        for &h in copy_heads.as_slice() {
            let kv_h = h / gqa.kv_group_size();
            if !seen_kv.contains(&kv_h) {
                seen_kv.push(kv_h);
                let pb = gqa.pullback_key_passthrough(kv_h, block);
                for (dst, &src) in raw_k.iter_mut().zip(&pb) {
                    *dst += src;
                }
            }
        }
        let sub_k = key_forbidden.project_out(&raw_k);
        let unit_k = normalize_unit_vec(&sub_k).ok_or_else(|| {
            V2CompilerError::DegenerateProjectedTarget {
                rule: format!("epistemic_write_{}", EpistemicAxis::ALL[a]),
                norm: l2_norm(&sub_k),
            }
        })?;
        max_wv_leak = max_wv_leak.max(gqa.wv_linear_leakage_norm(&unit_k));
        write_tags.push(unit_k);

        let mut raw_q = vec![0.0_f64; gqa.hidden_dim];
        for &h in copy_heads.as_slice() {
            let pb = gqa.pullback_query_passthrough(h, block);
            for (dst, &src) in raw_q.iter_mut().zip(&pb) {
                *dst += src;
            }
        }
        let sub_q = query_forbidden.project_out(&raw_q);
        let unit_q = normalize_unit_vec(&sub_q).ok_or_else(|| {
            V2CompilerError::DegenerateProjectedTarget {
                rule: format!("epistemic_read_{}", EpistemicAxis::ALL[a]),
                norm: l2_norm(&sub_q),
            }
        })?;
        raw_q_units.push(unit_q);
    }

    let c_mat = Mat::from_fn(4, 4, |b, m| {
        gqa.passthrough_qk_coupling(copy_heads.as_slice(), &raw_q_units[m], &write_tags[b])
    });
    let svd = c_mat
        .thin_svd()
        .map_err(|_| V2CompilerError::SvdConvergence {
            context: "synthesize_epistemic_codebook",
        })?;
    let min_sv = (0..4)
        .map(|i| svd.S().column_vector()[i])
        .fold(f64::INFINITY, f64::min);
    let mut read_basis: Vec<Vec<f64>> = Vec::with_capacity(4);
    for a in 0..4 {
        let vec_q = if min_sv > 1e-6 {
            let rhs = Mat::from_fn(4, 1, |r, _| if r == a { 1.0 } else { 0.0 });
            let coeffs = svd.solve(&rhs);
            let mut comb = vec![0.0_f64; gqa.hidden_dim];
            for m in 0..4 {
                let c = coeffs[(m, 0)];
                for (dst, &src) in comb.iter_mut().zip(&raw_q_units[m]) {
                    *dst += c * src;
                }
            }
            query_forbidden.project_out(&comb)
        } else {
            raw_q_units[a].clone()
        };
        let unit_read = normalize_unit_vec(&vec_q).ok_or_else(|| {
            V2CompilerError::DegenerateProjectedTarget {
                rule: format!("epistemic_biorth_read_{}", EpistemicAxis::ALL[a]),
                norm: l2_norm(&vec_q),
            }
        })?;
        max_wv_leak = max_wv_leak.max(gqa.wv_linear_leakage_norm(&unit_read));
        read_basis.push(unit_read);
    }

    let mut matched_qk_gain = [0.0_f64; 4];
    let mut max_crosstalk = 0.0_f64;
    for (a, read_vec) in read_basis.iter().enumerate() {
        for (b, write_vec) in write_tags.iter().enumerate() {
            let g = gqa.passthrough_qk_coupling(copy_heads.as_slice(), read_vec, write_vec);
            if a == b {
                matched_qk_gain[a] = g;
            } else {
                max_crosstalk = max_crosstalk.max(g.abs());
            }
        }
    }

    Ok(EpistemicCodebook {
        gqa_layer: gqa.layer_idx,
        axis_head_blocks: head_blocks.try_into().expect("4 blocks"),
        axis_write_key_tags: write_tags.try_into().expect("4 write tags"),
        axis_read_basis: read_basis.try_into().expect("4 read basis"),
        matched_qk_gain,
        max_cross_axis_crosstalk: max_crosstalk,
        max_wv_leakage: max_wv_leak,
    })
}
