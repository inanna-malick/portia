//! Submerged GQA Pointer Bus (`ker(W_V) ∩ ker(W_U_top)`), Role-Asymmetric Rotary & `mean(W_{Q,gate})`
//! Guards, & Factored 4-Axis Epistemic KV-Coloring Re-Exports (`discovery::gqa_bus`).

mod pullback;

pub use crate::discovery::epistemic::ops::IntoEpistemicProjection;
pub use crate::discovery::epistemic::{
    synthesize_epistemic_codebook, synthesize_epistemic_codebook_asymmetric, EpistemicAxis,
    EpistemicCodebook, EpistemicProjection, EpistemicWeights,
};
use crate::error::V2CompilerError;
use crate::ir::PointerActuation;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::StateMatrix;
use portia_core::QueryLayout;

/// Geometry of a single `Qwen3Attention` (`Plain`) or `Qwen3_5Attention` (`InterleavedOutputGate`) GQA sublayer ($\ell$).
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
    /// `(2 * num_q_heads * head_dim, hidden_dim)` on `InterleavedOutputGate` or
    /// `(num_q_heads * head_dim, hidden_dim)` on `Plain`.
    pub w_q_proj: StateMatrix,
    /// `(num_kv_heads * head_dim, hidden_dim)`.
    pub w_k_proj: StateMatrix,
    /// `(num_kv_heads * head_dim, hidden_dim)`.
    pub w_v_proj: StateMatrix,
}

impl GqaPointerLayer {
    /// Construct and validate an interleaved output-gated (`Qwen3.5`) GQA sublayer (`num_kv_heads > 0`,
    /// `num_q_heads >= num_kv_heads`, `num_q_heads % num_kv_heads == 0`, `head_dim > 0`,
    /// `rotary_dim <= head_dim`, and exact `(2 * num_q_heads * head_dim, hidden_dim)` /
    /// `(num_kv_heads * head_dim, hidden_dim)` shapes).
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        layer_idx: usize,
        hidden_dim: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        input_norm_scale: Vec<f64>,
        q_norm_scale: Vec<f64>,
        k_norm_scale: Vec<f64>,
        w_q_proj: StateMatrix,
        w_k_proj: StateMatrix,
        w_v_proj: StateMatrix,
    ) -> Result<Self, V2CompilerError> {
        Self::try_new_with_layout(
            layer_idx,
            hidden_dim,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            input_norm_scale,
            q_norm_scale,
            k_norm_scale,
            w_q_proj,
            w_k_proj,
            w_v_proj,
            QueryLayout::InterleavedOutputGate,
        )
    }

    /// Construct and validate a GQA sublayer under an explicit [`QueryLayout`] (`Plain` `Qwen3` vs
    /// `InterleavedOutputGate` `Qwen3.5`).
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_with_layout(
        layer_idx: usize,
        hidden_dim: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        input_norm_scale: Vec<f64>,
        q_norm_scale: Vec<f64>,
        k_norm_scale: Vec<f64>,
        w_q_proj: StateMatrix,
        w_k_proj: StateMatrix,
        w_v_proj: StateMatrix,
        query_layout: QueryLayout,
    ) -> Result<Self, V2CompilerError> {
        let layer = Self {
            layer_idx,
            hidden_dim,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            input_norm_scale,
            q_norm_scale,
            k_norm_scale,
            w_q_proj,
            w_k_proj,
            w_v_proj,
        };
        layer.validate_with_layout(query_layout)?;
        Ok(layer)
    }

    /// Resolve the physical [`QueryLayout`] from `w_q_proj` row shape (`Plain` `[h_q * d_h, d]` vs
    /// `InterleavedOutputGate` `[2 * h_q * d_h, d]`).
    #[inline]
    #[must_use]
    pub fn query_layout(&self) -> QueryLayout {
        if self.num_q_heads > 0
            && self.head_dim > 0
            && self.w_q_proj.nrows() == self.num_q_heads.saturating_mul(self.head_dim)
        {
            QueryLayout::Plain
        } else {
            QueryLayout::InterleavedOutputGate
        }
    }

    /// Validate head divisibility, norm lengths, finiteness, and `Q`/`K`/`V` projection shapes.
    pub fn validate(&self) -> Result<(), V2CompilerError> {
        self.validate_with_layout(self.query_layout())
    }

    fn validate_with_layout(&self, query_layout: QueryLayout) -> Result<(), V2CompilerError> {
        if self.hidden_dim == 0
            || self.head_dim == 0
            || self.num_kv_heads == 0
            || self.num_q_heads < self.num_kv_heads
            || !self.num_q_heads.is_multiple_of(self.num_kv_heads)
            || self.rotary_dim > self.head_dim
        {
            return Err(V2CompilerError::InvalidConfig {
                context: "GqaPointerLayer::try_new",
                reason: format!(
                    "invalid GQA head geometry at layer {}: d={}, q_heads={}, kv_heads={}, head_dim={}, rotary_dim={}",
                    self.layer_idx,
                    self.hidden_dim,
                    self.num_q_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    self.rotary_dim
                ),
            });
        }
        if self.input_norm_scale.len() != self.hidden_dim
            || self.q_norm_scale.len() != self.head_dim
            || self.k_norm_scale.len() != self.head_dim
        {
            return Err(V2CompilerError::InvalidConfig {
                context: "GqaPointerLayer::try_new",
                reason: format!(
                    "norm scale length mismatch at layer {}: input_norm={} (expected {}), q_norm={} / k_norm={} (expected {})",
                    self.layer_idx,
                    self.input_norm_scale.len(),
                    self.hidden_dim,
                    self.q_norm_scale.len(),
                    self.k_norm_scale.len(),
                    self.head_dim
                ),
            });
        }
        if self
            .input_norm_scale
            .iter()
            .chain(&self.q_norm_scale)
            .chain(&self.k_norm_scale)
            .any(|v| !v.is_finite())
        {
            return Err(V2CompilerError::NonFiniteValue {
                context: "GqaPointerLayer::norm_scale",
            });
        }
        let exp_q_rows = query_layout
            .expected_q_proj_rows(self.num_q_heads, self.head_dim)
            .ok_or_else(|| V2CompilerError::InvalidConfig {
                context: "GqaPointerLayer::try_new",
                reason: format!(
                    "q_proj row count overflow at layer {} (q_heads={}, head_dim={})",
                    self.layer_idx, self.num_q_heads, self.head_dim
                ),
            })?;
        let exp_kv_rows = self.num_kv_heads * self.head_dim;
        if self.w_q_proj.nrows() != exp_q_rows
            || self.w_q_proj.hidden_dim() != self.hidden_dim
            || self.w_k_proj.nrows() != exp_kv_rows
            || self.w_k_proj.hidden_dim() != self.hidden_dim
            || self.w_v_proj.nrows() != exp_kv_rows
            || self.w_v_proj.hidden_dim() != self.hidden_dim
        {
            return Err(V2CompilerError::InvalidConfig {
                context: "GqaPointerLayer::try_new",
                reason: format!(
                    "projection shape mismatch at layer {} ({:?}): q=({},{}) expected ({exp_q_rows},{}), k=({},{}), v=({},{}) expected ({exp_kv_rows},{})",
                    self.layer_idx,
                    query_layout,
                    self.w_q_proj.nrows(),
                    self.w_q_proj.hidden_dim(),
                    self.hidden_dim,
                    self.w_k_proj.nrows(),
                    self.w_k_proj.hidden_dim(),
                    self.w_v_proj.nrows(),
                    self.w_v_proj.hidden_dim(),
                    self.hidden_dim
                ),
            });
        }
        Ok(())
    }

    /// Reject submerged GQA pointer / epistemic bus actuation on `QueryLayout::Plain` (`Qwen3`) or
    /// when `passthrough_dim() == 0` (`rotary_dim == head_dim`).
    pub fn ensure_submerged_pointer_supported(&self, organ: &str) -> Result<(), V2CompilerError> {
        self.validate()?;
        if self.query_layout() == QueryLayout::Plain {
            return Err(V2CompilerError::UnsupportedTopologyOrgan {
                organ: organ.to_string(),
                model_family: format!("layer_{}_plain_gqa", self.layer_idx),
                reason: format!(
                    "GQA layer {} uses QueryLayout::Plain without an interleaved output gate",
                    self.layer_idx
                ),
            });
        }
        if self.passthrough_dim() == 0 {
            return Err(V2CompilerError::UnsupportedTopologyOrgan {
                organ: organ.to_string(),
                model_family: format!("layer_{}_full_rope_gqa", self.layer_idx),
                reason: format!(
                    "GQA layer {} has passthrough_rotary_dim == 0 (rotary_dim == head_dim == {})",
                    self.layer_idx, self.head_dim
                ),
            });
        }
        Ok(())
    }

    /// Validate that `self` supports submerged pointer actuation (`InterleavedOutputGate` and
    /// `passthrough_dim() > 0`) and that `actuation` head/dimension bounds match `self`.
    pub fn validate_pointer_actuation(
        &self,
        actuation: &PointerActuation,
    ) -> Result<(), V2CompilerError> {
        self.ensure_submerged_pointer_supported("SubmergedPointer")?;
        actuation.validate_for(self.num_q_heads, self.passthrough_dim())
    }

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
        self.validate()?;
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
        let layout = self.query_layout();
        let max_total = d.saturating_sub((d / 4).max(16)).max((d * 3 / 4).max(1));
        let q_wv = self.wv_subspace(d)?;

        let q_gate_mean = if guard_head_gates
            && layout.has_output_gate()
            && !copy_heads.is_empty()
            && self.head_dim > 0
        {
            let inv_hd = 1.0 / (self.head_dim as f64);
            let mut rows = Vec::with_capacity(copy_heads.len() * d);
            for &h in copy_heads {
                let Some(g_start) = layout.head_gate_row_offset(h, self.head_dim) else {
                    continue;
                };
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
                let r0 = layout.head_query_row_offset(h, self.head_dim);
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
}

#[cfg(test)]
mod tests {
    use super::GqaPointerLayer;
    use crate::error::V2CompilerError;
    use crate::ir::{NonEmptyHeads, PointerActuation};
    use crate::numerics::StateMatrix;
    use portia_core::QueryLayout;

    #[test]
    fn gqa_pointer_layer_try_new_enforces_kv_head_divisibility_and_shapes() {
        let d = 16usize;
        let hd = 4usize;
        let mk = |rows: usize| StateMatrix::from_rows("m", &vec![vec![0.1; d]; rows]).unwrap();

        let ok = GqaPointerLayer::try_new(
            15,
            d,
            4,
            2,
            hd,
            2,
            vec![1.0; d],
            vec![1.0; hd],
            vec![1.0; hd],
            mk(2 * 4 * hd),
            mk(2 * hd),
            mk(2 * hd),
        )
        .expect("divisible GQA head geometry must succeed");
        assert_eq!(ok.kv_group_size(), 2);
        assert_eq!(ok.query_layout(), QueryLayout::InterleavedOutputGate);

        assert!(GqaPointerLayer::try_new(
            15,
            d,
            4,
            0,
            hd,
            2,
            vec![1.0; d],
            vec![1.0; hd],
            vec![1.0; hd],
            mk(2 * 4 * hd),
            mk(hd),
            mk(hd),
        )
        .is_err());

        assert!(GqaPointerLayer::try_new(
            15,
            d,
            3,
            2,
            hd,
            2,
            vec![1.0; d],
            vec![1.0; hd],
            vec![1.0; hd],
            mk(2 * 3 * hd),
            mk(2 * hd),
            mk(2 * hd),
        )
        .is_err());
    }

    #[test]
    fn gqa_pointer_layer_try_new_with_layout_accepts_plain_and_rejects_pointer_actuation() {
        let d = 16usize;
        let hd = 4usize;
        let mk = |rows: usize| StateMatrix::from_rows("m", &vec![vec![0.1; d]; rows]).unwrap();

        let plain = GqaPointerLayer::try_new_with_layout(
            7,
            d,
            4,
            2,
            hd,
            2,
            vec![1.0; d],
            vec![1.0; hd],
            vec![1.0; hd],
            mk(4 * hd),
            mk(2 * hd),
            mk(2 * hd),
            QueryLayout::Plain,
        )
        .expect("Plain Qwen3 GQA shape must succeed under try_new_with_layout");
        assert_eq!(plain.query_layout(), QueryLayout::Plain);

        let act = PointerActuation::GazePull {
            symbolic_copy_heads: NonEmptyHeads::try_new([0]).unwrap(),
            passthrough_delta: vec![1.0, 0.0],
        };
        assert!(matches!(
            plain.validate_pointer_actuation(&act),
            Err(V2CompilerError::UnsupportedTopologyOrgan { .. })
        ));

        let full_rope = GqaPointerLayer::try_new(
            7,
            d,
            4,
            2,
            hd,
            hd,
            vec![1.0; d],
            vec![1.0; hd],
            vec![1.0; hd],
            mk(2 * 4 * hd),
            mk(2 * hd),
            mk(2 * hd),
        )
        .unwrap();
        assert_eq!(full_rope.passthrough_dim(), 0);
        assert!(matches!(
            full_rope.validate_pointer_actuation(&act),
            Err(V2CompilerError::UnsupportedTopologyOrgan { .. })
        ));
    }
}
