//! `16`-Bit Orthogonal `NoPE [64..256) ∩ ker(W_V ∪ W_U_top)` Associative Tag Codec (`discovery::gqa_bus::nope16`).
//!
//! Upgrades the 4-color `ASID` bus to a `65,536`-state `<table_hash_8b, col_type_4b, pk_fk_role_4b>`
//! bipolar Hadamard/SVD tag space inside the position-invariant `75%` RoPE pass-through highway.

use crate::discovery::gqa_bus::GqaPointerLayer;
use crate::error::V2CompilerError;
use crate::ir::synapse::NoPeTag16;
use crate::numerics::sod::quantize_and_polish_bf16_nullspace;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec};
use faer::Mat;
use half::bf16;

pub const NOPE16_BITS: usize = 16;

/// Precomputed `16`-rail orthonormal `NoPE` key-stamp & query-selector basis in `ker(W_V ∪ W_U_top)`.
#[derive(Debug, Clone)]
pub struct NoPe16Codebook {
    pub gqa_layer: usize,
    pub hidden_dim: usize,
    pub passthrough_dim: usize,
    pub key_rails: Vec<Vec<f64>>,
    pub query_rails: Vec<Vec<f64>>,
    pub passthrough_rails: Vec<Vec<f64>>,
    pub key_forbidden: OrthonormalSubspace,
    pub query_forbidden: OrthonormalSubspace,
}

impl NoPe16Codebook {
    pub fn synthesize(
        gqa: &GqaPointerLayer,
        copy_heads: &[usize],
        w_u_top_basis: Option<&OrthonormalSubspace>,
    ) -> Result<Self, V2CompilerError> {
        gqa.ensure_submerged_pointer_supported("NoPe16Codebook")?;
        let d = gqa.hidden_dim;
        let pass_d = gqa.passthrough_dim();
        if pass_d < NOPE16_BITS || copy_heads.is_empty() {
            return Err(V2CompilerError::InvalidConfig {
                context: "NoPe16Codebook::synthesize",
                reason: format!("requires passthrough_dim ({pass_d}) >= 16 and >= 1 copy_head"),
            });
        }
        for &h in copy_heads {
            if h >= gqa.num_q_heads {
                return Err(V2CompilerError::HeadOutOfRange { head: h, num_q_heads: gqa.num_q_heads });
            }
        }
        let key_forbidden = gqa.build_key_stamp_forbidden_basis(copy_heads, w_u_top_basis)?;
        let query_forbidden = gqa.build_query_reader_forbidden_basis(copy_heads, w_u_top_basis, true)?;

        let grp = gqa.kv_group_size().max(1);
        let mut kv_groups = Vec::new();
        for &h in copy_heads {
            let g = h / grp;
            if !kv_groups.contains(&g) { kv_groups.push(g); }
        }

        let mut joint_rows: Vec<Vec<f64>> = Vec::with_capacity(kv_groups.len() * pass_d);
        for &kv_h in &kv_groups {
            let r0 = kv_h * gqa.head_dim + gqa.rotary_dim;
            for p in 0..pass_d {
                let kn = gqa.k_norm_scale[gqa.rotary_dim + p];
                let k_row = gqa.w_k_proj.row(r0 + p);
                let raw: Vec<f64> = (0..d).map(|j| kn * k_row[j] * gqa.input_norm_scale[j]).collect();
                joint_rows.push(key_forbidden.project_out(&raw));
            }
        }
        let m_rows = joint_rows.len();
        let mat = Mat::<f64>::from_fn(m_rows, d, |r, c| joint_rows[r][c]);
        let svd = mat.thin_svd().map_err(|_| V2CompilerError::SvdConvergence {
            context: "NoPe16Codebook::synthesize",
        })?;
        let s_diag = svd.S().column_vector();
        let v = svd.V();
        let rank_avail = (0..v.ncols()).take_while(|&i| s_diag[i] > 1e-6 * s_diag[0].max(1e-12)).count();
        if rank_avail < NOPE16_BITS {
            return Err(V2CompilerError::InvalidConfig {
                context: "NoPe16Codebook::synthesize",
                reason: format!("insufficient submerged NoPE W_K rank ({rank_avail} < 16)"),
            });
        }

        let mut key_rails: Vec<Vec<f64>> = Vec::with_capacity(NOPE16_BITS);
        let mut query_rails: Vec<Vec<f64>> = Vec::with_capacity(NOPE16_BITS);
        let mut passthrough_rails: Vec<Vec<f64>> = Vec::with_capacity(NOPE16_BITS);
        let inv_heads = 1.0 / (copy_heads.len() as f64);
        for bit in 0..NOPE16_BITS {
            let mut k_col: Vec<f64> = (0..d).map(|j| v[(j, bit)]).collect();
            k_col = key_forbidden.project_out(&key_forbidden.project_out(&k_col));
            for prev in &key_rails {
                let ov = dot_f64(&k_col, prev);
                for (dst, &pv) in k_col.iter_mut().zip(prev) { *dst -= ov * pv; }
            }
            let unit_k = normalize_unit_vec(&k_col).ok_or_else(|| V2CompilerError::DegenerateProjectedTarget {
                rule: format!("nope16_key_rail_{bit}"), norm: l2_norm(&k_col),
            })?;

            let k_scaled: Vec<f64> = unit_k.iter().zip(&gqa.input_norm_scale).map(|(&x, &s)| x * s).collect();
            let mut q_raw = vec![0.0_f64; d];
            let mut pass_mean = vec![0.0_f64; pass_d];
            for &h in copy_heads {
                let kv_h = h / grp;
                let r0 = kv_h * gqa.head_dim + gqa.rotary_dim;
                let pass_sig: Vec<f64> = (0..pass_d)
                    .map(|p| dot_f64(gqa.w_k_proj.row(r0 + p), &k_scaled) * gqa.k_norm_scale[gqa.rotary_dim + p])
                    .collect();
                for (dst, &ps) in pass_mean.iter_mut().zip(&pass_sig) { *dst += inv_heads * ps; }
                let pb_q = gqa.pullback_query_passthrough(h, &pass_sig);
                for (dst, &qv) in q_raw.iter_mut().zip(&pb_q) { *dst += qv; }
            }
            let q_clean = query_forbidden.project_out(&query_forbidden.project_out(&q_raw));
            let unit_q = normalize_unit_vec(&q_clean).ok_or_else(|| V2CompilerError::DegenerateProjectedTarget {
                rule: format!("nope16_query_rail_{bit}"), norm: l2_norm(&q_clean),
            })?;
            key_rails.push(unit_k);
            query_rails.push(unit_q);
            passthrough_rails.push(pass_mean);
        }

        Ok(Self {
            gqa_layer: gqa.layer_idx,
            hidden_dim: d,
            passthrough_dim: pass_d,
            key_rails,
            query_rails,
            passthrough_rails,
            key_forbidden,
            query_forbidden,
        })
    }

    pub fn encode_key_stamp(&self, tag: NoPeTag16) -> Result<Vec<f64>, V2CompilerError> {
        let mut sum = vec![0.0_f64; self.hidden_dim];
        for bit in 0..NOPE16_BITS {
            let sign = tag.bit_sign(bit) * 0.25;
            for (dst, &kv) in sum.iter_mut().zip(&self.key_rails[bit]) { *dst += sign * kv; }
        }
        let clean = self.key_forbidden.project_out(&self.key_forbidden.project_out(&sum));
        normalize_unit_vec(&clean).ok_or_else(|| V2CompilerError::DegenerateProjectedTarget {
            rule: format!("nope16_key_{:04x}", tag.pack_u16()), norm: l2_norm(&clean),
        })
    }

    pub fn encode_query_selector(&self, tag: NoPeTag16) -> Result<Vec<f64>, V2CompilerError> {
        let mut sum = vec![0.0_f64; self.hidden_dim];
        for bit in 0..NOPE16_BITS {
            let sign = tag.bit_sign(bit) * 0.25;
            for (dst, &qv) in sum.iter_mut().zip(&self.query_rails[bit]) { *dst += sign * qv; }
        }
        let clean = self.query_forbidden.project_out(&self.query_forbidden.project_out(&sum));
        normalize_unit_vec(&clean).ok_or_else(|| V2CompilerError::DegenerateProjectedTarget {
            rule: format!("nope16_query_{:04x}", tag.pack_u16()), norm: l2_norm(&clean),
        })
    }

    pub fn encode_key_stamp_bf16(&self, tag: NoPeTag16) -> Result<Vec<bf16>, V2CompilerError> {
        let f64_vec = self.encode_key_stamp(tag)?;
        Ok(quantize_and_polish_bf16_nullspace(&f64_vec, Some(&self.key_forbidden), 6))
    }

    pub fn encode_passthrough_delta(&self, tag: NoPeTag16) -> Result<Vec<f64>, V2CompilerError> {
        let mut sum = vec![0.0_f64; self.passthrough_dim];
        for bit in 0..NOPE16_BITS {
            let sign = tag.bit_sign(bit) * 0.25;
            for (dst, &pv) in sum.iter_mut().zip(&self.passthrough_rails[bit]) {
                *dst += sign * pv;
            }
        }
        normalize_unit_vec(&sum).ok_or_else(|| V2CompilerError::DegenerateProjectedTarget {
            rule: format!("nope16_passthrough_{:04x}", tag.pack_u16()),
            norm: l2_norm(&sum),
        })
    }

    pub fn encode_query_selector_bf16(&self, tag: NoPeTag16) -> Result<Vec<bf16>, V2CompilerError> {
        let f64_vec = self.encode_query_selector(tag)?;
        Ok(quantize_and_polish_bf16_nullspace(&f64_vec, Some(&self.query_forbidden), 6))
    }
}
