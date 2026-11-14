//! Isometric 2-Slot `SO(d)` `DeltaNetControl` Solvers: `DecayScrub` & `WriteShield`
//! ($\beta_t \to 0$ with post-`bf16` nullspace polish and `RMSNorm`-exact [`DeltaNetControlAudit`]) (`solvers::deltanet_control`).

use crate::error::V2CompilerError;
use crate::numerics::sod::ChordalAngleRad;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec, rms_norm_slice, StateMatrix};
use crate::solvers::clarabel_ternary::{
    compile_coupled_ternary_pair, CompiledTernaryPair, CursorPolarity,
};
use crate::solvers::deltanet_scrub::{
    audit_decay_scrub_post_bf16, compile_deltanet_head_partition_scrubber, DeltaNetGateLayer,
};
use crate::solvers::V2SolverConfig;
use serde::{Deserialize, Serialize};

/// Realized post-`bf16` physical telemetry for a lowered `Organ::DeltaNetControl` leaf.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DeltaNetControlAuditKind {
    DecayScrub {
        min_flush_head_da: f64,
        max_lock_head_da: f64,
        max_beta_crosstalk: f64,
    },
    WriteShield {
        max_shield_head_db: f64,
        max_alpha_crosstalk: f64,
        max_unshielded_beta_crosstalk: f64,
    },
}

fn default_true() -> bool {
    true
}

/// Receipt audit emitted per lowered `Organ::DeltaNetControl` leaf (evaluated on post-`bf16` weights).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeltaNetControlAudit {
    pub leaf_label: String,
    pub upstream_mlp_layer: usize,
    pub target_deltanet_layer: usize,
    pub wu_leakage_norm: f64,
    pub detail: DeltaNetControlAuditKind,
    #[serde(default = "default_true")]
    pub passed: bool,
}

impl DeltaNetControlAudit {
    /// Verify that the raw post-`bf16` `DeltaNet` gate shifts and crosstalk bounds hold.
    #[must_use]
    pub fn check_passed(&self) -> bool {
        if !self.wu_leakage_norm.is_finite() || self.wu_leakage_norm >= 0.05 {
            return false;
        }
        match &self.detail {
            DeltaNetControlAuditKind::DecayScrub {
                min_flush_head_da,
                max_lock_head_da,
                max_beta_crosstalk,
            } => {
                min_flush_head_da.is_finite()
                    && *min_flush_head_da > 0.0
                    && max_lock_head_da.is_finite()
                    && *max_lock_head_da <= 0.0
                    && max_beta_crosstalk.is_finite()
                    && *max_beta_crosstalk < 0.25
            }
            DeltaNetControlAuditKind::WriteShield {
                max_shield_head_db,
                max_alpha_crosstalk,
                max_unshielded_beta_crosstalk,
            } => {
                max_shield_head_db.is_finite()
                    && *max_shield_head_db < 0.0
                    && max_alpha_crosstalk.is_finite()
                    && *max_alpha_crosstalk < 0.25
                    && max_unshielded_beta_crosstalk.is_finite()
                    && *max_unshielded_beta_crosstalk < 0.25
            }
        }
    }

    #[must_use]
    pub fn with_verdict(mut self) -> Self {
        self.passed = self.check_passed();
        self
    }
}

#[derive(Debug, Clone)]
pub struct CompiledDeltaNetControlPair {
    pub pair: CompiledTernaryPair,
    pub target_hat: Vec<f64>,
    pub audit: DeltaNetControlAudit,
}

/// Synthesize the unit tangent generator and tiered forbidden subspace for `WriteShield`.
pub fn synthesize_write_shield_generator(
    leaf_label: &str,
    deltanet: &DeltaNetGateLayer,
    shield_heads: &[usize],
    w_u_top_basis: Option<&OrthonormalSubspace>,
) -> Result<(Vec<f64>, OrthonormalSubspace), V2CompilerError> {
    let d = deltanet.hidden_dim;
    let h_total = deltanet.num_heads;
    if shield_heads.is_empty() {
        return Err(V2CompilerError::InvalidConfig {
            context: "synthesize_write_shield_generator",
            reason: "requires >= 1 shield_head".to_string(),
        });
    }
    for &h in shield_heads {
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
        for (&wa, &s) in deltanet
            .w_a_proj
            .row(h)
            .iter()
            .zip(&deltanet.input_norm_scale)
        {
            forb_rows.push(wa * s);
        }
        n_forb += 1;
        if !shield_heads.contains(&h) {
            for (&wb, &s) in deltanet
                .w_b_proj
                .row(h)
                .iter()
                .zip(&deltanet.input_norm_scale)
            {
                forb_rows.push(wb * s);
            }
            n_forb += 1;
        }
    }
    let forb_mat = StateMatrix::try_new("write_shield_forb", n_forb, d, forb_rows)?;
    let q_gates =
        OrthonormalSubspace::from_row_space_svd("write_shield_a", &forb_mat, 1e-8, n_forb)?;
    let q_wz = deltanet.wz_subspace()?;
    let mut hi: Vec<&OrthonormalSubspace> = vec![&q_gates];
    if let Some(q_wu) = w_u_top_basis {
        hi.push(q_wu);
    }
    let mid: &[&OrthonormalSubspace] = if q_wz.rank() > 0 { &[&q_wz] } else { &[] };
    let max_rank = d.saturating_sub(16).max((d * 3 / 4).max(1));
    let q_forb = OrthonormalSubspace::tiered_union("write_shield_forb", d, &hi, mid, &[], max_rank)?;

    let mut raw_dir = vec![0.0_f64; d];
    for &h in shield_heads {
        for (j, (&wb, &s)) in deltanet
            .w_b_proj
            .row(h)
            .iter()
            .zip(&deltanet.input_norm_scale)
            .enumerate()
        {
            raw_dir[j] -= wb * s;
        }
    }
    let clean_dir = q_forb.project_out(&raw_dir);
    let unit_dir =
        normalize_unit_vec(&clean_dir).ok_or_else(|| V2CompilerError::DegenerateProjectedTarget {
            rule: leaf_label.to_string(),
            norm: l2_norm(&clean_dir),
        })?;
    Ok((unit_dir, q_forb))
}

/// Evaluate post-`bf16`, `rms_norm_slice`-exact `WriteShield` telemetry across `pos_residuals`.
#[allow(clippy::too_many_arguments)]
pub fn audit_write_shield_post_bf16(
    leaf_label: &str,
    upstream_mlp_layer: usize,
    deltanet: &DeltaNetGateLayer,
    shield_heads: &[usize],
    pair: &CompiledTernaryPair,
    on_cursor_pre_mlp: &StateMatrix,
    polarities: &[CursorPolarity],
    pos_residuals: &StateMatrix,
    w_u_top_basis: Option<&OrthonormalSubspace>,
) -> DeltaNetControlAudit {
    let n_rows = on_cursor_pre_mlp.nrows().min(pos_residuals.nrows());
    let mut sum_shield_db = vec![0.0_f64; shield_heads.len()];
    let mut max_alpha_xtalk = 0.0_f64;
    let mut max_unshielded_b_xtalk = 0.0_f64;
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

        for (idx, &h) in shield_heads.iter().enumerate() {
            sum_shield_db[idx] +=
                sign * (dot_f64(deltanet.w_b_proj.row(h), &x1) - dot_f64(deltanet.w_b_proj.row(h), &x0));
        }
        for h in 0..deltanet.num_heads {
            let da = (dot_f64(deltanet.w_a_proj.row(h), &x1) - dot_f64(deltanet.w_a_proj.row(h), &x0)).abs();
            max_alpha_xtalk = max_alpha_xtalk.max(da);
            if !shield_heads.contains(&h) {
                let db = (dot_f64(deltanet.w_b_proj.row(h), &x1)
                    - dot_f64(deltanet.w_b_proj.row(h), &x0))
                .abs();
                max_unshielded_b_xtalk = max_unshielded_b_xtalk.max(db);
            }
        }
    }

    let denom = (active_cnt.max(1)) as f64;
    let max_shield_head_db = sum_shield_db
        .into_iter()
        .map(|s| s / denom)
        .fold(f64::NEG_INFINITY, f64::max);
    let wu_leakage_norm = w_u_top_basis.map_or(0.0, |q| {
        let wr: Vec<f64> = pair.radial_slot.w_down.iter().map(|b| b.to_f64()).collect();
        let wt: Vec<f64> = pair.tangential_slot.w_down.iter().map(|b| b.to_f64()).collect();
        q.leakage_norm(&wr).max(q.leakage_norm(&wt))
    });

    DeltaNetControlAudit {
        leaf_label: leaf_label.to_string(),
        upstream_mlp_layer,
        target_deltanet_layer: deltanet.layer_idx,
        wu_leakage_norm,
        detail: DeltaNetControlAuditKind::WriteShield {
            max_shield_head_db,
            max_alpha_crosstalk: max_alpha_xtalk,
            max_unshielded_beta_crosstalk: max_unshielded_b_xtalk,
        },
        passed: true,
    }
    .with_verdict()
}

/// Compile a 2-slot `SO(d)` `DecayScrub` pair and wrap its post-`bf16` [`DeltaNetControlAudit`].
#[allow(clippy::too_many_arguments)]
pub fn compile_deltanet_decay_scrub(
    leaf_label: &str,
    upstream_mlp_layer: usize,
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
) -> Result<CompiledDeltaNetControlPair, V2CompilerError> {
    let scrubbed = compile_deltanet_head_partition_scrubber(
        leaf_label, radial_slot_offset, tangential_slot_offset, deltanet, flush_heads, lock_heads,
        angle, on_cursor_pre_mlp, polarities, pos_residuals, off_cursor_pre_mlp, q_preserve_gate,
        w_u_top_basis, config,
    )?;
    let (min_flush, max_lock, max_beta, wu_leak) = audit_decay_scrub_post_bf16(
        deltanet, flush_heads, lock_heads, &scrubbed.pair, on_cursor_pre_mlp, polarities,
        pos_residuals, w_u_top_basis,
    );
    let audit = DeltaNetControlAudit {
        leaf_label: leaf_label.to_string(),
        upstream_mlp_layer,
        target_deltanet_layer: deltanet.layer_idx,
        wu_leakage_norm: wu_leak,
        detail: DeltaNetControlAuditKind::DecayScrub {
            min_flush_head_da: min_flush,
            max_lock_head_da: max_lock,
            max_beta_crosstalk: max_beta,
        },
        passed: true,
    }
    .with_verdict();
    Ok(CompiledDeltaNetControlPair { pair: scrubbed.pair, target_hat: scrubbed.target_hat, audit })
}

/// Compile a 2-slot `SO(d)` `WriteShield` pair ($\beta_t \to 0$) with post-`bf16` [`DeltaNetControlAudit`].
#[allow(clippy::too_many_arguments)]
pub fn compile_deltanet_write_shield(
    leaf_label: &str,
    upstream_mlp_layer: usize,
    radial_slot_offset: usize,
    tangential_slot_offset: usize,
    deltanet: &DeltaNetGateLayer,
    shield_heads: &[usize],
    angle: ChordalAngleRad,
    on_cursor_pre_mlp: &StateMatrix,
    polarities: &[CursorPolarity],
    pos_residuals: &StateMatrix,
    off_cursor_pre_mlp: &StateMatrix,
    q_preserve_gate: Option<&OrthonormalSubspace>,
    w_u_top_basis: Option<&OrthonormalSubspace>,
    config: &V2SolverConfig,
) -> Result<CompiledDeltaNetControlPair, V2CompilerError> {
    let (unit_dir, q_forb) =
        synthesize_write_shield_generator(leaf_label, deltanet, shield_heads, w_u_top_basis)?;
    let pair = compile_coupled_ternary_pair(
        leaf_label, radial_slot_offset, tangential_slot_offset, on_cursor_pre_mlp, polarities,
        pos_residuals, off_cursor_pre_mlp, &unit_dir, angle, q_preserve_gate, Some(&q_forb), config,
    )?;
    let audit = audit_write_shield_post_bf16(
        leaf_label, upstream_mlp_layer, deltanet, shield_heads, &pair, on_cursor_pre_mlp,
        polarities, pos_residuals, w_u_top_basis,
    );
    Ok(CompiledDeltaNetControlPair { pair, target_hat: unit_dir, audit })
}
