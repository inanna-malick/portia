//! Convex-Feasible Bilinear `SwiGLU` Ternary/Twin Pair Compiler (`clarabel_ternary`).

use crate::error::V2CompilerError;
use crate::numerics::sod::{
    quantize_and_polish_bf16_nullspace, ChordalAngleRad, StiefelChordalFrame,
};
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{quantize_slice_bf16_f64, silu_f64, slice_to_bf16_vec, StateMatrix};
use crate::solvers::swiglu::separable::try_solve_separable_zero_neutral;
use crate::solvers::swiglu::sibling_subcones::solve_unipolar_with_sibling_subcones;
pub use crate::solvers::conic::qp::solve_conic_linear_vector;
pub use crate::solvers::swiglu::polarity::{CursorPolarity, TernaryPolarity};
use crate::solvers::V2SolverConfig;
use crate::wire::{CompiledSlotBf16, DEFAULT_POST_BF16_FORBIDDEN_LEAK_CEILING};

/// Output of compiling a 2-slot coupled `SO(d)` bilinear `SwiGLU` pair (`radial_slot`, `tangential_slot`).
#[derive(Debug, Clone)]
pub struct CompiledTernaryPair {
    pub radial_slot: CompiledSlotBf16,
    pub tangential_slot: CompiledSlotBf16,
    pub frame: StiefelChordalFrame,
    pub min_pos_gate_bf16: f64,
    pub max_neg_gate_bf16: f64,
    pub min_signed_active_tan_up: f64,
    pub max_neutral_abs_tan_up: f64,
    pub preserve_leak_gate_bf16: f64,
    pub post_bf16_forbidden_leak_rad: f64,
    pub post_bf16_forbidden_leak_tan: f64,
}

impl CompiledTernaryPair {
    /// Evaluate the exact post-`bf16` 2-slot `SwiGLU` residual perturbation $\Delta\mathbf{h}_{\text{bf16}}(\mathbf{x})$.
    #[must_use]
    pub fn eval_delta_h(&self, pre_mlp_x: &[f64]) -> Vec<f64> {
        let x_bf16 = quantize_slice_bf16_f64(pre_mlp_x);
        let (_, act_r) = self.radial_slot.eval_gate_and_act(&x_bf16);
        let (_, act_t) = self.tangential_slot.eval_gate_and_act(&x_bf16);
        self.radial_slot
            .w_down
            .iter()
            .zip(&self.tangential_slot.w_down)
            .map(|(wr, wt)| act_r * wr.to_f64() + act_t * wt.to_f64())
            .collect()
    }
}

/// Compile a coupled 2-slot `(radial_slot_offset, tangential_slot_offset)` pair supporting single,
/// signed-twin (`+1 / -1`), or full convex-midpoint ternary (`+1 / 0 / -1`) cursor states.
#[allow(clippy::too_many_arguments)]
pub fn compile_coupled_ternary_pair(
    rule_name: &str,
    radial_slot_offset: usize,
    tangential_slot_offset: usize,
    on_cursor_pre_mlp: &StateMatrix,
    polarities: &[CursorPolarity],
    pos_residuals: &StateMatrix,
    off_cursor_pre_mlp: &StateMatrix,
    target_dir: &[f64],
    angle: ChordalAngleRad,
    q_preserve_gate: Option<&OrthonormalSubspace>,
    q_forbidden_down: Option<&OrthonormalSubspace>,
    config: &V2SolverConfig,
) -> Result<CompiledTernaryPair, V2CompilerError> {
    let n_on = on_cursor_pre_mlp.nrows();
    if polarities.len() != n_on {
        return Err(V2CompilerError::DimensionMismatch {
            context: "compile_coupled_ternary_pair(polarities)",
            expected: n_on,
            actual: polarities.len(),
        });
    }
    if pos_residuals.nrows() == 0 {
        return Err(V2CompilerError::DimensionMismatch {
            context: "compile_coupled_ternary_pair(pos_residuals)",
            expected: n_on,
            actual: 0,
        });
    }

    let active_indices: Vec<usize> = polarities
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| (p != CursorPolarity::ZeroNeutral).then_some(i))
        .collect();
    let neutral_indices: Vec<usize> = polarities
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| (p == CursorPolarity::ZeroNeutral).then_some(i))
        .collect();
    if active_indices.is_empty() {
        return Err(V2CompilerError::InfeasibleTernaryUp {
            rule: rule_name.to_string(),
            status: "no active (+1/-1) cursor rows".to_string(),
            min_signed_active: 0.0,
            max_neutral_abs: 0.0,
            neutral_tol: config.neutral_up_tol + 0.05,
        });
    }

    let on_bf16 = on_cursor_pre_mlp.quantize_bf16();
    let off_bf16 = off_cursor_pre_mlp.quantize_bf16();
    let neg_bound = config.g_neg_ceiling - config.bf16_neg_pad;
    let req_min_pos = (config.g_pos_target - config.g_pos_band - 0.25).max(0.5);

    let (
        frame,
        w_gate_q,
        w_up_rad_q,
        w_up_tan_q,
        min_gp,
        max_gn,
        mean_act_rad,
        mean_signed_act_tan,
        min_signed_active_tan_up,
        max_neutral_abs_tan_up,
    ) = if let Some(fit) = try_solve_separable_zero_neutral(
        rule_name,
        &on_bf16,
        &off_bf16,
        polarities,
        &active_indices,
        &neutral_indices,
        pos_residuals,
        target_dir,
        angle,
        q_preserve_gate,
        q_forbidden_down,
        config,
    )? {
        (
            fit.frame,
            fit.w_gate_q,
            fit.w_up_rad_q,
            fit.w_up_tan_q,
            fit.min_gp,
            fit.max_gn,
            fit.mean_act_rad,
            fit.mean_signed_act_tan,
            fit.min_signed_active_tan_up,
            fit.max_neutral_abs_tan_up,
        )
    } else {
        let frame = StiefelChordalFrame::construct(
            rule_name,
            pos_residuals,
            target_dir,
            angle,
            q_forbidden_down,
        )?;

        let all_plus_one = polarities.iter().all(|&p| p == CursorPolarity::PlusOne);
        let extra_on_bf16 = if !config.extra_on_cursor_rows.is_empty() && all_plus_one {
            Some(
                StateMatrix::from_rows("extra_on_cursor", &config.extra_on_cursor_rows)?
                    .quantize_bf16(),
            )
        } else {
            None
        };

        let (w_gate_q, w_up_rad_q, w_up_tan_q, gp, min_gp, max_gn) =
            if !config.same_mode_sibling_rows.is_empty() && all_plus_one {
                let sib_bf16 =
                    StateMatrix::from_rows("same_mode_siblings", &config.same_mode_sibling_rows)?
                        .quantize_bf16();
                let sib_fit = solve_unipolar_with_sibling_subcones(
                    rule_name,
                    &on_bf16,
                    extra_on_bf16.as_ref(),
                    &off_bf16,
                    &sib_bf16,
                    q_preserve_gate,
                    config,
                )?;
                let w_up_tan_q = sib_fit.w_up_rad_q.clone();
                (
                    sib_fit.w_gate_q,
                    sib_fit.w_up_rad_q,
                    w_up_tan_q,
                    sib_fit.gp_on,
                    sib_fit.min_gp,
                    sib_fit.max_gn_enforced,
                )
            } else {
                let gate_targets = vec![config.g_pos_target; n_on];
                let gate_bands = vec![config.g_pos_band; n_on];
                let w_gate_f64 = solve_conic_linear_vector(
                    rule_name,
                    &on_bf16,
                    &gate_targets,
                    &gate_bands,
                    Some((&off_bf16, neg_bound)),
                    q_preserve_gate,
                    config,
                )?;
                let w_gate_q = quantize_slice_bf16_f64(&w_gate_f64);

                let gp = on_bf16.matvec(&w_gate_q)?;
                let gn = off_bf16.matvec(&w_gate_q)?;
                let mut min_gp = gp.iter().copied().fold(f64::INFINITY, f64::min);
                if let Some(ref ext_m) = extra_on_bf16 {
                    for &g in &ext_m.matvec(&w_gate_q)? {
                        min_gp = min_gp.min(g);
                    }
                }
                let max_gn = gn.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if min_gp < req_min_pos || max_gn > config.g_neg_ceiling + 1e-3 {
                    return Err(V2CompilerError::InfeasibleDiode {
                        rule: rule_name.to_string(),
                        status: "post-bf16 verification failed".to_string(),
                        min_pos_gate_bf16: min_gp,
                        req_min_pos,
                        max_neg_gate_bf16: max_gn,
                        req_max_neg: config.g_neg_ceiling,
                    });
                }

                let rad_targets = vec![1.0_f64; n_on];
                let rad_bands = vec![0.18_f64; n_on];
                let w_up_rad_f64 = solve_conic_linear_vector(
                    rule_name,
                    &on_bf16,
                    &rad_targets,
                    &rad_bands,
                    None,
                    q_preserve_gate,
                    config,
                )?;
                let w_up_rad_q = quantize_slice_bf16_f64(&w_up_rad_f64);

                let tan_targets: Vec<f64> =
                    polarities.iter().map(|p| p.target_tan_value()).collect();
                let tan_bands: Vec<f64> = polarities
                    .iter()
                    .map(|p| match p {
                        CursorPolarity::ZeroNeutral => config.neutral_up_tol,
                        CursorPolarity::PlusOne | CursorPolarity::MinusOne => 0.18,
                    })
                    .collect();
                let w_up_tan_f64 = if all_plus_one {
                    w_up_rad_f64
                } else {
                    solve_conic_linear_vector(
                        rule_name,
                        &on_bf16,
                        &tan_targets,
                        &tan_bands,
                        None,
                        q_preserve_gate,
                        config,
                    )?
                };
                let w_up_tan_q = quantize_slice_bf16_f64(&w_up_tan_f64);
                (w_gate_q, w_up_rad_q, w_up_tan_q, gp, min_gp, max_gn)
            };

        let ur = on_bf16.matvec(&w_up_rad_q)?;
        let ut = on_bf16.matvec(&w_up_tan_q)?;

        let mut sum_act_rad = 0.0;
        let mut sum_signed_act_tan = 0.0;
        let mut n_active = 0usize;
        let mut min_signed_active_tan_up = f64::INFINITY;
        let mut max_neutral_abs_tan_up = 0.0_f64;

        for i in 0..n_on {
            let sg = silu_f64(gp[i]);
            sum_act_rad += sg * ur[i];
            match polarities[i] {
                CursorPolarity::PlusOne => {
                    min_signed_active_tan_up = min_signed_active_tan_up.min(ut[i]);
                    sum_signed_act_tan += sg * ut[i];
                    n_active += 1;
                }
                CursorPolarity::MinusOne => {
                    min_signed_active_tan_up = min_signed_active_tan_up.min(-ut[i]);
                    sum_signed_act_tan += sg * (-ut[i]);
                    n_active += 1;
                }
                CursorPolarity::ZeroNeutral => {
                    max_neutral_abs_tan_up = max_neutral_abs_tan_up.max(ut[i].abs());
                }
            }
        }
        if let Some(ref ext_m) = extra_on_bf16 {
            let ut_ext = ext_m.matvec(&w_up_tan_q)?;
            for &u in &ut_ext {
                min_signed_active_tan_up = min_signed_active_tan_up.min(u);
            }
        }

        if n_active == 0 || min_signed_active_tan_up <= 0.15 {
            return Err(V2CompilerError::InfeasibleTernaryUp {
                rule: rule_name.to_string(),
                status: "insufficient signed tangential separation".to_string(),
                min_signed_active: min_signed_active_tan_up,
                max_neutral_abs: max_neutral_abs_tan_up,
                neutral_tol: config.neutral_up_tol + 0.05,
            });
        }
        (
            frame,
            w_gate_q,
            w_up_rad_q,
            w_up_tan_q,
            min_gp,
            max_gn,
            sum_act_rad / (n_on as f64),
            sum_signed_act_tan / (n_active as f64),
            min_signed_active_tan_up,
            max_neutral_abs_tan_up,
        )
    };

    let w_down_rad = frame.scaled_radial_down(mean_act_rad);
    let w_down_tan = frame.scaled_tangential_down(mean_signed_act_tan);

    let q_polish = q_forbidden_down.map(|q| q.clone().with_all_priority());
    let w_down_rad_bf16 = quantize_and_polish_bf16_nullspace(&w_down_rad, q_polish.as_ref(), 6);
    let w_down_tan_bf16 = quantize_and_polish_bf16_nullspace(&w_down_tan, q_polish.as_ref(), 6);
    let post_bf16_forbidden_leak_rad = q_forbidden_down.map_or(0.0, |q| {
        let v: Vec<f64> = w_down_rad_bf16.iter().map(|b| b.to_f64()).collect();
        q.leakage_norm(&v)
    });
    let post_bf16_forbidden_leak_tan = q_forbidden_down.map_or(0.0, |q| {
        let v: Vec<f64> = w_down_tan_bf16.iter().map(|b| b.to_f64()).collect();
        q.leakage_norm(&v)
    });
    let forb_ceiling = DEFAULT_POST_BF16_FORBIDDEN_LEAK_CEILING
        * (w_down_rad.len() as f64 / 1024.0).sqrt().max(1.0);
    if !post_bf16_forbidden_leak_rad.is_finite()
        || !post_bf16_forbidden_leak_tan.is_finite()
        || post_bf16_forbidden_leak_rad >= forb_ceiling
        || post_bf16_forbidden_leak_tan >= forb_ceiling
    {
        return Err(V2CompilerError::WireIntegrity(format!(
            "post-bf16 forbidden-subspace leak on `{rule_name}` exceeded ceiling ({forb_ceiling:.6}): rad={post_bf16_forbidden_leak_rad:.6}, tan={post_bf16_forbidden_leak_tan:.6}"
        )));
    }

    let preserve_leak_gate_bf16 = q_preserve_gate.map_or(0.0, |q| q.leakage_norm(&w_gate_q));
    let w_gate_bf16 = slice_to_bf16_vec(&w_gate_q);

    Ok(CompiledTernaryPair {
        radial_slot: CompiledSlotBf16 {
            slot_offset: radial_slot_offset,
            w_gate: w_gate_bf16.clone(),
            w_up: slice_to_bf16_vec(&w_up_rad_q),
            w_down: w_down_rad_bf16,
        },
        tangential_slot: CompiledSlotBf16 {
            slot_offset: tangential_slot_offset,
            w_gate: w_gate_bf16,
            w_up: slice_to_bf16_vec(&w_up_tan_q),
            w_down: w_down_tan_bf16,
        },
        frame,
        min_pos_gate_bf16: min_gp,
        max_neg_gate_bf16: max_gn,
        min_signed_active_tan_up,
        max_neutral_abs_tan_up,
        preserve_leak_gate_bf16,
        post_bf16_forbidden_leak_rad,
        post_bf16_forbidden_leak_tan,
    })
}


#[cfg(test)]
mod tests {
    use super::{compile_coupled_ternary_pair, CursorPolarity};
    use crate::numerics::sod::ChordalAngleRad;
    use crate::numerics::{l2_norm, StateMatrix};
    use crate::solvers::V2SolverConfig;

    #[test]
    fn linearly_separable_zero_neutral_clamps_gate_off_cursor_and_preserves_residual_norm() {
        let d = 24usize;
        let mk_axis = |idx: usize, val: f64| {
            let mut v = vec![0.0_f64; d];
            v[idx] = val;
            v
        };
        let on = StateMatrix::from_rows(
            "on",
            &[mk_axis(0, 5.0), mk_axis(1, 5.0), mk_axis(2, 5.0)],
        )
        .unwrap();
        let polarities = [
            CursorPolarity::PlusOne,
            CursorPolarity::MinusOne,
            CursorPolarity::ZeroNeutral,
        ];
        let h0 = mk_axis(6, 20.0);
        let pos_res = StateMatrix::from_rows("res", &[h0.clone(), h0.clone(), h0.clone()]).unwrap();
        let off = StateMatrix::from_rows("off", &[mk_axis(3, 5.0)]).unwrap();
        let target_dir = mk_axis(8, 1.0);

        let pair = compile_coupled_ternary_pair(
            "sep_zero_neutral",
            0,
            1,
            &on,
            &polarities,
            &pos_res,
            &off,
            &target_dir,
            ChordalAngleRad::new(0.35),
            None,
            None,
            &V2SolverConfig::default(),
        )
        .expect("separable ternary pair must compile");

        let x_neutral = on.row(2);
        let (g_neutral, _) = pair.radial_slot.eval_gate_and_act(x_neutral);
        assert!(
            g_neutral <= -7.95,
            "separable ZeroNeutral must be routed off-cursor (gate <= -7.95), got {g_neutral}"
        );
        let dh_neutral = pair.eval_delta_h(x_neutral);
        assert!(l2_norm(&dh_neutral) < 5e-3);
        let h_after: Vec<f64> = h0.iter().zip(&dh_neutral).map(|(a, b)| a + b).collect();
        assert!((l2_norm(&h_after) - l2_norm(&h0)).abs() < 1e-3);
    }
}
