//! Universal Conic Carrier SOCP (`max_{||u||_2 <= 1, Q_prot^T u = 0} rho s.t. x_i^T u >= rho`)
//! and exact-zero `bf16` reverse-bias (`z_neg <= -100.0`, below `t = 97.46` subnormal floor)
//! certificates (`solvers::conic::carrier`).

use crate::error::V2CompilerError;
use crate::numerics::sod::quantize_and_polish_bf16_nullspace;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec, StateMatrix};
use crate::solvers::{build_diagonal_csc, build_row_sequential_csc};
use clarabel::solver::{
    DefaultSettingsBuilder, DefaultSolver, IPSolver, SolverStatus, SupportedConeT,
};
use half::bf16;
use serde::{Deserialize, Serialize};

/// Exact IEEE-754 `bf16` round-to-nearest subnormal underflow bound for `SiLU(-t)` (`t >= 97.46`).
pub const DEFAULT_EXACT_BF16_ZERO_GATE_CEILING: f64 = -100.0;

/// Off-state silence configuration for `SwiGLU` gate compilation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExactBf16ZeroConfig {
    /// Maximum allowed `w_gate · x` on `X_0 ∪ X_neg ∪ X_bg` (`<= -100.0` underflows `bf16` `SiLU` to `-0.0`).
    pub z_neg_max: f64,
    /// Require every quantized `bf16` SwiGLU output cell on off-states to equal exact `0.0`.
    pub require_exact_bf16_zero: bool,
}

impl Default for ExactBf16ZeroConfig {
    fn default() -> Self {
        Self {
            z_neg_max: DEFAULT_EXACT_BF16_ZERO_GATE_CEILING,
            require_exact_bf16_zero: true,
        }
    }
}

/// Certified unit direction `u` strictly positive across all fit & guard states (including `pos = 0`)
/// while orthogonal to `Q_prot` (`0` calibration-mean fallback!).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrictCarrierCertificate {
    pub unit_carrier: Vec<f64>,
    pub unit_carrier_bf16: Vec<u16>,
    pub rho_fit_f64: f64,
    pub min_fit_margin_bf16: f64,
    pub min_guard_margin_bf16: Option<f64>,
    pub worst_pos0_margin_bf16: f64,
    pub protected_subspace_leak_l2: f64,
}

#[inline]
fn dot_bf16_f32(a: &[bf16], b: &[bf16]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| x.to_f32() * y.to_f32())
        .sum()
}

/// Exact IEEE-754 round-to-nearest `bf16` `SiLU(g)` avoiding `f32::exp` overflow above `88.72`:
/// `g = -97.0` yields nonzero negative subnormal `-2^-133` (`0x8001`), while `g <= -98.0` (`t >= 97.46`)
/// underflows to exact `-0.0` (`0x8000`).
#[inline]
#[must_use]
pub fn eval_bf16_silu(g: bf16) -> bf16 {
    let gf = g.to_f64();
    bf16::from_f64(gf / (1.0 + (-gf).exp()))
}

#[inline]
fn step_bf16_ulp_local(base: bf16, delta_ulp: i32) -> bf16 {
    if delta_ulp == 0 || !base.is_finite() {
        return base;
    }
    let bits = base.to_bits();
    if (bits & 0x7FFF) == 0 {
        return if delta_ulp > 0 {
            bf16::from_bits(0x0001)
        } else {
            bf16::from_bits(0x8001)
        };
    }
    let is_neg = (bits & 0x8000) != 0;
    let mag_step = if is_neg { -delta_ulp } else { delta_ulp };
    let next_bits = (bits as i32) + mag_step;
    if !(0..=0xFF7F).contains(&next_bits) {
        return base;
    }
    let cand = bf16::from_bits(next_bits as u16);
    if cand.is_finite() { cand } else { base }
}

/// Witness `||P_{Q^\perp} X^T \lambda||_2` from Clarabel `NonnegativeCone` dual variables `\lambda \in \Delta_m`.
fn dual_hull_residual_l2(proj_rows: &[Vec<f64>], dual_ineq: &[f64], d: usize) -> f64 {
    let min_single = proj_rows
        .iter()
        .map(|r| l2_norm(r))
        .fold(f64::INFINITY, f64::min);
    let fallback = if min_single.is_finite() {
        min_single
    } else {
        0.0
    };
    if proj_rows.is_empty() || dual_ineq.len() < proj_rows.len() {
        return fallback;
    }
    let mut w_sum = 0.0_f64;
    for &lam in dual_ineq.iter().take(proj_rows.len()) {
        if lam.is_finite() && lam > 0.0 {
            w_sum += lam;
        }
    }
    if w_sum <= 1e-15 {
        return fallback;
    }
    let mut comb = vec![0.0_f64; d];
    for (row, &lam) in proj_rows.iter().zip(dual_ineq.iter()) {
        if lam.is_finite() && lam > 0.0 {
            let w = lam / w_sum;
            for (dst, &rv) in comb.iter_mut().zip(row.iter()) {
                *dst += w * rv;
            }
        }
    }
    l2_norm(&comb).min(fallback)
}

fn min_margin_bf16_matrix(states: &StateMatrix, u_bf16: &[bf16]) -> f64 {
    let mut min_m = f64::INFINITY;
    let mut x_buf = vec![bf16::ZERO; states.hidden_dim()];
    for r in 0..states.nrows() {
        let row = states.row(r);
        let mut dot64 = 0.0_f64;
        for (j, &xj) in row.iter().enumerate() {
            let xb = bf16::from_f64(xj);
            x_buf[j] = xb;
            dot64 += xb.to_f64() * u_bf16[j].to_f64();
        }
        let dot_bf16_round = bf16::from_f32(dot_bf16_f32(&x_buf, u_bf16)).to_f64();
        min_m = min_m.min(dot64.min(dot_bf16_round));
    }
    min_m
}

/// Polish quantized `bf16` carrier within `{-1, 0, +1}` ULP of `unit_carrier`, preserving `q_protected`
/// orthogonality while rescuing borderline `1`-ULP margin rounding when needed.
fn polish_carrier_1ulp(
    unit_carrier: &[f64],
    pos0_states: &StateMatrix,
    fit_states: &StateMatrix,
    q_protected: Option<&OrthonormalSubspace>,
) -> Vec<bf16> {
    let mut cur = quantize_and_polish_bf16_nullspace(unit_carrier, q_protected, 4);
    let m0 = min_margin_bf16_matrix(pos0_states, &cur).min(min_margin_bf16_matrix(fit_states, &cur));
    if m0 > 0.0 {
        return cur;
    }

    let d = unit_carrier.len();
    let base_bf16: Vec<bf16> = unit_carrier.iter().map(|&v| bf16::from_f64(v)).collect();
    let n_total = pos0_states.nrows() + fit_states.nrows();
    let mut rows_bf16_f64 = Vec::with_capacity(n_total * d);
    for st in [pos0_states, fit_states] {
        for r in 0..st.nrows() {
            for &v in st.row(r) {
                rows_bf16_f64.push(bf16::from_f64(v).to_f64());
            }
        }
    }
    let mut dots = vec![0.0_f64; n_total];
    for i in 0..n_total {
        let rslice = &rows_bf16_f64[i * d..(i + 1) * d];
        dots[i] = rslice
            .iter()
            .zip(cur.iter())
            .map(|(&x, &u)| x * u.to_f64())
            .sum();
    }
    let mut cur_f64: Vec<f64> = cur.iter().map(|v| v.to_f64()).collect();
    let base_leak_sq = q_protected.map_or(0.0, |qp| {
        let lk = qp.leakage_norm(&cur_f64);
        lk * lk
    });

    for _sweep in 0..2 {
        let mut changed = false;
        let cur_min = dots.iter().copied().fold(f64::INFINITY, f64::min);
        for j in 0..d {
            let orig_b = cur[j];
            let orig_v = cur_f64[j];
            let mut best_b = orig_b;
            let mut best_score = cur_min;
            for step in [-1, 0, 1] {
                let cand = step_bf16_ulp_local(base_bf16[j], step);
                if cand.to_bits() == orig_b.to_bits() {
                    continue;
                }
                let dv = cand.to_f64() - orig_v;
                if let Some(qp) = q_protected {
                    if qp.rank() > 0 {
                        cur_f64[j] = cand.to_f64();
                        let lk = qp.leakage_norm(&cur_f64);
                        cur_f64[j] = orig_v;
                        if lk * lk > (base_leak_sq + 1e-5).max(2.5e-4) {
                            continue;
                        }
                    }
                }
                let mut cand_min = f64::INFINITY;
                for i in 0..n_total {
                    cand_min = cand_min.min(dots[i] + dv * rows_bf16_f64[i * d + j]);
                }
                if cand_min > best_score + 1e-12 {
                    best_score = cand_min;
                    best_b = cand;
                }
            }
            if best_b.to_bits() != orig_b.to_bits() {
                let dv = best_b.to_f64() - orig_v;
                for i in 0..n_total {
                    dots[i] += dv * rows_bf16_f64[i * d + j];
                }
                cur[j] = best_b;
                cur_f64[j] = best_b.to_f64();
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    cur
}

/// Solve `max_{||u||_2 <= 1, Q_prot^T u = 0} rho` subject to `x_i · u >= rho` for all rows in
/// `pos0_states` and `fit_states`. Fails closed with [`V2CompilerError::CarrierInfeasible`] when
/// `rho <= 0` or `min_fit_margin_bf16 <= 0` (witnessing `0 ∈ conv(P_{Q^\perp} X)`).
pub fn solve_universal_conic_carrier(
    context: &str,
    pos0_states: &StateMatrix,
    fit_states: &StateMatrix,
    guard_states: Option<&StateMatrix>,
    q_protected: Option<&OrthonormalSubspace>,
) -> Result<StrictCarrierCertificate, V2CompilerError> {
    let d = fit_states.hidden_dim();
    if pos0_states.hidden_dim() != d {
        return Err(V2CompilerError::DimensionMismatch {
            context: "solve_universal_conic_carrier(pos0_states)",
            expected: d,
            actual: pos0_states.hidden_dim(),
        });
    }
    if let Some(gs) = guard_states {
        if gs.hidden_dim() != d {
            return Err(V2CompilerError::DimensionMismatch {
                context: "solve_universal_conic_carrier(guard_states)",
                expected: d,
                actual: gs.hidden_dim(),
            });
        }
    }
    if let Some(qp) = q_protected {
        if qp.hidden_dim() != d {
            return Err(V2CompilerError::DimensionMismatch {
                context: "solve_universal_conic_carrier(q_protected)",
                expected: d,
                actual: qp.hidden_dim(),
            });
        }
    }

    let m = pos0_states.nrows() + fit_states.nrows();
    let mut proj_rows: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut max_proj_norm = 0.0_f64;
    for st in [pos0_states, fit_states] {
        for r in 0..st.nrows() {
            let p = match q_protected {
                Some(qp) if qp.rank() > 0 => qp.project_out(st.row(r)),
                _ => st.row(r).to_vec(),
            };
            max_proj_norm = max_proj_norm.max(l2_norm(&p));
            proj_rows.push(p);
        }
    }
    if max_proj_norm <= 1e-12 {
        return Err(V2CompilerError::CarrierInfeasible {
            context: context.to_string(),
            hull_residual_l2: 0.0,
            min_margin: 0.0,
        });
    }

    let proj_mat = StateMatrix::from_rows("carrier_projected_fit", &proj_rows)?;
    let max_free_rank = d.saturating_sub(q_protected.map_or(0, OrthonormalSubspace::rank));
    if max_free_rank == 0 {
        return Err(V2CompilerError::CarrierInfeasible {
            context: context.to_string(),
            hull_residual_l2: 0.0,
            min_margin: 0.0,
        });
    }
    let row_space = OrthonormalSubspace::from_row_space_svd(
        "carrier_row_space",
        &proj_mat,
        1e-12,
        max_free_rank,
    )?;
    let p_dim = row_space.rank();
    if p_dim == 0 {
        return Err(V2CompilerError::CarrierInfeasible {
            context: context.to_string(),
            hull_residual_l2: 0.0,
            min_margin: 0.0,
        });
    }

    // Coordinates `red_rows[i] = U^T P_{Q^\perp} x_i` (`[m, p_dim]`), scaled by `1 / max_proj_norm`
    // for interior-point conditioning while preserving exact conic feasibility & dual simplex weights.
    let inv_scale = 1.0 / max_proj_norm;
    let red_rows: Vec<Vec<f64>> = proj_rows
        .iter()
        .map(|r| {
            row_space
                .coords(r)
                .into_iter()
                .map(|c| c * inv_scale)
                .collect()
        })
        .collect();

    // Clarabel SOCP over `v = [z_0 .. z_{p_dim - 1}, rho_scaled]`:
    //   minimize  -rho_scaled
    //   s.t.      0 - (-red_rows[i] · z + rho_scaled) >= 0   (`NonnegativeConeT(m)`)
    //             [1, 0..0] - [0; -I] z \in SOC(p_dim + 1)   (`||z||_2 <= 1`)
    let n_vars = p_dim + 1;
    let rho_col = p_dim;
    let p_csc = build_diagonal_csc(&vec![0.0_f64; n_vars], 1e-15);
    let mut q_lin = vec![0.0_f64; n_vars];
    q_lin[rho_col] = -1.0;

    let soc0 = m;
    let total_rows = m + (p_dim + 1);
    let mut b_vec = vec![0.0_f64; total_rows];
    b_vec[soc0] = 1.0;

    let a_csc = build_row_sequential_csc(total_rows, n_vars, 1e-15, |push| {
        for (i, rcoords) in red_rows.iter().enumerate() {
            for (j, &val) in rcoords.iter().enumerate() {
                push(i, j, -val);
            }
            push(i, rho_col, 1.0);
        }
        for j in 0..p_dim {
            push(soc0 + 1 + j, j, -1.0);
        }
    });

    let cones = vec![
        SupportedConeT::NonnegativeConeT(m),
        SupportedConeT::SecondOrderConeT(p_dim + 1),
    ];
    let settings = DefaultSettingsBuilder::default()
        .verbose(false)
        .max_iter(400)
        .tol_gap_abs(1e-10)
        .tol_gap_rel(1e-10)
        .tol_feas(1e-10)
        .build()
        .expect("valid Clarabel SOCP settings");

    let mut solver = DefaultSolver::new(&p_csc, &q_lin, &a_csc, &b_vec, &cones, settings);
    solver.solve();

    let status = solver.solution.status;
    let dual_slice = if solver.solution.z.len() >= m {
        &solver.solution.z[..m]
    } else {
        &[]
    };
    let hull_residual_l2 = dual_hull_residual_l2(&proj_rows, dual_slice, d);
    let rho_raw = solver
        .solution
        .x
        .get(rho_col)
        .copied()
        .unwrap_or(f64::NAN)
        * max_proj_norm;

    if !matches!(status, SolverStatus::Solved | SolverStatus::AlmostSolved)
        || !rho_raw.is_finite()
        || rho_raw <= 1e-9
    {
        return Err(V2CompilerError::CarrierInfeasible {
            context: context.to_string(),
            hull_residual_l2,
            min_margin: if rho_raw.is_finite() { rho_raw } else { 0.0 },
        });
    }

    let z_sol = &solver.solution.x[..p_dim];
    let u_lifted = row_space.lift(z_sol);
    let u_proj = match q_protected {
        Some(qp) if qp.rank() > 0 => qp.project_out(&u_lifted),
        _ => u_lifted,
    };
    let Some(unit_carrier) = normalize_unit_vec(&u_proj) else {
        return Err(V2CompilerError::CarrierInfeasible {
            context: context.to_string(),
            hull_residual_l2,
            min_margin: 0.0,
        });
    };

    let mut rho_fit_f64 = f64::INFINITY;
    for st in [pos0_states, fit_states] {
        for r in 0..st.nrows() {
            rho_fit_f64 = rho_fit_f64.min(dot_f64(st.row(r), &unit_carrier));
        }
    }
    if !rho_fit_f64.is_finite() || rho_fit_f64 <= 0.0 {
        return Err(V2CompilerError::CarrierInfeasible {
            context: context.to_string(),
            hull_residual_l2,
            min_margin: rho_fit_f64,
        });
    }

    let u_bf16 = polish_carrier_1ulp(&unit_carrier, pos0_states, fit_states, q_protected);
    let worst_pos0_margin_bf16 = min_margin_bf16_matrix(pos0_states, &u_bf16);
    let min_fit_only_bf16 = min_margin_bf16_matrix(fit_states, &u_bf16);
    let min_fit_margin_bf16 = worst_pos0_margin_bf16.min(min_fit_only_bf16);

    if !min_fit_margin_bf16.is_finite()
        || !worst_pos0_margin_bf16.is_finite()
        || min_fit_margin_bf16 <= 0.0
        || worst_pos0_margin_bf16 <= 0.0
    {
        return Err(V2CompilerError::CarrierInfeasible {
            context: context.to_string(),
            hull_residual_l2,
            min_margin: min_fit_margin_bf16.min(worst_pos0_margin_bf16),
        });
    }

    let min_guard_margin_bf16 = guard_states.map(|gs| min_margin_bf16_matrix(gs, &u_bf16));
    let u_bf16_f64: Vec<f64> = u_bf16.iter().map(|v| v.to_f64()).collect();
    let protected_subspace_leak_l2 = q_protected.map_or(0.0, |qp| {
        qp.leakage_norm(&u_bf16_f64)
            .max(qp.leakage_norm(&unit_carrier))
    });
    let unit_carrier_bf16 = u_bf16.into_iter().map(bf16::to_bits).collect();

    Ok(StrictCarrierCertificate {
        unit_carrier,
        unit_carrier_bf16,
        rho_fit_f64,
        min_fit_margin_bf16,
        min_guard_margin_bf16,
        worst_pos0_margin_bf16,
        protected_subspace_leak_l2,
    })
}

/// Evaluate a quantized `bf16` `SwiGLU` column `(w_gate, w_up, w_down)` across `states` in exact
/// `bf16` operand precision, returning `(max_output_l2_bf16, exact_zero_row_fraction, max_gate_bf16)`.
pub fn eval_deployed_bf16_swiglu_column(
    states: &StateMatrix,
    w_gate_bf16: &[bf16],
    w_up_bf16: &[bf16],
    w_down_bf16: &[bf16],
) -> Result<(f64, f64, f64), V2CompilerError> {
    let d = states.hidden_dim();
    if w_gate_bf16.len() != d || w_up_bf16.len() != d || w_down_bf16.len() != d {
        return Err(V2CompilerError::DimensionMismatch {
            context: "eval_deployed_bf16_swiglu_column",
            expected: d,
            actual: w_gate_bf16
                .len()
                .min(w_up_bf16.len())
                .min(w_down_bf16.len()),
        });
    }
    if w_gate_bf16
        .iter()
        .chain(w_up_bf16.iter())
        .chain(w_down_bf16.iter())
        .any(|v| !v.is_finite())
    {
        return Err(V2CompilerError::NonFiniteValue {
            context: "eval_deployed_bf16_swiglu_column",
        });
    }

    let n_rows = states.nrows();
    let mut x_bf16 = vec![bf16::ZERO; d];
    let mut max_output_l2_bf16 = 0.0_f64;
    let mut exact_zero_rows = 0usize;
    let mut max_gate_bf16 = f64::NEG_INFINITY;

    for r in 0..n_rows {
        let row = states.row(r);
        for (j, &xj) in row.iter().enumerate() {
            x_bf16[j] = bf16::from_f64(xj);
        }
        let g = bf16::from_f32(dot_bf16_f32(&x_bf16, w_gate_bf16));
        let u = bf16::from_f32(dot_bf16_f32(&x_bf16, w_up_bf16));
        let silu_g = eval_bf16_silu(g);
        let act = bf16::from_f32(silu_g.to_f32() * u.to_f32());
        let act_f32 = act.to_f32();

        let mut row_all_zero = true;
        let mut row_norm_sq = 0.0_f64;
        for &wd in w_down_bf16 {
            let cell = bf16::from_f32(act_f32 * wd.to_f32());
            let cell_f32 = cell.to_f32();
            if cell_f32 != 0.0 {
                row_all_zero = false;
            }
            let cf64 = cell_f32 as f64;
            row_norm_sq += cf64 * cf64;
        }
        if row_all_zero {
            exact_zero_rows += 1;
        }
        max_output_l2_bf16 = max_output_l2_bf16.max(row_norm_sq.sqrt());
        max_gate_bf16 = max_gate_bf16.max(g.to_f64());
    }

    let exact_zero_row_fraction = (exact_zero_rows as f64) / (n_rows as f64);
    Ok((
        max_output_l2_bf16,
        exact_zero_row_fraction,
        max_gate_bf16,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_silu_subnormal_boundary_at_minus_97_vs_minus_98_and_100() {
        let s97 = eval_bf16_silu(bf16::from_f32(-97.0));
        assert_eq!(s97.to_bits(), 0x8001);
        assert_ne!(s97.to_f32(), 0.0);

        let s98 = eval_bf16_silu(bf16::from_f32(-98.0));
        assert_eq!(s98.to_bits(), 0x8000);
        assert_eq!(s98.to_f32(), 0.0);

        let s100 = eval_bf16_silu(bf16::from_f32(-100.0));
        assert_eq!(s100.to_bits(), 0x8000);
        assert_eq!(s100.to_f32(), 0.0);

        let states = StateMatrix::from_rows("one", &[vec![1.0, 0.0, 0.0, 0.0]]).expect("states");
        let wu = [bf16::from_f32(2.0); 4];
        let wd = [bf16::from_f32(2.0); 4];

        let wg_97 = [
            bf16::from_f32(-97.0),
            bf16::ZERO,
            bf16::ZERO,
            bf16::ZERO,
        ];
        let (l2_97, zfrac_97, gmax_97) =
            eval_deployed_bf16_swiglu_column(&states, &wg_97, &wu, &wd).expect("eval -97");
        assert!(l2_97 > 0.0);
        assert_eq!(zfrac_97, 0.0);
        assert_eq!(gmax_97, -97.0);

        for g_exact in [-98.0_f32, -100.0_f32] {
            let wg = [
                bf16::from_f32(g_exact),
                bf16::ZERO,
                bf16::ZERO,
                bf16::ZERO,
            ];
            let wu_huge = [bf16::from_f32(16384.0); 4];
            let wd_huge = [bf16::from_f32(16384.0); 4];
            let (l2, zfrac, gmax) =
                eval_deployed_bf16_swiglu_column(&states, &wg, &wu_huge, &wd_huge)
                    .expect("eval <= -98");
            assert_eq!(l2, 0.0);
            assert_eq!(zfrac, 1.0);
            assert_eq!(gmax, g_exact as f64);
        }
    }

    #[test]
    fn universal_conic_carrier_solves_negative_pos0_cosine_and_rejects_origin_in_hull() {
        let d = 16;
        let mut x0 = vec![0.0_f64; d];
        x0[0] = -0.44 * 484.0;
        x0[1] = (1.0_f64 - 0.44 * 0.44).sqrt() * 484.0;
        let pos0 = StateMatrix::from_rows("pos0", &[x0.clone()]).expect("pos0");

        let mut fit_rows = Vec::new();
        for k in 0..8 {
            let mut r = vec![0.0_f64; d];
            r[0] = 123.0;
            r[2 + (k % 4)] = 5.0;
            fit_rows.push(r);
        }
        let fit = StateMatrix::from_rows("fit", &fit_rows).expect("fit");

        let mean_fit = normalize_unit_vec(&fit.mean_row()).expect("mean");
        assert!(dot_f64(&x0, &mean_fit) < -200.0);

        let mut q_row = vec![0.0_f64; d];
        q_row[10] = 1.0;
        let q_mat = StateMatrix::from_rows("q", &[q_row]).expect("q_mat");
        let q_prot =
            OrthonormalSubspace::from_row_space_svd("q_prot", &q_mat, 1e-6, 4).expect("q_prot");

        let cert = solve_universal_conic_carrier("neg_cos_pos0", &pos0, &fit, None, Some(&q_prot))
            .expect("SOCP carrier succeeds");
        assert!(cert.rho_fit_f64 > 80.0);
        assert!(cert.min_fit_margin_bf16 > 80.0);
        assert!(cert.worst_pos0_margin_bf16 > 80.0);
        assert!(cert.protected_subspace_leak_l2 < 1e-6);

        // Origin inside projected convex hull (`x_a + x_b = 0` in `Q_prot^\perp`) fails closed.
        let mut opp = vec![0.0_f64; d];
        opp[0] = -123.0;
        opp[10] = 50.0; // non-zero only inside Q_prot; zero sum in Q_prot^\perp!
        let mut pure_fit_a = vec![0.0_f64; d];
        pure_fit_a[0] = 123.0;
        pure_fit_a[10] = 25.0;
        let bad_pos0 = StateMatrix::from_rows("bad_pos0", &[opp]).expect("bad_pos0");
        let bad_fit = StateMatrix::from_rows("bad_fit", &[pure_fit_a]).expect("bad_fit");
        let err = solve_universal_conic_carrier(
            "origin_in_hull",
            &bad_pos0,
            &bad_fit,
            None,
            Some(&q_prot),
        )
        .expect_err("must fail closed");
        match err {
            V2CompilerError::CarrierInfeasible {
                hull_residual_l2,
                min_margin,
                ..
            } => {
                assert!(hull_residual_l2 < 1e-6, "hull_residual_l2={hull_residual_l2}");
                assert!(min_margin <= 1e-7, "min_margin={min_margin}");
            }
            other => panic!("expected CarrierInfeasible, got {other:?}"),
        }
    }
}
