//! Linearly separable `ZeroNeutral` (`0 / ASK` -> `off_cursor`, `gate <= -8.0`) fast-path for
//! [`crate::solvers::clarabel_ternary::compile_coupled_ternary_pair`].

use crate::error::V2CompilerError;
use crate::numerics::sod::{ChordalAngleRad, StiefelChordalFrame};
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{quantize_slice_bf16_f64, silu_f64, StateMatrix};
use crate::solvers::clarabel_ternary::CursorPolarity;
use crate::solvers::conic_qp::solve_conic_linear_vector;
use crate::solvers::V2SolverConfig;

pub(crate) struct SeparableTernaryFit {
    pub frame: StiefelChordalFrame,
    pub w_gate_q: Vec<f64>,
    pub w_up_rad_q: Vec<f64>,
    pub w_up_tan_q: Vec<f64>,
    pub min_gp: f64,
    pub max_gn: f64,
    pub mean_act_rad: f64,
    pub mean_signed_act_tan: f64,
    pub min_signed_active_tan_up: f64,
    pub max_neutral_abs_tan_up: f64,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_solve_separable_zero_neutral(
    rule_name: &str,
    on_bf16: &StateMatrix,
    off_bf16: &StateMatrix,
    polarities: &[CursorPolarity],
    active_indices: &[usize],
    neutral_indices: &[usize],
    pos_residuals: &StateMatrix,
    target_dir: &[f64],
    angle: ChordalAngleRad,
    q_preserve_gate: Option<&OrthonormalSubspace>,
    q_forbidden_down: Option<&OrthonormalSubspace>,
    config: &V2SolverConfig,
) -> Result<Option<SeparableTernaryFit>, V2CompilerError> {
    if neutral_indices.is_empty() {
        return Ok(None);
    }
    let neg_bound = config.g_neg_ceiling - config.bf16_neg_pad;
    let req_min_pos = (config.g_pos_target - config.g_pos_band - 0.25).max(0.5);
    let active_on_rows: Vec<Vec<f64>> = active_indices
        .iter()
        .map(|&i| on_bf16.row(i).to_vec())
        .collect();
    let neutral_on_rows: Vec<Vec<f64>> = neutral_indices
        .iter()
        .map(|&i| on_bf16.row(i).to_vec())
        .collect();
    let active_on_mat = StateMatrix::from_rows("active_on_bf16", &active_on_rows)?;
    let neutral_on_mat = StateMatrix::from_rows("neutral_on_bf16", &neutral_on_rows)?;
    let sep_off_mat = StateMatrix::vstack("separable_off_bf16", &[off_bf16, &neutral_on_mat])?;
    let sep_targets = vec![config.g_pos_target; active_indices.len()];
    let sep_bands = vec![config.g_pos_band; active_indices.len()];

    let Some((wg_q, gp_act, min_gp_act, max_gn_sep)) = solve_conic_linear_vector(
        rule_name,
        &active_on_mat,
        &sep_targets,
        &sep_bands,
        Some((&sep_off_mat, neg_bound)),
        q_preserve_gate,
        config,
    )
    .ok()
    .and_then(|wg_f64| {
        let wg_q = quantize_slice_bf16_f64(&wg_f64);
        let gp_act = active_on_mat.matvec(&wg_q).ok()?;
        let gn_sep = sep_off_mat.matvec(&wg_q).ok()?;
        let min_gp_act = gp_act.iter().copied().fold(f64::INFINITY, f64::min);
        let max_gn_sep = gn_sep.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (min_gp_act >= req_min_pos && max_gn_sep <= config.g_neg_ceiling + 1e-3)
            .then_some((wg_q, gp_act, min_gp_act, max_gn_sep))
    }) else {
        return Ok(None);
    };

    let n_on = on_bf16.nrows();
    let owned_active_pos_res;
    let frame_pos_res: &StateMatrix = if pos_residuals.nrows() == n_on {
        let active_res_rows: Vec<Vec<f64>> = active_indices
            .iter()
            .map(|&i| pos_residuals.row(i).to_vec())
            .collect();
        owned_active_pos_res = StateMatrix::from_rows("active_pos_residuals", &active_res_rows)?;
        &owned_active_pos_res
    } else {
        pos_residuals
    };
    let frame = StiefelChordalFrame::construct(
        rule_name,
        frame_pos_res,
        target_dir,
        angle,
        q_forbidden_down,
    )?;

    let n_act = active_indices.len();
    let rad_targets = vec![1.0_f64; n_act];
    let rad_bands = vec![0.18_f64; n_act];
    let w_up_rad_f64 = solve_conic_linear_vector(
        rule_name,
        &active_on_mat,
        &rad_targets,
        &rad_bands,
        None,
        q_preserve_gate,
        config,
    )?;
    let w_up_rad_q = quantize_slice_bf16_f64(&w_up_rad_f64);

    let active_pols: Vec<CursorPolarity> = active_indices.iter().map(|&i| polarities[i]).collect();
    let w_up_tan_f64 = if active_pols.iter().all(|&p| p == CursorPolarity::PlusOne) {
        w_up_rad_f64
    } else {
        let tan_targets: Vec<f64> = active_pols.iter().map(|p| p.target_tan_value()).collect();
        let tan_bands = vec![0.18_f64; n_act];
        solve_conic_linear_vector(
            rule_name,
            &active_on_mat,
            &tan_targets,
            &tan_bands,
            None,
            q_preserve_gate,
            config,
        )?
    };
    let w_up_tan_q = quantize_slice_bf16_f64(&w_up_tan_f64);

    let ur_act = active_on_mat.matvec(&w_up_rad_q)?;
    let ut_all = on_bf16.matvec(&w_up_tan_q)?;
    let gp_all = on_bf16.matvec(&wg_q)?;

    let mut sum_act_rad = 0.0;
    let mut sum_signed_act_tan = 0.0;
    let mut min_signed_active_tan_up = f64::INFINITY;
    for (k, &orig_i) in active_indices.iter().enumerate() {
        let sg = silu_f64(gp_act[k]);
        sum_act_rad += sg * ur_act[k];
        let signed_u = match polarities[orig_i] {
            CursorPolarity::PlusOne => ut_all[orig_i],
            CursorPolarity::MinusOne => -ut_all[orig_i],
            CursorPolarity::ZeroNeutral => unreachable!(),
        };
        min_signed_active_tan_up = min_signed_active_tan_up.min(signed_u);
        sum_signed_act_tan += sg * signed_u;
    }
    let mut max_neutral_abs_tan_up = 0.0_f64;
    for &ni in neutral_indices {
        let eff_neutral_act = (silu_f64(gp_all[ni]) * ut_all[ni]).abs();
        max_neutral_abs_tan_up = max_neutral_abs_tan_up.max(eff_neutral_act);
    }
    if min_signed_active_tan_up <= 0.15 {
        return Err(V2CompilerError::InfeasibleTernaryUp {
            rule: rule_name.to_string(),
            status: "insufficient signed tangential separation".to_string(),
            min_signed_active: min_signed_active_tan_up,
            max_neutral_abs: max_neutral_abs_tan_up,
            neutral_tol: config.neutral_up_tol + 0.05,
        });
    }
    Ok(Some(SeparableTernaryFit {
        frame,
        w_gate_q: wg_q,
        w_up_rad_q,
        w_up_tan_q,
        min_gp: min_gp_act,
        max_gn: max_gn_sep,
        mean_act_rad: sum_act_rad / (n_act as f64),
        mean_signed_act_tan: sum_signed_act_tan / (n_act as f64),
        min_signed_active_tan_up,
        max_neutral_abs_tan_up,
    }))
}
