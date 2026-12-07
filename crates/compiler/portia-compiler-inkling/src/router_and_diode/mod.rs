//! Post-sigmoid `Inkling2LoopTopKRouter` (`b < b_(8) - eps_bg`, deadlock-free) and full-rank
//! (`rtol = 1e-12`) shrinkage-Fisher `SoftcappedSwiGLU` Zener diode compiler (`inkling::router_and_diode`).

use super::jacobian::{sigmoid_f64, softcapped_gate_fn, softcapped_swiglu};
use super::{
    project_rows_onto_basis, row_subspace_basis, solve_linear_mat, solve_linear_vec,
    InklingCompilerError, INKLING_GATE_SOFTCAP, INKLING_ROUTED_SCALING_FACTOR,
    INKLING_TOP_K_EXPERTS, INKLING_UP_SOFTCAP,
};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};
use portia_core::{CartridgeBank, LayerIndex, VisitIndex};
use portia_numerics::{dot_f64, normalize_unit_vec, StateMatrix};
use serde::{Deserialize, Serialize};

pub use portia_arch::inkling::DeadlockedRouterBiasError;

/// Audit receipt for a candidate post-sigmoid `e_score_correction_bias` value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouterBiasAudit {
    pub candidate_bias: f64,
    pub b_kth: f64,
    pub lower_bound: f64,
    pub upper_bound: f64,
    pub is_deadlocked: bool,
    pub exceeds_bg_ceiling: bool,
    pub reason: String,
}

pub(crate) fn kth_largest(vals: &[f64], k: usize) -> f64 {
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    sorted[k - 1]
}

/// Verify whether `candidate_bias` lies inside the live sub-unit post-sigmoid window
/// `(max(tau8_pos_max - 1, -1), b_(top_k) - eps_bg)`.
pub fn audit_router_bias_candidate(
    candidate_bias: f64,
    base_router_bias: &[f64],
    tau8_pos_max: Option<f64>,
    top_k: usize,
    eps_bg: f64,
) -> Result<RouterBiasAudit, InklingCompilerError> {
    if top_k == 0 || base_router_bias.len() < top_k {
        return Err(InklingCompilerError::InvalidSpec {
            context: "audit_router_bias_candidate",
            reason: format!(
                "expected >= {top_k} base experts (top_k > 0), got {}",
                base_router_bias.len()
            ),
        });
    }
    if !candidate_bias.is_finite()
        || !eps_bg.is_finite()
        || eps_bg < 0.0
        || base_router_bias.iter().any(|b| !b.is_finite())
    {
        return Err(InklingCompilerError::NonFinite {
            context: "audit_router_bias_candidate",
        });
    }
    let b_kth = kth_largest(base_router_bias, top_k);
    let upper = b_kth - eps_bg;
    let lower = tau8_pos_max.map_or(b_kth - 1.0, |tau| tau - 1.0);

    if candidate_bias <= -1.0 || candidate_bias <= lower {
        let reason = format!(
            "post-sigmoid score sigma(z)+b <= {:.4} deadlocks below top-{top_k} threshold ({lower:.4})",
            1.0 + candidate_bias
        );
        return Ok(RouterBiasAudit {
            candidate_bias,
            b_kth,
            lower_bound: lower,
            upper_bound: upper,
            is_deadlocked: true,
            exceeds_bg_ceiling: false,
            reason,
        });
    }
    if candidate_bias >= upper {
        let reason = format!(
            "candidate_bias={candidate_bias:.5} >= b_({top_k})-eps_bg ({upper:.5}); loses 0% background bound"
        );
        return Ok(RouterBiasAudit {
            candidate_bias,
            b_kth,
            lower_bound: lower,
            upper_bound: upper,
            is_deadlocked: false,
            exceeds_bg_ceiling: true,
            reason,
        });
    }
    Ok(RouterBiasAudit {
        candidate_bias,
        b_kth,
        lower_bound: lower,
        upper_bound: upper,
        is_deadlocked: false,
        exceeds_bg_ceiling: false,
        reason: "ok".to_string(),
    })
}

/// Forward outputs of `Inkling2LoopTopKRouter` over an `(N, d)` batch.
#[derive(Debug, Clone, PartialEq)]
pub struct InklingRouterSimulation {
    pub logits: StateMatrix,
    pub topk_weights: Vec<Vec<f64>>,
    pub topk_indices: Vec<Vec<usize>>,
    pub selection_scores: StateMatrix,
}

/// Exact `Inkling2LoopTopKRouter` forward pass in `fp64`:
/// `scores = sigmoid(X * W_router^T)`, `selection_scores = scores + b`, `indices = topk(selection_scores, k)`,
/// `weights = (scores[indices] / (sum(scores[indices]) + 1e-20)) * routed_scaling_factor`.
pub fn simulate_inkling_topk_router(
    hidden_states: &StateMatrix,
    router_weight: &StateMatrix,
    router_bias: &[f64],
    top_k: usize,
    routed_scaling_factor: f64,
) -> Result<InklingRouterSimulation, InklingCompilerError> {
    let n = hidden_states.nrows();
    let d = hidden_states.hidden_dim();
    let e_cnt = router_weight.nrows();
    if router_weight.hidden_dim() != d {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "simulate_inkling_topk_router::router_weight",
            expected: d,
            actual: router_weight.hidden_dim(),
        });
    }
    if router_bias.len() != e_cnt {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "simulate_inkling_topk_router::router_bias",
            expected: e_cnt,
            actual: router_bias.len(),
        });
    }
    if top_k == 0 || top_k > e_cnt {
        return Err(InklingCompilerError::InvalidSpec {
            context: "simulate_inkling_topk_router",
            reason: format!("top_k={top_k} out of 1..={e_cnt}"),
        });
    }

    let x_mat = hidden_states.to_faer();
    let w_mat = router_weight.to_faer();
    let mut logits_faer = Mat::<f64>::zeros(n, e_cnt);
    matmul(
        logits_faer.as_mut(),
        Accum::Replace,
        x_mat.as_ref(),
        w_mat.as_ref().transpose(),
        1.0,
        Par::rayon(0),
    );

    let mut logits_data = Vec::with_capacity(n * e_cnt);
    let mut sel_data = Vec::with_capacity(n * e_cnt);
    let mut topk_weights = Vec::with_capacity(n);
    let mut topk_indices = Vec::with_capacity(n);

    for r in 0..n {
        let mut scores_r = Vec::with_capacity(e_cnt);
        let mut order: Vec<(usize, f64)> = Vec::with_capacity(e_cnt);
        for e in 0..e_cnt {
            let z = logits_faer[(r, e)];
            let s = sigmoid_f64(z);
            let sel = s + router_bias[e];
            logits_data.push(z);
            sel_data.push(sel);
            scores_r.push(s);
            order.push((e, sel));
        }
        order.sort_by(|(ia, va), (ib, vb)| vb.total_cmp(va).then_with(|| ia.cmp(ib)));
        let idx_r: Vec<usize> = order[..top_k].iter().map(|&(idx, _)| idx).collect();
        let gathered: Vec<f64> = idx_r.iter().map(|&idx| scores_r[idx]).collect();
        let sum_g: f64 = gathered.iter().sum::<f64>() + 1e-20;
        let w_r: Vec<f64> = gathered
            .into_iter()
            .map(|g| (g / sum_g) * routed_scaling_factor)
            .collect();
        topk_indices.push(idx_r);
        topk_weights.push(w_r);
    }

    Ok(InklingRouterSimulation {
        logits: StateMatrix::try_new("router_logits", n, e_cnt, logits_data)?,
        topk_weights,
        topk_indices,
        selection_scores: StateMatrix::try_new("router_selection_scores", n, e_cnt, sel_data)?,
    })
}

/// Partition `x_pos` into `1..=max_subcones` genuinely distinct spherical sub-cones via deterministic
/// farthest-first initialization + 20-step spherical k-means.
pub fn split_spherical_subcones(
    x_pos: &StateMatrix,
    max_subcones: usize,
    min_internal_cos: f64,
    min_cluster_size: usize,
) -> Result<Vec<Vec<usize>>, InklingCompilerError> {
    let n = x_pos.nrows();
    let d = x_pos.hidden_dim();
    let min_cs = min_cluster_size.max(1);
    let mut unit: Vec<Vec<f64>> = Vec::with_capacity(n);
    for r in 0..n {
        unit.push(normalize_unit_vec(x_pos.row(r)).ok_or(
            InklingCompilerError::DegenerateReadout {
                context: "split_spherical_subcones",
                reason: format!("zero-norm row {r} in x_pos"),
            },
        )?);
    }
    let all_idx: Vec<usize> = (0..n).collect();
    if max_subcones <= 1 || n < 2 * min_cs {
        return Ok(vec![all_idx]);
    }

    let mean_unit_dir = |indices: &[usize]| -> Option<Vec<f64>> {
        if indices.is_empty() {
            return None;
        }
        let mut sum = vec![0.0_f64; d];
        for &i in indices {
            for j in 0..d {
                sum[j] += unit[i][j];
            }
        }
        normalize_unit_vec(&sum)
    };

    let Some(c1) = mean_unit_dir(&all_idx) else {
        return Ok(vec![all_idx]);
    };
    let c1_sims: Vec<f64> = unit.iter().map(|u| dot_f64(u, &c1)).collect();
    let mut prev_mean_cos = c1_sims.iter().sum::<f64>() / (n as f64);
    let min_cos_1 = c1_sims.iter().copied().fold(f64::INFINITY, f64::min);
    if min_cos_1 >= min_internal_cos {
        return Ok(vec![all_idx]);
    }

    let mut best_groups = vec![all_idx];
    let k_upper = max_subcones.min(n / min_cs);
    for k in 2..=k_upper {
        let first_idx = c1_sims
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let mut centers = vec![unit[first_idx].clone()];
        for _ in 1..k {
            let mut worst_i = 0usize;
            let mut worst_sim = f64::INFINITY;
            for (i, u) in unit.iter().enumerate() {
                let max_sim = centers
                    .iter()
                    .map(|c| dot_f64(u, c))
                    .fold(f64::NEG_INFINITY, f64::max);
                if max_sim < worst_sim {
                    worst_sim = max_sim;
                    worst_i = i;
                }
            }
            centers.push(unit[worst_i].clone());
        }

        let mut labels = vec![0usize; n];
        for _ in 0..20 {
            for (i, u) in unit.iter().enumerate() {
                let mut best_cid = 0usize;
                let mut best_sim = f64::NEG_INFINITY;
                for (cid, c) in centers.iter().enumerate() {
                    let s = dot_f64(u, c);
                    if s > best_sim {
                        best_sim = s;
                        best_cid = cid;
                    }
                }
                labels[i] = best_cid;
            }
            for (cid, center_slot) in centers.iter_mut().enumerate() {
                let members: Vec<usize> = (0..n).filter(|&i| labels[i] == cid).collect();
                if let Some(updated) = mean_unit_dir(&members) {
                    *center_slot = updated;
                }
            }
        }

        let groups: Vec<Vec<usize>> = (0..k)
            .map(|cid| (0..n).filter(|&i| labels[i] == cid).collect::<Vec<_>>())
            .filter(|g| !g.is_empty())
            .collect();
        if groups.len() < k || groups.iter().any(|g| g.len() < min_cs) {
            break;
        }
        let mut g_centers = Vec::with_capacity(k);
        for g in &groups {
            let Some(gc) = mean_unit_dir(g) else {
                return Ok(best_groups);
            };
            g_centers.push(gc);
        }
        let mut max_inter_cos = -1.0_f64;
        for a in 0..k {
            for b in (a + 1)..k {
                max_inter_cos = max_inter_cos.max(dot_f64(&g_centers[a], &g_centers[b]));
            }
        }
        let mut weighted_cos_sum = 0.0_f64;
        let mut min_intra_cos = f64::INFINITY;
        for (g, gc) in groups.iter().zip(&g_centers) {
            for &idx in g {
                let c = dot_f64(&unit[idx], gc);
                weighted_cos_sum += c;
                min_intra_cos = min_intra_cos.min(c);
            }
        }
        let mean_cos = weighted_cos_sum / (n as f64);
        if max_inter_cos >= min_internal_cos || (mean_cos - prev_mean_cos) < 0.015 {
            break;
        }
        best_groups = groups;
        prev_mean_cos = mean_cos;
        if min_intra_cos >= min_internal_cos {
            break;
        }
    }
    Ok(best_groups)
}

mod fisher;
pub(crate) use fisher::{
    add_centered_cov_scaled, add_outer_gram_scaled, mat_row_mean, matvec_faer, slice_rows,
    solve_shrinkage_fisher_gate, solve_up_vector, stats_min_max_mean_std_pop,
};

mod static_router;
pub use static_router::{
    compile_static_moe_router_row, RouterSlotDisposition, StaticRouterOptions,
    StaticRouterRowResult, QUIET_ALCOVE_BG_LOGIT_CEILING,
};
pub(crate) use static_router::{
    effective_bg_logit_ceiling_against_tau8, select_strict_open_window_bias,
};

mod diode;
pub use diode::{
    compile_inkling_zener_diode_slot, CompiledInklingSlot, CompiledInklingSlotBundle, DiodeTargets,
    Gate1SlotDiagnostics, DEFAULT_ZENER_FISHER_GATE_POS, MAX_ZENER_FISHER_GATE_POS,
    MIN_ZENER_FISHER_GATE_POS,
};
use diode::{eval_patch_bank, fit_subcone_bank};

mod conformal;
pub use conformal::{
    evaluate_conformal_diode_repo_cv, evaluate_conformal_diode_repo_cv_with_midpoints,
    shannon_entropy_weighted_kl_from_logits, shannon_entropy_weighted_kl_from_probs,
    verify_disjoint_repo_groups, ConformalGuardAudit, ConformalRepoCvReport,
    EntropyWeightedKlReport, SplitConformalThreshold, DEFAULT_CONFORMAL_ALPHA,
    DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS, MAX_GATE1_CONFORMAL_ALPHA,
};
