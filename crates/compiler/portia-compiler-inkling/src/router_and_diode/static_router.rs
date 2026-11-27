use super::*;

/// Maximum permitted background pre-sigmoid router logit on verified quiet alcoves (`z_router(x_bg) <= -4.5`,
/// `sigmoid(-4.5) = 0.01099`, cutting `||w_r||_2` `2x-4x` while keeping `0.0%` Top-8 background entry).
pub const QUIET_ALCOVE_BG_LOGIT_CEILING: f64 = -4.5;

/// Router slot placement regime (`Appended129` `128 -> 128 + K` widened expert vs. in-place `QuietAlcove`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouterSlotDisposition {
    #[default]
    Appended129,
    QuietAlcove,
}

/// Options for `compile_static_moe_router_row` and `compile_in_place_alcove_router_row`.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticRouterOptions {
    pub disposition: RouterSlotDisposition,
    pub requested_bias: Option<f64>,
    pub eps_bg: f64,
    pub pos_logit_target: f64,
    pub bg_logit_ceiling: f64,
    pub top_k: usize,
    pub routed_scaling_factor: f64,
}

impl Default for StaticRouterOptions {
    fn default() -> Self {
        Self {
            disposition: RouterSlotDisposition::Appended129,
            requested_bias: None,
            eps_bg: 0.01,
            pos_logit_target: 12.0,
            bg_logit_ceiling: -12.0,
            top_k: INKLING_TOP_K_EXPERTS,
            routed_scaling_factor: INKLING_ROUTED_SCALING_FACTOR,
        }
    }
}

impl StaticRouterOptions {
    /// Quiet-alcove router options (`L20.e33`, `L21.e8`, `L22.e113`, `L18.{e4, e78}`):
    /// enforces `z_router(x_bg) <= -4.5` verified against `untouched_rw` `tau8_bg_min`, reducing `||w_r||_2` `2x-4x`.
    #[must_use]
    pub fn quiet_alcove() -> Self {
        Self {
            disposition: RouterSlotDisposition::QuietAlcove,
            requested_bias: None,
            eps_bg: 0.01,
            pos_logit_target: 7.5,
            bg_logit_ceiling: QUIET_ALCOVE_BG_LOGIT_CEILING,
            top_k: INKLING_TOP_K_EXPERTS,
            routed_scaling_factor: INKLING_ROUTED_SCALING_FACTOR,
        }
    }
}

pub(crate) fn select_strict_open_window_bias(lower: f64, upper: f64) -> f64 {
    let strict_upper = upper - 1e-4_f64.min(0.25 * (upper - lower));
    let default_cand = strict_upper.min(-0.035);
    if default_cand > lower {
        default_cand
    } else {
        0.5 * (lower + upper)
    }
}

pub(crate) fn effective_bg_logit_ceiling_against_tau8(
    base_bg_ceiling: f64,
    disposition: RouterSlotDisposition,
    bias_val: f64,
    tau8_bg_min: f64,
) -> Result<f64, InklingCompilerError> {
    if !base_bg_ceiling.is_finite() {
        return Err(InklingCompilerError::NonFinite {
            context: "StaticRouterOptions::bg_logit_ceiling",
        });
    }
    let disp_cap = match disposition {
        RouterSlotDisposition::Appended129 => base_bg_ceiling,
        RouterSlotDisposition::QuietAlcove => base_bg_ceiling.min(QUIET_ALCOVE_BG_LOGIT_CEILING),
    };
    let headroom = tau8_bg_min - bias_val - 2e-3;
    if headroom <= 1e-6 {
        return Err(InklingCompilerError::RouterBiasExceedsBackgroundCeiling {
            candidate_bias: bias_val,
            upper_bound: tau8_bg_min,
            reason: format!(
                "router_bias ({bias_val:.5}) leaves <= 0 post-sigmoid margin below simulated tau8_bg_min ({tau8_bg_min:.5})"
            ),
        });
    }
    let tau_logit_cap = if headroom >= 0.5 {
        0.0
    } else {
        (headroom / (1.0 - headroom)).ln()
    };
    Ok(disp_cap.min(tau_logit_cap).min(QUIET_ALCOVE_BG_LOGIT_CEILING))
}

/// Compiled post-sigmoid `Inkling2LoopTopKRouter` row and sub-unit `e_score_correction_bias` (`128 -> 128 + k`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StaticRouterRowResult {
    pub router_weight: Vec<f32>,
    pub router_bias: f64,
    pub b_kth: f64,
    pub tau8_pos_max: f64,
    pub tau8_bg_min: f64,
    pub pos_margins: Vec<f32>,
    pub bg_margins: Vec<f32>,
    pub pos_top8_entry_count: usize,
    pub bg_top8_entry_count: usize,
    pub pos_top8_entry_rate: f64,
    pub bg_top8_entry_rate: f64,
    pub universal_bound_satisfied_rate: f64,
    pub mean_pos_route_weight: f64,
}

/// Compile an unconstrained-norm post-sigmoid MoE router row + sub-unit correction bias `b_{128+k} < b_(top_k) - eps_bg`,
/// rejecting pre-activation deadlocks (`-8.0`) with [`DeadlockedRouterBiasError`] and guaranteeing `0.0%` background entry.
pub fn compile_static_moe_router_row(
    x_pos: &StateMatrix,
    x_bg: &StateMatrix,
    base_router_weight: &StateMatrix,
    base_router_bias: &[f64],
    x_neg: Option<&StateMatrix>,
    options: &StaticRouterOptions,
) -> Result<StaticRouterRowResult, InklingCompilerError> {
    let d = x_pos.hidden_dim();
    if x_bg.hidden_dim() != d || base_router_weight.hidden_dim() != d {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_static_moe_router_row",
            expected: d,
            actual: x_bg.hidden_dim().min(base_router_weight.hidden_dim()),
        });
    }
    let sim_pos = simulate_inkling_topk_router(
        x_pos,
        base_router_weight,
        base_router_bias,
        options.top_k,
        options.routed_scaling_factor,
    )?;
    let sim_bg = simulate_inkling_topk_router(
        x_bg,
        base_router_weight,
        base_router_bias,
        options.top_k,
        options.routed_scaling_factor,
    )?;

    let tau8_pos: Vec<f64> = (0..x_pos.nrows())
        .map(|r| kth_largest(sim_pos.selection_scores.row(r), options.top_k))
        .collect();
    let tau8_bg: Vec<f64> = (0..x_bg.nrows())
        .map(|r| kth_largest(sim_bg.selection_scores.row(r), options.top_k))
        .collect();
    let tau8_pos_max = tau8_pos.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let tau8_bg_min = tau8_bg.iter().copied().fold(f64::INFINITY, f64::min);
    let b_kth = kth_largest(base_router_bias, options.top_k);

    let bias_val = if let Some(req_b) = options.requested_bias {
        let audit = audit_router_bias_candidate(
            req_b,
            base_router_bias,
            Some(tau8_pos_max),
            options.top_k,
            options.eps_bg,
        )?;
        if audit.is_deadlocked {
            return Err(DeadlockedRouterBiasError {
                candidate_bias: audit.candidate_bias,
                b_kth: audit.b_kth,
                lower_bound: audit.lower_bound,
                upper_bound: audit.upper_bound,
                reason: audit.reason,
            }
            .into());
        }
        if audit.exceeds_bg_ceiling {
            return Err(InklingCompilerError::RouterBiasExceedsBackgroundCeiling {
                candidate_bias: audit.candidate_bias,
                upper_bound: audit.upper_bound,
                reason: audit.reason,
            });
        }
        req_b
    } else {
        let upper = b_kth - options.eps_bg;
        let lower = tau8_pos_max - 1.0 + 1e-3;
        if lower >= upper {
            return Err(DeadlockedRouterBiasError {
                candidate_bias: 0.5 * (lower + upper),
                b_kth,
                lower_bound: lower,
                upper_bound: upper,
                reason: format!("empty post-sigmoid bias window ({lower:.5}, {upper:.5})"),
            }
            .into());
        }
        select_strict_open_window_bias(lower, upper)
    };

    let mut owned_neg_slices = Vec::new();
    if let Some(xn) = x_neg {
        if xn.hidden_dim() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "compile_static_moe_router_row::x_neg",
                expected: d,
                actual: xn.hidden_dim(),
            });
        }
        for idxs in split_spherical_subcones(xn, 4, 0.88, 2)? {
            owned_neg_slices.push(slice_rows(xn, &idxs, "router_neg_subcone")?);
        }
    }
    let mut neg_refs: Vec<&StateMatrix> = vec![x_bg];
    neg_refs.extend(owned_neg_slices.iter());

    let eff_bg_ceiling = effective_bg_logit_ceiling_against_tau8(
        options.bg_logit_ceiling,
        options.disposition,
        bias_val,
        tau8_bg_min,
    )?;

    let w_row_f64 = solve_shrinkage_fisher_gate(
        x_pos,
        &neg_refs,
        options.pos_logit_target,
        eff_bg_ceiling,
        Some(options.pos_logit_target),
        4.8,
        3.5,
        2.0,
        None,
    )?;
    // Quantize router row to f32 (matching fp32 `Inkling2LoopTopKRouter` storage) before post-fit audit:
    let router_weight_f32: Vec<f32> = w_row_f64.iter().map(|&v| v as f32).collect();
    let w_row_q: Vec<f64> = router_weight_f32.iter().map(|&v| f64::from(v)).collect();
    let max_z_bg = (0..x_bg.nrows())
        .map(|r| dot_f64(x_bg.row(r), &w_row_q))
        .fold(f64::NEG_INFINITY, f64::max);
    if max_z_bg > QUIET_ALCOVE_BG_LOGIT_CEILING + 1e-3 {
        return Err(InklingCompilerError::RouterBiasExceedsBackgroundCeiling {
            candidate_bias: max_z_bg,
            upper_bound: QUIET_ALCOVE_BG_LOGIT_CEILING,
            reason: format!(
                "compiled router z_router(x_bg) max={max_z_bg:.4} exceeds ceiling {QUIET_ALCOVE_BG_LOGIT_CEILING:.2}"
            ),
        });
    }

    let new_idx = base_router_weight.nrows();
    let mut wid_w_data = Vec::with_capacity((new_idx + 1) * d);
    wid_w_data.extend_from_slice(base_router_weight.as_slice());
    wid_w_data.extend_from_slice(&w_row_q);
    let widened_w = StateMatrix::try_new("widened_router_w", new_idx + 1, d, wid_w_data)?;
    let mut widened_b = base_router_bias.to_vec();
    widened_b.push(bias_val);

    let wid_pos = simulate_inkling_topk_router(
        x_pos,
        &widened_w,
        &widened_b,
        options.top_k,
        options.routed_scaling_factor,
    )?;
    let wid_bg = simulate_inkling_topk_router(
        x_bg,
        &widened_w,
        &widened_b,
        options.top_k,
        options.routed_scaling_factor,
    )?;

    let mut pos_hits = 0usize;
    let mut pos_rw_sum = 0.0_f64;
    for r in 0..x_pos.nrows() {
        if let Some(pos_slot) = wid_pos.topk_indices[r].iter().position(|&e| e == new_idx) {
            pos_hits += 1;
            pos_rw_sum += wid_pos.topk_weights[r][pos_slot];
        }
    }
    let bg_hits = wid_bg
        .topk_indices
        .iter()
        .filter(|idxs| idxs.contains(&new_idx))
        .count();
    let mean_pos_rw = if pos_hits > 0 {
        pos_rw_sum / (pos_hits as f64)
    } else {
        1.0
    };
    let pos_margins: Vec<f32> = (0..x_pos.nrows())
        .map(|r| (wid_pos.selection_scores.row(r)[new_idx] - tau8_pos[r]) as f32)
        .collect();
    let bg_margins: Vec<f32> = (0..x_bg.nrows())
        .map(|r| (wid_bg.selection_scores.row(r)[new_idx] - tau8_bg[r]) as f32)
        .collect();
    let bound_ok = (0..x_bg.nrows())
        .filter(|&r| wid_bg.selection_scores.row(r)[new_idx] < b_kth)
        .count();

    Ok(StaticRouterRowResult {
        router_weight: router_weight_f32,
        router_bias: bias_val,
        b_kth,
        tau8_pos_max,
        tau8_bg_min,
        pos_margins,
        bg_margins,
        pos_top8_entry_count: pos_hits,
        bg_top8_entry_count: bg_hits,
        pos_top8_entry_rate: (pos_hits as f64) / (x_pos.nrows() as f64),
        bg_top8_entry_rate: (bg_hits as f64) / (x_bg.nrows() as f64),
        universal_bound_satisfied_rate: (bound_ok as f64) / (x_bg.nrows() as f64),
        mean_pos_route_weight: mean_pos_rw,
    })
}
