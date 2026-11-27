use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn compile_in_place_alcove_router_row(
    x_pos: &StateMatrix,
    x_bg: &StateMatrix,
    neg_blocks: &[&StateMatrix],
    base_router_weight: &StateMatrix,
    base_router_bias: &[f64],
    patched_set: &BTreeSet<usize>,
    options: &StaticRouterOptions,
) -> Result<(Vec<f32>, f64, f64), InklingCompilerError> {
    let e_cnt = base_router_weight.nrows();
    let untouched_biases: Vec<f64> = base_router_bias
        .iter()
        .enumerate()
        .filter(|(idx, _)| !patched_set.contains(idx))
        .map(|(_, &b)| b)
        .collect();
    if options.top_k == 0 || untouched_biases.len() < options.top_k {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_in_place_alcove_router_row",
            reason: format!(
                "layer with {e_cnt} experts and {} patched alcoves leaves {} untouched experts (< top_k={})",
                patched_set.len(),
                untouched_biases.len(),
                options.top_k
            ),
        });
    }
    let b_kth_untouched = kth_largest(&untouched_biases, options.top_k);

    // Measure `tau8_pos_max` against the untouched native experts so our bias guarantees Top-K entry:
    let mut untouched_rw_data = Vec::with_capacity(untouched_biases.len() * x_pos.hidden_dim());
    for idx in 0..e_cnt {
        if !patched_set.contains(&idx) {
            untouched_rw_data.extend_from_slice(base_router_weight.row(idx));
        }
    }
    let untouched_rw = StateMatrix::try_new(
        "untouched_router_w",
        untouched_biases.len(),
        x_pos.hidden_dim(),
        untouched_rw_data,
    )?;
    let sim_pos = simulate_inkling_topk_router(
        x_pos,
        &untouched_rw,
        &untouched_biases,
        options.top_k,
        options.routed_scaling_factor,
    )?;
    let sim_bg = simulate_inkling_topk_router(
        x_bg,
        &untouched_rw,
        &untouched_biases,
        options.top_k,
        options.routed_scaling_factor,
    )?;
    let tau8_pos_max = (0..x_pos.nrows())
        .map(|r| kth_largest(sim_pos.selection_scores.row(r), options.top_k))
        .fold(f64::NEG_INFINITY, f64::max);
    let tau8_bg_min = (0..x_bg.nrows())
        .map(|r| kth_largest(sim_bg.selection_scores.row(r), options.top_k))
        .fold(f64::INFINITY, f64::min);

    let upper = b_kth_untouched - options.eps_bg;
    let lower = (tau8_pos_max - 1.0 + 1e-3).max(-1.0 + 1e-4);
    let bias_val = if let Some(req_b) = options.requested_bias {
        if !req_b.is_finite() {
            return Err(InklingCompilerError::NonFinite {
                context: "compile_in_place_alcove_router_row::requested_bias",
            });
        }
        if req_b <= -1.0 || req_b <= tau8_pos_max - 1.0 {
            return Err(DeadlockedRouterBiasError {
                candidate_bias: req_b,
                b_kth: b_kth_untouched,
                lower_bound: tau8_pos_max - 1.0,
                upper_bound: upper,
                reason: format!(
                    "alcove router_bias={req_b:.4} deadlocks below post-sigmoid top-{} window",
                    options.top_k
                ),
            }
            .into());
        }
        if req_b >= upper {
            return Err(InklingCompilerError::RouterBiasExceedsBackgroundCeiling {
                candidate_bias: req_b,
                upper_bound: upper,
                reason: format!(
                    "alcove router_bias={req_b:.5} >= untouched b_({}) - eps_bg ({upper:.5})",
                    options.top_k
                ),
            });
        }
        req_b
    } else {
        if lower >= upper {
            return Err(DeadlockedRouterBiasError {
                candidate_bias: 0.5 * (lower + upper),
                b_kth: b_kth_untouched,
                lower_bound: lower,
                upper_bound: upper,
                reason: format!("empty post-sigmoid alcove bias window ({lower:.5}, {upper:.5})"),
            }
            .into());
        }
        select_strict_open_window_bias(lower, upper)
    };

    let eff_bg_ceiling = effective_bg_logit_ceiling_against_tau8(
        options.bg_logit_ceiling,
        options.disposition,
        bias_val,
        tau8_bg_min,
    )?;

    let mut all_negs: Vec<&StateMatrix> = Vec::with_capacity(1 + neg_blocks.len());
    all_negs.push(x_bg);
    all_negs.extend_from_slice(neg_blocks);

    let w_row_f64 = solve_shrinkage_fisher_gate(
        x_pos,
        &all_negs,
        options.pos_logit_target,
        eff_bg_ceiling,
        Some(options.pos_logit_target),
        4.8,
        3.5,
        2.0,
        None,
    )?;
    let w_row_f32: Vec<f32> = w_row_f64.into_iter().map(|v| v as f32).collect();
    let w_row_q: Vec<f64> = w_row_f32.iter().map(|&v| f64::from(v)).collect();
    let max_z_bg = (0..x_bg.nrows())
        .map(|r| dot_f64(x_bg.row(r), &w_row_q))
        .fold(f64::NEG_INFINITY, f64::max);
    if max_z_bg > QUIET_ALCOVE_BG_LOGIT_CEILING + 1e-3
        || sigmoid_f64(max_z_bg) + bias_val >= tau8_bg_min
    {
        return Err(InklingCompilerError::RouterBiasExceedsBackgroundCeiling {
            candidate_bias: max_z_bg,
            upper_bound: QUIET_ALCOVE_BG_LOGIT_CEILING,
            reason: format!(
                "alcove z_router(x_bg)={max_z_bg:.4} violates <= -4.5 or exceeds untouched tau8_bg_min={tau8_bg_min:.5}"
            ),
        });
    }
    Ok((w_row_f32, bias_val, b_kth_untouched))
}
