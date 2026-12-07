//! Fit a post-convolution sidecar against measured predecessor Coda margins.
//! Inputs and gradients belong to the same cursor and installed predecessor.
use super::{dot_f64, empirical_outlier_coords_for_dim, l2_norm, project_orthogonal_two_pass};
use crate::router_and_diode::DEFAULT_ZENER_FISHER_GATE_POS;
use crate::{
    softcapped_gate_fn, softcapped_swiglu, InklingCompilerError, INKLING_GATE_SOFTCAP,
    INKLING_UP_SOFTCAP,
};
use portia_arch::wire::WireSlotEntryJson;
use portia_numerics::StateMatrix;

pub struct MarginDeficitFit<'a> {
    pub receiver_inputs: &'a StateMatrix,
    /// Gradient of the softcapped preferred-minus-competitor margin with respect
    /// to the post-convolution residual at the receiver.
    pub margin_cotangents: &'a StateMatrix,
    pub predecessor_margins: &'a [f64],
    pub target_margin: f64,
    pub protected_queries: &'a [Vec<f64>],
    pub masked_coords: &'a [usize],
}

#[derive(Debug)]
pub enum MarginDeficitSolution {
    NativeSufficient,
    Fitted {
        entry: WireSlotEntryJson,
        /// Maximum error of the *linearized* Coda response using the serialized
        /// weights. Deployed and Guard margins require a physical forward.
        max_fit_error: f64,
    },
}

fn invalid(reason: impl Into<String>) -> InklingCompilerError {
    InklingCompilerError::InvalidSpec {
        context: "fit_margin_deficit_slot",
        reason: reason.into(),
    }
}

/// Invert both factors of the saturating Zener envelope on Fit cursors. Solve
/// the receiver least-squares system once for both projections. Already-clear
/// states train a closed gate and zero up drive.
pub fn fit_margin_deficit_slot(
    fit: MarginDeficitFit<'_>,
    slot_lo: usize,
    pass_scale: [f32; 3],
) -> Result<MarginDeficitSolution, InklingCompilerError> {
    let inputs = fit.receiver_inputs;
    let gradients = fit.margin_cotangents;
    let n = inputs.nrows();
    let d = inputs.hidden_dim();
    if n == 0
        || d == 0
        || gradients.nrows() != n
        || gradients.hidden_dim() != d
        || fit.predecessor_margins.len() != n
    {
        return Err(invalid(
            "Fit states, margins and cotangents must have matching nonempty shapes",
        ));
    }
    if !fit.target_margin.is_finite()
        || fit.target_margin.abs() >= 60.0
        || fit
            .predecessor_margins
            .iter()
            .any(|m| !m.is_finite() || m.abs() > 60.0)
        || fit.masked_coords.iter().any(|&i| i >= d)
        || fit
            .protected_queries
            .iter()
            .any(|q| q.len() != d || q.iter().any(|v| !v.is_finite()))
        || pass_scale.iter().any(|&v| !v.is_finite() || v < 0.0)
    {
        return Err(invalid(
            "invalid Coda margin, reader query, coordinate mask or pass scale",
        ));
    }
    let deficits: Vec<_> = fit
        .predecessor_margins
        .iter()
        .map(|margin| (fit.target_margin - margin).max(0.0))
        .collect();
    if deficits.iter().all(|&value| value == 0.0) {
        return Ok(MarginDeficitSolution::NativeSufficient);
    }
    let mut direction = vec![0.0; d];
    for (row, &deficit) in deficits.iter().enumerate() {
        for (v, grad) in direction.iter_mut().zip(gradients.row(row)) {
            *v += grad * deficit;
        }
    }
    let mut masked = fit.masked_coords.to_vec();
    masked.extend_from_slice(empirical_outlier_coords_for_dim(d));
    masked.sort_unstable();
    masked.dedup();
    let mut direction =
        project_orthogonal_two_pass(&direction, fit.protected_queries, &masked, 1e-12)?;
    let norm = l2_norm(&direction);
    if !norm.is_finite() || norm <= 1e-12 {
        return Err(invalid(
            "Fit cotangent vanishes in the protected reader nullspace",
        ));
    }
    for w in &mut direction {
        *w /= norm;
    }
    // Keep the gate inside Inkling's Zener Fisher window (`g_pos = 3.4 in [0.8, 4.2]`)
    // and keep the up activation near its linear region by factoring the largest
    // required correction into the output column.
    let active_gate = DEFAULT_ZENER_FISHER_GATE_POS;
    let gate_factor = softcapped_gate_fn(active_gate, INKLING_GATE_SOFTCAP);
    let mut required_up = Vec::with_capacity(n);
    for (i, &deficit) in deficits.iter().enumerate() {
        let gain = dot_f64(gradients.row(i), &direction);
        let target = if deficit == 0.0 {
            0.0
        } else if gain.abs() > 1e-12 {
            deficit / (gain * gate_factor)
        } else {
            return Err(invalid(
                "a deficient Fit cursor has zero projected Coda gain",
            ));
        };
        required_up.push(target);
    }
    let scale = required_up.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let up_targets: Vec<_> = required_up
        .iter()
        .map(|&a| INKLING_UP_SOFTCAP * (a / scale / INKLING_UP_SOFTCAP).atanh())
        .collect();
    let gate_targets: Vec<_> = deficits
        .iter()
        .map(|&v| if v == 0.0 { -8.5 } else { active_gate })
        .collect();
    let svd = inputs
        .to_faer()
        .thin_svd()
        .map_err(|_| invalid("receiver SVD did not converge"))?;
    let singular = svd.S().column_vector();
    let cutoff = 1e-10 * singular[0];
    let solve = |target: &[f64]| {
        let mut weights = vec![0.0; d];
        for k in 0..singular.nrows() {
            if singular[k] <= cutoff {
                continue;
            }
            let amplitude = (0..n).map(|i| svd.U()[(i, k)] * target[i]).sum::<f64>() / singular[k];
            for (j, w) in weights.iter_mut().enumerate() {
                *w += amplitude * svd.V()[(j, k)];
            }
        }
        weights.into_iter().map(|v| v as f32).collect::<Vec<_>>()
    };
    let wg = solve(&gate_targets);
    let wu = solve(&up_targets);
    let wd: Vec<_> = direction.iter().map(|v| (v * scale) as f32).collect();
    if wg.iter().chain(&wu).chain(&wd).any(|v| !v.is_finite()) {
        return Err(invalid("Fit produced a nonfinite slot coefficient"));
    }
    let project =
        |x: &[f64], w: &[f32]| x.iter().zip(w).map(|(a, b)| a * f64::from(*b)).sum::<f64>();
    let mut max_fit_error = 0.0_f64;
    for (i, &deficit) in deficits.iter().enumerate() {
        let x = inputs.row(i);
        let gain = project(gradients.row(i), &wd);
        let act = softcapped_swiglu(
            project(x, &wg),
            project(x, &wu),
            INKLING_GATE_SOFTCAP,
            INKLING_UP_SOFTCAP,
        );
        let predicted_delta: f64 = act * gain;
        if !predicted_delta.is_finite()
            || (deficit > 0.0 && predicted_delta <= 0.0)
            || (deficit == 0.0 && (act.abs() * scale > 1e-4 || predicted_delta.abs() > 1e-4))
        {
            return Err(invalid(
                "Fit envelope cannot separate a deficient cursor from protected controls",
            ));
        }
        let error = (predicted_delta - deficit).abs();
        // The FP32 round trip can perturb a representable solution. Incompatible
        // labels sharing a receiver state must not publish an averaged correction.
        if error > 1e-4 * deficit.max(1.0) {
            return Err(invalid(format!(
                "Fit slot misses the measured deficit at cursor {i} (target {deficit}, linearized {predicted_delta})"
            )));
        }
        max_fit_error = max_fit_error.max(error);
    }
    let slot_hi = slot_lo
        .checked_add(1)
        .ok_or_else(|| invalid("slot index overflow"))?;
    let entry = WireSlotEntryJson {
        slot_lo,
        slot_hi,
        w_gate: vec![wg],
        w_up: vec![wu],
        w_down: wd.into_iter().map(|v| vec![v]).collect(),
        router_weights: None,
        router_biases: None,
        post_conv_calibrated: true,
        pass_scale,
    };
    verify_zener_slot_entry_monotonic_ramp(&entry, inputs, gradients, &deficits)?;
    Ok(MarginDeficitSolution::Fitted {
        entry,
        max_fit_error,
    })
}

/// Fit a co-directional `2`-slot Zener margin-deficit ramp (`g_pos = [2.2, 3.4]` inside `[0.8, 4.2]`),
/// splitting Coda deficit correction across two positive-activation Zener slots so large positive
/// inputs grow monotonically toward saturation rather than self-canceling to `~0`.
pub fn fit_two_slot_zener_margin_deficit(
    fit: MarginDeficitFit<'_>,
    slot_lo: usize,
    pass_scale: [f32; 3],
) -> Result<MarginDeficitSolution, InklingCompilerError> {
    let inputs = fit.receiver_inputs;
    let gradients = fit.margin_cotangents;
    let n = inputs.nrows();
    let d = inputs.hidden_dim();
    if n == 0
        || d == 0
        || gradients.nrows() != n
        || gradients.hidden_dim() != d
        || fit.predecessor_margins.len() != n
    {
        return Err(invalid(
            "Fit states, margins and cotangents must have matching nonempty shapes",
        ));
    }
    if !fit.target_margin.is_finite()
        || fit.target_margin.abs() >= 60.0
        || fit
            .predecessor_margins
            .iter()
            .any(|m| !m.is_finite() || m.abs() > 60.0)
        || fit.masked_coords.iter().any(|&i| i >= d)
        || fit
            .protected_queries
            .iter()
            .any(|q| q.len() != d || q.iter().any(|v| !v.is_finite()))
        || pass_scale.iter().any(|&v| !v.is_finite() || v < 0.0)
    {
        return Err(invalid(
            "invalid Coda margin, reader query, coordinate mask or pass scale",
        ));
    }
    let deficits: Vec<_> = fit
        .predecessor_margins
        .iter()
        .map(|margin| (fit.target_margin - margin).max(0.0))
        .collect();
    if deficits.iter().all(|&value| value == 0.0) {
        return Ok(MarginDeficitSolution::NativeSufficient);
    }
    let mut direction = vec![0.0; d];
    for (row, &deficit) in deficits.iter().enumerate() {
        for (v, grad) in direction.iter_mut().zip(gradients.row(row)) {
            *v += grad * deficit;
        }
    }
    let mut masked = fit.masked_coords.to_vec();
    masked.extend_from_slice(empirical_outlier_coords_for_dim(d));
    masked.sort_unstable();
    masked.dedup();
    let mut direction =
        project_orthogonal_two_pass(&direction, fit.protected_queries, &masked, 1e-12)?;
    let norm = l2_norm(&direction);
    if !norm.is_finite() || norm <= 1e-12 {
        return Err(invalid(
            "Fit cotangent vanishes in the protected reader nullspace",
        ));
    }
    for w in &mut direction {
        *w /= norm;
    }

    let slot_gates = [2.2_f64, DEFAULT_ZENER_FISHER_GATE_POS];
    let gate_factors = [
        softcapped_gate_fn(slot_gates[0], INKLING_GATE_SOFTCAP),
        softcapped_gate_fn(slot_gates[1], INKLING_GATE_SOFTCAP),
    ];
    let svd = inputs
        .to_faer()
        .thin_svd()
        .map_err(|_| invalid("receiver SVD did not converge"))?;
    let singular = svd.S().column_vector();
    let cutoff = 1e-10 * singular[0];
    let solve = |target: &[f64]| {
        let mut weights = vec![0.0; d];
        for k in 0..singular.nrows() {
            if singular[k] <= cutoff {
                continue;
            }
            let amplitude = (0..n).map(|i| svd.U()[(i, k)] * target[i]).sum::<f64>() / singular[k];
            for (j, w) in weights.iter_mut().enumerate() {
                *w += amplitude * svd.V()[(j, k)];
            }
        }
        weights.into_iter().map(|v| v as f32).collect::<Vec<_>>()
    };

    let mut w_gate = Vec::with_capacity(2);
    let mut w_up = Vec::with_capacity(2);
    let mut slot_scales = [0.0_f64; 2];
    for s in 0..2 {
        let mut req_up = Vec::with_capacity(n);
        for (i, &deficit) in deficits.iter().enumerate() {
            let gain = dot_f64(gradients.row(i), &direction);
            let half_def = 0.5 * deficit;
            let target = if half_def == 0.0 {
                0.0
            } else if gain.abs() > 1e-12 {
                half_def / (gain * gate_factors[s])
            } else {
                return Err(invalid(
                    "a deficient Fit cursor has zero projected Coda gain",
                ));
            };
            req_up.push(target);
        }
        let sc = req_up.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        slot_scales[s] = sc;
        let up_targets: Vec<_> = req_up
            .iter()
            .map(|&a| INKLING_UP_SOFTCAP * (a / sc / INKLING_UP_SOFTCAP).atanh())
            .collect();
        let gate_targets: Vec<_> = deficits
            .iter()
            .map(|&v| if v == 0.0 { -8.5 } else { slot_gates[s] })
            .collect();
        let wg_s = solve(&gate_targets);
        let wu_s = solve(&up_targets);
        if wg_s.iter().chain(&wu_s).any(|v| !v.is_finite()) {
            return Err(invalid("Fit produced a nonfinite 2-slot coefficient"));
        }
        w_gate.push(wg_s);
        w_up.push(wu_s);
    }

    let w_down: Vec<Vec<f32>> = direction
        .iter()
        .map(|&v| vec![(v * slot_scales[0]) as f32, (v * slot_scales[1]) as f32])
        .collect();
    if w_down.iter().flatten().any(|v| !v.is_finite()) {
        return Err(invalid("Fit produced a nonfinite 2-slot w_down"));
    }

    let slot_hi = slot_lo
        .checked_add(2)
        .ok_or_else(|| invalid("slot index overflow"))?;
    let entry = WireSlotEntryJson {
        slot_lo,
        slot_hi,
        w_gate,
        w_up,
        w_down,
        router_weights: None,
        router_biases: None,
        post_conv_calibrated: true,
        pass_scale,
    };

    let project =
        |x: &[f64], w: &[f32]| x.iter().zip(w).map(|(a, b)| a * f64::from(*b)).sum::<f64>();
    let max_scale = slot_scales[0].max(slot_scales[1]);
    let mut max_fit_error = 0.0_f64;
    for (i, &deficit) in deficits.iter().enumerate() {
        let x = inputs.row(i);
        let mut predicted_delta = 0.0_f64;
        let mut abs_act_sum = 0.0_f64;
        for s in 0..2 {
            let wd_s: Vec<f32> = entry.w_down.iter().map(|r| r[s]).collect();
            let gain = project(gradients.row(i), &wd_s);
            let act = softcapped_swiglu(
                project(x, &entry.w_gate[s]),
                project(x, &entry.w_up[s]),
                INKLING_GATE_SOFTCAP,
                INKLING_UP_SOFTCAP,
            );
            abs_act_sum += act.abs();
            predicted_delta += act * gain;
        }
        if !predicted_delta.is_finite()
            || (deficit > 0.0 && predicted_delta <= 0.0)
            || (deficit == 0.0 && (abs_act_sum * max_scale > 1e-4 || predicted_delta.abs() > 1e-4))
        {
            return Err(invalid(
                "2-slot Fit envelope cannot separate a deficient cursor from protected controls",
            ));
        }
        let error = (predicted_delta - deficit).abs();
        if error > 1e-4 * deficit.max(1.0) {
            return Err(invalid(format!(
                "2-slot Fit misses measured deficit at cursor {i} (target {deficit}, linearized {predicted_delta})"
            )));
        }
        max_fit_error = max_fit_error.max(error);
    }
    verify_zener_slot_entry_monotonic_ramp(&entry, inputs, gradients, &deficits)?;
    Ok(MarginDeficitSolution::Fitted {
        entry,
        max_fit_error,
    })
}

/// Verify that a `1..=K`-slot Zener `WireSlotEntryJson` uses co-directional `w_down` columns and
/// produces a strictly positive, monotonically non-decreasing Coda response along positive input
/// rays `lambda * x` (`lambda in [1, 2, 4, 16]`), rejecting subtracted saturated Zener hinges that
/// self-cancel toward `0` on large inputs.
pub fn verify_zener_slot_entry_monotonic_ramp(
    entry: &WireSlotEntryJson,
    inputs: &StateMatrix,
    cotangents: &StateMatrix,
    deficits: &[f64],
) -> Result<(), InklingCompilerError> {
    let span = entry.w_gate.len();
    let d = inputs.hidden_dim();
    if span == 0
        || entry.w_up.len() != span
        || entry.w_down.len() != d
        || entry.w_down.iter().any(|r| r.len() != span)
        || inputs.nrows() != cotangents.nrows()
        || cotangents.hidden_dim() != d
        || deficits.len() != inputs.nrows()
    {
        return Err(invalid("invalid Zener slot entry dimensions for ramp audit"));
    }
    let wd_cols: Vec<Vec<f64>> = (0..span)
        .map(|s| entry.w_down.iter().map(|r| f64::from(r[s])).collect())
        .collect();
    let n0 = l2_norm(&wd_cols[0]);
    if n0 <= 1e-12 {
        return Err(invalid("Zener slot 0 has zero-norm w_down"));
    }
    for (s, col) in wd_cols.iter().enumerate().skip(1) {
        let ns = l2_norm(col);
        if ns <= 1e-12 || dot_f64(&wd_cols[0], col) <= 0.0 {
            return Err(invalid(format!(
                "Zener slot {s} w_down is non-positive or anti-aligned with slot 0 (subtracting saturated Zener hinges cancels on large inputs)"
            )));
        }
    }

    let project =
        |x: &[f64], w: &[f32]| x.iter().zip(w).map(|(a, b)| a * f64::from(*b)).sum::<f64>();
    for (i, &deficit) in deficits.iter().enumerate() {
        if deficit <= 0.0 {
            continue;
        }
        let x = inputs.row(i);
        let grad = cotangents.row(i);
        let mut prev_resp = 0.0_f64;
        for (step_idx, lambda) in [1.0_f64, 2.0, 4.0, 16.0].into_iter().enumerate() {
            let mut resp = 0.0_f64;
            for (s, wd_col) in wd_cols.iter().enumerate() {
                let g = lambda * project(x, &entry.w_gate[s]);
                let u = lambda * project(x, &entry.w_up[s]);
                let act = softcapped_swiglu(g, u, INKLING_GATE_SOFTCAP, INKLING_UP_SOFTCAP);
                let slot_delta = act * dot_f64(grad, wd_col);
                if slot_delta <= 0.0 {
                    return Err(invalid(format!(
                        "Zener slot {s} produced non-positive Coda delta ({slot_delta}) at cursor {i}, lambda={lambda}"
                    )));
                }
                resp += slot_delta;
            }
            if step_idx > 0 && resp + 1e-6 * prev_resp.abs().max(1.0) < prev_resp {
                return Err(invalid(format!(
                    "Zener ramp lost monotonicity at cursor {i} between ray scales (prev={prev_resp}, curr={resp} at lambda={lambda})"
                )));
            }
            prev_resp = resp;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::merge_outlier_coords_with_empirical;

    #[test]
    fn fit_matches_each_softcapped_deficit_and_spares_clear_cursors() {
        let inputs = StateMatrix::from_rows(
            "fit",
            &[
                vec![1., 0., 0., 0.],
                vec![0., 1., 0., 0.],
                vec![0., 0., 1., 0.],
            ],
        )
        .unwrap();
        let gradients =
            StateMatrix::from_rows("cotangent", &vec![vec![1., 1., 1., 1.]; 3]).unwrap();
        let fit = MarginDeficitFit {
            receiver_inputs: &inputs,
            margin_cotangents: &gradients,
            predecessor_margins: &[-2., -0.5, 2.],
            target_margin: 1.,
            protected_queries: &[vec![0., 1., 1., 0.]],
            masked_coords: &[3],
        };
        let MarginDeficitSolution::Fitted {
            entry,
            max_fit_error,
        } = fit_margin_deficit_slot(fit, 1, [0., 0., 1.]).unwrap()
        else {
            panic!("mixed deficits require a fitted slot")
        };
        assert!(max_fit_error < 1e-6);
        assert_eq!(entry.w_down[3][0], 0.);
        assert!((f64::from(entry.w_down[1][0]) + f64::from(entry.w_down[2][0])).abs() < 1e-12);
        assert_eq!(entry.pass_scale, [0., 0., 1.]);
        assert!(entry.post_conv_calibrated);
        let actual = |i: usize| {
            let scalar = softcapped_swiglu(
                f64::from(entry.w_gate[0][i]),
                f64::from(entry.w_up[0][i]),
                4.,
                25.,
            );
            scalar * entry.w_down.iter().map(|r| f64::from(r[0])).sum::<f64>()
        };
        assert!((actual(0) - 3.).abs() < 1e-6);
        assert!((actual(1) - 1.5).abs() < 1e-6);
        assert!(actual(2).abs() < 1e-9);
        // Active gate targets must lie at `3.4` inside Zener Fisher window `[0.8, 4.2]`:
        assert!((f64::from(entry.w_gate[0][0]) - 3.4).abs() < 1e-5);
        assert!((0.8..=4.2).contains(&f64::from(entry.w_gate[0][0])));
    }

    #[test]
    fn two_slot_zener_ramp_grows_monotonically_while_subtracted_zener_hinges_are_rejected() {
        let inputs = StateMatrix::from_rows(
            "fit2",
            &[
                vec![1., 0., 0., 0.],
                vec![0., 1., 0., 0.],
                vec![0., 0., 1., 0.],
            ],
        )
        .unwrap();
        let gradients =
            StateMatrix::from_rows("cotangent2", &vec![vec![1., 1., 1., 1.]; 3]).unwrap();
        let fit = MarginDeficitFit {
            receiver_inputs: &inputs,
            margin_cotangents: &gradients,
            predecessor_margins: &[-2., -0.5, 2.],
            target_margin: 1.,
            protected_queries: &[vec![0., 1., 1., 0.]],
            masked_coords: &[3],
        };
        let MarginDeficitSolution::Fitted {
            entry,
            max_fit_error,
        } = fit_two_slot_zener_margin_deficit(fit, 4, [0., 0., 1.]).unwrap()
        else {
            panic!("expected 2-slot Zener fit")
        };
        assert_eq!((entry.slot_lo, entry.slot_hi), (4, 6));
        assert!(max_fit_error < 1e-5);

        let eval_ray = |e: &WireSlotEntryJson, cursor: usize, lambda: f64| -> f64 {
            let mut sum = 0.0_f64;
            for s in 0..e.w_gate.len() {
                let g = lambda * f64::from(e.w_gate[s][cursor]);
                let u = lambda * f64::from(e.w_up[s][cursor]);
                let gain: f64 = e.w_down.iter().map(|r| f64::from(r[s])).sum();
                sum += softcapped_swiglu(g, u, 4.0, 25.0) * gain;
            }
            sum
        };
        let r1 = eval_ray(&entry, 0, 1.0);
        let r4 = eval_ray(&entry, 0, 4.0);
        let r32 = eval_ray(&entry, 0, 32.0);
        assert!((r1 - 3.0).abs() < 1e-5);
        assert!(r4 > r1 && r32 >= r4, "co-directional 2-slot ramp must stay monotonic: {r1} -> {r4} -> {r32}");
        assert!(eval_ray(&entry, 2, 1.0).abs() < 1e-8);

        // Witness: subtracting two saturated Zener hinges (`w_down[:, 1] == -w_down[:, 0]`) cancels toward ~0 at large lambda and must be rejected!
        let mut cancelling = entry.clone();
        cancelling.w_gate[0][0] = 2.0;
        cancelling.w_gate[1][0] = 3.4;
        cancelling.w_up[1] = cancelling.w_up[0].clone();
        for row in &mut cancelling.w_down {
            row[1] = -row[0];
        }
        assert!(
            eval_ray(&cancelling, 0, 64.0).abs() < 1e-6,
            "subtracted Zener hinges cancel to ~0 at large amplitude"
        );
        assert!(
            verify_zener_slot_entry_monotonic_ramp(&cancelling, &inputs, &gradients, &[3.0, 1.5, 0.0]).is_err(),
            "subtracted saturated Zener hinges must be rejected"
        );
    }

    #[test]
    fn production_outlier_coordinates_are_scoped_to_the_checkpoint_width() {
        for d in [512, 2304] {
            let mut x = vec![0.; d];
            x[2] = 1.;
            let inputs = StateMatrix::from_rows("fit", &[x]).unwrap();
            let mask = merge_outlier_coords_with_empirical(&inputs, 1).unwrap();
            assert_eq!(mask.len(), if d == 2304 { 9 } else { 1 });
            assert_eq!(mask.contains(&378), d == 2304);
            assert!(mask.contains(&2));
        }
    }

    #[test]
    fn satisfied_or_indistinguishable_fit_cursors_cannot_force_a_slot() {
        let inputs = StateMatrix::from_rows("fit", &[vec![1.], vec![1.]]).unwrap();
        let fit = |margins| MarginDeficitFit {
            receiver_inputs: &inputs,
            margin_cotangents: &inputs,
            predecessor_margins: margins,
            target_margin: 1.,
            protected_queries: &[],
            masked_coords: &[],
        };
        assert!(matches!(
            fit_margin_deficit_slot(fit(&[1., 2.]), 1, [1.; 3]).unwrap(),
            MarginDeficitSolution::NativeSufficient
        ));
        assert!(fit_margin_deficit_slot(fit(&[0., 2.]), 1, [1.; 3]).is_err());
        assert!(fit_margin_deficit_slot(fit(&[-2., 0.]), 1, [1.; 3]).is_err());
    }
}
