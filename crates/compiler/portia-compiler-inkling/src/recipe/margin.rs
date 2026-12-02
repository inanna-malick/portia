//! Fit a post-convolution sidecar against measured predecessor Coda margins.
//! Inputs and gradients belong to the same cursor and installed predecessor.
use super::{dot_f64, empirical_outlier_coords_for_dim, l2_norm, project_orthogonal_two_pass};
use crate::{softcapped_gate_fn, softcapped_swiglu, InklingCompilerError};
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
    // Keep the up activation near its linear region by factoring the largest
    // required correction into the output column. This avoids saturating a
    // single slot on an outlier margin.
    let active_gate = 7.0;
    let gate_factor = softcapped_gate_fn(active_gate, 4.0);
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
        .map(|&a| 25.0 * (a / scale / 25.0).atanh())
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
        let act = softcapped_swiglu(project(x, &wg), project(x, &wu), 4.0, 25.0);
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
    Ok(MarginDeficitSolution::Fitted {
        entry: WireSlotEntryJson {
            slot_lo,
            slot_hi,
            w_gate: vec![wg],
            w_up: vec![wu],
            w_down: wd.into_iter().map(|v| vec![v]).collect(),
            router_weights: None,
            router_biases: None,
            post_conv_calibrated: true,
            pass_scale,
        },
        max_fit_error,
    })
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
