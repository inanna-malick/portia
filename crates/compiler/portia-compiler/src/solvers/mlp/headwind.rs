//! Differential native-channel attribution on paired, post-normalization MLP inputs.
mod evidence;
use crate::discovery::DownstreamSwigluBlock;
use crate::error::V2CompilerError;
use crate::export_safetensors::compute_native_base_triplet_sha256;
use crate::numerics::sod::quantize_and_polish_bf16_nullspace;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec, silu_f64, StateMatrix};
use crate::wire::{HeadwindAudit, HeadwindTarget};
use crate::wire::WireNativeMlpReplaceSpecJson;
pub use evidence::{HeadwindCapture, HeadwindEvidence, HeadwindWorldRow};
use half::bf16;

#[derive(Debug)]
pub(crate) enum DampingFit {
    Native {
        replacement: WireNativeMlpReplaceSpecJson,
        audit: HeadwindAudit,
    },
    Conditional {
        counter_push: Vec<f64>,
        audit: HeadwindAudit,
    },
}

fn invalid(reason: impl Into<String>) -> V2CompilerError {
    V2CompilerError::InvalidConfig {
        context: "DampHeadwind",
        reason: reason.into(),
    }
}

struct Channel {
    id: usize,
    push: f64,
    projection: Vec<f64>,
    background: Vec<f64>,
}

/// Add the calibrated sibling-midpoint covariance to the gate QP. The QP divides
/// the stacked nuisance-row Gram matrix by row count; preserve both independent
/// covariance coefficients when combining it with any transported nuisance rows.
pub(crate) fn conditional_solver_config(
    config: &crate::solvers::V2SolverConfig,
    failed: &StateMatrix,
    passed: &StateMatrix,
) -> Result<crate::solvers::V2SolverConfig, V2CompilerError> {
    if !config.gamma_within_cov.is_finite()
        || config.gamma_within_cov <= 0.0
        || !config.gamma_nuisance.is_finite()
        || config.gamma_nuisance < 0.0
    {
        return Err(invalid(
            "conditional headwind damping requires positive twin covariance precision",
        ));
    }
    let count = failed.nrows();
    let midpoints: Vec<_> = (0..count)
        .map(|i| {
            (
                1.,
                failed
                    .row(i)
                    .iter()
                    .zip(passed.row(i))
                    .map(|(f, p)| 0.5 * (f + p))
                    .collect(),
            )
        })
        .collect();
    let centered = crate::discovery::sibling_cov::build_weighted_centered_rows(
        &midpoints,
        failed.hidden_dim(),
        count as f64,
        None,
    )?;
    let mut fitted = config.clone();
    if !fitted.nuisance_cov_rows.is_empty() {
        let scale = (config.gamma_nuisance / fitted.nuisance_cov_rows.len() as f64).sqrt();
        for value in fitted.nuisance_cov_rows.iter_mut().flatten() {
            *value *= scale;
        }
    }
    let scale = config.gamma_within_cov.sqrt();
    for i in 0..count {
        fitted
            .nuisance_cov_rows
            .push(centered.row(i).iter().map(|v| scale * v).collect());
    }
    fitted.gamma_nuisance = fitted.nuisance_cov_rows.len() as f64;
    Ok(fitted)
}

/// Project `wrong_minus_right` strictly into `ker(W_U_top)` before native channel attribution
/// so `DampHeadwind` selects internal cognitive posture channels rather than lexical `lm_head` rows.
pub fn project_headwind_axis_into_ker_wu(
    wrong_minus_right: &[f64],
    w_u_top_basis: Option<&OrthonormalSubspace>,
) -> Result<Vec<f64>, V2CompilerError> {
    if wrong_minus_right.is_empty() || !wrong_minus_right.iter().all(|v| v.is_finite()) {
        return Err(invalid("unusable false-alarm direction"));
    }
    let projected = match w_u_top_basis.filter(|q| q.rank() > 0) {
        Some(q_wu) => {
            if q_wu.hidden_dim() != wrong_minus_right.len() {
                return Err(V2CompilerError::DimensionMismatch {
                    context: "project_headwind_axis_into_ker_wu",
                    expected: wrong_minus_right.len(),
                    actual: q_wu.hidden_dim(),
                });
            }
            q_wu.project_out(&q_wu.project_out(wrong_minus_right))
        }
        None => wrong_minus_right.to_vec(),
    };
    normalize_unit_vec(&projected).ok_or_else(|| invalid("unusable false-alarm direction in ker(W_U_top)"))
}

/// Fit the signed failed-minus-passing twin contrast against independent background rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_damping(
    native: &DownstreamSwigluBlock,
    [failed, passed]: [&StateMatrix; 2],
    background: &StateMatrix,
    wrong_minus_right: &[f64],
    w_u_top_basis: Option<&OrthonormalSubspace>,
    max_channels: usize,
    epsilon_bg: f64,
    conditional_slot: (portia_core::MountPolicy, portia_core::PhysicalSlotIndex),
) -> Result<DampingFit, V2CompilerError> {
    if !(2..=8).contains(&max_channels) || !epsilon_bg.is_finite() || epsilon_bg < 0.0 {
        return Err(invalid(
            "expected 2..=8 channels and a finite nonnegative background budget",
        ));
    }
    if failed.nrows() == 0
        || failed.nrows() != passed.nrows()
        || background.nrows() == 0
        || [failed, passed, background]
            .iter()
            .any(|m| m.hidden_dim() != native.hidden_dim)
        || wrong_minus_right.len() != native.hidden_dim
    {
        return Err(invalid(
            "expected aligned failed/passed twins and background controls in the native MLP width",
        ));
    }
    let axis = project_headwind_axis_into_ker_wu(wrong_minus_right, w_u_top_basis)?;
    let wu_prio = w_u_top_basis.filter(|q| q.rank() > 0).map(|q| q.clone().with_all_priority());
    let d = native.hidden_dim;
    let failed = failed.quantize_bf16();
    let passed = passed.quantize_bf16();
    let background = background.quantize_bf16();
    let deployed = |row: &[f64]| {
        row.iter()
            .map(|&x| bf16::from_f64(x).to_f64())
            .collect::<Vec<_>>()
    };
    let mut candidates = Vec::new();
    for j in 0..native.intermediate_size {
        let gate = deployed(native.w_gate.row(j));
        let up = deployed(native.w_up.row(j));
        let activation = |x: &[f64]| silu_f64(dot_f64(&gate, x)) * dot_f64(&up, x);
        let diff = (0..failed.nrows())
            .map(|i| activation(failed.row(i)) - activation(passed.row(i)))
            .sum::<f64>()
            / failed.nrows() as f64;
        let column = deployed(native.w_down_cols.row(j));
        let alignment = dot_f64(&column, &axis);
        let push = diff * alignment;
        if !push.is_finite() {
            return Err(invalid("nonfinite native differential attribution"));
        }
        if push <= 0.0 {
            continue;
        }

        // Use the deployed bf16 projection delta (with 1-ULP ker(W_U_top) polish) for collateral.
        let target_delta: Vec<f64> = axis.iter().map(|&u| -alignment * u).collect();
        let polished_new = if let Some(ref q_prio) = wu_prio {
            let delta_bf16 = quantize_and_polish_bf16_nullspace(&target_delta, Some(q_prio), 6);
            column.iter().zip(&delta_bf16).map(|(&w, d_b)| bf16::from_f64(w + d_b.to_f64()).to_f64()).collect::<Vec<_>>()
        } else {
            column.iter().zip(&axis).map(|(&w, &u)| bf16::from_f64(w - alignment * u).to_f64()).collect::<Vec<_>>()
        };
        let projection = polished_new
            .iter()
            .zip(&column)
            .map(|(&w_new, &w)| w_new - w)
            .collect::<Vec<_>>();
        if !projection.iter().all(|v| v.is_finite()) {
            return Err(invalid("nonfinite deployed projection"));
        }
        let projected_push = -diff * dot_f64(&projection, &axis);
        if projected_push <= 0.0 {
            continue;
        }
        let bg = (0..background.nrows())
            .map(|i| activation(background.row(i)))
            .collect();
        candidates.push(Channel {
            id: j,
            push: projected_push,
            projection,
            background: bg,
        });
    }
    candidates.sort_by(|a, b| b.push.total_cmp(&a.push).then_with(|| a.id.cmp(&b.id)));
    if candidates.len() < 2 {
        return Err(invalid(
            "fewer than two channels contribute a positive false-alarm push",
        ));
    }

    let mut drift = vec![vec![0.0; d]; background.nrows()];
    let mut selected = Vec::new();
    for candidate in &candidates {
        let norm = l2_norm(&candidate.projection);
        if candidate
            .background
            .iter()
            .any(|a| !a.is_finite() || a.abs() > epsilon_bg || a.abs() * norm > epsilon_bg)
        {
            continue;
        }
        let within = drift.iter().zip(&candidate.background).all(|(sum, &a)| {
            sum.iter()
                .zip(&candidate.projection)
                .map(|(&s, &p)| (s + a * p).powi(2))
                .sum::<f64>()
                .sqrt()
                <= epsilon_bg
        });
        if within {
            for (sum, &a) in drift.iter_mut().zip(&candidate.background) {
                for (s, p) in sum.iter_mut().zip(&candidate.projection) {
                    *s += a * p;
                }
            }
            selected.push(candidate);
            if selected.len() == max_channels {
                break;
            }
        }
    }
    if selected.len() < 2 {
        let push: f64 = candidates.iter().take(max_channels).map(|c| c.push).sum();
        return Ok(DampingFit::Conditional {
            counter_push: axis.iter().map(|v| -push * v).collect(),
            audit: HeadwindAudit {
                executable_sha256: String::new(),
                layer: native.layer_idx,
                channels: candidates.iter().take(max_channels).map(|c| c.id).collect(),
                evidence_sha256: String::new(),
                guard_twin_count: 0,
                guard_background_count: 0,
                min_guard_differential_push: 0.,
                twin_count: failed.nrows(),
                background_count: background.nrows(),
                differential_push: push,
                max_background_l2: 0.,
                epsilon_bg,
                target: HeadwindTarget::Conditional { mount: conditional_slot.0, slot_lo: conditional_slot.1 },
                replay: None,
            },
        });
    }

    selected.sort_by_key(|c| c.id);
    let ids: Vec<_> = selected.iter().map(|c| c.id).collect();
    let rows = |m: &StateMatrix| ids.iter().map(|&i| m.row(i).to_vec()).collect::<Vec<_>>();
    let gate = rows(&native.w_gate);
    let up = rows(&native.w_up);
    let down = rows(&native.w_down_cols);
    let hash = compute_native_base_triplet_sha256(native.layer_idx, &ids, d, &gate, &up, &down)
        .map_err(|e| invalid(e.to_string()))?;
    let mut down_cols = Vec::with_capacity(d * ids.len());
    for r in 0..d {
        for (c, base) in selected.iter().zip(&down) {
            down_cols.push((bf16::from_f64(base[r]).to_f64() + c.projection[r]) as f32);
        }
    }
    let flatten = |rows: Vec<Vec<f64>>| rows.into_iter().flatten().map(|v| v as f32).collect();
    let replacement = WireNativeMlpReplaceSpecJson {
        layer_index: native.layer_idx,
        slot_indices: ids.clone(),
        gate_rows: flatten(gate),
        up_rows: flatten(up),
        down_cols,
        expected_base_triplet_sha256: hash,
    };
    let audit = HeadwindAudit {
        executable_sha256: String::new(),
        layer: native.layer_idx,
        channels: ids,
        evidence_sha256: String::new(),
        guard_twin_count: 0,
        guard_background_count: 0,
        min_guard_differential_push: 0.,
        twin_count: failed.nrows(),
        background_count: background.nrows(),
        differential_push: selected.iter().map(|c| c.push).sum(),
        target: HeadwindTarget::NativeProjection,
        replay: None,
        max_background_l2: drift.iter().map(|v| l2_norm(v)).fold(0., f64::max),
        epsilon_bg,
    };
    Ok(DampingFit::Native { replacement, audit })
}

/// Measure the signed decrease in the wrong-minus-right direction on *each* held-out
/// world and the largest deployed drift on independent background worlds.
pub(crate) fn verify_guard(
    capture: &HeadwindCapture,
    axis: &[f64],
    w_u_top_basis: Option<&OrthonormalSubspace>,
    audit: &mut HeadwindAudit,
    effect: impl Fn(&[f64]) -> Result<Vec<f64>, V2CompilerError>,
) -> Result<(), V2CompilerError> {
    let eff_axis = project_headwind_axis_into_ker_wu(axis, w_u_top_basis)?;
    verify_guard_effects(capture, &eff_axis, audit, |x| effect(x).map(|v| [v]))
}

fn verify_guard_effects<const N: usize>(
    capture: &HeadwindCapture,
    axis: &[f64],
    audit: &mut HeadwindAudit,
    effects: impl Fn(&[f64]) -> Result<[Vec<f64>; N], V2CompilerError>,
) -> Result<(), V2CompilerError> {
    let axis = normalize_unit_vec(axis).ok_or_else(|| invalid("invalid headwind readout axis"))?;
    let deployed = |rows: &StateMatrix, i| -> Result<[Vec<f64>; N], V2CompilerError> {
        let x: Vec<_> = rows
            .row(i)
            .iter()
            .map(|v| bf16::from_f64(*v).to_f64())
            .collect();
        let deltas = effects(&x)?;
        if deltas.iter().any(|v| v.len() != axis.len() || !v.iter().all(|x| x.is_finite())) {
            return Err(invalid("invalid held-out damping effect"));
        }
        Ok(deltas)
    };
    let mut worst = f64::INFINITY;
    for i in 0..capture.failed.nrows() {
        let passed = deployed(&capture.passed, i)?;
        let failed = deployed(&capture.failed, i)?;
        for (passed, failed) in passed.iter().zip(&failed) {
            let advantage = dot_f64(&axis, passed) - dot_f64(&axis, failed);
            if !advantage.is_finite() || advantage <= 0. {
                return Err(invalid("no differential damping on a withheld headwind pair"));
            }
            worst = worst.min(advantage);
        }
    }
    let mut max_bg: f64 = 0.;
    for i in 0..capture.background.nrows() {
        for effect in deployed(&capture.background, i)? {
            let drift = l2_norm(&effect);
            if !drift.is_finite() || drift > audit.epsilon_bg {
                return Err(invalid(format!(
                    "held-out headwind background drift {drift} exceeds {}", audit.epsilon_bg
                )));
            }
            max_bg = max_bg.max(drift);
        }
    }
    audit.evidence_sha256 = capture.digest()?;
    audit.guard_twin_count = capture.failed.nrows();
    audit.guard_background_count = capture.background.nrows();
    audit.min_guard_differential_push = worst;
    audit.max_background_l2 = max_bg;
    Ok(())
}

/// Check both this brake's own interval and the complete additive edit at its active bank.
/// Each comparison uses the same paired held-out rows and independent background controls.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_conditional_guard(
    capture: &HeadwindCapture,
    native: &DownstreamSwigluBlock,
    axis: &[f64],
    w_u_top_basis: Option<&OrthonormalSubspace>,
    audit: &mut HeadwindAudit,
    slots: std::ops::Range<usize>,
    co_mounted: &[&crate::wire::WireSlotEntryJson],
) -> Result<(), V2CompilerError> {
    let eff_axis = project_headwind_axis_into_ker_wu(axis, w_u_top_basis)?;
    let mut matches = co_mounted
        .iter()
        .filter(|e| e.slot_lo == slots.start && e.slot_hi == slots.end);
    let selected = matches
        .next()
        .ok_or_else(|| invalid("conditional headwind interval is absent"))?;
    if matches.next().is_some() {
        return Err(invalid("conditional headwind interval is ambiguous"));
    }
    verify_guard_effects(capture, &eff_axis, audit, |x| {
        let row = super::actuation::MlpProjectionRow::from_native(native, x)?;
        let own = row.delta([*selected])?;
        let joint = if co_mounted.len() == 1 { own.clone() } else { row.delta(co_mounted.iter().copied())? };
        Ok([own, joint])
    })
}

/// Recompute both signed effects on the actual slot order and native down accumulator.
pub(crate) fn verify_mounted_conditional(
    capture: &HeadwindCapture,
    native: &DownstreamSwigluBlock,
    axis: &[f64],
    w_u_top_basis: Option<&OrthonormalSubspace>,
    audit: &mut HeadwindAudit,
    manifest: &crate::wire::WireCartridgeManifestJson,
) -> Result<(), V2CompilerError> {
    use portia_core::{LayerIndex, MountPolicy, WireBankKey};
    if capture.provenance.wrong_minus_right_sha256 != HeadwindWorldRow::digest(axis) {
        return Err(invalid("conditional headwind replay changed its signed readout"));
    }
    let HeadwindTarget::Conditional { mount, slot_lo } = audit.target else {
        return Err(invalid("expected a typed conditional brake"));
    };
    if audit.layer != native.layer_idx
        || manifest.base_intermediate_size != native.intermediate_size
        || manifest
            .native_slot_replacements
            .iter()
            .any(|edit| edit.layer_index == audit.layer)
    {
        return Err(invalid(
            "conditional guard requires the same installed native host MLP",
        ));
    }
    let layer = LayerIndex::new(audit.layer);
    let lo = slot_lo.get();
    let hi = lo
        .checked_add(2)
        .ok_or_else(|| invalid("conditional headwind slot overflow"))?;
    let permanent = manifest
        .permanent_static
        .get(&layer)
        .map_or(&[][..], Vec::as_slice);
    let selected = match mount {
        MountPolicy::PermanentStatic => permanent,
        MountPolicy::DynamicBank(bank) => manifest
            .banks
            .get(&WireBankKey(bank))
            .and_then(|ls| ls.get(&layer))
            .map_or(&[][..], Vec::as_slice),
    };
    if selected
        .iter()
        .filter(|e| e.slot_lo == lo && e.slot_hi == hi)
        .count()
        != 1
    {
        return Err(invalid(
            "conditional headwind pair differs from its recorded mount",
        ));
    }
    let mut worst = f64::INFINITY;
    let mut collateral = 0.0_f64;
    let mut measured = audit.clone();
    let mut check = |bank_rows: &[crate::wire::WireSlotEntryJson]| -> Result<(), V2CompilerError> {
        let mut rows: Vec<_> = permanent.iter().chain(bank_rows).collect();
        rows.sort_by_key(|e| e.slot_lo);
        if rows.windows(2).any(|e| e[0].slot_hi > e[1].slot_lo) {
            return Err(invalid("physically co-mounted headwind rows overlap"));
        }
        verify_conditional_guard(capture, native, axis, w_u_top_basis, &mut measured, lo..hi, &rows)?;
        worst = worst.min(measured.min_guard_differential_push);
        collateral = collateral.max(measured.max_background_l2);
        Ok(())
    };
    match mount {
        MountPolicy::DynamicBank(_) => check(selected)?,
        MountPolicy::PermanentStatic => {
            check(&[])?;
            for rows in manifest
                .banks
                .values()
                .filter_map(|layers| layers.get(&layer))
            {
                check(rows)?;
            }
        }
    }
    measured.min_guard_differential_push = worst;
    measured.max_background_l2 = collateral;
    *audit = measured;
    Ok(())
}

pub(crate) fn native_delta(
    native: &DownstreamSwigluBlock,
    edit: &WireNativeMlpReplaceSpecJson,
    x: &[f64],
) -> Vec<f64> {
    let n = edit.slot_indices.len();
    let bf = |v: f64| bf16::from_f64(v).to_f64();
    let mut effect = vec![0.; native.hidden_dim];
    for (col, &id) in edit.slot_indices.iter().enumerate() {
        let dot = |weights: &[f64]| weights.iter().zip(x).map(|(w, x)| bf(*w) * x).sum::<f64>();
        let a = silu_f64(dot(native.w_gate.row(id))) * dot(native.w_up.row(id));
        for (r, v) in effect.iter_mut().enumerate() {
            *v += a
                * (bf(f64::from(edit.down_cols[r * n + col])) - bf(native.w_down_cols.row(id)[r]));
        }
    }
    effect
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Locus, Organ};
    use crate::lowering::{compile_circuit, CaptureRegistry, LocusCapture, ModelGeometryTables};
    use portia_core::LayerIndex;

    fn provenance(
        fail: &StateMatrix,
        pass: &StateMatrix,
        bg: &StateMatrix,
        axis: &[f64],
    ) -> HeadwindEvidence {
        let label = |prefix: &str, m: &StateMatrix| {
            (0..m.nrows())
                .map(|i| HeadwindWorldRow::measure(format!("{prefix}-{i}"), m.row(i)))
                .collect()
        };
        HeadwindEvidence {
            wrong_minus_right_sha256: HeadwindWorldRow::digest(axis),
            fit_failed: label("fit", fail),
            fit_passed: label("fit", pass),
            fit_background: label("bg-fit", bg),
            guard_failed: label("guard", fail),
            guard_passed: label("guard", pass),
            guard_background: label("bg-guard", bg),
        }
    }

    fn matrix(rows: &[[f64; 4]]) -> StateMatrix {
        StateMatrix::from_rows(
            "headwind",
            &rows.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
        )
        .unwrap()
    }
    #[test]
    fn native_projection_uses_no_spare_and_leaves_the_background_unchanged() {
        let fail = matrix(&[[1., 0., 0., 0.], [2., 0., 0., 0.]]);
        let pass = matrix(&[[0., 1., 0., 0.], [0., 2., 0., 0.]]);
        let bg = matrix(&[[0., 0., 1., 0.]]);
        let native = DownstreamSwigluBlock::try_new(
            2,
            vec![1.; 4],
            matrix(&[[1., 0., 0., 0.], [2., 0., 0., 0.], [0., 0., 1., 0.]]),
            matrix(&[[1., 0., 0., 0.], [1., 0., 0., 0.], [0., 0., 1., 0.]]),
            matrix(&[[1., 1., 0., 0.], [1., 2., 0., 0.], [0., 0., 1., 0.]]),
        )
        .unwrap();
        let failed = Locus::new();
        let passed = Locus::new();
        let layer = LayerIndex::new(2);
        let circuit = failed.drives(Organ::DampHeadwind {
            layer,
            passed_twin: passed,
            wrong_minus_right: vec![1., 0., 0., 0.],
            max_channels: 2,
            epsilon_bg: 0.01,
        });
        let mut captures = CaptureRegistry::new();
        for (locus, rows) in [(failed, &fail), (passed, &pass)] {
            captures.bind_locus(
                locus,
                LocusCapture::new(
                    layer,
                    rows.clone(),
                    rows.clone(),
                    bg.clone(),
                    Default::default(),
                ),
            );
        }
        let mut geometry = ModelGeometryTables {
            model_id: "Qwen/Qwen3-0.6B-Base".into(),
            base_intermediate_size: 3,
            widened_slot_capacity: 0,
            ..Default::default()
        };
        geometry.downstream_mlps.insert(2, native.clone());
        let axis = [1., 0., 0., 0.];
        let proof = provenance(&fail, &pass, &bg, &axis);
        let bind = |rows: HeadwindEvidence| rows.bind_rows(fail.clone(), pass.clone(), bg.clone());
        assert!(compile_circuit(&circuit, &captures, &geometry).is_err());
        let mut crossed = proof.clone();
        crossed.fit_passed.swap(0, 1);
        assert!(bind(crossed).is_err());
        let mut leaked = proof.clone();
        leaked.guard_background[0].world_id = leaked.fit_failed[0].world_id.clone();
        assert!(bind(leaked).is_err());
        let mut swapped = proof.clone();
        swapped.fit_failed[1].row_sha256 = swapped.fit_failed[0].row_sha256.clone();
        captures.bind_headwind(
            crate::ir::TriggerHandle::Locus(failed),
            layer,
            bind(swapped).unwrap(),
        );
        assert!(compile_circuit(&circuit, &captures, &geometry).is_err());
        let mut busy_guard = proof.clone();
        busy_guard.guard_background = (0..fail.nrows())
            .map(|i| HeadwindWorldRow::measure(format!("busy-{i}"), fail.row(i)))
            .collect();
        captures.bind_headwind(
            crate::ir::TriggerHandle::Locus(failed),
            layer,
            busy_guard
                .bind_rows(fail.clone(), pass.clone(), fail.clone())
                .unwrap(),
        );
        assert!(compile_circuit(&circuit, &captures, &geometry).is_err());
        captures.bind_headwind(
            crate::ir::TriggerHandle::Locus(failed),
            layer,
            bind(proof).unwrap(),
        );
        let out = compile_circuit(&circuit, &captures, &geometry).unwrap();
        let edit = &out.manifest.native_slot_replacements[0];
        assert_eq!(edit.slot_indices, [0, 1]);
        assert_eq!(edit.down_cols, [0., 0., 1., 2., 0., 0., 0., 0.]);
        assert_eq!(edit.expected_base_triplet_sha256.len(), 64);
        let rcpt = out.manifest.bisimulation_receipt.as_ref().unwrap();
        assert!(rcpt.bisimulation_holds());
        assert_eq!(rcpt.headwind_audits[0].max_background_l2, 0.);
        assert_eq!(out.allocated[0].rel_slot_lo, out.allocated[0].rel_slot_hi);
        let busy = fit_damping(
            &native,
            [&fail, &pass],
            &fail,
            &[1., 0., 0., 0.],
            None,
            2,
            0.01,
            (portia_core::MountPolicy::PermanentStatic, portia_core::PhysicalSlotIndex::new(3)),
        )
        .unwrap();
        assert!(matches!(busy,DampingFit::Conditional{ counter_push, .. } if counter_push[0]<0.));
    }
    #[test]
    fn ambiguous_native_channels_compile_to_a_conditional_brake() {
        let d = 16;
        let basis = |axis: usize, value: f64| {
            let mut row = vec![0.; d];
            row[axis] = value;
            row
        };
        let mat = |rows: &[Vec<f64>]| StateMatrix::from_rows("conditional headwind", rows).unwrap();
        let fail = mat(&[basis(0, 5.)]);
        let pass = mat(&[basis(1, 5.)]);
        let bg = mat(&[basis(2, 5.)]);
        let residual = mat(&[basis(3, 20.)]);
        // Both native channels respond just as strongly to benign controls as to failures.
        let mut shared = basis(0, 1.);
        shared[2] = 1.;
        let projections = mat(&[shared.clone(), shared]);
        let native = DownstreamSwigluBlock::try_new(
            2,
            vec![1.; d],
            projections.clone(),
            projections,
            mat(&[basis(4, 1.), basis(4, 1.)]),
        )
        .unwrap();
        let layer = LayerIndex::new(2);
        let failed = Locus::new();
        let passed = Locus::new();
        let program = failed.drives(Organ::DampHeadwind {
            layer,
            passed_twin: passed,
            wrong_minus_right: basis(4, 1.),
            max_channels: 2,
            epsilon_bg: 0.01,
        });
        let mut captures = CaptureRegistry::new();
        for (locus, m) in [(failed, &fail), (passed, &pass)] {
            captures.bind_locus(
                locus,
                LocusCapture::new(
                    layer,
                    m.clone(),
                    residual.clone(),
                    bg.clone(),
                    Default::default(),
                ),
            );
        }
        let mut geom = ModelGeometryTables {
            model_id: "Qwen/Qwen3-0.6B-Base".into(),
            base_intermediate_size: 2,
            widened_slot_capacity: 2,
            ..Default::default()
        };
        geom.downstream_mlps.insert(2, native);
        let readout = basis(4, 1.);
        let heldout = provenance(&fail, &pass, &bg, &readout)
            .bind_rows(fail.clone(), pass.clone(), bg.clone())
            .unwrap();
        captures.bind_headwind(
            crate::ir::TriggerHandle::Locus(failed),
            layer,
            heldout.clone(),
        );
        let out = compile_circuit(&program, &captures, &geom).unwrap();
        assert!(out.manifest.native_slot_replacements.is_empty());
        let entry = &out.manifest.permanent_static[&layer][0];
        assert_eq!((entry.slot_lo, entry.slot_hi), (2, 4));
        assert!(entry.eval_delta_h(fail.row(0)).unwrap()[4] < -0.5);
        for benign in [&bg, &pass] {
            assert!(l2_norm(&entry.eval_delta_h(benign.row(0)).unwrap()) < 0.01);
        }
        let audit = &out
            .manifest
            .bisimulation_receipt
            .as_ref()
            .unwrap()
            .headwind_audits[0];
        assert!(matches!(audit.target, HeadwindTarget::Conditional { .. }));
        assert!(audit.max_background_l2 <= audit.epsilon_bg);
        // An apparent slot write can disappear on rounding the widened native down projection.
        let mut large_native = geom.downstream_mlps[&layer.get()].clone();
        large_native.w_down_cols = mat(&[basis(4, 65_536.), basis(4, 65_536.)]);
        let unobservable = verify_conditional_guard(
            &heldout, &large_native, &readout, None, &mut audit.clone(),
            entry.slot_lo..entry.slot_hi, &[entry],
        ).unwrap_err();
        assert!(unobservable.to_string().contains("no differential damping"));
        let mut neighbor = entry.clone();
        neighbor.slot_lo += 2;
        neighbor.slot_hi += 2;
        let mut dead = entry.clone();
        dead.w_down.iter_mut().for_each(|row| row.fill(0.));
        let check = |own: &crate::wire::WireSlotEntryJson, other: &crate::wire::WireSlotEntryJson| {
            verify_conditional_guard(
                &heldout, &geom.downstream_mlps[&layer.get()], &readout, None, &mut audit.clone(), own.slot_lo..own.slot_hi, &[own, other],
            )
        };
        // A neighbor supplies a signed correction, but the declared brake is dead.
        assert!(check(&dead, &neighbor).is_err());
        // The declared brake works alone, but its co-mounted neighbor cancels it.
        neighbor.w_down.iter_mut().flatten().for_each(|v| *v = -*v);
        assert!(check(entry, &neighbor).is_err());
        neighbor.w_down.iter_mut().for_each(|row| row.fill(0.));
        check(entry, &neighbor).unwrap();
        // The neighbor leaves both matched arms intact and leaks only on a protected world.
        neighbor.w_gate[0].fill(0.);
        neighbor.w_up[0].fill(0.);
        neighbor.w_gate[0][2] = 1.;
        neighbor.w_up[0][2] = 1.;
        neighbor.w_down[3][0] = 1.;
        assert!(check(entry, &neighbor)
            .unwrap_err()
            .to_string()
            .contains("background drift"));
        // Drive the real staged frontend. The reader sees the released upstream stage.
        // Both microturns use the same commitment cursor, with observed precursor mounts.
        use crate::ir::{Circuit, TriggerHandle};
        use crate::numerics::sod::ChordalAngleRad;
        use crate::solvers::mlp::margin::MarginAssistCapture;
        let reader = Locus::new();
        let reader_layer = LayerIndex::new(3);
        let angle = ChordalAngleRad::new(4.0_f64.to_radians());
        let observe = reader.drives(Organ::ResidualRotation {
            layer: reader_layer,
            target_dir: basis(5, 1.),
            angle,
        });
        captures.bind_locus(
            reader,
            LocusCapture::new(
                reader_layer,
                fail.clone(),
                residual.clone(),
                bg.clone(),
                Default::default(),
            )
            .after_upstream_layers([layer]),
        );
        let pivot = Locus::new();
        let trigger = TriggerHandle::Locus(pivot);
        let stages = [LayerIndex::new(4), LayerIndex::new(5)];
        let handoff =
            Circuit::adiabatic(trigger, stages.map(|site| (site, basis(6, 1.), angle))).unwrap();
        let stance = Circuit::stance("read_after_release")
            .release(program.clone())
            .read(observe)
            .handoff(handoff)
            .unwrap();
        assert_eq!(stance.capture_plan().unwrap().stages.len(), 4);
        let mut deficient = basis(0, 1.);
        deficient[2] = 1.;
        let mut clear = deficient.clone();
        clear[1] = 1.5;
        let pivot_rows = mat(&[deficient, clear]);
        let pivot_res = mat(&[basis(3, 20.), basis(3, 20.)]);
        let mut precursors = vec![layer, reader_layer];
        for site in stages {
            let captured = LocusCapture::new(
                site,
                pivot_rows.clone(),
                pivot_res.clone(),
                mat(&[basis(0, 1.)]),
                Default::default(),
            );
            captures.bind_locus(
                pivot,
                captured.after_upstream_layers(precursors.iter().copied()),
            );
            captures.bind_margin_assist(
                trigger,
                site,
                MarginAssistCapture {
                    native_margin_readout: basis(1, 1.),
                    fit_scale: None,
            homogeneous_rail: None,
                    unit_bias_readout: basis(0, 1.),
                    commitment_readout: basis(2, 1.),
                    target_margin: 1.,
                    saturation_deficit: 1.,
                },
            );
            precursors.push(site);
        }
        let staged = compile_circuit(&stance, &captures, &geom).unwrap().manifest;
        assert_eq!(staged.permanent_static.len(), 4);
        let mut altered = staged.clone();
        let margin = &altered
            .bisimulation_receipt
            .as_ref()
            .unwrap()
            .margin_assists[0];
        let entry = altered
            .permanent_static
            .get_mut(&LayerIndex::new(margin.layer))
            .unwrap()
            .iter_mut()
            .find(|s| s.slot_lo == margin.slot_lo)
            .unwrap();
        for row in &mut entry.w_down {
            row.fill(0.);
        }
        assert!(altered.verify_compiled_circuit_integrity().is_err());
        let mut counter = staged.clone();
        for row in &mut counter.permanent_static.get_mut(&layer).unwrap()[0].w_down {
            row.fill(0.);
        }
        assert!(counter.verify_compiled_circuit_integrity().is_err());
        let receipt = staged.bisimulation_receipt.unwrap();
        assert_eq!(receipt.margin_assists.len(), 2);
        assert_eq!(receipt.total_leaves_verified, 4);
        assert!(receipt.bisimulation_holds());

        geom.widened_slot_capacity = 0;
        assert!(matches!(
            compile_circuit(&program, &captures, &geom),
            Err(V2CompilerError::SlotCapacityExhausted { .. })
        ));
    }
}
