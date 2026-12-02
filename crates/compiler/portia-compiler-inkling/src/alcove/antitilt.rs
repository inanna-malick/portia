use super::*;

/// Options for [`compile_l23_geodesic_copy_head_antitilt`] (`CW-2/CW-3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct L23CopyHeadAntitiltOptions {
    pub layer_index: usize,
    pub copy_heads: Vec<usize>,
    pub sink_angle_deg: f64,
    pub o_gate_angle_deg: f64,
    /// Project rotated rows onto exact unit sphere $S^{d-1}(1.0)$ (`false` preserves exact input row norm $\|w\|_2$).
    pub enforce_unit_sphere: bool,
}

impl Default for L23CopyHeadAntitiltOptions {
    fn default() -> Self {
        Self {
            layer_index: 23,
            copy_heads: L23_SELF_VENTRILOQUISM_COPY_HEADS.to_vec(),
            sink_angle_deg: DEFAULT_L23_GEODESIC_ANGLE_DEG,
            o_gate_angle_deg: DEFAULT_L23_GEODESIC_ANGLE_DEG,
            enforce_unit_sphere: false,
        }
    }
}

/// Verification receipt for [`compile_l23_geodesic_copy_head_antitilt`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct L23GeodesicAntitiltReceipt {
    pub layer_index: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub copy_heads: Vec<usize>,
    pub sink_angle_deg: f64,
    pub o_gate_angle_deg: f64,
    pub mean_sink_tilt_logit_delta: f64,
    pub mean_o_gate_tilt_logit_delta: f64,
    pub max_bg_abs_logit_shift: f64,
    pub max_row_norm_rel_drift: f64,
    pub qk_perturbation_l2: f64,
}

fn rotate_row_geodesic_so_d(
    w_row: &[f64],
    tangent_dir: &[f64],
    theta_rad: f64,
    enforce_unit_sphere: bool,
) -> Result<(Vec<f32>, f64), InklingCompilerError> {
    let orig_norm = l2_norm(w_row);
    if orig_norm <= 1e-12 {
        return Err(InklingCompilerError::DegenerateReadout {
            context: "compile_l23_geodesic_copy_head_antitilt::row_norm",
            reason: "near-zero L23 attention row cannot undergo SO(d) geodesic rotation"
                .to_string(),
        });
    }
    let target_norm = if enforce_unit_sphere { 1.0 } else { orig_norm };
    let w_hat: Vec<f64> = w_row.iter().map(|&v| v / orig_norm).collect();

    // 2-pass Gram-Schmidt orthogonalization of `tangent_dir` against `w_hat`:
    let p1 = dot_f64(tangent_dir, &w_hat);
    let mut t_perp: Vec<f64> = tangent_dir
        .iter()
        .zip(&w_hat)
        .map(|(&ti, &wi)| ti - p1 * wi)
        .collect();
    let p2 = dot_f64(&t_perp, &w_hat);
    for (ti, &wi) in t_perp.iter_mut().zip(&w_hat) {
        *ti -= p2 * wi;
    }

    let tangent =
        normalize_unit_vec(&t_perp).ok_or_else(|| InklingCompilerError::DegenerateReadout {
            context: "compile_l23_geodesic_copy_head_antitilt::tangent",
            reason: "copy-head row has no independent tilt direction".to_string(),
        })?;
    let (ct, st) = (theta_rad.cos(), theta_rad.sin());
    let rotated_f64: Vec<f64> = w_hat
        .iter()
        .zip(&tangent)
        .map(|(&wi, &ti)| target_norm * (ct * wi + st * ti))
        .collect();

    let out_f32 = safetensors_surgeon::inkling::project_sphere_f64_to_f32(
        &rotated_f64,
        target_norm,
        "compile_l23_geodesic_copy_head_antitilt::rotated_row",
        0,
    )
    .map_err(|e| InklingCompilerError::DegenerateReadout {
        context: "compile_l23_geodesic_copy_head_antitilt::row_norm",
        reason: e.to_string(),
    })?;
    let final_norm = out_f32
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    let rel_drift = (final_norm - target_norm).abs() / target_norm.max(1e-12);
    Ok((out_f32, rel_drift))
}

/// Compile a small-angle (`1.5°-3.1°`) geodesic $SO(d)$ rotation on $S^{d-1}(\|w\|_2)$ ($S^{2303}(1.0)$
/// on Modula unit-norm rows) across `L23.self_attn.sink_proj` (`[24, 2304]`) and `o_proj.gate_proj`
/// (`[3072, 2304]`), suppressing Self-Ventriloquism copy heads (`{H1, H3, H9, H12, H13}`) with `0.0` `QK`
/// perturbation and `tensor_byte_delta == 0` (`CW-2/CW-3`).
pub fn compile_l23_geodesic_copy_head_antitilt(
    l23_sink_proj: &StateMatrix,
    l23_o_gate_proj: &StateMatrix,
    x_self_tilt: &StateMatrix,
    x_bg: &StateMatrix,
    options: &L23CopyHeadAntitiltOptions,
) -> Result<(L23AttentionGeodesicPatchSpec, L23GeodesicAntitiltReceipt), InklingCompilerError> {
    let d = l23_sink_proj.hidden_dim();
    let num_heads = l23_sink_proj.nrows();
    if num_heads == 0
        || l23_o_gate_proj.nrows() == 0
        || !l23_o_gate_proj.nrows().is_multiple_of(num_heads)
    {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_l23_geodesic_copy_head_antitilt",
            reason: format!(
                "o_gate_proj rows ({}) must be a positive multiple of sink_proj num_heads ({num_heads})",
                l23_o_gate_proj.nrows()
            ),
        });
    }
    if l23_o_gate_proj.hidden_dim() != d || x_self_tilt.hidden_dim() != d || x_bg.hidden_dim() != d
    {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_l23_geodesic_copy_head_antitilt::hidden_dim",
            expected: d,
            actual: l23_o_gate_proj
                .hidden_dim()
                .min(x_self_tilt.hidden_dim())
                .min(x_bg.hidden_dim()),
        });
    }
    if options.copy_heads.is_empty() {
        return Err(InklingCompilerError::EmptyInput {
            context: "compile_l23_geodesic_copy_head_antitilt::copy_heads",
        });
    }
    for (label, deg) in [
        ("sink_angle_deg", options.sink_angle_deg),
        ("o_gate_angle_deg", options.o_gate_angle_deg),
    ] {
        if !deg.is_finite()
            || !(MIN_L23_GEODESIC_ANGLE_DEG..=MAX_L23_GEODESIC_ANGLE_DEG).contains(&deg)
        {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_l23_geodesic_copy_head_antitilt",
                reason: format!(
                    "{label}={deg:.3} must lie in [{MIN_L23_GEODESIC_ANGLE_DEG:.1}°, {MAX_L23_GEODESIC_ANGLE_DEG:.1}°]"
                ),
            });
        }
    }

    let mut target_heads = options.copy_heads.clone();
    target_heads.sort_unstable();
    target_heads.dedup();
    if let Some(&oob) = target_heads.iter().find(|&&h| h >= num_heads) {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_l23_geodesic_copy_head_antitilt::copy_heads",
            reason: format!("copy head {oob} >= num_heads ({num_heads})"),
        });
    }
    let head_dim = l23_o_gate_proj.nrows() / num_heads;

    // Solve Fisher anti-tilt contrast direction orthogonalized against `x_bg` mean + top bg principal axes:
    let raw_fisher = solve_shrinkage_fisher_gate(
        x_self_tilt,
        &[x_bg],
        4.0,
        -4.0,
        Some(2.0),
        3.5,
        3.5,
        4.0,
        None,
    )?;
    let bg_rows_prot: Vec<Vec<f64>> = (0..x_bg.nrows().min(8))
        .map(|r| x_bg.row(r).to_vec())
        .chain(std::iter::once(x_bg.mean_row()))
        .collect();
    let bg_orth = project_orthogonal_two_pass(&raw_fisher, &bg_rows_prot, &[], 1e-3)?;
    let u_tilt_hat = normalize_unit_vec(&bg_orth)
        .or_else(|| normalize_unit_vec(&raw_fisher))
        .ok_or_else(|| InklingCompilerError::DegenerateReadout {
            context: "compile_l23_geodesic_copy_head_antitilt",
            reason: "self-ventriloquism tilt direction vanished".to_string(),
        })?;
    let neg_u_tilt_hat: Vec<f64> = u_tilt_hat.iter().map(|&v| -v).collect();

    let theta_sink = options.sink_angle_deg.to_radians();
    let theta_gate = options.o_gate_angle_deg.to_radians();

    let mut sink_proj_rows = BTreeMap::new();
    let mut o_gate_proj_rows = BTreeMap::new();
    let mut max_rel_drift = 0.0_f64;
    let mut sink_delta_sum = 0.0_f64;
    let mut gate_delta_sum = 0.0_f64;
    let mut gate_row_cnt = 0usize;
    let mut max_bg_abs_shift = 0.0_f64;

    let tilt_mean = x_self_tilt.mean_row();

    for &h in &target_heads {
        let w_sink_orig = l23_sink_proj.row(h);
        let (w_sink_new, drift_s) = rotate_row_geodesic_so_d(
            w_sink_orig,
            &u_tilt_hat,
            theta_sink,
            options.enforce_unit_sphere,
        )?;
        max_rel_drift = max_rel_drift.max(drift_s);
        let w_sink_new_f64: Vec<f64> = w_sink_new.iter().map(|&v| f64::from(v)).collect();
        sink_delta_sum += dot_f64(&tilt_mean, &w_sink_new_f64) - dot_f64(&tilt_mean, w_sink_orig);
        for r_bg in 0..x_bg.nrows() {
            let xb = x_bg.row(r_bg);
            let shift = (dot_f64(xb, &w_sink_new_f64) - dot_f64(xb, w_sink_orig)).abs();
            max_bg_abs_shift = max_bg_abs_shift.max(shift);
        }
        sink_proj_rows.insert(h, w_sink_new);

        for c in 0..head_dim {
            let row_idx = h * head_dim + c;
            let w_gate_orig = l23_o_gate_proj.row(row_idx);
            let (w_gate_new, drift_g) = rotate_row_geodesic_so_d(
                w_gate_orig,
                &neg_u_tilt_hat,
                theta_gate,
                options.enforce_unit_sphere,
            )?;
            max_rel_drift = max_rel_drift.max(drift_g);
            let w_gate_new_f64: Vec<f64> = w_gate_new.iter().map(|&v| f64::from(v)).collect();
            gate_delta_sum +=
                dot_f64(&tilt_mean, &w_gate_new_f64) - dot_f64(&tilt_mean, w_gate_orig);
            gate_row_cnt += 1;
            for r_bg in 0..x_bg.nrows() {
                let xb = x_bg.row(r_bg);
                let shift = (dot_f64(xb, &w_gate_new_f64) - dot_f64(xb, w_gate_orig)).abs();
                max_bg_abs_shift = max_bg_abs_shift.max(shift);
            }
            o_gate_proj_rows.insert(row_idx, w_gate_new);
        }
    }

    let spec = L23AttentionGeodesicPatchSpec {
        layer_index: options.layer_index,
        sink_proj_rows,
        o_gate_proj_rows,
    };
    let receipt = L23GeodesicAntitiltReceipt {
        layer_index: options.layer_index,
        num_heads,
        head_dim,
        copy_heads: target_heads.clone(),
        sink_angle_deg: options.sink_angle_deg,
        o_gate_angle_deg: options.o_gate_angle_deg,
        mean_sink_tilt_logit_delta: sink_delta_sum / (target_heads.len() as f64),
        mean_o_gate_tilt_logit_delta: gate_delta_sum / (gate_row_cnt.max(1) as f64),
        max_bg_abs_logit_shift: max_bg_abs_shift,
        max_row_norm_rel_drift: max_rel_drift,
        qk_perturbation_l2: 0.0,
    };
    Ok((spec, receipt))
}
