//! Zero-leak foreign-key RoPE-passthrough query delta synthesis and `Boundary` self-inhibition
//! paired with [`NoPe16Codebook`] / `NopeRelationalBridge`.

use portia_compiler::discovery::gqa_bus::{
    EpistemicAxis, EpistemicProjection, GqaPointerLayer, IntoEpistemicProjection, NoPe16Codebook,
};
use portia_compiler::numerics::{dot_f64, l2_norm, normalize_unit_vec, rms_norm_slice, StateMatrix};
use portia_compiler::V2CompilerError;

fn mean_passthrough_key_for_states(
    gqa: &GqaPointerLayer,
    copy_heads: &[usize],
    states: &StateMatrix,
) -> Result<Vec<f64>, V2CompilerError> {
    if states.hidden_dim() != gqa.hidden_dim {
        return Err(V2CompilerError::DimensionMismatch {
            context: "mean_passthrough_key_for_states",
            expected: gqa.hidden_dim,
            actual: states.hidden_dim(),
        });
    }
    let pass_d = gqa.passthrough_dim();
    let grp = gqa.kv_group_size().max(1);
    let mut kv_heads = Vec::new();
    for &h in copy_heads {
        if h >= gqa.num_q_heads {
            return Err(V2CompilerError::HeadOutOfRange {
                head: h,
                num_q_heads: gqa.num_q_heads,
            });
        }
        let kv_h = h / grp;
        if !kv_heads.contains(&kv_h) {
            kv_heads.push(kv_h);
        }
    }
    let scale = 1.0 / ((states.nrows() * kv_heads.len().max(1)) as f64);
    let mut acc = vec![0.0_f64; pass_d];
    for r in 0..states.nrows() {
        let h_norm = rms_norm_slice(states.row(r), &gqa.input_norm_scale, 1e-6);
        for &kv_h in &kv_heads {
            let r0 = kv_h * gqa.head_dim;
            let k_raw: Vec<f64> = (0..gqa.head_dim)
                .map(|i| dot_f64(gqa.w_k_proj.row(r0 + i), &h_norm))
                .collect();
            let k_normed = rms_norm_slice(&k_raw, &gqa.k_norm_scale, 1e-6);
            for p in 0..pass_d {
                acc[p] += k_normed[gqa.rotary_dim + p] * scale;
            }
        }
    }
    Ok(acc)
}

/// Extract a unit RoPE-passthrough (`[rotary_dim .. head_dim)`) structural foreign-key contrast
/// vector across `copy_heads` from calibration states (`k_fk - w_comp - w_prose - w_think`)
/// with zero `v_ov_role` training-token value leak.
pub fn synthesize_fk_passthrough_query_delta(
    gqa: &GqaPointerLayer,
    copy_heads: &[usize],
    fk_target_states: &StateMatrix,
    competitor_col_states: &StateMatrix,
    prose_decoy_states: Option<&StateMatrix>,
    scratchpad_decoy_states: Option<&StateMatrix>,
) -> Result<Vec<f64>, V2CompilerError> {
    if copy_heads.is_empty() {
        return Err(V2CompilerError::InvalidConfig {
            context: "synthesize_fk_passthrough_query_delta",
            reason: "copy_heads must not be empty".to_string(),
        });
    }
    let k_fk = mean_passthrough_key_for_states(gqa, copy_heads, fk_target_states)?;
    let k_comp = mean_passthrough_key_for_states(gqa, copy_heads, competitor_col_states)?;
    let k_prose = match prose_decoy_states {
        Some(s) => Some(mean_passthrough_key_for_states(gqa, copy_heads, s)?),
        None => None,
    };
    let k_think = match scratchpad_decoy_states {
        Some(s) => Some(mean_passthrough_key_for_states(gqa, copy_heads, s)?),
        None => None,
    };

    let (w_comp, w_prose, w_think) = match (k_prose.is_some(), k_think.is_some()) {
        (true, true) => (0.40, 0.30, 0.30),
        (true, false) => (0.60, 0.40, 0.0),
        (false, true) => (0.60, 0.0, 0.40),
        (false, false) => (1.00, 0.0, 0.0),
    };

    let mut delta = vec![0.0_f64; gqa.passthrough_dim()];
    for i in 0..delta.len() {
        let mut v = k_fk[i] - w_comp * k_comp[i];
        if let Some(ref kp) = k_prose {
            v -= w_prose * kp[i];
        }
        if let Some(ref kt) = k_think {
            v -= w_think * kt[i];
        }
        delta[i] = v;
    }
    normalize_unit_vec(&delta).ok_or_else(|| V2CompilerError::DegenerateProjectedTarget {
        rule: "fk_passthrough_query_delta".to_string(),
        norm: 0.0,
    })
}

/// Pull a unit RoPE-passthrough FK contrast vector back onto `copy_heads` inside a
/// [`NoPe16Codebook`]'s `query_forbidden` nullspace (`ker(W_V ∪ W_U_top)` + rotary/gate guards),
/// guaranteeing zero `W_V` / `v_ov_role` contamination.
pub fn project_submerged_fk_query_selector(
    gqa: &GqaPointerLayer,
    copy_heads: &[usize],
    passthrough_delta: &[f64],
    codebook: &NoPe16Codebook,
) -> Result<Vec<f64>, V2CompilerError> {
    if passthrough_delta.len() != gqa.passthrough_dim() {
        return Err(V2CompilerError::DimensionMismatch {
            context: "project_submerged_fk_query_selector",
            expected: gqa.passthrough_dim(),
            actual: passthrough_delta.len(),
        });
    }
    if copy_heads.is_empty() {
        return Err(V2CompilerError::InvalidConfig {
            context: "project_submerged_fk_query_selector",
            reason: "copy_heads must not be empty".to_string(),
        });
    }
    let mut raw_q = vec![0.0_f64; gqa.hidden_dim];
    for &h in copy_heads {
        if h >= gqa.num_q_heads {
            return Err(V2CompilerError::HeadOutOfRange {
                head: h,
                num_q_heads: gqa.num_q_heads,
            });
        }
        let pb = gqa.pullback_query_passthrough(h, passthrough_delta);
        for (dst, &qv) in raw_q.iter_mut().zip(&pb) {
            *dst += qv;
        }
    }
    let clean = codebook
        .query_forbidden
        .project_out(&codebook.query_forbidden.project_out(&raw_q));
    normalize_unit_vec(&clean).ok_or_else(|| V2CompilerError::DegenerateProjectedTarget {
        rule: "submerged_fk_query_selector".to_string(),
        norm: l2_norm(&clean),
    })
}

/// Build the `Provenance` epistemic read projection with `Boundary` self-inhibition and
/// `<think>` `Verification` suppression (`Provenance - w_boundary * Boundary - w_think * Verification`).
pub fn sql_fk_boundary_inhibited_projection(
    boundary_weight: f64,
    verification_weight: f64,
) -> Result<EpistemicProjection, V2CompilerError> {
    (EpistemicAxis::Provenance
        - boundary_weight * EpistemicAxis::Boundary
        - verification_weight * EpistemicAxis::Verification)
        .into_projection()
}
