//! Submerged GQA pointer residual pullback helper with per-KV-head `AttendNaturalKeys` fiber
//! pullback, anti-self-loop check, and idempotent `(GqaWindow, head)` gate decomposition
//! (`lowering::pointer_worker`).

use crate::discovery::gqa_bus::GqaPointerLayer;
use crate::error::V2CompilerError;
use crate::ir::{GqaWindow, PointerActuation, TriggerHandle};
use crate::lowering::tables::CaptureRegistry;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec, rms_norm_slice, StateMatrix};

/// Per-`(GqaWindow, head)` idempotent gate request `(key, sign, gate_angle_budget, raw_head_pullback)`.
pub(crate) type SharedGateRequest = ((GqaWindow, usize), f64, f64, Vec<f64>);

pub(crate) struct PointerGeneratorParts {
    /// Optional unit query vector in `q_forb^⊥` paired with its signed angle contribution.
    pub query_component: Option<(Vec<f64>, f64)>,
    /// Per-`(GqaWindow, head)` idempotent gate request `(sign, gate_angle_budget, raw_head_pullback)`.
    pub shared_gates: Vec<SharedGateRequest>,
    pub q_forb: OrthonormalSubspace,
}

fn mean_normed_passthrough_key_single_kv(
    gqa: &GqaPointerLayer,
    kv_head: usize,
    states: &StateMatrix,
) -> Result<Vec<f64>, V2CompilerError> {
    if states.hidden_dim() != gqa.hidden_dim {
        return Err(V2CompilerError::DimensionMismatch {
            context: "AttendNaturalKeys",
            expected: gqa.hidden_dim,
            actual: states.hidden_dim(),
        });
    }
    let pass_d = gqa.passthrough_dim();
    let scale = 1.0 / (states.nrows() as f64);
    let r0 = kv_head * gqa.head_dim;
    let mut acc = vec![0.0_f64; pass_d];
    for r in 0..states.nrows() {
        let h_norm = rms_norm_slice(states.row(r), &gqa.input_norm_scale, 1e-6);
        let k_raw: Vec<f64> = (0..gqa.head_dim)
            .map(|i| dot_f64(gqa.w_k_proj.row(r0 + i), &h_norm))
            .collect();
        let k_normed = rms_norm_slice(&k_raw, &gqa.k_norm_scale, 1e-6);
        for p in 0..pass_d {
            acc[p] += k_normed[gqa.rotary_dim + p] * scale;
        }
    }
    Ok(acc)
}

fn matrices_alias_cursor(a: &StateMatrix, b: &StateMatrix) -> bool {
    if a.hidden_dim() != b.hidden_dim() {
        return false;
    }
    if a.nrows() == b.nrows() {
        let mut max_diff = 0.0_f64;
        for r in 0..a.nrows() {
            for (&x, &y) in a.row(r).iter().zip(b.row(r)) {
                max_diff = max_diff.max((x - y).abs());
            }
        }
        if max_diff <= 1e-7 {
            return true;
        }
    }
    let ma = a.mean_row();
    let mb = b.mean_row();
    let diff_norm: f64 = ma
        .iter()
        .zip(&mb)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt();
    diff_norm <= 1e-7 * l2_norm(&ma).max(1.0)
}

/// Decompose a [`PointerActuation`] into a role-asymmetric submerged query generator + idempotent
/// `(GqaWindow, head)` gate requests for $\mathfrak{so}(d)$ Lie coalescing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn extract_pointer_generator_parts(
    leaf_label: &str,
    trigger: TriggerHandle,
    window: GqaWindow,
    gqa: &GqaPointerLayer,
    actuation: &PointerActuation,
    theta: f64,
    on_cursor_pre_mlp: &StateMatrix,
    pos_residuals: &StateMatrix,
    w_u_top_basis: Option<&OrthonormalSubspace>,
    registry: &CaptureRegistry,
) -> Result<PointerGeneratorParts, V2CompilerError> {
    gqa.validate_pointer_actuation(actuation)?;
    let mu_h = pos_residuals.mean_row();

    match actuation {
        PointerActuation::GazePull {
            symbolic_copy_heads,
            passthrough_delta,
        } => {
            let q_forb = gqa.build_query_reader_forbidden_basis(
                symbolic_copy_heads.as_slice(),
                w_u_top_basis,
                true,
            )?;
            let mut raw = vec![0.0_f64; gqa.hidden_dim];
            for &h in symbolic_copy_heads.as_slice() {
                let pb_q = gqa.pullback_query_passthrough(h, passthrough_delta);
                for (dst, &src) in raw.iter_mut().zip(&pb_q) {
                    *dst += src;
                }
            }
            let sub = q_forb.project_out(&raw);
            let unit_q =
                normalize_unit_vec(&sub).ok_or_else(|| V2CompilerError::DegenerateProjectedTarget {
                    rule: leaf_label.to_string(),
                    norm: l2_norm(&sub),
                })?;
            Ok(PointerGeneratorParts {
                query_component: Some((unit_q, theta)),
                shared_gates: Vec::new(),
                q_forb,
            })
        }

        PointerActuation::FocusHeadGates {
            boost_symbolic_copy_heads,
            squelch_broad_semantic_heads,
        } => {
            let mut all_heads = boost_symbolic_copy_heads.clone();
            all_heads.extend_from_slice(squelch_broad_semantic_heads.as_slice());
            let q_forb = gqa.build_query_reader_forbidden_basis(&all_heads, w_u_top_basis, false)?;
            let mut shared_gates = Vec::with_capacity(all_heads.len());
            for &h in boost_symbolic_copy_heads {
                shared_gates.push(((window, h), 1.0, theta, gqa.pullback_head_gate(h, &mu_h)));
            }
            for &h in squelch_broad_semantic_heads.as_slice() {
                shared_gates.push(((window, h), -1.0, theta, gqa.pullback_head_gate(h, &mu_h)));
            }
            Ok(PointerGeneratorParts {
                query_component: None,
                shared_gates,
                q_forb,
            })
        }

        PointerActuation::CoupledGazeAndGate {
            symbolic_copy_heads,
            broad_semantic_heads,
            passthrough_delta,
            query_weight,
            gate_weight,
        } => {
            let q_forb = gqa.build_query_reader_forbidden_basis(
                symbolic_copy_heads.as_slice(),
                w_u_top_basis,
                false,
            )?;
            let wq = query_weight.max(0.0);
            let wg = gate_weight.max(0.0);
            let w_hypot = wq.hypot(wg).max(1e-12);

            let query_component = if wq > 0.0 {
                let mut raw_q = vec![0.0_f64; gqa.hidden_dim];
                for &h in symbolic_copy_heads.as_slice() {
                    let pb_q = gqa.pullback_query_passthrough(h, passthrough_delta);
                    for (dst, &src) in raw_q.iter_mut().zip(&pb_q) {
                        *dst += src;
                    }
                }
                let sub_q = q_forb.project_out(&raw_q);
                let unit_q = normalize_unit_vec(&sub_q).ok_or_else(|| {
                    V2CompilerError::DegenerateProjectedTarget {
                        rule: leaf_label.to_string(),
                        norm: l2_norm(&sub_q),
                    }
                })?;
                Some((unit_q, theta * (wq / w_hypot)))
            } else {
                None
            };

            let mut shared_gates = Vec::new();
            if wg > 0.0 {
                let gate_theta = theta * (wg / w_hypot);
                for &h in symbolic_copy_heads.as_slice() {
                    shared_gates.push((
                        (window, h),
                        1.0,
                        gate_theta,
                        gqa.pullback_head_gate(h, &mu_h),
                    ));
                }
                for &h in broad_semantic_heads {
                    shared_gates.push((
                        (window, h),
                        -1.0,
                        gate_theta,
                        gqa.pullback_head_gate(h, &mu_h),
                    ));
                }
            }

            Ok(PointerGeneratorParts {
                query_component,
                shared_gates,
                q_forb,
            })
        }

        PointerActuation::AttendNaturalKeys {
            symbolic_copy_heads,
            key_span,
        } => {
            let key_cap = registry.resolve_key_span(*key_span, window.target_gqa())?;
            if matrices_alias_cursor(&key_cap.target_key_residuals, pos_residuals)
                || matrices_alias_cursor(&key_cap.target_key_residuals, on_cursor_pre_mlp)
            {
                return Err(V2CompilerError::SelfLoopNaturalKeyCapture {
                    key_span: key_span.to_string(),
                    trigger: trigger.to_string(),
                    gqa_layer: window.target_gqa().get(),
                });
            }

            let q_forb = gqa.build_query_reader_forbidden_basis(
                symbolic_copy_heads.as_slice(),
                w_u_top_basis,
                true,
            )?;
            let grp = gqa.kv_group_size();
            let mut raw = vec![0.0_f64; gqa.hidden_dim];
            for &h in symbolic_copy_heads.as_slice() {
                let kv_h = h / grp;
                let k_tgt =
                    mean_normed_passthrough_key_single_kv(gqa, kv_h, &key_cap.target_key_residuals)?;
                let k_bg = mean_normed_passthrough_key_single_kv(
                    gqa,
                    kv_h,
                    &key_cap.background_key_residuals,
                )?;
                let diff: Vec<f64> = k_tgt.iter().zip(&k_bg).map(|(a, b)| a - b).collect();
                if let Some(delta_unit) = normalize_unit_vec(&diff) {
                    let pb_q = gqa.pullback_query_passthrough(h, &delta_unit);
                    for (dst, &src) in raw.iter_mut().zip(&pb_q) {
                        *dst += src;
                    }
                }
            }
            let sub = q_forb.project_out(&raw);
            let unit_q =
                normalize_unit_vec(&sub).ok_or_else(|| V2CompilerError::DegenerateProjectedTarget {
                    rule: leaf_label.to_string(),
                    norm: l2_norm(&sub),
                })?;
            Ok(PointerGeneratorParts {
                query_component: Some((unit_q, theta)),
                shared_gates: Vec::new(),
                q_forb,
            })
        }

        PointerActuation::AutoCloakCopyHeads { max_heads } => {
            let squelch_heads = gqa.rank_passthrough_copy_heads(*max_heads)?;
            let q_forb = gqa.build_query_reader_forbidden_basis(&squelch_heads, w_u_top_basis, false)?;
            let mut shared_gates = Vec::with_capacity(squelch_heads.len());
            for &h in &squelch_heads {
                shared_gates.push(((window, h), -1.0, theta, gqa.pullback_head_gate(h, &mu_h)));
            }
            Ok(PointerGeneratorParts {
                query_component: None,
                shared_gates,
                q_forb,
            })
        }
    }
}
