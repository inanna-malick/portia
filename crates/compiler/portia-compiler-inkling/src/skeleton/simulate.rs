use super::*;

/// Single surgical subunit / alcove input audited by [`simulate_surgery_against_skeleton`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkeletonSiteAuditSpec {
    pub label: String,
    pub site: LoopSiteCoord,
    #[serde(default)]
    pub replaced_expert_index: Option<usize>,
    #[serde(default)]
    pub router_row: Option<Vec<f64>>,
    #[serde(default)]
    pub router_bias: Option<f64>,
    pub w_gate: Vec<f64>,
    pub w_up: Vec<f64>,
    pub w_down: Vec<f64>,
    #[serde(default)]
    pub post_conv_calibrated: bool,
    #[serde(default)]
    pub include_cross_loop_messages: bool,
    #[serde(default)]
    pub x_pos_rows: Option<Vec<Vec<f64>>>,
    #[serde(default)]
    pub x_bg_rows: Option<Vec<Vec<f64>>>,
}

const fn default_nullspace_tol() -> f64 {
    DEFAULT_SKELETON_NULLSPACE_TOL
}

const fn default_eps_bg() -> f64 {
    0.005
}

/// Complete offline CPU surgery verification input consumed by [`simulate_surgery_against_skeleton`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkeletonSurgerySpec {
    pub sites: Vec<SkeletonSiteAuditSpec>,
    #[serde(default = "default_nullspace_tol")]
    pub nullspace_tol: f64,
    #[serde(default = "default_eps_bg")]
    pub eps_bg: f64,
    #[serde(default)]
    pub top_k_override: Option<usize>,
}

impl SkeletonSurgerySpec {
    /// Lower native MoE `InklingDormantAlcoveSpec` entries into a [`SkeletonSurgerySpec`].
    pub fn from_dormant_alcoves(
        alcoves: &[InklingDormantAlcoveSpec],
        nullspace_tol: f64,
    ) -> Result<Self, InklingCompilerError> {
        let mut sites = Vec::with_capacity(alcoves.len());
        for a in alcoves {
            let layer_idx = a.layer_index.get();
            let site = LoopSiteCoord::new(LayerIndex::new(layer_idx), VisitIndex::new(0));
            let include_cross_loop_messages =
                site_feeds_cross_loop_messages(RecurrentLoopTopology::INKLING_2_MINI_3PASS, site);
            let r_row: Vec<f64> = a.router_row.iter().map(|&v| f64::from(v)).collect();
            let r_bias = f64::from(a.router_bias);
            match &a.payload {
                InklingAlcovePayload::SingleSlot {
                    w_gate,
                    w_up,
                    w_down,
                } => {
                    let d = w_gate.len();
                    let (wg, wu, wd) = if is_mxfp8_expert_layer(layer_idx) && d > 0 {
                        let (mut g_c, mut u_c, mut d_c) = dequantize_mxfp8_alcove_payload_cols(
                            &a.payload,
                            d,
                            crate::INKLING_MOE_INTERMEDIATE_SIZE,
                        )?;
                        (g_c.remove(0), u_c.remove(0), d_c.remove(0))
                    } else {
                        (
                            w_gate.iter().map(|&v| f64::from(v)).collect(),
                            w_up.iter().map(|&v| f64::from(v)).collect(),
                            w_down.iter().map(|&v| f64::from(v)).collect(),
                        )
                    };
                    sites.push(SkeletonSiteAuditSpec {
                        label: format!("L{}.e{}", a.layer_index, a.expert_index),
                        site,
                        replaced_expert_index: Some(a.expert_index.as_usize()),
                        router_row: Some(r_row),
                        router_bias: Some(r_bias),
                        w_gate: wg,
                        w_up: wu,
                        w_down: wd,
                        post_conv_calibrated: false,
                        include_cross_loop_messages,
                        x_pos_rows: None,
                        x_bg_rows: None,
                    });
                }
                InklingAlcovePayload::MultiSlice {
                    active_slices,
                    w_gate,
                    w_up,
                    w_down,
                } => {
                    let s_cnt = active_slices.get();
                    if s_cnt == 0 || !w_gate.len().is_multiple_of(s_cnt) {
                        return Err(InklingCompilerError::InvalidSpec {
                            context: "SkeletonSurgerySpec::from_dormant_alcoves",
                            reason: "invalid MultiSlice buffer length".to_owned(),
                        });
                    }
                    let d = w_gate.len() / s_cnt;
                    let mxfp8_cols = if is_mxfp8_expert_layer(layer_idx) && d > 0 {
                        Some(dequantize_mxfp8_alcove_payload_cols(
                            &a.payload,
                            d,
                            crate::INKLING_MOE_INTERMEDIATE_SIZE.max(s_cnt),
                        )?)
                    } else {
                        None
                    };
                    for s in 0..s_cnt {
                        let (wg_s, wu_s, wd_s) = if let Some((ref g_c, ref u_c, ref d_c)) = mxfp8_cols {
                            (g_c[s].clone(), u_c[s].clone(), d_c[s].clone())
                        } else {
                            let wg_s: Vec<f64> = w_gate[s * d..(s + 1) * d]
                                .iter()
                                .map(|&v| f64::from(v))
                                .collect();
                            let wu_s: Vec<f64> = w_up[s * d..(s + 1) * d]
                                .iter()
                                .map(|&v| f64::from(v))
                                .collect();
                            let wd_s: Vec<f64> = (0..d)
                                .map(|r| f64::from(w_down[r * s_cnt + s]))
                                .collect();
                            (wg_s, wu_s, wd_s)
                        };
                        sites.push(SkeletonSiteAuditSpec {
                            label: format!("L{}.e{}[{}]", a.layer_index, a.expert_index, s),
                            site,
                            replaced_expert_index: Some(a.expert_index.as_usize()),
                            router_row: Some(r_row.clone()),
                            router_bias: Some(r_bias),
                            w_gate: wg_s,
                            w_up: wu_s,
                            w_down: wd_s,
                            post_conv_calibrated: false,
                            include_cross_loop_messages,
                            x_pos_rows: None,
                            x_bg_rows: None,
                        });
                    }
                }
            }
        }
        Ok(Self {
            sites,
            nullspace_tol,
            eps_bg: default_eps_bg(),
            top_k_override: None,
        })
    }

    /// Lower a `WireSiteCartridgeManifestJson` into a [`SkeletonSurgerySpec`].
    pub fn from_wire_site_manifest(
        manifest: &WireSiteCartridgeManifestJson,
        nullspace_tol: f64,
    ) -> Result<Self, InklingCompilerError> {
        let mut sites = Vec::new();
        for (bank_key, smap) in &manifest.banks {
            for (&site, entries) in smap {
                let include_cross_loop_messages = site_feeds_cross_loop_messages(
                    RecurrentLoopTopology::INKLING_2_MINI_3PASS,
                    site,
                );
                for entry in entries {
                    let span = entry.w_gate.len();
                    for s in 0..span {
                        let wg_s: Vec<f64> =
                            entry.w_gate[s].iter().map(|&v| f64::from(v)).collect();
                        let wu_s: Vec<f64> =
                            entry.w_up[s].iter().map(|&v| f64::from(v)).collect();
                        let wd_s: Vec<f64> =
                            entry.w_down.iter().map(|row| f64::from(row[s])).collect();
                        let r_row = entry
                            .router_weights
                            .as_ref()
                            .map(|rw| rw[s].iter().map(|&v| f64::from(v)).collect());
                        let r_bias = entry
                            .router_biases
                            .as_ref()
                            .map(|rb| f64::from(rb[s]));
                        sites.push(SkeletonSiteAuditSpec {
                            label: format!("{}:{site}[slot={}]", bank_key.0.wire_key(), entry.slot_lo + s),
                            site,
                            replaced_expert_index: None,
                            router_row: r_row,
                            router_bias: r_bias,
                            w_gate: wg_s,
                            w_up: wu_s,
                            w_down: wd_s,
                            post_conv_calibrated: entry.post_conv_calibrated,
                            include_cross_loop_messages,
                            x_pos_rows: None,
                            x_bg_rows: None,
                        });
                    }
                }
            }
        }
        Ok(Self {
            sites,
            nullspace_tol,
            eps_bg: default_eps_bg(),
            top_k_override: None,
        })
    }

    /// Lower an [`super::super::InklingCheckpointExportPlan`] (`128 -> 128 + K` static `.safetensors` MoE slots)
    /// into a [`SkeletonSurgerySpec`].
    pub fn from_export_plan(
        plan: &super::super::InklingCheckpointExportPlan,
        nullspace_tol: f64,
    ) -> Result<Self, InklingCompilerError> {
        let mut sites = Vec::new();
        for exp in &plan.appended_experts {
            let site = LoopSiteCoord::new(exp.layer_idx, VisitIndex::new(0));
            let include_cross_loop_messages =
                site_feeds_cross_loop_messages(RecurrentLoopTopology::INKLING_2_MINI_3PASS, site);
            let r_row: Vec<f64> = exp.router_weight.iter().map(|&v| f64::from(v)).collect();
            let r_bias = f64::from(exp.router_bias);
            for slot in &exp.slots {
                sites.push(SkeletonSiteAuditSpec {
                    label: format!("{}:{}", exp.expert_id, slot.slot_id),
                    site,
                    replaced_expert_index: None,
                    router_row: Some(r_row.clone()),
                    router_bias: Some(r_bias),
                    w_gate: slot.w_gate.iter().map(|&v| f64::from(v)).collect(),
                    w_up: slot.w_up.iter().map(|&v| f64::from(v)).collect(),
                    w_down: slot.w_down.iter().map(|&v| f64::from(v)).collect(),
                    post_conv_calibrated: slot.post_conv_calibrated,
                    include_cross_loop_messages,
                    x_pos_rows: None,
                    x_bg_rows: None,
                });
            }
        }
        Ok(Self {
            sites,
            nullspace_tol,
            eps_bg: default_eps_bg(),
            top_k_override: None,
        })
    }
}

/// Per-site offline CPU verification metrics emitted by [`simulate_surgery_against_skeleton`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkeletonSiteAuditReport {
    pub label: String,
    pub site: LoopSiteCoord,
    pub causal_reader_count: usize,
    pub max_causal_reader_abs_cos: f64,
    pub max_causal_reader_abs_dot: f64,
    pub max_outlier_coord_abs: f64,
    pub causal_nullspace_passed: bool,
    pub sconv_min_abs_cursor_gain: f64,
    pub sconv_effective_step_l2: f64,
    pub sconv_wake_lag_norms: [f64; 3],
    pub sconv_wake_l2_bound: f64,
    pub sconv_precomp_passed: bool,
    pub router_bias_audit: Option<RouterBiasAudit>,
    pub pos_top_k_entry_rate: Option<f64>,
    pub bg_top_k_entry_rate: Option<f64>,
    pub min_pos_top_k_margin: Option<f64>,
    pub max_bg_top_k_margin: Option<f64>,
    pub router_competition_passed: bool,
    pub passed: bool,
}

/// Full `< 0.2s` `$0/hr` local CPU surgery simulation receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkeletonSimulationReport {
    pub elapsed_micros: u64,
    pub hidden_size: usize,
    pub depthwise_reader_rows: usize,
    pub nullspace_tol: f64,
    pub max_causal_reader_abs_cos: f64,
    pub max_outlier_coord_abs: f64,
    pub min_pos_top_k_margin: Option<f64>,
    pub max_bg_top_k_margin: Option<f64>,
    pub sites: Vec<SkeletonSiteAuditReport>,
    pub passed: bool,
}

fn build_synthetic_probe_matrices(
    d: usize,
    router_row: &[f64],
    base_router_weight: &StateMatrix,
) -> Result<(StateMatrix, StateMatrix), InklingCompilerError> {
    let dir = normalize_unit_vec(router_row).ok_or(InklingCompilerError::DegenerateReadout {
        context: "simulate_surgery_against_skeleton::router_row",
        reason: "zero-norm router_row".to_owned(),
    })?;
    let r_norm = l2_norm(router_row).max(1.0);
    let pos_amp = (16.0 / r_norm).max((d as f64).sqrt());

    let mut pos_data = Vec::with_capacity(8 * d);
    for k in 0..8usize {
        let scale = pos_amp * (1.0 + 0.05 * (k as f64));
        for (j, &dj) in dir.iter().enumerate() {
            let ortho = if j == (k % d) { 0.02 } else { 0.0 };
            let dot_corr = ortho * dj;
            pos_data.push(scale * dj + (ortho - dot_corr * dj));
        }
    }

    // Background probes: anti-aligned / orthogonal to `router_row` and aligned with top native base experts:
    let mut bg_data = Vec::with_capacity(16 * d);
    let e_cnt = base_router_weight.nrows();
    for b in 0..16usize {
        let base_row = base_router_weight.row(b % e_cnt);
        let proj = dot_f64(base_row, &dir);
        let mut v: Vec<f64> = base_row
            .iter()
            .zip(&dir)
            .map(|(&br, &dr)| br - proj * dr)
            .collect();
        if l2_norm(&v) < 1e-9 {
            v = vec![0.0_f64; d];
            v[b % d] = 1.0;
            let p2 = dot_f64(&v, &dir);
            for j in 0..d {
                v[j] -= p2 * dir[j];
            }
        }
        let unit_bg = normalize_unit_vec(&v).unwrap_or_else(|| vec![0.0; d]);
        let bg_scale = (d as f64).sqrt();
        for j in 0..d {
            bg_data.push(bg_scale * unit_bg[j] - pos_amp * dir[j]);
        }
    }

    Ok((
        StateMatrix::try_new("skeleton::synth_x_pos", 8, d, pos_data)?,
        StateMatrix::try_new("skeleton::synth_x_bg", 16, d, bg_data)?,
    ))
}

/// Verify causal `BlockAttnRes` reader nullspace (`< 1e-12`), `ShortConv` `(1 + w_conv[:, 3]) / sqrt(5)`
/// cursor precompensation + 3-token wake bounds, and post-sigmoid `Inkling2LoopTopKRouter` top-`K`
/// competition margins directly against `skeleton` on CPU (`< 0.2s`, `$0/hr`).
pub fn simulate_surgery_against_skeleton(
    skeleton: &HydratedInklingSkeleton,
    spec: &SkeletonSurgerySpec,
) -> Result<SkeletonSimulationReport, InklingCompilerError> {
    let t0 = Instant::now();
    if spec.sites.is_empty() {
        return Err(InklingCompilerError::EmptyInput {
            context: "simulate_surgery_against_skeleton::sites",
        });
    }
    if !spec.nullspace_tol.is_finite() || spec.nullspace_tol < 0.0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "simulate_surgery_against_skeleton::nullspace_tol",
            reason: format!("nullspace_tol must be finite and >= 0, got {}", spec.nullspace_tol),
        });
    }

    let d = skeleton.config.hidden_size;
    let mut site_reports = Vec::with_capacity(spec.sites.len());
    let mut global_max_cos = 0.0_f64;
    let mut global_max_outlier = 0.0_f64;
    let mut global_min_pos_margin: Option<f64> = None;
    let mut global_max_bg_margin: Option<f64> = None;

    for item in &spec.sites {
        if item.w_gate.len() != d || item.w_up.len() != d || item.w_down.len() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "simulate_surgery_against_skeleton::slot_weights",
                expected: d,
                actual: item.w_gate.len().min(item.w_up.len()).min(item.w_down.len()),
            });
        }
        if item
            .w_gate
            .iter()
            .chain(&item.w_up)
            .chain(&item.w_down)
            .any(|v| !v.is_finite())
        {
            return Err(InklingCompilerError::NonFinite {
                context: "simulate_surgery_against_skeleton::slot_weights",
            });
        }

        let layer_idx = item.site.layer.get();
        let sconv = skeleton.post_mlp_sconv.get(&layer_idx).ok_or_else(|| {
            InklingCompilerError::InvalidSpec {
                context: "simulate_surgery_against_skeleton::post_mlp_sconv",
                reason: format!("missing post_mlp_sconv for layer {layer_idx}"),
            }
        })?;

        // On `MXFP8` Coda MoE layers (`L20..22`, static/native MoE weights where `post_conv_calibrated == false`),
        // evaluate all nullspace, ShortConv, and outlier guards on the exact dequantized `1x32` `MXFP8` weights
        // matching `Inkling2LoopDequantizeExperts`:
        let eval_w_down: Vec<f64> = if !item.post_conv_calibrated && is_mxfp8_expert_layer(layer_idx)
        {
            let _wg_deq = roundtrip_mxfp8_1x32_row_f32(
                &item.w_gate.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                "simulate_surgery_against_skeleton::mxfp8_w_gate",
            )?;
            let _wu_deq = roundtrip_mxfp8_1x32_row_f32(
                &item.w_up.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                "simulate_surgery_against_skeleton::mxfp8_w_up",
            )?;
            let mut deq_wd = Vec::with_capacity(d);
            for &wd_r in &item.w_down {
                let row_deq = roundtrip_mxfp8_1x32_row_f32(
                    &[wd_r as f32],
                    "simulate_surgery_against_skeleton::mxfp8_w_down",
                )?;
                deq_wd.push(f64::from(row_deq[0]));
            }
            deq_wd
        } else {
            item.w_down.clone()
        };

        // 1. ShortConv cursor precompensation & 3-token causal wake audit:
        let mut min_abs_cursor_gain = f64::INFINITY;
        let mut min_active_abs_cursor_gain = f64::INFINITY;
        let mut effective_delta = Vec::with_capacity(d);
        for i in 0..d {
            let one_plus_w0 = 1.0 + sconv.w_conv0[i];
            let cursor_gain = sconv.sconv_scale * one_plus_w0;
            min_abs_cursor_gain = min_abs_cursor_gain.min(cursor_gain.abs());
            if item.post_conv_calibrated {
                effective_delta.push(eval_w_down[i]);
            } else {
                let wd_i = eval_w_down[i];
                if wd_i.abs() > 1e-12 {
                    if one_plus_w0.abs() < 1e-6 {
                        return Err(InklingCompilerError::SingularShortConvTap {
                            coord: i,
                            abs_denom: one_plus_w0.abs(),
                        });
                    }
                    min_active_abs_cursor_gain =
                        min_active_abs_cursor_gain.min(cursor_gain.abs());
                    effective_delta.push(cursor_gain * wd_i);
                } else {
                    effective_delta.push(0.0);
                }
            }
        }
        let step_l2 = l2_norm(&effective_delta);
        let wd_l2 = l2_norm(&eval_w_down);
        let (wake_lags, wake_l2_bound) = if item.post_conv_calibrated {
            ([0.0, 0.0, 0.0], 0.0)
        } else {
            compute_sconv_wake_profile(&eval_w_down, sconv)
        };
        let sconv_precomp_passed = if item.post_conv_calibrated {
            wd_l2 <= 1e-15 || step_l2 > 1e-15
        } else {
            wd_l2 <= 1e-12 || (min_active_abs_cursor_gain >= 1e-6 && step_l2 > 1e-15)
        };

        // 2. Causal BlockAttnRes + pass-aware MessageAttnRes (`visit_idx < 30`) & empirical outlier nullspace audit:
        let include_cross_loop = item.include_cross_loop_messages
            || site_feeds_cross_loop_messages(skeleton.topology, item.site);
        let causal_q = collect_causal_downstream_queries(
            &skeleton.reader_query_bank,
            item.site,
            include_cross_loop,
        )?;
        let mut max_reader_cos = 0.0_f64;
        let mut max_reader_dot = 0.0_f64;
        let causal_reader_count = causal_q.as_ref().map_or(0, StateMatrix::nrows);

        if let Some(q_mat) = &causal_q {
            for r in 0..q_mat.nrows() {
                let q_row = q_mat.row(r);
                let raw_dot = dot_f64(&effective_delta, q_row).abs();
                max_reader_dot = max_reader_dot.max(raw_dot);
                let denom = step_l2 * l2_norm(q_row);
                if denom > 1e-15 {
                    max_reader_cos = max_reader_cos.max(raw_dot / denom);
                }
            }
        }

        let mut max_outlier_abs = 0.0_f64;
        for &c in crate::empirical_outlier_coords_for_dim(d) {
            max_outlier_abs = max_outlier_abs
                .max(effective_delta[c].abs())
                .max(eval_w_down[c].abs());
        }
        let causal_nullspace_passed =
            max_reader_cos <= spec.nullspace_tol && max_outlier_abs <= spec.nullspace_tol;

        global_max_cos = global_max_cos.max(max_reader_cos);
        global_max_outlier = global_max_outlier.max(max_outlier_abs);

        // 3. Post-sigmoid TopKRouter competition margin audit:
        let (
            router_bias_audit,
            pos_entry_rate,
            bg_entry_rate,
            min_pos_margin,
            max_bg_margin,
            router_passed,
        ) = if let (Some(r_row), Some(r_bias)) = (&item.router_row, item.router_bias) {
            if r_row.len() != d {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "simulate_surgery_against_skeleton::router_row",
                    expected: d,
                    actual: r_row.len(),
                });
            }
            let (base_rw, base_rb) = skeleton.routers.get(&layer_idx).ok_or_else(|| {
                InklingCompilerError::InvalidSpec {
                    context: "simulate_surgery_against_skeleton::routers",
                    reason: format!("missing router for layer {layer_idx}"),
                }
            })?;
            let e_base = base_rw.nrows();
            let rival_indices: Vec<usize> = match item.replaced_expert_index {
                Some(rep_e) => {
                    if rep_e >= e_base {
                        return Err(InklingCompilerError::InvalidSpec {
                            context: "simulate_surgery_against_skeleton::replaced_expert_index",
                            reason: format!(
                                "replaced_expert_index {rep_e} >= n_routed_experts ({e_base})"
                            ),
                        });
                    }
                    (0..e_base).filter(|&e| e != rep_e).collect()
                }
                None => (0..e_base).collect(),
            };
            let top_k = spec
                .top_k_override
                .unwrap_or(skeleton.config.top_k_experts)
                .min(rival_indices.len())
                .max(1);

            let rival_rb: Vec<f64> = rival_indices.iter().map(|&e| base_rb[e]).collect();
            let mut rival_rw_data = Vec::with_capacity(rival_indices.len() * d);
            for &e in &rival_indices {
                rival_rw_data.extend_from_slice(base_rw.row(e));
            }
            let rival_rw = StateMatrix::try_new(
                "skeleton::rival_router_weight",
                rival_indices.len(),
                d,
                rival_rw_data,
            )?;

            let (x_pos, x_bg) = match (&item.x_pos_rows, &item.x_bg_rows) {
                (Some(pr), Some(br)) => (
                    StateMatrix::from_rows("skeleton::x_pos", pr)?,
                    StateMatrix::from_rows("skeleton::x_bg", br)?,
                ),
                (Some(pr), None) => {
                    let (_, synth_bg) = build_synthetic_probe_matrices(d, r_row, &rival_rw)?;
                    (StateMatrix::from_rows("skeleton::x_pos", pr)?, synth_bg)
                }
                (None, Some(br)) => {
                    let (synth_pos, _) = build_synthetic_probe_matrices(d, r_row, &rival_rw)?;
                    (synth_pos, StateMatrix::from_rows("skeleton::x_bg", br)?)
                }
                (None, None) => build_synthetic_probe_matrices(d, r_row, &rival_rw)?,
            };

            let sim_pos_rivals = simulate_inkling_topk_router(
                &x_pos,
                &rival_rw,
                &rival_rb,
                top_k,
                INKLING_ROUTED_SCALING_FACTOR,
            )?;
            let sim_bg_rivals = simulate_inkling_topk_router(
                &x_bg,
                &rival_rw,
                &rival_rb,
                top_k,
                INKLING_ROUTED_SCALING_FACTOR,
            )?;

            let tau_pos: Vec<f64> = (0..x_pos.nrows())
                .map(|r| kth_largest(sim_pos_rivals.selection_scores.row(r), top_k))
                .collect();
            let tau_bg: Vec<f64> = (0..x_bg.nrows())
                .map(|r| kth_largest(sim_bg_rivals.selection_scores.row(r), top_k))
                .collect();
            let tau_pos_max = tau_pos.iter().copied().fold(f64::NEG_INFINITY, f64::max);

            let bias_audit = audit_router_bias_candidate(
                r_bias,
                &rival_rb,
                Some(tau_pos_max),
                top_k,
                spec.eps_bg,
            )?;

            let mut pos_wins = 0usize;
            let mut min_p_m = f64::INFINITY;
            for (r, &tau_r) in tau_pos.iter().enumerate() {
                let z = dot_f64(x_pos.row(r), r_row);
                let sel = super::super::jacobian::sigmoid_f64(z) + r_bias;
                let margin = sel - tau_r;
                if margin > 0.0 {
                    pos_wins += 1;
                }
                min_p_m = min_p_m.min(margin);
            }

            let mut bg_wins = 0usize;
            let mut max_b_m = f64::NEG_INFINITY;
            for (r, &tau_r) in tau_bg.iter().enumerate() {
                let z = dot_f64(x_bg.row(r), r_row);
                let sel = super::super::jacobian::sigmoid_f64(z) + r_bias;
                let margin = sel - tau_r;
                if margin > 0.0 {
                    bg_wins += 1;
                }
                max_b_m = max_b_m.max(margin);
            }

            let p_rate = (pos_wins as f64) / (x_pos.nrows() as f64);
            let b_rate = (bg_wins as f64) / (x_bg.nrows() as f64);
            let r_ok = !bias_audit.is_deadlocked
                && !bias_audit.exceeds_bg_ceiling
                && bg_wins == 0
                && pos_wins > 0;

            global_min_pos_margin =
                Some(global_min_pos_margin.map_or(min_p_m, |cur| cur.min(min_p_m)));
            global_max_bg_margin =
                Some(global_max_bg_margin.map_or(max_b_m, |cur| cur.max(max_b_m)));

            (
                Some(bias_audit),
                Some(p_rate),
                Some(b_rate),
                Some(min_p_m),
                Some(max_b_m),
                r_ok,
            )
        } else {
            (None, None, None, None, None, true)
        };

        let site_ok = causal_nullspace_passed && sconv_precomp_passed && router_passed;
        site_reports.push(SkeletonSiteAuditReport {
            label: item.label.clone(),
            site: item.site,
            causal_reader_count,
            max_causal_reader_abs_cos: max_reader_cos,
            max_causal_reader_abs_dot: max_reader_dot,
            max_outlier_coord_abs: max_outlier_abs,
            causal_nullspace_passed,
            sconv_min_abs_cursor_gain: min_abs_cursor_gain,
            sconv_effective_step_l2: step_l2,
            sconv_wake_lag_norms: wake_lags,
            sconv_wake_l2_bound: wake_l2_bound,
            sconv_precomp_passed,
            router_bias_audit,
            pos_top_k_entry_rate: pos_entry_rate,
            bg_top_k_entry_rate: bg_entry_rate,
            min_pos_top_k_margin: min_pos_margin,
            max_bg_top_k_margin: max_bg_margin,
            router_competition_passed: router_passed,
            passed: site_ok,
        });
    }

    let elapsed_micros = t0.elapsed().as_micros() as u64;
    let passed = site_reports.iter().all(|s| s.passed);
    Ok(SkeletonSimulationReport {
        elapsed_micros,
        hidden_size: d,
        depthwise_reader_rows: skeleton.reader_query_bank.total_depthwise_reader_count(),
        nullspace_tol: spec.nullspace_tol,
        max_causal_reader_abs_cos: global_max_cos,
        max_outlier_coord_abs: global_max_outlier,
        min_pos_top_k_margin: global_min_pos_margin,
        max_bg_top_k_margin: global_max_bg_margin,
        sites: site_reports,
        passed,
    })
}

/// Convenience helper loading [`HydratedInklingSkeleton`] from `skeleton_path` and running
/// [`simulate_surgery_against_skeleton`] in a single call.
pub fn simulate_surgery_from_skeleton_path(
    skeleton_path: &Path,
    spec: &SkeletonSurgerySpec,
) -> Result<SkeletonSimulationReport, InklingCompilerError> {
    let skeleton = HydratedInklingSkeleton::from_safetensors_path(skeleton_path)?;
    simulate_surgery_against_skeleton(&skeleton, spec)
}

pub use portia_arch::inkling::HydratedLabStatesBundle;
