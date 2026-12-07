use super::*;

/// Minimum `gate_pos` target inside `Inkling`'s Zener softcap Fisher sensitivity window (`[0.8, 4.2]`).
pub const MIN_ZENER_FISHER_GATE_POS: f64 = 0.8;

/// Maximum `gate_pos` target inside `Inkling`'s Zener softcap Fisher sensitivity window (`[0.8, 4.2]`),
/// avoiding the `195x` Fisher-information collapse at saturated `g >= 8.0`.
pub const MAX_ZENER_FISHER_GATE_POS: f64 = 4.2;

/// Default `gate_pos` / `active_gate` target (`3.4` inside `[0.8, 4.2]`) for `SoftcappedSwiGLU` Zener diodes.
pub const DEFAULT_ZENER_FISHER_GATE_POS: f64 = 3.4;

/// Operating targets and Gate-1 CV bounds for `SoftcappedSwiGLU` Zener diodes (`g_pos in [0.8, 4.2]`, default `3.4`, `g_neg <= -8.5`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiodeTargets {
    pub gate_pos: f64,
    pub gate_neg: f64,
    pub up_pos: f64,
    pub max_subcones: usize,
    pub min_internal_cos: f64,
    pub max_bg_abs_act: f64,
    pub min_pos_gate_cv: f64,
    pub gate_softcap: f64,
    pub up_softcap: f64,
}

impl Default for DiodeTargets {
    fn default() -> Self {
        Self {
            gate_pos: DEFAULT_ZENER_FISHER_GATE_POS,
            gate_neg: -8.5,
            up_pos: 1.0,
            max_subcones: 3,
            min_internal_cos: 0.92,
            max_bg_abs_act: 0.02,
            min_pos_gate_cv: MIN_ZENER_FISHER_GATE_POS,
            gate_softcap: INKLING_GATE_SOFTCAP,
            up_softcap: INKLING_UP_SOFTCAP,
        }
    }
}

impl DiodeTargets {
    pub fn verify(&self) -> Result<(), InklingCompilerError> {
        if !self.gate_pos.is_finite()
            || !self.gate_neg.is_finite()
            || !self.up_pos.is_finite()
            || !self.min_internal_cos.is_finite()
            || !self.max_bg_abs_act.is_finite()
            || !self.min_pos_gate_cv.is_finite()
            || !self.gate_softcap.is_finite()
            || !self.up_softcap.is_finite()
        {
            return Err(InklingCompilerError::InvalidSpec {
                context: "DiodeTargets",
                reason: "all DiodeTargets scalar parameters must be finite".to_string(),
            });
        }
        if self.gate_softcap > 0.0
            && !(MIN_ZENER_FISHER_GATE_POS..=MAX_ZENER_FISHER_GATE_POS).contains(&self.gate_pos)
        {
            return Err(InklingCompilerError::InvalidSpec {
                context: "DiodeTargets",
                reason: format!(
                    "gate_pos ({}) must lie within Zener softcap Fisher window [{MIN_ZENER_FISHER_GATE_POS}, {MAX_ZENER_FISHER_GATE_POS}] while gate_softcap ({}) > 0",
                    self.gate_pos, self.gate_softcap
                ),
            });
        }
        if self.gate_pos < MIN_ZENER_FISHER_GATE_POS {
            return Err(InklingCompilerError::InvalidSpec {
                context: "DiodeTargets",
                reason: format!(
                    "gate_pos ({}) must be >= {MIN_ZENER_FISHER_GATE_POS}",
                    self.gate_pos
                ),
            });
        }
        if self.gate_neg > -6.0 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "DiodeTargets",
                reason: format!(
                    "gate_neg ({}) risks SoftcappedSwiGLU trough (-0.270 at -1.22); require <= -6.0 (default -8.5)",
                    self.gate_neg
                ),
            });
        }
        if self.max_subcones == 0
            || !(-1.0 < self.min_internal_cos && self.min_internal_cos <= 1.0)
            || self.max_bg_abs_act <= 0.0
            || self.gate_softcap <= 0.0
            || self.up_softcap <= 0.0
            || self.up_pos <= 0.0
            || self.up_pos >= self.up_softcap
            || self.min_pos_gate_cv <= 0.0
            || self.min_pos_gate_cv > self.gate_pos
        {
            return Err(InklingCompilerError::InvalidSpec {
                context: "DiodeTargets",
                reason: "invalid subcone, positive up/CV, or softcap bounds".to_string(),
            });
        }
        Ok(())
    }
}

/// In-sample and Leave-Scenario-Group-Out CV Gate-1 diagnostics for a compiled `SoftcappedSwiGLU` Zener diode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gate1SlotDiagnostics {
    pub obligation_id: String,
    pub subcone_count: usize,
    pub min_pos_gate: f64,
    pub mean_pos_gate: f64,
    pub max_neg_gate: f64,
    pub max_neg_abs_gate_fn: f64,
    pub mean_pos_act: f64,
    pub max_bg_abs_act: f64,
    pub cv_min_pos_gate: f64,
    pub cv_max_bg_abs_act: f64,
    pub deployed_slot_passed: bool,
    pub gate1_passed: bool,
}

/// One compiled `SoftcappedSwiGLU` Zener diode slot (`w_gate, w_up, w_down`) + optional post-sigmoid router row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledInklingSlot {
    pub slot_id: String,
    pub layer_idx: LayerIndex,
    pub target_bank: CartridgeBank,
    pub pass_filter: Option<VisitIndex>,
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
    pub router_weight: Option<Vec<f32>>,
    pub router_bias: Option<f32>,
    pub post_conv_calibrated: bool,
}

/// Compiled `1..=K` sub-cone Zener diode slots + Gate-1 LGO-CV diagnostics and activation traces.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledInklingSlotBundle {
    pub slots: Vec<CompiledInklingSlot>,
    pub diagnostics: Gate1SlotDiagnostics,
    pub pos_gates: Vec<f64>,
    pub neg_gates: Vec<f64>,
    pub bg_gates: Vec<f64>,
    pub pos_acts: Vec<f64>,
    pub neg_acts: Vec<f64>,
    pub bg_acts: Vec<f64>,
    pub router_results: Vec<StaticRouterRowResult>,
}

pub(super) fn eval_patch_bank(
    x: &StateMatrix,
    w_gates: &[Vec<f64>],
    w_ups: &[Vec<f64>],
    gate_cap: f64,
    up_cap: f64,
) -> (Vec<f64>, Vec<f64>) {
    let mut max_gates = Vec::with_capacity(x.nrows());
    let mut sum_acts = Vec::with_capacity(x.nrows());
    for r in 0..x.nrows() {
        let row = x.row(r);
        let mut mg = f64::NEG_INFINITY;
        let mut act = 0.0_f64;
        for (wg, wu) in w_gates.iter().zip(w_ups.iter()) {
            let g = dot_f64(row, wg);
            let u = dot_f64(row, wu);
            mg = mg.max(g);
            act += softcapped_swiglu(g, u, gate_cap, up_cap);
        }
        max_gates.push(mg);
        sum_acts.push(act);
    }
    (max_gates, sum_acts)
}

pub(super) struct SubconeBankFit {
    pub(super) subcones: Vec<Vec<usize>>,
    pub(super) w_gates: Vec<Vec<f64>>,
    pub(super) w_ups: Vec<Vec<f64>>,
}

pub(super) fn fit_subcone_bank(
    xp: &StateMatrix,
    xn: &StateMatrix,
    xb: &StateMatrix,
    diode: &DiodeTargets,
    pair_midpoints: Option<&StateMatrix>,
) -> Result<SubconeBankFit, InklingCompilerError> {
    let subcones = split_spherical_subcones(xp, diode.max_subcones, diode.min_internal_cos, 2)?;
    let xn_parts: Vec<StateMatrix> = split_spherical_subcones(xn, 4, 0.88, 2)?
        .into_iter()
        .map(|idxs| slice_rows(xn, &idxs, "diode_xn_part"))
        .collect::<Result<Vec<_>, _>>()?;

    let mut w_gates = Vec::with_capacity(subcones.len());
    let mut w_ups = Vec::with_capacity(subcones.len());
    for (sc_idx, idxs) in subcones.iter().enumerate() {
        let xp_sub = slice_rows(xp, idxs, "diode_xp_sub")?;
        let mut sib_mats = Vec::new();
        for (j, other) in subcones.iter().enumerate() {
            if j != sc_idx {
                sib_mats.push(slice_rows(xp, other, "diode_sib_sub")?);
            }
        }
        let mut neg_refs: Vec<&StateMatrix> = vec![xb];
        neg_refs.extend(xn_parts.iter());
        neg_refs.extend(sib_mats.iter());
        let wg = solve_shrinkage_fisher_gate(
            &xp_sub,
            &neg_refs,
            diode.gate_pos,
            diode.gate_neg,
            None,
            4.2,
            3.0,
            2.0,
            pair_midpoints,
        )?;
        let mut xn_stack_refs: Vec<&StateMatrix> = vec![xn];
        xn_stack_refs.extend(sib_mats.iter());
        let xn_sub = StateMatrix::vstack("diode_xn_sub", &xn_stack_refs)?;
        let wu = solve_up_vector(&xp_sub, Some(&xn_sub), xb, diode.up_pos)?;
        w_gates.push(wg);
        w_ups.push(wu);
    }
    Ok(SubconeBankFit {
        subcones,
        w_gates,
        w_ups,
    })
}

/// Compile `1..=K` full-rank shrinkage-Fisher `SoftcappedSwiGLU` Zener-diode slots (`g_pos >= +5.8`,
/// `g_neg <= -8.5` where `|f_gate(g_neg)| < 1.3e-3`) with optional post-sigmoid `Top-8` router rows
/// and Leave-Repo-Out / Leave-Scenario-Group-Out CV Gate-1 diagnostics (`M-2`).
#[allow(clippy::too_many_arguments)]
pub fn compile_inkling_zener_diode_slot(
    obligation_id: &str,
    layer_idx: LayerIndex,
    target_bank: CartridgeBank,
    pass_filter: Option<VisitIndex>,
    diode: &DiodeTargets,
    x_pos: &StateMatrix,
    x_neg: &StateMatrix,
    x_bg: &StateMatrix,
    w_down: &[f64],
    x_pos_other_passes: Option<&StateMatrix>,
    pos_group_ids: Option<&[usize]>,
    neg_group_ids: Option<&[usize]>,
    bg_group_ids: Option<&[usize]>,
    pair_midpoints: Option<&StateMatrix>,
    base_router_weight: Option<&StateMatrix>,
    base_router_bias: Option<&[f64]>,
    post_conv_calibrated: bool,
) -> Result<CompiledInklingSlotBundle, InklingCompilerError> {
    diode.verify()?;
    let d = x_pos.hidden_dim();
    if x_neg.hidden_dim() != d || x_bg.hidden_dim() != d || w_down.len() != d {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_inkling_zener_diode_slot",
            expected: d,
            actual: x_neg.hidden_dim().min(x_bg.hidden_dim()).min(w_down.len()),
        });
    }
    if base_router_weight.is_some() != base_router_bias.is_some() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_inkling_zener_diode_slot",
            reason: "must provide both base_router_weight and base_router_bias or neither"
                .to_string(),
        });
    }

    let xn_eff = if let (Some(_), Some(x_other)) = (pass_filter, x_pos_other_passes) {
        StateMatrix::vstack("diode_xn_with_other_passes", &[x_neg, x_other])?
    } else {
        x_neg.clone()
    };

    let SubconeBankFit {
        subcones,
        w_gates,
        w_ups,
    } = fit_subcone_bank(x_pos, &xn_eff, x_bg, diode, pair_midpoints)?;
    let mut xp_subs = Vec::with_capacity(subcones.len());
    let mut router_results = Vec::new();
    let router_opts = StaticRouterOptions::default();

    for (sc_idx, idxs) in subcones.iter().enumerate() {
        let xp_sub = slice_rows(x_pos, idxs, "slot_xp_sub")?;
        let mut sib_mats = Vec::new();
        for (j, other) in subcones.iter().enumerate() {
            if j != sc_idx {
                sib_mats.push(slice_rows(x_pos, other, "slot_sib_sub")?);
            }
        }
        let mut xn_refs: Vec<&StateMatrix> = vec![&xn_eff];
        xn_refs.extend(sib_mats.iter());
        let xn_sub = StateMatrix::vstack("slot_xn_sub", &xn_refs)?;

        if let (Some(brw), Some(brb)) = (base_router_weight, base_router_bias) {
            let rr = compile_static_moe_router_row(
                &xp_sub,
                x_bg,
                brw,
                brb,
                Some(&xn_sub),
                &router_opts,
            )?;
            router_results.push(rr);
        }
        xp_subs.push(xp_sub);
    }

    // Joint `128 + R` Top-8 post-sigmoid router simulation across all `R = subcones.len()` sidecar slots
    // (matching runtime `sidecar_banks.py` joint `128 + R` Top-K competition and weight normalization):
    if let (Some(brw), Some(brb)) = (base_router_weight, base_router_bias) {
        let e_base = brw.nrows();
        let r_slots = router_results.len();
        let mut joint_w_data = Vec::with_capacity((e_base + r_slots) * d);
        joint_w_data.extend_from_slice(brw.as_slice());
        let mut joint_b = brb.to_vec();
        for rr in &router_results {
            joint_w_data.extend(rr.router_weight.iter().map(|&v| f64::from(v)));
            joint_b.push(rr.router_bias);
        }
        let joint_rw =
            StateMatrix::try_new("joint_128_plus_r_router_w", e_base + r_slots, d, joint_w_data)?;
        let joint_bg_sim = simulate_inkling_topk_router(
            x_bg,
            &joint_rw,
            &joint_b,
            router_opts.top_k,
            router_opts.routed_scaling_factor,
        )?;
        let rival_kth = |scores: &[f64], self_e: usize, k: usize| -> f64 {
            let mut rivals: Vec<f64> = scores
                .iter()
                .enumerate()
                .filter_map(|(idx, &s)| (idx != self_e).then_some(s))
                .collect();
            rivals.sort_by(|a, b| b.total_cmp(a));
            rivals[k.min(rivals.len()) - 1]
        };

        for (sc_idx, rr) in router_results.iter_mut().enumerate() {
            let target_e = e_base + sc_idx;
            let xp_sub = &xp_subs[sc_idx];
            let joint_pos_sim = simulate_inkling_topk_router(
                xp_sub,
                &joint_rw,
                &joint_b,
                router_opts.top_k,
                router_opts.routed_scaling_factor,
            )?;

            let mut pos_hits = 0usize;
            let mut pos_rw_sum = 0.0_f64;
            let mut pos_margins = Vec::with_capacity(xp_sub.nrows());
            let mut tau8_pos_max = f64::NEG_INFINITY;
            for r in 0..xp_sub.nrows() {
                let sel_row = joint_pos_sim.selection_scores.row(r);
                let tau_r = rival_kth(sel_row, target_e, router_opts.top_k);
                tau8_pos_max = tau8_pos_max.max(tau_r);
                pos_margins.push((sel_row[target_e] - tau_r) as f32);
                if let Some(pos_slot) = joint_pos_sim.topk_indices[r]
                    .iter()
                    .position(|&e| e == target_e)
                {
                    pos_hits += 1;
                    pos_rw_sum += joint_pos_sim.topk_weights[r][pos_slot];
                }
            }

            let mut bg_hits = 0usize;
            let mut bg_margins = Vec::with_capacity(x_bg.nrows());
            let mut tau8_bg_min = f64::INFINITY;
            let mut bound_ok = 0usize;
            for r in 0..x_bg.nrows() {
                let sel_row = joint_bg_sim.selection_scores.row(r);
                let tau_r = rival_kth(sel_row, target_e, router_opts.top_k);
                tau8_bg_min = tau8_bg_min.min(tau_r);
                bg_margins.push((sel_row[target_e] - tau_r) as f32);
                if joint_bg_sim.topk_indices[r].contains(&target_e) {
                    bg_hits += 1;
                }
                if sel_row[target_e] < rr.b_kth {
                    bound_ok += 1;
                }
            }

            rr.tau8_pos_max = tau8_pos_max;
            rr.tau8_bg_min = tau8_bg_min;
            rr.pos_margins = pos_margins;
            rr.bg_margins = bg_margins;
            rr.pos_top8_entry_count = pos_hits;
            rr.bg_top8_entry_count = bg_hits;
            rr.pos_top8_entry_rate = (pos_hits as f64) / (xp_sub.nrows() as f64);
            rr.bg_top8_entry_rate = (bg_hits as f64) / (x_bg.nrows() as f64);
            rr.universal_bound_satisfied_rate = (bound_ok as f64) / (x_bg.nrows() as f64);
            rr.mean_pos_route_weight = if pos_hits > 0 {
                pos_rw_sum / (pos_hits as f64)
            } else {
                1.0
            };
        }
    }

    let mut slots = Vec::with_capacity(subcones.len());
    for (sc_idx, ((xp_sub, wg), wu)) in xp_subs.iter().zip(&w_gates).zip(&w_ups).enumerate() {
        let sc_router = router_results.get(sc_idx);

        let mut act_sum = 0.0_f64;
        for r in 0..xp_sub.nrows() {
            let row = xp_sub.row(r);
            act_sum += softcapped_swiglu(
                dot_f64(row, wg),
                dot_f64(row, wu),
                diode.gate_softcap,
                diode.up_softcap,
            );
        }
        let raw_mean_act = act_sum / (xp_sub.nrows() as f64);
        if !raw_mean_act.is_finite() || raw_mean_act <= 1e-6 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_inkling_zener_diode_slot",
                reason: format!(
                    "subcone {sc_idx} of {obligation_id:?} produced non-positive mean Zener activation ({raw_mean_act}); co-directional monotonic activation required"
                ),
            });
        }
        let mean_act = raw_mean_act;
        let route_w = sc_router.map_or(1.0, |rr| rr.mean_pos_route_weight);
        let wd_scale = 1.0 / (mean_act * route_w);

        let slot_id = if subcones.len() == 1 {
            obligation_id.to_string()
        } else {
            format!("{obligation_id}__sc{sc_idx}")
        };
        slots.push(CompiledInklingSlot {
            slot_id,
            layer_idx,
            target_bank,
            pass_filter,
            w_gate: wg.iter().map(|&v| v as f32).collect(),
            w_up: wu.iter().map(|&v| v as f32).collect(),
            w_down: w_down.iter().map(|&v| (v * wd_scale) as f32).collect(),
            router_weight: sc_router.map(|rr| rr.router_weight.clone()),
            router_bias: sc_router.map(|rr| rr.router_bias as f32),
            post_conv_calibrated,
        });
    }

    let emitted_w_gates: Vec<Vec<f64>> = slots
        .iter()
        .map(|s| s.w_gate.iter().map(|&v| f64::from(v)).collect())
        .collect();
    let emitted_w_ups: Vec<Vec<f64>> = slots
        .iter()
        .map(|s| s.w_up.iter().map(|&v| f64::from(v)).collect())
        .collect();

    let (pos_gates, pos_acts) = eval_patch_bank(
        x_pos,
        &emitted_w_gates,
        &emitted_w_ups,
        diode.gate_softcap,
        diode.up_softcap,
    );
    let (neg_gates, neg_acts) = eval_patch_bank(
        &xn_eff,
        &emitted_w_gates,
        &emitted_w_ups,
        diode.gate_softcap,
        diode.up_softcap,
    );
    let (bg_gates, bg_acts) = eval_patch_bank(
        x_bg,
        &emitted_w_gates,
        &emitted_w_ups,
        diode.gate_softcap,
        diode.up_softcap,
    );

    let g_ids: Vec<usize> = match pos_group_ids {
        Some(explicit) => {
            if explicit.len() != x_pos.nrows() {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "compile_inkling_zener_diode_slot::pos_group_ids",
                    expected: x_pos.nrows(),
                    actual: explicit.len(),
                });
            }
            explicit.to_vec()
        }
        None => {
            let n_folds = x_pos.nrows().clamp(1, 5);
            (0..x_pos.nrows()).map(|i| i % n_folds).collect()
        }
    };
    let xn_eff_gids: Option<Vec<usize>> = match neg_group_ids {
        Some(ng) => {
            if ng.len() == xn_eff.nrows() {
                Some(ng.to_vec())
            } else if ng.len() == x_neg.nrows() {
                let mut v = ng.to_vec();
                if xn_eff.nrows() > x_neg.nrows() {
                    let extra = xn_eff.nrows() - x_neg.nrows();
                    if let Some(pg) =
                        pos_group_ids.filter(|pg| !pg.is_empty() && extra.is_multiple_of(pg.len()))
                    {
                        for _ in 0..(extra / pg.len()) {
                            v.extend_from_slice(pg);
                        }
                    } else {
                        return Err(InklingCompilerError::DimensionMismatch {
                            context: "compile_inkling_zener_diode_slot::neg_group_ids_with_other_passes",
                            expected: xn_eff.nrows(),
                            actual: ng.len(),
                        });
                    }
                }
                Some(v)
            } else {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "compile_inkling_zener_diode_slot::neg_group_ids",
                    expected: x_neg.nrows(),
                    actual: ng.len(),
                });
            }
        }
        None => None,
    };
    if let Some(bg_g) = bg_group_ids {
        if bg_g.len() != x_bg.nrows() {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "compile_inkling_zener_diode_slot::bg_group_ids",
                expected: x_bg.nrows(),
                actual: bg_g.len(),
            });
        }
    }

    let mut unique_groups = g_ids.clone();
    if let Some(ref ng_v) = xn_eff_gids {
        unique_groups.extend_from_slice(ng_v);
    }
    if let Some(bg_g) = bg_group_ids {
        unique_groups.extend_from_slice(bg_g);
    }
    unique_groups.sort_unstable();
    unique_groups.dedup();

    let (cv_min_pg, cv_max_bg) = if unique_groups.len() >= 2 {
        let k_folds = unique_groups.len();
        let mut min_pg = f64::INFINITY;
        let mut max_ba = 0.0_f64;
        let mut any_pos_eval = false;
        let mut any_bg_eval = false;
        for (f_idx, &gid) in unique_groups.iter().enumerate() {
            let tr_idx: Vec<usize> = (0..x_pos.nrows()).filter(|&i| g_ids[i] != gid).collect();
            let va_idx: Vec<usize> = (0..x_pos.nrows()).filter(|&i| g_ids[i] == gid).collect();
            let n_tr_idx: Vec<usize> = match xn_eff_gids.as_deref() {
                Some(ng_v) => (0..xn_eff.nrows()).filter(|&i| ng_v[i] != gid).collect(),
                None if xn_eff.nrows() >= k_folds => {
                    (0..xn_eff.nrows()).filter(|&i| i % k_folds != f_idx).collect()
                }
                None => (0..xn_eff.nrows()).collect(),
            };
            let (b_tr_idx, b_va_idx): (Vec<usize>, Vec<usize>) = match bg_group_ids {
                Some(bg_g) => (
                    (0..x_bg.nrows()).filter(|&i| bg_g[i] != gid).collect(),
                    (0..x_bg.nrows()).filter(|&i| bg_g[i] == gid).collect(),
                ),
                None if x_bg.nrows() >= k_folds => (
                    (0..x_bg.nrows()).filter(|&i| i % k_folds != f_idx).collect(),
                    (0..x_bg.nrows()).filter(|&i| i % k_folds == f_idx).collect(),
                ),
                None => ((0..x_bg.nrows()).collect(), (0..x_bg.nrows()).collect()),
            };
            if tr_idx.is_empty()
                || n_tr_idx.is_empty()
                || b_tr_idx.is_empty()
                || (va_idx.is_empty() && b_va_idx.is_empty())
            {
                continue;
            }
            let xp_tr = slice_rows(x_pos, &tr_idx, "cv_xp_tr")?;
            let xn_tr = slice_rows(&xn_eff, &n_tr_idx, "cv_xn_tr")?;
            let bg_tr = slice_rows(x_bg, &b_tr_idx, "cv_bg_tr")?;
            let cv_fit = fit_subcone_bank(&xp_tr, &xn_tr, &bg_tr, diode, None)?;
            if !va_idx.is_empty() {
                let xp_va = slice_rows(x_pos, &va_idx, "cv_xp_va")?;
                let (pg_va, _) = eval_patch_bank(
                    &xp_va,
                    &cv_fit.w_gates,
                    &cv_fit.w_ups,
                    diode.gate_softcap,
                    diode.up_softcap,
                );
                for &g in &pg_va {
                    min_pg = min_pg.min(g);
                }
                any_pos_eval = true;
            }
            if !b_va_idx.is_empty() {
                let bg_va = slice_rows(x_bg, &b_va_idx, "cv_bg_va")?;
                let (_, ba_va) = eval_patch_bank(
                    &bg_va,
                    &cv_fit.w_gates,
                    &cv_fit.w_ups,
                    diode.gate_softcap,
                    diode.up_softcap,
                );
                for &a in &ba_va {
                    max_ba = max_ba.max(a.abs());
                }
                any_bg_eval = true;
            }
        }
        let eff_min_pg = if any_pos_eval {
            min_pg
        } else {
            pos_gates.iter().copied().fold(f64::INFINITY, f64::min)
        };
        let eff_max_ba = if any_bg_eval {
            max_ba
        } else {
            bg_acts.iter().map(|a| a.abs()).fold(0.0_f64, f64::max)
        };
        (eff_min_pg, eff_max_ba)
    } else {
        (
            pos_gates.iter().copied().fold(f64::INFINITY, f64::min),
            bg_acts.iter().map(|a| a.abs()).fold(0.0_f64, f64::max),
        )
    };

    let min_pos_gate = pos_gates.iter().copied().fold(f64::INFINITY, f64::min);
    let mean_pos_gate = pos_gates.iter().sum::<f64>() / (pos_gates.len() as f64);
    let mean_pos_act = pos_acts.iter().sum::<f64>() / (pos_acts.len() as f64);
    let max_bg_abs_act = bg_acts.iter().map(|a| a.abs()).fold(0.0_f64, f64::max);
    let mut max_neg_gate = f64::NEG_INFINITY;
    let mut max_neg_abs_gate_fn = 0.0_f64;
    for &g in neg_gates.iter().chain(bg_gates.iter()) {
        max_neg_gate = max_neg_gate.max(g);
        max_neg_abs_gate_fn =
            max_neg_abs_gate_fn.max(softcapped_gate_fn(g, diode.gate_softcap).abs());
    }
    let router_passed = router_results
        .iter()
        .all(|rr| rr.bg_top8_entry_count == 0 && rr.pos_top8_entry_count > 0);
    let deployed_slot_passed = min_pos_gate >= diode.min_pos_gate_cv
        && max_bg_abs_act < diode.max_bg_abs_act
        && max_neg_gate <= diode.gate_neg + 0.5
        && router_passed;
    let gate1_passed = deployed_slot_passed
        && cv_min_pg >= diode.min_pos_gate_cv
        && max_bg_abs_act.max(cv_max_bg) < diode.max_bg_abs_act;

    Ok(CompiledInklingSlotBundle {
        slots,
        diagnostics: Gate1SlotDiagnostics {
            obligation_id: obligation_id.to_string(),
            subcone_count: subcones.len(),
            min_pos_gate,
            mean_pos_gate,
            max_neg_gate,
            max_neg_abs_gate_fn,
            mean_pos_act,
            max_bg_abs_act,
            cv_min_pos_gate: cv_min_pg,
            cv_max_bg_abs_act: cv_max_bg,
            deployed_slot_passed,
            gate1_passed,
        },
        pos_gates,
        neg_gates,
        bg_gates,
        pos_acts,
        neg_acts,
        bg_acts,
        router_results,
    })
}
