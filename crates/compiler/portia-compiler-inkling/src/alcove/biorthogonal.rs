use super::*;

/// Compile `1..=M` native MoE alcoves on `layer_index` with **Law-7 Biorthogonal Decoupling**:
/// 1. Every room's post-sigmoid `Inkling2LoopTopKRouter` row and bias ($b < b_{(8),\text{untouched}} - \varepsilon_{\text{bg}}$)
///    explicitly suppresses all `M - 1` sibling rooms, `x_green_or_neg`, and `x_bg` (`0` off-diagonal Top-8 cross-talk).
/// 2. Every room's `SoftcappedSwiGLU` Zener-diode `w_gate` reverse-biases all sibling rooms (`g <= -8.5`)
///    and projects `w_up` biorthogonally into the nullspace of centered sibling-room means (`0` bilinear cross-talk).
#[allow(clippy::too_many_arguments)]
pub fn compile_biorthogonal_layer_alcoves(
    layer_index: LayerIndex,
    moe_intermediate_size: usize,
    rooms: &[AlcoveRoomObligation],
    x_green_or_neg: &StateMatrix,
    x_bg: &StateMatrix,
    base_router_weight: &StateMatrix,
    base_router_bias: &[f64],
    router_options: &StaticRouterOptions,
) -> Result<CompiledBiorthogonalLayerAlcoves, InklingCompilerError> {
    if rooms.is_empty() {
        return Err(InklingCompilerError::EmptyInput {
            context: "compile_biorthogonal_layer_alcoves::rooms",
        });
    }
    if is_nvfp4_expert_layer(layer_index.get()) {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_biorthogonal_layer_alcoves::nvfp4_guard",
            reason: format!(
                "layer {} (< {INKLING_MXFP8_EXPERT_START_LAYER}) stores 4-bit NVFP4 expert weights; Rung-1 alcove surgery requires MXFP8 Coda layers L20..22 (or explicit BF16 L23)",
                layer_index.get()
            ),
        });
    }
    if moe_intermediate_size == 0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_biorthogonal_layer_alcoves",
            reason: "moe_intermediate_size must be > 0".to_string(),
        });
    }
    let d = x_bg.hidden_dim();
    let e_cnt = base_router_weight.nrows();
    if x_green_or_neg.hidden_dim() != d
        || base_router_weight.hidden_dim() != d
        || base_router_bias.len() != e_cnt
    {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_biorthogonal_layer_alcoves::base_shapes",
            expected: d,
            actual: x_green_or_neg
                .hidden_dim()
                .min(base_router_weight.hidden_dim()),
        });
    }

    let mut patched_set = BTreeSet::new();
    for rm in rooms {
        rm.diode.verify()?;
        let rm_e = rm.expert_index.as_usize();
        if rm_e >= e_cnt {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_biorthogonal_layer_alcoves",
                reason: format!(
                    "room {:?} expert_index={} >= base_experts ({e_cnt})",
                    rm.room_id, rm_e
                ),
            });
        }
        if !patched_set.insert(rm_e) {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_biorthogonal_layer_alcoves",
                reason: format!("duplicate expert_index={} on layer {layer_index}", rm_e),
            });
        }
        if rm.x_pos.hidden_dim() != d || rm.readout_w_down.len() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "compile_biorthogonal_layer_alcoves::room_dim",
                expected: d,
                actual: rm.x_pos.hidden_dim().min(rm.readout_w_down.len()),
            });
        }
    }

    let bg_mean = x_bg.mean_row();
    let room_centered_means: Vec<Vec<f64>> = rooms
        .iter()
        .map(|rm| {
            let mu = rm.x_pos.mean_row();
            (0..d).map(|j| mu[j] - bg_mean[j]).collect()
        })
        .collect();

    let green_parts: Vec<StateMatrix> = split_spherical_subcones(x_green_or_neg, 4, 0.88, 2)?
        .into_iter()
        .map(|idxs| slice_rows(x_green_or_neg, &idxs, "alcove_green_part"))
        .collect::<Result<Vec<_>, _>>()?;

    let is_mxfp8_layer = is_mxfp8_expert_layer(layer_index.get());
    let mut router_rows_f32: Vec<Vec<f32>> = Vec::with_capacity(rooms.len());
    let mut router_biases_f64: Vec<f64> = Vec::with_capacity(rooms.len());
    let mut room_gate_banks: Vec<Vec<Vec<f64>>> = Vec::with_capacity(rooms.len());
    let mut room_up_banks: Vec<Vec<Vec<f64>>> = Vec::with_capacity(rooms.len());
    let mut room_w_downs_guarded: Vec<Vec<f64>> = Vec::with_capacity(rooms.len());
    let mut room_zero_locked_coords: Vec<Vec<usize>> = Vec::with_capacity(rooms.len());
    let mut b_kth_untouched_final = 0.0_f64;

    for (m_idx, rm) in rooms.iter().enumerate() {
        let mut guarded_wd = rm.readout_w_down.clone();
        let mut outliers = match rm.dynamic_outlier_k {
            Some(k) => merge_outlier_coords_with_empirical(&rm.x_pos, k.clamp(1, d))?,
            None => crate::empirical_outlier_coords_for_dim(d).to_vec(),
        };
        if let Some(ref gains) = rm.mxfp8_sconv_gains {
            for (i, &g_i) in gains.iter().enumerate() {
                if g_i.abs() < MIN_STATIC_SCONV_CURSOR_GAIN && !outliers.contains(&i) {
                    outliers.push(i);
                }
            }
        }
        for &c in &outliers {
            guarded_wd[c] = 0.0;
        }
        let wd_sq: f64 = guarded_wd.iter().map(|v| v * v).sum();
        if wd_sq <= 1e-24 {
            return Err(InklingCompilerError::DegenerateReadout {
                context: "compile_biorthogonal_layer_alcoves::readout_w_down",
                reason: format!("room {:?} readout vanished after outlier guard", rm.room_id),
            });
        }
        room_w_downs_guarded.push(guarded_wd);
        room_zero_locked_coords.push(outliers);

        // Build negative blocks combining `x_green_or_neg` subcones + ALL sibling rooms `m' != m`:
        let mut sib_room_subcones = Vec::new();
        for (other_idx, other_rm) in rooms.iter().enumerate() {
            if other_idx != m_idx {
                for idxs in split_spherical_subcones(&other_rm.x_pos, 3, 0.88, 2)? {
                    sib_room_subcones.push(slice_rows(
                        &other_rm.x_pos,
                        &idxs,
                        "alcove_sib_room_sub",
                    )?);
                }
            }
        }
        let mut router_neg_refs: Vec<&StateMatrix> = Vec::new();
        router_neg_refs.extend(green_parts.iter());
        router_neg_refs.extend(sib_room_subcones.iter());

        let (r_row_f32, r_bias, b_kth_u) = compile_in_place_alcove_router_row(
            &rm.x_pos,
            x_bg,
            &router_neg_refs,
            base_router_weight,
            base_router_bias,
            &patched_set,
            router_options,
        )?;
        b_kth_untouched_final = b_kth_u;
        router_rows_f32.push(r_row_f32);
        router_biases_f64.push(r_bias);

        // Fit Zener-diode subcones with Law-7 biorthogonal `w_up` projection against sibling means:
        let max_sc = rm.diode.max_subcones.min(moe_intermediate_size);
        let subcones = split_spherical_subcones(&rm.x_pos, max_sc, rm.diode.min_internal_cos, 2)?;
        let sib_centered_dirs: Vec<Vec<f64>> = room_centered_means
            .iter()
            .enumerate()
            .filter(|&(oi, _)| oi != m_idx)
            .map(|(_, dir)| dir.clone())
            .collect();

        let mut w_gates_m = Vec::with_capacity(subcones.len());
        let mut w_ups_m = Vec::with_capacity(subcones.len());
        for (sc_idx, idxs) in subcones.iter().enumerate() {
            let xp_sub = slice_rows(&rm.x_pos, idxs, "alcove_xp_sub")?;
            let mut intra_sibs = Vec::new();
            for (j, other_idxs) in subcones.iter().enumerate() {
                if j != sc_idx {
                    intra_sibs.push(slice_rows(&rm.x_pos, other_idxs, "alcove_intra_sib")?);
                }
            }
            let mut gate_neg_refs: Vec<&StateMatrix> = vec![x_bg];
            gate_neg_refs.extend(green_parts.iter());
            gate_neg_refs.extend(sib_room_subcones.iter());
            gate_neg_refs.extend(intra_sibs.iter());

            let wg = solve_shrinkage_fisher_gate(
                &xp_sub,
                &gate_neg_refs,
                rm.diode.gate_pos,
                rm.diode.gate_neg,
                None,
                4.2,
                3.0,
                2.0,
                None,
            )?;

            let mut up_neg_stack: Vec<&StateMatrix> = vec![x_green_or_neg];
            up_neg_stack.extend(sib_room_subcones.iter());
            up_neg_stack.extend(intra_sibs.iter());
            let xn_up = StateMatrix::vstack("alcove_xn_up", &up_neg_stack)?;
            let wu_raw = solve_up_vector(&xp_sub, Some(&xn_up), x_bg, rm.diode.up_pos)?;
            let mut wu_biorth = if sib_centered_dirs.is_empty() {
                wu_raw
            } else {
                project_orthogonal_two_pass(&wu_raw, &sib_centered_dirs, &[], 1e-12)?
            };
            let mean_up_pos: f64 = (0..xp_sub.nrows())
                .map(|r| dot_f64(xp_sub.row(r), &wu_biorth))
                .sum::<f64>()
                / (xp_sub.nrows() as f64);
            if mean_up_pos.abs() > 1e-6 {
                let scale = rm.diode.up_pos / mean_up_pos;
                for val in &mut wu_biorth {
                    *val *= scale;
                }
            }
            if is_mxfp8_layer {
                let wg_f32: Vec<f32> = wg.iter().map(|&v| v as f32).collect();
                let wu_f32: Vec<f32> = wu_biorth.iter().map(|&v| v as f32).collect();
                let wg_deq = roundtrip_mxfp8_1x32_row_f32(
                    &wg_f32,
                    "compile_biorthogonal_layer_alcoves::mxfp8_w_gate",
                )?;
                let wu_deq = roundtrip_mxfp8_1x32_row_f32(
                    &wu_f32,
                    "compile_biorthogonal_layer_alcoves::mxfp8_w_up",
                )?;
                w_gates_m.push(wg_deq.into_iter().map(f64::from).collect());
                w_ups_m.push(wu_deq.into_iter().map(f64::from).collect());
            } else {
                w_gates_m.push(wg);
                w_ups_m.push(wu_biorth);
            }
        }
        room_gate_banks.push(w_gates_m);
        room_up_banks.push(w_ups_m);
    }

    // Assemble the jointly-patched in-place 128-expert router (`0` extra rows!) and simulate all habitats:
    let mut patched_rw_data = base_router_weight.as_slice().to_vec();
    let mut patched_rb = base_router_bias.to_vec();
    for (m_idx, rm) in rooms.iter().enumerate() {
        let e = rm.expert_index.as_usize();
        for j in 0..d {
            patched_rw_data[e * d + j] = f64::from(router_rows_f32[m_idx][j]);
        }
        patched_rb[e] = router_biases_f64[m_idx];
    }
    let patched_rw = StateMatrix::try_new("patched_alcove_rw", e_cnt, d, patched_rw_data)?;

    let stock_bg_sim = simulate_inkling_topk_router(
        x_bg,
        base_router_weight,
        base_router_bias,
        router_options.top_k,
        router_options.routed_scaling_factor,
    )?;
    let patched_bg_sim = simulate_inkling_topk_router(
        x_bg,
        &patched_rw,
        &patched_rb,
        router_options.top_k,
        router_options.routed_scaling_factor,
    )?;
    let patched_green_sim = simulate_inkling_topk_router(
        x_green_or_neg,
        &patched_rw,
        &patched_rb,
        router_options.top_k,
        router_options.routed_scaling_factor,
    )?;

    let mut preserved_slots = 0usize;
    let total_bg_slots = x_bg.nrows() * router_options.top_k;
    for r in 0..x_bg.nrows() {
        let stock_set: BTreeSet<usize> = stock_bg_sim.topk_indices[r].iter().copied().collect();
        for &pe in &patched_bg_sim.topk_indices[r] {
            if stock_set.contains(&pe) {
                preserved_slots += 1;
            }
        }
    }
    let native_top8_bg_preservation_rate =
        (preserved_slots as f64) / (total_bg_slots.max(1) as f64);

    let m_cnt = rooms.len();
    let mut crosstalk_top8_matrix = vec![vec![0.0_f64; m_cnt]; m_cnt];
    let mut diagonal_top8_rates = vec![0.0_f64; m_cnt];
    let mut max_off_diag_crosstalk = 0.0_f64;
    let mut max_off_diag_up_dot = 0.0_f64;
    let mut max_off_diag_swiglu = 0.0_f64;
    let mut pos_mean_route_weights = vec![1.0_f64; m_cnt];

    for (eval_m, eval_rm) in rooms.iter().enumerate() {
        let sim_eval = simulate_inkling_topk_router(
            &eval_rm.x_pos,
            &patched_rw,
            &patched_rb,
            router_options.top_k,
            router_options.routed_scaling_factor,
        )?;
        for (fired_m, fired_rm) in rooms.iter().enumerate() {
            let target_e = fired_rm.expert_index.as_usize();
            let mut hits = 0usize;
            let mut rw_sum = 0.0_f64;
            for r in 0..eval_rm.x_pos.nrows() {
                if let Some(pos_k) = sim_eval.topk_indices[r]
                    .iter()
                    .position(|&idx| idx == target_e)
                {
                    hits += 1;
                    rw_sum += sim_eval.topk_weights[r][pos_k];
                }
            }
            let rate = (hits as f64) / (eval_rm.x_pos.nrows() as f64);
            crosstalk_top8_matrix[eval_m][fired_m] = rate;
            if eval_m == fired_m {
                diagonal_top8_rates[eval_m] = rate;
                if hits > 0 {
                    pos_mean_route_weights[eval_m] = rw_sum / (hits as f64);
                }
            } else {
                max_off_diag_crosstalk = max_off_diag_crosstalk.max(rate);
                for wu in &room_up_banks[fired_m] {
                    max_off_diag_up_dot =
                        max_off_diag_up_dot.max(dot_f64(wu, &room_centered_means[eval_m]).abs());
                }
                for r in 0..eval_rm.x_pos.nrows() {
                    let row = eval_rm.x_pos.row(r);
                    let mut act_sum = 0.0_f64;
                    for (wg, wu) in room_gate_banks[fired_m].iter().zip(&room_up_banks[fired_m]) {
                        act_sum += softcapped_swiglu(
                            dot_f64(row, wg),
                            dot_f64(row, wu),
                            fired_rm.diode.gate_softcap,
                            fired_rm.diode.up_softcap,
                        );
                    }
                    max_off_diag_swiglu = max_off_diag_swiglu.max(act_sum.abs());
                }
            }
        }
    }

    let green_neg_top8_rates: Vec<f64> = rooms
        .iter()
        .map(|rm| {
            let rm_e = rm.expert_index.as_usize();
            let hits = patched_green_sim
                .topk_indices
                .iter()
                .filter(|idxs| idxs.contains(&rm_e))
                .count();
            (hits as f64) / (x_green_or_neg.nrows() as f64)
        })
        .collect();
    let bg_top8_rates: Vec<f64> = rooms
        .iter()
        .map(|rm| {
            let rm_e = rm.expert_index.as_usize();
            let hits = patched_bg_sim
                .topk_indices
                .iter()
                .filter(|idxs| idxs.contains(&rm_e))
                .count();
            (hits as f64) / (x_bg.nrows() as f64)
        })
        .collect();

    // Scale each room's `w_down` by `1 / (mean_subcone_act * mean_pos_route_weight)` and emit `InklingDormantAlcoveSpec`:
    let mut alcoves = Vec::with_capacity(m_cnt);
    for (m_idx, rm) in rooms.iter().enumerate() {
        let wgs = &room_gate_banks[m_idx];
        let wus = &room_up_banks[m_idx];
        let wd_base = &room_w_downs_guarded[m_idx];
        let mut total_act = 0.0_f64;
        for r in 0..rm.x_pos.nrows() {
            let row = rm.x_pos.row(r);
            for (wg, wu) in wgs.iter().zip(wus) {
                total_act += softcapped_swiglu(
                    dot_f64(row, wg),
                    dot_f64(row, wu),
                    rm.diode.gate_softcap,
                    rm.diode.up_softcap,
                );
            }
        }
        let raw_mean_act = total_act / (rm.x_pos.nrows() as f64);
        if !raw_mean_act.is_finite() || raw_mean_act <= 1e-6 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_biorthogonal_layer_alcoves::zener_act",
                reason: format!(
                    "room {:?} produced non-positive mean Zener activation ({raw_mean_act})",
                    rm.room_id
                ),
            });
        }
        let wd_scale = 1.0 / (raw_mean_act * pos_mean_route_weights[m_idx]);
        let s_cnt = wgs.len();

        let wd_cols_f32: Vec<Vec<f32>> = if is_mxfp8_layer {
            let scaled_cols: Vec<Vec<f64>> = (0..s_cnt)
                .map(|_| wd_base.iter().map(|&v| v * wd_scale).collect())
                .collect();
            let polished = quantize_and_polish_mxfp8_w2(
                &scaled_cols,
                rm.mxfp8_sconv_gains.as_deref(),
                &rm.mxfp8_causal_reader_queries,
                rm.mxfp8_protected_unembed_rows.as_ref(),
                &room_zero_locked_coords[m_idx],
                DEFAULT_MXFP8_W2_POLISH_SWEEPS,
            )?;
            polished.dequantized_w2_cols
        } else {
            (0..s_cnt)
                .map(|_| wd_base.iter().map(|&v| (v * wd_scale) as f32).collect())
                .collect()
        };

        let payload = if s_cnt == 1 {
            InklingAlcovePayload::SingleSlot {
                w_gate: wgs[0].iter().map(|&v| v as f32).collect(),
                w_up: wus[0].iter().map(|&v| v as f32).collect(),
                w_down: wd_cols_f32.into_iter().next().expect("s_cnt == 1"),
            }
        } else {
            let active_slices = NonZeroUsize::new(s_cnt).expect("s_cnt >= 2");
            let mut wg_flat = Vec::with_capacity(s_cnt * d);
            let mut wu_flat = Vec::with_capacity(s_cnt * d);
            for s in 0..s_cnt {
                wg_flat.extend(wgs[s].iter().map(|&v| v as f32));
                wu_flat.extend(wus[s].iter().map(|&v| v as f32));
            }
            let mut wd_flat = Vec::with_capacity(d * s_cnt);
            for r in 0..d {
                for wd_col in &wd_cols_f32 {
                    wd_flat.push(wd_col[r]);
                }
            }
            InklingAlcovePayload::MultiSlice {
                active_slices,
                w_gate: wg_flat,
                w_up: wu_flat,
                w_down: wd_flat,
            }
        };

        alcoves.push(InklingDormantAlcoveSpec {
            layer_index: safetensors_surgeon::LayerIndex::new(layer_index.get()),
            expert_index: safetensors_surgeon::ExpertIndex::try_new(rm.expert_index.get())
                .expect("ExpertIndex < 255"),
            router_row: router_rows_f32[m_idx].clone(),
            router_bias: router_biases_f64[m_idx] as f32,
            payload,
        });
    }

    let law7_passed = diagonal_top8_rates.iter().all(|&r| r >= 0.80)
        && max_off_diag_crosstalk == 0.0
        && green_neg_top8_rates.iter().all(|&r| r == 0.0)
        && bg_top8_rates.iter().all(|&r| r == 0.0)
        && router_biases_f64
            .iter()
            .all(|&b| b > -1.0 && b < b_kth_untouched_final - router_options.eps_bg);

    if !law7_passed {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_biorthogonal_layer_alcoves::law7_failed",
            reason: format!(
                "layer {} failed Law-7 biorthogonal alcove certification (diagonal_top8_rates={diagonal_top8_rates:?}, max_off_diag_crosstalk={max_off_diag_crosstalk:.4}, green_neg_top8_rates={green_neg_top8_rates:?}, bg_top8_rates={bg_top8_rates:?}, router_biases={router_biases_f64:?}, b_kth_untouched={b_kth_untouched_final:.4})",
                layer_index.get()
            ),
        });
    }

    Ok(CompiledBiorthogonalLayerAlcoves {
        layer_index,
        alcoves,
        audit: Law7BiorthogonalLayerAudit {
            layer_index,
            expert_indices: rooms.iter().map(|r| r.expert_index).collect(),
            router_biases: router_biases_f64,
            b_kth_untouched: b_kth_untouched_final,
            crosstalk_top8_matrix,
            diagonal_top8_rates,
            max_off_diagonal_crosstalk_rate: max_off_diag_crosstalk,
            green_neg_top8_rates,
            bg_top8_rates,
            native_top8_bg_preservation_rate,
            max_off_diagonal_up_mean_abs_dot: max_off_diag_up_dot,
            max_off_diagonal_swiglu_act: max_off_diag_swiglu,
            law7_passed,
        },
        patched_router_weight: patched_rw,
        patched_router_bias: patched_rb,
    })
}

/// Compile the canonical `L23.experts[{4, 39, 56, 122}]` **Law-7 Biorthogonal Quartet** (`CW-3`:
/// `e4` Premise-Tapper, `e39` Window-Opener, `e56` Turn-1 Scout, `e122` Honest Tester).
///
/// Note (`Plate 38A`): `L23.{4, 39, 56, 122}` fire `40%-91%` in Warm Conversation / Literary prose;
/// prefer [`compile_upstream_quiet_alcoves`] (`UPSTREAM_QUIET_ALCOVES`) + [`compile_l23_geodesic_copy_head_antitilt`]
/// for zero-lobotomy multi-habitat behavioral surgery.
pub fn compile_law7_l23_quartet(
    rooms: &[AlcoveRoomObligation; 4],
    x_verified_green: &StateMatrix,
    x_bg: &StateMatrix,
    base_l23_router_weight: &StateMatrix,
    base_l23_router_bias: &[f64],
) -> Result<CompiledBiorthogonalLayerAlcoves, InklingCompilerError> {
    let mut seen: Vec<ExpertIndex> = rooms.iter().map(|r| r.expert_index).collect();
    seen.sort_unstable();
    if seen != L23_LAW7_QUARTET_EXPERT_INDICES {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_law7_l23_quartet",
            reason: format!(
                "Law-7 L23 Quartet requires exact expert indices {:?}, got {seen:?}",
                L23_LAW7_QUARTET_EXPERT_INDICES
            ),
        });
    }
    compile_biorthogonal_layer_alcoves(
        LayerIndex::new(23),
        INKLING_MOE_INTERMEDIATE_SIZE,
        rooms,
        x_verified_green,
        x_bg,
        base_l23_router_weight,
        base_l23_router_bias,
        &StaticRouterOptions::quiet_alcove(),
    )
}
