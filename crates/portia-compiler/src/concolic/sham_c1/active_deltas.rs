use super::*;

/// Maximum permitted `|cos(ΔW_sham, ΔW_active)|` on active-delta `sham_c1` controls.
pub const MAX_SHAM_ACTIVE_COSINE_TOL: f64 = 1e-6;

pub(super) struct NativeActiveDeltaSpecRef<'a> {
    pub(super) layer_idx: usize,
    pub(super) slot_indices: &'a [usize],
    pub(super) base_gate_rows: &'a [Vec<f64>],
    pub(super) base_up_rows: &'a [Vec<f64>],
    pub(super) base_down_cols: &'a [Vec<f64>],
    pub(super) active_gate_deltas: &'a [Vec<f64>],
    pub(super) active_up_deltas: &'a [Vec<f64>],
    pub(super) active_down_deltas: &'a [Vec<f64>],
    pub(super) hidden_dim: usize,
}

fn validate_vec_table(
    context: &'static str,
    label: &str,
    rows: &[Vec<f64>],
    expected_rows: usize,
    expected_cols: usize,
) -> Result<(), V2CompilerError> {
    if rows.len() != expected_rows {
        return Err(V2CompilerError::InvalidConfig {
            context,
            reason: format!("{label} length ({}) != expected ({expected_rows})", rows.len()),
        });
    }
    for row in rows {
        if row.len() != expected_cols {
            return Err(V2CompilerError::DimensionMismatch {
                context,
                expected: expected_cols,
                actual: row.len(),
            });
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Err(V2CompilerError::NonFiniteValue { context });
        }
    }
    Ok(())
}

/// Deployed `bf16` verification summary for a native-slot `sham_c1` replacement block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeployedBf16NativeShamAudit {
    pub layer_index: usize,
    pub slot_indices: Vec<usize>,
    pub active_deployed_bf16_frobenius: f64,
    pub sham_deployed_bf16_frobenius: f64,
    pub deployed_frobenius_ratio: f64,
    pub max_deployed_bf16_cosine_with_active: f64,
    pub deployed_protected_leak_l2: f64,
    pub nonzero_active_vectors_checked: usize,
}

fn quantized_bf16_delta_from_base_and_delta(
    context: &'static str,
    base_v: &[f64],
    delta_v: &[f64],
) -> Result<Vec<f64>, V2CompilerError> {
    let mut out = Vec::with_capacity(base_v.len());
    for (&w0, &dw) in base_v.iter().zip(delta_v.iter()) {
        let sum = w0 + dw;
        if !w0.is_finite() || !dw.is_finite() || !sum.is_finite() {
            return Err(V2CompilerError::NonFiniteValue { context });
        }
        let b_q = bf16::from_f32(w0 as f32);
        let w_q = bf16::from_f32(sum as f32);
        if !b_q.is_finite() || !w_q.is_finite() {
            return Err(V2CompilerError::NonFiniteValue { context });
        }
        let dq = w_q.to_f64() - b_q.to_f64();
        if !dq.is_finite() {
            return Err(V2CompilerError::NonFiniteValue { context });
        }
        out.push(dq);
    }
    Ok(out)
}

fn quantized_bf16_delta_from_base_and_f32(
    context: &'static str,
    base_v: &[f64],
    rep_f32: &[f32],
) -> Result<Vec<f64>, V2CompilerError> {
    let mut out = Vec::with_capacity(base_v.len());
    for (&w0, &wf) in base_v.iter().zip(rep_f32.iter()) {
        if !w0.is_finite() || !wf.is_finite() {
            return Err(V2CompilerError::NonFiniteValue { context });
        }
        let b_q = bf16::from_f32(w0 as f32);
        let w_q = bf16::from_f32(wf);
        if !b_q.is_finite() || !w_q.is_finite() {
            return Err(V2CompilerError::NonFiniteValue { context });
        }
        let dq = w_q.to_f64() - b_q.to_f64();
        if !dq.is_finite() {
            return Err(V2CompilerError::NonFiniteValue { context });
        }
        out.push(dq);
    }
    Ok(out)
}

pub(super) fn sample_bf16_surviving_native_sham_delta(
    context: &'static str,
    rng: &mut SplitMix64,
    base_v: &[f64],
    act_delta_v: &[f64],
    q_protected: Option<&OrthonormalSubspace>,
) -> Result<Vec<f64>, V2CompilerError> {
    let d = base_v.len();
    let act_norm = l2_norm(act_delta_v);
    let act_bf16_delta = quantized_bf16_delta_from_base_and_delta(context, base_v, act_delta_v)?;
    let act_bf16_norm = l2_norm(&act_bf16_delta);

    if act_bf16_norm <= 0.0 {
        let dw = sample_sham_vec(context, rng, d, act_norm, Some(act_delta_v), q_protected)?;
        let _ = quantized_bf16_delta_from_base_and_delta(context, base_v, &dw)?;
        return Ok(dw);
    }

    let candidate_ok = |cand_dw: &[f64]| -> Result<bool, V2CompilerError> {
        let Ok(sham_bf16_delta) =
            quantized_bf16_delta_from_base_and_delta(context, base_v, cand_dw)
        else {
            return Ok(false);
        };
        let sham_bf16_norm = l2_norm(&sham_bf16_delta);
        if !sham_bf16_norm.is_finite() || sham_bf16_norm <= 0.0 {
            return Ok(false);
        }
        let ratio = sham_bf16_norm / act_bf16_norm;
        if !(0.50..=2.00).contains(&ratio) {
            return Ok(false);
        }
        let cos_bf16 =
            (dot_f64(&sham_bf16_delta, &act_bf16_delta) / (sham_bf16_norm * act_bf16_norm)).abs();
        if !cos_bf16.is_finite() || cos_bf16 > 0.25 {
            return Ok(false);
        }
        if let Some(q) = q_protected {
            let lk = q.leakage_norm(&sham_bf16_delta);
            if !lk.is_finite() || lk > 0.05 * sham_bf16_norm + 1e-4 {
                return Ok(false);
            }
        }
        Ok(true)
    };

    // Phase 1: exact equal-norm (`||dw||_2 == act_norm`) orthogonal draws.
    for _attempt in 0..32 {
        let cand_dw = sample_sham_vec(context, rng, d, act_norm, Some(act_delta_v), q_protected)?;
        if candidate_ok(&cand_dw)? {
            return Ok(cand_dw);
        }
    }

    // Phase 2: bounded orthogonal scaling (`<= 2.0x`) inside `ker(Q_prot) ∩ act_delta^⊥`
    // when a sub-ULP delta was rounded down against a larger base coordinate.
    for _dir_attempt in 0..8 {
        let unit_orth = sample_sham_vec(context, rng, d, 1.0, Some(act_delta_v), q_protected)?;
        for &scale in &[1.125, 1.25, 1.5, 1.75, 2.0] {
            for &sign in &[1.0_f64, -1.0_f64] {
                let cand_dw: Vec<f64> = unit_orth
                    .iter()
                    .map(|&u| u * sign * act_norm * scale)
                    .collect();
                if candidate_ok(&cand_dw)? {
                    return Ok(cand_dw);
                }
            }
        }
    }

    Err(V2CompilerError::DegenerateProjectedTarget {
        rule: format!(
            "{context}: quantized bf16 sham delta absorbed to zero or non-finite against base weights while quantized active bf16 delta norm is {act_bf16_norm:.3e}"
        ),
        norm: 0.0,
    })
}

/// Verify in storage `bf16` precision that every gate row, up row, and down column in `sham_spec`
/// has finite weights, bounded `q_protected` leakage, angular separation from active, and a
/// non-zero deployed `bf16` delta whenever the quantized active `bf16` delta is non-zero.
#[allow(clippy::too_many_arguments)]
pub fn verify_deployed_bf16_native_sham_spec(
    layer_idx: usize,
    slot_indices: &[usize],
    base_gate_rows: &[Vec<f64>],
    base_up_rows: &[Vec<f64>],
    base_down_cols: &[Vec<f64>],
    active_gate_deltas: &[Vec<f64>],
    active_up_deltas: &[Vec<f64>],
    active_down_deltas: &[Vec<f64>],
    sham_spec: &safetensors_surgeon::LayerNativeMlpReplaceSpec,
    q_protected: Option<&OrthonormalSubspace>,
) -> Result<DeployedBf16NativeShamAudit, V2CompilerError> {
    const CTX: &str = "verify_deployed_bf16_native_sham_spec";
    let k = slot_indices.len();
    let d = base_gate_rows.first().map_or(0, Vec::len);
    if k == 0 || d == 0 {
        return Err(V2CompilerError::EmptyMatrix {
            context: CTX,
            nrows: k,
            ncols: d,
        });
    }
    if sham_spec.layer_index != layer_idx
        || sham_spec.slot_indices != slot_indices
        || sham_spec.gate_rows.len() != k * d
        || sham_spec.up_rows.len() != k * d
        || sham_spec.down_cols.len() != d * k
    {
        return Err(V2CompilerError::InvalidConfig {
            context: CTX,
            reason: format!(
                "sham_spec dimensions/slots mismatch at layer {layer_idx} (expected k={k}, d={d})"
            ),
        });
    }

    let mut act_sq = 0.0_f64;
    let mut sham_sq = 0.0_f64;
    let mut global_dot = 0.0_f64;
    let mut max_cos = 0.0_f64;
    let mut leak_sq = 0.0_f64;
    let mut nonzero_checked = 0usize;

    for s in 0..k {
        let sham_g_f32 = &sham_spec.gate_rows[s * d..(s + 1) * d];
        let sham_u_f32 = &sham_spec.up_rows[s * d..(s + 1) * d];
        let sham_d_f32: Vec<f32> = (0..d).map(|r| sham_spec.down_cols[r * k + s]).collect();

        for (label, base_v, act_dv, sham_f32) in [
            ("gate", &base_gate_rows[s], &active_gate_deltas[s], sham_g_f32),
            ("up", &base_up_rows[s], &active_up_deltas[s], sham_u_f32),
            (
                "down",
                &base_down_cols[s],
                &active_down_deltas[s],
                sham_d_f32.as_slice(),
            ),
        ] {
            let act_q = quantized_bf16_delta_from_base_and_delta(CTX, base_v, act_dv)?;
            let sham_q = quantized_bf16_delta_from_base_and_f32(CTX, base_v, sham_f32)?;
            let an = l2_norm(&act_q);
            let sn = l2_norm(&sham_q);
            if !an.is_finite() || !sn.is_finite() {
                return Err(V2CompilerError::NonFiniteValue { context: CTX });
            }
            if an > 0.0 {
                nonzero_checked += 1;
                if sn <= 0.0 {
                    return Err(V2CompilerError::DegenerateProjectedTarget {
                        rule: format!(
                            "{CTX}: layer {layer_idx} slot {} {label} deployed bf16 sham delta == 0 while active bf16 delta norm == {an:.3e}",
                            slot_indices[s]
                        ),
                        norm: 0.0,
                    });
                }
                let row_ratio = sn / an;
                if !(0.50..=2.00).contains(&row_ratio) {
                    return Err(V2CompilerError::DegenerateProjectedTarget {
                        rule: format!(
                            "{CTX}: layer {layer_idx} slot {} {label} deployed bf16 norm ratio {row_ratio:.3} outside [0.50, 2.00]",
                            slot_indices[s]
                        ),
                        norm: sn,
                    });
                }
                let row_cos = (dot_f64(&act_q, &sham_q) / (an * sn)).abs();
                if !row_cos.is_finite() || row_cos > 0.25 {
                    return Err(V2CompilerError::DegenerateProjectedTarget {
                        rule: format!(
                            "{CTX}: layer {layer_idx} slot {} {label} deployed bf16 |cos|={row_cos:.3} > 0.25",
                            slot_indices[s]
                        ),
                        norm: row_cos,
                    });
                }
                max_cos = max_cos.max(row_cos);
            }
            if let Some(q) = q_protected {
                let lk = q.leakage_norm(&sham_q);
                if !lk.is_finite() {
                    return Err(V2CompilerError::NonFiniteValue { context: CTX });
                }
                leak_sq += lk * lk;
            }
            act_sq += an * an;
            sham_sq += sn * sn;
            global_dot += dot_f64(&act_q, &sham_q);
        }
    }

    let act_frob = act_sq.sqrt();
    let sham_frob = sham_sq.sqrt();
    let frob_ratio = if act_frob > 0.0 {
        let r = sham_frob / act_frob;
        if !(0.50..=2.00).contains(&r) {
            return Err(V2CompilerError::DegenerateProjectedTarget {
                rule: format!(
                    "{CTX}: layer {layer_idx} deployed bf16 Frobenius ratio {r:.3} outside [0.50, 2.00]"
                ),
                norm: sham_frob,
            });
        }
        let g_cos = (global_dot / (act_frob * sham_frob)).abs();
        max_cos = max_cos.max(g_cos);
        r
    } else {
        1.0
    };

    Ok(DeployedBf16NativeShamAudit {
        layer_index: layer_idx,
        slot_indices: slot_indices.to_vec(),
        active_deployed_bf16_frobenius: act_frob,
        sham_deployed_bf16_frobenius: sham_frob,
        deployed_frobenius_ratio: frob_ratio,
        max_deployed_bf16_cosine_with_active: max_cos,
        deployed_protected_leak_l2: leak_sq.sqrt(),
        nonzero_active_vectors_checked: nonzero_checked,
    })
}

pub(super) fn sham_native_active_deltas(
    native: &NativeActiveDeltaSpecRef<'_>,
    q_protected: Option<&OrthonormalSubspace>,
    seed: u64,
) -> Result<(Option<WireCartridgeManifestJson>, Vec<f64>, ShamC1ControlReceipt), V2CompilerError> {
    const CTX: &str = "compile_placement_matched_sham_c1(NativeSlotReplaceActiveDeltas)";
    let k = native.slot_indices.len();
    let d = native.hidden_dim;
    if k == 0 || d == 0 {
        return Err(V2CompilerError::EmptyMatrix {
            context: CTX,
            nrows: k,
            ncols: d,
        });
    }
    let mut seen_slots = std::collections::BTreeSet::new();
    for &s in native.slot_indices {
        if !seen_slots.insert(s) {
            return Err(V2CompilerError::InvalidConfig {
                context: CTX,
                reason: format!(
                    "duplicate slot index {s} in NativeSlotReplaceActiveDeltas at layer {}",
                    native.layer_idx
                ),
            });
        }
    }
    for (rows, label) in [
        (native.base_gate_rows, "base_gate_rows"),
        (native.base_up_rows, "base_up_rows"),
        (native.base_down_cols, "base_down_cols"),
        (native.active_gate_deltas, "active_gate_deltas"),
        (native.active_up_deltas, "active_up_deltas"),
        (native.active_down_deltas, "active_down_deltas"),
    ] {
        validate_vec_table(CTX, label, rows, k, d)?;
    }
    validate_q_protected_dim(CTX, d, q_protected)?;

    let mixed_seed = seed ^ (native.layer_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut rng = SplitMix64::new(mixed_seed);
    let mut flat_w_sham = Vec::with_capacity(3 * k * d);
    let mut target_sq = 0.0_f64;
    let mut emitted_delta_sq = 0.0_f64;
    let mut global_dot_active = 0.0_f64;
    let mut max_cos = 0.0_f64;
    let mut leak_sq = 0.0_f64;

    for i in 0..k {
        let slot_seed =
            rng.next_u64() ^ (native.slot_indices[i] as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut slot_rng = SplitMix64::new(slot_seed);
        for (base_v, act_delta_v) in [
            (&native.base_gate_rows[i], &native.active_gate_deltas[i]),
            (&native.base_up_rows[i], &native.active_up_deltas[i]),
            (&native.base_down_cols[i], &native.active_down_deltas[i]),
        ] {
            let act_norm = l2_norm(act_delta_v);
            let sham_delta_v = sample_bf16_surviving_native_sham_delta(
                CTX,
                &mut slot_rng,
                base_v,
                act_delta_v,
                q_protected,
            )?;
            let emit_norm = l2_norm(&sham_delta_v);
            target_sq += act_norm * act_norm;
            emitted_delta_sq += emit_norm * emit_norm;
            let dot_v = dot_f64(act_delta_v, &sham_delta_v);
            global_dot_active += dot_v;
            if act_norm > 1e-12 && emit_norm > 1e-12 {
                let cos_v = (dot_v / (act_norm * emit_norm)).abs();
                max_cos = max_cos.max(cos_v);
            }
            if let Some(q) = q_protected {
                let lk = q.leakage_norm(&sham_delta_v);
                leak_sq += lk * lk;
            }
            for (&w0, &dw) in base_v.iter().zip(sham_delta_v.iter()) {
                flat_w_sham.push(w0 + dw);
            }
        }
    }

    let target_frob = target_sq.sqrt();
    let emitted_frob = emitted_delta_sq.sqrt();
    if target_frob > 1e-12 && emitted_frob > 1e-12 {
        let global_cos = (global_dot_active / (target_frob * emitted_frob)).abs();
        max_cos = max_cos.max(global_cos);
    }
    if max_cos > MAX_SHAM_ACTIVE_COSINE_TOL {
        return Err(V2CompilerError::DegenerateProjectedTarget {
            rule: format!("{CTX}: |cos|={max_cos:.3e} > {MAX_SHAM_ACTIVE_COSINE_TOL:.1e}"),
            norm: max_cos,
        });
    }

    Ok((
        None,
        flat_w_sham,
        ShamC1ControlReceipt {
            seed,
            placement_kind: "native_slot_replace".to_string(),
            target_frobenius_norm: target_frob,
            emitted_frobenius_norm: emitted_frob,
            max_cosine_with_active: max_cos,
            protected_subspace_leak_l2: leak_sq.sqrt(),
        },
    ))
}

pub(super) fn validate_qwen3_vocab_ids(
    context: &'static str,
    is_qwen3_vocab: bool,
    touched_vocab_ids: &[u32],
) -> Result<(), V2CompilerError> {
    if is_qwen3_vocab {
        for &tok_id in touched_vocab_ids {
            if is_qwen3_protected_fim_token(tok_id) {
                return Err(V2CompilerError::InvalidConfig {
                    context,
                    reason: format!(
                        "Qwen3 protected FIM token ID {tok_id} (151659..=151664) is forbidden in sham_c1"
                    ),
                });
            }
            if (tok_id as usize) >= QWEN3_VOCAB_SIZE {
                return Err(V2CompilerError::InvalidConfig {
                    context,
                    reason: format!(
                        "Qwen3 vocab token ID {tok_id} out of range [0, {QWEN3_VOCAB_SIZE})"
                    ),
                });
            }
        }
    }
    Ok(())
}

pub(super) fn sham_dense_vocab_active_deltas(
    active_delta_rows: &[Vec<f64>],
    is_qwen3_vocab: bool,
    touched_vocab_ids: &[u32],
    q_protected: Option<&OrthonormalSubspace>,
    seed: u64,
) -> Result<(Option<WireCartridgeManifestJson>, Vec<f64>, ShamC1ControlReceipt), V2CompilerError> {
    const CTX: &str = "compile_placement_matched_sham_c1(ProtectedDenseOrVocabActiveDeltas)";
    let rows = active_delta_rows.len();
    let cols = active_delta_rows.first().map_or(0, Vec::len);
    if rows == 0 || cols == 0 {
        return Err(V2CompilerError::EmptyMatrix {
            context: CTX,
            nrows: rows,
            ncols: cols,
        });
    }
    validate_vec_table(CTX, "active_delta_rows", active_delta_rows, rows, cols)?;
    validate_qwen3_vocab_ids(CTX, is_qwen3_vocab, touched_vocab_ids)?;
    validate_q_protected_dim(CTX, cols, q_protected)?;

    let total_len = rows
        .checked_mul(cols)
        .ok_or_else(|| V2CompilerError::InvalidConfig {
            context: CTX,
            reason: "rows * cols overflow".to_string(),
        })?;

    let mut act_flat = Vec::with_capacity(total_len);
    let mut act_free_flat = Vec::with_capacity(total_len);
    for row in active_delta_rows {
        act_flat.extend_from_slice(row);
        let mut free_r = row.clone();
        if let Some(q) = q_protected {
            for _ in 0..2 {
                free_r = q.project_out(&free_r);
            }
        }
        act_free_flat.extend_from_slice(&free_r);
    }
    let target_frob = l2_norm(&act_flat);
    let act_free_hat = normalize_unit_vec(&act_free_flat);

    let mut rng = SplitMix64::new(seed);
    let mut chosen_flat: Option<Vec<f64>> = None;
    for _attempt in 0..24 {
        let mut cand_flat = Vec::with_capacity(total_len);
        for _r in 0..rows {
            cand_flat.extend_from_slice(&rng.randn_vec(cols));
        }
        for _pass in 0..3 {
            if let Some(q) = q_protected {
                for r in 0..rows {
                    let proj = q.project_out(&cand_flat[r * cols..(r + 1) * cols]);
                    cand_flat[r * cols..(r + 1) * cols].copy_from_slice(&proj);
                }
            }
            if let Some(ref ah) = act_free_hat {
                let alpha = dot_f64(&cand_flat, ah);
                for (ci, &ai) in cand_flat.iter_mut().zip(ah.iter()) {
                    *ci -= alpha * ai;
                }
            }
        }
        if let Some(q) = q_protected {
            for r in 0..rows {
                let proj = q.project_out(&cand_flat[r * cols..(r + 1) * cols]);
                cand_flat[r * cols..(r + 1) * cols].copy_from_slice(&proj);
            }
        }
        if let Some(ref ah) = act_free_hat {
            let alpha = dot_f64(&cand_flat, ah);
            for (ci, &ai) in cand_flat.iter_mut().zip(ah.iter()) {
                *ci -= alpha * ai;
            }
        }

        let raw_frob = l2_norm(&cand_flat);
        if raw_frob > 1e-12 {
            if target_frob <= 0.0 {
                cand_flat.fill(0.0);
            } else {
                let scale = target_frob / raw_frob;
                for v in &mut cand_flat {
                    *v *= scale;
                }
            }
            chosen_flat = Some(cand_flat);
            break;
        }
    }

    let flat = chosen_flat.ok_or_else(|| V2CompilerError::DegenerateProjectedTarget {
        rule: CTX.to_string(),
        norm: 0.0,
    })?;

    let mut leak_sq = 0.0_f64;
    if let Some(q) = q_protected {
        for r in 0..rows {
            let lk = q.leakage_norm(&flat[r * cols..(r + 1) * cols]);
            leak_sq += lk * lk;
        }
    }
    let emitted_frob = l2_norm(&flat);
    let max_cos = if target_frob > 1e-12 && emitted_frob > 1e-12 {
        (dot_f64(&act_flat, &flat) / (target_frob * emitted_frob)).abs()
    } else {
        0.0
    };
    if max_cos > MAX_SHAM_ACTIVE_COSINE_TOL {
        return Err(V2CompilerError::DegenerateProjectedTarget {
            rule: format!("{CTX}: |cos|={max_cos:.3e} > {MAX_SHAM_ACTIVE_COSINE_TOL:.1e}"),
            norm: max_cos,
        });
    }

    Ok((
        None,
        flat,
        ShamC1ControlReceipt {
            seed,
            placement_kind: "protected_dense_or_vocab".to_string(),
            target_frobenius_norm: target_frob,
            emitted_frobenius_norm: emitted_frob,
            max_cosine_with_active: max_cos,
            protected_subspace_leak_l2: leak_sq.sqrt(),
        },
    ))
}
