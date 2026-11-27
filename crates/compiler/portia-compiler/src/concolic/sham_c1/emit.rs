use super::*;

/// Compile a native-slot replacement `sham_c1` (`W_sham = W_0 + ΔW_sham`) directly into a
/// [`safetensors_surgeon::LayerNativeMlpReplaceSpec`] (`[k, d]` `gate_rows`/`up_rows`, `[d, k]` `down_cols`).
#[allow(clippy::too_many_arguments)]
pub fn compile_native_slot_sham_replace_spec(
    layer_idx: usize,
    slot_indices: &[usize],
    base_gate_rows: &[Vec<f64>],
    base_up_rows: &[Vec<f64>],
    base_down_cols: &[Vec<f64>],
    active_gate_deltas: &[Vec<f64>],
    active_up_deltas: &[Vec<f64>],
    active_down_deltas: &[Vec<f64>],
    hidden_dim: usize,
    q_protected: Option<&OrthonormalSubspace>,
    seed: u64,
) -> Result<(safetensors_surgeon::LayerNativeMlpReplaceSpec, ShamC1ControlReceipt), V2CompilerError> {
    let (_, flat, receipt) = sham_native_active_deltas(
        &NativeActiveDeltaSpecRef {
            layer_idx,
            slot_indices,
            base_gate_rows,
            base_up_rows,
            base_down_cols,
            active_gate_deltas,
            active_up_deltas,
            active_down_deltas,
            hidden_dim,
        },
        q_protected,
        seed,
    )?;
    let k = slot_indices.len();
    let d = hidden_dim;
    let mut gate_rows = vec![0.0_f32; k * d];
    let mut up_rows = vec![0.0_f32; k * d];
    let mut down_cols = vec![0.0_f32; d * k];
    for s in 0..k {
        let base = s * 3 * d;
        for c in 0..d {
            gate_rows[s * d + c] = flat[base + c] as f32;
            up_rows[s * d + c] = flat[base + d + c] as f32;
            down_cols[c * k + s] = flat[base + 2 * d + c] as f32;
        }
    }
    let replace_spec = safetensors_surgeon::LayerNativeMlpReplaceSpec {
        layer_index: layer_idx,
        slot_indices: slot_indices.to_vec(),
        gate_rows,
        up_rows,
        down_cols,
    };
    let _ = verify_deployed_bf16_native_sham_spec(
        layer_idx,
        slot_indices,
        base_gate_rows,
        base_up_rows,
        base_down_cols,
        active_gate_deltas,
        active_up_deltas,
        active_down_deltas,
        &replace_spec,
        q_protected,
    )?;
    Ok((replace_spec, receipt))
}

fn step_f32_ulp(v: f32, dir: i32) -> Option<f32> {
    if !v.is_finite() || dir == 0 {
        return None;
    }
    let bits = v.to_bits();
    let cand = if (bits & 0x7FFF_FFFF) == 0 {
        if dir > 0 {
            f32::from_bits(1)
        } else {
            f32::from_bits(0x8000_0001)
        }
    } else {
        let is_neg = (bits & 0x8000_0000) != 0;
        let mag_step = if is_neg { -dir } else { dir };
        let next = (bits as i64) + i64::from(mag_step);
        if !(0..=0xFF7F_FFFF).contains(&next) {
            return None;
        }
        f32::from_bits(next as u32)
    };
    cand.is_finite().then_some(cand)
}

struct ShamVocabRowEmit {
    row_f32: Vec<f32>,
    act_delta: Vec<f64>,
    emit_delta: Vec<f64>,
}

fn emit_f32_sham_vocab_row(
    context: &'static str,
    rng: &mut SplitMix64,
    w_base: &[f64],
    act_row_f32: &[f32],
    q_protected: Option<&OrthonormalSubspace>,
) -> Result<ShamVocabRowEmit, V2CompilerError> {
    let d = w_base.len();
    let act_delta: Vec<f64> = act_row_f32
        .iter()
        .zip(w_base.iter())
        .map(|(&a, &b)| f64::from(a) - b)
        .collect();
    let act_norm = l2_norm(&act_delta);
    if act_norm <= 1e-15 {
        let base_f32: Vec<f32> = w_base.iter().map(|&b| b as f32).collect();
        return Ok(ShamVocabRowEmit {
            row_f32: base_f32,
            act_delta,
            emit_delta: vec![0.0_f64; d],
        });
    }
    let sham_delta =
        sample_bf16_surviving_native_sham_delta(context, rng, w_base, &act_delta, q_protected)?;
    let mut out_f32: Vec<f32> = w_base
        .iter()
        .zip(sham_delta.iter())
        .map(|(&b, &dw)| (b + dw) as f32)
        .collect();
    let mut emit_delta: Vec<f64> = out_f32
        .iter()
        .zip(w_base.iter())
        .map(|(&w, &b)| f64::from(w) - b)
        .collect();

    if let Some(act_hat) = normalize_unit_vec(&act_delta) {
        let base_leak = q_protected.map_or(0.0, |q| q.leakage_norm(&emit_delta));
        let leak_cap = (base_leak + 2e-6).max(5e-6);
        for _step in 0..16 {
            let emit_n = l2_norm(&emit_delta);
            if emit_n <= 1e-15 {
                break;
            }
            let cur_dot = dot_f64(&emit_delta, &act_hat);
            let cur_cos = (cur_dot / emit_n).abs();
            if cur_cos <= 5e-7 {
                break;
            }
            let mut best_update: Option<(usize, f32, f64, f64)> = None;
            for j in 0..d {
                if act_hat[j].abs() <= 1e-12 {
                    continue;
                }
                for dir in [-1, 1] {
                    let Some(cand) = step_f32_ulp(out_f32[j], dir) else {
                        continue;
                    };
                    let new_dj = f64::from(cand) - w_base[j];
                    let dd = new_dj - emit_delta[j];
                    if let Some(q) = q_protected {
                        let old = emit_delta[j];
                        emit_delta[j] = new_dj;
                        let lk = q.leakage_norm(&emit_delta);
                        emit_delta[j] = old;
                        if lk > leak_cap {
                            continue;
                        }
                    }
                    let new_dot = cur_dot + dd * act_hat[j];
                    let new_norm_sq = (emit_n * emit_n
                        + 2.0 * emit_delta[j] * dd
                        + dd * dd)
                        .max(1e-30);
                    let new_cos = (new_dot / new_norm_sq.sqrt()).abs();
                    if new_cos < best_update.map_or(cur_cos, |u| u.3) {
                        best_update = Some((j, cand, new_dj, new_cos));
                    }
                }
            }
            if let Some((j, cand, new_dj, _)) = best_update {
                out_f32[j] = cand;
                emit_delta[j] = new_dj;
            } else {
                break;
            }
        }
    }

    Ok(ShamVocabRowEmit {
        row_f32: out_f32,
        act_delta,
        emit_delta,
    })
}

/// Compile additive replacement `sham_c1` vocabulary patches (`W_sham[tid] = W_base[tid] + ΔW_sham`)
/// matching `||ΔW_sham||_2 == ||vp.embed_row - W_base[tid]||_2`, `|cos| <= 1e-6`, and `ker(q_protected)`.
/// Fails closed if `base_vocab_rows` is missing any patched `token_id` or violates Qwen3 FIM bounds.
pub fn compile_vocab_patches_sham_c1(
    vocab_patches: &[WireVocabChannelPatchJson],
    base_vocab_rows: &BTreeMap<u32, Vec<f64>>,
    base_unembed_rows: &BTreeMap<u32, Vec<f64>>,
    is_qwen3_vocab: bool,
    q_protected: Option<&OrthonormalSubspace>,
    seed: u64,
) -> Result<(Vec<WireVocabChannelPatchJson>, ShamC1ControlReceipt), V2CompilerError> {
    const CTX: &str = "compile_vocab_patches_sham_c1";
    if vocab_patches.is_empty() {
        return Err(V2CompilerError::EmptyMatrix {
            context: CTX,
            nrows: 0,
            ncols: 0,
        });
    }
    let mut inferred_d: Option<usize> = None;
    let mut seen_tids = BTreeSet::new();
    let mut touched_ids = Vec::with_capacity(vocab_patches.len());
    for vp in vocab_patches {
        vp.verify_integrity(&mut inferred_d, &mut seen_tids)?;
        touched_ids.push(vp.token_id);
    }
    let d = inferred_d.unwrap_or(0);
    if d == 0 {
        return Err(V2CompilerError::EmptyMatrix {
            context: CTX,
            nrows: vocab_patches.len(),
            ncols: 0,
        });
    }
    validate_qwen3_vocab_ids(CTX, is_qwen3_vocab, &touched_ids)?;
    validate_q_protected_dim(CTX, d, q_protected)?;

    let mixed_seed = seed ^ 0x564F_4341_425F_4331;
    let mut rng = SplitMix64::new(mixed_seed);
    let mut sham_patches = Vec::with_capacity(vocab_patches.len());
    let mut target_sq = 0.0_f64;
    let mut emitted_sq = 0.0_f64;
    let mut global_dot = 0.0_f64;
    let mut max_cos = 0.0_f64;
    let mut leak_sq = 0.0_f64;

    for vp in vocab_patches {
        let tok_seed = rng.next_u64() ^ u64::from(vp.token_id).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut tok_rng = SplitMix64::new(tok_seed);
        let w_base = base_vocab_rows.get(&vp.token_id).ok_or_else(|| {
            V2CompilerError::InvalidConfig {
                context: CTX,
                reason: format!(
                    "vocab_patches sham_c1 requires base_vocab_rows entry for token_id={} ({:?})",
                    vp.token_id, vp.label
                ),
            }
        })?;
        if w_base.len() != d {
            return Err(V2CompilerError::DimensionMismatch {
                context: CTX,
                expected: d,
                actual: w_base.len(),
            });
        }
        if w_base.iter().any(|v| !v.is_finite()) {
            return Err(V2CompilerError::NonFiniteValue { context: CTX });
        }

        let ShamVocabRowEmit {
            row_f32: sham_embed_row,
            act_delta: act_de,
            emit_delta: emit_de,
        } = emit_f32_sham_vocab_row(CTX, &mut tok_rng, w_base, &vp.embed_row, q_protected)?;
        let an = l2_norm(&act_de);
        let en = l2_norm(&emit_de);
        target_sq += an * an;
        emitted_sq += en * en;
        let dv = dot_f64(&act_de, &emit_de);
        global_dot += dv;
        if an > 1e-12 && en > 1e-12 {
            max_cos = max_cos.max((dv / (an * en)).abs());
        }
        if let Some(q) = q_protected {
            let lk = q.leakage_norm(&emit_de);
            leak_sq += lk * lk;
        }

        let sham_unembed_row = if let Some(ref u_act) = vp.unembed_row {
            if u_act == &vp.embed_row && !base_unembed_rows.contains_key(&vp.token_id) {
                Some(sham_embed_row.clone())
            } else {
                let u_base = base_unembed_rows
                    .get(&vp.token_id)
                    .or_else(|| (u_act == &vp.embed_row).then_some(w_base))
                    .ok_or_else(|| V2CompilerError::InvalidConfig {
                        context: CTX,
                        reason: format!(
                            "untied vocab_patches sham_c1 requires base_unembed_rows entry for token_id={} ({:?})",
                            vp.token_id, vp.label
                        ),
                    })?;
                if u_base.len() != d {
                    return Err(V2CompilerError::DimensionMismatch {
                        context: CTX,
                        expected: d,
                        actual: u_base.len(),
                    });
                }
                if u_base.iter().any(|v| !v.is_finite()) {
                    return Err(V2CompilerError::NonFiniteValue { context: CTX });
                }
                let ShamVocabRowEmit {
                    row_f32: su,
                    act_delta: act_du,
                    emit_delta: emit_du,
                } = emit_f32_sham_vocab_row(CTX, &mut tok_rng, u_base, u_act, q_protected)?;
                let uan = l2_norm(&act_du);
                let uen = l2_norm(&emit_du);
                target_sq += uan * uan;
                emitted_sq += uen * uen;
                let udv = dot_f64(&act_du, &emit_du);
                global_dot += udv;
                if uan > 1e-12 && uen > 1e-12 {
                    max_cos = max_cos.max((udv / (uan * uen)).abs());
                }
                if let Some(q) = q_protected {
                    let lk = q.leakage_norm(&emit_du);
                    leak_sq += lk * lk;
                }
                Some(su)
            }
        } else {
            None
        };

        sham_patches.push(WireVocabChannelPatchJson {
            label: vp.label.clone(),
            token_id: vp.token_id,
            token_str: vp.token_str.clone(),
            donor_token_id: vp.donor_token_id,
            embed_row: sham_embed_row,
            unembed_row: sham_unembed_row,
        });
    }

    let target_frob = target_sq.sqrt();
    let emitted_frob = emitted_sq.sqrt();
    if target_frob > 1e-12 && emitted_frob > 1e-12 {
        max_cos = max_cos.max((global_dot / (target_frob * emitted_frob)).abs());
    }
    if max_cos > MAX_SHAM_ACTIVE_COSINE_TOL {
        return Err(V2CompilerError::DegenerateProjectedTarget {
            rule: format!("{CTX}: |cos|={max_cos:.3e} > {MAX_SHAM_ACTIVE_COSINE_TOL:.1e}"),
            norm: max_cos,
        });
    }

    Ok((
        sham_patches,
        ShamC1ControlReceipt {
            seed,
            placement_kind: "vocab_patches_replace".to_string(),
            target_frobenius_norm: target_frob,
            emitted_frobenius_norm: emitted_frob,
            max_cosine_with_active: max_cos,
            protected_subspace_leak_l2: leak_sq.sqrt(),
        },
    ))
}

/// Compile a deterministic, placement-matched `sham_c1` control orthogonal to `q_protected`
/// (and forbidding Qwen3 FIM token IDs `151659..=151664` on vocabulary shams).
pub fn compile_placement_matched_sham_c1(
    spec: &ShamC1PlacementSpec,
    q_protected: Option<&OrthonormalSubspace>,
    seed: u64,
) -> Result<(Option<WireCartridgeManifestJson>, Vec<f64>, ShamC1ControlReceipt), V2CompilerError> {
    match spec {
        ShamC1PlacementSpec::WidenedSwiglu { active_manifest } => {
            sham_widened(active_manifest, q_protected, seed)
        }
        ShamC1PlacementSpec::NativeSlotReplace {
            layer_idx,
            slot_indices,
            gate_row_norms,
            up_row_norms,
            down_col_norms,
            hidden_dim,
        } => sham_native(
            &NativeSlotSpecRef {
                layer_idx: *layer_idx,
                slot_indices,
                gate_row_norms,
                up_row_norms,
                down_col_norms,
                hidden_dim: *hidden_dim,
            },
            q_protected,
            seed,
        ),
        ShamC1PlacementSpec::ProtectedDenseOrVocab {
            rows,
            cols,
            frobenius_norm,
            is_qwen3_vocab,
            touched_vocab_ids,
        } => sham_dense_vocab(
            *rows,
            *cols,
            *frobenius_norm,
            *is_qwen3_vocab,
            touched_vocab_ids,
            q_protected,
            seed,
        ),
        ShamC1PlacementSpec::NativeSlotReplaceActiveDeltas {
            layer_idx,
            slot_indices,
            base_gate_rows,
            base_up_rows,
            base_down_cols,
            active_gate_deltas,
            active_up_deltas,
            active_down_deltas,
            hidden_dim,
        } => sham_native_active_deltas(
            &NativeActiveDeltaSpecRef {
                layer_idx: *layer_idx,
                slot_indices,
                base_gate_rows,
                base_up_rows,
                base_down_cols,
                active_gate_deltas,
                active_up_deltas,
                active_down_deltas,
                hidden_dim: *hidden_dim,
            },
            q_protected,
            seed,
        ),
        ShamC1PlacementSpec::ProtectedDenseOrVocabActiveDeltas {
            active_delta_rows,
            is_qwen3_vocab,
            touched_vocab_ids,
        } => sham_dense_vocab_active_deltas(
            active_delta_rows,
            *is_qwen3_vocab,
            touched_vocab_ids,
            q_protected,
            seed,
        ),
    }
}
