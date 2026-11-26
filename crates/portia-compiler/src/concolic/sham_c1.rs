//! Placement-matched random-direction `sham_c1` control generator across widened SwiGLU slots,
//! native-width slot replacements, and `Q_prot`-projected dense/vocabulary edits (`concolic::sham_c1`).

use crate::error::V2CompilerError;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec, SplitMix64};
use crate::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::bpe::{is_qwen3_protected_fim_token, QWEN3_VOCAB_SIZE};
use serde::{Deserialize, Serialize};

/// Placement-matched `sham_c1` specification matching exact parameter count, Frobenius norm,
/// layer indices, and protection subspace of an active intervention.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "placement", rename_all = "snake_case")]
pub enum ShamC1PlacementSpec {
    WidenedSwiglu {
        active_manifest: Box<WireCartridgeManifestJson>,
    },
    NativeSlotReplace {
        layer_idx: usize,
        slot_indices: Vec<usize>,
        gate_row_norms: Vec<f64>,
        up_row_norms: Vec<f64>,
        down_col_norms: Vec<f64>,
        hidden_dim: usize,
    },
    ProtectedDenseOrVocab {
        rows: usize,
        cols: usize,
        frobenius_norm: f64,
        is_qwen3_vocab: bool,
        touched_vocab_ids: Vec<u32>,
    },
}

/// Receipt proving norm-matching and orthogonality to the active direction & protected subspace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShamC1ControlReceipt {
    pub seed: u64,
    pub placement_kind: String,
    pub target_frobenius_norm: f64,
    pub emitted_frobenius_norm: f64,
    pub max_cosine_with_active: f64,
    pub protected_subspace_leak_l2: f64,
}

fn validate_q_protected_dim(
    context: &'static str,
    d: usize,
    q_protected: Option<&OrthonormalSubspace>,
) -> Result<(), V2CompilerError> {
    if let Some(q) = q_protected {
        if q.hidden_dim() != d {
            return Err(V2CompilerError::DimensionMismatch {
                context,
                expected: d,
                actual: q.hidden_dim(),
            });
        }
        if q.rank() >= d {
            return Err(V2CompilerError::DegenerateProjectedTarget {
                rule: context.to_string(),
                norm: 0.0,
            });
        }
    }
    Ok(())
}

fn sample_sham_vec(
    context: &'static str,
    rng: &mut SplitMix64,
    d: usize,
    target_norm: f64,
    active_vec: Option<&[f64]>,
    q_protected: Option<&OrthonormalSubspace>,
) -> Result<Vec<f64>, V2CompilerError> {
    let active_free_hat = active_vec.and_then(|act| {
        let free = match q_protected {
            Some(q) => q.project_out(act),
            None => act.to_vec(),
        };
        normalize_unit_vec(&free)
    });

    for _attempt in 0..24 {
        let mut cand = rng.randn_vec(d);
        for _pass in 0..2 {
            if let Some(q) = q_protected {
                cand = q.project_out(&cand);
            }
            if let Some(ref ah) = active_free_hat {
                let alpha = dot_f64(&cand, ah);
                for (ci, &ai) in cand.iter_mut().zip(ah.iter()) {
                    *ci -= alpha * ai;
                }
            }
        }
        if let Some(q) = q_protected {
            cand = q.project_out(&cand);
        }
        if let Some(unit) = normalize_unit_vec(&cand) {
            if target_norm <= 0.0 {
                return Ok(vec![0.0_f64; d]);
            }
            return Ok(unit.into_iter().map(|v| v * target_norm).collect());
        }
    }

    Err(V2CompilerError::DegenerateProjectedTarget {
        rule: context.to_string(),
        norm: 0.0,
    })
}

fn quantize_f32_norm_matched(sham_f64: &[f64], target_norm: f64) -> Vec<f32> {
    if target_norm <= 0.0 {
        return vec![0.0_f32; sham_f64.len()];
    }
    let first: Vec<f32> = sham_f64.iter().map(|&v| v as f32).collect();
    let first_f64: Vec<f64> = first.iter().map(|&v| f64::from(v)).collect();
    let n1 = l2_norm(&first_f64);
    if n1 <= 1e-30 {
        return first;
    }
    let scale = target_norm / n1;
    sham_f64.iter().map(|&v| (v * scale) as f32).collect()
}

fn randomize_slot_entry_in_place(
    entry: &mut WireSlotEntryJson,
    rng: &mut SplitMix64,
    q_protected: Option<&OrthonormalSubspace>,
    target_sq_sum: &mut f64,
    emitted_sq_sum: &mut f64,
    max_cos: &mut f64,
    leak_sq_sum: &mut f64,
) -> Result<(), V2CompilerError> {
    const CTX: &str = "compile_placement_matched_sham_c1(WidenedSwiglu)";
    let d = entry.w_down.len();
    let span = entry.slot_span();
    entry.verify_dimensions(d)?;
    validate_q_protected_dim(CTX, d, q_protected)?;

    let mut slot_dot_active = 0.0_f64;
    let mut slot_act_sq = 0.0_f64;
    let mut slot_emit_sq = 0.0_f64;

    for s in 0..span {
        let g_act: Vec<f64> = entry.w_gate[s].iter().map(|&v| f64::from(v)).collect();
        let g_norm = l2_norm(&g_act);
        let g_sham = sample_sham_vec(CTX, rng, d, g_norm, Some(&g_act), q_protected)?;
        let g_f32 = quantize_f32_norm_matched(&g_sham, g_norm);
        let g_emit: Vec<f64> = g_f32.iter().map(|&v| f64::from(v)).collect();
        entry.w_gate[s] = g_f32;

        let u_act: Vec<f64> = entry.w_up[s].iter().map(|&v| f64::from(v)).collect();
        let u_norm = l2_norm(&u_act);
        let u_sham = sample_sham_vec(CTX, rng, d, u_norm, Some(&u_act), q_protected)?;
        let u_f32 = quantize_f32_norm_matched(&u_sham, u_norm);
        let u_emit: Vec<f64> = u_f32.iter().map(|&v| f64::from(v)).collect();
        entry.w_up[s] = u_f32;

        let d_act: Vec<f64> = (0..d).map(|r| f64::from(entry.w_down[r][s])).collect();
        let d_norm = l2_norm(&d_act);
        let d_sham = sample_sham_vec(CTX, rng, d, d_norm, Some(&d_act), q_protected)?;
        let d_f32 = quantize_f32_norm_matched(&d_sham, d_norm);
        let d_emit: Vec<f64> = d_f32.iter().map(|&v| f64::from(v)).collect();
        for (wd_row, &dv) in entry.w_down.iter_mut().zip(d_f32.iter()) {
            wd_row[s] = dv;
        }

        for (act_v, emit_v) in [(&g_act, &g_emit), (&u_act, &u_emit), (&d_act, &d_emit)] {
            let an = l2_norm(act_v);
            let en = l2_norm(emit_v);
            slot_act_sq += an * an;
            slot_emit_sq += en * en;
            slot_dot_active += dot_f64(act_v, emit_v);
            if an > 1e-12 && en > 1e-12 {
                let cos = (dot_f64(act_v, emit_v) / (an * en)).abs();
                *max_cos = max_cos.max(cos);
            }
            if let Some(q) = q_protected {
                let lk = q.leakage_norm(emit_v);
                *leak_sq_sum += lk * lk;
            }
        }
    }

    if let Some(ref mut rw) = entry.router_weights {
        for rw_row in rw.iter_mut() {
            let r_act: Vec<f64> = rw_row.iter().map(|&v| f64::from(v)).collect();
            let r_norm = l2_norm(&r_act);
            let r_sham = sample_sham_vec(CTX, rng, d, r_norm, Some(&r_act), q_protected)?;
            let r_f32 = quantize_f32_norm_matched(&r_sham, r_norm);
            let r_emit: Vec<f64> = r_f32.iter().map(|&v| f64::from(v)).collect();
            *rw_row = r_f32;
            let en = l2_norm(&r_emit);
            slot_act_sq += r_norm * r_norm;
            slot_emit_sq += en * en;
            slot_dot_active += dot_f64(&r_act, &r_emit);
            if r_norm > 1e-12 && en > 1e-12 {
                let cos = (dot_f64(&r_act, &r_emit) / (r_norm * en)).abs();
                *max_cos = max_cos.max(cos);
            }
            if let Some(q) = q_protected {
                let lk = q.leakage_norm(&r_emit);
                *leak_sq_sum += lk * lk;
            }
        }
    }

    if slot_act_sq > 1e-24 && slot_emit_sq > 1e-24 {
        let block_cos = (slot_dot_active / (slot_act_sq.sqrt() * slot_emit_sq.sqrt())).abs();
        *max_cos = max_cos.max(block_cos);
    }
    *target_sq_sum += slot_act_sq;
    *emitted_sq_sum += slot_emit_sq;
    Ok(())
}

fn sham_widened(
    active_manifest: &WireCartridgeManifestJson,
    q_protected: Option<&OrthonormalSubspace>,
    seed: u64,
) -> Result<(Option<WireCartridgeManifestJson>, Vec<f64>, ShamC1ControlReceipt), V2CompilerError> {
    active_manifest.verify_compiled_circuit_integrity()?;
    let mut sham = active_manifest.clone();
    sham.bisimulation_receipt = None;

    let mut rng = SplitMix64::new(seed);
    let mut target_sq_sum = 0.0_f64;
    let mut emitted_sq_sum = 0.0_f64;
    let mut max_cos = 0.0_f64;
    let mut leak_sq_sum = 0.0_f64;

    for entries in sham.permanent_static.values_mut() {
        for entry in entries.iter_mut() {
            randomize_slot_entry_in_place(
                entry,
                &mut rng,
                q_protected,
                &mut target_sq_sum,
                &mut emitted_sq_sum,
                &mut max_cos,
                &mut leak_sq_sum,
            )?;
        }
    }
    for layer_map in sham.banks.values_mut() {
        for entries in layer_map.values_mut() {
            for entry in entries.iter_mut() {
                randomize_slot_entry_in_place(
                    entry,
                    &mut rng,
                    q_protected,
                    &mut target_sq_sum,
                    &mut emitted_sq_sum,
                    &mut max_cos,
                    &mut leak_sq_sum,
                )?;
            }
        }
    }

    sham.verify_compiled_circuit_integrity()?;
    Ok((
        Some(sham),
        Vec::new(),
        ShamC1ControlReceipt {
            seed,
            placement_kind: "widened_swiglu".to_string(),
            target_frobenius_norm: target_sq_sum.sqrt(),
            emitted_frobenius_norm: emitted_sq_sum.sqrt(),
            max_cosine_with_active: max_cos,
            protected_subspace_leak_l2: leak_sq_sum.sqrt(),
        },
    ))
}

struct NativeSlotSpecRef<'a> {
    layer_idx: usize,
    slot_indices: &'a [usize],
    gate_row_norms: &'a [f64],
    up_row_norms: &'a [f64],
    down_col_norms: &'a [f64],
    hidden_dim: usize,
}

fn sham_native(
    native: &NativeSlotSpecRef<'_>,
    q_protected: Option<&OrthonormalSubspace>,
    seed: u64,
) -> Result<(Option<WireCartridgeManifestJson>, Vec<f64>, ShamC1ControlReceipt), V2CompilerError> {
    const CTX: &str = "compile_placement_matched_sham_c1(NativeSlotReplace)";
    let k = native.slot_indices.len();
    let hidden_dim = native.hidden_dim;
    if k == 0 || hidden_dim == 0 {
        return Err(V2CompilerError::EmptyMatrix {
            context: CTX,
            nrows: k,
            ncols: hidden_dim,
        });
    }
    for (slice_len, label) in [
        (native.gate_row_norms.len(), "gate_row_norms"),
        (native.up_row_norms.len(), "up_row_norms"),
        (native.down_col_norms.len(), "down_col_norms"),
    ] {
        if slice_len != k {
            return Err(V2CompilerError::InvalidConfig {
                context: CTX,
                reason: format!("{label} length ({slice_len}) != slot_indices length ({k})"),
            });
        }
    }
    for &nrm in native
        .gate_row_norms
        .iter()
        .chain(native.up_row_norms.iter())
        .chain(native.down_col_norms.iter())
    {
        if !nrm.is_finite() {
            return Err(V2CompilerError::NonFiniteValue { context: CTX });
        }
        if nrm < 0.0 {
            return Err(V2CompilerError::InvalidConfig {
                context: CTX,
                reason: format!("negative row/col norm {nrm} in NativeSlotReplace"),
            });
        }
    }
    validate_q_protected_dim(CTX, hidden_dim, q_protected)?;

    let mixed_seed = seed ^ (native.layer_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut rng = SplitMix64::new(mixed_seed);
    let mut flat = Vec::with_capacity(3 * k * hidden_dim);
    let mut target_sq = 0.0_f64;
    let mut leak_sq = 0.0_f64;

    for i in 0..k {
        let _slot_salt = rng.next_u64() ^ (native.slot_indices[i] as u64);
        for &target_norm in &[
            native.gate_row_norms[i],
            native.up_row_norms[i],
            native.down_col_norms[i],
        ] {
            target_sq += target_norm * target_norm;
            let vec_i = sample_sham_vec(CTX, &mut rng, hidden_dim, target_norm, None, q_protected)?;
            if let Some(q) = q_protected {
                let lk = q.leakage_norm(&vec_i);
                leak_sq += lk * lk;
            }
            flat.extend_from_slice(&vec_i);
        }
    }

    let emitted_frob = l2_norm(&flat);
    Ok((
        None,
        flat,
        ShamC1ControlReceipt {
            seed,
            placement_kind: "native_slot_replace".to_string(),
            target_frobenius_norm: target_sq.sqrt(),
            emitted_frobenius_norm: emitted_frob,
            max_cosine_with_active: 0.0,
            protected_subspace_leak_l2: leak_sq.sqrt(),
        },
    ))
}

fn sham_dense_vocab(
    rows: usize,
    cols: usize,
    frobenius_norm: f64,
    is_qwen3_vocab: bool,
    touched_vocab_ids: &[u32],
    q_protected: Option<&OrthonormalSubspace>,
    seed: u64,
) -> Result<(Option<WireCartridgeManifestJson>, Vec<f64>, ShamC1ControlReceipt), V2CompilerError> {
    const CTX: &str = "compile_placement_matched_sham_c1(ProtectedDenseOrVocab)";
    if rows == 0 || cols == 0 {
        return Err(V2CompilerError::EmptyMatrix {
            context: CTX,
            nrows: rows,
            ncols: cols,
        });
    }
    if !frobenius_norm.is_finite() {
        return Err(V2CompilerError::NonFiniteValue { context: CTX });
    }
    if frobenius_norm < 0.0 {
        return Err(V2CompilerError::InvalidConfig {
            context: CTX,
            reason: format!("negative frobenius_norm {frobenius_norm}"),
        });
    }
    if is_qwen3_vocab {
        for &tok_id in touched_vocab_ids {
            if is_qwen3_protected_fim_token(tok_id) {
                return Err(V2CompilerError::InvalidConfig {
                    context: CTX,
                    reason: format!(
                        "Qwen3 protected FIM token ID {tok_id} (151659..=151664) is forbidden in sham_c1"
                    ),
                });
            }
            if (tok_id as usize) >= QWEN3_VOCAB_SIZE {
                return Err(V2CompilerError::InvalidConfig {
                    context: CTX,
                    reason: format!(
                        "Qwen3 vocab token ID {tok_id} out of range [0, {QWEN3_VOCAB_SIZE})"
                    ),
                });
            }
        }
    }
    validate_q_protected_dim(CTX, cols, q_protected)?;

    let total_len = rows.checked_mul(cols).ok_or_else(|| V2CompilerError::InvalidConfig {
        context: CTX,
        reason: "rows * cols overflow".to_string(),
    })?;

    let mut rng = SplitMix64::new(seed);
    let mut flat = Vec::with_capacity(total_len);
    for _r in 0..rows {
        let mut row = rng.randn_vec(cols);
        if let Some(q) = q_protected {
            row = q.project_out(&row);
        }
        flat.extend_from_slice(&row);
    }

    let raw_frob = l2_norm(&flat);
    if frobenius_norm == 0.0 {
        flat.fill(0.0);
    } else if raw_frob <= 1e-12 {
        return Err(V2CompilerError::DegenerateProjectedTarget {
            rule: CTX.to_string(),
            norm: raw_frob,
        });
    } else {
        let scale = frobenius_norm / raw_frob;
        for v in &mut flat {
            *v *= scale;
        }
    }

    let mut leak_sq = 0.0_f64;
    if let Some(q) = q_protected {
        for r in 0..rows {
            let row = &flat[r * cols..(r + 1) * cols];
            let lk = q.leakage_norm(row);
            leak_sq += lk * lk;
        }
    }

    let emitted_frob = l2_norm(&flat);
    Ok((
        None,
        flat,
        ShamC1ControlReceipt {
            seed,
            placement_kind: "protected_dense_or_vocab".to_string(),
            target_frobenius_norm: frobenius_norm,
            emitted_frobenius_norm: emitted_frob,
            max_cosine_with_active: 0.0,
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerics::StateMatrix;
    use portia_core::LayerIndex;

    #[test]
    fn sham_c1_covers_all_three_placements_and_blocks_fim() {
        let prot_mat = StateMatrix::try_new(
            "prot",
            2,
            8,
            vec![
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
        )
        .unwrap();
        let q_prot =
            OrthonormalSubspace::from_row_space_svd("q_prot", &prot_mat, 1e-6, 2).unwrap();

        let mut manifest = WireCartridgeManifestJson {
            base_intermediate_size: 16,
            widened_slots: 2,
            ..Default::default()
        };
        manifest.permanent_static.insert(
            LayerIndex::new(5),
            vec![WireSlotEntryJson {
                slot_lo: 16,
                slot_hi: 17,
                w_gate: vec![vec![0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0]],
                w_up: vec![vec![0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0]],
                w_down: vec![
                    vec![0.0],
                    vec![0.0],
                    vec![0.0],
                    vec![0.0],
                    vec![0.0],
                    vec![1.5],
                    vec![2.0],
                    vec![0.0],
                ],
                ..Default::default()
            }],
        );
        let (sham_m, empty_v, rcpt_w) = compile_placement_matched_sham_c1(
            &ShamC1PlacementSpec::WidenedSwiglu {
                active_manifest: Box::new(manifest),
            },
            Some(&q_prot),
            42,
        )
        .unwrap();
        assert!(sham_m.is_some());
        assert!(empty_v.is_empty());
        assert!((rcpt_w.emitted_frobenius_norm - rcpt_w.target_frobenius_norm).abs() < 1e-5);
        assert!(rcpt_w.max_cosine_with_active < 1e-5);
        assert!(rcpt_w.protected_subspace_leak_l2 < 1e-5);

        let (none_m, native_v, rcpt_n) = compile_placement_matched_sham_c1(
            &ShamC1PlacementSpec::NativeSlotReplace {
                layer_idx: 3,
                slot_indices: vec![1, 9],
                gate_row_norms: vec![2.0, 3.0],
                up_row_norms: vec![1.0, 1.5],
                down_col_norms: vec![0.5, 2.5],
                hidden_dim: 8,
            },
            Some(&q_prot),
            99,
        )
        .unwrap();
        assert!(none_m.is_none());
        assert_eq!(native_v.len(), 3 * 2 * 8);
        assert!((rcpt_n.emitted_frobenius_norm - rcpt_n.target_frobenius_norm).abs() < 1e-12);
        assert!(rcpt_n.protected_subspace_leak_l2 < 1e-12);

        let fim_err = compile_placement_matched_sham_c1(
            &ShamC1PlacementSpec::ProtectedDenseOrVocab {
                rows: 2,
                cols: 8,
                frobenius_norm: 4.0,
                is_qwen3_vocab: true,
                touched_vocab_ids: vec![151_657, 151_660],
            },
            Some(&q_prot),
            7,
        );
        assert!(fim_err.is_err());
    }
}
