//! Placement-matched random-direction `sham_c1` control generator across widened SwiGLU slots,
//! native-width slot replacements, and `Q_prot`-projected dense/vocabulary edits (`concolic::sham_c1`).

use crate::error::V2CompilerError;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec, SplitMix64};
use crate::wire::{WireCartridgeManifestJson, WireSlotEntryJson, WireVocabChannelPatchJson};
use half::bf16;
use portia_core::bpe::{is_qwen3_protected_fim_token, QWEN3_VOCAB_SIZE};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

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
    /// Native-width slot replacement `sham_c1` taking real active deltas (`ΔW_active = W_active - W_0`)
    /// and base rows (`W_0`), emitting `W_0 + ΔW_sham` with `||ΔW_sham||_2 == ||ΔW_active||_2`
    /// and genuine `|cos(ΔW_sham, ΔW_active)| <= 1e-6`.
    NativeSlotReplaceActiveDeltas {
        layer_idx: usize,
        slot_indices: Vec<usize>,
        base_gate_rows: Vec<Vec<f64>>,
        base_up_rows: Vec<Vec<f64>>,
        base_down_cols: Vec<Vec<f64>>,
        active_gate_deltas: Vec<Vec<f64>>,
        active_up_deltas: Vec<Vec<f64>>,
        active_down_deltas: Vec<Vec<f64>>,
        hidden_dim: usize,
    },
    /// Subspace-protected 2D dense or vocabulary `sham_c1` taking the real `[rows, cols]` active
    /// delta matrix `ΔW_active` and enforcing `|cos(ΔW_sham, ΔW_active)| <= 1e-6`.
    ProtectedDenseOrVocabActiveDeltas {
        active_delta_rows: Vec<Vec<f64>>,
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
        let mut free = act.to_vec();
        if let Some(q) = q_protected {
            for _ in 0..2 {
                free = q.project_out(&free);
            }
        }
        normalize_unit_vec(&free)
    });

    for _attempt in 0..24 {
        let mut cand = rng.randn_vec(d);
        for _pass in 0..3 {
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
        if let Some(ref ah) = active_free_hat {
            let alpha = dot_f64(&cand, ah);
            for (ci, &ai) in cand.iter_mut().zip(ah.iter()) {
                *ci -= alpha * ai;
            }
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

#[allow(clippy::too_many_arguments)]
fn randomize_slot_entry_in_place(
    entry: &mut WireSlotEntryJson,
    layer_salt: u64,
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
        let phys_idx = (entry.slot_lo + s) as u64;
        let slot_seed = rng.next_u64()
            ^ layer_salt.rotate_left(17)
            ^ phys_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut slot_rng = SplitMix64::new(slot_seed);

        let g_act: Vec<f64> = entry.w_gate[s].iter().map(|&v| f64::from(v)).collect();
        let g_norm = l2_norm(&g_act);
        let g_sham = sample_sham_vec(CTX, &mut slot_rng, d, g_norm, Some(&g_act), q_protected)?;
        let g_f32 = quantize_f32_norm_matched(&g_sham, g_norm);
        let g_emit: Vec<f64> = g_f32.iter().map(|&v| f64::from(v)).collect();
        entry.w_gate[s] = g_f32;

        let u_act: Vec<f64> = entry.w_up[s].iter().map(|&v| f64::from(v)).collect();
        let u_norm = l2_norm(&u_act);
        let u_sham = sample_sham_vec(CTX, &mut slot_rng, d, u_norm, Some(&u_act), q_protected)?;
        let u_f32 = quantize_f32_norm_matched(&u_sham, u_norm);
        let u_emit: Vec<f64> = u_f32.iter().map(|&v| f64::from(v)).collect();
        entry.w_up[s] = u_f32;

        let d_act: Vec<f64> = (0..d).map(|r| f64::from(entry.w_down[r][s])).collect();
        let d_norm = l2_norm(&d_act);
        let d_sham = sample_sham_vec(CTX, &mut slot_rng, d, d_norm, Some(&d_act), q_protected)?;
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
        for (r_idx, rw_row) in rw.iter_mut().enumerate() {
            let r_seed = rng.next_u64()
                ^ layer_salt.rotate_left(29)
                ^ ((entry.slot_lo + r_idx) as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let mut r_rng = SplitMix64::new(r_seed);
            let r_act: Vec<f64> = rw_row.iter().map(|&v| f64::from(v)).collect();
            let r_norm = l2_norm(&r_act);
            let r_sham = sample_sham_vec(CTX, &mut r_rng, d, r_norm, Some(&r_act), q_protected)?;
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
    if !active_manifest.vocab_patches.is_empty() {
        return Err(V2CompilerError::InvalidConfig {
            context: "compile_placement_matched_sham_c1(WidenedSwiglu)",
            reason: format!(
                "WidenedSwiglu forbids non-empty vocab_patches ({} present) without base_vocab_rows; strip vocab_patches first and randomize via compile_vocab_patches_sham_c1",
                active_manifest.vocab_patches.len()
            ),
        });
    }
    active_manifest.verify_compiled_circuit_integrity()?;
    let mut sham = active_manifest.clone();
    sham.bisimulation_receipt = None;

    let mut rng = SplitMix64::new(seed);
    let mut target_sq_sum = 0.0_f64;
    let mut emitted_sq_sum = 0.0_f64;
    let mut max_cos = 0.0_f64;
    let mut leak_sq_sum = 0.0_f64;

    for (&lk, entries) in &mut sham.permanent_static {
        for entry in entries.iter_mut() {
            randomize_slot_entry_in_place(
                entry,
                lk.get() as u64,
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
        for (&lk, entries) in layer_map.iter_mut() {
            for entry in entries.iter_mut() {
                randomize_slot_entry_in_place(
                    entry,
                    lk.get() as u64,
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
        let slot_seed =
            rng.next_u64() ^ (native.slot_indices[i] as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut slot_rng = SplitMix64::new(slot_seed);
        for &target_norm in &[
            native.gate_row_norms[i],
            native.up_row_norms[i],
            native.down_col_norms[i],
        ] {
            target_sq += target_norm * target_norm;
            let vec_i =
                sample_sham_vec(CTX, &mut slot_rng, hidden_dim, target_norm, None, q_protected)?;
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

/// Maximum permitted `|cos(ΔW_sham, ΔW_active)|` on active-delta `sham_c1` controls.
pub const MAX_SHAM_ACTIVE_COSINE_TOL: f64 = 1e-6;

struct NativeActiveDeltaSpecRef<'a> {
    layer_idx: usize,
    slot_indices: &'a [usize],
    base_gate_rows: &'a [Vec<f64>],
    base_up_rows: &'a [Vec<f64>],
    base_down_cols: &'a [Vec<f64>],
    active_gate_deltas: &'a [Vec<f64>],
    active_up_deltas: &'a [Vec<f64>],
    active_down_deltas: &'a [Vec<f64>],
    hidden_dim: usize,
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

fn sample_bf16_surviving_native_sham_delta(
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

fn sham_native_active_deltas(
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

fn validate_qwen3_vocab_ids(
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

fn sham_dense_vocab_active_deltas(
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

    #[test]
    fn active_delta_sham_c1_preserves_w0_offset_and_enforces_true_cosine_bound() {
        let d = 8;
        let prot_mat = StateMatrix::try_new(
            "prot",
            2,
            d,
            vec![
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
        )
        .unwrap();
        let q_prot =
            OrthonormalSubspace::from_row_space_svd("q_prot", &prot_mat, 1e-6, 2).unwrap();

        let base_g = vec![vec![10.0, -5.0, 1.0, 2.0, 0.5, -0.5, 0.25, 0.75]];
        let base_u = vec![vec![-3.0, 4.0, 0.2, -0.4, 1.2, 0.8, -0.6, 0.1]];
        let base_d = vec![vec![2.0, 1.0, -0.5, 0.3, 0.0, 0.4, -0.2, 0.9]];
        let act_dg = vec![vec![0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0]];
        let act_du = vec![vec![0.0, 0.0, 0.0, 0.0, 2.0, -1.5, 0.0, 0.0]];
        let act_dd = vec![vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.2, -1.6]];

        let (_, w_sham_flat, rcpt) = compile_placement_matched_sham_c1(
            &ShamC1PlacementSpec::NativeSlotReplaceActiveDeltas {
                layer_idx: 14,
                slot_indices: vec![3],
                base_gate_rows: base_g.clone(),
                base_up_rows: base_u.clone(),
                base_down_cols: base_d.clone(),
                active_gate_deltas: act_dg.clone(),
                active_up_deltas: act_du.clone(),
                active_down_deltas: act_dd.clone(),
                hidden_dim: d,
            },
            Some(&q_prot),
            12345,
        )
        .unwrap();

        // Subtract W_0 from emitted W_sham to verify W_sham = W_0 + dW_sham:
        let sham_dg: Vec<f64> = w_sham_flat[0..d]
            .iter()
            .zip(&base_g[0])
            .map(|(ws, w0)| ws - w0)
            .collect();
        let sham_du: Vec<f64> = w_sham_flat[d..2 * d]
            .iter()
            .zip(&base_u[0])
            .map(|(ws, w0)| ws - w0)
            .collect();
        let sham_dd: Vec<f64> = w_sham_flat[2 * d..3 * d]
            .iter()
            .zip(&base_d[0])
            .map(|(ws, w0)| ws - w0)
            .collect();

        // W_0 coords [0, 1] are preserved intact because dW_sham is in ker(q_prot)!
        assert!((w_sham_flat[0] - base_g[0][0]).abs() < 1e-12);
        assert!((w_sham_flat[1] - base_g[0][1]).abs() < 1e-12);
        assert!((l2_norm(&sham_dg) - l2_norm(&act_dg[0])).abs() < 1e-12);
        assert!((l2_norm(&sham_du) - l2_norm(&act_du[0])).abs() < 1e-12);
        assert!((l2_norm(&sham_dd) - l2_norm(&act_dd[0])).abs() < 1e-12);
        let cos_g = (dot_f64(&sham_dg, &act_dg[0]) / (l2_norm(&sham_dg) * l2_norm(&act_dg[0]))).abs();
        let cos_u = (dot_f64(&sham_du, &act_du[0]) / (l2_norm(&sham_du) * l2_norm(&act_du[0]))).abs();
        let cos_d = (dot_f64(&sham_dd, &act_dd[0]) / (l2_norm(&sham_dd) * l2_norm(&act_dd[0]))).abs();
        assert!(cos_g <= 1e-6 && cos_u <= 1e-6 && cos_d <= 1e-6);
        assert!(rcpt.max_cosine_with_active <= 1e-6);
        assert!(rcpt.protected_subspace_leak_l2 <= 1e-12);

        // Dense/vocab active deltas enforce |cos| <= 1e-6 and block Qwen3 FIM IDs:
        let dense_act = vec![
            vec![0.0, 0.0, 2.0, -1.0, 0.5, 0.0, 1.0, -0.5],
            vec![0.0, 0.0, -1.0, 3.0, 0.0, 2.0, -0.5, 1.5],
        ];
        let (_, dense_sham, dense_rcpt) = compile_placement_matched_sham_c1(
            &ShamC1PlacementSpec::ProtectedDenseOrVocabActiveDeltas {
                active_delta_rows: dense_act.clone(),
                is_qwen3_vocab: true,
                touched_vocab_ids: vec![151_657, 151_665],
            },
            Some(&q_prot),
            77,
        )
        .unwrap();
        let dense_act_flat: Vec<f64> = dense_act.iter().flatten().copied().collect();
        let true_cos = (dot_f64(&dense_act_flat, &dense_sham)
            / (l2_norm(&dense_act_flat) * l2_norm(&dense_sham)))
        .abs();
        assert!((dense_rcpt.emitted_frobenius_norm - l2_norm(&dense_act_flat)).abs() < 1e-12);
        assert!((dense_rcpt.max_cosine_with_active - true_cos).abs() < 1e-15);
        assert!(dense_rcpt.max_cosine_with_active <= 1e-6);
        assert!(dense_rcpt.protected_subspace_leak_l2 <= 1e-12);
    }

    #[test]
    fn b8_b9_native_sham_bf16_absorption_witness_and_physical_slot_salt_hold() {
        // `[B8 witness 1 — unrescuable 2D bf16 absorption]`:
        // Base `(0, 1)`, active `(2^-10, 1)` (`active_delta = (2^-10, 0)`): active bf16 delta is
        // `(2^-10, 0) != 0`, whereas every orthogonal equal-norm sham `(0, +/- 2^-10)` (and up to 2x)
        // rounds to `bf16(1 +/- 2^-9) == 1.0` (`deployed_bf16_delta == 0`). Must fail closed!
        let eps10 = 2.0_f64.powi(-10);
        let base_2d = vec![vec![0.0, 1.0]];
        let act_delta_2d = vec![vec![eps10, 0.0]];
        let absorbed_err = compile_native_slot_sham_replace_spec(
            0,
            &[0],
            &base_2d,
            &base_2d,
            &base_2d,
            &act_delta_2d,
            &act_delta_2d,
            &act_delta_2d,
            2,
            None,
            42,
        );
        assert!(
            absorbed_err.is_err(),
            "B8 2D bf16-absorbed sham delta `(0, +/-2^-10)` onto `(0, 1)` MUST fail closed"
        );

        // `[B8 witness 2 — rescuable via orthogonal resampling / bounded scaling]`:
        // In `d = 4` with `base = (0, 1, 0, 1)` and `active_delta = (2^-10, 0, 0, 0)`, coordinate 2
        // has `base[2] = 0.0`, so orthogonal resampling finds a surviving non-zero `bf16` sham delta!
        let base_4d = vec![vec![0.0, 1.0, 0.0, 1.0]];
        let act_delta_4d = vec![vec![eps10, 0.0, 0.0, 0.0]];
        let (rescued_spec, _) = compile_native_slot_sham_replace_spec(
            0,
            &[3],
            &base_4d,
            &base_4d,
            &base_4d,
            &act_delta_4d,
            &act_delta_4d,
            &act_delta_4d,
            4,
            None,
            42,
        )
        .expect("4D orthogonal coordinate with base=0 must rescue bf16 sham delta");
        let audit = verify_deployed_bf16_native_sham_spec(
            0,
            &[3],
            &base_4d,
            &base_4d,
            &base_4d,
            &act_delta_4d,
            &act_delta_4d,
            &act_delta_4d,
            &rescued_spec,
            None,
        )
        .expect("verified deployed bf16 sham");
        assert!(audit.sham_deployed_bf16_frobenius > 0.0);
        assert!((0.50..=2.00).contains(&audit.deployed_frobenius_ratio));

        // `[B9 witness — physical slot index actually salts RNG]`:
        let base_8d = vec![vec![0.25; 8]];
        let act_8d = vec![vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]];
        let (spec_slot1, _) = compile_native_slot_sham_replace_spec(
            2, &base_8d[..0].iter().map(|_| 1).chain([1]).collect::<Vec<_>>(),
            &base_8d, &base_8d, &base_8d, &act_8d, &act_8d, &act_8d, 8, None, 999,
        )
        .unwrap();
        let (spec_slot9, _) = compile_native_slot_sham_replace_spec(
            2, &[9], &base_8d, &base_8d, &base_8d, &act_8d, &act_8d, &act_8d, 8, None, 999,
        )
        .unwrap();
        assert_ne!(
            spec_slot1.gate_rows, spec_slot9.gate_rows,
            "physical slot index must salt native sham RNG draws"
        );
    }
}
