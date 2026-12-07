//! Bit-exact `1x32` `OCP MXFP8` (`F8_E4M3` + `E8M0` block scale) lowering and fast discrete
//! `E4M3`-codebook coordinate polish on `w2` (`down_proj`) for `L20..22` Coda quiet alcoves.

use super::*;
use crate::jacobian::unweighted_rms_norm;
use crate::{empirical_outlier_coords_for_dim, INKLING_RMS_EPS};
use portia_numerics::OrthonormalSubspace;
use safetensors_surgeon::inkling::{
    decode_f8_e4m3fn, dequantize_mxfp8_1x32, e8m0_to_f32, encode_f8_e4m3fn, quantize_mxfp8_1x32,
    MXFP8_BLOCK_SIZE, MXFP8_E4M3_MAX,
};

/// First Coda MoE layer stored in `1x32` `OCP MXFP8` (`L20..22`; `L0..19` are `4`-bit `NVFP4`).
pub const INKLING_MXFP8_EXPERT_START_LAYER: usize = 20;

/// Last Coda MoE layer stored in `1x32` `OCP MXFP8` (`L20..22`; `L23` is `BF16`).
pub const INKLING_MXFP8_CODA_END_LAYER: usize = 22;

/// Default number of discrete `±1` `E4M3`-codebook coordinate-polish sweeps on `w2`.
pub const DEFAULT_MXFP8_W2_POLISH_SWEEPS: usize = 2;

/// Dimension-aware post-dequantization `1x32` `MXFP8` (`3`-bit `E4M3` mantissa) causal `AttnRes`
/// cosine ceiling (`1.0e-4` at production `d >= 1024` / `d = 2304`, `1.0e-3` on `d = 64` miniature
/// fixtures where `m = 52` discrete `E4M3` coordinates cover `8..10` queries, `5.0e-3` for `d < 64`).
#[inline]
#[must_use]
pub const fn mxfp8_dequant_nullspace_tol(hidden_size: usize) -> f64 {
    if hidden_size >= 1024 {
        1e-4
    } else if hidden_size >= 64 {
        1e-3
    } else {
        5e-3
    }
}

/// Return `true` iff `layer_idx` (`L0..19`) uses `4`-bit `NVFP4` routed experts on `Inkling-2-Mini`.
#[inline]
#[must_use]
pub const fn is_nvfp4_expert_layer(layer_idx: usize) -> bool {
    layer_idx < INKLING_MXFP8_EXPERT_START_LAYER
}

/// Return `true` iff `layer_idx` (`L20..22`) uses `1x32` `OCP MXFP8` routed experts on `Inkling-2-Mini`.
#[inline]
#[must_use]
pub const fn is_mxfp8_expert_layer(layer_idx: usize) -> bool {
    layer_idx >= INKLING_MXFP8_EXPERT_START_LAYER && layer_idx <= INKLING_MXFP8_CODA_END_LAYER
}

/// Receipt from `1x32` `MXFP8` `w2` quantization and discrete `E4M3` nullspace coordinate polish.
#[derive(Debug, Clone, PartialEq)]
pub struct Mxfp8W2PolishReceipt {
    /// Columns `[active_slices][d]` containing exact `dequant(w2_q)` `f32` values.
    pub dequantized_w2_cols: Vec<Vec<f32>>,
    /// Pre-polish forbidden-subspace L2 leak `||Q_forb @ (g ⊙ dequant(w2_raw_q))||_2`.
    pub pre_polish_forbidden_leak_l2: f64,
    /// Post-polish forbidden-subspace L2 leak `||Q_forb @ (g ⊙ dequant(w2_polished_q))||_2`.
    pub post_polish_forbidden_leak_l2: f64,
    /// Number of discrete `±1` `E4M3` code updates committed across all sweeps.
    pub code_updates: usize,
}

#[inline]
fn e4m3_to_signed_ord(bits: u8) -> Option<i16> {
    let mag = bits & 0x7f;
    if mag == 0x7f {
        return None;
    }
    if mag == 0 {
        return Some(0);
    }
    if (bits & 0x80) == 0 {
        Some(i16::from(mag))
    } else {
        Some(-i16::from(mag))
    }
}

#[inline]
fn signed_ord_to_e4m3(ord: i16) -> u8 {
    if ord == 0 {
        0x00
    } else if ord > 0 {
        (ord.min(126)) as u8
    } else {
        0x80 | ((-ord).min(126) as u8)
    }
}

/// Pass a 1D `f32` row (zero-padded to a multiple of `32` if shorter, e.g. `w2` active slices along
/// `moe_intermediate_size`) through `safetensors_surgeon`'s exact `1x32` `MXFP8` quantize + dequantize
/// round-trip, matching `Inkling2LoopDequantizeExperts`.
pub fn roundtrip_mxfp8_1x32_row_f32(
    row: &[f32],
    context: &'static str,
) -> Result<Vec<f32>, InklingCompilerError> {
    if row.is_empty() {
        return Err(InklingCompilerError::EmptyInput { context });
    }
    if row.iter().any(|v| !v.is_finite()) {
        return Err(InklingCompilerError::NonFinite { context });
    }
    if row.len().is_multiple_of(MXFP8_BLOCK_SIZE) {
        let (blocks, scales) =
            quantize_mxfp8_1x32(row).map_err(|e| InklingCompilerError::InvalidSpec {
                context,
                reason: e.to_string(),
            })?;
        dequantize_mxfp8_1x32(&blocks, &scales).map_err(|e| InklingCompilerError::InvalidSpec {
            context,
            reason: e.to_string(),
        })
    } else {
        let padded_len = row.len().next_multiple_of(MXFP8_BLOCK_SIZE);
        let mut padded = vec![0.0_f32; padded_len];
        padded[..row.len()].copy_from_slice(row);
        let (blocks, scales) =
            quantize_mxfp8_1x32(&padded).map_err(|e| InklingCompilerError::InvalidSpec {
                context,
                reason: e.to_string(),
            })?;
        let mut deq = dequantize_mxfp8_1x32(&blocks, &scales).map_err(|e| {
            InklingCompilerError::InvalidSpec {
                context,
                reason: e.to_string(),
            }
        })?;
        deq.truncate(row.len());
        Ok(deq)
    }
}

/// Round-trip an entire [`InklingAlcovePayload`] (`w13` `[active_slices, d]` + `w2` `[d, moe_inter]`)
/// through `safetensors_surgeon`'s exact `1x32` `MXFP8` codec, returning `(w_gate_cols, w_up_cols, w_down_cols)`
/// in `fp64` as executed by `Inkling2LoopDequantizeExperts`.
pub fn dequantize_mxfp8_alcove_payload_cols(
    payload: &InklingAlcovePayload,
    hidden_size: usize,
    moe_intermediate_size: usize,
) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>), InklingCompilerError> {
    if hidden_size == 0 || moe_intermediate_size == 0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "dequantize_mxfp8_alcove_payload_cols",
            reason: "hidden_size and moe_intermediate_size must be > 0".to_string(),
        });
    }
    let (s_cnt, wg_flat, wu_flat, wd_flat) = match payload {
        InklingAlcovePayload::SingleSlot {
            w_gate,
            w_up,
            w_down,
        } => (1usize, w_gate.as_slice(), w_up.as_slice(), w_down.as_slice()),
        InklingAlcovePayload::MultiSlice {
            active_slices,
            w_gate,
            w_up,
            w_down,
        } => (
            active_slices.get(),
            w_gate.as_slice(),
            w_up.as_slice(),
            w_down.as_slice(),
        ),
    };
    if wg_flat.len() != s_cnt * hidden_size
        || wu_flat.len() != s_cnt * hidden_size
        || wd_flat.len() != hidden_size * s_cnt
        || s_cnt > moe_intermediate_size
    {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "dequantize_mxfp8_alcove_payload_cols",
            expected: s_cnt * hidden_size,
            actual: wg_flat.len().min(wu_flat.len()).min(wd_flat.len()),
        });
    }

    let mut wg_cols = Vec::with_capacity(s_cnt);
    let mut wu_cols = Vec::with_capacity(s_cnt);
    for s in 0..s_cnt {
        let lo = s * hidden_size;
        let hi = lo + hidden_size;
        let g_deq =
            roundtrip_mxfp8_1x32_row_f32(&wg_flat[lo..hi], "dequantize_mxfp8_alcove::w_gate")?;
        let u_deq =
            roundtrip_mxfp8_1x32_row_f32(&wu_flat[lo..hi], "dequantize_mxfp8_alcove::w_up")?;
        wg_cols.push(g_deq.into_iter().map(f64::from).collect());
        wu_cols.push(u_deq.into_iter().map(f64::from).collect());
    }

    let w2_row_width = moe_intermediate_size.max(s_cnt).next_multiple_of(MXFP8_BLOCK_SIZE);
    let mut wd_cols = vec![vec![0.0_f64; hidden_size]; s_cnt];
    let mut row_buf = vec![0.0_f32; w2_row_width];
    for r in 0..hidden_size {
        row_buf[..s_cnt].copy_from_slice(&wd_flat[r * s_cnt..(r + 1) * s_cnt]);
        row_buf[s_cnt..].fill(0.0);
        let deq_row =
            roundtrip_mxfp8_1x32_row_f32(&row_buf[..s_cnt.next_multiple_of(MXFP8_BLOCK_SIZE)], "dequantize_mxfp8_alcove::w_down")?;
        for s in 0..s_cnt {
            wd_cols[s][r] = f64::from(deq_row[s]);
        }
    }

    Ok((wg_cols, wu_cols, wd_cols))
}

#[inline]
fn candidate_preserves_fixed_e8m0_roundtrip(
    blk_deq_f32: &[f32],
    offset_in_blk: usize,
    cand_val_f32: f32,
    fixed_scale_u8: u8,
    active_in_blk: usize,
) -> bool {
    if !cand_val_f32.is_finite() {
        return false;
    }
    let mut amax = 0.0_f32;
    for (idx, &v) in blk_deq_f32.iter().enumerate() {
        let val = if idx == offset_in_blk { cand_val_f32 } else { v };
        let a = val.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0_f32 {
        return cand_val_f32 == 0.0_f32;
    }
    // Recompute exact E8M0 scale matching `safetensors_surgeon::quantize_mxfp8_1x32_into`:
    let min_ratio = f64::from_bits(897_u64 << 52); // 2^-126
    let ratio = f64::from(amax / MXFP8_E4M3_MAX).max(min_ratio);
    let r_bits = ratio.to_bits();
    let unbiased = (((r_bits >> 52) & 0x7ff) as i32) - 1023;
    let ceil_exp = if (r_bits & 0x000f_ffff_ffff_ffff) == 0 {
        unbiased
    } else {
        unbiased + 1
    };
    let recomputed_scale_u8 = (ceil_exp + 127).clamp(0, 254) as u8;
    if active_in_blk > 1 && recomputed_scale_u8 != fixed_scale_u8 {
        return false;
    }
    let Some(re_scale_f32) = e8m0_to_f32(recomputed_scale_u8) else {
        return false;
    };
    let q = (cand_val_f32 / re_scale_f32).clamp(-MXFP8_E4M3_MAX, MXFP8_E4M3_MAX);
    let re_code = encode_f8_e4m3fn(q);
    let roundtrip_f32 = decode_f8_e4m3fn(re_code) * re_scale_f32;
    roundtrip_f32.to_bits() == cand_val_f32.to_bits()
}

/// Assemble forbidden/protected `W_U` rows from a [`crate::HydratedInklingSkeleton`]
/// (`special_lm_head_rows` + `lexical_lm_head_rows`, scaled by `final_norm_weight`).
#[must_use]
pub fn extract_skeleton_protected_unembed_rows(
    skeleton: &crate::HydratedInklingSkeleton,
) -> Option<StateMatrix> {
    let d = skeleton.config.hidden_size;
    let nw = &skeleton.final_norm_weight;
    if nw.len() != d {
        return None;
    }
    let mut rows = Vec::new();
    for table in [
        skeleton.special_lm_head_rows.as_ref(),
        skeleton.lexical_lm_head_rows.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        if table.hidden_dim() == d {
            for r in 0..table.nrows() {
                let row = table.row(r);
                let scaled: Vec<f64> = row.iter().zip(nw).map(|(&u, &w)| u * w).collect();
                if l2_norm(&scaled) > 1e-12 {
                    rows.push(unweighted_rms_norm(&scaled, INKLING_RMS_EPS));
                }
            }
        }
    }
    if rows.is_empty() {
        None
    } else {
        StateMatrix::from_rows("skeleton::protected_unembed_rows", &rows).ok()
    }
}

/// Quantize `w2_cols` (`active_slices` columns of length `d`) into `1x32` `OCP MXFP8`
/// `(E4M3, E8M0 1x32 scale)` blocks and run `sweeps` (`1..=2`) discrete `±1` `E4M3`-codebook
/// coordinate-polish sweeps holding each `1x32` block's `E8M0` scale fixed to minimize
/// post-dequantization forbidden-subspace leak `||Q_forb @ (sconv_gain ⊙ dequant(w2_q))||_2`
/// (`W_U` + downstream `AttnRes` readers + `EMPIRICAL_OUTLIER_COORDS` including `d_2027`).
pub fn quantize_and_polish_mxfp8_w2(
    w2_cols: &[Vec<f64>],
    sconv_gains: Option<&[f64]>,
    causal_reader_queries: &[Vec<f64>],
    protected_unembed_rows: Option<&StateMatrix>,
    zero_locked_coords: &[usize],
    sweeps: usize,
) -> Result<Mxfp8W2PolishReceipt, InklingCompilerError> {
    let s_cnt = w2_cols.len();
    if s_cnt == 0 {
        return Err(InklingCompilerError::EmptyInput {
            context: "quantize_and_polish_mxfp8_w2::w2_cols",
        });
    }
    let d = w2_cols[0].len();
    if d == 0 || w2_cols.iter().any(|c| c.len() != d) {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "quantize_and_polish_mxfp8_w2::dim",
            expected: d,
            actual: w2_cols.iter().map(Vec::len).min().unwrap_or(0),
        });
    }
    if let Some(gains) = sconv_gains {
        if gains.len() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "quantize_and_polish_mxfp8_w2::sconv_gains",
                expected: d,
                actual: gains.len(),
            });
        }
    }

    let mut is_locked = vec![false; d];
    for &c in empirical_outlier_coords_for_dim(d)
        .iter()
        .chain(zero_locked_coords.iter())
    {
        if c < d {
            is_locked[c] = true;
        }
    }

    let mut clean_cols: Vec<Vec<f64>> = w2_cols.to_vec();
    for col in &mut clean_cols {
        for (r, &locked) in is_locked.iter().enumerate() {
            if locked {
                col[r] = 0.0;
            }
        }
    }

    let padded_s = s_cnt.next_multiple_of(MXFP8_BLOCK_SIZE);
    let num_blks_per_row = padded_s / MXFP8_BLOCK_SIZE;
    let mut row_blocks: Vec<Vec<u8>> = Vec::with_capacity(d);
    let mut row_scales: Vec<Vec<u8>> = Vec::with_capacity(d);
    let mut row_deq_f32: Vec<Vec<f32>> = Vec::with_capacity(d);

    let mut tmp_row = vec![0.0_f32; padded_s];
    for r in 0..d {
        tmp_row.fill(0.0);
        if !is_locked[r] {
            for s in 0..s_cnt {
                tmp_row[s] = clean_cols[s][r] as f32;
            }
        }
        let (blks, scs) = quantize_mxfp8_1x32(&tmp_row).map_err(|e| {
            InklingCompilerError::InvalidSpec {
                context: "quantize_and_polish_mxfp8_w2::quantize",
                reason: e.to_string(),
            }
        })?;
        let deq = dequantize_mxfp8_1x32(&blks, &scs).map_err(|e| {
            InklingCompilerError::InvalidSpec {
                context: "quantize_and_polish_mxfp8_w2::dequantize",
                reason: e.to_string(),
            }
        })?;
        debug_assert_eq!(scs.len(), num_blks_per_row);
        row_blocks.push(blks);
        row_scales.push(scs);
        row_deq_f32.push(deq);
    }

    let gain_at = |r: usize| -> f64 { sconv_gains.map_or(1.0, |g| g[r]) };

    // Build orthonormal basis for hard nullspace queries (`Q_readers`) + secondary `W_U_perp`:
    let mut norm_readers: Vec<Vec<f64>> = Vec::new();
    for q in causal_reader_queries {
        if q.len() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "quantize_and_polish_mxfp8_w2::causal_reader_queries",
                expected: d,
                actual: q.len(),
            });
        }
        let nrm = l2_norm(q);
        if nrm > 1e-15 {
            norm_readers.push(q.iter().map(|&v| v / nrm).collect());
        }
    }
    let reader_sub = if !norm_readers.is_empty() {
        let rmat = StateMatrix::from_rows("mxfp8_polish::readers", &norm_readers)?;
        let sub = OrthonormalSubspace::from_row_space_svd("mxfp8_polish::readers", &rmat, 1e-12, d)?;
        (sub.rank() > 0).then_some(sub)
    } else {
        None
    };

    // Assemble effective rows `A` (`[K, d]`, pre-multiplied by `gain_at(r)`) and targets `targets[s][k]`:
    let mut a_rows: Vec<Vec<f64>> = Vec::new();
    let mut hard_null_rows: usize = 0;
    if let Some(ref sub) = reader_sub {
        let q_tall = sub.to_faer_tall();
        for k in 0..sub.rank() {
            let row: Vec<f64> = (0..d).map(|r| q_tall[(r, k)] * gain_at(r)).collect();
            a_rows.push(row);
            hard_null_rows += 1;
        }
    }

    let mut wu_perp_candidates: Vec<Vec<f64>> = Vec::new();
    if let Some(wu_mat) = protected_unembed_rows {
        if wu_mat.hidden_dim() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "quantize_and_polish_mxfp8_w2::protected_unembed_rows",
                expected: d,
                actual: wu_mat.hidden_dim(),
            });
        }
        for r in 0..wu_mat.nrows() {
            let raw = wu_mat.row(r);
            let proj = match reader_sub {
                Some(ref sub) => sub.project_out(raw),
                None => raw.to_vec(),
            };
            let nrm = l2_norm(&proj);
            if nrm > 1e-12 {
                wu_perp_candidates.push(proj.into_iter().map(|v| v / nrm).collect());
            }
        }
    }

    let active_free_coords = is_locked.iter().filter(|&&l| !l).count();
    let max_wu_rank = active_free_coords
        .saturating_sub(hard_null_rows + 4)
        .min(32);
    let wu_weight = if hard_null_rows > 0 { 0.05_f64 } else { 1.0_f64 };

    if !wu_perp_candidates.is_empty() && max_wu_rank > 0 {
        let wmat = StateMatrix::from_rows("mxfp8_polish::wu_perp", &wu_perp_candidates)?;
        let wsub = OrthonormalSubspace::from_row_space_svd(
            "mxfp8_polish::wu_perp",
            &wmat,
            1e-9,
            max_wu_rank,
        )?;
        let q_tall = wsub.to_faer_tall();
        for k in 0..wsub.rank() {
            let row: Vec<f64> = (0..d)
                .map(|r| wu_weight * q_tall[(r, k)] * gain_at(r))
                .collect();
            a_rows.push(row);
        }
    }

    let k_tot = a_rows.len();
    let measure_hard_leak = |deq_rows: &[Vec<f32>]| -> f64 {
        let eval_rows = if hard_null_rows > 0 {
            &a_rows[..hard_null_rows]
        } else {
            &a_rows[..]
        };
        let mut sq = 0.0_f64;
        for s in 0..s_cnt {
            for a_row in eval_rows {
                let dot: f64 = (0..d)
                    .map(|r| a_row[r] * f64::from(deq_rows[r][s]))
                    .sum();
                sq += dot * dot;
            }
        }
        sq.sqrt()
    };

    let pre_polish_forbidden_leak_l2 = measure_hard_leak(&row_deq_f32);
    if k_tot == 0 || sweeps == 0 {
        let dequantized_w2_cols = (0..s_cnt)
            .map(|s| (0..d).map(|r| row_deq_f32[r][s]).collect())
            .collect();
        return Ok(Mxfp8W2PolishReceipt {
            dequantized_w2_cols,
            pre_polish_forbidden_leak_l2,
            post_polish_forbidden_leak_l2: pre_polish_forbidden_leak_l2,
            code_updates: 0,
        });
    }

    // Transpose `a_rows` to column-major `col_a[r][k]` for cache-local `O(K)` coordinate updates:
    let mut col_a = vec![vec![0.0_f64; k_tot]; d];
    let mut col_norm_sq = vec![0.0_f64; d];
    for (r, col_r) in col_a.iter_mut().enumerate() {
        let mut nsq = 0.0_f64;
        for (k, a_row) in a_rows.iter().enumerate() {
            let v = a_row[r];
            col_r[k] = v;
            nsq += v * v;
        }
        col_norm_sq[r] = nsq;
    }
    let mean_col_nsq = col_norm_sq.iter().sum::<f64>() / (d.max(1) as f64);
    let lambda_prox = (1e-5 * mean_col_nsq).max(1e-15);

    // Compute residuals `residuals[s][k] = (A @ deq[:, s])[k] - target[s][k]`:
    // Hard nullspace rows (`0..hard_null_rows`) AND any `W_U_perp` row already orthogonal to
    // `clean_cols[s]` have target `0.0`; active readout `W_U_perp` rows target `a_row @ clean_cols[s]`.
    let mut residuals = vec![vec![0.0_f64; k_tot]; s_cnt];
    for s in 0..s_cnt {
        let orig_step_norm = (0..d)
            .map(|r| {
                let v = gain_at(r) * clean_cols[s][r];
                v * v
            })
            .sum::<f64>()
            .sqrt();
        for (k, a_row) in a_rows.iter().enumerate() {
            let target = if k < hard_null_rows {
                0.0
            } else {
                let cont_dot: f64 = (0..d).map(|r| a_row[r] * clean_cols[s][r]).sum();
                if cont_dot.abs() <= 1e-9 * orig_step_norm.max(1.0) {
                    0.0
                } else {
                    cont_dot
                }
            };
            let cur_dot: f64 = (0..d)
                .map(|r| a_row[r] * f64::from(row_deq_f32[r][s]))
                .sum();
            residuals[s][k] = cur_dot - target;
        }
    }

    let mut code_updates = 0usize;
    let total_sweeps = if hard_null_rows > 0 && hard_null_rows < k_tot {
        sweeps + 2
    } else {
        sweeps
    };
    for sweep_idx in 0..total_sweeps {
        let focus_hard_only = sweep_idx >= sweeps;
        let active_rows = if focus_hard_only {
            hard_null_rows
        } else {
            k_tot
        };
        let phase_prox = if focus_hard_only {
            lambda_prox * 1e-2
        } else {
            lambda_prox
        };
        let mut sweep_updates = 0usize;
        for r in 0..d {
            if is_locked[r] {
                continue;
            }
            let c_a = &col_a[r][..active_rows];
            let c_nsq: f64 = c_a.iter().map(|&v| v * v).sum();
            if c_nsq <= 1e-30 {
                continue;
            }
            for s in 0..s_cnt {
                let orig_w = clean_cols[s][r];
                let cur_b = row_blocks[r][s];
                let Some(cur_ord) = e4m3_to_signed_ord(cur_b) else {
                    continue;
                };
                if cur_ord == 0 && orig_w == 0.0 {
                    continue;
                }
                let blk_idx = s / MXFP8_BLOCK_SIZE;
                let off_in_blk = s % MXFP8_BLOCK_SIZE;
                let active_in_blk = (s_cnt - blk_idx * MXFP8_BLOCK_SIZE).min(MXFP8_BLOCK_SIZE);
                let fixed_scale_u8 = row_scales[r][blk_idx];
                let Some(scale_f32) = e8m0_to_f32(fixed_scale_u8) else {
                    continue;
                };

                let cur_val_f32 = row_deq_f32[r][s];
                let cur_val = f64::from(cur_val_f32);
                let cur_prox = (cur_val - orig_w) * (cur_val - orig_w);
                let res_s = &mut residuals[s];
                let dot_ra: f64 = res_s[..active_rows]
                    .iter()
                    .zip(c_a)
                    .map(|(&rv, &av)| rv * av)
                    .sum();

                let mut best_choice: Option<(u8, f32, f64, f64)> = None;
                for step in [-1_i16, 1_i16] {
                    let cand_ord = cur_ord + step;
                    if !(-126..=126).contains(&cand_ord) {
                        continue;
                    }
                    let cand_b = signed_ord_to_e4m3(cand_ord);
                    let cand_val_f32 = decode_f8_e4m3fn(cand_b) * scale_f32;
                    let blk_slice =
                        &row_deq_f32[r][blk_idx * MXFP8_BLOCK_SIZE..(blk_idx + 1) * MXFP8_BLOCK_SIZE];
                    if !candidate_preserves_fixed_e8m0_roundtrip(
                        blk_slice,
                        off_in_blk,
                        cand_val_f32,
                        fixed_scale_u8,
                        active_in_blk,
                    ) {
                        continue;
                    }
                    let cand_val = f64::from(cand_val_f32);
                    let delta = cand_val - cur_val;
                    let cand_prox = (cand_val - orig_w) * (cand_val - orig_w);
                    let delta_obj =
                        (2.0 * delta * dot_ra + delta * delta * c_nsq) + phase_prox * (cand_prox - cur_prox);
                    if delta_obj < -1e-24
                        && best_choice.as_ref().is_none_or(|&(_, _, _, best_d)| delta_obj < best_d)
                    {
                        best_choice = Some((cand_b, cand_val_f32, delta, delta_obj));
                    }
                }

                if let Some((best_b, best_f32, best_delta, _)) = best_choice {
                    row_blocks[r][s] = best_b;
                    row_deq_f32[r][s] = best_f32;
                    for (rv, &av) in res_s.iter_mut().zip(&col_a[r]) {
                        *rv += best_delta * av;
                    }
                    code_updates += 1;
                    sweep_updates += 1;
                }
            }
        }
        if sweep_updates == 0 && (focus_hard_only || total_sweeps == sweeps) {
            break;
        }
    }

    let post_polish_forbidden_leak_l2 = measure_hard_leak(&row_deq_f32);
    let mut dequantized_w2_cols = vec![vec![0.0_f32; d]; s_cnt];
    for r in 0..d {
        let verified_row = roundtrip_mxfp8_1x32_row_f32(
            &row_deq_f32[r],
            "quantize_and_polish_mxfp8_w2::verify_idempotence",
        )?;
        for s in 0..s_cnt {
            debug_assert_eq!(verified_row[s].to_bits(), row_deq_f32[r][s].to_bits());
            dequantized_w2_cols[s][r] = verified_row[s];
        }
    }

    Ok(Mxfp8W2PolishReceipt {
        dequantized_w2_cols,
        pre_polish_forbidden_leak_l2,
        post_polish_forbidden_leak_l2,
        code_updates,
    })
}
