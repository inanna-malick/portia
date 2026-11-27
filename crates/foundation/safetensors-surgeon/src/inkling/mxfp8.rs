//! Bit-exact `OCP MXFP8` (`F8_E4M3` + `E8M0` `1x32` block scale) codec matching
//! PyTorch `torch.float8_e4m3fn` and HuggingFace `Inkling2LoopDequantizeExperts`.

use crate::SurgeonError;

/// Trailing-axis block size for `OCP MXFP8` (`1x32`).
pub const MXFP8_BLOCK_SIZE: usize = 32;

/// Maximum finite magnitude representable in `OCP E4M3` (`0x7e` = `1.75 * 2^8 = 448.0`).
pub const MXFP8_E4M3_MAX: f32 = 448.0;

/// Biased `E8M0` unit-scale exponent (`2^(127 - 127) = 1.0`), emitted for all-zero blocks.
pub const MXFP8_NEUTRAL_SCALE_E8M0: u8 = 127;

const fn build_f8_e4m3_decode_table() -> [f32; 256] {
    let mut table = [0.0_f32; 256];
    let mut bits = 0usize;
    while bits < 256 {
        let b = bits as u8;
        let sign = if (b & 0x80) != 0 { -1.0_f32 } else { 1.0_f32 };
        let exp = (b >> 3) & 0x0f;
        let mant = b & 0x07;
        let val = if exp == 15 && mant == 7 {
            f32::NAN
        } else if exp == 0 {
            if mant == 0 {
                if (b & 0x80) != 0 {
                    -0.0_f32
                } else {
                    0.0_f32
                }
            } else {
                // Subnormal: mant * 2^-9
                sign * (mant as f32) * (1.0_f32 / 512.0_f32)
            }
        } else {
            // Normal: (1 + mant / 8) * 2^(exp - 7) = (8 + mant) * 2^(exp - 10)
            let f32_biased_exp = ((exp as i32) - 7 + 127) as u32;
            let f32_bits = (f32_biased_exp << 23) | ((mant as u32) << 20);
            sign * f32::from_bits(f32_bits)
        };
        table[bits] = val;
        bits += 1;
    }
    table
}

static F8_E4M3_DECODE_TABLE: [f32; 256] = build_f8_e4m3_decode_table();

/// Decode a single `OCP E4M3` (`float8_e4m3fn`) byte to `f32`.
///
/// `0x7f` and `0xff` decode to `NaN`; `0x7e` and `0xfe` decode to `+/-448.0`.
#[inline]
#[must_use]
pub fn decode_f8_e4m3fn(bits: u8) -> f32 {
    F8_E4M3_DECODE_TABLE[usize::from(bits)]
}

/// Encode an `f32` scalar to `OCP E4M3` (`float8_e4m3fn`) using IEEE-754 round-to-nearest-even
/// and saturating finite magnitudes `>= 448.0` to `0x7e` / `0xfe` (matching `torch.float8_e4m3fn`).
#[inline]
#[must_use]
pub fn encode_f8_e4m3fn(val: f32) -> u8 {
    let bits = val.to_bits();
    let sign = ((bits >> 31) as u8) << 7;
    let abs_bits = bits & 0x7fff_ffff;
    if abs_bits > 0x7f80_0000 {
        return sign | 0x7f;
    }
    // 448.0_f32 == 0x43e0_0000; saturate >= 448.0 (including +inf) to max finite 0x7e.
    if abs_bits >= 0x43e0_0000 {
        return sign | 0x7e;
    }
    let abs_val = f32::from_bits(abs_bits);
    // Codes 0x00..=0x0f (subnormals and exp==1 normals) are uniformly spaced by 2^-9 (1/512).
    if abs_val < 0.03125_f32 {
        let scaled = f64::from(abs_val) * 512.0_f64;
        let floor = scaled.floor();
        let frac = scaled - floor;
        let mut q = floor as u8;
        if frac > 0.5_f64 || (frac == 0.5_f64 && (q & 1) == 1) {
            q += 1;
        }
        return sign | q;
    }
    let f_exp = ((abs_bits >> 23) & 0xff) as i32;
    let f_mant = abs_bits & 0x007f_ffff;
    let e4 = (f_exp - 120) as u8;
    let m3 = (f_mant >> 20) as u8;
    let rem = f_mant & 0x000f_ffff;
    let mut payload = (e4 << 3) | m3;
    if rem > 0x0008_0000 || (rem == 0x0008_0000 && (m3 & 1) == 1) {
        payload += 1;
    }
    if payload > 0x7e {
        payload = 0x7e;
    }
    sign | payload
}

/// Convert a biased `OCP E8M0` scale byte (`0..=254`) into `2^(scale - 127)` as an exact `f32`.
///
/// Returns `None` for `255` (`0xff`, reserved as `E8M0` `NaN` in the OCP MX specification).
#[inline]
#[must_use]
pub const fn e8m0_to_f32(scale: u8) -> Option<f32> {
    match scale {
        0 => Some(f32::from_bits(0x0040_0000)), // exact subnormal 2^-127
        1..=254 => Some(f32::from_bits((scale as u32) << 23)),
        255 => None,
    }
}

/// Exact `ceil(log2(x))` for positive normal `f64` values (`x >= 2^-1022`) without transcendental drift.
#[inline]
const fn ceil_log2_normal_f64(x: f64) -> i32 {
    let bits = x.to_bits();
    let unbiased_exp = (((bits >> 52) & 0x7ff) as i32) - 1023;
    let mant = bits & 0x000f_ffff_ffff_ffff;
    if mant == 0 {
        unbiased_exp
    } else {
        unbiased_exp + 1
    }
}

/// Append quantized `OCP MXFP8` `1x32` `(blocks, scales)` bytes for `values` into caller buffers.
///
/// Zero blocks (`amax == 0.0`) emit exact `0x00` bytes and neutral scale `127` (`2^0 = 1.0`).
pub fn quantize_mxfp8_1x32_into(
    values: &[f32],
    tensor_name: &str,
    out_blocks: &mut Vec<u8>,
    out_scales: &mut Vec<u8>,
) -> Result<(), SurgeonError> {
    if !values.len().is_multiple_of(MXFP8_BLOCK_SIZE) {
        return Err(SurgeonError::BufferLengthMismatch {
            name: tensor_name.to_owned(),
            expected: values.len().div_ceil(MXFP8_BLOCK_SIZE) * MXFP8_BLOCK_SIZE,
            actual: values.len(),
        });
    }
    let num_blocks = values.len() / MXFP8_BLOCK_SIZE;
    out_blocks.reserve(values.len());
    out_scales.reserve(num_blocks);

    // 2^-126 in IEEE-754 f64 (biased exponent 1023 - 126 = 897).
    let min_ratio = f64::from_bits(897_u64 << 52);

    for (blk_idx, block) in values.chunks_exact(MXFP8_BLOCK_SIZE).enumerate() {
        let mut amax = 0.0_f32;
        for (col, &v) in block.iter().enumerate() {
            if !v.is_finite() {
                return Err(SurgeonError::NonFiniteResult {
                    name: tensor_name.to_owned(),
                    row: blk_idx,
                    col,
                });
            }
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax == 0.0_f32 {
            out_scales.push(MXFP8_NEUTRAL_SCALE_E8M0);
            out_blocks.extend_from_slice(&[0u8; MXFP8_BLOCK_SIZE]);
            continue;
        }
        let ratio = f64::from(amax / MXFP8_E4M3_MAX).max(min_ratio);
        let raw_exp = ceil_log2_normal_f64(ratio) + 127;
        let exp_u8 = raw_exp.clamp(0, 254) as u8;
        let scale_f32 = e8m0_to_f32(exp_u8).expect("clamped 0..=254 is finite");
        out_scales.push(exp_u8);
        for &v in block {
            let q = (v / scale_f32).clamp(-MXFP8_E4M3_MAX, MXFP8_E4M3_MAX);
            out_blocks.push(encode_f8_e4m3fn(q));
        }
    }
    Ok(())
}

/// Quantize a contiguous `f32` buffer whose length is a multiple of `32` into
/// `(F8_E4M3 blocks [N], E8M0 uint8 scales [N / 32])`.
pub fn quantize_mxfp8_1x32(values: &[f32]) -> Result<(Vec<u8>, Vec<u8>), SurgeonError> {
    let mut blocks = Vec::with_capacity(values.len());
    let mut scales = Vec::with_capacity(values.len() / MXFP8_BLOCK_SIZE);
    quantize_mxfp8_1x32_into(values, "<mxfp8>", &mut blocks, &mut scales)?;
    Ok((blocks, scales))
}

/// Dequantize `(F8_E4M3 blocks [N], E8M0 uint8 scales [N / 32])` to `f32`,
/// matching HuggingFace `Inkling2LoopDequantizeExperts` (`values * 2^(scale - 127)`).
pub fn dequantize_mxfp8_1x32(blocks: &[u8], scales: &[u8]) -> Result<Vec<f32>, SurgeonError> {
    if !blocks.len().is_multiple_of(MXFP8_BLOCK_SIZE) {
        return Err(SurgeonError::BufferLengthMismatch {
            name: "<mxfp8_blocks>".into(),
            expected: blocks.len().div_ceil(MXFP8_BLOCK_SIZE) * MXFP8_BLOCK_SIZE,
            actual: blocks.len(),
        });
    }
    let expected_scales = blocks.len() / MXFP8_BLOCK_SIZE;
    if scales.len() != expected_scales {
        return Err(SurgeonError::BufferLengthMismatch {
            name: "<mxfp8_scales>".into(),
            expected: expected_scales,
            actual: scales.len(),
        });
    }
    let mut out = Vec::with_capacity(blocks.len());
    for (blk_idx, (blk_bytes, &scale_u8)) in blocks
        .chunks_exact(MXFP8_BLOCK_SIZE)
        .zip(scales.iter())
        .enumerate()
    {
        let Some(scale_f32) = e8m0_to_f32(scale_u8) else {
            return Err(SurgeonError::NonFiniteResult {
                name: "<mxfp8_scales>".into(),
                row: blk_idx,
                col: 0,
            });
        };
        for (col, &byte) in blk_bytes.iter().enumerate() {
            let val = decode_f8_e4m3fn(byte);
            if !val.is_finite() {
                return Err(SurgeonError::NonFiniteResult {
                    name: "<mxfp8_blocks>".into(),
                    row: blk_idx,
                    col,
                });
            }
            let prod = val * scale_f32;
            if !prod.is_finite() {
                return Err(SurgeonError::NonFiniteResult {
                    name: "<mxfp8>".into(),
                    row: blk_idx,
                    col,
                });
            }
            out.push(prod);
        }
    }
    Ok(out)
}
