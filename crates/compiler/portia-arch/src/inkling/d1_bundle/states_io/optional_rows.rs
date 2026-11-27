use super::*;

pub type MergedOptionalBf16Rows = (Option<Vec<bf16>>, Option<Vec<bool>>);

/// Merge optional `BF16` row-major matrices (`[n, width]`) across existing and incoming anchor rows,
/// preserving measured rows via an explicit `present` mask and zero-padding unmeasured rows (`B10`).
#[allow(clippy::too_many_arguments)]
pub fn merge_optional_row_bf16(
    existing_n: usize,
    existing_vals: Option<Vec<bf16>>,
    existing_present: Option<Vec<bool>>,
    incoming_n: usize,
    incoming_vals: Option<&[bf16]>,
    incoming_present: Option<&[bool]>,
    width: usize,
    context: &'static str,
) -> Result<MergedOptionalBf16Rows, InklingCompilerError> {
    let resolve_mask = |n: usize,
                        has_vals: bool,
                        mask_opt: Option<&[bool]>|
     -> Result<Vec<bool>, InklingCompilerError> {
        match (has_vals, mask_opt) {
            (false, None) => Ok(vec![false; n]),
            (false, Some(m)) => {
                if m.len() != n {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context,
                        expected: n,
                        actual: m.len(),
                    });
                }
                if m.iter().any(|&b| b) {
                    return Err(InklingCompilerError::InvalidSpec {
                        context,
                        reason: "presence mask contains true while tensor values are None"
                            .to_string(),
                    });
                }
                Ok(vec![false; n])
            }
            (true, None) => Ok(vec![true; n]),
            (true, Some(m)) => {
                if m.len() != n {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context,
                        expected: n,
                        actual: m.len(),
                    });
                }
                Ok(m.to_vec())
            }
        }
    };

    let ex_mask = resolve_mask(
        existing_n,
        existing_vals.is_some(),
        existing_present.as_deref(),
    )?;
    let in_mask = resolve_mask(incoming_n, incoming_vals.is_some(), incoming_present)?;
    let total_n = existing_n + incoming_n;
    let mut total_mask = Vec::with_capacity(total_n);
    total_mask.extend_from_slice(&ex_mask);
    total_mask.extend_from_slice(&in_mask);

    if !total_mask.iter().any(|&b| b) {
        return Ok((None, None));
    }

    let mut total_vals = Vec::with_capacity(total_n * width);
    match existing_vals {
        Some(mut ex_v) => {
            if ex_v.len() != existing_n * width {
                return Err(InklingCompilerError::DimensionMismatch {
                    context,
                    expected: existing_n * width,
                    actual: ex_v.len(),
                });
            }
            for (r, &present) in ex_mask.iter().enumerate() {
                if !present {
                    let s = r * width;
                    ex_v[s..s + width].fill(bf16::ZERO);
                }
            }
            total_vals.extend_from_slice(&ex_v);
        }
        None => {
            total_vals.resize(existing_n * width, bf16::ZERO);
        }
    }
    match incoming_vals {
        Some(in_v) => {
            if in_v.len() != incoming_n * width {
                return Err(InklingCompilerError::DimensionMismatch {
                    context,
                    expected: incoming_n * width,
                    actual: in_v.len(),
                });
            }
            for (r, &present) in in_mask.iter().enumerate() {
                let s = r * width;
                if present {
                    total_vals.extend_from_slice(&in_v[s..s + width]);
                } else {
                    total_vals.resize(total_vals.len() + width, bf16::ZERO);
                }
            }
        }
        None => {
            total_vals.resize(total_vals.len() + incoming_n * width, bf16::ZERO);
        }
    }

    Ok((Some(total_vals), Some(total_mask)))
}
