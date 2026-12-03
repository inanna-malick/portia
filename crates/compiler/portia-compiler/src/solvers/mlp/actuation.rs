//! Physical BF16 SwiGLU projection and residual addition.
use crate::{
    V2CompilerError, discovery::DownstreamSwigluBlock, solvers::conic::carrier::eval_bf16_silu,
    wire::{WireNativeMlpReplaceSpecJson, WireSlotEntryJson},
};
use half::bf16;
use std::collections::BTreeMap;

fn activation(x: &[f32], gate: impl Iterator<Item = bf16>, up: impl Iterator<Item = bf16>) -> f32 {
    fn project(x: &[f32], weights: impl Iterator<Item = bf16>) -> bf16 {
        bf16::from_f32(weights.zip(x).map(|(w, &v)| w.to_f32() * v).sum())
    }
    bf16::from_f32(eval_bf16_silu(project(x, gate)).to_f32() * project(x, up).to_f32()).to_f32()
}

type NativeSlot<'a> = (&'a [f32], &'a [f32], Vec<f32>);

/// Stock and in-place native slots at one fixed host. Both intervention arms
/// must use this same native projection, in original slot order.
pub(crate) struct NativeMlpProjection<'a> {
    native: &'a DownstreamSwigluBlock,
    replacements: BTreeMap<usize, NativeSlot<'a>>,
}

impl<'a> NativeMlpProjection<'a> {
    pub(crate) fn from_edits(
        native: &'a DownstreamSwigluBlock,
        edits: &'a [WireNativeMlpReplaceSpecJson],
    ) -> Result<Self, V2CompilerError> {
        let mut replacements = BTreeMap::new();
        let d = native.hidden_dim;
        let invalid = || V2CompilerError::WireIntegrity("invalid co-mounted native MLP replacement".into());
        for edit in edits.iter().filter(|edit| edit.layer_index == native.layer_idx) {
            let k = edit.slot_indices.len();
            let elems = k.checked_mul(d).ok_or_else(invalid)?;
            if k == 0
                || [&edit.gate_rows, &edit.up_rows, &edit.down_cols]
                    .into_iter()
                    .any(|rows| rows.len() != elems || rows.iter().any(|v| !v.is_finite()))
            {
                return Err(invalid());
            }
            for (n, &slot) in edit.slot_indices.iter().enumerate() {
                if slot >= native.intermediate_size {
                    return Err(invalid());
                }
                let gate = &edit.gate_rows[n * d..(n + 1) * d];
                let up = &edit.up_rows[n * d..(n + 1) * d];
                let down = (0..d).map(|i| edit.down_cols[i * k + n]).collect();
                if replacements.insert(slot, (gate, up, down)).is_some() {
                    return Err(invalid());
                }
            }
        }
        Ok(Self { native, replacements })
    }

    pub(crate) fn row(&self, row: &[f64]) -> Result<MlpProjectionRow, V2CompilerError> {
        let native = self.native;
        if row.len() != native.hidden_dim {
            return Err(V2CompilerError::DimensionMismatch {
                context: "NativeMlpProjection::row",
                expected: native.hidden_dim,
                actual: row.len(),
            });
        }
        let mut result = MlpProjectionRow::zero(row);
        for i in 0..native.intermediate_size {
            if let Some((gate, up, down)) = self.replacements.get(&i) {
                let a = activation(
                    &result.x,
                    gate.iter().copied().map(bf16::from_f32),
                    up.iter().copied().map(bf16::from_f32),
                );
                for (sum, &weight) in result.base.iter_mut().zip(down) {
                    *sum += a * bf16::from_f32(weight).to_f32();
                }
            } else {
                let a = activation(
                    &result.x,
                    native.w_gate.row(i).iter().copied().map(bf16::from_f64),
                    native.w_up.row(i).iter().copied().map(bf16::from_f64),
                );
                for (sum, &weight) in result.base.iter_mut().zip(native.w_down_cols.row(i)) {
                    *sum += a * bf16::from_f64(weight).to_f32();
                }
            }
        }
        Ok(result)
    }
}

/// The native FP32 down-projection accumulator for one physical BF16 input. A widened
/// Qwen MLP adds its extra columns to this accumulator before rounding the output.
pub(crate) struct MlpProjectionRow {
    x: Vec<f32>,
    base: Vec<f32>,
}

impl MlpProjectionRow {
    fn zero(row: &[f64]) -> Self {
        Self {
            x: row.iter().map(|&v| bf16::from_f64(v).to_f32()).collect(),
            base: vec![0.; row.len()],
        }
    }

    pub(crate) fn from_native(
        native: &DownstreamSwigluBlock,
        row: &[f64],
    ) -> Result<Self, V2CompilerError> {
        NativeMlpProjection::from_edits(native, &[])?.row(row)
    }

    pub(crate) fn delta<'a>(
        &self,
        entries: impl IntoIterator<Item = &'a WireSlotEntryJson>,
    ) -> Result<Vec<f64>, V2CompilerError> {
        let mut combined = self.base.clone();
        for entry in entries {
            entry.verify_dimensions(self.x.len())?;
            if entry.routed_slot_gate()?.is_some() {
                return Err(V2CompilerError::WireIntegrity(
                    "a routed expert cannot certify a dense SwiGLU edit".into(),
                ));
            }
            for (k, (gate, up)) in entry.w_gate.iter().zip(&entry.w_up).enumerate() {
                let a = activation(
                    &self.x,
                    gate.iter().copied().map(bf16::from_f32),
                    up.iter().copied().map(bf16::from_f32),
                );
                for (sum, down) in combined.iter_mut().zip(&entry.w_down) {
                    *sum += a * bf16::from_f32(down[k]).to_f32();
                }
            }
        }
        Ok(combined
            .into_iter()
            .zip(&self.base)
            .map(|(after, &before)| {
                bf16::from_f32(after).to_f64() - bf16::from_f32(before).to_f64()
            })
            .collect())
    }
}

/// Evaluate only the added columns where the observed residual supplies the existing drive.
pub(crate) fn deployed_delta<'a>(
    entries: impl IntoIterator<Item = &'a WireSlotEntryJson>,
    row: &[f64],
) -> Result<Vec<f64>, V2CompilerError> {
    MlpProjectionRow::zero(row).delta(entries)
}

/// Kahan's half-angle formula tolerates almost collinear vectors. Both vectors
/// are the physical BF16 values before and after the rounded residual addition.
pub(super) fn turn_degrees(residual: &[f64], delta: &[f64]) -> Result<f64, V2CompilerError> {
    let before = residual
        .iter()
        .map(|&x| bf16::from_f64(x).to_f64())
        .collect::<Vec<_>>();
    let after = before
        .iter()
        .zip(delta)
        .map(|(&x, &y)| bf16::from_f64(x + y).to_f64())
        .collect::<Vec<_>>();
    let a = crate::numerics::l2_norm(&before);
    let b = crate::numerics::l2_norm(&after);
    if !a.is_finite() || !b.is_finite() || a == 0. || b == 0. {
        return Err(V2CompilerError::WireIntegrity(
            "undefined angle at the physical margin residual".into(),
        ));
    }
    let mut sum = 0.;
    let mut difference = 0.;
    for (&r, &s) in before.iter().zip(&after) {
        let (u, v) = (r / a, s / b);
        sum += (u + v).powi(2);
        difference += (u - v).powi(2);
    }
    Ok((2. * difference.sqrt().atan2(sum.sqrt())).to_degrees())
}
