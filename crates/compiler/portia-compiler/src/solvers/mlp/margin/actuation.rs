//! BF16 SwiGLU and residual addition at the decision cursor.
use crate::{solvers::conic::carrier::eval_bf16_silu, wire::WireSlotEntryJson, V2CompilerError};
use half::bf16;

/// Accumulate all co-mounted down columns in the same FP32 projection, then
/// round its output once. Quantizing each slot's contribution separately loses cancellation.
pub(crate) fn deployed_delta<'a>(
    entries: impl IntoIterator<Item = &'a WireSlotEntryJson>,
    row: &[f64],
) -> Result<Vec<f64>, V2CompilerError> {
    let x: Vec<_> = row.iter().map(|&v| bf16::from_f64(v).to_f32()).collect();
    let project = |weights: &[f32]| {
        bf16::from_f32(
            weights
                .iter()
                .zip(&x)
                .map(|(&w, v)| bf16::from_f32(w).to_f32() * v)
                .sum(),
        )
    };
    let mut output = vec![0_f32; x.len()];
    for entry in entries {
        entry.verify_dimensions(x.len())?;
        if entry.routed_slot_gate()?.is_some() {
            return Err(V2CompilerError::WireIntegrity(
                "a routed expert cannot certify a dense margin turn".into(),
            ));
        }
        for (k, (gate, up)) in entry.w_gate.iter().zip(&entry.w_up).enumerate() {
            let activation =
                bf16::from_f32(eval_bf16_silu(project(gate)).to_f32() * project(up).to_f32());
            for (v, down) in output.iter_mut().zip(&entry.w_down) {
                *v += activation.to_f32() * bf16::from_f32(down[k]).to_f32();
            }
        }
    }
    Ok(output
        .into_iter()
        .map(|v| bf16::from_f32(v).to_f64())
        .collect())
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
