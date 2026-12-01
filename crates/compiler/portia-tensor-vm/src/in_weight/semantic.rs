//! Independent BF16 readback of the four native control directions returned by
//! the fitter. Inputs are physical post-input-RMSNorm rows at the receiver.
use super::{invalid, RegisterControls};
use crate::TensorVmError;
use half::bf16;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

pub struct SemanticControlEvidence<'a> {
    pub hidden: usize,
    /// Row-major [N,H], [N,4], [rank,H]. Frame and activations are independent inputs.
    pub activations: &'a [f32],
    pub targets: &'a [f32],
    pub frame: &'a [f32],
    pub twin_ids: &'a [i64],
    pub fit_indices: &'a [usize],
    pub guard_indices: &'a [usize],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SemanticFoldMargins {
    pub pairs: usize,
    pub write_min: f32,
    pub read_min: f32,
    pub latch_max_error: f32,
    pub rail_min: f32,
    pub rail_max: f32,
}

pub struct VerifiedSemanticControls {
    pub controls: RegisterControls,
    pub control_sha256: String,
    pub fit: SemanticFoldMargins,
    pub guard: Option<SemanticFoldMargins>,
}

fn quant(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Canonical BF16 little-endian rows, in write/latch/read/rail order.
pub fn control_sha256(values: &[f32]) -> String {
    let mut sha = Sha256::new();
    for &v in values {
        sha.update(bf16::from_f32(v).to_le_bytes());
    }
    format!("{:x}", sha.finalize())
}

pub fn certify_semantic_controls(
    candidate: &[f32],
    e: SemanticControlEvidence<'_>,
) -> Result<VerifiedSemanticControls, TensorVmError> {
    let h = e.hidden;
    let n = e.twin_ids.len();
    if h == 0
        || n == 0
        || h.checked_mul(4) != Some(candidate.len())
        || h.checked_mul(n) != Some(e.activations.len())
        || n.checked_mul(4) != Some(e.targets.len())
        || e.frame.is_empty()
        || !e.frame.len().is_multiple_of(h)
        || e.frame.len() / h > h
        || e.fit_indices.is_empty()
        || candidate
            .iter()
            .chain(e.activations)
            .chain(e.frame)
            .chain(e.targets)
            .any(|v| !v.is_finite())
    {
        return Err(invalid(
            "invalid semantic control shape or physical coefficient",
        ));
    }
    for (i, d) in e.frame.chunks_exact(h).enumerate() {
        for (j, p) in e.frame.chunks_exact(h).take(i + 1).enumerate() {
            if (dot(d, p) - f32::from(i == j)).abs() > 2e-4 {
                return Err(invalid("nonorthonormal semantic control frame"));
            }
        }
    }
    // Quantization can bend a reader very slightly away from its fitted
    // subspace. A materially unrelated reader cannot borrow this frame's proof.
    let rows: Vec<_> = candidate.iter().map(|&x| quant(x)).collect();
    if rows.iter().any(|x| !x.is_finite()) {
        return Err(invalid("non-finite quantized physical reader"));
    }
    for w in rows.chunks_exact(h) {
        let mut remainder = w.to_vec();
        for axis in e.frame.chunks_exact(h) {
            let length = dot(w, axis);
            for (v, a) in remainder.iter_mut().zip(axis) {
                *v -= length * a;
            }
        }
        if dot(&remainder, &remainder).sqrt() > 0.01 * dot(w, w).sqrt() + 1e-6 {
            return Err(invalid("semantic control escapes the fitted frame"));
        }
    }
    let mut seen_rows = BTreeSet::new();
    let mut seen_pairs = BTreeSet::new();
    let mut measure = |indices: &[usize]| -> Result<SemanticFoldMargins, TensorVmError> {
        let mut pairs = BTreeMap::<i64, Vec<usize>>::new();
        let mut sides = [[false; 2]; 3];
        let mut limits = SemanticFoldMargins {
            pairs: 0,
            write_min: f32::INFINITY,
            read_min: f32::INFINITY,
            rail_min: f32::INFINITY,
            rail_max: f32::NEG_INFINITY,
            latch_max_error: 0.,
        };
        for &idx in indices {
            if idx >= n || !seen_rows.insert(idx) {
                return Err(invalid("semantic evidence row reused or out of range"));
            }
            pairs.entry(e.twin_ids[idx]).or_default().push(idx);
            let x: Vec<_> = e.activations[idx * h..(idx + 1) * h]
                .iter()
                .map(|&x| quant(x))
                .collect();
            let y = &e.targets[idx * 4..idx * 4 + 4];
            if y[0].abs() != 1.
                || y[2].abs() != 1.
                || y[3] != 1.
                || (y[0] > 0. && y[1].abs() != 1.)
                || (y[0] < 0. && y[1] != 0.)
            {
                return Err(invalid("invalid write/latch/read/rail native targets"));
            }
            let projected: Vec<_> = rows.chunks_exact(h).map(|w| quant(dot(w, &x))).collect();
            if projected.iter().any(|x| !x.is_finite()) {
                return Err(invalid("non-finite physical semantic projection"));
            }
            limits.write_min = limits.write_min.min(projected[0] * y[0]);
            limits.read_min = limits.read_min.min(projected[2] * y[2]);
            limits.rail_min = limits.rail_min.min(projected[3]);
            limits.rail_max = limits.rail_max.max(projected[3]);
            for ix in 0..3 {
                if y[ix] != 0. {
                    sides[ix][usize::from(y[ix] > 0.)] = true;
                }
            }
            if y[0] > 0. {
                limits.latch_max_error = limits.latch_max_error.max((projected[1] - y[1]).abs());
            }
        }
        for (pair, arms) in pairs {
            if arms.len() != 2
                || !seen_pairs.insert(pair)
                || e.targets[4 * arms[0]..4 * arms[0] + 3]
                    == e.targets[4 * arms[1]..4 * arms[1] + 3]
            {
                return Err(invalid(
                    "semantic twin control lacks two distinct arms in one fold",
                ));
            }
            limits.pairs += 1;
        }
        if sides.iter().any(|s| s != &[true, true])
            || limits.write_min < 1.
            || limits.read_min < 1.
            || limits.latch_max_error > 0.05
            || limits.rail_min < 0.25
            || limits.rail_max > 4.
        {
            return Err(invalid(
                "insufficient signed physical controls or BF16 margins",
            ));
        }
        Ok(limits)
    };
    let fit = measure(e.fit_indices)?;
    let guard = if e.guard_indices.is_empty() {
        None
    } else {
        Some(measure(e.guard_indices)?)
    };
    let controls = RegisterControls {
        write: rows[..h].to_vec(),
        latch: rows[h..2 * h].to_vec(),
        read: rows[2 * h..3 * h].to_vec(),
        rail: rows[3 * h..].to_vec(),
    };
    for &i in e.fit_indices.iter().chain(e.guard_indices) {
        let x: Vec<_> = e.activations[i * h..(i + 1) * h]
            .iter()
            .copied()
            .map(quant)
            .collect();
        controls.verify_deployed_read_gate(&x, e.targets[4 * i + 2] > 0.)?;
    }
    Ok(VerifiedSemanticControls {
        control_sha256: control_sha256(candidate),
        controls,
        fit,
        guard,
    })
}
