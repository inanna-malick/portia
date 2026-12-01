//! Differential native-channel attribution on paired, post-normalization MLP inputs.
use crate::discovery::DownstreamSwigluBlock;
use crate::error::V2CompilerError;
use crate::export_safetensors::compute_native_base_triplet_sha256;
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec, silu_f64, StateMatrix};
use crate::wire::HeadwindAudit;
use crate::wire::WireNativeMlpReplaceSpecJson;
use half::bf16;

#[derive(Debug)]
pub(crate) enum DampingFit {
    Native {
        replacement: WireNativeMlpReplaceSpecJson,
        audit: HeadwindAudit,
    },
    Conditional {
        counter_push: Vec<f64>,
        audit: HeadwindAudit,
    },
}

fn invalid(reason: impl Into<String>) -> V2CompilerError {
    V2CompilerError::InvalidConfig {
        context: "DampHeadwind",
        reason: reason.into(),
    }
}

struct Channel {
    id: usize,
    push: f64,
    projection: Vec<f64>,
    background: Vec<f64>,
}

pub(crate) fn fit_damping(
    native: &DownstreamSwigluBlock,
    failed: &StateMatrix,
    passed: &StateMatrix,
    background: &StateMatrix,
    wrong_minus_right: &[f64],
    max_channels: usize,
    epsilon_bg: f64,
) -> Result<DampingFit, V2CompilerError> {
    if !(2..=8).contains(&max_channels) || !epsilon_bg.is_finite() || epsilon_bg < 0.0 {
        return Err(invalid(
            "expected 2..=8 channels and a finite nonnegative background budget",
        ));
    }
    if failed.nrows() == 0
        || failed.nrows() != passed.nrows()
        || background.nrows() == 0
        || [failed, passed, background]
            .iter()
            .any(|m| m.hidden_dim() != native.hidden_dim)
        || wrong_minus_right.len() != native.hidden_dim
    {
        return Err(invalid(
            "expected aligned failed/passed twins and background controls in the native MLP width",
        ));
    }
    let axis = normalize_unit_vec(wrong_minus_right)
        .ok_or_else(|| invalid("unusable false-alarm direction"))?;
    let d = native.hidden_dim;
    let mut candidates = Vec::new();
    for j in 0..native.intermediate_size {
        let activation =
            |x: &[f64]| silu_f64(dot_f64(native.w_gate.row(j), x)) * dot_f64(native.w_up.row(j), x);
        let diff = (0..failed.nrows())
            .map(|i| activation(failed.row(i)) - activation(passed.row(i)))
            .sum::<f64>()
            / failed.nrows() as f64;
        let column = native.w_down_cols.row(j);
        let alignment = dot_f64(column, &axis);
        let push = diff * alignment;
        if !push.is_finite() {
            return Err(invalid("nonfinite native differential attribution"));
        }
        if push <= 0.0 {
            continue;
        }

        // Use the deployed bf16 projection delta for the collateral calculation.
        let projection = column
            .iter()
            .zip(&axis)
            .map(|(&w, &u)| {
                let base = bf16::from_f64(w).to_f64();
                bf16::from_f64(base - alignment * u).to_f64() - base
            })
            .collect::<Vec<_>>();
        if !projection.iter().all(|v| v.is_finite()) {
            return Err(invalid("nonfinite deployed projection"));
        }
        let projected_push = -diff * dot_f64(&projection, &axis);
        if projected_push <= 0.0 {
            continue;
        }
        let bg = (0..background.nrows())
            .map(|i| activation(background.row(i)))
            .collect();
        candidates.push(Channel {
            id: j,
            push: projected_push,
            projection,
            background: bg,
        });
    }
    candidates.sort_by(|a, b| b.push.total_cmp(&a.push).then_with(|| a.id.cmp(&b.id)));
    if candidates.len() < 2 {
        return Err(invalid(
            "fewer than two channels contribute a positive false-alarm push",
        ));
    }

    let mut drift = vec![vec![0.0; d]; background.nrows()];
    let mut selected = Vec::new();
    for candidate in &candidates {
        let norm = l2_norm(&candidate.projection);
        if candidate
            .background
            .iter()
            .any(|a| !a.is_finite() || a.abs() > epsilon_bg || a.abs() * norm > epsilon_bg)
        {
            continue;
        }
        let within = drift.iter().zip(&candidate.background).all(|(sum, &a)| {
            sum.iter()
                .zip(&candidate.projection)
                .map(|(&s, &p)| (s + a * p).powi(2))
                .sum::<f64>()
                .sqrt()
                <= epsilon_bg
        });
        if within {
            for (sum, &a) in drift.iter_mut().zip(&candidate.background) {
                for (s, p) in sum.iter_mut().zip(&candidate.projection) {
                    *s += a * p;
                }
            }
            selected.push(candidate);
            if selected.len() == max_channels {
                break;
            }
        }
    }
    if selected.len() < 2 {
        let push: f64 = candidates.iter().take(max_channels).map(|c| c.push).sum();
        return Ok(DampingFit::Conditional {
            counter_push: axis.iter().map(|v| -push * v).collect(),
            audit: HeadwindAudit {
                layer: native.layer_idx,
                channels: candidates.iter().take(max_channels).map(|c| c.id).collect(),
                twin_count: failed.nrows(),
                background_count: background.nrows(),
                differential_push: push,
                max_background_l2: 0.,
                epsilon_bg,
                native_projection: false,
            },
        });
    }

    selected.sort_by_key(|c| c.id);
    let ids: Vec<_> = selected.iter().map(|c| c.id).collect();
    let rows = |m: &StateMatrix| ids.iter().map(|&i| m.row(i).to_vec()).collect::<Vec<_>>();
    let gate = rows(&native.w_gate);
    let up = rows(&native.w_up);
    let down = rows(&native.w_down_cols);
    let hash = compute_native_base_triplet_sha256(native.layer_idx, &ids, d, &gate, &up, &down)
        .map_err(|e| invalid(e.to_string()))?;
    let mut down_cols = Vec::with_capacity(d * ids.len());
    for r in 0..d {
        for (c, base) in selected.iter().zip(&down) {
            down_cols.push((bf16::from_f64(base[r]).to_f64() + c.projection[r]) as f32);
        }
    }
    let flatten = |rows: Vec<Vec<f64>>| rows.into_iter().flatten().map(|v| v as f32).collect();
    let replacement = WireNativeMlpReplaceSpecJson {
        layer_index: native.layer_idx,
        slot_indices: ids.clone(),
        gate_rows: flatten(gate),
        up_rows: flatten(up),
        down_cols,
        expected_base_triplet_sha256: hash,
    };
    let audit = HeadwindAudit {
        layer: native.layer_idx,
        channels: ids,
        twin_count: failed.nrows(),
        background_count: background.nrows(),
        differential_push: selected.iter().map(|c| c.push).sum(),
        native_projection: true,
        max_background_l2: drift.iter().map(|v| l2_norm(v)).fold(0., f64::max),
        epsilon_bg,
    };
    Ok(DampingFit::Native { replacement, audit })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Locus, Organ};
    use crate::lowering::{compile_circuit, CaptureRegistry, LocusCapture, ModelGeometryTables};
    use portia_core::LayerIndex;

    fn matrix(rows: &[[f64; 4]]) -> StateMatrix {
        StateMatrix::from_rows(
            "headwind",
            &rows.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
        )
        .unwrap()
    }
    #[test]
    fn native_projection_uses_no_spare_and_leaves_the_background_unchanged() {
        let fail = matrix(&[[1., 0., 0., 0.], [2., 0., 0., 0.]]);
        let pass = matrix(&[[0., 1., 0., 0.], [0., 2., 0., 0.]]);
        let bg = matrix(&[[0., 0., 1., 0.]]);
        let native = DownstreamSwigluBlock::try_new(
            2,
            vec![1.; 4],
            matrix(&[[1., 0., 0., 0.], [2., 0., 0., 0.], [0., 0., 1., 0.]]),
            matrix(&[[1., 0., 0., 0.], [1., 0., 0., 0.], [0., 0., 1., 0.]]),
            matrix(&[[1., 1., 0., 0.], [1., 2., 0., 0.], [0., 0., 1., 0.]]),
        )
        .unwrap();
        let failed = Locus::new();
        let passed = Locus::new();
        let layer = LayerIndex::new(2);
        let circuit = failed.drives(Organ::DampHeadwind {
            layer,
            passed_twin: passed,
            wrong_minus_right: vec![1., 0., 0., 0.],
            max_channels: 2,
            epsilon_bg: 0.01,
        });
        let mut captures = CaptureRegistry::new();
        for (locus, rows) in [(failed, &fail), (passed, &pass)] {
            captures.bind_locus(
                locus,
                LocusCapture::new(
                    layer,
                    rows.clone(),
                    rows.clone(),
                    bg.clone(),
                    Default::default(),
                ),
            );
        }
        let mut geometry = ModelGeometryTables {
            model_id: "Qwen/Qwen3-0.6B-Base".into(),
            base_intermediate_size: 3,
            widened_slot_capacity: 0,
            ..Default::default()
        };
        geometry.downstream_mlps.insert(2, native.clone());
        let out = compile_circuit(&circuit, &captures, &geometry).unwrap();
        let edit = &out.manifest.native_slot_replacements[0];
        assert_eq!(edit.slot_indices, [0, 1]);
        assert_eq!(edit.down_cols, [0., 0., 1., 2., 0., 0., 0., 0.]);
        assert_eq!(edit.expected_base_triplet_sha256.len(), 64);
        let rcpt = out.manifest.bisimulation_receipt.as_ref().unwrap();
        assert!(rcpt.bisimulation_holds());
        assert_eq!(rcpt.headwind_audits[0].max_background_l2, 0.);
        assert_eq!(out.allocated[0].rel_slot_lo, out.allocated[0].rel_slot_hi);
        let busy = fit_damping(&native, &fail, &pass, &fail, &[1., 0., 0., 0.], 2, 0.01).unwrap();
        assert!(matches!(busy,DampingFit::Conditional{ counter_push, .. } if counter_push[0]<0.));
    }
}
