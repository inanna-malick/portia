//! Chordal residual audit & Kleisli `Seq` (`then` / `>>`) causal/provenance catamorphism (`lowering::chordal_audit`).

use crate::error::V2CompilerError;
use crate::ir::{Circuit, CircuitFrame, TriggerHandle};
use crate::lowering::tables::{CaptureRegistry, CaptureStageProvenance};
use crate::numerics::{dot_f64, l2_norm, silu_f64, StateMatrix};
use crate::solvers::clarabel_ternary::CursorPolarity;
use crate::wire::WireSlotEntryJson;
use portia_core::hylo::CollapsibleExt;
use portia_core::LayerIndex;
use std::collections::BTreeSet;

/// Honest chordal residual audit for a single compiled 2-slot entry over quantized `bf16` weights.
#[must_use]
pub fn min_positive_chordal_push_cosine(
    entry: &WireSlotEntryJson,
    polarities: &[CursorPolarity],
    on_cursor_pre_mlp: &StateMatrix,
    target_hat: &[f64],
    neutral_hat: Option<&[f64]>,
) -> f64 {
    let span = entry.slot_span();
    let d = entry.w_down.len();
    let dims_ok = entry.w_gate.len() == span
        && entry.w_up.len() == span
        && entry.w_gate.iter().chain(&entry.w_up).all(|r| r.len() == d)
        && entry.w_down.iter().all(|r| r.len() == span);
    if span == 0
        || d == 0
        || on_cursor_pre_mlp.hidden_dim() != d
        || target_hat.len() != d
        || polarities.len() != on_cursor_pre_mlp.nrows()
        || !dims_ok
    {
        return 0.0;
    }
    let gates: Vec<Vec<f64>> = entry
        .w_gate
        .iter()
        .map(|r| r.iter().map(|&v| half::bf16::from_f32(v).to_f64()).collect())
        .collect();
    let ups: Vec<Vec<f64>> = entry
        .w_up
        .iter()
        .map(|r| r.iter().map(|&v| half::bf16::from_f32(v).to_f64()).collect())
        .collect();
    let downs: Vec<Vec<f64>> = (0..span)
        .map(|s| {
            entry
                .w_down
                .iter()
                .map(|r| half::bf16::from_f32(r[s]).to_f64())
                .collect()
        })
        .collect();
    let t_norm = l2_norm(target_hat);
    if t_norm < 1e-12 {
        return 0.0;
    }
    let neutral = neutral_hat
        .map(|nh| (nh, l2_norm(nh)))
        .filter(|(nh, n)| nh.len() == d && *n > 1e-12);
    let pos = on_cursor_pre_mlp.quantize_bf16();
    let mut min_cos = f64::INFINITY;
    for (r, &pol) in polarities.iter().enumerate() {
        let x = pos.row(r);
        let mut delta = vec![0.0_f64; d];
        for s in 0..span {
            let act = silu_f64(dot_f64(&gates[s], x)) * dot_f64(&ups[s], x);
            for (di, &wd) in delta.iter_mut().zip(&downs[s]) {
                *di += act * wd;
            }
        }
        let dh_norm = l2_norm(&delta);
        let cos = if dh_norm <= 1e-12 {
            if pol == CursorPolarity::ZeroNeutral { 1.0 } else { 0.0 }
        } else {
            let cos_fork = dot_f64(&delta, target_hat) / (dh_norm * t_norm);
            match pol {
                CursorPolarity::PlusOne => cos_fork,
                CursorPolarity::MinusOne => -cos_fork,
                CursorPolarity::ZeroNeutral => match neutral {
                    Some((nh, n_norm)) => dot_f64(&delta, nh) / (dh_norm * n_norm),
                    None => 1.0 - cos_fork.abs(),
                },
            }
        };
        min_cos = min_cos.min(cos);
    }
    if min_cos.is_finite() { min_cos } else { 0.0 }
}

type LeafNode = (String, TriggerHandle, LayerIndex);

/// Catamorphism enforcing strict causal layer ordering and `AfterUpstreamStages` provenance on `Seq`.
pub(crate) fn verify_seq_causality_and_provenance(
    circuit: &Circuit,
    registry: &CaptureRegistry,
) -> Result<(), V2CompilerError> {
    let res: Result<Vec<LeafNode>, V2CompilerError> = circuit.collapse_frames(
        |frame: CircuitFrame<Result<Vec<LeafNode>, V2CompilerError>>| match frame {
            CircuitFrame::Wire(w) => {
                let l = w.host_mlp_layer();
                let name = w
                    .leaf_name
                    .clone()
                    .unwrap_or_else(|| format!("{}@L{}", w.trigger(), l));
                Ok(vec![(name, w.trigger(), l)])
            }
            CircuitFrame::Mounted { inner, .. } => inner,
            CircuitFrame::Scoped { segment, inner } => {
                let mut items = inner?;
                for item in &mut items {
                    item.0 = format!("{segment}/{}", item.0);
                }
                Ok(items)
            }
            CircuitFrame::Parallel(lhs, rhs)
            | CircuitFrame::Inhibit {
                high: lhs,
                low: rhs,
            } => {
                let mut l = lhs?;
                l.extend(rhs?);
                Ok(l)
            }
            CircuitFrame::Seq(upstream_res, downstream_res) => {
                let up = upstream_res?;
                let down = downstream_res?;
                for (u_name, _, u_layer) in &up {
                    for (d_name, _, d_layer) in &down {
                        if u_layer >= d_layer {
                            return Err(V2CompilerError::NonCausalSequentialOrder {
                                upstream_rule: u_name.clone(),
                                upstream: u_layer.get(),
                                downstream_rule: d_name.clone(),
                                downstream: d_layer.get(),
                            });
                        }
                    }
                }
                let up_layers: BTreeSet<LayerIndex> = up.iter().map(|&(_, _, l)| l).collect();
                for (d_name, d_trig, d_layer) in &down {
                    let cap = registry.resolve(*d_trig, *d_layer)?;
                    match &cap.stage_provenance {
                        CaptureStageProvenance::TrunkOnArrival => {
                            if let Some(&missing) = up_layers.iter().next() {
                                return Err(V2CompilerError::UnstagedSequentialCapture {
                                    downstream_rule: d_name.clone(),
                                    downstream_layer: d_layer.get(),
                                    missing_upstream_layer: missing.get(),
                                });
                            }
                        }
                        CaptureStageProvenance::AfterUpstreamStages { mounted_layers } => {
                            for &req_layer in &up_layers {
                                if !mounted_layers.contains(&req_layer) {
                                    return Err(V2CompilerError::UnstagedSequentialCapture {
                                        downstream_rule: d_name.clone(),
                                        downstream_layer: d_layer.get(),
                                        missing_upstream_layer: req_layer.get(),
                                    });
                                }
                            }
                        }
                    }
                }
                let mut combined = up;
                combined.extend(down);
                Ok(combined)
            }
        },
    );
    let _ = res?;
    Ok(())
}
