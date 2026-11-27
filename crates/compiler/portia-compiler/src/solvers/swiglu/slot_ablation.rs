//! Joint native-width MLP slot dormancy ranking & ablation feasibility certificate
//! (`solvers::swiglu::slot_ablation`).

use crate::discovery::DownstreamSwigluBlock;
use crate::error::V2CompilerError;
use crate::numerics::{dot_f64, l2_norm, silu_f64, StateMatrix};
use serde::{Deserialize, Serialize};

/// Certificate recording joint ablation collateral of a candidate native MLP slot set across
/// calibration and `pos = 0` guard states.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NativeSlotAblationCertificate {
    pub layer_idx: usize,
    pub candidate_slot_indices: Vec<usize>,
    pub per_slot_max_write_l2: Vec<f64>,
    pub joint_ablation_max_delta_l2: f64,
    pub joint_ablation_rms_ratio: f64,
    pub max_allowed_delta_l2: f64,
    pub feasible_for_native_replace: bool,
}

/// Rank all `intermediate_size` native slots in `block` by empirical contribution `||c_j SiLU(g_j·x)(u_j·x)||_2`
/// across `calibration_states` (including `pos = 0`) and evaluate the **joint** ablation delta of the
/// quietest `num_slots` candidates.
pub fn certify_native_slot_ablation(
    block: &DownstreamSwigluBlock,
    calibration_states: &StateMatrix,
    num_slots: usize,
    max_allowed_delta_l2: f64,
) -> Result<NativeSlotAblationCertificate, V2CompilerError> {
    let d = block.hidden_dim;
    if calibration_states.hidden_dim() != d {
        return Err(V2CompilerError::DimensionMismatch {
            context: "certify_native_slot_ablation",
            expected: d,
            actual: calibration_states.hidden_dim(),
        });
    }
    let m = block.intermediate_size;
    if num_slots == 0 || num_slots > m {
        return Err(V2CompilerError::InvalidConfig {
            context: "certify_native_slot_ablation",
            reason: format!("num_slots ({num_slots}) must be in 1..={m}"),
        });
    }
    if !max_allowed_delta_l2.is_finite() || max_allowed_delta_l2 < 0.0 {
        return Err(V2CompilerError::InvalidConfig {
            context: "certify_native_slot_ablation",
            reason: format!(
                "max_allowed_delta_l2 ({max_allowed_delta_l2}) must be finite and >= 0.0"
            ),
        });
    }

    let n_rows = calibration_states.nrows();
    let col_norms: Vec<f64> = (0..m)
        .map(|j| l2_norm(block.w_down_cols.row(j)))
        .collect();

    // Row-major `[n_rows, m]` post-SwiGLU scalar activations `a_{r, j} = SiLU(g_j · x_r) * (u_j · x_r)`
    // paired with worst-case single-slot write L2 `max_r (|a_{r, j}| * ||c_j||_2)`.
    let mut acts = vec![0.0_f64; n_rows * m];
    let mut slot_worst_write = vec![0.0_f64; m];
    for r in 0..n_rows {
        let xr = calibration_states.row(r);
        let row_acts = &mut acts[r * m..(r + 1) * m];
        for j in 0..m {
            let act_rj = silu_f64(dot_f64(block.w_gate.row(j), xr)) * dot_f64(block.w_up.row(j), xr);
            row_acts[j] = act_rj;
            let write_l2 = act_rj.abs() * col_norms[j];
            if write_l2 > slot_worst_write[j] {
                slot_worst_write[j] = write_l2;
            }
        }
    }

    let mut ranked: Vec<(usize, f64)> = slot_worst_write.into_iter().enumerate().collect();
    ranked.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let mut candidate_slot_indices = Vec::with_capacity(num_slots);
    let mut per_slot_max_write_l2 = Vec::with_capacity(num_slots);
    for &(slot_idx, max_w) in ranked.iter().take(num_slots) {
        candidate_slot_indices.push(slot_idx);
        per_slot_max_write_l2.push(max_w);
    }

    let mut joint_ablation_max_delta_l2 = 0.0_f64;
    let mut sum_delta_sq = 0.0_f64;
    let mut sum_full_sq = 0.0_f64;
    let mut sum_state_sq = 0.0_f64;
    let mut delta_vec = vec![0.0_f64; d];
    let mut full_vec = vec![0.0_f64; d];

    for r in 0..n_rows {
        let row_acts = &acts[r * m..(r + 1) * m];
        delta_vec.fill(0.0);
        for &j in &candidate_slot_indices {
            let a = row_acts[j];
            if a != 0.0 {
                let cj = block.w_down_cols.row(j);
                for (dst, &cv) in delta_vec.iter_mut().zip(cj.iter()) {
                    *dst += a * cv;
                }
            }
        }
        full_vec.fill(0.0);
        for (j, &a) in row_acts.iter().enumerate() {
            if a != 0.0 {
                let cj = block.w_down_cols.row(j);
                for (dst, &cv) in full_vec.iter_mut().zip(cj.iter()) {
                    *dst += a * cv;
                }
            }
        }

        let delta_l2 = l2_norm(&delta_vec);
        let full_l2 = l2_norm(&full_vec);
        let state_l2 = l2_norm(calibration_states.row(r));
        joint_ablation_max_delta_l2 = joint_ablation_max_delta_l2.max(delta_l2);
        sum_delta_sq += delta_l2 * delta_l2;
        sum_full_sq += full_l2 * full_l2;
        sum_state_sq += state_l2 * state_l2;
    }

    let inv_n = 1.0 / (n_rows as f64);
    let rms_delta = (sum_delta_sq * inv_n).sqrt();
    let rms_full = (sum_full_sq * inv_n).sqrt();
    let rms_state = (sum_state_sq * inv_n).sqrt();
    let joint_ablation_rms_ratio = if rms_delta <= 1e-15 {
        0.0
    } else if rms_full > 1e-15 {
        rms_delta / rms_full
    } else {
        rms_delta / rms_state.max(1e-15)
    };
    let feasible_for_native_replace = joint_ablation_max_delta_l2 <= max_allowed_delta_l2;

    Ok(NativeSlotAblationCertificate {
        layer_idx: block.layer_idx,
        candidate_slot_indices,
        per_slot_max_write_l2,
        joint_ablation_max_delta_l2,
        joint_ablation_rms_ratio,
        max_allowed_delta_l2,
        feasible_for_native_replace,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_slot_ablation_demotes_pos0_spiker_and_gates_coherent_joint_delta() {
        let d = 4;
        // 4 native slots:
        // - slot 0: active on t > 0 (x = [1, 0, 0, 0]) -> high write
        // - slot 1: silent on t > 0, spikes on pos = 0 (x = [0, 10, 0, 0]) -> demoted!
        // - slots 2 & 3: coherently emit +0.08 * e_2 on [0, 0, 1, 0] -> individually 0.08, jointly 0.16!
        let w_gate = StateMatrix::from_rows(
            "wg",
            &[
                vec![4.0, 0.0, 0.0, 0.0],
                vec![0.0, 4.0, 0.0, 0.0],
                vec![0.0, 0.0, 4.0, 0.0],
                vec![0.0, 0.0, 4.0, 0.0],
            ],
        )
        .expect("wg");
        let s4 = silu_f64(4.0);
        let w_up = StateMatrix::from_rows(
            "wu",
            &[
                vec![2.0 / s4, 0.0, 0.0, 0.0],
                vec![0.0, 0.5 / s4, 0.0, 0.0],
                vec![0.0, 0.0, 0.08 / s4, 0.0],
                vec![0.0, 0.0, 0.08 / s4, 0.0],
            ],
        )
        .expect("wu");
        let w_down_cols = StateMatrix::from_rows(
            "wd",
            &[
                vec![1.0, 0.0, 0.0, 0.0],
                vec![0.0, 1.0, 0.0, 0.0],
                vec![0.0, 0.0, 1.0, 0.0],
                vec![0.0, 0.0, 1.0, 0.0],
            ],
        )
        .expect("wd");
        let block = DownstreamSwigluBlock::try_new(22, vec![1.0; d], w_gate, w_up, w_down_cols)
            .expect("block");

        let cal = StateMatrix::from_rows(
            "cal",
            &[
                vec![0.0, 10.0, 0.0, 0.0], // pos = 0 spike!
                vec![1.0, 0.0, 1.0, 0.0],
            ],
        )
        .expect("cal");

        // Tight threshold 0.12: each quiet slot (2, 3) is 0.08 <= 0.12, but joint delta is 0.16 > 0.12 -> false!
        let cert_fail = certify_native_slot_ablation(&block, &cal, 2, 0.12).expect("cert_fail");
        assert_eq!(cert_fail.candidate_slot_indices, vec![2, 3]);
        assert!(!cert_fail.candidate_slot_indices.contains(&1));
        assert!(cert_fail.per_slot_max_write_l2.iter().all(|&w| w <= 0.09));
        assert!((cert_fail.joint_ablation_max_delta_l2 - 0.16).abs() < 1e-6);
        assert!(!cert_fail.feasible_for_native_replace);

        // Relaxed threshold 0.20 -> true!
        let cert_pass = certify_native_slot_ablation(&block, &cal, 2, 0.20).expect("cert_pass");
        assert_eq!(cert_pass.candidate_slot_indices, vec![2, 3]);
        assert!(cert_pass.feasible_for_native_replace);
    }
}
