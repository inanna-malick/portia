//! Intra-Phase 1-Token Kronecker Cursor Diodes for the 9-Bank Phase-Multiplexed `ASID` MMU.
//!
//! Host phase switching (`Prefill:Schema`, `Prefill:User`, `Prefill:ToolObs`, `ThinkingStance`,
//! `OrientTrunk`, `ModePlan:<Mode>`, `ModePayload:<Mode>`) guarantees **zero cross-phase firing**
//! because inactive banks are physically
//! unmounted from `[base_M .. base_M + 2)`. Within an active mounted phase bank, however, a read
//! selector (`W_Q` rotation + distractor head gate closing) or write tag should fire **only** on its
//! syntactic cursor token (e.g., `FOREIGN KEY (c_` inside `<schema>`, `.c_` inside `ModePayload:Read`,
//! or value digits inside `Prefill:ToolObs`) so SQL keywords (`SELECT`, `SUM`, `JOIN`) and `\n`
//! coat-hooks run completely unperturbed (`silu(w_gate · x_off) < 1e-3`).

use crate::error::V2CompilerError;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{l2_norm, quantize_slice_bf16_f64, silu_f64, slice_to_bf16_vec, StateMatrix};
use crate::solvers::conic::qp::solve_conic_linear_vector;
use crate::solvers::V2SolverConfig;
use crate::wire::CompiledSlotBf16;

/// Intra-phase positive cursor vs. intra-phase non-cursor pre-MLP captures for a single mounted bank.
#[derive(Debug, Clone)]
pub struct IntraPhaseCursorCapture {
    pub on_cursor_pre_mlp: StateMatrix,
    pub off_cursor_pre_mlp: StateMatrix,
}

/// Verified `bf16` gate & leakage diagnostics for a single compiled intra-phase cursor slot.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledIntraPhaseCursorSlot {
    pub slot: CompiledSlotBf16,
    pub min_pos_gate_bf16: f64,
    pub max_neg_gate_bf16: f64,
    pub max_neg_leak_l2: f64,
    pub min_pos_chordal_cosine: f64,
}

/// Compile a single 1-slot intra-phase Kronecker cursor SwiGLU diode in `Clarabel` (`conic_qp`),
/// verifying post-`bf16` quantization separation across `capture.on_cursor_pre_mlp` vs
/// `capture.off_cursor_pre_mlp`.
#[allow(clippy::too_many_arguments)]
pub fn compile_intra_phase_cursor_slot(
    rule_name: &str,
    slot_offset: usize,
    capture: &IntraPhaseCursorCapture,
    mean_residual_norm: f64,
    unit_submerged_dir: &[f64],
    impulse_scale: f64,
    q_preserve_gate: Option<&OrthonormalSubspace>,
    solver_cfg: &V2SolverConfig,
) -> Result<CompiledIntraPhaseCursorSlot, V2CompilerError> {
    let on_bf16 = capture.on_cursor_pre_mlp.quantize_bf16();
    let off_bf16 = capture.off_cursor_pre_mlp.quantize_bf16();
    let n_on = on_bf16.nrows();

    let gate_targets = vec![solver_cfg.g_pos_target; n_on];
    let gate_bands = vec![solver_cfg.g_pos_band; n_on];
    let neg_bound = solver_cfg.g_neg_ceiling - solver_cfg.bf16_neg_pad;
    let wg_f64 = solve_conic_linear_vector(
        rule_name,
        &on_bf16,
        &gate_targets,
        &gate_bands,
        Some((&off_bf16, neg_bound)),
        q_preserve_gate,
        solver_cfg,
    )?;
    let wg_q = quantize_slice_bf16_f64(&wg_f64);

    let gp = on_bf16.matvec(&wg_q)?;
    let gn = off_bf16.matvec(&wg_q)?;
    let min_gp = gp.iter().copied().fold(f64::INFINITY, f64::min);
    let max_gn = gn.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let req_min_pos = (solver_cfg.g_pos_target - solver_cfg.g_pos_band - 0.25).max(0.5);
    if min_gp < req_min_pos || max_gn > solver_cfg.g_neg_ceiling + 1e-3 {
        return Err(V2CompilerError::InfeasibleDiode {
            rule: rule_name.to_string(),
            status: "intra-phase post-bf16 gate verification failed".to_string(),
            min_pos_gate_bf16: min_gp,
            req_min_pos,
            max_neg_gate_bf16: max_gn,
            req_max_neg: solver_cfg.g_neg_ceiling,
        });
    }

    let target_mag = impulse_scale * mean_residual_norm;
    let target_up = target_mag / silu_f64(solver_cfg.g_pos_target).max(0.25);
    let up_targets = vec![target_up; n_on];
    let up_bands = vec![(0.10 * target_up.abs()).max(0.08); n_on];
    let wu_f64 = solve_conic_linear_vector(
        &format!("{rule_name}:up"),
        &on_bf16,
        &up_targets,
        &up_bands,
        None,
        None,
        solver_cfg,
    )?;

    let slot = CompiledSlotBf16 {
        slot_offset,
        w_gate: slice_to_bf16_vec(&wg_f64),
        w_up: slice_to_bf16_vec(&wu_f64),
        w_down: slice_to_bf16_vec(unit_submerged_dir),
    };
    let wd_norm = l2_norm(unit_submerged_dir);
    let mut max_leak = 0.0_f64;
    for r in 0..off_bf16.nrows() {
        let (_, act) = slot.eval_gate_and_act(off_bf16.row(r));
        max_leak = max_leak.max(act.abs() * wd_norm);
    }
    let dir = unit_submerged_dir;
    let min_pos_chordal_cosine =
        crate::phase_mmu::intra_phase_min_positive_chordal_cosine(&slot, &on_bf16, dir);
    Ok(CompiledIntraPhaseCursorSlot {
        slot,
        min_pos_gate_bf16: min_gp,
        max_neg_gate_bf16: max_gn,
        max_neg_leak_l2: max_leak,
        min_pos_chordal_cosine,
    })
}
