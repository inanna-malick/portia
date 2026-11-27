//! Adversarial integration & property-testing suite for Brick `2B2`:
//! - Universal Conic Carrier SOCP (`solve_universal_conic_carrier`): planted `pos = 0` negative-cosine
//!   fixture (`||x_0|| = 484` vs `||x_{t>0}|| = 123`, `cos = -0.44`), `0 ∈ conv(P_{Q^\perp} X)` hull
//!   infeasibility, and Farey `255^2 - 254*256 = 1` `1`-ULP `bf16` margin collapse failing closed
//!   with `V2CompilerError::CarrierInfeasible` (zero calibration-mean fallback).
//! - Exact deployed `bf16` `SwiGLU` column evaluation (`eval_deployed_bf16_swiglu_column` &
//!   `ExactBf16ZeroConfig`): `SiLU(-97.0)` nonzero `-2^-133` subnormal leak vs `SiLU(-98.0)` and
//!   `SiLU(-100.0)` exact `-0.0` across all `(gate, up, down)` columns and wide `bf16` dynamic ranges.
//! - Native MLP slot dormancy ranking & **joint** multi-slot ablation (`certify_native_slot_ablation`):
//!   `pos = 0` spike trap demotion and constructive-interference joint failure vs marginal pass.
//! - `Qwen/Qwen3-*` `vocab_patches` (`< 151_936` allowed, protected FIM `151659..=151664` rejected)
//!   and `phase_mmu::dc_slots` SQL v3 non-regression.

use half::bf16;
use portia_compiler::discovery::gqa_bus::GqaPointerLayer;
use portia_compiler::discovery::DownstreamSwigluBlock;
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::{
    dot_f64, l2_norm, normalize_unit_vec, silu_f64, slice_to_bf16_vec, StateMatrix,
};
use portia_compiler::phase_mmu::{
    compile_dc_carrier_phase_slot, compile_seven_bank_phase_asid_mmu, PhaseMmuCompileConfig,
};
use portia_compiler::solvers::conic::carrier::{
    eval_deployed_bf16_swiglu_column, solve_universal_conic_carrier, ExactBf16ZeroConfig,
    DEFAULT_EXACT_BF16_ZERO_GATE_CEILING,
};
use portia_compiler::solvers::swiglu::slot_ablation::certify_native_slot_ablation;
use portia_compiler::wire::{
    WireCartridgeHeader, WireCartridgeManifestJson, WireSlotEntryJson, WireVocabChannelPatchJson,
};
use portia_compiler::{V2CompilerError, QWEN3_VOCAB_SIZE};
use portia_core::LayerIndex;
use proptest::prelude::*;
use std::collections::BTreeMap;
use std::path::Path;

// -----------------------------------------------------------------------------
// Independent Reference Oracles & Adversarial Fixtures (`tests/` ONLY)
// -----------------------------------------------------------------------------

/// Planted `pos = 0` negative-cosine fixture (`||x_0||_2 = 484`, `||x_{t>0}||_2 = 123`,
/// `cos(x_0, mean(x_{t>0})) = -0.44`) with rank-4 protected subspace `Q_prot` (`0..4`),
/// adversarial poison inside `span(Q_prot)`, and held-out `guard_states`.
fn neg_cos_pos0_case(
    d: usize,
    inject_protected_poison: bool,
) -> (StateMatrix, StateMatrix, StateMatrix, OrthonormalSubspace) {
    assert!(d >= 24, "neg_cos_pos0_case requires d >= 24");
    let mut prot_rows = vec![vec![0.0; d]; 4];
    for (i, row) in prot_rows.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let q_prot = OrthonormalSubspace::from_row_space_svd(
        "q_prot_4",
        &StateMatrix::from_rows("prot", &prot_rows).expect("prot matrix"),
        1e-8,
        4,
    )
    .expect("q_prot svd");

    // `t > 0` calibration rows: exact L2 norm `123.0` in `Q_prot^\perp` with symmetric transverse
    // pairs so `mean(x_{t>0})` aligns strictly with `+e_4`.
    let alpha = 0.04_f64;
    let (ca, sa) = (alpha.cos(), alpha.sin());
    let mut fit_rows = Vec::with_capacity(64);
    for r in 0..64 {
        let mut x = vec![0.0; d];
        let sign = if r % 2 == 0 { 1.0 } else { -1.0 };
        let orth_col = 6 + ((r / 2) % 8);
        x[4] = 123.0 * ca;
        x[orth_col] = 123.0 * sign * sa;
        if inject_protected_poison {
            x[0] = -260.0;
            x[2] = 190.0;
        }
        fit_rows.push(x);
    }

    // `pos = 0` states: exact L2 norm `484.0` in `Q_prot^\perp` with `cos(x_0, e_4) == -0.44`.
    let transverse_sin = (1.0 - (-0.44_f64).powi(2)).sqrt();
    let mut pos0_rows = Vec::with_capacity(4);
    for r in 0..4 {
        let mut x = vec![0.0; d];
        let sign = if r % 2 == 0 { 1.0 } else { -1.0 };
        let beta: f64 = if r == 0 { 0.0 } else { 0.02 };
        x[4] = 484.0 * (-0.44);
        x[5] = 484.0 * transverse_sin * beta.cos();
        x[14 + (r / 2)] = 484.0 * transverse_sin * sign * beta.sin();
        if inject_protected_poison {
            x[0] = 310.0;
            x[1] = -220.0;
        }
        pos0_rows.push(x);
    }

    // Held-out guard rows inside the positive conic wedge spanned by `pos = 0` and `fit`.
    let mut guard_rows = Vec::with_capacity(6);
    for r in 0..6 {
        let t = (r as f64 + 1.0) / 7.0;
        let mut g = vec![0.0; d];
        for j in 4..d {
            g[j] = (1.0 - t) * pos0_rows[r % 4][j] + t * fit_rows[r][j];
        }
        if inject_protected_poison {
            g[3] = 400.0 * (if r % 2 == 0 { 1.0 } else { -1.0 });
        }
        guard_rows.push(g);
    }

    (
        StateMatrix::from_rows("pos0", &pos0_rows).expect("pos0"),
        StateMatrix::from_rows("fit", &fit_rows).expect("fit"),
        StateMatrix::from_rows("guard", &guard_rows).expect("guard"),
        q_prot,
    )
}

/// Planted `0 ∈ int(conv(P_{Q^\perp}(X_0 ∪ X_fit)))` fixture with a strong decoy carrier `+450 * e_0`
/// strictly inside `span(Q_prot)` so forgetting `Q_prot^T u = 0` would falsely report `rho = +450`.
fn hull_zero_case(d: usize) -> (StateMatrix, StateMatrix, OrthonormalSubspace) {
    assert!(d >= 8, "hull_zero_case requires d >= 8");
    let mut prot_rows = vec![vec![0.0; d]; 2];
    prot_rows[0][0] = 1.0;
    prot_rows[1][1] = 1.0;
    let q_prot = OrthonormalSubspace::from_row_space_svd(
        "q_prot_2",
        &StateMatrix::from_rows("prot", &prot_rows).expect("prot"),
        1e-8,
        2,
    )
    .expect("q_prot");

    let mut x_pos0 = vec![0.0; d];
    x_pos0[0] = 450.0; // Decoy inside Q_prot
    x_pos0[2] = 200.0;

    let s3 = 3.0_f64.sqrt();
    let mut fit_a = vec![0.0; d];
    fit_a[0] = 450.0;
    fit_a[2] = -100.0;
    fit_a[3] = 100.0 * s3;

    let mut fit_b = vec![0.0; d];
    fit_b[0] = 450.0;
    fit_b[2] = -100.0;
    fit_b[3] = -100.0 * s3;

    (
        StateMatrix::from_rows("pos0_hull", &[x_pos0]).expect("pos0_hull"),
        StateMatrix::from_rows("fit_hull", &[fit_a, fit_b]).expect("fit_hull"),
        q_prot,
    )
}

/// Independent bit-exact `bf16` SwiGLU column evaluator implementing the locked contract:
/// - `x_bf16[j] = bf16::from_f64(x[j])`
/// - `g = bf16::from_f32(dot_f32(x_bf16, w_gate_bf16))`
/// - `u = bf16::from_f32(dot_f32(x_bf16, w_up_bf16))`
/// - `silu_g = bf16::from_f64(g.to_f64() / (1.0 + (-g.to_f64()).exp()))`
/// - `act = bf16::from_f32(silu_g.to_f32() * u.to_f32())`
/// - `out_d = bf16::from_f32(act.to_f32() * w_down_bf16[d].to_f32())`
fn ref_bf16_col(
    states: &StateMatrix,
    w_gate_bf16: &[bf16],
    w_up_bf16: &[bf16],
    w_down_bf16: &[bf16],
) -> (f64, f64, f64) {
    let dot_f32 = |a: &[bf16], b: &[bf16]| -> f32 {
        a.iter().zip(b).map(|(&x, &w)| x.to_f32() * w.to_f32()).sum()
    };

    let mut max_out_l2 = 0.0_f64;
    let mut exact_zero_rows = 0usize;
    let mut max_gate = f64::NEG_INFINITY;

    for r in 0..states.nrows() {
        let x_bf16: Vec<bf16> = states.row(r).iter().map(|&v| bf16::from_f64(v)).collect();
        let g = bf16::from_f32(dot_f32(&x_bf16, w_gate_bf16));
        let u = bf16::from_f32(dot_f32(&x_bf16, w_up_bf16));
        let gf = g.to_f64();
        let silu_g = bf16::from_f64(gf / (1.0 + (-gf).exp()));
        let act = bf16::from_f32(silu_g.to_f32() * u.to_f32());

        let mut sq_sum = 0.0_f64;
        let mut row_all_zero = true;
        for &wd in w_down_bf16 {
            let out_d = bf16::from_f32(act.to_f32() * wd.to_f32());
            if out_d.to_f32() != 0.0 {
                row_all_zero = false;
            }
            let od = out_d.to_f64();
            sq_sum += od * od;
        }
        if row_all_zero {
            exact_zero_rows += 1;
        }
        max_out_l2 = max_out_l2.max(sq_sum.sqrt());
        max_gate = max_gate.max(gf);
    }

    let zero_frac = (exact_zero_rows as f64) / (states.nrows() as f64);
    (max_out_l2, zero_frac, max_gate)
}

/// Independent per-slot worst-case write L2 (`max_r ||c_j SiLU(g_j·x_r)(u_j·x_r)||_2`) and joint
/// multi-slot ablation delta (`max_r ||sum_{j in ablated} c_j SiLU(g_j·x_r)(u_j·x_r)||_2`) on
/// unit-RMS (`||x_r||_2 == sqrt(d)`, `scale == 1.0`) calibration states.
fn ref_ablation(
    block: &DownstreamSwigluBlock,
    states: &StateMatrix,
    ablated_slots: &[usize],
) -> (Vec<f64>, f64) {
    let m = block.intermediate_size;
    let d = block.hidden_dim;
    let col_norms: Vec<f64> = (0..m).map(|j| l2_norm(block.w_down_cols.row(j))).collect();
    let mut per_slot_max = vec![0.0_f64; m];
    let mut joint_max_delta = 0.0_f64;

    for r in 0..states.nrows() {
        let x = states.row(r);
        let mut joint_vec = vec![0.0_f64; d];
        for (j, slot_max) in per_slot_max.iter_mut().enumerate() {
            let g = dot_f64(block.w_gate.row(j), x);
            let u = dot_f64(block.w_up.row(j), x);
            let act = silu_f64(g) * u;
            *slot_max = slot_max.max(act.abs() * col_norms[j]);
        }
        for &j in ablated_slots {
            let g = dot_f64(block.w_gate.row(j), x);
            let u = dot_f64(block.w_up.row(j), x);
            let act = silu_f64(g) * u;
            let c_j = block.w_down_cols.row(j);
            for (dst, &c_val) in joint_vec.iter_mut().zip(c_j.iter()) {
                *dst += act * c_val;
            }
        }
        joint_max_delta = joint_max_delta.max(l2_norm(&joint_vec));
    }

    (per_slot_max, joint_max_delta)
}

fn bf16_carrier_margins(states: &StateMatrix, u_bf16_bits: &[u16]) -> f64 {
    let u_f64: Vec<f64> = u_bf16_bits
        .iter()
        .map(|&b| bf16::from_bits(b).to_f64())
        .collect();
    let mut worst = f64::INFINITY;
    for r in 0..states.nrows() {
        let x_bf16: Vec<f64> = states
            .row(r)
            .iter()
            .map(|&v| bf16::from_f64(v).to_f64())
            .collect();
        worst = worst.min(dot_f64(&x_bf16, &u_f64));
    }
    worst
}

// -----------------------------------------------------------------------------
// 1. Universal Conic Carrier (`pos = 0` Negative-Cosine, Hull Witness, & 1-ULP Cliff)
// -----------------------------------------------------------------------------

#[test]
fn planted_pos0_negative_cosine_succeeds_with_strict_carrier_while_mean_fails() {
    let d = 64;
    // First check pure un-poisoned geometry (`||x_0|| = 484`, `||x_{t>0}|| = 123`, `cos = -0.44`):
    let (pos0_clean, fit_clean, _guard_clean, _q_prot) = neg_cos_pos0_case(d, false);
    let x0 = pos0_clean.row(0);
    let fit_mean = fit_clean.mean_row();
    assert!((l2_norm(x0) - 484.0).abs() < 1e-9);
    assert!((l2_norm(fit_clean.row(0)) - 123.0).abs() < 1e-9);
    let cos_x0_mean = dot_f64(x0, &fit_mean) / (l2_norm(x0) * l2_norm(&fit_mean));
    assert!(
        (cos_x0_mean - (-0.44)).abs() < 1e-12,
        "expected exact -0.44 cosine, got {cos_x0_mean}"
    );

    // Both `mean(x_{t>0})` and pooled `mean(x_0 ∪ x_{t>0})` invert `pos = 0` (`< -90`):
    let u_fit_mean = normalize_unit_vec(&fit_mean).expect("unit fit mean");
    assert!(dot_f64(x0, &u_fit_mean) < -200.0);
    let pooled = StateMatrix::vstack("pooled", &[&pos0_clean, &fit_clean]).expect("vstack");
    let u_pooled_mean = normalize_unit_vec(&pooled.mean_row()).expect("unit pooled mean");
    assert!(dot_f64(x0, &u_pooled_mean) < -90.0);

    // Now test WITH adversarial poison inside `Q_prot` + held-out `guard_states`:
    let (pos0, fit, guard, q_prot) = neg_cos_pos0_case(d, true);
    let cert = solve_universal_conic_carrier(
        "planted_neg_cos_pos0",
        &pos0,
        &fit,
        Some(&guard),
        Some(&q_prot),
    )
    .expect("SOCP universal conic carrier must succeed");

    assert_eq!(cert.unit_carrier.len(), d);
    assert_eq!(cert.unit_carrier_bf16.len(), d);
    assert!(
        (l2_norm(&cert.unit_carrier) - 1.0).abs() <= 1e-4,
        "carrier norm={}",
        l2_norm(&cert.unit_carrier)
    );
    assert!(
        cert.protected_subspace_leak_l2 <= 1e-6 && q_prot.leakage_norm(&cert.unit_carrier) <= 1e-6,
        "expected Q_prot^T u == 0, got leak={}",
        cert.protected_subspace_leak_l2
    );
    assert!(cert.rho_fit_f64 > 60.0, "rho_fit_f64={}", cert.rho_fit_f64);
    assert!(
        cert.min_fit_margin_bf16 > 60.0,
        "min_fit_margin_bf16={}",
        cert.min_fit_margin_bf16
    );
    assert!(
        cert.worst_pos0_margin_bf16 > 60.0,
        "worst_pos0_margin_bf16={}",
        cert.worst_pos0_margin_bf16
    );
    let guard_margin = cert
        .min_guard_margin_bf16
        .expect("guard margin present when guard_states is Some");
    assert!(guard_margin > 60.0, "guard_margin={guard_margin}");

    // Independent `bf16` dot-product audit across `pos0`, `fit`, and `guard`:
    // Note `unit_carrier_bf16` lives in `Q_prot^\perp` up to `bf16` quantization (`~1e-3 * sqrt(4)`).
    assert!(bf16_carrier_margins(&pos0, &cert.unit_carrier_bf16) > 55.0);
    assert!(bf16_carrier_margins(&fit, &cert.unit_carrier_bf16) > 55.0);
    assert!(bf16_carrier_margins(&guard, &cert.unit_carrier_bf16) > 55.0);

    // Without `guard_states`, `min_guard_margin_bf16` must be `None`.
    let cert_no_guard = solve_universal_conic_carrier(
        "planted_neg_cos_no_guard",
        &pos0_clean,
        &fit_clean,
        None,
        None,
    )
    .expect("carrier without guard");
    assert!(cert_no_guard.min_guard_margin_bf16.is_none());
    assert!(cert_no_guard.worst_pos0_margin_bf16 > 80.0);
    assert!(cert_no_guard.min_fit_margin_bf16 > 80.0);
}

#[test]
fn hull_origin_inclusion_and_farey_1ulp_bf16_cliff_fail_closed_with_carrier_infeasible() {
    let d = 16;

    // 1. Origin strictly inside `conv(P_{Q^\perp}(X_0 ∪ X_fit))` despite `+450 * e_0` in `Q_prot`:
    let (pos0_hull, fit_hull, q_prot) = hull_zero_case(d);
    let err_hull = solve_universal_conic_carrier(
        "hull_interior_zero",
        &pos0_hull,
        &fit_hull,
        None,
        Some(&q_prot),
    )
    .expect_err("origin in projected convex hull must fail closed");
    assert!(
        matches!(err_hull, V2CompilerError::CarrierInfeasible { .. }),
        "expected CarrierInfeasible, got {err_hull:?}"
    );

    // 2. Antipodal `pos = 0` (`+484 e_2`) vs `fit` (`-123 e_2`) where naive mean is `+180.5 e_2 != 0`:
    let mut x0_anti = vec![0.0; d];
    x0_anti[2] = 484.0;
    let mut x1_anti = vec![0.0; d];
    x1_anti[2] = -123.0;
    let err_anti = solve_universal_conic_carrier(
        "antipodal_zero_on_segment",
        &StateMatrix::from_rows("p0", &[x0_anti]).expect("p0"),
        &StateMatrix::from_rows("f1", &[x1_anti]).expect("f1"),
        None,
        None,
    )
    .expect_err("antipodal segment containing 0 must fail closed");
    assert!(
        matches!(err_anti, V2CompilerError::CarrierInfeasible { .. }),
        "expected CarrierInfeasible, got {err_anti:?}"
    );

    // 3. Farey `255^2 - 254 * 256 == 1` `1`-ULP `bf16` cliff:
    //    `x_a = (255, -254, 0..)` and `x_b = (-256, 255, 0..)` are bit-exact in `bf16` and have
    //    `f64` margin `rho_f64 = 0.5 / sqrt(254.5^2 + 255.5^2) ≈ +1.386e-3 > 0`, yet the open ratio
    //    cone `(254/255, 255/256)` has mediant `509/511` (`9` mantissa bits), so EVERY `bf16` vector
    //    satisfies `min(x_a · u_bf16, x_b · u_bf16) <= 0.0`!
    let mut xa = vec![0.0; d];
    xa[0] = 255.0;
    xa[1] = -254.0;
    let mut xb = vec![0.0; d];
    xb[0] = -256.0;
    xb[1] = 255.0;

    let mut u_f64_witness = vec![0.0; d];
    u_f64_witness[0] = 254.5;
    u_f64_witness[1] = 255.5;
    let u_f64_witness = normalize_unit_vec(&u_f64_witness).expect("witness");
    assert!(dot_f64(&xa, &u_f64_witness) > 1.3e-3);
    assert!(dot_f64(&xb, &u_f64_witness) > 1.3e-3);

    let mat_a = StateMatrix::from_rows("xa", &[xa]).expect("xa");
    let mat_b = StateMatrix::from_rows("xb", &[xb]).expect("xb");

    let err_farey_ab = solve_universal_conic_carrier("farey_ab", &mat_a, &mat_b, None, None)
        .expect_err("bf16 Farey cliff must fail closed (pos0 vs fit)");
    assert!(
        matches!(err_farey_ab, V2CompilerError::CarrierInfeasible { .. }),
        "expected CarrierInfeasible on Farey (pos0=xa, fit=xb), got {err_farey_ab:?}"
    );

    let err_farey_ba = solve_universal_conic_carrier("farey_ba", &mat_b, &mat_a, None, None)
        .expect_err("bf16 Farey cliff must fail closed (swapped pos0 vs fit)");
    assert!(
        matches!(err_farey_ba, V2CompilerError::CarrierInfeasible { .. }),
        "expected CarrierInfeasible on Farey (pos0=xb, fit=xa), got {err_farey_ba:?}"
    );

    // 4. Dimension mismatch fails closed with `DimensionMismatch`:
    let wrong_dim = StateMatrix::from_rows("wrong_d", &[vec![1.0; d + 4]]).expect("wrong_d");
    assert!(matches!(
        solve_universal_conic_carrier("dim_mismatch", &mat_a, &wrong_dim, None, None),
        Err(V2CompilerError::DimensionMismatch { .. })
    ));
}

// -----------------------------------------------------------------------------
// 2. Deployed `bf16` `SwiGLU` Subnormal Cliff (`-97.0` vs `-98.0` / `-100.0`)
// -----------------------------------------------------------------------------

#[test]
fn bf16_silu_subnormal_cliff_separates_minus_97_from_minus_98_and_minus_100_across_all_columns() {
    let cfg = ExactBf16ZeroConfig::default();
    assert_eq!(cfg.z_neg_max, DEFAULT_EXACT_BF16_ZERO_GATE_CEILING);
    assert_eq!(cfg.z_neg_max, -100.0);
    assert!(cfg.require_exact_bf16_zero);

    // Verify underlying IEEE-754 `bf16` rounding boundary around `t = 97.46`:
    let silu_m97 = bf16::from_f64(-97.0 / (1.0 + 97.0_f64.exp()));
    let silu_m98 = bf16::from_f64(-98.0 / (1.0 + 98.0_f64.exp()));
    let silu_m100 = bf16::from_f64(-100.0 / (1.0 + 100.0_f64.exp()));
    assert_eq!(silu_m97.to_bits(), 0x8001, "-97.0 must hit -2^-133 subnormal");
    assert_ne!(silu_m97.to_f32(), 0.0);
    assert_eq!(silu_m98.to_f32(), 0.0, "-98.0 must underflow to exact -0.0");
    assert_eq!(silu_m100.to_f32(), 0.0, "-100.0 must underflow to exact -0.0");

    // Exhaustively sweep all `(i_gate, i_up, i_down)` coordinate triples for `d = 6` (`216` triples):
    let d = 6;
    for i_g in 0..d {
        for i_u in 0..d {
            for i_d in 0..d {
                let mut x = vec![0.0_f64; d];
                x[i_g] = 1.0;
                x[i_u] = if i_u == i_g { 1.0 } else { 2.0 };
                let states = StateMatrix::from_rows("col_sweep", &[x]).expect("states");

                let mut w_up = vec![bf16::from_f32(0.0); d];
                w_up[i_u] = bf16::from_f32(4.0); // ensures |u_bf16| >= 4.0 so -2^-133 * u != 0
                let mut w_down = vec![bf16::from_f32(0.0); d];
                w_down[i_d] = bf16::from_f32(-2.0);

                // [witness]: g = -97.0 leaks nonzero subnormal output across every column triple!
                let mut wg_97 = vec![bf16::from_f32(0.0); d];
                wg_97[i_g] = bf16::from_f32(-97.0);
                let (l2_97, zf_97, mg_97) =
                    eval_deployed_bf16_swiglu_column(&states, &wg_97, &w_up, &w_down)
                        .expect("eval -97");
                assert!(
                    l2_97 > 0.0 && zf_97 == 0.0 && (mg_97 - (-97.0)).abs() < 1e-9,
                    "expected nonzero subnormal leak at g=-97 on ({i_g},{i_u},{i_d}), got ({l2_97:e}, {zf_97}, {mg_97})"
                );

                // [control]: g = -98.0 and g = -100.0 produce bit-exact 0.0 even under huge 2^60 up/down!
                let mut w_up_huge = vec![bf16::from_f32(0.0); d];
                w_up_huge[i_u] = bf16::from_f32(2.0_f32.powi(60));
                let mut w_down_huge = vec![bf16::from_f32(0.0); d];
                w_down_huge[i_d] = bf16::from_f32(-2.0_f32.powi(60));

                for &g_zero in &[-98.0_f32, -100.0_f32] {
                    let mut wg_z = vec![bf16::from_f32(0.0); d];
                    wg_z[i_g] = bf16::from_f32(g_zero);
                    let (l2_z, zf_z, mg_z) = eval_deployed_bf16_swiglu_column(
                        &states,
                        &wg_z,
                        &w_up_huge,
                        &w_down_huge,
                    )
                    .expect("eval exact zero");
                    assert_eq!(
                        l2_z, 0.0,
                        "expected exact 0.0 L2 at g={g_zero} on ({i_g},{i_u},{i_d}) (catches f64-before-bf16 order bugs)"
                    );
                    assert_eq!(zf_z, 1.0);
                    assert!((mg_z - f64::from(g_zero)).abs() < 1e-9);
                }
            }
        }
    }

    // Mixed-row fraction & dimension mismatch guards:
    let mixed = StateMatrix::from_rows(
        "mixed_gates",
        &[
            vec![1.0, 1.0, 0.0, 0.0],
            vec![0.98, 1.0, 0.0, 0.0],
            vec![0.97, 1.0, 0.0, 0.0],
            vec![-0.02, 1.0, 0.0, 0.0],
        ],
    )
    .expect("mixed");
    let wg_mix = slice_to_bf16_vec(&[-100.0, 0.0, 0.0, 0.0]);
    let wu_mix = slice_to_bf16_vec(&[0.0, 4.0, 0.0, 0.0]);
    let wd_mix = slice_to_bf16_vec(&[0.0, 0.0, 2.0, -2.0]);
    let (obs_l2, obs_zf, obs_mg) =
        eval_deployed_bf16_swiglu_column(&mixed, &wg_mix, &wu_mix, &wd_mix).expect("mixed eval");
    let (exp_l2, exp_zf, exp_mg) = ref_bf16_col(&mixed, &wg_mix, &wu_mix, &wd_mix);
    assert!((obs_l2 - exp_l2).abs() < 1e-12);
    assert!((obs_zf - 0.5).abs() < 1e-12 && (obs_zf - exp_zf).abs() < 1e-12);
    assert!((obs_mg - exp_mg).abs() < 1e-12);

    assert!(matches!(
        eval_deployed_bf16_swiglu_column(&mixed, &wg_mix[..3], &wu_mix, &wd_mix),
        Err(V2CompilerError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        eval_deployed_bf16_swiglu_column(&mixed, &wg_mix, &wu_mix[..3], &wd_mix),
        Err(V2CompilerError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        eval_deployed_bf16_swiglu_column(&mixed, &wg_mix, &wu_mix, &wd_mix[..3]),
        Err(V2CompilerError::DimensionMismatch { .. })
    ));
}

// -----------------------------------------------------------------------------
// 3. Joint Native-Slot Ablation (`pos = 0` Spike Trap & Joint vs Marginal Gate)
// -----------------------------------------------------------------------------

#[test]
fn native_slot_ablation_demotes_pos0_spike_and_catches_joint_constructive_interference() {
    let (d, m) = (16usize, 8usize);
    // Unit-RMS states (`||x_r||_2 == sqrt(16) == 4.0`) with `post_attn_norm_scale == 1.0`:
    // row 0 (`pos = 0`) points along `+4.0 * e_0`; rows 1..8 (`t > 0`) lie in `e_1..e_4`.
    let mut cal_rows = Vec::with_capacity(8);
    let mut x0 = vec![0.0; d];
    x0[0] = 4.0;
    cal_rows.push(x0);
    for r in 1..8 {
        let mut xt = vec![0.0; d];
        xt[1] = 4.0 * (0.03 * (r as f64)).cos();
        xt[2 + (r % 3)] = 4.0 * (0.03 * (r as f64)).sin();
        cal_rows.push(xt);
    }
    let cal_states = StateMatrix::from_rows("ablation_cal", &cal_rows).expect("cal_states");

    // Case A: Slot 2 is 0.0 on all `t > 0` rows (`g = -100`) but spikes at `pos = 0` (`g = 4, u = 4`).
    // Slots {0, 1} are dead (`0.0`); Slots {3, 4} are quiet (`~0.091`); Slots {5, 6, 7} are loud (`> 10`).
    let mut wg = vec![vec![0.0; d]; m];
    let mut wu = vec![vec![0.0; d]; m];
    let mut wd = vec![vec![0.0; d]; m];

    // Slot 2 (`pos = 0` trap):
    wg[2][0] = 1.0;
    wg[2][1] = -25.0;
    wu[2][0] = 1.0;
    wd[2][5] = 2.0;

    // Slots 3 & 4 (genuinely quiet orthogonal writers):
    for (slot_idx, out_col) in [(3usize, 6usize), (4usize, 7usize)] {
        wg[slot_idx][0] = 0.25;
        wg[slot_idx][1] = 0.25;
        wu[slot_idx][0] = 0.25;
        wu[slot_idx][1] = 0.25;
        wd[slot_idx][out_col] = 0.125;
    }

    // Slots 5..8 (loud active backbone):
    for (k, slot_idx) in (5..8).enumerate() {
        wg[slot_idx][0] = 0.5;
        wg[slot_idx][1] = 0.5;
        wu[slot_idx][0] = 0.5;
        wu[slot_idx][1] = 0.5;
        wd[slot_idx][8 + k] = 4.0;
    }

    let block_a = DownstreamSwigluBlock::try_new(
        22,
        vec![1.0; d],
        StateMatrix::from_rows("wg_a", &wg).expect("wg_a"),
        StateMatrix::from_rows("wu_a", &wu).expect("wu_a"),
        StateMatrix::from_rows("wd_a", &wd).expect("wd_a"),
    )
    .expect("block_a");

    let cert_a = certify_native_slot_ablation(&block_a, &cal_states, 4, 0.50)
        .expect("certify pos0 spike trap");
    assert_eq!(cert_a.layer_idx, 22);
    assert_eq!(cert_a.candidate_slot_indices.len(), 4);
    assert!(
        !cert_a.candidate_slot_indices.contains(&2),
        "pos=0 spiking slot 2 must be excluded from quietest 4, got {:?}",
        cert_a.candidate_slot_indices
    );
    let mut sorted_cands = cert_a.candidate_slot_indices.clone();
    sorted_cands.sort_unstable();
    assert_eq!(sorted_cands, vec![0, 1, 3, 4]);
    let (exp_per_slot_a, exp_joint_a) = ref_ablation(&block_a, &cal_states, &[0, 1, 3, 4]);
    assert!((cert_a.joint_ablation_max_delta_l2 - exp_joint_a).abs() < 1e-3);
    assert!(cert_a.feasible_for_native_replace);
    assert!(cert_a.joint_ablation_rms_ratio.is_finite() && cert_a.joint_ablation_rms_ratio > 0.0);
    if cert_a.per_slot_max_write_l2.len() == m {
        for (j, &obs) in cert_a.per_slot_max_write_l2.iter().enumerate() {
            assert!((obs - exp_per_slot_a[j]).abs() < 1e-2, "slot {j} mismatch");
        }
    } else {
        assert_eq!(cert_a.per_slot_max_write_l2.len(), 4);
        for (&slot_j, &obs) in cert_a
            .candidate_slot_indices
            .iter()
            .zip(&cert_a.per_slot_max_write_l2)
        {
            assert!((obs - exp_per_slot_a[slot_j]).abs() < 1e-2);
        }
    }

    // Case B: Joint vs Marginal constructive interference!
    // Slots 0..4 each write `+0.3655 * e_9` (`< 1.0` individually), summing jointly to `+1.462 > 1.0`!
    let mut wg_b = vec![vec![0.0; d]; m];
    let mut wu_b = vec![vec![0.0; d]; m];
    let mut wd_b = vec![vec![0.0; d]; m];
    for slot_idx in 0..4 {
        wg_b[slot_idx][0] = 0.25;
        wg_b[slot_idx][1] = 0.25;
        wu_b[slot_idx][0] = 0.25;
        wu_b[slot_idx][1] = 0.25;
        wd_b[slot_idx][9] = 0.5; // Identical output direction -> constructive sum = 4x single-slot L2
    }
    for slot_idx in 4..8 {
        wg_b[slot_idx][0] = 0.5;
        wg_b[slot_idx][1] = 0.5;
        wu_b[slot_idx][0] = 0.5;
        wu_b[slot_idx][1] = 0.5;
        wd_b[slot_idx][10 + (slot_idx - 4)] = 6.0;
    }
    let block_b = DownstreamSwigluBlock::try_new(
        22,
        vec![1.0; d],
        StateMatrix::from_rows("wg_b", &wg_b).expect("wg_b"),
        StateMatrix::from_rows("wu_b", &wu_b).expect("wu_b"),
        StateMatrix::from_rows("wd_b", &wd_b).expect("wd_b"),
    )
    .expect("block_b");

    let (exp_per_slot_b, exp_joint_b) = ref_ablation(&block_b, &cal_states, &[0, 1, 2, 3]);
    assert!(exp_per_slot_b[0] < 0.40, "each slot < 0.40 individually");
    assert!(exp_joint_b > 1.40, "joint 4-slot sum > 1.40");

    let cert_b_fail = certify_native_slot_ablation(&block_b, &cal_states, 4, 1.0)
        .expect("certify constructive interference fail");
    assert!((cert_b_fail.joint_ablation_max_delta_l2 - exp_joint_b).abs() < 1e-2);
    assert!(
        !cert_b_fail.feasible_for_native_replace,
        "joint delta {:.4} > 1.0 must reject even though per-slot max is {:.4} < 1.0",
        cert_b_fail.joint_ablation_max_delta_l2,
        exp_per_slot_b[0]
    );

    let cert_b_pass = certify_native_slot_ablation(&block_b, &cal_states, 4, 1.60)
        .expect("certify constructive interference relaxed gate");
    assert!(cert_b_pass.feasible_for_native_replace);

    // Invalid `num_slots` (`0` and `> intermediate_size`) fail closed:
    assert!(certify_native_slot_ablation(&block_b, &cal_states, 0, 1.0).is_err());
    assert!(certify_native_slot_ablation(&block_b, &cal_states, m + 1, 1.0).is_err());
}

// -----------------------------------------------------------------------------
// 4. `Qwen3` `vocab_patches` (`< 151_936` vs FIM `151659..=151664`) & SQL v3 `dc_slots` Parity
// -----------------------------------------------------------------------------

fn build_vocab_manifest(
    model_family: &str,
    token_id: u32,
    donor_token_id: u32,
    with_slot: bool,
) -> WireCartridgeManifestJson {
    let d = 16usize;
    let mut permanent_static = BTreeMap::new();
    if with_slot {
        permanent_static.insert(
            LayerIndex::new(22),
            vec![WireSlotEntryJson {
                slot_lo: 3072,
                slot_hi: 3073,
                w_gate: vec![vec![0.125_f32; d]],
                w_up: vec![vec![0.25_f32; d]],
                w_down: vec![vec![0.0625_f32; 1]; d],
                ..Default::default()
            }],
        );
    }
    WireCartridgeManifestJson {
        header: Some(WireCartridgeHeader {
            model_family: model_family.to_string(),
            checkpoint_revision: None,
            capture_sha256: None,
        }),
        model_id: Some(model_family.to_string()),
        base_intermediate_size: 3072,
        widened_slots: usize::from(with_slot),
        permanent_static,
        vocab_patches: vec![WireVocabChannelPatchJson {
            label: format!("tok_{token_id}"),
            token_id,
            token_str: "<tool_call>".to_string(),
            donor_token_id,
            embed_row: vec![0.125_f32; d],
            unembed_row: Some(vec![-0.0625_f32; d]),
        }],
        ..Default::default()
    }
}

#[test]
fn qwen3_manifest_allows_sub_151936_vocab_patches_rejects_fim_ids_and_preserves_sql_v3_mmu() {
    assert_eq!(QWEN3_VOCAB_SIZE, 151_936);

    for family in ["Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-4B-Base"] {
        // [control]: Non-FIM Qwen3 tool & padded IDs `< 151_936` succeed (vocab-only & with slots):
        for valid_id in [151_657_u32, 151_658, 151_665, 151_666, 151_669, 151_935] {
            for with_slot in [false, true] {
                let m = build_vocab_manifest(family, valid_id, 151_643, with_slot);
                m.verify_schema_integrity()
                    .unwrap_or_else(|e| panic!("{family} id={valid_id} failed: {e}"));
                let json = m.to_json_compact().expect("serialize qwen3 manifest");
                let parsed =
                    WireCartridgeManifestJson::from_json_str(&json).expect("roundtrip qwen3");
                assert_eq!(parsed, m);
            }
        }

        // [witness 1]: All 6 protected Qwen3 FIM IDs `151659..=151664` fail closed:
        for fim_id in 151_659_u32..=151_664 {
            let m_fim = build_vocab_manifest(family, fim_id, 151_643, false);
            assert!(
                m_fim.verify_schema_integrity().is_err(),
                "{family} must reject protected FIM token_id={fim_id}"
            );
        }

        // [witness 2]: Out-of-bounds `>= 151_936` (including Inkling-valid `< 200_058`) fails closed:
        for oob_id in [151_936_u32, 160_000, 200_040] {
            let m_oob = build_vocab_manifest(family, oob_id, 151_643, false);
            assert!(
                m_oob.verify_schema_integrity().is_err(),
                "{family} must reject out-of-range token_id={oob_id}"
            );
        }
    }

    // [control]: Inkling `< 200_058` continues to accept `200_040` and reject `200_054` / `200_058`:
    assert!(
        build_vocab_manifest("thinkingmachines/Inkling-2-Mini", 200_040, 200_003, false)
            .verify_schema_integrity()
            .is_ok()
    );
    assert!(
        build_vocab_manifest("thinkingmachines/Inkling-2-Mini", 200_054, 200_003, false)
            .verify_schema_integrity()
            .is_err()
    );

    // [control]: SQL v3 `phase_mmu::dc_slots` defaults & shipped `Qwen3.5-0.8B-Base` manifest stay green:
    let d = 128usize;
    let (num_q_heads, num_kv_heads, head_dim, rotary_dim) = (4usize, 2usize, 32usize, 8usize);
    let mut wq_rows = vec![vec![0.0; d]; 2 * num_q_heads * head_dim];
    let mut wk_rows = vec![vec![0.0; d]; num_kv_heads * head_dim];
    let mut wv_rows = vec![vec![0.0; d]; num_kv_heads * head_dim];
    for g in 0..num_kv_heads {
        for i in 0..head_dim {
            wv_rows[g * head_dim + i][(g * head_dim + i) % 64] = 1.2;
            wk_rows[g * head_dim + i][80 + ((g * 7 + i) % 48)] = 1.25;
        }
    }
    for h in 0..num_q_heads {
        let g = h / 2;
        for i in 0..head_dim {
            wq_rows[h * 2 * head_dim + i][80 + ((g * 7 + i) % 48)] = 1.25;
            wq_rows[h * 2 * head_dim + head_dim + i][80 + ((h * 11 + i) % 48)] = 1.1;
        }
    }
    let gqa = GqaPointerLayer {
        layer_idx: 19,
        hidden_dim: d,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        input_norm_scale: vec![1.0; d],
        q_norm_scale: vec![1.0; head_dim],
        k_norm_scale: vec![1.0; head_dim],
        w_q_proj: StateMatrix::from_rows("wq", &wq_rows).expect("wq"),
        w_k_proj: StateMatrix::from_rows("wk", &wk_rows).expect("wk"),
        w_v_proj: StateMatrix::from_rows("wv", &wv_rows).expect("wv"),
    };
    let mut cal_rows = Vec::with_capacity(6);
    for r in 0..6 {
        let mut x = vec![0.01 * (r as f64); d];
        x[0] = 4.0;
        cal_rows.push(x);
    }
    let cal_mat = StateMatrix::from_rows("dc_cal", &cal_rows).expect("dc_cal");
    let mut unit_dir = vec![0.0; d];
    unit_dir[90] = 1.0;
    let dc_slot =
        compile_dc_carrier_phase_slot(0, &cal_mat, 100.0, &unit_dir, 4.5, 1.5).expect("dc_slot");
    assert_eq!(dc_slot.hidden_dim(), d);

    let mut cursor_ref = vec![0.0; d];
    cursor_ref[82] = 2.0;
    let mmu_cfg = PhaseMmuCompileConfig {
        model_id: "Qwen/Qwen3.5-0.8B-Base".to_string(),
        base_intermediate_size: 3584,
        upstream_mlp_layer: 18,
        copy_heads: vec![0, 2],
        distractor_heads: vec![1, 3],
        gate_drive: 4.5,
        write_impulse_scale: 1.5,
        read_impulse_scale: 1.5,
    };
    let (mmu_manifest, _) = compile_seven_bank_phase_asid_mmu(
        &mmu_cfg,
        &gqa,
        None,
        &cal_mat,
        &cursor_ref,
        100.0,
        BTreeMap::new(),
    )
    .expect("sql v3 seven-bank phase mmu");
    assert_eq!(mmu_manifest.banks.len(), 7);
    mmu_manifest
        .verify_compiled_circuit_integrity()
        .expect("mmu integrity");

    let shipped_v3 = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../artifacts/portia_v3_unified_cartridge_08b_base.json");
    let raw_v3 = std::fs::read_to_string(&shipped_v3).expect("read shipped v3 manifest");
    WireCartridgeManifestJson::from_json_str(&raw_v3)
        .expect("shipped Qwen3.5 SQL v3 manifest must remain valid");
}

// -----------------------------------------------------------------------------
// 5. Property-Based Differential Oracles (`proptest`)
// -----------------------------------------------------------------------------

fn householder_reflect(v: &mut [f64], normal: &[f64]) {
    let s = 2.0 * dot_f64(v, normal);
    for (vi, &ni) in v.iter_mut().zip(normal.iter()) {
        *vi -= s * ni;
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(36))]

    /// Stiefel-rotated universal conic carrier duality: feasible open-halfspace cones orthogonal to
    /// `Q_prot` succeed despite `Q_prot` poison and negative `pos = 0` cosine, while closing the
    /// `Q_prot^\perp` cone around `0` fails closed with `CarrierInfeasible`.
    #[test]
    fn prop_stiefel_q_prot_carrier_and_hull_duality(
        seed_vec in prop::collection::vec(-1.0_f64..1.0_f64, 16),
        rank_prot in 1usize..=3,
        pos0_norm in 320.0_f64..520.0_f64,
        fit_norm in 90.0_f64..170.0_f64,
        poison_scale in -400.0_f64..400.0_f64,
    ) {
        let d = 16usize;
        let mut h_raw = seed_vec;
        h_raw[0] += 2.5; // avoid near-zero Householder normal
        let h_n = normalize_unit_vec(&h_raw).expect("unit householder");
        let basis = |idx: usize| -> Vec<f64> {
            let mut e = vec![0.0; d];
            e[idx] = 1.0;
            householder_reflect(&mut e, &h_n);
            e
        };

        let prot_rows: Vec<Vec<f64>> = (0..rank_prot).map(basis).collect();
        let q_prot = OrthonormalSubspace::from_row_space_svd(
            "prop_q_prot",
            &StateMatrix::from_rows("p", &prot_rows).expect("p"),
            1e-8,
            rank_prot,
        )
        .expect("q_prot");

        let e_long = basis(4);
        let e_carrier = basis(5);
        let p0_dir = basis(0);

        // `pos = 0` anti-aligns along `e_long` (`-0.6`) while sharing `+0.8 * e_carrier` with `fit`:
        let mut x_pos0 = vec![0.0; d];
        let mut x_fit = vec![0.0; d];
        for j in 0..d {
            x_pos0[j] = pos0_norm * (-0.6 * e_long[j] + 0.8 * e_carrier[j]) + poison_scale * p0_dir[j];
            x_fit[j] = fit_norm * (0.8 * e_long[j] + 0.6 * e_carrier[j]) - poison_scale * p0_dir[j];
        }

        let pos0_mat = StateMatrix::from_rows("prop_p0", &[x_pos0.clone()]).expect("p0");
        let fit_mat = StateMatrix::from_rows("prop_fit", &[x_fit.clone()]).expect("fit");
        let cert = solve_universal_conic_carrier(
            "prop_feasible",
            &pos0_mat,
            &fit_mat,
            None,
            Some(&q_prot),
        )
        .expect("separated Stiefel cone must succeed");
        prop_assert!(q_prot.leakage_norm(&cert.unit_carrier) <= 1e-5);
        prop_assert!(cert.protected_subspace_leak_l2 <= 0.02);
        prop_assert!(cert.min_fit_margin_bf16 > 10.0);
        prop_assert!(cert.worst_pos0_margin_bf16 > 10.0);

        // Closing the `Q_prot^\perp` hull around `0` while keeping `+300 * p0_dir` inside `Q_prot`
        // must fail closed with `CarrierInfeasible`:
        let p0_perp = q_prot.project_out(&x_pos0);
        let f_perp = q_prot.project_out(&x_fit);
        let mut x_close = vec![0.0; d];
        for j in 0..d {
            x_close[j] = -(p0_perp[j] + f_perp[j]) + 300.0 * p0_dir[j];
        }
        let mut x_pos0_decoy = p0_perp;
        let mut x_fit_decoy = f_perp;
        for j in 0..d {
            x_pos0_decoy[j] += 300.0 * p0_dir[j];
            x_fit_decoy[j] += 300.0 * p0_dir[j];
        }
        let hull_res = solve_universal_conic_carrier(
            "prop_hull_closed",
            &StateMatrix::from_rows("hp0", &[x_pos0_decoy]).expect("hp0"),
            &StateMatrix::from_rows("hfit", &[x_fit_decoy, x_close]).expect("hfit"),
            None,
            Some(&q_prot),
        );
        let is_hull_infeasible = matches!(hull_res, Err(V2CompilerError::CarrierInfeasible { .. }));
        prop_assert!(is_hull_infeasible, "expected CarrierInfeasible, got {:?}", hull_res);
    }

    /// Deployed `bf16` SwiGLU differential property: matches bit-exact `ref_bf16_col` across
    /// positive, subnormal (`-97.0`), and exact-zero (`<= -98.0`) regimes and wide `bf16` scales.
    #[test]
    fn prop_deployed_bf16_swiglu_matches_bit_exact_oracle_and_zero_floor(
        gate_vals in prop::collection::vec(
            prop_oneof![Just(-100.0_f32), Just(-98.0_f32), Just(-97.0_f32), -12.0_f32..6.0_f32],
            1..=6
        ),
        up_exp in -8i32..=45i32,
        down_exp in -8i32..=45i32,
        down_signs in prop::collection::vec(prop::bool::ANY, 8),
    ) {
        let d = 8usize;
        let rows: Vec<Vec<f64>> = gate_vals
            .iter()
            .map(|&g| {
                let mut r = vec![0.0; d];
                r[0] = f64::from(bf16::from_f32(g).to_f32());
                r[1] = 1.0;
                r
            })
            .collect();
        let states = StateMatrix::from_rows("prop_bf16_states", &rows).expect("states");
        let mut wg = vec![bf16::from_f32(0.0); d];
        wg[0] = bf16::from_f32(1.0);
        let mut wu = vec![bf16::from_f32(0.0); d];
        wu[1] = bf16::from_f32(2.0_f32.powi(up_exp));
        let wd: Vec<bf16> = down_signs
            .iter()
            .enumerate()
            .map(|(i, &neg)| {
                let s = if neg { -1.0_f32 } else { 1.0_f32 };
                bf16::from_f32(s * 2.0_f32.powi(down_exp - (i as i32 % 3)))
            })
            .collect();

        let (obs_l2, obs_zf, obs_mg) =
            eval_deployed_bf16_swiglu_column(&states, &wg, &wu, &wd).expect("eval");
        let (exp_l2, exp_zf, exp_mg) = ref_bf16_col(&states, &wg, &wu, &wd);

        prop_assert!((obs_l2 - exp_l2).abs() <= 1e-12 * exp_l2.abs().max(1.0));
        prop_assert!((obs_zf - exp_zf).abs() <= 1e-12);
        prop_assert!((obs_mg - exp_mg).abs() <= 1e-12);

        if gate_vals.iter().all(|&g| bf16::from_f32(g).to_f32() <= -98.0) {
            prop_assert_eq!(obs_l2, 0.0);
            prop_assert_eq!(obs_zf, 1.0);
        }
    }

    /// Native slot ablation differential property: selected quietest slots satisfy the exact
    /// worst-case per-slot write partition and `joint_ablation_max_delta_l2` matches independent
    /// multi-slot forward subtraction.
    #[test]
    fn prop_native_slot_ablation_matches_joint_mlp_delta_oracle(
        slot_scales in prop::collection::vec(0.0_f64..3.0_f64, 6),
        shared_dir in prop::bool::ANY,
        num_slots in 1usize..=5,
    ) {
        let (d, m) = (12usize, 6usize);
        // Unit-RMS (`||x||_2 == sqrt(12)`) calibration + `pos = 0` states:
        let r_norm = (d as f64).sqrt();
        let mut rows = Vec::with_capacity(4);
        for r in 0..4 {
            let mut x = vec![0.0; d];
            x[r] = r_norm;
            rows.push(x);
        }
        let states = StateMatrix::from_rows("prop_ablation_states", &rows).expect("states");

        let mut wg = vec![vec![0.0; d]; m];
        let mut wu = vec![vec![0.0; d]; m];
        let mut wd = vec![vec![0.0; d]; m];
        for (j, &sc) in slot_scales.iter().enumerate() {
            wg[j][j % 4] = 0.5;
            wu[j][j % 4] = 0.5;
            let out_col = if shared_dir { 6 } else { 6 + j };
            wd[j][out_col] = sc;
        }
        let block = DownstreamSwigluBlock::try_new(
            18,
            vec![1.0; d],
            StateMatrix::from_rows("wg_p", &wg).expect("wg_p"),
            StateMatrix::from_rows("wu_p", &wu).expect("wu_p"),
            StateMatrix::from_rows("wd_p", &wd).expect("wd_p"),
        )
        .expect("block");

        let probe = certify_native_slot_ablation(&block, &states, num_slots, 10.0).expect("probe");
        prop_assert_eq!(probe.candidate_slot_indices.len(), num_slots);
        let (exp_per_slot, exp_joint) =
            ref_ablation(&block, &states, &probe.candidate_slot_indices);

        // Every chosen candidate slot must be `<=` every unchosen slot in worst-case write L2:
        let max_chosen = probe
            .candidate_slot_indices
            .iter()
            .map(|&j| exp_per_slot[j])
            .fold(0.0_f64, f64::max);
        let min_unchosen = (0..m)
            .filter(|j| !probe.candidate_slot_indices.contains(j))
            .map(|j| exp_per_slot[j])
            .fold(f64::INFINITY, f64::min);
        prop_assert!(max_chosen <= min_unchosen + 1e-4);
        prop_assert!((probe.joint_ablation_max_delta_l2 - exp_joint).abs() <= 1e-2);

        let hi_gate = exp_joint + 0.25;
        let cert_ok = certify_native_slot_ablation(&block, &states, num_slots, hi_gate)
            .expect("cert_ok");
        prop_assert!(cert_ok.feasible_for_native_replace);

        if exp_joint > 0.20 {
            let lo_gate = 0.5 * exp_joint;
            let cert_fail = certify_native_slot_ablation(&block, &states, num_slots, lo_gate)
                .expect("cert_fail");
            prop_assert!(!cert_fail.feasible_for_native_replace);
        }
    }
}
