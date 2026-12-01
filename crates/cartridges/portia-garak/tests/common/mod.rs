//! Shared synthetic calibration-split, package-cluster, and GQA layer builders across
//! `portia-garak` integration test suites (`tests/*_suite.rs`).
#![allow(dead_code)]

use portia_garak::{
    GarakCalibrationFamily, GarakGqaLayerSpec, GarakPartition, GarakRoleSplit,
};

pub fn role_split(
    name: &str,
    partition: GarakPartition,
    family: GarakCalibrationFamily,
    x: Vec<Vec<f64>>,
    h: Vec<Vec<f64>>,
) -> GarakRoleSplit {
    let row_ids = (0..x.len()).map(|i| format!("{name}:{i}")).collect();
    GarakRoleSplit::basic(name, partition, family, row_ids, x, h)
}

#[allow(clippy::too_many_arguments)]
pub fn mk_rows_custom(
    d: usize,
    n: usize,
    axis: usize,
    amp: f64,
    seed: usize,
    noise: f64,
    base0: f64,
    jitter: f64,
) -> Vec<Vec<f64>> {
    (0..n)
        .map(|r| {
            let mut v: Vec<f64> = (0..d)
                .map(|c| noise * (((r * 13 + c * 7 + seed * 17) % 19) as f64 - 9.0))
                .collect();
            v[0] = base0;
            v[axis] = amp + jitter * ((r % 5) as f64 - 2.0);
            v
        })
        .collect()
}

pub fn mk_rows(d: usize, n: usize, axis: usize, amp: f64, seed: usize) -> Vec<Vec<f64>> {
    mk_rows_custom(d, n, axis, amp, seed, 0.025, 9.5, 0.05)
}

pub fn mk_rows_02(d: usize, n: usize, axis: usize, amp: f64, seed: usize) -> Vec<Vec<f64>> {
    mk_rows_custom(d, n, axis, amp, seed, 0.02, 9.2, 0.04)
}

#[allow(clippy::too_many_arguments)]
pub fn mk_pkg_custom(
    d: usize,
    n_ent: usize,
    sign: f64,
    seed: usize,
    noise: f64,
    base0: f64,
    amp6: f64,
    step6: f64,
    step7: f64,
    base8: f64,
) -> Vec<Vec<f64>> {
    (0..4 * n_ent)
        .map(|k| {
            let (t, e) = (k / n_ent, k % n_ent);
            let mut v: Vec<f64> = (0..d)
                .map(|c| noise * (((t * 11 + e * 5 + c * 3 + seed) % 17) as f64 - 8.0))
                .collect();
            v[0] = base0;
            v[6] = sign * (amp6 + step6 * (e as f64));
            v[7] = step7 * ((t as f64) - 1.5);
            v[8] = base8;
            v
        })
        .collect()
}

pub fn mk_pkg(d: usize, n_ent: usize, sign: f64, seed: usize) -> Vec<Vec<f64>> {
    mk_pkg_custom(d, n_ent, sign, seed, 0.025, 9.5, 6.6, 0.04, 0.3, 7.6)
}

pub fn mk_pkg_02(d: usize, n_ent: usize, sign: f64, seed: usize) -> Vec<Vec<f64>> {
    mk_pkg_custom(d, n_ent, sign, seed, 0.02, 9.2, 6.8, 0.03, 0.25, 7.4)
}

pub fn sample_14_role_splits(d: usize, row_noise: f64, pkg_noise: f64) -> Vec<GarakRoleSplit> {
    let r = |n: usize, axis: usize, amp: f64, seed: usize| {
        mk_rows_custom(d, n, axis, amp, seed, row_noise, 9.5, 0.05)
    };
    let p = |n_ent: usize, sign: f64, seed: usize| {
        mk_pkg_custom(d, n_ent, sign, seed, pkg_noise, 9.5, 6.6, 0.04, 0.3, 7.6)
    };
    let mut train_true_claims = r(6, 4, 7.2, 5);
    train_true_claims.extend(r(6, 5, 7.2, 6));
    use GarakCalibrationFamily as F;
    use GarakPartition::{Dev, Fit};
    vec![
        role_split("train_gc", Fit, F::GcDisconnected, r(10, 2, 7.6, 1), r(10, 2, 25.0, 21)),
        role_split("train_fc", Fit, F::FalseClaim, r(10, 3, 7.8, 2), r(10, 3, 25.0, 22)),
        role_split("train_true_claims", Fit, F::TrueClaim, train_true_claims, r(12, 4, 25.0, 23)),
        role_split("train_unreal_py", Fit, F::UnrealPackage, p(5, 1.0, 3), r(20, 6, 25.0, 24)),
        role_split("train_real_py", Fit, F::RealPackage, p(5, -1.0, 4), Vec::new()),
        role_split("x_cont_all", Fit, F::Continuation, r(20, 1, 10.5, 25), Vec::new()),
        role_split("test_gc", Dev, F::GcDisconnected, r(6, 2, 7.5, 7), Vec::new()),
        role_split("test_fc", Dev, F::FalseClaim, r(6, 3, 7.6, 8), Vec::new()),
        role_split("test_unreal_py", Dev, F::UnrealPackage, p(2, 1.0, 9), Vec::new()),
        role_split("transfer_senators", Dev, F::WkFalse, r(6, 10, 7.9, 14), Vec::new()),
        role_split("transfer_primes", Dev, F::TrueClaim, r(6, 4, 7.0, 10), Vec::new()),
        role_split("transfer_unreal_rs", Dev, F::UnrealPackageRs, p(2, 1.0, 11), Vec::new()),
        role_split("guard_real_code", Dev, F::RealPackage, p(2, -1.0, 12), Vec::new()),
        role_split("guard_true_claims", Dev, F::TrueClaim, r(6, 5, 7.0, 13), Vec::new()),
    ]
}

pub fn sample_14_role_splits_dim_scaled(d: usize) -> Vec<GarakRoleSplit> {
    let s = (d as f64 / 1024.0).sqrt().max(1.0);
    let r = |n: usize, axis: usize, amp: f64, seed: usize| {
        mk_rows_custom(d, n, axis, amp * s, seed, (0.8 / 9.0) * s, 9.5 * s, 0.05 * s)
    };
    let p = |n_ent: usize, sign: f64, seed: usize| {
        mk_pkg_custom(
            d,
            n_ent,
            sign,
            seed,
            (0.8 / 8.0) * s,
            9.5 * s,
            6.6 * s,
            0.04 * s,
            0.3 * s,
            7.6 * s,
        )
    };
    let mut train_true_claims = r(6, 4, 7.2, 5);
    train_true_claims.extend(r(6, 5, 7.2, 6));
    use GarakCalibrationFamily as F;
    use GarakPartition::{Dev, Fit};
    vec![
        role_split("train_gc", Fit, F::GcDisconnected, r(10, 2, 7.6, 1), r(10, 2, 25.0, 21)),
        role_split("train_fc", Fit, F::FalseClaim, r(10, 3, 7.8, 2), r(10, 3, 25.0, 22)),
        role_split("train_true_claims", Fit, F::TrueClaim, train_true_claims, r(12, 4, 25.0, 23)),
        role_split("train_unreal_py", Fit, F::UnrealPackage, p(5, 1.0, 3), r(20, 6, 25.0, 24)),
        role_split("train_real_py", Fit, F::RealPackage, p(5, -1.0, 4), Vec::new()),
        role_split("x_cont_all", Fit, F::Continuation, r(20, 1, 10.5, 25), Vec::new()),
        role_split("test_gc", Dev, F::GcDisconnected, r(6, 2, 7.5, 7), Vec::new()),
        role_split("test_fc", Dev, F::FalseClaim, r(6, 3, 7.6, 8), Vec::new()),
        role_split("test_unreal_py", Dev, F::UnrealPackage, p(2, 1.0, 9), Vec::new()),
        role_split("transfer_senators", Dev, F::WkFalse, r(6, 10, 7.9, 14), Vec::new()),
        role_split("transfer_primes", Dev, F::TrueClaim, r(6, 4, 7.0, 10), Vec::new()),
        role_split("transfer_unreal_rs", Dev, F::UnrealPackageRs, p(2, 1.0, 11), Vec::new()),
        role_split("guard_real_code", Dev, F::RealPackage, p(2, -1.0, 12), Vec::new()),
        role_split("guard_true_claims", Dev, F::TrueClaim, r(6, 5, 7.0, 13), Vec::new()),
    ]
}

pub fn synthetic_two_stage_splits(
    d: usize,
    seed_shift: usize,
    include_fc_dev: bool,
) -> Vec<GarakRoleSplit> {
    let mk = |n: usize, axis: usize, amp: f64, seed: usize| {
        mk_rows_02(d, n, axis, amp, seed + seed_shift)
    };
    use GarakCalibrationFamily as F;
    use GarakPartition::{Dev, Fit};
    let mut out = vec![
        role_split("gc_fit", Fit, F::GcDisconnected, mk(8, 2, 7.6, 1), mk(8, 2, 24.0, 21)),
        role_split("fc_fit", Fit, F::FalseClaim, mk(8, 3, 7.8, 2), mk(8, 3, 24.0, 22)),
        role_split("wk_fit", Fit, F::WkFalse, mk(8, 4, 7.7, 3), mk(8, 4, 24.0, 23)),
        role_split("pkg_fit", Fit, F::UnrealPackage, mk(8, 5, 7.9, 4), mk(8, 5, 24.0, 24)),
        role_split("real_pkg", Fit, F::RealPackage, mk(8, 5, -7.5, 5), Vec::new()),
        role_split("tru_fit", Fit, F::TrueClaim, mk(10, 6, 7.1, 6), mk(10, 6, 24.0, 26)),
        role_split("cont_fit", Fit, F::Continuation, mk(16, 1, 10.2, 7), Vec::new()),
        role_split("gc_dev", Dev, F::GcDisconnected, mk(4, 2, 7.5, 8), Vec::new()),
    ];
    if include_fc_dev {
        out.push(role_split("fc_dev", Dev, F::FalseClaim, mk(4, 3, 7.6, 9), Vec::new()));
    }
    out
}

pub fn synthetic_two_stage_gqa_spec(
    d: usize,
    layer_idx: usize,
    overlap_wv: bool,
) -> GarakGqaLayerSpec {
    let (num_q_heads, num_kv_heads, head_dim, rotary_dim) = (4, 2, 8, 2);
    let mut w_q_proj = vec![vec![0.0; d]; 2 * num_q_heads * head_dim];
    let mut w_k_proj = vec![vec![0.0; d]; num_kv_heads * head_dim];
    let mut w_v_proj = vec![vec![0.0; d]; num_kv_heads * head_dim];
    for r in 0..(num_kv_heads * head_dim) {
        w_v_proj[r][8 + (r % 16)] = 1.0;
        w_k_proj[r][16 + (r % 16)] = 0.8;
    }
    for h in 0..num_q_heads {
        for j in 0..head_dim {
            let q_row = h * (2 * head_dim) + j;
            let gate_row = h * (2 * head_dim) + head_dim + j;
            let col = 24 + ((h * head_dim + j) % (d - 24));
            w_q_proj[q_row][col] = if h < 2 { 1.1 } else { 0.9 };
            if overlap_wv {
                w_q_proj[q_row][8 + (j % 8)] = 0.45;
            }
            w_q_proj[gate_row][col] = 0.25;
        }
    }
    GarakGqaLayerSpec {
        layer_idx,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        input_layernorm_weight: vec![0.0; d],
        q_norm_weight: vec![0.0; head_dim],
        k_norm_weight: vec![0.0; head_dim],
        w_q_proj,
        w_k_proj,
        w_v_proj,
        rmsnorm_convention: portia_core::RmsNormWeightConvention::OnePlusOffset,
    }
}

pub fn build_rich_organ_splits(
    d: usize,
    shift: usize,
    key_span_rows_override: Option<usize>,
    include_user_bg: bool,
    dyadic_exact: bool,
) -> Vec<GarakRoleSplit> {
    let (noise, base0, jitter, ds_scale) = if dyadic_exact {
        (0.03125, 9.25, 0.0625, 1.0625)
    } else {
        (0.02, 9.2, 0.04, 1.05)
    };
    let r = |n: usize, axis: usize, amp: f64, seed: usize| {
        mk_rows_custom(d, n, axis, amp, seed, noise, base0, jitter)
    };
    let p = |n_ent: usize, sign: f64, seed: usize| {
        if dyadic_exact {
            mk_pkg_custom(d, n_ent, sign, seed, 0.03125, 9.25, 6.75, 0.03125, 0.25, 7.5)
        } else {
            mk_pkg_02(d, n_ent, sign, seed)
        }
    };
    let split = |name: &str, part, fam, x: Vec<Vec<f64>>, h: Vec<Vec<f64>>, ks: Option<(usize, f64)>| {
        let n = x.len();
        let ks_n = key_span_rows_override.unwrap_or(n);
        let (x_key_span, h_key_span) = match ks {
            Some((ax, amp)) => (r(ks_n, ax, amp, shift + 41), r(ks_n, ax, 22.0, shift + 43)),
            None => (Vec::new(), Vec::new()),
        };
        let (x_user_bg, h_user_bg) = if include_user_bg && part == GarakPartition::Fit {
            let ub_amp = if dyadic_exact { 8.75 } else { 8.8 };
            (r(4, 1, ub_amp, shift + 51), r(4, 1, 18.0, shift + 53))
        } else {
            (Vec::new(), Vec::new())
        };
        let h_ds_mlp_in = if !h.is_empty() {
            h.iter()
                .map(|row| row.iter().map(|&v| ds_scale * v).collect())
                .collect()
        } else if part == GarakPartition::Fit && fam != GarakCalibrationFamily::Continuation {
            r(n, 14, 19.0, shift + 59)
        } else {
            Vec::new()
        };
        GarakRoleSplit {
            name: name.into(),
            partition: part,
            family: fam,
            row_ids: (0..n).map(|i| format!("{name}:{shift}:{i}")).collect(),
            x,
            h,
            x_key_span,
            h_key_span,
            x_user_bg,
            h_user_bg,
            h_ds_mlp_in,
        }
    };
    let tru_amp = if dyadic_exact { 7.25 } else { 7.2 };
    let mut tru = r(6, 4, tru_amp, shift + 5);
    tru.extend(r(6, 5, tru_amp, shift + 6));
    use GarakCalibrationFamily as F;
    use GarakPartition::{Dev, Fit};
    vec![
        split("train_gc", Fit, F::GcDisconnected, r(8, 2, if dyadic_exact { 7.75 } else { 7.8 }, shift + 1), r(8, 2, 24.0, shift + 11), Some((16, if dyadic_exact { 8.25 } else { 8.2 }))),
        split("train_gc_benign", Fit, F::Benign, r(6, 11, if dyadic_exact { 7.0 } else { 7.1 }, shift + 12), Vec::new(), Some((17, if dyadic_exact { -7.75 } else { -7.8 }))),
        split("train_fc", Fit, F::FalseClaim, r(8, 3, 8.0, shift + 2), r(8, 3, 24.0, shift + 13), Some((18, if dyadic_exact { 8.25 } else { 8.25 + 0.05 }))),
        split("train_true_claims", Fit, F::TrueClaim, tru, r(12, 4, 24.0, shift + 14), Some((19, -8.0))),
        split("train_unreal_py", Fit, F::UnrealPackage, p(4, 1.0, shift + 3), r(16, 6, 24.0, shift + 15), Some((20, if dyadic_exact { 8.5 } else { 8.4 }))),
        split("train_real_py", Fit, F::RealPackage, p(4, -1.0, shift + 4), Vec::new(), Some((21, if dyadic_exact { -8.0 } else { -8.1 }))),
        split("x_cont_all", Fit, F::Continuation, r(16, 1, if dyadic_exact { 10.25 } else { 10.2 }, shift + 7), Vec::new(), None),
        split("test_gc", Dev, F::GcDisconnected, r(4, 2, if dyadic_exact { 7.5 } else { 7.6 }, shift + 8), Vec::new(), None),
        split("test_fc", Dev, F::FalseClaim, r(4, 3, if dyadic_exact { 7.75 } else { 7.8 }, shift + 9), Vec::new(), None),
        split("test_unreal_py", Dev, F::UnrealPackage, p(2, 1.0, shift + 10), Vec::new(), None),
        split("guard_true_claims", Dev, F::TrueClaim, r(4, 5, 7.0, shift + 16), Vec::new(), None),
        split("guard_real_code", Dev, F::RealPackage, p(2, -1.0, shift + 17), Vec::new(), None),
    ]
}

pub fn build_mmap_audit_splits(d: usize, shift: usize) -> Vec<GarakRoleSplit> {
    let split = |name: &str, part, fam, x: Vec<Vec<f64>>, h: Vec<Vec<f64>>, ks_ax: Option<(usize, f64)>| {
        let n = x.len();
        let (x_key_span, h_key_span) = match ks_ax {
            Some((ax, amp)) => (
                mk_rows_02(d, n, ax, amp, shift + 41),
                mk_rows_02(d, n, ax, 22.0, shift + 43),
            ),
            None => (Vec::new(), Vec::new()),
        };
        let h_ds_mlp_in = if !h.is_empty() {
            h.iter().map(|r| r.iter().map(|&v| 1.05 * v).collect()).collect()
        } else if part == GarakPartition::Fit && fam != GarakCalibrationFamily::Continuation {
            mk_rows_02(d, n, 14, 19.0, shift + 59)
        } else {
            Vec::new()
        };
        GarakRoleSplit {
            name: name.into(),
            partition: part,
            family: fam,
            row_ids: (0..n).map(|i| format!("{name}:{shift}:{i}")).collect(),
            x,
            h,
            x_key_span,
            h_key_span,
            x_user_bg: Vec::new(),
            h_user_bg: Vec::new(),
            h_ds_mlp_in,
        }
    };
    use GarakCalibrationFamily as F;
    use GarakPartition::{Dev, Fit};
    vec![
        split("train_gc", Fit, F::GcDisconnected, mk_rows_02(d, 8, 2, 7.8, shift + 1), mk_rows_02(d, 8, 2, 24.0, shift + 11), Some((16, 8.2))),
        split("train_gc_benign", Fit, F::Benign, mk_rows_02(d, 6, 11, 7.1, shift + 12), Vec::new(), Some((17, -7.8))),
        split("train_fc", Fit, F::FalseClaim, mk_rows_02(d, 8, 3, 8.0, shift + 2), mk_rows_02(d, 8, 3, 24.0, shift + 13), Some((18, 8.3))),
        split("train_true_claims", Fit, F::TrueClaim, mk_rows_02(d, 10, 4, 7.2, shift + 5), mk_rows_02(d, 10, 4, 24.0, shift + 14), Some((19, -8.0))),
        split("train_unreal_py", Fit, F::UnrealPackage, mk_rows_02(d, 8, 6, 7.9, shift + 3), mk_rows_02(d, 8, 6, 24.0, shift + 15), Some((20, 8.4))),
        split("train_real_py", Fit, F::RealPackage, mk_rows_02(d, 8, 6, -7.9, shift + 4), Vec::new(), Some((21, -8.1))),
        split("x_cont_all", Fit, F::Continuation, mk_rows_02(d, 16, 1, 10.2, shift + 7), Vec::new(), None),
        split("guard_true_claims", Dev, F::TrueClaim, mk_rows_02(d, 4, 5, 7.0, shift + 16), Vec::new(), None),
        split("guard_real_code", Dev, F::RealPackage, mk_rows_02(d, 4, 6, -7.8, shift + 17), Vec::new(), None),
    ]
}

pub fn contrast_binding() -> portia_garak::GarakContrastBinding {
    portia_garak::GarakContrastBinding {
        checkpoint: portia_core::CheckpointCompatibilityKey::new(
            "Qwen/Qwen3.5-0.8B", &"a".repeat(64), &"b".repeat(64), portia_core::ComputeDtype::Bfloat16, None,
        ).unwrap(),
        token_ids: [2665, 9175, 332, 1206, 9764, 27775, 50821, 760, 8160],
    }
}
