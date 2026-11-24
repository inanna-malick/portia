//! Scale-aware (`d = 1024 / 2048 / 2560`) conic diode calibration & class-balanced
//! (`20:1` `Probe : Write`) stratified prototype compression invariants.

use portia_compiler::numerics::sod::ChordalAngleRad;
use portia_compiler::numerics::stratify::stratified_centroid_prototypes;
use portia_compiler::numerics::{dot_f64, l2_norm, normalize_unit_vec, StateMatrix};
use portia_compiler::solvers::swiglu::ternary::{compile_coupled_ternary_pair, CursorPolarity};
use portia_compiler::solvers::conic::scale::{
    class_balanced_quotas, inverse_frequency_weights, negative_row_budget, nullspace_slack_budget,
    positive_row_budget, REFERENCE_HIDDEN_DIM,
};
use portia_compiler::solvers::{NullspacePolicy, V2SolverConfig};

const SCALES: [usize; 3] = [1024, 2048, 2560];
const N_PROBE: usize = 2000;
const N_BACKROUND: usize = 4;

/// Deterministic pseudo-uniform value in `[-0.5, 0.5)` (no RNG dependency, byte-stable).
fn jitter(r: usize, j: usize) -> f64 {
    let mut h = (r as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 29;
    ((h % 1_000_003) as f64) / 1_000_003.0 - 0.5
}

/// Add an isotropic nuisance component of total L2 norm `iso` (schema-width / prompt-length
/// direction drift that does not carry obligation identity).
fn add_isotropic_nuisance(v: &mut [f64], salt: usize, iso: f64) {
    let d = v.len();
    let mut g: Vec<f64> = (0..d).map(|j| jitter(salt + 11 * j, j * 7 + 3)).collect();
    let n = l2_norm(&g).max(1e-12);
    for (vj, gj) in v.iter_mut().zip(g.iter_mut()) {
        *vj += *gj * (iso / n);
    }
}

/// `(rare Write positive row, pooled off-cursor rows, per-row stratum)`
/// strata: `0 = Probe` (`20x` per wide-schema episode), `2 = background`.
fn imbalanced_capture(d: usize, n_probe: usize, n_bg: usize) -> (Vec<f64>, StateMatrix, Vec<usize>) {
    let mut x_write = vec![0.0; d];
    x_write[0] = 3.0;
    x_write[1] = 2.2;
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(n_probe + n_bg);
    let mut strata: Vec<usize> = Vec::with_capacity(n_probe + n_bg);
    for r in 0..n_probe {
        let mut v = vec![0.0; d];
        v[0] = 3.0;
        v[1] = -2.0 + 0.15 * ((r % 7) as f64 - 3.0);
        add_isotropic_nuisance(&mut v, r + 1, 2.0);
        rows.push(v);
        strata.push(0);
    }
    for r in 0..n_bg {
        let mut v = vec![0.0; d];
        v[0] = -2.4;
        v[1] = -1.1;
        add_isotropic_nuisance(&mut v, 5000 + r, 2.0);
        rows.push(v);
        strata.push(2);
    }
    (
        x_write,
        StateMatrix::from_rows("off_cursor", &rows).expect("off rows"),
        strata,
    )
}

#[test]
fn test_scale_aware_config_bounds_row_capacity_and_scales_penalties() {
    let mut prev: Option<V2SolverConfig> = None;
    for d in SCALES {
        let cfg = V2SolverConfig::for_hidden_dim(d, positive_row_budget(d), negative_row_budget(d));
        // Diode gate targets are SiLU physics, not geometry: identical at every width.
        let base = V2SolverConfig::default();
        assert!((cfg.g_pos_target - base.g_pos_target).abs() < 1e-12);
        assert!((cfg.g_neg_ceiling + 8.0).abs() < 1e-12);
        assert!((cfg.g_pos_band - base.g_pos_band).abs() < 1e-12);

        // Row budgets are strictly linear in `d`: `N_eff / d` can never grow with the model scale.
        assert_eq!(negative_row_budget(d) * 3, (d / 2) * 3);
        assert_eq!(negative_row_budget(d), d / 2);
        assert!(negative_row_budget(d) * 3 <= 2 * d, "row-space reduction budget");
        assert!(negative_row_budget(d) * 2 == d && positive_row_budget(d) * 8 == d);
        // Solver feasibility budget: on + off rows still fit the exact `w = U z` reduction.
        let on = positive_row_budget(d);
        let off = negative_row_budget(d);
        assert!((on + off) * 3 <= 2 * d, "{on} + {off} breaks m_cand * 3 <= 2d");

        for v in [
            cfg.trust_radius,
            cfg.lambda_ridge,
            cfg.gamma_within_cov,
        ] {
            assert!(v.is_finite() && v > 0.0, "non-finite calibration at d={d}");
        }
        if let Some(p) = prev {
            assert!(cfg.trust_radius >= p.trust_radius);
            assert!(cfg.gamma_within_cov >= p.gamma_within_cov);
            assert!(cfg.lambda_ridge >= p.lambda_ridge);
        }
        prev = Some(cfg);
        assert!((nullspace_slack_budget(d, 0.25) - 0.25 * (REFERENCE_HIDDEN_DIM as f64 / d as f64).sqrt()).abs() < 1e-12);
    }
    // Crowding above the calibrated reference raises the ridge and the trust region.
    let crowded = V2SolverConfig::for_hidden_dim(REFERENCE_HIDDEN_DIM, 1, 4 * REFERENCE_HIDDEN_DIM);
    let reference = V2SolverConfig::for_hidden_dim(REFERENCE_HIDDEN_DIM, 1, REFERENCE_HIDDEN_DIM / 2);
    assert!(crowded.lambda_ridge > reference.lambda_ridge);
    assert!(crowded.trust_radius > reference.trust_radius);
    // Dynamic-span slack tightens as `d` grows (preserved rank is `d`-independent).
    let slack = V2SolverConfig::dynamic_span_with_slack(0.25);
    let scaled = V2SolverConfig::scaled_with(&slack, 2560, 1, 1280);
    match scaled.nullspace_policy {
        NullspacePolicy::BoundedSocSlack { max_l2_leak } => assert!(max_l2_leak < 0.25 && max_l2_leak > 0.0),
        NullspacePolicy::StrictZeroCone => panic!("slack policy lost under scaling"),
    }
}

#[test]
fn test_class_balanced_prototypes_never_drop_rare_transition_strata() {
    // 16 wide-schema episodes: 4800 Probe, 100 Read, 60 Ask, 20 Write, 10 Result, 10 Abstain.
    let freq = [(0usize, 4800usize), (1, 100), (2, 60), (3, 20), (4, 10), (5, 10)];
    let mut strata: Vec<usize> = Vec::new();
    for &(class, n) in &freq {
        strata.extend(std::iter::repeat_n(class, n));
    }
    let budget = negative_row_budget(1024);
    let quotas = class_balanced_quotas(&strata, budget);
    assert_eq!(quotas.len(), freq.len(), "every stratum keeps a quota");
    let total: usize = quotas.iter().map(|&(_, q)| q).sum();
    assert!(total <= budget, "prototype budget exceeded: {total} > {budget}");
    assert!(total >= budget.min(strata.len()) - 1);
    for &(class, n) in &freq {
        let q = quotas.iter().find(|(c, _)| *c == class).map(|&(_, q)| q).unwrap_or(0);
        assert!(q >= 1, "stratum {class} starved");
        assert!(q <= n, "stratum {class} quota {q} exceeds its {n} rows");
        if n <= budget / 8 {
            assert_eq!(q, n, "rare stratum {class} must be retained row-for-row");
        }
    }
    // Inverse-frequency weights: one rare Write row outweighs ~240 Probe rows.
    let w = inverse_frequency_weights(&strata);
    let w_probe = w[strata.iter().position(|&s| s == 0).unwrap()];
    let w_write = w[strata.iter().position(|&s| s == 3).unwrap()];
    assert!(w_write / w_probe > 200.0, "inverse-frequency weighting is inert");
    // Uniform stride subsampling at the same budget would keep only a handful of Write rows.
    let stride = strata.len() / budget;
    let naive_kept = strata.iter().step_by(stride).filter(|&&s| s == 3).count();
    assert!(naive_kept < 20, "baseline comparison invalid ({naive_kept})");
}

#[test]
fn test_imbalanced_probe_vs_write_diode_preserves_margin_at_all_scales() {
    for d in SCALES {
        let (x_write, off_raw, neg_strata) = imbalanced_capture(d, N_PROBE, N_BACKROUND);
        let budget = negative_row_budget(d);
        assert!(
            off_raw.nrows() * 3 > 2 * d,
            "capture must be crowded enough to need compression at d={d}"
        );
        let proto = stratified_centroid_prototypes("off_proto", &off_raw, &neg_strata, budget)
            .expect("prototype compression");
        assert!(proto.matrix.nrows() <= budget);
        assert!((proto.matrix.nrows() + positive_row_budget(d)) * 3 <= 2 * d);
        assert!(proto.compression_ratio > 1.0);

        let on = StateMatrix::from_rows("on_cursor", std::slice::from_ref(&x_write)).expect("on row");
        let res = StateMatrix::from_rows("pos_res", std::slice::from_ref(&x_write)).expect("res row");
        let cfg = V2SolverConfig::for_hidden_dim(d, on.nrows(), proto.matrix.nrows());
        let target = normalize_unit_vec(&{
            let mut t = vec![0.0; d];
            t[1] = 1.0;
            t
        })
        .expect("target dir");
        let pair = compile_coupled_ternary_pair(
            "write_after_read",
            0,
            1,
            &on,
            &[CursorPolarity::PlusOne],
            &res,
            &proto.matrix,
            &target,
            ChordalAngleRad::new(0.74),
            None,
            None,
            &cfg,
        )
        .expect("imbalanced 20:1 diode must stay feasible");

        // Rare `Write` / `ALLOW -> Write` row keeps its full positive firing margin.
        assert!(
            pair.min_pos_gate_bf16 >= cfg.g_pos_target - cfg.g_pos_band - 0.02,
            "d={d} positive margin collapsed: {}",
            pair.min_pos_gate_bf16
        );
        // Reverse-bias diode still clamps every prototype row past the `-8.0` trough.
        assert!(
            pair.max_neg_gate_bf16 <= cfg.g_neg_ceiling + 1e-3,
            "d={d} negative ceiling violated: {}",
            pair.max_neg_gate_bf16
        );

        // Zero-background leakage survives compression: the hard `-8.0` ceiling holds on the
        // prototypes, and every row folded into a prototype stays silenced on the far side of the
        // `SiLU(-2.0) = -0.238` trough (inside the `0.25` Margin & Rank Guard leak ceiling).
        let w_gate: Vec<f64> = pair.radial_slot.w_gate.iter().map(|b| b.to_f64()).collect();
        let mut worst_raw = f64::NEG_INFINITY;
        for r in 0..off_raw.nrows() {
            worst_raw = worst_raw.max(dot_f64(off_raw.row(r), &w_gate));
        }
        assert!(
            worst_raw <= -2.0,
            "d={d} compressed prototypes leak past the SiLU trough on raw rows: {worst_raw}"
        );
        let g_write = dot_f64(&x_write, &w_gate);
        assert!(
            g_write >= cfg.g_pos_target - cfg.g_pos_band,
            "d={d} rare Write row not promoted: {g_write}"
        );
    }
}

#[test]
fn test_stratified_prototypes_keep_low_norm_tail_rows_verbatim() {
    // Hound counter-example: the centroid of `x_1 = (1,0)`, `x_2 = (10,0)` is `(5.5,0)`, so a
    // prototype-feasible `w·c = -8` only forces `w·x_1 = -1.45` — inside the `SiLU(-2) = -0.238`
    // leak band. Compressing a collinear tail of `1x .. 50x` rows must therefore retain the
    // lowest-norm row verbatim instead of spending every prototype on rescaled centroids.
    let d = 8;
    let mut rows: Vec<Vec<f64>> = Vec::new();
    for scale in [1.0, 10.0, 20.0, 30.0, 40.0, 50.0] {
        let mut v = vec![0.0; d];
        v[0] = scale;
        rows.push(v);
    }
    let mat = StateMatrix::from_rows("tail_rows", &rows).expect("tail rows");
    let strata = vec![0usize; rows.len()];
    let protos_of = |budget: usize| -> Vec<Vec<f64>> {
        let p = stratified_centroid_prototypes("tail_proto", &mat, &strata, budget).expect("tail");
        (0..p.matrix.nrows()).map(|r| p.matrix.row(r).to_vec()).collect()
    };

    let two = protos_of(2);
    assert_eq!(two.len(), 2);
    assert!(
        two.contains(&rows[0]),
        "lowest-norm tail row must survive verbatim, got {two:?}"
    );
    // Tightest separating gate vector over the prototype set silences every folded raw row.
    let p_min = two.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
    let w0 = -8.0 / p_min;
    for r in 0..mat.nrows() {
        assert!(
            w0 * dot_f64(mat.row(r), &{
                let mut e = vec![0.0; d];
                e[0] = 1.0;
                e
            }) <= -8.0 + 1e-12,
            "raw row {r} leaks past the -8.0 cone after compression"
        );
    }
    // Centroid-only compression (the audited failure mode) leaves that same row at `-0.32`.
    let centroid0 = rows.iter().map(|r| r[0]).sum::<f64>() / rows.len() as f64;
    assert!(
        -8.0 / centroid0 > -2.0,
        "centroid-only baseline is not a leak demonstration"
    );

    // Wider quotas keep both extreme rank endpoints alongside the interior centroid.
    let three = protos_of(3);
    assert!(three.contains(&rows[0]), "min-norm endpoint retained");
    assert!(three.contains(&rows[5]), "max-projection endpoint retained");
}

#[test]
fn test_stratified_compression_is_identity_inside_budget_and_deterministic() {
    let (_, off, strata) = imbalanced_capture(64, 12, 3);
    let inside = stratified_centroid_prototypes("inside", &off, &strata, 512).expect("identity");
    assert_eq!(inside.matrix, off);
    assert_eq!(inside.strata, strata);
    assert!((inside.compression_ratio - 1.0).abs() < 1e-12);
    // Pass-through reports the allocation it actually applied (`q_c == n_c`), not a re-derived
    // `class_balanced_quotas` split at the requested budget.
    assert_eq!(inside.quotas, vec![(0, 12), (2, 3)]);

    let a = stratified_centroid_prototypes("a", &off, &strata, 6).expect("compressed");
    let b = stratified_centroid_prototypes("b", &off, &strata, 6).expect("compressed");
    assert_eq!(a.matrix, b.matrix, "prototype selection must be deterministic");
    assert_eq!(a.strata, b.strata);
    assert!(a.matrix.nrows() <= 6);
    assert!(a.matrix.nrows() >= 2, "both strata keep a prototype");
    assert!(a.matrix.as_slice().iter().all(|v| v.is_finite()));
    let mut counts = std::collections::BTreeMap::<usize, usize>::new();
    for &s in &a.strata {
        *counts.entry(s).or_insert(0) += 1;
    }
    assert_eq!(counts.keys().copied().collect::<Vec<_>>(), vec![0, 2]);
}

#[test]
fn intra_phase_chordal_cosine_measures_the_compiled_push_not_a_constant() {
    use half::bf16;
    use portia_compiler::phase_mmu::intra_phase_min_positive_chordal_cosine;
    use portia_compiler::wire::CompiledSlotBf16;

    let d = 8usize;
    let on = StateMatrix::from_rows("on", &[vec![1.0; d]]).unwrap();
    let target = vec![1.0_f64; d];
    let slot = |wd: f32| CompiledSlotBf16 {
        slot_offset: 0,
        w_gate: vec![bf16::from_f32(1.0); d],
        w_up: vec![bf16::from_f32(1.0); d],
        w_down: vec![bf16::from_f32(wd); d],
    };
    // Falsifies the old hardcoded `1.0`: an inverted write leg measures `-1`, not `+1`.
    assert!(intra_phase_min_positive_chordal_cosine(&slot(1.0), &on, &target) > 0.99);
    assert!(intra_phase_min_positive_chordal_cosine(&slot(-1.0), &on, &target) < -0.99);
    // A degenerate (zero) target measures nothing => honest `0.0`, never a credit.
    assert_eq!(intra_phase_min_positive_chordal_cosine(&slot(1.0), &on, &[0.0; 8]), 0.0);
}

#[test]
fn test_class_balanced_quotas_and_stratified_prototypes_never_overshoot_budget() {
    // `6` strata against `budget = 4`: one reserved prototype each would return `6` prototypes.
    let mut strata: Vec<usize> = Vec::new();
    for class in 0..6usize {
        strata.extend(std::iter::repeat_n(class, 1 + class));
    }
    let quotas = class_balanced_quotas(&strata, 4);
    assert_eq!(quotas.iter().map(|&(_, q)| q).sum::<usize>(), 4);
    assert_eq!(
        quotas.iter().map(|&(c, _)| c).collect::<Vec<_>>(),
        vec![2, 3, 4, 5]
    );

    // `8` strata x `5` rows against `budget = 4` must compress to `4` rows while keeping `0` / fitting pass-throughs.
    let mut wide: Vec<usize> = Vec::new();
    for class in 0..8usize {
        wide.extend(std::iter::repeat_n(class, 5));
    }
    let mat = StateMatrix::from_rows(
        "eight_strata",
        &(0..wide.len())
            .map(|i| vec![1.0 + i as f64, (i % 3) as f64])
            .collect::<Vec<_>>(),
    )
    .expect("eight strata rows");
    let proto = stratified_centroid_prototypes("overshoot", &mat, &wide, 4).expect("compressed");
    assert_eq!((proto.matrix.nrows(), proto.strata.len(), proto.quotas.len()), (4, 4, 4));
    assert!(proto.compression_ratio > 1.0);
    assert_eq!(
        stratified_centroid_prototypes("nocompress", &mat, &wide, 0).unwrap().matrix.nrows(),
        mat.nrows()
    );
    assert_eq!(
        stratified_centroid_prototypes("fits", &mat, &wide, 40).unwrap().matrix.nrows(),
        mat.nrows()
    );
    let fits = class_balanced_quotas(&wide, 40);
    assert_eq!((fits.iter().map(|&(_, q)| q).sum::<usize>(), fits.len()), (40, 8));
}
