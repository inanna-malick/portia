//! Adversarial property-test and boundary-cliff suite for Brick `2B3a`:
//! - `discovery::sibling_cov`: weighted centered midpoint covariance `G_pair = P_perp G_raw P_perp`,
//!   `DevGuard` partition rejection, planted-intent spike immunity, and strict `PreDivergenceCursor`
//!   extraction without post-divergence fallback (`MissingPreDivergenceCursor`).
//! - `concolic::sham_c1`: placement-matched random-direction `sham_c1` controls across
//!   `WidenedSwiglu`, `NativeSlotReplace`, and `ProtectedDenseOrVocab` (rejecting Qwen3 FIM IDs
//!   `151659..=151664` and OOB IDs `>= 151_936`).
//! - `concolic::label_permuted`: `SplitMix64` deterministic `n / 2`-per-stratum twin reversal
//!   (`>= 2` unique families per stratum) and `LabelPermutedValidity` receipt cliffs.

use portia_compiler::concolic::label_permuted::{
    build_stratified_label_permuted_fit_split, certify_label_permuted_control_receipt,
    LabelPermutedControlReceipt, LabelPermutedValidity, TwinFamilyFitGroup,
};
use portia_compiler::concolic::sham_c1::{
    compile_placement_matched_sham_c1, ShamC1ControlReceipt, ShamC1PlacementSpec,
};
use portia_compiler::discovery::sibling_cov::{
    extract_strict_pre_divergence_cursors, fit_weighted_sibling_midpoint_covariance,
    SiblingMidpointCovarianceReceipt, SiblingObservationSplit, SiblingPairObservation,
};
use portia_compiler::error::V2CompilerError;
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::{dot_f64, l2_norm, SplitMix64, StateMatrix};
use portia_compiler::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::bpe::{QWEN3_FIM_PROTECTED_IDS, QWEN3_TOOL_TOKEN_IDS};
use portia_core::{CartridgeBank, LayerIndex, Mode, WireBankKey};
use proptest::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

/// Independent reference model for `G_pair = P_perp G_raw P_perp`:
/// computes `m_i = 0.5 * (post^+_i + post^-_i)`, subtracts weighted centroid `m_bar`,
/// projects centered midpoints orthogonal to `q_intent`, and accumulates
/// `Σ w_i u_i u_i^T / Σ w_i`.
fn oracle_g_pair(
    pairs: &[SiblingPairObservation],
    hidden_dim: usize,
    q_intent: Option<&OrthonormalSubspace>,
) -> (Vec<f64>, f64, f64) {
    let total_w: f64 = pairs.iter().map(|p| p.world_weight).sum();
    let midpoints: Vec<Vec<f64>> = pairs
        .iter()
        .map(|p| {
            let pos = p.post_divergence_pos_mean.as_ref().expect("pos mean");
            let neg = p.post_divergence_neg_mean.as_ref().expect("neg mean");
            pos.iter()
                .zip(neg.iter())
                .map(|(&a, &b)| 0.5 * (a + b))
                .collect()
        })
        .collect();

    let mut mean_mid = vec![0.0_f64; hidden_dim];
    for (p, m) in pairs.iter().zip(midpoints.iter()) {
        let alpha = p.world_weight / total_w;
        for (mu_j, &m_j) in mean_mid.iter_mut().zip(m.iter()) {
            *mu_j += alpha * m_j;
        }
    }

    let mut g_flat = vec![0.0_f64; hidden_dim * hidden_dim];
    for (p, m) in pairs.iter().zip(midpoints.iter()) {
        let centered: Vec<f64> = m
            .iter()
            .zip(mean_mid.iter())
            .map(|(&mj, &muj)| mj - muj)
            .collect();
        let proj = match q_intent {
            Some(q) => q.project_out(&centered),
            None => centered,
        };
        let alpha = p.world_weight / total_w;
        for r in 0..hidden_dim {
            for c in 0..hidden_dim {
                g_flat[r * hidden_dim + c] += alpha * proj[r] * proj[c];
            }
        }
    }
    let trace: f64 = (0..hidden_dim).map(|j| g_flat[j * hidden_dim + j]).sum();
    (g_flat, total_w, trace)
}

/// Deterministic `proptest` strategy for an orthonormal subspace of rank `<= max_rank` in `R^d`.
fn arb_subspace(hidden_dim: usize, max_rank: usize) -> impl Strategy<Value = OrthonormalSubspace> {
    (1usize..=max_rank.max(1), any::<u64>()).prop_map(move |(r, seed)| {
        let mut rng = SplitMix64::new(seed);
        let mut rows = Vec::with_capacity(r);
        for k in 0..r {
            let mut v = rng.randn_vec(hidden_dim);
            v[k % hidden_dim] += 3.0;
            rows.push(v);
        }
        let mat = StateMatrix::from_rows("arb_subspace", &rows).expect("valid subspace rows");
        OrthonormalSubspace::from_row_space_svd("arb_subspace", &mat, 1e-6, r)
            .expect("valid svd subspace")
    })
}

/// `proptest` strategy for `CalibrationFit` `SiblingPairObservation` slices with arbitrary positive weights.
fn arb_pairs(
    hidden_dim: usize,
    min_pairs: usize,
    max_pairs: usize,
) -> impl Strategy<Value = Vec<SiblingPairObservation>> {
    (min_pairs..=max_pairs, any::<u64>()).prop_map(move |(n, seed)| {
        let mut rng = SplitMix64::new(seed);
        (0..n)
            .map(|i| {
                let weight = 0.1 + 4.9 * rng.next_f64();
                SiblingPairObservation {
                    pair_id: format!("pair_{i}"),
                    split: SiblingObservationSplit::CalibrationFit,
                    world_weight: weight,
                    k_div: Some(i % 5),
                    layer_idx: None,
                    hook_point: None,
                    pre_divergence_pos_row: Some(rng.randn_vec(hidden_dim)),
                    pre_divergence_neg_row: Some(rng.randn_vec(hidden_dim)),
                    post_divergence_pos_mean: Some(rng.randn_vec(hidden_dim)),
                    post_divergence_neg_mean: Some(rng.randn_vec(hidden_dim)),
                }
            })
            .collect()
    })
}

/// Construct a valid multi-bank + `permanent_static` `WireCartridgeManifestJson` (`d` hidden dim,
/// supported on coordinates `4..d` so `span(e_0..e_3)` is clean) along with its flattened vector.
fn sample_manifest(hidden_dim: usize, seed: u64) -> (WireCartridgeManifestJson, Vec<f64>) {
    let mut rng = SplitMix64::new(seed);
    let make_slot = |rng: &mut SplitMix64, slot_lo: usize, span: usize| -> WireSlotEntryJson {
        let zero_head = |mut v: Vec<f64>| -> Vec<f64> {
            for x in v.iter_mut().take(4.min(hidden_dim)) {
                *x = 0.0;
            }
            v
        };
        let mut w_gate = Vec::with_capacity(span);
        let mut w_up = Vec::with_capacity(span);
        for _ in 0..span {
            w_gate.push(
                zero_head(rng.randn_vec(hidden_dim))
                    .into_iter()
                    .map(|v| half::bf16::from_f64(0.35 * v).to_f32())
                    .collect(),
            );
            w_up.push(
                zero_head(rng.randn_vec(hidden_dim))
                    .into_iter()
                    .map(|v| half::bf16::from_f64(0.35 * v).to_f32())
                    .collect(),
            );
        }
        let mut w_down = vec![vec![0.0_f32; span]; hidden_dim];
        for s in 0..span {
            for (r, wd_row) in w_down.iter_mut().enumerate().take(hidden_dim).skip(4) {
                let v = rng.randn_vec(1)[0];
                let bump = if r == s + 4 { 0.5 } else { 0.0 };
                wd_row[s] = half::bf16::from_f64(0.25 * v + bump).to_f32();
            }
        }
        WireSlotEntryJson {
            slot_lo,
            slot_hi: slot_lo + span,
            w_gate,
            w_up,
            w_down,
            ..Default::default()
        }
    };

    let mut manifest = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3.5-0.8B-Base".to_string()),
        base_intermediate_size: 256,
        widened_slots: 8,
        ..Default::default()
    };
    manifest
        .permanent_static
        .insert(LayerIndex::new(17), vec![make_slot(&mut rng, 256, 2)]);
    manifest
        .banks
        .entry(WireBankKey(CartridgeBank::OrientTrunk))
        .or_default()
        .insert(LayerIndex::new(22), vec![make_slot(&mut rng, 258, 2)]);
    manifest
        .banks
        .entry(WireBankKey(CartridgeBank::ModePlan(Mode::Probe)))
        .or_default()
        .insert(LayerIndex::new(22), vec![make_slot(&mut rng, 260, 1)]);
    manifest
        .verify_schema_integrity()
        .expect("sample_manifest must be schema-valid");

    let flat = flatten_manifest_params(&manifest);
    (manifest, flat)
}

fn flatten_manifest_params(manifest: &WireCartridgeManifestJson) -> Vec<f64> {
    let mut out = Vec::new();
    let push_entry = |out: &mut Vec<f64>, e: &WireSlotEntryJson| {
        for r in &e.w_gate {
            out.extend(r.iter().map(|&v| f64::from(v)));
        }
        for r in &e.w_up {
            out.extend(r.iter().map(|&v| f64::from(v)));
        }
        for r in &e.w_down {
            out.extend(r.iter().map(|&v| f64::from(v)));
        }
    };
    for entries in manifest.permanent_static.values() {
        for e in entries {
            push_entry(&mut out, e);
        }
    }
    for layers in manifest.banks.values() {
        for entries in layers.values() {
            for e in entries {
                push_entry(&mut out, e);
            }
        }
    }
    out
}

/// `proptest` strategy for multi-stratum `TwinFamilyFitGroup` sets where each stratum has `2..=6`
/// unique families (covering both even and odd stratum sizes) and distinct marker coordinates.
fn arb_strata(hidden_dim: usize) -> impl Strategy<Value = Vec<TwinFamilyFitGroup>> {
    (
        prop::collection::vec(2usize..=6, 2..=4),
        any::<u64>(),
    )
        .prop_map(move |(sizes, seed)| {
            let mut rng = SplitMix64::new(seed);
            let mut groups = Vec::new();
            let mut global_idx = 1usize;
            for (s_idx, n_fam) in sizes.into_iter().enumerate() {
                let stratum_key = format!("renderer_{}:genre_{}", s_idx % 2, s_idx);
                for f_idx in 0..n_fam {
                    let n_t = 1 + rng.next_usize(3);
                    let n_l = 1 + rng.next_usize(3);
                    let mut t_rows = Vec::with_capacity(n_t);
                    for r in 0..n_t {
                        let mut v = rng.randn_vec(hidden_dim);
                        v[0] = (global_idx * 100 + r) as f64;
                        v[1] = 1.0;
                        t_rows.push(v);
                    }
                    let mut l_rows = Vec::with_capacity(n_l);
                    for r in 0..n_l {
                        let mut v = rng.randn_vec(hidden_dim);
                        v[0] = -((global_idx * 100 + r) as f64);
                        v[1] = -1.0;
                        l_rows.push(v);
                    }
                    groups.push(TwinFamilyFitGroup {
                        family_id: format!("fam_s{s_idx}_f{f_idx}"),
                        stratum_key: stratum_key.clone(),
                        target_arm_states: StateMatrix::from_rows("target_arm", &t_rows)
                            .expect("target_arm"),
                        lookalike_arm_states: StateMatrix::from_rows("lookalike_arm", &l_rows)
                            .expect("lookalike_arm"),
                    });
                    global_idx += 1;
                }
            }
            groups
        })
}

// ============================================================================
// 1. `discovery::sibling_cov` — Proptests, Planted Spike Immunity, & Guards
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn prop_g_pair_matches_projected_midpoint_oracle_and_annihilates_q_intent(
        pairs in arb_pairs(16, 3, 9),
        q_intent in prop::option::of(arb_subspace(16, 3)),
        max_nuisance_rank in 1usize..=5,
    ) {
        let d = 16;
        let (g_mat, receipt) = fit_weighted_sibling_midpoint_covariance(
            &pairs,
            d,
            q_intent.as_ref(),
            max_nuisance_rank,
        )
        .expect("CalibrationFit pairs must succeed");

        prop_assert_eq!(g_mat.nrows(), d);
        prop_assert_eq!(g_mat.hidden_dim(), d);
        prop_assert_eq!(receipt.num_fit_pairs_used, pairs.len());
        prop_assert_eq!(receipt.hidden_dim, d);
        prop_assert!(receipt.nuisance_basis.rank() <= max_nuisance_rank);
        prop_assert_eq!(receipt.nuisance_basis.hidden_dim(), d);

        let (oracle_flat, oracle_w, oracle_tr) = oracle_g_pair(&pairs, d, q_intent.as_ref());
        let scale = oracle_tr.abs().max(1.0);
        prop_assert!((receipt.total_weight - oracle_w).abs() <= 1e-9 * oracle_w.max(1.0));
        prop_assert!((receipt.trace_g_pair - oracle_tr).abs() <= 1e-8 * scale);

        for r in 0..d {
            for c in 0..d {
                let got = g_mat.row(r)[c];
                let exp = oracle_flat[r * d + c];
                prop_assert!(
                    (got - exp).abs() <= 1e-8 * scale,
                    "G_pair[{r},{c}] = {got} != oracle {exp}"
                );
                // Symmetry: G_pair == G_pair^T
                prop_assert!((got - g_mat.row(c)[r]).abs() <= 1e-10 * scale);
            }
        }

        // PSD quadratic form check: v^T G_pair v >= 0
        for probe_idx in 0..4usize {
            let mut rng = SplitMix64::new(0xBEEF_0000 + probe_idx as u64);
            let v = rng.randn_vec(d);
            let gv = g_mat.matvec(&v).expect("matvec");
            let quad = dot_f64(&v, &gv);
            prop_assert!(quad >= -1e-9 * scale, "G_pair must be PSD, got v^T G v = {quad}");
        }

        // Exact nullspace annihilation on q_intent for both G_pair and nuisance_basis:
        if let Some(ref qi) = q_intent {
            for col_idx in 0..qi.rank() {
                let q_col = qi.basis_col(col_idx);
                let gq = g_mat.matvec(q_col).expect("G_pair * q_col");
                prop_assert!(
                    l2_norm(&gq) <= 1e-8 * scale,
                    "G_pair failed to annihilate q_intent col {col_idx}: ||G q|| = {}",
                    l2_norm(&gq)
                );
            }
            for nb_col in 0..receipt.nuisance_basis.rank() {
                let leak = qi.leakage_norm(receipt.nuisance_basis.basis_col(nb_col));
                prop_assert!(
                    leak <= 1e-6,
                    "nuisance_basis col {nb_col} leaked into q_intent: {leak}"
                );
            }
        }
    }
}

#[test]
fn g_pair_ignores_massive_intent_spike_and_rejects_dev_guard_or_bad_inputs() {
    let d = 12;
    // q_intent = span(e_0, e_1); planted nuisance = span(e_2, e_3).
    let mut e0 = vec![0.0; d];
    let mut e1 = vec![0.0; d];
    e0[0] = 1.0;
    e1[1] = 1.0;
    let q_intent_mat = StateMatrix::from_rows("q_intent", &[e0, e1]).unwrap();
    let q_intent =
        OrthonormalSubspace::from_row_space_svd("q_intent", &q_intent_mat, 1e-9, 2).unwrap();

    // Plant a massive 1000x spike along e_0 (intent) and moderate variance along e_2, e_3 (nuisance).
    let coeffs = [(-2.0, -1.0), (-1.0, 2.0), (1.0, -2.0), (2.0, 1.0)];
    let fit_pairs: Vec<SiblingPairObservation> = coeffs
        .iter()
        .enumerate()
        .map(|(i, &(a, b))| {
            let mut pos = vec![0.0; d];
            let mut neg = vec![0.0; d];
            pos[0] = 1000.0 * (i as f64); // huge intent-aligned variance!
            neg[0] = 1000.0 * (i as f64);
            pos[2] = 6.0 * a;
            neg[2] = 2.0 * a; // midpoint[2] = 4.0 * a
            pos[3] = 3.0 * b;
            neg[3] = 1.0 * b; // midpoint[3] = 2.0 * b
            SiblingPairObservation {
                pair_id: format!("planted_{i}"),
                split: SiblingObservationSplit::CalibrationFit,
                world_weight: 1.0,
                k_div: Some(2),
                layer_idx: None,
                hook_point: None,
                pre_divergence_pos_row: Some(vec![0.5; d]),
                pre_divergence_neg_row: Some(vec![-0.5; d]),
                post_divergence_pos_mean: Some(pos),
                post_divergence_neg_mean: Some(neg),
            }
        })
        .collect();

    let (g_mat, receipt) =
        fit_weighted_sibling_midpoint_covariance(&fit_pairs, d, Some(&q_intent), 2)
            .expect("planted fit");
    assert!(g_mat.row(0)[0].abs() <= 1e-12);
    assert_eq!(receipt.nuisance_basis.rank(), 2);
    let mut e2 = vec![0.0; d];
    let mut e3 = vec![0.0; d];
    e2[2] = 1.0;
    e3[3] = 1.0;
    assert!(receipt.nuisance_basis.leakage_norm(&e2) >= 0.999_999);
    assert!(receipt.nuisance_basis.leakage_norm(&e3) >= 0.999_999);

    // [witness 1]: Contaminating CalibrationFit with a single DevGuard row MUST fail closed.
    let mut with_dev_guard = fit_pairs.clone();
    with_dev_guard[1].split = SiblingObservationSplit::DevGuard;
    assert!(
        fit_weighted_sibling_midpoint_covariance(&with_dev_guard, d, Some(&q_intent), 2).is_err(),
        "DevGuard pair in G_pair fit input must be rejected"
    );

    // [witness 2]: Empty slice, non-positive weights, NaN weights, missing post means, & dim mismatch.
    assert!(fit_weighted_sibling_midpoint_covariance(&[], d, None, 2).is_err());
    for bad_w in [0.0, -1.5, f64::NAN, f64::INFINITY] {
        let mut bad_pairs = fit_pairs.clone();
        bad_pairs[0].world_weight = bad_w;
        assert!(fit_weighted_sibling_midpoint_covariance(&bad_pairs, d, None, 2).is_err());
    }
    let no_post: Vec<SiblingPairObservation> = fit_pairs
        .iter()
        .cloned()
        .map(|mut p| {
            p.post_divergence_pos_mean = None;
            p
        })
        .collect();
    assert!(fit_weighted_sibling_midpoint_covariance(&no_post, d, None, 2).is_err());
    assert!(fit_weighted_sibling_midpoint_covariance(&fit_pairs, d + 1, None, 2).is_err());
}

#[test]
fn strict_pre_divergence_cursor_forbids_post_divergence_fallback_and_accepts_k_div_zero() {
    let d = 8;
    // [control]: k_div == Some(0) (prompt[-1]) and k_div == Some(4) with valid pre-divergence rows pass.
    let valid_pairs = vec![
        SiblingPairObservation {
            pair_id: "root_k0".to_string(),
            split: SiblingObservationSplit::CalibrationFit,
            world_weight: 1.0,
            k_div: Some(0),
            layer_idx: None,
            hook_point: None,
            pre_divergence_pos_row: Some(vec![1.0; d]),
            pre_divergence_neg_row: Some(vec![-1.0; d]),
            post_divergence_pos_mean: None,
            post_divergence_neg_mean: None,
        },
        SiblingPairObservation {
            pair_id: "mid_k4".to_string(),
            split: SiblingObservationSplit::CalibrationFit,
            world_weight: 2.0,
            k_div: Some(4),
            layer_idx: None,
            hook_point: None,
            pre_divergence_pos_row: Some(vec![2.5; d]),
            pre_divergence_neg_row: Some(vec![-2.5; d]),
            post_divergence_pos_mean: Some(vec![99.0; d]),
            post_divergence_neg_mean: Some(vec![-99.0; d]),
        },
    ];
    let (pos_pre, neg_pre) =
        extract_strict_pre_divergence_cursors(&valid_pairs, d).expect("valid pre cursors");
    assert_eq!((pos_pre.nrows(), pos_pre.hidden_dim()), (2, d));
    assert_eq!((neg_pre.nrows(), neg_pre.hidden_dim()), (2, d));
    assert_eq!(pos_pre.row(0), vec![1.0; d].as_slice());
    assert_eq!(neg_pre.row(1), vec![-2.5; d].as_slice());

    // [witness 1]: Missing pre_divergence_pos_row even when post_divergence_* means ARE present!
    let mut missing_pos = valid_pairs.clone();
    missing_pos[1].pre_divergence_pos_row = None;
    let err_pos = extract_strict_pre_divergence_cursors(&missing_pos, d).unwrap_err();
    assert!(
        matches!(
            &err_pos,
            V2CompilerError::MissingPreDivergenceCursor { pair_id, k_div: Some(4) }
            if pair_id == "mid_k4"
        ),
        "expected MissingPreDivergenceCursor on mid_k4, got {err_pos:?}"
    );

    // [witness 2]: Missing pre_divergence_neg_row even when post_divergence_* means ARE present!
    let mut missing_neg = valid_pairs.clone();
    missing_neg[0].pre_divergence_neg_row = None;
    missing_neg[0].post_divergence_pos_mean = Some(vec![7.0; d]);
    missing_neg[0].post_divergence_neg_mean = Some(vec![-7.0; d]);
    let err_neg = extract_strict_pre_divergence_cursors(&missing_neg, d).unwrap_err();
    assert!(
        matches!(
            &err_neg,
            V2CompilerError::MissingPreDivergenceCursor { pair_id, k_div: Some(0) }
            if pair_id == "root_k0"
        ),
        "expected MissingPreDivergenceCursor on root_k0, got {err_neg:?}"
    );

    // [witness 3]: Empty slice, dimension mismatch, and NaN rejection.
    assert!(extract_strict_pre_divergence_cursors(&[], d).is_err());
    assert!(extract_strict_pre_divergence_cursors(&valid_pairs, d + 2).is_err());
    let mut nan_pairs = valid_pairs;
    nan_pairs[0].pre_divergence_pos_row.as_mut().unwrap()[3] = f64::NAN;
    assert!(extract_strict_pre_divergence_cursors(&nan_pairs, d).is_err());
}

// ============================================================================
// 2. `concolic::sham_c1` — WidenedSwiglu, NativeSlotReplace, & Vocab FIM Guards
// ============================================================================

#[test]
fn sham_c1_widened_swiglu_matches_placement_frobenius_norm_and_orthogonality() {
    let d = 32;
    let (active_manifest, active_flat) = sample_manifest(d, 0xCAFE_1234);
    let active_frob = l2_norm(&active_flat);

    let mut q_rows = Vec::new();
    for k in 0..4 {
        let mut r = vec![0.0; d];
        r[k] = 1.0;
        q_rows.push(r);
    }
    let q_prot = OrthonormalSubspace::from_row_space_svd(
        "q_prot",
        &StateMatrix::from_rows("q_prot", &q_rows).unwrap(),
        1e-9,
        4,
    )
    .unwrap();

    let spec = ShamC1PlacementSpec::WidenedSwiglu {
        active_manifest: Box::new(active_manifest.clone()),
    };
    let (opt_sham, empty_vec, receipt) =
        compile_placement_matched_sham_c1(&spec, Some(&q_prot), 42).expect("WidenedSwiglu sham");
    assert!(
        empty_vec.is_empty(),
        "WidenedSwiglu locked ABI requires empty Vec<f64>"
    );
    let sham_manifest = opt_sham.expect("WidenedSwiglu locked ABI requires Some(manifest)");
    sham_manifest
        .verify_schema_integrity()
        .expect("emitted sham manifest must pass verify_schema_integrity");

    // Exact layer & [slot_lo..slot_hi) placement parity across permanent_static and banks:
    assert_eq!(
        sham_manifest.base_intermediate_size,
        active_manifest.base_intermediate_size
    );
    assert_eq!(sham_manifest.widened_slots, active_manifest.widened_slots);
    assert_eq!(
        sham_manifest.permanent_static.keys().collect::<Vec<_>>(),
        active_manifest.permanent_static.keys().collect::<Vec<_>>()
    );
    for (layer, act_entries) in &active_manifest.permanent_static {
        let sham_entries = &sham_manifest.permanent_static[layer];
        let act_spans: Vec<_> = act_entries.iter().map(|e| (e.slot_lo, e.slot_hi)).collect();
        let sham_spans: Vec<_> = sham_entries.iter().map(|e| (e.slot_lo, e.slot_hi)).collect();
        assert_eq!(sham_spans, act_spans);
    }
    assert_eq!(
        sham_manifest.banks.keys().collect::<Vec<_>>(),
        active_manifest.banks.keys().collect::<Vec<_>>()
    );
    for (bank, act_layers) in &active_manifest.banks {
        let sham_layers = &sham_manifest.banks[bank];
        assert_eq!(
            sham_layers.keys().collect::<Vec<_>>(),
            act_layers.keys().collect::<Vec<_>>()
        );
        for (layer, act_entries) in act_layers {
            let sham_entries = &sham_layers[layer];
            let act_spans: Vec<_> = act_entries.iter().map(|e| (e.slot_lo, e.slot_hi)).collect();
            let sham_spans: Vec<_> = sham_entries.iter().map(|e| (e.slot_lo, e.slot_hi)).collect();
            assert_eq!(sham_spans, act_spans);
        }
    }

    let sham_flat = flatten_manifest_params(&sham_manifest);
    let sham_frob = l2_norm(&sham_flat);
    assert_eq!(receipt.seed, 42);
    assert!((receipt.target_frobenius_norm - active_frob).abs() <= 0.025 * active_frob);
    assert!((receipt.emitted_frobenius_norm - sham_frob).abs() <= 0.025 * sham_frob.max(1.0));
    assert!(
        (sham_frob - active_frob).abs() <= 0.03 * active_frob,
        "sham Frobenius norm {sham_frob} drifted from active {active_frob}"
    );

    let global_cos = dot_f64(&active_flat, &sham_flat) / (active_frob * sham_frob);
    assert!(
        global_cos.abs() <= 0.05 && receipt.max_cosine_with_active.abs() <= 0.05,
        "sham must be orthogonal to active edit: global_cos={global_cos}, receipt={}",
        receipt.max_cosine_with_active
    );
    assert!(
        receipt.protected_subspace_leak_l2 <= 0.03 * active_frob,
        "excessive Q_prot leak: {}",
        receipt.protected_subspace_leak_l2
    );
    for entries in sham_manifest
        .permanent_static
        .values()
        .chain(sham_manifest.banks.values().flat_map(|m| m.values()))
    {
        for e in entries {
            for s in 0..e.slot_span() {
                let d_col: Vec<f64> = (0..d).map(|r| f64::from(e.w_down[r][s])).collect();
                let col_nrm = l2_norm(&d_col).max(1e-6);
                assert!(
                    q_prot.leakage_norm(&d_col) <= 0.03 * col_nrm,
                    "sham w_down col leaked into q_prot"
                );
            }
        }
    }

    // Seed determinism & distinctness across seeds:
    let (opt_same, _, rcpt_same) =
        compile_placement_matched_sham_c1(&spec, Some(&q_prot), 42).unwrap();
    assert_eq!(opt_same.unwrap(), sham_manifest);
    assert_eq!(rcpt_same, receipt);
    let (opt_diff, _, _) = compile_placement_matched_sham_c1(&spec, Some(&q_prot), 43).unwrap();
    assert_ne!(opt_diff.unwrap(), sham_manifest);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(40))]

    #[test]
    fn prop_sham_c1_native_slot_replace_obeys_flat_stride_norms_and_nullspace(
        n_slots in 1usize..=4,
        q_rank in 1usize..=4,
        seed in any::<u64>(),
    ) {
        let d = 24;
        let mut rng = SplitMix64::new(seed ^ 0x5150_9999);
        let slot_indices: Vec<usize> = (0..n_slots).map(|i| 10 + i * 3).collect();
        let gate_row_norms: Vec<f64> = (0..n_slots).map(|_| 0.4 + 2.5 * rng.next_f64()).collect();
        let up_row_norms: Vec<f64> = (0..n_slots).map(|_| 0.4 + 2.5 * rng.next_f64()).collect();
        let down_col_norms: Vec<f64> = (0..n_slots).map(|_| 0.4 + 2.5 * rng.next_f64()).collect();

        let q_rows: Vec<Vec<f64>> = (0..q_rank).map(|_| rng.randn_vec(d)).collect();
        let q_prot = OrthonormalSubspace::from_row_space_svd(
            "native_q_prot",
            &StateMatrix::from_rows("native_q_prot", &q_rows).unwrap(),
            1e-6,
            q_rank,
        )
        .unwrap();

        let spec = ShamC1PlacementSpec::NativeSlotReplace {
            layer_idx: 21,
            slot_indices,
            gate_row_norms: gate_row_norms.clone(),
            up_row_norms: up_row_norms.clone(),
            down_col_norms: down_col_norms.clone(),
            hidden_dim: d,
        };
        let (opt_manifest, flat_vec, receipt) =
            compile_placement_matched_sham_c1(&spec, Some(&q_prot), seed)
                .expect("valid NativeSlotReplace");
        prop_assert!(opt_manifest.is_none());
        prop_assert_eq!(flat_vec.len(), 3 * n_slots * d);

        let expected_frob = (0..n_slots)
            .map(|k| {
                gate_row_norms[k].powi(2) + up_row_norms[k].powi(2) + down_col_norms[k].powi(2)
            })
            .sum::<f64>()
            .sqrt();
        prop_assert!((l2_norm(&flat_vec) - expected_frob).abs() <= 1e-6 * expected_frob);
        prop_assert!((receipt.target_frobenius_norm - expected_frob).abs() <= 1e-6 * expected_frob);
        prop_assert!((receipt.emitted_frobenius_norm - expected_frob).abs() <= 1e-6 * expected_frob);
        prop_assert!(receipt.protected_subspace_leak_l2 <= 1e-6 * expected_frob);

        for k in 0..n_slots {
            let base = k * 3 * d;
            let g_row = &flat_vec[base..base + d];
            let u_row = &flat_vec[base + d..base + 2 * d];
            let d_col = &flat_vec[base + 2 * d..base + 3 * d];
            prop_assert!((l2_norm(g_row) - gate_row_norms[k]).abs() <= 1e-6 * gate_row_norms[k]);
            prop_assert!((l2_norm(u_row) - up_row_norms[k]).abs() <= 1e-6 * up_row_norms[k]);
            prop_assert!((l2_norm(d_col) - down_col_norms[k]).abs() <= 1e-6 * down_col_norms[k]);
            prop_assert!(q_prot.leakage_norm(d_col) <= 1e-6 * down_col_norms[k]);
        }
    }
}

#[test]
fn sham_c1_vocab_and_dense_controls_enforce_qwen3_fim_and_oob_boundaries() {
    let d = 24;
    let q_rows: Vec<Vec<f64>> = (0..3)
        .map(|k| {
            let mut v = vec![0.0; d];
            v[k] = 1.0;
            v
        })
        .collect();
    let q_prot = OrthonormalSubspace::from_row_space_svd(
        "vocab_q_prot",
        &StateMatrix::from_rows("vocab_q_prot", &q_rows).unwrap(),
        1e-9,
        3,
    )
    .unwrap();

    // [control 1]: Qwen3 legal flanking tool tokens (151657, 151658, 151665, 151666) & 151935 pass.
    let ok_vocab = ShamC1PlacementSpec::ProtectedDenseOrVocab {
        rows: QWEN3_TOOL_TOKEN_IDS.len(),
        cols: d,
        frobenius_norm: 3.25,
        is_qwen3_vocab: true,
        touched_vocab_ids: QWEN3_TOOL_TOKEN_IDS.to_vec(),
    };
    let (opt_m, vec_ok, rcpt_ok) =
        compile_placement_matched_sham_c1(&ok_vocab, Some(&q_prot), 777).expect("tool tokens ok");
    assert!(opt_m.is_none());
    assert_eq!(vec_ok.len(), QWEN3_TOOL_TOKEN_IDS.len() * d);
    assert!((l2_norm(&vec_ok) - 3.25).abs() <= 1e-6);
    assert!(rcpt_ok.protected_subspace_leak_l2 <= 1e-6);
    for r in 0..QWEN3_TOOL_TOKEN_IDS.len() {
        assert!(q_prot.leakage_norm(&vec_ok[r * d..(r + 1) * d]) <= 1e-6);
    }

    let last_legal_qwen3 = ShamC1PlacementSpec::ProtectedDenseOrVocab {
        rows: 1,
        cols: d,
        frobenius_norm: 1.5,
        is_qwen3_vocab: true,
        touched_vocab_ids: vec![151_935],
    };
    assert!(compile_placement_matched_sham_c1(&last_legal_qwen3, Some(&q_prot), 9).is_ok());

    // [witness 1]: Every Qwen3 protected FIM ID (151659..=151664) MUST fail closed.
    assert_eq!(QWEN3_FIM_PROTECTED_IDS, [151_659, 151_660, 151_661, 151_662, 151_663, 151_664]);
    for fim_id in 151_659_u32..=151_664_u32 {
        let single_fim = ShamC1PlacementSpec::ProtectedDenseOrVocab {
            rows: 1,
            cols: d,
            frobenius_norm: 1.0,
            is_qwen3_vocab: true,
            touched_vocab_ids: vec![fim_id],
        };
        assert!(
            compile_placement_matched_sham_c1(&single_fim, Some(&q_prot), 11).is_err(),
            "FIM token ID {fim_id} must be rejected on Qwen3 vocab sham"
        );

        let mixed_fim = ShamC1PlacementSpec::ProtectedDenseOrVocab {
            rows: 4,
            cols: d,
            frobenius_norm: 2.0,
            is_qwen3_vocab: true,
            touched_vocab_ids: vec![151_657, 151_658, fim_id, 151_666],
        };
        assert!(compile_placement_matched_sham_c1(&mixed_fim, Some(&q_prot), 11).is_err());
    }

    // [witness 2]: Qwen3 OOB token IDs (>= 151_936) MUST fail closed.
    for oob_id in [151_936_u32, 151_937, 200_000, u32::MAX] {
        let oob_spec = ShamC1PlacementSpec::ProtectedDenseOrVocab {
            rows: 1,
            cols: d,
            frobenius_norm: 1.0,
            is_qwen3_vocab: true,
            touched_vocab_ids: vec![oob_id],
        };
        assert!(
            compile_placement_matched_sham_c1(&oob_spec, Some(&q_prot), 19).is_err(),
            "OOB Qwen3 vocab ID {oob_id} >= 151_936 must be rejected"
        );
    }

    // [witness 3]: NativeSlotReplace & ProtectedDenseOrVocab invalid shapes / full-rank Q_prot.
    let bad_native = ShamC1PlacementSpec::NativeSlotReplace {
        layer_idx: 22,
        slot_indices: vec![0, 1],
        gate_row_norms: vec![1.0],
        up_row_norms: vec![1.0, 1.0],
        down_col_norms: vec![1.0, 1.0],
        hidden_dim: d,
    };
    assert!(compile_placement_matched_sham_c1(&bad_native, None, 1).is_err());

    let eye_rows: Vec<Vec<f64>> = (0..8)
        .map(|k| {
            let mut v = vec![0.0; 8];
            v[k] = 1.0;
            v
        })
        .collect();
    let full_rank_q = OrthonormalSubspace::from_row_space_svd(
        "full_q",
        &StateMatrix::from_rows("full_q", &eye_rows).unwrap(),
        1e-9,
        8,
    )
    .unwrap();
    let saturated_dense = ShamC1PlacementSpec::ProtectedDenseOrVocab {
        rows: 2,
        cols: 8,
        frobenius_norm: 1.0,
        is_qwen3_vocab: false,
        touched_vocab_ids: Vec::new(),
    };
    assert!(compile_placement_matched_sham_c1(&saturated_dense, Some(&full_rank_q), 5).is_err());
}

// ============================================================================
// 3. `concolic::label_permuted` — Stratified `n / 2` Split & Receipt Cliffs
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn prop_label_permuted_reverses_exact_half_per_stratum_and_conserves_rows(
        groups in arb_strata(12),
        seed in any::<u64>(),
    ) {
        let d = 12;
        let (pos_mat, neg_mat, rev_ids) =
            build_stratified_label_permuted_fit_split(&groups, d, seed)
                .expect("strata with >= 2 unique families must succeed");

        // Determinism under identical seed:
        let (pos_again, neg_again, rev_again) =
            build_stratified_label_permuted_fit_split(&groups, d, seed).unwrap();
        prop_assert_eq!(&pos_mat, &pos_again);
        prop_assert_eq!(&neg_mat, &neg_again);
        prop_assert_eq!(&rev_ids, &rev_again);

        let rev_set: BTreeSet<&str> = rev_ids.iter().map(String::as_str).collect();
        prop_assert_eq!(rev_set.len(), rev_ids.len(), "reversed_family_ids must be unique");

        let mut per_stratum_total: BTreeMap<&str, usize> = BTreeMap::new();
        let mut per_stratum_rev: BTreeMap<&str, usize> = BTreeMap::new();
        let mut expected_pos_markers = Vec::new();
        let mut expected_neg_markers = Vec::new();

        for g in &groups {
            *per_stratum_total.entry(g.stratum_key.as_str()).or_default() += 1;
            let is_rev = rev_set.contains(g.family_id.as_str());
            if is_rev {
                *per_stratum_rev.entry(g.stratum_key.as_str()).or_default() += 1;
                for r in 0..g.lookalike_arm_states.nrows() {
                    expected_pos_markers.push(g.lookalike_arm_states.row(r)[0].to_bits());
                }
                for r in 0..g.target_arm_states.nrows() {
                    expected_neg_markers.push(g.target_arm_states.row(r)[0].to_bits());
                }
            } else {
                for r in 0..g.target_arm_states.nrows() {
                    expected_pos_markers.push(g.target_arm_states.row(r)[0].to_bits());
                }
                for r in 0..g.lookalike_arm_states.nrows() {
                    expected_neg_markers.push(g.lookalike_arm_states.row(r)[0].to_bits());
                }
            }
        }

        // Exact locked ABI #3: reverses `n / 2` per stratum!
        for (stratum, &n_total) in &per_stratum_total {
            let n_rev = per_stratum_rev.get(stratum).copied().unwrap_or(0);
            prop_assert_eq!(
                n_rev,
                n_total / 2,
                "stratum {} of size {} reversed {} != {}",
                stratum,
                n_total,
                n_rev,
                n_total / 2
            );
        }

        let mut got_pos_markers: Vec<u64> = (0..pos_mat.nrows())
            .map(|r| pos_mat.row(r)[0].to_bits())
            .collect();
        let mut got_neg_markers: Vec<u64> = (0..neg_mat.nrows())
            .map(|r| neg_mat.row(r)[0].to_bits())
            .collect();
        expected_pos_markers.sort_unstable();
        expected_neg_markers.sort_unstable();
        got_pos_markers.sort_unstable();
        got_neg_markers.sort_unstable();
        prop_assert_eq!(got_pos_markers, expected_pos_markers);
        prop_assert_eq!(got_neg_markers, expected_neg_markers);
    }

    #[test]
    fn prop_label_permuted_receipt_gate_matches_exact_validity_regions(
        real_norm in 0.5_f64..10.0,
        perm_ratio in 0.05_f64..3.0,
        real_firing in 0.5_f64..10.0,
        firing_ratio in 0.05_f64..2.5,
        is_feasible in any::<bool>(),
        seed in any::<u64>(),
    ) {
        // Stay outside 1e-7 of boundaries in random draws to avoid float division tie ambiguity;
        // exact dyadic boundary cliffs are pinned deterministically below.
        prop_assume!((perm_ratio - 0.50).abs() > 1e-6 && (perm_ratio - 2.00).abs() > 1e-6);
        prop_assume!((firing_ratio - 0.50).abs() > 1e-6);

        let perm_norm = is_feasible.then_some(real_norm * perm_ratio);
        let perm_firing = real_firing * firing_ratio;
        let rcpt = certify_label_permuted_control_receipt(
            seed,
            8,
            vec!["f0".to_string(), "f2".to_string()],
            real_norm,
            perm_norm,
            real_firing,
            perm_firing,
        );
        let expected = if !is_feasible {
            LabelPermutedValidity::InconclusiveInfeasible
        } else if (0.50..=2.00).contains(&perm_ratio) && firing_ratio >= 0.50 {
            LabelPermutedValidity::ActiveValidControl
        } else {
            LabelPermutedValidity::InconclusiveInert
        };
        prop_assert_eq!(rcpt.validity, expected);
    }
}

#[test]
fn label_permuted_enforces_min_two_unique_families_seed_variation_and_dyadic_cliffs() {
    let d = 8;
    let mk_group = |fam: &str, stratum: &str, val: f64| TwinFamilyFitGroup {
        family_id: fam.to_string(),
        stratum_key: stratum.to_string(),
        target_arm_states: StateMatrix::from_rows("t", &[vec![val; d]]).unwrap(),
        lookalike_arm_states: StateMatrix::from_rows("l", &[vec![-val; d]]).unwrap(),
    };

    // [control]: 6 unique families in one stratum vary reversed subsets across seeds.
    let six: Vec<TwinFamilyFitGroup> = (0..6)
        .map(|i| mk_group(&format!("fam_{i}"), "sql:read", (i + 1) as f64))
        .collect();
    let mut distinct_subsets = BTreeSet::new();
    for s in 0..16_u64 {
        let (_, _, mut rev) = build_stratified_label_permuted_fit_split(&six, d, s).unwrap();
        rev.sort();
        assert_eq!(rev.len(), 3);
        distinct_subsets.insert(rev);
    }
    assert!(
        distinct_subsets.len() > 1,
        "SplitMix64 seed must vary reversed 50% family subset across seeds"
    );

    // [witness 1]: Empty groups, singleton stratum (< 2 families), duplicate family_id (< 2 unique), & dim mismatch.
    assert!(build_stratified_label_permuted_fit_split(&[], d, 0).is_err());
    let singleton_stratum = vec![
        mk_group("f0", "s_ok", 1.0),
        mk_group("f1", "s_ok", 2.0),
        mk_group("f_lone", "s_singleton", 3.0),
    ];
    assert!(
        build_stratified_label_permuted_fit_split(&singleton_stratum, d, 0).is_err(),
        "stratum with < 2 families must fail closed"
    );
    let duplicate_family = vec![
        mk_group("dup_id", "s_dup", 1.0),
        mk_group("dup_id", "s_dup", 2.0),
    ];
    assert!(
        build_stratified_label_permuted_fit_split(&duplicate_family, d, 0).is_err(),
        "stratum with duplicate family_id (< 2 unique families) must fail closed"
    );
    assert!(build_stratified_label_permuted_fit_split(&six, d + 4, 0).is_err());

    // [witness 2]: Exact IEEE-754 dyadic boundary cliffs on `certify_label_permuted_control_receipt`.
    let rev = vec!["fam_0".to_string()];
    assert_eq!(
        certify_label_permuted_control_receipt(1, 2, rev.clone(), 2.0, None, 2.0, 2.0).validity,
        LabelPermutedValidity::InconclusiveInfeasible
    );
    assert_eq!(
        certify_label_permuted_control_receipt(1, 2, rev.clone(), 2.0, Some(1.0), 2.0, 1.0)
            .validity,
        LabelPermutedValidity::ActiveValidControl,
        "exact 0.50 norm_ratio and 0.50 firing_ratio must be ActiveValidControl"
    );
    assert_eq!(
        certify_label_permuted_control_receipt(1, 2, rev.clone(), 2.0, Some(4.0), 2.0, 1.0)
            .validity,
        LabelPermutedValidity::ActiveValidControl,
        "exact 2.00 norm_ratio and 0.50 firing_ratio must be ActiveValidControl"
    );
    assert_eq!(
        certify_label_permuted_control_receipt(1, 2, rev.clone(), 2.0, Some(0.999_999), 2.0, 2.0)
            .validity,
        LabelPermutedValidity::InconclusiveInert
    );
    assert_eq!(
        certify_label_permuted_control_receipt(1, 2, rev.clone(), 2.0, Some(4.000_001), 2.0, 2.0)
            .validity,
        LabelPermutedValidity::InconclusiveInert
    );
    assert_eq!(
        certify_label_permuted_control_receipt(1, 2, rev.clone(), 2.0, Some(2.0), 2.0, 0.999_999)
            .validity,
        LabelPermutedValidity::InconclusiveInert
    );
    assert_ne!(
        certify_label_permuted_control_receipt(1, 2, rev, 0.0, Some(1.0), 0.0, 1.0).validity,
        LabelPermutedValidity::ActiveValidControl
    );
}

#[test]
fn brick_2b3a_receipts_and_specs_round_trip_serde_json() {
    let cov_rcpt = SiblingMidpointCovarianceReceipt {
        num_fit_pairs_used: 4,
        hidden_dim: 8,
        total_weight: 5.5,
        trace_g_pair: 1.25,
        nuisance_basis: OrthonormalSubspace::empty(8),
    };
    let cov_json = serde_json::to_string(&cov_rcpt).unwrap();
    assert_eq!(
        serde_json::from_str::<SiblingMidpointCovarianceReceipt>(&cov_json).unwrap(),
        cov_rcpt
    );

    let sham_rcpt = ShamC1ControlReceipt {
        seed: 99,
        placement_kind: "native_slot_replace".to_string(),
        target_frobenius_norm: 2.0,
        emitted_frobenius_norm: 2.0,
        max_cosine_with_active: 0.0,
        protected_subspace_leak_l2: 0.0,
    };
    let sham_json = serde_json::to_string(&sham_rcpt).unwrap();
    assert_eq!(
        serde_json::from_str::<ShamC1ControlReceipt>(&sham_json).unwrap(),
        sham_rcpt
    );

    let lp_rcpt = LabelPermutedControlReceipt {
        seed: 7,
        total_families: 6,
        reversed_family_ids: vec!["a".to_string(), "b".to_string(), "c".to_string()],
        validity: LabelPermutedValidity::ActiveValidControl,
        edit_norm_ratio_perm_over_real: 1.0,
        real_fit_pos_firing_l2_mean: 2.5,
        permuted_fit_pos_firing_l2_mean: 2.0,
        fit_firing_ratio_perm_over_real: 0.8,
    };
    let lp_json = serde_json::to_string(&lp_rcpt).unwrap();
    assert_eq!(
        serde_json::from_str::<LabelPermutedControlReceipt>(&lp_json).unwrap(),
        lp_rcpt
    );
}
