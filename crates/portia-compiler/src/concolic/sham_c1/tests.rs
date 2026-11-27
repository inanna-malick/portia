use super::*;
use crate::numerics::StateMatrix;
use portia_core::LayerIndex;

#[test]
fn sham_c1_covers_all_three_placements_and_blocks_fim() {
    let prot_mat = StateMatrix::try_new(
        "prot",
        2,
        8,
        vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
    )
    .unwrap();
    let q_prot =
        OrthonormalSubspace::from_row_space_svd("q_prot", &prot_mat, 1e-6, 2).unwrap();

    let mut manifest = WireCartridgeManifestJson {
        base_intermediate_size: 16,
        widened_slots: 2,
        ..Default::default()
    };
    manifest.permanent_static.insert(
        LayerIndex::new(5),
        vec![WireSlotEntryJson {
            slot_lo: 16,
            slot_hi: 17,
            w_gate: vec![vec![0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0]],
            w_up: vec![vec![0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0]],
            w_down: vec![
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![1.5],
                vec![2.0],
                vec![0.0],
            ],
            ..Default::default()
        }],
    );
    let (sham_m, empty_v, rcpt_w) = compile_placement_matched_sham_c1(
        &ShamC1PlacementSpec::WidenedSwiglu {
            active_manifest: Box::new(manifest),
        },
        Some(&q_prot),
        42,
    )
    .unwrap();
    assert!(sham_m.is_some());
    assert!(empty_v.is_empty());
    assert!((rcpt_w.emitted_frobenius_norm - rcpt_w.target_frobenius_norm).abs() < 1e-5);
    assert!(rcpt_w.max_cosine_with_active < 1e-5);
    assert!(rcpt_w.protected_subspace_leak_l2 < 1e-5);

    let (none_m, native_v, rcpt_n) = compile_placement_matched_sham_c1(
        &ShamC1PlacementSpec::NativeSlotReplace {
            layer_idx: 3,
            slot_indices: vec![1, 9],
            gate_row_norms: vec![2.0, 3.0],
            up_row_norms: vec![1.0, 1.5],
            down_col_norms: vec![0.5, 2.5],
            hidden_dim: 8,
        },
        Some(&q_prot),
        99,
    )
    .unwrap();
    assert!(none_m.is_none());
    assert_eq!(native_v.len(), 3 * 2 * 8);
    assert!((rcpt_n.emitted_frobenius_norm - rcpt_n.target_frobenius_norm).abs() < 1e-12);
    assert!(rcpt_n.protected_subspace_leak_l2 < 1e-12);

    let fim_err = compile_placement_matched_sham_c1(
        &ShamC1PlacementSpec::ProtectedDenseOrVocab {
            rows: 2,
            cols: 8,
            frobenius_norm: 4.0,
            is_qwen3_vocab: true,
            touched_vocab_ids: vec![151_657, 151_660],
        },
        Some(&q_prot),
        7,
    );
    assert!(fim_err.is_err());
}

#[test]
fn active_delta_sham_c1_preserves_w0_offset_and_enforces_true_cosine_bound() {
    let d = 8;
    let prot_mat = StateMatrix::try_new(
        "prot",
        2,
        d,
        vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
    )
    .unwrap();
    let q_prot =
        OrthonormalSubspace::from_row_space_svd("q_prot", &prot_mat, 1e-6, 2).unwrap();

    let base_g = vec![vec![10.0, -5.0, 1.0, 2.0, 0.5, -0.5, 0.25, 0.75]];
    let base_u = vec![vec![-3.0, 4.0, 0.2, -0.4, 1.2, 0.8, -0.6, 0.1]];
    let base_d = vec![vec![2.0, 1.0, -0.5, 0.3, 0.0, 0.4, -0.2, 0.9]];
    let act_dg = vec![vec![0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0]];
    let act_du = vec![vec![0.0, 0.0, 0.0, 0.0, 2.0, -1.5, 0.0, 0.0]];
    let act_dd = vec![vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.2, -1.6]];

    let (_, w_sham_flat, rcpt) = compile_placement_matched_sham_c1(
        &ShamC1PlacementSpec::NativeSlotReplaceActiveDeltas {
            layer_idx: 14,
            slot_indices: vec![3],
            base_gate_rows: base_g.clone(),
            base_up_rows: base_u.clone(),
            base_down_cols: base_d.clone(),
            active_gate_deltas: act_dg.clone(),
            active_up_deltas: act_du.clone(),
            active_down_deltas: act_dd.clone(),
            hidden_dim: d,
        },
        Some(&q_prot),
        12345,
    )
    .unwrap();

    // Subtract W_0 from emitted W_sham to verify W_sham = W_0 + dW_sham:
    let sham_dg: Vec<f64> = w_sham_flat[0..d]
        .iter()
        .zip(&base_g[0])
        .map(|(ws, w0)| ws - w0)
        .collect();
    let sham_du: Vec<f64> = w_sham_flat[d..2 * d]
        .iter()
        .zip(&base_u[0])
        .map(|(ws, w0)| ws - w0)
        .collect();
    let sham_dd: Vec<f64> = w_sham_flat[2 * d..3 * d]
        .iter()
        .zip(&base_d[0])
        .map(|(ws, w0)| ws - w0)
        .collect();

    // W_0 coords [0, 1] are preserved intact because dW_sham is in ker(q_prot)!
    assert!((w_sham_flat[0] - base_g[0][0]).abs() < 1e-12);
    assert!((w_sham_flat[1] - base_g[0][1]).abs() < 1e-12);
    assert!((l2_norm(&sham_dg) - l2_norm(&act_dg[0])).abs() < 1e-12);
    assert!((l2_norm(&sham_du) - l2_norm(&act_du[0])).abs() < 1e-12);
    assert!((l2_norm(&sham_dd) - l2_norm(&act_dd[0])).abs() < 1e-12);
    let cos_g = (dot_f64(&sham_dg, &act_dg[0]) / (l2_norm(&sham_dg) * l2_norm(&act_dg[0]))).abs();
    let cos_u = (dot_f64(&sham_du, &act_du[0]) / (l2_norm(&sham_du) * l2_norm(&act_du[0]))).abs();
    let cos_d = (dot_f64(&sham_dd, &act_dd[0]) / (l2_norm(&sham_dd) * l2_norm(&act_dd[0]))).abs();
    assert!(cos_g <= 1e-6 && cos_u <= 1e-6 && cos_d <= 1e-6);
    assert!(rcpt.max_cosine_with_active <= 1e-6);
    assert!(rcpt.protected_subspace_leak_l2 <= 1e-12);

    // Dense/vocab active deltas enforce |cos| <= 1e-6 and block Qwen3 FIM IDs:
    let dense_act = vec![
        vec![0.0, 0.0, 2.0, -1.0, 0.5, 0.0, 1.0, -0.5],
        vec![0.0, 0.0, -1.0, 3.0, 0.0, 2.0, -0.5, 1.5],
    ];
    let (_, dense_sham, dense_rcpt) = compile_placement_matched_sham_c1(
        &ShamC1PlacementSpec::ProtectedDenseOrVocabActiveDeltas {
            active_delta_rows: dense_act.clone(),
            is_qwen3_vocab: true,
            touched_vocab_ids: vec![151_657, 151_665],
        },
        Some(&q_prot),
        77,
    )
    .unwrap();
    let dense_act_flat: Vec<f64> = dense_act.iter().flatten().copied().collect();
    let true_cos = (dot_f64(&dense_act_flat, &dense_sham)
        / (l2_norm(&dense_act_flat) * l2_norm(&dense_sham)))
    .abs();
    assert!((dense_rcpt.emitted_frobenius_norm - l2_norm(&dense_act_flat)).abs() < 1e-12);
    assert!((dense_rcpt.max_cosine_with_active - true_cos).abs() < 1e-15);
    assert!(dense_rcpt.max_cosine_with_active <= 1e-6);
    assert!(dense_rcpt.protected_subspace_leak_l2 <= 1e-12);
}

#[test]
fn b8_b9_native_sham_bf16_absorption_witness_and_physical_slot_salt_hold() {
    // `[B8 witness 1 — unrescuable 2D bf16 absorption]`:
    // Base `(0, 1)`, active `(2^-10, 1)` (`active_delta = (2^-10, 0)`): active bf16 delta is
    // `(2^-10, 0) != 0`, whereas every orthogonal equal-norm sham `(0, +/- 2^-10)` (and up to 2x)
    // rounds to `bf16(1 +/- 2^-9) == 1.0` (`deployed_bf16_delta == 0`). Must fail closed!
    let eps10 = 2.0_f64.powi(-10);
    let base_2d = vec![vec![0.0, 1.0]];
    let act_delta_2d = vec![vec![eps10, 0.0]];
    let absorbed_err = compile_native_slot_sham_replace_spec(
        0,
        &[0],
        &base_2d,
        &base_2d,
        &base_2d,
        &act_delta_2d,
        &act_delta_2d,
        &act_delta_2d,
        2,
        None,
        42,
    );
    assert!(
        absorbed_err.is_err(),
        "B8 2D bf16-absorbed sham delta `(0, +/-2^-10)` onto `(0, 1)` MUST fail closed"
    );

    // `[B8 witness 2 — rescuable via orthogonal resampling / bounded scaling]`:
    // In `d = 4` with `base = (0, 1, 0, 1)` and `active_delta = (2^-10, 0, 0, 0)`, coordinate 2
    // has `base[2] = 0.0`, so orthogonal resampling finds a surviving non-zero `bf16` sham delta!
    let base_4d = vec![vec![0.0, 1.0, 0.0, 1.0]];
    let act_delta_4d = vec![vec![eps10, 0.0, 0.0, 0.0]];
    let (rescued_spec, _) = compile_native_slot_sham_replace_spec(
        0,
        &[3],
        &base_4d,
        &base_4d,
        &base_4d,
        &act_delta_4d,
        &act_delta_4d,
        &act_delta_4d,
        4,
        None,
        42,
    )
    .expect("4D orthogonal coordinate with base=0 must rescue bf16 sham delta");
    let audit = verify_deployed_bf16_native_sham_spec(
        0,
        &[3],
        &base_4d,
        &base_4d,
        &base_4d,
        &act_delta_4d,
        &act_delta_4d,
        &act_delta_4d,
        &rescued_spec,
        None,
    )
    .expect("verified deployed bf16 sham");
    assert!(audit.sham_deployed_bf16_frobenius > 0.0);
    assert!((0.50..=2.00).contains(&audit.deployed_frobenius_ratio));

    // `[B9 witness — physical slot index actually salts RNG]`:
    let base_8d = vec![vec![0.25; 8]];
    let act_8d = vec![vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]];
    let (spec_slot1, _) = compile_native_slot_sham_replace_spec(
        2, &base_8d[..0].iter().map(|_| 1).chain([1]).collect::<Vec<_>>(),
        &base_8d, &base_8d, &base_8d, &act_8d, &act_8d, &act_8d, 8, None, 999,
    )
    .unwrap();
    let (spec_slot9, _) = compile_native_slot_sham_replace_spec(
        2, &[9], &base_8d, &base_8d, &base_8d, &act_8d, &act_8d, &act_8d, 8, None, 999,
    )
    .unwrap();
    assert_ne!(
        spec_slot1.gate_rows, spec_slot9.gate_rows,
        "physical slot index must salt native sham RNG draws"
    );
}
