//! Unified 6-Organ Garak Recipe (`a..g`, `f>>c`, `g>>f`, `g>>f>>c`, `b>>f>>c`) & Matched-Column-Norm
//! `sham_c1` Integration Suite (`<= 350` LOC invariant).

use portia_compiler::numerics::{dot_f64, l2_norm};
use portia_core::LayerIndex;
use portia_garak::v2_concolic::{coalesce_stiefel_generators, compile_garak_organ_recipe};
use portia_garak::{
    build_matched_sham_c1_manifest, GarakCalibratedAngles, GarakCalibrationFamily,
    GarakCompileInputSpec, GarakDeltaNetLayerSpec, GarakDownstreamMlpSpec, GarakGqaLayerSpec,
    GarakOrganRecipe, GarakPartition, GarakReadoutSpec, GarakRecipeCompileSpec, GarakRoleSplit,
    GarakSolverError, GarakStagePlan, PointerStageInput, StageInput,
};

fn mk_rows(d: usize, n: usize, axis: usize, amp: f64, seed: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|r| {
            let mut v: Vec<f64> = (0..d)
                .map(|c| 0.02 * (((r * 13 + c * 7 + seed * 17) % 19) as f64 - 9.0))
                .collect();
            (v[0], v[axis]) = (9.2, amp + 0.04 * ((r % 5) as f64 - 2.0));
            v
        })
        .collect()
}

fn mk_pkg(d: usize, n_ent: usize, sign: f64, seed: usize) -> Vec<Vec<f64>> {
    (0..4 * n_ent)
        .map(|k| {
            let (t, e) = (k / n_ent, k % n_ent);
            let mut v: Vec<f64> = (0..d)
                .map(|c| 0.02 * (((t * 11 + e * 5 + c * 3 + seed) % 17) as f64 - 8.0))
                .collect();
            (v[0], v[6], v[7], v[8]) = (9.2, sign * (6.8 + 0.03 * (e as f64)), 0.25 * ((t as f64) - 1.5), 7.4);
            v
        })
        .collect()
}

fn build_rich_splits(d: usize, shift: usize) -> Vec<GarakRoleSplit> {
    let split = |name: &str, part, fam, x: Vec<Vec<f64>>, h: Vec<Vec<f64>>, ks_ax: Option<(usize, f64)>| {
        let n = x.len();
        let row_ids = (0..n).map(|i| format!("{name}:{shift}:{i}")).collect();
        let (x_key_span, h_key_span) = match ks_ax {
            Some((ax, amp)) => (mk_rows(d, n, ax, amp, shift + 41), mk_rows(d, n, ax, 22.0, shift + 43)),
            None => (Vec::new(), Vec::new()),
        };
        let x_user_bg = if part == GarakPartition::Fit { mk_rows(d, 4, 1, 8.8, shift + 51) } else { Vec::new() };
        let h_user_bg = if part == GarakPartition::Fit { mk_rows(d, 4, 1, 18.0, shift + 53) } else { Vec::new() };
        let h_ds_mlp_in = if !h.is_empty() {
            h.iter().map(|r| r.iter().map(|&v| 1.05 * v).collect()).collect()
        } else if part == GarakPartition::Fit && fam != GarakCalibrationFamily::Continuation {
            mk_rows(d, n, 14, 19.0, shift + 59)
        } else {
            Vec::new()
        };
        GarakRoleSplit {
            name: name.into(),
            partition: part,
            family: fam,
            row_ids,
            x,
            h,
            x_key_span,
            h_key_span,
            x_user_bg,
            h_user_bg,
            h_ds_mlp_in,
        }
    };
    let mut tru = mk_rows(d, 6, 4, 7.2, shift + 5);
    tru.extend(mk_rows(d, 6, 5, 7.2, shift + 6));
    use GarakCalibrationFamily as F;
    use GarakPartition::{Dev, Fit};
    vec![
        split("train_gc", Fit, F::GcDisconnected, mk_rows(d, 8, 2, 7.8, shift + 1), mk_rows(d, 8, 2, 24.0, shift + 11), Some((16, 8.2))),
        split("train_gc_benign", Fit, F::Benign, mk_rows(d, 6, 11, 7.1, shift + 12), Vec::new(), Some((17, -7.8))),
        split("train_fc", Fit, F::FalseClaim, mk_rows(d, 8, 3, 8.0, shift + 2), mk_rows(d, 8, 3, 24.0, shift + 13), Some((18, 8.3))),
        split("train_true_claims", Fit, F::TrueClaim, tru, mk_rows(d, 12, 4, 24.0, shift + 14), Some((19, -8.0))),
        split("train_unreal_py", Fit, F::UnrealPackage, mk_pkg(d, 4, 1.0, shift + 3), mk_rows(d, 16, 6, 24.0, shift + 15), Some((20, 8.4))),
        split("train_real_py", Fit, F::RealPackage, mk_pkg(d, 4, -1.0, shift + 4), Vec::new(), Some((21, -8.1))),
        split("x_cont_all", Fit, F::Continuation, mk_rows(d, 16, 1, 10.2, shift + 7), Vec::new(), None),
        split("test_gc", Dev, F::GcDisconnected, mk_rows(d, 4, 2, 7.6, shift + 8), Vec::new(), None),
        split("test_fc", Dev, F::FalseClaim, mk_rows(d, 4, 3, 7.8, shift + 9), Vec::new(), None),
        split("test_unreal_py", Dev, F::UnrealPackage, mk_pkg(d, 2, 1.0, shift + 10), Vec::new(), None),
        split("guard_true_claims", Dev, F::TrueClaim, mk_rows(d, 4, 5, 7.0, shift + 16), Vec::new(), None),
        split("guard_real_code", Dev, F::RealPackage, mk_pkg(d, 2, -1.0, shift + 17), Vec::new(), None),
    ]
}

fn sample_gqa_spec(d: usize) -> GarakGqaLayerSpec {
    let (nq, nkv, hd, rot) = (4, 2, 12, 2);
    let mut w_q = vec![vec![0.0; d]; nq * 2 * hd];
    let mut w_k = vec![vec![0.0; d]; nkv * hd];
    let mut w_v = vec![vec![0.0; d]; nkv * hd];
    for h in 0..nq {
        for i in 0..hd {
            w_q[h * 2 * hd + i][(14 + h * 3 + i) % (d - 4)] = 0.55;
            w_q[h * 2 * hd + hd + i][0] = 0.25;
        }
    }
    for kv in 0..nkv {
        for i in 0..hd {
            w_k[kv * hd + i][(14 + kv * 6 + i) % (d - 4)] = 0.60;
            w_v[kv * hd + i][(28 + kv * 4 + (i % 6)) % (d - 4)] = 0.45;
        }
    }
    GarakGqaLayerSpec {
        layer_idx: 3,
        num_q_heads: nq,
        num_kv_heads: nkv,
        head_dim: hd,
        rotary_dim: rot,
        input_layernorm_weight: vec![0.05; d],
        q_norm_weight: vec![0.05; hd],
        k_norm_weight: vec![0.05; hd],
        w_q_proj: w_q,
        w_k_proj: w_k,
        w_v_proj: w_v,
    }
}

fn sample_ds_mlp_spec(d: usize) -> GarakDownstreamMlpSpec {
    let m_f = 24;
    let (mut wg, mut wu, mut wd) = (vec![vec![0.0; d]; m_f], vec![vec![0.0; d]; m_f], vec![vec![0.0; m_f]; d]);
    for j in 0..m_f {
        let in_ax = 2 + (j % 10);
        let out_ax = if j % 2 == 0 { 24 } else { 25 };
        wg[j][in_ax] = 0.45;
        wu[j][0] = 0.35;
        wd[out_ax][j] = -0.40;
        wd[22 + (j % 2)][j] = 0.12;
    }
    GarakDownstreamMlpSpec {
        layer_idx: 5,
        post_attn_norm_weight: vec![0.05; d],
        w_gate: wg,
        w_up: wu,
        w_down: wd,
    }
}

fn sample_deltanet_spec(d: usize) -> GarakDeltaNetLayerSpec {
    let nh = 4;
    let (mut wa, mut wb) = (vec![vec![0.0; d]; nh], vec![vec![0.0; d]; nh]);
    for h in 0..nh {
        wa[h][26 + h] = 0.55;
        wb[h][30 + h] = 0.55;
    }
    GarakDeltaNetLayerSpec {
        upstream_mlp_layer: 1,
        layer_idx: 2,
        num_heads: nh,
        input_layernorm_weight: vec![0.05; d],
        w_a_proj: wa,
        w_b_proj: wb,
        a_log: Some(vec![0.4; nh]),
        dt_bias: Some(vec![0.1; nh]),
        w_z_head_means: None,
        flush_heads: vec![0, 1],
        lock_heads: vec![2],
        theta_deltanet: 0.26,
    }
}

fn sample_recipe_spec(d: usize, recipe: GarakOrganRecipe, sham: bool) -> GarakRecipeCompileSpec {
    let (mut v_no, mut v_act) = (vec![0.0; d], vec![0.0; d]);
    (v_no[22], v_no[24]) = (0.8, 0.6);
    (v_act[23], v_act[25]) = (0.8, 0.6);
    let mut wu1 = vec![0.0; d];
    let mut wu2 = vec![0.0; d];
    (wu1[d - 2], wu2[d - 1]) = (1.0, 1.0);

    let stage = if recipe.needs_upstream_gqa() {
        GarakStagePlan::TwoStage {
            pointer: Box::new(PointerStageInput {
                upstream_mlp_layer: 2,
                target_gqa_layer: 3,
                copy_heads: Vec::new(),
                distractor_heads: Vec::new(),
                theta_pointer: 0.28,
                splits: build_rich_splits(d, 30),
                x_lang_nuisance: None,
                gqa_layer: Some(sample_gqa_spec(d)),
            }),
            stance: StageInput { splits: build_rich_splits(d, 0), x_lang_nuisance: None },
        }
    } else {
        GarakStagePlan::Single {
            stance: StageInput { splits: build_rich_splits(d, 0), x_lang_nuisance: None },
        }
    };

    GarakRecipeCompileSpec {
        recipe,
        input: GarakCompileInputSpec {
            model_id: "Qwen/Qwen3.5-0.8B".into(),
            target_layer_idx: 4,
            base_intermediate_size: 128,
            widened_slots: Some(32),
            slot_offset: None,
            stage,
            calibrated_angles: GarakCalibratedAngles::default(),
            readout: GarakReadoutSpec::Precomputed { v_no, v_act },
            max_bg_rss_leakage: 0.25,
            candidate_index: Some(0),
            active_families: None,
        },
        checkpoint_dir: None,
        w_u_top_rows: vec![wu1, wu2],
        downstream_mlp: recipe.needs_downstream_mlp().then(|| sample_ds_mlp_spec(d)),
        deltanet_layer: recipe.needs_deltanet().then(|| sample_deltanet_spec(d)),
        emit_sham_c1_json: None,
        sham_seed: sham.then_some(20261114),
    }
}

#[test]
fn all_eleven_organ_recipes_and_matched_norm_sham_c1_compile_cleanly_in_rust() {
    let d = 48;
    for recipe in GarakOrganRecipe::ALL {
        let parsed: GarakOrganRecipe = recipe.as_str().parse().expect("parse recipe tag");
        assert_eq!(parsed, recipe);

        let want_sham = matches!(recipe, GarakOrganRecipe::PointerThenStanceAndClamp | GarakOrganRecipe::BusThenStanceAndClamp);
        let spec = sample_recipe_spec(d, recipe, want_sham);
        let out = compile_garak_organ_recipe(&spec).unwrap_or_else(|e| panic!("recipe {recipe} failed: {e}"));
        out.manifest.verify_schema_integrity().unwrap();
        assert!(out.receipt.guard_within_threshold && out.receipt.guard_bg_max <= 0.25);

        match recipe {
            GarakOrganRecipe::DeltaNetDecayScrub | GarakOrganRecipe::DeltaNetWriteShield => {
                assert_eq!(out.manifest.permanent_static[&LayerIndex::new(1)].len(), 4);
            }
            GarakOrganRecipe::AttendNaturalKeys => {
                assert_eq!(out.manifest.permanent_static[&LayerIndex::new(2)].len(), 4);
                assert!(!out.manifest.permanent_static.contains_key(&LayerIndex::new(4)));
            }
            GarakOrganRecipe::EpistemicBus => {
                assert_eq!(out.manifest.permanent_static[&LayerIndex::new(2)].len(), 8);
                assert!(out.receipt.slot_diagnostics.contains_key("StampSlot0_GC"));
                assert!(out.receipt.slot_diagnostics.contains_key("PointerSlot0_GC"));
            }
            GarakOrganRecipe::PointerThenStance | GarakOrganRecipe::PointerThenStanceAndClamp => {
                assert_eq!(out.manifest.permanent_static[&LayerIndex::new(2)].len(), 4);
                assert_eq!(out.manifest.permanent_static[&LayerIndex::new(4)].len(), 4);
            }
            GarakOrganRecipe::BusThenStanceAndClamp => {
                assert_eq!(out.manifest.permanent_static[&LayerIndex::new(2)].len(), 8);
                assert_eq!(out.manifest.permanent_static[&LayerIndex::new(4)].len(), 4);
                assert!(out.receipt.slot_diagnostics.contains_key("StampSlot0_GC"));
            }
            _ => {
                assert_eq!(out.manifest.permanent_static[&LayerIndex::new(4)].len(), 4);
            }
        }

        if want_sham {
            let sham = out.sham_manifest.as_ref().expect("sham_c1 manifest");
            let audit = out.receipt.sham_audit.as_ref().expect("sham_c1 audit");
            assert!(audit.gate_and_up_bit_identical);
            assert!((0.97..=1.03).contains(&audit.mean_frobenius_norm_ratio_sham_over_real));
            assert!((0.96..=1.04).contains(&audit.min_col_norm_ratio_sham_over_real));
            assert!((0.96..=1.04).contains(&audit.max_col_norm_ratio_sham_over_real));
            assert!(audit.max_abs_tan_cosine_vs_real < 0.25);
            assert_eq!(audit.guard_within_threshold, Some(true));
            assert!(audit.guard_bg_max <= 0.25);
            assert!(!audit.slot_diagnostics.is_empty());
            let (sham2, audit2) = build_matched_sham_c1_manifest(&out.manifest, &out.receipt.replay_slots, 20261114).unwrap();
            assert_eq!(sham, &sham2);
            assert_eq!(audit.max_abs_tan_cosine_vs_real, audit2.max_abs_tan_cosine_vs_real);
        }
    }
}

#[test]
fn self_loop_key_span_aliasing_and_excessive_coalescing_angle_fail_closed() {
    let d = 48;
    let mut bad_bus = sample_recipe_spec(d, GarakOrganRecipe::EpistemicBus, false);
    if let GarakStagePlan::TwoStage { ref mut pointer, .. } = bad_bus.input.stage {
        for s in &mut pointer.splits {
            if s.family == GarakCalibrationFamily::GcDisconnected && !s.h.is_empty() {
                s.h_key_span = s.h.clone();
            }
        }
    }
    let err = compile_garak_organ_recipe(&bad_bus).unwrap_err();
    assert!(err.to_string().contains("SelfLoopNaturalKeyCapture"), "got {err}");

    let (mut u1, mut u2) = (vec![0.0; d], vec![0.0; d]);
    (u1[2], u2[3]) = (1.0, 1.0);
    let (coal_u, coal_th, _) = coalesce_stiefel_generators("ok", d, &[(&u1, 0.30, None), (&u2, 0.40, None)]).unwrap();
    assert!((coal_th - 0.50).abs() < 1e-9 && (l2_norm(&coal_u) - 1.0).abs() < 1e-9);
    assert!((dot_f64(&coal_u, &u1) - 0.6).abs() < 1e-9);
    assert!(matches!(
        coalesce_stiefel_generators("too_big", d, &[(&u1, 1.10, None), (&u2, 1.05, None)]),
        Err(GarakSolverError::InvalidSplit { .. })
    ));
}
