//! Unified 6-Organ Garak Recipe (`a..g`, `f>>c`, `g>>f`, `g>>f>>c`, `b>>f>>c`) & Matched-Column-Norm
//! `sham_c1` Integration Suite.

use portia_compiler::numerics::{dot_f64, l2_norm};
use portia_core::LayerIndex;
use portia_garak::concolic::{coalesce_stiefel_generators, compile_garak_organ_recipe};
use portia_garak::{
    build_matched_sham_c1_manifest, GarakCalibratedAngles, GarakCalibrationFamily,
    GarakCompileInputSpec, GarakDeltaNetLayerSpec, GarakDownstreamMlpSpec, GarakGqaLayerSpec,
    GarakOrganRecipe, GarakReadoutSpec, GarakRecipeCompileSpec, GarakRoleSplit, GarakSolverError,
    GarakStagePlan, PointerStageInput, StageInput,
};

mod common;
use common::build_rich_organ_splits;

fn build_rich_splits(d: usize, shift: usize) -> Vec<GarakRoleSplit> {
    build_rich_organ_splits(d, shift, None, true, false)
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
        rmsnorm_convention: portia_core::RmsNormWeightConvention::OnePlusOffset,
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
        rmsnorm_convention: portia_core::RmsNormWeightConvention::OnePlusOffset,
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
        rmsnorm_convention: portia_core::RmsNormWeightConvention::OnePlusOffset,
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
        capture_checkpoint: None,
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
