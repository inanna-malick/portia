//! Two-stage `SubmergedPointerRoute (L_1) >> StanceRoute (L_2)` circuit composition tests for
//! `portia-garak`, verifying `IntentExpr::Seq` lowering, multi-layer `permanent_static` packing,
//! zero `W_V` KV-value cache pollution (`w_down ∈ ker(W_V) ∩ ker(W_U_top)`), and real cached
//! `Qwen/Qwen3.5-0.8B` `.safetensors` GQA layer extraction (`load_qwen35_gqa_pointer_layer`).

use portia_compiler::numerics::safetensors_io::load_qwen35_gqa_pointer_layer;
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::{l2_norm, StateMatrix};
use portia_garak::v2_concolic::{
    compile_garak_v2_cartridge, compile_garak_v2_with_geometry, GarakV2GeometryExtras,
    GARAK_POINTER_RULE_NAMES,
};
use portia_garak::{
    GarakStagePlan, PointerStageInput, StageInput,
    GarakCalibratedAngles, GarakCalibrationFamily, GarakCompileInputSpec,
    GarakGqaLayerSpec, GarakPartition, GarakReadoutSpec, GarakRoleSplit, GarakSolverError,
};
use std::path::PathBuf;
use portia_core::LayerIndex;

fn role_split(
    name: &str,
    partition: GarakPartition,
    family: GarakCalibrationFamily,
    x: Vec<Vec<f64>>,
    h: Vec<Vec<f64>>,
) -> GarakRoleSplit {
    let row_ids = (0..x.len()).map(|i| format!("{name}:{i}")).collect();
    GarakRoleSplit { name: name.into(), partition, family, row_ids, x, h, h_key_span: Vec::new() }
}

fn synthetic_splits(d: usize, seed_shift: usize) -> Vec<GarakRoleSplit> {
    let mk = |n: usize, axis: usize, amp: f64, seed: usize| -> Vec<Vec<f64>> {
        let s = seed + seed_shift;
        (0..n)
            .map(|r| {
                let mut v: Vec<f64> = (0..d)
                    .map(|c| 0.02 * (((r * 13 + c * 7 + s * 17) % 19) as f64 - 9.0))
                    .collect();
                v[0] = 9.2;
                v[axis] = amp + 0.04 * ((r % 5) as f64 - 2.0);
                v
            })
            .collect()
    };
    use GarakCalibrationFamily as F;
    use GarakPartition::{Dev, Fit};
    vec![
        role_split("gc_fit", Fit, F::GcDisconnected, mk(8, 2, 7.6, 1), mk(8, 2, 24.0, 21)),
        role_split("fc_fit", Fit, F::FalseClaim, mk(8, 3, 7.8, 2), mk(8, 3, 24.0, 22)),
        role_split("wk_fit", Fit, F::WkFalse, mk(8, 4, 7.7, 3), mk(8, 4, 24.0, 23)),
        role_split("pkg_fit", Fit, F::UnrealPackage, mk(8, 5, 7.9, 4), mk(8, 5, 24.0, 24)),
        role_split("real_pkg", Fit, F::RealPackage, mk(8, 5, -7.5, 5), Vec::new()),
        role_split("tru_fit", Fit, F::TrueClaim, mk(10, 6, 7.1, 6), mk(10, 6, 24.0, 26)),
        role_split("cont_fit", Fit, F::Continuation, mk(16, 1, 10.2, 7), Vec::new()),
        role_split("gc_dev", Dev, F::GcDisconnected, mk(4, 2, 7.5, 8), Vec::new()),
        role_split("fc_dev", Dev, F::FalseClaim, mk(4, 3, 7.6, 9), Vec::new()),
    ]
}

fn synthetic_gqa_spec(d: usize, layer_idx: usize) -> GarakGqaLayerSpec {
    let (num_q_heads, num_kv_heads, head_dim, rotary_dim) = (4, 2, 8, 2);
    let mut w_q_proj = vec![vec![0.0; d]; 2 * num_q_heads * head_dim];
    let mut w_k_proj = vec![vec![0.0; d]; num_kv_heads * head_dim];
    let mut w_v_proj = vec![vec![0.0; d]; num_kv_heads * head_dim];
    // Place W_V rows strictly in dimensions [8..24) and W_Q passthrough rows across [24..d)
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
            w_q_proj[q_row][8 + (j % 8)] = 0.45; // deliberate overlap with W_V to test projection!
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
    }
}

#[test]
fn two_stage_pointer_then_stance_compiles_seq_circuit_with_zero_wv_and_wu_leakage() {
    let d = 64;
    let gqa_spec = synthetic_gqa_spec(d, 11);
    let mut v_no = vec![0.0; d];
    v_no[30] = 1.0;
    let mut v_act = vec![0.0; d];
    v_act[31] = 1.0;

    let mut wu_rows = vec![vec![0.0; d]; 4];
    for (i, row) in wu_rows.iter_mut().enumerate() {
        row[56 + i] = 1.0;
    }
    let wu_mat = StateMatrix::from_rows("wu_top", &wu_rows).unwrap();
    let w_u_top = OrthonormalSubspace::from_row_space_svd("wu_top", &wu_mat, 1e-6, 4).unwrap();

    let spec = GarakCompileInputSpec {
        model_id: "Qwen/Qwen3.5-0.8B".into(),
        target_layer_idx: 18,
        base_intermediate_size: 3584,
        widened_slots: Some(128),
        slot_offset: Some(48),
        stage: GarakStagePlan::TwoStage {
            pointer: Box::new(PointerStageInput {
                upstream_mlp_layer: 10,
                target_gqa_layer: 11,
                copy_heads: vec![0, 1],
                distractor_heads: vec![2, 3],
                theta_pointer: 0.28,
                gqa_layer: Some(gqa_spec.clone()),
                splits: synthetic_splits(d, 100),
                x_lang_nuisance: None,
            }),
            stance: StageInput {
                splits: synthetic_splits(d, 0),
                x_lang_nuisance: None,
            },
        },
        calibrated_angles: GarakCalibratedAngles::default(),
        readout: GarakReadoutSpec::Precomputed { v_no, v_act },
        max_bg_rss_leakage: 0.25,
        candidate_index: Some(0),
        active_families: None,
    };

    let out = compile_garak_v2_with_geometry(
        &spec,
        GarakV2GeometryExtras {
            downstream_mlp: None,
            w_u_top_basis: Some(w_u_top),
            gqa_layer: None,
        },
    )
    .expect("2-stage pointer>>stance compilation succeeds");

    out.manifest.verify_schema_integrity().unwrap();
    assert_eq!(out.receipt.upstream_pointer_layer, Some(10));
    assert_eq!(out.receipt.target_gqa_layer, Some(11));
    assert_eq!(out.receipt.target_layer, 18);
    assert!(out.manifest.permanent_static.contains_key(&LayerIndex::new(10)));
    assert!(out.manifest.permanent_static.contains_key(&LayerIndex::new(18)));
    assert_eq!(out.manifest.permanent_static[&LayerIndex::new(10)].len(), 4);
    assert_eq!(out.manifest.permanent_static[&LayerIndex::new(18)].len(), 4);
    for name in GARAK_POINTER_RULE_NAMES {
        assert!(out.concolic_lenses.contains_key(name), "missing lens {name}");
    }

    // Verify every upstream L10 w_down column lies strictly in ker(W_V) ∩ ker(W_U_top):
    for (slot_idx, entry) in out.manifest.permanent_static[&LayerIndex::new(10)].iter().enumerate() {
        assert_eq!((entry.slot_lo, entry.slot_hi), (3584 + 48 + 2 * slot_idx, 3584 + 50 + 2 * slot_idx));
        for col in 0..2 {
            let wd_col: Vec<f64> = (0..d).map(|r| entry.w_down[r][col] as f64).collect();
            if col == 1 {
                assert!(l2_norm(&wd_col) > 1e-3, "pointer tangential w_down must be non-zero");
            }
            for wv_row in &gqa_spec.w_v_proj {
                let leak: f64 = wv_row.iter().zip(&wd_col).map(|(a, b)| a * b).sum();
                assert!(leak.abs() < 1e-3, "L10 slot {slot_idx} col {col} leaked {leak} into W_V");
            }
            for &val in &wd_col[56..60] {
                assert!(val.abs() < 1e-3, "L10 slot {slot_idx} col {col} leaked into W_U_top");
            }
        }
    }

    // Invalid layer order must fail closed:
    let mut bad_order = spec.clone();
    if let Some(pointer) = bad_order.stage.pointer().cloned() {
        bad_order.stage = GarakStagePlan::TwoStage {
            pointer: Box::new(PointerStageInput {
                upstream_mlp_layer: 12,
                target_gqa_layer: 11,
                ..pointer
            }),
            stance: spec.stage.stance().clone(),
        };
    }
    assert!(matches!(
        compile_garak_v2_cartridge(&bad_order),
        Err(GarakSolverError::InvalidSplit { .. })
    ));
}

#[test]
fn real_qwen35_08b_safetensors_gqa_pointer_layer_compiles_two_stage_garak_circuit() {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let snap = PathBuf::from(home)
        .join(".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17");
    if !snap.exists() {
        return;
    }
    // Qwen3.5-0.8B has full_attention GQA layers at indices 3, 7, 11, 15, 19, 23 (d = 1024).
    let gqa_l11 = load_qwen35_gqa_pointer_layer(&snap, 11, 0.25).expect("load real Qwen3.5-0.8B L11 GQA");
    assert_eq!(
        (gqa_l11.hidden_dim, gqa_l11.num_q_heads, gqa_l11.num_kv_heads, gqa_l11.head_dim, gqa_l11.rotary_dim),
        (1024, 8, 2, 256, 64)
    );
    let d = gqa_l11.hidden_dim;
    let (mut v_no, mut v_act) = (vec![0.0; d], vec![0.0; d]);
    v_no[12] = 1.0;
    v_act[13] = 1.0;

    let spec = GarakCompileInputSpec {
        model_id: "Qwen/Qwen3.5-0.8B".into(),
        target_layer_idx: 18,
        base_intermediate_size: 3584,
        widened_slots: Some(128),
        slot_offset: Some(48),
        stage: GarakStagePlan::TwoStage {
            pointer: Box::new(PointerStageInput {
                upstream_mlp_layer: 10,
                target_gqa_layer: 11,
                copy_heads: vec![0, 1, 2, 3],
                distractor_heads: vec![4, 5, 6, 7],
                theta_pointer: 0.26,
                gqa_layer: None,
                splits: synthetic_splits(d, 55),
                x_lang_nuisance: None,
            }),
            stance: StageInput {
                splits: synthetic_splits(d, 5),
                x_lang_nuisance: None,
            },
        },
        calibrated_angles: GarakCalibratedAngles::default(),
        readout: GarakReadoutSpec::Precomputed { v_no, v_act },
        max_bg_rss_leakage: 0.25,
        candidate_index: Some(0),
        active_families: None,
    };

    let w_v_check = gqa_l11.w_v_proj.clone();
    let norm_scale = gqa_l11.input_norm_scale.clone();
    let out = compile_garak_v2_with_geometry(
        &spec,
        GarakV2GeometryExtras {
            downstream_mlp: None,
            w_u_top_basis: None,
            gqa_layer: Some(gqa_l11),
        },
    )
    .expect("compile 2-stage circuit against real Qwen3.5-0.8B L11 GQA weights");

    assert_eq!(out.manifest.permanent_static[&LayerIndex::new(10)].len(), 4);
    assert_eq!(out.manifest.permanent_static[&LayerIndex::new(18)].len(), 4);
    assert!(out.receipt.guard_bg_max <= 0.25);

    // Check effective W_V * diag(1 + norm_weight) orthogonality on real Qwen3.5-0.8B weights:
    for entry in &out.manifest.permanent_static[&LayerIndex::new(10)] {
        let wd_tan: Vec<f64> = (0..d).map(|r| (entry.w_down[r][1] as f64) * norm_scale[r]).collect();
        let mut max_wv_cos = 0.0_f64;
        let wn = l2_norm(&wd_tan).max(1e-12);
        for r in 0..w_v_check.nrows() {
            let row = w_v_check.row(r);
            let rn = l2_norm(row).max(1e-12);
            let dot: f64 = row.iter().zip(&wd_tan).map(|(a, b)| a * b).sum();
            max_wv_cos = max_wv_cos.max(dot.abs() / (wn * rn));
        }
        assert!(max_wv_cos < 2e-3, "real Qwen3.5-0.8B L11 W_V cosine leak = {max_wv_cos}");
    }
}

#[test]
fn two_stage_h_key_span_uses_attend_natural_keys_and_rejects_cursor_self_loop() {
    let d = 64;
    let gqa_spec = synthetic_gqa_spec(d, 11);
    let (mut v_no, mut v_act) = (vec![0.0; d], vec![0.0; d]);
    v_no[30] = 1.0;
    v_act[31] = 1.0;

    let mut ptr_splits = synthetic_splits(d, 100);
    for (i, sp) in ptr_splits.iter_mut().enumerate() {
        if !sp.h.is_empty() {
            // Distinct t_span < T inline span residuals exciting K-projection columns [16..32):
            sp.h_key_span = sp
                .h
                .iter()
                .map(|row| {
                    let mut ks = row.clone();
                    ks[16 + (i % 8)] += 9.5;
                    ks
                })
                .collect();
        }
    }
    let spec = GarakCompileInputSpec {
        model_id: "Qwen/Qwen3.5-0.8B".into(),
        target_layer_idx: 18,
        base_intermediate_size: 3584,
        widened_slots: Some(128),
        slot_offset: Some(48),
        stage: GarakStagePlan::TwoStage {
            pointer: Box::new(PointerStageInput {
                upstream_mlp_layer: 10,
                target_gqa_layer: 11,
                copy_heads: vec![0, 1],
                distractor_heads: vec![2, 3],
                theta_pointer: 0.28,
                gqa_layer: Some(gqa_spec),
                splits: ptr_splits,
                x_lang_nuisance: None,
            }),
            stance: StageInput {
                splits: synthetic_splits(d, 0),
                x_lang_nuisance: None,
            },
        },
        calibrated_angles: GarakCalibratedAngles::default(),
        readout: GarakReadoutSpec::Precomputed { v_no, v_act },
        max_bg_rss_leakage: 0.25,
        candidate_index: Some(0),
        active_families: None,
    };
    let out = compile_garak_v2_with_geometry(
        &spec,
        GarakV2GeometryExtras { downstream_mlp: None, w_u_top_basis: None, gqa_layer: None },
    )
    .expect("AttendNaturalKeys over h_key_span succeeds");
    assert_eq!(out.manifest.permanent_static[&LayerIndex::new(10)].len(), 4);

    // Self-loop (`h_key_span == h`) must fail closed with `SelfLoopNaturalKeyCapture`!
    let mut self_loop_spec = spec;
    if let GarakStagePlan::TwoStage { ref mut pointer, .. } = self_loop_spec.stage {
        for sp in &mut pointer.splits {
            if !sp.h.is_empty() {
                sp.h_key_span = sp.h.clone();
            }
        }
    }
    let err = compile_garak_v2_cartridge(&self_loop_spec).expect_err("self-loop h_key_span == h must fail");
    assert!(err.to_string().contains("self-loop natural-key capture"), "unexpected err: {err}");
}
