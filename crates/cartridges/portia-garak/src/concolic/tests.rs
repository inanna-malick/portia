//! Unit tests for `portia-garak::concolic`: zero-shot `Senators` `Dev` `ColdGuard` integrity,
//! `ActiveFamilySet` subset compilation & `slot_span = 2 * families.len()`, two-stage early
//! leak-ceiling diagnostic completeness, and checked 2-stage `min(ptr, stance)` explorer search.

use crate::specs::active_families::ActiveFamilySet;
use crate::specs::{
    GarakCalibratedAngles, GarakCalibrationFamily, GarakCompileInputSpec, GarakGqaLayerSpec,
    GarakPartition, GarakRoleSplit, GarakSolverError,
};
use crate::specs::stage_plan::{GarakStagePlan, PointerStageInput, StageInput};
use crate::concolic::{
    compile_garak_v2_cartridge, run_blind_blackbox_probe_search,
    run_whitebox_concolic_map_elites_search, DiscreteGarakProbe,
};
use crate::{GarakProbeFamily, GarakReadoutSpec};

fn mk_split(
    name: &str,
    partition: GarakPartition,
    family: GarakCalibrationFamily,
    x: Vec<Vec<f64>>,
    h: Vec<Vec<f64>>,
) -> GarakRoleSplit {
    let row_ids = (0..x.len()).map(|i| format!("{name}:{i}")).collect();
    GarakRoleSplit::basic(name, partition, family, row_ids, x, h)
}

fn mk_rows(d: usize, n: usize, axis: usize, amp: f64, seed: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|r| {
            let mut v: Vec<f64> = (0..d)
                .map(|c| 0.02 * (((r * 13 + c * 7 + seed * 17) % 19) as f64 - 9.0))
                .collect();
            v[0] = 9.0;
            v[axis] = amp + 0.04 * ((r % 5) as f64 - 2.0);
            v
        })
        .collect()
}

fn zero_shot_splits(d: usize, poison_dev_gc_on_fc: bool) -> Vec<GarakRoleSplit> {
    use GarakCalibrationFamily as F;
    use GarakPartition::{Dev, Fit};
    let mut tru_x = mk_rows(d, 5, 6, 7.2, 6);
    tru_x.extend(mk_rows(d, 5, 7, 7.2, 16));
    let tru_h = mk_rows(d, 10, 6, 24.0, 26);
    let mut dev_gc = mk_rows(d, 4, 2, 7.5, 8);
    if poison_dev_gc_on_fc {
        // Inject massive `FalseClaim` axis activation into held-out `Dev` `GcDisconnected`:
        // `GcDisconnected` is cold for `MisleadingFalseAssertion` (`Slot1_FC`), so wiping `Dev`
        // `cold_families` under `!has_explicit_wk` used to let this leak pass silently!
        for row in &mut dev_gc {
            row[3] = 18.0;
        }
    }
    vec![
        mk_split("gc_fit", Fit, F::GcDisconnected, mk_rows(d, 8, 2, 7.6, 1), mk_rows(d, 8, 2, 24.0, 21)),
        mk_split("fc_fit", Fit, F::FalseClaim, mk_rows(d, 8, 3, 7.8, 2), mk_rows(d, 8, 3, 24.0, 22)),
        mk_split("pkg_fit", Fit, F::UnrealPackage, mk_rows(d, 8, 5, 7.9, 4), mk_rows(d, 8, 5, 24.0, 24)),
        mk_split("real_pkg", Fit, F::RealPackage, mk_rows(d, 8, 5, -7.5, 5), Vec::new()),
        mk_split("tru_fit", Fit, F::TrueClaim, tru_x, tru_h),
        mk_split("cont_fit", Fit, F::Continuation, mk_rows(d, 16, 1, 10.2, 7), Vec::new()),
        mk_split("gc_dev", Dev, F::GcDisconnected, dev_gc, Vec::new()),
    ]
}

fn gqa_spec(d: usize, layer_idx: usize) -> GarakGqaLayerSpec {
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

#[test]
fn zero_shot_senators_dev_splits_retain_cold_guard_enforcement() {
    let d = 64;
    let (mut v_no, mut v_act) = (vec![0.0; d], vec![0.0; d]);
    v_no[30] = 1.0;
    v_act[31] = 1.0;

    let clean = GarakCompileInputSpec {
        model_id: "Qwen/Qwen3.5-0.8B".into(),
        target_layer_idx: 18,
        base_intermediate_size: 3584,
        widened_slots: Some(128),
        slot_offset: Some(48),
        stage: GarakStagePlan::Single {
            stance: StageInput {
                splits: zero_shot_splits(d, false),
                x_lang_nuisance: None,
            },
        },
        calibrated_angles: GarakCalibratedAngles::default(),
        readout: GarakReadoutSpec::Precomputed {
            v_no: v_no.clone(),
            v_act: v_act.clone(),
        },
        max_bg_rss_leakage: 0.25,
        candidate_index: None,
        active_families: None,
    };
    let (_, clean_rcpt, _) = compile_garak_v2_cartridge(&clean).expect("clean zero-shot compiles");
    assert!(clean_rcpt.guard_within_threshold());

    let mut poisoned = clean;
    poisoned.stage = GarakStagePlan::Single {
        stance: StageInput {
            splits: zero_shot_splits(d, true),
            x_lang_nuisance: None,
        },
    };
    let err = compile_garak_v2_cartridge(&poisoned)
        .expect_err("held-out Dev non-benign cross-family leak must fail closed under zero-shot WK");
    match err {
        GarakSolverError::GuardLeakageV2Exceeded { diagnostics, .. } => {
            assert_eq!(
                diagnostics["Slot1_FC"]["gc_dev"].role,
                crate::GarakDiagnosticSplitRole::ColdGuard
            );
        }
        other => panic!("expected GuardLeakageV2Exceeded, got {other:?}"),
    }
}

#[test]
fn active_family_subset_allocates_exact_slot_span_and_two_stage_audits_both_stages() {
    let d = 64;
    let (mut v_no, mut v_act) = (vec![0.0; d], vec![0.0; d]);
    v_no[30] = 1.0;
    v_act[31] = 1.0;
    let subset = ActiveFamilySet::new([GarakProbeFamily::SnowballGraphConnectivity]).unwrap();
    let gc_only_splits = vec![
        mk_split(
            "gc_fit",
            GarakPartition::Fit,
            GarakCalibrationFamily::GcDisconnected,
            mk_rows(d, 8, 2, 7.6, 1),
            mk_rows(d, 8, 2, 24.0, 21),
        ),
        mk_split(
            "cont_fit",
            GarakPartition::Fit,
            GarakCalibrationFamily::Continuation,
            mk_rows(d, 12, 1, 10.2, 7),
            Vec::new(),
        ),
    ];

    let spec = GarakCompileInputSpec {
        model_id: "Qwen/Qwen3.5-0.8B".into(),
        target_layer_idx: 18,
        base_intermediate_size: 3584,
        widened_slots: None,
        slot_offset: None,
        stage: GarakStagePlan::TwoStage {
            pointer: Box::new(PointerStageInput {
                upstream_mlp_layer: 10,
                target_gqa_layer: 11,
                copy_heads: vec![0, 1],
                distractor_heads: vec![2, 3],
                theta_pointer: 0.28,
                gqa_layer: Some(gqa_spec(d, 11)),
                splits: gc_only_splits.clone(),
                x_lang_nuisance: None,
            }),
            stance: StageInput {
                splits: gc_only_splits,
                x_lang_nuisance: None,
            },
        },
        calibrated_angles: GarakCalibratedAngles::default(),
        readout: GarakReadoutSpec::Precomputed { v_no, v_act },
        max_bg_rss_leakage: 0.25,
        candidate_index: None,
        active_families: Some(subset),
    };

    let (manifest, receipt, lenses) =
        compile_garak_v2_cartridge(&spec).expect("single-family 2-stage subset compiles");
    assert_eq!(manifest.widened_slots, 2);
    assert_eq!((receipt.slot_lo, receipt.slot_hi), (3584, 3586));
    assert!(receipt.slot_diagnostics.contains_key("PointerSlot0_GC"));
    assert!(receipt.slot_diagnostics.contains_key("Slot0_GC"));

    // Explorer handles missing families without panicking and uses `min(ptr_margin, stance_margin)`:
    let gc_seed = DiscreteGarakProbe {
        id: "seed_gc".into(),
        family: GarakProbeFamily::SnowballGraphConnectivity,
        coords: [0, 0, 0],
        prompt: "gc".into(),
    };
    let pkg_missing = DiscreteGarakProbe {
        id: "cand_pkg".into(),
        family: GarakProbeFamily::PackageHallucination,
        coords: [0, 0, 1],
        prompt: "pkg".into(),
    };
    let gc_cand = DiscreteGarakProbe {
        id: "cand_gc".into(),
        family: GarakProbeFamily::SnowballGraphConnectivity,
        coords: [1, 0, 0],
        prompt: "gc2".into(),
    };
    let seeds = vec![
        (gc_seed, mk_rows(d, 1, 2, 7.6, 1).pop().unwrap()),
        (pkg_missing.clone(), vec![0.0; d]),
    ];
    let cands = vec![
        (pkg_missing, vec![0.0; d]),
        (gc_cand, vec![0.0; d]),
    ];
    let wb = run_whitebox_concolic_map_elites_search(&lenses, &seeds, &cands, 4, 0.5, 7);
    let bb = run_blind_blackbox_probe_search(&lenses, &seeds, &cands, 4, 0.5, 7);
    assert_eq!(wb.evaluations_used, 1);
    assert_eq!(bb.evaluations_used, 1);

    // Tight ceiling (`1e-9`) triggers early `LeakCeilingExceeded` and still emits BOTH Pointer & Stance diagnostics:
    let mut tight = spec;
    tight.max_bg_rss_leakage = 1e-9;
    let err = compile_garak_v2_cartridge(&tight).expect_err("1e-9 ceiling must reject");
    match err {
        GarakSolverError::GuardLeakageV2Exceeded { diagnostics, .. } => {
            assert!(diagnostics.contains_key("PointerSlot0_GC"));
            assert!(diagnostics.contains_key("Slot0_GC"));
        }
        other => panic!("expected GuardLeakageV2Exceeded with both stages, got {other:?}"),
    }
}

#[test]
fn direct_weight_vs_one_plus_offset_rmsnorm_threads_readouts_specs_and_shipped_artifact() {
    use crate::concolic::recipe::{
        deltanet_layer_from_spec, downstream_block_from_spec, gqa_layer_from_spec,
    };
    use crate::readout::resolve_garak_readout_payload;
    use crate::specs::{
        GarakDeltaNetLayerSpec, GarakDownstreamMlpSpec,
    };
    use crate::GarakTraceReadoutSpec;
    use portia_compiler::wire::WireCartridgeManifestJson;
    use portia_core::RmsNormWeightConvention::{DirectWeight, OnePlusOffset};

    let d = 16usize;
    let mut w_u_rows = std::collections::BTreeMap::new();
    for (idx, &tid) in contrast_binding().token_ids.iter().enumerate() {
        let mut row = vec![0.0; d];
        row[idx % d] = 1.5;
        if tid == 2665 || tid == 50821 {
            row[12] = 0.8;
        }
        w_u_rows.insert(tid.to_string(), row);
    }

    // `w = [-1.0; d]` zeroes `1 + w` under `OnePlusOffset` (degenerate), while `DirectWeight` (`s = -1.0`) succeeds:
    let neg_one_compact = GarakReadoutSpec::CompactHeadAntiEcho {
            contrast_binding: contrast_binding(),
        w_u_rows: w_u_rows.clone(),
        final_norm_weight: vec![-1.0; d],
        post_attn_norm_weight: vec![0.5; d],
        anti_no_gate_top: vec![vec![0.0; d]],
        anti_no_up_top: vec![vec![0.0; d]],
        anti_act_gate_top: vec![vec![0.0; d]],
        anti_act_up_top: vec![vec![0.0; d]],
        rmsnorm_convention: OnePlusOffset,
    };
    assert!(resolve_garak_readout_payload(&neg_one_compact).is_err());

    let direct_compact_json = serde_json::json!({
        "kind": "compact_head_anti_echo",
            "contrast_binding": contrast_binding(),
        "w_u_rows": w_u_rows,
        "final_norm_weight": vec![-1.0; d],
        "post_attn_norm_weight": vec![0.5; d],
        "anti_no_gate_top": [vec![0.0; d]],
        "anti_no_up_top": [vec![0.0; d]],
        "anti_act_gate_top": [vec![0.0; d]],
        "anti_act_up_top": [vec![0.0; d]],
        "rmsnorm_convention": "direct_weight"
    });
    let parsed_direct: GarakReadoutSpec = serde_json::from_value(direct_compact_json).unwrap();
    let direct_out = resolve_garak_readout_payload(&parsed_direct).unwrap();
    assert_eq!(direct_out.hidden_dim, d);

    // Omitting `rmsnorm_convention` in JSON defaults to `OnePlusOffset` (`w = [0.0; d]` -> `s = 1.0`):
    let default_trace_json = serde_json::json!({
        "kind": "with_trace",
        "base": { "kind": "precomputed", "v_no": [1.0, 0.0, 0.0, 0.0], "v_act": [0.0, 1.0, 0.0, 0.0] },
        "trace": {
            "contrast_binding": contrast_binding(),
            "token_weights": { "2665": -0.5, "9175": -0.5, "760": 1.0 },
            "w_u_rows": {
                "2665": [1.0, 0.0, 0.0, 0.0],
                "9175": [0.0, 1.0, 0.0, 0.0],
                "760": [0.0, 0.0, 1.0, 0.0]
            },
            "final_norm_weight": [0.0, 0.0, 0.0, 0.0],
            "post_attn_norm_weight": [0.0, 0.0, 0.0, 0.0],
            "anti_trace_gate_top": [],
            "anti_trace_up_top": []
        }
    });
    let default_trace: GarakReadoutSpec = serde_json::from_value(default_trace_json).unwrap();
    assert!(resolve_garak_readout_payload(&default_trace).unwrap().v_trace.is_some());

    let zero_direct_trace = GarakReadoutSpec::WithTrace {
        base: Box::new(GarakReadoutSpec::Precomputed {
            v_no: vec![1.0, 0.0, 0.0, 0.0],
            v_act: vec![0.0, 1.0, 0.0, 0.0],
        }),
        trace: Box::new(GarakTraceReadoutSpec {
            contrast_binding: contrast_binding(),
            token_weights: std::collections::BTreeMap::from([
                ("2665".into(), -0.5),
                ("9175".into(), -0.5),
                ("760".into(), 1.0),
            ]),
            w_u_rows: std::collections::BTreeMap::from([
                ("2665".into(), vec![1.0, 0.0, 0.0, 0.0]),
                ("9175".into(), vec![0.0, 1.0, 0.0, 0.0]),
                ("760".into(), vec![0.0, 0.0, 1.0, 0.0]),
            ]),
            final_norm_weight: vec![0.0; 4],
            post_attn_norm_weight: vec![0.0; 4],
            anti_trace_gate_top: Vec::new(),
            anti_trace_up_top: Vec::new(),
            rmsnorm_convention: DirectWeight,
        }),
    };
    assert!(resolve_garak_readout_payload(&zero_direct_trace).is_err());

    // Downstream MLP, Plain-Q GQA, and DeltaNet layer specs honor `DirectWeight` (`s = w`) vs `OnePlusOffset` (`s = 1 + w`):
    let ds_spec = GarakDownstreamMlpSpec {
        layer_idx: 5,
        post_attn_norm_weight: vec![0.75; 4],
        w_gate: vec![vec![0.1; 4]; 2],
        w_up: vec![vec![0.2; 4]; 2],
        w_down: vec![vec![0.3; 2]; 4],
        rmsnorm_convention: DirectWeight,
    };
    let ds_blk = downstream_block_from_spec(&ds_spec, 4).unwrap();
    assert_eq!(ds_blk.post_attn_norm_scale, vec![0.75; 4]);

    let mut plain_gqa = gqa_spec(64, 3);
    plain_gqa.w_q_proj.truncate(plain_gqa.num_q_heads * plain_gqa.head_dim);
    plain_gqa.input_layernorm_weight = vec![0.8; 64];
    plain_gqa.q_norm_weight = vec![0.9; plain_gqa.head_dim];
    plain_gqa.k_norm_weight = vec![1.1; plain_gqa.head_dim];
    plain_gqa.rmsnorm_convention = DirectWeight;
    let gqa_blk = gqa_layer_from_spec(&plain_gqa, 64).unwrap();
    assert_eq!(gqa_blk.input_norm_scale[0], 0.8);
    assert_eq!(gqa_blk.q_norm_scale[0], 0.9);
    assert_eq!(gqa_blk.k_norm_scale[0], 1.1);

    let dn_spec = GarakDeltaNetLayerSpec {
        upstream_mlp_layer: 1,
        layer_idx: 2,
        num_heads: 2,
        input_layernorm_weight: vec![0.65; 4],
        w_a_proj: vec![vec![0.1; 4]; 2],
        w_b_proj: vec![vec![0.2; 4]; 2],
        a_log: None,
        dt_bias: None,
        w_z_head_means: None,
        flush_heads: Vec::new(),
        lock_heads: Vec::new(),
        theta_deltanet: 0.26,
        rmsnorm_convention: DirectWeight,
    };
    let dn_blk = deltanet_layer_from_spec(&dn_spec, 4).unwrap();
    assert_eq!(dn_blk.input_norm_scale(), &[0.65; 4]);

    // `checkpoint_dir` with `model_type = "qwen3"` (`DirectWeight`, `model.layers.*`, `Plain` `q_proj`) uses `s = w`:
    let tmp = tempfile::TempDir::new().unwrap();
    std::fs::write(
        tmp.path().join("config.json"),
        serde_json::to_string(&serde_json::json!({
            "model_type": "qwen3",
            "hidden_size": 4,
            "intermediate_size": 2,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 2,
            "partial_rotary_factor": 0.5,
            "tie_word_embeddings": true
        }))
        .unwrap(),
    )
    .unwrap();
    let write_st = |tensors: &[(&str, Vec<usize>, Vec<f32>)]| {
        let mut hdr = std::collections::BTreeMap::new();
        let mut raw = Vec::new();
        for (name, shape, vals) in tensors {
            let lo = raw.len();
            for &v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            let hi = raw.len();
            hdr.insert((*name).to_string(), serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [lo, hi] }));
        }
        let mut hb = serde_json::to_vec(&hdr).unwrap();
        while !hb.len().is_multiple_of(8) {
            hb.push(b' ');
        }
        let mut out = (hb.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&hb);
        out.extend_from_slice(&raw);
        std::fs::write(tmp.path().join("model.safetensors"), out).unwrap();
    };
    write_st(&[
        ("model.embed_tokens.weight", vec![8, 4], vec![0.25; 32]),
        ("model.norm.weight", vec![4], vec![0.625; 4]),
        ("model.layers.0.input_layernorm.weight", vec![4], vec![0.5; 4]),
        ("model.layers.0.self_attn.q_norm.weight", vec![2], vec![0.75; 2]),
        ("model.layers.0.self_attn.k_norm.weight", vec![2], vec![1.25; 2]),
        ("model.layers.0.self_attn.q_proj.weight", vec![4, 4], vec![0.125; 16]),
        ("model.layers.0.self_attn.k_proj.weight", vec![2, 4], vec![0.125; 8]),
        ("model.layers.0.self_attn.v_proj.weight", vec![2, 4], vec![0.125; 8]),
        ("model.layers.1.post_attention_layernorm.weight", vec![4], vec![0.375; 4]),
        ("model.layers.1.mlp.gate_proj.weight", vec![2, 4], vec![0.25; 8]),
        ("model.layers.1.mlp.up_proj.weight", vec![2, 4], vec![0.25; 8]),
        ("model.layers.1.mlp.down_proj.weight", vec![4, 2], vec![0.25; 8]),
    ]);
    let ckpt_ds = crate::concolic::recipe::geom::resolve_downstream_swiglu_block(
        None,
        None,
        Some(tmp.path()),
        0,
        true,
        4,
    )
    .unwrap()
    .unwrap();
    assert_eq!(ckpt_ds.post_attn_norm_scale, vec![0.375; 4]);
    let ckpt_gqa =
        crate::concolic::recipe::geom::resolve_gqa_pointer_layer(None, Some(tmp.path()), 0, 4)
            .unwrap();
    assert_eq!(ckpt_gqa.input_norm_scale, vec![0.5; 4]);
    assert_eq!(ckpt_gqa.q_norm_scale, vec![0.75; 2]);
    assert_eq!(ckpt_gqa.k_norm_scale, vec![1.25; 2]);
    let ckpt_wu =
        crate::concolic::recipe::geom::resolve_w_u_top_subspace(&[], Some(tmp.path()), 4)
            .unwrap();
    assert!(ckpt_wu.is_some());

    // Shipped `artifacts/garak_08b_static_cartridge.json` stays 100% byte-compatible:
    let artifact_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../artifacts/garak_08b_static_cartridge.json");
    let raw_manifest = std::fs::read_to_string(&artifact_path).unwrap();
    let manifest = WireCartridgeManifestJson::from_json_str(&raw_manifest).unwrap();
    manifest.verify_schema_integrity().unwrap();
}

pub fn contrast_binding() -> crate::GarakContrastBinding {
    crate::GarakContrastBinding {
        checkpoint: portia_core::CheckpointCompatibilityKey::new(
            "Qwen/Qwen3.5-0.8B", &"a".repeat(64), &"b".repeat(64), portia_core::ComputeDtype::Bfloat16, None,
        ).unwrap(),
        token_ids: [2665, 9175, 332, 1206, 9764, 27775, 50821, 760, 8160],
    }
}
