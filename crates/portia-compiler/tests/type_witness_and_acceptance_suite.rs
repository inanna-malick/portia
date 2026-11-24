//! Type-Witness & Receipt Acceptance Invariant Suite (`|Type| == |ValidStates|`, fail-closed nullspaces,
//! `tiered_union` mandatory-rank overflow, signed `FocusHeadGates`, validated optional `.safetensors`
//! IO, authoritative `WireBisimulationReceipt::compute_acceptance`, and scaled `faer` `l2_norm`).

use portia_compiler::discovery::gqa_bus::GqaPointerLayer;
use portia_compiler::error::V2CompilerError;
use portia_compiler::ir::{
    EpistemicBridgeAudit, GqaWindow, HeadPartition, Locus, NonEmptyHeads, Organ, PointerActuation,
};
use portia_compiler::lowering::{
    build_union_forbidden_subspace, compile_circuit, CaptureRegistry, ModelGeometryTables,
    RuleCaptureData,
};
use portia_compiler::numerics::checkpoint::io::{
    load_optional_safetensor_f64, load_qwen35_deltanet_layer, load_safetensor_f64,
    load_w_u_top_singular_subspace,
};
use portia_compiler::numerics::sod::{ChordalAngleRad, StiefelChordalFrame};
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::{dot_f64, l2_norm, StateMatrix};
use portia_compiler::solvers::deltanet::control::{DeltaNetControlAudit, DeltaNetControlAuditKind};
use portia_compiler::solvers::mlp::control::ReflexClampAudit;
use portia_compiler::solvers::V2SolverConfig;
use portia_compiler::wire::{
    DEFAULT_SWIGLU_LEAK_CEILING, ModeDecodeAudit, ResidualSource, WireBisimulationReceipt,
    WireCartridgeManifestJson, WireSlotEntryJson,
};
use portia_compiler::EpistemicAxis;
use portia_core::LayerIndex;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

fn subspace_from_rows(rows: &[Vec<f64>]) -> OrthonormalSubspace {
    let mat = StateMatrix::from_rows("test_subspace", rows).unwrap();
    OrthonormalSubspace::from_row_space_svd("test_subspace", &mat, 1e-9, rows.len()).unwrap()
}

fn write_raw_safetensors(path: &Path, header_json: &str, payload: &[u8]) {
    let mut bytes = Vec::with_capacity(8 + header_json.len() + payload.len());
    bytes.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header_json.as_bytes());
    bytes.extend_from_slice(payload);
    fs::write(path, bytes).expect("write test safetensors");
}

fn write_f32_checkpoint(dir: &Path, tensors: &[(&str, &[usize], &[f32])]) {
    fs::create_dir_all(dir).unwrap();
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for &(name, shape, vals) in tensors {
        let start = payload.len();
        for &v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let end = payload.len();
        header.insert(
            name.to_string(),
            serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, end]}),
        );
    }
    let header_str = serde_json::Value::Object(header).to_string();
    write_raw_safetensors(&dir.join("model.safetensors"), &header_str, &payload);
}

fn sample_valid_receipt() -> WireBisimulationReceipt {
    let win = GqaWindow::new(LayerIndex::new(14), LayerIndex::new(15)).unwrap();
    let bridge = EpistemicBridgeAudit {
        bridge_name: "bus#1".into(), window: win, axes_stamped: vec![EpistemicAxis::Verification],
        reader_count: 1, min_matched_qk_gain: 0.42, max_cross_axis_crosstalk: 1e-4,
        max_wv_leakage: 1e-5, max_post_bf16_wv_leakage: 2e-3,
    };
    let dn_scrub = DeltaNetControlAudit {
        leaf_label: "scrub_l17".into(), upstream_mlp_layer: 16, target_deltanet_layer: 17,
        wu_leakage_norm: 1e-3,
        detail: DeltaNetControlAuditKind::DecayScrub {
            min_flush_head_da: 0.35, max_lock_head_da: -0.08, max_beta_crosstalk: 0.02,
        },
    };
    let dn_shield = DeltaNetControlAudit {
        leaf_label: "shield_l17".into(), upstream_mlp_layer: 16, target_deltanet_layer: 17,
        wu_leakage_norm: 1e-3,
        detail: DeltaNetControlAuditKind::WriteShield {
            max_shield_head_db: -0.40, max_alpha_crosstalk: 0.01, max_unshielded_beta_crosstalk: 0.02,
        },
    };
    let reflex = ReflexClampAudit {
        leaf_label: "clamp_l23".into(), upstream_mlp_layer: 22, target_mlp_layer: 23,
        clamped_neuron_indices: vec![3, 9], mean_gate_delta_on_clamped: -0.25,
        direct_reflex_dir_leak: 1e-3, wu_leakage_norm: 1e-3,
        mean_downstream_reflex_suppression: 0.18,
    };
    WireBisimulationReceipt {
        total_leaves_verified: 4, positive_rows_checked: 8, negative_rows_checked: 16,
        min_positive_gate_pre_silu: 3.1, max_negative_gate_pre_silu: -8.1,
        max_negative_swiglu_leak_l2: 0.004, leak_ceiling: DEFAULT_SWIGLU_LEAK_CEILING,
        min_positive_chordal_cosine: 0.96,
        mode_decode: ModeDecodeAudit::new(8, 8).unwrap(),
        residual_source: ResidualSource::SolverPostFitGateAndPushAudit,
        epistemic_bridges: vec![bridge], deltanet_controls: vec![dn_scrub, dn_shield],
        reflex_clamps: vec![reflex],
    }
}

#[test]
fn sealed_mode_decode_chordal_angle_gqa_window_and_head_partition_reject_invalid_wire_states() {
    let dec = ModeDecodeAudit::new(5, 4).unwrap();
    let ModeDecodeAudit::Decoded(verified) = dec else { panic!("expected Decoded") };
    assert_eq!((verified.checked(), verified.matches(), dec.is_exact()), (5, 4, false));

    for ok in ["0.0", "0.45", "-1.40"] { assert!(serde_json::from_str::<ChordalAngleRad>(ok).is_ok()); }
    for bad in ["1.45", "-1.55"] { assert!(serde_json::from_str::<ChordalAngleRad>(bad).is_err()); }
    assert!(serde_json::from_str::<GqaWindow>(r#"{"upstream_mlp":14,"target_gqa":15}"#).is_ok());
    assert!(serde_json::from_str::<GqaWindow>(r#"{"upstream_mlp":15,"target_gqa":15}"#).is_err());
    assert!(serde_json::from_str::<GqaWindow>(r#"{"upstream_mlp":18,"target_gqa":15}"#).is_err());
    assert!(serde_json::from_str::<HeadPartition>(r#"{"symbolic_copy":[0,2],"broad_semantic":[1,3]}"#).is_ok());
    assert!(serde_json::from_str::<HeadPartition>(r#"{"symbolic_copy":[0,2],"broad_semantic":[2,3]}"#).is_err());
    assert!(serde_json::from_str::<NonEmptyHeads>("[0,2]").is_ok());
    assert!(serde_json::from_str::<NonEmptyHeads>("[]").is_err());
    assert!(serde_json::from_str::<NonEmptyHeads>("[2,2]").is_err());
}

#[test]
fn stiefel_frame_fails_closed_when_free_fiber_radius_collapses_into_forbidden_nullspace() {
    let d = 16;
    let (mut h_row, mut forb_vec, mut target) = (vec![0.0; d], vec![0.0; d], vec![0.0; d]);
    h_row[0] = 20.0;
    h_row[1] = 2.0;
    forb_vec[0] = 1.0;
    target[2] = 1.0;
    let pos_res = StateMatrix::from_rows("pos_res", &[h_row]).unwrap();
    let q_forb = subspace_from_rows(&[forb_vec]);
    let err = StiefelChordalFrame::construct(
        "collapsed_fiber_rule", &pos_res, &target, ChordalAngleRad::new(0.25), Some(&q_forb),
    ).expect_err("must fail closed when free_r <= 0.25 * residual_radius");
    assert!(matches!(err, V2CompilerError::InsufficientFreeFiberRadius { .. }));
}

#[test]
fn coalesce_and_tiered_union_mandatory_priority_rank_overflow_fail_closed() {
    let d = 32;
    let basis_rows: Vec<Vec<f64>> = (0..30).map(|i| { let mut r = vec![0.0; d]; r[i] = 1.0; r }).collect();

    // 1. Direct `OrthonormalSubspace::tiered_union` (#7) fails closed on mandatory overflow:
    let q3_a = subspace_from_rows(&basis_rows[..3]);
    let q3_b = subspace_from_rows(&basis_rows[3..6]);
    assert!(matches!(
        OrthonormalSubspace::tiered_union("tiered_hi_overflow", d, &[&q3_a, &q3_b], &[], &[], 4),
        Err(V2CompilerError::MandatoryForbiddenRankExceeded { mandatory_rank: 6, max_rank: 4, .. })
    ));
    assert!(matches!(
        OrthonormalSubspace::tiered_union("tiered_zero_cap", d, &[&q3_a], &[], &[], 0),
        Err(V2CompilerError::MandatoryForbiddenRankExceeded { mandatory_rank: 3, max_rank: 0, .. })
    ));
    assert_eq!(OrthonormalSubspace::tiered_union("tiered_empty_zero", d, &[], &[], &[], 0).unwrap().rank(), 0);

    // 2. Coalesce `build_union_forbidden_subspace` fails closed when mandatory > d - 4 = 28:
    let q_hi_a = subspace_from_rows(&basis_rows[..15]).with_all_priority();
    let q_hi_b = subspace_from_rows(&basis_rows[15..30]).with_all_priority();
    assert!(matches!(
        build_union_forbidden_subspace("over_mandatory", d, &[q_hi_a, q_hi_b]),
        Err(V2CompilerError::MandatoryForbiddenRankExceeded { mandatory_rank: 30, max_rank: 28, .. })
    ));

    // 3. Mandatory rank 4 + optional tail rank 8 in d=32 compresses cleanly to budget `d - 24 = 8`:
    let q_mand = subspace_from_rows(&basis_rows[..4]).with_all_priority();
    let (q_opt, truncated_tail) = build_union_forbidden_subspace(
        "mixed_tiers", d, &[q_mand.clone(), subspace_from_rows(&basis_rows[4..8]), subspace_from_rows(&basis_rows[8..12])],
    ).expect("optional tail must compress cleanly");
    let q_union = q_opt.expect("non-empty union");
    assert_eq!((q_union.rank(), q_union.priority_cols(), truncated_tail), (8, 4, 4));
    for col in 0..q_mand.rank() {
        assert!(l2_norm(&q_union.project_out(q_mand.basis_col(col))) < 1e-12);
    }
}

#[test]
fn focus_head_gates_preserves_signed_gate_theta_and_cancels_opposite_angles() {
    let (d, num_q, num_kv, hd, rot) = (64usize, 4usize, 2usize, 8usize, 4usize);
    let mut wq = vec![vec![0.0; d]; 2 * num_q * hd];
    let wk = vec![vec![0.0; d]; num_kv * hd];
    let mut wv = vec![vec![0.0; d]; num_kv * hd];
    for (r, row) in wv.iter_mut().enumerate() { row[r] = 1.2; }
    for i in 0..hd {
        wq[hd + i][24 + i] = 1.5; // head 0 gate rows (orthogonal to W_V in 0..16)
        wq[2 * hd + hd + i][32 + i] = 1.5; // head 1 gate rows
    }
    let mut geom = ModelGeometryTables {
        model_id: "Qwen/Qwen3.5-0.8B-Base".into(), base_intermediate_size: 256,
        widened_slot_capacity: 16, ..Default::default()
    };
    geom.gqa_layers.insert(15, GqaPointerLayer {
        layer_idx: 15, hidden_dim: d, num_q_heads: num_q, num_kv_heads: num_kv,
        head_dim: hd, rotary_dim: rot, input_norm_scale: vec![1.0; d],
        q_norm_scale: vec![1.0; hd], k_norm_scale: vec![1.0; hd],
        w_q_proj: StateMatrix::from_rows("wq", &wq).unwrap(),
        w_k_proj: StateMatrix::from_rows("wk", &wk).unwrap(),
        w_v_proj: StateMatrix::from_rows("wv", &wv).unwrap(),
    });
    let mut on = vec![0.0; d]; on[48] = 4.5;
    let mut res = vec![0.0; d]; res[52] = 18.0;
    let mut off = vec![0.0; d]; off[49] = 3.5;
    let loc = Locus::new();
    let mut reg = CaptureRegistry::new();
    reg.bind_locus_slice(loc, LayerIndex::new(14), RuleCaptureData::standard_positive(
        StateMatrix::from_rows("on", &[on]).unwrap(),
        StateMatrix::from_rows("res", &[res]).unwrap(),
        StateMatrix::from_rows("off", &[off]).unwrap(),
        V2SolverConfig::default(),
    ));
    let win = GqaWindow::before_gqa(LayerIndex::new(15)).unwrap();
    let mk = |theta: f64| loc.drives(Organ::SubmergedPointer {
        window: win,
        actuation: PointerActuation::FocusHeadGates {
            boost_symbolic_copy_heads: vec![0],
            squelch_broad_semantic_heads: NonEmptyHeads::try_new([1]).unwrap(),
        },
        angle: ChordalAngleRad::new(theta),
    });
    let out_pos = compile_circuit(&mk(0.30), &reg, &geom).unwrap();
    let out_neg = compile_circuit(&mk(-0.30), &reg, &geom).unwrap();
    let tan_pos: Vec<f64> = out_pos.manifest.permanent_static[&LayerIndex::new(14)][0]
        .w_down.iter().map(|r| r[1] as f64).collect();
    let tan_neg: Vec<f64> = out_neg.manifest.permanent_static[&LayerIndex::new(14)][0]
        .w_down.iter().map(|r| r[1] as f64).collect();
    let cos = dot_f64(&tan_pos, &tan_neg) / (l2_norm(&tan_pos) * l2_norm(&tan_neg));
    assert!(cos < -0.999, "FocusHeadGates(-0.3) must negate tangential gate generator, got cos={cos}");

    // Opposite-angle co-triggered FocusHeadGates(+0.3) + FocusHeadGates(-0.3) cancel to 0 slots:
    let cancelled = compile_circuit(&mk(0.30).and(mk(-0.30)), &reg, &geom).unwrap();
    assert!(cancelled.manifest.permanent_static.is_empty());
}

#[test]
fn receipt_compute_acceptance_and_manifest_schema_enforce_every_attached_organ_audit() {
    let clean = sample_valid_receipt();
    assert!(clean.compute_acceptance().all_passed());
    let wrap = |rcpt: WireBisimulationReceipt| {
        let mut permanent_static = BTreeMap::new();
        permanent_static.insert(
            LayerIndex::new(14),
            vec![WireSlotEntryJson {
                slot_lo: 3584,
                slot_hi: 3585,
                w_gate: vec![vec![0.0_f32; 8]],
                w_up: vec![vec![0.0_f32; 8]],
                w_down: vec![vec![0.0_f32; 1]; 8],
                ..Default::default()
            }],
        );
        WireCartridgeManifestJson {
            header: None, model_id: Some("Qwen/Qwen3.5-0.8B-Base".into()),
            checkpoint_compatibility: None, base_intermediate_size: 3584,
            widened_slots: 64, banks: BTreeMap::new(), permanent_static,
            mode_grammars: BTreeMap::new(), bisimulation_receipt: Some(rcpt),
            ..Default::default()
        }
    };
    assert!(WireCartridgeManifestJson::from_json_str(&wrap(clean.clone()).to_json_compact().unwrap()).is_ok());

    let mut bad_bridge = clean.clone();
    bad_bridge.epistemic_bridges[0].max_post_bf16_wv_leakage = 0.45;
    let mut bad_dn = clean.clone();
    bad_dn.deltanet_controls[1].detail = DeltaNetControlAuditKind::WriteShield {
        max_shield_head_db: 0.05, max_alpha_crosstalk: 0.01, max_unshielded_beta_crosstalk: 0.01,
    };
    let mut bad_reflex = clean.clone();
    bad_reflex.reflex_clamps[0].mean_downstream_reflex_suppression = -0.01;
    let mut bad_decode = clean;
    bad_decode.mode_decode = ModeDecodeAudit::new(8, 7).unwrap();

    for forged in [bad_bridge, bad_dn, bad_reflex, bad_decode] {
        assert!(!forged.bisimulation_holds());
        assert!(!forged.compute_acceptance().all_passed());
        let mut raw_val = serde_json::to_value(wrap(forged)).unwrap();
        // Even if an unverified receipt serializes with `bisimulation_holds: false`, manifest
        // schema verification rejects unverified receipts, and forging `bisimulation_holds: true`
        // fails directly inside `Deserialize`.
        let unverified_manifest: WireCartridgeManifestJson =
            serde_json::from_str(&raw_val.to_string()).unwrap();
        assert!(unverified_manifest.verify_schema_integrity().is_err());
        assert!(WireCartridgeManifestJson::from_json_str(&raw_val.to_string()).is_err());
        raw_val["bisimulation_receipt"]["bisimulation_holds"] = serde_json::json!(true);
        assert!(WireCartridgeManifestJson::from_json_str(&raw_val.to_string()).is_err());
    }
}

#[test]
fn safetensors_io_rejects_corrupt_weights_and_distinguishes_missing_optional_tensors() {
    let root = std::env::temp_dir().join(format!("portia_p2_seal_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);

    let d_trav = root.join("traversal");
    fs::create_dir_all(&d_trav).unwrap();
    fs::write(d_trav.join("model.safetensors.index.json"), r#"{"weight_map":{"w":"../evil.safetensors"}}"#).unwrap();
    assert!(load_safetensor_f64(&d_trav, "w").is_err());

    let d_oob = root.join("oob");
    fs::create_dir_all(&d_oob).unwrap();
    write_raw_safetensors(&d_oob.join("model.safetensors"), r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,64]}}"#, &[0u8; 8]);
    assert!(load_safetensor_f64(&d_oob, "w").is_err());

    let pfx = "model.language_model.layers.0";
    let base_dn = [
        (&format!("{pfx}.input_layernorm.weight") as &str, &[4usize][..], &[0.0_f32; 4][..]),
        (&format!("{pfx}.linear_attn.in_proj_a.weight"), &[2, 4], &[0.1_f32; 8]),
        (&format!("{pfx}.linear_attn.in_proj_b.weight"), &[2, 4], &[0.2_f32; 8]),
        ("lm_head.weight", &[6, 4], &[0.25_f32; 24]),
    ];

    // 1. Missing optional `A_log` / `final_norm` -> `Ok(None)` & `Ok(layer)` with `a_log: None`:
    let d_miss = root.join("opt_missing");
    write_f32_checkpoint(&d_miss, &base_dn);
    assert!(load_optional_safetensor_f64(&d_miss, &format!("{pfx}.linear_attn.A_log")).unwrap().is_none());
    let dn_ok = load_qwen35_deltanet_layer(&d_miss, 0).expect("missing optional A_log must succeed");
    assert!(
        matches!(
            dn_ok.retention(),
            portia_compiler::RetentionSchedule::Uniform
        ) && dn_ok.w_z_head_means().is_none()
    );
    assert!(load_w_u_top_singular_subspace(&d_miss, 2).is_ok());

    // 2. Present `A_log` containing `NaN` fails closed with `NonFiniteValue`:
    let d_nan = root.join("opt_nan_alog");
    let mut nan_t = base_dn.to_vec();
    let alog_key = format!("{pfx}.linear_attn.A_log");
    nan_t.push((&alog_key, &[2], &[0.5_f32, f32::NAN]));
    write_f32_checkpoint(&d_nan, &nan_t);
    assert!(matches!(load_qwen35_deltanet_layer(&d_nan, 0), Err(V2CompilerError::NonFiniteValue { .. })));

    // 3. Present `A_log` or `final_norm` with wrong shape fails closed with `InvalidConfig`:
    let d_shape = root.join("opt_bad_shape");
    let mut bad_t = base_dn.to_vec();
    bad_t.push((&alog_key, &[3], &[0.1_f32, 0.2, 0.3]));
    bad_t.push(("model.language_model.norm.weight", &[3], &[0.0_f32; 3]));
    write_f32_checkpoint(&d_shape, &bad_t);
    assert!(matches!(load_qwen35_deltanet_layer(&d_shape, 0), Err(V2CompilerError::InvalidConfig { .. })));
    assert!(matches!(load_w_u_top_singular_subspace(&d_shape, 2), Err(V2CompilerError::InvalidConfig { .. })));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn faer_scaled_l2_norm_avoids_naive_square_overflow_and_underflow() {
    assert_eq!(l2_norm(&[]), 0.0);
    let (huge, tiny) = (l2_norm(&[1e200, 1e200]), l2_norm(&[1e-200, 1e-200]));
    assert!(huge.is_finite() && ((huge / 1e200) - std::f64::consts::SQRT_2).abs() < 1e-12);
    assert!(tiny > 0.0 && ((tiny / 1e-200) - std::f64::consts::SQRT_2).abs() < 1e-12);
}
