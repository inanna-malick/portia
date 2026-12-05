use crate::native_fixture::realize_fixture;
use super::*;
use crate::cartridge_compile::category_v2::{CategoryV2CompileInputSpec, PlanInput};
use crate::ir::lowered_plan::{
    CircuitDomainSpec, CircuitPlacementKind, LoweredCircuitPlan, StaticPlacementMode,
    CIRCUIT_PLAN_V2_SCHEMA_VERSION,
};

#[test]
fn unnormalized_residual_norm_and_midpoint_deflated_onesided_margin_rescue_template_shift() {
    let d = 16;
    let tmp = tempfile::tempdir().expect("tempdir");

    // Construct W4A fit pairs sharing a large common-mode wrapper offset (+60 along e_0),
    // while the true causal twin contrast is +20 vs -20 along e_1, and background sits along e_2 = +30.
    // Unseen W4B guard rows omit the +60 e_0 wrapper offset (`e_0 = 0, e_1 = +20`).
    let mut pos_rows = Vec::new();
    let mut lk_rows = Vec::new();
    for k in 0..6 {
        let mut p = vec![0.0_f64; d];
        p[0] = 60.0; // W4A shared template offset
        p[1] = 20.0; // Causal positive signal
        p[3 + (k % 4)] = 2.0;
        let mut l = vec![0.0_f64; d];
        l[0] = 60.0; // W4A shared template offset (identical in lookalike!)
        l[1] = -20.0; // Causal lookalike signal
        l[3 + (k % 4)] = 2.0;
        pos_rows.push(p);
        lk_rows.push(l);
    }
    // Additional non-Discourse negatives at e_0 = -30, e_2 = +30 (tempts legacy solver to use +e_0!):
    let mut bg_rows = Vec::new();
    for k in 0..6 {
        let mut b = vec![0.0_f64; d];
        b[0] = -30.0;
        b[2] = 30.0 + (k as f64);
        bg_rows.push(b);
    }
    // W4B template-shifted positive guard row: e_0 = -15.0 (different renderer wrapper!), e_1 = +20.0:
    let mut w4b_guard = vec![0.0_f64; d];
    w4b_guard[0] = -15.0;
    w4b_guard[1] = 20.0;

    let mut readout = vec![0.0_f64; d];
    readout[10] = 1.0;
    let norm_weight = vec![1.0_f64; d];

    let base_plan = LoweredCircuitPlan {
        fitting: None,
        bank_routing: None,
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 1 },
        },
        topology: None,
        domain_spec: CircuitDomainSpec::CategoryDiscourse {
            stratum_filter: None,
            require_exact_bf16_zero: true,
        },
        circuit: None,
        capture_stages: Vec::new(),
        sidecar_bindings: Vec::new(),
    };

    let mk_spec = |unnorm: Option<f64>, g_min: Option<f64>, deflate: bool| {
        let mut neg_all = lk_rows.clone();
        neg_all.extend(bg_rows.clone());
        CategoryV2CompileInputSpec {
            plan: PlanInput::Nested {
                lowered_circuit_plan_v2: base_plan.clone(),
            },
            options: CategoryCompileOptions {
                model_family: Some("Qwen/Qwen3-0.6B".to_string()),
                base_intermediate_size: Some(3072),
                widened_slots: Some(1),
                allow_synthetic_fixture_targets: true,
                norm_weight: norm_weight.clone(),
                guard_activations: vec![w4b_guard.clone()],
                slot_obligations: vec![CategorySlotObligationSpec {
                    obligation_id: "test_ob".to_string(),
                    layer_idx: 25,
                    positive_activations: pos_rows.clone(),
                    negative_activations: neg_all,
                    paired_lookalike_activations: if deflate {
                        lk_rows.clone()
                    } else {
                        Vec::new()
                    },
                    target_readout_vector: readout.clone(),
                    write_scale: 0.25,
                    unnormalized_residual_norm: unnorm,
                    min_positive_gate_margin: g_min,
                    pair_midpoint_gate_deflation: Some(deflate),
                    require_exact_bf16_zero: Some(true),
                    ..Default::default()
                }],
                ..Default::default()
            },
        }
    };

    // [control]: Legacy pinched band without midpoint deflation latches onto +e_0 and fails W4B guard!
    let ctrl_in = tmp.path().join("ctrl_in.json");
    std::fs::write(
        &ctrl_in,
        serde_json::to_vec_pretty(&mk_spec(None, None, false)).unwrap(),
    )
    .unwrap();
    assert!(
        realize_fixture(&ctrl_in, true, &tmp.path().join("ctrl_out.json")).is_err(),
        "legacy pinched gate without midpoint deflation should fail W4B shifted guard"
    );

    // [witness A vs B]: With one-sided margin >= 35.0 + midpoint deflation, W4B guard passes
    // AND unnormalized_residual_norm = Some(420.0) scales firing L2 cleanly over default (~63.3)!
    let wit_default_norm_in = tmp.path().join("wit_def_in.json");
    std::fs::write(
        &wit_default_norm_in,
        serde_json::to_vec_pretty(&mk_spec(None, Some(35.0), true)).unwrap(),
    )
    .unwrap();
    let out_def = realize_fixture(
        &wit_default_norm_in,
        true,
        &tmp.path().join("wit_def_out.json"),
    )
    .expect("midpoint-deflated one-sided compile succeeds on W4B guard");
    assert!(out_def.bisimulation_holds && out_def.exact_bf16_zero_verified);

    let wit_420_in = tmp.path().join("wit_420_in.json");
    std::fs::write(
        &wit_420_in,
        serde_json::to_vec_pretty(&mk_spec(Some(420.0), Some(35.0), true)).unwrap(),
    )
    .unwrap();
    let out_420 =
        realize_fixture(&wit_420_in, true, &tmp.path().join("wit_420_out.json"))
            .expect("unnormalized_residual_norm=420 compile succeeds");
    assert!(out_420.bisimulation_holds && out_420.exact_bf16_zero_verified);

    let entry_def = &out_def.manifest.permanent_static[&portia_core::LayerIndex::new(25)][0];
    let entry_420 = &out_420.manifest.permanent_static[&portia_core::LayerIndex::new(25)][0];
    let ev_def = entry_def.eval_gates_acts_and_delta_h(&w4b_guard).unwrap();
    let ev_420 = entry_420.eval_gates_acts_and_delta_h(&w4b_guard).unwrap();
    assert!(
        ev_420.pre_silu_gates[0] >= 30.0,
        "expected W4B guard gate >= 30.0, got {}",
        ev_420.pre_silu_gates[0]
    );
    let ratio = ev_420.post_swiglu_acts[0].abs() / ev_def.post_swiglu_acts[0].abs().max(1e-9);
    assert!(
        (ratio - (420.0 / 63.3)).abs() < 1.2,
        "expected ~6.6x residual bus gain scaling, got ratio={ratio:.2} (act_def={}, act_420={})",
        ev_def.post_swiglu_acts[0],
        ev_420.post_swiglu_acts[0]
    );
}

#[test]
fn astra_b9_b10_b15_b16_c7_compiler_controls_and_attestation_invariants_hold() {
    use crate::ir::lowered_plan::bind_and_verify_activation_sidecar;
    use crate::numerics::activation_sidecar::write_f64_row_matrices_sidecar;
    use crate::wire::{WireCartridgeManifestJson, WireVocabChannelPatchJson};
    use portia_core::RmsNormWeightConvention;
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. `[B10 witness 1 — bf16 firing audit vs f64]`:
    // `x = (1, 1 + 2^-10)`, `gate = (1, 0)`, `up = (-1, 1)`, `down = (1, 0)`:
    // real-valued f64 firing is positive while deployed `bf16` input rounding yields `0.0`.
    let x_mat =
        StateMatrix::from_rows("x", &[vec![1.0, 1.0 + 2.0_f64.powi(-10)]]).expect("x_mat");
    let slot_2d = CompiledSlotBf16 {
        slot_offset: 0,
        w_gate: vec![bf16::from_f32(1.0), bf16::from_f32(0.0)],
        w_up: vec![bf16::from_f32(-1.0), bf16::from_f32(1.0)],
        w_down: vec![bf16::from_f32(1.0), bf16::from_f32(0.0)],
    };
    assert!(
        slot_2d.eval_gate_and_act(x_mat.row(0)).1 > 0.0,
        "f64 proxy sees positive firing"
    );
    assert_eq!(
        mean_deployed_bf16_firing_l2(&x_mat, &slot_2d).unwrap(),
        0.0,
        "deployed bf16 firing audit MUST report 0.0 after bf16 input rounding"
    );

    let d = 16usize;
    let base_plan = LoweredCircuitPlan {
        fitting: None,
        bank_routing: None,
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 1 },
        },
        topology: None,
        domain_spec: CircuitDomainSpec::CategoryDiscourse {
            stratum_filter: None,
            require_exact_bf16_zero: true,
        },
        circuit: None,
        capture_stages: Vec::new(),
        sidecar_bindings: Vec::new(),
    };

    let mut pos_rows = Vec::new();
    let mut lk_rows = Vec::new();
    for k in 0..4 {
        let mut p = vec![0.0_f64; d];
        p[0] = 40.0; // Midpoint direction along `e_0`
        p[1] = 20.0;
        p[3 + k] = 1.0;
        let mut l = vec![0.0_f64; d];
        l[0] = 40.0;
        l[1] = -20.0;
        l[3 + k] = 1.0;
        pos_rows.push(p);
        lk_rows.push(l);
    }
    let mut readout = vec![0.0_f64; d];
    readout[8] = 1.0;
    let norm_w = vec![1.0_f64; d];

    // 2. `[B9 — widened sham_c1 honors per-obligation midpoint protection basis]`:
    let sham_out = tmp.path().join("b9_sham.json");
    let b9_spec = CategoryV2CompileInputSpec {
        plan: PlanInput::Nested {
            lowered_circuit_plan_v2: base_plan.clone(),
        },
        options: CategoryCompileOptions {
            model_family: Some("Qwen/Qwen3-0.6B-Base".into()),
            base_intermediate_size: Some(64),
            widened_slots: Some(1),
            allow_synthetic_fixture_targets: true,
            norm_weight: norm_w.clone(),
            emit_sham_c1_out: Some(sham_out.clone()),
            slot_obligations: vec![CategorySlotObligationSpec {
                obligation_id: "b9_ob".into(),
                layer_idx: 2,
                positive_activations: pos_rows.clone(),
                negative_activations: lk_rows.clone(),
                paired_lookalike_activations: lk_rows.clone(),
                target_readout_vector: readout.clone(),
                min_positive_gate_margin: Some(25.0),
                pair_midpoint_gate_deflation: Some(true),
                require_exact_bf16_zero: Some(true),
                ..Default::default()
            }],
            ..Default::default()
        },
    };
    let b9_in = tmp.path().join("b9_in.json");
    std::fs::write(&b9_in, serde_json::to_vec_pretty(&b9_spec).unwrap()).unwrap();
    let _ = realize_fixture(&b9_in, true, &tmp.path().join("b9_out.json"))
        .expect("B9 midpoint-deflated sham compile");
    let sham_m =
        WireCartridgeManifestJson::from_json_str(&std::fs::read_to_string(&sham_out).unwrap())
            .unwrap();
    let sham_entry = &sham_m.permanent_static[&portia_core::LayerIndex::new(2)][0];
    let mid_dir = {
        let mut m = vec![0.0_f64; d];
        m[0] = 40.0;
        for k in 0..4 {
            m[3 + k] = 0.25;
        }
        normalize_unit_vec(&m).unwrap()
    };
    let sham_g: Vec<f64> = sham_entry.w_gate[0].iter().map(|&v| f64::from(v)).collect();
    assert!(
        dot_f64(&sham_g, &mid_dir).abs() <= 1e-4,
        "widened sham_c1 must project out per-obligation midpoint protection basis"
    );

    // 3. `[B10 witness 2 — label_permuted preserves vocab_patches when base_vocab_rows is absent]`:
    let lp_out = tmp.path().join("b10_lp.json");
    let mut groups = Vec::new();
    for idx in 0..4 {
        let mut t = vec![0.0_f64; d];
        t[1 + idx] = 30.0;
        let mut l = vec![0.0_f64; d];
        l[5 + idx] = 30.0;
        groups.push(TwinFamilyFitGroup {
            family_id: format!("fam_{idx}"),
            stratum_key: "s0".into(),
            target_arm_states: StateMatrix::from_rows("t", &[t]).unwrap(),
            lookalike_arm_states: StateMatrix::from_rows("l", &[l]).unwrap(),
        });
    }
    let vp = WireVocabChannelPatchJson {
        label: "vp_tok100".into(),
        token_id: 100,
        token_str: "tok100".into(),
        donor_token_id: 101,
        embed_row: vec![0.125_f32; d],
        unembed_row: None,
    };
    let pos_lp: Vec<Vec<f64>> = groups
        .iter()
        .map(|g| g.target_arm_states.row(0).to_vec())
        .collect();
    let neg_lp: Vec<Vec<f64>> = groups
        .iter()
        .map(|g| g.lookalike_arm_states.row(0).to_vec())
        .collect();
    let b10_spec = CategoryV2CompileInputSpec {
        plan: PlanInput::Nested {
            lowered_circuit_plan_v2: base_plan.clone(),
        },
        options: CategoryCompileOptions {
            model_family: Some("Qwen/Qwen3-0.6B-Base".into()),
            base_intermediate_size: Some(64),
            widened_slots: Some(1),
            allow_synthetic_fixture_targets: true,
            norm_weight: norm_w.clone(),
            twin_family_groups: groups,
            vocab_patches: vec![vp.clone()],
            emit_label_permuted_out: Some(lp_out.clone()),
            slot_obligations: vec![CategorySlotObligationSpec {
                obligation_id: "b10_ob".into(),
                layer_idx: 2,
                positive_activations: pos_lp,
                negative_activations: neg_lp,
                target_readout_vector: readout.clone(),
                require_exact_bf16_zero: Some(true),
                ..Default::default()
            }],
            ..Default::default()
        },
    };
    let b10_in = tmp.path().join("b10_in.json");
    std::fs::write(&b10_in, serde_json::to_vec_pretty(&b10_spec).unwrap()).unwrap();
    let b10_res = realize_fixture(&b10_in, true, &tmp.path().join("b10_out.json"))
        .expect("B10 label-permuted compile");
    assert_eq!(b10_res.label_permuted_out_json.as_deref(), Some(lp_out.as_path()));
    let lp_doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&lp_out).unwrap()).unwrap();
    assert_eq!(
        lp_doc["label_permuted_intervention_metadata"]["vocab_patches_preserved_verbatim"]
            .as_bool(),
        Some(true)
    );
    let lp_m = WireCartridgeManifestJson::from_json_str(
        &std::fs::read_to_string(&lp_out).unwrap(),
    )
    .unwrap();
    assert_eq!(lp_m.vocab_patches, vec![vp]);

    // 4. `[B15 — dev_guard negative rows audited in bf16 & recorded in receipt]`:
    let mut b15_ok_spec = b9_spec.clone();
    b15_ok_spec.options.emit_sham_c1_out = None;
    b15_ok_spec.options.guard_negative_activations = vec![lk_rows[0].clone()];
    let b15_ok_in = tmp.path().join("b15_ok_in.json");
    let b15_ok_out = tmp.path().join("b15_ok_out.json");
    std::fs::write(&b15_ok_in, serde_json::to_vec_pretty(&b15_ok_spec).unwrap()).unwrap();
    let b15_bundle = realize_fixture(&b15_ok_in, true, &b15_ok_out)
        .expect("silenced dev_guard negative must pass");
    assert_eq!(b15_bundle.dev_neg_exact_zero_fraction, Some(1.0));
    assert!(b15_bundle.dev_neg_max_gate_bf16.is_some_and(|g| g <= -97.5));
    let b15_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&b15_ok_out).unwrap()).unwrap();
    assert_eq!(b15_json["dev_neg_exact_zero_fraction"].as_f64(), Some(1.0));

    let mut b15_bad_spec = b15_ok_spec;
    b15_bad_spec.options.guard_negative_activations = vec![pos_rows[0].clone()]; // Known firing positive!
    let b15_bad_in = tmp.path().join("b15_bad_in.json");
    std::fs::write(&b15_bad_in, serde_json::to_vec_pretty(&b15_bad_spec).unwrap()).unwrap();
    assert!(
        realize_fixture(&b15_bad_in, true, &tmp.path().join("b15_bad_out.json"))
            .is_err(),
        "B15 witness: firing dev_guard negative MUST fail closed"
    );

    // 5. `[B16 — sidecar + inline obligation fit vectors change attested capture_sha256]`:
    let sc_path = tmp.path().join("b16.safetensors");
    let e1 = vec![{
        let mut r = vec![0.0_f64; d];
        r[1] = 30.0;
        r
    }];
    let neg_sc = vec![{
        let mut r = vec![0.0_f64; d];
        r[12] = 30.0;
        r
    }];
    write_f64_row_matrices_sidecar(
        &sc_path,
        &BTreeMap::from([
            ("positive_activations".into(), e1.as_slice()),
            ("negative_activations".into(), neg_sc.as_slice()),
            ("geometry.norm_weight".into(), std::slice::from_ref(&norm_w)),
        ]),
    )
    .unwrap();
    let (sc_rcpt, _) = bind_and_verify_activation_sidecar(&sc_path, None, None).unwrap();
    let mk_b16 = |ob_pos: Vec<Vec<f64>>| CategoryV2CompileInputSpec {
        plan: PlanInput::Nested {
            lowered_circuit_plan_v2: base_plan.clone(),
        },
        options: CategoryCompileOptions {
            model_family: Some("Qwen/Qwen3-0.6B-Base".into()),
            base_intermediate_size: Some(64),
            widened_slots: Some(1),
            allow_synthetic_fixture_targets: true,
            activations_safetensors: Some(PathBuf::from("b16.safetensors")),
            activations_safetensors_sha256: Some(sc_rcpt.raw_safetensors_sha256.clone()),
            activations_logical_sha256: Some(sc_rcpt.logical_capture_sha256.clone()),
            slot_obligations: vec![CategorySlotObligationSpec {
                obligation_id: "b16_ob".into(),
                layer_idx: 2,
                positive_activations: ob_pos,
                target_readout_vector: readout.clone(),
                require_exact_bf16_zero: Some(true),
                ..Default::default()
            }],
            ..Default::default()
        },
    };
    let b16_pure_in = tmp.path().join("b16_pure.json");
    std::fs::write(
        &b16_pure_in,
        serde_json::to_vec_pretty(&mk_b16(Vec::new())).unwrap(),
    )
    .unwrap();
    let out_pure =
        realize_fixture(&b16_pure_in, true, &tmp.path().join("b16_pure_out.json"))
            .unwrap();

    let e2 = vec![{
        let mut r = vec![0.0_f64; d];
        r[2] = 20.0;
        r
    }];
    let b16_e2_in = tmp.path().join("b16_e2.json");
    std::fs::write(
        &b16_e2_in,
        serde_json::to_vec_pretty(&mk_b16(e2)).unwrap(),
    )
    .unwrap();
    let out_e2 =
        realize_fixture(&b16_e2_in, true, &tmp.path().join("b16_e2_out.json"))
            .unwrap();

    let e3 = vec![{
        let mut r = vec![0.0_f64; d];
        r[3] = 20.0;
        r
    }];
    let b16_e3_in = tmp.path().join("b16_e3.json");
    std::fs::write(
        &b16_e3_in,
        serde_json::to_vec_pretty(&mk_b16(e3)).unwrap(),
    )
    .unwrap();
    let out_e3 =
        realize_fixture(&b16_e3_in, true, &tmp.path().join("b16_e3_out.json"))
            .unwrap();

    let sha_pure = out_pure
        .manifest
        .header
        .as_ref()
        .and_then(|h| h.capture_sha256.as_deref())
        .unwrap();
    let sha_e2 = out_e2
        .manifest
        .header
        .as_ref()
        .and_then(|h| h.capture_sha256.as_deref())
        .unwrap();
    let sha_e3 = out_e3
        .manifest
        .header
        .as_ref()
        .and_then(|h| h.capture_sha256.as_deref())
        .unwrap();
    assert_eq!(sha_pure, sc_rcpt.logical_capture_sha256);
    assert_ne!(sha_e2, sha_pure);
    assert_ne!(sha_e3, sha_e2);
    assert_ne!(sha_e3, sha_pure);

    // 6. `[C7 — topology-free canonical Qwen3 rejects explicit OnePlusOffset]`:
    let mut c7_bad = b9_spec;
    c7_bad.options.emit_sham_c1_out = None;
    c7_bad.options.rmsnorm_convention = Some(RmsNormWeightConvention::OnePlusOffset);
    let c7_bad_in = tmp.path().join("c7_bad_in.json");
    std::fs::write(&c7_bad_in, serde_json::to_vec_pretty(&c7_bad).unwrap()).unwrap();
    assert!(
        realize_fixture(&c7_bad_in, true, &tmp.path().join("c7_bad_out.json"))
            .is_err(),
        "C7 witness: canonical dense Qwen3 with topology=None MUST reject OnePlusOffset"
    );

    let mut c7_q35_bad = c7_bad;
    c7_q35_bad.options.model_family = Some("Qwen/Qwen3.5-0.8B-Base".into());
    c7_q35_bad.options.rmsnorm_convention = Some(RmsNormWeightConvention::DirectWeight);
    let c7_q35_bad_in = tmp.path().join("c7_q35_bad_in.json");
    std::fs::write(
        &c7_q35_bad_in,
        serde_json::to_vec_pretty(&c7_q35_bad).unwrap(),
    )
    .unwrap();
    assert!(
        realize_fixture(
            &c7_q35_bad_in,
            true,
            &tmp.path().join("c7_q35_bad_out.json")
        )
        .is_err(),
        "canonical Qwen3.5 with topology=None MUST reject DirectWeight"
    );
}

#[test]
fn stock_pass_stem_protection_and_norm_gram_whitening_eliminate_elblocked_outlier_hijack() {
    use portia_core::{LayerIndex, RmsNormWeightConvention};

    // Channel 0 is an 80x `model.norm.weight` outlier (`"ElBlocked"` channel), channels 1..4 are 1.0:
    let norm_scale = vec![80.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let unscaled = vec![0.25, 0.50, 0.50, 0.50, 0.50, 0.0, 0.0, 0.0];

    // [control]: naive `s_j * u_j` followed by final RMSNorm `s_j` amplifies channel 0 by `6400x`!
    let ctrl_raw: Vec<f64> = unscaled.iter().zip(&norm_scale).map(|(u, s)| u * s).collect();
    let ctrl_dir = normalize_unit_vec(&ctrl_raw).unwrap();
    let ctrl_post_norm: Vec<f64> = ctrl_dir.iter().zip(&norm_scale).map(|(h, s)| h * s).collect();
    let ctrl_outlier_energy_frac =
        ctrl_post_norm[0].powi(2) / ctrl_post_norm.iter().map(|v| v * v).sum::<f64>();
    assert!(
        ctrl_outlier_energy_frac > 0.99,
        "control naive readout must show >99% outlier hijacking, got {ctrl_outlier_energy_frac}"
    );

    // [witness]: Gram-whitened readout `s_j / (s_j^2 + lam_eff) * u_j` keeps post-RMSNorm faithful to `unscaled`!
    let wit_raw = whiten_readout_against_norm_weight(&unscaled, &norm_scale, 0.10).unwrap();
    let wit_dir = normalize_unit_vec(&wit_raw).unwrap();
    let wit_post_norm: Vec<f64> = wit_dir.iter().zip(&norm_scale).map(|(h, s)| h * s).collect();
    let wit_post_unit = normalize_unit_vec(&wit_post_norm).unwrap();
    let true_u_unit = normalize_unit_vec(&unscaled).unwrap();
    let cos_to_true = dot_f64(&wit_post_unit, &true_u_unit);
    assert!(
        cos_to_true > 0.995,
        "Gram-whitened readout post-RMSNorm cosine to unscaled target must exceed 0.995, got {cos_to_true}"
    );

    // Verify end-to-end `realize_fixture` with `stock_pass_off_activations`,
    // `universal_positive_w_up_carrier`, and `norm_gram_whiten_lambda`:
    let tmp = tempfile::tempdir().unwrap();
    let stock_pass_rows = vec![
        vec![-15.0, 25.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![-12.0, 25.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0],
    ];
    let spec = CategoryV2CompileInputSpec {
        plan: PlanInput::Inline(LoweredCircuitPlan {
            fitting: None,
            bank_routing: None,
            schema_version: "portia-circuit-plan-v2".into(),
            placement: CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 1 },
            },
            domain_spec: CircuitDomainSpec::DomainIndependent,
            topology: None,
            circuit: None,
            capture_stages: Vec::new(),
            sidecar_bindings: Vec::new(),
        }),
        options: CategoryCompileOptions {
            model_family: Some("Qwen/Qwen3-1.7B-Base".into()),
            rmsnorm_convention: Some(RmsNormWeightConvention::DirectWeight),
            base_intermediate_size: Some(64),
            widened_slots: Some(1),
            positive_activations: vec![
                vec![15.0, 25.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                vec![15.0, 25.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            ],
            negative_activations: vec![vec![-20.0, 25.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            stock_pass_off_activations: stock_pass_rows.clone(),
            protect_stock_pass_stems: true,
            universal_positive_w_up_carrier: Some(true),
            norm_gram_whiten_lambda: Some(0.10),
            norm_weight: norm_scale,
            target_layer: Some(2),
            target_readout_vector: unscaled,
            slot_obligations: vec![CategorySlotObligationSpec {
                obligation_id: "wave_b_slot".into(),
                layer_idx: 2,
                require_exact_bf16_zero: Some(true),
                min_positive_gate_margin: Some(10.0),
                ..Default::default()
            }],
            ..Default::default()
        },
    };
    let in_path = tmp.path().join("wave_b_in.json");
    let out_path = tmp.path().join("wave_b_out.json");
    std::fs::write(&in_path, serde_json::to_vec_pretty(&spec).unwrap()).unwrap();
    let out = realize_fixture(&in_path, true, &out_path).unwrap();
    assert!(out.bisimulation_holds && out.exact_bf16_zero_verified);
    let entry = &out.manifest.permanent_static[&LayerIndex::new(2)][0];
    for s_row in &stock_pass_rows {
        let ev = entry.eval_gates_acts_and_delta_h(s_row).unwrap();
        assert!(ev.pre_silu_gates[0] <= -100.0);
        assert!(
            ev.post_swiglu_acts[0] <= 0.0 && ev.post_swiglu_acts[0].abs() < 1e-40,
            "f64 act must be non-positive (w_up*x > 0) and below bf16 2^-133 subnormal floor, got {}",
            ev.post_swiglu_acts[0]
        );
    }
    let deployed_slot = CompiledSlotBf16 {
        slot_offset: entry.slot_lo,
        w_gate: entry.w_gate[0].iter().map(|&v| bf16::from_f32(v)).collect(),
        w_up: entry.w_up[0].iter().map(|&v| bf16::from_f32(v)).collect(),
        w_down: entry.w_down.iter().map(|r| bf16::from_f32(r[0])).collect(),
    };
    let stock_mat = StateMatrix::from_rows("stock_pass", &stock_pass_rows).unwrap();
    let (stock_l2, stock_zf, stock_mg) = eval_deployed_bf16_swiglu_column(
        &stock_mat,
        &deployed_slot.w_gate,
        &deployed_slot.w_up,
        &deployed_slot.w_down,
    )
    .unwrap();
    assert_eq!(stock_l2, 0.0, "deployed bf16 write on Stock-PASS stems must be exact 0.0");
    assert_eq!(stock_zf, 1.0);
    assert!(stock_mg <= -100.0);
}


#[test]
fn dynamic_bank_activates_continuation_preserve_when_wu_top_down_is_loaded() {
    use crate::solvers::conic::scale::{build_continuation_preserve_gate, nullspace_slack_budget};
    use portia_core::{CartridgeBank, MountPolicy};

    let d = 64usize;
    // Top W_U subspace spans coords 0..8:
    let wu_rows: Vec<Vec<f64>> = (0..8)
        .map(|c| {
            let mut r = vec![0.0; d];
            r[c] = 1.0;
            r
        })
        .collect();
    let w_u_top = OrthonormalSubspace::from_row_space_svd(
        "wu_top_8",
        &StateMatrix::from_rows("wu_top_8", &wu_rows).unwrap(),
        1e-9,
        8,
    )
    .unwrap()
    .with_all_priority();

    // Positive vs negative separation sits ONLY on coord 0 (INSIDE W_U_top!),
    // which would fail (`InfeasibleDiode`) if `w_u_top` were placed on `w_gate`!
    let on_rows: Vec<Vec<f64>> = (0..6)
        .map(|i| {
            let mut r = vec![0.0; d];
            r[0] = 20.0 + (i as f64) * 0.2;
            r[16] = 10.0;
            r
        })
        .collect();
    // 16 off-cursor rows with strong centered continuation variance along coord 20:
    let off_rows: Vec<Vec<f64>> = (0..16)
        .map(|i| {
            let mut r = vec![0.0; d];
            r[0] = -18.0;
            r[16] = 10.0;
            let phase = (i as f64) - 7.5;
            r[20] = phase * 6.0;
            r[21] = if i % 2 == 0 { 8.0 } else { -8.0 };
            r
        })
        .collect();

    let fit_mat = StateMatrix::from_rows("on_dyn", &on_rows).unwrap();
    let off_mat = StateMatrix::from_rows("off_dyn", &off_rows).unwrap();
    let q_cont = build_continuation_preserve_gate(&fit_mat, &off_mat, (d / 8).clamp(1, 16))
        .unwrap()
        .expect("16-row off cloud must produce non-empty continuation preserve basis");
    assert!(q_cont.rank() >= 1);

    // Target readout mixes lexical coord 1 (in W_U_top) and internal posture coord 32:
    let mut raw_dir = vec![0.0; d];
    raw_dir[1] = 0.8;
    raw_dir[32] = 0.6;
    let unit_dir = normalize_unit_vec(&raw_dir).unwrap();

    let opts = CategorySlotSolverOptions {
        mount_policy: MountPolicy::DynamicBank(CartridgeBank::ThinkingStance),
        w_u_top_down: Some(w_u_top.clone()),
        ..Default::default()
    };
    let (slot, audit) = compile_one_category_slot_with_options(
        "dyn_stance_test",
        0,
        None,
        &fit_mat,
        Some(&off_mat),
        None,
        Some(&off_mat),
        &unit_dir,
        0.10,
        false,
        None,
        &opts,
    )
    .expect("DynamicBank slot must separate on coord 0 while activating dyn_preserve");

    assert_eq!(
        audit.continuation_preserve_gate_rank,
        q_cont.rank(),
        "dyn_preserve must activate on DynamicBank even when W_U_top is loaded"
    );
    let wg_f64: Vec<f64> = slot.w_gate.iter().map(|v| v.to_f64()).collect();
    let slack = nullspace_slack_budget(d, 0.25);
    let cont_leak = q_cont.leakage_norm(&wg_f64);
    assert!(
        cont_leak <= slack + 2e-2,
        "w_gate continuation leak {cont_leak:.4} exceeded BoundedSocSlack budget {slack:.4}"
    );
    let wd_f64: Vec<f64> = slot.w_down.iter().map(|v| v.to_f64()).collect();
    assert!(
        w_u_top.leakage_norm(&wd_f64) <= 1e-6,
        "w_down must remain strictly in ker(W_U_top)"
    );
}
