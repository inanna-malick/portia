use super::write_test_capture_json;
use crate::compile::{
    CaptureStatus, CompileCartridgeInputSpec, MountTarget, PipeSlotObligationSpec, SlotRange,
    TensorPipeCaptureResponse, DEFAULT_QWEN35_08B_BASE_INTERMEDIATE_SIZE,
};
use crate::*;
use portia_compiler::wire::{ResidualSource, WireCartridgeManifestJson, TOTAL_RESERVED_SLOTS};
use portia_core::{CartridgeBank, LayerIndex, Mode, MountPolicy};
use portia_sql::{DbTarget, SessionMutability, SqlxMultiDbBackend};

#[test]
fn compile_cartridge_preserves_original_plan_capture_sha256() {
    use crate::compile::{
        compile_cartridge_with_plan_validator, compute_canonical_capture_sha256,
        CompileSessionMutability,
    };
    use portia_sql::recipes::{elaborate_sql_scale_circuit_plan, validate_sql_plan};

    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("capture.json");
    write_test_capture_json(&input);
    let mut capture: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
    let plan = elaborate_sql_scale_circuit_plan(None, 16, None, 6, None).unwrap();
    let mut wire = serde_json::to_value(plan).unwrap();
    wire["aux_layer"] = serde_json::Value::Null;
    wire["width_scale"] = serde_json::json!(1);
    capture["lowered_circuit_plan"] = wire;
    let bytes = serde_json::to_vec(&capture).unwrap();
    let expected =
        compute_canonical_capture_sha256(&mut serde_json::from_slice(&bytes).unwrap()).unwrap();
    std::fs::write(&input, bytes).unwrap();

    let policy = TargetReadoutPolicy::AllowSyntheticFixtures;
    let (cli, _) = compile_cartridge_for_target(
        &input,
        None,
        SessionMutability::ReadWrite,
        policy,
        &dir.path().join("cli.json"),
    )
    .unwrap();
    let (compiler, _) = compile_cartridge_with_plan_validator(
        &input,
        CompileSessionMutability::ReadWrite,
        policy,
        &dir.path().join("compiler.json"),
        validate_sql_plan,
    )
    .unwrap();
    for manifest in [cli, compiler] {
        assert_eq!(
            manifest.header.unwrap().capture_sha256.as_deref(),
            Some(expected.as_str())
        );
    }
}

#[test]
fn compile_cartridge_command_synthesizes_verified_tensor_pipe_bundle_in_pure_rust() {
    let in_file = tempfile::NamedTempFile::new().unwrap();
    write_test_capture_json(in_file.path());
    let out_file = tempfile::NamedTempFile::new().unwrap();
    // Production geometry gate (`TargetReadoutPolicy::ProductionCheckpointOnly`) must reject synthetic captures:
    let prod_gate_err = compile_cartridge_for_target(
        in_file.path(),
        None,
        SessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        out_file.path(),
    )
    .expect_err(
        "synthetic capture must be rejected when allow_synthetic_fixture_targets is false",
    );
    assert!(prod_gate_err.to_string().contains(
        "Production compile requires `compiler_weight_geometry` or explicit `mode_target_vectors`"
    ));

    let (cartridge, prov) = compile_cartridge_for_target(
        in_file.path(),
        None,
        SessionMutability::ReadWrite,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        out_file.path(),
    )
    .unwrap();

    cartridge.verify_schema_integrity().unwrap();
    assert!(prov.bisim.bisimulation_holds());
    assert!(
        prov.bisim.min_positive_gate_pre_silu > 2.0,
        "expected min_positive_gate_pre_silu > 2.0, got {}",
        prov.bisim.min_positive_gate_pre_silu
    );
    assert!(
        prov.bisim.max_negative_gate_pre_silu < -5.0,
        "expected max_negative_gate_pre_silu < -5.0, got {}",
        prov.bisim.max_negative_gate_pre_silu
    );
    assert!(
        prov.bisim.min_positive_chordal_cosine > 0.5,
        "expected min_positive_chordal_cosine > 0.5, got {}",
        prov.bisim.min_positive_chordal_cosine
    );
    assert!(
        prov.bisim.max_negative_swiglu_leak_l2 < 0.05,
        "expected max_negative_swiglu_leak_l2 < 0.05, got {}",
        prov.bisim.max_negative_swiglu_leak_l2
    );
    assert_eq!(
        prov.bisim.residual_source,
        ResidualSource::ObservedResiduals
    );
    assert_eq!(prov.active_modes.len(), 6);
    assert_eq!(prov.capture_source, CaptureSource::InputJson);
    assert_eq!(prov.obligation_source, ObligationSource::Explicit);
    assert_eq!(prov.hidden_dim, 16);
    let header = cartridge.header.as_ref().unwrap();
    assert_eq!(header.model_family, "Qwen/Qwen3.5-0.8B-Base");
    assert_eq!(
        cartridge.base_intermediate_size,
        DEFAULT_QWEN35_08B_BASE_INTERMEDIATE_SIZE
    );
    assert_eq!(cartridge.widened_slots, TOTAL_RESERVED_SLOTS);
    assert!(cartridge
        .banks
        .contains_key(&portia_core::WireBankKey(CartridgeBank::OrientTrunk)));
    assert!(
        !cartridge.banks.contains_key(&portia_core::WireBankKey(
            CartridgeBank::ModePayload(Mode::Read)
        )),
        "ModePayload obligations must not be synthesized when payload_target_vectors is None"
    );

    // Verify read-only specialization on a real SQLite DB drops `Mode::Write` while keeping `Mode::Probe` & `Mode::Read`:
    let tmp_db = tempfile::NamedTempFile::new().unwrap();
    {
        let db = SqlxMultiDbBackend::open_with_mode(
            DbTarget::SqliteFile(tmp_db.path().to_path_buf()),
            false,
        )
        .unwrap();
        db.execute_raw_setup(
            "CREATE TABLE incidents (id INTEGER PRIMARY KEY, pop_code TEXT NOT NULL, status TEXT NOT NULL);",
        )
        .unwrap();
    }
    let (ro_cartridge, ro_prov) = compile_cartridge_for_target(
        in_file.path(),
        Some(tmp_db.path()),
        SessionMutability::ReadOnly,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        out_file.path(),
    )
    .unwrap();
    assert!(ro_prov.read_only);
    assert!(ro_prov.active_modes.contains(&Mode::Probe));
    assert!(ro_prov.active_modes.contains(&Mode::Read));
    assert!(!ro_prov.active_modes.contains(&Mode::Write));
    assert!(ro_prov.bisim.bisimulation_holds());
    assert!(ro_prov.bisim.min_positive_gate_pre_silu > 2.0);
    assert!(ro_prov.bisim.max_negative_gate_pre_silu < -5.0);
    assert!(ro_prov.bisim.min_positive_chordal_cosine > 0.5);
    assert!(ro_prov.bisim.max_negative_swiglu_leak_l2 < 0.05);
    assert_eq!(
        ro_prov.bisim.residual_source,
        ResidualSource::ObservedResiduals
    );
    assert_ne!(ro_cartridge.banks, cartridge.banks);

    let disk_raw = std::fs::read_to_string(out_file.path()).unwrap();
    let decoded: WireCartridgeManifestJson = serde_json::from_str(&disk_raw).unwrap();
    decoded.verify_schema_integrity().unwrap();
    assert_eq!(decoded.widened_slots, ro_cartridge.widened_slots);
    assert_eq!(decoded.banks, ro_cartridge.banks);

    // Falsification test: zeroing `w_down` or negating `w_down` on a compiled cartridge must
    // be rejected by `verify_wire_cartridge_bisimulation`!
    let test_activations = std::collections::BTreeMap::from([(
        LayerIndex::new(22),
        vec![
            vec![2.0, 2.2, -0.8, 0.1, 0.0, 0.0, 0.0, 0.0],
            vec![2.0, 2.2, -0.8, -0.1, 0.0, 0.0, 0.0, 0.0],
            vec![2.0, -2.2, 1.9, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![2.0, -0.9, -0.9, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
    )]);
    let test_residuals = std::collections::BTreeMap::from([(
        LayerIndex::new(22),
        test_activations[&LayerIndex::new(22)]
            .iter()
            .map(|r| r.iter().map(|&v| v * 4.0).collect::<Vec<f64>>())
            .collect::<Vec<Vec<f64>>>(),
    )]);
    let test_capture = TensorPipeCaptureResponse::new(test_activations.clone())
        .with_residuals(test_residuals.clone());
    let test_obs = vec![PipeSlotObligationSpec {
        organ: None,
        readout_contrast: None,
        obligation_id: "falsify_w_down_test".to_string(),
        mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::OrientTrunk)),
        expected_mode: None,
        layer: portia_core::LayerIndex::new(22),
        slots: SlotRange::pair(0),
        positive_prompt_indices: vec![0, 1],
        negative_prompt_indices: vec![2],
        background_prompt_indices: vec![3],
        v_target: vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        theta_rad: 0.65,
        gate_target: 3.4,
        gate_neg_target: -8.0,
    }];
    let falsify_in_file = tempfile::NamedTempFile::new().unwrap();
    let falsify_out_file = tempfile::NamedTempFile::new().unwrap();
    let falsify_spec = CompileCartridgeInputSpec {
        status: CaptureStatus::Activations,
        activations: test_activations,
        residuals: Some(test_residuals),
        obligations: Some(test_obs.clone()),
        model_family: Some("Qwen/Qwen3.5-0.8B-Base".to_string()),
        base_intermediate_size: Some(DEFAULT_QWEN35_08B_BASE_INTERMEDIATE_SIZE),
        widened_slots: Some(TOTAL_RESERVED_SLOTS),
        allow_synthetic_fixture_targets: true,
        ..CompileCartridgeInputSpec::default()
    };
    std::fs::write(
        falsify_in_file.path(),
        serde_json::to_string_pretty(&falsify_spec).unwrap(),
    )
    .unwrap();
    let (valid_cart, _) = compile_cartridge_for_target(
        falsify_in_file.path(),
        None,
        SessionMutability::ReadWrite,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        falsify_out_file.path(),
    )
    .unwrap();
    let valid_summary =
        verify_wire_cartridge_bisimulation(&valid_cart, &test_capture, &test_obs).unwrap();
    assert!(valid_summary.bisimulation_holds());
    assert!(valid_summary.min_positive_chordal_cosine > 0.8);
    assert!(valid_summary.max_negative_swiglu_leak_l2 < 0.05);

    let orient_key = portia_core::WireBankKey(CartridgeBank::OrientTrunk);
    let mut zeroed_w_down_cart = valid_cart.clone();
    for down_pair in &mut zeroed_w_down_cart
        .banks
        .get_mut(&orient_key)
        .unwrap()
        .get_mut(&LayerIndex::new(22))
        .unwrap()[0]
        .w_down
    {
        down_pair[0] = 0.0;
        down_pair[1] = 0.0;
    }
    let zeroed_err =
        verify_wire_cartridge_bisimulation(&zeroed_w_down_cart, &test_capture, &test_obs)
            .unwrap_err();
    assert!(zeroed_err
        .to_string()
        .contains("WireCartridgeManifestJson forward bf16 SwiGLU bisimulation failed"));

    let mut negated_w_down_cart = valid_cart.clone();
    for down_pair in &mut negated_w_down_cart
        .banks
        .get_mut(&orient_key)
        .unwrap()
        .get_mut(&LayerIndex::new(22))
        .unwrap()[0]
        .w_down
    {
        down_pair[0] = -down_pair[0];
        down_pair[1] = -down_pair[1];
    }
    let negated_err =
        verify_wire_cartridge_bisimulation(&negated_w_down_cart, &test_capture, &test_obs)
            .unwrap_err();
    assert!(negated_err
        .to_string()
        .contains("WireCartridgeManifestJson forward bf16 SwiGLU bisimulation failed"));

    let mut cancelling_cart = valid_cart;
    let mut cancel_entry = cancelling_cart.banks[&orient_key][&LayerIndex::new(22)][0].clone();
    cancel_entry.slot_lo = 3598;
    cancel_entry.slot_hi = 3600;
    for down_pair in &mut cancel_entry.w_down {
        down_pair[0] = -down_pair[0];
        down_pair[1] = -down_pair[1];
    }
    cancelling_cart
        .banks
        .get_mut(&orient_key)
        .unwrap()
        .get_mut(&LayerIndex::new(22))
        .unwrap()
        .push(cancel_entry);
    let cancel_err =
        verify_wire_cartridge_bisimulation(&cancelling_cart, &test_capture, &test_obs);
    assert!(
        cancel_err.is_err(),
        "expected verify_wire_cartridge_bisimulation to reject cancelling entry in same bank/layer"
    );
}
