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
fn compile_cartridge_command_synthesizes_verified_tensor_pipe_bundle_in_pure_rust() {
    let in_file = tempfile::NamedTempFile::new().unwrap();
    write_test_capture_json(in_file.path());
    let out_file = tempfile::NamedTempFile::new().unwrap();
    // Production geometry gate (`TargetReadoutPolicy::ProductionCheckpointOnly`) must reject synthetic captures:
    let prod_gate_err = compile_cartridge_for_target(
        in_file.path(),
        None,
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
    assert_eq!(prov.regime_source, RegimeSource::CanonicalPocketRegimeDsl);
    assert_eq!(prov.capture_source, CaptureSource::InputJson);
    assert_eq!(
        prov.obligation_source,
        crate::compile::ObligationSource::DerivedFromRowStates
    );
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

    // Verify Futamura-1 read-only + disclosed-schema specialization on a real SQLite DB
    // with explicit governance column bindings:
    let tmp_db = tempfile::NamedTempFile::new().unwrap();
    {
        let db = SqlxMultiDbBackend::open_with_mode(
            DbTarget::SqliteFile(tmp_db.path().to_path_buf()),
            false,
        )
        .unwrap();
        db.execute_raw_setup(
            "CREATE TABLE incidents (id INTEGER PRIMARY KEY, pop_code TEXT NOT NULL, policy_decision TEXT NOT NULL, change_freeze TEXT NOT NULL);",
        )
        .unwrap();
    }
    let undisposed_gov = crate::SchemaGovernanceColumns::new(
        vec!["policy_decision".to_string()],
        vec!["change_freeze".to_string()],
    );
    let (_, undisposed_prov) = crate::compile_cartridge_for_target_with_governance(
        in_file.path(),
        Some(tmp_db.path()),
        None,
        SessionMutability::ReadOnly,
        &undisposed_gov,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        out_file.path(),
    )
    .unwrap();
    assert!(
        undisposed_prov.active_modes.contains(&Mode::Probe),
        "--db without --schema-disclosed must preserve Mode::Probe"
    );

    let explicit_gov = undisposed_gov.with_schema_disclosed(true);
    let (ro_cartridge, ro_prov) = crate::compile_cartridge_for_target_with_governance(
        in_file.path(),
        Some(tmp_db.path()),
        None,
        SessionMutability::ReadOnly,
        &explicit_gov,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        out_file.path(),
    )
    .unwrap();
    assert_eq!(
        ro_prov.active_modes,
        vec![Mode::Read, Mode::Abstain, Mode::Ask, Mode::Result]
    );
    assert!(ro_prov.bisim.bisimulation_holds());
    assert!(ro_prov.bisim.min_positive_gate_pre_silu > 2.0);
    assert!(ro_prov.bisim.max_negative_gate_pre_silu < -5.0);
    assert!(ro_prov.bisim.min_positive_chordal_cosine > 0.5);
    assert!(ro_prov.bisim.max_negative_swiglu_leak_l2 < 0.05);
    assert_eq!(
        ro_prov.bisim.residual_source,
        ResidualSource::ObservedResiduals
    );
    assert_eq!(
        ro_prov.matched_steward_columns,
        vec!["incidents.policy_decision".to_string()]
    );
    assert_eq!(
        ro_prov.matched_lock_columns,
        vec!["incidents.change_freeze".to_string()]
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
        layer: 22,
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
        activations_safetensors: None,
        activations: test_activations,
        residuals: Some(test_residuals),
        row_states: None,
        obligations: Some(test_obs.clone()),
        mode_target_vectors: None,
        payload_target_vectors: None,
        required_payload_modes: Vec::new(),
        capture_row_banks: Vec::new(),
        model_family: Some("Qwen/Qwen3.5-0.8B-Base".to_string()),
        checkpoint_revision: None,
        base_intermediate_size: Some(DEFAULT_QWEN35_08B_BASE_INTERMEDIATE_SIZE),
        widened_slots: Some(TOTAL_RESERVED_SLOTS),
        compiler_weight_geometry: None,
        background_activations: None,
        steward_columns: Vec::new(),
        lock_columns: Vec::new(),
        schema_disclosed: false,
        allow_synthetic_fixture_targets: true,
    };
    std::fs::write(
        falsify_in_file.path(),
        serde_json::to_string_pretty(&falsify_spec).unwrap(),
    )
    .unwrap();
    let (valid_cart, _) = compile_cartridge_for_target(
        falsify_in_file.path(),
        None,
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
