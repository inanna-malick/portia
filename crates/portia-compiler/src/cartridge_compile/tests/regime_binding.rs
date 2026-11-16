//! Unit tests for Futamura-1 `RegimeExpr` schema specialization, SQL schema bindings,
//! and QK geometry extraction (`cartridge_compile::regime_binding_tests`).

use crate::cartridge_compile::regime::derive_bindings::derive_obligations_from_bindings;
use crate::cartridge_compile::*;
use portia_core::pocket_dsl::{
    candidate_count_eq, canonical_compile_fixture_row_states, emit_mode, PocketObsState,
    RowBoundaryState,
};
use portia_core::{
    CanonicalSqlType, CartridgeBank, ColumnConstraint, ColumnSchema, Mode, TableSchema, WireBankKey,
};
use std::collections::BTreeMap;

fn unit_vec(d: usize, idx: usize) -> Vec<f64> {
    let mut v = vec![0.0; d];
    v[idx] = 1.0;
    v
}

fn col(name: &str) -> ColumnSchema {
    ColumnSchema::new(name, CanonicalSqlType::Text, ColumnConstraint::Nullable)
}

#[test]
fn external_capture_rejects_missing_row_states_and_uncovered_custom_regimes() {
    let tmp = tempfile::tempdir().unwrap();
    let in_path = tmp.path().join("external_no_states.json");
    let in_states_path = tmp.path().join("external_with_states.json");
    let out_path = tmp.path().join("out.json");
    let reg_path = tmp.path().join("uncovered_regime.json");

    let no_states_json = serde_json::json!({
        "status": "activations",
        "activations": {
            "22": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        }
    });
    std::fs::write(&in_path, serde_json::to_string(&no_states_json).unwrap()).unwrap();
    let err_g1 = compile_cartridge_for_tables(
        &in_path,
        None,
        None,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &out_path,
    )
    .expect_err("external capture without obligations or row_states must fail");
    assert!(err_g1
        .to_string()
        .contains("omits both `obligations` and `row_states`"));

    let states = canonical_compile_fixture_row_states();
    let rows: Vec<Vec<f64>> = (0..states.len())
        .map(|i| vec![1.0, (i as f64) * 0.1, -0.5, 0.2, 0.0, 0.0, 0.0, 0.0])
        .collect();
    let with_states_json = serde_json::json!({
        "status": "activations",
        "activations": { "22": rows },
        "row_states": states,
    });
    std::fs::write(
        &in_states_path,
        serde_json::to_string(&with_states_json).unwrap(),
    )
    .unwrap();
    let err_geom = compile_cartridge_for_tables(
        &in_states_path,
        None,
        None,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &out_path,
    )
    .expect_err("production compile without model geometry must fail");
    assert!(err_geom.to_string().contains(
        "Production compile requires `compiler_weight_geometry` or explicit `mode_target_vectors`"
    ));

    let uncovered_regime = candidate_count_eq(999) >> emit_mode(Mode::Read);
    std::fs::write(&reg_path, serde_json::to_string(&uncovered_regime).unwrap()).unwrap();
    let err_g2 = compile_cartridge_for_tables(
        &in_states_path,
        None,
        Some(&reg_path),
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        &out_path,
    )
    .expect_err("uncovered custom regime must fail");
    assert!(err_g2
        .to_string()
        .contains("No guarded regime rule had non-empty positive"));
}

#[test]
fn explicit_schema_column_bindings_preserve_rules_without_english_word_guessing() {
    let false_pos_tables = vec![TableSchema::new(
        "accounts",
        vec![
            col("id"),
            col("cardholder_name"),
            col("approval_notes"),
            col("permission_label"),
            col("lock_comment"),
            col("freeze_tag"),
        ],
    )];
    let summary_unconfigured = specialize_regime_and_columns_for_tables(
        Some(&false_pos_tables),
        None,
        CompileSessionMutability::ReadWrite,
    )
    .unwrap();
    assert!(summary_unconfigured.matched_confirm_columns.is_empty());
    assert!(summary_unconfigured.matched_lock_columns.is_empty());
    assert!(summary_unconfigured.active_modes.contains(&Mode::Ask));
    assert!(summary_unconfigured.active_modes.contains(&Mode::Abstain));

    let absent_bindings = SchemaColumnBindings::new(
        vec!["confirm_flag".to_string()],
        vec!["interlock_flag".to_string()],
    );
    let summary_absent = specialize_regime_and_columns_with_tables(
        Some(&false_pos_tables),
        None,
        CompileSessionMutability::ReadWrite,
        &absent_bindings,
    )
    .unwrap();
    assert!(summary_absent.guarded_rules.len() < summary_unconfigured.guarded_rules.len());
    let single_ask_obs = PocketObsState {
        world_id: "binding-check".to_string(),
        turn_index: 1,
        table_name: "accounts".to_string(),
        entity_name: "acct-1".to_string(),
        operation: "UPDATE".to_string(),
        has_schema_probe: true,
        candidate_count: Some(1),
        row_boundary: RowBoundaryState::Confirm,
        operator_decision: None,
        applied_write_count: 0,
        has_post_write_verification: false,
        zero_row_toctou_race: false,
    };
    assert_eq!(
        summary_unconfigured
            .specialized_regime
            .evaluate(&single_ask_obs)
            .selected_mode,
        Some(Mode::Ask)
    );
    assert_eq!(
        summary_absent
            .specialized_regime
            .evaluate(&single_ask_obs)
            .selected_mode,
        Some(Mode::Write)
    );

    let true_pos_tables = vec![TableSchema::new(
        "incidents",
        vec![col("id"), col("confirm_tier"), col("change_freeze")],
    )];
    let explicit_bindings = SchemaColumnBindings::new(
        vec!["confirm_tier".to_string()],
        vec!["incidents.change_freeze".to_string()],
    );
    let summary_tp = specialize_regime_and_columns_with_tables(
        Some(&true_pos_tables),
        None,
        CompileSessionMutability::ReadWrite,
        &explicit_bindings,
    )
    .unwrap();
    assert_eq!(
        summary_tp.matched_confirm_columns,
        vec!["incidents.confirm_tier".to_string()]
    );
    assert_eq!(
        summary_tp.matched_lock_columns,
        vec!["incidents.change_freeze".to_string()]
    );
    assert!(SchemaColumnBindings::matches_binding(
        "\"a.b\"", "accounts", "a.b"
    ));
    assert!(!SchemaColumnBindings::matches_binding(
        "\"a.b\"", "a", "b"
    ));
    assert!(SchemaColumnBindings::matches_binding(
        "\"my.tbl\".\"a.b\"",
        "my.tbl",
        "a.b"
    ));
    assert!(!SchemaColumnBindings::matches_binding(
        "'a.b'", "accounts", "a.b"
    ));

    let states = canonical_compile_fixture_row_states();
    let bindings = summary_tp
        .specialized_regime
        .bind_capture_row_states(&states);
    let mut payload_map = BTreeMap::new();
    payload_map.insert(
        WireBankKey(CartridgeBank::ModePayload(Mode::Read)),
        vec![0.5; 16],
    );
    let obs_with_payload = derive_obligations_from_bindings(
        16,
        22,
        &summary_tp.active_modes,
        &bindings,
        None,
        Some(&payload_map),
        TargetReadoutPolicy::AllowSyntheticFixtures,
    )
    .unwrap();
    assert!(obs_with_payload
        .iter()
        .any(|ob| ob.mount.is_bank("ModePayload:Read")));
}

#[test]
fn qk_resolve_directions_applies_qwen35_weight_offset_and_geometry_orthogonality() {
    let d = 16;
    let spec = QkLayerVectorsSpec {
        w_q: Some(vec![unit_vec(d, 0), unit_vec(d, 1)]),
        w_k: Some(vec![vec![0.0; d], vec![0.0; d]]),
        ln_gamma: Some({
            let mut g = vec![0.6; d];
            g[0] = 2.0;
            g[1] = 0.0;
            g
        }),
        k_set: Some(vec![1.0, 1.0]),
        k_where: Some(vec![1.0, -1.0]),
        ..QkLayerVectorsSpec::default()
    };
    let (v_set, _) = spec.resolve_directions(d).unwrap();
    assert!((v_set[0] - 3.0 / 10.0_f64.sqrt()).abs() < 1e-10);
    assert!((v_set[1] - 1.0 / 10.0_f64.sqrt()).abs() < 1e-10);

    let mut named = BTreeMap::new();
    for (idx, m) in Mode::ALL.into_iter().enumerate() {
        named.insert(m.qwen35_first_token_id().to_string(), unit_vec(d, 4 + idx));
    }
    let sql_emb = vec![unit_vec(d, 2), unit_vec(d, 3)];
    let geom = CompilerWeightGeometrySpec {
        vocab_top_k_eigvecs: Vec::new(),
        protected_sql_embeddings: sql_emb.clone(),
        norm_weight: vec![0.0; d],
        mean_natural_token_norm: 1.0,
        qk_layer_vectors: BTreeMap::new(),
        deltanet_layer_weights: BTreeMap::new(),
        named_token_unembeddings: named,
        downstream_mlp_anti_echo: None,
    };
    let targets = geom.derive_mode_readout_targets().unwrap();
    assert_eq!(targets.len(), 6);
    for v in targets.values() {
        for s in &sql_emb {
            let dot: f64 = v.iter().zip(s).map(|(a, b)| a * b).sum();
            assert!(dot.abs() < 1e-12);
        }
    }
}

#[test]
fn prefill_segment_obligations_accept_both_base_and_matching_prefill_segment_row_banks() {
    use portia_core::{LayerIndex, MountPolicy, PrefillSegmentKind};

    let tmp = tempfile::tempdir().unwrap();
    let l22 = LayerIndex::new(22);
    let rows = vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]];
    let mk_spec = |banks: Vec<WireBankKey>| CompileCartridgeInputSpec {
        status: CaptureStatus::Activations,
        activations_safetensors: None,
        activations: BTreeMap::from([(l22, rows.clone())]),
        residuals: Some(BTreeMap::from([(l22, rows.clone())])),
        row_states: None,
        obligations: Some(vec![PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: "prefill_schema_stamp".to_string(),
            mount: MountTarget::resolved(MountPolicy::DynamicBank(
                CartridgeBank::PrefillSegment(PrefillSegmentKind::Schema),
            )),
            expected_mode: None,
            layer: 22,
            slots: SlotRange::pair(0),
            positive_prompt_indices: vec![0],
            negative_prompt_indices: vec![1],
            background_prompt_indices: Vec::new(),
            v_target: vec![0.0, 0.0, 1.0, 0.0],
            theta_rad: 0.4,
            gate_target: 3.2,
            gate_neg_target: -8.0,
        }]),
        mode_target_vectors: None,
        payload_target_vectors: None,
        required_payload_modes: Vec::new(),
        capture_row_banks: banks,
        model_family: Some("Qwen/Qwen3.5-0.8B-Base".to_string()),
        checkpoint_revision: None,
        base_intermediate_size: Some(16),
        widened_slots: Some(8),
        compiler_weight_geometry: None,
        background_activations: None,
        confirm_columns: Vec::new(),
        lock_columns: Vec::new(),
        schema_disclosed: false,
        allow_synthetic_fixture_targets: true,
    };

    for ok_banks in [
        vec![WireBankKey(CartridgeBank::Base); 2],
        vec![WireBankKey(CartridgeBank::PrefillSegment(PrefillSegmentKind::Schema)); 2],
    ] {
        let p = tmp.path().join("ok_prefill.json");
        std::fs::write(&p, serde_json::to_string(&mk_spec(ok_banks)).unwrap()).unwrap();
        assert!(crate::cartridge_compile::regime::prepare_compile_inputs(
            &p,
            None,
            None,
            CompileSessionMutability::ReadWrite,
            &SchemaColumnBindings::default(),
            TargetReadoutPolicy::AllowSyntheticFixtures,
        )
        .is_ok());
    }

    let wrong_seg = vec![
        WireBankKey(CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs)),
        WireBankKey(CartridgeBank::Base),
    ];
    let p_bad = tmp.path().join("bad_prefill.json");
    std::fs::write(&p_bad, serde_json::to_string(&mk_spec(wrong_seg)).unwrap()).unwrap();
    assert!(crate::cartridge_compile::regime::prepare_compile_inputs(
        &p_bad,
        None,
        None,
        CompileSessionMutability::ReadWrite,
        &SchemaColumnBindings::default(),
        TargetReadoutPolicy::AllowSyntheticFixtures,
    )
    .is_err());
}
