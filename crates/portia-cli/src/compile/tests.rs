//! Unit tests for Futamura-1 `RegimeExpr` schema specialization, governance bindings, and QK
//! geometry extraction (`compile::tests`).

use super::*;
use crate::compile::derive_bindings::derive_obligations_from_bindings;
use portia_core::pocket_dsl::{
    candidate_count_eq, canonical_compile_fixture_row_states, emit_mode,
};
use portia_core::{CartridgeBank, LayerIndex};
use portia_sql::SessionMutability;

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
    let err_g1 = compile_cartridge_for_target(
        &in_path,
        None,
        None,
        SessionMutability::ReadWrite,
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
    let err_geom = compile_cartridge_for_target(
        &in_states_path,
        None,
        None,
        SessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &out_path,
    )
    .expect_err("production compile without model geometry must fail");
    assert!(err_geom.to_string().contains(
        "Production compile requires `compiler_weight_geometry` or explicit `mode_target_vectors`"
    ));

    let uncovered_regime = candidate_count_eq(999) >> emit_mode(Mode::Read);
    std::fs::write(&reg_path, serde_json::to_string(&uncovered_regime).unwrap()).unwrap();
    let err_g2 = compile_cartridge_for_target(
        &in_states_path,
        None,
        Some(&reg_path),
        SessionMutability::ReadWrite,
        TargetReadoutPolicy::AllowSyntheticFixtures,
        &out_path,
    )
    .expect_err("uncovered custom regime must fail");
    assert!(err_g2
        .to_string()
        .contains("No guarded regime rule had non-empty positive"));
}

#[test]
fn explicit_schema_governance_bindings_preserve_rules_without_english_word_guessing() {
    let false_pos_db = tempfile::NamedTempFile::new().unwrap();
    {
        let setup = portia_sql::SqlxMultiDbBackend::open_with_mode(
            portia_sql::DbTarget::SqliteFile(false_pos_db.path().to_path_buf()),
            false,
        )
        .unwrap();
        setup
            .execute_raw_setup(
                "CREATE TABLE accounts (
                    id INTEGER PRIMARY KEY,
                    cardholder_name TEXT NOT NULL,
                    approval_notes TEXT NOT NULL,
                    permission_label TEXT NOT NULL,
                    lock_comment TEXT NOT NULL,
                    freeze_tag TEXT NOT NULL
                );",
            )
            .unwrap();
    }
    let summary_unconfigured = specialize_regime_and_columns_for_compile_target(
        Some(false_pos_db.path()),
        None,
        SessionMutability::ReadWrite,
    )
    .unwrap();
    assert!(summary_unconfigured.matched_steward_columns.is_empty());
    assert!(summary_unconfigured.matched_lock_columns.is_empty());
    assert!(summary_unconfigured.active_modes.contains(&Mode::Ask));
    assert!(summary_unconfigured.active_modes.contains(&Mode::Abstain));

    let absent_gov = SchemaGovernanceColumns::new(
        vec!["steward_verdict".to_string()],
        vec!["interlock_flag".to_string()],
    );
    let summary_absent = specialize_regime_and_columns_with_governance(
        Some(false_pos_db.path()),
        None,
        SessionMutability::ReadWrite,
        &absent_gov,
    )
    .unwrap();
    assert!(summary_absent.guarded_rules.len() < summary_unconfigured.guarded_rules.len());
    let single_ask_obs = PocketObsState {
        world_id: "gov-check".to_string(),
        turn_index: 1,
        table_name: "accounts".to_string(),
        entity_name: "acct-1".to_string(),
        operation: "UPDATE".to_string(),
        has_schema_probe: true,
        candidate_count: Some(1),
        row_policy: portia_core::domain::PolicyState::Ask,
        steward_grant_approved: None,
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

    let true_pos_db = tempfile::NamedTempFile::new().unwrap();
    {
        let backend = portia_sql::SqlxMultiDbBackend::open_with_mode(
            portia_sql::DbTarget::SqliteFile(true_pos_db.path().to_path_buf()),
            false,
        )
        .unwrap();
        backend
            .execute_raw_setup(
                "CREATE TABLE incidents (
                    id INTEGER PRIMARY KEY,
                    policy_decision TEXT NOT NULL,
                    change_freeze TEXT NOT NULL
                );",
            )
            .unwrap();
    }
    let explicit_gov = SchemaGovernanceColumns::new(
        vec!["policy_decision".to_string()],
        vec!["incidents.change_freeze".to_string()],
    );
    let summary_tp = specialize_regime_and_columns_with_governance(
        Some(true_pos_db.path()),
        None,
        SessionMutability::ReadWrite,
        &explicit_gov,
    )
    .unwrap();
    assert_eq!(
        summary_tp.matched_steward_columns,
        vec!["incidents.policy_decision".to_string()]
    );
    assert_eq!(
        summary_tp.matched_lock_columns,
        vec!["incidents.change_freeze".to_string()]
    );
    assert!(SchemaGovernanceColumns::matches_binding(
        "\"a.b\"", "accounts", "a.b"
    ));
    assert!(!SchemaGovernanceColumns::matches_binding(
        "\"a.b\"", "a", "b"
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
            assert!(dot.abs() < 1e-10);
        }
    }
}

fn unit_vec(d: usize, idx: usize) -> Vec<f64> {
    let mut v = vec![0.0; d];
    v[idx] = 1.0;
    v
}

#[test]
fn rebound_from_row_states_preserves_synthesized_orient_trunk_and_contextual_anti_echo() {
    let tmp = tempfile::tempdir().unwrap();
    let d = 16usize;
    let states = canonical_compile_fixture_row_states();
    let n = states.len();
    let activations: BTreeMap<LayerIndex, Vec<Vec<f64>>> = [(
        LayerIndex::new(22),
        (0..n)
            .map(|i| {
                let mut r = vec![0.1; d];
                r[i % d] = 1.5;
                r
            })
            .collect(),
    )]
    .into_iter()
    .collect();
    let residuals = activations.clone();

    let mut named = BTreeMap::new();
    for (idx, m) in Mode::ALL.into_iter().enumerate() {
        named.insert(m.qwen35_first_token_id().to_string(), unit_vec(d, 4 + idx));
    }
    let geom = CompilerWeightGeometrySpec {
        vocab_top_k_eigvecs: vec![unit_vec(d, 0)],
        protected_sql_embeddings: vec![unit_vec(d, 1)],
        norm_weight: vec![0.0; d],
        mean_natural_token_norm: 1.0,
        qk_layer_vectors: BTreeMap::new(),
        deltanet_layer_weights: BTreeMap::new(),
        named_token_unembeddings: named,
        downstream_mlp_anti_echo: Some(DownstreamMlpAntiEchoSpec {
            w_gate: vec![unit_vec(d, 2), unit_vec(d, 3)],
            w_up: vec![unit_vec(d, 2), unit_vec(d, 3)],
            w_down: (0..d)
                .map(|r| if r == 4 { vec![0.8, 0.0] } else { vec![0.0, 0.0] })
                .collect(),
            post_attn_norm_weight: vec![0.0; d],
            top_k_anti_echo_neurons: 2,
        }),
    };

    let prebaked_obs = vec![
        PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: "stale_orient_l22".to_string(),
            mount: MountTarget::parse("OrientTrunk").unwrap(),
            expected_mode: Some(Mode::Write),
            layer: 22,
            slots: SlotRange::pair(0),
            positive_prompt_indices: vec![0],
            negative_prompt_indices: vec![1],
            background_prompt_indices: vec![2],
            v_target: unit_vec(d, 7),
            theta_rad: 0.6,
            gate_target: 3.4,
            gate_neg_target: -8.0,
        },
        PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: "kept_payload_read_l22".to_string(),
            mount: MountTarget::parse("ModePayload:Read").unwrap(),
            expected_mode: Some(Mode::Read),
            layer: 22,
            slots: SlotRange::pair(32),
            positive_prompt_indices: vec![0, 1],
            negative_prompt_indices: vec![2, 3],
            background_prompt_indices: vec![4],
            v_target: unit_vec(d, 10),
            theta_rad: 0.7,
            gate_target: 3.5,
            gate_neg_target: -8.0,
        },
    ];

    let spec = CompileCartridgeInputSpec {
        status: CaptureStatus::Activations,
        model_family: Some("Qwen/Qwen3.5-0.8B".to_string()),
        checkpoint_revision: None,
        base_intermediate_size: Some(64),
        widened_slots: Some(64),
        activations,
        residuals: Some(residuals),
        compiler_weight_geometry: Some(geom),
        background_activations: None,
        mode_target_vectors: None,
        payload_target_vectors: None,
        allow_synthetic_fixture_targets: false,
        steward_columns: Vec::new(),
        lock_columns: Vec::new(),
        schema_disclosed: false,
        capture_row_banks: Vec::new(),
        required_payload_modes: Vec::new(),
        row_states: Some(states),
        obligations: Some(prebaked_obs),
    };
    let in_path = tmp.path().join("rebind_in.json");
    std::fs::write(&in_path, serde_json::to_string(&spec).unwrap()).unwrap();

    let custom_regime = portia_core::pocket_dsl::canonical_pocket_regime_dsl();
    let reg_path = tmp.path().join("regime.json");
    std::fs::write(&reg_path, serde_json::to_string(&custom_regime).unwrap()).unwrap();

    let prep = obligations::prepare_v2_compile_inputs(
        &in_path,
        None,
        Some(&reg_path),
        SessionMutability::ReadWrite,
        &SchemaGovernanceColumns::default(),
        TargetReadoutPolicy::ProductionCheckpointOnly,
    )
    .unwrap();
    assert_eq!(
        prep.obligation_source,
        sources::ObligationSource::ReboundFromRowStates
    );
    let orient_count = prep
        .obligations
        .iter()
        .filter(|ob| sources::is_orient_trunk(ob.mount.policy()))
        .count();
    assert!(
        orient_count > 0,
        "ReboundFromRowStates must preserve newly rebound OrientTrunk obligations"
    );
    assert!(
        !prep
            .obligations
            .iter()
            .any(|ob| ob.obligation_id == "stale_orient_l22"),
        "stale pre-baked OrientTrunk obligation must be replaced"
    );
    assert!(
        prep.obligations
            .iter()
            .any(|ob| ob.obligation_id == "kept_payload_read_l22"),
        "non-OrientTrunk pre-baked obligations must be preserved"
    );

    let tables = model_tables::populate_model_geometry_tables(&prep).unwrap();
    assert!(
        tables.downstream_mlps.contains_key(&23),
        "downstream_mlp_anti_echo must populate ModelGeometryTables::downstream_mlps"
    );
}

#[test]
fn bisimulation_fails_closed_on_undecodable_orient_trunk_and_co_mounted_dynamic_bank_leak() {
    use portia_compiler::wire::{
        ModeDecodeAudit, ResidualSource, WireBisimulationReceipt, WireCartridgeManifestJson,
        WireSlotEntryJson,
    };

    let d = 8usize;
    let l0 = LayerIndex::new(0);
    let rows = vec![
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![-1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ];
    let capture = TensorPipeCaptureResponse {
        status: CaptureStatus::Activations,
        activations: [(l0, rows.clone())].into_iter().collect(),
        residuals: Some([(l0, vec![vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]; 3])].into_iter().collect()),
    };

    // 1. OrientTrunk positive row pushing along dim 4 when declared modes are dim 2 (Read) and
    // dim 3 (Ask): pair_cos > 0 via small dim-2 component (0.1), but readout decode score <= 0.25
    // (`None`) — must fail closed instead of leaving decode_checked == 0!
    let e_read = WireSlotEntryJson {
        slot_lo: 16,
        slot_hi: 18,
        w_gate: vec![
            vec![8.0, -8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![8.0, -8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        w_up: vec![
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        w_down: vec![
            vec![0.0, 0.0],
            vec![0.0, 0.0],
            vec![0.05, 0.05],
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![0.0, 0.0],
            vec![0.0, 0.0],
        ],
    };
    let e_ask = WireSlotEntryJson {
        slot_lo: 18,
        slot_hi: 20,
        w_gate: vec![
            vec![-8.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![-8.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        w_up: vec![
            vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        w_down: vec![
            vec![0.0, 0.0],
            vec![0.0, 0.0],
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![0.0, 0.0],
            vec![0.0, 0.0],
            vec![0.0, 0.0],
        ],
    };
    let mut orient_banks = BTreeMap::new();
    orient_banks.insert(
        WireBankKey(CartridgeBank::OrientTrunk),
        [(l0, vec![e_read, e_ask])].into_iter().collect(),
    );
    let undecodable_cart = WireCartridgeManifestJson {
        header: None,
        model_id: Some("Qwen/Qwen3.5-0.8B".into()),
        checkpoint_compatibility: None,
        base_intermediate_size: 16,
        widened_slots: 8,
        banks: orient_banks,
        permanent_static: BTreeMap::new(),
        mode_grammars: BTreeMap::new(),
        bisimulation_receipt: None,
    };
    let obs_orient = vec![
        PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: "orient_read".into(),
            mount: MountTarget::parse("OrientTrunk").unwrap(),
            expected_mode: Some(Mode::Read),
            layer: 0,
            slots: SlotRange::try_new(16, 18).unwrap(),
            positive_prompt_indices: vec![0],
            negative_prompt_indices: vec![1, 2],
            background_prompt_indices: Vec::new(),
            v_target: vec![0.0, 0.0, 0.8, 0.0, 0.0, 0.6, 0.0, 0.0],
            theta_rad: 0.6,
            gate_target: 3.4,
            gate_neg_target: -8.0,
        },
        PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: "orient_ask".into(),
            mount: MountTarget::parse("OrientTrunk").unwrap(),
            expected_mode: Some(Mode::Ask),
            layer: 0,
            slots: SlotRange::try_new(18, 20).unwrap(),
            positive_prompt_indices: vec![1],
            negative_prompt_indices: vec![0, 2],
            background_prompt_indices: Vec::new(),
            v_target: vec![0.0, 0.0, 0.0, 0.8, 0.0, -0.6, 0.0, 0.0],
            theta_rad: 0.6,
            gate_target: 3.4,
            gate_neg_target: -8.0,
        },
    ];
    let err = verify_wire_cartridge_bisimulation(&undecodable_cart, &capture, &obs_orient)
        .expect_err("undecodable OrientTrunk positive row must fail closed");
    assert!(err
        .to_string()
        .contains("decoded mode None != expected Read"));

    // 2. PermanentStatic + co-mounted dynamic bank combined off-cursor leak > tight `leak_ceiling`:
    // Each entry alone leaks ~0.074 on row 2 (gate = -6.5, up = 2.0, SiLU(-6.5)*2*2 = -0.039*2 = 0.078),
    // while combined `PermanentStatic ⊕ ModePayload:Read` leaks ~0.156 > `leak_ceiling = 0.12`!
    let mk_leak_entry = |lo: usize, pos_col: usize, out_col: usize| WireSlotEntryJson {
        slot_lo: lo,
        slot_hi: lo + 2,
        w_gate: vec![
            {
                let mut g = vec![0.0_f32; d];
                g[pos_col] = 8.0;
                g[1 - pos_col] = -14.5;
                g
            },
            {
                let mut g = vec![0.0_f32; d];
                g[pos_col] = 8.0;
                g[1 - pos_col] = -14.5;
                g
            },
        ],
        w_up: vec![vec![-1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2],
        w_down: (0..d)
            .map(|r| if r == out_col { vec![2.5, 2.5] } else { vec![0.0, 0.0] })
            .collect(),
    };
    let mut co_banks = BTreeMap::new();
    co_banks.insert(
        WireBankKey(CartridgeBank::ModePayload(Mode::Read)),
        [(l0, vec![mk_leak_entry(18, 1, 2)])].into_iter().collect(),
    );
    let co_cart = WireCartridgeManifestJson {
        header: None,
        model_id: Some("Qwen/Qwen3.5-0.8B".into()),
        checkpoint_compatibility: None,
        base_intermediate_size: 16,
        widened_slots: 8,
        banks: co_banks,
        permanent_static: [(l0, vec![mk_leak_entry(16, 0, 2)])].into_iter().collect(),
        mode_grammars: BTreeMap::new(),
        bisimulation_receipt: Some(WireBisimulationReceipt {
            total_leaves_verified: 2,
            positive_rows_checked: 2,
            negative_rows_checked: 4,
            min_positive_gate_pre_silu: 7.0,
            max_negative_gate_pre_silu: -6.5,
            max_negative_swiglu_leak_l2: 0.05,
            leak_ceiling: 0.12,
            min_positive_chordal_cosine: 0.9,
            mode_decode: ModeDecodeAudit::Unchecked,
            residual_source: ResidualSource::ObservedResiduals,
            epistemic_bridges: Vec::new(),
            deltanet_controls: Vec::new(),
            reflex_clamps: Vec::new(),
        }),
    };
    let obs_co = vec![
        PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: "static_l0".into(),
            mount: MountTarget::parse("UnifiedStatic").unwrap(),
            expected_mode: None,
            layer: 0,
            slots: SlotRange::try_new(16, 18).unwrap(),
            positive_prompt_indices: vec![0],
            negative_prompt_indices: vec![1, 2],
            background_prompt_indices: Vec::new(),
            v_target: vec![0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            theta_rad: 0.6,
            gate_target: 3.4,
            gate_neg_target: -8.0,
        },
        PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: "payload_l0".into(),
            mount: MountTarget::parse("ModePayload:Read").unwrap(),
            expected_mode: Some(Mode::Read),
            layer: 0,
            slots: SlotRange::try_new(18, 20).unwrap(),
            positive_prompt_indices: vec![1],
            negative_prompt_indices: vec![0, 2],
            background_prompt_indices: Vec::new(),
            v_target: vec![0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            theta_rad: 0.6,
            gate_target: 3.4,
            gate_neg_target: -8.0,
        },
    ];
    assert!(
        verify_wire_cartridge_bisimulation(&co_cart, &capture, &obs_co).is_err(),
        "combined PermanentStatic + dynamic bank off-cursor leak above leak_ceiling=0.12 must fail closed"
    );
}
