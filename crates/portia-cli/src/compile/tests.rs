//! Unit tests for Futamura-1 `RegimeExpr` schema specialization, governance bindings, and QK
//! geometry extraction (`compile::tests`).

use super::*;
use crate::compile_v2::derive_bindings::derive_obligations_from_bindings;
use portia_core::pocket_dsl::{
    candidate_count_eq, canonical_compile_fixture_row_states, emit_mode,
};
use portia_core::CartridgeBank;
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
        policy_requires_ask: true,
        is_locked_or_denied: false,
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
