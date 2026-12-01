//! Integration, fail-closed residual validation, and 2-stage `SubmergedPointerRoute >> StanceRoute`
//! unit tests for `cartridge_compile` (`lowering_tests`).

use crate::cartridge_compile::*;
use crate::wire::ResidualSource;
use crate::wire::layer::LayerMap;
use portia_core::{CartridgeBank, LayerIndex, Mode};
use std::collections::BTreeMap;

#[test]
fn generic_compile_requires_a_validator_for_every_embedded_domain_plan() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("capture.json");

    for plan in [
        serde_json::json!({"causal_stage_count": 0}),
        serde_json::json!({"schema_version": "portia-circuit-plan-v2", "domain_spec":{"domain":"sql"}}),
    ] {
        let capture = serde_json::json!({"lowered_circuit_plan": plan});
        std::fs::write(&input, serde_json::to_vec(&capture).unwrap()).unwrap();
        let err = CompileCartridgeInputSpec::read(&input).unwrap_err();
        assert!(
            format!("{err:#}").contains("requires an explicit domain plan validator"),
            "{err:#}"
        );
    }
}

fn unit_vec(d: usize, idx: usize) -> Vec<f64> {
    let mut v = vec![0.0; d];
    v[idx] = 1.0;
    v
}

fn empty_input_spec(
    activations: LayerMap<Vec<Vec<f64>>>,
    allow_synthetic: bool,
) -> CompileCartridgeInputSpec {
    CompileCartridgeInputSpec {
        status: CaptureStatus::Activations,
        fit_evidence: Default::default(),
        slot_obligations: vec![],
        capture_scope: None,
        placement_measurements: None,
        sibling_pairs: None,
        oracle_decisions: Vec::new(),
        activations_safetensors: None,
        activations_safetensors_sha256: None,
        activations,
        residuals: None,
        obligations: None,
        mode_target_vectors: None,
        required_payload_modes: Vec::new(),
        capture_row_banks: Vec::new(),
        row_trajectory_ids: Vec::new(),
        lowered_circuit_plan: None,
        model_family: Some("Qwen/Qwen3.5-0.8B-Base".to_string()),
        checkpoint_revision: Some("rev-v2-test".to_string()),
        base_intermediate_size: Some(3584),
        widened_slots: Some(64),
        compiler_weight_geometry: None,
        background_activations: None,
        allow_synthetic_fixture_targets: allow_synthetic,
    }
}

#[test]
fn compile_enforces_production_geometry_residuals_and_binding_gates() {
    let tmp = tempfile::tempdir().unwrap();
    let d = 16usize;
    let mut rows = vec![vec![0.0; d]; 8];
    for (i, r) in rows.iter_mut().enumerate() {
        r[0] = 2.0;
        r[1 + (i % 6)] = if i % 2 == 0 { 2.4 } else { -1.2 };
    }
    let activations = BTreeMap::from([(LayerIndex::new(22), rows)]);

    let empty_spec = empty_input_spec(activations, true);
    let p_empty = tmp.path().join("empty.json");
    std::fs::write(&p_empty, serde_json::to_string(&empty_spec).unwrap()).unwrap();
    assert!(CompileCartridgeInputSpec::read(&p_empty)
        .and_then(|capture| {
            realize_native_leaves(
                capture,
                &p_empty,
                CompileSessionMutability::ReadWrite,
                TargetReadoutPolicy::AllowSyntheticFixtures,
            )
        })
        .is_err());

    let mut no_geom_spec = empty_spec;
    no_geom_spec.obligations = Some(vec![PipeSlotObligationSpec {
        organ: None,
        readout_contrast: None,
        obligation_id: "orient_read".to_string(),
        mount: MountTarget::parse("OrientTrunk").unwrap(),
        expected_mode: Some(Mode::Read),
        layer: LayerIndex::new(22),
        slots: SlotRange::pair(0),
        positive_prompt_indices: vec![0, 2],
        negative_prompt_indices: vec![1, 3],
        background_prompt_indices: vec![4, 5],
        v_target: Vec::new(),
        theta_rad: 0.6,
        gate_target: 3.4,
        gate_neg_target: -8.0,
    }]);
    no_geom_spec.allow_synthetic_fixture_targets = false;
    let p_nogeom = tmp.path().join("nogeom.json");
    std::fs::write(&p_nogeom, serde_json::to_string(&no_geom_spec).unwrap()).unwrap();
    let err = CompileCartridgeInputSpec::read(&p_nogeom)
        .and_then(|capture| {
            realize_native_leaves(
                capture,
                &p_nogeom,
                CompileSessionMutability::ReadWrite,
                TargetReadoutPolicy::ProductionCheckpointOnly,
            )
        })
        .unwrap_err();
    assert!(err.to_string().contains("compiler_weight_geometry"));

    // With mode_target_vectors supplied, omitting `residuals` MUST fail closed:
    let mut no_res_spec = no_geom_spec;
    no_res_spec.mode_target_vectors = Some(
        Mode::ALL
            .into_iter()
            .enumerate()
            .map(|(i, m)| (m, unit_vec(d, 4 + i)))
            .collect(),
    );
    let p_nores = tmp.path().join("nores.json");
    std::fs::write(&p_nores, serde_json::to_string(&no_res_spec).unwrap()).unwrap();
    let err_res = CompileCartridgeInputSpec::read(&p_nores)
        .and_then(|capture| {
            realize_native_leaves(
                capture,
                &p_nores,
                CompileSessionMutability::ReadWrite,
                TargetReadoutPolicy::ProductionCheckpointOnly,
            )
        })
        .unwrap_err();
    assert!(
        err_res.to_string().contains("residuals"),
        "unexpected error: {err_res}"
    );
}

#[test]
fn compile_lowers_submerged_pointer_deltanet_and_chordal_secant_anti_echo() {
    let tmp = tempfile::tempdir().unwrap();
    let d = 64usize;
    let mut activations = BTreeMap::new();
    let mut residuals = BTreeMap::new();
    for l_idx in [14, 18, 20, 22] {
        let mut rows = vec![vec![0.0; d]; 8];
        for (idx, row) in rows.iter_mut().enumerate() {
            row[0] = 2.0;
            row[1] = if idx < 2 {
                2.5 + 0.04 * (idx as f64)
            } else {
                -1.1
            };
            row[2] = if (2..4).contains(&idx) {
                2.5 + 0.04 * (idx as f64)
            } else {
                -1.0 - 0.02 * (idx as f64)
            };
            row[3 + (idx % 6)] = 0.05 * ((idx + 1) as f64);
        }
        let res: Vec<Vec<f64>> = rows
            .iter()
            .map(|r| r.iter().map(|&v| v * 4.0).collect())
            .collect();
        activations.insert(LayerIndex::new(l_idx), rows);
        residuals.insert(LayerIndex::new(l_idx), res);
    }

    let mut vocab_top_k_eigvecs = vec![vec![0.0; 2]; d];
    vocab_top_k_eigvecs[56][0] = 1.0;
    vocab_top_k_eigvecs[57][1] = 1.0;
    let protected_sql_embeddings = vec![unit_vec(d, 2), unit_vec(d, 3)];
    let norm_weight: Vec<f64> = (0..d).map(|idx| 0.05 * ((idx % 5) as f64)).collect();

    let (nq, nkv, hd, rot) = (4usize, 2usize, 8usize, 2usize);
    let mut w_q = vec![vec![0.0; d]; 2 * nq * hd];
    let mut w_k = vec![vec![0.0; d]; nkv * hd];
    let mut w_v = vec![vec![0.0; d]; nkv * hd];
    for r in 0..(nkv * hd) {
        w_v[r][32 + (r % 8)] = 1.0;
        w_k[r][40 + (r % 8)] = 0.8;
    }
    for h in 0..nq {
        for j in 0..hd {
            let col = 40 + ((h * hd + j) % 14);
            w_q[h * 2 * hd + j][col] = 1.1;
            w_q[h * 2 * hd + j][32 + (j % 8)] = 0.4;
            w_q[h * 2 * hd + hd + j][col] = 0.25;
        }
    }
    let gqa_qk_l14 = QkLayerVectorsSpec {
        w_q: Some(w_q),
        w_k: Some(w_k),
        w_v: Some(w_v.clone()),
        num_q_heads: Some(nq),
        num_kv_heads: Some(nkv),
        head_dim: Some(hd),
        rotary_dim: Some(rot),
        ln_gamma: Some(vec![0.0; d]),
        ..QkLayerVectorsSpec::default()
    };
    let qk_l18 = QkLayerVectorsSpec {
        v_pos_gate: Some(unit_vec(d, 5)),
        v_neg_gate: Some(unit_vec(d, 6)),
        v_qk_set: Some(unit_vec(d, 7)),
        v_qk_where: Some(unit_vec(d, 8)),
        ..QkLayerVectorsSpec::default()
    };
    let qk_layer_vectors = BTreeMap::from([
        (LayerIndex::new(14), gqa_qk_l14),
        (LayerIndex::new(18), qk_l18),
    ]);

    let in_proj_a: Vec<Vec<f64>> = (0..4).map(|h| unit_vec(d, 9 + h)).collect();
    let in_proj_b: Vec<Vec<f64>> = (0..4).map(|h| unit_vec(d, 13 + h)).collect();
    let deltanet_layer_weights = BTreeMap::from([(
        LayerIndex::new(20),
        DeltaNetLayerWeightSpec {
            in_proj_a,
            in_proj_b,
            input_layernorm_weight: norm_weight.clone(),
            ..DeltaNetLayerWeightSpec::default()
        },
    )]);

    let mut named_token_unembeddings = BTreeMap::new();
    for (idx, tid_key) in [
        "5140", "18104", "5574", "37272", "27604", "13732", "29211", "3563", "2152", "58498",
        "44807", "31942", "4913",
    ]
    .into_iter()
    .enumerate()
    {
        let mut v = vec![0.0; d];
        v[10 + idx] = 1.0;
        v[11 + idx] = -0.4;
        named_token_unembeddings.insert(tid_key.to_string(), v);
    }

    let m_ds = 6usize;
    let (mut ds_gate, mut ds_up, mut ds_down) = (
        vec![vec![0.0; d]; m_ds],
        vec![vec![0.0; d]; m_ds],
        vec![vec![0.0; m_ds]; d],
    );
    for j in 0..m_ds {
        ds_gate[j][18 + j] = 1.4;
        ds_up[j][24 + j] = 1.1;
        ds_down[10 + j][j] = -0.9;
    }

    let mk_ob = |id: &str, bank: &str, mode: Option<Mode>, layer: usize, hi: usize, pos: Vec<usize>, neg: Vec<usize>, organ: Option<ExplicitObligationOrgan>| {
        PipeSlotObligationSpec {
            organ,
            readout_contrast: None,
            obligation_id: id.to_string(),
            mount: MountTarget::parse(bank).expect("known bank key"),
            expected_mode: mode,
            layer: LayerIndex::new(layer),
            slots: SlotRange::try_new(0, hi).expect("legal span"),
            positive_prompt_indices: pos,
            negative_prompt_indices: neg,
            background_prompt_indices: vec![4, 5, 6, 7],
            v_target: Vec::new(),
            theta_rad: 0.65,
            gate_target: 3.45,
            gate_neg_target: -8.2,
        }
    };
    let sub_organ = Some(ExplicitObligationOrgan::SubmergedPointer {
        target_gqa_layer: 15,
        pointer_heads: vec![0, 1],
        preserved_heads: vec![2, 3],
        passthrough_start: 0,
        passthrough_end: 2,
    });
    let dn_organ = Some(ExplicitObligationOrgan::DeltaNetControl {
        target_deltanet_layer: 21,
        flush_heads: vec![0, 1],
        lock_heads: vec![2, 3],
    });
    let explicit_obs = vec![
        mk_ob("pre_gqa_l14", "UnifiedStatic", None, 14, 2, vec![0, 1], vec![2, 3], sub_organ),
        mk_ob("pre_gqa_l18", "UnifiedStatic", None, 18, 2, vec![0, 1], vec![2, 3], None),
        mk_ob("deltanet_mmu_l20", "UnifiedStatic", None, 20, 1, vec![0, 1], vec![2, 3], dn_organ),
        mk_ob("orient_read_l22", "OrientTrunk", Some(Mode::Read), 22, 2, vec![0, 1], vec![2, 3], None),
        mk_ob("orient_ask_l22", "OrientTrunk", Some(Mode::Ask), 22, 2, vec![2, 3], vec![0, 1], None),
    ];

    let mut spec = empty_input_spec(activations, false);
    spec.residuals = Some(residuals);
    spec.obligations = Some(explicit_obs);
    spec.compiler_weight_geometry = Some(CompilerWeightGeometrySpec {
        rmsnorm_convention: Default::default(),
        vocab_top_k_eigvecs,
        protected_sql_embeddings,
        norm_weight,
        target_post_attention_layernorm_weight: vec![0.0; d],
        mean_natural_token_norm: 0.72,
        qk_layer_vectors,
        deltanet_layer_weights,
        named_token_unembeddings,
        downstream_mlp_anti_echo: Some(DownstreamMlpAntiEchoSpec {
            post_attn_norm_weight: vec![0.0; d],
            w_gate: ds_gate,
            w_up: ds_up,
            w_down: ds_down,
            top_k_anti_echo_neurons: 4,
        }),
    });

    let mut unguessed = spec.clone();
    unguessed.obligations.as_mut().unwrap()[2].organ = None;
    let unguessed_in = tmp.path().join("v2_no_organ_guess.json");
    std::fs::write(&unguessed_in, serde_json::to_string(&unguessed).unwrap()).unwrap();
    let err = CompileCartridgeInputSpec::read(&unguessed_in)
        .and_then(|capture| {
            realize_native_leaves(
                capture, &unguessed_in,
                CompileSessionMutability::ReadWrite,
                TargetReadoutPolicy::ProductionCheckpointOnly,
            )
        })
        .expect_err("ResidualRotation without v_target must fail closed instead of guessing DeltaNetControl");
    assert!(err
        .to_string()
        .contains("ResidualRotation obligation deltanet_mmu_l20"));

    let in_path = tmp.path().join("v2_multilayer_in.json");

    std::fs::write(&in_path, serde_json::to_string(&spec).unwrap()).unwrap();

    let (cartridge, prov) = CompileCartridgeInputSpec::read(&in_path)
        .and_then(|capture| {
            realize_native_leaves(
                capture,
                &in_path,
                CompileSessionMutability::ReadWrite,
                TargetReadoutPolicy::ProductionCheckpointOnly,
            )
        })
        .expect("2-stage SubmergedPointerRoute >> StanceRoute compilation should succeed");

    assert!(prov.bisim.bisimulation_holds());
    assert!(cartridge.mode_grammars.is_empty());
    assert_eq!(prov.bisim.residual_source, ResidualSource::ObservedResiduals);
    assert!(cartridge.permanent_static.contains_key(&LayerIndex::new(14)));
    assert!(cartridge.permanent_static.contains_key(&LayerIndex::new(18)));
    assert_eq!(cartridge.permanent_static[&LayerIndex::new(20)][0].slot_span(), 2);
    assert_eq!(
        cartridge.banks[&portia_core::WireBankKey(CartridgeBank::OrientTrunk)][&LayerIndex::new(22)]
            .len(),
        2
    );

    let l14_entry = &cartridge.permanent_static[&LayerIndex::new(14)][0];
    let wd_tan: Vec<f64> = (0..d).map(|r| l14_entry.w_down[r][1] as f64).collect();
    for wv_row in &w_v {
        let dot: f64 = wv_row.iter().zip(&wd_tan).map(|(a, b)| a * b).sum();
        assert!(dot.abs() < 1e-3, "L14 SubmergedPointerRoute leaked {dot} into W_V");
    }
    assert!(wd_tan[56].abs() < 1e-3 && wd_tan[57].abs() < 1e-3, "leaked into W_U_top");
}
