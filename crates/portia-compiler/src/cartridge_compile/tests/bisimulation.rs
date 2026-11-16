//! Row-state rebinding, contextual anti-echo population, and fail-closed bisimulation tests
//! (`cartridge_compile::bisimulation_tests`).

use crate::cartridge_compile::*;
use crate::wire::{
    ModeDecodeAudit, ResidualSource, WireBisimulationReceipt, WireCartridgeManifestJson,
    WireSlotEntryJson,
};
use portia_core::pocket_dsl::{canonical_compile_fixture_row_states, canonical_pocket_regime_dsl};
use portia_core::{CartridgeBank, LayerIndex, Mode, WireBankKey};
use std::collections::BTreeMap;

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
        activations_safetensors: None,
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
        confirm_columns: Vec::new(),
        lock_columns: Vec::new(),
        schema_disclosed: false,
        capture_row_banks: Vec::new(),
        required_payload_modes: Vec::new(),
        row_states: Some(states),
        obligations: Some(prebaked_obs),
    };
    let in_path = tmp.path().join("rebind_in.json");
    std::fs::write(&in_path, serde_json::to_string(&spec).unwrap()).unwrap();

    let custom_regime = canonical_pocket_regime_dsl();
    let reg_path = tmp.path().join("regime.json");
    std::fs::write(&reg_path, serde_json::to_string(&custom_regime).unwrap()).unwrap();

    let prep = crate::cartridge_compile::regime::prepare_compile_inputs(
        &in_path,
        None,
        Some(&reg_path),
        CompileSessionMutability::ReadWrite,
        &SchemaColumnBindings::default(),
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
    assert!(orient_count > 0);
    assert!(!prep
        .obligations
        .iter()
        .any(|ob| ob.obligation_id == "stale_orient_l22"));
    assert!(prep
        .obligations
        .iter()
        .any(|ob| ob.obligation_id == "kept_payload_read_l22"));

    let tables = crate::cartridge_compile::elaborate::model_tables::populate_model_geometry_tables(&prep).unwrap();
    assert!(tables.downstream_mlps.contains_key(&23));
}

#[test]
fn bisimulation_fails_closed_on_undecodable_orient_trunk_and_co_mounted_dynamic_bank_leak() {
    let d = 8usize;
    let l0 = LayerIndex::new(0);
    let rows = vec![
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![-1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ];
    let capture = TensorPipeCaptureResponse {
        status: CaptureStatus::Activations,
        activations: [(l0, rows)].into_iter().collect(),
        residuals: Some(
            [(l0, vec![vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]; 3])]
                .into_iter()
                .collect(),
        ),
    };

    let e_read = WireSlotEntryJson {
        slot_lo: 16,
        slot_hi: 18,
        w_gate: vec![vec![8.0, -8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2],
        w_up: vec![vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2],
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
        w_gate: vec![vec![-8.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2],
        w_up: vec![vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2],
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
    assert!(err.to_string().contains("decoded mode None != expected Read"));

    let mk_leak_entry = |lo: usize, pos_col: usize, out_col: usize| {
        let mut g = vec![0.0_f32; d];
        g[pos_col] = 8.0;
        g[1 - pos_col] = -14.5;
        WireSlotEntryJson {
            slot_lo: lo,
            slot_hi: lo + 2,
            w_gate: vec![g.clone(), g],
            w_up: vec![vec![-1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2],
            w_down: (0..d)
                .map(|r| if r == out_col { vec![2.5, 2.5] } else { vec![0.0, 0.0] })
                .collect(),
        }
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
