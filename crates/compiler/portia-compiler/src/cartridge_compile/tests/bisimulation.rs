//! Geometry mode-target resolution, contextual anti-echo population, and fail-closed bisimulation tests
//! (`cartridge_compile::tests::bisimulation`).

use crate::cartridge_compile::*;
use crate::wire::{
    ModeDecodeAudit, ResidualSource, WireBisimulationReceipt, WireCartridgeManifestJson,
    WireSlotEntryJson,
};
use portia_core::{CartridgeBank, LayerIndex, Mode, WireBankKey};
use std::collections::BTreeMap;

fn unit_vec(d: usize, idx: usize) -> Vec<f64> {
    let mut v = vec![0.0; d];
    v[idx] = 1.0;
    v
}

#[test]
fn explicit_obligations_populate_orient_targets_and_contextual_anti_echo() {
    let tmp = tempfile::tempdir().unwrap();
    let d = 16usize;
    let n = 8usize;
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
        named.insert(m.as_str().to_owned(), unit_vec(d, 4 + idx));
    }
    let geom = CompilerWeightGeometrySpec {
        rmsnorm_convention: Default::default(),
        vocab_top_k_eigvecs: vec![unit_vec(d, 0)],
        protected_sql_embeddings: vec![unit_vec(d, 1)],
        norm_weight: vec![0.0; d],
        target_post_attention_layernorm_weight: Vec::new(),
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

    let explicit_obs = vec![
        PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: "orient_write_l22".to_string(),
            mount: MountTarget::parse("OrientTrunk").unwrap(),
            expected_mode: Some(Mode::Write),
            layer: portia_core::LayerIndex::new(22),
            slots: SlotRange::pair(0),
            positive_prompt_indices: vec![0],
            negative_prompt_indices: vec![1],
            background_prompt_indices: vec![2],
            v_target: Vec::new(),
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
            layer: portia_core::LayerIndex::new(22),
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
        base_intermediate_size: Some(64),
        widened_slots: Some(64),
        activations,
        residuals: Some(residuals),
        compiler_weight_geometry: Some(geom),
        obligations: Some(explicit_obs),
        ..CompileCartridgeInputSpec::default()
    };
    let in_path = tmp.path().join("explicit_in.json");
    std::fs::write(&in_path, serde_json::to_string(&spec).unwrap()).unwrap();

    let prep = crate::cartridge_compile::prepare::prepare_compile_inputs(
        CompileCartridgeInputSpec::read(&in_path).unwrap(),
        &in_path,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
    )
    .unwrap();
    assert_eq!(prep.obligation_source, sources::ObligationSource::Explicit);
    assert_eq!(prep.obligations.len(), 2);
    assert!(!prep.obligations[0].v_target.is_empty(), "OrientTrunk mode target derived from geometry");
    assert_eq!(prep.obligations[1].v_target, unit_vec(d, 10));

    let tables =
        crate::cartridge_compile::elaborate::model_tables::populate_model_geometry_tables(&prep)
            .unwrap();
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
        ..Default::default()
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
        ..Default::default()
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
        provenance_record: None,
        compilation: None,
        placement_study: None,
        placement_profile: None,
        base_intermediate_size: 16,
        widened_slots: 8,
        banks: orient_banks,
        permanent_static: BTreeMap::new(),
        mode_grammars: BTreeMap::new(),
        bisimulation_receipt: None,
        ..Default::default()
    };
    let obs_orient = vec![
        PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: "orient_read".into(),
            mount: MountTarget::parse("OrientTrunk").unwrap(),
            expected_mode: Some(Mode::Read),
            layer: portia_core::LayerIndex::new(0),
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
            layer: portia_core::LayerIndex::new(0),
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
            ..Default::default()
        }
    };
    let mut co_banks = BTreeMap::new();
    co_banks.insert(
        WireBankKey(CartridgeBank::ModePayload(Mode::Read)),
        [(l0, vec![mk_leak_entry(18, 1, 2)])].into_iter().collect(),
    );
    let co_cart = WireCartridgeManifestJson {
        inkling_brakes: None,
        header: None,
        model_id: Some("Qwen/Qwen3.5-0.8B".into()),
        checkpoint_compatibility: None,
        provenance_record: None,
        pin_intents: Vec::new(),
        native_slot_replacements: Vec::new(),
        compilation: None,
        placement_study: None,
        placement_profile: None,
        base_intermediate_size: 16,
        widened_slots: 8,
        banks: co_banks,
        permanent_static: [(l0, vec![mk_leak_entry(16, 0, 2)])].into_iter().collect(),
        vocab_patches: Vec::new(),
        softcapped_swiglu: None,
        bank_release: None,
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
            post_bf16_forbidden_leak_rad: None,
            post_bf16_forbidden_leak_tan: None,
            epistemic_bridges: Vec::new(),
            deltanet_controls: Vec::new(),
            reflex_clamps: Vec::new(),
            headwind_audits: Vec::new(),
            margin_assists: Vec::new(),
        }),
    };
    let obs_co = vec![
        PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: "static_l0".into(),
            mount: MountTarget::parse("UnifiedStatic").unwrap(),
            expected_mode: None,
            layer: portia_core::LayerIndex::new(0),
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
            layer: portia_core::LayerIndex::new(0),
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

    // Each remaining negative is the other interval's registered positive.
    let mut signed = obs_co;
    for spec in &mut signed { spec.negative_prompt_indices.retain(|&row| row < 2); }
    verify_wire_cartridge_bisimulation(&co_cart, &capture, &signed)
        .expect("the commanded sibling may fire on its own positive");

    // Two further physical intervals write on the same cursor and cancel exactly.
    // Neither interval has a registered command there.
    let mut cancelling = co_cart;
    let bank = CartridgeBank::ModePayload(Mode::Read);
    let left = mk_leak_entry(20, 1, 2);
    let mut right = mk_leak_entry(22, 1, 2);
    for weight in right.w_down.iter_mut().flatten() { *weight = -*weight; }
    cancelling.banks.get_mut(&WireBankKey(bank)).unwrap().get_mut(&l0).unwrap().extend([left, right]);
    let mount = portia_core::MountPolicy::DynamicBank(bank);
    let err = crate::lowering::bisimulation::verify_with_companions(
        &cancelling, &capture, &signed, &[(mount, l0, 20, 22), (mount, l0, 22, 24)].into(),
    ).expect_err("opposing uncommanded writes must each respect the leak ceiling");
    assert!(err.to_string().contains("forward bf16 SwiGLU bisimulation failed"), "{err}");
}
