use crate::{
    ir::{regalloc::allocate_neural_registers, Locus, Organ},
    lowering::{
        compile_circuit, realize_allocated_native_groups, CaptureRegistry, LocusCapture,
        ModelGeometryTables,
    },
    numerics::{sod::ChordalAngleRad, StateMatrix},
    solvers::mlp::margin::MarginAssistCapture,
};
use portia_core::LayerIndex;
use std::collections::BTreeSet;

fn matrix(rows: &[[f64; 4]]) -> StateMatrix {
    StateMatrix::from_rows(
        "mixed native assembly",
        &rows.iter().map(|row| row.to_vec()).collect::<Vec<_>>(),
    )
    .unwrap()
}

#[test]
fn mixed_native_selection_keeps_displaced_margin_slots_and_excludes_fisher() {
    let layer = LayerIndex::new(1);
    let fisher = Locus::new();
    let margin = Locus::new();
    let angle = ChordalAngleRad::new(4.0_f64.to_radians());
    let target = vec![0., 0., 0., 1.];
    let circuit = fisher
        .rotates_to(layer, target.clone(), angle)
        .named("fisher")
        .and(
            margin
                .drives(Organ::MarginAssist {
                    layer,
                    target_dir: target,
                    angle,
                })
                .named("margin"),
        );
    let geom = ModelGeometryTables {
        model_id: "Qwen/Qwen3-0.6B-Base".into(),
        base_intermediate_size: 8,
        widened_slot_capacity: 4,
        ..Default::default()
    };
    let plan = allocate_neural_registers(&circuit, geom.widened_slot_capacity).unwrap();
    let [fisher_group, margin_group] = plan.coalesced_groups.as_slice() else {
        panic!("expected two independently allocated groups")
    };
    assert_eq!(fisher_group.trigger, fisher.into());
    assert_eq!(margin_group.trigger, margin.into());
    assert!(fisher_group.group_id < margin_group.group_id);
    assert_eq!((fisher_group.rel_slot_lo, fisher_group.rel_slot_hi), (0, 2));
    assert_eq!((margin_group.rel_slot_lo, margin_group.rel_slot_hi), (2, 4));

    let mut capture = CaptureRegistry::new();
    capture.bind_locus(
        margin,
        LocusCapture::new(
            layer,
            matrix(&[[1., 0., 1., 0.], [1., 0.5, 1., 0.], [1., 1.5, 1., 0.]]),
            matrix(&[[1., 0., 0., 0.]; 3]),
            matrix(&[[1., 0., 0., 0.], [1., 2., 0., 0.]]),
            Default::default(),
        ),
    );
    capture.bind_margin_assist(
        margin.into(),
        layer,
        MarginAssistCapture {
            fit_scale: None,
            homogeneous_rail: None,
            native_margin_readout: vec![0., 1., 0., 0.],
            unit_bias_readout: vec![1., 0., 0., 0.],
            commitment_readout: vec![0., 0., 1., 0.],
            target_margin: 1.,
            saturation_deficit: 1.,
        },
    );

    // The selected native arm has no Fisher capture. Its hardware slots still
    // come from the full allocation and leave the Fisher pair at [8, 10) free.
    let select =
        |id| realize_allocated_native_groups(&plan, &BTreeSet::from([id]), &capture, &geom);
    let native = select(margin_group.group_id).unwrap().manifest;
    let [entry] = native.permanent_static[&layer].as_slice() else {
        panic!("expected exactly one native write")
    };
    assert_eq!((entry.slot_lo, entry.slot_hi), (10, 12));
    assert!(native.banks.is_empty());
    // The original organ was measured on this exact executable. Adding a new
    // disjoint bank still changes the complete executable named by that receipt.
    let mut stance = candidate(
        0,
        Some(portia_core::CartridgeBank::ThinkingStance),
        1,
        8,
        1.,
    );
    stance.manifest.model_id = native.model_id.clone();
    let gate = stance.manifest.bisimulation_receipt.clone().unwrap();
    let physical_proof = native.bisimulation_receipt.clone().unwrap();
    let component_audit = crate::cartridge_compile::gpu_fit::join_observations(
        Some(physical_proof.clone()),
        gate.clone(),
    )
    .unwrap();
    assert!(component_audit.bisimulation_holds());
    assert_eq!(
        component_audit.margin_assists,
        physical_proof.margin_assists
    );
    assert_eq!(
        component_audit.min_positive_gate_pre_silu,
        gate.min_positive_gate_pre_silu
    );
    assert_eq!(
        component_audit.max_negative_gate_pre_silu,
        gate.max_negative_gate_pre_silu
    );
    assert_eq!(
        component_audit.min_positive_chordal_cosine,
        gate.min_positive_chordal_cosine
    );
    let original = stance.clone();
    let mut audited = candidate(1, None, 1, 10, 2.);
    audited.manifest = native.clone();
    let err = super::join_physical_stance(&mut stance, audited, true).unwrap_err();
    assert!(
        err.to_string()
            .contains("differs from its measured receipt"),
        "{err}"
    );
    assert_eq!(stance, original);
    let wrong = select(fisher_group.group_id).unwrap_err();
    assert!(
        wrong.to_string().contains("not a native physical organ"),
        "{wrong}"
    );
    let unknown = select(plan.coalesced_groups.len()).unwrap_err();
    assert!(
        unknown.to_string().contains("unknown native group"),
        "{unknown}"
    );

    capture.bind_locus(
        fisher,
        LocusCapture::new(
            layer,
            matrix(&[[4.5, 0., 0., 0.]]),
            matrix(&[[0., 0., 20., 0.]]),
            matrix(&[[0., 3.5, 0., 0.]]),
            Default::default(),
        ),
    );
    let full = compile_circuit(&circuit, &capture, &geom).unwrap().manifest;
    let [first, second] = full.permanent_static[&layer].as_slice() else {
        panic!("expected Fisher and MarginAssist in full assembly")
    };
    assert_eq!((first.slot_lo, first.slot_hi), (8, 10));
    assert_eq!(second, entry);
}

/// Small measured-row fixture for the bank/slot composition contract.
fn candidate(
    group: usize,
    bank: Option<portia_core::CartridgeBank>,
    layer: usize,
    slot: usize,
    weight: f32,
) -> super::NativeRealization {
    use crate::wire::{
        ModeDecodeAudit, ResidualSource, WireBisimulationReceipt, WireCartridgeManifestJson,
        WireSlotEntryJson,
    };
    let entry = WireSlotEntryJson {
        slot_lo: slot,
        slot_hi: slot + 1,
        w_gate: vec![vec![weight; 4]],
        w_up: vec![vec![1.; 4]],
        w_down: vec![vec![weight]; 4],
        router_weights: None,
        router_biases: None,
        post_conv_calibrated: false,
        pass_scale: [1.; 3],
    };
    let receipt = WireBisimulationReceipt {
        total_leaves_verified: 1,
        positive_rows_checked: 3,
        negative_rows_checked: 2,
        min_positive_gate_pre_silu: 3.,
        max_negative_gate_pre_silu: -8.,
        max_negative_swiglu_leak_l2: 0.001,
        min_positive_chordal_cosine: 1.,
        leak_ceiling: 0.05,
        mode_decode: ModeDecodeAudit::new(2, 2).unwrap(),
        residual_source: ResidualSource::ObservedResiduals,
        post_bf16_forbidden_leak_rad: None,
        post_bf16_forbidden_leak_tan: None,
        headwind_audits: vec![],
        margin_assists: vec![],
        epistemic_bridges: vec![],
        deltanet_controls: vec![],
        reflex_clamps: vec![crate::ReflexClampAudit {
            leaf_label: format!("clamp-{group}"),
            upstream_mlp_layer: layer,
            target_mlp_layer: layer + 1,
            clamped_neuron_indices: vec![slot],
            mean_gate_delta_on_clamped: -0.5,
            direct_reflex_dir_leak: 0.,
            wu_leakage_norm: 0.,
            mean_downstream_reflex_suppression: 0.5,
        }],
    };
    let mut manifest = WireCartridgeManifestJson {
        base_intermediate_size: 8,
        widened_slots: 4,
        bisimulation_receipt: Some(receipt),
        ..Default::default()
    };
    let layers = match bank {
        Some(b) => manifest
            .banks
            .entry(portia_core::WireBankKey(b))
            .or_default(),
        None => &mut manifest.permanent_static,
    };
    layers.insert(LayerIndex::new(layer), vec![entry]);
    super::NativeRealization {
        scaffold_guard_outcomes: Default::default(),
        schema_version: "test".into(),
        model_family: None,
        placement_kind: "widened_mlp".into(),
        widened_slots: 4,
        native_replaced_slots: 0,
        annotations: Default::default(),
        controls: vec![],
        bisimulation_holds: true,
        exact_bf16_zero_verified: false,
        dev_neg_max_gate_bf16: None,
        dev_neg_exact_zero_fraction: None,
        manifest,
        installed_sha256: None,
        pending_headwinds: Vec::new(),
        source_sha256: String::new(),
        fit_knobs_sha256: None,
        realized_groups: BTreeSet::from([group]),
    }
}

#[test]
fn joined_bank_ranges_preserve_rows_reuse_disjoint_banks_and_merge_audits() {
    use portia_core::{CartridgeBank, Mode, WireBankKey};
    let thinking = CartridgeBank::ThinkingStance;
    let read = CartridgeBank::ModePayload(Mode::Read);
    let layer = LayerIndex::new(1);
    let mut joined = candidate(0, Some(thinking), 1, 10, 1.);
    let physical = candidate(1, Some(thinking), 1, 8, 2.);
    let row = physical.manifest.banks[&WireBankKey(thinking)][&layer][0].clone();
    super::join_physical_stance(&mut joined, physical, false).unwrap();
    let slots = &joined.manifest.banks[&WireBankKey(thinking)][&layer];
    assert_eq!(slots[0], row);
    assert_eq!((slots[1].slot_lo, slots[1].w_gate[0][0]), (10, 1.));
    super::join_physical_stance(&mut joined, candidate(2, Some(read), 1, 8, 3.), false).unwrap();
    super::join_physical_stance(&mut joined, candidate(3, Some(thinking), 2, 10, 4.), false).unwrap();
    assert_eq!(
        joined.manifest.banks[&WireBankKey(read)][&layer][0].w_down[0][0],
        3.
    );
    assert_eq!(joined.realized_groups, BTreeSet::from([0, 1, 2, 3]));
    let audit = joined.manifest.bisimulation_receipt.as_ref().unwrap();
    assert_eq!(audit.total_leaves_verified, 4);
    assert_eq!(
        (
            audit.positive_rows_checked,
            audit.negative_rows_checked,
            audit.mode_decode.matches()
        ),
        (12, 8, 8)
    );
    let clamps: Vec<_> = audit
        .reflex_clamps
        .iter()
        .map(|c| c.leaf_label.as_str())
        .collect();
    assert_eq!(clamps, ["clamp-0", "clamp-1", "clamp-2", "clamp-3"]);
    assert!(joined.bisimulation_holds);
    joined.manifest.verify_compiled_circuit_integrity().unwrap();

    for mount in [Some(thinking), None] {
        let before = joined.clone();
        let err =
            super::join_physical_stance(&mut joined, candidate(4, mount, 1, 10, 5.), false).unwrap_err();
        assert!(err.to_string().contains("collision"), "{err}");
        assert_eq!(joined, before);
    }
}
