//! Unimodal sub-cone union regression suite: 4-corner XOR parity (`R0` vs `R6` against `R1`, `R4`),
//! 5-subcone `Mode::Read` union (`R3a..R9`), Tier-2 overlapping sub-cone safe-band fallback,
//! fail-closed `SiLU`-trough / over-rotation bisimulation falsifiers, and `ir::Circuit::subcone_union`
//! register allocation (`cartridge_compile::tests::mode_union`).

use crate::cartridge_compile::*;
use crate::ir::regalloc::allocate_neural_registers;
use crate::ir::{Circuit, HostSpan, Locus, Organ};
use crate::lowering::{compile_circuit, CaptureRegistry, LocusCapture, ModelGeometryTables};
use crate::numerics::sod::ChordalAngleRad;
use crate::numerics::{normalize_unit_vec, StateMatrix};
use crate::solvers::V2SolverConfig;
use crate::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::{CartridgeBank, GrammarCartridgeSpec, LayerIndex, Mode, WireBankKey};
use std::collections::BTreeMap;

#[test]
fn bisimulation_rejects_same_mode_silu_trough_cancellation_and_double_firing_overrotation() {
    let d = 8usize;
    let l0 = LayerIndex::new(0);
    let rows = vec![
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], // R0 (Ask)
        vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], // R6 (Ask)
        vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], // R1 (Probe)
    ];
    let residuals = vec![vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0]; 3];
    let capture = TensorPipeCaptureResponse::new(BTreeMap::from([(l0, rows)]))
        .with_residuals(BTreeMap::from([(l0, residuals)]));

    let v_ask = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let v_probe = vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let obs = vec![
        PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: "R0_ask".into(),
            mount: MountTarget::parse("OrientTrunk").unwrap(),
            expected_mode: Some(Mode::Ask),
            layer: l0,
            slots: SlotRange::try_new(16, 18).unwrap(),
            positive_prompt_indices: vec![0],
            negative_prompt_indices: vec![2],
            background_prompt_indices: Vec::new(),
            v_target: v_ask.clone(),
            theta_rad: 0.7,
            gate_target: 3.5,
            gate_neg_target: -8.0,
        },
        PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: "R6_ask".into(),
            mount: MountTarget::parse("OrientTrunk").unwrap(),
            expected_mode: Some(Mode::Ask),
            layer: l0,
            slots: SlotRange::try_new(18, 20).unwrap(),
            positive_prompt_indices: vec![1],
            negative_prompt_indices: vec![2],
            background_prompt_indices: Vec::new(),
            v_target: v_ask,
            theta_rad: 0.7,
            gate_target: 3.5,
            gate_neg_target: -8.0,
        },
        PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: "R1_probe".into(),
            mount: MountTarget::parse("OrientTrunk").unwrap(),
            expected_mode: Some(Mode::Probe),
            layer: l0,
            slots: SlotRange::try_new(20, 22).unwrap(),
            positive_prompt_indices: vec![2],
            negative_prompt_indices: vec![0, 1],
            background_prompt_indices: Vec::new(),
            v_target: v_probe,
            theta_rad: 0.7,
            gate_target: 3.5,
            gate_neg_target: -8.0,
        },
    ];

    // (a) `R0_ask` lands at `-1.28` (`SiLU(-1.28) = -0.2785`) on sibling `R6_ask` (row 1):
    let e_r0_trough = WireSlotEntryJson {
        slot_lo: 16,
        slot_hi: 18,
        w_gate: vec![vec![3.5, -1.28, -9.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2],
        w_up: vec![vec![1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2],
        w_down: (0..d)
            .map(|r| if r == 3 { vec![0.5, 0.5] } else { vec![0.0, 0.0] })
            .collect(),
        ..Default::default()
    };
    let e_r6_ok = WireSlotEntryJson {
        slot_lo: 18,
        slot_hi: 20,
        w_gate: vec![vec![-9.0, 3.5, -9.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2],
        w_up: vec![vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2],
        w_down: (0..d)
            .map(|r| if r == 3 { vec![1.0, 1.0] } else { vec![0.0, 0.0] })
            .collect(),
        ..Default::default()
    };
    let e_r1_ok = WireSlotEntryJson {
        slot_lo: 20,
        slot_hi: 22,
        w_gate: vec![vec![-9.0, -9.0, 3.5, 0.0, 0.0, 0.0, 0.0, 0.0]; 2],
        w_up: vec![vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2],
        w_down: (0..d)
            .map(|r| if r == 4 { vec![1.0, 1.0] } else { vec![0.0, 0.0] })
            .collect(),
        ..Default::default()
    };

    let mk_cart = |entries: Vec<WireSlotEntryJson>| WireCartridgeManifestJson {
        header: None,
        model_id: Some("Qwen/Qwen3.5-0.8B".into()),
        checkpoint_compatibility: None,
        base_intermediate_size: 16,
        widened_slots: 8,
        banks: BTreeMap::from([(
            WireBankKey(CartridgeBank::OrientTrunk),
            BTreeMap::from([(l0, entries)]),
        )]),
        permanent_static: BTreeMap::new(),
        mode_grammars: BTreeMap::new(),
        bisimulation_receipt: None,
        ..Default::default()
    };

    let trough_err = verify_wire_cartridge_bisimulation(
        &mk_cart(vec![e_r0_trough, e_r6_ok.clone(), e_r1_ok.clone()]),
        &capture,
        &obs,
    )
    .expect_err("SiLU trough on same-mode sibling must fail closed");
    assert!(
        trough_err.to_string().contains("SiLU trough"),
        "unexpected error: {trough_err}"
    );

    // (b) Double-firing over-rotation past `pi/2`: each diode individually steps radial `-2.38` on
    //     `h0[7] = +4.0` (`+1.62 > 0`, `< pi/2` on row 0 where only `R0` fires), whereas on row 1
    //     both `R0` and `R6` co-fire (`+4.0 - 4.76 = -0.76 < 0`), over-rotating past `pi/2`:
    let mut e_r0_overrot = e_r6_ok.clone();
    e_r0_overrot.slot_lo = 16;
    e_r0_overrot.slot_hi = 18;
    e_r0_overrot.w_gate = vec![vec![3.5, 3.5, -9.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2];
    e_r0_overrot.w_up = vec![vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2];
    e_r0_overrot.w_down[7] = vec![-0.7, 0.0];
    let mut e_r6_overrot = e_r6_ok;
    e_r6_overrot.w_down[7] = vec![-0.7, 0.0];
    let overrot_err = verify_wire_cartridge_bisimulation(
        &mk_cart(vec![e_r0_overrot, e_r6_overrot, e_r1_ok]),
        &capture,
        &obs,
    )
    .expect_err("over-rotation past pi/2 must fail closed");
    assert!(
        overrot_err.to_string().contains("over-rotated residual past pi/2"),
        "unexpected error: {overrot_err}"
    );
}

#[test]
fn circuit_subcone_union_allocates_disjoint_stiefel_pairs_and_rejects_duplicate_locus() {
    let d = 32usize;
    let l22 = LayerIndex::new(22);
    let mk_vec = |idx: usize, val: f64| {
        let mut v = vec![0.0_f64; d];
        v[idx] = val;
        v
    };
    let v_ask = normalize_unit_vec(&mk_vec(20, 1.0)).unwrap();
    let ask_organ = Organ::ResidualRotation {
        layer: l22,
        target_dir: v_ask,
        angle: ChordalAngleRad::new(0.65),
    };

    let (r0, r6) = (Locus::new(), Locus::new());
    // Duplicate Locus in `try_subcone_union` must fail closed instead of coalescing to `2 * theta`:
    assert!(Circuit::try_subcone_union([r0, r0], ask_organ.clone()).is_err());
    assert!(Circuit::try_subcone_union(std::iter::empty(), ask_organ.clone()).is_err());
    assert!(Circuit::try_named_subcone_union([(r0, "dup"), (r6, "dup")], ask_organ.clone()).is_err());

    // Contrast: shared `Locus` (`&`) coalesces to 2 slots, whereas `named_subcone_union` allocates 4 slots:
    let shared_coalesced = (r0.drives(ask_organ.clone())
        & r0.drives(Organ::ResidualRotation {
            layer: l22,
            target_dir: mk_vec(21, 1.0),
            angle: ChordalAngleRad::new(0.30),
        }))
    .mounted_on(HostSpan::orient_trunk());
    let shared_plan = allocate_neural_registers(&shared_coalesced, 32).unwrap();
    assert_eq!(shared_plan.coalesced_groups.len(), 1);
    assert_eq!(shared_plan.max_widened_slots_used, 2);

    let orient_span = HostSpan::orient_trunk();
    assert_eq!(
        orient_span.to_span_cartridge(),
        Some(portia_core::SpanCartridge::orient_trunk(
            GrammarCartridgeSpec::Unconstrained
        ))
    );
    assert_eq!(HostSpan::permanent_static().to_span_cartridge(), None);

    let ask_union = Circuit::named_subcone_union(
        [(r0, "R0_chitchat_ask"), (r6, "R6_ask_ambiguous")],
        ask_organ,
    )
    .mounted_on(orient_span);
    let union_plan = allocate_neural_registers(&ask_union, 32).unwrap();
    assert_eq!(union_plan.coalesced_groups.len(), 2);
    assert_eq!(union_plan.max_widened_slots_used, 4);

    // Compile the 2-subcone XOR `ask_union` directly through `compile_circuit`:
    let x_r0 = {
        let mut v = mk_vec(0, 2.5);
        v[1] = 2.5;
        v[2] = -2.5;
        v
    };
    let x_r6 = {
        let mut v = mk_vec(0, 2.5);
        v[1] = -2.5;
        v[2] = 2.5;
        v
    };
    let x_r1 = {
        let mut v = mk_vec(0, 2.5);
        v[1] = 2.5;
        v[2] = 2.5;
        v
    };
    let x_r4 = {
        let mut v = mk_vec(0, 2.5);
        v[1] = -2.5;
        v[2] = -2.5;
        v
    };

    let mut reg = CaptureRegistry::new();
    reg.bind_locus(
        r0,
        LocusCapture::new(
            l22,
            StateMatrix::from_rows("r0_on", std::slice::from_ref(&x_r0)).unwrap(),
            StateMatrix::from_rows("r0_res", &[mk_vec(10, 24.0)]).unwrap(),
            StateMatrix::from_rows("r0_off", &[x_r6.clone(), x_r1.clone(), x_r4.clone()]).unwrap(),
            V2SolverConfig::default(),
        ),
    );
    reg.bind_locus(
        r6,
        LocusCapture::new(
            l22,
            StateMatrix::from_rows("r6_on", std::slice::from_ref(&x_r6)).unwrap(),
            StateMatrix::from_rows("r6_res", &[mk_vec(11, 24.0)]).unwrap(),
            StateMatrix::from_rows("r6_off", &[x_r0, x_r1, x_r4]).unwrap(),
            V2SolverConfig::default(),
        ),
    );
    let geom = ModelGeometryTables {
        model_id: "Qwen/Qwen3.5-0.8B-Base".into(),
        base_intermediate_size: 256,
        widened_slot_capacity: 16,
        ..Default::default()
    };
    let compiled = compile_circuit(&ask_union, &reg, &geom).unwrap();
    assert!(compiled
        .manifest
        .bisimulation_receipt
        .as_ref()
        .unwrap()
        .bisimulation_holds());
}
