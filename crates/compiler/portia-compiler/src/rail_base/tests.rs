//! Unit tests for `RailBase<Rt, InH, SigH, IntH>` (stock `frunk_core::hlist::{Selector, HFoldLeftable}`),
//! `0`-`CaptureRegistry` `compile_deltanet_mmu`, `Edge 1` Haxl `Parallel` `micro_probe` batching +
//! $\mathfrak{so}(d)$ coalescing, `Edge 2` `Seq` `DarkLens.put_put` barrier replay, and `Edge 5`
//! dual `(Option<CheckpointPatchPlan>, Sealed<WireCartridgeManifestJson>)` lowering.

use super::*;
use crate::ir::{Locus, TriggerHandle};
use crate::lowering::tables::ModelGeometryTables;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::StateMatrix;
use crate::solvers::deltanet::layer::{DeltaNetGateLayer, PerHeadDecay, RetentionSchedule};
use crate::wire::fitting::{CompilationMode, CompilationReceipt, FitDisposition, WorldFolds};
use crate::wire::sealed::{
    synthesize_manifest_sham_c1_receipt, SealGuardEvidence, DEFAULT_SEAL_SHAM_SEED,
};
use crate::wire::WireCartridgeManifestJson;
use frunk_core::HList;
use portia_core::{CartridgeBank, LayerIndex, Mode, MountPolicy, PrefillSegmentKind, WireBankKey};
use safetensors_surgeon::{DenseDeltaSource2D, OutputStrategy, TensorEdit};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::rc::Rc;

fn sample_hybrid_geometry(d: usize) -> ModelGeometryTables {
    let wa = StateMatrix::from_rows(
        "wa",
        &[
            vec![0.1; d],
            vec![0.2; d],
            vec![0.3; d],
            vec![0.4; d],
        ],
    )
    .unwrap();
    let wb = StateMatrix::from_rows(
        "wb",
        &[
            vec![0.1; d],
            vec![0.2; d],
            vec![0.3; d],
            vec![0.4; d],
        ],
    )
    .unwrap();
    // Heads 0 and 1 have very small exp(A_log) -> slow Carry heads (`alpha_0 > 0.99`);
    // Heads 2 and 3 have large exp(A_log) -> fast Scratch heads (`alpha_0 < 0.40`).
    let decay = PerHeadDecay::new(
        vec![-6.0, -5.5, 0.8, 1.0],
        vec![0.0, 0.0, 0.5, 0.5],
        4,
    )
    .unwrap();
    let dn = DeltaNetGateLayer::try_new(
        1,
        d,
        4,
        vec![1.0; d],
        wa,
        wb,
        RetentionSchedule::PerHead(decay),
        None,
    )
    .unwrap();
    let mut wu_row = vec![0.0; d];
    wu_row[0] = 1.0;
    let wu_mat = StateMatrix::from_rows("wu_top", &[wu_row]).unwrap();
    let w_u_top = OrthonormalSubspace::from_row_space_svd("wu_top", &wu_mat, 1e-9, 1).unwrap();

    let mut geom = ModelGeometryTables {
        model_id: "Qwen/Qwen3.5-0.8B-Base".into(),
        base_intermediate_size: 32,
        widened_slot_capacity: 8,
        w_u_top_basis: Some(w_u_top),
        ..Default::default()
    };
    geom.deltanet_layers.insert(1, dn);
    geom
}

fn attach_sealed_receipt(mut m: WireCartridgeManifestJson) -> WireCartridgeManifestJson {
    let folds = WorldFolds {
        fit: (0..12).map(|i| format!("fit_{i:02}")).collect(),
        guard: (0..12).map(|i| format!("guard_{i:02}")).collect(),
    };
    let sha = "c".repeat(64);
    let exec_sha = m.physical_executable_sha256().unwrap();
    m.compilation = Some(CompilationReceipt {
        native_origin: None,
        mode: CompilationMode::ReleaseSealed,
        plan_sha256: sha.clone(),
        capture_sha256: sha.clone(),
        fit_knobs_sha256: None,
        rapid_selection: None,
        numerical: Some(crate::wire::fitting::NumericalFitTransaction {
            request_sha256: sha.clone(),
            response_sha256: sha.clone(),
            coefficients_sha256: sha,
        }),
        executable_sha256: exec_sha,
        interference: None,
        measurements: BTreeMap::new(),
        required_packs: BTreeSet::from(["anodyne_sql".to_string()]),
        packs: BTreeMap::from([("anodyne_sql".to_string(), folds.clone())]),
        stages: BTreeMap::from([("mmu_l1".to_string(), FitDisposition::Fitted { worlds: folds })]),
    });
    m
}

#[test]
fn mmu_organ_compiles_on_minimal_hlist_without_rollout_capture_registry_and_drains_sealed() {
    let geom = sample_hybrid_geometry(16);
    let rt = GeometryRailRt::new(&geom);

    // Note: `InH` mounts ONLY `ModelTopology` (zero `RolloutCaptureInput` / `MicroStemInput`!)
    // and `IntH` mounts `PermanentDenseDelta` + `RecurrentSpanGate` in reversed order to exercise
    // `frunk_core::hlist::Selector` `There<Here>` Peano resolution!
    type MinimalIn = HList![InputSlot<ModelTopology>];
    type MinimalSig = HList![];
    type MinimalInt = HList![
        InterventionSlot<PermanentDenseDelta>,
        InterventionSlot<RecurrentSpanGate>,
    ];

    let mut bus: RailBase<_, MinimalIn, MinimalSig, MinimalInt> = RailBase::with_defaults(rt);

    let mmu_spec = DeltaNetMmuOrganSpec::canonical_thinking_mmu(LayerIndex::new(1));
    let receipt = compile_deltanet_mmu(&mut bus, &mmu_spec).expect("compile MMU without captures");
    assert_eq!(receipt.deltanet_layer, LayerIndex::new(1));
    assert_eq!(receipt.n_v_heads, 4);
    assert_eq!(receipt.slow_heads_frozen, 2);

    // Stage a Layer-A rank-2 PermanentDenseDelta protected against W_U_top (col 0):
    let q_prot = geom.w_u_top_basis.clone().unwrap();
    bus.mount(PermanentDenseDelta {
        tensor_name: "model.layers.0.mlp.down_proj.weight".into(),
        rows: 16,
        cols: 16,
        rank: NonZeroUsize::new(2).unwrap(),
        left_rows_by_rank: vec![0.125_f32; 16 * 2],
        right_rank_by_cols: vec![0.25_f32; 2 * 16],
        protected_input_subspace: q_prot,
    })
    .expect("mount Layer-A low-rank delta");

    let base_manifest = WireCartridgeManifestJson {
        model_id: Some(geom.model_id.clone()),
        base_intermediate_size: geom.base_intermediate_size,
        widened_slots: 0,
        ..Default::default()
    };
    let (patch_opt, raw_manifest) = bus
        .drain_raw_dual_lowering(base_manifest, None, OutputStrategy::ShareUnmodifiedShards)
        .expect("drain via stock HFoldLeftable<Poly<DrainStep>>");

    // 1. Verify Layer-A `AddProjectedDense2D` (`DenseDeltaSource2D::LowRankFactors`):
    let patch = patch_opt.expect("expected Layer-A CheckpointPatchPlan");
    match patch
        .edits()
        .get("model.layers.0.mlp.down_proj.weight")
        .expect("scheduled tensor edit")
    {
        TensorEdit::AddProjectedDense2D {
            rows,
            cols,
            source: DenseDeltaSource2D::LowRankFactors { rank, .. },
            q_rank,
            ..
        } => {
            assert_eq!((*rows, *cols, rank.get(), *q_rank), (16, 16, 2, 1));
        }
        other => panic!("unexpected TensorEdit variant: {other:?}"),
    }

    // 2. Verify bank-outer -> layer-inner `WireRecurrentSpanGatesJson` (`W2-B1` wire):
    let think_gate = &raw_manifest.recurrent_span_gates
        [&WireBankKey(CartridgeBank::ThinkingStance)]
        .layers[&LayerIndex::new(1)];
    // Slow heads (0, 1) frozen at (-6.0, -4.0); fast heads (2, 3) left untouched at 0.0!
    assert_eq!(think_gate.in_proj_a_bias, vec![-6.0, -6.0, 0.0, 0.0]);
    assert_eq!(think_gate.in_proj_b_bias, vec![-4.0, -4.0, 0.0, 0.0]);

    let err_gate = &raw_manifest.recurrent_span_gates
        [&WireBankKey(CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObsError))]
        .layers[&LayerIndex::new(1)];
    assert_eq!(err_gate.in_proj_a_bias, vec![4.0, 4.0, 0.0, 0.0]);
    assert_eq!(err_gate.in_proj_b_bias, vec![-5.0, -5.0, 0.0, 0.0]);
    assert!(!raw_manifest
        .recurrent_span_gates
        .contains_key(&WireBankKey(CartridgeBank::Base)));

    // 3. Mint `W2-B1` `Sealed<WireCartridgeManifestJson>` via `drain_sealed_dual_lowering`:
    let rt2 = GeometryRailRt::new(&geom);
    let mut bus2: RailBase<_, MinimalIn, MinimalSig, MinimalInt> = RailBase::with_defaults(rt2);
    compile_deltanet_mmu(&mut bus2, &mmu_spec).unwrap();
    let candidate = attach_sealed_receipt(raw_manifest);
    let sham_c1_receipt =
        synthesize_manifest_sham_c1_receipt(&candidate, DEFAULT_SEAL_SHAM_SEED).unwrap();
    let guard = SealGuardEvidence::VerifiedTensorGuards {
        worst_world_bf16_off_l2: 0.0,
        bf16_ceiling_l2: 0.25,
        sham_c1_receipt,
        active_minus_sham_guard_margin: 1.0,
    };
    let (no_dense_patch, sealed) = bus2
        .drain_sealed_dual_lowering(
            attach_sealed_receipt(WireCartridgeManifestJson {
                model_id: Some(geom.model_id.clone()),
                base_intermediate_size: geom.base_intermediate_size,
                widened_slots: 0,
                ..Default::default()
            }),
            None,
            OutputStrategy::ShareUnmodifiedShards,
            &guard,
        )
        .expect("seal MMU-only manifest");
    assert!(no_dense_patch.is_none());
    sealed
        .verify_compiled_circuit_integrity()
        .expect("sealed integrity");
}

#[test]
fn parallel_batches_micro_probes_and_coalesces_sod_while_seq_commits_put_put_predecessors() {
    let d = 16usize;
    let geom = sample_hybrid_geometry(d);
    let recorded_specs: Rc<RefCell<Vec<MicroProbeSpecWire>>> = Rc::new(RefCell::new(Vec::new()));
    let recorded_clone = Rc::clone(&recorded_specs);

    let rt = GeometryRailRt::new(&geom).with_micro_probe(move |spec| {
        recorded_clone.borrow_mut().push(spec.clone());
        let mut observations = BTreeMap::new();
        for stem in &spec.stems {
            for &ly in &spec.layers {
                let mut act = vec![0.0_f64; d];
                let mut res = vec![0.0_f64; d];
                res[1] = 8.0;
                if stem.stem_id.starts_with("pos") {
                    act[2] = 3.0;
                    act[3] = 1.0;
                } else {
                    act[2] = -3.0;
                    act[3] = 1.0;
                }
                observations.insert(
                    (stem.stem_id.clone(), LayerIndex::new(ly), spec.hook),
                    MicroStemObservation {
                        activation: act,
                        residual: Some(res),
                        vram_probe_sha256: Some("a".repeat(64)),
                    },
                );
            }
        }
        Ok(MicroProbeBatchResult {
            vram_probe_sha256: Some("a".repeat(64)),
            observations,
            measurements: BTreeMap::new(),
        })
    });

    type FullIn = HList![InputSlot<ModelTopology>, InputSlot<MicroStemInput>];
    type FullSig = HList![
        SignalSlot<Ran4GuildSubspace>,
        SignalSlot<TuningForkAxis>,
        SignalSlot<PlatoBridge>,
    ];
    type FullInt = HList![
        InterventionSlot<PermanentDenseDelta>,
        InterventionSlot<RecurrentSpanGate>,
        InterventionSlot<SwiGlu2SlotPedal>,
    ];

    let mut bus: RailBase<_, FullIn, FullSig, FullInt> = RailBase::with_defaults(rt);

    let stem = |id: &str, tok: u32| MicroProbeStemWire {
        stem_id: id.to_string(),
        spans: vec![MicroProbeSpanWire {
            bank: "ModePlan:Read".into(),
            token_ids: vec![10, tok],
        }],
        cursor_pos: None,
    };

    let shared_locus = TriggerHandle::Locus(Locus::new());
    let shared_key = CoalescedSodKey {
        trigger: shared_locus,
        mount: MountPolicy::DynamicBank(CartridgeBank::ModePlan(Mode::Read)),
        layer: LayerIndex::new(2),
    };
    let distinct_key = CoalescedSodKey {
        trigger: TriggerHandle::Locus(Locus::new()),
        mount: MountPolicy::DynamicBank(CartridgeBank::ModePlan(Mode::Read)),
        layer: LayerIndex::new(3),
    };

    let mut dir_a = vec![0.0; d];
    dir_a[4] = 1.0;
    let mut dir_b = vec![0.0; d];
    dir_b[5] = 1.0;
    let mut dir_c = vec![0.0; d];
    dir_c[6] = 1.0;

    // Stage 0: LayerA dense delta & RecurrentSpanGate in Parallel
    let stage_layer_a = CircuitNodePlan::leaf(LeafEvalAction::LayerADense(PermanentDenseDelta {
        tensor_name: "model.layers.0.mlp.up_proj.weight".into(),
        rows: d,
        cols: d,
        rank: NonZeroUsize::new(1).unwrap(),
        left_rows_by_rank: vec![0.5; d],
        right_rank_by_cols: vec![0.25; d],
        protected_input_subspace: OrthonormalSubspace::empty(d),
    }))
    .and(CircuitNodePlan::leaf(LeafEvalAction::DeltaNetMmu(
        DeltaNetMmuOrganSpec::canonical_thinking_mmu(LayerIndex::new(1)),
    )));

    // Stage 1 (after Seq `>>` barrier!): 3 parallel `Sod2Slot` leaves across L2 & L3,
    // where two L2 leaves share `shared_key` (coalescing into ONE 2-slot pedal!) and all
    // stems across L2 & L3 batch into ONE Haxl `micro_probe` RPC!
    let stage_swiglu_parallel = CircuitNodePlan::leaf(LeafEvalAction::Sod2Slot {
        key: shared_key.clone(),
        positive_stems: vec![stem("pos_1", 101)],
        off_stems: vec![stem("off_1", 201)],
        target_dir: dir_a,
        angle_rad: 0.08,
    })
    .and(CircuitNodePlan::leaf(LeafEvalAction::Sod2Slot {
        key: shared_key,
        positive_stems: vec![stem("pos_2", 102)],
        off_stems: vec![stem("off_1", 201)],
        target_dir: dir_b,
        angle_rad: 0.06,
    }))
    .and(CircuitNodePlan::leaf(LeafEvalAction::Sod2Slot {
        key: distinct_key,
        positive_stems: vec![stem("pos_1", 101)],
        off_stems: vec![stem("off_2", 202)],
        target_dir: dir_c,
        angle_rad: 0.10,
    }));

    // Compose `Seq(Stage0 >> Stage1)` (`LayerA & RecurrentSpanGate >> Parallel SwiGLU`):
    let full_plan = stage_layer_a.then(stage_swiglu_parallel);
    let eval_rcpt = eval_circuit_plan_on_rail(&full_plan, &mut bus).expect("eval chrono plan");

    // Edge 1 verified: 3 parallel SwiGLU leaves across 2 layers issued ONLY 1 `micro_probe` RPC,
    // and the 2 same-locus L2 leaves coalesced into 1 2-slot pedal (`2` total pedals instead of `3`)!
    assert_eq!(eval_rcpt.micro_probe_rpcs, 1);
    assert_eq!(eval_rcpt.seq_barriers_committed, 1);
    assert_eq!(eval_rcpt.dense_deltas_mounted, 1);
    assert_eq!(eval_rcpt.recurrent_gates_mounted, 1);
    assert_eq!(eval_rcpt.coalesced_sod_pedals_mounted, 2);

    // Edge 2 (`DarkLens.put_put`) verified: the single `micro_probe` RPC executed AFTER `Seq(>>)`
    // automatically carried BOTH Stage 0's `layer_a_dense_deltas` AND `mount_manifest.recurrent_span_gates`!
    let specs = recorded_specs.borrow();
    assert_eq!(specs.len(), 1);
    let probe_spec = &specs[0];
    assert_eq!(probe_spec.layers, vec![2, 3]);
    assert_eq!(probe_spec.stems.len(), 4); // deduplicated {off_1, off_2, pos_1, pos_2}
    assert_eq!(probe_spec.layer_a_dense_deltas.len(), 1);
    assert_eq!(
        probe_spec.layer_a_dense_deltas[0].tensor_name,
        "model.layers.0.mlp.up_proj.weight"
    );
    let mounted_manifest = probe_spec
        .mount_manifest
        .as_ref()
        .expect("Seq barrier must mount upstream RecurrentSpanGate manifest before downstream probe");
    assert!(mounted_manifest
        .recurrent_span_gates
        .contains_key(&WireBankKey(CartridgeBank::ThinkingStance)));

    // Also test signals (`TuningForkAxis` in `ker(W_U_top)` where col 0 is forbidden):
    let mut ha = vec![0.0; d];
    let mut hb = vec![0.0; d];
    ha[0] = 9.0; // pure W_U_top component -> must be projected out to 0.0!
    ha[7] = 2.0;
    hb[0] = 1.0;
    let fork = bus
        .read_signal(&TuningForkAxis {
            key: "limebank_vs_fixture".into(),
            layer: LayerIndex::new(2),
            h_do_a: ha,
            h_do_b: hb,
        })
        .expect("read TuningForkAxis signal");
    assert!(fork.dark_unit_axis[0].abs() < 1e-12);
    assert!((fork.dark_unit_axis[7] - 1.0).abs() < 1e-12);
}

#[test]
fn mixed_parallel_seq_isolates_sibling_predecessors_and_merges_for_downstream_seq() {
    let d = 16usize;
    let geom = sample_hybrid_geometry(d);
    let recorded_specs: Rc<RefCell<Vec<MicroProbeSpecWire>>> = Rc::new(RefCell::new(Vec::new()));
    let recorded_clone = Rc::clone(&recorded_specs);

    let rt = GeometryRailRt::new(&geom).with_micro_probe(move |spec| {
        recorded_clone.borrow_mut().push(spec.clone());
        let mut observations = BTreeMap::new();
        for stem in &spec.stems {
            for &ly in &spec.layers {
                let mut act = vec![0.0_f64; d];
                let mut res = vec![0.0_f64; d];
                res[1] = 8.0;
                if stem.stem_id.starts_with("pos") {
                    act[2] = 3.0;
                    act[3] = 1.0;
                } else {
                    act[2] = -3.0;
                    act[3] = 1.0;
                }
                observations.insert(
                    (stem.stem_id.clone(), LayerIndex::new(ly), spec.hook),
                    MicroStemObservation {
                        activation: act,
                        residual: Some(res),
                        vram_probe_sha256: Some("b".repeat(64)),
                    },
                );
            }
        }
        Ok(MicroProbeBatchResult {
            vram_probe_sha256: Some("b".repeat(64)),
            observations,
            measurements: BTreeMap::new(),
        })
    });

    type TestIn = HList![InputSlot<ModelTopology>, InputSlot<MicroStemInput>];
    type TestSig = HList![];
    type TestInt = HList![
        InterventionSlot<PermanentDenseDelta>,
        InterventionSlot<RecurrentSpanGate>,
        InterventionSlot<SwiGlu2SlotPedal>,
    ];
    let mut bus: RailBase<_, TestIn, TestSig, TestInt> = RailBase::with_defaults(rt);

    let stem = |id: &str, tok: u32| MicroProbeStemWire {
        stem_id: id.to_string(),
        spans: vec![MicroProbeSpanWire {
            bank: "ModePlan:Read".into(),
            token_ids: vec![20, tok],
        }],
        cursor_pos: None,
    };
    let unit_axis = |idx: usize| {
        let mut v = vec![0.0; d];
        v[idx] = 1.0;
        v
    };
    let key_l2 = || CoalescedSodKey {
        trigger: TriggerHandle::Locus(Locus::new()),
        mount: MountPolicy::DynamicBank(CartridgeBank::ModePlan(Mode::Read)),
        layer: LayerIndex::new(2),
    };

    // Node A (inside LHS `Seq(A, B)`): stages Layer-A dense delta + L1 MMU gate + L2 Sod2Slot.
    let node_a = CircuitNodePlan::leaf(LeafEvalAction::LayerADense(PermanentDenseDelta {
        tensor_name: "model.layers.0.mlp.up_proj.weight".into(),
        rows: d,
        cols: d,
        rank: NonZeroUsize::new(1).unwrap(),
        left_rows_by_rank: vec![0.5; d],
        right_rank_by_cols: vec![0.25; d],
        protected_input_subspace: OrthonormalSubspace::empty(d),
    }))
    .and(CircuitNodePlan::leaf(LeafEvalAction::DeltaNetMmu(
        DeltaNetMmuOrganSpec::canonical_thinking_mmu(LayerIndex::new(1)),
    )))
    .and(CircuitNodePlan::leaf(LeafEvalAction::Sod2Slot {
        key: key_l2(),
        positive_stems: vec![stem("pos_a", 101)],
        off_stems: vec![stem("off_a", 201)],
        target_dir: unit_axis(4),
        angle_rad: 0.07,
    }));

    // Node B (downstream of A inside LHS `Seq(A, B)`): probes the SAME stem IDs `"pos_shared"` /
    // `"off_shared"` that C will probe, on the SAME `(ModePlan:Read, L2)` mount/layer!
    let node_b = CircuitNodePlan::leaf(LeafEvalAction::Sod2Slot {
        key: key_l2(),
        positive_stems: vec![stem("pos_shared", 102)],
        off_stems: vec![stem("off_shared", 202)],
        target_dir: unit_axis(5),
        angle_rad: 0.06,
    });

    // Node C (RHS sibling in `Parallel(Seq(A, B), C)`): must NOT see A's dense delta, A's MMU gate,
    // or A/B's SwiGLU pedals, and must allocate a disjoint L2 slot interval `[36..38)`.
    let node_c = CircuitNodePlan::leaf(LeafEvalAction::Sod2Slot {
        key: key_l2(),
        positive_stems: vec![stem("pos_shared", 102)],
        off_stems: vec![stem("off_shared", 202)],
        target_dir: unit_axis(6),
        angle_rad: 0.09,
    });

    // Node D (downstream of outer `Seq(Parallel(Seq(A, B), C), D)`): must see ALL of A, B, and C!
    let node_d = CircuitNodePlan::leaf(LeafEvalAction::Sod2Slot {
        key: CoalescedSodKey {
            trigger: TriggerHandle::Locus(Locus::new()),
            mount: MountPolicy::DynamicBank(CartridgeBank::ModePlan(Mode::Read)),
            layer: LayerIndex::new(3),
        },
        positive_stems: vec![stem("pos_d", 103)],
        off_stems: vec![stem("off_d", 203)],
        target_dir: unit_axis(7),
        angle_rad: 0.05,
    });

    let plan = node_a.then(node_b).and(node_c).then(node_d);
    let rcpt = eval_circuit_plan_on_rail(&plan, &mut bus).expect("eval Seq(Parallel(Seq(A, B), C), D)");

    assert_eq!(rcpt.micro_probe_rpcs, 4);
    assert_eq!(rcpt.seq_barriers_committed, 2);
    assert_eq!(rcpt.dense_deltas_mounted, 1);
    assert_eq!(rcpt.recurrent_gates_mounted, 1);
    assert_eq!(rcpt.coalesced_sod_pedals_mounted, 4);

    let specs = recorded_specs.borrow();
    assert_eq!(specs.len(), 4);

    // RPC 0 (Node A): clean incoming state (`0` dense deltas, `None` manifest).
    assert!(specs[0].layer_a_dense_deltas.is_empty());
    assert!(specs[0].mount_manifest.is_none());

    // RPC 1 (Node B, after internal `A >> B` barrier): sees A's dense delta, L1 MMU, and A's L2 `[32..34)` pedal.
    assert_eq!(specs[1].layer_a_dense_deltas.len(), 1);
    let b_manifest = specs[1].mount_manifest.as_ref().expect("B sees A's manifest");
    assert!(b_manifest
        .recurrent_span_gates
        .contains_key(&WireBankKey(CartridgeBank::ThinkingStance)));
    let b_l2 = &b_manifest.banks[&WireBankKey(CartridgeBank::ModePlan(Mode::Read))][&LayerIndex::new(2)];
    assert_eq!(b_l2.len(), 1);
    assert_eq!((b_l2[0].slot_lo, b_l2[0].slot_hi), (32, 34));

    // RPC 2 (Node C, parallel sibling of `Seq(A, B)`): ZERO leak of A's dense delta, MMU, or L2 pedals!
    assert!(
        specs[2].layer_a_dense_deltas.is_empty(),
        "C must not observe A's Layer-A dense delta across Parallel(Seq(A, B), C)"
    );
    assert!(
        specs[2].mount_manifest.is_none(),
        "C must not observe A or B's manifest mounts across Parallel(Seq(A, B), C)"
    );

    // RPC 3 (Node D, after outer `Seq(Parallel(Seq(A, B), C), D)`): sees A's dense delta, A's MMU,
    // AND all three disjoint L2 pedals from A (`[32..34)`), B (`[34..36)`), and C (`[36..38)`)!
    assert_eq!(specs[3].layer_a_dense_deltas.len(), 1);
    let d_manifest = specs[3]
        .mount_manifest
        .as_ref()
        .expect("D sees merged Parallel(Seq(A, B), C) manifest");
    assert!(d_manifest
        .recurrent_span_gates
        .contains_key(&WireBankKey(CartridgeBank::ThinkingStance)));
    let d_l2 = &d_manifest.banks[&WireBankKey(CartridgeBank::ModePlan(Mode::Read))][&LayerIndex::new(2)];
    let slot_ranges: Vec<(usize, usize)> = d_l2.iter().map(|e| (e.slot_lo, e.slot_hi)).collect();
    assert_eq!(slot_ranges, vec![(32, 34), (34, 36), (36, 38)]);
}

#[test]
fn parallel_seq_siblings_do_not_alias_epoch_scoped_micro_stem_cache() {
    let d = 16usize;
    let geom = sample_hybrid_geometry(d);
    let recorded_specs: Rc<RefCell<Vec<MicroProbeSpecWire>>> = Rc::new(RefCell::new(Vec::new()));
    let recorded_clone = Rc::clone(&recorded_specs);

    let rt = GeometryRailRt::new(&geom).with_micro_probe(move |spec| {
        recorded_clone.borrow_mut().push(spec.clone());
        let mut observations = BTreeMap::new();
        for stem in &spec.stems {
            for &ly in &spec.layers {
                let mut act = vec![0.0_f64; d];
                let mut res = vec![0.0_f64; d];
                res[1] = 8.0;
                act[2] = if stem.stem_id.starts_with("pos") { 3.0 } else { -3.0 };
                act[3] = 1.0;
                observations.insert(
                    (stem.stem_id.clone(), LayerIndex::new(ly), spec.hook),
                    MicroStemObservation {
                        activation: act,
                        residual: Some(res),
                        vram_probe_sha256: Some("d".repeat(64)),
                    },
                );
            }
        }
        Ok(MicroProbeBatchResult {
            vram_probe_sha256: Some("d".repeat(64)),
            observations,
            measurements: BTreeMap::new(),
        })
    });

    type TestIn = HList![InputSlot<ModelTopology>, InputSlot<MicroStemInput>];
    type TestInt = HList![
        InterventionSlot<PermanentDenseDelta>,
        InterventionSlot<RecurrentSpanGate>,
        InterventionSlot<SwiGlu2SlotPedal>,
    ];
    let mut bus: RailBase<_, TestIn, HList![], TestInt> = RailBase::with_defaults(rt);

    let stem = |id: &str, tok: u32| MicroProbeStemWire {
        stem_id: id.to_string(),
        spans: vec![MicroProbeSpanWire {
            bank: "ModePlan:Read".into(),
            token_ids: vec![30, tok],
        }],
        cursor_pos: None,
    };
    let mut dir1 = vec![0.0; d];
    dir1[4] = 1.0;
    let mut dir2 = vec![0.0; d];
    dir2[5] = 1.0;

    // `Parallel(Seq(MmuA, SodB), Seq(DenseC, SodE))` where SodB and SodE query identical stems at L2!
    // Without monotonic `epoch_high_water`, SodE would collide at `epoch == 1` with SodB's cache entry.
    let lhs = CircuitNodePlan::leaf(LeafEvalAction::DeltaNetMmu(
        DeltaNetMmuOrganSpec::canonical_thinking_mmu(LayerIndex::new(1)),
    ))
    .then(CircuitNodePlan::leaf(LeafEvalAction::Sod2Slot {
        key: CoalescedSodKey {
            trigger: TriggerHandle::Locus(Locus::new()),
            mount: MountPolicy::DynamicBank(CartridgeBank::ModePlan(Mode::Read)),
            layer: LayerIndex::new(2),
        },
        positive_stems: vec![stem("pos_same", 1)],
        off_stems: vec![stem("off_same", 2)],
        target_dir: dir1,
        angle_rad: 0.05,
    }));

    let rhs = CircuitNodePlan::leaf(LeafEvalAction::LayerADense(PermanentDenseDelta {
        tensor_name: "model.layers.0.mlp.down_proj.weight".into(),
        rows: d,
        cols: d,
        rank: NonZeroUsize::new(1).unwrap(),
        left_rows_by_rank: vec![0.25; d],
        right_rank_by_cols: vec![0.25; d],
        protected_input_subspace: OrthonormalSubspace::empty(d),
    }))
    .then(CircuitNodePlan::leaf(LeafEvalAction::Sod2Slot {
        key: CoalescedSodKey {
            trigger: TriggerHandle::Locus(Locus::new()),
            mount: MountPolicy::DynamicBank(CartridgeBank::ModePlan(Mode::Read)),
            layer: LayerIndex::new(2),
        },
        positive_stems: vec![stem("pos_same", 1)],
        off_stems: vec![stem("off_same", 2)],
        target_dir: dir2,
        angle_rad: 0.05,
    }));

    let rcpt = eval_circuit_plan_on_rail(&lhs.and(rhs), &mut bus).unwrap();
    assert_eq!(rcpt.seq_barriers_committed, 2);
    assert_eq!(rcpt.micro_probe_rpcs, 2);

    let specs = recorded_specs.borrow();
    assert_eq!(specs.len(), 2);
    // Spec 0 (SodB): has MmuA manifest, 0 dense deltas.
    assert!(specs[0].layer_a_dense_deltas.is_empty());
    assert!(specs[0].mount_manifest.is_some());
    // Spec 1 (SodE): has DenseC delta, None manifest!
    assert_eq!(specs[1].layer_a_dense_deltas.len(), 1);
    assert!(specs[1].mount_manifest.is_none());
}

#[test]
fn rollout_capture_input_fails_closed_when_layer_a_dense_deltas_are_committed() {
    use crate::ir::{regalloc::allocate_neural_registers, CaptureStageSpec, Organ};
    use crate::lowering::{
        CaptureRegistry, StageCaptureRequest, StageDriver, StageObservation, StagePass,
        StageReplay, StageResident, StageTraversal,
    };
    use crate::numerics::sod::ChordalAngleRad;
    use std::borrow::Cow;

    #[derive(Default)]
    struct CountingDriver {
        calls: usize,
    }

    impl StageDriver for CountingDriver {
        type Error = V2CompilerError;

        fn capture(
            &mut self,
            _request: &StageCaptureRequest<'_>,
            _projection: Option<&WireCartridgeManifestJson>,
            _calibration: Option<&CaptureRegistry>,
        ) -> Result<StageObservation, Self::Error> {
            self.calls += 1;
            Ok(StageObservation {
                registry: CaptureRegistry::new(),
                replay: StageReplay {
                    executable_sha256: None,
                    histories: Vec::new(),
                },
            })
        }

        fn retain(
            &mut self,
            _stage: &CaptureStageSpec,
            _pass: StagePass,
            _observation: StageObservation,
        ) -> Result<(), Self::Error> {
            Ok(())
        }

        fn baseline(&self, _stage: &CaptureStageSpec) -> Result<Cow<'_, CaptureRegistry>, Self::Error> {
            Ok(Cow::Owned(CaptureRegistry::new()))
        }

        fn fit(
            &mut self,
            _groups: &[usize],
            _mounted: &BTreeSet<usize>,
            _projection: Option<&WireCartridgeManifestJson>,
        ) -> Result<WireCartridgeManifestJson, Self::Error> {
            Ok(WireCartridgeManifestJson::default())
        }
    }

    let d = 16usize;
    let geom = sample_hybrid_geometry(d);
    let circuit = Locus::new()
        .drives(Organ::ResidualRotation {
            layer: LayerIndex::new(1),
            target_dir: {
                let mut v = vec![0.0; d];
                v[2] = 1.0;
                v
            },
            angle: ChordalAngleRad::new(0.1),
        })
        .named("probe_rot");
    let allocation = allocate_neural_registers(&circuit, 4).unwrap();
    let traversal = StageTraversal::new(
        &circuit,
        &allocation,
        BTreeSet::from([0]),
        WireCartridgeManifestJson::default(),
        None,
        StageResident::Stock,
    )
    .unwrap();

    let mut driver = CountingDriver::default();
    {
        let rt = StageRailRt::new(&traversal, &mut driver, &geom);
        type StageIn = HList![InputSlot<RolloutCaptureInput>];
        type StageInt = HList![InterventionSlot<PermanentDenseDelta>];
        let mut bus: RailBase<_, StageIn, HList![], StageInt> = RailBase::with_defaults(rt);

        // [control]: With 0 committed Layer-A dense deltas, RolloutCaptureInput delegates cleanly.
        let query = StageCaptureQuery {
            stage_index: 0,
            pass: StagePass::Predecessors,
        };
        let _obs = bus.load_input(&query).expect("control capture without dense delta");
        assert_eq!(bus.rt.driver.calls, 1);

        // [witness]: Stage & commit a Layer-A PermanentDenseDelta, then verify RolloutCaptureInput
        // fails closed rather than silently dropping `layer_a_dense_deltas`.
        bus.mount(PermanentDenseDelta {
            tensor_name: "model.layers.0.mlp.down_proj.weight".into(),
            rows: d,
            cols: d,
            rank: NonZeroUsize::new(1).unwrap(),
            left_rows_by_rank: vec![0.25; d],
            right_rank_by_cols: vec![0.25; d],
            protected_input_subspace: OrthonormalSubspace::empty(d),
        })
        .unwrap();
        bus.commit_predecessor_barrier().unwrap();

        let Err(err) = bus.load_input(&query) else {
            panic!("RolloutCaptureInput must fail closed when layer_a_dense_deltas is non-empty");
        };
        assert!(
            matches!(err, V2CompilerError::InvalidConfig { context: "RolloutCaptureInput", .. }),
            "expected typed InvalidConfig(RolloutCaptureInput), got {err:?}"
        );
        assert_eq!(bus.rt.driver.calls, 1);
    }
}

#[test]
fn sod_2slot_orthogonalizes_w_up_against_mu_off_with_antipodal_collinear_fallback() {
    let d = 16usize;
    let geom = sample_hybrid_geometry(d);

    // 1. Non-collinear positive and off stems with strong nonzero raw `mu_pos · mu_off`:
    let pos_act_1 = vec![
        0.0, 0.0, 2.4, 1.8, -0.7, 1.5, 0.9, -1.2, 0.6, -0.4, 1.1, 0.5, -0.8, 0.3, 0.7, -0.5,
    ];
    let pos_act_2 = vec![
        0.0, 0.0, 2.0, 1.4, -0.5, 1.3, 1.1, -1.0, 0.4, -0.6, 0.9, 0.7, -0.6, 0.5, 0.5, -0.3,
    ];
    let off_act_1 = vec![
        0.0, 0.0, -1.2, 1.9, -0.9, 1.4, 0.8, -0.9, 0.7, -0.3, 0.8, 0.6, -0.5, 0.4, 0.6, -0.4,
    ];
    let off_act_2 = vec![
        0.0, 0.0, -1.6, 1.5, -0.7, 1.0, 0.6, -1.1, 0.5, -0.5, 1.0, 0.4, -0.7, 0.2, 0.8, -0.6,
    ];
    let mu_off: Vec<f64> = (0..d)
        .map(|j| 0.5 * (off_act_1[j] + off_act_2[j]))
        .collect();
    let mu_pos: Vec<f64> = (0..d)
        .map(|j| 0.5 * (pos_act_1[j] + pos_act_2[j]))
        .collect();
    let raw_dot: f64 = mu_pos.iter().zip(&mu_off).map(|(a, b)| a * b).sum();
    assert!(raw_dot.abs() > 2.0, "precondition: raw mu_pos · mu_off = {raw_dot} must be far from zero");

    let p1 = pos_act_1.clone();
    let p2 = pos_act_2.clone();
    let o1 = off_act_1.clone();
    let o2 = off_act_2.clone();
    let rt = GeometryRailRt::new(&geom).with_micro_probe(move |spec| {
        let mut observations = BTreeMap::new();
        for stem in &spec.stems {
            for &ly in &spec.layers {
                let mut res = vec![0.0_f64; d];
                res[1] = 8.0;
                let act = match stem.stem_id.as_str() {
                    "pos_1" => p1.clone(),
                    "pos_2" => p2.clone(),
                    "off_1" => o1.clone(),
                    "off_2" => o2.clone(),
                    "col_pos" => {
                        let mut v = vec![0.0; d];
                        v[2] = 3.0;
                        v
                    }
                    "col_off" => {
                        let mut v = vec![0.0; d];
                        v[2] = -3.0;
                        v
                    }
                    other => panic!("unexpected stem {other}"),
                };
                observations.insert(
                    (stem.stem_id.clone(), LayerIndex::new(ly), spec.hook),
                    MicroStemObservation {
                        activation: act,
                        residual: Some(res),
                        vram_probe_sha256: Some("e".repeat(64)),
                    },
                );
            }
        }
        Ok(MicroProbeBatchResult {
            vram_probe_sha256: Some("e".repeat(64)),
            observations,
            measurements: BTreeMap::new(),
        })
    });

    type TestIn = HList![InputSlot<ModelTopology>, InputSlot<MicroStemInput>];
    type TestInt = HList![
        InterventionSlot<PermanentDenseDelta>,
        InterventionSlot<RecurrentSpanGate>,
        InterventionSlot<SwiGlu2SlotPedal>,
    ];
    let mut bus: RailBase<_, TestIn, HList![], TestInt> = RailBase::with_defaults(rt);

    let stem = |id: &str, tok: u32| MicroProbeStemWire {
        stem_id: id.to_string(),
        spans: vec![MicroProbeSpanWire {
            bank: "ModePlan:Read".into(),
            token_ids: vec![40, tok],
        }],
        cursor_pos: None,
    };
    let mut target_dir = vec![0.0; d];
    target_dir[4] = 1.0;

    let plan = CircuitNodePlan::leaf(LeafEvalAction::Sod2Slot {
        key: CoalescedSodKey {
            trigger: TriggerHandle::Locus(Locus::new()),
            mount: MountPolicy::DynamicBank(CartridgeBank::ModePlan(Mode::Read)),
            layer: LayerIndex::new(2),
        },
        positive_stems: vec![stem("pos_1", 1), stem("pos_2", 2)],
        off_stems: vec![stem("off_1", 3), stem("off_2", 4)],
        target_dir: target_dir.clone(),
        angle_rad: 0.08,
    })
    // 2. Antipodally collinear stems (`mu_pos = +3 * e_2`, `mu_off = -3 * e_2`): must fall back cleanly!
    .and(CircuitNodePlan::leaf(LeafEvalAction::Sod2Slot {
        key: CoalescedSodKey {
            trigger: TriggerHandle::Locus(Locus::new()),
            mount: MountPolicy::DynamicBank(CartridgeBank::ModePlan(Mode::Read)),
            layer: LayerIndex::new(3),
        },
        positive_stems: vec![stem("col_pos", 5)],
        off_stems: vec![stem("col_off", 6)],
        target_dir,
        angle_rad: 0.08,
    }));

    let rcpt = eval_circuit_plan_on_rail(&plan, &mut bus).expect("eval orthogonal + collinear Sod2Slot");
    assert_eq!(rcpt.coalesced_sod_pedals_mounted, 2);

    let base_manifest = WireCartridgeManifestJson {
        model_id: Some(geom.model_id.clone()),
        base_intermediate_size: geom.base_intermediate_size,
        widened_slots: 0,
        ..Default::default()
    };
    let (_, manifest) = bus
        .drain_raw_dual_lowering(base_manifest, None, OutputStrategy::ShareUnmodifiedShards)
        .unwrap();

    // Verify `SubconePrism.miss_id`: `|w_up · mu_off| <= 1e-6` on BOTH slots of the L2 pedal!
    let l2_entry = &manifest.banks[&WireBankKey(CartridgeBank::ModePlan(Mode::Read))][&LayerIndex::new(2)][0];
    for (slot_idx, w_up_row) in l2_entry.w_up.iter().enumerate() {
        let dot: f64 = w_up_row
            .iter()
            .zip(&mu_off)
            .map(|(&w, &m)| (w as f64) * m)
            .sum();
        assert!(
            dot.abs() <= 1e-6,
            "slot {slot_idx} w_up · mu_off = {dot:.3e} exceeded 1e-6 orthogonality ceiling"
        );
    }

    // Verify antipodal collinear fallback on L3 produced finite slots with reverse-biased off-gate `<= -8.0`:
    let l3_entry = &manifest.banks[&WireBankKey(CartridgeBank::ModePlan(Mode::Read))][&LayerIndex::new(3)][0];
    let col_off_gate = (l3_entry.w_gate[0][2] as f64) * (-3.0);
    assert!(
        col_off_gate <= -8.0,
        "antipodal collinear off-gate {col_off_gate} must remain reverse-biased <= -8.0"
    );
}
