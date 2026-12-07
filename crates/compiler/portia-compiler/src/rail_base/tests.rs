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
