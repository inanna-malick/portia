use super::{allocated_stance_entry, selected_obligations};
use crate::{
    cartridge_compile::{
        category_v2::{
            stance_capture::{StanceCaptureInput, StanceFiles},
            CategoryCompileOptions, CategorySlotObligationSpec,
        },
        MountTarget,
    },
    ir::{
        lowered_plan::{
            CircuitDomainSpec, CircuitPlacementKind, LoweredCircuitPlan, StaticPlacementMode,
            CIRCUIT_PLAN_V2_SCHEMA_VERSION,
        },
        regalloc::allocate_neural_registers,
        Circuit, Locus,
    },
    numerics::sod::ChordalAngleRad,
    wire::CompiledSlotBf16,
};
use half::bf16;
use portia_core::{CartridgeBank, LayerIndex, MountPolicy};
use std::collections::BTreeSet;

fn plan(circuit: Circuit) -> LoweredCircuitPlan {
    LoweredCircuitPlan {
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 4 },
        },
        domain_spec: CircuitDomainSpec::CategoryDiscourse {
            stratum_filter: None,
            require_exact_bf16_zero: false,
        },
        topology: None,
        fitting: None,
        bank_routing: None,
        capture_stages: circuit.capture_plan().unwrap().stages,
        circuit: Some(circuit),
        sidecar_bindings: vec![],
    }
}

fn stance_at(layer: LayerIndex) -> CategorySlotObligationSpec {
    CategorySlotObligationSpec {
        obligation_id: "stance".into(),
        layer_idx: layer.get(),
        contrastive_stance: Some(StanceCaptureInput::CalibrationFiles(StanceFiles {
            fragment_sha256:Default::default(),
            math: "math.json".into(),
            sql: "sql.json".into(),
            coding_guard: None,
        })),
        ..Default::default()
    }
}

#[test]
fn stance_fits_its_named_group_and_zero_pads_the_displaced_pair() {
    let layer = LayerIndex::new(2);
    let target = vec![1., 0., 0.];
    let angle = ChordalAngleRad::new(0.06);
    let circuit = Locus::new()
        .rotates_to(layer, vec![0., 1., 0.], ChordalAngleRad::new(0.08))
        .named("fisher")
        .and(
            Locus::new()
                .rotates_to(layer, target.clone(), angle)
                .named("stance"),
        );
    let allocation = allocate_neural_registers(&circuit, 4).unwrap();
    let plan = plan(circuit);
    let options = CategoryCompileOptions {
        slot_obligations: vec![stance_at(layer)],
        ..Default::default()
    };
    let [fisher, stance] = allocation.coalesced_groups.as_slice() else {
        panic!("distinct loci must reserve distinct physical groups");
    };
    assert_eq!((fisher.rel_slot_lo, fisher.rel_slot_hi), (0, 2));
    assert_eq!((stance.rel_slot_lo, stance.rel_slot_hi), (2, 4));
    let ids = BTreeSet::from([stance.group_id]);
    let selected = selected_obligations(&plan, &options, &allocation, &ids).unwrap();
    let [(group_id, ob)] = selected.as_slice() else {
        panic!("only the requested stance group should be native");
    };
    assert_eq!(*group_id, stance.group_id);
    assert_eq!(ob.obligation_id, "stance");
    assert_eq!(ob.declared_target_dir, target);
    assert_eq!(ob.write_scale, angle.radians());

    let slot = CompiledSlotBf16 {
        slot_offset: 0,
        w_gate: [1., -2., 3.].map(bf16::from_f32).to_vec(),
        w_up: [4., 5., -6.].map(bf16::from_f32).to_vec(),
        w_down: [7., -8., 9.].map(bf16::from_f32).to_vec(),
    };
    let entry = allocated_stance_entry(slot, stance, 64).unwrap();
    assert_eq!((entry.slot_lo, entry.slot_hi), (66, 68));
    assert_eq!(entry.w_gate, [[1., -2., 3.], [0.; 3]]);
    assert_eq!(entry.w_up, [[4., 5., -6.], [0.; 3]]);
    assert_eq!(entry.w_down, [[7., 0.], [-8., 0.], [9., 0.]]);

    for wrong_id in [fisher.group_id, allocation.coalesced_groups.len()] {
        assert!(
            selected_obligations(&plan, &options, &allocation, &BTreeSet::from([wrong_id]))
                .is_err()
        );
    }
    let declared = &options.slot_obligations[0];
    let wrong_name = CategorySlotObligationSpec {
        obligation_id: "unbound".into(),
        ..declared.clone()
    };
    let wrong_layer = CategorySlotObligationSpec {
        layer_idx: layer.get() + 1,
        ..declared.clone()
    };
    let wrong_mount = CategorySlotObligationSpec {
        mount: Some(MountTarget::resolved(MountPolicy::DynamicBank(
            CartridgeBank::ThinkingStance,
        ))),
        ..declared.clone()
    };
    for obligations in [
        vec![wrong_name],
        vec![wrong_layer],
        vec![wrong_mount],
        vec![declared.clone(), declared.clone()],
    ] {
        let invalid = CategoryCompileOptions {
            slot_obligations: obligations,
            ..options.clone()
        };
        assert!(selected_obligations(&plan, &invalid, &allocation, &ids).is_err());
    }
}

#[test]
fn stance_cannot_claim_a_coalesced_fisher_group() {
    let locus = Locus::new();
    let layer = LayerIndex::new(2);
    let angle = ChordalAngleRad::new(0.06);
    let circuit = locus
        .rotates_to(layer, vec![1., 0., 0.], angle)
        .named("stance")
        .and(
            locus
                .rotates_to(layer, vec![0., 1., 0.], angle)
                .named("fisher"),
        );
    let allocation = allocate_neural_registers(&circuit, 4).unwrap();
    let [shared] = allocation.coalesced_groups.as_slice() else {
        panic!("both rotations share the same locus, layer and mount");
    };
    let options = CategoryCompileOptions {
        slot_obligations: vec![stance_at(layer)],
        ..Default::default()
    };
    assert!(selected_obligations(
        &plan(circuit),
        &options,
        &allocation,
        &BTreeSet::from([shared.group_id])
    )
    .is_err());
}

#[test]
fn stock_stance_capture_rejects_a_receiver_after_a_fisher_predecessor() {
    let angle = ChordalAngleRad::new(0.06);
    let layer = LayerIndex::new(2);
    let circuit = Locus::new()
        .rotates_to(LayerIndex::new(1), vec![0., 1.], angle)
        .named("fisher")
        .then(
            Locus::new()
                .rotates_to(layer, vec![1., 0.], angle)
                .named("stance"),
        );
    let allocation = allocate_neural_registers(&circuit, 4).unwrap();
    let [fisher, stance] = allocation.coalesced_groups.as_slice() else {
        panic!("expected two causally ordered groups")
    };
    assert_eq!(stance.predecessor_groups, BTreeSet::from([fisher.group_id]));
    let options = CategoryCompileOptions {
        slot_obligations: vec![stance_at(layer)],
        ..Default::default()
    };
    let error = selected_obligations(
        &plan(circuit),
        &options,
        &allocation,
        &BTreeSet::from([stance.group_id]),
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("cannot attest predecessor-mounted arms"),
        "{error:#}"
    );
}

#[test]
fn measured_stance_binds_the_installed_fit_to_its_guards_and_allocated_pair() -> anyhow::Result<()>
{
    use crate::{
        cartridge_compile::{
            category_v2::{realize_native_groups, CategoryV2CompileInputSpec, PlanInput},
            gpu_fit::{
                prepare_fit, EvidenceFold, EvidenceRole, EvidenceRow, FitEvidence, FitProgram,
                FitSource,
            },
        },
        discovery::epistemic::stance::{tests::fixture, StanceDomain, StanceGuardOutcomes},
        ir::{lowered_plan::bind_and_verify_activation_sidecar, PlanTopologyWitness},
        numerics::activation_sidecar::write_f64_row_matrices_sidecar,
        wire::fitting::CompilationMode,
    };
    use portia_arch::{
        model_identity::compute_snapshot_compatibility_key, wire::deployment::InstalledSubstrate,
    };
    use portia_core::{ComputeDtype, LayerAttentionKind, QueryLayout, RmsNormWeightConvention};
    use safetensors::{
        tensor::{serialize_to_file, TensorView},
        Dtype,
    };
    use std::fs;

    let tmp = tempfile::tempdir()?;
    let checkpoint = tmp.path().join("checkpoint");
    fs::create_dir(&checkpoint)?;
    fs::write(
        checkpoint.join("config.json"),
        br#"{"model_type":"qwen3","intermediate_size":64}"#,
    )?;
    fs::write(checkpoint.join("tokenizer.json"), b"{}")?;
    serialize_to_file(
        [("fixture", TensorView::new(Dtype::BF16, vec![1], &[0, 0])?)],
        None,
        &checkpoint.join("model.safetensors"),
    )?;
    let installed = InstalledSubstrate::read(&checkpoint)?;
    let family = "Qwen/Qwen3-0.6B-Base";
    let topology = PlanTopologyWitness {
        compatibility: compute_snapshot_compatibility_key(
            &checkpoint,
            Some(family),
            ComputeDtype::Bfloat16,
            None,
        )?,
        rmsnorm_convention: RmsNormWeightConvention::DirectWeight,
        query_layout: QueryLayout::Plain,
        layer_attention_kinds: vec![LayerAttentionKind::FullGqa; 3],
        tie_word_embeddings: false,
        passthrough_rotary_dim: 0,
    };

    let (contrast, mut matrices) = fixture(16);
    let layer = LayerIndex::new(contrast.layer_idx);
    let target = contrast
        .fit(&matrices, &contrast.checkpoint_revision, layer.get())?
        .direction;
    let basis = |index: usize| {
        let mut row = vec![0.; 16];
        row[index] = 20.;
        row
    };
    let fisher_observations = vec![basis(0), basis(3)];
    matrices.insert(format!("activations.{layer}"), fisher_observations.clone());
    matrices.insert(format!("residuals.{layer}"), fisher_observations);
    matrices.insert("negative_activations".into(), vec![basis(3)]);
    matrices.insert("geometry.norm_weight".into(), vec![vec![1.; 16]]);
    let sidecar = tmp.path().join("captures.safetensors");
    write_f64_row_matrices_sidecar(
        &sidecar,
        &matrices
            .iter()
            .map(|(k, v)| (k.clone(), v.as_slice()))
            .collect(),
    )?;
    let (binding, _) = bind_and_verify_activation_sidecar(&sidecar, None, None)?;
    let evidence = FitEvidence {
        installed_substrate_sha256: Some(installed.sha256),
        stages: [(
            "fisher".into(),
            [EvidenceRole::Positive, EvidenceRole::Negative]
                .into_iter()
                .enumerate()
                .map(|(row, role)| EvidenceRow {
                    world_id: format!("fisher-world-{row}"),
                    pack: "fisher-fixture".into(),
                    fold: EvidenceFold::Fit,
                    role,
                    row,
                })
                .collect(),
        )]
        .into(),
        ..Default::default()
    };
    let options = CategoryCompileOptions {
        model_family: Some(family.into()),
        checkpoint_revision: Some(contrast.checkpoint_revision.clone()),
        base_intermediate_size: Some(installed.base_intermediate_size),
        widened_slots: Some(4),
        activations_safetensors: Some("captures.safetensors".into()),
        slot_obligations: vec![CategorySlotObligationSpec {
            obligation_id: "stance".into(),
            layer_idx: layer.get(),
            contrastive_stance: Some(StanceCaptureInput::Bound(contrast)),
            require_exact_bf16_zero: Some(true),
            ..Default::default()
        }],
        fit_evidence: evidence,
        ..Default::default()
    };
    let input = tmp.path().join("input.json");
    let prepare = |stance_direction: Vec<f64>| -> anyhow::Result<_> {
        let angle = ChordalAngleRad::new(0.06);
        let mut declared = plan(
            Locus::new()
                .rotates_to(layer, basis(1), angle)
                .named("fisher")
                .and(
                    Locus::new()
                        .rotates_to(layer, stance_direction, angle)
                        .named("stance"),
                ),
        );
        declared.topology = Some(topology.clone());
        declared.fitting = Some(FitProgram {
            required_packs: BTreeSet::from(["fisher-fixture".into()]),
            ..Default::default()
        });
        declared.sidecar_bindings = vec![binding.clone()];
        let submitted = CategoryV2CompileInputSpec {
            options: options.clone(),
            plan: PlanInput::Inline(declared),
        };
        fs::write(&input, serde_json::to_vec(&submitted)?)?;
        let submitted: CategoryV2CompileInputSpec = serde_json::from_slice(&fs::read(&input)?)?;
        prepare_fit(
            &FitSource {
                input: &input,
                plan: submitted.plan.lowered(),
                evidence: &submitted.options.fit_evidence,
                checkpoint_revision: submitted.options.checkpoint_revision.as_deref().unwrap(),
                base_intermediate_size: installed.base_intermediate_size,
                widened_slots: 4,
                placement: None,
                obligations: &[],
                scoped_gates: Default::default(),
            },
            CompilationMode::WindTunnelRapid,
            tmp.path(),
        )
    };
    let mut fitted = prepare(target)?;
    let groups = BTreeSet::from([1]);
    let realized = realize_native_groups(&input, &fitted, &groups, &checkpoint)?;
    assert_eq!(realized.realized_groups, groups);
    assert!(realized.exact_bf16_zero_verified);
    assert!(realized
        .dev_neg_max_gate_bf16
        .is_some_and(|gate| gate < -8.5));
    assert_eq!(realized.dev_neg_exact_zero_fraction, Some(1.));
    assert_eq!(realized.annotations["dev_neg_rows_checked"], 2);
    assert_eq!(
        realized.scaffold_guard_outcomes["stance"],
        [StanceDomain::Math, StanceDomain::Sql]
            .map(|d| (
                d,
                StanceGuardOutcomes {
                    rescued: 1,
                    unchanged_pass: 1,
                    ..Default::default()
                }
            ))
            .into()
    );
    let [entry] = realized.manifest.permanent_static[&layer].as_slice() else {
        panic!("expected one paired stance entry")
    };
    assert_eq!((entry.slot_lo, entry.slot_hi), (66, 68));
    assert!(entry.w_gate[0].iter().any(|&x| x != 0.));
    assert!(entry.w_gate[1]
        .iter()
        .chain(&entry.w_up[1])
        .all(|&x| x == 0.));
    assert!(entry.w_down.iter().all(|row| row[1] == 0.));

    fitted.request.capture.logical_sha256 = "0".repeat(64);
    let forged = realize_native_groups(&input, &fitted, &groups, &checkpoint).unwrap_err();
    assert!(
        forged.to_string().contains("sidecar bindings differ"),
        "{forged:#}"
    );
    let wrong_target = prepare(basis(0))?;
    let mismatch = realize_native_groups(&input, &wrong_target, &groups, &checkpoint).unwrap_err();
    assert!(
        mismatch
            .to_string()
            .contains("readout conflicts with the direction"),
        "{mismatch:#}"
    );
    Ok(())
}
