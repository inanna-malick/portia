mod entry;

use super::{allocated_stance_pair_entry, selected_obligations};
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
            fragment_sha256: Default::default(),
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

    let radial = CompiledSlotBf16 {
        slot_offset: 0,
        w_gate: [1., -2., 3.].map(bf16::from_f32).to_vec(),
        w_up: [4., 5., -6.].map(bf16::from_f32).to_vec(),
        w_down: [-0.5, 0., 0.].map(bf16::from_f32).to_vec(),
    };
    let tangential = CompiledSlotBf16 {
        slot_offset: 1,
        w_gate: [1., -2., 3.].map(bf16::from_f32).to_vec(),
        w_up: [4., 5., -6.].map(bf16::from_f32).to_vec(),
        w_down: [0., 7., -8.].map(bf16::from_f32).to_vec(),
    };
    let entry = allocated_stance_pair_entry(radial, tangential, stance, 64).unwrap();
    assert_eq!((entry.slot_lo, entry.slot_hi), (66, 68));
    assert_eq!(entry.w_gate, [[1., -2., 3.], [1., -2., 3.]]);
    assert_eq!(entry.w_up, [[4., 5., -6.], [4., 5., -6.]]);
    assert_eq!(entry.w_down, [[-0.5, 0.], [0., 7.], [0., -8.]]);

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
    mixed_stance(false)
}

#[test]
fn registered_thinking_entry_realizes_an_audited_banked_slot_and_rejects_fragment_substitution(
) -> anyhow::Result<()> {
    mixed_stance(true)
}

fn mixed_stance(routed: bool) -> anyhow::Result<()> {
    use crate::{
        cartridge_compile::{
            category_v2::{realize_native_groups, CategoryV2CompileInputSpec, NativeControlArtifact, NativeRealization, PlanInput},
            gpu_fit::{
                prepare_fit_with_native, EvidenceFold, EvidenceRole, EvidenceRow, FitEvidence,
                FitProgram, FitSource,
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
        serde_json::to_vec(&serde_json::json!({
            "model_type": "qwen3",
            "hidden_size": 16,
            "intermediate_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 16,
            "tie_word_embeddings": false
        }))?,
    )?;
    entry::install_tokenizer(&checkpoint)?;
    let embed_bytes = vec![0u8; 16 * 16 * 2];
    let mut lm_bytes = Vec::with_capacity(16 * 16 * 2);
    for r in 0..16usize {
        for c in 0..16usize {
            let v = if c == 8 + (r % 8) { 4.0_f32 } else { 0.0_f32 };
            lm_bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
    }
    let norm_bytes: Vec<u8> = (0..16)
        .flat_map(|_| bf16::from_f32(1.0).to_le_bytes())
        .collect();
    serialize_to_file(
        [
            ("model.embed_tokens.weight", TensorView::new(Dtype::BF16, vec![16, 16], &embed_bytes)?),
            ("lm_head.weight", TensorView::new(Dtype::BF16, vec![16, 16], &lm_bytes)?),
            ("model.norm.weight", TensorView::new(Dtype::BF16, vec![16], &norm_bytes)?),
        ],
        None,
        &checkpoint.join("model.safetensors"),
    )?;
    let installed = InstalledSubstrate::read(&checkpoint)?;
    let family = if routed {
        "Qwen/Qwen3-0.6B"
    } else {
        "Qwen/Qwen3-0.6B-Base"
    };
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
    let mut evidence = FitEvidence {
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
    use crate::ir::HostSpan;
    use portia_core::domain::epistemic::CognitiveHabit;
    let habit = CognitiveHabit::IsolateDistractors;
    let short = CognitiveHabit::PRECOMMITMENT
        .iter()
        .find(|(h, _)| *h == habit)
        .unwrap()
        .1;
    let stance_key = if routed {
        format!("thinking_entry/{short}")
    } else {
        "stance".into()
    };
    let angle = ChordalAngleRad::new(0.06);
    let circuit = |direction| {
        let fisher = Locus::new()
            .rotates_to(layer, basis(1), angle)
            .named("fisher");
        let stance = Locus::new().rotates_to(layer, direction, angle);
        if routed {
            fisher
                .and(stance.named(short).scoped("thinking_entry"))
                .mounted_on(HostSpan::new(MountPolicy::DynamicBank(
                    CartridgeBank::ThinkingStance,
                )))
        } else {
            fisher.and(stance.named("stance"))
        }
    };
    let mut slot_obligations = Vec::new();
    let sources = routed
        .then(|| {
            let registration_dir = tmp.path().join("original-capture");
            fs::create_dir(&registration_dir)?;
            entry::registration(
                &registration_dir,
                &checkpoint,
                &contrast.checkpoint_revision,
                layer.get(),
            )
        })
        .transpose()?;
    if let Some(sources) = &sources {
        crate::cartridge_compile::category_v2::stance_capture::precommitment::attach(
            &sources.registration,
            tmp.path(),
            &circuit(Vec::new()),
            &contrast.checkpoint_revision,
            &mut evidence,
            &mut slot_obligations,
        )?;
        matrices.insert(
            "semantic_history_sha256".into(),
            vec![evidence.semantic_binding()?.unwrap()],
        );
        for key in contrast.tensor_keys() {
            matrices.remove(&key);
        }
    } else {
        slot_obligations.push(CategorySlotObligationSpec {
            obligation_id: stance_key.clone(),
            layer_idx: layer.get(),
            contrastive_stance: Some(StanceCaptureInput::Bound(contrast.clone())),
            ..Default::default()
        });
    }
    slot_obligations[0].require_exact_bf16_zero = Some(true);
    let sidecar = tmp.path().join("captures.safetensors");
    write_f64_row_matrices_sidecar(
        &sidecar,
        &matrices
            .iter()
            .map(|(k, v)| (k.clone(), v.as_slice()))
            .collect(),
    )?;
    let (binding, _) = bind_and_verify_activation_sidecar(&sidecar, None, None)?;
    let options = CategoryCompileOptions {
        model_family: Some(family.into()),
        checkpoint_revision: Some(contrast.checkpoint_revision.clone()),
        base_intermediate_size: Some(installed.base_intermediate_size),
        widened_slots: Some(4),
        activations_safetensors: Some("captures.safetensors".into()),
        slot_obligations,
        fit_evidence: evidence,
        ..Default::default()
    };
    let input = tmp.path().join("input.json");
    let prepare = |stance_direction: Vec<f64>| -> anyhow::Result<_> {
        let mut declared = plan(circuit(stance_direction));
        if routed {
            use portia_arch::wire::deployment::{BankProtocol, BankRoutingPlan};
            let protocol = BankProtocol::QwenPostThinkDirect;
            let steered_banks = BTreeSet::from([CartridgeBank::ThinkingStance]);
            declared.placement = CircuitPlacementKind::DynamicRuntimeSpan;
            declared.bank_routing = Some(BankRoutingPlan {
                protocol,
                declared_base_passthrough_banks: protocol
                    .reachable_banks()
                    .difference(&steered_banks)
                    .copied()
                    .collect(),
                steered_banks,
            });
        }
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
        let mut submitted: CategoryV2CompileInputSpec = serde_json::from_slice(&fs::read(&input)?)?;
        if let Some(sources) = &sources {
            submitted.options.fit_evidence.stage_replay = Some(sources.predecessor_archive(
                &input,
                &checkpoint,
                &submitted,
                &submitted.options.fit_evidence,
                topology.compatibility.checkpoint_config_sha256(),
            )?);
        }
        prepare_fit_with_native(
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
            &if routed {
                BTreeSet::from([stance_key.clone()])
            } else {
                BTreeSet::new()
            },
            None,
        )
    };
    let mut fitted = prepare(if routed { Vec::new() } else { target })?;
    assert!(fitted.request.stages.iter().any(|s| s.key == "fisher"));
    if routed {
        assert!(fitted.native_groups.contains(&1));
    }
    let groups = BTreeSet::from([1]);
    let realized = realize_native_groups(&input, &fitted, &groups, &checkpoint)?;
    realized.verify_installed()?;
    let changed = |edit: fn(&mut NativeRealization)| {
        let mut copy = realized.clone();
        edit(&mut copy);
        assert!(copy.verify_installed().is_err());
    };
    changed(|copy| copy.manifest.bisimulation_receipt.as_mut().unwrap().positive_rows_checked += 1);
    changed(|copy| copy.realized_groups.clear());
    changed(|copy| copy.source_sha256.clear());
    changed(|copy| copy.scaffold_guard_outcomes.clear());
    changed(|copy| copy.annotations.clear());
    changed(|copy| copy.controls.push(NativeControlArtifact::new(
        "unmeasured.json", serde_json::Value::Null,
    )));
    assert_eq!(realized.realized_groups, groups);
    assert!(realized.exact_bf16_zero_verified);
    assert!(realized
        .dev_neg_max_gate_bf16
        .is_some_and(|gate| gate < -8.5));
    assert_eq!(realized.dev_neg_exact_zero_fraction, Some(1.));
    assert_eq!(realized.annotations["dev_neg_rows_checked"], if routed { 10 } else { 2 });
    assert_eq!(
        realized.scaffold_guard_outcomes[&stance_key],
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
    let layers = if routed {
        assert!(realized.manifest.permanent_static.is_empty());
        assert_eq!(realized.realized_groups, fitted.native_groups);
        &realized.manifest.banks[&CartridgeBank::ThinkingStance.into()]
    } else {
        &realized.manifest.permanent_static
    };
    let [entry] = layers[&layer].as_slice() else {
        panic!("expected one paired stance entry")
    };
    assert_eq!((entry.slot_lo, entry.slot_hi), (66, 68));
    assert!(entry.w_gate[0].iter().any(|&x| x != 0.));
    assert_eq!(entry.w_gate[0], entry.w_gate[1]);
    assert_eq!(entry.w_up[0], entry.w_up[1]);
    assert!(entry.w_down.iter().any(|row| row[0] != 0.));
    assert!(entry.w_down.iter().any(|row| row[1] != 0.));

    if routed {
        let request = tmp.path().join("request.json");
        let response = tmp.path().join("response.json");
        fs::write(&request, serde_json::to_vec(&fitted.request)?)?;
        let output = std::process::Command::new(
            std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into()),
        )
        .env(
            "PYTHONPATH",
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts"),
        )
        .env("OMP_NUM_THREADS", "1")
        .args([
            "-m",
            "mech_interp.circuit_gpu_fitter",
            "--device",
            "cpu",
            "--request",
        ])
        .arg(&request)
        .arg("--response")
        .arg(&response)
        .output()?;
        anyhow::ensure!(
            output.status.success(),
            "CPU Fisher fit failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let mixed = crate::cartridge_compile::gpu_fit::realize_fitted_coefficients(
            &fitted,
            Some((&request, &response)),
            Some(&checkpoint),
            Some(&realized),
        )?;
        let mut ranges = mixed.manifest.banks[&CartridgeBank::ThinkingStance.into()][&layer]
            .iter()
            .map(|e| (e.slot_lo, e.slot_hi))
            .collect::<Vec<_>>();
        ranges.sort_unstable();
        assert_eq!(ranges, [(64, 66), (66, 68)]);
        assert!(mixed.numerical_files().is_some());
        for kept in [
            BTreeSet::from([0]),
            BTreeSet::from([1]),
            BTreeSet::from([0, 1]),
        ] {
            let projected = crate::lowering::project_stage_manifest(
                &mixed.manifest,
                &fitted.allocation,
                &kept,
            )?
            .unwrap();
            let expected = mixed.manifest.banks[&CartridgeBank::ThinkingStance.into()][&layer]
                .iter()
                .filter(|entry| {
                    kept.contains(&((entry.slot_lo - fitted.base_intermediate_size) / 2))
                })
                .cloned()
                .collect::<Vec<_>>();
            assert_eq!(
                projected.banks[&CartridgeBank::ThinkingStance.into()][&layer],
                expected
            );
            if kept.len() == 2 {
                assert_eq!(
                    projected.physical_executable_sha256()?,
                    mixed.manifest.physical_executable_sha256()?
                );
            }
        }
        // With the multi-token thinking opener, earlier tokens see both fitted groups.
        // Publishing therefore needs a distinct observation under this combined executable.
        let missing = fitted
            .stage_replay
            .as_ref()
            .unwrap()
            .measure(
                &fitted.circuit,
                &fitted.allocation,
                &mixed.manifest,
                &fitted.stage_directory,
                &fitted.request.plan_sha256,
                topology.compatibility.checkpoint_config_sha256(),
            )
            .unwrap_err();
        assert!(
            missing.to_string().contains("wrong counterfactual replay"),
            "{missing}"
        );
        let pristine = fitted.stage_replay.take().unwrap();
        let mut stale = pristine.clone();
        let stale_digest = crate::lowering::project_stage_manifest(
            &mixed.manifest,
            &fitted.allocation,
            &BTreeSet::from([1]),
        )?
        .unwrap()
        .physical_executable_sha256()?;
        for stage in &mut stale.stages {
            let mut arm = stage.predecessor.clone();
            arm.executable_sha256 = Some(stale_digest.clone());
            stage.deployed = Some(arm);
        }
        let stale = stale
            .measure(
                &fitted.circuit,
                &fitted.allocation,
                &mixed.manifest,
                &fitted.stage_directory,
                &fitted.request.plan_sha256,
                topology.compatibility.checkpoint_config_sha256(),
            )
            .unwrap_err();
        assert!(stale.to_string().contains("different staged executable"), "{stale}");
        for (alter_axis, expected) in [
            (false, "source tensors differ from the observed precursor"),
            (
                true,
                "stage direction differs from registered stance calibration",
            ),
        ] {
            fitted.stage_replay = Some(entry::altered_archive(&pristine, tmp.path(), alter_axis)?);
            let error = realize_native_groups(&input, &fitted, &groups, &checkpoint).unwrap_err();
            assert!(format!("{error:#}").contains(expected), "{error:#}");
        }
        fitted.stage_replay = Some(pristine);
        use sha2::Digest;
        let original_dir = tmp.path().join("original-capture");
        let bytes = fs::read(original_dir.join("Math.json"))?;
        let path = tmp.path().join("stance-fragments").join(format!("{:x}", sha2::Sha256::digest(&bytes))).join("fragment.json");
        fs::rename(original_dir, tmp.path().join("offline-original"))?;
        // Move the entire packaged registration to a second root, with the original
        // sidecars absent. The normal fit reader must recover the same direction and SHA.
        let moved = tempfile::tempdir()?;
        let packaged = tmp.path().join("stance-fragments");
        let detached = moved.path().join("stance-fragments");
        let stance = options.slot_obligations.iter().find_map(|o| o.contrastive_stance.as_ref()).unwrap();
        let (_, expected) = stance.resolve(tmp.path(), &matrices, &contrast.checkpoint_revision, layer.get(), Some(habit))?;
        fs::rename(&packaged,&detached)?;
        assert_eq!(stance.resolve(moved.path(), &matrices, &contrast.checkpoint_revision, layer.get(), Some(habit))?.1, expected);
        fs::rename(detached,packaged)?;
        realize_native_groups(&input, &fitted, &groups, &checkpoint)?;
        assert!(fitted.check_output(&path, Some(&checkpoint), &[]).is_err());
        let source = fs::read(&path)?;
        let mut changed = source.clone();
        changed.push(b' ');
        fs::write(&path, changed)?;
        let forged = realize_native_groups(&input, &fitted, &groups, &checkpoint).unwrap_err();
        assert!(
            format!("{forged:#}").contains("fragment changed"),
            "{forged:#}"
        );
        fs::write(&path, source)?;
    }
    fitted.request.capture.logical_sha256 = "0".repeat(64);
    let forged = realize_native_groups(&input, &fitted, &groups, &checkpoint).unwrap_err();
    assert!(
        forged.to_string().contains("sidecar bindings differ"),
        "{forged:#}"
    );
    let mismatch = match prepare(basis(0)) {
        Ok(wrong) => realize_native_groups(&input, &wrong, &groups, &checkpoint).unwrap_err(),
        Err(error) => error,
    };
    assert!(
        mismatch.to_string().contains(if routed {
            "inconsistent measured target"
        } else {
            "readout conflicts with the direction"
        }),
        "{mismatch:#}"
    );
    Ok(())
}
