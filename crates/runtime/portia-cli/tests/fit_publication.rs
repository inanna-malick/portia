//! Bounded deterministic test of Rust lowering, the actual CPU numerical process, and Rust publication.
use portia_compiler::cartridge_compile::gpu_fit::{
    EvidenceFold, EvidenceRole, EvidenceRow, FitEvidence, FitProgram,
};
use portia_compiler::ir::{
    CircuitDomainSpec, CircuitPlacementKind, Locus, LoweredCircuitPlan, Organ, PlanTopologyWitness,
    StaticPlacementMode,
};
use portia_compiler::numerics::sod::ChordalAngleRad;
use portia_compiler::wire::fitting::{CompilationMode, FitDisposition};
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_core::{
    CheckpointCompatibilityKey, ComputeDtype, LayerAttentionKind, LayerIndex, QueryLayout,
    RmsNormWeightConvention,
};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    process::Command,
};

fn capture(dir: &Path, n: usize, with_missing: bool) -> anyhow::Result<std::path::PathBuf> {
    let mut x = Vec::new();
    let mut residuals = Vec::new();
    let mut rows = Vec::new();
    for i in 0..2 * n {
        let fold = if i < n {
            EvidenceFold::Fit
        } else {
            EvidenceFold::Guard
        };
        let id = format!("world-{i}");
        for role in [EvidenceRole::Positive, EvidenceRole::Negative] {
            let h = match role {
                EvidenceRole::Positive => vec![20., 0., 0., 0.],
                _ => vec![-64., 0., 0., 0.],
            };
            rows.push(EvidenceRow {
                world_id: id.clone(),
                pack: "numeric".into(),
                row: x.len(),
                fold,
                role,
            });
            x.push(h);
            residuals.push(vec![0., 1., 0., 0.]);
        }
    }
    let sidecar = dir.join("capture.safetensors");
    portia_compiler::write_f64_row_matrices_sidecar(
        &sidecar,
        &BTreeMap::from([
            ("activations.0".into(), x.as_slice()),
            ("residuals.0".into(), residuals.as_slice()),
        ]),
    )?;
    let (mut binding, _) =
        portia_compiler::ir::bind_and_verify_activation_sidecar(&sidecar, None, None)?;
    binding.sidecar_rel_path = "capture.safetensors".into();
    let leaf = |label: &str| {
        Locus::new()
            .drives(Organ::ResidualRotation {
                layer: LayerIndex::new(0),
                target_dir: vec![0., 0., 1., 0.],
                angle: ChordalAngleRad::try_new(0.07).unwrap(),
            })
            .named(label)
    };
    let circuit = if with_missing {
        leaf("observed").and(leaf("unobserved"))
    } else {
        leaf("observed")
    };
    let plan = LoweredCircuitPlan {
        schema_version: portia_compiler::ir::CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
        fitting: Some(FitProgram {
            required_packs: BTreeSet::from(["numeric".into()]),
            ..Default::default()
        }),
        bank_routing: None,
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 4 },
        },
        topology: Some(PlanTopologyWitness {
            compatibility: CheckpointCompatibilityKey::new(
                "Qwen/Qwen3.5-0.8B-Base",
                &"1".repeat(64),
                &"2".repeat(64),
                ComputeDtype::Bfloat16,
                None,
            )?,
            rmsnorm_convention: RmsNormWeightConvention::OnePlusOffset,
            query_layout: QueryLayout::InterleavedOutputGate,
            layer_attention_kinds: vec![LayerAttentionKind::GatedDeltaNet],
            tie_word_embeddings: true,
            passthrough_rotary_dim: 0,
        }),
        domain_spec: CircuitDomainSpec::DomainIndependent,
        capture_stages: vec![],
        sidecar_bindings: vec![binding],
        circuit: Some(circuit),
    };
    let path = dir.join("capture.json");
    let evidence = FitEvidence {
        stages: BTreeMap::from([("observed".into(), rows)]),
        ..Default::default()
    };
    std::fs::write(
        &path,
        serde_json::to_vec(
            &json!({"lowered_circuit_plan_v2":plan,"fit_evidence":evidence,
        "base_intermediate_size":8,"checkpoint_revision":"tiny-cpu","activations_safetensors":"capture.safetensors"}),
        )?,
    )?;
    Ok(path)
}
fn compile(src: &Path, out: &Path, mode: &str, opts: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_portia-cli"))
        .args(["compile", "--input-json"])
        .arg(src)
        .arg("--out-json")
        .arg(out)
        .args(["--compilation-mode", mode, "--fit-device", "cpu"])
        .args(opts)
        .env("OMP_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1")
        .output()
        .unwrap()
}

#[test]
fn sparse_dml_is_rejected_before_worker_geometry_and_direct_request_issuance() -> anyhow::Result<()>
{
    use portia_compiler::ir::HostSpan;
    use portia_compiler::lowering::{CaptureBankSpan, CaptureHistory, online::SubstrateMount};
    use portia_core::{CartridgeBank, Mode};
    use std::fs;

    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let input = capture(dir, 2, false)?;
    let mut source: serde_json::Value = serde_json::from_slice(&fs::read(&input)?)?;
    let mut plan: LoweredCircuitPlan =
        serde_json::from_value(source["lowered_circuit_plan_v2"].clone())?;
    let bank = CartridgeBank::ModePayload(Mode::Write);
    let leaf = "payload_write_opener_76";
    plan.circuit = Some(
        Locus::new()
            .rotates_to(0.into(), vec![0., 0., 1., 0.], ChordalAngleRad::new(0.07))
            .named(leaf)
            .mounted_on(HostSpan::dynamic_bank(bank))
            .scoped("write"),
    );
    plan.placement = CircuitPlacementKind::DynamicRuntimeSpan;
    source["lowered_circuit_plan_v2"] = serde_json::to_value(plan)?;
    source["widened_slots"] = json!(4);
    let mut evidence = FitEvidence::default();
    for (i, (world, fold, token)) in [
        ("f1", EvidenceFold::Fit, 1),
        ("f1", EvidenceFold::Fit, 1),
        ("f2", EvidenceFold::Fit, 2),
        ("g1", EvidenceFold::Guard, 3),
    ]
    .into_iter()
    .enumerate()
    {
        let tape = CaptureHistory {
            world_id: world.into(),
            pack: "numeric".into(),
            fold,
            role: EvidenceRole::Positive,
            spans: vec![CaptureBankSpan {
                requested_bank: bank,
                bank: CartridgeBank::Base,
                token_ids: vec![token],
            }],
            intervention: None,
        };
        evidence
            .stages
            .entry(leaf.into())
            .or_default()
            .push(EvidenceRow::from_history(i, &tape));
        evidence
            .physical_histories
            .rows
            .entry(leaf.into())
            .or_default()
            .push(Some(i));
        evidence.physical_histories.tapes.push(tape);
    }
    // Make the online route's installed-substrate and fitter lookup inputs
    // distinguishable from the failure that must win at DML admission.
    let installed = dir.join("installed");
    fs::create_dir(&installed)?;
    fs::write(
        installed.join("config.json"),
        r#"{"model_type":"qwen3","intermediate_size":8,"hidden_size":4}"#,
    )?;
    fs::write(
        installed.join("tokenizer.json"),
        r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#,
    )?;
    fs::copy(
        dir.join("capture.safetensors"),
        installed.join("model.safetensors"),
    )?;
    let substrate = SubstrateMount::read(&installed)?;
    evidence.installed_substrate_sha256 = Some(substrate.sha256().into());
    source["fit_evidence"] = serde_json::to_value(evidence)?;
    fs::write(&input, serde_json::to_vec(&source)?)?;

    for direct in [false, true] {
        let out = dir.join(if direct {
            "request.json"
        } else {
            "manifest.json"
        });
        let mut command = Command::new(env!("CARGO_BIN_EXE_portia-cli"));
        command
            .args([
                "compile",
                "--compilation-mode",
                "release-sealed",
                "--input-json",
            ])
            .arg(&input)
            .arg("--out-json")
            .arg(&out)
            .arg("--installed-checkpoint")
            .arg(&installed)
            .env("PORTIA_SCRIPTS_DIR", dir.join("must-not-discover-fitter"));
        if direct {
            command.arg("--emit-fit-request");
        }
        let output = command.output()?;
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{stderr}");
        for witness in [
            "write/payload_write_opener_76",
            "insufficient DML opener support",
            "fit_histories: 2",
            "fit_worlds: 2",
            "guard_histories: 1",
            "guard_worlds: 1",
        ] {
            assert!(stderr.contains(witness), "{stderr}");
        }
        assert!(!out.exists());
    }
    Ok(())
}

#[test]
fn true_cpu_fitter_round_trip_seals_signed_native_residuals_and_rejects_crossed_worlds(
) -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let input = capture(dir, 12, false)?;
    let out = dir.join("manifest.json");
    let scorecard_path = dir.join("sealed-scorecard.json");
    let run = compile(&input, &out, "release-sealed", &["--scorecard-out-json", scorecard_path.to_str().unwrap()]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let manifest = WireCartridgeManifestJson::from_json_str(&std::fs::read_to_string(&out)?)?;
    let transaction = std::fs::read_dir(dir.join("manifest.json.fit"))?.next().unwrap()?.path();
    let request = transaction.join("request.json");
    let response = transaction.join("response.json");
    let fit: serde_json::Value = serde_json::from_slice(&std::fs::read(&response)?)?;
    let coefficients = transaction.join(fit["coefficients"]["path"].as_str().unwrap());
    let alias = dir.join("coefficient-alias.json");
    std::fs::hard_link(&coefficients, &alias)?;
    let original = std::fs::read(&coefficients)?;
    let second = dir.join("second-manifest.json");
    for protected in [&coefficients, &alias] {
        let rejected = compile(&input, &second, "release-sealed", &[
            "--fit-request", request.to_str().unwrap(), "--fit-response", response.to_str().unwrap(),
            "--scorecard-out-json", protected.to_str().unwrap(),
        ]);
        let stderr = String::from_utf8_lossy(&rejected.stderr);
        assert!(!rejected.status.success() && stderr.contains("overwrites measured input"), "{stderr}");
        assert!(!second.exists() && rejected.stdout.is_empty());
        assert_eq!(std::fs::read(&coefficients)?, original);
    }
    for slot in manifest.permanent_static.values().flatten() {
        for coefficient in slot
            .w_gate
            .iter()
            .chain(&slot.w_up)
            .chain(&slot.w_down)
            .flatten()
        {
            assert_eq!(
                coefficient.to_bits() & 0xffff,
                0,
                "unrepresentable installed BF16 coefficient"
            );
        }
    }
    let receipt = manifest.compilation.as_ref().unwrap();
    assert_eq!(receipt.mode, CompilationMode::ReleaseSealed);
    assert_eq!(receipt.worlds().fit.len(), 12);
    assert_eq!(receipt.worlds().guard.len(), 12);
    let bounds = &receipt.measurements["observed"];
    let card: serde_json::Value = serde_json::from_slice(&std::fs::read(scorecard_path)?)?;
    let observed = &card["stages"]["observed"];
    assert_eq!(card["compilation_mode"], "release_sealed");
    assert_eq!(observed["fit_worlds"], 12);
    assert_eq!(observed["guard_worlds"], 12);
    for bound in ["guard_lower_signed_write", "guard_owned_lower_signed_write", "guard_upper_off_l2",
        "guard_uncommanded_upper_off_l2", "guard_max_background_l2", "guard_uncommanded_max_background_l2"] {
        assert_eq!(observed[bound].as_f64(), Some(bounds[bound]));
    }
    assert_eq!(card["bf16_bisimulation"]["bisimulation_holds"], true);
    assert_eq!(card["bf16_bisimulation"]["min_positive_chordal_cosine"].as_f64(),
        manifest.bisimulation_receipt.as_ref().map(|r| r.min_positive_chordal_cosine));
    for role in ["on", "off"] {
        assert_eq!(bounds[&format!("guard_{role}_worlds")], 12.0);
        assert!(
            (bounds[&format!("guard_{role}_order_statistic_nominal_coverage")] - 12.0 / 13.0).abs()
                < 1e-12
        );
    }
    assert!(bounds["guard_lower_signed_write"] > 0.);
    assert!(bounds["guard_upper_off_l2"] <= 0.02);
    assert!(
        manifest
            .bisimulation_receipt
            .as_ref()
            .unwrap()
            .min_positive_chordal_cosine
            > 0.99
    );
    let mut switched: serde_json::Value = serde_json::from_slice(&std::fs::read(&input)?)?;
    switched["fit_evidence"]["stages"]["observed"][24]["world_id"] = json!("world-0");
    std::fs::write(&input, serde_json::to_vec(&switched)?)?;
    let rejected = compile(
        &input,
        &dir.join("invalid.json"),
        "release-sealed",
        &["--emit-fit-request"],
    );
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("crosses physical packs or folds"));
    Ok(())
}

#[test]
fn rapid_keeps_only_inhabited_compiled_stages() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let input = capture(tmp.path(), 2, true)?;
    let out = tmp.path().join("rapid.json");
    let run = compile(&input, &out, "wind-tunnel-rapid", &[]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let manifest = WireCartridgeManifestJson::from_json_str(&std::fs::read_to_string(&out)?)?;
    assert!(matches!(
        manifest.compilation.unwrap().stages["unobserved"],
        FitDisposition::Omitted { .. }
    ));
    assert!(!compile(
        &input,
        &tmp.path().join("forbidden.json"),
        "release-sealed",
        &["--emit-fit-request"]
    )
    .status
    .success());
    Ok(())
}

#[test]
fn missing_semantic_duty_rejects_release_even_with_twelve_worlds_per_fold() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let capture = capture(dir.path(), 12, false)?;
    let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&capture)?)?;
    doc["lowered_circuit_plan_v2"]["fitting"]["required_stages"] = json!(["verified_outliers"]);
    std::fs::write(&capture, serde_json::to_vec(&doc)?)?;
    let result = compile(
        &capture,
        &dir.path().join("request.json"),
        "release-sealed",
        &["--emit-fit-request"],
    );
    assert!(!result.status.success());
    assert!(
        String::from_utf8_lossy(&result.stderr).contains("required release stage"),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    Ok(())
}

#[test]
fn ordinary_compile_defaults_to_sealing_and_protects_capture_files() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let path = capture(root.path(), 2, false)?;
    let invoke = |out: &Path, extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_portia-cli"))
            .args(["compile", "--input-json"])
            .arg(&path)
            .arg("--out-json")
            .arg(out)
            .args(extra)
            .output()
    };
    let incomplete = invoke(&root.path().join("invalid.json"), &["--emit-fit-request"])?;
    assert!(!incomplete.status.success());
    assert!(String::from_utf8_lossy(&incomplete.stderr).contains("twelve distinct"));
    let original = std::fs::read(root.path().join("capture.safetensors"))?;
    let collision = invoke(
        &root.path().join("capture.safetensors"),
        &[
            "--compilation-mode",
            "wind-tunnel-rapid",
            "--emit-fit-request",
        ],
    )?;
    assert!(!collision.status.success());
    assert!(String::from_utf8_lossy(&collision.stderr).contains("overwrites measured input"));
    assert_eq!(
        std::fs::read(root.path().join("capture.safetensors"))?,
        original
    );
    capture(root.path(), 12, false)?;
    let request = root.path().join("request.json");
    let run = invoke(&request, &["--emit-fit-request"])?;
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let data: serde_json::Value = serde_json::from_slice(&std::fs::read(request)?)?;
    assert_eq!(data["compilation_mode"], "release_sealed");
    Ok(())
}

#[test]
fn rapid_rejects_an_archive_that_omits_a_physically_replayable_independent_group(
) -> anyhow::Result<()> {
    use anyhow::Context;
    use portia_compiler::cartridge_compile::category_v2::CategoryV2CompileInputSpec;
    use portia_compiler::cartridge_compile::gpu_fit::{
        FitSelection, FitSource, PhysicalFitHistories, prepare_fit,
    };
    use portia_compiler::lowering::{CaptureBankSpan, CaptureHistory, StageEvidenceArchive};
    use portia_core::CartridgeBank;

    let tmp = tempfile::tempdir()?;
    let path = capture(tmp.path(), 2, true)?;
    let mut source: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    let mut evidence: FitEvidence = serde_json::from_value(source["fit_evidence"].clone())?;
    let logical = evidence.stages["observed"]
        .iter()
        .map(|row| {
            Some(CaptureHistory {
                intervention: None,
                world_id: row.world_id.clone(),
                pack: row.pack.clone(),
                fold: row.fold,
                role: row.role,
                spans: vec![CaptureBankSpan {
                    requested_bank: CartridgeBank::Base,
                    bank: CartridgeBank::Base,
                    token_ids: vec![1, row.row as u32 + 2],
                }],
            })
        })
        .collect();
    evidence.physical_histories =
        PhysicalFitHistories::from_stages(BTreeMap::from([("observed".into(), logical)]));
    source["fit_evidence"] = serde_json::to_value(&evidence)?;
    std::fs::write(&path, serde_json::to_vec(&source)?)?;

    // Use the same capture reader and fit preparation as the CLI to bind the archive.
    let mode = CompilationMode::WindTunnelRapid;
    let spec: CategoryV2CompileInputSpec = serde_json::from_value(source.clone())?;
    let plan = spec.plan.lowered();
    let options = &spec.options;
    let prepared = prepare_fit(
        &FitSource {
            input: &path,
            plan,
            evidence: &options.fit_evidence,
            checkpoint_revision: options
                .checkpoint_revision
                .as_deref()
                .context("fixture revision")?,
            base_intermediate_size: options.base_intermediate_size.context("fixture width")?,
            widened_slots: options.placement_capacity(&plan.placement)?,
            placement: options.placement_measurements.as_ref(),
            obligations: &[],
            scoped_gates: spec.validate_scoped_siblings(&path)?,
        },
        mode,
        tmp.path(),
    )?;
    let unavailable = options.fit_evidence.uninhabited_groups(
        plan.fitting.as_ref().context("fixture fitting program")?,
        &prepared.circuit,
        &prepared.allocation,
        mode,
        &FitSelection::default(),
    )?;
    let mut retained: BTreeSet<_> = (0..prepared.allocation.coalesced_groups.len())
        .filter(|id| !unavailable.contains_key(id))
        .collect();
    let observed = prepared
        .allocation
        .allocated_wires
        .iter()
        .find(|wire| wire.label == "observed")
        .context("fixture observed receiver")?;
    assert!(retained.remove(&observed.coalesce_group_id));

    evidence.stage_replay = Some(StageEvidenceArchive {
        selection: Default::default(),
        fit_batches: Vec::new(),
        frozen_executable_sha256: None,
        retained_groups: Some(retained),
        plan_sha256: prepared.request.plan_sha256.clone(),
        checkpoint_config_sha256: prepared
            .request
            .checkpoint
            .compatibility
            .checkpoint_config_sha256()
            .into(),
        allocation_sha256: prepared.allocation.physical_sha256()?,
        histories: vec![],
        stages: vec![],
    });
    source["fit_evidence"] = serde_json::to_value(evidence)?;
    std::fs::write(&path, serde_json::to_vec(&source)?)?;
    let out = tmp.path().join("candidate.json");
    let run = compile(&path, &out, "wind-tunnel-rapid", &["--emit-fit-request"]);
    assert!(!run.status.success());
    let error = String::from_utf8_lossy(&run.stderr);
    assert!(
        error.contains("differs from the physically inhabited allocation"),
        "{error}"
    );
    assert!(!out.exists());
    Ok(())
}

/// Two antagonistic static writers, measured on the same dense tied BF16 substrate that HF reloads.
#[test]
fn typed_static_writers_flip_both_completed_modes_on_reloaded_hf() -> anyhow::Result<()> {
    use anyhow::{ensure, Context};
    use portia_compiler::model_identity::compute_snapshot_compatibility_key;
    use serde::Deserialize;
    #[derive(Deserialize)]
    struct Score {
        labels: [String; 2],
        abstain_minus_write: f64,
    }
    #[derive(Deserialize)]
    struct Observation {
        direction: Vec<f64>,
        results: [Score; 2],
    }
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let checkpoint = dir.join("models--Qwen--Qwen3.5-0.8B-Base/snapshots/signed");
    let helper = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../scripts/tests/mech_interp/test_compiled_writer_workbench.py");
    let observe = |phase: &str, ckpt: &Path| -> anyhow::Result<Observation> {
        let path = dir.join(format!("{phase}.json"));
        let run =
            Command::new(std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into()))
                .arg(&helper)
                .arg(format!("--{phase}-mode-fixture"))
                .arg(ckpt)
                .arg(&path)
                .env("CUDA_VISIBLE_DEVICES", "")
                .env("OMP_NUM_THREADS", "1")
                .output()?;
        ensure!(
            run.status.success(),
            "HF {phase}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        Ok(serde_json::from_slice(&std::fs::read(path)?)?)
    };
    let stock = observe("prepare", &checkpoint)?;
    let mut stages = BTreeMap::new();
    let mut leaf = |name: &str, positive_row: usize, sign: f64| {
        stages.insert(
            name.to_owned(),
            [0, 1]
                .into_iter()
                .map(|row| EvidenceRow {
                    world_id: "opposed-cursors".into(),
                    pack: "tied-readout".into(),
                    row,
                    fold: EvidenceFold::Fit,
                    role: if row == positive_row {
                        EvidenceRole::Positive
                    } else {
                        EvidenceRole::Negative
                    },
                })
                .collect(),
        );
        Locus::new()
            .drives(Organ::ResidualRotation {
                layer: 0.into(),
                target_dir: stock.direction.iter().map(|x| x * sign).collect(),
                angle: ChordalAngleRad::try_new(4.0_f64.to_radians()).unwrap(),
            })
            .named(name)
    };
    let circuit = leaf("toward_abstain", 0, 1.).and(leaf("toward_write", 1, -1.));
    let config = portia_compiler::QwenCheckpointConfig::from_checkpoint_dir(&checkpoint)?;
    let compatibility = compute_snapshot_compatibility_key(
        &checkpoint,
        Some("Qwen/Qwen3.5-0.8B-Base"),
        ComputeDtype::Bfloat16,
        None,
    )?;
    let sidecar = dir.join("capture.safetensors");
    let (mut binding, _) =
        portia_compiler::ir::bind_and_verify_activation_sidecar(&sidecar, None, None)?;
    binding.sidecar_rel_path = "capture.safetensors".into();
    let plan = LoweredCircuitPlan {
        schema_version: portia_compiler::ir::CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
        fitting: Some(FitProgram {
            required_packs: ["tied-readout".into()].into(),
            ..Default::default()
        }),
        bank_routing: None,
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 4 },
        },
        topology: Some(PlanTopologyWitness::from_checkpoint_config(
            compatibility,
            &config,
        )),
        domain_spec: CircuitDomainSpec::DomainIndependent,
        capture_stages: circuit.capture_plan()?.stages,
        sidecar_bindings: vec![binding],
        circuit: Some(circuit),
    };
    let input = dir.join("input.json");
    let evidence = FitEvidence {
        stages,
        ..Default::default()
    };
    std::fs::write(
        &input,
        serde_json::to_vec(&json!({
            "lowered_circuit_plan_v2": plan, "fit_evidence": evidence,
            "base_intermediate_size": config.base_intermediate_size, "checkpoint_revision": "signed",
            "activations_safetensors": "capture.safetensors",
        }))?,
    )?;
    let manifest = dir.join("candidate.json");
    let run = compile(&input, &manifest, "wind-tunnel-rapid", &[]);
    ensure!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let candidate = WireCartridgeManifestJson::from_json_str(&std::fs::read_to_string(&manifest)?)?;
    let compiled = candidate
        .compilation
        .context("missing typed compilation receipt")?;
    for leaf in ["toward_abstain", "toward_write"] {
        ensure!(
            matches!(
                compiled.stages.get(leaf),
                Some(FitDisposition::Fitted { .. })
            ),
            "missing fitted {leaf}"
        );
    }
    let exported = dir.join("static-hf");
    let run = Command::new(env!("CARGO_BIN_EXE_portia-cli"))
        .args(["export-safetensors", "--checkpoint-dir"])
        .arg(&checkpoint)
        .arg("--cartridge-json")
        .arg(&manifest)
        .arg("--out-dir")
        .arg(&exported)
        .args(["--static-only", "--copy-unmodified-shards"])
        .output()?;
    ensure!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let installed = observe("observe", &exported)?;
    ensure!(
        installed.direction == stock.direction,
        "tied output head changed during widening"
    );
    for (i, before, after, sign) in [(0, "Write", "Hold", 1.), (1, "Hold", "Write", -1.)] {
        let (stock, installed) = (&stock.results[i], &installed.results[i]);
        eprintln!("cursor {i}: stock {before} ({:+.6}), installed {after} ({:+.6})",
            stock.abstain_minus_write, installed.abstain_minus_write);
        assert_eq!(stock.labels, [before; 2]);
        assert_eq!(installed.labels, [after; 2]);
        assert!(sign * stock.abstain_minus_write < 0. && sign * installed.abstain_minus_write > 0.);
    }
    // The second cohort made independent forwards with identical vectors. Its negative
    // cursors have no sibling positive at the same source addresses, so composition on
    // those cursors must remain quiet. It genuinely fails when the other writer fires.
    let mut disjoint: serde_json::Value = serde_json::from_slice(&std::fs::read(&input)?)?;
    let write = disjoint["fit_evidence"]["stages"]["toward_write"]
        .as_array_mut()
        .unwrap();
    for row in write {
        row["row"] = json!(row["row"].as_u64().unwrap() + 2);
        row["world_id"] = json!("independent-opposed-cursors");
    }
    std::fs::write(&input, serde_json::to_vec(&disjoint)?)?;
    let rejected_path = dir.join("disjoint.json");
    let rejected = compile(&input, &rejected_path, "wind-tunnel-rapid", &[]);
    let err = String::from_utf8_lossy(&rejected.stderr);
    ensure!(
        !rejected.status.success() && err.contains("forward bf16 SwiGLU bisimulation failed"),
        "{err}"
    );
    ensure!(
        !rejected_path.exists(),
        "published a writer without its co-mounted positive support"
    );
    Ok(())
}
