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
fn true_cpu_fitter_round_trip_seals_signed_native_residuals_and_rejects_crossed_worlds(
) -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let input = capture(dir, 12, false)?;
    let out = dir.join("manifest.json");
    let run = compile(&input, &out, "release-sealed", &[]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let manifest = WireCartridgeManifestJson::from_json_str(&std::fs::read_to_string(&out)?)?;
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
    use portia_compiler::cartridge_compile::gpu_fit::PhysicalFitHistories;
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
    evidence.stage_replay = Some(StageEvidenceArchive {
        retained_groups: Some(BTreeSet::new()),
        plan_sha256: "1".repeat(64),
        checkpoint_config_sha256: "2".repeat(64),
        allocation_sha256: "3".repeat(64),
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
