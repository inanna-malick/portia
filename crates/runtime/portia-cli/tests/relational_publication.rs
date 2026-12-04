//! A saved/reloaded native GQA block supplies all stock and patched relational margins.
use anyhow::{Context, Result};
use portia_compiler::{
    cartridge_compile::gpu_fit::{
        EvidenceFold, EvidenceRole, EvidenceRow, FitEvidence, FitKernel, FitProgram, FitReceiver,
        PlannedKernel, TensorFile,
    },
    discovery::gqa_bus::EpistemicAxis,
    ir::{
        bind_and_verify_activation_sidecar, Circuit, CircuitDomainSpec, CircuitPlacementKind, EpistemicBus,
        GqaWindow, HostSpan, Locus, LoweredCircuitPlan, NonEmptyHeads, PlanTopologyWitness,
        CIRCUIT_PLAN_V2_SCHEMA_VERSION,
    },
    model_identity::compute_snapshot_compatibility_key,
    numerics::sod::ChordalAngleRad,
    wire::{
        deployment::{BankProtocol, BankRoutingPlan, InstalledSubstrate},
        WireCartridgeManifestJson,
    },
    QwenCheckpointConfig,
};
use portia_core::{CartridgeBank, ComputeDtype, LayerIndex, PrefillSegmentKind, WireBankKey};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    process::Command,
};

#[test]
fn rust_replays_signed_bf16_qk_margins_and_rejects_a_redigested_readout_leak() -> Result<()> {
    relational_publication(false, false)
}

#[test]
fn physically_forwards_separate_banks_on_one_installed_precursor() -> Result<()> {
    relational_publication(true, false)
}

#[test]
fn cached_joint_forward_survives_detachment_from_its_original_run_and_cache() -> Result<()> {
    relational_publication(true, true)
}

/// The publishable program needs the three key and three query groups in the
/// registered joint fit, including the Provenance stamp used by read0.
fn verify_selected_bus_publication(path: &Path, circuit: &Circuit) -> Result<()> {
    let allocation = portia_compiler::ir::regalloc::allocate_neural_registers(circuit, 6)?;
    let group = |name| {
        allocation
            .allocated_wires
            .iter()
            .find(|wire| wire.label == name)
            .map(|wire| wire.coalesce_group_id)
            .context("unallocated test receiver")
    };
    let reader = group("read0")?;
    let stamp = group("stamp0")?;
    let raw = fs::read_to_string(path)?;
    let manifest = WireCartridgeManifestJson::from_json_str(&raw)?;
    let receipt = manifest
        .compilation
        .as_ref()
        .context("missing joint fit receipt")?;
    receipt.validate()?;
    let wire: serde_json::Value = serde_json::from_str(&raw)?;
    let selected = &wire["compilation"]["rapid_selection"];
    assert_eq!(selected["enabled"], json!(["read0"]));
    assert_eq!(selected["disabled"], json!([]));
    assert_eq!(selected["explicitly_selected_groups"], json!([reader]));
    let producers = selected["automatic_producers"]
        .as_array()
        .context("automatic producer edges")?;
    let proof = receipt
        .interference
        .as_ref()
        .context("published groups were physically replayed")?;
    let fitted: BTreeSet<_> = proof
        .stages
        .iter()
        .flat_map(|stage| stage.receiver_groups.iter().copied())
        .collect();
    assert_eq!(fitted.len(), allocation.coalesced_groups.len());
    let mut automatic = BTreeSet::new();
    let mut registered_stamp = false;
    for edge in producers {
        let producer = serde_json::from_value::<usize>(edge["group"].clone())?;
        let consumer = serde_json::from_value::<usize>(edge["consumer"].clone())?;
        let why = edge["requirement"]
            .as_str()
            .context("physical input requirement")?;
        assert!(
            producer != consumer
                && producer != reader
                && fitted.contains(&consumer)
                && !why.is_empty()
        );
        automatic.insert(producer);
        registered_stamp |= producer == stamp
            && consumer == reader
            && why.contains("bus")
            && why.contains("Provenance");
    }
    assert_eq!(
        automatic,
        fitted
            .difference(&BTreeSet::from([reader]))
            .copied()
            .collect()
    );
    assert!(
        registered_stamp,
        "missing typed Provenance input: {selected}"
    );

    let mut dropped = receipt.clone();
    dropped
        .rapid_selection
        .as_mut()
        .context("published Rapid policy")?
        .automatic_producers
        .clear();
    assert!(
        dropped.validate().is_err(),
        "accepted a fitted bus with all automatic producers erased"
    );
    Ok(())
}

fn relational_publication(online: bool, cached: bool) -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let fixture =
        Command::new(std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into()))
            .arg(crate_dir.join("tests/fit_fixtures/relational.py"))
            .arg(root)
            .env("PORTIA_TEST_JOINED_BANKS", if online { "1" } else { "0" })
            .env("PYTHONPATH", crate_dir.join("../../../scripts"))
            .env("OMP_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .env("CUDA_VISIBLE_DEVICES", "")
            .output()?;
    assert!(
        fixture.status.success(),
        "{}",
        String::from_utf8_lossy(&fixture.stderr)
    );
    let checkpoint = root.join("snapshots/relational");
    let identity = compute_snapshot_compatibility_key(
        &checkpoint,
        Some("Qwen/Qwen3.5-0.8B-Base"),
        ComputeDtype::Float32,
        None,
    )?;
    let topo = PlanTopologyWitness::from_checkpoint_config(
        identity,
        &QwenCheckpointConfig::from_checkpoint_dir(&checkpoint)?,
    );
    let (mut binding, matrices) =
        bind_and_verify_activation_sidecar(&root.join("rows.safetensors"), None, None)?;
    binding.sidecar_rel_path = "rows.safetensors".into();
    let s2 = FitKernel::NopeRelationalBridge {
        rank: 3,
        gqa_layer: LayerIndex::new(1),
        copy_heads: vec![0, 1],
    };
    let mut endpoints = Vec::new();
    let mut channels = Vec::new();
    let key_bank = CartridgeBank::PrefillSegment(PrefillSegmentKind::Schema);
    let query_bank = CartridgeBank::OrientTrunk;
    let theta = ChordalAngleRad::try_new(0.1)?;
    let bus = EpistemicBus::new(
        GqaWindow::before_gqa(LayerIndex::new(1))?,
        NonEmptyHeads::try_new([0, 1])?,
    );
    for (channel, axis) in [
        EpistemicAxis::Provenance,
        EpistemicAxis::SyntacticRole,
        EpistemicAxis::Verification,
    ]
    .into_iter()
    .enumerate()
    {
        let key = format!("stamp{channel}");
        let query = format!("read{channel}");
        channels.push(
            bus.stamp(axis, Locus::new(), theta)
                .named(&key)
                .mounted_on(HostSpan::dynamic_bank(key_bank))
                .and(
                    bus.read(axis, Locus::new(), theta)
                        .named(&query)
                        .mounted_on(HostSpan::dynamic_bank(query_bank)),
                ),
        );
        endpoints.extend([
            FitReceiver::Key { leaf: key, channel },
            FitReceiver::Query {
                leaf: query,
                channel,
            },
        ]);
    }
    let circuit = channels
        .into_iter()
        .reduce(|a, b| a.and(b))
        .context("no channels")?;
    let operation = PlannedKernel {
        key: "relation".into(),
        layer: LayerIndex::new(0),
        inputs: s2
            .inputs()
            .iter()
            .map(|r| ((*r).to_owned(), (*r).to_owned()))
            .collect(),
        kernel: s2,
        receivers: endpoints,
        depends_on: vec![],
    };
    let protocol = BankProtocol::QwenPreThinkWithPlan;
    let steered_banks = [key_bank, query_bank].into_iter().collect();
    let plan = LoweredCircuitPlan {
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
        bank_routing: Some(BankRoutingPlan {
            protocol,
            declared_base_passthrough_banks: protocol
                .reachable_banks()
                .difference(&steered_banks)
                .copied()
                .collect(),
            steered_banks,
        }),
        fitting: Some(FitProgram {
            required_packs: ["edges".into()].into(),
            kernels: vec![operation],
            ..Default::default()
        }),
        placement: CircuitPlacementKind::DynamicRuntimeSpan,
        topology: Some(topo),
        domain_spec: CircuitDomainSpec::DomainIndependent,
        circuit: Some(circuit),
        capture_stages: vec![],
        sidecar_bindings: vec![binding],
    };
    let mut rows = Vec::new();
    for (role, label, start, split, end) in [
        (EvidenceRole::Positive, "edge", 0, 6, 9),
        (EvidenceRole::Negative, "off", 9, 15, 21),
        (EvidenceRole::Background, "bg", 21, 27, 32),
    ] {
        for i in start..end {
            rows.push(EvidenceRow {
                pack: "edges".into(),
                world_id: format!("{label}-{i}"),
                role,
                fold: if i < split {
                    EvidenceFold::Fit
                } else {
                    EvidenceFold::Guard
                },
                row: i,
            });
        }
    }
    let mut evidence = FitEvidence {
        stages: BTreeMap::from([("relation".into(), rows)]),
        installed_substrate_sha256: Some(InstalledSubstrate::read(&checkpoint)?.sha256),
        operands: Some(TensorFile {
            path: PathBuf::from("offsets.safetensors"),
            sha256: format!(
                "{:x}",
                Sha256::digest(fs::read(root.join("offsets.safetensors"))?)
            ),
        }),
        ..Default::default()
    };
    if online {
        add_joined_cursors(root, &mut evidence, key_bank, query_bank)?;
    }
    let input = root.join("input.json");
    fs::write(
        &input,
        serde_json::to_vec(
            &json!({"lowered_circuit_plan_v2":plan,"fit_evidence":evidence,"checkpoint_revision":"relational",
        "widened_slots":6,"base_intermediate_size":64,"activations_safetensors":"rows.safetensors"}),
        )?,
    )?;
    let run = |out: &Path| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_portia-cli"));
        cmd.args(["compile", "--input-json"])
            .arg(&input)
            .arg("--out-json")
            .arg(out)
            .args([
                "--compilation-mode",
                "wind-tunnel-rapid",
                "--installed-checkpoint",
            ])
            .arg(&checkpoint)
            .env("OMP_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .env("CUDA_VISIBLE_DEVICES", "");
        cmd
    };
    let manifest_path = root.join("manifest.json");
    let cache = root.join("forward-cache");
    let mut command = run(&manifest_path);
    if cached {
        let warm_path = root.join("warm.json");
        let warm = run(&warm_path).args(["--enable", "read0", "--fit-device", "cpu", "--stage-observation-cache"])
            .arg(&cache).output()?;
        assert!(warm.status.success(), "{}", String::from_utf8_lossy(&warm.stderr));
        verify_selected_bus_publication(&warm_path, plan.circuit.as_ref().context("registered bus")?)?;
        command.arg("--stage-observation-cache").arg(&cache);
    }
    let scorecard_path = root.join("scorecard.json");
    let output = command.args(["--fit-device", "cpu", "--scorecard-out-json"]).arg(&scorecard_path).output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let manifest = WireCartridgeManifestJson::from_json_str(&fs::read_to_string(&manifest_path)?)?;
    let report = &manifest
        .compilation
        .as_ref()
        .context("missing Rust fit receipt")?
        .measurements["relation"];
    assert_eq!(report["fit_worlds"], 6.0);
    assert_eq!(report["guard_worlds"], 3.0);
    let scorecard: serde_json::Value = serde_json::from_slice(&fs::read(scorecard_path)?)?;
    let relation = &scorecard["stages"]["relation"];
    let receivers = relation["receiver_groups"].as_object().context("joint physical receivers")?;
    assert_eq!(receivers.len(), 6);
    if online {
        let physical = manifest.compilation.as_ref().and_then(|r| r.interference.as_ref()).context("measured fit stages")?;
        for id in receivers.values() {
            let id = id.as_u64().context("group ID")? as usize;
            let stage = physical.stages.iter().find(|s| s.receiver_groups.contains(&id)).context("measured receiver")?;
            let measurement = &relation["physical_stages"][stage.stage_index.to_string()];
            assert_eq!(measurement["max_bf16_input_delta"].as_f64(), Some(stage.max_bf16_input_delta));
            assert_eq!(measurement["receiver_bound"].as_f64(), Some(stage.receiver_bound));
            assert!(measurement["receiver_groups"].as_array().unwrap().contains(&json!(id)));
        }
    }
    for metric in ["fit_margin_before", "fit_margin_after", "guard_margin_before", "guard_margin_after"] {
        assert_eq!(relation[metric].as_f64(), Some(report[metric]));
    }
    for fold in ["fit", "guard"] {
        assert!(
            report[&format!("{fold}_margin_after")] > report[&format!("{fold}_margin_before")],
            "{report:?}"
        );
        assert!(report[&format!("{fold}_max_off_l2")] < 0.02);
        let median = report[&format!("{fold}_median_on_write_ratio_bf16")];
        let max = report[&format!("{fold}_max_on_write_ratio_bf16")];
        assert!((0. ..=max).contains(&median) && max <= 0.18, "{report:?}");
    }
    assert!(report["max_protected_cosine_bf16"] < 0.008);
    for bank in [key_bank, query_bank] {
        assert_eq!(
            manifest.banks[&WireBankKey(bank)][&LayerIndex::new(0)].len(),
            3
        );
    }
    if online {
        let fit_dir = fs::read_dir(root.join("manifest.json.fit"))?
            .next()
            .context("missing fit")??
            .path();
        let blob = fs::read_to_string(fit_dir.join("stage-evidence.json"))?;
        let archive: portia_compiler::lowering::StageEvidenceArchive = serde_json::from_str(&blob)?;
        let proofs: Vec<_> = archive
            .stages
            .iter()
            .filter_map(|s| s.predecessor.relational.get("relation"))
            .collect();
        assert_eq!(proofs.len(), 1);
        assert_eq!(proofs[0].inputs.len(), 9);
        assert!(proofs[0].executable_sha256.is_none() && proofs[0].mounted_groups.is_empty());
        assert!(proofs[0]
            .histories
            .iter()
            .any(|h| h.spans.last().unwrap().requested_bank == key_bank));
        assert!(proofs[0]
            .histories
            .iter()
            .any(|h| h.spans.last().unwrap().requested_bank == query_bank));
        let moved = root.join("transported-stage-evidence");
        fs::rename(fit_dir.join("stage-evidence"), &moved)?;
        fs::remove_dir_all(&fit_dir)?;
        if cached {
            fs::remove_dir_all(&cache)?;
            fs::remove_dir_all(root.join("warm.json.fit"))?;
        }
        let index = fs::read_dir(&moved)?.filter_map(|e| e.ok()).map(|e| e.path())
            .find(|p| p.file_name().is_some_and(|name| name.to_string_lossy().ends_with(".stage-evidence.json")))
            .context("missing content-addressed detached stage index")?;
        use portia_compiler::lowering::{online::SubstrateMount, StageEvidenceArchive};
        let installed = SubstrateMount::read(&checkpoint)?;
        let (reopened, dirs) = StageEvidenceArchive::open_detached(&index, &installed)?;
        assert_eq!(archive, reopened);
        let joint = dirs.iter().map(|entry| entry.directory()).find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("joint-")))
            .context("detached archive omitted joint physical transaction")?;
        let response: serde_json::Value = serde_json::from_slice(&fs::read(joint.join("response.json"))?)?;
        let tensor = response["sidecar"]["path"].as_str().context("missing joint response tensor")?;
        let published = root.join("replayed.json");
        if cached {
            let member = joint.join("observation.json");
            let before = fs::read(&member)?;
            let rejected = run(&published).args(["--fit-device", "cpu", "--stage-archive"]).arg(&index)
                .arg("--scorecard-out-json").arg(&member).output()?;
            assert!(!rejected.status.success());
            assert!(String::from_utf8_lossy(&rejected.stderr).contains("aliases detached archive member"));
            assert_eq!(fs::read(member)?, before);
            assert!(!published.exists());
        }
        let replay_card = moved.join("scorecard.json");
        let replay = run(&published).args(["--fit-device", "cpu", "--stage-archive"]).arg(&index)
            .arg("--scorecard-out-json").arg(&replay_card).output()?;
        assert!(replay.status.success(), "{}", String::from_utf8_lossy(&replay.stderr));
        let replay_scorecard: serde_json::Value = serde_json::from_slice(&fs::read(&replay_card)?)?;
        assert_eq!(replay_scorecard["stages"]["relation"]["physical_measurements"], relation["physical_measurements"]);
        let rebuilt = WireCartridgeManifestJson::from_json_str(&fs::read_to_string(published)?)?;
        assert_eq!(manifest.physical_executable_sha256()?, rebuilt.physical_executable_sha256()?);
        for name in ["request.json", "response.json", "observation.json", "observed-request.json", tensor] {
            let file = joint.join(name);
            let original = fs::read(&file)?;
            let mut changed = original.clone();
            changed.push(b' ');
            fs::write(&file, changed)?;
            assert!(StageEvidenceArchive::open_detached(&index, &installed).is_err(), "accepted changed {name}");
            fs::write(file, original)?;
        }
        if !cached {
            reject_rehashed_receiver(&index, &installed)?;
        }
        let config_bytes = fs::read(checkpoint.join("config.json"))?;
        let shard = installed.installed().files.keys().find(|k| k.ends_with(".safetensors"))
            .context("fixture checkpoint has no weight shard")?;
        let weight = checkpoint.join(shard);
        let mut bytes = fs::read(&weight)?;
        *bytes.last_mut().context("empty weight shard")? ^= 1;
        fs::write(weight, bytes)?;
        let other = SubstrateMount::read(&checkpoint)?;
        assert_eq!(config_bytes, fs::read(checkpoint.join("config.json"))?);
        assert_ne!(installed.sha256(), other.sha256());
        assert!(StageEvidenceArchive::open_detached(&index, &other).is_err());
        return Ok(());
    }
    let independent =
        Command::new(std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into()))
            .arg(crate_dir.join("tests/fit_fixtures/relational.py"))
            .arg(root)
            .arg(WireBankKey(key_bank).to_string())
            .arg(WireBankKey(query_bank).to_string())
            .env("PYTHONPATH", crate_dir.join("../../../scripts"))
            .env("OMP_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .env("CUDA_VISIBLE_DEVICES", "")
            .output()?;
    assert!(
        independent.status.success(),
        "{}",
        String::from_utf8_lossy(&independent.stderr)
    );
    let hf: BTreeMap<String, f64> =
        serde_json::from_slice(&fs::read(root.join("hf-margins.json"))?)?;
    for (name, value) in hf {
        assert!(
            (report[&name] - value).abs() < 0.002,
            "{name}: Rust {}, HF {value}",
            report[&name]
        );
    }
    // Substitute an actual forbidden readout into a deployed query down-row, and
    // rehash the entire candidate response. Native projection must still reject it.
    let run_dir = fs::read_dir(root.join("manifest.json.fit"))?
        .next()
        .context("missing fit")??
        .path();
    let response: serde_json::Value =
        serde_json::from_slice(&fs::read(run_dir.join("response.json"))?)?;
    let filename = response["coefficients"]["path"]
        .as_str()
        .context("missing coefficients")?;
    let original = fs::read(run_dir.join(filename))?;
    let tensors = safetensors::SafeTensors::deserialize(&original)?;
    let reject = |response_name: &str, coefficients: Vec<u8>, diagnostic: &str| -> Result<()> {
        let mut response = response.clone();
        let coefficient_name = format!("{response_name}.safetensors");
        response["coefficients"] =
            json!({"path":coefficient_name,"sha256":format!("{:x}",Sha256::digest(&coefficients))});
        fs::write(run_dir.join(coefficient_name), coefficients)?;
        let forged = run_dir.join(format!("{response_name}.json"));
        fs::write(&forged, serde_json::to_vec(&response)?)?;
        let rejected = root.join(format!("{response_name}-rejected.json"));
        let output = run(&rejected)
            .arg("--fit-request")
            .arg(run_dir.join("request.json"))
            .arg("--fit-response")
            .arg(forged)
            .output()?;
        assert!(
            !output.status.success() && String::from_utf8_lossy(&output.stderr).contains(diagnostic),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!rejected.exists());
        Ok(())
    };
    let mut views = tensors.tensors();
    let (_, target) = views
        .iter_mut()
        .find(|(name, _)| name == "stage.relation.query_down")
        .context("missing deployed query")?;
    let mut replaced = target.data().to_vec();
    assert_eq!(target.dtype(), safetensors::Dtype::F32);
    for (bytes, cell) in replaced.chunks_exact_mut(4).zip(&matrices["forbidden"][0]) {
        bytes.copy_from_slice(&(*cell as f32).to_le_bytes());
    }
    *target =
        safetensors::tensor::TensorView::new(target.dtype(), target.shape().to_vec(), &replaced)?;
    reject("forbidden", safetensors::tensor::serialize(views, None)?, "leaks into V")?;

    // Scaling only the up weights preserves both strict down-direction checks.
    // An independently enforced amplitude cap must still reject the response.
    let mut views = tensors.tensors();
    let (_, target) = views
        .iter_mut()
        .find(|(name, _)| name == "stage.relation.query_up")
        .context("missing deployed query up")?;
    assert_eq!(target.dtype(), safetensors::Dtype::F32);
    let louder: Vec<_> = target.data().chunks_exact(4).flat_map(|b| {
        (256. * f32::from_le_bytes(b.try_into().unwrap())).to_le_bytes()
    }).collect();
    *target =
        safetensors::tensor::TensorView::new(target.dtype(), target.shape().to_vec(), &louder)?;
    reject("oversized", safetensors::tensor::serialize(views, None)?, "relational ON write exceeds")?;
    Ok(())
}

fn reject_rehashed_receiver(
    index: &Path,
    substrate: &portia_compiler::lowering::online::SubstrateMount,
) -> Result<()> {
    use portia_compiler::lowering::StageEvidenceArchive;
    let mut receipt: serde_json::Value = serde_json::from_slice(&fs::read(index)?)?;
    let arm = receipt["archive"]["stages"].as_array_mut().context("missing archived stages")?
        .iter_mut().map(|stage| &mut stage["predecessor"])
        .find(|pass| pass["inputs"][0]["tensor"].is_string()).context("missing ordinary receiver")?;
    let relative = arm["sidecar"]["sidecar_rel_path"].as_str().context("missing calibrated sidecar")?.to_owned();
    let tensor = arm["inputs"][0]["tensor"].as_str().context("missing receiver tensor")?;
    let directory = index.parent().context("archive lacks parent")?;
    let calibrated = directory.join(&relative);
    let original = fs::read(&calibrated)?;
    let (_, mut matrices) = bind_and_verify_activation_sidecar(&calibrated, None, None)?;
    let cell = matrices.get_mut(tensor).and_then(|rows| rows.first_mut()).and_then(|row| row.first_mut())
        .context("empty receiver tensor")?;
    *cell = f64::from_bits(cell.to_bits() ^ 1);
    let rows = matrices.iter().map(|(name, rows)| (name.clone(), rows.as_slice())).collect();
    portia_compiler::write_f64_row_matrices_sidecar(&calibrated, &rows)?;
    let (binding, _) = bind_and_verify_activation_sidecar(&calibrated, None, None)?;
    arm["sidecar"]["raw_safetensors_sha256"] = json!(binding.raw_safetensors_sha256);
    arm["sidecar"]["logical_capture_sha256"] = json!(binding.logical_capture_sha256);
    receipt["files"][relative] = json!(binding.raw_safetensors_sha256);
    let bytes = serde_json::to_vec(&receipt)?;
    let forged = directory.join(format!("{:x}.stage-evidence.json", Sha256::digest(&bytes)));
    fs::write(&forged, bytes)?;
    let result = StageEvidenceArchive::open_detached(&forged, substrate);
    fs::write(calibrated, original)?;
    let error = result.err().context("accepted calibrated rows different from their signed physical forward")?;
    assert!(error.to_string().contains("differs from its measured values"), "{error:#}");
    Ok(())
}

fn add_joined_cursors(
    dir: &Path,
    evidence: &mut FitEvidence,
    key_bank: CartridgeBank,
    query_bank: CartridgeBank,
) -> Result<()> {
    use portia_compiler::cartridge_compile::gpu_fit::RelationalCursors;
    use portia_compiler::lowering::{CaptureBankSpan, CaptureHistory};
    #[derive(serde::Deserialize)]
    struct Tokens {
        key: u32,
        query: u32,
        decoys: Vec<u32>,
        key_off: u32,
        query_off: u32,
        key_background: u32,
        background: u32,
    }
    let pairs: Vec<Tokens> = serde_json::from_slice(&fs::read(dir.join("tokens.json"))?)?;
    let mut keys = Vec::new();
    let mut queries = Vec::new();
    let mut rows = Vec::new();
    let mut edges = Vec::new();
    for (i, p) in pairs.into_iter().enumerate() {
        let prefix = vec![p.key_background, p.key_off, p.key];
        let full_key = prefix.iter().chain(&p.decoys).copied().collect::<Vec<_>>();
        let fold = if i < 6 {
            EvidenceFold::Fit
        } else {
            EvidenceFold::Guard
        };
        let world = format!("edge-{i}");
        let mut intern = |role, ddl: &[u32], query: &[u32]| {
            let mut spans = vec![CaptureBankSpan {
                requested_bank: key_bank,
                bank: CartridgeBank::Base,
                token_ids: ddl.to_vec(),
            }];
            if !query.is_empty() {
                spans.push(CaptureBankSpan {
                    requested_bank: query_bank,
                    bank: CartridgeBank::Base,
                    token_ids: query.to_vec(),
                });
            }
            let h = CaptureHistory {
                intervention: None,
                world_id: world.clone(),
                pack: "edges".into(),
                fold,
                role,
                spans,
            };
            let id = evidence.physical_histories.tapes.len();
            evidence.physical_histories.tapes.push(h);
            id
        };
        use EvidenceRole::*;
        let key = intern(Positive, &prefix, &[]);
        let query = intern(Positive, &full_key, &[p.background, p.query_off, p.query]);
        let key_off = intern(Negative, &prefix[..2], &[]);
        let query_off = intern(Negative, &full_key, &[p.background, p.query_off]);
        let key_background = intern(Background, &prefix[..1], &[]);
        let background = intern(Background, &full_key, &[p.background]);
        let decoys = (1..=p.decoys.len())
            .map(|n| intern(Negative, &full_key[..prefix.len() + n], &[]))
            .collect();
        edges.push(RelationalCursors {
            table: format!("table_{i}"),
            column: format!("field_{i}"),
            key,
            query,
            decoys,
            key_off,
            query_off,
            key_background,
            background,
        });
        for (role, k, q) in [
            (Positive, key, query),
            (Negative, key_off, query_off),
            (Background, key_background, background),
        ] {
            keys.push(Some(k));
            queries.push(Some(q));
            rows.push(EvidenceRow {
                world_id: world.clone(),
                pack: "edges".into(),
                fold,
                role,
                row: i,
            });
        }
    }
    evidence
        .physical_histories
        .relational
        .insert("relation".into(), edges);
    for n in 0..3 {
        for (leaf, ids) in [(format!("stamp{n}"), &keys), (format!("read{n}"), &queries)] {
            evidence.stages.insert(leaf.clone(), rows.clone());
            evidence.physical_histories.rows.insert(leaf, ids.clone());
        }
    }
    evidence.stages.insert("relation".into(), rows);
    Ok(())
}
