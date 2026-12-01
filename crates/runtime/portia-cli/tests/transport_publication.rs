use anyhow::Result;
use portia_compiler::{
    cartridge_compile::gpu_fit::{
        EvidenceFold, EvidenceRole, EvidenceRow, FitEvidence, FitKernel, FitProgram, FitReceiver,
        PlannedKernel, TensorFile,
    },
    ir::{
        bind_and_verify_activation_sidecar, CircuitDomainSpec, CircuitPlacementKind, Locus,
        LoweredCircuitPlan, Organ, PlanTopologyWitness, StaticPlacementMode,
        CIRCUIT_PLAN_V2_SCHEMA_VERSION,
    },
    model_identity::compute_snapshot_compatibility_key,
    numerics::sod::ChordalAngleRad,
    wire::{deployment::InstalledSubstrate, WireCartridgeManifestJson},
};
use portia_core::{
    ComputeDtype, LayerAttentionKind, LayerIndex, QueryLayout, RmsNormWeightConvention,
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

fn run(path: &Path, out: &Path, checkpoint: &Path, extra: &[&str]) -> Result<Output> {
    Ok(Command::new(env!("CARGO_BIN_EXE_portia-cli"))
        .args(["compile", "--input-json"])
        .arg(path)
        .arg("--out-json")
        .arg(out)
        .args([
            "--compilation-mode",
            "wind-tunnel-rapid",
            "--installed-checkpoint",
        ])
        .arg(checkpoint)
        .args(extra)
        .env("OMP_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1")
        .env("CUDA_VISIBLE_DEVICES", "")
        .output()?)
}
#[test]
fn two_physical_receivers_consume_a_fit_and_guard_measured_transport() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let scripts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts");
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fit_fixtures/transport.py");
    let fixture =
        Command::new(std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into()))
            .arg(script)
            .arg(root)
            .env("PYTHONPATH", scripts)
            .env("OMP_NUM_THREADS", "1")
            .env("CUDA_VISIBLE_DEVICES", "")
            .output()?;
    assert!(
        fixture.status.success(),
        "{}",
        String::from_utf8_lossy(&fixture.stderr)
    );
    let ck = root.join("snapshots/transport");
    let key = compute_snapshot_compatibility_key(
        &ck,
        Some("Qwen/Qwen3-0.6B-Base"),
        ComputeDtype::Float32,
        None,
    )?;
    let substrate = InstalledSubstrate::read(&ck)?;
    assert!(ck.join("model.safetensors.index.json").is_file());
    assert_eq!(
        fs::read_to_string(root.join("substrate.sha256"))?,
        substrate.sha256
    );
    let mut binding =
        bind_and_verify_activation_sidecar(&root.join("hooks.safetensors"), None, None)?.0;
    binding.sidecar_rel_path = "hooks.safetensors".into();
    let mut evidence = FitEvidence {
        operands: Some(TensorFile {
            path: PathBuf::from("probes.safetensors"),
            sha256: format!(
                "{:x}",
                Sha256::digest(fs::read(root.join("probes.safetensors"))?)
            ),
        }),
        installed_substrate_sha256: Some(substrate.sha256),
        ..Default::default()
    };
    let mut probes = Vec::new();
    let mut activation_rows = Vec::new();
    for i in 0..4 {
        let fold = if i < 2 {
            EvidenceFold::Fit
        } else {
            EvidenceFold::Guard
        };
        let row = EvidenceRow {
            pack: "probe".into(),
            world_id: format!("cursor-{i}"),
            role: EvidenceRole::Positive,
            fold,
            row: i,
        };
        probes.push(row.clone());
        activation_rows.push(EvidenceRow {
            row: 2 * i,
            ..row.clone()
        });
        activation_rows.push(EvidenceRow {
            row: 2 * i + 1,
            role: EvidenceRole::Negative,
            ..row
        });
    }
    evidence.stages = BTreeMap::from([
        ("Jacobian".into(), probes),
        ("inject".into(), activation_rows.clone()),
        ("receive".into(), activation_rows),
    ]);
    let leaf = |n: &str, layer| {
        Locus::new()
            .drives(Organ::ResidualRotation {
                layer: LayerIndex::new(layer),
                target_dir: vec![1.; 8],
                angle: ChordalAngleRad::try_new(0.07).unwrap(),
            })
            .named(n)
    };
    let stage = PlannedKernel {
        key: "Jacobian".into(),
        layer: LayerIndex::new(0),
        kernel: FitKernel::LaminarTransport {
            dst_layer: LayerIndex::new(1),
            channels: 1,
            probe_rank: 2,
            fd_eps: 0.05,
        },
        depends_on: vec![],
        inputs: BTreeMap::from([
            ("probe_ids".into(), "tokens".into()),
            ("probe_offsets".into(), "offsets".into()),
            ("forbidden".into(), "readouts".into()),
        ]),
        receivers: vec![
            FitReceiver::Transport {
                leaf: "inject".into(),
                column: 0,
                at_destination: false,
            },
            FitReceiver::Transport {
                leaf: "receive".into(),
                column: 0,
                at_destination: true,
            },
        ],
    };
    let plan = LoweredCircuitPlan {
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
        fitting: Some(FitProgram {
            kernels: vec![stage],
            ..Default::default()
        }),
        bank_routing: None,
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 4 },
        },
        topology: Some(PlanTopologyWitness {
            compatibility: key,
            rmsnorm_convention: RmsNormWeightConvention::DirectWeight,
            query_layout: QueryLayout::Plain,
            layer_attention_kinds: vec![LayerAttentionKind::FullGqa; 2],
            tie_word_embeddings: true,
            passthrough_rotary_dim: 0,
        }),
        domain_spec: CircuitDomainSpec::Custom {
            domain_name: "transport".into(),
            metadata: BTreeMap::new(),
        },
        circuit: Some(leaf("inject", 0).and(leaf("receive", 1))),
        capture_stages: vec![],
        sidecar_bindings: vec![binding],
    };
    let mut input = json!({"lowered_circuit_plan_v2":plan,"fit_evidence":evidence,"base_intermediate_size":12,
        "checkpoint_revision":"transport","activations_safetensors":"hooks.safetensors"});
    let path = root.join("capture.json");
    fs::write(&path, serde_json::to_vec(&input)?)?;
    let out = root.join("physical.json");
    let success = run(&path, &out, &ck, &["--fit-device", "cpu"])?;
    assert!(
        success.status.success(),
        "{}",
        String::from_utf8_lossy(&success.stderr)
    );
    let manifest = WireCartridgeManifestJson::from_json_str(&fs::read_to_string(&out)?)?;
    let comp = manifest.compilation.as_ref().unwrap();
    let measured = &comp.measurements["Jacobian"];
    assert!((measured["fit_min_gain"] - 1.).abs() < 1e-5);
    assert!(measured["guard_min_cosine"] > 0.99999 && measured["guard_replay_error"] < 1e-5);
    assert_eq!(manifest.permanent_static.len(), 2);
    for entries in manifest.permanent_static.values() {
        let d = &entries[0].w_down;
        assert!(d[7].iter().any(|v| v.abs() > 0.01));
        assert!(d[..7].iter().flatten().all(|v| v.abs() < 1e-5));
    }
    // Redigest an invalid held-out image while preserving both released downstream
    // tensors. Authenticating only the response bytes would accept this substitution.
    let run_dir = fs::read_dir(root.join("physical.json.fit"))?
        .next()
        .unwrap()?
        .path();
    let request = run_dir.join("request.json");
    let mut response: serde_json::Value =
        serde_json::from_slice(&fs::read(run_dir.join("response.json"))?)?;
    let original = fs::read(run_dir.join(response["coefficients"]["path"].as_str().unwrap()))?;
    let archive = safetensors::SafeTensors::deserialize(&original)?;
    let mut arrays = archive.tensors();
    let forged = vec![0u8; 8 * 4];
    let guard_key = arrays
        .iter_mut()
        .find(|(name, _)| name == "stage.Jacobian.guard_transport")
        .unwrap();
    guard_key.1 =
        safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![8, 1], &forged)?;
    let wire = safetensors::tensor::serialize(arrays, None)?;
    response["coefficients"] =
        json!({"path":"forged.safetensors","sha256":format!("{:x}",Sha256::digest(&wire))});
    fs::write(run_dir.join("forged.safetensors"), wire)?;
    let forged_response = run_dir.join("forged.json");
    fs::write(&forged_response, serde_json::to_vec(&response)?)?;
    let fail = run(
        &path,
        &root.join("forged-cartridge.json"),
        &ck,
        &[
            "--fit-request",
            request.to_str().unwrap(),
            "--fit-response",
            forged_response.to_str().unwrap(),
        ],
    )?;
    assert!(
        !fail.status.success()
            && String::from_utf8_lossy(&fail.stderr).contains("central-difference replay"),
        "{}",
        String::from_utf8_lossy(&fail.stderr)
    );
    // A starved destination omits the entire transport and both of its receivers.
    // A separate inhabited parallel rotation can still be fitted in rapid mode.
    let mut sparse = input.clone();
    sparse["lowered_circuit_plan_v2"]["circuit"] =
        serde_json::to_value(plan.circuit.clone().unwrap().and(leaf("independent", 0)))?;
    sparse["fit_evidence"]["stages"]["independent"] =
        sparse["fit_evidence"]["stages"]["inject"].clone();
    sparse["fit_evidence"]["stages"]["receive"]
        .as_array_mut()
        .unwrap()
        .retain(|row| row["fold"] != "fit" || row["role"] != "negative");
    let sparse_input = root.join("sparse.json");
    let sparse_out = root.join("sparse-request.json");
    fs::write(&sparse_input, serde_json::to_vec(&sparse)?)?;
    let sparse_run = run(&sparse_input, &sparse_out, &ck, &["--emit-fit-request"])?;
    assert!(
        sparse_run.status.success(),
        "{}",
        String::from_utf8_lossy(&sparse_run.stderr)
    );
    let sparse_request: serde_json::Value = serde_json::from_slice(&fs::read(sparse_out)?)?;
    let issued: Vec<_> = sparse_request["stages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["key"].as_str().unwrap())
        .collect();
    assert_eq!(issued, ["independent"]);
    input["lowered_circuit_plan_v2"]["fitting"]["kernels"][0]["receivers"]
        .as_array_mut()
        .unwrap()
        .pop();
    fs::write(&path, serde_json::to_vec(&input)?)?;
    assert!(!run(
        &path,
        &root.join("one_sided.json"),
        &ck,
        &["--emit-fit-request"]
    )?
    .status
    .success());
    Ok(())
}
