//! Two-layer CPU installation gate on generated Qwen weights and real procedural SQL histories.
use anyhow::{ensure, Context, Result};
use portia_compiler::{
    cartridge_compile::gpu_fit::{
        EvidenceFold, EvidenceRole, FitEvidence, FitProgram, PhysicalFitHistories,
    },
    ir::{CircuitDomainSpec, CircuitPlacementKind, HostSpan, Locus, LoweredCircuitPlan, Organ},
    lowering::{CaptureHistory, StageEvidenceArchive},
    numerics::sod::ChordalAngleRad,
    wire::{
        deployment::{BankProtocol, BankRoutingPlan},
        fitting::CompilationMode,
        WireCartridgeManifestJson,
    },
};
use portia_core::CartridgeBank;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn json_file(path: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

fn command(mut cmd: Command) -> Result<Vec<u8>> {
    let result = cmd
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("HF_HUB_OFFLINE", "1")
        .env("PORTIA_DEVICE", "cpu")
        .env("PORTIA_DTYPE", "bf16")
        .env("OMP_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1")
        .output()?;
    ensure!(
        result.status.success(),
        "{cmd:?}\n{}",
        String::from_utf8_lossy(&result.stderr)
    );
    Ok(result.stdout)
}

fn write_plan(capture: &Path, dir: &Path) -> Result<(PathBuf, CaptureHistory)> {
    let source = portia_sql::recipes::read_sql_capture(capture)?;
    let original: portia_sql::recipes::LoweredSqlCircuitPlan = serde_json::from_str(
        source
            .lowered_circuit_plan
            .as_ref()
            .context("missing recorded SQL plan")?
            .get(),
    )?;
    let topo = original
        .lowered()
        .topology
        .clone()
        .context("missing physical SQL topology")?;
    ensure!(
        topo.compatibility.canonical_model_family() == "Qwen/Qwen3.5-0.8B"
            && topo.layer_attention_kinds.len() == 3,
        "fixture requires generated three-layer Post checkpoint"
    );
    let rule = "R1_probe_catalog_initial";
    let source_evidence = &source.fit_evidence;
    let labels = source_evidence
        .stages
        .get(rule)
        .context("missing captured R1 duty")?;
    let origins = source_evidence
        .physical_histories
        .rows
        .get(rule)
        .context("missing captured R1 histories")?;
    ensure!(
        labels.len() == origins.len(),
        "misaligned SQL observation histories"
    );
    // R1's positive and negative worlds are selected by the SQL oracle. Use each same trajectory
    // at its measured thought prefix and final router prefix, preserving every earlier turn.
    let mut router = Vec::new();
    let mut thought = Vec::new();
    let mut selected = Vec::new();
    for role in [EvidenceRole::Positive, EvidenceRole::Negative] {
        let (label, src) = labels
            .iter()
            .zip(origins)
            .find_map(|(label, idx)| {
                let src = source_evidence.physical_histories.tapes.get((*idx)?)?;
                (label.role == role
                    && label.fold == EvidenceFold::Fit
                    && src.spans.last()?.requested_bank == CartridgeBank::OrientTrunk
                    && src
                        .spans
                        .iter()
                        .any(|s| s.requested_bank == CartridgeBank::ThinkingStance))
                .then_some((label, src))
            })
            .context("R1 requires a genuine fit trajectory of each polarity at the mode cursor")?;
        ensure!(
            src.spans.iter().all(|s| s.bank == CartridgeBank::Base),
            "source trajectory did not run on stock"
        );
        let idx = src
            .spans
            .iter()
            .rposition(|s| s.requested_bank == CartridgeBank::ThinkingStance)
            .unwrap();
        let mut early = src.clone();
        early.spans.truncate(idx + 1);
        selected.push(label.clone());
        thought.push(Some(early));
        router.push(Some(src.clone()));
    }
    let stage = "R1_thinking_history";
    let mounts = [CartridgeBank::ThinkingStance, CartridgeBank::OrientTrunk];
    let protocol = BankProtocol::QwenPostThinkDirect;
    let steered: BTreeSet<_> = mounts.into();
    let leaf = |name: &str, bank, layer: usize, axis: usize| {
        let mut target = vec![0.; 32];
        target[axis] = 1.;
        Locus::new()
            .drives(Organ::ResidualRotation {
                layer: layer.into(),
                target_dir: target,
                angle: ChordalAngleRad::new(0.07),
            })
            .named(name)
            .mounted_on(HostSpan::dynamic_bank(bank))
    };
    let circuit = leaf(stage, mounts[0], 1usize, 28).then(leaf(rule, mounts[1], 2usize, 29));
    let mut bindings = original.lowered().sidecar_bindings.clone();
    ensure!(bindings.len() == 1, "missing sealed SQL activation sidecar");
    let src = capture
        .parent()
        .unwrap()
        .join(&bindings[0].sidecar_rel_path);
    let dst = dir.join("sql-activation-source.safetensors");
    fs::copy(&src, &dst)?;
    bindings[0].sidecar_rel_path = "sql-activation-source.safetensors".into();
    let plan = LoweredCircuitPlan {
        schema_version: portia_compiler::ir::CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
        topology: Some(topo),
        domain_spec: CircuitDomainSpec::DomainIndependent,
        circuit: Some(circuit),
        placement: CircuitPlacementKind::DynamicRuntimeSpan,
        bank_routing: Some(BankRoutingPlan {
            protocol,
            declared_base_passthrough_banks: protocol
                .reachable_banks()
                .difference(&steered)
                .copied()
                .collect(),
            steered_banks: steered,
        }),
        fitting: Some(FitProgram {
            required_stages: [stage.into(), rule.into()].into(),
            required_packs: selected.iter().map(|r| r.pack.clone()).collect(),
            ..Default::default()
        }),
        capture_stages: vec![],
        sidecar_bindings: bindings,
    };
    let history = router[1].clone().unwrap();
    let evidence = FitEvidence {
        stages: BTreeMap::from([(stage.into(), selected.clone()), (rule.into(), selected)]),
        physical_histories: PhysicalFitHistories::from_stages(
            [(stage.into(), thought), (rule.into(), router)].into(),
        ),
        installed_substrate_sha256: source_evidence.installed_substrate_sha256.clone(),
        ..Default::default()
    };
    let input = dir.join("r1-staged.json");
    fs::write(
        &input,
        serde_json::to_vec(
            &json!({"lowered_circuit_plan_v2":plan,"fit_evidence":evidence,
        "checkpoint_revision":source.checkpoint_revision,"base_intermediate_size":source.base_intermediate_size,
        "widened_slots":4,"activations_safetensors":"sql-activation-source.safetensors"}),
        )?,
    )?;
    Ok((input, history))
}

/// Replay the second receiver's exact tokens once on stock. The fixture's real layer-2 attention
/// transports the earlier fitted thought write from coordinate 28 into router residual coordinate 30.
fn verify_router_transport(
    run: &Path,
    checkpoint: &Path,
    scripts: &Path,
    cli: &Path,
) -> Result<()> {
    let precursor = run.join("stage-1-predecessors");
    let mut request = json_file(&precursor.join("request.json"))?;
    ensure!(
        request["executable_sha256"].is_string()
            && request["mounted_groups"]
                .as_array()
                .is_some_and(|g| !g.is_empty()),
        "required earlier edit was not installed"
    );
    let target = request["inputs"]
        .as_array()
        .context("no stage operands")?
        .iter()
        .find(|op| {
            op["hook"] == "residual_after_attention"
                && op["layer"] == 2
                && op["history_indices"].as_array().is_some_and(|ids| {
                    ids.iter().any(|id| {
                        id.as_u64()
                            .and_then(|i| request["histories"].get(i as usize))
                            .is_some_and(|h| h["role"] == "positive")
                    })
                })
        })
        .and_then(|op| op["tensor"].as_str())
        .context("no positive physical router residual")?
        .to_string();
    let control = run.join("stock-router-ablation");
    fs::create_dir(&control)?;
    request["executable_sha256"] = Value::Null;
    request["manifest"] = Value::Null;
    request["mounted_groups"] = json!([]);
    let req = control.join("request.json");
    fs::write(&req, serde_json::to_vec(&request)?)?;
    let mut cmd =
        Command::new(std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into()));
    cmd.env("PYTHONPATH", scripts)
        .env("PORTIA_CLI_BIN", cli)
        .args(["-m", "mech_interp.circuit_gpu_fitter", "--stage-forward"])
        .arg(&req)
        .arg("--response")
        .arg(control.join("response.json"))
        .arg("--checkpoint")
        .arg(checkpoint)
        .args(["--device", "cpu"]);
    command(cmd)?;
    let read = |dir: &Path| -> Result<(Value, f64)> {
        let response = json_file(&dir.join("response.json"))?;
        let file = &response["sidecar"];
        let (_, rows) = portia_compiler::ir::bind_and_verify_activation_sidecar(
            &dir.join(file["path"].as_str().context("missing measured sidecar")?),
            Some(file["sha256"].as_str().context("missing sidecar digest")?),
            None,
        )?;
        let value = *rows
            .get(&target)
            .and_then(|a| a.first())
            .and_then(|v| v.get(30))
            .context("missing physical receiver coordinate")?;
        Ok((response, value))
    };
    let (base, stock) = read(&control)?;
    let (forward, candidate) = read(&precursor)?;
    let control_rows: Vec<CaptureHistory> = serde_json::from_value(base["histories"].clone())?;
    let fitted_rows: Vec<CaptureHistory> = serde_json::from_value(forward["histories"].clone())?;
    ensure!(
        base["executable_sha256"].is_null()
            && !forward["executable_sha256"].is_null()
            && control_rows.len() == fitted_rows.len()
            && control_rows
                .iter()
                .zip(&fitted_rows)
                .all(|(a, b)| a.same_requested_cursor(b)
                    && a.spans.iter().all(|s| s.bank == CartridgeBank::Base)),
        "stock ablation did not use identical source tokens on bare weights"
    );
    ensure!(
        stock == 0. && candidate > 0.,
        "earlier thought write did not reach the router: stock={stock}, candidate={candidate}"
    );
    fs::write(
        control.join("measured-transport.json"),
        serde_json::to_vec(
            &json!({"layer":2,"coordinate":30,"stock":stock,"installed":candidate,"predecessor_executable_sha256":forward["executable_sha256"]}),
        )?,
    )?;
    Ok(())
}

#[test]
fn postthink_stock_harvest_to_two_fits_and_verified_runtime() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = std::env::var_os("PORTIA_POSTTHINK_SMOKE_OUT")
        .map(PathBuf::from)
        .unwrap_or(tmp.path().to_owned());
    fs::create_dir_all(&dir)?;
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()?;
    let scripts = repo.join("scripts");
    let cli = Path::new(env!("CARGO_BIN_EXE_portia-cli"));
    let py = std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into());
    let python = || {
        let mut cmd = Command::new(&py);
        cmd.env("PYTHONPATH", &scripts)
            .env("PORTIA_CLI_BIN", cli)
            .arg(scripts.join("tests/circuit_gpu_fitter/test_stage_forward.py"));
        cmd
    };
    let checkpoint = std::env::var_os("PORTIA_POSTTHINK_SMOKE_CHECKPOINT")
        .map(PathBuf::from)
        .unwrap_or_else(|| dir.join("models--Qwen--Qwen3.5-0.8B/snapshots/tiny-stage-fixture"));
    if !checkpoint.exists() {
        let mut cmd = python();
        cmd.arg("--write-checkpoint").arg(&checkpoint);
        command(cmd)?;
    }
    let info = json_file(&checkpoint.join("stage_fixture.json"))?;
    ensure!(
        info["hidden_size"] == 32
            && info["candidate_layers"] == json!([1, 2])
            && info["revision"] == "tiny-stage-fixture",
        "expected generated small fixture"
    );
    let capture = std::env::var_os("PORTIA_POSTTHINK_SMOKE_CAPTURE")
        .map(PathBuf::from)
        .unwrap_or_else(|| dir.join("sql-capture.json"));
    if !capture.exists() {
        let lab = std::env::var_os("PORTIA_LAB_BIN")
            .map(PathBuf::from)
            .unwrap_or_else(|| cli.with_file_name("portia-lab"));
        if !lab.is_file() {
            let mut build = Command::new("cargo");
            build
                .current_dir(&repo)
                .args(["build", "-p", "portia-lab", "--jobs", "2"]);
            command(build)?;
        }
        let bank = dir.join("two-rooms.json");
        let mut generate = Command::new("cargo");
        generate
            .current_dir(&repo)
            .env("PORTIA_POSTTHINK_SMOKE_BANK", &bank)
            .args([
                "test",
                "-p",
                "portia-lab",
                "--jobs",
                "2",
                "--lib",
                "--",
                "--ignored",
                "--exact",
                "nursery_cmd::tests::oracle_capture_tests::write_two_room_postthink_smoke_bank",
            ]);
        command(generate)?;
        let worker = format!(
            "{} {} --model-path {} --model-family Qwen/Qwen3.5-0.8B --cartridge-json none",
            portia_cli::worker::posix_shell_quote(&py.to_string_lossy()),
            portia_cli::worker::posix_shell_quote(
                &scripts
                    .join("portia_qwen_stdio_worker.py")
                    .to_string_lossy()
            ),
            portia_cli::worker::posix_shell_quote(&checkpoint.to_string_lossy())
        );
        let mut cmd = Command::new(lab);
        cmd.current_dir(&repo)
            .args(["nursery", "--app", "sql", "--model"])
            .arg(&checkpoint)
            .arg("--load-bank-json")
            .arg(&bank)
            .args([
                "--synth-user",
                "deterministic",
                "--model-family",
                "Qwen/Qwen3.5-0.8B",
                "--cartridge",
                "none",
                "--episodes",
                "2",
                "--target-layer",
                "1",
                "--jobs",
                "1",
                "--worker-cmd",
            ])
            .arg(worker)
            .arg("--oracle-capture-out")
            .arg(&capture);
        command(cmd)?;
    }
    let (input, history) = write_plan(&capture, &dir)?;
    let output = dir.join("two-stage.json");
    ensure!(
        !output.exists() && !dir.join("two-stage.json.fit").exists(),
        "use a fresh PostThink smoke output directory"
    );
    let mut cmd = Command::new(cli);
    cmd.current_dir(&repo)
        .args([
            "compile",
            "--compilation-mode",
            "wind-tunnel-rapid",
            "--fit-device",
            "cpu",
            "--input-json",
        ])
        .arg(&input)
        .arg("--out-json")
        .arg(&output)
        .arg("--installed-checkpoint")
        .arg(&checkpoint);
    command(cmd)?;
    let manifest = WireCartridgeManifestJson::from_json_str(&fs::read_to_string(&output)?)?;
    let receipt = manifest
        .compilation
        .as_ref()
        .context("unverified two-stage manifest")?;
    ensure!(receipt.mode == CompilationMode::WindTunnelRapid);
    let report = receipt
        .interference
        .as_ref()
        .context("missing receiver replay")?;
    ensure!(report.stages.len() == 2 && report.stages[1].predecessor_executable_sha256.is_some());
    let run = fs::read_dir(dir.join("two-stage.json.fit"))?
        .next()
        .context("missing fit transaction")??
        .path();
    for i in [0, 1] {
        ensure!(
            run.join(format!("fit-{i}/fit-response.json")).is_file(),
            "missing numerical stage transaction"
        );
    }
    verify_router_transport(&run, &checkpoint, &scripts, cli)?;
    let archive: StageEvidenceArchive =
        serde_json::from_slice(&fs::read(run.join("stage-evidence.json"))?)?;
    ensure!(archive
        .histories
        .iter()
        .any(|h| h.same_requested_cursor(&history)
            && h.spans
                .iter()
                .any(|s| s.requested_bank == CartridgeBank::ThinkingStance
                    && s.bank == s.requested_bank)));
    let export = dir.join("thinking-bank-hf");
    let mut cmd = Command::new(cli);
    cmd.args(["export-safetensors", "--checkpoint-dir"])
        .arg(&checkpoint)
        .arg("--cartridge-json")
        .arg(&output)
        .arg("--out-dir")
        .arg(&export)
        .args([
            "--include-bank",
            "ThinkingStance",
            "--copy-unmodified-shards",
        ]);
    command(cmd)?;
    ensure!(export.join("portia_export_receipt.json").is_file());
    let source = json_file(&run.join("stage-0-predecessors/request.json"))?;
    let positive: CaptureHistory = serde_json::from_value(
        source["histories"][source["inputs"][0]["history_indices"][0]
            .as_u64()
            .context("missing positive stage history")? as usize]
            .clone(),
    )?;
    ensure!(
        positive.role == EvidenceRole::Positive
            && positive.fold == EvidenceFold::Fit
            && positive
                .spans
                .last()
                .is_some_and(|s| s.requested_bank == CartridgeBank::ThinkingStance
                    && s.bank == CartridgeBank::Base),
        "export check requires the original positive stock thought cursor"
    );
    let positive_path = dir.join("observed-stock-positive-thought.json");
    fs::write(&positive_path, serde_json::to_vec(&positive)?)?;
    let mut cmd = python();
    cmd.arg("--verify-export")
        .arg(&export)
        .arg("--checkpoint")
        .arg(&checkpoint)
        .arg("--history")
        .arg(&positive_path)
        .arg("--cartridge")
        .arg(&output);
    let hf: Value = serde_json::from_slice(&command(cmd)?)?;
    ensure!(
        hf["installed"]
            .as_f64()
            .context("missing physical installed output")?
            > hf["stock"].as_f64().context("missing stock output")?,
        "HF export did not activate the signed thought write"
    );
    fs::write(
        dir.join("verified-hf-export.json"),
        serde_json::to_vec(&hf)?,
    )?;
    let hist = dir.join("observed-stock-history.json");
    fs::write(&hist, serde_json::to_vec(&history)?)?;
    let mut cmd = python();
    cmd.env("PORTIA_ALLOW_WIND_TUNNEL", "1")
        .arg("--verify-history")
        .arg(hist)
        .arg("--checkpoint")
        .arg(&checkpoint)
        .arg("--cartridge")
        .arg(&output);
    let mount: Value = serde_json::from_slice(&command(cmd)?)?;
    ensure!(
        mount["verified_bank_release_sha256"]
            == manifest.bank_release.as_ref().unwrap().replay_sha256
    );
    fs::write(
        dir.join("verified-runtime-mount.json"),
        serde_json::to_vec(&mount)?,
    )?;
    Ok(())
}
