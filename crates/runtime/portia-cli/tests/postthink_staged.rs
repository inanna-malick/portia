//! CPU installation gates on generated Qwen weights and real procedural SQL histories.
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

#[cfg(unix)]
#[path = "fit_fixtures/refit.rs"]
mod refit;

#[path = "fit_fixtures/payload.rs"]
mod payload;

#[cfg(unix)]
#[path = "fit_fixtures/placement.rs"]
mod placement;

#[path = "fit_fixtures/precommitment.rs"]
mod precommitment;

fn json_file(path: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

fn stage_fixture(scripts: &Path, cli: &Path) -> Command {
    let mut cmd = Command::new(std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into()));
    cmd.env("PYTHONPATH", scripts).env("PORTIA_CLI_BIN", cli)
        .arg(scripts.join("tests/circuit_gpu_fitter/test_stage_forward.py"));
    cmd
}

fn run_cpu(cmd: &mut Command) -> Result<std::process::Output> {
    Ok(cmd
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("HF_HUB_OFFLINE", "1")
        .env("PORTIA_DEVICE", "cpu")
        .env("PORTIA_DTYPE", "bf16")
        .env("OMP_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1")
        .output()?)
}

fn command(mut cmd: Command) -> Result<Vec<u8>> {
    let result = run_cpu(&mut cmd)?;
    ensure!(
        result.status.success(),
        "{cmd:?}\n{}\n{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    Ok(result.stdout)
}

/// Exercise the public report contract while an existing fixture pays for the compile.
fn scorecard_compile(mut cmd: Command, output: &Path) -> Result<Value> {
    let path = output.with_extension("scorecard.json");
    let result = run_cpu(cmd.arg("--scorecard-out-json").arg(&path))?;
    let stderr = String::from_utf8_lossy(&result.stderr);
    ensure!(result.status.success(), "{cmd:?}\n{stderr}");
    ensure!(stderr.contains("stage\tdisposition\tfit worlds\tguard worlds\tgroup"));
    let manifest = json_file(output)?;
    let stdout = std::str::from_utf8(&result.stdout)?;
    ensure!(stdout.lines().count() == 1 && stdout.ends_with('\n'));
    let receipt: Value = serde_json::from_str(stdout)?;
    ensure!(receipt == manifest["compilation"]);
    let card = json_file(&path)?;
    ensure!(card["schema_version"] == "portia-compile-scorecard-v1");
    ensure!(card["compilation_mode"] == receipt["mode"]);
    for key in ["plan_sha256", "capture_sha256", "executable_sha256", "fit_knobs_sha256"] {
        ensure!(card[key] == receipt[key], "identity field {key}");
    }
    let stages = receipt["stages"].as_object().context("missing logical stages")?;
    ensure!(card["declared_stages"] == stages.len());
    for (name, disposition) in stages {
        let row = &card["stages"][name];
        ensure!(row["disposition"] == disposition["status"]);
        if let Some(measured) = receipt["measurements"].get(name) {
            ensure!(&row["physical_measurements"] == measured);
            for metric in ["fit_margin_before", "fit_margin_after", "guard_margin_before", "guard_margin_after",
                "guard_lower_signed_write", "guard_owned_lower_signed_write", "guard_upper_off_l2",
                "guard_uncommanded_upper_off_l2", "guard_max_background_l2", "guard_uncommanded_max_background_l2"] {
                ensure!(row[metric] == measured[metric], "{name}/{metric}");
            }
        }
        if disposition["status"] == "fitted" {
            for fold in ["fit", "guard"] {
                ensure!(row[format!("{fold}_worlds")] == disposition["worlds"][fold].as_array().context("fold worlds")?.len());
            }
        }
    }
    let proof = &receipt["interference"];
    ensure!(card["allocated_groups"] == proof["allocated_groups"]);
    let omitted = proof["omitted_groups"].as_array().map_or(0, Vec::len);
    ensure!(card["omitted_groups"] == omitted);
    ensure!(card["fitted_groups"] == proof["allocated_groups"].as_u64().context("group count")? - omitted as u64);
    for physical in proof["stages"].as_array().context("physical stages")? {
        for group in physical["receiver_groups"].as_array().context("receivers")? {
            let rows = card["stages"].as_object().context("logical rows")?;
            ensure!(rows.values().any(|row| {
                let batch = &row["physical_stages"][physical["stage_index"].to_string()];
                batch["receiver_groups"].as_array().is_some_and(|groups| groups.contains(group))
                    && batch["max_bf16_input_delta"] == physical["max_bf16_input_delta"]
                    && batch["receiver_bound"] == physical["receiver_bound"]
            }));
        }
    }
    if let Some(bf16) = manifest.get("bisimulation_receipt") {
        let summary = &card["bf16_bisimulation"];
        for key in ["bisimulation_holds", "total_leaves_verified", "positive_rows_checked", "negative_rows_checked",
            "min_positive_gate_pre_silu", "max_negative_gate_pre_silu", "min_positive_chordal_cosine",
            "max_negative_swiglu_leak_l2", "leak_ceiling", "post_bf16_forbidden_leak_tan", "post_bf16_forbidden_leak_rad"] {
            ensure!(summary[key] == bf16[key], "bf16 {key}");
        }
        for key in ["decoded_mode_matches", "mode_decode_checked"] {
            ensure!(summary["mode_decode"][key] == bf16[key]);
        }
    } else { ensure!(card["bf16_bisimulation"].is_null()); }
    Ok(card)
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
    let (source_key, labels) = source_evidence
        .sql_stage(rule)?
        .context("missing captured R1 duty")?;
    let origins = source_evidence
        .physical_histories
        .rows
        .get(source_key)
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
        request["mount"]["kind"] == "overlay"
            && request["mount"]["executable_sha256"].is_string()
            && request["mount"]["groups"]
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
    request["mount"] = json!({"kind":"substrate"});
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
        base["mount"]["kind"] == "substrate"
            && forward["mount"]["kind"] == "overlay"
            && base["mount"]["installed_substrate_sha256"] == request["installed_substrate_sha256"]
            && forward["mount"]["installed_substrate_sha256"] == request["installed_substrate_sha256"]
            && forward["mount"]["executable_sha256"].is_string()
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
            &json!({"layer":2,"coordinate":30,"stock":stock,"installed":candidate,"predecessor_executable_sha256":forward["mount"]["executable_sha256"]}),
        )?,
    )?;
    Ok(())
}

fn rapid(cli: &Path, input: &Path, checkpoint: &Path, output: &Path) -> Command {
    let mut cmd = Command::new(cli);
    cmd.current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.."))
        .args([
            "compile",
            "--compilation-mode",
            "wind-tunnel-rapid",
            "--fit-device",
            "cpu",
            "--input-json",
        ])
        .arg(input)
        .arg("--installed-checkpoint")
        .arg(checkpoint)
        .arg("--out-json")
        .arg(output);
    cmd
}

/// Submit precisely the observed thought prefix without a registered router cursor.
fn verify_missing_router_bank(
    cli: &Path,
    input: &Path,
    checkpoint: &Path,
    dir: &Path,
) -> Result<()> {
    let mut doc = json_file(input)?;
    let mut evidence: FitEvidence = serde_json::from_value(doc["fit_evidence"].take())?;
    let thought = "R1_thinking_history";
    evidence.stages.retain(|k, _| k == thought);
    let histories = &evidence.physical_histories;
    let only_thought = histories.rows[thought]
        .iter()
        .map(|row| row.map(|i| histories.tapes[i].clone()))
        .collect();
    evidence.physical_histories =
        PhysicalFitHistories::from_stages([(thought.into(), only_thought)].into());
    doc["fit_evidence"] = serde_json::to_value(evidence)?;
    let sparse = dir.join("r1-thought-only.json");
    fs::write(&sparse, serde_json::to_vec(&doc)?)?;
    let output = dir.join("r1-thought-only-candidate.json");
    command(rapid(cli, &sparse, checkpoint, &output))?;
    let cartridge = WireCartridgeManifestJson::from_json_str(&fs::read_to_string(&output)?)?;
    let proof = cartridge
        .compilation
        .as_ref()
        .and_then(|r| r.interference.as_ref())
        .context("missing sparse receiver proof")?;
    let bank = cartridge
        .bank_release
        .as_ref()
        .context("missing sparse bank release")?;
    let projection = bank
        .rapid_projection
        .as_ref()
        .context("missing original signed routing")?;
    ensure!(
        proof.allocated_groups == 2 && proof.omitted_groups.len() == 1 && proof.stages.len() == 1
    );
    ensure!(
        projection.declared.steered_banks
            == [CartridgeBank::ThinkingStance, CartridgeBank::OrientTrunk].into()
    );
    ensure!(
        bank.resolve(CartridgeBank::OrientTrunk)? == CartridgeBank::Base
            && bank.resolve(CartridgeBank::ThinkingStance)? == CartridgeBank::ThinkingStance
    );
    let omitted = &projection.omitted_banks[&CartridgeBank::OrientTrunk];
    ensure!(
        omitted.keys().copied().collect::<BTreeSet<_>>() == proof.omitted_groups
            && omitted
                .values()
                .all(|duties| duties.contains_key("R1_probe_catalog_initial"))
    );
    Ok(())
}

/// The regular Sub1B recipe sees both measured warrants. Its hidden-width-32
/// fixture aliases one of the held-out Probe cursors to the learned Read operand.
fn verify_unmodified_recipe(
    cli: &Path,
    source: &Path,
    checkpoint: &Path,
    dir: &Path,
) -> Result<()> {
    use sha2::{Digest, Sha256};
    let output = dir.join("ordinary-sql.json");
    let result = run_cpu(&mut rapid(cli, source, checkpoint, &output))?;
    let error = String::from_utf8_lossy(&result.stderr);
    ensure!(
        !result.status.success()
            && !output.exists()
            && error.contains("identical BF16 pre-MLP inputs"),
        "ordinary recipe did not surface its contradictory physical cursors: {error}"
    );
    let run = fs::read_dir(dir.join("ordinary-sql.json.fit"))?
        .next()
        .context("missing ordinary fit")??
        .path();
    let fit = run.join("fit-0");
    let request = json_file(&fit.join("fit-request.json"))?;
    ensure!(
        fit.join("fit-response.json").is_file()
            && request["source_sha256"] == format!("{:x}", Sha256::digest(fs::read(source)?)),
        "ordinary fit changed its source"
    );
    let all = request["stages"]
        .as_array()
        .context("missing regular stages")?;
    let rule = "R3a_read_after_pragma";
    let read = all
        .iter()
        .find(|s| {
            s["key"]
                .as_str()
                .is_some_and(|k| k.rsplit('/').next() == Some(rule))
        })
        .context("missing regular Read fit")?;
    let bindings = &request["supplemental"];
    let (_, rows) = portia_compiler::ir::bind_and_verify_activation_sidecar(
        &fit.join(
            bindings["path"]
                .as_str()
                .context("missing supplemental tensors")?,
        ),
        Some(
            bindings["sha256"]
                .as_str()
                .context("unsigned supplemental tensors")?,
        ),
        None,
    )?;
    let table = rows
        .get(
            read["inputs"]["activations"]
                .as_str()
                .context("missing Read operand")?,
        )
        .context("missing measured Read rows")?;
    let source = portia_sql::recipes::read_sql_capture(source)?;
    let (_, labels) = source
        .fit_evidence
        .sql_stage(rule)?
        .context("missing regular Read source")?;
    let index = |k: &str, i: usize| -> Result<usize> {
        Ok(read["selectors"]
            .get(k)
            .and_then(|rows| rows.get(i))
            .and_then(Value::as_u64)
            .context("missing signed Read cursor")? as usize)
    };
    let pos = index("fit_positive", 0usize)?;
    let guard = read["selectors"]["guard_negative"]
        .as_array()
        .context("missing independent negative world")?
        .iter()
        .filter_map(Value::as_u64)
        .map(|i| i as usize)
        .find(|&i| table[i] == table[pos])
        .context("expected identical physical operands in independent Read and Probe worlds")?;
    ensure!(
        labels[pos].world_id != labels[guard].world_id
            && error.contains(&format!(
                "fit positive world {} row {}",
                labels[pos].world_id, labels[pos].row
            ))
            && error.contains(&format!(
                "guard negative world {} row {}",
                labels[guard].world_id, labels[guard].row
            )),
        "ordinary refusal did not name both original source cursors: {error}"
    );
    Ok(())
}

fn lab_executable(repo: &Path, cli: &Path) -> Result<PathBuf> {
    let lab = std::env::var_os("PORTIA_LAB_BIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| cli.with_file_name("portia-lab"));
    if !lab.is_file() {
        let mut build = Command::new("cargo");
        build
            .current_dir(repo)
            .args(["build", "-p", "portia-lab", "--jobs", "2"]);
        command(build)?;
    }
    Ok(lab)
}

fn write_calibration_roots(repo: &Path, bank_writer: &str, bank: &Path, lexicon: Option<&Path>) -> Result<()> {
    // Run the bank writer without taking Cargo's build lock inside the timed proof
    // when Buck has already built the lab integration harness.
    let mut generate = match std::env::var_os("PORTIA_LAB_TEST_BIN") {
        Some(path) => Command::new(path),
        None => {
            let mut cargo = Command::new("cargo");
            cargo.args([
                "test", "-p", "portia-lab", "--jobs", "2", "--test", "oracle_capture_integration", "--",
            ]);
            cargo
        }
    };
    generate
        .current_dir(repo)
        .env("PORTIA_POSTTHINK_SMOKE_BANK", bank)
        .args([
            "--ignored",
            "--exact",
            &format!("bank_writers::{bank_writer}"),
        ]);
    if let Some(path) = lexicon {
        generate.env("PORTIA_POSTTHINK_TABLE_LEXICON", path);
    }
    let report = command(generate)?;
    ensure!(
        String::from_utf8_lossy(&report).contains("test result: ok. 1 passed;") && bank.is_file(),
        "lab fixture writer {bank_writer} did not produce the calibration bank"
    );
    Ok(())
}

fn live_nursery(repo: &Path, lab: &Path, checkpoint: &Path, cartridge: &Path, target_layer: usize) -> Command {
    let scripts = repo.join("scripts");
    let py = std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into());
    let worker = format!(
        "{} {} --model-path {} --model-family Qwen/Qwen3.5-0.8B --cartridge-json {}",
        portia_cli::worker::posix_shell_quote(&py.to_string_lossy()),
        portia_cli::worker::posix_shell_quote(
            &scripts
                .join("portia_qwen_stdio_worker.py")
                .to_string_lossy()
        ),
        portia_cli::worker::posix_shell_quote(&checkpoint.to_string_lossy()),
        portia_cli::worker::posix_shell_quote(&cartridge.to_string_lossy())
    );
    let mut cmd = Command::new(lab);
    cmd.current_dir(repo)
        .args(["nursery", "--app", "sql", "--model"])
        .arg(checkpoint)
        .arg("--cartridge")
        .arg(cartridge)
        .args([
            "--synth-user",
            "deterministic",
            "--model-family",
            "Qwen/Qwen3.5-0.8B",
            "--target-layer",
        ])
        .arg(target_layer.to_string())
        .arg("--worker-cmd")
        .arg(worker);
    cmd
}

fn stock_nursery(repo: &Path, lab: &Path, checkpoint: &Path, bank: &Path, target_layer: usize) -> Command {
    let mut cmd = live_nursery(repo, lab, checkpoint, Path::new("none"), target_layer);
    cmd.arg("--load-bank-json").arg(bank);
    cmd
}

fn harvest_sql_roots(
    repo: &Path,
    cli: &Path,
    checkpoint: &Path,
    capture: &Path,
    bank_writer: &str,
) -> Result<()> {
    let lab = lab_executable(repo, cli)?;
    let bank = capture.with_extension("rooms.json");
    write_calibration_roots(repo, bank_writer, &bank, None)?;
    let mut cmd = stock_nursery(repo, &lab, checkpoint, &bank, 1);
    cmd.arg("--oracle-capture-out").arg(capture);
    command(cmd)?;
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
    let python = || stage_fixture(&scripts, cli);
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
        harvest_sql_roots(
            &repo,
            cli,
            &checkpoint,
            &capture,
            "write_two_room_postthink_smoke_bank",
        )?;
    }
    verify_unmodified_recipe(cli, &capture, &checkpoint, &dir)?;
    let (input, history) = write_plan(&capture, &dir)?;
    verify_missing_router_bank(cli, &input, &checkpoint, &dir)?;
    let output = dir.join("two-stage.json");
    ensure!(
        !output.exists() && !dir.join("two-stage.json.fit").exists(),
        "use a fresh PostThink smoke output directory"
    );
    scorecard_compile(rapid(cli, &input, &checkpoint, &output), &output)?;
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

/// Pass the actual SQL capture straight back to the public compiler. The tied BF16
/// checkpoint has no stock mode preference; its GQA transports ordinary SQL verbs.
#[test]
fn unmodified_postthink_sql_harvest_exports_and_loads_fitted_router() -> Result<()> {
    use sha2::{Digest, Sha256};
    let tmp = tempfile::tempdir()?;
    let dir = std::env::var_os("PORTIA_POSTTHINK_SQL_POSITIVE_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| tmp.path().into());
    fs::create_dir_all(&dir)?;
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()?;
    let scripts = repo.join("scripts");
    let cli = Path::new(env!("CARGO_BIN_EXE_portia-cli"));
    let python = || stage_fixture(&scripts, cli);
    let checkpoint = dir.join("models--Qwen--Qwen3.5-0.8B/snapshots/tiny-stage-fixture");
    let mut generate = python();
    generate
        .arg("--write-checkpoint")
        .arg(&checkpoint)
        .arg("--separable-router");
    command(generate)?;
    ensure!(json_file(&checkpoint.join("config.json"))?["tie_word_embeddings"] == true);
    let capture = dir.join("sql-capture.json");
    harvest_sql_roots(
        &repo,
        cli,
        &checkpoint,
        &capture,
        "write_two_dispatch_root_postthink_bank",
    )?;
    let candidate = dir.join("sql-cartridge.json");
    command(rapid(cli, &capture, &checkpoint, &candidate))?;
    let manifest = WireCartridgeManifestJson::from_json_str(&fs::read_to_string(&candidate)?)?;
    let compilation = manifest
        .compilation
        .as_ref()
        .context("missing normal SQL fit receipt")?;
    ensure!(compilation.mode == CompilationMode::WindTunnelRapid);
    let source = portia_sql::recipes::read_sql_capture(&capture)?;
    let plan: portia_sql::recipes::LoweredSqlCircuitPlan = serde_json::from_str(
        source
            .lowered_circuit_plan
            .as_ref()
            .context("missing original harvest recipe")?
            .get(),
    )?;
    ensure!(
        compilation.plan_sha256
            == format!("{:x}", Sha256::digest(serde_json::to_vec(plan.lowered())?))
    );
    let physical = &source.fit_evidence.physical_histories;
    ensure!(physical.tapes.iter().flat_map(|h| &h.spans)
        .any(|s| matches!(s.requested_bank, CartridgeBank::ModePlan(_))), "missing measured plan cursor");
    let run = fs::read_dir(dir.join("sql-cartridge.json.fit"))?
        .next()
        .context("missing SQL fit transaction")??
        .path();
    let result = compilation
        .interference
        .as_ref()
        .context("missing physical replay of fitted groups")?;
    ensure!(!result.stages.is_empty() && !result.omitted_groups.is_empty());
    for stage in &result.stages {
        let base = run.join(format!("fit-{}", stage.stage_index));
        ensure!(
            json_file(&base.join("fit-request.json"))?["source_sha256"]
                == format!("{:x}", Sha256::digest(fs::read(&capture)?))
        );
        ensure!(base.join("fit-response.json").is_file());
        for pass in ["predecessors", "deployed"] {
            ensure!(run
                .join(format!("stage-{}-{pass}/response.json", stage.stage_index))
                .is_file());
        }
    }
    for rule in [
        "R1_probe_catalog_initial",
        "R2a_probe_after_catalog",
        "R3a_read_after_pragma",
        "R4_result_readonly_answer",
    ] {
        let (name, _) = source
            .fit_evidence
            .sql_stage(rule)?
            .with_context(|| format!("missing SQL source for {rule}"))?;
        let disposition = compilation
            .stages
            .get(name)
            .with_context(|| format!("missing receipt for {name}"))?;
        let portia_compiler::wire::fitting::FitDisposition::Fitted { worlds } = disposition else {
            anyhow::bail!("ordinary rule {name} was not fitted");
        };
        ensure!(
            worlds.fit.len() == 1
                && worlds.guard.len() == 1
                && worlds.fit.is_disjoint(&worlds.guard)
        );
    }
    let release = manifest
        .bank_release
        .as_ref()
        .context("missing dynamic bank publication")?;
    ensure!(release.resolve(CartridgeBank::OrientTrunk)? == CartridgeBank::OrientTrunk);
    let key = "R1_probe_catalog_initial";
    let evidence = &source.fit_evidence;
    let (key, labels) = evidence.sql_stage(key)?.context("missing R1 SQL router")?;
    let guard = labels
        .iter()
        .zip(&evidence.physical_histories.rows[key])
        .filter(|(r, _)| r.role == EvidenceRole::Positive && r.fold == EvidenceFold::Guard)
        .find_map(|(_, id)| id.and_then(|i| evidence.physical_histories.tapes.get(i)))
        .context("missing original held-out SQL router cursor")?;
    let history = dir.join("guard-router.json");
    fs::write(&history, serde_json::to_vec(guard)?)?;
    let token = json_file(&checkpoint.join("stage_fixture.json"))?["token_ids"][" Probe]"][0]
        .as_u64()
        .context("missing Probe token")?;
    let export = dir.join("router-hf");
    let mut cmd = Command::new(cli);
    cmd.args(["export-safetensors", "--checkpoint-dir"])
        .arg(&checkpoint)
        .arg("--cartridge-json")
        .arg(&candidate)
        .arg("--out-dir")
        .arg(&export)
        .args(["--include-bank", "OrientTrunk", "--copy-unmodified-shards"]);
    command(cmd)?;
    let mut cmd = python();
    cmd.arg("--verify-export")
        .arg(&export)
        .arg("--checkpoint")
        .arg(&checkpoint)
        .arg("--history")
        .arg(&history)
        .arg("--cartridge")
        .arg(&candidate)
        .args(["--bank", "OrientTrunk", "--expected-token"])
        .arg(token.to_string());
    let hf: Value = serde_json::from_slice(&command(cmd)?)?;
    ensure!(
        hf["stock_mode_margin"] == 0.0
            && hf["installed_mode_margin"]
                .as_f64()
                .is_some_and(|n| n > 0.0)
    );
    let mut cmd = python();
    cmd.env("PORTIA_ALLOW_WIND_TUNNEL", "1")
        .arg("--verify-history")
        .arg(&history)
        .arg("--checkpoint")
        .arg(&checkpoint)
        .arg("--cartridge")
        .arg(&candidate)
        .args(["--bank", "OrientTrunk"]);
    let mounted: Value = serde_json::from_slice(&command(cmd)?)?;
    ensure!(mounted["verified_bank_release_sha256"] == release.replay_sha256);
    fs::write(
        dir.join("verified-router-export.json"),
        serde_json::to_vec(&hf)?,
    )?;
    fs::write(
        dir.join("verified-runtime-mount.json"),
        serde_json::to_vec(&mounted)?,
    )?;
    eprintln!(
        "original SQL: {} physical stages, {} omitted groups; guarded router margin {} -> {}",
        result.stages.len(),
        result.omitted_groups.len(),
        hf["stock_mode_margin"],
        hf["installed_mode_margin"]
    );
    Ok(())
}

#[test]
fn scorecard_rejects_compile_artifact_aliases_before_fitting() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("capture");
    let output = dir.path().join("manifest.json");
    let checkpoint = dir.path().join("checkpoint");
    fs::create_dir(&checkpoint)?;
    fs::write(&input, b"untouched")?;
    let link = dir.path().join("input-link");
    fs::hard_link(&input, &link)?;
    let cache = dir.path().join("new-cache");
    let knobs = dir.path().join("fit-knobs");
    let archive = dir.path().join("evidence/index");
    fs::create_dir(archive.parent().unwrap())?;
    fs::write(&archive, b"detached index")?;
    fs::write(&knobs, b"operator knobs")?;
    let symlink = dir.path().join("linked-knobs");
    std::os::unix::fs::symlink(&knobs, &symlink)?;
    let cli = Path::new(env!("CARGO_BIN_EXE_portia-cli"));
    for candidate in [input.clone(), link, symlink, knobs.clone(), archive.clone(), output.clone(),
        checkpoint.clone(), checkpoint.join("nested/result"), cache.clone(), cache.join("result"),
        dir.path().join("manifest.json.fit"), dir.path().join("manifest.json.fit/run/response.json")] {
        let result = rapid(cli, &input, &checkpoint, &output)
            .arg("--fit-knobs").arg(&knobs)
            .arg("--stage-archive").arg(&archive)
            .arg("--stage-observation-cache").arg(&cache)
            .arg("--scorecard-out-json").arg(candidate).output()?;
        let stderr = String::from_utf8_lossy(&result.stderr);
        ensure!(!result.status.success() && stderr.contains("scorecard destination"), "{stderr}");
        ensure!(result.stdout.is_empty());
    }
    ensure!(fs::read(&input)? == b"untouched" && !output.exists() && !cache.exists());
    ensure!(fs::read(&knobs)? == b"operator knobs" && fs::read(&archive)? == b"detached index");
    Ok(())
}
