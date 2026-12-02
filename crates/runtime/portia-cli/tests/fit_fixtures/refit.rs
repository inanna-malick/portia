//! Refit distinct programs after moving the measured inputs, using the public compiler.
use super::*;
use portia_compiler::discovery::gqa_bus::EpistemicAxis;
use portia_compiler::ir::{EpistemicBus, GqaWindow, NonEmptyHeads};
use portia_core::Mode;
use sha2::{Digest, Sha256};
use std::os::unix::fs::PermissionsExt;

const THOUGHT: &str = "R1_thinking_history";
const ROUTER: &str = "R1_probe_catalog_initial";
const CHECKPOINT: &str = "models--Qwen--Qwen3.5-0.8B/snapshots/tiny-stage-fixture";

fn add_ordinal_holes(input: &Path) -> Result<()> {
    let mut doc = json_file(input)?;
    let mut plan: LoweredCircuitPlan =
        serde_json::from_value(doc["lowered_circuit_plan_v2"].take())?;
    let mut circuit = plan.circuit.take().context("two signed receiver leaves")?;
    let payload = CartridgeBank::ModePayload(Mode::Read);
    for (name, bank) in [
        ("unobserved_orientation", CartridgeBank::OrientTrunk),
        ("unobserved_payload", payload),
    ] {
        let mut target = vec![0.; 32];
        target[28] = 1.;
        circuit = circuit.and(
            Locus::new()
                .drives(Organ::ResidualRotation {
                    layer: 0usize.into(),
                    target_dir: target,
                    angle: ChordalAngleRad::new(0.07),
                })
                .named(name)
                .mounted_on(HostSpan::dynamic_bank(bank)),
        );
        plan.fitting
            .as_mut()
            .context("fitting inventory")?
            .required_stages
            .insert(name.into());
    }
    let routing = plan
        .bank_routing
        .as_mut()
        .context("PostThinkDirect routing")?;
    ensure!(routing.declared_base_passthrough_banks.remove(&payload));
    routing.steered_banks.insert(payload);
    ensure!(
        circuit.capture_plan()?.stages.len() == 4,
        "expected two real and two unobserved stages"
    );
    plan.circuit = Some(circuit);
    doc["lowered_circuit_plan_v2"] = serde_json::to_value(plan)?;
    fs::write(input, serde_json::to_vec(&doc)?)?;
    Ok(())
}

fn two_room_capture(cli: &Path, bundle: &Path) -> Result<PathBuf> {
    fs::create_dir_all(bundle)?;
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()?;
    let scripts = repo.join("scripts");
    let checkpoint = bundle.join(CHECKPOINT);
    let mut generate =
        Command::new(std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into()));
    generate
        .env("PYTHONPATH", &scripts)
        .env("PORTIA_CLI_BIN", cli)
        .arg(scripts.join("tests/circuit_gpu_fitter/test_stage_forward.py"))
        .arg("--write-checkpoint")
        .arg(&checkpoint);
    command(generate)?;
    let source = bundle.join("capture.json");
    harvest_sql_roots(
        &repo,
        cli,
        &checkpoint,
        &source,
        "write_two_room_postthink_smoke_bank",
    )?;
    let (input, _) = write_plan(&source, bundle)?;
    add_ordinal_holes(&input)?;
    Ok(input.file_name().context("relative capture")?.into())
}

/// Trace requests through the genuine resident worker used by the public CLI.
fn traced_python(root: &Path) -> Result<PathBuf> {
    let path = root.join("record-worker-call");
    fs::write(
        &path,
        r#"#!/bin/sh
export OMP_NUM_THREADS="${PORTIA_TEST_WORKER_THREADS:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
if [ "$1" = "-m" ] && [ "$2" = "mech_interp.circuit_gpu_fitter" ]; then
    if [ "$3" = "--stdio" ]; then
        exec "$PORTIA_TEST_INTERPRETER" "$PORTIA_TEST_STAGE_TRACER" "$@"
    fi
    printf '%s\n' '{"event":"one_shot"}' >> "$PORTIA_TEST_STAGE_CALLS"
fi
exec "$PORTIA_TEST_INTERPRETER" "$@"
"#,
    )?;
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755))?;
    Ok(path)
}

struct Refit<'a> {
    root: &'a Path,
    cli: &'a Path,
    python: PathBuf,
    input_name: PathBuf,
}

impl Refit<'_> {
    fn command(&self, bundle: &Path, name: &str) -> (Command, PathBuf, PathBuf) {
        let out = self.root.join(format!("{name}.json"));
        let calls = self.root.join(format!("{name}.worker-calls"));
        let mut cmd = rapid(
            self.cli,
            &bundle.join(&self.input_name),
            &bundle.join(CHECKPOINT),
            &out,
        );
        cmd.current_dir(self.root)
            .env_remove("PORTIA_SCRIPTS_DIR")
            .env(
                "PORTIA_TEST_STAGE_TRACER",
                Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fit_fixtures/resident_trace.py"),
            )
            .arg("--stage-observation-cache")
            .arg(self.root.join("observation-cache"))
            .env("PORTIA_PYTHON", &self.python)
            .env(
                "PORTIA_TEST_INTERPRETER",
                std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into()),
            )
            .env("PORTIA_TEST_STAGE_CALLS", &calls);
        (cmd, out, calls)
    }
}

fn transaction(output: &Path) -> Result<PathBuf> {
    let mut tx = fs::read_dir(output.with_extension("json.fit"))?;
    let run = tx
        .next()
        .context("normal compile did not create a fit transaction")??
        .path();
    ensure!(tx.next().is_none(), "multiple transactions at fresh output");
    Ok(run)
}

fn calls(path: &Path) -> Result<BTreeSet<PathBuf>> {
    if !path.try_exists()? {
        return Ok(BTreeSet::new());
    }
    let log = fs::read_to_string(path)?;
    let events: Vec<Value> = log
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let starts: Vec<_> = events.iter().filter(|e| e["event"] == "start").collect();
    let [start] = starts.as_slice() else {
        anyhow::bail!("expected one resident fitter: {events:?}")
    };
    ensure!(
        start["scripts"].as_str().map(Path::new)
            == path.parent().map(|p| p.join("scripts")).as_deref(),
        "worker import escaped the hosted scripts"
    );
    ensure!(
        events
            .iter()
            .all(|e| e["pid"].is_u64() && e["pid"] == start["pid"]),
        "worker replaced or extra one-shot subprocess"
    );
    let paths: Vec<_> = events
        .iter()
        .filter(|e| e["op"] == "stage_forward")
        .map(|e| {
            e["request"]
                .as_str()
                .map(PathBuf::from)
                .context("missing forwarded request")
        })
        .collect::<Result<_>>()?;
    let loads = events.iter().filter(|e| e["event"] == "load").count();
    // The two rotation kernels need no checkpoint. A cache-only refit never loads it.
    ensure!(
        loads == if paths.is_empty() { 0 } else { 1 },
        "forwards made {loads} HF loads: {paths:?}"
    );
    ensure!(
        events.iter().any(|e| e["op"] == "fit"),
        "numerical fit did not use the resident worker"
    );
    let count = paths.len();
    let paths: BTreeSet<_> = paths.into_iter().collect();
    ensure!(
        count == paths.len(),
        "repeated physical forward for a single pass"
    );
    Ok(paths)
}

#[test]
fn eight_relocated_refits_reuse_physical_observations_and_keep_sparse_stage_ordinals() -> Result<()>
{
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let build_cli = Path::new(env!("CARGO_BIN_EXE_portia-cli"));
    let bin = root.join("bin");
    fs::create_dir(&bin)?;
    let cli = bin.join("portia-cli");
    if fs::hard_link(build_cli, &cli).is_err() {
        fs::copy(build_cli, &cli)?;
    }
    let scripts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts");
    let mut copy = Command::new("cp");
    copy.arg("-R").arg(&scripts).arg(root.join("scripts"));
    command(copy)?;
    let mut bundle = root.join("source");
    let fit = Refit {
        root,
        cli: &cli,
        python: traced_python(root)?,
        input_name: two_room_capture(build_cli, &bundle)?,
    };
    let capture_sha = Sha256::digest(fs::read(bundle.join(&fit.input_name))?);
    let mut measurements = BTreeMap::<String, (Value, Value)>::new();
    let mut first_passes = BTreeSet::new();
    let mut router_passes = BTreeSet::new();
    let mut router_inputs = BTreeMap::new();
    let mut programs = BTreeSet::new();
    let mut archive_name = None::<PathBuf>;
    let mut original_backend = None;
    for (i, (a, b)) in [0.056, 0.082]
        .into_iter()
        .flat_map(|a| [0.053, 0.063, 0.073, 0.083].map(|b| (a, b)))
        .enumerate()
    {
        let moved = root.join(format!("relocation-{i}"));
        fs::rename(&bundle, &moved)?;
        ensure!(!bundle.exists());
        bundle = moved;
        ensure!(Sha256::digest(fs::read(bundle.join(&fit.input_name))?) == capture_sha);
        let knobs = bundle.join("fit-knobs.json");
        fs::write(
            &knobs,
            serde_json::to_vec(&json!({"leaves":{
                (THOUGHT):{"angle_rad":a}, (ROUTER):{"angle_rad":b}
            }}))?,
        )?;
        let (mut cmd, output, log) = fit.command(&bundle, &format!("program-{i}"));
        cmd.arg("--fit-knobs").arg(&knobs);
        if let Some(archive) = &archive_name {
            cmd.arg("--stage-archive")
                .arg(bundle.join("original-observations").join(archive));
        } else {
            cmd.env("PORTIA_TEST_WORKER_THREADS", "2");
        }
        command(cmd)?;
        let published = json_file(&output)?;
        ensure!(
            published["compilation"].get("rapid_selection").is_none(),
            "fit knobs alone cannot invent an operator group selection"
        );
        let manifest = WireCartridgeManifestJson::from_json_str(&fs::read_to_string(&output)?)?;
        ensure!(
            programs.insert(manifest.physical_executable_sha256()?),
            "knobs produced identical installed bytes"
        );
        let banks = manifest
            .bank_release
            .as_ref()
            .context("both diagnostic banks")?;
        for active in [CartridgeBank::ThinkingStance, CartridgeBank::OrientTrunk] {
            ensure!(banks.resolve(active)? == active);
        }
        let report = manifest
            .compilation
            .as_ref()
            .and_then(|c| c.interference.as_ref())
            .context("missing stage proof")?;
        ensure!(report.allocated_groups == 4 && report.omitted_groups.len() == 2);
        ensure!(
            report.stages.iter().map(|s| s.stage_index).eq([1, 3]),
            "lost original receiver ordinals"
        );
        let digest = &report.stages[1].predecessor_inputs_sha256;
        if let Some(prior) = router_inputs.insert(i / 4, digest.clone()) {
            ensure!(prior == *digest);
        }
        let run = transaction(&output)?;
        let mut emitted = calls(&log)?;
        let mut ordinals = BTreeSet::new();
        for entry in fs::read_dir(&run)? {
            let path = entry?.path();
            if !path.join("observation.json").is_file() {
                continue;
            }
            let req_path = path.join("request.json");
            let request = json_file(&req_path)?;
            let response = json_file(&path.join("response.json"))?;
            let receipt = json_file(&path.join("observation.json"))?;
            let id = receipt["physical_sha256"]
                .as_str()
                .context("missing physical observation identity")?
                .to_owned();
            let first_use = !measurements.contains_key(&id);
            ensure!(
                emitted.remove(&req_path) == first_use,
                "{path:?}: physical cache and genuine worker calls disagree"
            );
            let checked = (
                receipt["request_sha256"].clone(),
                receipt["tensor_sha256"].clone(),
            );
            ensure!(
                checked.0 == response["request_sha256"]
                    && checked.1 == response["sidecar"]["sha256"]
            );
            if let Some(prior) = measurements.insert(id.clone(), checked.clone()) {
                ensure!(checked == prior);
            }
            if request["pass"] != "predecessors" {
                continue;
            }
            let ordinal = request["stage_index"]
                .as_u64()
                .context("stable stage ordinal")? as usize;
            let (layer, mounted, seen) = match ordinal {
                1 => (1, "substrate", &mut first_passes),
                3 => (2, "overlay", &mut router_passes),
                _ => anyhow::bail!("forwarded an uninhabited receiver {ordinal}"),
            };
            ensure!(ordinals.insert(ordinal));
            let backend = receipt["geometry"]["backend"]
                .as_str()
                .context("measured worker backend")?;
            if ordinal == 1 {
                ensure!(
                    original_backend
                        .get_or_insert_with(|| backend.to_owned())
                        .as_str()
                        == backend,
                    "detached original should preserve acquisition backend"
                );
            } else if i >= 4 {
                ensure!(
                    original_backend.as_deref() != Some(backend),
                    "changed ancestor needs a forward on the new backend"
                );
            }
            ensure!(request["mount"]["kind"] == mounted);
            let inputs = request["inputs"]
                .as_array()
                .context("missing receiver hooks")?;
            ensure!(!inputs.is_empty() && inputs.iter().all(|op| op["layer"] == layer));
            for op in inputs {
                let histories = op["history_indices"]
                    .as_array()
                    .context("unregistered receiver rows")?;
                ensure!(!histories.is_empty());
                for index in histories {
                    let h =
                        &request["histories"][index.as_u64().context("history ordinal")? as usize];
                    let bank = h["spans"]
                        .as_array()
                        .and_then(|s| s.last())
                        .context("physical receiver cursor")?;
                    ensure!(
                        bank["requested_bank"]
                            == if ordinal == 1 {
                                "ThinkingStance"
                            } else {
                                "OrientTrunk"
                            }
                    );
                }
            }
            seen.insert(id);
        }
        ensure!(emitted.is_empty(), "unreceipted physical forward");
        ensure!(ordinals == [1, 3].into());
        ensure!(
            first_passes.len() == 1 && router_passes.len() == 1 + i / 4,
            "stock A must be reused for all fits; B must be re-observed precisely when A changes"
        );
        if i == 0 {
            let archived = bundle.join("original-observations");
            fs::rename(run.join("stage-evidence"), &archived)?;
            let candidates = fs::read_dir(&archived)?.collect::<std::io::Result<Vec<_>>>()?;
            let names: Vec<_> = candidates
                .into_iter()
                .map(|e| e.file_name())
                .filter(|name| name.to_string_lossy().ends_with(".stage-evidence.json"))
                .collect();
            let [name] = names.as_slice() else {
                anyhow::bail!("expected one detached archive")
            };
            archive_name = Some(PathBuf::from(name.as_os_str()));

            // With no explicit import the identical program must reacquire its
            // stock input when PyTorch actually changes CPU execution profiles.
            let (mut local, output, log) = fit.command(&bundle, "changed-backend-no-archive");
            local.arg("--fit-knobs").arg(&knobs);
            command(local)?;
            let row = transaction(&output)?.join("stage-1-predecessors");
            ensure!(calls(&log)?.contains(&row.join("request.json")));
            let other = json_file(&row.join("observation.json"))?;
            ensure!(
                other["geometry"]["backend"].as_str().is_some()
                    && other["geometry"]["backend"].as_str() != original_backend.as_deref()
            );
            // Later refits can only discover old measurements through the
            // independently moved archive. New physical cache entries start empty.
            fs::rename(
                root.join("observation-cache"),
                root.join("first-backend-caches"),
            )?;
        }
    }
    ensure!(programs.len() == 8);
    ensure!(
        router_inputs[&0] != router_inputs[&1],
        "different installed thought writes produced identical router receiver rows"
    );
    check_bank_ablations(&fit, &bundle)?;
    Ok(())
}

fn check_bank_ablations(fit: &Refit<'_>, bundle: &Path) -> Result<()> {
    let thought = CartridgeBank::ThinkingStance;
    let router = CartridgeBank::OrientTrunk;
    // (0,0) was physically measured in the original unpatched two-room pass.
    let mut source = json_file(&bundle.join(&fit.input_name))?;
    let evidence: FitEvidence = serde_json::from_value(source["fit_evidence"].clone())?;
    for (name, expected) in [(THOUGHT, thought), (ROUTER, router)] {
        let ids = &evidence.physical_histories.rows[name];
        ensure!(!ids.is_empty());
        for id in ids {
            let history = &evidence.physical_histories.tapes[id.context("missing stock cursor")?];
            ensure!(
                history
                    .spans
                    .last()
                    .is_some_and(|span| span.requested_bank == expected)
                    && history.spans.iter().all(|s| s.bank == CartridgeBank::Base)
            );
        }
    }
    // (1,1) was fitted in each relocated run. The isolated B projection must
    // replay B's original history with A on Base, even though A >> B was authored.
    for (keep, name, disabled) in [(thought, THOUGHT, router), (router, ROUTER, thought)] {
        let (mut cmd, output, _) = fit.command(bundle, &format!("only-{name}"));
        cmd.args(["--enable", name, "--disable", disabled.wire_key()]);
        command(cmd)?;
        let published = json_file(&output)?;
        let m = WireCartridgeManifestJson::from_json_str(&fs::read_to_string(output)?)?;
        let routing = m
            .bank_release
            .as_ref()
            .context("single-bank switched publication")?;
        ensure!(
            routing.resolve(keep)? == keep && routing.resolve(disabled)? == CartridgeBank::Base
        );
        let proof = m
            .compilation
            .as_ref()
            .and_then(|r| r.interference.as_ref())
            .context("single-bank interference proof")?;
        let [stage] = proof.stages.as_slice() else {
            anyhow::bail!("expected only {keep}")
        };
        let selection = &published["compilation"]["rapid_selection"];
        ensure!(
            selection["enabled"] == json!([name])
                && selection["disabled"] == json!([disabled.wire_key()]),
            "lost the exact operator leaf and bank selectors: {selection}"
        );
        ensure!(
            selection["explicitly_selected_groups"] == json!(stage.receiver_groups)
                && selection["automatic_producers"] == json!([]),
            "a scheduling predecessor became a required producer: {selection}"
        );
        ensure!(
            stage.predecessor_groups.is_empty() && stage.predecessor_executable_sha256.is_none()
        );
    }
    let (mut empty, out, log) = fit.command(bundle, "empty");
    empty.args([
        "--disable",
        thought.wire_key(),
        "--disable",
        router.wire_key(),
    ]);
    let rejected = run_cpu(&mut empty)?;
    ensure!(
        !rejected.status.success() && !out.exists() && calls(&log)?.is_empty(),
        "a fully disabled Rapid candidate must fail before fitting"
    );

    // A real bus read has a required stamp axis; dropping this producer differs
    // from dropping an ordinary Seq predecessor. Use exactly the same public CLI.
    let mut plan: LoweredCircuitPlan =
        serde_json::from_value(source["lowered_circuit_plan_v2"].take())?;
    let bus = EpistemicBus::new(
        GqaWindow::before_gqa(2usize.into())?,
        NonEmptyHeads::try_new([0])?,
    );
    let angle = ChordalAngleRad::new(0.07);
    let a = bus
        .stamp(EpistemicAxis::Provenance, Locus::new(), angle)
        .named(THOUGHT)
        .mounted_on(HostSpan::dynamic_bank(thought));
    let b = bus
        .read(EpistemicAxis::Provenance, Locus::new(), angle)
        .named(ROUTER)
        .mounted_on(HostSpan::dynamic_bank(router));
    plan.circuit = Some(a.and(b));
    let routing = plan.bank_routing.as_mut().unwrap();
    routing.steered_banks = [thought, router].into();
    routing.declared_base_passthrough_banks = routing
        .protocol
        .reachable_banks()
        .difference(&routing.steered_banks)
        .copied()
        .collect();
    plan.fitting.as_mut().unwrap().required_stages = [THOUGHT.into(), ROUTER.into()].into();
    source["lowered_circuit_plan_v2"] = serde_json::to_value(plan)?;
    let hard_name = PathBuf::from("typed-bus.json");
    fs::write(bundle.join(&hard_name), serde_json::to_vec(&source)?)?;
    let hard = Refit {
        root: fit.root,
        cli: fit.cli,
        python: fit.python.clone(),
        input_name: hard_name,
    };
    let (mut cmd, out, log) = hard.command(bundle, "missing-required-stamp");
    cmd.args(["--enable", ROUTER, "--disable", THOUGHT]);
    let rejected = run_cpu(&mut cmd)?;
    let diagnostic = String::from_utf8_lossy(&rejected.stderr);
    ensure!(
        !rejected.status.success()
            && diagnostic.contains("explicitly disabled")
            && diagnostic.contains(THOUGHT)
            && diagnostic.contains(ROUTER)
            && !out.exists()
            && calls(&log)?.is_empty(),
        "wrong hard-input failure: {diagnostic}"
    );
    Ok(())
}
