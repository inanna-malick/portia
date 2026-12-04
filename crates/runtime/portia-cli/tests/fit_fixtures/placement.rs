//! Public live placement on a hybrid Qwen Post checkpoint and independent, matched SQLite worlds.
use super::*;
use portia_compiler::wire::{
    fitting::FitDisposition,
    placement::{
        OrganRole, PhysicalPlacementMeasurement, PlacementProbe, PlacementProfileReceipt,
        StagePlacement,
    },
};
use std::{
    io::{BufRead, BufReader, Write},
    process::{Child, ChildStdin, ChildStdout, Stdio},
    time::Instant,
};

fn timed<T>(phase: &str, run: impl FnOnce() -> Result<T>) -> Result<T> {
    let start = Instant::now();
    let value = run();
    eprintln!(
        "[six-layer-placement] {phase} {:.3}s",
        start.elapsed().as_secs_f64()
    );
    value.with_context(|| format!("six-layer placement {phase}"))
}

/// Reuse Python imports, not model state. Each verification opens a new real worker.
struct PlacementFixtureSession {
    child: Child,
    input: Option<ChildStdin>,
    output: BufReader<ChildStdout>,
}

impl PlacementFixtureSession {
    fn start(mut command: Command) -> Result<Self> {
        let mut child = command
            .arg("--placement-session")
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("HF_HUB_OFFLINE", "1")
            .env("PORTIA_DEVICE", "cpu")
            .env("PORTIA_DTYPE", "bf16")
            .env("PORTIA_ALLOW_WIND_TUNNEL", "1")
            .env("OMP_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let input = child
            .stdin
            .take()
            .context("missing placement fixture stdin")?;
        let output = BufReader::new(
            child
                .stdout
                .take()
                .context("missing placement fixture stdout")?,
        );
        Ok(Self {
            child,
            input: Some(input),
            output,
        })
    }

    fn request(&mut self, request: Value) -> Result<Value> {
        let input = self
            .input
            .as_mut()
            .context("placement fixture is already closed")?;
        serde_json::to_writer(&mut *input, &request)?;
        input.write_all(b"\n")?;
        input.flush()?;
        let mut line = String::new();
        ensure!(
            self.output.read_line(&mut line)? > 0,
            "placement fixture stopped during {request}"
        );
        let mut reply: Value = serde_json::from_str(&line)?;
        ensure!(
            reply["ok"] == true,
            "placement fixture rejected {request}: {}",
            reply["error"]
        );
        Ok(reply["result"].take())
    }

    fn finish(&mut self) -> Result<()> {
        drop(self.input.take());
        ensure!(
            self.child.wait()?.success(),
            "placement fixture did not exit cleanly"
        );
        Ok(())
    }
}

impl Drop for PlacementFixtureSession {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn frames(log: &Path) -> Result<Vec<Value>> {
    let contents = fs::read_to_string(log)?;
    Ok(contents
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?)
}

fn worker_probes(events: &[Value]) -> Result<BTreeSet<PlacementProbe>> {
    let mut probes = BTreeSet::new();
    for event in events.iter().filter(|e| e["op"] == "placement_probe") {
        let request = json_file(Path::new(
            event["request"].as_str().context("missing probe request")?,
        ))?;
        ensure!(
            probes.insert(serde_json::from_value(request["probe"].clone())?),
            "repeated a physical probe"
        );
    }
    Ok(probes)
}

fn clipboard_worlds(
    profile: &PlacementProfileReceipt,
    physical: &PhysicalFitHistories,
    name: &str,
) -> Result<()> {
    let rule = &profile
        .measurements
        .observations
        .iter()
        .find(|r| r.probe.rule.ends_with(name))
        .with_context(|| format!("missing {name} placement"))?
        .probe
        .rule;
    let cohort = profile
        .measurements
        .source
        .cohort(rule)
        .map_err(anyhow::Error::msg)?;
    let mut fit = BTreeSet::new();
    let mut guard = BTreeSet::new();
    for pairs in physical
        .semantic_twins
        .values()
        .filter_map(|t| t.sensors.get(rule))
    {
        for [on, off] in pairs {
            let (on, off) = (&physical.tapes[*on], &physical.tapes[*off]);
            ensure!(on.role == EvidenceRole::Positive && off.role == EvidenceRole::Negative);
            ensure!(on.world_id == off.world_id && on.fold == off.fold && on.spans != off.spans);
            match on.fold {
                EvidenceFold::Fit => fit.insert(on.world_id.clone()),
                EvidenceFold::Guard => guard.insert(on.world_id.clone()),
            };
        }
    }
    ensure!(
        fit.len() >= 2 && !guard.is_empty() && fit.is_disjoint(&guard),
        "missing independent {name} worlds"
    );
    ensure!(fit.iter().eq(&cohort.fit_worlds) && guard.iter().eq(&cohort.guard_worlds));
    Ok(())
}

#[path = "placement/compact.rs"]
mod compact;

const CHECKPOINT_PATH: &str = "models--Qwen--Qwen3.5-0.8B/snapshots/tiny-stage-fixture";

fn source_bundle(
    repo: &Path,
    operation: &str,
    source: &Path,
    target: &Path,
    checkpoint: Option<&Path>,
) -> Result<()> {
    let python = std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into());
    let mut tool = Command::new(python);
    tool.arg(repo.join("crates/runtime/portia-cli/tests/fit_fixtures/placement/bundle.py"))
        .arg(operation)
        .arg(source)
        .arg(target);
    if let Some(checkpoint) = checkpoint {
        tool.arg("--checkpoint").arg(checkpoint);
    }
    command(tool)?;
    Ok(())
}

fn make_checkpoint(
    fixture: &mut PlacementFixtureSession,
    root: &Path,
    lexicon: &Path,
) -> Result<PathBuf> {
    let checkpoint = root.join(CHECKPOINT_PATH);
    timed("create six-layer checkpoint", || {
        fixture
            .request(json!({"op":"write-checkpoint", "checkpoint":checkpoint, "lexicon":lexicon}))
    })?;
    Ok(checkpoint)
}

#[test]
#[ignore = "regenerates authenticated capture from real H=0 SQLite branches and stock Qwen"]
fn regenerate_six_layer_placement_source() -> Result<()> {
    let asset = PathBuf::from(
        std::env::var_os("PORTIA_PLACEMENT_WRITE_BUNDLE")
            .context("set PORTIA_PLACEMENT_WRITE_BUNDLE to the destination zip path")?,
    );
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let cli = Path::new(env!("CARGO_BIN_EXE_portia-cli"));
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()?;
    let bank = root.join("rooms.json");
    let lexicon = root.join("placement-source-lexicon.json");
    let mut fixture = PlacementFixtureSession::start(stage_fixture(&repo.join("scripts"), cli))?;
    timed("write signed SQLite bank", || {
        write_calibration_roots(&repo, "write_placement_twin_bank", &bank, Some(&lexicon))
    })?;
    let checkpoint = make_checkpoint(&mut fixture, root, &lexicon)?;
    fixture.finish()?;
    let capture = root.join("raw.json");
    let lab = lab_executable(&repo, cli)?;
    let mut nursery = stock_nursery(&repo, &lab, &checkpoint, &bank, 4);
    nursery.arg("--oracle-capture-out").arg(&capture).args([
        "--calibration-thinking-tokens",
        "6",
        "--jobs",
        "3",
        "--worker-sharing",
        "frontier-batch",
        "--max-batch-size",
        "3",
    ]);
    timed("capture signed RO/FK/Thinking histories", || {
        command(nursery)
    })?;
    let projected = root.join("capture.json");
    let projection = timed("project signed placement inputs", || {
        compact::project(&capture, &projected, &checkpoint)
    })?;
    ensure!(
        projection.projected_tapes < projection.source_tapes,
        "projection did not remove any redundant tapes"
    );
    eprintln!(
        "[six-layer-placement] projected {} of {} authenticated tapes",
        projection.projected_tapes, projection.source_tapes
    );
    source_bundle(&repo, "pack", &projected, &asset, Some(&checkpoint))?;
    Ok(())
}

#[test]
fn six_layer_post_capture_places_retained_stages() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let output = std::env::var_os("PORTIA_PLACEMENT_PROOF_OUT").map(PathBuf::from);
    let root = output.as_deref().unwrap_or_else(|| tmp.path());
    fs::create_dir_all(root)?;
    let cli = Path::new(env!("CARGO_BIN_EXE_portia-cli"));
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()?;
    let scripts = repo.join("scripts");
    let test_start = Instant::now();
    let mut fixture = PlacementFixtureSession::start(stage_fixture(&scripts, cli))?;
    // The archive contains only stock acquisition inputs. Both fits and
    // reloads run live against the independently authenticated checkpoint.
    let asset = repo.join("crates/runtime/portia-cli/tests/fit_fixtures/placement/source.zip");
    timed(
        "unpack stock checkpoint and signed RO/FK/Thinking histories",
        || source_bundle(&repo, "unpack", &asset, root, None),
    )?;
    let checkpoint = root.join(CHECKPOINT_PATH);
    let vocab = json_file(&checkpoint.join("stage_fixture.json"))?["token_ids"].clone();
    let capture = root.join("capture.json");
    let mode = CompilationMode::WindTunnelRapid;
    let (source, plan) =
        portia_sql::recipes::read_sql_fit_capture(&capture, Some(&checkpoint), mode)?;
    ensure!(source.placement_measurements.is_none());
    use portia_core::LayerAttentionKind::{FullGqa, GatedDeltaNet};
    ensure!(
        plan.target_layer == 4
            && plan.topology().layer_attention_kinds
                == [
                    FullGqa,
                    GatedDeltaNet,
                    GatedDeltaNet,
                    GatedDeltaNet,
                    GatedDeltaNet,
                    FullGqa
                ]
    );
    ensure!(plan
        .stance
        .as_ref()
        .and_then(|s| s.clipboard.as_ref())
        .is_some());
    let motors: Vec<_> = plan
        .circuit
        .leaves()
        .into_iter()
        .filter(|w| {
            matches!(
                w.requested_placement(),
                StagePlacement::ProfileGuided {
                    role: OrganRole::ActuatorTransmission,
                    ..
                }
            )
        })
        .collect();
    ensure!(
        motors.len() == 4
            && motors
                .iter()
                .all(|w| matches!(w.organ(), Organ::ResidualRotation { .. }))
    );
    let physical = &source.fit_evidence.physical_histories;
    let cold = plan
        .native_measurement_duties()
        .into_iter()
        .find(|leaf| leaf.duty == Some(portia_sql::recipes::SqlMeasurementDuty::ColdUninspectedHeadwind))
        .context("six-layer plan lacks the cold thinking-entry duty")?;
    let support = physical.entry_headwind_support.get(&cold.scoped)
        .context("missing cold entry support")?;
    for (fold, backgrounds) in [(EvidenceFold::Fit, 4), (EvidenceFold::Guard, 2)] {
        let counts = support.get(&fold).context("missing cold entry fold")?;
        ensure!(
            (counts.failed_worlds, counts.passed_worlds, counts.matched_worlds) == (backgrounds, 0, 0),
            "{fold:?} cold entry failure, pass and matched world counts"
        );
        ensure!(counts.disjoint_background_worlds == backgrounds, "{fold:?} cold control count");
    }
    ensure!(!physical.entry_headwinds.contains_key(&cold.scoped));
    ensure!(!physical.native_cursors.contains_key(&cold.scoped));
    let tape_tokens = physical
        .tapes
        .iter()
        .flat_map(|h| &h.spans)
        .map(|s| s.token_ids.len())
        .sum::<usize>();
    eprintln!(
        "[six-layer-placement] {} authenticated tapes, {tape_tokens} retained token IDs",
        physical.tapes.len()
    );
    let history = physical
        .semantic_twins
        .values()
        .flat_map(|t| &t.sensors)
        .filter(|(rule, _)| rule.ends_with("fk_restrict_read"))
        .flat_map(|(_, pairs)| pairs)
        .map(|[on, _]| &physical.tapes[*on])
        .find(|h| h.fold == EvidenceFold::Guard)
        .context("missing held-out FK decision")?;
    ensure!(history
        .spans
        .last()
        .is_some_and(|s| s.requested_bank == CartridgeBank::OrientTrunk));
    let cursor = root.join("guard.json");
    fs::write(&cursor, serde_json::to_vec(history)?)?;
    let python = refit::traced_python(root)?;
    let mut first_run = BTreeSet::new();
    for (name, orient) in [("thinking", false), ("both", true)] {
        let out = root.join(format!("{name}.json"));
        let log = root.join(format!("{name}.jsonl"));
        let mut compile = rapid(cli, &capture, &checkpoint, &out);
        compile
            .args(["--enable", "ThinkingStance", "--stage-observation-cache"])
            .arg(root.join("cache"));
        if orient {
            compile.args(["--enable", "OrientTrunk"]);
        }
        refit::trace(&mut compile, &python, &log);
        timed(&format!("compile {name}"), || command(compile))?;
        let events = frames(&log)?;
        let pids: BTreeSet<_> = events.iter().map(|e| e["pid"].as_u64()).collect();
        ensure!(pids.len() == 1 && !pids.contains(&None));
        ensure!(events.iter().filter(|e| e["event"] == "load").count() == 1);
        ensure!(events.iter().any(|e| e["op"] == "stage_forward"));
        let acquired = worker_probes(&events)?;
        let manifest = WireCartridgeManifestJson::from_json_str(&fs::read_to_string(&out)?)?;
        let release = manifest
            .bank_release
            .as_ref()
            .context("missing staged release")?;
        ensure!(release.resolve(CartridgeBank::ThinkingStance)? == CartridgeBank::ThinkingStance);
        ensure!(
            (release.resolve(CartridgeBank::OrientTrunk)? == CartridgeBank::OrientTrunk) == orient
        );
        let profile = manifest
            .placement_profile
            .as_ref()
            .context("missing placement profile")?;
        profile.validate().map_err(anyhow::Error::msg)?;
        let receipt = manifest
            .compilation
            .as_ref()
            .context("missing compilation receipt")?;
        let deployed = receipt
            .interference
            .as_ref()
            .context("missing deployed BF16 comparison")?;
        ensure!(
            !deployed.stages.is_empty()
                && deployed
                    .stages
                    .iter()
                    .all(|stage| stage.max_bf16_input_delta == 0.0),
            "{name} deployed receiver inputs drifted from isolated BF16 inputs: {:?}",
            deployed
                .stages
                .iter()
                .map(|s| (s.stage_index, s.max_bf16_input_delta))
                .collect::<Vec<_>>()
        );
        if orient {
            ensure!(
                deployed
                    .stages
                    .iter()
                    .any(|stage| stage.deployed_groups != stage.predecessor_groups),
                "Both never measured a distinct deployed projection"
            );
        }
        let measured: BTreeSet<_> = profile
            .measurements
            .observations
            .iter()
            .map(|r| r.probe.clone())
            .collect();
        ensure!(
            first_run.is_subset(&measured),
            "widening the bank selection lost a registered physical probe"
        );
        let new: BTreeSet<_> = measured.difference(&first_run).cloned().collect();
        ensure!(
            new.is_subset(&acquired) && !new.is_empty(),
            "expected fresh probes for {new:?}, observed {acquired:?}"
        );
        ensure!(
            acquired.is_disjoint(&first_run),
            "widening selection repeated a measured Thinking placement probe"
        );
        if !orient {
            first_run = measured.clone();
        }
        for (suffix, enabled) in [
            ("recognize_completed_thought", true),
            ("emit_think_close/turn_0", true),
            ("emit_think_close/turn_1", true),
            ("fk_restrict_read", orient),
            ("rule_evidence_reader", orient),
            ("R8a_write_target_row/turn_0", orient),
            ("R8a_write_target_row/turn_1", orient),
        ] {
            ensure!(
                measured.iter().any(|p| p.rule.ends_with(suffix)) == enabled,
                "unexpected {suffix} placement in {name}"
            );
        }
        if orient {
            clipboard_worlds(profile, physical, "fk_restrict_read")?;
            ensure!(!measured.iter().any(|p| p.rule.contains("read_only")));
        }
        let mut motor_layers = BTreeMap::<&str, BTreeSet<usize>>::new();
        for row in &profile.measurements.observations {
            let rule = row.probe.rule.as_str();
            ensure!(
                matches!(
                    receipt.stages.get(rule),
                    Some(FitDisposition::Fitted { .. })
                ),
                "unfitted {rule}"
            );
            if row
                .rejects_readability(&profile.measurements.source)
                .map_err(anyhow::Error::msg)?
            {
                let chosen = profile
                    .leaves
                    .iter()
                    .find(|leaf| leaf.rule == rule)
                    .context("missing chosen leaf")?;
                let alternative = &profile.feasible[profile.selected];
                ensure!(
                    alternative.probes.iter().flatten().all(|&id| profile
                        .measurements
                        .observations[id]
                        .probe
                        != row.probe),
                    "selected Guard-rejected {rule} at {}",
                    chosen.chosen
                );
                continue;
            }
            match &row.measurement {
                PhysicalPlacementMeasurement::Readability { worlds, .. }
                | PhysicalPlacementMeasurement::PairedReadability { worlds, .. } => {
                    let cohort = profile
                        .measurements
                        .source
                        .cohort(rule)
                        .map_err(anyhow::Error::msg)?;
                    let floor =
                        if rule.ends_with("fk_restrict_read") {
                            0.1
                        } else {
                            0.0
                        };
                    ensure!(
                        cohort
                            .guard_worlds
                            .iter()
                            .all(
                                |w| worlds[w].positive_projection - worlds[w].negative_projection
                                    > floor
                            ),
                        "held-out {rule} readout did not separate the observed arms"
                    );
                    if rule.ends_with("recognize_completed_thought") {
                        ensure!(worlds.contains_key(&history.world_id));
                    }
                }
                PhysicalPlacementMeasurement::DegenerateReadability => {
                    unreachable!("a degenerate sensor is rejected")
                }
                PhysicalPlacementMeasurement::ActuatorTransmission {
                    worlds,
                    angle_rad,
                    promote_token,
                    ..
                } => {
                    ensure!(
                        row.upstream_executable_sha256.is_some()
                            && !row.probe.predecessor_groups.is_empty(),
                        "lost the fitted precursor for {rule}"
                    );
                    ensure!((angle_rad.to_degrees() - 4.).abs() < 1e-5);
                    let target = if rule.contains("emit_think_close/") {
                        "</think>"
                    } else {
                        " Write]"
                    };
                    ensure!(
                        vocab[target][0] == *promote_token,
                        "{rule} rotated toward a different token"
                    );
                    for (world, m) in worlds {
                        ensure!(
                            m.turn_margin > m.stock_margin && m.turn_margin > m.sham_margin,
                            "{rule} at layer {} did not improve on stock and sham in {world}",
                            row.probe.site.layer.get()
                        );
                    }
                    motor_layers
                        .entry(rule)
                        .or_default()
                        .insert(row.probe.site.layer.get());
                }
            }
        }
        for (rule, layers) in motor_layers {
            let expected = if rule.ends_with("turn_0") {
                [2, 3]
            } else {
                [3, 4]
            };
            ensure!(
                layers == BTreeSet::from(expected),
                "missing candidate layers for {rule}: {layers:?}"
            );
        }
        let loaded = timed(&format!("reload {name}"), || {
            fixture.request(json!({
                "op":"verify-history", "history":cursor, "checkpoint":checkpoint, "cartridge":out,
                "bank":if orient { "OrientTrunk" } else { "ThinkingStance" },
            }))
        })?;
        ensure!(loaded["verified_bank_release_sha256"] == release.replay_sha256);
        ensure!(
            loaded["effective_banks"]
                .as_array()
                .context("missing KV bank sequence")?
                .iter()
                .any(|bank| bank == "OrientTrunk")
                == orient
        );
        if orient {
            fixture.finish()?;
            let layout = portia_compiler::lowering::online::OnlineLayout::for_plan(
                plan.lowered(),
                &source.fit_evidence,
                &profile.measurements.source.checkpoint_revision,
                manifest.base_intermediate_size,
                manifest.widened_slots,
                Some(&profile.measurements),
            )?
            .context("missing online placement layout")?;
            let select = |bank: &str| portia_compiler::cartridge_compile::gpu_fit::FitSelection {
                enable: BTreeSet::from([bank.into()]),
                ..Default::default()
            };
            let thinking = layout
                .pending_placement(mode, &select("ThinkingStance"))?
                .context("missing Thinking placement")?;
            let projected = thinking
                .supplied_measurements()?
                .context("missing unchanged Thinking measurements")?;
            ensure!(
                projected
                    .observations
                    .iter()
                    .map(|r| r.probe.clone())
                    .collect::<BTreeSet<_>>()
                    == first_run
            );
            thinking
                .resolve(Some(&projected))?
                .placement_profile
                .context("missing projected profile")?
                .validate()
                .map_err(anyhow::Error::msg)?;
            let orient_only = layout
                .pending_placement(mode, &select("OrientTrunk"))?
                .context("missing Orient placement")?;
            let probes = &orient_only.candidates().probes;
            let mut sites = BTreeSet::new();
            ensure!(
                probes.iter().all(|p| sites.insert((&p.rule, p.site))),
                "moving an omitted Thinking turn duplicated a physical Orient probe"
            );
            ensure!(probes.iter().any(|p| p.rule.ends_with("fk_restrict_read")));
            ensure!(probes
                .iter()
                .all(|p| !first_run.iter().any(|t| t.rule == p.rule)));
            ensure!(probes
                .iter()
                .any(|p| p.rule.contains("R8a_write_target_row/") && !measured.contains(p)));
            ensure!(
                orient_only.supplied_measurements()?.is_none(),
                "reused R8a scores after removing a mounted predecessor"
            );
            let evidence = refit::transaction(&out)?.join("stage-evidence");
            let index = fs::read_dir(evidence)?
                .collect::<std::io::Result<Vec<_>>>()?
                .into_iter()
                .find(|f| {
                    f.file_name()
                        .to_string_lossy()
                        .ends_with(".stage-evidence.json")
                })
                .context("missing detached stage archive")?
                .path();
            let frozen = root.join("frozen.json");
            let log = root.join("frozen.jsonl");
            let mut replay = rapid(cli, &capture, &checkpoint, &frozen);
            replay.arg("--stage-archive").arg(index);
            refit::trace(&mut replay, &python, &log);
            timed("frozen replay with no worker", || command(replay))?;
            let copied = WireCartridgeManifestJson::from_json_str(&fs::read_to_string(frozen)?)?;
            ensure!(copied.placement_profile == manifest.placement_profile);
            ensure!(copied.physical_executable_sha256()? == manifest.physical_executable_sha256()?);
            let numerical = receipt.numerical.as_ref().context("missing Fisher fit")?;
            ensure!(
                copied
                    .compilation
                    .as_ref()
                    .and_then(|r| r.numerical.as_ref())
                    == Some(numerical)
            );
            ensure!(
                copied
                    .compilation
                    .as_ref()
                    .and_then(|r| r.interference.as_ref())
                    == Some(deployed)
            );
            ensure!(!log.exists(), "frozen reproduction started a fitter");
        }
    }
    eprintln!(
        "[six-layer-placement] total {:.3}s",
        test_start.elapsed().as_secs_f64()
    );
    Ok(())
}
