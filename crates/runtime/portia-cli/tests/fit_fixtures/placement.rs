//! Exercise profile-guided placement on harvested, independently replayable Post thought cursors.
use super::*;
use portia_compiler::wire::placement::PhysicalPlacementMeasurement;

fn frames(log: &Path) -> Result<Vec<Value>> {
    let contents = fs::read_to_string(log)?;
    Ok(contents.lines().map(serde_json::from_str).collect::<Result<_, _>>()?)
}

#[test]
fn six_layer_post_capture_places_retained_stages() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let output = std::env::var_os("PORTIA_PLACEMENT_PROOF_OUT").map(PathBuf::from);
    let root = output.as_deref().unwrap_or_else(|| tmp.path());
    fs::create_dir_all(root)?;
    let cli = Path::new(env!("CARGO_BIN_EXE_portia-cli"));
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..").canonicalize()?;
    let scripts = repo.join("scripts");
    let fixture = || stage_fixture(&scripts, cli);
    let checkpoint = root.join("models--Qwen--Qwen3.5-0.8B/snapshots/tiny-stage-fixture");
    let mut create = fixture();
    create.arg("--write-checkpoint").arg(&checkpoint).args(["--separable-router", "--full-layers", "6"]);
    command(create)?;
    let bank = root.join("rooms.json");
    write_calibration_roots(&repo, "write_two_dispatch_root_postthink_bank", &bank, None)?;
    let capture = root.join("capture.json");
    let lab = lab_executable(&repo, cli)?;
    let mut nursery = stock_nursery(&repo, &lab, &checkpoint, &bank, 4);
    nursery.arg("--oracle-capture-out").arg(&capture).args(["--calibration-thinking-tokens", "6"]);
    command(nursery)?;
    let source = portia_sql::recipes::read_sql_capture(&capture)?;
    ensure!(source.placement_measurements.is_none());
    let history = source.fit_evidence.physical_histories.tapes.iter().find(|h|
        h.fold == EvidenceFold::Guard && h.role == EvidenceRole::Positive &&
        h.spans.last().is_some_and(|s| s.requested_bank == CartridgeBank::ThinkingStance)
    ).context("missing registered held-out thought")?;
    let cursor = root.join("guard.json");
    fs::write(&cursor, serde_json::to_vec(history)?)?;
    let python = refit::traced_python(root)?;
    for (name, orient) in [("thinking", false), ("both", true)] {
        let out = root.join(format!("{name}.json"));
        let log = root.join(format!("{name}.jsonl"));
        let mut compile = rapid(cli, &capture, &checkpoint, &out);
        compile.args(["--enable", "ThinkingStance", "--stage-observation-cache"]).arg(root.join("cache"));
        if orient {
            compile.args(["--enable", "OrientTrunk"]);
        }
        refit::trace(&mut compile, &python, &log);
        command(compile)?;
        let events = frames(&log)?;
        let pids: BTreeSet<_> = events.iter().map(|e| e["pid"].as_u64()).collect();
        ensure!(pids.len() == 1 && !pids.contains(&None));
        ensure!(events.iter().filter(|e| e["event"] == "load").count() == 1);
        ensure!(events.iter().any(|e| e["op"] == "stage_forward"));
        if !orient {
            ensure!(events.iter().any(|e| e["op"] == "placement_probe"));
        }
        let manifest = WireCartridgeManifestJson::from_json_str(&fs::read_to_string(&out)?)?;
        let release = manifest.bank_release.as_ref().context("missing staged release")?;
        ensure!(release.resolve(CartridgeBank::ThinkingStance)? == CartridgeBank::ThinkingStance);
        ensure!((release.resolve(CartridgeBank::OrientTrunk)? == CartridgeBank::OrientTrunk) == orient);
        let profile = manifest.placement_profile.as_ref().context("missing placement profile")?;
        profile.validate().map_err(anyhow::Error::msg)?;
        ensure!(profile.measurements.source.guard_worlds.contains(&history.world_id));
        let mut sensors = 0;
        let mut motor_layers = BTreeSet::new();
        for row in &profile.measurements.observations {
            match &row.measurement {
                PhysicalPlacementMeasurement::Readability { worlds, .. } => {
                    ensure!(worlds.contains_key(&history.world_id));
                    sensors += 1;
                }
                PhysicalPlacementMeasurement::ActuatorTransmission { worlds, angle_rad, .. } => {
                    ensure!(row.upstream_executable_sha256.is_some(), "lost the fitted thinking precursor for {}", row.probe.rule);
                    ensure!((angle_rad.to_degrees() - 4.).abs() < 1e-5);
                    ensure!(worlds.values().any(|m| m.stock_margin != m.turn_margin && m.turn_margin != m.sham_margin));
                    motor_layers.insert(row.probe.site.layer.get());
                }
            }
        }
        ensure!(sensors > 0 && motor_layers == BTreeSet::from([2, 3, 4]));
        let mut reload = fixture();
        reload.env("PORTIA_ALLOW_WIND_TUNNEL", "1").arg("--verify-history").arg(&cursor)
            .arg("--checkpoint").arg(&checkpoint).arg("--cartridge").arg(&out);
        let loaded: Value = serde_json::from_slice(&command(reload)?)?;
        ensure!(loaded["verified_bank_release_sha256"] == release.replay_sha256);
        if !orient {
            let evidence = refit::transaction(&out)?.join("stage-evidence");
            let index = fs::read_dir(evidence)?.collect::<std::io::Result<Vec<_>>>()?.into_iter()
                .find(|f| f.file_name().to_string_lossy().ends_with(".stage-evidence.json"))
                .context("missing detached stage archive")?.path();
            let frozen = root.join("frozen.json");
            let log = root.join("frozen.jsonl");
            let mut replay = rapid(cli, &capture, &checkpoint, &frozen);
            replay.arg("--stage-archive").arg(index);
            refit::trace(&mut replay, &python, &log);
            command(replay)?;
            let copied = WireCartridgeManifestJson::from_json_str(&fs::read_to_string(frozen)?)?;
            ensure!(copied.placement_profile == manifest.placement_profile);
            ensure!(copied.physical_executable_sha256()? == manifest.physical_executable_sha256()?);
            let numerical = manifest.compilation.as_ref().and_then(|r| r.numerical.as_ref()).context("missing Fisher fit")?;
            ensure!(copied.compilation.as_ref().and_then(|r| r.numerical.as_ref()) == Some(numerical));
            ensure!(!log.exists(), "frozen reproduction started a fitter");
        }
    }
    // All the profiled leaves in this six-layer circuit belong to the thinking exit.
    // A different Rapid selection must also succeed when its candidate set is empty.
    let out = root.join("orient.json");
    let log = root.join("orient.jsonl");
    let mut orient = rapid(cli, &capture, &checkpoint, &out);
    orient.args(["--enable", "OrientTrunk", "--stage-observation-cache"]).arg(root.join("cache"));
    refit::trace(&mut orient, &python, &log);
    command(orient)?;
    let manifest = WireCartridgeManifestJson::from_json_str(&fs::read_to_string(out)?)?;
    ensure!(manifest.placement_profile.as_ref().is_none_or(|p| p.measurements.observations.is_empty()));
    ensure!(!log.exists() || frames(&log)?.iter().all(|e| e["op"] != "placement_probe"));
    Ok(())
}
