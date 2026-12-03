//! Public live placement on a hybrid Qwen Post checkpoint and independent, matched SQLite worlds.
use super::*;
use portia_compiler::wire::{
    fitting::FitDisposition,
    placement::{OrganRole, PhysicalPlacementMeasurement, PlacementProbe, PlacementProfileReceipt, StagePlacement},
};

fn frames(log: &Path) -> Result<Vec<Value>> {
    let contents = fs::read_to_string(log)?;
    Ok(contents.lines().map(serde_json::from_str).collect::<Result<_, _>>()?)
}

fn worker_probes(events: &[Value]) -> Result<BTreeSet<PlacementProbe>> {
    let mut probes = BTreeSet::new();
    for event in events.iter().filter(|e| e["op"] == "placement_probe") {
        let request = json_file(Path::new(event["request"].as_str().context("missing probe request")?))?;
        ensure!(probes.insert(serde_json::from_value(request["probe"].clone())?), "repeated a physical probe");
    }
    Ok(probes)
}

fn clipboard_worlds(
    profile: &PlacementProfileReceipt, physical: &PhysicalFitHistories, name: &str,
) -> Result<BTreeSet<String>> {
    let rule = &profile.measurements.observations.iter().find(|r| r.probe.rule.ends_with(name))
        .with_context(|| format!("missing {name} placement"))?.probe.rule;
    let cohort = profile.measurements.source.cohort(rule).map_err(anyhow::Error::msg)?;
    let mut fit = BTreeSet::new();
    let mut guard = BTreeSet::new();
    for pairs in physical.semantic_twins.values().filter_map(|t| t.sensors.get(rule)) {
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
    ensure!(fit.len() >= 2 && !guard.is_empty() && fit.is_disjoint(&guard), "missing independent {name} worlds");
    ensure!(fit.iter().eq(&cohort.fit_worlds) && guard.iter().eq(&cohort.guard_worlds));
    Ok(fit.union(&guard).cloned().collect())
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
    create.arg("--write-checkpoint").arg(&checkpoint).arg("--hybrid-placement");
    command(create)?;
    let vocab = json_file(&checkpoint.join("stage_fixture.json"))?["token_ids"].clone();
    let bank = root.join("rooms.json");
    write_calibration_roots(&repo, "write_placement_twin_bank", &bank, None)?;
    let capture = root.join("capture.json");
    let lab = lab_executable(&repo, cli)?;
    let mut nursery = stock_nursery(&repo, &lab, &checkpoint, &bank, 4);
    nursery.arg("--oracle-capture-out").arg(&capture)
        .args(["--calibration-thinking-tokens", "6", "--jobs", "3", "--worker-sharing", "process-per-job"]);
    command(nursery)?;
    let mode = CompilationMode::WindTunnelRapid;
    let (source, plan) = portia_sql::recipes::read_sql_fit_capture(&capture, Some(&checkpoint), mode)?;
    ensure!(source.placement_measurements.is_none());
    use portia_core::LayerAttentionKind::{FullGqa, GatedDeltaNet};
    ensure!(plan.target_layer == 4 && plan.topology().layer_attention_kinds
        == [FullGqa, GatedDeltaNet, GatedDeltaNet, GatedDeltaNet, GatedDeltaNet, FullGqa]);
    ensure!(plan.stance.as_ref().and_then(|s| s.clipboard.as_ref()).is_some());
    let motors: Vec<_> = plan.circuit.leaves().into_iter().filter(|w| matches!(
        w.requested_placement(), StagePlacement::ProfileGuided { role: OrganRole::ActuatorTransmission, .. }
    )).collect();
    ensure!(motors.len() == 4 && motors.iter().all(|w| matches!(w.organ(), Organ::ResidualRotation { .. })));
    let physical = &source.fit_evidence.physical_histories;
    let history = physical.semantic_twins.values().flat_map(|t| &t.sensors)
        .filter(|(rule, _)| rule.ends_with("read_only_read")).flat_map(|(_, pairs)| pairs)
        .map(|[on, _]| &physical.tapes[*on]).find(|h| h.fold == EvidenceFold::Guard)
        .context("missing held-out access decision")?;
    ensure!(history.spans.last().is_some_and(|s| s.requested_bank == CartridgeBank::OrientTrunk));
    let cursor = root.join("guard.json");
    fs::write(&cursor, serde_json::to_vec(history)?)?;
    let python = refit::traced_python(root)?;
    let mut first_run = BTreeSet::new();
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
        let acquired = worker_probes(&events)?;
        let manifest = WireCartridgeManifestJson::from_json_str(&fs::read_to_string(&out)?)?;
        let release = manifest.bank_release.as_ref().context("missing staged release")?;
        ensure!(release.resolve(CartridgeBank::ThinkingStance)? == CartridgeBank::ThinkingStance);
        ensure!((release.resolve(CartridgeBank::OrientTrunk)? == CartridgeBank::OrientTrunk) == orient);
        let profile = manifest.placement_profile.as_ref().context("missing placement profile")?;
        profile.validate().map_err(anyhow::Error::msg)?;
        let receipt = manifest.compilation.as_ref().context("missing compilation receipt")?;
        let measured: BTreeSet<_> = profile.measurements.observations.iter().map(|r| r.probe.clone()).collect();
        ensure!(first_run.is_subset(&measured), "widening the bank selection lost a registered physical probe");
        let new: BTreeSet<_> = measured.difference(&first_run).cloned().collect();
        ensure!(new.is_subset(&acquired) && !new.is_empty(), "expected fresh probes for {new:?}, observed {acquired:?}");
        if !orient { first_run = measured.clone(); }
        for (suffix, enabled) in [
            ("recognize_completed_thought", true), ("emit_think_close/turn_0", true), ("emit_think_close/turn_1", true),
            ("read_only_read", orient), ("fk_restrict_read", orient), ("rule_evidence_reader", orient),
            ("R8a_write_target_row/turn_0", orient), ("R8a_write_target_row/turn_1", orient),
        ] {
            ensure!(measured.iter().any(|p| p.rule.ends_with(suffix)) == enabled, "unexpected {suffix} placement in {name}");
        }
        if orient {
            let ro = clipboard_worlds(profile, physical, "read_only_read")?;
            let fk = clipboard_worlds(profile, physical, "fk_restrict_read")?;
            ensure!(ro.is_disjoint(&fk), "clipboard rules reused worlds");
        }
        let mut motor_layers = BTreeMap::<&str, BTreeSet<usize>>::new();
        for row in &profile.measurements.observations {
            let rule = row.probe.rule.as_str();
            ensure!(matches!(receipt.stages.get(rule), Some(FitDisposition::Fitted { .. })), "unfitted {rule}");
            if row.rejects_readability(&profile.measurements.source).map_err(anyhow::Error::msg)? {
                let chosen = profile.leaves.iter().find(|leaf| leaf.rule == rule).context("missing chosen leaf")?;
                let alternative = &profile.feasible[profile.selected];
                ensure!(alternative.probes.iter().flatten().all(|&id| profile.measurements.observations[id].probe != row.probe),
                    "selected Guard-rejected {rule} at {}", chosen.chosen);
                continue;
            }
            match &row.measurement {
                PhysicalPlacementMeasurement::Readability { worlds, .. }
                | PhysicalPlacementMeasurement::PairedReadability { worlds, .. } => {
                    let cohort = profile.measurements.source.cohort(rule).map_err(anyhow::Error::msg)?;
                    let floor = if rule.ends_with("read_only_read") || rule.ends_with("fk_restrict_read") { 0.1 } else { 0.0 };
                    ensure!(cohort.guard_worlds.iter().all(|w| worlds[w].positive_projection - worlds[w].negative_projection > floor),
                        "held-out {rule} readout did not separate the observed arms");
                    if rule.ends_with("recognize_completed_thought") { ensure!(worlds.contains_key(&history.world_id)); }
                }
                PhysicalPlacementMeasurement::DegenerateReadability => unreachable!("a degenerate sensor is rejected"),
                PhysicalPlacementMeasurement::ActuatorTransmission { worlds, angle_rad, promote_token, .. } => {
                    ensure!(row.upstream_executable_sha256.is_some() && !row.probe.predecessor_groups.is_empty(),
                        "lost the fitted precursor for {rule}");
                    ensure!((angle_rad.to_degrees() - 4.).abs() < 1e-5);
                    let target = if rule.contains("emit_think_close/") { "</think>" } else { " WRITE]" };
                    ensure!(vocab[target][0] == *promote_token, "{rule} rotated toward a different token");
                    for (world, m) in worlds {
                        ensure!(m.turn_margin > m.stock_margin && m.turn_margin > m.sham_margin,
                            "{rule} at layer {} did not improve on stock and sham in {world}", row.probe.site.layer.get());
                    }
                    motor_layers.entry(rule).or_default().insert(row.probe.site.layer.get());
                }
            }
        }
        for (rule, layers) in motor_layers {
            let expected = if rule.ends_with("turn_0") { [2, 3] } else { [3, 4] };
            ensure!(layers == BTreeSet::from(expected), "missing candidate layers for {rule}: {layers:?}");
        }
        let mut reload = fixture();
        reload.env("PORTIA_ALLOW_WIND_TUNNEL", "1").arg("--verify-history").arg(&cursor)
            .args(["--bank", if orient { "OrientTrunk" } else { "ThinkingStance" }])
            .arg("--checkpoint").arg(&checkpoint).arg("--cartridge").arg(&out);
        let loaded: Value = serde_json::from_slice(&command(reload)?)?;
        ensure!(loaded["verified_bank_release_sha256"] == release.replay_sha256);
        ensure!(loaded["effective_banks"].as_array().context("missing KV bank sequence")?
            .iter().any(|bank| bank == "OrientTrunk") == orient);
        if orient {
            let layout = portia_compiler::lowering::online::OnlineLayout::for_plan(
                plan.lowered(), &source.fit_evidence, &profile.measurements.source.checkpoint_revision,
                manifest.base_intermediate_size, manifest.widened_slots, Some(&profile.measurements),
            )?.context("missing online placement layout")?;
            let select = |bank: &str| portia_compiler::cartridge_compile::gpu_fit::FitSelection {
                enable: BTreeSet::from([bank.into()]), ..Default::default()
            };
            let thinking = layout.pending_placement(mode, &select("ThinkingStance"))?.context("missing Thinking placement")?;
            let projected = thinking.supplied_measurements()?.context("missing unchanged Thinking measurements")?;
            ensure!(projected.observations.iter().map(|r| r.probe.clone()).collect::<BTreeSet<_>>() == first_run);
            thinking.resolve(Some(&projected))?.placement_profile.context("missing projected profile")?
                .validate().map_err(anyhow::Error::msg)?;
            let orient_only = layout.pending_placement(mode, &select("OrientTrunk"))?.context("missing Orient placement")?;
            let probes = &orient_only.candidates().probes;
            let mut sites = BTreeSet::new();
            ensure!(probes.iter().all(|p| sites.insert((&p.rule, p.site))),
                "moving an omitted Thinking turn duplicated a physical Orient probe");
            ensure!(probes.iter().any(|p| p.rule.ends_with("read_only_read")));
            ensure!(probes.iter().all(|p| !first_run.iter().any(|t| t.rule == p.rule)));
            ensure!(probes.iter().any(|p| p.rule.contains("R8a_write_target_row/") && !measured.contains(p)));
            ensure!(orient_only.supplied_measurements()?.is_none(), "reused R8a scores after removing a mounted predecessor");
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
            let numerical = receipt.numerical.as_ref().context("missing Fisher fit")?;
            ensure!(copied.compilation.as_ref().and_then(|r| r.numerical.as_ref()) == Some(numerical));
            ensure!(!log.exists(), "frozen reproduction started a fitter");
        }
    }
    Ok(())
}
