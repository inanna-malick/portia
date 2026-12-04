//! Stock live rollout → historical SQL counterfactual → fitted and loaded Read receiver.
use super::*;
use portia_compiler::cartridge_compile::gpu_fit::{PayloadCorrectionDuty, PayloadForkSource};
use portia_core::{relay::RelayPhase, Mode};
use portia_runtime::{EpisodeSpanKind, EpisodeWireSpan};
use sha2::{Digest, Sha256};

fn digest(bytes: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Reconstruct the pivot from the live receipt, independently of the fit archive's tape.
fn check_fork(
    bank: &Value,
    report: &Value,
    witness: &PayloadForkSource,
    history: &CaptureHistory,
) -> Result<Value> {
    let tree = bank["trees"]
        .as_array()
        .context("bank trees")?
        .iter()
        .find(|t| t["tree_id"] == witness.tree_id)
        .context("fork tree missing from source bank")?;
    let reference = tree["nodes"][0]["oracle"]["read_query"]["reference_sql"]
        .as_str()
        .context("root Read oracle")?;
    let episode = &report["episodes"][0];
    let room = &episode["nodes"][0];
    ensure!(
        episode["tree_id"] == witness.tree_id
            && room["node_id"] == witness.node_id
            && room["rollout"]["transcript_sha256"] == witness.transcript_sha256
            && report["bank_content_sha256"] == witness.bank_sha256
    );
    let turns = room["turns"].as_array().context("live turns")?;
    let observed = turns[witness.turn_index]["action"]["sql"]
        .as_str()
        .context("sampled Read")?;
    let commit = &turns
        .get(witness.turn_index + 1)
        .context("uncommitted cursor")?["action"];
    ensure!(
        turns[witness.turn_index]["action"]["mode"] == "read"
            && commit["mode"] == "result"
            && commit["payload"]["verified_sql"] == observed
            && witness.property == "requested_read_relation"
            && witness.allowed_tokens >= 2
            && witness.observed_sql_sha256 == digest(observed)
            && witness.reference_sql_sha256 == digest(reference)
    );
    let spans: Vec<EpisodeWireSpan> = serde_json::from_value(room["rollout"]["spans"].clone())?;
    let body: Vec<_> = spans
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            matches!(s.kind,
        EpisodeSpanKind::AssistantRelaySpan { turn_index, phase: RelayPhase::PayloadBody, .. }
        if turn_index == witness.turn_index)
        })
        .collect();
    ensure!(body.iter().all(|(_, s)| s.token_ids.len() == 1));
    let position = witness.payload_token_index;
    let &(pivot, sampled) = body
        .get(position)
        .context("payload fork ordinal outside consumed body")?;
    ensure!(
        position > 0
            && sampled.token_ids == [witness.pair.sampled.get()]
            && body[..=position]
                .iter()
                .all(|(_, s)| s.requested_bank == CartridgeBank::ModePayload(Mode::Read))
    );
    let wire: String = body.iter().map(|(_, s)| s.text.as_str()).collect();
    let common: String = body[..position]
        .iter()
        .map(|(_, s)| s.text.as_str())
        .collect();
    ensure!(
        !common.is_empty()
            && reference.starts_with(&common)
            && common.len() == witness.payload_byte_offset
    );
    let settled: Vec<EpisodeWireSpan> = serde_json::from_value(room["rollout"]["settled_spans"].clone())?;
    let settled_end = settled.iter().position(|s| matches!(s.kind,
        EpisodeSpanKind::AssistantCollapsedSpan { turn_index, collapsed_index: 0 }
        if turn_index == witness.turn_index)).context("missing settled fork turn")?;
    let active_start = spans.iter().position(|s| matches!(s.kind,
        EpisodeSpanKind::AssistantRelaySpan { turn_index, span_index: 0, .. }
        if turn_index == witness.turn_index)).context("missing active fork turn")?;
    let ids: Vec<_> = settled[..settled_end].iter()
        .chain(&spans[active_start..pivot])
        .flat_map(|s| {
            s.token_ids
                .iter()
                .map(move |id| (s.requested_bank, s.resolved_bank, *id))
        })
        .collect();
    let captured: Vec<_> = history
        .spans
        .iter()
        .flat_map(|s| {
            s.token_ids
                .iter()
                .map(move |id| (s.requested_bank, s.bank, *id))
        })
        .collect();
    ensure!(
        ids == captured && history.spans.iter().all(|s| s.bank == CartridgeBank::Base),
        "physical tape includes a post-fork token or resolves to another substrate"
    );
    let close = wire
        .strip_prefix(observed)
        .context("live body differs from committed SQL")?;
    Ok(json!({
        "reference_wire": format!("{reference}{close}"),
        "observed_ids": body.iter().map(|(_, s)| s.token_ids[0]).collect::<Vec<_>>(),
        "position": position, "pair": [witness.pair.preferred.get(), witness.pair.sampled.get()]
    }))
}

#[test]
fn two_live_stock_read_forks_fit_and_reload_the_warranted_payload_receiver() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = std::env::var_os("PORTIA_PAYLOAD_SQL_POSITIVE_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| temp.path().into());
    fs::create_dir_all(&dir)?;
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()?;
    let scripts = repo.join("scripts");
    let cli = Path::new(env!("CARGO_BIN_EXE_portia-cli"));
    let python = || stage_fixture(&scripts, cli);
    let lab = lab_executable(&repo, cli)?;
    let bank_path = dir.join("rooms.json");
    let lexicon = dir.join("public-table-names.json");
    write_calibration_roots(
        &repo,
        "write_two_dispatch_root_postthink_bank",
        &bank_path,
        Some(&lexicon),
    )?;
    let bank = json_file(&bank_path)?;
    ensure!(bank["partition"] == "calibration_train");
    let checkpoint = dir.join("models--Qwen--Qwen3.5-0.8B/snapshots/tiny-stage-fixture");
    let mut cmd = python();
    cmd.arg("--write-checkpoint")
        .arg(&checkpoint)
        .arg("--payload-read-fork")
        .arg("--bank-lexicon")
        .arg(&lexicon);
    command(cmd)?;
    let nursery = || stock_nursery(&repo, &lab, &checkpoint, &bank_path, 1);
    let mut reports = BTreeMap::new();
    let mut harvest = nursery();
    for tree in bank["trees"]
        .as_array()
        .context("missing procedural roots")?
    {
        let episode = tree["episode_index"]
            .as_u64()
            .context("missing episode index")?;
        let path = dir.join(format!("episode-{episode}.json"));
        let mut record = nursery();
        record
            .args([
                "--record-calibration-rollout",
                "--structural-only",
                "--max-turns",
                "5",
                "--decode-preset",
                "wind-tunnel-rapid",
                "--only-node",
                "0",
                "--only-episode",
            ])
            .arg(episode.to_string())
            .arg("--out-json")
            .arg(&path);
        command(record)?;
        let bytes = fs::read(&path)?;
        let report: Value = serde_json::from_slice(&bytes)?;
        ensure!(report["dialect"] == "sqlite");
        reports.insert(digest(&bytes), report);
        harvest.arg("--rollout-report").arg(&path);
    }
    ensure!(
        reports.len() == 2,
        "expected distinct CalibrationTrain reports"
    );
    let capture = dir.join("capture.json");
    harvest.arg("--oracle-capture-out").arg(&capture);
    command(harvest)?;
    let source = portia_sql::recipes::read_sql_capture(&capture)?;
    let physical = &source.fit_evidence.physical_histories;
    let installed = source
        .fit_evidence
        .installed_substrate_sha256
        .as_ref()
        .context("missing physical substrate in capture")?;
    ensure!(
        physical.acquisition
            == Some(
                portia_compiler::cartridge_compile::gpu_fit::AcquisitionMount::stock(
                    installed.clone()
                )?
            ),
        "normal stock capture failed to authenticate its installed checkpoint"
    );
    let duty = PayloadCorrectionDuty::Read;
    let name = duty.leaf_name();
    ensure!(physical.rollout_reports.keys().eq(reports.keys()));
    let (scoped, labels) = source
        .fit_evidence
        .sql_stage(name)?
        .context("missing registered Read rows")?;
    let readouts = physical.payload_readouts.get(scoped).with_context(|| {
        format!(
            "no SQLite-warranted legal Read fork from recorded rooms in {}",
            dir.display()
        )
    })?;
    ensure!(
        readouts.len() == 2,
        "one authentic interior fork required per independent world"
    );
    let mut guard = None;
    for (&id, pairs) in readouts {
        let h = &physical.tapes[id];
        let witnesses = &physical.payload_forks[&id];
        ensure!(pairs.len() == 1 && witnesses.len() == 1);
        let witness = witnesses.first().unwrap();
        ensure!(pairs.first() == Some(&witness.pair) && witness.mode == Mode::Read);
        let fork = check_fork(&bank, &reports[&witness.report_sha256], witness, h)?;
        if h.fold == EvidenceFold::Guard {
            ensure!(
                guard.replace((h, witness, fork)).is_none(),
                "expected one Guard world"
            );
        }
    }
    let (history, witness, fork) = guard.context("no held-out payload fork")?;
    for fold in [EvidenceFold::Fit, EvidenceFold::Guard] {
        let positive = labels
            .iter()
            .find(|r| r.fold == fold && r.role == EvidenceRole::Positive)
            .context("missing positive fork")?;
        ensure!(
            labels.iter().any(|r| r.world_id == positive.world_id
                && r.fold == fold
                && r.role == EvidenceRole::Negative),
            "world {} lacks a same-bank clean control",
            positive.world_id
        );
    }
    let plan: portia_sql::recipes::LoweredSqlCircuitPlan = serde_json::from_str(
        source
            .lowered_circuit_plan
            .as_ref()
            .context("missing capture plan")?
            .get(),
    )?;
    let leaf = plan
        .native_measurement_duties()
        .into_iter()
        .find(|leaf| leaf.name == name)
        .context("Read receiver absent from normal recipe")?;
    let candidate = dir.join("payload-cartridge.json");
    let mut fit = rapid(cli, &capture, &checkpoint, &candidate);
    fit.arg("--enable").arg(&leaf.scoped);
    command(fit)?;
    let manifest = WireCartridgeManifestJson::from_json_str(&fs::read_to_string(&candidate)?)?;
    let result = manifest
        .compilation
        .as_ref()
        .context("missing public fit receipt")?;
    let Some(portia_compiler::wire::fitting::FitDisposition::Fitted { worlds }) =
        result.stages.get(&leaf.scoped)
    else {
        anyhow::bail!("normal compiler omitted {}", leaf.scoped)
    };
    ensure!(
        worlds.fit.len() == 1
            && worlds.guard == [history.world_id.clone()].into()
            && worlds.fit.is_disjoint(&worlds.guard)
    );
    let guards: Vec<_> = result
        .interference
        .as_ref()
        .context("missing staged readback")?
        .stages
        .iter()
        .flat_map(|stage| &stage.payload_guard_margins)
        .filter(|g| g.receiver == leaf.scoped)
        .collect();
    ensure!(
        guards.len() == 1,
        "one positive held-out BPE pair must be physically read back"
    );
    let margin = guards[0];
    ensure!(
        margin.world_id == history.world_id
            && margin.cursor_sha256 == digest(serde_json::to_vec(history)?)
            && margin.preferred == witness.pair.preferred
            && margin.sampled == witness.pair.sampled
            && margin.passes()
            && margin.predecessor_margin <= 0.
            && margin.deployed_margin > margin.predecessor_margin
    );
    let release = manifest
        .bank_release
        .as_ref()
        .context("missing bank publication")?;
    ensure!(
        release.resolve(duty.bank())? == duty.bank()
            && release.installed_substrate.sha256 == *installed
    );
    let mut deployed = history.clone();
    for span in &mut deployed.spans {
        span.bank = release.resolve(span.requested_bank)?;
    }
    let acquisition = physical
        .acquisition
        .as_ref()
        .context("missing original mount")?;
    ensure!(
        margin.acquisition_sha256 == acquisition.identity_sha256()
            && margin.predecessor_cursor_sha256 == margin.cursor_sha256
            && margin.deployed_cursor_sha256 == digest(serde_json::to_vec(&deployed)?)
            && margin.deployed_cursor_sha256 != margin.predecessor_cursor_sha256
    );
    let controls = &result.measurements[&leaf.scoped];
    ensure!(
        controls.get("guard_off_worlds") == Some(&1.)
            && controls
                .get("guard_upper_off_l2")
                .is_some_and(|off| *off >= 0. && *off < 0.02)
    );
    let history_path = dir.join("guard-history.json");
    let fork_path = dir.join("guard-fork.json");
    fs::write(&history_path, serde_json::to_vec(history)?)?;
    fs::write(&fork_path, serde_json::to_vec(&fork)?)?;
    let mut verify = python();
    verify
        .env("PORTIA_ALLOW_WIND_TUNNEL", "1")
        .env("PORTIA_CLI_BIN", cli)
        .arg("--verify-history")
        .arg(&history_path)
        .arg("--checkpoint")
        .arg(&checkpoint)
        .arg("--cartridge")
        .arg(&candidate)
        .arg("--bank")
        .arg(duty.bank().wire_key())
        .arg("--payload-fork")
        .arg(&fork_path);
    let loaded: Value = serde_json::from_slice(&command(verify)?)?;
    ensure!(
        loaded["verified_bank_release_sha256"] == release.replay_sha256
            && loaded["payload_margin"].as_f64() == Some(margin.deployed_margin),
        "installed worker readback differs from published held-out guard"
    );
    fs::write(
        dir.join("verified-loaded-payload.json"),
        serde_json::to_vec(&loaded)?,
    )?;
    postgres_episode(&repo, &lab, &checkpoint, &candidate, &dir, &release.replay_sha256)?;
    Ok(())
}

/// Exercise the same installed Read bank on a fresh held-out PostgreSQL world.
fn postgres_episode(repo: &Path, lab: &Path, checkpoint: &Path, candidate: &Path,
    dir: &Path, release_sha256: &str) -> Result<()> {
    use portia_sql::session::{parse_sql_tool_response_wire, ParsedSqlToolResponse};
    let report_path = dir.join("postgres-episode.json");
    let trace_path = dir.join("postgres-worker.jsonl");
    fs::File::create(&trace_path)?;
    let mut live = live_nursery(repo, lab, checkpoint, candidate, 1);
    live.env("PORTIA_CLI_BIN", env!("CARGO_BIN_EXE_portia-cli"))
        .env("PORTIA_ALLOW_WIND_TUNNEL", "1")
        .args(["--dialect", "postgres", "--episodes", "1", "--seed", "17", "--only-node", "0",
            "--max-turns", "5", "--structural-only", "--decode-preset", "wind-tunnel-rapid"])
        .arg("--out-json").arg(&report_path)
        .arg("--trace-jsonl").arg(&trace_path);
    command(live)?;
    let report = json_file(&report_path)?;
    let candidate_sha = digest(fs::read(candidate)?);
    ensure!(report["dialect"] == "postgres" && report["bank_partition"] == "held_out_eval" && report["self_check"] == false
        && report["cartridge_sha256"] == candidate_sha);
    let ready = fs::read_to_string(trace_path)?.lines().map(serde_json::from_str::<Value>)
        .collect::<serde_json::Result<Vec<_>>>()?.into_iter()
        .find(|entry| entry["event"] == "worker_ready"
            && entry["provenance"]["cartridge_sha256"] == candidate_sha)
        .context("missing mounted PostgreSQL worker")?;
    let worker = &ready["provenance"];
    ensure!(worker["actual_model_loaded"] == true && worker["cartridge_mounted"] == true
        && worker["measured_hello"]["mounted_banks_sha256"] == release_sha256);
    let room = &report["episodes"][0]["nodes"][0];
    ensure!(room["wire_style"] == "post_think_direct" && room["observed_status"] == "completed");
    let socket: EpisodeWireSpan = serde_json::from_value(room["sql_socket_span"].clone())?;
    let EpisodeSpanKind::EnvironmentSocket { socket: descriptor, turn_index: 0 } = socket.kind
        else { anyhow::bail!("missing byte-zero SQL environment") };
    ensure!(descriptor.dialect == portia_sql::SqlDialectKind::Postgres
        && socket.text == descriptor.system_envelope() && !socket.token_ids.is_empty());
    let turns = room["turns"].as_array().context("missing PostgreSQL turns")?;
    let mut catalog = false;
    let mut read = false;
    for turn in turns {
        let response = parse_sql_tool_response_wire(turn["observation"].as_str().context("missing SQL response")?)
            .map_err(anyhow::Error::msg)?;
        match (turn["action"]["mode"].as_str(), response) {
            (Some("probe"), ParsedSqlToolResponse::ProbeOk { ddl_or_catalog }) =>
                catalog |= !ddl_or_catalog.is_empty(),
            (Some("read"), ParsedSqlToolResponse::ReadOk { relation, .. }) =>
                read |= catalog && !relation.rows.is_empty(),
            _ => {}
        }
    }
    ensure!(read, "expected a measured Read on a discovered PostgreSQL table");
    Ok(())
}
