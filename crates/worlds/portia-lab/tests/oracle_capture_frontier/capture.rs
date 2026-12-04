use super::{worlds, Fixture, Forward, ARMS, FAMILY};
use portia_lab::nursery_cmd::{
    run_oracle_capture_harvest_configured, run_oracle_capture_harvest_with_factory,
    OracleCaptureHarvestConfig,
};
use portia_lab::WorkerSharing;
use anyhow::{Context, Result};
use portia_compiler::{model_identity::WorkerLaunchOptions, read_activation_sidecar};
use portia_runtime::spawn_configured_worker;
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
};

struct Capture {
    json: Value,
    sidecar: PathBuf,
    shards: PathBuf,
    target_layer: usize,
}

fn read_json(path: &Path) -> Result<Value> {
    serde_json::from_slice(&fs::read(path)?).with_context(|| format!("reading {}", path.display()))
}

fn reference_config(fixture: &Fixture, jobs: usize, mode: WorkerSharing) -> OracleCaptureHarvestConfig {
    OracleCaptureHarvestConfig {
        worker_endpoint: portia_core::WorkerEndpointSpec::CustomShellStdio(fixture.command.clone()),
        model_family: FAMILY.into(),
        cartridge: fixture.cartridge.clone(),
        checkpoint_dir: Some(fixture.checkpoint.clone()),
        channel: worlds::CHANNEL,
        seed: worlds::SEED,
        load_bank_trees: Some(fixture.bank.trees.clone()),
        target_layer: Some(1),
        max_thinking_tokens: Some(3),
        max_plan_tokens: 12,
        jobs: (mode != WorkerSharing::FrontierBatch).then_some(jobs),
        worker_sharing: mode,
        max_batch_size: (mode == WorkerSharing::FrontierBatch).then_some(8),
        ..Default::default()
    }
}

impl Capture {
    fn collect(fixture: &Fixture, dir: &Path, jobs: usize, mode: WorkerSharing) -> Result<Self> {
        let reuse = dir.is_dir();
        if !reuse {
            fs::create_dir(dir)?;
        }
        let path = dir.join("capture.json");
        let config = reference_config(fixture, jobs, mode);
        let receipt = run_oracle_capture_harvest_configured(
            FAMILY,
            &fixture.cartridge,
            &WorkerLaunchOptions {
                model_family: None,
                allow_cartridge_model_mismatch: false,
                trace_jsonl: None,
            },
            &config,
            &path,
        )
        .with_context(|| format!("physical reference capture {mode:?} ({jobs} jobs)"))?;
        assert_eq!(receipt.branch_nodes_harvested, 14);
        assert_eq!(
            (
                receipt.reference_trees_acquired,
                receipt.reference_trees_reused
            ),
            if reuse { (0, 2) } else { (2, 0) }
        );
        assert!(receipt.total_captured_states > 0);
        let traces = fixture.forward_traces()?;
        Forward::ensure_ok(&traces);
        if reuse {
            assert_eq!(
                Forward::max_width(&traces),
                0,
                "sealed reference trees were forwarded again"
            );
        } else if jobs > 1 && mode != WorkerSharing::SharedVram {
            let metrics = receipt
                .reference_frontier_batch
                .context("missing frontier capture receipt")?;
            assert_eq!(metrics.actual_max_batch_size, 8);
            assert!(
                traces.iter().any(|r| r.width() > 1 && r.capture_rows > 1),
                "no real HF batch included two activation capture requests"
            );
            eprintln!("[frontier-fixture] {mode:?} reference capture actual forward width {}, measured activation lanes {}",
                metrics.actual_max_batch_size, traces.iter().map(|r| r.capture_rows).max().unwrap_or(0));
        } else {
            assert!(receipt.reference_frontier_batch.is_none());
            assert_eq!(Forward::max_width(&traces), 1);
        }
        Self::open(dir, config.target_layer.unwrap())
    }

    fn open(dir: &Path, target_layer: usize) -> Result<Self> {
        let json = read_json(&dir.join("capture.json"))?;
        let sidecar = dir.join(
            json["activations_safetensors"]
                .as_str()
                .context("missing sidecar name")?,
        );
        let dirs = fs::read_dir(dir.join(".portia-reference-captures"))?
            .collect::<std::io::Result<Vec<_>>>()?;
        assert_eq!(dirs.len(), 1);
        let shards = dirs[0].path();
        let source = read_json(&shards.join("source.json"))?;
        assert_eq!(source["numerical_backend_sha256"].as_array().map(Vec::len), Some(1));
        assert!(
            shards
                .file_name()
                .unwrap()
                .to_string_lossy()
                .strip_prefix("run_")
                .is_some_and(|digest| digest.len() == 64),
            "capture producer must be reusable: {}",
            shards.display()
        );
        Ok(Self {
            json,
            sidecar,
            shards,
            target_layer,
        })
    }

    fn compare(&self, actual: &Self, exact: bool) -> Result<()> {
        for key in [
            "operational_tape",
            "oracle_decisions",
            "capture_row_token_ids",
            "capture_row_banks",
            "row_trajectory_ids",
            "fit_evidence",
        ] {
            assert!(!self.json[key].is_null(), "missing capture field {key}");
            assert_eq!(
                self.json[key], actual.json[key],
                "changed capture field {key}"
            );
        }
        assert!(!self.json["operational_tape"]["spans"]
            .as_array()
            .unwrap()
            .is_empty());
        if exact {
            assert_eq!(self.shards.file_name(), actual.shards.file_name());
            assert_eq!(
                self.json["activations_safetensors_sha256"],
                actual.json["activations_safetensors_sha256"]
            );
            assert_eq!(
                self.json["lowered_circuit_plan"],
                actual.json["lowered_circuit_plan"]
            );
            assert!(
                fs::read(&self.sidecar)? == fs::read(&actual.sidecar)?,
                "fresh frontier sidecars differ"
            );
        }
        for i in 0..2 {
            let a = self.shards.join(format!("tree_{i:04}"));
            let b = actual.shards.join(format!("tree_{i:04}"));
            let ac = read_json(&a.join("complete.json"))?;
            let bc = read_json(&b.join("complete.json"))?;
            for key in ["unit", "index", "rows", "width", "metadata_sha256"] {
                assert_eq!(ac[key], bc[key], "changed semantic tree field {key}");
            }
            if exact {
                assert_eq!(ac, bc, "fresh frontier tree digest differs");
            }
            for leaf in ["pre.f64", "residual.f64", "aux-pre.f64", "aux-residual.f64"] {
                let a = fs::read(a.join(leaf))?;
                let b = fs::read(b.join(leaf))?;
                assert_eq!(a.len(), b.len());
                assert_eq!(a.len() % 8, 0);
                compare_values(
                    leaf,
                    a.chunks_exact(8)
                        .map(|x| f64::from_le_bytes(x.try_into().unwrap())),
                    b.chunks_exact(8)
                        .map(|x| f64::from_le_bytes(x.try_into().unwrap())),
                );
            }
        }
        let a = read_activation_sidecar(&self.sidecar)?;
        let b = read_activation_sidecar(&actual.sidecar)?;
        assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>());
        assert_eq!(self.target_layer, actual.target_layer);
        for matrix in ["activations", "residuals"] {
            assert!(!a[&format!("{matrix}.{}", self.target_layer)].is_empty());
        }
        for (name, expected) in a {
            let values = &b[&name];
            assert_eq!(expected.len(), values.len(), "shape changed for {name}");
            for (a, b) in expected.iter().zip(values) {
                assert_eq!(a.len(), b.len(), "row width changed for {name}");
            }
            compare_values(
                &name,
                expected.into_iter().flatten(),
                values.iter().flatten().copied(),
            );
        }
        Ok(())
    }
}

// The publication stores F64 rows without changing the worker's FP32 acquisition precision.
fn compare_values(
    name: &str,
    expected: impl Iterator<Item = f64>,
    actual: impl Iterator<Item = f64>,
) {
    for (i, (x, y)) in expected.zip(actual).enumerate() {
        assert!(
            (x - y).abs() <= 1e-5 + 1e-5 * x.abs(),
            "{name} element {i} changed from {x} to {y}"
        );
    }
}

pub(super) fn check(fixture: &Fixture, root: &Path) -> Result<()> {
    let mut captures = Vec::new();
    for (i, (jobs, mode)) in ARMS
        .into_iter()
        .chain([(8, WorkerSharing::FrontierBatch)])
        .enumerate()
    {
        captures.push(Capture::collect(
            fixture,
            &root.join(format!("capture-{i}")),
            jobs,
            mode,
        )?);
    }
    let scalar = &captures[0];
    scalar.compare(&captures[1], true)?;
    for actual in &captures[2..] {
        scalar.compare(actual, false)?;
    }
    captures[2].compare(&captures[3], true)?;
    captures[2].compare(&captures[4], true)?;
    let reused = Capture::collect(
        fixture,
        &root.join("capture-2"),
        8,
        WorkerSharing::FrontierBatch,
    )?;
    captures[2].compare(&reused, true)?;
    unknown_backends_still_batch_in_private_runs(fixture, root)
}

fn unknown_backends_still_batch_in_private_runs(fixture: &Fixture, root: &Path) -> Result<()> {
    let output = root.join("unknown-capture.json");
    let invalid_rails = root.join("empty-rails.json");
    fs::write(&invalid_rails, r#"{"schema_version":"portia-sql-receiver-rails-v1","receivers":{}}"#)?;
    for (index, mode) in [WorkerSharing::Auto, WorkerSharing::FrontierBatch].into_iter().enumerate() {
        let mut config = reference_config(fixture, 2, mode);
        for tree in config.load_bank_trees.as_mut().unwrap() {
            tree.nodes.truncate(1);
        }
        config.max_batch_size = Some(2);
        // Fail only at publication so both opaque stores remain inspectable.
        config.receiver_rails = Some(invalid_rails.clone());
        let cartridge = fixture.cartridge.clone();
        let command = fixture.command.clone();
        let err = run_oracle_capture_harvest_with_factory(&config, &output, move |_, _| {
            let mut worker = spawn_configured_worker(
                FAMILY, &cartridge, Some(&command), "unknown numerical backend fixture",
                false, &WorkerLaunchOptions::default(),
            )?;
            assert!(worker.provenance.effective_tokenizer_sha256.is_some());
            worker.provenance.numerical_backend_sha256 = None;
            Ok(worker)
        })
        .expect_err("empty rail registration must prevent publication after reference capture");
        assert!(format!("{err:#}").contains("empty or unsupported SQL rail registration"), "{err:#}");

        let traces = fixture.forward_traces()?;
        Forward::ensure_ok(&traces);
        assert!(traces.iter().any(|r| r.width() == 2 && r.capture_rows == 2));
        let runs = fs::read_dir(output.with_added_extension("parts"))?
            .collect::<std::io::Result<Vec<_>>>()?;
        let opaque: Vec<_> = runs
            .iter()
            .filter(|run| run.file_name().to_string_lossy().starts_with("run_opaque_"))
            .collect();
        assert_eq!(opaque.len(), index + 1);
        for run in opaque {
            let source = read_json(&run.path().join("source.json"))?;
            assert_eq!(source["stable_producer"], false);
            assert_eq!(source["reference_acquisition"]["kind"], "frontier_batch");
            assert!(run.path().join("tree_0000/complete.json").is_file());
            assert!(run.path().join("tree_0001/complete.json").is_file());
        }
    }
    assert!(!output.exists());
    assert!(!root.join(".portia-reference-captures").exists());
    Ok(())
}

#[test]
fn rollout_cursor_replay_exceeds_two_reference_roots() -> Result<()> {
    use portia_lab::nursery_cmd::run_procedural_nursery_tree_sweep;
    use portia_runtime::ThinkingSampling;

    let dir = tempfile::tempdir()?;
    let mut fixture = Fixture::generate(dir.path(), &[Path::new("--stance-router")])?;
    for tree in &mut fixture.bank.trees {
        tree.nodes.truncate(1);
        tree.nodes[0].user_prompt = tree.nodes[0].user_prompt.replace("Thank you.", "");
    }
    let mut capture = reference_config(&fixture, 8, WorkerSharing::FrontierBatch);
    // Post forced-close evidence requires four ordered stance hosts.
    capture.target_layer = Some(3);
    let digest = fixture.bank.content_identity()?.bank_content_sha256;
    capture.reference_bank_sha256 = Some(digest.clone());
    // Two different observed thought lengths produce two physical router cursors
    // per probe turn, on each of these two one-root trees.
    for budget in [1, 3] {
        let mut config = fixture.config(1, WorkerSharing::SharedVram, ThinkingSampling::GREEDY);
        config.max_turns = 2;
        config.decode_policy_override.as_mut().unwrap().max_thinking_tokens = budget;
        let report = run_procedural_nursery_tree_sweep(&config)?;
        Forward::ensure_ok(&fixture.forward_traces()?);
        let path = dir.path().join(format!("rollout-{budget}.json"));
        fs::write(&path, serde_json::to_vec(&report)?)?;
        capture.rollout_reports.push((path, digest.clone()));
    }
    let run = |name: &str, config: &OracleCaptureHarvestConfig| -> Result<_> {
        let output = dir.path().join(name);
        fs::create_dir(&output)?;
        let receipt = run_oracle_capture_harvest_configured(
            FAMILY, &fixture.cartridge, &WorkerLaunchOptions::default(),
            config, &output.join("capture.json"),
        )?;
        let traces = fixture.forward_traces()?;
        Forward::ensure_ok(&traces);
        Ok((receipt, traces, Capture::open(&output, config.target_layer.unwrap())?))
    };
    let (receipt, traces, batched) = run("batched", &capture)?;
    let reference = receipt.reference_frontier_batch.context("missing reference widths")?;
    let combined = receipt.frontier_batch.context("missing rollout replay widths")?;
    assert_eq!(reference.effective_max_batch_size, 8);
    assert_eq!(reference.actual_max_batch_size, 2);
    assert!(combined.actual_by_operation.prefill >= 6, "{combined:?}");
    // Reference batches have only two roots. Replay cursors start together,
    // then reach their measured token on different rounds of the ragged replay.
    let replay = &traces[traces.iter().position(|row| row.width() >= 6)
        .context("rollout replay never issued a six-lane model forward")?..];
    let slots: std::collections::BTreeSet<_> = replay[0].lanes.iter()
        .map(|lane| lane.slot.as_deref().unwrap()).collect();
    let captured_slots: std::collections::BTreeSet<_> = replay.iter()
        .flat_map(|row| row.captured_slots.iter().map(String::as_str)).collect();
    assert!(slots.len() >= 6 && slots.is_subset(&captured_slots),
        "rollout cursors {slots:?} acknowledged captures on {captured_slots:?}");
    eprintln!("[frontier-fixture] two reference roots, rollout capture width {}", combined.actual_by_operation.prefill);

    capture.worker_sharing = WorkerSharing::SharedVram;
    capture.jobs = Some(1);
    capture.max_batch_size = None;
    let (_, traces, scalar) = run("serial", &capture)?;
    assert_eq!(Forward::max_width(&traces), 1);
    scalar.compare(&batched, false)
}
