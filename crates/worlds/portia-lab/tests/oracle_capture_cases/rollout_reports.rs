use crate::bank_writers::write_postthink_smoke_bank_at;
use portia_lab::WorkerSharing;
use portia_lab::test_support::BankSchemaRequest;
use portia_lab::nursery_cmd::{
    load_scenario_bank_json, run_oracle_capture_harvest_configured, run_procedural_nursery_tree_sweep,
    NurseryDecodePreset, OracleCaptureHarvestConfig, ProceduralTreeRunConfig,
};
use anyhow::{ensure, Context, Result};
use portia_arch::model_identity::WorkerLaunchOptions;
use portia_compiler::cartridge_compile::gpu_fit::FitEvidence;
use portia_core::CartridgeRequestSpec;
use portia_nursery::procedural_sql::ArcTemplate;
use sha2::{Digest, Sha256};
use std::{collections::{BTreeMap, BTreeSet}, fs, path::Path, process::Command};

#[test]
fn rollout_report_siblings_reuse_reference_trees_and_merge_measured_rows() -> Result<()> {
    let scripts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts").canonicalize()?;
    // Isolate inherited worker settings from other tests while exercising the real launcher.
    if std::env::var_os("PORTIA_TEST_REFERENCE_TREE_CHILD").is_none() {
        let name = concat!(module_path!(), "::rollout_report_siblings_reuse_reference_trees_and_merge_measured_rows")
            .split_once("::").unwrap().1;
        let child = Command::new(std::env::current_exe()?)
            .args(["--exact", name, "--nocapture"])
            .env("PORTIA_TEST_REFERENCE_TREE_CHILD", "1")
            .env("PORTIA_HOME", scripts.parent().unwrap()).env_remove("PORTIA_WORKER_SCRIPT")
            .env_remove("PORTIA_SCRIPTS_DIR").env_remove("PYTHONPATH")
            .env("PORTIA_PYTHON", portia_compiler::model_identity::resolve_default_worker_python(Some(&scripts.join("portia_qwen_stdio_worker.py"))))
            .env("CUDA_VISIBLE_DEVICES", "").env("HF_HUB_OFFLINE", "1").env("TRANSFORMERS_OFFLINE", "1")
            .env("OMP_NUM_THREADS", "1").env("MKL_NUM_THREADS", "1")
            .output()?;
        ensure!(child.status.success() && String::from_utf8_lossy(&child.stdout).contains("1 passed;"),
            "isolated reference-tree capture: {}\n{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let checkpoint = dir.path().join("models--Qwen--Qwen3.5-0.8B/snapshots/tiny-stage-fixture");
    let python = std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into());
    let made = Command::new(&python)
        .arg(scripts.join("tests/circuit_gpu_fitter/test_stage_forward.py"))
        .arg("--write-checkpoint").arg(&checkpoint)
        .env("PYTHONPATH", &scripts).env("CUDA_VISIBLE_DEVICES", "")
        .env("HF_HUB_OFFLINE", "1").env("TRANSFORMERS_OFFLINE", "1")
        .output()?;
    ensure!(made.status.success(), "tiny SQL checkpoint: {}", String::from_utf8_lossy(&made.stderr));

    let quoted = |p: &Path| format!("'{}'", p.to_string_lossy().replace('\'', "'\\''"));
    let family = "Qwen/Qwen3.5-0.8B";
    let model = checkpoint.to_str().context("checkpoint path is not UTF-8")?;
    let relocated_scripts = dir.path().join("colab-package/scripts");
    fs::create_dir_all(&relocated_scripts)?;
    for entry in fs::read_dir(&scripts)? {
        let path = entry?.path();
        if path.is_file() && path.extension().is_some_and(|extension| extension == "py") {
            fs::copy(&path, relocated_scripts.join(path.file_name().unwrap()))?;
        }
    }
    for name in ["worker_common", "qwen_worker", "portia_schemas"] {
        let copy = Command::new("cp").arg("-R").arg(scripts.join(name))
            .arg(&relocated_scripts).status()?;
        ensure!(copy.success(), "copy worker package {name}");
    }
    let worker_at = |scripts: &Path, variables: &[&str]| {
        let assignments = variables.iter().map(|name| format!("{name}={}", quoted(scripts))).collect::<Vec<_>>().join(" ");
        format!("{assignments} {} {} --model-path {} --cartridge-json none --model-family {family}",
            quoted(Path::new(&python)), quoted(&scripts.join("portia_qwen_stdio_worker.py")), quoted(&checkpoint))
    };
    let worker = worker_at(&scripts, &["PYTHONPATH"]);
    let launch = WorkerLaunchOptions { model_family: Some(family.into()), ..Default::default() };
    let bank_file = dir.path().join("calibration.json");
    write_postthink_smoke_bank_at(&bank_file, Some(ArcTemplate::DispatchWatermark), 2)?;
    let bank = load_scenario_bank_json(&bank_file)?;
    check_shared_eval(&bank, &bank_file, model, &worker, &launch, dir.path())?;
    let bank_sha = bank.content_identity()?.bank_content_sha256;
    let mut reports = Vec::new();
    let mut seeds = BTreeSet::new();
    for tree in bank.trees.iter().filter(|tree| seeds.insert(tree.world.seed())) {
        let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
            record_calibration_rollout: true,
            model: model.into(),
            cartridge: CartridgeRequestSpec::UnpatchedBase,
            worker_endpoint: portia_core::WorkerEndpointSpec::CustomShellStdio(worker.clone()),
            launch_options: launch.clone(),
            channel: bank.channel,
            loaded_bank: Some(bank.clone()),
            load_bank_path: Some(bank_file.clone()),
            only_episode: Some(tree.episode_index),
            only_node: Some(0),
            max_total_nodes: 1,
            max_turns: 1,
            jobs: Some(1),
            decode_preset: NurseryDecodePreset::WindTunnelRapid,
            structural_only: true,
            ..Default::default()
        })?;
        assert_eq!(report.episodes.len(), 1);
        assert_eq!(report.episodes[0].tree_id, tree.tree_id);
        let node = &report.episodes[0].nodes[0];
        let room = node.rollout.as_ref().context("missing measured live room")?;
        ensure!(!node.turns.is_empty() && !room.spans.is_empty(), "stock worker recorded no complete turn for {}", tree.tree_id);
        let bytes = serde_json::to_vec(&report)?;
        let digest = format!("{:x}", Sha256::digest(&bytes));
        let path = dir.path().join(format!("episode-{}.json", tree.episode_index));
        fs::write(&path, bytes)?;
        reports.push((path, digest, room.transcript_sha256.clone()));
    }
    assert_eq!(reports.len(), 2);
    let trees = bank.trees.iter().map(|tree|
        portia_lab::test_support::prepare_bank_tree(&bank, tree.clone(), None, BankSchemaRequest::Recorded, None, 1, Some(&bank_file)).map(|(tree, _)| tree)
    ).collect::<Result<Vec<_>>>()?;
    let config = OracleCaptureHarvestConfig {
        model_family: family.into(), checkpoint_dir: Some(checkpoint.clone()),
        reference_bank_sha256: Some(bank_sha.clone()), load_bank_trees: Some(trees),
        channel: bank.channel, seed: bank.seed, episodes: 2, jobs: Some(1), target_layer: Some(1),
        ..Default::default()
    };
    let run = |name: &str, mounted_worker: Option<&str>, inputs: &[usize], jobs: usize, worker_sharing: WorkerSharing, output: &Path, expected_fresh: usize| -> Result<_> {
        let capture = output.join(format!("{name}.json"));
        let trace = output.join(format!("{name}.trace.jsonl"));
        let launch = WorkerLaunchOptions { trace_jsonl: Some(trace.clone()), ..launch.clone() };
        let config = OracleCaptureHarvestConfig {
            rollout_reports: inputs.iter().map(|&i| (reports[i].0.clone(), bank_sha.clone())).collect(),
            worker_endpoint: portia_core::WorkerEndpointSpec::try_from_cli(None, mounted_worker)?,
            jobs: Some(jobs), worker_sharing,
            // A sibling can explicitly request the cap used by the default reference capture.
            max_thinking_tokens: (!inputs.is_empty()).then_some(512),
            ..config.clone()
        };
        let receipt = run_oracle_capture_harvest_configured(
            model, &CartridgeRequestSpec::UnpatchedBase, &launch, &config, &capture,
        )?;
        assert_physical_launches(&trace, jobs, worker_sharing)?;
        let bundle: serde_json::Value = serde_json::from_slice(&fs::read(&capture)?)?;
        let fit: FitEvidence = serde_json::from_value(bundle["fit_evidence"].clone())?;
        let sidecar = bundle["activations_safetensors"].as_str().context("missing activation sidecar")?;
        let activation_sha = format!("{:x}", Sha256::digest(fs::read(output.join(sidecar))?));
        assert_eq!(bundle["activations_safetensors_sha256"], activation_sha);
        assert_eq!(receipt.reference_trees_acquired, expected_fresh);
        assert_eq!(receipt.reference_trees_reused, bank.trees.len() - expected_fresh);
        if worker_sharing == WorkerSharing::FrontierBatch {
            let width = receipt.reference_frontier_batch.context("missing frontier acquisition receipt")?;
            assert_eq!(width.effective_max_batch_size, 8);
            if expected_fresh == 0 {
                assert_eq!(width.actual_max_batch_size, 0, "sealed trees must be reused without model calls");
            } else {
                assert!(width.actual_by_operation.prefill > 1, "reference capture did not batch activations");
            }
            if (1..bank.trees.len()).contains(&expected_fresh) {
                assert_eq!(receipt.reference_companion_trees_replayed, 1);
            } else {
                assert_eq!(receipt.reference_companion_trees_replayed, 0);
            }
        }
        let expected = inputs.iter().map(|&i| (reports[i].1.clone(), bank_sha.clone())).collect::<BTreeMap<_,_>>();
        assert_eq!(fit.physical_histories.rollout_reports, expected);
        if !inputs.is_empty() {
            let acquisition = fit.physical_histories.acquisition.as_ref().context("registered stock report lacks its source")?;
            assert_eq!(Some(acquisition.substrate_sha256()), fit.installed_substrate_sha256.as_deref());
            for h in &fit.physical_histories.tapes { acquisition.verify_history(h)?; }
        }
        for &i in inputs {
            assert!(fit.physical_histories.rollout_rows.values().any(|r|
                r.report_sha256 == reports[i].1 && r.transcript_sha256 == reports[i].2 && r.bank_sha256 == bank_sha
            ), "no captured fork from registered input {}", reports[i].1);
        }
        Ok((receipt.total_captured_states, fit.physical_histories.rollout_rows, activation_sha))
    };
    // Independent processes publish the reference trees. Shared workers in the relocated
    // package subsequently attach those trees and acquire only new rollout evidence.
    use WorkerSharing::{ProcessPerJob, SharedVram};
    let only_scripts = worker_at(&relocated_scripts, &["PORTIA_SCRIPTS_DIR"]);
    let only_pythonpath = worker_at(&relocated_scripts, &["PYTHONPATH"]);
    let both = worker_at(&relocated_scripts, &["PORTIA_SCRIPTS_DIR", "PYTHONPATH"]);
    let base = run("base", None, &[], 2, ProcessPerJob, dir.path(), 4)?;
    assert!(base.1.is_empty());
    let one = run("one", Some(&only_scripts), &[0], 1, SharedVram, dir.path(), 0)?;
    let two = run("two", Some(&only_pythonpath), &[0, 1], 1, SharedVram, dir.path(), 0)?;
    assert_eq!(one.0, base.0 + one.1.len());
    assert_eq!(two.0, base.0 + two.1.len());
    assert!(base.0 < one.0 && one.0 < two.0);
    assert_ne!(base.2, one.2);
    assert_ne!(one.2, two.2);
    assert_eq!(run("duplicate-reversed", Some(&both), &[1, 0, 1], 2, SharedVram, dir.path(), 0)?, two);

    let parallel = dir.path().join("parallel");
    fs::create_dir(&parallel)?;
    assert_eq!(run("two", Some(&both), &[0, 1], 4, SharedVram, &parallel, 4)?, two);
    for name in ["two.json", "effective_tokenizer.json", "two.json.activations.safetensors"] {
        let serial = fs::read(dir.path().join(name))?;
        assert!(!serial.is_empty() && serial == fs::read(parallel.join(name))?, "{name} differs across jobs");
    }
    // The same model, source bank and thinking cap use a distinct reference
    // identity for stable frontier acquisition. Report changes never rekey it.
    let frontier = WorkerSharing::FrontierBatch;
    let batched = run("frontier", Some(&both), &[], 2, frontier, dir.path(), 4)?;
    let with_reports = run("frontier-rollouts", Some(&both), &[0, 1], 2, frontier, dir.path(), 0)?;
    assert_eq!(with_reports.0, batched.0 + with_reports.1.len());
    assert_eq!(run("frontier-reordered", Some(&both), &[1, 0, 1], 2, frontier, dir.path(), 0)?, with_reports);

    let sources = fs::read_dir(dir.path().join(".portia-reference-captures"))?
        .map(|entry| -> Result<_> {
            let path = entry?.path();
            let source: serde_json::Value = serde_json::from_slice(&fs::read(path.join("source.json"))?)?;
            Ok((path, source))
        }).collect::<Result<Vec<_>>>()?;
    assert_eq!(sources.len(), 2, "scalar and frontier acquisitions must never share saved rows");
    let (path, source) = sources.iter().find(|(_, source)| source["reference_acquisition"]["kind"] == "frontier_batch")
        .context("missing bound frontier source")?;
    assert_eq!(source["version"], 6);
    assert_eq!(source["numerical_backend_sha256"].as_array().unwrap().len(), 1);
    assert!(portia_core::provenance::is_valid_sha256_hex(
        source["numerical_backend_sha256"][0].as_str().unwrap(),
    ));
    let acquisition = &source["reference_acquisition"];
    assert_eq!(acquisition["effective_max_batch_size"], 8);
    let cohort_widths: Vec<_> = acquisition["cohorts"].as_array().unwrap().iter()
        .map(|cohort| cohort.as_array().unwrap().len()).collect();
    assert_eq!(cohort_widths, [2, 2]);

    // Lose one tree after a completed run. Its sealed peer participates in
    // the same lanes again, but its original checkpoint is never replaced.
    let missing = path.join("tree_0001");
    let original_commit = fs::read(missing.join("complete.json"))?;
    let peer = path.join("tree_0000");
    let peer_commit = fs::read(peer.join("complete.json"))?;
    let capture_path = dir.path().join("frontier.json");
    let original_json = fs::read(&capture_path)?;
    fs::remove_dir_all(&missing)?;
    for lane in 0..2 {
        let trace = portia_lab::test_support::worker_slot_trace_jsonl(Some(&dir.path().join("frontier.trace.jsonl")), lane, 2).unwrap();
        fs::remove_file(trace)?;
    }
    assert_eq!(run("frontier", Some(&both), &[], 2, frontier, dir.path(), 1)?, batched);
    assert_eq!(fs::read(capture_path)?, original_json);
    assert_eq!(fs::read(missing.join("complete.json"))?, original_commit);
    assert_eq!(fs::read(peer.join("complete.json"))?, peer_commit);
    Ok(())
}

fn assert_physical_launches(trace: &Path, jobs: usize, worker_sharing: WorkerSharing) -> Result<()> {
    let mut launches = 0;
    let mut pids = BTreeSet::new();
    let mut slots = BTreeSet::new();
    for lane in 0..jobs {
        let path = portia_lab::test_support::worker_slot_trace_jsonl(Some(trace), lane, jobs)
            .context("missing slot trace path")?;
        for line in fs::read_to_string(path)?.lines() {
            let entry: serde_json::Value = serde_json::from_str(line)?;
            match entry["event"].as_str() {
                Some("worker_starting") => launches += 1,
                Some("worker_slot_ready") => {
                    let pid = entry["worker_pid"].as_u64().context("missing physical worker PID")?;
                    let slot = entry["kv_slot"].as_str().context("missing logical slot ID")?;
                    pids.insert(pid);
                    assert!(slots.insert((pid, slot.to_owned())), "a physical KV slot was assigned twice");
                }
                _ => {}
            }
        }
    }
    let expected_processes = match worker_sharing {
        WorkerSharing::Auto | WorkerSharing::SharedVram | WorkerSharing::FrontierBatch => 1,
        WorkerSharing::ProcessPerJob => jobs,
    };
    assert_eq!(launches, expected_processes);
    if jobs > 1 {
        assert_eq!(slots.len(), jobs);
        assert_eq!(pids.len(), expected_processes);
    }
    Ok(())
}

fn check_shared_eval(
    bank: &portia_lab::nursery_cmd::NurseryScenarioBankJson,
    bank_path: &Path,
    model: &str,
    worker: &str,
    launch: &WorkerLaunchOptions,
    dir: &Path,
) -> Result<()> {
    let run = |jobs, worker_sharing| -> Result<_> {
        let trace = dir.join(format!("eval-{jobs}-{worker_sharing:?}.jsonl"));
        let mut report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
            record_calibration_rollout: true,
            model: model.into(),
            cartridge: CartridgeRequestSpec::UnpatchedBase,
            worker_endpoint: portia_core::WorkerEndpointSpec::CustomShellStdio(worker.into()),
            launch_options: WorkerLaunchOptions { trace_jsonl: Some(trace.clone()), ..launch.clone() },
            channel: bank.channel,
            loaded_bank: Some(bank.clone()),
            load_bank_path: Some(bank_path.to_owned()),
            only_node: Some(0),
            jobs: Some(jobs),
            worker_sharing,
            max_turns: 1,
            decode_preset: NurseryDecodePreset::WindTunnelRapid,
            structural_only: true,
            ..Default::default()
        })?;
        assert_eq!(report.jobs, jobs);
        assert_physical_launches(&trace, jobs, worker_sharing)?;
        let mut used = BTreeSet::new();
        for tree in &mut report.episodes {
            assert_eq!(tree.nodes.len(), 1);
            let node = &mut tree.nodes[0];
            let room = node.rollout.as_ref().context("missing measured root")?;
            assert!(room.spans.iter().any(|s| {
                matches!(s.kind, portia_runtime::EpisodeSpanKind::ToolObservation { .. }) && !s.token_ids.is_empty()
            }), "expected an acknowledged SQLite observation in {}", tree.tree_id);
            used.insert(node.worker_slot);
            // The worker placement and wall clock are the only run-dependent node fields.
            node.worker_slot = 0;
            node.elapsed_ms = 0;
        }
        assert_eq!(report.episodes.len(), 4);
        assert_eq!(used.len(), jobs);
        Ok(report)
    };
    let serial = run(1, WorkerSharing::SharedVram)?;
    for sharing in [WorkerSharing::SharedVram, WorkerSharing::ProcessPerJob] {
        let parallel = run(4, sharing)?;
        assert_eq!(serial.episodes, parallel.episodes);
        assert_eq!(serial.retained_failures, parallel.retained_failures);
        assert_eq!(serial.structural_scores, parallel.structural_scores);
    }
    Ok(())
}
