//! Recover a real partial capture, then compare its output with a fresh parallel capture.
use portia_sql_types::EpistemicRuleTag;
use super::fixture::{
    write_procedural_oracle_mock_worker_cmd, write_synthetic_oracle_checkpoint_dir,
};
use crate::nursery_cmd::oracle_capture::{
    run_oracle_capture_harvest_with_factory, OracleCaptureHarvestReceipt,
};
use crate::nursery_cmd::{
    OracleCaptureHarvestConfig, DEFAULT_ORACLE_CAPTURE_SEED,
};
use portia_compiler::cartridge_compile::{
    realize_native_leaves, CompileCartridgeInputSpec, CompileSessionMutability, TargetReadoutPolicy,
};
use portia_nursery::procedural_sql::{calibration_corpus_for_channel, InteractionChannel};
use portia_runtime::StdioQwenWorkerClient;
use std::{fs, io::{Read, Write}, path::Path};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

fn interrupt_and_resume(
    worker_dir: &Path,
    cmd: &str,
    cfg: &OracleCaptureHarvestConfig,
    output: &Path,
) -> anyhow::Result<OracleCaptureHarvestReceipt> {
    let run = |config: &OracleCaptureHarvestConfig| {
        let cmd = cmd.to_owned();
        run_oracle_capture_harvest_with_factory(config, output, move |slot, count| {
            assert_eq!((slot, count), (0, 1));
            Ok(StdioQwenWorkerClient::spawn_shell(&cmd)?)
        })
    };
    let parts = output.with_added_extension("parts");
    let stop = worker_dir.join("stop-after-tree");
    let log = worker_dir.join("router-prefixes.log");
    let interrupted_wire = worker_dir.join("interrupted-wire");
    fs::write(&log, "")?;
    fs::write(&stop, parts.to_str().unwrap())?;
    run(cfg).expect_err("worker must stop on the first router after committing tree zero");
    assert!(interrupted_wire.is_file());
    let first_tree_routers = fs::read(&log)?;
    assert!(!first_tree_routers.is_empty());
    assert!(!output.exists());
    assert!(!output.with_added_extension("activations.safetensors").exists());

    let mut run_dirs = Vec::new();
    for entry in fs::read_dir(&parts)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            run_dirs.push(entry.path());
        }
    }
    assert_eq!(run_dirs.len(), 1);
    let run_dir = &run_dirs[0];
    assert!(run_dir.file_name().unwrap().to_str().unwrap().starts_with("run_"));
    let first_shard = run_dir.join("tree_0000");
    assert!(first_shard.is_dir());
    assert!(!run_dir.join("tree_0001").exists());

    // Dispatch twins share a world and fold. The durable commit covers only the first arm.
    let trees = cfg.load_bank_trees.as_ref().unwrap();
    assert_eq!(trees[0].world.seed(), trees[1].world.seed());
    let metadata = first_shard.join("metadata.json");
    {
        let shard: serde_json::Value = serde_json::from_reader(fs::File::open(&metadata)?)?;
        let decisions = shard["evidence"]["decisions"].as_array().unwrap();
        assert!(!decisions.is_empty());
        assert!(decisions.iter().all(|d| d["episode_index"] == trees[0].episode_index));
    }

    let mut changed = cfg.clone();
    let new_request = " Please check this again for the next shift.";
    changed.load_bank_trees.as_mut().unwrap()[0].nodes[0].user_prompt.push_str(new_request);
    fs::remove_file(&interrupted_wire)?;
    run(&changed).expect_err("changed bank must reach the worker on its first physical tree");
    assert!(fs::read_to_string(&interrupted_wire)?.contains(new_request));
    assert!(first_shard.is_dir(), "the original input's first shard must survive");

    fs::remove_file(stop)?;
    // This edit is still valid JSON. Only an integrity check should reject it.
    let mut edited = fs::OpenOptions::new().append(true).open(&metadata)?;
    let original_len = edited.metadata()?.len();
    edited.write_all(b"\n")?;
    let err = run(cfg).expect_err("committed metadata with a different digest must fail closed");
    assert!(format!("{err:#}").contains("metadata checksum mismatch"), "{err:#}");
    assert_eq!(first_tree_routers, fs::read(&log)?, "corrupt input reached a capture worker");
    assert!(!output.exists());
    edited.set_len(original_len)?;
    drop(edited);

    let receipt = run(cfg)?;
    assert!(!run_dir.exists(), "completed capture should release its checkpoints");
    assert!(fs::metadata(log)?.len() > first_tree_routers.len() as u64);
    Ok(receipt)
}

fn sorted_router_log(path: &Path) -> Vec<String> {
    let log = fs::read_to_string(path).unwrap();
    let mut routers: Vec<_> = log.lines().map(str::to_owned).collect();
    routers.sort_unstable();
    routers
}

fn assert_same_capture_file(left: &Path, right: &Path) -> std::io::Result<()> {
    let mut left_file = fs::File::open(left)?;
    let mut right_file = fs::File::open(right)?;
    let len = left_file.metadata()?.len();
    assert!(len > 0);
    assert_eq!(len, right_file.metadata()?.len());
    let (mut a, mut b) = ([0; 8192], [0; 8192]);
    loop {
        let n = left_file.read(&mut a)?;
        if n == 0 {
            break;
        }
        right_file.read_exact(&mut b[..n])?;
        assert!(a[..n] == b[..n], "{} differs from {}", left.display(), right.display());
    }
    Ok(())
}

#[test]
fn parallel_jobs_3_produces_byte_identical_operational_capture_as_jobs_1() {
    let temp_dir = tempfile::tempdir().expect("tempdir for parallel parity");
    let ckpt_dir = temp_dir.path().join("synth_ckpt");
    write_synthetic_oracle_checkpoint_dir(&ckpt_dir);

    let worker_dir = temp_dir.path().join("mock_w");
    let cmd = write_procedural_oracle_mock_worker_cmd(
        &worker_dir,
        &ckpt_dir,
        3,
        DEFAULT_ORACLE_CAPTURE_SEED,
    );

    let resumed = temp_dir.path().join("resumed");
    let fresh = temp_dir.path().join("fresh");
    fs::create_dir(&resumed).unwrap();
    fs::create_dir(&fresh).unwrap();
    let out_j1 = resumed.join("captures.json");
    let out_j3 = fresh.join("captures.json");

    let cfg_j1 = OracleCaptureHarvestConfig {
        model_family: "Qwen/Qwen3.5-0.8B-Base".to_string(),
        checkpoint_dir: Some(ckpt_dir),
        load_bank_trees: Some(calibration_corpus_for_channel(
            InteractionChannel::HumanColleague, None, 3, DEFAULT_ORACLE_CAPTURE_SEED, None,
        )),
        episodes: 3,
        seed: DEFAULT_ORACLE_CAPTURE_SEED,
        target_layer: Some(22),
        max_plan_tokens: 32,
        widened_slots: 128,
        jobs: 1,
        ..OracleCaptureHarvestConfig::default()
    };
    let receipt_j1 = interrupt_and_resume(&worker_dir, &cmd, &cfg_j1, &out_j1)
        .expect("resumed single-worker harvest");
    let log = worker_dir.join("router-prefixes.log");
    let resumed_routers = sorted_router_log(&log);
    fs::write(&log, "").unwrap();

    let cfg_j3 = OracleCaptureHarvestConfig {
        jobs: 3,
        ..cfg_j1.clone()
    };
    let spawned_j3 = Arc::new(AtomicUsize::new(0));
    let spawned_j3_probe = Arc::clone(&spawned_j3);
    let cmd_j3 = cmd;
    let receipt_j3 = run_oracle_capture_harvest_with_factory(&cfg_j3, &out_j3, move |_slot, _jobs| {
        spawned_j3_probe.fetch_add(1, Ordering::SeqCst);
        Ok(StdioQwenWorkerClient::spawn_shell(&cmd_j3)?)
    })
    .expect("jobs=3 procedural harvest");
    assert_eq!(spawned_j3.load(Ordering::SeqCst), 3);
    assert!(
        resumed_routers == sorted_router_log(&log),
        "all router prefixes across the interruption and recovery must equal a fresh capture, including multiplicity"
    );

    assert_eq!(receipt_j1.total_captured_states, receipt_j3.total_captured_states);
    assert_eq!(receipt_j1.branch_nodes_harvested, receipt_j3.branch_nodes_harvested);
    assert_eq!(receipt_j1.trajectory_counts, receipt_j3.trajectory_counts);
    assert_eq!(receipt_j1.trajectory_counts.len(), 1);
    assert!(receipt_j1.diagnostic && receipt_j3.diagnostic);
    assert_eq!(receipt_j1.train_episodes_harvested, 3);
    assert_eq!(receipt_j1.rule_positive_counts, receipt_j3.rule_positive_counts);
    assert_eq!(receipt_j1.payload_positive_counts, receipt_j3.payload_positive_counts);
    assert_eq!(
        receipt_j1.rule_distinct_positive_rows,
        receipt_j3.rule_distinct_positive_rows
    );
    assert_eq!(
        receipt_j1.payload_distinct_positive_rows,
        receipt_j3.payload_distinct_positive_rows
    );
    for rule in EpistemicRuleTag::ALL {
        assert!(receipt_j3.rule_positive_counts[&rule] > 0, "missing rule {rule}");
    }

    for file in ["captures.json", "effective_tokenizer.json", "captures.json.activations.safetensors"] {
        assert_same_capture_file(&resumed.join(file), &fresh.join(file)).unwrap();
    }
    let val_j3: serde_json::Value = serde_json::from_reader(fs::File::open(&out_j3).unwrap()).unwrap();

    assert!(
        val_j3["obligations"]
            .as_array()
            .unwrap()
            .iter()
            .all(|ob| ob["obligation_id"] != "payload_read_explicit_proj"),
        "ModePayload(Read) must preserve pure W_0 column induction at AfterSelect without domain-column / DISTINCT injection"
    );

    for input in [&out_j1, &out_j3] {
        let err = CompileCartridgeInputSpec::read_with_plan_validator(
            input,
            portia_sql::recipes::validate_sql_plan,
        )
        .and_then(|capture| {
            realize_native_leaves(
                capture,
                input,
                CompileSessionMutability::ReadWrite,
                TargetReadoutPolicy::ProductionCheckpointOnly,
            )
        })
        .expect_err("the same three independent worlds are diagnostic at either job count");
        assert!(
            err.to_string().contains("targeted diagnostic capture"),
            "{err}"
        );
    }
}
