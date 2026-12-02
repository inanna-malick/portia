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
    realize_native_leaves, CompileSessionMutability, TargetReadoutPolicy,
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
    let parts = output.parent().unwrap().join(".portia-reference-captures");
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

    // No completion marker means no trusted rows for this unit. Publication
    // can recover it without reacquiring the already committed first tree.
    let incomplete = run_dir.join("tree_0001");
    fs::create_dir(&incomplete)?;
    fs::write(incomplete.join("pre.f64"), b"interrupted rows")?;
    let receipt = run(cfg)?;
    assert!(first_shard.join("complete.json").is_file());
    assert!(incomplete.join("complete.json").is_file());
    assert!(fs::metadata(log)?.len() > first_tree_routers.len() as u64);
    Ok(receipt)
}

#[test]
fn rejected_thinking_persists_only_the_bound_worker_attempt() -> anyhow::Result<()> {
    use portia_runtime::{CalibrationError, RejectedThinkingObservation, RuntimeError};
    use sha2::{Digest, Sha256};
    let tmp = tempfile::tempdir()?;
    let ckpt = tmp.path().join("checkpoint");
    write_synthetic_oracle_checkpoint_dir(&ckpt);
    let worker = tmp.path().join("worker");
    let seed = DEFAULT_ORACLE_CAPTURE_SEED;
    let cmd = write_procedural_oracle_mock_worker_cmd(&worker, &ckpt, 1, seed);
    let trees = calibration_corpus_for_channel(InteractionChannel::HumanColleague, None, 1, seed, None);
    let tree_id = trees[0].tree_id.clone();
    let cfg = OracleCaptureHarvestConfig {
        model_family: "Qwen/Qwen3.5-0.8B".into(),
        checkpoint_dir: Some(ckpt),
        load_bank_trees: Some(trees),
        episodes: 1,
        seed,
        target_layer: Some(22),
        jobs: 1,
        ..Default::default()
    };
    let output = tmp.path().join("capture.json");
    let parts = tmp.path().join(".portia-reference-captures");
    let script = worker.join("procedural_oracle_mock_worker.py");
    let original_script = fs::read(&script)?;
    let mut observations = std::collections::BTreeMap::<usize, std::collections::BTreeSet<String>>::new();
    for (piece, requested_cap) in [(b"x", None), (b"x", Some(512)), (b"y", None), (b"x", Some(3))] {
        let effective_cap = requested_cap.unwrap_or(512);
        let config = OracleCaptureHarvestConfig { max_thinking_tokens: requested_cap, ..cfg.clone() };
        fs::write(worker.join("reject-thinking"), piece)?;
        // The running process retains its loaded code. A disk rewrite before its response
        // must not relabel an already opened checkpoint run or create a different receipt.
        fs::write(&script, &original_script)?;
        fs::write(worker.join("modify-worker-after-launch"), [])?;
        let cmd = cmd.clone();
        let err = run_oracle_capture_harvest_with_factory(&config, &output, move |_, _| {
            Ok(StdioQwenWorkerClient::spawn_shell(&cmd)?)
        }).expect_err("worker overran the registered thinking budget");
        let Some(RuntimeError::Calibration(CalibrationError::RejectedThinking { observation, .. })) =
            err.downcast_ref::<RuntimeError>() else { anyhow::bail!("lost original rejection: {err:#}") };
        assert_eq!(observation.emission.token_ids.len(), effective_cap + 1);
        observations.entry(effective_cap).or_default().insert(observation.emission.text.clone());
        assert!(!output.exists());
        let runs = fs::read_dir(&parts)?.collect::<std::io::Result<Vec<_>>>()?;
        assert_eq!(runs.len(), observations.len(), "each effective cap must select its own reference tree cache");
        let mut current_run = None;
        for run in runs {
            let source: serde_json::Value = serde_json::from_reader(fs::File::open(run.path().join("source.json"))?)?;
            let policy: portia_runtime::TurnDecodePolicy = serde_json::from_value(source["reference_decode_policy"].clone())?;
            if policy.max_thinking_tokens == effective_cap {
                assert_eq!(policy.thinking_budget_policy, portia_runtime::ThinkingBudgetPolicy::ForceCloseAtBudget);
                assert!(current_run.replace(run.path()).is_none(), "equivalent explicit and default caps must share one source");
            }
        }
        let receipts = fs::read_dir(current_run.expect("missing current reference source").join("rejected"))?
            .collect::<std::io::Result<Vec<_>>>()?;
        assert_eq!(receipts.len(), observations[&effective_cap].len());
        let mut recorded = std::collections::BTreeSet::new();
        for receipt in receipts {
            let bytes = fs::read(receipt.path())?;
            assert_eq!(receipt.path().file_stem().unwrap().to_str().unwrap(), format!("{:x}", Sha256::digest(&bytes)));
            let record: serde_json::Value = serde_json::from_slice(&bytes)?;
            assert_eq!(record["schema"], "portia.calibration.rejected_thinking.v1");
            assert_eq!(record["source"]["units"][0], record["unit_sha256"]);
            let source = parts.join(format!("run_{}", record["source_sha256"].as_str().unwrap()));
            assert!(!source.join("tree_0000").exists());
            let original = fs::read(source.join("source.json"))?;
            assert_eq!(format!("{:x}", Sha256::digest(&original)), record["source_sha256"]);
            assert_eq!(serde_json::from_slice::<serde_json::Value>(&original)?, record["source"]);
            assert!(record["source"]["workers"].as_array().unwrap().contains(&record["worker_sha256"]));
            assert_eq!(record["cursor"]["tree_id"], tree_id);
            assert_eq!(record["cursor"]["reference_step"], 0);
            assert_eq!(record["cursor"]["trajectory_id"].as_str().unwrap().len(), 64);
            assert!(!record["world"]["pack"].as_str().unwrap().is_empty());
            let id = record["world"]["world_id"].as_u64().unwrap();
            assert_eq!(record["fold"], if id.is_multiple_of(2) { "fit" } else { "guard" });
            let actual: RejectedThinkingObservation = serde_json::from_value(record["observation"].clone())?;
            assert_eq!(actual.requested_bank, portia_core::CartridgeBank::ThinkingStance);
            assert_eq!(actual.resolved_bank, portia_core::CartridgeBank::Base);
            assert!(!actual.history_spans.is_empty());
            let [lo, hi] = actual.emission.span_tokens.unwrap();
            assert_eq!(actual.thinking_token_ids[lo..hi], actual.emission.token_ids);
            let reason = &record["failure"]["reason"];
            assert_eq!(reason["kind"], "token_budget_exceeded");
            assert_eq!(reason["tokens_generated"], actual.emission.token_ids.len());
            assert_eq!(reason["token_budget"].as_u64().unwrap() + 1, reason["tokens_generated"].as_u64().unwrap());
            recorded.insert(actual.emission.text);
        }
        assert_eq!(recorded, observations[&effective_cap]);
    }
    Ok(())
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
    // An independent publication in the same directory opens the same measured
    // reference source. Compare actual worker router prefixes including multiplicity.
    let sibling = resumed.join("sibling.json");
    let sibling_cmd = cmd.clone();
    let sibling_receipt = run_oracle_capture_harvest_with_factory(&cfg_j1, &sibling, move |_, _| {
        Ok(StdioQwenWorkerClient::spawn_shell(&sibling_cmd)?)
    }).expect("reuse the published per-bank reference source");
    assert_eq!(sibling_receipt.total_captured_states, receipt_j1.total_captured_states);
    assert_eq!(sibling_receipt.reference_trees_acquired, 0);
    assert_eq!(sibling_receipt.reference_trees_reused, cfg_j1.load_bank_trees.as_ref().unwrap().len());
    assert_eq!(sorted_router_log(&log), resumed_routers, "sibling reacquired reference model rows");
    assert_same_capture_file(
        &out_j1.with_added_extension("activations.safetensors"),
        &sibling.with_added_extension("activations.safetensors"),
    ).unwrap();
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
        let err = realize_native_leaves(
            input,
            CompileSessionMutability::ReadWrite,
            TargetReadoutPolicy::ProductionCheckpointOnly,
            portia_sql::recipes::validate_sql_plan,
        )
        .expect_err("the same three independent worlds are diagnostic at either job count");
        assert!(
            err.to_string().contains("targeted diagnostic capture"),
            "{err}"
        );
    }
}
