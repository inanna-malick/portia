//! Parallel `--jobs = 3` vs `--jobs = 1` byte-exact procedural harvest parity and
//! `AfterSelect` aggregate starter token guard tests (`<= 350` LOC).

use portia_core::EpistemicRuleTag;
use super::fixture::{
    write_procedural_oracle_mock_worker_cmd, write_synthetic_oracle_checkpoint_dir,
};
use crate::nursery_cmd::oracle_capture::run_oracle_capture_harvest_with_factory;
use crate::nursery_cmd::{
    OracleCaptureHarvestConfig, DEFAULT_ORACLE_CAPTURE_SEED,
};
use portia_compiler::cartridge_compile::{
    compile_cartridge_with_plan_validator, CompileSessionMutability, TargetReadoutPolicy,
};
use portia_runtime::StdioQwenWorkerClient;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[test]
fn parallel_jobs_3_produces_byte_identical_capture_sidecar_and_compiled_manifest_as_jobs_1() {
    let temp_dir = tempfile::tempdir().expect("tempdir for parallel parity");
    let ckpt_dir = temp_dir.path().join("synth_ckpt");
    write_synthetic_oracle_checkpoint_dir(&ckpt_dir);

    let cmd = write_procedural_oracle_mock_worker_cmd(
        &temp_dir.path().join("mock_w"),
        3,
        DEFAULT_ORACLE_CAPTURE_SEED,
    );

    let out_j1 = temp_dir.path().join("captures_j1.json");
    let out_j3 = temp_dir.path().join("captures_j3.json");
    let cart_j1 = temp_dir.path().join("cartridge_j1.json");
    let cart_j3 = temp_dir.path().join("cartridge_j3.json");

    let cfg_j1 = OracleCaptureHarvestConfig {
        model_family: "Qwen/Qwen3.5-0.8B-Base".to_string(),
        checkpoint_dir: Some(ckpt_dir.clone()),
        episodes: 3,
        seed: DEFAULT_ORACLE_CAPTURE_SEED,
        target_layer: Some(22),
        max_plan_tokens: 32,
        widened_slots: 128,
        jobs: 1,
        ..OracleCaptureHarvestConfig::default()
    };
    let spawned_j1 = Arc::new(AtomicUsize::new(0));
    let spawned_j1_probe = Arc::clone(&spawned_j1);
    let cmd_j1 = cmd.clone();
    let receipt_j1 = run_oracle_capture_harvest_with_factory(&cfg_j1, &out_j1, move |_slot, _jobs| {
        spawned_j1_probe.fetch_add(1, Ordering::SeqCst);
        Ok(StdioQwenWorkerClient::spawn_shell(&cmd_j1)?)
    })
    .expect("jobs=1 procedural harvest");
    assert_eq!(spawned_j1.load(Ordering::SeqCst), 1);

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

    assert_eq!(receipt_j1.total_captured_states, receipt_j3.total_captured_states);
    assert_eq!(receipt_j1.branch_nodes_harvested, receipt_j3.branch_nodes_harvested);
    assert_eq!(receipt_j1.trajectory_counts, receipt_j3.trajectory_counts);
    assert!(receipt_j1.trajectory_counts.len() > 1);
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

    let sidecar_j1 =
        std::fs::read(temp_dir.path().join("captures_j1.json.activations.safetensors")).unwrap();
    let sidecar_j3 =
        std::fs::read(temp_dir.path().join("captures_j3.json.activations.safetensors")).unwrap();
    assert_eq!(
        sidecar_j1, sidecar_j3,
        "safetensors sidecar bytes must match across jobs=1 vs 3"
    );

    let mut val_j1: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out_j1).unwrap()).unwrap();
    let mut val_j3: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out_j3).unwrap()).unwrap();
    val_j1["activations_safetensors"] = serde_json::json!("normalized.safetensors");
    val_j3["activations_safetensors"] = serde_json::json!("normalized.safetensors");
    assert_eq!(
        val_j1, val_j3,
        "CompileCartridgeInputSpec JSON must match identically"
    );

    assert!(
        val_j3["obligations"]
            .as_array()
            .unwrap()
            .iter()
            .all(|ob| ob["obligation_id"] != "payload_read_explicit_proj"),
        "ModePayload(Read) must preserve pure W_0 column induction at AfterSelect without domain-column / DISTINCT injection"
    );

    let (_, prov_j1) = compile_cartridge_with_plan_validator(
        &out_j1,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &cart_j1,
        portia_sql::recipes::validate_sql_plan,
    )
    .expect("compile jobs=1");
    let (_, prov_j3) = compile_cartridge_with_plan_validator(
        &out_j3,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &cart_j3,
        portia_sql::recipes::validate_sql_plan,
    )
    .expect("compile jobs=3");
    assert!(prov_j1.bisim.bisimulation_holds());
    assert!(prov_j3.bisim.bisimulation_holds());
    assert_eq!(
        std::fs::read_to_string(&cart_j1).unwrap(),
        std::fs::read_to_string(&cart_j3).unwrap(),
        "compiled WireCartridgeManifestJson must be byte-identical between jobs=1 and jobs=3"
    );
}
