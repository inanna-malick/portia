//! End-to-end pure-Rust `.safetensors` checkpoint + dumb-tensor `portia-runtime` calibration
//! harvest and Clarabel SOCP bisimulation verification test (`<= 350` LOC).

#[path = "oracle_capture_roots_and_jobs.rs"]
mod oracle_capture_roots_and_jobs;

use super::oracle_capture_fixture::{
    write_synthetic_oracle_checkpoint_dir, DUMB_TENSOR_ORACLE_CAPTURE_MOCK_PY,
};
use super::*;
use portia_compiler::cartridge_compile::{
    compile_cartridge_for_tables, CompileSessionMutability, TargetReadoutPolicy,
};
use portia_runtime::{resolve_default_worker_argv, validate_explicit_cartridge_path};
use std::path::Path;

#[test]
fn oracle_capture_harvest_drives_real_sqlite_over_stdio_and_compiles_bisimulation_verified() {
    validate_explicit_cartridge_path(Path::new("none"))
        .expect("`none` sentinel must pass validate_explicit_cartridge_path");
    let (_py, argv_none) =
        resolve_default_worker_argv("Qwen/Qwen3.5-0.8B-Base", Some(Path::new("none"))).unwrap();
    let cj_pos = argv_none
        .iter()
        .position(|a| a == "--cartridge-json")
        .expect("--cartridge-json flag");
    assert_eq!(argv_none.get(cj_pos + 1).map(String::as_str), Some("none"));

    let mock_worker = tempfile::NamedTempFile::new().expect("temp oracle capture mock worker");
    std::fs::write(mock_worker.path(), DUMB_TENSOR_ORACLE_CAPTURE_MOCK_PY)
        .expect("write mock oracle capture worker");

    let cmd = format!("python3 {:?}", mock_worker.path());
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).expect("spawn mock stdio worker");

    let temp_dir = tempfile::tempdir().expect("tempdir for oracle capture + compile");
    let ckpt_dir = temp_dir.path().join("synth_qwen35_ckpt");
    write_synthetic_oracle_checkpoint_dir(&ckpt_dir);
    let capture_json_path = temp_dir.path().join("on_policy_captures.json");
    let compiled_cartridge_path = temp_dir.path().join("compiled_unified_cartridge.json");

    let bad_cfg = OracleCaptureHarvestConfig {
        episodes: 13,
        checkpoint_dir: Some(ckpt_dir.clone()),
        ..OracleCaptureHarvestConfig::default()
    };
    assert!(
        run_oracle_capture_harvest(&mut worker, &bad_cfg, &capture_json_path).is_err(),
        "episodes > 12 must be rejected to protect held-out nursery [12..24]"
    );

    let cfg = OracleCaptureHarvestConfig {
        model_family: "Qwen/Qwen3.5-0.8B-Base".to_string(),
        checkpoint_dir: Some(ckpt_dir),
        episodes: 12,
        target_layer: Some(22),
        max_plan_tokens: 32,
        widened_slots: 128,
        external_domain_limit: Some(3),
        jobs: 1,
    };
    let receipt = run_oracle_capture_harvest(&mut worker, &cfg, &capture_json_path)
        .expect("run_oracle_capture_harvest should succeed over real SQLite worlds");

    assert_eq!(receipt.status, OracleCaptureHarvestStatus::Ok);
    assert_eq!(receipt.target_layer, 22);
    assert_eq!(receipt.base_intermediate_size, 32);
    assert_eq!(receipt.external_domains_harvested, 3);
    assert_eq!(receipt.train_episodes_harvested, 12);
    assert!(!temp_dir.path().join("on_policy_captures.json.control.json").exists());
    let sidecar_path = temp_dir
        .path()
        .join("on_policy_captures.json.activations.safetensors");
    assert!(sidecar_path.is_file(), "oracle_capture must emit .safetensors activation sidecar");
    let raw_cap: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&capture_json_path).unwrap()).unwrap();
    assert_eq!(
        raw_cap["activations_safetensors"].as_str(),
        Some("on_policy_captures.json.activations.safetensors")
    );
    assert!(raw_cap.get("activations").is_none(), "inline activations must be omitted");
    assert!(raw_cap.get("residuals").is_none(), "inline residuals must be omitted");
    assert_eq!(receipt.rule_positive_counts.len(), OracleRule::ALL.len());
    assert_eq!(OracleRule::ALL.len(), 20);
    assert_eq!(
        receipt.rule_positive_counts[&OracleRule::R1ProbeCatalogInitial],
        receipt.external_domains_harvested * 31
            + 2 * crate::nursery_cmd::oracle_capture_repl::WIDE_CALIBRATION_SHAPES.len()
            + receipt.train_episodes_harvested
    );
    assert_eq!(
        receipt.rule_positive_counts[&OracleRule::R2bProbeOnJoinFollowup],
        receipt.external_domains_harvested * 3
    );
    assert_eq!(
        receipt.rule_positive_counts[&OracleRule::R2cProbeSecondTableColdJoin],
        receipt.external_domains_harvested * 4
            + crate::nursery_cmd::oracle_capture_repl::WIDE_CALIBRATION_SHAPES.len()
    );
    assert_eq!(
        receipt.rule_positive_counts[&OracleRule::R3cReadRepairAfterSqlError],
        receipt.external_domains_harvested
    );
    assert_eq!(
        receipt.rule_positive_counts[&OracleRule::R3dReadSecondHop],
        receipt.external_domains_harvested
    );
    assert_eq!(
        receipt.rule_positive_counts[&OracleRule::R8cWriteRepairAfterSqlError],
        receipt.external_domains_harvested
    );
    assert_eq!(
        receipt.rule_positive_counts[&OracleRule::R6bAskAfterStewardRollback],
        receipt.external_domains_harvested * 2
    );
    for rule in OracleRule::ALL {
        let count = receipt.rule_positive_counts.get(&rule).copied().unwrap_or(0);
        assert!(count > 0, "rule {rule} must have non-empty positive examples");
    }

    assert_eq!(receipt.payload_positive_counts.len(), 14);
    assert!(receipt.payload_positive_counts.contains_key("payload_read_explicit_proj"));
    for mode in Mode::ALL {
        let plan_key = format!("plan_{}_close_0_198", mode.as_str().to_lowercase());
        assert!(
            receipt.payload_positive_counts.get(&plan_key).copied().unwrap_or(0) > 0,
            "missing ModePlan positive counts for {plan_key}"
        );
    }
    for key in receipt.payload_positive_counts.keys() {
        assert!(
            key.contains("_close_0_")
                || key.starts_with("payload_ask_field_")
                || key == "payload_read_explicit_proj",
            "unexpected non-structural payload obligation {key}"
        );
        assert!(!key.contains("_opener_"));
        assert!(!key.contains("_close_1_"));
    }

    let (compiled_bundle, provenance) = compile_cartridge_for_tables(
        &capture_json_path,
        None,
        None,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &compiled_cartridge_path,
    )
    .expect("portia-compiler must verify all 17 unimodal rules from pure-Rust weight geometry");

    assert!(
        provenance.bisim.bisimulation_holds(),
        "compiled cartridge must pass bisimulation verification: {provenance:?}"
    );
    assert_eq!(provenance.hidden_dim, 80);
    assert!(receipt.rule_distinct_positive_rows >= OracleRule::ALL.len());
    assert!(receipt.payload_distinct_positive_rows >= receipt.payload_positive_counts.len());
    assert!(provenance.bisim.mode_decode.matches() >= receipt.rule_distinct_positive_rows);
    assert!(
        provenance.bisim.mode_decode.matches()
            <= receipt.rule_distinct_positive_rows + receipt.payload_distinct_positive_rows
    );
    assert!(provenance.bisim.min_positive_gate_pre_silu > 0.0);
    assert!(provenance.bisim.max_negative_gate_pre_silu < -8.0);
    assert!(provenance.bisim.max_negative_swiglu_leak_l2 < 0.05);
    assert_eq!(compiled_bundle.base_intermediate_size, 32);

    let orient_layer_entries = compiled_bundle
        .banks
        .get(&portia_core::WireBankKey(portia_core::CartridgeBank::OrientTrunk))
        .and_then(|layers| layers.get(&LayerIndex::new(22)))
        .expect("OrientTrunk layer 22 entries");
    let total_orient_slots: usize = orient_layer_entries
        .iter()
        .map(|e| e.slot_hi.saturating_sub(e.slot_lo))
        .sum();
    let expected_payload_slot_floor = 32 + 2 * OracleRule::ALL.len();
    assert_eq!(total_orient_slots, 2 * OracleRule::ALL.len());
    assert!(orient_layer_entries
        .iter()
        .all(|e| e.slot_lo >= 32 && e.slot_hi <= expected_payload_slot_floor));

    for mode in Mode::ALL {
        let payload_key = portia_core::WireBankKey(portia_core::CartridgeBank::ModePayload(mode));
        let payload_bank = &compiled_bundle.banks[&payload_key];
        if mode == Mode::Read {
            assert_eq!(payload_bank[&LayerIndex::new(22)].len(), 2);
        }
        assert!(payload_bank.values().flatten().all(|entry| {
            entry.slot_lo >= 32
                && [&entry.w_gate, &entry.w_up, &entry.w_down]
                    .iter()
                    .all(|matrix| matrix.iter().flatten().any(|v| *v != 0.0))
        }));
        let plan_key = portia_core::WireBankKey(portia_core::CartridgeBank::ModePlan(mode));
        let plan_bank = compiled_bundle
            .banks
            .get(&plan_key)
            .expect("compiled ModePlan bank for every Mode");
        assert!(!plan_bank.is_empty());
        assert!(plan_bank.values().flatten().all(|entry| {
            entry.slot_lo >= 32
                && [&entry.w_gate, &entry.w_up, &entry.w_down]
                    .iter()
                    .all(|matrix| matrix.iter().flatten().any(|v| *v != 0.0))
        }));
    }

    let mut input: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&capture_json_path).unwrap()).unwrap();
    let original_input = input.clone();
    let payload_row = input["capture_row_banks"]
        .as_array()
        .unwrap()
        .iter()
        .position(|bank| bank == "ModePayload:Read")
        .unwrap();
    input["obligations"][0]["negative_prompt_indices"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!(payload_row));
    std::fs::write(&capture_json_path, serde_json::to_string(&input).unwrap()).unwrap();
    let scope_error = compile_cartridge_for_tables(
        &capture_json_path,
        None,
        None,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &compiled_cartridge_path,
    )
    .unwrap_err();
    assert!(scope_error.to_string().contains("outside its declared mount scope"));

    input = original_input;
    input["obligations"]
        .as_array_mut()
        .unwrap()
        .retain(|ob| ob["bank_name"] != "ModePayload:Ask");
    std::fs::write(&capture_json_path, serde_json::to_string(&input).unwrap()).unwrap();
    let error = compile_cartridge_for_tables(
        &capture_json_path,
        None,
        None,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &compiled_cartridge_path,
    )
    .unwrap_err();
    assert!(error.to_string().contains("required payload bank ModePayload:Ask"));
}
