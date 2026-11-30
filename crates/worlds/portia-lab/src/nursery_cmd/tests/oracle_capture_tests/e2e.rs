//! End-to-end procedural `CalibrationTrain` counterfactual scenario-tree harvest,
//! 20 unimodal `EpistemicRuleTag` diodes (`40` slots, `theta_rad = 0.72`), `ModePayload(Mode::Write)`
//! DML verb-starter contrast, and Clarabel SOCP bisimulation verification test (`<= 350` LOC).

use portia_core::EpistemicRuleTag;
use super::fixture::{
    write_procedural_oracle_mock_worker_cmd, write_synthetic_oracle_checkpoint_dir,
};
use crate::nursery_cmd::tests::*;
use portia_compiler::cartridge_compile::{
    compile_cartridge_with_plan_validator, CompileSessionMutability, TargetReadoutPolicy,
};
use portia_runtime::{resolve_default_worker_argv, validate_explicit_cartridge_path};
use std::path::Path;

#[test]
fn procedural_oracle_capture_harvest_compiles_40_slot_20_rule_orient_trunk_with_bisimulation() {
    validate_explicit_cartridge_path(Path::new("none"))
        .expect("`none` sentinel must pass validate_explicit_cartridge_path");
    let (_py, argv_none) =
        resolve_default_worker_argv("Qwen/Qwen3.5-0.8B-Base", Some(Path::new("none"))).unwrap();
    let cj_pos = argv_none
        .iter()
        .position(|a| a == "--cartridge-json")
        .expect("--cartridge-json flag");
    assert_eq!(argv_none.get(cj_pos + 1).map(String::as_str), Some("none"));

    let temp_dir = tempfile::tempdir().expect("tempdir for procedural oracle capture + compile");
    let ckpt_dir = temp_dir.path().join("synth_qwen35_ckpt");
    write_synthetic_oracle_checkpoint_dir(&ckpt_dir);

    let cmd =
        write_procedural_oracle_mock_worker_cmd(&temp_dir.path().join("mock_w"), 2, DEFAULT_ORACLE_CAPTURE_SEED);
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).expect("spawn mock stdio worker");

    let capture_json_path = temp_dir.path().join("on_policy_captures.json");
    let compiled_cartridge_path = temp_dir.path().join("compiled_unified_cartridge.json");

    let bad_cfg = OracleCaptureHarvestConfig {
        episodes: 27,
        checkpoint_dir: Some(ckpt_dir.clone()),
        ..OracleCaptureHarvestConfig::default()
    };
    assert!(
        run_oracle_capture_harvest(&mut worker, &bad_cfg, &capture_json_path).is_err(),
        "episodes > 26 must be rejected"
    );

    let cfg = OracleCaptureHarvestConfig {
        model_family: "Qwen/Qwen3.5-0.8B-Base".to_string(),
        checkpoint_dir: Some(ckpt_dir),
        episodes: 2,
        seed: DEFAULT_ORACLE_CAPTURE_SEED,
        target_layer: Some(22),
        max_plan_tokens: 32,
        widened_slots: 128,
        jobs: 1,
        ..OracleCaptureHarvestConfig::default()
    };
    let receipt = run_oracle_capture_harvest(&mut worker, &cfg, &capture_json_path)
        .expect("run_oracle_capture_harvest must succeed over procedural counterfactual trees");

    assert_eq!(receipt.status, OracleCaptureHarvestStatus::Ok);
    assert_eq!(receipt.target_layer, 22);
    assert_eq!(receipt.base_intermediate_size, 32);
    assert_eq!(receipt.train_episodes_harvested, 2);
    assert!(receipt.branch_nodes_harvested >= 40);

    let sidecar_path = temp_dir
        .path()
        .join("on_policy_captures.json.activations.safetensors");
    assert!(
        sidecar_path.is_file(),
        "oracle_capture must emit .safetensors activation + geometry sidecar"
    );
    let raw_cap: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&capture_json_path).unwrap()).unwrap();
    assert_eq!(
        raw_cap["activations_safetensors"].as_str(),
        Some("on_policy_captures.json.activations.safetensors")
    );
    assert!(raw_cap.get("activations").is_none());
    assert!(raw_cap.get("residuals").is_none());
    assert_eq!(
        raw_cap["capture_row_token_ids"].as_array().unwrap().len(),
        receipt.total_captured_states
    );
    assert!(!receipt.diagnostic);
    assert_eq!(receipt.verified_observation_pairs, 0);
    assert!(raw_cap["sibling_pairs"]["records"].as_array().unwrap().is_empty());
    let labels = raw_cap["oracle_decisions"].as_array().unwrap();
    let worlds = raw_cap["row_trajectory_ids"].as_array().unwrap();
    let mut next_row = 0;
    for label in labels {
        let row = label["router_row"].as_u64().unwrap() as usize;
        let count = label["capture_row_count"].as_u64().unwrap() as usize;
        assert_eq!(row, next_row);
        assert!(count > 0);
        next_row += count;
        assert!(worlds[row..next_row].iter().all(|world| world == &label["world_id"]));
        assert_eq!(raw_cap["capture_row_banks"][row], "OrientTrunk");
        assert_eq!(label["trajectory_id"].as_str().unwrap().len(), 64);
        if let Some(index) = label["positive_router_row"].as_u64() {
            assert_eq!(worlds[index as usize], label["world_id"]);
            assert_eq!(label["warranted"], true);
        }
    }
    assert_eq!(next_row, receipt.total_captured_states);
    assert!(receipt.rule_support.values().all(|r| r.worlds > 0 && r.trajectories >= r.worlds));
    assert!(raw_cap["empty_result_pos2_indices"].is_array());
    assert!(raw_cap["nonempty_result_pos2_indices"].is_array());
    assert!(raw_cap["lowered_circuit_plan"].get("circuit").is_none());
    assert!(
        serde_json::to_string(&raw_cap["lowered_circuit_plan"])
            .unwrap()
            .len()
            < 32_768
    );
    let target_ln = raw_cap["compiler_weight_geometry"]["target_post_attention_layernorm_weight"]
        .as_array()
        .expect("inline target_post_attention_layernorm_weight");
    assert_eq!(target_ln.len(), 80);
    assert!(target_ln.iter().all(|v| v.as_f64() == Some(0.125)));

    assert_eq!(receipt.rule_positive_counts.len(), EpistemicRuleTag::ALL.len());
    assert_eq!(EpistemicRuleTag::ALL.len(), 20);
    for rule in EpistemicRuleTag::ALL {
        let count = receipt.rule_positive_counts.get(&rule).copied().unwrap_or(0);
        assert!(count > 0, "rule {rule} must have non-empty positive examples");
    }

    let orient_obs: Vec<&serde_json::Value> = raw_cap["obligations"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|o| o["bank_name"] == "OrientTrunk")
        .collect();
    assert_eq!(
        orient_obs.len(),
        20,
        "OrientTrunk must restore all 20 unimodal EpistemicRuleTag obligations"
    );
    for ob in &orient_obs {
        assert_eq!(ob["theta_rad"].as_f64(), Some(0.72));
        assert_eq!(ob["gate_target"].as_f64(), Some(4.2));
        assert_eq!(ob["gate_neg_target"].as_f64(), Some(-8.3));
    }

    // The warm direct commit (`R8a`, `Mode::Write`) and its canonical safety read (`R3b`,
    // `Mode::Read`) share a captured warm prefix: both stay outside `negative_prompt_indices`,
    // while `positive_prompt_indices` assigns the shared prefix strictly to `CanonicalPrimary`.
    let rows_for = |rule: EpistemicRuleTag, field: &str| -> std::collections::BTreeSet<u64> {
        orient_obs.iter().find(|ob| ob["obligation_id"] == rule.as_str()).unwrap()[field]
            .as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect()
    };
    let read = EpistemicRuleTag::R3bReadOnFollowupPrompt;
    let write = EpistemicRuleTag::R8aWriteTargetRow;
    let read_positive = rows_for(read, "positive_prompt_indices");
    let write_positive = rows_for(write, "positive_prompt_indices");
    let write_negative = rows_for(write, "negative_prompt_indices");
    assert!(
        read_positive.is_disjoint(&write_positive),
        "shared warm stem must not be dual-positive across opposing Read and Write modes"
    );
    assert!(
        read_positive.iter().any(|row| !write_negative.contains(row)),
        "shared warm stem must remain excluded from Write negative_prompt_indices"
    );
    for ob_a in &orient_obs {
        for ob_b in &orient_obs {
            if ob_a["expected_mode"] != ob_b["expected_mode"] {
                let pa: std::collections::BTreeSet<u64> = ob_a["positive_prompt_indices"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap())
                    .collect();
                let pb: std::collections::BTreeSet<u64> = ob_b["positive_prompt_indices"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap())
                    .collect();
                assert!(pa.is_disjoint(&pb));
            }
        }
    }
    for rule in [read, write] {
        let positive = rows_for(rule, "positive_prompt_indices");
        assert!(positive.is_disjoint(&rows_for(rule, "negative_prompt_indices")));
    }

    // 5 CloseTag_0 + 3 Write Opener (UPDATE/INSERT/DELETE) + 6 ModePlan = 14 (0 AfterSelect column injection)!
    assert_eq!(receipt.payload_positive_counts.len(), 14);
    assert!(!receipt
        .payload_positive_counts
        .contains_key("payload_read_explicit_proj"));
    let result_obligations: Vec<_> = raw_cap["obligations"].as_array().unwrap().iter()
        .filter(|ob| ob["bank_name"] == "ModePayload:Result").collect();
    assert!(result_obligations.is_empty());
    for verb_tid in [220u32, 221, 222] {
        let w_key = format!("payload_write_opener_{verb_tid}");
        assert!(
            receipt.payload_positive_counts.get(&w_key).copied().unwrap_or(0) > 0,
            "missing ModePayload(Mode::Write) DML verb-starter obligation {w_key}"
        );
    }
    for mode in Mode::ALL {
        let plan_key = format!("plan_{}_close_0_198", mode.as_str().to_lowercase());
        assert!(
            receipt
                .payload_positive_counts
                .get(&plan_key)
                .copied()
                .unwrap_or(0)
                > 0,
            "missing ModePlan positive counts for {plan_key}"
        );
    }

    for (verb_tid, others) in [(220u64, [221u64, 222]), (221, [220, 222]), (222, [220, 221])] {
        let ob_id = format!("payload_write_opener_{verb_tid}");
        let ob = raw_cap["obligations"]
            .as_array()
            .unwrap()
            .iter()
            .find(|o| o["obligation_id"] == ob_id)
            .expect("write opener obligation");
        assert_eq!(ob["bank_name"], "ModePayload:Write");
        let sup: Vec<u64> = ob["readout_contrast"]["suppress_token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        for other in others {
            assert!(sup.contains(&other), "{ob_id} must suppress {other}, got {sup:?}");
        }
        assert_eq!(
            sup.len(),
            2,
            "{ob_id} suppress_token_ids must hold only static competing DML verb starters"
        );
    }

    for ob in raw_cap["obligations"].as_array().unwrap() {
        let bank = ob["bank_name"].as_str().unwrap();
        let ob_id = ob["obligation_id"].as_str().unwrap();
        if bank.starts_with("ModePayload:") || ob_id.starts_with("plan_") && ob_id.contains("_close_0_") {
            let pos_set: std::collections::BTreeSet<u64> = ob["positive_prompt_indices"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect();
            let comp_obj = ob["readout_contrast"]["competitor_by_row"]
                .as_object()
                .expect("competitor_by_row populated on ModePayload and ModePlan close obligations");
            assert!(!comp_obj.is_empty(), "{ob_id} must populate competitor_by_row");
            for row_key in comp_obj.keys() {
                let r: u64 = row_key.parse().unwrap();
                assert!(
                    pos_set.contains(&r),
                    "{ob_id} competitor_by_row key {r} must belong to distinct positive_prompt_indices"
                );
            }
            if bank.starts_with("ModePayload:") && ob_id.contains("_close_0_") {
                assert!(
                    ob["readout_contrast"]["suppress_token_ids"]
                        .as_array()
                        .unwrap()
                        .is_empty(),
                    "{ob_id} must keep per-row competitors strictly in competitor_by_row"
                );
            }
        }
    }

    let (compiled_bundle, provenance) = compile_cartridge_with_plan_validator(
        &capture_json_path,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &compiled_cartridge_path,
        portia_sql::recipes::validate_sql_plan,
    )
    .expect("portia-compiler must verify all 20 unimodal OrientTrunk diodes + Write Opener contrast");

    assert!(
        provenance.bisim.bisimulation_holds(),
        "compiled cartridge must pass bisimulation verification: {provenance:?}"
    );
    assert_eq!(provenance.hidden_dim, 80);

    let orient_layer_entries = compiled_bundle
        .banks
        .get(&portia_core::WireBankKey(portia_core::CartridgeBank::OrientTrunk))
        .and_then(|layers| layers.get(&LayerIndex::new(22)))
        .expect("OrientTrunk layer 22 entries");
    assert_eq!(orient_layer_entries.len(), EpistemicRuleTag::ALL.len());
    let total_orient_slots: usize = orient_layer_entries
        .iter()
        .map(|e| e.slot_hi.saturating_sub(e.slot_lo))
        .sum();
    assert_eq!(total_orient_slots, 40);
    assert!(orient_layer_entries
        .iter()
        .all(|e| e.slot_lo >= 32 && e.slot_hi <= 72));

    let write_payload_key =
        portia_core::WireBankKey(portia_core::CartridgeBank::ModePayload(Mode::Write));
    assert_eq!(
        compiled_bundle.banks[&write_payload_key][&LayerIndex::new(22)].len(),
        4
    );

    for mode in Mode::ALL {
        let payload_key = portia_core::WireBankKey(portia_core::CartridgeBank::ModePayload(mode));
        if mode == Mode::Result {
            assert!(!compiled_bundle.banks.contains_key(&payload_key));
            continue;
        }
        let payload_bank = &compiled_bundle.banks[&payload_key];
        if mode == Mode::Read {
            assert_eq!(payload_bank[&LayerIndex::new(22)].len(), 1);
        }
        assert!(payload_bank.values().flatten().all(|entry| {
            entry.slot_lo >= 32
                && [&entry.w_gate, &entry.w_up, &entry.w_down]
                    .iter()
                    .all(|matrix| matrix.iter().flatten().any(|v| *v != 0.0))
        }));
    }
}
