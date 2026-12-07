//! Capture the operational nursery through its normal entry point and check its compiler input.
use super::fixture::{
    write_procedural_oracle_worker_for_trees, write_synthetic_oracle_checkpoint_dir,
};
use portia_lab::nursery_cmd::*;
use portia_lab::nursery_cmd::scenario_tree::bank_io::build_calibration_scenario_bank_for_channel;
use portia_runtime::StdioQwenWorkerClient;
use portia_core::Mode;
use portia_runtime::{resolve_default_worker_argv, validate_cartridge_request};
use portia_sql_types::EpistemicRuleTag;

#[test]
fn procedural_oracle_capture_harvest_records_warranted_rules_and_rejects_undersized_compile() {
    validate_cartridge_request(&portia_core::CartridgeRequestSpec::UnpatchedBase)
        .expect("unpatched requests need no cartridge file");
    let (_py, argv_none) =
        resolve_default_worker_argv("Qwen/Qwen3.5-0.8B-Base", &portia_core::CartridgeRequestSpec::UnpatchedBase).unwrap();
    let cj_pos = argv_none
        .iter()
        .position(|a| a == "--cartridge-json")
        .expect("--cartridge-json flag");
    assert_eq!(argv_none.get(cj_pos + 1).map(String::as_str), Some("none"));

    let temp_dir = tempfile::tempdir().expect("tempdir for procedural oracle capture + compile");
    let ckpt_dir = temp_dir.path().join("synth_qwen35_ckpt");
    write_synthetic_oracle_checkpoint_dir(&ckpt_dir);

    let scaffold = "offline stance fixture";
    let probe = temp_dir.path().join("stance-config.json");
    std::fs::write(&probe, serde_json::to_vec(&serde_json::json!({
        "habit":"inspect_before_committing", "scaffold":scaffold,
        "within_domain_ridge":0.1, "out_json":"stance.json"
    })).unwrap()).unwrap();
    let cfg = OracleCaptureHarvestConfig {
        stance_probe: Some(probe),
        receiver_rails: None,
        rollout_reports: Vec::new(),
        reference_bank_sha256: None,
        model_family: "Qwen/Qwen3.5-0.8B-Base".to_string(),
        checkpoint_dir: Some(ckpt_dir.clone()),
        episodes: 2,
        seed: DEFAULT_ORACLE_CAPTURE_SEED,
        target_layer: Some(22),
        max_plan_tokens: 32,
        widened_slots: 128,
        jobs: Some(1),
        ..OracleCaptureHarvestConfig::default()
    };
    let source_trees = build_calibration_scenario_bank_for_channel(
        cfg.channel,
        cfg.scale_band,
        cfg.episodes,
        cfg.seed,
        None,
        cfg.luna_concurrency,
        cfg.blind_schema,
        cfg.entity_names,
    ).expect("authored calibration trees for the reference worker").trees;
    let worker_dir = temp_dir.path().join("mock_w");
    let cmd = write_procedural_oracle_worker_for_trees(&worker_dir, &ckpt_dir, &source_trees);
    std::fs::write(worker_dir.join("stance-test-marker"), scaffold).unwrap();
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).expect("spawn mock stdio worker");

    let capture_json_path = temp_dir.path().join("on_policy_captures.json");

    let bad_cfg = OracleCaptureHarvestConfig {
        episodes: 27,
        checkpoint_dir: Some(ckpt_dir.clone()),
        ..OracleCaptureHarvestConfig::default()
    };
    assert!(
        run_oracle_capture_harvest(&mut worker, &bad_cfg, &capture_json_path).is_err(),
        "episodes > 26 must be rejected"
    );

    let receipt = run_oracle_capture_harvest(&mut worker, &cfg, &capture_json_path)
        .expect("run_oracle_capture_harvest must succeed over procedural counterfactual trees");

    let text = std::fs::read_to_string(temp_dir.path().join("stance.json")).unwrap();
    assert!(!text.contains(scaffold));
    let fragment: serde_json::Value = serde_json::from_str(&text).unwrap();
    let pairs = fragment["capture"]["pairs"].as_array().unwrap();
    assert_eq!(pairs.len(), 2);
    assert!(pairs.iter().all(|pair| pair["domain"] == "sql" && pair["raw"]["verdict"] == "fail"));
    assert!(pairs.iter().filter(|pair|pair["split"]=="calibration_fit").all(|pair|pair["scaffolded"]["verdict"]=="pass"));
    for arm in pairs.iter().flat_map(|pair| [&pair["raw"], &pair["scaffolded"]]) {
        let cursor = &arm["cursor"];
        assert_eq!(cursor["kind"], "thinking_entry");
        let prefix = cursor["spans"].as_array().unwrap();
        assert_eq!(prefix.last().unwrap()["requested_bank"], "ThinkingStance");
        assert!(prefix.iter().all(|span| span["bank"] == "Base"));
    }
    let counts=&fragment["guard_outcomes"]["sql"];
    let guard_count=pairs.iter().filter(|p|p["split"]=="dev_guard").count() as u64;
    if guard_count>0 {assert_eq!(counts["rescued"].as_u64().unwrap()+counts["unchanged_fail"].as_u64().unwrap(), guard_count);}
    let binding = &fragment["sidecar"];
    let path = temp_dir.path().join(binding["sidecar_rel_path"].as_str().unwrap());
    let (_, tensors) = portia_compiler::ir::lowered_plan::bind_and_verify_activation_sidecar(
        &path, binding["raw_safetensors_sha256"].as_str(), binding["logical_capture_sha256"].as_str(),
    ).unwrap();
    assert!(tensors["stance.raw_residual.22"].iter().all(|row| row[79] == 0.));
    assert!(tensors["stance.scaffolded_residual.22"].iter().all(|row| row[79] == 4.));
    assert_eq!(receipt.status, OracleCaptureHarvestStatus::Ok);
    assert_eq!(receipt.target_layer, 22);
    assert_eq!(receipt.base_intermediate_size, 32);
    assert_eq!(receipt.train_episodes_harvested, 2);
    assert!(receipt.branch_nodes_harvested >= 2);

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
    let fit: portia_compiler::cartridge_compile::gpu_fit::FitEvidence =
        serde_json::from_value(raw_cap["fit_evidence"].clone()).unwrap();
    let histories = &fit.physical_histories;
    assert!(!histories.tapes.is_empty());
    for (leaf, rows) in &fit.stages {
        let origins = &histories.rows[leaf];
        assert_eq!(rows.len(), origins.len());
        for (row, origin) in rows.iter().zip(origins) {
            let measured = &histories.tapes[origin.expect("operational SQL capture has a recorded prefix")];
            assert_eq!((&measured.world_id, &measured.pack, measured.fold, measured.role),
                       (&row.world_id, &row.pack, row.fold, row.role));
            assert!(!measured.spans.is_empty());
            assert!(measured.spans.iter().all(|s| !s.token_ids.is_empty()));
            assert!(measured.spans.windows(2).all(|spans| (spans[0].requested_bank, spans[0].bank) != (spans[1].requested_bank, spans[1].bank)));
        }
    }
    assert!(histories.tapes.iter().flat_map(|tape| &tape.spans).all(|span| span.bank == portia_core::CartridgeBank::Base));
    assert!(raw_cap.get("activations").is_none());
    assert!(raw_cap.get("residuals").is_none());
    assert_eq!(
        raw_cap["capture_row_token_ids"].as_array().unwrap().len(),
        receipt.total_captured_states
    );
    assert!(receipt.diagnostic);
    assert_eq!(raw_cap["status"], "diagnostic_activations");
    assert_eq!(raw_cap["capture_scope"]["independent_worlds"], 2);
    assert!(raw_cap["capture_scope"]["reasons"].as_array().unwrap().iter().any(|reason|
        reason.as_str().unwrap().contains("requires 24 independent worlds")));
    assert_eq!(raw_cap["sibling_pairs"]["family_coverage"]["dispatch_observed_miss"]["attempted"], 2);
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
    let spans = raw_cap["operational_tape"]["spans"].as_array().unwrap();
    let prefixes = raw_cap["operational_tape"]["prefixes"].as_array().unwrap();
    assert_eq!(raw_cap["operational_tape"]["schema_version"], 2);
    let mut history_span_count = 0;
    let replies = raw_cap["operational_tape"]["driver_replies"].as_object().unwrap();
    let mut observed_replies = std::collections::BTreeSet::new();
    let mut executed_replies = std::collections::BTreeSet::new();
    let mut seen_ddl = false;
    let mut accepted_terminal_count = 0;
    let source_languages: std::collections::BTreeMap<_, _> = source_trees.iter().flat_map(|tree|
        tree.nodes.iter().map(move |node|
            ((tree.tree_id.as_str(), node.node_id()), node.language().iso_code())
        )
    ).collect();
    let mut observed_languages = std::collections::BTreeSet::new();
    for decision in raw_cap["oracle_decisions"].as_array().unwrap() {
        let tape = &decision["tape"];
        let node = (decision["tree_id"].as_str().unwrap(), decision["node_id"].as_u64().unwrap() as usize);
        let language = decision["language"].as_str().unwrap();
        assert_eq!(language, source_languages[&node]);
        observed_languages.insert(language);
        assert_eq!(tape["entry_prompt_turn"].as_u64().unwrap() == 0, decision["entry"] == "cold");
        assert_eq!(tape["entry_prompt_sha256"].as_str().unwrap().len(), 64);
        assert_eq!(tape["history_sha256"].as_str().unwrap().len(), 64);
        if let Some(digest) = tape["driver_reply"]["wire_sha256"].as_str() {
            use sha2::{Digest, Sha256};
            let wire = replies[digest].as_str().unwrap();
            assert_eq!(digest, format!("{:x}", Sha256::digest(wire.as_bytes())));
            executed_replies.insert(digest);
        }
        let turn = tape["turn"].as_array().unwrap();
        assert_eq!(turn.len(), 5);
        assert_eq!(tape["router"]["span"], turn[1]);
        let active_thought = &spans[turn[0].as_u64().unwrap() as usize];
        assert_eq!(decision["post_think"]["token_ids"], active_thought["token_ids"]);
        let plan_span = &spans[turn[2].as_u64().unwrap() as usize];
        assert!(plan_span["text"].as_str().unwrap().contains(decision["generated_plan_line"].as_str().unwrap()));
        let mut history = tape["history"].as_u64();
        while let Some(id) = history {
            let prefix = &prefixes[id as usize];
            let span = &spans[prefix["span"].as_u64().unwrap() as usize];
            if let Some(observation) = prefix.get("observation") {
                assert!(span["kind"].get("ToolObservation").is_some());
                observed_replies.insert(observation["wire_sha256"].as_str().unwrap());
                if observation["kind"] == "describe" {
                    let text = span["text"].as_str().unwrap();
                    for table in observation["ddl"].as_array().unwrap() {
                        for column in table["columns"].as_array().unwrap() {
                            let lo = column["bytes"][0].as_u64().unwrap() as usize;
                            let hi = column["bytes"][1].as_u64().unwrap() as usize;
                            assert_eq!(text[lo..hi], portia_sql::session::format_ddl_ident(column["name"].as_str().unwrap()));
                            seen_ddl = true;
                        }
                    }
                }
            }
            history_span_count += 1;
            history = prefix["parent"].as_u64();
            assert!(history.is_none_or(|parent| parent < id));
        }
        let span = &spans[tape["payload"]["span"].as_u64().unwrap() as usize];
        assert_eq!(tape["payload"]["span"], tape["turn"][3]);
        if let Some(receipt) = tape["driver_reply"]["terminal"].as_object() {
            use sha2::{Digest, Sha256};
            let (mode, claim) = receipt.iter().next().unwrap();
            assert_eq!(receipt.len(), 1);
            assert!(matches!(mode.as_str(), "result" | "abstain"));
            let bounds = tape["payload"]["bytes"].as_array().unwrap();
            let start = bounds[0].as_u64().unwrap() as usize;
            let end = bounds[1].as_u64().unwrap() as usize;
            let body = &span["text"].as_str().unwrap()[start..end];
            assert_eq!(
                claim["payload_sha256"],
                format!("{:x}", Sha256::digest(body.trim().as_bytes()))
            );
            accepted_terminal_count += 1;
        }
        if let Some(statement) = tape["sql"].as_object() {
            for select in statement["select"].as_array().unwrap() {
                let lo = select["bytes"][0].as_u64().unwrap() as usize;
                let hi = select["bytes"][1].as_u64().unwrap() as usize;
                assert!(span["text"].as_str().unwrap()[lo..hi].eq_ignore_ascii_case("select"));
            }
        }
        if let Some(fork) = tape["result_fork"].as_object() {
            let target = span["token_ids"][fork["token"].as_u64().unwrap() as usize].as_u64().unwrap();
            let start = decision["router_row"].as_u64().unwrap() as usize;
            let count = decision["capture_row_count"].as_u64().unwrap() as usize;
            if decision["warranted"] == true {
                let rows = &raw_cap["capture_row_token_ids"].as_array().unwrap()[start..start + count];
                assert!(rows.iter().any(|id| id.as_u64() == Some(target)));
            }
        }
    }
    assert!(!observed_replies.is_disjoint(&executed_replies));
    assert!(accepted_terminal_count > 0);
    assert!(seen_ddl);
    assert!(observed_languages.len() > 1, "expected multilingual calibration decisions");
    assert!(history_span_count > prefixes.len() * 2);
    assert_eq!(next_row, receipt.total_captured_states);
    assert!(receipt.rule_support.values().all(|r| r.worlds > 0 && r.trajectories >= r.worlds));
    assert!(raw_cap["empty_result_fork_rows"].is_array());
    assert!(raw_cap["nonempty_result_fork_rows"].is_array());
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
    assert_eq!(EpistemicRuleTag::ALL.len(), 21);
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
        EpistemicRuleTag::ALL.len(),
        "OrientTrunk must restore all unimodal EpistemicRuleTag obligations"
    );
    let mut slots = std::collections::BTreeSet::new();
    for ob in &orient_obs {
        let lo = ob["slot_lo"].as_u64().unwrap();
        let hi = ob["slot_hi"].as_u64().unwrap();
        assert_eq!(ob["layer"], 22);
        assert_eq!(hi - lo, 2);
        assert!((lo..hi).all(|slot| slots.insert(slot)));
        assert_eq!(ob["theta_rad"].as_f64(), Some(portia_sql_recipes::SQL_ORIENT_MICROTURN_RAD));
        assert_eq!(ob["gate_target"].as_f64(), Some(4.2));
        assert_eq!(ob["gate_neg_target"].as_f64(), Some(-8.3));
    }

    assert_eq!(slots, (32..32 + 2 * EpistemicRuleTag::ALL.len() as u64).collect());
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
    assert!(!receipt
        .payload_positive_counts
        .contains_key("payload_read_explicit_proj"));
    let result_obligations: Vec<_> = raw_cap["obligations"].as_array().unwrap().iter()
        .filter(|ob| ob["bank_name"] == "ModePayload:Result").collect();
    assert!(result_obligations.is_empty());
    for mode in Mode::ALL {
        let plan_key = format!("plan_{}_close_0_198", mode.typed_name().to_ascii_lowercase());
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

    assert!(receipt.payload_positive_counts.get("payload_write_opener_220").copied().unwrap_or(0) > 0);
    let openers: std::collections::BTreeSet<u64> = receipt.payload_positive_counts.keys()
        .filter_map(|key| key.strip_prefix("payload_write_opener_"))
        .map(|id| id.parse().unwrap()).collect();
    for &verb in &openers {
        let id = format!("payload_write_opener_{verb}");
        let obligation = raw_cap["obligations"].as_array().unwrap().iter()
            .find(|o| o["obligation_id"] == id).unwrap();
        assert_eq!(obligation["bank_name"], "ModePayload:Write");
        let suppressed = obligation["readout_contrast"]["suppress_token_ids"].as_array().unwrap()
            .iter().map(|value| value.as_u64().unwrap()).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(suppressed, openers.iter().copied().filter(|other| *other != verb).collect());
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

    let err = super::operational::assert_diagnostic_capture_rejected_by_release_sealed(&capture_json_path);
    assert!(
        err.contains("requires 24 independent worlds"),
        "{err}"
    );

    // Offline CPU re-binding (`rebind_oracle_capture_bundle`) at a modified `target_layer` (`22 -> 23`):
    // 1. Mode (a): source `.activations.safetensors` present on disk (carried forward alongside updated seal + geometry)
    let rebound_full = temp_dir.path().join("rebound_layer23_full.json");
    let rebind_full_rcpt = rebind_oracle_capture_bundle(
        &capture_json_path,
        &rebound_full,
        &OracleCaptureRebindConfig {
            checkpoint_dir: Some(ckpt_dir.clone()),
            model: ckpt_dir.to_string_lossy().into_owned(),
            target_layer: Some(23),
            ..OracleCaptureRebindConfig::default()
        },
    )
    .expect("offline rebind with source sidecar present must succeed");
    assert_eq!(rebind_full_rcpt.target_layer, 23);
    assert_eq!(rebind_full_rcpt.reference_trees_acquired, 0);
    assert_eq!(rebind_full_rcpt.total_captured_states, receipt.total_captured_states);
    assert_eq!(rebind_full_rcpt.rule_positive_counts, receipt.rule_positive_counts);
    assert_eq!(rebind_full_rcpt.payload_positive_counts, receipt.payload_positive_counts);
    let (_, full_plan) = portia_sql_recipes::read_sql_fit_capture(
        &rebound_full,
        Some(&ckpt_dir),
        portia_compiler::wire::fitting::CompilationMode::WindTunnelRapid,
    )
    .expect("read_sql_fit_capture must accept rebound capture at moved target_layer");
    assert_eq!(full_plan.target_layer, 23);
    let (recorded_plan, _) = portia_sql_recipes::sql_circuit_plan_from_capture_json(
        &rebound_full,
        Some(&ckpt_dir.join("tokenizer.json")),
        portia_sql_recipes::CaptureRecipeSelection::Recorded,
    )
    .expect("sql_circuit_plan_from_capture_json must accept rebound capture");
    assert_eq!(recorded_plan.target_layer, 23);

    // 2. Mode (b): portable tape-only mode (neither `.activations.safetensors` nor sibling `effective_tokenizer.json` present)
    let portable_dir = temp_dir.path().join("portable_tape_only");
    std::fs::create_dir_all(&portable_dir).unwrap();
    let portable_source = portable_dir.join("portable_source.json");
    std::fs::copy(&capture_json_path, &portable_source).unwrap();
    assert!(
        !portable_dir
            .join("on_policy_captures.json.activations.safetensors")
            .exists()
            && !portable_dir.join("effective_tokenizer.json").exists()
    );
    let portable_rebound = portable_dir.join("portable_rebound_layer23.json");
    let portable_rcpt = rebind_oracle_capture_bundle(
        &portable_source,
        &portable_rebound,
        &OracleCaptureRebindConfig {
            checkpoint_dir: Some(ckpt_dir.clone()),
            model: ckpt_dir.to_string_lossy().into_owned(),
            target_layer: Some(23),
            ..OracleCaptureRebindConfig::default()
        },
    )
    .expect("portable tape-only rebind without source sidecar must succeed");
    assert_eq!(portable_rcpt.target_layer, 23);
    assert_eq!(portable_rcpt.reference_trees_acquired, 0);
    assert!(portable_dir.join("effective_tokenizer.json").is_file());
    let (_, portable_tensors) = portia_compiler::ir::lowered_plan::bind_and_verify_activation_sidecar(
        &portable_dir.join("portable_rebound_layer23.json.activations.safetensors"),
        None,
        None,
    )
    .unwrap();
    assert!(portable_tensors.keys().any(|k| k.starts_with("geometry.")));
    assert!(!portable_tensors.keys().any(|k| k.starts_with("activations.")));
    let (portable_spec, portable_plan) = portia_sql_recipes::read_sql_fit_capture(
        &portable_rebound,
        Some(&ckpt_dir),
        portia_compiler::wire::fitting::CompilationMode::WindTunnelRapid,
    )
    .expect("read_sql_fit_capture must accept portable geometry+seal sidecar");
    assert_eq!(
        portable_tensors.contains_key("semantic_history_sha256"),
        portable_spec.fit_evidence.semantic_binding().unwrap().is_some()
    );
    assert_eq!(portable_plan.target_layer, 23);
    assert!(portable_spec.activations.is_empty());
    let (portable_recorded, _) = portia_sql_recipes::sql_circuit_plan_from_capture_json(
        &portable_rebound,
        Some(&ckpt_dir.join("tokenizer.json")),
        portia_sql_recipes::CaptureRecipeSelection::Recorded,
    )
    .expect("sql_circuit_plan_from_capture_json must accept portable tape-only capture");
    assert_eq!(portable_recorded.target_layer, 23);
}
