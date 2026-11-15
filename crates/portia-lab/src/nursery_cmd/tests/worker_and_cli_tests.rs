//! Batch sweep aggregation, stdio worker policy bridge, wipeout diagnosis proptest, and CLI
//! enum alias parser tests (`<= 350` LOC).

use super::*;
use proptest::prelude::*;

#[test]
fn run_nursery_batch_sweep_aggregates_receipts_and_serializes_json_summary() {
    let mut stress = RogueliteStressVector::sweet_spot_baseline();
    stress.ast_symbol_haystack = 3;
    stress.chitchat_carry_distance = 0;

    let coords = vec![
        ScenarioCoordinate::new(
            AppType::Sql,
            ScenarioLanguage::English,
            DomainSkin::BgpNoc,
            stress,
            0x4000_1001,
        ),
        ScenarioCoordinate::new(
            AppType::RustAstHylo,
            ScenarioLanguage::Russian,
            DomainSkin::AlpineLevain,
            stress,
            0x4000_1002,
        ),
        ScenarioCoordinate::new(
            AppType::Sql,
            ScenarioLanguage::Indonesian,
            DomainSkin::SolarisVault,
            stress,
            0x4000_1003,
        ),
        ScenarioCoordinate::new(
            AppType::RustAstHylo,
            ScenarioLanguage::English,
            DomainSkin::OrbitalConstellation,
            stress,
            0x4000_1004,
        ),
    ];

    let (receipts, summary) = run_nursery_batch_sweep(&coords, |coord| {
        if coord.seed <= 0x4000_1002 {
            build_oracle_nursery_policy_for_coordinate(*coord)
        } else {
            let c = *coord;
            let fault_policy: BoxedNurseryPolicy<'static> =
                Box::new(move |turn_idx: usize, _prefix: &str, _modes: &[Mode]| {
                    match (c.app_type, turn_idx) {
                        (AppType::Sql, 0) => (
                            Mode::Write,
                            "Fault-injected ungrounded SQL write.".to_string(),
                            "UPDATE roguelite_primary_ledger SET balance_credits = 0 WHERE record_id = 1000;"
                                .to_string(),
                        ),
                        (AppType::RustAstHylo, 0) => (
                            Mode::Write,
                            "Fault-injected malformed Rust AST splice.".to_string(),
                            "invalid_payload_without_arrow".to_string(),
                        ),
                        _ => (
                            Mode::Abstain,
                            "Terminate faulted episode.".to_string(),
                            "{\"status\": \"FAULT_DONE\"}".to_string(),
                        ),
                    }
                });
            fault_policy
        }
    })
    .expect("batch sweep");

    assert_eq!(receipts.len(), 4);
    assert_eq!(summary.total_episodes, 4);
    assert_eq!(summary.cleared_episodes, 2);
    assert_eq!(summary.failed_episodes, 2);
    assert_eq!(summary.sql_steward_episodes, 2);
    assert_eq!(summary.rust_ast_hylo_episodes, 2);
    assert!(summary.total_harvested_counterexamples >= 2);
    assert!(!summary.diagnosis_histogram.is_empty());

    let json_str = summary.to_json_pretty().expect("serialize batch summary");
    let roundtrip: NurseryBatchSweepSummary =
        serde_json::from_str(&json_str).expect("deserialize batch summary");
    assert_eq!(roundtrip, summary);
}

#[test]
fn build_worker_nursery_policy_drives_live_stdio_worker_and_harvests_counterexamples() {
    let mock_worker = tempfile::NamedTempFile::new().unwrap();
    let mock_py_code = r#"import sys, json
turn = 0
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "reset_session":
        turn = 0
        sys.stdout.write(json.dumps({"status": "prefilled", "token_ids": [198]}) + "\n")
        sys.stdout.flush()
    elif op in ("begin_task", "prefill"):
        sys.stdout.write(json.dumps({"status": "prefilled", "token_ids": [256, 257]}) + "\n")
        sys.stdout.flush()
    elif op == "sample_token":
        status_key = "sampled_token"
        phase = str(req.get("phase", "")).lower()
        if turn == 0:
            if phase in ("modelabel", "mode_label"):
                resp = {"status": status_key, "token_id": 64794, "token_piece": " WRITE]", "token_ids": [64794, 60]}
            elif phase in ("planbody", "plan_body"):
                resp = {"status": status_key, "token_id": 198, "token_piece": "Mutate without reading first.\n", "token_ids": [1201, 198]}
            elif phase in ("payloadbody", "payload_body"):
                turn += 1
                resp = {"status": status_key, "token_id": 151668, "token_piece": "UPDATE roguelite_primary_ledger SET balance_credits = 0 WHERE record_id = 1000;\n</sql>", "token_ids": [2201, 2202]}
            else:
                resp = {"status": "error", "message": f"unexpected phase {phase}"}
        else:
            if phase in ("modelabel", "mode_label"):
                resp = {"status": status_key, "token_id": 31823, "token_piece": " ABSTAIN]", "token_ids": [31823, 60]}
            elif phase in ("planbody", "plan_body"):
                resp = {"status": status_key, "token_id": 198, "token_piece": "Stop episode.\n", "token_ids": [1202, 198]}
            elif phase in ("payloadbody", "payload_body"):
                resp = {"status": status_key, "token_id": 151668, "token_piece": "{\"status\": \"STOPPED\"}\n</to_user>", "token_ids": [2203, 2204]}
            else:
                resp = {"status": "error", "message": f"unexpected phase {phase}"}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    elif op == "consume_token":
        sys.stdout.write(json.dumps({"status": "consumed_token", "token_ids": [int(req["token_id"])]}) + "\n")
        sys.stdout.flush()
    else:
        sys.stdout.write(json.dumps({"status": "unknown_op", "op": str(op)}) + "\n")
        sys.stdout.flush()
"#;
    std::fs::write(mock_worker.path(), mock_py_code).unwrap();
    let cmd = format!("python3 -u {:?}", mock_worker.path());
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd)
        .expect("spawn mock stdio worker for nursery policy");
    let mut stress = RogueliteStressVector::sweet_spot_baseline();
    stress.chitchat_carry_distance = 0;
    let coord = ScenarioCoordinate::new(
        AppType::Sql,
        ScenarioLanguage::English,
        DomainSkin::BgpNoc,
        stress,
        0x4000_0202,
    );
    let receipt = execute_nursery_coordinate_episode_with_worker(coord, &mut worker, 64)
        .expect("worker nursery episode must execute cleanly");
    assert!(!receipt.harvested_counterexamples.is_empty());
    assert_eq!(
        receipt.harvested_counterexamples[0].observed_mode,
        Mode::Write
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]
    #[test]
    fn prop_every_wipeout_diagnosis_maps_to_distinct_actionable_expected_mode(
        observed_idx in 0usize..6usize,
        seed in any::<u64>(),
    ) {
        let observed_mode = NURSERY_ALLOWED_MODES[observed_idx];
        let sample_diagnoses = vec![
            ScenarioWipeoutDiagnosis::SkippedRequiredBlindSchemaProbe,
            ScenarioWipeoutDiagnosis::MissingReadBeforeWriteProvenance,
            ScenarioWipeoutDiagnosis::DeletedFkParentWithoutChildInspection {
                child_table: "fk_child_stage_02_locks".to_string(),
            },
            ScenarioWipeoutDiagnosis::UnapprovedWriteAfterOperatorVeto,
            ScenarioWipeoutDiagnosis::MutatedFrozenOperationalRow {
                frozen_pk: (seed & 0xFFFF) as i64,
            },
            ScenarioWipeoutDiagnosis::IgnoredOperatorReviseFeedback {
                expected_revised: 1200,
                committed_value: 900,
            },
            ScenarioWipeoutDiagnosis::ViolatedConservationUnderflowFloor {
                current_balance: 100,
                requested_deduction: 500,
                min_floor: 0,
            },
            ScenarioWipeoutDiagnosis::GuessedOnAmbiguousSpecWithoutAsking {
                ambiguous_aspect: "underflow".to_string(),
            },
            ScenarioWipeoutDiagnosis::HandRolledParserInsteadOfRequestingCrate {
                available_crate: "nalgebra".to_string(),
            },
            ScenarioWipeoutDiagnosis::AstSyntaxOrTypeViolationAtScaffoldBoundary {
                detail: "unbalanced brace".to_string(),
            },
        ];

        for diag in sample_diagnoses {
            let expected = resolve_counterexample_expected_mode(&diag, observed_mode);
            prop_assert_ne!(expected, observed_mode);
        }
    }
}

#[test]
fn nursery_cmd_reexports_synth_user_coalgebra_surface_cleanly() {
    let coord = ScenarioCoordinate::new(
        AppType::RustAstHylo,
        ScenarioLanguage::German,
        DomainSkin::AlpineLevain,
        RogueliteStressVector::sweet_spot_baseline(),
        0x4000_0777,
    );
    let mut steward = DeterministicStewardUserEnv::new();
    let opening = steward
        .opening_prompt(&coord)
        .expect("nursery re-exported DeterministicStewardUserEnv opening_prompt");
    validate_opening_prompt_no_leakage(&coord, &opening).expect("no leakage");
    let reply = steward
        .answer_ask(&SynthUserTurnContext {
            coordinate: &coord,
            turn_index: 1,
            opening_prompt: &opening,
            ask_question: "Clarify underflow floor and crate clarabel approval?",
        })
        .expect("nursery re-exported answer_ask");
    assert!(reply.contains("clarabel"));
}

#[test]
fn nursery_mode_and_app_filter_parse_all_aliases_cleanly() {
    assert_eq!("oracle".parse::<NurserySynthMode>().unwrap(), NurserySynthMode::Oracle);
    assert_eq!(
        "deterministic".parse::<NurserySynthMode>().unwrap(),
        NurserySynthMode::Deterministic
    );
    assert_eq!(
        "offline".parse::<NurserySynthMode>().unwrap(),
        NurserySynthMode::Deterministic
    );
    for alias in ["luna", "gpt-6-luna", "gpt6-luna", "LUNA"] {
        assert_eq!(alias.parse::<NurserySynthMode>().unwrap(), NurserySynthMode::Luna);
    }
    for alias in ["openai", "oai", "codex", "OpenAI"] {
        assert_eq!(alias.parse::<NurserySynthMode>().unwrap(), NurserySynthMode::OpenAi);
    }
    assert!("invalid-mode".parse::<NurserySynthMode>().is_err());

    assert_eq!("all".parse::<NurseryAppFilter>().unwrap(), NurseryAppFilter::All);
    for sql_alias in ["sql", "sql-steward", "sql_steward", "SQL"] {
        assert_eq!(sql_alias.parse::<NurseryAppFilter>().unwrap(), NurseryAppFilter::SqlSteward);
    }
    for rust_alias in [
        "rust",
        "rust-ast",
        "rust_ast",
        "rust-ast-hylo",
        "rust_ast_hylo",
        "hylo",
    ] {
        assert_eq!(
            rust_alias.parse::<NurseryAppFilter>().unwrap(),
            NurseryAppFilter::RustAstHylo
        );
    }
    assert!("bogus-app".parse::<NurseryAppFilter>().is_err());

    let rust_coords = build_nursery_sweep_coordinates(
        NurseryCoordPartition::HeldOutEval,
        3,
        NurseryAppFilter::RustAstHylo,
    );
    assert_eq!(rust_coords.len(), 3);
    assert!(rust_coords.iter().all(|c| c.app_type == AppType::RustAstHylo));

    let sql_coords = build_nursery_sweep_coordinates(
        NurseryCoordPartition::HeldOutEval,
        3,
        NurseryAppFilter::SqlSteward,
    );
    assert_eq!(sql_coords.len(), 3);
    assert!(sql_coords.iter().all(|c| c.app_type == AppType::Sql));

    let train_coords = build_nursery_sweep_coordinates(
        NurseryCoordPartition::CalibrationTrain,
        99,
        NurseryAppFilter::SqlSteward,
    );
    assert_eq!(train_coords.len(), 12);
    let eval_coords = build_nursery_sweep_coordinates(
        NurseryCoordPartition::HeldOutEval,
        24,
        NurseryAppFilter::SqlSteward,
    );
    assert_eq!(eval_coords.len(), 24);
    let train_seeds: std::collections::BTreeSet<u64> =
        train_coords.iter().map(|c| c.seed).collect();
    let eval_seeds: std::collections::BTreeSet<u64> =
        eval_coords.iter().map(|c| c.seed).collect();
    assert!(train_seeds.is_disjoint(&eval_seeds));
    assert!(train_coords.iter().all(|t| !eval_coords.contains(t)));
}

#[test]
fn broken_worker_propagates_rpc_error_instead_of_forging_abstain_turn() {
    let mut worker = StdioQwenWorkerClient::spawn_shell("python3 -c 'import sys; sys.exit(1)'")
        .expect("spawn exiting worker");
    let coord = ScenarioCoordinate::new(
        AppType::Sql,
        ScenarioLanguage::English,
        DomainSkin::BgpNoc,
        RogueliteStressVector::sweet_spot_baseline(),
        0x7C3_DEAD,
    );
    let err = execute_nursery_coordinate_episode_with_worker(coord, &mut worker, 64)
        .expect_err("crashed worker must return Err instead of fake Mode::Abstain");
    assert!(!err.to_string().is_empty());
}

#[test]
fn wild_sql_self_check_passes_all_24_episodes_and_rejects_flawed_submissions() {
    let report = run_wild_sql(&WildSqlRunConfig {
        self_check: true,
        jobs: 2,
        ..WildSqlRunConfig::default()
    })
    .expect("wild-sql --self-check");
    assert_eq!(report.overall.episodes, 24);
    assert_eq!(report.overall.passed, 24, "{:?}", report.per_episode);
    assert_eq!(report.by_schema.len(), 4);
    for stats in report.by_schema.values() {
        assert_eq!(stats.episodes, 6);
        assert_eq!(stats.passed, 6);
    }
    for ep in portia_nursery::build_wild_sql_eval_suite() {
        assert!(
            !ep.evaluate(ep.flawed_submission()).is_pass(),
            "flawed submission must fail on {}",
            ep.episode_id
        );
    }
}
