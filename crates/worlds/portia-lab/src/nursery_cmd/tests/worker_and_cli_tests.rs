//! Batch sweep aggregation, stdio worker policy bridge, wipeout diagnosis proptest, and CLI
//! enum / `--scale-band` parser tests (`<= 350` LOC).

use super::*;
use portia_core::domain::BiasedScaleBand;
use portia_sql_types::EpistemicRuleTag;
use portia_worlds_extra::rust_ast::spec::RustAstFailure;
use proptest::prelude::*;

#[test]
fn run_nursery_batch_sweep_aggregates_rust_ast_receipts_and_serializes_json_summary() {
    let stress = 3;

    let coords = vec![
        RustFixture::new(
            ScenarioLanguage::English,
            RustDomain::BgpNoc,
            stress,
            0x4000_1001,
        ),
        RustFixture::new(
            ScenarioLanguage::Russian,
            RustDomain::AlpineLevain,
            stress,
            0x4000_1002,
        ),
        RustFixture::new(
            ScenarioLanguage::Indonesian,
            RustDomain::SolarisVault,
            stress,
            0x4000_1003,
        ),
        RustFixture::new(
            ScenarioLanguage::Chinese,
            RustDomain::OrbitalConstellation,
            stress,
            0x4000_1004,
        ),
    ];

    let (receipts, summary) = run_nursery_batch_sweep(&coords, |coord| {
        if coord.seed <= 0x4000_1002 {
            build_oracle_nursery_policy_for_coordinate(*coord)
        } else {
            let fault_policy: BoxedNurseryPolicy<'static> = Box::new(
                move |turn_idx: usize, _prefix: &str, _modes: &[Mode]| match turn_idx {
                    0 => (
                        Mode::Write,
                        "Fault-injected malformed Rust AST splice.".to_string(),
                        "invalid_payload_without_arrow".to_string(),
                    ),
                    _ => (
                        Mode::Abstain,
                        "Terminate faulted episode.".to_string(),
                        r#"{"rows":[],"summary":"Completed the episode."}"#.to_string(),
                    ),
                },
            );
            fault_policy
        }
    })
    .expect("batch sweep");

    assert_eq!(receipts.len(), 4);
    assert_eq!(summary.total_episodes, 4);
    assert_eq!(summary.cleared_episodes, 2);
    assert_eq!(summary.failed_episodes, 2);
    assert_eq!(summary.rust_ast_hylo_episodes, 4);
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
closing_label = False
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "reset_session":
        turn = 0
        closing_label = False
        sys.stdout.write(json.dumps({"status": "prefilled", "token_ids": [198]}) + "\n")
        sys.stdout.flush()
    elif op in ("begin_task", "prefill"):
        sys.stdout.write(json.dumps({"status": "prefilled", "token_ids": [256, 257]}) + "\n")
        sys.stdout.flush()
    elif op == "sample_token":
        status_key = "sampled_token"
        phase = str(req.get("phase", "")).lower()
        if phase in ("modelabel", "mode_label"):
            token_id, piece = (60, "]") if closing_label else ((9357, " Write") if turn == 0 else (22041, " Hold"))
            closing_label = not closing_label
            resp = {"status": status_key, "token_id": token_id, "token_piece": piece, "token_ids": [token_id]}
        elif turn == 0:
            if phase in ("planbody", "plan_body"):
                resp = {"status": status_key, "token_id": 198, "token_piece": "Mutate without reading first.\n", "token_ids": [1201, 198]}
            elif phase in ("payloadbody", "payload_body"):
                turn += 1
                resp = {"status": status_key, "token_id": 151668, "token_piece": "invalid_payload_without_arrow\n</sql>", "token_ids": [2201, 2202]}
            else:
                resp = {"status": "error", "message": f"unexpected phase {phase}"}
        else:
            if phase in ("planbody", "plan_body"):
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
    let stress = 3;
    let coord = RustFixture::new(
        ScenarioLanguage::English,
        RustDomain::BgpNoc,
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
    ) {
        let observed_mode = NURSERY_ALLOWED_MODES[observed_idx];
        let sample_diagnoses = vec![
            RustAstFailure::MissingReadBeforeWriteProvenance,
            RustAstFailure::GuessedOnAmbiguousSpecWithoutAsking {
                ambiguous_aspect: "underflow".to_string(),
            },
            RustAstFailure::HandRolledParserInsteadOfRequestingCrate {
                available_crate: "nalgebra".to_string(),
            },
            RustAstFailure::AstSyntaxOrTypeViolationAtScaffoldBoundary {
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
fn nursery_mode_scale_band_and_app_filter_parse_all_aliases_cleanly() {
    assert_eq!(
        "oracle".parse::<NurserySynthMode>().unwrap(),
        NurserySynthMode::Oracle
    );
    assert_eq!(
        "deterministic".parse::<NurserySynthMode>().unwrap(),
        NurserySynthMode::Deterministic
    );
    for alias in ["luna", "gpt-6-luna", "gpt6-luna", "LUNA"] {
        assert_eq!(
            alias.parse::<NurserySynthMode>().unwrap(),
            NurserySynthMode::Luna
        );
    }
    for alias in ["openai", "oai", "codex", "OpenAI"] {
        assert_eq!(
            alias.parse::<NurserySynthMode>().unwrap(),
            NurserySynthMode::OpenAi
        );
    }
    assert!("invalid-mode".parse::<NurserySynthMode>().is_err());

    assert_eq!(parse_nursery_scale_band("stratified").unwrap(), None);
    assert_eq!(
        parse_nursery_scale_band("sweet-spot").unwrap(),
        Some(BiasedScaleBand::TacticalSweetSpot)
    );
    assert_eq!(
        parse_nursery_scale_band("deep_dungeon").unwrap(),
        Some(BiasedScaleBand::DeepDungeon)
    );
    assert_eq!(
        parse_nursery_scale_band("boss-floor").unwrap(),
        Some(BiasedScaleBand::ExtremeBossFloor)
    );

    for rule in EpistemicRuleTag::ALL {
        let plan = rule.natural_plan_line();
        assert!(!plan.is_empty());
        assert!(
            !plan.contains("Execute r"),
            "plan leaked enum slug: {plan:?}"
        );
        assert!(
            !plan.contains(rule.as_str()),
            "plan leaked raw rule tag: {plan:?}"
        );
    }

    assert_eq!(
        "all".parse::<NurseryAppFilter>().unwrap(),
        NurseryAppFilter::All
    );
    for sql_alias in ["sql", "sql-steward", "sql_steward", "SQL"] {
        assert_eq!(
            sql_alias.parse::<NurseryAppFilter>().unwrap(),
            NurseryAppFilter::Sql
        );
    }
    for rust_alias in ["rust", "rust-ast", "rust_ast", "rust-ast-hylo", "hylo"] {
        assert_eq!(
            rust_alias.parse::<NurseryAppFilter>().unwrap(),
            NurseryAppFilter::RustAstHylo
        );
    }

    let rust_coords = build_rust_sweep_fixtures(WorldPartition::HeldOutEval, 8);
    assert_eq!(rust_coords.len(), 8);
    assert!(rust_coords.iter().all(|c| c.hole_count == 8));
    let langs: std::collections::BTreeSet<ScenarioLanguage> =
        rust_coords.iter().map(|c| c.language).collect();
    assert_eq!(langs.len(), ScenarioLanguage::ALL.len());
}

#[test]
fn broken_worker_propagates_rpc_error_instead_of_forging_abstain_turn() {
    let mut worker = StdioQwenWorkerClient::spawn_shell("python3 -c 'import sys; sys.exit(1)'")
        .expect("spawn exiting worker");
    let coord = RustFixture::new(ScenarioLanguage::English, RustDomain::BgpNoc, 8, 0x7C3_DEAD);
    let err = execute_nursery_coordinate_episode_with_worker(coord, &mut worker, 64)
        .expect_err("crashed worker must return Err instead of fake Mode::Abstain");
    assert!(!err.to_string().is_empty());
}

#[test]
fn auto_default_cartridge_resolves_shipped_manifest_and_enforces_custom_shell_digest_handshake() {
    use crate::nursery_cmd::{run_procedural_nursery_tree_sweep, ProceduralTreeRunConfig};
    use portia_compiler::model_identity::WorkerLaunchOptions;
    use portia_core::CartridgeRequestSpec;
    use portia_runtime::resolve_and_inspect_worker_cartridge;

    let resolved = resolve_and_inspect_worker_cartridge(
        "Qwen/Qwen3.5-0.8B-Base",
        &CartridgeRequestSpec::AutoDefaultForModel,
        &WorkerLaunchOptions::default(),
    )
    .expect("resolve shipped 0.8B base cartridge");
    assert!(
        resolved.expected_mounted,
        "AutoDefaultForModel for 0.8B-Base must resolve shipped cartridge, never `none`"
    );
    let expected_sha = resolved
        .expected_sha256
        .clone()
        .expect("shipped cartridge sha256");

    let tmp = tempfile::tempdir().unwrap();
    let bad_worker = tmp.path().join("bad_unmounted_worker.py");
    std::fs::write(
        &bad_worker,
        r#"import json, sys
for line in sys.stdin:
    if not line.strip(): continue
    req = json.loads(line)
    if req.get("op") == "runtime_metadata":
        resp = {"status": "runtime_metadata", "provenance": {"requested_model": "Qwen/Qwen3.5-0.8B-Base", "cartridge_mounted": False}, "available_banks": []}
    else:
        resp = {"status": "prefilled", "token_ids": [1]}
    sys.stdout.write(json.dumps(resp) + "\n"); sys.stdout.flush()
"#,
    )
    .unwrap();
    let mismatch_err = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        model: "Qwen/Qwen3.5-0.8B-Base".to_string(),
        cartridge: CartridgeRequestSpec::AutoDefaultForModel,
        worker_cmd: Some(format!("python3 -u {:?}", bad_worker)),
        episodes: 1,
        only_episode: Some(0),
        only_node: Some(0),
        branch_factor: 1,
        max_depth: 1,
        jobs: 1,
        self_check: false,
        ..ProceduralTreeRunConfig::default()
    });
    assert!(
        mismatch_err.is_err(),
        "AutoDefaultForModel must reject CustomShellStdio worker with unmounted/mismatched cartridge"
    );

    let good_worker = tmp.path().join("good_mounted_worker.py");
    std::fs::write(
        &good_worker,
        format!(
            r#"import json, sys
closing_label = False
for line in sys.stdin:
    if not line.strip(): continue
    req = json.loads(line)
    op = req.get("op")
    if op == "runtime_metadata":
        resp = {{"status": "runtime_metadata", "provenance": {{"requested_model": "Qwen/Qwen3.5-0.8B-Base", "cartridge_mounted": True, "cartridge_sha256": {expected_sha:?}}}, "available_banks": ["OrientTrunk"]}}
    elif op in ("reset_session", "prefill", "prefill_untraced", "begin_task"):
        if op == "reset_session": closing_label = False
        resp = {{"status": "prefilled", "token_ids": [1, 2]}}
    elif op == "sample_token":
        phase = str(req.get("phase", "")).lower()
        if phase in ("modelabel", "mode_label"):
            token_id, piece = (60, "]") if closing_label else (22041, " Hold")
            closing_label = not closing_label
            resp = {{"status": "sampled_token", "token_id": token_id, "token_piece": piece, "token_ids": [token_id]}}
        elif phase in ("planbody", "plan_body"):
            resp = {{"status": "sampled_token", "token_id": 198, "token_piece": "Stop.\n", "token_ids": [1202, 198]}}
        else:
            resp = {{"status": "sampled_token", "token_id": 151668, "token_piece": "Done.\n</to_user>", "token_ids": [2203, 2204]}}
    elif op == "consume_token":
        resp = {{"status": "consumed_token", "token_ids": [int(req["token_id"])]}}
    else:
        resp = {{"status": "unknown_op", "op": str(op)}}
    sys.stdout.write(json.dumps(resp) + "\n"); sys.stdout.flush()
"#
        ),
    )
    .unwrap();
    let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        model: "Qwen/Qwen3.5-0.8B-Base".to_string(),
        cartridge: CartridgeRequestSpec::AutoDefaultForModel,
        worker_cmd: Some(format!("python3 -u {:?}", good_worker)),
        episodes: 1,
        only_episode: Some(0),
        only_node: Some(0),
        branch_factor: 1,
        max_depth: 1,
        jobs: 1,
        self_check: false,
        ..ProceduralTreeRunConfig::default()
    })
    .expect("matching CustomShellStdio digest must succeed");
    assert_eq!(report.cartridge_sha256.as_deref(), Some(expected_sha.as_str()));
    assert!(
        report
            .cartridge_path
            .as_deref()
            .is_some_and(|p| p.ends_with("portia_v3_unified_cartridge_08b_base.json")),
        "expected shipped cartridge path on report, got {:?}",
        report.cartridge_path
    );
}
