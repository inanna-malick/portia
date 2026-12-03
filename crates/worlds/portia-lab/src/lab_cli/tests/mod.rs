use crate::{parse_nursery_scale_band, LabCli, LabCommands, DEFAULT_NURSERY_NODE_MAX_TURNS};
use clap::Parser;
use portia_core::domain::BiasedScaleBand;
use portia_worlds_extra::rust_ast::rust_driver::{parse_domain_flexible, parse_scenario_language_flexible};
use std::path::Path;

#[test]
fn worker_sharing_controls_both_sql_evaluation_and_reference_capture() -> anyhow::Result<()> {
    use crate::{NurseryCommandMode, WorkerSharing};

    for args in [&[][..], &["--oracle-capture-out", "capture.json"][..]] {
        for (flags, expected, batch_size) in [
            (&[][..], WorkerSharing::Auto, None),
            (&["--worker-sharing", "shared-vram"][..], WorkerSharing::SharedVram, None),
            (&["--worker-sharing", "process-per-job"][..], WorkerSharing::ProcessPerJob, None),
            (&["--worker-sharing", "frontier-batch", "--max-batch-size", "8"][..], WorkerSharing::FrontierBatch, Some(8)),
        ] {
            let cli = LabCli::try_parse_from(["portia-lab", "nursery", "--jobs", "3"]
                .into_iter().chain(args.iter().chain(flags).copied()))?;
            match NurseryCommandMode::try_from_cli(cli.command)? {
                NurseryCommandMode::EvalSweep { jobs, worker_sharing, max_batch_size, .. }
                | NurseryCommandMode::HarvestOracleCapture { jobs, worker_sharing, max_batch_size, .. } => {
                    assert_eq!((jobs, worker_sharing, max_batch_size), (3, expected, batch_size));
                }
                mode => panic!("unexpected nursery mode {mode:?}"),
            }
        }
    }
    assert!(LabCli::try_parse_from(["portia-lab", "nursery", "--worker-sharing", "invalid"]).is_err());
    assert!(LabCli::try_parse_from(["portia-lab", "nursery", "--max-batch-size", "0"]).is_err());
    Ok(())
}

#[test]
fn sql_dialect_defaults_to_sqlite_and_regrade_uses_the_recorded_engine() {
    use crate::NurseryCommandMode;
    use portia_nursery::procedural_sql::NurseryDialect::{Postgres, Sqlite};
    let parse = |args: &[&str]| -> anyhow::Result<_> {
        let cli = LabCli::try_parse_from(["portia-lab", "nursery"].into_iter().chain(args.iter().copied()))?;
        NurseryCommandMode::try_from_cli(cli.command)
    };
    assert!(matches!(parse(&[]).unwrap(), NurseryCommandMode::EvalSweep { dialect: Sqlite, .. }));
    assert!(matches!(parse(&["--self-check", "--dialect", "postgres"]).unwrap(),
        NurseryCommandMode::EvalSweep { dialect: Postgres, effective_self_check: true, .. }));
    assert!(matches!(parse(&["--from-report-json", "run.json"]).unwrap(),
        NurseryCommandMode::RenderReport { dialect: None, .. }));
    assert!(matches!(parse(&["--from-report-json", "run.json", "--dialect", "sqlite"]).unwrap(),
        NurseryCommandMode::RenderReport { dialect: Some(Sqlite), .. }));
    assert!(parse(&["--dialect", "mysql"]).is_err());
    assert!(parse(&["--app", "rust-ast", "--dialect", "postgres"]).is_err());
}

#[test]
fn flight_and_gym_bind_the_same_wire_and_budget_settings() {
    use portia_core::exo::ExoWireProfile::{LegacyJson, NativeSympathetic};
    use portia_core::ThinkingBudgetPolicy::{AbortOnBudget, ForceCloseAtBudget};
    for (flags, wire, policy) in [
        (&[][..], LegacyJson, ForceCloseAtBudget),
        (&["--wire-profile", "native-sympathetic", "--thinking-budget-policy", "abort-on-budget"][..], NativeSympathetic, AbortOnBudget),
    ] {
        let gym = LabCli::try_parse_from(["portia-lab", "gym"].into_iter().chain(flags.iter().copied())).unwrap();
        let cfg = super::build_gym_run_config_from_cli(gym.command).unwrap();
        assert_eq!((cfg.wire_profile, cfg.thinking_budget_policy), (wire, policy));
        assert_eq!(cfg.sampling.temperature, 1.0);
        let flight = LabCli::try_parse_from(["portia-lab", "flight", "start", "--run-dir", "."].into_iter().chain(flags.iter().copied())).unwrap();
        let LabCommands::Flight { action: super::FlightSubcommand::Start { wire_profile, thinking_budget_policy, .. } } = flight.command else { panic!("expected flight start") };
        assert_eq!((wire_profile, thinking_budget_policy), (wire, policy));
    }
}

#[test]
fn rapid_decode_is_opt_in_and_selects_distinct_sql_phase_budgets() {
    use crate::NurseryCommandMode;
    let parse = |args: &[&str]| {
        let cli = LabCli::try_parse_from(["portia-lab", "nursery"].into_iter().chain(args.iter().copied())).unwrap();
        NurseryCommandMode::try_from_cli(cli.command)
    };
    for (args, limits) in [
        (&[][..], (8192, 2048)),
        (&["--decode-preset", "wind-tunnel-rapid"][..], (1024, 512)),
    ] {
        let NurseryCommandMode::EvalSweep { decode_preset, .. } = parse(args).unwrap() else {
            panic!("expected a live SQL sweep");
        };
        let policy = decode_preset.policy();
        assert_eq!((policy.max_thinking_tokens, policy.max_payload_tokens), limits);
    }
    use portia_runtime::ThinkingBudgetPolicy::{AbortOnBudget, ForceCloseAtBudget};
    for (args, expected) in [
        (&[][..], ForceCloseAtBudget),
        (&["--thinking-budget-policy", "abort-on-budget", "--decode-preset", "wind-tunnel-rapid"], AbortOnBudget),
        (&["--thinking-budget-policy", "force-close-at-budget"], ForceCloseAtBudget),
    ] {
        let NurseryCommandMode::EvalSweep { decode_preset, thinking_budget_policy, .. } = parse(args).unwrap() else {
            panic!("expected live SQL sweep");
        };
        let cfg = crate::nursery_cmd::ProceduralTreeRunConfig { decode_preset, thinking_budget_policy, ..Default::default() };
        assert_eq!(cfg.decode_policy().thinking_budget_policy, expected);
    }
    assert!(parse(&["--self-check", "--thinking-budget-policy", "abort-on-budget"]).is_err());
    for disabled in [&["--self-check"][..], &["--synth-user", "oracle"]] {
        let mut args = vec!["--decode-preset", "wind-tunnel-rapid"];
        args.extend_from_slice(disabled);
        assert!(parse(&args).is_err());
    }
}

#[test]
fn sql_default_and_self_check_select_standard_and_loaded_banks_select_their_stored_role() {
    use crate::{NurseryActFilter, NurseryCommandMode};
    let lower = |extra: &[&str]| {
        let cli = LabCli::try_parse_from(["portia-lab", "nursery"].into_iter().chain(extra.iter().copied())).unwrap();
        NurseryCommandMode::try_from_cli(cli.command).unwrap()
    };
    for (args, expect) in [
        (vec![], Some(NurseryActFilter::ThreeAct)),
        (vec!["--self-check"], Some(NurseryActFilter::ThreeAct)),
        (vec!["--self-check", "--act", "development"], Some(NurseryActFilter::Development)),
        (vec!["--self-check", "--act", "controls"], Some(NurseryActFilter::Controls)),
        (vec!["--load-bank-json", "dev.json", "--self-check"], None),
        (vec!["--episodes", "1", "--self-check"], None),
    ] {
        let NurseryCommandMode::EvalSweep { act_filter, .. } = lower(&args) else { panic!("expected SQL sweep") };
        assert_eq!(act_filter, expect, "{args:?}");
    }
    let capture = LabCli::try_parse_from(["portia-lab", "nursery", "--act", "development",
        "--oracle-capture-out", "unwritten.json"]).unwrap();
    assert!(NurseryCommandMode::try_from_cli(capture.command).unwrap_err().to_string().contains("CalibrationTrain"));
}

#[test]
fn flexible_skin_lang_and_scale_band_parsers_resolve_canonical_coordinates() {
    assert_eq!(
        parse_domain_flexible("orbital").unwrap(),
        portia_worlds_extra::rust_ast::spec::RustDomain::OrbitalConstellation
    );
    assert_eq!(
        parse_scenario_language_flexible("ja").unwrap(),
        portia_worlds_extra::rust_ast::spec::ScenarioLanguage::Japanese
    );
    assert_eq!(
        parse_scenario_language_flexible("zh").unwrap(),
        portia_worlds_extra::rust_ast::spec::ScenarioLanguage::Chinese
    );
    assert_eq!(
        parse_scenario_language_flexible("fr").unwrap(),
        portia_worlds_extra::rust_ast::spec::ScenarioLanguage::French
    );

    assert_eq!(parse_nursery_scale_band("stratified").unwrap(), None);
    assert_eq!(
        parse_nursery_scale_band("sweet-spot").unwrap(),
        Some(BiasedScaleBand::TacticalSweetSpot)
    );
    assert_eq!(
        parse_nursery_scale_band("deep-dungeon").unwrap(),
        Some(BiasedScaleBand::DeepDungeon)
    );
    assert_eq!(
        parse_nursery_scale_band("boss-floor").unwrap(),
        Some(BiasedScaleBand::ExtremeBossFloor)
    );
    assert!(parse_nursery_scale_band("nonexistent-band").is_err());
}

#[test]
fn cli_nursery_is_the_single_unified_subcommand_and_parses_branching_scale_band_and_replay_flags() {
    use crate::nursery_cmd::{NurseryAppFilter, NurserySynthMode};

    // Legacy `sql-matrix` and `wild-sql` subcommands are strictly removed:
    assert!(LabCli::try_parse_from(["portia-lab", "sql-matrix", "--self-check"]).is_err());
    assert!(LabCli::try_parse_from(["portia-lab", "wild-sql", "--self-check"]).is_err());

    // 1. Default invocation (`portia-lab nursery --episodes 8` -> SQL deterministic stratified branching):
    let default_cli = LabCli::try_parse_from(["portia-lab", "nursery", "--episodes", "8"])
        .expect("parse default nursery");
    let LabCommands::Nursery {
        episodes,
        app,
        synth_user,
        scale_band,
        self_check,
        seed,
        only_episode,
        only_node,
        blind_schema,
        failures_jsonl,
        model,
        cartridge,
        worker_cmd,
        openai_model,
        max_turns,
        followup_waves,
        branch_factor,
        beam_width,
        user_turns,
        max_nodes,
        luna_concurrency,
        coroner,
        out_json,
        oracle_capture_out,
        target_layer,
        jobs,
        ..
    } = default_cli.command
    else {
        panic!("expected Nursery command");
    };
    assert_eq!(episodes, Some(8));
    assert_eq!(
        app.parse::<NurseryAppFilter>().unwrap(),
        NurseryAppFilter::Sql
    );
    assert_eq!(
        synth_user.parse::<NurserySynthMode>().unwrap(),
        NurserySynthMode::Deterministic
    );
    assert_eq!(scale_band, "stratified");
    assert_eq!(parse_nursery_scale_band(&scale_band).unwrap(), None);
    assert!(!self_check);
    assert!(seed.is_none());
    assert!(only_episode.is_none());
    assert!(only_node.is_none());
    assert!(!blind_schema);
    assert!(failures_jsonl.is_none());
    assert_eq!(model, "Qwen/Qwen3.5-0.8B-Base");
    assert!(cartridge.is_none());
    assert!(worker_cmd.is_none());
    assert!(openai_model.is_none());
    assert_eq!(max_turns, DEFAULT_NURSERY_NODE_MAX_TURNS);
    assert_eq!(followup_waves, 0);
    assert!(branch_factor.is_none());
    assert!(beam_width.is_none());
    assert!(user_turns.is_none());
    assert_eq!(max_nodes, 750);
    assert_eq!(luna_concurrency, 8);
    assert!(!coroner);
    assert!(out_json.is_none());
    assert!(oracle_capture_out.is_none());
    assert!(target_layer.is_none());
    assert_eq!(jobs, 1);

    // 2. `--self-check`, `--scale-band sweet-spot`, `--seed`, `--only-episode`, `--only-node`:
    let replay_cli = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--self-check",
        "--scale-band",
        "sweet-spot",
        "--seed",
        "424242",
        "--only-episode",
        "3",
        "--only-node",
        "14",
        "--branch-factor",
        "3",
        "--user-turns",
        "4",
        "--blind-schema",
        "--jobs",
        "4",
        "--failures-jsonl",
        "/tmp/nursery_failures.jsonl",
        "--out-json",
        "/tmp/nursery_replay.json",
    ])
    .expect("parse single-case replay, scale-band, and forensic flags");
    let LabCommands::Nursery {
        scale_band,
        self_check,
        seed,
        only_episode,
        only_node,
        branch_factor,
        user_turns,
        blind_schema,
        jobs,
        failures_jsonl,
        out_json,
        ..
    } = replay_cli.command
    else {
        panic!("expected Nursery command");
    };
    assert_eq!(
        parse_nursery_scale_band(&scale_band).unwrap(),
        Some(BiasedScaleBand::TacticalSweetSpot)
    );
    assert!(self_check);
    assert_eq!(seed, Some(424242));
    assert_eq!(only_episode, Some(3));
    assert_eq!(only_node, Some(14));
    assert_eq!(branch_factor, Some(3));
    assert_eq!(user_turns, Some(4));
    assert!(blind_schema);
    assert_eq!(jobs, 4);
    assert_eq!(
        failures_jsonl.as_deref(),
        Some(Path::new("/tmp/nursery_failures.jsonl"))
    );
    assert_eq!(
        out_json.as_deref(),
        Some(Path::new("/tmp/nursery_replay.json"))
    );

    // 3. First-class `--synth-user luna` + `--coroner` + `--jobs`:
    let luna_cli = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--episodes",
        "2",
        "--synth-user",
        "luna",
        "--scale-band",
        "deep-dungeon",
        "--branch-factor",
        "3",
        "--beam-width",
        "2",
        "--user-turns",
        "6",
        "--max-nodes",
        "600",
        "--luna-concurrency",
        "12",
        "--jobs",
        "3",
        "--coroner",
    ])
    .expect("parse luna scenario-tree flags");
    let LabCommands::Nursery {
        synth_user,
        scale_band,
        branch_factor,
        beam_width,
        user_turns,
        max_nodes,
        luna_concurrency,
        jobs,
        coroner,
        ..
    } = luna_cli.command
    else {
        panic!("expected Nursery command");
    };
    assert_eq!(
        synth_user.parse::<NurserySynthMode>().unwrap(),
        NurserySynthMode::Luna
    );
    assert_eq!(
        parse_nursery_scale_band(&scale_band).unwrap(),
        Some(BiasedScaleBand::DeepDungeon)
    );
    assert_eq!(branch_factor, Some(3));
    assert_eq!(beam_width, Some(2));
    assert_eq!(user_turns, Some(6));
    assert_eq!(max_nodes, 600);
    assert_eq!(luna_concurrency, 12);
    assert_eq!(jobs, 3);
    assert!(coroner);
}

#[test]
fn nursery_rejects_explicit_progress_path_collisions_before_any_io() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("missing/shared");
    for flag in [
        "--out-json",
        "--out-md",
        "--failures-jsonl",
        "--load-bank-json",
        "--save-bank-json",
        "--oracle-capture-out",
    ] {
        let cli = LabCli::try_parse_from([
            "portia-lab",
            "nursery",
            "--self-check",
            "--progress-file",
            path.to_str().unwrap(),
            flag,
            path.to_str().unwrap(),
        ])
        .unwrap();
        let err = crate::execute_lab_command(cli.command)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("--progress-file") && err.contains(flag),
            "{err}"
        );
        assert!(!path.parent().unwrap().exists());
    }
}

#[cfg(unix)]
#[test]
fn progress_destination_resolves_symlinked_parent_before_creating_output() {
    let dir = tempfile::tempdir().unwrap();
    let alias = dir.path().join("alias");
    std::os::unix::fs::symlink(dir.path(), &alias).unwrap();
    for (progress, flag, output) in [
        ("missing/shared", "--out-json", "missing/shared"),
        ("missing", "--out-json", "missing/report.json"),
        ("missing/progress.json", "--out-json", "missing"),
        ("missing/run.json.activations.safetensors", "--oracle-capture-out", "missing/run.json"),
    ] {
        let cli = LabCli::try_parse_from([
            "portia-lab", "nursery", "--progress-file", alias.join(progress).to_str().unwrap(),
            flag, dir.path().join(output).to_str().unwrap(),
        ]).unwrap();
        let err = crate::execute_lab_command(cli.command).unwrap_err().to_string();
        assert!(err.contains("--progress-file") && err.contains(flag), "{err}");
        assert!(!dir.path().join("missing").exists());
    }
}

#[test]
fn progress_cannot_replace_playtest_state_or_databases() {
    let dir = tempfile::tempdir().unwrap();
    let session = dir.path().join("session");
    for file in ["playtest_state.json", "active_room.sqlite", "active_room_pre.sqlite"] {
        let progress = session.join(file);
        let cli = LabCli::try_parse_from(["portia-lab", "nursery", "--playtest-dir", session.to_str().unwrap(),
            "--progress-file", progress.to_str().unwrap()]).unwrap();
        let err = crate::execute_lab_command(cli.command).unwrap_err().to_string();
        assert!(err.contains("--progress-file") && err.contains(file), "{err}");
        assert!(!session.exists());
    }
}

#[cfg(unix)]
#[test]
fn progress_rejects_dangling_output_alias_before_writing() {
    let dir = tempfile::tempdir().unwrap();
    let alias = dir.path().join("report.json");
    let target = dir.path().join("progress.json");
    std::os::unix::fs::symlink("progress.json", &alias).unwrap();
    let cli = LabCli::try_parse_from(["portia-lab", "nursery", "--progress-file", target.to_str().unwrap(),
        "--out-json", alias.to_str().unwrap()]).unwrap();
    let err = crate::execute_lab_command(cli.command).unwrap_err().to_string();
    assert!(err.contains("dangling destination symlink"), "{err}");
    assert!(alias.is_symlink() && !target.exists());
}

#[test]
fn nursery_progress_file_completes_without_out_json_or_a_tick() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nested/watch");
    let cli = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--self-check",
        "--episodes",
        "1",
        "--max-nodes",
        "1",
        "--progress-file",
        path.to_str().unwrap(),
    ])
    .unwrap();
    crate::execute_lab_command(cli.command).unwrap();
    let snapshot: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(snapshot["status"], "completed");
}

#[test]
fn default_progress_does_not_probe_derived_or_unused_paths() {
    let dir = tempfile::tempdir().unwrap();
    let report = dir.path().join("r".repeat(255));
    let trace = dir.path().join("unused-trace");
    std::os::unix::fs::symlink(&trace, &trace).unwrap();
    let cli = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--self-check",
        "--episodes",
        "1",
        "--max-nodes",
        "1",
        "--out-json",
        report.to_str().unwrap(),
        "--trace-jsonl",
        trace.to_str().unwrap(),
    ])
    .unwrap();
    crate::execute_lab_command(cli.command).unwrap();
    assert!(report.is_file());
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
}

#[test]
fn nursery_self_check_emits_markdown_data_appendix_and_roundtrips_from_report_json() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let json_path = tmp.path().join("report.json");
    let md_live_path = tmp.path().join("report.json.progress");
    let md_reemit_path = tmp.path().join("reemit_data.md");

    let run_cli = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--self-check",
        "--episodes",
        "1",
        "--branch-factor",
        "2",
        "--followup-waves",
        "1",
        "--out-json",
        json_path.to_str().unwrap(),
        "--out-md",
        md_live_path.to_str().unwrap(),
    ])
    .expect("parse --out-md");
    crate::execute_lab_command(run_cli.command).expect("execute self-check with --out-md");
    assert!(json_path.is_file());

    let reemit_cli = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--from-report-json",
        json_path.to_str().unwrap(),
        "--out-md",
        md_reemit_path.to_str().unwrap(),
    ])
    .expect("parse --from-report-json");
    crate::execute_lab_command(reemit_cli.command).expect("execute --from-report-json");

    let md_a = std::fs::read_to_string(&md_live_path).unwrap();
    let md_b = std::fs::read_to_string(&md_reemit_path).unwrap();
    assert_eq!(md_a, md_b);
    assert!(md_a.contains("## 1. Run Provenance & Configuration"));
    assert!(md_a.contains("## 2. Overall & By-Depth Pass Rate"));
    assert!(md_a.contains("## 3. Breakdown by Task Kind"));
    assert!(md_a.contains("By Roguelite Act (`Early Game | Main Game | X-Hard`)"));
    assert!(md_a.contains("| Standard | dispatch_watermark |"));
    assert!(!md_a.contains("By Schema Archetype"));

    let json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(json_path).unwrap()).unwrap();
    assert_eq!(json["schema_version"], "portia-nursery-report-v3");
    assert!(json.get("by_archetype").is_none());
    let mut historical = json;
    historical["by_archetype"] = serde_json::json!({"canonical_app": historical["overall"]});
    for episode in historical["episodes"].as_array_mut().unwrap() {
        for room in episode["nodes"].as_array_mut().unwrap() {
            assert!(room.get("schema_archetype").is_none());
            room["schema_archetype"] = "canonical_app".into();
        }
    }
    let historical: crate::ProceduralTreeSweepReport = serde_json::from_value(historical).unwrap();
    assert_eq!(historical.render_markdown_appendix(), md_a);
}

#[test]
fn archived_v2_report_renders_and_roundtrips_without_regrading() {
    // Captured by the original two-room museum conservation Luna self-check.
    let raw = include_str!("../../../tests/fixtures/archived_luna_report_v2.json");
    let dir = tempfile::tempdir().unwrap();
    let archive = dir.path().join("v2.json");
    let json = dir.path().join("out.json");
    let md = dir.path().join("out.md");
    std::fs::write(&archive, raw).unwrap();
    let command = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--from-report-json",
        archive.to_str().unwrap(),
        "--out-json",
        json.to_str().unwrap(),
        "--out-md",
        md.to_str().unwrap(),
    ])
    .unwrap();
    crate::execute_lab_command(command.command).unwrap();
    assert_eq!(raw, std::fs::read_to_string(json).unwrap());
    let markdown = std::fs::read_to_string(md).unwrap();
    assert!(markdown.contains("museum_conservation"));
    assert!(markdown.contains("unrecorded"));
    assert!(markdown.contains("`2 / 2`"));
    let command = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--from-report-json",
        archive.to_str().unwrap(),
        "--load-bank-json",
        "unopened-bank.json",
    ])
    .unwrap();
    let err = crate::execute_lab_command(command.command).unwrap_err();
    assert!(err
        .to_string()
        .contains("archived v2 reports are read-only"));
}

#[test]
fn three_act_cli_representative_sql_portfolio() {
    use crate::{
        NURSERY_SCENARIO_BANK_SCHEMA_V4, NurseryActTier, ProceduralTreeSweepReport,
        load_scenario_bank_json,
    };
    use portia_nursery::procedural_sql::{
        ArcTemplate, BranchTaskKind, WorldPartition, XHardFlavor,
    };
    use std::collections::BTreeSet;

    assert_three_act_cli_aliases();
    let tmp = tempfile::tempdir().unwrap();
    let bank_path = tmp.path().join("representative_bank.json");
    let report_path = tmp.path().join("representative_report.json");
    let markdown_path = tmp.path().join("representative_report.md");
    let cal_path = tmp.path().join("representative_calibration.json");
    let run = |args: &[&str]| {
        let cli = LabCli::try_parse_from(
            ["portia-lab", "nursery"]
                .into_iter()
                .chain(args.iter().copied()),
        )
        .unwrap();
        crate::execute_lab_command(cli.command).unwrap();
    };

    // Each save verifies one three-room world. The spaced episode indices
    // cover four genuine families, both XHard flavors and all three acts.
    let [mut bank, main, enterprise, dungeon] = ["0", "7", "14", "21"].map(|episode| {
        run(&[
            "--app",
            "sql",
            "--episodes",
            "1",
            "--only-episode",
            episode,
            "--save-bank-json",
            bank_path.to_str().unwrap(),
            "--bank-only",
        ]);
        let verified = load_scenario_bank_json(&bank_path).unwrap();
        assert_eq!(verified.schema_version, NURSERY_SCENARIO_BANK_SCHEMA_V4);
        assert_eq!(verified.partition, WorldPartition::HeldOutEval);
        assert_eq!(verified.trees.len(), 1);
        assert_eq!(verified.trees[0].nodes.len(), 3);
        verified
    });
    bank.trees.extend(
        [main, enterprise, dungeon]
            .into_iter()
            .flat_map(|bank| bank.trees),
    );
    // Compose those already-verified world documents without re-verifying them.
    std::fs::write(&bank_path, serde_json::to_vec(&bank).unwrap()).unwrap();
    let report = |filter: &[&str]| -> ProceduralTreeSweepReport {
        let mut args = vec![
            "--load-bank-json",
            bank_path.to_str().unwrap(),
            "--self-check",
            "--jobs",
            "2",
            "--out-json",
            report_path.to_str().unwrap(),
            "--out-md",
            markdown_path.to_str().unwrap(),
        ];
        args.extend_from_slice(filter);
        run(&args);
        serde_json::from_slice(&std::fs::read(&report_path).unwrap()).unwrap()
    };
    let all = report(&[]);
    assert_eq!(all.total_episodes, 4);
    assert_eq!((all.overall.nodes, all.overall.passed), (12, 12));
    assert_eq!(all.by_act[&NurseryActTier::EarlyGame].nodes, 3);
    assert_eq!(all.by_act[&NurseryActTier::MainGame].nodes, 3);
    assert_eq!(all.by_act[&NurseryActTier::XHard].nodes, 6);
    for flavor in [
        XHardFlavor::CursedEnterprise,
        XHardFlavor::MechanicalDungeon,
    ] {
        assert_eq!(all.by_act_flavor[&flavor].nodes, 3);
    }
    assert!(all.by_archetype.is_empty());
    let families = [
        ArcTemplate::DispatchWatermark,
        ArcTemplate::PalletReconciliation,
        ArcTemplate::BitemporalBilling,
        ArcTemplate::CensoredCohort,
    ];
    let standard = all
        .structural_scores
        .as_ref()
        .unwrap()
        .operational
        .as_ref()
        .unwrap()
        .standard
        .as_ref()
        .unwrap();
    assert_eq!(standard.by_family.len(), families.len());
    let markdown = std::fs::read_to_string(&markdown_path).unwrap();
    for label in [
        "Early Game (`early_game`)",
        "Main Game (`main_game`)",
        "X-Hard (`xhard`)",
    ] {
        assert!(markdown.contains(label));
    }
    assert!(!markdown.contains("By Schema Archetype"));
    for family in families {
        let counts = &standard.by_family[&family];
        for (population, expected) in [(&counts.rooms, 3), (&counts.unbroken_worlds, 1)] {
            assert_eq!(
                (
                    population.passed,
                    population.fully_observed,
                    population.available
                ),
                (expected, expected, expected)
            );
        }
        let row = format!(
            "| Standard | {} | 3 / 3 (100.0%) | 3 / 3 | 1 / 1 (100.0%) | 1 / 1 | 0 |",
            family.slug()
        );
        assert!(markdown.contains(&row), "missing family row {row}");
    }
    let inventory = &all.bank_identity.as_ref().unwrap().bank_inventory;
    for episode in &all.episodes {
        let family = inventory[&episode.tree_id].family.unwrap();
        for node in &episode.nodes {
            assert_eq!(node.schema_archetype, None);
            assert!(
                matches!(node.task_kind, BranchTaskKind::Operational { arc, .. } if arc == family)
            );
            assert!(!node.act.slug().is_empty() && !node.persona.slug().is_empty());
        }
    }

    let xhard = report(&["--act", "xhard"]);
    assert_eq!(xhard.total_episodes, 2);
    assert_eq!((xhard.overall.nodes, xhard.overall.passed), (6, 6));
    assert_eq!(
        xhard.by_act.keys().copied().collect::<Vec<_>>(),
        [NurseryActTier::XHard]
    );

    // The legacy count entry point reaches the same verified save path. At
    // two independent seeds the corpus includes both physical evidence folds.
    run(&[
        "--build-calibration-bank",
        "--episodes",
        "2",
        "--save-bank-json",
        cal_path.to_str().unwrap(),
        "--bank-only",
    ]);
    let cal = load_scenario_bank_json(&cal_path).unwrap();
    assert_eq!(cal.partition, WorldPartition::CalibrationTrain);
    let seeds: BTreeSet<_> = cal.trees.iter().map(|tree| tree.world.seed()).collect();
    assert_eq!(seeds.len(), 2);
    assert_eq!(
        seeds
            .iter()
            .map(|&s| cal.partition.operational_world_fold(s) % 2)
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([0, 1])
    );
}

#[test]
#[ignore = "full 216-room evaluation, 108-room XHard slice, and 24-world calibration soak"]
fn three_act_portfolio_and_24_world_calibration_bank_save_verify_and_load_end_to_end() {
    use crate::{
        load_scenario_bank_json, NurseryActTier,
        ProceduralTreeSweepReport, NURSERY_SCENARIO_BANK_SCHEMA_V4,
    };
    use portia_nursery::procedural_sql::{ArcTemplate, BranchTaskKind, WorldPartition, XHardFlavor};

    assert_three_act_cli_aliases();

    let tmp = tempfile::tempdir().expect("tempdir for bank roundtrip");
    let eval_report_path = tmp.path().join("eval_three_act_report.json");
    let eval_bank_path = eval_report_path.with_added_extension("progress");
    let eval_md_path = tmp.path().join("eval_three_act_report.md");
    let xhard_report_path = tmp.path().join("eval_xhard_slice_report.json");

    // 1. `--act three-act --save-bank-json ... --bank-only` verifies all 216 nodes across 72 unseen
    //    HeldOutEval worlds on live SQLite (`H = 0`) and exits immediately without workers!
    let save_eval_cli = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--act",
        "three-act",
        "--save-bank-json",
        eval_bank_path.to_str().unwrap(),
        "--bank-only",
    ])
    .expect("parse save eval bank");
    crate::execute_lab_command(save_eval_cli.command).expect("save verified 216-node eval bank");

    let eval_bank = load_scenario_bank_json(&eval_bank_path).expect("load eval bank");
    assert_eq!(eval_bank.schema_version, NURSERY_SCENARIO_BANK_SCHEMA_V4);
    assert_eq!(eval_bank.partition, WorldPartition::HeldOutEval);
    assert_eq!(eval_bank.trees.len(), 72);
    let total_eval_nodes: usize = eval_bank.trees.iter().map(|t| t.nodes.len()).sum();
    assert_eq!(total_eval_nodes, 216);

    // 2. `--load-bank-json ... --self-check` runs the full 216-node portfolio and populates
    //    the observed act, flavor and operational-family score tables.
    let load_eval_cli = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--load-bank-json",
        eval_bank_path.to_str().unwrap(),
        "--self-check",
        "--jobs",
        "4",
        "--out-json",
        eval_report_path.to_str().unwrap(),
        "--out-md",
        eval_md_path.to_str().unwrap(),
    ])
    .expect("parse load eval bank");
    crate::execute_lab_command(load_eval_cli.command)
        .expect("run self-check on loaded 216-node bank");

    let eval_rep: ProceduralTreeSweepReport =
        serde_json::from_str(&std::fs::read_to_string(&eval_report_path).unwrap()).unwrap();
    assert_eq!(eval_rep.total_episodes, 72);
    assert_eq!(eval_rep.overall.nodes, 216);
    assert_eq!(eval_rep.overall.passed, 216);
    assert_eq!(eval_rep.by_act[&NurseryActTier::EarlyGame].nodes, 54);
    assert_eq!(eval_rep.by_act[&NurseryActTier::MainGame].nodes, 54);
    assert_eq!(eval_rep.by_act[&NurseryActTier::XHard].nodes, 108);
    assert_eq!(eval_rep.by_act_flavor[&XHardFlavor::CursedEnterprise].nodes, 54);
    assert_eq!(eval_rep.by_act_flavor[&XHardFlavor::MechanicalDungeon].nodes, 54);
    let standard = eval_rep
        .structural_scores.as_ref().unwrap()
        .operational.as_ref().unwrap()
        .standard.as_ref().unwrap();
    assert_eq!(standard.by_family.len(), ArcTemplate::REPORTED.len());
    assert!(eval_rep.by_archetype.is_empty());
    let inventory = &eval_rep.bank_identity.as_ref().unwrap().bank_inventory;
    for episode in &eval_rep.episodes {
        let family = inventory[&episode.tree_id].family.unwrap();
        for node in &episode.nodes {
            assert_eq!(node.schema_archetype, None);
            assert!(
                matches!(node.task_kind, BranchTaskKind::Operational { arc, .. } if arc == family)
            );
            assert!(!node.act.slug().is_empty() && !node.persona.slug().is_empty());
        }
    }

    let md = std::fs::read_to_string(&eval_md_path).unwrap();
    assert!(md.contains("Early Game (`early_game`)"));
    assert!(md.contains("Main Game (`main_game`)"));
    assert!(md.contains("X-Hard (`xhard`)"));
    assert!(!md.contains("By Schema Archetype"));
    for family in ArcTemplate::REPORTED {
        let counts = &standard.by_family[&family];
        for (population, expected) in [(&counts.rooms, 36), (&counts.unbroken_worlds, 12)] {
            assert_eq!(population.passed, expected);
            assert_eq!(population.fully_observed, expected);
            assert_eq!(population.available, expected);
        }
        let row = format!(
            "| Standard | {} | 36 / 36 (100.0%) | 36 / 36 | 12 / 12 (100.0%) | 12 / 12 | 0 |",
            family.slug()
        );
        assert!(md.contains(&row), "missing family row {row}");
    }

    // 3. Filtering `--load-bank-json` with `--act xhard` selects strictly the 108 XHard nodes:
    let xhard_slice_cli = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--load-bank-json",
        eval_bank_path.to_str().unwrap(),
        "--act",
        "xhard",
        "--self-check",
        "--jobs",
        "2",
        "--out-json",
        xhard_report_path.to_str().unwrap(),
    ])
    .expect("parse load eval bank + --act xhard");
    crate::execute_lab_command(xhard_slice_cli.command).expect("run xhard slice");
    let xhard_rep: ProceduralTreeSweepReport =
        serde_json::from_str(&std::fs::read_to_string(&xhard_report_path).unwrap()).unwrap();
    assert_eq!(xhard_rep.total_episodes, 36);
    assert_eq!(xhard_rep.overall.nodes, 108);
    assert_eq!(xhard_rep.overall.passed, 108);

    // 4. `--build-calibration-bank --calibration-worlds 24 --save-bank-json ... --bank-only` builds and
    //    H=0-verifies the full 24-world v2 calibration corpus on live SQLite!
    let cal_bank_path = tmp.path().join("cal_v2_24_bank.json");
    let save_cal_cli = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--build-calibration-bank",
        "--calibration-worlds",
        "24",
        "--save-bank-json",
        cal_bank_path.to_str().unwrap(),
        "--bank-only",
    ])
    .expect("parse --build-calibration-bank --calibration-worlds 24");
    crate::execute_lab_command(save_cal_cli.command)
        .expect("build and verify 24-world calibration bank");

    let cal_bank = load_scenario_bank_json(&cal_bank_path).expect("load 24-world calibration bank");
    assert_eq!(cal_bank.partition, WorldPartition::CalibrationTrain);
    assert_eq!(cal_bank.trees.iter().map(|t| t.world.seed()).collect::<std::collections::BTreeSet<_>>().len(), 24);
    crate::nursery_cmd::assert_bank_distribution(&eval_bank, &cal_bank);
}

fn assert_three_act_cli_aliases() {
    use crate::{parse_nursery_act_filter, NurseryActFilter};
    for (raw, expected) in [
        ("early", NurseryActFilter::Early),
        ("main", NurseryActFilter::Main),
        ("xhard", NurseryActFilter::XHard),
        ("xhard-enterprise", NurseryActFilter::XHardEnterprise),
        ("xhard-dungeon", NurseryActFilter::XHardDungeon),
        ("three-act", NurseryActFilter::ThreeAct),
        ("all-acts", NurseryActFilter::ThreeAct),
    ] {
        assert_eq!(parse_nursery_act_filter(Some(raw)).unwrap(), Some(expected));
    }
    assert!(parse_nursery_act_filter(Some("nonexistent-act")).is_err());
}

#[test]
fn trace_cli_queries_parquet_sqlite_and_jsonl_under_200_tokens() {
    use crate::{render_trace_subcommand, MAX_TRACE_CLI_TOKENS};
    use portia_compiler::model_identity::resolve_default_worker_python;
    use portia_exo::scheduler::{estimate_charter_tokens, ActorTurnStreamRecord};
    use portia_exo::{ActorId, ExoChannel, ExoRoleStance, TurnId, WorktreePosture};
    use std::process::Command;

    let tmp = tempfile::tempdir().expect("tempdir");
    let parquet_dir = tmp.path().join("parquet_bundle");
    std::fs::create_dir_all(&parquet_dir).expect("mkdir parquet_bundle");

    let ws_script = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../scripts/portia_inkling_stdio_worker.py");
    let python_bin = resolve_default_worker_python(Some(&ws_script));

    // 1. Materialize real `{anchors.parquet, expert_fires.parquet, attn_spans.parquet}` via pyarrow!
    let make_pq_py = r#"
import os, sys
import pyarrow as pa
import pyarrow.parquet as pq

d = sys.argv[1]
anchors = pa.Table.from_pylist([
    {
        "anchor_id": 1, "arm": "base", "task_id": "task-alpha", "actor_id": "root",
        "actor_path": "/root", "role_stance": "coordinator", "turn_seq": 0, "tok_idx": 10,
        "channel": "fork", "mutated": False, "bounced": False, "h0_pass": False,
        "v41_whitened_max_lag4_cos": 0.42, "obs_preview": "spawned children", "payload_preview": ""
    },
    {
        "anchor_id": 2, "arm": "base", "task_id": "task-alpha", "actor_id": "tests/spec",
        "actor_path": "/root/tests/spec", "role_stance": "spec_tester", "turn_seq": 1, "tok_idx": 20,
        "channel": "edit", "mutated": True, "bounced": False, "h0_pass": True,
        "v41_whitened_max_lag4_cos": 0.55, "obs_preview": "wrote tests", "payload_preview": ""
    },
    {
        "anchor_id": 3, "arm": "base", "task_id": "task-alpha", "actor_id": "impl/api",
        "actor_path": "/root/impl/api", "role_stance": "implementer", "turn_seq": 1, "tok_idx": 24,
        "channel": "bash", "mutated": True, "bounced": False, "h0_pass": False,
        "v41_whitened_max_lag4_cos": 0.992, "obs_preview": "exit 1", "payload_preview": ""
    },
    {
        "anchor_id": 4, "arm": "base", "task_id": "task-alpha", "actor_id": "impl/api/helper",
        "actor_path": "/root/impl/api/helper", "role_stance": "reviewer", "turn_seq": 2, "tok_idx": 30,
        "channel": "respond", "mutated": False, "bounced": True, "h0_pass": False,
        "v41_whitened_max_lag4_cos": 0.31, "obs_preview": "integration_unverified", "payload_preview": ""
    },
    {
        "anchor_id": 5, "arm": "patched", "task_id": "task-beta", "actor_id": "root",
        "actor_path": "/root", "role_stance": "coordinator", "turn_seq": 0, "tok_idx": 12,
        "channel": "respond", "mutated": True, "bounced": False, "h0_pass": True,
        "v41_whitened_max_lag4_cos": 0.25, "obs_preview": "all green", "payload_preview": ""
    },
])
pq.write_table(anchors, os.path.join(d, "anchors.parquet"))

experts = pa.Table.from_pylist([
    {"anchor_id": 3, "visit_idx": 41, "expert_id": 17, "gate_weight": 0.72},
    {"anchor_id": 5, "visit_idx": 41, "expert_id": 4, "gate_weight": 0.81},
])
pq.write_table(experts, os.path.join(d, "expert_fires.parquet"))

attn = pa.Table.from_pylist([
    {"anchor_id": 3, "visit_idx": 23, "span_kind": "goal_clause_0", "attn_mass": 0.012},
    {"anchor_id": 5, "visit_idx": 23, "span_kind": "goal_clause_0", "attn_mass": 0.340},
])
pq.write_table(attn, os.path.join(d, "attn_spans.parquet"))
"#;
    let pq_out = Command::new(&python_bin)
        .args(["-c", make_pq_py, parquet_dir.to_str().expect("utf8")])
        .output()
        .expect("spawn python pyarrow writer");
    assert!(
        pq_out.status.success(),
        "pyarrow writer failed: {}",
        String::from_utf8_lossy(&pq_out.stderr)
    );

    // 2. Verify `portia-lab trace status --dir <parquet_dir>`:
    let LabCommands::Trace { action: status_act } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "status",
        "--dir",
        parquet_dir.to_str().unwrap(),
    ])
    .expect("parse trace status")
    .command
    else {
        panic!("expected Trace command");
    };
    let status_md = render_trace_subcommand(&status_act).expect("render status");
    assert!(status_md.contains("base") && status_md.contains("patched"));
    assert!(status_md.contains("ungraded") && status_md.contains("bounced"));
    assert!(
        estimate_charter_tokens(&status_md) <= MAX_TRACE_CLI_TOKENS,
        "trace status exceeded 200 tokens ({}):\n{status_md}",
        estimate_charter_tokens(&status_md)
    );

    // 3. Verify `portia-lab trace tree --task task-alpha --dir <parquet_dir>` recursive CTE:
    let LabCommands::Trace { action: tree_act } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "tree",
        "--task",
        "task-alpha",
        "--dir",
        parquet_dir.to_str().unwrap(),
    ])
    .expect("parse trace tree")
    .command
    else {
        panic!("expected Trace command");
    };
    let tree_md = render_trace_subcommand(&tree_act).expect("render tree");
    assert!(tree_md.contains("root"), "tree_md:\n{tree_md}");
    assert!(tree_md.contains("+- impl/api"), "tree_md:\n{tree_md}");
    assert!(
        tree_md.contains("  +- impl/api/helper"),
        "expected depth-2 indentation in tree_md:\n{tree_md}"
    );
    assert!(tree_md.contains("+- tests/spec"), "tree_md:\n{tree_md}");
    assert!(estimate_charter_tokens(&tree_md) <= MAX_TRACE_CLI_TOKENS);

    // 4. Verify `portia-lab trace flares --dir <parquet_dir>` surfaces all 3 flare buckets:
    let LabCommands::Trace { action: flares_act } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "flares",
        "--dir",
        parquet_dir.to_str().unwrap(),
    ])
    .expect("parse trace flares")
    .command
    else {
        panic!("expected Trace command");
    };
    let flares_md = render_trace_subcommand(&flares_act).expect("render flares");
    assert!(flares_md.contains("v41_rut=1"), "missing v41_rut in:\n{flares_md}");
    assert!(flares_md.contains("l23_drop=1"), "missing l23_drop in:\n{flares_md}");
    assert!(
        flares_md.contains("unverified_merge=1"),
        "missing unverified_merge in:\n{flares_md}"
    );
    assert!(estimate_charter_tokens(&flares_md) <= MAX_TRACE_CLI_TOKENS);

    // 5. Verify `portia-lab trace sql` joins `anchors` + `expert_fires` AND caps huge 500-row queries <= 200 tokens!
    let LabCommands::Trace { action: sql_join } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "sql",
        "SELECT a.task_id, e.expert_id, e.gate_weight FROM expert_fires e JOIN anchors a USING (anchor_id) ORDER BY e.gate_weight DESC",
        "--dir",
        parquet_dir.to_str().unwrap(),
    ])
    .expect("parse trace sql join")
    .command
    else {
        panic!("expected Trace command");
    };
    let join_md = render_trace_subcommand(&sql_join).expect("render sql join");
    assert!(join_md.contains("task-beta") && join_md.contains("0.810"));
    assert!(estimate_charter_tokens(&join_md) <= MAX_TRACE_CLI_TOKENS);

    let LabCommands::Trace { action: sql_big } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "sql",
        "SELECT i, 'very_long_diagnostic_payload_column_' || CAST(i AS VARCHAR) AS msg, i * 7 AS score FROM range(500) tbl(i)",
        "--dir",
        parquet_dir.to_str().unwrap(),
        "--max-rows",
        "120",
    ])
    .expect("parse trace sql big")
    .command
    else {
        panic!("expected Trace command");
    };
    let big_md = render_trace_subcommand(&sql_big).expect("render big sql");
    assert!(big_md.contains("... (+"));
    assert!(
        estimate_charter_tokens(&big_md) <= MAX_TRACE_CLI_TOKENS,
        "huge SQL query exceeded 200-token cap ({}):\n{big_md}",
        estimate_charter_tokens(&big_md)
    );

    // 6. Verify `turns_stream.jsonl`-only fallback (`status`, `tree`, `flares`) under 200 tokens!
    let jsonl_dir = tmp.path().join("jsonl_bundle");
    std::fs::create_dir_all(&jsonl_dir).expect("mkdir jsonl_bundle");
    let jsonl_file = jsonl_dir.join("turns_stream.jsonl");
    let sample_rec = serde_json::json!({
        "episode_id": "ep-jsonl-1",
        "global_step": 0,
        "actor_id": "root",
        "parent_actor_id": null,
        "turn_id": 0,
        "role_stance": "coordinator",
        "channel": "fork",
        "bank_spans": [],
        "pre_turn_jj_op_id": "op0",
        "jj_op_id": "op1",
        "jj_commit_id": "c1",
        "rng_seed": 1,
        "posture_after": "integration_unverified",
        "outcome_ok": true,
        "deflation_spec_sha16": "0123456789abcdef",
        "visit41_anchor_id": 1,
        "v41_whitened_max_lag4_cos": 0.995,
        "l23_clause_attn_mass": [0.01, 0.25]
    });
    let _ = ActorTurnStreamRecord {
        thinking_budget_forced: false,
        termination: portia_core::exo::ExoTurnTerminationKind::Clean,
        wire_profile: Default::default(),
        capture_provenance: None,
        global_step: 0,
        actor_id: ActorId::root(),
        parent_actor_id: None,
        turn_id: TurnId(0),
        role_stance: ExoRoleStance::Coordinator,
        channel: ExoChannel::Fork,
        bank_spans: Vec::new(),
        pre_turn_jj_op_id: "op0".to_string(),
        jj_op_id: "op1".to_string(),
        jj_commit_id: "c1".to_string(),
        rng_seed: 1,
        posture_after: WorktreePosture::IntegrationUnverified,
        outcome_ok: true,
        deflation_spec_sha16: Some("0123456789abcdef".to_string()),
        visit41_anchor_id: Some(1),
        v41_whitened_max_lag4_cos: Some(0.995),
        l23_clause_attn_mass: vec![0.01, 0.25],
        opcode_logits_13: Default::default(),
        anchor_telemetry: None,
    };
    std::fs::write(&jsonl_file, format!("{sample_rec}\n")).expect("write jsonl");

    let LabCommands::Trace { action: jl_flares } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "flares",
        "--jsonl",
        jsonl_file.to_str().unwrap(),
    ])
    .expect("parse jsonl flares")
    .command
    else {
        panic!("expected Trace command");
    };
    let jl_md = render_trace_subcommand(&jl_flares).expect("render jsonl flares");
    assert!(jl_md.contains("v41_rut=1") && jl_md.contains("l23_drop=1") && jl_md.contains("unverified_merge=1"));
    assert!(estimate_charter_tokens(&jl_md) <= MAX_TRACE_CLI_TOKENS);

    // 7. Verify unified `turns_v` and `episodes_v` views are directly queryable via `trace sql`:
    let LabCommands::Trace { action: turns_v_sql } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "sql",
        "SELECT episode_id, actor_id, min_clause_mass FROM turns_v WHERE min_clause_mass IS NOT NULL ORDER BY min_clause_mass ASC",
        "--dir",
        parquet_dir.to_str().unwrap(),
    ])
    .expect("parse turns_v sql")
    .command
    else {
        panic!("expected Trace command");
    };
    let turns_v_md = render_trace_subcommand(&turns_v_sql).expect("render turns_v sql");
    assert!(turns_v_md.contains("task-alpha") && turns_v_md.contains("0.012"));
    assert!(estimate_charter_tokens(&turns_v_md) <= MAX_TRACE_CLI_TOKENS);
}


mod trace_and_modes;
#[test]
fn twin_requires_a_complete_human_portfolio_and_tier_names_fail_closed() {
    use crate::NurseryCommandMode;
    use portia_nursery::EvalDifficultyTier;
    let mode = |args: &[&str]| {
        let cli = LabCli::try_parse_from(["portia-lab", "nursery", "--save-subagent-twin-json", "ipc.json"]
            .into_iter().chain(args.iter().copied())).unwrap();
        NurseryCommandMode::try_from_cli(cli.command)
    };
    for act in ["standard", "development", "controls", "transfer"] {
        assert!(mode(&["--act", act, "--save-bank-json", "human.json", "--bank-only"]).is_ok());
    }
    for (args, reason) in [
        (vec!["--act", "early", "--save-bank-json", "human.json"], "requires a full standard"),
        (vec!["--act", "three-act"], "requires --save-bank-json"),
        (vec!["--act", "three-act", "--save-bank-json", "./ipc.json"], "overlapping destinations"),
        (vec!["--act", "three-act", "--save-bank-json", "human.json", "--canary-bank-json", "canary.json"], "--canary-bank-json conflicts"),
        (vec!["--act", "three-act", "--save-bank-json", "human.json", "--channel", "subagent"], "requires --channel colleague"),
        (vec!["--act", "three-act", "--save-bank-json", "human.json", "--only-episode", "0"], "requires a full standard"),
    ] {
        assert!(mode(&args).unwrap_err().to_string().contains(reason));
    }
    assert!(LabCli::try_parse_from(["portia-lab", "nursery", "--difficulty-tier", "impossible"])
        .unwrap_err().to_string().contains("unknown difficulty tier"));
    let cli = LabCli::try_parse_from(["portia-lab", "nursery", "--difficulty-tier", "easy,hard", "--difficulty-tier", "medium"]).unwrap();
    assert!(matches!(NurseryCommandMode::try_from_cli(cli.command).unwrap(), NurseryCommandMode::EvalSweep { difficulty_tiers, .. }
        if difficulty_tiers == [EvalDifficultyTier::Easy, EvalDifficultyTier::Hard, EvalDifficultyTier::Medium]));
}

#[test]
fn calibration_thinking_limit_is_scoped_to_reference_capture() -> anyhow::Result<()> {
    use crate::NurseryCommandMode;
    for (flags, expected) in [
        (&[][..], None),
        (&["--calibration-thinking-tokens", "256"][..], Some(256)),
        (&["--calibration-thinking-tokens", "0"][..], Some(0)),
    ] {
        let cli = LabCli::try_parse_from(["portia-lab", "nursery", "--oracle-capture-out", "capture.json"]
            .into_iter().chain(flags.iter().copied()))?;
        assert!(matches!(NurseryCommandMode::try_from_cli(cli.command)?,
            NurseryCommandMode::HarvestOracleCapture { calibration_thinking_tokens, .. }
            if calibration_thinking_tokens == expected));
    }
    assert!(LabCli::try_parse_from(["portia-lab", "nursery", "--calibration-thinking-tokens", "256"]).is_err());
    Ok(())
}

#[test]
fn calibration_worlds_counts_independent_roots_only_for_generated_banks_and_captures() {
    use crate::NurseryCommandMode;
    let lower = |args: &[&str]| -> anyhow::Result<_> {
        let cli = LabCli::try_parse_from(["portia-lab", "nursery"].into_iter().chain(args.iter().copied()))?;
        NurseryCommandMode::try_from_cli(cli.command)
    };
    let bank = ["--build-calibration-bank", "--save-bank-json", "bank.json"];
    let capture = ["--oracle-capture-out", "capture.json"];
    for flags in [&bank[..], &capture] {
        for (extra, expected) in [
            (&[][..], 24), (&["--calibration-worlds", "4"], 4),
            (&["--calibration-worlds", "6"], 6), (&["--calibration-worlds", "26"], 26),
            (&["--episodes", "1"], 1), (&["--episodes", "2"], 2),
        ] {
            match lower(&[flags, extra].concat()).unwrap() {
                NurseryCommandMode::BuildBankOnly { episodes, .. }
                | NurseryCommandMode::HarvestOracleCapture { episodes, .. } => assert_eq!(episodes, expected),
                other => panic!("unexpected mode {other:?}"),
            }
        }
        for count in ["0", "2", "5", "28"] {
            assert!(lower(&[flags, &["--calibration-worlds", count]].concat()).is_err());
        }
        assert!(lower(&[flags, &["--calibration-worlds", "4", "--episodes", "4"]].concat()).is_err());
    }
    assert!(lower(&["--calibration-worlds", "4"]).is_err());
    assert!(lower(&["--oracle-capture-out", "capture.json", "--load-bank-json", "bank.json",
        "--calibration-worlds", "4"]).is_err());
    for source in ["luna", "openai"] {
        assert!(lower(&["--oracle-capture-out", "capture.json", "--load-bank-json", "bank.json",
            "--synth-user", source]).unwrap_err().to_string().contains("offline replay"));
    }
}

#[test]
fn calibration_rollout_record_and_import_require_distinct_live_train_operations() {
    use crate::NurseryCommandMode;
    let lower = |args: &[&str]| -> anyhow::Result<_> {
        let cli = LabCli::try_parse_from(["portia-lab", "nursery"].into_iter().chain(args.iter().copied()))?;
        NurseryCommandMode::try_from_cli(cli.command)
    };
    let record = ["--record-calibration-rollout", "--load-bank-json", "train.json", "--out-json", "tape.json", "--structural-only"];
    assert!(matches!(lower(&record).unwrap(), NurseryCommandMode::EvalSweep { record_calibration_rollout: true, .. }));
    let import = ["--oracle-capture-out", "capture.json", "--rollout-report", "tape.json", "--load-bank-json", "train.json"];
    assert!(matches!(lower(&["--oracle-capture-out", "capture.json"]).unwrap(),
        NurseryCommandMode::HarvestOracleCapture { rollout_reports, .. } if rollout_reports.is_empty()));
    assert!(matches!(lower(&import).unwrap(), NurseryCommandMode::HarvestOracleCapture { rollout_reports, .. }
        if rollout_reports == [std::path::Path::new("tape.json")]));
    let combined = [&import[..], &["--precommitment-files", "habits.json", "--receiver-rails", "rails.json"]].concat();
    assert!(matches!(lower(&combined).unwrap(), NurseryCommandMode::HarvestOracleCapture {
        rollout_reports, precommitment_files: Some(habits), receiver_rails: Some(rails), ..
    } if rollout_reports == [std::path::Path::new("tape.json")] && habits.to_str() == Some("habits.json") && rails.to_str() == Some("rails.json")));
    let multiple = [&import[..], &["--rollout-report", "another.json"]].concat();
    assert!(matches!(lower(&multiple).unwrap(), NurseryCommandMode::HarvestOracleCapture { rollout_reports, .. }
        if rollout_reports == [std::path::Path::new("tape.json"), std::path::Path::new("another.json")]));
    assert!(lower(&[&import[..], &["--rollout-report", "capture.json"]].concat()).is_err());
    for extra in [&["--self-check"][..], &["--synth-user", "oracle"], &["--app", "all"], &["--act", "development"]] {
        assert!(lower(&[&record[..], extra].concat()).is_err(), "{extra:?}");
    }
    assert!(lower(&["--rollout-report", "tape.json", "--load-bank-json", "train.json"]).is_err());
    assert!(lower(&["--record-calibration-rollout", "--load-bank-json", "train.json", "--out-json", "train.json"]).is_err());
    assert!(lower(&["--rollout-report", "same", "--oracle-capture-out", "same", "--load-bank-json", "train.json"]).is_err());
}
