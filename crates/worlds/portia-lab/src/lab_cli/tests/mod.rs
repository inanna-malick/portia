use crate::{parse_nursery_scale_band, LabCli, LabCommands, DEFAULT_NURSERY_NODE_MAX_TURNS};
use clap::Parser;
use portia_core::domain::BiasedScaleBand;
use portia_worlds_extra::rust_ast::rust_driver::{parse_domain_flexible, parse_scenario_language_flexible};
use std::path::Path;

mod shrink;

#[test]
fn worker_sharing_controls_both_sql_evaluation_and_reference_capture() -> anyhow::Result<()> {
    use crate::{NurseryCommandMode, WorkerSharing};

    for args in [&[][..], &["--oracle-capture-out", "capture.json"][..]] {
        for (sharing_arg, expected_sharing) in [
            ("auto", WorkerSharing::Auto),
            ("frontier-batch", WorkerSharing::FrontierBatch),
        ] {
            for (flags, expected_jobs) in [(&[][..], None), (&["--jobs", "1"][..], Some(1))] {
                let cli = LabCli::try_parse_from(["portia-lab", "nursery", "--worker-sharing", sharing_arg]
                    .into_iter().chain(args.iter().chain(flags).copied()))?;
                match NurseryCommandMode::try_from_cli(cli.command)? {
                    NurseryCommandMode::EvalSweep { jobs, worker_sharing, .. }
                    | NurseryCommandMode::HarvestOracleCapture { jobs, worker_sharing, .. } => {
                        assert_eq!((jobs, worker_sharing), (expected_jobs, expected_sharing));
                    }
                    mode => panic!("unexpected nursery mode {mode:?}"),
                }
            }
        }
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
                    assert_eq!((jobs, worker_sharing, max_batch_size), (Some(3), expected, batch_size));
                }
                mode => panic!("unexpected nursery mode {mode:?}"),
            }
        }
    }
    assert!(LabCli::try_parse_from(["portia-lab", "nursery", "--worker-sharing", "invalid"]).is_err());
    assert!(LabCli::try_parse_from(["portia-lab", "nursery", "--max-batch-size", "0"]).is_err());
    assert!(LabCli::try_parse_from(["portia-lab", "nursery", "--jobs", "0"]).is_err());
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
    assert_eq!(jobs, None);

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
    assert_eq!(jobs.map(std::num::NonZeroUsize::get), Some(4));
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
    assert_eq!(jobs.map(std::num::NonZeroUsize::get), Some(3));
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

#[test]
fn nursery_cli_rejects_conflicting_worker_url_and_process_per_job() {
    use crate::NurseryCommandMode;

    for flag in ["--worker-url", "--worker-cmd"] {
        for blank in ["", "   "] {
            let cli = LabCli::try_parse_from(["portia-lab", "nursery", flag, blank]).unwrap();
            let error = NurseryCommandMode::try_from_cli(cli.command).unwrap_err();
            assert_eq!(error.to_string(), format!("{flag} requires a nonblank value"));
        }
    }
    for (flag, value, expected) in [
        ("--worker-cmd", "python3 worker.py", "conflicting worker flags"),
        ("--worker-sharing", "process-per-job", "process-per-job"),
    ] {
        let cli = LabCli::try_parse_from([
            "portia-lab", "nursery", "--worker-url", "http://127.0.0.1:9000", flag, value,
        ]).unwrap();
        let error = NurseryCommandMode::try_from_cli(cli.command).unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }

    for (app, expected_filter) in [
        ("rust-ast", crate::NurseryAppFilter::RustAstHylo),
        ("all", crate::NurseryAppFilter::All),
    ] {
        let cli = LabCli::try_parse_from([
            "portia-lab",
            "nursery",
            "--app",
            app,
            "--worker-url",
            "http://127.0.0.1:18882",
        ])
        .unwrap();
        let mode = NurseryCommandMode::try_from_cli(cli.command).unwrap();
        assert!(matches!(
            mode,
            NurseryCommandMode::EvalSweep {
                app_filter,
                worker_endpoint: portia_core::WorkerEndpointSpec::ResidentHttp(ref url),
                ..
            } if app_filter == expected_filter && url == "http://127.0.0.1:18882"
        ));
    }

    let category_cli = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--app",
        "category",
        "--worker-url",
        "http://127.0.0.1:18882",
    ])
    .unwrap();
    let category_err = NurseryCommandMode::try_from_cli(category_cli.command).unwrap_err();
    assert!(
        category_err.to_string().contains("--worker-url requires --app sql, --app rust-ast, or --app all"),
        "{category_err}"
    );
}

#[test]
fn canary_cli_flags_are_exclusive_sql_sweep_options() {
    use clap::error::ErrorKind::{ArgumentConflict, MissingRequiredArgument};

    let parse = |args: &[&str]| {
        LabCli::try_parse_from(
            ["portia-lab", "nursery"]
                .into_iter()
                .chain(args.iter().copied()),
        )
    };

    assert_eq!(
        parse(&["--canary-gate", "--canary-before-full"])
            .unwrap_err()
            .kind(),
        ArgumentConflict
    );
    assert_eq!(
        parse(&["--canary-min-pass", "3"]).unwrap_err().kind(),
        MissingRequiredArgument
    );
    assert_eq!(
        parse(&["--canary-max-forced-closes", "2"])
            .unwrap_err()
            .kind(),
        MissingRequiredArgument
    );
    for flag in ["--canary-gate", "--canary-before-full"] {
        for conflicts in [
            &["--only-episode", "0"][..],
            &["--only-node", "0"],
            &["--save-bank-json", "bank.json"],
            &["--bank-only"],
            &["--build-calibration-bank"],
            &["--oracle-capture-out", "capture.json"],
            &["--from-report-json", "report.json"],
            &["--playtest-dir", "playtest"],
            &[
                "--record-calibration-rollout",
                "--load-bank-json",
                "bank.json",
                "--out-json",
                "out.json",
            ],
            &[
                "--shrink-failures-from",
                "report.json",
                "--load-bank-json",
                "bank.json",
                "--out-bank-json",
                "twins.json",
            ],
        ] {
            let args: Vec<_> = [flag]
                .into_iter()
                .chain(conflicts.iter().copied())
                .collect();
            assert_eq!(
                parse(&args).unwrap_err().kind(),
                ArgumentConflict,
                "{args:?}"
            );
        }

        for (args, message) in [
            ([flag, "--app", "rust-ast"], "require --app sql"),
            ([flag, "--app", "all"], "require --app sql"),
            ([flag, "--beam-width", "1"], "--beam-width would prune"),
        ] {
            let cli = parse(&args).unwrap();
            let err = crate::NurseryCommandMode::try_from_cli(cli.command).unwrap_err();
            assert!(err.to_string().contains(message), "{err:#}");
        }
    }
}

#[test]
fn canary_cli_thresholds_are_validated_and_default_to_strict() -> anyhow::Result<()> {
    use crate::NurseryCommandMode;
    use crate::nursery_cmd::canary_gate::{CanaryGateMode, CanaryThresholds};

    let mode = |args: &[&str]| -> anyhow::Result<CanaryGateMode> {
        let cli = LabCli::try_parse_from(
            ["portia-lab", "nursery"]
                .into_iter()
                .chain(args.iter().copied()),
        )?;
        let NurseryCommandMode::EvalSweep {
            canary_gate_mode, ..
        } = NurseryCommandMode::try_from_cli(cli.command)?
        else {
            panic!("expected SQL evaluation sweep")
        };
        Ok(canary_gate_mode)
    };

    let strict = CanaryThresholds {
        min_passed_rooms: 6,
        max_forced_close_turns: 0,
    };
    assert_eq!(mode(&[])?, CanaryGateMode::Disabled);
    assert_eq!(
        mode(&["--canary-gate", "--beam-width", "0"])?,
        CanaryGateMode::GateOnly(strict)
    );
    assert_eq!(
        mode(&["--canary-before-full"])?,
        CanaryGateMode::BeforeFullSweep(strict)
    );
    assert_eq!(
        mode(&[
            "--canary-before-full",
            "--canary-min-pass",
            "0",
            "--canary-max-forced-closes",
            "2"
        ])?,
        CanaryGateMode::BeforeFullSweep(CanaryThresholds {
            min_passed_rooms: 0,
            max_forced_close_turns: 2
        })
    );
    assert!(
        mode(&["--canary-gate", "--canary-min-pass", "7"])
            .unwrap_err()
            .to_string()
            .contains("--canary-min-pass must be in 0..=6")
    );
    Ok(())
}

#[test]
fn canary_artifact_paths_reject_collisions_before_writing() -> anyhow::Result<()> {
    use crate::NurseryCommandMode;

    let parse = |args: &[&str]| -> anyhow::Result<NurseryCommandMode> {
        let cli = LabCli::try_parse_from(
            ["portia-lab", "nursery"]
                .into_iter()
                .chain(args.iter().copied()),
        )?;
        NurseryCommandMode::try_from_cli(cli.command)
    };

    let tmp = tempfile::tempdir()?;
    let pending = tmp.path().join("create-on-run");
    let report = pending.join("report.json");
    let aliased = pending.join("../create-on-run/report.json");
    let report = report.to_str().unwrap();
    let aliased = aliased.to_str().unwrap();
    for md in [report, aliased] {
        let err = parse(&["--canary-gate", "--out-json", report, "--out-md", md]).unwrap_err();
        assert!(
            err.to_string()
                .contains("--out-md conflicts with --out-json"),
            "{err:#}"
        );
    }
    assert!(!pending.exists());

    // Ordinary nursery modes keep their existing output path handling.
    parse(&["--out-json", report, "--out-md", aliased])?;

    #[cfg(unix)]
    {
        use std::fs;

        let source = tmp.path().join("source.json");
        let linked = tmp.path().join("failures.jsonl");
        fs::write(&source, b"unaltered input")?;
        fs::hard_link(&source, &linked)?;
        let source_path = source.to_str().unwrap();
        let linked_path = linked.to_str().unwrap();
        for other_flag in ["--load-bank-json", "--trace-jsonl"] {
            let err = parse(&[
                "--canary-before-full",
                "--failures-jsonl",
                linked_path,
                other_flag,
                source_path,
            ])
            .unwrap_err();
            let message = err.to_string();
            assert!(
                message.contains("canary artifacts require separate paths"),
                "{err:#}"
            );
            assert!(
                message.contains("--failures-jsonl") && message.contains(other_flag),
                "{err:#}"
            );
        }
        assert_eq!(fs::read(&source)?, b"unaltered input");
        assert_eq!(fs::read(&linked)?, b"unaltered input");
    }
    Ok(())
}

#[test]
fn rebind_capture_from_cli_enforces_conflicts_and_non_aliasing_paths() -> anyhow::Result<()> {
    use crate::NurseryCommandMode;

    let parse = |args: &[&str]| -> anyhow::Result<NurseryCommandMode> {
        let cli = LabCli::try_parse_from(
            ["portia-lab", "nursery"]
                .into_iter()
                .chain(args.iter().copied()),
        )?;
        NurseryCommandMode::try_from_cli(cli.command)
    };

    let tmp = tempfile::tempdir()?;
    let src = tmp.path().join("source_capture.json");
    let dst = tmp.path().join("rebound_capture.json");
    std::fs::write(&src, b"{}")?;
    let src_s = src.to_str().unwrap();
    let dst_s = dst.to_str().unwrap();

    // Requires `--oracle-capture-out`:
    assert!(parse(&["--rebind-capture-from", src_s]).is_err());

    // Valid offline rebind parses into `NurseryCommandMode::RebindOracleCapture`:
    let mode = parse(&[
        "--rebind-capture-from",
        src_s,
        "--oracle-capture-out",
        dst_s,
        "--target-layer",
        "18",
    ])?;
    assert!(matches!(
        mode,
        NurseryCommandMode::RebindOracleCapture {
            target_layer: Some(18),
            ..
        }
    ));

    // Conflicting worker / bank / rollout flags are rejected at the CLI door:
    for conflict in [
        &["--load-bank-json", "bank.json"][..],
        &["--save-bank-json", "bank.json"],
        &["--bank-only"],
        &["--build-calibration-bank"],
        &["--rollout-report", "rep.json", "--load-bank-json", "bank.json"],
        &["--shrink-failures"],
        &["--stance-probe", "probe.json"],
        &["--calibration-thinking-tokens", "64"],
        &["--self-check"],
        &["--worker-url", "http://127.0.0.1:18880"],
        &["--worker-cmd", "python3 worker.py"],
    ] {
        let mut argv = vec!["--rebind-capture-from", src_s, "--oracle-capture-out", dst_s];
        argv.extend_from_slice(conflict);
        assert!(
            parse(&argv).is_err(),
            "expected conflict for {conflict:?}"
        );
    }

    // Aliasing `--oracle-capture-out` or `--out-json` onto `--rebind-capture-from` fails closed:
    assert!(parse(&[
        "--rebind-capture-from",
        src_s,
        "--oracle-capture-out",
        src_s,
    ])
    .is_err());
    assert!(parse(&[
        "--rebind-capture-from",
        src_s,
        "--oracle-capture-out",
        dst_s,
        "--out-json",
        src_s,
    ])
    .is_err());
    Ok(())
}

#[test]
fn rust_ast_wind_tunnel_rapid_budget_progress_failure_raii_and_enum_spelling_parity() -> anyhow::Result<()> {
    use crate::lab_cli::runner::RustAstSweepRunConfig;
    use crate::nursery_cmd::{NurseryActFilter, NurseryAppFilter, NurserySynthMode};
    use crate::NurseryCommandMode;
    use portia_runtime::ThinkingBudgetPolicy;
    use portia_worlds_extra::rust_ast::RustVerifyIsolation;
    use std::str::FromStr;

    // 1. `--app rust-ast` and `--app all` accept `--decode-preset wind-tunnel-rapid` + `--thinking-budget-policy`
    //    and propagate the 1024-token rapid thinking cap into `RustAstSweepRunConfig::decode_policy()`:
    for app in ["rust-ast", "all"] {
        let cli = LabCli::try_parse_from([
            "portia-lab",
            "nursery",
            "--app",
            app,
            "--decode-preset",
            "wind-tunnel-rapid",
            "--thinking-budget-policy",
            "force-close-at-budget",
            "--episodes",
            "1",
        ])?;
        let mode = NurseryCommandMode::try_from_cli(cli.command)?;
        match mode {
            NurseryCommandMode::EvalSweep {
                episodes,
                only_episode,
                synth_mode,
                effective_self_check,
                openai_model,
                max_turns,
                decode_preset,
                thinking_budget_policy,
                followup_waves,
                coroner,
                rust_isolation,
                ..
            } => {
                let cfg = RustAstSweepRunConfig {
                    episodes,
                    only_episode,
                    synth_mode,
                    self_check: effective_self_check,
                    openai_model,
                    max_turns,
                    decode_preset,
                    thinking_budget_policy,
                    followup_waves,
                    run_coroner: coroner,
                    isolation: RustVerifyIsolation::from(rust_isolation),
                };
                let policy = cfg.decode_policy();
                assert_eq!(policy.max_thinking_tokens, 1_024);
                assert_eq!(
                    policy.thinking_budget_policy,
                    ThinkingBudgetPolicy::ForceCloseAtBudget
                );
            }
            other => panic!("unexpected mode for --app {app}: {other:?}"),
        }
    }

    // 2. RAII `--progress-file` failure guard persists `"status": "failed"` + `"error"` on early `Err`:
    let tmp = tempfile::tempdir()?;
    let progress_path = tmp.path().join("failed_run_progress.json");
    let missing_cartridge = tmp.path().join("nonexistent_cartridge.json");
    let fail_cli = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--app",
        "rust-ast",
        "--episodes",
        "1",
        "--cartridge",
        missing_cartridge.to_str().unwrap(),
        "--progress-file",
        progress_path.to_str().unwrap(),
    ])?;
    let err = crate::execute_lab_command(fail_cli.command)
        .expect_err("missing cartridge must fail rust-ast nursery command");
    let snapshot: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&progress_path)?)?;
    assert_eq!(snapshot["status"], "failed", "progress snapshot: {snapshot}");
    let err_str = snapshot["error"]
        .as_str()
        .expect("failed progress snapshot must record error message");
    assert!(!err_str.is_empty() && format!("{err:#}").contains(err_str.lines().next().unwrap_or("")));

    // 3. `serde` and `FromStr` accept both snake_case and kebab-case / compact enum spellings:
    for spelling in ["x_hard", "x-hard", "xhard"] {
        assert_eq!(NurseryActFilter::from_str(spelling).unwrap(), NurseryActFilter::XHard);
        let parsed: NurseryActFilter =
            serde_json::from_value(serde_json::Value::String(spelling.into()))?;
        assert_eq!(parsed, NurseryActFilter::XHard);
    }
    for spelling in ["open_ai", "openai", "open-ai"] {
        assert_eq!(NurserySynthMode::from_str(spelling).unwrap(), NurserySynthMode::OpenAi);
        let parsed: NurserySynthMode =
            serde_json::from_value(serde_json::Value::String(spelling.into()))?;
        assert_eq!(parsed, NurserySynthMode::OpenAi);
    }
    for spelling in ["rust_ast", "rust-ast"] {
        assert_eq!(NurseryAppFilter::from_str(spelling).unwrap(), NurseryAppFilter::RustAstHylo);
        let parsed: NurseryAppFilter =
            serde_json::from_value(serde_json::Value::String(spelling.into()))?;
        assert_eq!(parsed, NurseryAppFilter::RustAstHylo);
    }
    Ok(())
}

#[test]
fn flight_xray_include_gate1_defaults_false_and_accepts_explicit_bool_overrides() -> anyhow::Result<()> {
    for (extra, expected) in [
        (&[][..], false),
        (&["--include-gate1"][..], true),
        (&["--include-gate1", "true"][..], true),
        (&["--include-gate1=true"][..], true),
        (&["--include-gate1", "false"][..], false),
        (&["--include-gate1=false"][..], false),
    ] {
        let cli = LabCli::try_parse_from(
            ["portia-lab", "flight", "xray", "--run-dir", ".", "--at", "t1"]
                .into_iter()
                .chain(extra.iter().copied()),
        )?;
        let LabCommands::Flight {
            action: super::FlightSubcommand::Xray { include_gate1, .. },
        } = cli.command
        else {
            panic!("expected flight xray subcommand");
        };
        assert_eq!(include_gate1, expected, "extra={extra:?}");
    }
    Ok(())
}
