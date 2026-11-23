use crate::{parse_nursery_scale_band, LabCli, LabCommands, DEFAULT_NURSERY_NODE_MAX_TURNS};
use clap::Parser;
use portia_core::domain::BiasedScaleBand;
use portia_rust_ast::rust_driver::{parse_domain_flexible, parse_scenario_language_flexible};
use std::path::Path;

#[test]
fn flexible_skin_lang_and_scale_band_parsers_resolve_canonical_coordinates() {
    assert_eq!(
        parse_domain_flexible("orbital").unwrap(),
        portia_rust_ast::spec::RustDomain::OrbitalConstellation
    );
    assert_eq!(
        parse_scenario_language_flexible("ja").unwrap(),
        portia_rust_ast::spec::ScenarioLanguage::Japanese
    );
    assert_eq!(
        parse_scenario_language_flexible("zh").unwrap(),
        portia_rust_ast::spec::ScenarioLanguage::Chinese
    );
    assert_eq!(
        parse_scenario_language_flexible("fr").unwrap(),
        portia_rust_ast::spec::ScenarioLanguage::French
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
    assert_eq!(episodes, 8);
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
fn nursery_self_check_emits_markdown_data_appendix_and_roundtrips_from_report_json() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let json_path = tmp.path().join("report.json");
    let md_live_path = tmp.path().join("live_data.md");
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
    assert!(md_a.contains(
        "By Schema Archetype (`CanonicalApp | NicheSoftwareOps | WildGuildAndPhysical`)"
    ));

    let json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(json_path).unwrap()).unwrap();
    assert_eq!(json["schema_version"], "portia-nursery-report-v3");
}

#[test]
fn archived_v2_report_renders_and_roundtrips_without_regrading() {
    // Captured by the original two-room museum conservation Luna self-check.
    let raw = include_str!("../../tests/fixtures/archived_luna_report_v2.json");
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
fn three_act_portfolio_and_24_world_calibration_bank_save_verify_and_load_end_to_end() {
    use crate::{
        load_scenario_bank_json, parse_nursery_act_filter, NurseryActFilter, NurseryActTier,
        ProceduralTreeSweepReport, NURSERY_SCENARIO_BANK_SCHEMA_V3,
    };
    use portia_nursery::procedural_sql::{WorldPartition, XHardFlavor};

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

    let tmp = tempfile::tempdir().expect("tempdir for bank roundtrip");
    let eval_bank_path = tmp.path().join("eval_three_act_bank.json");
    let eval_report_path = tmp.path().join("eval_three_act_report.json");
    let eval_md_path = tmp.path().join("eval_three_act_report.md");
    let xhard_report_path = tmp.path().join("eval_xhard_slice_report.json");

    // 1. `--act three-act --save-bank-json ... --bank-only` verifies all 220 nodes across 36 unseen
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
    crate::execute_lab_command(save_eval_cli.command).expect("save verified 220-node eval bank");

    let eval_bank = load_scenario_bank_json(&eval_bank_path).expect("load eval bank");
    assert_eq!(eval_bank.schema_version, NURSERY_SCENARIO_BANK_SCHEMA_V3);
    assert_eq!(eval_bank.partition, WorldPartition::HeldOutEval);
    assert_eq!(eval_bank.trees.len(), 36);
    let total_eval_nodes: usize = eval_bank.trees.iter().map(|t| t.nodes.len()).sum();
    assert_eq!(total_eval_nodes, 220);

    // 2. `--load-bank-json ... --self-check` runs the full 220-node portfolio and populates
    //    `by_act`, `by_act_flavor`, `by_archetype`, and Markdown tables:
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
        .expect("run self-check on loaded 220-node bank");

    let eval_rep: ProceduralTreeSweepReport =
        serde_json::from_str(&std::fs::read_to_string(&eval_report_path).unwrap()).unwrap();
    assert_eq!(eval_rep.total_episodes, 36);
    assert_eq!(eval_rep.overall.nodes, 220);
    assert_eq!(eval_rep.overall.passed, 220);
    assert_eq!(eval_rep.by_act[&NurseryActTier::EarlyGame].nodes, 80);
    assert_eq!(eval_rep.by_act[&NurseryActTier::MainGame].nodes, 80);
    assert_eq!(eval_rep.by_act[&NurseryActTier::XHard].nodes, 60);
    assert_eq!(eval_rep.by_act_flavor[&XHardFlavor::CursedEnterprise].nodes, 30);
    assert_eq!(eval_rep.by_act_flavor[&XHardFlavor::MechanicalDungeon].nodes, 30);
    assert_eq!(eval_rep.by_archetype.len(), 3);
    assert!(eval_rep
        .episodes
        .iter()
        .flat_map(|ep| &ep.nodes)
        .all(|n| !n.act.slug().is_empty()
            && !n.schema_archetype.slug().is_empty()
            && !n.persona.slug().is_empty()));

    let md = std::fs::read_to_string(&eval_md_path).unwrap();
    assert!(md.contains("Early Game (`early_game`)"));
    assert!(md.contains("Main Game (`main_game`)"));
    assert!(md.contains("X-Hard (`xhard`)"));
    assert!(md.contains("CanonicalApp (`canonical_app`)"));
    assert!(md.contains("NicheSoftwareOps (`niche_software_ops`)"));
    assert!(md.contains("WildGuildAndPhysical (`wild_guild_and_physical`)"));

    // 3. Filtering `--load-bank-json` with `--act xhard` selects strictly the 60 XHard nodes:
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
    assert_eq!(xhard_rep.total_episodes, 10);
    assert_eq!(xhard_rep.overall.nodes, 60);
    assert_eq!(xhard_rep.overall.passed, 60);

    // 4. `--build-calibration-bank --episodes 24 --save-bank-json ... --bank-only` builds and
    //    H=0-verifies the full 24-world v2 calibration corpus on live SQLite!
    let cal_bank_path = tmp.path().join("cal_v2_24_bank.json");
    let save_cal_cli = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--build-calibration-bank",
        "--episodes",
        "24",
        "--save-bank-json",
        cal_bank_path.to_str().unwrap(),
        "--bank-only",
    ])
    .expect("parse --build-calibration-bank --episodes 24");
    crate::execute_lab_command(save_cal_cli.command)
        .expect("build and verify 24-world calibration bank");

    let cal_bank = load_scenario_bank_json(&cal_bank_path).expect("load 24-world calibration bank");
    assert_eq!(cal_bank.partition, WorldPartition::CalibrationTrain);
    assert_eq!(cal_bank.trees.len(), 24);
    crate::nursery_cmd::assert_bank_distribution(&eval_bank, &cal_bank);
}
