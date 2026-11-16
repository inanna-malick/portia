use crate::{
    parse_domain_skin_flexible, parse_nursery_scale_band, parse_scenario_language_flexible, LabCli,
    LabCommands, DEFAULT_NURSERY_NODE_MAX_TURNS,
};
use clap::Parser;
use portia_core::domain::BiasedScaleBand;
use std::path::Path;

#[test]
fn flexible_skin_lang_and_scale_band_parsers_resolve_canonical_coordinates() {
    assert_eq!(
        parse_domain_skin_flexible("orbital").unwrap(),
        portia_nursery::nursery_scenario::DomainSkin::OrbitalConstellation
    );
    assert_eq!(
        parse_scenario_language_flexible("ja").unwrap(),
        portia_nursery::nursery_scenario::ScenarioLanguage::Japanese
    );
    assert_eq!(
        parse_scenario_language_flexible("zh").unwrap(),
        portia_nursery::nursery_scenario::ScenarioLanguage::Chinese
    );
    assert_eq!(
        parse_scenario_language_flexible("fr").unwrap(),
        portia_nursery::nursery_scenario::ScenarioLanguage::French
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
    } = default_cli.command;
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
    } = replay_cli.command;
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
    } = luna_cli.command;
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
