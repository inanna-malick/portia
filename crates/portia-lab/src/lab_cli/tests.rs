use crate::{
    parse_domain_skin_flexible, parse_scenario_language_flexible, LabCli, LabCommands,
};
use clap::Parser;
use std::path::Path;

#[test]
fn flexible_skin_and_lang_parsers_resolve_canonical_coordinates() {
    assert_eq!(
        parse_domain_skin_flexible("orbital").unwrap(),
        portia_nursery::nursery_scenario::DomainSkin::OrbitalConstellation
    );
    assert_eq!(
        parse_scenario_language_flexible("ja").unwrap(),
        portia_nursery::nursery_scenario::ScenarioLanguage::Japanese
    );
}

#[test]
fn cli_nursery_subcommand_parses_backwards_compatible_defaults_and_live_openai_flags() {
    use crate::nursery_cmd::{NurseryAppFilter, NurserySynthMode};

    // 1. Default invocation (`portia-lab nursery --episodes 8` -> SQL-first `--app sql`):
    let default_cli = LabCli::try_parse_from(["portia-lab", "nursery", "--episodes", "8"])
        .expect("parse default nursery");
    match default_cli.command {
        LabCommands::Nursery {
            episodes,
            app,
            synth_user,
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
            dynamic_schemas,
            coroner,
            out_json,
            oracle_capture_out,
            target_layer,
            ..
        } => {
            assert_eq!(episodes, 8);
            assert_eq!(
                app.parse::<NurseryAppFilter>().unwrap(),
                NurseryAppFilter::SqlSteward
            );
            assert_eq!(
                synth_user.parse::<NurserySynthMode>().unwrap(),
                NurserySynthMode::Oracle
            );
            assert_eq!(model, "Qwen/Qwen3.5-0.8B-Base");
            assert!(cartridge.is_none());
            assert!(worker_cmd.is_none());
            assert!(openai_model.is_none());
            assert_eq!(max_turns, 8);
            assert_eq!(followup_waves, 0);
            assert!(branch_factor.is_none());
            assert!(beam_width.is_none());
            assert!(user_turns.is_none());
            assert_eq!(max_nodes, 750);
            assert_eq!(luna_concurrency, 8);
            assert!(!dynamic_schemas);
            assert!(!coroner);
            assert!(out_json.is_none());
            assert!(oracle_capture_out.is_none());
            assert!(target_layer.is_none());
        }
        other => panic!("expected LabCommands::Nursery, got {other:?}"),
    }

    // 2. Full live OpenAI / Codex subscription generator flags:
    let live_cli = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--episodes",
        "4",
        "--app",
        "rust-ast",
        "--synth-user",
        "openai",
        "--model",
        "Qwen/Qwen3.5-4B-Base",
        "--cartridge",
        "/tmp/test_cartridge.json",
        "--worker-cmd",
        "python3 mock_worker.py",
        "--openai-model",
        "gpt-5-mini",
        "--max-turns",
        "10",
        "--followup-waves",
        "2",
        "--coroner",
        "--out-json",
        "/tmp/nursery_live_out.json",
    ])
    .expect("parse full live nursery flags");

    match live_cli.command {
        LabCommands::Nursery {
            episodes,
            app,
            synth_user,
            model,
            cartridge,
            worker_cmd,
            openai_model,
            max_turns,
            followup_waves,
            coroner,
            out_json,
            ..
        } => {
            assert_eq!(episodes, 4);
            assert_eq!(
                app.parse::<NurseryAppFilter>().unwrap(),
                NurseryAppFilter::RustAstHylo
            );
            assert_eq!(
                synth_user.parse::<NurserySynthMode>().unwrap(),
                NurserySynthMode::OpenAi
            );
            assert_eq!(model, "Qwen/Qwen3.5-4B-Base");
            assert_eq!(
                cartridge.as_deref(),
                Some(Path::new("/tmp/test_cartridge.json"))
            );
            assert_eq!(worker_cmd.as_deref(), Some("python3 mock_worker.py"));
            assert_eq!(openai_model.as_deref(), Some("gpt-5-mini"));
            assert_eq!(max_turns, 10);
            assert_eq!(followup_waves, 2);
            assert!(coroner);
            assert_eq!(
                out_json.as_deref(),
                Some(Path::new("/tmp/nursery_live_out.json"))
            );
        }
        other => panic!("expected LabCommands::Nursery, got {other:?}"),
    }

    // 3. First-class `--synth-user luna` + beam-tree + `--dynamic-schemas` flags:
    let luna_cli = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--episodes",
        "2",
        "--synth-user",
        "luna",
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
        "--dynamic-schemas",
    ])
    .expect("parse luna beam nursery flags");
    if let LabCommands::Nursery {
        app,
        synth_user,
        branch_factor,
        beam_width,
        user_turns,
        max_nodes,
        luna_concurrency,
        dynamic_schemas,
        ..
    } = luna_cli.command
    {
        assert_eq!(
            app.parse::<NurseryAppFilter>().unwrap(),
            NurseryAppFilter::SqlSteward
        );
        assert_eq!(
            synth_user.parse::<NurserySynthMode>().unwrap(),
            NurserySynthMode::Luna
        );
        assert_eq!(branch_factor, Some(3));
        assert_eq!(beam_width, Some(2));
        assert_eq!(user_turns, Some(6));
        assert_eq!(max_nodes, 600);
        assert_eq!(luna_concurrency, 12);
        assert!(dynamic_schemas);
    } else {
        panic!("expected LabCommands::Nursery");
    }

    // 4. Native Rust on-policy oracle calibration flags (`--oracle-capture-out` + `--target-layer` + `--jobs`):
    let capture_cli = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--app",
        "sql",
        "--episodes",
        "12",
        "--model",
        "Qwen/Qwen3.5-0.8B-Base",
        "--oracle-capture-out",
        "/tmp/on_policy_captures.json",
        "--target-layer",
        "22",
        "--jobs",
        "4",
    ])
    .expect("parse oracle capture nursery flags");
    if let LabCommands::Nursery {
        episodes,
        oracle_capture_out,
        target_layer,
        jobs,
        ..
    } = capture_cli.command
    {
        assert_eq!(episodes, 12);
        assert_eq!(
            oracle_capture_out.as_deref(),
            Some(Path::new("/tmp/on_policy_captures.json"))
        );
        assert_eq!(target_layer, Some(22));
        assert_eq!(jobs, 4);
    } else {
        panic!("expected LabCommands::Nursery");
    }
}



#[test]
fn lab_cli_sql_matrix_subcommand_parses_self_check_and_flags() {
    let parsed = LabCli::try_parse_from([
        "portia-lab",
        "sql-matrix",
        "--self-check",
        "--stride",
        "4",
        "--jobs",
        "2",
    ])
    .expect("parse portia-lab sql-matrix");
    match parsed.command {
        LabCommands::SqlMatrix {
            self_check,
            stride,
            jobs,
            ..
        } => {
            assert!(self_check);
            assert_eq!(stride, 4);
            assert_eq!(jobs, 2);
        }
        other => panic!("expected LabCommands::SqlMatrix, got {other:?}"),
    }
}

#[test]
fn lab_cli_wild_sql_subcommand_parses_self_check_and_flags() {
    let parsed = LabCli::try_parse_from([
        "portia-lab",
        "wild-sql",
        "--self-check",
        "--jobs",
        "3",
        "--max-turns",
        "12",
    ])
    .expect("parse portia-lab wild-sql");
    match parsed.command {
        LabCommands::WildSql {
            self_check,
            jobs,
            max_turns,
            ..
        } => {
            assert!(self_check);
            assert_eq!(jobs, 3);
            assert_eq!(max_turns, 12);
        }
        other => panic!("expected LabCommands::WildSql, got {other:?}"),
    }
}
