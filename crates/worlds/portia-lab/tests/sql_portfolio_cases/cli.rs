use clap::Parser;
use std::collections::BTreeSet;
use portia_lab::{LabCli, execute_lab_command, load_scenario_bank_json};

#[test]
fn three_act_cli_representative_sql_portfolio() {
    use portia_lab::{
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
        execute_lab_command(cli.command).unwrap();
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
    use portia_lab::{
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
    execute_lab_command(save_eval_cli.command).expect("save verified 216-node eval bank");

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
    execute_lab_command(load_eval_cli.command)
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
    execute_lab_command(xhard_slice_cli.command).expect("run xhard slice");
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
    execute_lab_command(save_cal_cli.command)
        .expect("build and verify 24-world calibration bank");

    let cal_bank = load_scenario_bank_json(&cal_bank_path).expect("load 24-world calibration bank");
    assert_eq!(cal_bank.partition, WorldPartition::CalibrationTrain);
    assert_eq!(cal_bank.trees.iter().map(|t| t.world.seed()).collect::<std::collections::BTreeSet<_>>().len(), 24);
    crate::bank_distribution::assert_bank_distribution(&eval_bank, &cal_bank);
}

fn assert_three_act_cli_aliases() {
    use portia_lab::{parse_nursery_act_filter, NurseryActFilter};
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
fn published_transfer_banks_bind_the_complete_pinned_corpus_and_both_independent_datasets() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("transfer.json");
    let cli = LabCli::try_parse_from(["portia-lab", "nursery", "--act", "transfer", "--seed", "3",
        "--bank-only", "--save-bank-json", path.to_str().unwrap()]).unwrap();
    execute_lab_command(cli.command).unwrap();
    let bank = load_scenario_bank_json(&path).unwrap();
    let id = bank.content_identity().unwrap();
    assert_eq!(bank.seed, 0);
    assert_eq!(id.bank_inventory.len(), 12);
    assert_eq!(id.bank_inventory.values().map(|t| t.nodes.len()).sum::<usize>(), 36);
    let sources = id.bank_inventory.values().map(|t| (t.world_seed.unwrap(), t.transfer_dataset.as_deref().unwrap())).collect::<BTreeSet<_>>();
    assert_eq!(sources.len(), 2);
    let mut incomplete = bank.clone();
    incomplete.trees.pop();
    assert!(incomplete.content_identity().is_err());
    let mut altered = bank;
    altered.trees[0].nodes[0].user_prompt.push_str(" Changed commissioning request.");
    assert!(altered.content_identity().is_err());
}

#[test]
fn canary_cli_preserves_forensics_and_resumes_only_on_pass() {
    use portia_core::Mode;
    use portia_lab::{
        DEFAULT_NURSERY_TREE_SEED, ForensicFailurePacket, NurseryActFilter,
        ProceduralTreeSweepReport, build_eval_scenario_bank,
    };
    use std::{fs, process::Command};

    let mut bank = build_eval_scenario_bank(
        Some(NurseryActFilter::Development),
        None,
        4,
        None,
        DEFAULT_NURSERY_TREE_SEED,
        1,
        1,
        12,
        false,
        None,
        1,
        None,
    )
    .unwrap();
    let expected_rooms: BTreeSet<_> = bank
        .trees
        .iter()
        .flat_map(|tree| {
            tree.nodes
                .iter()
                .map(|node| (tree.episode_index, node.node_id()))
        })
        .collect();
    assert_eq!(expected_rooms.len(), 12);

    let tmp = tempfile::tempdir().unwrap();
    let bank_path = tmp.path().join("development.json");
    fs::write(&bank_path, serde_json::to_vec(&bank).unwrap()).unwrap();

    let run = |flag: &str, expected_exit: i32| {
        let outputs = tempfile::tempdir_in(tmp.path()).unwrap();
        let report_path = outputs.path().join("report.json");
        let md_path = outputs.path().join("report.md");
        let failures_path = outputs.path().join("failures.jsonl");
        let run = Command::new(env!("CARGO_BIN_EXE_portia-lab"))
            .args([
                "nursery",
                "--app",
                "sql",
                "--self-check",
                "--jobs",
                "2",
                flag,
            ])
            .arg("--load-bank-json")
            .arg(&bank_path)
            .arg("--out-json")
            .arg(&report_path)
            .arg("--out-md")
            .arg(&md_path)
            .arg("--failures-jsonl")
            .arg(&failures_path)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert_eq!(run.status.code(), Some(expected_exit), "{flag}: {stderr}");
        assert_eq!(
            stderr.contains("canary gate failed:"),
            expected_exit != 0,
            "{stderr}"
        );
        let json = fs::read_to_string(report_path).unwrap();
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim_end(), json);
        let report: ProceduralTreeSweepReport = serde_json::from_str(&json).unwrap();
        let gate = report.canary_gate.as_ref().unwrap();
        assert_eq!(gate.scored_rooms, 6);
        assert_eq!(gate.forced_close_turns, 0);
        assert_eq!(gate.passed, expected_exit == 0);
        let markdown = fs::read_to_string(md_path).unwrap();
        assert!(markdown.starts_with("# SQL nursery reference replay"));
        let decision = if expected_exit == 0 {
            "Passed"
        } else {
            "Rejected"
        };
        assert!(markdown.contains(&format!("**Recorded canary gate decision** | {decision}")));
        let failures: Vec<ForensicFailurePacket> = fs::read_to_string(failures_path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        (report, failures)
    };

    let (canary, failures) = run("--canary-gate", 0);
    assert_eq!((canary.overall.nodes, canary.overall.passed), (6, 6));
    assert!(failures.is_empty());
    let canary_episodes: BTreeSet<_> = canary
        .episodes
        .iter()
        .map(|episode| episode.episode_index)
        .collect();
    assert!(canary_episodes.len() < bank.trees.len());

    let (full, failures) = run("--canary-before-full", 0);
    assert_eq!((full.overall.nodes, full.overall.passed), (12, 12));
    assert!(failures.is_empty());
    let full_rooms: Vec<_> = full
        .episodes
        .iter()
        .flat_map(|episode| {
            episode
                .nodes
                .iter()
                .chain(&episode.lineage_setup)
                .map(|node| (node.episode_index, node.node_id))
        })
        .collect();
    assert_eq!(full_rooms.len(), expected_rooms.len());
    assert_eq!(
        full_rooms.into_iter().collect::<BTreeSet<_>>(),
        expected_rooms
    );

    // Preserve the regime and the reference read, but return no rows in each Ask room.
    // The replay executes a valid Result action and fails the real room grader.
    let mut wrong_ask_rooms = BTreeSet::new();
    for tree in &mut bank.trees {
        for node in &mut tree.nodes {
            if node
                .reference_steps
                .iter()
                .any(|step| step.mode == Mode::Ask)
            {
                let last = node.reference_steps.last_mut().unwrap();
                assert_eq!(last.mode, Mode::Result);
                last.payload = "RETURN empty\nSummary: No matching rows.".into();
                wrong_ask_rooms.insert((tree.episode_index, node.node_id()));
            }
        }
    }
    assert_eq!(wrong_ask_rooms.len(), 2);
    fs::write(&bank_path, serde_json::to_vec(&bank).unwrap()).unwrap();

    for flag in ["--canary-before-full", "--canary-gate"] {
        let (rejected, failures) = run(flag, 1);
        assert_eq!(rejected.overall.nodes, 6);
        assert_eq!(rejected.canary_gate.as_ref().unwrap().passed_rooms, 4);
        assert_eq!(
            rejected
                .episodes
                .iter()
                .map(|episode| episode.episode_index)
                .collect::<BTreeSet<_>>(),
            canary_episodes
        );
        assert_eq!(
            failures
                .into_iter()
                .map(|packet| (packet.episode_index, packet.node_id))
                .collect::<BTreeSet<_>>(),
            wrong_ask_rooms
        );
    }
}

#[test]
fn canary_cli_rejects_worker_trace_aliases_before_launch() {
    use std::{fs, process::Command};

    let tmp = tempfile::tempdir().unwrap();
    let trace = tmp.path().join("turns.jsonl");
    let forensic = tmp.path().join("turns.worker1.jsonl");
    fs::write(&forensic, b"untouched").unwrap();

    let run = Command::new(env!("CARGO_BIN_EXE_portia-lab"))
        .args([
            "nursery",
            "--app",
            "sql",
            "--act",
            "development",
            "--canary-before-full",
            "--jobs",
            "2",
            "--structural-only",
            "--cartridge",
            "none",
            "--worker-cmd",
            "false",
        ])
        .arg("--trace-jsonl")
        .arg(&trace)
        .arg("--failures-jsonl")
        .arg(&forensic)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert_eq!(run.status.code(), Some(1), "{stderr}");
    assert!(
        stderr.contains("--trace-jsonl conflicts with --failures-jsonl"),
        "{stderr}"
    );
    assert!(run.stdout.is_empty());
    assert_eq!(fs::read(forensic).unwrap(), b"untouched");
    assert!(!tmp.path().join("turns.worker0.jsonl").exists());
}
