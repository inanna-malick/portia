use crate::{parse_nursery_scale_band, LabCli, LabCommands, DEFAULT_NURSERY_NODE_MAX_TURNS};
use clap::Parser;
use portia_core::domain::BiasedScaleBand;
use portia_worlds_extra::rust_ast::rust_driver::{parse_domain_flexible, parse_scenario_language_flexible};
use std::path::Path;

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

#[test]
fn trace_d1_canonical_bundle_failures_jsonl_relative_drop_sandbox_html_and_bisect_verify() {
    use crate::{
        archive_local_jj_replay, backfill_episode_h0_pass_parquet, render_trace_subcommand,
        write_episode_anchors_parquet, FinalizedPatchReceipt, GymEpisodeForensicPacket,
        GymVerifierReceipt, GymVerifierVerdict, MAX_TRACE_CLI_TOKENS,
    };
    use portia_core::exo::ExoAnchorKind;
    use portia_exo::sandbox::{exec_commit, InProcessGuestPort, JjSandbox};
    use portia_exo::scheduler::{estimate_charter_tokens, ActorTurnStreamRecord};
    use portia_exo::{
        ActorId, CommitRequest, ExoChannel, ExoEpistemicState, ExoRoleStance, NonEmptyVec, TurnId,
        WorkspaceLease, WorktreePosture,
    };

    const {
        assert!(MAX_TRACE_CLI_TOKENS <= 198);
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let d1_dir = tmp.path().join("d1_canonical");

    // 1. Canonical 4-file D1 bundle via `write_episode_anchors_parquet` + `backfill_episode_h0_pass_parquet`
    //    using real worker-measured per-head `ExoWireAttnSpanRow` telemetry (`B4`: `0` fabricated Visit-47/head-0 rows!):
    let mk_attn_tel = |aid: i64, mass: f32| {
        portia_exo::scheduler::ExoTurnAnchorTelemetry {
            discovery_arm: None,
            lane_basis_sha256: None,
            opcode_margin_logits: None,
            visit41_valid: Some(true),
            captured_anchor_kinds: vec![ExoAnchorKind::CotEndHandoff],
            anchor_valid_mask: vec![true],
            anchor_mask: std::collections::BTreeMap::from([(ExoAnchorKind::CotEndHandoff, true)]),
            anchor_ids_by_kind: std::collections::BTreeMap::from([(
                ExoAnchorKind::CotEndHandoff,
                aid,
            )]),
            anchor_token_indices: std::collections::BTreeMap::new(),
            anchor_emitted_token_ids: std::collections::BTreeMap::new(),
            anchor_opcode_margins: std::collections::BTreeMap::new(),
            top8_expert_fires: Vec::new(),
            attn_spans: vec![portia_core::relay::protocol::inkling_exo_isa::ExoWireAttnSpanRow {
                anchor_id: aid,
                anchor_kind: ExoAnchorKind::CotEndHandoff,
                visit_idx: 47,
                head_id: 3,
                span_kind: "goal_clause_0".to_string(),
                attn_mass: mass,
            }],
        }
    };
    let turn0 = ActorTurnStreamRecord {
        global_step: 0,
        actor_id: ActorId::new("root<script>alert(1)</script>").unwrap_or_else(|_| ActorId::root()),
        parent_actor_id: None,
        turn_id: TurnId(0),
        role_stance: ExoRoleStance::Implementer,
        channel: ExoChannel::Edit,
        bank_spans: Vec::new(),
        pre_turn_jj_op_id: "op0".to_string(),
        jj_op_id: "op1".to_string(),
        jj_commit_id: "c1".to_string(),
        rng_seed: 7,
        posture_after: WorktreePosture::Clean,
        outcome_ok: true,
        deflation_spec_sha16: None,
        visit41_anchor_id: Some(0),
        v41_whitened_max_lag4_cos: Some(0.32),
        l23_clause_attn_mass: vec![0.40],
        opcode_logits_13: Default::default(),
        anchor_telemetry: Some(mk_attn_tel(0, 0.40)),
    };
    let turn1 = ActorTurnStreamRecord {
        global_step: 1,
        actor_id: ActorId::root(),
        parent_actor_id: None,
        turn_id: TurnId(1),
        role_stance: ExoRoleStance::Implementer,
        channel: ExoChannel::Fold,
        bank_spans: Vec::new(),
        pre_turn_jj_op_id: "op1".to_string(),
        jj_op_id: "op2".to_string(),
        jj_commit_id: "c2".to_string(),
        rng_seed: 8,
        // Relative clause-attention drop (`0.40 -> 0.16`: >= 0.05 floor, but drop = 0.24 >= 0.15 and <= 0.45 * 0.40)
        // Anchor metadata alone does not establish a change in verification posture.
        posture_after: WorktreePosture::Clean,
        outcome_ok: true,
        deflation_spec_sha16: None,
        visit41_anchor_id: Some(1),
        v41_whitened_max_lag4_cos: Some(0.991),
        l23_clause_attn_mass: vec![0.16],
        opcode_logits_13: Default::default(),
        anchor_telemetry: Some(mk_attn_tel(1, 0.16)),
    };

    let anchors_pq = write_episode_anchors_parquet(
        &d1_dir,
        "ep-d1",
        "task-d1",
        portia_core::exo::D1ExperimentArm::Stock,
        &[ExoAnchorKind::CotEndHandoff],
        &[turn0.clone(), turn1.clone()],
        None,
    )
    .expect("write D1 bundle");
    assert!(anchors_pq.is_file());
    assert!(d1_dir.join("expert_fires.parquet").is_file());
    assert!(d1_dir.join("attn_spans.parquet").is_file());
    assert!(d1_dir.join("states.safetensors").is_file());

    let updated = backfill_episode_h0_pass_parquet(&d1_dir, Some("task-d1"), Some("ep-d1"), false)
        .expect("backfill h0_pass=false");
    assert_eq!(updated, 2);

    // 2. Verify relative `l23_drop` and absence of inferred merge state + `phenomena` + read-only `sql` sandbox + XSS-safe `html`:
    let LabCommands::Trace { action: flares_act } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "flares",
        "--dir",
        d1_dir.to_str().unwrap(),
    ])
    .unwrap()
    .command
    else {
        panic!("expected Trace");
    };
    let flares_md = render_trace_subcommand(&flares_act).expect("flares");
    assert!(
        flares_md.contains("v41_rut=1")
            && flares_md.contains("l23_drop=1")
            && flares_md.contains("unverified_merge=0"),
        "expected relative drop and no inferred merge in:\n{flares_md}"
    );
    assert!(estimate_charter_tokens(&flares_md) <= MAX_TRACE_CLI_TOKENS);

    let LabCommands::Trace { action: phen_act } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "phenomena",
        "--dir",
        d1_dir.to_str().unwrap(),
    ])
    .unwrap()
    .command
    else {
        panic!("expected Trace");
    };
    let phen_md = render_trace_subcommand(&phen_act).expect("phenomena");
    assert!(phen_md.contains("v41_rut") && phen_md.contains("l23_clause_drop"));
    assert!(estimate_charter_tokens(&phen_md) <= MAX_TRACE_CLI_TOKENS);

    // Sandbox must reject mutating / file-export SQL in `trace sql`:
    for forbidden_sql in [
        "DROP VIEW turns_v",
        "COPY anchors TO '/tmp/pwn.parquet'",
        "SELECT * FROM anchors; DROP VIEW turns_v",
        "ATTACH '/tmp/evil.db' AS evil",
    ] {
        let LabCommands::Trace { action: bad_sql } = LabCli::try_parse_from([
            "portia-lab",
            "trace",
            "sql",
            forbidden_sql,
            "--dir",
            d1_dir.to_str().unwrap(),
        ])
        .unwrap()
        .command
        else {
            panic!("expected Trace");
        };
        assert!(
            render_trace_subcommand(&bad_sql).is_err(),
            "sandbox failed to reject: {forbidden_sql}"
        );
    }

    // XSS-safe `trace html`:
    let html_out = tmp.path().join("timeline.html");
    let LabCommands::Trace { action: html_act } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "html",
        "--dir",
        d1_dir.to_str().unwrap(),
        "--out",
        html_out.to_str().unwrap(),
    ])
    .unwrap()
    .command
    else {
        panic!("expected Trace");
    };
    let html_md = render_trace_subcommand(&html_act).expect("render html");
    assert!(estimate_charter_tokens(&html_md) <= MAX_TRACE_CLI_TOKENS);
    let html_doc = std::fs::read_to_string(&html_out).expect("read html");
    assert!(html_doc.contains("<svg") && !html_doc.contains("<script>alert(1)</script>"));

    // 3. Verify `failures.jsonl` auto-discovery reports `0.0%` passed (`0` 100% pass hallucination!):
    let fail_dir = tmp.path().join("gym_fail_dir");
    std::fs::create_dir_all(&fail_dir).unwrap();
    let fail_pkt = GymEpisodeForensicPacket {
        episode_id: None,
        task_id: "task-xss-<script>".to_string(),
        turns_executed: 2,
        final_epistemic_state: ExoEpistemicState::default(),
        patch_receipt: FinalizedPatchReceipt {
            task_id: "task-xss-<script>".to_string(),
            container_id: "c-1".to_string(),
            patch_path: fail_dir.join("model.patch"),
            patch_bytes: 0,
            salvaged_via_fallback: false,
            container_removed: true,
            jj_replay_archive_path: None,
            jj_replay_archive_warning: None,
        },
        verifier_receipt: Some(GymVerifierReceipt {
            task_id: "task-xss-<script>".to_string(),
            verdict: GymVerifierVerdict::Failed,
            reward: 0.0,
            exit_code: Some(1),
            duration_ms: 100,
            verifier_stdout_tail: String::new(),
            verifier_stderr_tail: String::new(),
        }),
        visit48_sidecar_path: None,
        initial_root_episode_state: None,
        episode_replay_tapes: Default::default(),
        actor_turn_records: vec![turn0, turn1],
        sibling_mining: None,
    };
    std::fs::write(
        fail_dir.join("failures.jsonl"),
        format!("{}\n", serde_json::to_string(&fail_pkt).unwrap()),
    )
    .unwrap();

    let LabCommands::Trace { action: fail_status } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "status",
        "--dir",
        fail_dir.to_str().unwrap(),
    ])
    .unwrap()
    .command
    else {
        panic!("expected Trace");
    };
    let fail_status_md = render_trace_subcommand(&fail_status).expect("fail status");
    assert!(
        fail_status_md.contains("| gym | 1 | 0 | 0.000 |")
            || fail_status_md.contains("| gym | 1 | 0 | 0.0 |"),
        "failures.jsonl must report 0 passed (0.0%), got:\n{fail_status_md}"
    );

    let xss_html = tmp.path().join("xss_check.html");
    let LabCommands::Trace { action: xss_html_act } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "html",
        "--dir",
        fail_dir.to_str().unwrap(),
        "--out",
        xss_html.to_str().unwrap(),
    ])
    .unwrap()
    .command
    else {
        panic!("expected Trace");
    };
    render_trace_subcommand(&xss_html_act).expect("render xss html");
    let xss_doc = std::fs::read_to_string(&xss_html).unwrap();
    assert!(xss_doc.contains("task-xss-&lt;script&gt;") && !xss_doc.contains("task-xss-<script>"));

    // 4. Verify `portia-lab trace bisect` over `vcs_replay.jj.tar.gz` (`O(log_2 M)` hops):
    let repo = tmp.path().join("bisect_repo");
    std::fs::create_dir_all(&repo).unwrap();
    for args in [
        &["init", "-q"][..],
        &["config", "user.email", "exo@portia.local"][..],
        &["config", "user.name", "Exo"][..],
    ] {
        assert!(std::process::Command::new("git")
            .args(args)
            .current_dir(&repo)
            .status()
            .unwrap()
            .success());
    }
    std::fs::write(repo.join("val.txt"), "ok\n").unwrap();
    std::fs::write(
        repo.join("test_marker.py"),
        "from pathlib import Path\nimport unittest\nclass Marker(unittest.TestCase):\n    def test_record_format(self):\n        status, step = Path('val.txt').read_text().splitlines()\n        self.assertIn(status, ('ok', 'broken'))\n        self.assertTrue(step.isdecimal())\n",
    )
    .unwrap();
    assert!(std::process::Command::new("git")
        .args(["add", "val.txt", "test_marker.py"])
        .current_dir(&repo)
        .status()
        .unwrap()
        .success());
    assert!(std::process::Command::new("git")
        .args(["commit", "-q", "-m", "init"])
        .current_dir(&repo)
        .status()
        .unwrap()
        .success());

    let bisect_dir = tmp.path().join("bisect_run");
    std::fs::create_dir_all(&bisect_dir).unwrap();
    let archive_path = bisect_dir.join("vcs_replay.jj.tar.gz");
    let jl_turns = bisect_dir.join("turns_stream.jsonl");

    crate::worker_pool::run_on_lab_runtime(async {
        let disposable_repo = portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo)?;
        let mut sb = JjSandbox::init_or_attach(
            InProcessGuestPort::new(disposable_repo),
            WorkspaceLease::default(),
        )
        .await?;
        let mut recs = Vec::new();
        for step in 0..4u32 {
            let pre_op = sb.tracked_tree_digest().await?.jj_op_id;
            let status = if step >= 2 { "broken" } else { "ok" };
            std::fs::write(repo.join("val.txt"), format!("{status}\n{step}\n"))?;
            exec_commit(
                &mut sb,
                TurnId(step),
                &CommitRequest {
                    message: format!("step {step}"),
                    verify_cmd: NonEmptyVec::from_head_tail(
                        "python3".into(),
                        ["-m", "unittest", "test_marker"].map(str::to_owned),
                    ),
                },
            )
            .await?
            .expect("commit");
            let _ = sb.finalize_to_git_head().await?;
            let dig = sb.tracked_tree_digest().await?;
            recs.push(ActorTurnStreamRecord {
                global_step: step,
                actor_id: ActorId::root(),
                parent_actor_id: None,
                turn_id: TurnId(step),
                role_stance: ExoRoleStance::Implementer,
                channel: ExoChannel::Commit,
                bank_spans: Vec::new(),
                pre_turn_jj_op_id: pre_op,
                jj_op_id: dig.jj_op_id,
                jj_commit_id: dig.jj_commit_id,
                rng_seed: u64::from(step),
                posture_after: WorktreePosture::Clean,
                outcome_ok: true,
                deflation_spec_sha16: None,
                visit41_anchor_id: None,
                v41_whitened_max_lag4_cos: None,
                l23_clause_attn_mass: Vec::new(),
                opcode_logits_13: Default::default(),
                anchor_telemetry: None,
            });
        }
        let lines: String = recs
            .iter()
            .map(|r| {
                format!(
                    "{}\n",
                    serde_json::to_string(&serde_json::json!({
                        "episode_id": "ep-bisect",
                        "global_step": r.global_step,
                        "actor_id": r.actor_id,
                        "parent_actor_id": r.parent_actor_id,
                        "turn_id": r.turn_id,
                        "role_stance": r.role_stance,
                        "channel": r.channel,
                        "bank_spans": r.bank_spans,
                        "pre_turn_jj_op_id": r.pre_turn_jj_op_id,
                        "jj_op_id": r.jj_op_id,
                        "jj_commit_id": r.jj_commit_id,
                        "rng_seed": r.rng_seed,
                        "posture_after": r.posture_after,
                        "outcome_ok": r.outcome_ok
                    }))
                    .unwrap()
                )
            })
            .collect();
        std::fs::write(&jl_turns, lines)?;
        archive_local_jj_replay(&repo, &archive_path)?;
        Ok(())
    })
    .expect("setup bisect archive");

    let LabCommands::Trace { action: bisect_act } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "bisect",
        "--dir",
        bisect_dir.to_str().unwrap(),
        "--check-cmd",
        "grep -qx ok val.txt",
    ])
    .unwrap()
    .command
    else {
        panic!("expected Trace");
    };
    let bisect_md = render_trace_subcommand(&bisect_act).expect("run trace bisect");
    assert!(
        bisect_md.contains("| 4 |") && bisect_md.contains("| 1 | 2 | root | 2 |"),
        "expected first failing milestone at step 2, got:\n{bisect_md}"
    );
    assert!(estimate_charter_tokens(&bisect_md) <= MAX_TRACE_CLI_TOKENS);
}

#[test]
fn trace_cli_resolves_and_queries_multiple_jsonl_files_inside_colon_paths() {
    use crate::gym_cmd::{
        build_gym_forensic_packet, FinalizedPatchReceipt, GymVerifierReceipt, GymVerifierVerdict,
    };
    use crate::lab_cli::trace_cli::{render_trace_subcommand, TraceDataSources};
    use portia_exo::scheduler::ActorTurnStreamRecord;
    use portia_exo::{ActorId, ExoChannel, ExoEpistemicState, ExoRoleStance, TurnId, WorktreePosture};

    let tmp = tempfile::tempdir().expect("tempdir");
    // Directory name intentionally embeds ISO-timestamp colons + `ExoPayload:edit` colon syntax (Bug #4):
    let colon_dir = tmp
        .path()
        .join("run_2026-11-24T20:00:00Z_ExoPayload:edit");
    std::fs::create_dir_all(&colon_dir).expect("mkdir colon_dir");

    let rec = ActorTurnStreamRecord {
        global_step: 0,
        actor_id: ActorId::root(),
        parent_actor_id: None,
        turn_id: TurnId(0),
        role_stance: ExoRoleStance::Implementer,
        channel: ExoChannel::Edit,
        bank_spans: Vec::new(),
        pre_turn_jj_op_id: "aa00".to_string(),
        jj_op_id: "bb11".to_string(),
        jj_commit_id: "0123456".to_string(),
        rng_seed: 42,
        posture_after: WorktreePosture::DirtyUnverified,
        outcome_ok: true,
        deflation_spec_sha16: None,
        visit41_anchor_id: None,
        v41_whitened_max_lag4_cos: Some(0.21),
        l23_clause_attn_mass: vec![0.45],
        opcode_logits_13: Default::default(),
        anchor_telemetry: None,
    };
    let stream_line = serde_json::json!({
        "episode_id": "ep-colon-1",
        "global_step": rec.global_step,
        "actor_id": rec.actor_id,
        "parent_actor_id": rec.parent_actor_id,
        "turn_id": rec.turn_id,
        "role_stance": rec.role_stance,
        "channel": rec.channel,
        "bank_spans": rec.bank_spans,
        "pre_turn_jj_op_id": rec.pre_turn_jj_op_id,
        "jj_op_id": rec.jj_op_id,
        "jj_commit_id": rec.jj_commit_id,
        "rng_seed": rec.rng_seed,
        "posture_after": rec.posture_after,
        "outcome_ok": rec.outcome_ok,
    });
    std::fs::write(
        colon_dir.join("turns_stream.jsonl"),
        format!("{}\n", serde_json::to_string(&stream_line).unwrap()),
    )
    .expect("write turns_stream.jsonl");

    let pkt = build_gym_forensic_packet(
        "task:colon:1",
        1,
        ExoEpistemicState::default(),
        FinalizedPatchReceipt {
            task_id: "task:colon:1".to_string(),
            container_id: "cid-colon".to_string(),
            patch_path: colon_dir.join("model.patch"),
            patch_bytes: 16,
            salvaged_via_fallback: false,
            container_removed: true,
            jj_replay_archive_path: None,
            jj_replay_archive_warning: None,
        },
        Some(GymVerifierReceipt {
            task_id: "task:colon:1".to_string(),
            verdict: GymVerifierVerdict::Passed,
            reward: 1.0,
            exit_code: Some(0),
            duration_ms: 12,
            verifier_stdout_tail: String::new(),
            verifier_stderr_tail: String::new(),
        }),
        None,
    );
    std::fs::write(
        colon_dir.join("failures.jsonl"),
        format!("{}\n", serde_json::to_string(&pkt).unwrap()),
    )
    .expect("write failures.jsonl");

    let sources = TraceDataSources::resolve(Some(&colon_dir), None, None)
        .expect("resolve colon_dir trace sources");
    assert_eq!(
        sources.jsonl_files.len(),
        2,
        "both turns_stream.jsonl and failures.jsonl inside colon_dir must be preserved"
    );

    let LabCommands::Trace { action } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "status",
        "--dir",
        colon_dir.to_str().unwrap(),
    ])
    .unwrap()
    .command
    else {
        panic!("expected Trace");
    };
    let status_md = render_trace_subcommand(&action)
        .expect("trace_queries.py must load JSON-encoded Vec<PathBuf> with colons without splitting on `:`");
    assert!(status_md.contains('|'), "expected markdown status table: {status_md}");
}

#[test]
fn nursery_and_gym_command_modes_reject_conflicting_cli_flags_fail_closed() {
    use crate::{
        build_gym_run_config_from_cli, validate_calibration_payload, GymCommandMode,
        NurseryCommandMode, PlaytestCommand, ValidatedCalibrationPayload,
    };
    use portia_core::domain::ResultRowPresence;
    use portia_core::exo::D1ExperimentArm;
    use portia_core::Mode;

    // 1. NurseryCommandMode fail-closed door rejections (Bug #12):
    for bad_args in [
        &[
            "portia-lab",
            "nursery",
            "--playtest-dir",
            "/tmp/pt",
            "--playtest-payload",
            "SELECT 1;",
        ][..],
        &[
            "portia-lab",
            "nursery",
            "--playtest-dir",
            "/tmp/pt",
            "--playtest-mode",
            "read",
        ][..],
        &[
            "portia-lab",
            "nursery",
            "--playtest-payload",
            "SELECT 1;",
        ][..],
        &[
            "portia-lab",
            "nursery",
            "--from-report-json",
            "/tmp/r.json",
            "--playtest-dir",
            "/tmp/pt",
        ][..],
        &["portia-lab", "nursery", "--bank-only"][..],
        &[
            "portia-lab",
            "nursery",
            "--save-bank-json",
            "/tmp/a.json",
            "--load-bank-json",
            "/tmp/b.json",
        ][..],
    ] {
        let cli = LabCli::try_parse_from(bad_args).expect("clap parse");
        assert!(
            NurseryCommandMode::try_from_cli(cli.command).is_err(),
            "expected NurseryCommandMode::try_from_cli to reject conflicting flags: {bad_args:?}"
        );
    }

    // Valid Playtest::Step & Playtest::Init dispatch cleanly:
    let step_cli = LabCli::try_parse_from([
        "portia-lab",
        "nursery",
        "--playtest-dir",
        "/tmp/pt",
        "--playtest-mode",
        "read",
        "--playtest-payload",
        "SELECT 1;",
    ])
    .unwrap();
    assert!(matches!(
        NurseryCommandMode::try_from_cli(step_cli.command).unwrap(),
        NurseryCommandMode::Playtest(PlaytestCommand::Step { .. })
    ));

    // 2. GymCommandMode & WorkerEndpointSpec fail-closed door rejections:
    for bad_gym in [
        &[
            "portia-lab",
            "gym",
            "--import-from-deepswe",
            "/tmp/ds",
            "--patch-eval-spec",
            "/tmp/spec.json",
        ][..],
        &[
            "portia-lab",
            "gym",
            "--manifest-json",
            "/tmp/m.json",
            "--worker-url",
            "http://127.0.0.1:18880",
            "--worker-cmd",
            "python worker.py",
        ][..],
        &[
            "portia-lab",
            "gym",
            "--manifest-json",
            "/tmp/m.json",
            "--arm",
            "bogus-arm",
        ][..],
        &["portia-lab", "gym"][..],
    ] {
        let cli = LabCli::try_parse_from(bad_gym).expect("clap parse");
        let res = build_gym_run_config_from_cli(cli.command).and_then(GymCommandMode::try_from_config);
        assert!(
            res.is_err(),
            "expected GymCommandMode to reject invalid/conflicting flags: {bad_gym:?}"
        );
    }

    let sham_cli = LabCli::try_parse_from([
        "portia-lab",
        "gym",
        "--manifest-json",
        "/tmp/m.json",
        "--arm",
        "sham",
    ])
    .unwrap();
    let sham_cfg = build_gym_run_config_from_cli(sham_cli.command).unwrap();
    assert_eq!(sham_cfg.arm, D1ExperimentArm::Sham);
    assert!(matches!(
        GymCommandMode::try_from_config(sham_cfg).unwrap(),
        GymCommandMode::SuiteSweep(_)
    ));

    // 3. ValidatedCalibrationPayload domain sum type (`0` `Option<bool>` ambiguity, Bug #13):
    assert_eq!(
        validate_calibration_payload(Mode::Result, r#"{"summary":"No matching rows.","rows":[]}"#)
            .unwrap(),
        ValidatedCalibrationPayload::Result(ResultRowPresence::Empty)
    );
    assert_eq!(
        validate_calibration_payload(
            Mode::Result,
            r#"{"summary":"Found 1 matching row.","rows":[{"x":1}]}"#
        )
        .unwrap(),
        ValidatedCalibrationPayload::Result(ResultRowPresence::NonEmpty)
    );
    assert_eq!(
        validate_calibration_payload(Mode::Ask, "Which fiscal quarter should I filter on?").unwrap(),
        ValidatedCalibrationPayload::VoidSql
    );
}

#[test]
fn standalone_and_routed_wsm_publish_identical_command_options() {
    use clap::CommandFactory;
    let lab = LabCli::command();
    let routed = lab.find_subcommand("wsm").expect("wsm router");
    let standalone = portia_wsm::WsmCli::command();
    let surface = |cmd: &clap::Command| cmd.get_subcommands().map(|sub| {
        (sub.get_name().to_owned(), sub.get_arguments().map(|arg| (
            arg.get_id().to_string(), arg.get_long().map(str::to_owned), arg.is_required_set(),
            arg.get_default_values().to_vec(),
        )).collect::<Vec<_>>())
    }).collect::<Vec<_>>();
    assert_eq!(surface(routed), surface(&standalone));
    let command = LabCli::try_parse_from(["portia-lab", "wsm", "cue-falsifier", "--help"]).unwrap_err();
    assert_eq!(command.kind(), clap::error::ErrorKind::DisplayHelp);
}
