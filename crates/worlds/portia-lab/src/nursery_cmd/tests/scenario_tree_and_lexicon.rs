//! Public portfolio identity, independent domains, physical scale, lineage and failure receipts.
use super::*;
use portia_core::domain::BiasedScaleBand;
use portia_nursery::procedural_sql::{
    build_three_act_eval_portfolio, calibration_corpus, BranchTreeConfig, InteractionChannel, ScenarioBranchTree,
};
use portia_sql::session::LiveSqlSessionDriver;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

#[test]
fn tier_selection_scores_only_matching_rooms_and_regrades_with_setup_evidence() {
    use crate::{execute_lab_command, LabCli};
    use clap::Parser;
    use portia_nursery::EvalDifficultyTier;

    let seed = 7;
    let mut bank = build_eval_scenario_bank(Some(NurseryActFilter::Main), None, 1, None,
        seed, 2, 3, 10, false, None, 1, None).unwrap();
    bank.trees.truncate(1);
    let early = build_act_trees_for_filter(NurseryActFilter::Early, seed, false).remove(0);
    assert_ne!(early.episode_index, bank.trees[0].episode_index);
    bank.trees.push(early);
    let main = &bank.trees[0];
    let leaf = main.nodes.iter().find(|node| node.depth() > 0).unwrap();
    let tier = leaf.difficulty_tier(&main.world);
    let config = ProceduralTreeRunConfig {
        self_check: true, difficulty_tiers: vec![tier], loaded_bank: Some(bank.clone()),
        ..Default::default()
    };
    let sweep = run_procedural_nursery_tree_sweep(&config).unwrap();
    let expected: usize = bank.trees.iter().map(|tree| tree.nodes.iter().filter(|node| node.difficulty_tier(&tree.world) == tier).count()).sum();
    assert_eq!(sweep.overall.nodes, expected);
    assert!(expected < bank.trees.iter().map(|tree| tree.nodes.len()).sum::<usize>());
    assert!(sweep.episodes.iter().flat_map(|ep| &ep.nodes).all(|node| node.difficulty_tier == tier));

    let focused = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        only_episode: Some(main.episode_index), only_node: Some(leaf.node_id()), ..config
    }).unwrap();
    assert_eq!(focused.episodes[0].lineage_setup.len(), leaf.depth());
    assert_eq!(focused.episodes[0].nodes[0].node_id, leaf.node_id());
    assert!(!focused.episodes[0].nodes[0].inherited_history.is_empty());
    assert_eq!(focused.overall.nodes, 1);
    let dir = tempfile::tempdir().unwrap();
    let archive = dir.path().join("archive.json");
    let bank_path = dir.path().join("bank.json");
    let out = dir.path().join("eval_regraded.json");
    let md = dir.path().join("eval_regraded.md");
    let mut legacy = serde_json::to_value(&focused).unwrap();
    legacy.as_object_mut().unwrap().remove("by_difficulty_tier");
    legacy["episodes"][0]["nodes"][0].as_object_mut().unwrap().remove("difficulty_tier");
    std::fs::write(&archive, legacy.to_string()).unwrap();
    save_verified_scenario_bank_json(&bank, &bank_path).unwrap();
    let cli = LabCli::try_parse_from(["portia-lab", "nursery", "--from-report-json", archive.to_str().unwrap(),
        "--load-bank-json", bank_path.to_str().unwrap(), "--out-json", out.to_str().unwrap(), "--out-md", md.to_str().unwrap()]).unwrap();
    execute_lab_command(cli.command).unwrap();
    let json = std::fs::read_to_string(out).unwrap();
    let regraded: ProceduralTreeSweepReport = serde_json::from_str(&json).unwrap();
    assert_eq!(regraded.episodes[0].nodes[0].difficulty_tier, tier);
    assert_eq!(regraded.overall, focused.overall);
    assert_eq!(regraded.by_difficulty_tier, focused.by_difficulty_tier);
    for (report, appendix) in [(&focused, focused.render_markdown_appendix()), (&regraded, std::fs::read_to_string(md).unwrap())] {
        let mut markdown = appendix.split_once("By Difficulty Tier (easy / medium / hard / xhard)").unwrap().1;
        let raw = report.to_json_pretty().unwrap();
        let mut buckets = raw.split_once("\"by_difficulty_tier\":").unwrap().1;
        let mut nodes = 0;
        for tier in EvalDifficultyTier::ALL {
            let count = report.by_difficulty_tier[tier.slug()].nodes;
            nodes += count;
            markdown = markdown.split_once(&format!("| {tier} | {count} |" )).unwrap().1;
            buckets = buckets.split_once(&format!("\"{tier}\":")).unwrap().1;
        }
        assert_eq!(nodes, report.overall.nodes);
    }
}

#[test]
fn calibration_train_held_out_eval_and_examples_sqlite_lexicons_are_strictly_disjoint() {
    let examples_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples");
    let mut fixture_paths: Vec<PathBuf> = std::fs::read_dir(&examples_dir)
        .expect("examples/ directory")
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            (path.extension().and_then(|e| e.to_str()) == Some("sqlite")).then_some(path)
        })
        .collect();
    fixture_paths.sort();
    assert_eq!(fixture_paths.len(), 6);

    let mut fixture_names: BTreeSet<String> = BTreeSet::new();
    for path in &fixture_paths {
        let eval_drv =
            LiveSqlSessionDriver::open(
                portia_sql::DbTarget::SqliteFile(path.into()),
                portia_core::SessionWritePolicy::ReadOnly,
            ).expect("open eval fixture read-only");
        for table in eval_drv.inspect_schema_metadata().expect("eval fixture schema") {
            fixture_names.insert(table.table_name.to_lowercase());
            for col in &table.columns {
                fixture_names.insert(col.name.to_lowercase());
            }
        }
    }
    assert_eq!(fixture_names.len(), 304);

    fn names(trees: Vec<ScenarioBranchTree>) -> BTreeSet<String> {
        trees.into_iter().flat_map(|tree| {
            tree.world.identifier_inventory().all_identifiers_lower()
        }).collect()
    }
    let train_names = names(calibration_corpus(None, 12, DEFAULT_ORACLE_CAPTURE_SEED, None));
    let eval_names = names(build_three_act_eval_portfolio(DEFAULT_NURSERY_TREE_SEED, None));

    assert!(
        train_names.is_disjoint(&eval_names),
        "CalibrationTrain vs HeldOutEval overlap: {:?}",
        train_names.intersection(&eval_names).collect::<Vec<_>>()
    );
    assert!(
        train_names.is_disjoint(&fixture_names),
        "CalibrationTrain vs examples/*.sqlite overlap: {:?}",
        train_names.intersection(&fixture_names).collect::<Vec<_>>()
    );
    assert!(
        eval_names.is_disjoint(&fixture_names),
        "HeldOutEval vs examples/*.sqlite overlap: {:?}",
        eval_names.intersection(&fixture_names).collect::<Vec<_>>()
    );
}

#[test]
fn procedural_nursery_self_check_grades_complete_arcs_and_replays_the_requested_lineage() {
    let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        self_check: true,
        episodes: 4,
        branch_factor: 3,
        max_depth: 3,
        jobs: 3,
        ..ProceduralTreeRunConfig::default()
    })
    .expect("procedural nursery --self-check");

    let markdown = report.render_markdown_appendix();
    assert!(markdown.contains("# SQL nursery reference replay") && !markdown.contains("Model Checkpoint"));
    assert!(markdown.contains("Maximum children per parent in source bank** | `1`"));
    assert_eq!(report.total_episodes, 4);
    assert_eq!(report.overall.nodes, 12);
    for episode in &report.episodes {
        assert_eq!(episode.nodes.len(), 3);
        assert!(episode.nodes.iter().skip(1).all(|room| !room.inherited_history.is_empty()));
    }
    assert_eq!(
        report.overall.passed, report.overall.nodes,
        "retained failures: {:?}",
        report.retained_failures
    );
    assert!(report.retained_failures.is_empty());
    assert!(report.by_depth.contains_key(&0));
    assert!(report.by_depth.contains_key(&1));
    assert!(report.by_depth.contains_key(&2));
    assert!(!report.by_schema_trait.is_empty());
    assert!(!report.by_task_kind.is_empty());

    // Fast `--only-episode 2 --only-node <leaf>` surgical replay runs strictly the `<= 3` ancestor chain!
    let leaf_nid = report.episodes[2]
        .nodes
        .iter()
        .find(|n| n.depth == 2)
        .expect("depth-2 leaf node")
        .node_id;
    let single_replay = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        self_check: true,
        only_episode: Some(2),
        only_node: Some(leaf_nid),
        branch_factor: 3,
        max_depth: 3,
        jobs: 2,
        ..ProceduralTreeRunConfig::default()
    })
    .expect("single-node lineage replay");
    assert_eq!(single_replay.total_episodes, 1);
    assert_eq!(single_replay.overall.nodes, 3);
    assert_eq!(single_replay.overall.passed, 3);
    assert_eq!(
        single_replay.episodes[0].nodes.last().unwrap().node_id,
        leaf_nid
    );
}

#[test]
fn failed_branch_nodes_retain_forensic_failure_packets_with_bounded_abort_preview_and_jsonl() {
    let long_loop_text = format!(
        "HEAD_LOOP_START_{}_TAIL_LOOP_END",
        "SELECT_LOOP_".repeat(80)
    );
    let preview = head_tail_preview(&long_loop_text, MAX_ABORT_PREVIEW_CHARS);
    assert!(preview.chars().count() <= MAX_ABORT_PREVIEW_CHARS);
    assert!(preview.starts_with("HEAD_LOOP_START_"));
    assert!(preview.ends_with("_TAIL_LOOP_END"));
    assert!(preview.contains("chars]"));

    let tree = BranchTreeConfig { seed: DEFAULT_NURSERY_TREE_SEED, ..Default::default() }.materialize();
    let primary_tbl = tree.world.all_table_names().remove(0);

    let temp_dir = tempfile::tempdir().expect("tempdir for forensic failure test");
    let jsonl_path = temp_dir.path().join("failures.jsonl");
    let worker_py = temp_dir.path().join("looping_mock_worker.py");
    // Mock worker emits `SHOW TABLES;` on Turn 0, `DESCRIBE "<primary_tbl>";` on Turn 1, then loops
    // tokens without closing `</sql>` on Turn 2 to trigger `SessionRunError::TokenBudgetExceeded`!
    let py_src = format!(
        r#"import json, sys
turn = 0
tok_step = 0
t0 = [(5140, " PRO", [5140]), (11261, "BE", [11261]), (60, "]", [60]), (1001, "Check catalog.\n", [1001, 198]), (2001, "SHOW TABLES;", [2001]), (198, "\n</sql>", [198, 522])]
t1 = [(5140, " PRO", [5140]), (11261, "BE", [11261]), (60, "]", [60]), (1001, "Describe primary.\n", [1001, 198]), (2002, 'DESCRIBE "{primary_tbl}";', [2002]), (198, "\n</sql>", [198, 522])]
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "runtime_metadata":
        resp = {{"status": "runtime_metadata", "provenance": {{"requested_model": "Qwen/Qwen3.5-0.8B-Base", "cartridge_mounted": False}}, "available_banks": []}}
    elif op == "reset_session":
        turn = 0; tok_step = 0
        resp = {{"status": "prefilled", "token_ids": [1]}}
    elif op in ("prefill", "begin_task"):
        resp = {{"status": "prefilled", "token_ids": [tid for batch in req["token_batches"] for tid in batch] if req.get("token_batches") else [1, 2]}}
    elif op == "sample_token":
        phase = req.get("phase")
        if turn == 0:
            tid, piece, tids = t0[tok_step]
            tok_step += 1
            if tok_step >= len(t0):
                turn = 1; tok_step = 0
            resp = {{"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}}
        elif turn == 1:
            tid, piece, tids = t1[tok_step]
            tok_step += 1
            if tok_step >= len(t1):
                turn = 2; tok_step = 0
            resp = {{"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}}
        else:
            if phase == "ModeLabel":
                resp = {{"status": "sampled_token", "token_id": 18104, "token_piece": " READ", "token_ids": [18104]}} if tok_step == 0 else {{"status": "sampled_token", "token_id": 60, "token_piece": "]", "token_ids": [60]}}
                tok_step = 0 if tok_step == 1 else 1
            elif phase == "PlanBody":
                resp = {{"status": "sampled_token", "token_id": 198, "token_piece": "Looping read.\n", "token_ids": [198]}}
            else:
                tok_step += 1
                piece = "SELECT_RUNAWAY_HEAD " if tok_step == 1 else "RUNAWAY_CLAUSE_TOKEN "
                resp = {{"status": "sampled_token", "token_id": 3000, "token_piece": piece, "token_ids": [3000]}}
    elif op == "consume_token":
        resp = {{"status": "consumed_token", "token_ids": [int(req["token_id"])]}}
    else:
        resp = {{"status": "unknown_op", "op": str(op)}}
    sys.stdout.write(json.dumps(resp) + "\n"); sys.stdout.flush()
"#
    );
    std::fs::write(&worker_py, py_src).unwrap();

    let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        cartridge: portia_core::CartridgeRequestSpec::UnpatchedBase,
        self_check: false,
        worker_cmd: Some(format!("python3 {:?}", worker_py)),
        only_episode: Some(0),
        only_node: Some(0),
        branch_factor: 1,
        max_depth: 1,
        jobs: 1,
        failures_jsonl: Some(jsonl_path.clone()),
        ..ProceduralTreeRunConfig::default()
    })
    .expect("run failing scenario node");

    assert_eq!(report.overall.nodes, 1);
    assert_eq!(report.overall.passed, 0);
    assert_eq!(report.retained_failures.len(), 1);

    let pkt = &report.retained_failures[0];
    assert_eq!(pkt.episode_index, 0);
    assert_eq!(pkt.node_id, 0);
    assert!(!pkt.ddl_sql.is_empty());
    assert!(pkt.replay_command.contains("--only-episode 0 --only-node 0"));
    assert_eq!(pkt.turns.len(), 2);
    assert_eq!(pkt.turns[0].action.text(), "SHOW TABLES;");
    let abort = pkt
        .abort_diagnostic
        .as_ref()
        .expect("must capture MidTurnAbortDiagnostic on TokenBudgetExceeded");
    assert!(matches!(
        &abort.abort_kind,
        AbortKind::TokenBudgetExceeded { phase } if !phase.is_empty()
    ), "{abort:?}");
    assert!(
        abort.offending_payload_preview.chars().count() <= MAX_ABORT_PREVIEW_CHARS,
        "preview exceeded 512 chars: {}",
        abort.offending_payload_preview.chars().count()
    );
    assert!(abort
        .offending_payload_preview
        .starts_with("SELECT_RUNAWAY_HEAD"));

    let jsonl_lines: Vec<ForensicFailurePacket> = std::fs::read_to_string(&jsonl_path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(jsonl_lines, report.retained_failures);
}

#[test]
fn operational_scale_bands_change_physical_rows_and_preserve_the_three_turn_reference() {
    for (band, limits) in [
        (BiasedScaleBand::TacticalSweetSpot, 226..=350),
        (BiasedScaleBand::DeepDungeon, 351..=475),
    ] {
        let tree = BranchTreeConfig { scale_band: Some(band), ..Default::default() }.materialize();
        let state = &tree.world.operational().unwrap().state;
        assert!(limits.contains(&state.operational_rows.get()));
        let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
            self_check: true, scale_band: Some(band), episodes: 1, ..Default::default()
        }).unwrap();
        assert_eq!(report.scale_band, Some(band));
        assert_eq!(report.overall.passed, 3);
    }
}

#[test]
fn standard_and_development_worlds_are_disjoint_across_release_seeds() {
    use portia_nursery::procedural_sql::build_development_eval_portfolio_for_channel;

    let mut all_seeds = BTreeSet::new();
    for seed in [0x5EED, 0xCAFE] {
        let standard = build_three_act_eval_portfolio(seed, None);
        let development = build_development_eval_portfolio_for_channel(InteractionChannel::HumanColleague, seed);
        assert_eq!((standard.len(), development.len()), (72, 4));
        let at_depth: Vec<BTreeSet<_>> = (0..3).map(|depth| standard.iter()
            .map(|tree| tree.nodes[depth].difficulty_tier(&tree.world)).collect()).collect();
        assert!(at_depth.iter().all(|tiers| tiers.len() > 1));
        let all_tiers: BTreeSet<_> = at_depth.into_iter().flatten().collect();
        assert_eq!(all_tiers.len(), 4);
        for tree in standard.iter().chain(&development) {
            assert!(all_seeds.insert(tree.world.operational().unwrap().seed));
            assert_eq!(tree.nodes.len(), 3);
            assert_eq!(tree.lineage_to(2).unwrap().len(), 3);
        }
    }
}

#[test]
fn rolling_canaries_keep_whole_families_and_unique_coordinates_even_on_the_same_seed() {
    use crate::nursery_cmd::scenario_tree::CanaryBankSliceSpec;
    let build = |seed, source| build_eval_scenario_bank(Some(NurseryActFilter::Early), None,
        1, None, seed, 1, 3, 3, true, None, 1, source).unwrap();
    let source = build(712, None);
    for seed in [712, 831] {
        let rolled = build(seed, Some(CanaryBankSliceSpec {
            canary_bank: &source, canary_trees: 4, canary_offset: 1,
        }));
        assert_eq!(rolled.trees.len(), source.trees.len());
        let mut families = std::collections::BTreeMap::new();
        let mut seeds = BTreeSet::new();
        let mut episodes = BTreeSet::new();
        let mut carried = 0;
        for tree in &rolled.trees {
            let world = tree.world.operational().unwrap();
            assert!(seeds.insert(world.seed) && episodes.insert(tree.episode_index));
            *families.entry(world.story_arc()).or_insert(0) += 1;
            assert_eq!(tree.nodes.len(), 3);
            if tree.tree_id.contains("_canary_") {
                let original = source.trees.iter().find(|t| t.world.seed() == world.seed).unwrap();
                assert_eq!(original.nodes, tree.nodes);
                assert_eq!(original.world, tree.world);
                carried += 1;
            }
        }
        assert_eq!(carried, 4);
        assert!(families.len() == 6 && families.values().all(|n| *n == 3));
        rolled.content_identity().expect("a rolled release is reproducible and independently scorable");
    }
}
