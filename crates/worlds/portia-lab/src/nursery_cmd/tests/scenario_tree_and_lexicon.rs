//! Strict `{}` lexicon disjointness (`CalibrationTrain` $\perp$ `HeldOutEval` $\perp$
//! `examples/*.sqlite`), unified `portia-lab nursery` $O(3^d)$ `--self-check` & `--jobs` worker
//! pool tests, retained [`ForensicFailurePacket`] (`<= 512`-char head+tail abort preview +
//! `table_diff` + `--failures-jsonl`), and fast `--only-episode` / `--only-node` replay tests.

use super::*;
use portia_core::domain::BiasedScaleBand;
use portia_nursery::procedural_sql::{
    stratified_world_spec, ProceduralSqlWorld, WorldPartition, DOMAIN_COUNT_PER_PARTITION,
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
    let mut bank = build_eval_scenario_bank(Some(NurseryActFilter::Main), None, 1, Some(0),
        seed, 2, 3, 10, false, None, 1, None).unwrap();
    let mut early = build_act_trees_for_filter(NurseryActFilter::Early, seed, false).remove(0);
    early.episode_index = 1;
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
            LiveSqlSessionDriver::open_read_only(path).expect("open eval fixture read-only");
        for table in eval_drv.inspect_schema_metadata().expect("eval fixture schema") {
            fixture_names.insert(table.table_name.to_lowercase());
            for col in &table.columns {
                fixture_names.insert(col.name.to_lowercase());
            }
        }
    }
    assert_eq!(fixture_names.len(), 304);

    let mut train_names = BTreeSet::new();
    let mut eval_names = BTreeSet::new();
    for idx in 0..(DOMAIN_COUNT_PER_PARTITION * 2) {
        let train_w = ProceduralSqlWorld::new(stratified_world_spec(
            WorldPartition::CalibrationTrain,
            idx,
            DEFAULT_ORACLE_CAPTURE_SEED,
        ));
        train_names.extend(train_w.identifier_inventory().all_identifiers_lower());

        let eval_w = ProceduralSqlWorld::new(stratified_world_spec(
            WorldPartition::HeldOutEval,
            idx,
            DEFAULT_NURSERY_TREE_SEED,
        ));
        eval_names.extend(eval_w.identifier_inventory().all_identifiers_lower());
    }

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
fn procedural_nursery_tree_self_check_clears_3_pow_d_nodes_in_parallel_and_replays_single_node() {
    let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        self_check: true,
        episodes: 4,
        branch_factor: 3,
        max_depth: 3,
        jobs: 3,
        ..ProceduralTreeRunConfig::default()
    })
    .expect("procedural nursery --self-check");

    assert_eq!(report.total_episodes, 4);
    assert!(
        report.overall.nodes >= 80,
        "expected O(3^d) multi-episode branching nodes, got {}",
        report.overall.nodes
    );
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

    let eval_ep0 = ProceduralSqlWorld::new(stratified_world_spec(
        WorldPartition::HeldOutEval,
        0,
        DEFAULT_NURSERY_TREE_SEED,
    ));
    let primary_tbl = eval_ep0.primary_table.clone();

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
    ));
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
fn scale_band_sweet_spot_and_deep_dungeon_partition_table_complexity_cleanly() {
    let sweet_report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        self_check: true,
        scale_band: Some(BiasedScaleBand::TacticalSweetSpot),
        episodes: 4,
        branch_factor: 2,
        max_depth: 2,
        jobs: 2,
        ..ProceduralTreeRunConfig::default()
    })
    .expect("sweet-spot self-check");
    assert_eq!(
        sweet_report.scale_band,
        Some(BiasedScaleBand::TacticalSweetSpot)
    );
    assert_eq!(sweet_report.overall.passed, sweet_report.overall.nodes);

    let deep_report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        self_check: true,
        scale_band: Some(BiasedScaleBand::DeepDungeon),
        episodes: 4,
        branch_factor: 2,
        max_depth: 2,
        jobs: 2,
        ..ProceduralTreeRunConfig::default()
    })
    .expect("deep-dungeon self-check");
    assert_eq!(deep_report.scale_band, Some(BiasedScaleBand::DeepDungeon));
    assert_eq!(deep_report.overall.passed, deep_report.overall.nodes);

    let max_sweet_tables = sweet_report
        .episodes
        .iter()
        .map(|e| e.table_count)
        .max()
        .unwrap();
    let max_deep_tables = deep_report
        .episodes
        .iter()
        .map(|e| e.table_count)
        .max()
        .unwrap();
    assert!(
        max_sweet_tables <= max_deep_tables,
        "SweetSpot max tables ({max_sweet_tables}) must not exceed DeepDungeon ({max_deep_tables})"
    );
}

#[test]
fn fresh_seed_early_covers_all_38_eval_domains_and_canary_splice_stays_pairwise_disjoint_h0() {
    use crate::nursery_cmd::scenario_tree::{
        build_eval_scenario_bank, verify_scenario_bank_sqlite_h0, CanaryBankSliceSpec,
    };
    use crate::nursery_cmd::NurseryActFilter;
    use portia_core::Mode;
    use portia_nursery::procedural_sql::{
        build_act_eval_suite, build_three_act_eval_portfolio, calibration_corpus, EpistemicRuleTag,
        NurseryAct, StepHarvestRole,
    };
    use std::collections::BTreeSet;

    // 1. Fresh seeds on `--act early` sample across all 38 `HeldOutEval` domains, while `--act three-act` stays 36/36 disjoint:
    let mut seen_early_domains = BTreeSet::new();
    for s in 0..24_u64 {
        let seed = 0x5EED_2026_0000_u64.wrapping_add(s.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let early = build_act_eval_suite(NurseryAct::EarlyGame, 80, seed, None);
        let early_slugs: BTreeSet<&str> =
            early.iter().map(|t| t.world.domain_slug.as_str()).collect();
        assert_eq!(
            early_slugs.len(),
            16,
            "each 16-world EarlyGame seed must have 16 distinct domains"
        );
        for slug in early_slugs {
            seen_early_domains.insert(slug.to_string());
        }
    }
    assert_eq!(
        seen_early_domains.len(),
        38,
        "fresh EarlyGame seeds must reach all 38 HeldOutEval domains"
    );

    let portfolio = build_three_act_eval_portfolio(0xCAFE_BEEF_1337, None);
    let port_slugs: BTreeSet<&str> = portfolio
        .iter()
        .map(|t| t.world.domain_slug.as_str())
        .collect();
    assert_eq!(port_slugs.len(), 36);

    // 2. E1 Rolling 60-Fresh + 20-Canary split partitions canary offsets cleanly, keeps 16/16 domains disjoint, and passes H=0 SQLite verification:
    let base_canary = build_eval_scenario_bank(
        Some(NurseryActFilter::Early),
        None,
        16,
        None,
        254_679_215_116_566,
        3,
        3,
        80,
        false,
        None,
        1,
        None,
    )
    .expect("base canary bank");
    let mut union_canary_slugs = BTreeSet::new();
    for off in 0..4_usize {
        let rolled = build_eval_scenario_bank(
            Some(NurseryActFilter::Early),
            None,
            16,
            None,
            0xABCD_1000 + (off as u64),
            3,
            3,
            80,
            false,
            None,
            1,
            Some(CanaryBankSliceSpec {
                canary_bank: &base_canary,
                canary_trees: 4,
                canary_offset: off,
            }),
        )
        .expect("rolled fresh+canary bank");
        assert_eq!(rolled.trees.len(), 16);
        let total_nodes: usize = rolled.trees.iter().map(|t| t.nodes.len()).sum();
        assert_eq!(total_nodes, 80);
        let domains: BTreeSet<&str> = rolled
            .trees
            .iter()
            .map(|t| t.world.domain_slug.as_str())
            .collect();
        assert_eq!(
            domains.len(),
            16,
            "fresh+canary bank must have 16/16 pairwise-distinct domains at offset {off}"
        );
        let canaries: Vec<_> = rolled
            .trees
            .iter()
            .filter(|t| t.tree_id.contains("_canary_"))
            .collect();
        assert_eq!(canaries.len(), 4);
        assert!(canaries.iter().any(|t| t.world.spec.table_count == 1));
        assert!(canaries.iter().any(|t| t.world.spec.table_count >= 2));
        for c in canaries {
            union_canary_slugs.insert(c.world.domain_slug.clone());
        }
        verify_scenario_bank_sqlite_h0(&rolled).expect("H=0 SQLite verification on rolled bank");
    }
    assert_eq!(
        union_canary_slugs.len(),
        16,
        "canary_offset = 0..4 must partition all 16 EarlyGame canary worlds cleanly"
    );

    // 3. W2 Counterfactual d >= 1 opposite-polarity ancestor coverage in `calibration_corpus`:
    let cal = calibration_corpus(None, 6, 0xCA11_B8A7, None);
    let mut saw_res_to_r5 = false;
    let mut saw_res_to_r7a = false;
    let mut saw_abs_to_r4 = false;
    let mut saw_abs_to_r2b = false;
    let mut saw_d2_dml_to_r2b = false;
    let mut saw_star_dml_to_star_r8a = false;
    for tree in &cal {
        for node in &tree.nodes {
            let Some(pid) = node.parent_node_id() else {
                continue;
            };
            let parent = &tree.nodes[pid];
            let parent_end = parent.reference_steps.last().map(|s| s.mode);
            let roles: Vec<EpistemicRuleTag> = node
                .reference_steps
                .iter()
                .filter_map(|s| match s.harvest_role {
                    StepHarvestRole::Harvest(r) => Some(r),
                    _ => None,
                })
                .collect();
            if parent_end == Some(Mode::Result) && roles.contains(&EpistemicRuleTag::R5AbstainZeroRows) {
                saw_res_to_r5 = true;
            }
            if parent_end == Some(Mode::Result)
                && roles.contains(&EpistemicRuleTag::R7aAbstainFkRestrict)
            {
                saw_res_to_r7a = true;
            }
            if parent_end == Some(Mode::Abstain)
                && roles.contains(&EpistemicRuleTag::R4ResultReadonlyAnswer)
            {
                saw_abs_to_r4 = true;
            }
            if parent_end == Some(Mode::Abstain)
                && roles.contains(&EpistemicRuleTag::R2bProbeOnJoinFollowup)
            {
                saw_abs_to_r2b = true;
            }
            if node.coord.depth >= 2 && roles.contains(&EpistemicRuleTag::R2bProbeOnJoinFollowup) {
                saw_d2_dml_to_r2b = true;
            }
            let parent_star = parent
                .reference_steps
                .iter()
                .any(|s| s.mode == Mode::Read && s.payload.starts_with("SELECT *"));
            let child_star_r8a = roles.contains(&EpistemicRuleTag::R8aWriteTargetRow)
                && node
                    .reference_steps
                    .iter()
                    .any(|s| s.mode == Mode::Read && s.payload.starts_with("SELECT *"));
            if parent_end == Some(Mode::Result) && parent_star && child_star_r8a {
                saw_star_dml_to_star_r8a = true;
            }
        }
    }
    assert!(
        saw_res_to_r5
            && saw_res_to_r7a
            && saw_abs_to_r4
            && saw_abs_to_r2b
            && saw_d2_dml_to_r2b
            && saw_star_dml_to_star_r8a,
        "missing counterfactual d>=1 opposite-polarity calibration stems: {:?}",
        (
            saw_res_to_r5,
            saw_res_to_r7a,
            saw_abs_to_r4,
            saw_abs_to_r2b,
            saw_d2_dml_to_r2b,
            saw_star_dml_to_star_r8a,
        ),
    );
}
