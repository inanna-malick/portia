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
fn calibration_train_held_out_eval_and_examples_sqlite_lexicons_are_strictly_disjoint() {
    let examples_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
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
    if op == "reset_session":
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
