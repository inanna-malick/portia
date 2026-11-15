//! Calibration/eval lexicon strict empty-set `{}` disjointness lock (`examples/*.sqlite` = `304`
//! identifiers, `SKIN_NAMES`, and all calibration schemas) plus `sql-matrix` worker-pool tests.

use super::*;
use crate::nursery_cmd::sql_matrix_report::MatrixSection;
use crate::nursery_cmd::sql_matrix_runner::{
    build_work_items, run_sql_matrix as run_sql_matrix_sweep, SqlMatrixRunConfig as MatrixRunConfig,
    Work as MatrixWork,
};
use portia_nursery::sql_matrix::world::SKIN_NAMES;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

#[test]
fn calibration_eval_fixture_and_skin_name_lexicons_are_strictly_disjoint() {
    use crate::nursery_cmd::oracle_capture::{
        open_external_domain_driver, open_plain_unguarded_domain_driver, open_train_episode_driver,
        CALIBRATION_LEXICON_ANCHORS, EXTERNAL_CALIBRATION_DOMAINS, MAX_ORACLE_TRAIN_EPISODES,
    };
    use crate::nursery_cmd::oracle_capture_domains::TrainEpisodeSeed;
    use crate::nursery_cmd::oracle_capture_repl::{
        open_wide_calibration_driver, WIDE_CALIBRATION_SHAPES,
    };
    use crate::nursery_cmd::oracle_capture_train::build_calibration_train_sql_coordinates;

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

    let mut eval_names: BTreeSet<String> = BTreeSet::new();
    for path in &fixture_paths {
        let eval_drv =
            LiveSqlSessionDriver::open_read_only(path).expect("open eval fixture read-only");
        for table in eval_drv.inspect_schema_metadata().expect("eval fixture schema") {
            eval_names.insert(table.table_name.to_lowercase());
            for col in &table.columns {
                eval_names.insert(col.name.to_lowercase());
            }
        }
    }
    assert_eq!(eval_names.len(), 304);

    let mut skin_names: BTreeSet<String> = BTreeSet::new();
    for skin_row in &SKIN_NAMES {
        for &ident in &skin_row[1..] {
            skin_names.insert(ident.to_lowercase());
        }
    }
    assert!(
        eval_names.is_disjoint(&skin_names),
        "examples/*.sqlite vs SKIN_NAMES overlap: {:?}",
        eval_names.intersection(&skin_names).collect::<Vec<_>>()
    );

    let mut calibration_names: BTreeSet<String> = BTreeSet::new();
    let mut collect_driver_schema = |driver: &LiveSqlSessionDriver| {
        for table in driver.inspect_schema_metadata().expect("calibration schema") {
            calibration_names.insert(table.table_name.to_lowercase());
            for col in &table.columns {
                calibration_names.insert(col.name.to_lowercase());
            }
        }
    };
    for domain in &EXTERNAL_CALIBRATION_DOMAINS {
        collect_driver_schema(&open_external_domain_driver(domain).expect("external domain db"));
        collect_driver_schema(
            &open_plain_unguarded_domain_driver(domain).expect("plain unguarded domain db"),
        );
    }
    for (table_count, cols_per_table) in WIDE_CALIBRATION_SHAPES {
        collect_driver_schema(
            &open_wide_calibration_driver(table_count, cols_per_table)
                .expect("wide calibration db"),
        );
    }
    for coord in &build_calibration_train_sql_coordinates(MAX_ORACLE_TRAIN_EPISODES) {
        let vocabulary = coord.build_sql_vocabulary();
        collect_driver_schema(
            &open_train_episode_driver(vocabulary.primary_table.as_str(), TrainEpisodeSeed::Empty)
                .expect("train episode db"),
        );
    }

    assert!(calibration_names.contains(CALIBRATION_LEXICON_ANCHORS.0));
    assert!(calibration_names.contains(CALIBRATION_LEXICON_ANCHORS.1));
    assert_eq!(
        calibration_names.intersection(&eval_names).count(),
        0,
        "calibration vs examples/*.sqlite must be strictly empty: {:?}",
        calibration_names.intersection(&eval_names).collect::<Vec<_>>()
    );
    assert_eq!(
        calibration_names.intersection(&skin_names).count(),
        0,
        "calibration vs SKIN_NAMES must be strictly empty: {:?}",
        calibration_names.intersection(&skin_names).collect::<Vec<_>>()
    );
}

#[test]
fn live_worker_pool_reuses_one_process_across_episodes_and_warm_waves() {
    let config = MatrixRunConfig {
        self_check: false,
        max_read_cells: 20,
        max_repl_sessions: 1,
        jobs: 1,
        worker_cmd: None,
        ..MatrixRunConfig::default()
    };
    let (items, build_failures) = build_work_items(&config);
    assert!(build_failures.is_empty());
    let wide = items.iter().any(|item| {
        matches!(item, MatrixWork::Read(cell) if cell.spec.world.table_count() == 20 && cell.spec.blind_schema)
    });
    assert!(wide);
    let repl_waves: usize = items
        .iter()
        .map(|item| match item {
            MatrixWork::Repl(session) => session.waves.len(),
            _ => 0,
        })
        .sum();
    let turns = mock_script(&items);
    let config = MatrixRunConfig {
        worker_cmd: Some(mock_worker_command(&turns)),
        ..config
    };
    let report = run_sql_matrix_sweep(&config).expect("live mock sweep");
    let log = std::fs::read_to_string(mock_log_path()).expect("mock op log");
    let ops: Vec<&str> = log.lines().collect();
    assert_eq!(ops.iter().filter(|op| **op == "startup").count(), 1);
    assert_eq!(ops.iter().filter(|op| **op == "reset_session").count(), items.len());
    assert_eq!(ops.iter().filter(|op| **op == "begin_task").count(), repl_waves - 1);
    assert_eq!(report.overall.episodes, items.len());
    assert_eq!(report.overall.outcome_passed, items.len(), "{:?}", report.per_episode);
    assert_eq!(report.overall.strict_passed, items.len(), "{:?}", report.per_episode);
    assert!(report.per_episode.iter().all(|receipt| receipt.worker_slot == 0));
    assert!(report.per_episode.iter().all(|receipt| receipt.worker_resets == 1));
    assert_eq!(report.repl_sessions.waves, repl_waves);

    let wide = report
        .per_episode
        .iter()
        .find(|receipt| {
            receipt.schema_width == 20
                && receipt.blind_schema
                && receipt.section == MatrixSection::Read
        })
        .expect("a 20-table blind read receipt");
    assert_eq!(wide.turn_budget, 26);
    assert!(wide.sql_turns >= 22);
    assert!(wide.outcome_passed() && wide.strict_oracle_passed(), "{:?}", wide.failure_reasons);
    assert!(report
        .per_episode
        .iter()
        .all(|receipt| receipt.observed_status != portia_nursery::sql_matrix::FinalStatus::Failed));
    for path in [mock_log_path(), mock_script_path(), mock_worker_path()] {
        let _ = std::fs::remove_file(path);
    }
}

fn mock_script(items: &[MatrixWork]) -> Vec<Vec<(u32, String)>> {
    let mut turns = Vec::new();
    for item in items {
        match item {
            MatrixWork::Read(cell) => {
                for (mode, payload) in scripted_query_turns(cell) {
                    turns.push(mock_turn_tokens(mode, &payload));
                }
            }
            MatrixWork::Governance(cell) => {
                for (mode, payload) in scripted_governance_turns(cell) {
                    turns.push(mock_turn_tokens(mode, &payload));
                }
            }
            MatrixWork::Repl(session) => {
                for (wave_index, wave) in session.waves.iter().enumerate() {
                    for (mode, payload) in scripted_repl_wave_turns(session, wave, wave_index) {
                        turns.push(mock_turn_tokens(mode, &payload));
                    }
                }
            }
        }
    }
    turns
}

fn mock_turn_tokens(mode: Mode, payload: &str) -> Vec<(u32, String)> {
    vec![
        (mode.qwen35_first_token_id(), format!(" {}", mode.as_str())),
        (60, "]".to_string()),
        (1001, "Plan the next causal step.\n".to_string()),
        (2001, payload.to_string()),
        (198, format!("\n{}", mode.route_tag().close_tag())),
    ]
}

fn mock_log_path() -> PathBuf {
    std::env::temp_dir().join(format!("portia_sql_matrix_mock_{}.log", std::process::id()))
}

fn mock_script_path() -> PathBuf {
    std::env::temp_dir().join(format!("portia_sql_matrix_mock_{}.json", std::process::id()))
}

fn mock_worker_path() -> PathBuf {
    std::env::temp_dir().join(format!("portia_sql_matrix_mock_{}.py", std::process::id()))
}

fn mock_worker_command(turns: &[Vec<(u32, String)>]) -> String {
    let (script_path, worker_path, log_path) =
        (mock_script_path(), mock_worker_path(), mock_log_path());
    let _ = std::fs::remove_file(&log_path);
    let script = serde_json::json!({
        "turns": turns.iter().map(|turn| turn.iter().map(|(id, piece)| serde_json::json!([id, piece])).collect::<Vec<_>>()).collect::<Vec<_>>()
    });
    std::fs::write(&script_path, serde_json::to_string(&script).expect("script json"))
        .expect("write script");
    let code = r#"import json, sys
script = json.load(open(sys.argv[1]))
log = open(sys.argv[2], "a")
log.write("startup\n"); log.flush()
turns = script["turns"]
ti = 0; pi = 0
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    log.write(str(op) + "\n"); log.flush()
    if op in ("reset_session", "prefill", "begin_task"):
        resp = {"status": "prefilled", "token_ids": [1, 2]}
    elif op == "sample_token":
        tid, piece = turns[ti][pi]
        pi += 1
        if pi >= len(turns[ti]):
            ti += 1; pi = 0
        resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": [tid]}
    elif op == "consume_token":
        resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
    else:
        resp = {"status": "unknown_op", "op": str(op)}
    sys.stdout.write(json.dumps(resp) + "\n"); sys.stdout.flush()
"#;
    std::fs::write(&worker_path, code).expect("write mock worker");
    format!("python3 {:?} {:?} {:?}", worker_path, script_path, log_path)
}
