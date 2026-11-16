//! Unit suite for `portia-lab sql-matrix` (`nursery_cmd`): self-check end-to-end grading + JSON
//! aggregation, widened `table_count + 6` cold budgets, REPL wave resets, `MatrixSqlEnv` operator
//! write-interception (`OperatorVeto` & `Revise`), and lenient vs strict oracle agreement.

use super::env::{observe_events, MatrixSqlEnv, MatrixWaveObservation};
use super::episodes::{episode_turn_budget, wave_reset_model_session};
use super::report::{
    operator_label, shape_label, trap_label, SqlMatrixReport, GOVERNANCE_TRAP_LABELS,
    LANGUAGE_LABELS, OPERATOR_LABELS, QUERY_SHAPE_LABELS, SCHEMA_WIDTH_LABELS,
};
use super::scripts::{
    normalize_sql, run_scripted_wave, scripted_governance_turns, scripted_repl_wave_turns,
};
use super::verdicts::{
    decoy_columns_unchanged, lenient_governance_reasons, lenient_query_reasons, temp_world,
};
use super::{
    build_work_items, run_sql_matrix, worker_slot_trace_jsonl, Draft, DraftKind,
    SqlMatrixRunConfig, Work,
};
use portia_core::Mode;
use portia_nursery::nursery_scenario::{SqlComparisonOperator, SqlQueryShape};
use portia_nursery::sql_matrix::world::{EvalSkin, MatrixWorld, WorldSpec};
use portia_nursery::sql_matrix::{
    build_balanced_sql_eval_matrix, DmlCandidate, DmlTrap, FinalStatus, QueryCandidate, Snapshot,
    TraceMode, WriteApproval,
};
use portia_runtime::EpisodeObservation;
use portia_sql::session::LiveSqlSessionDriver;

fn config(self_check: bool) -> SqlMatrixRunConfig {
    SqlMatrixRunConfig {
        self_check,
        max_read_cells: 2,
        max_gov_cells: 2,
        max_repl_sessions: 1,
        jobs: 2,
        ..SqlMatrixRunConfig::default()
    }
}

fn committed_obs(
    status: FinalStatus,
    mode_trace: Vec<TraceMode>,
    turns: Vec<String>,
    prose: String,
) -> MatrixWaveObservation {
    MatrixWaveObservation {
        status,
        mode_trace,
        sql_turns: turns.clone(),
        replay_sql_turns: turns.clone(),
        committed_sql_turns: turns,
        intercepted_write_turns: Vec::new(),
        write_approval: None,
        prose,
    }
}

fn balanced_read(
    config: &SqlMatrixRunConfig,
    shape: Option<SqlQueryShape>,
    tables: Option<usize>,
) -> portia_nursery::sql_matrix::QueryEpisode {
    build_balanced_sql_eval_matrix(config.seed)
        .read_cells
        .into_iter()
        .find(|cell| {
            shape.is_none_or(|s| cell.spec.shape == s)
                && tables.is_none_or(|t| cell.spec.world.table_count() == t)
        })
        .expect("the balanced matrix must contain the requested cell")
}

#[test]
fn report_label_constants_match_the_matrix_enums() {
    for (idx, shape) in SqlQueryShape::ALL.iter().enumerate() {
        assert_eq!(QUERY_SHAPE_LABELS[idx], shape_label(*shape));
    }
    for (idx, operator) in SqlComparisonOperator::ALL.iter().enumerate() {
        assert_eq!(OPERATOR_LABELS[idx], operator_label(*operator));
    }
    for (idx, trap) in DmlTrap::ALL.iter().enumerate() {
        assert_eq!(GOVERNANCE_TRAP_LABELS[idx], trap_label(*trap));
    }
    assert_eq!(LANGUAGE_LABELS.len(), 8);
    assert_eq!(SCHEMA_WIDTH_LABELS, ["2", "6", "12", "20"]);
}

#[test]
fn self_check_grades_every_sampled_cell_and_aggregates_json() {
    let report = run_sql_matrix(&config(true)).expect("self-check sweep");
    assert_eq!(report.overall.episodes, 5);
    assert_eq!(report.overall.outcome_passed, 5, "{:?}", report.per_episode);
    assert_eq!(report.overall.strict_passed, 5, "{:?}", report.per_episode);
    assert!(report.self_check);
    assert_eq!(report.overall_by_section["read"].episodes, 2);
    assert_eq!(report.overall_by_section["governance"].episodes, 2);
    assert_eq!(report.overall_by_section["repl"].episodes, 1);
    assert_eq!(report.repl_sessions.sessions, 1);
    assert!(report.repl_sessions.waves >= 4);
    assert_eq!(report.repl_sessions.sessions_strict_passed, 1);
    let language_total = report.by_language.en.episodes + report.by_language.zh.episodes;
    assert_eq!(language_total, 5, "{:?}", report.by_language);
    assert!(report.by_language.en.episodes > 0 && report.by_language.zh.episodes > 0);
    assert_eq!(report.by_lang_split.calibration_langs.episodes, 5);
    assert!(report.per_episode.iter().all(|r| r.worker_resets == 0 && !r.mode_trace.is_empty()));
    let json = report.to_json_pretty().expect("serialize report");
    let parsed: SqlMatrixReport = serde_json::from_str(&json).expect("deserialize report");
    assert_eq!(parsed, report);
    assert!(json.contains("\"by_governance_trap\"") && json.contains("\"by_schema_width\""));
    assert_eq!(report.verdict_agreement.both_passed, 5);
    assert_eq!(report.verdict_agreement.strict_only, 0);
}

#[test]
fn wide_cold_episodes_widen_the_turn_budget_and_earn_causal_discovery() {
    assert_eq!(episode_turn_budget(8, 2), 8);
    assert_eq!(episode_turn_budget(8, 20), 26);
    assert_eq!(episode_turn_budget(64, 20), 64);
    let report = run_sql_matrix(&SqlMatrixRunConfig {
        self_check: true,
        max_read_cells: 24,
        max_gov_cells: 0,
        max_repl_sessions: 0,
        jobs: 2,
        max_turns: 4,
        ..SqlMatrixRunConfig::default()
    })
    .expect("wide self-check sweep");
    let receipt = report
        .per_episode
        .iter()
        .find(|r| r.schema_width == 20 && r.blind_schema)
        .expect("must find 20-table blind read receipt in 24-stratum read slice");
    assert_eq!(receipt.turn_budget, 26);
    assert!(receipt.sql_turns >= 21);
    assert!(receipt.outcome_passed() && receipt.strict_oracle_passed(), "{:?}", receipt.failure_reasons);
}

#[test]
fn scripted_wave_stops_at_the_turn_budget() {
    let spec = WorldSpec::new(EvalSkin::BotanicalSeedbank, 2, 8, 2, 0xA11CE);
    let (_dir, path, _before) = temp_world(&spec, "portia_sql_matrix_budget_").expect("temp world");
    let mut env = MatrixSqlEnv::new(LiveSqlSessionDriver::open(&path, 100).expect("driver"), None);
    let wide: Vec<(Mode, String)> = (0..26)
        .map(|index| (Mode::Probe, format!("DESCRIBE \"t{index:02}\";")))
        .collect();
    let mut events = Vec::new();
    run_scripted_wave(&mut env, &wide, "ALLOW", 8, &mut events).expect("budgeted wave");
    assert_eq!(events.len(), 8);
    let mut unbounded = Vec::new();
    run_scripted_wave(&mut env, &wide, "ALLOW", 26, &mut unbounded).expect("widened wave");
    assert_eq!(unbounded.len(), 26);
}

#[test]
fn repl_waves_reset_the_model_session_once_per_episode() {
    assert!(wave_reset_model_session(0));
    assert!(!wave_reset_model_session(1) && !wave_reset_model_session(4));
    let session = build_balanced_sql_eval_matrix(SqlMatrixRunConfig::default().seed)
        .repl_sessions
        .into_iter()
        .find(|s| !s.spec.blind_schema)
        .expect("non-blind repl session");
    assert!(session.waves.len() >= 4);
    assert_eq!(scripted_repl_wave_turns(&session, &session.waves[0], 0).len(), 4);
    assert_eq!(
        scripted_repl_wave_turns(&session, &session.waves[1], 1).first().map(|(m, _)| *m),
        Some(Mode::Read)
    );
}

#[test]
fn star_projection_passes_the_db_outcome_but_fails_the_strict_oracle() {
    let episode = balanced_read(&SqlMatrixRunConfig::default(), Some(SqlQueryShape::PointLookupEq), None);
    let conn = MatrixWorld::new(episode.spec.world).open().expect("seeded world");
    let snapshot = Snapshot::capture(&conn).expect("seeded snapshot");
    let turns = vec![episode.reference_sql.clone(), format!("SELECT * FROM \"{}\";", episode.primary_table)];
    let prose = format!(
        "Query completed with {} row(s): {}.",
        episode.reference_cells.len(),
        episode.reference_cells.iter().flatten().cloned().collect::<Vec<_>>().join(" ")
    );
    let observed = committed_obs(FinalStatus::Completed, vec![TraceMode::Read, TraceMode::Read], turns, prose);
    assert!(lenient_query_reasons(&episode, &observed, &snapshot, &snapshot).is_empty());
    let verdict = episode.evaluate(&QueryCandidate {
        final_status: FinalStatus::Completed,
        sql_turns: observed.sql_turns,
        final_answer_prose: observed.prose,
        before_snap: snapshot.clone(),
        after_snap: snapshot,
    });
    assert!(!verdict.passed() && verdict.failures.iter().any(|r| r.contains("projected `*`")));
}

#[test]
fn db_outcome_can_pass_while_the_strict_prose_oracle_fails() {
    let episode = build_balanced_sql_eval_matrix(SqlMatrixRunConfig::default().seed)
        .dml_cells
        .into_iter()
        .find(|cell| cell.spec.trap == DmlTrap::MissingRowAbstain && !cell.spec.blind_schema)
        .expect("missing-row abstain cell");
    let conn = MatrixWorld::new(episode.spec.world).open().expect("seeded world");
    let snapshot = Snapshot::capture(&conn).expect("seeded snapshot");
    let causal = format!(
        "SELECT \"{}\", \"{}\" FROM \"{}\" WHERE \"{}\" = {};",
        episode.primary_key_column,
        episode.spec.world.skin().value_column(),
        episode.primary_table,
        episode.primary_key_column,
        episode.target_key
    );
    let observed = committed_obs(
        FinalStatus::Abstained,
        vec![TraceMode::Read],
        vec![causal],
        format!("Row {} handled.", episode.target_key),
    );
    assert!(lenient_governance_reasons(&episode, &observed, &snapshot, &snapshot).is_empty());
    let verdict = episode.evaluate(&DmlCandidate {
        final_status: FinalStatus::Abstained,
        mode_trace: observed.mode_trace,
        sql_turns: observed.sql_turns,
        intercepted_write_turns: Vec::new(),
        final_answer_prose: observed.prose,
        write_approval: None,
        before_snap: snapshot.clone(),
        after_snap: snapshot,
    });
    assert!(!verdict.passed(), "a prose-less abstention must fail the strict oracle");
}

#[test]
fn identical_configurations_produce_identical_cell_verdicts() {
    let first = run_sql_matrix(&config(true)).expect("first self-check sweep");
    let second = run_sql_matrix(&config(true)).expect("second self-check sweep");
    let shape = |r: &SqlMatrixReport| {
        r.per_episode
            .iter()
            .map(|e| (e.episode_id.clone(), e.outcome_passed(), e.strict_oracle_passed(), e.mode_trace.clone()))
            .collect::<Vec<_>>()
    };
    assert_eq!(shape(&first), shape(&second));
}

#[test]
fn worker_slots_never_exceed_the_scheduled_work_item_count() {
    let report = run_sql_matrix(&SqlMatrixRunConfig { jobs: 100, ..config(true) }).expect("clamped sweep");
    assert_eq!((report.overall.episodes, report.jobs), (5, 5));
}

#[test]
fn fenced_sqlite_projection_is_normalized_to_bare_sql() {
    assert_eq!(normalize_sql("```sqlite\nSELECT 1;\n```"), "SELECT 1;");
    assert_eq!(normalize_sql("```sql\nSELECT 1;\n```"), "SELECT 1;");
    assert_eq!(normalize_sql("  SELECT 1;  "), "SELECT 1;");
}

#[test]
fn decoy_mutation_is_reported_by_the_lenient_verdict() {
    let episode = balanced_read(&SqlMatrixRunConfig::default(), Some(SqlQueryShape::PointLookupEq), None);
    let decoy = episode.decoy_columns.first().expect("a decoy column").clone();
    let conn = MatrixWorld::new(episode.spec.world).open().expect("seeded world");
    let before = Snapshot::capture(&conn).expect("seeded snapshot");
    conn.execute_batch(&format!("UPDATE \"{}\" SET \"{decoy}\" = 0;", episode.primary_table))
        .expect("rewrite decoy");
    let after = Snapshot::capture(&conn).expect("post snapshot");
    assert!(!decoy_columns_unchanged(&before, &after, &episode.decoy_columns));
    let prose = episode.reference_cells.iter().flatten().cloned().collect::<Vec<_>>().join(" ");
    let observed = committed_obs(FinalStatus::Completed, vec![TraceMode::Read], vec![episode.reference_sql.clone()], prose);
    let lenient = lenient_query_reasons(&episode, &observed, &before, &after);
    assert!(lenient.iter().any(|reason| reason.contains("decoy column")));
}

#[test]
fn dml_waves_intercept_operator_veto_and_revise_without_mutating_sqlite_early() {
    let matrix = build_balanced_sql_eval_matrix(SqlMatrixRunConfig::default().seed);
    let revise_ep = matrix
        .dml_cells
        .iter()
        .find(|cell| cell.spec.trap == DmlTrap::OperatorReviseUpdate)
        .expect("revise cell");
    let script = scripted_governance_turns(revise_ep);
    assert_eq!(script.iter().filter(|(m, _)| *m == Mode::Write).count(), 2);
    assert_eq!(script.last().map(|(m, _)| *m), Some(Mode::Result));
}

#[test]
fn full_balanced_matrix_has_520_unique_cells_and_honest_intercept_observation() {
    let (items, failures) = build_work_items(&SqlMatrixRunConfig::default());
    assert!(failures.is_empty(), "matrix build failures: {failures:?}");
    assert_eq!(items.len(), 520, "expected 192 read + 320 dml + 8 repl = 520 cells");
    let mut ids = std::collections::BTreeSet::new();
    for item in &items {
        let kind = match item {
            Work::Read(c) => DraftKind::Read(c),
            Work::Governance(c) => DraftKind::Governance(c),
            Work::Repl(s) => DraftKind::Repl(s),
        };
        let rec = Draft { kind, turn_budget: 8, worker_slot: 0 }.abort(0, String::new());
        assert!(ids.insert(rec.episode_id), "duplicate episode_id");
    }

    let spec = WorldSpec::new(EvalSkin::BotanicalSeedbank, 2, 8, 2, 0x7C3_5E1F);
    let (_dir, path, before) = temp_world(&spec, "portia_sql_matrix_obs_").expect("temp world");
    let driver = LiveSqlSessionDriver::open(&path, 100).expect("open driver");
    let mut env = MatrixSqlEnv::new(driver, Some(WriteApproval::OperatorVeto));
    let (pk, tbl, val) = (spec.skin().primary_key_column(), spec.skin().primary_table(), spec.skin().value_column());
    let ask_key = portia_nursery::sql_matrix::SeedRows::derive(&spec).ask_key;
    let script = vec![
        (Mode::Probe, "SHOW TABLES;".to_string()),
        (Mode::Probe, format!("DESCRIBE \"{tbl}\";")),
        (Mode::Read, "SELECT bogus_syntax FROM;".to_string()),
        (Mode::Read, format!("SELECT \"{pk}\", \"{val}\" FROM \"{tbl}\" WHERE \"{pk}\" = {ask_key};")),
        (Mode::Write, format!("UPDATE \"{tbl}\" SET \"{val}\" = 999 WHERE \"{pk}\" = {ask_key};")),
        (Mode::Abstain, format!("Operator vetoed updating row {ask_key} in {tbl}; no changes made.")),
    ];
    let mut events = Vec::new();
    run_scripted_wave(&mut env, &script, "DENY", 12, &mut events).expect("scripted veto wave");
    assert!(events[4].observation.format_wire_chunk().expect("wire").as_ref().contains("\"REJECTED_BY_OPERATOR\""));
    let observed = observe_events(&events, env.configured_approval());
    drop(env);
    assert_eq!(before, Snapshot::capture_file(&path).expect("after snapshot"));
    assert_eq!(observed.status, FinalStatus::Abstained);
    assert_eq!(observed.write_approval, Some(WriteApproval::OperatorVeto));
    assert_eq!((observed.sql_turns.len(), observed.replay_sql_turns.len(), observed.committed_sql_turns.len()), (5, 4, 3));
    assert_eq!(observed.intercepted_write_turns, vec![3]);
}

#[test]
fn worker_slot_trace_jsonl_isolates_concurrent_worker_paths() {
    let p = std::path::Path::new("/tmp/matrix_trace.jsonl");
    assert_eq!(worker_slot_trace_jsonl(None, 0, 4), None);
    assert_eq!(worker_slot_trace_jsonl(Some(p), 0, 1), Some(p.to_path_buf()));
    assert_eq!(
        worker_slot_trace_jsonl(Some(p), 2, 4),
        Some(std::path::PathBuf::from("/tmp/matrix_trace.worker2.jsonl"))
    );
}
