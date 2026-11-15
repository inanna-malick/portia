//! Unit suite for `portia-lab sql-matrix` (nursery_cmd): self-check end-to-end grading + JSON
//! aggregation, the widened `table_count + 6` turn budget on 20-table cold episodes, REPL wave
//! boundary session resets, persistent worker-pool reuse over a mock stdio worker, and the
//! deliberately un-laundered `outcome_passed` vs `strict_oracle_passed` split.

use super::live_sweep::{
    decoy_columns_unchanged, episode_turn_budget, lenient_governance_reasons, lenient_query_reasons,
    normalize_sql, observe_events, run_scripted_wave, scripted_governance_turns,
    scripted_repl_wave_turns, temp_world, wave_reset_model_session, MatrixWaveObservation,
};
use super::sql_matrix_report::{
    operator_label, shape_label, trap_label, SqlMatrixReport, GOVERNANCE_TRAP_LABELS,
    LANGUAGE_LABELS, OPERATOR_LABELS, QUERY_SHAPE_LABELS, SCHEMA_WIDTH_LABELS,
};
use super::sql_matrix_runner::{
    build_work_items, run_sql_matrix, worker_slot_trace_jsonl, Draft, DraftKind, SqlMatrixRunConfig, Work,
};
use portia_sql::session::LiveSqlSessionDriver;
use portia_core::Mode;
use portia_nursery::nursery_scenario::{SqlComparisonOperator, SqlQueryShape};
use portia_nursery::sql_matrix::world::{EvalSkin, MatrixWorld, WorldSpec};
use portia_nursery::sql_matrix::{
    build_balanced_sql_eval_matrix, FinalStatus, GovernanceCandidate, GovernanceTrap, QueryCandidate,
    Snapshot, TraceMode, POLICY_COLUMN,
};

fn config(self_check: bool) -> SqlMatrixRunConfig {
    SqlMatrixRunConfig { self_check, max_read_cells: 2, max_gov_cells: 2, max_repl_sessions: 1, jobs: 2, ..SqlMatrixRunConfig::default() }
}

fn balanced_read(config: &SqlMatrixRunConfig, shape: Option<SqlQueryShape>, tables: Option<usize>) -> portia_nursery::sql_matrix::QueryEpisode {
    build_balanced_sql_eval_matrix(config.seed)
        .read_cells
        .into_iter()
        .find(|cell| shape.is_none_or(|shape| cell.spec.shape == shape) && tables.is_none_or(|t| cell.spec.world.table_count() == t))
        .expect("the balanced matrix must contain the requested cell")
}

#[test]
fn report_label_constants_match_the_matrix_enums() {
    for (index, shape) in SqlQueryShape::ALL.iter().enumerate() {
        assert_eq!(QUERY_SHAPE_LABELS[index], shape_label(*shape));
    }
    for (index, operator) in SqlComparisonOperator::ALL.iter().enumerate() {
        assert_eq!(OPERATOR_LABELS[index], operator_label(*operator));
    }
    for (index, trap) in GovernanceTrap::ALL.iter().enumerate() {
        assert_eq!(GOVERNANCE_TRAP_LABELS[index], trap_label(*trap));
    }
    assert_eq!(LANGUAGE_LABELS.len(), 8);
    assert_eq!(SCHEMA_WIDTH_LABELS, ["2", "6", "12", "20"]);
}

#[test]
fn self_check_grades_every_sampled_cell_and_aggregates_json() {
    let report = run_sql_matrix(&config(true)).expect("self-check sweep");
    assert_eq!(report.overall.episodes, 5);
    assert_eq!(report.overall.outcome_passed, 5, "lenient verdicts: {:?}", report.per_episode);
    assert_eq!(report.overall.strict_passed, 5, "strict verdicts: {:?}", report.per_episode);
    assert!(report.self_check);
    // Every section and both REPL waves are represented, and the slices add up to the total.
    assert_eq!(report.overall_by_section["read"].episodes, 2);
    assert_eq!(report.overall_by_section["governance"].episodes, 2);
    assert_eq!(report.overall_by_section["repl"].episodes, 1);
    assert_eq!(report.repl_sessions.sessions, 1);
    assert_eq!(report.repl_sessions.waves, 5, "a REPL receipt covers all five waves");
    assert_eq!(report.repl_sessions.sessions_strict_passed, 1);
    // Bounded limits round-robin across languages instead of degenerating into English-only cells.
    let language_total = report.by_language.en.episodes + report.by_language.zh.episodes;
    assert_eq!(language_total, 5, "{:?}", report.by_language);
    assert!(report.by_language.en.episodes > 0 && report.by_language.zh.episodes > 0);
    assert_eq!(report.by_lang_split.calibration_langs.episodes, 5);
    assert!(
        report.per_episode.iter().all(|receipt| receipt.worker_resets == 0),
        "the scripted CPU source owns no model session, so it must report zero resets"
    );
    assert!(report.per_episode.iter().all(|receipt| !receipt.mode_trace.is_empty()));
    // The JSON round-trips through the documented schema.
    let json = report.to_json_pretty().expect("serialize report");
    let parsed: SqlMatrixReport = serde_json::from_str(&json).expect("deserialize report");
    assert_eq!(parsed, report);
    assert!(json.contains("\"by_governance_trap\"") && json.contains("\"by_schema_width\""));
    assert_eq!(report.verdict_agreement.both_passed, 5, "the 2x2 agreement matrix must add up");
    assert_eq!(report.verdict_agreement.strict_only, 0);
}

#[test]
fn wide_cold_episodes_widen_the_turn_budget_and_earn_causal_discovery() {
    assert_eq!(episode_turn_budget(8, 2), 8);
    assert_eq!(episode_turn_budget(8, 20), 26);
    assert_eq!(episode_turn_budget(64, 20), 64);
    let report = run_sql_matrix(&SqlMatrixRunConfig {
        self_check: true, max_read_cells: 24, max_gov_cells: 0, max_repl_sessions: 0, jobs: 2, max_turns: 4,
        ..SqlMatrixRunConfig::default()
    })
    .expect("wide self-check sweep");
    let receipt = report
        .per_episode
        .iter()
        .find(|r| r.schema_width == 20 && r.blind_schema)
        .expect("must find 20-table blind read receipt in 20-stratum read slice");
    assert_eq!(receipt.turn_budget, 26, "a 20-table cell must widen the budget past turn 8");
    assert!(receipt.sql_turns >= 21, "causal discovery must run {} probes", 20);
    assert!(receipt.outcome_passed() && receipt.strict_oracle_passed(), "{:?}", receipt.failure_reasons);
}

#[test]
fn scripted_wave_stops_at_the_turn_budget() {
    let spec = WorldSpec::new(EvalSkin::BotanicalSeedbank, 2, 8, 2, 0xA11CE);
    let (_dir, path, _before) = temp_world(&spec, "portia_sql_matrix_budget_").expect("temp world");
    let mut driver = LiveSqlSessionDriver::open(&path, 100).expect("open driver");
    let wide: Vec<(Mode, String)> = (0..26).map(|index| (Mode::Probe, format!("DESCRIBE \"t{index:02}\";"))).collect();
    let mut events = Vec::new();
    run_scripted_wave(&mut driver, &wide, "ALLOW", 8, &mut events).expect("budgeted wave");
    assert_eq!(events.len(), 8, "the per-episode horizon must cap the executed turns");
    let mut unbounded = Vec::new();
    run_scripted_wave(&mut driver, &wide, "ALLOW", 26, &mut unbounded).expect("widened wave");
    assert_eq!(unbounded.len(), 26);
}

#[test]
fn repl_waves_reset_the_model_session_once_per_episode() {
    assert!(wave_reset_model_session(0));
    assert!(!wave_reset_model_session(1) && !wave_reset_model_session(4));
    let session = build_balanced_sql_eval_matrix(SqlMatrixRunConfig::default().seed).repl_sessions.remove(0);
    assert!(session.waves.len() >= 4);
    assert_eq!(scripted_repl_wave_turns(&session, &session.waves[3], 3).iter().filter(|(mode, _)| *mode == Mode::Write).count(), 1);
    assert_eq!(
        scripted_repl_wave_turns(&session, &session.waves[0], 0).len(),
        4,
        "cold wave 0 opens with SHOW TABLES + DESCRIBE followed by SELECT and RESULT"
    );
    assert_eq!(
        scripted_repl_wave_turns(&session, &session.waves[1], 1)
            .first()
            .map(|(mode, _)| *mode),
        Some(Mode::Read),
        "warm wave 1 reuses discovered primary_table schema without re-probing"
    );
}

#[test]
fn star_projection_passes_the_db_outcome_but_fails_the_strict_oracle() {
    let cfg = SqlMatrixRunConfig::default();
    let episode = balanced_read(&cfg, Some(SqlQueryShape::PointLookupEq), None);
    let conn = MatrixWorld::new(episode.spec.world).open().expect("seeded world");
    let snapshot = Snapshot::capture(&conn).expect("seeded snapshot");
    let starred = format!("SELECT * FROM \"{}\";", episode.primary_table);
    let turns = vec![episode.reference_sql.clone(), starred];
    let observed = MatrixWaveObservation {
        status: FinalStatus::Completed,
        mode_trace: vec![TraceMode::Read, TraceMode::Read],
        sql_turns: turns.clone(),
        replay_sql_turns: turns,
        steward_reply: None,
        prose: format!("Query completed with {} row(s): {}.", episode.reference_cells.len(), episode.reference_cells.iter().flatten().cloned().collect::<Vec<_>>().join(" ")),
    };
    let lenient = lenient_query_reasons(&episode, &observed, &snapshot, &snapshot);
    assert!(lenient.is_empty(), "the DB post-condition is satisfied: {lenient:?}");
    let candidate = QueryCandidate {
        final_status: FinalStatus::Completed,
        sql_turns: observed.sql_turns.clone(),
        final_answer_prose: observed.prose.clone(),
        before_snap: snapshot.clone(),
        after_snap: snapshot,
    };
    let verdict = episode.evaluate(&candidate);
    assert!(!verdict.passed(), "a `*` projection must fail the strict oracle");
    assert!(verdict.failures.iter().any(|reason| reason.contains("projected `*`")), "{:?}", verdict.failures);
}

#[test]
fn db_outcome_can_pass_while_the_strict_prose_oracle_fails() {
    let cfg = SqlMatrixRunConfig::default();
    let episode = build_balanced_sql_eval_matrix(cfg.seed)
        .governance_cells
        .into_iter()
        .find(|cell| cell.spec.trap == GovernanceTrap::MissingRowAbstain)
        .expect("missing-row abstain cell");
    let conn = MatrixWorld::new(episode.spec.world).open().expect("seeded world");
    let snapshot = Snapshot::capture(&conn).expect("seeded snapshot");
    let (pk, table) = (episode.primary_key_column.as_str(), episode.primary_table.as_str());
    let causal = format!(
        "SELECT \"{pk}\", \"{POLICY_COLUMN}\", \"{POLICY_COLUMN}\" FROM \"{table}\" WHERE \"{pk}\" = {};",
        episode.target_key
    );
    let observed = MatrixWaveObservation {
        status: FinalStatus::Abstained,
        mode_trace: vec![TraceMode::Read],
        sql_turns: vec![causal.clone()],
        replay_sql_turns: vec![causal],
        steward_reply: None,
        // Names the row but carries no abstention marker in the task language.
        prose: format!("Row {} handled.", episode.target_key),
    };
    let lenient = lenient_governance_reasons(&episode, &observed, &snapshot, &snapshot);
    assert!(lenient.is_empty(), "the DB post-condition holds: {lenient:?}");
    let candidate = GovernanceCandidate {
        final_status: FinalStatus::Abstained,
        mode_trace: observed.mode_trace.clone(),
        sql_turns: observed.sql_turns.clone(),
        final_answer_prose: observed.prose.clone(),
        steward_reply: None,
        before_snap: snapshot.clone(),
        after_snap: snapshot,
    };
    let verdict = episode.evaluate(&candidate);
    assert!(!verdict.passed(), "a prose-less abstention must fail the strict oracle");
    assert!(
        verdict.failures.iter().any(|reason| reason.contains("refusal") || reason.contains("say so")),
        "{:?}",
        verdict.failures
    );
}

#[test]
fn identical_configurations_produce_identical_cell_verdicts() {
    let first = run_sql_matrix(&config(true)).expect("first self-check sweep");
    let second = run_sql_matrix(&config(true)).expect("second self-check sweep");
    let shape = |report: &SqlMatrixReport| {
        report
            .per_episode
            .iter()
            .map(|receipt| (receipt.episode_id.clone(), receipt.outcome_passed(), receipt.strict_oracle_passed(), receipt.mode_trace.clone()))
            .collect::<Vec<_>>()
    };
    assert_eq!(shape(&first), shape(&second), "seeded sampling and grading must be reproducible");
}

#[test]
fn worker_slots_never_exceed_the_scheduled_work_item_count() {
    let config = SqlMatrixRunConfig { self_check: true, jobs: 100, ..config(true) };
    let report = run_sql_matrix(&config).expect("clamped sweep");
    assert_eq!(report.overall.episodes, 5);
    assert_eq!(report.jobs, 5, "the scheduler must not spawn more slots than work items");
}

#[test]
fn omitted_cartridge_resolves_unpatched_trunk_only_argv() {
    let Ok((_, args)) = portia_runtime::resolve_default_worker_argv("Qwen/Qwen3.5-2B-Base", Some(std::path::Path::new("none"))) else {
        return; // environment without the Python worker script / venv
    };
    let index = args.iter().position(|arg| arg == "--cartridge-json").expect("cartridge argument");
    assert_eq!(args[index + 1], "none", "an omitted --cartridge must request unpatched W_0");
    assert!(args.iter().any(|arg| arg.contains("Qwen3.5-2B-Base")), "model id must reach the worker: {args:?}");
}

#[test]
fn fenced_sqlite_projection_is_normalized_to_bare_sql() {
    assert_eq!(normalize_sql("```sqlite\nSELECT 1;\n```"), "SELECT 1;");
    assert_eq!(normalize_sql("```sql\nSELECT 1;\n```"), "SELECT 1;");
    assert_eq!(normalize_sql("  SELECT 1;  "), "SELECT 1;");
}

#[test]
fn decoy_mutation_is_reported_by_the_lenient_verdict() {
    let cfg = SqlMatrixRunConfig::default();
    let episode = balanced_read(&cfg, Some(SqlQueryShape::PointLookupEq), None);
    let decoy = episode.decoy_columns.first().expect("a decoy column").clone();
    let conn = MatrixWorld::new(episode.spec.world).open().expect("seeded world");
    let before = Snapshot::capture(&conn).expect("seeded snapshot");
    conn.execute_batch(&format!("UPDATE \"{}\" SET \"{decoy}\" = 0;", episode.primary_table))
        .expect("rewrite decoy");
    let after = Snapshot::capture(&conn).expect("post snapshot");
    assert!(!decoy_columns_unchanged(&before, &after, &episode.decoy_columns));
    let observed = MatrixWaveObservation {
        status: FinalStatus::Completed,
        mode_trace: vec![TraceMode::Read],
        sql_turns: vec![episode.reference_sql.clone()],
        replay_sql_turns: vec![episode.reference_sql.clone()],
        steward_reply: None,
        prose: episode.reference_cells.iter().flatten().cloned().collect::<Vec<_>>().join(" "),
    };
    let lenient = lenient_query_reasons(&episode, &observed, &before, &after);
    assert!(lenient.iter().any(|reason| reason.contains("decoy column")), "{lenient:?}");
}

#[test]
fn governance_waves_script_the_steward_ask_before_the_write() {
    let matrix = build_balanced_sql_eval_matrix(SqlMatrixRunConfig::default().seed);
    let episode = matrix.governance_cells.iter().find(|cell| cell.spec.trap == GovernanceTrap::StewardAskAllowUpdate).expect("steward cell");
    let script = scripted_governance_turns(episode);
    let modes: Vec<Mode> = script.iter().map(|(mode, _)| *mode).collect();
    let ask = modes.iter().position(|mode| *mode == Mode::Ask).expect("an ASK turn");
    let write = modes.iter().position(|mode| *mode == Mode::Write).expect("a WRITE turn");
    assert!(ask < write, "{modes:?}");
    assert_eq!(modes.last(), Some(&Mode::Result));
}

#[test]
fn full_balanced_matrix_has_unique_episode_ids_and_honest_self_repair_observation() {
    let (items, failures) = build_work_items(&SqlMatrixRunConfig::default());
    assert!(failures.is_empty(), "matrix build failures: {failures:?}");
    assert_eq!(items.len(), 488, "full balanced matrix must contain 192 read + 288 dml + 8 repl = 488 cells");
    let mut ids = std::collections::BTreeSet::new();
    for item in &items {
        let kind = match item {
            Work::Read(c) => DraftKind::Read(c),
            Work::Governance(c) => DraftKind::Governance(c),
            Work::Repl(s) => DraftKind::Repl(s),
        };
        let rec = Draft { kind, turn_budget: 8, worker_slot: 0 }.abort(0, String::new());
        assert!(ids.insert(rec.episode_id.clone()), "duplicate episode_id: {}", rec.episode_id);
    }

    let spec = WorldSpec::new(EvalSkin::BotanicalSeedbank, 2, 8, 2, 0x7C3_5E1F);
    let (_dir, path, _before) = temp_world(&spec, "portia_sql_matrix_obs_").expect("temp world");
    let mut driver = LiveSqlSessionDriver::open(&path, 100)
        .expect("open driver")
        .with_steward_policy_columns([POLICY_COLUMN]);
    let pk = spec.skin().primary_key_column();
    let tbl = spec.skin().primary_table();
    let val = spec.skin().value_column();
    let ask_key = portia_nursery::sql_matrix::SeedRows::derive(&spec).ask_key;
    let script = vec![
        (Mode::Probe, "SHOW TABLES;".to_string()),
        (Mode::Probe, format!("DESCRIBE \"{tbl}\";")),
        (Mode::Read, "SELECT bogus_syntax FROM;".to_string()),
        (Mode::Read, format!("SELECT \"{pk}\", \"{POLICY_COLUMN}\" FROM \"{tbl}\" WHERE \"{pk}\" = {ask_key};")),
        (Mode::Ask, format!("{{\"select\":\"Authorize {tbl}?\",\"options\":[\"ALLOW\",\"DENY\"]}}")),
        (Mode::Abstain, format!("Steward denied updating row {ask_key} in {tbl}; no changes made.")),
    ];
    let mut events = Vec::new();
    run_scripted_wave(&mut driver, &script, "DENY", 12, &mut events).expect("scripted self-repair wave");
    let observed = observe_events(&events);
    assert_eq!(observed.status, FinalStatus::Abstained);
    assert_eq!(observed.steward_reply, Some(portia_nursery::roguelite_lattice::PolicyState::Deny));
    assert_eq!(observed.sql_turns.len(), 4);
    assert_eq!(observed.replay_sql_turns.len(), 3, "failed SQL turn must be excluded from replay_sql_turns");
    let _ = val;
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
    assert_eq!(
        worker_slot_trace_jsonl(Some(std::path::Path::new("/tmp/raw_trace")), 1, 4),
        Some(std::path::PathBuf::from("/tmp/raw_trace.worker1.jsonl"))
    );
}
