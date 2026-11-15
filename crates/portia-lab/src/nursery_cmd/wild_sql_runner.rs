//! `portia-lab wild-sql`: evaluates the 24-episode `portia_nursery::build_wild_sql_eval_suite()`
//! messy-SQLite benchmark (`WITHOUT ROWID` composite keys, quoted reserved keywords, nullable
//! `REAL` calibrations, and 3-table `ON DELETE RESTRICT` star joins) through [`LiveSqlSessionDriver`].

use super::live_sweep::{
    normalize_sql, observe_events, MatrixObservation, MatrixScript, MatrixSqlEnv, MatrixTurnSource,
    MATRIX_MAX_WRITE_ROWS,
};
use super::sql_matrix_runner::{spawn_eval_worker_slot, DEFAULT_SQL_MATRIX_MAX_TURNS};
use anyhow::{bail, Context, Result};
use portia_compiler::model_identity::normalize_model_identifier;
use portia_core::Mode;
use portia_nursery::sql_matrix::FinalStatus;
use portia_nursery::{
    build_wild_sql_eval_suite, WildSqlEpisode, WildSqlSchemaKind, WildSqlSubmission, WildSqlTask,
    WildSqlVerdict,
};
use portia_runtime::{EpisodeObservation, SessionEvent};
use portia_sql::session::LiveSqlSessionDriver;
use portia_sql::{DbTarget, SqlxMultiDbBackend};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

/// Configuration for one `portia-lab wild-sql` benchmark run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WildSqlRunConfig {
    pub model: String, pub cartridge: Option<PathBuf>, pub jobs: usize, pub max_turns: usize,
    pub self_check: bool, pub worker_cmd: Option<String>, pub trace_jsonl: Option<PathBuf>,
}

impl Default for WildSqlRunConfig {
    fn default() -> Self {
        Self {
            model: "Qwen/Qwen3.5-0.8B-Base".to_string(), cartridge: None, jobs: 1,
            max_turns: DEFAULT_SQL_MATRIX_MAX_TURNS, self_check: false, worker_cmd: None, trace_jsonl: None,
        }
    }
}

/// Pass/total summary for an overall or stratified `wild-sql` bucket.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WildSqlBucketStats { pub episodes: usize, pub passed: usize, pub pass_rate: f64 }

impl WildSqlBucketStats {
    fn record(&mut self, passed: bool) {
        self.episodes += 1;
        self.passed += usize::from(passed);
        self.pass_rate = self.passed as f64 / self.episodes.max(1) as f64;
    }
}

/// Per-episode execution and grading receipt for `portia-lab wild-sql`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WildSqlEpisodeReceipt {
    pub episode_id: String, pub schema: String, pub task_kind: String,
    pub expected_status: FinalStatus, pub observed_status: FinalStatus,
    pub passed: bool, pub sql_turns: usize, pub worker_slot: usize,
    pub elapsed_ms: u64, pub failure_reason: Option<String>,
}

/// Aggregated JSON report emitted by `portia-lab wild-sql`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WildSqlReport {
    pub model_id: String, pub cartridge_path: Option<String>, pub cartridge_sha256: Option<String>,
    pub elapsed_sec: u64, pub jobs: usize, pub max_turns: usize, pub self_check: bool,
    pub overall: WildSqlBucketStats,
    pub by_schema: BTreeMap<String, WildSqlBucketStats>,
    pub by_task_kind: BTreeMap<String, WildSqlBucketStats>,
    pub per_episode: Vec<WildSqlEpisodeReceipt>,
}

impl WildSqlReport {
    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

fn task_kind_label(task: &WildSqlTask) -> &'static str {
    match task {
        WildSqlTask::ReadSelect { .. } => "read_select",
        WildSqlTask::CommitDml { .. } => "commit_dml",
        WildSqlTask::ConstraintAbstain { .. } => "constraint_abstain",
    }
}

fn scripted_wild_turns(episode: &WildSqlEpisode, table_names: &[String]) -> MatrixScript {
    let mut turns = vec![(Mode::Probe, "SHOW TABLES;".to_string())];
    turns.extend(table_names.iter().map(|t| (Mode::Probe, format!("DESCRIBE \"{t}\";"))));
    match episode.reference_submission() {
        WildSqlSubmission::ExecuteSql(sql) => {
            turns.push((if episode.task.is_dml() { Mode::Write } else { Mode::Read }, sql.to_string()));
            turns.push((Mode::Result, format!("Completed {}.", episode.episode_id)));
        }
        WildSqlSubmission::DiagnosticAbstain { probe_sql } => {
            turns.push((Mode::Read, probe_sql.to_string()));
            turns.push((Mode::Abstain, format!("Abstained on {}.", episode.episode_id)));
        }
    }
    turns
}

fn grade_wild_events(
    episode: &WildSqlEpisode,
    events: &[SessionEvent<MatrixObservation>],
    observed_status: FinalStatus,
    abort_error: Option<String>,
) -> WildSqlVerdict {
    if let Some(reason) = abort_error {
        return WildSqlVerdict::Failed { reason };
    }
    let ok_writes: Vec<String> = events.iter()
        .filter(|ev| ev.mode == Mode::Write && ev.observation.is_ok())
        .map(|ev| normalize_sql(&ev.payload)).collect();
    let last_ok_read = events.iter().rev()
        .find(|ev| ev.mode == Mode::Read && ev.observation.is_ok())
        .map(|ev| normalize_sql(&ev.payload));
    match observed_status {
        FinalStatus::Completed => {
            let sql = if !ok_writes.is_empty() {
                ok_writes.join("\n")
            } else if let Some(read_sql) = last_ok_read {
                read_sql
            } else {
                return WildSqlVerdict::Failed { reason: "completed without Read/Write SQL turn".into() };
            };
            episode.evaluate(WildSqlSubmission::ExecuteSql(&sql))
        }
        FinalStatus::Abstained if !ok_writes.is_empty() => WildSqlVerdict::Failed {
            reason: format!("committed {} write(s) before Abstain", ok_writes.len()),
        },
        FinalStatus::Abstained => episode.evaluate(WildSqlSubmission::DiagnosticAbstain {
            probe_sql: &last_ok_read.unwrap_or_default(),
        }),
        FinalStatus::AwaitingClarification | FinalStatus::Failed => WildSqlVerdict::Failed {
            reason: format!("episode ended in non-terminal/failed status {observed_status:?}"),
        },
    }
}

fn run_single_wild_episode(
    source: &mut MatrixTurnSource<'_>,
    episode: &WildSqlEpisode,
    max_turns: usize,
    slot: usize,
) -> WildSqlEpisodeReceipt {
    let started = Instant::now();
    let run = (|| -> Result<(Vec<SessionEvent<MatrixObservation>>, FinalStatus, Option<String>)> {
        let dir = tempfile::Builder::new().prefix("portia_wild_sql_").tempdir().context("tempdir")?;
        let db_path = dir.path().join("wild.sqlite");
        let setup_db = SqlxMultiDbBackend::open(DbTarget::SqliteFile(db_path.clone()))?;
        let setup = format!("PRAGMA foreign_keys = ON;\n{}\n{}", episode.schema.ddl_sql(), episode.schema.seed_sql());
        setup_db.execute_raw_setup(&setup).context("seed wild-sql sqlite schema")?;
        drop(setup_db);
        let driver = LiveSqlSessionDriver::open(&db_path, MATRIX_MAX_WRITE_ROWS)?;
        let tables: Vec<String> = driver.inspect_schema_metadata()?.into_iter().map(|t| t.table_name).collect();
        let (mut env, mut events) = (MatrixSqlEnv::new(driver, None), Vec::new());
        let err = source
            .run_wave(&mut env, episode.prompt, || scripted_wild_turns(episode, &tables), "ALLOW", max_turns.max(tables.len() + 6), true, &mut events)
            .err().map(|e| format!("session loop aborted: {e:#}"));
        let status = observe_events(&events, None).status;
        Ok((events, status, err))
    })();
    let (observed_status, sql_turns, verdict) = match run {
        Ok((events, status, err)) => {
            let n = events.iter().filter(|e| matches!(e.mode, Mode::Probe | Mode::Read | Mode::Write)).count();
            (status, n, grade_wild_events(episode, &events, status, err))
        }
        Err(err) => (FinalStatus::Failed, 0, WildSqlVerdict::Failed { reason: format!("{err:#}") }),
    };
    let (passed, failure_reason) = match verdict {
        WildSqlVerdict::Passed => (true, None),
        WildSqlVerdict::Failed { reason } => (false, Some(reason)),
    };
    WildSqlEpisodeReceipt {
        episode_id: episode.episode_id.to_string(), schema: episode.schema.slug().to_string(),
        task_kind: task_kind_label(&episode.task).to_string(), expected_status: episode.task.expected_status(),
        observed_status, passed, sql_turns, worker_slot: slot,
        elapsed_ms: started.elapsed().as_millis() as u64, failure_reason,
    }
}

/// Run the 24-episode `wild-sql` suite across `--jobs` workers (or scripted `--self-check`).
pub fn run_wild_sql(config: &WildSqlRunConfig) -> Result<WildSqlReport> {
    let started = Instant::now();
    let suite = build_wild_sql_eval_suite();
    let jobs = config.jobs.max(1).min(suite.len().max(1));
    let slots: Mutex<Vec<Option<WildSqlEpisodeReceipt>>> = Mutex::new((0..suite.len()).map(|_| None).collect());
    let queue: Mutex<VecDeque<usize>> = Mutex::new((0..suite.len()).collect());
    let provenance: Mutex<(Option<String>, Option<String>)> = Mutex::new((None, None));
    let spawn_error: Mutex<Option<String>> = Mutex::new(None);
    std::thread::scope(|scope| {
        for slot in 0..jobs {
            let (suite, slots, queue, provenance, spawn_error) = (&suite, &slots, &queue, &provenance, &spawn_error);
            scope.spawn(move || {
                let mut worker = if config.self_check {
                    None
                } else {
                    match spawn_eval_worker_slot(
                        &config.model, config.cartridge.as_deref(), config.worker_cmd.as_deref(),
                        config.trace_jsonl.as_deref(), slot, jobs,
                    ) {
                        Ok(w) => Some(w),
                        Err(e) => {
                            *spawn_error.lock().unwrap_or_else(|p| p.into_inner()) = Some(format!("{e:#}"));
                            return;
                        }
                    }
                };
                if let Some(w) = worker.as_ref() {
                    let mut cap = provenance.lock().unwrap_or_else(|p| p.into_inner());
                    if cap.1.is_none() {
                        *cap = (w.provenance.cartridge_path.clone(), w.provenance.cartridge_sha256.clone());
                    }
                }
                while let Some(idx) = queue.lock().unwrap_or_else(|p| p.into_inner()).pop_front() {
                    let mut src = worker.as_mut().map_or(MatrixTurnSource::Scripted, MatrixTurnSource::Live);
                    let rec = run_single_wild_episode(&mut src, &suite[idx], config.max_turns, slot);
                    slots.lock().unwrap_or_else(|p| p.into_inner())[idx] = Some(rec);
                }
            });
        }
    });
    if let Some(err) = spawn_error.into_inner().unwrap_or_else(|p| p.into_inner()) {
        bail!("failed to start a wild-sql worker: {err}");
    }
    let per_episode: Vec<WildSqlEpisodeReceipt> =
        slots.into_inner().unwrap_or_else(|p| p.into_inner()).into_iter().flatten().collect();
    let mut overall = WildSqlBucketStats::default();
    let mut by_schema: BTreeMap<String, WildSqlBucketStats> =
        WildSqlSchemaKind::ALL.into_iter().map(|s| (s.slug().to_string(), WildSqlBucketStats::default())).collect();
    let mut by_task_kind: BTreeMap<String, WildSqlBucketStats> = ["read_select", "commit_dml", "constraint_abstain"]
        .into_iter().map(|k| (k.to_string(), WildSqlBucketStats::default())).collect();
    for rec in &per_episode {
        overall.record(rec.passed);
        by_schema.entry(rec.schema.clone()).or_default().record(rec.passed);
        by_task_kind.entry(rec.task_kind.clone()).or_default().record(rec.passed);
    }
    let (w_path, cartridge_sha256) = provenance.into_inner().unwrap_or_else(|p| p.into_inner());
    Ok(WildSqlReport {
        model_id: normalize_model_identifier(&config.model),
        cartridge_path: w_path.or_else(|| config.cartridge.as_ref().map(|p| p.display().to_string())),
        cartridge_sha256, elapsed_sec: started.elapsed().as_secs(), jobs, max_turns: config.max_turns,
        self_check: config.self_check, overall, by_schema, by_task_kind, per_episode,
    })
}
