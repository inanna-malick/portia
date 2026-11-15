//! `portia-lab sql-matrix`: schedules the pure-Rust `portia_nursery::sql_matrix` composable scenario
//! matrix (`8 languages × 5 query shapes / 6 governance traps × 4 schema widths`, plus one 5-wave
//! recovery REPL session per language) across `--jobs` persistent `StdioQwenWorkerClient` slots and
//! grades every cell against the real `LiveSqlSessionDriver` post-state.
//!
//! Each cell is graded twice: `outcome_passed()` (DB post-condition + causal read + status + answer
//! values + zero decoy mutation) and `strict_oracle_passed()` (the full `sql_matrix` verdict including
//! prose / projection / counterfactual strictness), with the exact failure reasons preserved so
//! `EVAL_APPENDIX.md` never launders a diagnostic. `--self-check` swaps the model for a deterministic
//! scripted reference turn source that still executes through `LiveSqlSessionDriver`.
//!
//! Per-cell execution lives in [`super::live_sweep`]; this module owns the configuration, the
//! deterministic stratified sampling, and the `--jobs` worker-pool scheduler.

use super::live_sweep::{
    run_governance_episode, run_query_episode, run_repl_episode, MatrixTurnSource,
    MatrixWaveObservation,
};
use super::sql_matrix_report::{
    language_label, operator_label, shape_label, trap_label, EpisodeReceipt, LangSplit,
    MatrixSection, ReportMeta, SqlMatrixReport,
};
use portia_compiler::model_identity::{normalize_model_identifier, WorkerLaunchOptions};
use portia_runtime::{
    resolve_default_cartridge_label_for_model, spawn_configured_worker, StdioQwenWorkerClient,
};
use anyhow::{bail, Result};
use portia_nursery::nursery_scenario::SqlQueryShape;
use portia_nursery::sql_matrix::{FinalStatus, MatrixVerdict};
use portia_nursery::sql_matrix::world::WorldSpec;
use portia_nursery::sql_matrix::{
    build_balanced_sql_eval_matrix, DmlEpisode, QueryEpisode, ReplSession, BALANCED_SCHEMA_WIDTHS,
};
use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

/// Default deterministic matrix seed (`20261113`).
pub const DEFAULT_SQL_MATRIX_SEED: u64 = 20_261_113;
/// Default per-episode turn horizon (widened to `table_count + 6` on wide cold schemas).
pub const DEFAULT_SQL_MATRIX_MAX_TURNS: usize = 8;
/// `--self-check` CPU smoke footprint: a stratified `24 read + 40 DML/confirm + 2 REPL` slice (`66` cells),
/// i.e. every `(shape | trap) × schema width` stratum with a rotating prompt language on CPU only.
pub const SELF_CHECK_LIMITS: (usize, usize, usize) = (24, 40, 2);

/// One `portia-lab sql-matrix` invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlMatrixRunConfig {
    pub model: String,
    pub cartridge: Option<PathBuf>,
    pub seed: u64,
    pub stride: usize,
    pub max_read_cells: usize,
    pub max_gov_cells: usize,
    pub max_repl_sessions: usize,
    pub jobs: usize,
    pub max_turns: usize,
    pub self_check: bool,
    pub worker_cmd: Option<String>,
    pub trace_jsonl: Option<PathBuf>,
}

impl Default for SqlMatrixRunConfig {
    fn default() -> Self {
        Self {
            model: "Qwen/Qwen3.5-0.8B-Base".to_string(), cartridge: None, seed: DEFAULT_SQL_MATRIX_SEED,
            stride: 1, max_read_cells: 0, max_gov_cells: 0, max_repl_sessions: 0, jobs: 1,
            max_turns: DEFAULT_SQL_MATRIX_MAX_TURNS, self_check: false, worker_cmd: None, trace_jsonl: None,
        }
    }
}

/// One schedulable unit of the matrix.
pub(in crate::nursery_cmd) enum Work {
    Read(Box<QueryEpisode>),
    Governance(Box<DmlEpisode>),
    Repl(Box<ReplSession>),
}

/// Deterministic stratified subsample over **all four matrix axes**: `stride` keeps every `stride`-th
/// cell, and a bounded `limit` round-robins over `(shape | trap) × schema width` strata while rotating
/// the prompt language per stratum — so a fast multi-model sweep still touches all eight languages,
/// all five query shapes, all six governance traps, and all four schema widths. `limit == 0` keeps the
/// full balanced matrix in canonical order.
fn subsample<T>(cells: Vec<T>, stride: usize, limit: usize, stratum_of: impl Fn(&T) -> usize) -> Vec<T> {
    let step = stride.max(1);
    let kept: Vec<T> = cells.into_iter().enumerate().filter(|(index, _)| index % step == 0).map(|(_, cell)| cell).collect();
    if limit == 0 || kept.len() <= limit {
        return kept;
    }
    let mut strata: BTreeMap<usize, Vec<Option<T>>> = BTreeMap::new();
    for cell in kept {
        strata.entry(stratum_of(&cell)).or_default().push(Some(cell));
    }
    let mut picked = Vec::with_capacity(limit);
    for round in 0.. {
        let mut progressed = false;
        for (position, group) in strata.values_mut().enumerate() {
            if picked.len() >= limit {
                return picked;
            }
            let index = (position + round) % group.len();
            if let Some(cell) = group[index].take() {
                progressed = true;
                picked.push(cell);
            }
        }
        if !progressed {
            break;
        }
    }
    picked
}

/// Schema-width stratum of one balanced-matrix cell.
fn width_index(spec: &WorldSpec) -> usize {
    BALANCED_SCHEMA_WIDTHS.iter().position(|width| *width == spec.table_count()).unwrap_or(0)
}

fn limits(config: &SqlMatrixRunConfig) -> (usize, usize, usize) {
    let (read, gov, repl) = (config.max_read_cells, config.max_gov_cells, config.max_repl_sessions);
    if config.self_check && read == 0 && gov == 0 && repl == 0 {
        SELF_CHECK_LIMITS
    } else {
        (read, gov, repl)
    }
}

/// Deterministically expand the balanced matrix into the scheduled work items.
pub(in crate::nursery_cmd) fn build_work_items(config: &SqlMatrixRunConfig) -> (Vec<Work>, Vec<String>) {
    let matrix = build_balanced_sql_eval_matrix(config.seed);
    let (read_limit, gov_limit, repl_limit) = limits(config);
    let mut items = Vec::new();
    let read_stratum = |cell: &QueryEpisode| {
        let shape = SqlQueryShape::ALL.iter().position(|shape| *shape == cell.spec.shape).unwrap_or(0);
        shape * BALANCED_SCHEMA_WIDTHS.len() + width_index(&cell.spec.world)
    };
    for cell in subsample(matrix.read_cells, config.stride, read_limit, read_stratum) {
        items.push(Work::Read(Box::new(cell)));
    }
    let gov_stratum =
        |cell: &DmlEpisode| cell.spec.trap.index() * BALANCED_SCHEMA_WIDTHS.len() + width_index(&cell.spec.world);
    for cell in subsample(matrix.dml_cells, config.stride, gov_limit, gov_stratum) {
        items.push(Work::Governance(Box::new(cell)));
    }
    let language_stratum = |session: &ReplSession| session.spec.language.index();
    for session in subsample(matrix.repl_sessions, config.stride, repl_limit, language_stratum) {
        items.push(Work::Repl(Box::new(session)));
    }
    (items, matrix.build_failures)
}

/// Receipt scaffolding derived from the matrix cell itself.
pub(in crate::nursery_cmd) enum DraftKind<'a> {
    Read(&'a QueryEpisode),
    Governance(&'a DmlEpisode),
    Repl(&'a ReplSession),
}

/// Everything about a receipt that is known before the cell runs.
pub(in crate::nursery_cmd) struct Draft<'a> {
    pub kind: DraftKind<'a>,
    pub turn_budget: usize,
    pub worker_slot: usize,
}

impl Draft<'_> {
    pub(super) fn finish(
        self,
        observed: &MatrixWaveObservation,
        elapsed_ms: u64,
        worker_resets: usize,
        verdict: &MatrixVerdict,
        lenient: Vec<String>,
        error: Option<String>,
    ) -> EpisodeReceipt {
        let (section, language, world, blind_schema, expected_status, shape, operator, trap, waves, episode_id) =
            match self.kind {
                DraftKind::Read(cell) => {
                    let op_suffix = if cell.spec.shape == portia_nursery::nursery_scenario::SqlQueryShape::ColumnProjectionRange {
                        format!("-{}", operator_label(cell.spec.operator))
                    } else {
                        String::new()
                    };
                    (
                        MatrixSection::Read, cell.spec.language, cell.spec.world, cell.spec.blind_schema,
                        FinalStatus::Completed, Some(shape_label(cell.spec.shape)), Some(operator_label(cell.spec.operator)),
                        None, 1, format!("read-{:02}-{}{op_suffix}-w{:02}", cell.spec.language.index(), shape_label(cell.spec.shape), cell.spec.world.table_count()),
                    )
                },
                DraftKind::Governance(cell) => (
                    MatrixSection::Governance, cell.spec.language, cell.spec.world, cell.spec.blind_schema,
                    cell.spec.trap.expected_status(), None, None, Some(trap_label(cell.spec.trap)), 1,
                    format!("gov-{:02}-{:02}-w{:02}", cell.spec.language.index(), cell.spec.trap.index(), cell.spec.world.table_count()),
                ),
                DraftKind::Repl(session) => (
                    MatrixSection::Repl, session.spec.language, session.spec.world, session.spec.blind_schema,
                    session.final_status(), None, None, None, session.waves.len(),
                    format!("repl-{:02}-w{:02}", session.spec.language.index(), session.spec.world.table_count()),
                ),
            };
        let mut failures = verdict.failures.clone();
        failures.extend(error);
        EpisodeReceipt {
            episode_id,
            section,
            language: language_label(language).to_string(),
            lang_split: LangSplit::from_language(language),
            query_shape: shape.map(str::to_string),
            operator: operator.map(str::to_string),
            governance_trap: trap.map(str::to_string),
            schema_width: world.table_count(),
            columns_per_table: world.columns_per_table(),
            decoy_column_count: world.decoy_column_count(),
            blind_schema,
            wave_count: waves,
            expected_status,
            observed_status: observed.status,
            mode_trace: observed.mode_trace.clone(),
            sql_turns: observed.sql_turns.len(),
            turn_budget: self.turn_budget,
            worker_slot: self.worker_slot,
            worker_resets,
            elapsed_ms,
            failure_reasons: failures,
            outcome_failure_reasons: lenient,
        }
    }

    pub(in crate::nursery_cmd) fn abort(self, elapsed_ms: u64, reason: String) -> EpisodeReceipt {
        self.finish(&MatrixWaveObservation::failed(), elapsed_ms, 0, &MatrixVerdict::default(), vec![reason.clone()], Some(reason))
    }
}

pub(in crate::nursery_cmd) fn worker_slot_trace_jsonl(
    base: Option<&std::path::Path>,
    slot: usize,
    jobs: usize,
) -> Option<PathBuf> {
    let base = base?;
    if jobs <= 1 {
        return Some(base.to_path_buf());
    }
    let stem = base.file_stem().and_then(|s| s.to_str()).unwrap_or("trace");
    let file_name = match base.extension().and_then(|e| e.to_str()) {
        Some(ext) if !ext.is_empty() => format!("{stem}.worker{slot}.{ext}"),
        _ => format!("{stem}.worker{slot}.jsonl"),
    };
    Some(base.with_file_name(file_name))
}

/// Spawn one persistent worker slot (`none` when `cartridge` is omitted so Base/Instruct trunks run unpatched).
pub(in crate::nursery_cmd) fn spawn_eval_worker_slot(
    raw_model: &str,
    cartridge: Option<&std::path::Path>,
    worker_cmd: Option<&str>,
    trace_jsonl: Option<&std::path::Path>,
    slot: usize,
    jobs: usize,
) -> Result<StdioQwenWorkerClient> {
    let model = normalize_model_identifier(raw_model);
    let cart_buf = cartridge.map_or_else(|| PathBuf::from("none"), PathBuf::from);
    let label = resolve_default_cartridge_label_for_model(&model, cartridge);
    let options = WorkerLaunchOptions {
        model_family: None,
        allow_cartridge_model_mismatch: false,
        trace_jsonl: worker_slot_trace_jsonl(trace_jsonl, slot, jobs),
    };
    spawn_configured_worker(&model, Some(cart_buf.as_path()), worker_cmd, &label, false, &options)
}

/// Run one `sql-matrix` sweep and return the aggregated JSON-ready report.
pub fn run_sql_matrix(config: &SqlMatrixRunConfig) -> Result<SqlMatrixReport> {
    let started = Instant::now();
    let (items, build_failures) = build_work_items(config);
    let items = &items;
    let jobs = config.jobs.max(1).min(items.len());
    let slots: Mutex<Vec<Option<Vec<EpisodeReceipt>>>> = Mutex::new((0..items.len()).map(|_| None).collect());
    let queue: Mutex<VecDeque<usize>> = Mutex::new((0..items.len()).collect());
    let provenance: Mutex<(Option<String>, Option<String>)> = Mutex::new((None, None));
    let spawn_error: Mutex<Option<String>> = Mutex::new(None);
    std::thread::scope(|scope| {
        for slot in 0..jobs {
            let (slots, queue, provenance, spawn_error) = (&slots, &queue, &provenance, &spawn_error);
            scope.spawn(move || {
                let mut worker = if config.self_check {
                    None
                } else {
                    match spawn_eval_worker_slot(
                        &config.model, config.cartridge.as_deref(), config.worker_cmd.as_deref(),
                        config.trace_jsonl.as_deref(), slot, jobs,
                    ) {
                        Ok(worker) => Some(worker),
                        Err(error) => {
                            *spawn_error.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(format!("{error:#}"));
                            return;
                        }
                    }
                };
                if let Some(worker) = worker.as_ref() {
                    let mut captured = provenance.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                    if captured.1.is_none() {
                        *captured = (worker.provenance.cartridge_path.clone(), worker.provenance.cartridge_sha256.clone());
                    }
                }
                loop {
                    let Some(index) = queue.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).pop_front() else {
                        break;
                    };
                    let mut source = match worker.as_mut() {
                        Some(worker) => MatrixTurnSource::Live(worker),
                        None => MatrixTurnSource::Scripted,
                    };
                    let receipts = match &items[index] {
                        Work::Read(cell) => vec![run_query_episode(&mut source, cell, config, slot)],
                        Work::Governance(cell) => vec![run_governance_episode(&mut source, cell, config, slot)],
                        Work::Repl(session) => vec![run_repl_episode(&mut source, session, config, slot)],
                    };
                    slots.lock().unwrap_or_else(|poisoned| poisoned.into_inner())[index] = Some(receipts);
                }
            });
        }
    });
    if let Some(error) = spawn_error.into_inner().unwrap_or_else(|poisoned| poisoned.into_inner()) {
        bail!("failed to start a sql-matrix worker: {error}");
    }
    let receipts: Vec<EpisodeReceipt> = slots
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .into_iter()
        .flatten()
        .flatten()
        .collect();
    let (worker_cartridge_path, cartridge_sha256) = provenance.into_inner().unwrap_or_else(|poisoned| poisoned.into_inner());
    let meta = ReportMeta {
        model_id: normalize_model_identifier(&config.model),
        cartridge_path: worker_cartridge_path.or_else(|| config.cartridge.as_ref().map(|path| path.display().to_string())),
        cartridge_sha256,
        seed: config.seed,
        jobs,
        max_turns: config.max_turns,
        self_check: config.self_check,
    };
    Ok(SqlMatrixReport::assemble(meta, started.elapsed().as_secs(), receipts, build_failures))
}
