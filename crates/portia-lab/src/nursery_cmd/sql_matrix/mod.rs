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
//! Per-cell execution lives in [`episodes`], [`env`], [`scripts`], and [`verdicts`]; this module
//! owns configuration, deterministic stratified sampling, and the `tokio` worker-pool scheduler.

pub(in crate::nursery_cmd) mod env;
pub(in crate::nursery_cmd) mod episodes;
pub mod report;
mod report_wire;
pub(in crate::nursery_cmd) mod scripts;
#[cfg(test)]
mod tests;
pub(in crate::nursery_cmd) mod verdicts;

pub use self::episodes::{episode_turn_budget, wave_reset_model_session};
pub use self::report::*;

use self::env::MatrixWaveObservation;
use self::episodes::{run_governance_episode, run_query_episode, run_repl_episode};
use self::scripts::MatrixTurnSource;
pub(in crate::nursery_cmd) use crate::worker_pool::worker_slot_trace_jsonl;
use crate::worker_pool::{prewarm_workers, run_on_lab_runtime, run_with_prewarmed_workers};
use anyhow::{Context, Result};
use portia_compiler::model_identity::{normalize_model_identifier, WorkerLaunchOptions};
use portia_nursery::nursery_scenario::SqlQueryShape;
use portia_nursery::sql_matrix::world::WorldSpec;
use portia_nursery::sql_matrix::{
    build_balanced_sql_eval_matrix, DmlEpisode, FinalStatus, MatrixVerdict, QueryEpisode,
    ReplSession, BALANCED_SCHEMA_WIDTHS,
};
use portia_runtime::{
    resolve_default_cartridge_label_for_model, spawn_configured_worker, StdioQwenWorkerClient,
};
use std::collections::BTreeMap;
use std::path::PathBuf;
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

/// Run one `sql-matrix` sweep across pre-warmed `tokio` worker slots and return the aggregated report.
pub fn run_sql_matrix(config: &SqlMatrixRunConfig) -> Result<SqlMatrixReport> {
    let started = Instant::now();
    let (items, build_failures) = build_work_items(config);
    let jobs = config.jobs.max(1).min(items.len().max(1));
    let spawn_cfg = config.clone();
    let run_cfg = config.clone();

    let (receipts, (worker_cartridge_path, cartridge_sha256)) =
        run_on_lab_runtime(async move {
            let workers = prewarm_workers(jobs, move |slot, total_jobs| {
                if spawn_cfg.self_check {
                    Ok(None)
                } else {
                    spawn_eval_worker_slot(
                        &spawn_cfg.model,
                        spawn_cfg.cartridge.as_deref(),
                        spawn_cfg.worker_cmd.as_deref(),
                        spawn_cfg.trace_jsonl.as_deref(),
                        slot,
                        total_jobs,
                    )
                    .map(Some)
                    .context("failed to start a sql-matrix worker")
                }
            })
            .await?;

            let provenance = workers
                .iter()
                .find_map(|(_, w)| {
                    w.as_ref().map(|live| {
                        (
                            live.provenance.cartridge_path.clone(),
                            live.provenance.cartridge_sha256.clone(),
                        )
                    })
                })
                .unwrap_or((None, None));

            let (outputs, _returned) =
                run_with_prewarmed_workers(workers, items, move |worker, slot, item| {
                    let mut source = worker
                        .as_mut()
                        .map_or(MatrixTurnSource::Scripted, MatrixTurnSource::Live);
                    let receipt = match &item {
                        Work::Read(cell) => run_query_episode(&mut source, cell, &run_cfg, slot),
                        Work::Governance(cell) => {
                            run_governance_episode(&mut source, cell, &run_cfg, slot)
                        }
                        Work::Repl(session) => {
                            run_repl_episode(&mut source, session, &run_cfg, slot)
                        }
                    };
                    Ok(receipt)
                })
                .await?;

            Ok((outputs, provenance))
        })?;

    let meta = ReportMeta {
        model_id: normalize_model_identifier(&config.model),
        cartridge_path: worker_cartridge_path
            .or_else(|| config.cartridge.as_ref().map(|path| path.display().to_string())),
        cartridge_sha256,
        seed: config.seed,
        jobs,
        max_turns: config.max_turns,
        self_check: config.self_check,
    };
    Ok(SqlMatrixReport::assemble(
        meta,
        started.elapsed().as_secs(),
        receipts,
        build_failures,
    ))
}
