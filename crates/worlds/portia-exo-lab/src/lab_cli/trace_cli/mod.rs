//! Compact `<= 198`-token `portia-lab trace {status, tree, flares, phenomena, bisect, html, sql}`
//! explorer (`D1`) querying `{anchors.parquet, expert_fires.parquet, attn_spans.parquet}` alongside
//! `trace.sqlite`, `turns_stream.jsonl`, `<report>.episodes.jsonl`, `failures.jsonl`, and
//! `vcs_replay.jj.tar.gz` archives.

use crate::gym_cmd::{
    bisect_jj_milestones, extract_jj_milestones_from_turns, restore_jj_replay_archive,
    GymTraceDeck, JjMilestoneNode, JJ_REPLAY_ARCHIVE_FILENAME,
};
use crate::worker_pool::run_on_lab_runtime;
use clap::Subcommand;
use portia_compiler::model_identity::resolve_default_worker_python;
use portia_core::exo::ParquetSafetensorsBundlePaths;
use portia_exo::sandbox::{
    list_local_jj_op_log_ids, GuestBashRequest, GuestOp, GuestOpReply, InProcessGuestPort,
    JjSandbox,
};
use portia_exo::scheduler::{estimate_charter_tokens, ActorTurnStreamRecord};
use portia_exo::{ActorId, TurnId, WorkspaceLease};
use serde::Deserialize;
use sqlx::Row;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use thiserror::Error;

/// Hard upper bound (`<= 198` estimated BPE tokens, strictly `< 200`) on rendered `portia-lab trace` CLI tables (`D1`).
pub const MAX_TRACE_CLI_TOKENS: usize = 198;

/// Environment variable overriding path resolution for `scripts/inkling_lab/trace_queries.py`.
pub const PORTIA_TRACE_QUERIES_PY_ENV: &str = "PORTIA_TRACE_QUERIES_PY";

const TRACE_QUERIES_REL_PATH: &str = "scripts/inkling_lab/trace_queries.py";
const INTERNAL_TOKEN_BUDGET: usize = 178;
const MAX_CELL_CHARS: usize = 28;

/// Typed `thiserror` v2 error hierarchy for `portia-lab trace`.
#[derive(Debug, Error)]
pub enum TraceCliError {
    #[error(
        "no Parquet (`anchors.parquet`), SQLite (`trace.sqlite`), or JSONL (`turns_stream.jsonl` / `*.episodes.jsonl` / `failures.jsonl`) trace artifacts found under {searched}"
    )]
    NoTraceArtifacts { searched: String },
    #[error("failed locating `scripts/inkling_lab/trace_queries.py` ({detail})")]
    ScriptNotFound { detail: String },
    #[error("failed invoking Python DuckDB runner ({python_bin}): {detail}")]
    PythonExec { python_bin: String, detail: String },
    #[error("DuckDB trace query failed: {detail}")]
    QueryFailed { detail: String },
    #[error("offline `jj` replay bisection failed: {detail}")]
    BisectFailed { detail: String },
    #[error("malformed JSON payload from Python DuckDB bridge: {0}")]
    BridgeJson(#[from] serde_json::Error),
}

fn discover_jsonl_artifacts_in_dir(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for exact in ["turns_stream.jsonl", "episodes.jsonl", "failures.jsonl"] {
        let cand = dir.join(exact);
        if cand.is_file() {
            found.push(cand);
        }
    }
    if let Ok(entries) = std::fs::read_dir(dir) {
        let mut extra: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.file_name().and_then(|s| s.to_str()).is_some_and(|n| {
                        n.ends_with(".episodes.jsonl") || n.ends_with(".failures.jsonl")
                    })
            })
            .collect();
        extra.sort();
        for p in extra {
            if !found.contains(&p) {
                found.push(p);
            }
        }
    }
    found
}

/// Discovered trace artifacts mounted into the in-process DuckDB query session.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TraceDataSources {
    pub bundle_dir: Option<PathBuf>,
    pub anchors_parquet: Option<PathBuf>,
    pub expert_fires_parquet: Option<PathBuf>,
    pub attn_spans_parquet: Option<PathBuf>,
    pub sqlite_db: Option<PathBuf>,
    pub jsonl_files: Vec<PathBuf>,
}

impl TraceDataSources {
    pub fn resolve(
        bundle_dir: Option<&Path>,
        sqlite_db: Option<&Path>,
        jsonl: Option<&Path>,
    ) -> Result<Self, TraceCliError> {
        let mut out = Self {
            bundle_dir: bundle_dir.map(Path::to_path_buf),
            ..Self::default()
        };

        if let Some(dir) = bundle_dir {
            let nested_bundle_dir = dir.join("bundle");
            let parquet_root = if !ParquetSafetensorsBundlePaths::from_bundle_dir(dir)
                .anchors_parquet
                .is_file()
                && ParquetSafetensorsBundlePaths::from_bundle_dir(&nested_bundle_dir)
                    .anchors_parquet
                    .is_file()
            {
                out.bundle_dir = Some(nested_bundle_dir.clone());
                nested_bundle_dir.as_path()
            } else {
                dir
            };
            let bundle = ParquetSafetensorsBundlePaths::from_bundle_dir(parquet_root);
            if bundle.anchors_parquet.is_file() {
                out.anchors_parquet = Some(bundle.anchors_parquet);
            }
            if bundle.expert_fires_parquet.is_file() {
                out.expert_fires_parquet = Some(bundle.expert_fires_parquet);
            }
            if bundle.attn_spans_parquet.is_file() {
                out.attn_spans_parquet = Some(bundle.attn_spans_parquet);
            }
            let cand_sqlite = dir.join("trace.sqlite");
            if sqlite_db.is_none() && cand_sqlite.is_file() {
                out.sqlite_db = Some(cand_sqlite);
            }
            if jsonl.is_none() {
                out.jsonl_files = discover_jsonl_artifacts_in_dir(dir);
            }
        }

        if let Some(db) = sqlite_db {
            if db.is_file() {
                out.sqlite_db = Some(db.to_path_buf());
            }
        }
        if let Some(jl) = jsonl {
            if jl.is_file() {
                out.jsonl_files = vec![jl.to_path_buf()];
            }
        }

        if !out.has_any_artifact() && bundle_dir.is_none() && sqlite_db.is_none() && jsonl.is_none()
        {
            if let Ok(cwd) = std::env::current_dir() {
                return Self::resolve(Some(&cwd), None, None);
            }
        }

        if !out.has_any_artifact() {
            let searched = format!(
                "bundle_dir={:?}, sqlite_db={:?}, jsonl={:?}",
                bundle_dir, sqlite_db, jsonl
            );
            return Err(TraceCliError::NoTraceArtifacts { searched });
        }
        Ok(out)
    }

    #[must_use]
    pub fn has_any_artifact(&self) -> bool {
        self.anchors_parquet.is_some()
            || self.expert_fires_parquet.is_some()
            || self.attn_spans_parquet.is_some()
            || self.sqlite_db.is_some()
            || !self.jsonl_files.is_empty()
    }
}

/// CLI subcommands under `portia-lab trace`.
#[derive(Subcommand, Debug, Clone)]
pub enum TraceSubcommand {
    /// Render compact pass-rate and turn-count summary (`<= 198` tokens).
    Status {
        /// Bundle directory containing `*.parquet`, `trace.sqlite`, `turns_stream.jsonl`, or `*.episodes.jsonl`.
        #[arg(long, visible_aliases = ["dir", "run-dir"])]
        bundle_dir: Option<PathBuf>,
        /// Optional explicit `trace.sqlite` path.
        #[arg(long)]
        sqlite_db: Option<PathBuf>,
        /// Optional explicit JSONL path (`turns_stream.jsonl`, `<report>.episodes.jsonl`, or `failures.jsonl`).
        #[arg(long)]
        jsonl: Option<PathBuf>,
    },
    /// Render recursive actor supervision tree (`WITH RECURSIVE`) for `--task <ID>` (`<= 198` tokens).
    Tree {
        /// Task identifier (or episode identifier) to inspect.
        #[arg(long)]
        task: String,
        /// Bundle directory containing `*.parquet`, `trace.sqlite`, or JSONL traces.
        #[arg(long, visible_aliases = ["dir", "run-dir"])]
        bundle_dir: Option<PathBuf>,
        /// Optional explicit `trace.sqlite` path.
        #[arg(long)]
        sqlite_db: Option<PathBuf>,
        /// Optional explicit JSONL path.
        #[arg(long)]
        jsonl: Option<PathBuf>,
    },
    /// Surface high `Visit-41` lag-4 cosine ruts, absolute/relative `L23` goal-clause attention drops, and unverified merges (`<= 198` tokens).
    Flares {
        /// Bundle directory containing `*.parquet`, `trace.sqlite`, or JSONL traces.
        #[arg(long, visible_aliases = ["dir", "run-dir"])]
        bundle_dir: Option<PathBuf>,
        /// Optional explicit `trace.sqlite` path.
        #[arg(long)]
        sqlite_db: Option<PathBuf>,
        /// Optional explicit JSONL path.
        #[arg(long)]
        jsonl: Option<PathBuf>,
        /// Whitened `Visit-41` lag-`1..4` cosine threshold flagging debugging ruts.
        #[arg(long, default_value_t = 0.98)]
        rut_cos_threshold: f64,
        /// `L23` goal-clause attention mass floor below which a clause-drop flare fires (alongside relative drops).
        #[arg(long, default_value_t = 0.05)]
        clause_attn_floor: f64,
    },
    /// Group trace anomalies into orthogonal phenomenon buckets (`v41_rut`, `l23_clause_drop`, `premature_respond_bounce`, `subagent_merge_unverified`, `tool_bounce_or_miss`, `truncated_turn`).
    Phenomena {
        /// Bundle directory containing `*.parquet`, `trace.sqlite`, or JSONL traces.
        #[arg(long, visible_aliases = ["dir", "run-dir"])]
        bundle_dir: Option<PathBuf>,
        /// Optional explicit `trace.sqlite` path.
        #[arg(long)]
        sqlite_db: Option<PathBuf>,
        /// Optional explicit JSONL path.
        #[arg(long)]
        jsonl: Option<PathBuf>,
    },
    /// Offline `O(log_2 M)` `jj` milestone bisection over `vcs_replay.jj.tar.gz` (`restore_jj_replay_archive` + `bisect_jj_milestones`).
    Bisect {
        /// Shell command evaluated inside the restored workspace (`exit 0` = invariant holds).
        #[arg(long, visible_alias = "cmd")]
        check_cmd: String,
        /// Explicit path to `vcs_replay.jj.tar.gz` (auto-discovered under `--dir` when omitted).
        #[arg(long)]
        archive: Option<PathBuf>,
        /// Optional attempt (`episode_id` UUID) or unambiguous `task_id` selector.
        #[arg(long, visible_aliases = ["attempt-id", "episode-id"])]
        task: Option<String>,
        /// Bundle/run directory containing `vcs_replay.jj.tar.gz` and `trace.sqlite` / `turns_stream.jsonl`.
        #[arg(long, visible_aliases = ["dir", "run-dir"])]
        bundle_dir: Option<PathBuf>,
        /// Optional explicit `trace.sqlite` path.
        #[arg(long)]
        sqlite_db: Option<PathBuf>,
        /// Optional explicit JSONL trace path.
        #[arg(long)]
        jsonl: Option<PathBuf>,
        /// Invert predicate polarity (`exit 0` treated as target failure instead of passing baseline).
        #[arg(long)]
        invert: bool,
    },
    /// Render a standalone XSS-safe interactive SVG/HTML supervision & turn-flare timeline.
    Html {
        /// Destination `.html` report path.
        #[arg(long, visible_alias = "out", default_value = "trace_timeline.html")]
        out_html: PathBuf,
        /// Optional attempt (`episode_id` UUID) or unambiguous `task_id` selector.
        #[arg(long, visible_aliases = ["attempt-id", "episode-id"])]
        task: Option<String>,
        /// Bundle directory containing `*.parquet`, `trace.sqlite`, or JSONL traces.
        #[arg(long, visible_aliases = ["dir", "run-dir"])]
        bundle_dir: Option<PathBuf>,
        /// Optional explicit `trace.sqlite` path.
        #[arg(long)]
        sqlite_db: Option<PathBuf>,
        /// Optional explicit JSONL path.
        #[arg(long)]
        jsonl: Option<PathBuf>,
    },
    /// Execute a read-only sandboxed DuckDB `SELECT` query against mounted `anchors`, `expert_fires`, `attn_spans`, `exo_episodes`, `exo_turns`, `turns_jsonl`, `turns_v`, `episodes_v`, and `phenomena_v` views (`<= 198` tokens).
    Sql {
        /// Read-only DuckDB `SELECT` / `WITH` / `DESCRIBE` query string.
        query: String,
        /// Bundle directory containing `*.parquet`, `trace.sqlite`, or JSONL traces.
        #[arg(long, visible_aliases = ["dir", "run-dir"])]
        bundle_dir: Option<PathBuf>,
        /// Optional explicit `trace.sqlite` path.
        #[arg(long)]
        sqlite_db: Option<PathBuf>,
        /// Optional explicit JSONL path.
        #[arg(long)]
        jsonl: Option<PathBuf>,
        /// Maximum rows before compact footer truncation.
        #[arg(long, default_value_t = 16)]
        max_rows: usize,
    },
}

/// Execute a `portia-lab trace {status, tree, flares, phenomena, bisect, html, sql}` command and
/// return the rendered `<= 198`-token Markdown table (`D1`).
pub fn render_trace_subcommand(action: &TraceSubcommand) -> Result<String, TraceCliError> {
    match action {
        TraceSubcommand::Status {
            bundle_dir,
            sqlite_db,
            jsonl,
        } => {
            let sources = TraceDataSources::resolve(
                bundle_dir.as_deref(),
                sqlite_db.as_deref(),
                jsonl.as_deref(),
            )?;
            run_python_duckdb_bridge(&sources, "status", "", "")
        }
        TraceSubcommand::Tree {
            task,
            bundle_dir,
            sqlite_db,
            jsonl,
        } => {
            let sources = TraceDataSources::resolve(
                bundle_dir.as_deref(),
                sqlite_db.as_deref(),
                jsonl.as_deref(),
            )?;
            run_python_duckdb_bridge(&sources, "tree", task, "")
        }
        TraceSubcommand::Flares {
            bundle_dir,
            sqlite_db,
            jsonl,
            rut_cos_threshold,
            clause_attn_floor,
        } => {
            let sources = TraceDataSources::resolve(
                bundle_dir.as_deref(),
                sqlite_db.as_deref(),
                jsonl.as_deref(),
            )?;
            run_python_duckdb_bridge(
                &sources,
                "flares",
                &rut_cos_threshold.to_string(),
                &clause_attn_floor.to_string(),
            )
        }
        TraceSubcommand::Phenomena {
            bundle_dir,
            sqlite_db,
            jsonl,
        } => {
            let sources = TraceDataSources::resolve(
                bundle_dir.as_deref(),
                sqlite_db.as_deref(),
                jsonl.as_deref(),
            )?;
            run_python_duckdb_bridge(&sources, "phenomena", "", "")
        }
        TraceSubcommand::Bisect {
            check_cmd,
            archive,
            task,
            bundle_dir,
            sqlite_db,
            jsonl,
            invert,
        } => run_trace_bisect_subcommand(
            check_cmd,
            archive.as_deref(),
            task.as_deref(),
            bundle_dir.as_deref(),
            sqlite_db.as_deref(),
            jsonl.as_deref(),
            *invert,
        ),
        TraceSubcommand::Html {
            out_html,
            task,
            bundle_dir,
            sqlite_db,
            jsonl,
        } => {
            let sources = TraceDataSources::resolve(
                bundle_dir.as_deref(),
                sqlite_db.as_deref(),
                jsonl.as_deref(),
            )?;
            run_python_duckdb_bridge(
                &sources,
                "html",
                &out_html.to_string_lossy(),
                task.as_deref().unwrap_or(""),
            )
        }
        TraceSubcommand::Sql {
            query,
            bundle_dir,
            sqlite_db,
            jsonl,
            max_rows,
        } => {
            let sources = TraceDataSources::resolve(
                bundle_dir.as_deref(),
                sqlite_db.as_deref(),
                jsonl.as_deref(),
            )?;
            run_python_duckdb_bridge(&sources, "sql", query, &max_rows.max(&1).to_string())
        }
    }
}

mod query;
pub use query::resolve_trace_queries_script;
use query::{render_compact_markdown_table, run_python_duckdb_bridge, PythonBridgeTablePayload};
mod attempts;
use attempts::{
    collect_jsonl_bisect_attempts, infer_task_id_from_attempt_id, select_unique_bisect_attempt,
    ObservedBisectAttempt,
};
mod bisect;
use bisect::run_trace_bisect_subcommand;
