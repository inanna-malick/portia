//! Compact `<= 200`-token `portia-lab trace {status, tree, flares, sql}` explorer (`D1`)
//! querying `{anchors.parquet, expert_fires.parquet, attn_spans.parquet}` alongside `trace.sqlite`
//! and `turns_stream.jsonl` via `scripts/inkling_lab/trace_queries.py` (`turns_v`, `episodes_v`).

use clap::Subcommand;
use portia_compiler::model_identity::resolve_default_worker_python;
use portia_core::exo::ParquetSafetensorsBundlePaths;
use portia_exo::scheduler::estimate_charter_tokens;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use thiserror::Error;

/// Hard upper bound (`<= 200` estimated BPE tokens) on rendered `portia-lab trace` CLI tables (`D1`).
pub const MAX_TRACE_CLI_TOKENS: usize = 200;

/// Environment variable overriding path resolution for `scripts/inkling_lab/trace_queries.py`.
pub const PORTIA_TRACE_QUERIES_PY_ENV: &str = "PORTIA_TRACE_QUERIES_PY";

const TRACE_QUERIES_REL_PATH: &str = "scripts/inkling_lab/trace_queries.py";
const INTERNAL_TOKEN_BUDGET: usize = 180;
const MAX_CELL_CHARS: usize = 28;

/// Typed `thiserror` v2 error hierarchy for `portia-lab trace`.
#[derive(Debug, Error)]
pub enum TraceCliError {
    #[error(
        "no Parquet (`anchors.parquet`), SQLite (`trace.sqlite`), or JSONL (`turns_stream.jsonl`) trace artifacts found under {searched}"
    )]
    NoTraceArtifacts { searched: String },
    #[error("failed locating `scripts/inkling_lab/trace_queries.py` ({detail})")]
    ScriptNotFound { detail: String },
    #[error("failed invoking Python DuckDB runner ({python_bin}): {detail}")]
    PythonExec { python_bin: String, detail: String },
    #[error("DuckDB trace query failed: {detail}")]
    QueryFailed { detail: String },
    #[error("malformed JSON payload from Python DuckDB bridge: {0}")]
    BridgeJson(#[from] serde_json::Error),
}

/// Discovered trace artifacts mounted into the in-process DuckDB query session.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TraceDataSources {
    pub bundle_dir: Option<PathBuf>,
    pub anchors_parquet: Option<PathBuf>,
    pub expert_fires_parquet: Option<PathBuf>,
    pub attn_spans_parquet: Option<PathBuf>,
    pub sqlite_db: Option<PathBuf>,
    pub turns_jsonl: Option<PathBuf>,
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
            let bundle = ParquetSafetensorsBundlePaths::from_bundle_dir(dir);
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
            let cand_jsonl = dir.join("turns_stream.jsonl");
            if jsonl.is_none() && cand_jsonl.is_file() {
                out.turns_jsonl = Some(cand_jsonl);
            }
        }

        if let Some(db) = sqlite_db {
            if db.is_file() {
                out.sqlite_db = Some(db.to_path_buf());
            }
        }
        if let Some(jl) = jsonl {
            if jl.is_file() {
                out.turns_jsonl = Some(jl.to_path_buf());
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
    pub const fn has_any_artifact(&self) -> bool {
        self.anchors_parquet.is_some()
            || self.expert_fires_parquet.is_some()
            || self.attn_spans_parquet.is_some()
            || self.sqlite_db.is_some()
            || self.turns_jsonl.is_some()
    }
}

/// CLI subcommands under `portia-lab trace`.
#[derive(Subcommand, Debug, Clone)]
pub enum TraceSubcommand {
    /// Render compact pass-rate and turn-count summary (`<= 200` tokens).
    Status {
        /// Bundle directory containing `*.parquet`, `trace.sqlite`, or `turns_stream.jsonl`.
        #[arg(long, visible_alias = "dir")]
        bundle_dir: Option<PathBuf>,
        /// Optional explicit `trace.sqlite` path.
        #[arg(long)]
        sqlite_db: Option<PathBuf>,
        /// Optional explicit `turns_stream.jsonl` path.
        #[arg(long)]
        jsonl: Option<PathBuf>,
    },
    /// Render recursive actor supervision tree (`WITH RECURSIVE`) for `--task <ID>` (`<= 200` tokens).
    Tree {
        /// Task identifier (or episode identifier) to inspect.
        #[arg(long)]
        task: String,
        /// Bundle directory containing `*.parquet`, `trace.sqlite`, or `turns_stream.jsonl`.
        #[arg(long, visible_alias = "dir")]
        bundle_dir: Option<PathBuf>,
        /// Optional explicit `trace.sqlite` path.
        #[arg(long)]
        sqlite_db: Option<PathBuf>,
        /// Optional explicit `turns_stream.jsonl` path.
        #[arg(long)]
        jsonl: Option<PathBuf>,
    },
    /// Surface high `Visit-41` lag-4 cosine ruts (`>= 0.98`), `L23` goal-clause attention drops, and unverified merges (`<= 200` tokens).
    Flares {
        /// Bundle directory containing `*.parquet`, `trace.sqlite`, or `turns_stream.jsonl`.
        #[arg(long, visible_alias = "dir")]
        bundle_dir: Option<PathBuf>,
        /// Optional explicit `trace.sqlite` path.
        #[arg(long)]
        sqlite_db: Option<PathBuf>,
        /// Optional explicit `turns_stream.jsonl` path.
        #[arg(long)]
        jsonl: Option<PathBuf>,
        /// Whitened `Visit-41` lag-`1..4` cosine threshold flagging debugging ruts.
        #[arg(long, default_value_t = 0.98)]
        rut_cos_threshold: f64,
        /// `L23` goal-clause attention mass floor below which a clause-drop flare fires.
        #[arg(long, default_value_t = 0.05)]
        clause_attn_floor: f64,
    },
    /// Execute an arbitrary DuckDB SQL query against mounted `anchors`, `expert_fires`, `attn_spans`, `exo_episodes`, `exo_turns`, `turns_jsonl`, `turns_v`, and `episodes_v` views (`<= 200` tokens).
    Sql {
        /// DuckDB SQL query string.
        query: String,
        /// Bundle directory containing `*.parquet`, `trace.sqlite`, or `turns_stream.jsonl`.
        #[arg(long, visible_alias = "dir")]
        bundle_dir: Option<PathBuf>,
        /// Optional explicit `trace.sqlite` path.
        #[arg(long)]
        sqlite_db: Option<PathBuf>,
        /// Optional explicit `turns_stream.jsonl` path.
        #[arg(long)]
        jsonl: Option<PathBuf>,
        /// Maximum rows before compact footer truncation.
        #[arg(long, default_value_t = 16)]
        max_rows: usize,
    },
}

#[derive(Debug, Deserialize)]
struct PythonBridgeTablePayload {
    #[serde(default)]
    banner: Option<String>,
    columns: Vec<String>,
    rows: Vec<Vec<String>>,
    #[serde(default)]
    total_rows: usize,
}

/// Locate `scripts/inkling_lab/trace_queries.py` cleanly via `PORTIA_TRACE_QUERIES_PY` override,
/// `CARGO_MANIFEST_DIR`, or current working directory / executable ancestors (`0` `.unwrap()`).
pub fn resolve_trace_queries_script() -> Result<PathBuf, TraceCliError> {
    if let Ok(raw_override) = std::env::var(PORTIA_TRACE_QUERIES_PY_ENV) {
        let trimmed = raw_override.trim();
        if !trimmed.is_empty() {
            let candidate = PathBuf::from(trimmed);
            if candidate.is_file() {
                return Ok(candidate);
            }
            return Err(TraceCliError::ScriptNotFound {
                detail: format!(
                    "{PORTIA_TRACE_QUERIES_PY_ENV}={trimmed:?} does not point to an existing file"
                ),
            });
        }
    }

    let manifest_candidate =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../").join(TRACE_QUERIES_REL_PATH);
    if manifest_candidate.is_file() {
        return Ok(manifest_candidate);
    }

    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors() {
            let candidate = ancestor.join(TRACE_QUERIES_REL_PATH);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }

    if let Ok(exe_path) = std::env::current_exe() {
        for ancestor in exe_path.ancestors() {
            let candidate = ancestor.join(TRACE_QUERIES_REL_PATH);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }

    Err(TraceCliError::ScriptNotFound {
        detail: format!(
            "searched {PORTIA_TRACE_QUERIES_PY_ENV}, {}, and current_dir/current_exe ancestors",
            manifest_candidate.display()
        ),
    })
}

fn truncate_cell(raw: &str, max_chars: usize) -> String {
    let single_line: String = raw
        .chars()
        .map(|c| match c {
            '\n' | '\r' | '\t' | '|' => ' ',
            other => other,
        })
        .collect();
    let trimmed = if single_line.contains("+- ") {
        single_line.trim_end()
    } else {
        single_line.trim()
    };
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let keep = max_chars.saturating_sub(2).max(1);
    let prefix: String = trimmed.chars().take(keep).collect();
    format!("{prefix}..")
}

fn render_compact_markdown_table(payload: &PythonBridgeTablePayload) -> String {
    let mut out = String::new();
    if let Some(ref banner) = payload.banner {
        out.push_str(banner.trim());
        out.push('\n');
    }

    if payload.columns.is_empty() {
        out.push_str("(0 columns)\n");
        return out;
    }

    let cols: Vec<String> = payload
        .columns
        .iter()
        .take(7)
        .map(|c| truncate_cell(c, 16))
        .collect();
    let col_count = cols.len();

    let header = format!("| {} |\n", cols.join(" | "));
    let sep = format!(
        "| {} |\n",
        (0..col_count).map(|_| "---").collect::<Vec<_>>().join(" | ")
    );
    out.push_str(&header);
    out.push_str(&sep);

    if payload.rows.is_empty() {
        let empty_row = format!(
            "| {} |\n",
            std::iter::once("(0 rows)")
                .chain(std::iter::repeat_n("-", col_count.saturating_sub(1)))
                .collect::<Vec<_>>()
                .join(" | ")
        );
        out.push_str(&empty_row);
        return out;
    }

    let mut emitted_rows = 0usize;
    for row in &payload.rows {
        let cells: Vec<String> = (0..col_count)
            .map(|idx| {
                row.get(idx)
                    .map_or_else(|| "-".to_string(), |v| truncate_cell(v, MAX_CELL_CHARS))
            })
            .collect();
        let line = format!("| {} |\n", cells.join(" | "));
        let reserve_footer = format!("... (+{} rows)\n", payload.total_rows);
        let candidate = format!("{out}{line}{reserve_footer}");
        if emitted_rows >= 1 && estimate_charter_tokens(&candidate) > INTERNAL_TOKEN_BUDGET {
            break;
        }
        out.push_str(&line);
        emitted_rows += 1;
    }

    let remaining = payload.total_rows.saturating_sub(emitted_rows);
    if remaining > 0 {
        out.push_str(&format!("... (+{remaining} rows)\n"));
    }

    // Final hard clamp if a single wide row still nudged near `MAX_TRACE_CLI_TOKENS`.
    while estimate_charter_tokens(&out) > MAX_TRACE_CLI_TOKENS && out.len() > 32 {
        out.pop();
    }
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

fn run_python_duckdb_bridge(
    sources: &TraceDataSources,
    mode: &str,
    arg1: &str,
    arg2: &str,
) -> Result<String, TraceCliError> {
    let trace_queries_py = resolve_trace_queries_script()?;
    let python_bin = resolve_default_worker_python(Some(&trace_queries_py));

    let opt_str = |p: &Option<PathBuf>| -> String {
        p.as_ref()
            .map_or_else(String::new, |pb| pb.to_string_lossy().into_owned())
    };

    let out = Command::new(&python_bin)
        .arg(&trace_queries_py)
        .args([
            mode,
            &opt_str(&sources.anchors_parquet),
            &opt_str(&sources.expert_fires_parquet),
            &opt_str(&sources.attn_spans_parquet),
            &opt_str(&sources.sqlite_db),
            &opt_str(&sources.turns_jsonl),
            arg1,
            arg2,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| TraceCliError::PythonExec {
            python_bin: python_bin.clone(),
            detail: e.to_string(),
        })?;

    if !out.status.success() {
        let stderr_txt = String::from_utf8_lossy(&out.stderr);
        return Err(TraceCliError::QueryFailed {
            detail: stderr_txt.trim().to_string(),
        });
    }

    let stdout_txt = String::from_utf8_lossy(&out.stdout);
    let payload: PythonBridgeTablePayload = serde_json::from_str(stdout_txt.trim())?;
    Ok(render_compact_markdown_table(&payload))
}

/// Execute a `portia-lab trace {status, tree, flares, sql}` command and return the rendered
/// `<= 200`-token Markdown table (`D1`).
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
