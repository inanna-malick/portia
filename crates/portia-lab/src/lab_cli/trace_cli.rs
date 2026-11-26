//! Compact `<= 198`-token `portia-lab trace {status, tree, flares, phenomena, bisect, html, sql}`
//! explorer (`D1`) querying `{anchors.parquet, expert_fires.parquet, attn_spans.parquet}` alongside
//! `trace.sqlite`, `turns_stream.jsonl`, `<report>.episodes.jsonl`, `failures.jsonl`, and
//! `vcs_replay.jj.tar.gz` archives.

use crate::gym_cmd::{
    bisect_jj_milestones, extract_jj_milestones_from_turns, load_turn_records_from_jsonl_file,
    restore_jj_replay_archive, GymTraceDeck, JjMilestoneNode, JJ_REPLAY_ARCHIVE_FILENAME,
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
        /// Optional task or episode identifier filter.
        #[arg(long)]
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
        /// Optional task or episode identifier filter.
        #[arg(long)]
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

    let manifest_candidate = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../")
        .join(TRACE_QUERIES_REL_PATH);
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

fn render_compact_markdown_table(payload: &PythonBridgeTablePayload, max_columns: usize) -> String {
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
        .take(max_columns)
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
    let jsonl_arg = if sources.jsonl_files.is_empty() {
        String::new()
    } else {
        serde_json::to_string(&sources.jsonl_files)?
    };

    let out = Command::new(&python_bin)
        .arg(&trace_queries_py)
        .args([
            mode,
            &opt_str(&sources.anchors_parquet),
            &opt_str(&sources.expert_fires_parquet),
            &opt_str(&sources.attn_spans_parquet),
            &opt_str(&sources.sqlite_db),
            &jsonl_arg,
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
    let max_columns = if mode == "status" { 8 } else { 7 };
    Ok(render_compact_markdown_table(&payload, max_columns))
}

fn resolve_replay_archive_path(
    explicit_archive: Option<&Path>,
    bundle_dir: Option<&Path>,
    task: Option<&str>,
) -> Result<PathBuf, TraceCliError> {
    if let Some(arch) = explicit_archive {
        if arch.is_file() {
            return Ok(arch.to_path_buf());
        }
        return Err(TraceCliError::BisectFailed {
            detail: format!("--archive {} does not exist", arch.display()),
        });
    }
    if let Some(dir) = bundle_dir {
        let direct = dir.join(JJ_REPLAY_ARCHIVE_FILENAME);
        if direct.is_file() {
            return Ok(direct);
        }
        if let Some(tid) = task {
            let task_patch = dir
                .join("gym_patches")
                .join(tid)
                .join(JJ_REPLAY_ARCHIVE_FILENAME);
            if task_patch.is_file() {
                return Ok(task_patch);
            }
            let sub = dir.join(tid).join(JJ_REPLAY_ARCHIVE_FILENAME);
            if sub.is_file() {
                return Ok(sub);
            }
        }
        let gym_patches = dir.join("gym_patches");
        if let Ok(entries) = std::fs::read_dir(&gym_patches) {
            for entry in entries.flatten() {
                let cand = entry.path().join(JJ_REPLAY_ARCHIVE_FILENAME);
                if cand.is_file() {
                    return Ok(cand);
                }
            }
        }
    }
    Err(TraceCliError::BisectFailed {
        detail: format!(
            "could not locate {JJ_REPLAY_ARCHIVE_FILENAME} (pass --archive <PATH> or --dir <RUN_DIR>)"
        ),
    })
}

fn fallback_milestones_from_jj_op_log(ws_root: &Path) -> Vec<JjMilestoneNode> {
    list_local_jj_op_log_ids(ws_root)
        .into_iter()
        .enumerate()
        .map(|(idx, op_id)| {
            let op_str = op_id.as_str().to_owned();
            JjMilestoneNode {
                milestone_index: idx,
                global_step: u32::try_from(idx).unwrap_or(0),
                actor_id: ActorId::root(),
                turn_id: TurnId(u32::try_from(idx).unwrap_or(0)),
                jj_op_id: op_str.clone(),
                jj_commit_id: op_str,
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn run_trace_bisect_subcommand(
    check_cmd: &str,
    archive: Option<&Path>,
    task: Option<&str>,
    bundle_dir: Option<&Path>,
    sqlite_db: Option<&Path>,
    jsonl: Option<&Path>,
    invert: bool,
) -> Result<String, TraceCliError> {
    let archive_path = resolve_replay_archive_path(archive, bundle_dir, task)?;
    let scratch = tempfile::tempdir().map_err(|e| TraceCliError::BisectFailed {
        detail: format!("tempdir failed: {e}"),
    })?;
    let offline_ws = scratch.path().join("replay_ws");
    restore_jj_replay_archive(&archive_path, &offline_ws).map_err(|e| {
        TraceCliError::BisectFailed {
            detail: e.to_string(),
        }
    })?;

    let sources_opt = TraceDataSources::resolve(bundle_dir, sqlite_db, jsonl).ok();
    let check_owned = check_cmd.to_string();
    let task_owned = task.map(str::to_owned);

    let payload = run_on_lab_runtime(async move {
        let mut turns: Vec<ActorTurnStreamRecord> = Vec::new();
        if let Some(ref src) = sources_opt {
            if let Some(ref db_p) = src.sqlite_db {
                let deck = GymTraceDeck::open(None, Some(db_p)).await?;
                let ep_id = if let Some(ref t) = task_owned {
                    if let Some(pool) = deck.sqlite_pool() {
                        sqlx::query(
                            "SELECT episode_id FROM exo_episodes WHERE episode_id = ?1 OR task_id = ?1 LIMIT 1",
                        )
                        .bind(t)
                        .fetch_optional(pool)
                        .await?
                        .map_or_else(|| t.clone(), |r| r.get::<String, _>(0))
                    } else {
                        t.clone()
                    }
                } else if let Some(pool) = deck.sqlite_pool() {
                    sqlx::query("SELECT episode_id FROM exo_turns ORDER BY rowid ASC LIMIT 1")
                        .fetch_optional(pool)
                        .await?
                        .map_or_else(String::new, |r| r.get::<String, _>(0))
                } else {
                    String::new()
                };
                if !ep_id.is_empty() {
                    turns = deck.load_episode_turns(&ep_id).await?;
                }
            }
            if turns.is_empty() {
                for jl in &src.jsonl_files {
                    if let Ok(loaded) = load_turn_records_from_jsonl_file(jl, task_owned.as_deref())
                    {
                        if !loaded.is_empty() {
                            turns = loaded;
                            break;
                        }
                    }
                }
            }
        }

        let milestones = if turns.is_empty() {
            fallback_milestones_from_jj_op_log(&offline_ws)
        } else {
            extract_jj_milestones_from_turns(&turns)
        };

        let disposable_offline_ws =
            portia_exo::DisposableSandboxDir::open_existing(&offline_ws)
                .map_err(|detail| anyhow::anyhow!("{detail}"))?;
        let mut sandbox = JjSandbox::init_or_attach(
            InProcessGuestPort::new(disposable_offline_ws),
            WorkspaceLease::default(),
        )
        .await?;

        let outcome = bisect_jj_milestones(&mut sandbox, &milestones, async |sb, _node| {
            let reply = sb
                .exec_active_guest_op(GuestOp::BashCommand(GuestBashRequest {
                    cmd: check_owned.clone(),
                    cwd: ".".to_string(),
                    env: sb.active_wired_env(),
                    timeout_ms: 60_000,
                    turn_index: 0,
                    max_inline_lines: 16,
                    preview_edge_lines: 8,
                }))
                .await?;
            let ok = matches!(
                reply,
                GuestOpReply::CommandDone(out) if out.exit_code == Some(0) && !out.timed_out
            );
            Ok(if invert { !ok } else { ok })
        })
        .await?;

        let (fail_step, actor_s, turn_s, op_s) = match outcome.first_failing_milestone {
            Some(ref m) => (
                m.global_step.to_string(),
                m.actor_id.as_str().to_string(),
                m.turn_id.0.to_string(),
                m.jj_op_id.chars().take(12).collect::<String>(),
            ),
            None => (
                "-".to_string(),
                "-".to_string(),
                "-".to_string(),
                "-".to_string(),
            ),
        };
        let last_pass_s = outcome
            .last_passing_index
            .map_or_else(|| "-".to_string(), |i| i.to_string());

        Ok(PythonBridgeTablePayload {
            banner: Some(format!(
                "[trace bisect: milestones={} probes={}]",
                milestones.len(),
                outcome.probes_executed
            )),
            columns: vec![
                "milestones".to_string(),
                "probes".to_string(),
                "last_pass".to_string(),
                "fail_step".to_string(),
                "actor".to_string(),
                "turn".to_string(),
                "jj_op".to_string(),
            ],
            rows: vec![vec![
                milestones.len().to_string(),
                outcome.probes_executed.to_string(),
                last_pass_s,
                fail_step,
                actor_s,
                turn_s,
                op_s,
            ]],
            total_rows: 1,
        })
    })
    .map_err(|e| TraceCliError::BisectFailed {
        detail: format!("{e:#}"),
    })?;

    Ok(render_compact_markdown_table(&payload, 7))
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
