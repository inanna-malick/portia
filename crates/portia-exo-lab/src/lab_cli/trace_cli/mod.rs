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

fn infer_task_id_from_attempt_id(attempt_id: &str) -> Option<String> {
    let trimmed = attempt_id.trim();
    if trimmed.len() <= 37 || !trimmed.is_char_boundary(trimmed.len() - 37) {
        return None;
    }
    let sep_idx = trimmed.len() - 37;
    if trimmed.as_bytes()[sep_idx] != b'-' {
        return None;
    }
    let uuid_part = &trimmed[sep_idx + 1..];
    uuid::Uuid::try_parse(uuid_part)
        .ok()
        .map(|_| trimmed[..sep_idx].to_string())
}

fn non_empty_json_str(val: &serde_json::Value, keys: &[&str]) -> Option<String> {
    for &key in keys {
        if let Some(s) = val.get(key).and_then(serde_json::Value::as_str) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

#[derive(Debug, Clone, Default)]
struct ObservedBisectAttempt {
    attempt_id: String,
    task_id: Option<String>,
    has_sqlite: bool,
    packet_turns: Vec<ActorTurnStreamRecord>,
    stream_turns: Vec<ActorTurnStreamRecord>,
    recorded_archive_path: Option<PathBuf>,
}

impl ObservedBisectAttempt {
    fn effective_task_id(&self) -> Option<String> {
        self.task_id
            .clone()
            .or_else(|| infer_task_id_from_attempt_id(&self.attempt_id))
    }

    fn matches_task_selector(&self, sel: &str) -> bool {
        self.task_id.as_deref() == Some(sel)
            || infer_task_id_from_attempt_id(&self.attempt_id).as_deref() == Some(sel)
    }
}

fn record_packet_into_bisect_attempts(
    pkt_obj: &serde_json::Value,
    fallback_attempt_id: Option<String>,
    fallback_task_id: Option<String>,
    legacy_seen_by_task: &mut std::collections::BTreeMap<String, usize>,
    attempts: &mut std::collections::BTreeMap<String, ObservedBisectAttempt>,
) -> Result<(), TraceCliError> {
    let explicit_aid =
        non_empty_json_str(pkt_obj, &["attempt_id", "episode_id", "run_id"]).or(fallback_attempt_id);
    let tid = non_empty_json_str(pkt_obj, &["task_id"])
        .or(fallback_task_id)
        .or_else(|| explicit_aid.as_deref().and_then(infer_task_id_from_attempt_id));

    let key = if let Some(aid) = explicit_aid {
        aid
    } else {
        let base_tid = tid.clone().unwrap_or_else(|| "unknown-task".to_string());
        let seen = legacy_seen_by_task.entry(base_tid.clone()).or_insert(0);
        *seen += 1;
        if *seen == 1 {
            let sqlite_matches: Vec<String> = attempts
                .values()
                .filter(|a| a.has_sqlite && a.matches_task_selector(&base_tid))
                .map(|a| a.attempt_id.clone())
                .collect();
            if sqlite_matches.len() == 1 {
                sqlite_matches[0].clone()
            } else {
                base_tid
            }
        } else {
            format!("{base_tid}#legacy-{seen}")
        }
    };

    let entry = attempts
        .entry(key.clone())
        .or_insert_with(|| ObservedBisectAttempt {
            attempt_id: key,
            ..ObservedBisectAttempt::default()
        });
    if entry.task_id.is_none() {
        entry.task_id = tid;
    }
    if let Some(arch_str) = pkt_obj
        .get("patch_receipt")
        .and_then(|pr| non_empty_json_str(pr, &["jj_replay_archive_path"]))
    {
        entry.recorded_archive_path = Some(PathBuf::from(arch_str));
    }
    if entry.packet_turns.is_empty() {
        if let Some(arr) = pkt_obj
            .get("actor_turn_records")
            .and_then(serde_json::Value::as_array)
        {
            let mut parsed = Vec::with_capacity(arr.len());
            for item in arr {
                let rec: ActorTurnStreamRecord =
                    serde_json::from_value(item.clone()).map_err(|e| {
                        TraceCliError::BisectFailed {
                            detail: format!("invalid ActorTurnStreamRecord in JSONL packet: {e}"),
                        }
                    })?;
                parsed.push(rec);
            }
            parsed.sort_by_key(|r| r.global_step);
            entry.packet_turns = parsed;
        }
    }
    Ok(())
}

fn collect_jsonl_bisect_attempts(
    jsonl_files: &[PathBuf],
    attempts: &mut std::collections::BTreeMap<String, ObservedBisectAttempt>,
) -> Result<(), TraceCliError> {
    use std::io::BufRead;
    let mut legacy_seen_by_task = std::collections::BTreeMap::new();

    for jl_path in jsonl_files {
        let file = std::fs::File::open(jl_path).map_err(|e| TraceCliError::BisectFailed {
            detail: format!("failed opening {}: {e}", jl_path.display()),
        })?;
        let reader = std::io::BufReader::new(file);
        for (line_idx, line_res) in reader.lines().enumerate() {
            let line = line_res.map_err(|e| TraceCliError::BisectFailed {
                detail: format!(
                    "failed reading {}:{}: {e}",
                    jl_path.display(),
                    line_idx + 1
                ),
            })?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let val: serde_json::Value =
                serde_json::from_str(trimmed).map_err(|e| TraceCliError::BisectFailed {
                    detail: format!(
                        "malformed JSON in {}:{}: {e}",
                        jl_path.display(),
                        line_idx + 1
                    ),
                })?;

            // Shape A: `GymEpisodeLedgerRecord` (`{"status": "completed"|"errored", ...}`)
            if val.get("status").is_some()
                && (val.get("episode").is_some() || val.get("error").is_some())
            {
                let top_aid = non_empty_json_str(&val, &["attempt_id", "episode_id", "run_id"]);
                let top_tid = non_empty_json_str(&val, &["task_id"]);
                if let Some(ep_obj) = val.get("episode").filter(|v| v.is_object()) {
                    record_packet_into_bisect_attempts(
                        ep_obj,
                        top_aid,
                        top_tid,
                        &mut legacy_seen_by_task,
                        attempts,
                    )?;
                } else if let Some(aid) = top_aid {
                    let entry = attempts.entry(aid.clone()).or_insert_with(|| {
                        ObservedBisectAttempt {
                            attempt_id: aid.clone(),
                            ..ObservedBisectAttempt::default()
                        }
                    });
                    if entry.task_id.is_none() {
                        entry.task_id = top_tid.or_else(|| infer_task_id_from_attempt_id(&aid));
                    }
                }
                continue;
            }

            // Shape B: `GymEpisodeForensicPacket` (`failures.jsonl`)
            if val.get("patch_receipt").is_some()
                || val.get("verifier_receipt").is_some()
                || val.get("actor_turn_records").is_some()
                || val.get("final_epistemic_state").is_some()
            {
                record_packet_into_bisect_attempts(
                    &val,
                    None,
                    None,
                    &mut legacy_seen_by_task,
                    attempts,
                )?;
                continue;
            }

            // Shape C: `turns_stream.jsonl` per-turn envelope
            if let Some(aid) = non_empty_json_str(&val, &["attempt_id", "episode_id", "run_id"])
                .or_else(|| non_empty_json_str(&val, &["task_id"]))
            {
                let tid = non_empty_json_str(&val, &["task_id"])
                    .or_else(|| infer_task_id_from_attempt_id(&aid));
                if let Ok(turn_rec) = serde_json::from_value::<ActorTurnStreamRecord>(val) {
                    let entry = attempts.entry(aid.clone()).or_insert_with(|| {
                        ObservedBisectAttempt {
                            attempt_id: aid,
                            ..ObservedBisectAttempt::default()
                        }
                    });
                    if entry.task_id.is_none() {
                        entry.task_id = tid;
                    }
                    let dup = entry.stream_turns.iter().any(|existing| {
                        existing.global_step == turn_rec.global_step
                            && existing.actor_id == turn_rec.actor_id
                            && existing.turn_id == turn_rec.turn_id
                    });
                    if !dup {
                        entry.stream_turns.push(turn_rec);
                    }
                }
            }
        }
    }
    for att in attempts.values_mut() {
        att.stream_turns.sort_by_key(|r| r.global_step);
    }
    Ok(())
}

fn select_unique_bisect_attempt(
    attempts: &std::collections::BTreeMap<String, ObservedBisectAttempt>,
    selector: Option<&str>,
    explicit_archive: Option<&Path>,
) -> Result<Option<ObservedBisectAttempt>, TraceCliError> {
    if attempts.is_empty() {
        return Ok(None);
    }
    let all_ids: Vec<&str> = attempts.keys().map(String::as_str).collect();

    if let Some(sel) = selector {
        if let Some(exact) = attempts.get(sel) {
            return Ok(Some(exact.clone()));
        }
        let matched: Vec<&ObservedBisectAttempt> = attempts
            .values()
            .filter(|a| a.matches_task_selector(sel))
            .collect();
        return match matched.len() {
            0 => Err(TraceCliError::BisectFailed {
                detail: format!(
                    "selector {sel:?} did not match any attempt_id or task_id in trace artifacts (available attempt_ids: {})",
                    all_ids.join(", ")
                ),
            }),
            1 => Ok(Some(matched[0].clone())),
            n => {
                let ids: Vec<&str> = matched.iter().map(|a| a.attempt_id.as_str()).collect();
                Err(TraceCliError::BisectFailed {
                    detail: format!(
                        "ambiguous task_id {sel:?} matched {n} attempts ({}); pass --task <ATTEMPT_ID> to disambiguate",
                        ids.join(", ")
                    ),
                })
            }
        };
    }

    if let Some(arch) = explicit_archive {
        let arch_parent_name = arch
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str());
        let arch_matched: Vec<&ObservedBisectAttempt> = attempts
            .values()
            .filter(|a| {
                a.recorded_archive_path.as_deref() == Some(arch)
                    || arch_parent_name == Some(a.attempt_id.as_str())
            })
            .collect();
        if arch_matched.len() == 1 {
            return Ok(Some(arch_matched[0].clone()));
        }
    }

    if attempts.len() == 1 {
        return Ok(attempts.values().next().cloned());
    }

    Err(TraceCliError::BisectFailed {
        detail: format!(
            "trace contains {} attempts ({}); pass --task <ATTEMPT_ID> to disambiguate",
            attempts.len(),
            all_ids.join(", ")
        ),
    })
}

fn discover_subdir_replay_archives(dir: &Path) -> Vec<(String, PathBuf)> {
    let mut out: Vec<(String, PathBuf)> = Vec::new();
    let mut seen_paths = std::collections::BTreeSet::new();

    for scan_root in [dir.join("gym_patches"), dir.to_path_buf()] {
        let Ok(entries) = std::fs::read_dir(&scan_root) else {
            continue;
        };
        let mut child_dirs: Vec<(String, PathBuf)> = entries
            .filter_map(Result::ok)
            .filter_map(|e| {
                let p = e.path();
                let name = e.file_name().to_str()?.to_owned();
                if name == "gym_patches"
                    || name == "bundle"
                    || name.starts_with('.')
                    || !p.is_dir()
                {
                    return None;
                }
                Some((name, p))
            })
            .collect();
        child_dirs.sort_by(|a, b| a.0.cmp(&b.0));
        for (entry_name, entry_dir) in child_dirs {
            let cand = entry_dir.join(JJ_REPLAY_ARCHIVE_FILENAME);
            if cand.is_file() && seen_paths.insert(cand.clone()) {
                out.push((entry_name, cand));
            }
        }
    }
    out
}

fn resolve_replay_archive_path_for_attempt(
    explicit_archive: Option<&Path>,
    bundle_dir: Option<&Path>,
    raw_selector: Option<&str>,
    selected_attempt: Option<&ObservedBisectAttempt>,
    total_attempts_in_trace: usize,
    attempts_for_same_task: usize,
) -> Result<PathBuf, TraceCliError> {
    if let Some(arch) = explicit_archive {
        if arch.is_file() {
            return Ok(arch.to_path_buf());
        }
        return Err(TraceCliError::BisectFailed {
            detail: format!("--archive {} does not exist", arch.display()),
        });
    }

    if let Some(att) = selected_attempt {
        if let Some(ref rec_arch) = att.recorded_archive_path {
            if rec_arch.is_file() {
                let parent_name = rec_arch
                    .parent()
                    .and_then(|p| p.file_name())
                    .and_then(|s| s.to_str());
                let eff_tid = att.effective_task_id();
                let is_unkeyed_shared_task_dir = attempts_for_same_task > 1
                    && parent_name != Some(att.attempt_id.as_str())
                    && eff_tid.as_deref().is_some_and(|tid| parent_name == Some(tid));
                if is_unkeyed_shared_task_dir {
                    return Err(TraceCliError::BisectFailed {
                        detail: format!(
                            "replay archive {} is keyed only by task_id across {} attempts; cannot verify archive ownership for attempt {:?} (pass --archive <PATH> explicitly)",
                            rec_arch.display(),
                            attempts_for_same_task,
                            att.attempt_id
                        ),
                    });
                }
                return Ok(rec_arch.clone());
            }
        }
    }

    if let Some(dir) = bundle_dir {
        let direct = dir.join(JJ_REPLAY_ARCHIVE_FILENAME);
        let sub_archives = discover_subdir_replay_archives(dir);

        if let Some(att) = selected_attempt {
            let aid = att.attempt_id.as_str();
            let exact_aid: Vec<&(String, PathBuf)> =
                sub_archives.iter().filter(|(n, _)| n == aid).collect();
            if exact_aid.len() == 1 {
                return Ok(exact_aid[0].1.clone());
            }
            if exact_aid.len() > 1 {
                return Err(TraceCliError::BisectFailed {
                    detail: format!(
                        "multiple {JJ_REPLAY_ARCHIVE_FILENAME} archives matched attempt_id {aid:?} under {}; pass --archive <PATH> to disambiguate",
                        dir.display()
                    ),
                });
            }

            if let Some(tid) = att.effective_task_id() {
                if tid != aid {
                    let bare_task_archives: Vec<&(String, PathBuf)> =
                        sub_archives.iter().filter(|(n, _)| n == &tid).collect();
                    let sibling_attempt_archives: Vec<&str> = sub_archives
                        .iter()
                        .filter(|(n, _)| {
                            n != aid
                                && infer_task_id_from_attempt_id(n).as_deref()
                                    == Some(tid.as_str())
                        })
                        .map(|(n, _)| n.as_str())
                        .collect();

                    if bare_task_archives.len() == 1 {
                        let (_, matched_path) = bare_task_archives[0];
                        if attempts_for_same_task > 1 || !sibling_attempt_archives.is_empty() {
                            return Err(TraceCliError::BisectFailed {
                                detail: format!(
                                    "only task-keyed archive {} exists while {} attempts exist for task {tid:?}; refusing to pair attempt {aid:?} with a shared task archive (pass --archive <PATH>)",
                                    matched_path.display(),
                                    attempts_for_same_task.max(2)
                                ),
                            });
                        }
                        return Ok(matched_path.clone());
                    }
                    if bare_task_archives.len() > 1 {
                        return Err(TraceCliError::BisectFailed {
                            detail: format!(
                                "multiple task-keyed {JJ_REPLAY_ARCHIVE_FILENAME} archives matched {tid:?} for attempt {aid:?}; pass --archive <PATH>",
                            ),
                        });
                    }
                    if !sibling_attempt_archives.is_empty() {
                        return Err(TraceCliError::BisectFailed {
                            detail: format!(
                                "could not locate {JJ_REPLAY_ARCHIVE_FILENAME} for attempt {aid:?} under {} (only sibling attempt archives exist: {}; refusing to fall back across attempts)",
                                dir.display(),
                                sibling_attempt_archives.join(", ")
                            ),
                        });
                    }
                }
            }

            if sub_archives.is_empty() && direct.is_file() {
                if total_attempts_in_trace <= 1 {
                    return Ok(direct);
                }
                return Err(TraceCliError::BisectFailed {
                    detail: format!(
                        "shared archive {} cannot be paired unambiguously when {total_attempts_in_trace} attempts exist in trace; pass --archive <PATH>",
                        direct.display()
                    ),
                });
            }

            return Err(TraceCliError::BisectFailed {
                detail: format!(
                    "could not locate {JJ_REPLAY_ARCHIVE_FILENAME} for attempt {aid:?} under {} (refusing to fall back to other tasks/attempts)",
                    dir.display()
                ),
            });
        }

        // Archive-only directory (zero SQLite/JSONL attempt records):
        if let Some(sel) = raw_selector {
            let exact: Vec<&(String, PathBuf)> =
                sub_archives.iter().filter(|(n, _)| n == sel).collect();
            if exact.len() == 1 {
                return Ok(exact[0].1.clone());
            }
            if exact.len() > 1 {
                return Err(TraceCliError::BisectFailed {
                    detail: format!(
                        "multiple {JJ_REPLAY_ARCHIVE_FILENAME} archives matched {sel:?} under {}; pass --archive <PATH> to disambiguate",
                        dir.display()
                    ),
                });
            }

            let by_task: Vec<&(String, PathBuf)> = sub_archives
                .iter()
                .filter(|(n, _)| infer_task_id_from_attempt_id(n).as_deref() == Some(sel))
                .collect();
            if by_task.len() > 1 {
                let names: Vec<&str> = by_task.iter().map(|(n, _)| n.as_str()).collect();
                return Err(TraceCliError::BisectFailed {
                    detail: format!(
                        "ambiguous task_id {sel:?} matched {} replay archives ({}); pass --task <ATTEMPT_ID> or --archive <PATH> to disambiguate",
                        by_task.len(),
                        names.join(", ")
                    ),
                });
            }
            if by_task.len() == 1 {
                return Ok(by_task[0].1.clone());
            }
            if sub_archives.is_empty()
                && direct.is_file()
                && dir.file_name().and_then(|s| s.to_str()) == Some(sel)
            {
                return Ok(direct);
            }
            return Err(TraceCliError::BisectFailed {
                detail: format!(
                    "could not locate {JJ_REPLAY_ARCHIVE_FILENAME} for selector {sel:?} under {}",
                    dir.display()
                ),
            });
        }

        let mut all_archives: Vec<(String, PathBuf)> = Vec::new();
        if direct.is_file() {
            all_archives.push((".".to_string(), direct));
        }
        all_archives.extend(sub_archives);

        return match all_archives.len() {
            0 => Err(TraceCliError::BisectFailed {
                detail: format!(
                    "could not locate {JJ_REPLAY_ARCHIVE_FILENAME} under {} (pass --archive <PATH> or --dir <RUN_DIR>)",
                    dir.display()
                ),
            }),
            1 => Ok(all_archives.into_iter().next().expect("len == 1").1),
            n => {
                let labels: Vec<&str> = all_archives.iter().map(|(k, _)| k.as_str()).collect();
                Err(TraceCliError::BisectFailed {
                    detail: format!(
                        "ambiguous directory {} contains {n} {JJ_REPLAY_ARCHIVE_FILENAME} archives ({}); pass --task <ATTEMPT_ID> or --archive <PATH> to disambiguate",
                        dir.display(),
                        labels.join(", ")
                    ),
                })
            }
        };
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
    if let Some(arch) = archive {
        if !arch.is_file() {
            return Err(TraceCliError::BisectFailed {
                detail: format!("--archive {} does not exist", arch.display()),
            });
        }
    }

    let eff_bundle_dir_owned = if bundle_dir.is_none()
        && sqlite_db.is_none()
        && jsonl.is_none()
        && archive.is_none()
    {
        std::env::current_dir().ok()
    } else {
        bundle_dir.map(Path::to_path_buf)
    };
    let eff_bundle_dir = eff_bundle_dir_owned.as_deref();

    let sources_opt = if eff_bundle_dir.is_some() || sqlite_db.is_some() || jsonl.is_some() {
        TraceDataSources::resolve(eff_bundle_dir, sqlite_db, jsonl).ok()
    } else {
        None
    };

    let selector_owned = task
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let explicit_arch_owned = archive.map(Path::to_path_buf);
    let dir_for_resolve = eff_bundle_dir.map(Path::to_path_buf);
    let check_owned = check_cmd.to_string();

    let payload = run_on_lab_runtime(async move {
        let mut attempts: std::collections::BTreeMap<String, ObservedBisectAttempt> =
            std::collections::BTreeMap::new();
        let mut open_deck: Option<GymTraceDeck> = None;

        if let Some(ref src) = sources_opt {
            if let Some(ref db_p) = src.sqlite_db {
                let deck = GymTraceDeck::open(None, Some(db_p)).await?;
                if let Some(pool) = deck.sqlite_pool() {
                    let ep_rows = sqlx::query(
                        "SELECT episode_id, task_id FROM exo_episodes ORDER BY rowid ASC",
                    )
                    .fetch_all(pool)
                    .await?;
                    for row in ep_rows {
                        let ep_id: String = row.get(0);
                        let tid: String = row.get(1);
                        let trimmed_ep = ep_id.trim();
                        if trimmed_ep.is_empty() {
                            continue;
                        }
                        let entry = attempts.entry(trimmed_ep.to_string()).or_insert_with(|| {
                            ObservedBisectAttempt {
                                attempt_id: trimmed_ep.to_string(),
                                ..ObservedBisectAttempt::default()
                            }
                        });
                        entry.has_sqlite = true;
                        let trimmed_tid = tid.trim();
                        if !trimmed_tid.is_empty() {
                            entry.task_id = Some(trimmed_tid.to_string());
                        }
                    }

                    let turn_ep_rows = sqlx::query(
                        "SELECT DISTINCT episode_id FROM exo_turns ORDER BY episode_id ASC",
                    )
                    .fetch_all(pool)
                    .await?;
                    for row in turn_ep_rows {
                        let ep_id: String = row.get(0);
                        let trimmed_ep = ep_id.trim();
                        if trimmed_ep.is_empty() {
                            continue;
                        }
                        let entry = attempts.entry(trimmed_ep.to_string()).or_insert_with(|| {
                            ObservedBisectAttempt {
                                attempt_id: trimmed_ep.to_string(),
                                ..ObservedBisectAttempt::default()
                            }
                        });
                        entry.has_sqlite = true;
                        if entry.task_id.is_none() {
                            entry.task_id = infer_task_id_from_attempt_id(trimmed_ep);
                        }
                    }
                }
                open_deck = Some(deck);
            }

            if !src.jsonl_files.is_empty() {
                collect_jsonl_bisect_attempts(&src.jsonl_files, &mut attempts)
                    .map_err(anyhow::Error::new)?;
            }
        }

        let selected_attempt = select_unique_bisect_attempt(
            &attempts,
            selector_owned.as_deref(),
            explicit_arch_owned.as_deref(),
        )
        .map_err(anyhow::Error::new)?;

        let attempts_for_same_task = selected_attempt
            .as_ref()
            .and_then(ObservedBisectAttempt::effective_task_id)
            .map_or(0, |tid| {
                attempts
                    .values()
                    .filter(|a| a.attempt_id == tid || a.matches_task_selector(&tid))
                    .count()
            });

        let archive_path = resolve_replay_archive_path_for_attempt(
            explicit_arch_owned.as_deref(),
            dir_for_resolve.as_deref(),
            selector_owned.as_deref(),
            selected_attempt.as_ref(),
            attempts.len(),
            attempts_for_same_task,
        )
        .map_err(anyhow::Error::new)?;

        let mut turns: Vec<ActorTurnStreamRecord> = Vec::new();
        if let Some(ref att) = selected_attempt {
            if att.has_sqlite {
                if let Some(ref deck) = open_deck {
                    turns = deck.load_episode_turns(&att.attempt_id).await?;
                }
            }
            if turns.is_empty() && !att.packet_turns.is_empty() {
                turns = att.packet_turns.clone();
            }
            if turns.is_empty() && !att.stream_turns.is_empty() {
                turns = att.stream_turns.clone();
            }
        }

        let scratch = tempfile::tempdir()?;
        let offline_ws = scratch.path().join("replay_ws");
        restore_jj_replay_archive(&archive_path, &offline_ws)?;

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
    .map_err(|err| match err.downcast::<TraceCliError>() {
        Ok(typed) => typed,
        Err(other) => TraceCliError::BisectFailed {
            detail: format!("{other:#}"),
        },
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
