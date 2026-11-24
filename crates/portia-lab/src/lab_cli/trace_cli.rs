//! Compact `<= 200`-token `portia-lab trace {status, tree, flares, sql}` explorer (`D1`)
//! querying `{anchors.parquet, expert_fires.parquet, attn_spans.parquet}` via in-process Python
//! `duckdb.connect(":memory:")` (`0` interactive CLI OSC hangs) alongside `trace.sqlite` and
//! `turns_stream.jsonl`.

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

const INTERNAL_TOKEN_BUDGET: usize = 180;
const MAX_CELL_CHARS: usize = 28;

/// Typed `thiserror` v2 error hierarchy for `portia-lab trace`.
#[derive(Debug, Error)]
pub enum TraceCliError {
    #[error(
        "no Parquet (`anchors.parquet`), SQLite (`trace.sqlite`), or JSONL (`turns_stream.jsonl`) trace artifacts found under {searched}"
    )]
    NoTraceArtifacts { searched: String },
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
    /// Execute an arbitrary DuckDB SQL query against mounted `anchors`, `expert_fires`, `attn_spans`, `exo_episodes`, `exo_turns`, and `turns_jsonl` views (`<= 200` tokens).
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

const PYTHON_DUCKDB_TRACE_SCRIPT: &str = r#"
import json
import os
import sqlite3
import sys
import duckdb
import pyarrow as pa

mode = sys.argv[1]
anchors_pq = sys.argv[2]
expert_pq = sys.argv[3]
attn_pq = sys.argv[4]
sqlite_path = sys.argv[5]
jsonl_path = sys.argv[6]
arg1 = sys.argv[7]
arg2 = sys.argv[8]

con = duckdb.connect(":memory:")
has_anchors = False
has_expert = False
has_attn = False
has_sqlite_ep = False
has_sqlite_turns = False
has_jsonl = False

def sql_str(s):
    return "'" + s.replace("'", "''") + "'"

if anchors_pq and os.path.isfile(anchors_pq):
    con.execute(f"CREATE VIEW anchors AS SELECT * FROM read_parquet({sql_str(anchors_pq)})")
    has_anchors = True
if expert_pq and os.path.isfile(expert_pq):
    con.execute(f"CREATE VIEW expert_fires AS SELECT * FROM read_parquet({sql_str(expert_pq)})")
    has_expert = True
if attn_pq and os.path.isfile(attn_pq):
    con.execute(f"CREATE VIEW attn_spans AS SELECT * FROM read_parquet({sql_str(attn_pq)})")
    has_attn = True
if jsonl_path and os.path.isfile(jsonl_path) and os.path.getsize(jsonl_path) > 0:
    con.execute(f"CREATE VIEW turns_jsonl AS SELECT * FROM read_json_auto({sql_str(jsonl_path)})")
    has_jsonl = True

if sqlite_path and os.path.isfile(sqlite_path):
    scon = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    scon.row_factory = sqlite3.Row
    tables = {
        r[0]
        for r in scon.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    if "exo_episodes" in tables:
        ep_rows = [dict(r) for r in scon.execute("SELECT * FROM exo_episodes").fetchall()]
        if ep_rows:
            con.register("exo_episodes", pa.Table.from_pylist(ep_rows))
        else:
            con.execute(
                "CREATE TABLE exo_episodes (episode_id VARCHAR, task_id VARCHAR, model VARCHAR, suite VARCHAR, turns_executed BIGINT, final_posture VARCHAR, reward DOUBLE, verdict VARCHAR)"
            )
        has_sqlite_ep = True
    if "exo_turns" in tables:
        t_rows = [dict(r) for r in scon.execute("SELECT * FROM exo_turns").fetchall()]
        if t_rows:
            con.register("exo_turns", pa.Table.from_pylist(t_rows))
        else:
            con.execute(
                "CREATE TABLE exo_turns (episode_id VARCHAR, global_step BIGINT, actor_id VARCHAR, parent_actor_id VARCHAR, turn_id BIGINT, role_stance VARCHAR, channel VARCHAR, posture_after VARCHAR, outcome_ok BIGINT, deflation_spec_sha16 VARCHAR, visit41_anchor_id BIGINT, v41_whitened_max_lag4_cos DOUBLE, l23_clause_attn_mass_json VARCHAR)"
            )
        has_sqlite_turns = True
    scon.close()

def fmt_val(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}"
    if isinstance(v, bool):
        return "1" if v else "0"
    return str(v)

def emit(columns, raw_rows, banner=None, max_keep=16):
    total = len(raw_rows)
    sliced = raw_rows[:max_keep]
    rows = [[fmt_val(c) for c in r] for r in sliced]
    print(json.dumps({"banner": banner, "columns": columns, "rows": rows, "total_rows": total}))

if mode == "status":
    if has_anchors:
        cur = con.execute("""
            WITH per_task AS (
                SELECT
                    COALESCE(CAST(arm AS VARCHAR), 'default') AS arm,
                    CAST(task_id AS VARCHAR) AS task_id,
                    MAX(CASE WHEN COALESCE(CAST(h0_pass AS BOOLEAN), FALSE) THEN 1 ELSE 0 END) AS passed,
                    COUNT(DISTINCT turn_seq) AS task_turns,
                    SUM(CASE WHEN COALESCE(CAST(bounced AS BOOLEAN), FALSE) THEN 1 ELSE 0 END) AS bounced
                FROM anchors
                GROUP BY 1, 2
            )
            SELECT
                arm,
                COUNT(*) AS tasks,
                SUM(passed) AS passed,
                ROUND(100.0 * SUM(passed) / NULLIF(COUNT(*), 0), 1) AS pass_pct,
                SUM(task_turns) AS turns,
                ROUND(AVG(task_turns), 1) AS avg_t,
                SUM(bounced) AS bounced
            FROM per_task
            GROUP BY arm
            ORDER BY arm
        """)
        cols = [d[0] for d in cur.description]
        emit(cols, cur.fetchall(), banner="[trace status: anchors.parquet]")
    elif has_sqlite_ep:
        cur = con.execute("""
            SELECT
                COALESCE(suite, 'gym') AS suite,
                COUNT(*) AS tasks,
                SUM(CASE WHEN verdict = 'passed' OR COALESCE(reward, 0.0) >= 1.0 THEN 1 ELSE 0 END) AS passed,
                ROUND(100.0 * SUM(CASE WHEN verdict = 'passed' OR COALESCE(reward, 0.0) >= 1.0 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 1) AS pass_pct,
                SUM(COALESCE(turns_executed, 0)) AS turns,
                ROUND(AVG(COALESCE(turns_executed, 0)), 1) AS avg_t
            FROM exo_episodes
            GROUP BY 1
            ORDER BY 1
        """)
        cols = [d[0] for d in cur.description]
        emit(cols, cur.fetchall(), banner="[trace status: trace.sqlite]")
    elif has_jsonl:
        cur = con.execute("""
            SELECT
                COUNT(DISTINCT episode_id) AS episodes,
                COUNT(*) AS turns,
                COUNT(DISTINCT actor_id) AS actors,
                SUM(CASE WHEN outcome_ok THEN 1 ELSE 0 END) AS ok_turns
            FROM turns_jsonl
        """)
        cols = [d[0] for d in cur.description]
        emit(cols, cur.fetchall(), banner="[trace status: turns_stream.jsonl]")
    else:
        emit(["status"], [["empty"]], banner="[trace status]")

elif mode == "tree":
    target_task = arg1
    if has_anchors:
        a_cols = {r[0] for r in con.execute("DESCRIBE anchors").fetchall()}
        path_expr = "COALESCE(NULLIF(CAST(actor_path AS VARCHAR), ''), '/' || CAST(actor_id AS VARCHAR))" if "actor_path" in a_cols else "'/' || CAST(actor_id AS VARCHAR)"
        cur = con.execute(f"""
            WITH RECURSIVE actor_agg AS (
                SELECT
                    CAST(actor_id AS VARCHAR) AS actor_id,
                    {path_expr} AS actor_path,
                    FIRST(CAST(role_stance AS VARCHAR)) AS role,
                    COUNT(DISTINCT turn_seq) AS turns,
                    SUM(CASE WHEN COALESCE(CAST(mutated AS BOOLEAN), FALSE) THEN 1 ELSE 0 END) AS muts,
                    MAX(CASE WHEN COALESCE(CAST(h0_pass AS BOOLEAN), FALSE) THEN 1 ELSE 0 END) AS h0,
                    LAST(CAST(channel AS VARCHAR) ORDER BY turn_seq, tok_idx) AS last_op
                FROM anchors
                WHERE CAST(task_id AS VARCHAR) = ?
                GROUP BY 1, 2
            ),
            derived AS (
                SELECT
                    actor_id,
                    CASE
                        WHEN actor_id = 'root' THEN NULL
                        WHEN strpos(actor_id, '/') > 0
                             AND regexp_replace(actor_id, '/[^/]+$', '') IN (SELECT actor_id FROM actor_agg)
                        THEN regexp_replace(actor_id, '/[^/]+$', '')
                        ELSE 'root'
                    END AS parent_id,
                    role,
                    turns,
                    muts,
                    h0,
                    last_op
                FROM actor_agg
            ),
            tree_cte AS (
                SELECT actor_id, parent_id, role, turns, muts, h0, last_op, 0 AS depth, actor_id AS sort_key
                FROM derived
                WHERE parent_id IS NULL OR parent_id NOT IN (SELECT actor_id FROM derived)
                UNION ALL
                SELECT c.actor_id, c.parent_id, c.role, c.turns, c.muts, c.h0, c.last_op, p.depth + 1, p.sort_key || '>' || c.actor_id
                FROM derived c
                JOIN tree_cte p ON c.parent_id = p.actor_id
                WHERE p.depth < 8
            )
            SELECT
                 CASE WHEN depth = 0 THEN actor_id ELSE repeat('  ', depth - 1) || '+- ' || actor_id END AS actor,
                role,
                turns,
                muts,
                h0,
                last_op
            FROM tree_cte
            ORDER BY sort_key
        """, [target_task])
        cols = [d[0] for d in cur.description]
        emit(cols, cur.fetchall(), banner=f"[trace tree: task={target_task}]")
    elif has_sqlite_turns:
        ep_filter_sql = """
            SELECT t.*
            FROM exo_turns t
            LEFT JOIN exo_episodes e ON e.episode_id = t.episode_id
            WHERE t.episode_id = ? OR COALESCE(e.task_id, '') = ?
        """ if has_sqlite_ep else "SELECT * FROM exo_turns WHERE episode_id = ?"
        params = [target_task, target_task] if has_sqlite_ep else [target_task]
        cur = con.execute(f"""
            WITH RECURSIVE filtered AS ({ep_filter_sql}),
            actor_agg AS (
                SELECT
                    CAST(actor_id AS VARCHAR) AS actor_id,
                    FIRST(NULLIF(CAST(parent_actor_id AS VARCHAR), '')) AS explicit_parent,
                    FIRST(CAST(role_stance AS VARCHAR)) AS role,
                    COUNT(*) AS turns,
                    SUM(CASE WHEN outcome_ok != 0 THEN 1 ELSE 0 END) AS ok_t,
                    LAST(CAST(channel AS VARCHAR) ORDER BY global_step) AS last_op,
                    LAST(CAST(posture_after AS VARCHAR) ORDER BY global_step) AS posture
                FROM filtered
                GROUP BY 1
            ),
            derived AS (
                SELECT
                    actor_id,
                    COALESCE(
                        explicit_parent,
                        CASE
                            WHEN actor_id = 'root' THEN NULL
                            WHEN strpos(actor_id, '/') > 0
                                 AND regexp_replace(actor_id, '/[^/]+$', '') IN (SELECT actor_id FROM actor_agg)
                            THEN regexp_replace(actor_id, '/[^/]+$', '')
                            ELSE 'root'
                        END
                    ) AS parent_id,
                    role, turns, ok_t, last_op, posture
                FROM actor_agg
            ),
            tree_cte AS (
                SELECT actor_id, parent_id, role, turns, ok_t, last_op, posture, 0 AS depth, actor_id AS sort_key
                FROM derived
                WHERE parent_id IS NULL OR parent_id NOT IN (SELECT actor_id FROM derived)
                UNION ALL
                SELECT c.actor_id, c.parent_id, c.role, c.turns, c.ok_t, c.last_op, c.posture, p.depth + 1, p.sort_key || '>' || c.actor_id
                FROM derived c
                JOIN tree_cte p ON c.parent_id = p.actor_id
                WHERE p.depth < 8
            )
            SELECT
                CASE WHEN depth = 0 THEN actor_id ELSE repeat('  ', depth - 1) || '+- ' || actor_id END AS actor,
                role, turns, ok_t, last_op, posture
            FROM tree_cte
            ORDER BY sort_key
        """, params)
        cols = [d[0] for d in cur.description]
        emit(cols, cur.fetchall(), banner=f"[trace tree: task={target_task}]")
    elif has_jsonl:
        j_cols = {r[0] for r in con.execute("DESCRIBE turns_jsonl").fetchall()}
        parent_col = "NULLIF(CAST(parent_actor_id AS VARCHAR), '')" if "parent_actor_id" in j_cols else "NULL"
        cur = con.execute(f"""
            WITH RECURSIVE actor_agg AS (
                SELECT
                    CAST(actor_id AS VARCHAR) AS actor_id,
                    FIRST({parent_col}) AS explicit_parent,
                    FIRST(CAST(role_stance AS VARCHAR)) AS role,
                    COUNT(*) AS turns,
                    LAST(CAST(channel AS VARCHAR) ORDER BY global_step) AS last_op,
                    LAST(CAST(posture_after AS VARCHAR) ORDER BY global_step) AS posture
                FROM turns_jsonl
                WHERE CAST(episode_id AS VARCHAR) = ?
                GROUP BY 1
            ),
            derived AS (
                SELECT
                    actor_id,
                    COALESCE(
                        explicit_parent,
                        CASE
                            WHEN actor_id = 'root' THEN NULL
                            WHEN strpos(actor_id, '/') > 0
                                 AND regexp_replace(actor_id, '/[^/]+$', '') IN (SELECT actor_id FROM actor_agg)
                            THEN regexp_replace(actor_id, '/[^/]+$', '')
                            ELSE 'root'
                        END
                    ) AS parent_id,
                    role, turns, last_op, posture
                FROM actor_agg
            ),
            tree_cte AS (
                SELECT actor_id, parent_id, role, turns, last_op, posture, 0 AS depth, actor_id AS sort_key
                FROM derived
                WHERE parent_id IS NULL OR parent_id NOT IN (SELECT actor_id FROM derived)
                UNION ALL
                SELECT c.actor_id, c.parent_id, c.role, c.turns, c.last_op, c.posture, p.depth + 1, p.sort_key || '>' || c.actor_id
                FROM derived c
                JOIN tree_cte p ON c.parent_id = p.actor_id
                WHERE p.depth < 8
            )
            SELECT
                CASE WHEN depth = 0 THEN actor_id ELSE repeat('  ', depth - 1) || '+- ' || actor_id END AS actor,
                role, turns, last_op, posture
            FROM tree_cte
            ORDER BY sort_key
        """, [target_task])
        cols = [d[0] for d in cur.description]
        emit(cols, cur.fetchall(), banner=f"[trace tree: task={target_task}]")
    else:
        emit(["actor", "role", "turns"], [], banner=f"[trace tree: task={target_task}]")

elif mode == "flares":
    rut_thresh = float(arg1)
    attn_floor = float(arg2)
    flare_rows = []
    rut_n = 0
    attn_n = 0
    unver_n = 0

    if has_anchors:
        ruts = con.execute("""
            SELECT CAST(task_id AS VARCHAR), CAST(actor_id AS VARCHAR), CAST(turn_seq AS BIGINT),
                   CAST(v41_whitened_max_lag4_cos AS DOUBLE), CAST(channel AS VARCHAR)
            FROM anchors
            WHERE v41_whitened_max_lag4_cos IS NOT NULL AND v41_whitened_max_lag4_cos >= ?
            ORDER BY v41_whitened_max_lag4_cos DESC
        """, [rut_thresh]).fetchall()
        rut_n += len(ruts)
        for tid, aid, tseq, cosv, ch in ruts[:6]:
            flare_rows.append(["v41_rut", tid, aid, tseq, f"{cosv:.3f}", ch])

        if has_attn:
            drops = con.execute("""
                SELECT CAST(a.task_id AS VARCHAR), CAST(a.actor_id AS VARCHAR), CAST(a.turn_seq AS BIGINT),
                       AVG(CAST(s.attn_mass AS DOUBLE)) AS mean_clause_mass, CAST(s.span_kind AS VARCHAR)
                FROM attn_spans s
                JOIN anchors a ON a.anchor_id = s.anchor_id
                WHERE CAST(s.span_kind AS VARCHAR) LIKE 'goal_clause%'
                  AND CAST(s.visit_idx AS BIGINT) IN (23, 47)
                GROUP BY 1, 2, 3, 5
                HAVING AVG(CAST(s.attn_mass AS DOUBLE)) < ?
                ORDER BY mean_clause_mass ASC
            """, [attn_floor]).fetchall()
            attn_n += len(drops)
            for tid, aid, tseq, mass, skind in drops[:6]:
                flare_rows.append(["l23_drop", tid, aid, tseq, f"{mass:.3f}", skind])

        unver = con.execute("""
            SELECT CAST(task_id AS VARCHAR), CAST(actor_id AS VARCHAR), CAST(turn_seq AS BIGINT),
                   CAST(channel AS VARCHAR), COALESCE(CAST(obs_preview AS VARCHAR), 'bounced_merge')
            FROM anchors
            WHERE (CAST(channel AS VARCHAR) = 'respond' AND COALESCE(CAST(bounced AS BOOLEAN), FALSE))
               OR COALESCE(CAST(obs_preview AS VARCHAR), '') ILIKE '%integration_unverified%'
               OR COALESCE(CAST(payload_preview AS VARCHAR), '') ILIKE '%unverified_merge%'
            ORDER BY task_id, turn_seq
        """).fetchall()
        unver_n += len(unver)
        for tid, aid, tseq, ch, prev in unver[:6]:
            flare_rows.append(["unverified_merge", tid, aid, tseq, ch, prev[:20]])

    if has_sqlite_turns:
        s_ruts = con.execute("""
            SELECT episode_id, actor_id, turn_id, v41_whitened_max_lag4_cos, channel
            FROM exo_turns
            WHERE v41_whitened_max_lag4_cos IS NOT NULL AND v41_whitened_max_lag4_cos >= ?
            ORDER BY v41_whitened_max_lag4_cos DESC
        """, [rut_thresh]).fetchall()
        rut_n += len(s_ruts)
        for eid, aid, tid, cosv, ch in s_ruts[:4]:
            flare_rows.append(["v41_rut", eid, aid, tid, f"{cosv:.3f}", ch])

        s_turns = con.execute("""
            SELECT episode_id, actor_id, turn_id, l23_clause_attn_mass_json, posture_after, channel, outcome_ok
            FROM exo_turns
            ORDER BY episode_id, global_step
        """).fetchall()
        last_posture_by_ep = {}
        for eid, aid, tid, mass_js, posture, ch, ok in s_turns:
            if aid == "root":
                last_posture_by_ep[eid] = (tid, posture)
            try:
                masses = json.loads(mass_js) if mass_js else []
            except Exception:
                masses = []
            low = [m for m in masses if isinstance(m, (int, float)) and m < attn_floor]
            if low:
                attn_n += 1
                if len(flare_rows) < 14:
                    flare_rows.append(["l23_drop", eid, aid, tid, f"{min(low):.3f}", ch])
            if ch == "respond" and ok == 0 and posture == "integration_unverified":
                unver_n += 1
                flare_rows.append(["unverified_merge", eid, aid, tid, posture, "respond_blocked"])

        for eid, (tid, posture) in last_posture_by_ep.items():
            if posture == "integration_unverified":
                unver_n += 1
                flare_rows.append(["unverified_merge", eid, "root", tid, posture, "end_unverified"])

    if has_jsonl and not has_sqlite_turns:
        j_rows = con.execute("SELECT * FROM turns_jsonl").fetchall()
        j_cols = [d[0] for d in con.description]
        last_root = {}
        for r in j_rows:
            rec = dict(zip(j_cols, r))
            eid = str(rec.get("episode_id", "-"))
            aid = str(rec.get("actor_id", "-"))
            tid = rec.get("turn_id", 0)
            cosv = rec.get("v41_whitened_max_lag4_cos")
            if isinstance(cosv, (int, float)) and cosv >= rut_thresh:
                rut_n += 1
                flare_rows.append(["v41_rut", eid, aid, tid, f"{cosv:.3f}", str(rec.get("channel", "-"))])
            masses = rec.get("l23_clause_attn_mass") or []
            low = [m for m in masses if isinstance(m, (int, float)) and m < attn_floor]
            if low:
                attn_n += 1
                flare_rows.append(["l23_drop", eid, aid, tid, f"{min(low):.3f}", str(rec.get("channel", "-"))])
            posture = str(rec.get("posture_after", ""))
            if aid == "root":
                last_root[eid] = (tid, posture)
        for eid, (tid, posture) in last_root.items():
            if posture == "integration_unverified":
                unver_n += 1
                flare_rows.append(["unverified_merge", eid, "root", tid, posture, "end_unverified"])

    banner = f"[flares: v41_rut={rut_n} l23_drop={attn_n} unverified_merge={unver_n}]"
    emit(["kind", "task", "actor", "turn", "val", "detail"], flare_rows, banner=banner, max_keep=10)

elif mode == "sql":
    sql_query = arg1
    max_rows = max(1, int(arg2))
    cur = con.execute(sql_query)
    cols = [d[0] for d in cur.description] if cur.description else ["ok"]
    rows = cur.fetchall() if cur.description else [[1]]
    emit(cols, rows, banner=None, max_keep=max_rows)
else:
    raise ValueError(f"unknown trace mode: {mode}")
"#;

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
            .map(|idx| row.get(idx).map_or_else(|| "-".to_string(), |v| truncate_cell(v, MAX_CELL_CHARS)))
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
    let ws_script = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../scripts/portia_inkling_stdio_worker.py");
    let python_bin = resolve_default_worker_python(Some(&ws_script));

    let opt_str = |p: &Option<PathBuf>| -> String {
        p.as_ref()
            .map_or_else(String::new, |pb| pb.to_string_lossy().into_owned())
    };

    let out = Command::new(&python_bin)
        .args([
            "-c",
            PYTHON_DUCKDB_TRACE_SCRIPT,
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
