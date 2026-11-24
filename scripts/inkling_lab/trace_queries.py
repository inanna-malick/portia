"""Unified DuckDB trace query engine (`turns_v`, `episodes_v`) backing `portia-lab trace` (`D1`).

Mounts whichever raw trace artifacts exist in a run directory:
- Parquet (`anchors`, `expert_fires`, `attn_spans`)
- SQLite (`exo_episodes`, `exo_turns`)
- JSONL (`turns_jsonl`)

All raw table/view names remain directly queryable under `portia-lab trace sql`, while `status`,
`tree`, and `flares` each execute a single canonical SQL query over normalized `turns_v` and
`episodes_v` temp views.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any, Sequence

import duckdb
import pyarrow as pa

TURNS_V_COLUMNS: tuple[str, ...] = (
    "episode_id",
    "global_step",
    "actor_id",
    "parent_actor_id",
    "turn_id",
    "role_stance",
    "channel",
    "posture_after",
    "outcome_ok",
    "v41_whitened_max_lag4_cos",
    "min_clause_mass",
    "l23_clause_attn_mass_json",
)


@dataclass(frozen=True, slots=True)
class MountedTraceFlags:
    has_anchors: bool
    has_expert_fires: bool
    has_attn_spans: bool
    has_sqlite_episodes: bool
    has_sqlite_turns: bool
    has_turns_jsonl: bool

    def source_label(self) -> str:
        parts: list[str] = []
        if self.has_anchors or self.has_expert_fires or self.has_attn_spans:
            parts.append("anchors.parquet")
        if self.has_sqlite_episodes or self.has_sqlite_turns:
            parts.append("trace.sqlite")
        if self.has_turns_jsonl:
            parts.append("turns_stream.jsonl")
        return "+".join(parts) if parts else "empty"


def _sql_str(val: str) -> str:
    return "'" + val.replace("'", "''") + "'"


def _table_columns(con: duckdb.DuckDBPyConnection, relation: str) -> set[str]:
    return {str(row[0]) for row in con.execute(f"DESCRIBE {relation}").fetchall()}


def _col_or_default(cols: set[str], name: str, sql_type: str, default_sql: str = "NULL") -> str:
    if name in cols:
        return f"TRY_CAST({name} AS {sql_type})"
    return f"CAST({default_sql} AS {sql_type})"


def _parse_mass_json_min_and_norm(raw_val: Any) -> tuple[float | None, str | None]:
    if raw_val is None:
        return None, None
    if isinstance(raw_val, (list, tuple)):
        vals = [float(x) for x in raw_val if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if not vals:
            return None, "[]"
        return min(vals), json.dumps(vals)
    if isinstance(raw_val, str):
        txt = raw_val.strip()
        if not txt:
            return None, None
        try:
            parsed = json.loads(txt)
        except Exception:
            return None, txt
        if isinstance(parsed, list):
            vals = [float(x) for x in parsed if isinstance(x, (int, float)) and not isinstance(x, bool)]
            return (min(vals) if vals else None), json.dumps(vals)
    return None, None


def mount_trace_views(
    con: duckdb.DuckDBPyConnection,
    *,
    anchors_pq: str | Path | None = None,
    expert_pq: str | Path | None = None,
    attn_pq: str | Path | None = None,
    sqlite_path: str | Path | None = None,
    jsonl_path: str | Path | None = None,
) -> MountedTraceFlags:
    """Mount raw Parquet/SQLite/JSONL relations plus normalized `turns_v` and `episodes_v` views."""
    has_anchors = False
    has_expert = False
    has_attn = False
    has_sqlite_ep = False
    has_sqlite_turns = False
    has_jsonl = False

    if anchors_pq and os.path.isfile(anchors_pq):
        con.execute(
            f"CREATE OR REPLACE VIEW anchors AS SELECT * FROM read_parquet({_sql_str(str(anchors_pq))})"
        )
        has_anchors = True
    if expert_pq and os.path.isfile(expert_pq):
        con.execute(
            f"CREATE OR REPLACE VIEW expert_fires AS SELECT * FROM read_parquet({_sql_str(str(expert_pq))})"
        )
        has_expert = True
    if attn_pq and os.path.isfile(attn_pq):
        con.execute(
            f"CREATE OR REPLACE VIEW attn_spans AS SELECT * FROM read_parquet({_sql_str(str(attn_pq))})"
        )
        has_attn = True
    if jsonl_path and os.path.isfile(jsonl_path) and os.path.getsize(jsonl_path) > 0:
        con.execute(
            f"CREATE OR REPLACE VIEW turns_jsonl AS SELECT * FROM read_json_auto({_sql_str(str(jsonl_path))})"
        )
        has_jsonl = True

    if sqlite_path and os.path.isfile(sqlite_path):
        scon = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
        scon.row_factory = sqlite3.Row
        try:
            tables = {
                str(r[0])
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
                        "CREATE OR REPLACE TEMP TABLE exo_episodes ("
                        "episode_id VARCHAR, task_id VARCHAR, model VARCHAR, suite VARCHAR, "
                        "turns_executed BIGINT, final_posture VARCHAR, reward DOUBLE, verdict VARCHAR)"
                    )
                has_sqlite_ep = True
            if "exo_turns" in tables:
                t_rows = [dict(r) for r in scon.execute("SELECT * FROM exo_turns").fetchall()]
                if t_rows:
                    con.register("exo_turns", pa.Table.from_pylist(t_rows))
                else:
                    con.execute(
                        "CREATE OR REPLACE TEMP TABLE exo_turns ("
                        "episode_id VARCHAR, global_step BIGINT, actor_id VARCHAR, parent_actor_id VARCHAR, "
                        "turn_id BIGINT, role_stance VARCHAR, channel VARCHAR, posture_after VARCHAR, "
                        "outcome_ok BIGINT, deflation_spec_sha16 VARCHAR, visit41_anchor_id BIGINT, "
                        "v41_whitened_max_lag4_cos DOUBLE, l23_clause_attn_mass_json VARCHAR)"
                    )
                has_sqlite_turns = True
        finally:
            scon.close()

    con.register(
        "_empty_norm_turns",
        pa.table(
            {
                "episode_id": pa.array([], type=pa.string()),
                "raw_task_id": pa.array([], type=pa.string()),
                "group_key": pa.array([], type=pa.string()),
                "global_step": pa.array([], type=pa.int64()),
                "actor_id": pa.array([], type=pa.string()),
                "parent_actor_id": pa.array([], type=pa.string()),
                "turn_id": pa.array([], type=pa.int64()),
                "role_stance": pa.array([], type=pa.string()),
                "channel": pa.array([], type=pa.string()),
                "posture_after": pa.array([], type=pa.string()),
                "outcome_ok": pa.array([], type=pa.bool_()),
                "h0_pass_any": pa.array([], type=pa.bool_()),
                "mutated_any": pa.array([], type=pa.bool_()),
                "visit41_anchor_id": pa.array([], type=pa.int64()),
                "v41_whitened_max_lag4_cos": pa.array([], type=pa.float64()),
                "min_clause_mass": pa.array([], type=pa.float64()),
                "l23_clause_attn_mass_json": pa.array([], type=pa.string()),
            }
        ),
    )

    # 1. Normalize `anchors` (+ `attn_spans`) to turn granularity:
    if has_anchors:
        a_cols = _table_columns(con, "anchors")
        aid_expr = _col_or_default(a_cols, "anchor_id", "BIGINT", "0")
        ep_col_expr = (
            "COALESCE(NULLIF(TRY_CAST(episode_id AS VARCHAR), ''), TRY_CAST(task_id AS VARCHAR), 'default')"
            if "episode_id" in a_cols and "task_id" in a_cols
            else (
                "COALESCE(TRY_CAST(episode_id AS VARCHAR), 'default')"
                if "episode_id" in a_cols
                else (
                    "COALESCE(TRY_CAST(task_id AS VARCHAR), 'default')"
                    if "task_id" in a_cols
                    else "'default'"
                )
            )
        )
        task_expr = (
            "COALESCE(TRY_CAST(task_id AS VARCHAR), 'default')"
            if "task_id" in a_cols
            else ep_col_expr
        )
        arm_expr = (
            "COALESCE(NULLIF(TRY_CAST(arm AS VARCHAR), ''), 'default')"
            if "arm" in a_cols
            else "'default'"
        )
        actor_expr = (
            "COALESCE(NULLIF(TRY_CAST(actor_id AS VARCHAR), ''), 'root')"
            if "actor_id" in a_cols
            else "'root'"
        )
        parent_actor_expr = (
            "NULLIF(TRY_CAST(parent_actor_id AS VARCHAR), '')"
            if "parent_actor_id" in a_cols
            else "CAST(NULL AS VARCHAR)"
        )
        turn_expr = _col_or_default(
            a_cols, "turn_seq", "BIGINT", "0"
        ) if "turn_seq" in a_cols else _col_or_default(a_cols, "turn_id", "BIGINT", "0")
        tok_expr = _col_or_default(a_cols, "tok_idx", "BIGINT", "0")
        role_expr = (
            "COALESCE(TRY_CAST(role_stance AS VARCHAR), 'implementer')"
            if "role_stance" in a_cols
            else "'implementer'"
        )
        chan_expr = (
            "COALESCE(TRY_CAST(channel AS VARCHAR), 'content_text')"
            if "channel" in a_cols
            else "'content_text'"
        )
        bounced_expr = (
            "COALESCE(TRY_CAST(bounced AS BOOLEAN), FALSE)"
            if "bounced" in a_cols
            else "FALSE"
        )
        mutated_expr = (
            "COALESCE(TRY_CAST(mutated AS BOOLEAN), FALSE)"
            if "mutated" in a_cols
            else "FALSE"
        )
        h0_expr = (
            "COALESCE(TRY_CAST(h0_pass AS BOOLEAN), FALSE)"
            if "h0_pass" in a_cols
            else "FALSE"
        )
        v41_expr = _col_or_default(a_cols, "v41_whitened_max_lag4_cos", "DOUBLE", "NULL")
        obs_expr = (
            "COALESCE(TRY_CAST(obs_preview AS VARCHAR), '')"
            if "obs_preview" in a_cols
            else "''"
        )
        pay_expr = (
            "COALESCE(TRY_CAST(payload_preview AS VARCHAR), '')"
            if "payload_preview" in a_cols
            else "''"
        )

        if has_attn:
            s_cols = _table_columns(con, "attn_spans")
            s_aid = _col_or_default(s_cols, "anchor_id", "BIGINT", "-1")
            s_vis = _col_or_default(s_cols, "visit_idx", "BIGINT", "-1")
            s_kind = (
                "COALESCE(TRY_CAST(span_kind AS VARCHAR), '')"
                if "span_kind" in s_cols
                else "''"
            )
            s_mass = _col_or_default(s_cols, "attn_mass", "DOUBLE", "NULL")
            con.execute(
                f"""
                CREATE OR REPLACE TEMP VIEW _anchor_clause_span_means AS
                SELECT
                    {s_aid} AS anchor_id,
                    {s_kind} AS span_kind,
                    AVG({s_mass}) AS clause_mass
                FROM attn_spans
                WHERE {s_kind} LIKE 'goal_clause%'
                  AND {s_vis} IN (23, 47)
                  AND {s_mass} IS NOT NULL
                GROUP BY 1, 2
                """
            )
        else:
            con.execute(
                """
                CREATE OR REPLACE TEMP VIEW _anchor_clause_span_means AS
                SELECT CAST(NULL AS BIGINT) AS anchor_id,
                       CAST(NULL AS VARCHAR) AS span_kind,
                       CAST(NULL AS DOUBLE) AS clause_mass
                WHERE FALSE
                """
            )

        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW _anchors_turns_norm AS
            WITH base_rows AS (
                SELECT
                    {aid_expr} AS anchor_id,
                    {ep_col_expr} AS base_ep_id,
                    {task_expr} AS raw_task_id,
                    {arm_expr} AS group_key,
                    {actor_expr} AS actor_id,
                    {parent_actor_expr} AS parent_actor_id,
                    COALESCE({turn_expr}, 0) AS turn_id,
                    COALESCE({tok_expr}, 0) AS tok_idx,
                    {role_expr} AS role_stance,
                    {chan_expr} AS channel,
                    {bounced_expr} AS bounced,
                    {mutated_expr} AS mutated,
                    {h0_expr} AS h0_pass,
                    {v41_expr} AS v41_cos,
                    {obs_expr} AS obs_preview,
                    {pay_expr} AS payload_preview
                FROM anchors
            ),
            arm_counts AS (
                SELECT base_ep_id, COUNT(DISTINCT group_key) AS n_arms
                FROM base_rows
                GROUP BY base_ep_id
            ),
            tagged AS (
                SELECT
                    b.*,
                    CASE
                        WHEN ac.n_arms > 1 THEN b.group_key || ':' || b.base_ep_id
                        ELSE b.base_ep_id
                    END AS episode_id
                FROM base_rows b
                JOIN arm_counts ac ON ac.base_ep_id = b.base_ep_id
            ),
            turn_clause AS (
                SELECT
                    t.episode_id,
                    t.actor_id,
                    t.turn_id,
                    cm.span_kind,
                    AVG(cm.clause_mass) AS mean_mass
                FROM tagged t
                JOIN _anchor_clause_span_means cm ON cm.anchor_id = t.anchor_id
                GROUP BY 1, 2, 3, 4
            ),
            turn_clause_agg AS (
                SELECT
                    episode_id,
                    actor_id,
                    turn_id,
                    MIN(mean_mass) AS min_clause_mass,
                    CAST(to_json(LIST(ROUND(mean_mass, 6) ORDER BY span_kind)) AS VARCHAR) AS l23_clause_attn_mass_json
                FROM turn_clause
                GROUP BY 1, 2, 3
            ),
            turn_agg AS (
                SELECT
                    t.episode_id,
                    FIRST(t.raw_task_id ORDER BY t.tok_idx, t.anchor_id) AS raw_task_id,
                    FIRST(t.group_key ORDER BY t.tok_idx, t.anchor_id) AS group_key,
                    MIN(t.anchor_id) AS min_anchor_id,
                    MIN(t.tok_idx) AS min_tok_idx,
                    t.actor_id,
                    FIRST(t.parent_actor_id ORDER BY t.tok_idx, t.anchor_id) AS parent_actor_id,
                    t.turn_id,
                    FIRST(t.role_stance ORDER BY t.tok_idx, t.anchor_id) AS role_stance,
                    LAST(t.channel ORDER BY t.tok_idx, t.anchor_id) AS channel,
                    CASE
                        WHEN BOOL_OR(t.payload_preview ILIKE '%unverified_merge%') THEN 'unverified_merge'
                        WHEN BOOL_OR(t.obs_preview ILIKE '%integration_unverified%') THEN 'integration_unverified'
                        WHEN LAST(t.channel ORDER BY t.tok_idx, t.anchor_id) = 'respond' AND BOOL_OR(t.bounced) THEN 'integration_unverified'
                        WHEN BOOL_OR(t.h0_pass) THEN 'verified'
                        WHEN BOOL_OR(t.bounced) THEN 'bounced'
                        ELSE 'clean'
                    END AS posture_after,
                    NOT BOOL_OR(t.bounced) AS outcome_ok,
                    BOOL_OR(t.h0_pass) AS h0_pass_any,
                    BOOL_OR(t.mutated) AS mutated_any,
                    MAX(t.anchor_id) AS visit41_anchor_id,
                    MAX(t.v41_cos) AS v41_whitened_max_lag4_cos
                FROM tagged t
                GROUP BY t.episode_id, t.actor_id, t.turn_id
            )
            SELECT
                ta.episode_id,
                ta.raw_task_id,
                ta.group_key,
                CAST(
                    ROW_NUMBER() OVER (
                        PARTITION BY ta.episode_id
                        ORDER BY ta.turn_id, ta.min_tok_idx, ta.min_anchor_id, ta.actor_id
                    ) - 1 AS BIGINT
                ) AS global_step,
                ta.actor_id,
                ta.parent_actor_id,
                ta.turn_id,
                ta.role_stance,
                ta.channel,
                ta.posture_after,
                ta.outcome_ok,
                ta.h0_pass_any,
                ta.mutated_any,
                ta.visit41_anchor_id,
                ta.v41_whitened_max_lag4_cos,
                ca.min_clause_mass,
                ca.l23_clause_attn_mass_json
            FROM turn_agg ta
            LEFT JOIN turn_clause_agg ca
              ON ca.episode_id = ta.episode_id
             AND ca.actor_id = ta.actor_id
             AND ca.turn_id = ta.turn_id
            """
        )
    else:
        con.execute("CREATE OR REPLACE TEMP VIEW _anchors_turns_norm AS SELECT * FROM _empty_norm_turns")

    # 2. Normalize `exo_turns` (+ `exo_episodes` metadata when present):
    if has_sqlite_turns:
        s_cols = _table_columns(con, "exo_turns")
        raw_sqlite_rows = con.execute("SELECT * FROM exo_turns").fetchall()
        ep_map: dict[str, tuple[str, str]] = {}
        if has_sqlite_ep:
            e_cols = _table_columns(con, "exo_episodes")
            eid_c = "TRY_CAST(episode_id AS VARCHAR)" if "episode_id" in e_cols else "'default'"
            tid_c = "TRY_CAST(task_id AS VARCHAR)" if "task_id" in e_cols else eid_c
            suite_c = "COALESCE(NULLIF(TRY_CAST(suite AS VARCHAR), ''), 'gym')" if "suite" in e_cols else "'gym'"
            for eid_v, tid_v, suite_v in con.execute(
                f"SELECT {eid_c}, {tid_c}, {suite_c} FROM exo_episodes"
            ).fetchall():
                if eid_v is not None:
                    ep_map[str(eid_v)] = (str(tid_v or eid_v), str(suite_v or "gym"))

        col_names = [str(d[0]) for d in con.execute("SELECT * FROM exo_turns LIMIT 0").description]
        norm_s_rows: list[dict[str, Any]] = []
        for idx, r in enumerate(raw_sqlite_rows):
            rec = dict(zip(col_names, r))
            eid = str(rec.get("episode_id") or "default")
            mapped_tid, mapped_suite = ep_map.get(eid, (eid, "gym"))
            min_m, norm_js = _parse_mass_json_min_and_norm(rec.get("l23_clause_attn_mass_json"))
            ok_raw = rec.get("outcome_ok")
            outcome_ok = bool(ok_raw) if isinstance(ok_raw, bool) else (int(ok_raw) != 0 if ok_raw is not None else True)
            parent_raw = rec.get("parent_actor_id")
            parent_str = str(parent_raw) if parent_raw not in (None, "") else None
            cos_raw = rec.get("v41_whitened_max_lag4_cos")
            v41_aid = rec.get("visit41_anchor_id")
            norm_s_rows.append(
                {
                    "episode_id": eid,
                    "raw_task_id": mapped_tid,
                    "group_key": mapped_suite,
                    "global_step": int(rec["global_step"]) if rec.get("global_step") is not None else idx,
                    "actor_id": str(rec.get("actor_id") or "root"),
                    "parent_actor_id": parent_str,
                    "turn_id": int(rec["turn_id"]) if rec.get("turn_id") is not None else 0,
                    "role_stance": str(rec.get("role_stance") or "implementer"),
                    "channel": str(rec.get("channel") or "content_text"),
                    "posture_after": str(rec.get("posture_after") or "clean"),
                    "outcome_ok": outcome_ok,
                    "h0_pass_any": False,
                    "mutated_any": False,
                    "visit41_anchor_id": int(v41_aid) if v41_aid is not None else None,
                    "v41_whitened_max_lag4_cos": float(cos_raw) if cos_raw is not None else None,
                    "min_clause_mass": min_m,
                    "l23_clause_attn_mass_json": norm_js,
                }
            )
            _ = s_cols
        if norm_s_rows:
            con.register("_sqlite_turns_tbl", pa.Table.from_pylist(norm_s_rows, schema=con.table("_empty_norm_turns").to_arrow_table().schema))
            con.execute("CREATE OR REPLACE TEMP VIEW _sqlite_turns_norm AS SELECT * FROM _sqlite_turns_tbl")
        else:
            con.execute("CREATE OR REPLACE TEMP VIEW _sqlite_turns_norm AS SELECT * FROM _empty_norm_turns")
    else:
        con.execute("CREATE OR REPLACE TEMP VIEW _sqlite_turns_norm AS SELECT * FROM _empty_norm_turns")

    # 3. Normalize `turns_jsonl`:
    if has_jsonl:
        raw_j_rows = con.execute("SELECT * FROM turns_jsonl").fetchall()
        j_col_names = [str(d[0]) for d in con.execute("SELECT * FROM turns_jsonl LIMIT 0").description]
        norm_j_rows: list[dict[str, Any]] = []
        for idx, r in enumerate(raw_j_rows):
            rec = dict(zip(j_col_names, r))
            eid = str(rec.get("episode_id") or rec.get("task_id") or "default")
            tid_task = str(rec.get("task_id") or eid)
            raw_masses = rec.get("l23_clause_attn_mass")
            if raw_masses is None:
                raw_masses = rec.get("l23_clause_attn_mass_json")
            min_m, norm_js = _parse_mass_json_min_and_norm(raw_masses)
            ok_raw = rec.get("outcome_ok")
            outcome_ok = bool(ok_raw) if isinstance(ok_raw, bool) else (int(ok_raw) != 0 if ok_raw is not None else True)
            parent_raw = rec.get("parent_actor_id")
            parent_str = str(parent_raw) if parent_raw not in (None, "") else None
            cos_raw = rec.get("v41_whitened_max_lag4_cos")
            v41_aid = rec.get("visit41_anchor_id")
            norm_j_rows.append(
                {
                    "episode_id": eid,
                    "raw_task_id": tid_task,
                    "group_key": str(rec.get("arm") or rec.get("suite") or "jsonl"),
                    "global_step": int(rec["global_step"]) if rec.get("global_step") is not None else idx,
                    "actor_id": str(rec.get("actor_id") or "root"),
                    "parent_actor_id": parent_str,
                    "turn_id": int(rec["turn_id"]) if rec.get("turn_id") is not None else 0,
                    "role_stance": str(rec.get("role_stance") or "implementer"),
                    "channel": str(rec.get("channel") or "content_text"),
                    "posture_after": str(rec.get("posture_after") or "clean"),
                    "outcome_ok": outcome_ok,
                    "h0_pass_any": bool(rec.get("h0_pass") or False),
                    "mutated_any": bool(rec.get("mutated") or False),
                    "visit41_anchor_id": int(v41_aid) if v41_aid is not None else None,
                    "v41_whitened_max_lag4_cos": float(cos_raw) if cos_raw is not None else None,
                    "min_clause_mass": min_m,
                    "l23_clause_attn_mass_json": norm_js,
                }
            )
        if norm_j_rows:
            con.register("_jsonl_turns_tbl", pa.Table.from_pylist(norm_j_rows, schema=con.table("_empty_norm_turns").to_arrow_table().schema))
            con.execute("CREATE OR REPLACE TEMP VIEW _jsonl_turns_norm AS SELECT * FROM _jsonl_turns_tbl")
        else:
            con.execute("CREATE OR REPLACE TEMP VIEW _jsonl_turns_norm AS SELECT * FROM _empty_norm_turns")
    else:
        con.execute("CREATE OR REPLACE TEMP VIEW _jsonl_turns_norm AS SELECT * FROM _empty_norm_turns")

    # 4. Coalesce `_sqlite_turns_norm` ⋈ `_anchors_turns_norm` ⋈ `_jsonl_turns_norm` into `_turns_merged_v` & `turns_v`:
    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW _turns_merged_v AS
        WITH sqlite_enriched AS (
            SELECT
                s.episode_id,
                s.raw_task_id,
                s.group_key,
                s.global_step,
                s.actor_id,
                COALESCE(s.parent_actor_id, a.parent_actor_id, j.parent_actor_id) AS parent_actor_id,
                s.turn_id,
                s.role_stance,
                s.channel,
                s.posture_after,
                s.outcome_ok,
                COALESCE(a.h0_pass_any, s.h0_pass_any, FALSE) AS h0_pass_any,
                COALESCE(a.mutated_any, s.mutated_any, FALSE) AS mutated_any,
                COALESCE(s.v41_whitened_max_lag4_cos, a.v41_whitened_max_lag4_cos, j.v41_whitened_max_lag4_cos) AS v41_whitened_max_lag4_cos,
                COALESCE(s.min_clause_mass, a.min_clause_mass, j.min_clause_mass) AS min_clause_mass,
                COALESCE(s.l23_clause_attn_mass_json, a.l23_clause_attn_mass_json, j.l23_clause_attn_mass_json) AS l23_clause_attn_mass_json
            FROM _sqlite_turns_norm s
            LEFT JOIN _anchors_turns_norm a
              ON (
                    (s.visit41_anchor_id IS NOT NULL AND s.visit41_anchor_id = a.visit41_anchor_id)
                 OR (
                        (s.episode_id = a.episode_id OR s.episode_id = a.raw_task_id OR s.raw_task_id = a.raw_task_id)
                    AND s.actor_id = a.actor_id
                    AND s.turn_id = a.turn_id
                    )
                 )
            LEFT JOIN _jsonl_turns_norm j
              ON (s.episode_id = j.episode_id OR s.raw_task_id = j.raw_task_id)
             AND s.actor_id = j.actor_id
             AND s.turn_id = j.turn_id
        ),
        anchors_only AS (
            SELECT
                a.episode_id,
                a.raw_task_id,
                a.group_key,
                a.global_step,
                a.actor_id,
                COALESCE(a.parent_actor_id, j.parent_actor_id) AS parent_actor_id,
                a.turn_id,
                a.role_stance,
                a.channel,
                a.posture_after,
                a.outcome_ok,
                a.h0_pass_any,
                a.mutated_any,
                COALESCE(a.v41_whitened_max_lag4_cos, j.v41_whitened_max_lag4_cos) AS v41_whitened_max_lag4_cos,
                COALESCE(a.min_clause_mass, j.min_clause_mass) AS min_clause_mass,
                COALESCE(a.l23_clause_attn_mass_json, j.l23_clause_attn_mass_json) AS l23_clause_attn_mass_json
            FROM _anchors_turns_norm a
            LEFT JOIN _jsonl_turns_norm j
              ON (a.episode_id = j.episode_id OR a.raw_task_id = j.raw_task_id)
             AND a.actor_id = j.actor_id
             AND a.turn_id = j.turn_id
            WHERE NOT EXISTS (
                SELECT 1
                FROM _sqlite_turns_norm s
                WHERE (
                        (s.visit41_anchor_id IS NOT NULL AND s.visit41_anchor_id = a.visit41_anchor_id)
                     OR (
                            (s.episode_id = a.episode_id OR s.episode_id = a.raw_task_id OR s.raw_task_id = a.raw_task_id)
                        AND s.actor_id = a.actor_id
                        AND s.turn_id = a.turn_id
                        )
                      )
            )
        ),
        jsonl_only AS (
            SELECT
                j.episode_id,
                j.raw_task_id,
                j.group_key,
                j.global_step,
                j.actor_id,
                j.parent_actor_id,
                j.turn_id,
                j.role_stance,
                j.channel,
                j.posture_after,
                j.outcome_ok,
                j.h0_pass_any,
                j.mutated_any,
                j.v41_whitened_max_lag4_cos,
                j.min_clause_mass,
                j.l23_clause_attn_mass_json
            FROM _jsonl_turns_norm j
            WHERE NOT EXISTS (
                SELECT 1
                FROM _sqlite_turns_norm s
                WHERE (s.episode_id = j.episode_id OR s.raw_task_id = j.raw_task_id)
                  AND s.actor_id = j.actor_id
                  AND s.turn_id = j.turn_id
            )
              AND NOT EXISTS (
                SELECT 1
                FROM _anchors_turns_norm a
                WHERE (a.episode_id = j.episode_id OR a.raw_task_id = j.raw_task_id)
                  AND a.actor_id = j.actor_id
                  AND a.turn_id = j.turn_id
            )
        )
        SELECT * FROM sqlite_enriched
        UNION ALL
        SELECT * FROM anchors_only
        UNION ALL
        SELECT * FROM jsonl_only
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW turns_v AS
        SELECT
            episode_id,
            global_step,
            actor_id,
            parent_actor_id,
            turn_id,
            role_stance,
            channel,
            posture_after,
            outcome_ok,
            v41_whitened_max_lag4_cos,
            min_clause_mass,
            l23_clause_attn_mass_json
        FROM _turns_merged_v
        """
    )

    # 5. Build canonical normalized `episodes_v`:
    if has_sqlite_ep:
        e_cols = _table_columns(con, "exo_episodes")
        e_eid = "COALESCE(TRY_CAST(episode_id AS VARCHAR), 'default')" if "episode_id" in e_cols else "'default'"
        e_tid = "COALESCE(TRY_CAST(task_id AS VARCHAR), " + e_eid + ")" if "task_id" in e_cols else e_eid
        e_suite = "COALESCE(NULLIF(TRY_CAST(suite AS VARCHAR), ''), 'gym')" if "suite" in e_cols else "'gym'"
        e_turns = _col_or_default(e_cols, "turns_executed", "BIGINT", "NULL")
        e_posture = "NULLIF(TRY_CAST(final_posture AS VARCHAR), '')" if "final_posture" in e_cols else "CAST(NULL AS VARCHAR)"
        e_verdict = "COALESCE(TRY_CAST(verdict AS VARCHAR), '')" if "verdict" in e_cols else "''"
        e_reward = _col_or_default(e_cols, "reward", "DOUBLE", "0.0")
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW _sqlite_episodes_norm AS
            SELECT
                {e_eid} AS episode_id,
                {e_tid} AS task_id,
                {e_suite} AS group_key,
                ({e_verdict} = 'passed' OR COALESCE({e_reward}, 0.0) >= 1.0) AS passed,
                {e_turns} AS explicit_turns,
                {e_posture} AS explicit_posture
            FROM exo_episodes
            """
        )
    else:
        con.execute(
            """
            CREATE OR REPLACE TEMP VIEW _sqlite_episodes_norm AS
            SELECT
                CAST(NULL AS VARCHAR) AS episode_id,
                CAST(NULL AS VARCHAR) AS task_id,
                CAST(NULL AS VARCHAR) AS group_key,
                CAST(NULL AS BOOLEAN) AS passed,
                CAST(NULL AS BIGINT) AS explicit_turns,
                CAST(NULL AS VARCHAR) AS explicit_posture
            WHERE FALSE
            """
        )

    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW episodes_v AS
        WITH turn_rollups AS (
            SELECT
                episode_id,
                FIRST(raw_task_id ORDER BY global_step, turn_id) AS task_id,
                FIRST(group_key ORDER BY global_step, turn_id) AS group_key,
                COUNT(*) AS turn_rows,
                COUNT(DISTINCT turn_id) AS distinct_turns,
                SUM(CASE WHEN NOT outcome_ok THEN 1 ELSE 0 END) AS bounced_count,
                BOOL_OR(h0_pass_any) AS any_h0_pass,
                BOOL_AND(outcome_ok) AS all_turns_ok,
                LAST(posture_after ORDER BY global_step, turn_id) FILTER (WHERE actor_id = 'root') AS root_final_posture,
                LAST(posture_after ORDER BY global_step, turn_id) AS any_final_posture
            FROM _turns_merged_v
            GROUP BY episode_id
        ),
        from_sqlite AS (
            SELECT
                se.episode_id,
                se.task_id,
                se.group_key,
                se.passed,
                COALESCE(se.explicit_turns, tr.turn_rows, 0) AS turns_count,
                COALESCE(tr.bounced_count, 0) AS bounced_count,
                COALESCE(se.explicit_posture, tr.root_final_posture, tr.any_final_posture, 'clean') AS final_posture
            FROM _sqlite_episodes_norm se
            LEFT JOIN turn_rollups tr
              ON tr.episode_id = se.episode_id OR tr.task_id = se.task_id
        ),
        from_turns_only AS (
            SELECT
                tr.episode_id,
                tr.task_id,
                tr.group_key,
                CASE
                    WHEN tr.any_h0_pass THEN TRUE
                    WHEN tr.group_key = 'jsonl' THEN tr.all_turns_ok
                    ELSE FALSE
                END AS passed,
                tr.turn_rows AS turns_count,
                tr.bounced_count,
                COALESCE(tr.root_final_posture, tr.any_final_posture, 'clean') AS final_posture
            FROM turn_rollups tr
            WHERE NOT EXISTS (
                SELECT 1
                FROM _sqlite_episodes_norm se
                WHERE se.episode_id = tr.episode_id OR se.task_id = tr.task_id
            )
        )
        SELECT * FROM from_sqlite
        UNION ALL
        SELECT * FROM from_turns_only
        """
    )

    return MountedTraceFlags(
        has_anchors=has_anchors,
        has_expert_fires=has_expert,
        has_attn_spans=has_attn,
        has_sqlite_episodes=has_sqlite_ep,
        has_sqlite_turns=has_sqlite_turns,
        has_turns_jsonl=has_jsonl,
    )


def _fmt_val(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def _build_payload(
    columns: Sequence[str],
    raw_rows: Sequence[Sequence[Any]],
    *,
    banner: str | None = None,
    max_keep: int = 16,
) -> dict[str, Any]:
    total = len(raw_rows)
    sliced = raw_rows[:max_keep]
    rows = [[_fmt_val(c) for c in r] for r in sliced]
    return {
        "banner": banner,
        "columns": list(columns),
        "rows": rows,
        "total_rows": total,
    }


def execute_trace_query(
    con: duckdb.DuckDBPyConnection,
    flags: MountedTraceFlags,
    mode: str,
    arg1: str = "",
    arg2: str = "",
) -> dict[str, Any]:
    """Execute `status`, `tree`, `flares`, or `sql` against a mounted DuckDB connection."""
    if mode == "status":
        cur = con.execute(
            """
            SELECT
                group_key AS arm,
                COUNT(*) AS tasks,
                SUM(CASE WHEN passed THEN 1 ELSE 0 END) AS passed,
                ROUND(100.0 * SUM(CASE WHEN passed THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 1) AS pass_pct,
                SUM(turns_count) AS turns,
                ROUND(AVG(turns_count), 1) AS avg_t,
                SUM(bounced_count) AS bounced
            FROM episodes_v
            GROUP BY group_key
            ORDER BY group_key
            """
        )
        cols = [str(d[0]) for d in cur.description]
        return _build_payload(cols, cur.fetchall(), banner=f"[trace status: {flags.source_label()}]")

    if mode == "tree":
        target_task = arg1
        cur = con.execute(
            """
            WITH RECURSIVE matched_turns AS (
                SELECT t.*
                FROM turns_v t
                WHERE t.episode_id = ?
                   OR t.episode_id IN (
                       SELECT e.episode_id
                       FROM episodes_v e
                       WHERE e.episode_id = ? OR e.task_id = ?
                   )
            ),
            actor_agg AS (
                SELECT
                    actor_id,
                    FIRST(NULLIF(parent_actor_id, '') ORDER BY global_step, turn_id) AS explicit_parent,
                    FIRST(role_stance ORDER BY global_step, turn_id) AS role,
                    COUNT(*) AS turns,
                    SUM(CASE WHEN outcome_ok THEN 1 ELSE 0 END) AS ok_t,
                    LAST(channel ORDER BY global_step, turn_id) AS last_op,
                    LAST(posture_after ORDER BY global_step, turn_id) AS posture
                FROM matched_turns
                GROUP BY actor_id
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
                    role,
                    turns,
                    ok_t,
                    last_op,
                    posture
                FROM actor_agg
            ),
            tree_cte AS (
                SELECT actor_id, parent_id, role, turns, ok_t, last_op, posture, 0 AS depth, actor_id AS sort_key
                FROM derived
                WHERE parent_id IS NULL OR parent_id NOT IN (SELECT actor_id FROM derived)
                UNION ALL
                SELECT
                    c.actor_id,
                    c.parent_id,
                    c.role,
                    c.turns,
                    c.ok_t,
                    c.last_op,
                    c.posture,
                    p.depth + 1,
                    p.sort_key || '>' || c.actor_id
                FROM derived c
                JOIN tree_cte p ON c.parent_id = p.actor_id
                WHERE p.depth < 8
            )
            SELECT
                CASE WHEN depth = 0 THEN actor_id ELSE repeat('  ', depth - 1) || '+- ' || actor_id END AS actor,
                role,
                turns,
                ok_t,
                last_op,
                posture
            FROM tree_cte
            ORDER BY sort_key
            """,
            [target_task, target_task, target_task],
        )
        cols = [str(d[0]) for d in cur.description]
        return _build_payload(cols, cur.fetchall(), banner=f"[trace tree: task={target_task}]")

    if mode == "flares":
        rut_thresh = float(arg1) if arg1 else 0.98
        attn_floor = float(arg2) if arg2 else 0.05
        cur = con.execute(
            """
            WITH ruts AS (
                SELECT
                    1 AS bucket_ord,
                    'v41_rut' AS kind,
                    episode_id AS task,
                    actor_id AS actor,
                    turn_id AS turn,
                    printf('%.3f', v41_whitened_max_lag4_cos) AS val,
                    channel AS detail,
                    -v41_whitened_max_lag4_cos AS sort_metric
                FROM turns_v
                WHERE v41_whitened_max_lag4_cos IS NOT NULL
                  AND v41_whitened_max_lag4_cos >= ?
            ),
            drops AS (
                SELECT
                    2 AS bucket_ord,
                    'l23_drop' AS kind,
                    episode_id AS task,
                    actor_id AS actor,
                    turn_id AS turn,
                    printf('%.3f', min_clause_mass) AS val,
                    channel AS detail,
                    min_clause_mass AS sort_metric
                FROM turns_v
                WHERE min_clause_mass IS NOT NULL
                  AND min_clause_mass < ?
            ),
            root_last AS (
                SELECT
                    episode_id,
                    LAST(turn_id ORDER BY global_step, turn_id) AS last_turn_id,
                    LAST(channel ORDER BY global_step, turn_id) AS last_channel,
                    LAST(outcome_ok ORDER BY global_step, turn_id) AS last_ok
                FROM turns_v
                WHERE actor_id = 'root'
                GROUP BY episode_id
            ),
            unver AS (
                SELECT
                    3 AS bucket_ord,
                    'unverified_merge' AS kind,
                    t.episode_id AS task,
                    t.actor_id AS actor,
                    t.turn_id AS turn,
                    t.posture_after AS val,
                    CASE
                        WHEN t.channel = 'respond' AND NOT t.outcome_ok THEN 'respond_blocked'
                        ELSE t.channel
                    END AS detail,
                    CAST(t.turn_id AS DOUBLE) AS sort_metric
                FROM turns_v t
                WHERE (t.channel = 'respond' AND NOT t.outcome_ok)
                   OR t.posture_after = 'unverified_merge'
                UNION ALL
                SELECT
                    3 AS bucket_ord,
                    'unverified_merge' AS kind,
                    e.episode_id AS task,
                    'root' AS actor,
                    COALESCE(r.last_turn_id, 0) AS turn,
                    e.final_posture AS val,
                    'end_unverified' AS detail,
                    CAST(COALESCE(r.last_turn_id, 0) AS DOUBLE) AS sort_metric
                FROM episodes_v e
                LEFT JOIN root_last r ON r.episode_id = e.episode_id
                WHERE e.final_posture = 'integration_unverified'
                  AND NOT (
                      COALESCE(r.last_channel, '') = 'respond'
                      AND NOT COALESCE(r.last_ok, TRUE)
                  )
            )
            SELECT kind, task, actor, turn, val, detail
            FROM (
                SELECT * FROM ruts
                UNION ALL
                SELECT * FROM drops
                UNION ALL
                SELECT * FROM unver
            ) all_flares
            ORDER BY bucket_ord, sort_metric ASC, task ASC, turn ASC
            """,
            [rut_thresh, attn_floor],
        )
        all_rows = cur.fetchall()
        rut_n = sum(1 for r in all_rows if r[0] == "v41_rut")
        attn_n = sum(1 for r in all_rows if r[0] == "l23_drop")
        unver_n = sum(1 for r in all_rows if r[0] == "unverified_merge")
        banner = f"[flares: v41_rut={rut_n} l23_drop={attn_n} unverified_merge={unver_n}]"
        return _build_payload(
            ["kind", "task", "actor", "turn", "val", "detail"],
            all_rows,
            banner=banner,
            max_keep=10,
        )

    if mode == "sql":
        sql_query = arg1
        max_rows = max(1, int(arg2) if arg2 else 16)
        cur = con.execute(sql_query)
        cols = [str(d[0]) for d in cur.description] if cur.description else ["ok"]
        rows = cur.fetchall() if cur.description else [[1]]
        return _build_payload(cols, rows, banner=None, max_keep=max_rows)

    raise ValueError(f"unknown trace mode: {mode}")


def run_trace_cli_bridge(
    *,
    mode: str,
    anchors_pq: str = "",
    expert_pq: str = "",
    attn_pq: str = "",
    sqlite_path: str = "",
    jsonl_path: str = "",
    arg1: str = "",
    arg2: str = "",
) -> dict[str, Any]:
    """Open an in-memory DuckDB session, mount views, and execute one `portia-lab trace` mode."""
    con = duckdb.connect(":memory:", config={"threads": 2})
    try:
        flags = mount_trace_views(
            con,
            anchors_pq=anchors_pq or None,
            expert_pq=expert_pq or None,
            attn_pq=attn_pq or None,
            sqlite_path=sqlite_path or None,
            jsonl_path=jsonl_path or None,
        )
        return execute_trace_query(con, flags, mode, arg1=arg1, arg2=arg2)
    finally:
        con.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 6:
        raise SystemExit(
            "usage: trace_queries.py <mode> <anchors_pq> <expert_pq> <attn_pq> <sqlite_path> <jsonl_path> [arg1] [arg2]"
        )
    payload = run_trace_cli_bridge(
        mode=args[0],
        anchors_pq=args[1],
        expert_pq=args[2],
        attn_pq=args[3],
        sqlite_path=args[4],
        jsonl_path=args[5],
        arg1=args[6] if len(args) > 6 else "",
        arg2=args[7] if len(args) > 7 else "",
    )
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
