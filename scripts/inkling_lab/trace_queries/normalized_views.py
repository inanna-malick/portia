from __future__ import annotations

from .. import trace_queries as _pkg
from . import Any, duckdb, pa


def _mount_anchor_turns(con: duckdb.DuckDBPyConnection, has_anchors: bool, has_attn: bool) -> None:
    # 1. Normalize `anchors` (+ `attn_spans`, preferring Visit 47 `L23` post-sink without Visit 23 dilution):
    if has_anchors:
        a_cols = _pkg._table_columns(con, "anchors")
        aid_expr = _pkg._col_or_default(a_cols, "anchor_id", "BIGINT", "0")
        id_fields = [
            f"NULLIF(TRY_CAST({name} AS VARCHAR), '')"
            for name in ("attempt_id", "episode_id", "run_id") if name in a_cols
        ]
        attempt_expr = "COALESCE(" + ", ".join([*id_fields, "NULL"]) + ")" if id_fields else "NULL"
        legacy_task_expr = _pkg._col_or_default(a_cols, "task_id", "VARCHAR")
        ep_col_expr = f"COALESCE({attempt_expr}, NULLIF({legacy_task_expr}, ''), 'default')"
        task_expr = (
            "COALESCE(NULLIF(TRY_CAST(task_id AS VARCHAR), ''), 'default')"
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
        turn_expr = (
            _pkg._col_or_default(a_cols, "turn_id", "BIGINT", "0")
            if "turn_id" in a_cols
            else _pkg._col_or_default(a_cols, "turn_seq", "BIGINT", "0")
        )
        step_expr = (
            _pkg._col_or_default(a_cols, "turn_seq", "BIGINT", "0")
            if "turn_seq" in a_cols
            else turn_expr
        )
        tok_expr = _pkg._col_or_default(a_cols, "tok_idx", "BIGINT", "0")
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
        explicit_posture_expr = (
            "NULLIF(TRY_CAST(posture_after AS VARCHAR), '')"
            if "posture_after" in a_cols
            else "CAST(NULL AS VARCHAR)"
        )
        phenom_expr = (
            "COALESCE(TRY_CAST(phenomenon_tag AS VARCHAR), '')"
            if "phenomenon_tag" in a_cols
            else "''"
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
        h0_expr = _pkg._col_or_default(a_cols, "h0_pass", "BOOLEAN")
        v41_expr = _pkg._col_or_default(a_cols, "v41_whitened_max_lag4_cos", "DOUBLE", "NULL")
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
        primary_conditions = []
        if "anchor_kind" in a_cols:
            primary_conditions.append("COALESCE(anchor_kind, '') NOT IN ('k_div', 'k_div_pre_cursor')")
        if "trajectory_role" in a_cols:
            primary_conditions.append("COALESCE(trajectory_role, 'primary') = 'primary'")
        kind_filter_sql = "WHERE " + " AND ".join(primary_conditions) if primary_conditions else ""

        if has_attn:
            s_cols = _pkg._table_columns(con, "attn_spans")
            s_aid = _pkg._col_or_default(s_cols, "anchor_id", "BIGINT", "-1")
            s_vis = _pkg._col_or_default(s_cols, "visit_idx", "BIGINT", "-1")
            s_kind = (
                "COALESCE(TRY_CAST(span_kind AS VARCHAR), '')"
                if "span_kind" in s_cols
                else "''"
            )
            s_mass = _pkg._col_or_default(s_cols, "attn_mass", "DOUBLE", "NULL")
            # Isolate Visit 47 (`L23` post-sink Coda) without averaging/diluting with Visit 23;
            # fall back to Visit 23 only if Visit 47 was not captured for that anchor.
            con.execute(
                f"""
                CREATE OR REPLACE TEMP VIEW _anchor_clause_span_means AS
                WITH raw_goal AS (
                    SELECT
                        {s_aid} AS anchor_id,
                        {s_vis} AS visit_idx,
                        {s_kind} AS span_kind,
                        {s_mass} AS attn_mass
                    FROM attn_spans
                    WHERE ({s_kind} LIKE 'goal_clause%' OR {s_kind} LIKE 'clause_%')
                      AND {s_vis} IN (23, 47)
                      AND {s_mass} IS NOT NULL
                ),
                preferred_visit AS (
                    SELECT anchor_id, MAX(visit_idx) AS target_visit
                    FROM raw_goal
                    GROUP BY anchor_id
                )
                SELECT
                    g.anchor_id,
                    g.span_kind,
                    AVG(g.attn_mass) AS clause_mass
                FROM raw_goal g
                JOIN preferred_visit pv
                  ON pv.anchor_id = g.anchor_id
                 AND pv.target_visit = g.visit_idx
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

        # Gym records global_step in D1 turn_seq. It can differ from actor-local turn_id.
        anchor_step = "ta.step_hint" if "turn_seq" in a_cols else """
            ROW_NUMBER() OVER (PARTITION BY ta.episode_id
                               ORDER BY ta.step_hint, ta.turn_id, ta.min_tok_idx, ta.min_anchor_id, ta.actor_id) - 1
        """
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW _anchors_turns_norm AS
            WITH base_rows AS (
                SELECT
                    {aid_expr} AS anchor_id,
                    {ep_col_expr} AS base_ep_id,
                    ({attempt_expr} IS NULL) AS legacy_task_id,
                    {task_expr} AS raw_task_id,
                    {arm_expr} AS group_key,
                    {actor_expr} AS actor_id,
                    {parent_actor_expr} AS parent_actor_id,
                    COALESCE({turn_expr}, 0) AS turn_id,
                    COALESCE({step_expr}, 0) AS step_hint,
                    COALESCE({tok_expr}, 0) AS tok_idx,
                    {role_expr} AS role_stance,
                    {chan_expr} AS channel,
                    {explicit_posture_expr} AS explicit_posture,
                    {phenom_expr} AS phenomenon_tag,
                    {bounced_expr} AS bounced,
                    {mutated_expr} AS mutated,
                    {h0_expr} AS h0_pass,
                    {v41_expr} AS v41_cos,
                    {obs_expr} AS obs_preview,
                    {pay_expr} AS payload_preview
                FROM anchors
                {kind_filter_sql}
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
                    t.step_hint,
                    cm.span_kind,
                    AVG(cm.clause_mass) AS mean_mass
                FROM tagged t
                JOIN _anchor_clause_span_means cm ON cm.anchor_id = t.anchor_id
                GROUP BY 1, 2, 3, 4, 5
            ),
            turn_clause_agg AS (
                SELECT
                    episode_id,
                    actor_id,
                    turn_id,
                    step_hint,
                    MIN(mean_mass) AS min_clause_mass,
                    CAST(to_json(LIST(ROUND(mean_mass, 6) ORDER BY span_kind)) AS VARCHAR) AS l23_clause_attn_mass_json
                FROM turn_clause
                GROUP BY 1, 2, 3, 4
            ),
            turn_agg AS (
                SELECT
                    t.episode_id,
                    BOOL_AND(t.legacy_task_id) AS legacy_task_id,
                    FIRST(t.raw_task_id ORDER BY t.tok_idx, t.anchor_id) AS raw_task_id,
                    FIRST(t.group_key ORDER BY t.tok_idx, t.anchor_id) AS group_key,
                    MIN(t.anchor_id) AS min_anchor_id,
                    MIN(t.tok_idx) AS min_tok_idx,
                    t.actor_id,
                    FIRST(t.parent_actor_id ORDER BY t.tok_idx, t.anchor_id) AS parent_actor_id,
                    t.turn_id,
                    t.step_hint,
                    FIRST(t.role_stance ORDER BY t.tok_idx, t.anchor_id) AS role_stance,
                    LAST(t.channel ORDER BY t.tok_idx, t.anchor_id) AS channel,
                    LAST(t.explicit_posture ORDER BY t.tok_idx, t.anchor_id) AS posture_after,
                    NOT BOOL_OR(t.bounced) AS outcome_ok,
                    CASE WHEN COUNT(DISTINCT t.h0_pass) = 1 THEN BOOL_AND(t.h0_pass) END AS h0_pass_any,
                    BOOL_OR(t.mutated) AS mutated_any,
                    BOOL_OR(t.phenomenon_tag ILIKE '%truncated%' OR t.obs_preview ILIKE '%truncated%') AS truncated_any,
                    MAX(t.anchor_id) AS visit41_anchor_id,
                    MAX(t.v41_cos) AS v41_whitened_max_lag4_cos
                FROM tagged t
                GROUP BY t.episode_id, t.actor_id, t.turn_id, t.step_hint
            )
            SELECT
                ta.episode_id,
                ta.raw_task_id,
                ta.group_key,
                CAST({anchor_step} AS BIGINT) AS global_step,
                ta.actor_id,
                ta.parent_actor_id,
                ta.turn_id,
                ta.role_stance,
                ta.channel,
                ta.posture_after,
                ta.outcome_ok,
                ta.h0_pass_any,
                ta.mutated_any,
                ta.truncated_any,
                ta.visit41_anchor_id,
                ta.v41_whitened_max_lag4_cos,
                ca.min_clause_mass,
                ca.l23_clause_attn_mass_json,
                ta.legacy_task_id
            FROM turn_agg ta
            LEFT JOIN turn_clause_agg ca
              ON ca.episode_id = ta.episode_id
             AND ca.actor_id = ta.actor_id
             AND ca.turn_id = ta.turn_id
             AND ca.step_hint = ta.step_hint
            """
        )
    else:
        con.execute("CREATE OR REPLACE TEMP VIEW _anchors_turns_norm AS SELECT *, FALSE AS legacy_task_id FROM _empty_norm_turns")



def _mount_sqlite_turns(con: duckdb.DuckDBPyConnection, has_sqlite_turns: bool, has_sqlite_ep: bool) -> None:
    # 2. Normalize `exo_turns` (+ `exo_episodes` metadata when present):
    if has_sqlite_turns:
        raw_sqlite_rows = con.execute("SELECT * FROM exo_turns").fetchall()
        ep_map: dict[str, tuple[str, str]] = {}
        if has_sqlite_ep:
            e_cols = _pkg._table_columns(con, "exo_episodes")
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
            min_m, norm_js = _pkg._parse_mass_json_min_and_norm(rec.get("l23_clause_attn_mass_json"))
            ok_raw = rec.get("outcome_ok")
            outcome_ok = bool(ok_raw) if isinstance(ok_raw, bool) else (int(ok_raw) != 0 if ok_raw is not None else True)
            parent_raw = rec.get("parent_actor_id")
            parent_str = str(parent_raw) if parent_raw not in (None, "") else None
            cos_raw = rec.get("v41_whitened_max_lag4_cos")
            v41_aid = rec.get("visit41_anchor_id")
            ch_str = str(rec.get("channel") or "content_text")
            mutated = bool(
                outcome_ok
                and ch_str in ("edit", "commit")
                and rec.get("jj_op_id") is not None
                and rec.get("jj_op_id") != rec.get("pre_turn_jj_op_id")
            )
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
                    "channel": ch_str,
                    "posture_after": _pkg._normalize_posture_value(rec.get("posture_after")),
                    "outcome_ok": outcome_ok,
                    "h0_pass_any": None,
                    "mutated_any": mutated,
                    "truncated_any": False,
                    "visit41_anchor_id": int(v41_aid) if v41_aid is not None else None,
                    "v41_whitened_max_lag4_cos": float(cos_raw) if cos_raw is not None else None,
                    "min_clause_mass": min_m,
                    "l23_clause_attn_mass_json": norm_js,
                }
            )
        if norm_s_rows:
            con.register(
                "_sqlite_turns_tbl",
                pa.Table.from_pylist(
                    norm_s_rows, schema=con.table("_empty_norm_turns").to_arrow_table().schema
                ),
            )
            con.execute("CREATE OR REPLACE TEMP VIEW _sqlite_turns_norm AS SELECT * FROM _sqlite_turns_tbl")
        else:
            con.execute("CREATE OR REPLACE TEMP VIEW _sqlite_turns_norm AS SELECT * FROM _empty_norm_turns")
    else:
        con.execute("CREATE OR REPLACE TEMP VIEW _sqlite_turns_norm AS SELECT * FROM _empty_norm_turns")
