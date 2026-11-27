from __future__ import annotations

from .. import trace_queries as _pkg
from . import Any, MountedTraceFlags, Sequence, duckdb, json, sys


def execute_trace_query(
    con: duckdb.DuckDBPyConnection,
    flags: MountedTraceFlags,
    mode: str,
    arg1: str = "",
    arg2: str = "",
) -> dict[str, Any]:
    """Execute `status`, `tree`, `flares`, `phenomena`, `html`, or read-only `sql`."""
    if mode == "status":
        cur = con.execute(
            """
            SELECT
                group_key AS arm,
                COUNT(*) AS tasks,
                SUM(CASE WHEN passed THEN 1 ELSE 0 END) AS passed,
                ROUND(100.0 * SUM(CASE WHEN passed THEN 1 ELSE 0 END) / NULLIF(COUNT(passed), 0), 1) AS pass_pct,
                COUNT(*) FILTER (WHERE passed IS NULL) AS ungraded,
                SUM(turns_count) AS turns,
                ROUND(AVG(turns_count), 1) AS avg_t,
                SUM(bounced_count) AS bounced
            FROM episodes_v
            GROUP BY group_key
            ORDER BY group_key
            """
        )
        cols = [str(d[0]) for d in cur.description]
        return _pkg._build_payload(cols, cur.fetchall(), banner=f"[trace status: {flags.source_label()}]")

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
        return _pkg._build_payload(cols, cur.fetchall(), banner=f"[trace tree: task={target_task}]")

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
                FROM _turns_merged_v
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
                FROM _turns_merged_v
                WHERE min_clause_mass IS NOT NULL
                  AND (
                      min_clause_mass < ?
                      OR (
                          prev_clause_mass IS NOT NULL
                          AND (
                              prev_clause_mass - min_clause_mass >= 0.15
                              OR min_clause_mass <= 0.45 * prev_clause_mass
                          )
                      )
                  )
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
                  AND NOT EXISTS (
                      SELECT 1 FROM turns_v tv
                      WHERE tv.episode_id = e.episode_id
                        AND tv.posture_after = 'unverified_merge'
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
        return _pkg._build_payload(
            ["kind", "task", "actor", "turn", "val", "detail"],
            all_rows,
            banner=banner,
            max_keep=10,
        )

    if mode == "phenomena":
        cur = con.execute(
            """
            SELECT
                bucket,
                COUNT(DISTINCT episode_id) AS episodes,
                COUNT(*) AS turns,
                FIRST(episode_id ORDER BY metric DESC, turn_id ASC) AS sample_ep,
                FIRST(actor_id ORDER BY metric DESC, turn_id ASC) AS sample_actor,
                MAX(metric) AS peak_val
            FROM phenomena_v
            GROUP BY bucket
            ORDER BY turns DESC, bucket ASC
            """
        )
        cols = [str(d[0]) for d in cur.description]
        rows = cur.fetchall()
        return _pkg._build_payload(
            cols,
            rows,
            banner=f"[phenomena: {flags.source_label()} buckets={len(rows)}]",
            max_keep=10,
        )

    if mode == "html":
        out_html = _pkg.Path(arg1 or "trace_timeline.html")
        return _pkg.render_trace_html_report(con, flags, out_html, task_filter=arg2)

    if mode == "sql":
        safe_sql = _pkg.validate_readonly_trace_sql(arg1)
        max_rows = max(1, int(arg2) if arg2 else 16)
        cur = con.execute(safe_sql)
        cols = [str(d[0]) for d in cur.description] if cur.description else ["ok"]
        rows = cur.fetchall() if cur.description else [[1]]
        return _pkg._build_payload(cols, rows, banner=None, max_keep=max_rows)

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
        flags = _pkg.mount_trace_views(
            con,
            anchors_pq=anchors_pq or None,
            expert_pq=expert_pq or None,
            attn_pq=attn_pq or None,
            sqlite_path=sqlite_path or None,
            jsonl_path=jsonl_path or None,
        )
        return _pkg.execute_trace_query(con, flags, mode, arg1=arg1, arg2=arg2)
    finally:
        con.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 6:
        raise SystemExit(
            "usage: trace_queries.py <mode> <anchors_pq> <expert_pq> <attn_pq> <sqlite_path> <jsonl_path> [arg1] [arg2]"
        )
    payload = _pkg.run_trace_cli_bridge(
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
