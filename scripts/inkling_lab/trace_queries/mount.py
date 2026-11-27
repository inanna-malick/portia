from __future__ import annotations

from .. import trace_queries as _pkg
from . import Any, MountedTraceFlags, Path, Sequence, duckdb, json, os, pa, sqlite3


def mount_trace_views(
    con: duckdb.DuckDBPyConnection,
    *,
    anchors_pq: str | Path | None = None,
    expert_pq: str | Path | None = None,
    attn_pq: str | Path | None = None,
    sqlite_path: str | Path | None = None,
    jsonl_path: str | Path | Sequence[str | Path] | None = None,
    bundle_dir: str | Path | None = None,
) -> MountedTraceFlags:
    """Mount raw Parquet/SQLite/JSONL relations plus normalized `turns_v`, `episodes_v`, & `phenomena_v`,
    resolving generational `current` symlinks **once** so `anchors` (`anchors_v`), `expert_fires`
    (`expert_fires_v`), and `attn_spans` (`attn_spans_v`) never straddle two generations (`[R2-15]`)."""
    has_anchors = False
    has_expert = False
    has_attn = False
    has_sqlite_ep = False
    has_sqlite_turns = False
    has_jsonl = False
    jsonl_label = "turns_stream.jsonl"

    pinned_anc, pinned_exp, pinned_att, logical_bundle_root = _pkg._pin_trace_parquet_paths(
        anchors_pq, expert_pq, attn_pq, bundle_dir=bundle_dir
    )

    if pinned_anc and os.path.isfile(pinned_anc):
        con.execute(
            f"CREATE OR REPLACE VIEW anchors AS SELECT * FROM read_parquet({_pkg._sql_str(str(pinned_anc))})"
        )
        con.execute("CREATE OR REPLACE VIEW anchors_v AS SELECT * FROM anchors")
        has_anchors = True
    if pinned_exp and os.path.isfile(pinned_exp):
        con.execute(
            f"CREATE OR REPLACE VIEW expert_fires AS SELECT * FROM read_parquet({_pkg._sql_str(str(pinned_exp))})"
        )
        con.execute("CREATE OR REPLACE VIEW expert_fires_v AS SELECT * FROM expert_fires")
        has_expert = True
    if pinned_att and os.path.isfile(pinned_att):
        con.execute(
            f"CREATE OR REPLACE VIEW attn_spans AS SELECT * FROM read_parquet({_pkg._sql_str(str(pinned_att))})"
        )
        con.execute("CREATE OR REPLACE VIEW attn_spans_v AS SELECT * FROM attn_spans")
        has_attn = True

    # Collect JSONL sources (explicit `jsonl_path` plus auto-discovered `.episodes.jsonl`/`failures.jsonl` in same dir):
    jsonl_files = _pkg._parse_jsonl_paths_spec(jsonl_path)
    if jsonl_files:
        for base_file in list(jsonl_files):
            for extra in _pkg._discover_sibling_episode_jsonls(base_file.parent):
                if extra not in jsonl_files:
                    jsonl_files.append(extra)
    elif logical_bundle_root is not None or sqlite_path:
        ref_parent = (
            logical_bundle_root
            if logical_bundle_root is not None
            else _pkg.Path(str(sqlite_path)).parent
        )
        jsonl_files.extend(_pkg._discover_sibling_episode_jsonls(ref_parent))

    sqlite_episodes: dict[str, set[str]] = {}
    sqlite_dir = _pkg.Path(sqlite_path).resolve().parent if sqlite_path else None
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
                for row in ep_rows:
                    if row.get("task_id") and row.get("episode_id"):
                        sqlite_episodes.setdefault(str(row["task_id"]), set()).add(str(row["episode_id"]))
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
                "truncated_any": pa.array([], type=pa.bool_()),
                "visit41_anchor_id": pa.array([], type=pa.int64()),
                "v41_whitened_max_lag4_cos": pa.array([], type=pa.float64()),
                "min_clause_mass": pa.array([], type=pa.float64()),
                "l23_clause_attn_mass_json": pa.array([], type=pa.string()),
            }
        ),
    )

    _pkg._mount_anchor_turns(con, has_anchors, has_attn)
    _pkg._mount_sqlite_turns(con, has_sqlite_turns, has_sqlite_ep)

    # 3. Normalize `turns_jsonl` (`turns_stream.jsonl` AND `.episodes.jsonl` / `failures.jsonl`):
    norm_j_rows: list[dict[str, Any]] = []
    norm_j_ep_rows: list[dict[str, Any]] = []
    legacy_packets: dict[str, set[str]] = {}
    explicit_episode_ids: set[str] = set()
    if jsonl_files:
        primary_jl = jsonl_files[0]
        jsonl_label = primary_jl.name
        con.execute(
            f"CREATE OR REPLACE VIEW turns_jsonl AS SELECT * FROM read_json_auto({_pkg._sql_str(str(primary_jl))})"
        )
        has_jsonl = True
        for jl_file in jsonl_files:
            same_run_dir = jl_file.resolve().parent == sqlite_dir
            is_failures_file = "failure" in jl_file.name.lower()
            default_group = "gym" if (jl_file.name.endswith(".episodes.jsonl") or is_failures_file) else "jsonl"
            with jl_file.open("r", encoding="utf-8") as fh:
                for idx, raw_line in enumerate(fh):
                    txt = raw_line.strip()
                    if not txt:
                        continue
                    rec = json.loads(txt)
                    if not isinstance(rec, dict):
                        continue
                    explicit_id = rec.get("attempt_id") or rec.get("episode_id") or rec.get("run_id")
                    packet = None
                    # Shape A: `GymEpisodeLedgerRecord` (`<out_json>.episodes.jsonl`)
                    if "status" in rec and ("episode" in rec or "error" in rec):
                        st = str(rec.get("status") or "").strip().lower()
                        if st == "completed" and isinstance(rec.get("episode"), dict):
                            packet = rec["episode"]
                        else:
                            tid = str(rec.get("task_id") or f"err_{idx}")
                            norm_ep_rows_item = {
                                "episode_id": str(explicit_id or f"{jl_file}#{idx + 1}"),
                                "task_id": tid,
                                "group_key": default_group,
                                "passed": None,
                                "explicit_turns": 0,
                                "explicit_posture": "errored",
                            }
                            norm_j_ep_rows.append(norm_ep_rows_item)
                            if explicit_id:
                                explicit_episode_ids.add(str(explicit_id))
                            continue
                    # Shape B: `GymEpisodeForensicPacket` (`failures.jsonl` or forensic dump)
                    elif (
                        "patch_receipt" in rec
                        or "verifier_receipt" in rec
                        or "actor_turn_records" in rec
                        or "final_epistemic_state" in rec
                    ):
                        packet = rec
                    if packet is not None:
                        explicit_id = (packet.get("attempt_id") or packet.get("episode_id")
                                       or packet.get("run_id") or explicit_id)
                        receipt = packet.get("patch_receipt") or {}
                        fallback_id = str(explicit_id or receipt.get("container_id") or f"{jl_file}#{idx + 1}")
                        _pkg._extract_forensic_packet_rows(
                            packet,
                            default_group=default_group,
                            fallback_id=fallback_id,
                            norm_j_rows=norm_j_rows,
                            norm_ep_rows=norm_j_ep_rows,
                        )
                        if explicit_id:
                            explicit_episode_ids.add(str(explicit_id))
                        elif same_run_dir and packet.get("task_id"):
                            legacy_packets.setdefault(str(packet["task_id"]), set()).add(fallback_id)
                        continue
                    # Shape C: `ActorTurnStreamRecord` (`turns_stream.jsonl`)
                    eid = str(rec.get("attempt_id") or rec.get("episode_id") or rec.get("run_id") or rec.get("task_id") or "default")
                    tid_task = str(rec.get("task_id") or eid)
                    raw_masses = rec.get("l23_clause_attn_mass")
                    if raw_masses is None:
                        raw_masses = rec.get("l23_clause_attn_mass_json")
                    min_m, norm_js = _pkg._parse_mass_json_min_and_norm(raw_masses)
                    ok_raw = rec.get("outcome_ok")
                    outcome_ok = (
                        bool(ok_raw)
                        if isinstance(ok_raw, bool)
                        else (int(ok_raw) != 0 if ok_raw is not None else (not is_failures_file))
                    )
                    parent_raw = rec.get("parent_actor_id")
                    parent_str = str(parent_raw) if parent_raw not in (None, "") else None
                    cos_raw = rec.get("v41_whitened_max_lag4_cos")
                    v41_aid = rec.get("visit41_anchor_id")
                    ch_str = str(rec.get("channel") or "content_text")
                    mutated = bool(
                        rec.get("mutated")
                        if rec.get("mutated") is not None
                        else (
                            outcome_ok
                            and ch_str in ("edit", "commit")
                            and rec.get("jj_op_id") is not None
                            and rec.get("jj_op_id") != rec.get("pre_turn_jj_op_id")
                        )
                    )
                    norm_j_rows.append(
                        {
                            "episode_id": eid,
                            "raw_task_id": tid_task,
                            "group_key": str(
                                rec.get("arm")
                                or rec.get("suite")
                                or ("failures" if is_failures_file else "jsonl")
                            ),
                            "global_step": int(rec["global_step"]) if rec.get("global_step") is not None else idx,
                            "actor_id": str(rec.get("actor_id") or "root"),
                            "parent_actor_id": parent_str,
                            "turn_id": int(rec["turn_id"]) if rec.get("turn_id") is not None else 0,
                            "role_stance": _pkg._normalize_posture_value(rec.get("role_stance") or "implementer"),
                            "channel": ch_str,
                            "posture_after": _pkg._normalize_posture_value(rec.get("posture_after")),
                            "outcome_ok": outcome_ok,
                            "h0_pass_any": rec.get("h0_pass") if isinstance(rec.get("h0_pass"), bool) else None,
                            "mutated_any": mutated,
                            "truncated_any": bool(rec.get("payload_truncated") or rec.get("thinking_truncated")),
                            "visit41_anchor_id": int(v41_aid) if rec.get("visit41_anchor_id") is not None else None,
                            "v41_whitened_max_lag4_cos": float(cos_raw) if cos_raw is not None else None,
                            "min_clause_mass": min_m,
                            "l23_clause_attn_mass_json": norm_js,
                        }
                    )

    # Reconcile old gym reports with the SQLite trace in the same run directory.
    legacy_ids: dict[tuple[str, str], str] = {}
    for task_id, packet_ids in legacy_packets.items():
        episode_ids = sqlite_episodes.get(task_id, set())
        for packet_id, episode_id in _pkg._legacy_packet_episode_ids(
            task_id, packet_ids, episode_ids, explicit_episode_ids,
        ).items():
            legacy_ids[task_id, packet_id] = episode_id
    for rows, task_key in ((norm_j_rows, "raw_task_id"), (norm_j_ep_rows, "task_id")):
        for row in rows:
            episode_id = row["episode_id"]
            row["episode_id"] = legacy_ids.get((row[task_key], episode_id), episode_id)

    if norm_j_rows:
        # Deduplicate if both `turns_stream.jsonl` and `.episodes.jsonl` reported the same `(episode_id, global_step)`:
        dedup_j: dict[tuple[str, int, str], dict[str, Any]] = {}
        for row in norm_j_rows:
            key = (row["episode_id"], int(row["global_step"]), row["actor_id"])
            if key not in dedup_j:
                dedup_j[key] = row
        con.register(
            "_jsonl_turns_tbl",
            pa.Table.from_pylist(
                list(dedup_j.values()),
                schema=con.table("_empty_norm_turns").to_arrow_table().schema,
            ),
        )
        con.execute("CREATE OR REPLACE TEMP VIEW _jsonl_turns_norm AS SELECT * FROM _jsonl_turns_tbl")
    else:
        con.execute("CREATE OR REPLACE TEMP VIEW _jsonl_turns_norm AS SELECT * FROM _empty_norm_turns")

    ep_schema = pa.schema(
        [
            pa.field("episode_id", pa.string()),
            pa.field("task_id", pa.string()),
            pa.field("group_key", pa.string()),
            pa.field("passed", pa.bool_()),
            pa.field("explicit_turns", pa.int64()),
            pa.field("explicit_posture", pa.string()),
        ]
    )
    if norm_j_ep_rows:
        dedup_ep: dict[str, dict[str, Any]] = {}
        for er in norm_j_ep_rows:
            if er["episode_id"] not in dedup_ep or er["passed"] is not None:
                dedup_ep[er["episode_id"]] = er
        con.register("_jsonl_ep_tbl", pa.Table.from_pylist(list(dedup_ep.values()), schema=ep_schema))
        con.execute("CREATE OR REPLACE TEMP VIEW _jsonl_episodes_norm AS SELECT * FROM _jsonl_ep_tbl")
    else:
        con.register("_jsonl_ep_empty", pa.Table.from_pylist([], schema=ep_schema))
        con.execute("CREATE OR REPLACE TEMP VIEW _jsonl_episodes_norm AS SELECT * FROM _jsonl_ep_empty")

    # Join on the recorded episode, actor, and global event index. Actor-local turn IDs can repeat after a rewind.
    # Old Parquet exports sometimes carry only task_id. A unique matching episode from
    # another source can resolve that legacy key without conflating repeated attempts.
    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW _turns_merged_v AS
        WITH attempts AS (
            SELECT raw_task_id, episode_id FROM _sqlite_turns_norm
            UNION
            SELECT raw_task_id, episode_id FROM _jsonl_turns_norm
            UNION
            SELECT raw_task_id, episode_id FROM _anchors_turns_norm
        ), legacy_ids AS (
            SELECT raw_task_id, MIN(episode_id) AS episode_id FROM attempts
            WHERE raw_task_id != episode_id
            GROUP BY raw_task_id HAVING COUNT(*) = 1
        ), sources AS (
            SELECT 1 AS priority, CAST(NULL AS VARCHAR) AS d1_arm, * FROM _sqlite_turns_norm
            UNION ALL
            SELECT 2 AS priority,
                NULLIF(a.group_key, 'default') AS d1_arm,
                a.* EXCLUDE (legacy_task_id) REPLACE (COALESCE(l.episode_id, a.episode_id) AS episode_id)
            FROM _anchors_turns_norm a
            LEFT JOIN legacy_ids l ON a.legacy_task_id AND a.episode_id = a.raw_task_id AND a.raw_task_id = l.raw_task_id
            UNION ALL
            SELECT 3 AS priority, CAST(NULL AS VARCHAR) AS d1_arm, * FROM _jsonl_turns_norm
        ), turns AS (
            SELECT episode_id, actor_id, global_step,
                FIRST(turn_id ORDER BY priority) AS turn_id,
                FIRST(raw_task_id ORDER BY priority) AS raw_task_id,
                COALESCE(
                    FIRST(d1_arm ORDER BY priority) FILTER (WHERE d1_arm IS NOT NULL),
                    FIRST(group_key ORDER BY priority)
                ) AS group_key,
                FIRST(d1_arm ORDER BY priority) FILTER (WHERE d1_arm IS NOT NULL) AS observed_d1_arm,
                FIRST(parent_actor_id ORDER BY priority) FILTER (WHERE parent_actor_id IS NOT NULL) AS parent_actor_id,
                FIRST(role_stance ORDER BY priority) AS role_stance,
                FIRST(channel ORDER BY priority) AS channel,
                FIRST(posture_after ORDER BY priority) FILTER (WHERE posture_after IS NOT NULL) AS posture_after,
                FIRST(outcome_ok ORDER BY priority) AS outcome_ok,
                FIRST(h0_pass_any ORDER BY priority) FILTER (WHERE h0_pass_any IS NOT NULL) AS h0_pass_any,
                BOOL_OR(mutated_any) AS mutated_any,
                BOOL_OR(truncated_any) AS truncated_any,
                FIRST(v41_whitened_max_lag4_cos ORDER BY priority) FILTER (WHERE v41_whitened_max_lag4_cos IS NOT NULL) AS v41_whitened_max_lag4_cos,
                FIRST(min_clause_mass ORDER BY priority) FILTER (WHERE min_clause_mass IS NOT NULL) AS min_clause_mass,
                FIRST(l23_clause_attn_mass_json ORDER BY priority) FILTER (WHERE l23_clause_attn_mass_json IS NOT NULL) AS l23_clause_attn_mass_json
            FROM sources GROUP BY episode_id, actor_id, global_step
        )
        SELECT *, LAG(min_clause_mass) OVER (
            PARTITION BY episode_id, actor_id ORDER BY global_step, turn_id
        ) AS prev_clause_mass
        FROM turns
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
            LAG(posture_after) OVER (
                PARTITION BY episode_id, actor_id ORDER BY global_step, turn_id
            ) AS posture_before,
            posture_after,
            outcome_ok,
            v41_whitened_max_lag4_cos,
            min_clause_mass,
            l23_clause_attn_mass_json
        FROM _turns_merged_v
        """
    )

    # 5. Build canonical normalized `episodes_v` (combining SQLite `exo_episodes`, JSONL forensic/ledger packets, and turn rollups):
    if has_sqlite_ep:
        e_cols = _pkg._table_columns(con, "exo_episodes")
        e_eid = "COALESCE(TRY_CAST(episode_id AS VARCHAR), 'default')" if "episode_id" in e_cols else "'default'"
        e_tid = "COALESCE(TRY_CAST(task_id AS VARCHAR), " + e_eid + ")" if "task_id" in e_cols else e_eid
        e_suite = "COALESCE(NULLIF(TRY_CAST(suite AS VARCHAR), ''), 'gym')" if "suite" in e_cols else "'gym'"
        e_turns = _pkg._col_or_default(e_cols, "turns_executed", "BIGINT", "NULL")
        e_posture = "NULLIF(TRY_CAST(final_posture AS VARCHAR), '')" if "final_posture" in e_cols else "CAST(NULL AS VARCHAR)"
        e_verdict = "COALESCE(TRY_CAST(verdict AS VARCHAR), '')" if "verdict" in e_cols else "''"
        e_reward = _pkg._col_or_default(e_cols, "reward", "DOUBLE")
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW _sqlite_episodes_norm AS
            SELECT
                {e_eid} AS episode_id,
                {e_tid} AS task_id,
                {e_suite} AS group_key,
                CASE WHEN {e_verdict} IN ('passed', 'failed') THEN {e_verdict} = 'passed'
                     WHEN {e_reward} BETWEEN 0 AND 1 THEN {e_reward} = 1 END AS passed,
                {e_turns} AS explicit_turns,
                {e_posture} AS explicit_posture
            FROM exo_episodes
            """
        )
    else:
        con.execute("CREATE OR REPLACE TEMP VIEW _sqlite_episodes_norm AS SELECT * FROM _jsonl_episodes_norm WHERE FALSE")

    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW _explicit_episodes_norm AS
        SELECT episode_id, COALESCE(s.task_id, j.task_id) AS task_id,
               COALESCE(s.group_key, j.group_key) AS group_key, COALESCE(s.passed, j.passed) AS passed,
               COALESCE(s.explicit_turns, j.explicit_turns) AS explicit_turns,
               COALESCE(s.explicit_posture, j.explicit_posture) AS explicit_posture
        FROM _sqlite_episodes_norm s FULL JOIN _jsonl_episodes_norm j USING (episode_id)
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW episodes_v AS
        WITH turn_rollups AS (
            SELECT episode_id, FIRST(raw_task_id ORDER BY global_step, turn_id) AS task_id,
                   FIRST(group_key ORDER BY global_step, turn_id) AS group_key,
                   FIRST(observed_d1_arm ORDER BY global_step, turn_id) FILTER (WHERE observed_d1_arm IS NOT NULL) AS observed_d1_arm,
                   COUNT(*) AS turn_rows, COUNT(*) FILTER (WHERE NOT outcome_ok) AS bounced_count,
                   CASE WHEN COUNT(DISTINCT h0_pass_any) = 1 THEN BOOL_AND(h0_pass_any) END AS h0_pass,
                   LAST(posture_after ORDER BY global_step, turn_id) FILTER (WHERE actor_id = 'root') AS root_posture,
                   LAST(posture_after ORDER BY global_step, turn_id) AS last_posture
            FROM _turns_merged_v GROUP BY episode_id
        )
        SELECT episode_id, COALESCE(e.task_id, t.task_id) AS task_id,
               COALESCE(t.observed_d1_arm, e.group_key, t.group_key) AS group_key,
               COALESCE(e.passed, t.h0_pass) AS passed,
               COALESCE(e.explicit_turns, t.turn_rows, 0) AS turns_count,
               COALESCE(t.bounced_count, 0) AS bounced_count,
               COALESCE(e.explicit_posture, t.root_posture, t.last_posture) AS final_posture
        FROM _explicit_episodes_norm e FULL JOIN turn_rollups t USING (episode_id)
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW phenomena_v AS
        SELECT
            'v41_rut' AS bucket,
            episode_id,
            actor_id,
            turn_id,
            v41_whitened_max_lag4_cos AS metric
        FROM _turns_merged_v
        WHERE v41_whitened_max_lag4_cos IS NOT NULL AND v41_whitened_max_lag4_cos >= 0.85
        UNION ALL
        SELECT
            'l23_clause_drop' AS bucket,
            episode_id,
            actor_id,
            turn_id,
            min_clause_mass AS metric
        FROM _turns_merged_v
        WHERE min_clause_mass IS NOT NULL
          AND (
              min_clause_mass < 0.05
              OR (prev_clause_mass IS NOT NULL AND (prev_clause_mass - min_clause_mass >= 0.15 OR min_clause_mass <= 0.45 * prev_clause_mass))
          )
        UNION ALL
        SELECT
            'premature_respond_bounce' AS bucket,
            episode_id,
            actor_id,
            turn_id,
            1.0 AS metric
        FROM _turns_merged_v
        WHERE channel = 'respond' AND NOT outcome_ok
        UNION ALL
        SELECT
            'subagent_merge_unverified' AS bucket,
            episode_id,
            actor_id,
            turn_id,
            1.0 AS metric
        FROM _turns_merged_v
        WHERE posture_after IN ('unverified_merge', 'integration_unverified')
        UNION ALL
        SELECT
            'tool_bounce_or_miss' AS bucket,
            episode_id,
            actor_id,
            turn_id,
            1.0 AS metric
        FROM _turns_merged_v
        WHERE NOT outcome_ok AND channel != 'respond'
        UNION ALL
        SELECT
            'truncated_turn' AS bucket,
            episode_id,
            actor_id,
            turn_id,
            1.0 AS metric
        FROM _turns_merged_v
        WHERE truncated_any
        """
    )

    return _pkg.MountedTraceFlags(
        has_anchors=has_anchors,
        has_expert_fires=has_expert,
        has_attn_spans=has_attn,
        has_sqlite_episodes=has_sqlite_ep,
        has_sqlite_turns=has_sqlite_turns,
        has_turns_jsonl=has_jsonl,
        jsonl_label=jsonl_label,
    )
