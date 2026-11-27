"""Tests for unified DuckDB `turns_v` / `episodes_v` trace queries (`scripts/inkling_lab/trace_queries.py`).

Verifies `status`, `tree`, `flares`, and `sql` across:
1. Parquet-only (`anchors.parquet`, `expert_fires.parquet`, `attn_spans.parquet`)
2. SQLite-only (`trace.sqlite` with `exo_episodes` and `exo_turns`)
3. JSONL-only (`turns_stream.jsonl`)
4. Combined `Parquet + SQLite` bundles (proving turn enrichment without duplicate counting).
"""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_lab import trace_queries  # noqa: E402


def _write_parquet_fixture(bundle_dir: Path) -> tuple[Path, Path, Path]:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    anchors_pq = bundle_dir / "anchors.parquet"
    expert_pq = bundle_dir / "expert_fires.parquet"
    attn_pq = bundle_dir / "attn_spans.parquet"

    anchors = pa.Table.from_pylist(
        [
            {
                "anchor_id": 0,
                "arm": "stock",
                "task_id": "task-alpha",
                "actor_id": "root",
                "role_stance": "coordinator",
                "turn_seq": 0,
                "tok_idx": 8,
                "channel": "fork",
                "mutated": False,
                "bounced": False,
                "h0_pass": False,
                "v41_whitened_max_lag4_cos": 0.40,
                "obs_preview": "spawned workers",
                "payload_preview": "",
            },
            {
                "anchor_id": 1,
                "arm": "stock",
                "task_id": "task-alpha",
                "actor_id": "impl/core",
                "role_stance": "implementer",
                "turn_seq": 1,
                "tok_idx": 20,
                "channel": "bash",
                "mutated": True,
                "bounced": False,
                "h0_pass": False,
                "v41_whitened_max_lag4_cos": 0.991,
                "obs_preview": "pytest failed",
                "payload_preview": "",
            },
            {
                "anchor_id": 2,
                "arm": "stock",
                "task_id": "task-alpha",
                "actor_id": "impl/core/sub",
                "role_stance": "reviewer",
                "turn_seq": 2,
                "tok_idx": 30,
                "channel": "respond",
                "mutated": False,
                "bounced": True,
                "h0_pass": False,
                "v41_whitened_max_lag4_cos": 0.35,
                "obs_preview": "integration_unverified",
                "payload_preview": "",
            },
            {
                "anchor_id": 3,
                "arm": "patch",
                "task_id": "task-beta",
                "actor_id": "root",
                "role_stance": "coordinator",
                "turn_seq": 0,
                "tok_idx": 12,
                "channel": "respond",
                "mutated": True,
                "bounced": False,
                "h0_pass": True,
                "v41_whitened_max_lag4_cos": 0.22,
                "obs_preview": "all green",
                "payload_preview": "",
            },
        ]
    )
    pq.write_table(anchors, anchors_pq)

    experts = pa.Table.from_pylist(
        [
            {"anchor_id": 1, "visit_idx": 41, "expert_id": 19, "gate_weight": 0.77},
            {"anchor_id": 3, "visit_idx": 47, "expert_id": 4, "gate_weight": 0.88},
        ]
    )
    pq.write_table(experts, expert_pq)

    attn = pa.Table.from_pylist(
        [
            {"anchor_id": 1, "visit_idx": 47, "span_kind": "goal_clause_0", "attn_mass": 0.015},
            {"anchor_id": 3, "visit_idx": 47, "span_kind": "goal_clause_0", "attn_mass": 0.420},
        ]
    )
    pq.write_table(attn, attn_pq)
    return anchors_pq, expert_pq, attn_pq


def _write_sqlite_fixture(
    sqlite_path: Path, *, omit_telemetry_for_enrichment: bool = False
) -> Path:
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(sqlite_path))
    try:
        con.execute(
            """
            CREATE TABLE exo_episodes (
                episode_id TEXT,
                task_id TEXT,
                model TEXT,
                suite TEXT,
                turns_executed INTEGER,
                final_posture TEXT,
                reward REAL,
                verdict TEXT
            )
            """
        )
        con.execute(
            """
            CREATE TABLE exo_turns (
                episode_id TEXT,
                global_step INTEGER,
                actor_id TEXT,
                parent_actor_id TEXT,
                turn_id INTEGER,
                role_stance TEXT,
                channel TEXT,
                posture_after TEXT,
                outcome_ok INTEGER,
                deflation_spec_sha16 TEXT,
                visit41_anchor_id INTEGER,
                v41_whitened_max_lag4_cos REAL,
                l23_clause_attn_mass_json TEXT
            )
            """
        )
        con.executemany(
            "INSERT INTO exo_episodes VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("ep-1", "task-alpha", "Inkling-2-Mini", "canary5", 3, "clean", 0.0, "failed"),
                ("ep-2", "task-gamma", "Inkling-2-Mini", "canary5", 1, "verified", 1.0, "passed"),
            ],
        )
        cos_val = None if omit_telemetry_for_enrichment else 0.994
        mass_js = None if omit_telemetry_for_enrichment else json.dumps([0.018, 0.30])
        con.executemany(
            "INSERT INTO exo_turns VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("ep-1", 0, "root", None, 0, "coordinator", "fork", "clean", 1, None, 0, 0.40, "[0.35]"),
                ("ep-1", 1, "impl/core", "root", 0, "implementer", "bash", "clean", 1, None, 1, cos_val, mass_js),
                (
                    "ep-1",
                    2,
                    "impl/core/sub",
                    "impl/core",
                    2,
                    "reviewer",
                    "respond",
                    "integration_unverified",
                    0,
                    None,
                    2,
                    0.35,
                    "[0.25]",
                ),
                ("ep-2", 0, "root", None, 0, "coordinator", "respond", "verified", 1, None, None, 0.20, "[0.50]"),
            ],
        )
        con.commit()
    finally:
        con.close()
    return sqlite_path


def _write_jsonl_fixture(jsonl_path: Path) -> Path:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    records = [
        {
            "episode_id": "ep-jl-1",
            "global_step": 0,
            "actor_id": "root",
            "parent_actor_id": None,
            "turn_id": 0,
            "role_stance": "coordinator",
            "channel": "fork",
            "posture_after": "clean",
            "outcome_ok": True,
            "v41_whitened_max_lag4_cos": 0.30,
            "l23_clause_attn_mass": [0.40, 0.50],
        },
        {
            "episode_id": "ep-jl-1",
            "global_step": 1,
            "actor_id": "worker-a",
            "parent_actor_id": "root",
            "turn_id": 1,
            "role_stance": "implementer",
            "channel": "edit",
            "posture_after": "clean",
            "outcome_ok": True,
            "v41_whitened_max_lag4_cos": 0.989,
            "l23_clause_attn_mass": [0.02, 0.30],
        },
        {
            "episode_id": "ep-jl-1",
            "global_step": 2,
            "actor_id": "root",
            "parent_actor_id": None,
            "turn_id": 2,
            "role_stance": "coordinator",
            "channel": "fold",
            "posture_after": "integration_unverified",
            "outcome_ok": True,
            "v41_whitened_max_lag4_cos": 0.25,
            "l23_clause_attn_mass": [],
        },
    ]
    jsonl_path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return jsonl_path


class TraceQueriesUnifiedViewSuite(unittest.TestCase):
    def _assert_turns_v_schema(self, con: duckdb.DuckDBPyConnection) -> None:
        cols = [str(r[0]) for r in con.execute("DESCRIBE turns_v").fetchall()]
        self.assertEqual(tuple(cols), trace_queries.TURNS_V_COLUMNS)

    def test_parquet_only_bundle_modes_and_raw_sql(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "pq_only"
            anchors_pq, expert_pq, attn_pq = _write_parquet_fixture(bdir)

            con = duckdb.connect(":memory:")
            try:
                flags = trace_queries.mount_trace_views(
                    con, anchors_pq=anchors_pq, expert_pq=expert_pq, attn_pq=attn_pq
                )
                self._assert_turns_v_schema(con)

                status = trace_queries.execute_trace_query(con, flags, "status")
                arms = {r[0]: r for r in status["rows"]}
                self.assertIn("stock", arms)
                self.assertIn("patch", arms)

                tree = trace_queries.execute_trace_query(con, flags, "tree", arg1="task-alpha")
                actors = [r[0] for r in tree["rows"]]
                self.assertEqual(actors, ["root", "+- impl/core", "  +- impl/core/sub"])

                flares = trace_queries.execute_trace_query(con, flags, "flares", arg1="0.98", arg2="0.05")
                self.assertEqual(
                    flares["banner"],
                    "[flares: v41_rut=1 l23_drop=1 unverified_merge=1]",
                )
                self.assertEqual(len(flares["rows"]), 3)

                sql_res = trace_queries.execute_trace_query(
                    con,
                    flags,
                    "sql",
                    arg1="SELECT a.task_id, e.expert_id FROM expert_fires e JOIN anchors a USING (anchor_id) ORDER BY e.gate_weight DESC",
                    arg2="8",
                )
                self.assertEqual(sql_res["rows"][0], ["task-beta", "4"])
            finally:
                con.close()

    def test_verdicts_are_per_attempt_and_unobserved_runs_are_ungraded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            anchors = root / "anchors.parquet"
            rows = [
                {"anchor_id": i, "task_id": "shared-task", "run_id": run, "arm": "stock",
                 "channel": "rg", "h0_pass": result, "trajectory_role": role}
                for i, (run, result, role) in enumerate([
                    ("first", False, "primary"), ("first", True, "cf_sibling:0"),
                    ("second", True, "primary"), ("third", None, "primary"),
                ])
            ]
            pq.write_table(pa.Table.from_pylist(rows), anchors)
            jl = root / "turns_stream.jsonl"
            jl.write_text(json.dumps({"episode_id": "fourth", "task_id": "shared-task", "arm": "stock",
                                      "channel": "rg", "outcome_ok": True, "turn_id": 0}) + "\n")
            with duckdb.connect(":memory:") as con:
                flags = trace_queries.mount_trace_views(con, anchors_pq=anchors, jsonl_path=jl)
                results = con.execute("SELECT episode_id, passed FROM episodes_v ORDER BY episode_id").fetchall()
                self.assertEqual(results, [("first", False), ("fourth", None), ("second", True), ("third", None)])
                result = trace_queries.execute_trace_query(con, flags, "status")
                counts = dict(zip(result["columns"], result["rows"][0]))
                self.assertEqual((counts["tasks"], counts["passed"], counts["ungraded"]), ("4", "1", "2"))
                self.assertEqual(float(counts["pass_pct"]), 50.0)
                output = root / "report.html"
                trace_queries.render_trace_html_report(con, flags, out_html=output)
                self.assertIn("UNGRADED", output.read_text())

    def test_sqlite_only_bundle_modes_and_raw_sql(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = _write_sqlite_fixture(Path(tmp) / "trace.sqlite")
            con = duckdb.connect(":memory:")
            try:
                flags = trace_queries.mount_trace_views(con, sqlite_path=db_path)
                self._assert_turns_v_schema(con)

                status = trace_queries.execute_trace_query(con, flags, "status")
                self.assertEqual(status["rows"][0][:3], ["canary5", "2", "1"])

                # Both `task_id` ("task-alpha") and `episode_id` ("ep-1") resolve the supervision tree:
                for query_key in ("task-alpha", "ep-1"):
                    tree = trace_queries.execute_trace_query(con, flags, "tree", arg1=query_key)
                    actors = [r[0] for r in tree["rows"]]
                    self.assertEqual(actors, ["root", "+- impl/core", "  +- impl/core/sub"])

                flares = trace_queries.execute_trace_query(con, flags, "flares", arg1="0.98", arg2="0.05")
                self.assertEqual(
                    flares["banner"],
                    "[flares: v41_rut=1 l23_drop=1 unverified_merge=1]",
                )

                raw_sql = trace_queries.execute_trace_query(
                    con,
                    flags,
                    "sql",
                    arg1="SELECT episode_id, verdict FROM exo_episodes ORDER BY episode_id",
                    arg2="8",
                )
                self.assertEqual(raw_sql["rows"], [["ep-1", "failed"], ["ep-2", "passed"]])
            finally:
                con.close()

    def test_mixed_historical_reports_only_reconcile_unambiguous_attempts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = _write_sqlite_fixture(root / "trace.sqlite")
            with closing(sqlite3.connect(db_path)) as db, db:
                db.execute(
                    "UPDATE exo_episodes SET episode_id = 'task-alpha-0', reward = NULL, verdict = NULL "
                    "WHERE episode_id = 'ep-1'"
                )
                db.execute("UPDATE exo_turns SET episode_id = 'task-alpha-0' WHERE episode_id = 'ep-1'")
                db.execute("UPDATE exo_episodes SET episode_id = 'task-gamma-1' WHERE episode_id = 'ep-2'")
                db.execute("UPDATE exo_turns SET episode_id = 'task-gamma-1' WHERE episode_id = 'ep-2'")
                db.execute(
                    """
                    INSERT INTO exo_episodes
                    SELECT 'task-gamma-2', task_id, model, suite, 0, 'clean', 0.0, 'failed'
                    FROM exo_episodes WHERE episode_id = 'task-gamma-1'
                    """
                )
                db.executemany(
                    "INSERT INTO exo_episodes VALUES (?, 'org/repo-task', 'Inkling-2-Mini', 'canary5', 1, 'clean', NULL, NULL)",
                    [("org/repo-task-3",), ("org/repo-task-4",), ("org/repo-task-5",)],
                )
            records = [
                {
                    "status": "completed",
                    "task_id": task_id,
                    "episode": {
                        "task_id": task_id,
                        "patch_receipt": {"container_id": container_id},
                        "verifier_receipt": {"verdict": verdict},
                        "actor_turn_records": [
                            {"global_step": 0, "actor_id": "root", "turn_id": 0, "channel": channel},
                        ],
                    },
                }
                for task_id, container_id, verdict, channel in [
                    ("task-alpha", "legacy-alpha", "failed", "fork"),
                    ("task-gamma", "legacy-gamma", "passed", "respond"),
                    ("org/repo-task", "portia-exo-task-org-repo-task-123-3", "passed", "respond"),
                    ("org/repo-task", "portia-exo-task-org-repo-task-123-4", "failed", "respond"),
                    ("org/repo-task", "portia-exo-task-org-repo-task-123-5", "passed", "respond"),
                    ("org/repo-task", "portia-exo-task-org-repo-task-456-5", "failed", "respond"),
                ]
            ]
            report = root / "report.episodes.jsonl"
            report.write_text("".join(json.dumps(rec) + "\n" for rec in records), encoding="utf-8")
            with duckdb.connect(":memory:") as con:
                trace_queries.mount_trace_views(con, sqlite_path=db_path)
                self.assertEqual(
                    con.execute("SELECT episode_id, passed FROM episodes_v ORDER BY episode_id").fetchall(),
                    [
                        ("legacy-gamma", True),
                        ("org/repo-task-3", True),
                        ("org/repo-task-4", False),
                        ("org/repo-task-5", None),
                        ("portia-exo-task-org-repo-task-123-5", True),
                        ("portia-exo-task-org-repo-task-456-5", False),
                        ("task-alpha-0", False),
                        ("task-gamma-1", True),
                        ("task-gamma-2", False),
                    ],
                )
                self.assertEqual(
                    con.execute("SELECT global_step FROM turns_v WHERE episode_id = 'task-alpha-0' ORDER BY global_step").fetchall(),
                    [(0,), (1,), (2,)],
                )

    def test_posture_before_uses_previous_global_step_for_same_actor_and_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            records = [
                ("first", "root", 3, 0, "verified"),
                ("second", "root", 4, 0, "clean"),
                ("first", "worker", 2, 1, "clean"),
                ("first", "root", 0, 0, "dirty_unverified"),
            ]
            stream = Path(tmp) / "turns_stream.jsonl"
            stream.write_text(
                "".join(
                    json.dumps(dict(episode_id=episode, actor_id=actor, global_step=step,
                                    turn_id=turn, posture_after=posture)) + "\n"
                    for episode, actor, step, turn, posture in records
                ),
                encoding="utf-8",
            )
            with duckdb.connect(":memory:") as con:
                trace_queries.mount_trace_views(con, jsonl_path=stream)
                rows = con.execute(
                    """
                    SELECT episode_id, actor_id, global_step, posture_before, posture_after
                    FROM turns_v ORDER BY episode_id, global_step
                    """
                ).fetchall()
                self.assertEqual(rows, [
                    ("first", "root", 0, None, "dirty_unverified"),
                    ("first", "worker", 2, None, "clean"),
                    ("first", "root", 3, "dirty_unverified", "verified"),
                    ("second", "root", 4, None, "clean"),
                ])

    def test_jsonl_only_bundle_modes_and_cli_entrypoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jl_path = _write_jsonl_fixture(Path(tmp) / "turns_stream.jsonl")
            con = duckdb.connect(":memory:")
            try:
                flags = trace_queries.mount_trace_views(con, jsonl_path=jl_path)
                self._assert_turns_v_schema(con)

                status = trace_queries.execute_trace_query(con, flags, "status")
                self.assertEqual(status["rows"][0][:2], ["jsonl", "1"])

                tree = trace_queries.execute_trace_query(con, flags, "tree", arg1="ep-jl-1")
                actors = [r[0] for r in tree["rows"]]
                self.assertEqual(actors, ["root", "+- worker-a"])

                flares = trace_queries.execute_trace_query(con, flags, "flares", arg1="0.98", arg2="0.05")
                self.assertEqual(
                    flares["banner"],
                    "[flares: v41_rut=1 l23_drop=1 unverified_merge=1]",
                )
            finally:
                con.close()

            # Verify standalone CLI invocation matches `trace_cli.rs` wire contract:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "inkling_lab" / "trace_queries.py"),
                    "sql",
                    "",
                    "",
                    "",
                    "",
                    str(jl_path),
                    "SELECT COUNT(*) AS n FROM turns_jsonl",
                    "5",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            out = json.loads(proc.stdout.strip())
            self.assertEqual(out["rows"], [["3"]])

    def test_combined_parquet_and_sqlite_coalesces_turns_without_double_counting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "combined"
            anchors_pq, expert_pq, attn_pq = _write_parquet_fixture(bdir)
            db_path = _write_sqlite_fixture(
                bdir / "trace.sqlite", omit_telemetry_for_enrichment=True
            )

            con = duckdb.connect(":memory:")
            try:
                flags = trace_queries.mount_trace_views(
                    con,
                    anchors_pq=anchors_pq,
                    expert_pq=expert_pq,
                    attn_pq=attn_pq,
                    sqlite_path=db_path,
                )
                self._assert_turns_v_schema(con)

                # `ep-1` ("task-alpha") has 3 turns in both SQLite and Parquet -> coalesced to 3 rows,
                # plus 1 turn from SQLite-only `ep-2` ("task-gamma") and 1 turn from Parquet-only `task-beta` = 5 total!
                total_turns = con.execute("SELECT COUNT(*) FROM turns_v").fetchone()[0]
                self.assertEqual(total_turns, 5)

                # The actor's local turn 0 is global step 1. Check its enrichment with Parquet `v41_whitened_max_lag4_cos` (0.991)
                # and `attn_spans` `min_clause_mass` (0.015) without duplicating the turn!
                enriched = con.execute(
                    """
                    SELECT v41_whitened_max_lag4_cos, min_clause_mass
                    FROM turns_v
                    WHERE episode_id = 'ep-1' AND actor_id = 'impl/core' AND turn_id = 0
                    """
                ).fetchall()
                self.assertEqual(len(enriched), 1)
                self.assertAlmostEqual(float(enriched[0][0]), 0.991, places=3)
                self.assertAlmostEqual(float(enriched[0][1]), 0.015, places=3)

                flares = trace_queries.execute_trace_query(con, flags, "flares", arg1="0.98", arg2="0.05")
                self.assertEqual(
                    flares["banner"],
                    "[flares: v41_rut=1 l23_drop=1 unverified_merge=1]",
                )
            finally:
                con.close()

    def test_colon_containing_jsonl_paths_json_array_never_splits_on_colons(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dir_a = Path(tmp) / "2026-11-24T19:00:00Z_ExoPayload:edit"
            dir_b = Path(tmp) / "2026-11-24T20:15:30Z_ExoPlan:bash"
            dir_a.mkdir(parents=True, exist_ok=True)
            dir_b.mkdir(parents=True, exist_ok=True)
            jl_a = _write_jsonl_fixture(dir_a / "turns_stream.jsonl")
            jl_b = dir_b / "extra.episodes.jsonl"
            jl_b.write_text(
                json.dumps(
                    {
                        "episode_id": "ep-colon-2",
                        "task_id": "task:colon:2",
                        "passed": True,
                        "turns_executed": 1,
                        "final_posture": "verified",
                        "actor_turn_records": [
                            {
                                "global_step": 0,
                                "actor_id": "root",
                                "turn_id": 0,
                                "role_stance": "implementer",
                                "channel": "respond",
                                "posture_after": "verified",
                                "outcome_ok": True,
                            }
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            spec_json = json.dumps([str(jl_a), str(jl_b)])
            out = trace_queries.run_trace_cli_bridge(
                mode="sql",
                jsonl_path=spec_json,
                arg1="SELECT COUNT(*) AS n FROM turns_v",
                arg2="5",
            )
            self.assertEqual(out["rows"], [["4"]])

    def test_generational_bundle_pins_single_gen_uuid_across_all_duckdb_views(self) -> None:
        import torch
        from inkling_lab.bundle_io import (
            AnchorRecord,
            AttnSpanRecord,
            ExpertFireRecord,
            write_unified_bundle,
        )

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "gen_trace_bundle"
            write_unified_bundle(
                bdir,
                anchors=[
                    AnchorRecord(
                        anchor_id=0,
                        parent_anchor_id=None,
                        run_id="r_gen1",
                        task_id="task_gen1",
                        arm="stock",
                        habitat="swe",
                        actor_id="root",
                        role_stance="coordinator",
                        turn_seq=0,
                        anchor_kind="cot_end_handoff",
                        channel="rg",
                        h0_pass=False,
                    )
                ],
                mlp_in=torch.ones((1, 1, 8), dtype=torch.float32),
                resid_post=torch.ones((1, 1, 8), dtype=torch.float32),
                site_visits=[47],
                expert_fires=[ExpertFireRecord(0, 47, 23, [7], [1.5])],
                attn_spans=[AttnSpanRecord(0, 47, 0, "goal_clause_0", 0.25)],
            )

            con = duckdb.connect(":memory:")
            try:
                # Mount via top-level `<bdir>/*.parquet` (matching `trace_cli.rs`) BEFORE rotating `current`:
                flags = trace_queries.mount_trace_views(
                    con,
                    anchors_pq=bdir / "anchors.parquet",
                    expert_pq=bdir / "expert_fires.parquet",
                    attn_pq=bdir / "attn_spans.parquet",
                )

                # Now rotate `bdir` to Generation 2 (`task_gen2`, `h0_pass=True`, `expert=42`, `attn_mass=0.90`):
                write_unified_bundle(
                    bdir,
                    anchors=[
                        AnchorRecord(
                            anchor_id=0,
                            parent_anchor_id=None,
                            run_id="r_gen2",
                            task_id="task_gen2",
                            arm="patch",
                            habitat="swe",
                            actor_id="root",
                            role_stance="coordinator",
                            turn_seq=0,
                            anchor_kind="cot_end_handoff",
                            channel="respond",
                            h0_pass=True,
                        )
                    ],
                    mlp_in=torch.full((1, 1, 8), 9.0, dtype=torch.float32),
                    resid_post=torch.full((1, 1, 8), 9.0, dtype=torch.float32),
                    site_visits=[47],
                    expert_fires=[ExpertFireRecord(0, 47, 23, [42], [9.5])],
                    attn_spans=[AttnSpanRecord(0, 47, 0, "goal_clause_0", 0.90)],
                )

                # Mounted DuckDB views MUST remain pinned to Generation 1 without straddling Generation 2:
                joined = trace_queries.execute_trace_query(
                    con,
                    flags,
                    "sql",
                    arg1=(
                        "SELECT a.task_id, e.top8_ids[1], ROUND(s.attn_mass, 2) "
                        "FROM anchors_v a "
                        "JOIN expert_fires_v e USING (anchor_id) "
                        "JOIN attn_spans_v s USING (anchor_id)"
                    ),
                    arg2="4",
                )
                self.assertEqual(joined["rows"], [["task_gen1", "7", "0.250"]])
            finally:
                con.close()

    def test_astra_b11_manifest_tamper_rejection_clause_labels_and_b12_d1_arm_precedence(self) -> None:
        import torch
        from inkling_lab.bundle_io import (
            AnchorRecord,
            AttnSpanRecord,
            ExpertFireRecord,
            resolve_bundle_read_paths,
            write_unified_bundle,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bdir = root / "d1_arm_bundle"
            write_unified_bundle(
                bdir,
                anchors=[
                    AnchorRecord(
                        anchor_id=0,
                        parent_anchor_id=None,
                        run_id="ep-1",
                        task_id="task-alpha",
                        arm="patch",
                        habitat="swe",
                        actor_id="impl/core",
                        role_stance="implementer",
                        turn_seq=1,
                        anchor_kind="cot_end_handoff",
                        channel="bash",
                        h0_pass=False,
                    )
                ],
                mlp_in=torch.ones((1, 1, 8), dtype=torch.float32),
                resid_post=torch.ones((1, 1, 8), dtype=torch.float32),
                site_visits=[47],
                expert_fires=[ExpertFireRecord(0, 47, 23, [4], [0.85])],
                # B4: Worker emits `clause_0` as well as `goal_clause_0`:
                attn_spans=[AttnSpanRecord(0, 47, 0, "clause_0", 0.37)],
            )
            db_path = _write_sqlite_fixture(root / "trace.sqlite", omit_telemetry_for_enrichment=True)

            # 1. Mixed SQLite (`suite='canary5'`) + D1 (`arm='patch'`): observed D1 `arm` MUST take
            #    precedence for `ep-1` while SQLite-only `ep-2` retains `'canary5'` (`B12:89`):
            with duckdb.connect(":memory:") as con:
                trace_queries.mount_trace_views(
                    con, bundle_dir=bdir, sqlite_path=db_path
                )
                ep_groups = dict(
                    con.execute("SELECT episode_id, group_key FROM episodes_v ORDER BY episode_id").fetchall()
                )
                self.assertEqual(ep_groups["ep-1"], "patch")
                self.assertEqual(ep_groups["ep-2"], "canary5")
                clause_m = con.execute(
                    "SELECT min_clause_mass FROM turns_v WHERE episode_id = 'ep-1' AND global_step = 1"
                ).fetchone()[0]
                self.assertAlmostEqual(float(clause_m), 0.37, places=3)

            # 2. B11: Tampering 1 byte in `expert_fires.parquet` inside the active generation MUST fail closed
            #    before DuckDB mounts views:
            pinned = resolve_bundle_read_paths(bdir)
            ef_bytes = bytearray(pinned.expert_fires_parquet.read_bytes())
            ef_bytes[-1] ^= 0x01
            pinned.expert_fires_parquet.write_bytes(bytes(ef_bytes))
            with duckdb.connect(":memory:") as con:
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    trace_queries.mount_trace_views(
                        con, anchors_pq=bdir / "anchors.parquet"
                    )

            # 3. B11: Missing required member (`states.safetensors`) in a generational bundle MUST fail closed:
            bdir_missing = root / "d1_missing_member"
            write_unified_bundle(
                bdir_missing,
                anchors=[
                    AnchorRecord(
                        anchor_id=0,
                        parent_anchor_id=None,
                        run_id="ep-m",
                        task_id="task-m",
                        arm="stock",
                        habitat="swe",
                    )
                ],
                mlp_in=torch.ones((1, 1, 8), dtype=torch.float32),
                resid_post=torch.ones((1, 1, 8), dtype=torch.float32),
                site_visits=[47],
            )
            pinned_m = resolve_bundle_read_paths(bdir_missing)
            pinned_m.states_safetensors.unlink()
            with duckdb.connect(":memory:") as con:
                with self.assertRaises(FileNotFoundError):
                    trace_queries.mount_trace_views(
                        con, anchors_pq=bdir_missing / "anchors.parquet"
                    )


if __name__ == "__main__":
    unittest.main()
