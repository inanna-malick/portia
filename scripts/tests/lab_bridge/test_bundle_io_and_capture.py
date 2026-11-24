"""Tests for `D1` `bundle_io` (`DuckDB (Parquet) ⋈ Mmap .safetensors`) and `D2` Ticket-1 `CaptureSpec`."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from inkling_lab import (
    ANCHORS_ARROW_SCHEMA,
    ATTN_SPANS_ARROW_SCHEMA,
    EXPERT_FIRES_ARROW_SCHEMA,
    VALID_ANCHOR_KINDS,
    AnchorRecord,
    AttnSpanRecord,
    ExpertFireRecord,
    count_registered_hooks,
    open_bundle_duckdb,
    parse_tml_effort,
    query_anchor_tensors,
    run_capture_spec,
    validate_unified_bundle,
    write_unified_bundle,
)
from inkling_lab.__main__ import main as inkling_lab_main
from inkling_worker.self_test import (
     build_miniature_inkling_components,
    save_miniature_inkling_checkpoint,
)


class BundleIoAndCaptureSuite(unittest.TestCase):
    def test_effort_milli_scalar_and_preset_parsing(self) -> None:
        self.assertAlmostEqual(parse_tml_effort(990), 0.99)
        self.assertAlmostEqual(parse_tml_effort(900), 0.90)
        self.assertAlmostEqual(parse_tml_effort(0), 0.0)
        self.assertAlmostEqual(parse_tml_effort("high"), 0.90)
        self.assertAlmostEqual(parse_tml_effort("xhigh"), 0.99)
        self.assertAlmostEqual(parse_tml_effort(0.7), 0.70)
        with self.assertRaises(ValueError):
            parse_tml_effort(1000)

    def test_parquet_float_vector_column_rejected_and_mmap_query_under_20ms(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bundle"
            anchors = [
                AnchorRecord(
                    anchor_id=0,
                    parent_anchor_id=None,
                    run_id="r1",
                    task_id="t1",
                    arm="stock",
                    habitat="Python",
                    anchor_kind="turn_open_think",
                    tok_idx=4,
                    h0_pass=True,
                ),
                AnchorRecord(
                    anchor_id=1,
                    parent_anchor_id=0,
                    run_id="r1",
                    task_id="t1_pass",
                    arm="patch",
                    habitat="Python",
                    anchor_kind="cot_end_handoff",
                    tok_idx=9,
                    h0_pass=True,
                ),
                AnchorRecord(
                    anchor_id=2,
                    parent_anchor_id=0,
                    run_id="r1",
                    task_id="t1_fail",
                    arm="sham",
                    habitat="Python",
                    anchor_kind="cot_end_handoff",
                    tok_idx=9,
                    h0_pass=False,
                ),
            ]
            mlp_in = torch.randn(3, 4, 64, dtype=torch.float32)
            resid_post = torch.randn(3, 4, 64, dtype=torch.float32)
            paths = write_unified_bundle(
                bdir,
                anchors=anchors,
                mlp_in=mlp_in,
                resid_post=resid_post,
                site_visits=[5, 17, 41, 47],
                expert_fires=[
                    ExpertFireRecord(
                        anchor_id=1,
                        visit_idx=47,
                        layer=23,
                        top8_ids=[4, 39],
                        top8_weights=[5.0, 3.0],
                    )
                ],
                attn_spans=[
                    AttnSpanRecord(
                        anchor_id=1,
                        visit_idx=47,
                        head_id=0,
                        span_kind="goal_clause_0",
                        attn_mass=0.625,
                    )
                ],
            )

            self.assertEqual(pq.read_schema(paths.anchors_parquet), ANCHORS_ARROW_SCHEMA)
            self.assertEqual(pq.read_schema(paths.expert_fires_parquet), EXPERT_FIRES_ARROW_SCHEMA)
            self.assertEqual(pq.read_schema(paths.attn_spans_parquet), ATTN_SPANS_ARROW_SCHEMA)

            res = query_anchor_tensors(
                bdir,
                sql_where="parent_anchor_id = 0",
                einops_pattern="n s d -> n s d",
            )
            self.assertLess(res.elapsed_ms, 20.0)
            self.assertEqual(res.anchor_ids.tolist(), [1, 2])
            self.assertEqual(res.mlp_in.dtype, torch.bfloat16)
            self.assertEqual(tuple(res.mlp_in.shape), (2, 4, 64))
            self.assertTrue(
                torch.allclose(res.mlp_in[0], mlp_in[1].to(torch.bfloat16), atol=0.0, rtol=0.0)
            )

            flat_res = query_anchor_tensors(
                bdir,
                sql_where="anchor_id = 1",
                einops_pattern="n s d -> (n s) d",
            )
            self.assertEqual(tuple(flat_res["resid_post"].shape), (4, 64))

            # Injecting a forbidden float-vector column into `anchors.parquet` must fail validation:
            bad_tbl = pq.read_table(paths.anchors_parquet).append_column(
                pa.field("hidden_vec", pa.list_(pa.float32())),
                pa.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], type=pa.list_(pa.float32())),
            )
            pq.write_table(bad_tbl, paths.anchors_parquet)
            with self.assertRaisesRegex(ValueError, "Forbidden float-vector column"):
                validate_unified_bundle(bdir)

    def test_capture_spec_five_hinge_harvest_duckdb_parent_join_and_cli_entry(self) -> None:
        model, tokenizer, _ = build_miniature_inkling_components()
        self.assertEqual(count_registered_hooks(model), 0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bundle_dir = tmp_path / "cap_bundle"
            spec = {
                "items": [
                    {
                        "item_id": "probe_root",
                        "habitat": "Rust",
                        "prompt_wire": "Write a ring buffer ```rust\npub struct Ring;",
                        "named_token_spans": [
                            {"span_kind": "goal_clause_0", "start_token": 0, "end_token": 10},
                            {"span_kind": "self_prev_edits", "start_token": 10, "end_token": 16},
                        ],
                        "anchor_kinds": list(VALID_ANCHOR_KINDS),
                        "rollout_max_tokens": 8,
                        "effort": 990,
                        "h0_pass": True,
                    },
                    {
                        "item_id": "probe_sibling_pass",
                        "parent_item_id": "probe_root",
                        "habitat": "Rust",
                        "prompt_wire": "Write a ring buffer ```rust\npub struct Ring;",
                        "anchor_kinds": ["turn_open_think", "cot_end_handoff"],
                        "rollout_max_tokens": 6,
                        "effort": 900,
                        "h0_pass": True,
                    },
                    {
                        "item_id": "probe_sibling_fail",
                        "parent_item_id": "probe_root",
                        "habitat": "Rust",
                        "prompt_wire": "Write a ring buffer ```rust\npub struct Ring;",
                        "anchor_kinds": ["turn_open_think", "cot_end_handoff"],
                        "rollout_max_tokens": 6,
                        "effort": 900,
                        "h0_pass": False,
                    },
                ],
                "out_dir": str(bundle_dir),
                "seed": 17,
            }

            paths = run_capture_spec(spec, model=model, tokenizer=tokenizer)
            self.assertEqual(count_registered_hooks(model), 0)
            stats = validate_unified_bundle(paths.bundle_dir)
            self.assertEqual(stats["n_sites"], 48)
            self.assertEqual(stats["hidden_size"], 64)
            self.assertGreaterEqual(stats["n_anchors"], 9)
            self.assertGreater(stats["n_expert_fires"], 0)
            self.assertGreater(stats["n_attn_spans"], 0)

            con = open_bundle_duckdb(paths.bundle_dir)
            try:
                # 1. Verify all 5 biological hinges harvested on `probe_root`:
                harvested_kinds = {
                    r[0]
                    for r in con.execute(
                        "SELECT DISTINCT anchor_kind FROM anchors WHERE task_id = 'probe_root'"
                    ).fetchall()
                }
                self.assertEqual(harvested_kinds, set(VALID_ANCHOR_KINDS))

                # 2. Verify 1-line DuckDB sibling Pass-vs-Fail `parent_anchor_id` self-join:
                sib_pairs = con.execute(
                    """
                    SELECT p.anchor_id, f.anchor_id, p.parent_anchor_id
                    FROM anchors p
                    JOIN anchors f
                      ON p.parent_anchor_id = f.parent_anchor_id
                     AND p.anchor_kind = f.anchor_kind
                     AND p.anchor_id != f.anchor_id
                    WHERE p.h0_pass = TRUE AND f.h0_pass = FALSE
                    """
                ).fetchall()
                self.assertEqual(len(sib_pairs), 1)

                # 3. Verify `WITH RECURSIVE` causal chain over `probe_root`'s 5 hinges:
                max_depth = con.execute(
                    """
                    WITH RECURSIVE tree AS (
                        SELECT anchor_id, parent_anchor_id, 1 AS depth
                        FROM anchors
                        WHERE task_id = 'probe_root' AND parent_anchor_id IS NULL
                        UNION ALL
                        SELECT c.anchor_id, c.parent_anchor_id, t.depth + 1
                        FROM anchors c
                        JOIN tree t ON c.parent_anchor_id = t.anchor_id
                        WHERE c.task_id = 'probe_root'
                    )
                    SELECT MAX(depth) FROM tree
                    """
                ).fetchone()[0]
                self.assertGreaterEqual(int(max_depth), 4)

                # 4. Verify Global-hub span attention (`L5=5, L11={11,23,35}, L17={17,29,41}, L23=47`):
                hub_visits = {
                    int(r[0])
                    for r in con.execute("SELECT DISTINCT visit_idx FROM attn_spans").fetchall()
                }
                self.assertEqual(hub_visits, {5, 11, 17, 23, 29, 35, 41, 47})
            finally:
                con.close()

            # 5. Slice `mlp_in` (`z`) for the Pass-vs-Fail sibling pair via `query_anchor_tensors`:
            pass_id, fail_id, _ = sib_pairs[0]
            sliced = query_anchor_tensors(
                paths.bundle_dir,
                sql_where=f"anchor_id IN ({int(pass_id)}, {int(fail_id)})",
            )
            self.assertEqual(tuple(sliced["mlp_in"].shape), (2, 48, 64))
            self.assertEqual(sliced["mlp_in"].dtype, torch.bfloat16)

            # 6. Also exercise `python -m inkling_lab capture --spec <json>` CLI entrypoint:
            ckpt_dir = save_miniature_inkling_checkpoint(tmp_path / "mini_ckpt")
            cli_out_dir = tmp_path / "cli_cap_bundle"
            spec_file = tmp_path / "capture_spec.json"
            cli_spec = {
                "items": [
                    {
                        "item_id": "cli_item",
                        "habitat": "SQL",
                        "prompt_wire": "SELECT 1;",
                        "anchor_kinds": ["turn_open_think", "cot_end_handoff"],
                        "rollout_max_tokens": 4,
                        "effort": 900,
                    }
                ],
                "out_dir": str(cli_out_dir),
                "site_steps": [5, 41, 47],
                "seed": 7,
            }
            spec_file.write_text(json.dumps(cli_spec), encoding="utf-8")
            rc = inkling_lab_main(
                [
                    "capture",
                    "--checkpoint-dir",
                    str(ckpt_dir),
                    "--spec",
                    str(spec_file),
                ]
            )
            self.assertEqual(rc, 0)
            cli_stats = validate_unified_bundle(cli_out_dir)
            self.assertEqual(cli_stats["n_sites"], 3)


if __name__ == "__main__":
    unittest.main()
