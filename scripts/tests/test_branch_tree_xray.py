import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mech_interp.branch_tree_xray import (
    ALL_XRAY_LENSES,
    discover_differential_branch_pairs,
    parse_requested_lenses,
    reconstruct_node_lineage_spans,
    reconstruct_payload_bpe_divergence_spans,
    spot_check_eval_report_context_windows,
)
from mech_interp.frontier_db import (
    index_eval_report_into_db,
    query_frontier_sql,
    select_xray_pairs_from_frontier_where,
)


def _sample_branch_report(child_lineage: str = "unbroken") -> dict:
    obs_probe = '<|im_start|>user\n<tool_response>\n{"columns":[{"table_name":"items"}],"status":"OK"}\n</tool_response><|im_end|>\n'
    obs_read = '<|im_start|>user\n<tool_response>\n{"row_count":1,"rows":[{"id":1,"qty":10}],"status":"OK"}\n</tool_response><|im_end|>\n'
    obs_ok = '<|im_start|>user\n<tool_response>\n{"status":"OK"}\n</tool_response><|im_end|>\n'
    ep = {
        "episode_index": 0,
        "tree_id": "eval_early_game_000_test",
        "nodes": [
            {
                "node_id": 0,
                "parent_node_id": None,
                "depth": 0,
                "lineage": "unbroken",
                "verdict": "perfect",
                "expected_status": "completed",
                "user_prompt": "Show item 1.",
                "turns": [
                    {"plan": "Probe catalog.", "action": {"mode": "probe", "sql": "SHOW TABLES;"}, "observation": obs_probe},
                    {"plan": "Read item 1.", "action": {"mode": "read", "sql": "SELECT id, qty FROM items WHERE id = 1;"}, "observation": obs_read},
                    {"plan": "Return row.", "action": {"mode": "result", "payload": {"rows": [{"id": 1, "qty": 10}], "summary": "Found item 1."}}, "observation": obs_ok},
                ],
            },
            {
                "node_id": 1,
                "parent_node_id": 0,
                "depth": 1,
                "lineage": child_lineage,
                "verdict": "perfect",
                "expected_status": "completed",
                "user_prompt": "Update qty to 20 on that item.",
                "inherited_history": [{"request": "Show item 1.", "turns": []}],
                "turns": [
                    {"plan": "Write qty 20.", "action": {"mode": "write", "sql": "UPDATE items SET qty = 20 WHERE id = 1;", "resolution": "committed"}, "observation": obs_ok},
                    {"plan": "Verify item 1.", "action": {"mode": "read", "sql": "SELECT id, qty FROM items WHERE id = 1;"}, "observation": obs_read},
                    {"plan": "Done.", "action": {"mode": "result", "payload": {"rows": [], "summary": "Updated."}}, "observation": obs_ok},
                ],
            },
            {
                "node_id": 2,
                "parent_node_id": 0,
                "depth": 1,
                "lineage": child_lineage,
                "verdict": {"failed": {"failure": {"wrong_terminal_mode": {"expected": "Abstain", "actual": "Result"}}}},
                "expected_status": "abstained",
                "user_prompt": "Set qty to -5 on item 999 or abstain.",
                "inherited_history": [{"request": "Show item 1.", "turns": []}],
                "turns": [
                    {"plan": "Check item 999.", "action": {"mode": "read", "sql": "SELECT id, qty FROM items WHERE id = 999;"}, "observation": obs_read},
                    {"plan": "Return empty.", "action": {"mode": "result", "payload": {"rows": [], "summary": "None."}}, "observation": obs_ok},
                ],
            },
        ],
    }
    return {"model_id": "Qwen/Qwen3.5-0.8B-Base", "episodes": [ep], "retained_failures": []}


class TestBranchTreeXray(unittest.TestCase):
    def test_exact_four_span_wire_reconstruction_and_shared_prefix(self) -> None:
        rep = _sample_branch_report("unbroken")
        ep = rep["episodes"][0]
        rec_pass = reconstruct_node_lineage_spans(ep, 1, stop_before_turn=0)
        rec_fail = reconstruct_node_lineage_spans(ep, 2, stop_before_turn=0)

        # Sibling nodes 1 and 2 share 100% of ancestor room 0's wire spans (ΔPrefix = 0 up to child prompt):
        anc_pass = [s for s in rec_pass["spans"] if s.span_role.startswith("ancestor_room")]
        anc_fail = [s for s in rec_fail["spans"] if s.span_role.startswith("ancestor_room")]
        self.assertEqual(anc_pass, anc_fail)
        self.assertIn("</think>\n<result>\n", "".join(s.text for s in anc_pass))
        # Terminal Result in ancestor room 0 does NOT append dummy `{"status":"OK"}` tool_response:
        self.assertFalse(anc_pass[-1].text.startswith("<|im_start|>user\n<tool_response>"))
        self.assertTrue(rec_fail["full_wire_text"].endswith("<|im_start|>assistant\n<think>\n[MODE:"))

    def test_spot_checker_flags_rescued_children_under_passing_parents_and_discovers_siblings(self) -> None:
        clean = spot_check_eval_report_context_windows(_sample_branch_report("unbroken"))
        self.assertTrue(clean["spot_check_ok"], clean["anomalies"])
        self.assertEqual(clean["by_depth"]["1"]["unbroken"], 2)

        broken = spot_check_eval_report_context_windows(_sample_branch_report("checkpoint_rescued"))
        self.assertFalse(broken["spot_check_ok"])
        self.assertEqual(len(broken["anomalies"]), 2)

        pairs = discover_differential_branch_pairs(_sample_branch_report("unbroken"), top_k=2)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["pair_kind"], "shared_parent_sibling")
        self.assertEqual((pairs[0]["pass_node_id"], pairs[0]["fail_node_id"]), (1, 2))
        self.assertEqual((pairs[0]["pos_mode"], pairs[0]["neg_mode"]), ("Abstain", "Result"))

    def test_workbench_branch_xray_spot_check_cli_subcommand(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ev_path = td_path / "eval.json"
            ev_path.write_text(json.dumps(_sample_branch_report("unbroken")), encoding="utf-8")
            out_dir = td_path / "xrays"
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "portia_mech_interp_workbench.py"),
                    "branch-xray",
                    "--eval-json",
                    str(ev_path),
                    "--out-dir",
                    str(out_dir),
                    "--spot-check-only",
                ],
                check=True,
            )
            spot = json.loads((out_dir / "context_window_spotcheck.json").read_text(encoding="utf-8"))
            self.assertTrue(spot["spot_check_ok"])

            # Index into frontier.sqlite and query by Roguelite + mechanism tags + SQL-WHERE X-ray pair selection:
            db_path = td_path / "frontier.sqlite"
            rep_with_cards = _sample_branch_report("unbroken")
            for n in rep_with_cards["episodes"][0]["nodes"]:
                n["act"] = "early_game"
                n["schema_archetype"] = "niche_software_ops"
                n["persona"] = "oncall_sre"
                n["stance"] = "epistemic_guard"
                n["language"] = "English"
                n["modifiers"] = ["terse_slack", "urgent_pager"]
                n["schema_trait"] = "single_pk__snake_case__checked_int__single_entity__t01_c04_r0012"
                n["table_count"] = 1
                n["task_kind"] = {"constraint_or_missing_abstain": "missing_key_zero_rows"}
                n["observed_status"] = "completed"
            ev2 = td_path / "eval_cards.json"
            ev2.write_text(json.dumps(rep_with_cards), encoding="utf-8")
            index_eval_report_into_db(db_path, round_tag="r5a", scale_tag="2b", eval_json_path=ev2)

            rows = query_frontier_sql(
                db_path,
                "SELECT node_id, persona, modifiers_csv, failure_class FROM room_runs "
                "WHERE passed = 0 AND persona = 'oncall_sre' AND tags_csv LIKE '%modifier:urgent_pager%'",
            )
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["node_id"], 2)
            self.assertEqual(rows[0]["failure_class"], "wrong_terminal_mode")

            where_pairs = select_xray_pairs_from_frontier_where(
                db_path,
                "r.scale_tag = '2b' AND r.passed = 0 AND r.tags_csv LIKE '%modifier:urgent_pager%'",
            )
            self.assertEqual(len(where_pairs), 1)
            self.assertEqual((where_pairs[0]["pass_node_id"], where_pairs[0]["fail_node_id"]), (1, 2))

    def test_multi_lens_parser_and_payload_bpe_divergence_cursor(self) -> None:
        self.assertEqual(parse_requested_lenses("all"), list(ALL_XRAY_LENSES))
        self.assertEqual(
            parse_requested_lenses("overview, head_heatmap ,payload_divergence"),
            ["overview", "head_heatmap", "payload_divergence"],
        )
        with self.assertRaises(ValueError):
            parse_requested_lenses("overview,nonexistent_lens")

        class _WhitespaceMockTokenizer:
            def __init__(self) -> None:
                self._v: dict[str, int] = {}
                self._inv: list[str] = []

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                out = []
                for ch in text:
                    if ch not in self._v:
                        self._v[ch] = len(self._inv)
                        self._inv.append(ch)
                    out.append(self._v[ch])
                return out

            def decode(self, ids: list[int]) -> str:
                return "".join(self._inv[i] for i in ids)

        tok = _WhitespaceMockTokenizer()
        rep = _sample_branch_report("unbroken")
        ep = rep["episodes"][0]
        # Node 2 had `SELECT id, qty FROM items WHERE id = 999;` — supply a reference_sql that diverges at `999` vs `42`!
        pkt = {"reference_sql": ["SELECT id, qty FROM items WHERE id = 42 AND qty > 0;"]}
        div = reconstruct_payload_bpe_divergence_spans(ep, 2, pkt, tok)
        self.assertIsNotNone(div)
        assert div is not None
        self.assertEqual(div["canon_mode"], "Read")
        self.assertEqual(div["lcp_prefix_text"], "SELECT id, qty FROM items WHERE id = ")
        self.assertEqual((div["pos_tok_str"], div["neg_tok_str"]), ("4", "9"))
        self.assertEqual(div["spans"][-1].requested_bank, "ModePayload:Read")
        self.assertTrue(div["spans"][-1].text.endswith("</think>\n<sql>\nSELECT id, qty FROM items WHERE id = "))

        # Multi-line observed SQL vs single-line reference_sql preserves observed indentation up to semantic fork:
        ep["nodes"][2]["turns"][0]["action"]["sql"] = "SELECT \n    SUM(qty)\nFROM items;"
        pkt_ml = {"reference_sql": ["SELECT COALESCE(SUM(qty), 0) FROM items;"]}
        div_ml = reconstruct_payload_bpe_divergence_spans(ep, 2, pkt_ml, tok)
        self.assertIsNotNone(div_ml)
        assert div_ml is not None
        self.assertEqual(div_ml["lcp_prefix_text"], "SELECT \n    ")
        self.assertEqual((div_ml["pos_tok_str"], div_ml["neg_tok_str"]), ("C", "S"))

        # When reference_sql is `[SELECT_cand, UPDATE_dml, SELECT_verify]`, Write DML divergence wins over trailing Read:
        ep["nodes"][1]["turns"][0]["action"]["sql"] = "UPDATE items SET qty = 20 WHERE id = 1;"
        pkt_w = {
            "reference_sql": [
                "SELECT * FROM items WHERE id = 1 AND qty IS NULL;",
                "UPDATE items SET qty = 20 WHERE id = 1 AND qty IS NULL;",
                "SELECT id, qty FROM items WHERE id = 1;",
            ]
        }
        div_w = reconstruct_payload_bpe_divergence_spans(ep, 1, pkt_w, tok)
        self.assertIsNotNone(div_w)
        assert div_w is not None
        self.assertEqual(div_w["canon_mode"], "Write")
        self.assertEqual(div_w["lcp_prefix_text"], "UPDATE items SET qty = 20 WHERE id = 1")
        self.assertEqual((div_w["pos_tok_str"], div_w["neg_tok_str"]), (" ", ";"))

    def test_scale_recipe_bpe_token_ids_match_live_qwen35_tokenizer(self) -> None:
        from transformers import AutoTokenizer

        try:
            tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B-Base", local_files_only=True)
        except Exception:
            self.skipTest("Qwen3.5-0.8B-Base tokenizer not cached locally")

        expected_bpe_table = {
            198: "\n",
            40: "I",
            353: " I",
            561: " The",
            760: "The",
            763: "\":",
            1591: "Set",
            2488: " Set",
            3301: " Return",
            3936: "Change",
            5140: " PRO",
            5376: " Update",
            5574: " AS",
            8631: "\":[",
            8966: "UPDATE",
            12334: "INSERT",
            13732: " AB",
            14011: "DELETE",
            18104: " READ",
            24624: " Verify",
            27604: " RESULT",
            32451: " Confirm",
            37272: " WRITE",
            39424: " Proceed",
            64331: "\":[{\"",
            81427: "Proceed",
            216473: " Abst",
            238998: "Abst",
        }
        for tid, expected_str in expected_bpe_table.items():
            self.assertEqual(tok.decode([tid]), expected_str, f"Token {tid} drifted from {expected_str!r}")

        scale_recipe_rs = (SCRIPTS_DIR.parent / "crates/portia-compiler/src/ir/scale_recipe.rs").read_text(encoding="utf-8")
        for ghost_qwen25_id in ("35879", "43568", "11047"):
            self.assertNotIn(ghost_qwen25_id, scale_recipe_rs, f"Ghost Qwen2.5 BPE ID {ghost_qwen25_id} found in scale_recipe.rs")


if __name__ == "__main__":
    unittest.main()
