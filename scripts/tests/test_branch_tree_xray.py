from contextlib import closing
import hashlib
import json
import sqlite3
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from portia_schemas.sql_modes import mode_token_piece
from portia_schemas.nursery_report import sql_socket_envelope

from mech_interp.branch_tree_xray import (
    ALL_XRAY_LENSES,
    load_xray_eval_source,
    _compute_branch_forward_and_span_atp,
    resolve_replay_cartridge,
    discover_differential_branch_pairs,
    parse_requested_lenses,
    reconstruct_node_lineage_spans,
    reconstruct_payload_bpe_divergence_spans,
    render_head_and_receptor_microscope_card,
    render_neuron_atp_and_multitoken_patchscopes_card,
    render_sibling_branch_xray_card,
    render_sibling_deltanet_erasure_card,
    run_branch_xray_cli,
    spot_check_eval_report_context_windows,
)
from mech_interp.branch_tree_xray.harvest import comparison_labels, pair_cartridge_source
from mech_interp.frontier_db import (
    SCHEMA_SQL,
    index_eval_report_into_db,
    query_frontier_sql,
    select_xray_pairs_from_frontier_where,
)


def _sample_branch_report(child_lineage: str = "unbroken") -> dict:
    obs_probe = '<|im_start|>user\n<tool_response>\n{"columns":[{"table_name":"items"}],"status":"OK"}\n</tool_response><|im_end|>\n'
    obs_read = '<|im_start|>user\n<tool_response>\n{"row_count":1,"rows":[{"id":1,"qty":10}],"status":"OK"}\n</tool_response><|im_end|>\n'
    obs_ok = '<|im_start|>user\n<tool_response>\n{"status":"OK"}\n</tool_response><|im_end|>\n'
    ep = {
        "wire_style": "post_think_direct",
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



def _archive_frontier(db: Path, archive: Path, *, legacy_outcomes: bool) -> None:
    schema = SCHEMA_SQL.replace("    schema_archetype TEXT,", "    schema_archetype TEXT NOT NULL,")
    schema = schema.replace("c.tags_csv AS tags_4b,\n    COALESCE(a.arc_family, b.arc_family, c.arc_family) AS arc_family",
                            "c.tags_csv AS tags_4b")
    if legacy_outcomes:
        schema = schema.replace("passed INTEGER CHECK (passed IN (0, 1)),", "passed INTEGER NOT NULL,")
        schema = schema[:schema.index("    bank_content_sha256")] + schema[schema.index(");", schema.index("    bank_content_sha256")):]
        schema = schema.replace("root_to_leaf_available INTEGER,", "root_to_leaf_available INTEGER")
        schema = schema[:schema.index("    portfolio TEXT")] + schema[schema.index("    PRIMARY KEY (run_id, tree_id, node_id)"):]

    with closing(sqlite3.connect(archive)) as conn, conn:
        conn.executescript(schema)
        conn.execute("ATTACH DATABASE ? AS live", (str(db),))
        for table in ("runs", "room_runs", "room_tags"):
            columns = [c[1] for c in conn.execute(f"PRAGMA table_info({table})")]
            expr = {"schema_archetype": "coalesce(schema_archetype,'canonical_app')"}
            if legacy_outcomes:
                expr["passed"] = "coalesce(passed,0)"
            conn.execute(f"INSERT INTO {table} SELECT {','.join(expr.get(c, c) for c in columns)} FROM live.{table}")
        conn.execute("INSERT OR IGNORE INTO room_tags SELECT run_id, tree_id, node_id, 'archetype', "
                     "'archetype:' || schema_archetype FROM room_runs")
        conn.execute("UPDATE room_runs SET tags_csv=tags_csv || ',archetype:canonical_app' WHERE task_family='operational'")
        conn.execute("DELETE FROM room_tags WHERE tag_kind='family'")
        conn.execute("UPDATE room_runs SET pk_shape='dispatch_watermark' WHERE task_family='operational'")
        conn.execute("INSERT INTO room_tags SELECT run_id, tree_id, node_id, 'schema_trait', 'trait:dispatch_watermark' "
                     "FROM room_runs WHERE task_family='operational'")


class TestBranchTreeXray(unittest.TestCase):
    def test_cartridge_identity_and_explicit_substitution(self):
        with tempfile.TemporaryDirectory() as td:
            original = Path(td) / "source.json"
            moved = Path(td) / "relocated.json"
            original.write_bytes(b'{"banks":{}}\n')
            moved.write_bytes(original.read_bytes())
            digest = hashlib.sha256(original.read_bytes()).hexdigest()
            report = {"cartridge_path": str(original), "cartridge_sha256": digest}
            self.assertEqual(pair_cartridge_source(report, {}, {"cartridge_sha256": None}), report)
            with self.assertRaisesRegex(ValueError, "conflicting recorded"):
                pair_cartridge_source(report, {}, {"cartridge_sha256": "f" * 64})
            manifest, verified = resolve_replay_cartridge(str(original), digest, False, str(moved), None)
            self.assertEqual(manifest, {"banks": {}})
            self.assertEqual((verified.status, verified.analyzed_sha256), ("Verified", digest))
            original.write_bytes(b'{"banks":{}}')
            changed = hashlib.sha256(original.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "cartridge SHA-256 mismatch"):
                resolve_replay_cartridge(str(original), digest, False, None, None)
            _, alternate = resolve_replay_cartridge(str(original), digest, False, None, str(original))
            self.assertEqual((alternate.status, alternate.recorded_sha256, alternate.analyzed_sha256),
                             ("Counterfactual", digest, changed))
            self.assertIn(digest[:12], alternate.plot_header())
            self.assertIn(changed[:12], alternate.plot_header())
            _, legacy = resolve_replay_cartridge(str(original), None, False, None, None)
            self.assertEqual(legacy.status, "LegacyUnverified")
            self.assertIn("unverified", legacy.plot_header())
            with self.assertRaisesRegex(ValueError, "--counterfactual-cartridge"):
                resolve_replay_cartridge(str(original), None, False, str(moved), None)
            with self.assertRaises(FileNotFoundError):
                resolve_replay_cartridge(str(original) + ".missing", digest, False, None, None)
            _, unknown = resolve_replay_cartridge(None, None, False, None, None)
            self.assertEqual(unknown.status, "LegacyUnverified")
            self.assertIsNone(unknown.analyzed_sha256)
            for path in ("stock", "none"):
                manifest, stock = resolve_replay_cartridge(path, None, False, None, None)
                self.assertIsNone(manifest)
                self.assertEqual(stock.status, "Stock")
                with self.assertRaisesRegex(ValueError, "--counterfactual-cartridge"):
                    resolve_replay_cartridge(path, None, False, str(moved), None)

    def test_frontier_reads_historical_one_row_footers_only_with_one_visible_row(self):
        from mech_interp.sql_organs.wire_templates import OBS_CLOSE, OBS_OPEN, psql_read_count

        report = _sample_branch_report()
        node = report["episodes"][0]["nodes"][0]
        template = node["turns"][1]
        reads = []
        for footer in ("(1 rows)", "(showing 1 rows, truncated)"):
            for comment in ("", "-- "):
                for rows in ([" 2 "], [], [" 2 ", " 3 "]):
                    lines = ["v", "---", *rows, comment + footer]
                    self.assertIsNone(psql_read_count(lines))
                    reads.append(dict(template, observation=OBS_OPEN + "\n".join(lines) + OBS_CLOSE))
        node["turns"][1:2] = reads
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "eval.json"
            path.write_text(json.dumps(report))
            database = Path(temp) / "frontier.sqlite"
            index_eval_report_into_db(database, round_tag="archive", scale_tag="2b", eval_json_path=path)
            with closing(sqlite3.connect(database)) as db, db:
                self.assertEqual(db.execute("SELECT nonempty_reads FROM room_runs WHERE node_id=0").fetchone(), (4,))

    def test_01003_frontier_tags_only_a_disclosed_aggregate_warning(self):
        from mech_interp.sql_organs.wire_templates import OBS_CLOSE, OBS_OPEN, NULL_ELIMINATION_WARNING
        report = _sample_branch_report()
        nodes = report["episodes"][0]["nodes"]
        observed = nodes[0]["turns"][1]
        observed["observation"] = OBS_OPEN + "n\n---\n2\n(1 row)\n" + NULL_ELIMINATION_WARNING + OBS_CLOSE
        literal = nodes[2]["turns"][0]
        literal["observation"] = OBS_OPEN + "note\n----\n'" + NULL_ELIMINATION_WARNING + "'\n(1 row)" + OBS_CLOSE
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            path = folder / "eval.json"
            path.write_text(json.dumps(report))
            database = folder / "frontier.sqlite"
            index_eval_report_into_db(database, round_tag="a3", scale_tag="2b", eval_json_path=path)
            with closing(sqlite3.connect(database)) as db, db:
                self.assertEqual(db.execute("SELECT node_id FROM room_tags WHERE tag='sqlstate:01003'").fetchall(), [(0,)])
                self.assertEqual(db.execute("SELECT nonempty_reads FROM room_runs WHERE node_id IN (0,2) ORDER BY node_id").fetchall(), [(1,), (1,)])

    def test_compact_lineage_uses_canonical_sql_wire_without_checkpoint_heuristics(self):
        ep = _sample_branch_report()["episodes"][0]
        ep.pop("wire_style")
        ep["model_id"] = "Qwen/Qwen3.5-0.8B"
        rec = reconstruct_node_lineage_spans(ep, 0)
        self.assertEqual(rec["wire_style"], "post_think_direct")
        self.assertEqual(rec["wire_provenance"], "inferred_from_compact_turns")
        ep["nodes"][0]["wire_style"] = "not_sql"
        with self.assertRaisesRegex(ValueError, "invalid recorded SQL wire style"):
            reconstruct_node_lineage_spans(ep, 0)

    def test_recorded_rollout_forwards_original_bpes_and_candidate_banks_before_mode(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        from mech_interp import branch_tree_xray as xray
        from tests.mech_interp.test_operational_replay import ByteTokenizer

        class Tokens(ByteTokenizer):
            special = {**ByteTokenizer.special, "\n</result": 259}

            def __len__(self):
                return 260

            def encode(self, text, **kwargs):
                if text != "SELECT 2":
                    raise AssertionError(f"recorded prose was tokenized: {text!r}")
                return list(text.encode())

        tok = Tokens()
        def span(kind, fields, bank, text, ids=None, pen="HarnessPen"):
            return dict(kind={kind: fields}, requested_bank=bank, resolved_bank="Base",
                        pen=pen, text=text, token_ids=list(text.encode()) if ids is None else ids)
        def turn(index, bank, mode):
            parts = []
            def add(phase, requested, text, ids=None, pen="HarnessPen"):
                parts.append(span("AssistantRelaySpan", dict(turn_index=index, span_index=len(parts), phase=phase),
                                  requested, text, ids, pen))
            add("TurnOpenPrefill", bank, "<|im_start|>assistant\n<think>\n")
            # The first token of the squid has no display text. Keep its individual bank and BPE.
            squid = list("🦑".encode())
            add("ThinkingBody", bank, "", squid[:1], "PayloadPen")
            add("ThinkingBody", bank, "🦑</thi", squid[1:] + list(b"</thi"), "PayloadPen")
            add("ThinkingBody", bank, "nk>", pen="PayloadPen")
            add("PostThinkingPrefill", "OrientTrunk", "\n\n[MODE:")
            add("ModeLabel", "OrientTrunk", mode_token_piece(mode) + "]", pen="RouterPen")
            tag = "result" if mode == "Result" else "sql"
            add("PostModePrefill", f"ModePlan:{mode}", "\nPlan:")
            add("PlanBody", f"ModePlan:{mode}", " Use recorded evidence.\n", pen="PayloadPen")
            add("PostPlanPrefill", f"ModePayload:{mode}", f"<{tag}>\n")
            if mode == "Result":
                add("PayloadBody", "ModePayload:Result", "RETURN rows", [256, 257], "PayloadPen")
            else:
                add("PayloadBody", "ModePayload:Read", "SELECT 1", pen="PayloadPen")
            add("PayloadBody", f"ModePayload:{mode}", "\n</" + tag,
                ids=[259] if mode == "Result" else None, pen="PayloadPen")
            add("PayloadBody", "Base", ">", pen="PayloadPen")
            add("TurnComplete", "Base", "<|im_end|>\n")
            groups = [
                [],
                parts[6:7],   # ModeLabel
                parts[7:9],   # PostModePrefill + PlanBody
                parts[9:-2],  # PostPlanPrefill + PayloadBody, including straddled close bytes
                parts[-2:],   # Base detach + TurnComplete
            ]
            settled = [
                span("AssistantCollapsedSpan", dict(turn_index=index, collapsed_index=i), requested,
                     "".join(part["text"] for part in group) if i else "<|im_start|>assistant\n[MODE:",
                     [tid for part in group for tid in part["token_ids"]] if i else None, pen)
                for i, (group, requested, pen) in enumerate(zip(
                    groups, ["Base", "OrientTrunk", f"ModePlan:{mode}", f"ModePayload:{mode}", "Base"],
                    ["HarnessPen", "RouterPen", "PayloadPen", "PayloadPen", "HarnessPen"], strict=True,
                ))
            ]
            return parts, settled
        report = _sample_branch_report()
        ep = report["episodes"][0]
        ep["wire_style"] = "post_think_direct"
        root, child = ep["nodes"][:2]
        root["turns"] = [root["turns"][-1]]  # Compact transcript contains resolved JSON and a terminal acknowledgment.
        socket = span("EnvironmentSocket", dict(turn_index=0, socket=dict(dialect="sqlite", access="read_write",
                      caller="human_colleague")), "Base",
                      sql_socket_envelope("sqlite3", "read-write", "colleague session"))
        opening = span("UserPromptSegment", dict(turn_index=0, segment="User"), "Base", root["user_prompt"])
        active, settled = turn(0, "ThinkingStance", "Result")
        parent_spans = [socket, opening, *settled]
        root["rollout"] = {"spans": [socket, opening, *active], "settled_spans": parent_spans}
        notice = span("UserPromptSegment", dict(turn_index=1, segment="User"),
                      "Prefill:User", "<|im_start|>user\nAgain<|im_end|>\n")
        child["turns"] = [dict(plan="other compact thought", action={"mode": "read", "sql": "SELECT 1"},
                               observation="irrelevant compact text")]
        active, settled = turn(1, "ThinkingStance", "Read")
        child_spans = [notice, *active]
        child["rollout"] = {"spans": child_spans, "settled_spans": [notice, *settled]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            path.write_text(json.dumps(report))
            loaded = load_xray_eval_source(path)["episodes"][0]
        record = reconstruct_node_lineage_spans(loaded, child["node_id"], stop_before_turn=0)
        self.assertEqual(record["wire_provenance"], "recorded_rollout")
        self.assertIn("RETURN rows", record["full_wire_text"])
        self.assertEqual(record["full_wire_text"].count("<think>"), 1)
        self.assertIn("Plan: Use recorded evidence.", record["full_wire_text"])
        self.assertIn(259, next(s.token_ids for s in record["spans"] if s.span_role == "ancestor_room:payload"))
        self.assertNotIn("<|im_start|>user\n<tool_response>", record["full_wire_text"])
        self.assertNotIn("other compact thought", record["full_wire_text"])
        observed = parent_spans + child_spans[:6]
        self.assertEqual([(s.requested_bank, s.resolved_bank, s.token_ids) for s in record["spans"]],
                         [(s["requested_bank"], s["resolved_bank"], tuple(s["token_ids"])) for s in observed])

        # A recorded cold child is the new physical root; the grandchild is warm.
        from copy import deepcopy
        reset = deepcopy(ep)
        cold, warm = reset["nodes"][1:3]
        warm["parent_node_id"], warm["depth"] = cold["node_id"], 2
        cold["kv_entry"], warm["kv_entry"] = "cold", "resident"
        cold["turns"] = [dict(plan="", action={"mode": "result", "payload": {"summary": "done"}}, observation="")]
        warm["turns"] = [dict(plan="", action={"mode": "read", "sql": "SELECT 1"}, observation="")]
        ro_socket = span("EnvironmentSocket", dict(turn_index=0, socket=dict(dialect="sqlite", access="read_only",
                         caller="human_colleague")), "Base",
                         sql_socket_envelope("sqlite3", "read-only", "colleague session"))
        cold_prompt = span("UserPromptSegment", dict(turn_index=1, segment="User"), "Prefill:User", "cold prompt")
        warm_prompt = span("UserPromptSegment", dict(turn_index=2, segment="User"), "Prefill:User", "warm prompt")
        active, settled = turn(1, "ThinkingStance", "Result")
        cold["rollout"] = {"spans": [ro_socket, cold_prompt, *active], "settled_spans": [ro_socket, cold_prompt, *settled]}
        active, settled = turn(2, "ThinkingStance", "Read")
        warm["rollout"] = {"spans": [warm_prompt, *active], "settled_spans": [warm_prompt, *settled]}
        for room in reset["nodes"]:
            room.pop("sql_socket", None)
        cold_record = reconstruct_node_lineage_spans(reset, warm["node_id"], stop_before_turn=0)
        self.assertEqual(cold_record["spans"][0].text, ro_socket["text"])
        self.assertIn("cold prompt", cold_record["full_wire_text"])
        self.assertIn("warm prompt", cold_record["full_wire_text"])
        self.assertNotIn(reset["nodes"][0]["user_prompt"], cold_record["full_wire_text"])
        detached = deepcopy(reset)
        detached["nodes"] = detached["nodes"][1:]
        self.assertEqual(reconstruct_node_lineage_spans(detached, warm["node_id"], stop_before_turn=0)
                         ["full_wire_text"], cold_record["full_wire_text"])
        cold["kv_entry"] = "resident"
        with self.assertRaisesRegex(ValueError, "warm SQL ancestry"):
            reconstruct_node_lineage_spans(reset, warm["node_id"], stop_before_turn=0)
        cold["kv_entry"] = "cold"
        cold["rollout"]["spans"].pop(0)
        with self.assertRaisesRegex(ValueError, "cold SQL rollout"):
            reconstruct_node_lineage_spans(reset, warm["node_id"], stop_before_turn=0)

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.post_attention_layernorm = torch.nn.Identity()
            def forward(self, x):
                return self.post_attention_layernorm(x)
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.ones(1))
                self.layers = torch.nn.ModuleList([Block()])
                self.seen = []
                self.bank = "Base"
            def forward(self, input_ids, cache, **kwargs):
                self.seen.append((self.bank, input_ids[0].tolist(), cache or 0))
                self.layers[0](input_ids.float().unsqueeze(-1))
                return SimpleNamespace(cache=(cache or 0) + input_ids.numel())
        for armed in (False, True):
            model = Model()
            mount = SimpleNamespace(mount=lambda key: setattr(model, "bank", key))
            manifest = ({"banks": {"ThinkingStance": {}}, "bank_release": {
                "steered_banks": ["ThinkingStance"], "declared_base_passthrough_banks": [
                    "Base", "OrientTrunk", "ModePlan:Result", "ModePayload:Result", "Prefill:User"]}} if armed else None)
            with patch.object(xray, "CartridgeBankMounter", return_value=nullcontext(mount)):
                xray._capture_cursor_pre_mlp_states(model, tok, record["spans"], manifest)
            expected = []
            cursor = 0
            for raw in observed:
                ids = raw["token_ids"]
                actual = "ThinkingStance" if armed and raw["requested_bank"] == "ThinkingStance" else "Base"
                expected.append((actual, ids, cursor))
                cursor += len(ids)
            self.assertEqual(model.seen, expected)
        payload = reconstruct_payload_bpe_divergence_spans(loaded, child["node_id"], {"reference_sql": ["SELECT 2"]}, tok)
        self.assertEqual(payload["lcp_prefix_text"], "SELECT ")
        self.assertEqual(payload["spans"][:len(record["spans"])], record["spans"])
        self.assertEqual(payload["spans"][-1].token_ids, tuple(b"SELECT "))

        later = deepcopy(loaded)
        warm = later["nodes"][1]
        active, settled = turn(2, "ThinkingStance", "Result")
        observation = span("ToolObservation", dict(turn_index=1, event_id="read", route="Sql"),
                           "Prefill:ToolObs", "Recorded first read reply")
        warm["rollout"]["spans"].extend([observation, *active])
        warm["rollout"]["settled_spans"].extend([observation, *settled])
        warm["turns"].append(dict(plan="not replayed", action={"mode": "result", "payload": {"summary": "done"}}))
        second = reconstruct_node_lineage_spans(later, 1, stop_before_turn=1)
        self.assertEqual(second["full_wire_text"].count("<think>"), 1)
        self.assertIn("Recorded first read reply", second["full_wire_text"])
        expected_later = parent_spans + [notice, *child["rollout"]["settled_spans"][1:], observation, *active[:5]]
        self.assertEqual([s.token_ids for s in second["spans"]], [tuple(raw["token_ids"]) for raw in expected_later])
        del warm["rollout"]
        mixed = reconstruct_node_lineage_spans(later, 1, stop_before_turn=0)
        self.assertEqual(mixed["wire_provenance"], "inferred_from_compact_turns")
        self.assertEqual([s.token_ids for s in mixed["spans"][:len(parent_spans)]],
                         [tuple(raw["token_ids"]) for raw in parent_spans])
        del later["nodes"][0]["rollout"]["settled_spans"]
        with self.assertRaisesRegex(ValueError, "missing settled rollout spans"):
            reconstruct_node_lineage_spans(later, 1, stop_before_turn=0)
        loaded["nodes"][1].update(lineage="conditional_after_ancestor_verdict", kv_entry="replayed")
        self.assertEqual(reconstruct_node_lineage_spans(loaded, child["node_id"])["spans"], record["spans"])
        loaded["nodes"][1]["lineage"] = "checkpoint_rescued"
        with self.assertRaisesRegex(ValueError, "rescued"):
            reconstruct_node_lineage_spans(loaded, child["node_id"])

    def test_compact_five_span_settled_history_and_shared_prefix(self) -> None:
        rep = _sample_branch_report("unbroken")
        ep = rep["episodes"][0]
        rec_pass = reconstruct_node_lineage_spans(ep, 1, stop_before_turn=0)
        rec_fail = reconstruct_node_lineage_spans(ep, 2, stop_before_turn=0)

        # Sibling nodes 1 and 2 share 100% of ancestor room 0's wire spans (ΔPrefix = 0 up to child prompt):
        anc_pass = [s for s in rec_pass["spans"] if s.span_role.startswith("ancestor_room")]
        anc_fail = [s for s in rec_fail["spans"] if s.span_role.startswith("ancestor_room")]
        self.assertEqual(anc_pass, anc_fail)
        self.assertIn("Plan: Return row.\n<result>\n", "".join(s.text for s in anc_pass))
        self.assertNotIn("<think>", "".join(s.text for s in anc_pass))
        self.assertEqual([s.span_role for s in anc_pass[-5:]], [
            "ancestor_room:settled_open", "ancestor_room:orient", "ancestor_room:plan",
            "ancestor_room:payload", "ancestor_room:close",
        ])
        # Terminal Result in ancestor room 0 does NOT append dummy `{"status":"OK"}` tool_response:
        self.assertFalse(anc_pass[-1].text.startswith("<|im_start|>user\n<tool_response>"))
        self.assertTrue(rec_fail["full_wire_text"].endswith("<|im_start|>assistant\n<think>\n</think>\n\n[MODE:"))

    def test_spot_checker_flags_rescued_children_under_passing_parents_and_discovers_siblings(self) -> None:
        clean = spot_check_eval_report_context_windows(_sample_branch_report("unbroken"))
        self.assertTrue(clean["spot_check_ok"], clean["anomalies"])
        self.assertEqual(clean["by_depth"]["1"]["unbroken"], 2)

        conditional = spot_check_eval_report_context_windows(_sample_branch_report("conditional_after_rejected_ask"))
        self.assertEqual(conditional["by_depth"]["1"]["conditional_after_rejected_ask"], 2)
        self.assertEqual(conditional["by_depth"]["1"]["unbroken"], 0)
        broken = spot_check_eval_report_context_windows(_sample_branch_report("checkpoint_rescued"))
        self.assertFalse(broken["spot_check_ok"])
        self.assertEqual(len(broken["anomalies"]), 2)

        pairs = discover_differential_branch_pairs(_sample_branch_report("unbroken"), top_k=2)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["pair_kind"], "shared_parent_sibling")
        self.assertEqual((pairs[0]["pass_node_id"], pairs[0]["fail_node_id"]), (1, 2))
        self.assertEqual((pairs[0]["pos_mode"], pairs[0]["neg_mode"]), ("Abstain", "Result"))

    def test_panel_labels_follow_actual_parents_even_for_explicit_and_category_selections(self):
        ep = _sample_branch_report()['episodes'][0]
        pair = dict(episode=ep, pass_node_id=1, fail_node_id=2, pair_kind='explicit')
        self.assertEqual(comparison_labels(pair), ('Sibling PASS', 'Sibling FAIL', 'Shared-Parent Branch X-Ray (inferred wire)'))
        recorded = ep['nodes'][1].pop('inherited_history')
        self.assertEqual(comparison_labels(pair)[2], 'Shared-Parent Branch X-Ray')
        ep['nodes'][1]['inherited_history'] = recorded
        ep['nodes'][1]['lineage'] = 'checkpoint_rescued'
        self.assertEqual(comparison_labels(pair)[2], 'Shared-Parent Branch X-Ray')
        for reference_parent, target_parent in ((None, None), (0, 1), (None, 0)):
            ep['nodes'][1]['parent_node_id'] = reference_parent
            ep['nodes'][2]['parent_node_id'] = target_parent
            self.assertEqual(comparison_labels(dict(pair, pair_kind='category_twin_sibling')),
                             ('PASS', 'FAIL', 'Branch Comparison X-Ray'))
        self.assertEqual(comparison_labels(dict(pair, pass_node_id=2))[0], 'Reference')

    def test_pending_reviews_bank_identity_and_physical_lineage(self) -> None:
        report = _sample_branch_report("unbroken")
        ep = report["episodes"][0]
        root, confirmed, failed = ep["nodes"]
        root.update(verdict="needs_review", completed_with_usable_poststate=True)
        confirmed["spec_reviews"] = [{"decision": "confirmed", "basis": {"verified": {}}}]
        failed["spec_reviews"] = [{"decision": "confirmed", "basis": {"expected_clarification": {}}}]
        report["overall"] = {"nodes": 3, "passed": 1, "ungraded": 1, "needs_review": 1, "flagged_spec_defects": 1}
        coord = lambda n: {k: n.get(k) for k in ("node_id", "parent_node_id", "depth")}
        seed = 2**64 - 1
        report.update(bank_content_sha256="abcd", bank_partition="held_out_eval",
                      bank_inventory={ep["tree_id"]: {"world_seed": seed, "purpose": "standard",
                                      "family": "dispatch_watermark", "nodes": list(map(coord, ep["nodes"]))}})
        bank = {k: report[k] for k in ("bank_content_sha256", "bank_partition", "bank_inventory")}
        for n in ep["nodes"]:
            n["task_kind"] = {"operational": {"arc": "dispatch_watermark", "beat": "followup", "action": "query"}}
        bank["trees"] = [{"tree_id": ep["tree_id"], "world": {"operational": {"state": {"projection": {"dispatch": {}}}}},
                          "nodes": [{"coord": coord(n), "oracle": {"read_query": {"required_tables": ["items"]}}}
                                    for n in ep["nodes"]]}]
        self.assertTrue(spot_check_eval_report_context_windows(report)["spot_check_ok"])
        self.assertEqual([p["fail_node_id"] for p in discover_differential_branch_pairs(report)], [2])

        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            db, ev = folder / "db.sqlite", folder / "eval.json"
            ev.write_text(json.dumps(report))
            bank_path = folder / "eval_standard_216n.json"
            bank_path.write_text(json.dumps(bank))
            index_eval_report_into_db(db, round_tag="active", scale_tag="2b", eval_json_path=ev, default_bank_dir=folder)
            rows = query_frontier_sql(db, "SELECT * FROM room_runs ORDER BY node_id")
            self.assertEqual([r["passed"] for r in rows], [None, 1, 0])
            self.assertEqual([r["flagged_spec_defect"] for r in rows], [0, 1, 0])
            self.assertTrue(all(r["ancestor_passed"] is None for r in rows))
            self.assertTrue(all(r["is_unbroken"] for r in rows))
            self.assertEqual((rows[1]["projection"], rows[1]["world_seed"], rows[1]["task_subkind"]),
                             ("dispatch", str(seed), "query"))
            self.assertIn("review:confirmed_spec_defect", rows[1]["tags_csv"])
            self.assertNotIn("fail:", rows[0]["tags_csv"])
            self.assertEqual(query_frontier_sql(db, "SELECT count(passed) n, avg(passed) rate FROM room_runs"),
                             [{"n": 2, "rate": 0.5}])
            self.assertEqual([p["fail_node_id"] for p in select_xray_pairs_from_frontier_where(db, "1")], [2])

            # Recreate the old index layout and classification, then index a different round.
            archive = folder / "archive.sqlite"
            _archive_frontier(db, archive, legacy_outcomes=True)
            with closing(sqlite3.connect(archive)) as c, c:
                c.execute("UPDATE room_runs SET verdict_tier='failed', failure_class='unknown_failure' WHERE node_id=0")
                c.execute("INSERT INTO room_tags SELECT run_id, tree_id, node_id, 'failure', 'fail:unknown_failure' "
                          "FROM room_runs WHERE node_id=0")
            archived_bytes = archive.read_bytes()
            self.assertEqual(query_frontier_sql(archive, "SELECT verdict_tier, passed FROM room_runs WHERE node_id=0"),
                             [{"verdict_tier": "needs_review", "passed": None}])
            self.assertEqual([pair["fail_node_id"] for pair in select_xray_pairs_from_frontier_where(archive, "1")], [2])
            self.assertEqual(query_frontier_sql(archive, "SELECT DISTINCT arc_family, schema_archetype FROM v_multiscale_frontier"),
                             [{"arc_family": "dispatch_watermark", "schema_archetype": None}])
            self.assertEqual(archive.read_bytes(), archived_bytes)
            index_eval_report_into_db(archive, round_tag="new", scale_tag="4b", eval_json_path=ev)
            migrated = query_frontier_sql(archive, "SELECT passed, verdict_tier, tags_csv FROM room_runs WHERE run_id='active:2b' ORDER BY node_id")
            self.assertEqual(migrated[0]["verdict_tier"], "needs_review")
            self.assertIsNone(migrated[0]["passed"])
            self.assertNotIn("fail:", migrated[0]["tags_csv"])
            self.assertTrue(all("family:dispatch_watermark" in row["tags_csv"] and
                                "archetype:" not in row["tags_csv"] for row in migrated))
            self.assertEqual(query_frontier_sql(archive, "PRAGMA foreign_key_check"), [])

            bank["bank_content_sha256"] = "another bank"
            bank_path.write_text(json.dumps(bank))
            with self.assertRaisesRegex(ValueError, "identity differs"):
                index_eval_report_into_db(db, round_tag="active", scale_tag="2b", eval_json_path=ev, bank_json_path=bank_path)

    def test_operational_family_and_classic_archetype_in_current_and_archived_ledgers(self) -> None:
        report = _sample_branch_report()
        op = report["episodes"][0]
        classic = json.loads(json.dumps(op))
        classic.update(episode_index=1, tree_id="classic")
        report["episodes"].append(classic)
        for node in classic["nodes"]:
            node["schema_archetype"] = "canonical_app"
            node["task_kind"] = {"read_query": "lookup"}
        for node in op["nodes"]:
            node["task_kind"] = {"operational": {"arc": "dispatch_watermark", "beat": "followup", "action": "query"}}
        op["nodes"][0]["schema_archetype"] = "canonical_app"  # Previously emitted v3 placeholder.
        # Other operational rooms lack the field. The unbound report still carries the real typed arc.
        axes = [{"task_family": "operational", "schema_archetype": None, "arc_family": "dispatch_watermark", "n": 3},
                {"task_family": "read_query", "schema_archetype": "canonical_app", "arc_family": None, "n": 3}]
        query = ("SELECT task_family, schema_archetype, arc_family, count(*) n FROM v_multiscale_frontier "
                 "GROUP BY task_family, schema_archetype, arc_family ORDER BY task_family")
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            db, ev, archive = folder / "current.sqlite", folder / "report.json", folder / "legacy.sqlite"
            ev.write_text(json.dumps(report))
            for scale in ("08b", "2b"):
                index_eval_report_into_db(db, round_tag="same", scale_tag=scale, eval_json_path=ev)
            self.assertEqual(query_frontier_sql(db, query), axes)
            _archive_frontier(db, archive, legacy_outcomes=False)
            with closing(sqlite3.connect(archive)) as c, c:
                c.execute("UPDATE room_runs SET arc_family=NULL WHERE node_id=0")
            original_bytes = archive.read_bytes()
            for source in (db, archive):
                self.assertEqual(query_frontier_sql(source, query), axes)
                self.assertEqual(query_frontier_sql(source, "SELECT DISTINCT pk_shape FROM room_runs WHERE task_family='operational'"),
                                 [{"pk_shape": None}])
                self.assertEqual(query_frontier_sql(source, "SELECT count(*) n FROM room_tags WHERE tag='trait:dispatch_watermark'"),
                                 [{"n": 0}])
                self.assertEqual(query_frontier_sql(source, "SELECT tag, count(*) n FROM room_tags "
                                                           "WHERE tag_kind IN ('archetype','family') GROUP BY tag ORDER BY tag"),
                                 [{"tag": "archetype:canonical_app", "n": 6}, {"tag": "family:dispatch_watermark", "n": 6}])
                self.assertEqual(query_frontier_sql(source, "SELECT count(*) n FROM room_runs WHERE task_family='operational' "
                                                           "AND (tags_csv LIKE '%archetype:%' OR tags_csv NOT LIKE '%family:dispatch_watermark%')"),
                                 [{"n": 0}])
            self.assertEqual(archive.read_bytes(), original_bytes)
            index_eval_report_into_db(archive, round_tag="same", scale_tag="4b", eval_json_path=ev)
            self.assertEqual(query_frontier_sql(archive, query), axes)
            self.assertEqual(query_frontier_sql(archive, "PRAGMA foreign_key_check"), [])

    def test_unbound_archived_frontier_uses_its_original_bank(self) -> None:
        report = _sample_branch_report()
        ep = report["episodes"][0]
        bank = {"trees": [{"tree_id": ep["tree_id"], "world": {"catalog": {"tables": [{"name": "items"}]}},
                           "nodes": [{"coord": {k: n.get(k) for k in ("node_id", "depth", "parent_node_id")},
                                      "oracle": "abstain", "session": {"actor": {"schema_visibility": "archived"}}}
                                     for n in ep["nodes"]]}]}
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            db, ev = folder / "db.sqlite", folder / "eval.json"
            ev.write_text(json.dumps(report))
            archived = folder / "unsigned.json"
            archived.write_text(json.dumps(bank))
            (folder / "eval_standard_216n.json").write_text(json.dumps(dict(bank, bank_content_sha256="new")))
            for round_tag, options in [("auto", {"default_bank_dir": folder}), ("explicit", {"bank_json_path": archived})]:
                index_eval_report_into_db(db, round_tag=round_tag, scale_tag="2b", eval_json_path=ev, **options)
            self.assertEqual(query_frontier_sql(db, "SELECT count(*) n FROM room_runs WHERE schema_visibility='archived'"), [{"n": 3}])
            report["channel"] = "subagent_ipc"
            ev.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "channel differs"):
                index_eval_report_into_db(db, round_tag="ipc", scale_tag="2b", eval_json_path=ev, bank_json_path=archived)
            index_eval_report_into_db(db, round_tag="ipc", scale_tag="2b", eval_json_path=ev, default_bank_dir=folder)
            self.assertEqual(query_frontier_sql(db, "SELECT count(*) n FROM room_runs WHERE run_id='ipc:2b' AND schema_visibility IS NULL"), [{"n": 3}])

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
        self.assertTrue(div["spans"][-1].text.endswith("<sql>\nSELECT id, qty FROM items WHERE id = "))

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
            74636: " Probe",
            5376: " Update",
            19814: " Ask",
            8631: "\":[",
            8966: "UPDATE",
            12334: "INSERT",
            22041: " Hold",
            14011: "DELETE",
            4310: " Read",
            24624: " Verify",
            5536: " Result",
            32451: " Confirm",
            9357: " Write",
            39424: " Proceed",
            64331: "\":[{\"",
            81427: "Proceed",
        }
        for tid, expected_str in expected_bpe_table.items():
            self.assertEqual(tok.decode([tid]), expected_str, f"Token {tid} drifted from {expected_str!r}")

        recipes = sorted((SCRIPTS_DIR.parent / "crates/cartridges/portia-sql-recipes/src").glob("*.rs"))
        self.assertTrue(recipes, "no SQL recipe sources found")
        for recipe in recipes:
            source = recipe.read_text(encoding="utf-8")
            for ghost_qwen25_id in ("35879", "43568", "11047"):
                self.assertNotIn(ghost_qwen25_id, source, f"Ghost Qwen2.5 BPE ID in {recipe.name}")

    def test_zero_pass_episode_fail_closed_cartridge_and_multiscale_grouping(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

        class _AsciiTok:
            vocab_size = 64

            def get_vocab(self) -> dict[str, int]:
                return {chr(32 + i): i for i in range(64)}

            def convert_tokens_to_ids(self, s: str) -> int:
                return ord(s[0]) % 64 if s else 0

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                del add_special_tokens
                return [ord(ch) % 64 for ch in text] or [1]

            def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
                del skip_special_tokens
                return "".join(chr(32 + (int(i) % 64)) for i in ids)

            def __call__(self, text: str, return_tensors: str | None = None, add_special_tokens: bool = False):
                ids = self.encode(text, add_special_tokens=add_special_tokens)
                t = torch.tensor([ids], dtype=torch.long) if return_tensors == "pt" else ids
                return SimpleNamespace(input_ids=t, to=lambda _d: SimpleNamespace(input_ids=t))

        torch.manual_seed(11)
        cfg = Qwen3_5TextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
        )
        toy_qwen = Qwen3_5ForCausalLM(cfg).eval()
        tok = _AsciiTok()

        # Build a cartridge whose OrientTrunk slot fires strongly ONLY on a direction aligned with token 5
        # placed strictly inside an earlier Prefill:ToolObs span (and zero on OrientTrunk tokens):
        emb_w = toy_qwen.get_input_embeddings().weight.detach()
        v_hist = torch.zeros(32)
        v_hist[0] = 25.0
        with torch.no_grad():
            emb_w[5].copy_(v_hist)
            for tid in range(64):
                if tid != 5:
                    emb_w[tid, 0] = -4.0

        wg = [0.0] * 32
        wg[0] = 5.0
        wu = [1.0] + [0.0] * 31
        wd = [[15.0, 15.0] for _ in range(32)]
        cart_manifest = {
            "widened_slots": 4,
            "banks": {
                "OrientTrunk": {
                    "0": [{"slot_lo": 48, "slot_hi": 50, "w_gate": [wg, wg], "w_up": [wu, wu], "w_down": wd}],
                },
            },
        }

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1. Episode with 0 passing nodes -> frontier_db returns pass_node_id = None!
            rep_08b = _sample_branch_report("unbroken")
            for n in rep_08b["episodes"][0]["nodes"]:
                n["verdict"] = {"failed": {"failure": {"wrong_terminal_mode": {"expected": "Abstain", "actual": "Result"}}}}
            rep_2b = json.loads(json.dumps(rep_08b))
            rep_2b["model_id"] = "Qwen/Qwen3.5-2B-Base"

            c_08b = td_p / "cart_08b.json"
            c_2b = td_p / "cart_2b.json"
            c_08b.write_text(json.dumps(cart_manifest), encoding="utf-8")
            c_2b.write_text(json.dumps(cart_manifest), encoding="utf-8")
            rep_08b["cartridge_path"] = str(c_08b)
            rep_2b["cartridge_path"] = str(c_2b)
            rep_2b["cartridge_sha256"] = hashlib.sha256(c_2b.read_bytes()).hexdigest()

            ev_08b = td_p / "eval_08b.json"
            ev_2b = td_p / "eval_2b.json"
            ev_08b.write_text(json.dumps(rep_08b), encoding="utf-8")
            ev_2b.write_text(json.dumps(rep_2b), encoding="utf-8")

            db_p = td_p / "frontier_zero_pass.sqlite"
            index_eval_report_into_db(db_p, round_tag="r6", scale_tag="08b", eval_json_path=ev_08b)
            index_eval_report_into_db(db_p, round_tag="r6", scale_tag="2b", eval_json_path=ev_2b)

            pairs = select_xray_pairs_from_frontier_where(db_p, "r.passed = 0 AND r.node_id = 2", top_k=4)
            self.assertEqual(len(pairs), 2)
            for pm in pairs:
                self.assertIsNone(pm["pass_node_id"])

            # Verify incremental per-span `use_cache=True` keeps OrientTrunk from firing on Prefill:ToolObs:
            from mech_interp.branch_tree_xray import BranchWireSpan

            spans_test = [
                BranchWireSpan("Prefill:ToolObs", "Prefill:ToolObs", chr(32 + 5) * 4, "read_obs"),
                BranchWireSpan("OrientTrunk", "OrientTrunk", "ABCD", "mode_fork_cursor"),
            ]
            res_inc = _compute_branch_forward_and_span_atp(toy_qwen, tok, spans_test, 10, 11, cart_manifest, tail_tokens=4)
            res_base = _compute_branch_forward_and_span_atp(toy_qwen, tok, spans_test, 10, 11, None, tail_tokens=4)
            self.assertNotIn("span_atp_error", res_inc)
            # Because OrientTrunk is NOT mounted during `Prefill:ToolObs` and reverse-biased on `"ABCD"`,
            # incremental forward matches Base closely (whereas mounting OrientTrunk on history shifts logits hugely)!
            self.assertAlmostEqual(res_inc["final_layer_margin"], res_base["final_layer_margin"], delta=0.05)

            # Render 2-arm card + Lenses 2..4 when pass_node_id is None:
            pm0 = dict(pairs[0])
            card1 = render_sibling_branch_xray_card(pm0, None, res_base, res_inc, td_p / "card1_2arm.png")
            self.assertTrue(card1.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

            c2 = render_neuron_atp_and_multitoken_patchscopes_card(
                toy_qwen, tok, pm0, None, "".join(s.text for s in spans_test), 10, 11, cart_manifest,
                td_p / "card2.png", fail_spans=spans_test,
            )
            self.assertIn("FAIL Base W_0 Next Action", c2["patchscopes_multitoken"])
            self.assertIn("FAIL Cartridge Next Action", c2["patchscopes_multitoken"])

            c3 = render_head_and_receptor_microscope_card(
                toy_qwen, tok, "Qwen/Qwen3.5-0.8B-Base", pm0, "".join(s.text for s in spans_test),
                10, 11, cart_manifest, td_p / "card3.png",
                target_neuron_layer=2, target_neuron_col=0, fail_spans=spans_test,
            )
            self.assertTrue(Path(c3["figure"]).is_file())

            c4 = render_sibling_deltanet_erasure_card(
                toy_qwen, tok, "Qwen/Qwen3.5-0.8B-Base", pm0, None, "".join(s.text for s in spans_test),
                10, 11, cart_manifest, td_p / "card4.png", fail_spans=spans_test,
            )
            self.assertTrue(Path(c4["figure"]).is_file())

            # Verify run_branch_xray_cli groups by (model_id, cartridge_path) across 0.8B and 2B:
            loaded_models: list[str] = []

            def _fake_loader(mid: str, device: str | None = None, **_kw):
                del device
                loaded_models.append(mid)
                return toy_qwen, tok, mid

            fake_mode_ids = {k: i + 1 for i, k in enumerate(("Probe", "Read", "Ask", "Write", "Result", "Abstain"))}
            with patch("mech_interp.branch_tree_xray.load_qwen_for_mech_interp", side_effect=_fake_loader), patch(
                "mech_interp.branch_tree_xray.resolve_mode_token_ids", return_value=fake_mode_ids
            ):
                cli_args = SimpleNamespace(
                    out_dir=str(td_p / "grouped_out"),
                    lenses="overview",
                    db=str(db_p),
                    where="r.passed = 0 AND r.node_id = 2",
                    top_k=4,
                    model=None,
                    cartridge=None,
                )
                summary = run_branch_xray_cli(cli_args)
            self.assertEqual(loaded_models, ["Qwen/Qwen3.5-0.8B-Base", "Qwen/Qwen3.5-2B-Base"])
            self.assertEqual(len(summary["groups"]), 2)
            self.assertEqual([p["cartridge_provenance"]["status"] for p in summary["pairs"]],
                             ["LegacyUnverified", "Verified"])
            with patch("mech_interp.branch_tree_xray.load_qwen_for_mech_interp") as load_model:
                c_2b.write_bytes(c_2b.read_bytes() + b"\n")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    run_branch_xray_cli(cli_args)
                load_model.assert_not_called()
            self.assertEqual(
                [(p["model_id"], p["cartridge_path"], p["pass_node_id"]) for p in summary["pairs"]],
                [
                    ("Qwen/Qwen3.5-0.8B-Base", str(c_08b), None),
                    ("Qwen/Qwen3.5-2B-Base", str(c_2b), None),
                ],
            )

    def test_wave4_socket_access_transition_post_think_and_psql_spin_tags(self) -> None:
        from mech_interp.branch_tree_xray import _resolve_token_spans
        from tests.mech_interp.test_operational_replay import ByteTokenizer
        psql_zero = "-- (0 rows)\n"
        psql_two = "<|im_start|>user\n<tool_response>\nid | qty\n---+----\n1 | 10\n2 | 20\n-- (2 rows)\n</tool_response><|im_end|>\n"
        rep = _sample_branch_report("unbroken")
        rep["model_id"] = "Qwen/Qwen3.5-0.8B"
        ep = rep["episodes"][0]
        ep["model_id"] = "Qwen/Qwen3.5-0.8B"
        ep["wire_style"] = "post_think_direct"
        ep["nodes"][0]["sql_socket"] = {
            "dialect": "sqlite3",
            "access_mode": "read_write",
            "channel": "human_colleague",
        }
        ep["nodes"][0]["turns"][1]["plan"] = "Check item 1.\n"
        ep["nodes"][1]["sql_socket"] = {
            "dialect": "sqlite3",
            "access_mode": "read_only",
            "channel": "human_colleague",
        }
        ep["nodes"][1]["turns"] = [
            {"plan": "Inspect empty slice.\n", "action": {"mode": "read", "sql": "SELECT id FROM items WHERE id = 999;"}, "observation": psql_zero},
        ]
        ep["nodes"][1]["verdict"] = {"failed": {"failure": {"aborted": {"reason": "repeated_turn"}}}}
        ep["nodes"][2]["sql_socket"] = {
            "dialect": "sqlite3",
            "access_mode": "read_write",
            "channel": "human_colleague",
        }
        ep["nodes"][2]["turns"] = [
            {"plan": "Inspect two rows.\n", "action": {"mode": "read", "sql": "SELECT id, qty FROM items;"}, "observation": psql_two},
        ]
        ep["nodes"][2]["verdict"] = {"failed": {"failure": {"aborted": {"reason": "repeated_turn"}}}}

        rec_ro = reconstruct_node_lineage_spans(ep, 1, stop_before_turn=0)
        self.assertIn("Emit one [MODE: <Mode>], Plan: <concise English intent>, and action block per turn:\n",
                      rec_ro["full_wire_text"])
        self.assertEqual(rec_ro["wire_style"], "post_think_direct")
        self.assertEqual(rec_ro["wire_provenance"], "inferred_from_compact_turns")
        self.assertEqual(rec_ro["spans"][0].text, sql_socket_envelope("sqlite3", "read-only", "colleague session"))
        self.assertNotIn(ep["nodes"][0]["user_prompt"], rec_ro["full_wire_text"])
        self.assertTrue(rec_ro["full_wire_text"].endswith("</think>\n\n[MODE:"))

        # Continue with a same-access child to authenticate inherited socket bytes.
        ep["nodes"][1]["sql_socket"]["access_mode"] = "read_write"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "report.json"
            for key in ("sql_socket_span", "rollout"):
                raw = sql_socket_envelope("sqlite3", "read-write", "colleague session")
                span = dict(kind={"EnvironmentSocket": dict(turn_index=0, socket=dict(
                    dialect="sqlite", caller="human_colleague", access="read_write"))},
                    pen="HarnessPen", requested_bank="Base", resolved_bank="Base", text=raw, token_ids=list(raw.encode()))
                root = ep["nodes"][0]
                root[key] = span if key == "sql_socket_span" else {"spans": [span], "settled_spans": [span]}
                if key == "rollout":
                    root["sql_socket_span"] = span
                    path.write_text(json.dumps(rep))
                    with self.assertRaisesRegex(ValueError, "lean socket and full rollout"):
                        load_xray_eval_source(path)
                    del root["sql_socket_span"]
                    del root[key]
                    continue
                path.write_text(json.dumps(rep))
                loaded = load_xray_eval_source(path)["episodes"][0]
                archived = reconstruct_node_lineage_spans(loaded, 1, stop_before_turn=0)
                self.assertEqual(archived["spans"][0], ("Base", "Base", raw, "env_socket", tuple(raw.encode()), None))
                source = archived["spans"][0]
                self.assertEqual(_resolve_token_spans(ByteTokenizer(), "", [source], max_tokens=1)[0][-1], [10])
                alternate = raw.replace("- Write:", "- Read:")
                for ids in (tuple(alternate.encode()), (259,), ()):
                    with self.subTest(ids=ids[:2]), self.assertRaisesRegex(ValueError, "SQL span"):
                        _resolve_token_spans(ByteTokenizer(), "", [source._replace(token_ids=ids)], max_tokens=1)
                for text, ids in ((alternate, list(alternate.encode())), (raw, [])):
                    span["text"], span["token_ids"] = text, ids
                    path.write_text(json.dumps(rep))
                    with self.assertRaisesRegex(ValueError, "environment socket"):
                        reconstruct_node_lineage_spans(load_xray_eval_source(path)["episodes"][0], 1)
                span.update(text=raw, token_ids=list(raw.encode()))
                span["kind"]["EnvironmentSocket"]["socket"]["access"] = "read_only"
                path.write_text(json.dumps(rep))
                loaded = load_xray_eval_source(path)["episodes"][0]
                with self.assertRaisesRegex(ValueError, "environment socket"):
                    reconstruct_node_lineage_spans(loaded, 1, stop_before_turn=0)
                del root[key]
            path.write_text(json.dumps(rep))
            inferred = reconstruct_node_lineage_spans(load_xray_eval_source(path)["episodes"][0], 1, stop_before_turn=0)
            self.assertEqual(inferred["spans"][0].text, sql_socket_envelope("sqlite3", "read-write", "colleague session"))

        rec_rw = reconstruct_node_lineage_spans(ep, 2, stop_before_turn=0)
        self.assertEqual(rec_rw["spans"][0].text, sql_socket_envelope("sqlite3", "read-write", "colleague session"))

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ev_p = td_p / "eval_wave4.json"
            fail_p = td_p / "fail_wave4.jsonl"
            db_p = td_p / "frontier.sqlite"
            ev_p.write_text(json.dumps(rep), encoding="utf-8")
            fail_rows = [
                {"tree_id": ep["tree_id"], "node_id": 1, "abort_diagnostic": {"abort_kind": "repeated_turn", "in_flight_mode": "read"}},
                {"tree_id": ep["tree_id"], "node_id": 2, "abort_diagnostic": {"abort_kind": "repeated_turn", "in_flight_mode": "Read"}},
            ]
            fail_p.write_text("\n".join(json.dumps(r) for r in fail_rows) + "\n", encoding="utf-8")
            index_eval_report_into_db(
                db_p,
                round_tag="w4",
                scale_tag="08b_post",
                eval_json_path=ev_p,
                failures_jsonl_path=fail_p,
            )
            rows = query_frontier_sql(db_p, "SELECT node_id, tags_csv FROM room_runs WHERE node_id IN (1, 2) ORDER BY node_id")
            self.assertIn("mech:read_spin_after_zero_rows", rows[0]["tags_csv"])
            self.assertIn("mech:read_spin_after_nonempty_rows", rows[1]["tags_csv"])

    def test_workbench_branch_xray_accepts_cartridge_none_case_insensitive(self) -> None:
        from unittest.mock import patch
        import mech_interp.branch_tree_xray as btx_mod
        from mech_interp.workbench import main as workbench_main

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            stock_rep = _sample_branch_report()
            stock_rep["recorded_stock"] = True
            stock_rep["cartridge_path"] = "none"
            stock_rep.pop("cartridge_sha256", None)
            eval_p = td_p / "stock_eval.json"
            eval_p.write_text(json.dumps(stock_rep), encoding="utf-8")

            captured_args = []

            def _spy_run(parsed_args):
                captured_args.append(parsed_args)
                return {"pairs": []}

            for flag_val in ("none", "NONE", "None"):
                out_d = td_p / f"out_{flag_val}"
                with patch.object(btx_mod, "run_branch_xray_cli", side_effect=_spy_run):
                    with patch.object(
                        sys,
                        "argv",
                        [
                            "portia_mech_interp_workbench.py",
                            "branch-xray",
                            "--eval-json",
                            str(eval_p),
                            "--cartridge",
                            flag_val,
                            "--out-dir",
                            str(out_d),
                            "--spot-check-only",
                        ],
                    ):
                        workbench_main()
                self.assertEqual(captured_args[-1].cartridge, "none")

            # Also verify `run_branch_xray_cli` handles `--cartridge NONE` up to model load
            # on both a stock report (`status == "Stock"`) and a steered report (`status == "Counterfactual"`):
            class _StopBeforeModelLoad(RuntimeError):
                pass

            seen_replays = []

            def _fake_resolve(*args, **kwargs):
                manifest, replay = resolve_replay_cartridge(*args, **kwargs)
                seen_replays.append((manifest, replay))
                return manifest, replay

            with patch.object(btx_mod, "resolve_replay_cartridge", side_effect=_fake_resolve), patch.object(
                btx_mod, "load_qwen_for_mech_interp", side_effect=_StopBeforeModelLoad
            ):
                ns_stock = type(
                    "Args",
                    (),
                    {
                        "eval_json": str(eval_p),
                        "out_dir": str(td_p / "run_stock"),
                        "lenses": "overview",
                        "cartridge": "NONE",
                        "counterfactual_cartridge": None,
                        "top_k": 1,
                        "episode": None,
                        "fail_node": None,
                        "pass_node": None,
                        "spot_check_only": False,
                    },
                )()
                with self.assertRaises(_StopBeforeModelLoad):
                    btx_mod.run_branch_xray_cli(ns_stock)
                self.assertIsNone(seen_replays[-1][0])
                self.assertEqual(seen_replays[-1][1].status, "Stock")

                steered_rep = _sample_branch_report()
                cart_p = td_p / "recorded_cart.json"
                cart_p.write_bytes(b'{"banks":{}}\n')
                cart_sha = hashlib.sha256(cart_p.read_bytes()).hexdigest()
                steered_rep["recorded_stock"] = False
                steered_rep["cartridge_path"] = str(cart_p)
                steered_rep["cartridge_sha256"] = cart_sha
                steered_p = td_p / "steered_eval.json"
                steered_p.write_text(json.dumps(steered_rep), encoding="utf-8")

                ns_steered = type(
                    "Args",
                    (),
                    {
                        "eval_json": str(steered_p),
                        "out_dir": str(td_p / "run_steered"),
                        "lenses": "overview",
                        "cartridge": "None",
                        "counterfactual_cartridge": None,
                        "top_k": 1,
                        "episode": None,
                        "fail_node": None,
                        "pass_node": None,
                        "spot_check_only": False,
                    },
                )()
                with self.assertRaises(_StopBeforeModelLoad):
                    btx_mod.run_branch_xray_cli(ns_steered)
                self.assertIsNone(seen_replays[-1][0])
                self.assertEqual(seen_replays[-1][1].status, "Counterfactual")


if __name__ == "__main__":
    unittest.main()
