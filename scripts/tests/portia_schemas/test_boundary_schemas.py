"""Cross-language seam tests: Rust emits the plan and the full live nursery receipt."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from scripts.portia_schemas import (
    CaptureMetadata, CartridgeManifestHeader, LoweredCircuitPlan, NurseryReport, RecordedTurn,
)


ROOT = Path(__file__).resolve().parents[3]
CLI = Path(os.environ.get("PORTIA_CLI_BIN") or
           "/home/inanna/dev/argon-experiments/worktrees/wt-sqlx-multi-db/target/release/portia-cli")


def report_with(verdict):
    """Fields projected from a `portia-lab nursery --self-check` v3 node."""
    node = {"node_id": 17, "depth": 0, "user_prompt": "List the available tables.", "lineage": "unbroken",
            "turns": [{"plan": "List tables.", "observation": "", "action": {"mode": "probe", "sql": "SHOW TABLES;"}}],
            "prose_rubric": {"reaction": {"status": "satisfied"}}, "verdict": verdict}
    return {"schema_version": "portia-nursery-report-v3", "model_id": "Qwen/Qwen3.5-0.8B-Base",
            "episodes": [{"episode_index": 0, "tree_id": "eval-0", "nodes": [node]}], "retained_failures": []}


class NurseryTests(unittest.TestCase):
    def test_outcomes_preserve_grade_rubric_and_lineage(self):
        for wire, kind, passed, failure in (
            ("perfect", "perfect", True, None),
            ({"cleared": {"codes": ["extra_projection"]}}, "cleared", True, None),
            ({"failed": {"failure": "missing_table_read"}}, "failed", False, "missing_table_read"),
            ({"failed": {"failure": {"evaluation": "sqlite error"}}}, "failed", False, "evaluation"),
            ({"failed": {"failure": {"wrong_terminal_mode": {"expected": "Read", "actual": "ASK"}}}},
             "failed", False, "wrong_terminal_mode"),
        ):
            with self.subTest(wire=wire):
                verdict = NurseryReport.from_dict(report_with(wire)).episodes[0].nodes[0].verdict
                self.assertEqual((verdict.kind, verdict.passed, verdict.failure_tag), (kind, passed, failure))
                self.assertTrue(verdict.is_unbroken)
                self.assertEqual(verdict.rubric_status, "satisfied")

    def test_ungraded_requires_opt_in_even_from_disk(self):
        data = report_with({"ungraded": {"reason": "offline cache miss"}})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "receipt.json"
            path.write_text(json.dumps(data))
            for read, source in [(NurseryReport.from_dict, data), (NurseryReport.from_json_path, path)]:
                with self.assertRaisesRegex(ValueError, r"episodes\[0\].nodes\[0\].verdict: ungraded node 17"):
                    read(source)
                verdict = read(source, allow_ungraded=True).episodes[0].nodes[0].verdict
                self.assertEqual((verdict.kind, verdict.reason), ("ungraded", "offline cache miss"))
                with self.assertRaisesRegex(ValueError, "no pass/fail"):
                    _ = verdict.passed

    def test_invalid_verdicts_never_become_a_score(self):
        for wire in ("unknown_str", {}, {"ungraded": 123}, "ungraded", {"ungraded": {"reason": None}},
                     {"perfect": {}}, {"failed": {}, "cleared": {}}, {"cleared": {"codes": "bad"}},
                     {"cleared": {"codes": ["unknown"]}}, {"failed": {"failure": "aborted"}},
                     {"failed": {"failure": {"wrong_terminal_mode": {"expected": "Ask"}}}}):
            for allow in (True, False):
                with self.subTest(wire=wire, allow=allow), self.assertRaisesRegex(
                    ValueError, r"episodes\[0\].nodes\[0\].verdict"
                ):
                    NurseryReport.from_dict(report_with(wire), allow_ungraded=allow)

    def test_forensics_and_recorded_turns(self):
        actions = [({"mode": "probe", "sql": "SHOW TABLES;"}, "probe", "SHOW TABLES;"),
                   ({"mode": "read", "sql": "SELECT 1;"}, "read", "SELECT 1;"),
                   ({"mode": "write", "sql": "DELETE FROM t;", "resolution": "operator_vetoed"}, "write", "DELETE FROM t;"),
                   ({"mode": "ask", "question": "Which row?", "resolution": "yielded_to_user"}, "ask", "Which row?"),
                   ({"mode": "abstain", "reason": "No rows."}, "abstain", "No rows."),
                   ({"mode": "result", "payload": {"rows": [], "summary": "None."}}, "result", "None."),
                   ({"mode": "result_from_last_read", "summary": "From cursor"}, "result", "From cursor"),
                   ({"mode": "rejected", "attempted": "Write", "payload": "invalid"}, "write", "invalid")]
        packet = {"episode_index": 0, "tree_id": "eval-0", "node_id": 17, "failure": {"aborted": "cancelled"},
                  "reference_sql": ["SELECT 1;"], "turns": [{"turn_index": index, "plan": "inspect", "action": action}
                                                         for index, (action, _, _) in enumerate(actions)]}
        data = report_with({"failed": {"failure": packet["failure"]}})
        data["retained_failures"] = [packet]
        failure, = NurseryReport.from_dict(data).retained_failures
        self.assertEqual(failure.failure_tag, "aborted")
        self.assertEqual(failure.turns, tuple(RecordedTurn(mode, "inspect", text) for _, mode, text in actions))

    def test_bank_reference_turns(self):
        path = ROOT / "artifacts/nursery_bank/eval_three_act_220n.json"
        node = json.loads(path.read_text())["trees"][0]["nodes"][0]
        turns = RecordedTurn.from_reference_steps(node)
        self.assertEqual(turns[0], RecordedTurn("probe", "", "SHOW TABLES;"))
        self.assertEqual([turn.sql_or_payload for turn in turns], [step["payload"] for step in node["reference_steps"]])

    @unittest.skipUnless(CLI.with_name("portia-lab").is_file(), "optional companion portia-lab binary not built")
    def test_live_rust_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            subprocess.run([CLI.with_name("portia-lab"), "nursery", "--self-check", "--episodes", "1", "--branch-factor",
                            "2", "--followup-waves", "1", "--out-json", path], check=True, capture_output=True)
            report = NurseryReport.from_json_path(path)
            nodes = [node for ep in report.episodes for node in ep.nodes]
            self.assertTrue(nodes)
            self.assertTrue(all(node.verdict.passed for node in nodes))


class CompilerBoundaryTests(unittest.TestCase):
    def test_rust_cli_plan_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture, plan = Path(tmp) / "capture.json", Path(tmp) / "plan.json"
            capture.write_text(json.dumps({"model_family": "Qwen/Qwen3.5-0.8B-Base", "activations": {"22": [[0.0]*32]}}))
            result = subprocess.run([CLI, "compile", "--emit-circuit-plan", "--input-json", capture, "--out-json", plan],
                                    check=True, capture_output=True, text=True)
            typed = LoweredCircuitPlan.from_json_path(plan)
            receipt = json.loads(result.stdout)
            self.assertEqual((typed.target_layer, typed.aux_layer), (receipt["target_layer"], receipt["aux_layer"]))
            ledge = typed.shared_induction_ledges[0]
            self.assertEqual(ledge.name, "payload_abstain_refusal_step0")
            self.assertIs(typed.lookup_diode_or_ledge(ledge.name), ledge)
            diode = typed.lookup_diode_or_ledge("result_array_open_diode")
            self.assertIs(diode, typed.payload_diodes.result_array_open_diode)
            self.assertEqual(diode.promote_token_id, json.loads(plan.read_text())["payload_diodes"]["result_array_open_diode"]["promote_token_id"])
            self.assertIsNone(typed.lookup_diode_or_ledge("does_not_exist"))

    def test_capture_sha_aliases_and_projected_fields(self):
        digest = "a3" * 32
        row = {"obligation_id": "orient", "bank_name": "OrientTrunk", "layer": 22,
               "positive_prompt_indices": [0], "negative_prompt_indices": [1]}
        for declarations in ({"activations_safetensors_sha256": digest}, {"sidecar_bytes_sha256": digest},
                             {"lowered_circuit_plan": {"activations_safetensors_sha256": digest}},
                             {"lowered_circuit_plan": {"sidecar_bindings": [{"raw_safetensors_sha256": digest,
                                                                           "logical_capture_sha256": "f"*64}]}}):
            with self.subTest(declarations=declarations):
                meta = CaptureMetadata.from_dict({**declarations, "model_family": "qwen", "checkpoint_revision": "rev",
                                                  "obligations": [row], "row_trajectory_ids": [3, 5]})
                self.assertEqual((meta.model_family, meta.checkpoint_revision, meta.resolved_sidecar_sha256), ("qwen", "rev", digest))
                self.assertEqual(meta.obligations[0].positive_prompt_indices, (0,))
                self.assertEqual(meta.row_trajectory_ids, (3, 5))
        self.assertEqual(CaptureMetadata.from_dict({"activations_safetensors_sha256": digest,
                         "sidecar_bytes_sha256": digest.upper()}).resolved_sidecar_sha256, digest)
        self.assertIsNone(CaptureMetadata.from_dict({"capture_sha256": digest}).resolved_sidecar_sha256)

    def test_capture_reader_rejects_conflicts_and_corruption(self):
        declarations = {"activations_safetensors_sha256": "1"*64,
                        "lowered_circuit_plan": {"sidecar_bindings": [{"raw_safetensors_sha256": "2"*64}]}}
        with self.assertRaises(ValueError) as caught:
            CaptureMetadata.from_dict(declarations)
        for path in ("$.activations_safetensors_sha256", "$.lowered_circuit_plan.sidecar_bindings[0].raw_safetensors_sha256"):
            self.assertIn(path, str(caught.exception))
        for malformed, path in [({"sidecar_bytes_sha256": "broken"}, "sidecar_bytes_sha256"),
                                ({"obligations": [False]}, r"obligations\[0\]"),
                                ({"row_trajectory_ids": [True]}, r"row_trajectory_ids\[0\]")]:
            with self.assertRaisesRegex(ValueError, path):
                CaptureMetadata.from_dict(malformed)

    def test_fisher_rejects_conflicting_declarations_before_opening_sidecar(self):
        from mech_interp.fisher_compiler import load_capture_bundle
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.json"
            path.write_text(json.dumps({"activations_safetensors": "missing", "sidecar_bytes_sha256": "1"*64,
                                        "activations_safetensors_sha256": "2"*64}))
            with self.assertRaisesRegex(ValueError, "activations_safetensors_sha256.*sidecar_bytes_sha256"):
                load_capture_bundle(path)

    def test_manifest_header(self):
        header = CartridgeManifestHeader.from_json_path(ROOT / "artifacts/portia_v3_unified_cartridge_08b_base.json")
        self.assertEqual((header.model_id, header.base_intermediate_size, header.widened_slots),
                         ("Qwen/Qwen3.5-0.8B-Base", 3584, 128))
        self.assertIn("OrientTrunk", header.banks)
        for bad, path in [({}, "base_intermediate_size"), ({"widened_slots": -1}, "widened_slots"),
                          ({"banks": {"OrientTrunk": []}}, "banks.OrientTrunk")]:
            data = {"base_intermediate_size": 2, "widened_slots": 4, **bad} if bad else {}
            with self.assertRaisesRegex(ValueError, path):
                CartridgeManifestHeader.from_dict(data)
