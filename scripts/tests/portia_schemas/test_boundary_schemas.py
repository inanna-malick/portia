"""Cross-language seam tests: Rust emits the plan and the full live nursery receipt."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.portia_schemas import (
    CaptureMetadata, CartridgeManifestHeader, LoweredCircuitPlan, NurseryReport, RecordedTurn,
    settled_assistant_turn_texts,
)


from scripts.tests.mech_interp.fixtures.plan import as_sql_plan, post_think_framing
from scripts.worker_common.checkpoint.cli_binary import try_resolve_portia_cli_binary

ROOT = Path(__file__).resolve().parents[3]

CLI = try_resolve_portia_cli_binary() or ROOT / "target/debug/portia-cli"
LAB = Path(os.environ.get("PORTIA_LAB_BIN") or CLI.with_name("portia-lab"))


def report_with(verdict):
    """Fields projected from a `portia-lab nursery --self-check` v3 node."""
    node = {"node_id": 17, "depth": 0, "user_prompt": "List the available tables.", "lineage": "unbroken",
            "turns": [{"plan": "List tables.", "observation": "", "action": {"mode": "probe", "sql": "SHOW TABLES;"}}],
            "prose_rubric": {"reaction": {"status": "satisfied"}}, "verdict": verdict}
    return {"schema_version": "portia-nursery-report-v3", "model_id": "Qwen/Qwen3.5-0.8B-Base",
            "episodes": [{"episode_index": 0, "tree_id": "eval-0", "nodes": [node]}], "retained_failures": []}


class SqlModeWireTests(unittest.TestCase):
    def test_readouts_require_exact_label_and_distinct_bracket_on_both_vocabularies(self):
        from portia_schemas.sql_modes import (
            MODE_FROM_WIRE, MODE_TOKEN_IDS_QWEN3, MODE_TOKEN_IDS_QWEN35, mode_token_piece, resolve_mode_token_ids,
        )

        self.assertEqual(MODE_FROM_WIRE["Hold"], "Abstain")
        for rejected in ("Abstain", "ABSTAIN", "READ"):
            self.assertNotIn(rejected, MODE_FROM_WIRE)
        for table, expected in (
            (MODE_TOKEN_IDS_QWEN3, (77278, 4457, 20437, 9645, 5714, 22749)),
            (MODE_TOKEN_IDS_QWEN35, (74636, 4310, 19814, 9357, 5536, 22041)),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(tuple(table.values()), expected)
                pieces = {tid: mode_token_piece(mode) for mode, tid in table.items()}
                pieces[60] = "]"

                class Tokenizer:
                    fused = False

                    def encode(self, text, *, add_special_tokens):
                        if self.fused and text == " Hold]":
                            return [11]
                        for tid, piece in pieces.items():
                            if text == piece:
                                return [tid]
                            if text == piece + "]":
                                return [tid, 60]
                        return []

                    def decode(self, ids):
                        return "".join(pieces[tid] for tid in ids)

                tokenizer = Tokenizer()
                self.assertEqual(resolve_mode_token_ids(tokenizer, max(expected) + 1, require_all=True), table)
                tokenizer.fused = True
                self.assertEqual(resolve_mode_token_ids(tokenizer, max(expected) + 1),
                                 {mode: tid for mode, tid in table.items() if mode != "Abstain"})
                with self.assertRaisesRegex(ValueError, "Hold.*standalone bracket"):
                    resolve_mode_token_ids(tokenizer, max(expected) + 1, require_all=True)


class NurseryTests(unittest.TestCase):
    def test_settled_envelope_matches_rust_plan_and_route_bytes(self):
        for mode, label, tag in (("Probe", "Probe", "sql"), ("Read", "Read", "sql"), ("Write", "Write", "sql"),
                                 ("Ask", "Ask", "to_user"), ("Abstain", "Hold", "to_user"), ("Result", "Result", "result")):
            with self.subTest(mode=mode):
                self.assertEqual(settled_assistant_turn_texts(mode, "  Inspect.\r\n", "検査"), (
                    "<|im_start|>assistant\n[MODE:", f" {label}]", "\nPlan:  Inspect.\n",
                    f"<{tag}>\n検査\n", f"</{tag}><|im_end|>\n"))
        self.assertEqual(settled_assistant_turn_texts("Read", " \n", "")[2], "\nPlan:\n")

    def test_outcomes_preserve_grade_rubric_and_lineage(self):
        for wire, kind, passed, failure in (
            ("perfect", "perfect", True, None),
            ({"cleared": {"codes": ["extra_projection"]}}, "cleared", True, None),
            ({"failed": {"failure": "missing_table_read"}}, "failed", False, "missing_table_read"),
            ({"failed": {"failure": {"evaluation": "sqlite error"}}}, "failed", False, "evaluation"),
            ({"failed": {"failure": {"wrong_terminal_mode": {"expected": "Read", "actual": "Ask"}}}},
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

    def test_cleared_requires_a_code(self):
        for allow in (True, False):
            with self.subTest(allow=allow), self.assertRaisesRegex(
                ValueError, r"\$\.episodes\[0\]\.nodes\[0\]\.verdict\.cleared\.codes:"
            ):
                NurseryReport.from_dict(report_with({"cleared": {"codes": []}}), allow_ungraded=allow)

    def test_repeated_keys_rejected_before_field_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            for raw, field in [('{"model_id":0,"model_id":1}', r"\$\.model_id"),
                               (r'{"episodes":[{"nodes":[{"verdict":"failed","\u0076erdict":"perfect"}]}]}',
                                r"\$\.episodes\[0\]\.nodes\[0\]\.verdict"),
                               ('{"unprojected":[{"extra":null,"extra":false}]}', r"\$\.unprojected\[0\]\.extra")]:
                path.write_text(raw)
                with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, field + ": duplicate JSON object key"):
                    NurseryReport.from_json_path(path)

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
        path = ROOT / "artifacts/nursery_bank/eval_development_12n.json"
        node = json.loads(path.read_text())["trees"][0]["nodes"][0]
        turns = RecordedTurn.from_reference_steps(node)
        self.assertEqual(turns[0], RecordedTurn("probe", "", "SHOW TABLES;"))
        self.assertEqual([turn.sql_or_payload for turn in turns], [step["payload"] for step in node["reference_steps"]])

    @unittest.skipUnless(os.environ.get("PORTIA_LAB_BIN") or LAB.is_file(), "optional companion portia-lab binary not built")
    def test_live_rust_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            subprocess.run([LAB, "nursery", "--self-check", "--episodes", "1", "--branch-factor",
                            "2", "--followup-waves", "1", "--out-json", path], check=True, capture_output=True)
            report = NurseryReport.from_json_path(path)
            nodes = [node for ep in report.episodes for node in ep.nodes]
            self.assertTrue(nodes)
            self.assertTrue(all(node.verdict.passed for node in nodes))


class CompilerBoundaryTests(unittest.TestCase):
    def test_rust_cli_plan_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture, plan = Path(tmp) / "capture.json", Path(tmp) / "plan.json"
            from scripts.tests.lab_bridge.test_rust_circuit_plan_seam import write_recipe_snapshot
            write_recipe_snapshot(capture.parent, "Qwen/Qwen3.5-0.8B-Base", 32, 32, 24)
            capture.write_text(json.dumps({"model_family": "Qwen/Qwen3.5-0.8B-Base", "activations": {"22": [[0.0]*32]}}))
            result = subprocess.run([CLI, "compile", "--emit-circuit-plan", "--input-json", capture, "--tokenizer", capture.parent / "tokenizer.json", "--out-json", plan],
                                    check=True, capture_output=True, text=True)
            typed = LoweredCircuitPlan.from_json_path(plan)
            receipt = json.loads(result.stdout)
            self.assertEqual((typed.target_layer, typed.aux_layer), (receipt["target_layer"], receipt["aux_layer"]))
            ledge = typed.shared_induction_ledges[0]
            self.assertEqual(ledge.name, "payload_abstain_refusal_step0")
            self.assertIs(typed.lookup_diode_or_ledge(ledge.name), ledge)
            diode = typed.lookup_diode_or_ledge("result_array_open_diode")
            self.assertIs(diode, typed.payload_diodes.result_array_open_diode)
            self.assertEqual(diode.promote_token_id, json.loads(plan.read_text())["domain_spec"]["payload_diodes"]["result_array_open_diode"]["promote_token_id"])
            self.assertIsNone(typed.lookup_diode_or_ledge("does_not_exist"))

    def test_counterfactual_arms_share_physical_fold(self):
        from scripts.portia_schemas.capture_and_plan import verify_calibration_worlds

        def arm(seed, episode, physical, neutral):
            digest = hashlib.sha256(json.dumps(["calibration_train", seed], separators=(",", ":")).encode()).digest()
            return dict(seed=seed, root_sha256=digest.hex(), world_id=int.from_bytes(digest[:4], "little") | 2**31,
                        episode_index=episode, pack="original", arc="bitemporal_billing", operational_rows=25,
                        projection_baseline={"billing": {"retained_history": False}},
                        physical_sha256=physical * 64, pair_neutral_sha256=neutral * 64)

        def verify(*rows, trajectory_ids=None):
            verify_calibration_worlds(dict(calibration_worlds=list(rows),
                                          row_trajectory_ids=trajectory_ids if trajectory_ids is not None else [
                                              row["world_id"] for row in rows
                                          ]))

        first = arm(122, 3, "a", "b")
        self.assertEqual((first["root_sha256"], first["world_id"]),
                         ("4aca1c693174836979a985d8f858ab893c011360116cbff24a010ed0cfbc4aac", 3910978122))
        twin = dict(first, physical_sha256="c"*64, episode_index=4)
        remittance = dict(first, physical_sha256="d"*64, pair_neutral_sha256="e"*64, episode_index=5,
                          projection_baseline={"billing_remittance": {"allocation": "peer_only"}})
        verify(first, twin, remittance)
        verify_calibration_worlds({"row_trajectory_ids": [7, 8]})  # historical input without physical receipts
        with self.assertRaisesRegex(ValueError, "calibration_worlds.*missing"):
            verify_calibration_worlds({"row_trajectory_ids": [7], "operational_tape": {"schema_version": 2}})
        other = arm(731, 6, "f", "0")
        verify(first, other)
        for changes, reason in [
            ({"seed": 7}, "root digest"),
            ({"world_id": 77}, "trajectory alias"),
            ({"root_sha256": first["root_sha256"].upper()}, "root digest"),
            ({"episode_index": first["episode_index"]}, "duplicate calibration episode"),
            ({"operational_rows": 0}, "nonzero"),
            ({"operational_rows": 26}, "conflicting pack, arc"),
            ({"pack": "journal"}, "conflicting pack, arc"),
            ({"arc": "dispatch_watermark"}, "canonical arc"),
            ({"projection_baseline": {"billing": {}, "rollup": {}}}, "exactly one enum"),
            ({"projection_baseline": {"billing": {}}}, "populated projection"),
            ({"arc": "dispatch_watermark", "projection_baseline": {"dispatch": {"observed_miss": False}}},
             "conflicting pack, arc"),
            ({"projection_baseline": {"billing": {"retained_history": True}}}, "projection family"),
            ({"pair_neutral_sha256": "9"*64}, "projection family"),
            ({"physical_sha256": "X"*64}, "canonical SHA-256"),
        ]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, reason):
                verify(first, dict(twin, **changes))
        for name, clone in [("physical_sha256", first["physical_sha256"]),
                            ("pair_neutral_sha256", first["pair_neutral_sha256"]),
                            ("physical_sha256", first["pair_neutral_sha256"])]:
            with self.subTest(name=name, clone=clone), self.assertRaisesRegex(ValueError, "same physical SQL world"):
                verify(first, dict(other, **{name: clone}))
        with self.assertRaisesRegex(ValueError, "row folds"):
            verify(first, trajectory_ids=[7])
        with self.assertRaisesRegex(ValueError, "root_sha256.*missing"):
            verify({k:v for k,v in first.items() if k != "root_sha256"})
        # Distinct real roots sharing the 31-bit trajectory alias.
        collide = [arm(8028, 7, "1", "2"), arm(38445, 8, "3", "4")]
        self.assertEqual([r["world_id"] for r in collide], [3074061003]*2)
        with self.assertRaisesRegex(ValueError, "collide"):
            verify(*collide)

    def test_root_receipt_checked_by_header_and_verified_fisher_sidecar_readers(self):
        import torch
        from safetensors.torch import save_file
        from mech_interp.circuit_gpu_fitter.fisher.capture import load_capture_bundle, _verify_preloaded_bundle_provenance

        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / "capture.json"
            sidecar = Path(tmp) / "fixture.safetensors"
            save_file({"activations.0": torch.tensor([[1., 2.]])}, sidecar)
            receipt = dict(root_sha256="4aca1c693174836979a985d8f858ab893c011360116cbff24a010ed0cfbc4aac",
                           world_id=3910978122, seed=122, pack="journal", episode_index=0, operational_rows=4,
                           arc="bitemporal_billing", projection_baseline={"billing": {"retained_history": False}},
                           physical_sha256="1"*64, pair_neutral_sha256="2"*64)
            header = dict(row_trajectory_ids=[receipt["world_id"]], calibration_worlds=[receipt],
                          activations_safetensors=sidecar.name, activations_safetensors_sha256=hashlib.sha256(sidecar.read_bytes()).hexdigest())
            capture.write_text(json.dumps(header))
            bundle = load_capture_bundle(capture)
            self.assertEqual(CaptureMetadata.from_json_path(capture).row_trajectory_ids, (receipt["world_id"],))
            _verify_preloaded_bundle_provenance(capture, *bundle)
            receipt["root_sha256"] = "0"*64
            capture.write_text(json.dumps(header))
            for read in (lambda: CaptureMetadata.from_json_path(capture), lambda: load_capture_bundle(capture),
                         lambda: _verify_preloaded_bundle_provenance(capture, *bundle)):
                with self.assertRaisesRegex(ValueError, "root_sha256"):
                    read()

    def test_capture_sha_aliases_and_projected_fields(self):
        digest = "a3" * 32
        row = {"obligation_id": "orient", "bank_name": "OrientTrunk", "layer": 22,
               "positive_prompt_indices": [0], "negative_prompt_indices": [1]}
        for declarations in ({"activations_safetensors_sha256": digest}, {"sidecar_bytes_sha256": digest},
                             {"lowered_circuit_plan": as_sql_plan({}, sidecar_bindings=[{
                                 "sidecar_rel_path": "rows.st", "raw_safetensors_sha256": digest,
                                 "logical_capture_sha256": "f"*64}])}):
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
                        "lowered_circuit_plan": as_sql_plan({}, sidecar_bindings=[{"sidecar_rel_path": "rows.st",
                        "raw_safetensors_sha256": "2"*64, "logical_capture_sha256": "f"*64}])}
        with self.assertRaises(ValueError) as caught:
            CaptureMetadata.from_dict(declarations)
        for path in ("$.activations_safetensors_sha256", "$.lowered_circuit_plan.sidecar_bindings[0].raw_safetensors_sha256"):
            self.assertIn(path, str(caught.exception))
        for malformed, path in [({"sidecar_bytes_sha256": "broken"}, "sidecar_bytes_sha256"),
                                ({"obligations": [False]}, r"obligations\[0\]"),
                                ({"row_trajectory_ids": [True]}, r"row_trajectory_ids\[0\]")]:
            with self.assertRaisesRegex(ValueError, path):
                CaptureMetadata.from_dict(malformed)

    def test_capture_rejects_conflicting_declarations_from_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.json"
            path.write_text(json.dumps({"activations_safetensors": "missing", "sidecar_bytes_sha256": "1"*64,
                                        "activations_safetensors_sha256": "2"*64}))
            with self.assertRaisesRegex(ValueError, "activations_safetensors_sha256.*sidecar_bytes_sha256"):
                CaptureMetadata.from_json_path(path)

    def test_plan_requires_finite_floats_and_u32_tokens(self):
        diode = {"promote_token_id": 0, "suppress_token_ids": [0xFFFF_FFFF], "suppress_weight": 1.0,
                 "base_amp": 2, "fork_token_offset": 0, "min_span_tokens": 2}
        plan = {"target_layer": 22,
                "turn_framing": post_think_framing(),
                "payload_diodes": {"close_token_id": 7, "include_closers": True, "base_payload_beta": 0.5, "result_array_open_diode": diode}}
        self.assertEqual(LoweredCircuitPlan.from_dict(as_sql_plan(plan)).payload_diodes.result_array_open_diode.suppress_token_ids,
                         (0xFFFF_FFFF,))
        for field, values, suffix in [
            ("suppress_weight", [float("nan"), float("inf"), float("-inf"), 10**400], ""),
            ("promote_token_id", [-1, 2**32, True, 1.0], ""),
            ("suppress_token_ids", [[0, -1], [0, 2**32]], r"\[1\]"),
        ]:
            for value in values:
                plan["payload_diodes"]["result_array_open_diode"] = {**diode, field: value}
                with self.subTest(field=field, value=value), self.assertRaisesRegex(
                    ValueError, r"\$\.domain_spec\.payload_diodes\.result_array_open_diode\." + field + suffix + ":"
                ):
                    LoweredCircuitPlan.from_dict(as_sql_plan(plan))

    def test_postthink_framing_requires_plan_fields(self):
        plan = {"target_layer": 0,
                "turn_framing": post_think_framing(),
                "payload_diodes": {"close_token_id": 9, "include_closers": False, "base_payload_beta": 1}}
        self.assertIsNone(LoweredCircuitPlan.from_dict(as_sql_plan(plan)).lookup_diode_or_ledge("readonly_plan_step0_diode"))
        del plan["turn_framing"]["step_zero_induction_ledges"]
        with self.assertRaisesRegex(ValueError, "step_zero_induction_ledges"):
            LoweredCircuitPlan.from_dict(as_sql_plan(plan))

    def test_manifest_bank_keys_match_canonical_worker_spellings(self):
        from scripts.worker_common import banks as worker

        keys = ["Base", "OrientTrunk", "Prefill:Schema", "Prefill:User", "Prefill:ToolObs",
                "Prefill:ToolObsError",
                *(f"{prefix}:{mode}" for prefix in ("ModePlan", "ModePayload")
                  for mode in ("Read", "Write", "Ask", "Abstain", "Result", "Probe")),
                *(f"ExoRole:{role}" for role in ("coordinator", "spec_tester", "implementer", "reviewer")),
                *(f"{prefix}:{channel}" for prefix in ("ExoPlan", "ExoPayload") for channel in worker.EXO_13_CHANNELS),
                "UnifiedStatic", "role:implementer", "ExoRole:spectester", "ExoPayload:RG", "ModePlan:READ",
                " Base", "Prefill:User ", "ModePlan:Other", "", "unknown"]
        for key in keys:
            with self.subTest(key=key):
                try:
                    canonical = worker.canonical_manifest_bank(key) == key
                except ValueError:
                    canonical = False
                manifest = {"base_intermediate_size": 1, "widened_slots": 0, "banks": {key: {}}}
                if canonical:
                    self.assertEqual(CartridgeManifestHeader.from_dict(manifest).banks, (key,))
                else:
                    with self.assertRaisesRegex(ValueError, "expected a canonical WireBankKey"):
                        CartridgeManifestHeader.from_dict(manifest)

    def test_manifest_layer_keys_match_worker(self):
        from scripts.worker_common import banks as worker

        for key in ("0", "1", "999", "1023", "1024", "1025", "00", "01", "0001", "-1", "+0", " 0", "２", "1@2", "", 0):
            with self.subTest(key=key):
                manifest = {"base_intermediate_size": 1, "widened_slots": 0, "banks": {"Base": {key: []}}}
                if worker._is_canonical_layer_key(key):
                    self.assertEqual(CartridgeManifestHeader.from_dict(manifest).banks, ("Base",))
                else:
                    with self.assertRaisesRegex(ValueError, r"\$\.banks\.Base\..*: expected a canonical decimal layer key"):
                        CartridgeManifestHeader.from_dict(manifest)

    def test_runtime_import_is_stdlib_only(self):
        subprocess.run([sys.executable, "-IS", "-c",
                        "import sys; sys.path.insert(0, sys.argv[1]); import portia_schemas; "
                        "assert 'torch' not in sys.modules and 'worker_common' not in sys.modules", str(ROOT / "scripts")],
                       check=True)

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
