#!/usr/bin/env python3
"""Offline unit tests for annealed `portia_qwen_stdio_worker.py` v2 invariants."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import portia_qwen_stdio_worker as worker_mod  # noqa: E402


def _make_slot_entry(slot_lo: int = 8, slot_hi: int = 9, d_model: int = 8) -> dict[str, object]:
    span = slot_hi - slot_lo
    return {
        "slot_lo": slot_lo,
        "slot_hi": slot_hi,
        "w_gate": [[1.0] * d_model for _ in range(span)],
        "w_up": [[1.0] * d_model for _ in range(span)],
        "w_down": [[0.5] * span for _ in range(d_model)],
    }


class QwenStdioWorkerAnnealTests(unittest.TestCase):
    def test_no_fallback_cartridges_or_none_family_match(self) -> None:
        self.assertFalse(hasattr(worker_mod, "_FALLBACK_FAMILY_CARTRIDGES"))
        self.assertFalse(hasattr(worker_mod, "_cartridge_matches_family"))
        self.assertEqual(
            worker_mod._DEFAULT_FAMILY_CARTRIDGES,
            {
                "Qwen/Qwen3.5-0.8B": "portia_v3_unified_cartridge_08b.json",
                "Qwen/Qwen3.5-2B": "portia_v3_unified_cartridge_2b.json",
                "Qwen/Qwen3.5-4B": "portia_v3_unified_cartridge_4b.json",
                "Qwen/Qwen3.5-9B": "portia_v3_unified_cartridge_9b.json",
                "Qwen/Qwen3.5-0.8B-Base": "portia_v3_unified_cartridge_08b_base.json",
                "Qwen/Qwen3.5-2B-Base": "portia_v3_unified_cartridge_2b_base.json",
                "Qwen/Qwen3.5-4B-Base": "portia_v3_unified_cartridge_4b_base.json",
                "Qwen/Qwen3.5-9B-Base": "portia_v3_unified_cartridge_9b_base.json",
            },
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = root / "artifacts"
            artifacts.mkdir()
            # Legacy post-trained / un-suffixed file must NEVER be picked up by 0.8B or 0.8B-Base!
            (artifacts / "portia_v3_unified_cartridge.json").write_text(
                json.dumps({"model_id": "Qwen/Qwen3.5-0.8B-Base"}),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"PORTIA_CARTRIDGE_JSON": ""}, clear=False):
                with self.assertRaises(worker_mod.MissingCartridge):
                    worker_mod.select_cartridge(None, "Qwen/Qwen3.5-0.8B-Base", root)
                with self.assertRaises(worker_mod.MissingCartridge):
                    worker_mod.select_cartridge(None, "Qwen/Qwen3.5-0.8B", root)

                base_file = artifacts / "portia_v3_unified_cartridge_08b_base.json"
                base_file.write_text(
                    json.dumps({"model_id": "Qwen/Qwen3.5-0.8B-Base"}),
                    encoding="utf-8",
                )
                self.assertEqual(
                    worker_mod.select_cartridge(None, "Qwen/Qwen3.5-0.8B-Base", root),
                    base_file,
                )
                # Post-trained 0.8B still refuses to fall back to 08b_base!
                with self.assertRaises(worker_mod.MissingCartridge):
                    worker_mod.select_cartridge(None, "Qwen/Qwen3.5-0.8B", root)

    def test_validate_model_identity_rejects_none_and_cross_family_without_override(self) -> None:
        # Missing cartridge family (`None`) is strictly rejected unless override=True:
        with self.assertRaises(worker_mod.CartridgeModelMismatch):
            worker_mod.validate_model_identity({}, "Qwen/Qwen3.5-0.8B-Base", "cart.json", override=False)
        self.assertIsNone(
            worker_mod.validate_model_identity({}, "Qwen/Qwen3.5-0.8B-Base", "cart.json", override=True)
        )

        # Base <-> Post-trained mismatch is strictly rejected unless override=True:
        post_raw = {"model_id": "Qwen/Qwen3.5-0.8B"}
        with self.assertRaises(worker_mod.CartridgeModelMismatch):
            worker_mod.validate_model_identity(post_raw, "Qwen/Qwen3.5-0.8B-Base", "cart.json", override=False)
        self.assertEqual(
            worker_mod.validate_model_identity(post_raw, "Qwen/Qwen3.5-0.8B-Base", "cart.json", override=True),
            "Qwen/Qwen3.5-0.8B",
        )
        self.assertEqual(
            worker_mod.validate_model_identity(post_raw, "Qwen/Qwen3.5-0.8B", "cart.json", override=False),
            "Qwen/Qwen3.5-0.8B",
        )

        # Schema conflict inside header vs model_id is never overridable:
        conflicting = {"header": {"model_family": "Qwen/Qwen3.5-0.8B"}, "model_id": "Qwen/Qwen3.5-0.8B-Base"}
        with self.assertRaises(ValueError):
            worker_mod.validate_model_identity(conflicting, "Qwen/Qwen3.5-0.8B", "cart.json", override=True)

    def test_report_mode_alias_deleted(self) -> None:
        self.assertIsNone(worker_mod._canonicalize_mode_token("REPORT"))
        self.assertIsNone(worker_mod._canonicalize_mode_token("report", prefix="ModePlan"))
        with self.assertRaises(ValueError):
            worker_mod.canonical_manifest_bank("ModePayload:Report")
        with self.assertRaises(ValueError):
            worker_mod.canonical_manifest_bank("ModePlan:REPORT")
        for mode in ("PROBE", "READ", "ASK", "WRITE", "RESULT", "ABSTAIN"):
            self.assertEqual(
                worker_mod.canonical_manifest_bank(f"ModePayload:{mode}"),
                f"ModePayload:{mode.capitalize()}",
            )

    def test_pre_banks_top_level_layer_maps_ignored_and_rejected_when_empty(self) -> None:
        entry = _make_slot_entry(8, 9, 8)
        legacy_top_level_only = {
            "model_id": "Qwen/Qwen3.5-0.8B-Base",
            "base_intermediate_size": 8,
            "widened_slots": 4,
            "OrientTrunk": {"1": [entry]},
        }
        with self.assertRaisesRegex(ValueError, "Empty executable cartridge"):
            worker_mod.validate_bundle_tensors(
                legacy_top_level_only, d_model=8, base_m=8, num_layers=4
            )
        self.assertEqual(worker_mod.LiveQwen35Engine._iter_bundle_layers(legacy_top_level_only), [])

        valid_v2 = {
            "model_id": "Qwen/Qwen3.5-0.8B-Base",
            "base_intermediate_size": 8,
            "widened_slots": 4,
            "banks": {"OrientTrunk": {"1": [entry]}},
            "permanent_static": {"0": [_make_slot_entry(9, 10, 8)]},
        }
        worker_mod.validate_bundle_tensors(valid_v2, d_model=8, base_m=8, num_layers=4)
        self.assertEqual(
            worker_mod.LiveQwen35Engine._iter_bundle_layers(valid_v2),
            [("OrientTrunk", "1", [entry])],
        )

    def test_checked_in_artifacts_pass_strict_v2_bundle_validation(self) -> None:
        checked = 0
        for cart_path in sorted((REPO_ROOT / "artifacts").glob("*cartridge*.json")):
            raw = json.loads(cart_path.read_text(encoding="utf-8"))
            fam = worker_mod.cartridge_family(raw)
            self.assertIsNotNone(fam, f"{cart_path.name} must declare canonical family")
            base_m = int(raw["base_intermediate_size"])
            # Infer d_model and min layers from first slot entry:
            first_entry = None
            max_layer = 0
            for layers in list((raw.get("banks") or {}).values()) + [raw.get("permanent_static") or {}]:
                for lk, entries in layers.items():
                    max_layer = max(max_layer, int(lk))
                    if first_entry is None and entries:
                        first_entry = entries[0]
            assert first_entry is not None
            d_model = len(first_entry["w_down"])
            worker_mod.validate_bundle_tensors(
                raw, d_model=d_model, base_m=base_m, num_layers=max(28, max_layer + 2)
            )
            checked += 1
        self.assertGreaterEqual(checked, 5)

    def test_worker_self_test_and_tables_wire_protocol(self) -> None:
        summary = worker_mod.run_self_test()
        self.assertEqual(summary["status"], "OK")

        # Verify stdio JSON-RPC loop cleanly handles `tables`-only schema payloads across
        # `reset_session`, `begin_task`, `prefill`, and `sample_token` with zero `table_name`/`columns`:
        class StubEngine:
            runtime_provenance = {"resolved_model_family": "Qwen/Qwen3.5-0.8B-Base"}
            _last_step_token_ids = [42]

            def __init__(self) -> None:
                self.events: list[str] = []

            def reset_session(self) -> None:
                self.events.append("reset_session")

            def reset_task_execution_state(self) -> None:
                self.events.append("begin_task")

            def _capture_layer_pre_mlp(self, _layer: object, fn: object) -> tuple[object, None]:
                return fn(), None  # type: ignore[operator]

            def prefill(self, bank: str, _pen: str, text: str, *, reset_kv: bool = False) -> list[int]:
                self.events.append(f"prefill:{bank}:{reset_kv}:{len(text)}")
                return [1, 2, 3]

            def mount_grammar_cartridge(self, _spec: object) -> None:
                self.events.append("mount_grammar")

            def sample_token(self, bank: str, _pen: str, phase: str, _allowed: object, _gspec: object) -> tuple[int, str]:
                self.events.append(f"sample:{bank}:{phase}")
                return 42, "SELECT"

            def close(self) -> None:
                self.events.append("close")

        stub = StubEngine()
        tables_payload = [
            {
                "table_name": "incidents",
                "columns": [{"name": "id", "col_type": "INTEGER"}],
            }
        ]
        rpc_lines = [
            json.dumps({"op": "reset_session", "tables": tables_payload}),
            json.dumps({"op": "begin_task", "tables": tables_payload}),
            json.dumps({"op": "prefill", "bank": "Base", "pen": "HarnessPen", "text": "hi", "tables": tables_payload}),
            json.dumps({"op": "sample_token", "bank": "ModePayload:Read", "pen": "PayloadPen", "phase": "PayloadBody", "tables": tables_payload}),
        ]
        stdout_buf = io.StringIO()
        with (
            patch.object(sys, "argv", ["portia_qwen_stdio_worker.py", "--model-path", "Qwen/Qwen3.5-0.8B-Base"]),
            patch.object(worker_mod, "LiveQwen35Engine", return_value=stub),
            patch.object(sys, "stdin", io.StringIO("\n".join(rpc_lines) + "\n")),
            patch.object(sys, "stdout", stdout_buf),
        ):
            rc = worker_mod.main()
        self.assertEqual(rc, 0)
        responses = [json.loads(line) for line in stdout_buf.getvalue().splitlines() if line.strip()]
        self.assertEqual([r["status"] for r in responses], ["prefilled", "prefilled", "prefilled", "sampled_token"])
        self.assertEqual(
            stub.events,
            ["reset_session", "begin_task", "prefill:Base:False:2", "sample:ModePayload:Read:PayloadBody", "close"],
        )


if __name__ == "__main__":
    unittest.main()
