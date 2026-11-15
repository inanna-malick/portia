#!/usr/bin/env python3
"""Offline unit tests for Wave-3 centralized `portia_qwen_stdio_worker.py` invariants."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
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
    def test_explicit_cartridge_resolution_centralized_in_rust(self) -> None:
        self.assertFalse(hasattr(worker_mod, "_DEFAULT_FAMILY_CARTRIDGES"))
        self.assertFalse(hasattr(worker_mod, "_FALLBACK_FAMILY_CARTRIDGES"))
        self.assertFalse(hasattr(worker_mod, "_cartridge_matches_family"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = root / "artifacts"
            artifacts.mkdir()
            cart_file = artifacts / "portia_v3_unified_cartridge_08b_base.json"
            cart_file.write_text(json.dumps({"model_id": "Qwen/Qwen3.5-0.8B-Base"}), encoding="utf-8")

            with patch.dict(os.environ, {"PORTIA_CARTRIDGE_JSON": ""}, clear=False):
                # Omitted or "none" -> None (unpatched Base W_0; Rust passes explicit --cartridge-json):
                self.assertIsNone(worker_mod.select_cartridge(None, root))
                self.assertIsNone(worker_mod.select_cartridge("none", root))
                self.assertIsNone(worker_mod.select_cartridge("NONE", root))

                # Explicit relative or absolute path resolves cleanly:
                self.assertEqual(
                    worker_mod.select_cartridge("artifacts/portia_v3_unified_cartridge_08b_base.json", root),
                    cart_file,
                )
                self.assertEqual(worker_mod.select_cartridge(str(cart_file), root), cart_file)

                # Nonexistent explicit path raises MissingCartridge immediately:
                with self.assertRaises(worker_mod.MissingCartridge):
                    worker_mod.select_cartridge("artifacts/does_not_exist.json", root)

            # $PORTIA_CARTRIDGE_JSON is honored when explicit CLI arg is omitted:
            with patch.dict(os.environ, {"PORTIA_CARTRIDGE_JSON": str(cart_file)}, clear=False):
                self.assertEqual(worker_mod.select_cartridge(None, root), cart_file)
            with patch.dict(os.environ, {"PORTIA_CARTRIDGE_JSON": "none"}, clear=False):
                self.assertIsNone(worker_mod.select_cartridge(None, root))

    def test_cartridge_family_accepts_header_compat_and_model_id_and_rejects_conflicts(self) -> None:
        self.assertEqual(
            worker_mod.cartridge_family({"header": {"model_family": "Qwen/Qwen3.5-2B-Base"}}),
            "Qwen/Qwen3.5-2B-Base",
        )
        self.assertEqual(
            worker_mod.cartridge_family(
                {"checkpoint_compatibility": {"canonical_model_family": "Qwen/Qwen3.5-4B-Base"}}
            ),
            "Qwen/Qwen3.5-4B-Base",
        )
        self.assertEqual(
            worker_mod.cartridge_family(
                {"header": {"checkpoint_compatibility": {"canonical_model_family": "Qwen/Qwen3.5-0.8B"}}}
            ),
            "Qwen/Qwen3.5-0.8B",
        )
        self.assertEqual(
            worker_mod.cartridge_family({"model_id": "Qwen/Qwen3.5-0.8B-Base"}),
            "Qwen/Qwen3.5-0.8B-Base",
        )

        # Missing cartridge family (`None`) is strictly rejected unless override=True:
        with self.assertRaises(worker_mod.CartridgeModelMismatch):
            worker_mod.validate_model_identity({}, "Qwen/Qwen3.5-0.8B-Base", "cart.json", override=False)
        self.assertIsNone(
            worker_mod.validate_model_identity({}, "Qwen/Qwen3.5-0.8B-Base", "cart.json", override=True)
        )

        # Base <-> Post-trained mismatch is strictly rejected unless override=True:
        post_raw = {"checkpoint_compatibility": {"canonical_model_family": "Qwen/Qwen3.5-0.8B"}}
        with self.assertRaises(worker_mod.CartridgeModelMismatch):
            worker_mod.validate_model_identity(post_raw, "Qwen/Qwen3.5-0.8B-Base", "cart.json", override=False)
        self.assertEqual(
            worker_mod.validate_model_identity(post_raw, "Qwen/Qwen3.5-0.8B-Base", "cart.json", override=True),
            "Qwen/Qwen3.5-0.8B",
        )

        # Conflicting metadata across header / checkpoint_compatibility / model_id is never overridable:
        conflicting = {
            "checkpoint_compatibility": {"canonical_model_family": "Qwen/Qwen3.5-0.8B"},
            "model_id": "Qwen/Qwen3.5-0.8B-Base",
        }
        with self.assertRaises(ValueError):
            worker_mod.validate_model_identity(conflicting, "Qwen/Qwen3.5-0.8B", "cart.json", override=True)

    def test_canonical_wire_banks_reject_legacy_aliases_and_report_mode(self) -> None:
        self.assertIsNone(worker_mod._canonicalize_mode_token("REPORT"))
        for canonical in (
            "UnifiedStatic",
            "Base",
            "OrientTrunk",
            "Prefill:Schema",
            "Prefill:User",
            "Prefill:ToolObs",
            "ModePlan:Probe",
            "ModePayload:Read",
            "ModePayload:Result",
        ):
            self.assertEqual(worker_mod.canonical_manifest_bank(canonical), canonical)

        for legacy_alias in (
            "ORIENT_TRUNK",
            "UNIFIED_STATIC",
            "PERMANENT_STATIC",
            "PERMANENTSTATIC",
            "Prefill:AUTHORITATIVESCHEMA",
            "Prefill:AuthoritativeSchema",
            "Prefill:PROMPT",
            "Prefill:Prompt",
            "Prefill:TOOL_OBS",
            "Prefill:OBSERVATION",
            "Prefill:TOOLRESPONSE",
            "ModePayload:Report",
            "ModePlan:REPORT",
        ):
            with self.assertRaises(ValueError, msg=f"expected {legacy_alias!r} to be rejected"):
                worker_mod.canonical_manifest_bank(legacy_alias)

        self.assertEqual(worker_mod.normalize_bank_key({"PrefillSegment": "Schema"}), "Prefill:Schema")
        self.assertEqual(worker_mod.normalize_bank_key({"PrefillSegment": "User"}), "Prefill:User")
        self.assertEqual(worker_mod.normalize_bank_key({"PrefillSegment": "ToolObs"}), "Prefill:ToolObs")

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
            "checkpoint_compatibility": {"canonical_model_family": "Qwen/Qwen3.5-0.8B-Base"},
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
        cart_paths = sorted((REPO_ROOT / "artifacts").glob("*cartridge*.json"))
        self.assertEqual(
            [p.name for p in cart_paths],
            [
                "garak_08b_static_cartridge.json",
                "portia_v3_unified_cartridge_08b_base.json",
                "portia_v3_unified_cartridge_2b_base.json",
                "portia_v3_unified_cartridge_4b_base.json",
            ],
        )
        for cart_path in cart_paths:
            raw = json.loads(cart_path.read_text(encoding="utf-8"))
            fam = worker_mod.cartridge_family(raw)
            self.assertIsNotNone(fam, f"{cart_path.name} must declare canonical family")
            base_m = int(raw["base_intermediate_size"])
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

    def test_worker_self_test_and_tables_wire_protocol(self) -> None:
        summary = worker_mod.run_self_test()
        self.assertEqual(summary["status"], "OK")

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

    def test_quote_aware_close_tag_scanner_ignores_quoted_tags(self) -> None:
        self.assertFalse(worker_mod._has_completed_close_tag_outside_literals("SELECT '</sql>'", "</sql>"))
        self.assertFalse(worker_mod._has_completed_close_tag_outside_literals("SELECT '</sql>';", "</sql>"))
        self.assertFalse(
            worker_mod._has_completed_close_tag_outside_literals("SELECT 'it''s </sql> fine';", "</sql>")
        )
        self.assertFalse(worker_mod._has_completed_close_tag_outside_literals("   </sql>", "</sql>"))
        self.assertTrue(
            worker_mod._has_completed_close_tag_outside_literals("SELECT '</sql>';\n</sql>  ", "</sql>")
        )

    def test_unknown_op_and_deleted_legacy_ops_return_typed_unknown_op_and_arch_forwarded(self) -> None:
        class ArchStubEngine:
            runtime_provenance = {"resolved_model_family": "Qwen/Qwen3.5-0.8B-Base"}
            _last_step_token_ids = [7]

            def __init__(self) -> None:
                self.weight_geom_calls: list[dict[str, object]] = []

            def extract_compiler_weight_geometry(
                self,
                qk_attn_layers: object = None,
                deltanet_layers: object = None,
                *,
                target_layer: object = None,
                token_ids: object = None,
                protected_token_ids: object = None,
                qk_head_partitions: object = None,
            ) -> dict[str, object]:
                self.weight_geom_calls.append(
                    {
                        "qk_attn_layers": qk_attn_layers,
                        "deltanet_layers": deltanet_layers,
                        "target_layer": target_layer,
                        "token_ids": token_ids,
                        "protected_token_ids": protected_token_ids,
                        "qk_head_partitions": qk_head_partitions,
                    }
                )
                return {"d_model": 8, "base_intermediate_size": 16}

            def close(self) -> None:
                pass

        stub = ArchStubEngine()
        rpc_lines = [
            json.dumps({"op": "step_token", "bank": "Base", "pen": "PayloadPen", "phase": "PayloadBody"}),
            json.dumps({"op": "capture_activations", "layers": [1], "sequences": []}),
            json.dumps({"op": "reset_task"}),
            json.dumps({"op": "bogus_op"}),
            json.dumps(
                {
                    "op": "extract_compiler_weight_geometry",
                    "target_layer": 22,
                    "token_ids": [5140, 18104],
                    "qk_attn_layers": [23],
                    "deltanet_layers": [21, 22],
                    "protected_token_ids": [60, 198],
                    "qk_head_partitions": {"23": {"pos_heads": [0], "neg_heads": [1], "set_heads": [2], "where_heads": [3]}},
                }
            ),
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
        self.assertEqual(
            responses[:4],
            [
                {"status": "unknown_op", "op": "step_token"},
                {"status": "unknown_op", "op": "capture_activations"},
                {"status": "unknown_op", "op": "reset_task"},
                {"status": "unknown_op", "op": "bogus_op"},
            ],
        )
        self.assertEqual(responses[4]["status"], "weight_geometry")
        self.assertEqual(
            stub.weight_geom_calls,
            [
                {
                    "qk_attn_layers": [23],
                    "deltanet_layers": [21, 22],
                    "target_layer": 22,
                    "token_ids": [5140, 18104],
                    "protected_token_ids": [60, 198],
                    "qk_head_partitions": {
                        "23": {"pos_heads": [0], "neg_heads": [1], "set_heads": [2], "where_heads": [3]}
                    },
                }
            ],
        )


if __name__ == "__main__":
    unittest.main()
