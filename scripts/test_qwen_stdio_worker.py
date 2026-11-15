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
            "UnifiedStatic",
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

        available = {"OrientTrunk": {}, "ModePayload:Read": {}, "ModePlan:Probe": {}}
        self.assertEqual(worker_mod.resolve_fallback_bank_key("ModePlan:Probe", available), "ModePlan:Probe")
        self.assertEqual(worker_mod.resolve_fallback_bank_key("ModePlan:Read", available), "Base")
        self.assertEqual(worker_mod.resolve_fallback_bank_key({"ModePlan": "Read"}, available), "Base")
        self.assertEqual(worker_mod.resolve_fallback_bank_key("ModePayload:Write", available), "Base")
        self.assertEqual(worker_mod.resolve_fallback_bank_key("Prefill:Schema", available), "Base")
        self.assertEqual(worker_mod.resolve_fallback_bank_key("OrientTrunk", {}), "Base")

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

    def test_dead_python_quote_scanner_and_interrupt_traps_removed_and_runtime_metadata_reports_banks(self) -> None:
        self.assertFalse(hasattr(worker_mod, "_sql_has_unclosed_quote"))
        self.assertFalse(hasattr(worker_mod, "_has_completed_close_tag_outside_literals"))
        self.assertFalse(hasattr(worker_mod.LiveQwen35Engine, "evaluate_latent_interrupt_traps"))

        class MetadataStubEngine:
            runtime_provenance = {"resolved_model_family": "Qwen/Qwen3.5-0.8B-Base"}
            cartridges = {"Base": {}, "OrientTrunk": {}, "ModePayload:Read": {}}

            def close(self) -> None:
                pass

        stdout_buf = io.StringIO()
        with (
            patch.object(sys, "argv", ["portia_qwen_stdio_worker.py", "--model-path", "Qwen/Qwen3.5-0.8B-Base"]),
            patch.object(worker_mod, "LiveQwen35Engine", return_value=MetadataStubEngine()),
            patch.object(sys, "stdin", io.StringIO(json.dumps({"op": "runtime_metadata"}) + "\n")),
            patch.object(sys, "stdout", stdout_buf),
        ):
            self.assertEqual(worker_mod.main(), 0)
        resp = json.loads(stdout_buf.getvalue().strip())
        self.assertEqual(resp["status"], "runtime_metadata")
        self.assertEqual(resp["available_banks"], ["ModePayload:Read", "OrientTrunk"])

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

    def test_mode_plan_fallback_strictly_resolves_to_base_never_mode_payload(self) -> None:
        available = {
            "Base": {},
            "OrientTrunk": {},
            "ModePayload:Read": {},
            "ModePayload:Write": {},
            "ModePayload:Probe": {},
        }
        for mode in ("Read", "Write", "Probe", "Ask", "Result", "Abstain"):
            self.assertEqual(
                worker_mod.resolve_fallback_bank_key(f"ModePlan:{mode}", available),
                "Base",
                f"ModePlan:{mode} absent from available_banks must fall back to Base, never ModePayload:{mode}",
            )
            self.assertEqual(
                worker_mod.resolve_fallback_bank_key({"ModePlan": mode}, available),
                "Base",
            )
        self.assertEqual(worker_mod.resolve_fallback_bank_key("ModePayload:Ask", available), "Base")
        self.assertEqual(worker_mod.resolve_fallback_bank_key("Prefill:ToolObs", available), "Base")

    def test_on_policy_plan_capture_consumes_closing_bracket_tid_60_under_orient_trunk(self) -> None:
        import torch

        class MockLayer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.post_attention_layernorm = torch.nn.Identity()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.post_attention_layernorm(x)

        class MockBackbone(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = torch.nn.ModuleList([MockLayer(), MockLayer()])

        class MockCausalLM(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = MockBackbone()

        class MockTokenizer:
            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                if text == " READ]":
                    return [5140, 60]
                if text == "\nPlan:":
                    return [198, 2500]
                return [10]

        eng = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
        eng.model = MockCausalLM()
        eng.tokenizer = MockTokenizer()
        eng.cartridges = {"Base": {}, "OrientTrunk": {"1": []}}
        eng.active_ll_matcher = None
        eng._active_grammar_span_key = None

        events: list[tuple[str, str, object]] = []
        plan_step_seq = iter([(301, " check"), (302, " rows"), (198, "\n")])

        def _fake_prefill(bank: str, _pen: str, text: str, *, reset_kv: bool = False) -> list[int]:
            events.append(("prefill", bank, text))
            x = torch.full((1, 2, 4), 1.5, dtype=torch.float32)
            eng.model.model.layers[1](x)
            return [1, 2]

        def _fake_consume(bank: str, tid: int) -> None:
            events.append(("consume", bank, int(tid)))
            val = 6.0 if int(tid) == 60 else 2.5
            x = torch.full((1, 1, 4), val, dtype=torch.float32)
            eng.model.model.layers[1](x)

        def _fake_sample(bank: str, _pen: str, phase: str, grammar_spec: object = None, **_kw: object) -> tuple[int, str]:
            events.append(("sample", bank, (phase, grammar_spec)))
            return next(plan_step_seq)

        eng.reset_session = lambda: events.append(("reset", "Base", None))  # type: ignore[method-assign]
        eng.prefill = _fake_prefill  # type: ignore[method-assign]
        eng.consume_token = _fake_consume  # type: ignore[method-assign]
        eng.sample_token = _fake_sample  # type: ignore[method-assign]

        out = eng.capture_and_generate_on_policy_plan(
            "<|im_start|>assistant\n<think>\n[MODE:",
            "READ",
            target_layer=1,
            max_plan_tokens=8,
        )
        self.assertEqual(len(out["router_background"]), 2)
        self.assertEqual(out["router_background"][0]["pre_mlp"], [2.5] * 4)
        self.assertEqual(out["router_background"][1]["pre_mlp"], [6.0] * 4)
        self.assertEqual(
            events[:5],
            [
                ("reset", "Base", None),
                ("prefill", "Base", "<|im_start|>assistant\n<think>\n[MODE:"),
                ("consume", "OrientTrunk", 5140),
                ("consume", "OrientTrunk", 60),
                ("prefill", "Base", "\nPlan:"),
            ],
        )
        self.assertEqual(
            events[5],
            ("sample", "Base", ("PlanBody", {"kind": "lark_grammar", "spec": "start: / [^\\r\\n]{3,}\\n/"})),
        )
        self.assertEqual(out["generated_plan_line"], "check rows")

    def test_incremental_utf8_decoder_flushes_ascii_prefix_immediately_before_incomplete_lead_bytes(self) -> None:
        class MockPrefixByteTokenizer:
            _map = {
                1: b"SELECT",
                2: b"\n\xf0",
                3: b"\x9f\xa6",
                4: b"\x91",
                5: b" '\xe6",
                6: b"\x9d\xb1",
            }

            def decode(self, tids: list[int], skip_special_tokens: bool = False) -> str:
                return b"".join(self._map[int(t)] for t in tids).decode("utf-8", errors="replace")

        eng = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
        eng.tokenizer = MockPrefixByteTokenizer()
        eng.ll_tokenizer = None
        eng._utf8_decoder = None

        self.assertEqual(eng._decode_incremental_utf8_step(1), "SELECT")
        # Token 2 carries ASCII '\n' plus incomplete UTF-8 lead byte 0xF0: '\n' MUST flush immediately!
        self.assertEqual(eng._decode_incremental_utf8_step(2), "\n")
        self.assertEqual(eng._utf8_incremental_decoder().getstate()[0], b"\xf0")
        self.assertEqual(eng._decode_incremental_utf8_step(3), "")
        self.assertEqual(eng._decode_incremental_utf8_step(4), "🦑")
        self.assertEqual(eng._utf8_incremental_decoder().getstate()[0], b"")

        # Token 5 carries ASCII " '" plus 3-byte kanji lead byte 0xE6: " '" MUST flush immediately!
        self.assertEqual(eng._decode_incremental_utf8_step(5), " '")
        self.assertEqual(eng._utf8_incremental_decoder().getstate()[0], b"\xe6")
        self.assertEqual(eng._decode_incremental_utf8_step(6), "東")
        self.assertEqual(eng._utf8_incremental_decoder().getstate()[0], b"")


if __name__ == "__main__":
    unittest.main()
