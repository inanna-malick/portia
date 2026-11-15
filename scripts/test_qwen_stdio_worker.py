#!/usr/bin/env python3
"""Offline unit tests for Wave 7B dumb-tensor `portia_qwen_stdio_worker.py` invariants."""

from __future__ import annotations

import codecs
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


class QwenStdioWorkerDumbTensorTests(unittest.TestCase):
    def test_duplicate_rust_subsystems_deleted_and_minimal_cartridge_loader_intact(self) -> None:
        for deleted_attr in (
            "select_cartridge",
            "resolve_model_family",
            "validate_model_identity",
            "normalize_model_identifier",
            "PROTOCOL_MODE_TIDS",
        ):
            self.assertFalse(hasattr(worker_mod, deleted_attr), f"{deleted_attr} must be deleted in Wave 7B")
        for deleted_method in (
            "extract_compiler_weight_geometry",
            "capture_payload_activations",
            "capture_and_generate_on_policy_plan",
            "capture_activations",
            "_encode_sequence_chunks",
        ):
            self.assertFalse(
                hasattr(worker_mod.LiveQwen35Engine, deleted_method),
                f"LiveQwen35Engine.{deleted_method} must be deleted in Wave 7B",
            )

        with tempfile.TemporaryDirectory() as tmp:
            cart_file = Path(tmp) / "cartridge.json"
            cart_file.write_text(json.dumps({"model_id": "Qwen/Qwen3.5-0.8B-Base"}), encoding="utf-8")
            with patch.dict(os.environ, {"PORTIA_CARTRIDGE_JSON": ""}, clear=False):
                self.assertIsNone(worker_mod._load_explicit_cartridge_file(None))
                self.assertIsNone(worker_mod._load_explicit_cartridge_file("none"))
                self.assertIsNone(worker_mod._load_explicit_cartridge_file("NONE"))
                self.assertEqual(worker_mod._load_explicit_cartridge_file(str(cart_file)), cart_file)
                with self.assertRaises(FileNotFoundError):
                    worker_mod._load_explicit_cartridge_file(str(Path(tmp) / "missing.json"))

    def test_checked_in_artifacts_pass_validate_bundle_tensors(self) -> None:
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

        # Conflicting cartridge family metadata still fails closed:
        conflicting = {
            "checkpoint_compatibility": {"canonical_model_family": "Qwen/Qwen3.5-0.8B"},
            "model_id": "Qwen/Qwen3.5-0.8B-Base",
            "base_intermediate_size": 8,
            "widened_slots": 4,
            "banks": {"OrientTrunk": {"1": [_make_slot_entry(8, 9, 8)]}},
        }
        with self.assertRaises(ValueError):
            worker_mod.validate_bundle_tensors(conflicting, d_model=8, base_m=8, num_layers=4)

    def test_canonical_wire_banks_and_mode_plan_fallback_strictly_resolve_to_base(self) -> None:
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
            "PERMANENT_STATIC",
            "Prefill:Prompt",
            "Prefill:TOOL_OBS",
            "ModePayload:Report",
            "ModePlan:REPORT",
        ):
            with self.assertRaises(ValueError, msg=f"expected {legacy_alias!r} to be rejected"):
                worker_mod.canonical_manifest_bank(legacy_alias)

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
            self.assertEqual(worker_mod.resolve_fallback_bank_key({"ModePlan": mode}, available), "Base")
        self.assertEqual(worker_mod.resolve_fallback_bank_key("ModePayload:Ask", available), "Base")
        self.assertEqual(worker_mod.resolve_fallback_bank_key("Prefill:ToolObs", available), "Base")

    def test_multi_layer_capture_and_top_token_ids_match_portia_runtime_wire_schema(self) -> None:
        import torch

        class MockNorm(torch.nn.Module):
            def __init__(self, scale: float) -> None:
                super().__init__()
                self.scale = scale

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x * self.scale

        class MockLayer:
            def __init__(self, idx: int) -> None:
                self.post_attention_layernorm = MockNorm(2.0)
                self.mlp = type(
                    "Mlp",
                    (),
                    {
                        "gate_proj": torch.nn.Linear(4, 4, bias=False),
                        "up_proj": torch.nn.Linear(4, 4, bias=False),
                        "down_proj": torch.nn.Linear(4, 4, bias=False),
                    },
                )()

        class MockModel:
            def __init__(self) -> None:
                self.model = type("Inner", (), {"layers": [MockLayer(0), MockLayer(1), MockLayer(2)]})()

            def __call__(self, input_ids: torch.Tensor, past_key_values: object = None, use_cache: bool = True, logits_to_keep: int = 1) -> object:
                seq_len = int(input_ids.shape[1])
                for idx, lyr in enumerate(self.model.layers):
                    lyr.post_attention_layernorm(torch.full((1, seq_len, 4), float(idx + 1), dtype=torch.float32))
                logits = torch.full((1, 1, 32), -5.0, dtype=torch.float32)
                # Natural vocab is 24 (< 32): slot 28 has higher logit (99.0) but must be excluded by natural_limit!
                logits[0, 0, 28] = 99.0
                logits[0, 0, 7] = 12.0
                logits[0, 0, 19] = 9.0
                logits[0, 0, 3] = 4.0
                return type("Out", (), {"past_key_values": {"ok": True}, "logits": logits})()

        class MockTok:
            _map = {7: b" PRO", 19: b" READ", 3: b" ASK"}

            def __len__(self) -> int:
                return 24

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [10, 11] if text else []

            def decode(self, tids: list[int], skip_special_tokens: bool = False) -> str:
                return "".join(self._map.get(int(t), b"?").decode("utf-8") for t in tids)

        eng = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
        eng.torch = torch
        eng.device = torch.device("cpu")
        eng.model = MockModel()
        eng.tokenizer = MockTok()
        eng.ll_tokenizer = None
        eng.active_ll_matcher = None
        eng.base_intermediate_size, eng.d_model, eng.reserved_slots, eng.extended_intermediate_size = 4, 4, 0, 4
        eng.modified_layers, eng.cartridges, eng.permanent_static_layers, eng.manifest_mode_grammars = set(), {"OrientTrunk": {}}, {}, {}
        eng.active_bank, eng._active_grammar_span_key = "Uninitialized", None
        eng.past_key_values, eng.last_logits, eng.session_token_ids, eng._last_step_token_ids = None, None, [], []
        eng._last_captured_layers = {}
        eng._utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        eng.runtime_provenance = {"requested_model": "Qwen/Qwen3.5-0.8B-Base", "cartridge_mounted": True}

        # 1. RuntimeMetadata matches WorkerResponse::RuntimeMetadata:
        meta = worker_mod.handle_worker_request(eng, {"op": "runtime_metadata"})
        self.assertEqual(meta["status"], "runtime_metadata")
        self.assertEqual(meta["available_banks"], ["OrientTrunk"])

        # 2.ResetSession / ResetTaskState / BeginTask all return {"status": "prefilled", "token_ids": []}:
        for reset_op in ("reset_session", "reset_task_state", "begin_task"):
            r = worker_mod.handle_worker_request(eng, {"op": reset_op})
            self.assertEqual(r, {"status": "prefilled", "token_ids": []})

        # 3. Prefill with multi-layer `capture_layers` + `capture_residual: true` + `top_k_competitors: 3`:
        prefill_resp = worker_mod.handle_worker_request(
            eng,
            {
                "op": "prefill",
                "bank": "OrientTrunk",
                "pen": "HarnessPen",
                "text": "<|im_start|>assistant\n<think>\n[MODE:",
                "reset_kv": True,
                "capture_layers": [0, 2],
                "capture_residual": True,
                "top_k_competitors": 3,
            },
        )
        self.assertEqual(prefill_resp["status"], "prefilled")
        self.assertEqual(prefill_resp["token_ids"], [10, 11])
        self.assertEqual(prefill_resp["top_token_ids"], [7, 19, 3])
        self.assertEqual(
            prefill_resp["captured_layers"],
            {
                "0": {"pre_mlp": [2.0] * 4, "residual": [1.0] * 4},
                "2": {"pre_mlp": [6.0] * 4, "residual": [3.0] * 4},
            },
        )
        self.assertNotIn("captured_pre_mlp", prefill_resp)

        # 4. SampleToken under allowed_token_ids constraint still reports unmasked natural `top_token_ids`:
        samp_resp = worker_mod.handle_worker_request(
            eng,
            {
                "op": "sample_token",
                "bank": "OrientTrunk",
                "pen": "RouterPen",
                "phase": "ModeLabel",
                "allowed_token_ids": [19],
                "capture_layers": [2],
                "capture_residual": False,
            },
        )
        self.assertEqual(samp_resp["status"], "sampled_token")
        self.assertEqual(samp_resp["token_id"], 19)
        self.assertEqual(samp_resp["token_piece"], " READ")
        self.assertEqual(samp_resp["token_ids"], [19])
        self.assertEqual(samp_resp["top_token_ids"], [7, 19])
        self.assertEqual(samp_resp["captured_layers"], {"2": {"pre_mlp": [6.0] * 4}})

        # 5. ConsumeToken with both `capture_layers` (PreMlpOnly) and legacy `capture_layer`:
        cons_resp = worker_mod.handle_worker_request(
            eng,
            {
                "op": "consume_token",
                "bank": "OrientTrunk",
                "pen": "RouterPen",
                "token_id": 19,
                "capture_layer": 1,
                "capture_layers": [1, 2],
                "capture_residual": False,
            },
        )
        self.assertEqual(cons_resp["status"], "consumed_token")
        self.assertEqual(cons_resp["token_ids"], [19])
        self.assertEqual(cons_resp["top_token_ids"], [7, 19])
        self.assertEqual(
            cons_resp["captured_layers"],
            {
                "1": {"pre_mlp": [4.0] * 4},
                "2": {"pre_mlp": [6.0] * 4},
            },
        )
        self.assertEqual(cons_resp["captured_pre_mlp"], [4.0] * 4)

        # 6. Temperature + top_p sampling with Rust enum-form `bank: {"ModePayload": "Read"}`:
        torch.manual_seed(0)
        temp_resp = worker_mod.handle_worker_request(
            eng,
            {
                "op": "sample_token",
                "bank": {"ModePayload": "Read"},
                "pen": "PayloadPen",
                "phase": "PayloadBody",
                "allowed_token_ids": [7, 19],
                "temperature": 0.5,
                "top_p": 0.9,
            },
        )
        self.assertEqual(temp_resp["status"], "sampled_token")
        self.assertIn(temp_resp["token_id"], (7, 19))
        self.assertEqual(temp_resp["top_token_ids"], [7, 19])

    def test_removed_legacy_ops_return_typed_unknown_op_over_stdio(self) -> None:
        class MinimalStubEngine:
            runtime_provenance = {"requested_model": "Qwen/Qwen3.5-0.8B-Base"}
            cartridges: dict[str, object] = {}

            def close(self) -> None:
                pass

        removed_ops = [
            {"op": "extract_compiler_weight_geometry", "target_layer": 22},
            {"op": "capture_payload_activations", "wire_prefix": "a", "payload": "b", "closing_tag": "c", "target_layer": 22},
            {"op": "capture_and_generate_on_policy_plan", "wire_prefix": "a", "oracle_mode": "PROBE"},
            {"op": "capture_activations", "layers": [1], "sequences": []},
            {"op": "step_token", "bank": "Base"},
            {"op": "bogus_op"},
        ]
        stdout_buf = io.StringIO()
        with (
            patch.object(sys, "argv", ["portia_qwen_stdio_worker.py", "--model-path", "Qwen/Qwen3.5-0.8B-Base"]),
            patch.object(worker_mod, "LiveQwen35Engine", return_value=MinimalStubEngine()),
            patch.object(sys, "stdin", io.StringIO("\n".join(json.dumps(r) for r in removed_ops) + "\n")),
            patch.object(sys, "stdout", stdout_buf),
        ):
            self.assertEqual(worker_mod.main(), 0)

        responses = [json.loads(line) for line in stdout_buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(
            responses,
            [{"status": "unknown_op", "op": r["op"]} for r in removed_ops],
        )

    def test_incremental_utf8_decoder_flushes_ascii_prefix_and_self_test_passes(self) -> None:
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
        self.assertEqual(eng._decode_incremental_utf8_step(2), "\n")
        self.assertEqual(eng._utf8_incremental_decoder().getstate()[0], b"\xf0")
        self.assertEqual(eng._decode_incremental_utf8_step(3), "")
        self.assertEqual(eng._decode_incremental_utf8_step(4), "🦑")
        self.assertEqual(eng._utf8_incremental_decoder().getstate()[0], b"")

        self.assertEqual(eng._decode_incremental_utf8_step(5), " '")
        self.assertEqual(eng._utf8_incremental_decoder().getstate()[0], b"\xe6")
        self.assertEqual(eng._decode_incremental_utf8_step(6), "東")
        self.assertEqual(eng._utf8_incremental_decoder().getstate()[0], b"")

        summary = worker_mod.run_self_test()
        self.assertEqual(summary["status"], "OK")

    def test_hf_cache_precedence_refs_main_and_plan_lark_non_blank(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub1, hub2, hf_home, home = root / "hub1", root / "hub2", root / "hf_home", root / "home"
            repo = hf_home / "hub" / "models--Qwen--Qwen3.5-9B-Base"
            (repo / "snapshots" / "1111aaaa").mkdir(parents=True)
            (repo / "snapshots" / "1111aaaa" / "config.json").write_text("{}", encoding="utf-8")
            (repo / "snapshots" / "1111aaaa" / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
            (repo / "snapshots" / "9999zzzz").mkdir(parents=True)
            (repo / "snapshots" / "9999zzzz" / "config.json").write_text("{}", encoding="utf-8")
            (repo / "refs").mkdir(parents=True)
            (repo / "refs" / "main").write_text("1111aaaa\n", encoding="utf-8")

            with patch.dict(
                os.environ,
                {"HF_HUB_CACHE": str(hub1), "HUGGINGFACE_HUB_CACHE": str(hub2), "HF_HOME": str(hf_home), "HOME": str(home)},
                clear=False,
            ):
                self.assertEqual(worker_mod._resolve_hf_hub_cache_root(), hub1)
            with patch.dict(
                os.environ,
                {"HF_HUB_CACHE": "  ", "HUGGINGFACE_HUB_CACHE": str(hub2), "HF_HOME": str(hf_home), "HOME": str(home)},
                clear=False,
            ):
                self.assertEqual(worker_mod._resolve_hf_hub_cache_root(), hub2)
            with patch.dict(
                os.environ,
                {"HF_HUB_CACHE": "", "HUGGINGFACE_HUB_CACHE": "", "HF_HOME": str(hf_home), "HOME": str(home)},
                clear=False,
            ):
                self.assertEqual(worker_mod._resolve_hf_hub_cache_root(), hf_home / "hub")
                self.assertEqual(
                    worker_mod.LiveQwen35Engine._resolve_model_path("Qwen/Qwen3.5-9B-Base"),
                    str(repo / "snapshots" / "1111aaaa"),
                )

        if worker_mod.llguidance is not None:
            byte_tok = type(
                "ByteTok",
                (),
                {
                    "eos_token_id": 0,
                    "bos_token_id": None,
                    "special_token_ids": [0],
                    "tokens": [b"<eos>"] + [bytes([i]) for i in range(1, 256)],
                    "__len__": lambda _s: 256,
                    "__call__": lambda _s, s: [int(b) for b in s.encode("utf-8")],
                },
            )()
            ll_tok = worker_mod.llguidance.LLTokenizer(worker_mod.llguidance.TokenizerWrapper(byte_tok))
            lark = r"start: / [^\r\n]*[A-Za-z0-9][^\r\n]{2,}\n/"
            m_blank = worker_mod.llguidance.LLMatcher(ll_tok, lark, log_level=0)
            self.assertFalse(all(m_blank.consume_token(b) for b in b"    \n"))
            m_valid = worker_mod.llguidance.LLMatcher(ll_tok, lark, log_level=0)
            self.assertTrue(all(m_valid.consume_token(b) for b in b" Probe tables.\n"))
            self.assertTrue(m_valid.is_stopped())

    def test_capture_layers_clears_stale_cache_and_loading_info_guards_decoder_weights(self) -> None:
        eng = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
        eng.model = None
        eng._last_captured_layers = {"22": {"pre_mlp": [1.0, 2.0]}}
        out, cap = eng.capture_layers_during([], False, lambda: "ok")
        self.assertEqual((out, cap), ("ok", {}))
        self.assertEqual(eng._last_captured_layers, {})

        class MockTypeErrorAutoModel:
            @staticmethod
            def from_pretrained(target: str, **kwargs: object) -> str:
                if "output_loading_info" in kwargs:
                    raise TypeError("unexpected keyword argument 'output_loading_info'")
                return f"fallback:{target}"

        self.assertEqual(worker_mod._load_causal_lm_checked(MockTypeErrorAutoModel, "m"), "fallback:m")

        tied_model = type("M", (), {"config": type("C", (), {"tie_word_embeddings": True})()})()
        untied_model = type("M", (), {"config": type("C", (), {"tie_word_embeddings": False})()})()

        class MockCheckedAutoModel:
            info: dict[str, object] = {}
            mdl: object = tied_model

            @classmethod
            def from_pretrained(cls, _target: str, **kwargs: object) -> tuple[object, dict[str, object]]:
                assert kwargs.get("output_loading_info") is True
                return cls.mdl, cls.info

        MockCheckedAutoModel.info = {
            "missing_keys": ["mtp.fc.weight", "model.visual.patch_embed.weight", "lm_head.weight"],
            "unexpected_keys": ["mtp.norm.weight", "model.visual.blocks.0.weight"],
            "mismatched_keys": [],
            "error_msgs": [],
        }
        self.assertIs(worker_mod._load_causal_lm_checked(MockCheckedAutoModel, "vlm"), tied_model)

        MockCheckedAutoModel.mdl = untied_model
        MockCheckedAutoModel.info = {
            "missing_keys": ["model.layers.14.mlp.gate_proj.weight"],
            "mismatched_keys": [],
            "error_msgs": [],
        }
        with self.assertRaises(RuntimeError):
            worker_mod._load_causal_lm_checked(MockCheckedAutoModel, "broken")

    def test_interleaved_multi_kv_slots_preserve_isolated_caches_grammars_utf8_and_drop_kv_slot(self) -> None:
        import torch

        classSlotModel: object

        class SlotAwareModel:
            def __init__(self) -> None:
                self.model = type("Inner", (), {"layers": []})()
                self.forward_log: list[tuple[list[int], object]] = []

            def __call__(
                self,
                input_ids: torch.Tensor,
                past_key_values: object = None,
                use_cache: bool = True,
                logits_to_keep: int = 1,
            ) -> object:
                ids = [int(t) for t in input_ids[0].tolist()]
                prior = list(past_key_values["history"]) if isinstance(past_key_values, dict) else []
                merged = prior + ids
                self.forward_log.append((ids, prior))
                logits = torch.full((1, 1, 16), -8.0, dtype=torch.float32)
                # Dominant token depends on slot history so cross-slot KV bleed would flip sampled token!
                favored = 5 if (merged and merged[0] == 1) else 9
                logits[0, 0, favored] = 20.0
                return type("Out", (), {"past_key_values": {"history": merged} if use_cache else None, "logits": logits})()

        class ByteMapTok:
            _map = {
                1: b"S1_PROMPT",
                2: b"S2_PROMPT",
                5: b"\xf0\x9f",
                6: b"\xa6\x91",
                9: b"S2_OUT",
            }

            def __len__(self) -> int:
                return 16

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                if text == "p1":
                    return [1]
                if text == "p2":
                    return [2]
                return [3]

            def decode(self, tids: list[int], skip_special_tokens: bool = False) -> str:
                return b"".join(self._map.get(int(t), b"?") for t in tids).decode("utf-8", errors="replace")

        eng = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
        eng.torch = torch
        eng.device = torch.device("cpu")
        eng.model = SlotAwareModel()
        eng.tokenizer = ByteMapTok()
        eng.ll_tokenizer = None
        eng.base_intermediate_size, eng.d_model, eng.reserved_slots, eng.extended_intermediate_size = 4, 4, 0, 4
        eng.modified_layers, eng.cartridges, eng.permanent_static_layers, eng.manifest_mode_grammars = set(), {}, {}, {}
        eng.active_bank = "Uninitialized"
        eng.runtime_provenance = {"requested_model": "Qwen/Qwen3.5-0.8B-Base"}

        # 1. Prefill slot s-1 and step midway into a 4-byte UTF-8 emoji (`\xf0\x9f`), then pause s-1:
        r_pre1 = worker_mod.handle_worker_request(
            eng, {"op": "prefill", "kv_slot": "s-1", "bank": "Base", "text": "p1", "reset_kv": True}
        )
        self.assertEqual(r_pre1["token_ids"], [1])
        r_samp1a = worker_mod.handle_worker_request(
            eng, {"op": "sample_token", "kv_slot": "s-1", "bank": "Base", "phase": "PayloadBody"}
        )
        self.assertEqual((r_samp1a["token_id"], r_samp1a["token_piece"]), (5, ""))
        worker_mod.handle_worker_request(eng, {"op": "consume_token", "kv_slot": "s-1", "bank": "Base", "token_id": 5})

        # 2. While s-1 is paused mid-sequence, run s-2 from scratch (including reset_session) on the SAME engine!
        worker_mod.handle_worker_request(eng, {"op": "reset_session", "kv_slot": "s-2"})
        r_pre2 = worker_mod.handle_worker_request(
            eng, {"op": "prefill", "kv_slot": "s-2", "bank": "Base", "text": "p2", "reset_kv": True}
        )
        self.assertEqual(r_pre2["token_ids"], [2])
        r_samp2 = worker_mod.handle_worker_request(
            eng, {"op": "sample_token", "kv_slot": "s-2", "bank": "Base", "phase": "PayloadBody"}
        )
        self.assertEqual((r_samp2["token_id"], r_samp2["token_piece"]), (9, "S2_OUT"))
        worker_mod.handle_worker_request(eng, {"op": "consume_token", "kv_slot": "s-2", "bank": "Base", "token_id": 9})

        # 3. Resume s-1: warm `past_key_values`, `session_token_ids`, `last_logits`, and pending UTF-8 bytes are untouched!
        eng.select_kv_slot("s-1")
        self.assertEqual(eng.session_token_ids, [1, 5])
        self.assertEqual(eng.past_key_values, {"history": [1, 5]})
        r_samp1b = worker_mod.handle_worker_request(
            eng,
            {"op": "sample_token", "kv_slot": "s-1", "bank": "Base", "phase": "PayloadBody", "allowed_token_ids": [6]},
        )
        self.assertEqual((r_samp1b["token_id"], r_samp1b["token_piece"]), (6, "🦑"))
        worker_mod.handle_worker_request(eng, {"op": "consume_token", "kv_slot": "s-1", "bank": "Base", "token_id": 6})
        self.assertEqual(eng.session_token_ids, [1, 5, 6])
        self.assertEqual(eng.past_key_values, {"history": [1, 5, 6]})

        # Verify s-2 stayed isolated too, then drop s-1 and verify s-2 remains warm:
        eng.select_kv_slot("s-2")
        self.assertEqual(eng.session_token_ids, [2, 9])
        dropped_1 = worker_mod.handle_worker_request(eng, {"op": "drop_kv_slot", "kv_slot": "s-1"})
        self.assertEqual(dropped_1, {"status": "kv_slot_dropped", "kv_slot": "s-1", "existed": True})
        dropped_1_again = worker_mod.handle_worker_request(eng, {"op": "drop_kv_slot", "kv_slot": "s-1"})
        self.assertEqual(dropped_1_again, {"status": "kv_slot_dropped", "kv_slot": "s-1", "existed": False})
        self.assertNotIn("s-1", eng._kv_slots)
        eng.select_kv_slot("s-2")
        self.assertEqual(eng.past_key_values, {"history": [2, 9]})

    def test_cpu_default_bfloat16_dtype_and_first_run_download_progress_visibility(self) -> None:
        import torch

        with patch.dict(os.environ, {"PORTIA_DTYPE": ""}, clear=False):
            self.assertEqual(worker_mod._resolve_startup_load_dtype(torch), torch.bfloat16)
        self.assertEqual(worker_mod._resolve_startup_load_dtype(torch, "fp32"), torch.float32)
        self.assertEqual(worker_mod._resolve_startup_load_dtype(torch, "float16"), torch.float16)

        progress_events: list[bool] = []

        class FakeLogging:
            @staticmethod
            def enable_progress_bar() -> None:
                progress_events.append(True)

            @staticmethod
            def disable_progress_bar() -> None:
                progress_events.append(False)

        fake_tf = type("TF", (), {"utils": type("U", (), {"logging": FakeLogging})()})()

        with tempfile.TemporaryDirectory() as tmp:
            snap_dir = Path(tmp) / "snapshots" / "deadbeef"
            snap_dir.mkdir(parents=True)
            cfg_file = snap_dir / "config.json"
            cfg_file.write_text("{}", encoding="utf-8")

            def fake_cached_file(target_id: str, filename: str, *, local_files_only: bool) -> str:
                if local_files_only:
                    raise FileNotFoundError("not cached locally yet")
                # During network download (`local_files_only=False`), progress bar MUST be enabled!
                self.assertIs(progress_events[-1], True)
                return str(cfg_file)

            class FakeAutoCfg:
                @staticmethod
                def from_pretrained(_p: object, local_files_only: bool = True) -> object:
                    return type("Cfg", (), {"tie_word_embeddings": True})()

            class FakeAutoTok:
                @staticmethod
                def from_pretrained(target: str, **_kw: object) -> str:
                    return f"tok:{target}"

            class FakeAutoModel:
                @staticmethod
                def from_pretrained(target: str, **kw: object) -> tuple[object, dict[str, object]]:
                    mdl = type("M", (), {"config": type("C", (), {"tie_word_embeddings": True})(), "dtype": kw.get("dtype")})()
                    return mdl, {"missing_keys": [], "mismatched_keys": [], "error_msgs": []}

            stderr_buf = io.StringIO()
            with patch.object(sys, "stderr", stderr_buf):
                tok, mdl, rev, resolved = worker_mod._load_checkpoint_local_first(
                    requested_model="Qwen/Qwen3.5-4B-Base",
                    resolved_model="Qwen/Qwen3.5-4B-Base",
                    load_dtype=torch.bfloat16,
                    transformers_mod=fake_tf,
                    cached_file_fn=fake_cached_file,
                    auto_config_cls=FakeAutoCfg,
                    auto_tokenizer_cls=FakeAutoTok,
                    auto_model_cls=FakeAutoModel,
                )
            self.assertEqual(tok, "tok:Qwen/Qwen3.5-4B-Base")
            self.assertEqual(getattr(mdl, "dtype"), torch.bfloat16)
            self.assertEqual(rev, "deadbeef")
            self.assertEqual(resolved, str(snap_dir))
            self.assertIn(
                "[portia-worker] Downloading Qwen/Qwen3.5-4B-Base to HuggingFace cache (first-time setup)...",
                stderr_buf.getvalue(),
            )
            self.assertEqual(progress_events, [False, True, False])


if __name__ == "__main__":
    unittest.main()
