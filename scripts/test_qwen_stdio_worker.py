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

    def test_mps_sample_token_with_llguidance_lark_bitmask_uses_cpu_fp32_without_aliasing(self) -> None:
        import torch

        self.assertIsNotNone(worker_mod.llguidance, "llguidance must be available in test environment")
        mps_dev = torch.device("mps", 0)

        class StrictFakeMpsTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, data: torch.Tensor, sim_dev: torch.device = mps_dev) -> "StrictFakeMpsTensor":
                raw = data.as_subclass(torch.Tensor).detach().clone()
                inst = torch.Tensor._make_subclass(cls, raw, False)
                inst._sim_dev = sim_dev
                return inst

            @property
            def device(self) -> torch.device:  # type: ignore[override]
                return self._sim_dev

            def detach(self) -> "StrictFakeMpsTensor":  # type: ignore[override]
                return StrictFakeMpsTensor(self.as_subclass(torch.Tensor).detach(), self._sim_dev)

            def clone(self, *args: object, **kwargs: object) -> "StrictFakeMpsTensor":  # type: ignore[override]
                return StrictFakeMpsTensor(self.as_subclass(torch.Tensor).clone(*args, **kwargs), self._sim_dev)

            def float(self) -> "StrictFakeMpsTensor":  # type: ignore[override]
                return StrictFakeMpsTensor(self.as_subclass(torch.Tensor).float(), self._sim_dev)

            def __getitem__(self, idx: object) -> object:
                res = self.as_subclass(torch.Tensor)[idx]  # type: ignore[index]
                return StrictFakeMpsTensor(res, self._sim_dev) if isinstance(res, torch.Tensor) else res

            def to(self, *args: object, **kwargs: object) -> torch.Tensor:  # type: ignore[override]
                dev, dtype = kwargs.get("device"), kwargs.get("dtype")
                for a in args:
                    if isinstance(a, (str, torch.device)):
                        dev = a
                    elif isinstance(a, torch.dtype):
                        dtype = a
                target_dev = torch.device(dev) if dev is not None else self._sim_dev
                raw = self.as_subclass(torch.Tensor)
                out = raw.to(dtype=dtype) if isinstance(dtype, torch.dtype) else raw.clone()
                return out if target_dev.type == "cpu" else StrictFakeMpsTensor(out, target_dev)

            @classmethod
            def __torch_function__(cls, func: object, types: object, args: tuple[object, ...] = (), kwargs: dict[str, object] | None = None) -> object:
                kwargs = kwargs or {}
                if func in (torch.topk, torch.argmax, torch.sort, torch.softmax, torch.multinomial, torch.repeat_interleave):
                    raise NotImplementedError(f"Simulated MPS unsupported op {func} called before CPU transfer")
                if getattr(func, "__name__", "") in ("masked_fill_", "__rshift__", "bitwise_right_shift"):
                    raise NotImplementedError(f"Simulated MPS bitmask op {func} called on mps:0 tensor")
                return super().__torch_function__(func, types, args, kwargs)  # type: ignore[misc]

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
                "encode": lambda _s, text, add_special_tokens=False: [int(b) for b in text.encode("utf-8")],
                "decode": lambda _s, tids, skip_special_tokens=False: bytes(int(t) for t in tids if 0 < int(t) < 256).decode("utf-8", errors="replace"),
            },
        )()
        ll_tok = worker_mod.llguidance.LLTokenizer(worker_mod.llguidance.TokenizerWrapper(byte_tok))

        eng = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
        eng.torch = torch
        eng.device = mps_dev
        eng.load_dtype = torch.bfloat16
        eng.model = type("StubM", (), {"model": type("Inner", (), {"layers": []})()})()
        eng.tokenizer = byte_tok
        eng.ll_tokenizer = ll_tok
        eng.base_intermediate_size, eng.d_model, eng.reserved_slots, eng.extended_intermediate_size = 4, 4, 0, 4
        eng.modified_layers, eng.cartridges, eng.permanent_static_layers = set(), {"ModePayload:Read": {}}, {}
        eng.manifest_mode_grammars = {"ModePayload:Read": {"LarkGrammar": 'start: "SELECT 1;\\n</sql>"'}, "Read": {"LarkGrammar": 'start: "SELECT 1;\\n</sql>"'}}
        eng.active_bank = "Uninitialized"
        eng._cached_ll_bitmasks = None
        eng.runtime_provenance = {"device": "mps:0", "dtype": "torch.bfloat16"}

        # 1. `_get_ll_bitmask_buffers` on `mps:0` never allocates an `mps` GPU mask buffer:
        cpu_mask, gpu_mask = eng._get_ll_bitmask_buffers(256, mps_dev)
        self.assertEqual(cpu_mask.device.type, "cpu")
        self.assertIsNone(gpu_mask)

        # 2. Direct `_apply_ll_bitmask` on an `mps:0` `bfloat16` tensor moves to CPU `float32` cleanly:
        direct_matcher = worker_mod.llguidance.LLMatcher(ll_tok, 'start: "S"', log_level=0)
        raw_mps = StrictFakeMpsTensor(torch.full((264,), 12.0, dtype=torch.bfloat16))
        masked_cpu = eng._apply_ll_bitmask(direct_matcher, raw_mps)
        self.assertEqual(masked_cpu.device.type, "cpu")
        self.assertEqual(masked_cpu.dtype, torch.float32)
        self.assertEqual(float(masked_cpu[ord("S")].item()), 12.0)
        self.assertEqual(float(masked_cpu[ord("U")].item()), float("-inf"))
        self.assertEqual(float(raw_mps.as_subclass(torch.Tensor)[ord("U")].item()), 12.0)

        # 3. Full Turn-1 `sample_token` loop on `device=mps:0` under active Lark grammar bitmask:
        target = "SELECT 1;\n</sql>"
        decoy_tid = ord("U")
        sampled_pieces: list[str] = []
        eng.select_kv_slot("mac-s1")
        for idx, tid in enumerate(byte_tok.encode(target)):
            base_logits = torch.full((264,), -10.0, dtype=torch.bfloat16)
            if idx == 0:
                base_logits[decoy_tid] = 96.0
                base_logits[260] = 512.0  # padded vocab tail > 256
            base_logits[tid] = 24.0
            eng.select_kv_slot("mac-s1")
            eng.last_logits = StrictFakeMpsTensor(base_logits)
            resp = worker_mod.handle_worker_request(
                eng,
                {"op": "sample_token", "kv_slot": "mac-s1", "bank": "ModePayload:Read", "phase": "PayloadBody"},
            )
            self.assertEqual(resp["status"], "sampled_token")
            self.assertEqual(resp["token_id"], tid)
            if idx == 0:
                self.assertEqual(resp["top_token_ids"][0], decoy_tid)
                # `last_logits` on `mps:0` was never mutated in-place with `-inf`:
                self.assertEqual(float(eng.last_logits.as_subclass(torch.Tensor)[decoy_tid].item()), 96.0)
            sampled_pieces.append(resp["token_piece"])

        self.assertEqual("".join(sampled_pieces), target)
        self.assertEqual(eng.device, mps_dev)
        self.assertIsNone(eng.active_ll_matcher)

        # 4. CPU `float32` `last_logits` is also cloned before `apply_token_bitmask_inplace` (zero storage aliasing):
        eng.device = torch.device("cpu")
        eng.select_kv_slot("mac-cpu")
        cpu_fp32 = torch.full((256,), 5.0, dtype=torch.float32)
        cpu_fp32[ord("S")] = 10.0
        eng.last_logits = cpu_fp32
        worker_mod.handle_worker_request(
            eng,
            {"op": "sample_token", "kv_slot": "mac-cpu", "bank": "ModePayload:Read", "phase": "PayloadBody"},
        )
        self.assertEqual(float(cpu_fp32[ord("U")].item()), 5.0)

    def test_mps_to_cpu_fallback_preserves_bfloat16_and_swaps_banks_across_kv_slots(self) -> None:
        import torch

        mps_dev = torch.device("mps", 0)
        cpu_dev = torch.device("cpu")

        class StrictDeviceTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, data: torch.Tensor, sim_dev: torch.device) -> "StrictDeviceTensor":
                raw = data.as_subclass(torch.Tensor).detach().clone()
                inst = torch.Tensor._make_subclass(cls, raw, False)
                inst._sim_dev = sim_dev
                return inst

            @property
            def device(self) -> torch.device:  # type: ignore[override]
                return self._sim_dev

            def is_contiguous(self, *args: object, **kwargs: object) -> bool:  # type: ignore[override]
                return bool(self.as_subclass(torch.Tensor).is_contiguous(*args, **kwargs))

            def contiguous(self, *args: object, **kwargs: object) -> "StrictDeviceTensor":  # type: ignore[override]
                return StrictDeviceTensor(self.as_subclass(torch.Tensor).contiguous(*args, **kwargs), self._sim_dev)

            def detach(self) -> "StrictDeviceTensor":  # type: ignore[override]
                return StrictDeviceTensor(self.as_subclass(torch.Tensor).detach(), self._sim_dev)

            def clone(self, *args: object, **kwargs: object) -> "StrictDeviceTensor":  # type: ignore[override]
                return StrictDeviceTensor(self.as_subclass(torch.Tensor).clone(*args, **kwargs), self._sim_dev)

            def zero_(self) -> "StrictDeviceTensor":  # type: ignore[override]
                self.as_subclass(torch.Tensor).zero_()
                return self

            def copy_(self, src: torch.Tensor, non_blocking: bool = False) -> "StrictDeviceTensor":  # type: ignore[override]
                del non_blocking
                src_dev = src.device
                if src_dev != self._sim_dev:
                    raise RuntimeError(
                        f"Expected all tensors to be on the same device, but found at least two devices, {self._sim_dev} and {src_dev}!"
                    )
                if src.dtype != self.dtype:
                    raise RuntimeError(f"Strict dtype check failed: dst={self.dtype} vs src={src.dtype}")
                self.as_subclass(torch.Tensor).copy_(src.as_subclass(torch.Tensor))
                return self

            def __getitem__(self, idx: object) -> object:
                view = self.as_subclass(torch.Tensor)[idx]  # type: ignore[index]
                if not isinstance(view, torch.Tensor):
                    return view
                wrapped = torch.Tensor._make_subclass(StrictDeviceTensor, view, False)
                wrapped._sim_dev = self._sim_dev
                return wrapped

            def to(self, *args: object, **kwargs: object) -> torch.Tensor:  # type: ignore[override]
                dev, dtype = kwargs.get("device"), kwargs.get("dtype")
                for a in args:
                    if isinstance(a, (str, torch.device)):
                        dev = a
                    elif isinstance(a, torch.dtype):
                        dtype = a
                target_dev = torch.device(dev) if dev is not None else self._sim_dev
                raw = self.as_subclass(torch.Tensor)
                out = raw.to(dtype=dtype) if isinstance(dtype, torch.dtype) else raw.clone()
                return StrictDeviceTensor(out, target_dev)

        class MockTorchProxy:
            def __getattr__(self, name: str) -> object:
                return getattr(torch, name)

            def tensor(self, data: object, *, dtype: torch.dtype | None = None, device: object = None) -> torch.Tensor:
                dev = torch.device(device) if device is not None else cpu_dev
                base = torch.tensor(data, dtype=dtype, device="cpu")
                return StrictDeviceTensor(base, dev)

        class StrictProj:
            def __init__(self, rows: int, cols: int, dev: torch.device, dtype: torch.dtype) -> None:
                base = torch.zeros((rows, cols), dtype=dtype)
                self.weight: torch.Tensor = StrictDeviceTensor(base, dev)

            def move_to(self, dev: torch.device, dtype: torch.dtype) -> None:
                raw = self.weight.as_subclass(torch.Tensor).to(dtype=dtype).clone()
                self.weight = StrictDeviceTensor(raw, dev)

        class StrictMlp:
            def __init__(self, m_ext: int, d_model: int, dev: torch.device, dtype: torch.dtype) -> None:
                self.gate_proj = StrictProj(m_ext, d_model, dev, dtype)
                self.up_proj = StrictProj(m_ext, d_model, dev, dtype)
                self.down_proj = StrictProj(d_model, m_ext, dev, dtype)

        class MockMpsCausalLM:
            def __init__(self, num_layers: int, m_ext: int, d_model: int) -> None:
                self.layers = [type("L", (), {"mlp": StrictMlp(m_ext, d_model, mps_dev, torch.bfloat16)})() for _ in range(num_layers)]
                self.model = type("Inner", (), {"layers": self.layers})()
                self.fail_on_mps = False
                self.reject_cpu_bf16 = False
                self.forward_calls: list[dict[str, object]] = []

            def to(self, dev: object, dtype: torch.dtype | None = None) -> "MockMpsCausalLM":
                target_dev = torch.device(dev)
                target_dt = dtype or self.layers[0].mlp.gate_proj.weight.dtype
                if target_dev.type == "cpu" and target_dt == torch.bfloat16 and self.reject_cpu_bf16:
                    raise RuntimeError("Simulated platform without CPU bfloat16")
                for lyr in self.layers:
                    for proj in (lyr.mlp.gate_proj, lyr.mlp.up_proj, lyr.mlp.down_proj):
                        proj.move_to(target_dev, target_dt)
                return self

            def __call__(
                self,
                input_ids: torch.Tensor,
                past_key_values: object = None,
                use_cache: bool = True,
                logits_to_keep: int = 1,
            ) -> object:
                del logits_to_keep
                in_dev = input_ids.device
                w_dev = self.layers[0].mlp.gate_proj.weight.device
                w_dt = self.layers[0].mlp.gate_proj.weight.dtype
                if in_dev != w_dev:
                    raise RuntimeError(f"Input {in_dev} != model weight {w_dev}")
                if isinstance(past_key_values, dict) and past_key_values.get("device") != str(w_dev):
                    raise RuntimeError(f"KV cache device {past_key_values.get('device')} != model {w_dev}")
                if w_dev.type == "mps" and self.fail_on_mps:
                    raise NotImplementedError("The operator 'aten::chunk_gated_delta_rule' is not currently implemented for the MPS device")
                ids = [int(x) for x in input_ids.as_subclass(torch.Tensor)[0].tolist()]
                prior = list(past_key_values["history"]) if isinstance(past_key_values, dict) else []
                merged = prior + ids
                self.forward_calls.append({"device": str(w_dev), "dtype": str(w_dt), "ids": ids, "merged": merged})
                raw_logits = torch.full((1, 1, 16), -8.0, dtype=w_dt)
                favored = 4 if (merged and merged[0] == 1) else 9
                raw_logits[0, 0, favored] = 20.0
                out_logits: torch.Tensor = StrictDeviceTensor(raw_logits, w_dev) if w_dev.type == "mps" else raw_logits
                return type(
                    "Out",
                    (),
                    {"past_key_values": {"device": str(w_dev), "history": merged} if use_cache else None, "logits": out_logits},
                )()

        class SlotTok:
            _map = {1: b"S1_A", 2: b"S1_B", 3: b"S2_A", 4: b" NEXT_1", 9: b" NEXT_2"}

            def __len__(self) -> int:
                return 16

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [1, 2] if text == "s1_prompt" else [3]

            def decode(self, tids: list[int], skip_special_tokens: bool = False) -> str:
                return b"".join(self._map.get(int(t), b"?") for t in tids).decode("utf-8", errors="replace")

        eng = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
        eng.torch = MockTorchProxy()
        eng.device = mps_dev
        eng.load_dtype = torch.bfloat16
        eng.model = MockMpsCausalLM(num_layers=2, m_ext=8, d_model=4)
        eng.tokenizer = SlotTok()
        eng.ll_tokenizer = None
        eng.base_intermediate_size, eng.d_model, eng.reserved_slots, eng.extended_intermediate_size = 4, 4, 4, 8
        eng.modified_layers = {0, 1}
        eng.cartridges = {
            "OrientTrunk": {"0": [_make_slot_entry(4, 5, 4)]},
            "ModePayload:Read": {"0": [{**_make_slot_entry(4, 5, 4), "w_down": [[1.5] for _ in range(4)]}]},
            "ModePayload:Write": {"1": [{**_make_slot_entry(5, 6, 4), "w_down": [[2.25] for _ in range(4)]}]},
        }
        eng.permanent_static_layers = {"1": [{**_make_slot_entry(6, 7, 4), "w_down": [[3.5] for _ in range(4)]}]}
        eng.manifest_mode_grammars = {}
        eng.active_bank = "Uninitialized"
        eng._cached_ll_bitmasks = None
        eng.runtime_provenance = {"device": "mps:0", "dtype": "torch.bfloat16"}

        # 1. Warm `s-1` on `mps:0` (`OrientTrunk`) and pre-materialize `ModePayload:Write` on `mps:0`:
        r1 = worker_mod.handle_worker_request(
            eng, {"op": "prefill", "kv_slot": "s-1", "bank": "OrientTrunk", "text": "s1_prompt", "reset_kv": True}
        )
        self.assertEqual(r1["token_ids"], [1, 2])
        eng._mount_bank("ModePayload:Write")
        self.assertEqual(eng.cartridges["OrientTrunk"]["0"][0]["w_gate"].device, mps_dev)
        self.assertEqual(eng.cartridges["ModePayload:Write"]["1"][0]["w_down"].device, mps_dev)
        self.assertEqual(eng.permanent_static_layers["1"][0]["w_down"].device, mps_dev)

        # 2. Trigger `mps -> cpu` fallback during `s-2` prefill (`ModePayload:Read`):
        eng.model.fail_on_mps = True
        r2 = worker_mod.handle_worker_request(
            eng, {"op": "prefill", "kv_slot": "s-2", "bank": "ModePayload:Read", "text": "s2_prompt", "reset_kv": True}
        )
        self.assertEqual(r2["token_ids"], [3])
        self.assertEqual(eng.device, cpu_dev)
        self.assertEqual(eng.load_dtype, torch.bfloat16)
        self.assertEqual(eng.runtime_provenance["device"], "cpu")
        self.assertEqual(eng.runtime_provenance["dtype"], "torch.bfloat16")
        self.assertEqual(eng.model.layers[0].mlp.gate_proj.weight.dtype, torch.bfloat16)
        self.assertEqual(eng.model.layers[0].mlp.gate_proj.weight.device, cpu_dev)

        # Every cached cartridge & permanent_static tensor (including unmounted `OrientTrunk` & `ModePayload:Write`) moved to CPU bf16:
        for s_entry in eng._iter_all_slot_entry_dicts():
            for k in ("w_gate", "w_up", "w_down"):
                t_val = s_entry[k]
                if isinstance(t_val, torch.Tensor):
                    self.assertEqual(t_val.device, cpu_dev)
                    self.assertEqual(t_val.dtype, torch.bfloat16)

        # 3. Switch back to `s-1`, swap banks (`ModePayload:Write` -> `OrientTrunk` -> `Base`), sample & consume cleanly:
        samp_s1 = worker_mod.handle_worker_request(
            eng, {"op": "sample_token", "kv_slot": "s-1", "bank": "ModePayload:Write", "phase": "PayloadBody"}
        )
        self.assertEqual((samp_s1["token_id"], samp_s1["token_piece"]), (4, " NEXT_1"))
        self.assertEqual(float(eng.model.layers[1].mlp.down_proj.weight[0, 5].item()), 2.25)
        self.assertEqual(float(eng.model.layers[1].mlp.down_proj.weight[0, 6].item()), 3.5)

        # `consume_token` on `s-1` automatically replays `s-1`'s full `[1, 2, 4]` history to rebuild CPU KV cache:
        worker_mod.handle_worker_request(
            eng, {"op": "consume_token", "kv_slot": "s-1", "bank": "OrientTrunk", "token_id": 4}
        )
        self.assertEqual(eng.model.forward_calls[-1]["ids"], [1, 2, 4])
        self.assertEqual(eng.model.forward_calls[-1]["merged"], [1, 2, 4])
        self.assertEqual(eng.model.forward_calls[-1]["dtype"], "torch.bfloat16")

        # Subsequent `consume_token` on `s-1` uses the warm rebuilt CPU KV cache (single-token step `[4]`):
        worker_mod.handle_worker_request(
            eng, {"op": "consume_token", "kv_slot": "s-1", "bank": "Base", "token_id": 4}
        )
        self.assertEqual(eng.model.forward_calls[-1]["ids"], [4])
        self.assertEqual(eng.model.forward_calls[-1]["merged"], [1, 2, 4, 4])

        # `s-2` remains isolated and warm on CPU `bfloat16`:
        samp_s2 = worker_mod.handle_worker_request(
            eng, {"op": "sample_token", "kv_slot": "s-2", "bank": "ModePayload:Read", "phase": "PayloadBody"}
        )
        self.assertEqual((samp_s2["token_id"], samp_s2["token_piece"]), (9, " NEXT_2"))

        # 4. Secondary guard: if a host rejects CPU `bfloat16` itself, `_fallback_mps_to_cpu` falls back cleanly to `float32`:
        eng.device = mps_dev
        eng.load_dtype = torch.bfloat16
        eng.model.to(mps_dev, dtype=torch.bfloat16)
        eng.model.reject_cpu_bf16 = True
        eng._fallback_mps_to_cpu()
        self.assertEqual(eng.device, cpu_dev)
        self.assertEqual(eng.load_dtype, torch.float32)
        self.assertEqual(eng.runtime_provenance["dtype"], "torch.float32")
        self.assertEqual(eng.cartridges["OrientTrunk"]["0"][0]["w_gate"].dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
