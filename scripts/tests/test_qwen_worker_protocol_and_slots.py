#!/usr/bin/env python3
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

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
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


class QwenWorkerProtocolAndSlotsTests(unittest.TestCase):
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

    def test_empty_reset_kv_prefill_span_matcher_isolation_and_missing_residual_fail_closed(self) -> None:
        import torch

        class BranchModel:
            def __init__(self) -> None:
                self.rope_deltas: object = "stale_rope"
                self.model = type("Inner", (), {"layers": [], "rope_deltas": "stale_inner_rope"})()

            def __call__(self, input_ids: torch.Tensor, past_key_values: object = None, use_cache: bool = True, logits_to_keep: int = 1) -> object:
                ids = [int(t) for t in input_ids[0].tolist()]
                logits = torch.full((1, 1, 256), -5.0, dtype=torch.float32)
                logits[0, 0, ord("A")] = 15.0
                return type("Out", (), {"past_key_values": {"ids": ids}, "logits": logits})()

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
                "encode": lambda _s, t, add_special_tokens=False: [int(b) for b in t.encode("utf-8")],
                "decode": lambda _s, tids, skip_special_tokens=False: bytes(int(t) for t in tids if 0 < int(t) < 256).decode("utf-8", errors="replace"),
            },
        )()
        ll_tok = worker_mod.llguidance.LLTokenizer(worker_mod.llguidance.TokenizerWrapper(byte_tok))

        eng = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
        eng.torch = torch
        eng.device = torch.device("cpu")
        eng.model = BranchModel()
        eng.tokenizer = byte_tok
        eng.ll_tokenizer = ll_tok
        eng.base_intermediate_size, eng.d_model, eng.reserved_slots, eng.extended_intermediate_size = 4, 4, 0, 4
        eng.modified_layers, eng.cartridges, eng.permanent_static_layers, eng.manifest_mode_grammars = set(), {"OrientTrunk": {}, "ModePayload:Read": {}}, {}, {}
        eng.active_bank = "Uninitialized"
        eng.runtime_provenance = {"requested_model": "Qwen/Qwen3.5-0.8B-Base"}

        # 1. Warm branch 1, then call `prefill(text="", reset_kv=True)` (empty root prefill):
        #    `last_logits`, `top_token_ids`, `last_captured_layers`, and `rope_deltas` MUST be cleared!
        worker_mod.handle_worker_request(eng, {"op": "prefill", "bank": "OrientTrunk", "text": "hi", "reset_kv": True})
        eng._last_captured_layers = {"22": {"pre_mlp": [1.0]}}
        empty_reset = worker_mod.handle_worker_request(
            eng, {"op": "prefill", "bank": "Base", "text": "", "reset_kv": True}
        )
        self.assertEqual(empty_reset["token_ids"], [])
        self.assertNotIn("top_token_ids", empty_reset)
        self.assertIsNone(eng.last_logits)
        self.assertEqual(eng._last_captured_layers, {})
        self.assertIsNone(eng.model.rope_deltas)
        self.assertIsNone(eng.model.model.rope_deltas)
        with self.assertRaises(RuntimeError):
            eng.sample_token("Base", "PayloadPen", "PayloadBody")

        # 2. Span-boundary grammar isolation: a non-stopped `active_ll_matcher` in `(OrientTrunk, ModeLabel)`
        #    is cleared automatically when `sample_token` enters `(ModePayload:Read, PayloadBody)` with `grammar_spec=None`:
        worker_mod.handle_worker_request(eng, {"op": "prefill", "bank": "OrientTrunk", "text": "hi", "reset_kv": True})
        eng.last_logits = torch.full((256,), -5.0, dtype=torch.float32)
        eng.last_logits[ord("X")] = 20.0
        eng.last_logits[ord("A")] = 50.0
        # Mount a 2-byte grammar `"XY"` in `(OrientTrunk, ModeLabel)` and consume only `'X'` (matcher NOT stopped!):
        s_mode = worker_mod.handle_worker_request(
            eng,
            {"op": "sample_token", "bank": "OrientTrunk", "phase": "ModeLabel", "grammar_spec": {"LarkGrammar": 'start: "XY"'}},
        )
        self.assertEqual(s_mode["token_id"], ord("X"))
        self.assertIsNotNone(eng.active_ll_matcher)
        # Switch directly to `(ModePayload:Read, PayloadBody)` with `grammar_spec=None`: stale `'Y'` matcher must NOT bleed!
        s_payload = worker_mod.handle_worker_request(
            eng, {"op": "sample_token", "bank": "ModePayload:Read", "phase": "PayloadBody"}
        )
        self.assertIsNone(eng.active_ll_matcher)
        self.assertEqual(s_payload["token_id"], ord("A"))

        # 3. `capture_layers_during(..., capture_residual=True)` fails closed if hook sees empty `inp` and no kwargs:
        class BadNoArgNorm:
            def register_forward_hook(self, fn: object, **kw: object) -> object:
                self._fn = fn
                return type("H", (), {"remove": lambda _s: None})()

            def fire_empty(self) -> None:
                self._fn(self, (), torch.ones(1, 1, 4))  # type: ignore[attr-defined]

        bad_norm = BadNoArgNorm()
        eng.model = type("M", (), {"model": type("I", (), {"layers": [type("L", (), {"post_attention_layernorm": bad_norm})()]})()})()
        with self.assertRaises(RuntimeError):
            eng.capture_layers_during([0], True, bad_norm.fire_empty)

    def test_clone_kv_slot_bit_exact_isolation_across_qwen35_hybrid_deltanet_gqa_and_legacy_caches(self) -> None:
        import torch
        from transformers.models.qwen3_5 import modeling_qwen3_5 as q35
        from qwen_worker.kv_slot import _KvSlotState, _clone_past_key_values

        # 1. Verify `_clone_past_key_values` deep-clones tuple caches, legacy `__dict__` DynamicCache
        #    (`key_cache`, `value_cache`, `conv_states`, `recurrent_states`), and `__slots__` objects with
        #    zero shared tensor storage:
        k0, v0 = torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0, 4.0]])
        tup_clone = _clone_past_key_values(((k0, v0),))
        tup_clone[0][0].add_(100.0)
        self.assertEqual(k0.tolist(), [[1.0, 2.0]])
        self.assertNotEqual(k0.untyped_storage().data_ptr(), tup_clone[0][0].untyped_storage().data_ptr())

        class LegacyHybridCache:
            def __init__(self) -> None:
                self.key_cache = [torch.tensor([1.0, 2.0]), None]
                self.value_cache = [torch.tensor([3.0, 4.0]), None]
                self.conv_states = [None, torch.tensor([[5.0, 6.0]])]
                self.recurrent_states = [None, torch.tensor([[7.0, 8.0]])]
                self._seen_tokens = 9

        legacy = LegacyHybridCache()
        legacy_cloned = _clone_past_key_values(legacy)
        assert legacy_cloned.conv_states[1] is not None and legacy.conv_states[1] is not None
        assert legacy_cloned.recurrent_states[1] is not None and legacy.recurrent_states[1] is not None
        legacy_cloned.conv_states[1].copy_(torch.tensor([[99.0, 99.0]]))
        legacy_cloned.recurrent_states[1].add_(50.0)
        legacy_cloned.key_cache[0].zero_()
        legacy_cloned._seen_tokens = 42
        self.assertEqual(legacy.conv_states[1].tolist(), [[5.0, 6.0]])
        self.assertEqual(legacy.recurrent_states[1].tolist(), [[7.0, 8.0]])
        self.assertEqual(legacy.key_cache[0].tolist(), [1.0, 2.0])
        self.assertEqual(legacy._seen_tokens, 9)

        class SlottedLayerCache:
            __slots__ = ("state_tensor", "meta")

            def __init__(self, t: torch.Tensor, meta: list[int]) -> None:
                self.state_tensor = t
                self.meta = meta

        slotted = SlottedLayerCache(torch.tensor([10.0, 20.0]), [1, 2])
        slotted_cloned = _clone_past_key_values(slotted)
        slotted_cloned.state_tensor.zero_()
        slotted_cloned.meta.append(3)
        self.assertEqual(slotted.state_tensor.tolist(), [10.0, 20.0])
        self.assertEqual(slotted.meta, [1, 2])

        # 2. Prove `ColdSeam4` bit-identical isolation on a real `Qwen3_5ForCausalLM` hybrid
        #    (`LinearAttentionLayer` Gated-DeltaNet + `DynamicLayer` Full-GQA) engine:
        torch.manual_seed(1234)
        cfg = q35.Qwen3_5TextConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_conv_kernel_dim=4,
        )
        mdl = q35.Qwen3_5ForCausalLM(cfg).eval()
        byte_map = {
            1: b"TRUNK",
            2: b"_PFX",
            3: b"\xf0\x9f",
            4: b"\xa6\x91",
            5: b"\xa6\x80",
        }
        tok = type(
            "HybridTok",
            (),
            {
                "_map": byte_map,
                "eos_token_id": 0,
                "bos_token_id": None,
                "special_token_ids": [0],
                "tokens": [b"<eos>"] + [bytes([i]) for i in range(1, 64)],
                "__len__": lambda _s: 64,
                "__call__": lambda _s, s: [1 + (ord(c) % 60) for c in s],
                "encode": lambda _s, t, add_special_tokens=False: [1 + (ord(c) % 60) for c in t],
                "decode": lambda _s, tids, skip_special_tokens=False: "".join(chr(65 + (int(t) % 26)) for t in tids),
            },
        )()
        ll_tok = worker_mod.llguidance.LLTokenizer(worker_mod.llguidance.TokenizerWrapper(tok))

        eng = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
        eng.torch = torch
        eng.device = torch.device("cpu")
        eng.model = mdl
        eng.tokenizer = tok
        eng.ll_tokenizer = ll_tok
        eng.base_intermediate_size, eng.d_model, eng.reserved_slots, eng.extended_intermediate_size = 31, 16, 1, 32
        eng.modified_layers, eng.cartridges, eng.permanent_static_layers, eng.manifest_mode_grammars = set(), {}, {}, {}
        eng.active_bank = "Base"
        eng._kv_slots = {"default": _KvSlotState()}
        eng._active_kv_slot_id = "default"
        eng.runtime_provenance = {"requested_model": "Qwen/Qwen3.5-0.8B-Base"}

        payload_bank = "ModePayload:Read"
        eng.modified_layers = {0}
        eng.cartridges[payload_bank] = {"0": _make_slot_entry(31, 32, 16)}
        eng.active_bank = "Uninitialized"
        prefix = "User prompt -> SHOW TABLES; -> DESCRIBE accounts;"
        suffix_a = "SELECT * FROM accounts;"
        suffix_b = "SELECT id, balance FROM accounts WHERE id = 7;"

        # Prefill shared multi-turn trunk and arm an incomplete UTF-8 byte state + active llguidance matcher:
        worker_mod.handle_worker_request(
            eng,
            {
                "op": "prefill",
                "kv_slot": "trunk",
                "bank": "Base",
                "text": prefix,
                "reset_kv": True,
                "capture_layers": [0, 1, 2, 3],
                "capture_residual": True,
            },
        )
        eng.select_kv_slot("trunk")
        eng.mount_grammar_cartridge({"LarkGrammar": 'start: "AB"'})
        self.assertIsNotNone(eng.active_ll_matcher)
        self.assertEqual(eng._decode_incremental_utf8_step(3), "")
        trunk_logits_before = eng._kv_slots["trunk"].last_logits.detach().clone()

        # Edge cases: same-slot clone, missing-src clone, and missing dst_kv_slot validation:
        same_resp = worker_mod.handle_worker_request(
            eng, {"op": "clone_kv_slot", "src_kv_slot": "trunk", "dst_kv_slot": "trunk"}
        )
        trunk_seq_len = len(eng._kv_slots["trunk"].session_token_ids)
        self.assertEqual(
            same_resp,
            {
                "status": "kv_slot_cloned",
                "src_kv_slot": "trunk",
                "dst_kv_slot": "trunk",
                "existed": True,
                "reprefilled": False,
                "seq_len": trunk_seq_len,
            },
        )
        missing_src_resp = worker_mod.handle_worker_request(
            eng, {"op": "clone_kv_slot", "src_kv_slot": "no_such_slot", "dst_kv_slot": "empty_dst"}
        )
        self.assertEqual(
            missing_src_resp,
            {
                "status": "kv_slot_cloned",
                "src_kv_slot": "no_such_slot",
                "dst_kv_slot": "empty_dst",
                "existed": False,
                "reprefilled": False,
                "seq_len": 0,
            },
        )
        self.assertNotIn("empty_dst", eng._kv_slots)
        with self.assertRaises(ValueError):
            worker_mod.handle_worker_request(eng, {"op": "clone_kv_slot", "src_kv_slot": "trunk", "dst_kv_slot": "  "})

        # Fork `trunk` -> `branch_a` and `trunk` -> `branch_b`:
        clone_a = worker_mod.handle_worker_request(
            eng, {"op": "clone_kv_slot", "src_kv_slot": "trunk", "dst_kv_slot": "branch_a"}
        )
        clone_b = worker_mod.handle_worker_request(
            eng, {"op": "clone_kv_slot", "src_kv_slot": "trunk", "dst_kv_slot": "branch_b"}
        )
        self.assertEqual(
            clone_a,
            {
                "status": "kv_slot_cloned",
                "src_kv_slot": "trunk",
                "dst_kv_slot": "branch_a",
                "existed": True,
                "reprefilled": False,
                "seq_len": trunk_seq_len,
            },
        )
        self.assertEqual(
            clone_b,
            {
                "status": "kv_slot_cloned",
                "src_kv_slot": "trunk",
                "dst_kv_slot": "branch_b",
                "existed": True,
                "reprefilled": False,
                "seq_len": trunk_seq_len,
            },
        )

        # Grammar matchers do NOT leak into cloned branches, while incomplete UTF-8 state carries over cleanly:
        self.assertIsNone(eng._kv_slots["branch_a"].active_ll_matcher)
        self.assertIsNone(eng._kv_slots["branch_b"].active_ll_matcher)
        eng.select_kv_slot("branch_a")
        self.assertEqual(eng._decode_incremental_utf8_step(4), "🦑")
        eng.select_kv_slot("branch_b")
        self.assertEqual(eng._decode_incremental_utf8_step(5), "🦀")

        # Verify distinct storage pointers across all 4 hybrid layers (`LinearAttentionLayer` + `DynamicLayer`):
        trunk_pkv = eng._kv_slots["trunk"].past_key_values
        branch_a_pkv = eng._kv_slots["branch_a"].past_key_values
        branch_b_pkv = eng._kv_slots["branch_b"].past_key_values
        for l_idx in range(4):
            t_lyr, a_lyr, b_lyr = trunk_pkv.layers[l_idx], branch_a_pkv.layers[l_idx], branch_b_pkv.layers[l_idx]
            if hasattr(t_lyr, "conv_states"):
                for st_idx in t_lyr.conv_states:
                    self.assertNotEqual(
                        t_lyr.conv_states[st_idx].untyped_storage().data_ptr(),
                        a_lyr.conv_states[st_idx].untyped_storage().data_ptr(),
                    )
                    self.assertNotEqual(
                        a_lyr.conv_states[st_idx].untyped_storage().data_ptr(),
                        b_lyr.conv_states[st_idx].untyped_storage().data_ptr(),
                    )
                    self.assertNotEqual(
                        a_lyr.recurrent_states[st_idx].untyped_storage().data_ptr(),
                        b_lyr.recurrent_states[st_idx].untyped_storage().data_ptr(),
                    )
            if hasattr(t_lyr, "keys") and t_lyr.keys is not None:
                self.assertNotEqual(t_lyr.keys.untyped_storage().data_ptr(), a_lyr.keys.untyped_storage().data_ptr())
                self.assertNotEqual(a_lyr.keys.untyped_storage().data_ptr(), b_lyr.keys.untyped_storage().data_ptr())

        # Step and prefill divergent suffix A in `branch_a` (mutating `conv_states` and `recurrent_states` in-place!):
        worker_mod.handle_worker_request(
            eng, {"op": "prefill", "kv_slot": "branch_a", "bank": "Base", "text": suffix_a, "reset_kv": False}
        )
        for extra_tid in (9, 14, 21):
            worker_mod.handle_worker_request(
                eng, {"op": "consume_token", "kv_slot": "branch_a", "bank": "Base", "token_id": extra_tid}
            )

        # Now prefill and step divergent suffix B in `branch_b` with full 4-layer capture:
        b_prefill = worker_mod.handle_worker_request(
            eng,
            {
                "op": "prefill",
                "kv_slot": "branch_b",
                "bank": "Base",
                "text": suffix_b,
                "reset_kv": False,
                "capture_layers": [0, 1, 2, 3],
                "capture_residual": True,
            },
        )
        b_cons = worker_mod.handle_worker_request(
            eng,
            {
                "op": "consume_token",
                "kv_slot": "branch_b",
                "bank": "Base",
                "token_id": 17,
                "capture_layers": [0, 1, 2, 3],
                "capture_residual": True,
            },
        )
        branch_b_logits = eng._kv_slots["branch_b"].last_logits.detach().clone()

        # Ground-truth oracle: fresh single-slot prefill of `prefix` followed by `suffix_b` + `consume_token(17)` from scratch!
        worker_mod.handle_worker_request(
            eng, {"op": "prefill", "kv_slot": "oracle_single", "bank": "Base", "text": prefix, "reset_kv": True}
        )
        oracle_prefill = worker_mod.handle_worker_request(
            eng,
            {
                "op": "prefill",
                "kv_slot": "oracle_single",
                "bank": "Base",
                "text": suffix_b,
                "reset_kv": False,
                "capture_layers": [0, 1, 2, 3],
                "capture_residual": True,
            },
        )
        oracle_cons = worker_mod.handle_worker_request(
            eng,
            {
                "op": "consume_token",
                "kv_slot": "oracle_single",
                "bank": "Base",
                "token_id": 17,
                "capture_layers": [0, 1, 2, 3],
                "capture_residual": True,
            },
        )
        oracle_logits = eng._kv_slots["oracle_single"].last_logits.detach().clone()

        self.assertEqual(b_prefill, oracle_prefill)
        self.assertEqual(b_cons, oracle_cons)
        self.assertTrue(torch.equal(branch_b_logits, oracle_logits))
        self.assertTrue(torch.equal(eng._kv_slots["trunk"].last_logits, trunk_logits_before))

        # Restore the same parent from recorded BPE forwards, including two byte fragments
        # that cannot be recovered by encoding their incremental decoded pieces separately.
        base_batches = [tok.encode(prefix), b_prefill["token_ids"], [17]]
        payload_batches = [[3], [4], *([tid] for tid in tok.encode("</sql"))]
        closing_batches = [[tok.encode(">")[0]], tok.encode("<|im_end|>\n")]
        for bank, batches in ((payload_bank, payload_batches), ("Base", closing_batches[:1])):
            for (tid,) in batches:
                worker_mod.handle_worker_request(eng, {
                    "op": "consume_token", "kv_slot": "branch_b", "bank": bank, "token_id": tid,
                })
        worker_mod.handle_worker_request(eng, {
            "op": "prefill", "kv_slot": "branch_b", "bank": "Base", "text": "<|im_end|>\n",
        })
        for bank, batches, reset in (
            ("Base", base_batches, True),
            (payload_bank, payload_batches, False),
            ("Base", closing_batches, False),
        ):
            with patch.object(eng, "_forward_tokens", wraps=eng._forward_tokens) as forward:
                replay = worker_mod.handle_worker_request(eng, {
                    "op": "prefill", "kv_slot": "replayed_parent", "bank": bank,
                    "reset_kv": reset, "token_batches": batches,
                })
                self.assertEqual([call.args[1] for call in forward.call_args_list], batches)
            self.assertEqual(replay["token_ids"], [tid for batch in batches for tid in batch])

        for slot in ("branch_b", "replayed_parent"):
            worker_mod.handle_worker_request(eng, {"op": "begin_task", "kv_slot": slot})
            for text in ("<|im_start|>user\nNow update the same record.<|im_end|>\n",
                         "<|im_start|>assistant\n<think>\n[MODE:"):
                worker_mod.handle_worker_request(eng, {
                    "op": "prefill", "kv_slot": slot, "bank": "Base", "text": text,
                })
        live, restored = (eng._kv_slots[name] for name in ("branch_b", "replayed_parent"))
        self.assertEqual(live.session_token_ids, restored.session_token_ids)
        self.assertTrue(torch.equal(live.last_logits, restored.last_logits))
        for original, replayed in zip(live.past_key_values.layers, restored.past_key_values.layers, strict=True):
            if hasattr(original, "conv_states"):
                for states in ("conv_states", "recurrent_states"):
                    for key, tensor in getattr(original, states).items():
                        self.assertTrue(torch.equal(tensor, getattr(replayed, states)[key]))
            else:
                self.assertTrue(torch.equal(original.keys, replayed.keys))
                self.assertTrue(torch.equal(original.values, replayed.values))

    def test_r2_07_qwen_post_forward_token_commit_poison_and_recovery(self) -> None:
        import torch

        class FaultInjectableModel:
            def __init__(self) -> None:
                self.model = type("Inner", (), {"layers": []})()
                self.fail_next = False
                self.call_count = 0
                self.fail_on_call_count: int | None = None

            def __call__(
                self,
                input_ids: torch.Tensor,
                past_key_values: object = None,
                use_cache: bool = True,
                logits_to_keep: int = 1,
            ) -> object:
                self.call_count += 1
                if self.fail_on_call_count is not None and self.call_count == self.fail_on_call_count:
                    self.fail_on_call_count = None
                    raise RuntimeError("fault on batch 2")
                if self.fail_next:
                    self.fail_next = False
                    raise RuntimeError("injected qwen forward fault")
                ids = [int(t) for t in input_ids[0].tolist()]
                prior = list(past_key_values["history"]) if isinstance(past_key_values, dict) else []
                logits = torch.full((1, 1, 24), -4.0, dtype=torch.float32)
                logits[0, 0, 7] = 10.0
                return type(
                    "Out",
                    (),
                    {"past_key_values": {"history": prior + ids} if use_cache else None, "logits": logits},
                )()

        class SimpleTok:
            def __len__(self) -> int:
                return 24

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [10, 11] if text else []

            def decode(self, tids: list[int], skip_special_tokens: bool = False) -> str:
                return "".join(f"<{int(t)}>" for t in tids)

        eng = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
        eng.torch = torch
        eng.device = torch.device("cpu")
        eng.model = FaultInjectableModel()
        eng.tokenizer = SimpleTok()
        eng.ll_tokenizer = None
        eng.base_intermediate_size, eng.d_model, eng.reserved_slots, eng.extended_intermediate_size = 4, 4, 0, 4
        eng.modified_layers, eng.cartridges, eng.permanent_static_layers, eng.manifest_mode_grammars = set(), {}, {}, {}
        eng.active_bank = "Uninitialized"
        eng.runtime_provenance = {"requested_model": "Qwen/Qwen3.5-0.8B-Base"}

        worker_mod.handle_worker_request(
            eng, {"op": "prefill", "kv_slot": "q_slot", "bank": "Base", "text": "ok", "reset_kv": True}
        )
        worker_mod.handle_worker_request(
            eng, {"op": "prefill", "kv_slot": "q_healthy", "bank": "Base", "text": "ok", "reset_kv": True}
        )
        self.assertEqual(eng._kv_slots["q_slot"].session_token_ids, [10, 11])

        # 1. Inject forward fault during `consume_token`: `session_token_ids` MUST NOT advance, and slot poisons!
        eng.model.fail_next = True
        with self.assertRaisesRegex(RuntimeError, "injected qwen forward fault"):
            worker_mod.handle_worker_request(
                eng, {"op": "consume_token", "kv_slot": "q_slot", "bank": "Base", "token_id": 19}
            )
        q_st = eng._kv_slots["q_slot"]
        self.assertEqual(q_st.session_token_ids, [10, 11])
        self.assertIsNone(q_st.past_key_values)
        self.assertIsNone(q_st.last_logits)
        self.assertEqual(getattr(q_st, "phase", None), "poisoned")

        # 2. Follow-up non-reset ops on `"q_slot"` fail closed while `"q_healthy"` remains clean:
        for bad_op in (
            {"op": "sample_token", "kv_slot": "q_slot", "bank": "Base"},
            {"op": "consume_token", "kv_slot": "q_slot", "bank": "Base", "token_id": 7},
            {"op": "prefill", "kv_slot": "q_slot", "bank": "Base", "token_batches": [[7]], "reset_kv": False},
        ):
            with self.assertRaisesRegex(RuntimeError, "kv_slot 'q_slot' is poisoned after failed/cancelled operation"):
                worker_mod.handle_worker_request(eng, bad_op)

        ok_peer = worker_mod.handle_worker_request(
            eng, {"op": "sample_token", "kv_slot": "q_healthy", "bank": "Base"}
        )
        self.assertEqual(ok_peer["token_id"], 7)

        # 3. `prefill(..., reset_kv=True)` recovers `"q_slot"` cleanly; fault on batch 2 of multi-batch prefill
        #    commits batch 1 only and poisons `"q_slot"`, then `reset_session` recovers cleanly:
        rec_pre = worker_mod.handle_worker_request(
            eng, {"op": "prefill", "kv_slot": "q_slot", "bank": "Base", "token_batches": [[1, 2]], "reset_kv": True}
        )
        self.assertEqual(rec_pre["token_ids"], [1, 2])
        self.assertEqual(getattr(eng._kv_slots["q_slot"], "phase", None), "idle_committed")

        eng.model.call_count = 0
        eng.model.fail_on_call_count = 2
        with self.assertRaisesRegex(RuntimeError, "fault on batch 2"):
            worker_mod.handle_worker_request(
                eng,
                {
                    "op": "prefill",
                    "kv_slot": "q_slot",
                    "bank": "Base",
                    "token_batches": [[3, 4], [5, 6]],
                    "reset_kv": True,
                },
            )
        self.assertEqual(eng._kv_slots["q_slot"].session_token_ids, [3, 4])
        self.assertIsNone(eng._kv_slots["q_slot"].past_key_values)
        self.assertEqual(getattr(eng._kv_slots["q_slot"], "phase", None), "poisoned")

        worker_mod.handle_worker_request(eng, {"op": "reset_session", "kv_slot": "q_slot"})
        self.assertEqual(getattr(eng._kv_slots["q_slot"], "phase", None), "idle_committed")
        self.assertEqual(eng._kv_slots["q_slot"].session_token_ids, [])


if __name__ == '__main__':
    unittest.main()
