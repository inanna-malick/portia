#!/usr/bin/env python3
from __future__ import annotations

import codecs
import hashlib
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
    def test_same_slot_prefix_receipt_is_constant_size_and_tracks_last_bank_refresh(self) -> None:
        from qwen_worker.kv_slot import _KvSlotState
        from worker_common.banks import token_pair_wire_bytes

        engine = object.__new__(worker_mod.LiveQwen35Engine)
        slot = _KvSlotState(past_key_values=object(), last_logits=object(), kv_banks_sha256="mounted")
        engine._mounted_banks_sha256 = "mounted"
        engine._kv_slots = {"default": slot}
        slot.record_tokens([42] * 8192, "Base")
        req = {"op": "clone_kv_slot", "src_kv_slot": "default", "dst_kv_slot": "default"}
        with patch("qwen_worker.kv_slot.token_pair_wire_bytes", wraps=token_pair_wire_bytes) as encode:
            receipt = worker_mod.handle_worker_request(engine, req)
            self.assertEqual(encode.call_count, 1)
        self.assertFalse(receipt["reprefilled"])
        self.assertEqual(receipt["prefix_sha256"], hashlib.sha256(b"Base\t42\n" * 8192).hexdigest())
        slot.session_token_banks[-1] = slot.last_logits_bank = "OrientTrunk"
        changed = worker_mod.handle_worker_request(engine, req)
        self.assertEqual(changed["prefix_sha256"], hashlib.sha256(b"Base\t42\n" * 8191 + b"OrientTrunk\t42\n").hexdigest())
        engine._mounted_banks_sha256 = "reloaded"
        self.assertIsNone(worker_mod.handle_worker_request(engine, req)["prefix_sha256"])
        slot.session_token_ids.clear()
        slot.session_token_banks.clear()
        slot.record_tokens([99], "Base")
        slot.last_logits_bank = "Base"
        engine._mounted_banks_sha256 = "mounted"
        self.assertEqual(worker_mod.handle_worker_request(engine, req)["prefix_sha256"], hashlib.sha256(b"Base\t99\n").hexdigest())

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

        # 5. ConsumeToken with two PreMlpOnly capture layers:
        cons_resp = worker_mod.handle_worker_request(
            eng,
            {
                "op": "consume_token",
                "bank": "OrientTrunk",
                "pen": "RouterPen",
                "token_id": 19,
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

        # 6. Temperature + top_p sampling with the serialized Rust bank key:
        torch.manual_seed(0)
        temp_resp = worker_mod.handle_worker_request(
            eng,
            {
                "op": "sample_token",
                "bank": "ModePayload:Read",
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
                "prefix_sha256": hashlib.sha256(b"".join(
                    f"Base\t{tid}\n".encode() for tid in eng._kv_slots["trunk"].session_token_ids
                )).hexdigest(),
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

        poisoned_tip = worker_mod.handle_worker_request(
            eng, {"op": "clone_kv_slot", "src_kv_slot": "q_slot", "dst_kv_slot": "q_slot"}
        )
        self.assertFalse(poisoned_tip["existed"])
        self.assertIsNone(poisoned_tip["prefix_sha256"])
        self.assertEqual(q_st.phase, "poisoned")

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

        eng._worker_poisoned = False
        eng.model.fail_next = True
        requests = [
            {"op": "consume_token", "kv_slot": "q_healthy", "token_id": 19},
            {"op": "generate_raw_tokens", "kv_slot": "scratch", "prefix_slot_id": "q_slot",
             "max_new_tokens": 1, "stop_token_ids": []},
            {"op": "sample_token", "kv_slot": "q_healthy"},
            {"op": "runtime_metadata"},
            {"op": "consume_token", "kv_slot": "unused"},  # malformed request, independent of either fault
        ]
        stdout = io.StringIO()
        with (patch.object(worker_mod, "LiveQwen35Engine", return_value=eng),
              patch.object(sys, "argv", ["worker"]), patch.object(eng, "close"),
              patch.object(eng, "ensure_measured_hello", return_value=None),
              patch.object(sys, "stdin", io.StringIO("\n".join(map(json.dumps, requests)))),
              patch.object(sys, "stdout", stdout)):
            self.assertEqual(worker_mod.main(), 0)
        during, prefix, after, metadata, malformed = map(json.loads, stdout.getvalue().splitlines())
        for response, slot in [(during, "q_healthy"), (prefix, "q_slot"), (after, "q_healthy")]:
            self.assertEqual((response["error_kind"], response["kv_slot"]), ("slot_poisoned", slot))
        self.assertEqual(malformed["error_kind"], "request_error")
        self.assertTrue(metadata["executable_ready"])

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

    def test_astra_b13_and_c6_mux_shape_exact_zero_off_nonfinite_and_nested_scope(self) -> None:
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from qwen_worker.kv_slot import _KvSlotState
        from qwen_worker.siblings import _count_recursive_hooks
        from worker_common.banks import widen_qwen_mlp_projections

        d_model, base_m = 16, 32
        cfg = Qwen3Config(
            vocab_size=64,
            hidden_size=d_model,
            intermediate_size=base_m,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            tie_word_embeddings=False,
        )
        model = Qwen3ForCausalLM(cfg).to(dtype=torch.float32).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.model.norm.weight.fill_(1.0)
            for lyr in model.model.layers:
                lyr.input_layernorm.weight.fill_(1.0)
                lyr.post_attention_layernorm.weight.fill_(1.0)
                if hasattr(lyr.self_attn, "q_norm"):
                    lyr.self_attn.q_norm.weight.fill_(1.0)
                if hasattr(lyr.self_attn, "k_norm"):
                    lyr.self_attn.k_norm.weight.fill_(1.0)
            # Token 7 and 8 put 4.0 on coord 0 -> RMS(x) = sqrt(16 / 16) = 1.0 -> pre_mlp[..., 0] == 4.0 (`2**2`):
            model.model.embed_tokens.weight[7, 0] = 4.0
            model.model.embed_tokens.weight[8, 0] = 4.0
            model.lm_head.weight[10, 0] = 2.0
            model.lm_head.weight[20, 1] = 1.0

        eng = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
        eng.torch = torch
        eng.device = torch.device("cpu")
        eng.load_dtype = torch.float32
        eng.model = model
        eng.d_model = d_model
        eng.base_intermediate_size = base_m
        eng.reserved_slots = 4
        eng.extended_intermediate_size = widen_qwen_mlp_projections(
            model.model.layers, base_m, 4, torch_mod=torch
        )
        eng.modified_layers = {0}
        # `ModePlan:Read`: wg=2**13, wu=2**13, wd=2**12 on pre_mlp[0]~2**2 -> v_delta[..., 1] ~ 2**42 > 2**41!
        huge_gate = [[float(2**13) if c == 0 else 0.0 for c in range(d_model)]]
        huge_up = [[float(2**13) if c == 0 else 0.0 for c in range(d_model)]]
        huge_down = [[float(2**12)] if r == 1 else [0.0] for r in range(d_model)]
        # `ModePlan:Write`: finite weights (2**64), whose `silu(wg @ x) * (wu @ x)` overflows fp32 -> Inf & 0*Inf = NaN!
        ovf_gate = [[float(2**64) if c == 0 else 0.0 for c in range(d_model)]]
        ovf_up = [[float(2**64) if c == 0 else 0.0 for c in range(d_model)]]
        ovf_down = [[float(2**10)] if r == 1 else [0.0] for r in range(d_model)]
        # `OrientTrunk`: modest +8.0 write to coord 1 for per-position & nested-scope checks:
        unit_gate = [[2.0 if c == 0 else 0.0 for c in range(d_model)]]
        unit_up = [[1.0 if c == 0 else 0.0 for c in range(d_model)]]
        unit_down = [[1.0] if r == 1 else [0.0] for r in range(d_model)]

        eng.cartridges = {
            "ModePlan:Read": {"0": [{"slot_lo": base_m, "slot_hi": base_m + 1, "w_gate": huge_gate, "w_up": huge_up, "w_down": huge_down}]},
            "ModePlan:Write": {"0": [{"slot_lo": base_m + 1, "slot_hi": base_m + 2, "w_gate": ovf_gate, "w_up": ovf_up, "w_down": ovf_down}]},
            "OrientTrunk": {"0": [{"slot_lo": base_m + 2, "slot_hi": base_m + 3, "w_gate": unit_gate, "w_up": unit_up, "w_down": unit_down}]},
        }
        eng.permanent_static_layers = {}
        eng.manifest_mode_grammars = {}
        eng.active_bank = "Uninitialized"
        eng._in_mux_scope = False
        eng._worker_poisoned = False
        eng._kv_slots = {"default": _KvSlotState()}
        eng._active_kv_slot_id = "default"
        eng._mount_bank("Base")

        two_toks = torch.tensor([[7, 8]], dtype=torch.long)
        with torch.no_grad():
            base_mlp_out: list[torch.Tensor] = []
            h_cap = model.model.layers[0].mlp.register_forward_hook(
                lambda _m, _a, o: base_mlp_out.append((o[0] if isinstance(o, tuple) else o).detach().clone())
            )
            try:
                base_logits = model(input_ids=two_toks, use_cache=False).logits.detach().clone()
            finally:
                h_cap.remove()

        # B13 Witness A: `flags_buf` shape `[3, 1]` on `seq_len=2` MUST raise `ValueError` (never broadcast `[-1]`)!
        flags_3x1 = torch.tensor([[1.0], [1.0], [0.0]], dtype=torch.float32)
        with self.assertRaises(ValueError):
            with eng.mux_scope(["OrientTrunk"], flags_3x1):
                with torch.no_grad():
                    model(input_ids=two_toks, use_cache=False)
        self.assertFalse(eng._in_mux_scope)
        self.assertEqual(_count_recursive_hooks(model), 0)

        # Also reject wrong bank count, 3-D rank, and non-binary entries immediately:
        for bad_flags in (
            torch.tensor([[1.0, 0.0]], dtype=torch.float32),
            torch.tensor([[[1.0]]], dtype=torch.float32),
            torch.tensor([[0.25]], dtype=torch.float32),
        ):
            with self.assertRaises(ValueError):
                with eng.mux_scope(["OrientTrunk"], bad_flags):
                    pass

        # B13 Witness B: Disabled bank with `v_delta = 2**41` (and disabled `ModePlan:Write` producing Inf/NaN)
        # contributes exact `0.0` (`0` leak), whereas enabled `ModePlan:Write` raises `RuntimeError`!
        off_flags_2x2 = torch.zeros((2, 2), dtype=torch.float32)
        mux_mlp_out: list[torch.Tensor] = []
        with eng.mux_scope(["ModePlan:Read", "ModePlan:Write"], off_flags_2x2):
            h_mux = model.model.layers[0].mlp.register_forward_hook(
                lambda _m, _a, o: mux_mlp_out.append((o[0] if isinstance(o, tuple) else o).detach().clone())
            )
            try:
                with torch.no_grad():
                    mux_off_logits = model(input_ids=two_toks, use_cache=False).logits.detach().clone()
            finally:
                h_mux.remove()
        self.assertEqual(float(mux_mlp_out[0][0, :, 1].abs().max().item()), 0.0)
        self.assertTrue(torch.equal(mux_mlp_out[0], base_mlp_out[0]))
        self.assertTrue(torch.equal(mux_off_logits, base_logits))

        # Sanity-check that enabling `ModePlan:Read` really did produce `2**41` inside the MLP delta:
        on_huge_mlp: list[torch.Tensor] = []
        with eng.mux_scope(["ModePlan:Read"], torch.ones((1,), dtype=torch.float32)):
            h_on = model.model.layers[0].mlp.register_forward_hook(
                lambda _m, _a, o: on_huge_mlp.append((o[0] if isinstance(o, tuple) else o).detach().clone())
            )
            try:
                with torch.no_grad():
                    model(input_ids=two_toks, use_cache=False)
            finally:
                h_on.remove()
        self.assertGreater(float(on_huge_mlp[0][0, 0, 1].item()), float(2**41))

        # Enabling `ModePlan:Write` raises `RuntimeError` on non-finite enabled delta:
        with self.assertRaises(RuntimeError):
            with eng.mux_scope(["ModePlan:Write"], torch.tensor([[0.0], [1.0]], dtype=torch.float32)):
                with torch.no_grad():
                    model(input_ids=two_toks, use_cache=False)

        # C6 Witness A: Nested `mux_scope` raises `RuntimeError` before installing duplicate hooks;
        # outer scope stays intact until exit and never double-adds bank deltas!
        unit_on = torch.tensor([[1.0]], dtype=torch.float32)
        with eng.mux_scope(["OrientTrunk"], unit_on):
            hooks_outer = _count_recursive_hooks(model)
            self.assertEqual(hooks_outer, 1)
            with self.assertRaisesRegex(RuntimeError, "Nested mux_scope is forbidden"):
                with eng.mux_scope(["OrientTrunk"], unit_on):
                    pass
            self.assertTrue(eng._in_mux_scope)
            self.assertEqual(_count_recursive_hooks(model), 1)
            with torch.no_grad():
                single_scope_logits = model(input_ids=two_toks, use_cache=False).logits.detach().clone()
        self.assertFalse(eng._in_mux_scope)
        self.assertEqual(_count_recursive_hooks(model), 0)

        eng._mount_bank("OrientTrunk")
        with torch.no_grad():
            mounted_unit_logits = model(input_ids=two_toks, use_cache=False).logits.detach().clone()
        self.assertTrue(torch.allclose(single_scope_logits, mounted_unit_logits, atol=1e-5))

    def test_astra_b14_sample_token_bank_refresh_and_clone_reprefill_spans_bank_check(self) -> None:
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from qwen_worker.kv_slot import _KvSlotState
        from worker_common.banks import widen_qwen_mlp_projections

        d_model, base_m = 16, 32
        cfg = Qwen3Config(
            vocab_size=32,
            hidden_size=d_model,
            intermediate_size=base_m,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            tie_word_embeddings=False,
        )
        model = Qwen3ForCausalLM(cfg).to(dtype=torch.float32).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.model.norm.weight.fill_(1.0)
            for lyr in model.model.layers:
                lyr.input_layernorm.weight.fill_(1.0)
                lyr.post_attention_layernorm.weight.fill_(1.0)
                if hasattr(lyr.self_attn, "q_norm"):
                    lyr.self_attn.q_norm.weight.fill_(1.0)
                if hasattr(lyr.self_attn, "k_norm"):
                    lyr.self_attn.k_norm.weight.fill_(1.0)
            # Token 7 writes coord 0; Token 8 writes coord 2.
            # Layer-0 `ModePayload:Read` writes coord 3, which Layer-1 causal attention carries across KV into coord 4!
            model.model.embed_tokens.weight[7, 0] = 4.0
            model.model.embed_tokens.weight[8, 2] = 4.0
            attn1 = model.model.layers[1].self_attn
            attn1.v_proj.weight[0, 3] = 4.0
            attn1.o_proj.weight[4, 0] = 8.0
            # Under `Base`: token 11 wins on [7], token 12 wins on [7, 8].
            # Under `ModePayload:Read` on [7]: coord 3 & 4 flip winner to token 22 on [7], and carried KV flips [7, 8] to 23!
            model.lm_head.weight[11, 0] = 6.0
            model.lm_head.weight[22, 3] = 24.0
            model.lm_head.weight[12, 2] = 6.0
            model.lm_head.weight[23, 4] = 24.0

        tok = type(
            "TinyModeTok",
            (),
            {
                "_map": {7: b"P7", 8: b"P8", 11: b"BASE_WIN", 12: b"BASE_CONT", 22: b"MODEA_WIN", 23: b"MODEA_CONT"},
                "__len__": lambda _s: 32,
                "encode": lambda _s, text, add_special_tokens=False: [7] if text else [],
                "decode": lambda _s, tids, skip_special_tokens=False: "".join(f"<{int(t)}>" for t in tids),
            },
        )()

        eng = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
        eng.torch = torch
        eng.device = torch.device("cpu")
        eng.load_dtype = torch.float32
        eng.model = model
        eng.tokenizer = tok
        eng.ll_tokenizer = None
        eng.d_model = d_model
        eng.base_intermediate_size = base_m
        eng.reserved_slots = 4
        eng.extended_intermediate_size = widen_qwen_mlp_projections(
            model.model.layers, base_m, 4, torch_mod=torch
        )
        mode_a_entry = {
            "slot_lo": base_m,
            "slot_hi": base_m + 1,
            "w_gate": [[4.0 if c == 0 else 0.0 for c in range(d_model)]],
            "w_up": [[2.0 if c == 0 else 0.0 for c in range(d_model)]],
            "w_down": [[6.0] if r == 3 else [0.0] for r in range(d_model)],
        }
        eng.modified_layers = {0}
        eng.cartridges = {"ModePayload:Read": {"0": [mode_a_entry]}}
        eng.permanent_static_layers = {}
        eng.manifest_mode_grammars = {}
        eng.active_bank = "Uninitialized"
        eng._in_mux_scope = False
        eng._worker_poisoned = False
        eng._kv_slots = {"default": _KvSlotState()}
        eng._active_kv_slot_id = "default"
        eng.runtime_provenance = {"requested_model": "Qwen/Qwen3-0.6B-Base", "cartridge_mounted": True}

        # Clean reference oracle for `[7]` prefilled directly under `"ModePayload:Read"`:
        worker_mod.handle_worker_request(
            eng, {"op": "prefill", "kv_slot": "oracle_mode_a", "bank": "ModePayload:Read", "token_batches": [[7]], "reset_kv": True}
        )
        oracle_mode_a_slot = eng._kv_slots["oracle_mode_a"]
        oracle_mode_a_logits = oracle_mode_a_slot.last_logits.detach().clone()
        self.assertEqual(int(torch.argmax(oracle_mode_a_logits).item()), 22)

        # B14 Witness 1: `prefill([7], bank="Base")` -> `sample_token(bank="ModePayload:Read")` refreshes logits under `"ModePayload:Read"`!
        worker_mod.handle_worker_request(
            eng, {"op": "prefill", "kv_slot": "s_sample", "bank": "Base", "token_batches": [[7]], "reset_kv": True}
        )
        self.assertEqual(eng._kv_slots["s_sample"].last_logits_bank, "Base")
        self.assertEqual(int(torch.argmax(eng._kv_slots["s_sample"].last_logits).item()), 11)

        samp_out = worker_mod.handle_worker_request(
            eng, {"op": "sample_token", "kv_slot": "s_sample", "bank": "ModePayload:Read", "phase": "PayloadBody"}
        )
        self.assertEqual((samp_out["token_id"], samp_out["token_piece"]), (22, "MODEA_WIN"))
        self.assertEqual(eng._kv_slots["s_sample"].last_logits_bank, "ModePayload:Read")
        self.assertEqual(eng._kv_slots["s_sample"].session_token_banks, ["ModePayload:Read"])
        self.assertTrue(torch.equal(eng._kv_slots["s_sample"].last_logits, oracle_mode_a_logits))

        # Also verify when `past_key_values` & `last_logits` are cleared (e.g. post-reload recorded-bank replay):
        worker_mod.handle_worker_request(
            eng, {"op": "prefill", "kv_slot": "s_cold_replay", "bank": "Base", "token_batches": [[7]], "reset_kv": True}
        )
        eng._kv_slots["s_cold_replay"].past_key_values = None
        eng._kv_slots["s_cold_replay"].last_logits = None
        cold_samp = worker_mod.handle_worker_request(
            eng, {"op": "sample_token", "kv_slot": "s_cold_replay", "bank": "ModePayload:Read", "phase": "PayloadBody"}
        )
        self.assertEqual(cold_samp["token_id"], 22)
        self.assertEqual(eng._kv_slots["s_cold_replay"].last_logits_bank, "ModePayload:Read")
        self.assertEqual(eng._kv_slots["s_cold_replay"].session_token_banks, ["ModePayload:Read"])
        self.assertTrue(torch.equal(eng._kv_slots["s_cold_replay"].last_logits, oracle_mode_a_logits))

        # B14 Witness 2: `clone_kv_slot_with_role` with `reprefill_spans` having same token `[7]` under `"ModePayload:Read"`
        # MUST reprefill (`reprefilled == True`) instead of fast-copying `"Base"` KV, while leaving parent untouched!
        worker_mod.handle_worker_request(
            eng, {"op": "prefill", "kv_slot": "parent_base", "bank": "Base", "token_batches": [[7]], "reset_kv": True}
        )
        parent_slot = eng._kv_slots["parent_base"]
        parent_logits_snap = parent_slot.last_logits.detach().clone()
        parent_k0_snap = parent_slot.past_key_values.layers[1].keys.detach().clone()

        clone_resp = worker_mod.handle_worker_request(
            eng,
            {
                "op": "clone_kv_slot",
                "src_kv_slot": "parent_base",
                "dst_kv_slot": "child_mode_a",
                "reprefill_spans": [{"bank": "ModePayload:Read", "token_ids": [7]}],
            },
        )
        self.assertEqual(
            clone_resp,
            {
                "status": "kv_slot_cloned",
                "src_kv_slot": "parent_base",
                "dst_kv_slot": "child_mode_a",
                "existed": True,
                "reprefilled": True,
                "seq_len": 1,
            },
        )
        child_slot = eng._kv_slots["child_mode_a"]
        self.assertEqual(child_slot.session_token_ids, [7])
        self.assertEqual(child_slot.session_token_banks, ["ModePayload:Read"])
        self.assertEqual(child_slot.last_logits_bank, "ModePayload:Read")
        self.assertTrue(torch.equal(child_slot.last_logits, oracle_mode_a_logits))
        for l_idx in range(2):
            self.assertTrue(
                torch.equal(
                    child_slot.past_key_values.layers[l_idx].keys,
                    oracle_mode_a_slot.past_key_values.layers[l_idx].keys,
                )
            )
            self.assertTrue(
                torch.equal(
                    child_slot.past_key_values.layers[l_idx].values,
                    oracle_mode_a_slot.past_key_values.layers[l_idx].values,
                )
            )

        # Verify parent retained its exact `"Base"` logits, KV, bank history, and greedy winner `11`:
        self.assertEqual(parent_slot.session_token_banks, ["Base"])
        self.assertEqual(parent_slot.last_logits_bank, "Base")
        self.assertTrue(torch.equal(parent_slot.last_logits, parent_logits_snap))
        self.assertTrue(torch.equal(parent_slot.past_key_values.layers[1].keys, parent_k0_snap))
        parent_samp = worker_mod.handle_worker_request(
            eng, {"op": "sample_token", "kv_slot": "parent_base", "bank": "Base", "phase": "PayloadBody"}
        )
        self.assertEqual(parent_samp["token_id"], 11)

        # Verify child's KV history genuinely carries `"ModePayload:Read"` into downstream `"Base"` token `8` (`23` vs `12`):
        worker_mod.handle_worker_request(
            eng, {"op": "consume_token", "kv_slot": "child_mode_a", "bank": "Base", "token_id": 8}
        )
        worker_mod.handle_worker_request(
            eng, {"op": "consume_token", "kv_slot": "oracle_mode_a", "bank": "Base", "token_id": 8}
        )
        worker_mod.handle_worker_request(
            eng, {"op": "consume_token", "kv_slot": "parent_base", "bank": "Base", "token_id": 8}
        )
        self.assertTrue(torch.equal(child_slot.last_logits, oracle_mode_a_slot.last_logits))
        self.assertEqual(int(torch.argmax(child_slot.last_logits).item()), 23)
        self.assertEqual(int(torch.argmax(parent_slot.last_logits).item()), 12)

        # Matching per-token banks `[ModePayload:Read, Base]` + matching `last_logits_bank` ("Base") DOES fast-clone (`reprefilled == False`):
        fast_resp = worker_mod.handle_worker_request(
            eng,
            {
                "op": "clone_kv_slot",
                "src_kv_slot": "child_mode_a",
                "dst_kv_slot": "child_mode_a_fast",
                "reprefill_spans": [
                    {"bank": "ModePayload:Read", "token_ids": [7]},
                    {"bank": "Base", "token_ids": [8]},
                ],
            },
        )
        self.assertFalse(fast_resp["reprefilled"])
        self.assertEqual(fast_resp["seq_len"], 2)

    def test_astra_c6_nn_module_cache_deep_clone_storage_isolation(self) -> None:
        import torch
        from qwen_worker.kv_slot import _KvSlotState, _clone_past_key_values

        class MockModuleKvCache(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                k_buf = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
                self.register_buffer("k_buf", k_buf)
                self.key_cache = [self.k_buf, torch.tensor([[5.0, 6.0]], dtype=torch.float32)]
                self.value_cache = [
                    torch.tensor([[7.0, 8.0], [9.0, 10.0]], dtype=torch.float32),
                    torch.tensor([[11.0, 12.0]], dtype=torch.float32),
                ]

        class MockModuleLayer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.keys = torch.tensor([[[[1.0, 2.0]]]], dtype=torch.float32)
                self.values = torch.tensor([[[[3.0, 4.0]]]], dtype=torch.float32)

        class MockModuleLayeredCache(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = torch.nn.ModuleList([MockModuleLayer()])

        # 1. Direct `_clone_past_key_values` on `nn.Module`-subclass `.key_cache`/`.value_cache` cache:
        parent_cache = MockModuleKvCache()
        self.assertTrue(callable(getattr(parent_cache, "parameters", None)))
        child_cache = _clone_past_key_values(parent_cache)
        self.assertIsNot(child_cache, parent_cache)
        self.assertIs(child_cache.key_cache[0], child_cache.k_buf)
        for idx in range(2):
            self.assertNotEqual(
                parent_cache.key_cache[idx].untyped_storage().data_ptr(),
                child_cache.key_cache[idx].untyped_storage().data_ptr(),
            )
            self.assertNotEqual(
                parent_cache.value_cache[idx].untyped_storage().data_ptr(),
                child_cache.value_cache[idx].untyped_storage().data_ptr(),
            )
        child_cache.key_cache[0].add_(100.0)
        child_cache.key_cache[1].zero_()
        child_cache.value_cache[0].fill_(-9.0)
        self.assertEqual(parent_cache.k_buf.tolist(), [[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(parent_cache.key_cache[0].tolist(), [[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(parent_cache.key_cache[1].tolist(), [[5.0, 6.0]])
        self.assertEqual(parent_cache.value_cache[0].tolist(), [[7.0, 8.0], [9.0, 10.0]])

        # 2. End-to-end `clone_kv_slot` fast-clone with `nn.Module`-backed `.key_cache` & `.layers` caches:
        eng = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
        eng.torch = torch
        eng.device = torch.device("cpu")
        eng.model = type("StubM", (), {"model": type("Inner", (), {"layers": []})()})()
        eng.cartridges = {}
        eng.active_bank = "Base"
        eng._worker_poisoned = False

        parent_layered = MockModuleLayeredCache()
        eng._kv_slots = {
            "p_kv": _KvSlotState(
                past_key_values=MockModuleKvCache(),
                last_logits=torch.tensor([1.0, 2.0]),
                session_token_ids=[7],
                session_token_banks=["Base"],
            ),
            "p_lyr": _KvSlotState(
                past_key_values=parent_layered,
                last_logits=torch.tensor([3.0, 4.0]),
                session_token_ids=[7],
                session_token_banks=["Base"],
            ),
        }
        eng._active_kv_slot_id = "p_kv"

        self.assertTrue(eng.clone_kv_slot("p_kv", "c_kv"))
        self.assertTrue(eng.clone_kv_slot("p_lyr", "c_lyr"))

        eng._kv_slots["c_kv"].past_key_values.key_cache[0].fill_(999.0)
        eng._kv_slots["c_kv"].past_key_values.value_cache[1].fill_(-777.0)
        eng._kv_slots["c_lyr"].past_key_values.layers[0].keys.fill_(555.0)
        eng._kv_slots["c_lyr"].past_key_values.layers[0].values.fill_(-444.0)

        self.assertEqual(eng._kv_slots["p_kv"].past_key_values.key_cache[0].tolist(), [[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(eng._kv_slots["p_kv"].past_key_values.value_cache[1].tolist(), [[11.0, 12.0]])
        self.assertEqual(eng._kv_slots["p_lyr"].past_key_values.layers[0].keys.tolist(), [[[[1.0, 2.0]]]])
        self.assertEqual(eng._kv_slots["p_lyr"].past_key_values.layers[0].values.tolist(), [[[[3.0, 4.0]]]])


if __name__ == '__main__':
    unittest.main()
