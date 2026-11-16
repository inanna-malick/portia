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


if __name__ == '__main__':
    unittest.main()
