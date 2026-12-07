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
from types import SimpleNamespace
from unittest.mock import Mock, patch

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


class QwenWorkerMpsAndBitmaskTests(unittest.TestCase):
    def test_thinking_vocabulary_from_cached_qwen_checkpoints(self) -> None:
        import torch
        from transformers import AutoTokenizer
        from worker_common.checkpoint import try_resolve_cached_snapshot_dir
        from worker_common.sampling import QwenSamplingVocabulary

        models = [
            ("Qwen/Qwen3.5-0.8B-Base", 248044, 248069, 248077, 248320),
            ("Qwen/Qwen3.5-0.8B", 248044, 248069, 248077, 248320),
            ("Qwen/Qwen3-0.6B-Base", 151643, 151668, 151669, 151936),
        ]
        for model, plain, close, width, head in models:
            with self.subTest(model=model):
                snapshot = try_resolve_cached_snapshot_dir(model)
                if snapshot is None:
                    self.skipTest(f"no cached tokenizer for {model}")
                tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
                vocabulary = QwenSamplingVocabulary.from_tokenizer(tok)
                self.assertEqual((vocabulary.plain_size, vocabulary.think_close, vocabulary.effective_size),
                                 (plain, close, width))
                logits = torch.zeros(head)
                ordinary = vocabulary.mask_logits(logits)
                thinking = vocabulary.mask_logits(logits, "ThinkingBody")
                self.assertTrue(torch.isfinite(ordinary[:width]).all())
                self.assertTrue(torch.isneginf(ordinary[width:]).all())
                self.assertTrue(torch.isfinite(thinking[:plain]).all())
                self.assertEqual(torch.isfinite(thinking[plain:]).nonzero().flatten().tolist(), [close - plain])
                for phase in ("PlanBody", "PayloadBody"):
                    prose = vocabulary.mask_logits(logits, phase)
                    self.assertTrue(torch.isfinite(prose[:plain]).all())
                    self.assertTrue(torch.isneginf(prose[plain:]).all())
                    self.assertTrue(torch.equal(vocabulary.mask_logits(logits, phase, constrained=True), ordinary))
                self.assertTrue(torch.isfinite(logits).all())

    def test_payload_mask_seals_eos_specials_padding_and_stopped_matcher(self) -> None:
        import torch

        engine = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
        engine.torch = torch
        engine.ll_tokenizer = SimpleNamespace(vocab_size=32, eos_token=23)
        engine.tokenizer = type("Tokenizer", (), {"all_special_ids": [24, 25], "__len__": lambda self: 28})()
        matcher = Mock()
        matcher.is_error.return_value = False
        matcher.is_accepting.return_value = True
        matcher.is_stopped.return_value = False
        logits = torch.zeros(64)
        with patch.object(worker_mod.llguidance.torch, 'fill_next_token_bitmask',
                          side_effect=lambda matcher, mask, row: mask[row].fill_(-1)):
            masked = engine._apply_ll_bitmask(matcher, logits)
            self.assertTrue(torch.isneginf(masked[[23, 24, 25]]).all())
            self.assertTrue(torch.isneginf(masked[28:]).all())
            self.assertEqual(masked[22], 0)
            matcher.is_stopped.return_value = True
            with self.assertRaisesRegex(RuntimeError, 'no finite legal token'):
                engine._apply_ll_bitmask(matcher, logits)
            stopped = engine._apply_ll_bitmask(matcher, logits, legal_stop_token_ids=(25,))
            self.assertEqual(torch.isfinite(stopped).nonzero().flatten().tolist(), [25])
            with self.assertRaisesRegex(RuntimeError, "no finite legal token"):
                engine._apply_ll_bitmask(matcher, logits, legal_stop_token_ids=(31,))

    def test_unconstrained_sampling_preserves_added_words_above_reserved_ids(self) -> None:
        import torch
        from worker_common.sampling import QwenSamplingVocabulary

        class Tokenizer:
            all_special_ids = [3]
            backend_tokenizer = SimpleNamespace(
                token_to_id={"</think>": 6, "<|im_start|>": 3, "<|im_end|>": 5}.get,
                get_added_tokens_decoder=lambda: {5: SimpleNamespace(special=True),
                                                  7: SimpleNamespace(special=False)},
            )

            def __len__(self):
                return 8

        vocab = QwenSamplingVocabulary.from_tokenizer(Tokenizer())
        logits = torch.zeros(10)
        for phase in ("PlanBody", "PayloadBody", "ThinkingBody"):
            actual = torch.isfinite(vocab.mask_logits(logits, phase)).nonzero().flatten().tolist()
            self.assertEqual(actual, [0, 1, 2, 4, 6, 7] if phase == "ThinkingBody" else [0, 1, 2, 4, 7])

    def test_payload_matcher_errors_reset_decoder_and_never_return_a_token(self) -> None:
        import torch

        engine = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
        engine.torch = torch
        engine.ll_tokenizer = SimpleNamespace(vocab_size=32, eos_token=23)
        engine.tokenizer = range(32)
        slot = engine._current_slot()
        slot.last_logits = torch.zeros(32)
        for fault in ('before bitmask', 'during bitmask', 'during consume_token', 'mask exhaustion'):
            engine.reset_task_execution_state()
            slot.active_grammar_span_key = ('Base', 'PayloadBody')
            matcher = Mock()
            matcher.is_stopped.return_value = matcher.is_accepting.return_value = False
            matcher.get_error.return_value = 'ParserTooComplex'
            matcher.is_error.return_value = fault == 'before bitmask'
            slot.active_ll_matcher = matcher
            slot.utf8_decoder.push_token_bytes(b'\xc3')

            def fill(current, mask, row):
                mask[row].fill_(0 if fault == 'mask exhaustion' else -1)
                current.is_error.return_value = fault == 'during bitmask'

            def consume(_token):
                matcher.is_error.return_value = True
                return True

            matcher.consume_token.side_effect = consume
            reason = 'no finite legal token' if fault == 'mask exhaustion' else 'matcher error during .*: ParserTooComplex'
            with self.subTest(fault=fault), patch.object(engine, '_mount_bank'), patch.object(
                worker_mod.llguidance.torch, 'fill_next_token_bitmask', side_effect=fill
            ), self.assertRaisesRegex(RuntimeError, reason):
                engine.sample_token('Base')
            self.assertIsNone(slot.active_ll_matcher)
            self.assertEqual(slot.utf8_decoder.getstate()[0], b'')
            with patch('qwen_worker.engine.sample_next_token') as sample, self.assertRaisesRegex(RuntimeError, reason):
                engine.sample_token('Base', grammar_spec=None)
            sample.assert_not_called()

    def test_sample_capture_follows_refreshed_bank_and_uncaptured_forward(self) -> None:
        import torch

        engine = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
        engine.torch, engine.device = torch, torch.device('cpu')
        engine.tokenizer = range(8)
        engine.cartridges, engine.manifest_mode_grammars = {'OrientTrunk': {}}, {}
        norm = torch.nn.Identity()

        class Model:
            model = SimpleNamespace(layers=[SimpleNamespace(post_attention_layernorm=norm)])

            def __call__(self, **kwargs):
                value = 3 if engine.active_bank == 'Base' else 7
                norm(torch.tensor([[[value]]]))
                return SimpleNamespace(cache=None, logits=torch.arange(8).reshape(1, 1, 8))

        engine.model = Model()
        with patch.object(engine, '_mount_bank', side_effect=lambda bank: setattr(engine, 'active_bank', bank)), patch.object(engine, '_decode_incremental_utf8_step', return_value='x'):
            req = {'op': 'prefill', 'token_batches': [[1]], 'capture_layers': [0]}
            self.assertEqual(worker_mod.handle_worker_request(engine, req)['captured_layers']['0']['pre_mlp'], [3.0])
            sample = {'op': 'sample_token', 'bank': 'OrientTrunk', 'capture_layers': [0], 'capture_residual': True}
            self.assertEqual(worker_mod.handle_worker_request(engine, sample)['captured_layers']['0'], {'pre_mlp': [7.0], 'residual': [7.0]})
            engine.consume_token('Base', 2)
            self.assertFalse(engine._last_captured_layers)
            self.assertEqual(worker_mod.handle_worker_request(engine, {**sample, 'bank': 'Base'})['captured_layers']['0']['residual'], [3.0])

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
        eng.manifest_mode_grammars = {"ModePayload:Read": {"LarkGrammar": 'start: "SELECT 1;\\n</sql>"'}}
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
        self.assertTrue(eng.active_ll_matcher.is_stopped())
        self.assertFalse(eng.active_ll_matcher.is_error())
        with patch('qwen_worker.engine.sample_next_token') as sample, self.assertRaisesRegex(RuntimeError, 'no finite legal token'):
            eng.sample_token('ModePayload:Read', phase='PayloadBody', grammar_spec=None)
        sample.assert_not_called()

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

    def test_mps_runtime_failure_preserves_other_slots_and_startup_cpu_fallback(self) -> None:
        import torch
        from qwen_worker.kv_slot import PoisonedKvSlotError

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
                cache: object = None,
                use_cache: bool = True,
                logits_to_keep: int = 1,
            ) -> object:
                del logits_to_keep
                in_dev = input_ids.device
                w_dev = self.layers[0].mlp.gate_proj.weight.device
                w_dt = self.layers[0].mlp.gate_proj.weight.dtype
                if in_dev != w_dev:
                    raise RuntimeError(f"Input {in_dev} != model weight {w_dev}")
                if isinstance(cache, dict) and cache.get("device") != str(w_dev):
                    raise RuntimeError(f"KV cache device {cache.get('device')} != model {w_dev}")
                if w_dev.type == "mps" and self.fail_on_mps:
                    raise NotImplementedError("The operator 'aten::chunk_gated_delta_rule' is not currently implemented for the MPS device")
                ids = [int(x) for x in input_ids.as_subclass(torch.Tensor)[0].tolist()]
                prior = list(cache["history"]) if isinstance(cache, dict) else []
                merged = prior + ids
                self.forward_calls.append({"device": str(w_dev), "dtype": str(w_dt), "ids": ids, "merged": merged})
                raw_logits = torch.full((1, 1, 16), -8.0, dtype=w_dt)
                favored = 4 if (merged and merged[0] == 1) else 9
                raw_logits[0, 0, favored] = 20.0
                out_logits: torch.Tensor = StrictDeviceTensor(raw_logits, w_dev) if w_dev.type == "mps" else raw_logits
                return type(
                    "Out",
                    (),
                    {"cache": {"device": str(w_dev), "history": merged} if use_cache else None, "logits": out_logits},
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

        # An unsupported device operation poisons just this slot. The other slot stays warm.
        s1 = eng._kv_slots["s-1"]
        warm_cache = s1.past_key_values
        eng.model.fail_on_mps = True
        with self.assertRaisesRegex(PoisonedKvSlotError, "not currently implemented") as failed:
            worker_mod.handle_worker_request(
                eng, {"op": "prefill", "kv_slot": "s-2", "bank": "ModePayload:Read", "text": "s2_prompt", "reset_kv": True}
            )
        self.assertEqual(failed.exception.slot_id, "s-2")
        self.assertEqual(eng.device, mps_dev)
        self.assertEqual(eng.runtime_provenance["device"], "mps:0")
        self.assertEqual(eng._kv_slots["s-2"].session_token_ids, [])
        self.assertIs(s1.past_key_values, warm_cache)
        eng.model.fail_on_mps = False
        with self.assertRaises(PoisonedKvSlotError) as retry:
            worker_mod.handle_worker_request(
                eng, {"op": "consume_token", "kv_slot": "s-2", "bank": "ModePayload:Read", "token_id": 9}
            )
        self.assertEqual(retry.exception.slot_id, "s-2")
        worker_mod.handle_worker_request(
            eng, {"op": "prefill", "kv_slot": "s-2", "bank": "ModePayload:Read", "text": "s2_prompt", "reset_kv": True}
        )
        self.assertEqual(eng.model.forward_calls[-1]["merged"], [3])
        self.assertIs(s1.past_key_values, warm_cache)
        worker_mod.handle_worker_request(
            eng, {"op": "consume_token", "kv_slot": "s-1", "bank": "OrientTrunk", "token_id": 4}
        )
        self.assertEqual(eng.model.forward_calls[-1]["ids"], [4])
        self.assertEqual(eng.model.forward_calls[-1]["merged"], [1, 2, 4])

        with patch.object(eng, "_copy_slot_entries", side_effect=RuntimeError("partial mount")):
            with self.assertRaisesRegex(RuntimeError, "partial mount"):
                eng._mount_bank("ModePayload:Write")
        self.assertEqual(eng.active_bank, "Uninitialized")
        eng._mount_bank("OrientTrunk")
        self.assertEqual(eng.active_bank, "OrientTrunk")

        # Startup still supports hosts that cannot load the selected dtype on CPU.
        startup = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
        startup.device, startup.torch, startup.load_dtype = mps_dev, torch, torch.bfloat16
        startup.model = MockMpsCausalLM(num_layers=2, m_ext=8, d_model=4)
        startup.model.reject_cpu_bf16 = True
        startup._fallback_mps_to_cpu()
        self.assertEqual(startup.device, cpu_dev)
        self.assertEqual(startup.load_dtype, torch.float32)
        self.assertEqual(startup.model.layers[0].mlp.gate_proj.weight.dtype, torch.float32)

    def test_resize_qwen_mlp_roundtrip_keeps_base_geometry_and_rng(self) -> None:
        import torch
        from worker_common.banks import resize_qwen_mlp_projections, widen_qwen_mlp_projections

        layer = torch.nn.Module()
        layer.mlp = mlp = torch.nn.Module()
        mlp.intermediate_size = 6
        mlp.gate_proj = torch.nn.Linear(4, 6, bias=False)
        mlp.up_proj = torch.nn.Linear(4, 6, bias=False)
        mlp.down_proj = torch.nn.Linear(6, 4, bias=False)
        mlp.eval().requires_grad_(False)
        names = ("gate_proj", "up_proj", "down_proj")
        original = [getattr(mlp, name).weight.detach().clone() for name in names]
        inputs = torch.randn(3, 4)
        def output():
            return mlp.down_proj(torch.nn.functional.silu(mlp.gate_proj(inputs)) * mlp.up_proj(inputs))

        expected = output()
        rng = torch.get_rng_state()
        self.assertEqual(widen_qwen_mlp_projections([layer], 6, 3, torch_mod=torch), 9)
        with torch.no_grad():
            mlp.gate_proj.weight[6:].fill_(1)
            mlp.up_proj.weight[6:].fill_(2)
            mlp.down_proj.weight[:, 6:].fill_(3)
        self.assertEqual(widen_qwen_mlp_projections([layer], 6, 1, torch_mod=torch), 9)
        self.assertTrue(torch.all(mlp.down_proj.weight[:, 6:] == 3))

        resize_qwen_mlp_projections([layer], 6, 6, torch_mod=torch)
        self.assertEqual(mlp.intermediate_size, 6)
        for name, stock in zip(names, original, strict=True):
            projection = getattr(mlp, name)
            self.assertEqual(projection.weight.stride(), stock.stride())
            self.assertTrue(torch.equal(projection.weight, stock))
            self.assertFalse(projection.weight.requires_grad)
            self.assertFalse(projection.training)
        self.assertTrue(torch.equal(output(), expected))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_startup_widening_resumes_after_first_layer_was_installed(self) -> None:
        import torch
        from worker_common.banks import widen_qwen_mlp_projections

        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList()
        for _ in range(2):
            layer = torch.nn.Module()
            layer.mlp = torch.nn.Module()
            layer.mlp.gate_proj = torch.nn.Linear(4, 6, bias=False)
            layer.mlp.up_proj = torch.nn.Linear(4, 6, bias=False)
            layer.mlp.down_proj = torch.nn.Linear(6, 4, bias=False)
            model.layers.append(layer)

        engine = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
        engine.torch, engine.model = torch, model
        engine.device, engine.load_dtype = torch.device("mps"), torch.float32
        seen = []

        def interrupted_widen(layers, base_m, added_slots, *, torch_mod):
            seen.append(list(layers))
            if len(seen) == 1:
                widen_qwen_mlp_projections(layers[:1], base_m, added_slots, torch_mod=torch_mod)
                raise RuntimeError("interrupted startup widening")
            return widen_qwen_mlp_projections(layers, base_m, added_slots, torch_mod=torch_mod)

        with patch("qwen_worker.mlp_banks.widen_qwen_mlp_projections", side_effect=interrupted_widen):
            engine._widen_mlp_layers(6, 2)
        self.assertEqual(seen, [list(model.layers), [model.layers[1]]])
        self.assertEqual(engine.device.type, "cpu")
        self.assertTrue(all(layer.mlp.gate_proj.weight.shape == (8, 4) for layer in model.layers))

    def test_bitmask_errored_matcher_raises_and_utf8_stream_roundtrips(self) -> None:
        import threading as _th
        import torch
        from worker_common import grammar as grammar_mod
        from worker_common.utf8_stream import IncrementalUtf8Decoder

        dec, raw = IncrementalUtf8Decoder(), "λ🦀".encode("utf-8")
        self.assertEqual(dec.push_token_bytes(raw[:1]), "")
        cloned = dec.clone()
        self.assertEqual(dec.push_token_bytes(raw[1:]), "λ🦀")
        self.assertEqual(cloned.push_token_bytes(raw[1:]), "λ🦀")
        dec.push_token_bytes(b"\xf0\x9f")
        self.assertEqual((dec.flush(), dec.getstate()[0]), ("\ufffd", b""))

        buf = grammar_mod.PinnedGpuBitmaskBuffer(vocab_size=16, device="cpu", natural_vocab_limit=12, max_slots=2)
        errored = Mock(is_error=Mock(return_value=True), get_error=Mock(return_value="LexerFuelExhausted"))
        logits = torch.ones(16, dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, "LexerFuelExhausted"):
            buf.apply_matcher_mask_inplace(errored, logits, legal_stop_token_ids=(14,))
        self.assertTrue(torch.all(logits == 1.0))

        cache = grammar_mod.GrammarCache(natural_vocab_limit=16, tokenizer=object())
        unlocked, fake_ll = [], SimpleNamespace(vocab_size=16)

        def _probe_lock(*_a: object, **_k: object) -> object:
            ok = [False]
            t = _th.Thread(target=lambda: cache._lock.acquire(False) and (ok.__setitem__(0, True), cache._lock.release()))
            t.start()
            t.join()
            unlocked.append(ok[0])
            return fake_ll

        with patch.object(grammar_mod, "build_ll_tokenizer", side_effect=_probe_lock):
            self.assertIs(cache._resolve_ll_tokenizer(), fake_ll)
        self.assertEqual(unlocked, [True])


if __name__ == '__main__':
    unittest.main()
