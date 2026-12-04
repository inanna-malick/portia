"""Run real Qwen3.5 attention/DeltaNet layers through named-slot physical batches."""
from __future__ import annotations

import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.cache_utils import DynamicCache

from qwen_worker.engine import LiveQwen35Engine
from qwen_worker.frontier import cache as frontier_cache
from qwen_worker.frontier.cache import (
    FrontierForward, FrontierWorkerError, forward_slot_batch, frontier_batch_supported, frontier_model_session,
)
from qwen_worker.kv_slot import _KvSlotState, _clone_past_key_values


THINK = "ThinkingStance"
READ = "ModePayload:Read"
BASE = "Base"


def engine(dtype, device="cpu", *, dense=False, vocab_size=64):
    with torch.random.fork_rng():
        torch.manual_seed(1234)
        cfg = Qwen3_5TextConfig(
            vocab_size=vocab_size, hidden_size=16, intermediate_size=32,
            num_hidden_layers=3, layer_types=["full_attention"] * 3 if dense else ["linear_attention", "full_attention", "linear_attention"],
            num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
            linear_value_head_dim=8, linear_conv_kernel_dim=4,
        )
        model = Qwen3_5ForCausalLM(cfg).to(dtype=dtype).eval()
        with torch.no_grad():
            # Increase projection magnitudes to observe a corrupted warm state.
            for name, p in model.named_parameters():
                if p.ndim >= 2:
                    p.normal_(0, 0.11)
        def entry(sign):
            return {
                "slot_lo": 31, "slot_hi": 32, "w_gate": [[0.5] * 16], "w_up": [[0.5] * 16],
                "w_down": [[sign * (0.4 if i % 2 else -0.25)] for i in range(16)],
            }
        eng = LiveQwen35Engine.__new__(LiveQwen35Engine)
        eng.torch, eng.device, eng.model, eng.tokenizer = torch, torch.device(device), model.to(device), SimpleNamespace()
        eng.base_intermediate_size, eng.extended_intermediate_size = 31, 32
        eng.modified_layers, eng.permanent_static_layers = {1, 2}, {}
        eng.cartridges = {THINK: {"1": entry(1), "2": entry(1)}, READ: {"1": entry(-1), "2": entry(-1)}}
        eng.active_bank = "Uninitialized"
        eng._kv_slots = {"default": _KvSlotState()}
        eng._active_kv_slot_id = "default"
        eng._mount_bank(BASE)
        return eng


def same_bytes(a, b):
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def resident_tensors(cache):
    for i, layer in enumerate(cache.layers):
        if hasattr(layer, "keys"):
            yield layer.keys
            yield layer.values
        else:
            yield cache.get_conv_state(i)
            yield cache.get_recurrent_state(i)


def serial(eng, cache, chunks, capture=False):
    caps = {}
    for bank, tokens in chunks:
        def forward():
            eng._mount_bank(bank)
            with torch.no_grad():
                return eng.model(
                    input_ids=torch.tensor([tokens], device=eng.device), cache=cache, use_cache=True, logits_to_keep=1,
                )

        if capture:
            output, caps = eng.capture_layers_during([0, 1, 2], True, forward)
        else:
            output = forward()
        cache = output.cache
    return output, caps


class TestFrontierHybridCache(unittest.TestCase):
    def setUp(self):
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.old_threads)

    def assert_same_cache(self, expected, actual, *, bf16):
        self.assertEqual(expected.get_seq_length(), actual.get_seq_length())
        for ref, got in zip(resident_tensors(expected), resident_tensors(actual), strict=True):
            self.assertEqual(ref.shape, got.shape)
            torch.testing.assert_close(ref, got, **(
                {"atol": 0.004, "rtol": 0.012} if bf16 else {"atol": 6e-7, "rtol": 2e-5}
            ))

    def test_singleton_returns_plain_forward_cache_without_copying_gqa_prefix(self):
        eng = engine(torch.bfloat16)
        for prefix, suffix in (
            ([], [3, 5, 7]),
            ([3, 5, 7, 11, 13], [17]),
            ([3, 5, 7, 11, 13], [17, 19, 23]),
        ):
            with self.subTest(prefix_len=len(prefix), query_len=len(suffix)):
                resident = serial(eng, None, [(BASE, prefix)])[0].cache if prefix else None
                expected, captures = serial(
                    eng, _clone_past_key_values(resident), [(THINK, suffix)], capture=True,
                )
                snapshots = tuple(t.clone() for t in resident_tensors(resident)) if prefix else ()
                eng._mount_bank(READ)
                saved_rope = torch.tensor([[13]])
                eng.model.rope_deltas = saved_rope
                row = FrontierForward(resident, None, len(prefix), suffix, [THINK] * len(suffix), [0, 1, 2], True)
                seen = []

                def check_cache(_model, _args, kw):
                    self.assertEqual(tuple(kw["input_ids"].shape), (1, len(suffix)))
                    self.assertIsNone(kw["attention_mask"])
                    self.assertIsNone(kw["position_ids"])
                    shell = kw["cache"]
                    self.assertIs(type(shell), DynamicCache)
                    self.assertIsNot(shell, resident)
                    self.assertEqual(shell.get_seq_length(), len(prefix))
                    seen.append(shell)
                    if resident is None:
                        return
                    for i, (src, dst) in enumerate(zip(resident.layers, shell.layers, strict=True)):
                        self.assertIsNot(src, dst)
                        if hasattr(src, "keys"):
                            self.assertIs(dst.keys, src.keys)
                            self.assertIs(dst.values, src.values)
                        else:
                            for get in ("get_conv_state", "get_recurrent_state"):
                                before, copied = getattr(resident, get)(i), getattr(shell, get)(i)
                                self.assertTrue(same_bytes(before, copied))
                                self.assertNotEqual(before.data_ptr(), copied.data_ptr())

                handle = eng.model.register_forward_pre_hook(check_cache, with_kwargs=True)
                try:
                    with (patch.object(frontier_cache, "_gather_cache", side_effect=AssertionError("gathered")),
                          patch.object(frontier_cache, "_scatter_cache", side_effect=AssertionError("scattered"))):
                        [result] = forward_slot_batch(eng, [row])
                finally:
                    handle.remove()
                self.assertEqual(len(seen), 1)
                self.assertIs(result.past_key_values, seen[0])
                self.assertEqual(result.batch_width, 1)
                self.assertTrue(same_bytes(result.last_logits, expected.logits[0, -1]))
                self.assertEqual(result.captures, captures)
                self.assertEqual(result.rope_deltas, (None, None, None))
                self.assertEqual(eng.active_bank, READ)
                self.assertIs(eng.model.rope_deltas, saved_rope)
                self.assertEqual(result.past_key_values.get_seq_length(), len(prefix) + len(suffix))
                for actual, ref in zip(resident_tensors(result.past_key_values), resident_tensors(expected.cache), strict=True):
                    self.assertTrue(same_bytes(actual, ref))
                if resident is not None:
                    for original, snapshot, updated in zip(
                        resident_tensors(resident), snapshots, resident_tensors(result.past_key_values), strict=True,
                    ):
                        self.assertTrue(same_bytes(original, snapshot))
                        self.assertNotEqual(original.untyped_storage().data_ptr(), updated.untyped_storage().data_ptr())

    def test_failing_singleton_after_hf_updates_preserves_warm_resident(self):
        eng = engine(torch.float32)
        prefix = [3, 5, 7, 11, 13]
        resident = serial(eng, None, [(BASE, prefix)])[0].cache
        eng._mount_bank(READ)
        saved_rope = torch.tensor([[13]])
        eng.model.rope_deltas = saved_rope
        original = tuple(resident_tensors(resident))
        snapshots = tuple(t.clone() for t in original)
        weights = [layer.mlp.down_proj.weight.detach().clone() for layer in eng.model.model.layers]
        for suffix, banks in (([17], [THINK]), ([17, 19, 23], [BASE, THINK, READ])):
            with self.subTest(query_len=len(suffix)):
                row = FrontierForward(resident, None, len(prefix), suffix, banks, [0, 1, 2], True)

                def fail_after_cache_update(_model, _args, output):
                    self.assertIsNone(eng.model.rope_deltas)
                    self.assertEqual(output.cache.get_seq_length(), len(prefix) + len(suffix))
                    self.assertFalse(same_bytes(output.cache.get_conv_state(0), snapshots[0]))
                    self.assertFalse(same_bytes(output.cache.get_recurrent_state(0), snapshots[1]))
                    raise RuntimeError("failure after HF updated all cache layers")

                handle = eng.model.register_forward_hook(fail_after_cache_update)
                try:
                    with self.assertRaisesRegex(RuntimeError, "after HF updated"):
                        forward_slot_batch(eng, [row])
                finally:
                    handle.remove()
                self.assertEqual(eng.active_bank, READ)
                self.assertIs(eng.model.rope_deltas, saved_rope)
                self.assertFalse(getattr(eng, "_worker_poisoned", False))
                self.assertEqual(resident.get_seq_length(), len(prefix))
                for retained, snapshot, actual in zip(original, snapshots, resident_tensors(resident), strict=True):
                    self.assertIs(actual, retained)
                    self.assertTrue(same_bytes(actual, snapshot))
                for layer, weight in zip(eng.model.model.layers, weights, strict=True):
                    self.assertNotIn("forward", layer.mlp.__dict__)
                    self.assertFalse(layer.post_attention_layernorm._forward_hooks)
                    self.assertTrue(same_bytes(layer.mlp.down_proj.weight, weight))
                [retry] = forward_slot_batch(eng, [row])
                self.assertEqual(retry.past_key_values.get_seq_length(), len(prefix) + len(suffix))

    def test_ragged_warm_prefill_and_decode_match_serial_hybrid(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                eng = engine(dtype)
                self.assertTrue(frontier_batch_supported(eng))
                model_shapes = []
                self.addCleanup(eng.model.register_forward_pre_hook(
                    lambda _mod, _args, kw: model_shapes.append(tuple(kw["input_ids"].shape)),
                    with_kwargs=True,
                ).remove)
                prompts = [(BASE, [3, 5, 7, 11, 13]), (THINK, [6, 8]), (BASE, [])]
                suffixes = [
                    [(THINK, [17]), (READ, [19, 23, 27, 28])],
                    [(READ, [30]), (THINK, [31])],
                    [(THINK, [37, 40, 43])],
                ]
                cases = []
                for (bank, prefix), chunks in zip(prompts, suffixes, strict=True):
                    cache = serial(eng, None, [(bank, prefix)])[0].cache if prefix else None
                    saved = _clone_past_key_values(cache)
                    expected, caps = serial(eng, saved, chunks, capture=True)
                    before = tuple(t.clone() for t in resident_tensors(cache)) if cache else ()
                    row = FrontierForward(
                        cache, None, len(prefix), [tid for _, toks in chunks for tid in toks],
                        [b for b, toks in chunks for _ in toks], [0, 1, 2], True,
                    )
                    cases.append((row, expected, caps, before))
                eng._mount_bank(READ)
                model_shapes.clear()
                batched = forward_slot_batch(eng, [c[0] for c in cases])
                self.assertEqual(model_shapes, [(3, 5)])
                self.assertEqual(eng.active_bank, READ)
                self.assertEqual([r.batch_width for r in batched], [3] * 3)
                tol = {"atol": 0.012, "rtol": 0.016} if dtype == torch.bfloat16 else {"atol": 4e-7, "rtol": 2e-5}
                for result, case in zip(batched, cases, strict=True):
                    row, expected, caps, before = case
                    torch.testing.assert_close(result.last_logits, expected.logits[0, -1], **tol)
                    self.assert_same_cache(expected.cache, result.past_key_values, bf16=dtype == torch.bfloat16)
                    self.assertEqual(result.captures.keys(), caps.keys())
                    for layer, entry in caps.items():
                        for site, values in entry.items():
                            torch.testing.assert_close(
                                torch.tensor(result.captures[layer][site]), torch.tensor(values), **tol
                            )
                    if row.past_key_values is not None:
                        for old, t in zip(before, resident_tensors(row.past_key_values), strict=True):
                            self.assertTrue(same_bytes(old, t))

                # The middle lane finished. Compact the next [2,1] batch
                # and check both the finished tensors and another slot clone.
                finished = batched[1].past_key_values
                frozen = tuple(t.clone() for t in resident_tensors(finished))
                child_cache = _clone_past_key_values(batched[0].past_key_values)
                rows = [
                    FrontierForward(child_cache, None, child_cache.get_seq_length(), [46], [THINK]),
                    FrontierForward(batched[2].past_key_values, None, 3, [47], [READ]),
                ]
                expected = [
                    serial(eng, _clone_past_key_values(row.past_key_values), [(row.banks[0], row.token_ids)])[0]
                    for row in rows
                ]
                model_shapes.clear()
                next_batch = forward_slot_batch(eng, rows)
                self.assertEqual(model_shapes, [(2, 1)])
                for ref, got in zip(expected, next_batch, strict=True):
                    torch.testing.assert_close(got.last_logits, ref.logits[0, -1], **tol)
                    self.assert_same_cache(ref.cache, got.past_key_values, bf16=dtype == torch.bfloat16)
                for t, snap in zip(resident_tensors(finished), frozen, strict=True):
                    self.assertTrue(same_bytes(t, snap))
                for a, b in zip(resident_tensors(next_batch[0].past_key_values), resident_tensors(next_batch[1].past_key_values), strict=True):
                    self.assertNotEqual(a.untyped_storage().data_ptr(), b.untyped_storage().data_ptr())

    def test_padding_is_a_noop_for_a_warm_recurrent_lane_with_zero_update(self):
        # A zero QKV projection still has a nonzero recurrent decay. Starting
        # from a nonzero resident state makes every extra decay observable.
        eng = engine(torch.float32)
        warm = serial(eng, None, [(BASE, [3, 4, 5])])[0].cache
        long = list(range(18, 64)) + list(range(1, 23))
        rows = [
            FrontierForward(warm, None, 3, [17], [BASE]),
            FrontierForward(warm, None, 3, long, [BASE] * len(long)),
        ]
        for implementation in ("eager", "sdpa"):
            with self.subTest(implementation=implementation):
                eng.model.config._attn_implementation = implementation
                ref = forward_slot_batch(eng, rows[:1])[0]
                test = forward_slot_batch(eng, rows)[0]
                self.assert_same_cache(ref.past_key_values, test.past_key_values, bf16=False)

    def test_distinct_banks_preserve_bf16_logits_and_capture_bytes_on_a_synthetic_decode(self):
        eng = engine(torch.bfloat16)
        cases = []
        for bank, prefix, token in (
            (BASE, [3, 5, 7, 11], 17), (THINK, [4, 6], 19), (READ, [8, 9, 10], 23),
        ):
            warm = serial(eng, None, [(BASE, prefix)])[0].cache
            expected, captures = serial(eng, _clone_past_key_values(warm), [(bank, [token])], capture=True)
            solo, _ = serial(eng, _clone_past_key_values(warm), [(BASE, [token])])
            if bank != BASE:
                self.assertFalse(same_bytes(solo.logits, expected.logits))
            cases.append((FrontierForward(warm, None, len(prefix), [token], [bank], [0, 1, 2], True),
                          expected, captures))
        results = forward_slot_batch(eng, [row for row, _, _ in cases])
        self.assertEqual([r.batch_width for r in results], [3] * 3)
        for result, (_, expected, captured) in zip(results, cases, strict=True):
            self.assertTrue(same_bytes(result.last_logits, expected.logits[0, -1]))
            self.assertEqual(result.captures, captured)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires CUDA BF16")
    def test_cuda_warm_ragged_matches_scalar_with_resident_kernels(self):
        from worker_common.checkpoint.loading import _install_fast_qwen35_kernels_if_available

        _install_fast_qwen35_kernels_if_available()
        eng = engine(torch.bfloat16, "cuda")
        rows = []
        expected = []
        for bank, prefix, suffix in (
            (THINK, [3, 5, 7, 11], [20]),
            (READ, [4, 6], list(range(10, 64)) + list(range(1, 16))),
        ):
            warm = serial(eng, None, [(BASE, prefix)])[0].cache
            rows.append(FrontierForward(warm, None, len(prefix), suffix, [bank] * len(suffix), [0, 1, 2], True))
            expected.append(serial(eng, _clone_past_key_values(warm), [(bank, suffix)], capture=True))
        for result, (ref, captures) in zip(forward_slot_batch(eng, rows), expected, strict=True):
            torch.testing.assert_close(result.last_logits, ref.logits[0, -1], atol=0.023, rtol=0.023)
            self.assert_same_cache(ref.cache, result.past_key_values, bf16=True)
            for layer, sites in captures.items():
                for site, values in sites.items():
                    torch.testing.assert_close(
                        torch.tensor(result.captures[layer][site]), torch.tensor(values), atol=0.023, rtol=0.023,
                    )

    def test_worker_session_reuses_physical_mount_then_restores_it(self):
        eng = engine(torch.bfloat16)
        rows = [FrontierForward(None, None, 0, [3], [THINK]) for _ in range(2)]
        with patch.object(eng, "_apply_bank_weights", wraps=eng._apply_bank_weights) as apply:
            with frontier_model_session(eng):
                forward_slot_batch(eng, rows)
                forward_slot_batch(eng, rows)
                self.assertEqual(eng.active_bank, THINK)
                self.assertEqual(apply.call_count, 1)
            self.assertEqual(eng.active_bank, BASE)
            self.assertEqual(apply.call_count, 2)

    def test_failing_physical_forward_does_not_leave_hooks_or_bank_installed(self):
        eng = engine(torch.float32)
        eng._mount_bank(READ)
        saved_rope = torch.tensor([[13]])
        eng.model.rope_deltas = saved_rope
        rows = [FrontierForward(None, None, 0, [3, 4], [BASE, THINK], [1], True),
                FrontierForward(None, None, 0, [4], [READ])]
        layers = eng.model.model.layers
        snapshots = [layer.mlp.down_proj.weight.detach().clone() for layer in layers]
        def boom(*_args):
            self.assertIsNone(eng.model.rope_deltas)
            raise RuntimeError("model call fails")
        handle = eng.model.register_forward_pre_hook(boom)
        try:
            with self.assertRaisesRegex(RuntimeError, "model call fails"):
                forward_slot_batch(eng, rows)
        finally:
            handle.remove()
        self.assertEqual(eng.active_bank, READ)
        self.assertIs(eng.model.rope_deltas, saved_rope)
        self.assertFalse(getattr(eng, "_worker_poisoned", False))
        self.assertFalse(eng.model.model._forward_hooks)
        for layer, snapshot in zip(layers, snapshots, strict=True):
            self.assertNotIn("forward", layer.mlp.__dict__)
            self.assertFalse(layer.post_attention_layernorm._forward_hooks)
            self.assertTrue(same_bytes(layer.mlp.down_proj.weight, snapshot))
            if hasattr(layer, "linear_attn"):
                self.assertFalse(layer.linear_attn.in_proj_a._forward_hooks)
                self.assertFalse(layer.linear_attn.in_proj_b._forward_hooks)
        self.assertEqual(len(forward_slot_batch(eng, rows)), 2)

    def test_unrestorable_bank_poisons_process(self):
        eng = engine(torch.float32)
        normal_mount = eng._mount_bank
        def failed_restore(bank):
            if bank == BASE:
                raise RuntimeError("bank restore fails")
            return normal_mount(bank)
        rows = [FrontierForward(None, None, 0, [3], [THINK])]
        with patch.object(eng, "_mount_bank", side_effect=failed_restore):
            with self.assertRaisesRegex(FrontierWorkerError, "frontier model restoration failed"):
                forward_slot_batch(eng, rows)
        self.assertTrue(eng._worker_poisoned)


if __name__ == "__main__":
    unittest.main()
