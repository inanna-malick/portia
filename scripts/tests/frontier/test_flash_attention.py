"""HF FlashAttention-2 routing and causal coverage on ragged frontier slots."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import modeling_flash_attention_utils as hf_flash

from qwen_worker.frontier.cache import (
    FrontierForward,
    forward_slot_batch,
    frontier_batch_supported,
    native_flash2_supported,
)
from qwen_worker.kv_slot import _clone_past_key_values

from .test_hybrid_cache import BASE, READ, THINK, engine, resident_tensors, serial


def _flash_cpu_kernel(query, key, value, softmax_scale, causal):
    # Match FlashAttention >= 2.1's bottom-right causal alignment. The CPU
    # operator substitutes only the GPU kernel, not HF's packing/re-padding.
    q_width, kv_width = query.shape[0], key.shape[0]
    assert causal and kv_width >= q_width
    mask = torch.arange(kv_width)[None, :] <= torch.arange(q_width)[:, None] + kv_width - q_width
    groups = query.shape[1] // key.shape[1]
    key = key.repeat_interleave(groups, dim=1)
    value = value.repeat_interleave(groups, dim=1)
    return F.scaled_dot_product_attention(
        query.transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1),
        attn_mask=mask, scale=softmax_scale,
    ).transpose(0, 1)


class _CpuFlashWitness:
    def __init__(self):
        self.packed_calls = []

    @staticmethod
    def dense(q, k, v, *, softmax_scale, causal):
        return torch.stack([
            _flash_cpu_kernel(*tensors, softmax_scale, causal)
            for tensors in zip(q, k, v, strict=True)
        ])

    def varlen(
        self, q, k, v, *, cu_seqlens_q, cu_seqlens_k,
        max_seqlen_q, max_seqlen_k, softmax_scale, causal,
    ):
        q_ends, k_ends = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
        q_lens = [end - start for start, end in zip(q_ends, q_ends[1:])]
        k_lens = [end - start for start, end in zip(k_ends, k_ends[1:])]
        assert (max(q_lens), max(k_lens)) == (max_seqlen_q, max_seqlen_k)
        self.packed_calls.append((q_lens, k_lens))
        return torch.cat([
            _flash_cpu_kernel(q[qs:qe], k[ks:ke], v[ks:ke], softmax_scale, causal)
            for qs, qe, ks, ke in zip(q_ends, q_ends[1:], k_ends, k_ends[1:])
        ])

    def bound_ops(self, impl):
        if impl != "flash_attention_2":
            raise AssertionError(f"unexpected attention backend {impl}")
        return (
            (self.dense, self.varlen, None, hf_flash._pad_input, hf_flash._unpad_input),
            (hf_flash._lazy_define_process_function(self.varlen), None),
        )


def _cases(eng, specs):
    rows = []
    expected = []
    for bank, prefix, suffix in specs:
        warm = serial(eng, None, [(BASE, prefix)])[0].cache if prefix else None
        rows.append(FrontierForward(warm, None, len(prefix), suffix, [bank] * len(suffix), [0, 1, 2], True))
        expected.append(serial(eng, _clone_past_key_values(warm), [(bank, suffix)], capture=True))
    return rows, expected


class TestFrontierFlashAttention(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def assert_results(self, got, expected, *, atol, rtol):
        self.assertEqual([result.batch_width for result in got], [len(expected)] * len(expected))
        for result, (ref, captures) in zip(got, expected, strict=True):
            torch.testing.assert_close(result.last_logits, ref.logits[0, -1], atol=atol, rtol=rtol)
            self.assertEqual(result.past_key_values.get_seq_length(), ref.cache.get_seq_length())
            for a, b in zip(resident_tensors(result.past_key_values), resident_tensors(ref.cache), strict=True):
                torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
            for layer, sites in captures.items():
                for site, values in sites.items():
                    torch.testing.assert_close(
                        torch.tensor(result.captures[layer][site]), torch.tensor(values), atol=atol, rtol=rtol,
                    )

    def test_hf_flash_unpadding_and_cpu_causal_math_match_scalar(self):
        eng = engine(torch.float32)
        eng.model.config._attn_implementation = "flash_attention_2"
        self.assertFalse(frontier_batch_supported(eng))  # fake CPU kernel is never advertised
        witness = _CpuFlashWitness()
        with (
            patch("qwen_worker.frontier.cache.native_flash2_supported", return_value=True),
            patch.object(hf_flash, "lazy_import_flash_attention", side_effect=witness.bound_ops),
            patch.object(hf_flash, "_upad_input", wraps=hf_flash._upad_input) as unpad,
        ):
            for kind, specs in (
                ("ragged cold", [(THINK, [], [3, 5, 7]), (READ, [], [11]), (BASE, [], [18, 20])]),
                ("ragged warm", [(THINK, [3, 5, 7, 9], [4]), (READ, [13, 14], [16, 19, 21]),
                                 (BASE, [], [25, 27])]),
                ("warm [B,1]", [(THINK, [3, 5, 7], [4]), (READ, [13], [16]), (BASE, [], [25])]),
            ):
                with self.subTest(kind=kind):
                    rows, expected = _cases(eng, specs)
                    witness.packed_calls.clear()
                    unpad.reset_mock()
                    results = forward_slot_batch(eng, rows)
                    self.assertEqual(unpad.call_count, 1)  # one actual Full-GQA layer, no SDPA fallback
                    self.assertEqual(witness.packed_calls, [(
                        [len(suffix) for _, _, suffix in specs],
                        [len(prefix) + len(suffix) for _, prefix, suffix in specs],
                    )])
                    self.assert_results(results, expected, atol=2e-6, rtol=5e-5)

    def test_explicit_backend_selection_preserves_default_and_rejects_cpu_flash(self):
        eng = engine(torch.float32)
        eng.load_dtype = torch.float32
        before = eng.model.config._attn_implementation
        with patch.dict("os.environ", {"PORTIA_ATTN_IMPLEMENTATION": ""}):
            eng._select_attention_implementation()
        self.assertEqual(eng.model.config._attn_implementation, before)
        with patch.dict("os.environ", {"PORTIA_ATTN_IMPLEMENTATION": "eager"}):
            eng._select_attention_implementation()
        self.assertEqual(eng.model.config._attn_implementation, "eager")
        with patch.dict("os.environ", {"PORTIA_ATTN_IMPLEMENTATION": "flash_attention_2"}):
            with self.assertRaisesRegex(ValueError, "requires native flash-attn"):
                eng._select_attention_implementation()
        self.assertEqual(eng.model.config._attn_implementation, "eager")

    @unittest.skipUnless(
        native_flash2_supported(torch.device("cuda"), torch.bfloat16),
        "requires native NVIDIA FlashAttention-2",
    )
    def test_cuda_native_flash_warm_ragged_agrees_with_scalar(self):
        from worker_common.checkpoint.loading import _install_fast_qwen35_kernels_if_available

        _install_fast_qwen35_kernels_if_available()
        eng = engine(torch.bfloat16, "cuda")
        eng.load_dtype = torch.bfloat16
        with patch.dict("os.environ", {"PORTIA_ATTN_IMPLEMENTATION": "flash_attention_2"}):
            eng._select_attention_implementation()
        self.assertTrue(frontier_batch_supported(eng))
        rows, expected = _cases(eng, [(THINK, [3, 5, 7], [9]), (READ, [11], [15, 18, 20])])
        with patch.object(hf_flash, "_upad_input", wraps=hf_flash._upad_input) as unpad:
            results = forward_slot_batch(eng, rows)
        self.assertEqual(unpad.call_count, 1)
        self.assert_results(results, expected, atol=0.025, rtol=0.03)


if __name__ == "__main__":
    unittest.main()
