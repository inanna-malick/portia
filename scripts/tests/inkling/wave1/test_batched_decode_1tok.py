#!/usr/bin/env python3
"""Numerical parity tests for `batched_decode_1tok` ragged SWA/global attention and `ShortConv` helpers."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
from unittest import mock
import unittest

import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[3]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_worker import LiveInkling2LoopEngine, handle_inkling_worker_request  # noqa: E402
from inkling_worker.batched_decode_1tok import (  # noqa: E402
    forward_batched_base_attn_and_post_conv_1tok,
    forward_batched_post_mlp_conv_1tok,
)
from inkling_worker.batching import BatchStepCursor  # noqa: E402
from inkling_worker.batching.step_batcher import batch_loop as batch_loop_mod  # noqa: E402
from inkling_worker.engine import TOK_CONTENT_TEXT, TOK_END_MESSAGE, TOK_MESSAGE_USER  # noqa: E402
from inkling_worker.kv_snapshots import create_inkling_loop_cache  # noqa: E402
from tests.inkling.wave1.test_batched_phase_bank_gather import (  # noqa: E402
    _assert_caches_close,
    _build_32expert_mini_inkling,
    _five_bank_phase_brakes_manifest,
    _ieee_fp32_precision,
)
from worker_common.inkling_loop_pass import (  # noqa: E402
    resolve_swiglu_softcaps,
    unwrap_inkling_text_backbone,
)


class BatchedDecode1TokParityTests(unittest.TestCase):
    def test_resolve_swiglu_softcaps_respects_act_fn_forward_hooks(self) -> None:
        model, _, _ = _build_32expert_mini_inkling(seed=77)
        experts = unwrap_inkling_text_backbone(model).text_model.layers[0].mlp.experts
        self.assertEqual(resolve_swiglu_softcaps(experts), (4.0, 25.0))
        handle = experts.act_fn.register_forward_hook(lambda _mod, _inp, out: out)
        try:
            self.assertIsNone(resolve_swiglu_softcaps(experts))
        finally:
            handle.remove()
        self.assertEqual(resolve_swiglu_softcaps(experts), (4.0, 25.0))

    def test_ragged_swa_and_global_attn_plus_post_mlp_conv_match_single_row(self) -> None:
        model, hf_tok, ll_tok = _build_32expert_mini_inkling(seed=3101)
        eng = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, use_compile=False
        )
        tm = unwrap_inkling_text_backbone(eng.model).text_model
        dk = eng.decode_kernels
        d_model = int(tm.config.hidden_size)

        # `sliding_window_size == 8`: cover `past_len` across `0`, `< W`, `== W`, and `> W`.
        ragged_lengths = [0, 3, 8, 11, 15]
        b_sz = len(ragged_lengths)
        caches_batched = [create_inkling_loop_cache(tm.config) for _ in range(b_sz)]
        for b_i, seq_len in enumerate(ragged_lengths):
            if seq_len > 0:
                toks = torch.randint(10, 500, (1, seq_len), dtype=torch.long)
                with torch.no_grad():
                    eng.model(input_ids=toks, past_key_values=caches_batched[b_i], use_cache=True)
        caches_serial = [copy.deepcopy(c) for c in caches_batched]

        torch.manual_seed(4242)
        with _ieee_fp32_precision():
            for layer_idx, cache_idx in [(0, 0), (5, 5), (7, 7), (11, 11), (7, 19), (11, 23)]:
                lyr = tm.layers[layer_idx]
                q_in = torch.randn(b_sz, 1, d_model)
                k_in = torch.randn(b_sz, 1, d_model)
                v_in = torch.randn(b_sz, 1, d_model)
                mlp_out = torch.randn(b_sz, 1, d_model)
                pos_ids = [torch.tensor([[ragged_lengths[b_i]]], dtype=torch.long) for b_i in range(b_sz)]

                with torch.no_grad():
                    out_batched = forward_batched_base_attn_and_post_conv_1tok(
                        dk, lyr, cache_idx, q_in, k_in, v_in, pos_ids, caches_batched
                    )
                    out_serial = torch.cat(
                        [
                            dk.forward_layer_attn_and_post_conv_1tok(
                                lyr,
                                q_in[b_i : b_i + 1],
                                k_in[b_i : b_i + 1],
                                v_in[b_i : b_i + 1],
                                pos_ids[b_i],
                                caches_serial[b_i],
                                cache_idx,
                            )
                            for b_i in range(b_sz)
                        ],
                        dim=0,
                    )
                    post_batched = forward_batched_post_mlp_conv_1tok(
                        dk, lyr, cache_idx, mlp_out, caches_batched
                    )
                    post_serial = torch.cat(
                        [
                            dk.forward_post_mlp_conv_1tok(
                                lyr, mlp_out[b_i : b_i + 1], caches_serial[b_i], cache_idx
                            )
                            for b_i in range(b_sz)
                        ],
                        dim=0,
                    )

                torch.testing.assert_close(out_batched, out_serial, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(post_batched, post_serial, atol=1e-5, rtol=1e-5)

            for b_i in range(b_sz):
                _assert_caches_close(self, caches_batched[b_i], caches_serial[b_i])

    def test_step_batcher_base_and_homogeneous_phase_brake_multi_step_parity(self) -> None:
        model, hf_tok, ll_tok = _build_32expert_mini_inkling(seed=5150)
        manifest = _five_bank_phase_brakes_manifest(d_model=64)
        eng = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model,
            hf_tok,
            ll_tokenizer=ll_tok,
            cartridge_bundle=manifest,
            use_compile=False,
        )

        # Ragged prefixes (lengths 5, 8, 11, 15) exercise `past_len < W`, `== W`, and `> W` (`W = 8`).
        prompts = [
            [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, TOK_END_MESSAGE],
            [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *range(50, 55), TOK_END_MESSAGE],
            [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *range(60, 68), TOK_END_MESSAGE],
            [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *range(70, 82), TOK_END_MESSAGE],
        ]
        n_slots = len(prompts)

        with _ieee_fp32_precision():
            for bank_name in ("Base", "ExoRole:implementer"):
                for i, p_ids in enumerate(prompts):
                    handle_inkling_worker_request(
                        eng,
                        {
                            "op": "prefill",
                            "kv_slot": f"sep_{bank_name}_{i}",
                            "bank": "Base",
                            "token_batches": [p_ids],
                            "reset_kv": True,
                        },
                    )
                    handle_inkling_worker_request(
                        eng,
                        {
                            "op": "clone_kv_slot",
                            "src_kv_slot": f"sep_{bank_name}_{i}",
                            "dst_kv_slot": f"bat_{bank_name}_{i}",
                        },
                    )

                step_tokens = [91, 92, 93, 94]
                for _step_idx in range(3):
                    with (
                        mock.patch.object(
                            batch_loop_mod,
                            "forward_batched_base_attn_and_post_conv_1tok",
                            wraps=forward_batched_base_attn_and_post_conv_1tok,
                        ) as spy_attn,
                        mock.patch.object(
                            batch_loop_mod,
                            "forward_batched_post_mlp_conv_1tok",
                            wraps=forward_batched_post_mlp_conv_1tok,
                        ) as spy_post,
                    ):
                        bat_cursors = [
                            BatchStepCursor(
                                slot=eng._kv_slots[f"bat_{bank_name}_{i}"],
                                token_id=step_tokens[i],
                                resolved_bank=bank_name,
                            )
                            for i in range(n_slots)
                        ]
                        bat_res = eng.step_batcher.step_decode_batch(bat_cursors)
                        self.assertEqual(spy_attn.call_count, 48)
                        self.assertEqual(spy_post.call_count, 48)

                    for i in range(n_slots):
                        sep_res_i = eng.step_batcher.step_decode_batch(
                            [
                                BatchStepCursor(
                                    slot=eng._kv_slots[f"sep_{bank_name}_{i}"],
                                    token_id=step_tokens[i],
                                    resolved_bank=bank_name,
                                )
                            ]
                        )[0]
                        torch.testing.assert_close(
                            bat_res[i].logits_1d, sep_res_i.logits_1d, atol=1e-5, rtol=1e-5
                        )
                        _assert_caches_close(
                            self,
                            eng._kv_slots[f"bat_{bank_name}_{i}"].cache,
                            eng._kv_slots[f"sep_{bank_name}_{i}"].cache,
                        )
                        step_tokens[i] = int(torch.argmax(sep_res_i.logits_1d[:512]).item()) + 10


if __name__ == "__main__":
    unittest.main()
