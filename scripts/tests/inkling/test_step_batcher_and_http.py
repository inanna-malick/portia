#!/usr/bin/env python3
"""`ContinuousStepBatcher`, zero-`repeat_interleave` `O(1)`-chunked `L23` clause mass (`T=2048`),
interleaved `512`-token chunked `prefill` || `generate_span`, `InklingHttpDaemon` `:18880` JSON-RPC,
`/blobs` CAS, `Idempotency-Key`, `/cancel`, `/lab/*` `409`/`413` & `W_0` restore, and idle watchdog."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import errno
import hashlib
import http.client
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
from unittest import mock
import unittest

import httpx
from safetensors.torch import load_file, save_file
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_lab import count_registered_hooks, validate_unified_bundle  # noqa: E402
from inkling_worker import (  # noqa: E402
    BlobStore,
    InklingHttpDaemon,
    LiveInkling2LoopEngine,
    SlotPhase,
    handle_inkling_worker_request,
)
from inkling_worker.kv_snapshots import compute_token_pair_prefix_sha256  # noqa: E402
from inkling_worker.batching import (  # noqa: E402
    append_turn_anchor_states_safetensors,
    clear_turn_anchor_states_cache,
    compute_l23_post_sink_clause_mass_step,
    flush_turn_anchor_states_safetensors,
)
from inkling_worker.batching import step_batcher as sb_mod  # noqa: E402
from inkling_worker.batching.http_daemon import (  # noqa: E402
    DEFAULT_INKLING_HTTP_PORT,
    MAX_HTTP_BODY_BYTES,
)
from inkling_worker.engine import (  # noqa: E402
    EXO_CHANNEL_TOKEN_IDS,
    TOK_CONTENT_TEXT,
    TOK_END_MESSAGE,
    TOK_MESSAGE_USER,
)
from inkling_worker.self_test import (  # noqa: E402
    build_miniature_inkling_components,
    save_miniature_inkling_checkpoint,
)
from tests.inkling.fixtures import (  # noqa: E402
    build_bf16_mini_model,
    fresh_mini_engine,
    http_get_json,
    http_post_json,
    max_cache_and_conv_diff,
    put_blob_checked,
    sample_cartridge_manifest,
)
from worker_common.checkpoint import unwrap_inkling_text_model  # noqa: E402


class InklingStepBatcherAndHttpDaemonTests(unittest.TestCase):
    def tearDown(self) -> None:
        clear_turn_anchor_states_cache(flush_dirty=False)

    def test_root_cause_3_l23_zero_repeat_interleave_t2048_parity_and_states_cache_eviction(self) -> None:
        """Root Cause 3 + Alpha #3: Prove `compute_l23_post_sink_clause_mass_step` performs `0`
        `repeat_interleave` calls, matches dense `fp64` reference to `< 1e-5` up to `T = 2048` across
        `key_chunk_tokens=256` & `query_chunk_tokens=7`, and `flush_turn_anchor_states_safetensors`
        evicts flushed slabs from `_STATES_SAFETENSORS_CACHE`."""
        model, _, _ = build_miniature_inkling_components()
        tm = unwrap_inkling_text_model(model)
        l23_attn = tm.layers[23].self_attn
        g = torch.Generator(device="cpu").manual_seed(2026)

        t_len = 2048
        q_len = 19
        q_in = torch.randn((1, q_len, 64), generator=g, dtype=torch.float32)
        pos_ids = torch.tensor([[12, 255, 256, 511, 512, 777, *range(1900, 1900 + q_len - 6)]], dtype=torch.long)
        full_k = torch.randn((1, l23_attn.num_key_value_heads, t_len, l23_attn.head_dim), generator=g, dtype=torch.float32)
        spans = [(0, 128), (128, 600), (0, 600), (1500, 2048)]

        # Dense fp64 ground-truth reference:
        with torch.no_grad():
            kv_pos = torch.arange(t_len, dtype=torch.long)
            q_st = l23_attn.q_proj(q_in, pos_ids).double()
            k_rep = full_k.repeat_interleave(l23_attn.num_key_value_groups, dim=1).double().transpose(2, 3)
            rel_dist = pos_ids[0][:, None] - kv_pos[None, :]
            pos_b = l23_attn.relative_position_bias(q_in, rel_dist, pos_ids).double()
            sinks = l23_attn.sink_proj(q_in).transpose(1, 2).unsqueeze(-1).float().double()
            scores = ((q_st @ k_rep) * float(l23_attn.scaling) + pos_b).masked_fill(
                (rel_dist < 0)[None, None, :, :], float("-inf")
            )
            probs = torch.softmax(torch.cat([scores, sinks], dim=-1), dim=-1)[0]
            ref_masses = [float(probs[:, :, lo:hi].sum().item()) for lo, hi in spans]

            acc_list = [0.0] * len(spans)
            acc_tensor = torch.zeros((len(spans),), dtype=torch.float64)
            with mock.patch.object(torch.Tensor, "repeat_interleave", side_effect=AssertionError("repeat_interleave forbidden")):
                compute_l23_post_sink_clause_mass_step(
                    l23_attn, q_in, pos_ids, full_k, spans, acc_list, query_chunk_tokens=7, key_chunk_tokens=256
                )
                compute_l23_post_sink_clause_mass_step(
                    l23_attn, q_in, pos_ids, full_k, spans, acc_tensor, query_chunk_tokens=7, key_chunk_tokens=256
                )

        for idx, ref_v in enumerate(ref_masses):
            self.assertLess(abs(acc_list[idx] - ref_v), 1e-5)
            self.assertLess(abs(float(acc_tensor[idx].item()) - ref_v), 1e-5)
        self.assertAlmostEqual(acc_list[0] + acc_list[1], acc_list[2], places=5)

        # Streaming `states.safetensors` `0` `load_file` re-reads + `STATES_SAFETENSORS_CACHE_CAP=4` + flush eviction:
        self.assertEqual(sb_mod.STATES_SAFETENSORS_CACHE_CAP, 4)
        with tempfile.TemporaryDirectory() as tmp_str:
            st_path = Path(tmp_str) / "states.safetensors"
            expected_z: list[torch.Tensor] = []
            site_steps = [5, 17, 41, 47]
            with mock.patch("safetensors.torch.load_file", side_effect=AssertionError("load_file must not be called")):
                for turn_i in range(4):
                    z_rows = [torch.randn((4, 64), generator=g, dtype=torch.bfloat16)]
                    h_rows = [torch.randn((4, 64), generator=g, dtype=torch.bfloat16)]
                    expected_z.extend(z_rows)
                    aid = append_turn_anchor_states_safetensors(
                        st_path, z_rows, h_rows, site_steps, flush=(turn_i == 3)
                    )
                    self.assertEqual(aid, turn_i)
                self.assertIn(st_path.resolve(), sb_mod._STATES_SAFETENSORS_CACHE)
                with self.assertRaisesRegex(ValueError, "site_visits order"):
                    append_turn_anchor_states_safetensors(st_path, z_rows, h_rows, site_steps[::-1])
                flush_turn_anchor_states_safetensors(st_path)
                self.assertNotIn(st_path.resolve(), sb_mod._STATES_SAFETENSORS_CACHE)

            loaded = load_file(str(st_path), device="cpu")
            self.assertTrue(torch.equal(loaded["mlp_in"], torch.stack(expected_z, dim=0)))

    def test_step_batcher_b3_fp32_and_bf16_parity_across_workhorse_and_gear_shift(self) -> None:
        alt_pos = [0.35 if j % 2 == 0 else -0.35 for j in range(64)]
        alt_neg = [-x for x in alt_pos]
        cart = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 32,
            "widened_slots": 6,
            "banks": {
                "ExoRole:coordinator": {"11": [{"slot_lo": 32, "slot_hi": 34, "pass_scale": [1.0, 1.0, 0.0], "w_gate": [alt_pos, alt_neg], "w_up": [[0.3] * 64] * 2, "w_down": [[0.15, 0.15] for _ in range(64)]}]},
                "OrientTrunk": {"12@1": [{"slot_lo": 32, "slot_hi": 34, "pass_scale": [0.0, 1.0, 1.0], "w_gate": [alt_pos, alt_neg], "w_up": [[0.25] * 64] * 2, "w_down": [[0.12, 0.12] for _ in range(64)]}]},
                "ExoPlan:fork": {"17@2": [{"slot_lo": 34, "slot_hi": 36, "w_gate": [alt_pos, alt_neg], "w_up": [[0.22] * 64] * 2, "w_down": [[0.10, 0.10] for _ in range(64)]}]},
                "ExoPayload:fork": {"17@2": [{"slot_lo": 36, "slot_hi": 38, "w_gate": [alt_pos, alt_neg], "w_up": [[0.20] * 64] * 2, "w_down": [[0.08, 0.08] for _ in range(64)]}]},
            },
        }
        base_model, hf_tok, ll_tok = build_miniature_inkling_components()
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(base_model, hf_tok, ll_tokenizer=ll_tok, cartridge_bundle=cart, use_compile=False)

        ragged = [
            [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, TOK_END_MESSAGE],
            [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *range(45, 53), TOK_END_MESSAGE],
            [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *range(60, 75), TOK_END_MESSAGE],
        ]
        for idx, p_ids in enumerate(ragged):
            handle_inkling_worker_request(engine, {"op": "prefill", "kv_slot": f"seq_{idx}", "bank": "Base", "token_batches": [p_ids], "reset_kv": True})
            handle_inkling_worker_request(engine, {"op": "clone_kv_slot", "src_kv_slot": f"seq_{idx}", "dst_kv_slot": f"bat_{idx}"})

        rg_lark = r'start: "{\"pat\":\"" ("ab" | "cd") "\"}"'
        fork_lark = r'start: "{\"tasks\":[\"" ("t1" | "t2") "\"]}"'

        def _specs(pfx: str) -> list[dict[str, object]]:
            return [
                {
                    "kv_slot": f"{pfx}_0",
                    "role_stance_bank": "Base",
                    "orient_bank": "OrientTrunk",
                    "effort": 990,
                    "thinking_budget_policy": "force_close_at_budget",
                    "max_orient_thinking_tokens": 3,
                    "clause_token_spans": [[0, 4]],
                    "capture_sites": ["12@1", "17@2"],
                    "sampling": {"temperature": 1.0, "min_p": 0.02, "seed": 101},
                    "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark}, "max_payload_tokens": 20}],
                },
                {
                    "kv_slot": f"{pfx}_1",
                    "role_stance_bank": "ExoRole:coordinator",
                    "orient_bank": "OrientTrunk",
                    "effort": 990,
                    "thinking_budget_policy": "force_close_at_budget",
                    "max_orient_thinking_tokens": 3,
                    "sampling": {"temperature": 1.0, "min_p": 0.02, "seed": 202},
                    "branches": [
                        {
                            "channel": "fork",
                            "plan_gear_shift": {"plan_bank": "ExoPlan:fork", "section_header_markdown": "\n## Fork Plan\n", "max_plan_tokens": 2, "arm_visit41_deflator": True},
                            "payload_bank": "ExoPayload:fork",
                            "prefill_hud_text": '{"tasks":["',
                            "payload_grammar": {"kind": "lark_grammar", "spec": fork_lark},
                            "max_payload_tokens": 20,
                        }
                    ],
                },
                {
                    "kv_slot": f"{pfx}_2",
                    "role_stance_bank": "Base",
                    "orient_bank": "OrientTrunk",
                    "effort": 990,
                    "thinking_budget_policy": "force_close_at_budget",
                    "max_orient_thinking_tokens": 4,
                    "sampling": {"temperature": 1.0, "min_p": 0.02, "seed": 303},
                    "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark}, "max_payload_tokens": 20}],
                },
            ]

        with contextlib.ExitStack() as fp32_stack:
            prev_prec = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("highest")
            fp32_stack.callback(torch.set_float32_matmul_precision, prev_prec)
            if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
                prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
                torch.backends.cuda.matmul.allow_tf32 = False
                fp32_stack.callback(setattr, torch.backends.cuda.matmul, "allow_tf32", prev_tf32)
            if hasattr(torch.backends, "cudnn") and hasattr(torch.backends.cudnn, "allow_tf32"):
                prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
                torch.backends.cudnn.allow_tf32 = False
                fp32_stack.callback(setattr, torch.backends.cudnn, "allow_tf32", prev_cudnn_tf32)

            seq_outs = [{k: v for k, v in handle_inkling_worker_request(engine, {"op": "generate_span", **sp}).items() if k != "status"} for sp in _specs("seq")]
            with mock.patch.object(sb_mod, "run_48_visit_pass", wraps=sb_mod.run_48_visit_pass) as run_pass:
                bat_outs = handle_inkling_worker_request(engine, {"op": "generate_span_batch", "specs": _specs("bat")})["outputs"]
                run_pass.assert_called()
            for idx in range(3):
                self.assertEqual(seq_outs[idx]["spans"], bat_outs[idx]["spans"])
                self.assertEqual(seq_outs[idx]["seq_len_after"], bat_outs[idx]["seq_len_after"])
                kv_d, cv_d = max_cache_and_conv_diff(engine._kv_slots[f"seq_{idx}"].cache, engine._kv_slots[f"bat_{idx}"].cache)
                self.assertLess(float((engine._kv_slots[f"seq_{idx}"].last_logits - engine._kv_slots[f"bat_{idx}"].last_logits).abs().max().item()), 5e-6)
                self.assertLess(kv_d, 5e-6)
                self.assertLess(cv_d, 5e-6)

        with self.assertRaises(ValueError):
            handle_inkling_worker_request(engine, {"op": "generate_span_batch", "specs": [_specs("bat")[0], _specs("bat")[0]]})

        # BF16 parity `< 5e-4`:
        bf_engine = LiveInkling2LoopEngine.from_model_and_tokenizer(build_bf16_mini_model(base_model), hf_tok, ll_tokenizer=ll_tok, use_compile=False)
        for idx, p_ids in enumerate(ragged):
            handle_inkling_worker_request(bf_engine, {"op": "prefill", "kv_slot": f"bf_s_{idx}", "bank": "Base", "token_batches": [p_ids], "reset_kv": True})
            handle_inkling_worker_request(bf_engine, {"op": "clone_kv_slot", "src_kv_slot": f"bf_s_{idx}", "dst_kv_slot": f"bf_b_{idx}"})
            handle_inkling_worker_request(
                bf_engine,
                {
                    "op": "generate_span",
                    "kv_slot": f"bf_s_{idx}",
                    "effort": 990,
                    "thinking_budget_policy": "force_close_at_budget",
                    "max_orient_thinking_tokens": 2,
                    "sampling": {"temperature": 0.0, "seed": 19},
                    "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": r'start: "{\"q\":\"ok\"}"'}}],
                },
            )
        handle_inkling_worker_request(
            bf_engine,
            {
                "op": "generate_span_batch",
                "specs": [
                    {
                        "kv_slot": f"bf_b_{idx}",
                        "effort": 990,
                        "thinking_budget_policy": "force_close_at_budget",
                        "max_orient_thinking_tokens": 2,
                        "sampling": {"temperature": 0.0, "seed": 19},
                        "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": r'start: "{\"q\":\"ok\"}"'}}],
                    }
                    for idx in range(3)
                ],
            },
        )
        for idx in range(3):
            self.assertLess(
                float((bf_engine._kv_slots[f"bf_s_{idx}"].last_logits - bf_engine._kv_slots[f"bf_b_{idx}"].last_logits).abs().max().item()),
                5e-4,
            )

    def test_root_cause_4_chunked_2048_prefill_interleaves_with_active_decode_spans(self) -> None:
        """Root Cause 4: Concurrent `2,048`-token `prefill` (`4 x 512` chunks) on `slot_a` in parallel
        with `generate_span` on `slot_b` over `InklingHttpDaemon` yields `self.lock` between `512`-token
        chunks (`interleaved_prefill_yields >= 1`) and matches isolated execution to `< 1e-5`."""
        _, _, engine = fresh_mini_engine()
        self.assertEqual(engine.prefill_chunk_tokens, 512)
        long_2048 = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *[40 + (i % 70) for i in range(2045)], TOK_END_MESSAGE]
        self.assertEqual(len(long_2048), 2048)
        short_prompt = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 51, 52, 53, TOK_END_MESSAGE]
        rg_lark = r'start: "{\"pat\":\"interleave\"}"'

        # Isolated ground truth on `iso_a` (`2048` tokens) and `iso_b` (`generate_span`):
        handle_inkling_worker_request(engine, {"op": "prefill", "kv_slot": "iso_a", "bank": "Base", "token_batches": [long_2048], "reset_kv": True})
        handle_inkling_worker_request(engine, {"op": "prefill", "kv_slot": "iso_b", "bank": "Base", "token_batches": [short_prompt], "reset_kv": True})
        handle_inkling_worker_request(engine, {"op": "clone_kv_slot", "src_kv_slot": "iso_b", "dst_kv_slot": "slot_b"})
        iso_span = handle_inkling_worker_request(
            engine,
            {
                "op": "generate_span",
                "kv_slot": "iso_b",
                "effort": 990,
                "thinking_budget_policy": "force_close_at_budget",
                "max_orient_thinking_tokens": 6,
                "sampling": {"temperature": 0.0, "seed": 42},
                "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark}, "max_payload_tokens": 24}],
            },
        )

        decode_started_ev = threading.Event()
        orig_step = engine.step_batcher.step_decode_batch

        def _paced_decode_step(cursors: list[Any]) -> list[Any]:
            decode_started_ev.set()
            time.sleep(0.015)
            return orig_step(cursors)

        engine.step_batcher.step_decode_batch = _paced_decode_step  # type: ignore[method-assign]
        daemon = InklingHttpDaemon(engine, host="127.0.0.1", port=0, coalesce_window_s=0.0)
        daemon.start_background()
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                decode_fut = pool.submit(
                    http_post_json,
                    daemon.url,
                    {
                        "op": "generate_span",
                        "kv_slot": "slot_b",
                        "effort": 990,
                        "thinking_budget_policy": "force_close_at_budget",
                        "max_orient_thinking_tokens": 6,
                        "sampling": {"temperature": 0.0, "seed": 42},
                        "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark}, "max_payload_tokens": 24}],
                    },
                )
                self.assertTrue(decode_started_ev.wait(timeout=15.0))
                prefill_fut = pool.submit(
                    http_post_json,
                    daemon.url,
                    {"op": "prefill", "kv_slot": "slot_a", "bank": "Base", "token_batches": [long_2048], "reset_kv": True},
                )
                pre_out = prefill_fut.result(timeout=45.0)
                dec_out = decode_fut.result(timeout=45.0)

            self.assertEqual(pre_out["status"], "prefilled")
            self.assertEqual(len(pre_out["token_ids"]), 2048)
            self.assertGreaterEqual(daemon.interleaved_prefill_yields, 3)
            self.assertEqual(dec_out["spans"], iso_span["spans"])

            diff_a = float((engine._kv_slots["slot_a"].last_logits - engine._kv_slots["iso_a"].last_logits).abs().max().item())
            kv_a, cv_a = max_cache_and_conv_diff(engine._kv_slots["slot_a"].cache, engine._kv_slots["iso_a"].cache)
            diff_b = float((engine._kv_slots["slot_b"].last_logits - engine._kv_slots["iso_b"].last_logits).abs().max().item())
            self.assertLess(diff_a, 1e-5)
            self.assertLess(kv_a, 1e-5)
            self.assertLess(cv_a, 1e-5)
            self.assertLess(diff_b, 1e-5)
        finally:
            engine.step_batcher.step_decode_batch = orig_step  # type: ignore[method-assign]
            daemon.close()

    def test_http_daemon_batching_413_cas_idempotency_and_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            blob_dir = tmp_path / "blobs"
            _, _, engine = fresh_mini_engine(blob_dir=blob_dir)

            try:
                daemon = InklingHttpDaemon(engine, host="127.0.0.1", port=DEFAULT_INKLING_HTTP_PORT, blob_dir=blob_dir, coalesce_window_s=0.02, coalesce_target_batch=3)
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
                daemon = InklingHttpDaemon(engine, host="127.0.0.1", port=0, blob_dir=blob_dir, coalesce_window_s=0.02, coalesce_target_batch=3)

            daemon.start_background()
            base_url = f"http://127.0.0.1:{daemon.port}"
            try:
                self.assertEqual(http_get_json(f"{base_url}/v1/health")["status"], "ok")
                metadata = http_post_json(daemon.url, {"op": "runtime_metadata"})
                self.assertEqual(metadata["status"], "runtime_metadata")

                # 1. 3-thread cross-episode continuous batching (`max_observed_batch_size >= 2`):
                p_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, 43, TOK_END_MESSAGE]
                for idx in range(3):
                    http_post_json(daemon.url, {"op": "prefill", "kv_slot": f"con_{idx}", "bank": "Base", "token_batches": [p_ids], "reset_kv": True})
                barrier = threading.Barrier(3)
                rg_lark = r'start: "{\"q\":\"ok\"}"'

                def _call_span(idx: int) -> dict[str, Any]:
                    barrier.wait(timeout=10.0)
                    return http_post_json(
                        daemon.url,
                        {
                            "op": "generate_span",
                            "kv_slot": f"con_{idx}",
                            "effort": 990,
                            "thinking_budget_policy": "force_close_at_budget",
                            "max_orient_thinking_tokens": 5,
                            "sampling": {"temperature": 1.0, "min_p": 0.02, "seed": 500 + idx},
                            "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark}, "max_payload_tokens": 16}],
                        },
                    )

                with ThreadPoolExecutor(max_workers=3) as pool:
                    outs = [f.result(timeout=20.0) for f in [pool.submit(_call_span, i) for i in range(3)]]
                self.assertTrue(all(o["status"] == "generated_span" for o in outs))
                self.assertGreaterEqual(daemon.max_observed_batch_size, 2)

                # 2. HTTP 413 on BOTH `/rpc` AND `/lab/hippocratic` (`Alpha #4`!):
                for route in ("/rpc", "/lab/hippocratic"):
                    conn = http.client.HTTPConnection("127.0.0.1", daemon.port, timeout=10.0)
                    try:
                        conn.putrequest("POST", route)
                        conn.putheader("Content-Type", "application/json")
                        conn.putheader("Content-Length", str(MAX_HTTP_BODY_BYTES + 1))
                        conn.endheaders()
                        resp_413 = conn.getresponse()
                        _ = resp_413.read()
                        self.assertEqual(resp_413.status, 413, f"Expected 413 on {route}")
                    finally:
                        conn.close()

                # 3. CAS `/blobs/{sha256}` integrity + `Idempotency-Key` replay + blob-backed ops:
                with httpx.Client(base_url=base_url, timeout=20.0) as client:
                    payload = b"safetensors-cas-payload-" * 64
                    sha = hashlib.sha256(payload).hexdigest()
                    self.assertEqual(client.head(f"/blobs/{sha}").status_code, 404)
                    self.assertEqual(client.put("/blobs/NOT_HEX", content=b"x").status_code, 400)
                    self.assertEqual(client.put(f"/blobs/{sha}", content=payload + b"bad").status_code, 400)
                    put_blob_checked(client, payload)
                    self.assertEqual(client.get(f"/blobs/{sha}").content, payload)
                    self.assertTrue(client.delete(f"/blobs/{sha}").json()["deleted"])

                    # `Idempotency-Key` TTL replay (0 extra decode steps on replay):
                    steps_before = engine.step_batcher.total_batched_steps
                    idem_req = {
                        "op": "generate_span",
                        "kv_slot": "con_0",
                        "effort": 990,
                        "thinking_budget_policy": "force_close_at_budget",
                        "max_orient_thinking_tokens": 2,
                        "sampling": {"temperature": 0.0, "seed": 77},
                        "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark}, "max_payload_tokens": 16}],
                    }
                    r_idem_1 = client.post("/rpc", json=idem_req, headers={"Idempotency-Key": "idem-001"}).json()
                    steps_mid = engine.step_batcher.total_batched_steps
                    r_idem_2 = client.post("/rpc", json=idem_req, headers={"Idempotency-Key": "idem-001"}).json()
                    self.assertEqual(r_idem_1, r_idem_2)
                    self.assertGreater(steps_mid, steps_before)
                    self.assertEqual(engine.step_batcher.total_batched_steps, steps_mid)

                    # Blob-backed whitener + `emit_states_blob` + `emit_basis_blob` + `emit_output_blob`:
                    wf = tmp_path / "whitener.safetensors"
                    q_b = torch.linalg.qr(torch.randn(64, 2, dtype=torch.float32))[0].T.contiguous()
                    save_file({"mu_bg": torch.zeros(64), "sigma_inv_sqrt": torch.eye(64), "basis": q_b}, str(wf))
                    w_sha = put_blob_checked(client, wf.read_bytes())
                    span_cas = client.post(
                        "/rpc",
                        json={
                            "op": "generate_span",
                            "kv_slot": "con_1",
                            "effort": 990,
                            "thinking_budget_policy": "force_close_at_budget",
                            "max_orient_thinking_tokens": 2,
                            "emit_states_blob": True,
                            "visit41_deflator": {"safetensors_blob_sha256": w_sha, "gamma": 1.0},
                            "sampling": {"temperature": 0.0, "seed": 5},
                            "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark}, "max_payload_tokens": 16}],
                        },
                    ).json()
                    self.assertEqual(client.get(f"/blobs/{span_cas['states_blob_sha256']}").status_code, 200)
                    sib_cas = client.post(
                        "/v1/rpc",
                        json={
                            "op": "generate_deflated_siblings",
                            "emit_basis_blob": True,
                            "request": {
                                "k_siblings": 2,
                                "gamma": 1.0,
                                "whitener_spec": {"safetensors_blob_sha256": w_sha},
                                "base_turn": {
                                    "kv_slot": "con_1",
                                    "effort": 990,
                                    "thinking_budget_policy": "force_close_at_budget",
                                    "max_orient_thinking_tokens": 2,
                                    "sampling": {"temperature": 0.8, "seed": 19},
                                    "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark}, "max_payload_tokens": 16}],
                                },
                            },
                        },
                    ).json()
                    self.assertEqual(client.get(f"/blobs/{sib_cas['basis_blob_sha256']}").status_code, 200)
                    v48_cas = client.post("/rpc", json={"op": "capture_visit48_sidecar", "kv_slot": "con_1", "emit_output_blob": True}).json()
                    self.assertEqual(client.get(f"/blobs/{v48_cas['output_blob_sha256']}").status_code, 200)

                # 4. Mid-decode `/cancel/{slot_prefix}` + `drop_kv_slots_prefix`:
                for sid in ("ep42/root", "ep42/child", "ep99/keep"):
                    http_post_json(daemon.url, {"op": "prefill", "kv_slot": sid, "bank": "Base", "token_batches": [p_ids], "reset_kv": True})
                orig_step = engine.step_batcher.step_decode_batch
                started_ev = threading.Event()

                def _paced(cursors: list[Any]) -> list[Any]:
                    started_ev.set()
                    time.sleep(0.025)
                    return orig_step(cursors)

                engine.step_batcher.step_decode_batch = _paced  # type: ignore[method-assign]
                try:
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        sf = pool.submit(
                            lambda: httpx.post(
                                f"{base_url}/rpc",
                                json={
                                    "op": "generate_span",
                                    "kv_slot": "ep42/root",
                                    "effort": 990,
                                    "thinking_budget_policy": "force_close_at_budget",
                                    "max_orient_thinking_tokens": 80,
                                    "sampling": {"temperature": 1.0, "seed": 11},
                                    "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark}}],
                                },
                                timeout=20.0,
                            ).json()
                        )
                        self.assertTrue(started_ev.wait(timeout=5.0))
                        c_resp = httpx.post(f"{base_url}/cancel/ep42/", timeout=10.0).json()
                        self.assertIn("ep42/root", c_resp["cancelled_slots"])
                        self.assertEqual(sf.result(timeout=10.0)["status"], "error")
                    self.assertNotIn("ep42/root", engine._kv_slots)
                    self.assertIn("ep99/keep", engine._kv_slots)
                    self.assertEqual(
                        http_post_json(daemon.url, {"op": "drop_kv_slots_prefix", "prefix": "def"})["dropped_slots"],
                        [],
                    )
                finally:
                    engine.step_batcher.step_decode_batch = orig_step  # type: ignore[method-assign]
            finally:
                daemon.close()

            # Age-guarded BlobStore LRU:
            store = BlobStore(tmp_path / "lru_blobs", max_total_bytes=100, min_retain_age_s=10.0)
            s_old, _ = store.put_bytes(b"a" * 60)
            s_rec, _ = store.put_bytes(b"b" * 60)
            store._entries[s_old].last_touched_monotonic -= 25.0
            s_new, _ = store.put_bytes(b"c" * 30)
            self.assertIsNone(store.head(s_old))
            self.assertIsNotNone(store.head(s_rec))
            self.assertIsNotNone(store.head(s_new))

    def test_lab_routes_w0_restore_alpha4_lab_busy_409_cli_http_and_watchdog(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            blob_dir = tmp_path / "blobs"
            model, _, engine = fresh_mini_engine(blob_dir=blob_dir)
            orig_param_bytes = {name: p.detach().clone().view(torch.uint8) for name, p in model.named_parameters()}
            tok_read = int(EXO_CHANNEL_TOKEN_IDS["read"])

            daemon = InklingHttpDaemon(engine, host="127.0.0.1", port=0, blob_dir=blob_dir, coalesce_window_s=0.0)
            daemon.start_background()
            base_url = f"http://127.0.0.1:{daemon.port}"
            try:
                with httpx.Client(base_url=base_url, timeout=60.0) as client:
                    cart_sha = put_blob_checked(client, json.dumps(sample_cartridge_manifest(64)).encode("utf-8"))
                    mount_r = client.post("/rpc", json={"op": "reload_cartridge_bundle", "cartridge_blob_sha256": cart_sha}).json()
                    self.assertTrue(mount_r["provenance"]["cartridge_mounted"])
                    self.assertTrue(engine.sidecar_bank.has_embed_overlay)
                    self.assertTrue(
                        torch.equal(model.model.embed_tokens.weight[tok_read].detach().view(torch.uint8), orig_param_bytes["model.embed_tokens.weight"][tok_read])
                    )

                    # Exclusive GPU jobs reject worker RPC admission.
                    self.assertTrue(daemon.try_acquire_lab_exclusive())
                    try:
                        r_409 = client.post("/rpc", json={"op": "runtime_metadata"})
                        self.assertEqual(r_409.status_code, 409)
                        self.assertEqual(client.post("/v1/rpc", json={"op": "generate_span", "branches": []}).status_code, 409)
                        for invalid in ([], {"method": "runtime_metadata"}, {"op": 42}):
                            self.assertEqual(client.post("/rpc", json=invalid).status_code, 400)
                        self.assertEqual(client.post("/jsonrpc", json={"op": "runtime_metadata"}).status_code, 404)
                    finally:
                        daemon.release_lab_exclusive()

                    # Active decode slot also blocks `reload_cartridge_bundle` & `/lab/hippocratic` with 409:
                    with daemon._sched_cond:
                        daemon._active_slot_ids.add("inflight_slot")
                    try:
                        self.assertEqual(client.post("/rpc", json={"op": "reload_cartridge_bundle", "cartridge_blob_sha256": None}).status_code, 409)
                        self.assertEqual(client.post("/lab/hippocratic", json={"prompts_per_habitat": 1}).status_code, 409)
                    finally:
                        daemon._release_slots(["inflight_slot"])

                    # `/lab/hippocratic`, `/lab/capture`, & `/lab/eval_patch` unbind -> run on Base W_0 -> rebind:
                    hippo = client.post(
                        "/lab/hippocratic",
                        json={"habitat_prompts": {"Python": ["def f(x): return x"]}, "prompts_per_habitat": 1, "max_new_tokens": 2, "seed": 13},
                    )
                    self.assertEqual(hippo.status_code, 200)
                    self.assertEqual(hippo.json()["max_weighted_kl_nats"], 0.0)

                    cap = client.post(
                        "/lab/capture",
                        json={
                            "arm": "patch",
                            "run_id": "cap_01",
                            "cartridge_blob_sha256": cart_sha,
                            "active_bank": "OrientTrunk",
                            "spec": {"items": [{"item_id": "i1", "habitat": "SQL", "prompt_wire": "SELECT 1;", "anchor_kinds": ["turn_open_think", "cot_end_handoff"], "rollout_max_tokens": 2, "effort": 900}], "site_steps": [5, 41, 47], "seed": 7},
                        },
                    ).json()
                    cap_dir = tmp_path / "dl_cap"
                    cap_dir.mkdir()
                    for fname, b_sha in cap["bundle_blobs"].items():
                        (cap_dir / fname).write_bytes(client.get(f"/blobs/{b_sha}").content)
                    self.assertEqual(validate_unified_bundle(cap_dir)["n_sites"], 3)

                    sham_f, patch_f = tmp_path / "sham.safetensors", tmp_path / "patch.safetensors"
                    save_file({"layers.23.mlp.experts.7.down_proj": torch.full((64, 32), 0.02, dtype=torch.bfloat16)}, str(sham_f))
                    save_file({"layers.23.mlp.experts.4.down_proj": torch.full((64, 32), 0.30, dtype=torch.bfloat16)}, str(patch_f))
                    ev = client.post(
                        "/lab/eval_patch",
                        json={
                            "run_id": "ev_01",
                            "arm_blobs": {"sham": put_blob_checked(client, sham_f.read_bytes()), "patch": put_blob_checked(client, patch_f.read_bytes())},
                            "spec": {
                                "arms": {"stock": {"weights": {"kind": "unpatched_stock"}}, "sham": {"weights": {"kind": "safetensors_overlay", "is_delta": True}}, "patch": {"weights": {"kind": "safetensors_overlay", "is_delta": True}}},
                                "tasks_or_prompts": {"kind": "prompts", "prompts": [{"effort": 990, "item_id": "p1", "habitat": "Python", "prompt_wire": "x = 1", "max_new_tokens": 2}]},
                                "seed": 21,
                                "anchor_kinds": ["turn_open_think", "cot_end_handoff"],
                            },
                        },
                    ).json()
                    self.assertTrue(ev["report"]["ok"])
                    self.assertEqual(count_registered_hooks(model), 0)

                    unmount = client.post("/rpc", json={"op": "reload_cartridge_bundle", "cartridge_blob_sha256": None}).json()
                    self.assertFalse(unmount["provenance"]["cartridge_mounted"])
                    for name, p in model.named_parameters():
                        self.assertTrue(torch.equal(p.detach().view(torch.uint8), orig_param_bytes[name]))
            finally:
                daemon.close()

            # CLI `--http-port 0` SIGTERM round-trip + dead-man `idle_shutdown_secs` watchdog:
            ckpt_dir = save_miniature_inkling_checkpoint(tmp_path / "http_ckpt")
            worker_script = SCRIPTS_DIR / "portia_inkling_stdio_worker.py"
            env = {**os.environ, "PYTHONPATH": str(SCRIPTS_DIR), "OMP_NUM_THREADS": "2"}
            proc = subprocess.Popen(
                [sys.executable, str(worker_script), "--model-path", str(ckpt_dir), "--device", "cpu", "--http-port", "0"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            try:
                assert proc.stderr is not None
                banner = json.loads(proc.stderr.readline().strip())
                self.assertEqual(banner["status"], "http_daemon_listening")
                self.assertEqual(
                    http_post_json(str(banner["url"]), {"op": "runtime_metadata"})["status"],
                    "runtime_metadata",
                )
            finally:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=15)
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()
            self.assertEqual(proc.returncode, 0)

            wd_daemon = InklingHttpDaemon(engine, host="127.0.0.1", port=0, blob_dir=blob_dir, idle_shutdown_secs=0.2)
            wd_daemon.start_background()
            try:
                assert wd_daemon._thread is not None
                wd_daemon._thread.join(timeout=5.0)
                self.assertFalse(wd_daemon._thread.is_alive())
                self.assertEqual(wd_daemon.watchdog_triggered_reason, "idle_shutdown_secs")
            finally:
                wd_daemon.close()

    def test_r4b_reload_cartridge_bundle_toctou_lock_gap_and_concurrent_rpc_rejection(self) -> None:
        """[R-4b]: Verify `reload_cartridge_bundle` sets `_lab_active = True` under `_sched_cond` BEFORE
        acquiring `self.lock`, re-checks `_has_non_empty_kv_slots()` INSIDE `self.lock` so an in-flight
        slot mutation holding `self.lock` cannot be clobbered across the lock handoff, and always resets
        `_lab_active = False` in `finally:`."""
        from inkling_worker import DaemonBusyError
        from tests.inkling.fixtures import put_blob_checked, sample_cartridge_manifest

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            blob_dir = tmp_path / "blobs_r4b"
            _, _, engine = fresh_mini_engine(blob_dir=blob_dir)
            daemon = InklingHttpDaemon(engine, host="127.0.0.1", port=0, blob_dir=blob_dir, coalesce_window_s=0.0)
            daemon.start_background()
            base_url = f"http://127.0.0.1:{daemon.port}"
            try:
                with httpx.Client(base_url=base_url, timeout=30.0) as client:
                    cart_sha = put_blob_checked(client, json.dumps(sample_cartridge_manifest(64)).encode("utf-8"))
                    mount_ok = client.post("/rpc", json={"op": "reload_cartridge_bundle", "cartridge_blob_sha256": cart_sha})
                    self.assertEqual(mount_ok.status_code, 200)
                    self.assertTrue(mount_ok.json()["provenance"]["cartridge_mounted"])

                    # 1. Deterministic TOCTOU lock-handoff race:
                    #    Hold `daemon.lock` on the main thread (simulating a worker op that already cleared
                    #    `_sched_cond` when slots were empty and is about to populate `_kv_slots['race_ep']`).
                    #    Launch `reload_cartridge_bundle` on a background thread: it MUST set `_lab_active = True`
                    #    under `_sched_cond`, block on `daemon.lock`, reject concurrent RPCs with 409 while
                    #    waiting, then fail closed with 409 once `daemon.lock` is released with a warm slot,
                    #    leaving `cartridge_mounted == True` and `_lab_active == False`!
                    reload_results: list[httpx.Response] = []
                    reload_errors: list[BaseException] = []

                    def _run_reload() -> None:
                        try:
                            with httpx.Client(base_url=base_url, timeout=30.0) as c2:
                                reload_results.append(
                                    c2.post("/rpc", json={"op": "reload_cartridge_bundle", "cartridge_blob_sha256": None})
                                )
                        except BaseException as exc:  # noqa: BLE001
                            reload_errors.append(exc)

                    with daemon.lock:
                        t_reload = threading.Thread(target=_run_reload, daemon=True)
                        t_reload.start()
                        deadline = time.monotonic() + 5.0
                        while time.monotonic() < deadline:
                            with daemon._sched_cond:
                                if daemon._lab_active:
                                    break
                            time.sleep(0.005)
                        with daemon._sched_cond:
                            self.assertTrue(
                                daemon._lab_active,
                                "reload_cartridge_bundle must set _lab_active=True before releasing _sched_cond",
                            )

                        # Any concurrent worker op arriving during the handoff window MUST be rejected with 409:
                        r_concurrent = client.post("/rpc", json={"op": "runtime_metadata"})
                        self.assertEqual(r_concurrent.status_code, 409)

                        # Now populate `"race_ep"` while still holding `daemon.lock`, then release `daemon.lock`:
                        race_slot = engine._new_slot_state()
                        race_slot.session_token_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 42, TOK_END_MESSAGE]
                        race_slot.session_token_banks = ["Base"] * 4
                        engine._kv_slots["race_ep"] = race_slot

                    t_reload.join(timeout=10.0)
                    self.assertFalse(t_reload.is_alive())
                    self.assertEqual(reload_errors, [])
                    self.assertEqual(len(reload_results), 1)
                    self.assertEqual(reload_results[0].status_code, 409)

                    # Verify engine state was NOT mutated and `_lab_active` was cleanly reset in `finally:`:
                    with daemon._sched_cond:
                        self.assertFalse(daemon._lab_active)
                    self.assertTrue(engine.runtime_provenance["cartridge_mounted"])
                    self.assertIn("race_ep", engine._kv_slots)
                    self.assertEqual(len(engine._kv_slots["race_ep"].session_token_ids), 4)

                    # Subsequent RPCs succeed once `_lab_active` is released, and dropping `"race_ep"` re-enables reload:
                    self.assertEqual(client.post("/rpc", json={"op": "runtime_metadata"}).status_code, 200)
                    self.assertEqual(
                        client.post("/rpc", json={"op": "drop_kv_slot", "kv_slot": "race_ep"}).status_code,
                        200,
                    )

                    # 2. Multi-threaded concurrency barrage: `reload_cartridge_bundle` vs `prefill`/`drop_kv_slot`
                    def _worker_task(i: int) -> int:
                        with httpx.Client(base_url=base_url, timeout=30.0) as cw:
                            if i % 2 == 0:
                                r = cw.post(
                                    "/rpc",
                                    json={
                                        "op": "reload_cartridge_bundle",
                                        "cartridge_blob_sha256": cart_sha if (i % 4 == 0) else None,
                                    },
                                )
                                return r.status_code
                            sid = f"barrage_{i}"
                            r1 = cw.post(
                                "/rpc",
                                json={
                                    "op": "prefill",
                                    "kv_slot": sid,
                                    "bank": "Base",
                                    "token_batches": [[TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 50 + i, TOK_END_MESSAGE]],
                                    "reset_kv": True,
                                },
                            )
                            if r1.status_code == 200:
                                cw.post("/rpc", json={"op": "drop_kv_slot", "kv_slot": sid})
                            return r1.status_code

                    with ThreadPoolExecutor(max_workers=6) as pool:
                        codes = list(pool.map(_worker_task, range(12)))
                    self.assertTrue(all(c in (200, 409) for c in codes), f"Unexpected HTTP status codes: {codes}")
                    with daemon._sched_cond:
                        self.assertFalse(daemon._lab_active)
                    self.assertEqual(client.post("/rpc", json={"op": "runtime_metadata"}).status_code, 200)

                    # Verify `_lab_active` also resets cleanly if `_handler_fn` raises an unexpected exception:
                    with self.assertRaises((ValueError, Exception)):
                        daemon.execute_worker_request({"op": "reload_cartridge_bundle", "cartridge_blob_sha256": "not_a_sha"})
                    with daemon._sched_cond:
                        self.assertFalse(daemon._lab_active)
                    _ = DaemonBusyError
            finally:
                daemon.close()

    def test_r2_07_batch_decode_partial_visit_failure_poison_and_recovery_paths(self) -> None:
        """[R2-07]: Inject a mid-forward exception at visit 19 during a 2-slot `step_decode_batch`
        (both direct `generate_span_batch` and concurrent HTTP `/rpc` `generate_span`). Verify zero
        pre-forward `session_token_ids` advance, both co-batched slots transition to `SlotPhase.POISONED`
        with `slot.cache is None` (VRAM freed), non-reset follow-up ops fail closed immediately, and
        `reset_session`, `prefill(reset_kv=True)`, and clean `replay_from_snapshot` recover cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            blob_dir = tmp_path / "blobs"
            _, _, engine = fresh_mini_engine(blob_dir=blob_dir)
            rg_lark = r'start: "{\"q\":\"ok\"}"'
            prompt_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, 43, TOK_END_MESSAGE]

            for sid in ("batch_a", "batch_b"):
                engine.prefill("Base", slot_id=sid, token_batches=[prompt_ids], reset_kv=True)
                st = engine._kv_slots[sid]
                self.assertEqual(st.phase, SlotPhase.IDLE_COMMITTED)
                self.assertEqual(len(st.session_token_ids), 6)
                self.assertEqual(st.cache_seq_len(), 6)
                st.snapshots.save_snapshot("snap_clean", st)

            real_exec_visit = sb_mod.execute_visit_subblocks

            def _fail_at_visit_19(ctx: Any, *args: Any, **kwargs: Any) -> Any:
                if int(ctx.visit_idx) == 19:
                    raise RuntimeError("injected visit-19 kernel fault")
                return real_exec_visit(ctx, *args, **kwargs)

            specs_2 = [
                {
                    "kv_slot": sid,
                    "open_thinking_envelope": False,
                    "sampling": {"temperature": 0.0, "seed": 11 + idx},
                    "effort": 990,
                    "thinking_budget_policy": "force_close_at_budget",
                    "branches": [
                        {
                            "channel": "rg",
                            "payload_bank": "Base",
                            "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                            "max_payload_tokens": 8,
                        }
                    ],
                }
                for idx, sid in enumerate(("batch_a", "batch_b"))
            ]

            with mock.patch.object(sb_mod, "execute_visit_subblocks", side_effect=_fail_at_visit_19):
                with self.assertRaisesRegex(RuntimeError, "injected visit-19 kernel fault"):
                    engine.generate_span_batch(specs_2)

            for sid in ("batch_a", "batch_b"):
                st = engine._kv_slots[sid]
                self.assertEqual(st.phase, SlotPhase.POISONED)
                self.assertIsNone(st.cache)
                self.assertIsNone(st.last_logits)
                self.assertEqual(len(st.session_token_ids), 6)
                self.assertIn("visit-19", st.poison_reason or "")

            # All non-reset operations on a poisoned slot MUST fail closed immediately:
            for blocked_req in (
                {"op": "sample_token", "kv_slot": "batch_a", "bank": "Base"},
                {"op": "consume_token", "kv_slot": "batch_a", "bank": "Base", "token_id": 44},
                {"op": "prefill", "kv_slot": "batch_a", "bank": "Base", "token_batches": [[44]], "reset_kv": False},
                {
                    "op": "generate_span",
                    "kv_slot": "batch_a",
                    "open_thinking_envelope": False,
                    "effort": 990,
                    "thinking_budget_policy": "force_close_at_budget",
                    "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark}}],
                },
                {
                    "op": "splice_kv_slot",
                    "kv_slot": "batch_a",
                    "splice": {"regime": "tip_of_phase_exact", "prefix_unchanged_tokens": 6},
                },
                {"op": "capture_visit48_sidecar", "kv_slot": "batch_a", "emit_output_blob": True},
                {"op": "probe_patchscopes_passes", "kv_slot": "batch_a", "source_cursor": -1, "max_new_tokens": 2},
                {"op": "clone_kv_slot", "src_kv_slot": "batch_a", "dst_kv_slot": "batch_clone"},
                {"op": "clone_kv_slot", "src_kv_slot": "batch_a", "dst_kv_slot": "batch_a"},
            ):
                with self.assertRaisesRegex(RuntimeError, "kv_slot 'batch_a' is poisoned after failed/cancelled operation"):
                    handle_inkling_worker_request(engine, blocked_req)

            # Recovery path 1 (`reset_session`):
            handle_inkling_worker_request(engine, {"op": "reset_session", "kv_slot": "batch_a"})
            self.assertEqual(engine._kv_slots["batch_a"].phase, SlotPhase.IDLE_COMMITTED)
            self.assertEqual(len(engine._kv_slots["batch_a"].session_token_ids), 0)

            # Recovery path 2 (`prefill(..., reset_kv=True)`):
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "batch_b", "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True},
            )
            self.assertEqual(engine._kv_slots["batch_b"].phase, SlotPhase.IDLE_COMMITTED)
            self.assertEqual(engine._kv_slots["batch_b"].cache_seq_len(), 6)
            self.assertEqual(len(engine._kv_slots["batch_b"].session_token_ids), 6)

            # Verify concurrent HTTP `/rpc` `generate_span` batch failure also poisons both slots & never releases clean:
            daemon = InklingHttpDaemon(
                engine, host="127.0.0.1", port=0, blob_dir=blob_dir, coalesce_window_s=0.03, coalesce_target_batch=2
            )
            daemon.start_background()
            try:
                for sid in ("http_a", "http_b"):
                    http_post_json(
                        daemon.url,
                        {"op": "prefill", "kv_slot": sid, "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True},
                    )
                    engine._kv_slots[sid].snapshots.save_snapshot("snap_http", engine._kv_slots[sid])

                barrier = threading.Barrier(2)

                def _call_http_span(sid: str) -> dict[str, Any]:
                    barrier.wait(timeout=5.0)
                    return http_post_json(
                        daemon.url,
                        {
                            "op": "generate_span",
                            "kv_slot": sid,
                            "open_thinking_envelope": False,
                            "sampling": {"temperature": 0.0, "seed": 7},
                            "effort": 990,
                            "thinking_budget_policy": "force_close_at_budget",
                            "branches": [
                                {
                                    "channel": "rg",
                                    "payload_bank": "Base",
                                    "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                                    "max_payload_tokens": 8,
                                }
                            ],
                        },
                    )

                with mock.patch.object(sb_mod, "execute_visit_subblocks", side_effect=_fail_at_visit_19):
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        http_outs = [
                            f.result(timeout=15.0)
                            for f in (pool.submit(_call_http_span, "http_a"), pool.submit(_call_http_span, "http_b"))
                        ]
                for out in http_outs:
                    self.assertEqual(out["status"], "error")
                    self.assertIn("visit-19", out["message"])

                for sid in ("http_a", "http_b"):
                    st = engine._kv_slots[sid]
                    self.assertEqual(st.phase, SlotPhase.POISONED)
                    self.assertIsNone(st.cache)
                    follow_err = http_post_json(daemon.url, {"op": "sample_token", "kv_slot": sid, "bank": "Base"})
                    self.assertEqual(follow_err["status"], "error")
                    self.assertIn("is poisoned", follow_err["message"])

                # Recovery path 3a (`replay_from_snapshot` from stored clean snapshot):
                rep_stored = http_post_json(
                    daemon.url,
                    {
                        "op": "replay_from_snapshot",
                        "kv_slot": "http_a",
                        "snapshot_id": "snap_http",
                        "prefix_unchanged_tokens": 6,
                        "suffix_spans": [],
                    },
                )
                self.assertEqual(rep_stored["status"], "replayed_from_snapshot")
                self.assertEqual(engine._kv_slots["http_a"].phase, SlotPhase.IDLE_COMMITTED)
                self.assertEqual(engine._kv_slots["http_a"].cache_seq_len(), 6)

                # Recovery path 3b (`replay_from_snapshot` with evicted snapshot & `prefix_unchanged_tokens == 0`):
                engine._kv_slots["http_b"].snapshots.clear()
                bad_rep = http_post_json(
                    daemon.url,
                    {
                        "op": "replay_from_snapshot",
                        "kv_slot": "http_b",
                        "snapshot_id": "missing_snap",
                        "prefix_unchanged_tokens": 6,
                        "suffix_spans": [],
                    },
                )
                self.assertEqual(bad_rep["status"], "error")
                self.assertIn("is poisoned", bad_rep["message"])

                empty_sha = compute_token_pair_prefix_sha256([])
                rep_zero = http_post_json(
                    daemon.url,
                    {
                        "op": "replay_from_snapshot",
                        "kv_slot": "http_b",
                        "snapshot_id": "missing_snap",
                        "prefix_unchanged_tokens": 0,
                        "expected_prefix_sha256": empty_sha,
                        "suffix_spans": [{"bank": "Base", "token_ids": prompt_ids}],
                    },
                )
                self.assertEqual(rep_zero["status"], "replayed_from_snapshot")
                self.assertEqual(engine._kv_slots["http_b"].phase, SlotPhase.IDLE_COMMITTED)
                self.assertEqual(engine._kv_slots["http_b"].cache_seq_len(), 6)
                ok_span = http_post_json(
                    daemon.url,
                    {
                        "op": "generate_span",
                        "kv_slot": "http_b",
                        "open_thinking_envelope": False,
                        "sampling": {"temperature": 0.0, "seed": 9},
                        "effort": 990,
                        "thinking_budget_policy": "force_close_at_budget",
                        "branches": [
                            {
                                "channel": "rg",
                                "payload_bank": "Base",
                                "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                                "max_payload_tokens": 8,
                            }
                        ],
                    },
                )
                self.assertEqual(ok_span["status"], "generated_span")
            finally:
                daemon.close()

    def test_r2_07_mid_chunk_prefill_cancel_poison_and_atomic_cross_role_clone(self) -> None:
        """[R2-07]: Verify cancelling a `1,536`-token (`3 x 512`) prefill between chunk 0 and chunk 1
        poisons the slot (`slot.cache is None`, never left `IDLE_COMMITTED` with a partial prefix),
        single-slot coroutine abort poisons only the aborted slot without harming co-batched peers,
        and failed `clone_kv_slot_with_role` never publishes a half-reprefilled `dst_slot`."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            blob_dir = tmp_path / "blobs"
            _, _, engine = fresh_mini_engine(blob_dir=blob_dir)

            with mock.patch.object(engine, "prefill", side_effect=TypeError("model error")) as prefill:
                with self.assertRaisesRegex(TypeError, "model error"):
                    handle_inkling_worker_request(engine, {"op": "prefill", "kv_slot": "broken"})
                prefill.assert_called_once()

            # 1. Cancel `1,536`-token (`3 x 512`) prefill right after chunk 0 completes:
            cancelled_set: set[str] = set()
            observed_chunk_lens: list[int] = []

            def _cancel_after_first_chunk(sid: str) -> None:
                st = engine._kv_slots[sid]
                observed_chunk_lens.append(len(st.session_token_ids))
                cancelled_set.add(sid)

            engine._slot_cancel_checker = lambda sid: sid in cancelled_set
            engine._inter_chunk_yield_hook = _cancel_after_first_chunk
            try:
                long_tokens = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *([42] * 1533), TOK_END_MESSAGE]
                self.assertEqual(len(long_tokens), 1536)
                with self.assertRaisesRegex(RuntimeError, "Cancelled kv_slot chunk_victim"):
                    engine.prefill("Base", slot_id="chunk_victim", token_batches=[long_tokens], reset_kv=True)

                # Chunk 0 (`512` tokens) completed post-forward, then inter-chunk cancel aborted before chunk 1
                # and poisoned `"chunk_victim"` with `cache is None`:
                self.assertEqual(observed_chunk_lens, [512])
                victim = engine._kv_slots["chunk_victim"]
                self.assertEqual(victim.phase, SlotPhase.POISONED)
                self.assertIsNone(victim.cache)
                self.assertIsNone(victim.last_logits)
                cancelled_set.clear()
                with self.assertRaisesRegex(RuntimeError, "kv_slot 'chunk_victim' is poisoned"):
                    engine.sample_token("Base", slot_id="chunk_victim")
            finally:
                engine._slot_cancel_checker = None
                engine._inter_chunk_yield_hook = None

            # 2. Failed cross-role `clone_kv_slot_with_role` MUST NOT publish `dst_unborn` or corrupt `dst_existing`:
            assert engine.blob_store is not None
            role_cart = sample_cartridge_manifest(64)
            role_cart["widened_slots"] = 4
            alt_vec = [0.35 if i % 2 == 0 else -0.35 for i in range(64)]
            role_cart["banks"]["ExoRole:implementer"] = {
                "17@2": [
                    {
                        "slot_lo": 32,
                        "slot_hi": 33,
                        "w_gate": [alt_vec],
                        "w_up": [[0.4] * 64],
                        "w_down": [[0.3] for _ in range(64)],
                        "post_conv_calibrated": True,
                    }
                ]
            }
            role_sha, _ = engine.blob_store.put_bytes(json.dumps(role_cart).encode("utf-8"))
            short_prompt = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 51, 52, TOK_END_MESSAGE]
            handle_inkling_worker_request(
                engine,
                {
                    "op": "prefill",
                    "kv_slot": "src_role",
                    "bank": "Base",
                    "token_batches": [[TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *([51] * 700), TOK_END_MESSAGE]],
                    "reset_kv": True,
                    "cartridge_overlay": role_sha,
                },
            )
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "dst_existing", "bank": "Base", "token_batches": [short_prompt], "reset_kv": True},
            )
            existing_logits_before = engine._kv_slots["dst_existing"].last_logits.detach().clone()

            def _cancel_clone_dst(sid: str) -> None:
                if sid in ("dst_unborn", "dst_existing"):
                    cancelled_set.add(sid)

            engine._slot_cancel_checker = lambda sid: sid in cancelled_set
            engine._inter_chunk_yield_hook = _cancel_clone_dst
            try:
                with self.assertRaisesRegex(RuntimeError, "Cancelled kv_slot dst_unborn"):
                    engine.clone_kv_slot_with_role(
                        "src_role", "dst_unborn", dst_role_bank="ExoRole:implementer"
                    )
                self.assertNotIn("dst_unborn", engine._kv_slots)

                cancelled_set.clear()
                with self.assertRaisesRegex(RuntimeError, "Cancelled kv_slot dst_existing"):
                    engine.clone_kv_slot_with_role(
                        "src_role", "dst_existing", dst_role_bank="ExoRole:implementer"
                    )
                self.assertEqual(engine._kv_slots["dst_existing"].phase, SlotPhase.IDLE_COMMITTED)
                self.assertEqual(len(engine._kv_slots["dst_existing"].session_token_ids), len(short_prompt))
                self.assertTrue(torch.equal(engine._kv_slots["dst_existing"].last_logits, existing_logits_before))
            finally:
                cancelled_set.clear()
                engine._slot_cancel_checker = None
                engine._inter_chunk_yield_hook = None

            # 3. Closing an Option-C coroutine mid-turn (`GeneratorExit`) poisons that slot immediately:
            rg_lark = r'start: "{\"q\":\"ok\"}"'
            engine.prefill("Base", slot_id="coro_midturn", token_batches=[short_prompt], reset_kv=True)
            coro = engine.step_batcher._drive_option_c_turn_coroutine(
                {
                    "effort": 990,
                    "thinking_budget_policy": "force_close_at_budget",
                    "max_orient_thinking_tokens": 4,
                    "sampling": {"temperature": 0.0, "seed": 3},
                    "branches": [
                        {
                            "channel": "rg",
                            "payload_bank": "Base",
                            "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                            "max_payload_tokens": 8,
                        }
                    ],
                },
                "coro_midturn",
            )
            first_cursor = next(coro)
            step_res = engine.step_batcher.step_decode_batch([first_cursor])[0]
            _ = coro.send(step_res)
            coro.close()
            st_mid = engine._kv_slots["coro_midturn"]
            self.assertEqual(st_mid.phase, SlotPhase.POISONED)
            self.assertIsNone(st_mid.cache)

    def test_r2_20_prefix_tombstone_stuck_timeout_paging_barrier_and_heartbeat_races(self) -> None:
        """[R2-20]: Verify `PrefixTombstone` blocks new `f-1234/*` admissions while draining active &
        pending slots without touching `slot.cache` concurrently, `cancel_wait_timeout_s` fails closed
        with HTTP `504` / `TimeoutError` and poisons/drops on eventual release, `page_inactive_slots`
        `_paging_barrier` serializes new slot activations while protecting active GPU slots, and
        `touch_heartbeat` / `_non_empty_kv_slot_ids` never races with slot dict mutations."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            blob_dir = tmp_path / "blobs"
            _, _, engine = fresh_mini_engine(blob_dir=blob_dir)
            rg_lark = r'start: "{\"q\":\"ok\"}"'
            prompt_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 61, 62, 63, TOK_END_MESSAGE]

            daemon = InklingHttpDaemon(
                engine, host="127.0.0.1", port=0, blob_dir=blob_dir, coalesce_window_s=0.0, coalesce_target_batch=1
            )
            daemon.start_background()
            base_url = f"http://127.0.0.1:{daemon.port}"
            try:
                for sid in ("f-1234/active", "f-1234/pending", "f-1234/idle", "f-9999/keep"):
                    http_post_json(
                        daemon.url,
                        {"op": "prefill", "kv_slot": sid, "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True},
                    )

                orig_step = engine.step_batcher.step_decode_batch
                in_step_ev = threading.Event()
                release_step_ev = threading.Event()
                cache_was_live_during_step: list[bool] = []

                def _gated_step(cursors: list[Any]) -> list[Any]:
                    in_step_ev.set()
                    release_step_ev.wait(timeout=5.0)
                    cache_was_live_during_step.append(all(c.slot.cache is not None for c in cursors))
                    return orig_step(cursors)

                engine.step_batcher.step_decode_batch = _gated_step  # type: ignore[method-assign]
                try:
                    with ThreadPoolExecutor(max_workers=6) as pool:
                        f_active = pool.submit(
                            http_post_json,
                            daemon.url,
                            {
                                "op": "generate_span",
                                "kv_slot": "f-1234/active",
                                "effort": 990,
                                "thinking_budget_policy": "force_close_at_budget",
                                "max_orient_thinking_tokens": 16,
                                "sampling": {"temperature": 1.0, "seed": 21},
                                "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark}}],
                            },
                        )
                        self.assertTrue(in_step_ev.wait(timeout=5.0))

                        # Queue a pending span on `"f-1234/pending"` while `_scheduler_loop` is blocked inside `_gated_step`:
                        f_pending = pool.submit(
                            http_post_json,
                            daemon.url,
                            {
                                "op": "generate_span",
                                "kv_slot": "f-1234/pending",
                                "effort": 990,
                                "thinking_budget_policy": "force_close_at_budget",
                                "max_orient_thinking_tokens": 4,
                                "sampling": {"temperature": 0.0, "seed": 22},
                                "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark}}],
                            },
                        )
                        deadline = time.monotonic() + 3.0
                        while time.monotonic() < deadline:
                            with daemon._sched_cond:
                                if any(q.slot_id == "f-1234/pending" for q in daemon._pending_spans):
                                    break
                            time.sleep(0.005)

                        # Start `drop_kv_slots_prefix("f-1234/")` — it MUST register a `PrefixTombstone`, abort
                        # `"f-1234/pending"` immediately, and wait for `"f-1234/active"` to finish its kernel!
                        f_drop = pool.submit(
                            http_post_json,
                            daemon.url,
                            {"op": "drop_kv_slots_prefix", "prefix": "f-1234/"},
                        )
                        deadline = time.monotonic() + 3.0
                        while time.monotonic() < deadline:
                            with daemon._sched_cond:
                                if "f-1234/" in daemon._tombstoned_prefixes:
                                    break
                            time.sleep(0.005)
                        with daemon._sched_cond:
                            self.assertIn("f-1234/", daemon._tombstoned_prefixes)

                        # `"f-1234/pending"` was drained immediately with `"Cancelled kv_slot"`:
                        r_pending = f_pending.result(timeout=3.0)
                        self.assertEqual(r_pending["status"], "error")
                        self.assertIn("Cancelled kv_slot f-1234/pending", r_pending["message"])

                        # Every new admission under `"f-1234/"` during the tombstone window MUST be rejected immediately:
                        for rejected_payload in (
                            {
                                "op": "generate_span",
                                "kv_slot": "f-1234/child_span",
                                "open_thinking_envelope": False,
                                "effort": 990,
                                "thinking_budget_policy": "force_close_at_budget",
                                "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark}}],
                            },
                            {
                                "op": "generate_span_batch",
                                "specs": [
                                    {
                                        "kv_slot": "f-1234/child_batch",
                                        "open_thinking_envelope": False,
                                        "effort": 990,
                                        "thinking_budget_policy": "force_close_at_budget",
                                        "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark}}],
                                    }
                                ],
                            },
                            {
                                "op": "prefill",
                                "kv_slot": "f-1234/child_prefill",
                                "bank": "Base",
                                "token_batches": [prompt_ids],
                                "reset_kv": True,
                            },
                            {
                                "op": "clone_kv_slot",
                                "src_kv_slot": "f-9999/keep",
                                "dst_kv_slot": "f-1234/child_clone",
                            },
                        ):
                            r_rej = http_post_json(daemon.url, rejected_payload)
                            self.assertEqual(r_rej["status"], "error")
                            self.assertIn("Cancelled kv_slot f-1234/", r_rej["message"])

                        # Meanwhile `"f-1234/active"`'s cache has NOT been deleted out from under the running step:
                        self.assertIsNotNone(engine._kv_slots["f-1234/active"].cache)

                        release_step_ev.set()
                        r_active = f_active.result(timeout=10.0)
                        r_drop = f_drop.result(timeout=10.0)

                    self.assertTrue(all(cache_was_live_during_step))
                    self.assertEqual(r_active["status"], "error")
                    self.assertEqual(r_drop["status"], "dropped_kv_slots")
                    self.assertTrue(
                        all(not k.startswith("f-1234/") for k in engine._kv_slots),
                        f"Expected all f-1234/* slots dropped, got {sorted(engine._kv_slots)}",
                    )
                    self.assertIn("f-9999/keep", engine._kv_slots)
                    with daemon._sched_cond:
                        self.assertEqual(daemon._tombstoned_prefixes, {})

                    # Once the tombstone is lifted, a fresh `"f-1234/reborn"` slot can be created cleanly:
                    r_reborn = http_post_json(
                        daemon.url,
                        {"op": "prefill", "kv_slot": "f-1234/reborn", "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True},
                    )
                    self.assertEqual(r_reborn["status"], "prefilled")
                finally:
                    release_step_ev.set()
                    engine.step_batcher.step_decode_batch = orig_step  # type: ignore[method-assign]

                # 2. Stuck-kernel `cancel_wait_timeout_s` fail-closed (`HTTP 504`) + deferred poison/drop on release:
                http_post_json(
                    daemon.url,
                    {"op": "prefill", "kv_slot": "stuck/ep1", "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True},
                )
                stuck_in_ev = threading.Event()
                stuck_rel_ev = threading.Event()
                stuck_cache_intact: list[bool] = []

                def _stuck_step(cursors: list[Any]) -> list[Any]:
                    stuck_in_ev.set()
                    stuck_rel_ev.wait(timeout=5.0)
                    stuck_cache_intact.append(all(c.slot.cache is not None for c in cursors))
                    return orig_step(cursors)

                prev_timeout = daemon.cancel_wait_timeout_s
                daemon.cancel_wait_timeout_s = 0.06
                engine.step_batcher.step_decode_batch = _stuck_step  # type: ignore[method-assign]
                try:
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        f_stuck = pool.submit(
                            http_post_json,
                            daemon.url,
                            {
                                "op": "generate_span",
                                "kv_slot": "stuck/ep1",
                                "effort": 990,
                                "thinking_budget_policy": "force_close_at_budget",
                                "max_orient_thinking_tokens": 12,
                                "sampling": {"temperature": 1.0, "seed": 31},
                                "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark}}],
                            },
                        )
                        self.assertTrue(stuck_in_ev.wait(timeout=5.0))
                        resp_504 = httpx.post(f"{base_url}/cancel/stuck/", timeout=5.0)
                        self.assertEqual(resp_504.status_code, 504)
                        # Cache was NOT deleted while kernel is still stuck in `_active_slot_ids`:
                        self.assertIsNotNone(engine._kv_slots["stuck/ep1"].cache)

                        stuck_rel_ev.set()
                        r_stuck = f_stuck.result(timeout=10.0)
                        self.assertEqual(r_stuck["status"], "error")
                    self.assertEqual(stuck_cache_intact, [True])
                    self.assertNotIn("stuck/ep1", engine._kv_slots)
                    with daemon._sched_cond:
                        self.assertEqual(daemon.lease_table.deferred_drop_slot_ids, set())
                finally:
                    stuck_rel_ev.set()
                    daemon.cancel_wait_timeout_s = prev_timeout
                    engine.step_batcher.step_decode_batch = orig_step  # type: ignore[method-assign]

                # 3. `page_inactive_slots` `_paging_barrier` blocks new slot activations & protects active slots:
                for sid in ("pg_active", "pg_idle", "pg_waiter"):
                    http_post_json(
                        daemon.url,
                        {"op": "prefill", "kv_slot": sid, "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True},
                    )
                pg_in_ev = threading.Event()
                pg_rel_ev = threading.Event()

                def _held_step(cursors: list[Any]) -> list[Any]:
                    pg_in_ev.set()
                    pg_rel_ev.wait(timeout=5.0)
                    return orig_step(cursors)

                engine.step_batcher.step_decode_batch = _held_step  # type: ignore[method-assign]
                try:
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        f_pg_act = pool.submit(
                            http_post_json,
                            daemon.url,
                            {
                                "op": "generate_span",
                                "kv_slot": "pg_active",
                                "open_thinking_envelope": False,
                                "sampling": {"temperature": 0.0, "seed": 41},
                                "effort": 990,
                                "thinking_budget_policy": "force_close_at_budget",
                                "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark}, "max_payload_tokens": 4}],
                            },
                        )
                        self.assertTrue(pg_in_ev.wait(timeout=5.0))
                        # Launch `page_inactive_slots` with `active_kv_slots=[]` while `"pg_active"` is leased on GPU:
                        f_page = pool.submit(
                            http_post_json,
                            daemon.url,
                            {"op": "page_inactive_slots", "active_kv_slots": []},
                        )
                        deadline = time.monotonic() + 3.0
                        while time.monotonic() < deadline:
                            with daemon._sched_cond:
                                if daemon._paging_barrier:
                                    break
                            time.sleep(0.005)
                        with daemon._sched_cond:
                            self.assertTrue(daemon._paging_barrier)

                        # Queue `"pg_waiter"` while `_paging_barrier` is held: it MUST NOT enter `_active_slot_ids` yet!
                        f_waiter = pool.submit(
                            http_post_json,
                            daemon.url,
                            {"op": "prefill", "kv_slot": "pg_waiter", "bank": "Base", "token_batches": [[64]], "reset_kv": False},
                        )
                        time.sleep(0.03)
                        with daemon._sched_cond:
                            self.assertNotIn("pg_waiter", daemon._active_slot_ids)

                        pg_rel_ev.set()
                        r_pg_act = f_pg_act.result(timeout=10.0)
                        r_page = f_page.result(timeout=10.0)
                        r_waiter = f_waiter.result(timeout=10.0)
                    self.assertEqual(r_pg_act["status"], "generated_span")
                    self.assertEqual(r_page["status"], "inactive_slots_paged")
                    # `"pg_active"` was in `_active_slot_ids` when `page_inactive_slots` entered `_sched_cond`,
                    # so `"pg_active"` was protected while `"pg_idle"` was paged:
                    self.assertIn("pg_idle", r_page["paged_to_cpu_slots"])
                    self.assertNotIn("pg_active", r_page["paged_to_cpu_slots"])
                    self.assertIn("pg_active", r_page["resident_gpu_slots"])
                    self.assertEqual(r_waiter["status"], "prefilled")
                finally:
                    pg_rel_ev.set()
                    engine.step_batcher.step_decode_batch = orig_step  # type: ignore[method-assign]

                # 4. Concurrent `touch_heartbeat` / `_non_empty_kv_slot_ids` vs rapid slot churn (`0` dict resize errors):
                churn_errors: list[BaseException] = []

                def _churn_slots(worker_idx: int) -> None:
                    try:
                        for step_i in range(40):
                            sid = f"hb_churn_{worker_idx}_{step_i}"
                            daemon.execute_worker_request(
                                {"op": "prefill", "kv_slot": sid, "bank": "Base", "token_batches": [[70 + worker_idx]], "reset_kv": True}
                            )
                            daemon.execute_worker_request({"op": "drop_kv_slot", "kv_slot": sid})
                    except BaseException as exc:  # noqa: BLE001
                        churn_errors.append(exc)

                def _poll_heartbeat() -> None:
                    try:
                        for _ in range(80):
                            hb = daemon.touch_heartbeat()
                            self.assertEqual(hb["status"], "ok")
                    except BaseException as exc:  # noqa: BLE001
                        churn_errors.append(exc)

                with ThreadPoolExecutor(max_workers=4) as pool:
                    futs = [
                        pool.submit(_churn_slots, 0),
                        pool.submit(_churn_slots, 1),
                        pool.submit(_poll_heartbeat),
                        pool.submit(_poll_heartbeat),
                    ]
                    for fut in futs:
                        fut.result(timeout=20.0)
                self.assertEqual(churn_errors, [])

                # 5. B6 + B10: exact `/cancel-slots` isolation, `generated_span_batch_partial` per-member
                #    settlement, and `states.safetensors` metadata/h_final preservation!
                for sid in ("grp_x_0", "grp_x_1"):
                    http_post_json(
                        daemon.url,
                        {"op": "prefill", "kv_slot": sid, "bank": "Base", "token_batches": [[41, 42]], "reset_kv": True},
                    )
                c_exact = httpx.post(
                    f"http://127.0.0.1:{daemon.port}/cancel-slots",
                    json={"slot_ids": ["grp_x_0"]},
                    timeout=10.0,
                ).json()
                self.assertEqual(c_exact["cancelled_slots"], ["grp_x_0"])
                self.assertNotIn("grp_x_0", engine._kv_slots)
                self.assertIn("grp_x_1", engine._kv_slots)

                # Partial batch failure (`grp_x_1` succeeds while `grp_bad` has empty branches -> `Failed`):
                part = http_post_json(
                    daemon.url,
                    {
                        "op": "generate_span_batch",
                        "specs": [
                            {
                                "kv_slot": "grp_x_1",
                                "effort": 990,
                                "thinking_budget_policy": "force_close_at_budget",
                                "max_orient_thinking_tokens": 1,
                                "sampling": {"temperature": 0.0, "seed": 3},
                                "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": r'start: "{\"q\":\"ok\"}"'}}],
                            },
                            {
                                "kv_slot": "grp_bad",
                                "branches": [],
                            },
                        ],
                    },
                )
                self.assertEqual(part["status"], "generated_span_batch_partial")
                self.assertEqual(part["outcomes"][0]["outcome"], "committed")
                self.assertEqual(part["outcomes"][0]["slot_id"], "grp_x_1")
                self.assertEqual(part["outcomes"][1]["outcome"], "failed")
                self.assertEqual(part["outcomes"][1]["slot_id"], "grp_bad")

                # `B10`: metadata-backed `site_visits` respected & existing `h_final` protected from silent drop:
                meta_st = tmp_path / "meta_states.safetensors"
                save_file(
                    {
                        "mlp_in": torch.zeros((1, 2, 64), dtype=torch.bfloat16),
                        "resid_post": torch.zeros((1, 2, 64), dtype=torch.bfloat16),
                        "h_final": torch.ones((1, 64), dtype=torch.bfloat16),
                    },
                    str(meta_st),
                    metadata={"site_visits": "[41, 47]"},
                )
                with self.assertRaisesRegex(ValueError, "h_final"):
                    append_turn_anchor_states_safetensors(
                        meta_st,
                        [torch.zeros((2, 64), dtype=torch.bfloat16)],
                        [torch.zeros((2, 64), dtype=torch.bfloat16)],
                        [41, 47],
                    )
            finally:
                daemon.close()

    def test_lockfree_heartbeat_and_health_respond_under_200ms_while_gpu_lock_held(self) -> None:
        """Prove `/lease/heartbeat` and `/health` respond in `< 0.2s` even while `daemon.lock`
        is continuously held by a long-running in-flight GPU forward, and return exact updated
        slot counts once idle."""
        _, _, engine = fresh_mini_engine()
        daemon = InklingHttpDaemon(
            engine,
            host="127.0.0.1",
            port=0,
            coalesce_window_s=0.0,
            idle_shutdown_secs=30.0,
        )
        daemon.start_background()
        base_url = f"http://127.0.0.1:{daemon.port}"
        p_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, 43, TOK_END_MESSAGE]
        try:
            http_post_json(
                daemon.url,
                {"op": "prefill", "kv_slot": "warm_before_lock", "bank": "Base", "token_batches": [p_ids], "reset_kv": True},
            )
            idle_health = http_get_json(f"{base_url}/health")
            self.assertEqual(idle_health["status"], "ok")
            self.assertEqual(idle_health["non_empty_kv_slots"], 1)

            in_forward_ev = threading.Event()
            release_forward_ev = threading.Event()
            orig_handler = daemon._handler_fn

            def _slow_locked_handler(eng: Any, req: dict[str, Any]) -> dict[str, Any]:
                if req.get("kv_slot") == "slow_prefill_slot":
                    in_forward_ev.set()
                    release_forward_ev.wait(timeout=5.0)
                return orig_handler(eng, req)

            daemon._handler_fn = _slow_locked_handler
            try:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    slow_fut = pool.submit(
                        http_post_json,
                        daemon.url,
                        {
                            "op": "prefill",
                            "kv_slot": "slow_prefill_slot",
                            "bank": "Base",
                            "token_batches": [p_ids],
                            "reset_kv": True,
                        },
                    )
                    self.assertTrue(in_forward_ev.wait(timeout=5.0))
                    self.assertTrue(daemon.lock.locked())
                    daemon.draining = True

                    with httpx.Client(base_url=base_url, timeout=2.0) as client:
                        t0 = time.monotonic()
                        hb_resp = client.post("/lease/heartbeat")
                        hb_elapsed = time.monotonic() - t0

                        t1 = time.monotonic()
                        health_resp = client.get("/health")
                        health_elapsed = time.monotonic() - t1

                    self.assertEqual(hb_resp.status_code, 200)
                    self.assertLess(hb_elapsed, 0.2)
                    hb_json = hb_resp.json()
                    self.assertEqual(hb_json["status"], "ok")
                    self.assertFalse(hb_json["draining"])
                    self.assertEqual(hb_json["non_empty_kv_slots"], 1)

                    self.assertEqual(health_resp.status_code, 200)
                    self.assertLess(health_elapsed, 0.2)
                    h_json = health_resp.json()
                    self.assertEqual(h_json["status"], "ok")
                    self.assertEqual(h_json["non_empty_kv_slots"], 1)
                    self.assertGreaterEqual(h_json["inflight_requests"], 1)

                    release_forward_ev.set()
                    slow_out = slow_fut.result(timeout=10.0)
                    self.assertEqual(slow_out["status"], "prefilled")

                after_health = http_get_json(f"{base_url}/v1/health")
                after_hb = http_post_json(f"{base_url}/v1/lease/heartbeat", {})
                self.assertEqual(after_health["non_empty_kv_slots"], 2)
                self.assertEqual(after_hb["non_empty_kv_slots"], 2)
            finally:
                release_forward_ev.set()
                daemon._handler_fn = orig_handler
        finally:
            daemon.close()

    def test_tml_native_tools_multiblock_five_outcome_bank_routing_and_guided_replay_parity(self) -> None:
        """Blinded Brick C: Verify `wire_profile = "tml-native-tools"` across all 5 outcomes
        (`'bash' -> 'bash'`, `'read' -> 'read'`, `'edit' -> 'edit'`, `'grep' -> 'rg'`, and
        `<|content_text|>`-only `0`-tool `-> 'respond'`), multi-block `<|content_text|>` preamble +
        tool invoke bank routing across distinct physical sidecar banks, and `GuidedReplay` parity."""
        from inkling_worker.engine import (
            TOK_CONTENT_THINKING,
            TOK_INVOKE_TOOL_JSON,
            TOK_MESSAGE_MODEL,
            TOK_MODEL_END_SAMPLING,
            tokenize_tml_v0_wire_text,
        )

        # Mount distinct non-zero sidecar overlays for role, orient, and all 5 payload banks so
        # bank misrouting shows up both in span metadata AND in physical KV / `last_logits` parity.
        bank_names = (
            "ExoRole:implementer",
            "OrientTrunk",
            "ExoPayload:bash",
            "ExoPayload:read",
            "ExoPayload:edit",
            "ExoPayload:rg",
            "ExoPayload:respond",
        )
        cart_banks: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for idx, b_name in enumerate(bank_names):
            sign = 1.0 if (idx % 2 == 0) else -1.0
            scale = 0.14 + 0.03 * idx
            gate_row = [sign * scale if (j + idx) % 3 != 0 else -sign * scale for j in range(64)]
            site_key = "12@1" if b_name == "OrientTrunk" else "17@2"
            cart_banks[b_name] = {
                site_key: [
                    {
                        "slot_lo": 32 + idx,
                        "slot_hi": 33 + idx,
                        "w_gate": [gate_row],
                        "w_up": [[0.20 + 0.02 * idx] * 64],
                        "w_down": [[0.11 + 0.01 * idx] for _ in range(64)],
                    }
                ]
            }
        cart = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 32,
            "widened_slots": len(bank_names),
            "banks": cart_banks,
        }
        _, _, engine = fresh_mini_engine(cartridge_bundle=cart)
        engine.allow_unpatched_exo_isa = False
        encode = engine.plain_codec.encode_plain

        prefix = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *encode("inspect and fix repo"), TOK_END_MESSAGE]
        branches = [
            {
                "channel": ch,
                "payload_bank": f"ExoPayload:{ch}",
                "payload_grammar": "Unconstrained",
                "max_payload_tokens": 96,
                "plan_gear_shift": None,
            }
            for ch in ("bash", "read", "edit", "rg", "respond")
        ]
        expected_coda_channels = {"bash", "read", "edit", "rg", "respond"}

        outcomes: list[tuple[str | None, str, str]] = [
            ("bash", "bash", '{"name":"bash","args":{"command":"cd /repo && pytest -q"}}'),
            ("read", "read", '{"name":"read","args":{"path":"src/lib.rs","start_line":1,"end_line":40}}'),
            ("edit", "edit", '{"name":"edit","args":{"path":"src/lib.rs","old_string":"a","new_string":"b"}}'),
            ("grep", "rg", '{"name":"grep","args":{"pattern":"ExoWireProfile","path":"crates"}}'),
            (None, "respond", "All tests pass cleanly."),
        ]

        # 1. Multi-block generation (`<|content_thinking|>` + `<|content_text|>` preamble + tool invoke)
        #    for all 4 tools (`bash`, `read`, `edit`, `grep -> rg`), verifying stock unpatched Exo ISA bypass,
        #    default `min_p == 0.0`, preamble `ExoPayload:respond` -> tool `ExoPayload:<ch>` bank routing,
        #    and full wire tokenization parity.
        for hdr_name, expected_channel, payload_text in outcomes:
            if hdr_name is None:
                continue
            slot_multi = f"multi_{expected_channel}"
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": slot_multi, "bank": "Base", "token_batches": [prefix], "reset_kv": True},
            )
            cot_text = f"```python\n# unclosed fence allowed before {hdr_name}\n"
            preamble_text = f"Status before {hdr_name}."
            cot_ids = encode(cot_text)
            preamble_ids = encode(preamble_text)
            hdr_ids = encode(hdr_name)
            payload_ids = encode(payload_text)

            multi_draws = [
                *cot_ids,
                TOK_END_MESSAGE,
                TOK_CONTENT_TEXT,
                *preamble_ids,
                TOK_END_MESSAGE,
                TOK_MESSAGE_MODEL,
                *hdr_ids,
                TOK_INVOKE_TOOL_JSON,
                *payload_ids,
                TOK_END_MESSAGE,
                TOK_MODEL_END_SAMPLING,
            ]
            observed_min_ps: list[float | None] = []

            def _choose_multi(
                logits: torch.Tensor,
                *,
                _draws: list[int] = multi_draws,
                _mps: list[float | None] = observed_min_ps,
                min_p: float | None = None,
                **_: Any,
            ) -> int:
                _mps.append(min_p)
                picked = _draws.pop(0)
                self.assertTrue(bool(torch.isfinite(logits[picked]).item()), f"token {picked} was masked out")
                return picked

            with (
                mock.patch("inkling_worker.engine._tokenizer_has_unpatched_exo_isa", return_value=True),
                mock.patch.object(engine, "_sample_from_logits", side_effect=_choose_multi),
            ):
                out_multi = handle_inkling_worker_request(
                    engine,
                    {
                        "op": "generate_span",
                        "kv_slot": slot_multi,
                        "wire_profile": "tml-native-tools",
                        "role_stance_bank": "ExoRole:implementer",
                        "orient_bank": "OrientTrunk",
                        "effort": "0.99",
                        "branches": branches,
                        "capture_anchor_kinds": ["cot_end_handoff", "command_head", "subcommand_head"],
                    },
                )

            self.assertEqual(multi_draws, [])
            self.assertTrue(all(mp == 0.0 for mp in observed_min_ps))
            self.assertEqual(out_multi["status"], "generated_span")
            self.assertEqual(out_multi["channel"], expected_channel)
            self.assertEqual(out_multi["orient_thinking_md"], cot_text)
            self.assertEqual(out_multi["raw_payload"], payload_text)
            self.assertFalse(out_multi["payload_truncated"])
            self.assertEqual(set(out_multi["opcode_logits_13"].keys()), expected_coda_channels)
            self.assertEqual(out_multi["anchor_emitted_token_ids"]["cot_end_handoff"], TOK_CONTENT_TEXT)
            if expected_channel == "bash":
                self.assertIn("command_head", out_multi["captured_anchor_kinds"])
                self.assertIn("subcommand_head", out_multi["captured_anchor_kinds"])

            mode_spans = [sp for sp in out_multi["spans"] if sp["phase"] == "ModeLabel"]
            self.assertEqual(len(mode_spans), 2)
            self.assertEqual(mode_spans[0]["token_ids"], [TOK_CONTENT_TEXT])
            self.assertEqual(mode_spans[0]["consumer_bank"], "OrientTrunk")
            self.assertEqual(mode_spans[1]["token_ids"], [TOK_MESSAGE_MODEL, *hdr_ids, TOK_INVOKE_TOOL_JSON])
            self.assertEqual(mode_spans[1]["consumer_bank"], "OrientTrunk")

            payload_spans = [sp for sp in out_multi["spans"] if sp["phase"] == "PayloadBody"]
            producer_banks = [sp["producer_bank"] for sp in payload_spans]
            self.assertIn("ExoPayload:respond", producer_banks)
            self.assertIn(f"ExoPayload:{expected_channel}", producer_banks)
            self.assertEqual(payload_spans[-1]["producer_bank"], f"ExoPayload:{expected_channel}")
            self.assertEqual(payload_spans[-1]["consumer_bank"], "Base")

            flat_tids = [t for sp in out_multi["spans"] for t in sp["token_ids"]]
            flat_banks = [sp["consumer_bank"] for sp in out_multi["spans"] for _ in sp["token_ids"]]
            slot_st = engine._kv_slots[slot_multi]
            self.assertEqual(slot_st.session_token_ids[len(prefix) :], flat_tids)
            self.assertEqual(slot_st.session_token_banks[len(prefix) :], flat_banks)
            full_wire = "".join(sp["text"] for sp in out_multi["spans"])
            self.assertEqual(tokenize_tml_v0_wire_text(full_wire, engine.plain_codec), flat_tids)

        # 2. Single-block generation vs `GuidedReplay` parity across ALL 5 outcomes
        #    (`bash -> bash`, `read -> read`, `edit -> edit`, `grep -> rg`, `<|content_text|> -> respond`).
        for hdr_name, expected_channel, payload_text in outcomes:
            slot_live = f"live_{expected_channel}"
            slot_guided = f"guided_{expected_channel}"
            for sid in (slot_live, slot_guided):
                handle_inkling_worker_request(
                    engine,
                    {"op": "prefill", "kv_slot": sid, "bank": "Base", "token_batches": [prefix], "reset_kv": True},
                )

            cot_text = f"Deliberating for {expected_channel} outcome."
            cot_ids = encode(cot_text)
            payload_ids = encode(payload_text)
            if hdr_name is None:
                coda_open_ids = [TOK_CONTENT_TEXT]
            else:
                coda_open_ids = [*encode(hdr_name), TOK_INVOKE_TOOL_JSON]

            live_draws = [
                *cot_ids,
                TOK_END_MESSAGE,
                *coda_open_ids,
                *payload_ids,
                TOK_END_MESSAGE,
                TOK_MODEL_END_SAMPLING,
            ]

            with mock.patch.object(
                engine,
                "_sample_from_logits",
                side_effect=lambda logits, _d=live_draws, **kw: _d.pop(0),
            ):
                out_live = handle_inkling_worker_request(
                    engine,
                    {
                        "op": "generate_span",
                        "kv_slot": slot_live,
                        "wire_profile": "tml-native-tools",
                        "role_stance_bank": "ExoRole:implementer",
                        "orient_bank": "OrientTrunk",
                        "effort": "0.99",
                        "branches": branches,
                        "capture_anchor_kinds": ["cot_end_handoff", "command_head", "subcommand_head"],
                    },
                )
            self.assertEqual(live_draws, [])
            self.assertEqual(out_live["channel"], expected_channel)
            self.assertEqual(out_live["raw_payload"], payload_text)
            self.assertEqual(out_live["orient_thinking_md"], cot_text)
            self.assertEqual(set(out_live["opcode_logits_13"].keys()), expected_coda_channels)

            # Verify live bank routing for this outcome:
            live_spans = out_live["spans"]
            self.assertEqual(live_spans[0]["phase"], "TurnOpenPrefill")
            self.assertEqual(live_spans[0]["consumer_bank"], "ExoRole:implementer")
            think_spans = [sp for sp in live_spans if sp["phase"] == "ThinkingBody"]
            self.assertTrue(all(sp["consumer_bank"] == "ExoRole:implementer" for sp in think_spans))
            mode_spans_1 = [sp for sp in live_spans if sp["phase"] == "ModeLabel"]
            self.assertEqual(len(mode_spans_1), 1)
            self.assertEqual(mode_spans_1[0]["token_ids"], coda_open_ids)
            self.assertEqual(mode_spans_1[0]["consumer_bank"], "OrientTrunk")
            p_spans_1 = [sp for sp in live_spans if sp["phase"] == "PayloadBody"]
            self.assertTrue(all(sp["producer_bank"] == f"ExoPayload:{expected_channel}" for sp in p_spans_1))
            self.assertEqual(p_spans_1[0]["consumer_bank"], f"ExoPayload:{expected_channel}")
            self.assertEqual(p_spans_1[-1]["consumer_bank"], "Base")

            # Now run `GuidedReplay` on `slot_guided` with identical turn spec and verify parity!
            out_guided = handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_span",
                    "kv_slot": slot_guided,
                    "wire_profile": "tml-native-tools",
                    "role_stance_bank": "ExoRole:implementer",
                    "orient_bank": "OrientTrunk",
                    "effort": "0.99",
                    "branches": branches,
                    "capture_anchor_kinds": ["cot_end_handoff", "command_head", "subcommand_head"],
                    "turn_actuation": {
                        "mode": "guided_replay",
                        "channel": expected_channel,
                        "orient_thinking_md": cot_text,
                        "raw_payload": payload_text,
                    },
                },
            )
            self.assertEqual(out_guided["status"], "generated_span")
            self.assertEqual(out_guided["turn_origin"], "guided_replay")
            self.assertEqual(out_guided["channel"], expected_channel)
            self.assertEqual(out_guided["orient_thinking_md"], cot_text)
            self.assertEqual(out_guided["raw_payload"], payload_text)
            self.assertEqual(out_guided["seq_len_after"], out_live["seq_len_after"])
            self.assertEqual(out_guided["captured_anchor_kinds"], out_live["captured_anchor_kinds"])
            self.assertEqual(out_guided["anchor_emitted_token_ids"], out_live["anchor_emitted_token_ids"])
            self.assertEqual(out_guided["anchor_token_indices"], out_live["anchor_token_indices"])
            self.assertEqual(set(out_guided["opcode_logits_13"].keys()), expected_coda_channels)

            guided_modes = [sp for sp in out_guided["spans"] if sp["phase"] == "ModeLabel"]
            self.assertEqual(len(guided_modes), 1)
            self.assertEqual(guided_modes[0]["token_ids"], coda_open_ids)
            self.assertEqual(guided_modes[0]["consumer_bank"], "OrientTrunk")

            st_live = engine._kv_slots[slot_live]
            st_guided = engine._kv_slots[slot_guided]
            self.assertEqual(st_guided.session_token_ids, st_live.session_token_ids)
            self.assertEqual(st_guided.session_token_banks, st_live.session_token_banks)
            kv_diff, conv_diff = max_cache_and_conv_diff(st_live.cache, st_guided.cache)
            logit_diff = float((st_live.last_logits - st_guided.last_logits).abs().max().item())
            self.assertLess(kv_diff, 1e-5, f"KV mismatch on {expected_channel}: {kv_diff}")
            self.assertLess(conv_diff, 1e-5, f"ShortConv mismatch on {expected_channel}: {conv_diff}")
            self.assertLess(logit_diff, 1e-5, f"Logit mismatch on {expected_channel}: {logit_diff}")


if __name__ == "__main__":
    unittest.main()
