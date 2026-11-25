#!/usr/bin/env python3
"""`ContinuousStepBatcher`, zero-`repeat_interleave` `O(1)`-chunked `L23` clause mass (`T=2048`),
interleaved `512`-token chunked `prefill` || `generate_span`, `InklingHttpDaemon` `:18880` JSON-RPC,
`/blobs` CAS, `Idempotency-Key`, `/cancel`, `/lab/*` `409`/`413` & `W_0` restore, and idle watchdog."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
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
    handle_inkling_worker_request,
)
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
                    "max_orient_thinking_tokens": 4,
                    "strip_completed_thinking_from_kv": True,
                    "sampling": {"temperature": 1.0, "min_p": 0.02, "seed": 303},
                    "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark}, "max_payload_tokens": 20}],
                },
            ]

        seq_outs = [{k: v for k, v in handle_inkling_worker_request(engine, {"op": "generate_span", **sp}).items() if k != "status"} for sp in _specs("seq")]
        bat_outs = handle_inkling_worker_request(engine, {"op": "generate_span_batch", "specs": _specs("bat")})["outputs"]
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

    def test_http_daemon_18880_jsonrpc_batching_413_cas_idempotency_and_cancel(self) -> None:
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
                jrpc_meta = http_post_json(daemon.url, {"jsonrpc": "2.0", "id": 1, "method": "runtime_metadata", "params": {}})
                self.assertEqual(jrpc_meta["result"]["status"], "runtime_metadata")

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

                    # Alpha #4: While `_lab_active` is True, `/rpc` worker admission MUST reject with 409 / -32009!
                    self.assertTrue(daemon.try_acquire_lab_exclusive())
                    try:
                        r_409 = client.post("/rpc", json={"op": "runtime_metadata"})
                        self.assertEqual(r_409.status_code, 409)
                        r_jrpc_busy = client.post("/rpc", json={"jsonrpc": "2.0", "id": 5, "method": "generate_span", "params": {"branches": []}})
                        self.assertEqual(r_jrpc_busy.json()["error"]["code"], -32009)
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
                                "tasks_or_prompts": {"kind": "prompts", "prompts": [{"item_id": "p1", "habitat": "Python", "prompt_wire": "x = 1", "max_new_tokens": 2}]},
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
                    http_post_json(str(banner["url"]), {"jsonrpc": "2.0", "id": 9, "method": "runtime_metadata"})["result"]["status"],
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


if __name__ == "__main__":
    unittest.main()
