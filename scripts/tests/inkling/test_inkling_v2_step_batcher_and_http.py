#!/usr/bin/env python3
"""Station V2 Oracles (`D4`): Subblock-Split `ContinuousStepBatcher` (`[B=3, 1, D]`) `< 5e-6` `fp32`
and `< 5e-4` `bf16` parity vs sequential `generate_span` across ragged prefix lengths & mixed
workhorse + gear-shift branches, plus `:18880` resident HTTP JSON-RPC 2.0 + `/rpc` round-trip."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import errno
import http.client
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request

import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_worker import (  # noqa: E402
    InklingHttpDaemon,
    LiveInkling2LoopEngine,
    handle_inkling_worker_request,
)
from inkling_worker.batching.http_daemon import (  # noqa: E402
    DEFAULT_INKLING_HTTP_PORT,
    MAX_HTTP_BODY_BYTES,
)
from inkling_worker.engine import (  # noqa: E402
    TOK_CONTENT_TEXT,
    TOK_END_MESSAGE,
    TOK_MESSAGE_USER,
)
from inkling_worker.self_test import (  # noqa: E402
    build_miniature_inkling_components,
    save_miniature_inkling_checkpoint,
)


def _max_cache_and_conv_diff(cache_a: object, cache_b: object) -> tuple[float, float]:
    max_kv = 0.0
    max_conv = 0.0
    layers_a = getattr(cache_a, "layers")
    layers_b = getattr(cache_b, "layers")
    assert len(layers_a) == len(layers_b) == 48
    for idx in range(48):
        la = layers_a[idx]
        lb = layers_b[idx]
        assert bool(la.is_initialized) == bool(lb.is_initialized)
        if getattr(la, "is_sliding", False):
            assert int(la.cumulative_length) == int(lb.cumulative_length)
        if la.is_initialized and la.keys is not None:
            max_kv = max(max_kv, float((la.keys.float() - lb.keys.float()).abs().max().item()))
            max_kv = max(max_kv, float((la.values.float() - lb.values.float()).abs().max().item()))
        for s_idx in range(4):
            ca = la.conv_states.get(s_idx)
            cb = lb.conv_states.get(s_idx)
            if ca is None and cb is None:
                continue
            assert ca is not None and cb is not None
            max_conv = max(max_conv, float((ca.float() - cb.float()).abs().max().item()))
    return max_kv, max_conv


def _http_post_json(url: str, payload: object) -> object:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get_json(url: str) -> object:
    with urllib.request.urlopen(url, timeout=15.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


class InklingV2StepBatcherAndHttpDaemonTests(unittest.TestCase):
    def test_d4_continuous_step_batcher_b3_fp32_parity_across_workhorse_and_gear_shift(self) -> None:
        """Prove `generate_span_batch` (`[B=3, 1, D]`) achieves `< 5e-6` `fp32` logit & KV parity
        against sequential single-slot `generate_span` across ragged SWA/Global lengths and mixed
        workhorse + `crop_tip_exact(2)` gear-shift + stochastic branches (`SHELF.md §2.4`)."""
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        alt_pos = [0.35 if j % 2 == 0 else -0.35 for j in range(64)]
        alt_neg = [-x for x in alt_pos]
        cart_bundle = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 32,
            "widened_slots": 8,
            "banks": {
                "ExoRole:coordinator": {
                    "11": [
                        {
                            "slot_lo": 32,
                            "slot_hi": 34,
                            "pass_scale": [1.0, 1.0, 0.0],
                            "w_gate": [alt_pos, alt_neg],
                            "w_up": [[0.3] * 64, [0.3] * 64],
                            "w_down": [[0.15, 0.15] for _ in range(64)],
                        }
                    ]
                },
                "ExoRole:implementer": {
                    "14": [
                        {
                            "slot_lo": 34,
                            "slot_hi": 36,
                            "pass_scale": [1.0, 1.0, 1.0],
                            "w_gate": [alt_pos, alt_neg],
                            "w_up": [[0.3] * 64, [0.3] * 64],
                            "w_down": [[-0.12, -0.12] for _ in range(64)],
                        }
                    ]
                },
                "OrientTrunk": {
                    "12@1": [
                        {
                            "slot_lo": 32,
                            "slot_hi": 34,
                            "pass_scale": [0.0, 1.0, 1.0],
                            "w_gate": [alt_pos, alt_neg],
                            "w_up": [[0.25] * 64, [0.25] * 64],
                            "w_down": [[0.12, 0.12] for _ in range(64)],
                        }
                    ]
                },
                "ExoPlan:fork": {
                    "17@2": [
                        {
                            "slot_lo": 34,
                            "slot_hi": 36,
                            "w_gate": [alt_pos, alt_neg],
                            "w_up": [[0.22] * 64, [0.22] * 64],
                            "w_down": [[0.10, 0.10] for _ in range(64)],
                        }
                    ]
                },
                "ExoPayload:fork": {
                    "17@2": [
                        {
                            "slot_lo": 36,
                            "slot_hi": 38,
                            "w_gate": [alt_pos, alt_neg],
                            "w_up": [[0.20] * 64, [0.20] * 64],
                            "w_down": [[0.08, 0.08] for _ in range(64)],
                        }
                    ]
                },
                "ExoPayload:rg": {
                    "17@2": [
                        {
                            "slot_lo": 38,
                            "slot_hi": 40,
                            "w_gate": [alt_pos, alt_neg],
                            "w_up": [[0.28] * 64, [0.28] * 64],
                            "w_down": [[0.11, 0.11] for _ in range(64)],
                        }
                    ]
                },
            },
        }
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, cartridge_bundle=cart_bundle, use_compile=False
        )

        # Ragged prefix lengths: 5 (< SWA=8), 11 (> SWA=8), 18 (> 2 * SWA=8):
        ragged_prefixes = [
            [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, TOK_END_MESSAGE],
            [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *range(45, 53), TOK_END_MESSAGE],
            [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *range(60, 75), TOK_END_MESSAGE],
        ]
        for idx, p_ids in enumerate(ragged_prefixes):
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": f"seq_{idx}", "bank": "Base", "token_batches": [p_ids], "reset_kv": True},
            )
            handle_inkling_worker_request(
                engine,
                {"op": "clone_kv_slot", "src_kv_slot": f"seq_{idx}", "dst_kv_slot": f"bat_{idx}"},
            )

        rg_lark = r'start: "{\"pat\":\"" ("ab" | "cd") "\"}"'
        fork_lark = r'start: "{\"tasks\":[\"" ("t1" | "t2") "\"]}"'
        edit_lark = r'start: "{\"f\":\"x.py\"}"'

        def _make_specs(prefix: str) -> list[dict[str, object]]:
            return [
                # Branch 0: Workhorse fast-path (`plan_gear_shift = None`) + `clause_token_spans`:
                {
                    "kv_slot": f"{prefix}_0",
                    "role_stance_bank": "ExoRole:implementer",
                    "orient_bank": "OrientTrunk",
                    "max_orient_thinking_tokens": 4,
                    "strip_completed_thinking_from_kv": False,
                    "clause_token_spans": [[0, 4]],
                    "capture_sites": ["12@1", "17@2"],
                    "sampling": {"temperature": 1.0, "min_p": 0.02, "seed": 101},
                    "branches": [
                        {
                            "channel": "rg",
                            "plan_gear_shift": None,
                            "payload_bank": "ExoPayload:rg",
                            "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                            "max_payload_tokens": 24,
                        }
                    ],
                },
                # Branch 1: Intra-CoT Gear-Shift (`crop_tip_exact(2)` + `ExoPlan:fork` + `prefill_hud_text`):
                {
                    "kv_slot": f"{prefix}_1",
                    "role_stance_bank": "ExoRole:coordinator",
                    "orient_bank": "OrientTrunk",
                    "max_orient_thinking_tokens": 3,
                    "strip_completed_thinking_from_kv": False,
                    "sampling": {"temperature": 1.0, "min_p": 0.02, "seed": 202},
                    "branches": [
                        {
                            "channel": "fork",
                            "plan_gear_shift": {
                                "plan_bank": "ExoPlan:fork",
                                "section_header_markdown": "\n\n## Fork Plan\n",
                                "max_plan_tokens": 3,
                                "arm_visit41_deflator": True,
                            },
                            "payload_bank": "ExoPayload:fork",
                            "prefill_hud_text": '{"tasks":["',
                            "payload_grammar": {"kind": "lark_grammar", "spec": fork_lark},
                            "max_payload_tokens": 24,
                        }
                    ],
                },
                # Branch 2: Multi-channel router fork + `strip_completed_thinking_from_kv = True`:
                {
                    "kv_slot": f"{prefix}_2",
                    "role_stance_bank": "ExoRole:implementer",
                    "orient_bank": "OrientTrunk",
                    "max_orient_thinking_tokens": 5,
                    "strip_completed_thinking_from_kv": True,
                    "sampling": {"temperature": 1.0, "min_p": 0.02, "seed": 303},
                    "branches": [
                        {
                            "channel": "rg",
                            "plan_gear_shift": None,
                            "payload_bank": "ExoPayload:rg",
                            "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                            "max_payload_tokens": 24,
                        },
                        {
                            "channel": "edit",
                            "plan_gear_shift": None,
                            "payload_bank": "Base",
                            "payload_grammar": {"kind": "lark_grammar", "spec": edit_lark},
                            "max_payload_tokens": 24,
                        },
                    ],
                },
            ]

        seq_specs = _make_specs("seq")
        seq_outputs = []
        for sp in seq_specs:
            r = handle_inkling_worker_request(engine, {"op": "generate_span", **sp})
            self.assertEqual(r["status"], "generated_span")
            r_clean = {k: v for k, v in r.items() if k != "status"}
            seq_outputs.append(r_clean)

        bat_specs = _make_specs("bat")
        bat_resp = handle_inkling_worker_request(
            engine,
            {"op": "generate_span_batch", "specs": bat_specs},
        )
        self.assertEqual(bat_resp["status"], "generated_span_batch")
        bat_outputs = bat_resp["outputs"]
        self.assertEqual(len(bat_outputs), 3)

        for idx in range(3):
            s_out = seq_outputs[idx]
            b_out = bat_outputs[idx]
            self.assertEqual(s_out["channel"], b_out["channel"])
            self.assertEqual(s_out["orient_thinking_md"], b_out["orient_thinking_md"])
            self.assertEqual(s_out.get("plan_section_md"), b_out.get("plan_section_md"))
            self.assertEqual(s_out["raw_payload"], b_out["raw_payload"])
            self.assertEqual(s_out["spans"], b_out["spans"])
            self.assertEqual(s_out["seq_len_after"], b_out["seq_len_after"])
            if "l23_clause_attn_mass" in s_out:
                self.assertAlmostEqual(
                    s_out["l23_clause_attn_mass"][0],
                    b_out["l23_clause_attn_mass"][0],
                    places=5,
                )

            logit_diff = float(
                (
                    engine._kv_slots[f"seq_{idx}"].last_logits
                    - engine._kv_slots[f"bat_{idx}"].last_logits
                )
                .abs()
                .max()
                .item()
            )
            kv_diff, conv_diff = _max_cache_and_conv_diff(
                engine._kv_slots[f"seq_{idx}"].cache,
                engine._kv_slots[f"bat_{idx}"].cache,
            )
            self.assertLess(logit_diff, 5e-6, f"slot {idx} fp32 logit_diff={logit_diff}")
            self.assertLess(kv_diff, 5e-6, f"slot {idx} fp32 kv_diff={kv_diff}")
            self.assertLess(conv_diff, 5e-6, f"slot {idx} fp32 conv_diff={conv_diff}")

        # Duplicate `kv_slot` in `generate_span_batch` must fail closed:
        with self.assertRaises(ValueError):
            handle_inkling_worker_request(
                engine,
                {"op": "generate_span_batch", "specs": [bat_specs[0], bat_specs[0]]},
            )

    def test_d4_continuous_step_batcher_b3_bf16_parity_under_5e4(self) -> None:
        """Prove `ContinuousStepBatcher` `[B=3, 1, D]` `bfloat16` logit & KV parity `< 5e-4`."""
        base_model, hf_tok, ll_tok = build_miniature_inkling_components()
        bf16_model = copy.deepcopy(base_model).to(dtype=torch.bfloat16).eval()
        # Honor HF `Inkling2LoopPreTrainedModel._keep_in_fp32_modules_strict` as in `from_pretrained(dtype=bf16)`:
        fp32_patterns = tuple(getattr(type(bf16_model), "_keep_in_fp32_modules_strict", ()) or ())
        for name, param in bf16_model.named_parameters():
            if any(pat in name for pat in fp32_patterns):
                param.data = param.data.to(dtype=torch.float32)
        for name, buf in bf16_model.named_buffers():
            if any(pat in name for pat in fp32_patterns) and buf.is_floating_point():
                buf.data = buf.data.to(dtype=torch.float32)
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            bf16_model, hf_tok, ll_tokenizer=ll_tok, use_compile=False
        )

        prefixes = [
            [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, TOK_END_MESSAGE],
            [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *range(45, 54), TOK_END_MESSAGE],
            [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *range(60, 72), TOK_END_MESSAGE],
        ]
        for idx, p_ids in enumerate(prefixes):
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": f"bf_seq_{idx}", "bank": "Base", "token_batches": [p_ids], "reset_kv": True},
            )
            handle_inkling_worker_request(
                engine,
                {"op": "clone_kv_slot", "src_kv_slot": f"bf_seq_{idx}", "dst_kv_slot": f"bf_bat_{idx}"},
            )

        rg_lark = r'start: "{\"q\":\"ok\"}"'

        def _bf16_spec(slot_name: str) -> dict[str, object]:
            return {
                "kv_slot": slot_name,
                "role_stance_bank": "Base",
                "orient_bank": "OrientTrunk",
                "open_thinking_envelope": True,
                "max_orient_thinking_tokens": 3,
                "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 19},
                "branches": [
                    {
                        "channel": "rg",
                        "plan_gear_shift": None,
                        "payload_bank": "ExoPayload:rg",
                        "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                        "max_payload_tokens": 16,
                    }
                ],
            }

        for idx in range(3):
            handle_inkling_worker_request(engine, {"op": "generate_span", **_bf16_spec(f"bf_seq_{idx}")})

        handle_inkling_worker_request(
            engine,
            {"op": "generate_span_batch", "specs": [_bf16_spec(f"bf_bat_{idx}") for idx in range(3)]},
        )

        for idx in range(3):
            logit_diff = float(
                (
                    engine._kv_slots[f"bf_seq_{idx}"].last_logits
                    - engine._kv_slots[f"bf_bat_{idx}"].last_logits
                )
                .abs()
                .max()
                .item()
            )
            kv_diff, conv_diff = _max_cache_and_conv_diff(
                engine._kv_slots[f"bf_seq_{idx}"].cache,
                engine._kv_slots[f"bf_bat_{idx}"].cache,
            )
            self.assertLess(logit_diff, 5e-4, f"slot {idx} bf16 logit_diff={logit_diff}")
            self.assertLess(kv_diff, 5e-4, f"slot {idx} bf16 kv_diff={kv_diff}")
            self.assertLess(conv_diff, 5e-4, f"slot {idx} bf16 conv_diff={conv_diff}")

    def test_d4_resident_http_daemon_18880_jsonrpc_and_cli_subprocess_roundtrip(self) -> None:
        """Verify `:18880` resident loopback HTTP JSON-RPC 2.0 + `/rpc` POST endpoint and `--http-port` CLI."""
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, use_compile=False
        )

        try:
            daemon = InklingHttpDaemon(engine, host="127.0.0.1", port=DEFAULT_INKLING_HTTP_PORT)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            daemon = InklingHttpDaemon(engine, host="127.0.0.1", port=0)

        daemon.start_background()
        try:
            health = _http_get_json(f"http://127.0.0.1:{daemon.port}/health")
            assert isinstance(health, dict)
            self.assertEqual(health["status"], "ok")

            # 1. JSON-RPC 2.0 `runtime_metadata`:
            jrpc_meta = _http_post_json(
                daemon.url,
                {"jsonrpc": "2.0", "id": 1, "method": "runtime_metadata", "params": {}},
            )
            assert isinstance(jrpc_meta, dict)
            self.assertEqual(jrpc_meta["jsonrpc"], "2.0")
            self.assertEqual(jrpc_meta["id"], 1)
            self.assertEqual(jrpc_meta["result"]["status"], "runtime_metadata")

            # 2. Direct `/rpc` `{op: ...}` prefill + `clone_kv_slot` + JSON-RPC `generate_span_batch`:
            p_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 45, 46, TOK_END_MESSAGE]
            pre = _http_post_json(
                daemon.url,
                {"op": "prefill", "kv_slot": "http_s0", "bank": "Base", "token_batches": [p_ids], "reset_kv": True},
            )
            assert isinstance(pre, dict)
            self.assertEqual(pre["status"], "prefilled")

            cl = _http_post_json(
                daemon.url,
                {"op": "clone_kv_slot", "src_kv_slot": "http_s0", "dst_kv_slot": "http_s1"},
            )
            assert isinstance(cl, dict)
            self.assertEqual(cl["status"], "kv_slot_cloned")
            self.assertFalse(cl["reprefilled"])

            rg_lark = r'start: "{\"k\":\"v\"}"'
            batch_rpc = _http_post_json(
                daemon.url,
                {
                    "jsonrpc": "2.0",
                    "id": "batch-42",
                    "method": "generate_span_batch",
                    "params": {
                        "specs": [
                            {
                                "kv_slot": "http_s0",
                                "max_orient_thinking_tokens": 2,
                                "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 3},
                                "branches": [
                                    {
                                        "channel": "rg",
                                        "plan_gear_shift": None,
                                        "payload_bank": "Base",
                                        "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                                        "max_payload_tokens": 16,
                                    }
                                ],
                            },
                            {
                                "kv_slot": "http_s1",
                                "max_orient_thinking_tokens": 2,
                                "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 4},
                                "branches": [
                                    {
                                        "channel": "rg",
                                        "plan_gear_shift": None,
                                        "payload_bank": "Base",
                                        "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                                        "max_payload_tokens": 16,
                                    }
                                ],
                            },
                        ]
                    },
                },
            )
            assert isinstance(batch_rpc, dict)
            self.assertEqual(batch_rpc["id"], "batch-42")
            self.assertEqual(batch_rpc["result"]["status"], "generated_span_batch")
            self.assertEqual(len(batch_rpc["result"]["outputs"]), 2)
            self.assertEqual(batch_rpc["result"]["outputs"][0]["raw_payload"], '{"k":"v"}')
            self.assertEqual(batch_rpc["result"]["outputs"][1]["raw_payload"], '{"k":"v"}')
        finally:
            daemon.close()

        # 3. Live CLI subprocess `--http-port 0` round-trip and clean `SIGTERM` shutdown:
        worker_script = SCRIPTS_DIR / "portia_inkling_stdio_worker.py"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SCRIPTS_DIR) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["OMP_NUM_THREADS"] = "2"

        with tempfile.TemporaryDirectory() as tmp_str:
            ckpt_dir = save_miniature_inkling_checkpoint(Path(tmp_str) / "mini_http_ckpt")
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(worker_script),
                    "--model-path",
                    str(ckpt_dir),
                    "--device",
                    "cpu",
                    "--http-port",
                    "0",
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            try:
                assert proc.stderr is not None
                banner_line = proc.stderr.readline().strip()
                self.assertTrue(banner_line, "Expected http_daemon_listening JSON banner on stderr")
                banner = json.loads(banner_line)
                self.assertEqual(banner["status"], "http_daemon_listening")
                sub_url = str(banner["url"])

                meta_resp = _http_post_json(
                    sub_url,
                    {"jsonrpc": "2.0", "id": 9, "method": "runtime_metadata"},
                )
                assert isinstance(meta_resp, dict)
                self.assertEqual(meta_resp["result"]["status"], "runtime_metadata")
            finally:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=15)
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()
            self.assertEqual(proc.returncode, 0)

    def test_http_daemon_cross_episode_continuous_batching_3_threads_and_16mib_cap(self) -> None:
        """Prove 3 concurrent `POST /rpc` `generate_span` threads co-batch (`max_observed_batch_size >= 2`)
        with exact output/KV parity, interleaved RPC safety, and HTTP 413 on `> 16 MiB` bodies."""
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, use_compile=False
        )

        prefixes = [
            [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, 43, TOK_END_MESSAGE],
            [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *range(48, 57), TOK_END_MESSAGE],
            [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *range(62, 74), TOK_END_MESSAGE],
        ]
        for idx, p_ids in enumerate(prefixes):
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": f"http_seq_{idx}", "bank": "Base", "token_batches": [p_ids], "reset_kv": True},
            )
            handle_inkling_worker_request(
                engine,
                {"op": "clone_kv_slot", "src_kv_slot": f"http_seq_{idx}", "dst_kv_slot": f"http_con_{idx}"},
            )

        rg_lark = r'start: "{\"pat\":\"" ("alpha" | "beta") "\"}"'

        def _make_req(slot_name: str, seed_val: int) -> dict[str, object]:
            return {
                "op": "generate_span",
                "kv_slot": slot_name,
                "role_stance_bank": "Base",
                "orient_bank": "OrientTrunk",
                "max_orient_thinking_tokens": 6,
                "sampling": {"temperature": 1.0, "min_p": 0.02, "seed": seed_val},
                "branches": [
                    {
                        "channel": "rg",
                        "plan_gear_shift": None,
                        "payload_bank": "Base",
                        "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                        "max_payload_tokens": 20,
                    }
                ],
            }

        seq_resps = [
            handle_inkling_worker_request(engine, _make_req(f"http_seq_{idx}", 500 + idx))
            for idx in range(3)
        ]
        engine.step_batcher.max_observed_batch_size = 0

        daemon = InklingHttpDaemon(
            engine,
            host="127.0.0.1",
            port=0,
            coalesce_window_s=0.025,
            coalesce_target_batch=3,
        )
        daemon.start_background()
        try:
            barrier = threading.Barrier(3)

            def _worker_call(idx: int) -> dict[str, object]:
                barrier.wait(timeout=10.0)
                out = _http_post_json(daemon.url, _make_req(f"http_con_{idx}", 500 + idx))
                assert isinstance(out, dict)
                return out

            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(_worker_call, idx) for idx in range(3)]
                # Interleave a non-span prefill on an unrelated slot while the 3 spans are active:
                inter_fut = pool.submit(
                    _http_post_json,
                    daemon.url,
                    {
                        "op": "prefill",
                        "kv_slot": "http_side_slot",
                        "bank": "Base",
                        "token_batches": [[TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 90, TOK_END_MESSAGE]],
                        "reset_kv": True,
                    },
                )
                con_resps = [f.result(timeout=30.0) for f in futs]
                inter_resp = inter_fut.result(timeout=15.0)
                assert isinstance(inter_resp, dict)
                self.assertEqual(inter_resp["status"], "prefilled")

            self.assertGreaterEqual(
                daemon.max_observed_batch_size,
                2,
                f"Expected concurrent HTTP generate_span to co-batch (got max_observed_batch_size={daemon.max_observed_batch_size})",
            )

            for idx in range(3):
                s_r = seq_resps[idx]
                c_r = con_resps[idx]
                self.assertEqual(c_r["status"], "generated_span")
                self.assertEqual(s_r["channel"], c_r["channel"])
                self.assertEqual(s_r["orient_thinking_md"], c_r["orient_thinking_md"])
                self.assertEqual(s_r["raw_payload"], c_r["raw_payload"])
                self.assertEqual(s_r["spans"], c_r["spans"])
                self.assertEqual(s_r["seq_len_after"], c_r["seq_len_after"])
                logit_diff = float(
                    (
                        engine._kv_slots[f"http_seq_{idx}"].last_logits
                        - engine._kv_slots[f"http_con_{idx}"].last_logits
                    )
                    .abs()
                    .max()
                    .item()
                )
                kv_diff, conv_diff = _max_cache_and_conv_diff(
                    engine._kv_slots[f"http_seq_{idx}"].cache,
                    engine._kv_slots[f"http_con_{idx}"].cache,
                )
                self.assertLess(logit_diff, 5e-6)
                self.assertLess(kv_diff, 5e-6)
                self.assertLess(conv_diff, 5e-6)

            # Oversized Content-Length (> 16 MiB) must be rejected immediately with HTTP 413:
            conn = http.client.HTTPConnection("127.0.0.1", daemon.port, timeout=10.0)
            try:
                conn.putrequest("POST", "/rpc")
                conn.putheader("Content-Type", "application/json")
                conn.putheader("Content-Length", str(MAX_HTTP_BODY_BYTES + 1))
                conn.endheaders()
                resp_413 = conn.getresponse()
                body_413 = json.loads(resp_413.read().decode("utf-8"))
                self.assertEqual(resp_413.status, 413)
                self.assertEqual(body_413["status"], "error")
            finally:
                conn.close()
        finally:
            daemon.close()


if __name__ == "__main__":
    unittest.main()
