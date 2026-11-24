#!/usr/bin/env python3
"""Station V2 Oracles (`D1`, `D3`, `D5`): Content-addressed `.safetensors` deflation basis LRU
(`0` JSON float transmission), period-`2..4` whitened `Visit-41` rut sensor & auto-deflation,
carrier-outlier masking, post-sink `L23` `l23_clause_attn_mass`, `states.safetensors` `bfloat16`
anchor append, and cross-role `CloneKvSlot` KV coherence."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

from safetensors.torch import load_file, save_file
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_worker import (  # noqa: E402
    INKLING_CARRIER_OUTLIER_COORDS,
    LiveInkling2LoopEngine,
    Visit41DeflationStepper,
    clear_deflation_safetensors_cache,
    deflation_safetensors_cache_keys,
    evaluate_multilag_whitened_rut,
    handle_inkling_worker_request,
    whiten_visit41_vector,
)
from inkling_worker.engine import (  # noqa: E402
    TOK_CONTENT_TEXT,
    TOK_END_MESSAGE,
    TOK_MESSAGE_TOOL,
    TOK_MESSAGE_USER,
)
from inkling_worker.self_test import build_miniature_inkling_components  # noqa: E402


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
            max_kv = max(max_kv, float((la.keys - lb.keys).abs().max().item()))
            max_kv = max(max_kv, float((la.values - lb.values).abs().max().item()))
        for s_idx in range(4):
            ca = la.conv_states.get(s_idx)
            cb = lb.conv_states.get(s_idx)
            if ca is None and cb is None:
                continue
            assert ca is not None and cb is not None
            max_conv = max(max_conv, float((ca - cb).abs().max().item()))
    return max_kv, max_conv


class InklingV2DeflationSensorsAndCrossRoleCloneTests(unittest.TestCase):
    def test_d1_safetensors_spec_sha16_zero_float_ferry_lru_and_parity(self) -> None:
        """Verify `.safetensors` `"basis"` + `"mu_bg"` + `"sigma_inv"` load, `spec_sha16` LRU cache hit
        after file deletion (`0` JSON floats), and exact parity against inline `prior_whitened_vectors`."""
        clear_deflation_safetensors_cache()
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, use_compile=False
        )

        g = torch.Generator(device="cpu").manual_seed(202611)
        basis_rows = torch.randn((2, 64), generator=g, dtype=torch.float32)
        mu_bg = torch.zeros((64,), dtype=torch.float32)
        a_mat = torch.randn((64, 64), generator=g, dtype=torch.float64) * 0.15
        sigma_inv = (torch.eye(64, dtype=torch.float64) + a_mat @ a_mat.T).to(torch.float32)

        prompt_ids = [
            TOK_MESSAGE_USER,
            TOK_CONTENT_TEXT,
            *engine.plain_codec.encode_plain("inspect module"),
            TOK_END_MESSAGE,
        ]
        rg_lark = r'start: "{\"pat\":\"fn\"}"'
        spec_sha = "cafebabe12345678"

        with tempfile.TemporaryDirectory() as tmp_str:
            st_path = Path(tmp_str) / "deflation_basis.safetensors"
            save_file(
                {
                    "basis": basis_rows,
                    "mu_bg": mu_bg,
                    "sigma_inv": sigma_inv,
                },
                str(st_path),
            )

            # 1. Run via `.safetensors` (`prior_whitened_vectors: []` -> 0 JSON float transmission):
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "st_slot", "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True},
            )
            out_st = handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_span",
                    "kv_slot": "st_slot",
                    "role_stance_bank": "Base",
                    "orient_bank": "OrientTrunk",
                    "max_orient_thinking_tokens": 4,
                    "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 7},
                    "visit41_deflator": {
                        "gamma": 1.0,
                        "prior_whitened_vectors": [],
                        "safetensors_path": str(st_path),
                        "spec_sha16": spec_sha,
                        "rut_cosine_threshold": None,
                        "max_rut_lag": 4,
                    },
                    "capture_sites": ["17@2"],
                    "branches": [
                        {
                            "channel": "rg",
                            "plan_gear_shift": None,
                            "payload_bank": "ExoPayload:rg",
                            "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                            "max_payload_tokens": 16,
                        }
                    ],
                },
            )
            self.assertIn(spec_sha, deflation_safetensors_cache_keys())
            logits_st_first = engine._kv_slots["st_slot"].last_logits.clone()

            # 2. Delete `.safetensors` file from disk and prove LRU cache serves `spec_sha16` with 0 disk I/O:
            st_path.unlink()
            self.assertFalse(st_path.exists())

            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "lru_slot", "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True},
            )
            out_lru = handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_span",
                    "kv_slot": "lru_slot",
                    "role_stance_bank": "Base",
                    "orient_bank": "OrientTrunk",
                    "max_orient_thinking_tokens": 4,
                    "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 7},
                    "visit41_deflator": {
                        "gamma": 1.0,
                        "prior_whitened_vectors": [],
                        "safetensors_path": str(st_path),
                        "spec_sha16": spec_sha,
                        "rut_cosine_threshold": None,
                    },
                    "capture_sites": ["17@2"],
                    "branches": [
                        {
                            "channel": "rg",
                            "plan_gear_shift": None,
                            "payload_bank": "ExoPayload:rg",
                            "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                            "max_payload_tokens": 16,
                        }
                    ],
                },
            )
            self.assertEqual(out_st["spans"], out_lru["spans"])
            self.assertTrue(torch.equal(logits_st_first, engine._kv_slots["lru_slot"].last_logits))

            # 3. Compare against inline `prior_whitened_vectors` (with identity mu_bg=0) AND un-deflated baseline:
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "inline_slot", "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True},
            )
            out_inline = handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_span",
                    "kv_slot": "inline_slot",
                    "role_stance_bank": "Base",
                    "orient_bank": "OrientTrunk",
                    "max_orient_thinking_tokens": 4,
                    "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 7},
                    "visit41_deflator": {
                        "gamma": 1.0,
                        "prior_whitened_vectors": basis_rows.tolist(),
                        "rut_cosine_threshold": None,
                    },
                    "capture_sites": ["17@2"],
                    "branches": [
                        {
                            "channel": "rg",
                            "plan_gear_shift": None,
                            "payload_bank": "ExoPayload:rg",
                            "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                            "max_payload_tokens": 16,
                        }
                    ],
                },
            )
            inline_diff = float(
                (logits_st_first - engine._kv_slots["inline_slot"].last_logits).abs().max().item()
            )
            self.assertLess(inline_diff, 1e-6)
            self.assertEqual(out_st["captured_sites"]["17@2"], out_inline["captured_sites"]["17@2"])

            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "undef_slot", "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True},
            )
            handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_span",
                    "kv_slot": "undef_slot",
                    "role_stance_bank": "Base",
                    "orient_bank": "OrientTrunk",
                    "max_orient_thinking_tokens": 4,
                    "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 7},
                    "branches": [
                        {
                            "channel": "rg",
                            "plan_gear_shift": None,
                            "payload_bank": "ExoPayload:rg",
                            "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                            "max_payload_tokens": 16,
                        }
                    ],
                },
            )
            shift_vs_undef = float(
                (logits_st_first - engine._kv_slots["undef_slot"].last_logits).abs().max().item()
            )
            self.assertGreater(shift_vs_undef, 1e-5)

    def test_d5_carrier_outlier_masking_and_period_2_to_4_ping_pong_rut_auto_deflation(self) -> None:
        """Verify `[2027, 1943, 1206, 2230, 1549, 378, 808, 2117]` carrier masking at `D=2304`
        and period-`2..4` whitened rut detection + auto-deflation on stepper and multi-turn engine."""
        self.assertEqual(
            set(INKLING_CARRIER_OUTLIER_COORDS),
            {2027, 1943, 1206, 2230, 1549, 378, 808, 2117},
        )

        # 1. Carrier-outlier masking when `sigma_inv` is identity on `D = 2304`:
        h_a = torch.zeros((2304,), dtype=torch.float32)
        h_b = torch.zeros((2304,), dtype=torch.float32)
        for coord in INKLING_CARRIER_OUTLIER_COORDS:
            h_a[coord] = 450.0
            h_b[coord] = 450.0
        h_a[10] = 3.0
        h_b[11] = 3.0  # Orthogonal semantic payload despite identical 450.0 carrier spikes!

        v_a = whiten_visit41_vector(h_a, sigma_inv_is_identity=True)
        v_b = whiten_visit41_vector(h_b, sigma_inv_is_identity=True)
        assert v_a is not None and v_b is not None
        self.assertAlmostEqual(float(torch.linalg.vector_norm(v_a).item()), 1.0, places=6)
        self.assertAlmostEqual(float(torch.dot(v_a, v_b).item()), 0.0, places=6)
        for coord in INKLING_CARRIER_OUTLIER_COORDS:
            self.assertEqual(float(v_a[coord].item()), 0.0)

        # 2. Direct `Visit41DeflationStepper` period-2 (`A, B, A`) and period-4 (`A, B, C, D, A`) ruts at `D=2304`:
        stepper = Visit41DeflationStepper(
            mu_bg=torch.zeros((2304,), dtype=torch.float64),
            q_k=torch.empty((2304, 0), dtype=torch.float64),
            gamma=1.0,
            max_tokens=16,
            rut_cosine_threshold=0.98,
            auto_deflate_on_rut=True,
            max_rut_lag=4,
        )
        stepper.arm()

        def _make_d2304(semantic_idx: int) -> torch.Tensor:
            t = torch.zeros((1, 1, 2304), dtype=torch.float32)
            for c in INKLING_CARRIER_OUTLIER_COORDS:
                t[0, 0, c] = -250.0
            t[0, 0, semantic_idx] = 5.0
            return t

        s_edit = _make_d2304(20)
        s_bash = _make_d2304(21)
        s_read = _make_d2304(22)
        s_rg = _make_d2304(23)

        _ = stepper.step_visit(41, s_edit)   # t=0: A
        _ = stepper.step_visit(41, s_bash)   # t=1: B (lag-1 cos == 0.0 -> no rut)
        self.assertEqual(stepper.rut_events, 0)
        out_p2 = stepper.step_visit(41, s_edit)  # t=2: A again! lag-1 cos=0.0, lag-2 cos=1.0 >= 0.98!
        self.assertEqual(stepper.rut_events, 1)
        # Carrier outliers stay untouched while semantic direction `idx=20` is annihilated:
        for c in INKLING_CARRIER_OUTLIER_COORDS:
            self.assertEqual(float(out_p2[0, 0, c].item()), -250.0)
        self.assertLess(abs(float(out_p2[0, 0, 20].item())), 1e-4)

        # Period-4 (`lag = 4`) check via `evaluate_multilag_whitened_rut`:
        hist4 = [
            whiten_visit41_vector(s_edit) ,
            whiten_visit41_vector(s_bash),
            whiten_visit41_vector(s_read),
            whiten_visit41_vector(s_rg),
        ]
        cos4, lag4, vec4 = evaluate_multilag_whitened_rut(
            whiten_visit41_vector(s_edit),  # type: ignore[arg-type]
            [x for x in hist4 if x is not None],
            max_rut_lag=4,
            rut_cosine_threshold=0.98,
        )
        self.assertIsNotNone(cos4)
        self.assertAlmostEqual(float(cos4 or 0.0), 1.0, places=6)
        self.assertEqual(lag4, 4)
        self.assertIsNotNone(vec4)

        # 3. End-to-end multi-turn `generate_span` period-2 (`edit -> bash -> edit`) rut breaking:
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, use_compile=False
        )
        p_edit = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, 43, TOK_END_MESSAGE]
        obs_bash = [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, 85, 86, 87, 88, 89, 90, 91, 92, TOK_END_MESSAGE]
        edit_lark = r'start: "{\"file\":\"a.py\"}"'
        bash_lark = r'start: "{\"cmd\":\"pytest\"}"'

        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "rut_ep", "bank": "Base", "token_batches": [p_edit], "reset_kv": True},
        )
        # Turn 0 (`edit`): no prior turn -> `v41_whitened_max_lag4_cos` omitted (`None`):
        t0 = handle_inkling_worker_request(
            engine,
            {
                "op": "generate_span",
                "kv_slot": "rut_ep",
                "max_orient_thinking_tokens": 3,
                "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 5},
                "save_pre_turn_snapshot": "pre_edit_state",
                "capture_sites": ["17@2"],
                "branches": [
                    {
                        "channel": "edit",
                        "plan_gear_shift": None,
                        "payload_bank": "ExoPayload:edit",
                        "payload_grammar": {"kind": "lark_grammar", "spec": edit_lark},
                        "max_payload_tokens": 20,
                    }
                ],
            },
        )
        self.assertNotIn("v41_whitened_max_lag4_cos", t0)
        t0_logits = engine._kv_slots["rut_ep"].last_logits.clone()

        # Turn 1 (`bash` after distinct tool observation): `len(history) == 1`:
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "rut_ep", "bank": "Base", "token_batches": [obs_bash]},
        )
        t1 = handle_inkling_worker_request(
            engine,
            {
                "op": "generate_span",
                "kv_slot": "rut_ep",
                "max_orient_thinking_tokens": 3,
                "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 5},
                "branches": [
                    {
                        "channel": "bash",
                        "plan_gear_shift": None,
                        "payload_bank": "ExoPayload:bash",
                        "payload_grammar": {"kind": "lark_grammar", "spec": bash_lark},
                        "max_payload_tokens": 20,
                    }
                ],
            },
        )
        self.assertIn("v41_whitened_max_lag4_cos", t1)
        self.assertTrue(math.isfinite(float(t1["v41_whitened_max_lag4_cos"])))

        # Simulate rewind/fold returning KV to `p_edit` while preserving the 2-turn episode history `[v_edit, v_bash]`:
        saved_two_turn_hist = list(engine._kv_slots["rut_ep"].visit41_turn_history)
        self.assertEqual(len(saved_two_turn_hist), 2)
        handle_inkling_worker_request(
            engine,
            {
                "op": "replay_from_snapshot",
                "kv_slot": "rut_ep",
                "snapshot_id": "pre_edit_state",
                "prefix_unchanged_tokens": len(p_edit),
                "suffix_spans": [],
            },
        )
        engine._kv_slots["rut_ep"].visit41_turn_history = saved_two_turn_hist

        # Turn 2 (`edit` ping-pong!): lag-2 matches Turn 0 (`cos == 1.0 >= 0.98`) and auto-deflates `\hat{v}_0`!
        t2 = handle_inkling_worker_request(
            engine,
            {
                "op": "generate_span",
                "kv_slot": "rut_ep",
                "max_orient_thinking_tokens": 3,
                "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 5},
                "capture_sites": ["17@2"],
                "branches": [
                    {
                        "channel": "edit",
                        "plan_gear_shift": None,
                        "payload_bank": "ExoPayload:edit",
                        "payload_grammar": {"kind": "lark_grammar", "spec": edit_lark},
                        "max_payload_tokens": 20,
                    }
                ],
            },
        )
        self.assertGreaterEqual(float(t2["v41_whitened_max_lag4_cos"]), 0.98)
        self.assertGreaterEqual(int(engine.last_visit41_telemetry["rut_events"]), 1)
        self.assertGreaterEqual(int(engine.last_visit41_telemetry["steps_applied"]), 1)
        t2_logits = engine._kv_slots["rut_ep"].last_logits
        self.assertGreater(float((t2_logits - t0_logits).abs().max().item()), 1e-5)

    def test_d5_l23_clause_attn_mass_and_states_safetensors_bf16_anchor_append(self) -> None:
        """Verify post-sink `L23` `l23_clause_attn_mass` span additivity and `states.safetensors`
        `[N_anchors, n_sites, D]` `bfloat16` `mlp_in` + `resid_post` append with `visit41_anchor_id`."""
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, use_compile=False
        )
        prompt_ids = [
            TOK_MESSAGE_USER,
            TOK_CONTENT_TEXT,
            40,
            41,
            42,
            43,
            44,
            45,
            46,
            47,
            48,
            TOK_END_MESSAGE,
        ]
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True},
        )
        rg_lark = r'start: "{\"pat\":\"x\"}"'

        with tempfile.TemporaryDirectory() as tmp_str:
            states_path = Path(tmp_str) / "vault" / "states.safetensors"

            out0 = handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_span",
                    "max_orient_thinking_tokens": 3,
                    "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 13},
                    "clause_token_spans": [[2, 6], [6, 11], [2, 11]],
                    "capture_anchor_kinds": ["turn_open_think", "cot_end_handoff"],
                    "states_safetensors_out": str(states_path),
                    "branches": [
                        {
                            "channel": "rg",
                            "plan_gear_shift": None,
                            "payload_bank": "ExoPayload:rg",
                            "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                            "max_payload_tokens": 16,
                        }
                    ],
                },
            )
            masses0 = out0["l23_clause_attn_mass"]
            self.assertEqual(len(masses0), 3)
            self.assertGreater(masses0[0], 0.0)
            self.assertGreater(masses0[1], 0.0)
            self.assertAlmostEqual(masses0[0] + masses0[1], masses0[2], places=5)
            self.assertEqual(out0["visit41_anchor_id"], 0)

            out1 = handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_span",
                    "max_orient_thinking_tokens": 2,
                    "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 14},
                    "clause_token_spans": [[2, 6], [6, 11]],
                    "capture_anchor_kinds": ["cot_end_handoff", "post_probe_digest"],
                    "states_safetensors_out": str(states_path),
                    "branches": [
                        {
                            "channel": "rg",
                            "plan_gear_shift": None,
                            "payload_bank": "ExoPayload:rg",
                            "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                            "max_payload_tokens": 16,
                        }
                    ],
                },
            )
            self.assertEqual(len(out1["l23_clause_attn_mass"]), 2)
            self.assertEqual(out1["visit41_anchor_id"], 2)

            st_tensors = load_file(str(states_path), device="cpu")
            self.assertEqual(st_tensors["mlp_in"].dtype, torch.bfloat16)
            self.assertEqual(st_tensors["resid_post"].dtype, torch.bfloat16)
            self.assertEqual(tuple(st_tensors["mlp_in"].shape), (4, 48, 64))
            self.assertEqual(tuple(st_tensors["resid_post"].shape), (4, 48, 64))
            self.assertEqual(tuple(st_tensors["site_visits"].shape), (48,))
            self.assertTrue(torch.isfinite(st_tensors["mlp_in"].float()).all())
            self.assertTrue(torch.isfinite(st_tensors["resid_post"].float()).all())

    def test_d3_cross_role_clone_kv_slot_fast_clone_vs_reprefill_coherence(self) -> None:
        """Verify `clone_kv_slot` returns `reprefilled == False` on same/unmounted role (`O(1)` clone)
        and `reprefilled == True` with `< 1e-6` KV coherence when switching mounted `L10..17` `ExoRole:*`."""
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        alt_pos = [0.6 if j % 2 == 0 else -0.6 for j in range(64)]
        alt_neg = [-x for x in alt_pos]
        cart_bundle = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 32,
            "widened_slots": 6,
            "banks": {
                "ExoRole:coordinator": {
                    "11": [
                        {
                            "slot_lo": 32,
                            "slot_hi": 34,
                            "pass_scale": [1.0, 1.0, 1.0],
                            "w_gate": [alt_pos, alt_neg],
                            "w_up": [[0.5] * 64, [0.5] * 64],
                            "w_down": [[0.35, 0.35] if r % 2 == 0 else [0.0, 0.0] for r in range(64)],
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
                            "w_up": [[0.5] * 64, [0.5] * 64],
                            "w_down": [[0.0, 0.0] if r % 2 == 0 else [-0.35, -0.35] for r in range(64)],
                        }
                    ]
                },
            },
        }
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, cartridge_bundle=cart_bundle, use_compile=False
        )

        sys_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 40, 41, 42, 43, TOK_END_MESSAGE]
        role_ids = [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, 50, 51, 52, 53, 54, TOK_END_MESSAGE]
        expected_len = len(sys_ids) + len(role_ids)

        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "coord_root", "bank": "Base", "token_batches": [sys_ids], "reset_kv": True},
        )
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "coord_root", "bank": "ExoRole:coordinator", "token_batches": [role_ids]},
        )

        # (a) `dst_role_bank=None` and `dst_role_bank="ExoRole:coordinator"` -> fast `O(1)` clone (`reprefilled == False`):
        c_none = handle_inkling_worker_request(
            engine,
            {"op": "clone_kv_slot", "src_kv_slot": "coord_root", "dst_kv_slot": "child_none"},
        )
        self.assertEqual(c_none["status"], "kv_slot_cloned")
        self.assertEqual(c_none["kv_slot"], "child_none")
        self.assertFalse(c_none["reprefilled"])
        self.assertEqual(c_none["seq_len"], expected_len)

        c_same = handle_inkling_worker_request(
            engine,
            {
                "op": "clone_kv_slot",
                "src_kv_slot": "coord_root",
                "dst_kv_slot": "child_same_role",
                "dst_role_bank": "ExoRole:coordinator",
            },
        )
        self.assertFalse(c_same["reprefilled"])
        self.assertEqual(c_same["seq_len"], expected_len)
        self.assertTrue(
            torch.equal(
                engine._kv_slots["coord_root"].last_logits,
                engine._kv_slots["child_same_role"].last_logits,
            )
        )

        # Unmounted role on base engine (`both -> "Base"`) also takes fast `O(1)` clone (`reprefilled == False`):
        base_engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, cartridge_bundle=None, use_compile=False
        )
        handle_inkling_worker_request(
            base_engine,
            {"op": "prefill", "kv_slot": "b_src", "bank": "Base", "token_batches": [sys_ids], "reset_kv": True},
        )
        c_unmounted = handle_inkling_worker_request(
            base_engine,
            {
                "op": "clone_kv_slot",
                "src_kv_slot": "b_src",
                "dst_kv_slot": "b_dst",
                "dst_role_bank": "ExoRole:implementer",
            },
        )
        self.assertFalse(c_unmounted["reprefilled"])
        self.assertEqual(c_unmounted["seq_len"], len(sys_ids))

        # (b) Switching mounted `ExoRole:coordinator -> ExoRole:implementer`: `reprefilled == True` & exact KV coherence!
        c_impl = handle_inkling_worker_request(
            engine,
            {
                "op": "clone_kv_slot",
                "src_kv_slot": "coord_root",
                "dst_kv_slot": "child_impl",
                "dst_role_bank": "ExoRole:implementer",
            },
        )
        self.assertEqual(c_impl["status"], "kv_slot_cloned")
        self.assertEqual(c_impl["kv_slot"], "child_impl")
        self.assertTrue(c_impl["reprefilled"])
        self.assertEqual(c_impl["seq_len"], expected_len)

        # Build ground-truth `"fresh_impl"` slot prefilled directly under `"ExoRole:implementer"`:
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "fresh_impl", "bank": "Base", "token_batches": [sys_ids], "reset_kv": True},
        )
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "fresh_impl", "bank": "ExoRole:implementer", "token_batches": [role_ids]},
        )

        # Prove naive un-reprefilled coordinator KV differs substantially from implementer KV:
        naive_vs_impl_diff = float(
            (engine._kv_slots["child_none"].last_logits - engine._kv_slots["fresh_impl"].last_logits)
            .abs()
            .max()
            .item()
        )
        self.assertGreater(naive_vs_impl_diff, 1e-4)

        # While cross-role `clone_kv_slot` matches ground-truth `"fresh_impl"` KV, conv_states, and logits to < 1e-6:
        kv_diff, conv_diff = _max_cache_and_conv_diff(
            engine._kv_slots["child_impl"].cache,
            engine._kv_slots["fresh_impl"].cache,
        )
        logit_diff = float(
            (engine._kv_slots["child_impl"].last_logits - engine._kv_slots["fresh_impl"].last_logits)
            .abs()
            .max()
            .item()
        )
        self.assertLess(kv_diff, 1e-6)
        self.assertLess(conv_diff, 1e-6)
        self.assertLess(logit_diff, 1e-6)

        # (c) Explicit `reprefill_spans` override:
        c_explicit = handle_inkling_worker_request(
            engine,
            {
                "op": "clone_kv_slot",
                "src_kv_slot": "coord_root",
                "dst_kv_slot": "child_explicit",
                "dst_role_bank": "ExoRole:implementer",
                "reprefill_spans": [
                    {"bank": "Base", "pen": "HarnessPen", "token_ids": sys_ids},
                    {"bank": "ExoRole:coordinator", "pen": "PayloadPen", "token_ids": role_ids},
                ],
            },
        )
        self.assertTrue(c_explicit["reprefilled"])
        self.assertEqual(c_explicit["seq_len"], expected_len)
        exp_diff = float(
            (engine._kv_slots["child_explicit"].last_logits - engine._kv_slots["fresh_impl"].last_logits)
            .abs()
            .max()
            .item()
        )
        self.assertLess(exp_diff, 1e-6)


if __name__ == "__main__":
    unittest.main()
