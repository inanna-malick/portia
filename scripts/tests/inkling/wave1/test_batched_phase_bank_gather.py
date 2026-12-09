#!/usr/bin/env python3
"""H=0 numerical equivalence and single-GEMM fusion proofs for `BatchedPhaseBrakeModel` (`Track 3.1`)."""
from __future__ import annotations

import contextlib
import copy
import math
from pathlib import Path
import sys
from typing import Any
from unittest import mock
import unittest

import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[3]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_worker import LiveInkling2LoopEngine, handle_inkling_worker_request  # noqa: E402
from inkling_worker.batching import step_batcher as sb_mod  # noqa: E402
from inkling_worker.batching.step_batcher import BatchStepCursor  # noqa: E402
from inkling_worker.engine import TOK_CONTENT_TEXT, TOK_END_MESSAGE, TOK_MESSAGE_USER  # noqa: E402
from inkling_worker.kv_snapshots import create_inkling_loop_cache  # noqa: E402
from inkling_worker.self_test import build_miniature_inkling_components  # noqa: E402
from inkling_worker.sidecar_banks import VisitStepSidecarBank  # noqa: E402
from inkling_worker.sidecar_banks.batched_gather import (  # noqa: E402
    BatchedPhaseBrakeModel,
    clear_phase_bank_gather_cache,
)
from worker_common.banks import LoopSiteKey  # noqa: E402
from worker_common.inkling_loop_pass import (  # noqa: E402
    run_48_visit_pass,
    unwrap_inkling_text_backbone,
)


def _unit_vec(d_model: int, seed_offset: int) -> list[float]:
    vals = [math.sin((idx + 1) * 0.37 + seed_offset * 1.13) for idx in range(d_model)]
    norm = math.sqrt(sum(v * v for v in vals))
    return [v / norm for v in vals]


def _build_32expert_mini_inkling(seed: int = 2026) -> tuple[Any, Any, Any]:
    """Build a deterministic `d_model=64`, `24`-layer (`48`-visit), `32`-expert CPU miniature Inkling."""
    from transformers.models.inkling2_loop import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

    _, hf_tok, ll_tok = build_miniature_inkling_components(seed=17)
    torch.manual_seed(seed)
    cfg = Inkling2LoopTextConfig(
        vocab_size=201_024,
        unpadded_vocab_size=200_058,
        hidden_size=64,
        num_hidden_layers=24,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=8,
        d_rel=8,
        rel_extent=8,
        moe_intermediate_size=16,
        n_routed_experts=32,
        num_experts_per_tok=4,
        loop_layer_index_start=6,
        loop_layer_index_end=18,
        loop_num_passes=3,
        loop_gate_rank=16,
        n_layers_per_attn_res_block=6,
        eos_token_id=200_006,
    )
    model = Inkling2LoopForCausalLM(cfg).eval().float()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "static_weight" in name or name.endswith(".query"):
                torch.nn.init.normal_(param, mean=0.0, std=0.04)
        # Certify deep-vault `.bss` quiet alcoves (`L21.e21` @ -0.483 and `L22.e25` @ -0.977):
        tm = unwrap_inkling_text_backbone(model).text_model
        tm.layers[21].mlp.gate.e_score_correction_bias[21] = -0.483
        tm.layers[22].mlp.gate.e_score_correction_bias[25] = -0.977
    return model, hf_tok, ll_tok


def _five_bank_phase_brakes_manifest(d_model: int = 64) -> dict[str, Any]:
    """5-bank (`Base` + 4 active phase stances, plus `OrientTrunk` & `ExoRole:spec_tester`) manifest
    exercising `router_repoints`, `router_nudges`, `.bss` `L21.e21`/`L22.e25` alcoves, and
    `sink_only` / `output_gate_only` / `coupled_both` `geodesic_heads`."""
    return {
        "model_id": "thinkingmachines/Inkling-2-Mini",
        "base_intermediate_size": 16,
        "widened_slots": 0,
        "inkling_brakes": {
            "phase_brakes": {
                "ExoRole:implementer": {
                    "router_repoints": [
                        {
                            "layer_index": 8,
                            "expert_index": 3,
                            "router_row": [1.8 * v for v in _unit_vec(d_model, 1)],
                            "router_bias": 1.25,
                        },
                        {
                            "layer_index": 21,
                            "expert_index": 5,
                            "router_row": [1.5 * v for v in _unit_vec(d_model, 2)],
                            "router_bias": 0.9,
                        },
                    ],
                    "router_nudges": [
                        {"layer_index": 12, "expert_index": 7, "bias_delta": 1.4},
                        {"layer_index": 21, "expert_index": 2, "bias_delta": -1.1},
                    ],
                    "alcoves": [
                        {
                            "layer_index": 21,
                            "expert_index": 21,
                            "router_row": [2.2 * v for v in _unit_vec(d_model, 3)],
                            "router_bias": 1.85,
                            "payload": {
                                "SingleSlot": {
                                    "w_gate": [0.9 * v for v in _unit_vec(d_model, 4)],
                                    "w_up": [1.1 * v for v in _unit_vec(d_model, 5)],
                                    "w_down": [0.85 * v for v in _unit_vec(d_model, 6)],
                                }
                            },
                        }
                    ],
                },
                "Prefill:ToolObsError": {
                    "antitilts": [
                        {
                            "layer_index": 5,
                            "valve_mode": "sink_only",
                            "geodesic_heads": [
                                {
                                    "head": 1,
                                    "tangent_dir": _unit_vec(d_model, 7),
                                    "sink_angle_deg": 42.0,
                                }
                            ],
                        },
                        {
                            "layer_index": 14,
                            "valve_mode": "sink_only",
                            "geodesic_heads": [
                                {
                                    "head": 2,
                                    "tangent_dir": _unit_vec(d_model, 8),
                                    "sink_angle_deg": 35.0,
                                }
                            ],
                        },
                    ]
                },
                "ExoPayload:edit": {
                    "antitilts": [
                        {
                            "layer_index": 9,
                            "valve_mode": "output_gate_only",
                            "geodesic_heads": [
                                {
                                    "head": 1,
                                    "tangent_dir": _unit_vec(d_model, 9),
                                    "o_gate_angle_deg": 48.0,
                                }
                            ],
                        },
                        {
                            "layer_index": 17,
                            "valve_mode": "output_gate_only",
                            "geodesic_heads": [
                                {
                                    "head": 0,
                                    "tangent_dir": _unit_vec(d_model, 10),
                                    "o_gate_angle_deg": 38.0,
                                },
                                {
                                    "head": 3,
                                    "tangent_dir": _unit_vec(d_model, 11),
                                    "o_gate_angle_deg": 44.0,
                                },
                            ],
                        },
                    ]
                },
                "OrientTrunk": {
                    "router_nudges": [
                        {"layer_index": 15, "expert_index": 4, "bias_delta": 1.35},
                    ],
                    "antitilts": [
                        {
                            "layer_index": 23,
                            "valve_mode": "coupled_both",
                            "geodesic_heads": [
                                {
                                    "head": 2,
                                    "tangent_dir": _unit_vec(d_model, 12),
                                    "sink_angle_deg": 30.0,
                                    "o_gate_angle_deg": 36.0,
                                }
                            ],
                        }
                    ],
                },
                "ExoRole:spec_tester": {
                    "router_repoints": [
                        {
                            "layer_index": 10,
                            "expert_index": 6,
                            "router_row": [1.7 * v for v in _unit_vec(d_model, 13)],
                            "router_bias": 1.1,
                        }
                    ],
                    "alcoves": [
                        {
                            "layer_index": 22,
                            "expert_index": 25,
                            "router_row": [2.0 * v for v in _unit_vec(d_model, 14)],
                            "router_bias": 1.9,
                            "payload": {
                                "MultiSlice": {
                                    "active_slices": 2,
                                    "w_gate": _unit_vec(d_model, 15) + _unit_vec(d_model, 16),
                                    "w_up": _unit_vec(d_model, 17) + _unit_vec(d_model, 18),
                                    "w_down": _unit_vec(d_model * 2, 19),
                                }
                            },
                        }
                    ],
                },
            }
        },
    }


def _assert_caches_close(test: unittest.TestCase, cache_a: Any, cache_b: Any) -> None:
    layers_a = cache_a.layers
    layers_b = cache_b.layers
    test.assertEqual(len(layers_a), len(layers_b))
    for idx, (la, lb) in enumerate(zip(layers_a, layers_b, strict=True)):
        test.assertEqual(bool(la.is_initialized), bool(lb.is_initialized), f"layer {idx} init mismatch")
        if getattr(la, "is_sliding", False):
            test.assertEqual(int(la.cumulative_length), int(lb.cumulative_length), f"layer {idx} cum_len")
        if la.is_initialized and la.keys is not None:
            torch.testing.assert_close(la.keys, lb.keys, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(la.values, lb.values, atol=1e-5, rtol=1e-5)
        for s_idx in range(4):
            ca = la.conv_states.get(s_idx)
            cb = lb.conv_states.get(s_idx)
            if ca is None and cb is None:
                continue
            test.assertIsNotNone(ca)
            test.assertIsNotNone(cb)
            torch.testing.assert_close(ca, cb, atol=1e-5, rtol=1e-5)


@contextlib.contextmanager
def _ieee_fp32_precision():
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(prev_prec)


class BatchedPhaseBankGatherTests(unittest.TestCase):
    def tearDown(self) -> None:
        clear_phase_bank_gather_cache()

    def test_step_batcher_single_gemm_b4_mixed_stances_parity_across_all_four_organs(self) -> None:
        base_model, hf_tok, ll_tok = _build_32expert_mini_inkling()
        manifest = _five_bank_phase_brakes_manifest(d_model=64)
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            base_model,
            hf_tok,
            ll_tokenizer=ll_tok,
            cartridge_bundle=manifest,
            use_compile=False,
        )

        # Ragged prefixes (lengths 5, 8, 11, 15) exercise both SWA ring wrap (`W=8`) and Global Split-LSE (`R=8`):
        prompts = [
            [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, TOK_END_MESSAGE],
            [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *range(50, 55), TOK_END_MESSAGE],
            [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *range(60, 68), TOK_END_MESSAGE],
            [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *range(70, 82), TOK_END_MESSAGE],
        ]
        for idx, p_ids in enumerate(prompts):
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": f"sep_{idx}", "bank": "Base", "token_batches": [p_ids], "reset_kv": True},
            )
            handle_inkling_worker_request(
                engine,
                {"op": "clone_kv_slot", "src_kv_slot": f"sep_{idx}", "dst_kv_slot": f"fus_{idx}"},
            )

        step1_stances = ["Base", "ExoRole:implementer", "Prefill:ToolObsError", "ExoPayload:edit"]
        step1_tokens = [91, 92, 93, 94]
        step2_stances = ["OrientTrunk", "ExoRole:implementer", "ExoRole:spec_tester", "ExoPayload:edit"]
        step2_tokens = [101, 102, 103, 104]

        tm = unwrap_inkling_text_backbone(engine.model).text_model
        l21_stock_experts = tm.layers[21].mlp.experts

        with _ieee_fp32_precision():
            for stances, tokens in ((step1_stances, step1_tokens), (step2_stances, step2_tokens)):
                sep_clause_accs = [torch.zeros((1,), dtype=torch.float64) for _ in range(4)]
                fus_clause_accs = [torch.zeros((1,), dtype=torch.float64) for _ in range(4)]

                # (a) 4 separate 1-row forward passes via effective_model(model, bank=...):
                sep_results = []
                for b_i in range(4):
                    cur_sep = BatchStepCursor(
                        slot=engine._kv_slots[f"sep_{b_i}"],
                        token_id=tokens[b_i],
                        resolved_bank=stances[b_i],
                        capture_sites=[LoopSiteKey(21, 0), LoopSiteKey(17, 2)],
                        capture_residual=True,
                        clause_token_spans=[(0, 3)],
                        clause_mass_acc=sep_clause_accs[b_i],
                        anchor_site_steps=[21, 41, 47],
                        anchor_named_spans=[("goal_clause_0", 0, 3)],
                    )
                    sep_results.append(engine.step_batcher.step_decode_batch([cur_sep])[0])

                # (b) 1 single fused [B=4, 1, D] forward pass across all 4 distinct stances:
                fus_cursors = [
                    BatchStepCursor(
                        slot=engine._kv_slots[f"fus_{b_i}"],
                        token_id=tokens[b_i],
                        resolved_bank=stances[b_i],
                        capture_sites=[LoopSiteKey(21, 0), LoopSiteKey(17, 2)],
                        capture_residual=True,
                        clause_token_spans=[(0, 3)],
                        clause_mass_acc=fus_clause_accs[b_i],
                        anchor_site_steps=[21, 41, 47],
                        anchor_named_spans=[("goal_clause_0", 0, 3)],
                    )
                    for b_i in range(4)
                ]
                with (
                    mock.patch.object(sb_mod, "run_48_visit_pass", wraps=sb_mod.run_48_visit_pass) as spy_pass,
                    mock.patch.object(l21_stock_experts, "forward", wraps=l21_stock_experts.forward) as spy_l21_exp,
                ):
                    fus_results = engine.step_batcher.step_decode_batch(fus_cursors)
                    # Single 48-visit pass with batch width B=4, and single L21 stock experts read!
                    self.assertEqual(spy_pass.call_count, 1)
                    self.assertEqual(tuple(spy_pass.call_args.args[1].shape), (4, 1))
                    self.assertEqual(spy_l21_exp.call_count, 1)
                    self.assertEqual(int(spy_l21_exp.call_args.args[0].shape[0]), 4)

                for b_i in range(4):
                    torch.testing.assert_close(
                        fus_results[b_i].logits_1d, sep_results[b_i].logits_1d, atol=1e-5, rtol=1e-5
                    )
                    _assert_caches_close(
                        self,
                        engine._kv_slots[f"fus_{b_i}"].cache,
                        engine._kv_slots[f"sep_{b_i}"].cache,
                    )
                    torch.testing.assert_close(fus_clause_accs[b_i], sep_clause_accs[b_i], atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(
                        fus_results[b_i].anchor_global_attn_f32,
                        sep_results[b_i].anchor_global_attn_f32,
                        atol=1e-5,
                        rtol=1e-5,
                    )
                    for site_k in ("21", "17@2"):
                        torch.testing.assert_close(
                            torch.tensor(fus_results[b_i].captured_sites[site_k]["residual"]),
                            torch.tensor(sep_results[b_i].captured_sites[site_k]["residual"]),
                            atol=1e-5,
                            rtol=1e-5,
                        )

    def test_direct_batched_model_parity_cache_reuse_vram_slicing_and_zero_alcove_leakage(self) -> None:
        base_model, _, _ = _build_32expert_mini_inkling(seed=77)
        manifest = _five_bank_phase_brakes_manifest(d_model=64)
        sb = VisitStepSidecarBank.from_cartridge_manifest(manifest, d_model=64, base_m=16)
        sb.bind_model(base_model)

        row_banks = ["Base", "ExoRole:implementer", "Prefill:ToolObsError", "ExoPayload:edit"]
        fused_a = BatchedPhaseBrakeModel(base_model, sb, row_banks=row_banks)
        fused_b = BatchedPhaseBrakeModel(base_model, sb, row_banks=["OrientTrunk", *row_banks[1:]])

        # 1. Verify (id(base_model), id(sidecar_bank)) caching (`0` per-token tensor re-stacking):
        self.assertIs(fused_a.gather_table, fused_b.gather_table)
        self.assertEqual(
            fused_a.gather_table.router_gathers[21].stacked_gate_w.data_ptr(),
            fused_b.gather_table.router_gathers[21].stacked_gate_w.data_ptr(),
        )

        # 2. Verify `< 0.1%` VRAM head-subset slicing (only modified heads gathered, untouched heads shared):
        # L5 modifies only head 1 of 4 on `sink_proj` -> shape `[6, 1, 64]`, not `[6, 4, 64]`.
        # L9 modifies only head 1 (`16` cols of `64`) on `o_proj.gate_proj` -> shape `[6, 16, 64]`, not `[6, 64, 64]`.
        # L17 modifies heads 0 & 3 (`32` cols of `64`) on `o_proj.gate_proj` -> shape `[6, 32, 64]`.
        num_banks = len(fused_a.bank_names)
        self.assertEqual(num_banks, 6)
        self.assertEqual(tuple(fused_a.gather_table.sink_gathers[5].stacked_mod_w.shape), (num_banks, 1, 64))
        self.assertEqual(tuple(fused_a.gather_table.ogate_gathers[9].stacked_mod_w.shape), (num_banks, 16, 64))
        self.assertEqual(tuple(fused_a.gather_table.ogate_gathers[17].stacked_mod_w.shape), (num_banks, 32, 64))

        # 3. Verify direct `BatchedPhaseBrakeModel` forward parity vs 4 separate `effective_model` runs
        # AND verify each stance diverges from `"Base"` (proving organs actuate):
        cfg = unwrap_inkling_text_backbone(base_model).text_config
        with _ieee_fp32_precision(), torch.no_grad():
            prompt_4x6 = torch.tensor(
                [
                    [11, 12, 13, 14, 15, 16],
                    [21, 22, 23, 24, 25, 26],
                    [31, 32, 33, 34, 35, 36],
                    [41, 42, 43, 44, 45, 46],
                ],
                dtype=torch.long,
            )
            sep_caches = [create_inkling_loop_cache(cfg, device="cpu") for _ in range(4)]
            for b_i in range(4):
                run_48_visit_pass(
                    sb.effective_model(base_model, bank="Base"),
                    prompt_4x6[b_i : b_i + 1],
                    cache=sep_caches[b_i],
                    use_cache=True,
                )
            fused_cache = create_inkling_loop_cache(cfg, device="cpu")
            run_48_visit_pass(
                sb.effective_model(base_model, bank="Base"),
                prompt_4x6,
                cache=fused_cache,
                use_cache=True,
            )

            next_ids = torch.tensor([[55], [55], [55], [55]], dtype=torch.long)
            fused_model = BatchedPhaseBrakeModel(base_model, sb, row_banks=row_banks)
            fused_out = fused_model(next_ids, cache=fused_cache, use_cache=True)

            sep_logits = []
            base_ctrl_logits = []
            for b_i, b_name in enumerate(row_banks):
                ctrl_cache = copy.deepcopy(sep_caches[b_i])
                out_b = run_48_visit_pass(
                    sb.effective_model(base_model, bank=b_name),
                    next_ids[b_i : b_i + 1],
                    cache=sep_caches[b_i],
                    use_cache=True,
                )
                sep_logits.append(out_b.logits[0])
                if b_i > 0:
                    ctrl_b = run_48_visit_pass(
                        sb.effective_model(base_model, bank="Base"),
                        next_ids[b_i : b_i + 1],
                        cache=ctrl_cache,
                        use_cache=True,
                    )
                    base_ctrl_logits.append(ctrl_b.logits[0])

            for b_i in range(4):
                torch.testing.assert_close(fused_out.logits[b_i], sep_logits[b_i], atol=1e-5, rtol=1e-5)
                if b_i > 0:
                    diff_vs_base = float((sep_logits[b_i] - base_ctrl_logits[b_i - 1]).abs().max().item())
                    self.assertGreater(diff_vs_base, 1e-3, f"stance {row_banks[b_i]} failed to actuate vs Base")

                for c_idx in range(len(fused_cache.layers)):
                    fl = fused_cache.layers[c_idx]
                    sl = sep_caches[b_i].layers[c_idx]
                    torch.testing.assert_close(fl.keys[b_i : b_i + 1], sl.keys, atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(fl.values[b_i : b_i + 1], sl.values, atol=1e-5, rtol=1e-5)
                    for s_idx, cst in fl.conv_states.items():
                        torch.testing.assert_close(cst[b_i : b_i + 1], sl.conv_states[s_idx], atol=1e-5, rtol=1e-5)

        # 4. Zero `.bss` alcove leakage proof when non-owning rows (`Base`, `Prefill:ToolObsError`) hit `e21`:
        fe_l21 = fused_a.gather_table.alcove_gathers[21]
        stock_exp_l21 = unwrap_inkling_text_backbone(base_model).text_model.layers[21].mlp.experts
        impl_exp_l21 = unwrap_inkling_text_backbone(
            sb.effective_model(base_model, bank="ExoRole:implementer")
        ).text_model.layers[21].mlp.experts
        x_test = torch.randn((4, 64), dtype=torch.float32)
        forced_idx = torch.tensor([[21, 1, 2, 3]] * 4, dtype=torch.long)
        forced_w = torch.tensor([[0.55, 0.20, 0.15, 0.10]] * 4, dtype=torch.float32)
        with fused_a.activate(row_banks), torch.no_grad():
            batched_exp_out = fe_l21(x_test, forced_idx, forced_w)
            stock_out = stock_exp_l21(x_test, forced_idx, forced_w)
            impl_out = impl_exp_l21(x_test[1:2], forced_idx[1:2], forced_w[1:2])

        # Non-owning rows (0, 2, 3) match stock expert 21 with 0.0 leakage; row 1 matches furnished `.bss` alcove!
        for non_owner in (0, 2, 3):
            torch.testing.assert_close(batched_exp_out[non_owner], stock_out[non_owner], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(batched_exp_out[1:2], impl_out, atol=1e-6, rtol=1e-6)
        self.assertGreater(float((batched_exp_out[1] - stock_out[1]).abs().max().item()), 1e-2)

    def test_exotic_widened_swiglu_sidecar_slot_falls_back_cleanly(self) -> None:
        base_model, hf_tok, ll_tok = _build_32expert_mini_inkling(seed=99)
        manifest = _five_bank_phase_brakes_manifest(d_model=64)
        manifest["widened_slots"] = 2
        manifest["banks"] = {
            "ExoPlan:fork": {
                "17@2": [
                    {
                        "slot_lo": 16,
                        "slot_hi": 17,
                        "w_gate": [[0.3] * 64],
                        "w_up": [[0.25] * 64],
                        "w_down": [[0.15] for _ in range(64)],
                    }
                ]
            }
        }
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            base_model,
            hf_tok,
            ll_tokenizer=ll_tok,
            cartridge_bundle=manifest,
            use_compile=False,
        )
        prompt = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 31, 32, 33, TOK_END_MESSAGE]
        for idx in range(4):
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": f"ex_s_{idx}", "bank": "Base", "token_batches": [prompt], "reset_kv": True},
            )
            handle_inkling_worker_request(
                engine,
                {"op": "clone_kv_slot", "src_kv_slot": f"ex_s_{idx}", "dst_kv_slot": f"ex_b_{idx}"},
            )

        stances = ["Base", "ExoRole:implementer", "ExoPlan:fork", "ExoPayload:edit"]
        with _ieee_fp32_precision():
            sep_res = [
                engine.step_batcher.step_decode_batch(
                    [BatchStepCursor(slot=engine._kv_slots[f"ex_s_{i}"], token_id=60 + i, resolved_bank=stances[i])]
                )[0]
                for i in range(4)
            ]
            with mock.patch.object(sb_mod, "run_48_visit_pass", wraps=sb_mod.run_48_visit_pass) as spy_pass:
                bat_res = engine.step_batcher.step_decode_batch(
                    [
                        BatchStepCursor(slot=engine._kv_slots[f"ex_b_{i}"], token_id=60 + i, resolved_bank=stances[i])
                        for i in range(4)
                    ]
                )
                # 3 pure phase-brake rows fuse into 1 [3, 1] pass; 1 exotic slot-sidecar row runs 1 [1, 1] pass:
                self.assertEqual(spy_pass.call_count, 2)
                observed_widths = sorted(int(call.args[1].shape[0]) for call in spy_pass.call_args_list)
                self.assertEqual(observed_widths, [1, 3])

            for i in range(4):
                torch.testing.assert_close(bat_res[i].logits_1d, sep_res[i].logits_1d, atol=1e-5, rtol=1e-5)
                _assert_caches_close(self, engine._kv_slots[f"ex_b_{i}"].cache, engine._kv_slots[f"ex_s_{i}"].cache)


if __name__ == "__main__":
    unittest.main()
