"""Tests for `D2` Ticket-2 `PatchEvalSpec` and `0`-hook `InMemorySafetensorsOverlayGuard`."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from safetensors.torch import save_file
import torch
import torch.nn as nn

from inkling_lab import (
    InMemorySafetensorsOverlayGuard,
    count_registered_hooks,
    deinterleave_w13_to_gate_up,
    dequantize_mxfp8_1x32_torch,
    interleave_gate_up_to_w13,
    open_bundle_duckdb,
    quantize_mxfp8_1x32_torch,
    query_anchor_tensors,
    resolve_phase_banks_for_tokens,
    run_patch_eval_spec,
)
from inkling_worker.engine import (
    EXO_CHANNEL_TOKEN_IDS,
    TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING,
    TOK_END_MESSAGE,
    TOK_MESSAGE_MODEL,
)
from inkling_worker.sidecar_banks import VisitStepSidecarBank
from inkling_worker.self_test import build_miniature_inkling_components


class _MiniMxfp8Experts(nn.Module):
    def __init__(self, n_experts: int = 8, inter: int = 32, d: int = 64) -> None:
        super().__init__()
        init_gu = torch.randn(n_experts, 2 * inter, d, dtype=torch.float32) * 0.25
        init_dn = torch.randn(n_experts, d, inter, dtype=torch.float32) * 0.25
        gu_b, gu_s = quantize_mxfp8_1x32_torch(init_gu)
        dn_b, dn_s = quantize_mxfp8_1x32_torch(init_dn)
        self.register_buffer("gate_up_proj_blocks", gu_b)
        self.register_buffer("gate_up_proj_scales", gu_s)
        self.register_buffer("down_proj_blocks", dn_b)
        self.register_buffer("down_proj_scales", dn_s)


class _MiniMxfp8Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.experts = _MiniMxfp8Experts()


class _MiniMxfp8Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_MiniMxfp8Layer()])


class PatchEvalAndOverlaySuite(unittest.TestCase):
    def test_mxfp8_overlay_dequant_requant_and_bit_exact_restore(self) -> None:
        mxfp_model = _MiniMxfp8Model()
        orig_gu_b = mxfp_model.layers[0].mlp.experts.gate_up_proj_blocks.clone()
        orig_gu_s = mxfp_model.layers[0].mlp.experts.gate_up_proj_scales.clone()

        with tempfile.TemporaryDirectory() as tmp:
            ov_path = Path(tmp) / "mxfp8_delta.safetensors"
            delta_slice = torch.full((64, 64), 0.5, dtype=torch.bfloat16)
            save_file({"layers.0.mlp.experts.3.w13_weight": delta_slice}, str(ov_path))

            guard = InMemorySafetensorsOverlayGuard(mxfp_model, ov_path, is_delta=True)
            with guard:
                self.assertEqual(count_registered_hooks(mxfp_model), 0)
                deq_before = dequantize_mxfp8_1x32_torch(orig_gu_b[3], orig_gu_s[3])
                deq_during = dequantize_mxfp8_1x32_torch(
                    mxfp_model.layers[0].mlp.experts.gate_up_proj_blocks[3],
                    mxfp_model.layers[0].mlp.experts.gate_up_proj_scales[3],
                )
                self.assertGreater(float((deq_during - deq_before).abs().max().item()), 0.2)

            self.assertEqual(guard.max_restore_abs_diff, 0.0)
            self.assertTrue(guard.bit_exact_restored)
            self.assertTrue(
                torch.equal(mxfp_model.layers[0].mlp.experts.gate_up_proj_blocks, orig_gu_b)
            )
            self.assertTrue(
                torch.equal(mxfp_model.layers[0].mlp.experts.gate_up_proj_scales, orig_gu_s)
            )

    def test_patch_eval_spec_stock_sham_patch_zero_hooks_and_bit_exact_restore(self) -> None:
        model, tokenizer, _ = build_miniature_inkling_components()
        orig_snapshots = {
            name: p.detach().clone().view(torch.uint8)
            for name, p in model.named_parameters()
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sham_st = tmp_path / "sham.safetensors"
            patch_st = tmp_path / "patch.safetensors"
            bundle_dir = tmp_path / "eval_bundle"

            # Sham: tiny delta on dormant expert 7; Patch: strong router + expert 4 replacement on L23:
            save_file(
                {
                    "layers.23.mlp.experts.7.down_proj": torch.full(
                        (64, 32), 0.02, dtype=torch.bfloat16
                    ),
                },
                str(sham_st),
            )
            new_gate = model.model.layers[23].mlp.gate.weight.detach().clone()
            new_gate[4].fill_(1.5)
            new_bias = model.model.layers[23].mlp.gate.e_score_correction_bias.detach().clone()
            new_bias[4] = 0.25
            save_file(
                {
                    "layers.23.mlp.gate.weight": new_gate,
                    "layers.23.mlp.gate.e_score_correction_bias": new_bias,
                    "layers.23.mlp.experts.4.gate_up_proj": torch.full(
                        (64, 64), 0.35, dtype=torch.bfloat16
                    ),
                    "layers.23.mlp.experts.4.down_proj": torch.full(
                        (64, 32), 0.40, dtype=torch.bfloat16
                    ),
                },
                str(patch_st),
            )

            eval_spec = {
                "arms": {
                    "stock": {"weights": {"kind": "unpatched_stock"}},
                    "sham": {
                        "weights": {
                            "kind": "safetensors_overlay",
                            "safetensors_path": str(sham_st),
                            "is_delta": True,
                        }
                    },
                    "patch": {
                        "weights": {
                            "kind": "safetensors_overlay",
                            "safetensors_path": str(patch_st),
                            "is_delta": False,
                        }
                    },
                },
                "tasks_or_prompts": {
                    "kind": "prompts",
                    "prompts": [
                        {
                            "item_id": "task_alpha",
                            "habitat": "Python",
                            "prompt_wire": "Implement merge_sorted_intervals cleanly.",
                            "max_new_tokens": 6,
                        },
                        {
                            "item_id": "task_beta",
                            "habitat": "Rust",
                            "prompt_wire": "Implement FixedRing buffer cleanly.",
                            "max_new_tokens": 6,
                        },
                    ],
                },
                "seed": 99,
                "out_dir": str(bundle_dir),
                "anchor_kinds": ["turn_open_think", "cot_end_handoff"],
            }

            summary = run_patch_eval_spec(eval_spec, model=model, tokenizer=tokenizer)
            self.assertTrue(summary["ok"])
            self.assertTrue(summary["zero_hooks_verified"])
            self.assertEqual(summary["max_weight_restore_abs_diff"], 0.0)
            self.assertEqual(count_registered_hooks(model), 0)

            # Verify bit-exact `max|W_after - W_before| == 0.0` across ALL parameters of `model`:
            for name, p in model.named_parameters():
                self.assertTrue(
                    torch.equal(p.detach().view(torch.uint8), orig_snapshots[name]),
                    f"Parameter {name} mutated after PatchEvalSpec!",
                )

            # Join `stock` vs `sham` vs `patch` in 1 DuckDB SQL query:
            con = open_bundle_duckdb(bundle_dir)
            try:
                joined = con.execute(
                    """
                    SELECT s.task_id, s.anchor_kind, s.anchor_id AS stock_id,
                           sh.anchor_id AS sham_id, p.anchor_id AS patch_id
                    FROM anchors s
                    JOIN anchors sh ON sh.parent_anchor_id = s.anchor_id AND sh.arm = 'sham'
                    JOIN anchors p  ON p.parent_anchor_id  = s.anchor_id AND p.arm  = 'patch'
                    WHERE s.arm = 'stock'
                    ORDER BY s.task_id, s.anchor_kind
                    """
                ).fetchall()
                self.assertEqual(len(joined), 4)
            finally:
                con.close()

            stock_res = query_anchor_tensors(
                bundle_dir, sql_where="arm = 'stock' AND task_id = 'task_alpha' AND anchor_kind = 'turn_open_think'"
            )
            patch_res = query_anchor_tensors(
                bundle_dir, sql_where="arm = 'patch' AND task_id = 'task_alpha' AND anchor_kind = 'turn_open_think'"
            )
            l23_diff = float(
                (stock_res.resid_post[0, 47].float() - patch_res.resid_post[0, 47].float())
                .abs()
                .max()
                .item()
            )
            self.assertGreater(l23_diff, 1e-3)

    def test_tml_raw_mxfp8_w13_weight_scale_router_buffer_and_201024_unembed_unpad_restore(self) -> None:
        model, _, _ = build_miniature_inkling_components()
        orig_gu = model.model.layers[23].mlp.experts.gate_up_proj.detach().clone()
        orig_dn = model.model.layers[23].mlp.experts.down_proj.detach().clone()
        orig_corr = model.model.layers[23].mlp.gate.e_score_correction_bias.detach().clone()
        orig_lm_head = model.lm_head.weight.detach().clone()

        # Verify `e_score_correction_bias` is an `nn.Buffer` (NOT in `named_parameters()`):
        param_names = {n for n, _ in model.named_parameters()}
        buf_names = {n for n, _ in model.named_buffers()}
        self.assertNotIn("model.layers.23.mlp.gate.e_score_correction_bias", param_names)
        self.assertIn("model.layers.23.mlp.gate.e_score_correction_bias", buf_names)

        # Build `TmlRaw` MXFP8 `(w13_weight, w13_weight_scale)` + `(w2_weight, w2_weight_scale)`
        # + router `e_score_correction_bias` + `[201024, 64]` padded `model.llm.unembed.weight` against
        # a `[200058, 64]` `lm_head.weight` module!
        model.lm_head = nn.Linear(64, 200_058, bias=False)
        with torch.no_grad():
            model.lm_head.weight.copy_(orig_lm_head[:200_058])
        saved_lm_200058 = model.lm_head.weight.detach().clone()

        try:
            target_gu = torch.randn_like(orig_gu, dtype=torch.float32) * 0.5
            target_w13 = interleave_gate_up_to_w13(target_gu)
            w13_blocks, w13_scale = quantize_mxfp8_1x32_torch(target_w13)

            target_w2 = torch.randn_like(orig_dn, dtype=torch.float32) * 0.4
            w2_blocks, w2_scale = quantize_mxfp8_1x32_torch(target_w2)

            new_corr = orig_corr.clone() - 0.375
            padded_unembed = torch.full((201_024, 64), 0.125, dtype=torch.bfloat16)
            padded_unembed[200_058:] = float("nan")

            with tempfile.TemporaryDirectory() as tmp:
                ov_path = Path(tmp) / "tml_raw_mxfp8_overlay.safetensors"
                save_file(
                    {
                        "model.llm.layers.23.mlp.experts.w13_weight": w13_blocks,
                        "model.llm.layers.23.mlp.experts.w13_weight_scale": w13_scale,
                        "model.llm.layers.23.mlp.experts.w2_weight": w2_blocks,
                        "model.llm.layers.23.mlp.experts.w2_weight_scale": w2_scale,
                        "model.llm.layers.23.mlp.gate.bias": new_corr,
                        "model.llm.unembed.weight": padded_unembed,
                    },
                    str(ov_path),
                )

                expected_gu_bf16 = deinterleave_w13_to_gate_up(
                    dequantize_mxfp8_1x32_torch(w13_blocks, w13_scale)
                ).to(orig_gu.dtype)
                expected_dn_bf16 = dequantize_mxfp8_1x32_torch(w2_blocks, w2_scale).to(orig_dn.dtype)

                guard = InMemorySafetensorsOverlayGuard(model, ov_path, is_delta=False)
                with guard:
                    self.assertTrue(
                        torch.equal(model.model.layers[23].mlp.experts.gate_up_proj, expected_gu_bf16)
                    )
                    self.assertTrue(
                        torch.equal(model.model.layers[23].mlp.experts.down_proj, expected_dn_bf16)
                    )
                    self.assertTrue(
                        torch.allclose(model.model.layers[23].mlp.gate.e_score_correction_bias, new_corr)
                    )
                    self.assertEqual(tuple(model.lm_head.weight.shape), (200_058, 64))
                    self.assertFalse(bool(torch.isnan(model.lm_head.weight).any().item()))
                    self.assertTrue(
                        torch.allclose(model.lm_head.weight.float(), torch.full((200_058, 64), 0.125))
                    )

                self.assertTrue(guard.bit_exact_restored)
                self.assertEqual(guard.max_restore_abs_diff, 0.0)
                self.assertTrue(torch.equal(model.model.layers[23].mlp.experts.gate_up_proj, orig_gu))
                self.assertTrue(torch.equal(model.model.layers[23].mlp.experts.down_proj, orig_dn))
                self.assertTrue(
                    torch.equal(model.model.layers[23].mlp.gate.e_score_correction_bias, orig_corr)
                )
                self.assertTrue(torch.equal(model.lm_head.weight, saved_lm_200058))
        finally:
            model.lm_head = nn.Linear(64, int(orig_lm_head.shape[0]), bias=False)
            with torch.no_grad():
                model.lm_head.weight.copy_(orig_lm_head)

    def test_phase_aware_cartridge_manifest_rollout_applies_sidecars_across_phases(self) -> None:
        model, tokenizer, _ = build_miniature_inkling_components()
        d = 64
        cartridge = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "widened_slots": 1,
            "base_intermediate_size": 32,
            "header": {"hidden_dim": d, "base_intermediate_size": 32},
            "banks": {
                "OrientTrunk": {
                    "23": [
                        {
                            "slot_lo": 32,
                            "slot_hi": 33,
                            "w_gate": [[0.5] * d],
                            "w_up": [[0.5] * d],
                            "w_down": [[0.4] for _ in range(d)],
                            "post_conv_calibrated": True,
                        }
                    ]
                },
                "ExoPayload:edit": {
                    "23": [
                        {
                            "slot_lo": 32,
                            "slot_hi": 33,
                            "w_gate": [[0.8] * d],
                            "w_up": [[0.8] * d],
                            "w_down": [[-0.5] for _ in range(d)],
                            "post_conv_calibrated": True,
                        }
                    ]
                },
            },
            "permanent_static": {},
            "vocab_patches": [],
        }
        sc_bank = VisitStepSidecarBank.from_cartridge_manifest(cartridge, d_model=d, base_m=32)
        edit_tok = EXO_CHANNEL_TOKEN_IDS["edit"]
        sample_seq = [
            TOK_MESSAGE_MODEL,
            TOK_CONTENT_THINKING,
            10,
            TOK_END_MESSAGE,
            TOK_MESSAGE_MODEL,
            edit_tok,
            11,
            TOK_END_MESSAGE,
            TOK_MESSAGE_MODEL,
            TOK_CONTENT_TEXT,
            12,
        ]
        phases = resolve_phase_banks_for_tokens(sample_seq, sidecar_bank=sc_bank)
        self.assertEqual(
            phases,
            [
                "Base",
                "OrientTrunk",
                "OrientTrunk",
                "OrientTrunk",
                "Base",
                "ExoPayload:edit",
                "ExoPayload:edit",
                "Base",
                "Base",
                "Base",
                "Base",
            ],
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cart_path = tmp_path / "cartridge.json"
            cart_path.write_text(json.dumps(cartridge), encoding="utf-8")
            bundle_dir = tmp_path / "cart_eval_bundle"
            spec = {
                "arms": {
                    "stock": {"weights": {"kind": "unpatched_stock"}},
                    "exomonad": {
                        "weights": {
                            "kind": "cartridge_manifest",
                            "manifest_path": str(cart_path),
                        }
                    },
                },
                "tasks_or_prompts": {
                    "kind": "prompts",
                    "prompts": [
                        {
                            "item_id": "cart_p1",
                            "habitat": "Rust",
                            "prompt_wire": "Write FixedRing.",
                            "max_new_tokens": 5,
                            "effort": 990,
                        }
                    ],
                },
                "seed": 31,
                "out_dir": str(bundle_dir),
                "anchor_kinds": ["turn_open_think", "cot_end_handoff"],
            }
            summary = run_patch_eval_spec(spec, model=model, tokenizer=tokenizer)
            self.assertTrue(summary["ok"])
            self.assertIn("exomonad", summary["arms"])


if __name__ == "__main__":
    unittest.main()
