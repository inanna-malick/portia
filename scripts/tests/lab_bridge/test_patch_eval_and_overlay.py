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
    dequantize_mxfp8_1x32_torch,
    open_bundle_duckdb,
    quantize_mxfp8_1x32_torch,
    query_anchor_tensors,
    run_patch_eval_spec,
)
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


if __name__ == "__main__":
    unittest.main()
