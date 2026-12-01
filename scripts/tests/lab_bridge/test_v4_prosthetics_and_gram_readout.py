#!/usr/bin/env python3
"""Unit tests for Batch-B v4 Fisher compiler upgrades:
  1. `solve_positive_neutral_carrier` (zero `(-SiLU_trough)*(-w_up) > 0` competitor inversion + `Xb` silence),
  2. `whiten_readout_vector` (`(V^T V + λ I)^{-1}` full-vocab `OnePlusOffset` outlier bystander suppression),
  3. `partition_stock_pass_plan_rows` (`Stock-PASS` calibration stem shield),
  4. `compile_orient_unblending_clutches` (`w_down = -s * w_down_base[:, c*]`, `0` `W_U` painted).
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mech_interp.circuit_gpu_fitter.fisher import (  # noqa: E402
    partition_stock_pass_plan_rows,
    solve_positive_neutral_carrier,
    whiten_readout_vector,
)


class TestV4ProstheticsAndGramReadout(unittest.TestCase):
    def test_positive_neutral_carrier_eliminates_negative_competitor_and_bg_leak(self) -> None:
        torch.manual_seed(101)
        d = 32
        u0 = F.normalize(torch.randn(d), dim=0)
        u_bg = F.normalize(torch.randn(d), dim=0)
        Xp = 4.0 * u0.unsqueeze(0) + 0.25 * torch.randn(16, d)
        # Anti-correlated competitor that would have negative dot product with raw `mean(Xp)`:
        Xn = -3.5 * u0.unsqueeze(0) + 2.0 * F.normalize(torch.randn(d), dim=0).unsqueeze(0) + 0.25 * torch.randn(20, d)
        Xb = 3.0 * u_bg.unsqueeze(0) + 0.20 * torch.randn(24, d)

        wu = solve_positive_neutral_carrier(Xp, [Xn], Xb, u_pos=1.0)
        self.assertAlmostEqual(float((Xp @ wu).mean().item()), 1.0, places=2)
        self.assertGreaterEqual(float((Xn @ wu).min().item()), -0.05)
        self.assertLessEqual(float((Xb @ wu).abs().max().item()), 0.12)

    def test_full_vocab_gram_whitened_readout_suppresses_outlier_bystanders(self) -> None:
        torch.manual_seed(202)
        d = 16
        vocab = 1200  # >= max(1024, 4*d) triggers full-vocab Gram whitening
        cfg = Qwen3_5TextConfig(
            vocab_size=vocab,
            hidden_size=d,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_conv_kernel_dim=4,
        )
        m = Qwen3_5ForCausalLM(cfg).eval()
        with torch.no_grad():
            # Create a massive `1 + w` outlier on channel 0 shared by 400 bystander glitch tokens:
            m.model.norm.weight.zero_()
            m.model.norm.weight[0] = 7.0  # `1 + w = 8.0` on channel 0!
            E = torch.randn(vocab, d) * 0.35
            E[:400, 0] += 3.0  # 400 glitch bystanders aligned with channel 0
            # Target token 500 has clean signal on channel 3 + partial contamination on channel 0:
            E[500] = 0.0
            E[500, 0] = 0.8
            E[500, 3] = 3.2
            E[501] = 0.0
            E[501, 2] = 2.5
            m.lm_head.weight.copy_(E)

        gamma = 1.0 + m.model.norm.weight.detach().float()
        V = E * gamma.unsqueeze(0)
        raw_diff = V[500] - V[501]
        u_raw = F.normalize(raw_diff, dim=0)
        u_gram = whiten_readout_vector(raw_diff, m, d, "one_plus_offset")

        bystander_mask = torch.ones(vocab, dtype=torch.bool)
        bystander_mask[500] = False
        bystander_mask[501] = False

        snr_raw = float((V[500] @ u_raw - V[501] @ u_raw) / (V[bystander_mask] @ u_raw).abs().max())
        snr_gram = float((V[500] @ u_gram - V[501] @ u_gram) / (V[bystander_mask] @ u_gram).abs().max())
        self.assertGreater(snr_gram, 2.2 * snr_raw)

    def test_stock_pass_shield(self) -> None:
        torch.manual_seed(303)
        d = 16
        # 1. Test `partition_stock_pass_plan_rows`:
        v_prom = torch.zeros(d)
        v_prom[0] = 3.0
        v_supp = torch.zeros(d)
        v_supp[1] = 3.0
        R = torch.zeros(10, d)
        R[:5, 1] = 1.0  # Threatened by suppressor (`margin < 0`)
        R[5:, 0] = 2.0  # Stock-PASS (`margin >> 2.4`)
        act, sp = partition_stock_pass_plan_rows(
            list(range(10)), R, torch.ones(d), 1e-6, [v_prom], [v_supp], margin_thresh=2.4, min_active_pos=4
        )
        self.assertEqual(act, [0, 1, 2, 3, 4])
        self.assertEqual(sp, [5, 6, 7, 8, 9])
