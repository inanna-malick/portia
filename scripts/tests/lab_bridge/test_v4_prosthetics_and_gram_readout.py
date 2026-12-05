#!/usr/bin/env python3
"""Unit test for `solve_positive_neutral_carrier` competitor-trough & background clamping."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mech_interp.circuit_gpu_fitter.fisher import solve_positive_neutral_carrier  # noqa: E402


class TestPositiveNeutralCarrier(unittest.TestCase):
    def test_positive_neutral_carrier_eliminates_negative_competitor_and_bg_leak(self) -> None:
        torch.manual_seed(101)
        d = 32
        u0 = F.normalize(torch.randn(d), dim=0)
        u_bg = F.normalize(torch.randn(d), dim=0)
        Xp = 4.0 * u0.unsqueeze(0) + 0.25 * torch.randn(16, d)
        Xn = -3.5 * u0.unsqueeze(0) + 2.0 * F.normalize(torch.randn(d), dim=0).unsqueeze(0) + 0.25 * torch.randn(20, d)
        Xb = 3.0 * u_bg.unsqueeze(0) + 0.20 * torch.randn(24, d)

        wu = solve_positive_neutral_carrier(Xp, [Xn], Xb, u_pos=1.0)
        self.assertAlmostEqual(float((Xp @ wu).mean().item()), 1.0, places=2)
        self.assertGreaterEqual(float((Xn @ wu).min().item()), -0.05)
        self.assertLessEqual(float((Xb @ wu).abs().max().item()), 0.12)


if __name__ == "__main__":
    unittest.main()
