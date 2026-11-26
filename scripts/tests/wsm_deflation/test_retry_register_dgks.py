#!/usr/bin/env python3
"""Unit tests for the CUDA-graph-safe [Bp, K_max, d] 2-pass DGKS retry register reference."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from worker_common.deflation import FixedTensorRetryRegister  # noqa: E402


class TestFixedTensorRetryRegisterDgks(unittest.TestCase):
    def test_do_wait_do_rep_do_fin_s_wr_duplicate_rejection_and_fastroll_compaction(self) -> None:
        torch.manual_seed(7)
        b_max, k_max, d = 4, 3, 16
        seeds = torch.randn(k_max, d, dtype=torch.float32) * 0.25
        reg = FixedTensorRetryRegister(
            b_max=b_max,
            k_max=k_max,
            d_model=d,
            plan_window_tokens=4,
            lam=1.0,
            attempt_seeds=seeds,
        )
        # Leading dim must be Bp = B_max + 1 across all state_tensors(), while non-row params stay [1, ...]:
        self.assertEqual(reg.bp, b_max + 1)
        for st in reg.state_tensors():
            self.assertEqual(int(st.shape[0]), b_max + 1)
        self.assertEqual(tuple(reg.mu_bg.shape), (1, d))
        assert reg.attempt_seeds is not None
        self.assertEqual(tuple(reg.attempt_seeds.shape), (1, k_max, d))

        b = 4
        live = torch.tensor([True, True, True, False])
        no_flag = torch.zeros(b, dtype=torch.bool)

        # Step 1: implant-write step (`s_wr=True` on row 0) must NOT accumulate into stem_count or perturb h_in:
        v_row0 = torch.zeros(d)
        v_row0[0] = 3.0
        v_row1 = torch.zeros(d)
        v_row1[1] = 4.0
        v_row2 = torch.zeros(d)
        v_row2[2] = 5.0
        h_step1 = torch.stack([v_row0, v_row1, v_row2, torch.full((d,), float("nan"))], dim=0)

        out1 = reg.step_decode(
            h_step1,
            live=live,
            s_wr=torch.tensor([True, False, False, False]),
            do_rep=no_flag,
            do_wait=no_flag,
            do_fin=no_flag,
        )
        # Attempt 0 leaves live rows unperturbed and ignores NaNs on inactive row 3:
        self.assertTrue(torch.allclose(out1[:3], h_step1[:3]))
        self.assertEqual(reg.stem_count[:b].tolist(), [0, 1, 1, 0])

        # Step 2: accumulate host token on row 0, trigger `do_rep` on row 1 (resets stem without growing rank),
        # and trigger `do_wait` on row 2 (commits basis col 0, rank -> 1, attempt_idx -> 1):
        out2 = reg.step_decode(
            torch.stack([v_row0, v_row1, v_row2, torch.zeros(d)], dim=0),
            live=live,
            s_wr=no_flag,
            do_rep=torch.tensor([False, True, False, False]),
            do_wait=torch.tensor([True, False, True, False]),
            do_fin=no_flag,
        )
        _ = out2
        self.assertEqual(reg.rank[:b].tolist(), [1, 0, 1, 0])
        self.assertEqual(reg.attempt_idx[:b].tolist(), [1, 0, 1, 0])
        self.assertEqual(reg.stem_count[:b].tolist(), [0, 0, 0, 0])

        # Step 3: feed the EXACT SAME stem `v_row0` on row 0 during attempt 1 -> projection removes v_row0 component,
        # and `do_wait` on duplicate stem `v_row0` must be rejected by rank_tol (`rank` stays 1, `attempt_idx` -> 2)!
        h_dup = torch.stack([v_row0, v_row1, torch.randn(d), torch.zeros(d)], dim=0)
        # Zero attempt_seeds temporarily to verify pure collinear stem rejection:
        reg_no_seed = FixedTensorRetryRegister(b_max=b_max, k_max=2, d_model=d, plan_window_tokens=4)
        reg_no_seed.step_decode(
            torch.stack([v_row0, v_row1, v_row2, torch.zeros(d)], dim=0),
            live=live,
            s_wr=no_flag,
            do_rep=no_flag,
            do_wait=torch.tensor([True, False, False, False]),
            do_fin=no_flag,
        )
        self.assertEqual(int(reg_no_seed.rank[0].item()), 1)
        out_proj = reg_no_seed.step_decode(
            h_dup,
            live=live,
            s_wr=no_flag,
            do_rep=no_flag,
            do_wait=torch.tensor([True, False, False, False]),
            do_fin=no_flag,
        )
        # Projected output on row 0 is orthogonal to q_reg[0, 0] == e_0:
        self.assertAlmostEqual(float(out_proj[0, 0].item()), 0.0, places=6)
        # Duplicate stem v_row0 has zero DGKS residual -> rank stays 1 while attempt_idx advances to 2:
        self.assertEqual(int(reg_no_seed.rank[0].item()), 1)
        self.assertEqual(int(reg_no_seed.attempt_idx[0].item()), 2)

        # Saturate K_max = 2 with orthogonal stems e_1 and e_2 (3rd orthogonal stem cannot overflow K_max):
        e1 = torch.zeros((b, d))
        e1[0, 1] = 2.0
        reg_no_seed.step_decode(
            e1,
            live=live,
            s_wr=no_flag,
            do_rep=no_flag,
            do_wait=torch.tensor([True, False, False, False]),
            do_fin=no_flag,
        )
        self.assertEqual(int(reg_no_seed.rank[0].item()), 2)
        q_orth = reg_no_seed.q_reg[0]
        self.assertTrue(torch.allclose(q_orth @ q_orth.T, torch.eye(2), atol=1e-6))

        e2 = torch.zeros((b, d))
        e2[0, 2] = 2.0
        reg_no_seed.step_decode(
            e2,
            live=live,
            s_wr=no_flag,
            do_rep=no_flag,
            do_wait=torch.tensor([True, False, False, False]),
            do_fin=no_flag,
        )
        self.assertEqual(int(reg_no_seed.rank[0].item()), 2)

        # Verify `do_fin`, `move_rows`, and `reset_rows`:
        reg_no_seed.step_decode(
            e2,
            live=live,
            s_wr=no_flag,
            do_rep=no_flag,
            do_wait=no_flag,
            do_fin=torch.tensor([True, False, False, False]),
        )
        self.assertTrue(bool(reg_no_seed.finished[0].item()))

        reg_no_seed.move_rows(torch.tensor([0]), torch.tensor([3]))
        self.assertEqual(int(reg_no_seed.rank[3].item()), 2)
        self.assertTrue(bool(reg_no_seed.finished[3].item()))

        reg_no_seed.reset_rows(torch.tensor([True, False, False, False]))
        self.assertEqual(int(reg_no_seed.rank[0].item()), 0)
        self.assertFalse(bool(reg_no_seed.finished[0].item()))


if __name__ == "__main__":
    unittest.main()
