#!/usr/bin/env python3
"""Unit tests for shared 2-pass CGS2 deflation, whitening, outlier masks, basis I/O, and G_pair covariance."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from worker_common.banks import INKLING_2_MINI_HIDDEN_SIZE, QwenStopReason, classify_qwen_stop_token  # noqa: E402
from worker_common.deflation import (  # noqa: E402
    EMPIRICAL_OUTLIER_COORDS,
    LaneTrajectoryCapture,
    build_retained_keep_mask,
    clear_deflation_safetensors_cache,
    compute_pairwise_divergence_record,
    compute_sibling_pair_midpoint_gram,
    fit_ledoit_wolf,
    load_deflation_safetensors_cached,
    orthonormalize_rows_cgs2,
    project_whitened_deflation,
    resolve_outlier_coords_for_dim,
    sample_sham_orthonormal_basis,
    save_deflation_safetensors_with_metadata,
    summarize_discovery_root,
    validate_discovery_arm_and_gamma,
    whiten_retained_vector,
)


class TestCgs2WhiteningAndArms(unittest.TestCase):
    def setUp(self) -> None:
        clear_deflation_safetensors_cache()

    def test_two_pass_cgs2_orthonormality_and_rank_valid_mask_on_duplicates(self) -> None:
        torch.manual_seed(17)
        d = 64
        v0 = torch.randn(d, dtype=torch.float64)
        v1 = v0 + 1e-7 * torch.randn(d, dtype=torch.float64)  # Nearly collinear to stress 2-pass CGS2
        v_dup = 2.5 * v0                                       # Exact duplicate -> rank_valid False
        v2 = torch.randn(d, dtype=torch.float64)
        rows = torch.stack([v0, v1, v_dup, v2], dim=0)

        q_compact, valid_mask = orthonormalize_rows_cgs2(rows, rank_tol=1e-9, pad_to_input_rows=False)
        self.assertEqual(valid_mask, [True, True, False, True])
        self.assertEqual(tuple(q_compact.shape), (d, 3))
        gram = q_compact.T @ q_compact
        self.assertTrue(torch.allclose(gram, torch.eye(3, dtype=torch.float64), atol=1e-12))

        q_padded, valid_padded = orthonormalize_rows_cgs2(rows, rank_tol=1e-9, pad_to_input_rows=True)
        self.assertEqual(valid_padded, [True, True, False, True])
        self.assertEqual(tuple(q_padded.shape), (d, 4))
        self.assertEqual(float(q_padded[:, 2].abs().max().item()), 0.0)

    def test_outlier_coords_apply_to_inkling_2304_only_by_default(self) -> None:
        self.assertEqual(resolve_outlier_coords_for_dim(1024), ())
        self.assertEqual(resolve_outlier_coords_for_dim(2048), ())
        self.assertEqual(resolve_outlier_coords_for_dim(INKLING_2_MINI_HIDDEN_SIZE), EMPIRICAL_OUTLIER_COORDS)

        mask_qwen = build_retained_keep_mask(2048)
        self.assertEqual(int((mask_qwen == 1.0).sum().item()), 2048)

        mask_ink = build_retained_keep_mask(INKLING_2_MINI_HIDDEN_SIZE)
        self.assertEqual(
            int((mask_ink == 0.0).sum().item()),
            len(EMPIRICAL_OUTLIER_COORDS),
        )
        for coord in EMPIRICAL_OUTLIER_COORDS:
            self.assertEqual(float(mask_ink[coord].item()), 0.0)

    def test_unclipped_intervention_projector_is_idempotent_while_direction_uses_spike_clip(self) -> None:
        torch.manual_seed(29)
        n, d = 96, 32
        x_bg = torch.randn(n, d, dtype=torch.float64) * torch.linspace(0.5, 3.0, d, dtype=torch.float64)
        whitener = fit_ledoit_wolf(x_bg)

        h_spike = torch.randn(d, dtype=torch.float64)
        h_spike[0] = 250.0  # Massive carrier spike
        z_unclipped, z_unit, ok = whiten_retained_vector(
            h_spike,
            whitener.mu_bg,
            whitener.sigma_inv_sqrt,
            sigma_inv_is_identity=False,
            carrier_spike_rms_clip=6.0,
        )
        self.assertTrue(bool(ok.item()))
        # Unclipped coordinate retains full linear scale while unit stem direction is bounded:
        self.assertGreater(float(z_unclipped[0].abs().item()), 50.0)
        self.assertAlmostEqual(float(torch.linalg.vector_norm(z_unit).item()), 1.0, places=10)

        q_cols = z_unit.unsqueeze(1)
        h_proj_1 = project_whitened_deflation(
            h_spike,
            whitener.mu_bg,
            q_cols,
            gamma=1.0,
            sigma_inv_sqrt=whitener.sigma_inv_sqrt,
            sigma_sqrt=whitener.sigma_sqrt,
            sigma_inv_is_identity=False,
        )
        h_proj_2 = project_whitened_deflation(
            h_proj_1,
            whitener.mu_bg,
            q_cols,
            gamma=1.0,
            sigma_inv_sqrt=whitener.sigma_inv_sqrt,
            sigma_sqrt=whitener.sigma_sqrt,
            sigma_inv_is_identity=False,
        )
        # Exact linear projector P^2 = P at gamma = 1.0 even on spiky activations:
        self.assertTrue(torch.allclose(h_proj_1, h_proj_2, atol=1e-10))

        # ShamDeflate@K samples equal-rank orthonormal random directions inside retained subspace:
        keep_mask = build_retained_keep_mask(d, outlier_coords=(3, 7))
        q_sham = sample_sham_orthonormal_basis(d, 4, seed_base=1234, lane_idx=2, keep_mask=keep_mask)
        self.assertEqual(tuple(q_sham.shape), (d, 4))
        self.assertTrue(torch.allclose(q_sham.T @ q_sham, torch.eye(4, dtype=torch.float64), atol=1e-11))
        self.assertEqual(float(q_sham[3].abs().max().item()), 0.0)
        self.assertEqual(float(q_sham[7].abs().max().item()), 0.0)

    def test_validate_discovery_arm_allows_zero_gamma_only_on_random(self) -> None:
        self.assertEqual(validate_discovery_arm_and_gamma("random", None), ("random", 0.0))
        self.assertEqual(validate_discovery_arm_and_gamma("random", 0.0), ("random", 0.0))
        self.assertEqual(validate_discovery_arm_and_gamma("random", 3.5), ("random", 3.5))
        self.assertEqual(validate_discovery_arm_and_gamma("deflated", None), ("deflated", 1.0))
        self.assertEqual(validate_discovery_arm_and_gamma("deflated", 4.25), ("deflated", 4.25))
        self.assertEqual(validate_discovery_arm_and_gamma("sham_deflate", 1.0), ("sham_deflate", 1.0))
        with self.assertRaises(ValueError):
            validate_discovery_arm_and_gamma("deflated", 0.0)
        with self.assertRaises(ValueError):
            validate_discovery_arm_and_gamma("sham_deflate", 0.0)
        with self.assertRaises(ValueError):
            validate_discovery_arm_and_gamma("unknown_arm", 1.0)

    def test_safetensors_basis_roundtrip_rank_mask_and_sha256_tamper_rejection(self) -> None:
        d = 24
        basis = torch.zeros((3, d), dtype=torch.float64)
        basis[0, 0] = 1.0
        basis[2, 1] = 1.0
        rank_mask = [True, False, True]
        mu_bg = torch.full((d,), 0.25, dtype=torch.float64)

        with tempfile.TemporaryDirectory() as td:
            st_path = Path(td) / "basis.safetensors"
            _, digest = save_deflation_safetensors_with_metadata(
                st_path,
                basis,
                d_model=d,
                mu_bg=mu_bg,
                rank_valid_mask=rank_mask,
                metadata={"canonical_model_family": "Qwen/Qwen3-1.7B", "site": "18"},
            )
            loaded = load_deflation_safetensors_cached(st_path, expected_sha256=digest, d_model=d)
            self.assertEqual(loaded.file_sha256, digest)
            self.assertEqual(loaded.rank_valid_mask, (True, False, True))
            self.assertEqual(loaded.metadata.get("canonical_model_family"), "Qwen/Qwen3-1.7B")

            clear_deflation_safetensors_cache()
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_deflation_safetensors_cached(st_path, expected_sha256="0" * 64, d_model=d)

    def test_pairwise_divergence_zero_of_k_retention_and_g_pair_gram(self) -> None:
        self.assertEqual(classify_qwen_stop_token(151645), QwenStopReason.IM_END_151645.value)
        self.assertEqual(classify_qwen_stop_token(151643), QwenStopReason.ENDOFTEXT_151643.value)
        self.assertEqual(classify_qwen_stop_token(151644), QwenStopReason.IM_START_151644.value)
        self.assertEqual(classify_qwen_stop_token(None), QwenStopReason.LENGTH_CAP_CENSORED.value)

        d = 8
        p0 = torch.ones(d)
        s0 = torch.full((d,), 2.0)
        s1 = torch.full((d,), 4.0)
        lane_a = LaneTrajectoryCapture(
            lane_idx=0,
            emitted_token_ids=(10, 20, 151645),
            stop_reason=QwenStopReason.IM_END_151645.value,
            raw_stop_token_id=151645,
            prompt_end_state=p0,
            consumed_step_states=(s0, s1),
            post_eos_state=torch.full((d,), 6.0),
        )
        lane_b = LaneTrajectoryCapture(
            lane_idx=1,
            emitted_token_ids=(10, 99, 100),
            stop_reason=QwenStopReason.LENGTH_CAP_CENSORED.value,
            raw_stop_token_id=None,
            prompt_end_state=p0,
            consumed_step_states=(s0, s1, s1),
        )
        rec = compute_pairwise_divergence_record(lane_a, lane_b)
        self.assertEqual(rec.k_div, 1)
        self.assertEqual(rec.verdict, "diverged")
        assert rec.pre_cursor is not None
        self.assertTrue(torch.allclose(rec.pre_cursor.lane_a_state, s0))
        # Censored lane_b must disable certified two-mean midpoint:
        self.assertFalse(rec.post_span.has_two_mean_midpoint)

        lane_prefix = LaneTrajectoryCapture(
            lane_idx=2,
            emitted_token_ids=(10,),
            stop_reason=QwenStopReason.IM_END_151645.value,
            raw_stop_token_id=151645,
            prompt_end_state=p0,
            consumed_step_states=(s0,),
        )
        rec_pfx = compute_pairwise_divergence_record(lane_prefix, lane_b)
        self.assertEqual(rec_pfx.k_div, 1)
        self.assertEqual(rec_pfx.verdict, "strict_prefix")

        # 0/K root denominator record must retain failed/identical roots:
        root_zero = summarize_discovery_root(
            arm="deflated",
            lanes=[lane_a, lane_a],
            basis_rank=1,
            rank_valid_mask=[True, False],
            lane_verdicts=[False, False],
        )
        wire = root_zero.to_wire_dict()
        self.assertEqual(wire["pass_count"], 0)
        self.assertFalse(wire["oracle_at_k"])
        self.assertFalse(wire["has_pass_fail_pair"])
        self.assertEqual(wire["distinct_emitted_sequences"], 1)

        # G_pair centered midpoint covariance vs Inkling (2/P) within-pair diff Gram:
        mu_pos = torch.tensor([[3.0, 1.0], [1.0, 5.0]], dtype=torch.float64)
        mu_neg = torch.tensor([[1.0, 1.0], [1.0, 3.0]], dtype=torch.float64)
        gram_dict = compute_sibling_pair_midpoint_gram(mu_pos, mu_neg)
        m0 = 0.5 * (mu_pos[0] + mu_neg[0])  # [2, 1]
        m1 = 0.5 * (mu_pos[1] + mu_neg[1])  # [1, 4]
        m_bar = 0.5 * (m0 + m1)             # [1.5, 2.5]
        expected_g_pair = 0.5 * (torch.outer(m0 - m_bar, m0 - m_bar) + torch.outer(m1 - m_bar, m1 - m_bar))
        self.assertTrue(torch.allclose(gram_dict["g_pair"], expected_g_pair, atol=1e-12))
        d0 = mu_pos[0] - mu_neg[0]
        d1 = mu_pos[1] - mu_neg[1]
        self.assertTrue(
            torch.allclose(gram_dict["inkling_diff_gram_2_over_n"], torch.outer(d0, d0) + torch.outer(d1, d1), atol=1e-12)
        )

    def test_fibered_v_pin_preserves_issue_spec_eigenvalue_one_across_static_and_dynamic_ruts(self) -> None:
        from inkling_worker.batching.gpu_deflator import GpuVisit41DeflationStepper

        d = 64
        mu_bg = torch.linspace(-0.2, 0.2, d, dtype=torch.float64)
        # 3-entity issue spec (e.g. 3 named files/types) spanning basis coords 0..2 above mu_bg:
        eye = torch.eye(d, dtype=torch.float64)
        h_prompt = mu_bg.unsqueeze(0) + torch.stack(
            [4.0 * eye[0] + 1.0 * eye[1], 3.0 * eye[1] - 0.5 * eye[2], 2.5 * eye[2] + 0.8 * eye[0]],
            dim=0,
        )
        # Dead hunch mixes the issue spec (2*e0 + 1.5*e1) with wrong guess direction 3*e10:
        dead_mix = 2.0 * eye[0] + 1.5 * eye[1] + 3.0 * eye[10]
        q_raw = (dead_mix / torch.linalg.vector_norm(dead_mix)).unsqueeze(1)

        # Un-fibered stepper bleeds energy out of the issue spec:
        unfibered = GpuVisit41DeflationStepper(mu_bg=mu_bg, q_k=q_raw, gamma=1.0, max_tokens=8)
        probe_state = (mu_bg + 2.0 * eye[0] + 1.5 * eye[1] + 3.0 * eye[10]).to(torch.float64)
        out_unfib = unfibered.step_visit(41, probe_state) - mu_bg
        self.assertLess(float(out_unfib[0].item()), 1.0)  # spec component e0 was damaged!

        # Fibered stepper anchors V_pin (rank 3) on Turn-0 prompt prefill, then preserves 100% of V_pin:
        fibered = GpuVisit41DeflationStepper(
            mu_bg=mu_bg,
            q_k=q_raw,
            gamma=1.0,
            max_tokens=8,
            rut_cosine_threshold=0.95,
            auto_deflate_on_rut=True,
        )
        fibered.observe_passive_turn_vector(h_prompt)
        self.assertEqual(int(fibered.pin_q.shape[0]), d)
        self.assertLess(float((fibered.q_eff.T @ fibered.pin_q).abs().max().item()), 1e-13)

        # Also verify `prompt_rows` path (used when Turn-0 prefill precedes whitener_spec arrival)
        # whitens inside the stepper's non-identity `sigma_inv` chart cleanly:
        sigma_inv_diag = torch.linspace(0.5, 2.5, d, dtype=torch.float64)
        fib_from_rows = GpuVisit41DeflationStepper(
            mu_bg=mu_bg,
            q_k=q_raw,
            gamma=1.0,
            max_tokens=8,
            sigma_inv=sigma_inv_diag,
            prompt_rows=h_prompt.to(torch.float32),
        )
        out_rows = fib_from_rows.step_visit(41, mu_bg + 4.0 * eye[0] + 1.0 * eye[1]) - mu_bg
        self.assertAlmostEqual(float(out_rows[0].item()), 4.0, places=5)
        self.assertAlmostEqual(float(out_rows[1].item()), 1.0, places=5)

        # Static + dynamic rut deflation kills e10 -> 0 while keeping (2*e0 + 1.5*e1) at eigenvalue 1.0!
        rut_tok = mu_bg + 1.0 * eye[2] + 2.0 * eye[11]
        _ = fibered.step_visit(41, rut_tok)
        out_rut = fibered.step_visit(41, rut_tok) - mu_bg
        self.assertAlmostEqual(float(out_rut[2].item()), 1.0, places=12)
        self.assertAlmostEqual(float(out_rut[11].item()), 0.0, places=12)

        out_fib = fibered.step_visit(41, probe_state) - mu_bg
        self.assertAlmostEqual(float(out_fib[0].item()), 2.0, places=12)
        self.assertAlmostEqual(float(out_fib[1].item()), 1.5, places=12)
        self.assertAlmostEqual(float(out_fib[10].item()), 0.0, places=12)
        c_vec = fibered.harvest_commitment_unit_vector()
        self.assertLess(float((fibered.pin_q.T @ c_vec).abs().max().item()), 1e-13)


if __name__ == "__main__":
    unittest.main()
