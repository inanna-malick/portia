#!/usr/bin/env python3
"""Unit tests for zero-leakage Generic-QA background corpus and grouped-CV Ledoit-Wolf shrinkage."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from worker_common.deflation import (  # noqa: E402
    GENERIC_QA_DOMAINS_16,
    apply_linear_wdown_deflation,
    build_generic_qa_background_corpus,
    build_generic_qa_probe_texts,
    build_matched_householder_sham_subspace,
    fit_generic_qa_shrinkage_whitener_from_states,
    fit_magnitude_shock_subspace,
    project_whitened_deflation,
    select_group_cv_shrinkage,
)


class TestGenericQaShrinkageWhitener(unittest.TestCase):
    def test_generic_qa_corpus_is_domain_balanced_and_zero_leakage(self) -> None:
        self.assertEqual(len(GENERIC_QA_DOMAINS_16), 16)
        triples_16 = build_generic_qa_background_corpus(max_pairs=16)
        self.assertEqual(len({dom for dom, _, _ in triples_16}), 16)

        all_triples = build_generic_qa_background_corpus(max_pairs=64)
        self.assertEqual(len(all_triples), 64)
        forbidden_trap_substrings = (
            "circular dial",
            "brass lamps",
            "lead ingots",
            "wooden crate",
            "wicker hamper",
            "pedestal",
            "cape race",
            "murano",
            "oaxaca",
        )
        for _dom, q, a in all_triples:
            combined = f"{q} {a}".lower()
            for tok in forbidden_trap_substrings:
                self.assertNotIn(tok, combined)

    def test_grouped_cv_shrinkage_beats_under_shrunk_correlated_offsets_in_n_lt_d(self) -> None:
        torch.manual_seed(20261128)
        d = 256
        n_docs = 24
        offsets_per_doc = 5
        # True covariance has strong isotropic floor + low-rank format subspace,
        # while intra-document offsets repeat the same random document vector almost verbatim!
        fmt_basis = torch.randn(4, d, dtype=torch.float64)
        rows = []
        groups = []
        for g in range(n_docs):
            doc_lat = torch.randn(d, dtype=torch.float64) * 1.2 + (torch.randn(4, dtype=torch.float64) @ fmt_basis) * 0.8
            for _ in range(offsets_per_doc):
                rows.append(doc_lat + 0.05 * torch.randn(d, dtype=torch.float64))
                groups.append(g)
        x_corr = torch.stack(rows, dim=0)

        ws, rep = fit_generic_qa_shrinkage_whitener_from_states(x_corr, groups, n_folds=6)
        # Plug-in i.i.d. Ledoit-Wolf is fooled by 5x duplicated rows into tiny shrinkage,
        # whereas document-grouped CV picks heavier shrinkage with strictly better held-out NLL:
        self.assertGreater(rep.optimal_shrinkage, rep.plug_in_ledoit_wolf)
        self.assertLessEqual(rep.best_cv_neg_log_likelihood, rep.plugin_cv_neg_log_likelihood + 1e-9)
        self.assertEqual(ws.d_model, d)
        self.assertIsNotNone(ws.sigma_inv_sqrt)
        self.assertIsNotNone(ws.sigma_sqrt)

        # Verify exact idempotent projector P^2 = P at gamma = 1.0:
        q = torch.zeros((d, 1), dtype=torch.float64)
        q[0, 0] = 1.0
        h = torch.randn(d, dtype=torch.float64)
        h1 = project_whitened_deflation(
            h, ws.mu_bg, q, gamma=1.0,
            sigma_inv_sqrt=ws.sigma_inv_sqrt, sigma_sqrt=ws.sigma_sqrt, sigma_inv_is_identity=False,
        )
        h2 = project_whitened_deflation(
            h1, ws.mu_bg, q, gamma=1.0,
            sigma_inv_sqrt=ws.sigma_inv_sqrt, sigma_sqrt=ws.sigma_sqrt, sigma_inv_is_identity=False,
        )
        self.assertTrue(torch.allclose(h1, h2, atol=1e-10))

    def test_probe_texts_align_with_document_groups(self) -> None:
        texts, groups = build_generic_qa_probe_texts(
            max_pairs=8, fewshot_prefix="PREFIX\n\n", word_offsets=(0, 4, 9)
        )
        self.assertEqual(len(texts), len(groups))
        self.assertEqual(len(set(groups)), 8)
        self.assertTrue(all(t.startswith("PREFIX\n\nQ: ") for t in texts))

    def test_linear_magnitude_wdown_deflation_and_householder_sham_invariants(self) -> None:
        torch.manual_seed(20261129)
        d_model = 128
        d_ff = 192
        vocab = 64
        lm_head = torch.randn((vocab, d_model), dtype=torch.float32)
        norm_w = torch.ones((d_model,), dtype=torch.float32) * 1.5
        prot_tids = list(range(16))  # synthetic digit + operator rows

        x_qa = torch.randn((40, d_model), dtype=torch.float32) + 2.0
        qa_groups = [i // 4 for i in range(40)]
        h_small = torch.randn((32, d_model), dtype=torch.float32) + 1.5

        # Inject a genuine rank-3 shock orthogonal to noise:
        shock_axes = torch.randn((d_model, 3), dtype=torch.float32)
        shock_coeffs = torch.randn((32, 3), dtype=torch.float32) * 4.0
        h_large = h_small + shock_coeffs @ shock_axes.T + 0.05 * torch.randn_like(h_small)

        fit = fit_magnitude_shock_subspace(
            h_large,
            h_small,
            lm_head,
            norm_w,
            prot_tids,
            x_qa,
            qa_groups,
            layer_idx=24,
            rank_k=3,
            wu_max_rank=16,
            qa_prose_rank=12,
            small_benign_rank=4,
        )
        self.assertEqual(tuple(fit.u_mag.shape), (d_model, 3))
        eye3 = torch.eye(3, dtype=torch.float64)
        self.assertTrue(torch.allclose(fit.u_mag.T @ fit.u_mag, eye3, atol=1e-11))
        self.assertLess(fit.max_wu_digit_abs_dot, 1e-11)
        self.assertLess(fit.max_qa_protect_abs_dot, 1e-11)
        self.assertLess(fit.small_mean_abs_cos, 1e-11)

        w_down = torch.randn((d_model, d_ff), dtype=torch.bfloat16)
        w_defl = apply_linear_wdown_deflation(w_down, fit.u_mag, alpha=1.0)
        self.assertEqual(w_defl.shape, w_down.shape)
        self.assertEqual(w_defl.dtype, torch.bfloat16)
        # At alpha=1.0 in fp64, U_mag^T @ W_defl is bounded strictly by bf16 quantization (~1e-2):
        w_defl64 = apply_linear_wdown_deflation(w_down.double(), fit.u_mag, alpha=1.0)
        self.assertLess(float((fit.u_mag.T @ w_defl64).abs().max().item()), 1e-11)

        u_sham, alpha_sham, sham_diag = build_matched_householder_sham_subspace(
            fit.u_mag, fit.q_protect, w_down, alpha=0.8, seed=77
        )
        self.assertEqual(tuple(u_sham.shape), (d_model, 3))
        self.assertGreater(alpha_sham, 0.0)
        self.assertLess(sham_diag["max_cos_with_true_u_mag"], 1e-11)
        self.assertLess(sham_diag["max_cos_with_q_protect"], 1e-11)
        self.assertAlmostEqual(sham_diag["fro_ratio"], 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
