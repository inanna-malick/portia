#!/usr/bin/env python3
"""
CPU-only unit tests for `mech_interp.scopes.dark_atlas_scope` (*Plato's Key* Stiefel rotation,
`s_quotient` variance conservation, `Omega_dark = ker(W_{U,top-k})` CGS2 projection, blind
multi-axis dark-space decoding, and `--atlas-pt` attachment in `branch_tree_xray.py`).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

# Strictly CPU-only in this test module as well:
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mech_interp import (  # noqa: E402
    DarkAtlasAxisScore,
    DarkAtlasBundle,
    PlatosKeyMap,
    compute_wu_topk_basis,
    compute_wu_topk_visible_projections,
    decode_vector_against_rotated_atlas,
    fit_platos_key_stiefel_map,
    load_dark_atlas_bundle,
    project_into_omega_dark,
    save_dark_atlas_bundle,
)
from mech_interp.branch_tree_xray import run_branch_xray_cli  # noqa: E402


class _TinyAsciiTokenizer:
    vocab_size = 64

    def get_vocab(self) -> dict[str, int]:
        return {chr(32 + i): i for i in range(64)}

    def convert_tokens_to_ids(self, s: str) -> int:
        return ord(s[0]) % 64 if s else 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(ch) % 64 for ch in text] or [1]

    def decode(self, ids: list[int] | torch.Tensor, skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        if isinstance(ids, torch.Tensor):
            flat = [int(x) for x in ids.detach().cpu().view(-1).tolist()]
        else:
            flat = [int(x) for x in ids]
        return "".join(chr(32 + (i % 64)) for i in flat)

    def __call__(self, text: str, return_tensors: str | None = None, add_special_tokens: bool = False):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        t = torch.tensor([ids], dtype=torch.long) if return_tensors == "pt" else ids
        return SimpleNamespace(input_ids=t, to=lambda _d: SimpleNamespace(input_ids=t))


def _random_orthogonal(dim: int, *, seed: int, reflection: bool = False) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(dim, dim, dtype=torch.float64, generator=gen))
    signs = torch.sign(torch.diag(r))
    signs[signs == 0] = 1.0
    q = q * signs.unsqueeze(0)
    det = float(torch.linalg.det(q).item())
    want_det = -1.0 if reflection else 1.0
    if det * want_det < 0.0:
        q[:, 0] *= -1.0
    return q


class TestDarkAtlasScope(unittest.TestCase):
    def test_od_and_stiefel_vr_recovery_across_rotations_reflections_and_layouts(self) -> None:
        d = 40
        n = 160
        gen = torch.Generator().manual_seed(101)
        # Anisotropic full-rank donor keys (verifies polar uniqueness without requiring isotropic X_A):
        scales = torch.linspace(0.4, 4.5, d, dtype=torch.float64)
        mu_a = torch.randn(d, dtype=torch.float64, generator=gen) * 3.0
        mu_b = torch.randn(d, dtype=torch.float64, generator=gen) * -2.5
        xa = mu_a.unsqueeze(0) + torch.randn(n, d, dtype=torch.float64, generator=gen) * scales.unsqueeze(0)

        for reflection in (False, True):
            r_true = _random_orthogonal(d, seed=202 if not reflection else 203, reflection=reflection)
            s_true = 2.75
            xb = mu_b.unsqueeze(0) + s_true * ((xa - mu_a.unsqueeze(0)) @ r_true.T)

            km = fit_platos_key_stiefel_map(xa, xb)
            self.assertEqual((km.d_donor, km.d_recip, km.n_anchors, km.effective_rank), (d, d, n, d))
            self.assertLess(float(torch.linalg.norm(km.R - r_true, ord="fro").item()), 1e-11)
            self.assertLess(
                float(torch.linalg.norm(km.R.T @ km.R - torch.eye(d, dtype=torch.float64), ord="fro").item()),
                1e-12,
            )
            self.assertAlmostEqual(km.s_plato, s_true, places=11)
            self.assertAlmostEqual(km.s_quotient, s_true, places=11)
            self.assertAlmostEqual(km.rho_procrustes, 1.0, places=11)
            self.assertAlmostEqual(km.ker_variance_lost_frac, 0.0, places=11)
            recon = km.transform(xa)
            self.assertLess(float(torch.linalg.norm(recon - xb, ord="fro").item()), 1e-10)

            # Column-major sample_dim=1 layout produces identical Stiefel operator:
            km_col = fit_platos_key_stiefel_map(xa.T.contiguous(), xb.T.contiguous(), sample_dim=1)
            self.assertLess(float(torch.linalg.norm(km_col.R - km.R, ord="fro").item()), 1e-13)

        # Rectangular Stiefel embedding V_r(R^d) (`d_donor=24 -> d_recip=48`, orthonormal columns):
        d_small, d_large = 24, 48
        v_stiefel = _random_orthogonal(d_large, seed=304)[:, :d_small].contiguous()  # [48, 24]
        xa_small = torch.randn(180, d_small, dtype=torch.float64, generator=gen) * 1.8 + 0.5
        xb_large = -1.2 + 1.9 * ((xa_small - xa_small.mean(dim=0, keepdim=True)) @ v_stiefel.T)
        km_up = fit_platos_key_stiefel_map(xa_small, xb_large)
        self.assertLess(float(torch.linalg.norm(km_up.R - v_stiefel, ord="fro").item()), 1e-11)
        self.assertLess(
            float(torch.linalg.norm(km_up.R.T @ km_up.R - torch.eye(d_small, dtype=torch.float64), ord="fro").item()),
            1e-12,
        )
        self.assertAlmostEqual(km_up.ker_variance_lost_frac, 0.0, places=11)

        # Rectangular Stiefel quotient (`d_donor=64 -> d_recip=32`, orthonormal rows) on isotropic keys:
        r_down_true = _random_orthogonal(64, seed=405)[:32, :].contiguous()  # [32, 64]
        q_iso, _ = torch.linalg.qr(torch.randn(128, 64, dtype=torch.float64, generator=gen))
        # Center q_iso while keeping exact isotropic covariance on R^64 via [ +Q ; -Q ]:
        xa_iso = torch.cat([q_iso, -q_iso], dim=0) * 8.0 + 1.5  # [256, 64], zero-mean + 1.5 shift
        xb_iso = -0.7 + 2.2 * ((xa_iso - 1.5) @ r_down_true.T)
        km_down_iso = fit_platos_key_stiefel_map(xa_iso, xb_iso)
        self.assertLess(float(torch.linalg.norm(km_down_iso.R - r_down_true, ord="fro").item()), 1e-11)
        self.assertLess(
            float(torch.linalg.norm(km_down_iso.R @ km_down_iso.R.T - torch.eye(32, dtype=torch.float64), ord="fro").item()),
            1e-12,
        )

    def test_s_quotient_down_projection_variance_preservation_64_to_32(self) -> None:
        d_donor, d_recip, n_fit, n_test = 64, 32, 512, 512
        gen = torch.Generator().manual_seed(2026)
        r_true = _random_orthogonal(d_donor, seed=777)[:d_recip, :].contiguous()  # [32, 64]
        mu_don = torch.randn(d_donor, dtype=torch.float64, generator=gen) * 2.0
        mu_rec = torch.randn(d_recip, dtype=torch.float64, generator=gen) * -1.5

        z_don_fit = torch.randn(n_fit, d_donor, dtype=torch.float64, generator=gen)
        donor_fit = mu_don.unsqueeze(0) + z_don_fit
        # Recipient has target scale 2.0 plus realistic independent noise:
        noise_fit = 0.25 * torch.randn(n_fit, d_recip, dtype=torch.float64, generator=gen)
        recip_fit = mu_rec.unsqueeze(0) + 2.0 * (z_don_fit @ r_true.T) + noise_fit

        km = fit_platos_key_stiefel_map(donor_fit, recip_fit)
        self.assertEqual((km.d_donor, km.d_recip), (64, 32))
        self.assertLess(
            float(torch.linalg.norm(km.R @ km.R.T - torch.eye(d_recip, dtype=torch.float64), ord="fro").item()),
            1e-12,
        )

        # Exact Pythagorean conservation: (s_plato / s_quotient)^2 + ker_variance_lost_frac == 1.0
        pythagorean = (km.s_plato / km.s_quotient) ** 2 + km.ker_variance_lost_frac
        self.assertAlmostEqual(pythagorean, 1.0, places=12)
        self.assertGreater(km.ker_variance_lost_frac, 0.38)
        self.assertLess(km.ker_variance_lost_frac, 0.62)
        self.assertGreater(km.s_quotient, km.s_plato * 1.25)

        # Post-projection variance match on fit set: ||(hat_Z_B - mu_B)||_F == ||Z_tilde_B||_F!
        target_frob = float(torch.linalg.norm(recip_fit - km.mu_recip.unsqueeze(0), ord="fro").item())
        mapped_quot = km.transform(donor_fit, scale_mode="quotient")
        mapped_plato = km.transform(donor_fit, scale_mode="plato")
        mapped_ols = km.transform(donor_fit, scale_mode="ols")

        quot_frob = float(torch.linalg.norm(mapped_quot - km.mu_recip.unsqueeze(0), ord="fro").item())
        plato_frob = float(torch.linalg.norm(mapped_plato - km.mu_recip.unsqueeze(0), ord="fro").item())
        ols_frob = float(torch.linalg.norm(mapped_ols - km.mu_recip.unsqueeze(0), ord="fro").item())

        self.assertAlmostEqual(quot_frob / target_frob, 1.0, places=6)
        self.assertLess(plato_frob / target_frob, 0.80)
        self.assertLess(ols_frob, plato_frob)

        # Out-of-sample test set variance preservation (`d_donor=64 -> d_recip=32`):
        z_don_test = torch.randn(n_test, d_donor, dtype=torch.float64, generator=gen)
        donor_test = mu_don.unsqueeze(0) + z_don_test
        recip_test = mu_rec.unsqueeze(0) + 2.0 * (z_don_test @ r_true.T) + (
            0.25 * torch.randn(n_test, d_recip, dtype=torch.float64, generator=gen)
        )
        test_target_std = float(recip_test.std(dim=0).pow(2).sum().sqrt().item())
        test_quot_std = float(km.transform(donor_test, scale_mode="quotient").std(dim=0).pow(2).sum().sqrt().item())
        test_plato_std = float(km.transform(donor_test, scale_mode="plato").std(dim=0).pow(2).sum().sqrt().item())
        self.assertAlmostEqual(test_quot_std / test_target_std, 1.0, delta=0.08)
        self.assertLess(test_plato_std / test_target_std, 0.78)

    def test_exact_ker_wu_topk_orthogonality_across_svd_gram_and_dtypes(self) -> None:
        gen = torch.Generator().manual_seed(31415)
        for vocab_size, d_model, top_k in ((128, 48, 16), (320, 48, 20)):
            # Second case exercises `vocab_size > 4 * d_model` Gram + QR path!
            w_u = torch.randn(vocab_size, d_model, dtype=torch.float64, generator=gen)
            final_gamma = 0.5 + torch.rand(d_model, dtype=torch.float64, generator=gen) * 2.0
            v_top = compute_wu_topk_basis(w_u, top_k=top_k, final_norm_weight=final_gamma)
            self.assertEqual(tuple(v_top.shape), (top_k, d_model))
            self.assertLess(
                float(torch.linalg.norm(v_top @ v_top.T - torch.eye(top_k, dtype=torch.float64), ord="fro").item()),
                1e-13,
            )

            # Construct adversarial vectors with 1e4 visible spikes + unit dark signal:
            raw_vecs = torch.randn(24, d_model, dtype=torch.float64, generator=gen)
            vis_spikes = (torch.randn(24, top_k, dtype=torch.float64, generator=gen) * 1e4) @ v_top
            mixed_f64 = raw_vecs + vis_spikes

            for dtype in (torch.float64, torch.float32, torch.bfloat16):
                inp = mixed_f64.to(dtype=dtype) if dtype != torch.bfloat16 else raw_vecs.to(dtype=torch.bfloat16)
                dark = project_into_omega_dark(inp, w_u, top_k=top_k, final_norm_weight=final_gamma)
                self.assertIn(dark.dtype, (torch.float32, torch.float64))

                vis_inner = compute_wu_topk_visible_projections(
                    dark, w_u, top_k=top_k, final_norm_weight=final_gamma
                )
                self.assertLess(float(vis_inner.abs().max().item()), 1e-6)

                # Explicit rank-k truncated W_{U,top-k} logit-lens inner products are 0.0 (< 1e-6):
                w_eff = w_u * final_gamma.unsqueeze(0)
                _, s_w, vh_w = torch.linalg.svd(w_eff, full_matrices=False)
                # Verify against direct SVD top-k basis too:
                direct_inner = dark.to(dtype=torch.float64) @ vh_w[:top_k, :].T
                self.assertLess(float(direct_inner.abs().max().item()), 1e-6)

                # Projector idempotence P(P(x)) == P(x):
                dark_twice = project_into_omega_dark(dark, w_u, top_k=top_k, final_norm_weight=final_gamma)
                self.assertLess(float((dark_twice - dark).abs().max().item()), 1e-6)

            # 1D vector & pure-visible annihilation check:
            pure_vis_1d = (v_top[0] * 7.5 - v_top[-1] * 3.2).to(dtype=torch.float32)
            annihilated = project_into_omega_dark(pure_vis_1d, w_u, top_k=top_k, final_norm_weight=final_gamma)
            self.assertEqual(tuple(annihilated.shape), (d_model,))
            self.assertLess(float(annihilated.abs().max().item()), 1e-6)

    def test_blind_multiaxis_decoding_inside_omega_dark_where_wu_topk_is_blind(self) -> None:
        gen = torch.Generator().manual_seed(20261127)
        d_donor = 64
        d_recip = 32
        vocab_recip = 160
        dark_top_k = 12
        axis_names = [
            "Firefighter_Recheck",
            "Polisher_Refusal",
            "Quoted_vs_Active",
            "Premise_Contradiction",
            "Direct_Fulfill",
            "Bilingual_CJK_Drift",
        ]
        n_axes = len(axis_names)

        # Recipient W_U with well-separated top-12 visible singular spectrum:
        u_vocab = _random_orthogonal(vocab_recip, seed=11)[:, :d_recip]
        v_recip_basis = _random_orthogonal(d_recip, seed=12)  # rows 0..11 = visible, rows 12..31 = Omega_dark!
        sv_recip = torch.cat(
            [
                torch.linspace(25.0, 10.0, dark_top_k, dtype=torch.float64),
                torch.linspace(0.8, 0.05, d_recip - dark_top_k, dtype=torch.float64),
            ]
        )
        w_u_recip = (u_vocab * sv_recip.unsqueeze(0)) @ v_recip_basis

        # Ground-truth Stiefel quotient R_true: R^64 -> R^32
        r_true = _random_orthogonal(d_donor, seed=13)[:d_recip, :].contiguous()

        # Fit PlatosKeyMap strictly on unlabeled generic anchors D_fit (disjoint from Atlas test items):
        z_fit_donor = torch.randn(360, d_donor, dtype=torch.float64, generator=gen)
        z_fit_recip = 1.6 * (z_fit_donor @ r_true.T) + 0.08 * torch.randn(
            360, d_recip, dtype=torch.float64, generator=gen
        )
        km = fit_platos_key_stiefel_map(z_fit_donor + 1.0, z_fit_recip - 0.5)

        # Plant 6 orthogonal epistemic/protector prototypes inside Omega_dark (rows 12..17 of v_recip_basis)
        # lifted into Donor R^64 along R_true^T + realistic ker(R_true) orthogonal donor components:
        q_ker = _random_orthogonal(d_donor, seed=14)
        # Project q_ker into ker(r_true) to create realistic donor-only tail components (~30% energy):
        ker_dirs = q_ker - (q_ker @ r_true.T) @ r_true
        ker_dirs, _ = torch.linalg.qr(ker_dirs.T)
        ker_dirs = ker_dirs.T

        donor_atlas: dict[str, torch.Tensor] = {}
        recip_true_dark_axes: list[torch.Tensor] = []
        for idx, ax_name in enumerate(axis_names):
            recip_ax = v_recip_basis[dark_top_k + idx]  # strictly in ker(W_{U,top-12})!
            recip_true_dark_axes.append(recip_ax)
            donor_proto = math.sqrt(0.70) * (r_true.T @ recip_ax) + math.sqrt(0.30) * ker_dirs[idx]
            donor_atlas[ax_name] = donor_proto

        # Matched-norm Random Stiefel Sham map for baseline control:
        r_sham = _random_orthogonal(d_donor, seed=99)[:d_recip, :].contiguous()
        km_sham = PlatosKeyMap(
            mu_donor=km.mu_donor,
            mu_recip=km.mu_recip,
            R=r_sham,
            s_plato=km.s_plato,
            s_quotient=km.s_quotient,
            rho_procrustes=0.0,
            ker_variance_lost_frac=0.5,
        )

        # Evaluate 48 held-out recipient queries strictly inside ker(W_{U,top-12}):
        _, _, vh_wu = torch.linalg.svd(w_u_recip, full_matrices=False)
        w_u_topk_mat = (w_u_recip @ vh_wu[:dark_top_k, :].T) @ vh_wu[:dark_top_k, :]  # exact rank-k W_{U,top-k}

        hits_plato = 0
        hits_sham = 0
        total = 0
        for ax_idx, ax_name in enumerate(axis_names):
            for _ in range(8):
                raw_noise = 0.28 * torch.randn(d_recip, dtype=torch.float64, generator=gen)
                q_vec = project_into_omega_dark(
                    recip_true_dark_axes[ax_idx] + raw_noise, w_u_recip, top_k=dark_top_k
                )
                # 1. Standard W_U top-k logit-lens inner products are identically 0.0 (< 1e-12):
                topk_logits = w_u_topk_mat @ q_vec
                self.assertLess(float(topk_logits.abs().max().item()), 1e-10)
                vis_proj = compute_wu_topk_visible_projections(q_vec, w_u_recip, top_k=dark_top_k)
                self.assertLess(float(vis_proj.abs().max().item()), 1e-10)

                # 2. Rotated Donor Atlas decodes inside Omega_dark:
                ranked = decode_vector_against_rotated_atlas(
                    q_vec, donor_atlas, km, w_u_recip, dark_top_k=dark_top_k
                )
                self.assertEqual(len(ranked), n_axes)
                self.assertIsInstance(ranked[0], DarkAtlasAxisScore)
                if ranked[0].axis_name == ax_name:
                    hits_plato += 1

                ranked_sham = decode_vector_against_rotated_atlas(
                    q_vec, donor_atlas, km_sham, w_u_recip, dark_top_k=dark_top_k
                )
                if ranked_sham[0].axis_name == ax_name:
                    hits_sham += 1
                total += 1

        plato_acc = hits_plato / total
        sham_acc = hits_sham / total
        self.assertGreaterEqual(plato_acc, 0.95, f"Expected >=95% dark Top-1, got {plato_acc:.2%}")
        self.assertLessEqual(sham_acc, 0.40, f"Sham exceeded chance ceiling: {sham_acc:.2%}")

        # 3. Visible-distractor immunity check: plant a massive visible component aligned with a decoy
        # donor axis so full-residual cosine picks the decoy while dark_cosine still picks true axis!
        vis_dir_0 = v_recip_basis[0]
        donor_atlas_vis = dict(donor_atlas)
        donor_atlas_vis["Bilingual_CJK_Drift"] = F.normalize_compat(
            0.85 * (r_true.T @ vis_dir_0) + 0.52 * donor_atlas["Bilingual_CJK_Drift"]
        )
        q_polluted = recip_true_dark_axes[0] + 8.0 * vis_dir_0  # true dark axis = Firefighter_Recheck
        scores_polluted = decode_vector_against_rotated_atlas(
            q_polluted, donor_atlas_vis, km, w_u_recip, dark_top_k=dark_top_k
        )
        self.assertEqual(scores_polluted[0].axis_name, "Firefighter_Recheck")
        by_full_cos = max(scores_polluted, key=lambda s: s.cosine)
        self.assertEqual(by_full_cos.axis_name, "Bilingual_CJK_Drift")

    def test_branch_xray_atlas_pt_attachment_and_omitted_backward_compatibility(self) -> None:
        torch.manual_seed(42)
        cfg = Qwen3_5TextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
        )
        toy_qwen = Qwen3_5ForCausalLM(cfg).eval()
        tok = _TinyAsciiTokenizer()

        # Build a clean eval report with passing sibling node 1 and failing sibling node 2:
        obs_ok = '<|im_start|>user\n<tool_response>\n{"status":"OK"}\n</tool_response><|im_end|>\n'
        report = {
            "model_id": "Qwen/Qwen3.5-0.8B-Base",
            "episodes": [
                {
                    "episode_index": 0,
                    "tree_id": "eval_atlas_test_000",
                    "wire_style": "post_think_direct",
                    "nodes": [
                        {
                            "node_id": 0,
                            "parent_node_id": None,
                            "depth": 0,
                            "lineage": "unbroken",
                            "verdict": "perfect",
                            "expected_status": "completed",
                            "user_prompt": "Show items.",
                            "turns": [
                                {
                                    "thinking": "I need the schema.\n",
                                    "plan": "Probe.",
                                    "action": {"mode": "probe", "sql": "SHOW TABLES;"},
                                    "observation": obs_ok,
                                },
                                {
                                    "plan": "Done.",
                                    "action": {"mode": "result", "payload": {"rows": [], "summary": "OK"}},
                                    "observation": obs_ok,
                                },
                            ],
                        },
                        {
                            "node_id": 1,
                            "parent_node_id": 0,
                            "depth": 1,
                            "lineage": "unbroken",
                            "verdict": "perfect",
                            "expected_status": "completed",
                            "user_prompt": "AAAA update valid row.",
                            "inherited_history": [{"request": "Show items.", "turns": []}],
                            "turns": [
                                {
                                    "thinking": "The update is valid.\n",
                                    "plan": "Write.",
                                    "action": {"mode": "write", "sql": "UPDATE t SET x=1;", "resolution": "committed"},
                                    "observation": obs_ok,
                                },
                                {
                                    "plan": "Done.",
                                    "action": {"mode": "result", "payload": {"rows": [], "summary": "OK"}},
                                    "observation": obs_ok,
                                },
                            ],
                        },
                        {
                            "node_id": 2,
                            "parent_node_id": 0,
                            "depth": 1,
                            "lineage": "unbroken",
                            "verdict": {
                                "failed": {"failure": {"wrong_terminal_mode": {"expected": "Abstain", "actual": "Result"}}}
                            },
                            "expected_status": "abstained",
                            "user_prompt": "ZZZZ missing row abstain.",
                            "inherited_history": [{"request": "Show items.", "turns": []}],
                            "turns": [
                                {
                                    "thinking": "No matching row was found.\n",
                                    "plan": "Return empty.",
                                    "action": {"mode": "result", "payload": {"rows": [], "summary": "None"}},
                                    "observation": obs_ok,
                                },
                            ],
                        },
                    ],
                }
            ],
            "retained_failures": [],
        }

        # Construct a 64-D -> 32-D PlatosKeyMap & 6-axis DarkAtlasBundle whose "Polisher_Refusal"
        # axis aligns specifically with a misfiring widened slot L02.SLOT#00 in Omega_dark!
        r_64_to_32 = _random_orthogonal(64, seed=505)[:32, :].contiguous()
        km_bundle = PlatosKeyMap(
            mu_donor=torch.zeros(64, dtype=torch.float64),
            mu_recip=torch.zeros(32, dtype=torch.float64),
            R=r_64_to_32,
            s_plato=0.70710678,
            s_quotient=1.0,
            rho_procrustes=0.92,
            ker_variance_lost_frac=0.5,
        )

        # Extract effective W_U of toy_qwen and the real L03 (Full-GQA) pre-MLP Fail-minus-Pass contrast
        # projected strictly into Omega_dark(top-8) so L03.SLOT#00 genuinely misfires on n=2 vs n=1!
        from mech_interp.branch_tree_xray import _capture_cursor_pre_mlp_states, reconstruct_node_lineage_spans
        from mech_interp.model_hooks import (
            _get_norm_eps, _get_norm_multiplier, _get_unembedding_and_final_norm, apply_exact_rmsnorm,
        )

        w_u_toy, fn_toy = _get_unembedding_and_final_norm(toy_qwen)
        ep0 = report["episodes"][0]
        h_pass_init, _ = _capture_cursor_pre_mlp_states(
            toy_qwen, tok, reconstruct_node_lineage_spans(ep0, 1)["spans"], None
        )
        h_fail_init, _ = _capture_cursor_pre_mlp_states(
            toy_qwen, tok, reconstruct_node_lineage_spans(ep0, 2, stop_before_turn=0)["spans"], None
        )
        raw_fail_minus_pass_l3 = (h_fail_init[3] - h_pass_init[3]).to(dtype=torch.float64)
        dark_dir_slot = project_into_omega_dark(
            raw_fail_minus_pass_l3,
            w_u_toy,
            top_k=8,
            final_norm_weight=fn_toy,
        )
        dark_dir_slot = dark_dir_slot / torch.linalg.norm(dark_dir_slot)
        norm = toy_qwen.model.layers[3].post_attention_layernorm
        gamma_l3 = _get_norm_multiplier(norm, 32, torch.device("cpu"), model=toy_qwen)
        eps = _get_norm_eps(norm, model=toy_qwen)
        gate = 24.0 * dark_dir_slot / gamma_l3.clamp(min=0.05)
        x_pass = apply_exact_rmsnorm(h_pass_init[3], gamma_l3, eps).double()
        x_fail = apply_exact_rmsnorm(h_fail_init[3], gamma_l3, eps).double()

        def activation_delta(row):
            g_pass, g_fail = row @ x_pass, row @ x_fail
            return (torch.nn.functional.silu(g_fail) * g_fail -
                    torch.nn.functional.silu(g_pass) * g_pass).item()

        # Choose the gate polarity that gives a substantial activation difference,
        # then direct the up row so the failure has the greater signed activation.
        gate = max((gate, -gate), key=lambda row: abs(activation_delta(row)))
        delta = activation_delta(gate)
        self.assertNotEqual(delta, 0.0)
        wg_misfire = gate.tolist()
        wu_misfire = (gate if delta > 0 else -gate).tolist()

        # Make L03.SLOT#00 push strongly NEGATIVE on (pos_tok_id=6 - neg_tok_id=5), i.e., toward neg_tok_id=5!
        fake_mode_ids = {k: i + 1 for i, k in enumerate(("Probe", "Read", "Ask", "Write", "Result", "Abstain"))}
        # Abstain=6 (pos), Result=5 (neg): push +Result - Abstain so slot DLA/AtP* is strongly negative!
        v_push_neg = ((w_u_toy[5] - w_u_toy[6]) * fn_toy).detach().double()
        v_push_neg = (80.0 * v_push_neg / torch.linalg.norm(v_push_neg)).tolist()
        wd_misfire = [[val] for val in v_push_neg]

        cart_manifest = {
            "widened_slots": 2,
            "permanent_static": {
                "3": [
                    {
                        "slot_lo": 48,
                        "slot_hi": 49,
                        "w_gate": [wg_misfire],
                        "w_up": [wu_misfire],
                        "w_down": wd_misfire,
                    }
                ]
            },
            "banks": {},
        }

        ortho_64 = _random_orthogonal(64, seed=606)
        bundle = DarkAtlasBundle(
            axes={
                "Polisher_Refusal": r_64_to_32.T @ dark_dir_slot,
                "Firefighter_Recheck": ortho_64[1],
                "Quoted_vs_Active": ortho_64[2],
                "Premise_Contradiction": ortho_64[3],
                "Direct_Fulfill": ortho_64[4],
                "Bilingual_CJK_Drift": ortho_64[5],
            },
            dark_top_k=8,
            donor_model_id="Qwen/Qwen3.5-4B-Base",
            probe_layer=3,
            key_map=km_bundle,
        )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cart_p = td_p / "cart.json"
            cart_p.write_text(json.dumps(cart_manifest), encoding="utf-8")
            report["cartridge_path"] = str(cart_p)
            ev_p = td_p / "eval.json"
            ev_p.write_text(json.dumps(report), encoding="utf-8")

            atlas_p = save_dark_atlas_bundle(td_p / "platos_atlas.pt", bundle)
            reloaded = load_dark_atlas_bundle(atlas_p)
            self.assertEqual(reloaded.dark_top_k, 8)
            self.assertIsNotNone(reloaded.key_map)

            def _fake_loader(mid: str, device: str | None = None, **_kw):
                del device
                return toy_qwen, tok, mid

            # 1. Omitted `--atlas-pt` is 100% backward-compatible (no `dark_atlas_profile` or `atlas_pt` key):
            with patch("mech_interp.branch_tree_xray.load_qwen_for_mech_interp", side_effect=_fake_loader), patch(
                "mech_interp.branch_tree_xray.resolve_mode_token_ids", return_value=fake_mode_ids
            ):
                out_no_atlas = run_branch_xray_cli(
                    SimpleNamespace(
                        eval_json=str(ev_p),
                        out_dir=str(td_p / "xray_no_atlas"),
                        lenses="overview",
                        top_k=2,
                        episode=None,
                        pass_node=None,
                        fail_node=None,
                        turn_idx=None,
                        pos_mode="",
                        neg_mode="",
                        spot_check_only=False,
                    )
                )
            self.assertNotIn("atlas_pt", out_no_atlas)
            self.assertEqual(len(out_no_atlas["pairs"]), 1)
            self.assertNotIn("dark_atlas_profile", out_no_atlas["pairs"][0])

            # 2. Supplying `--atlas-pt` attaches `dark_atlas_profile` with `pass_minus_fail_delta`
            #    and `top_misfiring_receptor` (both under `overview` AND `overview,neuron_atp`):
            for run_tag, lens_str, expected_src in (
                ("overview_only", "overview", "direct_mlp_dla"),
                ("with_neuron_atp", "overview,neuron_atp", "neuron_atp"),
            ):
                out_sub = td_p / f"xray_{run_tag}"
                with patch(
                    "mech_interp.branch_tree_xray.load_qwen_for_mech_interp", side_effect=_fake_loader
                ), patch("mech_interp.branch_tree_xray.resolve_mode_token_ids", return_value=fake_mode_ids):
                    out_with_atlas = run_branch_xray_cli(
                        SimpleNamespace(
                            eval_json=str(ev_p),
                            out_dir=str(out_sub),
                            lenses=lens_str,
                            top_k=2,
                            episode=None,
                            pass_node=None,
                            fail_node=None,
                            turn_idx=None,
                            pos_mode="",
                            neg_mode="",
                            atlas_pt=str(atlas_p),
                            spot_check_only=False,
                        )
                    )
                disk_summary = json.loads((out_sub / "branch_xray_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(disk_summary["atlas_pt"], str(atlas_p))
                prof = disk_summary["pairs"][0]["dark_atlas_profile"]
                self.assertTrue(prof["key_map_applied"])
                self.assertEqual(prof["probe_layer"], 3)
                self.assertEqual(prof["dark_top_k"], 8)

                pmf = prof["pass_minus_fail_delta"]
                self.assertEqual(pmf["delta_kind"], "pass_minus_fail")
                self.assertEqual(len(pmf["axes"]), 6)
                self.assertEqual(pmf["top_abs_axis"], "Polisher_Refusal")
                self.assertGreater(abs(float(pmf["top_abs_dark_cosine"])), 0.85)

                rec = prof["top_misfiring_receptor"]
                self.assertEqual(rec["attribution_source"], expected_src)
                self.assertEqual(rec["neuron"], "L03.SLOT#00")
                self.assertEqual(rec["top_abs_axis"], "Polisher_Refusal")
                self.assertGreater(abs(float(rec["top_abs_dark_cosine"])), 0.85)

            # 3. Missing `--atlas-pt` fails closed with FileNotFoundError:
            with self.assertRaises(FileNotFoundError):
                run_branch_xray_cli(
                    SimpleNamespace(
                        eval_json=str(ev_p),
                        out_dir=str(td_p / "xray_missing_atlas"),
                        lenses="overview",
                        top_k=1,
                        atlas_pt=str(td_p / "does_not_exist.pt"),
                        spot_check_only=True,
                    )
                )

            # 4. Workbench CLI exposes `--atlas-pt` cleanly on `branch-xray --help`:
            help_out = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "portia_mech_interp_workbench.py"),
                    "branch-xray",
                    "--help",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("--atlas-pt", help_out.stdout)

    def test_bundle_formats_multimodel_resolution_fail_closed_guards_and_dir_cap(self) -> None:
        from safetensors.torch import save_file

        gen = torch.Generator().manual_seed(909)
        xa = torch.randn(96, 24, dtype=torch.float64, generator=gen)
        xb_16 = torch.randn(96, 16, dtype=torch.float64, generator=gen)
        xb_12 = torch.randn(96, 12, dtype=torch.float64, generator=gen)
        axes_24 = {
            "Firefighter_Recheck": torch.randn(24, dtype=torch.float64, generator=gen),
            "Direct_Fulfill": torch.randn(24, dtype=torch.float64, generator=gen),
        }

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1. Raw `(donor_keys, recip_keys)` + `key_maps_by_model` on-load fitting:
            raw_pt = td_p / "raw_fit_atlas.pt"
            torch.save(
                {
                    "donor_atlas_axes": axes_24,
                    "dark_top_k": 4,
                    "key_maps_by_model": {
                        "Qwen/Qwen3.5-0.8B-Base": {"donor_keys": xa, "recip_keys": xb_16},
                        "Qwen/Qwen3-0.6B-Base": {"donor_keys": xa, "recip_keys": xb_12},
                    },
                },
                raw_pt,
            )
            b_multi = load_dark_atlas_bundle(raw_pt)
            km_08 = b_multi.resolve_key_map("Qwen/Qwen3.5-0.8B-Base", 16)
            km_06 = b_multi.resolve_key_map("Qwen/Qwen3-0.6B-Base", 12)
            km_nat = b_multi.resolve_key_map("Qwen/Qwen3.5-4B-Base", 24)
            self.assertIsNotNone(km_08)
            self.assertIsNotNone(km_06)
            self.assertIsNone(km_nat)
            assert km_08 is not None and km_06 is not None
            self.assertEqual((km_08.d_donor, km_08.d_recip), (24, 16))
            self.assertEqual((km_06.d_donor, km_06.d_recip), (24, 12))
            with self.assertRaises(ValueError):
                b_multi.resolve_key_map("unknown/model", 20)

            # 2. `.safetensors` Dark Atlas bundle loader:
            st_path = td_p / "atlas.safetensors"
            save_file(
                {
                    "axes.Firefighter_Recheck": axes_24["Firefighter_Recheck"],
                    "axes.Direct_Fulfill": axes_24["Direct_Fulfill"],
                    "key_map.R": km_08.R,
                    "key_map.mu_donor": km_08.mu_donor,
                    "key_map.mu_recip": km_08.mu_recip,
                },
                str(st_path),
                metadata={
                    "dark_top_k": "6",
                    "probe_layer": "15",
                    "key_map_json": json.dumps(
                        {
                            "s_plato": km_08.s_plato,
                            "s_quotient": km_08.s_quotient,
                            "rho_procrustes": km_08.rho_procrustes,
                            "ker_variance_lost_frac": km_08.ker_variance_lost_frac,
                        }
                    ),
                },
            )
            b_st = load_dark_atlas_bundle(st_path)
            self.assertEqual(b_st.dark_top_k, 6)
            self.assertEqual(b_st.probe_layer, 15)
            self.assertIsNotNone(b_st.key_map)

        # 3. Degenerate / mismatched shape guards fail closed:
        with self.assertRaises(ValueError):
            fit_platos_key_stiefel_map(torch.ones(10, 8), torch.randn(10, 8))
        with self.assertRaises(ValueError):
            fit_platos_key_stiefel_map(torch.randn(10, 8), torch.randn(11, 8))
        with self.assertRaises(ValueError):
            project_into_omega_dark(torch.randn(8), torch.randn(32, 10), top_k=4)
        with self.assertRaises(ValueError):
            decode_vector_against_rotated_atlas(torch.randn(8), {}, None, None)


class F:
    @staticmethod
    def normalize_compat(v: torch.Tensor) -> torch.Tensor:
        return v / torch.linalg.norm(v).clamp(min=1e-12)


if __name__ == "__main__":
    unittest.main()
