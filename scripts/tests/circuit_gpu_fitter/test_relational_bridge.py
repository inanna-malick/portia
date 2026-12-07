"""Adversarial offline CPU tests for Station S2 (`fit_relational_bridge`)."""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mech_interp.model_hooks import _get_norm_multiplier, apply_exact_rmsnorm  # noqa: E402
from mech_interp.circuit_gpu_fitter.transport import (  # noqa: E402
    RelationalBridgeReceipt,
    RelationalMatchPair,
    fit_relational_bridge,
)

D_MODEL, BASE_M, GQA_LAYER = 48, 64, 1
HEAD_DIM, PARTIAL_ROTARY_FACTOR, ROT_D, PASS_D = 16, 0.25, 4, 12
NUM_Q_H, NUM_KV_H, VOCAB_SIZE = 2, 1, 64


class _MiniRMSNorm(nn.Module):
    """Miniature RMSNorm supporting both Qwen3 (`s = w`) and Qwen3.5 (`s = 1 + w`) conventions."""

    def __init__(self, dim: int, *, one_plus: bool, init_scale: torch.Tensor) -> None:
        super().__init__()
        self.eps = 1e-6
        self._one_plus = one_plus
        self.weight = nn.Parameter(init_scale.clone().float() - (1.0 if one_plus else 0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        scale = (1.0 + self.weight.float()) if self._one_plus else self.weight.float()
        return (xf * inv_rms * scale).to(dtype=x.dtype)


class _MiniMLP(nn.Module):
    def __init__(self, d_model: int, base_m: int, gen: torch.Generator) -> None:
        super().__init__()
        self.intermediate_size = base_m
        self.gate_proj = nn.Linear(d_model, base_m, bias=False)
        self.up_proj = nn.Linear(d_model, base_m, bias=False)
        self.down_proj = nn.Linear(base_m, d_model, bias=False)
        with torch.no_grad():
            for mod in (self.gate_proj, self.up_proj, self.down_proj):
                mod.weight.copy_(0.05 * torch.randn(mod.weight.shape, generator=gen))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MiniSelfAttn(nn.Module):
    def __init__(self, *, interleaved_q_gate: bool, one_plus: bool, q_s: torch.Tensor, k_s: torch.Tensor,
                 d_model: int = D_MODEL, query_heads: int = NUM_Q_H, kv_heads: int = NUM_KV_H) -> None:
        super().__init__()
        q_out = (2 if interleaved_q_gate else 1) * query_heads * HEAD_DIM
        self.head_dim, self.num_heads, self.num_key_value_heads = HEAD_DIM, query_heads, kv_heads
        self.q_proj = nn.Linear(d_model, q_out, bias=False)
        self.k_proj = nn.Linear(d_model, kv_heads * HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(d_model, kv_heads * HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(query_heads * HEAD_DIM, d_model, bias=False)
        self.q_norm = _MiniRMSNorm(HEAD_DIM, one_plus=one_plus, init_scale=q_s)
        self.k_norm = _MiniRMSNorm(HEAD_DIM, one_plus=one_plus, init_scale=k_s)


class _MiniDecoderLayer(nn.Module):
    def __init__(self, *, one_plus: bool, in_s: torch.Tensor, post_s: torch.Tensor, sa: _MiniSelfAttn | None, gen: torch.Generator) -> None:
        super().__init__()
        d_model = len(in_s)
        self.input_layernorm = _MiniRMSNorm(d_model, one_plus=one_plus, init_scale=in_s)
        self.post_attention_layernorm = _MiniRMSNorm(d_model, one_plus=one_plus, init_scale=post_s)
        if sa is not None:
            self.self_attn = sa
        self.mlp = _MiniMLP(d_model, BASE_M, gen)


def _wrap_causal_lm(layers: nn.ModuleList, norm: _MiniRMSNorm, embed: nn.Embedding, lm_head: nn.Linear, cfg: object) -> nn.Module:
    dec = nn.Module()
    dec.layers, dec.norm, dec.embed_tokens, dec.config = layers, norm, embed, cfg
    top = nn.Module()
    top.model, top.lm_head, top.config = dec, lm_head, cfg
    return top


def _rand_orth(n: int, gen: torch.Generator) -> torch.Tensor:
    q, r = torch.linalg.qr(torch.randn((n, n), generator=gen, dtype=torch.float64))
    signs = torch.sign(torch.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs.unsqueeze(0)


def _build_mini_model_and_fixture(
    *, interleaved_q_gate: bool, include_self_attn_on_gqa: bool = True, seed: int = 20261129
) -> tuple[nn.Module, list[RelationalMatchPair], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct miniature `d = 48` model and 6-pair / 3-edge-type intra-DDL discrimination fixture."""
    gen = torch.Generator().manual_seed(seed)
    one_plus = interleaved_q_gate
    cfg = SimpleNamespace(
        model_type="qwen3_5" if interleaved_q_gate else "qwen3",
        hidden_size=D_MODEL, intermediate_size=BASE_M, num_attention_heads=NUM_Q_H,
        num_key_value_heads=NUM_KV_H, head_dim=HEAD_DIM, rms_norm_eps=1e-6,
        partial_rotary_factor=PARTIAL_ROTARY_FACTOR,
        rope_parameters={"partial_rotary_factor": PARTIAL_ROTARY_FACTOR},
    )
    gamma_in_1, gamma_post_1 = 1.0 + 0.05 * torch.randn(D_MODEL, generator=gen), 1.0 + 0.05 * torch.randn(D_MODEL, generator=gen)
    gamma_in_0, gamma_post_0 = 1.0 + 0.05 * torch.randn(D_MODEL, generator=gen), 1.0 + 0.05 * torch.randn(D_MODEL, generator=gen)
    q_norm_s, k_norm_s = 1.0 + 0.04 * torch.randn(HEAD_DIM, generator=gen), 1.0 + 0.04 * torch.randn(HEAD_DIM, generator=gen)

    # Full-rank forbidden subspace `[W_V * gamma_in; v_forb_basis]` (`16 + 4 = 20` dims out of `d = 48`).
    u_all = _rand_orth(D_MODEL, gen)
    wv_eff, v_forb_basis = u_all[:, :16].T, u_all[:, 16:20].T.float().contiguous()
    wv_weight = (wv_eff / gamma_in_1.double().unsqueeze(0)).float()
    forb_stack = torch.cat([wv_weight.double() * gamma_in_1.double().unsqueeze(0), v_forb_basis.double()], dim=0)
    _, _, vh_full = torch.linalg.svd(forb_stack, full_matrices=True)
    q_null = vh_full[20:]
    c_carr, u_feat = q_null[:12], q_null[12:28].float()

    rot_q0, rot_q1 = _rand_orth(PASS_D, gen), _rand_orth(PASS_D, gen)
    wk = torch.zeros((NUM_KV_H * HEAD_DIM, D_MODEL), dtype=torch.float64)
    wk[:ROT_D] = (0.15 * q_null[12:16]) / gamma_in_1.double().unsqueeze(0)
    wk[ROT_D:HEAD_DIM] = (2.4 * c_carr) / gamma_in_1.double().unsqueeze(0)

    q_rows = (2 * NUM_Q_H * HEAD_DIM) if interleaved_q_gate else (NUM_Q_H * HEAD_DIM)
    wq = torch.zeros((q_rows, D_MODEL), dtype=torch.float64)
    for h, rot_h in enumerate((rot_q0, rot_q1)):
        r0 = (h * 2 * HEAD_DIM) if interleaved_q_gate else (h * HEAD_DIM)
        wq[r0 : r0 + ROT_D] = (0.15 * q_null[12:16]) / gamma_in_1.double().unsqueeze(0)
        wq[r0 + ROT_D : r0 + HEAD_DIM] = (2.4 * (rot_h @ c_carr)) / gamma_in_1.double().unsqueeze(0)
        if interleaved_q_gate:
            wq[r0 + HEAD_DIM : r0 + 2 * HEAD_DIM] = (0.35 * q_null[13:14].expand(HEAD_DIM, D_MODEL)) / gamma_in_1.double().unsqueeze(0)

    wo = torch.cat([wv_eff.T, 0.85 * wv_eff.T], dim=1).float()
    sa_1 = None
    if include_self_attn_on_gqa:
        sa_1 = _MiniSelfAttn(interleaved_q_gate=interleaved_q_gate, one_plus=one_plus, q_s=q_norm_s, k_s=k_norm_s)
        with torch.no_grad():
            sa_1.q_proj.weight.copy_(wq.float())
            sa_1.k_proj.weight.copy_(wk.float())
            sa_1.v_proj.weight.copy_(wv_weight)
            sa_1.o_proj.weight.copy_(wo)

    l0 = _MiniDecoderLayer(one_plus=one_plus, in_s=gamma_in_0, post_s=gamma_post_0, sa=None, gen=gen)
    l1 = _MiniDecoderLayer(one_plus=one_plus, in_s=gamma_in_1, post_s=gamma_post_1, sa=sa_1, gen=gen)
    final_norm = _MiniRMSNorm(D_MODEL, one_plus=one_plus, init_scale=torch.ones(D_MODEL))
    embed, lm_head = nn.Embedding(VOCAB_SIZE, D_MODEL), nn.Linear(D_MODEL, VOCAB_SIZE, bias=False)
    with torch.no_grad():
        lm_w = 0.2 * torch.randn((VOCAB_SIZE, D_MODEL), generator=gen)
        lm_w[:16] = wv_eff.float()
        lm_head.weight.copy_(lm_w)
        embed.weight.copy_(lm_w)
    model = _wrap_causal_lm(nn.ModuleList([l0, l1]), final_norm, embed, lm_head, cfg)
    return model, *_relation_fixture(u_feat), v_forb_basis


def _relation_fixture(u_feat: torch.Tensor, context_scale: float = 0.22):
    v_ddl_cur, v_qry_cur, v_ddl_off, v_qry_off = u_feat[0], u_feat[1], u_feat[2], u_feat[3]
    v_bg_a, v_bg_b, edge_vecs, ctx_vecs = u_feat[4], u_feat[5], u_feat[6:9], u_feat[9:15]
    rms_s = math.sqrt(u_feat.shape[-1])
    cur_amp, edge_amp, ctx_amp = 0.80 * rms_s, 0.55 * rms_s, context_scale * rms_s

    pairs: list[RelationalMatchPair] = []
    for i in range(6):
        c = i % 3
        other_cs = [alt for alt in range(3) if alt != c]
        ctx_ddl, ang = ctx_amp * ctx_vecs[i], 0.45 * float(i + 1)
        ctx_qry = ctx_amp * (math.cos(ang) * ctx_vecs[i] + math.sin(ang) * u_feat[15])
        x_ddl_pos = cur_amp * v_ddl_cur + edge_amp * edge_vecs[c] + ctx_ddl
        x_ddl_decoys = torch.stack([cur_amp * v_ddl_cur + edge_amp * edge_vecs[a] + ctx_ddl for a in other_cs], dim=0)
        x_qry_pos = cur_amp * v_qry_cur + edge_amp * edge_vecs[c] + ctx_qry
        pairs.append(RelationalMatchPair(x_ddl_pos, x_qry_pos, x_ddl_decoys, x_ddl_pos, x_qry_pos, x_ddl_decoys))

    X_ddl_off = torch.stack([cur_amp * v_ddl_off + 0.35 * edge_amp * edge_vecs[r % 3] + ctx_amp * ctx_vecs[r % 6] for r in range(24)])
    X_qry_off = torch.stack([cur_amp * v_qry_off + 0.35 * edge_amp * edge_vecs[r % 3] + ctx_amp * ctx_vecs[(r + 2) % 6] for r in range(24)])
    X_bg = torch.stack(
        [cur_amp * (math.cos(0.3 * r) * v_bg_a + math.sin(0.3 * r) * v_bg_b) + 0.25 * edge_amp * edge_vecs[r % 3] for r in range(32)]
    )
    return pairs, X_ddl_off, X_qry_off, X_bg


def _square_gate_fixture():
    query_heads, kv_heads, d_model, head = 4, 2, 4 * HEAD_DIM, 2
    gen = torch.Generator().manual_seed(80235)
    gamma = 1.0 + 0.05 * torch.randn(d_model, generator=gen)
    basis = _rand_orth(d_model, gen).T
    value = basis[:32]
    gate = basis.reshape(query_heads, HEAD_DIM, d_model)
    forbidden, carriers, features = basis[48:52], basis[52:], basis[:16]
    q_and_k = torch.cat((0.15 * features[:ROT_D], 2.4 * carriers))
    head_scale = torch.ones(HEAD_DIM)
    attention = _MiniSelfAttn(interleaved_q_gate=True, one_plus=True, q_s=head_scale, k_s=head_scale,
                              d_model=d_model, query_heads=query_heads, kv_heads=kv_heads)
    with torch.no_grad():
        q_weight = torch.cat((q_and_k.expand(query_heads, -1, -1), gate), dim=1)
        attention.q_proj.weight.copy_(q_weight.reshape(-1, d_model) / gamma)
        attention.k_proj.weight.copy_(q_and_k.repeat(kv_heads, 1) / gamma)
        attention.v_proj.weight.copy_(value / gamma)
    layers = nn.ModuleList([
        _MiniDecoderLayer(one_plus=True, in_s=gamma, post_s=gamma, sa=sa, gen=gen)
        for sa in (None, attention)
    ])
    model = _wrap_causal_lm(layers, _MiniRMSNorm(d_model, one_plus=True, init_scale=gamma),
                            nn.Embedding(VOCAB_SIZE, d_model), nn.Linear(d_model, VOCAB_SIZE, bias=False),
                            SimpleNamespace(model_type="qwen3_5", partial_rotary_factor=PARTIAL_ROTARY_FACTOR))
    fit, ddl_off, qry_off, bg = _relation_fixture(features.float(), context_scale=0.)
    held, *_ = _relation_fixture(features.float(), context_scale=0.22)
    return model, fit[:3], held[3:], ddl_off, qry_off, bg, forbidden.float(), head


def _eval_entries_delta(coefficients, X: torch.Tensor) -> tuple[torch.Tensor, float]:
    act = F.silu(X @ coefficients.gate.T) * (X @ coefficients.up.T)
    return act @ coefficients.down, float(act.abs().max())


def _nope_pair_margins(
    model: nn.Module, pairs: list[RelationalMatchPair], copy_heads: tuple[int, ...], dh_k_fn: object, dh_q_fn: object
) -> list[float]:
    layer = model.model.layers[GQA_LAYER]
    sa = layer.self_attn
    dev = torch.device("cpu")
    gamma_in = _get_norm_multiplier(layer.input_layernorm, D_MODEL, dev, model=model)
    q_scale = _get_norm_multiplier(sa.q_norm, HEAD_DIM, dev, model=model)
    k_scale = _get_norm_multiplier(sa.k_norm, HEAD_DIM, dev, model=model)
    wq, wk = sa.q_proj.weight.detach().float(), sa.k_proj.weight.detach().float()
    interleaved = int(wq.shape[0]) == 2 * NUM_Q_H * HEAD_DIM

    margins: list[float] = []
    for p in pairs:
        h_q = apply_exact_rmsnorm(p.x_qry_pos.unsqueeze(0) + dh_q_fn(p.x_qry_pos.unsqueeze(0)), gamma_in)  # type: ignore[operator]
        h_kp = apply_exact_rmsnorm(p.x_ddl_pos.unsqueeze(0) + dh_k_fn(p.x_ddl_pos.unsqueeze(0)), gamma_in)  # type: ignore[operator]
        h_kd = apply_exact_rmsnorm(p.x_ddl_decoys + dh_k_fn(p.x_ddl_decoys), gamma_in)  # type: ignore[operator]
        k_pos = apply_exact_rmsnorm((h_kp @ wk.T).view(1, NUM_KV_H, HEAD_DIM), k_scale)[0, 0, ROT_D:HEAD_DIM]
        k_dec = apply_exact_rmsnorm((h_kd @ wk.T).view(-1, NUM_KV_H, HEAD_DIM), k_scale)[:, 0, ROT_D:HEAD_DIM]
        q_proj_out = h_q @ wq.T
        q_raw = (
            torch.chunk(q_proj_out.view(1, NUM_Q_H, 2 * HEAD_DIM), 2, dim=-1)[0]
            if interleaved
            else q_proj_out.view(1, NUM_Q_H, HEAD_DIM)
        )
        q_normed = apply_exact_rmsnorm(q_raw, q_scale)[0, :, ROT_D:HEAD_DIM]
        inv_sqrt = 1.0 / math.sqrt(float(HEAD_DIM))
        diffs = [float((q_normed[h] @ k_pos - (k_dec @ q_normed[h]).mean()).item()) * inv_sqrt for h in copy_heads]
        margins.append(sum(diffs) / float(len(diffs)))
    return margins


class RelationalBridgeTests(unittest.TestCase):
    def test_head_tangent_matches_rmsnorm_directional_derivative(self):
        from mech_interp.circuit_gpu_fitter.transport.relational_bridge import _head_norm_tangent
        rows = torch.tensor([[2., 1., -1.], [-1., 3., 0.]], dtype=torch.float64)
        scale = torch.tensor([1., .7, 1.2], dtype=torch.float64)
        norm = _MiniRMSNorm(3, one_plus=False, init_scale=scale)
        exact = torch.stack([torch.autograd.functional.jacobian(
            lambda x: scale * x * (x.square().mean() + norm.eps).rsqrt(), row) for row in rows]).mean(0)
        torch.testing.assert_close(_head_norm_tangent(norm, rows, scale, norm.eps), exact)

    def _assert_coefficients(self, coefficients, rank_r: int, d_model: int = D_MODEL) -> torch.Tensor:
        for tensor in (coefficients.gate, coefficients.up, coefficients.down):
            self.assertEqual(tensor.shape, (2 * rank_r, d_model))
            self.assertTrue(torch.isfinite(tensor).all())
        return coefficients.down.T.double()

    def test_constant_spotlight_cannot_discriminate_same_ddl_decoys(self) -> None:
        for interleaved in (True, False):
            model, pairs, *_ = _build_mini_model_and_fixture(interleaved_q_gate=interleaved)
            v_ddl_cur = F.normalize(pairs[0].x_ddl_pos + pairs[0].x_ddl_decoys.sum(dim=0), dim=0)
            for p in pairs:
                self.assertEqual(tuple(p.x_ddl_decoys.shape), (2, D_MODEL))
                pos_norm = float(p.x_ddl_pos.norm().item())
                for m in range(2):
                    self.assertAlmostEqual(pos_norm, float(p.x_ddl_decoys[m].norm().item()), places=5)
                    self.assertAlmostEqual(
                        float((p.x_ddl_pos @ v_ddl_cur).item()), float((p.x_ddl_decoys[m] @ v_ddl_cur).item()), places=5
                    )
            base_m = _nope_pair_margins(model, pairs, (0, 1), torch.zeros_like, torch.zeros_like)
            gen = torch.Generator().manual_seed(99)
            const_k, const_q = torch.randn(D_MODEL, generator=gen), torch.randn(D_MODEL, generator=gen)
            spot_m = _nope_pair_margins(
                model, pairs, (0, 1), lambda x: const_k.unsqueeze(0).expand_as(x), lambda x: const_q.unsqueeze(0).expand_as(x)
            )
            self.assertAlmostEqual(sum(base_m) / len(base_m), 0.0, places=6)
            self.assertAlmostEqual(sum(spot_m) / len(spot_m), 0.0, places=6)

    def test_interleaved_qwen35_intra_ddl_discrimination_and_nullspace_guards(self) -> None:
        model, pairs, X_ddl_off, X_qry_off, X_bg, v_forb = _build_mini_model_and_fixture(interleaved_q_gate=True)
        self.assertEqual(tuple(model.model.layers[GQA_LAYER].self_attn.q_proj.weight.shape), (2 * NUM_Q_H * HEAD_DIM, D_MODEL))
        receipt = fit_relational_bridge(
            model, GQA_LAYER, pairs, X_ddl_off, X_qry_off, X_bg,
            v_forb_basis=v_forb, rank_r=3,
        )
        self.assertIsInstance(receipt, RelationalBridgeReceipt)
        self.assertEqual((receipt.upstream_layer, receipt.gqa_layer, receipt.rank_r), (0, GQA_LAYER, 3))
        self.assertTrue(1 <= len(receipt.copy_heads) <= NUM_Q_H and set(receipt.copy_heads).issubset({0, 1}))
        self.assertGreater(receipt.mean_matched_vs_decoy_margin_after, receipt.mean_matched_vs_decoy_margin_before + 1.0)
        self.assertLess(receipt.q_gate_leak_max, 1e-5)
        self.assertLess(receipt.wv_leak_max, 1e-5)
        self.assertLess(receipt.forb_leak_max, 1e-5)
        self.assertLess(receipt.off_cursor_act_max, 0.02)

        wd_k = self._assert_coefficients(receipt.key, rank_r=3)
        wd_q = self._assert_coefficients(receipt.query, rank_r=3)
        wd_all = torch.cat([wd_k, wd_q], dim=1)
        gamma_in = _get_norm_multiplier(model.model.layers[GQA_LAYER].input_layernorm, D_MODEL, torch.device("cpu"), model=model).double()
        wv_scaled = model.model.layers[GQA_LAYER].self_attn.v_proj.weight.detach().double() * gamma_in.unsqueeze(0)
        self.assertLess(float((wv_scaled @ wd_all).norm(dim=0).max().item()), 1e-5)
        self.assertLess(float((v_forb.double() @ wd_all).norm(dim=0).max().item()), 1e-5)

        _, off_k = _eval_entries_delta(receipt.key, torch.cat([X_ddl_off, X_bg], dim=0))
        _, off_q = _eval_entries_delta(receipt.query, torch.cat([X_qry_off, X_bg], dim=0))
        self.assertLess(max(off_k, off_q), 0.02)

        post_margins = _nope_pair_margins(
            model, pairs, receipt.copy_heads,
            lambda x: _eval_entries_delta(receipt.key, x)[0],
            lambda x: _eval_entries_delta(receipt.query, x)[0],
        )
        self.assertTrue(all(m > 0.5 for m in post_margins), f"Expected all 6 pairs positive, got {post_margins}")
        self.assertGreater(sum(post_margins) / len(post_margins), 1.0)

    def test_rectangular_qwen3_q_proj_layout_and_none_forb_basis(self) -> None:
        model, pairs, X_ddl_off, X_qry_off, X_bg, _ = _build_mini_model_and_fixture(interleaved_q_gate=False, seed=20261130)
        self.assertEqual(tuple(model.model.layers[GQA_LAYER].self_attn.q_proj.weight.shape), (NUM_Q_H * HEAD_DIM, D_MODEL))
        receipt = fit_relational_bridge(
            model, GQA_LAYER, pairs, X_ddl_off, X_qry_off, X_bg,
            v_forb_basis=None, rank_r=3,
        )
        self.assertGreater(receipt.mean_matched_vs_decoy_margin_after, receipt.mean_matched_vs_decoy_margin_before + 1.0)
        self.assertLess(receipt.q_gate_leak_max, 1e-5)
        self.assertLess(receipt.wv_leak_max, 1e-5)
        self.assertLess(receipt.forb_leak_max, 1e-5)
        self.assertLess(receipt.off_cursor_act_max, 0.02)
        self._assert_coefficients(receipt.key, rank_r=3)
        self._assert_coefficients(receipt.query, rank_r=3)

    def test_square_full_rank_interleaved_gate_protects_the_declared_head_and_all_values(self) -> None:
        model, pairs, held, ddl_off, qry_off, bg, forbidden, head = _square_gate_fixture()
        layer = model.model.layers[GQA_LAYER]
        gamma = _get_norm_multiplier(layer.input_layernorm, 64, torch.device("cpu"), model=model).double()
        gate = layer.self_attn.q_proj.weight.detach().double().reshape(4, 2 * HEAD_DIM, 64)[:, HEAD_DIM:] * gamma
        self.assertEqual(torch.linalg.matrix_rank(gate.reshape(64, 64)).item(), 64)
        with self.assertRaisesRegex(ValueError, "Nullspace dimension 0"):
            fit_relational_bridge(model, GQA_LAYER, pairs, ddl_off, qry_off, bg,
                                  v_forb_basis=forbidden, rank_r=3, requested_heads=(0, 1, 2, 3))
        receipt = fit_relational_bridge(model, GQA_LAYER, pairs, ddl_off, qry_off, bg,
                                        v_forb_basis=forbidden, rank_r=3, guard_pairs=held,
                                        requested_heads=(head,))
        self.assertEqual(receipt.copy_heads, (head,))
        self.assertEqual(receipt.rank_r, 3)
        wd_k = self._assert_coefficients(receipt.key, rank_r=3, d_model=64)
        wd_q = self._assert_coefficients(receipt.query, rank_r=3, d_model=64)
        self.assertEqual(torch.linalg.matrix_rank(wd_k).item(), 3)
        self.assertEqual(torch.linalg.matrix_rank(wd_q).item(), 3)
        columns = torch.cat((wd_k, wd_q), dim=1)
        values = layer.self_attn.v_proj.weight.detach().double() * gamma
        for rows, recorded in ((values, receipt.wv_leak_max), (gate[head], receipt.q_gate_leak_max),
                               (forbidden.double(), receipt.forb_leak_max)):
            leak = float((rows @ columns).norm(dim=0).max())
            self.assertLess(leak, 1e-5)
            self.assertAlmostEqual(leak, recorded)
        off_head = gate[[h for h in range(4) if h != head]].reshape(-1, 64)
        leak = float((off_head @ columns).norm(dim=0).max())
        self.assertGreater(leak, 0.1)
        self.assertAlmostEqual(leak, receipt.q_gate_off_head_leak_max)
        self.assertLess(receipt.off_cursor_act_max, 0.02)
        guard_before, guard_after = receipt.guard_margins
        self.assertGreater(guard_after, guard_before + 1.0)
        native = fit_relational_bridge(model, GQA_LAYER, pairs, ddl_off, qry_off, bg,
                                       v_forb_basis=forbidden, rank_r=1, guard_pairs=held,
                                       requested_heads=(head,))
        self.assertEqual((native.rank_r, native.copy_heads), (1, (head,)))
        guard_before, guard_after = native.guard_margins
        self.assertGreater(guard_after, guard_before + 0.1)

    def test_square_rank_deficient_gate_keeps_full_head_protection(self):
        model, pairs, _, ddl_off, qry_off, bg, forbidden, head = _square_gate_fixture()
        layer = model.model.layers[GQA_LAYER]
        with torch.no_grad():
            gates = layer.self_attn.q_proj.weight.reshape(4, 2 * HEAD_DIM, 64)[:, HEAD_DIM:]
            # Six independent carrier constraints leave exactly 2r dimensions after V and the forbidden basis.
            gates[3].copy_(gates[3, 4:10][torch.arange(HEAD_DIM) % 6])
        gamma = _get_norm_multiplier(layer.input_layernorm, 64, torch.device("cpu"), model=model).double()
        gates = gates.detach().double().reshape(64, 64) * gamma
        self.assertEqual(torch.linalg.matrix_rank(gates).item(), 54)
        fit = fit_relational_bridge(model, GQA_LAYER, pairs, ddl_off, qry_off, bg, rank_r=3,
                                    requested_heads=(head,), v_forb_basis=forbidden)
        self.assertIsNone(fit.q_gate_off_head_leak_max)
        columns = torch.cat((fit.key.down, fit.query.down)).double().T
        self.assertLess(float((gates @ columns).norm(dim=0).max()), 1e-5)
        with self.assertRaisesRegex(ValueError, "Nullspace dimension 0"):
            fit_relational_bridge(model, GQA_LAYER, pairs, ddl_off, qry_off, bg, rank_r=3,
                                  requested_heads=(head,), v_forb_basis=torch.eye(64))

    def test_fit_caps_each_matched_raw_residual_and_guard_cannot_retune(self):
        model, pairs, ddl_off, qry_off, bg, forbidden = _build_mini_model_and_fixture(interleaved_q_gate=True)

        def fit(rows, guard=()):
            return fit_relational_bridge(model, GQA_LAYER, rows, ddl_off, qry_off, bg, rank_r=3,
                                         v_forb_basis=forbidden, guard_pairs=guard)

        def observed_ratios(receipt, rows):
            ratios = []
            for row in rows:
                for coef, x, h in ((receipt.key, row.x_ddl_pos[None], row.ddl_residual[None]),
                                   (receipt.query, row.x_qry_pos[None], row.query_residual[None]),
                                   (receipt.key, row.x_ddl_decoys, row.decoy_residuals)):
                    delta, _ = _eval_entries_delta(coef, x)
                    ratios.extend((delta.double().norm(dim=1) / h.double().norm(dim=1)).tolist())
            return ratios

        baseline = fit(pairs)
        self.assertIsNone(baseline.guard_max_on_write_ratio)
        for attr in ("ddl_residual", "query_residual", "decoy_residuals"):
            with self.subTest(attr=attr):
                # One raw row is 50x smaller with exactly the same normalized writer operand.
                raw = getattr(pairs[0], attr).clone()
                if raw.ndim == 1:
                    raw *= .02
                else:
                    raw[0] *= .02
                outliers = [replace(pairs[0], **{attr: raw}), *pairs[1:]]
                self.assertGreater(max(observed_ratios(baseline, outliers)), .18)
                constrained = fit(outliers)
                actual = observed_ratios(constrained, outliers)
                self.assertLessEqual(max(actual), .18)
                self.assertAlmostEqual(max(actual), constrained.fit_max_on_write_ratio, places=6)
                self.assertAlmostEqual(median(actual), constrained.fit_median_on_write_ratio, places=6)
                with self.assertRaisesRegex(ValueError, "guard ON write / raw residual ratio"):
                    fit(pairs, outliers)

        # Increasing only Guard's raw norms changes its measurement, never the published coefficients.
        larger = [replace(p, ddl_residual=p.ddl_residual * 2, query_residual=p.query_residual * 2,
                          decoy_residuals=p.decoy_residuals * 2) for p in pairs]
        checked = fit(pairs, larger)
        for side in ("key", "query"):
            for term in ("gate", "up", "down"):
                torch.testing.assert_close(getattr(getattr(baseline, side), term),
                                           getattr(getattr(checked, side), term), rtol=0, atol=0)
        actual = observed_ratios(checked, larger)
        self.assertAlmostEqual(max(actual), checked.guard_max_on_write_ratio, places=6)
        self.assertAlmostEqual(median(actual), checked.guard_median_on_write_ratio, places=6)

    def test_zero_raw_residual_accepts_only_an_exactly_zero_write(self):
        from mech_interp.circuit_gpu_fitter.transport.relational_bridge import _write_ratios

        writes = torch.tensor([[0.], [1e-30], [2e-30]], dtype=torch.float64)
        raw = torch.tensor([[0.], [0.], [1e-30]], dtype=torch.float64)
        self.assertEqual(_write_ratios(writes, raw).tolist(), [0., math.inf, 2.])
        model, pairs, ddl_off, qry_off, bg, _ = _build_mini_model_and_fixture(interleaved_q_gate=True)
        raw_zero = replace(pairs[0], query_residual=torch.zeros_like(pairs[0].query_residual))
        with self.assertRaisesRegex(ValueError, "zero raw residual"):
            fit_relational_bridge(model, GQA_LAYER, [raw_zero, *pairs[1:]], ddl_off, qry_off, bg, rank_r=3)
        with self.assertRaisesRegex(ValueError, "fit.*query_residual invalid shape"):
            fit_relational_bridge(model, GQA_LAYER, [replace(raw_zero, query_residual=None), *pairs[1:]],
                                  ddl_off, qry_off, bg, rank_r=3)

    def test_fail_closed_validation_errors(self) -> None:
        model, pairs, X_ddl_off, X_qry_off, X_bg, v_forb = _build_mini_model_and_fixture(interleaved_q_gate=True)
        for bad_layer in (-1, 0, 2, 5):
            with self.subTest(bad_layer=bad_layer), self.assertRaises(ValueError):
                fit_relational_bridge(model, bad_layer, pairs, X_ddl_off, X_qry_off, X_bg)
        with self.assertRaises(ValueError):
            fit_relational_bridge(model, GQA_LAYER, [], X_ddl_off, X_qry_off, X_bg)
        for bad_rank in (0, -1):
            with self.subTest(bad_rank=bad_rank), self.assertRaises(ValueError):
                fit_relational_bridge(model, GQA_LAYER, pairs, X_ddl_off, X_qry_off, X_bg, rank_r=bad_rank)
        no_attn_model, *_ = _build_mini_model_and_fixture(interleaved_q_gate=True, include_self_attn_on_gqa=False)
        with self.assertRaises(ValueError):
            fit_relational_bridge(no_attn_model, GQA_LAYER, pairs, X_ddl_off, X_qry_off, X_bg, v_forb_basis=v_forb)

    def test_mixed_device_model_and_inputs_pin_to_fit_keys_device(self) -> None:
        sim_cuda = torch.device("cuda", 0)

        class _SimDevTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, data: torch.Tensor, sim_dev: torch.device) -> "_SimDevTensor":
                inst = torch.Tensor._make_subclass(cls, data.as_subclass(torch.Tensor).detach().clone(), False)
                inst._sim_dev = sim_dev
                return inst

            @property
            def device(self) -> torch.device:  # type: ignore[override]
                return self._sim_dev

            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                kwargs = {} if kwargs is None else dict(kwargs)
                if func in (torch.Tensor.to, torch.Tensor.float, torch.Tensor.double):
                    self_t = args[0]
                    raw = self_t.as_subclass(torch.Tensor)
                    dev = kwargs.get("device")
                    dtype = torch.float32 if func is torch.Tensor.float else (
                        torch.float64 if func is torch.Tensor.double else kwargs.get("dtype")
                    )
                    for a in args[1:]:
                        if isinstance(a, (str, torch.device)):
                            dev = a
                        elif isinstance(a, torch.dtype):
                            dtype = a
                        elif isinstance(a, torch.Tensor):
                            dev, dtype = a.device, a.dtype
                    t_dev = getattr(self_t, "_sim_dev", raw.device) if dev is None else torch.device(dev)
                    out = raw.to(dtype=dtype) if dtype is not None else raw.clone()
                    return out if t_dev.type == "cpu" else cls(out, t_dev)

                devs = set()
                def _unwrap(x):
                    if isinstance(x, torch.Tensor):
                        devs.add(x.device)
                        return x.as_subclass(torch.Tensor)
                    if isinstance(x, (list, tuple)):
                        return type(x)(_unwrap(v) for v in x)
                    return x

                u_args = tuple(_unwrap(a) for a in args)
                u_kwargs = {k: _unwrap(v) for k, v in kwargs.items()}
                if len(devs) > 1:
                    raise RuntimeError(f"Expected all tensors to be on the same device, got {devs}")
                res = func(*u_args, **u_kwargs)
                only_dev = next(iter(devs), torch.device("cpu"))
                if only_dev.type != "cpu" and isinstance(res, torch.Tensor):
                    return cls(res, only_dev)
                return res

        def _wrap_module_params(mod: nn.Module, dev: torch.device) -> None:
            for sub in mod.modules():
                for name, p in list(sub._parameters.items()):
                    if p is not None:
                        sub._parameters[name] = _SimDevTensor(p, dev)  # type: ignore[assignment]

        # 1. Full model (`wq..wo`, biases, RMSNorms), `v_forb_basis`, OFF rows, and `guard_pairs` on `cuda:0`
        #    while `fit` rows sit on `cpu` (`submerged_qwen.py` topology).
        model_ref, pairs, X_ddl_off, X_qry_off, X_bg, v_forb = _build_mini_model_and_fixture(interleaved_q_gate=True)
        sa_ref = model_ref.model.layers[GQA_LAYER].self_attn
        sa_ref.q_proj.bias = nn.Parameter(torch.zeros(sa_ref.q_proj.weight.shape[0]))
        sa_ref.k_proj.bias = nn.Parameter(torch.zeros(sa_ref.k_proj.weight.shape[0]))
        fit_rows = pairs
        guard_rows = [
            replace(p, ddl_residual=p.ddl_residual * 1.25, query_residual=p.query_residual * 1.25, decoy_residuals=p.decoy_residuals * 1.25)
            for p in pairs
        ]
        expected = fit_relational_bridge(
            model_ref, GQA_LAYER, fit_rows, X_ddl_off, X_qry_off, X_bg,
            v_forb_basis=v_forb, rank_r=3, guard_pairs=guard_rows,
        )

        model_cuda, *_ = _build_mini_model_and_fixture(interleaved_q_gate=True)
        sa_cuda = model_cuda.model.layers[GQA_LAYER].self_attn
        sa_cuda.q_proj.bias = nn.Parameter(torch.zeros(sa_cuda.q_proj.weight.shape[0]))
        sa_cuda.k_proj.bias = nn.Parameter(torch.zeros(sa_cuda.k_proj.weight.shape[0]))
        _wrap_module_params(model_cuda, sim_cuda)
        guard_cuda = [
            RelationalMatchPair(*(
                _SimDevTensor(getattr(p, k), sim_cuda)
                for k in ("x_ddl_pos", "x_qry_pos", "x_ddl_decoys", "ddl_residual", "query_residual", "decoy_residuals")
            ))
            for p in guard_rows
        ]
        got_full = fit_relational_bridge(
            model_cuda, GQA_LAYER, fit_rows,
            _SimDevTensor(X_ddl_off, sim_cuda),
            _SimDevTensor(X_qry_off, sim_cuda),
            _SimDevTensor(X_bg, sim_cuda),
            v_forb_basis=_SimDevTensor(v_forb, sim_cuda),
            rank_r=3,
            guard_pairs=guard_cuda,
        )
        for side in ("key", "query"):
            for term in ("gate", "up", "down"):
                t_got = getattr(getattr(got_full, side), term)
                self.assertEqual(t_got.device, torch.device("cpu"))
                torch.testing.assert_close(t_got, getattr(getattr(expected, side), term), rtol=0, atol=0)
        self.assertEqual(got_full.guard_margins, expected.guard_margins)

        # 2. Sharded `embed_tokens` + `nn.LayerNorm` norms on `cuda:0` while `wv`/`wo` and `fit` rows sit on `cpu`.
        model_ln, *_ = _build_mini_model_and_fixture(interleaved_q_gate=False, seed=20261130)
        l_gqa = model_ln.model.layers[GQA_LAYER]
        l_gqa.input_layernorm = nn.LayerNorm(D_MODEL)
        l_gqa.self_attn.q_norm = nn.LayerNorm(HEAD_DIM)
        l_gqa.self_attn.k_norm = nn.LayerNorm(HEAD_DIM)
        expected_ln = fit_relational_bridge(model_ln, GQA_LAYER, pairs, X_ddl_off, X_qry_off, X_bg, rank_r=2)
        _wrap_module_params(model_ln.model.embed_tokens, sim_cuda)
        _wrap_module_params(l_gqa.input_layernorm, sim_cuda)
        _wrap_module_params(l_gqa.self_attn.q_norm, sim_cuda)
        _wrap_module_params(l_gqa.self_attn.k_norm, sim_cuda)
        got_ln = fit_relational_bridge(model_ln, GQA_LAYER, pairs, X_ddl_off, X_qry_off, X_bg, rank_r=2)
        for side in ("key", "query"):
            for term in ("gate", "up", "down"):
                torch.testing.assert_close(getattr(getattr(got_ln, side), term), getattr(getattr(expected_ln, side), term))


if __name__ == "__main__":
    unittest.main()
