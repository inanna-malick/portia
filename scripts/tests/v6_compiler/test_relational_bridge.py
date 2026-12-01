"""Adversarial offline CPU tests for Station S2 (`compile_rank_r_nope_relational_bridge`)."""
from __future__ import annotations

import math
from pathlib import Path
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
from mech_interp.v6_compiler import (  # noqa: E402
    RelationalBridgeReceipt,
    RelationalMatchPair,
    compile_rank_r_nope_relational_bridge,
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
    def __init__(self, *, interleaved_q_gate: bool, one_plus: bool, q_s: torch.Tensor, k_s: torch.Tensor) -> None:
        super().__init__()
        q_out = (2 * NUM_Q_H * HEAD_DIM) if interleaved_q_gate else (NUM_Q_H * HEAD_DIM)
        self.head_dim, self.num_heads, self.num_key_value_heads = HEAD_DIM, NUM_Q_H, NUM_KV_H
        self.q_proj = nn.Linear(D_MODEL, q_out, bias=False)
        self.k_proj = nn.Linear(D_MODEL, NUM_KV_H * HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(D_MODEL, NUM_KV_H * HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(NUM_Q_H * HEAD_DIM, D_MODEL, bias=False)
        self.q_norm = _MiniRMSNorm(HEAD_DIM, one_plus=one_plus, init_scale=q_s)
        self.k_norm = _MiniRMSNorm(HEAD_DIM, one_plus=one_plus, init_scale=k_s)


class _MiniDecoderLayer(nn.Module):
    def __init__(self, *, one_plus: bool, in_s: torch.Tensor, post_s: torch.Tensor, sa: _MiniSelfAttn | None, gen: torch.Generator) -> None:
        super().__init__()
        self.input_layernorm = _MiniRMSNorm(D_MODEL, one_plus=one_plus, init_scale=in_s)
        self.post_attention_layernorm = _MiniRMSNorm(D_MODEL, one_plus=one_plus, init_scale=post_s)
        if sa is not None:
            self.self_attn = sa
        self.mlp = _MiniMLP(D_MODEL, BASE_M, gen)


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

    v_ddl_cur, v_qry_cur, v_ddl_off, v_qry_off = u_feat[0], u_feat[1], u_feat[2], u_feat[3]
    v_bg_a, v_bg_b, edge_vecs, ctx_vecs = u_feat[4], u_feat[5], u_feat[6:9], u_feat[9:15]
    rms_s = math.sqrt(float(D_MODEL))
    cur_amp, edge_amp, ctx_amp = 0.80 * rms_s, 0.55 * rms_s, 0.22 * rms_s

    pairs: list[RelationalMatchPair] = []
    for i in range(6):
        c = i % 3
        other_cs = [alt for alt in range(3) if alt != c]
        ctx_ddl, ang = ctx_amp * ctx_vecs[i], 0.45 * float(i + 1)
        ctx_qry = ctx_amp * (math.cos(ang) * ctx_vecs[i] + math.sin(ang) * u_feat[15])
        x_ddl_pos = cur_amp * v_ddl_cur + edge_amp * edge_vecs[c] + ctx_ddl
        x_ddl_decoys = torch.stack([cur_amp * v_ddl_cur + edge_amp * edge_vecs[a] + ctx_ddl for a in other_cs], dim=0)
        x_qry_pos = cur_amp * v_qry_cur + edge_amp * edge_vecs[c] + ctx_qry
        pairs.append(RelationalMatchPair(x_ddl_pos=x_ddl_pos, x_qry_pos=x_qry_pos, x_ddl_decoys=x_ddl_decoys))

    X_ddl_off = torch.stack([cur_amp * v_ddl_off + 0.35 * edge_amp * edge_vecs[r % 3] + ctx_amp * ctx_vecs[r % 6] for r in range(24)])
    X_qry_off = torch.stack([cur_amp * v_qry_off + 0.35 * edge_amp * edge_vecs[r % 3] + ctx_amp * ctx_vecs[(r + 2) % 6] for r in range(24)])
    X_bg = torch.stack(
        [cur_amp * (math.cos(0.3 * r) * v_bg_a + math.sin(0.3 * r) * v_bg_b) + 0.25 * edge_amp * edge_vecs[r % 3] for r in range(32)]
    )
    return model, pairs, X_ddl_off, X_qry_off, X_bg, v_forb_basis


def _eval_entries_delta(entries: tuple[dict[str, object], ...], X: torch.Tensor) -> tuple[torch.Tensor, float]:
    dh, max_act = torch.zeros_like(X, dtype=torch.float32), 0.0
    for ent in entries:
        wg, wu = torch.tensor(ent["w_gate"], dtype=torch.float32), torch.tensor(ent["w_up"], dtype=torch.float32)
        wd = torch.tensor(ent["w_down"], dtype=torch.float32)
        act = F.silu(X @ wg.T) * (X @ wu.T)
        max_act = max(max_act, float(act.abs().max().item()))
        dh = dh + act @ wd.T
    return dh, max_act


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
        from mech_interp.v6_compiler.relational_bridge import _head_norm_tangent
        rows = torch.tensor([[2., 1., -1.], [-1., 3., 0.]], dtype=torch.float64)
        scale = torch.tensor([1., .7, 1.2], dtype=torch.float64)
        norm = _MiniRMSNorm(3, one_plus=False, init_scale=scale)
        exact = torch.stack([torch.autograd.functional.jacobian(
            lambda x: scale * x * (x.square().mean() + norm.eps).rsqrt(), row) for row in rows]).mean(0)
        torch.testing.assert_close(_head_norm_tangent(norm, rows, scale, norm.eps), exact)

    def _assert_valid_slot_entries(self, entries: tuple[dict[str, object], ...], expected_lo: int, rank_r: int) -> torch.Tensor:
        self.assertTrue(1 <= len(entries) <= rank_r)
        cursor = expected_lo
        wd_cols: list[torch.Tensor] = []
        for idx, ent in enumerate(entries):
            self.assertTrue({"slot_lo", "slot_hi", "w_gate", "w_up", "w_down"}.issubset(ent.keys()))
            raw_lo, raw_hi = ent["slot_lo"], ent["slot_hi"]
            self.assertTrue(isinstance(raw_lo, int) and not isinstance(raw_lo, bool))
            self.assertTrue(isinstance(raw_hi, int) and not isinstance(raw_hi, bool))
            lo, hi = int(raw_lo), int(raw_hi)
            if idx == 0:
                self.assertEqual(lo, expected_lo)
            self.assertGreaterEqual(lo, cursor)
            self.assertEqual(hi - lo, 2)
            cursor = hi
            for key in ("w_gate", "w_up", "w_down"):
                self.assertIsInstance(ent[key], list)
            wg = torch.tensor(ent["w_gate"], dtype=torch.float64)
            wu = torch.tensor(ent["w_up"], dtype=torch.float64)
            wd = torch.tensor(ent["w_down"], dtype=torch.float64)
            self.assertEqual(tuple(wg.shape), (2, D_MODEL))
            self.assertEqual(tuple(wu.shape), (2, D_MODEL))
            self.assertEqual(tuple(wd.shape), (D_MODEL, 2))
            self.assertTrue(bool(torch.isfinite(wg).all() and torch.isfinite(wu).all() and torch.isfinite(wd).all()))
            wd_cols.append(wd)
        return torch.cat(wd_cols, dim=1)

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
        receipt = compile_rank_r_nope_relational_bridge(
            model, GQA_LAYER, pairs, X_ddl_off, X_qry_off, X_bg,
            v_forb_basis=v_forb, rank_r=3, slot_lo_key=64, slot_lo_qry=80,
        )
        self.assertIsInstance(receipt, RelationalBridgeReceipt)
        self.assertEqual((receipt.upstream_layer, receipt.gqa_layer, receipt.rank_r), (0, GQA_LAYER, 3))
        self.assertTrue(1 <= len(receipt.copy_heads) <= NUM_Q_H and set(receipt.copy_heads).issubset({0, 1}))
        self.assertGreater(receipt.mean_matched_vs_decoy_margin_after, receipt.mean_matched_vs_decoy_margin_before + 1.0)
        self.assertLess(receipt.q_gate_leak_max, 1e-5)
        self.assertLess(receipt.wv_leak_max, 1e-5)
        self.assertLess(receipt.forb_leak_max, 1e-5)
        self.assertLess(receipt.off_cursor_act_max, 0.02)

        wd_k = self._assert_valid_slot_entries(receipt.key_entries, expected_lo=64, rank_r=3)
        wd_q = self._assert_valid_slot_entries(receipt.query_entries, expected_lo=80, rank_r=3)
        wd_all = torch.cat([wd_k, wd_q], dim=1)
        gamma_in = _get_norm_multiplier(model.model.layers[GQA_LAYER].input_layernorm, D_MODEL, torch.device("cpu"), model=model).double()
        wv_scaled = model.model.layers[GQA_LAYER].self_attn.v_proj.weight.detach().double() * gamma_in.unsqueeze(0)
        self.assertLess(float((wv_scaled @ wd_all).norm(dim=0).max().item()), 1e-5)
        self.assertLess(float((v_forb.double() @ wd_all).norm(dim=0).max().item()), 1e-5)

        _, off_k = _eval_entries_delta(receipt.key_entries, torch.cat([X_ddl_off, X_bg], dim=0))
        _, off_q = _eval_entries_delta(receipt.query_entries, torch.cat([X_qry_off, X_bg], dim=0))
        self.assertLess(max(off_k, off_q), 0.02)

        post_margins = _nope_pair_margins(
            model, pairs, receipt.copy_heads,
            lambda x: _eval_entries_delta(receipt.key_entries, x)[0],
            lambda x: _eval_entries_delta(receipt.query_entries, x)[0],
        )
        self.assertTrue(all(m > 0.5 for m in post_margins), f"Expected all 6 pairs positive, got {post_margins}")
        self.assertGreater(sum(post_margins) / len(post_margins), 1.0)

    def test_rectangular_qwen3_q_proj_layout_and_none_forb_basis(self) -> None:
        model, pairs, X_ddl_off, X_qry_off, X_bg, _ = _build_mini_model_and_fixture(interleaved_q_gate=False, seed=20261130)
        self.assertEqual(tuple(model.model.layers[GQA_LAYER].self_attn.q_proj.weight.shape), (NUM_Q_H * HEAD_DIM, D_MODEL))
        receipt = compile_rank_r_nope_relational_bridge(
            model, GQA_LAYER, pairs, X_ddl_off, X_qry_off, X_bg,
            v_forb_basis=None, rank_r=3, slot_lo_key=0, slot_lo_qry=12,
        )
        self.assertGreater(receipt.mean_matched_vs_decoy_margin_after, receipt.mean_matched_vs_decoy_margin_before + 1.0)
        self.assertLess(receipt.q_gate_leak_max, 1e-5)
        self.assertLess(receipt.wv_leak_max, 1e-5)
        self.assertLess(receipt.forb_leak_max, 1e-5)
        self.assertLess(receipt.off_cursor_act_max, 0.02)
        self._assert_valid_slot_entries(receipt.key_entries, expected_lo=0, rank_r=3)
        self._assert_valid_slot_entries(receipt.query_entries, expected_lo=12, rank_r=3)

    def test_fail_closed_validation_errors(self) -> None:
        model, pairs, X_ddl_off, X_qry_off, X_bg, v_forb = _build_mini_model_and_fixture(interleaved_q_gate=True)
        for bad_layer in (-1, 0, 2, 5):
            with self.subTest(bad_layer=bad_layer), self.assertRaises(ValueError):
                compile_rank_r_nope_relational_bridge(model, bad_layer, pairs, X_ddl_off, X_qry_off, X_bg)
        with self.assertRaises(ValueError):
            compile_rank_r_nope_relational_bridge(model, GQA_LAYER, [], X_ddl_off, X_qry_off, X_bg)
        for bad_rank in (0, -1):
            with self.subTest(bad_rank=bad_rank), self.assertRaises(ValueError):
                compile_rank_r_nope_relational_bridge(model, GQA_LAYER, pairs, X_ddl_off, X_qry_off, X_bg, rank_r=bad_rank)
        no_attn_model, *_ = _build_mini_model_and_fixture(interleaved_q_gate=True, include_self_attn_on_gqa=False)
        with self.assertRaises(ValueError):
            compile_rank_r_nope_relational_bridge(no_attn_model, GQA_LAYER, pairs, X_ddl_off, X_qry_off, X_bg, v_forb_basis=v_forb)


if __name__ == "__main__":
    unittest.main()
