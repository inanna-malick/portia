"""Adversarial unit tests for Station S1 (`mech_interp.circuit_gpu_fitter.transport.propagator`)."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Sequence
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mech_interp.circuit_gpu_fitter.transport import (  # noqa: E402
    TransportBasisReceipt,
    fit_laminar_transport_basis,
    propagate_aux_entries_with_transport,
)


def _exact_rmsnorm(h: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    hf = h.float()
    return (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + float(eps))) * gamma.float()


def _count_registered_hooks(model: nn.Module) -> int:
    return sum(
        len(m._forward_hooks) + len(m._forward_pre_hooks) + len(getattr(m, "_backward_hooks", {}))
        for m in model.modules()
    )


class _ToyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _exact_rmsnorm(x, self.weight, self.eps).to(dtype=x.dtype)


class _ToyCausalAttn(nn.Module):
    """Causal linear-attention (`L0..L2`) or full-GQA softmax attention (`L3`)."""

    def __init__(self, dim: int, *, softmax_gqa: bool, n_heads: int = 4) -> None:
        super().__init__()
        self.dim, self.n_heads, self.head_dim, self.softmax_gqa = dim, n_heads, dim // n_heads, softmax_gqa
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        for proj in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            nn.init.zeros_(proj.weight)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q, k = self.q_proj(x), self.k_proj(x)
        if not self.softmax_gqa:
            q, k = F.elu(q) + 1.0, F.elu(k) + 1.0
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.softmax_gqa:
            upper = torch.triu(torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(upper.unsqueeze(0).unsqueeze(0), -1e9)
            if attention_mask is not None:
                scores = scores.masked_fill((attention_mask == 0).unsqueeze(1).unsqueeze(2), -1e9)
            weights = torch.softmax(scores, dim=-1)
        else:
            tril = torch.tril(torch.ones((seq_len, seq_len), device=x.device, dtype=x.dtype))
            weights = scores * tril.unsqueeze(0).unsqueeze(0)
            if attention_mask is not None:
                weights = weights * attention_mask.to(dtype=x.dtype).unsqueeze(1).unsqueeze(2)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return self.o_proj(torch.matmul(weights, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.dim))


class _ToySwiGLUMLP(nn.Module):
    def __init__(self, dim: int, intermediate_size: int = 32) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, intermediate_size, bias=False)
        self.up_proj = nn.Linear(dim, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, dim, bias=False)
        for proj in (self.gate_proj, self.up_proj, self.down_proj):
            nn.init.zeros_(proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _ToyDecoderLayer(nn.Module):
    def __init__(self, dim: int, *, softmax_gqa: bool, eps: float = 1e-6) -> None:
        super().__init__()
        self.input_layernorm = _ToyRMSNorm(dim, eps=eps)
        self.self_attn = _ToyCausalAttn(dim, softmax_gqa=softmax_gqa)
        self.post_attention_layernorm = _ToyRMSNorm(dim, eps=eps)
        self.mlp = _ToySwiGLUMLP(dim)

    def forward(self, h: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = h + self.self_attn(self.input_layernorm(h), attention_mask=attention_mask)
        return h + self.mlp(self.post_attention_layernorm(h))


class _ToyBackbone(nn.Module):
    def __init__(self, vocab_size: int = 32, dim: int = 32, eps: float = 1e-6) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList([_ToyDecoderLayer(dim, softmax_gqa=(i == 3), eps=eps) for i in range(4)])
        self.norm = _ToyRMSNorm(dim, eps=eps)


class ToyQwen35CausalLM(nn.Module):
    """Miniature 4-layer, d=32 Qwen3.5-shaped CausalLM (`3` linear mix + `1` full GQA)."""

    def __init__(self, vocab_size: int = 32, dim: int = 32, eps: float = 1e-6) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=dim, num_hidden_layers=4, rms_norm_eps=eps, vocab_size=vocab_size, model_type="qwen3"
        )
        self.model = _ToyBackbone(vocab_size=vocab_size, dim=dim, eps=eps)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        nn.init.zeros_(self.lm_head.weight)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, input_ids: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None, **_: Any) -> SimpleNamespace:
        if input_ids is None:
            raise ValueError("input_ids is required")
        h = self.model.embed_tokens(input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids)
        for layer in self.model.layers:
            h = layer(h, attention_mask=attention_mask)
        h_norm = self.model.norm(h)
        return SimpleNamespace(logits=self.lm_head(h_norm), last_hidden_state=h_norm)


def _build_planted_transport_fixture() -> tuple[ToyQwen35CausalLM, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plant 90-deg Subspace-A rotation (gains ~1.5) and 0.05x Subspace-B attenuation across L1..L2."""
    d, vocab_size, eps, r_norm, c0, gate_scale = 32, 32, 1e-6, 12.0, 11.95, 2.5
    rem_norm, rms_base = math.sqrt(r_norm**2 - c0**2), math.sqrt((r_norm**2) / d + eps)
    silu_g0 = float(F.silu(torch.tensor(gate_scale * (c0 / rms_base), dtype=torch.float64)).item())
    model = ToyQwen35CausalLM(vocab_size=vocab_size, dim=d, eps=eps)
    with torch.no_grad():
        emb, angles = torch.zeros((vocab_size, d)), torch.linspace(0.1, 2.9, vocab_size)
        emb[:, 0], emb[:, 1], emb[:, 2] = c0, rem_norm * torch.cos(angles), rem_norm * torch.sin(angles)
        model.model.embed_tokens.weight.copy_(emb)
        l0_attn, l3_attn = model.model.layers[0].self_attn, model.model.layers[3].self_attn
        l0_attn.q_proj.weight[0:4, 1:3] = l0_attn.k_proj.weight[0:4, 1:3] = 0.4
        l0_attn.v_proj.weight[0:3, 1:4], l0_attn.o_proj.weight[4:7, 0:3] = torch.eye(3) * 0.2, torch.eye(3) * 0.08
        l3_attn.q_proj.weight[0:4, 1:5] = l3_attn.k_proj.weight[0:4, 1:5] = torch.eye(4) * 0.3
        l3_attn.v_proj.weight[0:2, 4:6], l3_attn.o_proj.weight[6:8, 0:2] = torch.eye(2) * 0.1, torch.eye(2) * 0.05

        gen = torch.Generator().manual_seed(2026)
        q_null = torch.zeros((d, 24), dtype=torch.float64)
        q_null[8:32, :], _ = torch.linalg.qr(torch.randn((24, 24), generator=gen, dtype=torch.float64))
        t1, t2 = torch.eye(24, dtype=torch.float64), torch.eye(24, dtype=torch.float64) * 0.05
        for c, gain in enumerate((1.53, 1.50, 1.47)):
            t1[c, c], t1[3 + c, c], t1[c, 3 + c], t1[3 + c, 3 + c] = 0.0, gain, -1.0, 0.0
            t2[3 + c, 3 + c] = 1.0
        for layer_idx, t_mat in ((1, t1), (2, t2)):
            m_amb = (q_null @ (t_mat - torch.eye(24, dtype=torch.float64)) @ q_null.T).float()
            mlp = model.model.layers[layer_idx].mlp
            mlp.gate_proj.weight[0:24, 0] = gate_scale
            mlp.up_proj.weight[0:24, 8:32] = torch.eye(24) * (rms_base / silu_g0)
            mlp.down_proj.weight[:, 0:24] = m_amb[:, 8:32]

        gamma_l3 = model.model.layers[3].post_attention_layernorm.weight
        gamma_l3[:8], gamma_l3[8:] = 0.08, torch.linspace(1.10, 1.40, 24)
        q_forb_8, _ = torch.linalg.qr(torch.randn((8, 8), generator=gen, dtype=torch.float64))
        v_forb = torch.zeros((8, d), dtype=torch.float32)
        v_forb[:, :8] = (torch.linspace(0.7, 1.9, 8, dtype=torch.float64).unsqueeze(1) * q_forb_8).float()
    return model, v_forb, q_null[:, 0:3].float(), q_null[:, 3:6].float()


def _capture_l0_and_l3(model: ToyQwen35CausalLM, seqs: Sequence[Sequence[int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for seq in seqs:
        bx, br, bo = [], [], []
        handles = [
            model.model.layers[0].mlp.register_forward_pre_hook(lambda _m, i: bx.append(i[0][0, -1].detach().float())),
            model.model.layers[3].post_attention_layernorm.register_forward_pre_hook(lambda _m, i: br.append(i[0][0, -1].detach().float())),
            model.model.layers[3].post_attention_layernorm.register_forward_hook(lambda _m, _i, o: bo.append(o[0, -1].detach().float())),
        ]
        try:
            with torch.no_grad():
                model(input_ids=torch.tensor([list(seq)], dtype=torch.long))
        finally:
            for h in handles:
                h.remove()
        rows.append((bx[0], br[0], bo[0]))
    xs, r3s, x3s = zip(*rows)
    return torch.stack(xs), torch.stack(r3s), torch.stack(x3s)


class TestPropagatorStation(unittest.TestCase):
    PROBE_SEQS = ((1, 4, 2, 7, 5, 3), (2, 6, 3, 1, 8, 9), (5, 2, 9, 4, 6, 11), (7, 3, 8, 10, 2, 14))
    EVAL_SEQS = ((3, 5, 1, 9, 4, 8), (6, 1, 7, 2, 11, 5), (8, 9, 2, 6, 3, 12), (4, 10, 5, 3, 7, 15))

    def test_toy_qwen35_fixture_geometry_and_causality(self) -> None:
        model, v_forb, sub_a_in, sub_a_out = _build_planted_transport_fixture()
        self.assertEqual(len(model.model.layers), 4)
        self.assertEqual(_count_registered_hooks(model), 0)
        out_a = model(input_ids=torch.tensor([[1, 4, 2, 7, 5, 3]])).last_hidden_state
        out_b = model(input_ids=torch.tensor([[1, 4, 2, 7, 5, 19]])).last_hidden_state
        self.assertTrue(torch.allclose(out_a[:, :5, :], out_b[:, :5, :], atol=1e-6))
        self.assertAlmostEqual(float((sub_a_in.T @ sub_a_out).abs().max().item()), 0.0, places=6)
        self.assertAlmostEqual(float((v_forb @ sub_a_in).abs().max().item()), 0.0, places=6)

    def test_laminar_transport_rotates_and_selects_high_gain_carriers(self) -> None:
        model, v_forb, sub_a_in, sub_a_out = _build_planted_transport_fixture()
        receipt = fit_laminar_transport_basis(model, 0, 3, self.PROBE_SEQS, v_forb, num_carriers=3)
        self.assertIsInstance(receipt, TransportBasisReceipt)
        self.assertEqual((receipt.src_layer, receipt.dst_layer), (0, 3))
        self.assertEqual(_count_registered_hooks(model), 0)
        self.assertEqual((receipt.b_dark.shape, receipt.transported_b_dark.shape), ((32, 3), (32, 3)))
        self.assertEqual((receipt.b_dark.dtype, receipt.transported_b_dark.dtype), (torch.float32, torch.float32))
        self.assertEqual((receipt.b_dark.device.type, receipt.transported_b_dark.device.type), ("cpu", "cpu"))

        self.assertTrue(torch.allclose(receipt.b_dark.T @ receipt.b_dark, torch.eye(3), atol=1e-5))
        self.assertLessEqual(float(torch.linalg.matrix_norm(v_forb @ receipt.b_dark, ord="fro").item()), 1e-5)
        self.assertLessEqual(receipt.max_forb_leak, 1e-5)

        gains = list(receipt.singular_gains)
        self.assertEqual(len(gains), 3)
        self.assertTrue(gains[0] >= gains[1] >= gains[2] > 0.0)
        for got, exp in zip(gains, (1.53, 1.50, 1.47)):
            self.assertAlmostEqual(got, exp, delta=0.06)

        proj_in = sub_a_in.T @ receipt.b_dark
        self.assertTrue(torch.allclose(proj_in.T @ proj_in, torch.eye(3), atol=2e-3))
        proj_out = sub_a_out @ (sub_a_out.T @ receipt.transported_b_dark)
        self.assertLess(float((receipt.transported_b_dark - proj_out).norm().item()), 0.05)

        self.assertEqual(len(receipt.identity_cos_by_carrier), 3)
        for c in range(3):
            exp_cos = float(F.cosine_similarity(receipt.b_dark[:, c : c + 1].T, receipt.transported_b_dark[:, c : c + 1].T).item())
            self.assertAlmostEqual(receipt.identity_cos_by_carrier[c], exp_cos, delta=1e-4)
            self.assertLess(abs(receipt.identity_cos_by_carrier[c]), 0.04)

        empty_rec = fit_laminar_transport_basis(model, 0, 3, self.PROBE_SEQS, torch.zeros((0, 32)), num_carriers=3)
        self.assertEqual(empty_rec.max_forb_leak, 0.0)
        self.assertEqual(_count_registered_hooks(model), 0)

        calls, orig_fwd = 0, model.model.layers[2].forward

        def _crash_mid_run(*args: Any, **kwargs: Any) -> torch.Tensor:
            nonlocal calls
            calls += 1
            if calls >= 2:
                raise RuntimeError("simulated mid-probe failure")
            return orig_fwd(*args, **kwargs)

        model.model.layers[2].forward = _crash_mid_run  # type: ignore[method-assign]
        try:
            with self.assertRaises(RuntimeError):
                fit_laminar_transport_basis(model, 0, 3, self.PROBE_SEQS, v_forb, num_carriers=3)
        finally:
            model.model.layers[2].forward = orig_fwd  # type: ignore[method-assign]
        self.assertEqual(_count_registered_hooks(model), 0)

    def test_forward_bisimulation_beats_identity_skip_and_preserves_dh_perp(self) -> None:
        model, v_forb, _, _ = _build_planted_transport_fixture()
        receipt = fit_laminar_transport_basis(model, 0, 3, self.PROBE_SEQS, v_forb, num_carriers=3)
        x_src, r3_clean, x3_clean = _capture_l0_and_l3(model, self.EVAL_SEQS)
        gamma_dst = model.model.layers[3].post_attention_layernorm.weight.detach().clone()
        eps = model.model.layers[3].post_attention_layernorm.eps

        wg_a, wu_a = torch.zeros((2, 32)), torch.zeros((2, 32))
        wg_a[0, 0], wg_a[1, 1], wu_a[0, 0], wu_a[1, 2] = 0.6, 1.8, 0.04, 0.85
        wd_a = torch.stack([0.65 * receipt.b_dark[:, 0], -0.55 * receipt.b_dark[:, 1]], dim=1)
        wg_b, wu_b = torch.zeros((1, 32)), torch.zeros((1, 32))
        wg_b[0, 0], wu_b[0, 1] = 0.7, 0.65
        wd_b = (0.60 * receipt.b_dark[:, 2]).unsqueeze(1)
        aux_entries = [
            {"slot_lo": 32, "slot_hi": 34, "w_gate": wg_a.tolist(), "w_up": wu_a.tolist(), "w_down": wd_a.tolist()},
            {"slot_lo": 34, "slot_hi": 35, "w_gate": wg_b.tolist(), "w_up": wu_b.tolist(), "w_down": wd_b.tolist()},
        ]

        mounted = copy.deepcopy(model)
        mlp0 = mounted.model.layers[0].mlp
        mlp0.gate_proj.weight = nn.Parameter(torch.cat([mlp0.gate_proj.weight.data, wg_a, wg_b], dim=0))
        mlp0.up_proj.weight = nn.Parameter(torch.cat([mlp0.up_proj.weight.data, wu_a, wu_b], dim=0))
        mlp0.down_proj.weight = nn.Parameter(torch.cat([mlp0.down_proj.weight.data, wd_a, wd_b], dim=1))
        _, _, x3_real = _capture_l0_and_l3(mounted, self.EVAL_SEQS)

        x3_pred = propagate_aux_entries_with_transport(r3_clean, x_src, aux_entries, receipt, gamma_dst, rms_norm_eps=eps)
        self.assertEqual((x3_pred.shape, x3_pred.dtype), (x3_real.shape, torch.float32))

        dh_0 = (F.silu(x_src @ wg_a.T) * (x_src @ wu_a.T)) @ wd_a.T + (F.silu(x_src @ wg_b.T) * (x_src @ wu_b.T)) @ wd_b.T
        x3_naive = _exact_rmsnorm(r3_clean + dh_0, gamma_dst, eps=eps)

        self.assertLess(float((x3_pred - x3_real).norm() / x3_real.norm()), 0.08)
        self.assertGreater(float((x3_naive - x3_real).norm() / x3_real.norm()), 0.50)
        delta_real = x3_real - x3_clean
        self.assertLess(float(((x3_pred - x3_clean) - delta_real).norm() / delta_real.norm()), 0.08)
        self.assertGreater(float(((x3_naive - x3_clean) - delta_real).norm() / delta_real.norm()), 0.50)

        raw_p = torch.zeros(32)
        raw_p[8:16] = torch.linspace(0.3, 1.1, 8)
        raw_p = raw_p - receipt.transported_b_dark @ (torch.linalg.pinv(receipt.transported_b_dark) @ raw_p)
        raw_p = raw_p - receipt.b_dark @ (receipt.b_dark.T @ raw_p)
        v_perp = F.normalize(raw_p, dim=0)
        wg_p, wu_p = torch.zeros((1, 32)), torch.zeros((1, 32))
        wg_p[0, 0], wu_p[0, 0] = 0.5, 0.06
        wd_p = (0.90 * v_perp).unsqueeze(1)
        eyelid = {"slot_lo": 35, "slot_hi": 36, "w_gate": wg_p.tolist(), "w_up": wu_p.tolist(), "w_down": wd_p.tolist()}

        x3_perp = propagate_aux_entries_with_transport(r3_clean, x_src, [*aux_entries, eyelid], receipt, gamma_dst, rms_norm_eps=eps)
        dh_perp = (F.silu(x_src @ wg_p.T) * (x_src @ wu_p.T)) @ wd_p.T
        dh_in = (dh_0 @ receipt.b_dark) @ receipt.transported_b_dark.T
        self.assertTrue(torch.allclose(x3_perp, _exact_rmsnorm(r3_clean + dh_in + dh_perp, gamma_dst, eps=eps), atol=1e-5))
        self.assertGreater(float(((x3_perp - x3_pred) @ v_perp).abs().mean()), 0.05)
        self.assertTrue(torch.allclose(propagate_aux_entries_with_transport(r3_clean, x_src, [], receipt, gamma_dst, rms_norm_eps=eps), x3_clean, atol=1e-6))

    def test_fail_closed_validation_and_hook_hygiene(self) -> None:
        model, v_forb, _, _ = _build_planted_transport_fixture()
        eye32 = torch.eye(32, dtype=torch.float32)
        seqs = self.PROBE_SEQS
        bad_cases: tuple[tuple[str, dict[str, Any]], ...] = (
            ("src_eq_dst", dict(src_layer=2, dst_layer=2, probe_sequences=seqs, v_forb_basis=v_forb, num_carriers=3)),
            ("src_gt_dst", dict(src_layer=3, dst_layer=1, probe_sequences=seqs, v_forb_basis=v_forb, num_carriers=3)),
            ("neg_src", dict(src_layer=-1, dst_layer=2, probe_sequences=seqs, v_forb_basis=v_forb, num_carriers=3)),
            ("dst_oob", dict(src_layer=0, dst_layer=4, probe_sequences=seqs, v_forb_basis=v_forb, num_carriers=3)),
            ("zero_carriers", dict(src_layer=0, dst_layer=3, probe_sequences=seqs, v_forb_basis=v_forb, num_carriers=0)),
            ("empty_outer", dict(src_layer=0, dst_layer=3, probe_sequences=[], v_forb_basis=v_forb, num_carriers=3)),
            ("empty_inner", dict(src_layer=0, dst_layer=3, probe_sequences=[[1, 2], []], v_forb_basis=v_forb, num_carriers=3)),
            ("zero_eps", dict(src_layer=0, dst_layer=3, probe_sequences=seqs, v_forb_basis=v_forb, num_carriers=3, fd_eps=0.0)),
            ("neg_eps", dict(src_layer=0, dst_layer=3, probe_sequences=seqs, v_forb_basis=v_forb, num_carriers=3, fd_eps=-0.02)),
            ("low_nullity", dict(src_layer=0, dst_layer=3, probe_sequences=seqs, v_forb_basis=eye32[:30], num_carriers=3)),
            ("zero_nullity", dict(src_layer=0, dst_layer=3, probe_sequences=seqs, v_forb_basis=eye32, num_carriers=1)),
        )
        for label, kwargs in bad_cases:
            with self.subTest(case=label), self.assertRaises(ValueError):
                fit_laminar_transport_basis(model, **kwargs)
            self.assertEqual(_count_registered_hooks(model), 0)


if __name__ == "__main__":
    unittest.main()
