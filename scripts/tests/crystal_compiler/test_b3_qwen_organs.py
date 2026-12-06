"""Station B3 unit & synthetic-hybrid verification suite for Qwen3.5 submerged organs.

Covers:
1. `QwenArchAdapter` hybrid geometry (`layer_attention_kinds`, `head_dim`, GQA head counts),
   zero-`lm_head` `CapturedCursorPoint.final_norm_out` slicing, `readout_direction` empirical
   `per_row_contrasts` weighting, and `q_proj_head_rank1_sub` static `.safetensors` export.
2. `rank_qwen_passthrough_copy_heads` (`NoPE` `[rotary_dim..head_dim)` copy energy vs RoPE decoys)
   and `synthesize_mode_plan_parrot_cloak_block` attenuating a saturated (`z = +5.0`) parrot head
   via OV-weighted pre-sigmoid pullback (`0` `sigma(1-sigma)` collapse) while leaving `x_select`
   silent and `||W_U_top^T w_down|| < 1e-5`.
3. `synthesize_static_q_proj_parrot_edit` (`u_parrot` orthogonal to `x_select_and_bg`) + checkpoint
   round-trip on interleaved gate slice `[2*h*D_h + D_h : (2*h + 1)*D_h]`.
4. `synthesize_twin_posture_brake` (`ker(W_U_top)` `r_fail - r_pass` 1-slot `StiefelChordalFrame`
   brake with `x_pass` in `off_cursor` and twin-midpoint covariance).
5. `fit_qwen_nope_schema_bridge` (`< 4` fit-binding `None` guard and `Prefill:ToolObs <-> ModePayload:Read`
   quantized `FittedSlotBlock` pair at `SiteCoord(gqa_layer - 1)`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import NamedTuple
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from crystal_compiler.adapters.base import (  # noqa: E402
    CursorCaptureQuery,
    FittedSlotBlock,
    ModelGeometry,
    StaticWeightEdit,
    eval_swiglu_activation,
)
from crystal_compiler.adapters.qwen import QwenArchAdapter  # noqa: E402
from crystal_compiler.kernels.submerged_qwen import (  # noqa: E402
    fit_qwen_nope_schema_bridge,
    rank_qwen_passthrough_copy_heads,
    synthesize_mode_plan_parrot_cloak_block,
    synthesize_static_q_proj_parrot_edit,
    synthesize_twin_posture_brake,
)
from crystal_compiler.optics import ResidencyGrade  # noqa: E402
from crystal_compiler.tape import (  # noqa: E402
    EpisodeTape,
    RelationalSpanBinding,
    SiteCoord,
    TapeSpan,
)


class _ModelOut(NamedTuple):
    """HF-compatible backbone output supporting both `out.last_hidden_state` and `out[0]`."""

    last_hidden_state: torch.Tensor


class _SyntheticQwen3_5RMSNorm(nn.Module):
    """Qwen3.5 `(1 + weight)` offset RMSNorm (`"qwen3_5"` in class name for convention detection)."""

    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(d, dtype=torch.float32))
        self.variance_epsilon = eps
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.variance_epsilon).rsqrt()
        return (x.float() * rms * (1.0 + self.weight.float())).to(dtype=x.dtype)


class _SyntheticSwiGLUMLP(nn.Module):
    def __init__(self, d: int, m: int, scale: float, gen: torch.Generator) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, m, bias=False)
        self.up_proj = nn.Linear(d, m, bias=False)
        self.down_proj = nn.Linear(m, d, bias=False)
        self.gate_proj.weight.data.copy_(scale * torch.randn((m, d), generator=gen))
        self.up_proj.weight.data.copy_(scale * torch.randn((m, d), generator=gen))
        self.down_proj.weight.data.copy_(scale * torch.randn((d, m), generator=gen))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _SyntheticGatedDeltaNet(nn.Module):
    """Causal linear-attention (`GatedDeltaNet`) stub for hybrid Qwen3.5 layers (`no self_attn`)."""

    def __init__(self, d: int, num_k_heads: int, num_v_heads: int, head_dim: int, gen: torch.Generator) -> None:
        super().__init__()
        k_width = num_k_heads * head_dim
        v_width = num_v_heads * head_dim
        conv_dim = 2 * k_width + v_width
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_dim
        self.head_v_dim = head_dim
        self.in_proj_qkv = nn.Linear(d, conv_dim, bias=False)
        self.in_proj_z = nn.Linear(d, v_width, bias=False)
        self.in_proj_b = nn.Linear(d, num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(d, num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, kernel_size=4, groups=conv_dim, padding=3, bias=False)
        self.dt_bias = nn.Parameter(torch.zeros(num_v_heads, dtype=torch.float32))
        self.A_log = nn.Parameter(torch.zeros(num_v_heads, dtype=torch.float32))
        self.out_proj = nn.Linear(v_width, d, bias=False)
        for lin in (self.in_proj_qkv, self.in_proj_z, self.in_proj_b, self.in_proj_a, self.out_proj):
            lin.weight.data.copy_(0.02 * torch.randn(lin.weight.shape, generator=gen))
        self.conv1d.weight.data.zero_()
        self.conv1d.weight.data[:, 0, -1] = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.in_proj_qkv(x)
        v_part = qkv[..., -self.out_proj.in_features :]
        return self.out_proj(F.silu(self.in_proj_z(x)) * v_part)


class _SyntheticInterleavedSelfAttn(nn.Module):
    """Qwen3.5 `InterleavedOutputGate` GQA (`q_proj` width `num_heads * 2 * head_dim`, `q_norm`, `k_norm`)."""

    def __init__(
        self,
        d: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        partial_rotary_factor: float,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_attention_heads = num_heads
        self.num_key_value_heads = num_kv_heads
        self.num_key_value_groups = num_heads // num_kv_heads
        self.head_dim = head_dim
        self.partial_rotary_factor = partial_rotary_factor
        self.q_proj = nn.Linear(d, num_heads * 2 * head_dim, bias=False)
        self.k_proj = nn.Linear(d, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, d, bias=False)
        self.q_norm = _SyntheticQwen3_5RMSNorm(head_dim)
        self.k_norm = _SyntheticQwen3_5RMSNorm(head_dim)
        for lin in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            lin.weight.data.copy_(0.04 * torch.randn(lin.weight.shape, generator=gen))

    def _apply_partial_rope(self, x_bhtd: torch.Tensor) -> torch.Tensor:
        rot_d = int(round(self.head_dim * self.partial_rotary_factor))
        if rot_d <= 0:
            return x_bhtd
        seq_len = int(x_bhtd.shape[2])
        pos = torch.arange(seq_len, device=x_bhtd.device, dtype=torch.float32).unsqueeze(-1)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rot_d, 2, device=x_bhtd.device, dtype=torch.float32) / rot_d))
        angles = pos * inv_freq.unsqueeze(0)
        cos = torch.cat([angles.cos(), angles.cos()], dim=-1).view(1, 1, seq_len, rot_d)
        sin = torch.cat([angles.sin(), angles.sin()], dim=-1).view(1, 1, seq_len, rot_d)
        x_rot = x_bhtd[..., :rot_d]
        half = rot_d // 2
        rot_half = torch.cat([-x_rot[..., half:], x_rot[..., :half]], dim=-1)
        rotated = x_rot * cos + rot_half * sin
        return torch.cat([rotated, x_bhtd[..., rot_d:]], dim=-1)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qg = self.q_proj(x).view(bsz, seq_len, self.num_heads, 2 * self.head_dim)
        q_raw, gate_raw = qg[..., : self.head_dim], qg[..., self.head_dim :]
        q = self._apply_partial_rope(self.q_norm(q_raw).transpose(1, 2))
        k = self._apply_partial_rope(
            self.k_norm(self.k_proj(x).view(bsz, seq_len, self.num_key_value_heads, self.head_dim)).transpose(1, 2)
        )
        v = self.v_proj(x).view(bsz, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        k_exp = k.repeat_interleave(self.num_key_value_groups, dim=1)
        v_exp = v.repeat_interleave(self.num_key_value_groups, dim=1)

        scores = torch.matmul(q, k_exp.transpose(-2, -1)) * (self.head_dim**-0.5)
        causal = torch.triu(torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal.view(1, 1, seq_len, seq_len), -1e9)
        if attention_mask is not None:
            key_pad = (attention_mask == 0).view(bsz, 1, 1, seq_len)
            scores = scores.masked_fill(key_pad, -1e9)
        probs = F.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v_exp).transpose(1, 2)
        gated = ctx * torch.sigmoid(gate_raw)
        return self.o_proj(gated.reshape(bsz, seq_len, self.num_heads * self.head_dim))


class _SyntheticHybridLayer(nn.Module):
    def __init__(
        self,
        *,
        d: int,
        m: int,
        is_full_attn: bool,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        partial_rotary_factor: float,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        self.input_layernorm = _SyntheticQwen3_5RMSNorm(d)
        self.is_full_attn = is_full_attn
        if is_full_attn:
            self.self_attn = _SyntheticInterleavedSelfAttn(
                d, num_heads, num_kv_heads, head_dim, partial_rotary_factor, gen
            )
        else:
            self.linear_attn = _SyntheticGatedDeltaNet(d, num_kv_heads, num_heads, head_dim, gen)
        self.post_attention_layernorm = _SyntheticQwen3_5RMSNorm(d)
        self.mlp = _SyntheticSwiGLUMLP(d, m, scale=0.02, gen=gen)

    def forward(self, h: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x_in = self.input_layernorm(h)
        if self.is_full_attn:
            h = h + self.self_attn(x_in, attention_mask=attention_mask)
        else:
            h = h + self.linear_attn(x_in)
        return h + self.mlp(self.post_attention_layernorm(h))


class _SyntheticQwen35Backbone(nn.Module):
    def __init__(
        self,
        *,
        vocab: int,
        d: int,
        m: int,
        n_layers: int,
        gqa_layers: set[int],
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        partial_rotary_factor: float,
        config: SimpleNamespace,
        gen: torch.Generator,
    ) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(vocab, d)
        self.embed_tokens.weight.data.copy_(0.4 * torch.randn((vocab, d), generator=gen))
        self.layers = nn.ModuleList(
            [
                _SyntheticHybridLayer(
                    d=d,
                    m=m,
                    is_full_attn=(idx in gqa_layers),
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    partial_rotary_factor=partial_rotary_factor,
                    gen=gen,
                )
                for idx in range(n_layers)
            ]
        )
        self.norm = _SyntheticQwen3_5RMSNorm(d)
        self.norm.weight.data.copy_(0.15 * torch.linspace(-1.0, 1.0, d))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> _ModelOut:
        del use_cache
        h = self.embed_tokens(input_ids)
        if attention_mask is not None:
            h = h * attention_mask.unsqueeze(-1).to(dtype=h.dtype)
        for layer in self.layers:
            h = layer(h, attention_mask=attention_mask)
        return _ModelOut(last_hidden_state=self.norm(h))


class _SyntheticQwen35CausalLM(nn.Module):
    """Compact `< 2s` CPU Qwen3.5 hybrid (`3x GatedDeltaNet + 1x InterleavedOutputGate Full-GQA`)."""

    def __init__(
        self,
        *,
        vocab: int = 96,
        d: int = 64,
        m: int = 48,
        n_layers: int = 4,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        head_dim: int = 8,
        partial_rotary_factor: float = 0.25,
        seed: int = 20261206,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.config = SimpleNamespace(
            model_type="qwen3_5",
            hidden_size=d,
            intermediate_size=m,
            num_hidden_layers=n_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            partial_rotary_factor=partial_rotary_factor,
            rope_parameters={"partial_rotary_factor": partial_rotary_factor},
            rms_norm_eps=1e-6,
            vocab_size=vocab,
        )
        self.model = _SyntheticQwen35Backbone(
            vocab=vocab,
            d=d,
            m=m,
            n_layers=n_layers,
            gqa_layers={n_layers - 1},
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            partial_rotary_factor=partial_rotary_factor,
            config=self.config,
            gen=gen,
        )
        self.lm_head = nn.Linear(d, vocab, bias=False)
        # Rank-6 unembedding inside axes `0..6` so `geom.w_u_top_basis` is exact rank 6 and `6..64` is free dark space.
        self.lm_head.weight.data.zero_()
        self.lm_head.weight.data[:, :6].copy_(torch.randn((vocab, 6), generator=gen))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache)
        return self.lm_head(out.last_hidden_state)


def _configure_parrot_and_decoy_heads(model: _SyntheticQwen35CausalLM, *, gqa_layer: int = 3) -> None:
    """Plant a dominant `NoPE` copy head at `h = 2` (KV group `1`), a RoPE-only decoy at `h = 0` (KV group `0`),
    and a saturated (`z = +5.0`) OV-dominant gate subspace vs an unsaturated (`z = 0.0`) near-zero-OV decoy."""
    attn = model.model.layers[gqa_layer].self_attn
    d = model.config.hidden_size
    hd = attn.head_dim  # 8 (`rot_d = 2`, `NoPE = 2..8`)

    with torch.no_grad():
        attn.q_proj.weight.mul_(0.05)
        attn.k_proj.weight.mul_(0.05)
        attn.v_proj.weight.mul_(0.15)
        attn.o_proj.weight.mul_(0.10)

        # Head 0 (KV group 0): huge RoPE `[0:2]` energy, near-zero NoPE `[2:8]` energy (tests NoPE slicing).
        for r_i in range(2):
            attn.q_proj.weight[r_i, 8 + r_i] = 6.0
            attn.k_proj.weight[r_i, 8 + r_i] = 6.0
        attn.v_proj.weight[0:hd, 8 : 8 + hd] = 0.25 * torch.eye(hd)

        # Head 2 (KV group 1): strong positive NoPE `[2:8]` QK alignment + strong KV group 1 value norm.
        for p_i in range(6):
            col = 16 + p_i
            attn.q_proj.weight[2 * 2 * hd + 2 + p_i, col] = 3.2
            attn.k_proj.weight[1 * hd + 2 + p_i, col] = 3.2
        attn.v_proj.weight[1 * hd : 2 * hd, 16 : 16 + hd] = 2.4 * torch.eye(hd)

        # Head 3 (also KV group 1): anti-aligned negative NoPE trace so Head 2 strictly ranks #1.
        for p_i in range(6):
            col = 16 + p_i
            attn.q_proj.weight[3 * 2 * hd + 2 + p_i, col] = -2.0

        # Head 2 interleaved gate rows `[40:48]` (`2*2*8 + 8 : 3*2*8`):
        # - Channels `0..4`: saturated at `z = +5.0` when `c = RMSNorm(r_parrot) = 8.0 * e_6`, with strong
        #   tangent sensitivity along `e_7` (`⊥ W_U_top` and `⊥ e_6`) and dominant OV column norm `8.0`.
        # - Channels `4..8`: sit at `z = 0.0` (`38x` larger `sigma(1-sigma)`) along `e_8`, with tiny OV norm `0.01`.
        gate_lo = 2 * 2 * hd + hd
        attn.q_proj.weight[gate_lo : gate_lo + 4].zero_()
        attn.q_proj.weight[gate_lo : gate_lo + 4, 6] = 5.0 / 8.0
        attn.q_proj.weight[gate_lo : gate_lo + 4, 7] = 6.0

        attn.q_proj.weight[gate_lo + 4 : gate_lo + 8].zero_()
        attn.q_proj.weight[gate_lo + 4 : gate_lo + 8, 8] = 6.0

        o_lo = 2 * hd
        attn.o_proj.weight[:, o_lo : o_lo + 8].zero_()
        for i in range(4):
            attn.o_proj.weight[24 + i, o_lo + i] = 8.0
        for i in range(4, 8):
            attn.o_proj.weight[24 + i, o_lo + i] = 0.01
        assert d == 64


def _eval_block_delta(geom: ModelGeometry, block: FittedSlotBlock, x: torch.Tensor) -> torch.Tensor:
    act = eval_swiglu_activation(
        x.float() @ block.w_gate.float().T,
        x.float() @ block.w_up.float().T,
        gate_softcap=geom.gate_softcap,
        up_softcap=geom.up_softcap,
    )
    return act @ block.w_down.float().T


class StationB3QwenOrgansTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = _SyntheticQwen35CausalLM()
        _configure_parrot_and_decoy_heads(self.model, gqa_layer=3)
        self.adapter = QwenArchAdapter()
        self.geom = self.adapter.inspect_geometry(self.model, None, "Qwen/Qwen3.5-0.8B", top_k_wu=6)

    def test_qwen_adapter_hybrid_geometry_final_norm_and_per_row_contrasts(self) -> None:
        # 1. Hybrid layer attention kinds & GQA metadata on `ModelGeometry`.
        self.assertEqual(
            self.geom.layer_attention_kinds,
            ("linear_attention", "linear_attention", "linear_attention", "full_attention"),
        )
        self.assertEqual(self.geom.head_dim, 8)
        self.assertEqual(self.geom.num_attention_heads, 4)
        self.assertEqual(self.geom.num_key_value_heads, 2)
        self.assertEqual(self.geom.rmsnorm_convention, "one_plus_offset")
        self.assertEqual(int(self.geom.w_u_top_basis.shape[0]), 6)

        # 2. `capture_site_activations` slices `final_norm_out` at ONLY queried `(bi, tpos)` with `0` `lm_head` calls.
        sequences = ((3, 5, 7, 9, 11), (4, 6, 8))
        seq_banks = ((("Base", 5),), (("Base", 3),))
        queries = (
            CursorCaptureQuery(seq_idx=0, token_pos=1, site=SiteCoord(1)),
            CursorCaptureQuery(seq_idx=0, token_pos=4, site=SiteCoord(3)),
            CursorCaptureQuery(seq_idx=1, token_pos=2, site=SiteCoord(2)),
        )

        with torch.no_grad():
            inp0 = torch.tensor([sequences[0]], dtype=torch.long)
            inp1 = torch.tensor([sequences[1]], dtype=torch.long)
            ref0 = self.model.model(input_ids=inp0).last_hidden_state[0].float().cpu()
            ref1 = self.model.model(input_ids=inp1).last_hidden_state[0].float().cpu()

        orig_lm_forward = self.model.lm_head.forward

        def _forbid_lm_head(*_args: object, **_kwargs: object) -> torch.Tensor:
            raise AssertionError("capture_site_activations must not invoke lm_head")

        self.model.lm_head.forward = _forbid_lm_head  # type: ignore[method-assign]
        try:
            captured = self.adapter.capture_site_activations(
                self.model, self.geom, sequences, seq_banks, queries, batch_size=2
            )
        finally:
            self.model.lm_head.forward = orig_lm_forward  # type: ignore[method-assign]

        self.assertEqual(set(captured.keys()), {(0, 1, "1"), (0, 4, "3"), (1, 2, "2")})
        for key, expected in (
            ((0, 1, "1"), ref0[1]),
            ((0, 4, "3"), ref0[4]),
            ((1, 2, "2"), ref1[2]),
        ):
            pt = captured[key]
            self.assertIsNotNone(pt.final_norm_out)
            assert pt.final_norm_out is not None
            self.assertEqual(pt.final_norm_out.dtype, torch.float32)
            self.assertEqual(pt.final_norm_out.device.type, "cpu")
            self.assertEqual(tuple(pt.final_norm_out.shape), (self.geom.d_model,))
            self.assertTrue(torch.allclose(pt.final_norm_out, expected, atol=1e-5))

        # 3. `readout_direction` honors `per_row_contrasts` (`v_pos - 0.85 * sum_c freq(c) * v_neg(c)`).
        with torch.no_grad():
            self.geom.w_u[10].zero_()
            self.geom.w_u[20].zero_()
            self.geom.w_u[30].zero_()
            self.geom.w_u[10, 0] = 2.0
            self.geom.w_u[20, 1] = 3.0
            self.geom.w_u[30, 2] = 4.0

        skewed_rows = [(10, (20,))] * 9 + [(10, (30,))]
        v_uniform = self.adapter.readout_direction(self.geom, [10], [20, 30], per_row_contrasts=None)
        v_empirical = self.adapter.readout_direction(self.geom, [10], [20, 30], per_row_contrasts=skewed_rows)

        scale = self.geom.final_norm_scale.double()
        expected_emp = (
            self.geom.w_u[10].double()
            - 0.85 * (0.9 * self.geom.w_u[20].double() + 0.1 * self.geom.w_u[30].double())
        ) * scale
        self.assertEqual(v_empirical.dtype, torch.float64)
        self.assertFalse(torch.allclose(v_empirical, v_uniform, atol=1e-3))
        self.assertTrue(torch.allclose(v_empirical, expected_emp, atol=1e-5))

    def test_rank_passthrough_copy_heads_and_saturated_mode_plan_parrot_cloak(self) -> None:
        # 1. `rank_qwen_passthrough_copy_heads` selects Head 2 (`NoPE` copy head) over Head 0 (RoPE-only decoy).
        top1 = rank_qwen_passthrough_copy_heads(self.model, self.geom, gqa_layer=3, max_heads=1)
        self.assertEqual(top1, [2])
        top2 = rank_qwen_passthrough_copy_heads(self.model, self.geom, gqa_layer=3, max_heads=2)
        self.assertEqual(len(top2), 2)
        self.assertEqual(top2[0], 2)
        self.assertNotEqual(top2[0], 0)

        # 2. Saturated (`z = +5.0`) parrot head attenuation on `x_parrot_pos` with `x_select` silent.
        d = self.geom.d_model
        gen = torch.Generator().manual_seed(901)
        n_rows = 10

        # `x_parrot_pos` (`src_layer=2` `mlp_in`, `RMSNorm` scale `~sqrt(d)=8`) lives around `e_32`,
        # disjoint from `x_select` (`e_40`) and `x_bg` (`e_48`).
        x_parrot = torch.zeros((n_rows, d), dtype=torch.float32)
        x_parrot[:, 32] = 7.5
        x_parrot[:, 33:36] = 0.20 * torch.randn((n_rows, 3), generator=gen)

        # `r_parrot_pos` lies along `e_6` (`||r|| = 16 => RMSNorm(r) = 8 * e_6`), driving Head 2 gate `0..4` to `z = +5.0`!
        r_parrot = torch.zeros((n_rows, d), dtype=torch.float32)
        r_parrot[:, 6] = 16.0
        r_parrot[:, 33:36] = 0.05 * torch.randn((n_rows, 3), generator=gen)

        x_select = torch.zeros((n_rows, d), dtype=torch.float32)
        x_select[:, 40] = 7.5
        x_select[:, 41:44] = 0.20 * torch.randn((n_rows, 3), generator=gen)

        x_bg = torch.zeros((n_rows, d), dtype=torch.float32)
        x_bg[:, 48] = 7.5
        x_bg[:, 49:52] = 0.20 * torch.randn((n_rows, 3), generator=gen)

        r_select = torch.zeros((n_rows, d), dtype=torch.float32)
        r_select[:, 18] = 12.0

        attn = self.model.model.layers[3].self_attn
        in_norm = self.model.model.layers[3].input_layernorm
        hd = attn.head_dim
        gate_slice = slice(2 * 2 * hd + hd, 2 * 2 * hd + hd + 4)  # saturated OV-dominant channels `0..4` of Head 2

        with torch.no_grad():
            z_before = F.linear(in_norm(r_parrot), attn.q_proj.weight[gate_slice])
            self.assertTrue(torch.all(z_before > 4.9), f"Expected saturated z >= +4.9, got {z_before.min().item():.3f}")

        cloak_blk = synthesize_mode_plan_parrot_cloak_block(
            self.model,
            self.geom,
            src_layer=2,
            gqa_layer=3,
            bank="ModePlan:Probe",
            x_parrot_pos=x_parrot,
            r_parrot_pos=r_parrot,
            x_off_and_select=[x_select, x_bg],
            within_blocks=[x_parrot[:5], x_parrot[5:], x_select[:5], x_select[5:]],
            max_heads=1,
            angle_rad=0.22,
            leaf_name="plan_parrot_cloak",
        )
        self.assertIsInstance(cloak_blk, FittedSlotBlock)
        self.assertEqual(cloak_blk.site, SiteCoord(2))
        self.assertEqual(cloak_blk.bank, "ModePlan:Probe")
        self.assertEqual(cloak_blk.residency, ResidencyGrade.DYNAMIC_CARTRIDGE)

        # Strict `ker(W_U_top)` nullspace constraint (`||W_U_top^T w_down|| < 1e-5`).
        wu_leak = float((self.geom.w_u_top_basis @ cloak_blk.w_down.double()).norm().item())
        self.assertLess(wu_leak, 1e-5)

        with torch.no_grad():
            delta_parrot = _eval_block_delta(self.geom, cloak_blk, x_parrot)
            z_after = F.linear(in_norm(r_parrot + delta_parrot), attn.q_proj.weight[gate_slice])
            sig_before = float(torch.sigmoid(z_before).mean().item())
            sig_after = float(torch.sigmoid(z_after).mean().item())
            self.assertGreater(sig_before, 0.99)
            self.assertLess(sig_after, 0.05)

            # `x_select` and `x_bg` must remain reverse-biased silent (`< -6.0` gate, negligible GQA gate drift).
            select_gate_max = float((x_select @ cloak_blk.w_gate.float().T).max().item())
            bg_gate_max = float((x_bg @ cloak_blk.w_gate.float().T).max().item())
            self.assertLess(select_gate_max, -6.0)
            self.assertLess(bg_gate_max, -6.0)

            delta_select = _eval_block_delta(self.geom, cloak_blk, x_select)
            z_sel_before = F.linear(in_norm(r_select), attn.q_proj.weight[gate_slice])
            z_sel_after = F.linear(in_norm(r_select + delta_select), attn.q_proj.weight[gate_slice])
            self.assertLess(float((torch.sigmoid(z_sel_after) - torch.sigmoid(z_sel_before)).abs().max().item()), 1e-3)

    def test_static_q_proj_parrot_edit_and_safetensors_export(self) -> None:
        d = self.geom.d_model
        gen = torch.Generator().manual_seed(902)

        # Normalized GQA inputs: `x_parrot_pos` along `e_6 + e_32` (`z_before = +5.0`), orthogonal to `x_select` & `x_bg`.
        x_parrot_in = torch.zeros((8, d), dtype=torch.float32)
        x_parrot_in[:, 6] = 8.0
        x_parrot_in[:, 32] = 3.0
        x_parrot_in[:, 33:35] = 0.1 * torch.randn((8, 2), generator=gen)

        x_select_in = torch.zeros((8, d), dtype=torch.float32)
        x_select_in[:, 40:44] = torch.randn((8, 4), generator=gen)

        x_bg_in = torch.zeros((8, d), dtype=torch.float32)
        x_bg_in[:, 48:52] = torch.randn((8, 4), generator=gen)

        edit = synthesize_static_q_proj_parrot_edit(
            self.model,
            self.geom,
            gqa_layer=3,
            x_parrot_pos=x_parrot_in,
            x_select_and_bg=[x_select_in, x_bg_in],
            max_heads=1,
            beta=9.0,
        )
        self.assertIsInstance(edit, StaticWeightEdit)
        self.assertEqual(edit.kind, "q_proj_head_rank1_sub")
        self.assertEqual(edit.site, SiteCoord(3))
        self.assertEqual(edit.payload["head_indices"], [2])
        self.assertAlmostEqual(float(edit.payload["beta"]), 9.0, places=5)

        u_parrot = torch.tensor(edit.payload["u_parrot"], dtype=torch.float64)
        self.assertEqual(tuple(u_parrot.shape), (d,))
        self.assertLess(float((x_select_in.double() @ u_parrot).abs().max().item()), 1e-4)
        self.assertLess(float((x_bg_in.double() @ u_parrot).abs().max().item()), 1e-4)
        self.assertGreater(float((x_parrot_in.double() @ u_parrot).min().item()), 0.5)

        with TemporaryDirectory() as tmp:
            from safetensors import safe_open
            from safetensors.torch import save_file

            tmp_p = Path(tmp)
            src_dir = tmp_p / "src_ckpt"
            dst_dir = tmp_p / "dst_ckpt"
            src_dir.mkdir(parents=True)
            (src_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3_5",
                        "hidden_size": d,
                        "intermediate_size": self.geom.base_intermediate_size,
                        "num_hidden_layers": self.geom.num_layers,
                        "num_attention_heads": 4,
                        "num_key_value_heads": 2,
                        "head_dim": 8,
                    }
                ),
                encoding="utf-8",
            )
            qw_orig = self.model.model.layers[3].self_attn.q_proj.weight.detach().clone()
            state = {
                "model.layers.3.self_attn.q_proj.weight": qw_orig,
                "model.layers.3.mlp.gate_proj.weight": self.model.model.layers[3].mlp.gate_proj.weight.detach().clone(),
                "model.layers.3.mlp.up_proj.weight": self.model.model.layers[3].mlp.up_proj.weight.detach().clone(),
                "model.layers.3.mlp.down_proj.weight": self.model.model.layers[3].mlp.down_proj.weight.detach().clone(),
            }
            save_file(state, str(src_dir / "model.safetensors"), metadata={"format": "pt"})

            summary = self.adapter.export_static_checkpoint(
                src_dir, dst_dir, self.geom, static_blocks=(), static_edits=(edit,)
            )
            self.assertEqual(summary["shards_patched"], 1)

            with safe_open(str(dst_dir / "model.safetensors"), framework="pt", device="cpu") as f_out:
                qw_patched = f_out.get_tensor("model.layers.3.self_attn.q_proj.weight")

        hd = 8
        q_lo, q_hi = 2 * 2 * hd, 2 * 2 * hd + hd
        g_lo, g_hi = 2 * 2 * hd + hd, 3 * 2 * hd
        # Query slice `[32:40]` and non-targeted heads `[0:32]`, `[48:64]` must remain untouched.
        self.assertTrue(torch.allclose(qw_patched[:q_hi], qw_orig[:q_hi], atol=1e-6))
        self.assertTrue(torch.allclose(qw_patched[g_hi:], qw_orig[g_hi:], atol=1e-6))

        expected_gate = qw_orig[g_lo:g_hi].float() - float(edit.payload["beta"]) * u_parrot.float().unsqueeze(0)
        self.assertTrue(torch.allclose(qw_patched[g_lo:g_hi].float(), expected_gate, atol=1e-5))

        # Saturated `z = +5.0` channels `0..4` clamp shut on `x_parrot_in`, while `x_select_in` is unperturbed.
        z_parrot_before = F.linear(x_parrot_in, qw_orig[g_lo : g_lo + 4])
        z_parrot_after = F.linear(x_parrot_in, qw_patched[g_lo : g_lo + 4])
        self.assertGreater(float(torch.sigmoid(z_parrot_before).mean().item()), 0.99)
        self.assertLess(float(torch.sigmoid(z_parrot_after).mean().item()), 0.05)

        z_sel_diff = (F.linear(x_select_in, qw_patched[g_lo:g_hi]) - F.linear(x_select_in, qw_orig[g_lo:g_hi])).abs()
        self.assertLess(float(z_sel_diff.max().item()), 1e-4)

    def test_synthesize_twin_posture_brake(self) -> None:
        d = self.geom.d_model
        gen = torch.Generator().manual_seed(903)
        n_twins = 8

        # Shared world-midpoint variation across twin pairs `0..8` (`G_pair` covariance axes `50..56`).
        midpoints = torch.zeros((n_twins, d), dtype=torch.float32)
        midpoints[:, 50:56] = 1.5 * torch.randn((n_twins, 6), generator=gen)

        x_fail = midpoints.clone()
        x_fail[:, 34] = 3.5
        x_pass = midpoints.clone()
        x_pass[:, 34] = -3.5

        x_bg = torch.zeros((10, d), dtype=torch.float32)
        x_bg[:, 58] = 3.5
        x_bg[:, 59:62] = 0.2 * torch.randn((10, 3), generator=gen)

        # `r_fail - r_pass` has dark scar component `+4.0 * e_14` (`in ker(W_U_top)`) AND lexical component `+3.0 * e_0` (`in W_U_top`).
        r_pass = midpoints.clone()
        r_pass[:, 12] = 14.0
        r_fail = r_pass.clone()
        r_fail[:, 14] += 4.0
        r_fail[:, 0] += 3.0

        max_angle = 0.087
        brake = synthesize_twin_posture_brake(
            self.geom,
            site=SiteCoord(2),
            bank="ThinkingStance",
            leaf_name="wait_twin_brake",
            x_fail=x_fail,
            r_fail=r_fail,
            x_pass=x_pass,
            r_pass=r_pass,
            x_bg=x_bg,
            within_blocks=[x_fail[:4], x_fail[4:], x_pass[:4], x_pass[4:]],
            max_angle_rad=max_angle,
        )
        self.assertIsInstance(brake, FittedSlotBlock)
        self.assertEqual(brake.site, SiteCoord(2))
        self.assertEqual(brake.bank, "ThinkingStance")
        self.assertEqual(brake.leaf_name, "wait_twin_brake")
        self.assertEqual(brake.num_slots, 1)

        wu_leak = float((self.geom.w_u_top_basis @ brake.w_down.double()).norm().item())
        self.assertLess(wu_leak, 1e-5)

        # Fires on `x_fail`, stays reverse-biased silent on `x_pass` (`passed_twin` in `off_cursor`) and `x_bg`.
        self.assertGreater(float((x_fail @ brake.w_gate.float().T).min().item()), 1.5)
        self.assertLess(float((x_pass @ brake.w_gate.float().T).max().item()), -4.0)
        self.assertLess(float((x_bg @ brake.w_gate.float().T).max().item()), -4.0)

        delta_fail = _eval_block_delta(self.geom, brake, x_fail)
        delta_pass = _eval_block_delta(self.geom, brake, x_pass)
        self.assertLess(
            float(delta_pass.norm(dim=-1).max().item()),
            0.02 * float(delta_fail.norm(dim=-1).mean().item()),
        )

        # Brake write opposes the `ker(W_U_top)` failure direction `+e_14` and obeys `angle <= max_angle_rad`.
        mean_delta = delta_fail.double().mean(dim=0)
        self.assertLess(float(mean_delta[14].item()), -0.1)
        mean_r = r_fail.double().mean(dim=0)
        chord_ratio = float(mean_delta.norm().item() / (2.0 * mean_r.norm().item()))
        achieved_angle = 2.0 * math.asin(min(1.0, chord_ratio))
        self.assertLessEqual(achieved_angle, max_angle + 0.015)

    def test_fit_qwen_nope_schema_bridge(self) -> None:
        # 1. Clean `None` guard when `< 4` fit `RelationalSpanBinding`s exist.
        self.assertIsNone(fit_qwen_nope_schema_bridge(self.model, self.geom, (), gqa_layer=3, rank_r=1))

        # Structure distinct embeddings for DDL column keys (`40..43` vs `50..53`), SELECT queries (`44..47` vs `54..57`),
        # and off-cursor background/framing tokens (`1..24`) so `fit_relational_bridge` separates cursors cleanly.
        gen = torch.Generator().manual_seed(904)
        with torch.no_grad():
            emb = self.model.model.embed_tokens.weight
            emb.zero_()
            for tok in range(1, 25):
                emb[tok, 48:56] = 2.0 * torch.randn(8, generator=gen)
                emb[tok, 56] = 3.5  # off-cursor marker
            for v_i in range(4):
                # Family A (`col_alpha`): DDL `40+v_i`, Query `44+v_i`
                emb[40 + v_i, 30] = 4.0  # DDL-cursor gate feature
                emb[40 + v_i, 32] = 3.0  # Family-A key signature
                emb[40 + v_i, 34] = 0.15 * float(v_i + 1)

                emb[44 + v_i, 31] = 4.0  # Query-cursor gate feature
                emb[44 + v_i, 33] = 3.0  # Family-A query signature
                emb[44 + v_i, 35] = 0.15 * float(v_i + 1)

                # Family B (`col_beta`): DDL `50+v_i`, Query `54+v_i`
                emb[50 + v_i, 30] = 4.0  # DDL-cursor gate feature
                emb[50 + v_i, 32] = -3.0  # Family-B key signature (opposite Family A)
                emb[50 + v_i, 34] = -0.15 * float(v_i + 1)

                emb[54 + v_i, 31] = 4.0  # Query-cursor gate feature
                emb[54 + v_i, 33] = -3.0  # Family-B query signature
                emb[54 + v_i, 35] = -0.15 * float(v_i + 1)

        def _make_binding_tape(idx: int, *, fold: str, is_family_a: bool, v_i: int) -> EpisodeTape:
            ddl_target = (40 if is_family_a else 50) + v_i
            ddl_decoy = (50 if is_family_a else 40) + v_i
            qry_target = (44 if is_family_a else 54) + v_i

            base_toks = (1 + idx, 2 + idx, 3 + idx)
            ddl_span_toks = (7, 8, ddl_target, 9, ddl_decoy, 10)
            plan_toks = (11, 12)
            qry_span_toks = (13, 14, qry_target, 15)

            ddl_prefix = (*base_toks, *ddl_span_toks)
            ddl_banks = (("Base", len(base_toks)), ("Prefill:ToolObs", len(ddl_span_toks)))
            ddl_pos = len(base_toks) + 2
            decoy_pos = len(base_toks) + 4

            qry_prefix = (*base_toks, *ddl_span_toks, *plan_toks, *qry_span_toks)
            qry_banks = (
                ("Base", len(base_toks)),
                ("Prefill:ToolObs", len(ddl_span_toks)),
                ("ModePlan:Read", len(plan_toks)),
                ("ModePayload:Read", len(qry_span_toks)),
            )
            qry_pos = len(base_toks) + len(ddl_span_toks) + len(plan_toks) + 2

            rb = RelationalSpanBinding(
                table="orders",
                column="col_alpha" if is_family_a else "col_beta",
                ddl_token_ids=ddl_prefix,
                ddl_span_banks=ddl_banks,
                ddl_cursor_pos=ddl_pos,
                query_token_ids=qry_prefix,
                query_span_banks=qry_banks,
                query_cursor_pos=qry_pos,
                decoy_cursors=((ddl_prefix, ddl_banks, decoy_pos),),
            )
            return EpisodeTape(
                tape_id=f"rel_{fold}_{idx}",
                world_id=f"w_rel_{fold}_{idx}",
                fold="guard" if fold == "guard" else "fit",
                spans=(
                    TapeSpan("Base", base_toks, "Prompt"),
                    TapeSpan("Prefill:ToolObs", ddl_span_toks, "ToolObs"),
                    TapeSpan("ModePlan:Read", plan_toks, "Plan"),
                    TapeSpan("ModePayload:Read", qry_span_toks, "Payload"),
                ),
                turn_span_start=2,
                expected_mode="Read",
                observed_mode="Read",
                relational_bindings=(rb,),
            )

        tapes_only_3_fit = [
            _make_binding_tape(0, fold="fit", is_family_a=True, v_i=0),
            _make_binding_tape(1, fold="fit", is_family_a=False, v_i=0),
            _make_binding_tape(2, fold="fit", is_family_a=True, v_i=1),
            _make_binding_tape(3, fold="guard", is_family_a=False, v_i=1),
        ]
        self.assertIsNone(
            fit_qwen_nope_schema_bridge(self.model, self.geom, tapes_only_3_fit, gqa_layer=3, rank_r=1)
        )

        # 2. `>= 4` fit bindings compile cleanly into `(key_block, query_block, metrics)` at `SiteCoord(2)`.
        tapes_full = [
            _make_binding_tape(0, fold="fit", is_family_a=True, v_i=0),
            _make_binding_tape(1, fold="fit", is_family_a=False, v_i=0),
            _make_binding_tape(2, fold="fit", is_family_a=True, v_i=1),
            _make_binding_tape(3, fold="fit", is_family_a=False, v_i=1),
            _make_binding_tape(4, fold="guard", is_family_a=True, v_i=2),
            _make_binding_tape(5, fold="guard", is_family_a=False, v_i=2),
        ]
        out = fit_qwen_nope_schema_bridge(self.model, self.geom, tapes_full, gqa_layer=3, rank_r=1, batch_size=4)
        self.assertIsNotNone(out)
        assert out is not None
        key_blk, qry_blk, metrics = out

        self.assertIsInstance(key_blk, FittedSlotBlock)
        self.assertIsInstance(qry_blk, FittedSlotBlock)
        self.assertIsInstance(metrics, dict)
        self.assertEqual(key_blk.site, SiteCoord(2))
        self.assertEqual(qry_blk.site, SiteCoord(2))
        self.assertEqual(key_blk.bank, "Prefill:ToolObs")
        self.assertEqual(qry_blk.bank, "ModePayload:Read")
        self.assertEqual(key_blk.num_slots, 2)
        self.assertEqual(qry_blk.num_slots, 2)

        for blk in (key_blk, qry_blk):
            leak = float((self.geom.w_u_top_basis @ blk.w_down.double()).norm().item())
            self.assertLess(leak, 1e-5)


if __name__ == "__main__":
    unittest.main()
