"""Blinded unit and synthetic-manifold verification suite for Station B2 (`coaxial_and_pedal.py` & `subcones.py`)."""
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from crystal_compiler.adapters.base import (  # noqa: E402
    CapturedCursorPoint,
    FittedSlotBlock,
    ModelGeometry,
    eval_swiglu_activation,
)
from crystal_compiler.kernels.coaxial_and_pedal import (  # noqa: E402
    CoaxialCarrierReceipt,
    GuardVerificationReceipt,
    compute_native_cursor_margins,
    fit_coaxial_b_dark_carriers,
    solve_polished_subcone_diode,
    synthesize_fisher_proportional_slot_pair,
    verify_comounted_bf16_world_guard,
)
from crystal_compiler.optics import ResidencyGrade  # noqa: E402
from crystal_compiler.tape import SiteCoord  # noqa: E402
from mech_interp.circuit_gpu_fitter.fisher.subcones import (  # noqa: E402
    _correct_physical_gate,
    solve_fisher_reverse_bias_slot_pair,
    solve_positive_neutral_carrier,
)


class _SentinelTrippedError(AssertionError):
    """Raised if forward execution runs past `layers[dst_layer].post_attention_layernorm` pre-hook."""


class _TinyRMSNorm(nn.Module):
    def __init__(self, d: int, *, eps: float = 1e-6, sentinel: list[bool] | None = None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps
        self.variance_epsilon = eps
        self._sentinel = sentinel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._sentinel is not None and self._sentinel[0]:
            raise _SentinelTrippedError("Executed norm module that should have been skipped by dst pre-hook")
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms * self.weight.float()).to(dtype=x.dtype)


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, d: int, m: int, generator: torch.Generator, *, sentinel: list[bool] | None = None) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, m, bias=False)
        self.up_proj = nn.Linear(d, m, bias=False)
        self.down_proj = nn.Linear(m, d, bias=False)
        self.gate_proj.weight.data.copy_(0.06 * torch.randn((m, d), generator=generator))
        self.up_proj.weight.data.copy_(0.06 * torch.randn((m, d), generator=generator))
        self.down_proj.weight.data.copy_(0.06 * torch.randn((d, m), generator=generator))
        self._sentinel = sentinel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._sentinel is not None and self._sentinel[0]:
            raise _SentinelTrippedError("Executed MLP module at or after dst_layer")
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyDecoderLayer(nn.Module):
    def __init__(
        self,
        d: int,
        m: int,
        generator: torch.Generator,
        *,
        boost_mat: torch.Tensor | None = None,
        layer_sentinel: list[bool] | None = None,
        mlp_sentinel: list[bool] | None = None,
        post_norm_body_sentinel: list[bool] | None = None,
    ) -> None:
        super().__init__()
        self.input_layernorm = _TinyRMSNorm(d)
        self.self_attn = nn.Linear(d, d, bias=False)
        w_attn = 0.05 * torch.randn((d, d), generator=generator)
        if boost_mat is not None:
            w_attn = w_attn + boost_mat
        self.self_attn.weight.data.copy_(w_attn)
        self.post_attention_layernorm = _TinyRMSNorm(d, sentinel=post_norm_body_sentinel)
        self.mlp = _TinySwiGLUMLP(d, m, generator, sentinel=mlp_sentinel)
        self._layer_sentinel = layer_sentinel

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self._layer_sentinel is not None and self._layer_sentinel[0]:
            raise _SentinelTrippedError("Executed decoder layer strictly after dst_layer")
        h = h + self.self_attn(self.input_layernorm(h))
        return h + self.mlp(self.post_attention_layernorm(h))


class _TinyCoaxialBackbone(nn.Module):
    def __init__(
        self,
        vocab: int,
        d: int,
        m: int,
        n_layers: int,
        *,
        dst_layer: int,
        boost_mat: torch.Tensor,
        arm_sentinel: list[bool],
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(31415)
        self.embed_tokens = nn.Embedding(vocab, d)
        self.embed_tokens.weight.data.copy_(0.5 * torch.randn((vocab, d), generator=gen))
        self.embed = self.embed_tokens
        layers: list[nn.Module] = []
        for idx in range(n_layers):
            layers.append(
                _TinyDecoderLayer(
                    d,
                    m,
                    gen,
                    boost_mat=boost_mat if idx == dst_layer - 1 else None,
                    layer_sentinel=arm_sentinel if idx > dst_layer else None,
                    mlp_sentinel=arm_sentinel if idx >= dst_layer else None,
                )
            )
        self.layers = nn.ModuleList(layers)
        self.norm = _TinyRMSNorm(d, sentinel=arm_sentinel)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        del use_cache, kwargs
        h = self.embed_tokens(input_ids)
        if attention_mask is not None:
            h = h * attention_mask.unsqueeze(-1).to(dtype=h.dtype)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


class _TinyCoaxialModel(nn.Module):
    def __init__(
        self,
        vocab: int = 48,
        d: int = 24,
        m: int = 32,
        n_layers: int = 6,
        *,
        dst_layer: int = 3,
        boost_mat: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.arm_sentinel: list[bool] = [False]
        b_mat = torch.zeros((d, d)) if boost_mat is None else boost_mat
        self.model = _TinyCoaxialBackbone(
            vocab,
            d,
            m,
            n_layers,
            dst_layer=dst_layer,
            boost_mat=b_mat,
            arm_sentinel=self.arm_sentinel,
        )
        gen = torch.Generator().manual_seed(27182)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight.data.copy_(0.4 * torch.randn((vocab, d), generator=gen))

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        if self.arm_sentinel[0]:
            # `self.model(...)` should raise `_StopAtDst` inside `dst_layer` before returning here;
            # if `self.model(...)` ever returned normally, fail closed immediately.
            _ = self.model(input_ids, attention_mask=attention_mask, use_cache=use_cache, **kwargs)
            raise _SentinelTrippedError("Reached lm_head instead of early-stopping at dst_layer pre-hook")
        return self.lm_head(self.model(input_ids, attention_mask=attention_mask, use_cache=use_cache, **kwargs))


def _make_geometry(
    d_model: int = 32,
    vocab_size: int = 32,
    *,
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
    num_layers: int = 6,
    seed: int = 101,
) -> ModelGeometry:
    gen = torch.Generator().manual_seed(seed)
    w_u = 0.45 * torch.randn((vocab_size, d_model), generator=gen)
    scale = 0.85 + 0.30 * torch.rand((d_model,), generator=gen)
    _, _, vh = torch.linalg.svd(w_u.double(), full_matrices=False)
    w_u_top = vh[:4].contiguous()
    return ModelGeometry(
        model_id="synthetic/B2-Test",
        family="inkling_loop" if gate_softcap is not None else "qwen_hybrid",
        d_model=d_model,
        base_intermediate_size=64,
        num_layers=num_layers,
        total_visits=num_layers,
        vocab_size=vocab_size,
        compute_dtype="bfloat16",
        rmsnorm_convention="direct_weight",
        rms_norm_eps=1e-6,
        w_u=w_u,
        final_norm_scale=scale,
        w_u_top_basis=w_u_top,
        gate_softcap=gate_softcap,
        up_softcap=up_softcap,
    )


def _make_subcone_manifold(d: int = 32, seed: int = 2026) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    eye = torch.eye(d, dtype=torch.float32)
    s_vals = torch.linspace(-1.5, 1.5, 24)
    xp = (
        5.2 * eye[0].unsqueeze(0)
        + 0.8 * s_vals.unsqueeze(1) * eye[1].unsqueeze(0)
        + 0.04 * torch.randn((24, 4), generator=gen) @ eye[2:6]
    )
    xn_hi = (
        4.8 * eye[6].unsqueeze(0)
        + 1.8 * eye[0].unsqueeze(0)
        + 0.12 * torch.randn((16, 4), generator=gen) @ eye[7:11]
    )
    xn_lo = (
        4.8 * eye[11].unsqueeze(0)
        - 0.8 * eye[0].unsqueeze(0)
        + 0.12 * torch.randn((16, 3), generator=gen) @ eye[12:15]
    )
    xb = (
        4.8 * eye[15].unsqueeze(0)
        + 1.4 * eye[0].unsqueeze(0)
        + 0.12 * torch.randn((20, 4), generator=gen) @ eye[16:20]
    )
    return xp, xn_hi, xn_lo, xb


class StationB2CoaxialPedalGuardTests(unittest.TestCase):
    def test_subcones_neg_up_target_zero_and_legacy_bit_identity(self) -> None:
        xp, xn_hi, xn_lo, xb = _make_subcone_manifold(d=32, seed=2026)
        negs = [xn_hi, xn_lo]

        # 1. Default kwargs MUST remain bit-identical to legacy (`neg_up_target=0.22, active_only_pinv=False`).
        wu_default = solve_positive_neutral_carrier(xp, negs, xb, u_pos=1.0)
        wu_explicit = solve_positive_neutral_carrier(xp, negs, xb, u_pos=1.0, neg_up_target=0.22)
        self.assertTrue(torch.equal(wu_default, wu_explicit))

        band = torch.tensor([-6.0, -0.15, 4.75, 4.2, -8.0], dtype=torch.float64)
        wg_def, wu_pair_def = solve_fisher_reverse_bias_slot_pair(
            xp, negs, xb, [], g_pos=4.2, g_neg=-8.0, physical_gate_band=band
        )
        wg_exp, wu_pair_exp = solve_fisher_reverse_bias_slot_pair(
            xp,
            negs,
            xb,
            [],
            g_pos=4.2,
            g_neg=-8.0,
            physical_gate_band=band,
            neg_up_target=0.22,
            active_only_pinv=False,
        )
        self.assertTrue(torch.equal(wg_def, wg_exp))
        self.assertTrue(torch.equal(wu_pair_def, wu_pair_exp))

        # Legacy `0.22` leaves competing-mode negatives significantly positive (`> 0.15`).
        xn_all = torch.cat(negs, dim=0)
        self.assertGreater(float((xn_all @ wu_default).abs().max().item()), 0.15)

        # 2. `neg_up_target=0.0` symmetrically clamps `|Xn @ wu| <= 0.025` alongside `|Xb @ wu| <= 0.025`.
        wu_zero = solve_positive_neutral_carrier(xp, negs, xb, u_pos=1.0, neg_up_target=0.0)
        self.assertAlmostEqual(float((xp @ wu_zero).mean().item()), 1.0, delta=0.04)
        self.assertLessEqual(float((xn_all @ wu_zero).abs().max().item()), 0.025)
        self.assertLessEqual(float((xb @ wu_zero).abs().max().item()), 0.025)

        _, wu_pair_zero = solve_fisher_reverse_bias_slot_pair(
            xp, negs, xb, [], g_pos=4.2, g_neg=-8.0, neg_up_target=0.0
        )
        self.assertLessEqual(float((xn_all @ wu_pair_zero).abs().max().item()), 0.025)
        self.assertLessEqual(float((xb @ wu_pair_zero).abs().max().item()), 0.025)

    def test_active_only_pinv_and_polished_subcone_diode_sibling_band(self) -> None:
        # 1. Direct `_correct_physical_gate` (`q_basis=None`) check: inactive rows must NOT lock DOFs when `active_only_pinv=True`.
        d = 16
        eye = torch.eye(d, dtype=torch.float64)
        metric = torch.eye(d, dtype=torch.float64)
        inact_negs = eye[:10].float()  # initially at -10.0 <= -6.0 (inactive)
        active_pos = (0.75 * eye[0] + 0.50 * eye[10]).unsqueeze(0).float()  # initially at -3.5 < 0.5 (active low)
        sibs_empty = eye[:0].float()

        wg_init = torch.zeros(d, dtype=torch.float64)
        wg_init[:10] = -10.0
        wg_init[10] = 8.0
        wu_unit = eye[10].float()
        band = torch.tensor([-6.0, -0.15, 4.75, 4.2, -8.0], dtype=torch.float64)

        wg_legacy_def = _correct_physical_gate(
            wg_init, wu_unit, metric, active_pos, [inact_negs], sibs_empty, band
        )
        wg_legacy_false = _correct_physical_gate(
            wg_init, wu_unit, metric, active_pos, [inact_negs], sibs_empty, band, active_only_pinv=False
        )
        self.assertTrue(torch.equal(wg_legacy_def, wg_legacy_false))
        # Legacy `active_only_pinv=False` clamps inactive `e_0` displacement to ~0 at much larger Fisher norm cost.
        self.assertLess(float(abs((eye[0] @ (wg_legacy_false - wg_init)).item())), 1e-9)

        wg_act_only = _correct_physical_gate(
            wg_init, wu_unit, metric, active_pos, [inact_negs], sibs_empty, band, active_only_pinv=True
        )
        pos_bf16_row = active_pos.to(torch.bfloat16).double()[0]
        self.assertAlmostEqual(float((pos_bf16_row @ wg_act_only).item()), 4.2, places=4)
        # Inactive `e_0` is free to move (while staying <= -6.0 after minimal-norm step? Wait: check Fisher step norm!):
        cost_false = float(((wg_legacy_false - wg_init) @ metric @ (wg_legacy_false - wg_init)).item())
        cost_true = float(((wg_act_only - wg_init) @ metric @ (wg_act_only - wg_init)).item())
        self.assertLess(cost_true, 0.5 * cost_false)
        self.assertGreater(float(abs((eye[0] @ (wg_act_only - wg_init)).item())), 1.0)

        # 2. End-to-end `solve_polished_subcone_diode` with `same_mode_siblings`.
        xp, xn_hi, xn_lo, xb = _make_subcone_manifold(d=32, seed=4040)
        eye32 = torch.eye(32, dtype=torch.float32)
        # Construct siblings: one mildly negative trough candidate (`-0.25 * xp_mean + 0.20 * xn_hi_mean + orth`)
        # and one high sibling (`1.35 * xp_mean + orth`) so `[-6.0, -0.15, g_pos + 0.55, g_pos, g_neg]` engages.
        sib_trough = -0.18 * xp[:4] + 0.22 * xn_hi[:4] + 3.5 * eye32[22].unsqueeze(0)
        sib_high = 1.35 * xp[4:8] + 2.0 * eye32[23].unsqueeze(0)
        siblings = torch.cat([sib_trough, sib_high], dim=0)
        within_blocks = [xp[:12], xp[12:]]

        wg_pol, wu_pol = solve_polished_subcone_diode(
            xp,
            [xn_hi, xn_lo],
            xb,
            within_blocks,
            same_mode_siblings=siblings,
            g_pos=4.2,
            g_neg=-8.0,
        )
        xn_all = torch.cat([xn_hi, xn_lo], dim=0)
        self.assertLessEqual(float((xn_all @ wu_pol).abs().max().item()), 0.025)
        self.assertLessEqual(float((xb @ wu_pol).abs().max().item()), 0.025)
        self.assertGreaterEqual(float((xp.bfloat16().float() @ wg_pol.bfloat16().float()).min().item()), 0.5)
        self.assertLessEqual(float((xn_all.bfloat16().float() @ wg_pol.bfloat16().float()).max().item()), -5.95)

        sib_rows_bf16 = siblings.bfloat16().double()
        sib_g = sib_rows_bf16 @ wg_pol.bfloat16().double()
        sib_u = sib_rows_bf16 @ wu_pol.bfloat16().double()
        in_band_or_off = (sib_g <= -5.95) | (
            (sib_g >= -0.20) & (sib_g <= 4.80) & ((F.silu(sib_g) * sib_u) >= -1e-4)
        )
        self.assertTrue(bool(in_band_or_off.all().item()), f"Sibling gates violated band: {sib_g.tolist()}")

    def test_native_cursor_margins_and_fisher_proportional_slot_pair(self) -> None:
        # 1. `compute_native_cursor_margins`: exact `final_norm_out`, `resid_pre` RMSNorm fallback, & `per_row_contrasts`.
        geom = _make_geometry(d_model=32, vocab_size=24, seed=707)
        gen = torch.Generator().manual_seed(808)
        h_norm_0 = torch.randn(32, generator=gen)
        h_norm_1 = torch.randn(32, generator=gen)
        resid_2 = 3.0 * torch.randn(32, generator=gen)
        rms_2 = resid_2.double().pow(2).mean().add(geom.rms_norm_eps).rsqrt()
        expected_norm_2 = resid_2.double() * rms_2 * geom.final_norm_scale.double()

        pts = [
            CapturedCursorPoint(resid_pre=torch.zeros(32), mlp_in=torch.zeros(32), final_norm_out=h_norm_0),
            CapturedCursorPoint(resid_pre=torch.zeros(32), mlp_in=torch.zeros(32), final_norm_out=h_norm_1),
            CapturedCursorPoint(resid_pre=resid_2, mlp_in=torch.zeros(32), final_norm_out=None),
        ]
        pos_ids = (2, 5)
        neg_ids = (7, 9, 11)
        margins = compute_native_cursor_margins(pts, geom, pos_ids, neg_ids)
        self.assertEqual(margins.dtype, torch.float64)
        self.assertEqual(tuple(margins.shape), (3,))

        w_u_d = geom.w_u.double()
        for idx, h_ref in enumerate((h_norm_0.double(), h_norm_1.double(), expected_norm_2)):
            want = float((w_u_d[list(pos_ids)] @ h_ref).max().item() - (w_u_d[list(neg_ids)] @ h_ref).max().item())
            self.assertAlmostEqual(float(margins[idx].item()), want, places=5)

        row_contrasts = [(1, (4, 8)), (3, (6,)), (10, (12, 14, 15))]
        custom_margins = compute_native_cursor_margins(
            pts, geom, pos_ids, neg_ids, per_row_contrasts=row_contrasts
        )
        for idx, (h_ref, (p_id, c_ids)) in enumerate(
            zip((h_norm_0.double(), h_norm_1.double(), expected_norm_2), row_contrasts)
        ):
            want_c = float((w_u_d[p_id] @ h_ref).item() - (w_u_d[list(c_ids)] @ h_ref).max().item())
            self.assertAlmostEqual(float(custom_margins[idx].item()), want_c, places=5)

        # 2. `synthesize_fisher_proportional_slot_pair`: settled silence, linear ramp, saturation, & off-cone clamp.
        xp, xn_hi, xn_lo, xb = _make_subcone_manifold(d=32, seed=2026)
        wg_fisher, b_carrier = solve_polished_subcone_diode(xp, [xn_hi, xn_lo], xb, [], g_pos=4.2, g_neg=-8.0)

        s_vals = torch.linspace(-1.5, 1.5, 24, dtype=torch.float64)
        tau = 2.0
        delta_sat = 3.0
        y_pos = 0.5 + 2.2 * s_vals  # spans [-2.80, +3.80] across saturated, linear, and settled regimes
        d_chord = 1.6 * torch.eye(32, dtype=torch.float32)[24]
        g_reg = 5.0 * torch.eye(32, dtype=torch.float64)

        w_gate, w_up, w_down = synthesize_fisher_proportional_slot_pair(
            xp,
            y_pos,
            [xn_hi, xn_lo],
            xb,
            wg_fisher,
            b_carrier,
            d_chord,
            g_reg,
            tau=tau,
            delta_sat=delta_sat,
            g_pos=4.2,
            k_steep=32.0,
        )
        self.assertEqual(tuple(w_gate.shape), (2, 32))
        self.assertEqual(tuple(w_up.shape), (2, 32))
        self.assertEqual(tuple(w_down.shape), (32, 2))

        dh_pos = eval_swiglu_activation(xp @ w_gate.T, xp @ w_up.T) @ w_down.T
        chord_norm = float(d_chord.norm().item())
        chord_sq = float(d_chord.pow(2).sum().item())
        rel_norms = dh_pos.norm(dim=1) / chord_norm
        signed_gains = (dh_pos @ d_chord) / chord_sq
        xi = (tau - y_pos) / delta_sat

        # (a) Settled (`y_pos >= tau` => `xi <= 0`): `||dh|| ~ 0`.
        settled_mask = y_pos >= tau
        self.assertGreaterEqual(int(settled_mask.sum().item()), 6)
        self.assertLessEqual(float(rel_norms[settled_mask.cpu()].max().item()), 0.02)

        # (b) Linear proportional regime (`0.12 <= xi <= 0.88`): monotone & closely tracks `xi`.
        lin_mask = (xi >= 0.12) & (xi <= 0.88)
        self.assertGreaterEqual(int(lin_mask.sum().item()), 7)
        xi_lin = xi[lin_mask].float()
        gains_lin = signed_gains[lin_mask.cpu()]
        # `y_pos` increases with index => `xi` decreases with index => `gains_lin` decreases strictly with index.
        diffs = gains_lin[:-1] - gains_lin[1:]
        self.assertTrue(bool((diffs > 0.02).all().item()), f"Non-monotone proportional gains: {gains_lin.tolist()}")
        self.assertLessEqual(float((gains_lin - xi_lin).abs().max().item()), 0.05)

        # (c) Saturation regime (`xi >= 1.05`, i.e. `tau - y_pos >= 1.05 * delta_sat`): flat plateau at `~ 1.0 * d_chord`.
        sat_mask = xi >= 1.05
        self.assertGreaterEqual(int(sat_mask.sum().item()), 5)
        gains_sat = signed_gains[sat_mask.cpu()]
        self.assertGreaterEqual(float(gains_sat.min().item()), 0.92)
        self.assertLessEqual(float(gains_sat.max().item()), 1.08)
        self.assertLessEqual(float((gains_sat.max() - gains_sat.min()).item()), 0.04)

        # (d) Off-cone clamp (`X_off`): `gates <= -6.0` and quadratic SwiGLU silence.
        x_off = torch.cat([xn_hi, xn_lo, xb], dim=0)
        off_gates = x_off @ w_gate.T
        self.assertLessEqual(float(off_gates.max().item()), -6.0)
        dh_off = eval_swiglu_activation(off_gates, x_off @ w_up.T) @ w_down.T
        self.assertLessEqual(float((dh_off.norm(dim=1).max() / chord_norm).item()), 1e-4)

        # (e) Softcap `geom` auto-selects `k_steep=16.0` when `k_steep == 32.0`, plus `q_forb` SOCP constraint.
        soft_geom = _make_geometry(d_model=32, vocab_size=24, gate_softcap=4.0, up_softcap=25.0, seed=707)
        q_forb = torch.eye(32, dtype=torch.float64)[28:32].contiguous()
        wg_sc, wu_sc, wd_sc = synthesize_fisher_proportional_slot_pair(
            xp,
            y_pos,
            [xn_hi, xn_lo],
            xb,
            wg_fisher,
            b_carrier,
            d_chord,
            g_reg,
            tau=tau,
            delta_sat=delta_sat,
            q_forb=q_forb,
            max_l2_leak=0.04,
            geom=soft_geom,
        )
        self.assertAlmostEqual(float(wd_sc[:, 0].norm().item()), chord_norm / 16.0, places=5)
        self.assertAlmostEqual(float(w_down[:, 0].norm().item()), chord_norm / 32.0, places=5)
        for slot_i in range(2):
            self.assertLessEqual(float((q_forb @ wg_sc[slot_i].double()).norm().item()), 0.045)
            self.assertLessEqual(float((q_forb @ wu_sc[slot_i].double()).norm().item()), 0.045)

    def test_fit_coaxial_b_dark_carriers_orthonormality_and_dst_early_stop(self) -> None:
        d = 24
        eye = torch.eye(d, dtype=torch.float32)
        v_forb = eye[:4].clone()  # forbidden basis spans coords 0..3
        # Plant a high-gain 2D dark channel on coords (6, 7) -> (8, 9) across layers 2 and 3.
        boost = 1.35 * torch.outer(eye[8], eye[6]) + 0.95 * torch.outer(eye[9], eye[7])
        model = _TinyCoaxialModel(vocab=48, d=d, m=32, n_layers=6, dst_layer=3, boost_mat=boost)
        geom = _make_geometry(d_model=d, vocab_size=48, num_layers=6, seed=515)
        probe_sequences = [(1, 4, 7, 11), (2, 5, 8, 12), (3, 6, 9)]

        model.arm_sentinel[0] = True
        receipt = fit_coaxial_b_dark_carriers(
            model,
            geom,
            probe_sequences,
            v_forb,
            src_layer=1,
            dst_layer=3,
            num_carriers=2,
            probe_rank=16,
            fd_eps=0.05,
        )
        model.arm_sentinel[0] = False

        # Verify all temporary hooks were cleaned up even with `_StopAtDst` unwinding.
        for layer in model.model.layers:
            self.assertEqual(len(layer._forward_hooks), 0)
            self.assertEqual(len(layer.mlp._forward_hooks), 0)
            self.assertEqual(len(layer.mlp._forward_pre_hooks), 0)
            self.assertEqual(len(layer.post_attention_layernorm._forward_pre_hooks), 0)

        self.assertIsInstance(receipt, CoaxialCarrierReceipt)
        self.assertEqual((receipt.src_layer, receipt.dst_layer), (1, 3))
        self.assertEqual(tuple(receipt.b_dark.shape), (d, 2))
        self.assertEqual(tuple(receipt.transported_b_dark.shape), (d, 2))
        self.assertEqual(len(receipt.singular_gains), 2)
        self.assertGreaterEqual(receipt.singular_gains[0], receipt.singular_gains[1])
        self.assertGreater(receipt.singular_gains[1], 0.5)

        b_f64 = receipt.b_dark.double()
        gram_err = float((b_f64.T @ b_f64 - torch.eye(2, dtype=torch.float64)).abs().max().item())
        self.assertLess(gram_err, 1e-5)

        forb_leak = float((v_forb.double() @ b_f64).abs().max().item())
        self.assertLess(forb_leak, 1e-6)
        self.assertLess(receipt.max_forb_leak, 1e-6)

        # Cross-check `transported_b_dark[:, 0]` against independent ground-truth central differences.
        b0 = b_f64[:, 0]
        eps_check = 0.05
        gt_cols: list[torch.Tensor] = []
        for seq in probe_sequences:
            ids = torch.tensor([seq], dtype=torch.long)
            captured: list[torch.Tensor] = []
            delta_holder: list[torch.Tensor | None] = [None]

            h_src = model.model.layers[1].mlp.register_forward_hook(
                lambda _m, _a, out: out + delta_holder[0] if delta_holder[0] is not None else out
            )
            h_dst = model.model.layers[3].post_attention_layernorm.register_forward_pre_hook(
                lambda _m, args: captured.append(args[0][:, -1, :].detach().double())
            )
            try:
                delta_vec = torch.zeros((1, len(seq), d), dtype=torch.float32)
                delta_vec[0, -1, :] = (eps_check * b0).float()
                delta_holder[0] = delta_vec
                _ = model(ids)
                delta_holder[0] = -delta_vec
                _ = model(ids)
            finally:
                h_src.remove()
                h_dst.remove()
            gt_cols.append((captured[0][0] - captured[1][0]) / (2.0 * eps_check))

        gt_mean = torch.stack(gt_cols, dim=0).mean(dim=0)
        t0 = receipt.transported_b_dark[:, 0].double()
        cos_sim = float(F.cosine_similarity(t0.unsqueeze(0), gt_mean.unsqueeze(0)).item())
        self.assertGreater(cos_sim, 0.995)

    def test_verify_comounted_bf16_world_guard_sibling_excusal_and_fail_closed(self) -> None:
        d = 32
        eye = torch.eye(d, dtype=torch.float32)
        geom = _make_geometry(d_model=d, vocab_size=24, seed=909)
        site = SiteCoord(5)
        target_dir = eye[20]
        sib_dir = eye[21]
        q_forb_f64 = eye[28:32].double().contiguous()

        # Candidate fires on `e[0]` (+0.85 along `target_dir`) and stays deeply off (-12.0) on `e[1..4]`.
        wg_cand = (-12.0 * (eye[1] + eye[2] + eye[3] + eye[4]) + 5.0 * eye[0]).unsqueeze(0)
        wu_cand = eye[0].unsqueeze(0)
        wd_cand = (0.17 * target_dir).unsqueeze(1).contiguous()
        cand_block = FittedSlotBlock(
            leaf_name="orient_probe",
            site=site,
            bank="OrientTrunk",
            residency=ResidencyGrade.DYNAMIC_CARTRIDGE,
            slot_lo=64,
            slot_hi=65,
            w_gate=wg_cand,
            w_up=wu_cand,
            w_down=wd_cand,
        )

        # Co-mounted sibling fires strongly (~2.5 L2 along `sib_dir` >> 0.35) on `e[1]` and stays off elsewhere.
        wg_sib = (-12.0 * (eye[0] + eye[2] + eye[3] + eye[4]) + 5.0 * eye[1]).unsqueeze(0)
        wu_sib = eye[1].unsqueeze(0)
        wd_sib = (0.50 * sib_dir).unsqueeze(1).contiguous()
        sib_block = FittedSlotBlock(
            leaf_name="orient_read",
            site=site,
            bank="OrientTrunk",
            residency=ResidencyGrade.DYNAMIC_CARTRIDGE,
            slot_lo=65,
            slot_hi=66,
            w_gate=wg_sib,
            w_up=wu_sib,
            w_down=wd_sib,
        )

        x_pos = torch.stack([eye[0], 1.1 * eye[0], eye[0], 1.05 * eye[0]], dim=0)
        pos_worlds = ["w0", "w1", "w2", "w3"]
        # Rows 0 and 3 are `eye[1]` (commanded by `sib_block`); rows 1, 2, 4, 5 are `eye[2]` (uncommanded, quiet).
        x_neg = torch.stack([eye[1], eye[2], eye[2], eye[1], eye[2], eye[2]], dim=0)
        neg_worlds = ["w4", "w4", "w5", "w6", "w6", "w7"]
        cmd_mask = torch.tensor([True, False, False, True, False, False], dtype=torch.bool)
        x_bg = eye[3].unsqueeze(0).repeat(8, 1)

        # 1. With `commanded_neg_mask=True` on sibling-owned cursors, guard ACCEPTS.
        rec_ok = verify_comounted_bf16_world_guard(
            geom,
            cand_block,
            [sib_block],
            x_grd_pos=x_pos,
            pos_worlds=pos_worlds,
            target_dir=target_dir,
            x_grd_neg=x_neg,
            neg_worlds=neg_worlds,
            commanded_neg_mask=cmd_mask,
            x_grd_bg=x_bg,
            q_forb_f64=q_forb_f64,
        )
        self.assertIsInstance(rec_ok, GuardVerificationReceipt)
        self.assertTrue(rec_ok.accepted, f"Expected acceptance when sibling writes are excused: {rec_ok}")
        self.assertGreater(rec_ok.worst_world_pos_signed_write, 0.5)
        self.assertLessEqual(rec_ok.worst_world_uncommanded_neg_bf16_l2, 0.05)
        self.assertLessEqual(rec_ok.bg_p95_bf16_l2, 0.05)
        self.assertLessEqual(rec_ok.wu_nullspace_leak, 1e-5)

        # 2. Without `commanded_neg_mask`, the exact same co-mounted BF16 bank write (~2.5 > 0.35) REJECTS.
        rec_unexcused = verify_comounted_bf16_world_guard(
            geom,
            cand_block,
            [sib_block],
            x_grd_pos=x_pos,
            pos_worlds=pos_worlds,
            target_dir=target_dir,
            x_grd_neg=x_neg,
            neg_worlds=neg_worlds,
            commanded_neg_mask=torch.zeros(len(x_neg), dtype=torch.bool),
            x_grd_bg=x_bg,
            q_forb_f64=q_forb_f64,
        )
        self.assertFalse(rec_unexcused.accepted)
        self.assertGreater(rec_unexcused.worst_world_uncommanded_neg_bf16_l2, 1.5)

        # 3. Single uncommanded BF16 negative leak in 1 of 8 worlds (defeating legacy `p85`) REJECTS.
        x_neg_tail_leak = eye[2].unsqueeze(0).repeat(16, 1)
        x_neg_tail_leak[-1] = eye[0]  # uncommanded cursor where `cand_block` leaks ~0.85 > 0.35!
        neg_worlds_8 = [f"wn_{i // 2}" for i in range(16)]
        rec_single_leak = verify_comounted_bf16_world_guard(
            geom,
            cand_block,
            [sib_block],
            x_grd_pos=x_pos,
            pos_worlds=pos_worlds,
            target_dir=target_dir,
            x_grd_neg=x_neg_tail_leak,
            neg_worlds=neg_worlds_8,
            commanded_neg_mask=torch.zeros(16, dtype=torch.bool),
            x_grd_bg=x_bg,
            q_forb_f64=q_forb_f64,
        )
        self.assertFalse(rec_single_leak.accepted)
        self.assertGreater(rec_single_leak.worst_world_uncommanded_neg_bf16_l2, 0.5)

        # 4. Fail-closed on weak worst-world positive write (`<= 0.05`), `bg_p95_bf16_l2`, and `wu_nullspace_leak`.
        x_pos_weak = x_pos.clone()
        x_pos_weak[-1] = eye[2]  # world "w3" gets ~0.0 positive write <= 0.05
        rec_weak_pos = verify_comounted_bf16_world_guard(
            geom,
            cand_block,
            [],
            x_grd_pos=x_pos_weak,
            pos_worlds=pos_worlds,
            target_dir=target_dir,
            x_grd_neg=eye[2].unsqueeze(0).repeat(4, 1),
            neg_worlds=["wn0", "wn1", "wn2", "wn3"],
            x_grd_bg=x_bg,
            q_forb_f64=q_forb_f64,
        )
        self.assertFalse(rec_weak_pos.accepted)
        self.assertLessEqual(rec_weak_pos.worst_world_pos_signed_write, 0.05)

        rec_bad_bg = verify_comounted_bf16_world_guard(
            geom,
            cand_block,
            [],
            x_grd_pos=x_pos,
            pos_worlds=pos_worlds,
            target_dir=target_dir,
            x_grd_neg=eye[2].unsqueeze(0).repeat(4, 1),
            neg_worlds=["wn0", "wn1", "wn2", "wn3"],
            x_grd_bg=eye[0].unsqueeze(0).repeat(8, 1),  # leaks ~0.85 > 0.35 on background
            q_forb_f64=q_forb_f64,
        )
        self.assertFalse(rec_bad_bg.accepted)
        self.assertGreater(rec_bad_bg.bg_p95_bf16_l2, 0.35)

        leaking_wd = (0.17 * target_dir + 0.25 * eye[28]).unsqueeze(1).contiguous()
        bad_null_block = FittedSlotBlock(
            leaf_name="bad_null",
            site=site,
            bank="OrientTrunk",
            residency=ResidencyGrade.DYNAMIC_CARTRIDGE,
            slot_lo=64,
            slot_hi=65,
            w_gate=wg_cand,
            w_up=wu_cand,
            w_down=leaking_wd,
        )
        rec_bad_null = verify_comounted_bf16_world_guard(
            geom,
            bad_null_block,
            [],
            x_grd_pos=x_pos,
            pos_worlds=pos_worlds,
            target_dir=target_dir,
            x_grd_neg=eye[2].unsqueeze(0).repeat(4, 1),
            neg_worlds=["wn0", "wn1", "wn2", "wn3"],
            x_grd_bg=x_bg,
            q_forb_f64=q_forb_f64,
        )
        self.assertFalse(rec_bad_null.accepted)
        self.assertGreater(rec_bad_null.wu_nullspace_leak, 0.05)

        # 5. SoftcappedSwiGLU (`gate_softcap=4.0, up_softcap=25.0`) BF16 evaluation fidelity.
        soft_geom = _make_geometry(d_model=d, vocab_size=24, gate_softcap=4.0, up_softcap=25.0, seed=909)
        wg_hi = (-12.0 * eye[2] + 8.0 * eye[0]).unsqueeze(0)
        high_gate_block = FittedSlotBlock(
            leaf_name="softcap_probe",
            site=site,
            bank="OrientTrunk",
            residency=ResidencyGrade.DYNAMIC_CARTRIDGE,
            slot_lo=64,
            slot_hi=65,
            w_gate=wg_hi,
            w_up=wu_cand,
            w_down=(0.20 * target_dir).unsqueeze(1).contiguous(),
        )
        rec_soft = verify_comounted_bf16_world_guard(
            soft_geom,
            high_gate_block,
            [],
            x_grd_pos=eye[0].unsqueeze(0).repeat(2, 1),
            pos_worlds=["ws0", "ws1"],
            target_dir=target_dir,
            x_grd_neg=eye[2].unsqueeze(0).repeat(2, 1),
            neg_worlds=["wn0", "wn1"],
            x_grd_bg=x_bg,
            q_forb_f64=q_forb_f64,
        )
        self.assertTrue(rec_soft.accepted)
        # Uncapped `SiLU(8.0) * 1.0 * 0.20` would be ~1.60; `gate_softcap=4.0` caps it near ~0.77 (< 1.0).
        self.assertLess(rec_soft.worst_world_pos_signed_write, 1.0)
        self.assertGreater(rec_soft.worst_world_pos_signed_write, 0.65)

    def test_high_dim_nullspace_pedal_shrinkage_and_settled_guard_mask(self) -> None:
        # `d=128` (`n_pos=16 << d`): fit rows occupy coords `0..43`, leaving `64..127` as an unseen schema nullspace.
        d = 128
        n_pos = 16
        gen = torch.Generator().manual_seed(2027)
        eye = torch.eye(d, dtype=torch.float32)
        s_vals = torch.linspace(-1.5, 1.5, n_pos)
        xp = (
            5.2 * eye[0].unsqueeze(0)
            + 0.9 * s_vals.unsqueeze(1) * eye[1].unsqueeze(0)
            + 0.15 * torch.randn((n_pos, 14), generator=gen) @ eye[2:16]
        )
        # Fit negatives carry positive trunk component (`+2.2 * eye[0]`) plus a fit-world schema feature (`eye[20]`),
        # so unseen Guard negatives (`eye[64:80]`) still project positively onto `b_carrier` while `delta_m -> 0` off-manifold.
        xn_fit = (
            5.4 * eye[18].unsqueeze(0)
            + 2.2 * eye[0].unsqueeze(0)
            + 2.6 * eye[20].unsqueeze(0)
            + 0.20 * torch.randn((12, 11), generator=gen) @ eye[21:32]
        )
        xb_fit = (
            5.0 * eye[19].unsqueeze(0)
            + 1.4 * eye[0].unsqueeze(0)
            + 0.20 * torch.randn((12, 12), generator=gen) @ eye[32:44]
        )

        wg_fisher, b_carrier = solve_polished_subcone_diode(xp, [xn_fit], xb_fit, [], g_pos=4.2, g_neg=-8.0)
        tau = 1.8
        delta_sat = 3.5
        y_pos = 0.4 + 2.0 * s_vals.double()
        y_pos[-1] = 18.0  # extreme settled outlier must be clamped without inflating `||delta_m||`
        d_chord = 1.4 * eye[96]
        g_reg = 24.0 * torch.eye(d, dtype=torch.float64)

        w_gate, w_up, w_down = synthesize_fisher_proportional_slot_pair(
            xp,
            y_pos,
            [xn_fit],
            xb_fit,
            wg_fisher,
            b_carrier,
            d_chord,
            g_reg,
            tau=tau,
            delta_sat=delta_sat,
            g_pos=4.2,
            k_steep=12.0,
        )

        # 1. Unseen orthogonal negative directions (`coords 64..79`) stay `<= -5.5` gate (`delta_m -> 0` in nullspace).
        x_unseen_neg = 5.4 * eye[18].unsqueeze(0) + 2.2 * eye[0].unsqueeze(0) + 3.0 * eye[64:80]
        self.assertGreater(float((x_unseen_neg @ b_carrier).min().item()), 0.05)
        unseen_gates = x_unseen_neg @ w_gate.T
        self.assertLessEqual(
            float(unseen_gates.max().item()),
            -5.5,
            f"Off-manifold negative gates blew up: max={float(unseen_gates.max().item()):.3f}",
        )
        # Purely unseen nullspace coordinates (`64..95`) carry zero spurious gate energy.
        self.assertLessEqual(float(w_gate[:, 64:96].norm().item()), 1e-6)

        # 2. `verify_comounted_bf16_world_guard` accepts a proportional pedal whose settled `guard_pos` rows emit `~0.0`
        # when `active_pos_mask` marks unsettled rows (`y_grd < tau - 0.35`).
        geom = _make_geometry(d_model=d, vocab_size=32, seed=2027)
        q_forb_f64 = eye[120:124].double().contiguous()
        pedal_block = FittedSlotBlock(
            leaf_name="orient_probe_pedal",
            site=SiteCoord(5),
            bank="OrientTrunk",
            residency=ResidencyGrade.DYNAMIC_CARTRIDGE,
            slot_lo=64,
            slot_hi=66,
            w_gate=w_gate,
            w_up=w_up,
            w_down=w_down,
        )

        # Build 4 Guard worlds: worlds `gw0, gw1` have 1 unsettled row (`xp[0..1]`) + 1 settled row (`xp[-2:]`);
        # worlds `gw2, gw3` are 100% settled (`xp[-3:-1]`), emitting ~0.000!
        x_grd_pos = torch.stack([xp[0], xp[-2], xp[1], xp[-1], xp[-2], xp[-1]], dim=0)
        pos_worlds = ["gw0", "gw0", "gw1", "gw1", "gw2", "gw3"]
        y_grd = torch.tensor(
            [float(y_pos[0]), float(y_pos[-2]), float(y_pos[1]), 5.5, float(y_pos[-2]), 6.0],
            dtype=torch.float64,
        )
        active_mask = y_grd < (tau - 0.35)
        self.assertEqual(active_mask.tolist(), [True, False, True, False, False, False])

        # Verify settled rows genuinely write ~0.0 in BF16.
        dh_settled = (
            eval_swiglu_activation(
                x_grd_pos[~active_mask].bfloat16() @ w_gate.bfloat16().T,
                x_grd_pos[~active_mask].bfloat16() @ w_up.bfloat16().T,
            ).bfloat16()
            @ w_down.bfloat16().T
        ).float()
        self.assertLessEqual(float(dh_settled.norm(dim=-1).max().item()), 0.03)

        neg_worlds = [f"gn_{i // 4}" for i in range(int(x_unseen_neg.shape[0]))]
        rec_pedal_ok = verify_comounted_bf16_world_guard(
            geom,
            pedal_block,
            [],
            x_grd_pos=x_grd_pos,
            pos_worlds=pos_worlds,
            target_dir=d_chord,
            x_grd_neg=x_unseen_neg,
            neg_worlds=neg_worlds,
            active_pos_mask=active_mask,
            x_grd_bg=xb_fit,
            q_forb_f64=q_forb_f64,
        )
        self.assertTrue(rec_pedal_ok.accepted, f"Expected proportional pedal acceptance: {rec_pedal_ok}")
        self.assertGreater(rec_pedal_ok.worst_world_pos_signed_write, 0.5)
        self.assertLessEqual(rec_pedal_ok.worst_world_uncommanded_neg_bf16_l2, 0.05)

        # Also accepts a Hippocratic pedal when 100% of Guard rows are already settled (`active_pos_mask` all False),
        # while still enforcing `worst_world_min_pos >= -0.05 * width_scale` against backfire.
        rec_all_settled = verify_comounted_bf16_world_guard(
            geom,
            pedal_block,
            [],
            x_grd_pos=x_grd_pos[~active_mask],
            pos_worlds=["gw0", "gw1", "gw2", "gw3"],
            target_dir=d_chord,
            x_grd_neg=x_unseen_neg,
            neg_worlds=neg_worlds,
            active_pos_mask=torch.zeros(4, dtype=torch.bool),
            x_grd_bg=xb_fit,
            q_forb_f64=q_forb_f64,
        )
        self.assertTrue(rec_all_settled.accepted, f"Expected all-settled Hippocratic acceptance: {rec_all_settled}")

        rec_backfire = verify_comounted_bf16_world_guard(
            geom,
            pedal_block,
            [],
            x_grd_pos=x_grd_pos,
            pos_worlds=pos_worlds,
            target_dir=-d_chord,  # inverted target -> unsettled rows push backwards!
            x_grd_neg=x_unseen_neg,
            neg_worlds=neg_worlds,
            active_pos_mask=torch.zeros(len(x_grd_pos), dtype=torch.bool),
            x_grd_bg=xb_fit,
            q_forb_f64=q_forb_f64,
        )
        self.assertFalse(rec_backfire.accepted)


if __name__ == "__main__":
    unittest.main()
