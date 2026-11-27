"""Softcapped SwiGLU sidecar packs, projections and router scales."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import torch
import torch.nn as nn

from .. import sidecar_banks as _pkg


INKLING_UNPADDED_VOCAB_SIZE: int = 200_058
TOK_IMAGE_PLACEHOLDER: int = 200_054
DEFAULT_PASS_SCALE: tuple[float, float, float] = (1.0, 1.0, 1.0)
ZENER_GATE_MIN_BOUND: float = -0.270
ZENER_GATE_MAX_BOUND: float = 4.0


@dataclass(frozen=True, slots=True)
class VocabChannelPatch:
    """Reversible untied `embed.weight` / `lm_head.weight` row patch (`< 200_058`, `!= 200_054`)."""

    label: str
    token_id: int
    token_str: str
    donor_token_id: int | None
    embed_row: tuple[float, ...] | None
    unembed_row: tuple[float, ...] | None


def project_vocab_rows_to_inkling_hypersphere(
    embed_row: torch.Tensor | list[float] | None,
    unembed_row: torch.Tensor | list[float] | None,
    *,
    d_model: int,
    eps: float = 1e-12,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Project `embed_row` onto `S^{D-1}(sqrt(D))` and `unembed_row` onto `S^{D-1}(1.0)` (`Plate 7A`)."""
    e_out: torch.Tensor | None = None
    u_out: torch.Tensor | None = None
    if embed_row is not None:
        e_t = embed_row.double() if isinstance(embed_row, _pkg.torch.Tensor) else _pkg.torch.tensor(embed_row, dtype=_pkg.torch.float64)
        if e_t.shape != (d_model,):
            raise ValueError(f"embed_row shape {tuple(e_t.shape)} != ({d_model},)")
        e_norm = float(_pkg.torch.linalg.vector_norm(e_t).item())
        if not _pkg.math.isfinite(e_norm) or e_norm <= eps:
            raise ValueError("embed_row must have finite, nonzero L2 norm")
        e_out = (e_t * (_pkg.math.sqrt(float(d_model)) / e_norm)).to(_pkg.torch.float32)
    if unembed_row is not None:
        u_t = unembed_row.double() if isinstance(unembed_row, _pkg.torch.Tensor) else _pkg.torch.tensor(unembed_row, dtype=_pkg.torch.float64)
        if u_t.shape != (d_model,):
            raise ValueError(f"unembed_row shape {tuple(u_t.shape)} != ({d_model},)")
        u_norm = float(_pkg.torch.linalg.vector_norm(u_t).item())
        if not _pkg.math.isfinite(u_norm) or u_norm <= eps:
            raise ValueError("unembed_row must have finite, nonzero L2 norm")
        u_out = (u_t / u_norm).to(_pkg.torch.float32)
    return e_out, u_out


def compute_shortconv_cursor_gain(
    post_mlp_conv_mod: Any,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor | None:
    """Compute `(1 + w_conv[:, -1]) / sqrt(k_sz + 1)` (`(1 + w_conv[:, 3]) / sqrt(5)` for `k_sz = 4`)."""
    if post_mlp_conv_mod is None or not hasattr(post_mlp_conv_mod, "conv1d"):
        return None
    w_raw = getattr(post_mlp_conv_mod.conv1d, "weight", None)
    if not isinstance(w_raw, _pkg.torch.Tensor) or w_raw.ndim < 2:
        return None
    dev = w_raw.device if device is None else _pkg.torch.device(device)
    w_f32 = w_raw.detach().to(device=dev, dtype=_pkg.torch.float32)
    k_sz = int(w_f32.shape[-1])
    if k_sz <= 0:
        return None
    w_cursor = w_f32.reshape(int(w_f32.shape[0]), k_sz)[:, -1]
    return (1.0 + w_cursor) / _pkg.math.sqrt(float(k_sz + 1))


def precompensate_w_down_for_shortconv(
    w_down: torch.Tensor,
    post_mlp_conv_mod: Any,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Divide `[d_model, span]` `w_down` coordinate-wise by `(1 + w_conv[:, 3]) / sqrt(5)` for static MoE parity."""
    gain = _pkg.compute_shortconv_cursor_gain(post_mlp_conv_mod, device=w_down.device)
    if gain is None:
        return w_down.clone()
    if int(gain.shape[0]) != int(w_down.shape[0]):
        raise ValueError(f"ShortConv gain dim {int(gain.shape[0])} != w_down rows {int(w_down.shape[0])}")
    if bool((gain.abs() < eps).any().item()):
        raise ValueError("Singular ShortConv cursor tap: |1 + w_conv[:, -1]| / sqrt(k + 1) < eps")
    return (w_down.float() / gain.unsqueeze(-1)).to(w_down.dtype)


def softcapped_gate_zener(gate: torch.Tensor, gate_cap: float = 4.0) -> torch.Tensor:
    """Evaluate Zener-clamped `(gate_cap * tanh(g / gate_cap)) * sigmoid(g)` bounded in `[-0.270, +4.0]`."""
    g_f = gate.float()
    return (_pkg.torch.tanh(g_f / gate_cap) * gate_cap) * _pkg.torch.sigmoid(g_f)


def compute_router_scale_batch(
    x_normed: torch.Tensor,
    mlp_module: nn.Module | None,
    router_weights: torch.Tensor,
    router_biases: torch.Tensor | None,
    *,
    active_slot_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute joint `128 + R` (`E + R`) post-sigmoid `Inkling2LoopTopKRouter` top-k competition scale (`[B, T, R]`)."""
    x_f32 = x_normed.to(_pkg.torch.float32)
    rw_f32 = router_weights.to(device=x_f32.device, dtype=_pkg.torch.float32)
    r_slots = int(rw_f32.shape[0])
    cand_logits = _pkg.F.linear(x_f32, rw_f32)
    bias_vec = (
        _pkg.torch.zeros((r_slots,), dtype=_pkg.torch.float32, device=x_f32.device)
        if router_biases is None
        else router_biases.to(device=x_f32.device, dtype=_pkg.torch.float32)
    )
    gate_mod = getattr(mlp_module, "gate", None) if mlp_module is not None else None
    score_fn = getattr(gate_mod, "score_fn", _pkg.torch.sigmoid) if gate_mod is not None else _pkg.torch.sigmoid
    cand_scores = score_fn(cand_logits)
    cand_ranked = cand_scores + bias_vec

    if active_slot_mask is not None:
        act_bool = (active_slot_mask.to(device=x_f32.device, dtype=_pkg.torch.float32) != 0.0)
        cand_scores = _pkg.torch.where(act_bool, cand_scores, _pkg.torch.zeros_like(cand_scores))
        cand_ranked = _pkg.torch.where(act_bool, cand_ranked, _pkg.torch.full_like(cand_ranked, float("-inf")))

    if gate_mod is not None and hasattr(gate_mod, "weight") and hasattr(gate_mod, "top_k"):
        base_logits = _pkg.F.linear(x_f32, gate_mod.weight.to(device=x_f32.device, dtype=_pkg.torch.float32))
        base_scores = score_fn(base_logits)
        base_n = int(base_scores.shape[-1])
        corr = getattr(gate_mod, "e_score_correction_bias", 0.0)
        if isinstance(corr, _pkg.torch.Tensor):
            corr = corr.to(device=x_f32.device, dtype=_pkg.torch.float32)
        base_ranked = base_scores + corr

        joint_scores = _pkg.torch.cat([base_scores, cand_scores], dim=-1)
        joint_ranked = _pkg.torch.cat([base_ranked, cand_ranked], dim=-1)
        k = min(int(gate_mod.top_k), int(joint_ranked.shape[-1]))
        if k <= 0:
            return _pkg.torch.zeros_like(cand_scores)
        topk_idx = _pkg.torch.topk(joint_ranked, k, dim=-1, sorted=True).indices
        topk_raw = joint_scores.gather(-1, topk_idx)
        scale = float(getattr(gate_mod, "routed_scaling_factor", 1.0))
        topk_norm = (topk_raw / (topk_raw.sum(dim=-1, keepdim=True) + 1e-20)) * scale
        joint_out = _pkg.torch.zeros_like(joint_scores)
        joint_out.scatter_(-1, topk_idx, topk_norm)
        return joint_out[..., base_n:]

    out_unrouted = _pkg.torch.sigmoid(cand_logits + bias_vec)
    if active_slot_mask is not None:
        act_f = (active_slot_mask.to(device=x_f32.device, dtype=_pkg.torch.float32) != 0.0).to(_pkg.torch.float32)
        out_unrouted = out_unrouted * act_f
    return out_unrouted


def _opt_tensor_equal(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None or a.shape != b.shape:
        return False
    a_cmp = a if a.device == b.device else a.detach().cpu()
    b_cmp = b if a.device == b.device else b.detach().cpu()
    return bool(_pkg.torch.equal(a_cmp, b_cmp))


def _sidecar_zener_swiglu_raw(
    x_normed: torch.Tensor,
    w_gate_buf: torch.Tensor,
    w_up_buf: torch.Tensor,
    w_down_buf: torch.Tensor,
    slot_scale_1d: torch.Tensor,
    sconv_gain_1d: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    x_f = x_normed.float()
    gate = _pkg.F.linear(x_f, w_gate_buf)
    up = _pkg.F.linear(x_f, w_up_buf)
    gated = (
        (_pkg.torch.tanh(gate / gate_cap) * gate_cap)
        * _pkg.torch.sigmoid(gate)
        * (_pkg.torch.tanh(up / up_cap) * up_cap)
    )
    gated = gated * slot_scale_1d
    return _pkg.F.linear(gated, w_down_buf) * sconv_gain_1d


@dataclass(frozen=True, slots=True)
class SoftcappedSwiGLUSidecar:
    """Additive `SoftcappedSwiGLU(gate_cap=4.0, up_cap=25.0)` slot bundle mounted at a single `visit_step`."""

    visit_step: int
    w_gate: torch.Tensor
    w_up: torch.Tensor
    w_down: torch.Tensor
    gate_cap: float = 4.0
    up_cap: float = 25.0
    pass_scale: tuple[float, float, float] = DEFAULT_PASS_SCALE
    slot_pass_scales: torch.Tensor | None = None  # materialized unconditionally to [3, span] in __post_init__
    router_weights: torch.Tensor | None = None    # [span, d_model]
    router_biases: torch.Tensor | None = None     # [span]
    router_slot_mask: torch.Tensor | None = None  # [span] (1.0 when router-gated, 0.0 when unrouted)
    post_conv_calibrated: bool = False
    slot_calib_mask: torch.Tensor | None = None   # [span] (1.0 when needing sconv gain, 0.0 when post-conv calibrated)
    active_passes: tuple[bool, bool, bool] = (True, True, True)

    def __post_init__(self) -> None:
        width = int(self.w_gate.shape[0])
        dev = self.w_gate.device
        if self.slot_pass_scales is None:
            ps_tuple = _pkg._parse_pass_scale(self.pass_scale, f"visit_{self.visit_step}")
            mat_scales = (
                _pkg.torch.tensor(ps_tuple, dtype=_pkg.torch.float32, device=dev)
                .unsqueeze(1)
                .expand(3, width)
                .clone()
            )
        else:
            mat_scales = self.slot_pass_scales.to(device=dev, dtype=_pkg.torch.float32).contiguous()
            if tuple(mat_scales.shape) != (3, width):
                raise ValueError(
                    f"slot_pass_scales shape {tuple(mat_scales.shape)} != (3, {width})"
                )
        object.__setattr__(self, "slot_pass_scales", mat_scales)
        sm_cpu = mat_scales.detach().to(device="cpu", dtype=_pkg.torch.float32)
        act = (
            bool((sm_cpu[0] != 0.0).any().item()),
            bool((sm_cpu[1] != 0.0).any().item()),
            bool((sm_cpu[2] != 0.0).any().item()),
        )
        object.__setattr__(self, "active_passes", act)

    def apply(
        self,
        post_conv_hidden: torch.Tensor,
        *,
        pre_mlp_input: torch.Tensor | None = None,
        pass_idx: int = 0,
        mlp_module: nn.Module | None = None,
        sconv_cursor_gain: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p_clamped = min(max(int(pass_idx), 0), 2)
        if not self.active_passes[p_clamped]:
            return post_conv_hidden

        src = pre_mlp_input if pre_mlp_input is not None else post_conv_hidden
        x = src.float()
        dev = x.device

        wg = self.w_gate if (self.w_gate.device == dev and self.w_gate.dtype == _pkg.torch.float32) else self.w_gate.to(device=dev, dtype=_pkg.torch.float32)
        wu = self.w_up if (self.w_up.device == dev and self.w_up.dtype == _pkg.torch.float32) else self.w_up.to(device=dev, dtype=_pkg.torch.float32)
        wd = self.w_down if (self.w_down.device == dev and self.w_down.dtype == _pkg.torch.float32) else self.w_down.to(device=dev, dtype=_pkg.torch.float32)

        gate = _pkg.F.linear(x, wg)
        up = _pkg.F.linear(x, wu)
        gated = _pkg.softcapped_gate_zener(gate, self.gate_cap) * (_pkg.torch.tanh(up / self.up_cap) * self.up_cap)

        assert self.slot_pass_scales is not None
        sm_dev = self.slot_pass_scales[p_clamped].to(device=dev, dtype=_pkg.torch.float32)
        gated = gated * sm_dev

        if self.router_weights is not None:
            r_mask_dev = (
                self.router_slot_mask.to(device=dev, dtype=_pkg.torch.float32)
                if self.router_slot_mask is not None
                else None
            )
            eff_act_mask: torch.Tensor | None = sm_dev
            if r_mask_dev is not None:
                eff_act_mask = r_mask_dev if eff_act_mask is None else (eff_act_mask * r_mask_dev)
            r_scale = _pkg.compute_router_scale_batch(
                x,
                mlp_module,
                self.router_weights,
                self.router_biases,
                active_slot_mask=eff_act_mask,
            )
            if r_mask_dev is not None:
                r_scale = _pkg.torch.where(r_mask_dev > 0.5, r_scale, _pkg.torch.ones_like(r_scale))
            gated = gated * r_scale

        if sconv_cursor_gain is not None:
            gain_dev = sconv_cursor_gain.to(device=dev, dtype=_pkg.torch.float32)
            if self.slot_calib_mask is not None:
                cm = self.slot_calib_mask.to(device=dev, dtype=_pkg.torch.float32)
                gated_uncal = gated * cm
                gated_cal = gated * (1.0 - cm)
                delta = _pkg.F.linear(gated_uncal, wd) * gain_dev + _pkg.F.linear(gated_cal, wd)
            elif not self.post_conv_calibrated:
                delta = _pkg.F.linear(gated, wd) * gain_dev
            else:
                delta = _pkg.F.linear(gated, wd)
        else:
            delta = _pkg.F.linear(gated, wd)

        return (post_conv_hidden.float() + delta).to(dtype=post_conv_hidden.dtype)


def sidecars_share_identical_pack(
    first_sc: SoftcappedSwiGLUSidecar,
    sc: SoftcappedSwiGLUSidecar,
) -> bool:
    """Return `True` iff `sc` shares identical weights, `[3, span]` `slot_pass_scales`, router
    parameters, and `ShortConv` calibration flags with `first_sc` across loop passes."""
    assert first_sc.slot_pass_scales is not None and sc.slot_pass_scales is not None
    return (
        first_sc.gate_cap == sc.gate_cap
        and first_sc.up_cap == sc.up_cap
        and sc.post_conv_calibrated == first_sc.post_conv_calibrated
        and _pkg._opt_tensor_equal(sc.w_gate, first_sc.w_gate)
        and _pkg._opt_tensor_equal(sc.w_up, first_sc.w_up)
        and _pkg._opt_tensor_equal(sc.w_down, first_sc.w_down)
        and _pkg._opt_tensor_equal(sc.slot_pass_scales, first_sc.slot_pass_scales)
        and _pkg._opt_tensor_equal(sc.slot_calib_mask, first_sc.slot_calib_mask)
        and _pkg._opt_tensor_equal(sc.router_weights, first_sc.router_weights)
        and _pkg._opt_tensor_equal(sc.router_biases, first_sc.router_biases)
        and _pkg._opt_tensor_equal(sc.router_slot_mask, first_sc.router_slot_mask)
    )
