"""Post-`post_mlp_convolution` `VisitStepSidecarBank` (`0..47`), zero-graph-break `SidecarMoEWrapper`
(`0-D` `pass_scale_buf[pass_idx]`), `SoftcappedSwiGLU(4.0, 25.0)` Zener diodes (`[-0.270, +4.0]`),
`(1 + w_conv[:, 3]) / sqrt(5)` `ShortConv` cursor precompensation, and reversible untied `vocab_patches`
(`ADR-01`, `ADR-03`, `ADR-10`)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from worker_common.banks import (
    INKLING_2_MINI_3PASS,
    LoopSiteKey,
    RecurrentLoopTopology,
    canonical_manifest_bank,
    cartridge_family,
    coord_to_visit_step,
    normalize_bank_key,
    parse_canonical_site_key,
    visit_step_to_coord,
)

from .attention_kernels import _get_compiled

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
        e_t = embed_row.double() if isinstance(embed_row, torch.Tensor) else torch.tensor(embed_row, dtype=torch.float64)
        if e_t.shape != (d_model,):
            raise ValueError(f"embed_row shape {tuple(e_t.shape)} != ({d_model},)")
        e_norm = float(torch.linalg.vector_norm(e_t).item())
        if not math.isfinite(e_norm) or e_norm <= eps:
            raise ValueError("embed_row must have finite, nonzero L2 norm")
        e_out = (e_t * (math.sqrt(float(d_model)) / e_norm)).to(torch.float32)
    if unembed_row is not None:
        u_t = unembed_row.double() if isinstance(unembed_row, torch.Tensor) else torch.tensor(unembed_row, dtype=torch.float64)
        if u_t.shape != (d_model,):
            raise ValueError(f"unembed_row shape {tuple(u_t.shape)} != ({d_model},)")
        u_norm = float(torch.linalg.vector_norm(u_t).item())
        if not math.isfinite(u_norm) or u_norm <= eps:
            raise ValueError("unembed_row must have finite, nonzero L2 norm")
        u_out = (u_t / u_norm).to(torch.float32)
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
    if not isinstance(w_raw, torch.Tensor) or w_raw.ndim < 2:
        return None
    dev = w_raw.device if device is None else torch.device(device)
    w_f32 = w_raw.detach().to(device=dev, dtype=torch.float32)
    k_sz = int(w_f32.shape[-1])
    if k_sz <= 0:
        return None
    w_cursor = w_f32.reshape(int(w_f32.shape[0]), k_sz)[:, -1]
    return (1.0 + w_cursor) / math.sqrt(float(k_sz + 1))


def precompensate_w_down_for_shortconv(
    w_down: torch.Tensor,
    post_mlp_conv_mod: Any,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Divide `[d_model, span]` `w_down` coordinate-wise by `(1 + w_conv[:, 3]) / sqrt(5)` for static MoE parity."""
    gain = compute_shortconv_cursor_gain(post_mlp_conv_mod, device=w_down.device)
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
    return (torch.tanh(g_f / gate_cap) * gate_cap) * torch.sigmoid(g_f)


def compute_router_scale_batch(
    x_normed: torch.Tensor,
    mlp_module: nn.Module | None,
    router_weights: torch.Tensor,
    router_biases: torch.Tensor | None,
    *,
    active_slot_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute joint `128 + R` (`E + R`) post-sigmoid `Inkling2LoopTopKRouter` top-k competition scale (`[B, T, R]`)."""
    x_f32 = x_normed.to(torch.float32)
    rw_f32 = router_weights.to(device=x_f32.device, dtype=torch.float32)
    r_slots = int(rw_f32.shape[0])
    cand_logits = F.linear(x_f32, rw_f32)
    bias_vec = (
        torch.zeros((r_slots,), dtype=torch.float32, device=x_f32.device)
        if router_biases is None
        else router_biases.to(device=x_f32.device, dtype=torch.float32)
    )
    gate_mod = getattr(mlp_module, "gate", None) if mlp_module is not None else None
    score_fn = getattr(gate_mod, "score_fn", torch.sigmoid) if gate_mod is not None else torch.sigmoid
    cand_scores = score_fn(cand_logits)
    cand_ranked = cand_scores + bias_vec

    if active_slot_mask is not None:
        act_bool = (active_slot_mask.to(device=x_f32.device, dtype=torch.float32) != 0.0)
        cand_scores = torch.where(act_bool, cand_scores, torch.zeros_like(cand_scores))
        cand_ranked = torch.where(act_bool, cand_ranked, torch.full_like(cand_ranked, float("-inf")))

    if gate_mod is not None and hasattr(gate_mod, "weight") and hasattr(gate_mod, "top_k"):
        base_logits = F.linear(x_f32, gate_mod.weight.to(device=x_f32.device, dtype=torch.float32))
        base_scores = score_fn(base_logits)
        base_n = int(base_scores.shape[-1])
        corr = getattr(gate_mod, "e_score_correction_bias", 0.0)
        if isinstance(corr, torch.Tensor):
            corr = corr.to(device=x_f32.device, dtype=torch.float32)
        base_ranked = base_scores + corr

        joint_scores = torch.cat([base_scores, cand_scores], dim=-1)
        joint_ranked = torch.cat([base_ranked, cand_ranked], dim=-1)
        k = min(int(gate_mod.top_k), int(joint_ranked.shape[-1]))
        if k <= 0:
            return torch.zeros_like(cand_scores)
        topk_idx = torch.topk(joint_ranked, k, dim=-1, sorted=False).indices
        topk_raw = joint_scores.gather(-1, topk_idx)
        scale = float(getattr(gate_mod, "routed_scaling_factor", 1.0))
        topk_norm = (topk_raw / (topk_raw.sum(dim=-1, keepdim=True) + 1e-20)) * scale
        joint_out = torch.zeros_like(joint_scores)
        joint_out.scatter_(-1, topk_idx, topk_norm)
        return joint_out[..., base_n:]

    out_unrouted = torch.sigmoid(cand_logits + bias_vec)
    if active_slot_mask is not None:
        act_f = (active_slot_mask.to(device=x_f32.device, dtype=torch.float32) != 0.0).to(torch.float32)
        out_unrouted = out_unrouted * act_f
    return out_unrouted


def _sidecar_zener_swiglu_raw(
    x_normed: torch.Tensor,
    w_gate_buf: torch.Tensor,
    w_up_buf: torch.Tensor,
    w_down_buf: torch.Tensor,
    pass_scale_0d: torch.Tensor,
    slot_mask_1d: torch.Tensor,
    sconv_gain_1d: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    x_f = x_normed.float()
    gate = F.linear(x_f, w_gate_buf)
    up = F.linear(x_f, w_up_buf)
    gated = (
        (torch.tanh(gate / gate_cap) * gate_cap)
        * torch.sigmoid(gate)
        * (torch.tanh(up / up_cap) * up_cap)
    )
    gated = gated * slot_mask_1d * pass_scale_0d
    return F.linear(gated, w_down_buf) * sconv_gain_1d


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
    slot_pass_scales: torch.Tensor | None = None  # [3, span]
    router_weights: torch.Tensor | None = None    # [span, d_model]
    router_biases: torch.Tensor | None = None     # [span]
    router_slot_mask: torch.Tensor | None = None  # [span] (1.0 when router-gated, 0.0 when unrouted)
    post_conv_calibrated: bool = False
    slot_calib_mask: torch.Tensor | None = None   # [span] (1.0 when needing sconv gain, 0.0 when post-conv calibrated)
    active_passes: tuple[bool, bool, bool] = (True, True, True)

    def __post_init__(self) -> None:
        if self.slot_pass_scales is not None:
            sm_cpu = self.slot_pass_scales.detach().to(device="cpu", dtype=torch.float32)
            act = (
                bool((sm_cpu[0] != 0.0).any().item()),
                bool((sm_cpu[1] != 0.0).any().item()),
                bool((sm_cpu[2] != 0.0).any().item()),
            )
        else:
            act = (
                float(self.pass_scale[0]) != 0.0,
                float(self.pass_scale[1]) != 0.0,
                float(self.pass_scale[2]) != 0.0,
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

        wg = self.w_gate if (self.w_gate.device == dev and self.w_gate.dtype == torch.float32) else self.w_gate.to(device=dev, dtype=torch.float32)
        wu = self.w_up if (self.w_up.device == dev and self.w_up.dtype == torch.float32) else self.w_up.to(device=dev, dtype=torch.float32)
        wd = self.w_down if (self.w_down.device == dev and self.w_down.dtype == torch.float32) else self.w_down.to(device=dev, dtype=torch.float32)

        gate = F.linear(x, wg)
        up = F.linear(x, wu)
        gated = softcapped_gate_zener(gate, self.gate_cap) * (torch.tanh(up / self.up_cap) * self.up_cap)

        sm_dev: torch.Tensor | None = None
        if self.slot_pass_scales is not None:
            sm_dev = self.slot_pass_scales[p_clamped].to(device=dev, dtype=torch.float32)
            gated = gated * sm_dev
        else:
            p_mult = float(self.pass_scale[p_clamped])
            if p_mult == 0.0:
                return post_conv_hidden
            if p_mult != 1.0:
                gated = gated * p_mult

        if self.router_weights is not None:
            r_mask_dev = (
                self.router_slot_mask.to(device=dev, dtype=torch.float32)
                if self.router_slot_mask is not None
                else None
            )
            eff_act_mask: torch.Tensor | None = sm_dev
            if r_mask_dev is not None:
                eff_act_mask = r_mask_dev if eff_act_mask is None else (eff_act_mask * r_mask_dev)
            r_scale = compute_router_scale_batch(
                x,
                mlp_module,
                self.router_weights,
                self.router_biases,
                active_slot_mask=eff_act_mask,
            )
            if r_mask_dev is not None:
                r_scale = torch.where(r_mask_dev > 0.5, r_scale, torch.ones_like(r_scale))
            gated = gated * r_scale

        if sconv_cursor_gain is not None:
            gain_dev = sconv_cursor_gain.to(device=dev, dtype=torch.float32)
            if self.slot_calib_mask is not None:
                cm = self.slot_calib_mask.to(device=dev, dtype=torch.float32)
                gated_uncal = gated * cm
                gated_cal = gated * (1.0 - cm)
                delta = F.linear(gated_uncal, wd) * gain_dev + F.linear(gated_cal, wd)
            elif not self.post_conv_calibrated:
                delta = F.linear(gated, wd) * gain_dev
            else:
                delta = F.linear(gated, wd)
        else:
            delta = F.linear(gated, wd)

        return (post_conv_hidden.float() + delta).to(dtype=post_conv_hidden.dtype)


@dataclass(frozen=True, slots=True)
class _BankLayerTensorPack:
    w_gate: torch.Tensor             # [R, d_model]
    w_up: torch.Tensor               # [R, d_model]
    w_down: torch.Tensor             # [d_model, R]
    pass_scale: torch.Tensor         # [3]
    slot_pass_mask: torch.Tensor     # [3, R]
    post_conv_calibrated: bool
    slot_calib_mask: torch.Tensor    # [R]
    mixed_calib: bool
    has_router: bool
    router_weights: torch.Tensor     # [R, d_model]
    router_biases: torch.Tensor      # [R]
    router_slot_mask: torch.Tensor   # [R]
    active_passes: tuple[bool, bool, bool]


class SidecarMoEWrapper(nn.Module):
    """Zero-graph-break `nn.Module` holding fixed-shape GPU buffers and slicing `0-D` `pass_scale_buf[pass_idx]`
    outside `torch.compile` (`< 0.02 ms` `.copy_()` bank swaps, `0` Dynamo recompilations across passes/banks)."""

    def __init__(
        self,
        d_model: int,
        max_slots: int,
        *,
        base_mlp: nn.Module | None = None,
        post_mlp_conv: nn.Module | None = None,
        gate_cap: float = 4.0,
        up_cap: float = 25.0,
        device: torch.device | str = "cpu",
        use_compile: bool = True,
    ) -> None:
        super().__init__()
        if d_model < 1 or max_slots < 1:
            raise ValueError("d_model and max_slots must be >= 1")
        dev = torch.device(device)
        self.d_model = int(d_model)
        self.max_slots = int(max_slots)
        self.base_mlp = base_mlp
        self.gate_cap = float(gate_cap)
        self.up_cap = float(up_cap)
        self.use_compile = bool(use_compile)

        self.register_buffer("w_gate_buf", torch.zeros((self.max_slots, self.d_model), dtype=torch.float32, device=dev), persistent=False)
        self.register_buffer("w_up_buf", torch.zeros((self.max_slots, self.d_model), dtype=torch.float32, device=dev), persistent=False)
        self.register_buffer("w_down_buf", torch.zeros((self.d_model, self.max_slots), dtype=torch.float32, device=dev), persistent=False)
        self.register_buffer("pass_scale_buf", torch.zeros((3,), dtype=torch.float32, device=dev), persistent=False)
        self.register_buffer("slot_pass_mask_buf", torch.zeros((3, self.max_slots), dtype=torch.float32, device=dev), persistent=False)
        self.register_buffer("slot_calib_mask_buf", torch.ones((self.max_slots,), dtype=torch.float32, device=dev), persistent=False)
        self.register_buffer("router_w_buf", torch.zeros((self.max_slots, self.d_model), dtype=torch.float32, device=dev), persistent=False)
        self.register_buffer("router_b_buf", torch.zeros((self.max_slots,), dtype=torch.float32, device=dev), persistent=False)
        self.register_buffer("router_slot_mask_buf", torch.zeros((self.max_slots,), dtype=torch.float32, device=dev), persistent=False)

        raw_gain = compute_shortconv_cursor_gain(post_mlp_conv, device=dev)
        init_gain = raw_gain if raw_gain is not None else torch.ones((self.d_model,), dtype=torch.float32, device=dev)
        inv_gain = 1.0 / torch.where(init_gain.abs() < 1e-6, torch.ones_like(init_gain), init_gain)
        self.register_buffer("_raw_sconv_gain", init_gain, persistent=False)
        self.register_buffer("_inv_sconv_gain", inv_gain, persistent=False)
        self.register_buffer("_ones_gain_buf", torch.ones((self.d_model,), dtype=torch.float32, device=dev), persistent=False)
        self.register_buffer("sconv_gain_buf", init_gain.clone(), persistent=False)
        self.register_buffer("pre_conv_gain_buf", torch.ones((self.d_model,), dtype=torch.float32, device=dev), persistent=False)
        self._ones_gain = self._ones_gain_buf

        self._bank_packs: dict[str, _BankLayerTensorPack] = {}
        self._active_bank: str = "Base"
        self._active_has_router: bool = False
        self._active_mixed_calib: bool = False
        self._active_passes: tuple[bool, bool, bool] = (True, True, True)

    @property
    def active_bank(self) -> str:
        return self._active_bank

    @property
    def available_banks(self) -> list[str]:
        return sorted(k for k in self._bank_packs if k != "Base")

    def is_pass_active(self, pass_idx: int) -> bool:
        if self._active_bank == "Base":
            return False
        return self._active_passes[min(max(int(pass_idx), 0), 2)]

    def register_bank_slots(
        self,
        bank_key: str,
        *,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        pass_scale: Sequence[float] | tuple[float, float, float] = DEFAULT_PASS_SCALE,
        slot_pass_mask: torch.Tensor | None = None,
        post_conv_calibrated: bool = False,
        slot_calib_mask: torch.Tensor | None = None,
        router_weights: torch.Tensor | None = None,
        router_biases: torch.Tensor | None = None,
        router_slot_mask: torch.Tensor | None = None,
    ) -> None:
        """Pre-pack `[span, d_model]` weights (and optional `router_weights`) into `[max_slots, d_model]` staging buffers."""
        canon = "Base" if bank_key == "Base" else canonical_manifest_bank(bank_key)
        if canon == "Base":
            raise ValueError("Dynamic SidecarMoEWrapper bank cannot be 'Base'")
        span = int(w_gate.shape[0])
        if span < 1 or span > self.max_slots:
            raise ValueError(f"slot span {span} out of 1..{self.max_slots}")
        if tuple(w_gate.shape) != (span, self.d_model) or tuple(w_up.shape) != (span, self.d_model):
            raise ValueError("w_gate and w_up must have shape [span, d_model]")
        if tuple(w_down.shape) != (self.d_model, span):
            raise ValueError("w_down must have shape [d_model, span]")
        if len(pass_scale) != 3 or any(not math.isfinite(float(v)) or float(v) < 0.0 for v in pass_scale):
            raise ValueError(f"Invalid pass_scale {pass_scale!r}")

        dev = self.w_gate_buf.device
        wg_pad = torch.zeros((self.max_slots, self.d_model), dtype=torch.float32, device=dev)
        wu_pad = torch.zeros((self.max_slots, self.d_model), dtype=torch.float32, device=dev)
        wd_pad = torch.zeros((self.d_model, self.max_slots), dtype=torch.float32, device=dev)
        wg_pad[:span].copy_(w_gate.to(device=dev, dtype=torch.float32))
        wu_pad[:span].copy_(w_up.to(device=dev, dtype=torch.float32))
        wd_pad[:, :span].copy_(w_down.to(device=dev, dtype=torch.float32))

        ps_list = [float(v) for v in pass_scale]
        ps_t = torch.tensor(ps_list, dtype=torch.float32, device=dev)
        sm_pad = torch.zeros((3, self.max_slots), dtype=torch.float32, device=dev)
        if slot_pass_mask is not None:
            sm_pad[:, :span].copy_(slot_pass_mask.to(device=dev, dtype=torch.float32))
        else:
            sm_pad[:, :span] = 1.0

        sm_cpu = sm_pad[:, :span].detach().to(device="cpu", dtype=torch.float32)
        act_passes = (
            ps_list[0] != 0.0 and bool((sm_cpu[0] != 0.0).any().item()),
            ps_list[1] != 0.0 and bool((sm_cpu[1] != 0.0).any().item()),
            ps_list[2] != 0.0 and bool((sm_cpu[2] != 0.0).any().item()),
        )

        cm_pad = torch.zeros((self.max_slots,), dtype=torch.float32, device=dev)
        if slot_calib_mask is not None:
            cm_sub = slot_calib_mask.to(device=dev, dtype=torch.float32)
            cm_pad[:span].copy_(cm_sub)
            cm_vals = set(float(v) for v in cm_sub.detach().cpu().tolist())
            mixed_calib = len(cm_vals) > 1
            eff_post_cal = (cm_vals == {0.0})
        else:
            eff_post_cal = bool(post_conv_calibrated)
            cm_pad[:span] = 0.0 if eff_post_cal else 1.0
            mixed_calib = False

        rw_pad = torch.zeros((self.max_slots, self.d_model), dtype=torch.float32, device=dev)
        rb_pad = torch.zeros((self.max_slots,), dtype=torch.float32, device=dev)
        rm_pad = torch.zeros((self.max_slots,), dtype=torch.float32, device=dev)
        has_router = router_weights is not None
        if router_weights is not None:
            if tuple(router_weights.shape) != (span, self.d_model):
                raise ValueError("router_weights must have shape [span, d_model]")
            rw_pad[:span].copy_(router_weights.to(device=dev, dtype=torch.float32))
            if router_biases is not None:
                rb_pad[:span].copy_(router_biases.to(device=dev, dtype=torch.float32))
            if router_slot_mask is not None:
                rm_sub = router_slot_mask.to(device=dev, dtype=torch.float32)
                rm_pad[:span].copy_(rm_sub)
                has_router = bool((rm_sub.detach().cpu() > 0.5).any().item())
            else:
                rm_pad[:span] = 1.0

        self._bank_packs[canon] = _BankLayerTensorPack(
            w_gate=wg_pad,
            w_up=wu_pad,
            w_down=wd_pad,
            pass_scale=ps_t,
            slot_pass_mask=sm_pad,
            post_conv_calibrated=eff_post_cal,
            slot_calib_mask=cm_pad,
            mixed_calib=mixed_calib,
            has_router=has_router,
            router_weights=rw_pad,
            router_biases=rb_pad,
            router_slot_mask=rm_pad,
            active_passes=act_passes,
        )

    @torch.no_grad()
    def swap_bank(self, bank: Any) -> str:
        """Hot-swap active weight buffers in `< 0.02 ms` via `.copy_()` without reallocating buffer storage."""
        norm_key = "Base" if bank is None else normalize_bank_key(bank)
        pack = None if norm_key == "Base" else self._bank_packs.get(norm_key)
        if pack is None:
            self.w_gate_buf.zero_()
            self.w_up_buf.zero_()
            self.w_down_buf.zero_()
            self.pass_scale_buf.zero_()
            self.slot_pass_mask_buf.zero_()
            self.slot_calib_mask_buf.zero_()
            self.router_w_buf.zero_()
            self.router_b_buf.zero_()
            self.router_slot_mask_buf.zero_()
            self._active_bank = "Base"
            self._active_has_router = False
            self._active_mixed_calib = False
            self._active_passes = (True, True, True)
            return "Base"
        self.w_gate_buf.copy_(pack.w_gate)
        self.w_up_buf.copy_(pack.w_up)
        self.w_down_buf.copy_(pack.w_down)
        self.pass_scale_buf.copy_(pack.pass_scale)
        self.slot_pass_mask_buf.copy_(pack.slot_pass_mask)
        self.slot_calib_mask_buf.copy_(pack.slot_calib_mask)
        if pack.has_router:
            self.router_w_buf.copy_(pack.router_weights)
            self.router_b_buf.copy_(pack.router_biases)
            self.router_slot_mask_buf.copy_(pack.router_slot_mask)
        else:
            self.router_slot_mask_buf.zero_()
        if pack.post_conv_calibrated:
            self.sconv_gain_buf.copy_(self._ones_gain_buf)
            self.pre_conv_gain_buf.copy_(self._inv_sconv_gain)
        else:
            self.sconv_gain_buf.copy_(self._raw_sconv_gain)
            self.pre_conv_gain_buf.copy_(self._ones_gain_buf)
        self._active_bank = norm_key
        self._active_has_router = pack.has_router
        self._active_mixed_calib = pack.mixed_calib
        self._active_passes = pack.active_passes
        return norm_key

    def forward_sidecar_delta(
        self,
        x_normed: torch.Tensor,
        pass_idx: int = 0,
        *,
        pre_conv: bool = False,
    ) -> torch.Tensor:
        """Slice `0-D` `pass_scale = self.pass_scale_buf[pass_idx]` outside `torch.compile` and evaluate delta.
        When `pre_conv=False` (default post-`post_mlp_convolution` hook), applies `sconv_gain` strictly once;
        when `pre_conv=True` (inside `SidecarMoEWrapper.forward` prior to `post_mlp_convolution`), omits
        `sconv_gain` on uncalibrated slots so downstream `post_mlp_convolution` applies it strictly once."""
        p_idx = min(max(int(pass_idx), 0), 2)
        pass_scale_0d = self.pass_scale_buf[p_idx]          # 0-D Tensor ()
        slot_mask_1d = self.slot_pass_mask_buf[p_idx]       # 1-D Tensor (R,)
        eff_gain_buf = self.pre_conv_gain_buf if pre_conv else self.sconv_gain_buf
        if not self._active_has_router and not self._active_mixed_calib:
            fn = _get_compiled(
                "sidecar_zener_swiglu",
                _sidecar_zener_swiglu_raw,
                x_normed.device,
                enabled=self.use_compile,
            )
            return fn(
                x_normed,
                self.w_gate_buf,
                self.w_up_buf,
                self.w_down_buf,
                pass_scale_0d,
                slot_mask_1d,
                eff_gain_buf,
                self.gate_cap,
                self.up_cap,
            )

        if self._active_bank != "Base" and not self._active_passes[p_idx]:
            return torch.zeros_like(x_normed, dtype=torch.float32)

        x_f = x_normed.float()
        gate = F.linear(x_f, self.w_gate_buf)
        up = F.linear(x_f, self.w_up_buf)
        gated = softcapped_gate_zener(gate, self.gate_cap) * (torch.tanh(up / self.up_cap) * self.up_cap)
        eff_slot_mult = slot_mask_1d * pass_scale_0d
        gated = gated * eff_slot_mult

        if self._active_has_router:
            r_act = (eff_slot_mult != 0.0).to(torch.float32) * self.router_slot_mask_buf
            r_scale = compute_router_scale_batch(
                x_f,
                self.base_mlp,
                self.router_w_buf,
                self.router_b_buf,
                active_slot_mask=r_act,
            )
            r_scale = torch.where(self.router_slot_mask_buf > 0.5, r_scale, torch.ones_like(r_scale))
            gated = gated * r_scale

        if self._active_mixed_calib:
            cm = self.slot_calib_mask_buf
            if pre_conv:
                return (
                    F.linear(gated * cm, self.w_down_buf)
                    + F.linear(gated * (1.0 - cm), self.w_down_buf) * self._inv_sconv_gain
                )
            return (
                F.linear(gated * cm, self.w_down_buf) * self._raw_sconv_gain
                + F.linear(gated * (1.0 - cm), self.w_down_buf)
            )
        return F.linear(gated, self.w_down_buf) * eff_gain_buf

    def forward(self, hidden_states: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        if self.base_mlp is None:
            return self.forward_sidecar_delta(hidden_states, pass_idx=pass_idx, pre_conv=False).to(hidden_states.dtype)
        delta = self.forward_sidecar_delta(hidden_states, pass_idx=pass_idx, pre_conv=True)
        base_out = self.base_mlp(hidden_states)
        return (base_out.float() + delta).to(base_out.dtype)


def _check_finite_vec(vals: Any, expected_len: int, label: str) -> tuple[float, ...]:
    if not isinstance(vals, (list, tuple)) or len(vals) != expected_len:
        raise ValueError(f"Expected length-{expected_len} vector for {label}")
    out: list[float] = []
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"Nonfinite or invalid float in {label}")
        out.append(float(v))
    return tuple(out)


def _parse_pass_scale(raw_ps: Any, site_key: str) -> tuple[float, float, float]:
    if raw_ps is None:
        return DEFAULT_PASS_SCALE
    if not isinstance(raw_ps, (list, tuple)) or len(raw_ps) != 3:
        raise ValueError(f"Invalid pass_scale {raw_ps!r} at site {site_key!r}: expected [f32; 3]")
    vals: list[float] = []
    for v in raw_ps:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or float(v) < 0.0:
            raise ValueError(f"Invalid pass_scale multiplier {v!r} at site {site_key!r}: must be finite and >= 0")
        vals.append(float(v))
    return (vals[0], vals[1], vals[2])


class VisitStepSidecarBank:
    """`48`-step sidecar table + non-mutating dynamic `vocab_patches` overlay (`0.0` `conv_states[3]` bleed,
    `max|W - W_0| == 0.0`, `ADR-10`)."""

    def __init__(
        self,
        *,
        topology: RecurrentLoopTopology = INKLING_2_MINI_3PASS,
        gate_cap: float = 4.0,
        up_cap: float = 25.0,
    ) -> None:
        self.topology = topology
        self.gate_cap = float(gate_cap)
        self.up_cap = float(up_cap)
        self._by_bank: dict[str, dict[int, SoftcappedSwiGLUSidecar]] = {}
        self._has_role_banks: bool = False
        self._permanent_static: dict[int, SoftcappedSwiGLUSidecar] = {}
        self._vocab_patches: list[VocabChannelPatch] = []
        self._embed_lut: torch.Tensor | None = None
        self._embed_patch_matrix: torch.Tensor | None = None
        self._unembed_patch_ids: torch.Tensor | None = None
        self._unembed_patch_matrix: torch.Tensor | None = None
        self._bound_embed_mod: nn.Module | None = None
        self._bound_lm_head: nn.Module | None = None
        self._layer_mlp_mods: dict[int, nn.Module] = {}
        self._layer_sconv_gains: dict[int, torch.Tensor] = {}

    @property
    def available_banks(self) -> list[str]:
        return sorted(k for k in self._by_bank if k != "Base")

    @property
    def vocab_patches(self) -> tuple[VocabChannelPatch, ...]:
        return tuple(self._vocab_patches)

    @property
    def has_embed_overlay(self) -> bool:
        return self._embed_lut is not None and self._embed_patch_matrix is not None

    @property
    def has_unembed_overlay(self) -> bool:
        return self._unembed_patch_ids is not None and self._unembed_patch_matrix is not None

    @property
    def embed_overlay_fn(self) -> Any:
        return self.apply_embed_overlay if self.has_embed_overlay else None

    @property
    def unembed_overlay_fn(self) -> Any:
        return self.apply_unembed_overlay if self.has_unembed_overlay else None

    @property
    def is_mounted(self) -> bool:
        return bool(self._by_bank or self._permanent_static or self._vocab_patches)

    def resolve_bank_key(self, bank: Any) -> str:
        if bank is None:
            return "Base"
        key = normalize_bank_key(bank)
        if key == "Base" or not self.is_mounted:
            return "Base"
        if key in self._by_bank:
            return key
        if key.startswith("ExoRole:"):
            if self._has_role_banks:
                avail_roles = sorted(k for k in self._by_bank if k.startswith("ExoRole:"))
                raise ValueError(
                    f"Requested role bank {key!r} is missing from role-bearing cartridge manifest "
                    f"(available roles: {avail_roles})"
                )
            return "Base"
        if key == "OrientTrunk" or key.startswith("ModePayload:"):
            return key
        return "Base"

    def has_active_sidecar(self, bank: Any) -> bool:
        if self._permanent_static:
            return True
        resolved = self.resolve_bank_key(bank)
        return resolved != "Base" and bool(self._by_bank.get(resolved))

    def banks_have_identical_weights(self, bank_a: Any, bank_b: Any) -> bool:
        """Return `True` when `bank_a` and `bank_b` resolve to identical per-visit sidecar weights (or both empty)."""
        ra = self.resolve_bank_key(bank_a)
        rb = self.resolve_bank_key(bank_b)
        if ra == rb:
            return True
        map_a = {} if ra == "Base" else self._by_bank.get(ra, {})
        map_b = {} if rb == "Base" else self._by_bank.get(rb, {})
        if not map_a and not map_b:
            return True
        if set(map_a.keys()) != set(map_b.keys()):
            return False

        def _opt_eq(ta: torch.Tensor | None, tb: torch.Tensor | None) -> bool:
            if ta is None and tb is None:
                return True
            if ta is None or tb is None or ta.shape != tb.shape:
                return False
            return bool(torch.equal(ta.detach().cpu(), tb.detach().cpu()))

        for vs, sca in map_a.items():
            scb = map_b[vs]
            if (
                sca.gate_cap != scb.gate_cap
                or sca.up_cap != scb.up_cap
                or sca.pass_scale != scb.pass_scale
                or sca.post_conv_calibrated != scb.post_conv_calibrated
                or not _opt_eq(sca.w_gate, scb.w_gate)
                or not _opt_eq(sca.w_up, scb.w_up)
                or not _opt_eq(sca.w_down, scb.w_down)
                or not _opt_eq(sca.slot_pass_scales, scb.slot_pass_scales)
                or not _opt_eq(sca.router_weights, scb.router_weights)
                or not _opt_eq(sca.router_biases, scb.router_biases)
                or not _opt_eq(sca.router_slot_mask, scb.router_slot_mask)
                or not _opt_eq(sca.slot_calib_mask, scb.slot_calib_mask)
            ):
                return False
        return True

    def apply_embed_overlay(self, input_ids: torch.Tensor, raw_embeds: torch.Tensor) -> torch.Tensor:
        """Apply non-mutating `vocab_patches` `embed_row` overrides *before* `embed_norm` (`0` host syncs)."""
        lut = self._embed_lut
        mat = self._embed_patch_matrix
        if lut is None or mat is None:
            return raw_embeds
        if lut.device != input_ids.device:
            lut = lut.to(device=input_ids.device)
            self._embed_lut = lut
        if mat.device != raw_embeds.device or mat.dtype != raw_embeds.dtype:
            mat = mat.to(device=raw_embeds.device, dtype=raw_embeds.dtype)
            self._embed_patch_matrix = mat
        lut_len = int(lut.shape[0])
        in_range = (input_ids >= 0) & (input_ids < lut_len)
        safe_tids = input_ids.clamp(0, max(0, lut_len - 1))
        row_idx = lut[safe_tids]
        hit_mask = in_range & (row_idx >= 0)
        safe_rows = row_idx.clamp_min(0).long()
        patched = mat[safe_rows]
        return torch.where(hit_mask.unsqueeze(-1), patched, raw_embeds)

    def apply_unembed_overlay(self, normed_hidden: torch.Tensor, raw_logits: torch.Tensor) -> torch.Tensor:
        """Apply non-mutating `vocab_patches` `unembed_row` overrides *after* `lm_head` and *before* `30*tanh`."""
        pids = self._unembed_patch_ids
        mat = self._unembed_patch_matrix
        if pids is None or mat is None:
            return raw_logits
        if pids.device != raw_logits.device:
            pids = pids.to(device=raw_logits.device)
            self._unembed_patch_ids = pids
        if mat.device != normed_hidden.device or mat.dtype != normed_hidden.dtype:
            mat = mat.to(device=normed_hidden.device, dtype=normed_hidden.dtype)
            self._unembed_patch_matrix = mat
        patched_cols = F.linear(normed_hidden, mat).to(dtype=raw_logits.dtype)
        out_logits = raw_logits.clone()
        out_logits.index_copy_(-1, pids, patched_cols)
        return out_logits

    def bind_model(
        self,
        model: nn.Module,
        text_model: nn.Module | None = None,
        *,
        project_vocab_hyperspheres: bool = False,
    ) -> None:
        """Cache per-layer `mlp` + `(1 + w_conv[:, 3]) / sqrt(5)` `ShortConv` gains and stage
        non-mutating GPU `vocab_patches` overlay tables (`embed_tokens.weight` and `lm_head.weight`
        remain 100% immutable in HBM3e)."""
        self.unbind_model()
        tm = text_model if text_model is not None else getattr(model, "model", model)
        lm_inner = getattr(tm, "language_model", None)
        if lm_inner is not None:
            tm = lm_inner
        self._bound_embed_mod = getattr(tm, "embed_tokens", None) or getattr(tm, "embed", None)
        self._bound_lm_head = getattr(model, "lm_head", None) or getattr(getattr(model, "llm", None), "unembed", None)

        layers = getattr(tm, "layers", ())
        for l_idx, lyr in enumerate(layers):
            mlp_mod = getattr(lyr, "mlp", None)
            if isinstance(mlp_mod, nn.Module):
                self._layer_mlp_mods[l_idx] = mlp_mod
            post_conv = getattr(lyr, "post_mlp_convolution", None)
            gain = compute_shortconv_cursor_gain(post_conv)
            if gain is not None:
                self._layer_sconv_gains[l_idx] = gain

        if not self._vocab_patches:
            return
        embed_w = getattr(self._bound_embed_mod, "weight", None)
        unembed_w = getattr(self._bound_lm_head, "weight", None)

        embed_ids: list[int] = []
        embed_rows: list[torch.Tensor] = []
        unembed_ids: list[int] = []
        unembed_rows: list[torch.Tensor] = []

        with torch.no_grad():
            for vp in self._vocab_patches:
                tid = vp.token_id
                e_vec, u_vec = vp.embed_row, vp.unembed_row
                if project_vocab_hyperspheres and (e_vec is not None or u_vec is not None):
                    d_ref = len(e_vec) if e_vec is not None else len(u_vec or ())
                    e_proj, u_proj = project_vocab_rows_to_inkling_hypersphere(
                        list(e_vec) if e_vec is not None else None,
                        list(u_vec) if u_vec is not None else None,
                        d_model=d_ref,
                    )
                else:
                    e_proj = torch.tensor(e_vec, dtype=torch.float32) if e_vec is not None else None
                    u_proj = torch.tensor(u_vec, dtype=torch.float32) if u_vec is not None else None

                if e_proj is not None and isinstance(embed_w, torch.Tensor):
                    if tid >= int(embed_w.shape[0]):
                        raise ValueError(f"vocab_patches[{vp.label}] token_id={tid} >= embed vocab {int(embed_w.shape[0])}")
                    if int(e_proj.shape[0]) != int(embed_w.shape[1]):
                        raise ValueError(f"vocab_patches[{vp.label}] embed dim != {int(embed_w.shape[1])}")
                    embed_ids.append(int(tid))
                    embed_rows.append(e_proj.to(device=embed_w.device, dtype=embed_w.dtype))

                if u_proj is not None and isinstance(unembed_w, torch.Tensor):
                    if tid >= int(unembed_w.shape[0]):
                        raise ValueError(f"vocab_patches[{vp.label}] token_id={tid} >= unembed vocab {int(unembed_w.shape[0])}")
                    if int(u_proj.shape[0]) != int(unembed_w.shape[1]):
                        raise ValueError(f"vocab_patches[{vp.label}] unembed dim != {int(unembed_w.shape[1])}")
                    unembed_ids.append(int(tid))
                    unembed_rows.append(u_proj.to(device=unembed_w.device, dtype=unembed_w.dtype))

            if embed_ids and isinstance(embed_w, torch.Tensor):
                lut = torch.full((int(embed_w.shape[0]),), -1, dtype=torch.int16, device=embed_w.device)
                for row_i, tid in enumerate(embed_ids):
                    lut[tid] = int(row_i)
                self._embed_lut = lut
                self._embed_patch_matrix = torch.stack(embed_rows, dim=0).contiguous()

            if unembed_ids and isinstance(unembed_w, torch.Tensor):
                self._unembed_patch_ids = torch.tensor(unembed_ids, dtype=torch.long, device=unembed_w.device)
                self._unembed_patch_matrix = torch.stack(unembed_rows, dim=0).contiguous()

    def unbind_model(self) -> None:
        """Detach cached module pointers (`embed.weight` and `lm_head.weight` were never mutated)."""
        self._embed_lut = None
        self._embed_patch_matrix = None
        self._unembed_patch_ids = None
        self._unembed_patch_matrix = None
        self._bound_embed_mod = None
        self._bound_lm_head = None
        self._layer_mlp_mods.clear()
        self._layer_sconv_gains.clear()

    def build_layer_moe_wrapper(
        self,
        layer_idx: int,
        *,
        d_model: int,
        max_slots: int,
        base_mlp: nn.Module | None = None,
        post_mlp_conv: nn.Module | None = None,
        device: torch.device | str = "cpu",
        use_compile: bool = True,
    ) -> SidecarMoEWrapper:
        """Materialize a zero-graph-break `SidecarMoEWrapper` for `layer_idx` across all mounted banks."""
        wrapper = SidecarMoEWrapper(
            d_model=d_model,
            max_slots=max_slots,
            base_mlp=base_mlp,
            post_mlp_conv=post_mlp_conv,
            gate_cap=self.gate_cap,
            up_cap=self.up_cap,
            device=device,
            use_compile=use_compile,
        )
        loop_start = self.topology.prelude_layers
        loop_end = loop_start + self.topology.loop_layers
        is_loop = loop_start <= layer_idx < loop_end
        passes = range(self.topology.loop_passes) if is_loop else range(1)

        for bank_key, smap in self._by_bank.items():
            matched: list[tuple[int, SoftcappedSwiGLUSidecar]] = []
            for p_i in passes:
                vs = coord_to_visit_step(LoopSiteKey(layer=layer_idx, visit=p_i), self.topology)
                if vs in smap:
                    matched.append((p_i, smap[vs]))
            if not matched:
                continue
            first_sc = matched[0][1]
            same_weights = len(matched) == len(list(passes)) and all(
                torch.equal(sc.w_gate, first_sc.w_gate)
                and torch.equal(sc.w_up, first_sc.w_up)
                and torch.equal(sc.w_down, first_sc.w_down)
                and (
                    (sc.router_weights is None and first_sc.router_weights is None)
                    or (
                        sc.router_weights is not None
                        and first_sc.router_weights is not None
                        and torch.equal(sc.router_weights, first_sc.router_weights)
                        and (
                            (sc.router_biases is None and first_sc.router_biases is None)
                            or (
                                sc.router_biases is not None
                                and first_sc.router_biases is not None
                                and torch.equal(sc.router_biases, first_sc.router_biases)
                            )
                        )
                    )
                )
                for _, sc in matched[1:]
            )
            if same_weights:
                wrapper.register_bank_slots(
                    bank_key,
                    w_gate=first_sc.w_gate,
                    w_up=first_sc.w_up,
                    w_down=first_sc.w_down,
                    pass_scale=first_sc.pass_scale,
                    slot_pass_mask=first_sc.slot_pass_scales,
                    post_conv_calibrated=first_sc.post_conv_calibrated,
                    slot_calib_mask=first_sc.slot_calib_mask,
                    router_weights=first_sc.router_weights,
                    router_biases=first_sc.router_biases,
                    router_slot_mask=first_sc.router_slot_mask,
                )
            else:
                wg_cat = torch.cat([sc.w_gate for _, sc in matched], dim=0)
                wu_cat = torch.cat([sc.w_up for _, sc in matched], dim=0)
                wd_cat = torch.cat([sc.w_down for _, sc in matched], dim=1)
                total_span = int(wg_cat.shape[0])
                cat_dev = wg_cat.device
                sm = torch.zeros((3, total_span), dtype=torch.float32, device=cat_dev)
                cm = torch.zeros((total_span,), dtype=torch.float32, device=cat_dev)
                any_router = any(sc.router_weights is not None for _, sc in matched)
                rw_cat = (
                    torch.zeros((total_span, d_model), dtype=torch.float32, device=cat_dev)
                    if any_router
                    else None
                )
                rb_cat = (
                    torch.zeros((total_span,), dtype=torch.float32, device=cat_dev)
                    if any_router
                    else None
                )
                rm_cat = (
                    torch.zeros((total_span,), dtype=torch.float32, device=cat_dev)
                    if any_router
                    else None
                )
                offset = 0
                for p_i, sc in matched:
                    sp = int(sc.w_gate.shape[0])
                    if sc.slot_pass_scales is not None:
                        sm[p_i, offset : offset + sp] = sc.slot_pass_scales[p_i]
                    else:
                        sm[p_i, offset : offset + sp] = float(sc.pass_scale[p_i])
                    if sc.slot_calib_mask is not None:
                        cm[offset : offset + sp] = sc.slot_calib_mask.to(device=cat_dev, dtype=torch.float32)
                    else:
                        cm[offset : offset + sp] = 0.0 if sc.post_conv_calibrated else 1.0
                    if any_router and sc.router_weights is not None:
                        assert rw_cat is not None and rb_cat is not None and rm_cat is not None
                        rw_cat[offset : offset + sp] = sc.router_weights.to(device=cat_dev, dtype=torch.float32)
                        if sc.router_biases is not None:
                            rb_cat[offset : offset + sp] = sc.router_biases.to(device=cat_dev, dtype=torch.float32)
                        if sc.router_slot_mask is not None:
                            rm_cat[offset : offset + sp] = sc.router_slot_mask.to(device=cat_dev, dtype=torch.float32)
                        else:
                            rm_cat[offset : offset + sp] = 1.0
                    offset += sp
                wrapper.register_bank_slots(
                    bank_key,
                    w_gate=wg_cat,
                    w_up=wu_cat,
                    w_down=wd_cat,
                    pass_scale=(1.0, 1.0, 1.0),
                    slot_pass_mask=sm,
                    post_conv_calibrated=all(sc.post_conv_calibrated for _, sc in matched),
                    slot_calib_mask=cm,
                    router_weights=rw_cat,
                    router_biases=rb_cat,
                    router_slot_mask=rm_cat,
                )
        return wrapper

    @staticmethod
    def _concat_disjoint_sidecars(
        existing: SoftcappedSwiGLUSidecar,
        incoming: SoftcappedSwiGLUSidecar,
    ) -> SoftcappedSwiGLUSidecar:
        dev = existing.w_gate.device
        d_mod = int(existing.w_gate.shape[1])
        sp1, sp2 = int(existing.w_gate.shape[0]), int(incoming.w_gate.shape[0])
        sm1 = (
            existing.slot_pass_scales.to(dev)
            if existing.slot_pass_scales is not None
            else torch.tensor(existing.pass_scale, dtype=torch.float32, device=dev).unsqueeze(1).expand(3, sp1)
        )
        sm2 = (
            incoming.slot_pass_scales.to(dev)
            if incoming.slot_pass_scales is not None
            else torch.tensor(incoming.pass_scale, dtype=torch.float32, device=dev).unsqueeze(1).expand(3, sp2)
        )
        cm1 = (
            existing.slot_calib_mask.to(dev)
            if existing.slot_calib_mask is not None
            else torch.full((sp1,), 0.0 if existing.post_conv_calibrated else 1.0, dtype=torch.float32, device=dev)
        )
        cm2 = (
            incoming.slot_calib_mask.to(dev)
            if incoming.slot_calib_mask is not None
            else torch.full((sp2,), 0.0 if incoming.post_conv_calibrated else 1.0, dtype=torch.float32, device=dev)
        )
        rw_merged: torch.Tensor | None = None
        rb_merged: torch.Tensor | None = None
        rm_merged: torch.Tensor | None = None
        if existing.router_weights is not None or incoming.router_weights is not None:
            rw1 = existing.router_weights.to(dev) if existing.router_weights is not None else torch.zeros((sp1, d_mod), dtype=torch.float32, device=dev)
            rw2 = incoming.router_weights.to(dev) if incoming.router_weights is not None else torch.zeros((sp2, d_mod), dtype=torch.float32, device=dev)
            b1 = existing.router_biases.to(dev) if existing.router_biases is not None else torch.zeros((sp1,), dtype=torch.float32, device=dev)
            b2 = incoming.router_biases.to(dev) if incoming.router_biases is not None else torch.zeros((sp2,), dtype=torch.float32, device=dev)
            m1 = (
                existing.router_slot_mask.to(dev)
                if existing.router_slot_mask is not None
                else torch.full((sp1,), 1.0 if existing.router_weights is not None else 0.0, dtype=torch.float32, device=dev)
            )
            m2 = (
                incoming.router_slot_mask.to(dev)
                if incoming.router_slot_mask is not None
                else torch.full((sp2,), 1.0 if incoming.router_weights is not None else 0.0, dtype=torch.float32, device=dev)
            )
            rw_merged = torch.cat([rw1, rw2], dim=0)
            rb_merged = torch.cat([b1, b2], dim=0)
            rm_merged = torch.cat([m1, m2], dim=0)
        return SoftcappedSwiGLUSidecar(
            visit_step=incoming.visit_step,
            w_gate=torch.cat([existing.w_gate, incoming.w_gate.to(dev)], dim=0),
            w_up=torch.cat([existing.w_up, incoming.w_up.to(dev)], dim=0),
            w_down=torch.cat([existing.w_down, incoming.w_down.to(dev)], dim=1),
            gate_cap=existing.gate_cap,
            up_cap=existing.up_cap,
            pass_scale=DEFAULT_PASS_SCALE,
            slot_pass_scales=torch.cat([sm1, sm2], dim=1),
            router_weights=rw_merged,
            router_biases=rb_merged,
            router_slot_mask=rm_merged,
            post_conv_calibrated=existing.post_conv_calibrated and incoming.post_conv_calibrated,
            slot_calib_mask=torch.cat([cm1, cm2], dim=0),
        )

    def mount_sidecar(self, bank_key: str, sidecar: SoftcappedSwiGLUSidecar) -> None:
        if not 0 <= sidecar.visit_step < self.topology.total_visit_steps:
            raise ValueError(
                f"visit_step {sidecar.visit_step} out of range 0..{self.topology.total_visit_steps}"
            )
        if bank_key in ("__permanent_static__", "UnifiedStatic"):
            existing_perm = self._permanent_static.get(sidecar.visit_step)
            self._permanent_static[sidecar.visit_step] = (
                sidecar
                if existing_perm is None
                else self._concat_disjoint_sidecars(existing_perm, sidecar)
            )
            return
        canon = canonical_manifest_bank(bank_key)
        if canon == "Base":
            raise ValueError("Dynamic sidecar cannot be mounted directly onto 'Base'; use permanent_static")
        if canon.startswith("ExoRole:"):
            self._has_role_banks = True
        existing = self._by_bank.setdefault(canon, {}).get(sidecar.visit_step)
        self._by_bank[canon][sidecar.visit_step] = (
            sidecar if existing is None else self._concat_disjoint_sidecars(existing, sidecar)
        )

    def to_device(self, device: Any) -> None:
        dev = torch.device(device)

        def _move(sc: SoftcappedSwiGLUSidecar) -> SoftcappedSwiGLUSidecar:
            return SoftcappedSwiGLUSidecar(
                visit_step=sc.visit_step,
                w_gate=sc.w_gate.to(device=dev, dtype=torch.float32),
                w_up=sc.w_up.to(device=dev, dtype=torch.float32),
                w_down=sc.w_down.to(device=dev, dtype=torch.float32),
                gate_cap=sc.gate_cap,
                up_cap=sc.up_cap,
                pass_scale=sc.pass_scale,
                slot_pass_scales=sc.slot_pass_scales.to(device=dev, dtype=torch.float32) if sc.slot_pass_scales is not None else None,
                router_weights=sc.router_weights.to(device=dev, dtype=torch.float32) if sc.router_weights is not None else None,
                router_biases=sc.router_biases.to(device=dev, dtype=torch.float32) if sc.router_biases is not None else None,
                router_slot_mask=sc.router_slot_mask.to(device=dev, dtype=torch.float32) if sc.router_slot_mask is not None else None,
                post_conv_calibrated=sc.post_conv_calibrated,
                slot_calib_mask=sc.slot_calib_mask.to(device=dev, dtype=torch.float32) if sc.slot_calib_mask is not None else None,
            )

        self._permanent_static = {vs: _move(sc) for vs, sc in self._permanent_static.items()}
        self._by_bank = {bk: {vs: _move(sc) for vs, sc in smap.items()} for bk, smap in self._by_bank.items()}
        self._layer_sconv_gains = {li: g.to(device=dev, dtype=torch.float32) for li, g in self._layer_sconv_gains.items()}
        if self._embed_lut is not None:
            self._embed_lut = self._embed_lut.to(device=dev)
        if self._embed_patch_matrix is not None:
            self._embed_patch_matrix = self._embed_patch_matrix.to(device=dev)
        if self._unembed_patch_ids is not None:
            self._unembed_patch_ids = self._unembed_patch_ids.to(device=dev)
        if self._unembed_patch_matrix is not None:
            self._unembed_patch_matrix = self._unembed_patch_matrix.to(device=dev)

    @classmethod
    def from_cartridge_manifest(
        cls,
        raw: dict[str, Any],
        *,
        d_model: int,
        base_m: int | None = None,
        topology: RecurrentLoopTopology = INKLING_2_MINI_3PASS,
        gate_cap: float = 4.0,
        up_cap: float = 25.0,
        device: Any = "cpu",
    ) -> VisitStepSidecarBank:
        cartridge_family(raw)
        sc_spec = raw.get("softcapped_swiglu")
        if isinstance(sc_spec, dict):
            g_c = float(sc_spec.get("gate_softcap", gate_cap))
            u_c = float(sc_spec.get("up_softcap", up_cap))
            if not math.isfinite(g_c) or not math.isfinite(u_c) or g_c <= 0.0 or u_c <= 0.0:
                raise ValueError(f"Invalid softcapped_swiglu spec: {sc_spec!r}")
            gate_cap, up_cap = g_c, u_c

        raw_vpatches = raw.get("vocab_patches") or []
        if not isinstance(raw_vpatches, list):
            raise ValueError("vocab_patches must be a list")
        bank_map = raw.get("banks", {})
        permanent = raw.get("permanent_static", {})
        if not isinstance(bank_map, dict) or not isinstance(permanent, dict):
            raise ValueError("banks and permanent_static must be site maps")

        is_vocab_only = bool(raw_vpatches) and not bank_map and not permanent
        capacity = raw.get("widened_slots", 0 if is_vocab_only else None)
        if (
            not isinstance(capacity, int)
            or isinstance(capacity, bool)
            or capacity < 0
            or capacity > 128
            or (capacity == 0 and not is_vocab_only)
        ):
            raise ValueError(f"Invalid widened_slots {capacity!r}: expected 1..128 (or 0 on vocab-only manifests)")

        hdr = raw.get("header") if isinstance(raw.get("header"), dict) else {}
        manifest_base_m = raw.get("base_intermediate_size", hdr.get("base_intermediate_size", base_m))
        if not isinstance(manifest_base_m, int) or isinstance(manifest_base_m, bool) or manifest_base_m <= 0:
            raise ValueError(f"Invalid base_intermediate_size {manifest_base_m!r}")
        if base_m is not None and manifest_base_m != base_m and "base_intermediate_size" not in raw:
            manifest_base_m = base_m
        if any(k in hdr and hdr[k] != d_model for k in ("hidden_dim", "d_model")):
            raise ValueError("Cartridge hidden_dim / d_model does not match model")

        out = cls(topology=topology, gate_cap=gate_cap, up_cap=up_cap)

        seen_vocab_ids: set[int] = set()
        for idx, vp in enumerate(raw_vpatches):
            if not isinstance(vp, dict):
                raise ValueError("vocab_patches entries must be objects")
            tid = vp.get("token_id")
            if isinstance(tid, bool) or not isinstance(tid, int) or not 0 <= tid < INKLING_UNPADDED_VOCAB_SIZE:
                raise ValueError(f"vocab_patches[{idx}] invalid token_id={tid!r}")
            if tid == TOK_IMAGE_PLACEHOLDER:
                raise ValueError(f"vocab_patches[{idx}] targets reserved TOK_IMAGE_PLACEHOLDER ({TOK_IMAGE_PLACEHOLDER})")
            if tid in seen_vocab_ids:
                raise ValueError(f"Duplicate vocab_patches token_id={tid}")
            seen_vocab_ids.add(tid)
            don_raw = vp.get("donor_token_id")
            if don_raw is not None:
                if (
                    isinstance(don_raw, bool)
                    or not isinstance(don_raw, int)
                    or not 0 <= don_raw < INKLING_UNPADDED_VOCAB_SIZE
                    or don_raw == TOK_IMAGE_PLACEHOLDER
                ):
                    raise ValueError(f"vocab_patches[{idx}] invalid donor_token_id={don_raw!r}")
            label = str(vp.get("label") or vp.get("token_str") or f"tok_{tid}").strip()
            tok_str = str(vp.get("token_str") or label).strip()
            if not label or not tok_str:
                raise ValueError(f"vocab_patches[{idx}] label and token_str must be non-empty")
            e_raw = vp.get("embed_row")
            u_raw = vp.get("unembed_row")
            if e_raw is None and u_raw is None:
                raise ValueError(f"vocab_patches[{idx}] ({label}) has neither embed_row nor unembed_row")
            e_vec = _check_finite_vec(e_raw, d_model, f"{label}.embed_row") if e_raw is not None else None
            u_vec = _check_finite_vec(u_raw, d_model, f"{label}.unembed_row") if u_raw is not None else None
            out._vocab_patches.append(
                VocabChannelPatch(
                    label=label,
                    token_id=tid,
                    token_str=tok_str,
                    donor_token_id=int(don_raw) if don_raw is not None else None,
                    embed_row=e_vec,
                    unembed_row=u_vec,
                )
            )

        seen_banks: set[str] = set()
        bank_items: list[tuple[str, Any]] = []
        for raw_bank_name, smap in bank_map.items():
            canon_bank = canonical_manifest_bank(raw_bank_name)
            if canon_bank == "Base":
                raise ValueError("Dynamic sidecar bank 'Base' is forbidden; use permanent_static")
            if canon_bank in seen_banks:
                raise ValueError(f"Duplicate canonical bank key {canon_bank!r}")
            seen_banks.add(canon_bank)
            if canon_bank.startswith("ExoRole:"):
                out._has_role_banks = True
            bank_items.append((canon_bank, smap))
        bank_items.append(("__permanent_static__", permanent))

        loop_start = topology.prelude_layers
        loop_end = loop_start + topology.loop_layers
        occupied: dict[tuple[str, int], set[int]] = {}
        entry_count = 0

        for bank_name, sites in bank_items:
            if not isinstance(sites, dict):
                raise ValueError(f"Cartridge bank {bank_name!r} must map site keys to slot entries")
            seen_raw_keys: set[str] = set()
            for raw_site_key, raw_entries in sites.items():
                coord = parse_canonical_site_key(raw_site_key, topology)
                canon_site = coord.to_canonical_wire_key()
                if canon_site in seen_raw_keys:
                    raise ValueError(f"Duplicate site key {raw_site_key!r}")
                seen_raw_keys.add(canon_site)
                has_explicit_at = "@" in raw_site_key

                entries = raw_entries if isinstance(raw_entries, list) else [raw_entries]
                if not entries:
                    raise ValueError(f"Empty slot entry list at {bank_name!r} site {raw_site_key!r}")

                for entry in entries:
                    entry_count += 1
                    if not isinstance(entry, dict):
                        raise ValueError("Cartridge slot entries must be objects")
                    lo, hi = entry.get("slot_lo"), entry.get("slot_hi")
                    if (
                        any(not isinstance(x, int) or isinstance(x, bool) for x in (lo, hi))
                        or not manifest_base_m <= lo < hi <= manifest_base_m + capacity  # type: ignore[operator]
                    ):
                        raise ValueError("Cartridge slot outside declared widened bounds")
                    width = int(hi - lo)  # type: ignore[operator]
                    for key, rows, cols in (("w_gate", width, d_model), ("w_up", width, d_model), ("w_down", d_model, width)):
                        vals = entry.get(key)
                        if (
                            not isinstance(vals, list)
                            or len(vals) != rows
                            or any(not isinstance(r, list) or len(r) != cols for r in vals)
                        ):
                            raise ValueError(f"Invalid dimensions for {key} at site {raw_site_key!r}")
                        if any(
                            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                            for r in vals
                            for v in r
                        ):
                            raise ValueError(f"Nonfinite or invalid weight in {key}")

                    rw_raw = entry.get("router_weights")
                    rb_raw = entry.get("router_biases")
                    if (rw_raw is None) != (rb_raw is None):
                        raise ValueError("WireSlotEntryJson must specify both router_weights and router_biases or neither")
                    rw_t: torch.Tensor | None = None
                    rb_t: torch.Tensor | None = None
                    if rw_raw is not None and rb_raw is not None:
                        if not isinstance(rw_raw, list) or len(rw_raw) != width:
                            raise ValueError(f"Invalid router_weights rows at site {raw_site_key!r}")
                        rw_rows = [_check_finite_vec(r, d_model, "router_weights") for r in rw_raw]
                        rb_vec = _check_finite_vec(rb_raw, width, "router_biases")
                        rw_t = torch.tensor(rw_rows, dtype=torch.float32, device=device)
                        rb_t = torch.tensor(rb_vec, dtype=torch.float32, device=device)

                    has_explicit_ps = "pass_scale" in entry
                    ps_tuple = _parse_pass_scale(entry.get("pass_scale"), raw_site_key)
                    post_conv_cal = bool(entry.get("post_conv_calibrated", False))
                    wg_t = torch.tensor(entry["w_gate"], dtype=torch.float32, device=device)
                    wu_t = torch.tensor(entry["w_up"], dtype=torch.float32, device=device)
                    wd_t = torch.tensor(entry["w_down"], dtype=torch.float32, device=device)

                    # Expand bare looped-layer keys ("16") ONLY onto passes `p_i` with `ps_tuple[p_i] != 0.0`
                    # so `"16"` (`pass_scale=[1,0,0]`) never collides with `"16@1"` (`pass_scale=[0,1,0]`) or runs dead GEMMs:
                    if not has_explicit_at and has_explicit_ps and loop_start <= coord.layer < loop_end:
                        target_coords = [
                            LoopSiteKey(layer=coord.layer, visit=p_i)
                            for p_i in range(topology.loop_passes)
                            if ps_tuple[p_i] != 0.0
                        ]
                    else:
                        target_coords = [coord]

                    for tc in target_coords:
                        v_step = coord_to_visit_step(tc, topology)
                        slots = occupied.setdefault((bank_name, v_step), set())
                        if slots.intersection(range(lo, hi)):  # type: ignore[arg-type]
                            raise ValueError(f"Overlapping slots in {bank_name!r} at site {raw_site_key!r}")
                        slots.update(range(lo, hi))  # type: ignore[arg-type]
                        sm = torch.tensor(ps_tuple, dtype=torch.float32, device=device).unsqueeze(1).expand(3, width).clone()
                        cm = torch.full((width,), 0.0 if post_conv_cal else 1.0, dtype=torch.float32, device=device)
                        sidecar = SoftcappedSwiGLUSidecar(
                            visit_step=v_step,
                            w_gate=wg_t,
                            w_up=wu_t,
                            w_down=wd_t,
                            gate_cap=gate_cap,
                            up_cap=up_cap,
                            pass_scale=ps_tuple,
                            slot_pass_scales=sm,
                            router_weights=rw_t,
                            router_biases=rb_t,
                            post_conv_calibrated=post_conv_cal,
                            slot_calib_mask=cm,
                        )
                        out.mount_sidecar(bank_name, sidecar)

        if not entry_count and not out._vocab_patches:
            raise ValueError("Empty executable sidecar cartridge")
        for (b_name, v_step), s_set in occupied.items():
            if b_name != "__permanent_static__" and s_set.intersection(
                occupied.get(("__permanent_static__", v_step), set())
            ):
                raise ValueError(f"Permanent static and dynamic slots overlap at visit_step {v_step}")
        return out

    def apply_visit_step(
        self,
        bank_key: str,
        visit_step: int,
        post_conv_hidden: torch.Tensor,
        *,
        pre_mlp_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        perm = self._permanent_static.get(visit_step)
        resolved = self.resolve_bank_key(bank_key)
        dyn = None if resolved == "Base" else self._by_bank.get(resolved, {}).get(visit_step)
        if perm is None and dyn is None:
            return post_conv_hidden
        coord = visit_step_to_coord(visit_step, self.topology)
        mlp_mod = self._layer_mlp_mods.get(coord.layer)
        sconv_gain = self._layer_sconv_gains.get(coord.layer)
        out = post_conv_hidden
        if perm is not None:
            out = perm.apply(
                out,
                pre_mlp_input=pre_mlp_input,
                pass_idx=coord.visit,
                mlp_module=mlp_mod,
                sconv_cursor_gain=sconv_gain,
            )
        if dyn is not None:
            out = dyn.apply(
                out,
                pre_mlp_input=pre_mlp_input,
                pass_idx=coord.visit,
                mlp_module=mlp_mod,
                sconv_cursor_gain=sconv_gain,
            )
        return out
