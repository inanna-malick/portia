"""Layer-local MoE wrapper and active bank tensor packs."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
import torch
import torch.nn as nn

from .. import sidecar_banks as _pkg


@dataclass(frozen=True, slots=True)
class _BankLayerTensorPack:
    w_gate: torch.Tensor             # [R, d_model]
    w_up: torch.Tensor               # [R, d_model]
    w_down: torch.Tensor             # [d_model, R]
    slot_pass_scales: torch.Tensor   # [3, R]
    post_conv_calibrated: bool
    slot_calib_mask: torch.Tensor    # [R]
    mixed_calib: bool
    has_router: bool
    router_weights: torch.Tensor     # [R, d_model]
    router_biases: torch.Tensor      # [R]
    router_slot_mask: torch.Tensor   # [R]
    active_passes: tuple[bool, bool, bool]


class SidecarMoEWrapper(nn.Module):
    """Zero-graph-break `nn.Module` holding fixed-shape GPU buffers and slicing `[3, R]`
    `slot_pass_scales_buf[pass_idx]` outside `torch.compile` (`< 0.02 ms` `.copy_()` bank swaps,
    `0` Dynamo recompilations across passes/banks)."""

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
        dev = _pkg.torch.device(device)
        self.d_model = int(d_model)
        self.max_slots = int(max_slots)
        self.base_mlp = base_mlp
        self.gate_cap = float(gate_cap)
        self.up_cap = float(up_cap)
        self.use_compile = bool(use_compile)

        self.register_buffer("w_gate_buf", _pkg.torch.zeros((self.max_slots, self.d_model), dtype=_pkg.torch.float32, device=dev), persistent=False)
        self.register_buffer("w_up_buf", _pkg.torch.zeros((self.max_slots, self.d_model), dtype=_pkg.torch.float32, device=dev), persistent=False)
        self.register_buffer("w_down_buf", _pkg.torch.zeros((self.d_model, self.max_slots), dtype=_pkg.torch.float32, device=dev), persistent=False)
        self.register_buffer("slot_pass_scales_buf", _pkg.torch.zeros((3, self.max_slots), dtype=_pkg.torch.float32, device=dev), persistent=False)
        self.register_buffer("slot_calib_mask_buf", _pkg.torch.ones((self.max_slots,), dtype=_pkg.torch.float32, device=dev), persistent=False)
        self.register_buffer("router_w_buf", _pkg.torch.zeros((self.max_slots, self.d_model), dtype=_pkg.torch.float32, device=dev), persistent=False)
        self.register_buffer("router_b_buf", _pkg.torch.zeros((self.max_slots,), dtype=_pkg.torch.float32, device=dev), persistent=False)
        self.register_buffer("router_slot_mask_buf", _pkg.torch.zeros((self.max_slots,), dtype=_pkg.torch.float32, device=dev), persistent=False)

        raw_gain = _pkg.compute_shortconv_cursor_gain(post_mlp_conv, device=dev)
        init_gain = raw_gain if raw_gain is not None else _pkg.torch.ones((self.d_model,), dtype=_pkg.torch.float32, device=dev)
        inv_gain = 1.0 / _pkg.torch.where(init_gain.abs() < 1e-6, _pkg.torch.ones_like(init_gain), init_gain)
        self.register_buffer("_raw_sconv_gain", init_gain, persistent=False)
        self.register_buffer("_inv_sconv_gain", inv_gain, persistent=False)
        self.register_buffer("_ones_gain_buf", _pkg.torch.ones((self.d_model,), dtype=_pkg.torch.float32, device=dev), persistent=False)
        self.register_buffer("sconv_gain_buf", init_gain.clone(), persistent=False)
        self.register_buffer("pre_conv_gain_buf", _pkg.torch.ones((self.d_model,), dtype=_pkg.torch.float32, device=dev), persistent=False)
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
        pass_scale: Sequence[float] | tuple[float, float, float] = _pkg.DEFAULT_PASS_SCALE,
        slot_pass_scales: torch.Tensor | None = None,
        post_conv_calibrated: bool = False,
        slot_calib_mask: torch.Tensor | None = None,
        router_weights: torch.Tensor | None = None,
        router_biases: torch.Tensor | None = None,
        router_slot_mask: torch.Tensor | None = None,
    ) -> None:
        """Pre-pack `[span, d_model]` weights (and optional `router_weights`) into `[max_slots, d_model]` staging buffers."""
        canon = "Base" if bank_key == "Base" else _pkg.canonical_manifest_bank(bank_key)
        if canon == "Base":
            raise ValueError("Dynamic SidecarMoEWrapper bank cannot be 'Base'")
        span = int(w_gate.shape[0])
        if span < 1 or span > self.max_slots:
            raise ValueError(f"slot span {span} out of 1..{self.max_slots}")
        if tuple(w_gate.shape) != (span, self.d_model) or tuple(w_up.shape) != (span, self.d_model):
            raise ValueError("w_gate and w_up must have shape [span, d_model]")
        if tuple(w_down.shape) != (self.d_model, span):
            raise ValueError("w_down must have shape [d_model, span]")

        dev = self.w_gate_buf.device
        wg_pad = _pkg.torch.zeros((self.max_slots, self.d_model), dtype=_pkg.torch.float32, device=dev)
        wu_pad = _pkg.torch.zeros((self.max_slots, self.d_model), dtype=_pkg.torch.float32, device=dev)
        wd_pad = _pkg.torch.zeros((self.d_model, self.max_slots), dtype=_pkg.torch.float32, device=dev)
        wg_pad[:span].copy_(w_gate.to(device=dev, dtype=_pkg.torch.float32))
        wu_pad[:span].copy_(w_up.to(device=dev, dtype=_pkg.torch.float32))
        wd_pad[:, :span].copy_(w_down.to(device=dev, dtype=_pkg.torch.float32))

        sm_pad = _pkg.torch.zeros((3, self.max_slots), dtype=_pkg.torch.float32, device=dev)
        if slot_pass_scales is not None:
            sm_sub = slot_pass_scales.to(device=dev, dtype=_pkg.torch.float32)
            if tuple(sm_sub.shape) != (3, span):
                raise ValueError(f"slot_pass_scales must have shape (3, {span}), got {tuple(sm_sub.shape)}")
            if not bool(_pkg.torch.isfinite(sm_sub).all().item()) or bool((sm_sub < 0.0).any().item()):
                raise ValueError("slot_pass_scales entries must be finite and >= 0")
            sm_pad[:, :span].copy_(sm_sub)
        else:
            if len(pass_scale) != 3 or any(not _pkg.math.isfinite(float(v)) or float(v) < 0.0 for v in pass_scale):
                raise ValueError(f"Invalid pass_scale {pass_scale!r}")
            ps_t = _pkg.torch.tensor([float(v) for v in pass_scale], dtype=_pkg.torch.float32, device=dev).unsqueeze(1)
            sm_pad[:, :span].copy_(ps_t.expand(3, span))

        sm_cpu = sm_pad[:, :span].detach().to(device="cpu", dtype=_pkg.torch.float32)
        act_passes = (
            bool((sm_cpu[0] != 0.0).any().item()),
            bool((sm_cpu[1] != 0.0).any().item()),
            bool((sm_cpu[2] != 0.0).any().item()),
        )

        cm_pad = _pkg.torch.zeros((self.max_slots,), dtype=_pkg.torch.float32, device=dev)
        if slot_calib_mask is not None:
            cm_sub = slot_calib_mask.to(device=dev, dtype=_pkg.torch.float32)
            cm_pad[:span].copy_(cm_sub)
            cm_vals = set(float(v) for v in cm_sub.detach().cpu().tolist())
            mixed_calib = len(cm_vals) > 1
            eff_post_cal = (cm_vals == {0.0})
        else:
            eff_post_cal = bool(post_conv_calibrated)
            cm_pad[:span] = 0.0 if eff_post_cal else 1.0
            mixed_calib = False

        rw_pad = _pkg.torch.zeros((self.max_slots, self.d_model), dtype=_pkg.torch.float32, device=dev)
        rb_pad = _pkg.torch.zeros((self.max_slots,), dtype=_pkg.torch.float32, device=dev)
        rm_pad = _pkg.torch.zeros((self.max_slots,), dtype=_pkg.torch.float32, device=dev)
        has_router = router_weights is not None
        if router_weights is not None:
            if tuple(router_weights.shape) != (span, self.d_model):
                raise ValueError("router_weights must have shape [span, d_model]")
            rw_pad[:span].copy_(router_weights.to(device=dev, dtype=_pkg.torch.float32))
            if router_biases is not None:
                rb_pad[:span].copy_(router_biases.to(device=dev, dtype=_pkg.torch.float32))
            if router_slot_mask is not None:
                rm_sub = router_slot_mask.to(device=dev, dtype=_pkg.torch.float32)
                rm_pad[:span].copy_(rm_sub)
                has_router = bool((rm_sub.detach().cpu() > 0.5).any().item())
            else:
                rm_pad[:span] = 1.0

        self._bank_packs[canon] = _pkg._BankLayerTensorPack(
            w_gate=wg_pad,
            w_up=wu_pad,
            w_down=wd_pad,
            slot_pass_scales=sm_pad,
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
        norm_key = "Base" if bank is None else _pkg.canonical_manifest_bank(bank)
        pack = None if norm_key == "Base" else self._bank_packs.get(norm_key)
        if pack is None:
            self.w_gate_buf.zero_()
            self.w_up_buf.zero_()
            self.w_down_buf.zero_()
            self.slot_pass_scales_buf.zero_()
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
        self.slot_pass_scales_buf.copy_(pack.slot_pass_scales)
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
        """Slice `[R]` `slot_scale_1d = self.slot_pass_scales_buf[pass_idx]` outside `torch.compile` and
        evaluate delta, multiplying by per-pass scale strictly once across both unrouted and Top-K routed paths."""
        p_idx = min(max(int(pass_idx), 0), 2)
        slot_scale_1d = self.slot_pass_scales_buf[p_idx]  # 1-D Tensor (R,)
        eff_gain_buf = self.pre_conv_gain_buf if pre_conv else self.sconv_gain_buf
        if not self._active_has_router and not self._active_mixed_calib:
            fn = _pkg._get_compiled(
                "sidecar_zener_swiglu",
                _pkg._sidecar_zener_swiglu_raw,
                x_normed.device,
                enabled=self.use_compile,
            )
            return fn(
                x_normed,
                self.w_gate_buf,
                self.w_up_buf,
                self.w_down_buf,
                slot_scale_1d,
                eff_gain_buf,
                self.gate_cap,
                self.up_cap,
            )

        if self._active_bank != "Base" and not self._active_passes[p_idx]:
            return _pkg.torch.zeros_like(x_normed, dtype=_pkg.torch.float32)

        x_f = x_normed.float()
        gate = _pkg.F.linear(x_f, self.w_gate_buf)
        up = _pkg.F.linear(x_f, self.w_up_buf)
        gated = _pkg.softcapped_gate_zener(gate, self.gate_cap) * (_pkg.torch.tanh(up / self.up_cap) * self.up_cap)
        gated = gated * slot_scale_1d

        if self._active_has_router:
            r_act = (slot_scale_1d != 0.0).to(_pkg.torch.float32) * self.router_slot_mask_buf
            r_scale = _pkg.compute_router_scale_batch(
                x_f,
                self.base_mlp,
                self.router_w_buf,
                self.router_b_buf,
                active_slot_mask=r_act,
            )
            r_scale = _pkg.torch.where(self.router_slot_mask_buf > 0.5, r_scale, _pkg.torch.ones_like(r_scale))
            gated = gated * r_scale

        if self._active_mixed_calib:
            cm = self.slot_calib_mask_buf
            if pre_conv:
                return (
                    _pkg.F.linear(gated * cm, self.w_down_buf)
                    + _pkg.F.linear(gated * (1.0 - cm), self.w_down_buf) * self._inv_sconv_gain
                )
            return (
                _pkg.F.linear(gated * cm, self.w_down_buf) * self._raw_sconv_gain
                + _pkg.F.linear(gated * (1.0 - cm), self.w_down_buf)
            )
        return _pkg.F.linear(gated, self.w_down_buf) * eff_gain_buf

    def forward(self, hidden_states: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        if self.base_mlp is None:
            return self.forward_sidecar_delta(hidden_states, pass_idx=pass_idx, pre_conv=False).to(hidden_states.dtype)
        delta = self.forward_sidecar_delta(hidden_states, pass_idx=pass_idx, pre_conv=True)
        base_out = self.base_mlp(hidden_states)
        return (base_out.float() + delta).to(base_out.dtype)
