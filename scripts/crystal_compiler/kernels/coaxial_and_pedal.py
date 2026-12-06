"""Station B2: Coaxial `B_dark` Jacobian transport, 2-hinge proportional pedal, & co-mounted BF16 world guard."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import math
import statistics
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from mech_interp.circuit_gpu_fitter.fisher.subcones import (
    _orthonormal_basis_f64,
    _polish_f32_nullspace,
    _row_mass,
    _solve_soc_quadratic,
    solve_fisher_reverse_bias_slot_pair,
)
from mech_interp.circuit_gpu_fitter.transport.propagator import (
    _MAX_FD_BATCH_SIZE,
    _MIN_CARRIER_GAIN,
    _add_final_token_delta,
    _build_candidate_nullspace_basis,
    _build_model_forward_caller,
    _normalize_probe_sequences,
    _orthonormalize_in_nullspace,
    _slice_final_token,
)
from mech_interp.model_hooks import _get_layers

from ..adapters.base import CapturedCursorPoint, FittedSlotBlock, ModelGeometry, eval_swiglu_activation
from ..optics import ResidencyGrade


class _StopAtDst(Exception):
    """Lightweight pre-hook abort skipping `layers[dst_layer..]` and `lm_head` during FD probing."""


@dataclass(frozen=True)
class CoaxialCarrierReceipt:
    """Measured `src_layer -> dst_layer` orthonormal dark carrier basis in `ker(v_forb_basis)`."""

    src_layer: int
    dst_layer: int
    b_dark: torch.Tensor
    transported_b_dark: torch.Tensor
    singular_gains: tuple[float, ...]
    max_forb_leak: float


@dataclass(frozen=True)
class GuardVerificationReceipt:
    """Worst-world BF16 order-statistic & `commanded_slots` sibling-collateral guard outcome."""

    accepted: bool
    disposition: str
    worst_world_pos_signed_write: float
    worst_world_uncommanded_neg_bf16_l2: float
    bg_p95_bf16_l2: float
    wu_nullspace_leak: float
    metrics: dict[str, float]


def _resolve_decoder_layers(model: Any) -> Any:
    try:
        return _get_layers(model)
    except Exception:
        pass
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise ValueError(f"Model {type(model).__name__} does not expose decoder layers")


@torch.no_grad()
def fit_coaxial_b_dark_carriers(
    model: Any,
    geom: ModelGeometry,
    probe_sequences: Sequence[Sequence[int]],
    v_forb_basis: torch.Tensor,
    *,
    src_layer: int,
    dst_layer: int,
    num_carriers: int = 1,
    probe_rank: int = 24,
    fd_eps: float = 0.05,
) -> CoaxialCarrierReceipt:
    """Measure `src_layer -> dst_layer` FD Jacobian (early-stopped at `dst_layer`) and extract `B_dark`."""
    layers = _resolve_decoder_layers(model)
    n_layers = len(layers)
    if isinstance(src_layer, bool) or isinstance(dst_layer, bool) or not (0 <= src_layer < dst_layer < n_layers):
        raise ValueError(f"Expected 0 <= src_layer < dst_layer < {n_layers}, got {src_layer}, {dst_layer}")
    if isinstance(num_carriers, bool) or num_carriers < 1:
        raise ValueError(f"num_carriers must be >= 1, got {num_carriers}")
    if isinstance(probe_rank, bool) or probe_rank < num_carriers:
        raise ValueError(f"probe_rank ({probe_rank}) < num_carriers ({num_carriers})")
    if isinstance(fd_eps, bool) or not math.isfinite(fd_eps) or fd_eps <= 0.0:
        raise ValueError(f"fd_eps must be a finite positive float, got {fd_eps}")

    sequences = _normalize_probe_sequences(probe_sequences)
    d = int(geom.d_model)
    if d < 1 or num_carriers > d:
        raise ValueError(f"Invalid num_carriers={num_carriers} for hidden size d={d}")

    src_layer_mod = layers[src_layer]
    src_mlp = getattr(src_layer_mod, "mlp", None)
    if src_mlp is None:
        raise ValueError(f"layers[{src_layer}].mlp is required")
    down_proj = getattr(src_mlp, "down_proj", None)
    if down_proj is not None and getattr(down_proj, "weight", None) is not None:
        down_w = down_proj.weight
        if down_w.ndim != 2 or int(down_w.shape[0]) != d:
            raise ValueError(f"Invalid down_proj.weight shape {tuple(down_w.shape)} for d={d}")

    if not isinstance(v_forb_basis, torch.Tensor) or not v_forb_basis.is_floating_point() or v_forb_basis.ndim != 2:
        raise ValueError("v_forb_basis must be a 2D floating-point Tensor")
    if int(v_forb_basis.shape[1]) != d:
        raise ValueError(f"v_forb_basis must have shape [K, {d}], got {tuple(v_forb_basis.shape)}")
    if v_forb_basis.numel() > 0 and not torch.isfinite(v_forb_basis).all():
        raise ValueError("v_forb_basis contains non-finite values")

    forb_cpu = v_forb_basis.detach().to(device="cpu", dtype=torch.float64)
    q_cand, v_act = _build_candidate_nullspace_basis(d, forb_cpu, num_carriers, probe_rank)
    r = int(q_cand.shape[1])

    first_param = next(model.parameters(), None) if isinstance(model, nn.Module) else None
    first_buf = next(model.buffers(), None) if (first_param is None and isinstance(model, nn.Module)) else None
    device = first_param.device if first_param is not None else (first_buf.device if first_buf is not None else torch.device("cpu"))
    call_model = _build_model_forward_caller(model)

    dst_layer_mod = layers[dst_layer]
    dst_hook_target = getattr(dst_layer_mod, "post_attention_layernorm", None)
    if dst_hook_target is None:
        dst_hook_target = getattr(dst_layer_mod, "pre_mlp_layernorm", None)
    if dst_hook_target is None:
        dst_hook_target = getattr(dst_layer_mod, "mlp", None)
    if dst_hook_target is None:
        dst_hook_target = dst_layer_mod

    length_groups: dict[int, list[int]] = {}
    for idx, seq in enumerate(sequences):
        length_groups.setdefault(len(seq), []).append(idx)

    eff_fd_batch = min(_MAX_FD_BATCH_SIZE, max(16, (_MAX_FD_BATCH_SIZE * 1024) // max(1024, d)))
    sub_batches: list[tuple[list[int], torch.Tensor]] = []
    max_seq_sub = max(1, eff_fd_batch // 2)
    for group_indices in length_groups.values():
        for start in range(0, len(group_indices), max_seq_sub):
            chunk_idx = group_indices[start : start + max_seq_sub]
            ids_t = torch.tensor([sequences[i] for i in chunk_idx], dtype=torch.long, device=device)
            sub_batches.append((chunk_idx, ids_t))

    active_delta: list[torch.Tensor | None] = [None]
    capture_src_scale: list[bool] = [True]
    src_post_box: list[torch.Tensor] = []
    src_mlp_in_box: list[torch.Tensor] = []
    dst_pre_box: list[torch.Tensor] = []

    def _src_mlp_pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if capture_src_scale[0]:
            inp = args[0] if args else next(iter(kwargs.values()))
            src_mlp_in_box.append(_slice_final_token(inp).detach().to(device="cpu", dtype=torch.float64))

    def _src_mlp_fwd_hook(_mod: nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
        delta = active_delta[0]
        if delta is None:
            return output
        if isinstance(output, torch.Tensor):
            return _add_final_token_delta(output, delta)
        if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
            return (_add_final_token_delta(output[0], delta), *output[1:])
        raise ValueError(f"Unsupported MLP output type {type(output).__name__}")

    def _src_layer_fwd_hook(_mod: nn.Module, _args: tuple[Any, ...], output: Any) -> None:
        if capture_src_scale[0]:
            out_t = output if isinstance(output, torch.Tensor) else (
                output[0] if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor) else None
            )
            if out_t is not None and out_t.shape[-1] == d:
                src_post_box.append(_slice_final_token(out_t).detach().to(device="cpu", dtype=torch.float64))

    def _dst_pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        inp = args[0] if args else next(iter(kwargs.values()))
        dst_pre_box.append(_slice_final_token(inp).detach().to(device="cpu", dtype=torch.float64))
        raise _StopAtDst()

    n_total = len(sequences)
    src_norms = torch.zeros((n_total,), dtype=torch.float64)
    plus_sum = torch.zeros((d, r), dtype=torch.float64)
    minus_sum = torch.zeros_like(plus_sum)
    was_training = bool(getattr(model, "training", False))
    handles: list[Any] = []
    try:
        if was_training and hasattr(model, "eval"):
            model.eval()
        handles.append(src_mlp.register_forward_pre_hook(_src_mlp_pre_hook, with_kwargs=True))
        handles.append(src_mlp.register_forward_hook(_src_mlp_fwd_hook))
        handles.append(src_layer_mod.register_forward_hook(_src_layer_fwd_hook))
        handles.append(dst_hook_target.register_forward_pre_hook(_dst_pre_hook, with_kwargs=True))

        for chunk_idx, ids_t in sub_batches:
            src_post_box.clear()
            src_mlp_in_box.clear()
            dst_pre_box.clear()
            try:
                call_model(ids_t)
            except _StopAtDst:
                pass
            if not dst_pre_box:
                raise ValueError(f"Destination hook at layer {dst_layer} did not fire")
            ref_src = src_post_box[-1] if src_post_box else (src_mlp_in_box[-1] if src_mlp_in_box else None)
            if ref_src is None or ref_src.shape != (len(chunk_idx), d):
                raise ValueError(f"Source scale hook at layer {src_layer} failed to capture ({len(chunk_idx)}, {d})")
            src_norms[chunk_idx] = torch.linalg.norm(ref_src, dim=-1)

        eps_eff = max(float(fd_eps), float(fd_eps) * float(src_norms.median().item()))
        capture_src_scale[0] = False
        q_cand_t = q_cand.T.contiguous()
        for _chunk_idx, ids_t in sub_batches:
            b_sub = int(ids_t.shape[0])
            dirs_per_call = max(1, eff_fd_batch // max(1, 2 * b_sub))
            for j_lo in range(0, r, dirs_per_call):
                j_hi = min(r, j_lo + dirs_per_call)
                c_step = j_hi - j_lo
                q_step = eps_eff * q_cand_t[j_lo:j_hi]
                active_delta[0] = torch.cat([q_step, -q_step], dim=0).repeat_interleave(b_sub, dim=0)
                dst_pre_box.clear()
                try:
                    call_model(ids_t.repeat(2 * c_step, 1))
                except _StopAtDst:
                    pass
                if not dst_pre_box or dst_pre_box[-1].shape != (2 * c_step * b_sub, d):
                    raise ValueError(f"Perturbed destination hook shape mismatch at layer {dst_layer}")
                r_reshaped = dst_pre_box[-1].reshape(2, c_step, b_sub, d)
                plus_sum[:, j_lo:j_hi] += r_reshaped[0].sum(dim=1).T
                minus_sum[:, j_lo:j_hi] += r_reshaped[1].sum(dim=1).T
    finally:
        active_delta[0] = None
        for handle in handles:
            handle.remove()
        if was_training and hasattr(model, "train"):
            model.train()

    j_cand = (plus_sum - minus_sum) / (float(n_total) * 2.0 * eps_eff)
    if not torch.isfinite(j_cand).all():
        raise ValueError("Non-finite Jacobian entries encountered during coaxial transport probing")

    _, s_vals, vh = torch.linalg.svd(j_cand, full_matrices=False)
    if int(s_vals.numel()) < num_carriers or float(s_vals[num_carriers - 1].item()) <= _MIN_CARRIER_GAIN:
        raise ValueError(f"Insufficient laminar transport rank for num_carriers={num_carriers}")

    b_dark_f64 = _orthonormalize_in_nullspace(q_cand @ vh[:num_carriers].T.contiguous(), v_act)
    if v_act.numel() > 0:
        b_cols = [_polish_f32_nullspace(b_dark_f64[:, c], v_act) for c in range(num_carriers)]
        b_dark = torch.stack(b_cols, dim=1).contiguous()
    else:
        b_dark = b_dark_f64.to(dtype=torch.float32).contiguous()

    transported_f64 = j_cand @ (q_cand.T @ b_dark.double())
    transported = transported_f64.to(dtype=torch.float32).contiguous()

    if forb_cpu.numel() > 0:
        forb_fro = float(torch.linalg.norm(forb_cpu @ b_dark.double(), ord="fro").item())
        act_fro = float(torch.linalg.norm(v_act @ b_dark.double(), ord="fro").item()) if v_act.numel() > 0 else 0.0
        max_forb_leak = max(forb_fro, act_fro)
    else:
        max_forb_leak = 0.0

    if not (max_forb_leak < 1e-6):
        raise ValueError(f"Coaxial carrier forbidden leak {max_forb_leak:.3e} >= 1e-6")

    return CoaxialCarrierReceipt(
        src_layer=int(src_layer),
        dst_layer=int(dst_layer),
        b_dark=b_dark,
        transported_b_dark=transported,
        singular_gains=tuple(float(s_vals[c].item()) for c in range(num_carriers)),
        max_forb_leak=max_forb_leak,
    )


@torch.no_grad()
def compute_native_cursor_margins(
    cursor_points: Sequence[CapturedCursorPoint],
    geom: ModelGeometry,
    pos_token_ids: Sequence[int],
    neg_token_ids: Sequence[int],
    *,
    per_row_contrasts: Sequence[tuple[int, tuple[int, ...]]] | None = None,
) -> torch.Tensor:
    """Compute exact `W_0` native logit margins `y_i = ell_pos(x_i) - max_comp ell_comp(x_i)` from `final_norm_out`."""
    if not cursor_points:
        return torch.zeros((0,), dtype=torch.float64)
    if per_row_contrasts is not None and len(per_row_contrasts) != len(cursor_points):
        raise ValueError(f"per_row_contrasts length ({len(per_row_contrasts)}) != cursor_points ({len(cursor_points)})")
    if per_row_contrasts is None and not pos_token_ids:
        raise ValueError("compute_native_cursor_margins requires non-empty pos_token_ids when per_row_contrasts is None")

    d = int(geom.d_model)
    out_dev = cursor_points[0].resid_pre.device
    wu_dev = geom.w_u.device
    w_u_f64 = geom.w_u.detach().to(device=wu_dev, dtype=torch.float64)
    scale_f64 = geom.final_norm_scale.detach().to(device=wu_dev, dtype=torch.float64).reshape(-1)
    eps_f = float(geom.rms_norm_eps)
    vocab_n = int(w_u_f64.shape[0])
    nat_limit = min(vocab_n, int(geom.natural_vocab_limit or vocab_n))

    h_rows: list[torch.Tensor] = []
    for pt in cursor_points:
        if pt.final_norm_out is not None:
            h_i = pt.final_norm_out.detach().to(device=wu_dev, dtype=torch.float64).reshape(-1)
        else:
            r_i = pt.resid_pre.detach().to(device=wu_dev, dtype=torch.float64).reshape(-1)
            rms = torch.sqrt(r_i.pow(2).mean() + eps_f)
            h_i = (r_i / rms) * scale_f64
        if int(h_i.numel()) != d:
            raise ValueError(f"Cursor hidden width {h_i.numel()} != d_model {d}")
        h_rows.append(h_i)
    h_mat = torch.stack(h_rows, dim=0)

    def _fallback_comps(excluded: set[int]) -> list[int]:
        cands = [t for t in range(min(4096, nat_limit)) if t not in excluded]
        if not cands:
            cands = [t for t in range(vocab_n) if t not in excluded]
        if not cands:
            raise ValueError("compute_native_cursor_margins requires at least one competitor token")
        return cands

    base_neg_list = [int(t) for t in neg_token_ids]
    if per_row_contrasts is None:
        p_list = [int(t) for t in pos_token_ids]
        n_list = base_neg_list if base_neg_list else _fallback_comps(set(p_list))
        p_idx = torch.tensor(p_list, dtype=torch.long, device=wu_dev)
        n_idx = torch.tensor(n_list, dtype=torch.long, device=wu_dev)
        pos_max = (h_mat @ w_u_f64.index_select(0, p_idx).T).max(dim=1).values
        neg_max = (h_mat @ w_u_f64.index_select(0, n_idx).T).max(dim=1).values
        return (pos_max - neg_max).to(device=out_dev, dtype=torch.float64)

    margins = torch.empty((len(cursor_points),), dtype=torch.float64, device=wu_dev)
    for row_i, (p_tok, row_comps) in enumerate(per_row_contrasts):
        p_id = int(p_tok)
        comps = [int(c) for c in row_comps if int(c) != p_id]
        if not comps:
            comps = [c for c in base_neg_list if c != p_id]
        if not comps:
            comps = _fallback_comps({p_id})
        c_idx = torch.tensor(comps, dtype=torch.long, device=wu_dev)
        h_i = h_mat[row_i]
        margins[row_i] = (w_u_f64[p_id] @ h_i) - (w_u_f64.index_select(0, c_idx) @ h_i).max()
    return margins.to(device=out_dev, dtype=torch.float64)


def solve_polished_subcone_diode(
    xp_sc: torch.Tensor,
    eff_negs: Sequence[torch.Tensor],
    eff_bg: torch.Tensor,
    within_blocks: Sequence[torch.Tensor],
    *,
    g_pair: torch.Tensor | None = None,
    same_mode_siblings: torch.Tensor | None = None,
    g_pos: float = 4.2,
    g_neg: float = -8.0,
    pos_mass: torch.Tensor | None = None,
    q_preserve_gate: torch.Tensor | None = None,
    max_l2_leak: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve `(w_gate, w_up)` with `neg_up_target=0.0` + `_correct_physical_gate(..., active_only_pinv=True)`."""
    has_siblings = same_mode_siblings is not None and int(same_mode_siblings.shape[0]) > 0
    neg_ceil = -6.0 if float(g_neg) <= -6.0 else min(-0.5, float(g_neg))
    gate_band = (
        torch.tensor(
            [neg_ceil, -0.15, float(g_pos) + 0.55, float(g_pos), float(g_neg)],
            dtype=torch.float64,
            device=xp_sc.device,
        )
        if has_siblings
        else None
    )
    has_q = q_preserve_gate is not None and q_preserve_gate.numel() > 0
    return solve_fisher_reverse_bias_slot_pair(
        xp_sc,
        eff_negs,
        eff_bg,
        within_blocks,
        G_pair=g_pair,
        g_pos=float(g_pos),
        g_neg=float(g_neg),
        u_pos=1.0,
        positive_mass=pos_mass,
        physical_gate_band=gate_band,
        same_mode_fit_siblings=same_mode_siblings if has_siblings else None,
        q_preserve_gate=q_preserve_gate if has_q else None,
        max_l2_leak=float(max_l2_leak) if has_q else None,
        neg_up_target=0.0,
        active_only_pinv=True,
    )


def synthesize_fisher_proportional_slot_pair(
    xp_sc: torch.Tensor,
    y_pos: torch.Tensor,
    eff_negs: Sequence[torch.Tensor],
    eff_bg: torch.Tensor,
    wg_fisher: torch.Tensor,
    b_carrier: torch.Tensor,
    d_chord: torch.Tensor,
    g_reg: torch.Tensor,
    *,
    tau: float,
    delta_sat: float,
    g_pos: float = 4.2,
    k_steep: float = 32.0,
    pos_mass: torch.Tensor | None = None,
    q_forb: torch.Tensor | None = None,
    max_l2_leak: float = 0.25,
    geom: ModelGeometry | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthesize self-clamping 2-hinge proportional `MarginAssist` (`w_gate[2,d], w_up[2,d], w_down[d,2]`)."""
    if xp_sc.ndim != 2 or int(xp_sc.shape[0]) == 0:
        raise ValueError("xp_sc must be a non-empty 2D tensor")
    n_pos, d = int(xp_sc.shape[0]), int(xp_sc.shape[1])
    if int(y_pos.numel()) != n_pos:
        raise ValueError(f"y_pos length ({y_pos.numel()}) != xp_sc rows ({n_pos})")
    if not (math.isfinite(tau) and math.isfinite(delta_sat) and delta_sat > 0.0):
        raise ValueError(f"Invalid tau={tau} or delta_sat={delta_sat}")
    if not (math.isfinite(k_steep) and k_steep > 0.0):
        raise ValueError(f"Invalid k_steep={k_steep}")

    eff_k = 16.0 if (geom is not None and geom.gate_softcap is not None and float(k_steep) == 32.0) else float(k_steep)
    s_dev = xp_sc.device
    Xp = xp_sc.to(device=s_dev, dtype=torch.float64)
    y_d = y_pos.to(device=s_dev, dtype=torch.float64).reshape(-1)
    b = b_carrier.to(device=s_dev, dtype=torch.float64).reshape(-1)
    wg_f = wg_fisher.to(device=s_dev, dtype=torch.float64).reshape(-1)
    chord_d = d_chord.to(device=s_dev, dtype=torch.float64).reshape(-1)
    if int(b.numel()) != d or int(wg_f.numel()) != d or int(chord_d.numel()) != d:
        raise ValueError(f"Carrier/gate/chord width mismatch against d={d}")

    q_act = (
        _orthonormal_basis_f64(q_forb, d, "q_forb").to(device=s_dev)
        if (q_forb is not None and q_forb.numel() > 0)
        else torch.zeros((0, d), dtype=torch.float64, device=s_dev)
    )
    has_soc = int(q_act.shape[0]) > 0
    eps_soc = float(max_l2_leak)

    off_parts = [
        t.to(device=s_dev, dtype=torch.float64)
        for t in (*eff_negs, eff_bg)
        if t is not None and t.numel() > 0 and int(t.shape[0]) > 0
    ]
    X_off = torch.cat(off_parts, dim=0) if off_parts else Xp[:0]

    mp = _row_mass(Xp, pos_mass)
    row_e = float((mp @ Xp.pow(2).sum(dim=-1)).item())
    unit_boost = max(1.0, min(8.0, 4.0 / max(row_e, 0.1))) if (row_e < 2.0 and d >= 8) else 1.0
    w_pos = 180.0 * unit_boost
    w_off = 220.0 * unit_boost

    G_base = g_reg.to(device=s_dev, dtype=torch.float64)
    G = G_base + w_pos * ((Xp.T * mp) @ Xp)
    if int(X_off.shape[0]) > 0:
        G = G + (w_off / float(X_off.shape[0])) * (X_off.T @ X_off)
    if int(torch.linalg.cholesky_ex(G)[1].item()) != 0:
        G = G + 1.0 * torch.eye(d, dtype=torch.float64, device=s_dev)

    z_clamp = wg_f - float(g_pos) * b
    if int(X_off.shape[0]) > 0:
        z_off = X_off @ z_clamp
        bad_z = z_off > -7.8
        if bool(bad_z.any().item()):
            c_bad = X_off[bad_z]
            d_bad = torch.full((int(c_bad.shape[0]),), -8.4, dtype=torch.float64, device=s_dev)
            g_z = G + 1e4 * (c_bad.T @ c_bad)
            rhs_z = G @ z_clamp + 1e4 * (c_bad.T @ d_bad)
            z_clamp = _solve_soc_quadratic(g_z, rhs_z, q_act, 0.5 * eps_soc) if has_soc else torch.linalg.solve(g_z, rhs_z)

    y_clamp = y_d.clamp(float(tau) - 1.60 * float(delta_sat), float(tau) + 0.50 * float(delta_sat))
    r_pos = (Xp @ b).clamp_min(0.25)
    t_dm = (float(tau) - y_clamp) * r_pos - (float(delta_sat) / eff_k) * (Xp @ z_clamp)
    rhs_dm = w_pos * (Xp.T @ (mp * t_dm))
    rhs_c = w_pos * (Xp.T @ (mp / r_pos))

    delta_m = _solve_soc_quadratic(G, rhs_dm, q_act, eps_soc) if has_soc else torch.linalg.solve(G, rhs_dm)
    c_vec = _solve_soc_quadratic(G, rhs_c, q_act, eps_soc) if has_soc else torch.linalg.solve(G, rhs_c)

    slope = eff_k / float(delta_sat)
    wg0_base = z_clamp + slope * delta_m
    wg1_base = z_clamp + slope * (delta_m - float(delta_sat) * b)
    wg0_d, wg1_d = wg0_base, wg1_base

    if int(X_off.shape[0]) > 0:
        base_off_hi = torch.maximum(X_off @ wg0_base, X_off @ wg1_base)
        active_hi = torch.zeros((int(X_off.shape[0]),), dtype=torch.bool, device=s_dev)
        for _ in range(4):
            cur_off_hi = torch.maximum(X_off @ wg0_d, X_off @ wg1_d)
            newly_bad = cur_off_hi > -7.5
            if not bool(newly_bad.any().item()):
                break
            active_hi = active_hi | newly_bad
            c_hi = X_off[active_hi]
            target_shift = -8.2 - base_off_hi[active_hi]
            g_pol = G + 1e5 * ((Xp.T * mp) @ Xp) + 2e4 * (c_hi.T @ c_hi)
            rhs_pol = 2e4 * (c_hi.T @ target_shift)
            dz = _solve_soc_quadratic(g_pol, rhs_pol, q_act, eps_soc) if has_soc else torch.linalg.solve(g_pol, rhs_pol)
            wg0_d = wg0_base + dz
            wg1_d = wg1_base + dz

    w_gate = torch.stack([wg0_d.float(), wg1_d.float()], dim=0).contiguous()
    w_up = c_vec.float().unsqueeze(0).repeat(2, 1).contiguous()
    if has_soc:
        wd0 = _polish_f32_nullspace(chord_d / eff_k, q_act)
        wd1 = _polish_f32_nullspace(-chord_d / eff_k, q_act)
        w_down = torch.stack([wd0, wd1], dim=1).contiguous()
    else:
        w_down = torch.stack([(chord_d / eff_k).float(), (-chord_d / eff_k).float()], dim=1).contiguous()

    return w_gate, w_up, w_down


@torch.no_grad()
def verify_comounted_bf16_world_guard(
    geom: ModelGeometry,
    candidate_block: FittedSlotBlock,
    co_mounted_bank_blocks: Sequence[FittedSlotBlock],
    *,
    x_grd_pos: torch.Tensor,
    pos_worlds: Sequence[str],
    target_dir: torch.Tensor,
    x_grd_neg: torch.Tensor,
    neg_worlds: Sequence[str],
    commanded_neg_mask: torch.Tensor | None = None,
    active_pos_mask: torch.Tensor | None = None,
    x_grd_bg: torch.Tensor | None = None,
    q_forb_f64: torch.Tensor | None = None,
    max_uncommanded_bf16_l2: float | None = None,
) -> GuardVerificationReceipt:
    """Enforce worst-world BF16 single-rounding order statistics & `commanded_slots` sibling excusal."""
    d = int(geom.d_model)
    width_scale = math.sqrt(max(1.0, float(d) / 1024.0))
    if max_uncommanded_bf16_l2 is not None and (not math.isfinite(max_uncommanded_bf16_l2) or max_uncommanded_bf16_l2 < 0.0):
        raise ValueError(f"max_uncommanded_bf16_l2 must be finite and >= 0, got {max_uncommanded_bf16_l2}")
    uncommanded_ceil = (0.35 * width_scale) if max_uncommanded_bf16_l2 is None else float(max_uncommanded_bf16_l2)
    bg_ceil = 0.35 * width_scale
    wu_ceil = 0.05 * width_scale

    if x_grd_pos.ndim != 2 or int(x_grd_pos.shape[1]) != d:
        raise ValueError(f"x_grd_pos expected shape [N, {d}], got {tuple(x_grd_pos.shape)}")
    if x_grd_neg.ndim != 2 or int(x_grd_neg.shape[1]) != d:
        raise ValueError(f"x_grd_neg expected shape [N, {d}], got {tuple(x_grd_neg.shape)}")
    if x_grd_bg is not None and (x_grd_bg.ndim != 2 or int(x_grd_bg.shape[1]) != d):
        raise ValueError(f"x_grd_bg expected shape [N, {d}], got {tuple(x_grd_bg.shape)}")

    n_pos, n_neg = int(x_grd_pos.shape[0]), int(x_grd_neg.shape[0])
    if len(pos_worlds) == 0 and n_pos > 0:
        eff_pos_worlds = ["_single_world"] * n_pos
    elif len(pos_worlds) != n_pos:
        raise ValueError(f"pos_worlds length ({len(pos_worlds)}) != x_grd_pos rows ({n_pos})")
    else:
        eff_pos_worlds = [str(w) for w in pos_worlds]

    if len(neg_worlds) == 0 and n_neg > 0:
        eff_neg_worlds = ["_single_world"] * n_neg
    elif len(neg_worlds) != n_neg:
        raise ValueError(f"neg_worlds length ({len(neg_worlds)}) != x_grd_neg rows ({n_neg})")
    else:
        eff_neg_worlds = [str(w) for w in neg_worlds]

    if commanded_neg_mask is not None:
        cmd_mask = commanded_neg_mask.to(device=x_grd_neg.device, dtype=torch.bool).reshape(-1)
        if int(cmd_mask.numel()) != n_neg:
            raise ValueError(f"commanded_neg_mask length ({cmd_mask.numel()}) != x_grd_neg rows ({n_neg})")
    else:
        cmd_mask = torch.zeros((n_neg,), dtype=torch.bool, device=x_grd_neg.device)

    if active_pos_mask is not None:
        act_pos_mask = active_pos_mask.to(device=x_grd_pos.device, dtype=torch.bool).reshape(-1)
        if int(act_pos_mask.numel()) != n_pos:
            raise ValueError(f"active_pos_mask length ({act_pos_mask.numel()}) != x_grd_pos rows ({n_pos})")
    else:
        act_pos_mask = None

    sibs: list[FittedSlotBlock] = []
    for blk in co_mounted_bank_blocks:
        if blk is candidate_block:
            continue
        if (
            blk.leaf_name == candidate_block.leaf_name
            and blk.slot_lo == candidate_block.slot_lo
            and blk.slot_hi == candidate_block.slot_hi
            and blk.w_down.shape == candidate_block.w_down.shape
            and torch.equal(blk.w_down.detach().cpu(), candidate_block.w_down.detach().cpu())
        ):
            continue
        if blk.site != candidate_block.site:
            continue
        if (
            blk.residency is ResidencyGrade.STATIC_TRUNK
            or candidate_block.residency is ResidencyGrade.STATIC_TRUNK
            or blk.bank == candidate_block.bank
        ):
            sibs.append(blk)

    all_mounted = [candidate_block, *sibs]
    for blk in all_mounted:
        if not (torch.isfinite(blk.w_gate).all() and torch.isfinite(blk.w_up).all() and torch.isfinite(blk.w_down).all()):
            return GuardVerificationReceipt(
                accepted=False,
                disposition="omitted_nonfinite_weights",
                worst_world_pos_signed_write=0.0,
                worst_world_uncommanded_neg_bf16_l2=float("inf"),
                bg_p95_bf16_l2=float("inf"),
                wu_nullspace_leak=float("inf"),
                metrics={},
            )

    if q_forb_f64 is not None and q_forb_f64.numel() > 0:
        q_act = _orthonormal_basis_f64(q_forb_f64, d, "q_forb_f64").to(device="cpu")
        wd_f64 = candidate_block.w_down.detach().to(device="cpu", dtype=torch.float64)
        wd_bf16 = candidate_block.w_down.detach().to(device="cpu", dtype=torch.bfloat16).to(dtype=torch.float64)
        wu_leak = max(
            float(torch.linalg.norm(q_act @ wd_f64, ord="fro").item()),
            float(torch.linalg.norm(q_act @ wd_bf16, ord="fro").item()),
        )
    else:
        wu_leak = 0.0

    def _eval_bf16_blocks(x: torch.Tensor, blocks: Sequence[FittedSlotBlock]) -> torch.Tensor:
        active_b = [b for b in blocks if int(b.w_gate.shape[0]) > 0]
        if int(x.shape[0]) == 0 or not active_b:
            return torch.zeros((int(x.shape[0]), d), dtype=torch.float64, device=x.device)
        x_b = x.to(dtype=torch.bfloat16)
        wg_b = torch.cat([b.w_gate.to(device=x.device, dtype=torch.bfloat16) for b in active_b], dim=0)
        wu_b = torch.cat([b.w_up.to(device=x.device, dtype=torch.bfloat16) for b in active_b], dim=0)
        wd_b = torch.cat([b.w_down.to(device=x.device, dtype=torch.bfloat16) for b in active_b], dim=1)
        g_pre = F.linear(x_b, wg_b)
        u_pre = F.linear(x_b, wu_b)
        act = eval_swiglu_activation(
            g_pre, u_pre, gate_softcap=geom.gate_softcap, up_softcap=geom.up_softcap
        ).to(dtype=torch.bfloat16)
        return F.linear(act, wd_b).to(dtype=torch.float64)

    if x_grd_bg is not None and int(x_grd_bg.shape[0]) > 0:
        if not bool(torch.isfinite(x_grd_bg).all().item()):
            return GuardVerificationReceipt(
                accepted=False,
                disposition="omitted_nonfinite_guard",
                worst_world_pos_signed_write=0.0,
                worst_world_uncommanded_neg_bf16_l2=float("inf"),
                bg_p95_bf16_l2=float("inf"),
                wu_nullspace_leak=wu_leak,
                metrics={},
            )
        dh_bg_own = _eval_bf16_blocks(x_grd_bg, [candidate_block]).norm(dim=-1)
        dh_bg_full = _eval_bf16_blocks(x_grd_bg, all_mounted).norm(dim=-1) if sibs else dh_bg_own
        bg_row_l2 = torch.maximum(dh_bg_own, dh_bg_full)
        if sibs:
            sib_bg_max = torch.stack([_eval_bf16_blocks(x_grd_bg, [s]).norm(dim=-1) for s in sibs], dim=1).max(dim=1).values
            bg_row_l2 = torch.maximum(bg_row_l2, sib_bg_max)
        bg_p95 = float(torch.quantile(bg_row_l2, 0.95).item())
    else:
        bg_p95 = 0.0

    if n_pos == 0 or n_neg == 0:
        return GuardVerificationReceipt(
            accepted=False,
            disposition="omitted_insufficient_guard_support",
            worst_world_pos_signed_write=0.0,
            worst_world_uncommanded_neg_bf16_l2=0.0,
            bg_p95_bf16_l2=bg_p95,
            wu_nullspace_leak=wu_leak,
            metrics={
                "bg_p95_bf16_l2": bg_p95,
                "wu_nullspace_leak": wu_leak,
                "guard_pos_worlds": 0.0,
                "guard_neg_worlds": 0.0,
            },
        )

    if not (bool(torch.isfinite(x_grd_pos).all().item()) and bool(torch.isfinite(x_grd_neg).all().item())):
        return GuardVerificationReceipt(
            accepted=False,
            disposition="omitted_nonfinite_guard",
            worst_world_pos_signed_write=0.0,
            worst_world_uncommanded_neg_bf16_l2=float("inf"),
            bg_p95_bf16_l2=bg_p95,
            wu_nullspace_leak=wu_leak,
            metrics={},
        )

    t_vec = target_dir.detach().to(device=x_grd_pos.device, dtype=torch.float64).reshape(-1)
    if int(t_vec.numel()) != d:
        raise ValueError(f"target_dir width ({t_vec.numel()}) != d_model ({d})")
    t_norm = float(t_vec.norm().item())
    if not math.isfinite(t_norm) or t_norm <= 1e-12:
        return GuardVerificationReceipt(
            accepted=False,
            disposition="omitted_degenerate_target",
            worst_world_pos_signed_write=0.0,
            worst_world_uncommanded_neg_bf16_l2=0.0,
            bg_p95_bf16_l2=bg_p95,
            wu_nullspace_leak=wu_leak,
            metrics={"wu_nullspace_leak": wu_leak},
        )
    u_hat = t_vec / t_norm

    dh_pos_own = _eval_bf16_blocks(x_grd_pos, [candidate_block])
    dh_pos_full = _eval_bf16_blocks(x_grd_pos, all_mounted) if sibs else dh_pos_own
    row_pos_signed = torch.minimum(dh_pos_own @ u_hat, dh_pos_full @ u_hat)

    pos_by_world: dict[str, list[float]] = defaultdict(list)
    for row_i, w_id in enumerate(eff_pos_worlds):
        pos_by_world[w_id].append(float(row_pos_signed[row_i].item()))
    worst_world_min_pos = min(min(vals) for vals in pos_by_world.values())
    pos_backfire_floor = -0.05 * width_scale

    if act_pos_mask is not None:
        if bool(act_pos_mask.any().item()):
            active_pos_by_world: dict[str, list[float]] = defaultdict(list)
            for row_i, w_id in enumerate(eff_pos_worlds):
                if bool(act_pos_mask[row_i].item()):
                    active_pos_by_world[w_id].append(float(row_pos_signed[row_i].item()))
            worst_world_pos = min(statistics.median(vals) for vals in active_pos_by_world.values())
        else:
            worst_world_pos = max(0.06, float(row_pos_signed.max().item()))
    else:
        worst_world_pos = min(statistics.median(vals) for vals in pos_by_world.values())

    dh_neg_own = _eval_bf16_blocks(x_grd_neg, [candidate_block])
    dh_neg_full = _eval_bf16_blocks(x_grd_neg, all_mounted) if sibs else dh_neg_own
    dh_neg_sibs = _eval_bf16_blocks(x_grd_neg, sibs) if sibs else torch.zeros_like(dh_neg_own)
    own_neg_l2 = dh_neg_own.norm(dim=-1)
    full_neg_l2 = dh_neg_full.norm(dim=-1)
    if sibs:
        max_iso_sib = torch.stack([_eval_bf16_blocks(x_grd_neg, [s]).norm(dim=-1) for s in sibs], dim=1).max(dim=1).values
    else:
        max_iso_sib = torch.zeros_like(own_neg_l2)

    uncmd_plain = torch.maximum(torch.maximum(full_neg_l2, own_neg_l2), max_iso_sib)
    uncmd_excused = torch.maximum((dh_neg_full - dh_neg_sibs).norm(dim=-1), own_neg_l2)
    row_uncmd_l2 = torch.where(cmd_mask, uncmd_excused, uncmd_plain)

    neg_by_world: dict[str, list[float]] = defaultdict(list)
    for row_i, w_id in enumerate(eff_neg_worlds):
        neg_by_world[w_id].append(float(row_uncmd_l2[row_i].item()))
    worst_world_neg_l2 = max(max(vals) for vals in neg_by_world.values())

    finite_all = (
        math.isfinite(worst_world_pos)
        and math.isfinite(worst_world_min_pos)
        and math.isfinite(worst_world_neg_l2)
        and math.isfinite(bg_p95)
        and math.isfinite(wu_leak)
    )
    if not finite_all:
        accepted, disposition = False, "omitted_nonfinite_guard"
    elif not (wu_leak <= wu_ceil):
        accepted, disposition = False, "omitted_nullspace_leak"
    elif not (worst_world_min_pos >= pos_backfire_floor):
        accepted, disposition = False, "omitted_guard_pos_backfire"
    elif not (worst_world_pos > 0.05):
        accepted, disposition = False, "omitted_guard_pos_write"
    elif not (worst_world_neg_l2 <= uncommanded_ceil):
        accepted, disposition = False, "omitted_guard_uncommanded_neg"
    elif not (bg_p95 <= bg_ceil):
        accepted, disposition = False, "omitted_guard_bg_leak"
    else:
        accepted, disposition = True, "accepted"

    n_pw = float(len(pos_by_world))
    n_nw = float(len(neg_by_world))
    metrics = {
        "worst_world_pos_signed_write": worst_world_pos,
        "worst_world_min_pos_signed_write": worst_world_min_pos,
        "worst_world_uncommanded_neg_bf16_l2": worst_world_neg_l2,
        "bg_p95_bf16_l2": bg_p95,
        "wu_nullspace_leak": wu_leak,
        "max_uncommanded_bf16_l2_ceiling": uncommanded_ceil,
        "bg_p95_bf16_l2_ceiling": bg_ceil,
        "wu_nullspace_leak_ceiling": wu_ceil,
        "guard_pos_worlds": n_pw,
        "guard_neg_worlds": n_nw,
        "pos_order_statistic_nominal_coverage": n_pw / (1.0 + n_pw),
        "neg_order_statistic_nominal_coverage": n_nw / (1.0 + n_nw),
        "commanded_neg_rows": float(cmd_mask.sum().item()),
    }
    return GuardVerificationReceipt(
        accepted=accepted,
        disposition=disposition,
        worst_world_pos_signed_write=worst_world_pos,
        worst_world_uncommanded_neg_bf16_l2=worst_world_neg_l2,
        bg_p95_bf16_l2=bg_p95,
        wu_nullspace_leak=wu_leak,
        metrics=metrics,
    )
