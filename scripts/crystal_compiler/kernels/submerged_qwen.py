"""Station B3: Dynamic `ModePlan:*` parrot-head cloak, `TwinPostureBrake`, & `NoPE` relational bridge."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import inspect
import math
from typing import Any

import torch
import torch.nn.functional as F

from mech_interp.circuit_gpu_fitter.fisher.subcones import (
    _orthonormal_basis_f64,
    _polish_f32_nullspace,
    _project_out_f64,
    construct_stiefel_chordal_frame,
    solve_fisher_reverse_bias_slot_pair,
)
from mech_interp.circuit_gpu_fitter.transport.relational_bridge import _resolve_gqa_geometry, fit_relational_bridge
from mech_interp.circuit_gpu_fitter.transport.types import RelationalMatchPair, SwiGLUCoefficients
from mech_interp.model_hooks import _get_layers, inspect_hf_norm_spec

from ..adapters.base import (
    CursorCaptureQuery,
    FittedSlotBlock,
    ModelGeometry,
    StaticWeightEdit,
    eval_swiglu_activation,
)
from ..adapters.qwen import QwenArchAdapter, _unwrap_qwen_backbone
from ..optics import ResidencyGrade
from ..tape import EpisodeTape, RelationalSpanBinding, SiteCoord

_FISHER_HAS_NEG_UP_TARGET: bool = (
    "neg_up_target" in inspect.signature(solve_fisher_reverse_bias_slot_pair).parameters
)


def _resolve_decoder_layers(model: Any) -> Any:
    try:
        return _get_layers(model)
    except Exception:
        _, layers, _ = _unwrap_qwen_backbone(model)
        return layers


def _extract_gqa_components(
    model: Any, geom: ModelGeometry, gqa_layer: int
) -> tuple[
    Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, int, bool,
]:
    layers = _resolve_decoder_layers(model)
    if isinstance(gqa_layer, bool) or not isinstance(gqa_layer, int) or not (0 <= gqa_layer < len(layers)):
        raise ValueError(f"gqa_layer={gqa_layer!r} out of range [0, {len(layers)})")
    block = layers[gqa_layer]
    attn = getattr(block, "self_attn", None)
    if attn is None:
        raise ValueError(f"layers[{gqa_layer}] does not expose self_attn")

    wq = attn.q_proj.weight.detach().cpu().to(dtype=torch.float64)
    wk = attn.k_proj.weight.detach().cpu().to(dtype=torch.float64)
    wv = attn.v_proj.weight.detach().cpu().to(dtype=torch.float64)
    wo = attn.o_proj.weight.detach().cpu().to(dtype=torch.float64)

    d = int(wq.shape[1])
    if d != geom.d_model or int(wk.shape[1]) != d or int(wv.shape[1]) != d or int(wo.shape[0]) != d:
        raise ValueError(f"self_attn projection width mismatch against d_model={geom.d_model}")

    hd, rotary_factor = _resolve_gqa_geometry(model, attn, int(wo.shape[1]))
    if int(wo.shape[1]) < hd or int(wo.shape[1]) % hd != 0 or int(wk.shape[0]) < hd or int(wk.shape[0]) % hd != 0:
        raise ValueError(f"Attention projections incompatible with head_dim={hd}")
    num_q_h, num_kv_h = int(wo.shape[1]) // hd, int(wk.shape[0]) // hd
    if num_q_h < num_kv_h or num_q_h % num_kv_h != 0:
        raise ValueError(f"Invalid GQA head counts num_q_h={num_q_h}, num_kv_h={num_kv_h}")
    if int(wq.shape[0]) not in (num_q_h * hd, 2 * num_q_h * hd):
        raise ValueError(f"Unsupported q_proj shape {tuple(wq.shape)} for num_q_h={num_q_h}, hd={hd}")
    has_interleaved_gate = int(wq.shape[0]) == 2 * num_q_h * hd

    if rotary_factor <= 0.0:
        rot_d = 0
    elif rotary_factor >= 1.0:
        raise ValueError(f"partial_rotary_factor={rotary_factor} leaves zero NoPE passthrough dimensions")
    else:
        rot_exact = hd * rotary_factor
        rot_d = int(round(rot_exact)) if abs(rot_exact - round(rot_exact)) < 1e-6 else int(rot_exact)
        if hd >= 2:
            rot_d = max(1, min(hd - 1, rot_d))
    if rot_d >= hd:
        raise ValueError(f"Invalid NoPE slice rot_d={rot_d} for head_dim={hd}")

    params = list(model.parameters())
    dev = params[0].device if params else torch.device("cpu")
    _, gamma_in_t, _ = inspect_hf_norm_spec(getattr(block, "input_layernorm", None), d, dev, model=model)
    _, q_norm_t, _ = inspect_hf_norm_spec(getattr(attn, "q_norm", None), hd, dev, model=model)
    _, k_norm_t, _ = inspect_hf_norm_spec(getattr(attn, "k_norm", None), hd, dev, model=model)
    return (
        layers, wq, wk, wv, wo,
        gamma_in_t.detach().cpu().double(),
        q_norm_t.detach().cpu().double(),
        k_norm_t.detach().cpu().double(),
        hd, rot_d, num_q_h, num_kv_h, has_interleaved_gate,
    )


def _fit_zero_neg_up_carrier(
    x_pos: torch.Tensor,
    eff_negs: Sequence[torch.Tensor],
    eff_bg: torch.Tensor,
    g_pair: torch.Tensor | None,
    *,
    u_pos: float = 1.0,
) -> torch.Tensor:
    """Solve `w_up` with `(x_pos @ w_up).mean() == u_pos` and `0.0` target on negatives/background."""
    xp_d = x_pos.detach().cpu().double()
    n_p, d = int(xp_d.shape[0]), int(xp_d.shape[1])
    if n_p == 0:
        return torch.zeros(d, dtype=torch.float32)
    mu_p = xp_d.mean(dim=0)
    neg_rows = [t.detach().cpu().double() for t in (*eff_negs, eff_bg) if t is not None and t.numel() > 0]
    if not neg_rows:
        c_pos = F.normalize(mu_p, dim=0, eps=1e-12)
        return (c_pos * (u_pos / max(0.10, abs(float((mu_p @ c_pos).item()))))).float()

    xn_cat = torch.cat(neg_rows, dim=0)
    n_n = int(xn_cat.shape[0])
    scale = max(1e-6, float(xp_d.pow(2).sum().item()) / float(max(1, n_p * d)))
    g_mat = (36.0 * scale) * torch.eye(d, dtype=torch.float64) + (180.0 / float(n_p)) * (xp_d.T @ xp_d)
    if n_p > 1:
        xp_c = xp_d - mu_p.unsqueeze(0)
        g_mat = g_mat + (24.0 / float(n_p)) * (xp_c.T @ xp_c)
    if g_pair is not None:
        g_mat = g_mat + 45.0 * g_pair.detach().cpu().double()
    rhs = 180.0 * float(u_pos) * mu_p

    w_neg = torch.full((n_n,), 220.0 / float(n_n), dtype=torch.float64)
    w_neg_cap = (w_neg * 64.0).clamp_min(24.0)
    wu_d = torch.zeros(d, dtype=torch.float64)
    for step in range(5):
        wu_d = torch.linalg.solve(g_mat + (xn_cat.T * w_neg.unsqueeze(0)) @ xn_cat, rhs)
        if step < 4:
            bad = (xn_cat @ wu_d).abs() > 0.02
            if not bool(bad.any().item()):
                break
            w_neg = torch.where(bad, torch.minimum(w_neg * 3.4, w_neg_cap), w_neg)

    pos_mean = float((mu_p @ wu_d).item())
    if not math.isfinite(pos_mean) or abs(pos_mean) <= 1e-6:
        c_pos = F.normalize(mu_p, dim=0, eps=1e-12)
        return (c_pos * (u_pos / max(0.10, abs(float((mu_p @ c_pos).item()))))).float()
    gain = float(u_pos) / pos_mean
    return (wu_d * gain).float() if (0.15 <= gain <= 4.0) else wu_d.float()


def _solve_diode_slot_zero_neg_up(
    x_pos: torch.Tensor,
    eff_negs: Sequence[torch.Tensor],
    eff_bg: torch.Tensor,
    within_blocks: Sequence[torch.Tensor],
    *,
    g_pair: torch.Tensor | None = None,
    g_pos: float = 4.2,
    g_neg: float = -9.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    xp_f = x_pos.float()
    negs_f = [t.float() for t in eff_negs if t is not None and t.numel() > 0]
    bg_f = eff_bg.float()
    all_cat = torch.cat([xp_f, *negs_f, *([bg_f] if bg_f.numel() > 0 else [])], dim=0).double()
    msq_coord = float(all_cat.pow(2).mean().item()) if all_cat.numel() > 0 else 1.0
    common_kw: dict[str, Any] = {
        "G_pair": g_pair,
        "neg_weight": 160.0,
        "bg_weight": 45.0,
        "lam": max(1e-3, 55.0 * min(2.0, msq_coord)),
        "g_pos": g_pos,
        "g_neg": g_neg,
        "u_pos": 1.0,
        "irls_steps": 10,
        "irls_neg_thresh": -8.2,
        "irls_neg_mult": 3.2,
        "irls_bg_thresh": -8.2,
    }
    if _FISHER_HAS_NEG_UP_TARGET:
        common_kw["neg_up_target"] = 0.0
    w_blocks = [b.float() for b in within_blocks if b is not None and b.numel() > 0]
    gate_band = torch.tensor([-8.2, -4.0, 8.0, float(g_pos), float(g_neg)], dtype=torch.float64)
    try:
        wg, wu = solve_fisher_reverse_bias_slot_pair(xp_f, negs_f, bg_f, w_blocks, physical_gate_band=gate_band, **common_kw)
    except ValueError:
        wg, wu = solve_fisher_reverse_bias_slot_pair(xp_f, negs_f, bg_f, w_blocks, **common_kw)

    if not _FISHER_HAS_NEG_UP_TARGET:
        wu = _fit_zero_neg_up_carrier(x_pos, eff_negs, eff_bg, g_pair, u_pos=1.0)

    wg_d = wg.detach().cpu().double()
    xp_d = x_pos.detach().cpu().double()
    neg_tensors = [t.detach().cpu().double() for t in (*eff_negs, eff_bg) if t is not None and t.numel() > 0]
    if neg_tensors:
        xn_d = torch.cat(neg_tensors, dim=0)
        min_p, max_n = float((xp_d @ wg_d).min().item()), float((xn_d @ wg_d).max().item())
        if min_p > 0.05 and max_n < -0.05 and (max_n > -8.35 or min_p < 3.6):
            wg = (wg_d * min(60.0, max(1.0, -8.45 / max_n, 4.0 / min_p))).float()
    return wg.detach().cpu().float(), wu.detach().cpu().float()


def _polish_down_for_dtype(vec_f64: torch.Tensor, q_forb_f64: torch.Tensor, compute_dtype: str) -> torch.Tensor:
    col_f32 = _polish_f32_nullspace(vec_f64, q_forb_f64) if q_forb_f64.numel() > 0 else vec_f64.float()
    if q_forb_f64.numel() == 0 or compute_dtype != "bfloat16":
        return col_f32
    cur = col_f32.to(dtype=torch.bfloat16)
    res = q_forb_f64 @ cur.double()
    if float(res.norm().item()) <= 1e-7:
        return cur.float()
    d, r = int(vec_f64.numel()), int(q_forb_f64.shape[0])
    pos_inf = torch.tensor(float("inf"), dtype=torch.bfloat16)
    neg_inf = torch.tensor(float("-inf"), dtype=torch.bfloat16)
    order = torch.argsort(q_forb_f64.square().sum(dim=0), descending=True, stable=True)[: min(d, max(32, 4 * r))].tolist()
    base_bf16 = cur.clone()
    for _ in range(3):
        changed = False
        for j in order:
            b0, cj = base_bf16[j], cur[j]
            cv, wj, col = float(cj.double().item()), float(vec_f64[j].item()), q_forb_f64[:, j]
            best_b, best_obj = cj, float((res @ res).item()) + 1e-8 * (cv - wj) ** 2
            for cand in (torch.nextafter(b0, neg_inf), b0, torch.nextafter(b0, pos_inf)):
                if not torch.isfinite(cand) or cand.item() == cj.item():
                    continue
                cand_v = float(cand.double().item())
                new_res = res + (cand_v - cv) * col
                cand_obj = float((new_res @ new_res).item()) + 1e-8 * (cand_v - wj) ** 2
                if cand_obj + 1e-18 < best_obj:
                    best_obj, best_b = cand_obj, cand
            if best_b.item() != cj.item():
                res = res + (float(best_b.double().item()) - cv) * col
                cur[j] = best_b
                changed = True
        if not changed:
            break
    return cur.float()


def _compile_single_slot_chordal_block(
    geom: ModelGeometry,
    *,
    leaf_name: str,
    site: SiteCoord,
    bank: str,
    residency: ResidencyGrade,
    xp_cpu: torch.Tensor,
    rp_cpu: torch.Tensor,
    negs_cpu: Sequence[torch.Tensor],
    eff_bg: torch.Tensor,
    within_blocks: Sequence[torch.Tensor],
    target_dir: torch.Tensor,
    angle_rad: float,
    q_forb_f64: torch.Tensor,
    g_pair: torch.Tensor | None = None,
    extra_metrics: dict[str, float] | None = None,
) -> FittedSlotBlock:
    wg, wu = _solve_diode_slot_zero_neg_up(xp_cpu, negs_cpu, eff_bg, within_blocks, g_pair=g_pair)
    act_pos = eval_swiglu_activation(xp_cpu @ wg, xp_cpu @ wu, gate_softcap=geom.gate_softcap, up_softcap=geom.up_softcap)
    mean_act = float(act_pos.mean().item())
    if not (mean_act > 1e-4):
        raise ValueError(f"Non-positive SwiGLU activation mean={mean_act:.6g} for {leaf_name!r}")

    frame = construct_stiefel_chordal_frame(
        rp_cpu, target_dir, float(angle_rad), w_u_top_basis=q_forb_f64 if q_forb_f64.numel() > 0 else None
    )
    rad = frame.effective_radius if frame.effective_radius > 1e-12 else frame.residual_radius
    ang = frame.effective_angle_rad if frame.effective_radius > 1e-12 else frame.angle_rad
    chord_f64 = (
        frame.h_radial_hat * (rad * (math.cos(ang) - 1.0) / mean_act)
        + frame.v_tangent_hat * (rad * math.sin(ang) / mean_act)
    )
    d_col = _polish_down_for_dtype(chord_f64, q_forb_f64, geom.compute_dtype)
    quantized = QwenArchAdapter().quantize_slot_block(
        FittedSlotBlock(
            leaf_name=leaf_name,
            site=site,
            bank=bank,
            residency=residency,
            slot_lo=geom.base_intermediate_size,
            slot_hi=geom.base_intermediate_size + 1,
            w_gate=wg.reshape(1, geom.d_model),
            w_up=wu.reshape(1, geom.d_model),
            w_down=d_col.reshape(geom.d_model, 1).contiguous(),
            post_conv_calibrated=(geom.gate_softcap is not None),
        ),
        geom,
    )
    neg_all = [t for t in (*negs_cpu, eff_bg) if t is not None and t.numel() > 0]
    neg_cat = torch.cat(neg_all, dim=0) if neg_all else xp_cpu[:0]
    metrics: dict[str, float] = {
        "fit_pos_gate_min": float((xp_cpu @ quantized.w_gate.T).min().item()),
        "fit_neg_gate_max": float((neg_cat @ quantized.w_gate.T).max().item()) if neg_cat.numel() > 0 else -8.0,
        "wu_nullspace_leak": float((q_forb_f64 @ quantized.w_down.double()).norm().item()) if q_forb_f64.numel() > 0 else 0.0,
    }
    if extra_metrics:
        metrics.update(extra_metrics)
    return replace(quantized, metrics=metrics)


@torch.no_grad()
def rank_qwen_passthrough_copy_heads(
    model: Any,
    geom: ModelGeometry,
    gqa_layer: int,
    *,
    max_heads: int = 3,
) -> list[int]:
    """Rank Qwen3.5 `FullGqa` query heads by `NoPE` `[rotary_dim..head_dim)` copy singular energy x `||W_V||_F`."""
    if isinstance(max_heads, bool) or not isinstance(max_heads, int) or max_heads < 1:
        raise ValueError(f"max_heads must be >= 1, got {max_heads!r}")

    _layers, wq, wk, wv, _wo, gamma_in, q_norm, k_norm, hd, rot_d, num_q_h, num_kv_h, has_interleaved_gate = (
        _extract_gqa_components(model, geom, gqa_layer)
    )
    grp = num_q_h // num_kv_h
    k_slice_scale, q_slice_scale = k_norm[rot_d:hd].unsqueeze(1), q_norm[rot_d:hd].unsqueeze(1)

    k_pass_by_kv: list[torch.Tensor] = []
    v_norm_by_kv: list[float] = []
    for kv in range(num_kv_h):
        k_pass_by_kv.append(k_slice_scale * (wk[kv * hd + rot_d : (kv + 1) * hd] * gamma_in.unsqueeze(0)))
        v_norm_by_kv.append(float((wv[kv * hd : (kv + 1) * hd] * gamma_in.unsqueeze(0)).norm().clamp_min(1e-12).item()))

    scored: list[tuple[float, int]] = []
    for h in range(num_q_h):
        kv = h // grp
        q_base = h * (2 * hd if has_interleaved_gate else hd)
        q_rows = q_slice_scale * (wq[q_base + rot_d : q_base + hd] * gamma_in.unsqueeze(0))
        qk_mat = q_rows @ k_pass_by_kv[kv].T
        score = (max(0.0, float(torch.trace(qk_mat).item())) + float(qk_mat.norm().item())) * v_norm_by_kv[kv]
        scored.append((score, h))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [h for _, h in scored[: min(max_heads, num_q_h)]]


@torch.no_grad()
def synthesize_mode_plan_parrot_cloak_block(
    model: Any,
    geom: ModelGeometry,
    *,
    src_layer: int,
    gqa_layer: int,
    bank: str,
    x_parrot_pos: torch.Tensor,
    r_parrot_pos: torch.Tensor,
    x_off_and_select: Sequence[torch.Tensor],
    within_blocks: Sequence[torch.Tensor],
    max_heads: int = 3,
    angle_rad: float = 0.10,
    leaf_name: str = "plan_parrot_cloak",
) -> FittedSlotBlock:
    """Synthesize dynamic `ModePlan:*` OV-weighted pre-sigmoid copy-head cloak (`0` `sigma(1-sigma)` saturation loss)."""
    if isinstance(src_layer, bool) or not isinstance(src_layer, int) or not (0 <= src_layer < gqa_layer < geom.num_layers):
        raise ValueError(f"Expected 0 <= src_layer ({src_layer}) < gqa_layer ({gqa_layer}) < {geom.num_layers}")
    if x_parrot_pos.ndim != 2 or r_parrot_pos.ndim != 2 or int(x_parrot_pos.shape[0]) == 0:
        raise ValueError("x_parrot_pos and r_parrot_pos must be non-empty 2D tensors")
    if int(x_parrot_pos.shape[1]) != geom.d_model or int(r_parrot_pos.shape[1]) != geom.d_model:
        raise ValueError(f"Parrot positive tensors must have width d_model={geom.d_model}")

    _layers, wq, _wk, _wv, wo, gamma_in, _qn, _kn, hd, _rd, _nq, _nkv, has_interleaved_gate = (
        _extract_gqa_components(model, geom, gqa_layer)
    )
    top_heads = rank_qwen_passthrough_copy_heads(model, geom, gqa_layer, max_heads=max_heads)

    pullback_sum = torch.zeros(geom.d_model, dtype=torch.float64)
    for h in top_heads:
        ov_col_norms = wo[:, h * hd : (h + 1) * hd].norm(dim=0)
        gate_rows = wq[h * 2 * hd + hd : (h + 1) * 2 * hd] if has_interleaved_gate else wq[h * hd : (h + 1) * hd]
        pullback_sum = pullback_sum - ((ov_col_norms.unsqueeze(1) * gate_rows) * gamma_in.unsqueeze(0)).sum(dim=0)

    q_forb_f64 = (
        _orthonormal_basis_f64(geom.w_u_top_basis, geom.d_model, "w_u_top_basis")
        if geom.w_u_top_basis.numel() > 0
        else torch.zeros((0, geom.d_model), dtype=torch.float64)
    )
    target_dir = _project_out_f64(pullback_sum, q_forb_f64)
    if float(target_dir.norm().item()) <= 1e-12:
        raise ValueError("Degenerate OV-weighted gate pullback after ker(w_u_top_basis) projection")

    xp_cpu = x_parrot_pos.detach().cpu().float()
    rp_cpu = r_parrot_pos.detach().cpu().float()
    negs_cpu = [t.detach().cpu().float() for t in x_off_and_select if t is not None and t.numel() > 0]
    eff_bg = torch.cat(negs_cpu, dim=0) if negs_cpu else xp_cpu[:0]
    return _compile_single_slot_chordal_block(
        geom,
        leaf_name=leaf_name,
        site=SiteCoord(layer=src_layer),
        bank=bank,
        residency=ResidencyGrade.DYNAMIC_CARTRIDGE,
        xp_cpu=xp_cpu,
        rp_cpu=rp_cpu,
        negs_cpu=negs_cpu,
        eff_bg=eff_bg,
        within_blocks=[b.detach().cpu().float() for b in within_blocks if b is not None and b.numel() > 0],
        target_dir=target_dir,
        angle_rad=angle_rad,
        q_forb_f64=q_forb_f64,
        extra_metrics={"num_cloaked_heads": float(len(top_heads))},
    )


@torch.no_grad()
def synthesize_static_q_proj_parrot_edit(
    model: Any,
    geom: ModelGeometry,
    *,
    gqa_layer: int,
    x_parrot_pos: torch.Tensor,
    x_select_and_bg: Sequence[torch.Tensor],
    max_heads: int = 3,
    beta: float = 8.0,
) -> StaticWeightEdit:
    """Synthesize rank-1 pre-sigmoid `.safetensors` edit `W_Q_gate[h] -= beta * 1 * u_parrot^T` (`u_parrot ⊥ X_select`)."""
    d = geom.d_model
    if x_parrot_pos.ndim != 2 or int(x_parrot_pos.shape[0]) == 0 or int(x_parrot_pos.shape[1]) != d:
        raise ValueError(f"x_parrot_pos must have shape [N>=1, {d}]")
    head_indices = rank_qwen_passthrough_copy_heads(model, geom, gqa_layer, max_heads=max_heads)

    xp = x_parrot_pos.detach().cpu().double()
    sel_blocks = [t.detach().cpu().double() for t in x_select_and_bg if t is not None and t.numel() > 0]
    if sel_blocks:
        x_sel = torch.cat(sel_blocks, dim=0)
        if x_sel.ndim != 2 or int(x_sel.shape[1]) != d:
            raise ValueError(f"x_select_and_bg blocks must have width d_model={d}")
        _, s_sel, vh_sel = torch.linalg.svd(x_sel, full_matrices=False)
        s0 = float(s_sel[0].item()) if s_sel.numel() > 0 else 0.0
        r_sel = int((s_sel > 1e-8 * max(1.0, s0)).sum().item()) if s0 > 0.0 else 0
        q_sel = vh_sel[:r_sel].contiguous()

        xp_perp = xp.clone()
        if r_sel > 0:
            for _ in range(2):
                xp_perp = xp_perp - (xp_perp @ q_sel.T) @ q_sel
        mu_perp = xp_perp.mean(dim=0)

        if r_sel < d and float(mu_perp.norm().item()) > 1e-7:
            scale = max(1e-6, float(xp_perp.pow(2).sum().item()) / float(max(1, xp_perp.shape[0] * d)))
            g_mat = (10.0 * scale) * torch.eye(d, dtype=torch.float64)
            if xp_perp.shape[0] > 1:
                xc = xp_perp - mu_perp.unsqueeze(0)
                g_mat = g_mat + (xc.T @ xc) / float(xp_perp.shape[0])
            w = _project_out_f64(torch.linalg.solve(g_mat, mu_perp), q_sel)
            if float(w.norm().item()) <= 1e-9:
                w = mu_perp
            u_f64 = F.normalize(w, dim=0, eps=1e-12)
            if float((mu_perp @ u_f64).item()) < 0.0:
                u_f64 = -u_f64
            u_parrot = F.normalize(_polish_f32_nullspace(u_f64, q_sel).double(), dim=0, eps=1e-12).float()
        else:
            mu_p = xp.mean(dim=0)
            scale = max(1e-6, float(xp.pow(2).sum().item()) / float(max(1, xp.shape[0] * d)))
            g_mat = (1e-2 * scale) * torch.eye(d, dtype=torch.float64) + (1e5 / float(max(1, x_sel.shape[0]))) * (x_sel.T @ x_sel)
            if xp.shape[0] > 1:
                xc = xp - mu_p.unsqueeze(0)
                g_mat = g_mat + (xc.T @ xc) / float(xp.shape[0])
            u_f64 = F.normalize(torch.linalg.solve(g_mat, mu_p), dim=0, eps=1e-12)
            u_parrot = (-u_f64 if float((mu_p @ u_f64).item()) < 0.0 else u_f64).float()
    else:
        u_parrot = F.normalize(xp.mean(dim=0), dim=0, eps=1e-12).float()

    return StaticWeightEdit(
        kind="q_proj_head_rank1_sub",
        site=SiteCoord(layer=int(gqa_layer)),
        payload={
            "head_indices": [int(h) for h in head_indices],
            "beta": float(beta),
            "u_parrot": u_parrot.detach().float().cpu().tolist(),
        },
    )


@torch.no_grad()
def synthesize_twin_posture_brake(
    geom: ModelGeometry,
    *,
    site: SiteCoord,
    bank: str,
    leaf_name: str,
    x_fail: torch.Tensor,
    r_fail: torch.Tensor,
    x_pass: torch.Tensor,
    r_pass: torch.Tensor,
    x_bg: torch.Tensor,
    within_blocks: Sequence[torch.Tensor],
    max_angle_rad: float = 0.087,
    residency: ResidencyGrade = ResidencyGrade.DYNAMIC_CARTRIDGE,
) -> FittedSlotBlock:
    """Synthesize `ker(W_U_top)`-projected `wrong_minus_right` repeat/scar brake (`passed_twin` in `off_cursor` + `G_pair`)."""
    d = geom.d_model
    for name, mat in (("x_fail", x_fail), ("r_fail", r_fail), ("x_pass", x_pass), ("r_pass", r_pass)):
        if mat.ndim != 2 or int(mat.shape[0]) == 0 or int(mat.shape[1]) != d:
            raise ValueError(f"{name} must have shape [N>=1, {d}], got {tuple(mat.shape)}")
    if not (0.0 < float(max_angle_rad) < math.pi / 2.0):
        raise ValueError(f"max_angle_rad must be in (0, pi/2), got {max_angle_rad}")

    xf_cpu, rf_cpu = x_fail.detach().cpu().float(), r_fail.detach().cpu().float()
    xp_cpu, rp_cpu = x_pass.detach().cpu().float(), r_pass.detach().cpu().float()
    xb_cpu = x_bg.detach().cpu().float() if (x_bg is not None and x_bg.numel() > 0) else xp_cpu[:0]

    q_forb_f64 = (
        _orthonormal_basis_f64(geom.w_u_top_basis, d, "w_u_top_basis")
        if geom.w_u_top_basis.numel() > 0
        else torch.zeros((0, d), dtype=torch.float64)
    )
    scar_perp = _project_out_f64(rf_cpu.double().mean(dim=0) - rp_cpu.double().mean(dim=0), q_forb_f64)
    scar_norm = float(scar_perp.norm().item())
    if scar_norm <= 1e-12:
        raise ValueError("Degenerate wrong_minus_right residual delta inside ker(w_u_top_basis)")

    r_fail_radius = float(rf_cpu.double().mean(dim=0).norm().item())
    eff_angle = min(float(max_angle_rad), max(1e-4, math.atan2(scar_norm, max(1e-12, r_fail_radius))))

    n_pairs = min(int(xf_cpu.shape[0]), int(xp_cpu.shape[0]))
    if n_pairs >= 2:
        mids = 0.5 * (xf_cpu[:n_pairs].double() + xp_cpu[:n_pairs].double())
        mids_c = mids - mids.mean(dim=0, keepdim=True)
        g_pair: torch.Tensor | None = (mids_c.T @ mids_c) / float(n_pairs)
    else:
        g_pair = None

    return _compile_single_slot_chordal_block(
        geom,
        leaf_name=leaf_name,
        site=site,
        bank=bank,
        residency=residency,
        xp_cpu=xf_cpu,
        rp_cpu=rf_cpu,
        negs_cpu=[xp_cpu],
        eff_bg=xb_cpu,
        within_blocks=[b.detach().cpu().float() for b in within_blocks if b is not None and b.numel() > 0],
        target_dir=-scar_perp,
        angle_rad=eff_angle,
        q_forb_f64=q_forb_f64,
        g_pair=g_pair,
        extra_metrics={"brake_angle_rad": float(eff_angle)},
    )


def _select_default_gqa_layer(layers: Any, geom: ModelGeometry) -> int:
    kinds = geom.layer_attention_kinds or tuple(
        "full_attention" if hasattr(layer, "self_attn") else "linear_attention" for layer in layers
    )
    gqa_idxs = [i for i, k in enumerate(kinds) if k == "full_attention" and i >= 1]
    if not gqa_idxs:
        raise ValueError("Model has no full_attention GQA layer at index >= 1")
    return gqa_idxs[-2] if (len(gqa_idxs) >= 2 and gqa_idxs[-1] == len(layers) - 1) else gqa_idxs[-1]


def _rank_schema_copy_heads_for_bridge(
    model: Any, geom: ModelGeometry, gqa_layer: int, x_ddl_pos: torch.Tensor
) -> tuple[int, ...]:
    _layers, _wq, _wk, wv, wo, gamma_in, _qn, _kn, hd, _rd, num_q_h, num_kv_h, _inter = _extract_gqa_components(
        model, geom, gqa_layer
    )
    grp, d = num_q_h // num_kv_h, geom.d_model
    x_ddl_u = F.normalize(x_ddl_pos.detach().cpu().double(), dim=-1, eps=1e-12)
    scored: list[tuple[float, int]] = []
    for h in range(num_q_h):
        wv_s = wv[(h // grp) * hd : (h // grp + 1) * hd] * gamma_in.unsqueeze(0)
        wo_h = wo[:, h * hd : (h + 1) * hd]
        tr_term = 0.5 * float((wo_h.T * wv_s).sum().item()) / float(d)
        act_term = 0.5 * float((x_ddl_u * ((x_ddl_u @ wv_s.T) @ wo_h.T)).sum(dim=-1).mean().item())
        scored.append((tr_term + act_term, -h))
    scored.sort(reverse=True)
    return tuple(int(-neg_h) for _, neg_h in scored)


def _filter_non_colliding_off_rows(cands: list[torch.Tensor], protected: torch.Tensor, d: int) -> torch.Tensor:
    if not cands:
        return torch.zeros((0, d), dtype=torch.float32)
    kept: list[torch.Tensor] = []
    prot_f = protected.float()
    ref_n = prot_f.norm(dim=-1).clamp_min(1e-6) if prot_f.shape[0] > 0 else None
    for row in cands:
        rf = row.float()
        if ref_n is not None and bool(((prot_f - rf.unsqueeze(0)).norm(dim=-1) <= 2e-3 * ref_n).any().item()):
            continue
        kept.append(rf)
        if len(kept) >= 64:
            break
    return torch.stack(kept, dim=0) if kept else torch.zeros((0, d), dtype=torch.float32)


def _wrap_bridge_arm(
    adapter: QwenArchAdapter,
    geom: ModelGeometry,
    coef: SwiGLUCoefficients,
    *,
    leaf_name: str,
    site: SiteCoord,
    bank: str,
    metrics: dict[str, float],
) -> FittedSlotBlock:
    n_slots = int(coef.gate.shape[0])
    return adapter.quantize_slot_block(
        FittedSlotBlock(
            leaf_name=leaf_name,
            site=site,
            bank=bank,
            residency=ResidencyGrade.DYNAMIC_CARTRIDGE,
            slot_lo=geom.base_intermediate_size,
            slot_hi=geom.base_intermediate_size + n_slots,
            w_gate=coef.gate.detach().cpu().float().contiguous(),
            w_up=coef.up.detach().cpu().float().contiguous(),
            w_down=coef.down.T.detach().cpu().float().contiguous(),
            post_conv_calibrated=(geom.gate_softcap is not None),
            metrics=dict(metrics),
        ),
        geom,
    )


@torch.no_grad()
def fit_qwen_nope_schema_bridge(
    model: Any,
    geom: ModelGeometry,
    tapes: Sequence[EpisodeTape],
    *,
    gqa_layer: int | None = None,
    rank_r: int = 1,
    batch_size: int = 8,
) -> tuple[FittedSlotBlock, FittedSlotBlock, dict[str, float]] | None:
    """Fit `Rung 3` `Prefill:ToolObs` DDL key <-> `ModePayload:Read` query `NoPE` bridge via `fit_relational_bridge`."""
    fit_bindings = [
        rb for tape in tapes if tape.fold == "fit" for rb in tape.relational_bindings if len(rb.decoy_cursors) >= 1
    ]
    if len(fit_bindings) < 4:
        return None
    guard_bindings = [
        rb for tape in tapes if tape.fold == "guard" for rb in tape.relational_bindings if len(rb.decoy_cursors) >= 1
    ]

    layers = _resolve_decoder_layers(model)
    eff_gqa = int(gqa_layer) if gqa_layer is not None else _select_default_gqa_layer(layers, geom)
    if not (1 <= eff_gqa < len(layers)) or not hasattr(layers[eff_gqa], "self_attn"):
        raise ValueError(f"eff_gqa={eff_gqa} must be in [1, {len(layers)}) and expose self_attn")
    up_site, gqa_site = SiteCoord(layer=eff_gqa - 1), SiteCoord(layer=eff_gqa)

    seqs: list[tuple[int, ...]] = []
    seq_banks: list[tuple[tuple[str, int], ...]] = []
    key_to_idx: dict[tuple[tuple[int, ...], tuple[tuple[str, int], ...]], int] = {}
    pos_positions_by_seq: dict[int, set[int]] = {}
    wanted_up: set[tuple[int, int]] = set()

    def _intern_and_mark(toks: tuple[int, ...], sbanks: tuple[tuple[str, int], ...], cpos: int) -> None:
        idx = key_to_idx.get((toks, sbanks))
        if idx is None:
            idx = len(seqs)
            seqs.append(toks)
            seq_banks.append(sbanks)
            key_to_idx[(toks, sbanks)] = idx
        pos_positions_by_seq.setdefault(idx, set()).add(cpos)
        wanted_up.add((idx, cpos))

    for rb in (*fit_bindings, *guard_bindings):
        _intern_and_mark(rb.ddl_token_ids, rb.ddl_span_banks, rb.ddl_cursor_pos)
        _intern_and_mark(rb.query_token_ids, rb.query_span_banks, rb.query_cursor_pos)
        for d_toks, d_banks, d_pos in rb.decoy_cursors:
            _intern_and_mark(d_toks, d_banks, d_pos)

    ddl_off_coords: list[tuple[int, int]] = []
    qry_off_coords: list[tuple[int, int]] = []
    bg_coords: list[tuple[int, int]] = []
    seen_off: set[tuple[int, int]] = set()
    fit_seq_ids = {
        *(key_to_idx[(rb.ddl_token_ids, rb.ddl_span_banks)] for rb in fit_bindings),
        *(key_to_idx[(rb.query_token_ids, rb.query_span_banks)] for rb in fit_bindings),
    }
    for s_idx in sorted(fit_seq_ids):
        excl, seq_len, pos = pos_positions_by_seq.get(s_idx, set()), len(seqs[s_idx]), 0
        for b_name, b_len in seq_banks[s_idx]:
            end = min(seq_len, pos + b_len)
            bucket = (
                ddl_off_coords if b_name == "Prefill:ToolObs"
                else qry_off_coords if b_name == "ModePayload:Read"
                else bg_coords
            )
            for t_i in range(pos, end):
                if t_i not in excl and (s_idx, t_i) not in seen_off and len(bucket) < 48:
                    bucket.append((s_idx, t_i))
                    seen_off.add((s_idx, t_i))
                    wanted_up.add((s_idx, t_i))
            pos = end

    coords_list = sorted(wanted_up)
    queries = [
        CursorCaptureQuery(seq_idx=s_i, token_pos=t_p, site=site)
        for s_i, t_p in coords_list
        for site in (up_site, gqa_site)
    ]
    adapter = QwenArchAdapter()
    captured = adapter.capture_site_activations(model, geom, seqs, seq_banks, queries, batch_size=batch_size)

    up_mlp = getattr(layers[eff_gqa - 1], "mlp", None)
    params = list(model.parameters())
    dev = params[0].device if params else torch.device("cpu")
    m_dtype = params[0].dtype if params else torch.float32
    if up_mlp is not None:
        x_batch = torch.stack([captured[(s_i, t_p, up_site.wire_key)].mlp_in for s_i, t_p in coords_list], dim=0)
        r_batch = torch.stack([captured[(s_i, t_p, up_site.wire_key)].resid_pre for s_i, t_p in coords_list], dim=0)
        r_pre_all = r_batch + up_mlp(x_batch.to(device=dev, dtype=m_dtype)).detach().float().cpu()
        pre_attn_cache = {coord: r_pre_all[idx] for idx, coord in enumerate(coords_list)}
    else:
        pre_attn_cache = {coord: captured[(coord[0], coord[1], gqa_site.wire_key)].resid_pre for coord in coords_list}

    def _build_pair(rb: RelationalSpanBinding) -> RelationalMatchPair:
        s_ddl = key_to_idx[(rb.ddl_token_ids, rb.ddl_span_banks)]
        s_qry = key_to_idx[(rb.query_token_ids, rb.query_span_banks)]
        dec_coords = [(key_to_idx[(dt, db)], dp) for dt, db, dp in rb.decoy_cursors]
        return RelationalMatchPair(
            x_ddl_pos=captured[(s_ddl, rb.ddl_cursor_pos, up_site.wire_key)].mlp_in,
            x_qry_pos=captured[(s_qry, rb.query_cursor_pos, up_site.wire_key)].mlp_in,
            x_ddl_decoys=torch.stack([captured[(sd, dp, up_site.wire_key)].mlp_in for sd, dp in dec_coords], dim=0),
            ddl_residual=pre_attn_cache[(s_ddl, rb.ddl_cursor_pos)],
            query_residual=pre_attn_cache[(s_qry, rb.query_cursor_pos)],
            decoy_residuals=torch.stack([pre_attn_cache[(sd, dp)] for sd, dp in dec_coords], dim=0),
        )

    fit_pairs = [_build_pair(rb) for rb in fit_bindings]
    guard_pairs = [_build_pair(rb) for rb in guard_bindings]

    all_key_pos = torch.cat([torch.stack([p.x_ddl_pos for p in fit_pairs]), *(p.x_ddl_decoys for p in fit_pairs)], dim=0)
    all_qry_pos = torch.stack([p.x_qry_pos for p in fit_pairs], dim=0)
    x_ddl_off = _filter_non_colliding_off_rows(
        [captured[(s_i, t_p, up_site.wire_key)].mlp_in for s_i, t_p in ddl_off_coords], all_key_pos, geom.d_model
    )
    x_qry_off = _filter_non_colliding_off_rows(
        [captured[(s_i, t_p, up_site.wire_key)].mlp_in for s_i, t_p in qry_off_coords], all_qry_pos, geom.d_model
    )
    x_bg = _filter_non_colliding_off_rows(
        [captured[(s_i, t_p, up_site.wire_key)].mlp_in for s_i, t_p in bg_coords],
        torch.cat([all_key_pos, all_qry_pos], dim=0),
        geom.d_model,
    )

    v_forb = geom.w_u_top_basis if geom.w_u_top_basis.numel() > 0 else None
    ranked_heads = _rank_schema_copy_heads_for_bridge(
        model, geom, eff_gqa, torch.stack([p.x_ddl_pos for p in fit_pairs], dim=0)
    )
    head_schedules: list[tuple[int, ...] | None] = [
        None,
        *(ranked_heads[:k_h] for k_h in range(min(3, len(ranked_heads) - 1), 0, -1)),
    ]

    receipt = None
    last_err: Exception | None = None
    for req_heads in head_schedules:
        try:
            receipt = fit_relational_bridge(
                model, eff_gqa, fit_pairs, x_ddl_off, x_qry_off, x_bg,
                v_forb_basis=v_forb, rank_r=rank_r, guard_pairs=guard_pairs, requested_heads=req_heads,
            )
            break
        except ValueError as exc:
            last_err = exc
            if "Nullspace dimension" not in str(exc):
                raise
    if receipt is None:
        assert last_err is not None
        raise last_err

    metrics: dict[str, float] = {
        "upstream_layer": float(receipt.upstream_layer),
        "gqa_layer": float(receipt.gqa_layer),
        "rank_r": float(receipt.rank_r),
        "mean_matched_vs_decoy_margin_before": float(receipt.mean_matched_vs_decoy_margin_before),
        "mean_matched_vs_decoy_margin_after": float(receipt.mean_matched_vs_decoy_margin_after),
        "margin_gain": float(receipt.mean_matched_vs_decoy_margin_after - receipt.mean_matched_vs_decoy_margin_before),
        "fit_max_on_write_ratio": float(receipt.fit_max_on_write_ratio),
        "off_cursor_act_max": float(receipt.off_cursor_act_max),
        "wv_leak_max": float(receipt.wv_leak_max),
        "q_gate_leak_max": float(receipt.q_gate_leak_max),
        "forb_leak_max": float(receipt.forb_leak_max),
    }
    if receipt.guard_margins is not None:
        metrics["guard_margin_before"] = float(receipt.guard_margins[0])
        metrics["guard_margin_after"] = float(receipt.guard_margins[1])

    key_block = _wrap_bridge_arm(
        adapter, geom, receipt.key, leaf_name="nope_schema_bridge_key", site=up_site, bank="Prefill:ToolObs", metrics=metrics
    )
    query_block = _wrap_bridge_arm(
        adapter, geom, receipt.query, leaf_name="nope_schema_bridge_query", site=up_site, bank="ModePayload:Read", metrics=metrics
    )
    return key_block, query_block, metrics
