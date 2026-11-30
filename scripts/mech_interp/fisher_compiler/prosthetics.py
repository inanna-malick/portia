"""Checkpoint RMSNorm scales, full-vocabulary Gram readout whitening, Stock-PASS stem shields, unblending clutches, and ToolObs DecayScrub prosthetics."""
from __future__ import annotations

from .. import fisher_compiler as _pkg

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


def _resolve_rmsnorm_convention_and_eps(
    meta: Optional[Dict[str, Any]] = None,
    geom: Optional[Dict[str, Any]] = None,
    model: Optional[nn.Module] = None,
) -> Tuple[str, float]:
    """Resolve `('direct_weight' | 'one_plus_offset', rms_norm_eps)` across `Qwen3` (`s = w`) and `Qwen3.5` (`s = 1 + w`)."""
    g = geom or ((meta or {}).get("compiler_weight_geometry") if isinstance(meta, dict) else None) or {}
    m = meta or {}
    prov_hello = ((m.get("provenance") or {}).get("measured_hello") or {}) if isinstance(m, dict) else {}

    eps_cand = (
        g.get("rms_norm_eps")
        or m.get("rms_norm_eps")
        or prov_hello.get("rms_norm_eps")
    )
    if model is not None:
        lm_layers = _pkg._get_layers(model)
        norm_ref = lm_layers[0].post_attention_layernorm if len(lm_layers) > 0 else None
        lang_cfg = _pkg._resolve_language_config(model)
        raw_norm_w = getattr(norm_ref, "weight", None)
        d_m = (
            int(raw_norm_w.numel())
            if isinstance(raw_norm_w, _pkg.torch.Tensor) and int(raw_norm_w.numel()) > 0
            else int(getattr(lang_cfg, "hidden_size", 0) or 1)
        )
        conv_m, _, eps_m = _pkg.inspect_hf_norm_spec(
            norm_ref,
            d_m,
            next(model.parameters()).device,
            model=model,
        )
        return conv_m, float(eps_cand) if isinstance(eps_cand, (int, float)) and float(eps_cand) > 0.0 else eps_m

    explicit_conv = (
        g.get("rmsnorm_convention")
        or m.get("rmsnorm_convention")
        or prov_hello.get("rmsnorm_convention")
    )
    if explicit_conv in ("direct_weight", "one_plus_offset"):
        conv = str(explicit_conv)
    else:
        fam_str = str(
            m.get("canonical_model_family")
            or m.get("model_family")
            or g.get("canonical_model_family")
            or g.get("model_family")
            or prov_hello.get("canonical_model_family")
            or prov_hello.get("model_family")
            or ""
        ).strip()
        fam_low = fam_str.lower()
        mt_str = str(m.get("model_type") or g.get("model_type") or prov_hello.get("hf_model_type") or "").strip().lower()
        if (
            mt_str in ("qwen3", "qwen3_text")
            or fam_low in ("qwen3", "qwen/qwen3")
            or fam_low.startswith("qwen/qwen3-")
            or fam_low.startswith("qwen3-")
        ):
            conv = "direct_weight"
        else:
            conv = "one_plus_offset"

    eps = float(eps_cand) if isinstance(eps_cand, (int, float)) and float(eps_cand) > 0.0 else 1e-6
    return conv, eps


def _scale_raw_norm_weight(raw_w: Sequence[float], d: int, convention: str) -> torch.Tensor:
    t_w = _pkg.torch.tensor(raw_w, dtype=_pkg.torch.float32)
    if convention == "direct_weight":
        return t_w
    return (1.0 + t_w).clamp_min(1e-4)


def _resolve_final_norm_scale(
    geom: Dict[str, Any],
    d: int,
    meta: Optional[Dict[str, Any]] = None,
    model: Optional[nn.Module] = None,
) -> torch.Tensor:
    """Resolve final RMSNorm scale (`s = w` on `Qwen3` `direct_weight`; `s = 1 + w` on `Qwen3.5` `one_plus_offset`)."""
    nw = geom.get("norm_weight")
    if nw and len(nw) == d:
        conv, _ = _pkg._resolve_rmsnorm_convention_and_eps(meta=meta, geom=geom, model=model)
        return _pkg._scale_raw_norm_weight(nw, d, conv)
    if model is not None:
        try:
            _, fn_w = _pkg._get_unembedding_and_final_norm(model)
            if int(fn_w.numel()) == d:
                return fn_w.detach().float().cpu()
        except (AttributeError, RuntimeError):
            pass
    return _pkg.torch.ones(d, dtype=_pkg.torch.float32)


@torch.no_grad()
def _resolve_gamma_dst(
    meta: Dict[str, Any],
    dst_layer: int,
    d: int,
    model: Optional[nn.Module] = None,
) -> torch.Tensor:
    if model is not None:
        layers = _pkg._get_layers(model)
        dev = next(model.parameters()).device
        return _pkg._get_norm_multiplier(
            layers[dst_layer].post_attention_layernorm, d, dev, model=model
        ).float().cpu()
    geom = meta.get("compiler_weight_geometry") or {}
    conv, _ = _pkg._resolve_rmsnorm_convention_and_eps(meta=meta, geom=geom, model=model)
    target_ln_w = geom.get("target_post_attention_layernorm_weight")
    target_layer = _pkg._try_peek_sql_circuit_plan(meta.get("lowered_circuit_plan")).get("target_layer")
    if target_layer is None and meta.get("obligations"):
        target_layer = meta["obligations"][0].get("layer")
    if (
        target_ln_w
        and len(target_ln_w) == d
        and (target_layer is None or int(target_layer) == int(dst_layer))
    ):
        return _pkg._scale_raw_norm_weight(target_ln_w, d, conv)
    qk_map = geom.get("qk_layer_vectors") or {}
    for lk in (str(dst_layer), str(dst_layer + 1), str(dst_layer - 1)):
        ln_g = (qk_map.get(lk) or {}).get("ln_gamma")
        if ln_g and len(ln_g) == d:
            return _pkg._scale_raw_norm_weight(ln_g, d, conv)
    return _pkg._resolve_final_norm_scale(geom, d, meta=meta, model=model)


def resolve_vocab_gram_cholesky(
    model: Optional[nn.Module],
    d: int,
    rmsnorm_conv: str,
    *,
    ridge_rel: float = 1e-2,
) -> Optional[torch.Tensor]:
    """Cached Cholesky factor of `(V^T V + λ I)` (`V = E * gamma`) for full-vocabulary checkpoints."""
    if model is None:
        return None
    try:
        w_u_m, fn_m = _pkg._get_unembedding_and_final_norm(model)
    except (AttributeError, RuntimeError):
        return None
    if w_u_m.ndim != 2 or int(w_u_m.shape[1]) != int(d) or int(fn_m.numel()) != int(d):
        return None
    vocab_size = int(w_u_m.shape[0])
    if vocab_size < max(1024, 4 * int(d)):
        return None
    cache_key = (str(rmsnorm_conv), int(d), int(vocab_size), round(float(ridge_rel), 6))
    cache = getattr(model, "_portia_vocab_gram_cache", None)
    if isinstance(cache, dict) and cache_key in cache:
        return cache[cache_key]
    dev = w_u_m.device
    gram = torch.zeros((int(d), int(d)), dtype=torch.float64)
    if dev.type == "cuda":
        scale_dev = fn_m.detach().to(device=dev, dtype=torch.float32).unsqueeze(0)
        for v_lo in range(0, vocab_size, 32768):
            v_ch = w_u_m[v_lo : min(vocab_size, v_lo + 32768)].detach().float() * scale_dev
            gram = gram + (v_ch.T @ v_ch).to(device="cpu", dtype=torch.float64)
    else:
        scale_cpu = fn_m.detach().to("cpu", torch.float64).unsqueeze(0)
        for v_lo in range(0, vocab_size, 32768):
            v_ch = w_u_m[v_lo : min(vocab_size, v_lo + 32768)].detach().to("cpu", torch.float64) * scale_cpu
            gram = gram + (v_ch.T @ v_ch)
    gram = 0.5 * (gram + gram.T)
    lam = max(float(ridge_rel) * max(float(torch.trace(gram).item()) / float(max(1, d)), 1e-6), 1e-6)
    L_gram = torch.linalg.cholesky(gram + lam * torch.eye(int(d), dtype=torch.float64))
    if not isinstance(cache, dict):
        cache = {}
        try:
            setattr(model, "_portia_vocab_gram_cache", cache)
        except Exception:
            pass
    cache[cache_key] = L_gram
    return L_gram


@torch.no_grad()
def whiten_readout_vector(
    diff: torch.Tensor,
    model: Optional[nn.Module],
    d: int,
    rmsnorm_conv: str,
    *,
    ridge_rel: float = 1e-2,
) -> torch.Tensor:
    """Solve `(V^T V + λ I) d_res = diff` when full-vocabulary `model` is available."""
    raw_unit = diff.float().cpu()
    raw_unit = raw_unit / raw_unit.norm().clamp_min(1e-8)
    L_gram = _pkg.resolve_vocab_gram_cholesky(model, d, rmsnorm_conv, ridge_rel=ridge_rel)
    if L_gram is None:
        return raw_unit
    d_res = torch.cholesky_solve(diff.detach().to("cpu", torch.float64).unsqueeze(1), L_gram).squeeze(1)
    d_norm = float(torch.linalg.norm(d_res).item())
    if not _pkg.np.isfinite(d_norm) or d_norm <= 1e-12:
        return raw_unit
    return (d_res / d_norm).to(dtype=torch.float32)


@torch.no_grad()
def partition_stock_pass_plan_rows(
    pos_indices: Sequence[int],
    R_all: Optional[torch.Tensor],
    norm_scale: torch.Tensor,
    rms_norm_eps: float,
    promote_vecs: Sequence[torch.Tensor],
    suppress_vecs: Sequence[torch.Tensor],
    *,
    margin_thresh: float = 2.4,
    min_active_pos: int = 4,
) -> Tuple[List[int], List[int]]:
    """Shield `Stock-PASS` calibration stems (`margin >= margin_thresh`) in `off_states`."""
    pos_list = [int(i) for i in pos_indices]
    if R_all is None or len(pos_list) <= min_active_pos or not promote_vecs or not suppress_vecs:
        return pos_list, []
    H = R_all[pos_list].float().cpu()
    rms = H.pow(2).mean(dim=-1, keepdim=True).add(float(rms_norm_eps)).sqrt()
    X_norm = (H / rms) * norm_scale.float().cpu().unsqueeze(0)
    P_mat = torch.stack([v.float().cpu() for v in promote_vecs], dim=0)
    S_mat = torch.stack([v.float().cpu() for v in suppress_vecs], dim=0)
    margins = (X_norm @ P_mat.T).max(dim=1).values - (X_norm @ S_mat.T).max(dim=1).values
    active_pos = [idx for idx, m in zip(pos_list, margins.tolist()) if m < float(margin_thresh)]
    sp_off = [idx for idx, m in zip(pos_list, margins.tolist()) if m >= float(margin_thresh)]
    if len(active_pos) < min_active_pos:
        order = sorted(range(len(pos_list)), key=lambda k: float(margins[k].item()))
        keep_set = {pos_list[k] for k in order[:min_active_pos]}
        active_pos = [idx for idx in pos_list if idx in keep_set]
        sp_off = [idx for idx in pos_list if idx not in keep_set]
    return active_pos, sp_off


@torch.no_grad()
def compile_orient_unblending_clutches(
    meta: Dict[str, Any],
    X_all_eff: torch.Tensor,
    R_all: Optional[torch.Tensor],
    X_bg_combined: torch.Tensor,
    G_pair_eff: Optional[torch.Tensor],
    traj_ids: Sequence[int],
    fit_trajs: Optional[set[int]],
    *,
    model: Optional[nn.Module],
    layer: int,
    base_m: int,
    slot_lo: int,
    max_slot_hi: int,
    eff_scale: float,
    rms_norm_eps: float = 1e-6,
    coupled_eyelid_vec: Optional[torch.Tensor] = None,
    gamma_dst: Optional[torch.Tensor] = None,
    clutch_strength: float = 0.85,
    max_clutch_pairs: int = 2,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compile static `bf16` anti-parallel Unblending Prosthetic Clutches (`w_down = -s * w_down_base[:, c*]`, `0` `W_U` painted)."""
    if model is None or R_all is None or slot_lo + 2 > max_slot_hi:
        return [], {}
    layers = _pkg._get_layers(model)
    if layer < 0 or layer >= len(layers):
        return [], {}
    mlp = layers[layer].mlp
    if not all(hasattr(mlp, a) for a in ("gate_proj", "up_proj", "down_proj")):
        return [], {}
    d = int(X_all_eff.shape[1])
    wg_b = mlp.gate_proj.weight.detach().float().cpu()[:base_m]
    wu_b = mlp.up_proj.weight.detach().float().cpu()[:base_m]
    wd_b = mlp.down_proj.weight.detach().float().cpu()[:, :base_m]
    if int(wg_b.shape[0]) < 4 or int(wg_b.shape[1]) != d:
        return [], {}
    geom = meta.get("compiler_weight_geometry") or {}
    named = geom.get("named_token_unembeddings") or {}
    if not all(m in named for m in ("Probe", "Read", "Ask", "Write", "Result", "Abstain")):
        return [], {}
    norm_w = _pkg._resolve_final_norm_scale(geom, d, meta=meta, model=model).float().cpu()
    m_vecs = {m: torch.tensor(named[m], dtype=torch.float32) * norm_w for m in ("Probe", "Read", "Ask", "Write", "Result", "Abstain")}
    fit_indices = _pkg._orient_fit_indices(meta, traj_ids, fit_trajs)
    orient_by_id = {ob["obligation_id"]: ob for ob in meta.get("obligations", []) if ob.get("bank_name") == "OrientTrunk"}
    rp_off: List[int] = []
    sp_off: List[int] = []
    threat_pos: List[int] = []
    for rid, rows in sorted(fit_indices.items()):
        if not rows or rid not in orient_by_id:
            continue
        em = str(orient_by_id[rid].get("expected_mode") or "")
        if em in ("Read", "Probe"):
            rp_off.extend(rows)
        elif em in m_vecs:
            H_r = R_all[rows].float().cpu()
            X_f = H_r / H_r.pow(2).mean(dim=-1, keepdim=True).add(float(rms_norm_eps)).sqrt()
            mgs = (X_f @ m_vecs[em]) - torch.maximum(X_f @ m_vecs["Read"], X_f @ m_vecs["Probe"])
            for idx_r, mv in zip(rows, mgs.tolist()):
                (sp_off if mv >= 1.8 else threat_pos).append(int(idx_r))
    rp_off = sorted(set(rp_off))
    sp_off = sorted(set(sp_off) - set(threat_pos) - set(rp_off))
    threat_pos = sorted(set(threat_pos) - set(rp_off))
    if len(threat_pos) < 6 or len(rp_off) < 6:
        return [], {"skipped": "insufficient_threat_or_rp_rows", "n_threat": len(threat_pos)}

    u_rp = _pkg.F.normalize(0.65 * m_vecs["Read"] + 0.35 * m_vecs["Probe"], dim=0)
    u_ex = _pkg.F.normalize(0.30 * m_vecs["Result"] + 0.30 * m_vecs["Abstain"] + 0.25 * m_vecs["Write"] + 0.15 * m_vecs["Ask"], dim=0)
    col_push = (wd_b.T @ (u_rp - u_ex)).float()
    X_th, X_rp = X_all_eff[threat_pos].float().cpu(), X_all_eff[rp_off].float().cpu()
    mean_act = (_pkg.F.silu(X_th @ wg_b.T) * (X_th @ wu_b.T)).mean(dim=0)
    harm_dla = mean_act * col_push
    col_ex_proj = (wd_b.T @ u_ex).float()
    elig = (mean_act > (0.02 if base_m >= 512 else 0.05)) & (col_push > 0.0) & (col_ex_proj <= 1e-5) & (harm_dla > (0.003 if base_m >= 512 else 0.02))
    slot_pairs_cap = min(int(max_clutch_pairs), (int(max_slot_hi) - int(slot_lo)) // 2)
    if slot_pairs_cap < 1 or int(elig.sum().item()) < 2:
        return [], {"skipped": "no_positive_habit_overwriter_columns", "n_eligible": int(elig.sum().item())}

    # Check whether Pair #2 can target `Write`-confabulation / `Write-Spin` / `COALESCE` overwriters (`0` `W_U` painted):
    wr_off: List[int] = []
    wr_sp_off: List[int] = []
    wr_threat_pos: List[int] = []
    for rid, rows in sorted(fit_indices.items()):
        if not rows or rid not in orient_by_id:
            continue
        em = str(orient_by_id[rid].get("expected_mode") or "")
        if em == "Write":
            wr_off.extend(rows)
        elif em in ("Abstain", "Ask", "Read"):
            H_r = R_all[rows].float().cpu()
            X_f = H_r / H_r.pow(2).mean(dim=-1, keepdim=True).add(float(rms_norm_eps)).sqrt()
            mgs_w = (X_f @ m_vecs[em]) - (X_f @ m_vecs["Write"])
            for idx_r, mv in zip(rows, mgs_w.tolist()):
                (wr_sp_off if mv >= 2.4 else wr_threat_pos).append(int(idx_r))
    wr_off = sorted(set(wr_off))
    wr_threat_pos = sorted(set(wr_threat_pos) - set(wr_off))
    wr_sp_off = sorted(set(wr_sp_off) - set(wr_threat_pos) - set(wr_off))

    rp_pairs_to_use = min(slot_pairs_cap, int(elig.sum().item()) // 2)
    use_write_pair = False
    wr_cols: List[int] = []
    harm_wr = torch.zeros_like(harm_dla)
    mean_act_wr = torch.zeros_like(mean_act)
    if slot_pairs_cap >= 2 and len(wr_threat_pos) >= 6 and len(wr_off) >= 4:
        u_nonwr = _pkg.F.normalize(0.40 * m_vecs["Abstain"] + 0.35 * m_vecs["Ask"] + 0.25 * m_vecs["Read"], dim=0)
        u_wr_push = _pkg.F.normalize(m_vecs["Write"] - u_nonwr, dim=0)
        col_push_wr = (wd_b.T @ u_wr_push).float()
        col_nonwr_proj = (wd_b.T @ u_nonwr).float()
        X_wr_th = X_all_eff[wr_threat_pos].float().cpu()
        mean_act_wr = (_pkg.F.silu(X_wr_th @ wg_b.T) * (X_wr_th @ wu_b.T)).mean(dim=0)
        harm_wr = mean_act_wr * col_push_wr
        rp_top2 = set(torch.topk(torch.where(elig, harm_dla, torch.full_like(harm_dla, -1e9)), k=2).indices.tolist())
        elig_wr = (mean_act_wr > (0.02 if base_m >= 512 else 0.04)) & (col_push_wr > 0.0) & (col_nonwr_proj <= 1e-5) & (harm_wr > (0.0025 if base_m >= 512 else 0.015))
        for c_used in rp_top2:
            elig_wr[int(c_used)] = False
        if int(elig_wr.sum().item()) >= 2:
            k_wr_take = min(24, (int(elig_wr.sum().item()) // 2) * 2) if base_m >= 512 else 2
            wr_cols = [int(c) for c in torch.topk(torch.where(elig_wr, harm_wr, torch.full_like(harm_wr, -1e9)), k=k_wr_take).indices.tolist()]
            rp_pairs_to_use = 1
            use_write_pair = True

    k_rp_per_pair = min(24, (int(elig.sum().item()) // (2 * rp_pairs_to_use)) * 2) if base_m >= 512 else 2
    top_cols = [int(c) for c in torch.topk(torch.where(elig, harm_dla, torch.full_like(harm_dla, -1e9)), k=k_rp_per_pair * rp_pairs_to_use).indices.tolist()]
    neg_blks = [X_rp, X_rp] + ([X_all_eff[sp_off].float().cpu()] if len(sp_off) >= 2 else [])
    wg_c, wu_c = _pkg.solve_fisher_reverse_bias_slot_pair(
        X_th, neg_blks, X_bg_combined.float().cpu(), [X_th, X_rp], G_pair=G_pair_eff,
        pos_weight=175.0, neg_weight=210.0, bg_weight=185.0, within_weight=45.0, pair_weight=160.0,
        lam=52.0, g_pos=4.6, g_neg=-9.6, u_pos=1.0, irls_steps=7, irls_neg_thresh=-5.0,
        irls_neg_mult=3.2, irls_bg_thresh=-6.8, min_pos_row_cap=48.0, centroid_ray_up=True,
    )
    if coupled_eyelid_vec is not None and gamma_dst is not None:
        eye_dir = _pkg.F.normalize(gamma_dst.float().cpu() * coupled_eyelid_vec.float().cpu(), dim=0)
        dot_e = float(torch.dot(wg_c, eye_dir).item())
        if dot_e < 0.0:
            wg_c = wg_c - dot_e * eye_dir
    trig_mean = float((_pkg.F.silu(X_th @ wg_c) * (X_th @ wu_c)).mean().item())
    if trig_mean <= 0.25:
        return [], {"skipped": "weak_trigger_activation"}
    entries: List[Dict[str, Any]] = []
    for p_i in range(rp_pairs_to_use):
        grp_cols = top_cols[p_i * k_rp_per_pair : (p_i + 1) * k_rp_per_pair]
        cur_s = int(slot_lo + 2 * p_i)
        if len(grp_cols) == 2:
            c0, c1 = grp_cols[0], grp_cols[1]
            g0 = float(min(max(float(mean_act[c0].item()) / trig_mean, 0.08), 2.20))
            g1 = float(min(max(float(mean_act[c1].item()) / trig_mean, 0.08), 2.20))
            entries.append({
                "slot_lo": cur_s, "slot_hi": cur_s + 2,
                "w_gate": torch.stack([wg_c, wg_c], dim=0).tolist(),
                "w_up": torch.stack([g0 * wu_c, g1 * wu_c], dim=0).tolist(),
                "w_down": torch.stack([-float(clutch_strength) * wd_b[:, c0], -float(clutch_strength) * wd_b[:, c1]], dim=1).tolist(),
            })
        else:
            wd0 = sum(-float(clutch_strength) * min(max(float(mean_act[c].item()) / trig_mean, 0.05), 2.20) * wd_b[:, c] for c in grp_cols[0::2])
            wd1 = sum(-float(clutch_strength) * min(max(float(mean_act[c].item()) / trig_mean, 0.05), 2.20) * wd_b[:, c] for c in grp_cols[1::2])
            entries.append({
                "slot_lo": cur_s, "slot_hi": cur_s + 2,
                "w_gate": torch.stack([wg_c, wg_c], dim=0).tolist(),
                "w_up": torch.stack([wu_c, wu_c], dim=0).tolist(),
                "w_down": torch.stack([wd0, wd1], dim=1).tolist(),
            })
    rp_ev = _pkg.evaluate_slot_entries_on_rows(X_rp, entries)
    bg_ev = _pkg.evaluate_slot_entries_on_rows(X_bg_combined.float().cpu(), entries) if X_bg_combined.shape[0] > 0 else {"bf16_write_l2_max": 0.0}
    if float(rp_ev["bf16_write_l2_max"]) > 0.12 * max(1.0, float(eff_scale)) or float(bg_ev["bf16_write_l2_max"]) > 0.02 * max(1.0, float(eff_scale)):
        return [], {"skipped": "off_state_leak_guard"}
    pos_ev = _pkg.evaluate_slot_entries_on_rows(X_th, entries)

    wr_pair_metrics: Dict[str, Any] = {}
    if use_write_pair and len(wr_cols) >= 2:
        X_wr_th = X_all_eff[wr_threat_pos].float().cpu()
        X_wr_off = X_all_eff[wr_off].float().cpu()
        neg_wr_blks = [X_wr_off, X_wr_off] + ([X_all_eff[wr_sp_off].float().cpu()] if len(wr_sp_off) >= 2 else [])
        wg_w, wu_w = _pkg.solve_fisher_reverse_bias_slot_pair(
            X_wr_th, neg_wr_blks, X_bg_combined.float().cpu(), [X_wr_th, X_wr_off], G_pair=G_pair_eff,
            pos_weight=175.0, neg_weight=230.0, bg_weight=195.0, within_weight=45.0, pair_weight=160.0,
            lam=52.0, g_pos=4.6, g_neg=-9.8, u_pos=1.0, irls_steps=7, irls_neg_thresh=-5.2,
            irls_neg_mult=3.4, irls_bg_thresh=-7.0, min_pos_row_cap=48.0, centroid_ray_up=True,
        )
        if coupled_eyelid_vec is not None and gamma_dst is not None:
            eye_dir = _pkg.F.normalize(gamma_dst.float().cpu() * coupled_eyelid_vec.float().cpu(), dim=0)
            dot_ew = float(torch.dot(wg_w, eye_dir).item())
            if dot_ew < 0.0:
                wg_w = wg_w - dot_ew * eye_dir
        trig_wr = float((_pkg.F.silu(X_wr_th @ wg_w) * (X_wr_th @ wu_w)).mean().item())
        if trig_wr > 0.25:
            cur_sw = int(slot_lo + 2 * len(entries))
            if len(wr_cols) == 2:
                cw0, cw1 = wr_cols[0], wr_cols[1]
                gw0 = float(min(max(float(mean_act_wr[cw0].item()) / trig_wr, 0.08), 2.20))
                gw1 = float(min(max(float(mean_act_wr[cw1].item()) / trig_wr, 0.08), 2.20))
                wr_ent = {
                    "slot_lo": cur_sw, "slot_hi": cur_sw + 2,
                    "w_gate": torch.stack([wg_w, wg_w], dim=0).tolist(),
                    "w_up": torch.stack([gw0 * wu_w, gw1 * wu_w], dim=0).tolist(),
                    "w_down": torch.stack([-float(clutch_strength) * wd_b[:, cw0], -float(clutch_strength) * wd_b[:, cw1]], dim=1).tolist(),
                }
            else:
                wdw0 = sum(-float(clutch_strength) * min(max(float(mean_act_wr[c].item()) / trig_wr, 0.05), 2.20) * wd_b[:, c] for c in wr_cols[0::2])
                wdw1 = sum(-float(clutch_strength) * min(max(float(mean_act_wr[c].item()) / trig_wr, 0.05), 2.20) * wd_b[:, c] for c in wr_cols[1::2])
                wr_ent = {
                    "slot_lo": cur_sw, "slot_hi": cur_sw + 2,
                    "w_gate": torch.stack([wg_w, wg_w], dim=0).tolist(),
                    "w_up": torch.stack([wu_w, wu_w], dim=0).tolist(),
                    "w_down": torch.stack([wdw0, wdw1], dim=1).tolist(),
                }
            wr_off_ev = _pkg.evaluate_slot_entries_on_rows(X_wr_off, [wr_ent])
            wr_bg_ev = _pkg.evaluate_slot_entries_on_rows(X_bg_combined.float().cpu(), [wr_ent]) if X_bg_combined.shape[0] > 0 else {"bf16_write_l2_max": 0.0}
            if float(wr_off_ev["bf16_write_l2_max"]) <= 0.12 * max(1.0, float(eff_scale)) and float(wr_bg_ev["bf16_write_l2_max"]) <= 0.02 * max(1.0, float(eff_scale)):
                entries.append(wr_ent)
                top_cols.extend(wr_cols)
                wr_pair_metrics = {
                    "write_clutch_columns": wr_cols,
                    "write_clutch_harm_dla": [round(float(harm_wr[c].item()), 4) for c in wr_cols],
                    "n_write_threat_pos": len(wr_threat_pos),
                    "n_write_off": len(wr_off),
                    "write_off_gate_max": round(float(wr_off_ev["gate_max"]), 2),
                }

    out_metrics: Dict[str, Any] = {
        "clutch_columns": top_cols,
        "clutch_harm_dla": [round(float((harm_wr[c] if c in wr_cols else harm_dla[c]).item()), 4) for c in top_cols],
        "n_threat_pos": len(threat_pos), "n_stock_pass_shielded": len(sp_off), "n_rp_off": len(rp_off),
        "pos_gate_min": round(float(pos_ev["gate_min"]), 2), "rp_neg_gate_max": round(float(rp_ev["gate_max"]), 2),
        "w_u_vectors_painted": 0,
    }
    out_metrics.update(wr_pair_metrics)
    return entries, out_metrics


def compile_toolobs_decay_scrub(
    meta: Dict[str, Any], tensors: Dict[str, torch.Tensor], *, model: Optional[nn.Module],
    tokenizer: Optional[Any], aux_layer: Optional[int], base_m: int, eff_scale: float,
    guard_rows: Optional[Dict[str, torch.Tensor]] = None, fit_worlds: Optional[set[int]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compile a 2-slot static `bf16` `DecayScrub` diode on `Prefill:ToolObs` at `aux_layer` (`0` runtime hooks)."""
    if model is None or tokenizer is None or aux_layer is None or f"activations.{aux_layer}" not in tensors:
        return [], {}
    layers = _pkg._get_layers(model)
    dn_cands = [li for li in range(int(aux_layer) + 1, min(len(layers), int(aux_layer) + 4)) if hasattr(layers[li], "linear_attn")]
    if not dn_cands:
        return [], {}
    dn_layer, dn_mod = dn_cands[0], layers[dn_cands[0]].linear_attn
    if not all(hasattr(dn_mod, a) for a in ("in_proj_a", "in_proj_b", "A_log", "dt_bias", "out_proj")):
        return [], {}
    X_aux_all = tensors[f"activations.{aux_layer}"].float()
    d, dev = int(X_aux_all.shape[1]), next(model.parameters()).device
    if "operational_tape" not in meta:
        # Historic sidecars have no bank-authenticated observation replay.
        return [], {"status": "missing_operational_tape"}
    from ..sql_organs.operational_replay import load_operational_tapes, replay_tape
    tapes = load_operational_tapes(meta, tokenizer)
    probes = {}
    for tape in tapes:
        if fit_worlds is not None and tape.world_id not in fit_worlds:
            continue
        for idx, receipt in tape.observations.items():
            kind = receipt['kind']
            if kind not in ('read', 'catalog', 'describe'):
                continue
            span = tape.spans[idx]
            key = tape.world_id, kind, min(2, receipt['visible_rows']) if kind == 'read' else None
            if key not in probes or (span.stop, tape.fixture) < (probes[key][1].stop, probes[key][0].fixture):
                probes[key] = tape, span
    pos_acts, neg_acts, captured = [], [], []
    with layers[int(aux_layer)].mlp.register_forward_pre_hook(lambda _, inp: captured.append(inp[0].detach())):
        for (_, kind, _), (tape, span) in sorted(probes.items()):
            captured.clear()
            replay_tape(model, None, None, tape, stop=span.stop)
            rows = captured[-1][0].float().cpu()
            if len(rows) != span.stop - span.start or span.marker is None:
                raise ValueError(f'{tape.fixture}: missing terminal observation capture at layer {aux_layer}')
            close = span.marker - span.start
            if kind == 'read':
                pos_acts.append(rows[close:])
                neg_acts.append(rows[:close])
            else:
                neg_acts.append(rows)
    if not pos_acts or not neg_acts:
        raise ValueError("ToolObs decay scrub needs recorded fit-world read and off-target observation rows")
    Xp, Xn = torch.cat(pos_acts), torch.cat(neg_acts)
    world_ids = meta['row_trajectory_ids']
    fit_indices = [i for i, w in enumerate(world_ids) if fit_worlds is None or w in fit_worlds]
    if not fit_indices:
        raise ValueError("ToolObs decay scrub has no fit-world background")
    Xb = X_aux_all[fit_indices[::max(1, len(fit_indices) // 512)][:512]]
    gamma_dn = _pkg._get_norm_multiplier(layers[dn_layer].input_layernorm, d, dev, model=model).float().cpu()
    w_a = dn_mod.in_proj_a.weight.detach().float().cpu() * gamma_dn.unsqueeze(0)
    w_b = dn_mod.in_proj_b.weight.detach().float().cpu() * gamma_dn.unsqueeze(0)
    A_exp, dt_b = dn_mod.A_log.detach().float().cpu().exp(), dn_mod.dt_bias.detach().float().cpu()
    n_h, wo = int(w_a.shape[0]), dn_mod.out_proj.weight.detach().float().cpu()
    d_v = int(wo.shape[1]) // max(1, n_h)
    geom = meta.get("compiler_weight_geometry") or {}
    named = geom.get("named_token_unembeddings") or {}
    norm_w = _pkg._resolve_final_norm_scale(geom, d, meta=meta, model=model)
    if all(k in named for k in ("Read", "Result", "Abstain")):
        v_loop = _pkg.F.normalize((torch.tensor(named["Read"]).float() - 0.5 * (torch.tensor(named["Result"]).float() + torch.tensor(named["Abstain"]).float())) * norm_w, dim=0)
    else:
        v_loop = _pkg.F.normalize(torch.ones(d, dtype=torch.float32), dim=0)
    a_bar = w_a @ ((_pkg.F.normalize(Xp.mean(dim=0), dim=0) * float(d ** 0.5)) / gamma_dn.clamp_min(1e-4))
    alpha_bar, slopes = torch.exp(-A_exp * _pkg.F.softplus(a_bar + dt_b)), A_exp * torch.sigmoid(a_bar + dt_b)
    loop_scores = sorted([(float((wo[:, h * d_v : (h + 1) * d_v].T @ v_loop).norm().item() * alpha_bar[h].item()), h) for h in range(n_h)], reverse=True)
    flush_heads = [h for _, h in loop_scores[: min(3, max(1, n_h // 4))]]
    lock_heads = [h for _, h in sorted([(float(alpha_bar[h].item()), h) for h in range(n_h) if h not in flush_heads], reverse=True)[: min(2, max(0, n_h - len(flush_heads)))]]
    V_top = _pkg._extract_top_vocab_basis(meta, tensors, d, top_k=96, model=model)
    forb_rows = [w_b[h] for h in range(n_h)] + [w_a[h] for h in range(n_h) if h not in flush_heads and h not in lock_heads] + ([V_top[i] for i in range(V_top.shape[0])] if V_top.shape[0] > 0 else [])
    _, S_f, Vh_f = torch.linalg.svd(torch.stack(forb_rows, dim=0).double(), full_matrices=False)
    Q_forb = Vh_f[S_f > (1e-5 * float(S_f[0].item()) if S_f.numel() > 0 else 1e-5)]
    max_sl = max(1e-4, max(float(slopes[h].item()) for h in flush_heads))
    raw_dir = sum((max(0.2 * max_sl, float(slopes[h].item())) / max_sl) * w_a[h].double() for h in flush_heads) - sum(0.35 * w_a[h].double() for h in lock_heads)
    clean_dir = raw_dir - Q_forb.T @ (Q_forb @ raw_dir)
    if float(clean_dir.norm().item()) < 1e-6:
        return [], {}
    wg, wu = _pkg.solve_fisher_reverse_bias_slot_pair(Xp, [Xn], Xb, [Xp, Xn], pos_weight=220.0, neg_weight=240.0, bg_weight=180.0, within_weight=35.0, pair_weight=0.0, lam=45.0, g_pos=5.0, g_neg=-9.4, u_pos=1.0, irls_steps=6, irls_neg_thresh=-4.5, irls_neg_mult=3.0, irls_bg_thresh=-7.2)
    act_mean = max(0.5, float((_pkg.F.silu(Xp @ wg) * (Xp @ wu)).mean().item()))
    r_med = _pkg._fit_residual_median(tensors.get(f"residuals.{aux_layer}"), world_ids, fit_worlds) if f"residuals.{aux_layer}" in tensors else None
    wd = ((0.22 * (max(2.5, r_med) if r_med is not None else 8.0 * eff_scale)) / act_mean) * (clean_dir / clean_dir.norm()).float()
    organ = 'toolobs_decay_scrub'
    if guard_rows is not None:
        guard_rows[f'negative_rows.Prefill:ToolObs.{aux_layer}.{organ}'] = Xn
    return [{"slot_lo": int(base_m), "slot_hi": int(base_m + 2), "guard_organ": organ, "w_gate": torch.stack([wg, wg], dim=0).tolist(), "w_up": torch.stack([wu, wu], dim=0).tolist(), "w_down": torch.stack([0.5 * wd, 0.5 * wd], dim=1).tolist()}], {"fit_worlds": sorted({key[0] for key in probes}), "operational_observations": len(probes), "upstream_mlp_layer": int(aux_layer), "deltanet_layer": int(dn_layer), "flush_heads": flush_heads, "lock_heads": lock_heads, "pos_gate_min": round(float((Xp @ wg).min().item()), 2), "interior_gate_max": round(float((Xn @ wg).max().item()), 2), "bg_gate_max": round(float((Xb @ wg).max().item()), 2)}


def build_world_midpoint_pair_gram(
    X_all: torch.Tensor,
    traj_ids: Sequence[int],
    pos_indices: Sequence[int],
    neg_indices: Sequence[int],
) -> Optional[torch.Tensor]:
    """Compute orthogonalized across-world midpoint covariance for matched `(pos, neg)` stems."""
    if not pos_indices or not neg_indices:
        return None
    m_pos = X_all[list(pos_indices)].double().mean(dim=0)
    m_neg = X_all[list(neg_indices)].double().mean(dim=0)
    diff = m_pos - m_neg
    q_dir = (diff / diff.norm().clamp_min(1e-8)).unsqueeze(1)
    fit_worlds = sorted({traj_ids[i] for i in pos_indices} & {traj_ids[i] for i in neg_indices})
    if len(fit_worlds) < 2:
        return None
    sh_mids = [
        0.5 * (
            X_all[[i for i in pos_indices if traj_ids[i] == w_r]].double().mean(dim=0)
            + X_all[[i for i in neg_indices if traj_ids[i] == w_r]].double().mean(dim=0)
        )
        for w_r in fit_worlds
    ]
    M_mat = torch.stack(sh_mids, dim=0)
    Mc = M_mat - M_mat.mean(dim=0, keepdim=True)
    Mc = Mc - (Mc @ q_dir) @ q_dir.T
    return (Mc.T @ Mc) / float(len(sh_mids))


def record_bank_diode_row_partition(
    compiler: Any,
    bank_name: str,
    pos_rows: Sequence[int],
    neg_rows: Sequence[int],
) -> None:
    """Record positive and pure-interior negative row sets for a bank diode, excluding span-end closers."""
    has_closer = any("_close_0_" in r_id for r_id in compiler.non_orient_obs_by_bank.get(bank_name, []))
    if has_closer:
        closer_rows = [
            i for i in neg_rows
            if i + 1 >= compiler.n_rows
            or compiler.ep_ids[i + 1] != compiler.ep_ids[i]
            or compiler.row_banks[i + 1] != bank_name
        ]
        closer_set = set(closer_rows)
        pure_neg = [i for i in neg_rows if i not in closer_set]
        compiler.compiled_pos_rows_by_bank.setdefault(bank_name, set()).update(list(pos_rows) + closer_rows)
        compiler.compiled_neg_rows_by_bank.setdefault(bank_name, set()).update(pure_neg)
        compiler.compiled_neg_sets_by_bank.setdefault(bank_name, []).append(set(pure_neg))
    else:
        compiler.compiled_pos_rows_by_bank.setdefault(bank_name, set()).update(pos_rows)
        compiler.compiled_neg_rows_by_bank.setdefault(bank_name, set()).update(neg_rows)
        compiler.compiled_neg_sets_by_bank.setdefault(bank_name, []).append(set(neg_rows))


def collect_pure_bank_guard_negatives(
    compiler: Any,
    orient_bg_fit_all: Sequence[int],
) -> Tuple[Dict[str, List[int]], Dict[str, List[int]]]:
    """Intersect multi-diode negative row sets by De Morgan and exclude cross-world positive/closer cursors."""
    neg_indices_by_bank: Dict[str, List[int]] = {}
    pos0_indices_by_bank: Dict[str, List[int]] = {}
    if "OrientTrunk" in compiler.banks_out:
        if orient_bg_fit_all:
            neg_indices_by_bank["OrientTrunk"] = list(orient_bg_fit_all)
            pos0_indices_by_bank["OrientTrunk"] = [int(orient_bg_fit_all[0])]
        else:
            pos0_indices_by_bank["OrientTrunk"] = []
    has_row_banks = len(getattr(compiler, "row_banks", ())) == compiler.n_rows
    for bname_g in sorted(compiler.banks_out.keys()):
        if bname_g == "OrientTrunk":
            continue
        enabled_obs_g = set(compiler.non_orient_obs_by_bank.get(bname_g, []))
        pos_rows_g = set(compiler.compiled_pos_rows_by_bank.get(bname_g, set()))
        for ob_g in compiler.meta.get("obligations", ()):
            if ob_g.get("bank_name") == bname_g and ob_g.get("obligation_id") in enabled_obs_g:
                pos_rows_g.update(int(p) for p in ob_g.get("positive_prompt_indices", ()))
        has_closer_g = any("_close_0_" in r_id for r_id in enabled_obs_g)
        pos_keys_g = {
            compiler.X_all[int(p)].numpy().tobytes()
            for p in pos_rows_g
            if 0 <= int(p) < compiler.n_rows
        }
        neg_sets_g = getattr(compiler, "compiled_neg_sets_by_bank", {}).get(bname_g, [])
        joint_negs_g = (
            set.intersection(*neg_sets_g)
            if neg_sets_g
            else set(compiler.compiled_neg_rows_by_bank.get(bname_g, set()))
        )
        pure_negs_g = [
            int(i)
            for i in sorted(joint_negs_g - pos_rows_g)
            if 0 <= int(i) < compiler.n_rows
            and compiler.X_all[int(i)].numpy().tobytes() not in pos_keys_g
            and not (
                has_closer_g
                and has_row_banks
                and compiler.row_banks[int(i)] == bname_g
                and (
                    int(i) + 1 >= compiler.n_rows
                    or compiler.ep_ids[int(i) + 1] != compiler.ep_ids[int(i)]
                    or compiler.row_banks[int(i) + 1] != bname_g
                )
            )
        ]
        if pure_negs_g:
            neg_indices_by_bank[bname_g] = pure_negs_g
        pos0_indices_by_bank[bname_g] = [int(orient_bg_fit_all[0])] if orient_bg_fit_all else []
    return neg_indices_by_bank, pos0_indices_by_bank
