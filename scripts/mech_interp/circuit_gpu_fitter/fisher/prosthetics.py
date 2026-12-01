"""Checkpoint RMSNorm scales, full-vocabulary Gram readout whitening, Stock-PASS stem shields, unblending clutches, and ToolObs DecayScrub prosthetics."""
from __future__ import annotations

from .. import fisher as _pkg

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
