"""Checkpoint RMSNorm convention and layer/final norm scale helpers."""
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
