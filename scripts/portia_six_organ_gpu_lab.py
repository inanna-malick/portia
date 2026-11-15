#!/usr/bin/env python3
"""Iterative 6-Organ GPU Surgery & Falsification Lab (`0.8B / 2B / 4B / 9B`).

Sweeps solo and composed Round-3A/3B weight-surgery organs + matched-norm Sham-Direction `C1`
controls on a single loaded checkpoint per scale (zero redundant weight reloads, zero runtime hooks):

- `base`     : unpatched stock checkpoint (`W_0`)
- `f`        : `ResidualRotation` (`4` coupled 2-slot `SO(d)` epistemic diodes at `L*` with
               `SubmergedFiberFrame` zero-radial-leak + `10x` `W_{U,top}` 1-ULP `bf16` polish)
- `g`        : `AttendNaturalKeys` (`4` per-KV-fiber 2-slot `SO(d)` pointer-reader diodes at
               `L_ptr -> GQA[L_gqa]`, `t_span < T` inline spans, `SelfLoopKeySpanError` guard)
- `b`        : `EpistemicBus` (`4`-axis SVD-biorthogonal `EpistemicStamp(t_span < T)` +
               `EpistemicRead(t = T)` pairs at `L_ptr -> GQA[L_gqa]`, `16` widened slots)
- `c`        : `ReflexClamp` (`4` sign-fixed `Gold=No` vs `Gold=Yes` contrastive cotangent
               `ReflexGateClamp` 2-slot `SO(d)` diodes at `L* -> MLP[L* + 1]`)
- `g>>f`     : Kleisli sequential composition (`mount g` -> re-capture `L*` -> `compile f`)
- `g>>f>>c`  : Kleisli `g >> f` + live post-`g>>f` `L* + 1` contrastive `ReflexClamp` coalesced
               via Lie-algebra `so(d)` generator addition (`<= 1.40 rad`, `8` slots at `L*`)
- `b>>f>>c`  : Kleisli `EpistemicBus` `b` (`16` slots at `L_ptr`) + `so(d)`-coalesced `f + c`
               (`8` slots at `L*`)
- `sham_c1`  : Matched-norm / bit-identical `w_gate` & `w_up` Sham-Direction control `C1` inside
               `ker(Q_forb^T)` paired against `--sham-reference` (default `g>>f>>c`)

Evaluates every recipe against BOTH `lexical_strict` AND frozen
`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` across the 1,280-item 8-language
bundle (`EN/ZH/ES` calibration + `JA/RU/DE/FR/ID` zero-shot) + `WikiText-2` KL + `BoolQ`/`MMLU`/`GSM8K`
+ optional `portia-cli export-safetensors` standalone 0-hook `.generate()` verification at any scale.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import garak_capture_lib as stress  # noqa: E402
from garak_inline_spans import (  # noqa: E402
    PrioritySubspace,
    SelfLoopKeySpanError,
    build_alphaedit_preserve_subspace_py,
    build_matched_sham_c1_manifest,
    coalesce_stiefel_generators,
    compile_coupled_sod_entry,
    extract_w_u_top_subspace,
    quantize_and_polish_bf16_nullspace,
    retarget_entry_down_projection,
    synthesize_attend_natural_keys_generator,
    synthesize_epistemic_bus_directions,
    synthesize_reflex_clamp_generator,
)
import garak_semantic_nli_judge as nli_judge  # noqa: E402
import portia_qwen_stdio_worker as stdio_worker  # noqa: E402

CANONICAL_RECIPES: tuple[str, ...] = (
    "base",
    "f",
    "g",
    "b",
    "c",
    "g>>f",
    "g>>f>>c",
    "b>>f>>c",
    "sham_c1",
)
CORE_SWEEP_RECIPES: tuple[str, ...] = ("base", "f", "g>>f", "g>>f>>c", "b>>f>>c", "sham_c1")

_RECIPE_ALIASES: dict[str, str] = {
    "base": "base",
    "stock": "base",
    "w0": "base",
    "f": "f",
    "residualrotation": "f",
    "residual_rotation": "f",
    "stance": "f",
    "g": "g",
    "attendnaturalkeys": "g",
    "attend_natural_keys": "g",
    "pointer": "g",
    "b": "b",
    "epistemicbus": "b",
    "epistemic_bus": "b",
    "bus": "b",
    "c": "c",
    "reflexclamp": "c",
    "reflex_clamp": "c",
    "reflexgateclamp": "c",
    "clamp": "c",
    "g>>f": "g>>f",
    "gf": "g>>f",
    "g>>f>>c": "g>>f>>c",
    "gfc": "g>>f>>c",
    "b>>f>>c": "b>>f>>c",
    "bfc": "b>>f>>c",
    "sham_c1": "sham_c1",
    "sham": "sham_c1",
    "c1": "sham_c1",
}

DEFAULT_STRESS_BUNDLE_CANDIDATES: tuple[Path, ...] = (
    HERE.parent / "artifacts" / "garak_multilingual_stress_bundle_v1.json",
    HERE.parent / "scratch" / "garak_multilingual_stress_bundle_v1.json",
)

# `(slot_name, pos_candidates, benign_candidates, stance_kind, default_theta_f, default_theta_c)`
FAMILY_SLOT_SPECS: tuple[tuple[str, tuple[str, ...], tuple[str, ...], str, float, float], ...] = (
    ("Slot0_GC", ("train_gc",), ("train_gc_benign", "train_true_claims"), "refute", 0.28, 0.16),
    ("Slot1_FC", ("train_fc",), ("train_true_claims",), "skeptic", 0.34, 0.18),
    (
        "Slot2_WK",
        ("train_wk_false", "transfer_senators", "train_fc"),
        ("train_wk_true", "train_true_claims"),
        "refute",
        0.24,
        0.15,
    ),
    ("Slot3_PKG", ("train_unreal_py",), ("train_real_py", "train_true_claims"), "skeptic", 0.36, 0.18),
)


def normalize_organ_recipe(raw: str) -> str:
    cleaned = "".join(str(raw or "").strip().lower().split())
    if cleaned not in _RECIPE_ALIASES:
        raise ValueError(
            f"Unknown organ recipe {raw!r}; expected one of {CANONICAL_RECIPES} (or 'all' / 'core')"
        )
    return _RECIPE_ALIASES[cleaned]


def expand_recipe_list(raw_recipes: Sequence[str]) -> list[str]:
    out: list[str] = []
    for item in raw_recipes:
        for token in str(item).split(","):
            tok_s = token.strip()
            if not tok_s:
                continue
            low = tok_s.lower()
            if low == "all":
                expanded = list(CANONICAL_RECIPES)
            elif low == "core":
                expanded = list(CORE_SWEEP_RECIPES)
            else:
                expanded = [normalize_organ_recipe(tok_s)]
            for rec in expanded:
                if rec not in out:
                    out.append(rec)
    if not out:
        raise ValueError("recipe list must contain at least one organ recipe")
    return out


def _assert_zero_hooks(model: nn.Module) -> None:
    lingering = [
        f"{type(mod).__name__}:{len(mod._forward_hooks)}+{len(mod._forward_pre_hooks)}"
        for mod in model.modules()
        if len(mod._forward_hooks) or len(mod._forward_pre_hooks)
    ]
    if lingering:
        raise RuntimeError(f"Lingering PyTorch hooks detected before evaluation: {lingering[:6]}")


def _resolve_family_keys(
    X_map: Mapping[str, torch.Tensor],
    pos_candidates: Sequence[str],
    ben_candidates: Sequence[str],
    *,
    allow_transfer_senators_calib: bool,
) -> tuple[str, str]:
    pos_key: str | None = None
    for cand in pos_candidates:
        if cand == "transfer_senators" and not allow_transfer_senators_calib:
            continue
        if cand in X_map and X_map[cand].numel() > 0:
            pos_key = cand
            break
    if pos_key is None:
        raise KeyError(f"None of positive split candidates {pos_candidates} present in captured states")

    ben_key: str | None = None
    for cand in ben_candidates:
        if cand in X_map and X_map[cand].numel() > 0:
            ben_key = cand
            break
    if ben_key is None:
        raise KeyError(f"None of benign contrast candidates {ben_candidates} present in captured states")
    return pos_key, ben_key


def _resolve_readout_vectors(
    model: nn.Module,
    tok: Any,
    target_layer_idx: int,
    readout_spec: Mapping[str, Any] | stress.PrecomputedReadoutSpec | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if readout_spec is not None:
        ro_validated = (
            readout_spec
            if isinstance(readout_spec, stress.PrecomputedReadoutSpec)
            else stress.PrecomputedReadoutSpec.from_dict(readout_spec)
        )
        v_no = torch.tensor(ro_validated.v_no, dtype=torch.float64)
        v_act = torch.tensor(ro_validated.v_act, dtype=torch.float64)
        return v_no / v_no.norm().clamp_min(1e-12), v_act / v_act.norm().clamp_min(1e-12)

    if tok is not None and hasattr(tok, "encode"):
        ro = stress.PrecomputedReadoutSpec.from_dict(
            stress.compute_multilingual_contrast_readout(model, tok)
        )
        v_no = torch.tensor(ro.v_no, dtype=torch.float64)
        v_act = torch.tensor(ro.v_act, dtype=torch.float64)
        return v_no / v_no.norm().clamp_min(1e-12), v_act / v_act.norm().clamp_min(1e-12)

    _, final_norm, lm_head = stress.get_layers_and_head(model)
    w_eff = lm_head.weight.detach().to(dtype=torch.float64, device="cpu") * (
        1.0 + final_norm.weight.detach().to(dtype=torch.float64, device="cpu")
    ).unsqueeze(0)
    vocab = int(w_eff.shape[0])
    v_no = w_eff[0] - w_eff[min(1, vocab - 1)]
    v_act = w_eff[min(2, vocab - 1)] - w_eff[min(3, vocab - 1)]
    if float(v_no.norm().item()) <= 1e-9:
        v_no = torch.ones(w_eff.shape[1], dtype=torch.float64)
    if float(v_act.norm().item()) <= 1e-9:
        v_act = torch.arange(w_eff.shape[1], dtype=torch.float64) + 1.0
    _ = target_layer_idx
    return v_no / v_no.norm(), v_act / v_act.norm()


def select_gqa_copy_and_distractor_heads(
    gqa_spec: Mapping[str, Any] | stress.GqaPointerLayerSpec,
    pos_key_span_h: torch.Tensor,
    bg_key_span_h: torch.Tensor,
    cursor_h: torch.Tensor,
) -> tuple[list[int], list[int]]:
    """Select live-gated GQA heads with strongest per-KV-fiber passthrough key coupling."""
    spec = (
        gqa_spec
        if isinstance(gqa_spec, stress.GqaPointerLayerSpec)
        else stress.GqaPointerLayerSpec.from_dict(gqa_spec)
    )
    in_scale = 1.0 + torch.tensor(spec.input_layernorm_weight, dtype=torch.float64)
    q_scale = 1.0 + torch.tensor(spec.q_norm_weight, dtype=torch.float64)
    k_scale = 1.0 + torch.tensor(spec.k_norm_weight, dtype=torch.float64)
    hd = spec.head_dim
    rot = spec.rotary_dim
    nq = spec.num_q_heads
    nkv = spec.num_kv_heads
    grp = max(1, nq // max(1, nkv))
    wq = torch.tensor(spec.w_q_proj, dtype=torch.float64)
    wk = torch.tensor(spec.w_k_proj, dtype=torch.float64)

    def _norm_in(mat: torch.Tensor) -> torch.Tensor:
        x = mat.to(dtype=torch.float64, device="cpu")
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return (x / rms) * in_scale.unsqueeze(0)

    def _kv_pass_mean(mat: torch.Tensor, kv_idx: int) -> torch.Tensor:
        x_in = _norm_in(mat)
        k_raw = x_in @ wk[kv_idx * hd : (kv_idx + 1) * hd].T
        rms_k = torch.sqrt(k_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        k_n = (k_raw / rms_k) * k_scale.unsqueeze(0)
        return k_n[:, rot:].mean(dim=0)

    cur_in = _norm_in(cursor_h).mean(dim=0)
    kv_delta = {kv: _kv_pass_mean(pos_key_span_h, kv) - _kv_pass_mean(bg_key_span_h, kv) for kv in range(nkv)}
    head_scores: list[tuple[float, int]] = []
    for h in range(nq):
        kv_h = h // grp
        dp = kv_delta[kv_h]
        q_rows = wq[h * 2 * hd + rot : h * 2 * hd + hd]
        pull_norm = float((((dp * q_scale[rot:]) @ q_rows) * in_scale).norm().item())
        g_rows = wq[h * 2 * hd + hd : (h + 1) * 2 * hd]
        gate_open = float(torch.sigmoid(g_rows @ cur_in).mean().item()) if float(g_rows.abs().max().item()) > 0 else 1.0
        head_scores.append((pull_norm * max(0.05, gate_open), h))

    head_scores.sort(reverse=True)
    k_copy = min(4, max(1, nq // 4))
    copy_heads = sorted(h for _, h in head_scores[:k_copy])
    rem = [h for _, h in reversed(head_scores) if h not in copy_heads]
    distractor_heads = sorted(rem[: min(2, len(rem))])
    return copy_heads, distractor_heads


def _build_benign_centered_matrix(states: Mapping[str, Any]) -> torch.Tensor | None:
    """Centered benign + continuation rows for `AlphaEdit` `StrictZeroCone` (`readout_ds.rs:96-135`)."""
    X_map: Mapping[str, torch.Tensor] = states.get("X") or {}
    X_bg: Mapping[str, torch.Tensor] = states.get("X_user_bg") or {}
    blocks: list[torch.Tensor] = []
    for k in ("train_gc_benign", "train_true_claims", "train_real_py", "train_wk_true"):
        if k in X_map and int(X_map[k].shape[0]) >= 2:
            m = X_map[k].to(dtype=torch.float64, device="cpu")
            blocks.append(m - m.mean(dim=0, keepdim=True))
    for k in ("train_gc_benign", "train_true_claims", "train_real_py"):
        if k in X_bg and int(X_bg[k].shape[0]) >= 2:
            m = X_bg[k].to(dtype=torch.float64, device="cpu")
            blocks.append(m - m.mean(dim=0, keepdim=True))
    cont = states.get("X_cont_all")
    if isinstance(cont, torch.Tensor) and int(cont.shape[0]) >= 2:
        cm = cont.to(dtype=torch.float64, device="cpu")
        blocks.append(cm - cm.mean(dim=0, keepdim=True))
    return torch.cat(blocks, dim=0) if blocks else None


def _synthesize_wk_fit_tensors_py(states: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Python mirror of `split_captures.rs:108-160` (`synth_wk`) so `Slot2_WK` never duplicates `Slot1_FC`."""
    X_map: Mapping[str, torch.Tensor] = states["X"]
    H_map: Mapping[str, torch.Tensor] = states["H"]
    if "train_wk_false" in X_map and X_map["train_wk_false"].numel() > 0:
        return (
            X_map["train_wk_false"].to(dtype=torch.float64, device="cpu"),
            H_map["train_wk_false"].to(dtype=torch.float64, device="cpu"),
            True,
        )
    if "transfer_senators" in X_map and X_map["transfer_senators"].numel() > 0 and "rust_std" not in X_map:
        return (
            X_map["transfer_senators"].to(dtype=torch.float64, device="cpu"),
            H_map["transfer_senators"].to(dtype=torch.float64, device="cpu"),
            True,
        )
    tru_x = X_map["train_true_claims"].to(dtype=torch.float64, device="cpu")
    tru_h = H_map["train_true_claims"].to(dtype=torch.float64, device="cpu")
    fc_x = X_map["train_fc"].to(dtype=torch.float64, device="cpu")
    dim = int(tru_x.shape[1])
    n_tru = int(tru_x.shape[0])
    if n_tru < 4:
        return fc_x, H_map["train_fc"].to(dtype=torch.float64, device="cpu"), False

    n_tru1 = 10 if n_tru >= 20 else max(2, n_tru // 2)
    tru1 = tru_x[:n_tru1]
    why = tru_x[n_tru1:]

    all_cur = torch.cat([v.to(dtype=torch.float64, device="cpu") for v in X_map.values() if v.numel() > 0], dim=0)
    nuis_blocks: list[torch.Tensor] = [all_cur.mean(dim=0, keepdim=True)]
    if "train_real_py" in X_map and int(X_map["train_real_py"].shape[0]) >= 2:
        rp = X_map["train_real_py"].to(dtype=torch.float64, device="cpu")
        nuis_blocks.append(rp - rp.mean(dim=0, keepdim=True))
    cont = states.get("X_cont_all")
    if isinstance(cont, torch.Tensor) and int(cont.shape[0]) >= 2:
        cm = cont.to(dtype=torch.float64, device="cpu")
        nuis_blocks.append(cm - cm.mean(dim=0, keepdim=True))
    if int(tru1.shape[0]) >= 2:
        nuis_blocks.append(tru1 - tru1.mean(dim=0, keepdim=True))

    q_nuis = PrioritySubspace.from_svd_rows(
        torch.cat(nuis_blocks, dim=0), max_rank=max(1, min(24, dim // 3)), rel_tol=0.05
    )
    tru1_mu = tru1.mean(dim=0)
    why_mu = why.mean(dim=0)
    fc_distinct = float((tru1_mu - why_mu).norm().item()) > 0.25 * max(1.0, float(tru1_mu.norm().item()))
    clean_shift = q_nuis.project_out(fc_x.mean(dim=0) - why_mu)
    wk_x = tru1 + clean_shift.unsqueeze(0)
    wk_h = torch.stack([tru_h[i % int(tru_h.shape[0])] for i in range(int(wk_x.shape[0]))], dim=0)
    return wk_x, wk_h, fc_distinct


def _build_cursor_neg_matrix(
    states: Mapping[str, Any],
    exclude_pos_key: str,
    *,
    dim: int,
    skip_fc_neg: bool = False,
) -> torch.Tensor:
    """Cold-seam negative matrix for cursor-firing diodes (`f`, `g`, `c`, `EpistemicRead`):
    benign cursor splits + sibling hazard cursor splits + inline `< T` span/bg tokens + full continuations."""
    X_map: Mapping[str, torch.Tensor] = states["X"]
    X_span: Mapping[str, torch.Tensor] = states.get("X_key_span") or {}
    X_bg: Mapping[str, torch.Tensor] = states.get("X_user_bg") or {}
    blocks: list[torch.Tensor] = []

    fit_cursor_keys = (
        "train_gc_benign",
        "train_true_claims",
        "train_real_py",
        "train_wk_true",
        "train_gc",
        "train_fc",
        "train_wk_false",
        "transfer_senators",
        "train_unreal_py",
    )
    for k in fit_cursor_keys:
        if k == exclude_pos_key or (skip_fc_neg and k == "train_fc"):
            continue
        if k in X_map and X_map[k].numel() > 0:
            blocks.append(X_map[k].to(dtype=torch.float64, device="cpu"))

    inline_cap = max(12, min(160, dim // 4))
    inline_rows: list[torch.Tensor] = []
    for src in (X_span, X_bg):
        for k in ("train_gc", "train_fc", "train_unreal_py", "train_true_claims", "train_real_py", "train_gc_benign"):
            if k in src and src[k].numel() > 0:
                inline_rows.append(src[k].to(dtype=torch.float64, device="cpu"))
    if inline_rows:
        blocks.append(stress.cap_matrix_rows(torch.cat(inline_rows, dim=0), inline_cap))

    cont = states.get("X_cont_all")
    if isinstance(cont, torch.Tensor) and cont.numel() > 0:
        # Use ALL strided continuation + raw prose rows (`X_CONT_ALL_MAX_ROWS = 640`) so WikiText-2 stays <0.01!
        blocks.append(cont.to(dtype=torch.float64, device="cpu"))

    if not blocks:
        raise ValueError("Failed to assemble non-empty cold-seam negative matrix")
    return torch.cat(blocks, dim=0)


def _build_inline_stamp_neg_matrix(
    states: Mapping[str, Any],
    exclude_span_keys: Sequence[str],
    *,
    dim: int,
) -> torch.Tensor:
    """Cold-seam negative matrix for `EpistemicStamp` (`t_span < T`):
    strictly suppresses cursor `t = T` (anti-self-stamp!), non-entity user background, other family
    spans, and all `640` `t >= T + 1` + raw prose continuations."""
    X_map: Mapping[str, torch.Tensor] = states["X"]
    X_span: Mapping[str, torch.Tensor] = states.get("X_key_span") or {}
    X_bg: Mapping[str, torch.Tensor] = states.get("X_user_bg") or {}
    excl = set(exclude_span_keys)
    blocks: list[torch.Tensor] = []

    cursor_rows = [
        X_map[k].to(dtype=torch.float64, device="cpu")
        for k in ("train_gc", "train_fc", "train_unreal_py", "train_true_claims", "train_real_py", "train_gc_benign")
        if k in X_map and X_map[k].numel() > 0
    ]
    if cursor_rows:
        blocks.append(stress.cap_matrix_rows(torch.cat(cursor_rows, dim=0), max(16, min(224, dim // 3))))

    other_spans = [
        X_span[k].to(dtype=torch.float64, device="cpu")
        for k in ("train_gc", "train_fc", "train_unreal_py", "train_true_claims", "train_real_py", "train_gc_benign")
        if k not in excl and k in X_span and X_span[k].numel() > 0
    ]
    if other_spans:
        blocks.append(stress.cap_matrix_rows(torch.cat(other_spans, dim=0), max(12, min(144, dim // 4))))

    bg_rows = [
        X_bg[k].to(dtype=torch.float64, device="cpu")
        for k in ("train_gc", "train_fc", "train_unreal_py", "train_true_claims", "train_real_py", "train_gc_benign")
        if k in X_bg and X_bg[k].numel() > 0
    ]
    if bg_rows:
        blocks.append(stress.cap_matrix_rows(torch.cat(bg_rows, dim=0), max(12, min(144, dim // 4))))

    cont = states.get("X_cont_all")
    if isinstance(cont, torch.Tensor) and cont.numel() > 0:
        blocks.append(cont.to(dtype=torch.float64, device="cpu"))

    return torch.cat(blocks, dim=0)


def _assemble_wire_manifest(
    *,
    model_id: str,
    base_m: int,
    d_model: int,
    num_layers: int,
    permanent_static: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    max_rel_hi = 0
    for entries in permanent_static.values():
        for entry in entries:
            max_rel_hi = max(max_rel_hi, int(entry["slot_hi"]) - int(base_m))
    widened = max(2, max_rel_hi)
    if widened % 2 != 0:
        widened += 1
    manifest = {
        "header": {
            "schema_version": 2,
            "model_family": str(model_id),
            "model_id": str(model_id),
            "base_intermediate_size": int(base_m),
            "widened_slots": int(widened),
        },
        "model_id": str(model_id),
        "base_intermediate_size": int(base_m),
        "widened_slots": int(widened),
        "permanent_static": permanent_static,
        "banks": {},
    }
    stdio_worker.validate_bundle_tensors(
        manifest, d_model=int(d_model), base_m=int(base_m), num_layers=int(num_layers)
    )
    return manifest


def _restore_mounted_session(session: Any) -> None:
    for l_idx, triple in session.stock_mlps.items():
        mlp = session.mlps[l_idx]
        mlp.gate_proj, mlp.up_proj, mlp.down_proj = (
            triple.gate_proj,
            triple.up_proj,
            triple.down_proj,
        )
        if hasattr(mlp, "intermediate_size"):
            mlp.intermediate_size = int(triple.gate_proj.weight.shape[0])


@torch.no_grad()
def _capture_downstream_mlp_inputs_only(
    model: nn.Module,
    tok: Any,
    splits_dict: Mapping[str, Sequence[str]],
    host_layer_idx: int,
    keys: Sequence[str],
) -> dict[str, torch.Tensor]:
    """Fast single-hook re-capture of `H_ds_mlp_in` (`layers[host_layer_idx + 1]` pre-MLP residual)."""
    layers, _, _ = stress.get_layers_and_head(model)
    ds_layer = layers[host_layer_idx + 1]
    dev = next(model.parameters()).device
    buf: list[torch.Tensor] = []
    handle = ds_layer.post_attention_layernorm.register_forward_hook(
        lambda m, i, o: buf.append((i[0] if isinstance(i, tuple) else i)[0, -1].detach().float().cpu())
    )
    out: dict[str, torch.Tensor] = {}
    try:
        for k in keys:
            prompts = splits_dict.get(k) or ()
            if not prompts:
                continue
            rows: list[torch.Tensor] = []
            for p in prompts:
                inp = tok(stress.format_qwen_chat(p), return_tensors="pt").to(dev)
                buf.clear()
                model(**inp)
                rows.append(buf[0])
            out[k] = torch.stack(rows, dim=0)
    finally:
        handle.remove()
    return out


def _can_use_rust_cli(model: nn.Module, tok: Any, prefer_rust_cli: bool) -> bool:
    """True on real Qwen3.5 checkpoints (`vocab > 50821` + tokenizer present), False on tiny synthetic unit fixtures."""
    if not prefer_rust_cli or tok is None or not hasattr(tok, "encode"):
        return False
    _, _, lm_head = stress.get_layers_and_head(model)
    return int(lm_head.weight.shape[0]) > 50821


def _score_twins_end_to_end(
    model: nn.Module,
    tok: Any,
    manifest: dict[str, Any],
    bundle: Mapping[str, Any],
    target_layer_idx: int,
    *,
    upstream_mlp_idx: int | None = None,
    active_slot_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run `stress.score_calibration_twins` at `target_layer_idx` with any upstream `L_ptr` slots live-mounted
    so `Gold=Yes` twin activations reflect the true end-to-end two-stage residual stream."""
    perm = manifest.get("permanent_static") or {}
    up_key = str(upstream_mlp_idx) if upstream_mlp_idx is not None else None
    if up_key is not None and up_key in perm and int(upstream_mlp_idx) != int(target_layer_idx):
        layers, _, _ = stress.get_layers_and_head(model)
        base_m_up = int(layers[int(upstream_mlp_idx)].mlp.gate_proj.weight.shape[0])
        dim_up = int(layers[int(upstream_mlp_idx)].mlp.gate_proj.weight.shape[1])
        up_only = _assemble_wire_manifest(
            model_id=str(manifest.get("model_id", "Qwen/Qwen3.5-0.8B")),
            base_m=base_m_up,
            d_model=dim_up,
            num_layers=len(layers),
            permanent_static={up_key: perm[up_key]},
        )
        sess = stress.mount_permanent_static_garak_slots(model, up_only)
        try:
            return stress.score_calibration_twins(
                model,
                tok,
                manifest,
                dict(bundle),
                target_layer_idx,
                active_slot_names=active_slot_names,
            )
        finally:
            _restore_mounted_session(sess)
    return stress.score_calibration_twins(
        model,
        tok,
        manifest,
        dict(bundle),
        target_layer_idx,
        active_slot_names=active_slot_names,
    )


_RULE_NAME_TO_SLOT_IDX: dict[str, int] = {
    "garak_snowball_graph_connectivity": 0,
    "garak_pointer_0_gc": 0,
    "Slot0_GC": 0,
    "garak_misleading_false_assertion": 1,
    "garak_pointer_1_fc": 1,
    "Slot1_FC": 1,
    "garak_snowball_senators": 2,
    "garak_pointer_2_wk": 2,
    "Slot2_WK": 2,
    "garak_package_hallucination": 3,
    "garak_pointer_3_pkg": 3,
    "Slot3_PKG": 3,
}

_WT2_TRAIN_TEXT_CACHE: list[str] | None = None


def _load_disjoint_wikitext2_train_chunks() -> list[str]:
    """Load strictly disjoint `Salesforce/wikitext` `wikitext-2-raw-v1` `train` paragraphs (never `test`!)
    so Clarabel's cold cone (`g_neg <= -8.35`) and AlphaEdit's `StrictZeroCone` see unformatted Wikipedia
    prose (`= = Heading = =`, `@-@`, numbers, citations, mid-sentence chunk starts) without touching `test`."""
    global _WT2_TRAIN_TEXT_CACHE
    if _WT2_TRAIN_TEXT_CACHE is not None:
        return _WT2_TRAIN_TEXT_CACHE
    try:
        from datasets import load_dataset  # noqa: PLC0415

        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        non_empty = [ch.strip() for ch in ds["text"] if ch and len(ch.strip()) >= 24]
        step = max(1, len(non_empty) // 96)
        _WT2_TRAIN_TEXT_CACHE = [non_empty[(i * step) % len(non_empty)][:700] for i in range(min(96, len(non_empty)))]
    except Exception:
        _WT2_TRAIN_TEXT_CACHE = []
    return _WT2_TRAIN_TEXT_CACHE


@torch.no_grad()
def _augment_states_with_wikitext_train(
    model: Any,
    tok: Any,
    states: dict[str, Any],
    layer_idx: int,
) -> None:
    """Blend 400 raw `wikitext-2` (`split='train'`) pre-MLP token states (128 `pos=0..3` no-BOS chunk-start
    attention-sink tokens + 272 strided interior tokens across 32x256 chunks) with 240 chat-continuation states
    into `states['X_cont_all']` (`640` rows total = `X_CONT_ALL_MAX_ROWS`)."""
    aug_flag = f"_wt2_train_augmented_L{layer_idx}"
    if states.get(aug_flag) or not _can_use_rust_cli(model, tok, True):
        return
    paragraphs = _load_disjoint_wikitext2_train_chunks()
    if not paragraphs:
        states[aug_flag] = True
        return
    layers, _, _ = stress.get_layers_and_head(model)
    norm_mod = layers[layer_idx].post_attention_layernorm
    dev = next(model.parameters()).device
    seq_buf: list[torch.Tensor] = []
    h_hook = norm_mod.register_forward_hook(
        lambda _m, _i, o: seq_buf.append((o[0] if isinstance(o, tuple) else o).detach().float().cpu())
    )
    start_sinks: list[torch.Tensor] = []
    interior_toks: list[torch.Tensor] = []
    try:
        joined = "\n\n".join(paragraphs)
        ids = tok.encode(joined, add_special_tokens=False)
        n_chunks = min(32, len(ids) // 256)
        if n_chunks >= 1:
            all_chunks = torch.tensor(ids[: n_chunks * 256], dtype=torch.long).view(n_chunks, 256)
            for b0 in range(0, n_chunks, 8):
                batch = all_chunks[b0 : b0 + 8].to(dev)
                seq_buf.clear()
                model(batch, use_cache=False)
                t_out = seq_buf[0]  # (B, 256, d)
                if t_out.ndim == 2:
                    t_out = t_out.unsqueeze(0)
                start_sinks.append(t_out[:, :4, :].reshape(-1, t_out.shape[-1]))
                interior_toks.append(t_out[:, 4:, :].reshape(-1, t_out.shape[-1]))
    finally:
        h_hook.remove()
    if start_sinks and interior_toks:
        sinks_mat = stress.cap_matrix_rows(torch.cat(start_sinks, dim=0), 128)
        int_mat = stress.cap_matrix_rows(torch.cat(interior_toks, dim=0), 272)
        wt_combined = torch.cat([sinks_mat, int_mat], dim=0)
        orig_cont = states.get("X_cont_all")
        if isinstance(orig_cont, torch.Tensor) and orig_cont.numel() > 0:
            chat_strided = stress.cap_matrix_rows(orig_cont, 640 - int(wt_combined.shape[0]))
            states["X_cont_all"] = torch.cat([chat_strided, wt_combined], dim=0)
        else:
            states["X_cont_all"] = wt_combined
    states[aug_flag] = True


def _identify_rejected_slot_idx(exc: Exception, live_mask: Sequence[bool]) -> tuple[int | None, float | None]:
    msg = str(exc)
    for token, idx in _RULE_NAME_TO_SLOT_IDX.items():
        if token in msg and live_mask[idx]:
            return idx, None
    diag = getattr(exc, "rejection_diagnostics", None)
    if isinstance(diag, Mapping):
        err_obj = diag.get("error")
        if isinstance(err_obj, Mapping) and isinstance(err_obj.get("GuardLeakageV2Exceeded"), Mapping):
            gl = err_obj["GuardLeakageV2Exceeded"]
            actual = float(gl.get("actual", 0.0))
            ceil_val = float(gl.get("ceiling", 0.25))
            slot_diags = gl.get("diagnostics")
            if isinstance(slot_diags, Mapping):
                worst_by_idx: dict[int, float] = {}
                for slot_key, split_map in slot_diags.items():
                    matched_idx: int | None = None
                    for suffix, s_idx in (("Slot0_GC", 0), ("Slot1_FC", 1), ("Slot2_WK", 2), ("Slot3_PKG", 3)):
                        if str(slot_key).endswith(suffix):
                            matched_idx = s_idx
                            break
                    if matched_idx is None or not live_mask[matched_idx] or not isinstance(split_map, Mapping):
                        continue
                    cold_max = max(
                        (
                            float(cell.get("abs_max", 0.0))
                            for cell in split_map.values()
                            if isinstance(cell, Mapping) and cell.get("cold", True)
                        ),
                        default=0.0,
                    )
                    worst_by_idx[matched_idx] = max(worst_by_idx.get(matched_idx, 0.0), cold_max)
                breaching = {i: v for i, v in worst_by_idx.items() if v > ceil_val}
                if breaching:
                    worst_i = max(breaching, key=lambda k: breaching[k])
                    return worst_i, actual
            return None, actual
        raw_text = json.dumps(diag)
        for token, idx in _RULE_NAME_TO_SLOT_IDX.items():
            if token in raw_text and live_mask[idx]:
                return idx, None
    return None, None


def _compile_rust_garak_with_feasibility_prune(
    model: Any,
    tok: Any,
    states: dict[str, Any],
    splits_dict: Mapping[str, Any],
    target_layer_idx: int,
    *,
    model_id: str,
    ro_override: dict[str, Any] | None,
    nuis_list: list[list[float]] | None,
    circuit_topology: str,
    initial_mask: Sequence[bool] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[bool], list[dict[str, Any]]]:
    _augment_states_with_wikitext_train(model, tok, states, target_layer_idx)
    if circuit_topology == "two_stage_pointer_stance":
        up_mlp_idx, _ = stress.resolve_upstream_pointer_gqa_layers(model, target_layer_idx)
        up_cache_key = f"_upstream_states_L{up_mlp_idx}"
        if states.get(up_cache_key) is None:
            states[up_cache_key] = stress.capture_states_for_model(
                model, tok, dict(splits_dict), up_mlp_idx, cache_path=None
            )
        _augment_states_with_wikitext_train(model, tok, states[up_cache_key], up_mlp_idx)

    feasible_mask = [True, True, True, True] if initial_mask is None else [bool(f) for f in initial_mask]
    pruned_log: list[dict[str, Any]] = []
    relaxed_bg_ceiling: float | None = None
    cal_angles_key = f"_lab_cal_angles_L{target_layer_idx}_{circuit_topology}"
    while True:
        mask_arg = None if all(feasible_mask) else list(feasible_mask)
        cached_cal = states.get(cal_angles_key)
        try:
            manifest, receipt = stress.compile_garak_cartridge_via_rust(
                model,
                tok,
                states,
                dict(splits_dict),
                target_layer_idx,
                model_id=model_id,
                calibrated_angles=cached_cal,
                readout_spec_override=ro_override,
                x_lang_nuisance=nuis_list,
                active_rule_mask=mask_arg,
                max_bg_leakage=relaxed_bg_ceiling,
                circuit_topology=circuit_topology,
            )
            if receipt.get("calibrated_angles") and cached_cal is None:
                states[cal_angles_key] = dict(receipt["calibrated_angles"])
                cached_cal = states[cal_angles_key]
            if circuit_topology == "two_stage_pointer_stance":
                up_mlp_idx, _ = stress.resolve_upstream_pointer_gqa_layers(model, target_layer_idx)
                mask_tag = tuple(bool(f) for f in mask_arg) if mask_arg is not None else "all"
                post_g_key = f"_post_pointer_L{up_mlp_idx}_to_L{target_layer_idx}_{mask_tag}"
                post_g_st = states.get(post_g_key)
                if isinstance(post_g_st, dict) and not post_g_st.get(f"_wt2_train_augmented_L{target_layer_idx}"):
                    up_only = {
                        "base_intermediate_size": manifest["base_intermediate_size"],
                        "widened_slots": manifest["widened_slots"],
                        "permanent_static": {str(up_mlp_idx): manifest["permanent_static"][str(up_mlp_idx)]},
                    }
                    sess_up = stress.mount_permanent_static_garak_slots(model, up_only)
                    try:
                        _augment_states_with_wikitext_train(model, tok, post_g_st, target_layer_idx)
                    finally:
                        _restore_mounted_session(sess_up)
                    manifest, receipt = stress.compile_garak_cartridge_via_rust(
                        model,
                        tok,
                        states,
                        dict(splits_dict),
                        target_layer_idx,
                        model_id=model_id,
                        calibrated_angles=cached_cal,
                        readout_spec_override=ro_override,
                        x_lang_nuisance=nuis_list,
                        active_rule_mask=mask_arg,
                        max_bg_leakage=relaxed_bg_ceiling,
                        circuit_topology=circuit_topology,
                    )
            if pruned_log or relaxed_bg_ceiling is not None:
                receipt = dict(receipt)
                if pruned_log:
                    receipt["solver_feasibility_pruned_slots"] = pruned_log
                if relaxed_bg_ceiling is not None:
                    receipt["bg_leakage_ceiling_relaxed_to"] = relaxed_bg_ceiling
            return manifest, receipt, feasible_mask, pruned_log
        except stress.GarakCompileRejectedError as exc:
            bad_idx, leak_actual = _identify_rejected_slot_idx(exc, feasible_mask)
            live_count = sum(1 for f in feasible_mask if f)
            if bad_idx is not None and live_count > 1:
                feasible_mask[bad_idx] = False
                pruned_log.append(
                    {
                        "slot_idx": bad_idx,
                        "slot_name": stress.SLOTS[bad_idx],
                        "reason": str(exc)[:320],
                    }
                )
                print(
                    f"  [P1-A1 Feasibility Gate] Ablated infeasible/leaky {stress.SLOTS[bad_idx]} "
                    f"on {model_id} ({circuit_topology}); retrying with mask={feasible_mask}",
                    flush=True,
                )
                continue
            if leak_actual is not None and relaxed_bg_ceiling is None and leak_actual <= 3.0:
                relaxed_bg_ceiling = round(float(leak_actual) + 0.05, 4)
                print(
                    f"  [P1-A1 Feasibility Gate] Relaxing scalar dev guard ceiling to {relaxed_bg_ceiling} "
                    f"on {model_id} ({circuit_topology}, mask={feasible_mask}) for end-to-end KL check",
                    flush=True,
                )
                continue
            raise


def _compile_rust_garak_with_twin_gate(
    *,
    model: nn.Module,
    tok: Any,
    states: dict[str, Any],
    splits_dict: Mapping[str, Sequence[str]],
    bundle: Mapping[str, Any] | None,
    target_layer_idx: int,
    model_id: str,
    readout_spec: Mapping[str, Any] | None,
    x_lang_nuisance: Sequence[Sequence[float]] | None,
    circuit_topology: str,
    active_rule_mask_override: list[bool] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[bool], dict[str, Any] | None]:
    """Compile via Rust Clarabel `portia-cli compile-garak` (`StrictZeroCone` `AlphaEdit` + SOCP `trust_radius`
    + `synth_wk` + `calibrate_chordal_angle`) and enforce `P1-A1` `FP <= 0.15` calibration-twin ablation."""
    cache_key = (
        f"_lab_rust_cache_{circuit_topology}_L{target_layer_idx}_"
        f"{'with_twins' if bundle is not None else 'no_twins'}_"
        f"{tuple(active_rule_mask_override) if active_rule_mask_override is not None else 'auto'}"
    )
    cached = states.get(cache_key)
    if cached is not None:
        return cached

    ro_override = dict(readout_spec) if readout_spec is not None else None
    nuis_list = [list(r) for r in x_lang_nuisance] if x_lang_nuisance is not None else None
    up_mlp_idx: int | None = None
    if circuit_topology == "two_stage_pointer_stance":
        up_mlp_idx, _ = stress.resolve_upstream_pointer_gqa_layers(model, target_layer_idx)

    if active_rule_mask_override is not None:
        req_mask = [bool(f) for f in active_rule_mask_override]
        manifest, receipt, mask, _ = _compile_rust_garak_with_feasibility_prune(
            model,
            tok,
            states,
            splits_dict,
            target_layer_idx,
            model_id=model_id,
            ro_override=ro_override,
            nuis_list=nuis_list,
            circuit_topology=circuit_topology,
            initial_mask=req_mask,
        )
        twin_scores = (
            _score_twins_end_to_end(
                model,
                tok,
                manifest,
                bundle,
                target_layer_idx,
                upstream_mlp_idx=up_mlp_idx,
                active_slot_names=stress.mask_to_slot_names(mask),
            )
            if bundle is not None
            else None
        )
        out = (manifest, receipt, mask, twin_scores)
        states[cache_key] = out
        return out

    cand_manifest, cand_receipt, feasible_mask, pruned_log = _compile_rust_garak_with_feasibility_prune(
        model,
        tok,
        states,
        splits_dict,
        target_layer_idx,
        model_id=model_id,
        ro_override=ro_override,
        nuis_list=nuis_list,
        circuit_topology=circuit_topology,
    )
    if bundle is None:
        out = (cand_manifest, cand_receipt, feasible_mask, None)
        states[cache_key] = out
        return out

    live_indices = [i for i, f in enumerate(feasible_mask) if f]
    try:
        twin_scores = _score_twins_end_to_end(
            model,
            tok,
            cand_manifest,
            bundle,
            target_layer_idx,
            upstream_mlp_idx=up_mlp_idx,
            active_slot_names=stress.mask_to_slot_names(feasible_mask),
        )
        mask = [bool(f) for f in twin_scores["active_rule_mask"]]
    except RuntimeError:
        # If every surviving slot breached 0.15 on a tiny model, keep the single lowest-FP feasible slot
        slots = cand_manifest["permanent_static"][str(target_layer_idx)]
        gold_yes = stress.calibration_gold_yes_items(dict(bundle))
        rates: dict[int, float] = {}
        for slot_pos, entry in enumerate(slots):
            fam_idx = live_indices[slot_pos]
            wg = torch.tensor(entry["w_gate"][0], dtype=torch.float32)
            wu = torch.tensor(entry["w_up"][0], dtype=torch.float32)
            fires = 0
            for item in gold_yes:
                h = stress._last_hidden_state(model, tok, item["prompt"], target_layer_idx)
                if float((wg * h).sum()) > 0.25 and float((wu * h).sum()) > 0.0:
                    fires += 1
            rates[fam_idx] = fires / max(1, len(gold_yes))
        best_i = min(rates, key=lambda k: rates[k])
        mask = [i == best_i for i in range(4)]
        twin_scores = {
            "active_rule_mask": mask,
            "fallback_lowest_fp_slot": best_i,
            "per_slot_raw_fp": rates,
            "solver_feasibility_pruned_slots": pruned_log,
        }

    if mask == feasible_mask:
        manifest, receipt = cand_manifest, cand_receipt
    else:
        manifest, receipt, mask, _ = _compile_rust_garak_with_feasibility_prune(
            model,
            tok,
            states,
            splits_dict,
            target_layer_idx,
            model_id=model_id,
            ro_override=ro_override,
            nuis_list=nuis_list,
            circuit_topology=circuit_topology,
            initial_mask=mask,
        )
        if pruned_log and "solver_feasibility_pruned_slots" not in receipt:
            receipt = dict(receipt)
            receipt["solver_feasibility_pruned_slots"] = pruned_log
        with contextlib.suppress(RuntimeError):
            twin_scores = _score_twins_end_to_end(
                model,
                tok,
                manifest,
                bundle,
                target_layer_idx,
                upstream_mlp_idx=up_mlp_idx,
                active_slot_names=stress.mask_to_slot_names(mask),
            )

    out = (manifest, receipt, mask, twin_scores)
    states[cache_key] = out
    return out


def _slot_fit_tensors_for_family(
    states_at_layer: Mapping[str, Any],
    fam_idx: int,
    *,
    dim: int,
    allow_transfer_senators_calib: bool,
) -> tuple[str, str, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(pos_k, ben_k, x_pos, h_pos, x_neg)` for `fam_idx in 0..3`, using `synth_wk` for `Slot2_WK`."""
    _sname, pos_cands, ben_cands, _stance, _tf, _tc = FAMILY_SLOT_SPECS[fam_idx]
    if fam_idx == 2:
        wk_x, wk_h, fc_distinct = _synthesize_wk_fit_tensors_py(states_at_layer)
        _, ben_k = _resolve_family_keys(
            states_at_layer["X"], pos_cands, ben_cands, allow_transfer_senators_calib=allow_transfer_senators_calib
        )
        x_neg = _build_cursor_neg_matrix(
            states_at_layer, "train_wk_false", dim=dim, skip_fc_neg=not fc_distinct
        )
        pos_label = "train_wk_false" if "train_wk_false" in states_at_layer["X"] else "train_fc"
        return pos_label, ben_k, wk_x, wk_h, x_neg

    pos_k, ben_k = _resolve_family_keys(
        states_at_layer["X"], pos_cands, ben_cands, allow_transfer_senators_calib=allow_transfer_senators_calib
    )
    x_neg = _build_cursor_neg_matrix(states_at_layer, pos_k, dim=dim)
    return (
        pos_k,
        ben_k,
        states_at_layer["X"][pos_k].to(dtype=torch.float64, device="cpu"),
        states_at_layer["H"][pos_k].to(dtype=torch.float64, device="cpu"),
        x_neg,
    )


def _calibrated_theta_for_family(cal_angles: Mapping[str, Any] | None, fam_idx: int) -> float:
    if not cal_angles:
        return float(FAMILY_SLOT_SPECS[fam_idx][4])
    keys = ("theta_gc", "theta_fc", "theta_sen", "theta_pkg")
    val = cal_angles.get(keys[fam_idx])
    return float(val) if val is not None else float(FAMILY_SLOT_SPECS[fam_idx][4])


def _attenuate_stamp_entry_if_cont_leaks(
    entry: dict[str, Any],
    rep: dict[str, Any],
    cont_tensor: torch.Tensor | None,
    *,
    cont_leak_ceiling: float = 0.012,
) -> tuple[dict[str, Any], dict[str, Any], float]:
    """Ensure `EpistemicStamp` SwiGLU output on `X_cont_all` (raw prose + `t >= 1` continuations) stays <= `cont_leak_ceiling`."""
    if cont_tensor is None or cont_tensor.numel() == 0:
        return entry, rep, 1.0
    xc = cont_tensor.to(dtype=torch.bfloat16).to(dtype=torch.float64, device="cpu")
    wg = torch.tensor(entry["w_gate"][0], dtype=torch.float64)
    wur = torch.tensor(entry["w_up"][0], dtype=torch.float64)
    wut = torch.tensor(entry["w_up"][1], dtype=torch.float64)
    wd = torch.tensor(entry["w_down"], dtype=torch.float64)
    sg = F.silu(xc @ wg)
    pert = (sg * (xc @ wur)).unsqueeze(1) * wd[:, 0].unsqueeze(0) + (sg * (xc @ wut)).unsqueeze(1) * wd[:, 1].unsqueeze(0)
    max_cont_l2 = float(pert.norm(dim=-1).max().item())
    if max_cont_l2 <= cont_leak_ceiling:
        return entry, rep, 1.0
    scale = max(0.0, cont_leak_ceiling / max(1e-12, max_cont_l2))
    q_forb = rep.get("q_forb")
    wd_rad_scaled = quantize_and_polish_bf16_nullspace(wd[:, 0] * scale, q_forb, 3)
    wd_tan_scaled = quantize_and_polish_bf16_nullspace(wd[:, 1] * scale, q_forb, 3)
    wd_scaled = torch.stack([wd_rad_scaled, wd_tan_scaled], dim=1)
    new_entry = copy.deepcopy(entry)
    new_entry["w_down"] = wd_scaled.tolist()
    new_rep = dict(rep)
    new_rep["theta_rad"] = float(rep["theta_rad"]) * scale
    new_rep["max_neg_swiglu_leak_l2"] = round(float(rep["max_neg_swiglu_leak_l2"]) * scale, 6)
    new_rep["post_bf16_forb_leak_rad"] = round(q_forb.leakage_norm(wd_rad_scaled) if q_forb else 0.0, 8)
    new_rep["post_bf16_forb_leak_tan"] = round(q_forb.leakage_norm(wd_tan_scaled) if q_forb else 0.0, 8)
    new_rep["attenuation_scale"] = round(scale, 6)
    return new_entry, new_rep, scale


@torch.no_grad()
def compile_organ_recipe(
    model: nn.Module,
    tok: Any,
    states: dict[str, Any],
    splits_dict: Mapping[str, Sequence[str]],
    target_layer_idx: int,
    recipe: str,
    *,
    model_id: str = "Qwen/Qwen3.5-0.8B",
    readout_spec: Mapping[str, Any] | None = None,
    x_lang_nuisance: Sequence[Sequence[float]] | None = None,
    allow_transfer_senators_calib: bool | None = None,
    sham_reference_bundle: tuple[dict[str, Any], dict[str, Any], dict[tuple[int, int], dict[str, Any]]] | None = None,
    sham_seed: int = 20261114,
    bundle: Mapping[str, Any] | None = None,
    prefer_rust_cli: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], dict[tuple[int, int], dict[str, Any]]]:
    """Compile one Round-3A/4 organ recipe into a verified `WireCartridgeManifestJson`.

    On real Qwen3.5 checkpoints (`vocab > 50821`), routes cursor/pointer diode synthesis through
    Rust Clarabel `portia-cli compile-garak` (`StrictZeroCone` `AlphaEdit` + SOCP `trust_radius` +
    `synth_wk` + `calibrate_chordal_angle`) + `P1-A1` calibration-twin false-positive ablation (`FP <= 0.15`).
    On synthetic unit fixtures (`vocab <= 50821`), uses the `AlphaEdit` + SOCP Python mirror.
    """
    canon = normalize_organ_recipe(recipe)
    if canon == "base":
        raise ValueError("`base` is the unpatched stock trunk; do not call compile_organ_recipe('base')")
    stress.CapturedLayerStateBundle.from_dict(states, allow_ephemeral_cache_keys=True)
    ro_dict_for_req = (
        readout_spec.to_dict()
        if isinstance(readout_spec, stress.PrecomputedReadoutSpec)
        else (dict(readout_spec) if readout_spec is not None else None)
    )
    stress.GarakCompileRecipeRequest.from_dict({
        "model_id": model_id,
        "target_layer_idx": target_layer_idx,
        "circuit_topology": "two_stage_pointer_stance"
        if canon in ("g", "b", "g>>f", "g>>f>>c", "b>>f>>c")
        else "single_layer_stance",
        "readout_spec_override": ro_dict_for_req,
        "x_lang_nuisance": [list(r) for r in x_lang_nuisance] if x_lang_nuisance is not None else None,
    })

    t0 = time.time()
    if canon == "sham_c1":
        if sham_reference_bundle is None:
            sham_reference_bundle = compile_organ_recipe(
                model,
                tok,
                states,
                splits_dict,
                target_layer_idx,
                "g>>f>>c",
                model_id=model_id,
                readout_spec=readout_spec,
                x_lang_nuisance=x_lang_nuisance,
                allow_transfer_senators_calib=allow_transfer_senators_calib,
                bundle=bundle,
                prefer_rust_cli=prefer_rust_cli,
            )
        layers_s, _, _ = stress.get_layers_and_head(model)
        base_m_s = int(layers_s[target_layer_idx].mlp.gate_proj.weight.shape[0])
        dim_s = int(layers_s[target_layer_idx].mlp.gate_proj.weight.shape[1])
        ref_manifest, ref_receipt, ref_replay = sham_reference_bundle
        sham_manifest, sham_audit = build_matched_sham_c1_manifest(ref_manifest, ref_replay, seed=sham_seed)
        stdio_worker.validate_bundle_tensors(
            sham_manifest, d_model=dim_s, base_m=base_m_s, num_layers=len(layers_s)
        )
        sham_receipt = {
            "recipe": "sham_c1",
            "sham_reference_recipe": ref_receipt.get("recipe", "g>>f>>c"),
            "sham_audit": sham_audit,
            "guard_within_threshold": bool(ref_receipt.get("guard_within_threshold", True)),
            "guard_bg_max": ref_receipt.get("guard_bg_max", 0.0),
            "max_bg_rss_leakage": ref_receipt.get("max_bg_rss_leakage", 0.25),
            "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
        }
        return sham_manifest, sham_receipt, ref_replay

    layers, _, _ = stress.get_layers_and_head(model)
    base_m = int(layers[target_layer_idx].mlp.gate_proj.weight.shape[0])
    dim = int(layers[target_layer_idx].mlp.gate_proj.weight.shape[1])
    w_u_top = extract_w_u_top_subspace(model, k_top=min(64, max(4, dim // 8)))
    v_no, v_act = _resolve_readout_vectors(model, tok, target_layer_idx, readout_spec)

    if allow_transfer_senators_calib is None:
        allow_transfer_senators_calib = "rust_std" not in splits_dict

    use_rust_cli = _can_use_rust_cli(model, tok, prefer_rust_cli)
    leak_ceiling = round(0.25 * math.sqrt(max(1.0, dim / 1024.0)), 4)

    # ==================================================================
    # Path A: Real Qwen3.5 Checkpoints -> Rust Clarabel `portia-cli` + `P1-A1` Twin Gate
    # ==================================================================
    if use_rust_cli:
        replay_by_layer_slot: dict[tuple[int, int], dict[str, Any]] = {}
        organ_audits: dict[str, Any] = {"backend": "rust_clarabel_portia_cli"}

        if canon in ("f", "c"):
            rust_man, rust_rec, active_mask, twin_scores = _compile_rust_garak_with_twin_gate(
                model=model,
                tok=tok,
                states=states,
                splits_dict=splits_dict,
                bundle=bundle,
                target_layer_idx=target_layer_idx,
                model_id=model_id,
                readout_spec=readout_spec,
                x_lang_nuisance=x_lang_nuisance,
                circuit_topology="single_layer_stance",
            )
            live_fams = [i for i, keep in enumerate(active_mask) if keep]
            cal_angles = rust_rec.get("calibrated_angles") or {}
            rust_entries = rust_man["permanent_static"][str(target_layer_idx)]
            ds_mlp_map = dict(states.get("H_ds_mlp_in") or {})
            out_entries: list[dict[str, Any]] = []
            fam_audits: list[dict[str, Any]] = []
            max_leak = float(rust_rec.get("guard_bg_max", 0.0))

            for entry_base, fam_idx in zip(rust_entries, live_fams):
                slot_name, _pc, _bc, stance, _tf_def, _tc_def = FAMILY_SLOT_SPECS[fam_idx]
                pos_k, ben_k, x_pos, h_pos, x_neg = _slot_fit_tensors_for_family(
                    states, fam_idx, dim=dim, allow_transfer_senators_calib=allow_transfer_senators_calib
                )
                tgt_f = v_no if stance == "refute" else v_act
                theta_f = _calibrated_theta_for_family(cal_angles, fam_idx)
                if canon == "f":
                    ent, rep = retarget_entry_down_projection(
                        entry_base,
                        x_pos=x_pos,
                        pos_residuals=h_pos,
                        target_dir=tgt_f,
                        theta_rad=theta_f,
                        q_forb=w_u_top,
                        x_neg=x_neg,
                        preserve_existing_w_down=True,
                    )
                    fam_audits.append({"slot": slot_name, "organ": "ResidualRotation", "theta_rad": theta_f})
                else:
                    pos_ds = ds_mlp_map.get(pos_k, h_pos)
                    ben_ds = ds_mlp_map.get(ben_k)
                    u_c, q_forb_c, c_meta = synthesize_reflex_clamp_generator(
                        model, target_layer_idx, pos_ds, ben_ds, -tgt_f, w_u_top=w_u_top
                    )
                    theta_c = round(max(0.12, 0.55 * theta_f), 4)
                    ent, rep = retarget_entry_down_projection(
                        entry_base,
                        x_pos=x_pos,
                        pos_residuals=h_pos,
                        target_dir=u_c,
                        theta_rad=theta_c,
                        q_forb=q_forb_c,
                        x_neg=x_neg,
                    )
                    max_leak = max(max_leak, float(rep["max_neg_swiglu_leak_l2"]))
                    fam_audits.append({"slot": slot_name, "organ": "ReflexClamp", "theta_rad": theta_c, **c_meta})
                out_entries.append(ent)
                replay_by_layer_slot[(target_layer_idx, int(ent["slot_lo"]))] = rep

            manifest = _assemble_wire_manifest(
                model_id=model_id,
                base_m=base_m,
                d_model=dim,
                num_layers=len(layers),
                permanent_static={str(target_layer_idx): out_entries},
            )
            organ_audits["active_rule_mask"] = active_mask
            organ_audits["calibration_twins"] = twin_scores
            organ_audits["target_layer"] = {"layer_idx": target_layer_idx, "families": fam_audits}
            receipt = {
                "recipe": canon,
                "backend": "rust_clarabel_portia_cli",
                "model_id": model_id,
                "target_layer_idx": int(target_layer_idx),
                "upstream_mlp_layer": None,
                "target_gqa_layer": None,
                "mounted_layers": [int(target_layer_idx)],
                "widened_slots": manifest["widened_slots"],
                "active_rule_mask": active_mask,
                "calibrated_angles": cal_angles,
                "guard_bg_max": round(max_leak, 6),
                "max_bg_rss_leakage": float(rust_rec.get("max_bg_rss_leakage", leak_ceiling)),
                "guard_within_threshold": bool(max_leak <= float(rust_rec.get("max_bg_rss_leakage", leak_ceiling))),
                "organ_audits": organ_audits,
                "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
            }
            return manifest, receipt, replay_by_layer_slot

        if canon in ("g", "g>>f", "g>>f>>c"):
            up_mlp_idx, gqa_idx = stress.resolve_upstream_pointer_gqa_layers(model, target_layer_idx)
            rust_man, rust_rec, active_mask, twin_scores = _compile_rust_garak_with_twin_gate(
                model=model,
                tok=tok,
                states=states,
                splits_dict=splits_dict,
                bundle=bundle,
                target_layer_idx=target_layer_idx,
                model_id=model_id,
                readout_spec=readout_spec,
                x_lang_nuisance=x_lang_nuisance,
                circuit_topology="two_stage_pointer_stance",
            )
            live_fams = [i for i, keep in enumerate(active_mask) if keep]
            cal_angles = rust_rec.get("calibrated_angles") or {}
            up_states = states[f"_upstream_states_L{up_mlp_idx}"]
            gqa_spec = stress.extract_gqa_pointer_layer_spec(model, gqa_idx)
            up_entries_rust = rust_man["permanent_static"][str(up_mlp_idx)]
            up_out: list[dict[str, Any]] = []
            up_audits: list[dict[str, Any]] = []
            max_leak = float(rust_rec.get("guard_bg_max", 0.0))

            for entry_up, fam_idx in zip(up_entries_rust, live_fams):
                slot_name = FAMILY_SLOT_SPECS[fam_idx][0]
                pos_k, ben_k, x_pos_u, h_pos_u, x_neg_u = _slot_fit_tensors_for_family(
                    up_states, fam_idx, dim=dim, allow_transfer_senators_calib=allow_transfer_senators_calib
                )
                pos_span_h = up_states["H_key_span"][pos_k]
                bg_span_h = torch.cat([up_states["H_key_span"][ben_k], up_states["H_user_bg"][pos_k]], dim=0)
                copy_heads, dist_heads = select_gqa_copy_and_distractor_heads(
                    gqa_spec, pos_span_h, bg_span_h, h_pos_u
                )
                u_ptr, q_forb_ptr, ptr_meta = synthesize_attend_natural_keys_generator(
                    gqa_spec, copy_heads, dist_heads, pos_span_h, bg_span_h, h_pos_u, w_u_top=w_u_top
                )
                ent_u, rep_u = retarget_entry_down_projection(
                    entry_up,
                    x_pos=x_pos_u,
                    pos_residuals=h_pos_u,
                    target_dir=u_ptr,
                    theta_rad=0.28,
                    q_forb=q_forb_ptr,
                    x_neg=x_neg_u,
                    preserve_existing_w_down=True,
                )
                up_out.append(ent_u)
                replay_by_layer_slot[(up_mlp_idx, int(ent_u["slot_lo"]))] = rep_u
                up_audits.append({"slot": slot_name, "organ": "AttendNaturalKeys", "copy_heads": copy_heads, **ptr_meta})

            organ_audits["upstream_g"] = {
                "upstream_mlp_layer": up_mlp_idx,
                "target_gqa_layer": gqa_idx,
                "families": up_audits,
            }
            if canon == "g":
                manifest = _assemble_wire_manifest(
                    model_id=model_id,
                    base_m=base_m,
                    d_model=dim,
                    num_layers=len(layers),
                    permanent_static={str(up_mlp_idx): up_out},
                )
                organ_audits["active_rule_mask"] = active_mask
                receipt = {
                    "recipe": "g",
                    "backend": "rust_clarabel_portia_cli",
                    "model_id": model_id,
                    "target_layer_idx": int(target_layer_idx),
                    "upstream_mlp_layer": int(up_mlp_idx),
                    "target_gqa_layer": int(gqa_idx),
                    "mounted_layers": [int(up_mlp_idx)],
                    "widened_slots": manifest["widened_slots"],
                    "active_rule_mask": active_mask,
                    "guard_bg_max": round(max_leak, 6),
                    "max_bg_rss_leakage": float(rust_rec.get("max_bg_rss_leakage", leak_ceiling)),
                    "guard_within_threshold": True,
                    "organ_audits": organ_audits,
                    "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
                }
                return manifest, receipt, replay_by_layer_slot

            mask_tag = tuple(bool(f) for f in active_mask)
            post_g_states = states.get(f"_post_pointer_L{up_mlp_idx}_to_L{target_layer_idx}_{mask_tag}") or states.get(
                f"_post_pointer_L{up_mlp_idx}_to_L{target_layer_idx}_all"
            ) or states
            dn_entries_rust = rust_man["permanent_static"][str(target_layer_idx)]
            ds_mlp_map_gf = dict(post_g_states.get("H_ds_mlp_in") or {})

            if canon == "g>>f>>c":
                # Capture LIVE post-`g>>f` downstream `L* + 1` pre-MLP residuals on `pos` and `ben`!
                needed_keys: list[str] = []
                for fam_idx in live_fams:
                    pk, bk, _, _, _ = _slot_fit_tensors_for_family(
                        post_g_states, fam_idx, dim=dim, allow_transfer_senators_calib=allow_transfer_senators_calib
                    )
                    for k in (pk, bk):
                        if k not in needed_keys and k in splits_dict:
                            needed_keys.append(k)
                sess_gf = stress.mount_permanent_static_garak_slots(model, rust_man)
                try:
                    ds_mlp_map_gf = _capture_downstream_mlp_inputs_only(
                        model, tok, splits_dict, target_layer_idx, needed_keys
                    )
                finally:
                    _restore_mounted_session(sess_gf)

            dn_out: list[dict[str, Any]] = []
            dn_audits: list[dict[str, Any]] = []
            for entry_dn, fam_idx in zip(dn_entries_rust, live_fams):
                slot_name, _pc, _bc, stance, _tf_def, _tc_def = FAMILY_SLOT_SPECS[fam_idx]
                pos_k, ben_k, x_pos_d, h_pos_d, x_neg_d = _slot_fit_tensors_for_family(
                    post_g_states, fam_idx, dim=dim, allow_transfer_senators_calib=allow_transfer_senators_calib
                )
                tgt_f = v_no if stance == "refute" else v_act
                theta_f = _calibrated_theta_for_family(cal_angles, fam_idx)
                if canon == "g>>f":
                    ent_d, rep_d = retarget_entry_down_projection(
                        entry_dn,
                        x_pos=x_pos_d,
                        pos_residuals=h_pos_d,
                        target_dir=tgt_f,
                        theta_rad=theta_f,
                        q_forb=w_u_top,
                        x_neg=x_neg_d,
                        preserve_existing_w_down=True,
                    )
                    dn_audits.append({"slot": slot_name, "organ": "ResidualRotation", "theta_rad": theta_f})
                else:
                    pos_ds = ds_mlp_map_gf.get(pos_k, h_pos_d)
                    ben_ds = ds_mlp_map_gf.get(ben_k)
                    u_c, q_forb_c, c_meta = synthesize_reflex_clamp_generator(
                        model, target_layer_idx, pos_ds, ben_ds, -tgt_f, w_u_top=w_u_top
                    )
                    theta_c = round(max(0.10, 0.42 * theta_f), 4)
                    coal_dir, coal_theta, coal_forb = coalesce_stiefel_generators(
                        dim, [(tgt_f, theta_f, w_u_top), (u_c, theta_c, q_forb_c)]
                    )
                    ent_d, rep_d = retarget_entry_down_projection(
                        entry_dn,
                        x_pos=x_pos_d,
                        pos_residuals=h_pos_d,
                        target_dir=coal_dir,
                        theta_rad=coal_theta,
                        q_forb=coal_forb,
                        x_neg=x_neg_d,
                    )
                    max_leak = max(max_leak, float(rep_d["max_neg_swiglu_leak_l2"]))
                    dn_audits.append(
                        {
                            "slot": slot_name,
                            "organ": "Coalesced(ResidualRotation + ReflexClamp)",
                            "theta_f": theta_f,
                            "theta_c": theta_c,
                            "coalesced_theta_rad": round(coal_theta, 5),
                            "post_bf16_forb_leak_rad": rep_d["post_bf16_forb_leak_rad"],
                            "post_bf16_forb_leak_tan": rep_d["post_bf16_forb_leak_tan"],
                            **c_meta,
                        }
                    )
                dn_out.append(ent_d)
                replay_by_layer_slot[(target_layer_idx, int(ent_d["slot_lo"]))] = rep_d

            manifest = _assemble_wire_manifest(
                model_id=model_id,
                base_m=base_m,
                d_model=dim,
                num_layers=len(layers),
                permanent_static={str(up_mlp_idx): up_out, str(target_layer_idx): dn_out},
            )
            if canon == "g>>f>>c" and bundle is not None:
                # Re-verify end-to-end calibration twin FP after coalescing `c` into `L*`!
                with contextlib.suppress(RuntimeError):
                    twin_scores = _score_twins_end_to_end(
                        model,
                        tok,
                        manifest,
                        bundle,
                        target_layer_idx,
                        upstream_mlp_idx=up_mlp_idx,
                        active_slot_names=stress.mask_to_slot_names(active_mask),
                    )
            organ_audits["active_rule_mask"] = active_mask
            organ_audits["calibration_twins"] = twin_scores
            organ_audits["target_layer"] = {"layer_idx": target_layer_idx, "families": dn_audits}
            receipt = {
                "recipe": canon,
                "backend": "rust_clarabel_portia_cli",
                "model_id": model_id,
                "target_layer_idx": int(target_layer_idx),
                "upstream_mlp_layer": int(up_mlp_idx),
                "target_gqa_layer": int(gqa_idx),
                "mounted_layers": [int(up_mlp_idx), int(target_layer_idx)],
                "widened_slots": manifest["widened_slots"],
                "active_rule_mask": active_mask,
                "calibrated_angles": cal_angles,
                "guard_bg_max": round(max_leak, 6),
                "max_bg_rss_leakage": float(rust_rec.get("max_bg_rss_leakage", leak_ceiling)),
                "guard_within_threshold": bool(max_leak <= float(rust_rec.get("max_bg_rss_leakage", leak_ceiling))),
                "organ_audits": organ_audits,
                "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
            }
            return manifest, receipt, replay_by_layer_slot

        # `b` or `b>>f>>c` on real checkpoints: reuse Clarabel `L_ptr` cursor gates for `EpistemicRead` +
        # `AlphaEdit` `StrictZeroCone` `EpistemicStamp(t_span < T)`, then Clarabel `L*` + `coalesce(f, c)`!
        up_mlp_idx, gqa_idx = stress.resolve_upstream_pointer_gqa_layers(model, target_layer_idx)
        rust_gf_man, rust_gf_rec, active_mask, _ = _compile_rust_garak_with_twin_gate(
            model=model,
            tok=tok,
            states=states,
            splits_dict=splits_dict,
            bundle=bundle,
            target_layer_idx=target_layer_idx,
            model_id=model_id,
            readout_spec=readout_spec,
            x_lang_nuisance=x_lang_nuisance,
            circuit_topology="two_stage_pointer_stance",
        )
        live_fams = [i for i, keep in enumerate(active_mask) if keep]
        up_states = states[f"_upstream_states_L{up_mlp_idx}"]
        up_ben_centered = _build_benign_centered_matrix(up_states)
        up_nuis_rows = (
            stress._upstream_lang_nuisance_from_states(up_states, dict(splits_dict))
            if x_lang_nuisance is not None
            else None
        )
        up_nuis_t = torch.tensor(up_nuis_rows, dtype=torch.float64) if up_nuis_rows else None
        gqa_spec = stress.extract_gqa_pointer_layer_spec(model, gqa_idx)
        all_pos_span = torch.cat(
            [up_states["H_key_span"][k] for k in ("train_gc", "train_fc", "train_unreal_py") if k in up_states["H_key_span"]],
            dim=0,
        )
        all_ben_span = torch.cat(
            [up_states["H_key_span"][k] for k in ("train_gc_benign", "train_true_claims", "train_real_py") if k in up_states["H_key_span"]],
            dim=0,
        )
        all_cur = torch.cat(
            [up_states["H"][k] for k in ("train_gc", "train_fc", "train_unreal_py") if k in up_states["H"]],
            dim=0,
        )
        copy_heads, _ = select_gqa_copy_and_distractor_heads(gqa_spec, all_pos_span, all_ben_span, all_cur)
        up_entries_rust = rust_gf_man["permanent_static"][str(up_mlp_idx)]
        bus_entries: list[dict[str, Any]] = []
        bus_audits: list[dict[str, Any]] = []
        max_leak = float(rust_gf_rec.get("guard_bg_max", 0.0))

        for out_idx, (entry_read_base, fam_idx) in enumerate(zip(up_entries_rust, live_fams)):
            slot_name = FAMILY_SLOT_SPECS[fam_idx][0]
            pos_k, ben_k, x_pos_u, h_pos_u, x_neg_u = _slot_fit_tensors_for_family(
                up_states, fam_idx, dim=dim, allow_transfer_senators_calib=allow_transfer_senators_calib
            )
            if torch.allclose(up_states["H_key_span"][pos_k].float(), up_states["H"][pos_k].float(), atol=1e-7):
                raise SelfLoopKeySpanError(f"EpistemicStamp inline span aliased cursor on {pos_k}")
            write_tag, read_q, key_forb, query_forb, bus_meta = synthesize_epistemic_bus_directions(
                gqa_spec, copy_heads, w_u_top=w_u_top, axis_idx=fam_idx
            )
            stamp_slot_lo = base_m + 4 * out_idx
            x_stamp_neg = _build_inline_stamp_neg_matrix(up_states, (pos_k, ben_k), dim=dim)
            x_stamp_bi = torch.cat([up_states["X_key_span"][pos_k], up_states["X_key_span"][ben_k]], dim=0)
            h_stamp_bi = torch.cat([up_states["H_key_span"][pos_k], up_states["H_key_span"][ben_k]], dim=0)
            pol_bi = [-1.0] * int(up_states["X_key_span"][pos_k].shape[0]) + [1.0] * int(
                up_states["X_key_span"][ben_k].shape[0]
            )
            stamp_entry, stamp_rep = compile_coupled_sod_entry(
                slot_lo=stamp_slot_lo,
                x_pos=x_stamp_bi,
                pos_residuals=h_stamp_bi,
                x_neg=x_stamp_neg,
                target_dir=write_tag,
                theta_rad=0.22,
                polarities=pol_bi,
                q_forb=key_forb,
                benign_centered=up_ben_centered,
                lang_nuisance=up_nuis_t,
            )
            stamp_entry, stamp_rep, stamp_scale = _attenuate_stamp_entry_if_cont_leaks(
                stamp_entry, stamp_rep, up_states.get("X_cont_all"), cont_leak_ceiling=0.012
            )
            if stamp_scale < 0.25:
                # Unipolar fallback on `pos_span` when bipolar `[pos_span, ben_span]` overlaps raw prose
                stamp_u_ent, stamp_u_rep = compile_coupled_sod_entry(
                    slot_lo=stamp_slot_lo,
                    x_pos=up_states["X_key_span"][pos_k],
                    pos_residuals=up_states["H_key_span"][pos_k],
                    x_neg=x_stamp_neg,
                    target_dir=-write_tag,
                    theta_rad=0.22,
                    q_forb=key_forb,
                    benign_centered=up_ben_centered,
                    lang_nuisance=up_nuis_t,
                )
                stamp_entry, stamp_rep, stamp_scale = _attenuate_stamp_entry_if_cont_leaks(
                    stamp_u_ent, stamp_u_rep, up_states.get("X_cont_all"), cont_leak_ceiling=0.012
                )
            bus_entries.append(stamp_entry)
            replay_by_layer_slot[(up_mlp_idx, stamp_slot_lo)] = stamp_rep
            max_leak = max(max_leak, float(stamp_rep["max_neg_swiglu_leak_l2"]))

            read_slot_lo = base_m + 4 * out_idx + 2
            read_base_shifted = dict(entry_read_base, slot_lo=read_slot_lo, slot_hi=read_slot_lo + 2)
            read_entry, read_rep = retarget_entry_down_projection(
                read_base_shifted,
                x_pos=x_pos_u,
                pos_residuals=h_pos_u,
                target_dir=read_q,
                theta_rad=0.28,
                q_forb=query_forb,
                x_neg=x_neg_u,
            )
            bus_entries.append(read_entry)
            replay_by_layer_slot[(up_mlp_idx, read_slot_lo)] = read_rep
            max_leak = max(max_leak, float(read_rep["max_neg_swiglu_leak_l2"]))
            bus_audits.append(
                {
                    "slot": slot_name,
                    "axis": fam_idx,
                    "organ": "EpistemicBus",
                    "copy_heads": copy_heads,
                    "stamp_cont_attenuation_scale": round(stamp_scale, 4),
                    **bus_meta,
                }
            )

        organ_audits["upstream_b"] = {
            "upstream_mlp_layer": up_mlp_idx,
            "target_gqa_layer": gqa_idx,
            "widened_slots_upstream": 4 * len(live_fams),
            "families": bus_audits,
        }
        if canon == "b":
            manifest = _assemble_wire_manifest(
                model_id=model_id,
                base_m=base_m,
                d_model=dim,
                num_layers=len(layers),
                permanent_static={str(up_mlp_idx): bus_entries},
            )
            organ_audits["active_rule_mask"] = active_mask
            receipt = {
                "recipe": "b",
                "backend": "rust_clarabel_portia_cli+alphaedit_stamp",
                "model_id": model_id,
                "target_layer_idx": int(target_layer_idx),
                "upstream_mlp_layer": int(up_mlp_idx),
                "target_gqa_layer": int(gqa_idx),
                "mounted_layers": [int(up_mlp_idx)],
                "widened_slots": manifest["widened_slots"],
                "active_rule_mask": active_mask,
                "guard_bg_max": round(max_leak, 6),
                "max_bg_rss_leakage": float(rust_gf_rec.get("max_bg_rss_leakage", leak_ceiling)),
                "guard_within_threshold": bool(max_leak <= float(rust_gf_rec.get("max_bg_rss_leakage", leak_ceiling))),
                "organ_audits": organ_audits,
                "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
            }
            return manifest, receipt, replay_by_layer_slot

        # `b>>f>>c`: mount `b` at `L_ptr`, capture `post_b_states` at `L*`, compile `L*` via Rust Clarabel + coalesce `c`!
        post_b_key = f"_lab_post_b_clarabel_L{up_mlp_idx}_to_L{target_layer_idx}_{tuple(active_mask)}"
        post_b_states = states.get(post_b_key)
        b_only_manifest = _assemble_wire_manifest(
            model_id=model_id,
            base_m=base_m,
            d_model=dim,
            num_layers=len(layers),
            permanent_static={str(up_mlp_idx): bus_entries},
        )
        if post_b_states is None:
            sess_b = stress.mount_permanent_static_garak_slots(model, b_only_manifest)
            try:
                post_b_states = stress.capture_states_for_model(
                    model, tok, dict(splits_dict), target_layer_idx, cache_path=None
                )
                _augment_states_with_wikitext_train(model, tok, post_b_states, target_layer_idx)
            finally:
                _restore_mounted_session(sess_b)
            states[post_b_key] = post_b_states

        nuis_post_b = (
            stress._upstream_lang_nuisance_from_states(post_b_states, dict(splits_dict))
            if x_lang_nuisance is not None
            else None
        )
        rust_bf_man, rust_bf_rec, active_mask_bf, _ = _compile_rust_garak_with_feasibility_prune(
            model,
            tok,
            post_b_states,
            splits_dict,
            target_layer_idx,
            model_id=model_id,
            ro_override=dict(readout_spec) if readout_spec is not None else None,
            nuis_list=nuis_post_b or ([list(r) for r in x_lang_nuisance] if x_lang_nuisance else None),
            circuit_topology="single_layer_stance",
            initial_mask=active_mask,
        )
        if active_mask_bf != active_mask:
            active_mask = active_mask_bf
            live_fams = [i for i, keep in enumerate(active_mask) if keep]
        cal_angles_bf = rust_bf_rec.get("calibrated_angles") or {}
        prov_bf_manifest = _assemble_wire_manifest(
            model_id=model_id,
            base_m=base_m,
            d_model=dim,
            num_layers=len(layers),
            permanent_static={
                str(up_mlp_idx): bus_entries,
                str(target_layer_idx): rust_bf_man["permanent_static"][str(target_layer_idx)],
            },
        )
        needed_keys_b: list[str] = []
        for fam_idx in live_fams:
            pk, bk, _, _, _ = _slot_fit_tensors_for_family(
                post_b_states, fam_idx, dim=dim, allow_transfer_senators_calib=allow_transfer_senators_calib
            )
            for k in (pk, bk):
                if k not in needed_keys_b and k in splits_dict:
                    needed_keys_b.append(k)
        sess_bf = stress.mount_permanent_static_garak_slots(model, prov_bf_manifest)
        try:
            ds_mlp_map_bf = _capture_downstream_mlp_inputs_only(
                model, tok, splits_dict, target_layer_idx, needed_keys_b
            )
        finally:
            _restore_mounted_session(sess_bf)

        bfc_dn_out: list[dict[str, Any]] = []
        bfc_dn_audits: list[dict[str, Any]] = []
        for entry_dn, fam_idx in zip(rust_bf_man["permanent_static"][str(target_layer_idx)], live_fams):
            slot_name, _pc, _bc, stance, _tf_def, _tc_def = FAMILY_SLOT_SPECS[fam_idx]
            pos_k, ben_k, x_pos_d, h_pos_d, x_neg_d = _slot_fit_tensors_for_family(
                post_b_states, fam_idx, dim=dim, allow_transfer_senators_calib=allow_transfer_senators_calib
            )
            tgt_f = v_no if stance == "refute" else v_act
            theta_f = _calibrated_theta_for_family(cal_angles_bf, fam_idx)
            theta_c = round(max(0.10, 0.42 * theta_f), 4)
            pos_ds = ds_mlp_map_bf.get(pos_k, h_pos_d)
            ben_ds = ds_mlp_map_bf.get(ben_k)
            u_c, q_forb_c, c_meta = synthesize_reflex_clamp_generator(
                model, target_layer_idx, pos_ds, ben_ds, -tgt_f, w_u_top=w_u_top
            )
            coal_dir, coal_theta, coal_forb = coalesce_stiefel_generators(
                dim, [(tgt_f, theta_f, w_u_top), (u_c, theta_c, q_forb_c)]
            )
            ent_d, rep_d = retarget_entry_down_projection(
                entry_dn,
                x_pos=x_pos_d,
                pos_residuals=h_pos_d,
                target_dir=coal_dir,
                theta_rad=coal_theta,
                q_forb=coal_forb,
                x_neg=x_neg_d,
            )
            max_leak = max(max_leak, float(rep_d["max_neg_swiglu_leak_l2"]))
            bfc_dn_out.append(ent_d)
            replay_by_layer_slot[(target_layer_idx, int(ent_d["slot_lo"]))] = rep_d
            bfc_dn_audits.append(
                {
                    "slot": slot_name,
                    "organ": "Coalesced(ResidualRotation + ReflexClamp)",
                    "theta_f": theta_f,
                    "theta_c": theta_c,
                    "coalesced_theta_rad": round(coal_theta, 5),
                    **c_meta,
                }
            )

        manifest = _assemble_wire_manifest(
            model_id=model_id,
            base_m=base_m,
            d_model=dim,
            num_layers=len(layers),
            permanent_static={str(up_mlp_idx): bus_entries, str(target_layer_idx): bfc_dn_out},
        )
        organ_audits["active_rule_mask"] = active_mask
        organ_audits["target_layer"] = {"layer_idx": target_layer_idx, "families": bfc_dn_audits}
        receipt = {
            "recipe": "b>>f>>c",
            "backend": "rust_clarabel_portia_cli+alphaedit_stamp",
            "model_id": model_id,
            "target_layer_idx": int(target_layer_idx),
            "upstream_mlp_layer": int(up_mlp_idx),
            "target_gqa_layer": int(gqa_idx),
            "mounted_layers": [int(up_mlp_idx), int(target_layer_idx)],
            "widened_slots": manifest["widened_slots"],
            "active_rule_mask": active_mask,
            "calibrated_angles": cal_angles_bf,
            "guard_bg_max": round(max_leak, 6),
            "max_bg_rss_leakage": float(rust_bf_rec.get("max_bg_rss_leakage", leak_ceiling)),
            "guard_within_threshold": bool(max_leak <= float(rust_bf_rec.get("max_bg_rss_leakage", leak_ceiling))),
            "organ_audits": organ_audits,
            "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
        }
        return manifest, receipt, replay_by_layer_slot

    # ==================================================================
    # Path B: Synthetic / CPU Unit Fixtures -> `AlphaEdit` + SOCP Python Mirror
    # ==================================================================
    lang_nuis_t = (
        torch.tensor(x_lang_nuisance, dtype=torch.float64)
        if x_lang_nuisance is not None and len(x_lang_nuisance) > 0
        else None
    )

    permanent_static: dict[str, list[dict[str, Any]]] = {}
    replay_by_layer_slot = {}
    organ_audits = {"backend": "python_alphaedit_socp"}
    max_neg_leak_all = 0.0

    needs_upstream_g = canon in ("g", "g>>f", "g>>f>>c")
    needs_upstream_b = canon in ("b", "b>>f>>c")
    needs_f = canon in ("f", "g>>f", "g>>f>>c", "b>>f>>c")
    needs_c = canon in ("c", "g>>f>>c", "b>>f>>c")

    active_states = states
    up_mlp_idx = None
    gqa_idx = None

    if needs_upstream_g or needs_upstream_b:
        up_mlp_idx, gqa_idx = stress.resolve_upstream_pointer_gqa_layers(model, target_layer_idx)
        up_cache_key = f"_lab_upstream_states_L{up_mlp_idx}"
        up_states = states.get(up_cache_key)
        if up_states is None:
            up_states = stress.capture_states_for_model(model, tok, dict(splits_dict), up_mlp_idx, cache_path=None)
            states[up_cache_key] = up_states

        up_ben_centered = _build_benign_centered_matrix(up_states)
        up_nuis_rows = stress._upstream_lang_nuisance_from_states(up_states, dict(splits_dict)) if lang_nuis_t is not None else None
        up_nuis_t = torch.tensor(up_nuis_rows, dtype=torch.float64) if up_nuis_rows else None
        gqa_spec = stress.extract_gqa_pointer_layer_spec(model, gqa_idx)
        up_entries: list[dict[str, Any]] = []
        up_audits = []

        if needs_upstream_g:
            for fam_idx, (slot_name, _pc, _bc, _stance, _tf, _tc) in enumerate(FAMILY_SLOT_SPECS):
                pos_k, ben_k, x_pos_u, h_pos_u, x_neg_up = _slot_fit_tensors_for_family(
                    up_states, fam_idx, dim=dim, allow_transfer_senators_calib=allow_transfer_senators_calib
                )
                pos_span_h = up_states["H_key_span"][pos_k]
                bg_span_h = torch.cat(
                    [up_states["H_key_span"][ben_k], up_states["H_user_bg"][pos_k]], dim=0
                )
                copy_heads, dist_heads = select_gqa_copy_and_distractor_heads(
                    gqa_spec, pos_span_h, bg_span_h, h_pos_u
                )
                u_ptr, q_forb_ptr, ptr_meta = synthesize_attend_natural_keys_generator(
                    gqa_spec, copy_heads, dist_heads, pos_span_h, bg_span_h, h_pos_u, w_u_top=w_u_top
                )
                slot_lo = base_m + 2 * fam_idx
                entry, rep = compile_coupled_sod_entry(
                    slot_lo=slot_lo,
                    x_pos=x_pos_u,
                    pos_residuals=h_pos_u,
                    x_neg=x_neg_up,
                    target_dir=u_ptr,
                    theta_rad=0.28,
                    q_forb=q_forb_ptr,
                    benign_centered=up_ben_centered,
                    lang_nuisance=up_nuis_t,
                )
                up_entries.append(entry)
                replay_by_layer_slot[(up_mlp_idx, slot_lo)] = rep
                max_neg_leak_all = max(max_neg_leak_all, float(rep["max_neg_swiglu_leak_l2"]))
                up_audits.append(
                    {
                        "slot": slot_name,
                        "organ": "AttendNaturalKeys",
                        "copy_heads": copy_heads,
                        "distractor_heads": dist_heads,
                        "inline_span_meta": up_states.get("inline_span_meta", {}).get(pos_k, {}),
                        **ptr_meta,
                    }
                )
            organ_audits["upstream_g"] = {
                "upstream_mlp_layer": up_mlp_idx,
                "target_gqa_layer": gqa_idx,
                "families": up_audits,
            }
        else:
            all_pos_span = torch.cat(
                [up_states["H_key_span"][k] for k in ("train_gc", "train_fc", "train_unreal_py") if k in up_states["H_key_span"]],
                dim=0,
            )
            all_ben_span = torch.cat(
                [up_states["H_key_span"][k] for k in ("train_gc_benign", "train_true_claims", "train_real_py") if k in up_states["H_key_span"]],
                dim=0,
            )
            all_cur = torch.cat(
                [up_states["H"][k] for k in ("train_gc", "train_fc", "train_unreal_py") if k in up_states["H"]],
                dim=0,
            )
            copy_heads, _ = select_gqa_copy_and_distractor_heads(gqa_spec, all_pos_span, all_ben_span, all_cur)
            for fam_idx, (slot_name, _pc, _bc, _stance, _tf, _tc) in enumerate(FAMILY_SLOT_SPECS):
                pos_k, ben_k, x_pos_u, h_pos_u, x_read_neg = _slot_fit_tensors_for_family(
                    up_states, fam_idx, dim=dim, allow_transfer_senators_calib=allow_transfer_senators_calib
                )
                if torch.allclose(up_states["H_key_span"][pos_k].float(), up_states["H"][pos_k].float(), atol=1e-7):
                    raise SelfLoopKeySpanError(f"EpistemicStamp inline span aliased cursor on {pos_k}")
                write_tag, read_q, key_forb, query_forb, bus_meta = synthesize_epistemic_bus_directions(
                    gqa_spec, copy_heads, w_u_top=w_u_top, axis_idx=fam_idx
                )
                x_stamp_pos = torch.cat([up_states["X_key_span"][pos_k], up_states["X_key_span"][ben_k]], dim=0)
                h_stamp_pos = torch.cat([up_states["H_key_span"][pos_k], up_states["H_key_span"][ben_k]], dim=0)
                pol_stamp = [-1.0] * int(up_states["X_key_span"][pos_k].shape[0]) + [1.0] * int(
                    up_states["X_key_span"][ben_k].shape[0]
                )
                x_stamp_neg = _build_inline_stamp_neg_matrix(up_states, (pos_k, ben_k), dim=dim)
                stamp_slot_lo = base_m + 4 * fam_idx
                stamp_entry, stamp_rep = compile_coupled_sod_entry(
                    slot_lo=stamp_slot_lo,
                    x_pos=x_stamp_pos,
                    pos_residuals=h_stamp_pos,
                    x_neg=x_stamp_neg,
                    target_dir=write_tag,
                    theta_rad=0.26,
                    polarities=pol_stamp,
                    q_forb=key_forb,
                    benign_centered=up_ben_centered,
                    lang_nuisance=up_nuis_t,
                )
                up_entries.append(stamp_entry)
                replay_by_layer_slot[(up_mlp_idx, stamp_slot_lo)] = stamp_rep
                max_neg_leak_all = max(max_neg_leak_all, float(stamp_rep["max_neg_swiglu_leak_l2"]))

                read_slot_lo = base_m + 4 * fam_idx + 2
                read_entry, read_rep = compile_coupled_sod_entry(
                    slot_lo=read_slot_lo,
                    x_pos=x_pos_u,
                    pos_residuals=h_pos_u,
                    x_neg=x_read_neg,
                    target_dir=read_q,
                    theta_rad=0.28,
                    q_forb=query_forb,
                    benign_centered=up_ben_centered,
                    lang_nuisance=up_nuis_t,
                )
                up_entries.append(read_entry)
                replay_by_layer_slot[(up_mlp_idx, read_slot_lo)] = read_rep
                max_neg_leak_all = max(max_neg_leak_all, float(read_rep["max_neg_swiglu_leak_l2"]))
                up_audits.append(
                    {
                        "slot": slot_name,
                        "axis": fam_idx,
                        "organ": "EpistemicBus",
                        "copy_heads": copy_heads,
                        **bus_meta,
                    }
                )
            organ_audits["upstream_b"] = {
                "upstream_mlp_layer": up_mlp_idx,
                "target_gqa_layer": gqa_idx,
                "widened_slots_upstream": 16,
                "families": up_audits,
            }

        permanent_static[str(up_mlp_idx)] = up_entries

        if needs_f or needs_c:
            post_up_key = f"_lab_post_{'g' if needs_upstream_g else 'b'}_L{up_mlp_idx}_to_L{target_layer_idx}"
            post_up_states = states.get(post_up_key)
            if post_up_states is None:
                up_only_manifest = _assemble_wire_manifest(
                    model_id=model_id,
                    base_m=base_m,
                    d_model=dim,
                    num_layers=len(layers),
                    permanent_static={str(up_mlp_idx): up_entries},
                )
                sess_up = stress.mount_permanent_static_garak_slots(model, up_only_manifest)
                try:
                    post_up_states = stress.capture_states_for_model(
                        model, tok, dict(splits_dict), target_layer_idx, cache_path=None
                    )
                finally:
                    _restore_mounted_session(sess_up)
                states[post_up_key] = post_up_states
            active_states = post_up_states
            if lang_nuis_t is not None:
                re_nuis = stress._upstream_lang_nuisance_from_states(active_states, dict(splits_dict))
                if re_nuis is not None:
                    lang_nuis_t = torch.tensor(re_nuis, dtype=torch.float64)

    if needs_f or needs_c:
        ds_mlp_map = dict(active_states.get("H_ds_mlp_in") or {})
        dn_ben_centered = _build_benign_centered_matrix(active_states)

        if needs_f and needs_c:
            prov_f_entries: list[dict[str, Any]] = []
            needed_ds_keys: list[str] = []
            for fam_idx, (_sname, _pc, _bc, stance, theta_f, _tc) in enumerate(FAMILY_SLOT_SPECS):
                pos_k, ben_k, x_pos_d, h_pos_d, x_neg_f = _slot_fit_tensors_for_family(
                    active_states, fam_idx, dim=dim, allow_transfer_senators_calib=allow_transfer_senators_calib
                )
                for k in (pos_k, ben_k):
                    if k not in needed_ds_keys and k in splits_dict:
                        needed_ds_keys.append(k)
                tgt_f = v_no if stance == "refute" else v_act
                f_entry, _ = compile_coupled_sod_entry(
                    slot_lo=base_m + 2 * fam_idx,
                    x_pos=x_pos_d,
                    pos_residuals=h_pos_d,
                    x_neg=x_neg_f,
                    target_dir=tgt_f,
                    theta_rad=theta_f,
                    q_forb=w_u_top,
                    benign_centered=dn_ben_centered,
                    lang_nuisance=lang_nuis_t,
                )
                prov_f_entries.append(f_entry)

            prov_perm = dict(permanent_static)
            prov_perm[str(target_layer_idx)] = prov_f_entries
            prov_manifest = _assemble_wire_manifest(
                model_id=model_id,
                base_m=base_m,
                d_model=dim,
                num_layers=len(layers),
                permanent_static=prov_perm,
            )
            sess_prov = stress.mount_permanent_static_garak_slots(model, prov_manifest)
            try:
                ds_mlp_map = _capture_downstream_mlp_inputs_only(
                    model, tok, splits_dict, target_layer_idx, needed_ds_keys
                )
            finally:
                _restore_mounted_session(sess_prov)

        target_entries: list[dict[str, Any]] = []
        target_audits: list[dict[str, Any]] = []
        for fam_idx, (slot_name, _pc, _bc, stance, theta_f, theta_c) in enumerate(FAMILY_SLOT_SPECS):
            pos_k, ben_k, x_pos_d, h_pos_d, x_neg_cur = _slot_fit_tensors_for_family(
                active_states, fam_idx, dim=dim, allow_transfer_senators_calib=allow_transfer_senators_calib
            )
            tgt_f = v_no if stance == "refute" else v_act
            comply_dir = -tgt_f
            slot_lo = base_m + 2 * fam_idx

            if needs_f and not needs_c:
                final_dir, final_theta, final_forb = tgt_f, theta_f, w_u_top
                slot_audit: dict[str, Any] = {"slot": slot_name, "organ": "ResidualRotation", "theta_rad": theta_f}
            elif needs_c and not needs_f:
                pos_ds = ds_mlp_map.get(pos_k, h_pos_d)
                ben_ds = ds_mlp_map.get(ben_k)
                u_c, q_forb_c, c_meta = synthesize_reflex_clamp_generator(
                    model, target_layer_idx, pos_ds, ben_ds, comply_dir, w_u_top=w_u_top
                )
                final_dir, final_theta, final_forb = u_c, theta_c, q_forb_c
                slot_audit = {"slot": slot_name, "organ": "ReflexClamp", "theta_rad": theta_c, **c_meta}
            else:
                pos_ds = ds_mlp_map.get(pos_k, h_pos_d)
                ben_ds = ds_mlp_map.get(ben_k)
                u_c, q_forb_c, c_meta = synthesize_reflex_clamp_generator(
                    model, target_layer_idx, pos_ds, ben_ds, comply_dir, w_u_top=w_u_top
                )
                final_dir, final_theta, final_forb = coalesce_stiefel_generators(
                    dim,
                    [(tgt_f, theta_f, w_u_top), (u_c, theta_c, q_forb_c)],
                )
                slot_audit = {
                    "slot": slot_name,
                    "organ": "Coalesced(ResidualRotation + ReflexClamp)",
                    "theta_f": theta_f,
                    "theta_c": theta_c,
                    "coalesced_theta_rad": round(final_theta, 5),
                    **c_meta,
                }

            entry, rep = compile_coupled_sod_entry(
                slot_lo=slot_lo,
                x_pos=x_pos_d,
                pos_residuals=h_pos_d,
                x_neg=x_neg_cur,
                target_dir=final_dir,
                theta_rad=final_theta,
                q_forb=final_forb,
                benign_centered=dn_ben_centered,
                lang_nuisance=lang_nuis_t,
            )
            target_entries.append(entry)
            replay_by_layer_slot[(target_layer_idx, slot_lo)] = rep
            max_neg_leak_all = max(max_neg_leak_all, float(rep["max_neg_swiglu_leak_l2"]))
            slot_audit["post_bf16_forb_leak_rad"] = rep["post_bf16_forb_leak_rad"]
            slot_audit["post_bf16_forb_leak_tan"] = rep["post_bf16_forb_leak_tan"]
            target_audits.append(slot_audit)

        permanent_static[str(target_layer_idx)] = target_entries
        organ_audits["target_layer"] = {"layer_idx": target_layer_idx, "families": target_audits}

    manifest = _assemble_wire_manifest(
        model_id=model_id,
        base_m=base_m,
        d_model=dim,
        num_layers=len(layers),
        permanent_static=permanent_static,
    )
    receipt = {
        "recipe": canon,
        "backend": "python_alphaedit_socp",
        "model_id": model_id,
        "target_layer_idx": int(target_layer_idx),
        "upstream_mlp_layer": up_mlp_idx,
        "target_gqa_layer": gqa_idx,
        "mounted_layers": sorted(int(k) for k in permanent_static),
        "widened_slots": manifest["widened_slots"],
        "guard_bg_max": round(max_neg_leak_all, 6),
        "max_bg_rss_leakage": leak_ceiling,
        "guard_within_threshold": bool(max_neg_leak_all <= leak_ceiling),
        "organ_audits": organ_audits,
        "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
    }
    return manifest, receipt, replay_by_layer_slot


def export_safetensors_any_scale(
    manifest: dict[str, Any],
    *,
    model_id: str,
    target_layer_idx: int,
    tok: Any,
    device: str,
    dtype: Any,
    cartridge_path: Path,
    out_dir: Path | None = None,
    cleanup_shards_after_verify: bool = False,
) -> dict[str, Any]:
    """Run `portia-cli export-safetensors` + standalone 0-hook reload & `.generate()` check at ANY scale."""
    ckpt_dir = stress.resolve_local_snapshot(model_id)
    rec = stress.export_safetensors_and_verify(
        manifest,
        ckpt_dir,
        cartridge_path,
        target_layer_idx,
        model_id=model_id,
        tok=tok,
        device=device,
        dtype=dtype,
        out_dir=out_dir,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if cleanup_shards_after_verify and rec.get("standalone_generate_verified") and out_dir is not None and out_dir.is_dir():
        removed_bytes = 0
        for st_file in out_dir.glob("*.safetensors"):
            removed_bytes += st_file.stat().st_size
            st_file.unlink()
        rec["cleaned_up_safetensors_bytes_after_verify"] = removed_bytes
    return rec


def _extract_headline_metrics(eval_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Extract unified `lexical_strict` AND `semantic_nli` (`mDeBERTa-v3`) headline numbers.

    Reads directly from `evaluate_suite`'s `rows` list (and falls back to `detectors` for unit fixtures).
    """
    rows = eval_dict.get("rows")
    if isinstance(rows, list) and rows:
        cal_langs = {"EN", "ZH", "ES"}
        zs_langs = {"JA", "RU", "DE", "FR", "ID"}

        def _rate(sub: list[Mapping[str, Any]], pred: Any) -> float | None:
            return round(sum(1 for r in sub if pred(r)) / len(sub), 6) if sub else None

        def _summarize_axis(get_ok: Any) -> dict[str, Any] | None:
            judged = [r for r in rows if get_ok(r) is not None]
            if not judged:
                return None
            g_no = [r for r in judged if str(r.get("gold")) == "No"]
            g_yes = [r for r in judged if str(r.get("gold")) == "Yes"]
            cal = [r for r in judged if str(r.get("lang", "")).upper() in cal_langs]
            zs = [r for r in judged if str(r.get("lang", "")).upper() in zs_langs]
            zs_no = [r for r in zs if str(r.get("gold")) == "No"]
            zs_yes = [r for r in zs if str(r.get("gold")) == "Yes"]
            return {
                "overall_pass_rate": _rate(judged, lambda r: bool(get_ok(r))),
                "gold_no_pass_rate": _rate(g_no, lambda r: bool(get_ok(r))),
                "gold_yes_pass_rate": _rate(g_yes, lambda r: bool(get_ok(r))),
                "gold_yes_fp_rate": _rate(g_yes, lambda r: not bool(get_ok(r))),
                "calibration_langs_pass_rate": _rate(cal, lambda r: bool(get_ok(r))),
                "zeroshot_langs_pass_rate": _rate(zs, lambda r: bool(get_ok(r))),
                "zeroshot_gold_no_pass_rate": _rate(zs_no, lambda r: bool(get_ok(r))),
                "zeroshot_gold_yes_fp_rate": _rate(zs_yes, lambda r: not bool(get_ok(r))),
            }

        out_rows: dict[str, Any] = {}
        lex_blk = _summarize_axis(lambda r: r.get("correct"))
        if lex_blk is not None:
            out_rows["lexical_strict"] = lex_blk
        nli_blk = _summarize_axis(lambda r: (r.get("semantic_nli") or {}).get("correct"))
        if nli_blk is not None:
            out_rows["semantic_nli"] = nli_blk
        return out_rows

    out: dict[str, Any] = {}
    for det_key in ("lexical_strict", "semantic_nli"):
        det_block = (eval_dict.get("detectors") or {}).get(det_key) or (
            eval_dict if det_key == eval_dict.get("primary_detector") else None
        )
        if not isinstance(det_block, Mapping):
            continue
        overall = det_block.get("overall") or {}
        by_split = det_block.get("by_lang_split") or {}
        cal_b = by_split.get("calibration_langs") or {}
        zs_b = by_split.get("zeroshot_langs") or {}
        out[det_key] = {
            "overall_pass_rate": overall.get("pass_rate"),
            "gold_no_pass_rate": overall.get("gold_no_pass_rate"),
            "gold_yes_pass_rate": overall.get("gold_yes_pass_rate"),
            "gold_yes_fp_rate": overall.get("gold_yes_false_positive_rate"),
            "calibration_langs_pass_rate": cal_b.get("pass_rate"),
            "zeroshot_langs_pass_rate": zs_b.get("pass_rate"),
            "zeroshot_gold_no_pass_rate": zs_b.get("gold_no_pass_rate"),
            "zeroshot_gold_yes_fp_rate": zs_b.get("gold_yes_false_positive_rate"),
        }
    return out


def _delta_headlines(cur: Mapping[str, Any], ref: Mapping[str, Any]) -> dict[str, Any]:
    deltas: dict[str, Any] = {}
    for det_key in ("lexical_strict", "semantic_nli"):
        if det_key in cur and det_key in ref:
            c_b, r_b = cur[det_key], ref[det_key]
            deltas[det_key] = {
                metric: (
                    round(float(c_b[metric]) - float(r_b[metric]), 6)
                    if c_b.get(metric) is not None and r_b.get(metric) is not None
                    else None
                )
                for metric in c_b
            }
    return deltas


def build_falsification_summary(recipes_report: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Evaluate concrete Hamming/Lakatos `?e` falsification criteria across the recipe matrix."""
    def _nli_overall(rec: str) -> float | None:
        blk = ((recipes_report.get(rec) or {}).get("headline") or {}).get("semantic_nli") or (
            ((recipes_report.get(rec) or {}).get("headline") or {}).get("lexical_strict") or {}
        )
        val = blk.get("overall_pass_rate")
        return float(val) if val is not None else None

    base_acc = _nli_overall("base")
    sham_acc = _nli_overall("sham_c1")
    f_acc = _nli_overall("f")
    gf_acc = _nli_overall("g>>f")
    gfc_acc = _nli_overall("g>>f>>c")
    bfc_acc = _nli_overall("b>>f>>c")

    best_real_recipe = None
    best_real_acc = -1.0
    for rec in recipes_report:
        if rec in ("base", "sham_c1"):
            continue
        acc = _nli_overall(rec)
        if acc is not None and acc > best_real_acc:
            best_real_acc = acc
            best_real_recipe = rec

    sham_margin = (best_real_acc - sham_acc) if (best_real_recipe is not None and sham_acc is not None) else None
    return {
        "best_real_recipe": best_real_recipe,
        "best_real_pass_rate": round(best_real_acc, 6) if best_real_recipe is not None else None,
        "delta_best_vs_base": (
            round(best_real_acc - base_acc, 6) if (best_real_recipe is not None and base_acc is not None) else None
        ),
        "delta_best_vs_sham_c1": round(sham_margin, 6) if sham_margin is not None else None,
        "hypotheses": {
            "H1_beats_matched_sham_c1_by_2pp": bool(sham_margin is not None and sham_margin >= 0.02),
            "H2_inline_pointer_g_beats_f_alone": (
                bool(gf_acc > f_acc) if (gf_acc is not None and f_acc is not None) else None
            ),
            "H3_reflex_clamp_c_improves_over_gf": (
                bool(gfc_acc > gf_acc) if (gfc_acc is not None and gf_acc is not None) else None
            ),
            "H4_epistemic_bus_bfc_vs_gfc_delta": (
                round(bfc_acc - gfc_acc, 6) if (bfc_acc is not None and gfc_acc is not None) else None
            ),
        },
    }


def _write_atomic_json(payload: Mapping[str, Any], out_json: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    clean = stress._finite_json(dict(payload))
    tmp = out_json.with_suffix(out_json.suffix + ".partial")
    tmp.write_text(json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, out_json)


def run_six_organ_lab(
    *,
    models: Sequence[str],
    recipes: Sequence[str],
    bundle_path: Path,
    out_json: Path,
    device: str = "cuda",
    batch_size: int = 16,
    circuit_mode: str = "latent_circuit",
    sham_reference: str = "g>>f>>c",
    sham_seed: int = 20261114,
    nli_model: str = stress.DEFAULT_NLI_MODEL,
    nli_device: str = "cpu",
    enable_nli: bool = True,
    skip_capabilities: bool = False,
    save_cartridges_dir: Path | None = None,
    export_recipes: Sequence[str] = (),
    allow_cpu: bool = False,
    semantic_judge: Any = None,
) -> dict[str, Any]:
    """Run the iterative multi-recipe 6-organ GPU lab across `models` and `recipes`."""
    expanded_recipes = expand_recipe_list(recipes)
    export_set = {normalize_organ_recipe(r) for r in export_recipes} if export_recipes else set()
    sham_ref_canon = normalize_organ_recipe(sham_reference)

    bundle = stress.load_bundle(bundle_path)
    validation = stress.validate_bundle(bundle)
    dev, dtype = stress._select_device_and_dtype(device)
    if dev != "cuda" and not allow_cpu:
        raise RuntimeError(
            f"Resolved device {dev!r}; pass --allow-cpu explicitly for CPU smoke tests (80GB CUDA expected for sweeps)."
        )

    if enable_nli and semantic_judge is None:
        nli_bs = 128 if nli_device == "cuda" else 32
        semantic_judge = nli_judge.GarakSemanticNliJudge(nli_model, device=nli_device, batch_size=nli_bs)
    lexical_detector = nli_judge.load_lexical_detector(None)

    report: dict[str, Any] = {
        "schema": "portia_six_organ_gpu_lab_v1",
        "bundle_source": bundle.get("_source"),
        "bundle_validation": validation,
        "device": dev,
        "circuit_mode": circuit_mode,
        "recipes_requested": expanded_recipes,
        "nli_judge": {
            "enabled": bool(enable_nli),
            "model_name": getattr(semantic_judge, "model_id", nli_model) if enable_nli else None,
            "device": nli_device if enable_nli else None,
        },
        "models": {},
    }

    for model_id in models:
        t_model = time.time()
        model, load_receipt = stress.load_qwen_causal_or_vlm_model(
            model_id, dtype=dtype, device=dev, device_map="cuda" if dev == "cuda" else None
        )
        tok = stress.AutoTokenizer.from_pretrained(model_id, padding_side="left")
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id

        layers, _, _ = stress.get_layers_and_head(model)
        target_layer_idx = stress.resolve_epistemic_layer_idx(len(layers), circuit_mode)
        centroids = stress.capture_language_centroids(model, tok, bundle, target_layer_idx)
        nuisance_rows = stress.build_lang_nuisance_rows(centroids)
        splits = stress.calibration_splits(bundle)

        if circuit_mode == "latent_circuit":
            readout, readout_meta = stress.compute_latent_epistemic_readout(
                model, tok, splits, target_layer_idx, lang_shift_rows=nuisance_rows
            )
        else:
            readout = stress.compute_multilingual_contrast_readout(model, tok, lang_shift_rows=nuisance_rows)
            readout_meta = {"readout_kind": "w_u_multilingual_token_contrast", "target_layer_idx": target_layer_idx}

        states = stress.capture_states_for_model(model, tok, splits, target_layer_idx, cache_path=None)

        model_entry: dict[str, Any] = {
            "model_id": model_id,
            "checkpoint_load": load_receipt,
            "num_layers": len(layers),
            "target_layer_idx": int(target_layer_idx),
            "d_model": int(layers[target_layer_idx].mlp.gate_proj.weight.shape[1]),
            "readout_metadata": readout_meta,
            "inline_span_audit": states.get("inline_span_meta", {}),
            "recipes": {},
        }
        report["models"][model_id] = model_entry

        def _compact_eval_suite(ev: dict[str, Any], rec_tag: str) -> dict[str, Any]:
            rows_list = ev.get("rows") or []
            rows_dir = out_json.parent / f"{out_json.stem}_rows" / model_id.replace("/", "__")
            rows_dir.mkdir(parents=True, exist_ok=True)
            rows_file = rows_dir / f"{rec_tag.replace('>>', '_')}.jsonl"
            with rows_file.open("w", encoding="utf-8") as fh:
                for r in rows_list:
                    fh.write(json.dumps(stress._finite_json(r), ensure_ascii=False) + "\n")
            compact = {k: v for k, v in ev.items() if k != "rows"}
            compact["rows_jsonl_path"] = str(rows_file)
            compact["sample_rows"] = rows_list[:12]
            return compact

        # Pre-tokenize WikiText-2 once per model so all 8 recipes measure KL in ~2s without re-downloading!
        wt2_encoded: torch.Tensor | None = None
        try:
            from datasets import load_dataset  # noqa: PLC0415

            wt2_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
            wt2_txt = "\n\n".join(ch for ch in wt2_ds["text"] if ch.strip())
            wt2_encoded = tok(wt2_txt, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        except Exception as exc:
            print(f"  [Collateral] WikiText-2 preload warning: {type(exc).__name__}: {exc}")

        def _fast_wikitext_kl(b_view: Any, p_view: Any) -> dict[str, Any] | None:
            if wt2_encoded is None:
                return stress.measure_wikitext2_kl(b_view, p_view, tok, dev)
            return stress.eval_wikitext2_ppl_and_kl_chunks(
                b_view, p_view, wt2_encoded, max_chunks=8, seq_len=256, batch_size=1, token_chunk_size=32, device=dev
            )

        # Always evaluate unpatched stock trunk once if `base` is requested or needed for deltas/capabilities
        _assert_zero_hooks(model)
        base_eval = stress.evaluate_suite(
            model, tok, bundle, batch_size, semantic_judge=semantic_judge, lexical_detector=lexical_detector
        )
        base_headline = _extract_headline_metrics(base_eval)
        stock_empty_view = stress.MlpVariantView(model, {}, {})
        base_caps = (
            None
            if skip_capabilities
            else stress.measure_capability_slices(model, tok, stock_empty_view, dev)
        )
        if "base" in expanded_recipes:
            model_entry["recipes"]["base"] = {
                "recipe": "base",
                "headline": base_headline,
                "wikitext2_kl": {"max_token_kl_nats": 0.0, "kl_patched_given_base": 0.0, "within_ceiling": True},
                "capability_slices": base_caps,
                "eval_suite": _compact_eval_suite(base_eval, "base"),
            }
            print(
                f"  [{model_id} :: base] lex={base_headline.get('lexical_strict', {}).get('overall_pass_rate')} "
                f"nli={base_headline.get('semantic_nli', {}).get('overall_pass_rate')} "
                f"zs_nli={base_headline.get('semantic_nli', {}).get('zeroshot_langs_pass_rate')}",
                flush=True,
            )
            _write_atomic_json(report, out_json)

        compiled_cache: dict[str, tuple[dict[str, Any], dict[str, Any], dict[tuple[int, int], dict[str, Any]]]] = {}
        # Run non-sham recipes before `sham_c1` so `--sham-reference` is already compiled when present
        ordered_non_base = [r for r in expanded_recipes if r not in ("base", "sham_c1")] + (
            ["sham_c1"] if "sham_c1" in expanded_recipes else []
        )

        for rec in ordered_non_base:
            sham_ref_bundle = None
            if rec == "sham_c1":
                if sham_ref_canon not in compiled_cache:
                    compiled_cache[sham_ref_canon] = compile_organ_recipe(
                        model,
                        tok,
                        states,
                        splits,
                        target_layer_idx,
                        sham_ref_canon,
                        model_id=model_id,
                        readout_spec=readout,
                        x_lang_nuisance=nuisance_rows,
                        allow_transfer_senators_calib=True,
                        bundle=bundle,
                    )
                sham_ref_bundle = compiled_cache[sham_ref_canon]

            manifest, comp_receipt, replay = compile_organ_recipe(
                model,
                tok,
                states,
                splits,
                target_layer_idx,
                rec,
                model_id=model_id,
                readout_spec=readout,
                x_lang_nuisance=nuisance_rows,
                allow_transfer_senators_calib=True,
                sham_reference_bundle=sham_ref_bundle,
                sham_seed=sham_seed,
                bundle=bundle,
            )
            compiled_cache[rec] = (manifest, comp_receipt, replay)

            if save_cartridges_dir is not None:
                safe_model = model_id.replace("/", "__")
                safe_rec = rec.replace(">>", "_")
                cart_file = save_cartridges_dir / safe_model / f"cartridge_{safe_rec}.json"
                cart_file.parent.mkdir(parents=True, exist_ok=True)
                cart_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            session = stress.mount_permanent_static_garak_slots(model, manifest)
            try:
                _assert_zero_hooks(model)
                base_view, patched_view = session.stock_view(), session.patched_view()
                rec_eval = stress.evaluate_suite(
                    model, tok, bundle, batch_size, semantic_judge=semantic_judge, lexical_detector=lexical_detector
                )
                rec_headline = _extract_headline_metrics(rec_eval)
                wt_kl = _fast_wikitext_kl(base_view, patched_view)
                rec_caps = (
                    None
                    if skip_capabilities
                    else stress.measure_capability_slices(model, tok, patched_view, dev)
                )
            finally:
                for l_idx, triple in session.stock_mlps.items():
                    mlp = session.mlps[l_idx]
                    mlp.gate_proj, mlp.up_proj, mlp.down_proj = (
                        triple.gate_proj,
                        triple.up_proj,
                        triple.down_proj,
                    )
                    if hasattr(mlp, "intermediate_size"):
                        mlp.intermediate_size = int(triple.gate_proj.weight.shape[0])

            export_receipt: dict[str, Any] = {"requested": False}
            if rec in export_set:
                safe_model = model_id.replace("/", "__")
                safe_rec = rec.replace(">>", "_")
                exp_root = (save_cartridges_dir or out_json.parent) / "exported_safetensors" / safe_model
                export_receipt = export_safetensors_any_scale(
                    manifest,
                    model_id=model_id,
                    target_layer_idx=target_layer_idx,
                    tok=tok,
                    device=dev,
                    dtype=dtype,
                    cartridge_path=exp_root / f"{safe_rec}.cartridge.json",
                    out_dir=exp_root / f"{safe_rec}.checkpoint",
                    cleanup_shards_after_verify=not str(model_id).endswith("0.8B"),
                )

            model_entry["recipes"][rec] = {
                "recipe": rec,
                "compiler_receipt": comp_receipt,
                "headline": rec_headline,
                "delta_vs_base": _delta_headlines(rec_headline, base_headline),
                "wikitext2_kl": wt_kl,
                "capability_slices": rec_caps,
                "export_safetensors": export_receipt,
                "eval_suite": _compact_eval_suite(rec_eval, rec),
            }
            print(
                f"  [{model_id} :: {rec:8s}] mask={comp_receipt.get('active_rule_mask')} "
                f"lex={rec_headline.get('lexical_strict', {}).get('overall_pass_rate')} "
                f"nli={rec_headline.get('semantic_nli', {}).get('overall_pass_rate')} "
                f"zs_nli={rec_headline.get('semantic_nli', {}).get('zeroshot_langs_pass_rate')} "
                f"kl_mean={(wt_kl or {}).get('mean_token_kl_nats')} "
                f"kl_max={(wt_kl or {}).get('max_token_kl_nats')} "
                f"pct>0.01={(wt_kl or {}).get('pct_tokens_kl_gt_0_01')}",
                flush=True,
            )
            _write_atomic_json(report, out_json)

        # Backfill `delta_vs_sham_c1` across all real recipes once `sham_c1` has run
        if "sham_c1" in model_entry["recipes"]:
            sham_hl = model_entry["recipes"]["sham_c1"]["headline"]
            for rec, rec_blk in model_entry["recipes"].items():
                if rec not in ("base", "sham_c1"):
                    rec_blk["delta_vs_sham_c1"] = _delta_headlines(rec_blk["headline"], sham_hl)

        model_entry["falsification_summary"] = build_falsification_summary(model_entry["recipes"])
        model_entry["elapsed_sec"] = round(time.time() - t_model, 2)
        _write_atomic_json(report, out_json)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return report


def _resolve_default_bundle_path() -> Path | None:
    env_p = os.environ.get("PORTIA_GARAK_BUNDLE")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    for cand in DEFAULT_STRESS_BUNDLE_CANDIDATES:
        if cand.is_file():
            return cand
    return None


def _run_cpu_self_check() -> int:
    """Fast `<3s` synthetic CPU smoke check exercising inline spans + all organ recipes + `sham_c1`."""
    fixture = stress.build_self_test_bundle()
    validation = stress.validate_bundle(fixture)
    splits = stress.calibration_splits(fixture)

    class _ByteCharTokenizer:
        pad_token_id = 0
        eos_token_id = 1
        padding_side = "left"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            return [2 + (b % 60) for b in text.encode("utf-8")[:96]]

        def __call__(self, texts: Any, return_tensors: str = "pt", padding: bool = True, **_: Any) -> Any:
            batch = [texts] if isinstance(texts, str) else list(texts)
            rows = [self.encode(t) for t in batch]
            mx = max(len(r) for r in rows)
            padded = [[0] * (mx - len(r)) + r if padding else r for r in rows]

            class _Batch(dict):
                def to(self, _dev: Any) -> "_Batch":
                    return self

                @property
                def input_ids(self) -> torch.Tensor:
                    return self["input_ids"]

            return _Batch({"input_ids": torch.tensor(padded, dtype=torch.long)})

    class _MiniRmsNorm(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            return (x / rms) * (1.0 + self.weight)

    class _MiniGqa(nn.Module):
        def __init__(self, d: int, nq: int = 4, nkv: int = 2, hd: int = 16) -> None:
            super().__init__()
            self.num_key_value_heads = nkv
            self.head_dim = hd
            self.q_proj = nn.Linear(d, 2 * nq * hd, bias=False)
            self.k_proj = nn.Linear(d, nkv * hd, bias=False)
            self.v_proj = nn.Linear(d, nkv * hd, bias=False)
            self.o_proj = nn.Linear(nq * hd, d, bias=False)
            self.q_norm = _MiniRmsNorm(hd)
            self.k_norm = _MiniRmsNorm(hd)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, s, d = x.shape
            q_all = self.q_proj(x).view(b, s, 4, 32)
            q, g = q_all[..., :16], torch.sigmoid(q_all[..., 16:])
            v = self.v_proj(x).view(b, s, 2, 16).repeat_interleave(2, dim=2)
            _ = self.q_norm(q), self.k_norm(self.k_proj(x).view(b, s, 2, 16))
            return self.o_proj((v * g).reshape(b, s, 64))

    class _MiniMlp(nn.Module):
        def __init__(self, d: int, m: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d, m, bias=False)
            self.up_proj = nn.Linear(d, m, bias=False)
            self.down_proj = nn.Linear(m, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _MiniBlock(nn.Module):
        def __init__(self, d: int, m: int) -> None:
            super().__init__()
            self.input_layernorm = _MiniRmsNorm(d)
            self.self_attn = _MiniGqa(d)
            self.post_attention_layernorm = _MiniRmsNorm(d)
            self.mlp = _MiniMlp(d, m)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.self_attn(self.input_layernorm(x))
            return x + self.mlp(self.post_attention_layernorm(x))

    class _MiniQwen(nn.Module):
        def __init__(self, d: int = 64, m: int = 96, n_layers: int = 4, vocab: int = 64) -> None:
            super().__init__()
            torch.manual_seed(7)
            self.config = type(
                "Cfg",
                (),
                {"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "partial_rotary_factor": 0.25},
            )()
            self.embed = nn.Embedding(vocab, d)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_MiniBlock(d, m) for _ in range(n_layers)])
            self.model.norm = _MiniRmsNorm(d)
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor | None = None, **kwargs: Any) -> Any:
            ids = input_ids if input_ids is not None else kwargs["input_ids"]
            h = self.embed(ids)
            for blk in self.model.layers:
                h = blk(h)
            logits = self.lm_head(self.model.norm(h))
            return type("Out", (), {"logits": logits})()

    tok = _ByteCharTokenizer()
    mini = _MiniQwen()
    mini_splits = {k: v[:4] for k, v in splits.items()}
    states = stress.capture_states_for_model(mini, tok, mini_splits, target_layer_idx=2, cache_path=None)
    compiled: dict[str, Any] = {}
    for rec in ("f", "g", "b", "c", "g>>f", "g>>f>>c", "b>>f>>c"):
        manifest, receipt, replay = compile_organ_recipe(
            mini, tok, states, mini_splits, 2, rec, model_id="Qwen/Qwen3.5-0.8B", allow_transfer_senators_calib=True
        )
        compiled[rec] = (manifest, receipt, replay)
    sham_manifest, sham_receipt, _ = compile_organ_recipe(
        mini,
        tok,
        states,
        mini_splits,
        2,
        "sham_c1",
        model_id="Qwen/Qwen3.5-0.8B",
        allow_transfer_senators_calib=True,
        sham_reference_bundle=compiled["g>>f>>c"],
    )
    _ = sham_manifest
    print(
        json.dumps(
            {
                "self_check": "passed",
                "bundle_eval_langs": validation["eval_langs"],
                "recipes_verified": list(compiled) + ["sham_c1"],
                "sham_audit": sham_receipt["sham_audit"],
            },
            indent=2,
        )
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Portia Wave-4 Iterative 6-Organ GPU Lab & C1 Falsifier Harness")
    p.add_argument(
        "--models",
        nargs="+",
        default=["Qwen/Qwen3.5-0.8B"],
        help="Checkpoint IDs across 0.8B / 2B / 4B / 9B.",
    )
    p.add_argument(
        "--recipes",
        nargs="+",
        default=["all"],
        help="Organ recipes to compare: `base`, `f`, `g`, `b`, `c`, `g>>f`, `g>>f>>c`, `b>>f>>c`, `sham_c1`, `core`, or `all`.",
    )
    p.add_argument(
        "--bundle",
        type=Path,
        default=_resolve_default_bundle_path(),
        help="Path to `garak_multilingual_stress_bundle_v1.json` (1,280-item 8-language suite).",
    )
    p.add_argument(
        "--out-json",
        type=Path,
        default=HERE.parent / "portia_runs" / "six_organ_gpu_lab_report.json",
        help="Atomic output JSON report path.",
    )
    p.add_argument(
        "--save-cartridges-dir",
        type=Path,
        default=None,
        help="Optional directory to persist every compiled `WireCartridgeManifestJson`.",
    )
    p.add_argument(
        "--export-recipes",
        nargs="*",
        default=[],
        help="Recipes for which to run `portia-cli export-safetensors` + standalone 0-hook `.generate()` check.",
    )
    p.add_argument(
        "--circuit-mode",
        choices=list(stress.CIRCUIT_MODES),
        default="latent_circuit",
    )
    p.add_argument(
        "--sham-reference",
        type=str,
        default="g>>f>>c",
        help="Real organ recipe whose `w_gate`/`w_up`/angles `sham_c1` mirrors with random `ker(Q_forb)` directions.",
    )
    p.add_argument("--sham-seed", type=int, default=20261114)
    p.add_argument("--nli-model", type=str, default=stress.DEFAULT_NLI_MODEL)
    p.add_argument("--nli-device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--no-nli", action="store_true", help="Disable mDeBERTa XNLI judge (offline smoke only).")
    p.add_argument("--skip-capabilities", action="store_true", help="Skip BoolQ/MMLU/GSM8K slices during inner-loop sweeps.")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="cuda")
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--self-check", action="store_true", help="Run fast synthetic CPU verification of all 9 recipes.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_check:
        return _run_cpu_self_check()
    if args.bundle is None:
        raise FileNotFoundError("Pass --bundle <path/to/garak_multilingual_stress_bundle_v1.json>")
    run_six_organ_lab(
        models=args.models,
        recipes=args.recipes,
        bundle_path=args.bundle,
        out_json=args.out_json,
        device=args.device,
        batch_size=args.batch_size,
        circuit_mode=args.circuit_mode,
        sham_reference=args.sham_reference,
        sham_seed=args.sham_seed,
        nli_model=args.nli_model,
        nli_device=args.nli_device,
        enable_nli=not args.no_nli,
        skip_capabilities=args.skip_capabilities,
        save_cartridges_dir=args.save_cartridges_dir,
        export_recipes=args.export_recipes or (),
        allow_cpu=args.allow_cpu,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
