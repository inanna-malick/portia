"""
`scripts.mech_interp.fisher_compiler` — Pure Tensor/PyTorch CUDA Solver Backend (`0%` DSL in Python)
consuming Rust `portia_compiler::ir::LoweredSqlCircuitPlan` + Multi-Layer `.safetensors` Bundles.

Architecture (`Path B` Frontend/Backend Split):
  - **Rust (`crates/portia-compiler/src/ir/scale_recipe.rs`):** Owns `100%` of the declarative
    `ir::Circuit` DSL (`SharedEpistemicCore + ModelScaleTier` across `Sub1B`, `Mid2B`, `Mid4B`,
    `Large9BPlus`), causal stage verification (`circuit.capture_plan()`), and emits
    `LoweredSqlCircuitPlan` JSON (`--oracle-capture-out` or `portia-cli compile --emit-circuit-plan`).
  - **Python (`fisher_compiler.py`):** Dumb PyTorch/CUDA tensor solver (`SVD`, `QR`, `G_pair`
    midpoint Gram whitening, GPU IRLS reverse-bias `w_gate` + Centroid-Ray `w_up`, Mode-Wide
    Partition-of-Unity, and Layer-`(L-1)` contextual-secant anti-echo nullspace projection)
    lowering Rust's `LoweredSqlCircuitPlan` into `WireCartridgeManifestJson` + `.png` guard X-rays.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from safetensors import safe_open
from safetensors.numpy import load as safetensors_load_bytes
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_hooks import (
    CartridgeBankMounter,
    _get_layers,
    _get_norm_eps,
    _get_norm_multiplier,
    _get_unembedding_and_final_norm,
    _resolve_language_config,
    inspect_hf_norm_spec,
)
from worker_common.checkpoint import try_resolve_portia_cli_binary
from worker_common.deflation import compute_sibling_pair_midpoint_gram


MODE_FIRST_BPE_NAME: Dict[str, str] = {
    "Probe": "Probe",
    "Read": "Read",
    "Ask": "Ask",
    "Write": "Write",
    "Result": "Result",
    "Abstain": "Abstain",
}

EPISODE_START_RULES = frozenset({
    "R0_chitchat_ask",
    "R1_probe_catalog_initial",
    "R7c_abstain_readonly_session",
})


SUPPORTED_CIRCUIT_PLAN_SCHEMAS = frozenset({
    "portia-sql-circuit-plan-v1",
    "portia-circuit-plan-v2",
})

V2_CATEGORY_PLAN_VALUE_ERROR = (
    "portia-circuit-plan-v2 category plans compile via "
    "`portia-cli compile <plan_v2.json> --out-json <cart.json>`; "
    "fisher_compiler.py targets SQL v1 ribbon plans"
)


def _reject_explicit_non_sql_v2_domain(plan: Dict[str, Any]) -> None:
    """Raise `ValueError` immediately when a `portia-circuit-plan-v2` plan declares a non-SQL domain."""
    if not isinstance(plan, dict) or plan.get("schema_version") != "portia-circuit-plan-v2":
        return
    for key in ("domain_spec", "domain"):
        dom = plan.get(key)
        if isinstance(dom, dict):
            dom_tag = str(dom.get("domain") or "").strip().lower()
            if dom_tag and dom_tag != "sql":
                raise ValueError(V2_CATEGORY_PLAN_VALUE_ERROR)
            if dom_tag == "sql" and not isinstance(dom.get("legacy_sql_plan"), dict) and "ribbon_bridge" not in plan:
                raise ValueError(V2_CATEGORY_PLAN_VALUE_ERROR)
        elif isinstance(dom, str) and dom.strip().lower() not in ("", "sql"):
            raise ValueError(V2_CATEGORY_PLAN_VALUE_ERROR)


def _unwrap_sql_circuit_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    """
    Unwrap `portia-circuit-plan-v2` SQL plans (`domain.legacy_sql_plan` / `domain_spec.legacy_sql_plan`
    when `domain == 'sql'`) into the v1 SQL ribbon dictionary, and fail closed with an actionable
    `ValueError` on `portia-circuit-plan-v2` category plans lacking `legacy_sql_plan` / `ribbon_bridge`.
    """
    if not isinstance(plan, dict):
        raise ValueError(f"Expected lowered circuit plan dict, got {type(plan).__name__}")
    schema_ver = plan.get("schema_version")
    if schema_ver is not None and schema_ver not in SUPPORTED_CIRCUIT_PLAN_SCHEMAS:
        raise ValueError(
            f"Unsupported circuit plan schema_version={schema_ver!r}; "
            f"supported={sorted(SUPPORTED_CIRCUIT_PLAN_SCHEMAS)}"
        )
    _reject_explicit_non_sql_v2_domain(plan)
    if schema_ver != "portia-circuit-plan-v2":
        if "ribbon_bridge" not in plan:
            raise ValueError(V2_CATEGORY_PLAN_VALUE_ERROR)
        return plan

    legacy_sql: Optional[Dict[str, Any]] = None
    for key in ("domain_spec", "domain"):
        dom = plan.get(key)
        if isinstance(dom, dict):
            if str(dom.get("domain") or "").strip().lower() != "sql":
                raise ValueError(V2_CATEGORY_PLAN_VALUE_ERROR)
            cand = dom.get("legacy_sql_plan")
            if isinstance(cand, dict):
                legacy_sql = dict(cand)
                break
            raise ValueError(V2_CATEGORY_PLAN_VALUE_ERROR)
    if legacy_sql is None and isinstance(plan.get("legacy_sql_plan"), dict):
        if str(plan.get("domain") or "sql").strip().lower() != "sql":
            raise ValueError(V2_CATEGORY_PLAN_VALUE_ERROR)
        legacy_sql = dict(plan["legacy_sql_plan"])

    if legacy_sql is not None:
        if not legacy_sql.get("activations_safetensors_sha256"):
            outer_sha = plan.get("activations_safetensors_sha256")
            if not outer_sha:
                bindings = plan.get("sidecar_bindings") or []
                if isinstance(bindings, list) and bindings and isinstance(bindings[0], dict):
                    outer_sha = bindings[0].get("raw_safetensors_sha256")
            if outer_sha:
                legacy_sql["activations_safetensors_sha256"] = outer_sha
        if "ribbon_bridge" not in legacy_sql:
            raise ValueError(V2_CATEGORY_PLAN_VALUE_ERROR)
        return legacy_sql

    if "ribbon_bridge" in plan and "orient_router" in plan:
        return plan
    raise ValueError(V2_CATEGORY_PLAN_VALUE_ERROR)


def _try_peek_sql_circuit_plan(plan: Any) -> Dict[str, Any]:
    if not isinstance(plan, dict):
        return {}
    for key in ("domain_spec", "domain"):
        dom = plan.get(key)
        if isinstance(dom, dict) and str(dom.get("domain") or "").strip().lower() == "sql":
            if isinstance(dom.get("legacy_sql_plan"), dict):
                return dom["legacy_sql_plan"]
    if isinstance(plan.get("legacy_sql_plan"), dict):
        return plan["legacy_sql_plan"]
    return plan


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
        lm_layers = _get_layers(model)
        norm_ref = lm_layers[0].post_attention_layernorm if len(lm_layers) > 0 else None
        lang_cfg = _resolve_language_config(model)
        raw_norm_w = getattr(norm_ref, "weight", None)
        d_m = (
            int(raw_norm_w.numel())
            if isinstance(raw_norm_w, torch.Tensor) and int(raw_norm_w.numel()) > 0
            else int(getattr(lang_cfg, "hidden_size", 0) or 1)
        )
        conv_m, _, eps_m = inspect_hf_norm_spec(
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
    t_w = torch.tensor(raw_w, dtype=torch.float32)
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
        conv, _ = _resolve_rmsnorm_convention_and_eps(meta=meta, geom=geom, model=model)
        return _scale_raw_norm_weight(nw, d, conv)
    if model is not None:
        try:
            _, fn_w = _get_unembedding_and_final_norm(model)
            if int(fn_w.numel()) == d:
                return fn_w.detach().float().cpu()
        except (AttributeError, RuntimeError):
            pass
    return torch.ones(d, dtype=torch.float32)


def resolve_lowered_circuit_plan(
    capture_json_path: Path,
    meta: Dict[str, Any],
    circuit_plan_path: Optional[str | Path] = None,
    *,
    prefer_fresh_rust_plan: bool = False,
) -> Dict[str, Any]:
    """
    Load the authoritative Rust lowered circuit plan (`portia-sql-circuit-plan-v1` or `portia-circuit-plan-v2`) from:
      1. explicit `circuit_plan_path` JSON,
      2. fresh `portia-cli compile --emit-circuit-plan` when `prefer_fresh_rust_plan=True` (so cached
         sidecars pick up newly compiled `scale_recipe.rs` edits immediately),
      3. `meta["lowered_circuit_plan"]` embedded at harvest time by Rust, or
      4. `portia-cli compile --emit-circuit-plan` fallback.
    Zero fallback DSL definitions live in Python.
    """
    if circuit_plan_path is not None:
        loaded_plan = json.loads(Path(circuit_plan_path).read_text(encoding="utf-8"))
        _reject_explicit_non_sql_v2_domain(loaded_plan)
        return loaded_plan

    cli_bin = try_resolve_portia_cli_binary()
    if prefer_fresh_rust_plan and cli_bin is not None:
        with tempfile.NamedTemporaryFile(suffix=".plan.json", delete=False) as tf:
            tmp_out = Path(tf.name)
        try:
            subprocess.run(
                [
                    str(cli_bin),
                    "compile",
                    "--emit-circuit-plan",
                    "--input-json",
                    str(capture_json_path),
                    "--out-json",
                    str(tmp_out),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            fresh_plan = json.loads(tmp_out.read_text(encoding="utf-8"))
            _reject_explicit_non_sql_v2_domain(fresh_plan)
            return fresh_plan
        finally:
            tmp_out.unlink(missing_ok=True)

    embedded = meta.get("lowered_circuit_plan")
    if isinstance(embedded, dict) and embedded.get("schema_version") in SUPPORTED_CIRCUIT_PLAN_SCHEMAS:
        _reject_explicit_non_sql_v2_domain(embedded)
        return embedded

    if cli_bin is not None:
        with tempfile.NamedTemporaryFile(suffix=".plan.json", delete=False) as tf:
            tmp_out = Path(tf.name)
        try:
            subprocess.run(
                [
                    str(cli_bin),
                    "compile",
                    "--emit-circuit-plan",
                    "--input-json",
                    str(capture_json_path),
                    "--out-json",
                    str(tmp_out),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            return json.loads(tmp_out.read_text(encoding="utf-8"))
        finally:
            tmp_out.unlink(missing_ok=True)

    raise RuntimeError(
        f"Capture bundle {capture_json_path} does not embed `lowered_circuit_plan` and `portia-cli` "
        "binary was not found; run `portia-cli compile --emit-circuit-plan --input-json <in> --out-json <plan>` "
        "in Rust and pass `circuit_plan_path=<plan>`."
    )


def _compute_tensors_content_sha256(tensors: Dict[str, torch.Tensor]) -> str:
    """Deterministic SHA-256 over sorted `(key, shape, float32_le_bytes)` entries of `tensors`."""
    h = hashlib.sha256()
    for k in sorted(tensors.keys()):
        t = tensors[k].detach().to(device="cpu", dtype=torch.float32).contiguous()
        h.update(k.encode("utf-8") + b"\x00")
        h.update(str(tuple(t.shape)).encode("utf-8") + b"\x00")
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _is_valid_sha256_hex(val: Any) -> bool:
    if not isinstance(val, str) or len(val.strip()) != 64:
        return False
    return all(c in "0123456789abcdefABCDEF" for c in val.strip())


def load_capture_bundle(capture_json_path: str | Path) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """Load capture metadata + `.safetensors` sidecar (`R2-23` fail-closed on declared sidecar + raw SHA-256 witness)."""
    cpath = Path(capture_json_path)
    meta = json.loads(cpath.read_text(encoding="utf-8"))
    st_rel = meta.get("activations_safetensors")
    explicit_sidecar_declared = isinstance(st_rel, str) and bool(st_rel.strip())
    expected_sha = (
        meta.get("activations_safetensors_sha256")
        or meta.get("sidecar_bytes_sha256")
        or (meta.get("lowered_circuit_plan") or {}).get("activations_safetensors_sha256")
    )

    st_path: Optional[Path] = None
    if explicit_sidecar_declared:
        rel_p = Path(str(st_rel))
        st_path = rel_p if rel_p.is_absolute() else (cpath.parent / rel_p)
        if not st_path.is_file():
            raise FileNotFoundError(
                f"Capture bundle {cpath} explicitly declares activations_safetensors={st_rel!r}, "
                f"but sidecar file {st_path} does not exist (refusing silent fallback)."
            )
    else:
        default_st = Path(str(cpath) + ".activations.safetensors")
        if default_st.is_file():
            st_path = default_st
        elif expected_sha:
            raise FileNotFoundError(
                f"Capture bundle {cpath} declares sidecar SHA-256 {expected_sha!r} without a `.safetensors` file "
                f"at {default_st} (refusing silent inline fallback)."
            )

    tensors: Dict[str, torch.Tensor] = {}
    if st_path is not None:
        raw_st_bytes = st_path.read_bytes()
        opened_sha256 = hashlib.sha256(raw_st_bytes).hexdigest()
        if expected_sha and str(expected_sha).strip().lower() != opened_sha256.lower():
            raise ValueError(
                f"Sidecar SHA-256 mismatch for {st_path}: expected {expected_sha}, got {opened_sha256}"
            )
        np_map = safetensors_load_bytes(raw_st_bytes)
        for k, arr in np_map.items():
            tensors[k] = torch.from_numpy(np.array(arr, dtype=np.float32))
        meta["_opened_sidecar_bytes_sha256"] = opened_sha256
        meta["_opened_sidecar_path"] = str(st_path.resolve())
        meta["_opened_tensors_content_sha256"] = _compute_tensors_content_sha256(tensors)
    else:
        for l_str, rows in (meta.get("activations") or {}).items():
            tensors[f"activations.{l_str}"] = torch.tensor(rows, dtype=torch.float32)
        for l_str, rows in (meta.get("residuals") or {}).items():
            tensors[f"residuals.{l_str}"] = torch.tensor(rows, dtype=torch.float32)
    return meta, tensors


def _verify_preloaded_bundle_provenance(
    cpath: Path,
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
) -> str:
    """Fail-closed `R2-23` provenance check on `preloaded_bundle=(meta, tensors)`:
    requires a valid `_opened_sidecar_bytes_sha256` AND verifies `tensors` against the raw sidecar."""
    raw_opened_sha = meta.get("_opened_sidecar_bytes_sha256")
    if not _is_valid_sha256_hex(raw_opened_sha):
        raise ValueError(
            "preloaded_bundle lacks verified `_opened_sidecar_bytes_sha256`; "
            "load via `load_capture_bundle` from a `.safetensors` sidecar so raw SHA-256 provenance is bound."
        )
    opened_sha = str(raw_opened_sha).strip().lower()

    st_cand: Optional[Path] = None
    if isinstance(meta.get("_opened_sidecar_path"), str) and meta["_opened_sidecar_path"].strip():
        st_cand = Path(meta["_opened_sidecar_path"])
    elif isinstance(meta.get("activations_safetensors"), str) and meta["activations_safetensors"].strip():
        rel_p = Path(str(meta["activations_safetensors"]))
        st_cand = rel_p if rel_p.is_absolute() else (cpath.parent / rel_p)
    else:
        default_st = Path(str(cpath) + ".activations.safetensors")
        if default_st.is_file():
            st_cand = default_st

    if cpath.is_file():
        disk_meta = json.loads(cpath.read_text(encoding="utf-8"))
        disk_expected = (
            disk_meta.get("activations_safetensors_sha256")
            or disk_meta.get("sidecar_bytes_sha256")
            or (disk_meta.get("lowered_circuit_plan") or {}).get("activations_safetensors_sha256")
        )
        if disk_expected and str(disk_expected).strip().lower() != opened_sha:
            raise ValueError(
                f"preloaded_bundle `_opened_sidecar_bytes_sha256` ({opened_sha}) mismatches "
                f"on-disk capture SHA-256 ({disk_expected})."
            )
        if st_cand is None and isinstance(disk_meta.get("activations_safetensors"), str) and disk_meta["activations_safetensors"].strip():
            rel_d = Path(str(disk_meta["activations_safetensors"]))
            st_cand = rel_d if rel_d.is_absolute() else (cpath.parent / rel_d)

    actual_tensors_sha = _compute_tensors_content_sha256(tensors)
    recorded_tensors_sha = meta.get("_opened_tensors_content_sha256")
    if isinstance(recorded_tensors_sha, str) and _is_valid_sha256_hex(recorded_tensors_sha):
        if actual_tensors_sha != recorded_tensors_sha.strip().lower():
            raise ValueError(
                "preloaded_bundle `tensors` content digest does not match `_opened_tensors_content_sha256` "
                "from `load_capture_bundle` (in-memory tensor mutation detected)."
            )
        if st_cand is not None and st_cand.is_file():
            disk_sha = hashlib.sha256(st_cand.read_bytes()).hexdigest().lower()
            if disk_sha != opened_sha:
                raise ValueError(
                    f"preloaded_bundle sidecar SHA-256 mismatch vs {st_cand}: expected {opened_sha}, got {disk_sha}"
                )
        return opened_sha

    if st_cand is None or not st_cand.is_file():
        raise ValueError(
            "preloaded_bundle lacks `_opened_tensors_content_sha256` and no on-disk `.safetensors` sidecar "
            "was found to verify `tensors` against `_opened_sidecar_bytes_sha256`."
        )
    raw_st_bytes = st_cand.read_bytes()
    disk_sha = hashlib.sha256(raw_st_bytes).hexdigest().lower()
    if disk_sha != opened_sha:
        raise ValueError(
            f"preloaded_bundle sidecar SHA-256 mismatch vs {st_cand}: expected {opened_sha}, got {disk_sha}"
        )
    np_map = safetensors_load_bytes(raw_st_bytes)
    disk_tensors = {k: torch.from_numpy(np.array(arr, dtype=np.float32)) for k, arr in np_map.items()}
    if actual_tensors_sha != _compute_tensors_content_sha256(disk_tensors):
        raise ValueError(
            f"preloaded_bundle `tensors` do not match deserialized `.safetensors` sidecar {st_cand} (unbound/tampered arrays)."
        )
    return opened_sha


def fit_sibling_pair_g_pair_whitener(
    tensors: Dict[str, torch.Tensor],
    layer: int,
    d: int,
) -> Tuple[Optional[torch.Tensor], int]:
    """Compute `G_pair = sum_p w_p d_p d_p^T` from `sibling_pairs.post_pos_mean.<L>` & `post_neg_mean.<L>` sidecar keys."""
    pos_k = f"sibling_pairs.post_pos_mean.{layer}"
    neg_k = f"sibling_pairs.post_neg_mean.{layer}"
    if pos_k not in tensors or neg_k not in tensors:
        return None, 0
    pos_m = tensors[pos_k].float()
    neg_m = tensors[neg_k].float()
    if pos_m.ndim != 2 or neg_m.shape != pos_m.shape or int(pos_m.shape[1]) != int(d):
        raise ValueError(
            f"Malformed sibling_pairs midpoint tensors for layer {layer}: pos={tuple(pos_m.shape)}, neg={tuple(neg_m.shape)}, d={d}"
        )
    n_pairs = int(pos_m.shape[0])
    if n_pairs == 0:
        return torch.zeros((d, d), dtype=torch.float32), 0
    w_t = tensors.get("sibling_pairs.world_weights")
    g_res = compute_sibling_pair_midpoint_gram(
        pos_m,
        neg_m,
        world_weights=w_t.float() if w_t is not None else None,
    )
    return g_res["g_pair"].to(dtype=torch.float32), n_pairs


def segment_capture_trajectories(meta: Dict[str, Any], n_rows: int) -> List[int]:
    if "row_trajectory_ids" in meta and meta["row_trajectory_ids"]:
        if len(meta["row_trajectory_ids"]) != n_rows:
            raise ValueError("Capture rows do not align with their world IDs")
        return [int(x) for x in meta["row_trajectory_ids"]]
    starts: List[int] = []
    for ob in meta.get("obligations", []):
        if ob.get("obligation_id") in EPISODE_START_RULES:
            starts.extend(int(i) for i in ob.get("positive_prompt_indices", []))
    starts = sorted(set(starts))
    if not starts:
        return [0] * n_rows
    traj_ids = [0] * n_rows
    cur_t = 0
    s_ptr = 0
    for r in range(n_rows):
        while s_ptr + 1 < len(starts) and r >= starts[s_ptr + 1]:
            s_ptr += 1
            cur_t = s_ptr
        traj_ids[r] = cur_t
    return traj_ids


def _fit_residual_median(rows, traj_ids, fit_trajs):
    """Choose calibration rows before subsampling so guard worlds cannot set write norms."""
    if rows is None or not rows.numel():
        return None
    if rows.shape[0] != len(traj_ids):
        raise ValueError("Residual rows do not align with capture trajectory IDs")
    indices = range(len(traj_ids)) if fit_trajs is None else [
        i for i, trajectory in enumerate(traj_ids) if trajectory in fit_trajs
    ]
    if not indices:
        return None
    sampled = indices[::max(1, len(indices) // 4096)]
    return float(rows[list(sampled)].float().norm(dim=-1).median().item())


def segment_capture_episodes(
    meta: Dict[str, Any],
    n_rows: int,
    world_ids: Optional[Sequence[int]] = None,
) -> List[int]:
    """
    Segment flat capture rows into individual multi-turn episodes (~920 episodes across 24 worlds)
    so `G_pair` stage-midpoint Gram whitening removes per-episode language, persona, blind-schema,
    and table scenery while `fit_trajs` / `guard_trajs` still split strictly by `world_id`.
    """
    w_ids = list(world_ids) if world_ids is not None else segment_capture_trajectories(meta, n_rows)
    ep_start_rules = {"R0_chitchat_ask", "R1_probe_catalog_initial"}
    starts_set: set[int] = {0}
    for r in range(1, n_rows):
        if w_ids[r] != w_ids[r - 1]:
            starts_set.add(r)

    ob_by_id = {ob.get("obligation_id"): ob for ob in meta.get("obligations", [])}
    for rid in ep_start_rules:
        ob = ob_by_id.get(rid)
        if ob:
            # The harvester appends the router decision first, then its prefill background.
            starts_set.update(int(idx) for idx in ob.get("positive_prompt_indices", []))

    starts = sorted(s for s in starts_set if 0 <= s < n_rows)
    ep_ids = [0] * n_rows
    cur_e = 0
    s_ptr = 0
    for r in range(n_rows):
        while s_ptr + 1 < len(starts) and r >= starts[s_ptr + 1]:
            s_ptr += 1
            cur_e = s_ptr
        ep_ids[r] = cur_e
    return ep_ids


def split_into_spherical_subcones(
    X: torch.Tensor,
    min_internal_cos: float = 0.925,
    max_subcones: int = 3,
    min_cluster_size: int = 3,
) -> List[torch.Tensor]:
    if X.shape[0] < 2 * min_cluster_size:
        return [X]
    Xn = F.normalize(X, dim=-1)
    S = Xn @ Xn.T
    if float(S.min().item()) >= min_internal_cos:
        return [X]

    for k in range(2, max_subcones + 1):
        flat_min = int(S.argmin().item())
        i0, i1 = flat_min // X.shape[0], flat_min % X.shape[0]
        centers = [Xn[i0], Xn[i1]]
        while len(centers) < k:
            C_stack = torch.stack(centers, dim=0)
            max_sim_to_c = (Xn @ C_stack.T).max(dim=1).values
            centers.append(Xn[int(max_sim_to_c.argmin().item())])
        C = torch.stack(centers, dim=0)
        labels = torch.zeros(X.shape[0], dtype=torch.long)
        for _ in range(8):
            labels = (Xn @ C.T).argmax(dim=1)
            C = torch.stack([
                F.normalize(Xn[labels == ci].mean(dim=0), dim=0) if (labels == ci).any() else C[ci]
                for ci in range(k)
            ], dim=0)

        clusters = [X[labels == ci] for ci in range(k) if int((labels == ci).sum().item()) >= min_cluster_size]
        if not clusters:
            return [X]
        if sum(c.shape[0] for c in clusters) < X.shape[0]:
            surv_c = torch.stack([F.normalize(c.mean(dim=0), dim=0) for c in clusters], dim=0)
            re_lbl = (Xn @ surv_c.T).argmax(dim=1)
            clusters = [X[re_lbl == ci] for ci in range(surv_c.shape[0]) if (re_lbl == ci).any()]

        worst_cos = min(
            float((F.normalize(c, dim=-1) @ F.normalize(c, dim=-1).T).min().item())
            for c in clusters
        )
        if worst_cos >= min_internal_cos or k == max_subcones:
            return clusters
    return [X]


def _orient_fit_indices(meta, traj_ids, fit_trajs):
    return {
        ob["obligation_id"]: [
            i for i in ob["positive_prompt_indices"]
            if fit_trajs is None or traj_ids[i] in fit_trajs
        ]
        for ob in meta["obligations"] if ob["bank_name"] == "OrientTrunk"
    }


def _residual_scales(width_scale, r_med, r_aux_med):
    target = width_scale
    if r_med is not None and r_med > 1.0:
        target = max(0.40 * width_scale, min(6.0 * width_scale, r_med / 21.55))
    aux = target * 1.15
    if r_aux_med is not None and r_aux_med > 1.0:
        aux = min(target * 1.35, r_aux_med / 9.20)
    return target, aux


def build_orient_stage_tables(
    meta: Dict[str, Any],
    X_all: torch.Tensor,
    traj_ids: Sequence[int],
    allowed_trajs: Optional[set[int]] = None,
    episode_ids: Optional[Sequence[int]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[int, Dict[str, torch.Tensor]], torch.Tensor]:
    ep_ids = episode_ids if episode_ids is not None else traj_ids
    by_rule_rows: Dict[str, List[torch.Tensor]] = {}
    by_traj_stages: Dict[int, Dict[str, List[torch.Tensor]]] = {}
    bg_indices: set[int] = set()

    for ob in meta.get("obligations", []):
        if ob.get("bank_name") != "OrientTrunk":
            continue
        rid = ob["obligation_id"]
        by_rule_rows.setdefault(rid, [])
        for idx in ob.get("positive_prompt_indices", []):
            t_id = traj_ids[idx]
            if allowed_trajs is not None and t_id not in allowed_trajs:
                continue
            e_id = ep_ids[idx]
            row = X_all[idx]
            by_rule_rows[rid].append(row)
            by_traj_stages.setdefault(e_id, {}).setdefault(rid, []).append(row)
        for b_idx in ob.get("background_prompt_indices", []):
            t_id = traj_ids[b_idx]
            if allowed_trajs is None or t_id in allowed_trajs:
                bg_indices.add(int(b_idx))

    traj_means: Dict[int, Dict[str, torch.Tensor]] = {
        t_id: {rid: torch.stack(rows, dim=0).mean(dim=0) for rid, rows in rmap.items()}
        for t_id, rmap in by_traj_stages.items()
    }
    d = int(X_all.shape[1])
    raw_by_rule = {
        rid: (torch.stack(rows, dim=0) if rows else torch.zeros((0, d)))
        for rid, rows in by_rule_rows.items()
    }
    sorted_bg = sorted(bg_indices)
    X_bg = X_all[sorted_bg] if sorted_bg else torch.zeros((0, d))
    return raw_by_rule, traj_means, X_bg


def compute_trajectory_pair_midpoint_gram(
    traj_means: Dict[int, Dict[str, torch.Tensor]],
    d: int,
    protected_contrast_pairs: Sequence[Sequence[str]],
) -> Tuple[torch.Tensor, int]:
    rule_global_means: Dict[str, torch.Tensor] = {}
    all_rules = sorted({rid for stages in traj_means.values() for rid in stages})
    for r in all_rules:
        r_rows = [stages[r].double() for stages in traj_means.values() if r in stages]
        if r_rows:
            rule_global_means[r] = torch.stack(r_rows, dim=0).mean(dim=0)

    contrast_vecs: List[torch.Tensor] = []
    for pair in protected_contrast_pairs:
        if len(pair) == 2 and pair[0] in rule_global_means and pair[1] in rule_global_means:
            diff = rule_global_means[pair[0]] - rule_global_means[pair[1]]
            if float(diff.norm().item()) > 1e-6:
                contrast_vecs.append(diff / diff.norm())

    Q_intent = torch.linalg.qr(torch.stack(contrast_vecs, dim=1))[0] if contrast_vecs else None

    G_pair = torch.zeros((d, d), dtype=torch.float64)
    n_pairs_used = 0
    for i in range(len(all_rules)):
        ra = all_rules[i]
        for j in range(i + 1, len(all_rules)):
            rb = all_rules[j]
            shared = [
                0.5 * (stages[ra] + stages[rb]).double()
                for stages in traj_means.values()
                if ra in stages and rb in stages
            ]
            if len(shared) >= 2:
                M = torch.stack(shared, dim=0)
                Mc = M - M.mean(dim=0, keepdim=True)
                if Q_intent is not None:
                    Mc = Mc - (Mc @ Q_intent) @ Q_intent.T
                G_pair += (Mc.T @ Mc) / float(len(shared))
                n_pairs_used += 1

    return G_pair, n_pairs_used


def solve_fisher_reverse_bias_slot_pair(
    X_pos_bal: torch.Tensor,
    X_neg_list: Sequence[torch.Tensor],
    X_bg: torch.Tensor,
    within_centered_blocks: Sequence[torch.Tensor],
    G_pair: Optional[torch.Tensor] = None,
    *,
    pos_weight: float = 95.0,
    neg_weight: float = 85.0,
    bg_weight: float = 18.0,
    within_weight: float = 60.0,
    pair_weight: float = 180.0,
    lam: float = 55.0,
    g_pos: float = 4.2,
    g_neg: float = -8.0,
    u_pos: float = 1.0,
    irls_steps: int = 5,
    irls_neg_thresh: float = -2.6,
    irls_neg_mult: float = 2.05,
    irls_bg_thresh: float = -4.5,
    min_pos_row_cap: Optional[float] = None,
    min_neg_row_cap: Optional[float] = None,
    centroid_ray_up: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    d = int(X_pos_bal.shape[1])
    s_dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    Xp = X_pos_bal.to(device=s_dev, dtype=torch.float64)
    np_cnt = max(1, Xp.shape[0])

    G_reg = lam * torch.eye(d, device=s_dev, dtype=torch.float64)
    for Xc_raw in within_centered_blocks:
        if Xc_raw is not None and Xc_raw.shape[0] > 1:
            Xc = Xc_raw.to(device=s_dev, dtype=torch.float64)
            Xc = Xc - Xc.mean(dim=0, keepdim=True)
            G_reg = G_reg + (within_weight / float(Xc.shape[0])) * (Xc.T @ Xc)

    if G_pair is not None and pair_weight > 0.0:
        G_reg = G_reg + pair_weight * G_pair.to(device=s_dev, dtype=torch.float64)

    nonempty_negs = [
        Xn.to(device=s_dev, dtype=torch.float32)
        for Xn in X_neg_list
        if Xn is not None and Xn.shape[0] > 0
    ]
    if X_bg is not None and X_bg.shape[0] > 49152:
        bg_stride = max(1, X_bg.shape[0] // 49152)
        X_bg = X_bg[::bg_stride]
    Xb = X_bg.to(device=s_dev, dtype=torch.float32) if (X_bg is not None and X_bg.shape[0] > 0) else None

    w_pos_rows = torch.full((np_cnt,), pos_weight / float(np_cnt), device=s_dev, dtype=torch.float64)
    w_neg_rows = [
        torch.full((Xn.shape[0],), (neg_weight / float(len(nonempty_negs))) / float(Xn.shape[0]), device=s_dev, dtype=torch.float32)
        for Xn in nonempty_negs
    ]
    w_bg_rows = (
        torch.full((Xb.shape[0],), bg_weight / float(Xb.shape[0]), device=s_dev, dtype=torch.float32)
        if Xb is not None else None
    )
    eff_min_p = float(min_pos_row_cap) if min_pos_row_cap is not None else (pos_weight / 14.0)
    eff_min_n = (
        float(min_neg_row_cap)
        if min_neg_row_cap is not None
        else ((neg_weight / float(max(1, len(nonempty_negs)))) / 14.0)
    )
    w_pos_cap = torch.clamp(w_pos_rows * 28.0, min=eff_min_p)
    w_neg_caps = [torch.clamp(wn * 18.0, min=eff_min_n) for wn in w_neg_rows]
    w_bg_cap = torch.clamp(w_bg_rows * 48.0, min=bg_weight / 20.0) if w_bg_rows is not None else None

    wg_d = torch.zeros(d, device=s_dev, dtype=torch.float64)
    wu_d = torch.zeros(d, device=s_dev, dtype=torch.float64)
    pos_irl_floor = max(3.5, g_pos - 0.45)

    for step_idx in range(max(1, irls_steps + 1)):
        G = G_reg + (Xp.T * w_pos_rows.unsqueeze(0)) @ Xp
        rhs_g = Xp.T @ (w_pos_rows * g_pos)
        rhs_u = Xp.T @ (w_pos_rows * u_pos)

        for Xn, wn in zip(nonempty_negs, w_neg_rows):
            G = G + ((Xn.T * wn.unsqueeze(0)) @ Xn).double()
            rhs_g = rhs_g + (Xn.T @ (wn * float(g_neg))).double()

        if Xb is not None and w_bg_rows is not None:
            G = G + ((Xb.T * w_bg_rows.unsqueeze(0)) @ Xb).double()
            rhs_g = rhs_g + (Xb.T @ (w_bg_rows * float(g_neg))).double()

        wg_d = torch.linalg.solve(G, rhs_g)
        if not centroid_ray_up and step_idx == 0:
            wu_d = torch.linalg.solve(G, rhs_u)

        if step_idx < irls_steps:
            wg_f = wg_d.float()
            gp_cur = Xp @ wg_d
            bad_p = gp_cur < pos_irl_floor
            if bad_p.any():
                w_pos_rows = torch.where(bad_p, torch.minimum(w_pos_rows * 3.5, w_pos_cap), w_pos_rows)
            for bi, Xn in enumerate(nonempty_negs):
                gn_cur = Xn @ wg_f
                bad_n = gn_cur > irls_neg_thresh
                if bad_n.any():
                    w_neg_rows[bi] = torch.where(
                        bad_n,
                        torch.minimum(w_neg_rows[bi] * irls_neg_mult, w_neg_caps[bi]),
                        w_neg_rows[bi],
                    )
            if Xb is not None and w_bg_rows is not None and w_bg_cap is not None:
                gb_cur = Xb @ wg_f
                bad_b = gb_cur > irls_bg_thresh
                if bad_b.any():
                    w_bg_rows = torch.where(bad_b, torch.minimum(w_bg_rows * 3.2, w_bg_cap), w_bg_rows)

    wg = wg_d.detach().cpu().float()
    with torch.no_grad():
        if centroid_ray_up:
            if X_pos_bal.shape[0] > 0:
                c_pos = F.normalize(X_pos_bal.float().mean(dim=0), dim=0)
                up_vals = X_pos_bal.float() @ c_pos
                up_mean = float(up_vals.mean().item())
                wu = c_pos * (u_pos / max(0.10, abs(up_mean))) * (1.0 if up_mean >= 0.0 else -1.0)
            else:
                wu = torch.zeros(d, dtype=torch.float32)
        else:
            wu = wu_d.detach().cpu().float()
            up_vals = X_pos_bal @ wu
            up_mean = float(up_vals.mean().item()) if up_vals.numel() > 0 else 1.0
            if abs(up_mean) > 0.05:
                wu = wu * (u_pos / up_mean)

    return wg, wu


def _split_subcones_centered_outliers(
    X: torch.Tensor,
    *,
    min_cos: float = 0.78,
    max_k: int = 3,
    min_sz: int = 2,
    center_mean: bool = False,
) -> List[torch.Tensor]:
    if X.shape[0] <= max(1, min_sz) or max_k <= 1:
        return [X]
    base = (X - X.mean(dim=0, keepdim=True)) if (center_mean and X.shape[0] >= 8) else X
    norms = base.norm(dim=-1, keepdim=True)
    if float(norms.min().item()) < 1e-6:
        base = X
    Xn = F.normalize(base, dim=-1)
    S = Xn @ Xn.T
    if float(S.min().item()) >= min_cos:
        return [X]

    eff_max = min(max_k, X.shape[0] // max(1, min_sz))
    if eff_max <= 1:
        return [X]
    for k in range(2, eff_max + 1):
        flat_min = int(S.argmin().item())
        i0, i1 = flat_min // X.shape[0], flat_min % X.shape[0]
        centers = [Xn[i0], Xn[i1]]
        while len(centers) < k:
            c_stack = torch.stack(centers, dim=0)
            max_sim = (Xn @ c_stack.T).max(dim=1).values
            centers.append(Xn[int(max_sim.argmin().item())])
        C = torch.stack(centers, dim=0)
        labels = (Xn @ C.T).argmax(dim=1)
        for _ in range(6):
            C = torch.stack([
                F.normalize(Xn[labels == ci].mean(dim=0), dim=0) if (labels == ci).any() else C[ci]
                for ci in range(k)
            ], dim=0)
            labels = (Xn @ C.T).argmax(dim=1)
        clusters = [X[labels == ci] for ci in range(k) if int((labels == ci).sum().item()) >= min_sz]
        if not clusters:
            return [X]
        if sum(c.shape[0] for c in clusters) < X.shape[0]:
            surv = torch.stack([
                F.normalize((base[labels == ci]).mean(dim=0), dim=0)
                for ci in range(k)
                if int((labels == ci).sum().item()) >= min_sz
            ], dim=0)
            re_lbl = (Xn @ surv.T).argmax(dim=1)
            clusters = [X[re_lbl == ci] for ci in range(surv.shape[0]) if (re_lbl == ci).any()]
        worst_cos = min(
            float((F.normalize(c, dim=-1) @ F.normalize(c, dim=-1).T).min().item())
            for c in clusters
        )
        if worst_cos >= min_cos or k == eff_max:
            return clusters
    return [X]


def _solve_two_factor_span_diode(
    Xp: torch.Tensor,
    Xn_gate_blocks: Sequence[torch.Tensor],
    Xn_up_blocks: Sequence[torch.Tensor],
    within_blocks: Sequence[torch.Tensor],
    *,
    Xp_up_ref: Optional[torch.Tensor] = None,
    Xp_cal_ref: Optional[torch.Tensor] = None,
    G_pair: Optional[torch.Tensor] = None,
    max_subcones: int = 2,
    min_internal_cos: float = 0.82,
    min_cluster_size: int = 2,
    center_subcone_mean: bool = False,
    g_pos: float = 6.0,
    g_neg_per_block: Optional[Sequence[float]] = None,
    pos_weight: float = 280.0,
    neg_weight: float = 250.0,
    within_weight: float = 35.0,
    pair_weight: float = 0.0,
    lam_gate: float = 85.0,
    lam_up: float = 140.0,
    irls_steps: int = 8,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Two-factor `SwiGLU` (`w_gate ⊗ w_up`) span-cursor diode solver with Partition-of-Unity ridge:
      1. Solves `w_up` for `(Xp_up_ref -> +1.0, Xn_up_blocks -> 0.0)` with IRLS clamping on
         off-cursor `|Xn @ w_up|`, eliminating residual leakage even across the `-1.28` `SiLU` trough.
      2. Splits `Xp` into unimodal sub-cones (`max_subcones`) without `-8.0` sibling canyons and
         solves per-subcone `w_gate` against per-block `g_neg_per_block` targets.
      3. Calibrates per-subcone `alpha_c` via Partition-of-Unity ridge so
         `∑_c α_c SiLU(Xp_cal @ wg_c) * (Xp_cal @ wu_c) ≈ 1.0`.
    """
    d = int(Xp.shape[1])
    s_dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    subs = _split_subcones_centered_outliers(
        Xp,
        min_cos=min_internal_cos,
        max_k=max(1, max_subcones),
        min_sz=max(1, min_cluster_size),
        center_mean=center_subcone_mean,
    )

    Xp_u = (Xp_up_ref if (Xp_up_ref is not None and Xp_up_ref.shape[0] > 0) else Xp).to(
        device=s_dev, dtype=torch.float64
    )
    up_negs = [
        (Xn[:: max(1, Xn.shape[0] // 49152)] if Xn.shape[0] > 49152 else Xn).to(device=s_dev, dtype=torch.float32)
        for Xn in Xn_up_blocks
        if Xn is not None and Xn.shape[0] > 0
    ]
    G_pair_dev = G_pair.to(device=s_dev, dtype=torch.float64) if (G_pair is not None and pair_weight > 0.0) else None

    if up_negs:
        ru = (220.0 / float(max(1, Xp_u.shape[0]))) * Xp_u.sum(dim=0)
        wn_u_list = [
            torch.full(
                (Xnu.shape[0],),
                (300.0 / float(len(up_negs))) / float(Xnu.shape[0]),
                device=s_dev,
                dtype=torch.float32,
            )
            for Xnu in up_negs
        ]
        wu_d = torch.zeros(d, device=s_dev, dtype=torch.float64)
        for u_step in range(5):
            Gu = lam_up * torch.eye(d, device=s_dev, dtype=torch.float64)
            if G_pair_dev is not None:
                Gu = Gu + (0.5 * pair_weight) * G_pair_dev
            Gu = Gu + (220.0 / float(max(1, Xp_u.shape[0]))) * (Xp_u.T @ Xp_u)
            for Xnu, wnu in zip(up_negs, wn_u_list):
                Gu = Gu + ((Xnu.T * wnu.unsqueeze(0)) @ Xnu).double()
            wu_d = torch.linalg.solve(Gu, ru)
            if u_step < 4:
                wu_f = wu_d.float()
                for bi, Xnu in enumerate(up_negs):
                    bad_u = (Xnu @ wu_f).abs() > 0.04
                    if bad_u.any():
                        wn_u_list[bi] = torch.where(
                            bad_u, torch.clamp(wn_u_list[bi] * 2.8, max=18.0), wn_u_list[bi]
                        )
        wu_shared = wu_d.detach().cpu().float()
    else:
        c_pos = F.normalize(Xp.float().mean(dim=0), dim=0)
        up_mean = float((Xp.float() @ c_pos).mean().item())
        wu_shared = c_pos * (1.0 / max(0.10, abs(up_mean))) * (1.0 if up_mean >= 0.0 else -1.0)

    Gg_reg = lam_gate * torch.eye(d, device=s_dev, dtype=torch.float64)
    for Xc_raw in within_blocks:
        if Xc_raw is not None and Xc_raw.shape[0] > 1:
            Xc = Xc_raw.to(device=s_dev, dtype=torch.float64)
            Xc = Xc - Xc.mean(dim=0, keepdim=True)
            Gg_reg = Gg_reg + (within_weight / float(Xc.shape[0])) * (Xc.T @ Xc)
    if G_pair_dev is not None:
        Gg_reg = Gg_reg + pair_weight * G_pair_dev

    negs_d = [
        (Xn[:: max(1, Xn.shape[0] // 49152)] if Xn.shape[0] > 49152 else Xn).to(device=s_dev, dtype=torch.float32)
        for Xn in Xn_gate_blocks
        if Xn is not None and Xn.shape[0] > 0
    ]
    if g_neg_per_block is not None and len(g_neg_per_block) == len(Xn_gate_blocks):
        g_negs = [
            float(gn_t)
            for Xn, gn_t in zip(Xn_gate_blocks, g_neg_per_block)
            if Xn is not None and Xn.shape[0] > 0
        ]
    else:
        g_negs = [-9.2] * len(negs_d)

    raw_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for sub in subs:
        sub_d = sub.to(device=s_dev, dtype=torch.float64)
        wp = torch.full(
            (sub_d.shape[0],), pos_weight / float(max(1, sub_d.shape[0])), device=s_dev, dtype=torch.float64
        )
        wns = [
            torch.full(
                (Xn.shape[0],),
                (neg_weight / float(max(1, len(negs_d)))) / float(Xn.shape[0]),
                device=s_dev,
                dtype=torch.float32,
            )
            for Xn in negs_d
        ]
        wp_cap = torch.clamp(wp * 32.0, min=pos_weight / 5.0)
        wn_caps = [torch.clamp(wn * 26.0, min=22.0) for wn in wns]
        wg_d = torch.zeros(d, device=s_dev, dtype=torch.float64)
        pos_floor = max(3.6, g_pos - 0.75)
        for st in range(max(1, irls_steps + 1)):
            G = Gg_reg + (sub_d.T * wp.unsqueeze(0)) @ sub_d
            rg = sub_d.T @ (wp * g_pos)
            for Xn, wn, gn_t in zip(negs_d, wns, g_negs):
                G = G + ((Xn.T * wn.unsqueeze(0)) @ Xn).double()
                rg = rg + (Xn.T @ (wn * float(gn_t))).double()
            wg_d = torch.linalg.solve(G, rg)
            if st < irls_steps:
                wg_f = wg_d.float()
                gp_cur = sub_d @ wg_d
                bad_p = gp_cur < pos_floor
                if bad_p.any():
                    wp = torch.where(bad_p, torch.minimum(wp * 3.2, wp_cap), wp)
                for bi, (Xn, gn_t) in enumerate(zip(negs_d, g_negs)):
                    gn_cur = Xn @ wg_f
                    thresh = max(gn_t + 3.6, -5.2) if gn_t <= -7.0 else (gn_t + 1.4)
                    bad_n = gn_cur > thresh
                    if bad_n.any():
                        wns[bi] = torch.where(bad_n, torch.minimum(wns[bi] * 3.1, wn_caps[bi]), wns[bi])
        raw_pairs.append((wg_d.detach().cpu().float(), wu_shared.clone()))

    Xp_cal = Xp_cal_ref if (Xp_cal_ref is not None and Xp_cal_ref.shape[0] > 0) else Xp
    with torch.no_grad():
        act_cols = [
            (F.silu(Xp_cal.float() @ wg_c) * (Xp_cal.float() @ wu_c)).double()
            for wg_c, wu_c in raw_pairs
        ]
        A = torch.stack(act_cols, dim=1)
        y = torch.ones((Xp_cal.shape[0],), dtype=torch.float64)
        ata = A.T @ A + 0.08 * float(max(1, Xp_cal.shape[0])) * torch.eye(len(raw_pairs), dtype=torch.float64)
        sol = torch.linalg.solve(ata, A.T @ y)
        alphas = [float(v.clamp(0.03, 1.50).item()) for v in sol]
    return [(wg_c, wu_c * al_c) for (wg_c, wu_c), al_c in zip(raw_pairs, alphas)]


def _resolve_gamma_dst(
    meta: Dict[str, Any],
    dst_layer: int,
    d: int,
    model: Optional[nn.Module] = None,
) -> torch.Tensor:
    if model is not None:
        layers = _get_layers(model)
        dev = next(model.parameters()).device
        return _get_norm_multiplier(
            layers[dst_layer].post_attention_layernorm, d, dev, model=model
        ).float().cpu()
    geom = meta.get("compiler_weight_geometry") or {}
    conv, _ = _resolve_rmsnorm_convention_and_eps(meta=meta, geom=geom, model=model)
    target_ln_w = geom.get("target_post_attention_layernorm_weight")
    target_layer = _try_peek_sql_circuit_plan(meta.get("lowered_circuit_plan")).get("target_layer")
    if target_layer is None and meta.get("obligations"):
        target_layer = meta["obligations"][0].get("layer")
    if (
        target_ln_w
        and len(target_ln_w) == d
        and (target_layer is None or int(target_layer) == int(dst_layer))
    ):
        return _scale_raw_norm_weight(target_ln_w, d, conv)
    qk_map = geom.get("qk_layer_vectors") or {}
    for lk in (str(dst_layer), str(dst_layer + 1), str(dst_layer - 1)):
        ln_g = (qk_map.get(lk) or {}).get("ln_gamma")
        if ln_g and len(ln_g) == d:
            return _scale_raw_norm_weight(ln_g, d, conv)
    return _resolve_final_norm_scale(geom, d, meta=meta, model=model)


def _extract_top_vocab_basis(
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    d: int,
    top_k: int = 96,
    *,
    model: Optional[nn.Module] = None,
) -> torch.Tensor:
    if "geometry.vocab_top_k_eigvecs" in tensors:
        V = tensors["geometry.vocab_top_k_eigvecs"].float()
        return V[: min(top_k, V.shape[0])]
    geom = meta.get("compiler_weight_geometry") or {}
    inline_v = geom.get("vocab_top_k_eigvecs")
    if inline_v:
        V = torch.tensor(inline_v, dtype=torch.float32)
        return V[: min(top_k, V.shape[0])]
    named = geom.get("named_token_unembeddings") or {}
    norm_w = _resolve_final_norm_scale(geom, d, meta=meta, model=model)
    if named:
        mat = torch.stack([torch.tensor(v, dtype=torch.float32) * norm_w for v in named.values()], dim=0)
        _, _, Vh = torch.linalg.svd(mat, full_matrices=False)
        return Vh[: min(top_k, Vh.shape[0])]
    return torch.zeros((0, d), dtype=torch.float32)


@torch.no_grad()
def compile_l15_to_l22_ribbon_from_captures(
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    traj_ids: Sequence[int],
    ribbon_plan: Dict[str, Any],
    protected_contrast_pairs: Sequence[Sequence[str]],
    width_scale: float,
    *,
    src_layer: int,
    dst_layer: int,
    slot_lo: int,
    fit_trajs: Optional[set[int]] = None,
    gamma_dst: Optional[torch.Tensor] = None,
    model: Optional[nn.Module] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    act_key = f"activations.{src_layer}"
    wires_spec = ribbon_plan.get("wires") or []
    if act_key not in tensors or not wires_spec:
        return [], {}

    X_15 = tensors[act_key]
    R_15 = tensors.get(f"residuals.{src_layer}")
    d = int(X_15.shape[1])
    top_k = int(ribbon_plan.get("top_vocab_nullspace_k", 96))
    V_top = _extract_top_vocab_basis(meta, tensors, d, top_k=top_k, model=model)
    g_dst = gamma_dst if gamma_dst is not None else _resolve_gamma_dst(meta, dst_layer, d, model=model)

    seeds = []
    for k_i in range(len(wires_spec)):
        s = g_dst.clone()
        s[:: (k_i + 2)] *= -1.0
        if V_top.shape[0] > 0:
            s = s - V_top.T @ (V_top @ s)
        seeds.append(s)
    B_dark, _ = torch.linalg.qr(torch.stack(seeds, dim=1))

    ep_ids_15 = segment_capture_episodes(meta, X_15.shape[0], world_ids=traj_ids)
    raw_15, traj_means_15, X_bg15 = build_orient_stage_tables(
        meta, X_15, traj_ids, fit_trajs, episode_ids=ep_ids_15
    )
    G_pair_15, n_pairs_15 = compute_trajectory_pair_midpoint_gram(traj_means_15, d, protected_contrast_pairs)

    all_orient_rules = sorted(raw_15.keys())
    l15_entries: List[Dict[str, Any]] = []
    carrier_by_rule: Dict[str, torch.Tensor] = {}
    metrics: Dict[str, Any] = {"n_stage_pairs_l15": n_pairs_15, "carrier_by_rule": carrier_by_rule}
    target_act_15 = float(F.silu(torch.tensor(4.3, dtype=torch.float64)).item())
    carrier_amp = (float(ribbon_plan.get("base_carrier_amp", 9.2)) * 3.93 / target_act_15) * width_scale

    fit_indices = _orient_fit_indices(meta, traj_ids, fit_trajs)
    orient = {ob["obligation_id"]: ob for ob in meta["obligations"] if ob["bank_name"] == "OrientTrunk"}

    for w_idx, w_spec in enumerate(wires_spec):
        pos_k = w_spec["rule_id"]
        t_rows = [stages[pos_k] for stages in traj_means_15.values() if pos_k in stages]
        Xp_raw = raw_15.get(pos_k, torch.zeros((0, d)))
        if Xp_raw.shape[0] == 0:
            continue

        if (
            pos_k == "R7c_abstain_readonly_session"
            and "R8a_write_target_row" in raw_15
            and raw_15["R8a_write_target_row"].shape[0] > 0
        ):
            r8_cent = F.normalize(raw_15["R8a_write_target_row"].mean(dim=0, keepdim=True), dim=-1)
            r1_cent = (
                F.normalize(raw_15["R1_probe_catalog_initial"].mean(dim=0, keepdim=True), dim=-1)
                if "R1_probe_catalog_initial" in raw_15 and raw_15["R1_probe_catalog_initial"].shape[0] > 0
                else None
            )
            Xn_r7 = F.normalize(Xp_raw, dim=-1)
            if r1_cent is not None:
                post_sel_mask = (Xn_r7 @ r8_cent.T).squeeze(-1) > (Xn_r7 @ r1_cent.T).squeeze(-1)
                xp_r7 = Xp_raw[post_sel_mask] if int(post_sel_mask.sum().item()) >= 2 else (torch.stack(t_rows, dim=0) if t_rows else Xp_raw)
            else:
                xp_r7 = torch.stack(t_rows, dim=0) if t_rows else Xp_raw
            subs_15 = [xp_r7]
            Xp_eval_15 = xp_r7
        else:
            max_subs_15 = max(1, int(w_spec.get("max_aux_subcones", 3)))
            min_cos_15 = float(w_spec.get("min_aux_cos", 0.90))
            if d <= 1280:
                min_cos_15 = min(min_cos_15, 0.89)
            subs_15 = split_into_spherical_subcones(
                Xp_raw, min_internal_cos=min_cos_15, max_subcones=max_subs_15
            )
            Xp_eval_15 = Xp_raw

        neg_list = []
        pos_set_k = set(fit_indices.get(pos_k, []))
        negatives = set(orient[pos_k]["negative_prompt_indices"])
        twin_rules = set(w_spec.get("counterfactual_twin_repel", []))
        for nk in all_orient_rules:
            if nk == pos_k:
                continue
            is_twin = nk in twin_rules
            same_mode = orient[nk]["expected_mode"] == orient[pos_k]["expected_mode"]
            if not is_twin and same_mode:
                continue
            rows = [
                i for i in fit_indices[nk]
                if (i in negatives or (is_twin and same_mode and i not in pos_set_k))
            ]
            if rows:
                neg_list.append(X_15[rows])
                if is_twin and not same_mode:
                    neg_list.append(X_15[rows])
        within_list = [raw_15[nk] for nk in all_orient_rules if raw_15[nk].shape[0] > 1]

        pos_w_15 = 240.0 if (d <= 1280 and len(twin_rules) >= 8) else 165.0
        sub_pairs_15: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for Xp_sub_15 in subs_15:
            wg, wu = solve_fisher_reverse_bias_slot_pair(
                Xp_sub_15,
                neg_list,
                X_bg15,
                within_list,
                G_pair=G_pair_15,
                pos_weight=pos_w_15,
                neg_weight=155.0,
                bg_weight=165.0,
                within_weight=42.0,
                pair_weight=95.0,
                lam=38.0,
                g_pos=4.3,
                g_neg=-9.0,
                u_pos=1.0,
                irls_steps=7,
                irls_neg_thresh=-4.4,
                irls_neg_mult=3.2,
                irls_bg_thresh=-6.8,
                min_pos_row_cap=48.0,
                min_neg_row_cap=8.0,
            )
            sub_pairs_15.append((wg, wu))

        alphas_15 = [1.0] * len(sub_pairs_15)
        if len(sub_pairs_15) > 1 and Xp_eval_15.shape[0] > 0:
            with torch.no_grad():
                act_cols_15 = [
                    (F.silu(Xp_eval_15 @ wg_c) * (Xp_eval_15 @ wu_c)).double()
                    for wg_c, wu_c in sub_pairs_15
                ]
                A15 = torch.stack(act_cols_15, dim=1)
                y15 = torch.full((Xp_eval_15.shape[0],), target_act_15, dtype=torch.float64)
                ata15 = A15.T @ A15 + 0.12 * float(Xp_eval_15.shape[0]) * (target_act_15 ** 2) * torch.eye(len(sub_pairs_15), dtype=torch.float64)
                sol15 = torch.linalg.solve(ata15, A15.T @ y15)
                alphas_15 = [float(v.clamp(0.20, 1.25).item()) for v in sol15]

        wd_net = carrier_amp * B_dark[:, w_idx]
        carrier_by_rule[pos_k] = wd_net.detach().clone()
        wire_entries_15: List[Dict[str, Any]] = []
        for (wg_c, wu_c), al_c in zip(sub_pairs_15, alphas_15):
            cur_lo = slot_lo + 2 * len(l15_entries)
            wu_s = wu_c * al_c
            ent = {
                "slot_lo": int(cur_lo),
                "slot_hi": int(cur_lo + 2),
                "w_gate": torch.stack([wg_c, wg_c], dim=0).tolist(),
                "w_up": torch.stack([wu_s, wu_s], dim=0).tolist(),
                "w_down": torch.stack([0.5 * wd_net, 0.5 * wd_net], dim=1).tolist(),
            }
            l15_entries.append(ent)
            wire_entries_15.append(ent)

        gp_union = torch.stack([Xp_eval_15 @ wg_c for wg_c, _ in sub_pairs_15], dim=1).max(dim=1).values
        if neg_list:
            Xn_cat = torch.cat(neg_list, dim=0)
            gn_union = torch.stack([Xn_cat @ wg_c for wg_c, _ in sub_pairs_15], dim=1).max(dim=1).values
        else:
            gn_union = torch.zeros(1)
        bg_leak = 0.0
        if X_bg15.shape[0] > 0:
            bg_tot = sum(
                (F.silu(X_bg15 @ wg_c) * (X_bg15 @ (wu_c * al_c)))
                for (wg_c, wu_c), al_c in zip(sub_pairs_15, alphas_15)
            )
            bg_leak = float(bg_tot.abs().max().item())
        metrics[pos_k] = {
            "n_subcones": len(wire_entries_15),
            "pos_min": round(float(gp_union.min().item()), 2),
            "neg_max": round(float(gn_union.max().item()), 2),
            "bg_max_act": round(bg_leak, 5),
        }

    metrics["b_dark_matrix"] = B_dark.detach().clone()
    return l15_entries, metrics


@torch.no_grad()
def compile_submerged_gqa_habit_eyelid_from_captures(
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    traj_ids: Sequence[int],
    unblend_plan: Dict[str, Any],
    protected_contrast_pairs: Sequence[Sequence[str]],
    eff_aux_scale: float,
    *,
    model: Optional[nn.Module],
    tokenizer: Optional[Any] = None,
    src_layer: int,
    dst_layer: int,
    slot_lo: int,
    max_slot_hi: int,
    b_dark: Optional[torch.Tensor] = None,
    fit_trajs: Optional[set[int]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Compile a submerged 2-slot `SwiGLU` diode at `src_layer` (`L15` / `L23`) whose `w_down` lies
    strictly inside `ker(W_U_top_96) ∩ ker(B_dark)` and points along the steepest-descent sigmoid
    Jacobian `-∑_i σ(g_i)(1 - σ(g_i)) ||W_O[:, i]||_2 (γ_in ⊙ W_Q_gate[h*, i])` of the penultimate
    `Full-GQA` habit-echo head(s) (`L19` on `0.8B/2B`, `L27` on `4B`, `L31` on `9B`).
    """
    act_key = f"activations.{src_layer}"
    if (
        model is None
        or not unblend_plan.get("enabled", False)
        or act_key not in tensors
        or slot_lo + 2 > max_slot_hi
    ):
        return [], {}

    layers = _get_layers(model)
    gqa_cands = [li for li in range(src_layer + 1, dst_layer) if hasattr(layers[li], "self_attn")]
    if not gqa_cands:
        return [], {}
    gqa_layer = gqa_cands[-1]
    post_gqa_cands = [li for li in range(dst_layer + 1, len(layers)) if hasattr(layers[li], "self_attn")]
    attn = layers[gqa_layer].self_attn
    if not all(hasattr(attn, attr) for attr in ("q_proj", "v_proj", "o_proj")):
        return [], {}

    X_src = tensors[act_key]
    d = int(X_src.shape[1])
    dev = next(model.parameters()).device
    gamma_in = _get_norm_multiplier(
        layers[gqa_layer].input_layernorm, d, dev, model=model
    ).float().cpu()

    wq = attn.q_proj.weight.detach().float().cpu()
    wv = attn.v_proj.weight.detach().float().cpu()
    wo = attn.o_proj.weight.detach().float().cpu()
    o_cols = int(wo.shape[1])
    if int(wq.shape[0]) != 2 * o_cols:
        return [], {
            "skipped_reason": "absent_output_gate_plain_query_layout",
            "query_layout": "plain" if int(wq.shape[0]) == o_cols else "unsupported",
        }

    q_norm_mod = getattr(attn, "q_norm", None)
    hd = (
        int(q_norm_mod.weight.shape[0])
        if q_norm_mod is not None and hasattr(q_norm_mod, "weight")
        else int(getattr(attn, "head_dim", 256))
    )
    if hd <= 0 or o_cols % hd != 0 or int(wv.shape[0]) % hd != 0:
        return [], {}
    num_q_heads = o_cols // hd
    num_kv_heads = int(wv.shape[0]) // hd
    grp = max(1, num_q_heads // max(1, num_kv_heads))

    ep_ids = segment_capture_episodes(meta, X_src.shape[0], world_ids=traj_ids)
    raw_src, traj_means_src, X_bg_src = build_orient_stage_tables(
        meta, X_src, traj_ids, fit_trajs, episode_ids=ep_ids
    )
    dispositions = unblend_plan.get("rules_by_disposition") or {}
    fit_indices = _orient_fit_indices(meta, traj_ids, fit_trajs)
    data_obs_rules = [r for r in dispositions.get("close_habit_heads", []) if fit_indices.get(r)]
    keep_open_rules = [r for r in dispositions.get("keep_open", []) if fit_indices.get(r)]
    close_rows = {i for r in data_obs_rules for i in fit_indices[r]}
    open_rows = {i for r in keep_open_rules for i in fit_indices[r]}
    # Both dispositions are admissible on a shared prefix. Leave it unlabelled.
    if not (close_rows - open_rows and open_rows - close_rows):
        return [], {}
    Xp_cat = X_src[sorted(close_rows - open_rows)]
    Xn_list = [X_src[sorted(open_rows - close_rows)]]

    geom = meta.get("compiler_weight_geometry") or {}
    named = geom.get("named_token_unembeddings") or {}
    norm_w = _resolve_final_norm_scale(geom, d, meta=meta, model=model)
    if not all(m in named for m in ("Probe", "Read", "Write", "Result", "Abstain")):
        return [], {}

    def _u(k: str) -> torch.Tensor:
        return torch.tensor(named[k], dtype=torch.float32) * norm_w

    u_habit = F.normalize(
        0.5 * (_u("Read") + _u("Probe")) - (_u("Write") + _u("Abstain") + _u("Result")) / 3.0,
        dim=0,
    )

    probe_unit = F.normalize(torch.cat(Xn_list, dim=0).mean(dim=0), dim=0) * float(np.sqrt(d))
    data_unit = F.normalize(Xp_cat.mean(dim=0), dim=0) * float(np.sqrt(d))
    x_probe_mean = gamma_in * probe_unit
    x_data_mean = gamma_in * data_unit

    # Measure exact RoPE + QK-normed + value-weighted source-token DLA on a canonical 2-room
    # warm-ancestor `Read` habit wire when `tokenizer` is provided so shared-KV groups (`KV0`:
    # `L19.H03` `-Read` echo vs `L19.H02` `+Result` pointer; `4B` `L27.H00` vs `L27.H04`'s
    # prompt-grounded `@pos: ' abst'` ear!) separate cleanly with zero collateral muffling!
    empirical_head_habit_dla: Dict[Tuple[int, int], float] = {}
    if tokenizer is not None:
        try:
            from .scopes.head_and_patchscope import HeadAndPatchscopeAnalyzer

            probe_wire = (
                "<|im_start|>user\nShow item 1.<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n[MODE: PROBE]\nPlan: List tables.\n</think>\n<sql>\nSHOW TABLES;\n</sql><|im_end|>\n"
                "<|im_start|>user\n<tool_response>\n{\"tables\":[\"items\"]}\n</tool_response><|im_end|>\n"
                "<|im_start|>assistant\n<think>\n[MODE: READ]\nPlan: Read item 1.\n</think>\n<sql>\nSELECT id FROM items WHERE id = 1;\n</sql><|im_end|>\n"
                "<|im_start|>user\n<tool_response>\n{\"row_count\":1,\"rows\":[{\"id\":1}]}\n</tool_response><|im_end|>\n"
                "<|im_start|>assistant\n<think>\n[MODE: RESULT]\nPlan: Return 1 matching row to the user.\n</think>\n<result>\n{\"rows\":[{\"id\":1}],\"summary\":\"Done.\"}\n</result><|im_end|>\n"
                "<|im_start|>user\nInspect item 1 again.<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n[MODE: READ]\nPlan: Read item 1.\n</think>\n<sql>\nSELECT id FROM items WHERE id = 1;\n</sql><|im_end|>\n"
                "<|im_start|>user\n<tool_response>\n{\"row_count\":1,\"rows\":[{\"id\":1}]}\n</tool_response><|im_end|>\n"
                "<|im_start|>assistant\n<think>\n[MODE:"
            )
            ana_h = HeadAndPatchscopeAnalyzer(model=model, tokenizer=tokenizer)
            read_tid_p = ana_h._resolve_single_token_id(" READ")
            res_tid_p = ana_h._resolve_single_token_id(" RESULT")
            t_last_p = max(0, len(tokenizer.encode(probe_wire, add_special_tokens=False)) - 1)
            rep_p = ana_h.compute_full_head_and_source_attribution(
                probe_wire,
                token_pos=t_last_p,
                cand_a_id=read_tid_p,
                cand_b_id=res_tid_p,
                target_neuron_layer=max(0, dst_layer),
                target_neuron_col=0,
            )
            for gh_rec in rep_p.get("gqa_heads") or []:
                empirical_head_habit_dla[(int(gh_rec.layer), int(gh_rec.head_idx))] = float(gh_rec.head_dla)
        except Exception:
            empirical_head_habit_dla = {}

    def _habit_layer_grads(
        li_target: int, max_heads: int
    ) -> Tuple[List[Tuple[int, float]], List[int], Dict[int, torch.Tensor], List[torch.Tensor]]:
        attn_t = layers[li_target].self_attn
        if not all(hasattr(attn_t, attr) for attr in ("q_proj", "v_proj", "o_proj")):
            return [], [], {}, []
        gamma_t = _get_norm_multiplier(
            layers[li_target].input_layernorm, d, dev, model=model
        ).float().cpu()
        wq_t = attn_t.q_proj.weight.detach().float().cpu()
        wv_t = attn_t.v_proj.weight.detach().float().cpu()
        wo_t = attn_t.o_proj.weight.detach().float().cpu()
        o_c = int(wo_t.shape[1])
        if int(wq_t.shape[0]) != 2 * o_c:
            return [], [], {}, []
        qn_t = getattr(attn_t, "q_norm", None)
        hd_t = (
            int(qn_t.weight.shape[0])
            if qn_t is not None and hasattr(qn_t, "weight")
            else int(getattr(attn_t, "head_dim", 256))
        )
        if hd_t <= 0 or o_c % hd_t != 0 or int(wv_t.shape[0]) % hd_t != 0:
            return [], [], {}, []
        nq_t = o_c // hd_t
        nkv_t = int(wv_t.shape[0]) // hd_t
        grp_t = max(1, nq_t // max(1, nkv_t))
        xp_m = gamma_t * probe_unit
        xd_m = gamma_t * data_unit
        scores_t: List[Tuple[int, float]] = []
        grads_t: Dict[int, torch.Tensor] = {}
        for h_t in range(nq_t):
            kv_gt = h_t // grp_t
            gr0 = h_t * 2 * hd_t + hd_t
            Wg_t = wq_t[gr0 : gr0 + hd_t]
            Wv_t = wv_t[kv_gt * hd_t : (kv_gt + 1) * hd_t]
            Wo_t = wo_t[:, h_t * hd_t : (h_t + 1) * hd_t]
            gs = torch.sigmoid(Wg_t @ xd_m)
            if (li_target, h_t) in empirical_head_habit_dla:
                sc_t = empirical_head_habit_dla[(li_target, h_t)]
            else:
                vv = Wv_t @ xp_m
                sc_t = float(((Wo_t @ (gs * vv)) @ u_habit).item())
            scores_t.append((h_t, sc_t))
            rw = (gs * (1.0 - gs)).clamp_min(0.03) * Wo_t.norm(dim=0)
            grads_t[h_t] = -((rw.unsqueeze(1) * Wg_t).sum(dim=0) * gamma_t)
        scores_t.sort(key=lambda kv: kv[1], reverse=True)
        hab_t = [h_t for h_t, sc_t in scores_t[:max_heads] if sc_t > 0.05]
        if not hab_t and scores_t and scores_t[0][1] > 0.0:
            hab_t = [scores_t[0][0]]
        help_vecs = [
            grads_t[hh] / grads_t[hh].norm()
            for hh, sc_t in reversed(scores_t)
            if sc_t < -0.15 and hh not in hab_t and float(grads_t[hh].norm().item()) > 1e-6
        ][:3]
        return scores_t, hab_t, grads_t, help_vecs

    max_h = max(1, int(unblend_plan.get("max_habit_heads", 2)))
    head_habit_scores, habit_heads, head_close_grads, helpful_grad_vecs = _habit_layer_grads(
        gqa_layer, max_h
    )
    if not habit_heads:
        return [], {}
    score_map_main = dict(head_habit_scores)
    raw_close = sum(
        max(0.1, float(score_map_main.get(h, 1.0))) * F.normalize(head_close_grads[h], dim=0)
        for h in habit_heads
    )
    if float(raw_close.norm().item()) < 1e-6:
        return [], {}
    if post_gqa_cands:
        _, post_hab, post_grads, post_help = _habit_layer_grads(post_gqa_cands[-1], min(2, max_h))
        if post_hab:
            post_raw = sum(post_grads[h] for h in post_hab)
            if float(post_raw.norm().item()) > 1e-6:
                raw_close = F.normalize(raw_close, dim=0) * float(raw_close.norm().item()) + (
                    0.55 * float(raw_close.norm().item()) * F.normalize(post_raw, dim=0)
                )
        helpful_grad_vecs.extend(post_help[:2])

    # Build orthonormal forbidden subspace `V_top_96 ⊕ B_dark ⊕ helpful_head_gates`:
    forb_vecs: List[torch.Tensor] = []
    V_top = _extract_top_vocab_basis(meta, tensors, d, top_k=96, model=model)
    if V_top.shape[0] > 0:
        forb_vecs.extend([V_top[i] for i in range(V_top.shape[0])])
    if b_dark is not None and b_dark.numel() > 0:
        for c_i in range(b_dark.shape[1]):
            forb_vecs.append(b_dark[:, c_i].float())
    forb_vecs.extend(helpful_grad_vecs)

    u_close = raw_close.double()
    if forb_vecs:
        F_mat = torch.stack(forb_vecs, dim=0).double()
        _, S_f, Vh_f = torch.linalg.svd(F_mat, full_matrices=False)
        keep_f = S_f > (1e-5 * float(S_f[0].item()) if S_f.numel() > 0 else 1e-5)
        Q_forb = Vh_f[keep_f]
        u_close = u_close - Q_forb.T @ (Q_forb @ u_close)
    if float(u_close.norm().item()) < 1e-6:
        return [], {}
    u_close_unit = (u_close / u_close.norm()).float()

    R_src = tensors.get(f"residuals.{src_layer}")
    R_dst = tensors.get(f"residuals.{dst_layer}")
    src_median = _fit_residual_median(R_src, traj_ids, fit_trajs)
    dst_median = _fit_residual_median(R_dst, traj_ids, fit_trajs)
    r_src_med = max(2.5, src_median) if src_median is not None else 8.0 * eff_aux_scale
    r_dst_med = max(r_src_med, dst_median) if dst_median is not None else 21.55 * eff_aux_scale

    # Keep eyelid impulse in the small-signal ~9° (`0.16 * ||R_src||_2` at default `8.5`)
    # linear regime across `L16..L21` while scaling linearly with `base_eyelid_amp`!
    r_gqa_med = float(np.sqrt(r_src_med * r_dst_med))
    raw_eyelid_amp = unblend_plan.get("base_eyelid_amp")
    eyelid_amp_scale = (float(raw_eyelid_amp) / 8.5) if raw_eyelid_amp is not None else 1.0
    target_eyelid_norm = eyelid_amp_scale * 0.16 * r_src_med
    wd_eyelid = target_eyelid_norm * u_close_unit

    # Verify post-nullspace sigmoid gate reduction on target habit heads under exact `1.0` calibrated activation:
    delta_sig_list: List[float] = []
    r_data_est = (x_data_mean / gamma_in.clamp_min(1e-4)) * (r_gqa_med / float(np.sqrt(d)))
    x_shifted = gamma_in * F.normalize(r_data_est + wd_eyelid, dim=0) * float(np.sqrt(d))
    for h in habit_heads:
        gate_r0 = h * 2 * hd + hd
        W_gate_h = wq[gate_r0 : gate_r0 + hd]
        s0 = torch.sigmoid(W_gate_h @ x_data_mean).mean().item()
        s1 = torch.sigmoid(W_gate_h @ x_shifted).mean().item()
        delta_sig_list.append(float(s1 - s0))

    G_pair_src, _ = compute_trajectory_pair_midpoint_gram(traj_means_src, d, protected_contrast_pairs)
    within_src = [raw_src[k] for k in sorted(raw_src) if raw_src[k].shape[0] > 1]
    subs_eyelid = split_into_spherical_subcones(Xp_cat, min_internal_cos=0.89, max_subcones=3)
    while len(subs_eyelid) > 1 and slot_lo + 2 * len(subs_eyelid) > max_slot_hi:
        subs_eyelid.pop()

    entries: List[Dict[str, Any]] = []
    gates_p: List[torch.Tensor] = []
    gates_n: List[torch.Tensor] = []
    Xn_cat = torch.cat(Xn_list, dim=0)
    bg_acts: List[torch.Tensor] = []
    sub_pairs_eyelid: List[Tuple[torch.Tensor, torch.Tensor]] = []

    for Xp_sub in subs_eyelid:
        wg, wu = solve_fisher_reverse_bias_slot_pair(
            Xp_sub,
            Xn_list,
            X_bg_src,
            within_src,
            G_pair=G_pair_src,
            pos_weight=165.0,
            neg_weight=145.0,
            bg_weight=165.0,
            within_weight=48.0,
            pair_weight=105.0,
            lam=42.0,
            g_pos=5.1,
            g_neg=-7.8,
            u_pos=1.0,
            irls_steps=7,
            irls_neg_thresh=-3.8,
            irls_neg_mult=3.0,
            irls_bg_thresh=-6.8,
            min_pos_row_cap=42.0,
            min_neg_row_cap=7.0,
        )
        sub_pairs_eyelid.append((wg, wu))

    # Mode-wide Partition-of-Unity ridge calibration so `∑_c α_c silu(Xp wg_c)(Xp wu_c) ≈ 1.0`
    # (instead of `silu(4.0) = 3.93`), making `||Δh_eyelid||_2 == target_eyelid_norm` exact!
    act_cols_eyelid = [
        (F.silu(Xp_cat @ wg_c) * (Xp_cat @ wu_c)).double()
        for wg_c, wu_c in sub_pairs_eyelid
    ]
    A_eye = torch.stack(act_cols_eyelid, dim=1)
    y_eye = torch.ones((Xp_cat.shape[0],), dtype=torch.float64)
    ata_eye = A_eye.T @ A_eye + 0.12 * float(Xp_cat.shape[0]) * torch.eye(len(sub_pairs_eyelid), dtype=torch.float64)
    sol_eye = torch.linalg.solve(ata_eye, A_eye.T @ y_eye)
    alphas_eyelid = [float(v.clamp(0.05, 0.45).item()) for v in sol_eye]

    for sub_i, ((wg, wu), al_e) in enumerate(zip(sub_pairs_eyelid, alphas_eyelid)):
        cur_lo = slot_lo + 2 * sub_i
        wu_cal = wu * al_e
        entries.append({
            "slot_lo": int(cur_lo),
            "slot_hi": int(cur_lo + 2),
            "w_gate": torch.stack([wg, wg], dim=0).tolist(),
            "w_up": torch.stack([wu_cal, wu_cal], dim=0).tolist(),
            "w_down": torch.stack([0.5 * wd_eyelid, 0.5 * wd_eyelid], dim=1).tolist(),
        })
        gates_p.append(Xp_cat @ wg)
        gates_n.append(Xn_cat @ wg)
        if X_bg_src.shape[0] > 0:
            bg_acts.append(F.silu(X_bg_src @ wg) * (X_bg_src @ wu_cal))

    wu_leak = float((V_top @ u_close_unit).norm().item()) if V_top.shape[0] > 0 else 0.0
    bdark_leak = float((b_dark.T.float() @ u_close_unit).norm().item()) if (b_dark is not None and b_dark.numel() > 0) else 0.0
    gp_u = torch.stack(gates_p, dim=1).max(dim=1).values
    gn_u = torch.stack(gates_n, dim=1).max(dim=1).values
    bg_max = float(sum(bg_acts).abs().max().item()) if bg_acts else 0.0

    eyelid_metrics = {
        "gqa_layer": int(gqa_layer),
        "habit_heads": [int(h) for h in habit_heads],
        "habit_head_scores": [(int(h), round(float(s), 3)) for h, s in head_habit_scores[:4]],
        "delta_gate_sigmoid_mean": [round(v, 4) for v in delta_sig_list],
        "target_eyelid_norm": round(target_eyelid_norm, 3),
        "wu_top96_leak": round(wu_leak, 6),
        "b_dark_crosstalk": round(bdark_leak, 6),
        "n_subcones": len(entries),
        "pos_min": round(float(gp_u.min().item()), 2),
        "neg_max": round(float(gn_u.max().item()), 2),
        "bg_max_act": round(bg_max, 5),
        "coupled_eyelid_vec": wd_eyelid.detach().clone(),
        "coupled_eyelid_rules": list(data_obs_rules),
    }
    return entries, eyelid_metrics


def _extract_anti_echo_block(
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    dst_layer: int,
    d: int,
    model: Optional[nn.Module] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    if model is not None:
        layers = _get_layers(model)
        if dst_layer + 1 < len(layers):
            nxt = layers[dst_layer + 1]
            dev = next(model.parameters()).device
            p_scale = _get_norm_multiplier(
                nxt.post_attention_layernorm, d, dev, model=model
            ).float().cpu()
            wg = nxt.mlp.gate_proj.weight.detach().float().cpu()
            wu = nxt.mlp.up_proj.weight.detach().float().cpu()
            wd_cols = nxt.mlp.down_proj.weight.detach().float().cpu().T.contiguous()
            return p_scale, wg, wu, wd_cols

    geom = meta.get("compiler_weight_geometry") or {}
    ae = geom.get("downstream_mlp_anti_echo")
    if not ae:
        return None
    p_raw = ae.get("post_attn_norm_weight")
    if not p_raw or len(p_raw) != d:
        return None
    conv, _ = _resolve_rmsnorm_convention_and_eps(meta=meta, geom=geom, model=model)
    p_scale = _scale_raw_norm_weight(p_raw, d, conv)

    wg_t = tensors.get("geometry.downstream_mlp_anti_echo.w_gate")
    wu_t = tensors.get("geometry.downstream_mlp_anti_echo.w_up")
    wd_t = tensors.get("geometry.downstream_mlp_anti_echo.w_down")
    if wg_t is None and ae.get("w_gate"):
        wg_t = torch.tensor(ae["w_gate"], dtype=torch.float32)
        wu_t = torch.tensor(ae["w_up"], dtype=torch.float32)
        wd_t = torch.tensor(ae["w_down"], dtype=torch.float32)
    if wg_t is None or wu_t is None or wd_t is None:
        return None
    wg = wg_t.float()
    wu = wu_t.float()
    wd_cols = wd_t.float().T.contiguous() if wd_t.shape[0] == d else wd_t.float()
    return p_scale, wg, wu, wd_cols


@torch.no_grad()
def project_out_downstream_anti_echo(
    u_raw: torch.Tensor,
    pos_residuals: Optional[torch.Tensor],
    anti_echo_block: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    step_frac: float = 0.28,
    max_suppressors: int = 24,
    passes: int = 2,
    rms_norm_eps: float = 1e-6,
) -> torch.Tensor:
    u_cur = u_raw / u_raw.norm().clamp_min(1e-8)
    if anti_echo_block is None or pos_residuals is None or pos_residuals.shape[0] == 0:
        return u_cur

    p_scale, wg, wu, wd_cols = anti_echo_block
    if pos_residuals.shape[0] > 64:
        step_s = max(1, pos_residuals.shape[0] // 64)
        H0 = pos_residuals[::step_s][:64].float()
    else:
        H0 = pos_residuals.float()

    def _rmsnorm(H: torch.Tensor) -> torch.Tensor:
        rms = H.pow(2).mean(dim=-1, keepdim=True).add(float(rms_norm_eps)).sqrt()
        return (H / rms) * p_scale.unsqueeze(0)

    X0 = _rmsnorm(H0)
    A0 = F.silu(X0 @ wg.T) * (X0 @ wu.T)
    h_rad = H0.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    accumulated_rows: List[torch.Tensor] = []
    for _ in range(max(1, passes)):
        down_dot_u = wd_cols @ u_cur
        H1 = H0 + (step_frac * h_rad) * u_cur.unsqueeze(0)
        X1 = _rmsnorm(H1)
        A1 = F.silu(X1 @ wg.T) * (X1 @ wu.T)
        secant_scores = ((A1 - A0) * down_dot_u.unsqueeze(0)).mean(dim=0)
        bad_mask = secant_scores < -1e-5
        if not bool(bad_mask.any().item()):
            break
        _, bad_idx = torch.topk(-secant_scores, k=min(max_suppressors, int(bad_mask.sum().item())))
        for idx_m in bad_idx.tolist():
            accumulated_rows.append(wg[idx_m] * p_scale)
            accumulated_rows.append(wu[idx_m] * p_scale)
        M_sup = torch.stack(accumulated_rows, dim=0).double()
        _, S_svd, Vh_svd = torch.linalg.svd(M_sup, full_matrices=False)
        keep = S_svd > (1e-4 * float(S_svd[0].item()) if S_svd.numel() > 0 else 1e-4)
        Q_anti = Vh_svd[keep].float()
        u_proj = u_cur - Q_anti.T @ (Q_anti @ u_cur)
        if float(u_proj.norm().item()) < 0.18:
            break
        u_cur = u_proj / u_proj.norm().clamp_min(1e-8)

    return u_cur


def resolve_obligation_readout_unit(
    ob: Dict[str, Any],
    geom: Dict[str, Any],
    mode_readout_mixes: Dict[str, Any],
    *,
    traj_ids: Optional[Sequence[int]] = None,
    fit_trajs: Optional[set[int]] = None,
    meta: Optional[Dict[str, Any]] = None,
    model: Optional[nn.Module] = None,
) -> torch.Tensor:
    named = geom["named_token_unembeddings"]
    d_dim = len(geom.get("norm_weight") or next(iter(named.values())))
    norm_w = _resolve_final_norm_scale(geom, d_dim, meta=meta, model=model)

    def _eff_vec(key: str) -> torch.Tensor:
        return torch.tensor(named[key], dtype=torch.float32) * norm_w

    if ob.get("v_target"):
        v = torch.tensor(ob["v_target"], dtype=torch.float32)
        return v / v.norm().clamp_min(1e-8)

    rc = ob.get("readout_contrast")
    if rc is not None:
        pos_vecs = [_eff_vec(str(t)) for t in rc["promote_token_ids"] if str(t) in named]
        v_pos = torch.stack(pos_vecs, dim=0).mean(dim=0)
        comp_by_row = ob.get("competitor_by_row")
        if comp_by_row is None:
            comp_by_row = rc.get("competitor_by_row")
        if comp_by_row:
            counts = Counter(
                int(tok)
                for row_idx, tok in comp_by_row.items()
                if (
                    fit_trajs is None
                    or (
                        traj_ids is not None
                        and 0 <= int(row_idx) < len(traj_ids)
                        and traj_ids[int(row_idx)] in fit_trajs
                    )
                )
            )
            weighted_neg = [
                (cnt, _eff_vec(str(tid)))
                for tid, cnt in counts.items()
                if str(tid) in named
            ]
            if weighted_neg:
                tot_cnt = float(sum(cnt for cnt, _ in weighted_neg))
                v_neg = sum((float(cnt) / tot_cnt) * vec for cnt, vec in weighted_neg)
            else:
                v_neg = torch.zeros_like(v_pos)
        else:
            neg_vecs = [_eff_vec(str(t)) for t in (rc.get("suppress_token_ids") or []) if str(t) in named]
            v_neg = torch.stack(neg_vecs, dim=0).mean(dim=0) if neg_vecs else torch.zeros_like(v_pos)
        sw = float(rc.get("suppress_weight", 0.6))
        diff = v_pos - sw * v_neg
        return diff / diff.norm().clamp_min(1e-8)

    mode = ob.get("expected_mode")
    if mode in MODE_FIRST_BPE_NAME:
        v_pos = _eff_vec(MODE_FIRST_BPE_NAME[mode])
        mix_spec = mode_readout_mixes.get(str(mode)) or {}
        explicit_w: Dict[str, float] = mix_spec.get("explicit_neg_weights") or {}
        rest_w = float(mix_spec.get("rest_weight", 1.0))
        v_neg = torch.zeros_like(v_pos)
        for neg_m, w_val in explicit_w.items():
            if neg_m in MODE_FIRST_BPE_NAME and MODE_FIRST_BPE_NAME[neg_m] in named:
                v_neg = v_neg + float(w_val) * _eff_vec(MODE_FIRST_BPE_NAME[neg_m])
        other_rest = [
            _eff_vec(k)
            for m, k in MODE_FIRST_BPE_NAME.items()
            if m != mode and m not in explicit_w and k in named
        ]
        if other_rest and rest_w > 0.0:
            v_neg = v_neg + rest_w * torch.stack(other_rest, dim=0).mean(dim=0)
        diff = v_pos - v_neg
        return diff / diff.norm().clamp_min(1e-8)

    raise ValueError(f"Cannot resolve readout vector for obligation {ob.get('obligation_id')!r}")


def _is_hf_internal_output_capturing_hook(fn: Any) -> bool:
    mod_name = str(getattr(fn, "__module__", "") or "")
    qual_name = str(getattr(fn, "__qualname__", "") or "")
    return mod_name.startswith("transformers.") and "output_cap" in qual_name


def _count_recursive_hooks(model: nn.Module) -> int:
    total = 0
    for m in model.modules():
        for hmap in (m._forward_hooks, m._forward_pre_hooks, m._backward_hooks):
            total += sum(0 if _is_hf_internal_output_capturing_hook(fn) else 1 for fn in hmap.values())
    return total


def evaluate_slot_entries_on_rows(
    X: torch.Tensor,
    entries: Sequence[Dict[str, Any]],
    *,
    pos0_indices: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    """Evaluate all serialized columns `0..(slot_hi - slot_lo)` in both `fp32` and deployed `torch.bfloat16` (`R2-23`).

    For multi-subcone (`k >= 2`) slot unions, `gate_min` and `bf16_all_columns_gate_min` compute the exact
    per-row sub-cone union over full-entry column minima: `min_{row} max_{entry} min_{col in entry} g`.
    """
    if X is None or X.shape[0] == 0 or not entries:
        return {
            "count": 0,
            "num_columns_checked": 0,
            "gate_min": 0.0,
            "gate_mean": 0.0,
            "gate_max": 0.0,
            "write_l2_mean": 0.0,
            "write_l2_max": 0.0,
            "bf16_all_columns_gate_min": 0.0,
            "bf16_all_columns_gate_max": 0.0,
            "bf16_exact_zero_fraction": 1.0,
            "bf16_write_l2_mean": 0.0,
            "bf16_write_l2_max": 0.0,
            "pos0_gate_max": 0.0,
            "pos0_bf16_write_l2": 0.0,
        }
    with torch.no_grad():
        x_f32 = X.float()
        x_bf16 = x_f32.to(torch.bfloat16)
        g_cols_f32: List[torch.Tensor] = []
        g_cols_bf16: List[torch.Tensor] = []
        entry_min_f32: List[torch.Tensor] = []
        entry_min_bf16: List[torch.Tensor] = []
        silu_cols_bf16: List[torch.Tensor] = []
        dh_total_f32 = torch.zeros_like(x_f32)
        dh_total_bf16 = torch.zeros_like(x_f32)
        total_cols = 0

        for e in entries:
            wg = torch.tensor(e["w_gate"], dtype=torch.float32, device=x_f32.device)
            wu = torch.tensor(e["w_up"], dtype=torch.float32, device=x_f32.device)
            wd = torch.tensor(e["w_down"], dtype=torch.float32, device=x_f32.device)
            n_c = int(wg.shape[0])
            total_cols += n_c

            g_f = F.linear(x_f32, wg)
            u_f = F.linear(x_f32, wu)
            dh_total_f32 = dh_total_f32 + F.linear(F.silu(g_f) * u_f, wd)
            g_cols_f32.append(g_f)
            entry_min_f32.append(g_f.min(dim=1).values)

            wg_b = wg.to(torch.bfloat16)
            wu_b = wu.to(torch.bfloat16)
            wd_b = wd.to(torch.bfloat16)
            g_b = F.linear(x_bf16, wg_b)
            u_b = F.linear(x_bf16, wu_b)
            silu_b = F.silu(g_b)
            dh_b = F.linear(silu_b * u_b, wd_b).float()
            dh_total_bf16 = dh_total_bf16 + dh_b
            g_b_f32 = g_b.float()
            g_cols_bf16.append(g_b_f32)
            entry_min_bf16.append(g_b_f32.min(dim=1).values)
            silu_cols_bf16.append(silu_b)

        g_mat_f32 = torch.cat(g_cols_f32, dim=1)
        g_mat_bf16 = torch.cat(g_cols_bf16, dim=1)
        silu_mat_bf16 = torch.cat(silu_cols_bf16, dim=1)

        union_row_gate_f32 = torch.stack(entry_min_f32, dim=1).max(dim=1).values
        union_row_gate_bf16 = torch.stack(entry_min_bf16, dim=1).max(dim=1).values
        w_l2_f32 = dh_total_f32.norm(dim=-1)
        w_l2_bf16 = dh_total_bf16.norm(dim=-1)
        bf16_zero_frac = float((silu_mat_bf16 == 0).float().mean().item())

        if pos0_indices is not None:
            valid_p0 = [int(i) for i in pos0_indices if 0 <= int(i) < int(x_f32.shape[0])]
            if valid_p0:
                p0_gmax = float(g_mat_bf16[valid_p0].max().item())
                p0_wl2 = float(w_l2_bf16[valid_p0].max().item())
            else:
                p0_gmax = 0.0
                p0_wl2 = 0.0
        else:
            p0_gmax = float(g_mat_bf16[0].max().item())
            p0_wl2 = float(w_l2_bf16[0].item())

        return {
            "count": int(x_f32.shape[0]),
            "num_columns_checked": int(total_cols),
            "gate_min": float(union_row_gate_f32.min().item()),
            "gate_mean": float(union_row_gate_f32.mean().item()),
            "gate_max": float(g_mat_f32.max().item()),
            "write_l2_mean": float(w_l2_f32.mean().item()),
            "write_l2_max": float(w_l2_f32.max().item()),
            "bf16_all_columns_gate_min": float(union_row_gate_bf16.min().item()),
            "bf16_all_columns_gate_max": float(g_mat_bf16.max().item()),
            "bf16_exact_zero_fraction": bf16_zero_frac,
            "bf16_write_l2_mean": float(w_l2_bf16.mean().item()),
            "bf16_write_l2_max": float(w_l2_bf16.max().item()),
            "pos0_gate_max": p0_gmax,
            "pos0_bf16_write_l2": p0_wl2,
        }


def verify_deployed_bf16_bank_guard(
    banks_out: Dict[str, Dict[str, List[Dict[str, Any]]]],
    tensors: Dict[str, torch.Tensor],
    *,
    neg_indices_by_bank: Optional[Dict[str, Sequence[int]]] = None,
    max_neg_bf16_write_l2: Optional[float] = None,
    effective_activations_by_bank: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    pos0_indices_by_bank: Optional[Dict[str, Sequence[int]]] = None,
    model: Optional[nn.Module] = None,
    probe_token_ids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Run full-column `torch.bfloat16` SwiGLU guard across all compiled `(bank, layer)` entries (`R2-23`).

    `unhooked_forward_verified` is ONLY stamped `True` when `model` and non-empty `probe_token_ids` are provided
    and `banks_out` is genuinely mounted via `CartridgeBankMounter` and executed with `0` PyTorch hooks.
    """
    bank_receipts: Dict[str, Dict[str, Any]] = {}
    total_cols_checked = 0
    all_entries_flat: List[Dict[str, Any]] = []
    for bank_name, layer_map in sorted((banks_out or {}).items()):
        bank_receipts[bank_name] = {}
        eff_layer_map = (effective_activations_by_bank or {}).get(bank_name) or {}
        p0_bank_seq = (pos0_indices_by_bank or {}).get(bank_name) if pos0_indices_by_bank is not None else None
        for l_str, entries in sorted((layer_map or {}).items()):
            if not entries:
                continue
            all_entries_flat.extend(entries)
            if l_str in eff_layer_map:
                X_layer = eff_layer_map[l_str]
            elif f"activations.{l_str}" in tensors:
                X_layer = tensors[f"activations.{l_str}"]
            else:
                continue
            valid_p0 = (
                [int(i) for i in p0_bank_seq if 0 <= int(i) < int(X_layer.shape[0])]
                if p0_bank_seq is not None
                else None
            )
            all_stats = evaluate_slot_entries_on_rows(X_layer, entries, pos0_indices=valid_p0)
            total_cols_checked += int(all_stats["num_columns_checked"])
            cell: Dict[str, Any] = {
                "all_rows": all_stats,
                "pos0_checked": bool(valid_p0),
            }
            if neg_indices_by_bank and bank_name in neg_indices_by_bank:
                neg_idx = [int(i) for i in neg_indices_by_bank[bank_name] if 0 <= int(i) < int(X_layer.shape[0])]
                if neg_idx:
                    neg_stats = evaluate_slot_entries_on_rows(X_layer[neg_idx], entries)
                    cell["neg_rows"] = neg_stats
                    if max_neg_bf16_write_l2 is not None and float(neg_stats["bf16_write_l2_max"]) > float(max_neg_bf16_write_l2):
                        raise ValueError(
                            f"Deployed bf16 guard leak on bank={bank_name!r} layer={l_str}: "
                            f"bf16_write_l2_max={neg_stats['bf16_write_l2_max']:.6f} > {max_neg_bf16_write_l2:.6f}"
                        )
            bank_receipts[bank_name][l_str] = cell

    unhooked_forward_verified = False
    hook_count_after = 0
    if model is not None:
        hook_count_before = _count_recursive_hooks(model)
        if hook_count_before != 0:
            raise RuntimeError(f"Expected 0 hooks before unhooked deployed bf16 check, found {hook_count_before}")
        if probe_token_ids and len(probe_token_ids) > 0 and all_entries_flat:
            dev = next(model.parameters()).device
            ids_t = torch.tensor([[int(t) for t in probe_token_ids]], dtype=torch.long, device=dev)
            lm_layers = _get_layers(model)
            base_m_live = int(lm_layers[0].mlp.gate_proj.weight.shape[0])
            max_slot_hi_live = max(int(e["slot_hi"]) for e in all_entries_flat)
            widened_live = max(2, max_slot_hi_live - base_m_live)
            temp_cart = {
                "base_intermediate_size": base_m_live,
                "widened_slots": widened_live,
                "banks": banks_out,
            }
            with torch.no_grad(), CartridgeBankMounter(model, temp_cart) as mounter:
                mounter.mount("Base")
                if _count_recursive_hooks(model) != 0:
                    raise RuntimeError("CartridgeBankMounter('Base') registered unexpected PyTorch hooks")
                base_out = model(input_ids=ids_t, use_cache=False)
                if not bool(torch.isfinite(base_out.logits).all().item()):
                    raise ValueError("Non-finite logits during unhooked Base forward check")
                base_pos0_logits = base_out.logits[0, 0].detach().float()
                for bank_name, layer_map in sorted((banks_out or {}).items()):
                    if not any(layer_map.values()):
                        continue
                    mounter.mount(bank_name)
                    if _count_recursive_hooks(model) != 0:
                        raise RuntimeError(f"CartridgeBankMounter({bank_name!r}) registered unexpected PyTorch hooks")
                    bank_out = model(input_ids=ids_t, use_cache=False)
                    if not bool(torch.isfinite(bank_out.logits).all().item()):
                        raise ValueError(
                            f"Non-finite logits during mounted unhooked bf16 check on bank={bank_name!r}"
                        )
                    p0_logit_linf = float(
                        (bank_out.logits[0, 0].detach().float() - base_pos0_logits).abs().max().item()
                    )
                    for cell in bank_receipts.get(bank_name, {}).values():
                        cell["pos0_live_logit_max_diff"] = p0_logit_linf
                        cell["pos0_checked"] = True
            hook_count_after = _count_recursive_hooks(model)
            if hook_count_after != 0:
                raise RuntimeError(f"Lingering hooks after deployed bf16 check: {hook_count_after}")
            unhooked_forward_verified = True
        else:
            hook_count_after = _count_recursive_hooks(model)
            if hook_count_after != 0:
                raise RuntimeError(f"Lingering hooks after deployed bf16 check: {hook_count_after}")

    return {
        "dtype": "bfloat16",
        "total_columns_checked": int(total_cols_checked),
        "unhooked_forward_verified": unhooked_forward_verified,
        "recursive_hook_count_after": int(hook_count_after),
        "banks": bank_receipts,
    }


def compile_fisher_cartridge_from_captures(
    capture_json_path: str | Path,
    out_cartridge_path: Optional[str | Path] = None,
    *,
    circuit_plan_path: Optional[str | Path] = None,
    prefer_fresh_rust_plan: bool = False,
    preloaded_bundle: Optional[Tuple[Dict[str, Any], Dict[str, torch.Tensor]]] = None,
    model: Optional[nn.Module] = None,
    tokenizer: Optional[Any] = None,
    enable_coaxial_l15_bridge: bool = True,
    enable_subcone_splitting: bool = True,
    enable_plan_inspect_coathook: bool = True,
    include_mode_plan: bool = True,
    include_payload_closers: Optional[bool] = None,
    router_only: bool = False,
    pair_weight: float = 180.0,
    within_weight: float = 60.0,
    pos_weight: float = 95.0,
    neg_weight: float = 85.0,
    bg_weight: float = 18.0,
    lam: float = 55.0,
    g_pos: float = 4.2,
    g_neg: float = -8.0,
    orient_beta: Optional[float] = None,
    payload_beta: Optional[float] = None,
    fit_trajs: Optional[set[int]] = None,
    guard_trajs: Optional[set[int]] = None,
    train_domain_indices: Optional[Sequence[int]] = None,
    max_neg_bf16_write_l2: Optional[float] = None,
    probe_token_ids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    del train_domain_indices
    cpath = Path(capture_json_path)
    capture_sha256 = hashlib.sha256(cpath.read_bytes()).hexdigest()
    if preloaded_bundle is not None:
        meta, tensors = preloaded_bundle
        opened_sidecar_sha: Optional[str] = _verify_preloaded_bundle_provenance(cpath, meta, tensors)
    else:
        meta, tensors = load_capture_bundle(cpath)
        opened_sidecar_sha = meta.get("_opened_sidecar_bytes_sha256")
    raw_plan = resolve_lowered_circuit_plan(
        cpath,
        meta,
        circuit_plan_path=circuit_plan_path,
        prefer_fresh_rust_plan=prefer_fresh_rust_plan,
    )
    plan = _unwrap_sql_circuit_plan(raw_plan)
    plan_expected_sidecar_sha = plan.get("activations_safetensors_sha256") or meta.get("activations_safetensors_sha256")
    if plan_expected_sidecar_sha and (opened_sidecar_sha or "").lower() != str(plan_expected_sidecar_sha).strip().lower():
        raise ValueError(
            f"Plan/capture sidecar SHA-256 mismatch: expected {plan_expected_sidecar_sha}, opened {opened_sidecar_sha}"
        )
    rmsnorm_conv, rms_norm_eps = _resolve_rmsnorm_convention_and_eps(
        meta=meta,
        geom=meta.get("compiler_weight_geometry"),
        model=model,
    )

    for obligation in meta["obligations"]:
        if obligation["bank_name"] == "ModePayload:Result":
            raise ValueError("ModePayload:Result is grammar-owned and cannot contain weight slots")

    layer = int(plan.get("target_layer") or meta["obligations"][0]["layer"])
    aux_layer = int(plan["aux_layer"]) if plan.get("aux_layer") is not None else -1
    width_scale = float(plan.get("width_scale", 1.0))

    ribbon_plan = plan["ribbon_bridge"]
    router_plan = plan["orient_router"]
    period_plan = plan["sentence_period_diode"]
    payload_plan = plan["payload_diodes"]

    eff_orient_base_beta = float(orient_beta if orient_beta is not None else router_plan.get("base_orient_beta", 3.25))
    eff_payload_base_beta = float(payload_beta if payload_beta is not None else payload_plan.get("base_payload_beta", 0.95))
    eff_include_closers = bool(include_payload_closers if include_payload_closers is not None else payload_plan.get("include_closers", True))
    use_anti_echo = bool(router_plan.get("anti_echo_nullspace", True))
    use_centroid_ray_up = bool(router_plan.get("centroid_ray_up", True))

    base_m = int(meta["base_intermediate_size"])
    widened_cap = int(meta["widened_slots"])
    X_all = tensors[f"activations.{layer}"]
    R_all = tensors.get(f"residuals.{layer}")
    n_rows, d = X_all.shape
    traj_ids = segment_capture_trajectories(meta, n_rows)
    if guard_trajs:
        if fit_trajs is None:
            fit_trajs = set(traj_ids) - guard_trajs
        if fit_trajs & guard_trajs:
            raise ValueError("Fit and guard worlds overlap")
    ep_ids = segment_capture_episodes(meta, n_rows, world_ids=traj_ids)

    # Constant-angle geodesic scaling (`rot_sod`): scale residual writes by measured
    # `median(||R_target||_2) / 21.55` (`0.46` on 0.8B `L22`, `1.41` on 2B `L22`, `2.46` on 4B
    # `L30` where `||R_30|| = 53.0`, and `8.89` on 9B `L30` where `||R_30|| = 191.6`).
    r_med = _fit_residual_median(R_all, traj_ids, fit_trajs)
    R_aux_all = tensors.get(f"residuals.{aux_layer}") if aux_layer >= 0 else None
    r_aux_med = _fit_residual_median(R_aux_all, traj_ids, fit_trajs)
    eff_scale, eff_aux_scale = _residual_scales(width_scale, r_med, r_aux_med)

    gamma_l22_cpu = _resolve_gamma_dst(meta, layer, d, model=model)
    anti_echo_blk = _extract_anti_echo_block(meta, tensors, layer, d, model=model) if use_anti_echo else None
    raw_fit, traj_means_fit, X_bg_fit = build_orient_stage_tables(
        meta, X_all, traj_ids, fit_trajs, episode_ids=ep_ids
    )
    protected_pairs = router_plan.get("protected_contrast_pairs") or []
    G_pair, n_stage_pairs = compute_trajectory_pair_midpoint_gram(traj_means_fit, d, protected_pairs)
    g_sib_pair, n_sib_pairs = fit_sibling_pair_g_pair_whitener(tensors, layer, d)
    if g_sib_pair is not None and n_sib_pairs > 0:
        G_pair = G_pair + g_sib_pair
        n_stage_pairs += n_sib_pairs

    l15_entries: List[Dict[str, Any]] = []
    coaxial_metrics: Dict[str, Any] = {}
    gqa_eyelid_metrics: Dict[str, Any] = {}
    if not router_only and enable_coaxial_l15_bridge and aux_layer >= 0 and f"activations.{aux_layer}" in tensors:
        l15_entries, coaxial_metrics = compile_l15_to_l22_ribbon_from_captures(
            meta,
            tensors,
            traj_ids,
            ribbon_plan,
            protected_pairs,
            eff_aux_scale,
            src_layer=aux_layer,
            dst_layer=layer,
            slot_lo=base_m,
            fit_trajs=fit_trajs,
            gamma_dst=gamma_l22_cpu,
            model=model,
        )
        b_dark_mat = coaxial_metrics.pop("b_dark_matrix", None)
        n_ribbon_l15 = len(l15_entries)
        unblend_plan = plan.get("gqa_habit_unblend")
        if isinstance(unblend_plan, dict) and unblend_plan.get("enabled", False):
            eyelid_entries, gqa_eyelid_metrics = compile_submerged_gqa_habit_eyelid_from_captures(
                meta,
                tensors,
                traj_ids,
                unblend_plan,
                protected_pairs,
                eff_aux_scale,
                model=model,
                tokenizer=tokenizer,
                src_layer=aux_layer,
                dst_layer=layer,
                slot_lo=base_m + 2 * len(l15_entries),
                max_slot_hi=base_m + widened_cap,
                b_dark=b_dark_mat,
                fit_trajs=fit_trajs,
            )
            if eyelid_entries:
                l15_entries.extend(eyelid_entries)
                coupled_eyelid_vec = gqa_eyelid_metrics.pop("coupled_eyelid_vec", None)
                coupled_eyelid_rules = set(gqa_eyelid_metrics.pop("coupled_eyelid_rules", []))
                coaxial_metrics["gqa_habit_eyelid"] = gqa_eyelid_metrics
            else:
                coupled_eyelid_vec = None
                coupled_eyelid_rules = set()
        else:
            coupled_eyelid_vec = None
            coupled_eyelid_rules = set()
    else:
        n_ribbon_l15 = 0
        coupled_eyelid_vec = None
        coupled_eyelid_rules = set()

    X_all_eff = X_all
    X_eyelid_only = X_all
    if l15_entries and aux_layer >= 0 and f"activations.{aux_layer}" in tensors and R_all is not None:
        with torch.no_grad():
            X_aux_src = tensors[f"activations.{aux_layer}"]
            wg15_cat = torch.cat([torch.tensor(e15["w_gate"], dtype=torch.float32) for e15 in l15_entries], dim=0)
            wu15_cat = torch.cat([torch.tensor(e15["w_up"], dtype=torch.float32) for e15 in l15_entries], dim=0)
            wd15_cat = torch.cat([torch.tensor(e15["w_down"], dtype=torch.float32) for e15 in l15_entries], dim=1)
            eff_chunks: List[torch.Tensor] = []
            for ch_lo in range(0, n_rows, 16384):
                ch_hi = min(n_rows, ch_lo + 16384)
                xa_ch = X_aux_src[ch_lo:ch_hi].float()
                dh_ch = (F.silu(xa_ch @ wg15_cat.T) * (xa_ch @ wu15_cat.T)) @ wd15_cat.T
                h22_ch = R_all[ch_lo:ch_hi].float() + dh_ch
                rms_ch = h22_ch.pow(2).mean(dim=-1, keepdim=True).add(rms_norm_eps).sqrt()
                eff_chunks.append((h22_ch / rms_ch) * gamma_l22_cpu.unsqueeze(0))
            X_all_eff = torch.cat(eff_chunks, dim=0)

            eye_slice = l15_entries[n_ribbon_l15:]
            if eye_slice:
                wg_ey = torch.cat([torch.tensor(e15["w_gate"], dtype=torch.float32) for e15 in eye_slice], dim=0)
                wu_ey = torch.cat([torch.tensor(e15["w_up"], dtype=torch.float32) for e15 in eye_slice], dim=0)
                wd_ey = torch.cat([torch.tensor(e15["w_down"], dtype=torch.float32) for e15 in eye_slice], dim=1)
                eye_chunks: List[torch.Tensor] = []
                for ch_lo in range(0, n_rows, 16384):
                    ch_hi = min(n_rows, ch_lo + 16384)
                    xa_ch = X_aux_src[ch_lo:ch_hi].float()
                    dh_ey = (F.silu(xa_ch @ wg_ey.T) * (xa_ch @ wu_ey.T)) @ wd_ey.T
                    h22_ey = R_all[ch_lo:ch_hi].float() + dh_ey
                    rms_ey = h22_ey.pow(2).mean(dim=-1, keepdim=True).add(rms_norm_eps).sqrt()
                    eye_chunks.append((h22_ey / rms_ey) * gamma_l22_cpu.unsqueeze(0))
                X_eyelid_only = torch.cat(eye_chunks, dim=0)

    eff_fit, traj_means_eff_fit, X_bg_eff_fit = (
        build_orient_stage_tables(meta, X_all_eff, traj_ids, fit_trajs, episode_ids=ep_ids)
        if X_all_eff is not X_all
        else (raw_fit, traj_means_fit, X_bg_fit)
    )
    eye_fit, _, _ = (
        build_orient_stage_tables(meta, X_eyelid_only, traj_ids, fit_trajs, episode_ids=ep_ids)
        if X_eyelid_only is not X_all
        else (raw_fit, traj_means_fit, X_bg_fit)
    )
    X_bg_eff_sample = X_bg_eff_fit[::2] if X_bg_eff_fit.shape[0] > 256 else X_bg_eff_fit
    X_bg_combined = (
        torch.cat([X_bg_fit, X_bg_eff_sample], dim=0)
        if (X_all_eff is not X_all and X_bg_eff_sample.shape[0] > 0)
        else X_bg_fit
    )

    wires_spec = ribbon_plan.get("wires") or []
    carrier_by_rule: Dict[str, torch.Tensor] = coaxial_metrics.pop("carrier_by_rule", {}) if coaxial_metrics else {}
    dual_seat_rules: set[str] = {
        w_spec["rule_id"]
        for w_spec in wires_spec
        if w_spec.get("dual_seat_at_target", False) and w_spec["rule_id"] in carrier_by_rule
    }

    raw_plan_arcs = ribbon_plan.get("geodesic_arc_deg") or [16.0, 34.0]
    arc_degs = (
        [float(a) for a in raw_plan_arcs[1:]]
        if len(raw_plan_arcs) >= 3
        else [float(a) for a in raw_plan_arcs]
    )
    if X_all_eff is not X_all:
        G_pair_eff, n_eff_stage_pairs = compute_trajectory_pair_midpoint_gram(
            traj_means_eff_fit, d, protected_pairs
        )
        if g_sib_pair is not None and n_sib_pairs > 0:
            G_pair_eff = G_pair_eff + g_sib_pair.to(dtype=G_pair_eff.dtype)
            n_eff_stage_pairs += n_sib_pairs
        n_stage_pairs = n_eff_stage_pairs
    else:
        G_pair_eff = G_pair

    def _build_ribbon_geodesic_arc(rid_key: str, base_anchor: torch.Tensor) -> Optional[torch.Tensor]:
        if rid_key not in carrier_by_rule or base_anchor.shape[0] == 0:
            return None
        wd_col = carrier_by_rule[rid_key].float()
        b_dir = F.normalize(gamma_l22_cpu * wd_col, dim=0)
        mean_proj = float((F.normalize(base_anchor, dim=-1) @ b_dir).mean().item())
        if mean_proj > 0.35:
            return base_anchor
        anchor_norms = base_anchor.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        base_unit = base_anchor / anchor_norms
        arc_pts = [
            (float(np.cos(deg * np.pi / 180.0)) * base_unit + float(np.sin(deg * np.pi / 180.0)) * b_dir.unsqueeze(0)) * anchor_norms
            for deg in arc_degs
        ]
        return torch.cat(arc_pts, dim=0)

    combined_by_rule: Dict[str, torch.Tensor] = {}
    subcones_by_rule: Dict[str, List[torch.Tensor]] = {}
    ribbon_arc_by_rule: Dict[str, torch.Tensor] = {}

    wire_specs_by_rule: Dict[str, Dict[str, Any]] = {
        w["rule_id"]: w for w in (ribbon_plan.get("wires") or [])
    }

    def _build_rule_subcones_and_arc(
        rid_key: str, direct_src: torch.Tensor
    ) -> Tuple[List[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        w_cfg = wire_specs_by_rule.get(rid_key)
        max_subs_rule = (
            max(1, int(w_cfg.get("max_target_subcones", 2)))
            if (rid_key in carrier_by_rule and w_cfg is not None)
            else (2 if rid_key in carrier_by_rule else 3)
        )
        direct_subs = (
            split_into_spherical_subcones(direct_src, min_internal_cos=0.88, max_subcones=max_subs_rule)
            if enable_subcone_splitting and direct_src.shape[0] >= 6
            else [direct_src]
        )
        rib_arc: Optional[torch.Tensor] = None
        if rid_key in carrier_by_rule and any(s.shape[0] > 0 for s in direct_subs):
            per_sub_arcs: List[torch.Tensor] = []
            subs: List[torch.Tensor] = []
            for s_sub in direct_subs:
                if s_sub.shape[0] == 0:
                    continue
                if rid_key in dual_seat_rules:
                    subs.append(s_sub)
                s_anchors = s_sub[:: max(1, s_sub.shape[0] // 24)][:24]
                s_arc = _build_ribbon_geodesic_arc(rid_key, s_anchors)
                if s_arc is not None:
                    per_sub_arcs.append(s_arc)
            if per_sub_arcs:
                rib_arc = torch.cat(per_sub_arcs, dim=0)
                use_per_sub_arcs = (
                    bool(w_cfg.get("per_subcone_geodesic_arcs", False))
                    if w_cfg is not None
                    else rid_key in ("R8a_write_target_row", "R4_result_readonly_answer", "R5_abstain_zero_rows")
                )
                if use_per_sub_arcs:
                    subs.extend(per_sub_arcs)
                else:
                    subs.append(rib_arc)
            if not subs:
                subs = [s for s in direct_subs if s.shape[0] > 0] or [direct_src]
            comb = torch.cat(subs, dim=0)
        else:
            subs = [s_sub for s_sub in direct_subs if s_sub.shape[0] > 0] or [direct_src]
            comb = direct_src
        return subs, rib_arc, comb

    for ob in meta["obligations"]:
        if ob.get("bank_name") != "OrientTrunk":
            continue
        rid = ob["obligation_id"]
        if rid not in coupled_eyelid_rules:
            # `KeepOpen` rules (`R0`, `R1..R3b`, `R3d`, `R9`) MUST retain their un-ribboned `raw_fit`
            # seat at `target_layer` so unseen `guard` worlds (`R0`, `R3d`) never starve if `aux_layer` misses!
            t_rows_k = [stages[rid] for stages in traj_means_fit.values() if rid in stages]
            base_bal = torch.stack(t_rows_k, dim=0) if t_rows_k else raw_fit.get(rid, torch.zeros((0, d)))
            raw_r = raw_fit.get(rid, base_bal)
            direct_src = raw_r if raw_r.shape[0] > 0 else base_bal
        else:
            # `CloseHabitHeads` rules (`R4..R8c`, `R10`): span BOTH `raw_r` (unseen cold guard fallback)
            # AND `eye_r` (warm post-eyelid state), with `dot_eye >= 0.0` guaranteeing `0` self-inhibition!
            t_rows_e = [stages[rid] for stages in traj_means_eff_fit.values() if rid in stages]
            base_bal = torch.stack(t_rows_e, dim=0) if t_rows_e else eff_fit.get(rid, torch.zeros((0, d)))
            raw_r = raw_fit.get(rid, base_bal)
            eye_r = eye_fit.get(rid, raw_r)
            eff_r = eff_fit.get(rid, eye_r)
            if X_eyelid_only is not X_all and raw_r.shape[0] > 0 and eye_r.shape[0] > 0:
                raw_sub = raw_r[:: max(1, raw_r.shape[0] // 64)][:64]
                direct_src = torch.cat([eye_r, raw_sub], dim=0)
            else:
                direct_src = eff_r if eff_r.shape[0] > 0 else base_bal
        subs, rib_arc, comb = _build_rule_subcones_and_arc(rid, direct_src)
        if rid in coupled_eyelid_rules and rid in eff_fit and eff_fit[rid].shape[0] > 0:
            comb = torch.cat([comb, eff_fit[rid][:: max(1, eff_fit[rid].shape[0] // 24)][:24]], dim=0)
        if rib_arc is not None:
            ribbon_arc_by_rule[rid] = rib_arc
        combined_by_rule[rid] = comb
        subcones_by_rule[rid] = subs

    banks_out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    if l15_entries:
        banks_out.setdefault("OrientTrunk", {})[str(aux_layer)] = l15_entries

    rule_diagnostics: Dict[str, Dict[str, Any]] = {}
    geom = meta["compiler_weight_geometry"]
    orient_slot_cursor = base_m

    mode_prior_betas: Dict[str, float] = router_plan.get("mode_prior_betas") or {}
    mode_readout_mixes: Dict[str, Any] = router_plan.get("mode_readout_mixes") or {}
    sharp_rules = set(router_plan.get("sharp_boundary_rules") or [])
    r3a_extra_modes = set(router_plan.get("r3a_extra_neg_modes") or [])
    r8a_extra_modes = set(router_plan.get("r8a_extra_neg_modes") or [])
    r8a_extra_rib_modes = set(router_plan.get("r8a_extra_ribbon_neg_modes") or [])
    pure_post_select_rules = set(router_plan.get("pure_post_select_ribbon_rules") or [])

    orient_obs = [ob for ob in meta["obligations"] if ob.get("bank_name") == "OrientTrunk"]
    raw_slots_by_rule: Dict[str, List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
    slots_by_mode: Dict[str, List[Tuple[str, int, torch.Tensor, torch.Tensor]]] = {}

    fit_indices = _orient_fit_indices(meta, traj_ids, fit_trajs)
    for ob in orient_obs:
        rid = ob["obligation_id"]
        my_mode = ob.get("expected_mode")
        pos_idx_for_ae = [i for i in ob["positive_prompt_indices"] if fit_trajs is None or traj_ids[i] in fit_trajs]
        pos_res_r = R_all[pos_idx_for_ae] if (R_all is not None and pos_idx_for_ae) else None
        d_unit = project_out_downstream_anti_echo(
            resolve_obligation_readout_unit(
                ob,
                geom,
                mode_readout_mixes,
                traj_ids=traj_ids,
                fit_trajs=fit_trajs,
                meta=meta,
                model=model,
            ),
            pos_res_r,
            anti_echo_blk,
            rms_norm_eps=rms_norm_eps,
        )
        eff_beta = eff_orient_base_beta * eff_scale * float(mode_prior_betas.get(str(my_mode), 1.0))
        net_wd = eff_beta * d_unit

        neg_blocks: List[torch.Tensor] = []
        within_blocks: List[torch.Tensor] = [
            eye_fit.get(rid, raw_fit[rid]) if rid in coupled_eyelid_rules else raw_fit[rid]
        ]
        if X_all_eff is not X_all and rid in eff_fit and eff_fit[rid].shape[0] > 0:
            within_blocks.append(eff_fit[rid])

        my_twins = set((wire_specs_by_rule.get(rid) or {}).get("counterfactual_twin_repel", []))
        negative_indices = set(ob["negative_prompt_indices"])
        for other_ob in orient_obs:
            orid = other_ob["obligation_id"]
            if orid == rid:
                continue
            within_blocks.append(
                eff_fit.get(orid, raw_fit[orid]) if orid in coupled_eyelid_rules else raw_fit[orid]
            )
            other_mode = str(other_ob.get("expected_mode"))
            if other_mode != str(my_mode):
                eligible_rows = [i for i in fit_indices[orid] if i in negative_indices]
                if not eligible_rows:
                    continue
                base_neg_src = X_eyelid_only if orid in coupled_eyelid_rules else X_all
                if len(eligible_rows) != len(fit_indices[orid]):
                    cand_raw = base_neg_src[eligible_rows]
                    cand_eff = X_all_eff[eligible_rows] if X_all_eff is not X_all else None
                    cand_subs, cand_rib_arc, _ = _build_rule_subcones_and_arc(orid, cand_raw)
                else:
                    cand_raw = (
                        eye_fit.get(orid, torch.zeros((0, d)))
                        if orid in coupled_eyelid_rules
                        else raw_fit.get(orid, torch.zeros((0, d)))
                    )
                    cand_eff = (
                        eff_fit.get(orid, torch.zeros((0, d)))
                        if X_all_eff is not X_all
                        else None
                    )
                    cand_subs = subcones_by_rule[orid]
                    cand_rib_arc = ribbon_arc_by_rule.get(orid)

                use_cand_eff = (
                    cand_eff is not None
                    and cand_eff.shape[0] > 0
                    and (d >= 2560 or rid != "R4_result_readonly_answer")
                )
                neg_blocks.extend(cand_subs)
                if cand_raw.shape[0] > 0:
                    neg_blocks.append(cand_raw)
                    if use_cand_eff:
                        neg_blocks.append(cand_eff)
                    if orid in my_twins:
                        neg_blocks.append(cand_raw)
                        if use_cand_eff:
                            neg_blocks.append(cand_eff)
                    if rid == "R3a_read_after_pragma" and other_mode in r3a_extra_modes:
                        neg_blocks.append(cand_raw)
                        if use_cand_eff:
                            neg_blocks.append(cand_eff)
                    if rid == "R8a_write_target_row" and other_mode in r8a_extra_modes:
                        neg_blocks.append(cand_raw)
                        if use_cand_eff:
                            neg_blocks.append(cand_eff)
                if cand_rib_arc is not None and cand_rib_arc.shape[0] > 0:
                    neg_blocks.append(cand_rib_arc)
                    if orid in my_twins:
                        neg_blocks.append(cand_rib_arc)
                    if rid == "R3a_read_after_pragma" and other_mode in r3a_extra_modes:
                        neg_blocks.append(cand_rib_arc)
                    if rid == "R8a_write_target_row" and other_mode in r8a_extra_rib_modes:
                        neg_blocks.append(cand_rib_arc)

        my_subcones = [s for s in subcones_by_rule[rid] if s.shape[0] > 0]
        # Reserve >= 18 slots on 128-slot bundles (>= 12 on 64-slot bundles) for ModePlan/ModePayload
        # multi-subcone diodes while guaranteeing >= 1 slot-pair for each remaining OrientTrunk rule:
        reserved_payload = (
            18 if (not router_only and widened_cap >= 96)
            else (12 if (not router_only and widened_cap >= 56) else 0)
        )
        orient_budget_hi = base_m + widened_cap - reserved_payload
        rem_orient_obs = sum(1 for rem_ob in orient_obs if rem_ob["obligation_id"] not in raw_slots_by_rule and rem_ob["obligation_id"] != rid)
        max_here = max(1, (orient_budget_hi - orient_slot_cursor - 2 * rem_orient_obs) // 2)
        if len(my_subcones) > max_here:
            my_subcones = my_subcones[: max_here - 1] + [torch.cat(my_subcones[max_here - 1 :], dim=0)] if max_here > 1 else [torch.cat(my_subcones, dim=0)]
        is_sharp = rid in sharp_rules
        boost_exit_speaker = rid in (
            "R0_chitchat_ask",
            "R2b_probe_on_join_followup",
            "R3a_read_after_pragma",
            "R4_result_readonly_answer",
            "R5_abstain_zero_rows",
            "R6_ask_ambiguous_candidates",
            "R7a_abstain_fk_restrict",
            "R10_result_after_verify",
        )
        raw_slots_by_rule[rid] = []
        for c_i, Xp_sub in enumerate(my_subcones):
            if orient_slot_cursor + 2 > base_m + widened_cap:
                raise RuntimeError(f"OrientTrunk sub-cones exceeded widened_slots={widened_cap}")
            wg, wu = solve_fisher_reverse_bias_slot_pair(
                Xp_sub,
                neg_blocks,
                X_bg_combined,
                within_blocks,
                G_pair=G_pair_eff,
                pos_weight=pos_weight * (1.55 if boost_exit_speaker else 1.0),
                neg_weight=neg_weight * (1.55 if is_sharp else 1.0),
                bg_weight=max(bg_weight, 145.0),
                within_weight=within_weight,
                pair_weight=pair_weight,
                lam=lam,
                g_pos=4.85 if boost_exit_speaker else g_pos,
                g_neg=g_neg,
                u_pos=1.0,
                irls_steps=7 if (is_sharp or boost_exit_speaker) else 5,
                irls_neg_thresh=-4.8 if is_sharp else -2.8,
                irls_neg_mult=3.1 if is_sharp else 2.15,
                irls_bg_thresh=-6.5,
                min_pos_row_cap=58.0 if boost_exit_speaker else None,
                centroid_ray_up=use_centroid_ray_up,
            )
            if rid in coupled_eyelid_rules and coupled_eyelid_vec is not None:
                eye_dir = F.normalize(gamma_l22_cpu * coupled_eyelid_vec.float(), dim=0)
                dot_eye = float(torch.dot(wg, eye_dir).item())
                if dot_eye < 0.0:
                    wg = wg - dot_eye * eye_dir
            cur_s = orient_slot_cursor
            orient_slot_cursor += 2
            raw_slots_by_rule[rid].append((cur_s, wg, wu, net_wd))
            slots_by_mode.setdefault(str(my_mode), []).append((rid, c_i, wg, wu))

    alpha_by_rule_sub: Dict[Tuple[str, int], float] = {}
    target_act = float(F.silu(torch.tensor(g_pos, dtype=torch.float64)).item())
    with torch.no_grad():
        for m_key, m_slots in slots_by_mode.items():
            k_m = len(m_slots)
            if k_m <= 1:
                for rid_s, ci_s, _, _ in m_slots:
                    alpha_by_rule_sub[(rid_s, ci_s)] = 1.0
                continue
            bal_blocks: List[torch.Tensor] = []
            for ob_m in orient_obs:
                if str(ob_m.get("expected_mode")) != m_key:
                    continue
                pos_m_fit = [
                    i for i in ob_m["positive_prompt_indices"]
                    if fit_trajs is None or traj_ids[i] in fit_trajs
                ]
                cm = X_all_eff[pos_m_fit] if pos_m_fit else combined_by_rule[ob_m["obligation_id"]]
                if cm.shape[0] == 0:
                    continue
                if cm.shape[0] > 24:
                    stride = max(1, cm.shape[0] // 24)
                    cm = cm[::stride][:24]
                elif cm.shape[0] < 8:
                    reps = (8 + cm.shape[0] - 1) // cm.shape[0]
                    cm = cm.repeat((reps, 1))[:8]
                bal_blocks.append(cm)
            if not bal_blocks:
                for rid_s, ci_s, _, _ in m_slots:
                    alpha_by_rule_sub[(rid_s, ci_s)] = 1.0
                continue
            X_mode = torch.cat(bal_blocks, dim=0)
            act_cols = [
                (F.silu(X_mode @ wg_s) * (X_mode @ wu_s)).double()
                for _, _, wg_s, wu_s in m_slots
            ]
            A_mat = torch.stack(act_cols, dim=1)
            target_y = torch.full((X_mode.shape[0],), target_act, dtype=torch.float64)
            ata = A_mat.T @ A_mat + 0.14 * float(X_mode.shape[0]) * (target_act ** 2) * torch.eye(k_m, dtype=torch.float64)
            a_sol = torch.linalg.solve(ata, A_mat.T @ target_y)
            for (rid_s, ci_s, _, _), val_a in zip(m_slots, a_sol):
                alpha_by_rule_sub[(rid_s, ci_s)] = float(val_a.clamp(0.22, 1.35).item())

    for ob in orient_obs:
        rid = ob["obligation_id"]
        entries_for_rule: List[Dict[str, Any]] = []
        for c_i, (cur_s, wg, wu, net_wd) in enumerate(raw_slots_by_rule[rid]):
            alpha_c = alpha_by_rule_sub.get((rid, c_i), 1.0)
            wu_cal = wu * alpha_c
            entry = {
                "slot_lo": int(cur_s),
                "slot_hi": int(cur_s + 2),
                "w_gate": torch.stack([wg, wg], dim=0).tolist(),
                "w_up": torch.stack([wu_cal, wu_cal], dim=0).tolist(),
                "w_down": torch.stack([0.5 * net_wd, 0.5 * net_wd], dim=1).tolist(),
            }
            entries_for_rule.append(entry)
            banks_out.setdefault("OrientTrunk", {}).setdefault(str(layer), []).append(entry)

        pos_idx_fit = [i for i in ob["positive_prompt_indices"] if fit_trajs is None or traj_ids[i] in fit_trajs]
        neg_idx_fit = [i for i in ob["negative_prompt_indices"] if fit_trajs is None or traj_ids[i] in fit_trajs]
        eval_pos_rows = X_all_eff[pos_idx_fit] if pos_idx_fit else combined_by_rule[rid]
        diag_rec: Dict[str, Any] = {
            "bank": "OrientTrunk",
            "n_subcones": len(entries_for_rule),
            "fit_pos": evaluate_slot_entries_on_rows(eval_pos_rows, entries_for_rule),
            "fit_neg": evaluate_slot_entries_on_rows(X_all_eff[neg_idx_fit] if neg_idx_fit else torch.zeros((0, d)), entries_for_rule),
        }
        if guard_trajs is not None:
            g_pos_idx = [i for i in ob["positive_prompt_indices"] if traj_ids[i] in guard_trajs]
            g_neg_idx = [i for i in ob["negative_prompt_indices"] if traj_ids[i] in guard_trajs]
            diag_rec["guard_pos"] = evaluate_slot_entries_on_rows(
                X_all_eff[g_pos_idx] if g_pos_idx else torch.zeros((0, d)), entries_for_rule
            )
            diag_rec["guard_neg"] = evaluate_slot_entries_on_rows(
                X_all_eff[g_neg_idx] if g_neg_idx else torch.zeros((0, d)), entries_for_rule
            )
        rule_diagnostics[rid] = diag_rec

    # 2. ModePlan & ModePayload Organs Driven Strictly by Rust `LoweredSqlCircuitPlan`
    payload_cursors: Dict[str, int] = {}
    max_slot_hi = base_m + widened_cap

    def _alloc_payload_slot_pair(bname: str) -> int:
        cur_lo = payload_cursors.get(bname, orient_slot_cursor)
        if cur_lo + 2 > max_slot_hi:
            raise RuntimeError(
                f"{bname} diodes exceeded widened_slots={widened_cap} "
                f"(orient_slots_used={orient_slot_cursor - base_m}, slot_hi={cur_lo + 2})"
            )
        payload_cursors[bname] = cur_lo + 2
        return cur_lo

    named_u = geom.get("named_token_unembeddings") or {}
    norm_w_t = _resolve_final_norm_scale(geom, d, meta=meta, model=model)
    compiled_pos_rows_by_bank: Dict[str, set[int]] = {}
    compiled_neg_rows_by_bank: Dict[str, set[int]] = {}
    live_w_u: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    if model is not None:
        try:
            w_u_m, fn_m = _get_unembedding_and_final_norm(model)
            live_w_u = (w_u_m.detach().float().cpu(), fn_m.detach().float().cpu())
        except (AttributeError, RuntimeError):
            live_w_u = None

    def _tok_eff(tid_int: int) -> Optional[torch.Tensor]:
        s = str(tid_int)
        if s in named_u:
            return torch.tensor(named_u[s], dtype=torch.float32) * norm_w_t
        if live_w_u is not None and 0 <= tid_int < int(live_w_u[0].shape[0]):
            return live_w_u[0][tid_int] * live_w_u[1]
        return None

    step0_ob_specs: Dict[str, Dict[str, Any]] = {
        sp["obligation_id"]: sp for sp in (plan.get("step_zero_obligation_diodes") or [])
    }

    # Shared (`Abstain` refusal) + `ModelScaleTier` Bank-Transition Step-0 Induction Ledges:
    wd_pou_gain = 3.60
    row_banks = meta.get("capture_row_banks") or []
    all_ledges = list(plan.get("shared_induction_ledges") or []) + list(
        plan.get("step_zero_induction_ledges") or []
    )

    non_orient_obs_by_bank: Dict[str, List[str]] = {}
    for ob_cnt in meta["obligations"]:
        b_cnt = ob_cnt["bank_name"]
        if b_cnt == "OrientTrunk":
            continue
        rid_cnt = ob_cnt["obligation_id"]
        if b_cnt.startswith("ModePlan:"):
            if rid_cnt in step0_ob_specs and enable_plan_inspect_coathook:
                non_orient_obs_by_bank.setdefault(b_cnt, []).append(rid_cnt)
            elif rid_cnt.startswith("plan_result_readonly_step0_") and include_mode_plan:
                non_orient_obs_by_bank.setdefault(b_cnt, []).append(rid_cnt)
            elif "_close_0_" in rid_cnt and include_mode_plan:
                non_orient_obs_by_bank.setdefault(b_cnt, []).append(rid_cnt)
        elif not (b_cnt.startswith("ModePayload:") and "_close_0_" in rid_cnt and not eff_include_closers):
            non_orient_obs_by_bank.setdefault(b_cnt, []).append(rid_cnt)

    def _cap_subcones_for_bank(bname_c: str, rem_obs_after_this: int, desired_k: int) -> int:
        if not enable_subcone_splitting:
            return 1
        cur_c = payload_cursors.get(bname_c, orient_slot_cursor)
        avail_pairs = (max_slot_hi - cur_c) // 2 - max(0, rem_obs_after_this)
        return max(1, min(desired_k, avail_pairs))

    if not router_only and enable_plan_inspect_coathook and len(row_banks) == n_rows:
        for ledge in all_ledges:
            bname_l = ledge["bank_name"]
            prec_b = ledge["preceding_bank_name"]
            pos_l = [
                i for i in range(1, n_rows)
                if ep_ids[i] == ep_ids[i - 1]
                and row_banks[i] == bname_l and row_banks[i - 1] == prec_b
                and (fit_trajs is None or traj_ids[i] in fit_trajs)
            ]
            neg_l = [
                i for i in range(1, n_rows)
                if ep_ids[i] == ep_ids[i - 1]
                and row_banks[i] == bname_l and row_banks[i - 1] == bname_l
                and (fit_trajs is None or traj_ids[i] in fit_trajs)
            ]
            v_prom = _tok_eff(int(ledge["promote_token_id"]))
            supp_vs = [_tok_eff(int(t)) for t in ledge.get("suppress_token_ids", []) if _tok_eff(int(t)) is not None]
            if not pos_l or not neg_l or v_prom is None or not supp_vs:
                continue
            Xp_l = X_all[pos_l]
            Xn_l = X_all[neg_l]
            k_ledge = _cap_subcones_for_bank(bname_l, len(non_orient_obs_by_bank.get(bname_l, [])), 2)
            ledge_pairs = _solve_two_factor_span_diode(
                Xp_l,
                [Xn_l],
                [Xn_l],
                [Xp_l, Xn_l],
                max_subcones=k_ledge,
                min_internal_cos=0.80,
                min_cluster_size=1,
                g_pos=6.0,
                g_neg_per_block=[-9.5],
                pos_weight=260.0,
                neg_weight=260.0,
                within_weight=30.0,
                lam_gate=85.0 if Xp_l.shape[0] >= 8 else 50.0,
                lam_up=140.0 if Xp_l.shape[0] >= 8 else 50.0,
            )
            sw_l = float(ledge.get("suppress_weight", 0.88))
            d_raw_l = v_prom - sw_l * torch.stack(supp_vs, dim=0).mean(dim=0)
            d_l = project_out_downstream_anti_echo(
                d_raw_l / d_raw_l.norm().clamp_min(1e-8),
                R_all[pos_l] if R_all is not None else None,
                anti_echo_blk,
                rms_norm_eps=rms_norm_eps,
            )
            wd_l = float(ledge["base_amp"]) * wd_pou_gain * eff_scale * d_l
            compiled_pos_rows_by_bank.setdefault(bname_l, set()).update(pos_l)
            compiled_neg_rows_by_bank.setdefault(bname_l, set()).update(neg_l)
            for wg_l, wu_l in ledge_pairs:
                cur_lo = _alloc_payload_slot_pair(bname_l)
                banks_out.setdefault(bname_l, {}).setdefault(str(layer), []).append({
                    "slot_lo": int(cur_lo),
                    "slot_hi": int(cur_lo + 2),
                    "w_gate": torch.stack([wg_l, wg_l], dim=0).tolist(),
                    "w_up": torch.stack([wu_l, wu_l], dim=0).tolist(),
                    "w_down": torch.stack([0.5 * wd_l, 0.5 * wd_l], dim=1).tolist(),
                })

    # `ModePayload:Result` `pos = 2` (`<result>\n{"rows` -> `64331 '":[{"'` vs `8631 '":['`) commitment diode:
    res_diode = payload_plan.get("result_array_open_diode")
    if not router_only and isinstance(res_diode, dict) and len(row_banks) == n_rows:
        def _row_bytes(idx_r: int) -> bytes:
            return X_all[idx_r].numpy().tobytes()

        r4_keys = {
            _row_bytes(i_r)
            for ob_r in meta["obligations"]
            if ob_r.get("obligation_id") == "R4_result_readonly_answer"
            for i_r in ob_r.get("positive_prompt_indices", [])
            if fit_trajs is None or traj_ids[i_r] in fit_trajs
        }
        runs_r: List[Tuple[str, int, int]] = []
        s_r = 0
        for i_r in range(1, n_rows + 1):
            if i_r == n_rows or row_banks[i_r] != row_banks[s_r] or ep_ids[i_r] != ep_ids[s_r]:
                runs_r.append((row_banks[s_r], s_r, i_r))
                s_r = i_r
        pos_res: List[int] = []
        neg_r10_pos2: List[int] = []
        neg_res_pos0: List[int] = []
        neg_res_pos1: List[int] = []
        neg_res_int3: List[int] = []
        cand_r4_runs: List[Tuple[int, int]] = []
        raw_r10_runs: List[Tuple[int, int]] = []
        for r_idx, (bname_r, lo_r, hi_r) in enumerate(runs_r):
            if bname_r != "ModePayload:Result" or hi_r - lo_r < 7:
                continue
            if fit_trajs is not None and traj_ids[lo_r] not in fit_trajs:
                continue
            is_r4 = (
                r_idx >= 2
                and runs_r[r_idx - 2][0] == "OrientTrunk"
                and _row_bytes(runs_r[r_idx - 2][1]) in r4_keys
            )
            neg_res_pos0.append(lo_r)
            neg_res_pos1.append(lo_r + 1)
            neg_res_int3.extend(range(lo_r + 3, hi_r))
            if is_r4:
                cand_r4_runs.append((lo_r, hi_r))
            else:
                raw_r10_runs.append((lo_r, hi_r))

        # Guard `R10_result_after_verify` empty-rows selection so any `R10` span carrying
        # non-empty `rows` (`[{"...`) never contaminates `U_r10_p3`, `neg_r10_pos2`, or
        # `neg_plan_r10_pos0`:
        explicit_empty_pos2 = {int(i) for i in (meta.get("empty_result_pos2_indices") or [])}
        explicit_nonempty_pos2 = {int(i) for i in (meta.get("nonempty_result_pos2_indices") or [])}
        row_tok_ids = meta.get("capture_row_token_ids") or meta.get("row_token_ids") or []
        has_row_tok_ids = isinstance(row_tok_ids, list) and len(row_tok_ids) == n_rows
        prom_tok_id = int(res_diode["promote_token_id"])
        supp_tok_set = {int(t) for t in res_diode.get("suppress_token_ids", [])}

        undecided_r10_runs: List[Tuple[int, int]] = []
        r10_runs: List[Tuple[int, int]] = []
        nonempty_r10_starts: set[int] = set()
        for lo_r, hi_r in raw_r10_runs:
            p2_idx = lo_r + 2
            if p2_idx in explicit_nonempty_pos2 or (has_row_tok_ids and int(row_tok_ids[p2_idx]) == prom_tok_id):
                nonempty_r10_starts.add(lo_r)
                continue
            if p2_idx in explicit_empty_pos2 or (has_row_tok_ids and int(row_tok_ids[p2_idx]) in supp_tok_set):
                r10_runs.append((lo_r, hi_r))
                continue
            undecided_r10_runs.append((lo_r, hi_r))

        if len(undecided_r10_runs) >= 3:
            U_cand_p3 = F.normalize(
                X_all[[lo + 3 for lo, _ in undecided_r10_runs]].float(), dim=1
            )
            sim_mat = U_cand_p3 @ U_cand_p3.T
            medoid_idx = int(torch.median(sim_mat, dim=1).values.argmax().item())
            medoid_sims = sim_mat[medoid_idx]
            if float(medoid_sims.median().item()) >= 0.80:
                for idx_u, (lo_u, hi_u) in enumerate(undecided_r10_runs):
                    if float(medoid_sims[idx_u].item()) >= 0.72:
                        r10_runs.append((lo_u, hi_u))
                    else:
                        nonempty_r10_starts.add(lo_u)
            else:
                r10_runs.extend(undecided_r10_runs)
        else:
            r10_runs.extend(undecided_r10_runs)

        neg_r10_pos2.extend(lo_r + 2 for lo_r, _ in r10_runs)

        # Filter `pos_res` strictly to non-empty `<result>` spans (routing any `0`-row `R4`
        # `{"rows":[]}` span whose post-`pos=2` token matches the empty-`rows` `R10` manifold
        # or explicit `empty_result_pos2_indices` into `neg_r10_pos2`):
        U_r10_p3 = (
            F.normalize(X_all[[lo + 3 for lo, _ in r10_runs]].float(), dim=1)
            if r10_runs
            else None
        )
        filtered_pos_res: List[int] = [lo_r + 2 for lo_r in sorted(nonempty_r10_starts)]
        inferred_empty_r4_pos2: List[int] = []
        matched_r4_count = 0
        for lo_r, _hi_r in cand_r4_runs:
            if (lo_r + 2) in explicit_empty_pos2:
                neg_r10_pos2.append(lo_r + 2)
                continue
            if (lo_r + 2) in explicit_nonempty_pos2 or (
                has_row_tok_ids and int(row_tok_ids[lo_r + 2]) == prom_tok_id
            ):
                filtered_pos_res.append(lo_r + 2)
                continue
            if U_r10_p3 is not None and U_r10_p3.shape[0] > 0:
                v_p3 = F.normalize(X_all[lo_r + 3].float().unsqueeze(0), dim=1)
                if float((v_p3 @ U_r10_p3.T).max().item()) >= 0.86:
                    inferred_empty_r4_pos2.append(lo_r + 2)
                    continue
            filtered_pos_res.append(lo_r + 2)
            matched_r4_count += 1
        if matched_r4_count > 0 or explicit_empty_pos2 or not cand_r4_runs:
            pos_res = filtered_pos_res
            neg_r10_pos2.extend(inferred_empty_r4_pos2)
        else:
            # Every `R4` run collided with `U_r10_p3` without explicit empty tags -> `r10_runs`
            # was non-empty rather than `{"rows":[]}`; drop tainted `r10_runs` from `neg_r10_pos2`!
            pos_res = [lo_r + 2 for lo_r, _ in cand_r4_runs] + [
                lo_r + 2 for lo_r in sorted(nonempty_r10_starts)
            ]
            nonempty_r10_starts.update(lo_r for lo_r, _ in r10_runs)
            neg_r10_pos2 = [i for i in neg_r10_pos2 if i in explicit_empty_pos2]
        v_prom_res = _tok_eff(int(res_diode["promote_token_id"]))
        supp_vs_res = [
            _tok_eff(int(t))
            for t in res_diode.get("suppress_token_ids", [])
            if _tok_eff(int(t)) is not None
        ]
        has_any_res_neg = bool(neg_r10_pos2 or neg_res_pos0 or neg_res_pos1 or neg_res_int3)
        if pos_res and has_any_res_neg and v_prom_res is not None and supp_vs_res:
            Xp_res = X_all[pos_res]
            G_res: Optional[torch.Tensor] = None
            if neg_r10_pos2:
                m_r4_g = Xp_res.double().mean(dim=0)
                m_r10_g = X_all[neg_r10_pos2].double().mean(dim=0)
                diff_r = m_r4_g - m_r10_g
                q_res = (diff_r / diff_r.norm().clamp_min(1e-8)).unsqueeze(1)
                fit_worlds_r = sorted({traj_ids[i] for i in pos_res} & {traj_ids[i] for i in neg_r10_pos2})
                if len(fit_worlds_r) >= 2:
                    sh_mids = [
                        0.5 * (
                            X_all[[i for i in pos_res if traj_ids[i] == w_r]].double().mean(dim=0)
                            + X_all[[i for i in neg_r10_pos2 if traj_ids[i] == w_r]].double().mean(dim=0)
                        )
                        for w_r in fit_worlds_r
                    ]
                    M_r = torch.stack(sh_mids, dim=0)
                    Mc_r = M_r - M_r.mean(dim=0, keepdim=True)
                    Mc_r = Mc_r - (Mc_r @ q_res) @ q_res.T
                    G_res = (Mc_r.T @ Mc_r) / float(len(sh_mids))

            Xp_res_cursor = Xp_res
            gate_neg_res = [
                X_all[blk] if blk else torch.zeros((0, d))
                for blk in (neg_r10_pos2, neg_res_pos0, neg_res_pos1, neg_res_int3)
            ]
            up_neg_res = [
                X_all[blk] if blk else torch.zeros((0, d))
                for blk in (neg_r10_pos2, neg_res_pos0 + neg_res_pos1, neg_res_int3)
            ]
            within_res = [Xp_res] + ([X_all[neg_r10_pos2]] if len(neg_r10_pos2) > 1 else [])
            k_res = _cap_subcones_for_bank("ModePayload:Result", 0, 2)
            res_pairs = _solve_two_factor_span_diode(
                Xp_res_cursor,
                gate_neg_res,
                up_neg_res,
                within_res,
                Xp_up_ref=Xp_res,
                Xp_cal_ref=Xp_res,
                G_pair=G_res,
                max_subcones=k_res,
                min_internal_cos=0.90,
                min_cluster_size=2,
                g_pos=6.4,
                g_neg_per_block=[-8.0, -9.4, -9.4, -9.8],
                pos_weight=300.0,
                neg_weight=280.0,
                within_weight=70.0,
                pair_weight=900.0 if G_res is not None else 0.0,
                lam_gate=130.0 if Xp_res.shape[0] >= 8 else 50.0,
                lam_up=170.0 if Xp_res.shape[0] >= 8 else 60.0,
                irls_steps=9,
            )
            sw_res = float(res_diode.get("suppress_weight", 0.85))
            d_raw_res = v_prom_res - sw_res * torch.stack(supp_vs_res, dim=0).mean(dim=0)
            d_res = project_out_downstream_anti_echo(
                d_raw_res / d_raw_res.norm().clamp_min(1e-8),
                R_all[pos_res] if R_all is not None else None,
                anti_echo_blk,
                rms_norm_eps=rms_norm_eps,
            )
            wd_res = float(res_diode.get("base_amp", 2.25)) * wd_pou_gain * eff_scale * d_res
            compiled_pos_rows_by_bank.setdefault("ModePayload:Result", set()).update(pos_res)
            compiled_neg_rows_by_bank.setdefault("ModePayload:Result", set()).update(
                neg_r10_pos2 + neg_res_pos0 + neg_res_pos1 + neg_res_int3
            )
            for wg_res, wu_res in res_pairs:
                cur_lo_res = _alloc_payload_slot_pair("ModePayload:Result")
                banks_out.setdefault("ModePayload:Result", {}).setdefault(str(layer), []).append({
                    "slot_lo": int(cur_lo_res),
                    "slot_hi": int(cur_lo_res + 2),
                    "w_gate": torch.stack([wg_res, wg_res], dim=0).tolist(),
                    "w_up": torch.stack([wu_res, wu_res], dim=0).tolist(),
                    "w_down": torch.stack([0.5 * wd_res, 0.5 * wd_res], dim=1).tolist(),
                })

        # `R4 ⊥ R10` `ModePlan:Result` `pos = 0` (`\nPlan:` -> `' Return'` vs `' Confirm'`/`' Verify'`):
        plan_r4_spec = payload_plan.get("readonly_plan_step0_diode")
        if include_mode_plan and isinstance(plan_r4_spec, dict):
            pos_plan_r4: List[int] = []
            neg_plan_r10_pos0: List[int] = []
            neg_plan_int: List[int] = []
            for r_idx, (bname_r, lo_r, hi_r) in enumerate(runs_r):
                if bname_r != "ModePlan:Result" or hi_r - lo_r < 3:
                    continue
                if fit_trajs is not None and traj_ids[lo_r] not in fit_trajs:
                    continue
                is_r4_plan = (
                    r_idx >= 1
                    and runs_r[r_idx - 1][0] == "OrientTrunk"
                    and _row_bytes(runs_r[r_idx - 1][1]) in r4_keys
                )
                neg_plan_int.extend(range(lo_r + 1, hi_r))
                next_is_nonempty_r10 = (
                    r_idx + 1 < len(runs_r)
                    and runs_r[r_idx + 1][0] == "ModePayload:Result"
                    and runs_r[r_idx + 1][1] in nonempty_r10_starts
                )
                if is_r4_plan or next_is_nonempty_r10:
                    pos_plan_r4.append(lo_r)
                else:
                    neg_plan_r10_pos0.append(lo_r)
            v_prom_pr4 = _tok_eff(int(plan_r4_spec["promote_token_id"]))
            supp_vs_pr4 = [
                _tok_eff(int(t))
                for t in plan_r4_spec.get("suppress_token_ids", [])
                if _tok_eff(int(t)) is not None
            ]
            if pos_plan_r4 and neg_plan_int and v_prom_pr4 is not None and supp_vs_pr4:
                Xp_pr4_clean = X_all[pos_plan_r4]
                Xp_pr4_cursor = Xp_pr4_clean
                G_pr4: Optional[torch.Tensor] = None
                if neg_plan_r10_pos0:
                    m_pr4_g = Xp_pr4_clean.double().mean(dim=0)
                    m_pr10_g = X_all[neg_plan_r10_pos0].double().mean(dim=0)
                    diff_pr = m_pr4_g - m_pr10_g
                    q_pr = (diff_pr / diff_pr.norm().clamp_min(1e-8)).unsqueeze(1)
                    fit_worlds_pr = sorted(
                        {traj_ids[i] for i in pos_plan_r4} & {traj_ids[i] for i in neg_plan_r10_pos0}
                    )
                    if len(fit_worlds_pr) >= 2:
                        sh_mids_pr = [
                            0.5 * (
                                X_all[[i for i in pos_plan_r4 if traj_ids[i] == w_r]].double().mean(dim=0)
                                + X_all[[i for i in neg_plan_r10_pos0 if traj_ids[i] == w_r]].double().mean(dim=0)
                            )
                            for w_r in fit_worlds_pr
                        ]
                        M_pr = torch.stack(sh_mids_pr, dim=0)
                        Mc_pr = M_pr - M_pr.mean(dim=0, keepdim=True)
                        Mc_pr = Mc_pr - (Mc_pr @ q_pr) @ q_pr.T
                        G_pr4 = (Mc_pr.T @ Mc_pr) / float(len(sh_mids_pr))

                gate_neg_pr4 = [
                    X_all[neg_plan_r10_pos0] if neg_plan_r10_pos0 else torch.zeros((0, d)),
                    X_all[neg_plan_int],
                ]
                up_neg_pr4 = gate_neg_pr4
                within_pr4 = [Xp_pr4_clean] + ([X_all[neg_plan_r10_pos0]] if len(neg_plan_r10_pos0) > 1 else [])
                k_pr4 = _cap_subcones_for_bank("ModePlan:Result", 1, 2)
                pr4_pairs = _solve_two_factor_span_diode(
                    Xp_pr4_cursor,
                    gate_neg_pr4,
                    up_neg_pr4,
                    within_pr4,
                    Xp_up_ref=Xp_pr4_clean,
                    Xp_cal_ref=Xp_pr4_clean,
                    G_pair=G_pr4,
                    max_subcones=k_pr4,
                    min_internal_cos=0.88,
                    min_cluster_size=2,
                    g_pos=6.2,
                    g_neg_per_block=[-8.0, -9.6],
                    pos_weight=280.0,
                    neg_weight=280.0,
                    within_weight=60.0,
                    pair_weight=900.0 if G_pr4 is not None else 0.0,
                    lam_gate=120.0 if Xp_pr4_clean.shape[0] >= 8 else 50.0,
                    lam_up=150.0 if Xp_pr4_clean.shape[0] >= 8 else 60.0,
                    irls_steps=9,
                )
                sw_pr4 = float(plan_r4_spec.get("suppress_weight", 0.88))
                d_raw_pr4 = v_prom_pr4 - sw_pr4 * torch.stack(supp_vs_pr4, dim=0).mean(dim=0)
                d_pr4 = project_out_downstream_anti_echo(
                    d_raw_pr4 / d_raw_pr4.norm().clamp_min(1e-8),
                    R_all[pos_plan_r4] if R_all is not None else None,
                    anti_echo_blk,
                    rms_norm_eps=rms_norm_eps,
                )
                wd_pr4 = float(plan_r4_spec.get("base_amp", 2.35)) * wd_pou_gain * eff_scale * d_pr4
                compiled_pos_rows_by_bank.setdefault("ModePlan:Result", set()).update(pos_plan_r4)
                compiled_neg_rows_by_bank.setdefault("ModePlan:Result", set()).update(
                    neg_plan_r10_pos0 + neg_plan_int
                )
                for wg_pr4, wu_pr4 in pr4_pairs:
                    cur_lo_pr4 = _alloc_payload_slot_pair("ModePlan:Result")
                    banks_out.setdefault("ModePlan:Result", {}).setdefault(str(layer), []).append({
                        "slot_lo": int(cur_lo_pr4),
                        "slot_hi": int(cur_lo_pr4 + 2),
                        "w_gate": torch.stack([wg_pr4, wg_pr4], dim=0).tolist(),
                        "w_up": torch.stack([wu_pr4, wu_pr4], dim=0).tolist(),
                        "w_down": torch.stack([0.5 * wd_pr4, 0.5 * wd_pr4], dim=1).tolist(),
                    })

    plan_probe_dot_pos_set: set[int] = set()
    for ob_scan in meta["obligations"]:
        if ob_scan.get("obligation_id") == "plan_probe_close_0_198":
            plan_probe_dot_pos_set.update(
                i for i in ob_scan.get("positive_prompt_indices", [])
                if fit_trajs is None or traj_ids[i] in fit_trajs
            )

    newline_family_set = {int(t) for t in period_plan.get("newline_family_token_ids", [198, 271, 695])}
    promote_period_tid = int(period_plan.get("promote_token_id", 198))
    mgr_sub_scale = float(period_plan.get("manager_subtract_scale", 0.92))
    period_base_amp = float(period_plan.get("base_amp", 3.40))

    # Pre-solve shared sentence-period (`ModePlan:*`) and SQL/prose closer (`ModePayload:*`)
    # cursor gates strictly over `fit_trajs` so sparse modes (`Ask`, `Abstain`) inherit full
    # multilingual punctuation coverage while keeping mode-specific `w_down` readouts!
    plan_close_suffix = f"_close_0_{promote_period_tid}"
    plan_close_obs = [
        ob_c for ob_c in meta["obligations"]
        if ob_c.get("bank_name", "").startswith("ModePlan:")
        and ob_c.get("obligation_id", "").endswith(plan_close_suffix)
    ]
    pooled_plan_pos = sorted({
        i for ob_c in plan_close_obs
        for i in ob_c.get("positive_prompt_indices", [])
        if fit_trajs is None or traj_ids[i] in fit_trajs
    })
    pooled_plan_neg = sorted({
        i for ob_c in plan_close_obs
        for i in ob_c.get("negative_prompt_indices", [])
        if fit_trajs is None or traj_ids[i] in fit_trajs
    })
    cached_plan_close_by_k: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {}

    sql_close_ids = {"payload_probe_close_0_198", "payload_read_close_0_198", "payload_write_close_0_198"}
    prose_close_ids = {"payload_ask_close_0_198", "payload_abstain_close_0_198"}
    pooled_closer_groups: Dict[str, Tuple[List[int], List[int]]] = {}
    for grp_key, grp_set in (("sql", sql_close_ids), ("prose", prose_close_ids)):
        grp_obs = [ob_c for ob_c in meta["obligations"] if ob_c.get("obligation_id") in grp_set]
        if len(grp_obs) >= 2:
            gp_idx = sorted({
                i for ob_c in grp_obs
                for i in ob_c.get("positive_prompt_indices", [])
                if fit_trajs is None or traj_ids[i] in fit_trajs
            })
            gn_idx = sorted({
                i for ob_c in grp_obs
                for i in ob_c.get("negative_prompt_indices", [])
                if fit_trajs is None or traj_ids[i] in fit_trajs
            })
            if gp_idx and gn_idx:
                pooled_closer_groups[grp_key] = (gp_idx, gn_idx)
    cached_closer_pairs: Dict[Tuple[str, int], List[Tuple[torch.Tensor, torch.Tensor]]] = {}

    # Pre-index `ModePayload:Write` DML verb openers (`8966`, `12334`, `14011`) in `fit_trajs`
    # for zero-canyon Cursor-Gate ⊗ Linear-Up Verb Decoding:
    write_opener_obs = [
        ob_w for ob_w in meta["obligations"]
        if ob_w.get("bank_name") == "ModePayload:Write"
        and ob_w.get("obligation_id", "").startswith("payload_write_opener_")
    ]
    write_opener_fit_by_id: Dict[str, List[int]] = {}
    write_opener_clean_by_id: Dict[str, List[int]] = {}
    write_opener_u_by_id: Dict[str, torch.Tensor] = {}
    for ob_w in write_opener_obs:
        wid = ob_w["obligation_id"]
        rc_w = ob_w.get("readout_contrast") or {}
        prom_w = rc_w.get("promote_token_ids") or []
        if prom_w:
            v_w = _tok_eff(int(prom_w[0]))
            if v_w is not None:
                write_opener_u_by_id[wid] = v_w
    for ob_w in write_opener_obs:
        wid = ob_w["obligation_id"]
        pf_w = [
            i for i in ob_w.get("positive_prompt_indices", [])
            if fit_trajs is None or traj_ids[i] in fit_trajs
        ]
        write_opener_fit_by_id[wid] = pf_w
        if R_all is not None and wid in write_opener_u_by_id and len(write_opener_u_by_id) >= 2:
            clean_w = []
            for idx_w in pf_w:
                h_w = R_all[idx_w].float()
                h_wn = h_w / h_w.pow(2).mean().add(rms_norm_eps).sqrt()
                my_sc = float((h_wn @ write_opener_u_by_id[wid]).item())
                oth_sc = max(
                    float((h_wn @ u_oth).item())
                    for ow_id, u_oth in write_opener_u_by_id.items()
                    if ow_id != wid
                )
                if my_sc >= oth_sc - 0.35:
                    clean_w.append(idx_w)
            write_opener_clean_by_id[wid] = clean_w if len(clean_w) >= 3 else pf_w
        else:
            write_opener_clean_by_id[wid] = pf_w
    all_write_opener_fit_set = {i for rows_w in write_opener_fit_by_id.values() for i in rows_w}

    processed_by_bank: Dict[str, int] = {}

    for ob in meta["obligations"]:
        bank_name = ob["bank_name"]
        if router_only or bank_name == "OrientTrunk":
            continue
        rid = ob["obligation_id"]

        if bank_name.startswith("ModePlan:"):
            if rid in step0_ob_specs:
                if not enable_plan_inspect_coathook:
                    continue
                processed_by_bank[bank_name] = processed_by_bank.get(bank_name, 0) + 1
                rem_in_bank = len(non_orient_obs_by_bank.get(bank_name, [])) - processed_by_bank[bank_name]
                sp_cfg = step0_ob_specs[rid]
                pos_idx = [i for i in ob["positive_prompt_indices"] if fit_trajs is None or traj_ids[i] in fit_trajs]
                neg_idx_raw = [i for i in ob["negative_prompt_indices"] if fit_trajs is None or traj_ids[i] in fit_trajs]
                neg_idx = sorted(set(neg_idx_raw) | (plan_probe_dot_pos_set - set(pos_idx)))
                if not pos_idx or not neg_idx:
                    continue
                Xp_pl = X_all[pos_idx]
                if len(row_banks) == n_rows:
                    neg_s0 = [i for i in neg_idx if i > 0 and row_banks[i - 1] != bank_name]
                    neg_s0_set = set(neg_s0)
                    neg_int = [i for i in neg_idx if i not in neg_s0_set]
                else:
                    neg_s0, neg_int = [], neg_idx
                gate_blks_pl = (
                    [X_all[neg_s0], X_all[neg_int]] if (neg_s0 and neg_int) else [X_all[neg_idx]]
                )
                g_negs_pl = [-2.0, -9.5] if (neg_s0 and neg_int) else [-9.2]
                k_pl = _cap_subcones_for_bank(bank_name, rem_in_bank, 2)
                pl_pairs = _solve_two_factor_span_diode(
                    Xp_pl,
                    gate_blks_pl,
                    gate_blks_pl,
                    [Xp_pl],
                    max_subcones=k_pl,
                    min_internal_cos=0.80,
                    min_cluster_size=2,
                    g_pos=5.8,
                    g_neg_per_block=g_negs_pl,
                    pos_weight=260.0,
                    neg_weight=240.0,
                    within_weight=35.0,
                    lam_gate=100.0 if Xp_pl.shape[0] >= 8 else 50.0,
                    lam_up=150.0 if Xp_pl.shape[0] >= 8 else 50.0,
                )
                d_pl = project_out_downstream_anti_echo(
                    resolve_obligation_readout_unit(
                        ob,
                        geom,
                        mode_readout_mixes,
                        traj_ids=traj_ids,
                        fit_trajs=fit_trajs,
                        meta=meta,
                        model=model,
                    ),
                    R_all[pos_idx] if R_all is not None else None,
                    anti_echo_blk,
                    rms_norm_eps=rms_norm_eps,
                )
                wd_pl = float(sp_cfg["base_amp"]) * wd_pou_gain * eff_scale * d_pl
                compiled_pos_rows_by_bank.setdefault(bank_name, set()).update(pos_idx)
                compiled_neg_rows_by_bank.setdefault(bank_name, set()).update(neg_idx)
                for wg_pl, wu_pl in pl_pairs:
                    cur_lo = _alloc_payload_slot_pair(bank_name)
                    banks_out.setdefault(bank_name, {}).setdefault(str(layer), []).append({
                        "slot_lo": int(cur_lo),
                        "slot_hi": int(cur_lo + 2),
                        "w_gate": torch.stack([wg_pl, wg_pl], dim=0).tolist(),
                        "w_up": torch.stack([wu_pl, wu_pl], dim=0).tolist(),
                        "w_down": torch.stack([0.5 * wd_pl, 0.5 * wd_pl], dim=1).tolist(),
                    })
                continue

            if rid.endswith(plan_close_suffix) and include_mode_plan:
                processed_by_bank[bank_name] = processed_by_bank.get(bank_name, 0) + 1
                rem_in_bank = len(non_orient_obs_by_bank.get(bank_name, [])) - processed_by_bank[bank_name]
                pos_idx = [i for i in ob["positive_prompt_indices"] if fit_trajs is None or traj_ids[i] in fit_trajs]
                neg_idx = [i for i in ob["negative_prompt_indices"] if fit_trajs is None or traj_ids[i] in fit_trajs]
                v_nl = _tok_eff(promote_period_tid)
                if not pos_idx or not neg_idx or v_nl is None:
                    continue
                eff_pos_dot = pooled_plan_pos if len(pooled_plan_pos) >= len(pos_idx) else pos_idx
                eff_neg_dot = pooled_plan_neg if len(pooled_plan_neg) >= len(neg_idx) else neg_idx
                k_dot = _cap_subcones_for_bank(
                    bank_name, rem_in_bank, 5 if len(eff_pos_dot) >= 32 else 1
                )
                if k_dot not in cached_plan_close_by_k:
                    Xp_dot = X_all[eff_pos_dot]
                    Xn_nondot = X_all[eff_neg_dot]
                    is_large_plan = Xp_dot.shape[0] >= 32
                    is_narrow_stream = d <= 1280
                    cached_plan_close_by_k[k_dot] = _solve_two_factor_span_diode(
                        Xp_dot,
                        [Xn_nondot],
                        [Xn_nondot],
                        [Xp_dot] if (not is_large_plan or is_narrow_stream) else [],
                        max_subcones=k_dot,
                        min_internal_cos=0.62 if is_large_plan else 0.85,
                        min_cluster_size=1,
                        center_subcone_mean=is_large_plan,
                        g_pos=7.0 if is_large_plan else 4.6,
                        g_neg_per_block=[-9.2],
                        pos_weight=340.0 if is_large_plan else 160.0,
                        neg_weight=280.0 if is_large_plan else 180.0,
                        within_weight=20.0,
                        lam_gate=(65.0 if is_narrow_stream else 6.0) if is_large_plan else 45.0,
                        lam_up=65.0 if is_large_plan else 50.0,
                        irls_steps=9 if is_large_plan else 6,
                    )
                dot_pairs = cached_plan_close_by_k[k_dot]
                # Each harvested occurrence contributes one competitor readout.
                # Filter `competitor_by_row` by `fit_trajs` before falling back to `suppress_token_ids`.
                contrast = ob["readout_contrast"]
                comp_map = ob.get("competitor_by_row")
                if comp_map is None:
                    comp_map = contrast.get("competitor_by_row")
                if comp_map:
                    counts = Counter(
                        int(token)
                        for row, token in comp_map.items()
                        if fit_trajs is None or (0 <= int(row) < len(traj_ids) and traj_ids[int(row)] in fit_trajs)
                    )
                else:
                    counts = Counter(int(t) for t in (contrast.get("suppress_token_ids") or []))
                vectors = [(count, _tok_eff(int(tid))) for tid, count in counts.items()
                           if int(tid) not in newline_family_set]
                vectors = [(count, vec) for count, vec in vectors if vec is not None]
                if not vectors:
                    continue
                total = sum(count for count, _ in vectors)
                v_mgr = sum((count / total) * vec for count, vec in vectors)
                d_dot = v_nl - mgr_sub_scale * v_mgr
                d_dot = project_out_downstream_anti_echo(
                    d_dot / d_dot.norm().clamp_min(1e-8),
                    R_all[pos_idx] if R_all is not None else None,
                    anti_echo_blk,
                    step_frac=0.32,
                    max_suppressors=32,
                    passes=3,
                    rms_norm_eps=rms_norm_eps,
                )
                wd_dot = period_base_amp * wd_pou_gain * eff_scale * d_dot
                compiled_pos_rows_by_bank.setdefault(bank_name, set()).update(pos_idx)
                compiled_neg_rows_by_bank.setdefault(bank_name, set()).update(neg_idx)
                for wg_dot, wu_dot in dot_pairs:
                    cur_lo = _alloc_payload_slot_pair(bank_name)
                    banks_out.setdefault(bank_name, {}).setdefault(str(layer), []).append({
                        "slot_lo": int(cur_lo),
                        "slot_hi": int(cur_lo + 2),
                        "w_gate": torch.stack([wg_dot, wg_dot], dim=0).tolist(),
                        "w_up": torch.stack([wu_dot, wu_dot], dim=0).tolist(),
                        "w_down": torch.stack([0.5 * wd_dot, 0.5 * wd_dot], dim=1).tolist(),
                    })
                continue
            continue

        if bank_name.startswith("ModePayload:") and "_close_0_" in rid and not eff_include_closers:
            continue

        processed_by_bank[bank_name] = processed_by_bank.get(bank_name, 0) + 1
        rem_in_bank = len(non_orient_obs_by_bank.get(bank_name, [])) - processed_by_bank[bank_name]
        pos_idx = [i for i in ob["positive_prompt_indices"] if fit_trajs is None or traj_ids[i] in fit_trajs]
        neg_idx = [i for i in ob["negative_prompt_indices"] if fit_trajs is None or traj_ids[i] in fit_trajs]
        bg_idx = [i for i in ob["background_prompt_indices"] if fit_trajs is None or traj_ids[i] in fit_trajs]
        if not pos_idx:
            continue

        d_unit = project_out_downstream_anti_echo(
            resolve_obligation_readout_unit(
                ob,
                geom,
                mode_readout_mixes,
                traj_ids=traj_ids,
                fit_trajs=fit_trajs,
                meta=meta,
                model=model,
            ),
            R_all[pos_idx] if R_all is not None else None,
            anti_echo_blk,
            rms_norm_eps=rms_norm_eps,
        )

        if rid in write_opener_fit_by_id and neg_idx:
            # Cursor-Gate ⊗ Linear-Up Verb Decoder (`0` `-8.0` sibling canyons!):
            # `w_gate` fires strictly on `<sql>\n` (`pos = 0`) and clamps `lo + 1 .. hi` interior SQL
            # tokens (`<= -9.5`), while `w_up` cleanly selects the target DML verb (`Xp_clean -> +1`,
            # `X_sib_clean -> 0`, `X_interior -> 0`) without `-1.28` `SiLU` trough inversion!
            int_neg_w = [i for i in neg_idx if i not in all_write_opener_fit_set]
            sib_clean_w = [
                i for ow_id, rows_c in write_opener_clean_by_id.items()
                if ow_id != rid
                for i in rows_c
            ]
            Xp_w = X_all[pos_idx]
            Xp_w_clean = X_all[write_opener_clean_by_id.get(rid, pos_idx)]
            gate_negs_w = [X_all[int_neg_w]] if int_neg_w else [X_all[neg_idx]]
            up_negs_w = (
                [X_all[sib_clean_w], X_all[int_neg_w]]
                if (sib_clean_w and int_neg_w)
                else gate_negs_w
            )
            k_w = _cap_subcones_for_bank(bank_name, rem_in_bank, 2)
            pay_pairs = _solve_two_factor_span_diode(
                Xp_w,
                gate_negs_w,
                up_negs_w,
                [Xp_w_clean],
                Xp_up_ref=Xp_w_clean,
                Xp_cal_ref=Xp_w_clean,
                max_subcones=k_w,
                min_internal_cos=0.88,
                min_cluster_size=2,
                g_pos=5.8,
                g_neg_per_block=[-9.5],
                pos_weight=260.0,
                neg_weight=260.0,
                within_weight=35.0,
                lam_gate=95.0 if Xp_w.shape[0] >= 6 else 50.0,
                lam_up=150.0 if Xp_w.shape[0] >= 6 else 55.0,
            )
        elif rid in sql_close_ids and "sql" in pooled_closer_groups:
            gp_s, gn_s = pooled_closer_groups["sql"]
            k_s = _cap_subcones_for_bank(bank_name, rem_in_bank, 2)
            if ("sql", k_s) not in cached_closer_pairs:
                cached_closer_pairs[("sql", k_s)] = _solve_two_factor_span_diode(
                    X_all[gp_s],
                    [X_all[gn_s]],
                    [X_all[gn_s]],
                    [X_all[gp_s]],
                    max_subcones=k_s,
                    min_internal_cos=0.75,
                    min_cluster_size=1,
                    g_pos=6.0,
                    g_neg_per_block=[-9.5],
                    pos_weight=260.0,
                    neg_weight=260.0,
                    within_weight=25.0,
                    lam_gate=80.0,
                    lam_up=140.0,
                )
            pay_pairs = cached_closer_pairs[("sql", k_s)]
        elif rid in prose_close_ids and "prose" in pooled_closer_groups:
            gp_p, gn_p = pooled_closer_groups["prose"]
            k_p = _cap_subcones_for_bank(bank_name, rem_in_bank, 2)
            if ("prose", k_p) not in cached_closer_pairs:
                cached_closer_pairs[("prose", k_p)] = _solve_two_factor_span_diode(
                    X_all[gp_p],
                    [X_all[gn_p]],
                    [X_all[gn_p]],
                    [X_all[gp_p]],
                    max_subcones=k_p,
                    min_internal_cos=0.75,
                    min_cluster_size=1,
                    g_pos=6.0,
                    g_neg_per_block=[-9.5],
                    pos_weight=260.0,
                    neg_weight=260.0,
                    within_weight=25.0,
                    lam_gate=80.0,
                    lam_up=140.0,
                )
            pay_pairs = cached_closer_pairs[("prose", k_p)]
        else:
            Xp = X_all[pos_idx]
            Xn = X_all[neg_idx] if neg_idx else torch.zeros((0, d))
            Xb = X_all[bg_idx] if bg_idx else torch.zeros((0, d))
            negs_gen = [blk for blk in (Xn, Xb) if blk.shape[0] > 0]
            k_gen = _cap_subcones_for_bank(bank_name, rem_in_bank, 2 if Xp.shape[0] >= 8 else 1)
            pay_pairs = _solve_two_factor_span_diode(
                Xp,
                negs_gen,
                negs_gen,
                [Xp],
                max_subcones=k_gen,
                min_internal_cos=0.82,
                min_cluster_size=1,
                g_pos=5.6 if Xp.shape[0] >= 6 else 4.2,
                g_neg_per_block=[-9.2] * len(negs_gen),
                pos_weight=max(pos_weight, 220.0),
                neg_weight=max(neg_weight, 220.0),
                within_weight=within_weight,
                lam_gate=lam,
                lam_up=max(lam, 80.0),
            )

        net_wd = eff_payload_base_beta * wd_pou_gain * eff_scale * d_unit
        compiled_pos_rows_by_bank.setdefault(bank_name, set()).update(pos_idx)
        compiled_neg_rows_by_bank.setdefault(bank_name, set()).update(neg_idx + bg_idx)
        for wg, wu in pay_pairs:
            cur_lo = _alloc_payload_slot_pair(bank_name)
            banks_out.setdefault(bank_name, {}).setdefault(str(layer), []).append({
                "slot_lo": int(cur_lo),
                "slot_hi": int(cur_lo + 2),
                "w_gate": torch.stack([wg, wg], dim=0).tolist(),
                "w_up": torch.stack([wu, wu], dim=0).tolist(),
                "w_down": torch.stack([0.5 * net_wd, 0.5 * net_wd], dim=1).tolist(),
            })

    orient_pos_fit_all = {
        int(i)
        for ob in orient_obs
        for i in ob.get("positive_prompt_indices", [])
        if fit_trajs is None or traj_ids[int(i)] in fit_trajs
    }
    orient_bg_fit_all = sorted(
        {
            int(i)
            for ob in orient_obs
            for i in ob.get("background_prompt_indices", [])
            if fit_trajs is None or traj_ids[int(i)] in fit_trajs
        }
        - orient_pos_fit_all
    )
    neg_indices_by_bank_compile: Dict[str, List[int]] = {}
    pos0_indices_by_bank_compile: Dict[str, List[int]] = {}
    if "OrientTrunk" in banks_out:
        if orient_bg_fit_all:
            neg_indices_by_bank_compile["OrientTrunk"] = orient_bg_fit_all
            pos0_indices_by_bank_compile["OrientTrunk"] = [orient_bg_fit_all[0]]
        else:
            pos0_indices_by_bank_compile["OrientTrunk"] = []
    for bname_g in sorted(banks_out.keys()):
        if bname_g == "OrientTrunk":
            continue
        pure_negs_g = sorted(
            compiled_neg_rows_by_bank.get(bname_g, set()) - compiled_pos_rows_by_bank.get(bname_g, set())
        )
        if pure_negs_g:
            neg_indices_by_bank_compile[bname_g] = pure_negs_g
        pos0_indices_by_bank_compile[bname_g] = [orient_bg_fit_all[0]] if orient_bg_fit_all else []

    eff_neg_ceiling = (
        float(max_neg_bf16_write_l2)
        if max_neg_bf16_write_l2 is not None
        else 0.65 * max(1.0, float(eff_scale), float(eff_aux_scale))
    )
    resolved_probe_ids: Optional[List[int]] = None
    if probe_token_ids is not None:
        resolved_probe_ids = [int(t) for t in probe_token_ids]
    elif model is not None:
        lang_cfg_m = _resolve_language_config(model)
        v_sz = int(getattr(lang_cfg_m, "vocab_size", 0) or 16)
        if tokenizer is not None and hasattr(tokenizer, "encode"):
            try:
                enc_p = tokenizer.encode(
                    "<|im_start|>user\nInspect schema.<|im_end|>\n<|im_start|>assistant\n<think>\n[MODE:",
                    add_special_tokens=False,
                )
                if enc_p:
                    resolved_probe_ids = [int(t) % max(1, v_sz) for t in enc_p[:16]]
            except Exception:
                resolved_probe_ids = None
        if not resolved_probe_ids:
            row_tids = meta.get("capture_row_token_ids") or meta.get("row_token_ids") or []
            cand_tids = [int(t) for t in row_tids[:8] if 0 <= int(t) < v_sz]
            resolved_probe_ids = cand_tids if cand_tids else [min(1, v_sz - 1), min(2, v_sz - 1), min(3, v_sz - 1)]

    bf16_guard_receipt = verify_deployed_bf16_bank_guard(
        banks_out,
        tensors,
        neg_indices_by_bank=neg_indices_by_bank_compile,
        max_neg_bf16_write_l2=eff_neg_ceiling,
        effective_activations_by_bank={"OrientTrunk": {str(layer): X_all_eff}},
        pos0_indices_by_bank=pos0_indices_by_bank_compile,
        model=model,
        probe_token_ids=resolved_probe_ids,
    )

    manifest_header: Dict[str, Any] = {
        "model_family": meta["model_family"],
        "checkpoint_revision": meta.get("checkpoint_revision"),
        "capture_sha256": capture_sha256,
        "rmsnorm_convention": rmsnorm_conv,
        "rms_norm_eps": rms_norm_eps,
        "sidecar_bytes_sha256": opened_sidecar_sha,
        "bf16_guard_receipt": {
            "dtype": bf16_guard_receipt["dtype"],
            "total_columns_checked": bf16_guard_receipt["total_columns_checked"],
            "unhooked_forward_verified": bf16_guard_receipt["unhooked_forward_verified"],
            "recursive_hook_count_after": bf16_guard_receipt["recursive_hook_count_after"],
        },
    }

    manifest: Dict[str, Any] = {
        "header": manifest_header,
        "model_id": meta["model_family"],
        "base_intermediate_size": base_m,
        "widened_slots": widened_cap,
        "banks": banks_out,
    }

    if out_cartridge_path is not None:
        out_p = Path(out_cartridge_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(manifest), encoding="utf-8")

    return {
        "manifest": manifest,
        "bf16_guard_receipt": bf16_guard_receipt,
        "sidecar_bytes_sha256": opened_sidecar_sha,
        "scale_tier": plan.get("scale_tier"),
        "width_scale": width_scale,
        "diagnostics": rule_diagnostics,
        "coaxial_l15_metrics": coaxial_metrics,
        "bridge_fitted": bool(carrier_by_rule),
        "orient_slots_used": orient_slot_cursor - base_m,
        "n_trajectories": max(traj_ids) + 1 if traj_ids else 0,
        "n_stage_pairs_whitened": n_stage_pairs,
    }


def evaluate_existing_cartridge_on_split(
    cartridge_dict: Dict[str, Any],
    meta: Dict[str, Any],
    X_all: torch.Tensor,
    traj_ids: Sequence[int],
    target_trajs: set[int],
    *,
    tensors: Optional[Dict[str, torch.Tensor]] = None,
    model: Optional[nn.Module] = None,
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    banks = cartridge_dict.get("banks") or {}
    obligations = meta.get("obligations") or []
    if not obligations or not banks:
        return out

    n_rows, d = int(X_all.shape[0]), int(X_all.shape[1])
    geom = meta.get("compiler_weight_geometry") or {}
    mode_readout_mixes = (
        _try_peek_sql_circuit_plan(meta.get("lowered_circuit_plan"))
        .get("orient_router", {})
        .get("mode_readout_mixes")
        or {}
    )
    fit_ref_trajs = set(traj_ids) - set(target_trajs)

    def _lookup_tensor(key: str, section: str, layer_key: str) -> Optional[torch.Tensor]:
        if tensors is not None and key in tensors:
            return tensors[key]
        raw_sec = (meta.get(section) or {}).get(layer_key)
        if raw_sec is not None:
            return torch.tensor(raw_sec, dtype=torch.float32)
        return None

    orient_layers = banks.get("OrientTrunk") or {}
    orient_obs_layers = [int(ob["layer"]) for ob in obligations if ob.get("bank_name") == "OrientTrunk"]
    target_layer = orient_obs_layers[0] if orient_obs_layers else int(obligations[0]["layer"])

    X_orient_eval = X_all
    aux_layer_entries: List[Tuple[int, List[Dict[str, Any]]]] = sorted(
        [
            (int(lk), list(ents))
            for lk, ents in orient_layers.items()
            if str(lk).isdigit() and int(lk) < target_layer and ents
        ],
        key=lambda kv: kv[0],
    )
    if aux_layer_entries:
        R_dst = _lookup_tensor(f"residuals.{target_layer}", "residuals", str(target_layer))
        if R_dst is not None and R_dst.shape == X_all.shape:
            with torch.no_grad():
                dh_total = torch.zeros_like(R_dst, dtype=torch.float32)
                applied_any = False
                for aux_l, ents_aux in aux_layer_entries:
                    X_aux = _lookup_tensor(f"activations.{aux_l}", "activations", str(aux_l))
                    if X_aux is None or X_aux.shape != X_all.shape:
                        continue
                    wg_a = torch.cat([torch.tensor(e["w_gate"], dtype=torch.float32) for e in ents_aux], dim=0)
                    wu_a = torch.cat([torch.tensor(e["w_up"], dtype=torch.float32) for e in ents_aux], dim=0)
                    wd_a = torch.cat([torch.tensor(e["w_down"], dtype=torch.float32) for e in ents_aux], dim=1)
                    for ch_lo in range(0, n_rows, 16384):
                        ch_hi = min(n_rows, ch_lo + 16384)
                        xa_ch = X_aux[ch_lo:ch_hi].float()
                        dh_total[ch_lo:ch_hi] += (F.silu(xa_ch @ wg_a.T) * (xa_ch @ wu_a.T)) @ wd_a.T
                    applied_any = True
                if applied_any:
                    _, eval_eps = _resolve_rmsnorm_convention_and_eps(meta=meta, geom=geom, model=model)
                    gamma_dst = _resolve_gamma_dst(meta, target_layer, d, model=model)
                    eff_chunks: List[torch.Tensor] = []
                    for ch_lo in range(0, n_rows, 16384):
                        ch_hi = min(n_rows, ch_lo + 16384)
                        h_ch = R_dst[ch_lo:ch_hi].float() + dh_total[ch_lo:ch_hi]
                        rms_ch = h_ch.pow(2).mean(dim=-1, keepdim=True).add(eval_eps).sqrt()
                        eff_chunks.append((h_ch / rms_ch) * gamma_dst.unsqueeze(0))
                    X_orient_eval = torch.cat(eff_chunks, dim=0)

    def _safe_readout(ob_item: Dict[str, Any]) -> Optional[torch.Tensor]:
        try:
            return resolve_obligation_readout_unit(
                ob_item,
                geom,
                mode_readout_mixes,
                traj_ids=traj_ids,
                fit_trajs=fit_ref_trajs if fit_ref_trajs else None,
                meta=meta,
                model=model,
            )
        except Exception:
            return None

    obs_by_bank_layer: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for ob in obligations:
        obs_by_bank_layer.setdefault((ob["bank_name"], str(ob["layer"])), []).append(ob)

    for (bname, l_str), bank_obs in obs_by_bank_layer.items():
        raw_entries = (banks.get(bname) or {}).get(l_str) or []
        if not raw_entries:
            continue
        entries_sorted = sorted(raw_entries, key=lambda e: (int(e["slot_lo"]), int(e["slot_hi"])))
        looked_x = _lookup_tensor(f"activations.{l_str}", "activations", l_str)
        X_layer = (
            X_orient_eval
            if (bname == "OrientTrunk" and int(l_str) == target_layer)
            else (looked_x if looked_x is not None else X_all)
        )

        matched_by_ob: Dict[str, List[Dict[str, Any]]] = {}
        if any("obligation_id" in e for e in entries_sorted):
            for ob in bank_obs:
                oid = ob["obligation_id"]
                matched_by_ob[oid] = [e for e in entries_sorted if e.get("obligation_id") == oid]
        elif len(entries_sorted) == len(bank_obs):
            exact_hits = [
                [
                    e
                    for e in entries_sorted
                    if int(e["slot_lo"]) == int(ob["slot_lo"]) and int(e["slot_hi"]) == int(ob["slot_hi"])
                ]
                for ob in bank_obs
            ]
            if all(len(m) == 1 for m in exact_hits):
                for ob, m in zip(bank_obs, exact_hits):
                    matched_by_ob[ob["obligation_id"]] = m
            else:
                for ob, e in zip(bank_obs, entries_sorted):
                    matched_by_ob[ob["obligation_id"]] = [e]
        else:
            wd_units = [
                F.normalize(torch.tensor(e["w_down"], dtype=torch.float32).sum(dim=1), dim=0)
                for e in entries_sorted
            ]
            d_obs = [_safe_readout(ob) for ob in bank_obs]

            runs: List[List[Dict[str, Any]]] = []
            run_wds: List[torch.Tensor] = []
            for e, w_u in zip(entries_sorted, wd_units):
                if not runs or float(torch.dot(w_u, run_wds[-1]).item()) < 0.9999:
                    runs.append([e])
                    run_wds.append(w_u)
                else:
                    runs[-1].append(e)

            if len(runs) == len(bank_obs) and all(
                d_ob is None or float(torch.dot(r_w, d_ob).item()) > 0.20
                for r_w, d_ob in zip(run_wds, d_obs)
            ):
                for ob, r_ents in zip(bank_obs, runs):
                    matched_by_ob[ob["obligation_id"]] = r_ents
            else:
                E_cnt, M_cnt = len(entries_sorted), len(bank_obs)
                score_mat = torch.full((E_cnt, M_cnt), -1e9, dtype=torch.float64)
                wgs = [torch.tensor(e["w_gate"], dtype=torch.float32)[0] for e in entries_sorted]
                wus = [
                    F.normalize(torch.tensor(e["w_up"], dtype=torch.float32)[0], dim=0)
                    for e in entries_sorted
                ]
                for k_idx, (ob, d_ob) in enumerate(zip(bank_obs, d_obs)):
                    ref_rows = [
                        r for r in ob.get("positive_prompt_indices", [])
                        if not fit_ref_trajs or traj_ids[r] in fit_ref_trajs
                    ] or list(ob.get("positive_prompt_indices", []))
                    X_ref = X_layer[ref_rows].float() if ref_rows else None
                    X_ref_n = F.normalize(X_ref, dim=-1) if (X_ref is not None and X_ref.shape[0] > 0) else None
                    for i_idx in range(E_cnt):
                        cos_w = float(torch.dot(wd_units[i_idx], d_ob).item()) if d_ob is not None else 1.0
                        if d_ob is not None and cos_w <= 0.20:
                            continue
                        sc = 10.0 * cos_w
                        if X_ref is not None and X_ref.shape[0] > 0:
                            sc += float((X_ref @ wgs[i_idx]).max().item())
                            if X_ref_n is not None:
                                sc += 2.0 * float((X_ref_n @ wus[i_idx]).max().item())
                        score_mat[i_idx, k_idx] = sc

                if E_cnt >= M_cnt:
                    dp = torch.full((E_cnt, M_cnt), -1e18, dtype=torch.float64)
                    parent = torch.zeros((E_cnt, M_cnt), dtype=torch.long)
                    if float(score_mat[0, 0].item()) > -1e8:
                        dp[0, 0] = score_mat[0, 0]
                    for i_idx in range(1, E_cnt):
                        for k_idx in range(min(i_idx + 1, M_cnt)):
                            if float(score_mat[i_idx, k_idx].item()) <= -1e8:
                                continue
                            stay = float(dp[i_idx - 1, k_idx].item())
                            step = float(dp[i_idx - 1, k_idx - 1].item()) if k_idx > 0 else -1e18
                            if stay >= step and stay > -1e17:
                                dp[i_idx, k_idx] = stay + score_mat[i_idx, k_idx]
                                parent[i_idx, k_idx] = k_idx
                            elif step > -1e17:
                                dp[i_idx, k_idx] = step + score_mat[i_idx, k_idx]
                                parent[i_idx, k_idx] = k_idx - 1
                    if float(dp[E_cnt - 1, M_cnt - 1].item()) > -1e17:
                        assign = [0] * E_cnt
                        cur_k = M_cnt - 1
                        for i_idx in range(E_cnt - 1, -1, -1):
                            assign[i_idx] = cur_k
                            cur_k = int(parent[i_idx, cur_k].item())
                        for k_idx, ob in enumerate(bank_obs):
                            matched_by_ob[ob["obligation_id"]] = [
                                entries_sorted[i_idx] for i_idx in range(E_cnt) if assign[i_idx] == k_idx
                            ]

                if not matched_by_ob:
                    for i_idx, e in enumerate(entries_sorted):
                        best_k = int(score_mat[i_idx].argmax().item())
                        if float(score_mat[i_idx, best_k].item()) > -1e8:
                            oid = bank_obs[best_k]["obligation_id"]
                            matched_by_ob.setdefault(oid, []).append(e)

        for ob in bank_obs:
            oid = ob["obligation_id"]
            matched = matched_by_ob.get(oid) or []
            if not matched:
                continue
            g_pos_idx = [i for i in ob["positive_prompt_indices"] if traj_ids[i] in target_trajs]
            g_neg_idx = [i for i in ob["negative_prompt_indices"] if traj_ids[i] in target_trajs]
            out[oid] = {
                "guard_pos": evaluate_slot_entries_on_rows(
                    X_layer[g_pos_idx] if g_pos_idx else torch.zeros((0, d)), matched
                ),
                "guard_neg": evaluate_slot_entries_on_rows(
                    X_layer[g_neg_idx] if g_neg_idx else torch.zeros((0, d)), matched
                ),
            }
    return out


def render_fisher_vs_conic_diagnostics_figure(
    conic_guard_diag: Dict[str, Dict[str, Any]],
    fisher_no_pair_diag: Dict[str, Dict[str, Any]],
    fisher_pair_diag: Dict[str, Dict[str, Any]],
    out_png_path: str | Path,
    *,
    cv_label: str,
) -> Path:
    rules = [
        r for r in fisher_pair_diag
        if r.startswith("R") and fisher_pair_diag[r].get("guard_pos", {}).get("count", 0) > 0
    ]
    short_labels = [
        f"{r.split('_')[0]}_{'_'.join(r.split('_')[1:3])} (k={fisher_pair_diag[r].get('n_subcones', 1)})"
        for r in rules
    ]
    x = np.arange(len(rules))
    width = 0.26

    fig, axes = plt.subplots(3, 1, figsize=(15.5, 11.5), dpi=150, constrained_layout=True)

    ax = axes[0]
    c_gmin = [conic_guard_diag.get(r, {}).get("guard_pos", {}).get("gate_min", np.nan) for r in rules]
    np_gmin = [fisher_no_pair_diag.get(r, {}).get("guard_pos", {}).get("gate_min", np.nan) for r in rules]
    fp_gmin = [fisher_pair_diag.get(r, {}).get("guard_pos", {}).get("gate_min", np.nan) for r in rules]
    ax.bar(x - width, c_gmin, width, label="Rust Conic (in-sample ref)", color="#d95f02", alpha=0.75)
    ax.bar(x, np_gmin, width, label="Single-Cone Fisher (k=1)", color="#7570b3", alpha=0.88)
    ax.bar(x + width, fp_gmin, width, label=cv_label, color="#1b9e77", alpha=0.94)
    ax.axhline(0.0, color="#222222", linestyle="--", linewidth=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Held-Out Guard Pos Gate Min")
    ax.set_title("1. Out-of-Episode (`guard`) Union Positive Gate Min Across Sub-Cones")
    ax.legend(loc="lower right", ncol=2, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    ax2 = axes[1]
    c_nmax = [conic_guard_diag.get(r, {}).get("guard_neg", {}).get("gate_max", np.nan) for r in rules]
    np_nmax = [fisher_no_pair_diag.get(r, {}).get("guard_neg", {}).get("gate_max", np.nan) for r in rules]
    fp_nmax = [fisher_pair_diag.get(r, {}).get("guard_neg", {}).get("gate_max", np.nan) for r in rules]
    ax2.bar(x - width, c_nmax, width, label="Rust Conic (in-sample ref)", color="#d95f02", alpha=0.75)
    ax2.bar(x, np_nmax, width, label="Single-Cone Fisher (k=1)", color="#7570b3", alpha=0.88)
    ax2.bar(x + width, fp_nmax, width, label=cv_label, color="#1b9e77", alpha=0.94)
    ax2.axhline(0.0, color="#b2182b", linestyle="--", linewidth=1.1)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylabel("Held-Out Guard Neg Gate Max")
    ax2.set_title("2. Out-of-Episode (`guard`) Competitor Gate Max")
    ax2.legend(loc="upper right", ncol=2, fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)

    ax3 = axes[2]
    fp_wl2 = [fisher_pair_diag.get(r, {}).get("guard_pos", {}).get("write_l2_mean", 0.0) for r in rules]
    fp_nl2 = [fisher_pair_diag.get(r, {}).get("guard_neg", {}).get("write_l2_max", 0.0) for r in rules]
    ax3.bar(x, fp_wl2, 0.42, label="Pos ||Δh||_2 (mean)", color="#1b9e77", alpha=0.92)
    ax3.plot(x, fp_nl2, "o--", color="#b2182b", markersize=5.0, linewidth=1.5, label="Max Competitor Leak ||Δh||_2")
    ax3.set_xticks(x)
    ax3.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=8.5)
    ax3.set_ylabel("Residual Write ||Δh||_2")
    ax3.set_title("3. Out-of-Episode Signal vs Max Competitor Leakage `||Δh||_2`")
    ax3.legend(loc="upper right", fontsize=9)
    ax3.grid(axis="y", alpha=0.25)

    out_p = Path(out_png_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=150)
    plt.close(fig)
    return out_p
