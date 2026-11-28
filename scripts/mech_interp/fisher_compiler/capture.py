"""Validate circuit plans, hydrate sidecars and bind capture provenance."""
from __future__ import annotations

from .. import fisher_compiler as _pkg

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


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
                raise ValueError(_pkg.V2_CATEGORY_PLAN_VALUE_ERROR)
            if dom_tag == "sql" and not isinstance(dom.get("legacy_sql_plan"), dict) and "ribbon_bridge" not in plan:
                raise ValueError(_pkg.V2_CATEGORY_PLAN_VALUE_ERROR)
        elif isinstance(dom, str) and dom.strip().lower() not in ("", "sql"):
            raise ValueError(_pkg.V2_CATEGORY_PLAN_VALUE_ERROR)


def _unwrap_sql_circuit_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    """
    Unwrap `portia-circuit-plan-v2` SQL plans (`domain.legacy_sql_plan` / `domain_spec.legacy_sql_plan`
    when `domain == 'sql'`) into the v1 SQL ribbon dictionary, and fail closed with an actionable
    `ValueError` on `portia-circuit-plan-v2` category plans lacking `legacy_sql_plan` / `ribbon_bridge`.
    """
    if not isinstance(plan, dict):
        raise ValueError(f"Expected lowered circuit plan dict, got {type(plan).__name__}")
    schema_ver = plan.get("schema_version")
    if schema_ver is not None and schema_ver not in _pkg.SUPPORTED_CIRCUIT_PLAN_SCHEMAS:
        raise ValueError(
            f"Unsupported circuit plan schema_version={schema_ver!r}; "
            f"supported={sorted(_pkg.SUPPORTED_CIRCUIT_PLAN_SCHEMAS)}"
        )
    _pkg._reject_explicit_non_sql_v2_domain(plan)
    if schema_ver != "portia-circuit-plan-v2":
        if "ribbon_bridge" not in plan:
            raise ValueError(_pkg.V2_CATEGORY_PLAN_VALUE_ERROR)
        return plan

    legacy_sql: Optional[Dict[str, Any]] = None
    for key in ("domain_spec", "domain"):
        dom = plan.get(key)
        if isinstance(dom, dict):
            if str(dom.get("domain") or "").strip().lower() != "sql":
                raise ValueError(_pkg.V2_CATEGORY_PLAN_VALUE_ERROR)
            cand = dom.get("legacy_sql_plan")
            if isinstance(cand, dict):
                legacy_sql = dict(cand)
                break
            raise ValueError(_pkg.V2_CATEGORY_PLAN_VALUE_ERROR)
    if legacy_sql is None and isinstance(plan.get("legacy_sql_plan"), dict):
        if str(plan.get("domain") or "sql").strip().lower() != "sql":
            raise ValueError(_pkg.V2_CATEGORY_PLAN_VALUE_ERROR)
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
            raise ValueError(_pkg.V2_CATEGORY_PLAN_VALUE_ERROR)
        return legacy_sql

    if "ribbon_bridge" in plan and "orient_router" in plan:
        return plan
    raise ValueError(_pkg.V2_CATEGORY_PLAN_VALUE_ERROR)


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
         sidecars pick up newly compiled `crates/cartridges/portia-sql/src/recipes/` edits immediately),
      3. `meta["lowered_circuit_plan"]` embedded at harvest time by Rust, or
      4. `portia-cli compile --emit-circuit-plan` fallback.
    Zero fallback DSL definitions live in Python.
    """
    if circuit_plan_path is not None:
        loaded_plan = _pkg.json.loads(_pkg.Path(circuit_plan_path).read_text(encoding="utf-8"))
        _pkg._reject_explicit_non_sql_v2_domain(loaded_plan)
        return loaded_plan

    cli_bin = _pkg.try_resolve_portia_cli_binary()
    if prefer_fresh_rust_plan and cli_bin is not None:
        with _pkg.tempfile.NamedTemporaryFile(suffix=".plan.json", delete=False) as tf:
            tmp_out = _pkg.Path(tf.name)
        try:
            _pkg.subprocess.run(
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
                stdout=_pkg.subprocess.DEVNULL,
                stderr=_pkg.subprocess.PIPE,
            )
            fresh_plan = _pkg.json.loads(tmp_out.read_text(encoding="utf-8"))
            _pkg._reject_explicit_non_sql_v2_domain(fresh_plan)
            return fresh_plan
        finally:
            tmp_out.unlink(missing_ok=True)

    embedded = meta.get("lowered_circuit_plan")
    if isinstance(embedded, dict) and embedded.get("schema_version") in _pkg.SUPPORTED_CIRCUIT_PLAN_SCHEMAS:
        _pkg._reject_explicit_non_sql_v2_domain(embedded)
        return embedded

    if cli_bin is not None:
        with _pkg.tempfile.NamedTemporaryFile(suffix=".plan.json", delete=False) as tf:
            tmp_out = _pkg.Path(tf.name)
        try:
            _pkg.subprocess.run(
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
                stdout=_pkg.subprocess.DEVNULL,
                stderr=_pkg.subprocess.PIPE,
            )
            return _pkg.json.loads(tmp_out.read_text(encoding="utf-8"))
        finally:
            tmp_out.unlink(missing_ok=True)

    raise RuntimeError(
        f"Capture bundle {capture_json_path} does not embed `lowered_circuit_plan` and `portia-cli` "
        "binary was not found; run `portia-cli compile --emit-circuit-plan --input-json <in> --out-json <plan>` "
        "in Rust and pass `circuit_plan_path=<plan>`."
    )


def _compute_tensors_content_sha256(tensors: Dict[str, torch.Tensor]) -> str:
    """Deterministic SHA-256 over sorted `(key, shape, float32_le_bytes)` entries of `tensors`."""
    h = _pkg.hashlib.sha256()
    for k in sorted(tensors.keys()):
        t = tensors[k].detach().to(device="cpu", dtype=_pkg.torch.float32).contiguous()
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
    cpath = _pkg.Path(capture_json_path)
    meta = _pkg.json.loads(cpath.read_text(encoding="utf-8"))
    st_rel = meta.get("activations_safetensors")
    explicit_sidecar_declared = isinstance(st_rel, str) and bool(st_rel.strip())
    expected_sha = (
        meta.get("activations_safetensors_sha256")
        or meta.get("sidecar_bytes_sha256")
        or (meta.get("lowered_circuit_plan") or {}).get("activations_safetensors_sha256")
    )

    st_path: Optional[Path] = None
    if explicit_sidecar_declared:
        rel_p = _pkg.Path(str(st_rel))
        st_path = rel_p if rel_p.is_absolute() else (cpath.parent / rel_p)
        if not st_path.is_file():
            raise FileNotFoundError(
                f"Capture bundle {cpath} explicitly declares activations_safetensors={st_rel!r}, "
                f"but sidecar file {st_path} does not exist (refusing silent fallback)."
            )
    else:
        default_st = _pkg.Path(str(cpath) + ".activations.safetensors")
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
        opened_sha256 = _pkg.hashlib.sha256(raw_st_bytes).hexdigest()
        if expected_sha and str(expected_sha).strip().lower() != opened_sha256.lower():
            raise ValueError(
                f"Sidecar SHA-256 mismatch for {st_path}: expected {expected_sha}, got {opened_sha256}"
            )
        np_map = _pkg.safetensors_load_bytes(raw_st_bytes)
        for k, arr in np_map.items():
            tensors[k] = _pkg.torch.from_numpy(_pkg.np.array(arr, dtype=_pkg.np.float32))
        meta["_opened_sidecar_bytes_sha256"] = opened_sha256
        meta["_opened_sidecar_path"] = str(st_path.resolve())
        meta["_opened_tensors_content_sha256"] = _pkg._compute_tensors_content_sha256(tensors)
    else:
        for l_str, rows in (meta.get("activations") or {}).items():
            tensors[f"activations.{l_str}"] = _pkg.torch.tensor(rows, dtype=_pkg.torch.float32)
        for l_str, rows in (meta.get("residuals") or {}).items():
            tensors[f"residuals.{l_str}"] = _pkg.torch.tensor(rows, dtype=_pkg.torch.float32)
    return meta, tensors


def _verify_preloaded_bundle_provenance(
    cpath: Path,
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
) -> str:
    """Fail-closed `R2-23` provenance check on `preloaded_bundle=(meta, tensors)`:
    requires a valid `_opened_sidecar_bytes_sha256` AND verifies `tensors` against the raw sidecar."""
    raw_opened_sha = meta.get("_opened_sidecar_bytes_sha256")
    if not _pkg._is_valid_sha256_hex(raw_opened_sha):
        raise ValueError(
            "preloaded_bundle lacks verified `_opened_sidecar_bytes_sha256`; "
            "load via `load_capture_bundle` from a `.safetensors` sidecar so raw SHA-256 provenance is bound."
        )
    opened_sha = str(raw_opened_sha).strip().lower()

    st_cand: Optional[Path] = None
    if isinstance(meta.get("_opened_sidecar_path"), str) and meta["_opened_sidecar_path"].strip():
        st_cand = _pkg.Path(meta["_opened_sidecar_path"])
    elif isinstance(meta.get("activations_safetensors"), str) and meta["activations_safetensors"].strip():
        rel_p = _pkg.Path(str(meta["activations_safetensors"]))
        st_cand = rel_p if rel_p.is_absolute() else (cpath.parent / rel_p)
    else:
        default_st = _pkg.Path(str(cpath) + ".activations.safetensors")
        if default_st.is_file():
            st_cand = default_st

    if cpath.is_file():
        disk_meta = _pkg.json.loads(cpath.read_text(encoding="utf-8"))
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
            rel_d = _pkg.Path(str(disk_meta["activations_safetensors"]))
            st_cand = rel_d if rel_d.is_absolute() else (cpath.parent / rel_d)

    actual_tensors_sha = _pkg._compute_tensors_content_sha256(tensors)
    recorded_tensors_sha = meta.get("_opened_tensors_content_sha256")
    if isinstance(recorded_tensors_sha, str) and _pkg._is_valid_sha256_hex(recorded_tensors_sha):
        if actual_tensors_sha != recorded_tensors_sha.strip().lower():
            raise ValueError(
                "preloaded_bundle `tensors` content digest does not match `_opened_tensors_content_sha256` "
                "from `load_capture_bundle` (in-memory tensor mutation detected)."
            )
        if st_cand is not None and st_cand.is_file():
            disk_sha = _pkg.hashlib.sha256(st_cand.read_bytes()).hexdigest().lower()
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
    disk_sha = _pkg.hashlib.sha256(raw_st_bytes).hexdigest().lower()
    if disk_sha != opened_sha:
        raise ValueError(
            f"preloaded_bundle sidecar SHA-256 mismatch vs {st_cand}: expected {opened_sha}, got {disk_sha}"
        )
    np_map = _pkg.safetensors_load_bytes(raw_st_bytes)
    disk_tensors = {k: _pkg.torch.from_numpy(_pkg.np.array(arr, dtype=_pkg.np.float32)) for k, arr in np_map.items()}
    if actual_tensors_sha != _pkg._compute_tensors_content_sha256(disk_tensors):
        raise ValueError(
            f"preloaded_bundle `tensors` do not match deserialized `.safetensors` sidecar {st_cand} (unbound/tampered arrays)."
        )
    return opened_sha


@torch.no_grad()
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
    if dev.type == "cuda":
        V_f32 = w_u_m.detach().float() * fn_m.detach().to(device=dev, dtype=torch.float32).unsqueeze(0)
        gram = (V_f32.T @ V_f32).to(device="cpu", dtype=torch.float64)
    else:
        V_f64 = w_u_m.detach().to("cpu", torch.float64) * fn_m.detach().to("cpu", torch.float64).unsqueeze(0)
        gram = V_f64.T @ V_f64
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
