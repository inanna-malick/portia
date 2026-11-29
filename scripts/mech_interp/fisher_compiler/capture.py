"""Validate circuit plans, hydrate sidecars and bind capture provenance."""
from __future__ import annotations

from .. import fisher_compiler as _pkg

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from portia_schemas import resolved_sidecar_sha256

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


def _unwrap_sql_circuit_plan(plan: Dict[str, Any], *, opened_sidecar: Path | None = None,
                             base_dir: Path = Path(".")) -> Dict[str, Any]:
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
    digest = resolved_sidecar_sha256(plan, opened_sidecar=opened_sidecar, base_dir=base_dir)
    if digest is not None:
        plan = dict(plan, activations_safetensors_sha256=digest)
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
        if digest is not None:
            legacy_sql["activations_safetensors_sha256"] = digest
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


_PAIR_ID_KEYS = ("sibling_pairs.pair_trajectory_ids", "sibling_pairs.world_ids")


def _fit_sibling_pair_indices(tensors, meta, n_pairs, fit_trajs, diagnostics):
    """Resolve per-pair provenance before indexing midpoints *or* their centering weights."""
    keep = slice(None)
    status, used = "full_corpus", n_pairs
    if fit_trajs is not None:
        meta = meta or {}
        pair_meta = meta.get("sibling_pairs", {})
        ids = None
        for tensor_key in _PAIR_ID_KEYS:
            key = tensor_key.removeprefix("sibling_pairs.")
            for declared in (meta.get(key), pair_meta.get(key) if isinstance(pair_meta, dict) else None,
                             tensors.get(tensor_key)):
                if declared is None:
                    continue
                values = declared.tolist() if isinstance(declared, torch.Tensor) else declared
                if (not isinstance(values, list) or len(values) != n_pairs or
                        any(value is not None and type(value) is not int for value in values)):
                    raise ValueError(f"{tensor_key} must identify each pair row by integer world ID or null")
                if ids is not None and ids != values:
                    raise ValueError("Conflicting sibling-pair world IDs")
                ids = values
        keep = [idx for idx, world in enumerate(ids or ()) if world is not None and world in fit_trajs]
        status = "omitted_unpartitioned" if ids is None else "fit_only"
        used = len(keep)
    if diagnostics is not None:
        diagnostics.update(status=status, total_pairs=n_pairs, used_pairs=used)
    return keep, used


def _load_capture_tensors(raw: bytes) -> Dict[str, torch.Tensor]:
    tensors = {key: torch.from_numpy(_pkg.np.array(arr, dtype=None if key in _PAIR_ID_KEYS else _pkg.np.float32))
               for key, arr in _pkg.safetensors_load_bytes(raw).items()}
    header_size = int.from_bytes(raw[:8], "little")
    metadata = _pkg.json.loads(raw[8:8 + header_size]).get("__metadata__", {})
    for key in _PAIR_ID_KEYS:
        for name in (key, key.removeprefix("sibling_pairs.")):
            if name not in metadata:
                continue
            ids = _pkg.json.loads(metadata[name])
            if not isinstance(ids, list) or any(type(world) is not int for world in ids):
                raise ValueError(f"Invalid per-pair world IDs in safetensors metadata: {name}")
            if key in tensors and tensors[key].tolist() != ids:
                raise ValueError(f"Conflicting sibling-pair world IDs in safetensors: {name}")
            tensors[key] = torch.tensor(ids, dtype=torch.int64)
    return tensors


def _compute_tensors_content_sha256(tensors: Dict[str, torch.Tensor]) -> str:
    """Hash sorted tensor contents as float32, retaining exact integer pair provenance."""
    h = _pkg.hashlib.sha256()
    for k in sorted(tensors.keys()):
        t = tensors[k].detach().cpu().contiguous()
        if k not in _PAIR_ID_KEYS:
            t = t.float()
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
    default_st = _pkg.Path(str(cpath) + ".activations.safetensors")
    st_path = cpath.parent / st_rel if explicit_sidecar_declared else default_st
    expected_sha = resolved_sidecar_sha256(meta, opened_sidecar=st_path, base_dir=cpath.parent)
    if not st_path.is_file():
        if explicit_sidecar_declared:
            raise FileNotFoundError(
                f"Capture bundle {cpath} explicitly declares activations_safetensors={st_rel!r}, "
                f"but sidecar file {st_path} does not exist (refusing silent fallback)."
            )
        if expected_sha:
            raise FileNotFoundError(
                f"Capture bundle {cpath} declares sidecar SHA-256 {expected_sha!r} without a `.safetensors` file "
                f"at {default_st} (refusing silent inline fallback)."
            )
        st_path = None

    tensors: Dict[str, torch.Tensor] = {}
    if st_path is not None:
        raw_st_bytes = st_path.read_bytes()
        opened_sha256 = _pkg.hashlib.sha256(raw_st_bytes).hexdigest()
        if expected_sha and str(expected_sha).strip().lower() != opened_sha256.lower():
            raise ValueError(
                f"Sidecar SHA-256 mismatch for {st_path}: expected {expected_sha}, got {opened_sha256}"
            )
        tensors = _load_capture_tensors(raw_st_bytes)
        meta["_opened_sidecar_bytes_sha256"] = opened_sha256
        meta["_opened_sidecar_path"] = str(st_path.resolve())
        meta["_opened_tensors_content_sha256"] = _pkg._compute_tensors_content_sha256(tensors)
    else:
        for key in ("_opened_sidecar_bytes_sha256", "_opened_sidecar_path", "_opened_tensors_content_sha256"):
            meta.pop(key, None)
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
        if st_cand is None and isinstance(disk_meta.get("activations_safetensors"), str) and disk_meta["activations_safetensors"].strip():
            st_cand = cpath.parent / disk_meta["activations_safetensors"]
        disk_expected = resolved_sidecar_sha256(disk_meta, opened_sidecar=st_cand, base_dir=cpath.parent)
        if disk_expected and str(disk_expected).strip().lower() != opened_sha:
            raise ValueError(
                f"preloaded_bundle `_opened_sidecar_bytes_sha256` ({opened_sha}) mismatches "
                f"on-disk capture SHA-256 ({disk_expected})."
            )

    expected = resolved_sidecar_sha256(meta, opened_sidecar=st_cand, base_dir=cpath.parent)
    if expected is not None and expected != opened_sha:
        raise ValueError(f"preloaded_bundle sidecar SHA-256 mismatch: expected {expected}, opened {opened_sha}")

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
    disk_tensors = _load_capture_tensors(raw_st_bytes)
    if actual_tensors_sha != _pkg._compute_tensors_content_sha256(disk_tensors):
        raise ValueError(
            f"preloaded_bundle `tensors` do not match deserialized `.safetensors` sidecar {st_cand} (unbound/tampered arrays)."
        )
    return opened_sha
