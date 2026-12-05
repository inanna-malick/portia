"""Content-addressed `.safetensors` deflation basis & whitener reader/writer with SHA-256 verification
and rank-validity mask support (`worker_common.deflation.basis_io`)."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import threading

import torch

from .cgs2 import (
    build_retained_keep_mask,
    compute_sigma_factors,
    compute_sigma_sqrt_from_inv_sqrt,
    resolve_outlier_coords_for_dim,
)

DEFLATION_SAFETENSORS_LRU_CAP: int = 64


@dataclass(frozen=True, slots=True)
class CachedDeflationBasis:
    """Content-addressed `.safetensors` deflation basis, whitener factors, and rank-validity mask."""

    cache_key: str
    basis: torch.Tensor
    mu_bg: torch.Tensor | None
    sigma_inv: torch.Tensor | None
    sigma_inv_sqrt: torch.Tensor | None
    sigma_sqrt: torch.Tensor | None
    sigma_inv_is_identity: bool
    rank_valid_mask: tuple[bool, ...] = ()
    retained_mask: torch.Tensor | None = None
    factor_keep_mask: torch.Tensor | None = None
    file_sha256: str = ""
    metadata: Mapping[str, str] = field(default_factory=dict)


_DEFLATION_SAFETENSORS_LRU: OrderedDict[str, CachedDeflationBasis] = OrderedDict()


def clear_deflation_safetensors_cache() -> None:
    """Clear the worker's in-memory `.safetensors` deflation basis LRU cache."""
    _DEFLATION_SAFETENSORS_LRU.clear()


def deflation_safetensors_cache_keys() -> list[str]:
    """Return current `.safetensors` deflation LRU keys in least-to-most-recently-used order."""
    return list(_DEFLATION_SAFETENSORS_LRU.keys())


def load_deflation_safetensors_cached(
    safetensors_path: Path | str | None,
    *,
    spec_sha16: str | None = None,
    expected_sha256: str | None = None,
    cache_key_override: str | None = None,
    measured_sibling_archive: bool = False,
    d_model: int | None = None,
) -> CachedDeflationBasis:
    """Load `"basis"` (`[k, D]`), optional `"rank_valid_mask"`, `"mu_bg"`, `"sigma_inv"`,
    `"sigma_inv_sqrt"`, `"sigma_sqrt"`, and `"retained_mask"` from `.safetensors`."""
    from safetensors.torch import load

    exp_sha64 = str(expected_sha256).strip().lower() if expected_sha256 and str(expected_sha256).strip() else None
    sha_key = (
        str(cache_key_override).strip()
        if cache_key_override is not None and str(cache_key_override).strip()
        else (exp_sha64 or (str(spec_sha16).strip() if spec_sha16 is not None else ""))
    )
    if measured_sibling_archive and (exp_sha64 is None or spec_sha16 or cache_key_override):
        raise ValueError("a measured sibling archive requires its full file SHA-256")
    if sha_key and sha_key in _DEFLATION_SAFETENSORS_LRU and not measured_sibling_archive:
        entry = _DEFLATION_SAFETENSORS_LRU[sha_key]
        _DEFLATION_SAFETENSORS_LRU.move_to_end(sha_key)
        if exp_sha64 is not None and entry.file_sha256 and entry.file_sha256 != exp_sha64:
            raise ValueError(f"Cached deflation basis file_sha256 {entry.file_sha256} != expected {exp_sha64}")
        if d_model is not None and int(entry.basis.shape[1]) != int(d_model):
            raise ValueError(
                f"Cached deflation basis for {sha_key!r} has dim {int(entry.basis.shape[1])} != d_model={d_model}"
            )
        return entry

    if safetensors_path is None or not str(safetensors_path).strip():
        raise ValueError("safetensors_path is required on cache miss for deflation basis load")
    st_path = Path(safetensors_path)
    if not st_path.is_file():
        raise FileNotFoundError(f"Deflation safetensors file not found: {st_path}")

    raw_bytes = st_path.read_bytes()
    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if exp_sha64 is not None and actual_sha256 != exp_sha64:
        raise ValueError(
            f"Deflation safetensors SHA-256 mismatch at {st_path}: expected {exp_sha64}, got {actual_sha256}"
        )

    if not sha_key:
        sha_key = f"{st_path.resolve()}#{actual_sha256[:16]}"
        if sha_key in _DEFLATION_SAFETENSORS_LRU:
            entry = _DEFLATION_SAFETENSORS_LRU[sha_key]
            _DEFLATION_SAFETENSORS_LRU.move_to_end(sha_key)
            if d_model is not None and int(entry.basis.shape[1]) != int(d_model):
                raise ValueError(
                    f"Cached deflation basis {sha_key!r} has dim {int(entry.basis.shape[1])} != d_model={d_model}"
                )
            return entry

    # Decode the same immutable bytes whose digest was checked, including their metadata.
    tensors = load(raw_bytes)
    header_end = 8 + int.from_bytes(raw_bytes[:8], "little")
    meta_dict = dict(json.loads(raw_bytes[8:header_end]).get("__metadata__", {}))
    if measured_sibling_archive:
        if set(tensors) != {"basis", "rank_valid_mask", "retained_mask"}:
            raise ValueError("measured sibling archive requires basis, rank_valid_mask and retained_mask")
        rows = tensors["basis"]
        if rows.dtype != torch.float64 or rows.ndim != 2 or min(rows.shape) < 1:
            raise ValueError("measured sibling basis must contain unrounded F64 rows")
        rank = tensors["rank_valid_mask"]
        keep = tensors["retained_mask"]
        for mask, size in ((rank, rows.shape[0]), (keep, rows.shape[1])):
            if mask.dtype != torch.uint8 or mask.shape != (size,) or (mask > 1).any():
                raise ValueError("invalid measured sibling rank or retained mask")
        valid = rows[rank.bool()]
        if (rows[~rank.bool()] != 0).any() or (valid[:, ~keep.bool()] != 0).any():
            raise ValueError("measured sibling rank mask or retained mask disagrees with basis rows")
        if not torch.allclose(valid @ valid.T, torch.eye(len(valid), dtype=torch.float64), atol=1e-8, rtol=0):
            raise ValueError("measured sibling basis contains an invalid active rank")

    def _pick_tensor(base_name: str) -> torch.Tensor | None:
        if spec_sha16:
            sk = str(spec_sha16).strip()
            for cand in (f"{sk}.{base_name}", f"{base_name}.{sk}"):
                if cand in tensors:
                    return tensors[cand]
        return tensors.get(base_name)

    raw_basis = _pick_tensor("basis")
    if raw_basis is None:
        raw_basis = _pick_tensor("prior_whitened_vectors")
    raw_mu = _pick_tensor("mu_bg")
    raw_sigma_inv = _pick_tensor("sigma_inv")
    raw_sigma_inv_sqrt = _pick_tensor("sigma_inv_sqrt")
    raw_sigma_sqrt = _pick_tensor("sigma_sqrt")
    raw_rank_valid = _pick_tensor("rank_valid_mask")
    raw_retained = _pick_tensor("retained_mask")

    if raw_basis is None:
        if d_model is None and raw_mu is not None and raw_mu.ndim == 1:
            inferred_d = int(raw_mu.shape[0])
        elif d_model is not None:
            inferred_d = int(d_model)
        else:
            raise ValueError(f"Missing 'basis' tensor in deflation safetensors {st_path}")
        basis_f64 = torch.empty((0, inferred_d), dtype=torch.float64)
    else:
        b_f = raw_basis.detach().to(device="cpu", dtype=torch.float64)
        if b_f.ndim == 1:
            b_f = b_f.unsqueeze(0)
        if b_f.ndim != 2 or int(b_f.shape[1]) < 1:
            raise ValueError(f"Deflation 'basis' must have shape [k, d], got {tuple(b_f.shape)}")
        if not torch.isfinite(b_f).all():
            raise ValueError("Deflation 'basis' contains non-finite values")
        basis_f64 = b_f.contiguous()

    dim = int(basis_f64.shape[1])
    if d_model is not None and dim != int(d_model):
        raise ValueError(f"Deflation 'basis' dim {dim} != d_model={d_model}")

    k_rows = int(basis_f64.shape[0])
    if raw_rank_valid is not None:
        rv = raw_rank_valid.detach().reshape(-1).to(device="cpu")
        if int(rv.shape[0]) != k_rows:
            raise ValueError(f"Deflation 'rank_valid_mask' len {int(rv.shape[0])} != basis rows {k_rows}")
        rank_valid_tuple = tuple(bool(x) for x in (rv > 0).tolist())
    else:
        rank_valid_tuple = tuple(
            float(torch.linalg.vector_norm(basis_f64[i]).item()) > 1e-12 for i in range(k_rows)
        )

    retained_f64: torch.Tensor | None = None
    if raw_retained is not None:
        rm = raw_retained.detach().reshape(-1).to(device="cpu", dtype=torch.float64)
        if int(rm.shape[0]) != dim:
            raise ValueError(f"Deflation 'retained_mask' len {int(rm.shape[0])} != d={dim}")
        retained_f64 = (rm > 0.5).to(dtype=torch.float64).contiguous()

    mu_f64: torch.Tensor | None = None
    if raw_mu is not None:
        m_t = raw_mu.detach().to(device="cpu", dtype=torch.float64)
        if m_t.shape != (dim,) or not torch.isfinite(m_t).all():
            raise ValueError(f"Deflation 'mu_bg' must be finite [{dim}], got {tuple(m_t.shape)}")
        mu_f64 = m_t.contiguous()

    outlier_default = resolve_outlier_coords_for_dim(dim, None)
    factor_keep_mask = build_retained_keep_mask(dim, outlier_coords=outlier_default, device="cpu")
    if retained_f64 is not None:
        factor_keep_mask = (factor_keep_mask * retained_f64).contiguous()
    has_coord_drop = not bool((factor_keep_mask == 1.0).all().item())
    sigma_inv_f64: torch.Tensor | None = None
    sigma_inv_sqrt_f64: torch.Tensor | None = None
    sigma_sqrt_f64: torch.Tensor | None = None
    is_identity = True

    if raw_sigma_inv is not None:
        s_inv = raw_sigma_inv.detach().to(device="cpu", dtype=torch.float64)
        if s_inv.shape not in ((dim,), (dim, dim)) or not torch.isfinite(s_inv).all():
            raise ValueError(f"Invalid 'sigma_inv' shape {tuple(s_inv.shape)} for d={dim}")
        sigma_inv_f64 = s_inv.contiguous()
        sigma_inv_sqrt_f64, sigma_sqrt_f64, is_identity = compute_sigma_factors(
            sigma_inv_f64, keep_mask=factor_keep_mask
        )

    if raw_sigma_inv_sqrt is not None and (sigma_inv_f64 is None or not has_coord_drop):
        s_sq = raw_sigma_inv_sqrt.detach().to(device="cpu", dtype=torch.float64)
        if s_sq.shape not in ((dim,), (dim, dim)) or not torch.isfinite(s_sq).all():
            raise ValueError(f"Invalid 'sigma_inv_sqrt' shape {tuple(s_sq.shape)} for d={dim}")
        if has_coord_drop and s_sq.ndim == 2:
            sigma_inv_sqrt_f64, derived_sqrt, is_identity = compute_sigma_factors(
                s_sq.T @ s_sq, keep_mask=factor_keep_mask
            )
            sigma_sqrt_f64 = derived_sqrt
        else:
            sigma_inv_sqrt_f64, derived_sqrt, is_identity = compute_sigma_sqrt_from_inv_sqrt(
                s_sq, keep_mask=factor_keep_mask
            )
            if sigma_sqrt_f64 is None:
                sigma_sqrt_f64 = derived_sqrt

    if raw_sigma_sqrt is not None and not is_identity:
        s_pos_sq = raw_sigma_sqrt.detach().to(device="cpu", dtype=torch.float64)
        if s_pos_sq.shape not in ((dim,), (dim, dim)) or not torch.isfinite(s_pos_sq).all():
            raise ValueError(f"Invalid 'sigma_sqrt' shape {tuple(s_pos_sq.shape)} for d={dim}")
        if not has_coord_drop:
            sigma_sqrt_f64 = s_pos_sq.contiguous()
        elif s_pos_sq.ndim == 1:
            sigma_sqrt_f64 = (s_pos_sq * factor_keep_mask).contiguous()

    entry = CachedDeflationBasis(
        cache_key=sha_key,
        basis=basis_f64,
        mu_bg=mu_f64,
        sigma_inv=sigma_inv_f64,
        sigma_inv_sqrt=sigma_inv_sqrt_f64,
        sigma_sqrt=sigma_sqrt_f64,
        sigma_inv_is_identity=is_identity,
        rank_valid_mask=rank_valid_tuple,
        retained_mask=retained_f64,
        factor_keep_mask=factor_keep_mask,
        file_sha256=actual_sha256,
        metadata=meta_dict,
    )
    _DEFLATION_SAFETENSORS_LRU[sha_key] = entry
    _DEFLATION_SAFETENSORS_LRU.move_to_end(sha_key)
    while len(_DEFLATION_SAFETENSORS_LRU) > DEFLATION_SAFETENSORS_LRU_CAP:
        _DEFLATION_SAFETENSORS_LRU.popitem(last=False)
    return entry


def save_deflation_safetensors_with_metadata(
    output_path: Path | str,
    basis: torch.Tensor,
    *,
    d_model: int | None = None,
    mu_bg: torch.Tensor | None = None,
    sigma_inv: torch.Tensor | None = None,
    sigma_inv_sqrt: torch.Tensor | None = None,
    sigma_sqrt: torch.Tensor | None = None,
    rank_valid_mask: list[bool] | tuple[bool, ...] | None = None,
    retained_mask: torch.Tensor | None = None,
    metadata: Mapping[str, str] | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[str, str]:
    """Persist row-major `[k, D]` `"basis"` + optional whitener/mask tensors to `.safetensors`,
    returning `(spec_sha16, file_sha256)`."""
    from safetensors.torch import save_file

    if not basis.is_floating_point():
        raise ValueError("Deflation 'basis' must be a floating-point tensor")
    b_f64 = basis.detach().to(device="cpu", dtype=torch.float64)
    if b_f64.ndim == 1:
        b_f64 = b_f64.unsqueeze(0)
    if b_f64.ndim != 2 or int(b_f64.shape[1]) < 1:
        raise ValueError(f"Deflation 'basis' must have shape [k, D], got {tuple(b_f64.shape)}")
    if not torch.isfinite(b_f64).all():
        raise ValueError("Deflation 'basis' contains non-finite values")

    inferred_d: int | None = int(d_model) if d_model is not None else None
    if inferred_d is None and mu_bg is not None and mu_bg.ndim == 1:
        inferred_d = int(mu_bg.shape[0])
    if inferred_d is None and sigma_inv is not None and sigma_inv.ndim in (1, 2):
        inferred_d = int(sigma_inv.shape[-1])
    if inferred_d is None and sigma_inv_sqrt is not None and sigma_inv_sqrt.ndim in (1, 2):
        inferred_d = int(sigma_inv_sqrt.shape[-1])

    k_rows, d_cols = int(b_f64.shape[0]), int(b_f64.shape[1])
    if inferred_d is not None and d_cols != inferred_d:
        if k_rows == inferred_d and d_cols != inferred_d:
            raise ValueError(
                f"Deflation 'basis' must have [k, D] orientation (store q_k.T with expected D={inferred_d} on axis 1, "
                f"got transposed shape {tuple(b_f64.shape)})"
            )
        raise ValueError(f"Deflation 'basis' axis 1 ({d_cols}) != expected d_model={inferred_d} (store q_k.T)")
    if inferred_d is None and k_rows > d_cols:
        raise ValueError(
            f"Deflation 'basis' must have [k, D] orientation (store q_k.T) with k <= D, got {tuple(b_f64.shape)}"
        )

    tensors: dict[str, torch.Tensor] = {
        "basis": b_f64.to(dtype=dtype).contiguous(),
    }
    if rank_valid_mask is not None:
        if len(rank_valid_mask) != k_rows:
            raise ValueError(f"rank_valid_mask length {len(rank_valid_mask)} != basis rows {k_rows}")
        tensors["rank_valid_mask"] = torch.tensor(
            [1 if b else 0 for b in rank_valid_mask], dtype=torch.uint8, device="cpu"
        ).contiguous()
    if retained_mask is not None:
        rm = retained_mask.detach().reshape(-1).to(device="cpu", dtype=torch.float64)
        if int(rm.shape[0]) != d_cols:
            raise ValueError(f"retained_mask length {int(rm.shape[0])} != D={d_cols}")
        tensors["retained_mask"] = (rm > 0.5).to(dtype=torch.uint8).contiguous()
    if mu_bg is not None:
        m_t = mu_bg.detach().to(device="cpu", dtype=torch.float64)
        if m_t.shape != (d_cols,) or not torch.isfinite(m_t).all():
            raise ValueError(f"Deflation 'mu_bg' must be finite [{d_cols}], got {tuple(m_t.shape)}")
        tensors["mu_bg"] = m_t.to(dtype=dtype).contiguous()
    if sigma_inv is not None:
        s_inv = sigma_inv.detach().to(device="cpu", dtype=torch.float64)
        if s_inv.shape not in ((d_cols,), (d_cols, d_cols)) or not torch.isfinite(s_inv).all():
            raise ValueError(f"Deflation 'sigma_inv' must be finite [{d_cols}] or [{d_cols}, {d_cols}]")
        tensors["sigma_inv"] = s_inv.to(dtype=dtype).contiguous()
    if sigma_inv_sqrt is not None:
        s_sq = sigma_inv_sqrt.detach().to(device="cpu", dtype=torch.float64)
        if s_sq.shape not in ((d_cols,), (d_cols, d_cols)) or not torch.isfinite(s_sq).all():
            raise ValueError(f"Deflation 'sigma_inv_sqrt' must be finite [{d_cols}] or [{d_cols}, {d_cols}]")
        tensors["sigma_inv_sqrt"] = s_sq.to(dtype=dtype).contiguous()
    if sigma_sqrt is not None:
        s_pos_sq = sigma_sqrt.detach().to(device="cpu", dtype=torch.float64)
        if s_pos_sq.shape not in ((d_cols,), (d_cols, d_cols)) or not torch.isfinite(s_pos_sq).all():
            raise ValueError(f"Deflation 'sigma_sqrt' must be finite [{d_cols}] or [{d_cols}, {d_cols}]")
        tensors["sigma_sqrt"] = s_pos_sq.to(dtype=dtype).contiguous()

    hasher = hashlib.sha256()
    hasher.update(b"exo-visit41-basis-f32-v1\0")
    hasher.update(int(k_rows).to_bytes(8, "little", signed=False))
    hasher.update(int(d_cols).to_bytes(8, "little", signed=False))
    basis_f32 = b_f64.to(dtype=torch.float32).contiguous()
    basis_f32 = torch.where(basis_f32 == 0.0, torch.zeros_like(basis_f32), basis_f32)
    hasher.update(basis_f32.numpy().tobytes())
    for extra_key in ("mu_bg", "sigma_inv", "sigma_inv_sqrt"):
        if extra_key in tensors:
            hasher.update(extra_key.encode("utf-8") + b"\0")
            hasher.update(tensors[extra_key].to(dtype=torch.float32).contiguous().numpy().tobytes())
    spec_sha16 = hasher.hexdigest()[:16]

    hdr_meta: dict[str, str] = {"schema_version": "portia-deflation-basis-v2", "spec_sha16": spec_sha16}
    if metadata:
        for k, v in metadata.items():
            if v is not None:
                hdr_meta[str(k)] = str(v)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f".{out_p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    save_file(tensors, str(tmp_p), metadata=hdr_meta)
    os.replace(tmp_p, out_p)
    file_sha256 = hashlib.sha256(out_p.read_bytes()).hexdigest()
    return spec_sha16, file_sha256
