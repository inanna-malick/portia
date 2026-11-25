"""`Visit-41` (`17@2`) `SymmetricQrDeflator`, `.safetensors` content-addressed basis LRU cache,
period-`1..4` whitened rut detector, Ledoit-Wolf shrinkage whitener, Vovk split-conformal
threshold calibration, and Shannon-entropy-weighted chain-rule KL (`ADR-03`, `D1`, `D5`, `S3 P0-4`)."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from worker_common.banks import INKLING_2_MINI_HIDDEN_SIZE

DEFAULT_MAX_RUT_LAG: int = 4
DEFAULT_CARRIER_SPIKE_RMS_CLIP: float = 6.0
DEFLATION_SAFETENSORS_LRU_CAP: int = 64
EMPIRICAL_OUTLIER_COORDS: tuple[int, ...] = (
    2027,
    1943,
    1206,
    2230,
    1549,
    378,
    808,
    2117,
)
INKLING_CARRIER_OUTLIER_COORDS: tuple[int, ...] = EMPIRICAL_OUTLIER_COORDS
MAX_INKLING_CARRIER_OUTLIER_COORD: int = max(EMPIRICAL_OUTLIER_COORDS)


def resolve_outlier_coords_for_dim(
    d_model: int,
    outlier_coords: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Resolve explicit `outlier_coords`, defaulting to `EMPIRICAL_OUTLIER_COORDS` strictly when `d_model == 2304`."""
    if outlier_coords is not None:
        return tuple(int(c) for c in outlier_coords if 0 <= int(c) < d_model)
    if int(d_model) == INKLING_2_MINI_HIDDEN_SIZE:
        return tuple(c for c in EMPIRICAL_OUTLIER_COORDS if 0 <= c < d_model)
    return ()


@dataclass(frozen=True, slots=True)
class CachedDeflationBasis:
    """Content-addressed `.safetensors` deflation basis + optional background whitener (`D1`, `S3 P0-4`)."""

    cache_key: str
    basis: torch.Tensor                  # float64 [k, d] on CPU
    mu_bg: torch.Tensor | None           # float64 [d] on CPU
    sigma_inv: torch.Tensor | None       # float64 [d, d] or [d] on CPU
    sigma_inv_sqrt: torch.Tensor | None  # float64 [d, d] or [d] on CPU
    sigma_sqrt: torch.Tensor | None      # float64 [d, d] or [d] on CPU
    sigma_inv_is_identity: bool


_DEFLATION_SAFETENSORS_LRU: OrderedDict[str, CachedDeflationBasis] = OrderedDict()


def clear_deflation_safetensors_cache() -> None:
    """Clear the worker's in-memory `.safetensors` deflation basis LRU cache."""
    _DEFLATION_SAFETENSORS_LRU.clear()


def deflation_safetensors_cache_keys() -> list[str]:
    """Return current `.safetensors` deflation LRU keys in least-to-most-recently-used order."""
    return list(_DEFLATION_SAFETENSORS_LRU.keys())


def _compute_sigma_factors(
    sigma_inv_f64: torch.Tensor,
    *,
    outlier_coords: Sequence[int] = (),
) -> tuple[torch.Tensor | None, torch.Tensor | None, bool]:
    """Compute symmetric PSD `Sigma_bg^{-1/2}` and `Sigma_bg^{1/2}` (`Sigma_bg^{-1/2} Sigma_bg^{1/2} = I_bulk`)."""
    if sigma_inv_f64.ndim == 1:
        d = int(sigma_inv_f64.shape[0])
        is_ident = bool(torch.allclose(sigma_inv_f64, torch.ones_like(sigma_inv_f64), atol=1e-7, rtol=1e-5))
        if is_ident:
            return None, None, True
        work = sigma_inv_f64.clone()
        valid_out = [int(c) for c in outlier_coords if 0 <= int(c) < d]
        if valid_out:
            work[valid_out] = 0.0
        pos = work > 1e-18
        inv_sqrt = torch.where(pos, work.clamp_min(0.0).sqrt(), torch.zeros_like(work)).contiguous()
        sqrt = torch.where(pos, work.clamp_min(1e-18).rsqrt(), torch.zeros_like(work)).contiguous()
        return inv_sqrt, sqrt, False
    if sigma_inv_f64.ndim == 2 and sigma_inv_f64.shape[0] == sigma_inv_f64.shape[1]:
        d = int(sigma_inv_f64.shape[0])
        eye = torch.eye(d, dtype=torch.float64, device=sigma_inv_f64.device)
        if bool(torch.allclose(sigma_inv_f64, eye, atol=1e-7, rtol=1e-5)):
            return None, None, True
        sym = 0.5 * (sigma_inv_f64 + sigma_inv_f64.T)
        valid_out = [int(c) for c in outlier_coords if 0 <= int(c) < d]
        if valid_out:
            sym = sym.clone()
            sym[valid_out, :] = 0.0
            sym[:, valid_out] = 0.0
        evals, evecs = torch.linalg.eigh(sym)
        pos = evals > 1e-18
        sqrt_evals = torch.where(pos, evals.clamp_min(0.0).sqrt(), torch.zeros_like(evals))
        inv_sqrt_evals = torch.where(pos, evals.clamp_min(1e-18).rsqrt(), torch.zeros_like(evals))
        inv_sqrt_mat = ((evecs * sqrt_evals) @ evecs.T).contiguous()
        sqrt_mat = ((evecs * inv_sqrt_evals) @ evecs.T).contiguous()
        return inv_sqrt_mat, sqrt_mat, False
    raise ValueError(f"sigma_inv must have shape [d] or [d, d], got {tuple(sigma_inv_f64.shape)}")


def _compute_sigma_sqrt_from_inv_sqrt(
    sigma_inv_sqrt_f64: torch.Tensor,
    *,
    outlier_coords: Sequence[int] = (),
) -> tuple[torch.Tensor | None, torch.Tensor | None, bool]:
    """Derive `(sigma_inv_sqrt_eff, sigma_sqrt_eff, is_identity)` from `Sigma_bg^{-1/2}`."""
    if sigma_inv_sqrt_f64.ndim == 1:
        d = int(sigma_inv_sqrt_f64.shape[0])
        if bool(torch.allclose(sigma_inv_sqrt_f64, torch.ones_like(sigma_inv_sqrt_f64), atol=1e-7, rtol=1e-5)):
            return None, None, True
        work = sigma_inv_sqrt_f64.clone()
        valid_out = [int(c) for c in outlier_coords if 0 <= int(c) < d]
        if valid_out:
            work[valid_out] = 0.0
        nz = work.abs() > 1e-12
        inv_sqrt = torch.where(nz, work, torch.zeros_like(work)).contiguous()
        sqrt = torch.where(nz, 1.0 / torch.where(nz, work, torch.ones_like(work)), torch.zeros_like(work)).contiguous()
        return inv_sqrt, sqrt, False
    if sigma_inv_sqrt_f64.ndim == 2 and sigma_inv_sqrt_f64.shape[0] == sigma_inv_sqrt_f64.shape[1]:
        d = int(sigma_inv_sqrt_f64.shape[0])
        eye = torch.eye(d, dtype=torch.float64, device=sigma_inv_sqrt_f64.device)
        if bool(torch.allclose(sigma_inv_sqrt_f64, eye, atol=1e-7, rtol=1e-5)):
            return None, None, True
        sym = 0.5 * (sigma_inv_sqrt_f64 + sigma_inv_sqrt_f64.T)
        valid_out = [int(c) for c in outlier_coords if 0 <= int(c) < d]
        if valid_out:
            sym = sym.clone()
            sym[valid_out, :] = 0.0
            sym[:, valid_out] = 0.0
        evals, evecs = torch.linalg.eigh(sym)
        pos = evals.abs() > 1e-12
        eff_ev = torch.where(pos, evals, torch.zeros_like(evals))
        rec_ev = torch.where(pos, 1.0 / torch.where(pos, evals, torch.ones_like(evals)), torch.zeros_like(evals))
        inv_sqrt_mat = ((evecs * eff_ev) @ evecs.T).contiguous()
        sqrt_mat = ((evecs * rec_ev) @ evecs.T).contiguous()
        return inv_sqrt_mat, sqrt_mat, False
    raise ValueError(f"sigma_inv_sqrt must have shape [d] or [d, d], got {tuple(sigma_inv_sqrt_f64.shape)}")


def _compute_sigma_inv_sqrt(sigma_inv_f64: torch.Tensor) -> tuple[torch.Tensor | None, bool]:
    """Compute symmetric PSD matrix square root `Sigma_bg^{-1/2}` and detect identity precision."""
    inv_sqrt, _, is_ident = _compute_sigma_factors(sigma_inv_f64)
    return inv_sqrt, is_ident


def load_deflation_safetensors_cached(
    safetensors_path: Path | str | None,
    *,
    spec_sha16: str | None = None,
    cache_key_override: str | None = None,
    d_model: int | None = None,
) -> CachedDeflationBasis:
    """Load `"basis"` (`[k, D]`) and optional `"mu_bg"`, `"sigma_inv"`, `"sigma_inv_sqrt"`, `"sigma_sqrt"`
    from `.safetensors`, caching in an LRU dict keyed by `spec_sha16` (`D1`, `S3 P0-4`)."""
    from safetensors.torch import load_file

    sha_key = (
        str(cache_key_override).strip()
        if cache_key_override is not None and str(cache_key_override).strip()
        else (str(spec_sha16).strip() if spec_sha16 is not None else "")
    )
    if sha_key and sha_key in _DEFLATION_SAFETENSORS_LRU:
        entry = _DEFLATION_SAFETENSORS_LRU[sha_key]
        _DEFLATION_SAFETENSORS_LRU.move_to_end(sha_key)
        if d_model is not None and int(entry.basis.shape[1]) != int(d_model):
            raise ValueError(
                f"Cached deflation basis for spec_sha16={sha_key!r} has dim {int(entry.basis.shape[1])} != d_model={d_model}"
            )
        return entry

    if safetensors_path is None or not str(safetensors_path).strip():
        raise ValueError("safetensors_path is required on cache miss for deflation basis load")
    st_path = Path(safetensors_path)
    if not st_path.is_file():
        raise FileNotFoundError(f"Deflation safetensors file not found: {st_path}")

    if not sha_key:
        raw_bytes = st_path.read_bytes()
        sha_key = f"{st_path.resolve()}#{hashlib.sha256(raw_bytes).hexdigest()[:16]}"
        if sha_key in _DEFLATION_SAFETENSORS_LRU:
            entry = _DEFLATION_SAFETENSORS_LRU[sha_key]
            _DEFLATION_SAFETENSORS_LRU.move_to_end(sha_key)
            if d_model is not None and int(entry.basis.shape[1]) != int(d_model):
                raise ValueError(
                    f"Cached deflation basis {sha_key!r} has dim {int(entry.basis.shape[1])} != d_model={d_model}"
                )
            return entry

    tensors = load_file(str(st_path), device="cpu")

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

    mu_f64: torch.Tensor | None = None
    if raw_mu is not None:
        m_t = raw_mu.detach().to(device="cpu", dtype=torch.float64)
        if m_t.shape != (dim,) or not torch.isfinite(m_t).all():
            raise ValueError(f"Deflation 'mu_bg' must be finite [{dim}], got {tuple(m_t.shape)}")
        mu_f64 = m_t.contiguous()

    outlier_default = resolve_outlier_coords_for_dim(dim, None)
    sigma_inv_f64: torch.Tensor | None = None
    sigma_inv_sqrt_f64: torch.Tensor | None = None
    sigma_sqrt_f64: torch.Tensor | None = None
    is_identity = True

    if raw_sigma_inv is not None:
        s_inv = raw_sigma_inv.detach().to(device="cpu", dtype=torch.float64)
        if s_inv.shape not in ((dim,), (dim, dim)) or not torch.isfinite(s_inv).all():
            raise ValueError(f"Invalid 'sigma_inv' shape {tuple(s_inv.shape)} for d={dim}")
        sigma_inv_f64 = s_inv.contiguous()
        sigma_inv_sqrt_f64, sigma_sqrt_f64, is_identity = _compute_sigma_factors(
            sigma_inv_f64, outlier_coords=outlier_default
        )

    if raw_sigma_inv_sqrt is not None:
        s_sq = raw_sigma_inv_sqrt.detach().to(device="cpu", dtype=torch.float64)
        if s_sq.shape not in ((dim,), (dim, dim)) or not torch.isfinite(s_sq).all():
            raise ValueError(f"Invalid 'sigma_inv_sqrt' shape {tuple(s_sq.shape)} for d={dim}")
        sigma_inv_sqrt_f64, derived_sqrt, is_identity = _compute_sigma_sqrt_from_inv_sqrt(
            s_sq, outlier_coords=outlier_default
        )
        if sigma_sqrt_f64 is None:
            sigma_sqrt_f64 = derived_sqrt

    if raw_sigma_sqrt is not None and not is_identity:
        s_pos_sq = raw_sigma_sqrt.detach().to(device="cpu", dtype=torch.float64)
        if s_pos_sq.shape not in ((dim,), (dim, dim)) or not torch.isfinite(s_pos_sq).all():
            raise ValueError(f"Invalid 'sigma_sqrt' shape {tuple(s_pos_sq.shape)} for d={dim}")
        sigma_sqrt_f64 = s_pos_sq.contiguous()

    entry = CachedDeflationBasis(
        cache_key=sha_key,
        basis=basis_f64,
        mu_bg=mu_f64,
        sigma_inv=sigma_inv_f64,
        sigma_inv_sqrt=sigma_inv_sqrt_f64,
        sigma_sqrt=sigma_sqrt_f64,
        sigma_inv_is_identity=is_identity,
    )
    _DEFLATION_SAFETENSORS_LRU[sha_key] = entry
    _DEFLATION_SAFETENSORS_LRU.move_to_end(sha_key)
    while len(_DEFLATION_SAFETENSORS_LRU) > DEFLATION_SAFETENSORS_LRU_CAP:
        _DEFLATION_SAFETENSORS_LRU.popitem(last=False)
    return entry


def save_deflation_safetensors(
    output_path: Path | str,
    basis: torch.Tensor,
    *,
    d_model: int | None = None,
    mu_bg: torch.Tensor | None = None,
    sigma_inv: torch.Tensor | None = None,
    sigma_inv_sqrt: torch.Tensor | None = None,
    sigma_sqrt: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float32,
) -> str:
    """Persist a `[k, D]` deflation `"basis"` (plus optional `"mu_bg"`, `"sigma_inv"`, `"sigma_inv_sqrt"`, `"sigma_sqrt"`)
    to `.safetensors`, enforcing row-major `[k, D]` orientation and returning `spec_sha16` (`D1`)."""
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
                f"Deflation 'basis' must have [k, D] orientation (expected D={inferred_d} on axis 1, "
                f"got transposed shape {tuple(b_f64.shape)}; pass q_k.T from fit_symmetric_qr_deflator)"
            )
        raise ValueError(f"Deflation 'basis' axis 1 ({d_cols}) != expected d_model={inferred_d}")
    if inferred_d is None and k_rows > d_cols:
        raise ValueError(
            f"Deflation 'basis' must have [k, D] orientation with k <= D, got {tuple(b_f64.shape)} "
            "(pass q_k.T from fit_symmetric_qr_deflator)"
        )

    tensors: dict[str, torch.Tensor] = {
        "basis": b_f64.to(dtype=dtype).contiguous(),
    }
    if mu_bg is not None:
        m_t = mu_bg.detach().to(device="cpu", dtype=torch.float64)
        if m_t.shape != (d_cols,) or not torch.isfinite(m_t).all():
            raise ValueError(f"Deflation 'mu_bg' must be finite [{d_cols}], got {tuple(m_t.shape)}")
        tensors["mu_bg"] = m_t.to(dtype=dtype).contiguous()
    if sigma_inv is not None:
        s_inv = sigma_inv.detach().to(device="cpu", dtype=torch.float64)
        if s_inv.shape not in ((d_cols,), (d_cols, d_cols)) or not torch.isfinite(s_inv).all():
            raise ValueError(f"Deflation 'sigma_inv' must be finite [{d_cols}] or [{d_cols}, {d_cols}], got {tuple(s_inv.shape)}")
        tensors["sigma_inv"] = s_inv.to(dtype=dtype).contiguous()
    if sigma_inv_sqrt is not None:
        s_sq = sigma_inv_sqrt.detach().to(device="cpu", dtype=torch.float64)
        if s_sq.shape not in ((d_cols,), (d_cols, d_cols)) or not torch.isfinite(s_sq).all():
            raise ValueError(
                f"Deflation 'sigma_inv_sqrt' must be finite [{d_cols}] or [{d_cols}, {d_cols}], got {tuple(s_sq.shape)}"
            )
        tensors["sigma_inv_sqrt"] = s_sq.to(dtype=dtype).contiguous()
    if sigma_sqrt is not None:
        s_pos_sq = sigma_sqrt.detach().to(device="cpu", dtype=torch.float64)
        if s_pos_sq.shape not in ((d_cols,), (d_cols, d_cols)) or not torch.isfinite(s_pos_sq).all():
            raise ValueError(
                f"Deflation 'sigma_sqrt' must be finite [{d_cols}] or [{d_cols}, {d_cols}], got {tuple(s_pos_sq.shape)}"
            )
        tensors["sigma_sqrt"] = s_pos_sq.to(dtype=dtype).contiguous()

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f".{out_p.name}.{os.getpid()}.tmp")
    save_file(tensors, str(tmp_p))
    os.replace(tmp_p, out_p)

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
    return hasher.hexdigest()[:16]


def whiten_visit41_vector(
    h_vec: torch.Tensor,
    mu_bg: torch.Tensor | None = None,
    sigma_inv_sqrt: torch.Tensor | None = None,
    *,
    sigma_inv_is_identity: bool = True,
    outlier_coords: Sequence[int] | None = None,
    carrier_spike_rms_clip: float | None = DEFAULT_CARRIER_SPIKE_RMS_CLIP,
) -> torch.Tensor | None:
    """Compute whitened unit vector `normalize(clip_6rms(Sigma_bg^{-1/2}(mask(h_t - mu_bg))))`,
    pre-masking `EMPIRICAL_OUTLIER_COORDS` *before* `sigma_inv_sqrt` strictly when `d == 2304`
    (or explicit `outlier_coords`) (`D5`, `S3 P0-4`)."""
    vec = h_vec.detach().double().reshape(-1, int(h_vec.shape[-1]))[-1].clone()
    d = int(vec.shape[0])
    if d == 0 or not torch.isfinite(vec).all():
        return None
    if mu_bg is not None:
        vec = vec - mu_bg.to(device=vec.device, dtype=torch.float64)

    valid_mask = list(resolve_outlier_coords_for_dim(d, outlier_coords))
    if valid_mask:
        vec[valid_mask] = 0.0

    if not sigma_inv_is_identity and sigma_inv_sqrt is not None:
        sq = sigma_inv_sqrt.to(device=vec.device, dtype=torch.float64)
        vec = (sq * vec) if sq.ndim == 1 else (sq @ vec)
        if valid_mask:
            vec = vec.clone()
            vec[valid_mask] = 0.0

    if (
        carrier_spike_rms_clip is not None
        and math.isfinite(float(carrier_spike_rms_clip))
        and float(carrier_spike_rms_clip) > 0.0
        and d >= 16
    ):
        sq_sorted, _ = torch.sort(vec * vec)
        trimmed_count = max(1, d - max(1, d // 32))
        bulk_mean_sq = float(sq_sorted[:trimmed_count].mean().item())
        bulk_rms = math.sqrt(max(0.0, bulk_mean_sq))
        if bulk_rms > 1e-12:
            cap = float(carrier_spike_rms_clip) * bulk_rms
            vec = torch.clamp(vec, min=-cap, max=cap)

    norm = float(torch.linalg.vector_norm(vec).item())
    if not math.isfinite(norm) or norm <= 1e-12:
        return None
    return (vec / norm).contiguous()


def evaluate_multilag_whitened_rut(
    v_t: torch.Tensor,
    history: Sequence[torch.Tensor],
    *,
    max_rut_lag: int = DEFAULT_MAX_RUT_LAG,
    rut_cosine_threshold: float | None = 0.98,
) -> tuple[float | None, int | None, torch.Tensor | None]:
    """Compute `max_{1 <= lag <= max_rut_lag} dot(v_t, v_{t - lag})` and return
    `(max_cos, best_lag_or_none, v_{t - lag*}_if_rut_else_none)` (`D5`)."""
    max_k = min(max(0, int(max_rut_lag)), len(history))
    if max_k <= 0:
        return None, None, None
    best_cos = -2.0
    best_lag = 1
    for lag in range(1, max_k + 1):
        prev_v = history[-lag].to(device=v_t.device, dtype=torch.float64)
        cos_val = float(torch.clamp(torch.dot(v_t, prev_v), -1.0, 1.0).item())
        if cos_val > best_cos:
            best_cos = cos_val
            best_lag = lag
    if rut_cosine_threshold is not None and best_cos >= rut_cosine_threshold:
        return best_cos, best_lag, history[-best_lag]
    return best_cos, None, None


@dataclass(frozen=True, slots=True)
class WhitenerState:
    """Centered Ledoit-Wolf precision whitener state in `float64` (`sigma_inv`, `sigma_inv_sqrt`, `sigma_sqrt`)."""

    mu_bg: torch.Tensor                        # float64 [d]
    sigma_inv: torch.Tensor                    # float64 [d, d]
    shrinkage: float                           # rho in [0, 1]
    isotropic_target: float                    # trace(S) / d
    n_samples: int
    d_model: int
    sigma_inv_sqrt: torch.Tensor | None = None  # float64 [d, d]
    sigma_sqrt: torch.Tensor | None = None      # float64 [d, d]


@dataclass(frozen=True, slots=True)
class ConformalGateSpec:
    """Vovk finite-sample split-conformal upper-tail threshold certificate."""

    threshold: float
    alpha: float
    certified_fpr_bound: float
    empirical_fpr: float
    empirical_tpr: float | None
    min_pos_margin: float | None
    n_bg: int
    rank_index_1based: int
    clamped_to_max_bg: bool


def _check_samples(x: torch.Tensor, name: str, min_rows: int) -> None:
    if x.ndim != 2 or x.shape[0] < min_rows or x.shape[1] < 1:
        raise ValueError(f"{name} must have shape [n >= {min_rows}, d >= 1]")
    if not x.is_floating_point() or not torch.isfinite(x).all():
        raise ValueError(f"{name} must contain finite floating-point samples")


def _check_gamma(gamma: float) -> None:
    if not math.isfinite(gamma) or not 0.0 <= gamma <= 2.0:
        raise ValueError("gamma must be finite and lie in [0, 2]")


def _orthonormalize_rows_mgs(rows_f64: torch.Tensor, *, rank_tol: float = 1e-10) -> torch.Tensor:
    """Two-pass modified Gram-Schmidt returning `Q_k` of shape `[d, r]` with `Q_k^T Q_k = I_r`."""
    d = int(rows_f64.shape[1])
    basis: list[torch.Tensor] = []
    for residual in rows_f64.unbind(0):
        for _ in range(2):
            for q in basis:
                residual = residual - q.dot(residual) * q
        norm = torch.linalg.vector_norm(residual)
        if float(norm.item()) > rank_tol:
            basis.append(residual / norm)
            if len(basis) == d:
                break
    return torch.stack(basis, dim=1) if basis else rows_f64.new_empty((d, 0))


def fit_ledoit_wolf(
    x_bg: torch.Tensor,
    *,
    shrinkage_override: float | None = None,
    eps: float = 1e-12,
) -> WhitenerState:
    """Fit centered maximum-likelihood covariance with Ledoit-Wolf isotropic shrinkage."""
    _check_samples(x_bg, "x_bg", 2)
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be finite and positive")
    if shrinkage_override is not None and (
        not math.isfinite(shrinkage_override) or not 0.0 <= shrinkage_override <= 1.0
    ):
        raise ValueError("shrinkage_override must lie in [0, 1]")
    n, d = int(x_bg.shape[0]), int(x_bg.shape[1])
    if shrinkage_override == 0.0 and n <= d:
        raise ValueError("unregularized centered covariance is singular when n <= d")

    x = x_bg.double()
    mu = x.mean(dim=0)
    centered = x - mu
    scaled_samples = centered / math.sqrt(n)
    if n < d:
        v, singular_values, _ = torch.linalg.svd(scaled_samples.T, full_matrices=False)
        vh = v.T
    else:
        _, singular_values, vh = torch.linalg.svd(scaled_samples, full_matrices=False)
    eigenvalues = singular_values.square()
    nu = eigenvalues.sum() / d

    if shrinkage_override is None:
        trace_sq = eigenvalues.square().sum()
        delta_sq = trace_sq / d - nu.square()
        if float(delta_sq.item()) <= eps:
            rho = 1.0
        else:
            row_energy = centered.square().sum(dim=1)
            b_sq = (row_energy.square().sum() / n - trace_sq) / (n * d)
            rho = float((b_sq / delta_sq).clamp(0.0, 1.0).item())
    else:
        rho = float(shrinkage_override)

    target = float(nu.item())
    ridge = max(rho * target, eps)
    if rho == 0.0:
        if n <= d or float(eigenvalues.min().item()) <= eps:
            raise ValueError("unregularized centered covariance is singular")
        precision = (vh.T * eigenvalues.reciprocal()) @ vh
    elif rho == 1.0:
        precision = torch.eye(d, dtype=x.dtype, device=x.device) / ridge
    elif n >= d:
        precision = (vh.T * (ridge + (1.0 - rho) * eigenvalues).reciprocal()) @ vh
    else:
        scaled = (1.0 - rho) * eigenvalues
        weights = scaled / (ridge + scaled)
        precision = -(vh.T * weights) @ vh
        precision.diagonal().add_(1.0)
        precision.div_(ridge)
    inv_sqrt, sq, _ = _compute_sigma_factors(precision, outlier_coords=resolve_outlier_coords_for_dim(d, None))
    return WhitenerState(mu, precision, rho, target, n, d, inv_sqrt, sq)


def fit_symmetric_qr_deflator(
    branch_vectors: torch.Tensor,
    mu_bg: torch.Tensor,
    sigma_inv: torch.Tensor | None = None,
    *,
    sigma_inv_sqrt: torch.Tensor | None = None,
    rank_tol: float = 1e-10,
    outlier_coords: Sequence[int] | None = None,
) -> torch.Tensor:
    """Return an orthonormal `[d, r]` basis `Q_k` in `Sigma_bg^{-1/2}`-whitened space (`S3 P0-4`).
    Note: `save_deflation_safetensors` and `load_deflation_safetensors_cached` store `"basis"` in
    row-major `[r, d]` orientation (`save_deflation_safetensors(path, q_k.T, ...)`)."""
    if not math.isfinite(rank_tol) or rank_tol < 0.0:
        raise ValueError("rank_tol must be finite and nonnegative")
    rows = branch_vectors.unsqueeze(0) if branch_vectors.ndim == 1 else branch_vectors
    if rows.ndim != 2 or min(rows.shape) < 1:
        raise ValueError("branch_vectors must be a nonempty [d] or [k, d] tensor")
    d = int(rows.shape[1])
    if mu_bg.shape != (d,):
        raise ValueError("mu_bg must match the branch dimension")
    if sigma_inv is not None and sigma_inv.shape not in ((d,), (d, d)):
        raise ValueError("sigma_inv must match [d] or [d, d]")
    if sigma_inv_sqrt is not None and sigma_inv_sqrt.shape not in ((d,), (d, d)):
        raise ValueError("sigma_inv_sqrt must match [d] or [d, d]")
    if not rows.is_floating_point() or not mu_bg.is_floating_point():
        raise ValueError("branch_vectors and mu_bg must be floating point")
    if sigma_inv is not None and not sigma_inv.is_floating_point():
        raise ValueError("sigma_inv must be floating point")
    if sigma_inv_sqrt is not None and not sigma_inv_sqrt.is_floating_point():
        raise ValueError("sigma_inv_sqrt must be floating point")

    centered = rows.double() - mu_bg.to(device=rows.device, dtype=torch.float64)
    valid_outliers = list(resolve_outlier_coords_for_dim(d, outlier_coords))
    if valid_outliers:
        centered = centered.clone()
        centered[:, valid_outliers] = 0.0

    inv_sqrt_eff: torch.Tensor | None = None
    if sigma_inv_sqrt is not None:
        inv_sqrt_eff, _, _ = _compute_sigma_sqrt_from_inv_sqrt(
            sigma_inv_sqrt.to(device=rows.device, dtype=torch.float64),
            outlier_coords=valid_outliers,
        )
    elif sigma_inv is not None:
        inv_sqrt_eff, _, _ = _compute_sigma_factors(
            sigma_inv.to(device=rows.device, dtype=torch.float64),
            outlier_coords=valid_outliers,
        )

    if inv_sqrt_eff is not None:
        filtered = (centered * inv_sqrt_eff) if inv_sqrt_eff.ndim == 1 else (centered @ inv_sqrt_eff.T)
    else:
        filtered = centered
    if valid_outliers:
        filtered = filtered.clone()
        filtered[:, valid_outliers] = 0.0
    if not torch.isfinite(filtered).all():
        raise ValueError("whitened branches must be finite")
    return _orthonormalize_rows_mgs(filtered, rank_tol=rank_tol)


def apply_qr_deflation(
    h: torch.Tensor,
    mu_bg: torch.Tensor,
    q_k: torch.Tensor,
    gamma: float = 1.0,
    *,
    sigma_inv: torch.Tensor | None = None,
    sigma_inv_sqrt: torch.Tensor | None = None,
    sigma_sqrt: torch.Tensor | None = None,
    outlier_coords: Sequence[int] | None = None,
) -> torch.Tensor:
    """Apply exact `Sigma_bg^{-1}`-orthogonal projector
    `x' = x - gamma * Sigma_bg^{1/2} Q_k Q_k^T Sigma_bg^{-1/2} (x - mu_bg)` (`P^2 == P` at `gamma = 1`, `S3 P0-4`)."""
    _check_gamma(gamma)
    if h.ndim not in (1, 2, 3) or not h.is_floating_point():
        raise ValueError("h must be floating point with shape [d], [s, d], or [b, s, d]")
    d = int(h.shape[-1])
    if mu_bg.shape != (d,) or q_k.ndim != 2 or int(q_k.shape[0]) != d:
        raise ValueError("mu_bg and q_k must match the activation dimension")
    if int(q_k.shape[1]) == 0 or gamma == 0.0:
        return h.clone()

    x = h.double()
    mu = mu_bg.to(device=x.device, dtype=torch.float64)
    q = q_k.to(device=x.device, dtype=torch.float64)
    valid_outliers = list(resolve_outlier_coords_for_dim(d, outlier_coords))
    if valid_outliers:
        q = q.clone()
        q[valid_outliers, :] = 0.0
    q = _orthonormalize_rows_mgs(q.T)
    if int(q.shape[1]) == 0:
        return h.clone()

    inv_sqrt_eff: torch.Tensor | None = None
    sqrt_eff: torch.Tensor | None = None
    if sigma_inv_sqrt is not None:
        inv_sqrt_eff, sqrt_eff, _ = _compute_sigma_sqrt_from_inv_sqrt(
            sigma_inv_sqrt.to(device=x.device, dtype=torch.float64),
            outlier_coords=valid_outliers,
        )
        if sigma_sqrt is not None and inv_sqrt_eff is not None and not valid_outliers:
            sqrt_eff = sigma_sqrt.to(device=x.device, dtype=torch.float64)
    elif sigma_inv is not None:
        inv_sqrt_eff, sqrt_eff, _ = _compute_sigma_factors(
            sigma_inv.to(device=x.device, dtype=torch.float64),
            outlier_coords=valid_outliers,
        )

    centered = x - mu
    if valid_outliers:
        centered = centered.clone()
        centered[..., valid_outliers] = 0.0

    if inv_sqrt_eff is not None and sqrt_eff is not None:
        whitened = (centered * inv_sqrt_eff) if inv_sqrt_eff.ndim == 1 else (centered @ inv_sqrt_eff.T)
        proj_w = (whitened @ q) @ q.T
        projected = (proj_w * sqrt_eff) if sqrt_eff.ndim == 1 else (proj_w @ sqrt_eff.T)
    else:
        projected = (centered @ q) @ q.T

    out = x - gamma * projected
    if valid_outliers:
        out[..., valid_outliers] = x[..., valid_outliers]
    return out.to(h.dtype)


def qr_deflation_spectral_norm(d_model: int, q_k: torch.Tensor, gamma: float = 1.0) -> float:
    """Compute exact operator 2-norm `||I_d - gamma Q_k Q_k^T||_2` (`1.0` whenever `0 < rank(Q_k) < d` and `gamma in [0, 2]`)."""
    _check_gamma(gamma)
    if d_model < 1 or q_k.ndim != 2 or int(q_k.shape[0]) != d_model:
        raise ValueError("q_k must have shape [d_model, r]")
    q = q_k.double()
    op = torch.eye(d_model, dtype=torch.float64, device=q.device)
    if int(q.shape[1]) > 0 and gamma != 0.0:
        op = op - gamma * (q @ q.T)
    return float(torch.linalg.matrix_norm(op, ord=2).item())


def _scores64(scores: torch.Tensor, name: str) -> torch.Tensor:
    if scores.ndim != 1 or scores.numel() == 0 or scores.is_complex():
        raise ValueError(f"{name} must be a nonempty real vector")
    if not torch.isfinite(scores).all():
        raise ValueError(f"{name} must contain finite scores")
    return scores.double()


def calibrate_conformal_threshold(
    scores_bg: torch.Tensor,
    scores_pos: torch.Tensor | None = None,
    alpha: float = 0.0025,
    *,
    strict_infinite_tail: bool = False,
) -> ConformalGateSpec:
    """Calibrate Vovk finite-sample split-conformal upper-tail threshold for exchangeable background scores."""
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    bg = _scores64(scores_bg, "scores_bg").sort().values
    n = int(bg.numel())
    m = n + 1
    tail_count = round(m * alpha)
    if tail_count / m > alpha:
        tail_count -= 1
    rank = m - tail_count
    clamped = rank > n and not strict_infinite_tail
    if clamped:
        rank = n
    threshold = float(bg[rank - 1].item()) if rank <= n else math.inf
    tpr: float | None = None
    margin: float | None = None
    if scores_pos is not None:
        pos = _scores64(scores_pos, "scores_pos")
        tpr = float((pos > threshold).double().mean().item())
        margin = float((pos.min() - threshold).item())
    return ConformalGateSpec(
        threshold=threshold,
        alpha=alpha,
        certified_fpr_bound=(n + 1 - rank) / (n + 1),
        empirical_fpr=float((bg > threshold).double().mean().item()),
        empirical_tpr=tpr,
        min_pos_margin=margin,
        n_bg=n,
        rank_index_1based=rank,
        clamped_to_max_bg=clamped,
    )


def fit_conformal_fisher_gate(
    x_pos: torch.Tensor,
    x_bg: torch.Tensor,
    *,
    whitener: WhitenerState | None = None,
    alpha: float = 0.0025,
) -> tuple[torch.Tensor, float, ConformalGateSpec]:
    """Return unit Fisher direction, additive bias `-threshold`, and Vovk split-conformal diagnostics."""
    _check_samples(x_pos, "x_pos", 1)
    if whitener is None:
        whitener = fit_ledoit_wolf(x_bg)
    else:
        _check_samples(x_bg, "x_bg", 1)
    d = int(x_bg.shape[1])
    if int(x_pos.shape[1]) != d or whitener.d_model != d:
        raise ValueError("x_pos, x_bg and whitener must share the feature dimension")
    if whitener.mu_bg.shape != (d,) or whitener.sigma_inv.shape != (d, d):
        raise ValueError("invalid whitener tensor shapes")
    bg = x_bg.double()
    pos = x_pos.to(bg)
    direction = whitener.sigma_inv.to(bg) @ (pos.mean(dim=0) - whitener.mu_bg.to(bg))
    norm = torch.linalg.vector_norm(direction)
    if not math.isfinite(float(norm.item())) or float(norm.item()) <= 1e-12:
        raise ValueError("the Fisher direction must have finite, nonzero norm")
    w = direction / norm
    spec = calibrate_conformal_threshold(bg @ w, pos @ w, alpha)
    return w, -spec.threshold, spec


def shannon_entropy_weighted_kl(
    logits_p: torch.Tensor,
    logits_q: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute Shannon-entropy-weighted chain-rule KL `(sum_t H(P_t) KL(P_t || Q_t)) / sum_t H(P_t)` in nats."""
    if logits_p.shape != logits_q.shape or logits_p.ndim < 1 or int(logits_p.shape[-1]) < 1:
        raise ValueError(f"logits_p {tuple(logits_p.shape)} and logits_q {tuple(logits_q.shape)} must share [..., V >= 1]")
    if not logits_p.is_floating_point() or not logits_q.is_floating_point():
        raise ValueError("logits_p and logits_q must be floating-point tensors")
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be finite and positive")

    log_p = F.log_softmax(logits_p.double(), dim=-1)
    log_q = F.log_softmax(logits_q.double(), dim=-1)
    p = log_p.exp()
    entropy = -(p * log_p).sum(dim=-1).clamp_min(0.0)
    kl_per_step = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
    if kl_per_step.ndim == 0:
        return kl_per_step
    total_entropy = entropy.sum()
    if float(total_entropy.item()) <= eps:
        return kl_per_step.mean()
    return (entropy * kl_per_step).sum() / total_entropy
