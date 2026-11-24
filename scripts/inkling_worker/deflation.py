"""`Visit-41` (`17@2`) `SymmetricQrDeflator`, `.safetensors` content-addressed basis LRU cache,
period-`1..4` whitened rut detector, Ledoit-Wolf shrinkage whitener, Vovk split-conformal
threshold calibration, and Shannon-entropy-weighted chain-rule KL (`ADR-03`, `D1`, `D5`)."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import math
from operator import index
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.hooks import RemovableHandle

from worker_common.banks import INKLING_2_MINI_HIDDEN_SIZE

DEFAULT_MAX_RUT_LAG: int = 4
DEFAULT_CARRIER_SPIKE_RMS_CLIP: float = 6.0
DEFLATION_SAFETENSORS_LRU_CAP: int = 64
INKLING_CARRIER_OUTLIER_COORDS: tuple[int, ...] = (
    2027,
    1943,
    1206,
    2230,
    1549,
    378,
    808,
    2117,
)
MAX_INKLING_CARRIER_OUTLIER_COORD: int = max(INKLING_CARRIER_OUTLIER_COORDS)


@dataclass(frozen=True, slots=True)
class CachedDeflationBasis:
    """Content-addressed `.safetensors` deflation basis + optional background whitener (`D1`)."""

    cache_key: str
    basis: torch.Tensor                  # float64 [k, d] on CPU
    mu_bg: torch.Tensor | None           # float64 [d] on CPU
    sigma_inv: torch.Tensor | None       # float64 [d, d] or [d] on CPU
    sigma_inv_sqrt: torch.Tensor | None  # float64 [d, d] or [d] on CPU
    sigma_inv_is_identity: bool


_DEFLATION_SAFETENSORS_LRU: OrderedDict[str, CachedDeflationBasis] = OrderedDict()


def clear_deflation_safetensors_cache() -> None:
    """Clear the worker's in-memory `.safetensors` deflation basis LRU cache."""
    _DEFLATION_SAFETENSORS_LRU.clear()


def deflation_safetensors_cache_keys() -> list[str]:
    """Return current `.safetensors` deflation LRU keys in least-to-most-recently-used order."""
    return list(_DEFLATION_SAFETENSORS_LRU.keys())


def _compute_sigma_inv_sqrt(sigma_inv_f64: torch.Tensor) -> tuple[torch.Tensor | None, bool]:
    """Compute symmetric PSD matrix square root `Sigma_bg^{-1/2}` and detect identity precision."""
    if sigma_inv_f64.ndim == 1:
        is_ident = bool(torch.allclose(sigma_inv_f64, torch.ones_like(sigma_inv_f64), atol=1e-7, rtol=1e-5))
        if is_ident:
            return None, True
        return sigma_inv_f64.clamp_min(0.0).sqrt().contiguous(), False
    if sigma_inv_f64.ndim == 2 and sigma_inv_f64.shape[0] == sigma_inv_f64.shape[1]:
        d = int(sigma_inv_f64.shape[0])
        eye = torch.eye(d, dtype=torch.float64, device=sigma_inv_f64.device)
        if bool(torch.allclose(sigma_inv_f64, eye, atol=1e-7, rtol=1e-5)):
            return None, True
        sym = 0.5 * (sigma_inv_f64 + sigma_inv_f64.T)
        evals, evecs = torch.linalg.eigh(sym)
        sqrt_mat = (evecs * evals.clamp_min(0.0).sqrt()) @ evecs.T
        return sqrt_mat.contiguous(), False
    raise ValueError(f"sigma_inv must have shape [d] or [d, d], got {tuple(sigma_inv_f64.shape)}")


def load_deflation_safetensors_cached(
    safetensors_path: Path | str | None,
    *,
    spec_sha16: str | None = None,
    cache_key_override: str | None = None,
    d_model: int | None = None,
) -> CachedDeflationBasis:
    """Load `"basis"` (`[k, D]`) and optional `"mu_bg"`, `"sigma_inv"` from `.safetensors`,
    caching in an LRU dict keyed by `spec_sha16` for zero JSON float transmission (`D1`)."""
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

    sigma_inv_f64: torch.Tensor | None = None
    sigma_inv_sqrt_f64: torch.Tensor | None = None
    is_identity = True

    if raw_sigma_inv_sqrt is not None:
        s_sq = raw_sigma_inv_sqrt.detach().to(device="cpu", dtype=torch.float64)
        if s_sq.shape not in ((dim,), (dim, dim)) or not torch.isfinite(s_sq).all():
            raise ValueError(f"Invalid 'sigma_inv_sqrt' shape {tuple(s_sq.shape)} for d={dim}")
        if s_sq.ndim == 1:
            is_identity = bool(torch.allclose(s_sq, torch.ones_like(s_sq), atol=1e-7, rtol=1e-5))
        else:
            is_identity = bool(torch.allclose(s_sq, torch.eye(dim, dtype=torch.float64), atol=1e-7, rtol=1e-5))
        sigma_inv_sqrt_f64 = None if is_identity else s_sq.contiguous()
    if raw_sigma_inv is not None:
        s_inv = raw_sigma_inv.detach().to(device="cpu", dtype=torch.float64)
        if s_inv.shape not in ((dim,), (dim, dim)) or not torch.isfinite(s_inv).all():
            raise ValueError(f"Invalid 'sigma_inv' shape {tuple(s_inv.shape)} for d={dim}")
        sigma_inv_f64 = s_inv.contiguous()
        if raw_sigma_inv_sqrt is None:
            sigma_inv_sqrt_f64, is_identity = _compute_sigma_inv_sqrt(sigma_inv_f64)

    entry = CachedDeflationBasis(
        cache_key=sha_key,
        basis=basis_f64,
        mu_bg=mu_f64,
        sigma_inv=sigma_inv_f64,
        sigma_inv_sqrt=sigma_inv_sqrt_f64,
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
    dtype: torch.dtype = torch.float32,
) -> str:
    """Persist a `[k, D]` deflation `"basis"` (plus optional `"mu_bg"`, `"sigma_inv"`, `"sigma_inv_sqrt"`)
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
    """Compute whitened unit vector `normalize(clip_6rms(Sigma_bg^{-1/2}(h_t - mu_bg)))`, applying
    empirical carrier-outlier masking `INKLING_CARRIER_OUTLIER_COORDS` (`max(INKLING_CARRIER_OUTLIER_COORDS) < d`,
    e.g. `INKLING_2_MINI_HIDDEN_SIZE == 2304`) and `6.0 * bulk_rms` trimmed spike clipping matching Rust
    `trace_deck.rs` (`D5`)."""
    vec = h_vec.detach().double().reshape(-1, int(h_vec.shape[-1]))[-1].clone()
    d = int(vec.shape[0])
    if d == 0 or not torch.isfinite(vec).all():
        return None
    if mu_bg is not None:
        vec = vec - mu_bg.to(device=vec.device, dtype=torch.float64)

    if sigma_inv_is_identity or sigma_inv_sqrt is None:
        if outlier_coords is not None:
            valid_mask = [int(c) for c in outlier_coords if 0 <= int(c) < d]
        elif MAX_INKLING_CARRIER_OUTLIER_COORD < d:
            valid_mask = [int(c) for c in INKLING_CARRIER_OUTLIER_COORDS if 0 <= int(c) < d]
        else:
            valid_mask = []
        if valid_mask:
            vec[valid_mask] = 0.0
    else:
        sq = sigma_inv_sqrt.to(device=vec.device, dtype=torch.float64)
        vec = (sq * vec) if sq.ndim == 1 else (sq @ vec)
        if outlier_coords is not None:
            valid_mask = [int(c) for c in outlier_coords if 0 <= int(c) < d]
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
    """Centered Ledoit-Wolf precision whitener state in `float64`."""

    mu_bg: torch.Tensor       # float64 [d]
    sigma_inv: torch.Tensor   # float64 [d, d]
    shrinkage: float          # rho in [0, 1]
    isotropic_target: float   # trace(S) / d
    n_samples: int
    d_model: int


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
    return WhitenerState(mu, precision, rho, target, n, d)


def fit_symmetric_qr_deflator(
    branch_vectors: torch.Tensor,
    mu_bg: torch.Tensor,
    sigma_inv: torch.Tensor | None = None,
    *,
    rank_tol: float = 1e-10,
    outlier_coords: Sequence[int] = (),
) -> torch.Tensor:
    """Return an orthonormal `[d, r]` basis `Q_k` of the precision-filtered branch span.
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
    if sigma_inv is not None and sigma_inv.shape != (d, d):
        raise ValueError("sigma_inv must match (d, d)")
    if not rows.is_floating_point() or not mu_bg.is_floating_point():
        raise ValueError("branch_vectors and mu_bg must be floating point")
    if sigma_inv is not None and not sigma_inv.is_floating_point():
        raise ValueError("sigma_inv must be floating point")

    centered = rows.double() - mu_bg.to(device=rows.device, dtype=torch.float64)
    valid_outliers = [int(c) for c in outlier_coords if 0 <= int(c) < d]
    if valid_outliers:
        centered = centered.clone()
        centered[:, valid_outliers] = 0.0
    filtered = (
        centered @ sigma_inv.to(device=rows.device, dtype=torch.float64)
        if sigma_inv is not None
        else centered
    )
    if valid_outliers:
        filtered = filtered.clone()
        filtered[:, valid_outliers] = 0.0
    if not torch.isfinite(filtered).all():
        raise ValueError("precision-filtered branches must be finite")
    return _orthonormalize_rows_mgs(filtered, rank_tol=rank_tol)


def apply_qr_deflation(
    h: torch.Tensor,
    mu_bg: torch.Tensor,
    q_k: torch.Tensor,
    gamma: float = 1.0,
    *,
    outlier_coords: Sequence[int] = (),
) -> torch.Tensor:
    """Apply symmetric orthogonal deflation `(I - gamma Q_k Q_k^T)` (`||I - gamma Q_k Q_k^T||_2 == 1.0`)."""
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
    valid_outliers = [int(c) for c in outlier_coords if 0 <= int(c) < d]
    if valid_outliers:
        q = q.clone()
        q[valid_outliers, :] = 0.0
        q = _orthonormalize_rows_mgs(q.T)
        if int(q.shape[1]) == 0:
            return h.clone()

    centered = x - mu
    if valid_outliers:
        centered = centered.clone()
        centered[..., valid_outliers] = 0.0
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


class Visit41DeflationStepper:
    """Track `<|content_thinking|>` at `Visit 41` (`17@2`): detect period-`1..max_rut_lag` whitened
    cosine ruts (`>= rut_cosine_threshold`, default `0.98`) and apply symmetric QR deflation (`D1`, `D5`)."""

    def __init__(
        self,
        mu_bg: torch.Tensor,
        q_k: torch.Tensor,
        gamma: float = 1.0,
        target_visit: int = 41,
        max_tokens: int = 12,
        core_passes: int = 3,
        target_pass_0idx: int = 2,
        *,
        rut_cosine_threshold: float | None = None,
        auto_deflate_on_rut: bool = True,
        outlier_coords: Sequence[int] | None = None,
        sigma_inv: torch.Tensor | None = None,
        sigma_inv_sqrt: torch.Tensor | None = None,
        sigma_inv_is_identity: bool | None = None,
        max_rut_lag: int = DEFAULT_MAX_RUT_LAG,
        prior_turn_history: Sequence[torch.Tensor] = (),
        spec_sha16: str | None = None,
    ) -> None:
        _check_gamma(gamma)
        d = int(mu_bg.shape[0]) if mu_bg.ndim == 1 else -1
        if d < 1 or q_k.ndim != 2 or int(q_k.shape[0]) != d:
            raise ValueError("mu_bg [d] and q_k [d, r] must match feature dimension d >= 1")
        if rut_cosine_threshold is not None and (
            not math.isfinite(rut_cosine_threshold) or not -1.0 <= rut_cosine_threshold <= 1.0
        ):
            raise ValueError("rut_cosine_threshold must lie in [-1, 1]")
        self.mu_bg = mu_bg.detach().double()
        self.q_k = _orthonormalize_rows_mgs(q_k.detach().double().T) if int(q_k.shape[1]) > 0 else q_k.detach().double()
        self.gamma = float(gamma)
        self.target_visit = index(target_visit)
        self.max_tokens = index(max_tokens)
        self.core_passes = index(core_passes)
        self.target_pass_0idx = index(target_pass_0idx)
        self.max_rut_lag = max(1, index(max_rut_lag))
        if self.max_tokens < 0 or not 0 <= self.target_pass_0idx < self.core_passes:
            raise ValueError("invalid token budget or target pass")
        self.rut_cosine_threshold = rut_cosine_threshold
        self.auto_deflate_on_rut = bool(auto_deflate_on_rut)
        self.spec_sha16 = str(spec_sha16).strip() if spec_sha16 else None

        if sigma_inv_sqrt is not None:
            self.sigma_inv_sqrt: torch.Tensor | None = sigma_inv_sqrt.detach().double()
            self.sigma_inv_is_identity = bool(sigma_inv_is_identity) if sigma_inv_is_identity is not None else False
        elif sigma_inv is not None:
            sq, is_ident = _compute_sigma_inv_sqrt(sigma_inv.detach().double())
            self.sigma_inv_sqrt = sq
            self.sigma_inv_is_identity = is_ident if sigma_inv_is_identity is None else bool(sigma_inv_is_identity)
        else:
            self.sigma_inv_sqrt = None
            self.sigma_inv_is_identity = True if sigma_inv_is_identity is None else bool(sigma_inv_is_identity)

        self._explicit_outlier_coords: tuple[int, ...] | None = (
            None
            if outlier_coords is None
            else tuple(int(c) for c in outlier_coords if 0 <= int(c) < d)
        )
        if self._explicit_outlier_coords is not None:
            self.outlier_coords = self._explicit_outlier_coords
        elif self.sigma_inv_is_identity and MAX_INKLING_CARRIER_OUTLIER_COORD < d:
            self.outlier_coords = tuple(c for c in INKLING_CARRIER_OUTLIER_COORDS if 0 <= c < d)
        else:
            self.outlier_coords = ()

        self._prior_turn_history: list[torch.Tensor] = [
            v.detach().to(device="cpu", dtype=torch.float64) for v in prior_turn_history
        ]
        self._armed = False
        self._steps_applied = 0
        self._cursor_v_history: list[torch.Tensor] = []
        self._turn_v_sum: torch.Tensor | None = None
        self._turn_v_count: int = 0
        self._rut_events = 0
        self._rut_streak = 0
        self._max_adjacent_cosine = -1.0
        self._v41_whitened_max_lag4_cos: float | None = None
        self._dynamic_rut_q: torch.Tensor = self.mu_bg.new_empty((d, 0))

    @classmethod
    def from_wire_spec(
        cls,
        raw_spec: dict[str, Any] | None,
        *,
        d_model: int,
        device: torch.device | str = "cpu",
        max_tokens: int = 64,
        prior_turn_history: Sequence[torch.Tensor] = (),
        blob_store: Any = None,
    ) -> Visit41DeflationStepper | None:
        """Construct an armed `Visit41DeflationStepper` from `Visit41DeflationWireSpec` JSON or `.safetensors`."""
        if raw_spec is None:
            return None
        gamma = float(raw_spec.get("gamma", 1.0))
        raw_vecs = raw_spec.get("prior_whitened_vectors") or []
        rut_thresh_raw = raw_spec.get("rut_cosine_threshold", 0.98)
        rut_thresh = float(rut_thresh_raw) if rut_thresh_raw is not None else None
        max_rut_lag = max(1, int(raw_spec.get("max_rut_lag", DEFAULT_MAX_RUT_LAG) or DEFAULT_MAX_RUT_LAG))
        spec_sha16_raw = raw_spec.get("spec_sha16")
        spec_sha16 = str(spec_sha16_raw).strip() if spec_sha16_raw is not None and str(spec_sha16_raw).strip() else None
        st_path_raw = raw_spec.get("safetensors_path")
        st_path = str(st_path_raw).strip() if st_path_raw is not None and str(st_path_raw).strip() else None
        st_blob_raw = raw_spec.get("safetensors_blob_sha256")
        st_blob_sha = str(st_blob_raw).strip() if st_blob_raw is not None and str(st_blob_raw).strip() else None

        mu_bg = torch.zeros((d_model,), dtype=torch.float64, device=device)
        sigma_inv_sqrt: torch.Tensor | None = None
        sigma_inv_is_identity = True
        basis_rows_list: list[torch.Tensor] = []

        cached: CachedDeflationBasis | None = None
        if st_blob_sha is not None:
            if blob_store is None:
                raise ValueError("safetensors_blob_sha256 requires an active BlobStore")
            resolved_blob = blob_store.require_path(st_blob_sha)
            cached = load_deflation_safetensors_cached(
                resolved_blob,
                spec_sha16=spec_sha16,
                cache_key_override=f"blob:{st_blob_sha}",
                d_model=d_model,
            )
        elif st_path is not None:
            cached = load_deflation_safetensors_cached(
                st_path,
                spec_sha16=spec_sha16,
                d_model=d_model,
            )

        if cached is not None:
            if cached.mu_bg is not None:
                mu_bg = cached.mu_bg.to(device=device, dtype=torch.float64)
            if cached.sigma_inv_sqrt is not None:
                sigma_inv_sqrt = cached.sigma_inv_sqrt.to(device=device, dtype=torch.float64)
            sigma_inv_is_identity = cached.sigma_inv_is_identity
            if int(cached.basis.shape[0]) > 0:
                basis_rows_list.append(cached.basis.to(device=device, dtype=torch.float64))

        if raw_vecs:
            mat = torch.tensor(raw_vecs, dtype=torch.float64, device=device)
            if mat.ndim != 2 or int(mat.shape[1]) != d_model:
                raise ValueError(
                    f"prior_whitened_vectors shape {tuple(mat.shape)} incompatible with d_model={d_model}"
                )
            basis_rows_list.append(mat)

        if basis_rows_list:
            all_rows = torch.cat(basis_rows_list, dim=0)
            q_k = _orthonormalize_rows_mgs(all_rows)
        else:
            q_k = torch.empty((d_model, 0), dtype=torch.float64, device=device)

        stepper = cls(
            mu_bg=mu_bg,
            q_k=q_k,
            gamma=gamma,
            max_tokens=max_tokens,
            rut_cosine_threshold=rut_thresh,
            auto_deflate_on_rut=True,
            sigma_inv_sqrt=sigma_inv_sqrt,
            sigma_inv_is_identity=sigma_inv_is_identity,
            max_rut_lag=max_rut_lag,
            prior_turn_history=prior_turn_history,
            spec_sha16=spec_sha16,
        )
        stepper.arm()
        return stepper

    @property
    def is_armed(self) -> bool:
        return self._armed

    @property
    def steps_applied(self) -> int:
        return self._steps_applied

    @property
    def rut_events(self) -> int:
        return self._rut_events

    @property
    def rut_streak(self) -> int:
        return self._rut_streak

    @property
    def max_adjacent_cosine(self) -> float:
        return self._max_adjacent_cosine

    @property
    def v41_whitened_max_lag4_cos(self) -> float | None:
        return self._v41_whitened_max_lag4_cos

    def arm(self) -> None:
        self._armed = True

    def disarm(self) -> None:
        self._armed = False

    def reset(self) -> None:
        """Start a fresh token budget and clear transient rut-tracking state while preserving arming."""
        self._steps_applied = 0
        self._cursor_v_history.clear()
        self._turn_v_sum = None
        self._turn_v_count = 0
        self._rut_streak = 0
        self._v41_whitened_max_lag4_cos = None
        self._dynamic_rut_q = self.mu_bg.new_empty((int(self.mu_bg.shape[0]), 0))

    def whiten_vector(self, h_vec: torch.Tensor) -> torch.Tensor | None:
        """Whiten and unit-normalize a `Visit-41` activation vector under this stepper's whitener."""
        return whiten_visit41_vector(
            h_vec,
            self.mu_bg,
            self.sigma_inv_sqrt,
            sigma_inv_is_identity=self.sigma_inv_is_identity,
            outlier_coords=self._explicit_outlier_coords,
        )

    def finalized_turn_whitened_vector(self) -> torch.Tensor | None:
        """Return the unit-normalized whitened `Visit-41` vector summarized across this turn."""
        if self._turn_v_sum is None or self._turn_v_count <= 0:
            return None
        avg = self._turn_v_sum / float(self._turn_v_count)
        norm = float(torch.linalg.vector_norm(avg).item())
        if not math.isfinite(norm) or norm <= 1e-12:
            return None
        return (avg / norm).detach().to(device="cpu", dtype=torch.float64).contiguous()

    def observe_passive_turn_vector(self, h: torch.Tensor) -> None:
        """Record `Visit-41` turn state and update `v41_whitened_max_lag4_cos` without deflating `h`."""
        last_row = h.reshape(-1, int(h.shape[-1]))[-1]
        v_cur = self.whiten_vector(last_row)
        if v_cur is None:
            return
        v_cpu = v_cur.detach().to(device="cpu", dtype=torch.float64)
        self._turn_v_sum = v_cpu.clone() if self._turn_v_sum is None else (self._turn_v_sum + v_cpu)
        self._turn_v_count += 1
        if self._prior_turn_history:
            t_cos, _, _ = evaluate_multilag_whitened_rut(
                v_cpu,
                self._prior_turn_history,
                max_rut_lag=self.max_rut_lag,
                rut_cosine_threshold=self.rut_cosine_threshold,
            )
            if t_cos is not None:
                self._v41_whitened_max_lag4_cos = (
                    t_cos
                    if self._v41_whitened_max_lag4_cos is None
                    else max(self._v41_whitened_max_lag4_cos, t_cos)
                )

    def _append_dynamic_rut_direction(self, rut_vec: torch.Tensor, device: torch.device) -> None:
        if int(self._dynamic_rut_q.shape[1]) >= 8:
            return
        vec_dev = rut_vec.to(device=device, dtype=torch.float64).clone()
        if self.outlier_coords:
            vec_dev[list(self.outlier_coords)] = 0.0
        rows_cat = (
            torch.cat([self._dynamic_rut_q.to(device).T, vec_dev.unsqueeze(0)], dim=0)
            if int(self._dynamic_rut_q.shape[1]) > 0
            else vec_dev.unsqueeze(0)
        )
        self._dynamic_rut_q = _orthonormalize_rows_mgs(rows_cat)

    def _effective_basis(self, device: torch.device) -> torch.Tensor:
        q_static = self.q_k.to(device=device, dtype=torch.float64)
        q_dyn = self._dynamic_rut_q.to(device=device, dtype=torch.float64)
        if int(q_dyn.shape[1]) == 0:
            return q_static
        if int(q_static.shape[1]) == 0:
            return q_dyn
        combined = torch.cat([q_static.T, q_dyn.T], dim=0)
        return _orthonormalize_rows_mgs(combined)

    def _track_multilag_cosine_and_rut(
        self,
        h: torch.Tensor,
        *,
        track_intra_step: bool = True,
    ) -> bool:
        """Update period-`1..max_rut_lag` whitened cosine across prior turns and sequence steps."""
        seq_2d = h.reshape(-1, int(h.shape[-1])).detach().double()
        rut_hit = False
        history_cap = max(8, self.max_rut_lag)

        for row in seq_2d.unbind(0):
            v_cur = self.whiten_vector(row)
            if v_cur is None:
                continue
            v_cpu = v_cur.detach().to(device="cpu", dtype=torch.float64)
            self._turn_v_sum = v_cpu.clone() if self._turn_v_sum is None else (self._turn_v_sum + v_cpu)
            self._turn_v_count += 1

            step_hit = False
            if self._prior_turn_history:
                turn_cos, _, turn_rut_vec = evaluate_multilag_whitened_rut(
                    v_cpu,
                    self._prior_turn_history,
                    max_rut_lag=self.max_rut_lag,
                    rut_cosine_threshold=self.rut_cosine_threshold,
                )
                if turn_cos is not None:
                    self._v41_whitened_max_lag4_cos = (
                        turn_cos
                        if self._v41_whitened_max_lag4_cos is None
                        else max(self._v41_whitened_max_lag4_cos, turn_cos)
                    )
                    self._max_adjacent_cosine = max(self._max_adjacent_cosine, turn_cos)
                if turn_rut_vec is not None:
                    step_hit = True
                    if self.auto_deflate_on_rut:
                        self._append_dynamic_rut_direction(turn_rut_vec, row.device)
                        self._armed = True

            if track_intra_step and self._cursor_v_history:
                intra_cos, _, intra_rut_vec = evaluate_multilag_whitened_rut(
                    v_cur,
                    self._cursor_v_history,
                    max_rut_lag=self.max_rut_lag,
                    rut_cosine_threshold=self.rut_cosine_threshold,
                )
                if intra_cos is not None:
                    self._max_adjacent_cosine = max(self._max_adjacent_cosine, intra_cos)
                if intra_rut_vec is not None:
                    step_hit = True
                    if self.auto_deflate_on_rut:
                        self._append_dynamic_rut_direction(intra_rut_vec, row.device)

            if step_hit:
                self._rut_events += 1
                self._rut_streak += 1
                rut_hit = True
            elif track_intra_step and (self._cursor_v_history or self._prior_turn_history):
                self._rut_streak = 0

            if track_intra_step:
                self._cursor_v_history.append(v_cur)
                if len(self._cursor_v_history) > history_cap:
                    del self._cursor_v_history[: len(self._cursor_v_history) - history_cap]

        return rut_hit

    def step_visit(
        self,
        visit_idx: int,
        h: torch.Tensor,
        *,
        active_thinking: bool = True,
        track_intra_step: bool = True,
    ) -> torch.Tensor:
        """Spend one budget token per leading sequence position at `target_visit` during active thinking."""
        if not active_thinking or visit_idx != self.target_visit:
            return h
        if h.ndim not in (1, 2, 3):
            raise ValueError("expected a vector, sequence, or batch of sequences")

        if self.rut_cosine_threshold is not None or self._prior_turn_history:
            self._track_multilag_cosine_and_rut(h, track_intra_step=track_intra_step)

        remaining = self.max_tokens - self._steps_applied
        if not self._armed or remaining <= 0:
            return h
        q_eff = self._effective_basis(h.device)
        if int(q_eff.shape[1]) == 0 or self.gamma == 0.0:
            return h

        length = 1 if h.ndim == 1 else int(h.shape[-2])
        take = min(length, remaining)
        if take <= 0:
            return h
        if take == length:
            out = apply_qr_deflation(
                h, self.mu_bg, q_eff, self.gamma, outlier_coords=self.outlier_coords
            )
        else:
            out = h.clone()
            out[..., :take, :] = apply_qr_deflation(
                h[..., :take, :],
                self.mu_bg,
                q_eff,
                self.gamma,
                outlier_coords=self.outlier_coords,
            )
        self._steps_applied += take
        # Record post-deflation state in turn summary when deflation actively modified `h`:
        last_post = out.reshape(-1, int(out.shape[-1]))[-1]
        v_post = self.whiten_vector(last_post)
        if v_post is not None:
            self._turn_v_sum = v_post.detach().to(device="cpu", dtype=torch.float64)
            self._turn_v_count = 1
        return out

    def attach_layer17_hook(self, layer_17_module: torch.nn.Module) -> RemovableHandle:
        """Mount onto physical `layers[17]` before Pass 1; fires strictly on Pass 3 (`target_pass_0idx == 2`)."""
        call_idx = 0

        def on_forward(_module: torch.nn.Module, _inputs: tuple[object, ...], output: Any) -> Any:
            nonlocal call_idx
            phase = call_idx % self.core_passes
            call_idx += 1
            if phase != self.target_pass_0idx:
                return None
            hidden = output[0] if isinstance(output, tuple) else output
            updated = self.step_visit(self.target_visit, hidden)
            if updated is hidden:
                return None
            if isinstance(output, tuple):
                return (updated, *output[1:])
            return updated

        return layer_17_module.register_forward_hook(on_forward)
