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
from worker_common.deflation import (
    CachedDeflationBasis,
    DEFAULT_CARRIER_SPIKE_RMS_CLIP,
    DEFLATION_SAFETENSORS_LRU_CAP,
    EMPIRICAL_OUTLIER_COORDS,
    WhitenerState,
    clear_deflation_safetensors_cache,
    compute_sigma_factors as _compute_sigma_factors,
    compute_sigma_sqrt_from_inv_sqrt as _compute_sigma_sqrt_from_inv_sqrt,
    deflation_safetensors_cache_keys,
    fit_ledoit_wolf,
    load_deflation_safetensors_cached,
    resolve_outlier_coords_for_dim,
    save_deflation_safetensors_with_metadata,
)

DEFAULT_MAX_RUT_LAG: int = 4
INKLING_CARRIER_OUTLIER_COORDS: tuple[int, ...] = EMPIRICAL_OUTLIER_COORDS
MAX_INKLING_CARRIER_OUTLIER_COORD: int = max(EMPIRICAL_OUTLIER_COORDS)


def _compute_sigma_inv_sqrt(sigma_inv_f64: torch.Tensor) -> tuple[torch.Tensor | None, bool]:
    """Compute symmetric PSD matrix square root `Sigma_bg^{-1/2}` and detect identity precision."""
    inv_sqrt, _, is_ident = _compute_sigma_factors(sigma_inv_f64)
    return inv_sqrt, is_ident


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
    """Persist row-major `[k, D]` `"basis"` via shared `worker_common.deflation` writer, returning `spec_sha16`."""
    spec_sha16, _ = save_deflation_safetensors_with_metadata(
        output_path,
        basis,
        d_model=d_model,
        mu_bg=mu_bg,
        sigma_inv=sigma_inv,
        sigma_inv_sqrt=sigma_inv_sqrt,
        sigma_sqrt=sigma_sqrt,
        dtype=dtype,
    )
    return spec_sha16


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
    """Two-pass Gram-Schmidt returning `Q_k` of shape `[d, r]` with `Q_k^T Q_k = I_r`."""
    from worker_common.deflation import orthonormalize_rows_cgs2

    q_cols, _ = orthonormalize_rows_cgs2(rows_f64, rank_tol=rank_tol)
    return q_cols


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
