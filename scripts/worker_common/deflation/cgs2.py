"""Shared numerical 2-pass Classical Gram-Schmidt (`CGS2`), Ledoit-Wolf whitening,
retained/outlier coordinate masking, and `Deflated@K` / `Random@K` / `ShamDeflate@K`
projectors across `qwen_worker` and `inkling_worker`."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import math

import torch

from ..banks import INKLING_2_MINI_HIDDEN_SIZE, DiscoveryArm

DEFAULT_CARRIER_SPIKE_RMS_CLIP: float = 6.0
DEFAULT_PIN_SUBSPACE_RANK: int = 4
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


@dataclass(frozen=True, slots=True)
class WhitenerState:
    """Centered Ledoit-Wolf precision whitener state in `float64`."""

    mu_bg: torch.Tensor
    sigma_inv: torch.Tensor
    shrinkage: float
    isotropic_target: float
    n_samples: int
    d_model: int
    sigma_inv_sqrt: torch.Tensor | None = None
    sigma_sqrt: torch.Tensor | None = None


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


def build_retained_keep_mask(
    d_model: int,
    *,
    outlier_coords: Sequence[int] | None = None,
    retained_coords: Sequence[int] | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build `[d_model]` `float64` keep-mask (`1.0` on retained coordinates, `0.0` on excluded coordinates)."""
    dev = torch.device(device)
    if retained_coords is not None:
        mask = torch.zeros((d_model,), dtype=torch.float64, device=dev)
        for raw_c in retained_coords:
            c = int(raw_c)
            if 0 <= c < d_model:
                mask[c : c + 1].fill_(1.0)
    else:
        mask = torch.ones((d_model,), dtype=torch.float64, device=dev)
    for raw_out in resolve_outlier_coords_for_dim(d_model, outlier_coords):
        mask[raw_out : raw_out + 1].zero_()
    return mask


def _resolve_active_coord_mask(
    d: int,
    outlier_coords: Sequence[int],
    keep_mask: torch.Tensor | None,
    dev: torch.device,
) -> tuple[torch.Tensor, bool]:
    act = torch.ones((d,), dtype=torch.float64, device=dev)
    if keep_mask is not None:
        km = keep_mask.detach().reshape(-1).to(device=dev, dtype=torch.float64)
        if int(km.shape[0]) != d:
            raise ValueError(f"keep_mask length {int(km.shape[0])} != d={d}")
        act = (km > 0.5).to(dtype=torch.float64)
    for raw_c in outlier_coords:
        c = int(raw_c)
        if 0 <= c < d:
            act[c : c + 1].zero_()
    return act, not bool((act == 1.0).all().item())


def compute_sigma_factors(
    sigma_inv_f64: torch.Tensor,
    *,
    outlier_coords: Sequence[int] = (),
    keep_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, bool]:
    """Compute symmetric PSD `W = (M Sigma_bg^{-1} M)^{1/2}` and `W^+` on retained coordinates."""
    if sigma_inv_f64.ndim == 1:
        d = int(sigma_inv_f64.shape[0])
        act, has_drop = _resolve_active_coord_mask(d, outlier_coords, keep_mask, sigma_inv_f64.device)
        if not has_drop and bool(torch.allclose(sigma_inv_f64, torch.ones_like(sigma_inv_f64), atol=1e-7, rtol=1e-5)):
            return None, None, True
        work = sigma_inv_f64.to(dtype=torch.float64) * act
        pos = work > 1e-18
        inv_sqrt = torch.where(pos, work.clamp_min(0.0).sqrt(), torch.zeros_like(work)).contiguous()
        sqrt = torch.where(pos, work.clamp_min(1e-18).rsqrt(), torch.zeros_like(work)).contiguous()
        return inv_sqrt, sqrt, False
    if sigma_inv_f64.ndim == 2 and sigma_inv_f64.shape[0] == sigma_inv_f64.shape[1]:
        d = int(sigma_inv_f64.shape[0])
        act, has_drop = _resolve_active_coord_mask(d, outlier_coords, keep_mask, sigma_inv_f64.device)
        eye = torch.eye(d, dtype=torch.float64, device=sigma_inv_f64.device)
        if not has_drop and bool(torch.allclose(sigma_inv_f64, eye, atol=1e-7, rtol=1e-5)):
            return None, None, True
        sym = 0.5 * (sigma_inv_f64.to(dtype=torch.float64) + sigma_inv_f64.to(dtype=torch.float64).T)
        if has_drop:
            sym = (sym * act.unsqueeze(1)) * act.unsqueeze(0)
        evals, evecs = torch.linalg.eigh(sym)
        pos = evals > 1e-18
        sqrt_evals = torch.where(pos, evals.clamp_min(0.0).sqrt(), torch.zeros_like(evals))
        inv_sqrt_evals = torch.where(pos, evals.clamp_min(1e-18).rsqrt(), torch.zeros_like(evals))
        inv_sqrt_mat = (evecs * sqrt_evals) @ evecs.T
        sqrt_mat = (evecs * inv_sqrt_evals) @ evecs.T
        if has_drop:
            inv_sqrt_mat = (inv_sqrt_mat * act.unsqueeze(1)) * act.unsqueeze(0)
            sqrt_mat = (sqrt_mat * act.unsqueeze(1)) * act.unsqueeze(0)
        return inv_sqrt_mat.contiguous(), sqrt_mat.contiguous(), False
    raise ValueError(f"sigma_inv must have shape [d] or [d, d], got {tuple(sigma_inv_f64.shape)}")


def compute_sigma_sqrt_from_inv_sqrt(
    sigma_inv_sqrt_f64: torch.Tensor,
    *,
    outlier_coords: Sequence[int] = (),
    keep_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, bool]:
    """Derive `(W = M Sigma_bg^{-1/2} M, W^+ = (M Sigma_bg^{-1/2} M)^+, is_identity)` on retained coordinates."""
    if sigma_inv_sqrt_f64.ndim == 1:
        d = int(sigma_inv_sqrt_f64.shape[0])
        act, has_drop = _resolve_active_coord_mask(d, outlier_coords, keep_mask, sigma_inv_sqrt_f64.device)
        if not has_drop and bool(torch.allclose(sigma_inv_sqrt_f64, torch.ones_like(sigma_inv_sqrt_f64), atol=1e-7, rtol=1e-5)):
            return None, None, True
        work = sigma_inv_sqrt_f64.to(dtype=torch.float64) * act
        nz = work.abs() > 1e-12
        inv_sqrt = torch.where(nz, work, torch.zeros_like(work)).contiguous()
        sqrt = torch.where(nz, 1.0 / torch.where(nz, work, torch.ones_like(work)), torch.zeros_like(work)).contiguous()
        return inv_sqrt, sqrt, False
    if sigma_inv_sqrt_f64.ndim == 2 and sigma_inv_sqrt_f64.shape[0] == sigma_inv_sqrt_f64.shape[1]:
        d = int(sigma_inv_sqrt_f64.shape[0])
        act, has_drop = _resolve_active_coord_mask(d, outlier_coords, keep_mask, sigma_inv_sqrt_f64.device)
        eye = torch.eye(d, dtype=torch.float64, device=sigma_inv_sqrt_f64.device)
        if not has_drop and bool(torch.allclose(sigma_inv_sqrt_f64, eye, atol=1e-7, rtol=1e-5)):
            return None, None, True
        w_eff = sigma_inv_sqrt_f64.to(dtype=torch.float64)
        if has_drop:
            w_eff = (w_eff * act.unsqueeze(1)) * act.unsqueeze(0)
        u, s_vals, vh = torch.linalg.svd(w_eff, full_matrices=False)
        pos = s_vals > 1e-12
        eff_s = torch.where(pos, s_vals, torch.zeros_like(s_vals))
        rec_s = torch.where(pos, 1.0 / torch.where(pos, s_vals, torch.ones_like(s_vals)), torch.zeros_like(s_vals))
        inv_sqrt_mat = (u * eff_s) @ vh
        sqrt_mat = (vh.T * rec_s) @ u.T
        if has_drop:
            inv_sqrt_mat = (inv_sqrt_mat * act.unsqueeze(1)) * act.unsqueeze(0)
            sqrt_mat = (sqrt_mat * act.unsqueeze(1)) * act.unsqueeze(0)
        return inv_sqrt_mat.contiguous(), sqrt_mat.contiguous(), False
    raise ValueError(f"sigma_inv_sqrt must have shape [d] or [d, d], got {tuple(sigma_inv_sqrt_f64.shape)}")


def fit_ledoit_wolf(
    x_bg: torch.Tensor,
    *,
    shrinkage_override: float | None = None,
    eps: float = 1e-12,
    outlier_coords: Sequence[int] | None = None,
) -> WhitenerState:
    """Fit centered maximum-likelihood covariance with Ledoit-Wolf isotropic shrinkage in `float64`."""
    if x_bg.ndim != 2 or x_bg.shape[0] < 2 or x_bg.shape[1] < 1:
        raise ValueError("x_bg must have shape [n >= 2, d >= 1]")
    if not x_bg.is_floating_point() or not torch.isfinite(x_bg).all():
        raise ValueError("x_bg must contain finite floating-point samples")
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
    inv_sqrt, sq, _ = compute_sigma_factors(
        precision, outlier_coords=resolve_outlier_coords_for_dim(d, outlier_coords)
    )
    return WhitenerState(mu, precision, rho, target, n, d, inv_sqrt, sq)


def whiten_retained_vector(
    h_vec: torch.Tensor,
    mu_bg: torch.Tensor | None = None,
    sigma_inv_sqrt: torch.Tensor | None = None,
    *,
    sigma_inv_is_identity: bool = True,
    keep_mask: torch.Tensor | None = None,
    carrier_spike_rms_clip: float | None = DEFAULT_CARRIER_SPIKE_RMS_CLIP,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(z_unclipped, z_dir_unit, is_valid)` on retained coordinates (`z = W(h - mu)`).

    Note: `carrier_spike_rms_clip` is applied *only* when forming `z_dir_unit` (for stem direction
    selection); `z_unclipped` retains the exact linear whitened coordinates for branch interventions.
    """
    row = h_vec.detach().reshape(-1, int(h_vec.shape[-1]))[-1].to(dtype=torch.float64)
    d = int(row.shape[0])
    dev = row.device
    centered = row - mu_bg.to(device=dev, dtype=torch.float64) if mu_bg is not None else row.clone()
    if keep_mask is not None:
        km = keep_mask.to(device=dev, dtype=torch.float64)
        centered = centered * km
    else:
        km = None

    if sigma_inv_is_identity or sigma_inv_sqrt is None:
        z_unclipped = centered
    else:
        sq = sigma_inv_sqrt.to(device=dev, dtype=torch.float64)
        z_unclipped = (centered * sq) if sq.ndim == 1 else (centered @ sq.T)
        if km is not None:
            z_unclipped = z_unclipped * km

    z_dir = z_unclipped
    if (
        carrier_spike_rms_clip is not None
        and math.isfinite(float(carrier_spike_rms_clip))
        and float(carrier_spike_rms_clip) > 0.0
        and d >= 16
    ):
        sq_sorted, _ = torch.sort(z_dir * z_dir)
        trimmed_count = max(1, d - max(1, d // 32))
        bulk_rms = torch.sqrt(sq_sorted[:trimmed_count].mean().clamp_min(0.0))
        cap = float(carrier_spike_rms_clip) * bulk_rms
        z_dir = torch.where(bulk_rms > 1e-12, torch.minimum(torch.maximum(z_dir, -cap), cap), z_dir)

    norm = torch.linalg.vector_norm(z_dir)
    valid = torch.isfinite(norm) & (norm > 1e-12)
    z_unit = torch.where(valid, z_dir / norm.clamp_min(1e-12), torch.zeros_like(z_dir))
    return z_unclipped, z_unit, valid


def cgs2_append_column(
    q_mat: torch.Tensor,
    v_new: torch.Tensor,
    *,
    keep_mask: torch.Tensor | None = None,
    rank_tol: float = 1e-8,
    check_residual_on_host: bool = True,
) -> tuple[torch.Tensor, bool]:
    """Append `v_new` to `[d, r]` orthonormal basis `q_mat` via 2-pass Classical Gram-Schmidt (`CGS2`) in `float64`.

    Returns `(q_next, is_rank_valid)`. When `check_residual_on_host=True` and the residual norm falls
    at or below `rank_tol` (or `r >= d`), `q_mat` is returned unchanged with `is_rank_valid=False`.
    When `check_residual_on_host=False`, a zero padded column is appended on rank failure.
    """
    if q_mat.ndim != 2:
        raise ValueError(f"q_mat must have shape [d, r], got {tuple(q_mat.shape)}")
    if not math.isfinite(rank_tol) or rank_tol < 0.0:
        raise ValueError(f"rank_tol must be finite and non-negative, got {rank_tol!r}")

    d_model, cur_rank = int(q_mat.shape[0]), int(q_mat.shape[1])
    dev = q_mat.device
    q64 = q_mat.detach().to(device=dev, dtype=torch.float64)
    v = v_new.detach().reshape(-1).to(device=dev, dtype=torch.float64)
    if int(v.shape[0]) != d_model:
        raise ValueError(f"v_new dim {int(v.shape[0])} != q_mat dim {d_model}")

    km = keep_mask.to(device=dev, dtype=torch.float64) if keep_mask is not None else None
    if km is not None:
        v = v * km

    if cur_rank >= d_model:
        return q64.contiguous(), False

    if cur_rank > 0:
        v = v - q64 @ (q64.T @ v)
        v = v - q64 @ (q64.T @ v)
        if km is not None:
            v = v * km

    res_norm = torch.linalg.vector_norm(v)
    if check_residual_on_host:
        norm_val = float(res_norm.item())
        if not math.isfinite(norm_val) or norm_val <= rank_tol:
            return q64.contiguous(), False
        unit_col = (v / norm_val).unsqueeze(1)
        return torch.cat([q64, unit_col], dim=1).contiguous(), True

    valid_t = torch.isfinite(res_norm) & (res_norm > rank_tol)
    unit_col = torch.where(valid_t, v / res_norm.clamp_min(1e-12), torch.zeros_like(v)).unsqueeze(1)
    return torch.cat([q64, unit_col], dim=1).contiguous(), True


def orthonormalize_rows_cgs2(
    rows_f64: torch.Tensor,
    *,
    keep_mask: torch.Tensor | None = None,
    rank_tol: float = 1e-10,
    pad_to_input_rows: bool = False,
) -> tuple[torch.Tensor, list[bool]]:
    """Orthonormalize `[k, d]` rows via 2-pass `CGS2` in `float64`, returning `(q_cols [d, r], rank_valid_mask)`."""
    if rows_f64.ndim == 1:
        rows_f64 = rows_f64.unsqueeze(0)
    if rows_f64.ndim != 2 or int(rows_f64.shape[1]) < 1:
        raise ValueError(f"rows_f64 must have shape [k, d], got {tuple(rows_f64.shape)}")
    k_in, d = int(rows_f64.shape[0]), int(rows_f64.shape[1])
    dev = rows_f64.device
    q_compact = torch.empty((d, 0), dtype=torch.float64, device=dev)
    padded_cols: list[torch.Tensor] = []
    valid_mask: list[bool] = []
    for row_i in range(k_in):
        q_next, ok = cgs2_append_column(
            q_compact,
            rows_f64[row_i],
            keep_mask=keep_mask,
            rank_tol=rank_tol,
            check_residual_on_host=True,
        )
        valid_mask.append(ok)
        if ok:
            q_compact = q_next
            if pad_to_input_rows:
                padded_cols.append(q_compact[:, -1])
        elif pad_to_input_rows:
            padded_cols.append(torch.zeros((d,), dtype=torch.float64, device=dev))
    if pad_to_input_rows:
        out_q = torch.stack(padded_cols, dim=1).contiguous() if padded_cols else q_compact
        return out_q, valid_mask
    return q_compact, valid_mask


def project_whitened_deflation(
    h: torch.Tensor,
    mu_bg: torch.Tensor | None,
    q_cols: torch.Tensor,
    gamma: float = 1.0,
    *,
    sigma_inv_sqrt: torch.Tensor | None = None,
    sigma_sqrt: torch.Tensor | None = None,
    sigma_inv_is_identity: bool = True,
    keep_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply exact whitened projector `h' = h - gamma * W^+ Q Q^T W(h - mu)` on unclipped `h`."""
    if not math.isfinite(gamma) or gamma < 0.0:
        raise ValueError(f"gamma must be finite and >= 0.0, got {gamma!r}")
    if h.ndim not in (1, 2, 3) or not h.is_floating_point():
        raise ValueError(f"h must be floating point with shape [d], [s, d], or [b, s, d], got {tuple(h.shape)}")
    d = int(h.shape[-1])
    if q_cols.ndim != 2 or int(q_cols.shape[0]) != d:
        raise ValueError(f"q_cols must have shape [{d}, r], got {tuple(q_cols.shape)}")
    if int(q_cols.shape[1]) == 0 or gamma == 0.0:
        return h.clone()

    x = h.to(dtype=torch.float64)
    dev = x.device
    centered = x - mu_bg.to(device=dev, dtype=torch.float64) if mu_bg is not None else x
    km = keep_mask.to(device=dev, dtype=torch.float64) if keep_mask is not None else None
    if km is not None:
        centered = centered * km

    q = q_cols.to(device=dev, dtype=torch.float64)
    if km is not None:
        q = q * km.unsqueeze(1)

    if not sigma_inv_is_identity:
        if sigma_inv_sqrt is None:
            raise ValueError("sigma_inv_sqrt is required when sigma_inv_is_identity=False")
        inv_raw = sigma_inv_sqrt.to(device=dev, dtype=torch.float64)
        if sigma_sqrt is None:
            inv_opt, pos_opt, derived_id = compute_sigma_sqrt_from_inv_sqrt(inv_raw, keep_mask=km)
        else:
            inv_opt, pos_opt, derived_id = inv_raw, sigma_sqrt.to(device=dev, dtype=torch.float64), False
        if not derived_id and inv_opt is not None and pos_opt is not None:
            whitened = (centered * inv_opt) if inv_opt.ndim == 1 else (centered @ inv_opt.T)
            if km is not None:
                whitened = whitened * km
            proj_w = (whitened @ q) @ q.T
            projected = (proj_w * pos_opt) if pos_opt.ndim == 1 else (proj_w @ pos_opt.T)
            if km is not None:
                projected = projected * km
        else:
            projected = (centered @ q) @ q.T
            if km is not None:
                projected = projected * km
    else:
        projected = (centered @ q) @ q.T
        if km is not None:
            projected = projected * km

    return (x - float(gamma) * projected).to(dtype=h.dtype)


def derive_lane_seed(seed_base: int | None, arm: str, lane_idx: int) -> int:
    """Deterministic 63-bit positive seed derived from `(seed_base, arm, lane_idx)`."""
    base = 0x5DEECE66D if seed_base is None else int(seed_base)
    payload = f"portia-sibling-seed-v1:{base}:{arm}:{int(lane_idx)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little", signed=False) & 0x7FFF_FFFF_FFFF_FFFF


def sample_sham_orthonormal_basis(
    d_model: int,
    rank: int,
    *,
    seed_base: int | None,
    lane_idx: int,
    keep_mask: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Sample `rank` orthonormal random Gaussian directions inside the retained subspace for `ShamDeflate@K`."""
    dev = torch.device(device)
    if rank <= 0:
        return torch.empty((d_model, 0), dtype=torch.float64, device=dev)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(derive_lane_seed(seed_base, "sham_basis_dir", lane_idx))
    raw = torch.randn((rank, d_model), generator=gen, dtype=torch.float64)
    raw_dev = raw.to(device=dev)
    q_sham, _ = orthonormalize_rows_cgs2(raw_dev, keep_mask=keep_mask, rank_tol=1e-10)
    return q_sham


def validate_discovery_arm_and_gamma(raw_arm: str | None, gamma: float | None) -> tuple[str, float]:
    """Validate `(arm, gamma)` allowing `gamma == 0.0` for `random` (`phase2_coupler_lock.md` §2.2)."""
    arm_str = DiscoveryArm.DEFLATED.value if raw_arm is None else str(raw_arm).strip().lower()
    valid_arms = {a.value for a in DiscoveryArm}
    if arm_str not in valid_arms:
        raise ValueError(f"Unsupported discovery arm {raw_arm!r}; expected one of {sorted(valid_arms)}")
    if arm_str == DiscoveryArm.RANDOM.value:
        eff_gamma = 0.0 if gamma is None else float(gamma)
        if not math.isfinite(eff_gamma) or eff_gamma < 0.0:
            raise ValueError(f"gamma ({gamma}) must be finite and >= 0.0")
        return arm_str, eff_gamma
    eff_gamma = 1.0 if gamma is None else float(gamma)
    if not math.isfinite(eff_gamma) or eff_gamma <= 0.0:
        raise ValueError(f"gamma ({gamma}) for arm={arm_str!r} must be finite and > 0.0")
    return arm_str, eff_gamma


def project_columns_orthogonal_to_pin(
    v_or_q: torch.Tensor,
    pin_q: torch.Tensor | None,
    *,
    keep_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply 2-pass `CGS2` `(I - pin_q @ pin_q.T)` to `[D]` or `[D, r]` in the whitened chart."""
    if pin_q is None or int(pin_q.numel()) == 0 or int(v_or_q.numel()) == 0:
        return v_or_q
    p = pin_q.to(device=v_or_q.device, dtype=torch.float64)
    w = v_or_q.to(dtype=torch.float64)
    if keep_mask is not None:
        km = keep_mask.to(device=v_or_q.device, dtype=torch.float64)
        w = (w * km) if w.ndim == 1 else (w * km.unsqueeze(1))
    w = w - p @ (p.T @ w)
    w = w - p @ (p.T @ w)
    if keep_mask is not None:
        w = (w * km) if w.ndim == 1 else (w * km.unsqueeze(1))
    return w.to(dtype=v_or_q.dtype)


def extract_whitened_pin_subspace(
    h_prompt: torch.Tensor,
    *,
    mu_bg: torch.Tensor,
    outlier_keep_mask: torch.Tensor,
    sigma_inv_sqrt: torch.Tensor | None = None,
    sigma_inv_is_identity: bool = True,
    max_rank: int = DEFAULT_PIN_SUBSPACE_RANK,
) -> torch.Tensor:
    """Extract top `r <= max_rank` orthonormal `[D, r]` right-singular columns (`V_pin`) across Turn-0
    issue tokens inside the exact `(h - mu_bg) * outlier_keep_mask` whitened coordinate chart."""
    d_model = int(mu_bg.shape[0])
    dev = mu_bg.device
    if max_rank <= 0 or int(h_prompt.numel()) == 0:
        return torch.empty((d_model, 0), dtype=torch.float64, device=dev)
    rows = h_prompt.detach().reshape(-1, d_model).to(device=dev, dtype=torch.float64)
    km = outlier_keep_mask.to(device=dev, dtype=torch.float64)
    centered = (rows - mu_bg.to(device=dev, dtype=torch.float64)) * km
    if not sigma_inv_is_identity and sigma_inv_sqrt is not None:
        inv_sq = sigma_inv_sqrt.to(device=dev, dtype=torch.float64)
        whitened = (centered * inv_sq) if inv_sq.ndim == 1 else (centered @ inv_sq.T)
        whitened = whitened * km
    else:
        whitened = centered
    r_cap = min(int(max_rank), int(whitened.shape[0]), d_model)
    if r_cap <= 0:
        return torch.empty((d_model, 0), dtype=torch.float64, device=dev)
    _, s_vals, vh = torch.linalg.svd(whitened, full_matrices=False)
    n_sv = min(r_cap, int(s_vals.shape[0]))
    if n_sv <= 0:
        return torch.empty((d_model, 0), dtype=torch.float64, device=dev)
    s0 = s_vals[0]
    s_top = s_vals[:n_sv]
    keep = torch.isfinite(s_top) & torch.isfinite(s0) & (s0 > 1e-12) & (s_top > 1e-7 * s0)
    vh_masked = (vh[:n_sv] * keep.to(dtype=torch.float64).unsqueeze(1)) * km.unsqueeze(0)
    # 2-pass sync-free CGS2 on `[n_sv, D]` (`zero-norm masked rows stay 0.0 without .item()/.cpu()`):
    cols: list[torch.Tensor] = []
    for i in range(n_sv):
        v = vh_masked[i]
        for u in cols:
            v = v - u * torch.dot(u, v)
        for u in cols:
            v = v - u * torch.dot(u, v)
        v = v * km
        v_norm = torch.linalg.vector_norm(v)
        ok = torch.isfinite(v_norm) & (v_norm > 1e-10)
        cols.append(torch.where(ok, v / v_norm.clamp_min(1e-12), torch.zeros_like(v)))
    return torch.stack(cols, dim=1).contiguous()
