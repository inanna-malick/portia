"""`Visit-41` (`17@2`) `SymmetricQrDeflator`, Ledoit-Wolf shrinkage whitener, Vovk split-conformal
threshold calibration, and Shannon-entropy-weighted chain-rule KL (`ADR-03`)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from operator import index
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.hooks import RemovableHandle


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
    """Return an orthonormal `[d, r]` basis `Q_k` of the precision-filtered branch span."""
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
    """Track `<|content_thinking|>` at `Visit 41` (`17@2`): detect `cos(h_t, h_{t-1}) > 0.98` ruts and apply QR deflation."""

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
        outlier_coords: Sequence[int] = (),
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
        if self.max_tokens < 0 or not 0 <= self.target_pass_0idx < self.core_passes:
            raise ValueError("invalid token budget or target pass")
        self.rut_cosine_threshold = rut_cosine_threshold
        self.auto_deflate_on_rut = bool(auto_deflate_on_rut)
        self.outlier_coords = tuple(int(c) for c in outlier_coords if 0 <= int(c) < d)
        self._armed = False
        self._steps_applied = 0
        self._prev_cursor_h: torch.Tensor | None = None
        self._rut_events = 0
        self._rut_streak = 0
        self._max_adjacent_cosine = -1.0
        self._dynamic_rut_q: torch.Tensor = self.mu_bg.new_empty((d, 0))

    @classmethod
    def from_wire_spec(
        cls,
        raw_spec: dict[str, Any] | None,
        *,
        d_model: int,
        device: torch.device | str = "cpu",
        max_tokens: int = 64,
    ) -> Visit41DeflationStepper | None:
        """Construct an armed `Visit41DeflationStepper` from Rust `Visit41DeflationWireSpec` JSON."""
        if raw_spec is None:
            return None
        gamma = float(raw_spec.get("gamma", 1.0))
        raw_vecs = raw_spec.get("prior_whitened_vectors") or []
        rut_thresh_raw = raw_spec.get("rut_cosine_threshold", 0.98)
        rut_thresh = float(rut_thresh_raw) if rut_thresh_raw is not None else None
        mu_bg = torch.zeros((d_model,), dtype=torch.float64, device=device)
        if raw_vecs:
            mat = torch.tensor(raw_vecs, dtype=torch.float64, device=device)
            if mat.ndim != 2 or int(mat.shape[1]) != d_model:
                raise ValueError(
                    f"prior_whitened_vectors shape {tuple(mat.shape)} incompatible with d_model={d_model}"
                )
            q_k = fit_symmetric_qr_deflator(mat, mu_bg, None)
        else:
            q_k = torch.empty((d_model, 0), dtype=torch.float64, device=device)
        stepper = cls(
            mu_bg=mu_bg,
            q_k=q_k,
            gamma=gamma,
            max_tokens=max_tokens,
            rut_cosine_threshold=rut_thresh,
            auto_deflate_on_rut=True,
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

    def arm(self) -> None:
        self._armed = True

    def disarm(self) -> None:
        self._armed = False

    def reset(self) -> None:
        """Start a fresh token budget and clear transient rut-tracking state while preserving arming."""
        self._steps_applied = 0
        self._prev_cursor_h = None
        self._rut_streak = 0
        self._dynamic_rut_q = self.mu_bg.new_empty((int(self.mu_bg.shape[0]), 0))

    def _effective_basis(self, device: torch.device) -> torch.Tensor:
        q_static = self.q_k.to(device=device, dtype=torch.float64)
        q_dyn = self._dynamic_rut_q.to(device=device, dtype=torch.float64)
        if int(q_dyn.shape[1]) == 0:
            return q_static
        if int(q_static.shape[1]) == 0:
            return q_dyn
        combined = torch.cat([q_static.T, q_dyn.T], dim=0)
        return _orthonormalize_rows_mgs(combined)

    def _track_adjacent_cosine_and_rut(self, h: torch.Tensor) -> bool:
        """Update `cos(h_t, h_{t-1})` across sequence steps at `target_visit`; return True if rut triggered."""
        seq_2d = h.reshape(-1, int(h.shape[-1])).detach().double()
        mu = self.mu_bg.to(device=seq_2d.device, dtype=torch.float64)
        rut_hit = False
        for row in seq_2d.unbind(0):
            cur = row.clone()
            if self.outlier_coords:
                cur[list(self.outlier_coords)] = 0.0
            if self._prev_cursor_h is not None:
                prev = self._prev_cursor_h.to(device=cur.device)
                denom = float((torch.linalg.vector_norm(cur) * torch.linalg.vector_norm(prev)).item())
                if denom > 1e-12:
                    cos_val = float(torch.clamp(torch.dot(cur, prev) / denom, -1.0, 1.0).item())
                    self._max_adjacent_cosine = max(self._max_adjacent_cosine, cos_val)
                    if self.rut_cosine_threshold is not None and cos_val > self.rut_cosine_threshold:
                        self._rut_events += 1
                        self._rut_streak += 1
                        rut_hit = True
                        if self.auto_deflate_on_rut and int(self._dynamic_rut_q.shape[1]) < 8:
                            centered_prev = prev - mu
                            if self.outlier_coords:
                                centered_prev = centered_prev.clone()
                                centered_prev[list(self.outlier_coords)] = 0.0
                            rows_cat = (
                                torch.cat([self._dynamic_rut_q.to(cur.device).T, centered_prev.unsqueeze(0)], dim=0)
                                if int(self._dynamic_rut_q.shape[1]) > 0
                                else centered_prev.unsqueeze(0)
                            )
                            self._dynamic_rut_q = _orthonormalize_rows_mgs(rows_cat)
                    else:
                        self._rut_streak = 0
            self._prev_cursor_h = cur
        return rut_hit

    def step_visit(
        self, visit_idx: int, h: torch.Tensor, *, active_thinking: bool = True
    ) -> torch.Tensor:
        """Spend one budget token per leading sequence position at `target_visit` during active thinking."""
        if not active_thinking or visit_idx != self.target_visit:
            return h
        if h.ndim not in (1, 2, 3):
            raise ValueError("expected a vector, sequence, or batch of sequences")

        if self.rut_cosine_threshold is not None:
            self._track_adjacent_cosine_and_rut(h)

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
