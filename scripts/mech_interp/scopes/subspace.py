"""
`wsp_lab.subspace` — Functorial Subspaces on the Stiefel Manifold St(k, d),
Distributed Alignment Search (DAS) Causal Interchange, & Principal-Angle Cohomology.

By Reynolds Parametricity (∀α), polymorphic relational concepts inside a neural network
(such as `ArrowPolarity`, `BinderSlot`, or `AlgebraVsCoalgebra`) do not inhabit privileged
single basis neurons. They inhabit basis-invariant low-rank subspaces `U in St(k, d)`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from einops import einsum, rearrange


@dataclass(frozen=True)
class SubspaceEvalResult:
    """Out-of-fold evaluation metrics for a basis-invariant `Subspace`."""
    name: str
    layer: int
    rank: int
    paired_diff_accuracy: float
    single_prompt_raw_accuracy: float
    single_prompt_whitened_accuracy: float
    mean_margin_proj: float
    auroc_single_prompt: float


@dataclass(frozen=True)
class Subspace:
    """
    A rank-k orthonormal subspace `U in St(k, d)` (`U.T @ U == I_k`) equipped with:
      - `basis`: `[d, k]` orthonormal columns in Euclidean metric (for exact orthogonal projection
                 `P_U = U @ U.T` and DAS causal interchange).
      - `discriminant`: `[d, k]` whitened dual readout vectors (for single-prompt classification
                        invariant to prompt-template nuisance variance).
      - `threshold`: `[k]` decision threshold for single-prompt polarity classification.
    """
    name: str
    layer: int
    basis: np.ndarray          # shape: [d, k], orthonormal columns (U^T U = I_k)
    discriminant: np.ndarray   # shape: [d, k], whitened dual directions
    threshold: np.ndarray      # shape: [k]
    singular_values: np.ndarray  # shape: [k]
    raw_threshold: Optional[np.ndarray] = None  # shape: [k], threshold for raw basis u_j

    @classmethod
    def from_vectors(
        cls,
        vectors: np.ndarray,
        layer: int = 0,
        name: str = "Subspace",
    ) -> "Subspace":
        """Construct an orthonormal Stiefel `Subspace` from column vectors `[d, k]` via QR."""
        mat = np.asarray(vectors, dtype=np.float64)
        if mat.ndim == 1:
            mat = mat[:, None]
        q, r = np.linalg.qr(mat)
        signs = np.sign(np.diag(r))
        signs[signs == 0] = 1.0
        q = q * signs[None, :]
        k = q.shape[1]
        return cls(
            name=name,
            layer=layer,
            basis=q,
            discriminant=q.copy(),
            threshold=np.zeros(k, dtype=np.float64),
            singular_values=np.abs(np.diag(r)),
            raw_threshold=np.zeros(k, dtype=np.float64),
        )

    @property
    def dim(self) -> int:
        return int(self.basis.shape[0])

    @property
    def rank(self) -> int:
        return int(self.basis.shape[1])

    @property
    def projector(self) -> np.ndarray:
        """Orthogonal projection matrix `P_U = U @ U.T` of shape `[d, d]`."""
        return self.basis @ self.basis.T

    def coordinates(self, x: np.ndarray) -> np.ndarray:
        """Project `[..., d]` onto the k orthonormal basis axes -> `[..., k]`."""
        return einsum(np.asarray(x, dtype=np.float64), self.basis, "... d, d k -> ... k")

    def raw_scores(self, x: np.ndarray) -> np.ndarray:
        """Compute Euclidean basis coordinates `[..., k]` centered at `self.raw_threshold`."""
        coords = self.coordinates(x)
        tau = self.raw_threshold if self.raw_threshold is not None else self.threshold
        return coords - tau

    def discriminant_scores(self, x: np.ndarray) -> np.ndarray:
        """Compute whitened discriminant scores `[..., k]` Centered at `self.threshold`."""
        raw = einsum(np.asarray(x, dtype=np.float64), self.discriminant, "... d, d k -> ... k")
        return raw - self.threshold

    def project(self, x: np.ndarray) -> np.ndarray:
        """Orthogonal projection `P_U(x) = (x @ U) @ U.T` in R^d."""
        coords = self.coordinates(x)
        return einsum(coords, self.basis, "... k, d k -> ... d")

    def complement(self, x: np.ndarray) -> np.ndarray:
        """Orthogonal complement `(I - P_U)(x)` in R^d."""
        return np.asarray(x, dtype=np.float64) - self.project(x)

    def interchange(self, x_base: np.ndarray, x_source: np.ndarray, scale: float = 1.0) -> np.ndarray:
        """
        Geiger et al. Distributed Alignment Search (DAS) Causal Subspace Interchange:
          `x_patched = (I - U U^T) x_base + scale * (U U^T) x_source`
        Replaces ONLY the k-dimensional subspace `U` of `x_base` with `x_source`'s component,
        preserving the (d - k)-dimensional orthogonal complement bit-for-bit in real arithmetic.
        """
        base = np.asarray(x_base, dtype=np.float64)
        src = np.asarray(x_source, dtype=np.float64)
        return base + (scale * self.project(src) - self.project(base))

    def pushforward(self, linear_weight: np.ndarray, new_layer: Optional[int] = None) -> Subspace:
        """
        Functorial pushforward `f_*(U)` of a subspace through a linear map `W: R^d -> R^m`
        via QR orthonormalization of `W @ U`.
        """
        W = np.asarray(linear_weight, dtype=np.float64)
        mapped = W @ self.basis  # [m, k]
        q, r = np.linalg.qr(mapped)
        # Preserve sign orientation along diagonal of R
        signs = np.sign(np.diag(r))
        signs[signs == 0] = 1.0
        q = q * signs[None, :]
        return Subspace(
            name=f"push({self.name})",
            layer=self.layer if new_layer is None else new_layer,
            basis=q,
            discriminant=q,
            threshold=np.zeros(self.rank, dtype=np.float64),
            singular_values=np.abs(np.diag(r)),
        )

    def pullback(self, linear_weight: np.ndarray, new_layer: Optional[int] = None) -> Subspace:
        """
        Functorial pullback `f^*(U)` of a subspace through `W^T: R^m -> R^d`.
        """
        W = np.asarray(linear_weight, dtype=np.float64)
        return self.pushforward(W.T, new_layer=new_layer)

    def orthogonalize_against(self, guard: Subspace) -> Subspace:
        """
        LEACE / Null-Space Guard: Project `self.basis` onto the orthogonal complement
        `ker(guard.basis^T)` and re-orthonormalize on the Stiefel manifold.
        """
        cleaned = guard.complement(self.basis.T).T  # [d, k]
        q, r = np.linalg.qr(cleaned)
        signs = np.sign(np.diag(r))
        signs[signs == 0] = 1.0
        q = q * signs[None, :]
        disc_cleaned = guard.complement(self.discriminant.T).T
        norms = np.linalg.norm(disc_cleaned, axis=0, keepdims=True) + 1e-12
        disc_unit = disc_cleaned / norms
        return Subspace(
            name=f"{self.name}_perp_{guard.name}",
            layer=self.layer,
            basis=q,
            discriminant=disc_unit,
            threshold=self.threshold.copy(),
            singular_values=self.singular_values.copy(),
            raw_threshold=None if self.raw_threshold is None else self.raw_threshold.copy(),
        )

    def evaluate(self, X_pos: np.ndarray, X_neg: np.ndarray) -> SubspaceEvalResult:
        """
        Evaluate this `Subspace` on a set of paired states `(X_pos, X_neg)` of shape `[N, d]`,
        measuring BOTH paired-difference accuracy and un-paired single-prompt accuracy/AUROC.
        """
        Xp = np.asarray(X_pos, dtype=np.float64)
        Xn = np.asarray(X_neg, dtype=np.float64)
        diffs = Xp - Xn  # [N, d]

        # 1. Primary axis (k=0) paired-difference accuracy:
        u0 = self.basis[:, 0]
        w0 = self.discriminant[:, 0]
        tau0 = float(self.threshold[0])
        tau_raw0 = (
            float(self.raw_threshold[0])
            if self.raw_threshold is not None
            else float(self.threshold[0])
        )

        paired_proj = diffs @ u0
        paired_acc = float(np.mean(paired_proj > 0.0))
        mean_margin = float(np.mean(paired_proj))

        # 2. Single-prompt raw projection accuracy (using Euclidean basis u0 and calibration raw_threshold):
        raw_acc = 0.5 * float(np.mean((Xp @ u0) > tau_raw0) + np.mean((Xn @ u0) < tau_raw0))

        # 3. Single-prompt whitened discriminant accuracy (using w0 and calibration threshold tau0):
        scores_p = (Xp @ w0) - tau0
        scores_n = (Xn @ w0) - tau0
        whitened_acc = 0.5 * float(np.mean(scores_p > 0.0) + np.mean(scores_n < 0.0))

        # 4. Exact Mann-Whitney U / AUROC on single prompts using whitened discriminant scores:
        # Every positive score compared against every negative score (N x N pairs):
        pairwise_win = (scores_p[:, None] > scores_n[None, :]).astype(np.float64)
        pairwise_tie = (scores_p[:, None] == scores_n[None, :]).astype(np.float64)
        auroc = float(np.mean(pairwise_win + 0.5 * pairwise_tie))

        return SubspaceEvalResult(
            name=self.name,
            layer=self.layer,
            rank=self.rank,
            paired_diff_accuracy=paired_acc,
            single_prompt_raw_accuracy=raw_acc,
            single_prompt_whitened_accuracy=whitened_acc,
            mean_margin_proj=mean_margin,
            auroc_single_prompt=auroc,
        )


def _extract_orthonormal_basis(sub_or_mat: "Subspace | np.ndarray") -> np.ndarray:
    """Extract an orthonormal `[d, k]` column basis from a `Subspace` or 1D/2D array/tensor."""
    if isinstance(sub_or_mat, Subspace):
        return np.asarray(sub_or_mat.basis, dtype=np.float64)
    if hasattr(sub_or_mat, "detach"):
        arr = sub_or_mat.detach().cpu().float().numpy().astype(np.float64)
    else:
        arr = np.asarray(sub_or_mat, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D/2D basis matrix, got shape {arr.shape}")
    q, _ = np.linalg.qr(arr)
    return q


def principal_angles_cos(sub_a: "Subspace | np.ndarray", sub_b: "Subspace | np.ndarray") -> np.ndarray:
    """
    Compute the cosines of the canonical principal angles `cos(theta_1) >= ... >= cos(theta_k)`
    between two subspaces `sub_a` and `sub_b` via SVD of `U_a^T U_b` (Bjorck & Golub 1973).
    """
    ua = _extract_orthonormal_basis(sub_a)
    ub = _extract_orthonormal_basis(sub_b)
    overlap = ua.T @ ub
    _, s, _ = np.linalg.svd(overlap, full_matrices=False)
    return np.clip(s, 0.0, 1.0)


def principal_angles_deg(sub_a: "Subspace | np.ndarray", sub_b: "Subspace | np.ndarray") -> np.ndarray:
    """
    Compute canonical principal angles in degrees `0 <= theta_1 <= ... <= theta_k <= 90`
    between two Stiefel subspaces or basis matrices `U, V`.
    """
    cos_vals = principal_angles_cos(sub_a, sub_b)
    return np.degrees(np.arccos(np.clip(cos_vals, -1.0, 1.0)))


def verify_nullspace_submersion(
    delta_w: np.ndarray,
    guard_basis: "Subspace | np.ndarray",
    *,
    atol: float = 1e-5,
) -> dict[str, float | bool]:
    """
    Verify LEACE / nullspace submersion of a weight perturbation `delta_w` (`[m, d]` or `[d, m]`)
    against an orthonormal guard subspace `guard_basis` (`[d, k]`).
    """
    dw = (
        delta_w.detach().cpu().float().numpy().astype(np.float64)
        if hasattr(delta_w, "detach")
        else np.asarray(delta_w, dtype=np.float64)
    )
    if dw.ndim == 1:
        dw = dw[None, :]
    ug = _extract_orthonormal_basis(guard_basis)
    d_guard = ug.shape[0]
    if dw.shape[-1] == d_guard:
        leak_mat = dw @ ug
    elif dw.shape[0] == d_guard:
        leak_mat = ug.T @ dw
    else:
        raise ValueError(
            f"delta_w shape {dw.shape} incompatible with guard_basis dimension {d_guard}"
        )
    frob_leak = float(np.linalg.norm(leak_mat, ord="fro"))
    dw_norm = float(np.linalg.norm(dw, ord="fro"))
    rel_leak = frob_leak / max(dw_norm, 1e-12)
    return {
        "submerged": bool(frob_leak <= atol),
        "frobenius_leak": frob_leak,
        "relative_leak": rel_leak,
        "atol": float(atol),
    }


def compute_whitened_recurrence_matrix(
    states: np.ndarray,
    *,
    shrinkage: float = 0.10,
    whiten: bool = True,
) -> dict[str, np.ndarray]:
    """
    Compute the `[T, T]` cosine recurrence matrix `R_{t, t'}` and lag-`1..4` max recurrence
    profile across turn/step states `[T, D]`, optionally applying Ledoit-Wolf shrinkage whitening
    so isotropic background bias directions do not inflate rut cosine scores.
    """
    mat = (
        states.detach().cpu().float().numpy().astype(np.float64)
        if hasattr(states, "detach")
        else np.asarray(states, dtype=np.float64)
    )
    if mat.ndim != 2 or mat.shape[0] == 0:
        return {
            "recurrence": np.zeros((0, 0), dtype=np.float32),
            "max_lag4_cos": np.zeros((0,), dtype=np.float32),
        }
    t_steps, dim = mat.shape
    work = mat
    if whiten and t_steps >= 3:
        centered = mat - mat.mean(axis=0, keepdims=True)
        cov = (centered.T @ centered) / float(max(1, t_steps - 1))
        mu_trace = float(np.trace(cov)) / float(max(1, dim))
        lam = float(np.clip(shrinkage, 1e-3, 1.0))
        cov_reg = (1.0 - lam) * cov + lam * max(mu_trace, 1e-6) * np.eye(dim, dtype=np.float64)
        eigvals, eigvecs = np.linalg.eigh(cov_reg)
        inv_sqrt = 1.0 / np.sqrt(np.clip(eigvals, 1e-6, None))
        work = (centered @ eigvecs) * inv_sqrt[None, :]
    norms = np.linalg.norm(work, axis=-1, keepdims=True)
    unit = work / np.clip(norms, 1e-12, None)
    rec = np.clip(unit @ unit.T, -1.0, 1.0).astype(np.float32)
    max_lag4 = np.zeros((t_steps,), dtype=np.float32)
    for t_i in range(1, t_steps):
        lo = max(0, t_i - 4)
        max_lag4[t_i] = float(np.max(rec[t_i, lo:t_i]))
    return {
        "recurrence": rec,
        "max_lag4_cos": max_lag4,
    }


def fit_contrastive_subspace(
    X_pos: np.ndarray,
    X_neg: np.ndarray,
    layer: int,
    name: str = "ContrastiveSubspace",
    rank: int = 1,
    whiten_reg: float = 0.05,
) -> Subspace:
    """
    Fit a rank-k `Subspace` on calibration pairs `(X_pos, X_neg)` of shape `[N_cal, d]`:
      1. Orthonormal `basis` `U in St(k, d)`: first column `u_0` is the unit mean paired difference
         `mean(X_pos - X_neg)`; columns `1..k-1` are the top orthogonal SVD modes of the centered
         paired differences `Delta_X`.
      2. Whitened `discriminant` `W in R^{d x k}`: solves `(Sigma_nuisance + reg * I) W = U` where
         `Sigma_nuisance` is the across-pair template covariance of `0.5 * (X_pos + X_neg)`.
         This quotients out prompt-template nuisance variance so single-prompt classification works
         without requiring paired inputs at test time!
    """
    Xp = np.asarray(X_pos, dtype=np.float64)
    Xn = np.asarray(X_neg, dtype=np.float64)
    if Xp.shape != Xn.shape or Xp.ndim != 2:
        raise ValueError(f"Expected matching 2D arrays [N, d], got {Xp.shape} and {Xn.shape}")
    n_pairs, dim = Xp.shape
    if not 1 <= rank <= min(n_pairs, dim):
        raise ValueError(f"Invalid subspace rank {rank} for {n_pairs} pairs in R^{dim}")

    diffs = Xp - Xn  # [N, d]
    mean_diff = diffs.mean(axis=0)
    norm0 = float(np.linalg.norm(mean_diff))
    if norm0 < 1e-12:
        raise ValueError("Degenerate zero mean difference on calibration pairs")
    u0 = mean_diff / norm0

    if rank == 1:
        basis = u0[:, None]
        svals = np.array([norm0], dtype=np.float64)
    else:
        # Project out u0 from diffs and take top (rank - 1) right singular vectors
        resid = diffs - np.outer(diffs @ u0, u0)
        _, s_res, vt_res = np.linalg.svd(resid, full_matrices=False)
        extra = vt_res[: rank - 1].T  # [d, rank - 1]
        basis_raw = np.column_stack([u0, extra])
        basis, _ = np.linalg.qr(basis_raw)
        # Ensure first column keeps positive alignment with u0
        if float(basis[:, 0] @ u0) < 0:
            basis[:, 0] *= -1.0
        svals = np.concatenate([[norm0], s_res[: rank - 1]])

    # Quotient out prompt-template nuisance variance `Sigma_nuisance`:
    pair_midpoints = 0.5 * (Xp + Xn)  # [N, d]
    centered_mid = pair_midpoints - pair_midpoints.mean(axis=0, keepdims=True)
    trace_scale = float(np.trace(centered_mid @ centered_mid.T) / max(n_pairs, 1))
    reg_val = max(whiten_reg * (trace_scale / dim), 1e-4)
    cov_nuis = (centered_mid.T @ centered_mid) / max(n_pairs, 1) + reg_val * np.eye(dim)

    disc_raw = np.linalg.solve(cov_nuis, basis)  # [d, k]
    disc = disc_raw.copy()

    # Orient and normalize `disc[:, j]` so calibration pairs have canonical unit half-margin
    # (`0.5 * mean((Xp - Xn) @ disc[:, j]) == 1.0`, so E[score | pos] = +1, E[score | neg] = -1):
    for j in range(rank):
        sep_j = float(mean_diff @ disc[:, j])
        if sep_j < 0.0:
            disc[:, j] *= -1.0
            sep_j = -sep_j
        half_sep = 0.5 * sep_j
        if half_sep > 1e-12:
            disc[:, j] /= half_sep
        else:
            disc[:, j] /= (np.linalg.norm(disc[:, j]) + 1e-12)

    # Calibration midpoint thresholds (both whitened discriminant and raw basis)
    proj_p = Xp @ disc  # [N, k]
    proj_n = Xn @ disc  # [N, k]
    threshold = 0.5 * (proj_p.mean(axis=0) + proj_n.mean(axis=0))

    raw_p = Xp @ basis  # [N, k]
    raw_n = Xn @ basis  # [N, k]
    raw_threshold = 0.5 * (raw_p.mean(axis=0) + raw_n.mean(axis=0))

    return Subspace(
        name=name,
        layer=layer,
        basis=basis,
        discriminant=disc,
        threshold=threshold,
        singular_values=svals,
        raw_threshold=raw_threshold,
    )


def fit_das_rotation(
    X_src_pos: np.ndarray,
    X_src_neg: np.ndarray,
    grad_pos: np.ndarray,
    grad_neg: np.ndarray,
    layer: int,
    name: str = "DAS_CausalSubspace",
    rank: int = 1,
    alpha_grad: float = 0.5,
) -> Subspace:
    """
    Gradient-Aware Distributed Alignment Search (DAS / J++ Hybrid Subspace):
    Finds a rank-k orthonormal subspace `U in St(k, d)` that simultaneously maximizes:
      (1 - alpha_grad) * || U^T (X_pos - X_neg) ||_2^2  (State Separability)
      + alpha_grad     * || U^T (grad_pos - grad_neg) ||_2^2  (Downstream Causal Readability)
    so that causal interchange along `U` both separates the two states AND aligns with the
    downstream consumer's Jacobian!
    """
    Xp_s = np.asarray(X_src_pos, dtype=np.float64)
    Xn_s = np.asarray(X_src_neg, dtype=np.float64)
    d_state = Xp_s - Xn_s
    d_grad = np.asarray(grad_pos, dtype=np.float64) - np.asarray(grad_neg, dtype=np.float64)

    # Normalize each view to unit RMS norm across calibration examples:
    d_state_u = d_state / (np.linalg.norm(d_state, axis=-1, keepdims=True) + 1e-12)
    d_grad_u = d_grad / (np.linalg.norm(d_grad, axis=-1, keepdims=True) + 1e-12)

    combined_pos = Xp_s + alpha_grad * d_grad_u
    combined_neg = Xn_s - alpha_grad * d_grad_u
    sub = fit_contrastive_subspace(
        combined_pos, combined_neg, layer=layer, name=name, rank=rank
    )
    # Orient primary basis vector so `mean(d_state) @ u0 > 0`:
    basis = sub.basis.copy()
    if float(d_state.mean(axis=0) @ basis[:, 0]) < 0.0:
        basis[:, 0] *= -1.0
    raw_threshold = 0.5 * ((Xp_s @ basis).mean(axis=0) + (Xn_s @ basis).mean(axis=0))
    return Subspace(
        name=name,
        layer=layer,
        basis=basis,
        discriminant=sub.discriminant,
        threshold=sub.threshold,
        singular_values=sub.singular_values,
        raw_threshold=raw_threshold,
    )
