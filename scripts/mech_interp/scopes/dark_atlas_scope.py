"""
`mech_interp.scopes.dark_atlas_scope` — *Plato's Key* Stiefel Transport & `Omega_dark`
Contrastive Epistemic / Protector Atlas Scope (CPU-first, pure-tensor `float64` algebra).

Implements:
  1. `fit_platos_key_stiefel_map(donor_keys, recip_keys) -> PlatosKeyMap`:
     Affine conformal Stiefel map `z_hat_B = mu_B + s_quotient * R @ (z_A - mu_A)` via thin SVD
     `U, S, Vh = svd(Z_tilde_B @ Z_tilde_A^T)` (`R = U @ Vh`), reporting both Frobenius ratio
     `s_plato = ||Z_tilde_B||_F / ||Z_tilde_A||_F` and post-projection variance-preserving
     quotient scale `s_quotient = ||Z_tilde_B||_F / ||R Z_tilde_A||_F` alongside Procrustes
     correlation `rho_procrustes` and `ker_variance_lost_frac`.
  2. `project_into_omega_dark(vecs, w_u, top_k=96) -> Tensor`:
     Exact two-pass Classical Gram-Schmidt (`CGS2`) projection in `float64` onto
     `Omega_dark = ker(W_{U,top-k})`, orthogonal to the top-`k` right singular subspace of `W_U`.
  3. `decode_vector_against_rotated_atlas(...) -> list[DarkAtlasAxisScore]`:
     Zero-shot decoding of recipient residual vectors, `Pass - Fail` deltas, and `SwiGLU`
     input receptor covectors against a higher-capacity donor's contrastive Atlas inside
     `Omega_dark = ker(W_{U,top-k})` where standard top-`k` `W_U` logit-lens is blind.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional

import torch

DARK_ATLAS_SCHEMA_VERSION: str = "portia-dark-atlas-v1"
SortMode = Literal["dark_cosine", "abs_dark_cosine", "cosine", "abs_cosine"]
ScaleMode = Literal["quotient", "plato", "ols", "unit"]


def _output_float_dtype(orig_dtype: torch.dtype) -> torch.dtype:
    if orig_dtype == torch.float64:
        return torch.float64
    return torch.float32


def _validate_finite_tensor(t: torch.Tensor, name: str) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.numel() == 0:
        raise ValueError(f"{name} must be non-empty, got shape {tuple(t.shape)}")
    if not bool(torch.isfinite(t).all().item()):
        raise ValueError(f"{name} contains NaN or Inf values")


@dataclass(frozen=True)
class PlatosKeyMap:
    """
    Affine conformal Stiefel map from a donor representation `R^{d_donor}` to a recipient
    representation `R^{d_recip}`:
      `z_hat_recip = mu_recip + s_quotient * R @ (z_donor - mu_donor)`.

    Satisfies the Pythagorean variance-conservation law:
      `(s_plato / s_quotient)^2 + ker_variance_lost_frac == 1.0`.
    """

    mu_donor: torch.Tensor          # [d_donor], float64
    mu_recip: torch.Tensor          # [d_recip], float64
    R: torch.Tensor                 # [d_recip, d_donor], float64 partial isometry U @ Vh
    s_plato: float                  # ||Z_tilde_B||_F / ||Z_tilde_A||_F
    s_quotient: float               # ||Z_tilde_B||_F / ||R @ Z_tilde_A||_F
    rho_procrustes: float           # sum(S[:r_eff]) / (||Z_tilde_A||_F * ||Z_tilde_B||_F)
    ker_variance_lost_frac: float   # 1.0 - ||R @ Z_tilde_A||_F^2 / ||Z_tilde_A||_F^2
    s_ols: float = 1.0              # sum(S[:r_eff]) / ||Z_tilde_A||_F^2
    d_donor: int = 0
    d_recip: int = 0
    n_anchors: int = 0
    effective_rank: int = 0
    singular_values: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.float64))

    def __post_init__(self) -> None:
        if self.R.ndim != 2:
            raise ValueError(f"PlatosKeyMap.R must be 2D [d_recip, d_donor], got {tuple(self.R.shape)}")
        d_rec, d_don = int(self.R.shape[0]), int(self.R.shape[1])
        if int(self.mu_donor.numel()) != d_don:
            raise ValueError(
                f"mu_donor length {self.mu_donor.numel()} does not match d_donor={d_don}"
            )
        if int(self.mu_recip.numel()) != d_rec:
            raise ValueError(
                f"mu_recip length {self.mu_recip.numel()} does not match d_recip={d_rec}"
            )
        object.__setattr__(self, "mu_donor", self.mu_donor.detach().to(dtype=torch.float64).reshape(d_don))
        object.__setattr__(self, "mu_recip", self.mu_recip.detach().to(dtype=torch.float64).reshape(d_rec))
        object.__setattr__(self, "R", self.R.detach().to(dtype=torch.float64))
        object.__setattr__(self, "d_donor", d_don)
        object.__setattr__(self, "d_recip", d_rec)
        if self.effective_rank <= 0:
            object.__setattr__(self, "effective_rank", min(d_rec, d_don))

    def scale_for(self, scale_mode: ScaleMode = "quotient") -> float:
        if scale_mode == "quotient":
            return float(self.s_quotient)
        if scale_mode == "plato":
            return float(self.s_plato)
        if scale_mode == "ols":
            return float(self.s_ols)
        if scale_mode == "unit":
            return 1.0
        raise ValueError(f"Unknown scale_mode={scale_mode!r}")

    def transform(
        self,
        donor_vecs: torch.Tensor,
        *,
        scale_mode: ScaleMode = "quotient",
    ) -> torch.Tensor:
        """Map `[..., d_donor]` states into `[..., d_recip]` via `mu_recip + s * (z - mu_donor) @ R.T`."""
        _validate_finite_tensor(donor_vecs, "donor_vecs")
        if int(donor_vecs.shape[-1]) != self.d_donor:
            raise ValueError(
                f"Expected trailing dimension d_donor={self.d_donor}, got {tuple(donor_vecs.shape)}"
            )
        dev = donor_vecs.device
        out_dtype = _output_float_dtype(donor_vecs.dtype)
        x = donor_vecs.to(device=dev, dtype=torch.float64)
        mu_a = self.mu_donor.to(device=dev, dtype=torch.float64)
        mu_b = self.mu_recip.to(device=dev, dtype=torch.float64)
        r_mat = self.R.to(device=dev, dtype=torch.float64)
        scale = self.scale_for(scale_mode)
        mapped = mu_b + scale * ((x - mu_a) @ r_mat.T)
        return mapped.to(dtype=out_dtype)

    def rotate_direction(
        self,
        donor_dirs: torch.Tensor,
        *,
        normalize: bool = False,
    ) -> torch.Tensor:
        """Rotate centered contrast / Atlas directions `[..., d_donor] -> [..., d_recip]` via `v @ R.T`."""
        _validate_finite_tensor(donor_dirs, "donor_dirs")
        if int(donor_dirs.shape[-1]) != self.d_donor:
            raise ValueError(
                f"Expected trailing dimension d_donor={self.d_donor}, got {tuple(donor_dirs.shape)}"
            )
        dev = donor_dirs.device
        out_dtype = _output_float_dtype(donor_dirs.dtype)
        v = donor_dirs.to(device=dev, dtype=torch.float64)
        r_mat = self.R.to(device=dev, dtype=torch.float64)
        rot = v @ r_mat.T
        if normalize:
            norms = torch.linalg.norm(rot, dim=-1, keepdim=True).clamp(min=1e-12)
            rot = rot / norms
        return rot.to(dtype=out_dtype)

    def to_state_dict(self) -> Dict[str, Any]:
        return {
            "mu_donor": self.mu_donor.detach().cpu(),
            "mu_recip": self.mu_recip.detach().cpu(),
            "R": self.R.detach().cpu(),
            "s_plato": float(self.s_plato),
            "s_quotient": float(self.s_quotient),
            "rho_procrustes": float(self.rho_procrustes),
            "ker_variance_lost_frac": float(self.ker_variance_lost_frac),
            "s_ols": float(self.s_ols),
            "d_donor": int(self.d_donor),
            "d_recip": int(self.d_recip),
            "n_anchors": int(self.n_anchors),
            "effective_rank": int(self.effective_rank),
            "singular_values": self.singular_values.detach().cpu(),
        }

    @classmethod
    def from_state_dict(cls, raw: Mapping[str, Any]) -> "PlatosKeyMap":
        if "R" not in raw:
            raise ValueError("PlatosKeyMap state_dict missing 'R'")
        r_mat = torch.as_tensor(raw["R"], dtype=torch.float64)
        if r_mat.ndim != 2:
            raise ValueError(f"Expected 2D 'R', got shape {tuple(r_mat.shape)}")
        d_rec, d_don = int(r_mat.shape[0]), int(r_mat.shape[1])
        mu_don_raw = raw.get("mu_donor", raw.get("mu_A"))
        mu_rec_raw = raw.get("mu_recip", raw.get("mu_B"))
        mu_don = (
            torch.as_tensor(mu_don_raw, dtype=torch.float64).reshape(d_don)
            if mu_don_raw is not None
            else torch.zeros(d_don, dtype=torch.float64)
        )
        mu_rec = (
            torch.as_tensor(mu_rec_raw, dtype=torch.float64).reshape(d_rec)
            if mu_rec_raw is not None
            else torch.zeros(d_rec, dtype=torch.float64)
        )
        s_vals_raw = raw.get("singular_values")
        s_vals = (
            torch.as_tensor(s_vals_raw, dtype=torch.float64).reshape(-1)
            if s_vals_raw is not None
            else torch.empty(0, dtype=torch.float64)
        )
        s_plato = float(raw.get("s_plato", 1.0))
        s_quotient = float(raw.get("s_quotient", s_plato))
        rho = float(raw.get("rho_procrustes", raw.get("rho", 1.0)))
        default_ker_lost = max(0.0, min(1.0, 1.0 - (s_plato / max(s_quotient, 1e-12)) ** 2))
        ker_lost = float(raw.get("ker_variance_lost_frac", default_ker_lost))
        s_ols = float(raw.get("s_ols", rho * s_plato))
        return cls(
            mu_donor=mu_don,
            mu_recip=mu_rec,
            R=r_mat,
            s_plato=s_plato,
            s_quotient=s_quotient,
            rho_procrustes=rho,
            ker_variance_lost_frac=ker_lost,
            s_ols=s_ols,
            d_donor=d_don,
            d_recip=d_rec,
            n_anchors=int(raw.get("n_anchors", 0)),
            effective_rank=int(raw.get("effective_rank", raw.get("r_eff", min(d_rec, d_don)))),
            singular_values=s_vals,
        )


def fit_platos_key_stiefel_map(
    donor_keys: torch.Tensor,
    recip_keys: torch.Tensor,
    *,
    sample_dim: int = 0,
    svd_rtol: float = 1e-12,
) -> PlatosKeyMap:
    """
    Fit an affine conformal Stiefel map (`PlatosKeyMap`) from paired calibration anchors.

    Args:
        donor_keys: 2D tensor of shape `[N, d_donor]` when `sample_dim == 0`
                    (or `[d_donor, N]` when `sample_dim == 1`).
        recip_keys: 2D tensor of shape `[N, d_recip]` when `sample_dim == 0`
                    (or `[d_recip, N]` when `sample_dim == 1`).
        sample_dim: Axis indexing the `N` paired anchor samples (`0` default PyTorch row-major).
        svd_rtol: Relative singular-value threshold used to zero out numerical rank-deficiency
                  noise when `N < min(d_donor, d_recip)`.
    """
    _validate_finite_tensor(donor_keys, "donor_keys")
    _validate_finite_tensor(recip_keys, "recip_keys")
    if donor_keys.ndim != 2 or recip_keys.ndim != 2:
        raise ValueError(
            f"donor_keys and recip_keys must both be 2D tensors, got {tuple(donor_keys.shape)} and {tuple(recip_keys.shape)}"
        )
    if sample_dim not in (0, 1):
        raise ValueError(f"sample_dim must be 0 or 1, got {sample_dim}")

    dev = donor_keys.device
    xa = donor_keys.to(device=dev, dtype=torch.float64)
    xb = recip_keys.to(device=dev, dtype=torch.float64)
    if sample_dim == 1:
        xa = xa.T.contiguous()
        xb = xb.T.contiguous()

    n_a, d_donor = int(xa.shape[0]), int(xa.shape[1])
    n_b, d_recip = int(xb.shape[0]), int(xb.shape[1])
    if n_a != n_b:
        raise ValueError(
            f"Paired anchor count mismatch along sample_dim={sample_dim}: {n_a} vs {n_b}"
        )
    if n_a < 2:
        raise ValueError(f"At least 2 paired anchors are required to center and fit Stiefel map, got N={n_a}")

    mu_donor = xa.mean(dim=0)  # [d_donor]
    mu_recip = xb.mean(dim=0)  # [d_recip]
    za_tilde = (xa - mu_donor.unsqueeze(0)).T.contiguous()  # [d_donor, N]
    zb_tilde = (xb - mu_recip.unsqueeze(0)).T.contiguous()  # [d_recip, N]

    norm_a = float(torch.linalg.norm(za_tilde, ord="fro").item())
    norm_b = float(torch.linalg.norm(zb_tilde, ord="fro").item())
    if norm_a <= 1e-15 or norm_b <= 1e-15:
        raise ValueError(
            f"Degenerate zero-variance calibration keys: ||Z_tilde_A||_F={norm_a:.3e}, ||Z_tilde_B||_F={norm_b:.3e}"
        )

    cross_cov = zb_tilde @ za_tilde.T  # [d_recip, d_donor]
    u_mat, s_vals, vh_mat = torch.linalg.svd(cross_cov, full_matrices=False)
    s0 = float(s_vals[0].item())
    if s0 <= 1e-30:
        raise ValueError("Cross-covariance matrix is identically zero; cannot orient Stiefel map")

    tol = s0 * max(float(svd_rtol), 0.0)
    r_eff = int((s_vals > tol).sum().item())
    r_eff = max(1, r_eff)
    r_mat = (u_mat[:, :r_eff] @ vh_mat[:r_eff, :]).contiguous()  # [d_recip, d_donor]

    proj_a = r_mat @ za_tilde  # [d_recip, N]
    proj_a_norm = float(torch.linalg.norm(proj_a, ord="fro").item())
    if proj_a_norm <= 1e-15:
        raise ValueError("Projected donor keys collapsed into ker(R) (||R @ Z_tilde_A||_F == 0)")

    s_plato = norm_b / norm_a
    s_quotient = norm_b / proj_a_norm
    nuclear_sum = float(s_vals[:r_eff].sum().item())
    s_ols = nuclear_sum / (norm_a * norm_a)
    rho_procrustes = float(min(max(nuclear_sum / (norm_a * norm_b), 0.0), 1.0))
    retained_var_frac = (proj_a_norm * proj_a_norm) / (norm_a * norm_a)
    ker_variance_lost_frac = float(min(max(1.0 - retained_var_frac, 0.0), 1.0))

    return PlatosKeyMap(
        mu_donor=mu_donor,
        mu_recip=mu_recip,
        R=r_mat,
        s_plato=s_plato,
        s_quotient=s_quotient,
        rho_procrustes=rho_procrustes,
        ker_variance_lost_frac=ker_variance_lost_frac,
        s_ols=s_ols,
        d_donor=d_donor,
        d_recip=d_recip,
        n_anchors=n_a,
        effective_rank=r_eff,
        singular_values=s_vals.contiguous(),
    )


def _apply_optional_final_norm(
    w_u: torch.Tensor,
    final_norm_weight: Optional[torch.Tensor],
) -> torch.Tensor:
    _validate_finite_tensor(w_u, "w_u")
    if w_u.ndim != 2:
        raise ValueError(f"w_u must be 2D [vocab_size, d_model], got shape {tuple(w_u.shape)}")
    w_f64 = w_u.to(dtype=torch.float64)
    if final_norm_weight is None:
        return w_f64
    _validate_finite_tensor(final_norm_weight, "final_norm_weight")
    fn_f64 = final_norm_weight.to(device=w_u.device, dtype=torch.float64).reshape(-1)
    if int(fn_f64.numel()) != int(w_f64.shape[1]):
        raise ValueError(
            f"final_norm_weight length {fn_f64.numel()} does not match w_u dim {w_f64.shape[1]}"
        )
    return w_f64 * fn_f64.unsqueeze(0)


def compute_wu_topk_basis(
    w_u: torch.Tensor,
    top_k: int = 96,
    *,
    final_norm_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute the exact top-`k` right singular row basis `V_top` (`[k_eff, d]` in `float64`,
    `V_top @ V_top.T == I_{k_eff}`) of `w_u` (or `w_u * final_norm_weight`).
    """
    if isinstance(top_k, bool) or int(top_k) < 0:
        raise ValueError(f"top_k must be a non-negative integer, got {top_k!r}")
    w_eff = _apply_optional_final_norm(w_u, final_norm_weight)
    vocab_size, d_model = int(w_eff.shape[0]), int(w_eff.shape[1])
    k_eff = min(int(top_k), vocab_size, d_model)
    if k_eff == 0:
        return torch.empty((0, d_model), device=w_u.device, dtype=torch.float64)

    if vocab_size <= 4 * d_model:
        _, _, vh = torch.linalg.svd(w_eff, full_matrices=False)
        return vh[:k_eff, :].contiguous()

    # Fast exact `[d, d]` Gram eigendecomposition on full-vocab (`151k..248k`) CPU matrices:
    gram = w_eff.T @ w_eff
    _, evecs = torch.linalg.eigh(gram)
    order = torch.arange(d_model - 1, d_model - 1 - k_eff, -1, device=w_u.device)
    v_cols = evecs[:, order]  # [d, k_eff]
    q_cols, _ = torch.linalg.qr(v_cols)
    return q_cols.T.contiguous()


def compute_wu_topk_visible_projections(
    vecs: torch.Tensor,
    w_u: torch.Tensor,
    top_k: int = 96,
    *,
    final_norm_weight: Optional[torch.Tensor] = None,
    precomputed_v_top: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Return inner products `vecs @ V_{U,top-k}^T` of shape `[..., k_eff]` measuring overlap
    with the top-`k` visible unembedding singular directions.
    """
    _validate_finite_tensor(vecs, "vecs")
    if vecs.ndim < 1 or int(vecs.shape[-1]) != int(w_u.shape[1]):
        raise ValueError(
            f"vecs shape {tuple(vecs.shape)} incompatible with w_u shape {tuple(w_u.shape)}"
        )
    v_top = (
        precomputed_v_top.to(device=vecs.device, dtype=torch.float64)
        if precomputed_v_top is not None
        else compute_wu_topk_basis(w_u, top_k=top_k, final_norm_weight=final_norm_weight).to(
            device=vecs.device
        )
    )
    out_dtype = _output_float_dtype(vecs.dtype)
    v_f64 = vecs.to(dtype=torch.float64)
    return (v_f64 @ v_top.T).to(dtype=out_dtype)


def _cgs2_project_complement_f64(vecs_f64: torch.Tensor, v_top_f64: torch.Tensor) -> torch.Tensor:
    if int(v_top_f64.shape[0]) == 0:
        return vecs_f64.clone()
    p1 = vecs_f64 - (vecs_f64 @ v_top_f64.T) @ v_top_f64
    return p1 - (p1 @ v_top_f64.T) @ v_top_f64


def project_into_omega_dark(
    vecs: torch.Tensor,
    w_u: torch.Tensor,
    top_k: int = 96,
    *,
    final_norm_weight: Optional[torch.Tensor] = None,
    precomputed_v_top: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Exact SVD + two-pass `CGS2` orthogonal projection into `Omega_dark = ker(W_{U,top-k})`.

    Args:
        vecs: Tensor of shape `[d]` or `[..., d]`.
        w_u: Unembedding matrix of shape `[vocab_size, d]`.
        top_k: Number of top right singular directions of `W_U` to quotient out (`default=96`).
    """
    _validate_finite_tensor(vecs, "vecs")
    _validate_finite_tensor(w_u, "w_u")
    if w_u.ndim != 2:
        raise ValueError(f"w_u must be 2D [vocab_size, d_model], got shape {tuple(w_u.shape)}")
    if vecs.ndim < 1 or int(vecs.shape[-1]) != int(w_u.shape[1]):
        raise ValueError(
            f"vecs shape {tuple(vecs.shape)} incompatible with w_u shape {tuple(w_u.shape)}"
        )
    if isinstance(top_k, bool) or int(top_k) < 0:
        raise ValueError(f"top_k must be a non-negative integer, got {top_k!r}")

    out_dtype = _output_float_dtype(vecs.dtype)
    if int(top_k) == 0:
        return vecs.clone().to(dtype=out_dtype)

    v_top = (
        precomputed_v_top.to(device=vecs.device, dtype=torch.float64)
        if precomputed_v_top is not None
        else compute_wu_topk_basis(w_u, top_k=top_k, final_norm_weight=final_norm_weight).to(
            device=vecs.device
        )
    )
    vecs_f64 = vecs.to(dtype=torch.float64)
    dark_f64 = _cgs2_project_complement_f64(vecs_f64, v_top)
    return dark_f64.to(dtype=out_dtype)


@dataclass(frozen=True)
class DarkAtlasAxisScore:
    """Cosine and `Omega_dark` cosine alignment score against a single named Atlas prototype."""

    axis_name: str
    cosine: float
    dark_cosine: float
    quotient_norm_retained: float = 1.0
    axis_dark_energy_frac: float = 1.0
    query_dark_energy_frac: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "axis_name": self.axis_name,
            "cosine": round(float(self.cosine), 6),
            "dark_cosine": round(float(self.dark_cosine), 6),
            "quotient_norm_retained": round(float(self.quotient_norm_retained), 6),
            "axis_dark_energy_frac": round(float(self.axis_dark_energy_frac), 6),
            "query_dark_energy_frac": round(float(self.query_dark_energy_frac), 6),
        }


def _safe_cosine_f64(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(torch.linalg.norm(a).item())
    nb = float(torch.linalg.norm(b).item())
    if na <= 1e-15 or nb <= 1e-15:
        return 0.0
    val = float(torch.dot(a, b).item()) / (na * nb)
    return float(min(max(val, -1.0), 1.0))


def decode_vector_against_rotated_atlas(
    query_vec: torch.Tensor,
    donor_atlas_axes: Mapping[str, torch.Tensor],
    key_map: Optional[PlatosKeyMap] = None,
    w_u_recip: Optional[torch.Tensor] = None,
    dark_top_k: int = 96,
    *,
    final_norm_weight: Optional[torch.Tensor] = None,
    precomputed_v_top: Optional[torch.Tensor] = None,
    sort_by: SortMode = "dark_cosine",
) -> List[DarkAtlasAxisScore]:
    """
    Decode `query_vec` (`[d_recip]`) against `donor_atlas_axes` (`axis_name -> [d_donor]`),
    optionally rotating donor prototypes via `key_map` (`R @ p_axis`) and projecting both query
    and rotated prototypes into `Omega_dark = ker(W_{U,top-k})`.

    Returns `list[DarkAtlasAxisScore]` sorted descending according to `sort_by`
    (default `"dark_cosine"`).
    """
    _validate_finite_tensor(query_vec, "query_vec")
    if query_vec.ndim == 2 and int(query_vec.shape[0]) == 1:
        q_f64 = query_vec[0].to(dtype=torch.float64)
    elif query_vec.ndim == 1:
        q_f64 = query_vec.to(dtype=torch.float64)
    else:
        raise ValueError(f"query_vec must have shape [d_recip] or [1, d_recip], got {tuple(query_vec.shape)}")

    if not donor_atlas_axes:
        raise ValueError("donor_atlas_axes must be a non-empty mapping of named prototype vectors")

    d_recip = int(q_f64.numel())
    dev = q_f64.device
    expected_axis_dim = key_map.d_donor if key_map is not None else d_recip
    if key_map is not None and key_map.d_recip != d_recip:
        raise ValueError(
            f"query_vec dim {d_recip} does not match key_map.d_recip={key_map.d_recip}"
        )

    r_mat = key_map.R.to(device=dev, dtype=torch.float64) if key_map is not None else None
    has_dark_proj = (w_u_recip is not None or precomputed_v_top is not None) and int(dark_top_k) > 0
    if has_dark_proj:
        if precomputed_v_top is not None:
            v_top = precomputed_v_top.to(device=dev, dtype=torch.float64)
            if v_top.ndim != 2 or int(v_top.shape[1]) != d_recip:
                raise ValueError(
                    f"precomputed_v_top shape {tuple(v_top.shape)} incompatible with d_recip={d_recip}"
                )
        else:
            assert w_u_recip is not None
            if int(w_u_recip.shape[1]) != d_recip:
                raise ValueError(
                    f"w_u_recip shape {tuple(w_u_recip.shape)} incompatible with d_recip={d_recip}"
                )
            v_top = compute_wu_topk_basis(
                w_u_recip, top_k=dark_top_k, final_norm_weight=final_norm_weight
            ).to(device=dev)
        q_dark = _cgs2_project_complement_f64(q_f64, v_top)
        q_norm_sq = float(torch.dot(q_f64, q_f64).item())
        q_dark_sq = float(torch.dot(q_dark, q_dark).item())
        q_dark_frac = float(min(max(q_dark_sq / max(q_norm_sq, 1e-30), 0.0), 1.0)) if q_norm_sq > 1e-30 else 0.0
    else:
        v_top = None
        q_dark = q_f64
        q_dark_frac = 1.0

    scores: List[DarkAtlasAxisScore] = []
    for axis_name, raw_axis in donor_atlas_axes.items():
        _validate_finite_tensor(raw_axis, f"donor_atlas_axes[{axis_name!r}]")
        ax_f64 = raw_axis.to(device=dev, dtype=torch.float64).reshape(-1)
        if int(ax_f64.numel()) != expected_axis_dim:
            raise ValueError(
                f"Axis {axis_name!r} has dim {ax_f64.numel()}, expected {expected_axis_dim}"
            )
        ax_norm = float(torch.linalg.norm(ax_f64).item())
        if ax_norm <= 1e-15:
            raise ValueError(f"Axis {axis_name!r} has zero norm")
        ax_unit = ax_f64 / ax_norm

        if r_mat is not None:
            rot_vec = r_mat @ ax_unit
            quot_retained = float(min(max(torch.linalg.norm(rot_vec).item(), 0.0), 1.0))
        else:
            rot_vec = ax_unit
            quot_retained = 1.0

        full_cos = _safe_cosine_f64(q_f64, rot_vec)
        if v_top is not None:
            rot_dark = _cgs2_project_complement_f64(rot_vec, v_top)
            rot_sq = float(torch.dot(rot_vec, rot_vec).item())
            rot_dark_sq = float(torch.dot(rot_dark, rot_dark).item())
            ax_dark_frac = (
                float(min(max(rot_dark_sq / max(rot_sq, 1e-30), 0.0), 1.0)) if rot_sq > 1e-30 else 0.0
            )
            dark_cos = _safe_cosine_f64(q_dark, rot_dark)
        else:
            ax_dark_frac = 1.0
            dark_cos = full_cos

        scores.append(
            DarkAtlasAxisScore(
                axis_name=str(axis_name),
                cosine=full_cos,
                dark_cosine=dark_cos,
                quotient_norm_retained=quot_retained,
                axis_dark_energy_frac=ax_dark_frac,
                query_dark_energy_frac=q_dark_frac,
            )
        )

    if sort_by == "dark_cosine":
        scores.sort(key=lambda s: (-s.dark_cosine, -s.cosine, s.axis_name))
    elif sort_by == "abs_dark_cosine":
        scores.sort(key=lambda s: (-abs(s.dark_cosine), -abs(s.cosine), s.axis_name))
    elif sort_by == "cosine":
        scores.sort(key=lambda s: (-s.cosine, -s.dark_cosine, s.axis_name))
    elif sort_by == "abs_cosine":
        scores.sort(key=lambda s: (-abs(s.cosine), -abs(s.dark_cosine), s.axis_name))
    else:
        raise ValueError(f"Unknown sort_by={sort_by!r}")
    return scores


def summarize_dark_atlas_scores(scores: List[DarkAtlasAxisScore]) -> Dict[str, Any]:
    """Build a compact JSON-serializable summary highlighting both signed Top-1 and `|cos|` Top-1."""
    if not scores:
        return {
            "top_axis": None,
            "top_dark_cosine": 0.0,
            "top_abs_axis": None,
            "top_abs_dark_cosine": 0.0,
            "query_dark_energy_frac": 0.0,
            "axes": [],
        }
    top_pos = max(scores, key=lambda s: (s.dark_cosine, s.cosine))
    top_abs = max(scores, key=lambda s: (abs(s.dark_cosine), abs(s.cosine)))
    return {
        "top_axis": top_pos.axis_name,
        "top_dark_cosine": round(float(top_pos.dark_cosine), 6),
        "top_cosine": round(float(top_pos.cosine), 6),
        "top_abs_axis": top_abs.axis_name,
        "top_abs_dark_cosine": round(float(top_abs.dark_cosine), 6),
        "top_abs_cosine": round(float(top_abs.cosine), 6),
        "query_dark_energy_frac": round(float(scores[0].query_dark_energy_frac), 6),
        "axes": [s.to_dict() for s in scores],
    }


@dataclass(frozen=True)
class DarkAtlasBundle:
    """
    On-disk `--atlas-pt` bundle holding donor contrastive Atlas prototypes plus optional
    *Plato's Key* Stiefel transport maps (single-recipient or keyed by recipient `model_id`).
    """

    axes: Dict[str, torch.Tensor]
    dark_top_k: int = 96
    donor_model_id: Optional[str] = None
    probe_layer: Optional[int] = None
    probe_layers_by_model: Dict[str, int] = field(default_factory=dict)
    key_map: Optional[PlatosKeyMap] = None
    key_maps_by_model: Dict[str, PlatosKeyMap] = field(default_factory=dict)
    source_path: Optional[str] = None

    @property
    def axis_dim(self) -> int:
        first = next(iter(self.axes.values()))
        return int(first.numel())

    def resolve_probe_layer(self, model_id: Optional[str], n_layers: int) -> int:
        if n_layers <= 0:
            return 0
        if model_id and model_id in self.probe_layers_by_model:
            return min(max(0, int(self.probe_layers_by_model[model_id])), n_layers - 1)
        if self.probe_layer is not None:
            return min(max(0, int(self.probe_layer)), n_layers - 1)
        # Canonical ~62.5% mid-layer depth (24L -> L15, 28L -> L17, 36L -> L22, 4L -> L02):
        return min(max(0, (5 * n_layers) // 8), n_layers - 1)

    def resolve_key_map(self, model_id: Optional[str], d_recip: int) -> Optional[PlatosKeyMap]:
        if model_id and model_id in self.key_maps_by_model:
            km = self.key_maps_by_model[model_id]
            if km.d_recip == d_recip and km.d_donor == self.axis_dim:
                return km
        dim_key = f"d={d_recip}"
        if dim_key in self.key_maps_by_model:
            km = self.key_maps_by_model[dim_key]
            if km.d_recip == d_recip and km.d_donor == self.axis_dim:
                return km
        if self.key_map is not None and self.key_map.d_recip == d_recip and self.key_map.d_donor == self.axis_dim:
            return self.key_map
        for km in self.key_maps_by_model.values():
            if km.d_recip == d_recip and km.d_donor == self.axis_dim:
                return km
        if self.axis_dim == d_recip:
            return None
        raise ValueError(
            f"DarkAtlasBundle axis_dim={self.axis_dim} cannot decode recipient dim={d_recip} "
            f"(model_id={model_id!r}) without a matching PlatosKeyMap"
        )


def save_dark_atlas_bundle(path: str | Path, bundle: DarkAtlasBundle) -> Path:
    """Serialize `DarkAtlasBundle` cleanly using `weights_only=True`-safe tensor primitives."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "schema_version": DARK_ATLAS_SCHEMA_VERSION,
        "dark_top_k": int(bundle.dark_top_k),
        "donor_model_id": bundle.donor_model_id,
        "probe_layer": bundle.probe_layer,
        "probe_layers_by_model": {str(k): int(v) for k, v in bundle.probe_layers_by_model.items()},
        "axes": {str(k): v.detach().cpu().to(dtype=torch.float64).reshape(-1) for k, v in bundle.axes.items()},
        "key_map": bundle.key_map.to_state_dict() if bundle.key_map is not None else None,
        "key_maps_by_model": {str(k): v.to_state_dict() for k, v in bundle.key_maps_by_model.items()},
    }
    torch.save(payload, out_p)
    return out_p


def load_dark_atlas_bundle(path: str | Path) -> DarkAtlasBundle:
    """
    Load a `DarkAtlasBundle` on CPU (`0` CUDA initialization) from `.pt` or `.safetensors`.
    Supports pre-fitted `PlatosKeyMap` state dicts, raw `(donor_keys, recip_keys)` pairs,
    or native recipient-space prototype dictionaries.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Dark Atlas file does not exist: {p}")

    if p.suffix.lower() == ".safetensors":
        from safetensors import safe_open

        tensors: Dict[str, torch.Tensor] = {}
        with safe_open(str(p), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
        axes_st = {
            k[len("axes."):]: v.to(dtype=torch.float64).reshape(-1)
            for k, v in tensors.items()
            if k.startswith("axes.")
        }
        if not axes_st:
            raise ValueError(f"Safetensors Dark Atlas {p} contains no 'axes.<name>' tensors")
        km_st: Optional[PlatosKeyMap] = None
        if "key_map.R" in tensors:
            km_raw: Dict[str, Any] = {"R": tensors["key_map.R"]}
            if "key_map.mu_donor" in tensors:
                km_raw["mu_donor"] = tensors["key_map.mu_donor"]
            if "key_map.mu_recip" in tensors:
                km_raw["mu_recip"] = tensors["key_map.mu_recip"]
            if "key_map_json" in meta:
                km_raw.update(json.loads(meta["key_map_json"]))
            km_st = PlatosKeyMap.from_state_dict(km_raw)
        return DarkAtlasBundle(
            axes=axes_st,
            dark_top_k=int(meta.get("dark_top_k", "96")),
            donor_model_id=meta.get("donor_model_id") or None,
            probe_layer=int(meta["probe_layer"]) if "probe_layer" in meta else None,
            key_map=km_st,
            source_path=str(p),
        )

    raw = torch.load(p, map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected dict-like Dark Atlas payload in {p}, got {type(raw).__name__}")

    axes_raw = raw.get("axes") or raw.get("donor_atlas_axes") or raw.get("atlas_axes")
    if axes_raw is None and all(isinstance(v, torch.Tensor) and v.ndim == 1 for v in raw.values()):
        axes_raw = raw
    if not isinstance(axes_raw, Mapping) or not axes_raw:
        raise ValueError(f"Dark Atlas {p} missing non-empty 'axes' / 'donor_atlas_axes' dict")

    axes: Dict[str, torch.Tensor] = {}
    expected_d: Optional[int] = None
    for name, vec in axes_raw.items():
        t_vec = torch.as_tensor(vec, dtype=torch.float64).cpu().reshape(-1)
        _validate_finite_tensor(t_vec, f"axes[{name!r}]")
        if expected_d is None:
            expected_d = int(t_vec.numel())
        elif int(t_vec.numel()) != expected_d:
            raise ValueError(
                f"Inconsistent axis dimensions in {p}: {expected_d} vs {t_vec.numel()} on {name!r}"
            )
        axes[str(name)] = t_vec

    km: Optional[PlatosKeyMap] = None
    if isinstance(raw.get("key_map"), Mapping):
        km = PlatosKeyMap.from_state_dict(raw["key_map"])
    elif "R" in raw and isinstance(raw["R"], torch.Tensor):
        km = PlatosKeyMap.from_state_dict(raw)
    elif "donor_keys" in raw and "recip_keys" in raw:
        sample_dim = int(raw.get("sample_dim", 0))
        km = fit_platos_key_stiefel_map(
            torch.as_tensor(raw["donor_keys"], dtype=torch.float64).cpu(),
            torch.as_tensor(raw["recip_keys"], dtype=torch.float64).cpu(),
            sample_dim=sample_dim,
        )

    kms_by_model: Dict[str, PlatosKeyMap] = {}
    raw_by_model = raw.get("key_maps_by_model") or raw.get("key_maps") or {}
    if isinstance(raw_by_model, Mapping):
        for m_key, m_val in raw_by_model.items():
            if isinstance(m_val, Mapping):
                if "donor_keys" in m_val and "recip_keys" in m_val:
                    kms_by_model[str(m_key)] = fit_platos_key_stiefel_map(
                        torch.as_tensor(m_val["donor_keys"], dtype=torch.float64).cpu(),
                        torch.as_tensor(m_val["recip_keys"], dtype=torch.float64).cpu(),
                        sample_dim=int(m_val.get("sample_dim", 0)),
                    )
                else:
                    kms_by_model[str(m_key)] = PlatosKeyMap.from_state_dict(m_val)

    probe_layers_by_m: Dict[str, int] = {}
    if isinstance(raw.get("probe_layers_by_model"), Mapping):
        for mk, mv in raw["probe_layers_by_model"].items():
            probe_layers_by_m[str(mk)] = int(mv)

    probe_l = raw.get("probe_layer", raw.get("target_layer"))
    return DarkAtlasBundle(
        axes=axes,
        dark_top_k=int(raw.get("dark_top_k", 96)),
        donor_model_id=str(raw["donor_model_id"]) if raw.get("donor_model_id") else None,
        probe_layer=int(probe_l) if (probe_l is not None and not isinstance(probe_l, bool)) else None,
        probe_layers_by_model=probe_layers_by_m,
        key_map=km,
        key_maps_by_model=kms_by_model,
        source_path=str(p),
    )


__all__ = [
    "DARK_ATLAS_SCHEMA_VERSION",
    "DarkAtlasAxisScore",
    "DarkAtlasBundle",
    "PlatosKeyMap",
    "compute_wu_topk_basis",
    "compute_wu_topk_visible_projections",
    "decode_vector_against_rotated_atlas",
    "fit_platos_key_stiefel_map",
    "load_dark_atlas_bundle",
    "project_into_omega_dark",
    "save_dark_atlas_bundle",
    "summarize_dark_atlas_scores",
]
