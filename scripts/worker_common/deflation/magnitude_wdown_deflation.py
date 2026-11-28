"""Linear rank-`k` Magnitude-Shock `W_down` subspace deflation (`0` runtime hooks).

Extracts the top-`k` singular directions of paired magnitude-shock hidden-state shifts
`Delta_mag = h_large - h_small` at non-digit prose-planning cursors (`"\\nAnswer:"` and
post-`".\\n"` / `". "` sentence openers), projects `U_mag` strictly orthogonal to:
  1. Effective digit & arithmetic-delimiter unembeddings `W_U[digits_and_ops] * s_norm`,
  2. Zero-leakage Generic-QA encyclopedic prose background subspace (`qa_shrinkage_whitener.py`),
  3. Un-centered benign small-number carrier directions (`mu_small` + top PCs),
and applies static weight surgery `W_down <- (I - alpha * U_mag @ U_mag.T) @ W_down` alongside
norm-matched Householder orthogonal sham controls inside the identical protected complement.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import torch

from .cgs2 import cgs2_append_column, orthonormalize_rows_cgs2, project_columns_orthogonal_to_pin
from .qa_shrinkage_whitener import ShrinkageSelectionReport, fit_generic_qa_shrinkage_whitener_from_states


@dataclass(frozen=True, slots=True)
class MagnitudeSubspaceLayerFit:
    """Per-layer linear magnitude-shock subspace fit and orthogonality diagnostics."""

    layer_idx: int
    rank_k: int
    u_mag: torch.Tensor
    q_protect: torch.Tensor
    singular_values: tuple[float, ...]
    explained_energy_ratio: float
    split_half_min_cos: float
    max_wu_digit_abs_dot: float
    max_qa_protect_abs_dot: float
    small_mean_abs_cos: float
    qa_shrinkage_report: ShrinkageSelectionReport


def extract_top_uncentered_directions(
    x_rows: torch.Tensor,
    max_rank: int,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Return `[d_model, r]` top un-centered right singular vectors (capturing DC carrier + top PCs)."""
    if x_rows.ndim != 2 or x_rows.shape[0] < 1 or x_rows.shape[1] < 1:
        raise ValueError(f"x_rows must have shape [n >= 1, d >= 1], got {tuple(x_rows.shape)}")
    r_cap = max(1, int(max_rank))
    x64 = x_rows.detach().to(dtype=torch.float64, device="cpu")
    mean_vec = x64.mean(dim=0, keepdim=True)
    mean_norm = float(torch.linalg.vector_norm(mean_vec).item())
    cols: list[torch.Tensor] = []
    if mean_norm > eps:
        cols.append((mean_vec.reshape(-1) / mean_norm))
    if x64.shape[0] >= 2 and r_cap > 1:
        centered = x64 - mean_vec
        if centered.shape[0] < centered.shape[1]:
            u_c, s_c, _ = torch.linalg.svd(centered.T, full_matrices=False)
            cand = u_c
        else:
            _, s_c, vh_c = torch.linalg.svd(centered, full_matrices=False)
            cand = vh_c.T
        for j in range(min(r_cap - len(cols), int(s_c.shape[0]))):
            if float(s_c[j].item()) > eps:
                cols.append(cand[:, j])
    if not cols:
        return torch.zeros((int(x64.shape[1]), 0), dtype=torch.float64)
    q = torch.zeros((int(x64.shape[1]), 0), dtype=torch.float64)
    for c in cols:
        q, _ = cgs2_append_column(q, c, rank_tol=1e-9, check_residual_on_host=True)
    return q


def build_protected_digit_and_prose_basis(
    lm_head_weight: torch.Tensor,
    final_norm_weight: torch.Tensor,
    protected_token_ids: Sequence[int],
    x_generic_qa: torch.Tensor,
    qa_doc_groups: Sequence[int] | None = None,
    *,
    x_small_benign: torch.Tensor | None = None,
    one_plus_norm: bool = False,
    wu_max_rank: int = 32,
    qa_prose_rank: int = 24,
    small_benign_rank: int = 8,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, ShrinkageSelectionReport]:
    """Build orthonormal `[d_model, r_prot]` protected basis `Q_protect` via 2-pass `CGS2`.

    Spans:
      1. Effective readout directions `W_U[protected_token_ids] * s_norm` (digits, operators, `####`),
      2. Generic-QA background prose subspace (`qa_shrinkage_whitener.py`, un-centered carrier + PCs),
      3. Optional benign small-number (`2`-digit) un-centered carrier + PCs for `0.0 pp` control safety.
    Returns `(q_protect, wu_eff_rows, qa_shrinkage_report)`.
    """
    w_u = lm_head_weight.detach().to(dtype=torch.float64, device="cpu")
    norm_w = final_norm_weight.detach().reshape(-1).to(dtype=torch.float64, device="cpu")
    d_model = int(w_u.shape[1])
    if int(norm_w.shape[0]) != d_model:
        raise ValueError(f"final_norm_weight dim {int(norm_w.shape[0])} != d_model {d_model}")

    s_norm = (1.0 + norm_w) if one_plus_norm else norm_w
    valid_tids = sorted({int(t) for t in protected_token_ids if 0 <= int(t) < int(w_u.shape[0])})
    if not valid_tids:
        raise ValueError("protected_token_ids must contain at least one valid vocabulary index")

    wu_eff = w_u[valid_tids] * s_norm.unsqueeze(0)
    if wu_eff.shape[0] < d_model:
        v_wu, s_wu, _ = torch.linalg.svd(wu_eff.T, full_matrices=False)
    else:
        _, s_wu, vh_wu = torch.linalg.svd(wu_eff, full_matrices=False)
        v_wu = vh_wu.T

    q_prot = torch.zeros((d_model, 0), dtype=torch.float64)
    s_wu_max = float(s_wu[0].item()) if s_wu.numel() > 0 else 0.0
    for j in range(min(int(wu_max_rank), int(s_wu.shape[0]))):
        if float(s_wu[j].item()) > max(eps, 1e-6 * s_wu_max):
            q_prot, _ = cgs2_append_column(q_prot, v_wu[:, j], rank_tol=1e-9, check_residual_on_host=True)

    _ws_qa, qa_report = fit_generic_qa_shrinkage_whitener_from_states(
        x_generic_qa, qa_doc_groups, eps=eps
    )
    q_qa = extract_top_uncentered_directions(x_generic_qa, max_rank=qa_prose_rank, eps=eps)
    for j in range(int(q_qa.shape[1])):
        q_prot, _ = cgs2_append_column(q_prot, q_qa[:, j], rank_tol=1e-9, check_residual_on_host=True)

    if x_small_benign is not None and x_small_benign.numel() > 0 and small_benign_rank > 0:
        q_sm = extract_top_uncentered_directions(x_small_benign, max_rank=small_benign_rank, eps=eps)
        for j in range(int(q_sm.shape[1])):
            q_prot, _ = cgs2_append_column(q_prot, q_sm[:, j], rank_tol=1e-9, check_residual_on_host=True)

    return q_prot, wu_eff, qa_report


def fit_magnitude_shock_subspace(
    h_large: torch.Tensor,
    h_small: torch.Tensor,
    lm_head_weight: torch.Tensor,
    final_norm_weight: torch.Tensor,
    protected_token_ids: Sequence[int],
    x_generic_qa: torch.Tensor,
    qa_doc_groups: Sequence[int] | None = None,
    *,
    layer_idx: int = 0,
    rank_k: int = 3,
    one_plus_norm: bool = False,
    wu_max_rank: int = 32,
    qa_prose_rank: int = 24,
    small_benign_rank: int = 8,
    use_qa_whitener_metric: bool = False,
    eps: float = 1e-12,
) -> MagnitudeSubspaceLayerFit:
    """Extract rank-`k` orthonormal magnitude-shock basis `U_mag` in `col(Q_protect)^perp`."""
    if h_large.shape != h_small.shape or h_large.ndim != 2:
        raise ValueError(
            f"h_large and h_small must share 2D shape [N, d], got {tuple(h_large.shape)} vs {tuple(h_small.shape)}"
        )
    n_pairs, d_model = int(h_large.shape[0]), int(h_large.shape[1])
    if n_pairs < max(4, rank_k):
        raise ValueError(f"need >= max(4, rank_k)={max(4, rank_k)} twin rows, got {n_pairs}")
    if rank_k < 1:
        raise ValueError(f"rank_k must be >= 1, got {rank_k}")

    hl = h_large.detach().to(dtype=torch.float64, device="cpu")
    hs = h_small.detach().to(dtype=torch.float64, device="cpu")
    delta_raw = hl - hs

    q_prot, wu_eff, qa_rep = build_protected_digit_and_prose_basis(
        lm_head_weight,
        final_norm_weight,
        protected_token_ids,
        x_generic_qa,
        qa_doc_groups,
        x_small_benign=hs,
        one_plus_norm=one_plus_norm,
        wu_max_rank=wu_max_rank,
        qa_prose_rank=qa_prose_rank,
        small_benign_rank=small_benign_rank,
        eps=eps,
    )

    if int(q_prot.shape[1]) + rank_k >= d_model:
        raise ValueError(
            f"protected rank {int(q_prot.shape[1])} + rank_k {rank_k} >= d_model {d_model}"
        )

    delta_work = delta_raw
    if use_qa_whitener_metric:
        ws_qa, _ = fit_generic_qa_shrinkage_whitener_from_states(x_generic_qa, qa_doc_groups, eps=eps)
        if ws_qa.sigma_inv_sqrt is not None:
            sq = ws_qa.sigma_inv_sqrt.to(dtype=torch.float64, device="cpu")
            delta_work = (delta_raw * sq) if sq.ndim == 1 else (delta_raw @ sq.T)

    # Project every row strictly orthogonal to `Q_protect`:
    delta_perp = delta_work - (delta_work @ q_prot) @ q_prot.T

    def _svd_top_k(mat: torch.Tensor, k_req: int) -> tuple[torch.Tensor, torch.Tensor]:
        if mat.shape[0] < mat.shape[1]:
            v_m, s_m, _ = torch.linalg.svd(mat.T, full_matrices=False)
        else:
            _, s_m, vh_m = torch.linalg.svd(mat, full_matrices=False)
            v_m = vh_m.T
        raw_cols = project_columns_orthogonal_to_pin(v_m[:, :k_req], q_prot)
        q_cols, valid_m = orthonormalize_rows_cgs2(raw_cols.T, rank_tol=1e-9)
        if not all(bool(x) for x in valid_m):
            raise RuntimeError("degenerate magnitude-shock SVD column after CGS2 projection")
        # One final projection + CGS2 pass to guarantee < 1e-14 orthogonality:
        q_clean = project_columns_orthogonal_to_pin(q_cols, q_prot)
        q_cols2, _ = orthonormalize_rows_cgs2(q_clean.T, rank_tol=1e-9)
        return q_cols2.contiguous(), s_m

    u_mag, s_all = _svd_top_k(delta_perp, rank_k)
    tot_energy = float(s_all.square().sum().item())
    top_energy = float(s_all[:rank_k].square().sum().item())
    energy_ratio = top_energy / max(tot_energy, eps)

    # Split-half principal angle stability check:
    even_perp = delta_perp[0::2]
    odd_perp = delta_perp[1::2]
    if even_perp.shape[0] >= rank_k and odd_perp.shape[0] >= rank_k:
        u_even, _ = _svd_top_k(even_perp, rank_k)
        u_odd, _ = _svd_top_k(odd_perp, rank_k)
        _, cos_vals, _ = torch.linalg.svd(u_even.T @ u_odd, full_matrices=False)
        split_min_cos = float(cos_vals.min().clamp(0.0, 1.0).item())
    else:
        split_min_cos = 1.0

    wu_row_norms = torch.linalg.vector_norm(wu_eff, dim=1, keepdim=True).clamp_min(eps)
    wu_unit = wu_eff / wu_row_norms
    max_wu_dot = float((wu_unit @ u_mag).abs().max().item())
    max_prot_dot = float((q_prot.T @ u_mag).abs().max().item()) if q_prot.shape[1] > 0 else 0.0
    mu_sm = hs.mean(dim=0)
    mu_sm_unit = mu_sm / torch.linalg.vector_norm(mu_sm).clamp_min(eps)
    small_mean_cos = float(torch.linalg.vector_norm(mu_sm_unit @ u_mag).item())

    return MagnitudeSubspaceLayerFit(
        layer_idx=int(layer_idx),
        rank_k=int(rank_k),
        u_mag=u_mag,
        q_protect=q_prot,
        singular_values=tuple(round(float(v), 6) for v in s_all[: min(8, int(s_all.shape[0]))].tolist()),
        explained_energy_ratio=round(energy_ratio, 6),
        split_half_min_cos=round(split_min_cos, 6),
        max_wu_digit_abs_dot=max_wu_dot,
        max_qa_protect_abs_dot=max_prot_dot,
        small_mean_abs_cos=small_mean_cos,
        qa_shrinkage_report=qa_rep,
    )


def apply_linear_wdown_deflation(
    w_down: torch.Tensor,
    u_basis: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Return `(I - alpha * U @ U.T) @ W_down` with identical shape and dtype (`0` runtime hooks)."""
    if w_down.ndim != 2:
        raise ValueError(f"w_down must be 2D [d_model, d_ff], got {tuple(w_down.shape)}")
    if not math.isfinite(alpha) or not 0.0 <= float(alpha) <= 2.0:
        raise ValueError(f"alpha must lie in [0, 2], got {alpha!r}")
    d_model = int(w_down.shape[0])
    u64 = u_basis.detach().to(dtype=torch.float64, device=w_down.device)
    if u64.ndim != 2 or int(u64.shape[0]) != d_model:
        raise ValueError(f"u_basis must have shape [{d_model}, k], got {tuple(u64.shape)}")
    if float(alpha) == 0.0 or u64.shape[1] == 0:
        return w_down.clone()
    w64 = w_down.detach().to(dtype=torch.float64)
    proj = u64 @ (u64.T @ w64)
    out64 = w64 - float(alpha) * proj
    return out64.to(dtype=w_down.dtype).contiguous()


def build_matched_householder_sham_subspace(
    u_mag: torch.Tensor,
    q_protect: torch.Tensor,
    w_down: torch.Tensor,
    alpha: float,
    *,
    seed: int = 20261128,
    num_reflections: int = 6,
) -> tuple[torch.Tensor, float, dict[str, float]]:
    """Construct a rank-matched Householder orthogonal sham `U_sham` inside `col([Q_protect, U_mag])^perp`.

    Applies a chain of Householder reflections `I - 2 v_r v_r^T` strictly within the orthogonal
    complement of `[Q_protect, U_mag]` and solves `alpha_sham` to match `||Delta W_down||_F`
    (clamped to `[0, 1]` when requested or exact Frobenius scale when `<= 1.5`).
    """
    d_model, rank_k = int(u_mag.shape[0]), int(u_mag.shape[1])
    u64 = u_mag.detach().to(dtype=torch.float64, device="cpu")
    qp64 = q_protect.detach().to(dtype=torch.float64, device="cpu")
    w64 = w_down.detach().to(dtype=torch.float64, device="cpu")

    q_block = qp64.clone()
    for j in range(rank_k):
        q_block, _ = cgs2_append_column(q_block, u64[:, j], rank_tol=1e-9, check_residual_on_host=True)
    if int(q_block.shape[1]) + rank_k >= d_model:
        raise ValueError("insufficient free dimensions for orthogonal Householder sham basis")

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    # Build initial deterministic seed frame in `col(q_block)^perp`, then mix via Householder reflections:
    raw_init = torch.randn((d_model, rank_k), generator=gen, dtype=torch.float64)
    raw_init = project_columns_orthogonal_to_pin(raw_init, q_block)
    u_cols, ok = orthonormalize_rows_cgs2(raw_init.T, rank_tol=1e-9)
    if not all(bool(x) for x in ok):
        raise RuntimeError("failed initializing orthogonal sham frame")
    u_sham = u_cols.contiguous()

    for _ in range(max(1, int(num_reflections))):
        v_raw = torch.randn((d_model, 1), generator=gen, dtype=torch.float64)
        v_perp = project_columns_orthogonal_to_pin(v_raw, q_block).reshape(-1)
        v_norm = float(torch.linalg.vector_norm(v_perp).item())
        if v_norm > 1e-9:
            v_unit = v_perp / v_norm
            # Apply Householder reflection `(I - 2 v v^T)` restricted to `col(q_block)^perp`:
            u_sham = u_sham - 2.0 * torch.outer(v_unit, v_unit @ u_sham)

    u_sham = project_columns_orthogonal_to_pin(u_sham, q_block)
    u_cols2, _ = orthonormalize_rows_cgs2(u_sham.T, rank_tol=1e-9)
    u_sham = u_cols2.contiguous()

    true_delta_norm = float(torch.linalg.matrix_norm(float(alpha) * (u64 @ (u64.T @ w64)), ord="fro").item())
    unit_sham_norm = float(torch.linalg.matrix_norm(u_sham @ (u_sham.T @ w64), ord="fro").item())
    alpha_sham = min(1.5, true_delta_norm / max(unit_sham_norm, 1e-12))
    sham_delta_norm = float(torch.linalg.matrix_norm(alpha_sham * (u_sham @ (u_sham.T @ w64)), ord="fro").item())

    diag = {
        "true_fro_norm": round(true_delta_norm, 6),
        "sham_fro_norm": round(sham_delta_norm, 6),
        "fro_ratio": round(sham_delta_norm / max(true_delta_norm, 1e-12), 6),
        "max_cos_with_true_u_mag": float((u64.T @ u_sham).abs().max().item()),
        "max_cos_with_q_protect": float((qp64.T @ u_sham).abs().max().item()) if qp64.shape[1] > 0 else 0.0,
    }
    return u_sham, alpha_sham, diag
