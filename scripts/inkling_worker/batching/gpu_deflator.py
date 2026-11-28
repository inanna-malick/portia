"""Zero-sync GPU-resident `Visit-41` (`17@2`) deflation stepper, `0..stem_tokens` commitment harvester,
and `fp64` 2-pass Classical Gram-Schmidt (`CGS2`) basis builder (`ADR-03`, `D1`, `D5`)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from operator import index
import os
from pathlib import Path
import threading
from typing import Any

import torch

from ..deflation import (
    DEFAULT_CARRIER_SPIKE_RMS_CLIP,
    DEFAULT_MAX_RUT_LAG,
    EMPIRICAL_OUTLIER_COORDS,
    INKLING_CARRIER_OUTLIER_COORDS,
    MAX_INKLING_CARRIER_OUTLIER_COORD,
    _compute_sigma_factors,
    _compute_sigma_sqrt_from_inv_sqrt,
    _orthonormalize_rows_mgs,
    load_deflation_safetensors_cached,
    resolve_outlier_coords_for_dim,
)

VISIT_41_IDX: int = 41
DEFAULT_DEFLATOR_STEM_TOKENS: int = 32


@dataclass(frozen=True, slots=True)
class DeflationTurnSummary:
    """Single end-of-turn CPU readout from `GpuVisit41DeflationStepper`."""

    v41_whitened_max_lag4_cos: float | None
    prior_turn_max_lag4_cos: float | None
    intra_turn_max_lag4_cos: float | None
    commitment_vector_cpu: torch.Tensor | None
    turn_vector_cpu: torch.Tensor | None
    steps_applied: int
    commitment_steps: int
    turn_steps: int
    rut_events: int = 0


def _validate_gamma(gamma: float) -> None:
    if not math.isfinite(gamma) or not 0.0 <= gamma <= 2.0:
        raise ValueError(f"gamma must be finite and lie in [0, 2], got {gamma!r}")


def _build_outlier_keep_mask_sync_free(
    d_model: int,
    outlier_coords: Sequence[int],
    device: torch.device,
) -> torch.Tensor:
    """Construct `[D]` `fp64` keep-mask (`0.0` at masked carrier coords, `1.0` elsewhere) with `0` H2D syncs."""
    mask = torch.ones((d_model,), dtype=torch.float64, device=device)
    for raw_c in outlier_coords:
        c = int(raw_c)
        if 0 <= c < d_model:
            mask[c : c + 1].zero_()
    return mask


from worker_common.deflation import (
    DEFAULT_PIN_SUBSPACE_RANK,
    cgs2_append_column,
    extract_whitened_pin_subspace,
    project_columns_orthogonal_to_pin,
)


def append_cgs2_orthonormal_column(
    q_mat: torch.Tensor,
    v_new: torch.Tensor,
    eps: float = 1e-8,
    *,
    outlier_keep_mask: torch.Tensor | None = None,
    check_residual_on_host: bool = True,
) -> torch.Tensor:
    """Append `v_new` to `[D, r]` orthonormal basis `q_mat` via shared 2-pass `CGS2` in `fp64`."""
    q_out, _ = cgs2_append_column(
        q_mat,
        v_new,
        keep_mask=outlier_keep_mask,
        rank_tol=eps,
        check_residual_on_host=check_residual_on_host,
    )
    return q_out


def _orthonormalize_q_columns_sync_free(
    q_dev: torch.Tensor,
    *,
    outlier_keep_mask: torch.Tensor | None = None,
    eps: float = 1e-10,
) -> torch.Tensor:
    """Orthonormalize `[D, r]` columns via 2-pass `CGS2` in `fp64` with `outlier_keep_mask` applied (`0` host syncs)."""
    d_model, n_cols = int(q_dev.shape[0]), int(q_dev.shape[1])
    if n_cols == 0:
        return q_dev.contiguous()
    q_orth = torch.empty((d_model, 0), dtype=torch.float64, device=q_dev.device)
    for col_i in range(n_cols):
        q_orth = append_cgs2_orthonormal_column(
            q_orth,
            q_dev[:, col_i],
            eps=eps,
            outlier_keep_mask=outlier_keep_mask,
            check_residual_on_host=False,
        )
    return q_orth


def save_deflation_basis_safetensors(
    path: Path | str,
    q_mat: torch.Tensor,
    *,
    mu_bg: torch.Tensor | None = None,
    sigma_inv: torch.Tensor | None = None,
    sigma_inv_sqrt: torch.Tensor | None = None,
    sigma_sqrt: torch.Tensor | None = None,
    basis_dtype: torch.dtype = torch.float32,
) -> Path:
    """Persist `[D, r]` orthonormal basis `q_mat` as `[r, D]` `"basis"` `.safetensors` compatible with
    `load_deflation_safetensors_cached` (`deflation.py`) and `read_deflation_basis_safetensors` (`trace_deck.rs`)."""
    from safetensors.torch import save_file

    if q_mat.ndim != 2:
        raise ValueError(f"q_mat must have shape [D, r], got {tuple(q_mat.shape)}")
    d_model = int(q_mat.shape[0])

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    basis_rows = q_mat.detach().T.to(device="cpu", dtype=basis_dtype).contiguous()
    tensors: dict[str, torch.Tensor] = {"basis": basis_rows}

    if mu_bg is not None:
        m_cpu = mu_bg.detach().reshape(-1).to(device="cpu", dtype=torch.float64).contiguous()
        if int(m_cpu.shape[0]) != d_model:
            raise ValueError(f"mu_bg dim {int(m_cpu.shape[0])} != d_model={d_model}")
        tensors["mu_bg"] = m_cpu
    if sigma_inv is not None:
        s_inv_cpu = sigma_inv.detach().to(device="cpu", dtype=torch.float64).contiguous()
        if s_inv_cpu.shape not in ((d_model,), (d_model, d_model)):
            raise ValueError(f"Invalid sigma_inv shape {tuple(s_inv_cpu.shape)} for d_model={d_model}")
        tensors["sigma_inv"] = s_inv_cpu
    if sigma_inv_sqrt is not None:
        s_sq_cpu = sigma_inv_sqrt.detach().to(device="cpu", dtype=torch.float64).contiguous()
        if s_sq_cpu.shape not in ((d_model,), (d_model, d_model)):
            raise ValueError(f"Invalid sigma_inv_sqrt shape {tuple(s_sq_cpu.shape)} for d_model={d_model}")
        tensors["sigma_inv_sqrt"] = s_sq_cpu
    if sigma_sqrt is not None:
        s_pos_cpu = sigma_sqrt.detach().to(device="cpu", dtype=torch.float64).contiguous()
        if s_pos_cpu.shape not in ((d_model,), (d_model, d_model)):
            raise ValueError(f"Invalid sigma_sqrt shape {tuple(s_pos_cpu.shape)} for d_model={d_model}")
        tensors["sigma_sqrt"] = s_pos_cpu

    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    save_file(tensors, str(tmp_path))
    os.replace(tmp_path, out_path)
    return out_path


class GpuVisit41DeflationStepper:
    """Zero-sync GPU-resident `Visit-41` (`17@2`) deflation stepper and `0..stem_tokens` commitment harvester.

    All per-token whitening, subspace deflation, dynamic period-`1..max_rut_lag` rut breaking,
    commitment-window accumulation, and lag-`1..max_rut_lag` cosine tracking execute strictly in
    device tensors with `0` `.cpu()`, `0` `.item()`, and `0` `.nonzero()` calls.
    """

    def __init__(
        self,
        mu_bg: torch.Tensor,
        q_k: torch.Tensor,
        gamma: float = 1.0,
        target_visit: int = VISIT_41_IDX,
        max_tokens: int = DEFAULT_DEFLATOR_STEM_TOKENS,
        *,
        stem_tokens: int | None = None,
        rut_cosine_threshold: float | None = None,
        auto_deflate_on_rut: bool = False,
        carrier_spike_rms_clip: float | None = DEFAULT_CARRIER_SPIKE_RMS_CLIP,
        outlier_coords: Sequence[int] | None = None,
        sigma_inv: torch.Tensor | None = None,
        sigma_inv_sqrt: torch.Tensor | None = None,
        sigma_sqrt: torch.Tensor | None = None,
        sigma_inv_is_identity: bool | None = None,
        max_rut_lag: int = DEFAULT_MAX_RUT_LAG,
        prior_turn_history: Sequence[torch.Tensor] | torch.Tensor = (),
        pin_q: torch.Tensor | None = None,
        prompt_rows: torch.Tensor | None = None,
        pin_subspace_rank: int = DEFAULT_PIN_SUBSPACE_RANK,
        device: torch.device | str | None = None,
        spec_sha16: str | None = None,
        armed: bool = True,
        assume_orthonormal_q: bool = False,
    ) -> None:
        _validate_gamma(gamma)
        d_model = int(mu_bg.shape[0]) if mu_bg.ndim == 1 else -1
        if d_model < 1 or q_k.ndim != 2 or int(q_k.shape[0]) != d_model:
            raise ValueError(
                f"mu_bg [D] {tuple(mu_bg.shape)} and q_k [D, r] {tuple(q_k.shape)} must share D >= 1"
            )
        if rut_cosine_threshold is not None and (
            not math.isfinite(float(rut_cosine_threshold)) or not -1.0 <= float(rut_cosine_threshold) <= 1.0
        ):
            raise ValueError(f"rut_cosine_threshold must lie in [-1, 1], got {rut_cosine_threshold!r}")

        dev = torch.device(device) if device is not None else mu_bg.device
        self.device: torch.device = dev
        self.d_model: int = d_model
        self.gamma: float = float(gamma)
        self.target_visit: int = index(target_visit)
        eff_max = max(0, index(max_tokens))
        eff_stem = eff_max if stem_tokens is None else max(0, index(stem_tokens))
        self.stem_tokens: int = eff_stem
        self.max_tokens: int = eff_max
        self.max_rut_lag: int = max(1, index(max_rut_lag))
        self.rut_cosine_threshold: float | None = (
            None if rut_cosine_threshold is None else float(rut_cosine_threshold)
        )
        self.auto_deflate_on_rut: bool = bool(auto_deflate_on_rut)
        self.carrier_spike_rms_clip: float | None = (
            None if carrier_spike_rms_clip is None else float(carrier_spike_rms_clip)
        )
        self.spec_sha16: str | None = str(spec_sha16).strip() if spec_sha16 else None
        self._explicit_armed: bool = bool(armed)

        self.mu_bg: torch.Tensor = mu_bg.detach().to(device=dev, dtype=torch.float64)

        self._explicit_outlier_coords: tuple[int, ...] | None = (
            None
            if outlier_coords is None
            else tuple(int(c) for c in outlier_coords if 0 <= int(c) < d_model)
        )
        self.outlier_coords: tuple[int, ...] = resolve_outlier_coords_for_dim(d_model, outlier_coords)

        if sigma_inv_sqrt is not None:
            if sigma_sqrt is not None and not self.outlier_coords:
                self.sigma_inv_sqrt: torch.Tensor | None = sigma_inv_sqrt.detach().to(
                    device=dev, dtype=torch.float64
                )
                self.sigma_sqrt: torch.Tensor | None = sigma_sqrt.detach().to(
                    device=dev, dtype=torch.float64
                )
                self.sigma_inv_is_identity: bool = (
                    bool(sigma_inv_is_identity) if sigma_inv_is_identity is not None else False
                )
            else:
                inv_sq_cpu, sq_cpu, is_ident = _compute_sigma_sqrt_from_inv_sqrt(
                    sigma_inv_sqrt.detach().to(device="cpu", dtype=torch.float64),
                    outlier_coords=self.outlier_coords,
                )
                self.sigma_inv_sqrt = inv_sq_cpu.to(device=dev, dtype=torch.float64) if inv_sq_cpu is not None else None
                self.sigma_sqrt = sq_cpu.to(device=dev, dtype=torch.float64) if sq_cpu is not None else None
                self.sigma_inv_is_identity = (
                    is_ident if sigma_inv_is_identity is None else bool(sigma_inv_is_identity)
                )
        elif sigma_inv is not None:
            inv_sq_cpu, sq_cpu, is_ident = _compute_sigma_factors(
                sigma_inv.detach().to(device="cpu", dtype=torch.float64),
                outlier_coords=self.outlier_coords,
            )
            self.sigma_inv_sqrt = inv_sq_cpu.to(device=dev, dtype=torch.float64) if inv_sq_cpu is not None else None
            self.sigma_sqrt = sq_cpu.to(device=dev, dtype=torch.float64) if sq_cpu is not None else None
            self.sigma_inv_is_identity = (
                is_ident if sigma_inv_is_identity is None else bool(sigma_inv_is_identity)
            )
        else:
            self.sigma_inv_sqrt = None
            self.sigma_sqrt = None
            self.sigma_inv_is_identity = (
                True if sigma_inv_is_identity is None else bool(sigma_inv_is_identity)
            )

        self.outlier_keep_mask: torch.Tensor = _build_outlier_keep_mask_sync_free(
            d_model, self.outlier_coords, dev
        )
        self.pin_subspace_rank: int = max(0, index(pin_subspace_rank))
        if pin_q is not None and int(pin_q.numel()) > 0:
            pq = pin_q.detach().to(device=dev, dtype=torch.float64)
            if pq.ndim != 2 or int(pq.shape[0]) != d_model:
                raise ValueError(f"pin_q shape {tuple(pq.shape)} must be [D={d_model}, r_pin]")
            self.pin_q: torch.Tensor = _orthonormalize_q_columns_sync_free(
                pq, outlier_keep_mask=self.outlier_keep_mask, eps=1e-10
            )
        elif prompt_rows is not None and int(prompt_rows.numel()) > 0 and self.pin_subspace_rank > 0:
            self.pin_q = extract_whitened_pin_subspace(
                prompt_rows,
                mu_bg=self.mu_bg,
                outlier_keep_mask=self.outlier_keep_mask,
                sigma_inv_sqrt=self.sigma_inv_sqrt,
                sigma_inv_is_identity=self.sigma_inv_is_identity,
                max_rank=self.pin_subspace_rank,
            )
        else:
            self.pin_q = torch.empty((d_model, 0), dtype=torch.float64, device=dev)

        q_dev = q_k.detach().to(device=dev, dtype=torch.float64)
        if int(q_dev.shape[1]) == 0:
            self.q_eff: torch.Tensor = q_dev.contiguous()
        elif assume_orthonormal_q and not self.outlier_coords and int(self.pin_q.shape[1]) == 0:
            self.q_eff = q_dev.contiguous()
        else:
            if int(self.pin_q.shape[1]) > 0:
                q_dev = project_columns_orthogonal_to_pin(
                    q_dev, self.pin_q, keep_mask=self.outlier_keep_mask
                )
            self.q_eff = _orthonormalize_q_columns_sync_free(
                q_dev,
                outlier_keep_mask=self.outlier_keep_mask if (self.outlier_coords or int(self.pin_q.shape[1]) > 0) else None,
                eps=1e-10,
            )

        if isinstance(prior_turn_history, torch.Tensor):
            if prior_turn_history.numel() == 0:
                self.prior_turn_mat: torch.Tensor = torch.empty((0, d_model), dtype=torch.float64, device=dev)
            else:
                pt = prior_turn_history.detach().reshape(-1, d_model).to(device=dev, dtype=torch.float64)
                self.prior_turn_mat = pt[-self.max_rut_lag :].contiguous()
        elif prior_turn_history:
            tail = list(prior_turn_history)[-self.max_rut_lag :]
            stacked = torch.stack([v.detach().reshape(d_model).to(dtype=torch.float64) for v in tail], dim=0)
            self.prior_turn_mat = stacked.to(device=dev, dtype=torch.float64).contiguous()
        else:
            self.prior_turn_mat = torch.empty((0, d_model), dtype=torch.float64, device=dev)

        self._max_dyn_rut_cols: int = min(64, max(1, d_model))
        self._dyn_rut_q_buf: torch.Tensor = torch.zeros(
            (d_model, self._max_dyn_rut_cols), dtype=torch.float64, device=dev
        )
        self._dyn_rut_write_idx_buf: torch.Tensor = torch.zeros((), dtype=torch.long, device=dev)
        self._ever_attempted_dyn_rut: bool = False
        self._rut_armed_buf: torch.Tensor = torch.zeros((), dtype=torch.bool, device=dev)
        self._rut_events_buf: torch.Tensor = torch.zeros((), dtype=torch.long, device=dev)
        self._steps_applied_buf: torch.Tensor = torch.zeros((), dtype=torch.long, device=dev)

        self.intra_ring: torch.Tensor = torch.zeros((self.max_rut_lag, d_model), dtype=torch.float64, device=dev)
        self.commitment_v_sum: torch.Tensor = torch.zeros((d_model,), dtype=torch.float64, device=dev)
        self.turn_v_sum: torch.Tensor = torch.zeros((d_model,), dtype=torch.float64, device=dev)
        self.max_lag_cos_buf: torch.Tensor = torch.full((), -2.0, dtype=torch.float64, device=dev)
        self.max_prior_turn_lag_cos_buf: torch.Tensor = torch.full((), -2.0, dtype=torch.float64, device=dev)
        self.max_intra_lag_cos_buf: torch.Tensor = torch.full((), -2.0, dtype=torch.float64, device=dev)

        self._steps_applied_fast: int = 0
        self._used_gpu_dynamic_gate: bool = False
        self._active_thinking_steps: int = 0
        self._commitment_steps: int = 0
        self._turn_steps: int = 0
        self._intra_count: int = 0
        self._ring_write_idx: int = 0
        self._has_any_lag_cos: bool = False
        self._has_prior_lag_cos: bool = False
        self._has_intra_lag_cos: bool = False

    @classmethod
    def from_wire_spec(
        cls,
        raw_spec: dict[str, Any] | None,
        *,
        d_model: int,
        device: torch.device | str = "cpu",
        max_tokens: int = DEFAULT_DEFLATOR_STEM_TOKENS,
        stem_tokens: int | None = None,
        prior_turn_history: Sequence[torch.Tensor] | torch.Tensor = (),
        pin_q: torch.Tensor | None = None,
        prompt_rows: torch.Tensor | None = None,
        blob_store: Any = None,
    ) -> GpuVisit41DeflationStepper | None:
        """Construct an armed `GpuVisit41DeflationStepper` from `Visit41DeflationWireSpec` JSON, CAS blob, or `.safetensors`."""
        if raw_spec is None:
            return None
        dev = torch.device(device)
        gamma = float(raw_spec.get("gamma", 1.0))
        raw_vecs = raw_spec.get("prior_whitened_vectors") or []
        rut_thresh_raw = raw_spec.get("rut_cosine_threshold", 0.98)
        rut_thresh = float(rut_thresh_raw) if rut_thresh_raw is not None else None
        max_rut_lag = max(1, int(raw_spec.get("max_rut_lag", DEFAULT_MAX_RUT_LAG) or DEFAULT_MAX_RUT_LAG))
        spec_sha16_raw = raw_spec.get("spec_sha16")
        spec_sha16 = (
            str(spec_sha16_raw).strip()
            if spec_sha16_raw is not None and str(spec_sha16_raw).strip()
            else None
        )
        st_path_raw = raw_spec.get("safetensors_path")
        st_path = str(st_path_raw).strip() if st_path_raw is not None and str(st_path_raw).strip() else None
        st_blob_raw = raw_spec.get("safetensors_blob_sha256")
        st_blob_sha = (
            str(st_blob_raw).strip()
            if st_blob_raw is not None and str(st_blob_raw).strip()
            else None
        )

        mu_bg_cpu = torch.zeros((d_model,), dtype=torch.float64)
        sigma_inv_sqrt_cpu: torch.Tensor | None = None
        sigma_sqrt_cpu: torch.Tensor | None = None
        sigma_inv_is_identity = True
        basis_rows_cpu: list[torch.Tensor] = []

        cached = None
        if st_blob_sha is not None:
            if blob_store is None:
                raise ValueError("safetensors_blob_sha256 requires an active BlobStore")
            resolved_blob = blob_store.require_path(st_blob_sha)
            was_directly_pinned = st_blob_sha in getattr(blob_store, "_pinned_sha256s", ())
            pinned_temp = False
            if not was_directly_pinned and hasattr(blob_store, "pin") and hasattr(blob_store, "unpin"):
                blob_store.pin(st_blob_sha)
                pinned_temp = True
            try:
                cached = load_deflation_safetensors_cached(
                    resolved_blob,
                    spec_sha16=spec_sha16,
                    cache_key_override=f"blob:{st_blob_sha}",
                    d_model=d_model,
                )
            finally:
                if pinned_temp:
                    blob_store.unpin(st_blob_sha)
        elif st_path is not None:
            cached = load_deflation_safetensors_cached(
                st_path,
                spec_sha16=spec_sha16,
                d_model=d_model,
            )

        if cached is not None:
            if cached.mu_bg is not None:
                mu_bg_cpu = cached.mu_bg
            if cached.sigma_inv_sqrt is not None:
                sigma_inv_sqrt_cpu = cached.sigma_inv_sqrt
            if cached.sigma_sqrt is not None:
                sigma_sqrt_cpu = cached.sigma_sqrt
            sigma_inv_is_identity = cached.sigma_inv_is_identity
            if int(cached.basis.shape[0]) > 0:
                basis_rows_cpu.append(cached.basis)

        if raw_vecs:
            mat_cpu = torch.tensor(raw_vecs, dtype=torch.float64)
            if mat_cpu.ndim != 2 or int(mat_cpu.shape[1]) != d_model:
                raise ValueError(
                    f"prior_whitened_vectors shape {tuple(mat_cpu.shape)} incompatible with d_model={d_model}"
                )
            basis_rows_cpu.append(mat_cpu)

        raw_outliers = raw_spec.get("outlier_coords")
        outlier_coords = resolve_outlier_coords_for_dim(d_model, raw_outliers)
        if basis_rows_cpu:
            basis_cat = torch.cat(basis_rows_cpu, dim=0)
            if outlier_coords:
                basis_cat = basis_cat.clone()
                basis_cat[:, list(outlier_coords)] = 0.0
            q_cpu = _orthonormalize_rows_mgs(basis_cat)
        else:
            q_cpu = torch.empty((d_model, 0), dtype=torch.float64)

        return cls(
            mu_bg=mu_bg_cpu.to(device=dev),
            q_k=q_cpu.to(device=dev),
            gamma=gamma,
            max_tokens=max_tokens,
            stem_tokens=stem_tokens,
            rut_cosine_threshold=rut_thresh,
            auto_deflate_on_rut=(rut_thresh is not None),
            outlier_coords=raw_outliers,
            sigma_inv_sqrt=sigma_inv_sqrt_cpu.to(device=dev) if sigma_inv_sqrt_cpu is not None else None,
            sigma_sqrt=sigma_sqrt_cpu.to(device=dev) if sigma_sqrt_cpu is not None else None,
            sigma_inv_is_identity=sigma_inv_is_identity,
            max_rut_lag=max_rut_lag,
            prior_turn_history=prior_turn_history,
            pin_q=pin_q,
            prompt_rows=prompt_rows,
            device=dev,
            spec_sha16=spec_sha16,
            armed=True,
            assume_orthonormal_q=(
                (pin_q is None or int(pin_q.numel()) == 0)
                and (prompt_rows is None or int(prompt_rows.numel()) == 0)
            ),
        )

    @property
    def is_armed(self) -> bool:
        return self._explicit_armed

    @property
    def steps_applied(self) -> int:
        if self._used_gpu_dynamic_gate:
            return int(self._steps_applied_buf.detach().cpu().item())
        return self._steps_applied_fast

    @property
    def commitment_steps(self) -> int:
        return self._commitment_steps

    @property
    def turn_steps(self) -> int:
        return self._turn_steps

    def arm(self, *, reset_window_budget: bool = False) -> None:
        self._explicit_armed = True
        if reset_window_budget:
            self._active_thinking_steps = 0

    def disarm(self) -> None:
        self._explicit_armed = False
        self._rut_armed_buf.fill_(False)

    def disarm_explicit(self) -> None:
        """Clear explicit arming while preserving any GPU-detected cross-turn `_rut_armed_buf` state."""
        self._explicit_armed = False

    def reset(self, *, q_eff: torch.Tensor | None = None) -> None:
        """Reset per-turn GPU accumulators in-place with `0` allocations and `0` host syncs."""
        if q_eff is not None:
            if q_eff.ndim != 2 or int(q_eff.shape[0]) != self.d_model:
                raise ValueError(f"Expected q_eff [D={self.d_model}, r], got {tuple(q_eff.shape)}")
            q_dev = q_eff.detach().to(device=self.device, dtype=torch.float64)
            if int(q_dev.shape[1]) == 0:
                self.q_eff = q_dev.contiguous()
            else:
                self.q_eff = _orthonormalize_q_columns_sync_free(
                    q_dev,
                    outlier_keep_mask=self.outlier_keep_mask if self.outlier_coords else None,
                    eps=1e-10,
                )

        self._dyn_rut_q_buf.zero_()
        self._dyn_rut_write_idx_buf.zero_()
        self._ever_attempted_dyn_rut = False
        self._rut_armed_buf.fill_(False)
        self._rut_events_buf.zero_()
        self._steps_applied_buf.zero_()

        self.intra_ring.zero_()
        self.commitment_v_sum.zero_()
        self.turn_v_sum.zero_()
        self.max_lag_cos_buf.fill_(-2.0)
        self.max_prior_turn_lag_cos_buf.fill_(-2.0)
        self.max_intra_lag_cos_buf.fill_(-2.0)

        self._steps_applied_fast = 0
        self._used_gpu_dynamic_gate = False
        self._active_thinking_steps = 0
        self._commitment_steps = 0
        self._turn_steps = 0
        self._intra_count = 0
        self._ring_write_idx = 0
        self._has_any_lag_cos = False
        self._has_prior_lag_cos = False
        self._has_intra_lag_cos = False

    def _whiten_unit_gpu(self, row_1d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Whiten, pre-mask (`d == 2304` *before* `sigma_inv_sqrt`), `6.0 * bulk_rms`-clip, and unit-normalize `row_1d` (`0` host syncs)."""
        centered = (row_1d.to(dtype=torch.float64) - self.mu_bg) * self.outlier_keep_mask
        if self.sigma_inv_is_identity or self.sigma_inv_sqrt is None:
            w = centered
        else:
            if self.sigma_inv_sqrt.ndim == 1:
                w = centered * self.sigma_inv_sqrt
            else:
                w = centered @ self.sigma_inv_sqrt.T
            if self.outlier_coords:
                w = w * self.outlier_keep_mask

        if (
            self.carrier_spike_rms_clip is not None
            and self.carrier_spike_rms_clip > 0.0
            and self.d_model >= 16
        ):
            sq_sorted, _ = torch.sort(w * w)
            trimmed_count = max(1, self.d_model - max(1, self.d_model // 32))
            bulk_rms = torch.sqrt(sq_sorted[:trimmed_count].mean().clamp_min(0.0))
            cap = self.carrier_spike_rms_clip * bulk_rms
            w = torch.where(bulk_rms > 1e-12, torch.minimum(torch.maximum(w, -cap), cap), w)

        norm = torch.linalg.vector_norm(w)
        valid = torch.isfinite(norm) & (norm > 1e-12)
        w_unit = torch.where(valid, w / norm.clamp_min(1e-12), torch.zeros_like(w))
        return w_unit, valid

    def _deflate_subtensor_with_basis_gpu(self, h_sub: torch.Tensor, basis_q: torch.Tensor) -> torch.Tensor:
        """Apply exact `Sigma_bg^{-1}`-orthogonal projection
        `x' = x - gamma * Sigma_bg^{1/2} Q Q^T Sigma_bg^{-1/2} (x - mu_bg)` (`P^2 == P` at `gamma = 1`, `S3 P0-4`) on GPU."""
        x = h_sub.to(dtype=torch.float64)
        centered_masked = (x - self.mu_bg) * self.outlier_keep_mask
        if not self.sigma_inv_is_identity and self.sigma_inv_sqrt is not None and self.sigma_sqrt is not None:
            if self.sigma_inv_sqrt.ndim == 1:
                whitened = centered_masked * self.sigma_inv_sqrt
            else:
                whitened = centered_masked @ self.sigma_inv_sqrt.T
            proj_w = (whitened @ basis_q) @ basis_q.T
            if self.sigma_sqrt.ndim == 1:
                projected = proj_w * self.sigma_sqrt
            else:
                projected = proj_w @ self.sigma_sqrt.T
            if self.outlier_coords:
                projected = projected * self.outlier_keep_mask
        else:
            projected = (centered_masked @ basis_q) @ basis_q.T
        return (x - self.gamma * projected).to(dtype=h_sub.dtype)

    def _deflate_subtensor_gpu(self, h_sub: torch.Tensor) -> torch.Tensor:
        return self._deflate_subtensor_with_basis_gpu(h_sub, self.q_eff)

    @property
    def dyn_rut_cols_used(self) -> int:
        return min(self._max_dyn_rut_cols, int(self._dyn_rut_write_idx_buf.detach().cpu().item()))

    def _append_dyn_rut_col_sync_free(self, cand_vec: torch.Tensor) -> None:
        k_cap = self._max_dyn_rut_cols
        if k_cap <= 0:
            return
        v = cand_vec * self.outlier_keep_mask
        if int(self.pin_q.shape[1]) > 0:
            v = v - self.pin_q @ (self.pin_q.T @ v)
            v = v - self.pin_q @ (self.pin_q.T @ v)
        if int(self.q_eff.shape[1]) > 0:
            v = v - self.q_eff @ (self.q_eff.T @ v)
            v = v - self.q_eff @ (self.q_eff.T @ v)
        q_d = self._dyn_rut_q_buf
        v = v - q_d @ (q_d.T @ v)
        v = v - q_d @ (q_d.T @ v)
        if self.outlier_coords:
            v = v * self.outlier_keep_mask
        res_norm = torch.linalg.vector_norm(v)
        valid_new = torch.isfinite(res_norm) & (res_norm > 1e-10)
        unit_col = torch.where(
            valid_new,
            v / res_norm.clamp_min(1e-12),
            torch.zeros_like(v),
        )
        col_slot = torch.remainder(self._dyn_rut_write_idx_buf, k_cap)
        idx_2d = col_slot.view(1, 1).expand(self.d_model, 1)
        prev_col = q_d.gather(1, idx_2d)
        next_col = torch.where(valid_new, unit_col.unsqueeze(1), prev_col)
        q_d.scatter_(1, idx_2d, next_col)
        self._dyn_rut_write_idx_buf = self._dyn_rut_write_idx_buf + valid_new.to(torch.long)
        self._ever_attempted_dyn_rut = True

    def _record_whitened_step_gpu(
        self,
        row_1d: torch.Tensor,
        *,
        in_commitment_window: bool,
        track_intra_step: bool,
    ) -> None:
        w_unit, valid = self._whiten_unit_gpu(row_1d)

        if int(self.prior_turn_mat.shape[0]) > 0:
            dots_prior = (self.prior_turn_mat @ w_unit).clamp(-1.0, 1.0)
            cand_prior = torch.where(valid, dots_prior.amax(), self.max_prior_turn_lag_cos_buf)
            self.max_prior_turn_lag_cos_buf = torch.maximum(self.max_prior_turn_lag_cos_buf, cand_prior)
            self.max_lag_cos_buf = torch.maximum(self.max_lag_cos_buf, cand_prior)
            self._has_prior_lag_cos = True
            self._has_any_lag_cos = True

        if track_intra_step and self._intra_count > 0:
            valid_hist = min(self._intra_count, self.max_rut_lag)
            ring_slice = self.intra_ring[:valid_hist]
            dots_intra = (ring_slice @ w_unit).clamp(-1.0, 1.0)
            cand_intra = torch.where(valid, dots_intra.amax(), self.max_intra_lag_cos_buf)
            self.max_intra_lag_cos_buf = torch.maximum(self.max_intra_lag_cos_buf, cand_intra)
            self.max_lag_cos_buf = torch.maximum(self.max_lag_cos_buf, cand_intra)
            self._has_intra_lag_cos = True
            self._has_any_lag_cos = True

        if in_commitment_window:
            self.commitment_v_sum = self.commitment_v_sum + w_unit
            self._commitment_steps += 1

        self.turn_v_sum = self.turn_v_sum + w_unit
        self._turn_steps += 1

        if track_intra_step:
            self.intra_ring[self._ring_write_idx].copy_(w_unit)
            self._ring_write_idx = (self._ring_write_idx + 1) % self.max_rut_lag
            self._intra_count += 1

    def _step_single_row_with_rut_detector_gpu(
        self,
        row_in: torch.Tensor,
        *,
        in_deflate_window: bool,
        in_commitment_window: bool,
        track_intra_step: bool,
    ) -> torch.Tensor:
        """Zero-sync GPU rut detection + conditional dynamic projection for one token (`[D]`)."""
        assert self.rut_cosine_threshold is not None
        thresh = self.rut_cosine_threshold
        w_pre, valid_pre = self._whiten_unit_gpu(row_in)
        step_hit = torch.zeros((), dtype=torch.bool, device=self.device)

        p_len = int(self.prior_turn_mat.shape[0])
        if p_len > 0:
            dots_prior = (self.prior_turn_mat @ w_pre).clamp(-1.0, 1.0)
            max_prior = dots_prior.amax()
            cand_prior = torch.where(valid_pre, max_prior, self.max_prior_turn_lag_cos_buf)
            self.max_prior_turn_lag_cos_buf = torch.maximum(self.max_prior_turn_lag_cos_buf, cand_prior)
            self.max_lag_cos_buf = torch.maximum(self.max_lag_cos_buf, cand_prior)
            self._has_prior_lag_cos = True
            self._has_any_lag_cos = True

            prior_hit = valid_pre & (max_prior >= thresh)
            step_hit = step_hit | prior_hit
            if self.auto_deflate_on_rut and in_deflate_window:
                best_rev_idx = torch.argmax(dots_prior.flip(0))
                orig_idx = (p_len - 1) - best_rev_idx
                chosen_prior = self.prior_turn_mat.index_select(0, orig_idx.view(1)).squeeze(0)
                cand_col = torch.where(prior_hit, chosen_prior, torch.zeros_like(w_pre))
                self._append_dyn_rut_col_sync_free(cand_col)
                self._rut_armed_buf = self._rut_armed_buf | prior_hit
                self._used_gpu_dynamic_gate = True

        if track_intra_step and self._intra_count > 0:
            valid_hist = min(self._intra_count, self.max_rut_lag)
            ring_slice = self.intra_ring[:valid_hist]
            dots_intra = (ring_slice @ w_pre).clamp(-1.0, 1.0)
            max_intra = dots_intra.amax()
            cand_intra = torch.where(valid_pre, max_intra, self.max_intra_lag_cos_buf)
            self.max_intra_lag_cos_buf = torch.maximum(self.max_intra_lag_cos_buf, cand_intra)
            self.max_lag_cos_buf = torch.maximum(self.max_lag_cos_buf, cand_intra)
            self._has_intra_lag_cos = True
            self._has_any_lag_cos = True

            intra_hit = valid_pre & (max_intra >= thresh)
            step_hit = step_hit | intra_hit
            if self.auto_deflate_on_rut and in_deflate_window:
                best_intra_idx = torch.argmax(dots_intra)
                chosen_intra = ring_slice.index_select(0, best_intra_idx.view(1)).squeeze(0)
                cand_intra_col = torch.where(intra_hit, chosen_intra, torch.zeros_like(w_pre))
                self._append_dyn_rut_col_sync_free(cand_intra_col)
                self._used_gpu_dynamic_gate = True

        self._rut_events_buf = self._rut_events_buf + step_hit.to(torch.long)

        if track_intra_step:
            self.intra_ring[self._ring_write_idx].copy_(w_pre)
            self._ring_write_idx = (self._ring_write_idx + 1) % self.max_rut_lag
            self._intra_count += 1

        row_out = row_in
        w_post = w_pre
        if in_deflate_window and self.gamma > 0.0:
            r_static = int(self.q_eff.shape[1])
            has_dyn = self._ever_attempted_dyn_rut and self._max_dyn_rut_cols > 0
            if r_static > 0 and has_dyn:
                q_total: torch.Tensor | None = torch.cat([self.q_eff, self._dyn_rut_q_buf], dim=1)
            elif r_static > 0:
                q_total = self.q_eff
            elif has_dyn:
                q_total = self._dyn_rut_q_buf
            else:
                q_total = None

            if q_total is not None:
                self._used_gpu_dynamic_gate = True
                deflated_row = self._deflate_subtensor_with_basis_gpu(row_in, q_total)
                has_basis = q_total.abs().amax() > 1e-12
                if self._explicit_armed:
                    do_apply = has_basis
                else:
                    do_apply = self._rut_armed_buf & has_basis
                row_out = torch.where(do_apply, deflated_row, row_in)
                self._steps_applied_buf = self._steps_applied_buf + do_apply.to(torch.long)
                w_defl, _ = self._whiten_unit_gpu(row_out)
                w_post = torch.where(do_apply, w_defl, w_pre)

        if in_commitment_window:
            self.commitment_v_sum = self.commitment_v_sum + w_post
            self._commitment_steps += 1
        self.turn_v_sum = self.turn_v_sum + w_post
        self._turn_steps += 1
        return row_out

    def pin_prompt_subspace_if_unset(self, h_prompt: torch.Tensor) -> torch.Tensor:
        """Anchor `V_pin` (`top r <= pin_subspace_rank` SVD columns of Turn-0 prompt tokens) once per slot."""
        if self.pin_subspace_rank <= 0 or int(self.pin_q.shape[1]) > 0:
            return self.pin_q
        rows = h_prompt.reshape(-1, self.d_model)
        if int(rows.shape[0]) < 2:
            return self.pin_q
        self.pin_q = extract_whitened_pin_subspace(
            rows,
            mu_bg=self.mu_bg,
            outlier_keep_mask=self.outlier_keep_mask,
            sigma_inv_sqrt=self.sigma_inv_sqrt,
            sigma_inv_is_identity=self.sigma_inv_is_identity,
            max_rank=self.pin_subspace_rank,
        )
        if int(self.pin_q.shape[1]) > 0 and int(self.q_eff.shape[1]) > 0:
            q_proj = project_columns_orthogonal_to_pin(
                self.q_eff, self.pin_q, keep_mask=self.outlier_keep_mask
            )
            self.q_eff = _orthonormalize_q_columns_sync_free(
                q_proj, outlier_keep_mask=self.outlier_keep_mask, eps=1e-10
            )
        return self.pin_q

    def observe_passive_turn_vector(
        self,
        h: torch.Tensor,
        *,
        track_intra_step: bool = True,
    ) -> None:
        """Observe `Visit-41` `resid_post` passively on GPU (pinning `V_pin` on Turn-0 prompt prefill)."""
        flat = h.reshape(-1, self.d_model)
        if int(flat.shape[0]) >= 2:
            self.pin_prompt_subspace_if_unset(flat)
        last_row = flat[-1]
        self._record_whitened_step_gpu(
            last_row,
            in_commitment_window=False,
            track_intra_step=track_intra_step,
        )

    def step_visit(
        self,
        visit_idx: int,
        h: torch.Tensor,
        *,
        active_thinking: bool = True,
        track_intra_step: bool = True,
    ) -> torch.Tensor:
        """Deflate `Visit-41` `resid_post` during `0..max_tokens` and harvest `0..stem_tokens` on GPU (`0` syncs)."""
        if visit_idx != self.target_visit:
            return h
        if h.ndim not in (1, 2, 3):
            raise ValueError(f"Expected 1D, 2D, or 3D activation tensor at Visit-41, got {tuple(h.shape)}")
        if not active_thinking:
            self.observe_passive_turn_vector(h, track_intra_step=track_intra_step)
            return h

        seq_len = 1 if h.ndim == 1 else int(h.shape[-2])

        if self.rut_cosine_threshold is not None:
            if seq_len == 1:
                in_deflate = self._active_thinking_steps < self.max_tokens
                in_stem = self._active_thinking_steps < self.stem_tokens
                row_in = h.reshape(-1, self.d_model)[-1]
                row_out = self._step_single_row_with_rut_detector_gpu(
                    row_in,
                    in_deflate_window=in_deflate,
                    in_commitment_window=in_stem,
                    track_intra_step=track_intra_step,
                )
                self._active_thinking_steps += 1
                if row_out is row_in:
                    return h
                return row_out.reshape_as(h)

            h_work = h.clone()
            rows_view = h_work.reshape(-1, seq_len, self.d_model)
            for s_i in range(seq_len):
                in_deflate = self._active_thinking_steps < self.max_tokens
                in_stem = self._active_thinking_steps < self.stem_tokens
                upd = self._step_single_row_with_rut_detector_gpu(
                    rows_view[-1, s_i],
                    in_deflate_window=in_deflate,
                    in_commitment_window=in_stem,
                    track_intra_step=track_intra_step,
                )
                rows_view[-1, s_i] = upd
                self._active_thinking_steps += 1
            return h_work

        rem_deflate = max(0, self.max_tokens - self._active_thinking_steps)
        take_deflate = min(seq_len, rem_deflate) if self._explicit_armed else 0

        if take_deflate > 0 and self.gamma > 0.0 and int(self.q_eff.shape[1]) > 0:
            if take_deflate == seq_len:
                h_out = self._deflate_subtensor_gpu(h)
            else:
                h_out = h.clone()
                h_out[..., :take_deflate, :] = self._deflate_subtensor_gpu(h[..., :take_deflate, :])
            self._steps_applied_fast += take_deflate
            self._steps_applied_buf.add_(take_deflate)
        else:
            h_out = h

        if seq_len == 1:
            in_stem = self._active_thinking_steps < self.stem_tokens
            last_row = h_out.reshape(-1, self.d_model)[-1]
            self._record_whitened_step_gpu(
                last_row,
                in_commitment_window=in_stem,
                track_intra_step=track_intra_step,
            )
            self._active_thinking_steps += 1
        else:
            rows_2d = h_out.reshape(-1, seq_len, self.d_model)[-1]
            for s_i in range(seq_len):
                in_stem = self._active_thinking_steps < self.stem_tokens
                self._record_whitened_step_gpu(
                    rows_2d[s_i],
                    in_commitment_window=in_stem,
                    track_intra_step=track_intra_step,
                )
                self._active_thinking_steps += 1

        return h_out

    def visit41_hook(self, resid_post: torch.Tensor, visit_idx: int) -> torch.Tensor:
        """Direct `visit41_resid_post_hook` callback for `run_48_visit_pass`."""
        return self.step_visit(visit_idx, resid_post, active_thinking=True, track_intra_step=True)

    def harvest_commitment_unit_vector(self) -> torch.Tensor:
        """Return unit `[D]` `fp64` commitment vector inside `V_pin^perp` from `commitment_v_sum` (`0` syncs)."""
        if self._commitment_steps <= 0:
            return torch.zeros_like(self.commitment_v_sum)
        avg = self.commitment_v_sum / float(self._commitment_steps)
        if int(self.pin_q.shape[1]) > 0:
            avg = project_columns_orthogonal_to_pin(
                avg, self.pin_q, keep_mask=self.outlier_keep_mask
            )
        norm = torch.linalg.vector_norm(avg)
        return torch.where(
            torch.isfinite(norm) & (norm > 1e-12),
            avg / norm.clamp_min(1e-12),
            torch.zeros_like(avg),
        ).contiguous()

    @property
    def rut_events(self) -> int:
        return int(self._rut_events_buf.detach().cpu().item())

    def read_turn_summary_cpu(self) -> DeflationTurnSummary:
        """Perform one end-of-turn `.cpu()` transfer summarizing `v41_whitened_max_lag4_cos` and turn vectors."""
        scalar_stack = torch.stack(
            [
                self.max_lag_cos_buf,
                self.max_prior_turn_lag_cos_buf,
                self.max_intra_lag_cos_buf,
                self._steps_applied_buf.to(torch.float64),
                self._rut_events_buf.to(torch.float64),
            ]
        ).detach().cpu()
        raw_any = float(scalar_stack[0].item())
        raw_prior = float(scalar_stack[1].item())
        raw_intra = float(scalar_stack[2].item())
        applied_cnt = int(round(float(scalar_stack[3].item())))
        rut_cnt = int(round(float(scalar_stack[4].item())))

        v41_max_cos = raw_any if (self._has_any_lag_cos and raw_any > -1.5) else None
        prior_max_cos = raw_prior if (self._has_prior_lag_cos and raw_prior > -1.5) else None
        intra_max_cos = raw_intra if (self._has_intra_lag_cos and raw_intra > -1.5) else None

        commit_cpu: torch.Tensor | None = None
        if self._commitment_steps > 0:
            c_dev = self.harvest_commitment_unit_vector()
            c_host = c_dev.detach().to(device="cpu", dtype=torch.float64).contiguous()
            if float(torch.linalg.vector_norm(c_host).item()) > 1e-12:
                commit_cpu = c_host

        turn_cpu: torch.Tensor | None = None
        if self._turn_steps > 0:
            t_avg_host = (self.turn_v_sum / float(self._turn_steps)).detach().to(device="cpu", dtype=torch.float64)
            t_norm = float(torch.linalg.vector_norm(t_avg_host).item())
            if math.isfinite(t_norm) and t_norm > 1e-12:
                turn_cpu = (t_avg_host / t_norm).contiguous()

        return DeflationTurnSummary(
            v41_whitened_max_lag4_cos=v41_max_cos,
            prior_turn_max_lag4_cos=prior_max_cos,
            intra_turn_max_lag4_cos=intra_max_cos,
            commitment_vector_cpu=commit_cpu,
            turn_vector_cpu=turn_cpu,
            steps_applied=applied_cnt if self._used_gpu_dynamic_gate else self._steps_applied_fast,
            commitment_steps=self._commitment_steps,
            turn_steps=self._turn_steps,
            rut_events=rut_cnt,
        )


__all__ = [
    "DEFAULT_DEFLATOR_STEM_TOKENS",
    "DeflationTurnSummary",
    "GpuVisit41DeflationStepper",
    "VISIT_41_IDX",
    "append_cgs2_orthonormal_column",
    "save_deflation_basis_safetensors",
]
