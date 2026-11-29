"""Station S1 (`@scaffold`): Measured multi-layer Jacobian transport & laminar `B_dark` carrier selection.

Replaces the `R_dst + dh_aux` identity-skip approximation (`router.py:166`) by measuring actual
multi-layer transport across intervening `Gated-DeltaNet`, `Full-GQA`, `RMSNorm`, and `SwiGLU` blocks
on live prefix sequences and selecting orthonormal `B_dark` carriers in `ker(v_forb_basis)` with
maximal singular transmission gain to `dst_layer`.
"""
from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn

from .types import TransportBasisReceipt


@torch.no_grad()
def fit_laminar_transport_basis(
    model: nn.Module,
    src_layer: int,
    dst_layer: int,
    probe_sequences: Sequence[Sequence[int]],
    v_forb_basis: torch.Tensor,
    *,
    num_carriers: int,
    probe_subspace_rank: int = 48,
    fd_eps: float = 0.05,
) -> TransportBasisReceipt:
    """Measure `src_layer -> dst_layer` transport at final sequence positions and extract `B_dark`.

    Contract:
      1. Validate `0 <= src_layer < dst_layer < len(layers)`, `num_carriers >= 1`, `fd_eps > 0`,
         and non-empty `probe_sequences` (each non-empty).
      2. Construct an orthonormal candidate probe basis `Q_cand` (`[d, r]`, `r = min(probe_subspace_rank, null_dim)`)
         strictly orthogonal to `v_forb_basis` (`[K, d]`, if non-empty; raise `ValueError` if nullity < `num_carriers`).
      3. Run clean and perturbed forward passes (injecting `+fd_eps * ||R_{src+1}||_2 * Q_cand[:, j]` or
         central finite differences `(f(+eps * q_j) - f(-eps * q_j)) / (2 * eps)` at `layers[src_layer].mlp` output
         on the final token of each sequence in `probe_sequences`, restoring hooks cleanly in `finally:`)
         and measure the mean residual response matrix `J_cand` (`[d, r]`) at the input of `layers[dst_layer].post_attention_layernorm`
         (i.e., `R_dst` immediately prior to `layers[dst_layer].mlp`).
      4. Compute SVD of `J_cand` in `float64` to extract the top `num_carriers` right singular directions
         `b_dark = Q_cand @ V[:, :num_carriers]` (`[d, C]`, re-orthonormalized in `ker(v_forb_basis)`) and
         their exact transported image `transported_b_dark = J_cand @ V[:, :num_carriers]` (`[d, C]`).
    """
    raise NotImplementedError("Station S1: implement fit_laminar_transport_basis")


@torch.no_grad()
def propagate_aux_entries_with_transport(
    R_dst: torch.Tensor,
    X_src: torch.Tensor,
    aux_entries: Sequence[dict[str, Any]],
    transport: TransportBasisReceipt,
    gamma_dst: torch.Tensor,
    *,
    rms_norm_eps: float = 1e-6,
) -> torch.Tensor:
    """Propagate `aux_entries` writes `dh_src(X_src)` to `dst_layer` post-norm activations `X_dst_eff`.

    Contract:
      - Evaluates `dh_src = sum_e (silu(X_src @ wg_e.T) * (X_src @ wu_e.T)) @ wd_e.T` (`[N, d]`).
      - Decomposes `dh_src` into the measured carrier span `B = transport.b_dark` (`dh_in_span = (dh_src @ B) @ transport.transported_b_dark.T`)
        plus any residual orthogonal component (`dh_perp = dh_src - (dh_src @ B) @ B.T`, preserved cleanly so
        off-carrier entries such as habit eyelids do not silently vanish).
      - Applies `dst_layer` RMSNorm `(h_post / sqrt(mean(h_post^2) + rms_norm_eps)) * gamma_dst` to
        `h_post = R_dst.float() + dh_in_span + dh_perp` and returns `[N, d]` (`float32`).
    """
    raise NotImplementedError("Station S1: implement propagate_aux_entries_with_transport")
