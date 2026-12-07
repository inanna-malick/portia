"""Automated `2D (Layer x Span)` diagonal scanner and cross-scale coaxial lift.

  1. `scan_2d_layer_span_sensors`: diagonal `(Layer x Span)` ridge-shrunk SNR `R(l, span)` from
     leave-one-out (jackknife) cell noise, wired to `wire_friction.washout` frozen-RMS DLA margins
     and the overwriting `Full-GQA` parrot-head ranking over `0..num_q_heads`.
  2. `recommend_synapse_transport`: couples horizontal SNR decay, cardinality (`O(1)` vs
     `1-of-N`) and `wire_friction.cache_thrash` Householder `rho_thrash` into
     `VerticalResidual | BallastLatch | AssociativeNoPE16` + parrot cloaks + `write_while_hot`.
  3. `extract_cross_scale_coaxial_diff`: `scopes.dark_atlas_scope.fit_platos_key_stiefel_map` +
     `project_into_omega_dark` align donor->recipient prefixes and lift the missing rank-`r`
     bridge into `ker(recipient_w_u_top)`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .scopes.dark_atlas_scope import (
    PlatosKeyMap,
    fit_platos_key_stiefel_map,
    project_into_omega_dark,
)
from .wire_friction import (
    DEFAULT_THRASH_RATIO_WARN,
    DecisionWashoutRecord,
    classify_layerwise_margin_curve,
)
from .wire_friction.cache_thrash import compute_span_deltanet_thrash_from_projections

TRANSPORT_MODES: Tuple[str, ...] = ("VerticalResidual", "BallastLatch", "AssociativeNoPE16")
DEFAULT_RIDGE: float = 1.0
DEFAULT_DECAY_SLOW_MAX: float = 0.05   # `e`-folds of horizontal SNR lost per span
DEFAULT_THRASH_LOW: float = 1.5        # below this `rho_thrash` a latch survives erasure
DEFAULT_CARDINALITY_ASSOC: int = 8     # `1-of-N` this wide needs content addressing
DEFAULT_ASSOC_SLOTS: int = 16

def _floats(t: torch.Tensor) -> List[Any]:
    return t.detach().to(dtype=torch.float64).tolist()


@torch.no_grad()
def frozen_rms_dla_margins(
    raw_layer_outputs: Sequence[torch.Tensor],
    w_u: torch.Tensor,
    gamma_final: torch.Tensor,
    *,
    target_tok_id: int,
    foil_tok_id: int,
    cursor_tok_idx: int = -1,
    eps_final: float = 1e-6,
) -> List[float]:
    """Layerwise DLA margins `m(1..L)` under the frozen final-layer RMS scale of the washout
    evaluator (no `1/RMS(h_l)` magnification)."""
    if not raw_layer_outputs:
        return []
    device = w_u.device
    t = int(cursor_tok_idx)
    h_final = raw_layer_outputs[-1][0, t].float().to(device)
    rms_final = float(torch.sqrt(torch.mean(h_final * h_final) + float(eps_final)).item())
    u_dla = (
        (w_u[int(target_tok_id)] - w_u[int(foil_tok_id)]).float().to(device)
        * gamma_final.float().to(device)
    ) / max(rms_final, 1e-6)
    return [float(torch.dot(h_seq[0, t].float().to(device), u_dla).item()) for h_seq in raw_layer_outputs]

def _parrot_head_ranking(
    head_dla: torch.Tensor, num_q_heads: Optional[int], *, min_layer: int = 0
) -> List[Dict[str, Any]]:
    """Rank overwriting (`head_dla < 0`) `Full-GQA` parrot heads across `0..num_q_heads`,
    most-negative first, so the echo that erases a sensor write is named first."""
    if head_dla.ndim != 2:
        raise ValueError(f"head_dla must be 2D [layers, heads], got {tuple(head_dla.shape)}")
    n_layers, n_heads = int(head_dla.shape[0]), int(head_dla.shape[1])
    head_cap = n_heads if num_q_heads is None else min(int(num_q_heads), n_heads)
    rows: List[Dict[str, Any]] = []
    for layer in range(max(0, int(min_layer)), n_layers):
        for head in range(head_cap):
            dla = float(head_dla[layer, head])
            if dla >= 0.0:
                continue
            rows.append({"head_label": f"L{layer:02d}.H{head:02d}", "layer": layer,
                         "head_idx": head, "head_dla": dla})
    rows.sort(key=lambda row: (row["head_dla"], row["layer"], row["head_idx"]))
    for parrot_rank, row in enumerate(rows, start=1):
        row["parrot_rank"] = parrot_rank
    return rows


@dataclass(frozen=True)
class DiagonalScanResult:
    """Diagonal `(Layer x Span)` SNR scan plus the washout record it was read against."""

    snr: torch.Tensor
    shrunk_means: torch.Tensor
    loo_noise: torch.Tensor
    span_snr: torch.Tensor
    sensor_layer: int
    sensor_span: int
    parrot_head_ranking: List[Dict[str, Any]] = field(default_factory=list)
    washout: Optional[DecisionWashoutRecord] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "snr": _floats(self.snr), "shrunk_means": _floats(self.shrunk_means),
            "loo_noise": _floats(self.loo_noise), "span_snr": _floats(self.span_snr),
            "sensor_layer": int(self.sensor_layer), "sensor_span": int(self.sensor_span),
            "parrot_head_ranking": [dict(row) for row in self.parrot_head_ranking],
            "washout": None if self.washout is None else self.washout.to_dict(),
        }


@torch.no_grad()
def scan_2d_layer_span_sensors(
    samples: torch.Tensor,
    *,
    ridge: float = DEFAULT_RIDGE,
    layer_margins: Optional[Sequence[float]] = None,
    head_dla: Optional[torch.Tensor] = None,
    num_q_heads: Optional[int] = None,
    affordance_floor: Optional[float] = None,
    drop_threshold: Optional[float] = None,
    cursor_id: str = "cursor",
    span_id: str = "diagonal",
    cursor_tok_idx: int = 0,
    target_token: str = "target",
    foil_token: str = "foil",
    target_tok_id: int = 0,
    foil_tok_id: int = 1,
    eps: float = 1e-6,
) -> DiagonalScanResult:
    """Read the diagonal `(Layer x Span)` scan of a `[n_layers, n_spans, n_repeats]` tensor.

    Per cell `(l, s)` with `n` repeats: the jackknife noise `loo_noise = (n/(n-1)) sqrt(var_biased)`
    equals `sqrt(mean_i (x_i - m_(-i))^2)`; the cell mean shrinks toward the additive
    `layer_mean + span_mean - grand_mean` model as `(n m + ridge*additive)/(n + ridge)`; and
    `R(l, span) = |shrunk| / (loo_noise + eps)`.
    """
    if samples.ndim != 3:
        raise ValueError(f"samples must be [n_layers, n_spans, n_repeats], got {tuple(samples.shape)}")
    n_repeats = int(samples.shape[-1])
    if n_repeats < 2:
        raise ValueError(f"leave-one-out SNR needs >= 2 repeats per cell, got {n_repeats}")
    if float(ridge) < 0.0:
        raise ValueError(f"ridge must be non-negative, got {ridge}")

    x = samples.detach().to(dtype=torch.float64)
    means = x.mean(dim=-1)
    var_biased = x.var(dim=-1, unbiased=False)
    loo_noise = ((n_repeats / (n_repeats - 1)) ** 2 * var_biased).clamp_min(0.0).sqrt()
    if float(ridge) > 0.0:
        additive = means.mean(dim=1, keepdim=True) + means.mean(dim=0, keepdim=True) - means.mean()
        shrunk = (n_repeats * means + float(ridge) * additive) / (n_repeats + float(ridge))
    else:
        shrunk = means.clone()
    snr = shrunk.abs() / (loo_noise + float(eps))

    n_spans = int(snr.shape[1])
    flat = int(snr.argmax().item())
    ranking = [] if head_dla is None else _parrot_head_ranking(head_dla, num_q_heads)
    washout = None
    if layer_margins is not None:
        washout = classify_layerwise_margin_curve(
            cursor_id=cursor_id, span_id=span_id, cursor_tok_idx=cursor_tok_idx,
            target_token=target_token, target_tok_id=target_tok_id,
            foil_token=foil_token, foil_tok_id=foil_tok_id, layer_margins=layer_margins,
            late_gqa_head_candidates=ranking,
            affordance_floor=affordance_floor, drop_threshold=drop_threshold,
        )
    return DiagonalScanResult(
        snr=snr, shrunk_means=shrunk, loo_noise=loo_noise, span_snr=snr.mean(dim=0),
        sensor_layer=flat // n_spans, sensor_span=flat % n_spans,
        parrot_head_ranking=ranking, washout=washout,
    )

def _decay_fit(span_snr: Sequence[float], eps: float) -> Tuple[float, float, float]:
    """Least-squares slope of `log SNR` over span index: `(decay_rate, peak, end)`."""
    values = [max(float(v), float(eps)) for v in span_snr]
    logs = [math.log(v) for v in values]
    n = len(logs)
    x_mean, y_mean = (n - 1) / 2.0, sum(logs) / n
    num = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(logs))
    den = sum((i - x_mean) ** 2 for i in range(n))
    slope = num / den if den > 0.0 else 0.0
    return -slope, max(values), values[-1]

def _householder_rho(
    k_f: torch.Tensor, v_f: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor,
    spans: Sequence[Tuple[str, int, int]],
) -> float:
    """Mean `rho_thrash` over spans from the `Gated-DeltaNet` Householder recurrence."""
    per_span = compute_span_deltanet_thrash_from_projections(k_f, v_f, alpha, beta, spans)
    rhos = [float(row["thrash_ratio"]) for sid, row in per_span.items() if sid != "_token_erasure_norm"]
    if not rhos:
        raise ValueError("no span yielded a Householder self-erasure ratio")
    return float(sum(rhos) / len(rhos))


@dataclass(frozen=True)
class SynapseTransportPlan:
    """`Synapse(Sensor ??[Transport]??> Effector)` recommendation for one sensor span."""

    mode: str
    cardinality_regime: str
    span_snr: List[float]
    decay_rate: float
    decay_half_life_spans: float
    rho_thrash: float
    parrot_heads_to_cloak: List[str]
    write_while_hot_threshold: float
    assoc_slots: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode, "cardinality_regime": self.cardinality_regime,
            "span_snr": [float(v) for v in self.span_snr],
            "decay_rate": float(self.decay_rate),
            "decay_half_life_spans": float(self.decay_half_life_spans),
            "rho_thrash": float(self.rho_thrash),
            "parrot_heads_to_cloak": list(self.parrot_heads_to_cloak),
            "write_while_hot_threshold": float(self.write_while_hot_threshold),
            "assoc_slots": int(self.assoc_slots),
        }


@torch.no_grad()
def recommend_synapse_transport(
    span_snr: Sequence[float],
    *,
    cardinality: int,
    rho_thrash: Optional[float] = None,
    k_f: Optional[torch.Tensor] = None,
    v_f: Optional[torch.Tensor] = None,
    alpha: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
    spans: Optional[Sequence[Tuple[str, int, int]]] = None,
    parrot_head_ranking: Optional[Sequence[Dict[str, Any]]] = None,
    max_cloaks: int = 3,
    decay_slow_max: float = DEFAULT_DECAY_SLOW_MAX,
    thrash_low: float = DEFAULT_THRASH_LOW,
    thrash_high: float = DEFAULT_THRASH_RATIO_WARN,
    assoc_slots: int = DEFAULT_ASSOC_SLOTS,
    eps: float = 1e-6,
) -> SynapseTransportPlan:
    """Recommend the transport for a sensor span from horizontal SNR decay, cardinality, `rho_thrash`.

    * `VerticalResidual` -- slow decay (`decay_rate <= decay_slow_max`) and low erasure: the fact
      already survives down the residual stream, so route it vertically and cloak nothing.
    * `BallastLatch` -- one `O(1)` carrier that decays fast yet keeps `rho_thrash < thrash_low`:
      latch a single ballast copy at the sensor span.
    * `AssociativeNoPE16` -- `1-of-N` bindings or erasure at/above `thrash_low`: a `16`-slot `NoPE`
      associative binding with the overwriting parrot heads cloaked.

    `write_while_hot_threshold = SNR_peak * rho_thrash / (1 + rho_thrash)` is the residual SNR at
    which a fresh write still outruns the measured Householder self-erasure.
    """
    values = [float(v) for v in span_snr]
    if len(values) < 2:
        raise ValueError(f"span_snr needs >= 2 spans to measure horizontal decay, got {len(values)}")
    if int(cardinality) < 1:
        raise ValueError(f"cardinality must be >= 1, got {cardinality}")
    if rho_thrash is None:
        if any(t is None for t in (k_f, v_f, alpha, beta, spans)):
            raise ValueError("pass rho_thrash or the DeltaNet projections (k_f, v_f, alpha, beta, spans)")
        rho = _householder_rho(k_f, v_f, alpha, beta, spans)
    else:
        rho = float(rho_thrash)
    if rho < 0.0:
        raise ValueError(f"rho_thrash must be non-negative, got {rho}")

    decay_rate, snr_peak, _ = _decay_fit(values, eps)
    half_life = math.log(2.0) / decay_rate if decay_rate > eps else math.inf
    cardinality_regime = "O(1)" if int(cardinality) <= 1 else "1-of-N"
    if decay_rate <= float(decay_slow_max) and rho < float(thrash_high):
        mode = "VerticalResidual"
    elif cardinality_regime == "O(1)" and rho < float(thrash_low):
        mode = "BallastLatch"
    else:
        mode = "AssociativeNoPE16"

    cloaked: List[str] = []
    if mode != "VerticalResidual" and parrot_head_ranking:
        overwriting = [row for row in parrot_head_ranking if float(row.get("head_dla", 0.0)) < 0.0]
        overwriting.sort(key=lambda row: float(row["head_dla"]))
        cloaked = [str(row["head_label"]) for row in overwriting[: max(0, int(max_cloaks))]]

    return SynapseTransportPlan(
        mode=mode, cardinality_regime=cardinality_regime, span_snr=values,
        decay_rate=float(decay_rate), decay_half_life_spans=float(half_life), rho_thrash=rho,
        parrot_heads_to_cloak=cloaked,
        write_while_hot_threshold=float(snr_peak * rho / (1.0 + rho)),
        assoc_slots=int(assoc_slots) if mode == "AssociativeNoPE16" else 0,
    )


@dataclass(frozen=True)
class CrossScaleCoaxialDiff:
    """Donor->recipient alignment plus the rank-`r` bridge lifted into `ker(recipient_w_u_top)`."""

    platos: PlatosKeyMap
    aligned: torch.Tensor                # [T, d_recip]
    residual: torch.Tensor               # [T, d_recip]
    bridge_basis: torch.Tensor           # [rank, d_recip] residual right singular frame
    dark_bridge_basis: torch.Tensor      # [r_eff, d_recip] orthonormal, inside ker(W_U_top)
    bridge_coords: torch.Tensor          # [r_eff] dark coords of the missing bridge
    singular_values: torch.Tensor        # [rank]
    prefix_len: int
    bridge_index: int
    explained_var_frac: float
    alignment_residual_frac: float
    dark_energy_frac: float
    visible_energy_frac: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "aligned": _floats(self.aligned), "residual": _floats(self.residual),
            "bridge_basis": _floats(self.bridge_basis),
            "dark_bridge_basis": _floats(self.dark_bridge_basis),
            "bridge_coords": _floats(self.bridge_coords),
            "singular_values": _floats(self.singular_values),
            "prefix_len": int(self.prefix_len), "bridge_index": int(self.bridge_index),
            "explained_var_frac": float(self.explained_var_frac),
            "alignment_residual_frac": float(self.alignment_residual_frac),
            "dark_energy_frac": float(self.dark_energy_frac),
            "visible_energy_frac": float(self.visible_energy_frac),
            "rank_effective": int(self.dark_bridge_basis.shape[0]),
            "s_quotient": float(self.platos.s_quotient),
            "rho_procrustes": float(self.platos.rho_procrustes),
            "ker_variance_lost_frac": float(self.platos.ker_variance_lost_frac),
        }


@torch.no_grad()
def extract_cross_scale_coaxial_diff(
    donor_hidden: torch.Tensor,
    recip_hidden: torch.Tensor,
    recip_wu: torch.Tensor,
    *,
    rank: int = 8,
    prefix_len: Optional[int] = None,
    top_k: int = 96,
    final_norm_weight: Optional[torch.Tensor] = None,
    bridge_index: int = -1,
    eps: float = 1e-12,
) -> CrossScaleCoaxialDiff:
    """Fit the `Plato's Key` Stiefel map on the shared prefix, then lift the missing rank-`r`
    bridge into the recipient's `Omega_dark`.

    `donor_hidden`/`recip_hidden` are `[T, d]` trajectories over identical prefixes; the map is fit
    on the first `prefix_len` rows (`T` by default). Prefix residuals `aligned - recip` give the
    bridge frame by thin SVD, quotiented by `project_into_omega_dark` and re-orthonormalized, so
    the lifted bridge is blind to the top `top_k` recipient unembedding rows.
    """
    for name, tensor in (("donor_hidden", donor_hidden), ("recip_hidden", recip_hidden)):
        if tensor.ndim != 2:
            raise ValueError(f"{name} must be 2D [T, d], got {tuple(tensor.shape)}")
    total = int(donor_hidden.shape[0])
    if total != int(recip_hidden.shape[0]):
        raise ValueError(
            f"trajectory length mismatch: {total} donor vs {int(recip_hidden.shape[0])} recipient"
        )
    n_prefix = total if prefix_len is None else int(prefix_len)
    if not 2 <= n_prefix <= total:
        raise ValueError(f"prefix_len must lie in [2, {total}], got {n_prefix}")
    if int(rank) < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")

    work_dev = donor_hidden.device
    platos = fit_platos_key_stiefel_map(
        donor_hidden[:n_prefix], recip_hidden[:n_prefix].to(device=work_dev)
    )
    aligned = platos.transform(donor_hidden).to(device=work_dev, dtype=torch.float64)
    recip64 = recip_hidden.to(device=work_dev, dtype=torch.float64)
    wu_dev = recip_wu.to(device=work_dev)
    fn_dev = None if final_norm_weight is None else final_norm_weight.to(device=work_dev)
    residual = aligned - recip64

    _, s_vals, vh_mat = torch.linalg.svd(residual[:n_prefix], full_matrices=False)
    r_eff = min(int(rank), int(vh_mat.shape[0]))
    bridge_basis = vh_mat[:r_eff, :].contiguous()
    singular_values = s_vals[:r_eff].contiguous()

    dark_raw = project_into_omega_dark(
        bridge_basis, wu_dev, top_k=top_k, final_norm_weight=fn_dev
    ).to(dtype=torch.float64)
    keep = torch.linalg.norm(dark_raw, dim=-1) > 1e-9
    if bool(keep.any().item()):
        q_mat, _ = torch.linalg.qr(dark_raw[keep].T.contiguous())
        dark_basis = q_mat.T.contiguous()
    else:
        dark_basis = dark_raw.new_zeros((0, dark_raw.shape[-1]))

    bridge_dark = project_into_omega_dark(
        residual[int(bridge_index)], wu_dev, top_k=top_k, final_norm_weight=fn_dev
    ).to(dtype=torch.float64)
    coords = (dark_basis @ bridge_dark) if int(dark_basis.shape[0]) else bridge_dark.new_zeros(0)

    dark_frac = float(torch.sum(dark_basis * dark_basis).item()) / max(
        float(torch.sum(bridge_basis * bridge_basis).item()), float(eps)
    )
    # The bridge lives in `Omega_dark`, so the rank-`r` frame is scored against the prefix
    # residual energy that survives the `W_U_top` quotient -- not the total residual, whose
    # `visible` (`V_top`) component no dark frame can ever span.
    dark_residual = project_into_omega_dark(
        residual[:n_prefix], wu_dev, top_k=top_k, final_norm_weight=fn_dev
    ).to(dtype=torch.float64)
    dark_s_vals = torch.linalg.svd(dark_residual, full_matrices=False)[1][:r_eff]
    explained = float(torch.sum(dark_s_vals * dark_s_vals).item()) / max(
        float(torch.sum(dark_residual * dark_residual).item()), float(eps)
    )
    centered = recip64[:n_prefix] - recip64[:n_prefix].mean(dim=0)
    alignment_frac = float(torch.linalg.norm(residual[:n_prefix], ord="fro").item()) / max(
        float(torch.linalg.norm(centered, ord="fro").item()), float(eps)
    )

    return CrossScaleCoaxialDiff(
        platos=platos, aligned=aligned, residual=residual, bridge_basis=bridge_basis,
        dark_bridge_basis=dark_basis, bridge_coords=coords, singular_values=singular_values,
        prefix_len=n_prefix,
        bridge_index=int(bridge_index) if int(bridge_index) >= 0 else total + int(bridge_index),
        explained_var_frac=float(explained), alignment_residual_frac=float(alignment_frac),
        dark_energy_frac=float(min(max(dark_frac, 0.0), 1.0)),
        visible_energy_frac=float(1.0 - min(max(dark_frac, 0.0), 1.0)),
    )
