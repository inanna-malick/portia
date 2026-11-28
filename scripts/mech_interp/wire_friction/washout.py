"""Detector 3: Mid-Layer `d'` Washout vs. Missing-Wire-Affordance Classifier (`m(l)` over `l = 1..L`)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .. import wire_friction as _pkg


@dataclass
class DecisionWashoutRecord:
    cursor_id: str
    span_id: str
    cursor_tok_idx: int
    target_token: str
    target_tok_id: int
    foil_token: str
    foil_tok_id: int
    layer_margins: List[float]
    peak_layer: int
    peak_mid_layer: int
    peak_margin: float
    peak_mid_margin: float
    final_margin: float
    washout_drop: float
    classification: str
    overwriting_gqa_heads: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _locate_span_for_token(spans: Sequence[Any], tok_idx: int) -> str:
    for sp in spans:
        if int(sp.tok_lo) <= int(tok_idx) < int(sp.tok_hi):
            return str(sp.span_id)
    return "prefix"


def classify_layerwise_margin_curve(
    *,
    cursor_id: str,
    span_id: str,
    cursor_tok_idx: int,
    target_token: str,
    target_tok_id: int,
    foil_token: str,
    foil_tok_id: int,
    layer_margins: Sequence[float],
    late_gqa_head_candidates: Optional[Sequence[Dict[str, Any]]] = None,
    affordance_floor: Optional[float] = None,
    drop_threshold: Optional[float] = None,
) -> DecisionWashoutRecord:
    """Classify a layerwise logit-lens / DLA margin curve `m(1..L)`:
      - `MISSING_WIRE_AFFORDANCE`: `max_l m(l) < tau_afford` (`W_0` never had the needed fact).
      - `LATE_CLUTTER_WASHOUT`:    `max_{l_mid < L} m(l_mid) - m(L) > tau_drop`, naming the Top-3
                                   late overwriting `Full-GQA` heads and their upstream spans/tokens.
      - `CLEAN_RESOLUTION`:        otherwise.
    """
    tau_afford = float(
        _pkg.DEFAULT_WASHOUT_AFFORDANCE_FLOOR if affordance_floor is None else affordance_floor
    )
    tau_drop = float(
        _pkg.DEFAULT_WASHOUT_DROP_WARN if drop_threshold is None else drop_threshold
    )
    margins = [float(x) for x in layer_margins]
    if not margins:
        return DecisionWashoutRecord(
            cursor_id=cursor_id,
            span_id=span_id,
            cursor_tok_idx=int(cursor_tok_idx),
            target_token=target_token,
            target_tok_id=int(target_tok_id),
            foil_token=foil_token,
            foil_tok_id=int(foil_tok_id),
            layer_margins=[],
            peak_layer=1,
            peak_mid_layer=1,
            peak_margin=0.0,
            peak_mid_margin=0.0,
            final_margin=0.0,
            washout_drop=0.0,
            classification="CLEAN_RESOLUTION",
            overwriting_gqa_heads=[],
        )

    n_layers = len(margins)
    peak_idx_0 = max(range(n_layers), key=lambda i: margins[i])
    peak_margin = margins[peak_idx_0]

    mid_end = max(1, n_layers - 1)
    peak_mid_idx_0 = max(range(mid_end), key=lambda i: margins[i])
    peak_mid_margin = margins[peak_mid_idx_0]
    final_margin = margins[-1]
    washout_drop = float(peak_mid_margin - final_margin)

    overwriting: List[Dict[str, Any]] = []
    if peak_margin < tau_afford:
        classification = "MISSING_WIRE_AFFORDANCE"
    elif n_layers >= 2 and washout_drop > tau_drop and final_margin < 3.0:
        classification = "LATE_CLUTTER_WASHOUT"
        if late_gqa_head_candidates:
            eligible = [
                h for h in late_gqa_head_candidates
                if int(h.get("layer", -1)) > peak_mid_idx_0 and float(h.get("head_dla", 0.0)) < 0.0
            ]
            if not eligible:
                eligible = [h for h in late_gqa_head_candidates if float(h.get("head_dla", 0.0)) < 0.0]
            eligible.sort(key=lambda h: float(h.get("head_dla", 0.0)))
            overwriting = eligible[:3]
    else:
        classification = "CLEAN_RESOLUTION"

    return DecisionWashoutRecord(
        cursor_id=cursor_id,
        span_id=span_id,
        cursor_tok_idx=int(cursor_tok_idx),
        target_token=target_token,
        target_tok_id=int(target_tok_id),
        foil_token=foil_token,
        foil_tok_id=int(foil_tok_id),
        layer_margins=margins,
        peak_layer=int(peak_idx_0 + 1),
        peak_mid_layer=int(peak_mid_idx_0 + 1),
        peak_margin=float(peak_margin),
        peak_mid_margin=float(peak_mid_margin),
        final_margin=float(final_margin),
        washout_drop=washout_drop,
        classification=classification,
        overwriting_gqa_heads=overwriting,
    )


@torch.no_grad()
def evaluate_decision_cursor_washout(
    *,
    cursor_id: str,
    span_id: str,
    cursor_tok_idx: int,
    target_tok_id: int,
    foil_tok_id: int,
    target_token: str,
    foil_token: str,
    raw_layer_outputs: Sequence[torch.Tensor],
    final_norm_mod: Optional[torch.nn.Module],
    w_u: torch.Tensor,
    gamma_final: torch.Tensor,
    model: torch.nn.Module,
    full_gqa_layers: Sequence[int],
    sa_inputs_by_layer: Dict[int, Tuple[torch.Tensor, Any]],
    decoded_tokens: Sequence[str],
    spans: Sequence[Any],
    affordance_floor: Optional[float] = None,
    drop_threshold: Optional[float] = None,
) -> DecisionWashoutRecord:
    """Compute exact layerwise DLA cumulative margins `m(1..L)` under frozen final-layer RMS scale
    (`m(L) == logit_L(target) - logit_L(foil)`, zero mid-layer `1/RMS(h_l)` magnification artifact)
    and attribute any `LATE_CLUTTER_WASHOUT` drop to the Top-3 late overwriting `Full-GQA` heads
    via `reconstruct_gqa_layer_head_writes`.
    """
    device = w_u.device
    t = int(cursor_tok_idx)
    eps_final = _pkg._get_norm_eps(final_norm_mod, model=model) if final_norm_mod is not None else 1e-6
    h_final_ref = raw_layer_outputs[-1][0, t].float().to(device) if raw_layer_outputs else torch.ones(w_u.shape[1], device=device)
    rms_final = float(torch.sqrt(torch.mean(h_final_ref * h_final_ref) + eps_final).item())
    u_dla = ((w_u[int(target_tok_id)] - w_u[int(foil_tok_id)]).float().to(device) * gamma_final.float().to(device)) / max(rms_final, 1e-6)

    layer_margins: List[float] = []
    for h_seq in raw_layer_outputs:
        h_t = h_seq[0, t].float().to(device)
        layer_margins.append(float(torch.dot(h_t, u_dla).item()))

    prelim = classify_layerwise_margin_curve(
        cursor_id=cursor_id,
        span_id=span_id,
        cursor_tok_idx=t,
        target_token=target_token,
        target_tok_id=target_tok_id,
        foil_token=foil_token,
        foil_tok_id=foil_tok_id,
        layer_margins=layer_margins,
        affordance_floor=affordance_floor,
        drop_threshold=drop_threshold,
    )
    if prelim.classification != "LATE_CLUTTER_WASHOUT" or not full_gqa_layers or not raw_layer_outputs:
        return prelim

    # Attribute late overwrite across Full-GQA layers strictly after `peak_mid_layer - 1`
    cfg = _pkg._resolve_language_config(model)
    n_heads = int(cfg.num_attention_heads)
    n_kv_heads = int(cfg.num_key_value_heads)
    head_dim = int(getattr(cfg, "head_dim", int(cfg.hidden_size) // n_heads))
    kv_groups = max(1, n_heads // n_kv_heads)
    layers_list = _pkg._get_layers(model)

    peak_0 = prelim.peak_mid_layer - 1
    candidates: List[Dict[str, Any]] = []
    for l_gqa in full_gqa_layers:
        if int(l_gqa) <= peak_0 or l_gqa not in sa_inputs_by_layer:
            continue
        x_sa_in, pos_emb = sa_inputs_by_layer[l_gqa]
        pos_sub = (
            (pos_emb[0][:, : t + 1, :].to(device), pos_emb[1][:, : t + 1, :].to(device))
            if pos_emb is not None
            else None
        )
        gqa_rec = _pkg.reconstruct_gqa_layer_head_writes(
            layers_list[l_gqa].self_attn,
            x_sa_in[:, : t + 1, :].to(device),
            pos_sub,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            t=t,
            device=device,
        )
        v_states = gqa_rec["v_states"]  # [t+1, n_kv_heads, head_dim]
        gate_sig = gqa_rec["gate_sig"]  # [n_heads, head_dim]
        w_o = gqa_rec["w_o"]            # [d_model, n_heads * head_dim]

        for h_i in range(n_heads):
            dh_h = gqa_rec["dh_per_head"][h_i]
            head_dla = float(torch.dot(dh_h, u_dla).item())
            if head_dla >= 0.0:
                continue
            kv_i = h_i // kv_groups
            probs_h = gqa_rec["probs_per_head"][h_i]  # [t+1]
            w_o_h = w_o[:, h_i * head_dim : (h_i + 1) * head_dim]
            r_v = gate_sig[h_i] * (w_o_h.T @ u_dla)  # [head_dim]
            src_dla = probs_h * (v_states[:, kv_i, :] @ r_v)  # [t+1]

            # Aggregate negative source DLA by upstream span and pick top clutter tokens (skip BOS sink tau=0 if possible)
            span_neg_sums: Dict[str, float] = {}
            for tau in range(t + 1):
                val = float(src_dla[tau].item())
                if val < 0.0:
                    sid_tau = _locate_span_for_token(spans, tau)
                    span_neg_sums[sid_tau] = span_neg_sums.get(sid_tau, 0.0) + val

            top_span_id = (
                min(span_neg_sums.items(), key=lambda kv: kv[1])[0]
                if span_neg_sums
                else _locate_span_for_token(spans, int(probs_h.argmax().item()))
            )
            neg_order = torch.argsort(src_dla)[:3].tolist()
            top_toks = [
                {
                    "tok_idx": int(tau),
                    "token": decoded_tokens[tau] if tau < len(decoded_tokens) else f"#{tau}",
                    "span_id": _locate_span_for_token(spans, int(tau)),
                    "source_dla": float(src_dla[tau].item()),
                    "attn_prob": float(probs_h[tau].item()),
                }
                for tau in neg_order
            ]
            candidates.append(
                {
                    "head_label": f"L{int(l_gqa):02d}.H{h_i:02d}",
                    "layer": int(l_gqa),
                    "head_idx": int(h_i),
                    "head_dla": head_dla,
                    "top_attended_span_id": top_span_id,
                    "top_source_tokens": top_toks,
                }
            )

    return classify_layerwise_margin_curve(
        cursor_id=cursor_id,
        span_id=span_id,
        cursor_tok_idx=t,
        target_token=target_token,
        target_tok_id=target_tok_id,
        foil_token=foil_token,
        foil_tok_id=foil_tok_id,
        layer_margins=layer_margins,
        late_gqa_head_candidates=candidates,
        affordance_floor=affordance_floor,
        drop_threshold=drop_threshold,
    )
