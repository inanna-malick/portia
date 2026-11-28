"""Detector 1: Working-Memory Cache-Thrash (`DeltaNet` Self-Erasure & Key Collision) + `SWA` Eviction."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .. import wire_friction as _pkg


@dataclass
class SpanCacheThrashMetrics:
    span_id: str
    label: str
    kind: str
    tok_lo: int
    tok_hi: int
    num_tokens: int
    has_deltanet: bool
    deltanet_thrash_ratio: Optional[float]
    max_layer_thrash_ratio: Optional[float]
    erasure_frob_sum: float
    net_delta_frob: float
    key_collision_density: float
    top_colliding_tokens: List[str]
    flagged_thrash: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SwaEvictionRecord:
    cursor_span_id: str
    cursor_tok_idx: int
    swa_window: int
    casualty_span_id: str
    casualty_label: str
    casualty_distance_tokens: int
    casualty_evicted_frac: float
    casualty_global_gqa_share: float
    top_blocker_span_id: str
    top_blocker_blame: float
    ranked_eviction_blame: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_DDL_TYPE_KEYWORDS = frozenset({
    "INTEGER", "INT", "TEXT", "REAL", "NUMERIC", "BLOB", "BOOLEAN", "BOOL",
    "VARCHAR", "CHAR", "TIMESTAMP", "DATE", "DATETIME", "FLOAT", "DOUBLE",
    "PRIMARY", "FOREIGN", "REFERENCES", "NOT", "NULL", "DEFAULT", "UNIQUE",
    "CHECK", "CREATE", "TABLE", "IF", "EXISTS", "VALS", "RANGE", "DISTINCT", "NULLS",
})


def _is_key_bearing_token(tok_str: str) -> bool:
    clean = tok_str.strip().strip('"\'`,:;()[]{}')
    if len(clean) < 2 or not any(ch.isalpha() for ch in clean):
        return False
    return clean.upper() not in _DDL_TYPE_KEYWORDS


@torch.no_grad()
def compute_intra_span_key_collision_density(
    k_seq: torch.Tensor,
    tok_lo: int,
    tok_hi: int,
    *,
    decoded_tokens: Optional[Sequence[str]] = None,
    cos_threshold: Optional[float] = None,
    min_prior_matches: Optional[int] = None,
) -> Tuple[float, torch.Tensor]:
    """Compute fraction of tokens `t in [tok_lo, tok_hi)` whose L2-normalized key `k_t` has
    `cos(k_t, k_s) > cos_threshold` with `>= min_prior_matches` earlier positions `s < t` in the span.

    When `decoded_tokens` is provided, restricts candidate positions to identifier/field-key tokens
    (excluding bare digits, table borders, and SQL DDL type keywords) so numeric cells and `NOT NULL`
    column constraints are never confused with repeated JSON field keys.
    """
    cos_thr = float(_pkg.DEFAULT_KEY_COLLISION_COS if cos_threshold is None else cos_threshold)
    min_prior = int(_pkg.DEFAULT_KEY_COLLISION_MIN_PRIOR if min_prior_matches is None else min_prior_matches)
    lo = max(0, int(tok_lo))
    hi = min(int(k_seq.shape[0]), int(tok_hi))
    span_len = hi - lo
    if span_len <= min_prior:
        return 0.0, torch.zeros(max(0, span_len), dtype=torch.float32, device=k_seq.device)

    if decoded_tokens is not None:
        key_offsets = [
            off for off in range(span_len)
            if (lo + off) < len(decoded_tokens) and _is_key_bearing_token(decoded_tokens[lo + off])
        ]
        if len(key_offsets) <= min_prior:
            return 0.0, torch.zeros(span_len, dtype=torch.float32, device=k_seq.device)
        idx_t = torch.tensor([lo + off for off in key_offsets], dtype=torch.long, device=k_seq.device)
        k_raw = k_seq.index_select(0, idx_t).float()
        # Mean-center across the span before L2 normalization to remove the shared positive-orthant
        # SiLU/ShortConv cone bias (so distinct words have cos ~ 0 while repeated keys keep cos > 0.9).
        k_centered = k_raw - k_raw.mean(dim=0, keepdim=True)
        k_sub = _pkg._l2norm_fp32(k_centered, dim=-1, eps=1e-6)
        m_len = int(k_sub.shape[0])
        k_perm = k_sub.permute(1, 0, 2).contiguous()
        sim = torch.matmul(k_perm, k_perm.transpose(-1, -2))
        tril_mask = torch.tril(torch.ones((m_len, m_len), dtype=torch.bool, device=k_seq.device), diagonal=-1)
        prior_hits = ((sim > cos_thr) & tril_mask.unsqueeze(0)).sum(dim=-1)
        sub_frac = (prior_hits >= min_prior).float().mean(dim=0)  # [m_len]
        per_tok_frac = torch.zeros(span_len, dtype=torch.float32, device=k_seq.device)
        for sub_i, off in enumerate(key_offsets):
            per_tok_frac[off] = sub_frac[sub_i]
        return float(sub_frac.mean().item()), per_tok_frac

    k_raw_all = k_seq[lo:hi].float()
    k_span = _pkg._l2norm_fp32(k_raw_all - k_raw_all.mean(dim=0, keepdim=True), dim=-1, eps=1e-6)  # [L, H, d_k]
    k_perm = k_span.permute(1, 0, 2).contiguous()  # [H, L, d_k]
    sim = torch.matmul(k_perm, k_perm.transpose(-1, -2))  # [H, L, L]
    tril_mask = torch.tril(
        torch.ones((span_len, span_len), dtype=torch.bool, device=k_seq.device),
        diagonal=-1,
    )
    prior_hits = ((sim > cos_thr) & tril_mask.unsqueeze(0)).sum(dim=-1)  # [H, L]
    collided_per_head = (prior_hits >= min_prior).float()  # [H, L]
    per_tok_frac = collided_per_head.mean(dim=0)  # [L]
    density = float(per_tok_frac.mean().item())
    return density, per_tok_frac


@torch.no_grad()
def compute_span_deltanet_thrash_from_projections(
    k_f: torch.Tensor,
    v_f: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    spans: Sequence[Tuple[str, int, int]],
    *,
    eps: float = 1e-6,
) -> Dict[str, Dict[str, Any]]:
    """Unroll exact Yang et al. `Gated-DeltaNet` recurrence via `step_deltanet_recurrence_state`
    and compute per-span Householder self-erasure ratio:
        `rho_thrash(s) = sum_{t in s} ||beta_t S_{t-1} k_t||_F / (||Delta S_net(s)||_F + eps)`
    for a single `Gated-DeltaNet` layer.

    Shapes:
      - `k_f`: `[T, H, d_k]` (L2-normalized keys)
      - `v_f`: `[T, H, d_v]`
      - `alpha`, `beta`: `[T, H]`
    """
    T, n_heads, d_k = int(k_f.shape[0]), int(k_f.shape[1]), int(k_f.shape[2])
    d_v = int(v_f.shape[2])
    k_norm = _pkg._l2norm_fp32(k_f.float(), dim=-1, eps=1e-6)
    v_fl = v_f.float()
    alpha_fl = alpha.float()
    beta_fl = beta.float()

    valid_spans = [
        (sid, max(0, min(int(lo), T)), max(0, min(int(hi), T)))
        for sid, lo, hi in spans
        if int(hi) > int(lo) and int(lo) < T
    ]
    starts_at: Dict[int, List[str]] = {}
    ends_at: Dict[int, List[str]] = {}
    for sid, lo, hi in valid_spans:
        starts_at.setdefault(lo, []).append(sid)
        ends_at.setdefault(hi - 1, []).append(sid)

    S = torch.zeros((n_heads, d_k, d_v), dtype=torch.float32, device=k_f.device)
    s_before_span: Dict[str, torch.Tensor] = {}
    erasure_sum: Dict[str, float] = {sid: 0.0 for sid, _, _ in valid_spans}
    token_erasure_norm = torch.zeros(T, dtype=torch.float32, device=k_f.device)
    out_by_span: Dict[str, Dict[str, Any]] = {}

    active_spans: set[str] = set()
    for t_i in range(T):
        if t_i in starts_at:
            for sid in starts_at[t_i]:
                s_before_span[sid] = S.clone()
                active_spans.add(sid)

        S, erasure_vec = _pkg.step_deltanet_recurrence_state(
            S, k_norm[t_i], v_fl[t_i], alpha_fl[t_i], beta_fl[t_i]
        )
        # Because ||k_{t,h}||_2 == 1, ||beta_{t,h} k_{t,h} (S_{t-1,h}^T k_{t,h})^T||_F == ||erasure_vec[h]||_2.
        step_erasure_frob = float(torch.linalg.norm(erasure_vec).item())
        token_erasure_norm[t_i] = step_erasure_frob
        for sid in active_spans:
            erasure_sum[sid] += step_erasure_frob

        if t_i in ends_at:
            for sid in ends_at[t_i]:
                s_init = s_before_span.pop(sid)
                delta_s = S - s_init
                net_frob = float(torch.linalg.norm(delta_s).item())
                era_sum = erasure_sum[sid]
                rho = era_sum / (net_frob + eps)
                out_by_span[sid] = {
                    "thrash_ratio": float(rho),
                    "erasure_frob_sum": float(era_sum),
                    "net_delta_frob": float(net_frob),
                }
                active_spans.discard(sid)

    out_by_span["_token_erasure_norm"] = {"values": token_erasure_norm}
    return out_by_span


def _top_colliding_token_strings(
    decoded_tokens: Sequence[str],
    tok_lo: int,
    tok_hi: int,
    per_tok_collision: torch.Tensor,
    *,
    top_k: int = 4,
) -> List[str]:
    scores: Counter[str] = Counter()
    vals = per_tok_collision.detach().cpu().tolist()
    for offset, frac in enumerate(vals):
        idx = tok_lo + offset
        if idx >= len(decoded_tokens) or frac < 0.25:
            continue
        raw = decoded_tokens[idx].strip()
        if not raw:
            continue
        scores[raw] += float(frac)
    return [tok for tok, _ in scores.most_common(top_k)]


@torch.no_grad()
def analyze_episode_cache_thrash(
    *,
    spans: Sequence[Any],
    decoded_tokens: Sequence[str],
    deltanet_layer_mods: Sequence[Tuple[int, torch.nn.Module]],
    dn_inputs_by_layer: Dict[int, torch.Tensor],
    fallback_gqa_keys: Optional[List[torch.Tensor]] = None,
    thrash_warn: Optional[float] = None,
    collision_warn: Optional[float] = None,
) -> List[SpanCacheThrashMetrics]:
    """Evaluate `DeltaNet` Householder self-erasure ratio and repeated-key collision density
    across observation/context spans.
    """
    thr_warn = float(_pkg.DEFAULT_THRASH_RATIO_WARN if thrash_warn is None else thrash_warn)
    col_warn = float(_pkg.DEFAULT_KEY_COLLISION_WARN if collision_warn is None else collision_warn)
    min_toks = int(_pkg.DEFAULT_MIN_THRASH_SPAN_TOKENS)

    obs_spans = [
        sp for sp in spans
        if sp.kind in ("observation", "prompt", "context") and (sp.tok_hi - sp.tok_lo) > 0
    ]
    if not obs_spans:
        return []

    span_tuples = [(sp.span_id, sp.tok_lo, sp.tok_hi) for sp in obs_spans]
    has_dn = bool(deltanet_layer_mods and dn_inputs_by_layer)

    per_span_layer_rhos: Dict[str, List[float]] = {sp.span_id: [] for sp in obs_spans}
    per_span_era_sums: Dict[str, List[float]] = {sp.span_id: [] for sp in obs_spans}
    per_span_net_frobs: Dict[str, List[float]] = {sp.span_id: [] for sp in obs_spans}
    per_span_col_densities: Dict[str, List[float]] = {sp.span_id: [] for sp in obs_spans}
    per_span_tok_col_accum: Dict[str, torch.Tensor] = {}

    if has_dn:
        for l_idx, dn_mod in deltanet_layer_mods:
            x_in = dn_inputs_by_layer.get(l_idx)
            if x_in is None:
                continue
            dn_dev = dn_mod.in_proj_qkv.weight.device
            proj = _pkg.project_deltanet_qkv_gates(dn_mod, x_in.to(dn_dev))
            layer_thrash = compute_span_deltanet_thrash_from_projections(
                proj["k_f"], proj["v_f"], proj["alpha"], proj["beta"], span_tuples
            )
            for sp in obs_spans:
                sid = sp.span_id
                if sid in layer_thrash:
                    per_span_layer_rhos[sid].append(float(layer_thrash[sid]["thrash_ratio"]))
                    per_span_era_sums[sid].append(float(layer_thrash[sid]["erasure_frob_sum"]))
                    per_span_net_frobs[sid].append(float(layer_thrash[sid]["net_delta_frob"]))
                dens, tok_frac = compute_intra_span_key_collision_density(
                    proj["k_f"], sp.tok_lo, sp.tok_hi, decoded_tokens=decoded_tokens
                )
                per_span_col_densities[sid].append(dens)
                if sid not in per_span_tok_col_accum:
                    per_span_tok_col_accum[sid] = tok_frac.detach().cpu()
                else:
                    per_span_tok_col_accum[sid] = per_span_tok_col_accum[sid] + tok_frac.detach().cpu()
    elif fallback_gqa_keys:
        for k_gqa in fallback_gqa_keys:
            for sp in obs_spans:
                sid = sp.span_id
                dens, tok_frac = compute_intra_span_key_collision_density(
                    k_gqa, sp.tok_lo, sp.tok_hi, decoded_tokens=decoded_tokens
                )
                per_span_col_densities[sid].append(dens)
                if sid not in per_span_tok_col_accum:
                    per_span_tok_col_accum[sid] = tok_frac.detach().cpu()
                else:
                    per_span_tok_col_accum[sid] = per_span_tok_col_accum[sid] + tok_frac.detach().cpu()

    results: List[SpanCacheThrashMetrics] = []
    for sp in obs_spans:
        sid = sp.span_id
        n_toks = int(sp.tok_hi - sp.tok_lo)
        rhos = per_span_layer_rhos[sid]
        cols = per_span_col_densities[sid]
        mean_rho = float(sum(rhos) / len(rhos)) if rhos else None
        max_rho = float(max(rhos)) if rhos else None
        mean_era = float(sum(per_span_era_sums[sid]) / len(per_span_era_sums[sid])) if per_span_era_sums[sid] else 0.0
        mean_net = float(sum(per_span_net_frobs[sid]) / len(per_span_net_frobs[sid])) if per_span_net_frobs[sid] else 0.0
        mean_col = float(sum(cols) / len(cols)) if cols else 0.0

        n_sources = max(1, len(rhos) if has_dn else len(cols))
        tok_col_vec = (
            per_span_tok_col_accum[sid] / float(n_sources)
            if sid in per_span_tok_col_accum
            else torch.zeros(n_toks)
        )
        top_toks = _top_colliding_token_strings(decoded_tokens, sp.tok_lo, sp.tok_hi, tok_col_vec)

        flagged = False
        if sp.kind == "observation" and n_toks >= min_toks:
            if mean_rho is not None and mean_rho >= thr_warn and mean_col >= col_warn:
                flagged = True
            elif mean_col >= _pkg.DEFAULT_KEY_COLLISION_HIGH:
                flagged = True

        results.append(
            SpanCacheThrashMetrics(
                span_id=sid,
                label=sp.label,
                kind=sp.kind,
                tok_lo=sp.tok_lo,
                tok_hi=sp.tok_hi,
                num_tokens=n_toks,
                has_deltanet=has_dn,
                deltanet_thrash_ratio=mean_rho,
                max_layer_thrash_ratio=max_rho,
                erasure_frob_sum=mean_era,
                net_delta_frob=mean_net,
                key_collision_density=mean_col,
                top_colliding_tokens=top_toks,
                flagged_thrash=flagged,
            )
        )
    return results


def compute_swa_eviction_casualties(
    *,
    spans: Sequence[Any],
    decision_cursors: Sequence[Tuple[str, int]],
    cursor_gqa_token_mass: Dict[int, torch.Tensor],
    span_saliency_share: Dict[str, float],
    swa_window: Optional[int],
    casualty_gqa_threshold: Optional[float] = None,
) -> List[SwaEvictionRecord]:
    """Identify earlier spans `s_old` outside `--swa-window W` (`t_cursor - t_old > W`) that still
    receive high Global-GQA attention at `t_cursor`, and rank intermediate spans `s_mid` by
    `EvictionBlame = toks(s_mid) * (1 - saliency_share(s_mid))`.
    """
    if swa_window is None or int(swa_window) <= 0:
        return []
    W = int(swa_window)
    gqa_thr = float(
        _pkg.DEFAULT_SWA_CASUALTY_GQA_SHARE
        if casualty_gqa_threshold is None
        else casualty_gqa_threshold
    )
    records: List[SwaEvictionRecord] = []
    seen_pairs: set[Tuple[str, str]] = set()

    for cursor_sid, t_cur in decision_cursors:
        mass_vec = cursor_gqa_token_mass.get(int(t_cur))
        if mass_vec is None or int(mass_vec.numel()) == 0:
            continue
        lim = min(int(t_cur) + 1, int(mass_vec.numel()))
        tot_mass = float(mass_vec[:lim].sum().item()) + 1e-12

        for s_old in spans:
            lo_old, hi_old = int(s_old.tok_lo), min(int(s_old.tok_hi), lim)
            if hi_old <= lo_old or (t_cur - lo_old) <= W:
                continue
            evicted_cutoff = max(lo_old, min(hi_old, t_cur - W))
            evicted_toks = max(0, evicted_cutoff - lo_old)
            if evicted_toks <= 0:
                continue
            evicted_frac = float(evicted_toks) / float(hi_old - lo_old)
            evicted_gqa_share = float(mass_vec[lo_old:evicted_cutoff].sum().item()) / tot_mass
            if evicted_gqa_share < gqa_thr:
                continue

            pair_key = (cursor_sid, s_old.span_id)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            blame_rows: List[Dict[str, Any]] = []
            for s_mid in spans:
                if int(s_mid.tok_lo) < hi_old or int(s_mid.tok_lo) >= t_cur:
                    continue
                mid_hi = min(int(s_mid.tok_hi), t_cur)
                mid_toks = max(0, mid_hi - int(s_mid.tok_lo))
                if mid_toks <= 0:
                    continue
                sal_share = max(0.0, min(1.0, float(span_saliency_share.get(s_mid.span_id, 0.0))))
                blame = float(mid_toks) * (1.0 - sal_share)
                blame_rows.append(
                    {
                        "span_id": s_mid.span_id,
                        "label": s_mid.label,
                        "tokens": mid_toks,
                        "saliency_share": sal_share,
                        "eviction_blame": blame,
                    }
                )
            blame_rows.sort(key=lambda r: float(r["eviction_blame"]), reverse=True)
            top_blocker_id = blame_rows[0]["span_id"] if blame_rows else "none"
            top_blame = float(blame_rows[0]["eviction_blame"]) if blame_rows else 0.0

            records.append(
                SwaEvictionRecord(
                    cursor_span_id=cursor_sid,
                    cursor_tok_idx=int(t_cur),
                    swa_window=W,
                    casualty_span_id=s_old.span_id,
                    casualty_label=s_old.label,
                    casualty_distance_tokens=int(t_cur - lo_old),
                    casualty_evicted_frac=evicted_frac,
                    casualty_global_gqa_share=evicted_gqa_share,
                    top_blocker_span_id=top_blocker_id,
                    top_blocker_blame=top_blame,
                    ranked_eviction_blame=blame_rows,
                )
            )
    records.sort(key=lambda r: (r.top_blocker_blame, r.casualty_global_gqa_share), reverse=True)
    return records
