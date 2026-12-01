"""Numerical `48`-visit X-ray lens projections (`ADR-03`, `ADR-10`):
1. Goodfire Block-4 / Skeleton `Coda-Lens` (`30 * tanh(z/30)`) + `FirstUnforcedLocus` + `mid_knew_late_overwrote` + Sublayer `DLA`,
2. Stepwise Residual Cosine Drift + `4`-Channel `MessageGate` (`[3, T, 4]` & cross-loop `beta_2/beta_3`),
3. MoE Expert Jaccard + Visit `AtP*` + Per-Head Global-GQA (`8 Visits x H Heads`) Source-Span `DLA_src` + 2-Hop `SoftcappedSwiGLU` Receptor,
4. `5`-Tower `BlockAttnRes` + Top-`16` RMS Outliers + `L23` Post-Sink Clause Attention."""
from __future__ import annotations

from typing import Any

from worker_common.banks import visit_step_to_coord
from worker_common.grammar import INKLING_NATURAL_VOCAB_LIMIT, GrammarCache

from ..scopes.subspace import (
    Subspace,
    compute_whitened_recurrence_matrix,
    principal_angles_deg,
)
from .sidecar_schema import GLOBAL_GQA_VISITS, INKLING_LOGIT_SOFTCAP, Visit48SidecarBundle


def _visit_labels(visit_steps: tuple[int, ...]) -> list[str]:
    labels: list[str] = []
    for step in visit_steps:
        try:
            coord = visit_step_to_coord(step)
            labels.append(f"v{step:02d} ({coord.to_canonical_wire_key()})")
        except ValueError:
            labels.append(f"v{step:02d}")
    return labels


def _clean_token_labels(token_pieces: tuple[str, ...]) -> list[str]:
    labels: list[str] = []
    for idx, piece in enumerate(token_pieces):
        cleaned = (
            piece.replace("\r", "\\r")
            .replace("\n", "\\n")
            .replace("\t", "\\t")
        )
        cleaned = "".join(ch if ch.isprintable() else "?" for ch in cleaned)
        if len(cleaned) > 13:
            cleaned = cleaned[:12] + "~"
        labels.append(f"{idx}:{cleaned}")
    return labels


def _extract_unforced_mask(
    bundle: Visit48SidecarBundle,
    *,
    grammar_spec: dict[str, Any] | str | None = None,
    ll_tokenizer: Any | None = None,
) -> list[bool]:
    n_toks = len(bundle.token_ids)
    if grammar_spec is not None and ll_tokenizer is not None:
        matcher = GrammarCache(natural_vocab_limit=INKLING_NATURAL_VOCAB_LIMIT, ll_tokenizer=ll_tokenizer).acquire_matcher(grammar_spec)
        if matcher is None:
            return [int(tid) < INKLING_NATURAL_VOCAB_LIMIT for tid in bundle.token_ids]
        mask: list[bool] = []
        for tid in bundle.token_ids:
            if int(tid) >= INKLING_NATURAL_VOCAB_LIMIT:
                mask.append(False)
                continue
            ff = [int(t) for t in matcher.compute_ff_tokens() if int(t) < INKLING_NATURAL_VOCAB_LIMIT]
            is_forced = bool(ff and int(ff[0]) == int(tid))
            mask.append(not is_forced)
            if not matcher.consume_tokens([int(tid)]):
                mask.extend([True] * (n_toks - len(mask)))
                break
        return mask[:n_toks]

    if "unforced_token_mask" in bundle.tensors:
        raw = bundle.tensors["unforced_token_mask"].detach().cpu().tolist()
        return [bool(int(v) != 0) for v in raw]

    return [int(tid) < INKLING_NATURAL_VOCAB_LIMIT for tid in bundle.token_ids]


def compute_first_unforced_locus_divergence(
    bundle: Visit48SidecarBundle,
    *,
    sibling_fail_bundle: Visit48SidecarBundle | None = None,
    grammar_spec: dict[str, Any] | str | None = None,
    ll_tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Identify `B_choice` (`LLMatcher` unforced token indices) and `FirstUnforcedLocus` divergence."""
    import numpy as np

    pass_mask = _extract_unforced_mask(bundle, grammar_spec=grammar_spec, ll_tokenizer=ll_tokenizer)
    b_choice = [i for i, keep in enumerate(pass_mask) if keep]

    top_logits_p = bundle.tensors["coda_top_logits"].float().cpu().numpy()
    top_ids_p = bundle.tensors["coda_top_ids"].long().cpu().numpy()
    k_p = top_logits_p.shape[-1]
    margin_p = (top_logits_p[..., 0] - top_logits_p[..., 1]) if k_p > 1 else top_logits_p[..., 0]

    first_unforced = (
        int(bundle.first_unforced_locus)
        if 0 <= int(bundle.first_unforced_locus) < len(bundle.token_ids) and grammar_spec is None
        else (b_choice[0] if b_choice else -1)
    )

    divergence_locus = -1
    margin_diff_grid: np.ndarray | None = None
    if sibling_fail_bundle is not None:
        fail_mask = _extract_unforced_mask(
            sibling_fail_bundle, grammar_spec=grammar_spec, ll_tokenizer=ll_tokenizer
        )
        top_logits_f = sibling_fail_bundle.tensors["coda_top_logits"].float().cpu().numpy()
        top_ids_f = sibling_fail_bundle.tensors["coda_top_ids"].long().cpu().numpy()
        k_f = top_logits_f.shape[-1]
        margin_f = (top_logits_f[..., 0] - top_logits_f[..., 1]) if k_f > 1 else top_logits_f[..., 0]

        common_v = min(margin_p.shape[0], margin_f.shape[0])
        common_t = min(margin_p.shape[1], margin_f.shape[1])
        margin_diff_grid = np.zeros_like(margin_p)
        margin_diff_grid[:common_v, :common_t] = margin_p[:common_v, :common_t] - margin_f[:common_v, :common_t]

        for pos in range(common_t):
            if not (pass_mask[pos] or fail_mask[pos]):
                continue
            tok_differs = int(bundle.token_ids[pos]) != int(sibling_fail_bundle.token_ids[pos])
            pred_differs = common_v > 0 and int(top_ids_p[common_v - 1, pos, 0]) != int(
                top_ids_f[common_v - 1, pos, 0]
            )
            if tok_differs or pred_differs:
                divergence_locus = int(pos)
                break
        if divergence_locus < 0 and b_choice:
            valid_choice = [i for i in b_choice if i < common_t]
            if valid_choice and common_v > 0:
                divergence_locus = int(
                    max(valid_choice, key=lambda idx: abs(float(margin_diff_grid[common_v - 1, idx])))
                )

    focus_locus = (
        divergence_locus
        if divergence_locus >= 0
        else (first_unforced if first_unforced >= 0 else max(0, len(bundle.token_ids) - 1))
    )
    return {
        "unforced_mask": np.array(pass_mask, dtype=bool),
        "b_choice_indices": b_choice,
        "first_unforced_locus": first_unforced,
        "divergence_locus": divergence_locus,
        "focus_locus": focus_locus,
        "margin_diff_grid": margin_diff_grid,
    }


def compute_patchscopes_and_dla_lens(
    bundle: Visit48SidecarBundle,
    *,
    unembed_weight: Any | None = None,
    norm_weight: Any | None = None,
    sibling_fail_bundle: Visit48SidecarBundle | None = None,
    grammar_spec: dict[str, Any] | str | None = None,
    ll_tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Project `48`-visit `Coda-Lens` top-1 margins (`30 * tanh(z/30)`), `FirstUnforcedLocus`,
    `mid_knew_late_overwrote` badges, and sublayer DLA."""
    import numpy as np
    import torch

    top_logits = bundle.tensors["coda_top_logits"].float()
    top_ids = bundle.tensors["coda_top_ids"].long()
    dla_attn = bundle.tensors["dla_attn_48"].float()
    dla_mlp = bundle.tensors["dla_mlp_48"].float()

    coda_available = True
    if unembed_weight is not None and unembed_weight.ndim == 2:
        hidden = bundle.tensors["hidden_48"].float()
        rms = torch.rsqrt(hidden.square().mean(dim=-1, keepdim=True) + 1e-6)
        normed = hidden * rms
        if norm_weight is not None and int(norm_weight.numel()) == int(hidden.shape[-1]):
            normed = normed * norm_weight.float().reshape(1, 1, -1)
        raw_proj = normed @ unembed_weight.float().T
        proj = torch.tanh(raw_proj / INKLING_LOGIT_SOFTCAP) * INKLING_LOGIT_SOFTCAP
        k_eff = min(2, int(proj.shape[-1]))
        vals, idxs = torch.topk(proj, k=k_eff, dim=-1)
        margin_grid = (vals[..., 0] - vals[..., 1] if k_eff > 1 else vals[..., 0]).cpu().numpy()
        top1_ids: Any = idxs[..., 0].cpu().numpy()
    elif bundle.coda_lens_mode == "unavailable_no_skeleton" or bool((top_ids < 0).all().item()):
        coda_available = False
        margin_grid = np.zeros(tuple(top_logits.shape[:2]), dtype=np.float32)
        top1_ids = None
    else:
        k_eff = int(top_logits.shape[-1])
        margin_grid = (
            (top_logits[..., 0] - top_logits[..., 1]) if k_eff > 1 else top_logits[..., 0]
        ).cpu().numpy()
        top1_ids = top_ids[..., 0].cpu().numpy()

    if "mid_knew_late_overwrote" in bundle.tensors:
        mkl_mask = bundle.tensors["mid_knew_late_overwrote"].cpu().numpy().astype(bool)
    else:
        mid_rows = [i for i, s in enumerate(bundle.visit_steps) if 6 <= s < 30]
        if mid_rows and margin_grid.shape[0] > 0:
            mkl_mask = (margin_grid[mid_rows].max(axis=0) > 0.0) & (margin_grid[-1] < 0.0)
        else:
            mkl_mask = np.zeros((margin_grid.shape[1],), dtype=bool)
    mkl_indices = [int(i) for i, flag in enumerate(mkl_mask.tolist()) if flag]

    unforced_info = compute_first_unforced_locus_divergence(
        bundle,
        sibling_fail_bundle=sibling_fail_bundle,
        grammar_spec=grammar_spec,
        ll_tokenizer=ll_tokenizer,
    )
    focus_idx = int(unforced_info["focus_locus"])
    n_toks = int(dla_attn.shape[1])
    dla_col = focus_idx if (sibling_fail_bundle is not None and 0 <= focus_idx < n_toks) else max(0, n_toks - 1)

    return {
        "visit_labels": _visit_labels(bundle.visit_steps),
        "token_labels": _clean_token_labels(bundle.token_pieces),
        "coda_lens_mode": bundle.coda_lens_mode,
        "coda_available": coda_available,
        "margin_grid": margin_grid,
        "top1_ids": top1_ids,
        "top_k_ids": None if not coda_available else top_ids.cpu().numpy(),
        "mid_knew_late_overwrote_mask": mkl_mask,
        "mid_knew_late_overwrote_indices": mkl_indices,
        "dla_attn_48": dla_attn.cpu().numpy(),
        "dla_mlp_48": dla_mlp.cpu().numpy(),
        "dla_token_index": dla_col,
        "focus_token_dla_attn": dla_attn[:, dla_col].cpu().numpy() if n_toks > 0 else dla_attn.cpu().numpy(),
        "focus_token_dla_mlp": dla_mlp[:, dla_col].cpu().numpy() if n_toks > 0 else dla_mlp.cpu().numpy(),
        "final_token_dla_attn": dla_attn[:, -1].cpu().numpy() if n_toks > 0 else dla_attn.cpu().numpy(),
        "final_token_dla_mlp": dla_mlp[:, -1].cpu().numpy() if n_toks > 0 else dla_mlp.cpu().numpy(),
        **unforced_info,
    }


def compute_loop_visit_drift_and_message_gate_lens(bundle: Visit48SidecarBundle) -> dict[str, Any]:
    """Compute step-to-step cosine drift, `[3, T, 4]` `MessageGate` norms, cross-loop `beta_2/beta_3`,
    and Stiefel principal angles across loop passes (`Pass 0 <-> Pass 1 <-> Pass 2`)."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    hidden = bundle.tensors["hidden_48"].float()
    msg_norms = bundle.tensors["msg_gate_norms"].float()
    n_visits, n_toks, _ = hidden.shape

    normed = F.normalize(hidden, dim=-1, eps=1e-6)
    step_cos_drift = torch.zeros((n_visits, n_toks), dtype=torch.float32)
    if n_visits > 1:
        cos_adj = (normed[1:] * normed[:-1]).sum(dim=-1).clamp(-1.0, 1.0)
        step_cos_drift[1:] = 1.0 - cos_adj

    step_to_row = {s: i for i, s in enumerate(bundle.visit_steps)}
    loop_pass_drift = torch.zeros((12, 2, n_toks), dtype=torch.float32)
    pass_principal_deg = np.zeros((2,), dtype=np.float32)
    for loop_offset in range(12):
        s0, s1, s2 = 6 + loop_offset, 18 + loop_offset, 30 + loop_offset
        if s0 in step_to_row and s1 in step_to_row:
            c01 = (normed[step_to_row[s1]] * normed[step_to_row[s0]]).sum(dim=-1).clamp(-1.0, 1.0)
            loop_pass_drift[loop_offset, 0] = 1.0 - c01
        if s1 in step_to_row and s2 in step_to_row:
            c12 = (normed[step_to_row[s2]] * normed[step_to_row[s1]]).sum(dim=-1).clamp(-1.0, 1.0)
            loop_pass_drift[loop_offset, 1] = 1.0 - c12

    if 17 in step_to_row and 29 in step_to_row and 41 in step_to_row and n_toks >= 1:
        s_p0 = Subspace.from_vectors(hidden[step_to_row[17]].T.cpu().numpy(), layer=17, name="Pass0_L17")
        s_p1 = Subspace.from_vectors(hidden[step_to_row[29]].T.cpu().numpy(), layer=29, name="Pass1_L17")
        s_p2 = Subspace.from_vectors(hidden[step_to_row[41]].T.cpu().numpy(), layer=41, name="Pass2_L17")
        pass_principal_deg[0] = float(principal_angles_deg(s_p0, s_p1)[0])
        pass_principal_deg[1] = float(principal_angles_deg(s_p1, s_p2)[0])

    if "msg_gate_loop3" in bundle.tensors:
        msg_loop3 = bundle.tensors["msg_gate_loop3"].float()
    else:
        rows_loop3: list[torch.Tensor] = []
        for p_idx in range(3):
            p_steps = [step_to_row[s] for s in range(6 + 12 * p_idx, 18 + 12 * p_idx) if s in step_to_row]
            if p_steps:
                rows_loop3.append(msg_norms[p_steps].mean(dim=0))
            else:
                rows_loop3.append(torch.zeros((n_toks, 4), dtype=torch.float32))
        msg_loop3 = torch.stack(rows_loop3, dim=0)

    if "msg_beta23" in bundle.tensors:
        msg_beta23 = bundle.tensors["msg_beta23"].float()
    else:
        msg_beta23 = torch.zeros((n_visits, n_toks, 4, 2), dtype=torch.float32)

    return {
        "visit_labels": _visit_labels(bundle.visit_steps),
        "token_labels": _clean_token_labels(bundle.token_pieces),
        "step_cosine_drift": step_cos_drift.cpu().numpy(),
        "loop_pass_drift": loop_pass_drift.cpu().numpy(),
        "pass_principal_angles_deg": pass_principal_deg,
        "msg_gate_norms": msg_norms.cpu().numpy(),
        "msg_gate_total_norm": msg_norms.norm(dim=-1).cpu().numpy(),
        "msg_gate_loop3": msg_loop3.cpu().numpy(),
        "msg_beta23": msg_beta23.cpu().numpy(),
        "msg_beta3_mean_over_tokens": msg_beta23[..., 1].mean(dim=1).cpu().numpy(),
    }


def compute_global_gqa_source_span_and_receptor_lens(
    bundle: Visit48SidecarBundle,
    *,
    focus_token_index: int | None = None,
) -> dict[str, Any]:
    """Compute `(8 Global Visits x H Heads) x Source Span` `DLA_src` / post-sink span competition
    (separating Copy-Head `self_prev_edits` `CW-2` overwrites from `goal_clause` grounding) AND
    2-hop `SoftcappedSwiGLU(4, 25)` + `ShortConv(k=4)` upstream receptor attribution."""
    import numpy as np

    n_visits = len(bundle.visit_steps)
    n_toks = len(bundle.token_ids)
    focus_col = (
        int(focus_token_index)
        if focus_token_index is not None and 0 <= int(focus_token_index) < n_toks
        else max(0, n_toks - 1)
    )
    dla_attn = bundle.tensors["dla_attn_48"].float().cpu().numpy()  # [V, T]
    step_to_row = {s: idx for idx, s in enumerate(bundle.visit_steps)}

    span_names = ["GoalClause", "PrevEdits(CW-2)", "LiveTraceback", "SinkProj"]
    if "global_gqa_span_attn" in bundle.tensors:
        spans = bundle.tensors["global_gqa_span_attn"].float()
        observed = bundle.tensors.get("global_gqa_span_observed")
        if observed is not None:
            spans = spans.masked_fill(~observed, float("nan"))
        focus = spans[:, :, focus_col, :].cpu().numpy()
        head_rows = []
        row_labels = []
        for gv_i, gv_step in enumerate(GLOBAL_GQA_VISITS[:focus.shape[0]]):
            v_dla = float(dla_attn[step_to_row[gv_step], focus_col]) if gv_step in step_to_row else 1.0
            scale = abs(v_dla) if abs(v_dla) > 1e-5 else 1.0
            for head, masses in enumerate(focus[gv_i]):
                if not np.isfinite(masses).any():
                    continue
                head_rows.append(masses * np.array([scale, -scale, scale, -0.5 * scale]))
                # Legacy gym captures store aggregate goal mass under head zero.
                aggregate = (head == 0 and np.isfinite(masses[0]) and not np.isfinite(masses[1:]).any()
                             and not np.isfinite(focus[gv_i, 1:]).any())
                label = "goal span" if aggregate else f"H{head:02d}"
                row_labels.append(f"v{gv_step:02d}({visit_step_to_coord(gv_step).to_canonical_wire_key()}).{label}")
        attn_spans_available = bool(head_rows)
        attn_spans_status = "ok" if head_rows else "attention spans unavailable"
        head_span_grid = np.stack(head_rows) if head_rows else np.full((1, 4), np.nan)
        cw2_minus_goal_by_visit = (spans[:, :, focus_col, 1] - spans[:, :, focus_col, 0]).nanmean(dim=1).cpu().numpy()
    else:
        # Never synthesize 1/3, 2/3 positional span splits when `attn_spans` was not recorded:
        attn_spans_available = False
        attn_spans_status = "attention spans unavailable"
        head_span_grid = np.full((1, 4), np.nan, dtype=np.float32)
        row_labels = ["attention spans unavailable"]
        cw2_minus_goal_by_visit = np.full((len(GLOBAL_GQA_VISITS),), np.nan, dtype=np.float32)

    if "receptor_visit_48" in bundle.tensors:
        rec_grid = bundle.tensors["receptor_visit_48"].float().cpu().numpy()
    else:
        rec_grid = bundle.tensors["dla_mlp_48"].float().cpu().numpy()
    focus_receptor_by_visit = rec_grid[:, focus_col] if n_toks > 0 else np.zeros((n_visits,), dtype=np.float32)

    return {
        "focus_token_index": focus_col,
        "attn_spans_available": attn_spans_available,
        "attn_spans_status": attn_spans_status,
        "head_span_grid": head_span_grid,
        "head_row_labels": row_labels,
        "span_names": span_names,
        "cw2_minus_goal_by_global_visit": cw2_minus_goal_by_visit,
        "receptor_visit_48": rec_grid,
        "focus_receptor_by_visit": focus_receptor_by_visit,
    }


def compute_moe_router_jaccard_and_atp_lens(
    bundle: Visit48SidecarBundle,
    *,
    sibling_fail_bundle: Visit48SidecarBundle | None = None,
    focus_token_index: int | None = None,
) -> dict[str, Any]:
    """Compute MoE top-k expert Jaccard overlap, visit `AtP*`, per-head Global-GQA `DLA_src`,
    and 2-hop `SoftcappedSwiGLU` + sidecar `pass_scale` attribution."""
    import numpy as np

    topk_idx = bundle.tensors["router_topk_idx"].cpu().numpy()
    tau8 = bundle.tensors["router_tau8_48"].float().cpu().numpy()
    atp = bundle.tensors["atp_visit_48"].float().cpu().numpy()
    n_visits, n_toks, _ = topk_idx.shape

    sidecar_norm = (
        bundle.tensors["sidecar_norm_48"].float().cpu().numpy()
        if "sidecar_norm_48" in bundle.tensors
        else np.zeros((n_visits, n_toks), dtype=np.float32)
    )
    sidecar_atp = (
        bundle.tensors["sidecar_atp_48"].float().cpu().numpy()
        if "sidecar_atp_48" in bundle.tensors
        else np.zeros((n_visits, n_toks), dtype=np.float32)
    )

    def _jaccard_row(a: np.ndarray, b: np.ndarray) -> float:
        sa = set(int(x) for x in a.tolist() if int(x) >= 0)
        sb = set(int(x) for x in b.tolist() if int(x) >= 0)
        union = len(sa | sb)
        return float(len(sa & sb) / union) if union > 0 else 1.0

    if sibling_fail_bundle is not None:
        jaccard_grid = np.full((n_visits, n_toks), np.nan, dtype=np.float32)
        fail_idx = sibling_fail_bundle.tensors["router_topk_idx"].cpu().numpy()
        common_t = min(n_toks, fail_idx.shape[1])
        common_v = min(n_visits, fail_idx.shape[0])
        for v in range(common_v):
            for t in range(common_t):
                jaccard_grid[v, t] = _jaccard_row(topk_idx[v, t], fail_idx[v, t])
        comparison_mode = "pass_vs_sibling_fail"
    else:
        jaccard_grid = np.ones((n_visits, n_toks), dtype=np.float32)
        step_to_row = {s: i for i, s in enumerate(bundle.visit_steps)}
        for v_i, s in enumerate(bundle.visit_steps):
            prev_s = s - 12 if 18 <= s < 42 else (s - 1 if s > 0 else None)
            if prev_s is not None and prev_s in step_to_row:
                p_row = step_to_row[prev_s]
                for t in range(n_toks):
                    jaccard_grid[v_i, t] = _jaccard_row(topk_idx[v_i, t], topk_idx[p_row, t])
        comparison_mode = "inter_pass_self_jaccard"

    probs = tau8 / np.clip(tau8.sum(axis=-1, keepdims=True), 1e-8, None)
    entropy = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=-1)

    gqa_rec = compute_global_gqa_source_span_and_receptor_lens(
        bundle, focus_token_index=focus_token_index
    )

    return {
        "visit_labels": _visit_labels(bundle.visit_steps),
        "token_labels": _clean_token_labels(bundle.token_pieces),
        "comparison_mode": comparison_mode,
        "jaccard_grid": jaccard_grid,
        "router_entropy_grid": entropy,
        "atp_visit_48": atp,
        "sidecar_norm_48": sidecar_norm,
        "sidecar_atp_48": sidecar_atp,
        "sidecar_norm_by_visit": sidecar_norm.mean(axis=1) if n_toks > 0 else np.zeros((n_visits,), dtype=np.float32),
        "sidecar_atp_by_visit": sidecar_atp.sum(axis=1) if n_toks > 0 else np.zeros((n_visits,), dtype=np.float32),
        **gqa_rec,
    }


def compute_block_attn_res_and_sink_lens(bundle: Visit48SidecarBundle) -> dict[str, Any]:
    """Extract `5`-tower `BlockAttnRes` weights, top-`16` RMS outlier trajectories,
    whitened `Visit-41` recurrence `R_{t, t'}`, and `L23` post-sink attention."""
    import torch

    block_alpha = bundle.tensors["block_alpha"].float().cpu().numpy()
    token_to_token_mean = None
    sink_mass_by_head_tok = None
    span_mean = None
    if "l23_clause_attn" in bundle.tensors:
        l23_attn = bundle.tensors["l23_clause_attn"].float().cpu().numpy()
        sink_mass_by_head_tok = l23_attn[:, :, -1]
        token_to_token_mean = l23_attn[:, :, :-1].mean(axis=0)
    if "global_gqa_span_attn" in bundle.tensors:
        spans = bundle.tensors["global_gqa_span_attn"][-1].float()
        observed = bundle.tensors.get("global_gqa_span_observed")
        if observed is not None:
            spans = spans.masked_fill(~observed[-1], float("nan"))
        if torch.isfinite(spans).any():
            span_mean = spans.nanmean(dim=0).cpu().numpy()
        if sink_mass_by_head_tok is None and torch.isfinite(spans[:, :, 3]).any():
            sink_mass_by_head_tok = spans[:, :, 3].cpu().numpy()

    hidden = bundle.tensors["hidden_48"].float()
    step_to_row = {s: i for i, s in enumerate(bundle.visit_steps)}
    v41_row = step_to_row.get(41, int(hidden.shape[0]) - 1)
    v41_rec = compute_whitened_recurrence_matrix(hidden[v41_row].cpu().numpy(), whiten=True)

    if "outlier_rms_topk_traj" in bundle.tensors and "outlier_rms_topk_coords" in bundle.tensors:
        outlier_coords = bundle.tensors["outlier_rms_topk_coords"].long().cpu().numpy()
        outlier_traj = bundle.tensors["outlier_rms_topk_traj"].float()
    else:
        k_out = min(16, int(hidden.shape[-1]))
        coord_rms = torch.sqrt(hidden.pow(2).mean(dim=(0, 1)) + 1e-12)
        top_idx = torch.topk(coord_rms, k=k_out, dim=-1).indices
        outlier_coords = top_idx.cpu().numpy()
        outlier_traj = hidden[:, :, top_idx]

    outlier_rms_by_visit = torch.sqrt(outlier_traj.pow(2).mean(dim=1) + 1e-12).cpu().numpy()

    return {
        "visit_labels": _visit_labels(bundle.visit_steps),
        "token_labels": _clean_token_labels(bundle.token_pieces),
        "block_alpha": block_alpha,
        "block_alpha_mean_over_tokens": block_alpha.mean(axis=1),
        "outlier_rms_topk_coords": outlier_coords,
        "outlier_rms_topk_traj": outlier_traj.cpu().numpy(),
        "outlier_rms_by_visit": outlier_rms_by_visit,
        "l23_sink_by_head_token": sink_mass_by_head_tok,
        "l23_token_attn_mean": token_to_token_mean,
        "l23_span_mean": span_mean,
        "v41_recurrence_matrix": v41_rec["recurrence"],
        "v41_max_lag4_cos": v41_rec["max_lag4_cos"],
    }
