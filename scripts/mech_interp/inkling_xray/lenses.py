"""Numerical `48`-visit X-ray lens projections (`ADR-03`, `ADR-10`):
1. Goodfire Block-4 / Skeleton `Coda-Lens` (`30 * tanh(z/30)`) + `FirstUnforcedLocus` + `mid_knew_late_overwrote` + Sublayer `DLA`,
2. Stepwise Residual Cosine Drift + `4`-Channel `MessageGate` (`[3, T, 4]` & cross-loop `beta_2/beta_3`),
3. MoE Expert Jaccard + Visit `AtP*` + Per-Head Global-GQA (`8 Visits x H Heads`) Source-Span `DLA_src` + 2-Hop `SoftcappedSwiGLU` Receptor,
4. `5`-Tower `BlockAttnRes` + Top-`16` RMS Outliers + `L23` Post-Sink Clause Attention."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import json
from typing import Any

from worker_common.banks import visit_step_to_coord
from worker_common.grammar import INKLING_NATURAL_VOCAB_LIMIT, GrammarCache

from ..scopes.subspace import (
    Subspace,
    compute_whitened_recurrence_matrix,
    principal_angles_deg,
)
from .sidecar_schema import (
    CHANNEL_ISA_TOKEN_IDS,
    GLOBAL_GQA_VISITS,
    INKLING_LOGIT_SOFTCAP,
    Visit48SidecarBundle,
    _apply_rmsnorm,
)

CLOCK4_COORDS: tuple[int, int, int, int] = (2027, 2230, 378, 924)


def _parse_clause_span_index(kind: str) -> int | None:
    if kind.startswith("goal_clause_") and kind[12:].isdigit():
        return int(kind[12:])
    if kind.startswith("clause_") and kind[7:].isdigit():
        return int(kind[7:])
    if kind in ("goal_clause", "task_spec"):
        return 0
    if kind in ("harness_boilerplate", "harness_clause"):
        return 2
    return None


def _compute_5tower_block_mix(
    v_step: int,
    h_cur: Any,
    hidden_48: Any,
    step_to_row: dict[int, int],
    query_vec: Any,
    norm_weight: Any | None,
    *,
    v_emb: Any | None = None,
) -> tuple[Any, Any]:
    """Compute canonical 5-tower `[v_emb, v05, v11/v23/v35, v41, partial/v47]` convex weights
    and mixed state without shifting tower indices when `v_emb` falls back to 4-tower."""
    import torch
    import torch.nn.functional as F

    n_toks, d_hidden = int(h_cur.shape[0]), int(h_cur.shape[1])
    b2_step = (
        11 if 12 <= v_step < 18 else (23 if 24 <= v_step < 30 else (35 if v_step >= 36 else None))
    )
    slot_tensors: list[tuple[int, torch.Tensor]] = []
    if v_emb is not None:
        slot_tensors.append((0, v_emb.float()))
    if v_step >= 6 and 5 in step_to_row:
        slot_tensors.append((1, hidden_48[step_to_row[5]].float()))
    if b2_step is not None and b2_step in step_to_row:
        slot_tensors.append((2, hidden_48[step_to_row[b2_step]].float()))
    if v_step >= 42 and 41 in step_to_row:
        slot_tensors.append((3, hidden_48[step_to_row[41]].float()))
    slot_tensors.append((4, h_cur.float()))

    stacked = torch.stack([t for _, t in slot_tensors], dim=1)  # [T, n_active, D]
    normed = _apply_rmsnorm(stacked, norm_weight)
    q = query_vec.float().reshape(-1, d_hidden)[0]
    weights = F.softmax(torch.matmul(normed, q) * (d_hidden**-0.5), dim=-1)
    alpha_5 = torch.zeros((n_toks, 5), dtype=torch.float32, device=stacked.device)
    for local_i, canonical_slot in enumerate(s for s, _ in slot_tensors):
        alpha_5[:, canonical_slot] = weights[:, local_i]
    mixed = torch.einsum("tk,tkd->td", weights, stacked)
    return alpha_5, mixed


def replay_offline_final_input_5tower(
    hidden_by_visit: Any,
    sk_tensors: dict[str, Any],
    *,
    v_emb: Any | None = None,
    visit_steps: Sequence[int] = tuple(range(48)),
    lm_head_weight: Any | None = None,
    softcap: float = INKLING_LOGIT_SOFTCAP,
) -> dict[str, Any]:
    """Replay Coda `model.final_input` across canonical 5 towers `[v_emb, v05, v35, v41, v47]`
    (with graceful un-shifted 4-tower fallback when `v_emb` is `None`)."""
    import torch

    steps = tuple(int(s) for s in visit_steps)
    if isinstance(hidden_by_visit, dict):
        steps = tuple(sorted(int(k) for k in hidden_by_visit))
        h_stack = torch.stack([hidden_by_visit[s].float() for s in steps], dim=0)
    else:
        h_stack = hidden_by_visit.float()
    squeeze_t = h_stack.ndim == 2
    if squeeze_t:
        h_stack = h_stack.unsqueeze(1)
    v_emb_2d = v_emb.float().unsqueeze(0) if (v_emb is not None and v_emb.ndim == 1) else v_emb
    step_to_row = {s: idx for idx, s in enumerate(steps)}
    alpha_5, h_final = _compute_5tower_block_mix(
        steps[-1],
        h_stack[-1],
        h_stack,
        step_to_row,
        sk_tensors["model.final_input.query"],
        sk_tensors.get("model.final_input.norm.weight"),
        v_emb=v_emb_2d,
    )
    h_normed = _apply_rmsnorm(h_final, sk_tensors.get("model.norm.weight"))
    logits = None
    if lm_head_weight is not None:
        raw = torch.matmul(h_normed, lm_head_weight.float().T)
        logits = torch.tanh(raw / softcap) * softcap if softcap > 0.0 else raw
    if squeeze_t:
        return {
            "alpha_5": alpha_5[0],
            "h_final": h_final[0],
            "h_normed": h_normed[0],
            "logits": None if logits is None else logits[0],
        }
    return {"alpha_5": alpha_5, "h_final": h_final, "h_normed": h_normed, "logits": logits}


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


def compute_block_attn_res_and_sink_lens(
    bundle: Visit48SidecarBundle,
    *,
    clause_token_spans: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Extract `5`-tower `BlockAttnRes` weights, top-`16` RMS outlier trajectories,
    whitened `Visit-41` recurrence `R_{t, t'}`, and `L23` post-sink attention (separating
    Task Spec `clauses 0..1` from Harness Boilerplate `clauses 2+` when `> 2` clauses exist)."""
    import numpy as np
    import torch

    block_alpha = bundle.tensors["block_alpha"].float().cpu().numpy()
    token_to_token_mean = None
    sink_mass_by_head_tok = None
    span_mean = None
    harness_mean = None

    resolved_spans: list[tuple[int, int]] = []
    if clause_token_spans:
        resolved_spans = [(int(lo), int(hi)) for lo, hi in clause_token_spans if int(hi) > int(lo)]
    elif "clause_token_spans_json" in bundle.metadata:
        raw_sp = json.loads(bundle.metadata["clause_token_spans_json"])
        resolved_spans = [(int(lo), int(hi)) for lo, hi in raw_sp if int(hi) > int(lo)]

    if "l23_clause_attn" in bundle.tensors:
        l23_attn = bundle.tensors["l23_clause_attn"].float().cpu().numpy()
        sink_mass_by_head_tok = l23_attn[:, :, -1]
        token_to_token_mean = l23_attn[:, :, :-1].mean(axis=0)
        if resolved_spans:
            k_lim = token_to_token_mean.shape[-1]
            spec_slices = [
                token_to_token_mean[:, max(0, lo) : min(k_lim, hi)].sum(axis=-1)
                for lo, hi in resolved_spans[:2]
                if min(k_lim, hi) > max(0, lo)
            ]
            task_spec_m = np.sum(spec_slices, axis=0) if spec_slices else np.zeros((token_to_token_mean.shape[0],), dtype=np.float32)
            if len(resolved_spans) > 2:
                hb_slices = [
                    token_to_token_mean[:, max(0, lo) : min(k_lim, hi)].sum(axis=-1)
                    for lo, hi in resolved_spans[2:]
                    if min(k_lim, hi) > max(0, lo)
                ]
                harness_mean = (
                    np.sum(hb_slices, axis=0).astype(np.float32)
                    if hb_slices
                    else np.zeros((token_to_token_mean.shape[0],), dtype=np.float32)
                )
            span_mean = np.stack(
                [
                    task_spec_m.astype(np.float32),
                    np.zeros_like(task_spec_m, dtype=np.float32),
                    np.zeros_like(task_spec_m, dtype=np.float32),
                    sink_mass_by_head_tok.mean(axis=0).astype(np.float32),
                ],
                axis=-1,
            )

    if "global_gqa_span_attn" in bundle.tensors:
        spans = bundle.tensors["global_gqa_span_attn"][-1].float()
        observed = bundle.tensors.get("global_gqa_span_observed")
        if observed is not None:
            spans = spans.masked_fill(~observed[-1], float("nan"))
        if torch.isfinite(spans).any():
            span_mean = spans.nanmean(dim=0).cpu().numpy()
        if sink_mass_by_head_tok is None and torch.isfinite(spans[:, :, 3]).any():
            sink_mass_by_head_tok = spans[:, :, 3].cpu().numpy()
    if "global_gqa_harness_attn" in bundle.tensors:
        h_spans = bundle.tensors["global_gqa_harness_attn"][-1].float()
        h_obs = bundle.tensors.get("global_gqa_harness_observed")
        if h_obs is not None:
            h_spans = h_spans.masked_fill(~h_obs[-1], float("nan"))
        if torch.isfinite(h_spans).any():
            harness_mean = h_spans.nanmean(dim=0).cpu().numpy()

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
        "l23_harness_mean": harness_mean,
        "v41_recurrence_matrix": v41_rec["recurrence"],
        "v41_max_lag4_cos": v41_rec["max_lag4_cos"],
    }


@dataclass(frozen=True, slots=True)
class IntraEditEchopraxiaHinge:
    """Coordinate-free $w_t$ profile and intra-`Edit` (`old_string -> new_string`) hinge indices.

    Supports both named attribute access and 3-tuple unpacking:
    `old_peak_idx, delim_hinge_idx, new_top_indices = extract_intra_edit_echopraxia_hinge(...)`.
    """

    old_string_peak_idx: int | None
    new_string_delimiter_hinge_idx: int | None
    new_string_top_wt_indices: tuple[int, ...]
    w_t: Any
    entropies_v47: Any
    loop_work_v17_v41: Any
    outlier_coords: tuple[int, ...]
    is_edit_payload: bool
    old_string_token_indices: tuple[int, ...] = ()
    delimiter_token_indices: tuple[int, ...] = ()
    new_string_token_indices: tuple[int, ...] = ()

    def __iter__(self) -> Iterator[Any]:
        yield self.old_string_peak_idx
        yield self.new_string_delimiter_hinge_idx
        yield self.new_string_top_wt_indices


def compute_coordinate_free_locus_weights(
    states_48: Any,
    *,
    token_ids: Sequence[int] | None = None,
    visit_steps: Sequence[int] = tuple(range(48)),
    v47_entropies: Any | None = None,
    v47_logits: Any | None = None,
    lm_head_weight: Any | None = None,
    final_norm_weight: Any | None = None,
    softcap: float = INKLING_LOGIT_SOFTCAP,
    top_k_outliers: int = 16,
    outlier_coords: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute coordinate-free action-locus weight:
    `w_t = H(p_{v47, t}) * (1 - cos(P_{out^perp} h_{v41, t}, P_{out^perp} h_{v17, t}))`."""
    import torch
    import torch.nn.functional as F

    h_all = states_48.float()
    if h_all.ndim != 3:
        raise ValueError(f"Expected 3D [V, T, D] states tensor, got shape {tuple(h_all.shape)}")
    n_v, n_t, d_model = int(h_all.shape[0]), int(h_all.shape[1]), int(h_all.shape[2])
    steps = tuple(int(s) for s in visit_steps) if len(visit_steps) == n_v else tuple(range(n_v))
    step_to_row = {s: idx for idx, s in enumerate(steps)}
    for req_v in (17, 41, 47):
        if req_v not in step_to_row:
            raise ValueError(f"compute_coordinate_free_locus_weights requires visit {req_v} in {steps}")

    if outlier_coords is not None:
        scrub_ids = sorted({int(c) for c in outlier_coords if 0 <= int(c) < d_model})
    else:
        k_out = min(max(0, int(top_k_outliers)), max(0, d_model - 1))
        if k_out > 0 and n_t > 0:
            coord_rms = torch.sqrt(h_all.pow(2).mean(dim=(0, 1)) + 1e-12)
            scrub_set = {int(i) for i in torch.topk(coord_rms, k=k_out, dim=-1).indices.tolist()}
            for c_clk in CLOCK4_COORDS:
                if c_clk < d_model and len(scrub_set) < d_model - 1:
                    scrub_set.add(c_clk)
            scrub_ids = sorted(scrub_set)
        else:
            scrub_ids = []

    h17 = h_all[step_to_row[17]].clone()
    h41 = h_all[step_to_row[41]].clone()
    if scrub_ids:
        idx_t = torch.tensor(scrub_ids, dtype=torch.long, device=h_all.device)
        h17.index_fill_(-1, idx_t, 0.0)
        h41.index_fill_(-1, idx_t, 0.0)

    cos_17_41 = (F.normalize(h41, dim=-1, eps=1e-8) * F.normalize(h17, dim=-1, eps=1e-8)).sum(dim=-1).clamp(-1.0, 1.0)
    loop_work = (1.0 - cos_17_41).clamp_min(0.0)

    if v47_entropies is not None:
        ent = torch.as_tensor(v47_entropies, dtype=torch.float32, device=h_all.device).reshape(n_t).clamp_min(0.0)
    else:
        logits_t: torch.Tensor | None = None
        if v47_logits is not None:
            logits_t = torch.as_tensor(v47_logits, dtype=torch.float32, device=h_all.device)
        elif lm_head_weight is not None:
            h47_n = _apply_rmsnorm(h_all[step_to_row[47]], final_norm_weight)
            raw_l = torch.matmul(h47_n, lm_head_weight.to(device=h_all.device, dtype=torch.float32).T)
            logits_t = torch.tanh(raw_l / softcap) * softcap if softcap > 0.0 else raw_l
        if logits_t is not None:
            probs = F.softmax(logits_t, dim=-1)
            ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1).clamp_min(0.0)
        else:
            ent = torch.ones((n_t,), dtype=torch.float32, device=h_all.device)
            if token_ids is not None and len(token_ids) == n_t:
                isa_mask = torch.tensor(
                    [int(tid) >= INKLING_NATURAL_VOCAB_LIMIT for tid in token_ids],
                    dtype=torch.bool,
                    device=h_all.device,
                )
                ent = ent.masked_fill(isa_mask, 0.0)

    w_t = (ent * loop_work).to(torch.float32)
    return {
        "w_t": w_t,
        "entropies_v47": ent,
        "loop_work_v17_v41": loop_work,
        "outlier_coords": tuple(scrub_ids),
    }


def _scan_json_string_after_key(text: str, key: str, start: int = 0) -> tuple[int, int, int, int] | None:
    needle = f'"{key}"'
    pos = start
    n_len = len(text)
    while True:
        k_idx = text.find(needle, pos)
        if k_idx < 0:
            return None
        cur = k_idx + len(needle)
        while cur < n_len and text[cur] in " \t\r\n":
            cur += 1
        if cur >= n_len or text[cur] != ":":
            pos = k_idx + len(needle)
            continue
        cur += 1
        while cur < n_len and text[cur] in " \t\r\n":
            cur += 1
        if cur >= n_len or text[cur] != '"':
            pos = cur
            continue
        val_lo = cur + 1
        i = val_lo
        while i < n_len:
            ch = text[i]
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                return k_idx, val_lo, i, i + 1
            i += 1
        return k_idx, val_lo, n_len, n_len


def extract_intra_edit_echopraxia_hinge(
    token_ids: Sequence[int],
    token_strings: Sequence[str],
    states_48: Any,
    *,
    visit_steps: Sequence[int] = tuple(range(48)),
    v47_entropies: Any | None = None,
    v47_logits: Any | None = None,
    lm_head_weight: Any | None = None,
    final_norm_weight: Any | None = None,
    top_k_new_string: int = 5,
    top_k_outliers: int = 16,
    outlier_coords: Sequence[int] | None = None,
) -> IntraEditEchopraxiaHinge:
    """Compute coordinate-free $w_t$ and pinpoint the Intra-`Edit` Echopraxia Hinge
    `(old_string_peak_idx, new_string_delimiter_hinge_idx, new_string_top_wt_indices)`
    right across `'", "new_string": "'`."""
    if isinstance(states_48, Visit48SidecarBundle):
        bundle = states_48
        if not token_ids:
            token_ids = bundle.token_ids
        if not token_strings:
            token_strings = bundle.token_pieces
        visit_steps = bundle.visit_steps
        if v47_logits is None and "coda_top_logits" in bundle.tensors and bundle.coda_lens_mode != "unavailable_no_skeleton":
            s_map = {s: idx for idx, s in enumerate(bundle.visit_steps)}
            if 47 in s_map:
                v47_logits = bundle.tensors["coda_top_logits"][s_map[47]]
        if outlier_coords is None and "outlier_rms_topk_coords" in bundle.tensors:
            outlier_coords = bundle.tensors["outlier_rms_topk_coords"].tolist()
        states_tensor = bundle.tensors["hidden_48"]
    else:
        states_tensor = states_48

    n_toks = len(token_ids)
    if len(token_strings) != n_toks:
        raise ValueError(f"token_strings length ({len(token_strings)}) != token_ids length ({n_toks})")

    wt_info = compute_coordinate_free_locus_weights(
        states_tensor,
        token_ids=token_ids,
        visit_steps=visit_steps,
        v47_entropies=v47_entropies,
        v47_logits=v47_logits,
        lm_head_weight=lm_head_weight,
        final_norm_weight=final_norm_weight,
        top_k_outliers=top_k_outliers,
        outlier_coords=outlier_coords,
    )
    w_t = wt_info["w_t"]
    wt_list = [float(x) for x in w_t.detach().cpu().tolist()]

    tok_char_spans: list[tuple[int, int]] = []
    pieces_acc: list[str] = []
    char_cursor = 0
    payload_tok_start = 0
    edit_isa_tids = {
        CHANNEL_ISA_TOKEN_IDS["edit"],
        CHANNEL_ISA_TOKEN_IDS["invoke_tool_json"],
        200_009,  # <|end_thinking|>
    }
    for idx_t, (tid, piece) in enumerate(zip(token_ids, token_strings)):
        s_piece = str(piece)
        lo_c = char_cursor
        hi_c = lo_c + len(s_piece)
        tok_char_spans.append((lo_c, hi_c))
        pieces_acc.append(s_piece)
        char_cursor = hi_c
        if int(tid) in edit_isa_tids or "<|end_thinking|>" in s_piece or "<|invoke_edit|>" in s_piece:
            payload_tok_start = idx_t + 1

    full_text = "".join(pieces_acc)
    search_char_lo = tok_char_spans[payload_tok_start][0] if payload_tok_start < n_toks else 0

    best_pair: tuple[tuple[int, int, int, int], tuple[int, int, int, int]] | None = None
    for start_c in (search_char_lo, 0) if search_char_lo > 0 else (0,):
        cur_c = start_c
        while True:
            old_m = _scan_json_string_after_key(full_text, "old_string", cur_c)
            if old_m is None:
                break
            new_m = _scan_json_string_after_key(full_text, "new_string", old_m[2])
            if new_m is not None:
                best_pair = (old_m, new_m)
                cur_c = new_m[2]
            else:
                cur_c = old_m[2] + 1
        if best_pair is not None:
            break

    if best_pair is None:
        return IntraEditEchopraxiaHinge(
            old_string_peak_idx=None,
            new_string_delimiter_hinge_idx=None,
            new_string_top_wt_indices=(),
            w_t=w_t,
            entropies_v47=wt_info["entropies_v47"],
            loop_work_v17_v41=wt_info["loop_work_v17_v41"],
            outlier_coords=wt_info["outlier_coords"],
            is_edit_payload=False,
        )

    (_, old_lo, old_hi, _), (_, new_lo, new_hi, _) = best_pair
    delim_lo, delim_hi = old_hi, new_lo

    old_toks = tuple(
        t for t, (c_lo, c_hi) in enumerate(tok_char_spans) if c_hi > old_lo and c_lo < old_hi
    )
    pure_delim_toks = [
        t for t, (c_lo, c_hi) in enumerate(tok_char_spans) if c_hi > delim_lo and c_hi <= delim_hi
    ]
    overlap_delim_toks = [
        t for t, (c_lo, c_hi) in enumerate(tok_char_spans) if c_hi > delim_lo and c_lo < delim_hi
    ]
    delim_toks = tuple(pure_delim_toks if pure_delim_toks else overlap_delim_toks)
    hinge_idx = int(delim_toks[-1]) if delim_toks else None

    strict_new_toks = [
        t
        for t, (c_lo, c_hi) in enumerate(tok_char_spans)
        if c_hi > new_lo and c_lo < new_hi and (hinge_idx is None or t > hinge_idx)
    ]
    if not strict_new_toks:
        strict_new_toks = [
            t for t, (c_lo, c_hi) in enumerate(tok_char_spans) if c_hi > new_lo and c_lo < new_hi
        ]
    new_toks = tuple(strict_new_toks)

    old_peak = max(old_toks, key=lambda idx: (wt_list[idx], -idx)) if old_toks else None
    k_top = max(1, int(top_k_new_string))
    ranked_new = tuple(sorted(new_toks, key=lambda idx: (-wt_list[idx], idx))[:k_top])

    return IntraEditEchopraxiaHinge(
        old_string_peak_idx=old_peak,
        new_string_delimiter_hinge_idx=hinge_idx,
        new_string_top_wt_indices=ranked_new,
        w_t=w_t,
        entropies_v47=wt_info["entropies_v47"],
        loop_work_v17_v41=wt_info["loop_work_v17_v41"],
        outlier_coords=wt_info["outlier_coords"],
        is_edit_payload=True,
        old_string_token_indices=old_toks,
        delimiter_token_indices=delim_toks,
        new_string_token_indices=new_toks,
    )
