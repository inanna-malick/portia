"""Numerical `48`-visit X-ray lens projections:
1. Goodfire Block-4 `Coda-Lens` + `FirstUnforcedLocus` (`B_choice`) + Sublayer `DLA`,
2. Stepwise Residual Cosine Drift + `4`-Channel `MessageGate` (`[3, T, 4]` & cross-loop `beta_2/beta_3`),
3. MoE Expert Jaccard + Visit `AtP*` + Sidecar `pass_scale` Attribution,
4. `5`-Tower `BlockAttnRes` + Top-`16` RMS Outliers + `L23` Post-Sink Clause Attention."""
from __future__ import annotations

from typing import Any

from worker_common.banks import visit_step_to_coord
from worker_common.grammar import INKLING_NATURAL_VOCAB_LIMIT, GrammarCache

from .sidecar_schema import Visit48SidecarBundle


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
        if len(cleaned) > 12:
            cleaned = cleaned[:11] + "~"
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
        matcher = GrammarCache(ll_tokenizer=ll_tokenizer).acquire_matcher(grammar_spec)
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
    sibling_fail_bundle: Visit48SidecarBundle | None = None,
    grammar_spec: dict[str, Any] | str | None = None,
    ll_tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Project `48`-visit Goodfire Block-4 `Coda-Lens` top-1 margins, `FirstUnforcedLocus`, and sublayer DLA."""
    import torch

    top_logits = bundle.tensors["coda_top_logits"].float()
    top_ids = bundle.tensors["coda_top_ids"].long()
    dla_attn = bundle.tensors["dla_attn_48"].float()
    dla_mlp = bundle.tensors["dla_mlp_48"].float()

    if unembed_weight is not None and unembed_weight.ndim == 2:
        hidden = bundle.tensors["hidden_48"].float()
        rms = torch.rsqrt(hidden.square().mean(dim=-1, keepdim=True) + 1e-6)
        proj = (hidden * rms) @ unembed_weight.float().T
        k_eff = min(2, int(proj.shape[-1]))
        vals, idxs = torch.topk(proj, k=k_eff, dim=-1)
        margin_grid = (vals[..., 0] - vals[..., 1] if k_eff > 1 else vals[..., 0]).cpu().numpy()
        top1_ids = idxs[..., 0].cpu().numpy()
    else:
        k_eff = int(top_logits.shape[-1])
        margin_grid = (
            (top_logits[..., 0] - top_logits[..., 1]) if k_eff > 1 else top_logits[..., 0]
        ).cpu().numpy()
        top1_ids = top_ids[..., 0].cpu().numpy()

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
        "margin_grid": margin_grid,
        "top1_ids": top1_ids,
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
    """Compute step-to-step cosine drift, `[3, T, 4]` `MessageGate` norms, and cross-loop `beta_2/beta_3`."""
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
    for loop_offset in range(12):
        s0, s1, s2 = 6 + loop_offset, 18 + loop_offset, 30 + loop_offset
        if s0 in step_to_row and s1 in step_to_row:
            c01 = (normed[step_to_row[s1]] * normed[step_to_row[s0]]).sum(dim=-1).clamp(-1.0, 1.0)
            loop_pass_drift[loop_offset, 0] = 1.0 - c01
        if s1 in step_to_row and s2 in step_to_row:
            c12 = (normed[step_to_row[s2]] * normed[step_to_row[s1]]).sum(dim=-1).clamp(-1.0, 1.0)
            loop_pass_drift[loop_offset, 1] = 1.0 - c12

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
        "msg_gate_norms": msg_norms.cpu().numpy(),
        "msg_gate_total_norm": msg_norms.norm(dim=-1).cpu().numpy(),
        "msg_gate_loop3": msg_loop3.cpu().numpy(),
        "msg_beta23": msg_beta23.cpu().numpy(),
        "msg_beta3_mean_over_tokens": msg_beta23[..., 1].mean(dim=1).cpu().numpy(),
    }


def compute_moe_router_jaccard_and_atp_lens(
    bundle: Visit48SidecarBundle,
    *,
    sibling_fail_bundle: Visit48SidecarBundle | None = None,
) -> dict[str, Any]:
    """Compute MoE top-k expert Jaccard overlap, visit `AtP*`, and sidecar `pass_scale` attribution."""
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
    }


def compute_block_attn_res_and_sink_lens(bundle: Visit48SidecarBundle) -> dict[str, Any]:
    """Extract `5`-tower `BlockAttnRes` weights, top-`16` RMS outlier trajectories, and `L23` post-sink attention."""
    import torch

    block_alpha = bundle.tensors["block_alpha"].float().cpu().numpy()
    l23_attn = bundle.tensors["l23_clause_attn"].float().cpu().numpy()
    sink_mass_by_head_tok = l23_attn[:, :, -1]
    token_to_token_mean = l23_attn[:, :, :-1].mean(axis=0)

    if "outlier_rms_topk_traj" in bundle.tensors and "outlier_rms_topk_coords" in bundle.tensors:
        outlier_coords = bundle.tensors["outlier_rms_topk_coords"].long().cpu().numpy()
        outlier_traj = bundle.tensors["outlier_rms_topk_traj"].float()
    else:
        hidden = bundle.tensors["hidden_48"].float()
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
        "l23_sink_by_head_token": sink_mass_by_head_token if (sink_mass_by_head_token := sink_mass_by_head_tok) is not None else sink_mass_by_head_tok,
        "l23_token_attn_mean": token_to_token_mean,
    }
