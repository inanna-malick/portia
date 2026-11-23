"""Numerical `48`-visit X-ray lens projections (`Patchscopes + DLA`, `Loop-Visit Drift + MessageGate`, `MoE Jaccard + AtP*`, `5-Tower BlockAttnRes + L23 Sink`)."""
from __future__ import annotations

from typing import Any

from worker_common.banks import visit_step_to_coord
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


def compute_patchscopes_and_dla_lens(
    bundle: Visit48SidecarBundle,
    *,
    unembed_weight: Any | None = None,
) -> dict[str, Any]:
    """Project `48`-visit logit-lens top-1 margins and sublayer `Attn` vs `MoE` DLA."""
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

    return {
        "visit_labels": _visit_labels(bundle.visit_steps),
        "token_labels": [p.replace("\n", "\\n")[:12] for p in bundle.token_pieces],
        "margin_grid": margin_grid,
        "top1_ids": top1_ids,
        "dla_attn_48": dla_attn.cpu().numpy(),
        "dla_mlp_48": dla_mlp.cpu().numpy(),
        "final_token_dla_attn": dla_attn[:, -1].cpu().numpy() if dla_attn.shape[1] > 0 else dla_attn.cpu().numpy(),
        "final_token_dla_mlp": dla_mlp[:, -1].cpu().numpy() if dla_mlp.shape[1] > 0 else dla_mlp.cpu().numpy(),
    }


def compute_loop_visit_drift_and_message_gate_lens(bundle: Visit48SidecarBundle) -> dict[str, Any]:
    """Compute step-to-step cosine drift and `pass0 -> pass1 -> pass2` `MessageGate` injection norms."""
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

    return {
        "visit_labels": _visit_labels(bundle.visit_steps),
        "token_labels": [p.replace("\n", "\\n")[:12] for p in bundle.token_pieces],
        "step_cosine_drift": step_cos_drift.cpu().numpy(),
        "loop_pass_drift": loop_pass_drift.cpu().numpy(),
        "msg_gate_norms": msg_norms.cpu().numpy(),
        "msg_gate_total_norm": msg_norms.norm(dim=-1).cpu().numpy(),
    }


def compute_moe_router_jaccard_and_atp_lens(
    bundle: Visit48SidecarBundle,
    *,
    sibling_fail_bundle: Visit48SidecarBundle | None = None,
) -> dict[str, Any]:
    """Compute MoE top-k expert Jaccard overlap across loop passes (or vs sibling fail) and `AtP*`."""
    import numpy as np

    topk_idx = bundle.tensors["router_topk_idx"].cpu().numpy()
    tau8 = bundle.tensors["router_tau8_48"].float().cpu().numpy()
    atp = bundle.tensors["atp_visit_48"].float().cpu().numpy()
    n_visits, n_toks, _ = topk_idx.shape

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
        "token_labels": [p.replace("\n", "\\n")[:12] for p in bundle.token_pieces],
        "comparison_mode": comparison_mode,
        "jaccard_grid": jaccard_grid,
        "router_entropy_grid": entropy,
        "atp_visit_48": atp,
    }


def compute_block_attn_res_and_sink_lens(bundle: Visit48SidecarBundle) -> dict[str, Any]:
    """Extract `5`-tower `BlockAttentionResidual` convex weights and `L23` attention sink mass."""
    block_alpha = bundle.tensors["block_alpha"].float().cpu().numpy()
    l23_attn = bundle.tensors["l23_clause_attn"].float().cpu().numpy()
    sink_mass_by_head_tok = l23_attn[:, :, -1]
    token_to_token_mean = l23_attn[:, :, :-1].mean(axis=0)

    return {
        "visit_labels": _visit_labels(bundle.visit_steps),
        "token_labels": [p.replace("\n", "\\n")[:12] for p in bundle.token_pieces],
        "block_alpha": block_alpha,
        "block_alpha_mean_over_tokens": block_alpha.mean(axis=1),
        "l23_sink_by_head_token": sink_mass_by_head_tok,
        "l23_token_attn_mean": token_to_token_mean,
    }
