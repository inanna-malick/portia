"""Compile coaxial ribbon bridges and submerged GQA habit eyelids."""
from __future__ import annotations

from .. import fisher as _pkg
from .capture import _fit_sibling_pair_indices

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


def _extract_top_vocab_basis(
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    d: int,
    top_k: int = 96,
    *,
    model: Optional[nn.Module] = None,
) -> torch.Tensor:
    if "geometry.vocab_top_k_eigvecs" in tensors:
        V = tensors["geometry.vocab_top_k_eigvecs"].float()
        return V[: min(top_k, V.shape[0])]
    geom = meta.get("compiler_weight_geometry") or {}
    inline_v = geom.get("vocab_top_k_eigvecs")
    if inline_v:
        V = _pkg.torch.tensor(inline_v, dtype=_pkg.torch.float32)
        return V[: min(top_k, V.shape[0])]
    named = geom.get("named_token_unembeddings") or {}
    norm_w = _pkg._resolve_final_norm_scale(geom, d, meta=meta, model=model)
    if named:
        mat = _pkg.torch.stack([_pkg.torch.tensor(v, dtype=_pkg.torch.float32) * norm_w for v in named.values()], dim=0)
        _, _, Vh = _pkg.torch.linalg.svd(mat, full_matrices=False)
        return Vh[: min(top_k, Vh.shape[0])]
    return _pkg.torch.zeros((0, d), dtype=_pkg.torch.float32)


def fit_sibling_pair_g_pair_whitener(
    tensors: Dict[str, torch.Tensor],
    layer: int,
    d: int,
    *, fit_trajs: set[int] | None = None, meta: dict | None = None, diagnostics: dict | None = None,
    excluded_pairs: Sequence[int] | set[int] = (),
) -> Tuple[Optional[torch.Tensor], int]:
    """Compute `G_pair = sum_p w_p d_p d_p^T` from `sibling_pairs.post_pos_mean.<L>` & `post_neg_mean.<L>` sidecar keys."""
    pos_k, neg_k = f"sibling_pairs.post_pos_mean.{layer}", f"sibling_pairs.post_neg_mean.{layer}"
    if pos_k not in tensors or neg_k not in tensors:
        if diagnostics is not None:
            diagnostics.update(status="absent", total_pairs=0, used_pairs=0)
        return None, 0
    pos_m, neg_m = tensors[pos_k].float(), tensors[neg_k].float()
    if pos_m.ndim != 2 or neg_m.shape != pos_m.shape or int(pos_m.shape[1]) != int(d):
        raise ValueError(
            f"Malformed sibling_pairs midpoint tensors for layer {layer}: pos={tuple(pos_m.shape)}, neg={tuple(neg_m.shape)}, d={d}"
        )
    n_pairs = int(pos_m.shape[0])
    keep, used = _fit_sibling_pair_indices(tensors, meta, n_pairs, fit_trajs, diagnostics, excluded_pairs)
    if not used:
        return (_pkg.torch.zeros((d, d)) if fit_trajs is None else None), 0
    w_t = tensors.get("sibling_pairs.world_weights")
    if w_t is not None and w_t.numel() != n_pairs:
        raise ValueError("sibling_pairs.world_weights must align with the pair rows")
    g_res = _pkg.compute_sibling_pair_midpoint_gram(
        pos_m[keep], neg_m[keep], world_weights=w_t.reshape(-1)[keep].float() if w_t is not None else None,
    )
    return g_res["g_pair"].to(dtype=_pkg.torch.float32), used


def compute_trajectory_pair_midpoint_gram(
    traj_means: Dict[int, Dict[str, torch.Tensor]],
    d: int,
    protected_contrast_pairs: Sequence[Sequence[str]],
) -> Tuple[torch.Tensor, int]:
    rule_global_means: Dict[str, torch.Tensor] = {}
    all_rules = sorted({rid for stages in traj_means.values() for rid in stages})
    for r in all_rules:
        r_rows = [stages[r].double() for stages in traj_means.values() if r in stages]
        if r_rows:
            rule_global_means[r] = _pkg.torch.stack(r_rows, dim=0).mean(dim=0)

    contrast_vecs: List[torch.Tensor] = []
    for pair in protected_contrast_pairs:
        if len(pair) == 2 and pair[0] in rule_global_means and pair[1] in rule_global_means:
            diff = rule_global_means[pair[0]] - rule_global_means[pair[1]]
            if float(diff.norm().item()) > 1e-6:
                contrast_vecs.append(diff / diff.norm())

    Q_intent = _pkg.torch.linalg.qr(_pkg.torch.stack(contrast_vecs, dim=1))[0] if contrast_vecs else None

    G_pair = _pkg.torch.zeros((d, d), dtype=_pkg.torch.float64)
    n_pairs_used = 0
    for i in range(len(all_rules)):
        ra = all_rules[i]
        for j in range(i + 1, len(all_rules)):
            rb = all_rules[j]
            shared = [
                0.5 * (stages[ra] + stages[rb]).double()
                for stages in traj_means.values()
                if ra in stages and rb in stages
            ]
            if len(shared) >= 2:
                M = _pkg.torch.stack(shared, dim=0)
                Mc = M - M.mean(dim=0, keepdim=True)
                if Q_intent is not None:
                    Mc = Mc - (Mc @ Q_intent) @ Q_intent.T
                G_pair += (Mc.T @ Mc) / float(len(shared))
                n_pairs_used += 1

    return G_pair, n_pairs_used


def _auxiliary_pair_gram(meta, tensors, layer, width, stages, contrasts, fit_worlds, excluded_pairs):
    gram, stage_pairs = compute_trajectory_pair_midpoint_gram(stages, width, contrasts)
    diagnostics = {}
    sibling_gram, _ = fit_sibling_pair_g_pair_whitener(
        tensors, layer, width, fit_trajs=fit_worlds, meta=meta,
        diagnostics=diagnostics, excluded_pairs=excluded_pairs,
    )
    if sibling_gram is not None:
        gram = gram + sibling_gram
    return gram, stage_pairs, diagnostics


def _operational_habit_head_dla(meta, tokenizer, model, fit_worlds, fit_rows, dst_layer):
    """Measure stock-checkpoint head attribution at actual warm Result decisions."""
    from ...scopes.head_and_patchscope import HeadAndPatchscopeAnalyzer
    from ...sql_organs.operational_replay import load_operational_tapes

    if "operational_tape" not in meta:
        return {}, {"source": "analytic_geometry", "reason": "archive_without_operational_tape"}
    if tokenizer is None:
        raise ValueError("operational habit attribution requires the checkpoint tokenizer")

    # Each contrast uses one fit trajectory. Choose by length and stable identity
    # before running any model attribution. Preserve missing arms in the receipt.
    arms = {}
    terminal_modes = ("ModePayload:Result", "ModePayload:Abstain")
    for tape in load_operational_tapes(meta, tokenizer):
        decision = tape.decision
        if (decision["entry"] != "warm" or decision["expected_mode"] != "Result"
                or decision["positive_router_row"] not in fit_rows
                or (fit_worlds is not None and tape.world_id not in fit_worlds)):
            continue
        history = tape.spans[:tape.history_size]
        terminal = next((i for i in reversed(range(len(history))) if history[i].bank in terminal_modes), None)
        if terminal is None or not any(i > terminal for i in tape.observations):
            continue
        mode = history[terminal].bank
        rank = (tape.cursor("router"), tape.fixture)
        if mode not in arms or rank < arms[mode][0]:
            arms[mode] = (rank, tape)

    missing = [bank for bank in terminal_modes if bank not in arms]
    if not arms:
        return {}, {"source": "analytic_geometry", "reason": "no_warm_fit_result_with_prior_terminal",
                    "missing_prior_banks": missing}
    from portia_schemas.sql_modes import MODE_WIRE, require_mode_token_id

    analyzer = HeadAndPatchscopeAnalyzer(model=model, tokenizer=tokenizer)
    vocab_size = int(analyzer.w_u_eff.shape[0])
    result_id = require_mode_token_id(tokenizer, "Result", vocab_size)
    scores, samples = {}, []
    for bank in terminal_modes:
        if bank not in arms:
            continue
        _, tape = arms[bank]
        stop = tape.cursor("router") + 1
        ids = list(tape.ids[:stop])
        text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        candidate = "Read" if bank == "ModePayload:Result" else "Abstain"
        report = analyzer.compute_full_head_and_source_attribution(
            text, token_pos=stop - 1, input_ids_override=ids,
            cand_a_id=require_mode_token_id(tokenizer, candidate, vocab_size), cand_b_id=result_id,
            target_neuron_layer=dst_layer, target_neuron_col=0,
        )
        if not report["gqa_heads"]:
            raise ValueError(f"{tape.fixture}: operational replay returned no GQA head attribution")
        for head in report["gqa_heads"]:
            key = (int(head.layer), int(head.head_idx))
            value = float(head.head_dla)
            if not _pkg.np.isfinite(value):
                raise ValueError(f"{tape.fixture}: non-finite DLA for head {key}")
            scores[key] = scores.get(key, 0.0) + (value if candidate == "Read" else 0.45 * max(0.0, value))
        samples.append({"fixture": tape.fixture, "world_id": tape.world_id, "prior_bank": bank,
                        "router_token_position": stop - 1, "candidate": MODE_WIRE[candidate]})
    return scores, {"source": "recorded_fit_tapes", "samples": samples, "missing_prior_banks": missing}


def _stage_carry_deltas(stages):
    for stage, reference in (
        ("R10_result_after_verify", "R4_result_readonly_answer"),
        ("R5_abstain_zero_rows", "R4_result_readonly_answer"),
        ("R7a_abstain_fk_restrict", "R4_result_readonly_answer"),
        ("R7c_abstain_readonly_session", "R4_result_readonly_answer"),
        ("R7d_abstain_policy_hold", "R8a_write_target_row"),
        ("R8b_write_after_operator_revise", "R8a_write_target_row"),
    ):
        if stage in stages and reference in stages:
            yield stage, stages[stage].float() - stages[reference].float()


def _guarded_carry_gate(rule, gate, positives, negatives, carry, *, eye_dir=None):
    if not carry.numel() or rule not in (
        'R0_chitchat_ask', 'R3b_read_on_followup_prompt', 'R4_result_readonly_answer',
        'R6_ask_ambiguous_candidates', 'R5_abstain_zero_rows', 'R7a_abstain_fk_restrict',
        'R7c_abstain_readonly_session', 'R7d_abstain_policy_hold', 'R8b_write_after_operator_revise',
    ):
        return gate
    centroid = _pkg.F.normalize(positives.double().mean(dim=0), dim=0)
    rows = carry.double()
    perp = rows - (rows @ centroid).unsqueeze(1) * centroid
    _, singular, right = torch.linalg.svd(perp, full_matrices=False)
    cutoff = max(1e-3 * singular[0].item(), torch.finfo(carry.dtype).eps * max(perp.shape) * rows.norm().item())
    basis = right[singular > cutoff]
    if not basis.numel():
        return gate
    orth = (gate.double() - basis.T @ (basis @ gate.double())).to(gate.dtype)
    before, after = (positives.float() @ gate).mean(), (positives.float() @ orth).mean()
    if not (orth.norm() > 0.35 * gate.norm() and before > 0.5 and after > 0.5):
        return gate
    candidate = orth * (before / after)
    if eye_dir is not None and not torch.dot(candidate, eye_dir) >= 0:
        return gate
    blocks = [block for block in negatives if block.shape[0]]
    if blocks:
        check = torch.cat(blocks).float()
        if (check @ candidate).max().item() > max(-1.8, (check @ gate).max().item() + 1.2):
            return gate
    return candidate
