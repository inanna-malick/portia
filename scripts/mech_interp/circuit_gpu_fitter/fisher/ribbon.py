"""Compile coaxial ribbon bridges and submerged GQA habit eyelids."""
from __future__ import annotations

from .. import fisher as _pkg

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


def _auxiliary_pair_gram(meta, tensors, layer, width, stages, contrasts, fit_worlds, excluded_pairs):
    gram, stage_pairs = _pkg.compute_trajectory_pair_midpoint_gram(stages, width, contrasts)
    diagnostics = {}
    sibling_gram, _ = _pkg.fit_sibling_pair_g_pair_whitener(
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
    analyzer = HeadAndPatchscopeAnalyzer(model=model, tokenizer=tokenizer)
    result_id = analyzer._resolve_single_token_id(" RESULT")
    scores, samples = {}, []
    for bank in terminal_modes:
        if bank not in arms:
            continue
        _, tape = arms[bank]
        stop = tape.cursor("router") + 1
        ids = list(tape.ids[:stop])
        text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        candidate = " READ" if bank == "ModePayload:Result" else " ABSTAIN"
        report = analyzer.compute_full_head_and_source_attribution(
            text, token_pos=stop - 1, input_ids_override=ids,
            cand_a_id=analyzer._resolve_single_token_id(candidate), cand_b_id=result_id,
            target_neuron_layer=dst_layer, target_neuron_col=0,
        )
        if not report["gqa_heads"]:
            raise ValueError(f"{tape.fixture}: operational replay returned no GQA head attribution")
        for head in report["gqa_heads"]:
            key = (int(head.layer), int(head.head_idx))
            value = float(head.head_dla)
            if not _pkg.np.isfinite(value):
                raise ValueError(f"{tape.fixture}: non-finite DLA for head {key}")
            scores[key] = scores.get(key, 0.0) + (value if candidate == " READ" else 0.45 * max(0.0, value))
        samples.append({"fixture": tape.fixture, "world_id": tape.world_id, "prior_bank": bank,
                        "router_token_position": stop - 1, "candidate": candidate.strip()})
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
