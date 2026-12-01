"""Bidirectional donor activation swap verifier (`ASTRA_ADVISOR_GAP_REVIEW.md` §2)
separating early lexical filler divergence (`"Sure,"` / `"Let's"`) from causal decision forks."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from ..banks import _clone_past_key_values, classify_qwen_stop_token
from ..checkpoint import unwrap_text_backbone
from ..sampling import QwenSamplingVocabulary, sample_next_token


@dataclass(frozen=True, slots=True)
class CausalSwapArmResult:
    """Single intervention arm outcome on a fixed recipient prefix + hook-free KV continuation."""

    arm_name: str
    next_action_margin: float
    margin_shift_vs_stock: float
    next_action_argmax_id: int
    perturbation_l2_norm: float
    emitted_token_ids: tuple[int, ...]
    stop_reason: str
    raw_stop_token_id: int | None
    forced_first_action_tail_ids: tuple[int, ...]
    forced_tail_matches_stock: bool

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "arm_name": self.arm_name,
            "next_action_margin": self.next_action_margin,
            "margin_shift_vs_stock": self.margin_shift_vs_stock,
            "next_action_argmax_id": self.next_action_argmax_id,
            "perturbation_l2_norm": self.perturbation_l2_norm,
            "emitted_token_ids": list(self.emitted_token_ids),
            "stop_reason": self.stop_reason,
            "raw_stop_token_id": self.raw_stop_token_id,
            "forced_first_action_tail_ids": list(self.forced_first_action_tail_ids),
            "forced_tail_matches_stock": self.forced_tail_matches_stock,
        }


@dataclass(frozen=True, slots=True)
class DirectionalDonorSwapSummary:
    """Five-arm donor-swap table for one recipient direction (`A -> B` or `B -> A`)."""

    direction_label: str
    layer_idx: int
    action_window_positions: tuple[int, ...]
    filler_window_positions: tuple[int, ...]
    stock_state_repeatable_max_abs_diff: float
    arms: dict[str, CausalSwapArmResult]
    causal_selectivity_passed: bool

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "direction_label": self.direction_label,
            "layer_idx": self.layer_idx,
            "action_window_positions": list(self.action_window_positions),
            "filler_window_positions": list(self.filler_window_positions),
            "stock_state_repeatable_max_abs_diff": self.stock_state_repeatable_max_abs_diff,
            "arms": {k: v.to_wire_dict() for k, v in self.arms.items()},
            "causal_selectivity_passed": self.causal_selectivity_passed,
        }


def _action_margin(logits_1d: torch.Tensor, target_ids: Sequence[int], alt_ids: Sequence[int]) -> float:
    lf = logits_1d.detach().to(dtype=torch.float64)
    vocab = int(lf.shape[-1])
    t_valid = [int(i) for i in target_ids if 0 <= int(i) < vocab]
    a_valid = [int(i) for i in alt_ids if 0 <= int(i) < vocab]
    if not t_valid or not a_valid:
        raise ValueError("target_action_ids and alt_action_ids must be non-empty within vocab bounds")
    t_lse = torch.logsumexp(lf[t_valid], dim=0)
    a_lse = torch.logsumexp(lf[a_valid], dim=0)
    return float((t_lse - a_lse).item())


def _capture_layer_sequence(
    model: Any,
    token_ids: Sequence[int],
    layer_idx: int,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    """Run an unedited forward pass and return `(layer_seq [T, D], last_logits [V], past_key_values)`."""
    layers = unwrap_text_backbone(model).layers
    if not 0 <= int(layer_idx) < len(layers):
        raise ValueError(f"layer_idx {layer_idx} out of range 0..{len(layers)}")
    captured_box: list[torch.Tensor] = []

    def _cap_hook(_mod: Any, _inp: Any, out: Any) -> Any:
        t = out[0] if isinstance(out, tuple) else out
        captured_box.append(t[0].detach().clone())
        return out

    handle = layers[int(layer_idx)].register_forward_hook(_cap_hook)
    try:
        with torch.no_grad():
            inp = torch.tensor([[int(x) for x in token_ids]], dtype=torch.long, device=device)
            res = model(input_ids=inp, use_cache=True)
    finally:
        handle.remove()

    if not captured_box:
        raise RuntimeError(f"Layer {layer_idx} forward hook did not fire")
    return captured_box[-1], res.logits[0, -1].detach().clone(), res.past_key_values


def _decode_hook_free_from_state(
    model: Any,
    initial_logits: torch.Tensor,
    initial_pkv: Any,
    *,
    vocabulary: QwenSamplingVocabulary,
    max_new_tokens: int,
    stop_token_ids: frozenset[int],
    temperature: float,
    seed: int,
    device: torch.device,
) -> tuple[tuple[int, ...], str, int | None]:
    """Continue generation with zero forward hooks mounted, retaining treatment-produced KV/DeltaNet state."""
    pkv = _clone_past_key_values(initial_pkv)
    cur_logits = initial_logits.detach().float().clone()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & 0x7FFF_FFFF_FFFF_FFFF)
    emitted: list[int] = []
    raw_stop: int | None = None

    with torch.no_grad():
        for _ in range(max(0, int(max_new_tokens))):
            nxt = sample_next_token(
                vocabulary.mask_logits(cur_logits), temperature=0.0 if temperature <= 1e-8 else temperature,
                generator=gen, empty_error="no finite legal Qwen token",
            )
            emitted.append(nxt)
            if nxt in stop_token_ids:
                raw_stop = nxt
                break
            out = model(
                input_ids=torch.tensor([[nxt]], dtype=torch.long, device=device),
                past_key_values=pkv,
                use_cache=True,
            )
            pkv = out.past_key_values
            cur_logits = out.logits[0, -1].detach().float().clone()

    return tuple(emitted), classify_qwen_stop_token(raw_stop), raw_stop


def _forced_first_action_tail(
    model: Any,
    pkv_after_prefix: Any,
    forced_action_token_id: int,
    *,
    vocabulary: QwenSamplingVocabulary,
    max_tail_tokens: int,
    stop_token_ids: frozenset[int],
    device: torch.device,
) -> tuple[int, ...]:
    """Force the identical first action token on `pkv_after_prefix` (hook-free) and greedy-decode the tail."""
    pkv = _clone_past_key_values(pkv_after_prefix)
    with torch.no_grad():
        out = model(
            input_ids=torch.tensor([[int(forced_action_token_id)]], dtype=torch.long, device=device),
            past_key_values=pkv,
            use_cache=True,
        )
    tail_ids, _, _ = _decode_hook_free_from_state(
        model,
        out.logits[0, -1],
        out.past_key_values,
        vocabulary=vocabulary,
        max_new_tokens=max_tail_tokens,
        stop_token_ids=stop_token_ids,
        temperature=0.0,
        seed=0,
        device=device,
    )
    return tail_ids


def run_single_direction_donor_swap(
    model: Any,
    *,
    vocabulary: QwenSamplingVocabulary,
    direction_label: str,
    layer_idx: int,
    recipient_prefix_ids: Sequence[int],
    opposite_donor_prefix_ids: Sequence[int],
    same_action_donor_prefix_ids: Sequence[int],
    recipient_action_ids: Sequence[int],
    opposite_action_ids: Sequence[int],
    action_window_len: int = 1,
    filler_window_positions: Sequence[int] | None = None,
    max_continuation_tokens: int = 16,
    stop_token_ids: Sequence[int] = (151645, 151643, 151644),
    temperature: float = 0.0,
    seed: int = 20261126,
    alpha: float = 1.0,
    precaptured_opposite_donor_seq: Any = None,
    precaptured_same_donor_seq: Any = None,
) -> DirectionalDonorSwapSummary:
    """Execute the 5-arm donor-swap test on a fixed recipient prefix (`stock`, `opposite_action_donor`,
    `same_action_donor`, `filler_window_swap`, `equal_norm_random`)."""
    layers = unwrap_text_backbone(model).layers
    dev = next(model.parameters()).device
    rec_ids = [int(x) for x in recipient_prefix_ids]
    opp_ids = [int(x) for x in opposite_donor_prefix_ids]
    same_ids = [int(x) for x in same_action_donor_prefix_ids]
    if not rec_ids or not opp_ids or not same_ids:
        raise ValueError("All prefix token ID sequences must be non-empty")

    # 1. Verify deterministic repeatability of the unmodified recipient hidden state:
    rec_seq_1, stock_logits_1, stock_pkv_1 = _capture_layer_sequence(model, rec_ids, layer_idx, device=dev)
    rec_seq_2, _, _ = _capture_layer_sequence(model, rec_ids, layer_idx, device=dev)
    repeat_diff = float((rec_seq_1.float() - rec_seq_2.float()).abs().max().item())

    opp_seq = (
        precaptured_opposite_donor_seq
        if precaptured_opposite_donor_seq is not None
        else _capture_layer_sequence(model, opp_ids, layer_idx, device=dev)[0]
    )
    same_seq = (
        precaptured_same_donor_seq
        if precaptured_same_donor_seq is not None
        else _capture_layer_sequence(model, same_ids, layer_idx, device=dev)[0]
    )

    rec_len = len(rec_ids)
    w_len = max(1, min(int(action_window_len), rec_len, len(opp_ids), len(same_ids)))
    rec_action_pos = tuple(range(rec_len - w_len, rec_len))
    opp_action_pos = tuple(range(len(opp_ids) - w_len, len(opp_ids)))
    same_action_pos = tuple(range(len(same_ids) - w_len, len(same_ids)))

    if filler_window_positions is not None:
        filler_pos = tuple(int(p) for p in filler_window_positions if 0 <= int(p) < max(0, rec_len - w_len))
    else:
        max_fill_end = max(0, rec_len - w_len)
        filler_pos = tuple(range(0, min(w_len, max_fill_end)))

    stop_set = frozenset(int(x) for x in stop_token_ids)
    forced_tok = int(recipient_action_ids[0])

    # Stock baseline (zero intervention):
    stock_margin = _action_margin(stock_logits_1, opposite_action_ids, recipient_action_ids)
    stock_cont, stock_stop, stock_raw_stop = _decode_hook_free_from_state(
        model,
        stock_logits_1,
        stock_pkv_1,
        vocabulary=vocabulary,
        max_new_tokens=max_continuation_tokens,
        stop_token_ids=stop_set,
        temperature=temperature,
        seed=seed,
        device=dev,
    )
    stock_forced_tail = _forced_first_action_tail(
        model,
        stock_pkv_1,
        forced_tok,
        vocabulary=vocabulary,
        max_tail_tokens=min(8, max(1, max_continuation_tokens)),
        stop_token_ids=stop_set,
        device=dev,
    )

    arms: dict[str, CausalSwapArmResult] = {
        "stock": CausalSwapArmResult(
            arm_name="stock",
            next_action_margin=stock_margin,
            margin_shift_vs_stock=0.0,
            next_action_argmax_id=int(torch.argmax(vocabulary.mask_logits(stock_logits_1)).item()),
            perturbation_l2_norm=0.0,
            emitted_token_ids=stock_cont,
            stop_reason=stock_stop,
            raw_stop_token_id=stock_raw_stop,
            forced_first_action_tail_ids=stock_forced_tail,
            forced_tail_matches_stock=True,
        )
    }

    opp_deltas = [
        float(alpha) * (opp_seq[dp].float() - rec_seq_1[rp].float())
        for rp, dp in zip(rec_action_pos, opp_action_pos, strict=True)
    ]
    same_deltas = [
        float(alpha) * (same_seq[dp].float() - rec_seq_1[rp].float())
        for rp, dp in zip(rec_action_pos, same_action_pos, strict=True)
    ]

    rng = torch.Generator(device="cpu")
    rng.manual_seed((int(seed) ^ 0xA5A5_5A5A) & 0x7FFF_FFFF_FFFF_FFFF)
    rand_deltas: list[torch.Tensor] = []
    for d_vec in opp_deltas:
        target_norm = float(torch.linalg.vector_norm(d_vec).item())
        g = torch.randn((int(d_vec.shape[0]),), generator=rng, dtype=torch.float32)
        g_norm = float(torch.linalg.vector_norm(g).item())
        rand_deltas.append((g * (target_norm / max(g_norm, 1e-12))).to(device=dev))

    filler_deltas: list[torch.Tensor] = []
    for fp in filler_pos:
        donor_fp = min(fp, int(opp_seq.shape[0]) - 1)
        filler_deltas.append(float(alpha) * (opp_seq[donor_fp].float() - rec_seq_1[fp].float()))

    arm_specs: list[tuple[str, tuple[int, ...], list[torch.Tensor]]] = [
        ("opposite_action_donor", rec_action_pos, opp_deltas),
        ("same_action_donor", rec_action_pos, same_deltas),
        ("filler_window_swap", filler_pos, filler_deltas),
        ("equal_norm_random", rec_action_pos, rand_deltas),
    ]

    for arm_name, pos_tuple, delta_list in arm_specs:
        pert_sq = 0.0
        for dv in delta_list:
            pert_sq += float(dv.double().pow(2).sum().item())
        pert_l2 = pert_sq**0.5

        def _swap_hook(_mod: Any, _inp: Any, out: Any) -> Any:
            if not pos_tuple:
                return out
            t = out[0] if isinstance(out, tuple) else out
            tc = t.clone()
            for p_i, dv in zip(pos_tuple, delta_list, strict=True):
                if 0 <= p_i < int(tc.shape[1]):
                    tc[0, p_i] = (tc[0, p_i].float() + dv.to(device=tc.device, dtype=torch.float32)).to(tc.dtype)
            return (tc,) + out[1:] if isinstance(out, tuple) else tc

        handle = layers[int(layer_idx)].register_forward_hook(_swap_hook)
        try:
            with torch.no_grad():
                inp = torch.tensor([rec_ids], dtype=torch.long, device=dev)
                treated_out = model(input_ids=inp, use_cache=True)
                treated_logits = treated_out.logits[0, -1].detach().clone()
                treated_pkv = treated_out.past_key_values
        finally:
            handle.remove()

        # Hook is now removed: decode continuation and forced-first-action tail on treated KV!
        arm_margin = _action_margin(treated_logits, opposite_action_ids, recipient_action_ids)
        cont_ids, stop_r, raw_stop_id = _decode_hook_free_from_state(
            model,
            treated_logits,
            treated_pkv,
            vocabulary=vocabulary,
            max_new_tokens=max_continuation_tokens,
            stop_token_ids=stop_set,
            temperature=temperature,
            seed=seed,
            device=dev,
        )
        forced_tail = _forced_first_action_tail(
            model,
            treated_pkv,
            forced_tok,
            vocabulary=vocabulary,
            max_tail_tokens=min(8, max(1, max_continuation_tokens)),
            stop_token_ids=stop_set,
            device=dev,
        )
        arms[arm_name] = CausalSwapArmResult(
            arm_name=arm_name,
            next_action_margin=arm_margin,
            margin_shift_vs_stock=arm_margin - stock_margin,
            next_action_argmax_id=int(torch.argmax(vocabulary.mask_logits(treated_logits)).item()),
            perturbation_l2_norm=pert_l2,
            emitted_token_ids=cont_ids,
            stop_reason=stop_r,
            raw_stop_token_id=raw_stop_id,
            forced_first_action_tail_ids=forced_tail,
            forced_tail_matches_stock=(forced_tail == stock_forced_tail),
        )

    opp_res = arms["opposite_action_donor"]
    ctrl_max_shift = max(
        arms["same_action_donor"].margin_shift_vs_stock,
        arms["filler_window_swap"].margin_shift_vs_stock,
        arms["equal_norm_random"].margin_shift_vs_stock,
    )
    has_distinct_donor = (rec_ids != opp_ids) or (precaptured_opposite_donor_seq is not None)
    selectivity = (
        has_distinct_donor
        and stock_margin < 0.0
        and opp_res.next_action_margin > 0.0
        and opp_res.margin_shift_vs_stock > 0.0
        and opp_res.margin_shift_vs_stock > ctrl_max_shift + 1e-4
    )
    return DirectionalDonorSwapSummary(
        direction_label=direction_label,
        layer_idx=int(layer_idx),
        action_window_positions=rec_action_pos,
        filler_window_positions=filler_pos,
        stock_state_repeatable_max_abs_diff=repeat_diff,
        arms=arms,
        causal_selectivity_passed=selectivity,
    )


def run_bidirectional_donor_swap_verification(
    model: Any,
    *,
    vocabulary: QwenSamplingVocabulary,
    layer_idx: int,
    prefix_a_ids: Sequence[int],
    prefix_b_ids: Sequence[int],
    same_as_a_donor_ids: Sequence[int],
    same_as_b_donor_ids: Sequence[int],
    action_a_token_ids: Sequence[int],
    action_b_token_ids: Sequence[int],
    action_window_len: int = 1,
    filler_window_positions_a: Sequence[int] | None = None,
    filler_window_positions_b: Sequence[int] | None = None,
    max_continuation_tokens: int = 16,
    stop_token_ids: Sequence[int] = (151645, 151643, 151644),
    temperature: float = 0.0,
    seed: int = 20261126,
    alpha: float = 1.0,
    precaptured_donor_a_seq: Any = None,
    precaptured_donor_b_seq: Any = None,
    precaptured_same_as_a_seq: Any = None,
    precaptured_same_as_b_seq: Any = None,
) -> dict[str, Any]:
    """Run bidirectional (`A <- B` and `B <- A`) 5-arm causal fork verification (`Advisor Gap Review` §2)."""
    a_from_b = run_single_direction_donor_swap(
        model,
        vocabulary=vocabulary,
        direction_label="recipient_A_from_donor_B",
        layer_idx=layer_idx,
        recipient_prefix_ids=prefix_a_ids,
        opposite_donor_prefix_ids=prefix_b_ids,
        same_action_donor_prefix_ids=same_as_a_donor_ids,
        recipient_action_ids=action_a_token_ids,
        opposite_action_ids=action_b_token_ids,
        action_window_len=action_window_len,
        filler_window_positions=filler_window_positions_a,
        max_continuation_tokens=max_continuation_tokens,
        stop_token_ids=stop_token_ids,
        temperature=temperature,
        seed=seed,
        alpha=alpha,
        precaptured_opposite_donor_seq=precaptured_donor_b_seq,
        precaptured_same_donor_seq=precaptured_same_as_a_seq,
    )
    b_from_a = run_single_direction_donor_swap(
        model,
        vocabulary=vocabulary,
        direction_label="recipient_B_from_donor_A",
        layer_idx=layer_idx,
        recipient_prefix_ids=prefix_b_ids,
        opposite_donor_prefix_ids=prefix_a_ids,
        same_action_donor_prefix_ids=same_as_b_donor_ids,
        recipient_action_ids=action_b_token_ids,
        opposite_action_ids=action_a_token_ids,
        action_window_len=action_window_len,
        filler_window_positions=filler_window_positions_b,
        max_continuation_tokens=max_continuation_tokens,
        stop_token_ids=stop_token_ids,
        temperature=temperature,
        seed=seed + 1,
        alpha=alpha,
        precaptured_opposite_donor_seq=precaptured_donor_a_seq,
        precaptured_same_donor_seq=precaptured_same_as_b_seq,
    )
    verified = bool(a_from_b.causal_selectivity_passed and b_from_a.causal_selectivity_passed)
    return {
        "status": "causal_fork_swap_verified",
        "layer_idx": int(layer_idx),
        "is_verified_causal_fork": verified,
        "a_from_b": a_from_b.to_wire_dict(),
        "b_from_a": b_from_a.to_wire_dict(),
    }
