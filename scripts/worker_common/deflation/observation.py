"""Observation contract (`PreDivergenceCursor`, `PostDivergenceBranchSpan`), `0/K` root denominator
retention records, and sibling-pair midpoint covariance `G_pair` (`worker_common.deflation.observation`)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from ..banks import QwenStopReason


@dataclass(frozen=True, slots=True)
class LaneTrajectoryCapture:
    """Per-lane token & hidden-state trace starting from the per-lane last-prompt-token forward."""

    lane_idx: int
    emitted_token_ids: tuple[int, ...]
    stop_reason: str
    raw_stop_token_id: int | None
    prompt_end_state: torch.Tensor
    consumed_step_states: tuple[torch.Tensor, ...]
    post_eos_state: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class PreDivergenceCursor:
    """Hidden-state cursor immediately before `k_div` (`k_div = 0` -> prompt-end; `k_div > 0` -> after `k_div - 1`)."""

    k_div: int
    decision_step_offset: int
    lane_a_state: torch.Tensor
    lane_b_state: torch.Tensor


@dataclass(frozen=True, slots=True)
class PostDivergenceBranchSpan:
    """Observed per-lane suffix tokens and post-divergence feature means from `k_div` onward."""

    start_offset: int
    tokens_lane_a: tuple[int, ...]
    tokens_lane_b: tuple[int, ...]
    stop_reason_a: str
    stop_reason_b: str
    censored_a: bool
    censored_b: bool
    has_two_mean_midpoint: bool
    mean_state_lane_a: torch.Tensor | None
    mean_state_lane_b: torch.Tensor | None
    first_state_lane_a: torch.Tensor | None
    first_state_lane_b: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class PairwiseDivergenceRecord:
    """Complete observation record between `lane_a` and `lane_b`."""

    lane_a: int
    lane_b: int
    k_div: int | None
    verdict: str
    pre_cursor: PreDivergenceCursor | None
    post_span: PostDivergenceBranchSpan


@dataclass(frozen=True, slots=True)
class DiscoveryRootDenominatorRecord:
    """Denominator-preserving root summary retaining `0/K` passing and identical-output roots."""

    arm: str
    k_siblings: int
    basis_rank: int
    rank_valid_mask: tuple[bool, ...]
    distinct_emitted_sequences: int
    censored_lane_count: int
    eos_completed_lane_count: int
    pass_count: int | None = None
    first_attempt_pass: bool | None = None
    oracle_at_k: bool | None = None

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "k_siblings": self.k_siblings,
            "basis_rank": self.basis_rank,
            "rank_valid_mask": list(self.rank_valid_mask),
            "distinct_emitted_sequences": self.distinct_emitted_sequences,
            "censored_lane_count": self.censored_lane_count,
            "eos_completed_lane_count": self.eos_completed_lane_count,
            "pass_count": self.pass_count,
            "first_attempt_pass": self.first_attempt_pass,
            "oracle_at_k": self.oracle_at_k,
            "has_pass_fail_pair": (
                None
                if self.pass_count is None
                else (0 < self.pass_count < self.k_siblings)
            ),
        }


def _lane_state_before_emitted_index(lane: LaneTrajectoryCapture, k_idx: int) -> torch.Tensor:
    """Return the hidden state that predicted `emitted_token_ids[k_idx]` (`k_idx == 0` -> `prompt_end_state`)."""
    if k_idx <= 0:
        return lane.prompt_end_state
    step_i = k_idx - 1
    if step_i < len(lane.consumed_step_states):
        return lane.consumed_step_states[step_i]
    if lane.post_eos_state is not None and step_i == len(lane.consumed_step_states):
        return lane.post_eos_state
    return lane.consumed_step_states[-1] if lane.consumed_step_states else lane.prompt_end_state


def _lane_post_states_from(lane: LaneTrajectoryCapture, k_div: int) -> list[torch.Tensor]:
    """Collect post-divergence hidden states generated at or after `emitted_token_ids[k_div]`."""
    states: list[torch.Tensor] = list(lane.consumed_step_states[k_div:])
    if lane.post_eos_state is not None and len(lane.emitted_token_ids) > k_div:
        # When the sequence ended at or after `k_div` on an emitted EOS token and post-EOS forward was captured:
        states.append(lane.post_eos_state)
    return states


def compute_pairwise_divergence_record(
    lane_a: LaneTrajectoryCapture,
    lane_b: LaneTrajectoryCapture,
) -> PairwiseDivergenceRecord:
    """Compute exact LCP divergence `k_div`, `PreDivergenceCursor`, and `PostDivergenceBranchSpan`."""
    toks_a, toks_b = lane_a.emitted_token_ids, lane_b.emitted_token_ids
    min_len = min(len(toks_a), len(toks_b))
    lcp = 0
    while lcp < min_len and toks_a[lcp] == toks_b[lcp]:
        lcp += 1

    cens_a = lane_a.stop_reason == QwenStopReason.LENGTH_CAP_CENSORED.value
    cens_b = lane_b.stop_reason == QwenStopReason.LENGTH_CAP_CENSORED.value

    if len(toks_a) == len(toks_b) and lcp == len(toks_a):
        return PairwiseDivergenceRecord(
            lane_a=lane_a.lane_idx,
            lane_b=lane_b.lane_idx,
            k_div=None,
            verdict="identical_no_divergence",
            pre_cursor=None,
            post_span=PostDivergenceBranchSpan(
                start_offset=lcp,
                tokens_lane_a=(),
                tokens_lane_b=(),
                stop_reason_a=lane_a.stop_reason,
                stop_reason_b=lane_b.stop_reason,
                censored_a=cens_a,
                censored_b=cens_b,
                has_two_mean_midpoint=False,
                mean_state_lane_a=None,
                mean_state_lane_b=None,
                first_state_lane_a=None,
                first_state_lane_b=None,
            ),
        )

    is_strict_prefix = lcp == min_len
    if is_strict_prefix:
        verdict = "strict_prefix_censored" if (cens_a or cens_b) else "strict_prefix_stopped"
    else:
        verdict = "diverged"

    pre_a = _lane_state_before_emitted_index(lane_a, lcp).detach().float().cpu()
    pre_b = _lane_state_before_emitted_index(lane_b, lcp).detach().float().cpu()
    pre_cursor = PreDivergenceCursor(
        k_div=lcp,
        decision_step_offset=lcp,
        lane_a_state=pre_a,
        lane_b_state=pre_b,
    )

    post_a = _lane_post_states_from(lane_a, lcp)
    post_b = _lane_post_states_from(lane_b, lcp)
    suf_a = toks_a[lcp:]
    suf_b = toks_b[lcp:]

    mean_a = torch.stack([t.detach().float().cpu() for t in post_a], dim=0).mean(dim=0) if post_a else None
    mean_b = torch.stack([t.detach().float().cpu() for t in post_b], dim=0).mean(dim=0) if post_b else None
    first_a = post_a[0].detach().float().cpu() if post_a else None
    first_b = post_b[0].detach().float().cpu() if post_b else None

    # A censored length-cap stop or an empty suffix cannot supply a certified two-mean midpoint:
    has_midpoint = (
        mean_a is not None
        and mean_b is not None
        and len(suf_a) > 0
        and len(suf_b) > 0
        and not cens_a
        and not cens_b
    )

    return PairwiseDivergenceRecord(
        lane_a=lane_a.lane_idx,
        lane_b=lane_b.lane_idx,
        k_div=lcp,
        verdict=verdict,
        pre_cursor=pre_cursor,
        post_span=PostDivergenceBranchSpan(
            start_offset=lcp,
            tokens_lane_a=suf_a,
            tokens_lane_b=suf_b,
            stop_reason_a=lane_a.stop_reason,
            stop_reason_b=lane_b.stop_reason,
            censored_a=cens_a,
            censored_b=cens_b,
            has_two_mean_midpoint=has_midpoint,
            mean_state_lane_a=mean_a,
            mean_state_lane_b=mean_b,
            first_state_lane_a=first_a,
            first_state_lane_b=first_b,
        ),
    )


def summarize_discovery_root(
    *,
    arm: str,
    lanes: Sequence[LaneTrajectoryCapture],
    basis_rank: int,
    rank_valid_mask: Sequence[bool],
    lane_verdicts: Sequence[bool] | None = None,
) -> DiscoveryRootDenominatorRecord:
    """Build `DiscoveryRootDenominatorRecord`, retaining `0/K` failed or identical roots in denominators."""
    distinct_seqs = len({lane.emitted_token_ids for lane in lanes})
    cens_cnt = sum(1 for lane in lanes if lane.stop_reason == QwenStopReason.LENGTH_CAP_CENSORED.value)
    eos_cnt = len(lanes) - cens_cnt
    if lane_verdicts is not None:
        if len(lane_verdicts) != len(lanes):
            raise ValueError("lane_verdicts length must match lanes")
        p_cnt = sum(1 for ok in lane_verdicts if ok)
        first_ok = bool(lane_verdicts[0]) if lane_verdicts else False
        oracle_ok = p_cnt > 0
    else:
        p_cnt, first_ok, oracle_ok = None, None, None
    return DiscoveryRootDenominatorRecord(
        arm=arm,
        k_siblings=len(lanes),
        basis_rank=int(basis_rank),
        rank_valid_mask=tuple(bool(x) for x in rank_valid_mask),
        distinct_emitted_sequences=distinct_seqs,
        censored_lane_count=cens_cnt,
        eos_completed_lane_count=eos_cnt,
        pass_count=p_cnt,
        first_attempt_pass=first_ok,
        oracle_at_k=oracle_ok,
    )


def compute_sibling_pair_midpoint_gram(
    post_pos_means: torch.Tensor,
    post_neg_means: torch.Tensor,
    *,
    world_weights: torch.Tensor | None = None,
    protect_basis: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute weighted centered sibling-pair midpoint covariance
    `G_pair = sum_i w_i (m_i - m_bar)(m_i - m_bar)^T / sum_i w_i` with `m_i = 0.5 * (post_pos_i + post_neg_i)`
    on fit worlds, plus the Inkling `(2 / N)` uncentered difference Gram for side-by-side comparison."""
    if post_pos_means.ndim != 2 or post_pos_means.shape != post_neg_means.shape or int(post_pos_means.shape[0]) < 1:
        raise ValueError("post_pos_means and post_neg_means must share shape [P >= 1, d]")
    p_cnt, d = int(post_pos_means.shape[0]), int(post_pos_means.shape[1])
    pos64 = post_pos_means.detach().to(dtype=torch.float64)
    neg64 = post_neg_means.detach().to(dtype=torch.float64)

    if protect_basis is not None and protect_basis.numel() > 0:
        q_prot = protect_basis.detach().to(device=pos64.device, dtype=torch.float64)
        if q_prot.shape[0] != d and q_prot.shape[1] == d:
            q_prot = q_prot.T
        pos64 = pos64 - (pos64 @ q_prot) @ q_prot.T
        neg64 = neg64 - (neg64 @ q_prot) @ q_prot.T

    midpoints = 0.5 * (pos64 + neg64)
    if world_weights is None:
        w = torch.ones((p_cnt,), dtype=torch.float64, device=pos64.device)
    else:
        w = world_weights.detach().reshape(-1).to(device=pos64.device, dtype=torch.float64)
        if int(w.shape[0]) != p_cnt or not torch.isfinite(w).all() or float(w.sum().item()) <= 0.0:
            raise ValueError("world_weights must be finite positive weights of length P")
    w_norm = w / w.sum()
    m_bar = (w_norm.unsqueeze(1) * midpoints).sum(dim=0)
    centered = midpoints - m_bar.unsqueeze(0)
    g_pair = (centered.T * w_norm.unsqueeze(0)) @ centered

    diffs = pos64 - neg64
    inkling_diff_gram_2_over_n = (2.0 / float(p_cnt)) * (diffs.T @ diffs)
    return {
        "midpoints": midpoints,
        "midpoint_mean": m_bar,
        "g_pair": g_pair,
        "inkling_diff_gram_2_over_n": inkling_diff_gram_2_over_n,
    }
