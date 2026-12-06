"""Tape cursor indexing, unique-prefix deduplication, and empirical readability x leverage site scanning."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from .adapters.base import ArchAdapter, CursorCaptureQuery, FittedSlotBlock, ModelGeometry
from .optics import (
    CircuitProgram,
    CursorHit,
    Gesture,
    ModeReadout,
    ScarUnblend,
    StageBand,
    TokenCloseContrast,
    TwinBranchContrast,
    ZeroGainGuard,
    evaluate_focus,
)
from .tape import EpisodeTape, FoldKind, SiteCoord


@dataclass(frozen=True)
class IndexedGestureHits:
    """World-partitioned (`Fit ⊥ Guard`) `Pos`, `Neg`, and `Bg` cursor hits for one `Gesture`."""

    gesture: Gesture
    fit_pos: tuple[CursorHit, ...]
    fit_neg: tuple[CursorHit, ...]
    fit_bg: tuple[CursorHit, ...]
    guard_pos: tuple[CursorHit, ...]
    guard_neg: tuple[CursorHit, ...]
    guard_bg: tuple[CursorHit, ...]


@dataclass(frozen=True)
class DeduplicatedCorpus:
    """Deduplicated `(token_ids, span_banks)` prefix table shared across all gesture queries in a stage."""

    sequences: tuple[tuple[int, ...], ...]
    sequence_banks: tuple[tuple[tuple[str, int], ...], ...]
    key_to_seq_idx: dict[tuple[tuple[int, ...], tuple[tuple[str, int], ...]], int]


def _deterministic_subsample(hits: Sequence[CursorHit], cap: int) -> list[CursorHit]:
    if len(hits) <= cap or cap <= 0:
        return list(hits)
    step = len(hits) / float(cap)
    return [hits[int(i * step)] for i in range(cap)]


def index_program_on_tapes(
    program: CircuitProgram,
    tapes: Sequence[EpisodeTape],
    *,
    max_fit_bg: int = 256,
    max_guard_bg: int = 128,
) -> list[IndexedGestureHits]:
    """Index every `Gesture` in `program` over `tapes`, enrolling `ZeroGainGuard` (`step_back`) hits into bank `Bg`."""
    bank_guard_hits: dict[tuple[str, FoldKind], list[CursorHit]] = defaultdict(list)
    for g in program.gestures:
        if isinstance(g.contrast, ZeroGainGuard):
            for t_idx, tape in enumerate(tapes):
                bank_guard_hits[(g.bank, tape.fold)].extend(evaluate_focus(tape, t_idx, g.focus))

    indexed: list[IndexedGestureHits] = []
    for g in program.gestures:
        if isinstance(g.contrast, ZeroGainGuard):
            continue
        by_role: dict[tuple[str, FoldKind], list[CursorHit]] = defaultdict(list)
        for t_idx, tape in enumerate(tapes):
            pos_hits = evaluate_focus(tape, t_idx, g.focus)
            if pos_hits:
                by_role[("pos", tape.fold)].extend(pos_hits)
            elif g.neg_focus is not None:
                by_role[("neg", tape.fold)].extend(evaluate_focus(tape, t_idx, g.neg_focus))
            if g.bg_focus is not None:
                by_role[("bg", tape.fold)].extend(evaluate_focus(tape, t_idx, g.bg_focus))

        for fold in ("fit", "guard"):
            f_typed: FoldKind = "guard" if fold == "guard" else "fit"
            pos_keys = {(h.token_ids, h.cursor_pos) for h in by_role[("pos", f_typed)]}
            neg_clean = [h for h in by_role[("neg", f_typed)] if (h.token_ids, h.cursor_pos) not in pos_keys]
            neg_keys = {(h.token_ids, h.cursor_pos) for h in neg_clean}
            merged_bg = [*by_role[("bg", f_typed)], *bank_guard_hits[(g.bank, f_typed)]]
            bg_clean = [
                h for h in merged_bg if (h.token_ids, h.cursor_pos) not in pos_keys and (h.token_ids, h.cursor_pos) not in neg_keys
            ]
            by_role[("neg", f_typed)] = neg_clean
            bg_cap = max_guard_bg if f_typed == "guard" else max_fit_bg
            by_role[("bg", f_typed)] = _deterministic_subsample(bg_clean, bg_cap)

        indexed.append(
            IndexedGestureHits(
                gesture=g,
                fit_pos=tuple(by_role[("pos", "fit")]),
                fit_neg=tuple(by_role[("neg", "fit")]),
                fit_bg=tuple(by_role[("bg", "fit")]),
                guard_pos=tuple(by_role[("pos", "guard")]),
                guard_neg=tuple(by_role[("neg", "guard")]),
                guard_bg=tuple(by_role[("bg", "guard")]),
            )
        )
    return indexed


def build_deduplicated_corpus(hit_groups: Sequence[IndexedGestureHits]) -> DeduplicatedCorpus:
    seqs: list[tuple[int, ...]] = []
    banks: list[tuple[tuple[str, int], ...]] = []
    mapping: dict[tuple[tuple[int, ...], tuple[tuple[str, int], ...]], int] = {}

    for grp in hit_groups:
        for hit in (*grp.fit_pos, *grp.fit_neg, *grp.fit_bg, *grp.guard_pos, *grp.guard_neg, *grp.guard_bg):
            key = (hit.token_ids, hit.span_banks)
            if key not in mapping:
                mapping[key] = len(seqs)
                seqs.append(hit.token_ids)
                banks.append(hit.span_banks)
    return DeduplicatedCorpus(tuple(seqs), tuple(banks), mapping)


def resolve_target_direction_for_gesture(
    gesture: Gesture,
    pos_hits: Sequence[CursorHit],
    neg_hits: Sequence[CursorHit],
    tapes: Sequence[EpisodeTape],
    adapter: ArchAdapter,
    geom: ModelGeometry,
    pos_resids: torch.Tensor | None = None,
    neg_resids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the raw un-projected target direction `v_target` in `R^d` before `ker(W_U_top)` projection."""
    contrast = gesture.contrast
    if isinstance(contrast, ModeReadout):
        pos_ids: set[int] = set()
        neg_ids: set[int] = set()
        for h in pos_hits:
            t = tapes[h.tape_idx]
            if contrast.target_mode in t.router_mode_tokens:
                pos_ids.add(t.router_mode_tokens[contrast.target_mode])
            comps = contrast.competitor_modes or tuple(m for m in t.router_mode_tokens if m != contrast.target_mode)
            for cm in comps:
                if cm in t.router_mode_tokens:
                    neg_ids.add(t.router_mode_tokens[cm])
        if pos_ids:
            return adapter.readout_direction(geom, sorted(pos_ids), sorted(neg_ids - pos_ids))

    if isinstance(contrast, TokenCloseContrast):
        close_ids: set[int] = set()
        cont_ids: set[int] = set()
        for h in pos_hits:
            t = tapes[h.tape_idx]
            cid = contrast.close_token_id if contrast.close_token_id is not None else t.think_close_token_id
            if cid is not None:
                close_ids.add(int(cid))
            if h.observed_next_token is not None and h.observed_next_token != cid:
                cont_ids.add(int(h.observed_next_token))
        if close_ids:
            return adapter.readout_direction(geom, sorted(close_ids), sorted(cont_ids - close_ids))

    if isinstance(contrast, TwinBranchContrast):
        pos_toks: set[int] = set()
        neg_toks: set[int] = set()
        for h in pos_hits:
            t = tapes[h.tape_idx]
            pos_toks.update(t.target_continuation_tokens)
            neg_toks.update(t.competitor_continuation_tokens)
        if pos_toks:
            return adapter.readout_direction(geom, sorted(pos_toks), sorted(neg_toks - pos_toks))

    if isinstance(contrast, ScarUnblend) and pos_resids is not None and pos_resids.shape[0] > 0:
        if neg_resids is not None and neg_resids.shape[0] > 0:
            scar_vec = pos_resids.double().mean(dim=0) - neg_resids.double().mean(dim=0)
            if float(scar_vec.norm().item()) > 1e-9:
                return -scar_vec

    if pos_resids is not None and neg_resids is not None and pos_resids.shape[0] > 0 and neg_resids.shape[0] > 0:
        diff = neg_resids.double().mean(dim=0) - pos_resids.double().mean(dim=0)
        if float(diff.norm().item()) > 1e-9:
            return diff

    fallback = torch.ones(geom.d_model, dtype=torch.float64)
    fallback[1::2] = -1.0
    return fallback


def select_best_site_by_scan(
    model: Any,
    adapter: ArchAdapter,
    geom: ModelGeometry,
    corpus: DeduplicatedCorpus,
    hits: IndexedGestureHits,
    tapes: Sequence[EpisodeTape],
    mounted_blocks: Sequence[FittedSlotBlock],
    *,
    batch_size: int = 16,
    max_scan_rows: int = 48,
) -> SiteCoord:
    """Empirical readability x `ker(W_U_top)` free-fiber leverage scan across `StageBand` candidate sites."""
    plc = hits.gesture.placement
    if isinstance(plc, SiteCoord):
        return plc
    cands = adapter.candidate_sites(geom, plc)
    if len(cands) == 1:
        return cands[0]

    sample_pos = hits.fit_pos[:max_scan_rows]
    sample_neg = (hits.fit_neg or hits.fit_bg)[:max_scan_rows]
    if not sample_pos or not sample_neg:
        return cands[-1]

    queries: list[CursorCaptureQuery] = []
    for h in (*sample_pos, *sample_neg):
        s_idx = corpus.key_to_seq_idx[(h.token_ids, h.span_banks)]
        for site in cands:
            queries.append(CursorCaptureQuery(seq_idx=s_idx, token_pos=h.cursor_pos, site=site))

    acts = adapter.capture_site_activations(
        model, geom, corpus.sequences, corpus.sequence_banks, queries, mounted_blocks, batch_size=batch_size
    )

    q_wu = geom.w_u_top_basis
    best_site = cands[-1]
    best_score = -1.0
    for site in cands:
        xp = torch.stack(
            [acts[(corpus.key_to_seq_idx[(h.token_ids, h.span_banks)], h.cursor_pos, site.wire_key)][1] for h in sample_pos]
        ).double()
        xn = torch.stack(
            [acts[(corpus.key_to_seq_idx[(h.token_ids, h.span_banks)], h.cursor_pos, site.wire_key)][1] for h in sample_neg]
        ).double()
        rp = torch.stack(
            [acts[(corpus.key_to_seq_idx[(h.token_ids, h.span_banks)], h.cursor_pos, site.wire_key)][0] for h in sample_pos]
        ).double()
        mu_diff = xp.mean(dim=0) - xn.mean(dim=0)
        var_sum = xp.var(dim=0, unbiased=False).mean() + xn.var(dim=0, unbiased=False).mean() + 1e-6
        fisher_snr = float(mu_diff.norm().item()) / float(var_sum.sqrt().item())

        v_dir = resolve_target_direction_for_gesture(hits.gesture, sample_pos, sample_neg, tapes, adapter, geom, rp)
        if q_wu.numel() > 0:
            v_free = v_dir - q_wu.T @ (q_wu @ v_dir)
            leverage = float(v_free.norm().item()) / max(1e-9, float(v_dir.norm().item()))
        else:
            leverage = 1.0
        score = fisher_snr * leverage
        if score > best_score:
            best_score = score
            best_site = site
    return best_site
