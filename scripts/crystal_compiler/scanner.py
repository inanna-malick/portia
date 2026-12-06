"""Tape cursor indexing, unique-prefix deduplication, and empirical readability x leverage site scanning."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from .adapters.base import ArchAdapter, CapturedCursorPoint, CursorCaptureQuery, FittedSlotBlock, ModelGeometry
from .optics import (
    CarrierPulse,
    CircuitProgram,
    CoaxialBridgeWrite,
    CursorHit,
    Gesture,
    ModeReadout,
    ScarUnblend,
    TokenCloseContrast,
    TokenPairContrast,
    TwinBranchContrast,
    ZeroGainGuard,
    evaluate_focus,
)
from .tape import EpisodeTape, FoldKind, SiteCoord


@dataclass(frozen=True)
class IndexedGestureHits:
    """World-partitioned (`Fit ⊥ Guard`) `Pos`, `Neg`, `Bg`, & `Siblings` cursor hits for one `Gesture`."""

    gesture: Gesture
    fit_pos: tuple[CursorHit, ...]
    fit_neg: tuple[CursorHit, ...]
    fit_bg: tuple[CursorHit, ...]
    guard_pos: tuple[CursorHit, ...]
    guard_neg: tuple[CursorHit, ...]
    guard_bg: tuple[CursorHit, ...]
    fit_siblings: tuple[CursorHit, ...] = ()
    guard_siblings: tuple[CursorHit, ...] = ()


@dataclass(frozen=True)
class DeduplicatedCorpus:
    """Deduplicated `(token_ids, span_banks)` prefix table shared across all gesture queries in a stage."""

    sequences: tuple[tuple[int, ...], ...]
    sequence_banks: tuple[tuple[tuple[str, int], ...], ...]
    key_to_seq_idx: dict[tuple[tuple[int, ...], tuple[tuple[str, int], ...]], int]


class CausalActivationCache:
    """Bit-exact in-VRAM activation memoizer keyed by strict upstream causal cone `(site, mounted_blocks_<site)`."""

    def __init__(self) -> None:
        self._store: dict[tuple[Any, int, int, str], CapturedCursorPoint] = {}

    @staticmethod
    def _upstream_sig(
        geom: ModelGeometry,
        site: SiteCoord,
        mounted_blocks: Sequence[FittedSlotBlock],
    ) -> tuple[Any, ...]:
        if geom.total_visits > geom.num_layers:
            return tuple((b.leaf_name, b.site.wire_key, b.slot_lo, b.slot_hi) for b in mounted_blocks)
        upstream = tuple(
            (b.leaf_name, b.site.wire_key, b.slot_lo, b.slot_hi)
            for b in mounted_blocks
            if b.site.layer < site.layer
        )
        if not upstream:
            return ()
        max_slot = max((b.slot_hi for b in mounted_blocks), default=geom.base_intermediate_size)
        return (upstream, max_slot)

    def fetch(
        self,
        model: Any,
        adapter: ArchAdapter,
        geom: ModelGeometry,
        corpus: DeduplicatedCorpus,
        queries: Sequence[CursorCaptureQuery],
        mounted_blocks: Sequence[FittedSlotBlock],
        *,
        batch_size: int = 16,
    ) -> dict[tuple[int, int, str], CapturedCursorPoint]:
        out: dict[tuple[int, int, str], CapturedCursorPoint] = {}
        missing: list[CursorCaptureQuery] = []
        seen_missing: set[tuple[int, int, str]] = set()
        for q in queries:
            q_key = (q.seq_idx, q.token_pos, q.site.wire_key)
            c_key = (self._upstream_sig(geom, q.site, mounted_blocks), *q_key)
            cached = self._store.get(c_key)
            if cached is not None:
                out[q_key] = cached
            elif q_key not in seen_missing:
                seen_missing.add(q_key)
                missing.append(q)
        if missing:
            fresh = adapter.capture_site_activations(
                model,
                geom,
                corpus.sequences,
                corpus.sequence_banks,
                missing,
                mounted_blocks,
                batch_size=batch_size,
            )
            for q in missing:
                q_key = (q.seq_idx, q.token_pos, q.site.wire_key)
                pt = fresh[q_key]
                c_key = (self._upstream_sig(geom, q.site, mounted_blocks), *q_key)
                self._store[c_key] = pt
                out[q_key] = pt
        return out


def _deterministic_subsample(
    hits: Sequence[CursorHit],
    cap: int,
    tapes: Sequence[EpisodeTape] | None = None,
) -> list[CursorHit]:
    """Select up to `cap` hits, preserving matched twins first and then drawing in canonical `(world, tape_idx)`
    round-robin order so sibling gestures share maximum prefix overlap in `CausalActivationCache`."""
    if len(hits) <= cap or cap <= 0:
        return list(hits)
    if tapes is None:
        return list(hits[:cap])

    twins = [h for h in hits if tapes[h.tape_idx].pair_group_id is not None]
    if len(twins) >= cap:
        return twins[:cap]
    selected: list[CursorHit] = list(twins)
    rem_cap = cap - len(selected)

    by_world: dict[str, list[CursorHit]] = defaultdict(list)
    for h in hits:
        if tapes[h.tape_idx].pair_group_id is None:
            by_world[tapes[h.tape_idx].repo_group_id].append(h)
    world_queues = [
        sorted(w_hits, key=lambda x: (x.tape_idx, x.cursor_pos))
        for _w, w_hits in sorted(by_world.items())
    ]
    depth = 0
    while len(selected) < cap and world_queues:
        progressed = False
        for q in world_queues:
            if depth < len(q):
                selected.append(q[depth])
                progressed = True
                if len(selected) >= cap:
                    break
        if not progressed:
            break
        depth += 1
    return selected[:cap]


def index_program_on_tapes(
    program: CircuitProgram,
    tapes: Sequence[EpisodeTape],
    *,
    max_fit_pos: int = 128,
    max_fit_neg: int = 192,
    max_fit_bg: int = 128,
    max_guard_pos: int = 64,
    max_guard_neg: int = 96,
    max_guard_bg: int = 64,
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
            else:
                if g.same_mode_sibling_focus is not None:
                    sib_hits = evaluate_focus(tape, t_idx, g.same_mode_sibling_focus)
                    if sib_hits:
                        by_role[("sib", tape.fold)].extend(sib_hits)
                if g.neg_focus is not None:
                    by_role[("neg", tape.fold)].extend(evaluate_focus(tape, t_idx, g.neg_focus))
            if g.bg_focus is not None:
                by_role[("bg", tape.fold)].extend(evaluate_focus(tape, t_idx, g.bg_focus))

        for fold in ("fit", "guard"):
            f_typed: FoldKind = "guard" if fold == "guard" else "fit"
            pos_keys = {(h.token_ids, h.cursor_pos) for h in by_role[("pos", f_typed)]}
            sib_clean = [h for h in by_role[("sib", f_typed)] if (h.token_ids, h.cursor_pos) not in pos_keys]
            sib_keys = {(h.token_ids, h.cursor_pos) for h in sib_clean}
            neg_clean = [
                h
                for h in by_role[("neg", f_typed)]
                if (h.token_ids, h.cursor_pos) not in pos_keys and (h.token_ids, h.cursor_pos) not in sib_keys
            ]
            neg_keys = {(h.token_ids, h.cursor_pos) for h in neg_clean}
            merged_bg = [*by_role[("bg", f_typed)], *bank_guard_hits[(g.bank, f_typed)]]
            bg_clean = [
                h
                for h in merged_bg
                if (h.token_ids, h.cursor_pos) not in pos_keys
                and (h.token_ids, h.cursor_pos) not in sib_keys
                and (h.token_ids, h.cursor_pos) not in neg_keys
            ]
            by_role[("pos", f_typed)] = _deterministic_subsample(
                by_role[("pos", f_typed)],
                max_guard_pos if f_typed == "guard" else max_fit_pos,
                tapes,
            )
            by_role[("sib", f_typed)] = _deterministic_subsample(
                sib_clean,
                max_guard_pos if f_typed == "guard" else max_fit_pos,
                tapes,
            )
            by_role[("neg", f_typed)] = _deterministic_subsample(
                neg_clean,
                max_guard_neg if f_typed == "guard" else max_fit_neg,
                tapes,
            )
            bg_cap = max_guard_bg if f_typed == "guard" else max_fit_bg
            by_role[("bg", f_typed)] = _deterministic_subsample(bg_clean, bg_cap, tapes)

        indexed.append(
            IndexedGestureHits(
                gesture=g,
                fit_pos=tuple(by_role[("pos", "fit")]),
                fit_neg=tuple(by_role[("neg", "fit")]),
                fit_bg=tuple(by_role[("bg", "fit")]),
                guard_pos=tuple(by_role[("pos", "guard")]),
                guard_neg=tuple(by_role[("neg", "guard")]),
                guard_bg=tuple(by_role[("bg", "guard")]),
                fit_siblings=tuple(by_role[("sib", "fit")]),
                guard_siblings=tuple(by_role[("sib", "guard")]),
            )
        )
    return indexed


def build_deduplicated_corpus(hit_groups: Sequence[IndexedGestureHits]) -> DeduplicatedCorpus:
    """Coalesce exact `(token_id, bank)` causal prefixes via a descending radix trie (`O(total_tokens)`)."""
    unique_keys: list[tuple[tuple[int, ...], tuple[tuple[str, int], ...]]] = []
    seen_keys: set[tuple[tuple[int, ...], tuple[tuple[str, int], ...]]] = set()
    for grp in hit_groups:
        for hit in (
            *grp.fit_pos,
            *grp.fit_neg,
            *grp.fit_bg,
            *grp.fit_siblings,
            *grp.guard_pos,
            *grp.guard_neg,
            *grp.guard_bg,
            *grp.guard_siblings,
        ):
            key = (hit.token_ids, hit.span_banks)
            if key not in seen_keys:
                seen_keys.add(key)
                unique_keys.append(key)

    unique_keys.sort(key=lambda pair: len(pair[0]), reverse=True)
    seqs: list[tuple[int, ...]] = []
    banks: list[tuple[tuple[str, int], ...]] = []
    mapping: dict[tuple[tuple[int, ...], tuple[tuple[str, int], ...]], int] = {}
    trie_root: dict[Any, Any] = {}

    for toks, span_banks in unique_keys:
        flat_banks: list[str] = []
        for b_name, b_len in span_banks:
            flat_banks.extend([b_name] * b_len)
        node = trie_root
        is_prefix = True
        for tid, b_name in zip(toks, flat_banks):
            step = (tid, b_name)
            nxt = node.get(step)
            if nxt is None:
                is_prefix = False
                nxt = {}
                node[step] = nxt
            node = nxt
        if is_prefix and "_owner" in node:
            mapping[(toks, span_banks)] = int(node["_owner"])
        else:
            owner_idx = len(seqs)
            seqs.append(toks)
            banks.append(span_banks)
            mapping[(toks, span_banks)] = owner_idx
            cur = trie_root
            for tid, b_name in zip(toks, flat_banks):
                cur = cur[(tid, b_name)]
                cur.setdefault("_owner", owner_idx)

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
    pos_coda_states: torch.Tensor | None = None,
    pos_cursor_points: Sequence[CapturedCursorPoint] | None = None,
) -> torch.Tensor:
    """Compute un-projected target direction `v_target` in `R^d` (using `readout_cotangent` / Coda pullback when present)."""
    if pos_cursor_points and all(pt.readout_cotangent is not None for pt in pos_cursor_points):
        cot_mean = torch.stack(
            [pt.readout_cotangent.double() for pt in pos_cursor_points if pt.readout_cotangent is not None]
        ).mean(dim=0)
        if float(cot_mean.norm().item()) > 1e-9:
            return cot_mean

    contrast = gesture.contrast
    if isinstance(contrast, CoaxialBridgeWrite) and contrast.fallback_contrast is not None:
        contrast = contrast.fallback_contrast
    if isinstance(contrast, CarrierPulse):
        raise ValueError(
            f"Gesture {gesture.name!r} uses CarrierPulse(slot={contrast.slot_id}); lower carrier pulses via adapter static_edits"
        )
    if isinstance(contrast, TokenPairContrast):
        return adapter.readout_direction(
            geom,
            sorted(set(contrast.promote_token_ids)),
            sorted(set(contrast.suppress_token_ids) - set(contrast.promote_token_ids)),
            coda_states=pos_coda_states,
            cursor_points=pos_cursor_points,
        )

    if isinstance(contrast, ModeReadout):
        pos_ids: set[int] = set()
        neg_ids: set[int] = set()
        row_contrasts: list[tuple[int, tuple[int, ...]]] = []
        for h in pos_hits:
            t = tapes[h.tape_idx]
            p_tok = t.router_mode_tokens.get(contrast.target_mode)
            comps = contrast.competitor_modes or tuple(m for m in t.router_mode_tokens if m != contrast.target_mode)
            n_toks = tuple(
                t.router_mode_tokens[cm]
                for cm in comps
                if cm in t.router_mode_tokens and t.router_mode_tokens[cm] != p_tok
            )
            if p_tok is not None:
                pos_ids.add(p_tok)
                neg_ids.update(n_toks)
                row_contrasts.append((p_tok, n_toks))
        if pos_ids:
            return adapter.readout_direction(
                geom,
                sorted(pos_ids),
                sorted(neg_ids - pos_ids),
                coda_states=pos_coda_states,
                cursor_points=pos_cursor_points,
                per_row_contrasts=row_contrasts if len(row_contrasts) == len(pos_hits) else None,
            )

    if isinstance(contrast, TokenCloseContrast):
        close_ids: set[int] = set()
        cont_ids: set[int] = set()
        row_contrasts_tc: list[tuple[int, tuple[int, ...]]] = []
        for h in pos_hits:
            t = tapes[h.tape_idx]
            cid = contrast.close_token_id if contrast.close_token_id is not None else t.think_close_token_id
            if cid is not None:
                c_int = int(cid)
                close_ids.add(c_int)
                nt_tup = (
                    (int(h.observed_next_token),)
                    if (h.observed_next_token is not None and h.observed_next_token != c_int)
                    else ()
                )
                cont_ids.update(nt_tup)
                row_contrasts_tc.append((c_int, nt_tup))
        if close_ids:
            return adapter.readout_direction(
                geom,
                sorted(close_ids),
                sorted(cont_ids - close_ids),
                coda_states=pos_coda_states,
                cursor_points=pos_cursor_points,
                per_row_contrasts=row_contrasts_tc if len(row_contrasts_tc) == len(pos_hits) else None,
            )

    if isinstance(contrast, TwinBranchContrast):
        pos_toks: set[int] = set()
        neg_toks: set[int] = set()
        for h in pos_hits:
            t = tapes[h.tape_idx]
            pos_toks.update(t.target_continuation_tokens)
            neg_toks.update(t.competitor_continuation_tokens)
        if not pos_toks:
            pos_toks = {int(h.observed_next_token) for h in pos_hits if h.observed_next_token is not None}
            neg_toks = {int(h.observed_next_token) for h in neg_hits if h.observed_next_token is not None}
        if pos_toks:
            return adapter.readout_direction(
                geom,
                sorted(pos_toks),
                sorted(neg_toks - pos_toks),
                coda_states=pos_coda_states,
                cursor_points=pos_cursor_points,
            )

    if isinstance(contrast, ScarUnblend) and pos_resids is not None and pos_resids.shape[0] > 0:
        if neg_resids is not None and neg_resids.shape[0] > 0:
            scar_vec = pos_resids.double().mean(dim=0) - neg_resids.double().mean(dim=0)
            if float(scar_vec.norm().item()) > 1e-9:
                return -scar_vec

    if pos_resids is not None and neg_resids is not None and pos_resids.shape[0] > 0 and neg_resids.shape[0] > 0:
        diff = neg_resids.double().mean(dim=0) - pos_resids.double().mean(dim=0)
        if float(diff.norm().item()) > 1e-9:
            return diff

    raise ValueError(f"Unable to resolve non-degenerate target direction for gesture {gesture.name!r}")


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
    act_cache: CausalActivationCache | None = None,
) -> SiteCoord:
    """Empirical readability x `forbidden_write_basis` free-fiber leverage scan across `StageBand` sites."""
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

    if act_cache is not None:
        acts = act_cache.fetch(model, adapter, geom, corpus, queries, mounted_blocks, batch_size=batch_size)
    else:
        acts = adapter.capture_site_activations(
            model, geom, corpus.sequences, corpus.sequence_banks, queries, mounted_blocks, batch_size=batch_size
        )

    best_site = cands[-1]
    best_score = -1.0
    for site in cands:
        pts_p = [acts[(corpus.key_to_seq_idx[(h.token_ids, h.span_banks)], h.cursor_pos, site.wire_key)] for h in sample_pos]
        pts_n = [acts[(corpus.key_to_seq_idx[(h.token_ids, h.span_banks)], h.cursor_pos, site.wire_key)] for h in sample_neg]
        xp = torch.stack([pt.mlp_in for pt in pts_p]).double()
        xn = torch.stack([pt.mlp_in for pt in pts_n]).double()
        rp = torch.stack([pt.resid_pre for pt in pts_p]).double()
        rn = torch.stack([pt.resid_pre for pt in pts_n]).double()
        coda_p = (
            torch.stack([pt.coda_norm_input for pt in pts_p if pt.coda_norm_input is not None])
            if all(pt.coda_norm_input is not None for pt in pts_p)
            else None
        )

        mu_diff = xp.mean(dim=0) - xn.mean(dim=0)
        var_sum = xp.var(dim=0, unbiased=False).mean() + xn.var(dim=0, unbiased=False).mean() + 1e-6
        fisher_snr = float(mu_diff.norm().item()) / float(var_sum.sqrt().item())

        v_dir = resolve_target_direction_for_gesture(
            hits.gesture,
            sample_pos,
            sample_neg,
            tapes,
            adapter,
            geom,
            pos_resids=rp,
            neg_resids=rn,
            pos_coda_states=coda_p,
            pos_cursor_points=pts_p,
        )
        q_forb = adapter.forbidden_write_basis(geom, site, xp.float(), residency=hits.gesture.residency)
        if q_forb.numel() > 0:
            v_free = v_dir - q_forb.T @ (q_forb @ v_dir)
            leverage = float(v_free.norm().item()) / max(1e-9, float(v_dir.norm().item()))
        else:
            leverage = 1.0
        score = fisher_snr * leverage
        if score > best_score:
            best_score = score
            best_site = site
    return best_site
