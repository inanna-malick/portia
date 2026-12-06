"""In-VRAM Fisher + BoundedSocSlack + `StiefelChordalFrame` solver with `G_pair` whitening, `Guard` & `sham_c1`."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from mech_interp.circuit_gpu_fitter.fisher.subcones import (
    construct_stiefel_chordal_frame,
    solve_fisher_reverse_bias_slot_pair,
    split_into_spherical_subcones,
)

from .adapters.base import ArchAdapter, CursorCaptureQuery, FittedSlotBlock, ModelGeometry
from .optics import CircuitProgram, CursorHit, StageBand
from .scanner import (
    DeduplicatedCorpus,
    IndexedGestureHits,
    build_deduplicated_corpus,
    index_program_on_tapes,
    resolve_target_direction_for_gesture,
    select_best_site_by_scan,
)
from .tape import EpisodeTape, SiteCoord


@dataclass(frozen=True)
class OrganScorecard:
    """Fit vs. disjoint-Guard telemetry and acceptance disposition for one compiled gesture."""

    name: str
    site: str
    bank: str
    residency: str
    disposition: str
    fit_pos_count: int
    fit_neg_count: int
    guard_pos_count: int
    guard_neg_count: int
    subcones: int
    fit_pos_gate_min: float
    fit_neg_gate_max: float
    guard_pos_gate_median: float
    guard_neg_gate_max: float
    guard_bg_leak_max: float
    wu_nullspace_leak: float


@dataclass(frozen=True)
class CompilationResult:
    """Complete in-VRAM compilation output (`blocks`, `sham_blocks`, `organ_scorecards`, `geometry`)."""

    geom: ModelGeometry
    blocks: tuple[FittedSlotBlock, ...]
    sham_blocks: tuple[FittedSlotBlock, ...]
    scorecards: tuple[OrganScorecard, ...]


def _build_pair_group_blocks_and_cov(
    hits: Sequence[CursorHit],
    x_rows: torch.Tensor,
    tapes: Sequence[EpisodeTape],
) -> tuple[list[torch.Tensor], torch.Tensor | None]:
    """Group `x_rows` by `EpisodeTape.pair_group_id` for within-scenario covariance & stage-midpoint `G_pair`."""
    by_group: dict[str, list[int]] = defaultdict(list)
    for row_i, hit in enumerate(hits):
        by_group[tapes[hit.tape_idx].pair_group_id].append(row_i)

    blocks: list[torch.Tensor] = []
    diffs: list[torch.Tensor] = []
    for indices in by_group.values():
        if len(indices) >= 2:
            grp = x_rows[indices].double()
            blocks.append(grp.float())
            centered = grp - grp.mean(dim=0, keepdim=True)
            diffs.append(centered)
    if not diffs:
        return blocks, None
    cat = torch.cat(diffs, dim=0)
    g_pair = (cat.T @ cat) / max(1, cat.shape[0])
    return blocks, g_pair


def _band_rank(plc: SiteCoord | StageBand) -> tuple[int, int, int]:
    if isinstance(plc, SiteCoord):
        return (1, plc.visit if plc.visit is not None else -1, plc.layer)
    order = {
        StageBand.EARLY: 0,
        StageBand.MID_SENSOR: 1,
        StageBand.LATE_ACTUATOR: 2,
        StageBand.FINAL_CODA: 3,
    }[plc]
    return (order, 0, 0)


def _synthesize_sham_block(block: FittedSlotBlock, geom: ModelGeometry, seed: int) -> FittedSlotBlock:
    """Label-permuted / random-orthogonal matched-Frobenius-norm `sham_c1` control in `ker(W_U_top)`."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    d = geom.d_model
    q_wu = geom.w_u_top_basis

    def _rand_matched(ref: torch.Tensor, *, col_nullspace: bool = False) -> torch.Tensor:
        raw = torch.randn(ref.shape, generator=gen, dtype=torch.float64)
        if col_nullspace and q_wu.numel() > 0:
            raw = raw - q_wu.T @ (q_wu @ raw)
        ref_norm = float(ref.double().norm().item())
        raw_norm = float(raw.norm().item())
        if raw_norm > 1e-12 and ref_norm > 0.0:
            raw = raw * (ref_norm / raw_norm)
        return raw.float()

    assert d > 0
    return FittedSlotBlock(
        leaf_name=f"{block.leaf_name}_sham_c1",
        site=block.site,
        bank=block.bank,
        residency=block.residency,
        slot_lo=block.slot_lo,
        slot_hi=block.slot_hi,
        w_gate=_rand_matched(block.w_gate),
        w_up=_rand_matched(block.w_up),
        w_down=_rand_matched(block.w_down, col_nullspace=True),
        metrics={"sham_c1": 1.0},
    )


def compile_crystal_program(
    model: Any,
    tokenizer: Any,
    adapter: ArchAdapter,
    program: CircuitProgram,
    tapes: Sequence[EpisodeTape],
    *,
    model_id: str,
    batch_size: int = 16,
    enforce_guard: bool = True,
    emit_sham: bool = True,
) -> CompilationResult:
    """Compile `program` over `tapes` in causal topological order inside a single VRAM session."""
    geom = adapter.inspect_geometry(model, tokenizer, model_id)
    indexed_all = index_program_on_tapes(program, tapes)
    indexed_sorted = sorted(indexed_all, key=lambda item: _band_rank(item.gesture.placement))
    corpus = build_deduplicated_corpus(indexed_sorted)

    fitted_blocks: list[FittedSlotBlock] = []
    sham_blocks: list[FittedSlotBlock] = []
    scorecards: list[OrganScorecard] = []
    next_temp_slot = geom.base_intermediate_size

    for stage_idx, item in enumerate(indexed_sorted):
        g = item.gesture
        if len(item.fit_pos) < g.min_pos_rows or (len(item.fit_neg) + len(item.fit_bg)) == 0:
            scorecards.append(
                OrganScorecard(
                    name=g.name,
                    site=g.placement.wire_key if isinstance(g.placement, SiteCoord) else str(g.placement.value),
                    bank=g.bank,
                    residency=g.residency.value,
                    disposition="omitted_insufficient_support",
                    fit_pos_count=len(item.fit_pos),
                    fit_neg_count=len(item.fit_neg),
                    guard_pos_count=len(item.guard_pos),
                    guard_neg_count=len(item.guard_neg),
                    subcones=0,
                    fit_pos_gate_min=0.0,
                    fit_neg_gate_max=0.0,
                    guard_pos_gate_median=0.0,
                    guard_neg_gate_max=0.0,
                    guard_bg_leak_max=0.0,
                    wu_nullspace_leak=0.0,
                )
            )
            continue

        site = select_best_site_by_scan(
            model, adapter, geom, corpus, item, tapes, fitted_blocks, batch_size=batch_size
        )

        all_hits = (
            *item.fit_pos,
            *item.fit_neg,
            *item.fit_bg,
            *item.guard_pos,
            *item.guard_neg,
            *item.guard_bg,
        )
        queries = [
            CursorCaptureQuery(
                seq_idx=corpus.key_to_seq_idx[(h.token_ids, h.span_banks)],
                token_pos=h.cursor_pos,
                site=site,
            )
            for h in all_hits
        ]
        acts = adapter.capture_site_activations(
            model, geom, corpus.sequences, corpus.sequence_banks, queries, fitted_blocks, batch_size=batch_size
        )

        def _gather(role_hits: Sequence[CursorHit]) -> tuple[torch.Tensor, torch.Tensor]:
            if not role_hits:
                z = torch.zeros((0, geom.d_model), dtype=torch.float32)
                return z, z
            pairs = [
                acts[(corpus.key_to_seq_idx[(h.token_ids, h.span_banks)], h.cursor_pos, site.wire_key)]
                for h in role_hits
            ]
            return torch.stack([p[0] for p in pairs]), torch.stack([p[1] for p in pairs])

        r_fit_pos, x_fit_pos = _gather(item.fit_pos)
        r_fit_neg, x_fit_neg = _gather(item.fit_neg)
        _, x_fit_bg = _gather(item.fit_bg)
        _, x_grd_pos = _gather(item.guard_pos)
        _, x_grd_neg = _gather(item.guard_neg)
        _, x_grd_bg = _gather(item.guard_bg)

        target_dir = resolve_target_direction_for_gesture(
            g,
            item.fit_pos,
            item.fit_neg,
            tapes,
            adapter,
            geom,
            pos_resids=r_fit_pos,
            neg_resids=r_fit_neg if r_fit_neg.shape[0] > 0 else None,
        )

        within_blocks, g_pair = _build_pair_group_blocks_and_cov(
            [*item.fit_pos, *item.fit_neg],
            torch.cat([x_fit_pos, x_fit_neg], dim=0) if x_fit_neg.shape[0] > 0 else x_fit_pos,
            tapes,
        )

        subcone_xs = split_into_spherical_subcones(
            x_fit_pos, min_internal_cos=0.88, max_subcones=max(1, g.max_subcones), min_cluster_size=max(2, g.min_pos_rows // 2)
        )
        # Partition `r_fit_pos` matching `subcone_xs` nearest centroids.
        centroids = torch.stack([F.normalize(sx.mean(dim=0), dim=0) for sx in subcone_xs], dim=0)
        assign = (F.normalize(x_fit_pos, dim=-1) @ centroids.T).argmax(dim=1)

        wg_rows: list[torch.Tensor] = []
        wu_rows: list[torch.Tensor] = []
        wd_cols: list[torch.Tensor] = []

        neg_blocks_base = [b for b in (x_fit_neg,) if b.shape[0] > 0]
        for sc_idx in range(len(subcone_xs)):
            mask = assign == sc_idx
            if int(mask.sum().item()) == 0:
                continue
            xp_sc = x_fit_pos[mask]
            rp_sc = r_fit_pos[mask]
            sib_negs = [x_fit_pos[~mask]] if int((~mask).sum().item()) > 0 else []
            eff_negs = [*neg_blocks_base, *sib_negs]
            eff_bg = x_fit_bg if x_fit_bg.shape[0] > 0 else (x_fit_neg if x_fit_neg.shape[0] > 0 else xp_sc[:0])
            if not eff_negs and eff_bg.shape[0] > 0:
                eff_negs = [eff_bg]

            wg, wu = solve_fisher_reverse_bias_slot_pair(
                xp_sc,
                eff_negs,
                eff_bg,
                within_blocks,
                G_pair=g_pair,
                g_pos=4.2,
                g_neg=-8.0,
                u_pos=1.0,
                q_preserve_gate=geom.w_u_top_basis if geom.w_u_top_basis.numel() > 0 else None,
                max_l2_leak=0.25,
            )
            act_pos = F.silu(xp_sc @ wg) * (xp_sc @ wu)
            mean_act = float(act_pos.mean().item())
            if not (mean_act > 1e-4):
                continue
            frame = construct_stiefel_chordal_frame(
                rp_sc, target_dir, g.angle_rad, w_u_top_basis=geom.w_u_top_basis
            )
            down_pair = frame.scaled_down(mean_act_rad=mean_act, forbidden_basis=geom.w_u_top_basis)
            wg_rows.extend([wg, wg])
            wu_rows.extend([wu, wu])
            wd_cols.extend([down_pair[0], down_pair[1]])

        if not wg_rows:
            continue

        num_s = len(wg_rows)
        raw_block = FittedSlotBlock(
            leaf_name=g.name,
            site=site,
            bank=g.bank,
            residency=g.residency,
            slot_lo=next_temp_slot,
            slot_hi=next_temp_slot + num_s,
            w_gate=torch.stack(wg_rows, dim=0),
            w_up=torch.stack(wu_rows, dim=0),
            w_down=torch.stack(wd_cols, dim=1).contiguous(),
        )
        q_block = adapter.quantize_slot_block(raw_block, geom)

        # Evaluate physical rounded margins on Fit and disjoint Guard worlds.
        fit_pos_g = (x_fit_pos @ q_block.w_gate.T).max(dim=1).values
        fit_neg_cat = torch.cat([t for t in (x_fit_neg, x_fit_bg) if t.shape[0] > 0], dim=0)
        fit_neg_g = (fit_neg_cat @ q_block.w_gate.T).max() if fit_neg_cat.shape[0] > 0 else torch.tensor(-8.0)

        grd_pos_med = (
            float((x_grd_pos @ q_block.w_gate.T).max(dim=1).values.median().item())
            if x_grd_pos.shape[0] > 0
            else float(fit_pos_g.median().item())
        )
        grd_neg_max = (
            float((x_grd_neg @ q_block.w_gate.T).max().item())
            if x_grd_neg.shape[0] > 0
            else float(fit_neg_g.item())
        )
        if x_grd_bg.shape[0] > 0:
            bg_act = F.silu(x_grd_bg @ q_block.w_gate.T) * (x_grd_bg @ q_block.w_up.T)
            bg_disp = (bg_act @ q_block.w_down.T).norm(dim=1)
            grd_bg_leak = float(bg_disp.max().item())
        else:
            grd_bg_leak = 0.0

        wu_leak = (
            float((geom.w_u_top_basis @ q_block.w_down.double()).norm().item())
            if geom.w_u_top_basis.numel() > 0
            else 0.0
        )

        guard_ok = (not enforce_guard) or (grd_pos_med > 0.25 and grd_neg_max < 1.0)
        disp_status = "accepted" if guard_ok else "omitted_guard_margin"
        metrics = {
            "fit_pos_gate_min": float(fit_pos_g.min().item()),
            "fit_neg_gate_max": float(fit_neg_g.item()),
            "guard_pos_gate_median": grd_pos_med,
            "guard_neg_gate_max": grd_neg_max,
            "guard_bg_leak_max": grd_bg_leak,
            "wu_nullspace_leak": wu_leak,
        }
        scorecards.append(
            OrganScorecard(
                name=g.name,
                site=site.wire_key,
                bank=g.bank,
                residency=g.residency.value,
                disposition=disp_status,
                fit_pos_count=len(item.fit_pos),
                fit_neg_count=len(item.fit_neg),
                guard_pos_count=len(item.guard_pos),
                guard_neg_count=len(item.guard_neg),
                subcones=num_s // 2,
                **metrics,
            )
        )
        if guard_ok:
            accepted = FittedSlotBlock(
                leaf_name=q_block.leaf_name,
                site=q_block.site,
                bank=q_block.bank,
                residency=q_block.residency,
                slot_lo=next_temp_slot,
                slot_hi=next_temp_slot + num_s,
                w_gate=q_block.w_gate,
                w_up=q_block.w_up,
                w_down=q_block.w_down,
                metrics=metrics,
            )
            fitted_blocks.append(accepted)
            if emit_sham:
                sham_blocks.append(
                    adapter.quantize_slot_block(_synthesize_sham_block(accepted, geom, 10_000 + stage_idx), geom)
                )
            next_temp_slot += num_s

    return CompilationResult(
        geom=geom,
        blocks=tuple(fitted_blocks),
        sham_blocks=tuple(sham_blocks),
        scorecards=tuple(scorecards),
    )
