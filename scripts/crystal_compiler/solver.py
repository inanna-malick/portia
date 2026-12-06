"""In-VRAM Fisher + BoundedSocSlack + 1-Slot `StiefelChordalFrame` solver with clean `G_pair` & `Guard` gates."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn.functional as F

from mech_interp.circuit_gpu_fitter.fisher.subcones import (
    _orthonormal_basis_f64,
    _polish_f32_nullspace,
    construct_stiefel_chordal_frame,
    solve_fisher_reverse_bias_slot_pair,
    split_into_spherical_subcones,
)

from .adapters.base import (
    ArchAdapter,
    CapturedCursorPoint,
    CursorCaptureQuery,
    FittedSlotBlock,
    ModelGeometry,
    StaticWeightEdit,
    allocate_non_overlapping_slots,
)
from .optics import CircuitProgram, CursorHit
from .scanner import (
    CausalActivationCache,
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
    guard_neg_gate_p85: float = 0.0


@dataclass(frozen=True)
class CompilationResult:
    """Complete in-VRAM compilation output (`blocks`, `sham_blocks`, `scorecards`, `vocab_patches`, `inkling_brakes`)."""

    geom: ModelGeometry
    blocks: tuple[FittedSlotBlock, ...]
    sham_blocks: tuple[FittedSlotBlock, ...]
    scorecards: tuple[OrganScorecard, ...]
    vocab_patches: tuple[dict[str, Any], ...] = ()
    inkling_brakes: dict[str, Any] | None = None
    static_edits: tuple[StaticWeightEdit, ...] = ()


def _build_role_separated_within_and_twin_cov(
    pos_hits: Sequence[CursorHit],
    x_pos: torch.Tensor,
    neg_hits: Sequence[CursorHit],
    x_neg: torch.Tensor,
    tapes: Sequence[EpisodeTape],
) -> tuple[list[torch.Tensor], torch.Tensor | None]:
    """Build within-world blocks strictly separated by `(role, repo_group_id)` (`0` `Pos - Neg` cancellation!)
    and `G_pair` strictly from matched `pair_group_id` (`is not None`) counterfactual twin forks."""
    within_blocks: list[torch.Tensor] = []
    for role_hits, x_role in ((pos_hits, x_pos), (neg_hits, x_neg)):
        if x_role.shape[0] < 2:
            continue
        by_repo: dict[str, list[int]] = defaultdict(list)
        for row_i, hit in enumerate(role_hits):
            by_repo[tapes[hit.tape_idx].repo_group_id].append(row_i)
        for indices in by_repo.values():
            if len(indices) >= 2:
                within_blocks.append(x_role[indices].float())

    twin_pos: dict[str, list[torch.Tensor]] = defaultdict(list)
    twin_neg: dict[str, list[torch.Tensor]] = defaultdict(list)
    for row_i, hit in enumerate(pos_hits):
        pg = tapes[hit.tape_idx].pair_group_id
        if pg is not None:
            twin_pos[pg].append(x_pos[row_i].double())
    for row_i, hit in enumerate(neg_hits):
        pg = tapes[hit.tape_idx].pair_group_id
        if pg is not None:
            twin_neg[pg].append(x_neg[row_i].double())

    midpoints: list[torch.Tensor] = []
    for pg, p_list in twin_pos.items():
        n_list = twin_neg.get(pg)
        if p_list and n_list:
            p_mean = torch.stack(p_list, dim=0).mean(dim=0)
            n_mean = torch.stack(n_list, dim=0).mean(dim=0)
            midpoints.append(0.5 * (p_mean + n_mean))

    if len(midpoints) < 2:
        return within_blocks, None
    mid_mat = torch.stack(midpoints, dim=0)
    centered_mid = mid_mat - mid_mat.mean(dim=0, keepdim=True)
    g_pair = (centered_mid.T @ centered_mid) / max(1, centered_mid.shape[0])
    return within_blocks, g_pair


def _inverse_world_multiplicity_weights(hits: Sequence[CursorHit], tapes: Sequence[EpisodeTape]) -> torch.Tensor | None:
    if not hits:
        return None
    counts = Counter(tapes[h.tape_idx].repo_group_id for h in hits)
    w = torch.tensor([1.0 / float(counts[tapes[h.tape_idx].repo_group_id]) for h in hits], dtype=torch.float64)
    return w / w.sum()


def _synthesize_sham_block(
    block: FittedSlotBlock,
    q_forb: torch.Tensor,
    seed: int,
) -> FittedSlotBlock:
    """Random-orthogonal matched-Frobenius-norm `sham_c1` control strictly inside `ker(q_forb)`."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    def _rand_matched(ref: torch.Tensor, *, col_nullspace: bool = False) -> torch.Tensor:
        raw = torch.randn(ref.shape, generator=gen, dtype=torch.float64)
        if col_nullspace and q_forb.numel() > 0:
            for _ in range(2):
                raw = raw - q_forb.T @ (q_forb @ raw)
        ref_norm = float(ref.double().norm().item())
        raw_norm = float(raw.norm().item())
        if raw_norm > 1e-12 and ref_norm > 0.0:
            raw = raw * (ref_norm / raw_norm)
        return raw.float()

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
        post_conv_calibrated=block.post_conv_calibrated,
        router_weights=block.router_weights,
        router_biases=block.router_biases,
        alcove_habitat=block.alcove_habitat,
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
    checkpoint_dir: Any = None,
    batch_size: int = 16,
    enforce_guard: bool = True,
    emit_sham: bool = True,
    vocab_patches: Sequence[dict[str, Any]] = (),
    inkling_brakes: dict[str, Any] | None = None,
    static_edits: Sequence[StaticWeightEdit] = (),
) -> CompilationResult:
    """Compile `program` over `tapes` in physical `visit_step` order inside a single VRAM session."""
    geom = adapter.inspect_geometry(model, tokenizer, model_id, checkpoint_dir=checkpoint_dir)
    indexed_all = index_program_on_tapes(program, tapes)
    indexed_sorted = [
        item
        for _ord, item in sorted(
            enumerate(indexed_all),
            key=lambda pair: (adapter.visit_step_index(geom, pair[1].gesture.placement), pair[0]),
        )
    ]
    corpus = build_deduplicated_corpus(indexed_sorted)
    g_pos_target, g_neg_target, max_guard_neg = adapter.diode_targets(geom)
    width_scale = math.sqrt(max(1.0, geom.d_model / 1024.0))

    raw_accepted: list[FittedSlotBlock] = []
    mounted_blocks: list[FittedSlotBlock] = []
    scorecards: list[OrganScorecard] = []
    forb_by_leaf: dict[str, torch.Tensor] = {}
    act_cache = CausalActivationCache()

    for item in indexed_sorted:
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
            model,
            adapter,
            geom,
            corpus,
            item,
            tapes,
            mounted_blocks,
            batch_size=batch_size,
            act_cache=act_cache,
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
        acts = act_cache.fetch(
            model, geom=geom, adapter=adapter, corpus=corpus, queries=queries, mounted_blocks=mounted_blocks, batch_size=batch_size
        )

        def _gather(
            role_hits: Sequence[CursorHit],
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, list[CapturedCursorPoint]]:
            if not role_hits:
                z = torch.zeros((0, geom.d_model), dtype=torch.float32)
                return z, z, None, []
            pts = [
                acts[(corpus.key_to_seq_idx[(h.token_ids, h.span_banks)], h.cursor_pos, site.wire_key)]
                for h in role_hits
            ]
            coda = (
                torch.stack([pt.coda_norm_input for pt in pts if pt.coda_norm_input is not None])
                if all(pt.coda_norm_input is not None for pt in pts)
                else None
            )
            return (
                torch.stack([pt.resid_pre for pt in pts]),
                torch.stack([pt.mlp_in for pt in pts]),
                coda,
                pts,
            )

        r_fit_pos, x_fit_pos, coda_fit_pos, pts_fit_pos = _gather(item.fit_pos)
        r_fit_neg, x_fit_neg, _, _ = _gather(item.fit_neg)
        _, x_fit_bg, _, _ = _gather(item.fit_bg)
        _, x_grd_pos, _, _ = _gather(item.guard_pos)
        _, x_grd_neg, _, _ = _gather(item.guard_neg)
        _, x_grd_bg, _, _ = _gather(item.guard_bg)

        target_dir = resolve_target_direction_for_gesture(
            g,
            item.fit_pos,
            item.fit_neg,
            tapes,
            adapter,
            geom,
            pos_resids=r_fit_pos,
            neg_resids=r_fit_neg if r_fit_neg.shape[0] > 0 else None,
            pos_coda_states=coda_fit_pos,
            pos_cursor_points=pts_fit_pos,
        )

        within_blocks, g_pair = _build_role_separated_within_and_twin_cov(
            item.fit_pos, x_fit_pos, item.fit_neg, x_fit_neg, tapes
        )
        q_forb = adapter.forbidden_write_basis(geom, site, x_fit_pos, residency=g.residency)
        q_forb_f64 = (
            _orthonormal_basis_f64(q_forb, geom.d_model, "forbidden_write_basis")
            if q_forb.numel() > 0
            else torch.zeros((0, geom.d_model), dtype=torch.float64)
        )

        subcone_xs = split_into_spherical_subcones(
            x_fit_pos,
            min_internal_cos=0.88,
            max_subcones=max(1, g.max_subcones),
            min_cluster_size=max(2, g.min_pos_rows // 2),
        )
        centroids = torch.stack([F.normalize(sx.mean(dim=0), dim=0) for sx in subcone_xs], dim=0)
        assign = (F.normalize(x_fit_pos, dim=-1) @ centroids.T).argmax(dim=1)
        pos_weights_all = _inverse_world_multiplicity_weights(item.fit_pos, tapes)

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
            sc_mass = pos_weights_all[mask] if pos_weights_all is not None else None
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
                g_pos=g_pos_target,
                g_neg=g_neg_target,
                u_pos=1.0,
                positive_mass=sc_mass if (sc_mass is not None and len(eff_negs) == 1) else None,
                q_preserve_gate=q_forb_f64 if q_forb_f64.numel() > 0 else None,
                max_l2_leak=0.25,
            )
            act_pos = adapter.eval_gated_activation(geom, xp_sc @ wg, xp_sc @ wu)
            mean_act = float(act_pos.mean().item())
            if not (mean_act > 1e-4):
                continue
            frame = construct_stiefel_chordal_frame(
                rp_sc,
                target_dir,
                g.angle_rad,
                positive_mass=sc_mass,
                w_u_top_basis=q_forb_f64 if q_forb_f64.numel() > 0 else None,
            )
            rad = frame.effective_radius if frame.effective_radius > 1e-12 else frame.residual_radius
            ang = frame.effective_angle_rad if frame.effective_radius > 1e-12 else frame.angle_rad
            chord_f64 = (
                frame.h_radial_hat * (rad * (math.cos(ang) - 1.0) / mean_act)
                + frame.v_tangent_hat * (rad * math.sin(ang) / mean_act)
            )
            d_col = (
                _polish_f32_nullspace(chord_f64, q_forb_f64)
                if q_forb_f64.numel() > 0
                else chord_f64.float()
            )
            wg_rows.append(wg)
            wu_rows.append(wu)
            wd_cols.append(d_col)

        if not wg_rows:
            continue

        num_s = len(wg_rows)
        cand_block = adapter.quantize_slot_block(
            FittedSlotBlock(
                leaf_name=g.name,
                site=site,
                bank=g.bank,
                residency=g.residency,
                slot_lo=geom.base_intermediate_size,
                slot_hi=geom.base_intermediate_size + num_s,
                w_gate=torch.stack(wg_rows, dim=0),
                w_up=torch.stack(wu_rows, dim=0),
                w_down=torch.stack(wd_cols, dim=1).contiguous(),
                post_conv_calibrated=(geom.gate_softcap is not None),
            ),
            geom,
        )

        fit_pos_g = (x_fit_pos @ cand_block.w_gate.T).max(dim=1).values
        fit_neg_cat = torch.cat([t for t in (x_fit_neg, x_fit_bg) if t.shape[0] > 0], dim=0)
        fit_neg_g = (fit_neg_cat @ cand_block.w_gate.T).max() if fit_neg_cat.shape[0] > 0 else torch.tensor(g_neg_target)

        has_guard_pos = x_grd_pos.shape[0] > 0
        grd_neg_cat = (
            torch.cat([t for t in (x_grd_neg, x_grd_bg) if t.shape[0] > 0], dim=0)
            if (x_grd_neg.shape[0] + x_grd_bg.shape[0]) > 0
            else torch.zeros((0, geom.d_model), dtype=torch.float32)
        )
        has_guard_neg = grd_neg_cat.shape[0] > 0

        grd_pos_med = (
            float((x_grd_pos @ cand_block.w_gate.T).max(dim=1).values.median().item())
            if has_guard_pos
            else float("nan")
        )
        if has_guard_neg:
            grd_neg_row_max = (grd_neg_cat @ cand_block.w_gate.T).max(dim=1).values
            grd_neg_max = float(grd_neg_row_max.max().item())
            grd_neg_p85 = float(torch.quantile(grd_neg_row_max, 0.85).item())
        else:
            grd_neg_max = float("nan")
            grd_neg_p85 = float("nan")

        if x_grd_bg.shape[0] > 0:
            bg_act = adapter.eval_gated_activation(geom, x_grd_bg @ cand_block.w_gate.T, x_grd_bg @ cand_block.w_up.T)
            bg_disp = (bg_act @ cand_block.w_down.T).norm(dim=1)
            grd_bg_leak = float(torch.quantile(bg_disp, 0.95).item())
        else:
            grd_bg_leak = 0.0

        wu_leak = (
            float((q_forb_f64 @ cand_block.w_down.double()).norm().item())
            if q_forb_f64.numel() > 0
            else 0.0
        )

        wu_ceiling = 0.08 * width_scale
        bg_ceiling = 0.50 * width_scale
        # Accept when positive median fires (> 0.5), >= 85% of unseen Guard negatives stay <= max(0.0, max_guard_neg)
        # with >= 2.0-logit median-to-p85 separation, background p95 write leak stays bounded, and W_U_top leak <= ceiling.
        neg_p85_ceiling = max(0.0, max_guard_neg)
        if enforce_guard:
            if not (has_guard_pos and has_guard_neg):
                guard_ok, disp_status = False, "omitted_insufficient_guard_support"
            elif not (
                grd_pos_med > 0.5
                and grd_neg_p85 <= neg_p85_ceiling
                and (grd_pos_med - grd_neg_p85) >= 2.0
                and grd_bg_leak <= bg_ceiling
                and wu_leak <= wu_ceiling
            ):
                guard_ok, disp_status = False, "omitted_guard_margin"
            else:
                guard_ok, disp_status = True, "accepted"
        else:
            guard_ok = wu_leak <= wu_ceiling
            disp_status = "accepted" if guard_ok else "omitted_nullspace_leak"

        metrics = {
            "fit_pos_gate_min": float(fit_pos_g.min().item()),
            "fit_neg_gate_max": float(fit_neg_g.item()),
            "guard_pos_gate_median": 0.0 if math.isnan(grd_pos_med) else grd_pos_med,
            "guard_neg_gate_max": 0.0 if math.isnan(grd_neg_max) else grd_neg_max,
            "guard_neg_gate_p85": 0.0 if math.isnan(grd_neg_p85) else grd_neg_p85,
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
                subcones=num_s,
                **metrics,
            )
        )
        if guard_ok:
            accepted = FittedSlotBlock(
                leaf_name=cand_block.leaf_name,
                site=cand_block.site,
                bank=cand_block.bank,
                residency=cand_block.residency,
                slot_lo=cand_block.slot_lo,
                slot_hi=cand_block.slot_hi,
                w_gate=cand_block.w_gate,
                w_up=cand_block.w_up,
                w_down=cand_block.w_down,
                post_conv_calibrated=cand_block.post_conv_calibrated,
                router_weights=cand_block.router_weights,
                router_biases=cand_block.router_biases,
                alcove_habitat=cand_block.alcove_habitat,
                metrics=metrics,
            )
            raw_accepted.append(accepted)
            forb_by_leaf[accepted.leaf_name] = q_forb_f64
            mounted_blocks, _ = allocate_non_overlapping_slots(
                raw_accepted, base_intermediate_size=geom.base_intermediate_size
            )

    sham_blocks: list[FittedSlotBlock] = []
    if emit_sham and mounted_blocks:
        for idx, blk in enumerate(mounted_blocks):
            qf = forb_by_leaf.get(blk.leaf_name, torch.zeros((0, geom.d_model), dtype=torch.float64))
            sham_blocks.append(adapter.quantize_slot_block(_synthesize_sham_block(blk, qf, 10_000 + idx), geom))

    return CompilationResult(
        geom=geom,
        blocks=tuple(mounted_blocks),
        sham_blocks=tuple(sham_blocks),
        scorecards=tuple(scorecards),
        vocab_patches=tuple(vocab_patches),
        inkling_brakes=inkling_brakes,
        static_edits=tuple(static_edits),
    )
