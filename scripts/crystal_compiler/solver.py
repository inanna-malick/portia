"""In-VRAM Fisher + coaxial transport + 2-hinge pedal solver with co-mounted BF16 world guard."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
import inspect
import math
from typing import Any

import torch
import torch.nn.functional as F

from mech_interp.circuit_gpu_fitter.fisher.subcones import (
    _orthonormal_basis_f64, _polish_f32_nullspace, construct_stiefel_chordal_frame, split_into_spherical_subcones,
)
from .adapters.base import (
    ArchAdapter, CapturedCursorPoint, CursorCaptureQuery, FittedSlotBlock,
    ModelGeometry, StaticWeightEdit, allocate_non_overlapping_slots,
)
from .kernels import (
    compute_native_cursor_margins, fit_coaxial_b_dark_carriers, fit_qwen_nope_schema_bridge,
    solve_polished_subcone_diode, synthesize_fisher_proportional_slot_pair,
    synthesize_mode_plan_parrot_cloak_block, verify_comounted_bf16_world_guard,
)
from .optics import (
    CircuitProgram, CoaxialBridgeWrite, CursorHit, Gesture, ModeReadout, NopeBridgeContrast,
    ParrotGateCloakContrast, ResidencyGrade, TokenCloseContrast, TokenPairContrast, TwinBranchContrast, evaluate_focus,
)
from .scanner import (
    CausalActivationCache, IndexedGestureHits, build_deduplicated_corpus,
    index_program_on_tapes, resolve_target_direction_for_gesture, select_best_site_by_scan,
)
from .tape import EpisodeTape, SiteCoord

_PEDAL_ACCEPTS_GEOM: bool = "geom" in inspect.signature(synthesize_fisher_proportional_slot_pair).parameters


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


def _empty_scorecard(g: Gesture, site_key: str, disposition: str, item: IndexedGestureHits | None = None) -> OrganScorecard:
    fp, fn = (len(item.fit_pos), len(item.fit_neg)) if item is not None else (0, 0)
    gp, gn = (len(item.guard_pos), len(item.guard_neg)) if item is not None else (0, 0)
    return OrganScorecard(g.name, site_key, g.bank, g.residency.value, disposition, fp, fn, gp, gn, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def _build_role_separated_within_and_twin_cov(
    pos_hits: Sequence[CursorHit], x_pos: torch.Tensor, neg_hits: Sequence[CursorHit], x_neg: torch.Tensor, tapes: Sequence[EpisodeTape],
) -> tuple[list[torch.Tensor], torch.Tensor | None]:
    """Build within-world blocks separated by `(role, repo_group_id)` and `G_pair` from matched twins."""
    within_blocks: list[torch.Tensor] = []
    for role_hits, x_role in ((pos_hits, x_pos), (neg_hits, x_neg)):
        if x_role.shape[0] < 2:
            continue
        by_repo: dict[str, list[int]] = defaultdict(list)
        for row_i, hit in enumerate(role_hits):
            by_repo[tapes[hit.tape_idx].repo_group_id].append(row_i)
        within_blocks.extend(x_role[idxs].float() for idxs in by_repo.values() if len(idxs) >= 2)
    twin_pos: dict[str, list[torch.Tensor]] = defaultdict(list)
    twin_neg: dict[str, list[torch.Tensor]] = defaultdict(list)
    for row_i, hit in enumerate(pos_hits):
        if (pg := tapes[hit.tape_idx].pair_group_id) is not None:
            twin_pos[pg].append(x_pos[row_i].double())
    for row_i, hit in enumerate(neg_hits):
        if (pg := tapes[hit.tape_idx].pair_group_id) is not None:
            twin_neg[pg].append(x_neg[row_i].double())
    midpoints = [0.5 * (torch.stack(pl).mean(0) + torch.stack(nl).mean(0)) for pg, pl in twin_pos.items() if pl and (nl := twin_neg.get(pg))]
    if len(midpoints) < 2:
        return within_blocks, None
    mid_mat = torch.stack(midpoints, dim=0)
    centered = mid_mat - mid_mat.mean(dim=0, keepdim=True)
    return within_blocks, (centered.T @ centered) / max(1, centered.shape[0])


def _build_fisher_gram_f64(x_pos: torch.Tensor, within_blocks: Sequence[torch.Tensor], g_pair: torch.Tensor | None, d_model: int) -> torch.Tensor:
    scale_reg = max(1.0, float(x_pos.double().pow(2).sum(dim=1).mean().item()) / float(max(1, d_model)))
    g_reg = (24.0 * scale_reg) * torch.eye(d_model, dtype=torch.float64)
    for blk in within_blocks:
        if blk.shape[0] > 1:
            xc = blk.double() - blk.double().mean(dim=0, keepdim=True)
            g_reg = g_reg + (32.0 / float(xc.shape[0])) * (xc.T @ xc)
    return (g_reg + 32.0 * g_pair.double()) if g_pair is not None else g_reg


def _inverse_world_multiplicity_weights(hits: Sequence[CursorHit], tapes: Sequence[EpisodeTape]) -> torch.Tensor | None:
    if not hits:
        return None
    counts = Counter(tapes[h.tape_idx].repo_group_id for h in hits)
    w = torch.tensor([1.0 / float(counts[tapes[h.tape_idx].repo_group_id]) for h in hits], dtype=torch.float64)
    return w / w.sum()


def _resolve_qwen_gqa_layer(model: Any, geom: ModelGeometry, explicit_layer: int | None) -> int:
    if explicit_layer is not None:
        return int(explicit_layer)
    if geom.layer_attention_kinds:
        if gqa := [i for i, k in enumerate(geom.layer_attention_kinds) if i >= 1 and ("gqa" in k.lower() or "full" in k.lower())]:
            return gqa[-2] if len(gqa) >= 2 else gqa[-1]
    layers = getattr(getattr(model, "model", model), "layers", None)
    if layers is None and hasattr(model, "model") and hasattr(model.model, "language_model"):
        layers = getattr(model.model.language_model, "layers", None)
    if layers is not None:
        if gqa := [i for i in range(1, min(len(layers), geom.num_layers)) if hasattr(layers[i], "self_attn")]:
            return gqa[-2] if len(gqa) >= 2 else gqa[-1]
    return max(1, geom.num_layers - 1)


def _contrast_supported_by_vocab_and_tapes(g: Gesture, geom: ModelGeometry, tokenizer: Any, tapes: Sequence[EpisodeTape]) -> bool:
    c = g.contrast
    req_ids = (int(c.close_token_id),) if (isinstance(c, TokenCloseContrast) and c.close_token_id is not None) else (
        tuple(int(t) for t in (*c.promote_token_ids, *c.suppress_token_ids)) if isinstance(c, TokenPairContrast) else ()
    )
    if any(t < 0 or t >= geom.vocab_size for t in req_ids):
        return False
    if 198 in req_ids and g.bank.startswith("ModePlan:") and tokenizer is not None and callable(getattr(tokenizer, "encode", None)):
        tapes_ok = any(198 in sp.token_ids for t in tapes for sp in t.spans if sp.bank.startswith("ModePlan:")) or any(
            198 in t.target_continuation_tokens for t in tapes
        )
        try:
            enc = tokenizer.encode("\n", add_special_tokens=False)
            if isinstance(enc, (list, tuple)) and enc and (198 not in enc) and not tapes_ok:
                return False
        except Exception:
            pass
    return True


def _extract_contrast_tokens(
    g: Gesture, pos_hits: Sequence[CursorHit], neg_hits: Sequence[CursorHit], tapes: Sequence[EpisodeTape],
) -> tuple[list[int], list[int], list[tuple[int, tuple[int, ...]]] | None]:
    contrast = g.contrast.fallback_contrast if isinstance(g.contrast, CoaxialBridgeWrite) else g.contrast
    if isinstance(contrast, ModeReadout):
        pos_ids, neg_ids, rows = set(), set(), []
        for h in pos_hits:
            t = tapes[h.tape_idx]
            if (p_tok := t.router_mode_tokens.get(contrast.target_mode)) is not None:
                comps = contrast.competitor_modes or tuple(m for m in t.router_mode_tokens if m != contrast.target_mode)
                nt = tuple(t.router_mode_tokens[cm] for cm in comps if cm in t.router_mode_tokens and t.router_mode_tokens[cm] != p_tok)
                pos_ids.add(p_tok)
                neg_ids.update(nt)
                rows.append((p_tok, nt))
        return sorted(pos_ids), sorted(neg_ids - pos_ids), (rows if len(rows) == len(pos_hits) else None)
    if isinstance(contrast, TokenCloseContrast):
        c_ids, n_ids, rows_tc = set(), set(), []
        for h in pos_hits:
            t = tapes[h.tape_idx]
            if (cid := contrast.close_token_id if contrast.close_token_id is not None else t.think_close_token_id) is not None:
                c_int = int(cid)
                extra = tuple(x for x in t.plan_competitor_tokens if x != c_int) if g.bank.startswith("ModePlan:") else ()
                obs = (int(h.observed_next_token),) if (h.observed_next_token is not None and h.observed_next_token != c_int) else ()
                nt = tuple(dict.fromkeys((*obs, *extra)))
                c_ids.add(c_int)
                n_ids.update(nt)
                rows_tc.append((c_int, nt))
        return sorted(c_ids), sorted(n_ids - c_ids), (rows_tc if len(rows_tc) == len(pos_hits) else None)
    if isinstance(contrast, TokenPairContrast):
        p_set = set(contrast.promote_token_ids)
        return sorted(p_set), sorted(set(contrast.suppress_token_ids) - p_set), None
    if isinstance(contrast, TwinBranchContrast):
        p_toks = {tok for h in pos_hits for tok in tapes[h.tape_idx].target_continuation_tokens}
        n_toks = {tok for h in pos_hits for tok in tapes[h.tape_idx].competitor_continuation_tokens}
        if not p_toks:
            p_toks = {int(h.observed_next_token) for h in pos_hits if h.observed_next_token is not None}
            n_toks = {int(h.observed_next_token) for h in neg_hits if h.observed_next_token is not None}
        return sorted(p_toks), sorted(n_toks - p_toks), None
    return [], [], None


def _synthesize_sham_block(block: FittedSlotBlock, q_forb: torch.Tensor, seed: int) -> FittedSlotBlock:
    """Random-orthogonal matched-Frobenius-norm `sham_c1` control strictly inside `ker(q_forb)`."""
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _rand_matched(ref: torch.Tensor, *, col_nullspace: bool = False) -> torch.Tensor:
        raw = torch.randn(ref.shape, generator=gen, dtype=torch.float64)
        if col_nullspace and q_forb.numel() > 0:
            for _ in range(2):
                raw = raw - q_forb.T @ (q_forb @ raw)
        rn, wn = float(ref.double().norm().item()), float(raw.norm().item())
        return (raw * (rn / wn) if (wn > 1e-12 and rn > 0.0) else raw).float()

    return FittedSlotBlock(
        f"{block.leaf_name}_sham_c1", block.site, block.bank, block.residency, block.slot_lo, block.slot_hi,
        _rand_matched(block.w_gate), _rand_matched(block.w_up), _rand_matched(block.w_down, col_nullspace=True),
        block.post_conv_calibrated, block.router_weights, block.router_biases, block.alcove_habitat, {"sham_c1": 1.0},
    )


def compile_crystal_program(
    model: Any, tokenizer: Any, adapter: ArchAdapter, program: CircuitProgram, tapes: Sequence[EpisodeTape], *,
    model_id: str, checkpoint_dir: Any = None, batch_size: int = 16, enforce_guard: bool = True,
    emit_sham: bool = True, vocab_patches: Sequence[dict[str, Any]] = (),
    inkling_brakes: dict[str, Any] | None = None, static_edits: Sequence[StaticWeightEdit] = (),
) -> CompilationResult:
    """Compile `program` over `tapes` in physical `visit_step` order inside a single VRAM session."""
    geom = adapter.inspect_geometry(model, tokenizer, model_id, checkpoint_dir=checkpoint_dir)
    indexed_sorted = [
        it for _o, it in sorted(enumerate(index_program_on_tapes(program, tapes)), key=lambda p: (adapter.visit_step_index(geom, p[1].gesture.placement), p[0]))
    ]
    corpus = build_deduplicated_corpus(indexed_sorted)
    g_pos_target, g_neg_target, _ = adapter.diode_targets(geom)
    width_scale = math.sqrt(max(1.0, geom.d_model / 1024.0))

    downstream_by_bridge = {it.gesture.coaxial_from: it for it in indexed_sorted if it.gesture.coaxial_from}
    guard_pos_by_gesture = {
        (it.gesture.bank, it.gesture.name): {(h.token_ids, h.cursor_pos) for t_i, t in enumerate(tapes) if t.fold == "guard" for h in evaluate_focus(t, t_i, it.gesture.focus)}
        for it in indexed_sorted if not isinstance(it.gesture.contrast, NopeBridgeContrast)
    }
    pinned_coaxial_dst_site: dict[str, SiteCoord] = {}
    raw_accepted, mounted_blocks, scorecards = [], [], []
    forb_by_leaf: dict[str, torch.Tensor] = {}
    act_cache = CausalActivationCache()

    for item in indexed_sorted:
        g = item.gesture
        default_site_key = g.placement.wire_key if isinstance(g.placement, SiteCoord) else str(g.placement.value)

        if isinstance(g.contrast, NopeBridgeContrast):
            if geom.family != "qwen_hybrid":
                scorecards.append(_empty_scorecard(g, default_site_key, "omitted_unsupported_family", item))
                continue
            try:
                nope_res = fit_qwen_nope_schema_bridge(model, geom, tapes, gqa_layer=None, rank_r=g.contrast.rank_r, batch_size=min(batch_size, 8))
            except ValueError:
                scorecards.append(_empty_scorecard(g, default_site_key, "omitted_relational_guard", item))
                continue
            if nope_res is None:
                scorecards.append(_empty_scorecard(g, default_site_key, "omitted_insufficient_support", item))
                continue
            ddl_blk, qry_blk, nope_m = nope_res
            for nb in (adapter.quantize_slot_block(ddl_blk, geom), adapter.quantize_slot_block(qry_blk, geom)):
                raw_accepted.append(nb)
                qf_nb = adapter.forbidden_write_basis(geom, nb.site, residency=nb.residency)
                forb_by_leaf[nb.leaf_name] = _orthonormal_basis_f64(qf_nb, geom.d_model, "forbidden_write_basis") if qf_nb.numel() > 0 else torch.zeros((0, geom.d_model), dtype=torch.float64)
            mounted_blocks, _ = allocate_non_overlapping_slots(raw_accepted, base_intermediate_size=geom.base_intermediate_size)
            scorecards.append(OrganScorecard(
                g.name, qry_blk.site.wire_key, g.bank, g.residency.value, "accepted",
                int(nope_m.get("fit_pairs", len(item.fit_pos))), int(nope_m.get("fit_decoys", len(item.fit_neg))),
                int(nope_m.get("guard_pairs", len(item.guard_pos))), int(nope_m.get("guard_decoys", len(item.guard_neg))),
                qry_blk.num_slots, float(nope_m.get("fit_pos_gate_min", 0.0)), float(nope_m.get("fit_neg_gate_max", 0.0)),
                float(nope_m.get("guard_pos_gate_median", 0.0)), float(nope_m.get("guard_neg_gate_max", 0.0)),
                float(nope_m.get("guard_bg_leak_max", 0.0)), float(nope_m.get("wu_nullspace_leak", 0.0)),
            ))
            continue

        if isinstance(g.contrast, ParrotGateCloakContrast) and geom.family != "qwen_hybrid":
            scorecards.append(_empty_scorecard(g, default_site_key, "omitted_unsupported_family", item))
            continue
        if not _contrast_supported_by_vocab_and_tapes(g, geom, tokenizer, tapes) or len(item.fit_pos) < g.min_pos_rows or (len(item.fit_neg) + len(item.fit_bg)) == 0:
            scorecards.append(_empty_scorecard(g, default_site_key, "omitted_insufficient_support", item))
            continue

        gqa_layer = _resolve_qwen_gqa_layer(model, geom, g.contrast.gqa_layer) if isinstance(g.contrast, ParrotGateCloakContrast) else 0
        site = (
            (g.placement if isinstance(g.placement, SiteCoord) else SiteCoord(layer=max(0, gqa_layer - 1)))
            if isinstance(g.contrast, ParrotGateCloakContrast)
            else pinned_coaxial_dst_site.get(g.name)
            or select_best_site_by_scan(model, adapter, geom, corpus, item, tapes, mounted_blocks, batch_size=batch_size, act_cache=act_cache)
        )

        all_hits = (*item.fit_pos, *item.fit_neg, *item.fit_bg, *item.fit_siblings, *item.guard_pos, *item.guard_neg, *item.guard_bg)
        queries = [CursorCaptureQuery(seq_idx=corpus.key_to_seq_idx[(h.token_ids, h.span_banks)], token_pos=h.cursor_pos, site=site) for h in all_hits]
        acts = act_cache.fetch(model, geom=geom, adapter=adapter, corpus=corpus, queries=queries, mounted_blocks=mounted_blocks, batch_size=batch_size)

        def _gather(role_hits: Sequence[CursorHit]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, list[CapturedCursorPoint]]:
            if not role_hits:
                z = torch.zeros((0, geom.d_model), dtype=torch.float32)
                return z, z, None, []
            pts = [acts[(corpus.key_to_seq_idx[(h.token_ids, h.span_banks)], h.cursor_pos, site.wire_key)] for h in role_hits]
            coda = torch.stack([pt.coda_norm_input for pt in pts if pt.coda_norm_input is not None]) if all(pt.coda_norm_input is not None for pt in pts) else None
            return torch.stack([pt.resid_pre for pt in pts]), torch.stack([pt.mlp_in for pt in pts]), coda, pts

        r_fit_pos, x_fit_pos, coda_fit_pos, pts_fit_pos = _gather(item.fit_pos)
        r_fit_neg, x_fit_neg, _, _ = _gather(item.fit_neg)
        _, x_fit_bg, _, _ = _gather(item.fit_bg)
        _, x_fit_sib, _, _ = _gather(item.fit_siblings)
        _, x_grd_pos, _, pts_grd_pos = _gather(item.guard_pos)
        _, x_grd_neg, _, _ = _gather(item.guard_neg)
        _, x_grd_bg, _, _ = _gather(item.guard_bg)

        within_blocks, g_pair = _build_role_separated_within_and_twin_cov(item.fit_pos, x_fit_pos, item.fit_neg, x_fit_neg, tapes)
        q_forb = adapter.forbidden_write_basis(geom, site, x_fit_pos, residency=g.residency)
        q_forb_f64 = _orthonormal_basis_f64(q_forb, geom.d_model, "forbidden_write_basis") if q_forb.numel() > 0 else torch.zeros((0, geom.d_model), dtype=torch.float64)

        y_pos_all, g_reg_f64, act_grd_pos = None, None, None
        if isinstance(g.contrast, ParrotGateCloakContrast):
            raw_cloak = synthesize_mode_plan_parrot_cloak_block(
                model, geom, src_layer=site.layer, gqa_layer=gqa_layer, bank=g.bank, x_parrot_pos=x_fit_pos, r_parrot_pos=r_fit_pos,
                x_off_and_select=[t for t in (x_fit_neg, x_fit_bg) if t.shape[0] > 0], within_blocks=within_blocks,
                max_heads=g.contrast.max_heads, angle_rad=g.angle_rad, leaf_name=g.name,
            )
            cand_block = adapter.quantize_slot_block(raw_cloak, geom)
            cloak_act = adapter.eval_gated_activation(geom, x_fit_pos @ cand_block.w_gate.T, x_fit_pos @ cand_block.w_up.T)
            cloak_disp = (cloak_act @ cand_block.w_down.T).mean(dim=0).double()
            target_dir = cloak_disp if float(cloak_disp.norm().item()) > 1e-12 else cand_block.w_down[:, 0].double()
            num_subcones = cand_block.num_slots
        else:
            if isinstance(g.contrast, CoaxialBridgeWrite):
                if (dst_item := downstream_by_bridge.get(g.contrast.bridge_id) or downstream_by_bridge.get(g.name)) is not None:
                    has_dst_sup = len(dst_item.fit_pos) >= dst_item.gesture.min_pos_rows and (len(dst_item.fit_neg) + len(dst_item.fit_bg)) > 0
                    dst_site = dst_item.gesture.placement if isinstance(dst_item.gesture.placement, SiteCoord) else (
                        select_best_site_by_scan(model, adapter, geom, corpus, dst_item, tapes, mounted_blocks, batch_size=batch_size, act_cache=act_cache)
                        if has_dst_sup else adapter.candidate_sites(geom, dst_item.gesture.placement)[-1]
                    )
                    dst_layer = min(geom.num_layers - 1, max(site.layer + 1, dst_site.layer))
                    pinned_coaxial_dst_site[dst_item.gesture.name] = SiteCoord(layer=dst_layer, visit=dst_site.visit)
                else:
                    dst_layer = min(geom.num_layers - 1, site.layer + 1)
                coax = fit_coaxial_b_dark_carriers(
                    model, geom, [h.token_ids for h in item.fit_pos[:24]], q_forb_f64,
                    src_layer=site.layer, dst_layer=dst_layer, num_carriers=1, probe_rank=g.contrast.probe_rank, fd_eps=g.contrast.fd_eps,
                )
                b_vec = coax.b_dark[:, 0] if (coax.b_dark.ndim == 2 and coax.b_dark.shape[0] == geom.d_model) else coax.b_dark.reshape(-1, geom.d_model)[0]
                target_dir = F.normalize(b_vec.double(), dim=0)
            elif isinstance(g.contrast, TwinBranchContrast) and not any(tapes[h.tape_idx].target_continuation_tokens for h in item.fit_pos):
                p_obs, n_obs, _ = _extract_contrast_tokens(g, item.fit_pos, item.fit_neg, tapes)
                target_dir = adapter.readout_direction(geom, p_obs, n_obs, coda_states=coda_fit_pos, cursor_points=pts_fit_pos) if p_obs else resolve_target_direction_for_gesture(
                    g, item.fit_pos, item.fit_neg, tapes, adapter, geom, r_fit_pos, r_fit_neg if r_fit_neg.shape[0] > 0 else None, coda_fit_pos, pts_fit_pos
                )
            else:
                target_dir = resolve_target_direction_for_gesture(
                    g, item.fit_pos, item.fit_neg, tapes, adapter, geom, r_fit_pos, r_fit_neg if r_fit_neg.shape[0] > 0 else None, coda_fit_pos, pts_fit_pos
                )

            if g.pedal is not None:
                p_toks, n_toks, r_contrasts = _extract_contrast_tokens(g, item.fit_pos, item.fit_neg, tapes)
                y_pos_all = compute_native_cursor_margins(pts_fit_pos, geom, p_toks, n_toks, per_row_contrasts=r_contrasts)
                g_reg_f64 = _build_fisher_gram_f64(x_fit_pos, within_blocks, g_pair, geom.d_model)
                if len(pts_grd_pos) > 0:
                    _, _, r_grd_c = _extract_contrast_tokens(g, item.guard_pos, item.guard_neg, tapes)
                    y_grd_pos = compute_native_cursor_margins(pts_grd_pos, geom, p_toks, n_toks, per_row_contrasts=r_grd_c)
                    act_grd_pos = (y_grd_pos < (g.pedal.tau_margin - 0.35)).to(device=x_grd_pos.device)

            subcone_xs = split_into_spherical_subcones(x_fit_pos, min_internal_cos=0.88, max_subcones=max(1, g.max_subcones), min_cluster_size=max(2, g.min_pos_rows // 2))
            centroids = torch.stack([F.normalize(sx.mean(dim=0), dim=0) for sx in subcone_xs], dim=0)
            assign = (F.normalize(x_fit_pos, dim=-1) @ centroids.T).argmax(dim=1)
            pos_weights_all = _inverse_world_multiplicity_weights(item.fit_pos, tapes)
            wg_blocks, wu_blocks, wd_blocks = [], [], []
            neg_blocks_base = [b for b in (x_fit_neg,) if b.shape[0] > 0]
            q_opt, sib_opt = (q_forb_f64 if q_forb_f64.numel() > 0 else None), (x_fit_sib if x_fit_sib.shape[0] > 0 else None)

            for sc_idx in range(len(subcone_xs)):
                mask = assign == sc_idx
                if int(mask.sum().item()) == 0:
                    continue
                xp_sc, rp_sc = x_fit_pos[mask], r_fit_pos[mask]
                sc_mass = pos_weights_all[mask] if pos_weights_all is not None else None
                if sc_mass is not None and float(sc_mass.sum().item()) > 0.0:
                    sc_mass = sc_mass / sc_mass.sum()
                eff_negs = [*neg_blocks_base, *([x_fit_pos[~mask]] if int((~mask).sum().item()) > 0 else [])]
                eff_bg = x_fit_bg if x_fit_bg.shape[0] > 0 else (x_fit_neg if x_fit_neg.shape[0] > 0 else xp_sc[:0])
                if not eff_negs and eff_bg.shape[0] > 0:
                    eff_negs = [eff_bg]
                wg, wu = solve_polished_subcone_diode(
                    xp_sc, eff_negs, eff_bg, within_blocks, g_pair=g_pair, same_mode_siblings=sib_opt,
                    g_pos=g_pos_target, g_neg=g_neg_target, pos_mass=sc_mass, q_preserve_gate=q_opt, max_l2_leak=0.25,
                )
                if isinstance(g.contrast, CoaxialBridgeWrite):
                    if not ((mean_act := float(adapter.eval_gated_activation(geom, xp_sc @ wg, xp_sc @ wu).mean().item())) > 1e-4):
                        continue
                    raw_col = target_dir * (float(rp_sc.double().norm(dim=1).median().item()) * math.tan(g.angle_rad) / mean_act)
                    d_col = _polish_f32_nullspace(raw_col, q_forb_f64) if q_opt is not None else raw_col.float()
                    wg_blocks.append(wg.unsqueeze(0)); wu_blocks.append(wu.unsqueeze(0)); wd_blocks.append(d_col.unsqueeze(1))
                    continue

                frame = construct_stiefel_chordal_frame(rp_sc, target_dir, g.angle_rad, positive_mass=sc_mass, w_u_top_basis=q_opt)
                rad = frame.effective_radius if frame.effective_radius > 1e-12 else frame.residual_radius
                ang = frame.effective_angle_rad if frame.effective_radius > 1e-12 else frame.angle_rad
                unit_chord = frame.h_radial_hat * (rad * (math.cos(ang) - 1.0)) + frame.v_tangent_hat * (rad * math.sin(ang))

                if g.pedal is not None and y_pos_all is not None and g_reg_f64 is not None:
                    d_chord = _polish_f32_nullspace(unit_chord, q_forb_f64) if q_opt is not None else unit_chord.float()
                    eff_k = min(g.pedal.k_steep, 16.0) if geom.gate_softcap is not None else g.pedal.k_steep
                    wg_p, wu_p, wd_p = synthesize_fisher_proportional_slot_pair(
                        xp_sc, y_pos_all[mask], eff_negs, eff_bg, wg, wu, d_chord, g_reg_f64,
                        tau=g.pedal.tau_margin, delta_sat=g.pedal.delta_sat, g_pos=g_pos_target, k_steep=eff_k,
                        pos_mass=sc_mass, q_forb=q_opt, max_l2_leak=0.25, **({"geom": geom} if _PEDAL_ACCEPTS_GEOM else {}),
                    )
                    wg_blocks.append(wg_p); wu_blocks.append(wu_p); wd_blocks.append(wd_p)
                else:
                    if not ((mean_act := float(adapter.eval_gated_activation(geom, xp_sc @ wg, xp_sc @ wu).mean().item())) > 1e-4):
                        continue
                    d_col = _polish_f32_nullspace(unit_chord / mean_act, q_forb_f64) if q_opt is not None else (unit_chord / mean_act).float()
                    wg_blocks.append(wg.unsqueeze(0)); wu_blocks.append(wu.unsqueeze(0)); wd_blocks.append(d_col.unsqueeze(1))

            if not wg_blocks:
                scorecards.append(_empty_scorecard(g, site.wire_key, "omitted_degenerate_activation", item))
                continue
            num_subcones = len(wg_blocks)
            w_gate_cat, w_up_cat, w_down_cat = torch.cat(wg_blocks, dim=0), torch.cat(wu_blocks, dim=0), torch.cat(wd_blocks, dim=1).contiguous()
            cand_block = adapter.quantize_slot_block(FittedSlotBlock(
                g.name, site, g.bank, g.residency, geom.base_intermediate_size,
                geom.base_intermediate_size + int(w_gate_cat.shape[0]), w_gate_cat, w_up_cat, w_down_cat,
                post_conv_calibrated=(geom.gate_softcap is not None),
            ), geom)

        fit_pos_g = float((x_fit_pos @ cand_block.w_gate.T).max(dim=1).values.min().item())
        fit_neg_cat = torch.cat([t for t in (x_fit_neg, x_fit_bg) if t.shape[0] > 0], dim=0)
        fit_neg_g = float((fit_neg_cat @ cand_block.w_gate.T).max().item()) if fit_neg_cat.shape[0] > 0 else g_neg_target
        grd_pos_med = float((x_grd_pos @ cand_block.w_gate.T).max(dim=1).values.median().item()) if x_grd_pos.shape[0] > 0 else 0.0
        grd_neg_hits = item.guard_neg if item.guard_neg else item.guard_bg
        x_grd_neg_eff = x_grd_neg if item.guard_neg else x_grd_bg
        x_grd_bg_eff = x_grd_bg if (item.guard_neg and x_grd_bg.shape[0] > 0) else None
        grd_neg_max = float((x_grd_neg_eff @ cand_block.w_gate.T).max().item()) if x_grd_neg_eff.shape[0] > 0 else 0.0

        co_mounted = [b for b in mounted_blocks if b.site == site and (b.bank == g.bank or b.residency is ResidencyGrade.STATIC_TRUNK)]
        co_leaf_names = {b.leaf_name for b in co_mounted if b.bank == g.bank}
        other_guard_pos = set().union(*(ks for (bnk, gn), ks in guard_pos_by_gesture.items() if bnk == g.bank and gn in co_leaf_names)) if co_leaf_names else set()
        commanded_neg_mask = torch.tensor([(h.token_ids, h.cursor_pos) in other_guard_pos for h in grd_neg_hits], dtype=torch.bool)

        extra_m: dict[str, float] = {}
        if enforce_guard:
            gr = verify_comounted_bf16_world_guard(
                geom, cand_block, co_mounted, x_grd_pos=x_grd_pos,
                pos_worlds=[tapes[h.tape_idx].repo_group_id for h in item.guard_pos], target_dir=target_dir,
                x_grd_neg=x_grd_neg_eff, neg_worlds=[tapes[h.tape_idx].repo_group_id for h in grd_neg_hits],
                commanded_neg_mask=commanded_neg_mask, active_pos_mask=act_grd_pos, x_grd_bg=x_grd_bg_eff,
                q_forb_f64=q_forb_f64 if q_forb_f64.numel() > 0 else None,
            )
            guard_ok, disp_status = bool(gr.accepted), str(gr.disposition)
            grd_bg_leak, wu_leak, grd_neg_stat = float(gr.bg_p95_bf16_l2), float(gr.wu_nullspace_leak), float(gr.worst_world_uncommanded_neg_bf16_l2)
            extra_m = {"worst_world_pos_signed_write": float(gr.worst_world_pos_signed_write), "worst_world_uncommanded_neg_bf16_l2": grd_neg_stat, **{str(k): float(v) for k, v in gr.metrics.items()}}
        else:
            wu_leak = float((q_forb_f64 @ cand_block.w_down.double()).norm().item()) if q_forb_f64.numel() > 0 else 0.0
            guard_ok, disp_status = (wu_leak <= (0.08 * width_scale)), ("accepted" if wu_leak <= (0.08 * width_scale) else "omitted_nullspace_leak")
            grd_bg_leak, grd_neg_stat = 0.0, 0.0

        card_m = {
            "fit_pos_gate_min": fit_pos_g, "fit_neg_gate_max": fit_neg_g, "guard_pos_gate_median": grd_pos_med,
            "guard_neg_gate_max": grd_neg_max, "guard_neg_gate_p85": grd_neg_stat, "guard_bg_leak_max": grd_bg_leak, "wu_nullspace_leak": wu_leak,
        }
        scorecards.append(OrganScorecard(g.name, site.wire_key, g.bank, g.residency.value, disp_status, len(item.fit_pos), len(item.fit_neg), len(item.guard_pos), len(item.guard_neg), num_subcones, **card_m))
        if guard_ok:
            accepted = replace(cand_block, metrics={**cand_block.metrics, **card_m, **extra_m})
            raw_accepted.append(accepted)
            forb_by_leaf[accepted.leaf_name] = q_forb_f64
            mounted_blocks, _ = allocate_non_overlapping_slots(raw_accepted, base_intermediate_size=geom.base_intermediate_size)

    sham_blocks = [
        adapter.quantize_slot_block(_synthesize_sham_block(blk, forb_by_leaf.get(blk.leaf_name, torch.zeros((0, geom.d_model), dtype=torch.float64)), 10_000 + idx), geom)
        for idx, blk in enumerate(mounted_blocks)
    ] if (emit_sham and mounted_blocks) else []

    return CompilationResult(geom, tuple(mounted_blocks), tuple(sham_blocks), tuple(scorecards), tuple(vocab_patches), inkling_brakes, tuple(static_edits))
