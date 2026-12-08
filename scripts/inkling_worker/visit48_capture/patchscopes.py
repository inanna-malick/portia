"""Three-pass batched patchscope replay and open-ended decoding."""
from __future__ import annotations

from typing import Any

from .. import visit48_capture as _pkg
from .coda_interview import (
    CLOCK4_COORDS,
    DEFAULT_CHOIR_PROMPTS,
    PASS2_EXIT_CLOCK4_POLARITY,
    PASS2_EXIT_REFERENCE_RMS,
    _build_collared_tml_prompt,
    _is_block2_loop_visit,
    _paired_block2_exit_visit,
    make_coda_patchscope_layer_executor,
    normalize_clock_tensor_for_coda_entry,
    run_bicameral_coda_interview,
)

__all__ = [
    "CLOCK4_COORDS",
    "DEFAULT_CHOIR_PROMPTS",
    "PASS2_EXIT_CLOCK4_POLARITY",
    "PASS2_EXIT_REFERENCE_RMS",
    "make_coda_patchscope_layer_executor",
    "normalize_clock_tensor_for_coda_entry",
    "run_bicameral_coda_interview",
    "run_patchscopes_three_passes",
]


def run_patchscopes_three_passes(
    engine: Any,
    req: dict[str, Any],
    *,
    kv_slot: str | None = None,
) -> dict[str, Any]:
    """Patch Pass 1 / Pass 2 / Pass 3 hidden states at any source cursor into a target inspection
    prompt across a single `[B=3, ...]` batched `run_48_visit_pass` rollout (`Visit-42` `BlockAttnRes`
    `Tower 2/3` bundle + `CLOCK4` polarity normalization + `4`-token `ShortConv` collar)."""
    import torch
    from worker_common.banks import (
        LoopSiteKey,
        coord_to_visit_step,
        parse_canonical_site_key,
        visit_step_to_coord,
    )
    from worker_common.inkling_loop_pass import run_48_visit_pass
    from worker_common.sampling import sample_next_token
    from worker_common.utf8_stream import IncrementalUtf8Decoder
    from ..kv_snapshots import create_inkling_loop_cache

    topo = engine.topology
    dev = engine.device
    if kv_slot is not None and hasattr(engine, "_assert_slot_not_poisoned"):
        engine._assert_slot_not_poisoned(kv_slot)
    active_sb = engine.resolve_slot_sidecar_bank(slot_id=kv_slot, req=req, mutate_slot=False)
    backbone = _pkg.unwrap_inkling_text_backbone(active_sb.effective_model(engine.model))
    cfg = backbone.text_config

    raw_src_ids = req.get("source_token_ids") or req.get("prompt_token_ids")
    raw_src_text = req.get("source_wire_text") or req.get("source_prompt") or req.get("prompt_wire")
    if isinstance(raw_src_ids, list) and raw_src_ids:
        src_ids = [int(t) for t in raw_src_ids]
    elif isinstance(raw_src_text, str) and raw_src_text:
        from ..engine import tokenize_tml_v0_wire_text

        src_ids = tokenize_tml_v0_wire_text(raw_src_text, engine.plain_codec)
    elif kv_slot is not None and kv_slot in engine._kv_slots and engine._kv_slots[kv_slot].session_token_ids:
        slot_ref = engine._kv_slots[kv_slot]
        if hasattr(engine, "_overlay_identity_for_bank"):
            expected_ov = engine._overlay_identity_for_bank(active_sb)
            cached_ov = getattr(slot_ref, "compiled_overlay_sha", None)
            if cached_ov is not None and cached_ov != expected_ov:
                raise ValueError(
                    f"warm slot {kv_slot!r} has compiled_overlay_sha={cached_ov!r}, "
                    f"which does not match requested Patchscopes overlay {expected_ov!r}"
                )
        src_ids = list(slot_ref.session_token_ids)
    else:
        raise ValueError(
            "probe_patchscopes_passes requires source_token_ids, source_wire_text/prompt_wire, or a non-empty kv_slot"
        )
    if not src_ids:
        raise ValueError("probe_patchscopes_passes resolved empty source token sequence")

    raw_cursor = int(req.get("cursor_pos", req.get("source_cursor_pos", req.get("source_cursor", -1))))
    src_cursor = raw_cursor if raw_cursor >= 0 else (len(src_ids) + raw_cursor)
    if not 0 <= src_cursor < len(src_ids):
        raise ValueError(f"cursor_pos {raw_cursor} out of bounds for source length {len(src_ids)}")

    default_loop_exit_layer = topo.prelude_layers + topo.loop_layers - 1
    source_layer = int(req.get("source_layer", default_loop_exit_layer))
    raw_pass_visits = req.get("pass_visits")
    if isinstance(raw_pass_visits, list) and raw_pass_visits:
        pass_visits = [
            coord_to_visit_step(parse_canonical_site_key(pv, topo), topo) if isinstance(pv, str) else int(pv)
            for pv in raw_pass_visits
        ]
    else:
        if not topo.prelude_layers <= source_layer < (topo.prelude_layers + topo.loop_layers):
            raise ValueError(
                f"source_layer {source_layer} must lie in recurrent loop layers "
                f"{topo.prelude_layers}..{topo.prelude_layers + topo.loop_layers - 1}"
            )
        pass_visits = [
            coord_to_visit_step(LoopSiteKey(layer=source_layer, visit=p_i), topo)
            for p_i in range(topo.loop_passes)
        ]

    n_passes = len(pass_visits)
    coda_entry_v = min(topo.prelude_layers + topo.loop_passes * topo.loop_layers, topo.total_visit_steps - 1)
    raw_tgt_visit = req.get("target_patch_visit")
    patch_mode = str(req.get("patch_mode", "coda_entry")).strip().lower()
    if raw_tgt_visit is not None:
        fixed_tgt_visit: int | None = (
            coord_to_visit_step(parse_canonical_site_key(raw_tgt_visit, topo), topo)
            if isinstance(raw_tgt_visit, str)
            else int(raw_tgt_visit)
        )
    elif patch_mode == "same_pass":
        fixed_tgt_visit = None
    else:
        fixed_tgt_visit = coda_entry_v

    collar_width = max(1, int(req.get("collar_width", 4 if fixed_tgt_visit is not None and fixed_tgt_visit >= 41 else 1)))
    placeholder_str = str(req.get("target_placeholder") or "?")
    raw_target_ids = req.get("target_token_ids")
    raw_target_prompt = req.get("target_prompt") if req.get("target_prompt") is not None else req.get("inspection_prompt")
    explicit_span = req.get("span_positions")

    if isinstance(raw_target_ids, list) and raw_target_ids:
        tgt_ids = [int(t) for t in raw_target_ids]
        default_span: list[int] | None = None
    elif isinstance(raw_target_prompt, str) and raw_target_prompt.strip() and "<|message_" in raw_target_prompt:
        from ..engine import tokenize_tml_v0_wire_text

        tgt_ids = tokenize_tml_v0_wire_text(raw_target_prompt, engine.plain_codec)
        default_span = None
    else:
        prompt_str = (
            raw_target_prompt.strip()
            if isinstance(raw_target_prompt, str) and raw_target_prompt.strip()
            else DEFAULT_CHOIR_PROMPTS[0]
        )
        tgt_ids, default_span = _build_collared_tml_prompt(
            prompt_str, engine, placeholder=placeholder_str, collar_width=collar_width
        )
    if not tgt_ids:
        raise ValueError("probe_patchscopes_passes resolved empty target inspection prompt")

    raw_tgt_cursor = req.get("target_cursor_pos")
    if isinstance(explicit_span, list) and explicit_span:
        span_positions = [int(p) if int(p) >= 0 else len(tgt_ids) + int(p) for p in explicit_span]
        tgt_cursor = span_positions[-1]
    elif raw_tgt_cursor is not None:
        tc_val = int(raw_tgt_cursor)
        tgt_cursor = tc_val if tc_val >= 0 else (len(tgt_ids) + tc_val)
        lo_c = max(0, tgt_cursor - collar_width + 1)
        span_positions = list(range(lo_c, tgt_cursor + 1))
    elif default_span is not None:
        span_positions = default_span
        tgt_cursor = span_positions[-1]
    else:
        tgt_cursor = len(tgt_ids) - 1
        lo_c = max(0, tgt_cursor - collar_width + 1)
        span_positions = list(range(lo_c, tgt_cursor + 1))

    if any(not (0 <= p < len(tgt_ids)) for p in span_positions):
        raise ValueError(f"Patchscopes span_positions {span_positions} out of bounds for target length {len(tgt_ids)}")

    max_new_tokens = max(1, min(64, int(req.get("max_new_tokens", 8))))
    temperature = float(req.get("temperature", 0.0))
    min_p_raw = req.get("min_p")
    min_p = float(min_p_raw) if min_p_raw is not None else None
    seed_raw = req.get("seed")
    norm_match = bool(req.get("norm_match", False))
    norm_clock_opt = req.get("normalize_clock_for_coda_entry")
    patch_tower2_opt = req.get("patch_tower2", "auto")
    resolved_src_bank = active_sb.resolve_bank_key(req.get("source_bank", _pkg.BASE_BANK))

    b2_peers = {
        pv: _paired_block2_exit_visit(pv, topo.prelude_layers, topo.loop_layers)
        for pv in pass_visits
    }
    harvest_set = set(pass_visits) | {b2 for b2 in b2_peers.values() if b2 is not None}
    harvested: dict[int, torch.Tensor] = {}

    def _src_observer(v_idx: int, resid_post: torch.Tensor, _trace: Any) -> None:
        if v_idx in harvest_set:
            harvested[v_idx] = resid_post[0, src_cursor, :].detach().clone()

    def _src_sidecar(v_idx: int, _l_idx: int, post_mlp: torch.Tensor, z_pre: torch.Tensor) -> torch.Tensor:
        return active_sb.apply_visit_step(resolved_src_bank, v_idx, post_mlp, pre_mlp_input=z_pre)

    with torch.no_grad():
        src_inp = torch.tensor([src_ids[: src_cursor + 1]], dtype=torch.long, device=dev)
        _ = run_48_visit_pass(
            backbone,
            src_inp,
            use_cache=False,
            return_logits=False,
            post_mlp_hook=_src_sidecar if active_sb.has_active_sidecar(resolved_src_bank) else None,
            visit_observer=_src_observer,
            embed_overlay_fn=active_sb.embed_overlay_fn,
            topology=topo,
        )

        missing_v = [v for v in pass_visits if v not in harvested]
        if missing_v:
            raise RuntimeError(f"Failed to harvest source Patchscopes visits: {missing_v}")

        row_targets = [fixed_tgt_visit if fixed_tgt_visit is not None else pv for pv in pass_visits]
        t3_rows: list[torch.Tensor] = []
        t2_rows: list[torch.Tensor] = []
        t2_mask: list[bool] = []
        for pv, tv in zip(pass_visits, row_targets):
            do_clk = (
                (pv < 41 and tv >= min(41, topo.total_visit_steps - 1))
                if norm_clock_opt is None
                else bool(norm_clock_opt)
            )
            v3 = normalize_clock_tensor_for_coda_entry(harvested[pv]) if do_clk else harvested[pv]
            t3_rows.append(v3)
            v2: torch.Tensor | None = None
            if patch_tower2_opt is True:
                v2 = v3
            elif patch_tower2_opt == "auto":
                if _is_block2_loop_visit(pv, topo.prelude_layers, topo.loop_layers):
                    v2 = v3
                elif b2_peers[pv] is not None and b2_peers[pv] in harvested:
                    b2_v = int(b2_peers[pv])  # type: ignore[arg-type]
                    v2 = normalize_clock_tensor_for_coda_entry(harvested[b2_v]) if (do_clk and b2_v < 41) else harvested[b2_v]
            t2_rows.append(v2 if v2 is not None else v3)
            t2_mask.append(v2 is not None)

        exec_fn = make_coda_patchscope_layer_executor(
            target_visits=row_targets,
            tower3_vectors=torch.stack(t3_rows, dim=0),
            tower2_vectors=torch.stack(t2_rows, dim=0) if any(t2_mask) else None,
            tower2_row_mask=t2_mask,
            span_positions=span_positions,
            coda_entry_visit=coda_entry_v,
            norm_match=norm_match,
        )

        tgt_cache = create_inkling_loop_cache(cfg, device=dev)
        tgt_batch_inp = torch.tensor([tgt_ids] * n_passes, dtype=torch.long, device=dev)
        tgt_out = run_48_visit_pass(
            backbone,
            tgt_batch_inp,
            cache=tgt_cache,
            use_cache=True,
            logits_to_keep=1,
            slice_final_to_keep=True,
            return_logits=True,
            layer_executor=exec_fn,
            build_hf_masks=True,
            embed_overlay_fn=active_sb.embed_overlay_fn,
            unembed_overlay_fn=active_sb.unembed_overlay_fn,
            topology=topo,
        )
        assert tgt_out.logits is not None
        cur_logits = tgt_out.logits[:, -1, :].float()

        nat_lim = int(engine.natural_vocab_limit)
        k_top = min(5, nat_lim)
        first_step_top_ids = [
            [int(i) for i in torch.topk(cur_logits[p_i, :nat_lim], k=k_top).indices.cpu().tolist()]
            for p_i in range(n_passes)
        ]
        first_step_top_pieces = [
            [engine.decode_single_token_piece(i) for i in t_ids] for t_ids in first_step_top_ids
        ]

        gens: list[torch.Generator | None] = []
        for p_i in range(n_passes):
            if seed_raw is not None:
                g_p = torch.Generator(device="cpu")
                g_p.manual_seed((int(seed_raw) + p_i) & ((1 << 63) - 1))
                gens.append(g_p)
            else:
                gens.append(None)

        decoded_ids_per_pass: list[list[int]] = [[] for _ in range(n_passes)]
        decoders = [IncrementalUtf8Decoder() for _ in range(n_passes)]
        pieces_per_pass: list[list[str]] = [[] for _ in range(n_passes)]

        for step_idx in range(max_new_tokens):
            step_tids: list[int] = []
            for p_i in range(n_passes):
                tid_p = int(
                    sample_next_token(
                        cur_logits[p_i, :nat_lim].clone(),
                        temperature=temperature,
                        min_p=min_p,
                        generator=gens[p_i],
                    )
                )
                step_tids.append(tid_p)
                decoded_ids_per_pass[p_i].append(tid_p)
                pieces_per_pass[p_i].append(
                    decoders[p_i].push_token_bytes(engine._raw_token_bytes(tid_p), final=False)
                )
            if step_idx == max_new_tokens - 1:
                break
            nxt_inp = torch.tensor([[t] for t in step_tids], dtype=torch.long, device=dev)
            step_out = run_48_visit_pass(
                backbone,
                nxt_inp,
                cache=tgt_cache,
                use_cache=True,
                logits_to_keep=1,
                slice_final_to_keep=True,
                return_logits=True,
                embed_overlay_fn=active_sb.embed_overlay_fn,
                unembed_overlay_fn=active_sb.unembed_overlay_fn,
                topology=topo,
            )
            assert step_out.logits is not None
            cur_logits = step_out.logits[:, -1, :].float()

    passes_payload: list[dict[str, Any]] = []
    for p_i, v_src in enumerate(pass_visits):
        pieces_per_pass[p_i].append(decoders[p_i].push_token_bytes(b"", final=True))
        coord = visit_step_to_coord(v_src, topo)
        passes_payload.append(
            {
                "pass_index": p_i,
                "pass_number": p_i + 1,
                "source_visit": int(v_src),
                "source_site": coord.to_canonical_wire_key(),
                "target_patch_visit": int(row_targets[p_i]),
                "collar_positions": span_positions,
                "tower2_patched": t2_mask[p_i],
                "token_ids": decoded_ids_per_pass[p_i],
                "decoded_text": "".join(pieces_per_pass[p_i]),
                "top_token_ids": first_step_top_ids[p_i],
                "top_token_pieces": first_step_top_pieces[p_i],
            }
        )

    return {
        "status": "probed_patchscopes_passes",
        "source_layer": int(source_layer),
        "source_cursor_pos": int(src_cursor),
        "target_cursor_pos": int(tgt_cursor),
        "target_patch_visit": fixed_tgt_visit,
        "collar_positions": span_positions,
        "max_new_tokens": int(max_new_tokens),
        "passes": passes_payload,
    }
