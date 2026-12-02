"""Three-pass batched patchscope replay and open-ended decoding."""
from __future__ import annotations

from typing import Any

from .. import visit48_capture as _pkg


def run_patchscopes_three_passes(
    engine: Any,
    req: dict[str, Any],
    *,
    kv_slot: str | None = None,
) -> dict[str, Any]:
    """Patch Pass 1 / Pass 2 / Pass 3 hidden states at any source cursor into a target inspection
    prompt across a single `[B=3, ...]` batched `run_48_visit_pass` rollout to decode open-ended
    tokens (`default 8`) in `< 1s` with `0` weight mutation and `0` episode KV pollution."""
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

    # 1. Resolve source tokens & cursor index (without mutating any episode `kv_slot`!):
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

    raw_cursor = int(req.get("cursor_pos", req.get("source_cursor_pos", -1)))
    src_cursor = raw_cursor if raw_cursor >= 0 else (len(src_ids) + raw_cursor)
    if not 0 <= src_cursor < len(src_ids):
        raise ValueError(f"cursor_pos {raw_cursor} out of bounds for source length {len(src_ids)}")

    default_loop_exit_layer = topo.prelude_layers + topo.loop_layers - 1
    source_layer = int(req.get("source_layer", default_loop_exit_layer))
    raw_pass_visits = req.get("pass_visits")
    if isinstance(raw_pass_visits, list) and raw_pass_visits:
        pass_visits: list[int] = []
        for pv in raw_pass_visits:
            if isinstance(pv, str):
                pass_visits.append(coord_to_visit_step(parse_canonical_site_key(pv, topo), topo))
            else:
                pass_visits.append(int(pv))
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
    raw_target_ids = req.get("target_token_ids")
    raw_target_prompt = (
        req.get("target_prompt")
        if req.get("target_prompt") is not None
        else req.get("inspection_prompt")
    )
    if isinstance(raw_target_ids, list) and raw_target_ids:
        tgt_ids = [int(t) for t in raw_target_ids]
    else:
        from ..engine import (
            TOK_CONTENT_TEXT,
            TOK_END_MESSAGE,
            TOK_MESSAGE_MODEL,
            TOK_MESSAGE_USER,
            tokenize_tml_v0_wire_text,
        )

        if isinstance(raw_target_prompt, str) and raw_target_prompt.strip():
            if "<|message_" in raw_target_prompt:
                tgt_ids = tokenize_tml_v0_wire_text(raw_target_prompt, engine.plain_codec)
            else:
                tgt_ids = [
                    TOK_MESSAGE_USER,
                    TOK_CONTENT_TEXT,
                    *engine.plain_codec.encode_plain(raw_target_prompt),
                    TOK_END_MESSAGE,
                    TOK_MESSAGE_MODEL,
                    TOK_CONTENT_TEXT,
                ]
        else:
            default_inspect = 'Explain the exact meaning and next action represented by "?":'
            tgt_ids = [
                TOK_MESSAGE_USER,
                TOK_CONTENT_TEXT,
                *engine.plain_codec.encode_plain(default_inspect),
                TOK_END_MESSAGE,
                TOK_MESSAGE_MODEL,
                TOK_CONTENT_TEXT,
            ]
    if not tgt_ids:
        raise ValueError("probe_patchscopes_passes resolved empty target inspection prompt")

    raw_tgt_cursor = req.get("target_cursor_pos")
    placeholder_str = req.get("target_placeholder")
    if raw_tgt_cursor is not None:
        tc_val = int(raw_tgt_cursor)
        tgt_cursor = tc_val if tc_val >= 0 else (len(tgt_ids) + tc_val)
    elif isinstance(placeholder_str, str) and placeholder_str:
        ph_ids = engine.plain_codec.encode_plain(placeholder_str)
        tgt_cursor = len(tgt_ids) - 1
        if ph_ids:
            ph_last = ph_ids[-1]
            for idx_t in range(len(tgt_ids) - 1, -1, -1):
                if tgt_ids[idx_t] == ph_last:
                    tgt_cursor = idx_t
                    break
    else:
        tgt_cursor = len(tgt_ids) - 1
    if not 0 <= tgt_cursor < len(tgt_ids):
        raise ValueError(f"target_cursor_pos {tgt_cursor} out of bounds for target length {len(tgt_ids)}")

    raw_tgt_visit = req.get("target_patch_visit")
    patch_mode = str(req.get("patch_mode", "coda_entry")).strip().lower()
    if raw_tgt_visit is not None:
        if isinstance(raw_tgt_visit, str):
            fixed_tgt_visit: int | None = coord_to_visit_step(parse_canonical_site_key(raw_tgt_visit, topo), topo)
        else:
            fixed_tgt_visit = int(raw_tgt_visit)
    elif patch_mode == "same_pass":
        fixed_tgt_visit = None
    else:
        fixed_tgt_visit = pass_visits[-1]

    max_new_tokens = max(1, min(64, int(req.get("max_new_tokens", 8))))
    temperature = float(req.get("temperature", 0.0))
    min_p_raw = req.get("min_p")
    min_p = float(min_p_raw) if min_p_raw is not None else None
    seed_raw = req.get("seed")
    norm_match = bool(req.get("norm_match", False))
    resolved_src_bank = active_sb.resolve_bank_key(req.get("source_bank", _pkg.BASE_BANK))

    harvested: dict[int, torch.Tensor] = {}
    visit_set = set(pass_visits)

    def _src_observer(v_idx: int, resid_post: torch.Tensor, _trace: Any) -> None:
        if v_idx in visit_set:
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

        # Batched `[B = n_passes, S_tgt]` target inspection prefill + open-ended decode:
        tgt_cache = create_inkling_loop_cache(cfg, device=dev)
        tgt_batch_inp = torch.tensor([tgt_ids] * n_passes, dtype=torch.long, device=dev)
        src_stack = torch.stack([harvested[v] for v in pass_visits], dim=0)  # [P, D]

        def _patch_intervention(
            v_idx: int,
            _layer_idx: int,
            _pass_idx: int,
            hidden_states: torch.Tensor,
        ) -> torch.Tensor:
            if fixed_tgt_visit is not None:
                if v_idx != fixed_tgt_visit:
                    return hidden_states
                out_h = hidden_states.clone()
                vec = src_stack.to(dtype=out_h.dtype)
                if norm_match:
                    tgt_rms = out_h[:, tgt_cursor, :].float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
                    src_rms = vec.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
                    vec = (vec.float() * (tgt_rms / src_rms)).to(dtype=out_h.dtype)
                out_h[:, tgt_cursor, :] = vec
                return out_h

            out_h_sp: torch.Tensor | None = None
            for p_i, pv in enumerate(pass_visits):
                if pv == v_idx:
                    if out_h_sp is None:
                        out_h_sp = hidden_states.clone()
                    vec_1 = harvested[pv].to(dtype=out_h_sp.dtype)
                    if norm_match:
                        t_r = out_h_sp[p_i, tgt_cursor, :].float().pow(2).mean().add(1e-6).sqrt()
                        s_r = vec_1.float().pow(2).mean().add(1e-6).sqrt()
                        vec_1 = (vec_1.float() * (t_r / s_r)).to(dtype=out_h_sp.dtype)
                    out_h_sp[p_i, tgt_cursor, :] = vec_1
            return hidden_states if out_h_sp is None else out_h_sp

        tgt_out = run_48_visit_pass(
            backbone,
            tgt_batch_inp,
            cache=tgt_cache,
            use_cache=True,
            logits_to_keep=1,
            slice_final_to_keep=True,
            return_logits=True,
            visit_resid_intervention=_patch_intervention,
            embed_overlay_fn=active_sb.embed_overlay_fn,
            unembed_overlay_fn=active_sb.unembed_overlay_fn,
            topology=topo,
        )
        assert tgt_out.logits is not None
        cur_logits = tgt_out.logits[:, -1, :].float()  # [P, V]

        first_step_top_ids: list[list[int]] = []
        first_step_top_pieces: list[list[str]] = []
        nat_lim = int(engine.natural_vocab_limit)
        k_top = min(5, nat_lim)
        for p_i in range(n_passes):
            t_ids = [int(i) for i in torch.topk(cur_logits[p_i, :nat_lim], k=k_top).indices.cpu().tolist()]
            first_step_top_ids.append(t_ids)
            first_step_top_pieces.append([engine.decode_single_token_piece(i) for i in t_ids])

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
                row_l = cur_logits[p_i, :nat_lim].clone()
                tid_p = sample_next_token(
                    row_l,
                    temperature=temperature,
                    min_p=min_p,
                    generator=gens[p_i],
                )
                step_tids.append(int(tid_p))
                decoded_ids_per_pass[p_i].append(int(tid_p))
                pieces_per_pass[p_i].append(
                    decoders[p_i].push_token_bytes(engine._raw_token_bytes(int(tid_p)), final=False)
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
                "target_patch_visit": int(fixed_tgt_visit if fixed_tgt_visit is not None else v_src),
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
        "max_new_tokens": int(max_new_tokens),
        "passes": passes_payload,
    }
