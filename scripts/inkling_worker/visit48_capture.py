"""Streaming `48`-visit `portia-inkling-visit48-v1` `.safetensors` sidecar exporter with
true Block-4 (`layers.18..23 + final_input`) Goodfire `Coda-Lens`, `4`-channel `MessageGate`
(`[3, T, 4]` + cross-loop `beta_2/beta_3`), top-`16` RMS outlier trajectories, sidecar `AtP*`,
`L23 sink_proj` post-sink clause attention, and `LLMatcher` `FirstUnforcedLocus` (`ADR-03`, `ADR-10`)."""
from __future__ import annotations

from collections.abc import Iterable
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from worker_common.banks import BASE_BANK, visit_to_cache_idx
from worker_common.checkpoint import unwrap_text_backbone
from worker_common.grammar import INKLING_NATURAL_VOCAB_LIMIT
from worker_common.inkling_loop_pass import (
    VisitCallContext,
    execute_visit_subblocks,
    lookup_inkling_inputs_embeds,
    unwrap_inkling_text_backbone,
    walk_48_visit_recurrence,
)

PORTIA_INKLING_VISIT48_SCHEMA_V1: str = "portia-inkling-visit48-v1"
CODA_LOGIT_CHUNK_TOKENS: int = 16
L23_ATTN_QUERY_CHUNK_TOKENS: int = 16
TOP_OUTLIER_COORDS: int = 16


def _clone_cache_for_indices(base_cache: Any, mutable_indices: Iterable[int]) -> Any:
    """Shallow-copy `DynamicCache` and deep-copy only `mutable_indices` layers (`0` full-48 cache copies)."""
    if base_cache is None:
        return None
    shell = copy.copy(base_cache)
    layers = list(base_cache.layers)
    for idx in mutable_indices:
        if 0 <= int(idx) < len(layers):
            layers[int(idx)] = copy.deepcopy(base_cache.layers[int(idx)])
    shell.layers = layers
    return shell


def _compute_block_attn_alpha_5tower(block_attn_mod: Any, block_states: Any, partial_state: Any) -> Any:
    """Compute exact `[B, S, 5]` right-padded convex weights of `Inkling2LoopBlockAttentionResidual`."""
    import torch
    import torch.nn.functional as F

    stacked = torch.cat([block_states, partial_state.unsqueeze(-2)], dim=-2).float()
    normed = block_attn_mod.norm(stacked)
    d_model = int(normed.shape[-1])
    q = block_attn_mod.query.float().view(-1, d_model)[:1]
    q_exp = q.expand(*normed.shape[:-2], 1, d_model)
    logits = torch.matmul(q_exp, normed.transpose(-2, -1)) * (d_model**-0.5)
    weights = F.softmax(logits, dim=-1).squeeze(-2)  # [B, S, n_towers]
    n_towers = int(weights.shape[-1])
    out = torch.zeros((*weights.shape[:-1], 5), dtype=torch.float32, device=weights.device)
    keep = min(n_towers, 5)
    out[..., :keep] = weights[..., :keep]
    return out


def _compute_message_beta23(msg_attn_mod: Any, prev_block_states: Any, prev_hidden: Any, loop_li: int) -> Any:
    """Compute exact `[B, S, 4, 2]` cross-loop `[beta_2, beta_3]` weights of `Inkling2LoopMessageAttentionResidual`."""
    import torch
    import torch.nn.functional as F

    stacked = torch.cat([prev_block_states, prev_hidden.unsqueeze(-2)], dim=-2).float()
    normed = msg_attn_mod.norm(stacked)
    d_model = int(normed.shape[-1])
    q = msg_attn_mod.query[loop_li].float().expand(*normed.shape[:-2], -1, -1)
    logits = torch.matmul(q, normed.transpose(-2, -1)) * (d_model**-0.5)
    weights = F.softmax(logits, dim=-1)
    n_towers = int(weights.shape[-1])
    if n_towers == 2:
        return weights
    out = torch.zeros((*weights.shape[:-1], 2), dtype=torch.float32, device=weights.device)
    keep = min(n_towers, 2)
    out[..., :keep] = weights[..., :keep]
    return out


def _compute_l23_clause_attn_with_sink(
    attn_mod: Any,
    q_in: Any,
    k_in: Any,
    v_in: Any,
    position_ids: Any,
    cache_for_l23: Any,
    cache_layer_idx: int,
    captured_len: int,
    *,
    query_chunk_tokens: int = L23_ATTN_QUERY_CHUNK_TOKENS,
) -> Any:
    """Compute `[H_q, T, T + 1]` causal clause attention + trailing sink column on coda `L23`
    in bounded `<= 16`-row query chunks (`0` `[24, T, T]` multi-GB GPU allocations)."""
    import torch
    import torch.nn.functional as F
    from transformers.models.inkling2_loop.modeling_inkling2_loop import repeat_kv

    dev = next(attn_mod.parameters()).device
    dtype = next(attn_mod.parameters()).dtype
    pos_dev = position_ids.to(device=dev)
    cache_offset = cache_layer_idx - int(attn_mod.layer_idx)
    k_new = attn_mod.k_proj(k_in.to(device=dev, dtype=dtype), cache=cache_for_l23, cache_offset=cache_offset)
    v_new = attn_mod.v_proj(v_in.to(device=dev, dtype=dtype), cache=cache_for_l23, cache_offset=cache_offset)
    if cache_for_l23 is not None:
        k_full, _ = cache_for_l23.update(k_new, v_new, cache_layer_idx)
    else:
        k_full = k_new

    kv_total = int(k_full.shape[2])
    q_len = int(q_in.shape[1])
    kv_offset = kv_total - q_len
    kv_pos = torch.arange(kv_total, device=dev, dtype=pos_dev.dtype)
    k_rep_t = repeat_kv(k_full, int(attn_mod.num_key_value_groups)).float().transpose(2, 3)
    scale = float(attn_mod.scaling)
    step = max(1, int(query_chunk_tokens))

    out_chunks: list[torch.Tensor] = []
    for q_lo in range(0, q_len, step):
        q_hi = min(q_len, q_lo + step)
        q_sub = q_in[:, q_lo:q_hi, :].to(device=dev, dtype=dtype)
        pos_sub = pos_dev[:, q_lo:q_hi]
        q_states_sub = attn_mod.q_proj(q_sub, pos_sub)
        rel_dist_sub = pos_sub[0][:, None] - kv_pos[None, :]
        pos_bias_sub = attn_mod.relative_position_bias(q_sub, rel_dist_sub, pos_sub)
        sinks_sub = attn_mod.sink_proj(q_sub).transpose(1, 2).unsqueeze(-1)

        scores_sub = torch.matmul(q_states_sub.float(), k_rep_t) * scale
        scores_sub = scores_sub + pos_bias_sub.float()
        scores_sub = scores_sub.masked_fill((rel_dist_sub < 0)[None, None, :, :], float("-inf"))
        probs_sub = F.softmax(torch.cat([scores_sub, sinks_sub.float()], dim=-1), dim=-1)[0]
        clause_sub = probs_sub[:, :, kv_offset : kv_offset + captured_len]
        sink_sub = probs_sub[:, :, -1:]
        out_chunks.append(torch.cat([clause_sub, sink_sub], dim=-1).detach().cpu().to(torch.float32))

    return torch.cat(out_chunks, dim=1)


def _chunked_softcapped_topk_logits(
    normed_h_seq: Any,
    lm_w_t: Any,
    *,
    k_coda: int,
    softcap_val: float,
    chunk_tokens: int = CODA_LOGIT_CHUNK_TOKENS,
) -> tuple[Any, Any]:
    """Project `[T, D]` normed states through `lm_w_t` in `< 50 MB` token chunks (`chunk_tokens = 16`)."""
    import torch

    total_toks = int(normed_h_seq.shape[0])
    vals_chunks: list[torch.Tensor] = []
    ids_chunks: list[torch.Tensor] = []
    step = max(1, int(chunk_tokens))
    for start in range(0, total_toks, step):
        end = min(total_toks, start + step)
        raw_chunk = torch.matmul(normed_h_seq[start:end], lm_w_t)
        raw_vals, raw_i64 = torch.topk(raw_chunk, k=k_coda, dim=-1)
        capped_vals = torch.tanh(raw_vals / softcap_val) * softcap_val
        vals_chunks.append(capped_vals.detach().cpu().to(torch.float32))
        ids_chunks.append(raw_i64.detach().cpu().to(torch.int32))
    return torch.cat(vals_chunks, dim=0), torch.cat(ids_chunks, dim=0)


def _run_coda_block4_from_visit(
    engine: Any,
    v_step: int,
    h_seq: Any,
    b_seq: Any,
    *,
    base_cache: Any,
    stage_source_cache: Any | None = None,
    span_slices: list[tuple[int, int, str]],
    sidecar_bank: Any = None,
) -> Any:
    """Run remaining Coda Block 4 (`layers[start..24] + final_input + norm`) for Goodfire `Coda-Lens`."""
    import torch
    from transformers.masking_utils import (
        create_causal_mask,
        create_recurrent_attention_mask,
        create_sliding_window_causal_mask,
    )
    from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

    from .kv_snapshots import enforce_no_record_past

    backbone = unwrap_inkling_text_backbone(engine.model)
    tm = backbone.text_model
    cfg = backbone.text_config
    topology = engine.topology
    dtype = next(tm.parameters()).dtype
    loop_end = int(cfg.loop_layer_index_end)
    n_layers = int(cfg.num_hidden_layers)
    coda_first_visit = topology.total_visit_steps - (n_layers - loop_end)
    eff_sb = sidecar_bank if sidecar_bank is not None else engine.sidecar_bank

    if v_step >= topology.total_visit_steps - 1:
        final_h = tm.final_input(b_seq, h_seq)[0]
        return tm.norm(final_h).float()

    if v_step < coda_first_visit:
        start_layer = loop_end
        src_cache = base_cache
    else:
        coda_offset = v_step - coda_first_visit
        start_layer = loop_end + coda_offset + 1
        src_cache = stage_source_cache if stage_source_cache is not None else base_cache

    mutable_coda_indices = [
        visit_to_cache_idx(coda_first_visit + (l_idx - loop_end), topology)
        for l_idx in range(start_layer, n_layers)
    ]
    coda_cache = _clone_cache_for_indices(src_cache, mutable_coda_indices)
    enforce_no_record_past(coda_cache)

    s_len = int(h_seq.shape[1])
    past_seen = int(base_cache.get_seq_length())
    pos_ids = (torch.arange(s_len, device=h_seq.device, dtype=torch.long) + past_seen).unsqueeze(0)
    mask_kwargs = {
        "config": cfg,
        "inputs_embeds": h_seq,
        "attention_mask": None,
        "cache": base_cache,
        "position_ids": pos_ids,
    }
    causal_masks = {
        "full_attention": create_causal_mask(**mask_kwargs),
        "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
    }
    rel_dists = {
        "full_attention": get_relative_distance(h_seq, base_cache, is_sliding=False),
        "sliding_attention": get_relative_distance(h_seq, base_cache, is_sliding=True),
    }

    cur_h = h_seq.to(dtype)
    cur_b = b_seq
    has_any_sc = any(eff_sb.has_active_sidecar(bk) for _, _, bk in span_slices)

    def _coda_sidecar_hook(
        v_idx: int,
        _l_idx: int,
        post_mlp_base: Any,
        z_pre: Any,
    ) -> Any:
        if not has_any_sc:
            return post_mlp_base
        patched = post_mlp_base.clone()
        for sl_lo, sl_hi, bk in span_slices:
            if sl_hi > sl_lo:
                patched[:, sl_lo:sl_hi, :] = eff_sb.apply_visit_step(
                    bk,
                    v_idx,
                    post_mlp_base[:, sl_lo:sl_hi, :],
                    pre_mlp_input=z_pre[:, sl_lo:sl_hi, :],
                )
        return patched

    for layer_idx in range(start_layer, n_layers):
        coda_v = coda_first_visit + (layer_idx - loop_end)
        lyr = tm.layers[layer_idx]
        c_idx = visit_to_cache_idx(coda_v, topology)
        c_offset = c_idx - layer_idx
        attn_type = lyr.attention_type
        v_ctx = VisitCallContext(
            visit_idx=coda_v,
            layer_idx=layer_idx,
            pass_idx=0,
            cache_layer_idx=c_idx,
            cache_offset=c_offset,
            decoder_layer=lyr,
            hidden_states=cur_h,
            block_states=cur_b,
            messages=None,
            position_ids=pos_ids,
            position_embeddings=None,
            attention_mask=causal_masks.get(attn_type),
            relative_distance=rel_dists.get(attn_type),
            conv_mask=causal_masks.get("linear_attention"),
            cache=coda_cache,
            post_mlp_hook=_coda_sidecar_hook,
        )
        v_res = execute_visit_subblocks(v_ctx)
        cur_h = v_res.hidden_states
        assert v_res.block_states is not None
        cur_b = v_res.block_states

    final_h = tm.final_input(cur_b, cur_h)[0]
    return tm.norm(final_h).float()


def _compute_unforced_token_mask(
    engine: Any,
    norm_spans: list[dict[str, Any]],
    all_token_ids: list[int],
    payload_grammar: dict[str, Any] | str | None,
) -> tuple[Any, int]:
    """Compute `[T]` `int32` mask (`1` = unforced `B_choice`, `0` = grammar/harness forced) via `LLMatcher`."""
    import torch

    total_toks = len(all_token_ids)
    mask = torch.ones((total_toks,), dtype=torch.int32)

    has_phases = any(sp.get("phase") is not None for sp in norm_spans)
    payload_indices: list[int] = []
    cursor = 0
    for sp in norm_spans:
        tids = sp["token_ids"]
        phase = sp.get("phase")
        pen = sp.get("pen")
        for offset, tid in enumerate(tids):
            pos = cursor + offset
            if has_phases:
                if pen == "HarnessPen":
                    mask[pos] = 0
                if phase == "PayloadBody" and int(tid) < INKLING_NATURAL_VOCAB_LIMIT:
                    payload_indices.append(pos)
            else:
                if int(tid) >= INKLING_NATURAL_VOCAB_LIMIT:
                    mask[pos] = 0
                else:
                    payload_indices.append(pos)
        cursor += len(tids)

    if payload_grammar is not None and engine.ll_tokenizer is not None and payload_indices:
        matcher = engine.grammar_cache.acquire_matcher(payload_grammar)
        if matcher is not None:
            for pos in payload_indices:
                tid = int(all_token_ids[pos])
                ff = [int(t) for t in matcher.compute_ff_tokens() if int(t) < INKLING_NATURAL_VOCAB_LIMIT]
                if ff and int(ff[0]) == tid:
                    mask[pos] = 0
                else:
                    mask[pos] = 1
                if not matcher.consume_tokens([tid]):
                    break

    unforced_positions = [i for i in range(total_toks) if int(mask[i].item()) == 1]
    first_unforced = int(unforced_positions[0]) if unforced_positions else -1
    return mask, first_unforced


def capture_visit48_safetensors(
    engine: Any,
    output_safetensors_path: Path | str,
    *,
    site_steps: list[int] | None = None,
    spans: list[dict[str, Any]] | None = None,
    top_k_coda_logits: int = 16,
    kv_slot: str = "default",
    payload_grammar: dict[str, Any] | str | None = None,
    sidecar_bank: Any = None,
) -> dict[str, Any]:
    """Capture `48`-visit hidden states, Goodfire Block-4 `Coda-Lens`, `MessageGate` (`[3, T, 4]` + `beta23`),
    top-`16` RMS outliers, router Jaccard/`AtP*`, sidecar `AtP*`, and `L23` post-sink clause attention."""
    from safetensors.torch import save_file
    import torch

    from .kv_snapshots import (
        coalesce_bank_token_pairs,
        create_inkling_loop_cache,
        enforce_no_record_past,
        move_cache_to_device,
    )

    out_path = Path(output_safetensors_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    engine._assert_slot_not_poisoned(kv_slot)
    slot = engine._kv_slots.get(kv_slot)
    slot_bank = engine._effective_sidecar_bank_for_slot(slot)
    active_sb = sidecar_bank if sidecar_bank is not None else slot_bank
    topology = engine.topology
    total_steps = topology.total_visit_steps

    if site_steps:
        selected_steps = [int(getattr(s, "step", s)) if not isinstance(s, int) else int(s) for s in site_steps]
        for s in selected_steps:
            if not 0 <= s < total_steps:
                raise ValueError(f"site_step {s} out of range 0..{total_steps}")
    else:
        selected_steps = list(range(total_steps))

    if spans:
        norm_spans = [
            {
                "bank": (
                    sp.get("consumer_bank") or sp.get("bank", "Base")
                    if isinstance(sp, dict)
                    else getattr(sp, "consumer_bank", getattr(sp, "bank", "Base"))
                ),
                "phase": sp.get("phase") if isinstance(sp, dict) else getattr(sp, "phase", None),
                "pen": sp.get("pen") if isinstance(sp, dict) else getattr(sp, "pen", None),
                "token_ids": [int(t) for t in (sp["token_ids"] if isinstance(sp, dict) else sp.token_ids)],
            }
            for sp in spans
            if (sp["token_ids"] if isinstance(sp, dict) else sp.token_ids)
        ]
        if slot is not None and slot.cache is not None and slot.session_token_ids:
            if active_sb is not slot_bank:
                raise ValueError("explicit suffix spans require the same overlay as their warm KV prefix")
            if hasattr(engine, "_overlay_identity_for_bank"):
                expected_ov = engine._overlay_identity_for_bank(active_sb)
                cached_ov = getattr(slot, "compiled_overlay_sha", None)
                if cached_ov != expected_ov:
                    raise ValueError(
                        f"warm KV prefix on slot {kv_slot!r} has compiled_overlay_sha={cached_ov!r}, "
                        f"which does not match requested diagnostic overlay {expected_ov!r} (mixed or rebound arm)"
                    )
            if slot.is_paged_to_cpu:
                work_cache = copy.deepcopy(slot.cache)
                move_cache_to_device(work_cache, engine.device)
            else:
                work_cache = _clone_cache_for_indices(slot.cache, ())
            enforce_no_record_past(work_cache)
        else:
            work_cache = create_inkling_loop_cache(engine.text_config)
    else:
        if slot is None or not slot.session_token_ids:
            raise ValueError("capture_visit48_safetensors requires non-empty spans or existing session_token_ids")
        if len(getattr(slot, "session_token_banks", ())) == len(slot.session_token_ids):
            norm_spans = [
                {"bank": bank_key, "phase": None, "pen": None, "token_ids": chunk_ids}
                for bank_key, chunk_ids in coalesce_bank_token_pairs(
                    list(zip(slot.session_token_banks, slot.session_token_ids))
                )
            ]
        else:
            fallback_bank = getattr(slot, "role_bank", None) or "Base"
            norm_spans = [{"bank": fallback_bank, "phase": None, "pen": None, "token_ids": list(slot.session_token_ids)}]
        work_cache = create_inkling_loop_cache(engine.text_config)

    all_token_ids = [t for sp in norm_spans for t in sp["token_ids"]]
    if not all_token_ids:
        raise ValueError("capture_visit48_safetensors received zero tokens across spans")

    backbone = unwrap_inkling_text_backbone(engine.model)
    tm = backbone.text_model
    cfg = backbone.text_config
    dev = engine.device
    dtype = next(tm.parameters()).dtype
    loop_start = int(cfg.loop_layer_index_start)
    loop_end = int(cfg.loop_layer_index_end)
    n_layers = int(cfg.num_hidden_layers)
    coda_first_visit = total_steps - (n_layers - loop_end)
    pre_capture_base_cache = work_cache
    l23_c_idx = visit_to_cache_idx(total_steps - 1, topology)
    l23_base_cache = _clone_cache_for_indices(pre_capture_base_cache, (l23_c_idx,))

    b_cpu_dtype = torch.bfloat16 if dtype == torch.bfloat16 else torch.float32
    per_step_hidden: list[torch.Tensor | None] = [None] * total_steps
    per_step_b_next_cpu: list[torch.Tensor | None] = [None] * total_steps
    per_step_z_pre: list[torch.Tensor | None] = [None] * total_steps
    per_step_d_attn: list[torch.Tensor | None] = [None] * total_steps
    per_step_d_mlp: list[torch.Tensor | None] = [None] * total_steps
    per_step_sidecar_delta: list[torch.Tensor | None] = [None] * total_steps
    per_step_h_delta: list[torch.Tensor | None] = [None] * total_steps
    per_step_msg_norms: list[torch.Tensor | None] = [None] * total_steps
    per_step_msg_beta23: list[torch.Tensor | None] = [None] * total_steps
    per_step_router_idx: list[torch.Tensor | None] = [None] * total_steps
    per_step_router_w: list[torch.Tensor | None] = [None] * total_steps
    per_step_blk_alpha: list[torch.Tensor | None] = [None] * total_steps

    l23_q_in_cpu: torch.Tensor | None = None
    l23_k_in_cpu: torch.Tensor | None = None
    l23_v_in_cpu: torch.Tensor | None = None
    l23_pos_cpu: torch.Tensor | None = None

    span_slices: list[tuple[int, int, str]] = []
    span_cursor = 0
    for sp in norm_spans:
        bank_key = active_sb.resolve_bank_key(sp["bank"])
        s_len_sp = len(sp["token_ids"])
        span_slices.append((span_cursor, span_cursor + s_len_sp, bank_key))
        span_cursor += s_len_sp
    has_any_sidecar = any(active_sb.has_active_sidecar(bk) for _, _, bk in span_slices)

    from torch.utils.checkpoint import checkpoint
    from transformers.masking_utils import (
        create_causal_mask,
        create_recurrent_attention_mask,
        create_sliding_window_causal_mask,
    )
    from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

    saved_param_req_grad: list[tuple[torch.nn.Parameter, bool]] = [
        (p, bool(p.requires_grad)) for p in engine.model.parameters()
    ]
    for p, _ in saved_param_req_grad:
        p.requires_grad_(False)

    try:
        total_toks = len(all_token_ids)
        with torch.enable_grad():
            retained_h_outs: list[torch.Tensor | None] = [None] * total_steps
            input_ids = torch.tensor([all_token_ids], dtype=torch.long, device=dev)
            past_seen = int(pre_capture_base_cache.get_seq_length())
            pos_ids = (torch.arange(total_toks, device=dev, dtype=torch.long) + past_seen).unsqueeze(0)
            inputs_embeds = lookup_inkling_inputs_embeds(
                tm,
                input_ids,
                embed_overlay_fn=active_sb.embed_overlay_fn,
            ).detach().requires_grad_(True)

            mask_kwargs = {
                "config": cfg,
                "inputs_embeds": inputs_embeds,
                "attention_mask": None,
                "cache": pre_capture_base_cache,
                "position_ids": pos_ids,
            }
            causal_masks = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }
            rel_dists = {
                "full_attention": get_relative_distance(inputs_embeds, pre_capture_base_cache, is_sliding=False),
                "sliding_attention": get_relative_distance(inputs_embeds, pre_capture_base_cache, is_sliding=True),
            }

            def _run_traced_visit(
                v_step: int,
                layer_idx: int,
                pass_idx: int,
                h_in: torch.Tensor,
                b_states: torch.Tensor,
                messages: torch.Tensor | None = None,
                msg_src: tuple[torch.Tensor, torch.Tensor, int] | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                lyr = tm.layers[layer_idx]
                c_idx = visit_to_cache_idx(v_step, topology)
                c_offset = c_idx - layer_idx
                attn_type = lyr.attention_type
                recorded = [False]
                beta23: torch.Tensor | None = None
                if msg_src is not None:
                    prev_b_src, prev_h_src, loop_li_src = msg_src
                    with torch.no_grad():
                        beta23 = _compute_message_beta23(
                            tm.message_input,
                            prev_b_src.detach(),
                            prev_h_src.detach(),
                            loop_li_src,
                        )

                def _visit_step_impl(
                    cur_h_in: torch.Tensor,
                    cur_b_states: torch.Tensor,
                    cur_messages: torch.Tensor | None,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    nonlocal l23_q_in_cpu, l23_k_in_cpu, l23_v_in_cpu, l23_pos_cpu
                    local_cache = _clone_cache_for_indices(pre_capture_base_cache, (c_idx,))
                    enforce_no_record_past(local_cache)
                    base_post_mlp_holder: list[torch.Tensor] = []

                    def _traced_sidecar_hook(
                        visit_i: int,
                        _layer_i: int,
                        post_mlp_base: torch.Tensor,
                        z_pre_in: torch.Tensor,
                    ) -> torch.Tensor:
                        base_post_mlp_holder.append(post_mlp_base.detach())
                        if not has_any_sidecar:
                            return post_mlp_base
                        patched = post_mlp_base.clone()
                        for sl_lo, sl_hi, bk in span_slices:
                            if sl_hi > sl_lo:
                                patched[:, sl_lo:sl_hi, :] = active_sb.apply_visit_step(
                                    bk,
                                    visit_i,
                                    post_mlp_base[:, sl_lo:sl_hi, :],
                                    pre_mlp_input=z_pre_in[:, sl_lo:sl_hi, :],
                                )
                        return patched

                    v_ctx = VisitCallContext(
                        visit_idx=v_step,
                        layer_idx=layer_idx,
                        pass_idx=pass_idx,
                        cache_layer_idx=c_idx,
                        cache_offset=c_offset,
                        decoder_layer=lyr,
                        hidden_states=cur_h_in,
                        block_states=cur_b_states,
                        messages=cur_messages,
                        position_ids=pos_ids,
                        position_embeddings=None,
                        attention_mask=causal_masks.get(attn_type),
                        relative_distance=rel_dists.get(attn_type),
                        conv_mask=causal_masks.get("linear_attention"),
                        cache=local_cache,
                        post_mlp_hook=_traced_sidecar_hook,
                        capture_router=True,
                    )
                    v_res = execute_visit_subblocks(
                        v_ctx,
                        capture_router=True,
                        capture_message_gate_norms=not recorded[0],
                    )
                    h_out = v_res.hidden_states
                    assert v_res.block_states is not None
                    b_next = v_res.block_states

                    if not recorded[0]:
                        recorded[0] = True
                        assert (
                            v_res.mlp_in is not None
                            and v_res.attn_conv is not None
                            and v_res.post_mlp is not None
                            and v_res.router_indices is not None
                            and v_res.router_weights is not None
                            and v_res.msg_gate_norms is not None
                        )
                        if v_step == total_steps - 1:
                            assert v_res.q_in is not None and v_res.k_in is not None and v_res.v_in is not None
                            l23_q_in_cpu = v_res.q_in.detach().cpu()
                            l23_k_in_cpu = v_res.k_in.detach().cpu()
                            l23_v_in_cpu = v_res.v_in.detach().cpu()
                            l23_pos_cpu = pos_ids.detach().cpu()

                        h_m_val = (
                            v_res.attn_conv.detach().float()
                            if lyr.is_block_boundary
                            else (cur_h_in.detach().float() + v_res.attn_conv.detach().float())
                        )
                        alpha_5 = _compute_block_attn_alpha_5tower(
                            lyr.mlp_input, b_next.detach(), h_m_val
                        )
                        post_mlp_base_det = base_post_mlp_holder[0]
                        sc_delta = (v_res.post_mlp.detach().float() - post_mlp_base_det.float())[0]

                        per_step_hidden[v_step] = h_out[0].detach().float().cpu()
                        per_step_b_next_cpu[v_step] = b_next.detach().to(device="cpu", dtype=b_cpu_dtype)
                        per_step_z_pre[v_step] = v_res.mlp_in[0].detach().float().cpu()
                        per_step_d_attn[v_step] = v_res.attn_conv[0].detach().float().cpu()
                        per_step_d_mlp[v_step] = v_res.post_mlp[0].detach().float().cpu()
                        per_step_sidecar_delta[v_step] = sc_delta.cpu()
                        per_step_h_delta[v_step] = (
                            h_out[0].detach().float() - cur_h_in[0].detach().float()
                        ).cpu()
                        per_step_msg_norms[v_step] = v_res.msg_gate_norms.detach().cpu()
                        if beta23 is None:
                            per_step_msg_beta23[v_step] = torch.zeros(
                                (total_toks, 4, 2), dtype=torch.float32
                            )
                        else:
                            per_step_msg_beta23[v_step] = beta23[0].detach().float().cpu()
                        per_step_router_idx[v_step] = (
                            v_res.router_indices.view(total_toks, -1).detach().to(torch.int32).cpu()
                        )
                        per_step_router_w[v_step] = (
                            v_res.router_weights.view(total_toks, -1).detach().float().cpu()
                        )
                        per_step_blk_alpha[v_step] = alpha_5[0].detach().cpu()

                    return h_out, b_next

                if messages is None:
                    h_out_ck, b_next_ck = checkpoint(
                        lambda hi, bs: _visit_step_impl(hi, bs, None),
                        h_in,
                        b_states,
                        use_reentrant=False,
                    )
                else:
                    h_out_ck, b_next_ck = checkpoint(
                        _visit_step_impl,
                        h_in,
                        b_states,
                        messages,
                        use_reentrant=False,
                    )
                h_out_ck.retain_grad()
                retained_h_outs[v_step] = h_out_ck
                return h_out_ck, b_next_ck

            hidden, b_states = walk_48_visit_recurrence(
                tm,
                cfg,
                inputs_embeds,
                _run_traced_visit,
            )

            final_h = tm.final_input(b_states, hidden)[0]
            final_h_cpu = final_h[0].detach().float().cpu()
            full_final_normed = tm.norm(final_h).to(dtype)[0]  # [T, D]

            pos_targets_list: list[torch.Tensor] = []
            neg_targets_list: list[torch.Tensor] = []
            z_pos_raw_list: list[torch.Tensor] = []
            z_neg_raw_list: list[torch.Tensor] = []
            margin_terms: list[torch.Tensor] = []
            for start in range(0, total_toks, CODA_LOGIT_CHUNK_TOKENS):
                end = min(total_toks, start + CODA_LOGIT_CHUNK_TOKENS)
                normed_slice = full_final_normed[start:end]
                raw_chunk = backbone.lm_head(normed_slice)
                if active_sb.unembed_overlay_fn is not None:
                    raw_chunk = active_sb.unembed_overlay_fn(normed_slice, raw_chunk)
                raw_chunk_f = raw_chunk.float()
                chunk_logits = backbone.logit_softcap(raw_chunk_f)
                k2 = min(2, int(chunk_logits.shape[-1]))
                top2 = torch.topk(chunk_logits.detach(), k=k2, dim=-1).indices
                p_ids = top2[:, 0]
                n_ids = top2[:, 1] if k2 > 1 else top2[:, 0]
                rows = torch.arange(end - start, device=dev)
                margin_terms.append((chunk_logits[rows, p_ids] - chunk_logits[rows, n_ids]).sum())
                pos_targets_list.append(p_ids)
                neg_targets_list.append(n_ids)
                z_pos_raw_list.append(raw_chunk_f[rows, p_ids].detach().cpu())
                z_neg_raw_list.append(raw_chunk_f[rows, n_ids].detach().cpu())

            pos_ids_target = torch.cat(pos_targets_list, dim=0)
            neg_ids_target = torch.cat(neg_targets_list, dim=0)
            z_pos_raw_cpu = torch.cat(z_pos_raw_list, dim=0)
            z_neg_raw_cpu = torch.cat(z_neg_raw_list, dim=0)
            margin_sum = torch.stack(margin_terms).sum()
            margin_sum.backward()

        grad_all = torch.stack(
            [
                (
                    retained_h_outs[s].grad[0].detach().float().cpu()
                    if (retained_h_outs[s] is not None and retained_h_outs[s].grad is not None)
                    else torch.zeros((total_toks, int(cfg.hidden_size)), dtype=torch.float32, device="cpu")
                )
                for s in selected_steps
            ],
            dim=0,
        )
        del retained_h_outs, full_final_normed, final_h, hidden, b_states, inputs_embeds, margin_sum
    finally:
        for p, orig_rg in saved_param_req_grad:
            p.requires_grad_(orig_rg)

    def _req_cpu(buf: list[torch.Tensor | None], idx: int) -> torch.Tensor:
        val = buf[idx]
        assert val is not None
        return val

    hidden_all = torch.stack([_req_cpu(per_step_hidden, s) for s in selected_steps], dim=0)
    z_pre_all = torch.stack([_req_cpu(per_step_z_pre, s) for s in selected_steps], dim=0)
    d_attn_all = torch.stack([_req_cpu(per_step_d_attn, s) for s in selected_steps], dim=0)
    d_mlp_all = torch.stack([_req_cpu(per_step_d_mlp, s) for s in selected_steps], dim=0)
    sidecar_delta_all = torch.stack([_req_cpu(per_step_sidecar_delta, s) for s in selected_steps], dim=0)
    h_delta_all = torch.stack([_req_cpu(per_step_h_delta, s) for s in selected_steps], dim=0)
    msg_norms_all = torch.stack([_req_cpu(per_step_msg_norms, s) for s in selected_steps], dim=0)
    msg_beta23_all = torch.stack([_req_cpu(per_step_msg_beta23, s) for s in selected_steps], dim=0)
    router_idx_all = torch.stack([_req_cpu(per_step_router_idx, s) for s in selected_steps], dim=0)
    router_w_all = torch.stack([_req_cpu(per_step_router_w, s) for s in selected_steps], dim=0)
    blk_alpha_all = torch.stack([_req_cpu(per_step_blk_alpha, s) for s in selected_steps], dim=0)

    with torch.no_grad():
        norm_w_cpu = tm.norm.weight.detach().float().cpu()
        lm_w_dev = backbone.lm_head.weight.detach().float().clone()
        if active_sb._unembed_patch_ids is not None and active_sb._unembed_patch_matrix is not None:
            lm_w_dev.index_copy_(
                0,
                active_sb._unembed_patch_ids.to(device=lm_w_dev.device),
                active_sb._unembed_patch_matrix.to(device=lm_w_dev.device, dtype=lm_w_dev.dtype),
            )
        lm_w_cpu = lm_w_dev.cpu()
        softcap_val = float(cfg.final_logit_softcapping)
        vocab_out = min(int(lm_w_dev.shape[0]), int(getattr(cfg, "unpadded_vocab_size", lm_w_dev.shape[0])))
        k_coda = max(1, min(int(top_k_coda_logits) if top_k_coda_logits > 0 else 16, vocab_out))
        lm_w_t_dev = lm_w_dev[:vocab_out].T

        selected_set = set(selected_steps)
        coda_by_step: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        for s in sorted(x for x in selected_set if x < coda_first_visit or x >= total_steps - 1):
            h_s = _req_cpu(per_step_hidden, s).unsqueeze(0).to(dev, dtype=dtype)
            b_s = _req_cpu(per_step_b_next_cpu, s).to(dev, dtype=torch.float32)
            normed_coda_s = _run_coda_block4_from_visit(
                engine,
                s,
                h_s,
                b_s,
                base_cache=pre_capture_base_cache,
                stage_source_cache=None,
                span_slices=span_slices,
                sidecar_bank=active_sb,
            )[0]
            coda_by_step[s] = _chunked_softcapped_topk_logits(
                normed_coda_s,
                lm_w_t_dev,
                k_coda=k_coda,
                softcap_val=softcap_val,
                chunk_tokens=CODA_LOGIT_CHUNK_TOKENS,
            )

        # Advance ONE `coda_stage_cache` sequentially across `v_step = 42..46` (`0` 5-way GPU cache clones!):
        mid_coda_targets = sorted(x for x in selected_set if coda_first_visit <= x < total_steps - 1)
        if mid_coda_targets:
            max_mid_target = max(mid_coda_targets)
            coda_mutable_all = [
                visit_to_cache_idx(coda_first_visit + (l_idx - loop_end), topology)
                for l_idx in range(loop_end, n_layers)
            ]
            coda_stage_cache = _clone_cache_for_indices(pre_capture_base_cache, coda_mutable_all)
            enforce_no_record_past(coda_stage_cache)

            h_41 = _req_cpu(per_step_hidden, coda_first_visit - 1).unsqueeze(0).to(dev, dtype=dtype)
            b_41 = _req_cpu(per_step_b_next_cpu, coda_first_visit - 1).to(dev, dtype=torch.float32)
            s_len_all = int(h_41.shape[1])
            past_seen_base = int(pre_capture_base_cache.get_seq_length())
            pos_all = (torch.arange(s_len_all, device=dev, dtype=torch.long) + past_seen_base).unsqueeze(0)
            mk_all = {
                "config": cfg,
                "inputs_embeds": h_41,
                "attention_mask": None,
                "cache": pre_capture_base_cache,
                "position_ids": pos_all,
            }
            cm_all = {
                "full_attention": create_causal_mask(**mk_all),
                "sliding_attention": create_sliding_window_causal_mask(**mk_all),
                "linear_attention": create_recurrent_attention_mask(**mk_all),
            }
            rd_all = {
                "full_attention": get_relative_distance(h_41, pre_capture_base_cache, is_sliding=False),
                "sliding_attention": get_relative_distance(h_41, pre_capture_base_cache, is_sliding=True),
            }
            cur_h_st = h_41
            cur_b_st = b_41

            def _mid_coda_sidecar_hook(
                v_idx: int,
                _l_idx: int,
                post_mlp_base: torch.Tensor,
                z_pre_in: torch.Tensor,
            ) -> torch.Tensor:
                if not has_any_sidecar:
                    return post_mlp_base
                patched = post_mlp_base.clone()
                for sl_lo, sl_hi, bk in span_slices:
                    if sl_hi > sl_lo:
                        patched[:, sl_lo:sl_hi, :] = active_sb.apply_visit_step(
                            bk,
                            v_idx,
                            post_mlp_base[:, sl_lo:sl_hi, :],
                            pre_mlp_input=z_pre_in[:, sl_lo:sl_hi, :],
                        )
                return patched

            for layer_idx in range(loop_end, n_layers - 1):
                coda_v = coda_first_visit + (layer_idx - loop_end)
                if coda_v > max_mid_target:
                    break
                lyr = tm.layers[layer_idx]
                c_idx = visit_to_cache_idx(coda_v, topology)
                c_offset = c_idx - layer_idx
                attn_type = lyr.attention_type
                mid_ctx = VisitCallContext(
                    visit_idx=coda_v,
                    layer_idx=layer_idx,
                    pass_idx=0,
                    cache_layer_idx=c_idx,
                    cache_offset=c_offset,
                    decoder_layer=lyr,
                    hidden_states=cur_h_st,
                    block_states=cur_b_st,
                    messages=None,
                    position_ids=pos_all,
                    position_embeddings=None,
                    attention_mask=cm_all.get(attn_type),
                    relative_distance=rd_all.get(attn_type),
                    conv_mask=cm_all.get("linear_attention"),
                    cache=coda_stage_cache,
                    post_mlp_hook=_mid_coda_sidecar_hook,
                )
                mid_res = execute_visit_subblocks(mid_ctx)
                cur_h_st = mid_res.hidden_states
                assert mid_res.block_states is not None
                cur_b_st = mid_res.block_states

                if coda_v in selected_set:
                    h_cv = _req_cpu(per_step_hidden, coda_v).unsqueeze(0).to(dev, dtype=dtype)
                    b_cv = _req_cpu(per_step_b_next_cpu, coda_v).to(dev, dtype=torch.float32)
                    normed_cv = _run_coda_block4_from_visit(
                        engine,
                        coda_v,
                        h_cv,
                        b_cv,
                        base_cache=pre_capture_base_cache,
                        stage_source_cache=coda_stage_cache,
                        span_slices=span_slices,
                        sidecar_bank=active_sb,
                    )[0]
                    coda_by_step[coda_v] = _chunked_softcapped_topk_logits(
                        normed_cv,
                        lm_w_t_dev,
                        k_coda=k_coda,
                        softcap_val=softcap_val,
                        chunk_tokens=CODA_LOGIT_CHUNK_TOKENS,
                    )

        coda_top_logits = torch.stack([coda_by_step[s][0] for s in selected_steps], dim=0)
        coda_top_ids = torch.stack([coda_by_step[s][1] for s in selected_steps], dim=0)

        # `[3, T, 4]` loop-pass aggregated `MessageGate` norms across `{q, k, v, mlp}`:
        n_passes = int(cfg.loop_num_passes)
        loop_len = loop_end - loop_start
        msg_gate_loop3_rows: list[torch.Tensor] = []
        for p_idx in range(n_passes):
            p_lo = loop_start + p_idx * loop_len
            p_hi = p_lo + loop_len
            pass_visits = [_req_cpu(per_step_msg_norms, v) for v in range(p_lo, p_hi)]
            msg_gate_loop3_rows.append(torch.stack(pass_visits, dim=0).mean(dim=0))
        msg_gate_loop3 = torch.stack(msg_gate_loop3_rows, dim=0).to(torch.float32)

        # Dynamic top-`16` RMS outlier coordinate trajectories across `(V_sel, T)`:
        d_hidden = int(hidden_all.shape[-1])
        k_out = min(TOP_OUTLIER_COORDS, d_hidden)
        coord_rms = torch.sqrt(hidden_all.pow(2).mean(dim=(0, 1)) + 1e-12)
        outlier_rms_topk_coords = torch.topk(coord_rms, k=k_out, dim=-1).indices.to(torch.int32)
        outlier_rms_topk_traj = hidden_all[:, :, outlier_rms_topk_coords.long()].to(torch.float32)

        # Exact `final_input` RMSNorm + `sech^2(z / 30)` softcap Jacobian on `dla_*_48`:
        pos_cpu = pos_ids_target.detach().cpu()
        neg_cpu = neg_ids_target.detach().cpu()
        if softcap_val > 0.0:
            sech2_pos = (1.0 - torch.tanh(z_pos_raw_cpu / softcap_val).square()).unsqueeze(-1)
            sech2_neg = (1.0 - torch.tanh(z_neg_raw_cpu / softcap_val).square()).unsqueeze(-1)
        else:
            sech2_pos = torch.ones((total_toks, 1), dtype=torch.float32)
            sech2_neg = torch.ones((total_toks, 1), dtype=torch.float32)
        v_weighted = (sech2_pos * lm_w_cpu[pos_cpu] - sech2_neg * lm_w_cpu[neg_cpu]) * norm_w_cpu.unsqueeze(0)
        final_rms_sq = final_h_cpu.pow(2).mean(dim=-1, keepdim=True) + float(cfg.rms_norm_eps)
        final_rms = torch.sqrt(final_rms_sq)
        radial_proj = (final_h_cpu * v_weighted).mean(dim=-1, keepdim=True) / final_rms_sq
        u_dla = (v_weighted - radial_proj * final_h_cpu) / final_rms

        dla_attn_48 = (d_attn_all * u_dla.unsqueeze(0)).sum(dim=-1)
        dla_mlp_48 = (d_mlp_all * u_dla.unsqueeze(0)).sum(dim=-1)
        dla_visit_48 = (h_delta_all * u_dla.unsqueeze(0)).sum(dim=-1)
        atp_visit_48 = (h_delta_all * grad_all).sum(dim=-1)
        sidecar_norm_48 = sidecar_delta_all.norm(dim=-1)
        sidecar_atp_48 = (sidecar_delta_all * grad_all).sum(dim=-1)

        assert (
            l23_q_in_cpu is not None
            and l23_k_in_cpu is not None
            and l23_v_in_cpu is not None
            and l23_pos_cpu is not None
        )
        l23_layer = tm.layers[n_layers - 1]
        l23_clause_attn = _compute_l23_clause_attn_with_sink(
            l23_layer.self_attn,
            l23_q_in_cpu,
            l23_k_in_cpu,
            l23_v_in_cpu,
            l23_pos_cpu,
            l23_base_cache,
            l23_c_idx,
            len(all_token_ids),
        )
        unforced_token_mask, first_unforced_locus = _compute_unforced_token_mask(
            engine, norm_spans, all_token_ids, payload_grammar
        )

    token_pieces = [engine.decode_single_token_piece(tid) for tid in all_token_ids]
    tensors_to_save = {
        "hidden_48": hidden_all.contiguous(),
        "z_pre_mlp_48": z_pre_all.contiguous(),
        "coda_top_logits": coda_top_logits.contiguous(),
        "coda_top_ids": coda_top_ids.contiguous(),
        "dla_attn_48": dla_attn_48.contiguous(),
        "dla_mlp_48": dla_mlp_48.contiguous(),
        "dla_visit_48": dla_visit_48.contiguous(),
        "atp_visit_48": atp_visit_48.contiguous(),
        "msg_gate_norms": msg_norms_all.contiguous(),
        "msg_gate_loop3": msg_gate_loop3.contiguous(),
        "msg_beta23": msg_beta23_all.contiguous(),
        "router_topk_idx": router_idx_all.contiguous(),
        "router_tau8_48": router_w_all.contiguous(),
        "block_alpha": blk_alpha_all.contiguous(),
        "l23_clause_attn": l23_clause_attn.contiguous(),
        "outlier_rms_topk_coords": outlier_rms_topk_coords.contiguous(),
        "outlier_rms_topk_traj": outlier_rms_topk_traj.contiguous(),
        "sidecar_norm_48": sidecar_norm_48.contiguous(),
        "sidecar_atp_48": sidecar_atp_48.contiguous(),
        "unforced_token_mask": unforced_token_mask.contiguous(),
    }
    metadata = {
        "schema_version": PORTIA_INKLING_VISIT48_SCHEMA_V1,
        "coda_lens_mode": "block4_layers18_23_final_input",
        "model_id": str(
            engine.runtime_provenance.get("resolved_model_family")
            or engine.runtime_provenance.get("requested_model")
            or "thinkingmachines/Inkling-2-Mini"
        ),
        "token_ids_json": json.dumps(all_token_ids),
        "token_pieces_json": json.dumps(token_pieces),
        "visit_steps_json": json.dumps(selected_steps),
        "first_unforced_locus": str(first_unforced_locus),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors_to_save, str(out_path), metadata=metadata)
    sha256_hex = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {
        "output_safetensors_path": str(out_path),
        "schema_version": PORTIA_INKLING_VISIT48_SCHEMA_V1,
        "coda_lens_mode": "block4_layers18_23_final_input",
        "num_tokens": len(all_token_ids),
        "num_visit_steps": len(selected_steps),
        "first_unforced_locus": first_unforced_locus,
        "sha256": sha256_hex,
    }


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

    from .kv_snapshots import create_inkling_loop_cache

    backbone = unwrap_inkling_text_backbone(engine.model)
    cfg = backbone.text_config
    topo = engine.topology
    dev = engine.device
    if kv_slot is not None and hasattr(engine, "_assert_slot_not_poisoned"):
        engine._assert_slot_not_poisoned(kv_slot)
    active_sb = engine.resolve_slot_sidecar_bank(slot_id=kv_slot, req=req, mutate_slot=False)

    # 1. Resolve source tokens & cursor index (without mutating any episode `kv_slot`!):
    raw_src_ids = req.get("source_token_ids") or req.get("prompt_token_ids")
    raw_src_text = req.get("source_wire_text") or req.get("source_prompt") or req.get("prompt_wire")
    if isinstance(raw_src_ids, list) and raw_src_ids:
        src_ids = [int(t) for t in raw_src_ids]
    elif isinstance(raw_src_text, str) and raw_src_text:
        from .engine import tokenize_tml_v0_wire_text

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
        from .engine import (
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
    resolved_src_bank = active_sb.resolve_bank_key(req.get("source_bank", BASE_BANK))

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
