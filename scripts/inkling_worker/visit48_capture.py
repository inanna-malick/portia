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

from worker_common.banks import visit_to_cache_idx
from worker_common.grammar import INKLING_NATURAL_VOCAB_LIMIT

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

    tm = engine.text_model
    cfg = engine.text_config
    topology = engine.topology
    dtype = next(tm.parameters()).dtype
    loop_end = int(cfg.loop_layer_index_end)
    n_layers = int(cfg.num_hidden_layers)
    coda_first_visit = topology.total_visit_steps - (n_layers - loop_end)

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
    for layer_idx in range(start_layer, n_layers):
        coda_v = coda_first_visit + (layer_idx - loop_end)
        lyr = tm.layers[layer_idx]
        c_idx = visit_to_cache_idx(coda_v, topology)
        c_offset = c_idx - layer_idx
        block_res = cur_h

        if lyr.attention_type == "sliding_attention":
            h_a = lyr.attention_input(cur_b, cur_h)[0] if lyr.attention_input is not None else cur_h
            q_in = k_in = v_in = lyr.input_layernorm(h_a).to(dtype)
            attn_out, _ = lyr.self_attn(
                hidden_states=q_in,
                key_hidden_states=k_in,
                value_hidden_states=v_in,
                attention_mask=causal_masks["sliding_attention"],
                relative_distance=rel_dists["sliding_attention"],
                conv_mask=causal_masks["linear_attention"],
                cache=coda_cache,
                cache_offset=c_offset,
                position_ids=pos_ids,
            )
        else:
            if lyr.attention_input is None:
                qh = kh = vh = cur_h
            else:
                qh, kh, vh = lyr.attention_input(cur_b, cur_h)
            q_in = lyr.q_input_layernorm(qh).to(dtype)
            k_in = lyr.k_input_layernorm(kh).to(dtype)
            v_in = lyr.v_input_layernorm(vh).to(dtype)
            attn_out, _ = lyr.self_attn(
                hidden_states=q_in,
                key_hidden_states=k_in,
                value_hidden_states=v_in,
                attention_mask=causal_masks["full_attention"],
                relative_distance=rel_dists["full_attention"],
                conv_mask=causal_masks["linear_attention"],
                cache=coda_cache,
                cache_offset=c_offset,
                position_ids=pos_ids,
            )

        attn_conv = lyr.post_attention_convolution(
            attn_out, cache=coda_cache, conv_mask=causal_masks["linear_attention"], cache_offset=c_offset
        )
        res = h_m = attn_conv.float()
        if lyr.is_block_boundary:
            cur_b = torch.cat([cur_b, block_res.unsqueeze(-2)], dim=-2)
        else:
            res = h_m = block_res.float() + h_m

        h_m_mixed = lyr.mlp_input(cur_b, h_m)[0]
        z_pre = lyr.post_attention_layernorm(h_m_mixed).to(dtype)
        mlp_raw = lyr.mlp(z_pre)
        post_mlp = lyr.post_mlp_convolution(
            mlp_raw, cache=coda_cache, conv_mask=causal_masks["linear_attention"], cache_offset=c_offset
        )

        if any(engine.sidecar_bank.has_active_sidecar(bk) for _, _, bk in span_slices):
            patched = post_mlp.clone()
            for sl_lo, sl_hi, bk in span_slices:
                if sl_hi > sl_lo:
                    patched[:, sl_lo:sl_hi, :] = engine.sidecar_bank.apply_visit_step(
                        bk,
                        coda_v,
                        post_mlp[:, sl_lo:sl_hi, :],
                        pre_mlp_input=z_pre[:, sl_lo:sl_hi, :],
                    )
            post_mlp = patched

        cur_h = (res + post_mlp).to(dtype)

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
) -> dict[str, Any]:
    """Capture `48`-visit hidden states, Goodfire Block-4 `Coda-Lens`, `MessageGate` (`[3, T, 4]` + `beta23`),
    top-`16` RMS outliers, router Jaccard/`AtP*`, sidecar `AtP*`, and `L23` post-sink clause attention."""
    from safetensors.torch import save_file
    import torch

    from .kv_snapshots import create_inkling_loop_cache, enforce_no_record_past

    out_path = Path(output_safetensors_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    engine.select_kv_slot(kv_slot)
    slot = engine._current_slot()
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
        if slot.cache is not None and slot.session_token_ids:
            work_cache = _clone_cache_for_indices(slot.cache, ())
            enforce_no_record_past(work_cache)
        else:
            work_cache = create_inkling_loop_cache(engine.text_config)
    else:
        if not slot.session_token_ids:
            raise ValueError("capture_visit48_safetensors requires non-empty spans or existing session_token_ids")
        norm_spans = [{"bank": "Base", "phase": None, "pen": None, "token_ids": list(slot.session_token_ids)}]
        work_cache = create_inkling_loop_cache(engine.text_config)

    all_token_ids = [t for sp in norm_spans for t in sp["token_ids"]]
    if not all_token_ids:
        raise ValueError("capture_visit48_safetensors received zero tokens across spans")

    tm = engine.text_model
    cfg = engine.text_config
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
        bank_key = engine.sidecar_bank.resolve_bank_key(sp["bank"])
        s_len_sp = len(sp["token_ids"])
        span_slices.append((span_cursor, span_cursor + s_len_sp, bank_key))
        span_cursor += s_len_sp
    has_any_sidecar = any(engine.sidecar_bank.has_active_sidecar(bk) for _, _, bk in span_slices)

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
            inputs_embeds = tm.embed_tokens(input_ids).detach().requires_grad_(True)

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
                h_in: torch.Tensor,
                b_states: torch.Tensor,
                messages: torch.Tensor | None = None,
                beta23: torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                lyr = tm.layers[layer_idx]
                c_idx = visit_to_cache_idx(v_step, topology)
                c_offset = c_idx - layer_idx
                recorded = [False]

                def _visit_step_impl(
                    cur_h_in: torch.Tensor,
                    cur_b_states: torch.Tensor,
                    cur_messages: torch.Tensor | None,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    nonlocal l23_q_in_cpu, l23_k_in_cpu, l23_v_in_cpu, l23_pos_cpu
                    local_cache = _clone_cache_for_indices(pre_capture_base_cache, (c_idx,))
                    enforce_no_record_past(local_cache)
                    block_res = cur_h_in

                    if lyr.attention_type == "sliding_attention":
                        h_a = (
                            lyr.attention_input(cur_b_states, cur_h_in)[0]
                            if lyr.attention_input is not None
                            else cur_h_in
                        )
                        if cur_messages is None:
                            q_raw = k_raw = v_raw = h_a
                            mlp_msg = None
                            m_norms = (
                                torch.zeros((total_toks, 4), dtype=torch.float32, device=dev)
                                if not recorded[0]
                                else None
                            )
                        else:
                            qm, km, vm, mlp_msg = cur_messages.unbind(-2)
                            qg = lyr.q_message_gate(h_a, qm)
                            kg = lyr.k_message_gate(h_a, km)
                            vg = lyr.v_message_gate(h_a, vm)
                            q_raw, k_raw, v_raw = qg, kg, vg
                            m_norms = (
                                torch.stack(
                                    [
                                        (qg.detach().float() - h_a.detach().float()).norm(dim=-1)[0],
                                        (kg.detach().float() - h_a.detach().float()).norm(dim=-1)[0],
                                        (vg.detach().float() - h_a.detach().float()).norm(dim=-1)[0],
                                        torch.zeros((total_toks,), dtype=torch.float32, device=dev),
                                    ],
                                    dim=-1,
                                )
                                if not recorded[0]
                                else None
                            )
                        q_in = lyr.input_layernorm(q_raw).to(dtype)
                        k_in = lyr.input_layernorm(k_raw).to(dtype)
                        v_in = lyr.input_layernorm(v_raw).to(dtype)
                        attn_out, _ = lyr.self_attn(
                            hidden_states=q_in,
                            key_hidden_states=k_in,
                            value_hidden_states=v_in,
                            attention_mask=causal_masks["sliding_attention"],
                            relative_distance=rel_dists["sliding_attention"],
                            conv_mask=causal_masks["linear_attention"],
                            cache=local_cache,
                            cache_offset=c_offset,
                            position_ids=pos_ids,
                        )
                    else:
                        if lyr.attention_input is None:
                            qh = kh = vh = cur_h_in
                        else:
                            qh, kh, vh = lyr.attention_input(cur_b_states, cur_h_in)
                        if cur_messages is None:
                            mlp_msg = None
                            m_norms = (
                                torch.zeros((total_toks, 4), dtype=torch.float32, device=dev)
                                if not recorded[0]
                                else None
                            )
                        else:
                            qm, km, vm, mlp_msg = cur_messages.unbind(-2)
                            qg = lyr.q_message_gate(qh, qm)
                            kg = lyr.k_message_gate(kh, km)
                            vg = lyr.v_message_gate(vh, vm)
                            m_norms = (
                                torch.stack(
                                    [
                                        (qg.detach().float() - qh.detach().float()).norm(dim=-1)[0],
                                        (kg.detach().float() - kh.detach().float()).norm(dim=-1)[0],
                                        (vg.detach().float() - vh.detach().float()).norm(dim=-1)[0],
                                        torch.zeros((total_toks,), dtype=torch.float32, device=dev),
                                    ],
                                    dim=-1,
                                )
                                if not recorded[0]
                                else None
                            )
                            qh, kh, vh = qg, kg, vg
                        q_in = lyr.q_input_layernorm(qh).to(dtype)
                        k_in = lyr.k_input_layernorm(kh).to(dtype)
                        v_in = lyr.v_input_layernorm(vh).to(dtype)
                        if not recorded[0] and v_step == total_steps - 1:
                            l23_q_in_cpu = q_in.detach().cpu()
                            l23_k_in_cpu = k_in.detach().cpu()
                            l23_v_in_cpu = v_in.detach().cpu()
                            l23_pos_cpu = pos_ids.detach().cpu()
                        attn_out, _ = lyr.self_attn(
                            hidden_states=q_in,
                            key_hidden_states=k_in,
                            value_hidden_states=v_in,
                            attention_mask=causal_masks["full_attention"],
                            relative_distance=rel_dists["full_attention"],
                            conv_mask=causal_masks["linear_attention"],
                            cache=local_cache,
                            cache_offset=c_offset,
                            position_ids=pos_ids,
                        )

                    attn_conv = lyr.post_attention_convolution(
                        attn_out,
                        cache=local_cache,
                        conv_mask=causal_masks["linear_attention"],
                        cache_offset=c_offset,
                    )
                    res = h_m = attn_conv.float()
                    if lyr.is_block_boundary:
                        b_next = torch.cat([cur_b_states, block_res.unsqueeze(-2)], dim=-2)
                    else:
                        b_next = cur_b_states
                        res = h_m = block_res.float() + h_m

                    alpha_5 = (
                        _compute_block_attn_alpha_5tower(
                            lyr.mlp_input, b_next.detach(), h_m.detach()
                        )
                        if not recorded[0]
                        else None
                    )
                    h_m_mixed = lyr.mlp_input(b_next, h_m)[0]
                    if mlp_msg is not None:
                        h_m_gated = lyr.mlp_message_gate(h_m_mixed, mlp_msg)
                        if m_norms is not None:
                            m_norms[:, 3] = (
                                h_m_gated.detach().float() - h_m_mixed.detach().float()
                            ).norm(dim=-1)[0]
                        h_m_mixed = h_m_gated

                    z_pre = lyr.post_attention_layernorm(h_m_mixed).to(dtype)
                    flat_z = z_pre.view(-1, int(cfg.hidden_size))
                    _, r_weights, r_indices = lyr.mlp.gate(flat_z)
                    mlp_raw = lyr.mlp.experts(flat_z, r_indices, r_weights).view(
                        1, total_toks, int(cfg.hidden_size)
                    )
                    post_mlp_base = lyr.post_mlp_convolution(
                        mlp_raw,
                        cache=local_cache,
                        conv_mask=causal_masks["linear_attention"],
                        cache_offset=c_offset,
                    )
                    if has_any_sidecar:
                        patched = post_mlp_base.clone()
                        for sl_lo, sl_hi, bk in span_slices:
                            if sl_hi > sl_lo:
                                patched[:, sl_lo:sl_hi, :] = engine.sidecar_bank.apply_visit_step(
                                    bk,
                                    v_step,
                                    post_mlp_base[:, sl_lo:sl_hi, :],
                                    pre_mlp_input=z_pre[:, sl_lo:sl_hi, :],
                                )
                        post_mlp = patched
                    else:
                        post_mlp = post_mlp_base

                    h_out = (res + post_mlp).to(dtype)

                    if not recorded[0]:
                        recorded[0] = True
                        sc_delta = (post_mlp.detach().float() - post_mlp_base.detach().float())[0]
                        per_step_hidden[v_step] = h_out[0].detach().float().cpu()
                        per_step_b_next_cpu[v_step] = b_next.detach().to(device="cpu", dtype=b_cpu_dtype)
                        per_step_z_pre[v_step] = z_pre[0].detach().float().cpu()
                        per_step_d_attn[v_step] = attn_conv[0].detach().float().cpu()
                        per_step_d_mlp[v_step] = post_mlp[0].detach().float().cpu()
                        per_step_sidecar_delta[v_step] = sc_delta.cpu()
                        per_step_h_delta[v_step] = (
                            h_out[0].detach().float() - cur_h_in[0].detach().float()
                        ).cpu()
                        assert m_norms is not None and alpha_5 is not None
                        per_step_msg_norms[v_step] = m_norms.detach().cpu()
                        if beta23 is None:
                            per_step_msg_beta23[v_step] = torch.zeros(
                                (total_toks, 4, 2), dtype=torch.float32
                            )
                        else:
                            per_step_msg_beta23[v_step] = beta23[0].detach().float().cpu()
                        per_step_router_idx[v_step] = (
                            r_indices.view(total_toks, -1).detach().to(torch.int32).cpu()
                        )
                        per_step_router_w[v_step] = r_weights.view(total_toks, -1).detach().float().cpu()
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

            hidden = inputs_embeds
            b_states = inputs_embeds.new_zeros(1, total_toks, 0, int(cfg.hidden_size))
            v_cursor = 0
            for l_i in range(loop_start):
                hidden, b_states = _run_traced_visit(v_cursor, l_i, hidden, b_states)
                v_cursor += 1
            pre_h, pre_b = hidden, b_states
            n_pre_b = int(pre_b.shape[-2])
            for l_i in range(loop_start, loop_end):
                hidden, b_states = _run_traced_visit(v_cursor, l_i, hidden, b_states)
                v_cursor += 1
            for _p in range(1, int(cfg.loop_num_passes)):
                prev_b = b_states[..., n_pre_b + 1 :, :]
                prev_h = hidden
                hidden, b_states = pre_h, pre_b
                for loop_li, l_i in enumerate(range(loop_start, loop_end)):
                    msgs = tm.message_input(prev_b, prev_h, loop_li)
                    with torch.no_grad():
                        b23 = _compute_message_beta23(tm.message_input, prev_b.detach(), prev_h.detach(), loop_li)
                    hidden, b_states = _run_traced_visit(v_cursor, l_i, hidden, b_states, msgs, b23)
                    v_cursor += 1
            for l_i in range(loop_end, n_layers):
                hidden, b_states = _run_traced_visit(v_cursor, l_i, hidden, b_states)
                v_cursor += 1

            final_h = tm.final_input(b_states, hidden)[0]
            full_final_normed = tm.norm(final_h).to(dtype)[0]  # [T, D]

            pos_targets_list: list[torch.Tensor] = []
            neg_targets_list: list[torch.Tensor] = []
            margin_terms: list[torch.Tensor] = []
            for start in range(0, total_toks, CODA_LOGIT_CHUNK_TOKENS):
                end = min(total_toks, start + CODA_LOGIT_CHUNK_TOKENS)
                chunk_logits = engine.model.logit_softcap(
                    engine.model.lm_head(full_final_normed[start:end]).float()
                )
                k2 = min(2, int(chunk_logits.shape[-1]))
                top2 = torch.topk(chunk_logits.detach(), k=k2, dim=-1).indices
                p_ids = top2[:, 0]
                n_ids = top2[:, 1] if k2 > 1 else top2[:, 0]
                rows = torch.arange(end - start, device=dev)
                margin_terms.append((chunk_logits[rows, p_ids] - chunk_logits[rows, n_ids]).sum())
                pos_targets_list.append(p_ids)
                neg_targets_list.append(n_ids)

            pos_ids_target = torch.cat(pos_targets_list, dim=0)
            neg_ids_target = torch.cat(neg_targets_list, dim=0)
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
        del retained_h_outs, full_final_normed, final_h, hidden, b_states, pre_h, pre_b, inputs_embeds, margin_sum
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
        lm_w_dev = engine.model.lm_head.weight.detach().float()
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
            for layer_idx in range(loop_end, n_layers - 1):
                coda_v = coda_first_visit + (layer_idx - loop_end)
                if coda_v > max_mid_target:
                    break
                lyr = tm.layers[layer_idx]
                c_idx = visit_to_cache_idx(coda_v, topology)
                c_offset = c_idx - layer_idx
                block_res = cur_h_st
                h_a = lyr.attention_input(cur_b_st, cur_h_st)[0] if lyr.attention_input is not None else cur_h_st
                q_in = k_in = v_in = lyr.input_layernorm(h_a).to(dtype)
                attn_out, _ = lyr.self_attn(
                    hidden_states=q_in,
                    key_hidden_states=k_in,
                    value_hidden_states=v_in,
                    attention_mask=cm_all["sliding_attention"],
                    relative_distance=rd_all["sliding_attention"],
                    conv_mask=cm_all["linear_attention"],
                    cache=coda_stage_cache,
                    cache_offset=c_offset,
                    position_ids=pos_all,
                )
                attn_conv = lyr.post_attention_convolution(
                    attn_out, cache=coda_stage_cache, conv_mask=cm_all["linear_attention"], cache_offset=c_offset
                )
                res = h_m = attn_conv.float()
                if lyr.is_block_boundary:
                    cur_b_st = torch.cat([cur_b_st, block_res.unsqueeze(-2)], dim=-2)
                else:
                    res = h_m = block_res.float() + h_m
                h_m_mixed = lyr.mlp_input(cur_b_st, h_m)[0]
                z_pre = lyr.post_attention_layernorm(h_m_mixed).to(dtype)
                mlp_raw = lyr.mlp(z_pre)
                post_mlp = lyr.post_mlp_convolution(
                    mlp_raw, cache=coda_stage_cache, conv_mask=cm_all["linear_attention"], cache_offset=c_offset
                )
                if has_any_sidecar:
                    patched = post_mlp.clone()
                    for sl_lo, sl_hi, bk in span_slices:
                        if sl_hi > sl_lo:
                            patched[:, sl_lo:sl_hi, :] = engine.sidecar_bank.apply_visit_step(
                                bk,
                                coda_v,
                                post_mlp[:, sl_lo:sl_hi, :],
                                pre_mlp_input=z_pre[:, sl_lo:sl_hi, :],
                            )
                    post_mlp = patched
                cur_h_st = (res + post_mlp).to(dtype)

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

        final_step_h = _req_cpu(per_step_hidden, total_steps - 1)
        final_rms = torch.sqrt(final_step_h.pow(2).mean(dim=-1, keepdim=True) + float(cfg.rms_norm_eps))
        pos_cpu = pos_ids_target.detach().cpu()
        neg_cpu = neg_ids_target.detach().cpu()
        u_dla = ((lm_w_cpu[pos_cpu] - lm_w_cpu[neg_cpu]) * norm_w_cpu.unsqueeze(0)) / final_rms

        dla_attn_48 = (d_attn_all * u_dla.unsqueeze(0)).sum(dim=-1)
        dla_mlp_48 = (d_mlp_all * u_dla.unsqueeze(0)).sum(dim=-1)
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
