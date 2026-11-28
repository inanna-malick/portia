"""Cache forks and attention, message-gate and token-mask measurements."""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .. import visit48_capture as _pkg


PORTIA_INKLING_VISIT48_SCHEMA_V1: str = "portia-inkling-visit48-v1"
CODA_LOGIT_CHUNK_TOKENS: int = 16
L23_ATTN_QUERY_CHUNK_TOKENS: int = 16
TOP_OUTLIER_COORDS: int = 16


def _clone_cache_for_indices(base_cache: Any, mutable_indices: Iterable[int]) -> Any:
    """Shallow-copy `DynamicCache` and deep-copy only `mutable_indices` layers (`0` full-48 cache copies)."""
    if base_cache is None:
        return None
    shell = _pkg.copy.copy(base_cache)
    layers = list(base_cache.layers)
    for idx in mutable_indices:
        if 0 <= int(idx) < len(layers):
            layers[int(idx)] = _pkg.copy.deepcopy(base_cache.layers[int(idx)])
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
                if phase == "PayloadBody" and int(tid) < _pkg.INKLING_NATURAL_VOCAB_LIMIT:
                    payload_indices.append(pos)
            else:
                if int(tid) >= _pkg.INKLING_NATURAL_VOCAB_LIMIT:
                    mask[pos] = 0
                else:
                    payload_indices.append(pos)
        cursor += len(tids)

    if payload_grammar is not None and engine.ll_tokenizer is not None and payload_indices:
        matcher = engine.grammar_cache.acquire_matcher(payload_grammar)
        if matcher is not None:
            for pos in payload_indices:
                tid = int(all_token_ids[pos])
                ff = [int(t) for t in matcher.compute_ff_tokens() if int(t) < _pkg.INKLING_NATURAL_VOCAB_LIMIT]
                if ff and int(ff[0]) == tid:
                    mask[pos] = 0
                else:
                    mask[pos] = 1
                if not matcher.consume_tokens([tid]):
                    break

    unforced_positions = [i for i in range(total_toks) if int(mask[i].item()) == 1]
    first_unforced = int(unforced_positions[0]) if unforced_positions else -1
    return mask, first_unforced


def _req_cpu(buf: list[Any | None], idx: int) -> Any:
    val = buf[idx]
    assert val is not None
    return val
