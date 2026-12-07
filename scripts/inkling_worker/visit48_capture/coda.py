"""Block-4 coda replay and chunked top-k projection."""
from __future__ import annotations

from typing import Any

from .. import visit48_capture as _pkg
from .measurements import _req_cpu


def _chunked_softcapped_topk_logits(
    normed_h_seq: Any,
    lm_w_vocab: Any,
    *,
    k_coda: int,
    softcap_val: float,
    patch_ids: Any = None,
    patch_mat: Any = None,
    chunk_tokens: int = _pkg.CODA_LOGIT_CHUNK_TOKENS,
) -> tuple[Any, Any]:
    """Project `[T, D]` normed states through native-dtype `lm_head.weight[:vocab_out]` in `< 50 MB`
    token chunks (`chunk_tokens = 16`), upcast logits to `float32`, and apply any `_unembed_patch_ids`
    overrides out-of-place without mutating `backbone.lm_head.weight`."""
    import torch
    import torch.nn.functional as F

    total_toks = int(normed_h_seq.shape[0])
    vocab_out = int(lm_w_vocab.shape[0])
    vals_chunks: list[torch.Tensor] = []
    ids_chunks: list[torch.Tensor] = []
    step = max(1, int(chunk_tokens))

    pids_v = None
    pmat_v = None
    if patch_ids is not None and patch_mat is not None:
        valid = (patch_ids >= 0) & (patch_ids < vocab_out)
        if bool(valid.any()):
            pids_v = patch_ids[valid].to(device=lm_w_vocab.device, dtype=torch.long)
            pmat_v = patch_mat[valid].to(device=lm_w_vocab.device, dtype=lm_w_vocab.dtype)

    for start in range(0, total_toks, step):
        end = min(total_toks, start + step)
        chunk_h = normed_h_seq[start:end].to(device=lm_w_vocab.device, dtype=lm_w_vocab.dtype)
        raw_chunk = F.linear(chunk_h, lm_w_vocab).to(dtype=torch.float32)
        if pids_v is not None and pmat_v is not None:
            patched_cols = F.linear(chunk_h, pmat_v).to(dtype=torch.float32)
            raw_chunk = raw_chunk.index_copy(-1, pids_v, patched_cols)
        raw_vals, raw_i64 = torch.topk(raw_chunk, k=k_coda, dim=-1)
        capped_vals = (
            torch.tanh(raw_vals / softcap_val) * softcap_val
            if softcap_val > 0.0
            else raw_vals
        )
        vals_chunks.append(capped_vals.detach().cpu().to(torch.float32))
        ids_chunks.append(raw_i64.detach().cpu().to(torch.int32))
    return torch.cat(vals_chunks, dim=0), torch.cat(ids_chunks, dim=0)


def _slice_patched_lm_head_rows_cpu(
    lm_w_native: Any,
    active_sb: Any,
    token_ids: list[int],
    *,
    out_dtype: Any,
) -> Any:
    """Slice only `len(token_ids)` rows from native-dtype `lm_head.weight` to CPU and apply
    `_unembed_patch_ids` overrides out-of-place without ever mutating `backbone.lm_head.weight`."""
    import torch

    if not token_ids:
        return torch.empty((0, int(lm_w_native.shape[1])), dtype=out_dtype, device="cpu")
    idx_dev = torch.tensor(token_ids, dtype=torch.long, device=lm_w_native.device)
    rows_cpu = lm_w_native.index_select(0, idx_dev).detach().to(device="cpu", dtype=out_dtype).contiguous()
    patch_ids = getattr(active_sb, "_unembed_patch_ids", None) if active_sb is not None else None
    patch_mat = getattr(active_sb, "_unembed_patch_matrix", None) if active_sb is not None else None
    if patch_ids is not None and patch_mat is not None:
        patch_lut = {int(pid): r_i for r_i, pid in enumerate(patch_ids.detach().cpu().tolist())}
        hits = [(out_i, patch_lut[tid]) for out_i, tid in enumerate(token_ids) if tid in patch_lut]
        if hits:
            out_idx = torch.tensor([h[0] for h in hits], dtype=torch.long, device="cpu")
            src_idx = torch.tensor([h[1] for h in hits], dtype=torch.long, device=patch_mat.device)
            patched_rows = patch_mat.detach().index_select(0, src_idx).to(device="cpu", dtype=out_dtype)
            rows_cpu = rows_cpu.index_copy(0, out_idx, patched_rows).contiguous()
    return rows_cpu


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

    from ..kv_snapshots import enforce_no_record_past

    eff_sb = sidecar_bank if sidecar_bank is not None else engine.sidecar_bank
    backbone = _pkg.unwrap_inkling_text_backbone(eff_sb.effective_model(engine.model))
    tm = backbone.text_model
    cfg = backbone.text_config
    topology = engine.topology
    dtype = next(tm.parameters()).dtype
    loop_end = int(cfg.loop_layer_index_end)
    n_layers = int(cfg.num_hidden_layers)
    coda_first_visit = topology.total_visit_steps - (n_layers - loop_end)

    if v_step >= topology.total_visit_steps - 1:
        final_h = tm.final_input(b_seq, h_seq)[0]
        return tm.norm(final_h)

    if v_step < coda_first_visit:
        start_layer = loop_end
        src_cache = base_cache
    else:
        coda_offset = v_step - coda_first_visit
        start_layer = loop_end + coda_offset + 1
        src_cache = stage_source_cache if stage_source_cache is not None else base_cache

    mutable_coda_indices = [
        _pkg.visit_to_cache_idx(coda_first_visit + (l_idx - loop_end), topology)
        for l_idx in range(start_layer, n_layers)
    ]
    coda_cache = _pkg._clone_cache_for_indices(src_cache, mutable_coda_indices)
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
        c_idx = _pkg.visit_to_cache_idx(coda_v, topology)
        c_offset = c_idx - layer_idx
        attn_type = lyr.attention_type
        v_ctx = _pkg.VisitCallContext(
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
        v_res = _pkg.execute_visit_subblocks(v_ctx)
        cur_h = v_res.hidden_states
        assert v_res.block_states is not None
        cur_b = v_res.block_states

    final_h = tm.final_input(cur_b, cur_h)[0]
    return tm.norm(final_h)


def _coda_topk_by_visit(
    engine: Any, backbone: Any, active_sb: Any, *, selected_steps: list[int],
    span_slices: list[tuple[int, int, str]], has_any_sidecar: bool, pre_capture_base_cache: Any,
    per_step_hidden: list[Any], per_step_b_next_cpu: list[Any], lm_w_vocab_dev: Any,
    k_coda: int, softcap_val: float, dtype: Any,
) -> tuple[Any, Any]:
    """Replay selected visits against the original cache and one advancing mid-coda cache."""
    import torch
    from ..kv_snapshots import enforce_no_record_past
    from transformers.masking_utils import (
        create_causal_mask,
        create_recurrent_attention_mask,
        create_sliding_window_causal_mask,
    )
    from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

    tm = backbone.text_model
    cfg = backbone.text_config
    topology = engine.topology
    total_steps = topology.total_visit_steps
    dev = engine.device
    loop_end = int(cfg.loop_layer_index_end)
    n_layers = int(cfg.num_hidden_layers)
    coda_first_visit = total_steps - (n_layers - loop_end)
    selected_set = set(selected_steps)
    coda_by_step: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    patch_ids = getattr(active_sb, "_unembed_patch_ids", None)
    patch_mat = getattr(active_sb, "_unembed_patch_matrix", None)

    for s in sorted(x for x in selected_set if x < coda_first_visit or x >= total_steps - 1):
        h_s = _req_cpu(per_step_hidden, s).unsqueeze(0).to(dev, dtype=dtype)
        b_s = _req_cpu(per_step_b_next_cpu, s).to(dev, dtype=torch.float32)
        normed_coda_s = _pkg._run_coda_block4_from_visit(
            engine,
            s,
            h_s,
            b_s,
            base_cache=pre_capture_base_cache,
            stage_source_cache=None,
            span_slices=span_slices,
            sidecar_bank=active_sb,
        )[0]
        coda_by_step[s] = _pkg._chunked_softcapped_topk_logits(
            normed_coda_s,
            lm_w_vocab_dev,
            k_coda=k_coda,
            softcap_val=softcap_val,
            patch_ids=patch_ids,
            patch_mat=patch_mat,
            chunk_tokens=_pkg.CODA_LOGIT_CHUNK_TOKENS,
        )

    # Advance ONE `coda_stage_cache` sequentially across `v_step = 42..46` (`0` 5-way GPU cache clones!):
    mid_coda_targets = sorted(x for x in selected_set if coda_first_visit <= x < total_steps - 1)
    if mid_coda_targets:
        max_mid_target = max(mid_coda_targets)
        coda_mutable_all = [
            _pkg.visit_to_cache_idx(coda_first_visit + (l_idx - loop_end), topology)
            for l_idx in range(loop_end, n_layers)
        ]
        coda_stage_cache = _pkg._clone_cache_for_indices(pre_capture_base_cache, coda_mutable_all)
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
            c_idx = _pkg.visit_to_cache_idx(coda_v, topology)
            c_offset = c_idx - layer_idx
            attn_type = lyr.attention_type
            mid_ctx = _pkg.VisitCallContext(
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
            mid_res = _pkg.execute_visit_subblocks(mid_ctx)
            cur_h_st = mid_res.hidden_states
            assert mid_res.block_states is not None
            cur_b_st = mid_res.block_states

            if coda_v in selected_set:
                h_cv = _req_cpu(per_step_hidden, coda_v).unsqueeze(0).to(dev, dtype=dtype)
                b_cv = _req_cpu(per_step_b_next_cpu, coda_v).to(dev, dtype=torch.float32)
                normed_cv = _pkg._run_coda_block4_from_visit(
                    engine,
                    coda_v,
                    h_cv,
                    b_cv,
                    base_cache=pre_capture_base_cache,
                    stage_source_cache=coda_stage_cache,
                    span_slices=span_slices,
                    sidecar_bank=active_sb,
                )[0]
                coda_by_step[coda_v] = _pkg._chunked_softcapped_topk_logits(
                    normed_cv,
                    lm_w_vocab_dev,
                    k_coda=k_coda,
                    softcap_val=softcap_val,
                    patch_ids=patch_ids,
                    patch_mat=patch_mat,
                    chunk_tokens=_pkg.CODA_LOGIT_CHUNK_TOKENS,
                )

    coda_top_logits = torch.stack([coda_by_step[s][0] for s in selected_steps], dim=0)
    coda_top_ids = torch.stack([coda_by_step[s][1] for s in selected_steps], dim=0)
    return coda_top_logits, coda_top_ids


def _extract_visit48_captured_lm_head_rows(
    all_token_ids: list[int],
    selected_steps: list[int],
    coda_top_ids: Any,
    lm_w_native: Any,
    vocab_out: int,
    unforced_token_mask: Any,
    first_unforced_locus: int,
    *,
    active_sb: Any = None,
    max_tokens: int = 64,
) -> tuple[Any, Any] | None:
    """Harvest sorted unique `{emitted_token_id} ∪ top_5_coda_competitor_tids(v ∈ {17, 23, 29, 41, 47})`
    (`U <= 64`) and `BF16[U, d_model]` `lm_head` rows for `portia-inkling-visit48-v1` sidecars."""
    import torch

    if not all_token_ids or vocab_out <= 0 or max_tokens <= 0:
        return None
    cap_limit = min(int(max_tokens), int(vocab_out))
    n_toks = len(all_token_ids)
    unforced_flags = [int(x) for x in unforced_token_mask.tolist()] if int(unforced_token_mask.numel()) == n_toks else [1] * n_toks

    ordered_pos: list[int] = []
    seen_pos: set[int] = set()
    if 0 <= int(first_unforced_locus) < n_toks:
        ordered_pos.append(int(first_unforced_locus))
        seen_pos.add(int(first_unforced_locus))
    for idx_t in range(n_toks):
        if unforced_flags[idx_t] != 0 and idx_t not in seen_pos:
            ordered_pos.append(idx_t)
            seen_pos.add(idx_t)
    for idx_t in range(n_toks):
        if idx_t not in seen_pos:
            ordered_pos.append(idx_t)
            seen_pos.add(idx_t)

    chosen: set[int] = set()
    for idx_t in ordered_pos:
        if len(chosen) >= cap_limit:
            break
        tid = int(all_token_ids[idx_t])
        if 0 <= tid < vocab_out:
            chosen.add(tid)

    step_to_row = {int(s): r_i for r_i, s in enumerate(selected_steps)}
    probe_rows = [step_to_row[v] for v in (47, 41, 29, 23, 17) if v in step_to_row]
    if not probe_rows and selected_steps:
        probe_rows = [len(selected_steps) - 1]

    if probe_rows and len(chosen) < cap_limit and int(coda_top_ids.ndim) == 3:
        k_avail = min(6, int(coda_top_ids.shape[-1]))
        top_list = coda_top_ids[probe_rows].tolist()
        for rank_i in range(k_avail):
            for p_i in range(len(probe_rows)):
                for idx_t in ordered_pos:
                    if len(chosen) >= cap_limit:
                        break
                    cand = int(top_list[p_i][idx_t][rank_i])
                    if 0 <= cand < vocab_out:
                        chosen.add(cand)

    if not chosen:
        return None
    sorted_tids = sorted(chosen)
    tids_i32 = torch.tensor(sorted_tids, dtype=torch.int32).contiguous()
    rows_bf16 = _slice_patched_lm_head_rows_cpu(
        lm_w_native, active_sb, sorted_tids, out_dtype=torch.bfloat16
    )
    return tids_i32, rows_bf16
