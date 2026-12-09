from __future__ import annotations

from .. import inkling_loop_pass as _pkg
from . import (
    Any,
    Callable,
    LayerVisitResult,
    LoopPassOutput,
    RecurrentLoopTopology,
    Sequence,
    SimpleNamespace,
    VisitCallContext,
    VisitStepTrace,
    dataclasses,
    math,
    os,
    torch,
)

CLOCK4_COORDS: tuple[int, int, int, int] = (2027, 2230, 378, 924)
PASS2_EXIT_CLOCK4_POLARITY: tuple[float, float, float, float] = (-77.8, 41.9, -43.7, -28.0)
PASS2_EXIT_REFERENCE_RMS: float = 5.84
_PASS2_EXIT_NONCLOCK_RMS_2304: float = math.sqrt(
    (2304.0 * (PASS2_EXIT_REFERENCE_RMS**2) - sum(v * v for v in PASS2_EXIT_CLOCK4_POLARITY)) / 2300.0
)


def apply_1pass_clock4_exit_polarity(
    vec: torch.Tensor,
    *,
    clock_coords: Sequence[int] | None = None,
    exit_polarity: Sequence[float] | None = None,
    reference_rms: float | None = None,
) -> torch.Tensor:
    """Flip `CLOCK4 = (2027, 2230, 378, 924)` to Pass-2 exit polarity `(-77.8, +41.9, -43.7, -28.0)`
    scaled 1-homogeneously to non-clock RMS (`reference_rms = 5.84`, releasing the `0.847x` `RMSNorm`
    ballast, `put_put` idempotent; safe no-op when `d_model <= max(clock_coords)`)."""
    coords = tuple(int(c) for c in (_pkg.CLOCK4_COORDS if clock_coords is None else clock_coords))
    polarities = tuple(
        float(p) for p in (_pkg.PASS2_EXIT_CLOCK4_POLARITY if exit_polarity is None else exit_polarity)
    )
    ref_rms = float(_pkg.PASS2_EXIT_REFERENCE_RMS if reference_rms is None else reference_rms)
    if not coords or len(coords) != len(polarities):
        raise ValueError("clock_coords and exit_polarity must be non-empty sequences of equal length")

    d_model = int(vec.shape[-1])
    if any(c < 0 or c >= d_model for c in coords):
        return vec

    orig_dtype = vec.dtype
    out = vec.float().clone()
    c_idx = torch.tensor(coords, dtype=torch.long, device=out.device)
    p_vec = torch.tensor(polarities, dtype=torch.float32, device=out.device)

    full_rms = out.pow(2).mean(dim=-1, keepdim=True).add(1e-12).sqrt()
    n_nonclock = d_model - len(coords)
    if n_nonclock > 0:
        nonclock_mask = torch.ones((d_model,), dtype=torch.bool, device=out.device)
        nonclock_mask[c_idx] = False
        nc_rms = out[..., nonclock_mask].pow(2).mean(dim=-1, keepdim=True).sqrt()
        p_sq_sum = float(p_vec.pow(2).sum().item())
        if d_model == 2304 and abs(ref_rms - PASS2_EXIT_REFERENCE_RMS) < 1e-6 and coords == CLOCK4_COORDS:
            ref_nc_rms = _PASS2_EXIT_NONCLOCK_RMS_2304
        elif d_model * (ref_rms**2) > p_sq_sum * 1.05:
            ref_nc_rms = math.sqrt((d_model * (ref_rms**2) - p_sq_sum) / n_nonclock)
        else:
            ref_nc_rms = _PASS2_EXIT_NONCLOCK_RMS_2304
        scale = torch.where(nc_rms > 1e-6, nc_rms / ref_nc_rms, full_rms / max(ref_rms, 1e-6))
    else:
        scale = full_rms / max(ref_rms, 1e-6)

    scaled_clock = scale * p_vec.reshape(*([1] * (out.ndim - 1)), len(coords))
    out.index_copy_(-1, c_idx, scaled_clock)
    return out.to(dtype=orig_dtype)


def run_48_visit_pass(
    model_or_backbone: Any,
    input_ids: torch.LongTensor | None = None,
    *,
    inputs_embeds: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | dict[str, torch.Tensor | None] | None = None,
    cache: Any = None,
    use_cache: bool = False,
    logits_to_keep: int | torch.Tensor = 0,
    return_logits: bool | None = None,
    capture_coda_norm_input: bool = False,
    slice_final_to_keep: bool = False,
    layer_executor: Callable[[VisitCallContext], LayerVisitResult | torch.Tensor] | None = None,
    post_mlp_hook: Callable[[int, int, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    visit41_resid_post_hook: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
    visit_observer: Callable[[int, torch.Tensor, VisitStepTrace], None] | None = None,
    visit_resid_intervention: Callable[[int, int, int, torch.Tensor], torch.Tensor] | None = None,
    embed_overlay_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    unembed_overlay_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    capture_router_in_observer: bool = False,
    build_hf_masks: bool | None = None,
    topology: RecurrentLoopTopology | None = None,
    prefill_chunk_size: int = 2048,
    apply_1pass_clock_exit_latch: bool = False,
    sync_unvisited_passes: bool = False,
) -> LoopPassOutput:
    """Execute one canonical `48`-visit `Inkling2Loop` forward pass (`< 1e-6` `fp32` parity with HF `forward`)."""
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("Specify exactly one of input_ids or inputs_embeds")

    backbone = _pkg.unwrap_inkling_text_backbone(model_or_backbone)
    text_model = backbone.text_model
    text_config = backbone.text_config
    if topology is not None:
        topo = topology
    else:
        topo = _pkg.RecurrentLoopTopology.from_text_config(text_config)
        env_passes = os.environ.get("PORTIA_INKLING_LOOP_PASSES", "").strip()
        if env_passes:
            if not env_passes.isascii() or not env_passes.isdigit() or int(env_passes) not in (1, 3, 6):
                raise ValueError(
                    f"PORTIA_INKLING_LOOP_PASSES must be '1', '3', or '6', got {env_passes!r}"
                )
            topo = dataclasses.replace(topo, loop_passes=int(env_passes))

    if inputs_embeds is None:
        assert input_ids is not None
        inputs_embeds = _pkg.lookup_inkling_inputs_embeds(
            text_model,
            input_ids,
            embed_overlay_fn=embed_overlay_fn,
        )

    dev = inputs_embeds.device
    seq_len = int(inputs_embeds.shape[1])

    if use_cache and cache is None:
        cache = _pkg.prepare_sync_free_inkling_cache(text_config, device=dev)
    if cache is not None and hasattr(cache, "layers"):
        _pkg.reconcile_inkling_cache_for_loop_passes(
            cache, text_config, topo.loop_passes, device=dev
        )

    past_base = (
        int(cache.get_seq_length())
        if (cache is not None and hasattr(cache, "get_seq_length"))
        else 0
    )
    chunk_sz = int(prefill_chunk_size) if prefill_chunk_size is not None else 0
    if chunk_sz > 0 and (past_base + seq_len) >= 12288:
        chunk_sz = min(chunk_sz, 256 if (past_base + seq_len) >= 24576 else 512)
    if (
        cache is not None
        and chunk_sz > 0
        and seq_len > chunk_sz
        and visit_observer is None
        and visit_resid_intervention is None
        and layer_executor is None
        and post_mlp_hook is None
        and visit41_resid_post_hook is None
        and not isinstance(attention_mask, dict)
    ):
        want_logits = (backbone.lm_head is not None) if return_logits is None else bool(return_logits)
        tail_only = (
            slice_final_to_keep
            and not capture_coda_norm_input
            and isinstance(logits_to_keep, int)
            and logits_to_keep > 0
        )
        keep_from = max(0, seq_len - int(logits_to_keep)) if tail_only else 0

        lhs_chunks: list[torch.Tensor] = []
        coda_chunks: list[torch.Tensor] = []
        for c_lo in range(0, seq_len, chunk_sz):
            c_hi = min(seq_len, c_lo + chunk_sz)
            c_pos = position_ids[:, c_lo:c_hi] if position_ids is not None else None
            c_mask = (
                attention_mask[:, : past_base + c_hi]
                if isinstance(attention_mask, torch.Tensor)
                else None
            )
            need_chunk_lhs = c_hi > keep_from
            c_out = _pkg.run_48_visit_pass(
                backbone,
                inputs_embeds=inputs_embeds[:, c_lo:c_hi, :],
                position_ids=c_pos,
                attention_mask=c_mask,
                cache=cache,
                use_cache=True,
                logits_to_keep=0,
                return_logits=False,
                capture_coda_norm_input=capture_coda_norm_input,
                slice_final_to_keep=False,
                build_hf_masks=build_hf_masks,
                topology=topo,
                prefill_chunk_size=0,
                apply_1pass_clock_exit_latch=apply_1pass_clock_exit_latch,
                sync_unvisited_passes=sync_unvisited_passes,
            )
            if need_chunk_lhs:
                lhs_chunks.append(c_out.last_hidden_state)
            if capture_coda_norm_input and c_out.coda_block4_norm_input is not None:
                coda_chunks.append(c_out.coda_block4_norm_input)

        cat_lhs = torch.cat(lhs_chunks, dim=1)
        if tail_only:
            last_hidden_state = cat_lhs[:, -int(logits_to_keep) :, :]
            sliced_for_logits = last_hidden_state
            coda_out = None
        else:
            last_hidden_state = cat_lhs
            coda_out = torch.cat(coda_chunks, dim=1) if capture_coda_norm_input else None
            if isinstance(logits_to_keep, int):
                sliced_for_logits = (
                    last_hidden_state[:, -logits_to_keep:, :]
                    if logits_to_keep > 0
                    else last_hidden_state
                )
            else:
                sliced_for_logits = last_hidden_state.index_select(
                    1, logits_to_keep.to(last_hidden_state.device)
                )

        if want_logits:
            t_proj = int(sliced_for_logits.shape[1])
            if t_proj <= chunk_sz:
                logits = backbone.project_logits(sliced_for_logits, unembed_overlay_fn=unembed_overlay_fn)
            else:
                logits = torch.cat(
                    [
                        backbone.project_logits(
                            sliced_for_logits[:, p_lo : p_lo + chunk_sz, :],
                            unembed_overlay_fn=unembed_overlay_fn,
                        )
                        for p_lo in range(0, t_proj, chunk_sz)
                    ],
                    dim=1,
                )
        else:
            logits = None

        return _pkg.LoopPassOutput(
            last_hidden_state=last_hidden_state,
            logits=logits,
            cache=cache,
            coda_block4_norm_input=coda_out,
        )

    if position_ids is None:
        if cache is not None and hasattr(cache, "get_position_ids"):
            position_ids = cache.get_position_ids(seq_len, device=dev)
        else:
            past_seen_tokens = int(cache.get_seq_length()) if (cache is not None and hasattr(cache, "get_seq_length")) else 0
            position_ids = (torch.arange(seq_len, device=dev, dtype=torch.long) + past_seen_tokens).unsqueeze(0)

    rotary_emb = getattr(text_model, "rotary_emb", None)
    position_embeddings = rotary_emb(inputs_embeds, position_ids) if rotary_emb is not None else None

    should_build_masks = (layer_executor is None) if build_hf_masks is None else bool(build_hf_masks)
    if isinstance(attention_mask, dict):
        causal_mask_mapping = attention_mask
    elif should_build_masks:
        from transformers.masking_utils import (
            create_causal_mask,
            create_recurrent_attention_mask,
            create_sliding_window_causal_mask,
        )

        mask_kwargs = {
            "config": text_config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": cache,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
    else:
        causal_mask_mapping = {
            "full_attention": None,
            "sliding_attention": None,
            "linear_attention": None,
        }

    if should_build_masks:
        from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

        relative_distance_mapping: dict[str, torch.Tensor | None] = {
            "full_attention": get_relative_distance(inputs_embeds, cache, is_sliding=False),
            "sliding_attention": get_relative_distance(inputs_embeds, cache, is_sliding=True),
        }
    else:
        relative_distance_mapping = {
            "full_attention": None,
            "sliding_attention": None,
        }

    need_subblock_trace = (
        post_mlp_hook is not None
        or visit_observer is not None
        or capture_router_in_observer
    )
    loop_start_idx = topo.prelude_layers
    loop_end_idx = topo.prelude_layers + topo.loop_layers
    pass0_exit_visit = loop_end_idx - 1
    pre_loop_towers = sum(
        1
        for l_i in range(min(loop_start_idx + 1, len(text_model.layers)))
        if getattr(text_model.layers[l_i], "is_block_boundary", False)
    )

    def _step_visit(
        visit_idx: int,
        layer_idx: int,
        pass_idx: int,
        h_cur: torch.Tensor,
        b_cur: torch.Tensor,
        messages: torch.Tensor | None = None,
        _msg_src: tuple[torch.Tensor, torch.Tensor, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        decoder_layer = text_model.layers[layer_idx]
        c_idx = _pkg.visit_to_cache_idx(visit_idx, topo)
        c_offset = c_idx - layer_idx
        attn_type = decoder_layer.attention_type

        ctx = _pkg.VisitCallContext(
            visit_idx=visit_idx,
            layer_idx=layer_idx,
            pass_idx=pass_idx,
            cache_layer_idx=c_idx,
            cache_offset=c_offset,
            decoder_layer=decoder_layer,
            hidden_states=h_cur,
            block_states=b_cur,
            messages=messages,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            attention_mask=causal_mask_mapping.get(attn_type),
            relative_distance=relative_distance_mapping.get(attn_type),
            conv_mask=causal_mask_mapping.get("linear_attention"),
            cache=cache,
            post_mlp_hook=post_mlp_hook,
            capture_router=capture_router_in_observer,
        )

        if layer_executor is not None:
            raw_res = layer_executor(ctx)
            visit_res = raw_res if isinstance(raw_res, _pkg.LayerVisitResult) else _pkg.LayerVisitResult(hidden_states=raw_res)
            if visit_res.block_states is not None:
                b_next = visit_res.block_states
            elif decoder_layer.is_block_boundary:
                b_next = torch.cat([b_cur.to(h_cur.device), h_cur.unsqueeze(-2)], dim=-2)
            else:
                b_next = b_cur
            resid_post = visit_res.hidden_states
        elif need_subblock_trace:
            visit_res = _pkg.execute_visit_subblocks(
                ctx,
                post_mlp_hook=post_mlp_hook,
                capture_router=capture_router_in_observer,
            )
            resid_post = visit_res.hidden_states
            b_next = visit_res.block_states if visit_res.block_states is not None else b_cur
        else:
            if messages is not None:
                resid_post = decoder_layer(
                    h_cur,
                    b_cur,
                    messages,
                    attention_mask=ctx.attention_mask,
                    relative_distance=ctx.relative_distance,
                    conv_mask=ctx.conv_mask,
                    cache=cache,
                    cache_offset=c_offset,
                    position_ids=position_ids,
                )
            elif c_offset != 0:
                resid_post = decoder_layer(
                    h_cur,
                    b_cur,
                    attention_mask=ctx.attention_mask,
                    relative_distance=ctx.relative_distance,
                    conv_mask=ctx.conv_mask,
                    cache=cache,
                    cache_offset=c_offset,
                    position_ids=position_ids,
                )
            else:
                resid_post = decoder_layer(
                    h_cur,
                    b_cur,
                    attention_mask=ctx.attention_mask,
                    relative_distance=ctx.relative_distance,
                    conv_mask=ctx.conv_mask,
                    cache=cache,
                    position_ids=position_ids,
                )
            if decoder_layer.is_block_boundary:
                b_next = torch.cat([b_cur.to(h_cur.device), h_cur.unsqueeze(-2)], dim=-2)
            else:
                b_next = b_cur
            visit_res = None

        if visit41_resid_post_hook is not None and visit_idx == _pkg.VISIT_41_COMMITMENT_IDX:
            resid_post = visit41_resid_post_hook(resid_post, visit_idx)
        if visit_resid_intervention is not None:
            resid_post = visit_resid_intervention(visit_idx, layer_idx, pass_idx, resid_post)
        if apply_1pass_clock_exit_latch and topo.loop_passes == 1 and visit_idx == pass0_exit_visit:
            resid_post = _pkg.apply_1pass_clock4_exit_polarity(resid_post)
            if int(b_next.shape[-2]) > pre_loop_towers:
                b_latched = _pkg.apply_1pass_clock4_exit_polarity(b_next[..., pre_loop_towers:, :])
                b_next = torch.cat([b_next[..., :pre_loop_towers, :], b_latched], dim=-2)

        if visit_observer is not None:
            trace = _pkg.VisitStepTrace(
                visit_idx=visit_idx,
                layer_idx=layer_idx,
                pass_idx=pass_idx,
                cache_layer_idx=c_idx,
                cache_offset=c_offset,
                block_states_before=b_cur,
                block_states_after=b_next,
                messages=messages,
                position_ids=position_ids,
                mlp_in=visit_res.mlp_in if visit_res is not None else None,
                h_m_pre=visit_res.h_m_pre if visit_res is not None else None,
                attn_conv=visit_res.attn_conv if visit_res is not None else None,
                post_mlp=visit_res.post_mlp if visit_res is not None else None,
                q_in=visit_res.q_in if visit_res is not None else None,
                k_in=visit_res.k_in if visit_res is not None else None,
                v_in=visit_res.v_in if visit_res is not None else None,
                router_indices=visit_res.router_indices if visit_res is not None else None,
                router_weights=visit_res.router_weights if visit_res is not None else None,
                msg_gate_norms=visit_res.msg_gate_norms if visit_res is not None else None,
                aux=visit_res.aux if visit_res is not None else None,
            )
            visit_observer(visit_idx, resid_post, trace)

        return resid_post, b_next

    if (
        int(getattr(text_config, "loop_num_passes", topo.loop_passes)) == topo.loop_passes
        and int(getattr(text_config, "loop_layer_index_start", loop_start_idx)) == loop_start_idx
        and int(getattr(text_config, "loop_layer_index_end", loop_end_idx)) == loop_end_idx
        and int(getattr(text_config, "num_hidden_layers", topo.total_physical_layers)) == topo.total_physical_layers
    ):
        walk_cfg: Any = text_config
    else:
        walk_cfg = SimpleNamespace(
            loop_layer_index_start=loop_start_idx,
            loop_layer_index_end=loop_end_idx,
            num_hidden_layers=topo.total_physical_layers,
            loop_num_passes=topo.loop_passes,
        )

    hidden_states, block_states = _pkg.walk_48_visit_recurrence(
        text_model,
        walk_cfg,
        inputs_embeds,
        _step_visit,
    )
    if use_cache and cache is not None and topo.loop_passes == 1 and sync_unvisited_passes:
        _pkg.sync_unvisited_loop_pass_caches(cache, text_config)

    if (
        slice_final_to_keep
        and not capture_coda_norm_input
        and isinstance(logits_to_keep, int)
        and logits_to_keep > 0
    ):
        coda_norm_input = text_model.final_input(
            block_states[:, -logits_to_keep:, :, :],
            hidden_states[:, -logits_to_keep:, :],
        )[0]
        last_hidden_state = text_model.norm(coda_norm_input).to(inputs_embeds.dtype)
        sliced_for_logits = last_hidden_state
    else:
        coda_norm_input = text_model.final_input(block_states, hidden_states)[0]
        last_hidden_state = text_model.norm(coda_norm_input).to(inputs_embeds.dtype)
        if isinstance(logits_to_keep, int):
            sliced_for_logits = last_hidden_state[:, -logits_to_keep:, :] if logits_to_keep > 0 else last_hidden_state
        else:
            sliced_for_logits = last_hidden_state.index_select(1, logits_to_keep.to(last_hidden_state.device))

    want_logits = (backbone.lm_head is not None) if return_logits is None else bool(return_logits)
    logits = backbone.project_logits(sliced_for_logits, unembed_overlay_fn=unembed_overlay_fn) if want_logits else None

    return _pkg.LoopPassOutput(
        last_hidden_state=last_hidden_state,
        logits=logits,
        cache=cache,
        coda_block4_norm_input=coda_norm_input if capture_coda_norm_input else None,
    )
