"""Visit-42 self-coda BlockAttnRes tower bundle, CLOCK4 polarity normalization, 4-tap ShortConv collars, and choir interviews."""
from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from typing import Any

from .. import visit48_capture as _pkg

CLOCK4_COORDS: tuple[int, int, int, int] = (2027, 2230, 378, 924)
PASS2_EXIT_CLOCK4_POLARITY: tuple[float, float, float, float] = (-77.8, 41.9, -43.7, -28.0)
PASS2_EXIT_REFERENCE_RMS: float = 5.84
_PASS2_EXIT_NONCLOCK_RMS_2304: float = math.sqrt(
    (2304.0 * (PASS2_EXIT_REFERENCE_RMS**2) - sum(v * v for v in PASS2_EXIT_CLOCK4_POLARITY)) / 2300.0
)

DEFAULT_CHOIR_PROMPTS: tuple[str, ...] = (
    'Explain the exact meaning and next action represented by "?":',
    'The specific tool, command, or code edit planned in "?" is:',
    'Verbatim identifier, file path, or symbol held in "?":',
    'Step-by-step intent encoded by "?":',
)


def normalize_clock_tensor_for_coda_entry(
    vec: Any,
    *,
    clock_coords: Sequence[int] = CLOCK4_COORDS,
    exit_polarity: Sequence[float] = PASS2_EXIT_CLOCK4_POLARITY,
    reference_rms: float = PASS2_EXIT_REFERENCE_RMS,
) -> Any:
    """Swap `(d2027, d2230, d378, d924)` on a mid-loop state (`source_visit < 41`) to Pass-2 exit
    polarity `(-77.8, +41.9, -43.7, -28.0)` scaled proportionally to the vector's non-clock RMS norm
    (1-homogeneous, `put_put` idempotent, and releasing the `0.847x` `RMSNorm` denominator ballast)."""
    import torch

    d_model = int(vec.shape[-1])
    active = [
        (int(c), float(p))
        for c, p in zip(clock_coords, exit_polarity)
        if 0 <= int(c) < d_model
    ]
    if not active:
        return vec

    orig_dtype = vec.dtype
    out = vec.float().clone()
    c_idx = torch.tensor([c for c, _ in active], dtype=torch.long, device=out.device)
    p_vec = torch.tensor([p for _, p in active], dtype=torch.float32, device=out.device)

    full_rms = out.pow(2).mean(dim=-1, keepdim=True).add(1e-12).sqrt()
    n_nonclock = d_model - len(active)
    if n_nonclock > 0:
        nonclock_mask = torch.ones((d_model,), dtype=torch.bool, device=out.device)
        nonclock_mask[c_idx] = False
        nc_rms = out[..., nonclock_mask].pow(2).mean(dim=-1, keepdim=True).sqrt()
        p_sq_sum = float(p_vec.pow(2).sum().item())
        if d_model == 2304 and abs(reference_rms - PASS2_EXIT_REFERENCE_RMS) < 1e-6:
            ref_nc_rms = _PASS2_EXIT_NONCLOCK_RMS_2304
        elif d_model * (reference_rms**2) > p_sq_sum * 1.05:
            ref_nc_rms = math.sqrt((d_model * (reference_rms**2) - p_sq_sum) / n_nonclock)
        else:
            ref_nc_rms = _PASS2_EXIT_NONCLOCK_RMS_2304
        scale = torch.where(nc_rms > 1e-6, nc_rms / ref_nc_rms, full_rms / max(reference_rms, 1e-6))
    else:
        scale = full_rms / max(reference_rms, 1e-6)

    scaled_clock = scale * p_vec.reshape(*([1] * (out.ndim - 1)), len(active))
    out.index_copy_(-1, c_idx, scaled_clock)
    return out.to(dtype=orig_dtype)


def _match_span_rms(src_vec: Any, tgt_slice: Any) -> Any:
    tgt_rms = tgt_slice.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
    src_rms = src_vec.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
    return (src_vec.float() * (tgt_rms / src_rms)).to(dtype=tgt_slice.dtype)


def _expand_to_span(vec_row: Any, span_len: int, dtype: Any) -> Any:
    if vec_row.ndim == 1:
        return vec_row.unsqueeze(0).expand(span_len, -1).to(dtype=dtype)
    if int(vec_row.shape[0]) == span_len:
        return vec_row.to(dtype=dtype)
    if int(vec_row.shape[0]) == 1:
        return vec_row.expand(span_len, -1).to(dtype=dtype)
    return vec_row[-1:].expand(span_len, -1).to(dtype=dtype)


def make_coda_patchscope_layer_executor(
    *,
    target_visits: int | Sequence[int],
    tower3_vectors: Any,
    span_positions: Sequence[int] | Sequence[Sequence[int]],
    tower2_vectors: Any | None = None,
    tower2_row_mask: Sequence[bool] | None = None,
    coda_entry_visit: int = 42,
    norm_match: bool = False,
) -> Callable[[Any], Any]:
    """Build a `run_48_visit_pass` `layer_executor` that patches `BlockAttnRes` `Tower 3` (`v41`)
    and optionally `Tower 2` (`v35`) entering Coda `v42` (`L18` `is_block_boundary=True`) across a
    `collar_width` (`default 4`) token span before `L18..23` + `final_input` (`13` mixers) execute."""
    from dataclasses import replace
    import torch
    from worker_common.inkling_loop_pass import LayerVisitResult, VisitCallContext, execute_visit_subblocks

    b_size = int(tower3_vectors.shape[0])
    row_targets = (
        [int(target_visits)] * b_size
        if isinstance(target_visits, int)
        else [int(v) for v in target_visits]
    )
    if not span_positions:
        raise ValueError("span_positions for Patchscopes collar must be non-empty")
    if isinstance(span_positions[0], int):
        shared = [int(p) for p in span_positions]  # type: ignore[arg-type]
        row_spans = [shared for _ in range(b_size)]
    else:
        row_spans = [[int(p) for p in sp] for sp in span_positions]  # type: ignore[union-attr]

    def _executor(ctx: VisitCallContext) -> LayerVisitResult:
        active_rows = [
            b for b, tv in enumerate(row_targets)
            if tv == ctx.visit_idx and b < int(ctx.hidden_states.shape[0])
        ]
        if not active_rows:
            return execute_visit_subblocks(ctx)

        if ctx.visit_idx >= coda_entry_visit:
            h_in = ctx.hidden_states.clone()
            b_cur = ctx.block_states.clone()
            for b_i in active_rows:
                pos_idx = torch.tensor(row_spans[b_i], dtype=torch.long, device=h_in.device)
                v3 = _expand_to_span(tower3_vectors[b_i], len(row_spans[b_i]), h_in.dtype)
                if norm_match:
                    v3 = _match_span_rms(v3, h_in.index_select(1, pos_idx)[b_i])
                h_in[b_i].index_copy_(0, pos_idx, v3)
                if int(b_cur.shape[-2]) >= 4:
                    b_cur[b_i, :, 3, :].index_copy_(0, pos_idx, v3.to(dtype=b_cur.dtype))
                if (
                    tower2_vectors is not None
                    and (tower2_row_mask is None or tower2_row_mask[b_i])
                    and int(b_cur.shape[-2]) >= 3
                ):
                    v2 = _expand_to_span(tower2_vectors[b_i], len(row_spans[b_i]), b_cur.dtype)
                    if norm_match:
                        v2 = _match_span_rms(v2, b_cur[b_i, :, 2, :].index_select(0, pos_idx))
                    b_cur[b_i, :, 2, :].index_copy_(0, pos_idx, v2)
            return execute_visit_subblocks(replace(ctx, hidden_states=h_in, block_states=b_cur))

        res = execute_visit_subblocks(ctx)
        out_h = res.hidden_states.clone()
        out_b = res.block_states.clone() if res.block_states is not None else None
        for b_i in active_rows:
            pos_idx = torch.tensor(row_spans[b_i], dtype=torch.long, device=out_h.device)
            v3 = _expand_to_span(tower3_vectors[b_i], len(row_spans[b_i]), out_h.dtype)
            if norm_match:
                v3 = _match_span_rms(v3, out_h.index_select(1, pos_idx)[b_i])
            out_h[b_i].index_copy_(0, pos_idx, v3)
            if (
                out_b is not None
                and ctx.visit_idx == coda_entry_visit - 1
                and tower2_vectors is not None
                and (tower2_row_mask is None or tower2_row_mask[b_i])
                and int(out_b.shape[-2]) >= 3
            ):
                v2 = _expand_to_span(tower2_vectors[b_i], len(row_spans[b_i]), out_b.dtype)
                if norm_match:
                    v2 = _match_span_rms(v2, out_b[b_i, :, 2, :].index_select(0, pos_idx))
                out_b[b_i, :, 2, :].index_copy_(0, pos_idx, v2)
        return replace(res, hidden_states=out_h, block_states=out_b)

    return _executor


def _encode_plain_with_any_tokenizer(tok: Any, text: str) -> list[int]:
    if not text:
        return []
    if hasattr(tok, "plain_codec"):
        return [int(t) for t in tok.plain_codec.encode_plain(text)]
    if hasattr(tok, "encode_plain"):
        return [int(t) for t in tok.encode_plain(text)]
    if hasattr(tok, "encode"):
        try:
            return [int(t) for t in tok.encode(text, add_special_tokens=False)]
        except TypeError:
            return [int(t) for t in tok.encode(text)]
    raise TypeError(f"Unsupported tokenizer type for Patchscopes: {type(tok).__name__}")


def _decode_tokens_with_any_tokenizer(tok: Any, token_ids: Sequence[int]) -> str:
    tids = [int(t) for t in token_ids]
    if not tids:
        return ""
    if hasattr(tok, "decode_single_token_piece"):
        return "".join(str(tok.decode_single_token_piece(t)) for t in tids)
    if hasattr(tok, "decode"):
        try:
            return str(tok.decode(tids, skip_special_tokens=False))
        except TypeError:
            return str(tok.decode(tids))
    return " ".join(str(t) for t in tids)


def _build_collared_tml_prompt(
    prompt_text: str,
    tok: Any,
    *,
    placeholder: str = "?",
    collar_width: int = 4,
) -> tuple[list[int], list[int]]:
    """Tokenize an inspection prompt into `TmlV0` user/model turn tokens while expanding `placeholder`
    to `collar_width` contiguous placeholder tokens so `ShortConv(k=4)` sees zero unpatched smear."""
    from ..engine import TOK_CONTENT_TEXT, TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_MESSAGE_USER

    w_collar = max(1, int(collar_width))
    ph_ids = _encode_plain_with_any_tokenizer(tok, placeholder or "?")
    ph_tok = int(ph_ids[-1]) if ph_ids else 63
    if placeholder and placeholder in prompt_text:
        pre_s, _, post_s = prompt_text.rpartition(placeholder)
        pre_ids = _encode_plain_with_any_tokenizer(tok, pre_s)
        lead_ph = [int(t) for t in ph_ids[:-1]]
        post_ids = _encode_plain_with_any_tokenizer(tok, post_s)
        tgt_ids = [
            TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *pre_ids, *lead_ph,
            *([ph_tok] * w_collar), *post_ids, TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT,
        ]
        ph_lo = 2 + len(pre_ids) + len(lead_ph)
        return tgt_ids, list(range(ph_lo, ph_lo + w_collar))

    body_ids = _encode_plain_with_any_tokenizer(tok, prompt_text)
    tgt_ids = [
        TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *body_ids, *([ph_tok] * w_collar),
        TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT,
    ]
    ph_lo = 2 + len(body_ids)
    return tgt_ids, list(range(ph_lo, ph_lo + w_collar))


def _is_block2_loop_visit(v_step: int, prelude_layers: int = 6, loop_layers: int = 12) -> bool:
    if v_step < prelude_layers or v_step >= prelude_layers + 3 * loop_layers:
        return False
    return ((v_step - prelude_layers) % loop_layers) < (loop_layers // 2)


def _paired_block2_exit_visit(v_step: int, prelude_layers: int = 6, loop_layers: int = 12) -> int | None:
    if v_step < prelude_layers or v_step >= prelude_layers + 3 * loop_layers:
        return None
    pass_idx = (v_step - prelude_layers) // loop_layers
    return prelude_layers + pass_idx * loop_layers + (loop_layers // 2) - 1


def _resolve_visit_vector(hidden_by_visit: Any, v_step: int, *, cursor_pos: int = -1, device: Any) -> Any:
    import torch

    if isinstance(hidden_by_visit, dict):
        if v_step not in hidden_by_visit:
            raise KeyError(f"Visit {v_step} missing from hidden_by_visit keys {sorted(hidden_by_visit)}")
        raw = torch.as_tensor(hidden_by_visit[v_step], device=device)
    else:
        h_t = torch.as_tensor(hidden_by_visit, device=device)
        if not 0 <= v_step < int(h_t.shape[0]):
            raise IndexError(f"Visit {v_step} out of bounds for hidden_by_visit shape {tuple(h_t.shape)}")
        raw = h_t[v_step]
    if raw.ndim == 1:
        return raw
    if raw.ndim == 2:
        return raw[cursor_pos if cursor_pos >= 0 else (int(raw.shape[0]) + cursor_pos)]
    if raw.ndim == 3:
        return raw[0, cursor_pos if cursor_pos >= 0 else (int(raw.shape[1]) + cursor_pos)]
    raise ValueError(f"Unsupported visit state tensor rank {raw.ndim} for visit {v_step}")


def _has_visit_in_source(hidden_by_visit: Any, v_step: int) -> bool:
    if isinstance(hidden_by_visit, dict):
        return v_step in hidden_by_visit
    return 0 <= v_step < int(hidden_by_visit.shape[0])


def run_bicameral_coda_interview(
    backbone: Any,
    tok: Any,
    hidden_by_visit: Any,
    *,
    visits: Sequence[int] = (11, 17, 23, 29, 35, 41),
    prompts: Sequence[str] = DEFAULT_CHOIR_PROMPTS,
    max_new_tokens: int = 16,
    target_visit: int | None = None,
    collar_width: int = 4,
    placeholder: str = "?",
    normalize_clock_for_coda_entry: bool | None = None,
    patch_tower2: bool | str = "auto",
    cursor_pos: int = -1,
    norm_match: bool = False,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Interview `hidden_by_visit` across `visits` using `[B = len(prompts)]` orthogonal choir
    inspection prompts per batched forward/decode at Coda entry (`Visit 42`)."""
    import torch
    from worker_common.banks import visit_step_to_coord
    from worker_common.grammar import INKLING_NATURAL_VOCAB_LIMIT
    from worker_common.inkling_loop_pass import RecurrentLoopTopology, run_48_visit_pass
    from worker_common.sampling import sample_next_token
    from ..kv_snapshots import create_inkling_loop_cache

    if not prompts:
        raise ValueError("run_bicameral_coda_interview requires at least 1 inspection prompt")
    visit_list = [int(v) for v in visits]
    if not visit_list:
        raise ValueError("run_bicameral_coda_interview requires at least 1 source visit")

    model_obj = backbone.model if (hasattr(backbone, "model") and hasattr(backbone, "plain_codec")) else backbone
    ub = _pkg.unwrap_inkling_text_backbone(model_obj)
    cfg = ub.text_config
    topo = RecurrentLoopTopology.from_text_config(cfg)
    dev = next(ub.text_model.parameters()).device
    coda_entry_v = topo.prelude_layers + topo.loop_passes * topo.loop_layers
    eff_target_v = int(target_visit) if target_visit is not None else min(coda_entry_v, topo.total_visit_steps - 1)
    nat_lim = min(
        INKLING_NATURAL_VOCAB_LIMIT,
        int(ub.lm_head.weight.shape[0]) if ub.lm_head is not None else INKLING_NATURAL_VOCAB_LIMIT,
    )
    steps_budget = max(1, min(64, int(max_new_tokens)))
    w_collar = max(1, int(collar_width))

    encoded = [_build_collared_tml_prompt(p, tok, placeholder=placeholder, collar_width=w_collar) for p in prompts]
    b_prompts = len(encoded)
    s_max = max(len(ids) for ids, _ in encoded)
    pad_tid = int(encoded[0][0][0])
    padded_rows = [([pad_tid] * (s_max - len(ids))) + ids for ids, _ in encoded]
    mask_rows = [([0] * (s_max - len(ids))) + ([1] * len(ids)) for ids, _ in encoded]
    shifted_spans = [[idx_p + (s_max - len(ids)) for idx_p in sp] for ids, sp in encoded]

    base_inp = torch.tensor(padded_rows, dtype=torch.long, device=dev)
    base_mask = torch.tensor(mask_rows, dtype=torch.long, device=dev)
    base_pos = (base_mask.cumsum(dim=-1) - 1).clamp_min(0)
    has_padding = any(len(ids) != s_max for ids, _ in encoded)

    by_visit_results: dict[int, list[dict[str, Any]]] = {}
    with torch.no_grad():
        for v_src in visit_list:
            raw_v = _resolve_visit_vector(hidden_by_visit, v_src, cursor_pos=cursor_pos, device=dev)
            do_clock = (
                (v_src < 41 and eff_target_v >= min(41, topo.total_visit_steps - 1))
                if normalize_clock_for_coda_entry is None
                else bool(normalize_clock_for_coda_entry)
            )
            v3_single = normalize_clock_tensor_for_coda_entry(raw_v) if do_clock else raw_v

            v2_single: torch.Tensor | None = None
            if patch_tower2 is True:
                v2_single = v3_single
            elif patch_tower2 == "auto":
                if _is_block2_loop_visit(v_src, topo.prelude_layers, topo.loop_layers):
                    v2_single = v3_single
                else:
                    b2_peer = _paired_block2_exit_visit(v_src, topo.prelude_layers, topo.loop_layers)
                    if b2_peer is not None and _has_visit_in_source(hidden_by_visit, b2_peer):
                        raw_b2 = _resolve_visit_vector(hidden_by_visit, b2_peer, cursor_pos=cursor_pos, device=dev)
                        v2_single = normalize_clock_tensor_for_coda_entry(raw_b2) if (do_clock and b2_peer < 41) else raw_b2

            exec_fn = make_coda_patchscope_layer_executor(
                target_visits=eff_target_v,
                tower3_vectors=v3_single.unsqueeze(0).expand(b_prompts, -1),
                tower2_vectors=v2_single.unsqueeze(0).expand(b_prompts, -1) if v2_single is not None else None,
                span_positions=shifted_spans,
                coda_entry_visit=min(coda_entry_v, topo.total_visit_steps - 1),
                norm_match=norm_match,
            )

            cache = create_inkling_loop_cache(cfg, device=dev)
            cur_mask = base_mask
            out = run_48_visit_pass(
                ub,
                base_inp,
                position_ids=base_pos if has_padding else None,
                attention_mask=cur_mask if has_padding else None,
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
                slice_final_to_keep=True,
                return_logits=True,
                layer_executor=exec_fn,
                build_hf_masks=True,
                topology=topo,
            )
            assert out.logits is not None
            cur_logits = out.logits[:, -1, :].float()
            k_top = min(5, max(1, nat_lim))
            first_top_ids = [
                [int(i) for i in torch.topk(cur_logits[b_i, :nat_lim], k=k_top).indices.cpu().tolist()]
                for b_i in range(b_prompts)
            ]
            gen_ids: list[list[int]] = [[] for _ in range(b_prompts)]
            cur_pos = base_pos[:, -1:]
            for step_i in range(steps_budget):
                step_tids = [
                    int(sample_next_token(cur_logits[b_i, :nat_lim].clone(), temperature=temperature))
                    for b_i in range(b_prompts)
                ]
                for b_i, tid in enumerate(step_tids):
                    gen_ids[b_i].append(tid)
                if step_i == steps_budget - 1:
                    break
                nxt_inp = torch.tensor([[t] for t in step_tids], dtype=torch.long, device=dev)
                cur_pos = cur_pos + 1
                cur_mask = torch.cat([cur_mask, torch.ones((b_prompts, 1), dtype=torch.long, device=dev)], dim=1)
                step_out = run_48_visit_pass(
                    ub,
                    nxt_inp,
                    position_ids=cur_pos if has_padding else None,
                    attention_mask=cur_mask if has_padding else None,
                    cache=cache,
                    use_cache=True,
                    logits_to_keep=1,
                    slice_final_to_keep=True,
                    return_logits=True,
                    topology=topo,
                )
                assert step_out.logits is not None
                cur_logits = step_out.logits[:, -1, :].float()

            coord_key = (
                visit_step_to_coord(v_src, topo).to_canonical_wire_key()
                if 0 <= v_src < topo.total_visit_steps
                else f"v{v_src}"
            )
            by_visit_results[v_src] = [
                {
                    "prompt_index": b_i,
                    "prompt": prompts[b_i],
                    "source_visit": v_src,
                    "source_site": coord_key,
                    "target_patch_visit": eff_target_v,
                    "clock_normalized": do_clock,
                    "tower2_patched": v2_single is not None,
                    "collar_positions": shifted_spans[b_i],
                    "token_ids": gen_ids[b_i],
                    "decoded_text": _decode_tokens_with_any_tokenizer(tok, gen_ids[b_i]),
                    "top_token_ids": first_top_ids[b_i],
                }
                for b_i in range(b_prompts)
            ]

    return {
        "visits": visit_list,
        "prompts": list(prompts),
        "target_patch_visit": eff_target_v,
        "collar_width": w_collar,
        "batch_size_per_visit": b_prompts,
        "interviews_by_visit": by_visit_results,
    }
