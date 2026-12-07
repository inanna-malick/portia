"""Visit replay, attribution and safetensors capture."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .. import visit48_capture as _pkg
from .measurements import _req_cpu
from .coda import _coda_topk_by_visit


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

    from ..kv_snapshots import (
        coalesce_bank_token_pairs,
        create_inkling_loop_cache,
        enforce_no_record_past,
        move_cache_to_device,
    )

    out_path = _pkg.Path(output_safetensors_path)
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
                work_cache = _pkg.copy.deepcopy(slot.cache)
                move_cache_to_device(work_cache, engine.device)
            else:
                work_cache = _pkg._clone_cache_for_indices(slot.cache, ())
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

    backbone = _pkg.unwrap_inkling_text_backbone(active_sb.effective_model(engine.model))
    tm = backbone.text_model
    cfg = backbone.text_config
    dev = engine.device
    dtype = next(tm.parameters()).dtype
    loop_start = int(cfg.loop_layer_index_start)
    loop_end = int(cfg.loop_layer_index_end)
    n_layers = int(cfg.num_hidden_layers)
    pre_capture_base_cache = work_cache
    l23_c_idx = _pkg.visit_to_cache_idx(total_steps - 1, topology)
    l23_base_cache = _pkg._clone_cache_for_indices(pre_capture_base_cache, (l23_c_idx,))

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
            inputs_embeds = _pkg.lookup_inkling_inputs_embeds(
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
                c_idx = _pkg.visit_to_cache_idx(v_step, topology)
                c_offset = c_idx - layer_idx
                attn_type = lyr.attention_type
                recorded = [False]
                beta23: torch.Tensor | None = None
                if msg_src is not None:
                    prev_b_src, prev_h_src, loop_li_src = msg_src
                    with torch.no_grad():
                        beta23 = _pkg._compute_message_beta23(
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
                    local_cache = _pkg._clone_cache_for_indices(pre_capture_base_cache, (c_idx,))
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

                    v_ctx = _pkg.VisitCallContext(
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
                    v_res = _pkg.execute_visit_subblocks(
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
                        alpha_5 = _pkg._compute_block_attn_alpha_5tower(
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

            hidden, b_states = _pkg.walk_48_visit_recurrence(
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
            for start in range(0, total_toks, _pkg.CODA_LOGIT_CHUNK_TOKENS):
                end = min(total_toks, start + _pkg.CODA_LOGIT_CHUNK_TOKENS)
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
        lm_w_native = backbone.lm_head.weight.detach()
        softcap_val = float(cfg.final_logit_softcapping)
        vocab_out = min(int(lm_w_native.shape[0]), int(getattr(cfg, "unpadded_vocab_size", lm_w_native.shape[0])))
        k_coda = max(1, min(int(top_k_coda_logits) if top_k_coda_logits > 0 else 16, vocab_out))
        lm_w_vocab_dev = lm_w_native[:vocab_out]

        coda_top_logits, coda_top_ids = _coda_topk_by_visit(
            engine, backbone, active_sb, selected_steps=selected_steps, span_slices=span_slices,
            has_any_sidecar=has_any_sidecar, pre_capture_base_cache=pre_capture_base_cache,
            per_step_hidden=per_step_hidden, per_step_b_next_cpu=per_step_b_next_cpu,
            lm_w_vocab_dev=lm_w_vocab_dev, k_coda=k_coda, softcap_val=softcap_val, dtype=dtype,
        )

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
        k_out = min(_pkg.TOP_OUTLIER_COORDS, d_hidden)
        coord_rms = torch.sqrt(hidden_all.pow(2).mean(dim=(0, 1)) + 1e-12)
        outlier_rms_topk_coords = torch.topk(coord_rms, k=k_out, dim=-1).indices.to(torch.int32)
        outlier_rms_topk_traj = hidden_all[:, :, outlier_rms_topk_coords.long()].to(torch.float32)

        # Exact `final_input` RMSNorm + `sech^2(z / 30)` softcap Jacobian on `dla_*_48`:
        pos_cpu = pos_ids_target.detach().cpu()
        neg_cpu = neg_ids_target.detach().cpu()
        dla_tids = sorted({int(x) for x in pos_cpu.tolist()} | {int(x) for x in neg_cpu.tolist()})
        dla_lut = {tid: idx for idx, tid in enumerate(dla_tids)}
        dla_rows_f32 = _pkg._slice_patched_lm_head_rows_cpu(
            lm_w_native, active_sb, dla_tids, out_dtype=torch.float32
        )
        pos_local = torch.tensor([dla_lut[int(x)] for x in pos_cpu.tolist()], dtype=torch.long)
        neg_local = torch.tensor([dla_lut[int(x)] for x in neg_cpu.tolist()], dtype=torch.long)
        if softcap_val > 0.0:
            sech2_pos = (1.0 - torch.tanh(z_pos_raw_cpu / softcap_val).square()).unsqueeze(-1)
            sech2_neg = (1.0 - torch.tanh(z_neg_raw_cpu / softcap_val).square()).unsqueeze(-1)
        else:
            sech2_pos = torch.ones((total_toks, 1), dtype=torch.float32)
            sech2_neg = torch.ones((total_toks, 1), dtype=torch.float32)
        v_weighted = (sech2_pos * dla_rows_f32[pos_local] - sech2_neg * dla_rows_f32[neg_local]) * norm_w_cpu.unsqueeze(0)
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
        l23_clause_attn = _pkg._compute_l23_clause_attn_with_sink(
            l23_layer.self_attn,
            l23_q_in_cpu,
            l23_k_in_cpu,
            l23_v_in_cpu,
            l23_pos_cpu,
            l23_base_cache,
            l23_c_idx,
            len(all_token_ids),
        )
        unforced_token_mask, first_unforced_locus = _pkg._compute_unforced_token_mask(
            engine, norm_spans, all_token_ids, payload_grammar
        )
        captured_lm_pair = _pkg._extract_visit48_captured_lm_head_rows(
            all_token_ids,
            selected_steps,
            coda_top_ids,
            lm_w_native,
            vocab_out,
            unforced_token_mask,
            first_unforced_locus,
            active_sb=active_sb,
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
    if captured_lm_pair is not None:
        tensors_to_save["d1_captured_lm_head_token_ids"] = captured_lm_pair[0]
        tensors_to_save["d1_captured_lm_head_rows"] = captured_lm_pair[1]
    if active_sb is engine.sidecar_bank:
        provenance = engine.runtime_provenance
        cartridge_path = provenance.get("cartridge_path")
        cartridge_digest = provenance.get("cartridge_sha256")
    elif active_sb is engine._stock_sidecar_bank:
        cartridge_path = cartridge_digest = None
    else:
        cartridge_digest = next((key for key, bank in engine._overlay_banks_by_sha.items() if bank is active_sb), None)
        if not cartridge_digest:
            raise ValueError("cannot identify the manifest of the active capture overlay")
        cartridge_path = str(engine.blob_store.require_path(cartridge_digest))
    if active_sb.is_mounted and not cartridge_digest:
        raise ValueError("missing manifest digest for the mounted capture overlay")
    prefix_ids = list(slot.session_token_ids) if spans and slot is not None else []
    metadata = {
        "cartridge_path": cartridge_path or ("none" if not cartridge_digest else ""),
        "cartridge_sha256": cartridge_digest or "none",
        "prefix_token_ids_sha256": _pkg.hashlib.sha256(_pkg.json.dumps(prefix_ids, separators=(",", ":")).encode()).hexdigest(),
        "schema_version": _pkg.PORTIA_INKLING_VISIT48_SCHEMA_V1,
        "coda_lens_mode": "block4_layers18_23_final_input",
        "model_id": str(
            engine.runtime_provenance.get("resolved_model_family")
            or engine.runtime_provenance.get("requested_model")
            or "thinkingmachines/Inkling-2-Mini"
        ),
        "token_ids_json": _pkg.json.dumps(all_token_ids),
        "token_pieces_json": _pkg.json.dumps(token_pieces),
        "visit_steps_json": _pkg.json.dumps(selected_steps),
        "first_unforced_locus": str(first_unforced_locus),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors_to_save, str(out_path), metadata=metadata)
    sha256_hex = _pkg.hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {
        "output_safetensors_path": str(out_path),
        "schema_version": _pkg.PORTIA_INKLING_VISIT48_SCHEMA_V1,
        "coda_lens_mode": "block4_layers18_23_final_input",
        "num_tokens": len(all_token_ids),
        "num_visit_steps": len(selected_steps),
        "first_unforced_locus": first_unforced_locus,
        "sha256": sha256_hex,
    }
