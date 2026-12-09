"""Token forwarding, prefill, sampling and turn dispatch."""
from __future__ import annotations

from .. import engine as _pkg

from typing import Any

from ..batching.gpu_deflator import GpuVisit41DeflationStepper
from ..sidecar_banks import VisitStepSidecarBank
from .edit_hinge import maybe_forward_edit_hinge_tokens
from .wire import ParsedExoIsaBranchSpec, ParsedPlanGearShiftSpec, _InklingKvSlotState
from worker_common.banks import LoopSiteKey
from worker_common.inkling_loop_pass import LayerVisitResult, VisitCallContext


class _TurnDecode:
    def _raw_token_bytes(self, tid: int) -> bytes:
        idx = int(tid)
        if idx in _pkg._SPECIAL_TOKEN_STRINGS:
            return _pkg._SPECIAL_TOKEN_STRINGS[idx].encode("utf-8")
        tok = self.tokenizer
        if isinstance(raw_map := getattr(tok, "_map", None), dict) and idx in raw_map:
            m = raw_map[idx]
            return bytes(m) if isinstance(m, (bytes, bytearray)) else str(m).encode("utf-8")
        if (
            isinstance(raw_tokens := getattr(tok, "tokens", None), (list, tuple))
            and 0 <= idx < len(raw_tokens)
            and isinstance(raw_tokens[idx], (bytes, bytearray))
        ):
            return bytes(raw_tokens[idx])
        if self.ll_tokenizer is not None and hasattr(self.ll_tokenizer, "decode_bytes"):
            return bytes(self.ll_tokenizer.decode_bytes([idx]))
        if hasattr(tok, "convert_ids_to_tokens") and (p := tok.convert_ids_to_tokens(idx)):
            if isinstance(p, (bytes, bytearray)):
                return bytes(p)
            if isinstance(p, str) and all(ch in _pkg._GPT2_UNICODE_TO_BYTE for ch in p):
                return bytes(_pkg._GPT2_UNICODE_TO_BYTE[ch] for ch in p)
        try:
            return str(tok.decode([idx], skip_special_tokens=False, clean_up_tokenization_spaces=False)).encode("utf-8")
        except TypeError:
            return str(tok.decode([idx], skip_special_tokens=False)).encode("utf-8")

    def decode_single_token_piece(self, tid: int) -> str:
        if int(tid) in _pkg._SPECIAL_TOKEN_STRINGS:
            return _pkg._SPECIAL_TOKEN_STRINGS[int(tid)]
        return self._raw_token_bytes(int(tid)).decode("utf-8", errors="replace")

    def top_competitor_token_ids(
        self,
        k: int = 2,
        *,
        slot: _InklingKvSlotState | None = None,
        slot_id: str | None = None,
    ) -> list[int]:
        _, eff_slot = self._resolve_slot_and_id(slot, slot_id)
        if eff_slot.last_logits is None or int(k) <= 0:
            return []
        limit = min(int(eff_slot.last_logits.shape[-1]), self.unpadded_vocab_size)
        k_eff = min(int(k), limit)
        if k_eff <= 0:
            return []
        vec = eff_slot.last_logits[:limit].detach().float()
        return [int(t) for t in self.torch.topk(vec, k_eff).indices.cpu().tolist()]

    def _record_forwarded_tokens(self, slot: _InklingKvSlotState, resolved_bank: str, ids: list[int]) -> None:
        slot.session_token_ids.extend(ids)
        slot.session_token_banks.extend([resolved_bank] * len(ids))
        if resolved_bank.startswith("ExoRole:"):
            slot.role_bank = resolved_bank

    def _effective_prefill_chunk_tokens(self, slot: _InklingKvSlotState) -> int:
        chunk_sz = max(1, int(getattr(self, "prefill_chunk_tokens", _pkg.PREFILL_CHUNK_TOKENS)))
        past_seen = int(slot.cache.get_seq_length()) if slot.cache is not None else 0
        if past_seen >= 8192:
            return min(chunk_sz, 64)
        if past_seen >= 2048:
            return min(chunk_sz, 128)
        return chunk_sz

    def _forward_tokens(
        self,
        bank: Any,
        ids: list[int],
        *,
        slot: _InklingKvSlotState | None = None,
        slot_id: str | None = None,
        sidecar_bank: VisitStepSidecarBank | None = None,
        record_tokens: bool = True,
        capture_sites: list[LoopSiteKey] | None = None,
        capture_layers: list[int] | None = None,
        capture_residual: bool = False,
        active_thinking: bool = False,
        deflator: GpuVisit41DeflationStepper | None = None,
        deflator_last_token_only: bool = False,
        observe_passive_v41: bool = False,
        clause_token_spans: list[tuple[int, int]] | None = None,
        clause_mass_acc: list[float] | Any | None = None,
        anchor_site_steps: list[int] | None = None,
        anchor_out: dict[str, Any] | None = None,
        _bypass_edit_hinge: bool = False,
        _logical_record_bank: str | None = None,
    ) -> tuple[dict[str, dict[str, list[float]]], dict[str, dict[str, list[float]]]]:
        if not ids:
            return {}, {}
        eff_slot_id, slot = self._resolve_slot_and_id(slot, slot_id)
        try:
            self._check_slot_cancelled(eff_slot_id)

            eff_sb = (
                sidecar_bank
                if sidecar_bank is not None
                else self._effective_sidecar_bank_for_slot(slot)
            )
            resolved_bank = eff_sb.resolve_bank_key(bank)
            if not _bypass_edit_hinge:
                hinge_out = maybe_forward_edit_hinge_tokens(
                    self, slot, eff_slot_id, eff_sb, resolved_bank, ids,
                    tok_invoke_tool_json=_pkg.TOK_INVOKE_TOOL_JSON, record_tokens=record_tokens,
                    capture_sites=capture_sites, capture_layers=capture_layers, capture_residual=capture_residual,
                    active_thinking=active_thinking, deflator=deflator, deflator_last_token_only=deflator_last_token_only,
                    observe_passive_v41=observe_passive_v41, clause_token_spans=clause_token_spans,
                    clause_mass_acc=clause_mass_acc, anchor_site_steps=anchor_site_steps, anchor_out=anchor_out,
                )
                if hinge_out is not None:
                    return hinge_out
            eff_chunk_sz = self._effective_prefill_chunk_tokens(slot)
            if len(ids) > eff_chunk_sz and deflator is None:
                last_cs: dict[str, dict[str, list[float]]] = {}
                last_cl: dict[str, dict[str, list[float]]] = {}
                off = 0
                while off < len(ids):
                    step_sz = self._effective_prefill_chunk_tokens(slot)
                    sub_ids = ids[off : off + step_sz]
                    off += len(sub_ids)
                    is_last_chunk = off >= len(ids)
                    cs, cl = self._forward_tokens(
                        resolved_bank,
                        sub_ids,
                        slot=slot,
                        slot_id=eff_slot_id,
                        sidecar_bank=eff_sb,
                        record_tokens=record_tokens,
                        capture_sites=capture_sites if is_last_chunk else None,
                        capture_layers=capture_layers if is_last_chunk else None,
                        capture_residual=capture_residual,
                        active_thinking=active_thinking,
                        deflator=None,
                        deflator_last_token_only=deflator_last_token_only,
                        observe_passive_v41=observe_passive_v41 if is_last_chunk else False,
                        clause_token_spans=clause_token_spans,
                        clause_mass_acc=clause_mass_acc,
                        anchor_site_steps=anchor_site_steps if is_last_chunk else None,
                        anchor_out=anchor_out if is_last_chunk else None,
                        _bypass_edit_hinge=_bypass_edit_hinge,
                        _logical_record_bank=_logical_record_bank,
                    )
                    if is_last_chunk:
                        last_cs, last_cl = cs, cl
                    else:
                        if self._inter_chunk_yield_hook is not None:
                            self._inter_chunk_yield_hook(eff_slot_id)
                        self._check_slot_cancelled(eff_slot_id)
                return last_cs, last_cl

            if slot.cache is None:
                slot.cache = _pkg.create_inkling_loop_cache(self.text_config, device=self.device)
            else:
                _pkg.upgrade_inkling_cache_inplace(slot.cache, self.text_config, device=self.device)
            _pkg.enforce_no_record_past(slot.cache)

            self.active_bank = resolved_bank

            site_targets: dict[int, str] = {}
            if capture_sites:
                for coord in capture_sites:
                    site_targets[_pkg.coord_to_visit_step(coord, self.topology)] = coord.to_canonical_wire_key()
            layer_targets: dict[int, str] = {}
            if capture_layers:
                for lid in capture_layers:
                    if 0 <= int(lid) < self.topology.total_physical_layers:
                        v_s = _pkg.coord_to_visit_step(_pkg.LoopSiteKey(layer=int(lid), visit=0), self.topology)
                        layer_targets[v_s] = str(int(lid))

            anc_pos_map: dict[int, int] | None = None
            anc_z_buf: Any = None
            anc_h_buf: Any = None
            anc_r_ids_buf: Any = None
            anc_r_w_buf: Any = None
            if anchor_site_steps and anchor_out is not None:
                n_anc_steps = len(anchor_site_steps)
                anc_pos_map = {int(s): i for i, s in enumerate(anchor_site_steps)}
                anc_z_buf = self.torch.empty(
                    (n_anc_steps, self.d_model), dtype=self.torch.bfloat16, device=self.device
                )
                anc_h_buf = self.torch.empty(
                    (n_anc_steps, self.d_model), dtype=self.torch.bfloat16, device=self.device
                )
                anc_r_ids_buf = self.torch.full(
                    (n_anc_steps, 8), 255, dtype=self.torch.int32, device=self.device
                )
                anc_r_w_buf = self.torch.zeros(
                    (n_anc_steps, 8), dtype=self.torch.float32, device=self.device
                )

            captured_sites_out: dict[str, dict[str, list[float]]] = {}
            captured_layers_out: dict[str, dict[str, list[float]]] = {}
            has_deflator = deflator is not None and active_thinking
            has_passive_v41 = deflator is not None and observe_passive_v41 and not has_deflator
            total_steps = self.topology.total_visit_steps
            s_len = len(ids)
            past_seen = int(slot.cache.get_seq_length())

            def _vec_last(t: Any) -> list[float]:
                return [float(x) for x in t[0, -1].detach().to("cpu", dtype=self.torch.float32).tolist()]

            with self.torch.no_grad():
                input_ids = (
                    self.torch.full((1, 1), int(ids[0]), dtype=self.torch.long, device=self.device)
                    if s_len == 1
                    else self.torch.tensor([ids], dtype=self.torch.long, device=self.device)
                )
                need_turn0_prompt_pin = (
                    past_seen == 0
                    and s_len >= 2
                    and getattr(slot, "visit41_prompt_rows_cpu", None) is None
                )

                def _capture_turn0_v41_rows(h_v41: Any) -> None:
                    flat = h_v41.detach().reshape(-1, self.d_model)
                    n_r = int(flat.shape[0])
                    if n_r >= 2:
                        step = max(1, n_r // 32)
                        slot.visit41_prompt_rows_cpu = (
                            flat[::step][:32].to(device="cpu", dtype=self.torch.float32).contiguous()
                        )

                if (
                    s_len > 1
                    and not eff_sb.has_active_sidecar(resolved_bank)
                    and not site_targets
                    and not layer_targets
                    and not has_deflator
                    and not has_passive_v41
                    and not clause_token_spans
                    and anc_pos_map is None
                ):
                    def _pin_hook(resid_post: Any, _v_idx: int) -> Any:
                        _capture_turn0_v41_rows(resid_post)
                        return resid_post

                    out = _pkg.run_48_visit_pass(
                        eff_sb.effective_model(self.model, bank=resolved_bank),
                        input_ids,
                        cache=slot.cache,
                        use_cache=True,
                        logits_to_keep=1,
                        slice_final_to_keep=True,
                        return_logits=True,
                        embed_overlay_fn=eff_sb.embed_overlay_fn,
                        unembed_overlay_fn=eff_sb.unembed_overlay_fn,
                        visit41_resid_post_hook=_pin_hook if need_turn0_prompt_pin else None,
                        topology=self.topology,
                    )
                    assert out.logits is not None
                    new_seq_len = int(slot.cache.get_seq_length())
                    if new_seq_len != past_seen + s_len:
                        raise RuntimeError(
                            f"Cache sequence length mismatch after _forward_tokens on slot {eff_slot_id!r}: "
                            f"expected {past_seen + s_len}, observed {new_seq_len}"
                        )
                    slot.last_logits = out.logits[0, -1, :].detach().float()
                    self._record_slot_overlay_forward(slot, eff_sb, prior_seq_len=past_seen)
                    if record_tokens:
                        self._record_forwarded_tokens(slot, _logical_record_bank or resolved_bank, ids)
                    return {}, {}

                pos_ids = (
                    self.torch.full((1, 1), past_seen, dtype=self.torch.long, device=self.device)
                    if s_len == 1
                    else (self.torch.arange(s_len, device=self.device, dtype=self.torch.long) + past_seen).unsqueeze(0)
                )

                def _attn_1tok(ctx: VisitCallContext, q_in: Any, k_in: Any, v_in: Any) -> Any:
                    return self.decode_kernels.forward_layer_attn_and_post_conv_1tok(
                        ctx.decoder_layer, q_in, k_in, v_in, ctx.position_ids, slot.cache, ctx.cache_layer_idx
                    )

                def _post_mlp_1tok(ctx: VisitCallContext, mlp_out: Any) -> Any:
                    return self.decode_kernels.forward_post_mlp_conv_1tok(
                        ctx.decoder_layer, mlp_out, slot.cache, ctx.cache_layer_idx
                    )

                def _sidecar_hook(v_step: int, _layer_idx: int, post_mlp: Any, z_pre: Any) -> Any:
                    return eff_sb.apply_visit_step(
                        resolved_bank, v_step, post_mlp, pre_mlp_input=z_pre
                    )

                def _execute_engine_visit(ctx: VisitCallContext) -> LayerVisitResult:
                    want_r = anc_pos_map is not None and ctx.visit_idx in anc_pos_map
                    v_res = _pkg.execute_visit_subblocks(
                        ctx,
                        attn_and_post_conv_fn=_attn_1tok if s_len == 1 else None,
                        post_mlp_conv_fn=_post_mlp_1tok if s_len == 1 else None,
                        post_mlp_hook=_sidecar_hook,
                        capture_router=want_r,
                    )
                    v_step = ctx.visit_idx
                    h_out = v_res.hidden_states
                    z_pre = v_res.mlp_in
                    assert z_pre is not None
                    if need_turn0_prompt_pin and v_step == _pkg.VISIT_41_COMMITMENT_IDX:
                        _capture_turn0_v41_rows(h_out)

                    if (
                        v_step == total_steps - 1
                        and clause_token_spans
                        and clause_mass_acc is not None
                        and v_res.q_in is not None
                    ):
                        _pkg.compute_l23_post_sink_clause_mass_step(
                            ctx.decoder_layer.self_attn,
                            v_res.q_in,
                            ctx.position_ids,
                            slot.cache.layers[ctx.cache_layer_idx].keys,
                            clause_token_spans,
                            clause_mass_acc,
                        )

                    if has_deflator and deflator is not None and v_step == deflator.target_visit:
                        if s_len > 1 and deflator_last_token_only:
                            upd_tail = deflator.step_visit(
                                v_step,
                                h_out[:, -1:, :],
                                active_thinking=True,
                                track_intra_step=False,
                            )
                            if upd_tail is not h_out[:, -1:, :]:
                                h_out = h_out.clone()
                                h_out[:, -1:, :] = upd_tail
                        else:
                            h_out = deflator.step_visit(
                                v_step,
                                h_out,
                                active_thinking=True,
                                track_intra_step=not deflator_last_token_only,
                            )
                        v_res.hidden_states = h_out
                    elif has_passive_v41 and deflator is not None and v_step == deflator.target_visit:
                        deflator.observe_passive_turn_vector(h_out)
                        if slot.visit41_pin_basis_cpu is None and int(deflator.pin_q.shape[1]) > 0:
                            slot.visit41_pin_basis_cpu = (
                                deflator.pin_q.detach().to(device="cpu", dtype=self.torch.float64).contiguous()
                            )

                    if v_step in site_targets or v_step in layer_targets:
                        rec: dict[str, list[float]] = {"pre_mlp": _vec_last(z_pre)}
                        if capture_residual:
                            rec["residual"] = _vec_last(h_out)
                        if v_step in site_targets:
                            captured_sites_out[site_targets[v_step]] = rec
                        if v_step in layer_targets:
                            captured_layers_out[layer_targets[v_step]] = dict(rec)

                    if anc_pos_map is not None and v_step in anc_pos_map:
                        anc_idx = anc_pos_map[v_step]
                        anc_z_buf[anc_idx].copy_(z_pre[0, -1].detach().to(dtype=self.torch.bfloat16))
                        anc_h_buf[anc_idx].copy_(h_out[0, -1].detach().to(dtype=self.torch.bfloat16))
                        if v_res.router_indices is not None and v_res.router_weights is not None:
                            ri_last = v_res.router_indices.view(s_len, -1)[-1]
                            rw_last = v_res.router_weights.view(s_len, -1)[-1]
                            k_cp = min(8, int(ri_last.shape[0]))
                            anc_r_ids_buf[anc_idx, :k_cp].copy_(ri_last[:k_cp].to(dtype=self.torch.int32))
                            anc_r_w_buf[anc_idx, :k_cp].copy_(rw_last[:k_cp].to(dtype=self.torch.float32))

                    return v_res

                pass_out = _pkg.run_48_visit_pass(
                    eff_sb.effective_model(self.model, bank=resolved_bank),
                    input_ids,
                    position_ids=pos_ids,
                    cache=slot.cache,
                    use_cache=True,
                    logits_to_keep=1,
                    slice_final_to_keep=True,
                    return_logits=True,
                    layer_executor=_execute_engine_visit,
                    build_hf_masks=(s_len > 1),
                    embed_overlay_fn=eff_sb.embed_overlay_fn,
                    unembed_overlay_fn=eff_sb.unembed_overlay_fn,
                    topology=self.topology,
                )
                assert pass_out.logits is not None
                new_seq_len = int(slot.cache.get_seq_length())
                if new_seq_len != past_seen + s_len:
                    raise RuntimeError(
                        f"Cache sequence length mismatch after _forward_tokens on slot {eff_slot_id!r}: "
                        f"expected {past_seen + s_len}, observed {new_seq_len}"
                    )
                slot.last_logits = pass_out.logits[0, -1, :].detach().float()
                self._record_slot_overlay_forward(slot, eff_sb, prior_seq_len=past_seen)
                if record_tokens:
                    self._record_forwarded_tokens(slot, _logical_record_bank or resolved_bank, ids)

            if anchor_out is not None and anc_z_buf is not None and anc_h_buf is not None:
                if bool(anchor_out.get("_keep_on_device", False)):
                    anchor_out["mlp_in"] = anc_z_buf
                    anchor_out["resid_post"] = anc_h_buf
                    anchor_out["router_ids"] = anc_r_ids_buf
                    anchor_out["router_weights"] = anc_r_w_buf
                else:
                    anchor_out["mlp_in"] = anc_z_buf.to(device="cpu")
                    anchor_out["resid_post"] = anc_h_buf.to(device="cpu")
                    anchor_out["router_ids"] = anc_r_ids_buf.to(device="cpu")
                    anchor_out["router_weights"] = anc_r_w_buf.to(device="cpu")
            slot.last_captured_sites = dict(captured_sites_out)
            slot.last_captured_layers = dict(captured_layers_out)
            return captured_sites_out, captured_layers_out
        except BaseException as exc:
            self._poison_slot(slot, f"_forward_tokens failed: {exc}")
            raise

    def prefill(
        self,
        bank: Any,
        _pen: str = "HarnessPen",
        text: str = "",
        *,
        slot: _InklingKvSlotState | None = None,
        slot_id: str | None = None,
        sidecar_bank: VisitStepSidecarBank | None = None,
        cartridge_overlay: str | None = None,
        use_stock_overlay: bool = False,
        reset_kv: bool = False,
        token_batches: list[list[int]] | None = None,
        capture_sites: list[LoopSiteKey] | None = None,
        capture_layers: list[int] | None = None,
        capture_residual: bool = False,
    ) -> tuple[list[int], dict[str, dict[str, list[float]]], dict[str, dict[str, list[float]]]]:
        del _pen
        cur_slot_id, slot = self._resolve_slot_and_id(slot, slot_id)
        do_reset = bool(reset_kv)
        if not do_reset:
            self._assert_slot_not_poisoned(slot, slot_id=cur_slot_id)
        if sidecar_bank is None and (cartridge_overlay is not None or bool(use_stock_overlay)):
            sidecar_bank = self.resolve_slot_sidecar_bank(
                slot,
                req={
                    "cartridge_overlay": cartridge_overlay,
                    "use_stock_overlay": bool(use_stock_overlay),
                },
            )

        if token_batches is not None and len(token_batches) > 0:
            batches = [[int(t) for t in batch] for batch in token_batches]
        elif text:
            batches = [_pkg.tokenize_tml_v0_wire_text(text, self.plain_codec)]
        else:
            batches = []

        eff_sb = (
            sidecar_bank
            if sidecar_bank is not None
            else self._effective_sidecar_bank_for_slot(slot)
        )
        resolved_b = eff_sb.resolve_bank_key(bank)
        self._begin_slot_lease(slot, cur_slot_id, allow_poisoned_recovery=do_reset)
        try:
            slot.active_ll_matcher = None
            slot.active_grammar_span_key = None
            slot.active_edit_hinge = None
            slot.utf8_decoder.reset()
            if do_reset:
                slot.cache = None
                slot.last_logits = None
                slot.session_token_ids.clear()
                slot.session_token_banks.clear()
                slot.role_bank = _pkg.BASE_BANK
                slot.visit41_turn_history.clear()
                slot.visit41_pin_basis_cpu = None
                slot.visit41_prompt_rows_cpu = None
                slot.last_step_token_ids.clear()
                slot.last_captured_sites.clear()
                slot.last_captured_layers.clear()
                slot.snapshots.clear()
                slot.auto_snapshots.clear()
                slot.compiled_overlay_sha = None
                slot.poison_reason = None

            forwarded: list[int] = []
            cap_sites: dict[str, dict[str, list[float]]] = {}
            cap_layers: dict[str, dict[str, list[float]]] = {}
            non_empty_batches = [b for b in batches if b]
            for idx, batch in enumerate(non_empty_batches):
                is_last = idx == len(non_empty_batches) - 1
                cs, cl = self._forward_tokens(
                    resolved_b,
                    batch,
                    slot=slot,
                    slot_id=cur_slot_id,
                    sidecar_bank=eff_sb,
                    capture_sites=capture_sites if is_last else None,
                    capture_layers=capture_layers if is_last else None,
                    capture_residual=capture_residual,
                )
                forwarded.extend(batch)
                if is_last:
                    cap_sites, cap_layers = cs, cl
            if non_empty_batches:
                self._save_auto_boundary_snapshot(slot)
            self._commit_slot_lease(slot, cur_slot_id)
            return forwarded, cap_sites, cap_layers
        except BaseException as exc:
            self._poison_slot(slot, f"prefill failed: {exc}")
            raise

    def _sample_from_logits(
        self,
        logits_1d: Any,
        *,
        temperature: float | None = None,
        min_p: float | None = None,
        top_p: float | None = None,
        generator: Any = None,
        empty_error: str | None = None,
    ) -> int:
        return _pkg.sample_next_token(
            logits_1d,
            temperature=temperature,
            min_p=min_p,
            top_p=top_p,
            generator=generator,
            empty_error=empty_error,
        )

    def sample_token(
        self,
        bank: Any,
        _pen: str = "PayloadPen",
        phase: str = "PayloadBody",
        allowed_token_ids: list[int] | None = None,
        grammar_spec: dict[str, Any] | str | None = None,
        *,
        slot: _InklingKvSlotState | None = None,
        slot_id: str | None = None,
        temperature: float | None = None,
        min_p: float | None = None,
        top_p: float | None = None,
    ) -> tuple[int, str]:
        del _pen
        cur_slot_id, slot = self._resolve_slot_and_id(slot, slot_id)
        self._assert_slot_not_poisoned(slot, slot_id=cur_slot_id)
        if slot.last_logits is None:
            raise RuntimeError("sample_token called before any prefill")
        bank_key = _pkg.canonical_manifest_bank(bank)
        cur_span_key = (bank_key, str(phase))
        if cur_span_key != slot.active_grammar_span_key:
            slot.active_ll_matcher = None
            slot.active_grammar_span_key = cur_span_key
        if grammar_spec is not None:
            slot.active_ll_matcher = self.grammar_cache.acquire_matcher(grammar_spec)

        logits = slot.last_logits.detach().float().clone()
        if slot.active_ll_matcher is not None:
            self.bitmask_buffer.apply_matcher_mask_inplace(
                slot.active_ll_matcher,
                logits,
                legal_stop_token_ids=(min(_pkg.TOK_END_MESSAGE, self.unpadded_vocab_size - 1),),
                slot_idx=slot.bitmask_slot_idx,
            )
        elif allowed_token_ids is not None:
            limit = min(int(logits.shape[-1]), self.unpadded_vocab_size)
            valid = [int(t) for t in allowed_token_ids if 0 <= int(t) < limit]
            if not valid:
                raise ValueError("Empty allowed_token_ids after vocabulary bounds filtering")
            masked = logits.clone().fill_(float("-inf"))
            for t in valid:
                masked[t] = logits[t]
            logits = masked

        next_tid = self._sample_from_logits(
            logits[:self.unpadded_vocab_size], temperature=temperature, min_p=min_p, top_p=top_p,
            empty_error="no finite token in the checkpoint vocabulary",
        )
        if slot.active_ll_matcher is not None and next_tid < self.natural_vocab_limit:
            if not slot.active_ll_matcher.consume_token(next_tid):
                err = slot.active_ll_matcher.get_error()
                slot.active_ll_matcher = None
                slot.utf8_decoder.reset()
                raise RuntimeError(f"llguidance matcher rejected token {next_tid}: {err}")
            if slot.active_ll_matcher.is_stopped():
                slot.active_ll_matcher = None
        piece = slot.utf8_decoder.push_token_bytes(self._raw_token_bytes(next_tid), final=False)
        slot.last_step_token_ids = [next_tid]
        return next_tid, piece

    def consume_token(
        self,
        bank: Any,
        token_id: int,
        *,
        slot: _InklingKvSlotState | None = None,
        slot_id: str | None = None,
        sidecar_bank: VisitStepSidecarBank | None = None,
        cartridge_overlay: str | None = None,
        use_stock_overlay: bool = False,
        capture_sites: list[LoopSiteKey] | None = None,
        capture_layers: list[int] | None = None,
        capture_residual: bool = False,
    ) -> tuple[dict[str, dict[str, list[float]]], dict[str, dict[str, list[float]]]]:
        cur_slot_id, slot = self._resolve_slot_and_id(slot, slot_id)
        self._assert_slot_not_poisoned(slot, slot_id=cur_slot_id)
        if sidecar_bank is None and (cartridge_overlay is not None or bool(use_stock_overlay)):
            sidecar_bank = self.resolve_slot_sidecar_bank(
                slot,
                req={
                    "cartridge_overlay": cartridge_overlay,
                    "use_stock_overlay": bool(use_stock_overlay),
                },
            )
        tid = int(token_id)
        if slot.active_ll_matcher is not None and tid < self.natural_vocab_limit:
            if not slot.active_ll_matcher.consume_token(tid):
                err = slot.active_ll_matcher.get_error()
                slot.active_ll_matcher = None
                slot.utf8_decoder.reset()
                raise ValueError(f"llguidance matcher rejected token {tid}: {err}")
            if slot.active_ll_matcher.is_stopped():
                slot.active_ll_matcher = None
        eff_sb = (
            sidecar_bank
            if sidecar_bank is not None
            else self._effective_sidecar_bank_for_slot(slot)
        )
        resolved_b = eff_sb.resolve_bank_key(bank)
        self._begin_slot_lease(slot, cur_slot_id)
        try:
            cs, cl = self._forward_tokens(
                resolved_b,
                [tid],
                slot=slot,
                slot_id=cur_slot_id,
                sidecar_bank=eff_sb,
                capture_sites=capture_sites,
                capture_layers=capture_layers,
                capture_residual=capture_residual,
            )
            self._commit_slot_lease(slot, cur_slot_id)
            return cs, cl
        except BaseException as exc:
            self._poison_slot(slot, f"consume_token failed: {exc}")
            raise

    def _parse_exo_isa_branch(self, raw_b: dict[str, Any]) -> ParsedExoIsaBranchSpec:
        if not isinstance(raw_b, dict):
            raise ValueError("ExoIsaBranchSpec entry must be a JSON object")
        ch = str(raw_b.get("channel", "")).strip().lower()
        if ch not in _pkg.EXO_CHANNEL_TOKEN_IDS:
            raise ValueError(f"Unsupported ExoChannel {raw_b.get('channel')!r}")
        raw_gear = raw_b.get("plan_gear_shift")
        gear_spec: ParsedPlanGearShiftSpec | None = None
        if raw_gear is not None:
            if not isinstance(raw_gear, dict):
                raise ValueError("plan_gear_shift must be an object or null")
            gear_spec = _pkg.ParsedPlanGearShiftSpec(
                plan_bank=_pkg.canonical_manifest_bank(raw_gear.get("plan_bank", f"ExoPlan:{ch}")),
                section_header_markdown=str(raw_gear.get("section_header_markdown", "")),
                max_plan_tokens=max(0, int(raw_gear.get("max_plan_tokens", 512))),
                arm_visit41_deflator=bool(raw_gear.get("arm_visit41_deflator", False)),
            )
        hud_raw = raw_b.get("prefill_hud_text")
        hud_text = str(hud_raw) if hud_raw is not None and str(hud_raw) != "" else None
        return _pkg.ParsedExoIsaBranchSpec(
            channel=ch,
            token_id=_pkg.EXO_CHANNEL_TOKEN_IDS[ch],
            token_str=_pkg.EXO_CHANNEL_TOKEN_STRINGS[ch],
            plan_gear_shift=gear_spec,
            payload_bank=_pkg.canonical_manifest_bank(raw_b.get("payload_bank", f"ExoPayload:{ch}")),
            payload_grammar=raw_b.get("payload_grammar", "Unconstrained"),
            max_payload_tokens=max(1, int(raw_b.get("max_payload_tokens", 4096))),
            prefill_hud_text=hud_text,
        )

    def _guard_exo_isa_branches_ready(
        self,
        branches: list[ParsedExoIsaBranchSpec] | tuple[ParsedExoIsaBranchSpec, ...],
        *,
        allow_unpatched_override: bool = False,
        sidecar_bank: VisitStepSidecarBank | None = None,
    ) -> None:
        """Guard against running `ExoChannel` ISA branches (`200_039..200_056`) on an unpatched
        `<|unused_200050|>` checkpoint without mounted `vocab_patches` (`Alpha P1-4`)."""
        if bool(allow_unpatched_override) or bool(getattr(self, "allow_unpatched_exo_isa", False)):
            return
        if not any(200_039 <= int(b.token_id) <= 200_056 for b in branches):
            return
        eff_sb = sidecar_bank if sidecar_bank is not None else self.sidecar_bank
        if bool(getattr(eff_sb, "vocab_patches", None)):
            return
        if _pkg._tokenizer_has_unpatched_exo_isa(self.tokenizer):
            raise RuntimeError(
                "Refusing to run ExoChannel ISA branches (200_039..200_056) on an unpatched checkpoint "
                "whose tokenizer still maps 200_050 to '<|unused_200050|>' without mounted vocab_patches "
                "(mount an Exo cartridge with vocab_patches, use a patched Exo checkpoint, or pass "
                "allow_unpatched_exo_isa=True)."
            )

    def generate_span(self, req: dict[str, Any], *, kv_slot: str = "default") -> dict[str, Any]:
        """Execute Option C (`2`-token lookahead + intra-CoT `## {Op} Plan` gear-shift) `15`-token ISA turn (`ADR-01`, `ADR-06`, `ADR-08`)."""
        return self.step_batcher.run_single_span(req, kv_slot=kv_slot)

    def generate_span_batch(
        self,
        specs: list[dict[str, Any]],
        *,
        kv_slot: str = "default",
    ) -> dict[str, Any]:
        """Execute concurrent `[B, 1, D]` subblock-split Option C turns across `specs` (`D4`)."""
        return self.step_batcher.generate_span_batch(specs, default_kv_slot=kv_slot)

    def generate_deflated_siblings(
        self,
        req: dict[str, Any],
        *,
        kv_slot: str = "default",
    ) -> dict[str, Any]:
        """Execute two-stage `GenerateDeflatedSiblings` (`ADR-03`, `ADR-10`, `D1`, `D4`, `D5`)."""
        return self.step_batcher.generate_deflated_siblings(req, default_kv_slot=kv_slot)
