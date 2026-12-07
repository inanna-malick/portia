"""Warm KV prefix cloning, multi-bank span prefill, fibered `V_pin^perp` zero-amnesia
task-anchor subspace extraction, and per-lane KV slot persistence."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import torch

from ...kv_slot import _KvSlotState
from .. import deflated as _pkg


@dataclass(frozen=True, slots=True)
class _PinRequestSpec:
    mode: str  # "disabled" | "explicit_indices" | "sql_user_prompt"
    explicit_indices: tuple[int, ...]
    max_rank: int


@dataclass(frozen=True, slots=True)
class _PreparedPrefixState:
    full_prefix_ids: list[int]
    full_prefix_banks: list[str]
    shared_prefix_ids: list[int]
    last_prompt_tid: int
    shared_prefix_pkv: Any
    shared_prefix_rope: Any
    pin_q: torch.Tensor
    pin_token_indices: tuple[int, ...]


_SQL_PHASE_BANKS = frozenset({
    "ThinkingStance",
    "OrientTrunk",
    "Prefill:User",
    "Prefill:ToolObs",
    "Prefill:ToolObsError",
})


def _is_sql_turn_bank(bank_raw: Any) -> bool:
    if bank_raw is None:
        return False
    b = str(bank_raw).strip()
    return b in _SQL_PHASE_BANKS or b.startswith("ModePlan:") or b.startswith("ModePayload:")


def _resolve_pin_spec(
    req: dict[str, Any],
    q_turn: dict[str, Any],
    *,
    prefill_bank: Any,
    decode_bank: Any,
    prefix_spans: list[tuple[str, list[int]]],
) -> _PinRequestSpec:
    raw_indices = (
        req.get("pin_token_indices")
        if req.get("pin_token_indices") is not None
        else q_turn.get("pin_token_indices")
    )
    raw_pin = (
        req["pin_subspace"]
        if "pin_subspace" in req
        else q_turn.get("pin_subspace")
    )
    default_rank = _pkg.DEFAULT_PIN_SUBSPACE_RANK
    max_rank = int(req.get("pin_max_rank", q_turn.get("pin_max_rank", default_rank)))

    if raw_pin is False or (isinstance(raw_pin, str) and raw_pin.strip().lower() in ("false", "none", "disabled", "off")):
        return _PinRequestSpec(mode="disabled", explicit_indices=(), max_rank=0)

    if isinstance(raw_pin, dict):
        mode_raw = str(raw_pin.get("mode", "")).strip().lower()
        if mode_raw in ("disabled", "none", "off"):
            return _PinRequestSpec(mode="disabled", explicit_indices=(), max_rank=0)
        if "max_rank" in raw_pin and raw_pin["max_rank"] is not None:
            max_rank = int(raw_pin["max_rank"])
        if raw_indices is None and raw_pin.get("token_indices") is not None:
            raw_indices = raw_pin["token_indices"]
        if raw_indices is not None:
            idxs = tuple(int(i) for i in raw_indices)
            if not idxs:
                return _PinRequestSpec(mode="disabled", explicit_indices=(), max_rank=0)
            eff_rank = max_rank if "max_rank" in raw_pin and raw_pin["max_rank"] is not None else max(max_rank, len(idxs))
            return _PinRequestSpec(mode="explicit_indices", explicit_indices=idxs, max_rank=max(1, eff_rank))
        return _PinRequestSpec(mode="sql_user_prompt", explicit_indices=(), max_rank=max(1, max_rank))

    if raw_indices is not None:
        if not isinstance(raw_indices, (list, tuple)):
            raise ValueError("pin_token_indices must be a list of integer token indices")
        idxs = tuple(int(i) for i in raw_indices)
        if not idxs:
            return _PinRequestSpec(mode="disabled", explicit_indices=(), max_rank=0)
        has_explicit_max = "pin_max_rank" in req or "pin_max_rank" in q_turn
        eff_rank = max_rank if has_explicit_max else max(max_rank, len(idxs))
        return _PinRequestSpec(mode="explicit_indices", explicit_indices=idxs, max_rank=max(1, eff_rank))

    if raw_pin is True or (isinstance(raw_pin, str) and raw_pin.strip().lower() in ("true", "auto", "sql_user_prompt", "sql")):
        return _PinRequestSpec(mode="sql_user_prompt", explicit_indices=(), max_rank=max(1, max_rank))

    # Default on SQL turns (`ThinkingStance`, `OrientTrunk`, `ModePlan:*`, `ModePayload:*`, or multi-bank SQL spans)
    # to the closing user-prompt token(s) before `<|im_start|>assistant`:
    is_sql = (
        bool(q_turn.get("sql_turn", False))
        or _is_sql_turn_bank(prefill_bank)
        or _is_sql_turn_bank(decode_bank)
        or any(_is_sql_turn_bank(b) for b, _ in prefix_spans)
    )
    if is_sql:
        return _PinRequestSpec(mode="sql_user_prompt", explicit_indices=(), max_rank=max(1, max_rank))
    return _PinRequestSpec(mode="disabled", explicit_indices=(), max_rank=0)


def _special_token_id(tokenizer: Any, literal: str) -> int | None:
    if hasattr(tokenizer, "get_added_vocab"):
        av = tokenizer.get_added_vocab()
        if isinstance(av, dict) and literal in av:
            return int(av[literal])
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        try:
            tid = tokenizer.convert_tokens_to_ids(literal)
            unk = getattr(tokenizer, "unk_token_id", None)
            if isinstance(tid, int) and tid >= 0 and tid != unk:
                return tid
        except Exception:
            pass
    return None


def _resolve_sql_closing_user_prompt_indices(
    engine: Any,
    full_prefix_ids: list[int],
    max_rank: int,
) -> tuple[int, ...]:
    """Locate the closing user-prompt token(s) before `<|im_start|>assistant` in `full_prefix_ids`."""
    total = len(full_prefix_ids)
    if total == 0 or max_rank <= 0:
        return ()
    tok = getattr(engine, "tokenizer", None)
    im_start = _special_token_id(tok, "<|im_start|>") if tok is not None else None
    im_end = _special_token_id(tok, "<|im_end|>") if tok is not None else None

    if im_start is not None and im_end is not None and im_start in full_prefix_ids:
        starts = [i for i, tid in enumerate(full_prefix_ids) if tid == im_start]
        best_span: tuple[int, int] | None = None
        for s_pos in starts:
            end_pos = next((j for j in range(s_pos + 1, total) if full_prefix_ids[j] == im_end), None)
            if end_pos is None or end_pos <= s_pos + 1:
                continue
            header_preview = engine._decode_token_ids(full_prefix_ids[s_pos + 1 : min(end_pos, s_pos + 6)])
            if not header_preview.startswith("user"):
                continue
            nl_offset = s_pos + 1
            while nl_offset < end_pos and "\n" not in engine._decode_token_ids(full_prefix_ids[s_pos + 1 : nl_offset + 1]):
                nl_offset += 1
            body_lo = min(nl_offset + 1, end_pos)
            body_preview = engine._decode_token_ids(full_prefix_ids[body_lo : min(end_pos, body_lo + 8)]).lstrip()
            if body_preview.startswith("<tool_response>"):
                continue
            if body_lo < end_pos:
                best_span = (body_lo, end_pos)
        if best_span is not None:
            b_lo, b_hi = best_span
            k = min(max_rank, b_hi - b_lo)
            return tuple(range(b_hi - k, b_hi))

        # Fallback if all user envelopes were tool responses: take closing tokens before last `<|im_start|>`:
        last_start = starts[-1]
        if last_start > 0:
            hi = last_start
            while hi > 1 and full_prefix_ids[hi - 1] == im_end:
                hi -= 1
            lo = max(0, hi - max_rank)
            if lo < hi:
                return tuple(range(lo, hi))

    # Text-offset fallback for synthetic tokenizers without `<|im_start|>` special ID:
    pieces = [engine._decode_token_ids([tid]) for tid in full_prefix_ids]
    joined = "".join(pieces)
    marker = "<|im_start|>assistant"
    m_byte = joined.rfind(marker)
    if m_byte > 0:
        cur = 0
        cand_idxs: list[int] = []
        end_trim = joined[:m_byte].rstrip("\r\n")
        if end_trim.endswith("<|im_end|>"):
            end_trim = end_trim[: -len("<|im_end|>")].rstrip("\r\n")
        target_chars = len(end_trim)
        for idx, p in enumerate(pieces):
            nxt = cur + len(p)
            if cur < target_chars:
                cand_idxs.append(idx)
            cur = nxt
        if cand_idxs:
            return tuple(cand_idxs[-max_rank:])

    # Plain prompt fallback when explicitly requested (`pin_subspace=True`):
    k = min(max_rank, total)
    return tuple(range(total - k, total))


def _normalize_pin_indices(
    engine: Any,
    pin_spec: _PinRequestSpec,
    full_prefix_ids: list[int],
    *,
    explicit_pin_requested: bool,
) -> tuple[int, ...]:
    total = len(full_prefix_ids)
    if pin_spec.mode == "disabled" or pin_spec.max_rank <= 0 or total == 0:
        return ()
    if pin_spec.mode == "explicit_indices":
        resolved: list[int] = []
        for raw_i in pin_spec.explicit_indices:
            pos = raw_i if raw_i >= 0 else total + raw_i
            if not 0 <= pos < total:
                raise ValueError(
                    f"pin_token_indices entry {raw_i} out of range for full prompt length {total}"
                )
            if pos not in resolved:
                resolved.append(pos)
        resolved.sort()
        return tuple(resolved)

    # SQL auto-mode: if not explicitly forced and prompt has no ChatML `<|im_start|>` framing,
    # skip implicit pinning on bare synthetic prompts unless `explicit_pin_requested` is True.
    if not explicit_pin_requested:
        tok = getattr(engine, "tokenizer", None)
        im_start = _special_token_id(tok, "<|im_start|>") if tok is not None else None
        has_chatml = (im_start is not None and im_start in full_prefix_ids) or (
            "<|im_start|>" in engine._decode_token_ids(full_prefix_ids)
        )
        if not has_chatml:
            return ()
    return _resolve_sql_closing_user_prompt_indices(engine, full_prefix_ids, pin_spec.max_rank)


def _compact_nonempty_orthonormal_cols(q_mat: torch.Tensor) -> torch.Tensor:
    if q_mat.ndim != 2 or int(q_mat.shape[1]) == 0:
        return q_mat
    norms = torch.linalg.vector_norm(q_mat, dim=0)
    keep = [i for i in range(int(q_mat.shape[1])) if bool((torch.isfinite(norms[i]) & (norms[i] > 1e-10)).item())]
    if len(keep) == int(q_mat.shape[1]):
        return q_mat
    if not keep:
        return torch.empty((int(q_mat.shape[0]), 0), dtype=q_mat.dtype, device=q_mat.device)
    return q_mat[:, keep].contiguous()


def _capture_site_rows_over_runs(
    engine: Any,
    runs: list[tuple[str, list[int]]],
    *,
    layer_mod: Any,
    hook_point: str,
    target_positions: tuple[int, ...],
    dev: torch.device,
) -> dict[int, torch.Tensor]:
    """Replay `runs` up to `max(target_positions) + 1` to extract exact `(site_layer, hook_point)` states."""
    if not target_positions:
        return {}
    max_pos = max(target_positions)
    wanted = set(target_positions)
    captured: dict[int, torch.Tensor] = {}
    cur_offset = 0
    pkv_tmp: Any = None
    saved_rope = engine._read_model_rope_deltas()
    try:
        engine._write_model_rope_deltas(None)
        for bank_name, chunk_ids in runs:
            if cur_offset > max_pos or not chunk_ids:
                break
            take = min(len(chunk_ids), max_pos + 1 - cur_offset)
            sub_ids = chunk_ids[:take]
            seg_lo = cur_offset

            def _make_obs(lo_idx: int) -> Any:
                def _obs(t: torch.Tensor) -> torch.Tensor:
                    seq_w = int(t.shape[1])
                    for rel_i in range(seq_w):
                        abs_i = lo_idx + rel_i
                        if abs_i in wanted:
                            captured[abs_i] = t[0, rel_i, :].detach().to(device=dev, dtype=torch.float64)
                    return t

                return _obs

            engine._mount_bank(bank_name)
            h = _pkg._register_site_hook(layer_mod, hook_point, _make_obs(seg_lo))
            try:
                with _pkg.torch.no_grad():
                    out = engine.model(
                        input_ids=_pkg.torch.tensor([sub_ids], dtype=_pkg.torch.long, device=dev),
                        cache=pkv_tmp,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                pkv_tmp = out.cache
            finally:
                h.remove()
            cur_offset += take
    finally:
        engine._write_model_rope_deltas(saved_rope)
    return captured


def _prepare_prefix_and_pin_subspace(engine: Any, plan: Any) -> _PreparedPrefixState:
    carts = engine._steered_bank_keys() if hasattr(engine, "_steered_bank_keys") else getattr(engine, "cartridges", {})
    ver_rel = getattr(engine, "_verified_release", None)

    def _eff_bank(raw_b: Any) -> str:
        norm_b = _pkg.canonical_manifest_bank(raw_b)
        return _pkg.resolve_fallback_bank_key(norm_b, carts, ver_rel)

    slot_ids: list[int] = []
    slot_banks: list[str] = []
    shared_pkv: Any = None
    shared_rope: Any = None
    src_slot_obj: _KvSlotState | None = None

    if plan.prefix_kv_slot is not None:
        slots = getattr(engine, "_kv_slots", None) or {}
        src_slot_obj = slots.get(plan.prefix_kv_slot)
        if src_slot_obj is None:
            raise ValueError(f"prefix_kv_slot {plan.prefix_kv_slot!r} does not exist on worker")
        if hasattr(engine, "_assert_slot_not_poisoned"):
            engine._assert_slot_not_poisoned(src_slot_obj, plan.prefix_kv_slot)
        slot_ids = [int(t) for t in src_slot_obj.session_token_ids]
        raw_sb = list(getattr(src_slot_obj, "session_token_banks", ()))
        slot_banks = (
            [_eff_bank(b) for b in raw_sb]
            if len(raw_sb) == len(slot_ids)
            else [_eff_bank("Base")] * len(slot_ids)
        )
        if slot_ids:
            if src_slot_obj.past_key_values is not None:
                shared_pkv = _pkg._clone_past_key_values(src_slot_obj.past_key_values)
                shared_rope = _pkg._clone_past_key_values(src_slot_obj.rope_deltas)
            else:
                coalesced = engine._coalesce_bank_token_runs(slot_ids, slot_banks, default_bank="Base")
                engine._write_model_rope_deltas(None)
                shared_pkv, _ = engine._replay_coalesced_bank_runs(coalesced)
                shared_rope = engine._read_model_rope_deltas()

    eff_prefill_bank = _eff_bank(plan.prefill_bank)
    eff_decode_bank = _eff_bank(plan.decode_bank)

    span_runs: list[tuple[str, list[int]]] = []
    for raw_b, tids in plan.prefix_spans:
        if tids:
            span_runs.append((_eff_bank(raw_b), [int(t) for t in tids]))

    prompt_prefix_ids = [int(t) for t in plan.prompt_ids[:-1]]
    last_prompt_tid = int(plan.prompt_ids[-1])
    if prompt_prefix_ids:
        span_runs.append((eff_prefill_bank, prompt_prefix_ids))

    full_prefix_ids: list[int] = list(slot_ids)
    full_prefix_banks: list[str] = list(slot_banks)
    for b_name, tids in span_runs:
        full_prefix_ids.extend(tids)
        full_prefix_banks.extend([b_name] * len(tids))
    full_prefix_ids.append(last_prompt_tid)
    full_prefix_banks.append(eff_decode_bank)

    pin_indices = _normalize_pin_indices(
        engine,
        plan.pin_spec,
        full_prefix_ids,
        explicit_pin_requested=plan.explicit_pin_requested,
    )
    wanted_pin = set(pin_indices)
    captured_pin: dict[int, torch.Tensor] = {}
    layer_mod = plan.layers[plan.site_layer]

    # 1. Resolve any `pin_indices` inside `slot_ids` (memoized on `_KvSlotState` by prefix digest):
    slot_len = len(slot_ids)
    in_slot_pin = tuple(p for p in pin_indices if p < slot_len)
    if in_slot_pin:
        cache_dict = getattr(src_slot_obj, "_pin_subspace_cache", None)
        if cache_dict is None and src_slot_obj is not None:
            cache_dict = {}
            setattr(src_slot_obj, "_pin_subspace_cache", cache_dict)
        p_dig = src_slot_obj.prefix_digest().hex() if (src_slot_obj is not None and hasattr(src_slot_obj, "prefix_digest")) else ""
        mounted_sha = getattr(engine, "_mounted_banks_sha256", None)
        cache_key = (p_dig, mounted_sha, int(plan.site_layer), plan.hook_point, in_slot_pin)
        if isinstance(cache_dict, dict) and cache_key in cache_dict:
            for pos, vec in zip(in_slot_pin, cache_dict[cache_key], strict=True):
                captured_pin[pos] = vec.to(device=plan.dev, dtype=torch.float64)
        else:
            slot_runs = engine._coalesce_bank_token_runs(slot_ids, slot_banks, default_bank="Base")
            replayed_map = _capture_site_rows_over_runs(
                engine,
                slot_runs,
                layer_mod=layer_mod,
                hook_point=plan.hook_point,
                target_positions=in_slot_pin,
                dev=plan.dev,
            )
            captured_pin.update(replayed_map)
            if isinstance(cache_dict, dict) and all(p in replayed_map for p in in_slot_pin):
                cache_dict[cache_key] = tuple(replayed_map[p].detach().cpu() for p in in_slot_pin)

    # 2. Forward `span_runs` onto `shared_pkv`, capturing any in-flight `pin_indices` at 0 extra forwards:
    engine._write_model_rope_deltas(shared_rope)
    cur_pos = slot_len
    for eff_b, chunk_ids in span_runs:
        seg_lo = cur_pos
        need_hook = any(seg_lo <= p < seg_lo + len(chunk_ids) for p in wanted_pin)
        engine._mount_bank(eff_b)
        h_seg = None
        if need_hook:
            def _make_seg_obs(lo_i: int) -> Any:
                def _obs(t: torch.Tensor) -> torch.Tensor:
                    for r_i in range(int(t.shape[1])):
                        a_i = lo_i + r_i
                        if a_i in wanted_pin:
                            captured_pin[a_i] = t[0, r_i, :].detach().to(device=plan.dev, dtype=torch.float64)
                    return t

                return _obs

            h_seg = _pkg._register_site_hook(layer_mod, plan.hook_point, _make_seg_obs(seg_lo))
        try:
            with _pkg.torch.no_grad():
                pre_out = engine.model(
                    input_ids=_pkg.torch.tensor([chunk_ids], dtype=_pkg.torch.long, device=plan.dev),
                    cache=shared_pkv,
                    use_cache=True,
                    logits_to_keep=1,
                )
            shared_pkv = pre_out.cache
            shared_rope = engine._read_model_rope_deltas()
        finally:
            if h_seg is not None:
                h_seg.remove()
        cur_pos += len(chunk_ids)

    # 3. If `last_prompt_tid` (`len(full_prefix_ids) - 1`) is itself in `wanted_pin`, capture unperturbed forward:
    last_abs_pos = len(full_prefix_ids) - 1
    if last_abs_pos in wanted_pin and last_abs_pos not in captured_pin:
        pkv_probe = _pkg._clone_past_key_values(shared_pkv)
        engine._write_model_rope_deltas(_pkg._clone_past_key_values(shared_rope))
        engine._mount_bank(plan.decode_bank)

        def _last_obs(t: torch.Tensor) -> torch.Tensor:
            captured_pin[last_abs_pos] = t[0, -1, :].detach().to(device=plan.dev, dtype=torch.float64)
            return t

        h_last = _pkg._register_site_hook(layer_mod, plan.hook_point, _last_obs)
        try:
            with _pkg.torch.no_grad():
                _ = engine.model(
                    input_ids=_pkg.torch.tensor([[last_prompt_tid]], dtype=_pkg.torch.long, device=plan.dev),
                    cache=pkv_probe,
                    use_cache=False,
                    logits_to_keep=1,
                )
        finally:
            h_last.remove()

    pin_q = _pkg.torch.empty((plan.d_model, 0), dtype=_pkg.torch.float64, device=plan.dev)
    if pin_indices:
        missing = [p for p in pin_indices if p not in captured_pin]
        if missing:
            raise RuntimeError(f"Failed to capture V_pin states at prompt indices {missing}")
        h_pin = _pkg.torch.stack([captured_pin[p] for p in pin_indices], dim=0)
        raw_pin_q = _pkg.extract_whitened_pin_subspace(
            h_pin,
            mu_bg=plan.mu_bg,
            outlier_keep_mask=plan.keep_mask,
            sigma_inv_sqrt=plan.sigma_inv_sqrt,
            sigma_inv_is_identity=plan.sigma_inv_is_identity,
            max_rank=plan.pin_spec.max_rank,
        )
        pin_q = _compact_nonempty_orthonormal_cols(raw_pin_q)

    return _PreparedPrefixState(
        full_prefix_ids=full_prefix_ids,
        full_prefix_banks=full_prefix_banks,
        shared_prefix_ids=full_prefix_ids[:-1],
        last_prompt_tid=last_prompt_tid,
        shared_prefix_pkv=shared_pkv,
        shared_prefix_rope=shared_rope,
        pin_q=pin_q,
        pin_token_indices=pin_indices,
    )


def _persist_sibling_lane_slots(
    engine: Any,
    plan: Any,
    prefix_state: _PreparedPrefixState,
    *,
    lane_pkvs: list[Any],
    lane_ropes: list[Any],
    lane_cur_logits: list[torch.Tensor | None],
    lane_emitted: list[list[int]],
    lane_raw_stop: list[int | None],
) -> list[str | None]:
    """Commit surviving sibling KV caches into named `_kv_slots` respecting `seq_len == len(session_token_ids)`."""
    if not plan.persist_lane_kv_slots:
        return []
    slots, _ = engine._ensure_kv_slot_table()
    carts = engine._steered_bank_keys() if hasattr(engine, "_steered_bank_keys") else getattr(engine, "cartridges", {})
    ver_rel = getattr(engine, "_verified_release", None)
    eff_decode_bank = _pkg.resolve_fallback_bank_key(
        _pkg.canonical_manifest_bank(plan.decode_bank), carts, ver_rel
    )
    engine._mount_bank(eff_decode_bank)
    persisted: list[str | None] = []

    for idx, raw_dst in enumerate(plan.persist_lane_kv_slots):
        if raw_dst is None or not str(raw_dst).strip():
            persisted.append(None)
            continue
        dst_id = _pkg._normalize_kv_slot_id(raw_dst)
        emitted = lane_emitted[idx]
        raw_stop = lane_raw_stop[idx]
        content_ids = emitted[:-1] if (raw_stop is not None and emitted) else list(emitted)
        pkv_k = lane_pkvs[idx]
        rope_k = lane_ropes[idx]
        logits_k = lane_cur_logits[idx]

        # When `raw_stop is None` and `content_ids` is non-empty, `content_ids[-1]` was sampled on the
        # final step (`max_new_tokens` or `stop_delimiter`) without being forwarded into `pkv_k` yet:
        if raw_stop is None and content_ids:
            engine._write_model_rope_deltas(rope_k)
            with _pkg.torch.no_grad():
                out_tail = engine.model(
                    input_ids=_pkg.torch.tensor([[int(content_ids[-1])]], dtype=_pkg.torch.long, device=plan.dev),
                    cache=pkv_k,
                    use_cache=True,
                    logits_to_keep=1,
                )
            pkv_k = out_tail.cache
            rope_k = engine._read_model_rope_deltas()
            logits_k = out_tail.logits[0, -1].detach().float().clone()

        dst_slot = _KvSlotState()
        dst_slot.past_key_values = pkv_k
        dst_slot.last_logits = logits_k
        dst_slot.rope_deltas = rope_k
        dst_slot.last_logits_bank = eff_decode_bank
        dst_slot.role_bank = eff_decode_bank
        dst_slot.kv_banks_sha256 = getattr(engine, "_mounted_banks_sha256", None)
        dst_slot.phase = "idle_committed"
        for tid, b_key in zip(prefix_state.full_prefix_ids, prefix_state.full_prefix_banks, strict=True):
            dst_slot.record_tokens([int(tid)], b_key)
        if content_ids:
            dst_slot.record_tokens([int(t) for t in content_ids], eff_decode_bank)
        slots[dst_id] = dst_slot
        persisted.append(dst_id)
    return persisted
