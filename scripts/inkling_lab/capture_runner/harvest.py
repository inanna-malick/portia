from __future__ import annotations

from .. import capture_runner as _pkg
from . import (
    Any,
    BASE_BANK,
    INKLING_2_MINI_3PASS,
    Mapping,
    RecurrentLoopTopology,
    Sequence,
    VisitStepTrace,
    dataclass,
    math,
    torch,
)


def _compute_global_hub_probs_with_sink(
    attn_mod: Any,
    q_in: torch.Tensor,
    k_states: torch.Tensor,
    pos_ids: torch.Tensor,
    anchor_idx_dev: torch.Tensor,
) -> torch.Tensor:
    """Compute exact `[H_q, len(anchor_q), s_len + 1]` causal post-sink attention probabilities
    strictly at `anchor_idx_dev` (`< 16 MB`, `0` `[H_q, s_len, s_len]` `25.8 GB` allocation!)."""
    k_anc = int(anchor_idx_dev.numel())
    s_len = int(pos_ids.shape[1])
    n_heads = int(attn_mod.num_heads)
    if k_anc == 0:
        return torch.empty((n_heads, 0, s_len + 1), dtype=torch.float32)

    q_anchor = q_in.index_select(1, anchor_idx_dev)
    q_pos_ids = pos_ids.index_select(1, anchor_idx_dev)
    q_states = attn_mod.q_proj(q_anchor, q_pos_ids)  # [1, H_q, K_anc, head_dim]

    n_kv = int(k_states.shape[1])
    groups = int(attn_mod.num_key_value_groups)
    h_dim = int(q_states.shape[-1])
    q_grp = q_states.float().view(1, n_kv, groups, k_anc, h_dim)
    k_grp = k_states.float().unsqueeze(2).transpose(-1, -2)  # [1, n_kv, 1, h_dim, s_len]
    scores = torch.matmul(q_grp, k_grp).view(1, n_heads, k_anc, s_len) * float(attn_mod.scaling)

    rel_dist = q_pos_ids[0, :, None] - pos_ids[0, None, :]  # [K_anc, s_len]
    pos_bias = attn_mod.relative_position_bias(q_anchor, rel_dist, q_pos_ids)
    sinks = attn_mod.sink_proj(q_anchor).transpose(1, 2).unsqueeze(-1)

    scores = scores + pos_bias.float()
    scores = scores.masked_fill((rel_dist < 0)[None, None, :, :], float("-inf"))
    combined = torch.cat([scores, sinks.float()], dim=-1)
    return _pkg.F.softmax(combined, dim=-1)[0].detach().cpu().to(torch.float32)  # [H_q, K_anc, s_len + 1]


def _compute_v41_whitened_lag4_cos_at_anchors(
    v41_seq_hidden: torch.Tensor | None,
    pos_list: Sequence[int],
) -> list[float | None]:
    """Compute `v41_whitened_max_lag4_cos` with exact `d == 2304` carrier outlier pre-masking
    + `6.0 * bulk_rms` clipping via `whiten_visit41_vector` (`Beta P0-3b`, `S3 P0-4`)."""
    if v41_seq_hidden is None or int(v41_seq_hidden.shape[0]) <= 1:
        return [None for _ in pos_list]

    s_len = int(v41_seq_hidden.shape[0])
    d = int(v41_seq_hidden.shape[1])
    mu41 = v41_seq_hidden.double().mean(dim=0)
    outlier_mask = _pkg.resolve_outlier_coords_for_dim(d)
    valid_outliers = [int(c) for c in outlier_mask if 0 <= int(c) < d]
    n_bulk = max(1, d - len(valid_outliers))
    cached_unit: dict[int, torch.Tensor | None] = {}

    def _unit_at(tok_i: int) -> torch.Tensor | None:
        if tok_i in cached_unit:
            return cached_unit[tok_i]
        centered = v41_seq_hidden[tok_i].double() - mu41
        if valid_outliers:
            centered = centered.clone()
            centered[valid_outliers] = 0.0
        bulk_rms = float(torch.sqrt((centered * centered).sum() / float(n_bulk)).item())
        if math.isfinite(bulk_rms) and bulk_rms > 1e-12:
            clip_cap = 6.0 * bulk_rms
            centered = centered.clamp(-clip_cap, clip_cap)
        unit = _pkg.whiten_visit41_vector(
            centered,
            mu_bg=None,
            sigma_inv_is_identity=True,
            outlier_coords=valid_outliers,
        )
        cached_unit[tok_i] = unit
        return unit

    out: list[float | None] = []
    for p_tok in pos_list:
        idx = int(p_tok)
        if idx < 1 or idx >= s_len:
            out.append(None)
            continue
        cur_u = _unit_at(idx)
        hist = [
            u
            for prev_i in range(max(0, idx - 4), idx)
            if (u := _unit_at(prev_i)) is not None
        ]
        if cur_u is None or not hist:
            out.append(None)
            continue
        max_cos, _, _ = _pkg.evaluate_multilag_whitened_rut(cur_u, hist, max_rut_lag=4)
        out.append(max_cos)
    return out


@dataclass(slots=True)
class SequenceHarvest:
    """Single-sequence `48`-visit forward harvest at `anchor_positions`."""

    mlp_in_anchors: torch.Tensor        # bfloat16 [K, n_sites, D]
    resid_post_anchors: torch.Tensor    # bfloat16 [K, n_sites, D]
    expert_fires_by_anchor: list[list[tuple[int, int, list[int], list[float]]]]
    attn_spans_by_anchor: list[list[tuple[int, int, str, float]]]
    orient_entropy_by_anchor: list[float]
    opcode_margin_by_anchor: list[float | None]
    v41_lag4_cos_by_anchor: list[float | None]
    channel_by_anchor: list[str]
    emitted_token_by_anchor: list[int | None] = ()  # type: ignore[assignment]


def _parse_explicit_token_id_list(
    raw_items: Sequence[Any],
    vocab_eff: int,
    source_repr: Any,
) -> list[int]:
    if isinstance(raw_items, (str, bytes)):
        raise ValueError(f"Unsupported explicit token list in route_score_domain {source_repr!r}")
    parsed: list[int] = []
    for raw_item in raw_items:
        if isinstance(raw_item, bool):
            raise ValueError(f"Boolean token ID rejected in route_score_domain {source_repr!r}")
        tid = int(raw_item)
        if not 0 <= tid < vocab_eff or tid == 200_054:
            raise ValueError(
                f"Token ID {tid} out of valid range 0..{vocab_eff} (excluding 200054) in route_score_domain {source_repr!r}"
            )
        parsed.append(tid)
    cand = sorted(set(parsed))
    if not cand:
        raise ValueError(
            f"route_score_domain explicit token_ids requires >= 1 valid ID in 0..{vocab_eff}, got {source_repr!r}"
        )
    return cand


def _resolve_route_score_domain(
    route_score_domain: Any,
    vocab_eff: int,
) -> tuple[str, list[int] | None]:
    """Resolve `route_score_domain` (`'exo_13'` / `'exo_isa_13'`, `'exo_13_and_text'`, `'ordinary_vocab'`,
    `'full_vocab'`, `'post_sigmoid_128'`, `'tokens:1,2,3'`, or `{'token_ids': [...]}`) `1:1` with Rust `RouteScoreDomain`."""
    if route_score_domain is None:
        domain_str = "exo_13"
    elif isinstance(route_score_domain, str):
        domain_str = route_score_domain.strip().lower()
        if domain_str.startswith("tokens:"):
            parts = [p.strip() for p in domain_str[len("tokens:") :].split(",") if p.strip()]
            if not parts:
                raise ValueError(f"Empty ExplicitTokens CSV in route_score_domain {route_score_domain!r}")
            csv_ids: list[int] = []
            for part in parts:
                try:
                    csv_ids.append(int(part, 10))
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid integer token ID {part!r} in route_score_domain {route_score_domain!r}"
                    ) from exc
            return ("token_ids", _pkg._parse_explicit_token_id_list(csv_ids, vocab_eff, route_score_domain))
    elif isinstance(route_score_domain, Mapping):
        raw_ids = route_score_domain.get("token_ids")
        if raw_ids is None and "explicit_tokens" in route_score_domain:
            raw_ids = route_score_domain.get("explicit_tokens")
        if raw_ids is not None:
            if not isinstance(raw_ids, Sequence):
                raise ValueError(f"Expected sequence for token_ids in route_score_domain {route_score_domain!r}")
            return ("token_ids", _pkg._parse_explicit_token_id_list(raw_ids, vocab_eff, route_score_domain))
        domain_str = str(route_score_domain.get("kind") or route_score_domain.get("domain") or "").strip().lower()
    elif isinstance(route_score_domain, Sequence) and not isinstance(route_score_domain, (bytes, bytearray)):
        return ("token_ids", _pkg._parse_explicit_token_id_list(route_score_domain, vocab_eff, route_score_domain))
    else:
        raise ValueError(f"Unsupported route_score_domain {route_score_domain!r}")

    if domain_str in ("exo_13", "exo_isa_13", "exo_channels"):
        return ("exo_13", sorted({int(tid) for tid in _pkg._ID_TO_EXO_OP if 0 <= int(tid) < vocab_eff}))
    if domain_str in ("exo_13_and_text", "model_open"):
        cands = sorted(
            {
                int(tid)
                for tid in (*_pkg._ID_TO_EXO_OP.keys(), _pkg.TOK_CONTENT_TEXT, _pkg.TOK_INVOKE_TOOL_JSON, _pkg.TOK_END_MESSAGE)
                if 0 <= int(tid) < vocab_eff
            }
        )
        return ("exo_13_and_text", cands)
    if domain_str in ("ordinary_vocab", "natural_vocab"):
        return ("ordinary_vocab", None)
    if domain_str == "full_vocab":
        return ("full_vocab", None)
    if domain_str in ("post_sigmoid_128", "post_sigmoid128"):
        return ("post_sigmoid_128", None)
    raise ValueError(
        f"Unsupported route_score_domain {route_score_domain!r}; "
        "expected 'exo_13'/'exo_isa_13', 'exo_13_and_text', 'ordinary_vocab', 'full_vocab', "
        "'post_sigmoid_128', 'tokens:...', or {'token_ids': [...]}"
    )


def capture_sequence_48_visits_zero_hooks(
    model: torch.nn.Module,
    token_ids: Sequence[int],
    *,
    site_steps: Sequence[int],
    anchor_positions: Sequence[int],
    named_spans: Sequence[tuple[str, int, int]],
    anchor_kinds: Sequence[str] | None = None,
    topology: RecurrentLoopTopology = INKLING_2_MINI_3PASS,
    sidecar_bank: Any = None,
    active_bank: str = BASE_BANK,
    per_token_banks: Sequence[str] | None = None,
    route_score_domain: Any = "exo_13",
) -> SequenceHarvest:
    """Execute one clean `torch.no_grad()` `48`-visit forward pass via `run_48_visit_pass` with **`0` forward hooks**."""
    _pkg.assert_zero_forward_hooks(model, "capture_sequence_48_visits_zero_hooks")

    backbone = _pkg.unwrap_inkling_text_backbone(model)
    tm = backbone.text_model
    cfg = backbone.text_config
    dev = next(tm.parameters()).device
    s_len = len(token_ids)
    d_hidden = int(cfg.hidden_size)
    ordered_steps = [int(s) for s in site_steps]

    pos_list = [int(p) for p in anchor_positions]
    if not pos_list:
        empty_states = torch.empty((0, len(ordered_steps), d_hidden), dtype=torch.bfloat16)
        return _pkg.SequenceHarvest(
            mlp_in_anchors=empty_states,
            resid_post_anchors=empty_states.clone(),
            expert_fires_by_anchor=[],
            attn_spans_by_anchor=[],
            orient_entropy_by_anchor=[],
            opcode_margin_by_anchor=[],
            v41_lag4_cos_by_anchor=[],
            channel_by_anchor=[],
            emitted_token_by_anchor=[],
        )

    for p in pos_list:
        if not 0 <= p < s_len:
            raise ValueError(f"Anchor tok_idx {p} out of 0..{s_len}")
    pos_idx_cpu = torch.tensor(pos_list, dtype=torch.long)
    pos_idx_dev = pos_idx_cpu.to(dev)
    step_set = set(ordered_steps)

    if per_token_banks is not None:
        bank_spans = _pkg._coalesce_bank_spans(per_token_banks)
    elif sidecar_bank is not None and active_bank in (_pkg.BASE_BANK, "auto"):
        bank_spans = _pkg._coalesce_bank_spans(
            _pkg.resolve_phase_banks_for_tokens(token_ids, sidecar_bank=sidecar_bank)
        )
    else:
        bank_spans = [(active_bank, 0, s_len)]

    any_active_sidecar = sidecar_bank is not None and any(
        sidecar_bank.has_active_sidecar(b) for b, _, _ in bank_spans
    )

    work_cache = _pkg.create_inkling_loop_cache(cfg, device=dev)
    input_ids = torch.tensor([list(token_ids)], dtype=torch.long, device=dev)

    step_mlp_in: dict[int, torch.Tensor] = {}
    step_resid_post: dict[int, torch.Tensor] = {}
    step_router_top: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}
    global_attn_probs: dict[int, torch.Tensor] = {}
    v41_seq_hidden: torch.Tensor | None = None

    def _sidecar_hook(v_step: int, _layer_idx: int, post_mlp: torch.Tensor, z_pre: torch.Tensor) -> torch.Tensor:
        return _pkg._apply_sidecar_spans(sidecar_bank, v_step, post_mlp, z_pre, bank_spans)

    def _visit_observer(v_step: int, resid_post: torch.Tensor, trace: VisitStepTrace) -> None:
        nonlocal v41_seq_hidden
        layer_idx = trace.layer_idx
        if layer_idx in _pkg.GLOBAL_HUB_LAYERS and named_spans and trace.q_in is not None:
            lyr = tm.layers[layer_idx]
            global_attn_probs[v_step] = _pkg._compute_global_hub_probs_with_sink(
                lyr.self_attn,
                trace.q_in,
                work_cache.layers[trace.cache_layer_idx].keys,
                trace.position_ids,
                pos_idx_dev,
            )

        if v_step == _pkg.VISIT_41_COMMITMENT_IDX:
            v41_seq_hidden = resid_post[0].detach().float().cpu()

        if v_step in step_set:
            assert trace.mlp_in is not None
            assert trace.router_indices is not None and trace.router_weights is not None
            z_cpu = trace.mlp_in[0].detach().cpu().index_select(0, pos_idx_cpu).to(torch.bfloat16)
            h_cpu = resid_post[0].detach().cpu().index_select(0, pos_idx_cpu).to(torch.bfloat16)
            step_mlp_in[v_step] = z_cpu
            step_resid_post[v_step] = h_cpu
            ri_cpu = trace.router_indices.view(s_len, -1).detach().cpu().index_select(0, pos_idx_cpu)
            rw_cpu = trace.router_weights.view(s_len, -1).detach().float().cpu().index_select(0, pos_idx_cpu)
            step_router_top[v_step] = (ri_cpu, rw_cpu, layer_idx)

    embed_overlay_fn = getattr(sidecar_bank, "embed_overlay_fn", None) if sidecar_bank is not None else None
    unembed_overlay_fn = getattr(sidecar_bank, "unembed_overlay_fn", None) if sidecar_bank is not None else None

    with torch.no_grad():
        pass_out = _pkg.run_48_visit_pass(
            backbone,
            input_ids,
            cache=work_cache,
            use_cache=True,
            return_logits=False,
            post_mlp_hook=_sidecar_hook if any_active_sidecar else None,
            embed_overlay_fn=embed_overlay_fn,
            visit_observer=_visit_observer,
            capture_router_in_observer=True,
            topology=topology,
        )
        anchor_normed = pass_out.last_hidden_state[0].index_select(0, pos_idx_dev)
        anchor_logits = backbone.project_logits(anchor_normed, unembed_overlay_fn=unembed_overlay_fn)

        unpadded_vocab = int(getattr(cfg, "unpadded_vocab_size", anchor_logits.shape[-1]))
        vocab_eff = min(unpadded_vocab, int(anchor_logits.shape[-1]))
        anchor_logits = anchor_logits[:, :vocab_eff].cpu()
        log_p = _pkg.F.log_softmax(anchor_logits.double(), dim=-1)
        p = log_p.exp()
        entropies = (-(p * log_p).sum(dim=-1).clamp_min(0.0)).tolist()
        top1_ids = torch.argmax(anchor_logits, dim=-1).tolist()

        domain_mode, domain_ids = _pkg._resolve_route_score_domain(route_score_domain, vocab_eff)
        margins: list[float | None] = []
        kind_iter: Sequence[str | None] = (
            [None] * len(pos_list) if anchor_kinds is None else list(anchor_kinds)
        )
        ordinary_eff = min(_pkg.INKLING_NATURAL_VOCAB_LIMIT, vocab_eff)
        router_rw_last = step_router_top[ordered_steps[-1]][1] if ordered_steps else None
        for a_idx, (row_logits, raw_kind) in enumerate(zip(anchor_logits, kind_iter)):
            is_handoff = (
                raw_kind is None
                or _pkg.normalize_anchor_kind(raw_kind) == _pkg.AnchorKind.COT_END_HANDOFF.value
            )
            if domain_mode in ("exo_13", "exo_13_and_text") and not is_handoff:
                margins.append(None)
            elif domain_mode == "post_sigmoid_128":
                if router_rw_last is not None and int(router_rw_last.shape[-1]) >= 2:
                    rw_vals = torch.topk(router_rw_last[a_idx], k=2).values
                    margins.append(float((rw_vals[0] - rw_vals[1]).item()))
                else:
                    margins.append(0.0)
            elif domain_ids is not None:
                if len(domain_ids) >= 2:
                    op_vals = torch.topk(row_logits[domain_ids], k=2).values
                    margins.append(float((op_vals[0] - op_vals[1]).item()))
                elif vocab_eff >= 2:
                    all_vals = torch.topk(row_logits, k=2).values
                    margins.append(float((all_vals[0] - all_vals[1]).item()))
                else:
                    margins.append(0.0)
            elif domain_mode == "ordinary_vocab":
                if ordinary_eff >= 2:
                    ord_vals = torch.topk(row_logits[:ordinary_eff], k=2).values
                    margins.append(float((ord_vals[0] - ord_vals[1]).item()))
                else:
                    margins.append(0.0)
            else:
                full_row = row_logits.clone()
                if 200_054 < vocab_eff:
                    full_row[200_054] = float("-inf")
                if vocab_eff >= 2:
                    all_vals = torch.topk(full_row, k=2).values
                    margins.append(float((all_vals[0] - all_vals[1]).item()))
                else:
                    margins.append(0.0)

    _pkg.assert_zero_forward_hooks(model, "capture_sequence_48_visits_zero_hooks::exit")

    mlp_in_stacked = torch.stack([step_mlp_in[s] for s in ordered_steps], dim=1)       # [K, n_sites, D]
    resid_post_stacked = torch.stack([step_resid_post[s] for s in ordered_steps], dim=1)
    v41_cos_list = _pkg._compute_v41_whitened_lag4_cos_at_anchors(v41_seq_hidden, pos_list)

    k_anchors = len(pos_list)
    ef_by_anchor: list[list[tuple[int, int, list[int], list[float]]]] = [[] for _ in range(k_anchors)]
    for s in ordered_steps:
        ri_mat, rw_mat, l_idx = step_router_top[s]
        for ef_list, ri_row, rw_row in zip(ef_by_anchor, ri_mat, rw_mat):
            ids8, w8 = _pkg.pad_or_trim_top8(ri_row.tolist(), rw_row.tolist())
            ef_list.append((s, l_idx, ids8, w8))

    as_by_anchor: list[list[tuple[int, int, str, float]]] = [[] for _ in range(k_anchors)]
    for v_step, probs_hkt in sorted(global_attn_probs.items()):
        n_heads = int(probs_hkt.shape[0])
        for a_i, p_tok in enumerate(pos_list):
            for skind, sp_lo, sp_hi in named_spans:
                eff_hi = min(sp_hi, p_tok + 1)
                for h_id in range(n_heads):
                    mass = float(probs_hkt[h_id, a_i, sp_lo:eff_hi].sum().item()) if eff_hi > sp_lo else 0.0
                    as_by_anchor[a_i].append((v_step, h_id, skind, mass))

    channels: list[str] = []
    emitted_tokens: list[int | None] = []
    for p_tok, top1_id in zip(pos_list, top1_ids):
        cur_tid = int(token_ids[p_tok])
        nxt_tid = int(token_ids[p_tok + 1]) if p_tok + 1 < s_len else int(top1_id)
        ch = _pkg._ID_TO_CHANNEL_NAME.get(cur_tid) or _pkg._ID_TO_CHANNEL_NAME.get(nxt_tid) or "content_text"
        channels.append(ch)
        emitted_tokens.append(nxt_tid)

    return _pkg.SequenceHarvest(
        mlp_in_anchors=mlp_in_stacked,
        resid_post_anchors=resid_post_stacked,
        expert_fires_by_anchor=ef_by_anchor,
        attn_spans_by_anchor=as_by_anchor,
        orient_entropy_by_anchor=entropies,
        opcode_margin_by_anchor=margins,
        v41_lag4_cos_by_anchor=v41_cos_list,
        channel_by_anchor=channels,
        emitted_token_by_anchor=emitted_tokens,
    )
