"""D1 telemetry, clause attention and the process-wide safetensors buffer."""
from __future__ import annotations

from .. import step_batcher as _pkg

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import atexit
import threading

import torch

from worker_common.banks import LoopSiteKey


L23_CLAUSE_ATTN_QUERY_CHUNK_TOKENS: int = 16
L23_CLAUSE_ATTN_KEY_CHUNK_TOKENS: int = 1024


def _discover_semantic_spans_from_tokens(
    token_ids: list[int] | tuple[int, ...],
    explicit_clause_spans: list[tuple[int, int]],
) -> list[tuple[str, int, int]]:
    """Build `(span_kind, start_token, end_token)` spans for per-head `Global-GQA` `attn_spans`."""
    seq_len = len(token_ids)
    if explicit_clause_spans:
        named: list[tuple[str, int, int]] = []
        for idx, (lo, hi) in enumerate(explicit_clause_spans):
            if hi > lo:
                named.append((f"goal_clause_{idx}", int(lo), int(hi)))
        if named:
            return named

    #Envelope token IDs: user=200000, model=200001, tool=200003, end_msg=200010, child=200042, parent=200044
    out: list[tuple[str, int, int]] = []
    cur_role: int | None = None
    span_lo = 0
    goal_idx = 0
    for idx, raw_t in enumerate(token_ids):
        tid = int(raw_t)
        if tid in (200_000, 200_001, 200_003, 200_042, 200_044):
            cur_role = tid
            span_lo = idx
        elif tid == 200_010 and cur_role is not None:
            hi = idx + 1
            if cur_role in (200_000, 200_044):
                out.append((f"goal_clause_{goal_idx}", span_lo, hi))
                goal_idx += 1
            elif cur_role == 200_003:
                out.append(("live_traceback", span_lo, hi))
            elif cur_role == 200_001:
                out.append(("self_prev_edits", span_lo, hi))
            cur_role = None
    if not out and seq_len > 0:
        out.append(("goal_clause_0", 0, seq_len))
    return out


def _compute_per_head_global_span_mass_1tok(
    attn_mod: Any,
    q_in_1tok: torch.Tensor,
    pos_1tok: torch.Tensor,
    full_k: torch.Tensor | None,
    named_spans: list[tuple[str, int, int]],
    out_buf_hs: torch.Tensor,
    *,
    key_chunk_tokens: int | None = None,
) -> None:
    """Compute `[H_q, n_spans]` causal post-sink per-head `Global-GQA` attention mass on GPU
    with `0` `repeat_interleave` copies and `0` `.item()` / `.tolist()` host syncs."""
    if not named_spans or full_k is None:
        return
    kv_total = int(full_k.shape[2])
    if kv_total <= 0:
        return
    active_spans: list[tuple[int, int, int]] = []
    for idx, (_, tok_lo, tok_hi) in enumerate(named_spans):
        lo = max(0, min(int(tok_lo), kv_total))
        hi = max(lo, min(int(tok_hi), kv_total))
        if hi > lo:
            active_spans.append((idx, lo, hi))
    if not active_spans:
        return

    dev = q_in_1tok.device
    k_step = max(64, int(_pkg.L23_CLAUSE_ATTN_KEY_CHUNK_TOKENS if key_chunk_tokens is None else key_chunk_tokens))
    h_kv = int(full_k.shape[1])
    groups = int(getattr(attn_mod, "num_key_value_groups", 1))
    scaling = float(attn_mod.scaling)
    q_states = attn_mod.q_proj(q_in_1tok, pos_1tok)  # [1, H_q, 1, d_h]
    h_q = int(q_states.shape[1])
    d_h = int(q_states.shape[3])
    q_grouped = (q_states[0].float() * scaling).reshape(h_kv, groups, d_h)

    lse_den = attn_mod.sink_proj(q_in_1tok).transpose(1, 2)[0, :, 0].float().to(dtype=_pkg.torch.float64)  # [H_q]
    span_log_num = _pkg.torch.full(
        (len(active_spans), h_q), float("-inf"), dtype=_pkg.torch.float64, device=dev
    )
    rpb = getattr(attn_mod, "relative_position_bias", None)
    can_fast_rpb = (
        rpb is not None and hasattr(rpb, "linear") and hasattr(rpb, "norm") and hasattr(rpb, "proj")
    )
    rel_table: torch.Tensor | None = None
    rel_ext = 0
    if can_fast_rpb:
        rel_states = rpb.norm(rpb.linear(q_in_1tok).view(1, 1, h_q, -1), pos_1tok)
        rel_table = (rel_states @ rpb.proj).transpose(1, 2)[0, :, 0, :].float()  # [H_q, rel_ext]
        rel_ext = int(rel_table.shape[-1])

    for k_lo in range(0, kv_total, k_step):
        k_hi = min(k_lo + k_step, kv_total)
        k_c = k_hi - k_lo
        k_chunk_t = full_k[0, :, k_lo:k_hi, :].float().transpose(1, 2)
        scores = _pkg.torch.bmm(q_grouped, k_chunk_t).reshape(h_q, k_c)
        kv_pos_chunk = _pkg.torch.arange(k_lo, k_hi, device=dev, dtype=pos_1tok.dtype)
        rel_dist = pos_1tok[0, 0] - kv_pos_chunk  # [k_c]
        if rel_table is not None and rel_ext > 0:
            in_range = (rel_dist >= 0) & (rel_dist < rel_ext)
            pos_bias = rel_table[:, rel_dist.clamp(0, rel_ext - 1)] * in_range.unsqueeze(0).float()
        else:
            pos_bias = attn_mod.relative_position_bias(q_in_1tok, rel_dist.unsqueeze(0), pos_1tok)[0, :, 0, :].float()
        scores = (scores + pos_bias).masked_fill((rel_dist < 0).unsqueeze(0), float("-inf"))
        scores_f64 = scores.to(dtype=_pkg.torch.float64)
        lse_den = _pkg.torch.logaddexp(lse_den, _pkg.torch.logsumexp(scores_f64, dim=-1))
        for s_i, (_, lo, hi) in enumerate(active_spans):
            ov_lo = max(lo, k_lo) - k_lo
            ov_hi = min(hi, k_hi) - k_lo
            if ov_hi > ov_lo:
                span_log_num[s_i] = _pkg.torch.logaddexp(
                    span_log_num[s_i],
                    _pkg.torch.logsumexp(scores_f64[:, ov_lo:ov_hi], dim=-1),
                )

    masses = _pkg.torch.where(
        _pkg.torch.isfinite(span_log_num),
        _pkg.torch.exp(span_log_num - lse_den.unsqueeze(0)),
        0.0,
    ).to(dtype=_pkg.torch.float32)  # [n_active, H_q]
    for s_i, (orig_idx, _, _) in enumerate(active_spans):
        out_buf_hs[:, orig_idx].copy_(masses[s_i])


def _compute_13_opcode_margin_and_map(
    logits_1d: torch.Tensor | None,
    exo_channel_token_ids: dict[str, int],
) -> tuple[float | None, dict[str, float]]:
    """Compute `13`-opcode `opcode_margin_logits` (`top1 - top2`) + full `13`-opcode logit map."""
    if logits_1d is None:
        return None, {}
    v_len = int(logits_1d.shape[-1])
    valid_items = sorted(
        ((ch, int(tid)) for ch, tid in exo_channel_token_ids.items() if 0 <= int(tid) < v_len),
        key=lambda kv: kv[1],
    )
    if not valid_items:
        return None, {}
    tids = [tid for _, tid in valid_items]
    vals_cpu = logits_1d.detach().float()[tids].cpu().tolist()
    op_map = {ch: float(val) for (ch, _), val in zip(valid_items, vals_cpu)}
    if len(vals_cpu) >= 2:
        s_vals = sorted((float(v) for v in vals_cpu), reverse=True)
        return float(s_vals[0] - s_vals[1]), op_map
    return 0.0, op_map


@dataclass(slots=True)
class _CapturedAnchorPayload:
    mlp_in_bf16: torch.Tensor
    resid_post_bf16: torch.Tensor
    router_ids_i32: torch.Tensor | None = None      # [n_sites, 8]
    router_weights_f32: torch.Tensor | None = None  # [n_sites, 8]
    global_attn_f32: torch.Tensor | None = None     # [n_global_visits, H_q, n_spans]
    global_visits: tuple[int, ...] = ()
    named_spans: tuple[tuple[str, int, int], ...] = ()
    opcode_margin_logits: float | None = None
    tok_idx: int | None = None
    emitted_token_id: int | None = None


def _materialize_anchor_d1_telemetry(
    *,
    present_kinds: list[str],
    base_aid: int,
    captured_by_kind: dict[str, _CapturedAnchorPayload],
    anchor_site_steps: list[int],
    topology: Any,
    handoff_opcode_margin: float | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, float | None]]:
    """Convert GPU-captured router top-8 and Global-GQA per-head attention buffers into D1 records."""
    expert_fires_rows: list[dict[str, Any]] = []
    attn_spans_rows: list[dict[str, Any]] = []
    margin_by_kind: dict[str, float | None] = {}

    for idx_k, kind in enumerate(present_kinds):
        aid = int(base_aid + idx_k)
        cap = captured_by_kind[kind]
        eff_margin = (
            cap.opcode_margin_logits
            if cap.opcode_margin_logits is not None
            else (handoff_opcode_margin if kind == _pkg.AnchorKind.COT_END_HANDOFF.value else None)
        )
        margin_by_kind[kind] = eff_margin

        if cap.router_ids_i32 is not None and cap.router_weights_f32 is not None:
            r_ids_cpu = cap.router_ids_i32.detach().to(device="cpu").tolist()
            r_w_cpu = cap.router_weights_f32.detach().to(device="cpu").tolist()
            for s_pos, v_step in enumerate(anchor_site_steps):
                coord = _pkg.visit_step_to_coord(int(v_step), topology)
                ids_row = [min(255, max(0, int(x))) for x in r_ids_cpu[s_pos][:8]]
                w_row = [float(w) for w in r_w_cpu[s_pos][:8]]
                while len(ids_row) < 8:
                    ids_row.append(255)
                    w_row.append(0.0)
                expert_fires_rows.append(
                    {
                        "anchor_id": aid,
                        "anchor_kind": kind,
                        "visit_idx": int(v_step),
                        "layer": int(coord.layer),
                        "top8_ids": ids_row,
                        "top8_weights": w_row,
                    }
                )

        if cap.global_attn_f32 is not None and cap.global_visits and cap.named_spans:
            ga_cpu = cap.global_attn_f32.detach().to(device="cpu").tolist()
            for g_i, v_step in enumerate(cap.global_visits):
                head_mat = ga_cpu[g_i]
                for h_id, span_masses in enumerate(head_mat):
                    for sp_i, (skind, _, _) in enumerate(cap.named_spans):
                        attn_spans_rows.append(
                            {
                                "anchor_id": aid,
                                "anchor_kind": kind,
                                "visit_idx": int(v_step),
                                "head_id": int(h_id),
                                "span_kind": str(skind),
                                "attn_mass": float(span_masses[sp_i]),
                            }
                        )

    return expert_fires_rows, attn_spans_rows, margin_by_kind


def parse_clause_token_spans(raw_spans: Any) -> list[tuple[int, int]]:
    """Parse `clause_token_spans: Vec<(usize, usize)>` from wire JSON."""
    if not raw_spans:
        return []
    if not isinstance(raw_spans, (list, tuple)):
        raise ValueError("clause_token_spans must be a list of [tok_lo, tok_hi] pairs")
    out: list[tuple[int, int]] = []
    for item in raw_spans:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            lo, hi = int(item[0]), int(item[1])
        elif isinstance(item, dict) and "start_token" in item and "end_token" in item:
            lo, hi = int(item["start_token"]), int(item["end_token"])
        else:
            raise ValueError(f"Invalid clause_token_spans entry: {item!r}")
        if lo < 0 or hi < lo:
            raise ValueError(f"Invalid clause_token_spans bounds ({lo}, {hi})")
        out.append((lo, hi))
    return out


def compute_l23_post_sink_clause_mass_step(
    attn_mod: Any,
    q_in: torch.Tensor,
    pos_ids: torch.Tensor,
    full_k: torch.Tensor,
    clause_spans: list[tuple[int, int]],
    accum: list[float] | torch.Tensor,
    *,
    query_chunk_tokens: int | None = None,
    key_chunk_tokens: int | None = None,
) -> None:
    """Accumulate post-sink `L23` (`visit 47`) attention mass summed across heads and query tokens
    onto each `(tok_lo, tok_hi)` span using grouped `[H_kv, groups * q_c, d_h]` `bmm` (`0`
    `repeat_interleave` copies), bounded `key_chunk_tokens` (`O(1)` memory), and online `fp64`
    `logaddexp` (`0` `.item()` host syncs when `accum` is a GPU `torch.Tensor`)."""
    if not clause_spans or full_k is None:
        return
    q_len = int(q_in.shape[1])
    kv_total = int(full_k.shape[2])
    if q_len <= 0 or kv_total <= 0:
        return

    active_spans: list[tuple[int, int, int]] = []
    for idx, (tok_lo, tok_hi) in enumerate(clause_spans):
        lo = max(0, min(int(tok_lo), kv_total))
        hi = max(lo, min(int(tok_hi), kv_total))
        if hi > lo:
            active_spans.append((idx, lo, hi))
    if not active_spans:
        return

    dev = q_in.device
    step_sz = max(1, int(_pkg.L23_CLAUSE_ATTN_QUERY_CHUNK_TOKENS if query_chunk_tokens is None else query_chunk_tokens))
    k_step = max(64, int(_pkg.L23_CLAUSE_ATTN_KEY_CHUNK_TOKENS if key_chunk_tokens is None else key_chunk_tokens))
    h_kv = int(full_k.shape[1])
    groups = int(getattr(attn_mod, "num_key_value_groups", 1))
    scaling = float(attn_mod.scaling)
    rpb = getattr(attn_mod, "relative_position_bias", None)
    can_fast_rpb = (
        rpb is not None
        and hasattr(rpb, "linear")
        and hasattr(rpb, "norm")
        and hasattr(rpb, "proj")
    )

    for q_lo in range(0, q_len, step_sz):
        q_hi = min(q_lo + step_sz, q_len)
        q_c = q_hi - q_lo
        q_chunk = q_in[:, q_lo:q_hi, :]
        pos_chunk = pos_ids[:, q_lo:q_hi]
        q_states = attn_mod.q_proj(q_chunk, pos_chunk)  # [1, H_q, q_c, d_h]
        h_q = int(q_states.shape[1])
        d_h = int(q_states.shape[3])
        q_grouped = (q_states[0].float() * scaling).reshape(h_kv, groups * q_c, d_h)

        lse_den = attn_mod.sink_proj(q_chunk).transpose(1, 2)[0].float().to(dtype=_pkg.torch.float64)
        span_log_num = _pkg.torch.full(
            (len(active_spans), h_q, q_c), float("-inf"), dtype=_pkg.torch.float64, device=dev
        )

        rel_table: torch.Tensor | None = None
        rel_ext = 0
        q_row: torch.Tensor | None = None
        if can_fast_rpb:
            rel_states = rpb.norm(rpb.linear(q_chunk).view(1, q_c, h_q, -1), pos_chunk)
            rel_table = (rel_states @ rpb.proj).transpose(1, 2)[0].float()
            rel_ext = int(rel_table.shape[-1])
            q_row = _pkg.torch.arange(q_c, device=dev)[:, None]

        for k_lo in range(0, kv_total, k_step):
            k_hi = min(k_lo + k_step, kv_total)
            k_c = k_hi - k_lo
            k_chunk_t = full_k[0, :, k_lo:k_hi, :].float().transpose(1, 2)  # [H_kv, d_h, k_c]
            scores = _pkg.torch.bmm(q_grouped, k_chunk_t).reshape(h_q, q_c, k_c)
            kv_pos_chunk = _pkg.torch.arange(k_lo, k_hi, device=dev, dtype=pos_ids.dtype)
            rel_dist = pos_chunk[0][:, None] - kv_pos_chunk[None, :]
            if rel_table is not None and q_row is not None and rel_ext > 0:
                in_range = (rel_dist >= 0) & (rel_dist < rel_ext)
                pos_bias = (
                    rel_table[:, q_row, rel_dist.clamp(0, rel_ext - 1)]
                    * in_range.unsqueeze(0).float()
                )
            else:
                pos_bias = attn_mod.relative_position_bias(q_chunk, rel_dist, pos_chunk)[0].float()
            scores = (scores + pos_bias).masked_fill((rel_dist < 0)[None, :, :], float("-inf"))
            scores_f64 = scores.to(dtype=_pkg.torch.float64)
            lse_den = _pkg.torch.logaddexp(lse_den, _pkg.torch.logsumexp(scores_f64, dim=-1))

            for s_i, (_, lo, hi) in enumerate(active_spans):
                ov_lo = max(lo, k_lo) - k_lo
                ov_hi = min(hi, k_hi) - k_lo
                if ov_hi > ov_lo:
                    span_log_num[s_i] = _pkg.torch.logaddexp(
                        span_log_num[s_i],
                        _pkg.torch.logsumexp(scores_f64[:, :, ov_lo:ov_hi], dim=-1),
                    )

        masses = _pkg.torch.where(
            _pkg.torch.isfinite(span_log_num),
            _pkg.torch.exp(span_log_num - lse_den.unsqueeze(0)),
            0.0,
        ).sum(dim=(1, 2))
        if isinstance(accum, _pkg.torch.Tensor):
            for s_i, (orig_idx, _, _) in enumerate(active_spans):
                accum[orig_idx : orig_idx + 1].add_(masses[s_i : s_i + 1])
        else:
            masses_cpu = masses.to(device="cpu").tolist()
            for s_i, (orig_idx, _, _) in enumerate(active_spans):
                accum[orig_idx] += float(masses_cpu[s_i])


STATES_SAFETENSORS_CACHE_CAP: int = 4


_STATES_SAFETENSORS_LOCK = threading.Lock()


@dataclass(slots=True)
class _StatesStreamBuffer:
    n_rows: int
    n_sites: int
    d_model: int
    site_visits_i16: torch.Tensor
    z_bytes: bytearray
    h_bytes: bytearray
    extra_tensors: dict[str, torch.Tensor] = field(default_factory=dict)
    metadata: dict[str, str] = field(default_factory=dict)
    dirty: bool = False
    file_sig: tuple[int, int] | None = None


_STATES_SAFETENSORS_CACHE: OrderedDict[Path, _StatesStreamBuffer] = OrderedDict()


def _stat_file_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (int(st.st_size), int(st.st_mtime_ns))


def _tensor_raw_bytes(t_cpu: torch.Tensor) -> bytes:
    return t_cpu.contiguous().view(_pkg.torch.uint8).numpy().tobytes()


def _save_turn_state_tensors(
    out_path: Path,
    tensors: dict[str, torch.Tensor],
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    from safetensors.torch import save_file

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{_pkg.os.getpid()}.{_pkg.threading.get_ident()}")
    try:
        save_file(tensors, str(tmp_path), metadata=metadata if metadata else None)
        _pkg.os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _write_states_buffer_to_disk(out_path: Path, buf: _StatesStreamBuffer) -> None:
    shape = (buf.n_rows, buf.n_sites, buf.d_model)

    def tensor_view(raw: bytearray) -> torch.Tensor:
        if not raw:
            return _pkg.torch.empty(shape, dtype=_pkg.torch.bfloat16)
        return _pkg.torch.frombuffer(raw, dtype=_pkg.torch.bfloat16).reshape(shape)

    tensors_out: dict[str, torch.Tensor] = dict(buf.extra_tensors)
    tensors_out["mlp_in"] = tensor_view(buf.z_bytes)
    tensors_out["resid_post"] = tensor_view(buf.h_bytes)
    tensors_out["site_visits"] = buf.site_visits_i16
    _pkg._save_turn_state_tensors(out_path, tensors_out, metadata=buf.metadata)
    buf.dirty = False
    buf.file_sig = _pkg._stat_file_sig(out_path)


def _parse_metadata_site_visits(raw_meta: dict[str, str]) -> torch.Tensor | None:
    for key in ("site_visits", "site_steps"):
        raw_val = raw_meta.get(key)
        if not raw_val:
            continue
        try:
            parsed = _pkg.json.loads(raw_val)
            if isinstance(parsed, list) and parsed:
                return _pkg.torch.tensor([int(x) for x in parsed], dtype=_pkg.torch.int16).contiguous()
        except Exception:
            continue
    return None


def _load_states_buffer_from_disk(out_path: Path, fallback_sv: torch.Tensor) -> _StatesStreamBuffer:
    from safetensors import safe_open

    with safe_open(str(out_path), framework="pt", device="cpu") as reader:
        keys = set(reader.keys())
        raw_meta = dict(reader.metadata() or {})
        if "mlp_in" not in keys or "resid_post" not in keys:
            raise ValueError(f"Existing states.safetensors missing 'mlp_in'/'resid_post': {out_path}")
        old_z = reader.get_tensor("mlp_in").to(dtype=_pkg.torch.bfloat16).contiguous()
        old_h = reader.get_tensor("resid_post").to(dtype=_pkg.torch.bfloat16).contiguous()
        if old_z.ndim != 3 or old_h.shape != old_z.shape:
            raise ValueError(
                f"Existing states.safetensors invalid shapes mlp_in={tuple(old_z.shape)} resid_post={tuple(old_h.shape)}"
            )
        if "h_final" in keys:
            hf = reader.get_tensor("h_final")
            if int(hf.numel()) > 0 and int(old_z.shape[0]) > 0:
                raise ValueError(
                    f"Cannot append un-finalized turn anchors onto states.safetensors with existing h_final "
                    f"{tuple(hf.shape)}: {out_path}"
                )
        extra_tensors: dict[str, torch.Tensor] = {}
        for k_name in sorted(keys):
            if k_name in ("mlp_in", "resid_post", "site_visits", "h_final"):
                continue
            extra_tensors[k_name] = reader.get_tensor(k_name).contiguous()
        if "site_visits" in keys:
            sv_t = reader.get_tensor("site_visits").to(dtype=_pkg.torch.int16).contiguous()
        elif (meta_sv := _pkg._parse_metadata_site_visits(raw_meta)) is not None and int(meta_sv.numel()) == int(old_z.shape[1]):
            sv_t = meta_sv
        else:
            sv_t = fallback_sv.to(dtype=_pkg.torch.int16).contiguous()
    return _pkg._StatesStreamBuffer(
        n_rows=int(old_z.shape[0]),
        n_sites=int(old_z.shape[1]),
        d_model=int(old_z.shape[2]),
        site_visits_i16=sv_t,
        z_bytes=bytearray(_pkg._tensor_raw_bytes(old_z)),
        h_bytes=bytearray(_pkg._tensor_raw_bytes(old_h)),
        extra_tensors=extra_tensors,
        metadata=raw_meta,
        dirty=False,
        file_sig=_pkg._stat_file_sig(out_path),
    )


def flush_turn_anchor_states_safetensors(out_path: Path | str | None = None) -> None:
    """Flush one or all buffered `states.safetensors` slabs atomically to disk and evict flushed slabs."""
    with _pkg._STATES_SAFETENSORS_LOCK:
        if out_path is not None:
            key = _pkg.Path(out_path).resolve()
            buf = _pkg._STATES_SAFETENSORS_CACHE.pop(key, None)
            if buf is not None and buf.dirty:
                _pkg._write_states_buffer_to_disk(key, buf)
            return
        for key, buf in list(_pkg._STATES_SAFETENSORS_CACHE.items()):
            if buf.dirty:
                _pkg._write_states_buffer_to_disk(key, buf)
        _pkg._STATES_SAFETENSORS_CACHE.clear()


def clear_turn_anchor_states_cache(*, flush_dirty: bool = True) -> None:
    """Flush any dirty staging buffers and clear the in-process `states.safetensors` cache."""
    if flush_dirty:
        _pkg.flush_turn_anchor_states_safetensors(None)
    with _pkg._STATES_SAFETENSORS_LOCK:
        _pkg._STATES_SAFETENSORS_CACHE.clear()


atexit.register(lambda: _pkg.flush_turn_anchor_states_safetensors())


def resolve_anchor_site_steps(
    states_safetensors_out: Path | None,
    capture_sites: list[LoopSiteKey],
    total_visit_steps: int,
    topology: Any,
) -> list[int]:
    """Resolve `site_visits` indices for `states.safetensors` via in-memory cache or header-only `safe_open`."""
    from safetensors import safe_open

    if states_safetensors_out is not None:
        resolved_p = _pkg.Path(states_safetensors_out).resolve()
        with _pkg._STATES_SAFETENSORS_LOCK:
            cached = _pkg._STATES_SAFETENSORS_CACHE.get(resolved_p)
            if cached is not None and (cached.dirty or _pkg._stat_file_sig(resolved_p) == cached.file_sig):
                return [int(x) for x in cached.site_visits_i16.tolist()]
        if resolved_p.is_file():
            with safe_open(str(resolved_p), framework="pt", device="cpu") as reader:
                keys = set(reader.keys())
                if "site_visits" in keys:
                    return [int(x) for x in reader.get_tensor("site_visits").tolist()]
                meta_sv = _pkg._parse_metadata_site_visits(dict(reader.metadata() or {}))
                if meta_sv is not None:
                    return [int(x) for x in meta_sv.tolist()]
                if "mlp_in" in keys:
                    shp = reader.get_slice("mlp_in").get_shape()
                    if len(shp) == 3 and int(shp[1]) == total_visit_steps:
                        return list(range(total_visit_steps))
    if capture_sites:
        seen: list[int] = []
        for coord in capture_sites:
            vs = _pkg.coord_to_visit_step(coord, topology)
            if vs not in seen:
                seen.append(vs)
        return seen
    return list(range(total_visit_steps))


from ..captured_lm_head import merge_captured_lm_head_into_extra


def append_turn_anchor_states_safetensors(
    out_path: Path,
    mlp_in_rows: list[torch.Tensor],
    resid_post_rows: list[torch.Tensor],
    site_steps: list[int],
    *,
    captured_lm_head_token_ids: torch.Tensor | None = None,
    captured_lm_head_rows: torch.Tensor | None = None,
    flush: bool = True,
) -> int:
    """Append `[K, n_sites, D]` `bfloat16` `mlp_in` (`z`) and `resid_post` (`h`) into `states.safetensors`
    via an in-process raw-byte slab (`0` `load_file` disk re-reads, `0` `torch.cat` copies), returning
    the starting `anchor_id` (`0`-based `int64`, `D1`/`D5`)."""
    if not mlp_in_rows or len(mlp_in_rows) != len(resid_post_rows):
        raise ValueError("mlp_in_rows and resid_post_rows must be non-empty and equal length")

    new_z = _pkg.torch.stack([t.detach().to(device="cpu", dtype=_pkg.torch.bfloat16) for t in mlp_in_rows], dim=0).contiguous()
    new_h = _pkg.torch.stack([t.detach().to(device="cpu", dtype=_pkg.torch.bfloat16) for t in resid_post_rows], dim=0).contiguous()
    if new_z.ndim != 3 or new_h.shape != new_z.shape:
        raise ValueError(f"Invalid anchor tensor shapes mlp_in={tuple(new_z.shape)} resid_post={tuple(new_h.shape)}")
    k_new, n_sites, d_model = int(new_z.shape[0]), int(new_z.shape[1]), int(new_z.shape[2])
    if n_sites != len(site_steps):
        raise ValueError("site_steps must describe every captured site")
    site_visits_t = _pkg.torch.tensor([int(s) for s in site_steps], dtype=_pkg.torch.int16).contiguous()
    new_z_bytes = _pkg._tensor_raw_bytes(new_z)
    new_h_bytes = _pkg._tensor_raw_bytes(new_h)

    resolved_path = _pkg.Path(out_path).resolve()
    with _pkg._STATES_SAFETENSORS_LOCK:
        buf = _pkg._STATES_SAFETENSORS_CACHE.get(resolved_path)
        cur_sig = _pkg._stat_file_sig(resolved_path)
        if buf is not None and not buf.dirty and cur_sig != buf.file_sig:
            _pkg._STATES_SAFETENSORS_CACHE.pop(resolved_path, None)
            buf = None

        if buf is None:
            if cur_sig is not None and resolved_path.is_file():
                buf = _pkg._load_states_buffer_from_disk(resolved_path, site_visits_t)
            else:
                buf = _pkg._StatesStreamBuffer(
                    n_rows=0,
                    n_sites=n_sites,
                    d_model=d_model,
                    site_visits_i16=site_visits_t,
                    z_bytes=bytearray(),
                    h_bytes=bytearray(),
                    dirty=False,
                    file_sig=None,
                )

        if (buf.n_sites, buf.d_model) != (n_sites, d_model):
            raise ValueError(
                f"Existing states.safetensors shape ({buf.n_rows}, {buf.n_sites}, {buf.d_model}) "
                f"incompatible with append {tuple(new_z.shape)}"
            )

        if not _pkg.torch.equal(site_visits_t, buf.site_visits_i16):
            raise ValueError("site_visits order differs from existing states.safetensors")

        merge_captured_lm_head_into_extra(
            buf.extra_tensors, captured_lm_head_token_ids, captured_lm_head_rows, d_model
        )

        base_id = buf.n_rows
        buf.z_bytes.extend(new_z_bytes)
        buf.h_bytes.extend(new_h_bytes)
        buf.n_rows += k_new
        buf.dirty = True

        _pkg._STATES_SAFETENSORS_CACHE[resolved_path] = buf
        _pkg._STATES_SAFETENSORS_CACHE.move_to_end(resolved_path)
        while len(_pkg._STATES_SAFETENSORS_CACHE) > _pkg.STATES_SAFETENSORS_CACHE_CAP:
            evict_path, evict_buf = _pkg._STATES_SAFETENSORS_CACHE.popitem(last=False)
            if evict_buf.dirty:
                _pkg._write_states_buffer_to_disk(evict_path, evict_buf)

        if flush:
            _pkg._write_states_buffer_to_disk(resolved_path, buf)
    return base_id


def write_turn_anchor_states_blob_file(
    out_path: Path,
    mlp_in_rows: list[torch.Tensor],
    resid_post_rows: list[torch.Tensor],
    site_steps: list[int],
    *,
    captured_lm_head_token_ids: torch.Tensor | None = None,
    captured_lm_head_rows: torch.Tensor | None = None,
) -> Path:
    """Write a standalone `[K, n_sites, D]` `bfloat16` `states.safetensors` file without polluting
    the append-stream `_STATES_SAFETENSORS_CACHE`."""
    if not mlp_in_rows or len(mlp_in_rows) != len(resid_post_rows):
        raise ValueError("mlp_in_rows and resid_post_rows must be non-empty and equal length")
    new_z = _pkg.torch.stack([t.detach().to(device="cpu", dtype=_pkg.torch.bfloat16) for t in mlp_in_rows], dim=0).contiguous()
    new_h = _pkg.torch.stack([t.detach().to(device="cpu", dtype=_pkg.torch.bfloat16) for t in resid_post_rows], dim=0).contiguous()
    if new_z.ndim != 3 or new_h.shape != new_z.shape:
        raise ValueError(f"Invalid anchor tensor shapes mlp_in={tuple(new_z.shape)} resid_post={tuple(new_h.shape)}")
    if new_z.shape[1] != len(site_steps):
        raise ValueError("site_steps must describe every captured site")
    tensors_out: dict[str, torch.Tensor] = {
        "mlp_in": new_z,
        "resid_post": new_h,
        "site_visits": _pkg.torch.tensor(site_steps, dtype=_pkg.torch.int16),
    }
    merge_captured_lm_head_into_extra(
        tensors_out, captured_lm_head_token_ids, captured_lm_head_rows, int(new_z.shape[2])
    )
    _pkg._save_turn_state_tensors(_pkg.Path(out_path), tensors_out)
    return _pkg.Path(out_path)
