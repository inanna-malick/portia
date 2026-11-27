"""Subblock-Split `ContinuousStepBatcher` (`[B, 1, D]`) and concurrent Option-C `4`-beat
`GenerateSpanBatch` scheduler (`SHELF.md §2.4`, `ADR-06`, `ADR-10`, `D1`, `D4`, `D5`).

Executes `1` shared `[B, 1, D]` batched pass through `embed_tokens`, `BlockAttnRes`, `MessageGate`,
`RMSNorm`, `128`-expert `SparseMoeBlock` + `SidecarMoEWrapper`, and `lm_head`, while stepping each
slot `b`'s `self_attn` (`SwaRingAttention` / `SplitLseGlobalAttention`) and `ShortConv` against its
own unpadded `bsz = 1, q_len = 1` `slot_b.cache`.
"""
from __future__ import annotations

import atexit
from collections import OrderedDict, deque
from collections.abc import Generator, Iterator
from contextlib import contextmanager, suppress
import copy
from dataclasses import dataclass, field
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import struct
import threading
from typing import Any

import torch
import torch.nn.functional as F

from worker_common.banks import (
    BASE_BANK,
    ORIENT_TRUNK_BANK,
    AnchorKind,
    LoopSiteKey,
    _normalize_kv_slot_id,
    coord_to_visit_step,
    visit_step_to_coord,
)
from worker_common.inkling_loop_pass import (
    LayerVisitResult,
    VISIT_41_COMMITMENT_IDX,
    VisitCallContext,
    execute_visit_subblocks,
    run_48_visit_pass,
    upgrade_inkling_cache_inplace,
)
from worker_common.utf8_stream import IncrementalUtf8Decoder

from ..deflation import DEFAULT_MAX_RUT_LAG, EMPIRICAL_OUTLIER_COORDS
from ..kv_snapshots import (
    capture_tip_crop_checkpoint,
    create_inkling_loop_cache,
    crop_tip_exact,
    enforce_no_record_past,
)
from ..sidecar_banks import SidecarMoEWrapper, sidecars_share_identical_pack
from .gpu_deflator import (
    DEFAULT_DEFLATOR_STEM_TOKENS,
    GpuVisit41DeflationStepper,
    append_cgs2_orthonormal_column,
    save_deflation_basis_safetensors,
)
from .radix_siblings import SharedPrefixRadixBranchCache

L23_CLAUSE_ATTN_QUERY_CHUNK_TOKENS: int = 16
L23_CLAUSE_ATTN_KEY_CHUNK_TOKENS: int = 1024
STATES_SAFETENSORS_CACHE_CAP: int = 4
MAX_DEFLATED_SIBLINGS: int = 8
MAX_DEFLATED_SIBLING_STEM_TOKENS: int = 256
DEFAULT_DEFLATED_SIBLING_GAMMA: float = 1.0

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


def compute_lane_basis_sha256(rows: Any) -> str:
    """Compute canonical lowercase SHA-256 hex over `[r, D]` `float32` basis rows (`-0.0 -> +0.0`),
    matching `portia_core::compute_lane_basis_sha256` bit-for-bit (`B1`)."""
    if isinstance(rows, torch.Tensor):
        if rows.numel() == 0:
            n_rows = int(rows.shape[0]) if rows.ndim >= 1 else 0
            width = int(rows.shape[1]) if rows.ndim >= 2 and n_rows > 0 else 0
            return hashlib.sha256(struct.pack("<QQ", n_rows, width)).hexdigest()
        t_f32 = rows.detach().to(device="cpu", dtype=torch.float32).contiguous()
    elif not rows:
        return hashlib.sha256(struct.pack("<QQ", 0, 0)).hexdigest()
    else:
        t_f32 = torch.tensor(rows, dtype=torch.float32)
    if t_f32.ndim != 2 or int(t_f32.shape[0]) == 0:
        return hashlib.sha256(struct.pack("<QQ", 0, 0)).hexdigest()
    n_rows, width = int(t_f32.shape[0]), int(t_f32.shape[1])
    clean = torch.where(t_f32 == 0.0, torch.zeros_like(t_f32), t_f32).contiguous()
    vals = clean.reshape(-1).tolist()
    payload = struct.pack("<QQ", n_rows, width) + struct.pack(f"<{len(vals)}f", *vals)
    return hashlib.sha256(payload).hexdigest()


_STATES_SAFETENSORS_CACHE: OrderedDict[Path, _StatesStreamBuffer] = OrderedDict()

_CANONICAL_ANCHOR_KINDS: dict[str, str] = {
    AnchorKind.TURN_OPEN_THINK.value: AnchorKind.TURN_OPEN_THINK.value,
    AnchorKind.COT_MID_REALIZATION.value: AnchorKind.COT_MID_REALIZATION.value,
    AnchorKind.COT_END_HANDOFF.value: AnchorKind.COT_END_HANDOFF.value,
    AnchorKind.CODE_FENCE_HINGE.value: AnchorKind.CODE_FENCE_HINGE.value,
    AnchorKind.POST_PROBE_DIGEST.value: AnchorKind.POST_PROBE_DIGEST.value,
    "post_probe_turn": AnchorKind.POST_PROBE_DIGEST.value,
}


def normalize_anchor_kind(raw_kind: Any) -> str:
    key = str(raw_kind).strip().lower()
    if key not in _CANONICAL_ANCHOR_KINDS:
        raise ValueError(f"Unsupported ExoAnchorKind {raw_kind!r}")
    return _CANONICAL_ANCHOR_KINDS[key]


_TURN_EFFORT_PRESETS: dict[str, float] = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.7,
    "high": 0.9,
    "xhigh": 0.99,
    "xhigh099": 0.99,
}


def _parse_optional_turn_effort(raw_effort: Any) -> float | None:
    """Parse optional `req['effort']` (`MilliScalar` `0..999` or float `0.0..0.999`, `S3 P0-3`)."""
    if raw_effort is None:
        return None
    if isinstance(raw_effort, bool):
        raise ValueError(f"Invalid boolean effort {raw_effort!r}")
    if isinstance(raw_effort, dict):
        if "milli" in raw_effort:
            raw_effort = raw_effort["milli"]
        elif "value" in raw_effort:
            raw_effort = raw_effort["value"]
    if isinstance(raw_effort, int):
        if 0 <= raw_effort <= 999:
            return float(raw_effort) / 1000.0
        raise ValueError(f"MilliScalar integer effort {raw_effort} out of 0..999")
    if isinstance(raw_effort, float):
        if not math.isfinite(raw_effort):
            raise ValueError(f"Non-finite effort {raw_effort!r}")
        if 0.0 <= raw_effort < 1.0:
            return float(raw_effort)
        if 1.0 <= raw_effort <= 999.0 and raw_effort.is_integer():
            return float(raw_effort) / 1000.0
        raise ValueError(f"Float effort {raw_effort} must lie in [0.0, 1.0)")
    if isinstance(raw_effort, str):
        key = raw_effort.strip().lower()
        if key in _TURN_EFFORT_PRESETS:
            return _TURN_EFFORT_PRESETS[key]
        if key.isdigit():
            iv = int(key)
            if 0 <= iv <= 999:
                return float(iv) / 1000.0
        fv = float(key)
        if not math.isfinite(fv) or not 0.0 <= fv < 1.0:
            raise ValueError(f"String effort {raw_effort!r} must parse into [0.0, 1.0)")
        return fv
    raise ValueError(f"Unsupported effort value {raw_effort!r}")


@contextmanager
def _slot_lease_guard(eng: Any, slot: Any, slot_id: str, *, op_name: str) -> Iterator[None]:
    """Enter `SlotPhase.LEASED`, poison on any unwind, and verify token/KV parity on commit."""
    if hasattr(eng, "_begin_slot_lease"):
        eng._begin_slot_lease(slot, slot_id)
    try:
        yield
        if hasattr(eng, "_commit_slot_lease"):
            eng._commit_slot_lease(slot, slot_id)
    except BaseException as exc:
        reason = f"{op_name} failed: {exc}"
        if hasattr(eng, "_poison_slot"):
            eng._poison_slot(slot, reason)
        elif hasattr(slot, "mark_poisoned"):
            slot.mark_poisoned(reason)
        raise


def _make_seeded_generator(seed_u64: int, device: torch.device) -> torch.Generator:
    """Create a `torch.Generator` seeded with `(seed_u64 % 2^64)`."""
    masked = int(seed_u64) % (1 << 64)
    try:
        gen = torch.Generator(device=device)
    except RuntimeError:
        gen = torch.Generator(device="cpu")
    gen.manual_seed(masked)
    return gen


def _make_lookahead_generator(seed: Any, device: torch.device) -> torch.Generator | None:
    """Isolate Beat-2 lookahead RNG as `(seed + 503) % 2^64` so lookahead never perturbs main RNG."""
    if seed is None:
        return None
    return _make_seeded_generator((int(seed) + 503) % (1 << 64), device)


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
    key_chunk_tokens: int = L23_CLAUSE_ATTN_KEY_CHUNK_TOKENS,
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
    k_step = max(64, int(key_chunk_tokens))
    h_kv = int(full_k.shape[1])
    groups = int(getattr(attn_mod, "num_key_value_groups", 1))
    scaling = float(attn_mod.scaling)
    q_states = attn_mod.q_proj(q_in_1tok, pos_1tok)  # [1, H_q, 1, d_h]
    h_q = int(q_states.shape[1])
    d_h = int(q_states.shape[3])
    q_grouped = (q_states[0].float() * scaling).reshape(h_kv, groups, d_h)

    lse_den = attn_mod.sink_proj(q_in_1tok).transpose(1, 2)[0, :, 0].float().to(dtype=torch.float64)  # [H_q]
    span_log_num = torch.full(
        (len(active_spans), h_q), float("-inf"), dtype=torch.float64, device=dev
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
        scores = torch.bmm(q_grouped, k_chunk_t).reshape(h_q, k_c)
        kv_pos_chunk = torch.arange(k_lo, k_hi, device=dev, dtype=pos_1tok.dtype)
        rel_dist = pos_1tok[0, 0] - kv_pos_chunk  # [k_c]
        if rel_table is not None and rel_ext > 0:
            in_range = (rel_dist >= 0) & (rel_dist < rel_ext)
            pos_bias = rel_table[:, rel_dist.clamp(0, rel_ext - 1)] * in_range.unsqueeze(0).float()
        else:
            pos_bias = attn_mod.relative_position_bias(q_in_1tok, rel_dist.unsqueeze(0), pos_1tok)[0, :, 0, :].float()
        scores = (scores + pos_bias).masked_fill((rel_dist < 0).unsqueeze(0), float("-inf"))
        scores_f64 = scores.to(dtype=torch.float64)
        lse_den = torch.logaddexp(lse_den, torch.logsumexp(scores_f64, dim=-1))
        for s_i, (_, lo, hi) in enumerate(active_spans):
            ov_lo = max(lo, k_lo) - k_lo
            ov_hi = min(hi, k_hi) - k_lo
            if ov_hi > ov_lo:
                span_log_num[s_i] = torch.logaddexp(
                    span_log_num[s_i],
                    torch.logsumexp(scores_f64[:, ov_lo:ov_hi], dim=-1),
                )

    masses = torch.where(
        torch.isfinite(span_log_num),
        torch.exp(span_log_num - lse_den.unsqueeze(0)),
        0.0,
    ).to(dtype=torch.float32)  # [n_active, H_q]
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
            else (handoff_opcode_margin if kind == AnchorKind.COT_END_HANDOFF.value else None)
        )
        margin_by_kind[kind] = eff_margin

        if cap.router_ids_i32 is not None and cap.router_weights_f32 is not None:
            r_ids_cpu = cap.router_ids_i32.detach().to(device="cpu").tolist()
            r_w_cpu = cap.router_weights_f32.detach().to(device="cpu").tolist()
            for s_pos, v_step in enumerate(anchor_site_steps):
                coord = visit_step_to_coord(int(v_step), topology)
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
    query_chunk_tokens: int = L23_CLAUSE_ATTN_QUERY_CHUNK_TOKENS,
    key_chunk_tokens: int = L23_CLAUSE_ATTN_KEY_CHUNK_TOKENS,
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
    step_sz = max(1, int(query_chunk_tokens))
    k_step = max(64, int(key_chunk_tokens))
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

        lse_den = attn_mod.sink_proj(q_chunk).transpose(1, 2)[0].float().to(dtype=torch.float64)
        span_log_num = torch.full(
            (len(active_spans), h_q, q_c), float("-inf"), dtype=torch.float64, device=dev
        )

        rel_table: torch.Tensor | None = None
        rel_ext = 0
        q_row: torch.Tensor | None = None
        if can_fast_rpb:
            rel_states = rpb.norm(rpb.linear(q_chunk).view(1, q_c, h_q, -1), pos_chunk)
            rel_table = (rel_states @ rpb.proj).transpose(1, 2)[0].float()
            rel_ext = int(rel_table.shape[-1])
            q_row = torch.arange(q_c, device=dev)[:, None]

        for k_lo in range(0, kv_total, k_step):
            k_hi = min(k_lo + k_step, kv_total)
            k_c = k_hi - k_lo
            k_chunk_t = full_k[0, :, k_lo:k_hi, :].float().transpose(1, 2)  # [H_kv, d_h, k_c]
            scores = torch.bmm(q_grouped, k_chunk_t).reshape(h_q, q_c, k_c)
            kv_pos_chunk = torch.arange(k_lo, k_hi, device=dev, dtype=pos_ids.dtype)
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
            scores_f64 = scores.to(dtype=torch.float64)
            lse_den = torch.logaddexp(lse_den, torch.logsumexp(scores_f64, dim=-1))

            for s_i, (_, lo, hi) in enumerate(active_spans):
                ov_lo = max(lo, k_lo) - k_lo
                ov_hi = min(hi, k_hi) - k_lo
                if ov_hi > ov_lo:
                    span_log_num[s_i] = torch.logaddexp(
                        span_log_num[s_i],
                        torch.logsumexp(scores_f64[:, :, ov_lo:ov_hi], dim=-1),
                    )

        masses = torch.where(
            torch.isfinite(span_log_num),
            torch.exp(span_log_num - lse_den.unsqueeze(0)),
            0.0,
        ).sum(dim=(1, 2))
        if isinstance(accum, torch.Tensor):
            for s_i, (orig_idx, _, _) in enumerate(active_spans):
                accum[orig_idx : orig_idx + 1].add_(masses[s_i : s_i + 1])
        else:
            masses_cpu = masses.to(device="cpu").tolist()
            for s_i, (orig_idx, _, _) in enumerate(active_spans):
                accum[orig_idx] += float(masses_cpu[s_i])


def _stat_file_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (int(st.st_size), int(st.st_mtime_ns))


def _tensor_raw_bytes(t_cpu: torch.Tensor) -> bytes:
    return t_cpu.contiguous().view(torch.uint8).numpy().tobytes()


def _save_turn_state_tensors(
    out_path: Path,
    tensors: dict[str, torch.Tensor],
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    from safetensors.torch import save_file

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        save_file(tensors, str(tmp_path), metadata=metadata if metadata else None)
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _write_states_buffer_to_disk(out_path: Path, buf: _StatesStreamBuffer) -> None:
    shape = (buf.n_rows, buf.n_sites, buf.d_model)

    def tensor_view(raw: bytearray) -> torch.Tensor:
        if not raw:
            return torch.empty(shape, dtype=torch.bfloat16)
        return torch.frombuffer(raw, dtype=torch.bfloat16).reshape(shape)

    tensors_out: dict[str, torch.Tensor] = dict(buf.extra_tensors)
    tensors_out["mlp_in"] = tensor_view(buf.z_bytes)
    tensors_out["resid_post"] = tensor_view(buf.h_bytes)
    tensors_out["site_visits"] = buf.site_visits_i16
    _save_turn_state_tensors(out_path, tensors_out, metadata=buf.metadata)
    buf.dirty = False
    buf.file_sig = _stat_file_sig(out_path)


def _parse_metadata_site_visits(raw_meta: dict[str, str]) -> torch.Tensor | None:
    for key in ("site_visits", "site_steps"):
        raw_val = raw_meta.get(key)
        if not raw_val:
            continue
        try:
            parsed = json.loads(raw_val)
            if isinstance(parsed, list) and parsed:
                return torch.tensor([int(x) for x in parsed], dtype=torch.int16).contiguous()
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
        old_z = reader.get_tensor("mlp_in").to(dtype=torch.bfloat16).contiguous()
        old_h = reader.get_tensor("resid_post").to(dtype=torch.bfloat16).contiguous()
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
            sv_t = reader.get_tensor("site_visits").to(dtype=torch.int16).contiguous()
        elif (meta_sv := _parse_metadata_site_visits(raw_meta)) is not None and int(meta_sv.numel()) == int(old_z.shape[1]):
            sv_t = meta_sv
        else:
            sv_t = fallback_sv.to(dtype=torch.int16).contiguous()
    return _StatesStreamBuffer(
        n_rows=int(old_z.shape[0]),
        n_sites=int(old_z.shape[1]),
        d_model=int(old_z.shape[2]),
        site_visits_i16=sv_t,
        z_bytes=bytearray(_tensor_raw_bytes(old_z)),
        h_bytes=bytearray(_tensor_raw_bytes(old_h)),
        extra_tensors=extra_tensors,
        metadata=raw_meta,
        dirty=False,
        file_sig=_stat_file_sig(out_path),
    )


def flush_turn_anchor_states_safetensors(out_path: Path | str | None = None) -> None:
    """Flush one or all buffered `states.safetensors` slabs atomically to disk and evict flushed slabs."""
    with _STATES_SAFETENSORS_LOCK:
        if out_path is not None:
            key = Path(out_path).resolve()
            buf = _STATES_SAFETENSORS_CACHE.pop(key, None)
            if buf is not None and buf.dirty:
                _write_states_buffer_to_disk(key, buf)
            return
        for key, buf in list(_STATES_SAFETENSORS_CACHE.items()):
            if buf.dirty:
                _write_states_buffer_to_disk(key, buf)
        _STATES_SAFETENSORS_CACHE.clear()


def clear_turn_anchor_states_cache(*, flush_dirty: bool = True) -> None:
    """Flush any dirty staging buffers and clear the in-process `states.safetensors` cache."""
    if flush_dirty:
        flush_turn_anchor_states_safetensors(None)
    with _STATES_SAFETENSORS_LOCK:
        _STATES_SAFETENSORS_CACHE.clear()


atexit.register(flush_turn_anchor_states_safetensors)


def resolve_anchor_site_steps(
    states_safetensors_out: Path | None,
    capture_sites: list[LoopSiteKey],
    total_visit_steps: int,
    topology: Any,
) -> list[int]:
    """Resolve `site_visits` indices for `states.safetensors` via in-memory cache or header-only `safe_open`."""
    from safetensors import safe_open

    if states_safetensors_out is not None:
        resolved_p = Path(states_safetensors_out).resolve()
        with _STATES_SAFETENSORS_LOCK:
            cached = _STATES_SAFETENSORS_CACHE.get(resolved_p)
            if cached is not None and (cached.dirty or _stat_file_sig(resolved_p) == cached.file_sig):
                return [int(x) for x in cached.site_visits_i16.tolist()]
        if resolved_p.is_file():
            with safe_open(str(resolved_p), framework="pt", device="cpu") as reader:
                keys = set(reader.keys())
                if "site_visits" in keys:
                    return [int(x) for x in reader.get_tensor("site_visits").tolist()]
                meta_sv = _parse_metadata_site_visits(dict(reader.metadata() or {}))
                if meta_sv is not None:
                    return [int(x) for x in meta_sv.tolist()]
                if "mlp_in" in keys:
                    shp = reader.get_slice("mlp_in").get_shape()
                    if len(shp) == 3 and int(shp[1]) == total_visit_steps:
                        return list(range(total_visit_steps))
    if capture_sites:
        seen: list[int] = []
        for coord in capture_sites:
            vs = coord_to_visit_step(coord, topology)
            if vs not in seen:
                seen.append(vs)
        return seen
    return list(range(total_visit_steps))


def append_turn_anchor_states_safetensors(
    out_path: Path,
    mlp_in_rows: list[torch.Tensor],
    resid_post_rows: list[torch.Tensor],
    site_steps: list[int],
    *,
    flush: bool = True,
) -> int:
    """Append `[K, n_sites, D]` `bfloat16` `mlp_in` (`z`) and `resid_post` (`h`) into `states.safetensors`
    via an in-process raw-byte slab (`0` `load_file` disk re-reads, `0` `torch.cat` copies), returning
    the starting `anchor_id` (`0`-based `int64`, `D1`/`D5`)."""
    if not mlp_in_rows or len(mlp_in_rows) != len(resid_post_rows):
        raise ValueError("mlp_in_rows and resid_post_rows must be non-empty and equal length")

    new_z = torch.stack([t.detach().to(device="cpu", dtype=torch.bfloat16) for t in mlp_in_rows], dim=0).contiguous()
    new_h = torch.stack([t.detach().to(device="cpu", dtype=torch.bfloat16) for t in resid_post_rows], dim=0).contiguous()
    if new_z.ndim != 3 or new_h.shape != new_z.shape:
        raise ValueError(f"Invalid anchor tensor shapes mlp_in={tuple(new_z.shape)} resid_post={tuple(new_h.shape)}")
    k_new, n_sites, d_model = int(new_z.shape[0]), int(new_z.shape[1]), int(new_z.shape[2])
    if n_sites != len(site_steps):
        raise ValueError("site_steps must describe every captured site")
    site_visits_t = torch.tensor([int(s) for s in site_steps], dtype=torch.int16).contiguous()
    new_z_bytes = _tensor_raw_bytes(new_z)
    new_h_bytes = _tensor_raw_bytes(new_h)

    resolved_path = Path(out_path).resolve()
    with _STATES_SAFETENSORS_LOCK:
        buf = _STATES_SAFETENSORS_CACHE.get(resolved_path)
        cur_sig = _stat_file_sig(resolved_path)
        if buf is not None and not buf.dirty and cur_sig != buf.file_sig:
            _STATES_SAFETENSORS_CACHE.pop(resolved_path, None)
            buf = None

        if buf is None:
            if cur_sig is not None and resolved_path.is_file():
                buf = _load_states_buffer_from_disk(resolved_path, site_visits_t)
            else:
                buf = _StatesStreamBuffer(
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

        if not torch.equal(site_visits_t, buf.site_visits_i16):
            raise ValueError("site_visits order differs from existing states.safetensors")

        base_id = buf.n_rows
        buf.z_bytes.extend(new_z_bytes)
        buf.h_bytes.extend(new_h_bytes)
        buf.n_rows += k_new
        buf.dirty = True

        _STATES_SAFETENSORS_CACHE[resolved_path] = buf
        _STATES_SAFETENSORS_CACHE.move_to_end(resolved_path)
        while len(_STATES_SAFETENSORS_CACHE) > STATES_SAFETENSORS_CACHE_CAP:
            evict_path, evict_buf = _STATES_SAFETENSORS_CACHE.popitem(last=False)
            if evict_buf.dirty:
                _write_states_buffer_to_disk(evict_path, evict_buf)

        if flush:
            _write_states_buffer_to_disk(resolved_path, buf)
    return base_id


def write_turn_anchor_states_blob_file(
    out_path: Path,
    mlp_in_rows: list[torch.Tensor],
    resid_post_rows: list[torch.Tensor],
    site_steps: list[int],
) -> Path:
    """Write a standalone `[K, n_sites, D]` `bfloat16` `states.safetensors` file without polluting
    the append-stream `_STATES_SAFETENSORS_CACHE`."""
    if not mlp_in_rows or len(mlp_in_rows) != len(resid_post_rows):
        raise ValueError("mlp_in_rows and resid_post_rows must be non-empty and equal length")
    new_z = torch.stack([t.detach().to(device="cpu", dtype=torch.bfloat16) for t in mlp_in_rows], dim=0).contiguous()
    new_h = torch.stack([t.detach().to(device="cpu", dtype=torch.bfloat16) for t in resid_post_rows], dim=0).contiguous()
    if new_z.ndim != 3 or new_h.shape != new_z.shape:
        raise ValueError(f"Invalid anchor tensor shapes mlp_in={tuple(new_z.shape)} resid_post={tuple(new_h.shape)}")
    if new_z.shape[1] != len(site_steps):
        raise ValueError("site_steps must describe every captured site")
    _save_turn_state_tensors(Path(out_path), {
        "mlp_in": new_z,
        "resid_post": new_h,
        "site_visits": torch.tensor(site_steps, dtype=torch.int16),
    })
    return Path(out_path)


def _build_option_c_span_records(
    *,
    open_thinking_envelope: bool,
    resolved_role_bank: str,
    resolved_orient_bank: str,
    resolved_plan_bank: str,
    resolved_payload_bank: str,
    orient_token_ids: list[int],
    orient_thinking_md: str,
    gear: Any,
    plan_hdr_token_ids: list[int],
    plan_body_token_ids: list[int],
    plan_section_md: str | None,
    chosen_branch: Any,
    hud_token_ids: list[int],
    injected_hud: str | None,
    payload_token_ids: list[int],
    raw_payload: str,
    closed_with_end_msg: bool,
    tok_message_model: int,
    tok_content_thinking: int,
    tok_end_message: int,
    tok_model_end_sampling: int,
) -> list[dict[str, Any]]:
    """Construct canonical Option C `PenSpanRecord` dicts satisfying `InklingExoIsaProtocol::verify_pen_schedule`."""
    spans: list[dict[str, Any]] = []

    def _push_span(
        phase: str,
        pen: str,
        prod_bank: str | None,
        cons_bank: str,
        text: str,
        tids: list[int],
    ) -> None:
        spans.append(
            {
                "step_index": len(spans),
                "phase": phase,
                "pen": pen,
                "producer_bank": prod_bank,
                "consumer_bank": cons_bank,
                "text": text,
                "token_ids": list(tids),
            }
        )

    if open_thinking_envelope:
        _push_span(
            "TurnOpenPrefill",
            "HarnessPen",
            None,
            resolved_role_bank,
            "<|message_model|><|content_thinking|>",
            [tok_message_model, tok_content_thinking],
        )
        if orient_token_ids:
            _push_span(
                "ThinkingBody",
                "PayloadPen",
                resolved_role_bank,
                resolved_role_bank,
                orient_thinking_md,
                orient_token_ids,
            )
        if plan_hdr_token_ids and gear is not None:
            _push_span(
                "PostModePrefill",
                "HarnessPen",
                None,
                resolved_plan_bank,
                gear.section_header_markdown,
                plan_hdr_token_ids,
            )
        if plan_body_token_ids and plan_section_md is not None and gear is not None:
            plan_body_only = plan_section_md[len(gear.section_header_markdown) :]
            _push_span(
                "PlanBody",
                "PayloadPen",
                resolved_plan_bank,
                resolved_plan_bank,
                plan_body_only,
                plan_body_token_ids,
            )
        _push_span(
            "PostThinkingPrefill",
            "HarnessPen",
            None,
            resolved_orient_bank,
            "<|end_message|><|message_model|>",
            [tok_end_message, tok_message_model],
        )
    else:
        _push_span(
            "TurnOpenPrefill",
            "HarnessPen",
            None,
            resolved_orient_bank,
            "<|message_model|>",
            [tok_message_model],
        )

    _push_span(
        "ModeLabel",
        "RouterPen",
        resolved_orient_bank,
        resolved_orient_bank,
        chosen_branch.token_str,
        [int(chosen_branch.token_id)],
    )
    if hud_token_ids and injected_hud is not None:
        _push_span(
            "PostPlanPrefill",
            "HarnessPen",
            None,
            resolved_payload_bank,
            injected_hud,
            hud_token_ids,
        )
    if payload_token_ids:
        _push_span(
            "PayloadBody",
            "PayloadPen",
            resolved_payload_bank,
            resolved_payload_bank,
            raw_payload,
            payload_token_ids,
        )
    if closed_with_end_msg or not payload_token_ids:
        _push_span(
            "PayloadBody",
            "PayloadPen",
            resolved_payload_bank,
            BASE_BANK,
            "<|end_message|>",
            [tok_end_message],
        )
        _push_span(
            "TurnComplete",
            "HarnessPen",
            None,
            BASE_BANK,
            "<|content_model_end_sampling|>",
            [tok_model_end_sampling],
        )
    else:
        _push_span(
            "TurnComplete",
            "HarnessPen",
            None,
            BASE_BANK,
            "<|end_message|><|content_model_end_sampling|>",
            [tok_end_message, tok_model_end_sampling],
        )
    return spans


def _sample_branch_from_logits(
    eng: Any,
    branches: list[Any],
    logits_1d: torch.Tensor,
    *,
    temperature: float,
    min_p: float | None,
    generator: Any,
) -> Any:
    if len(branches) == 1:
        return branches[0]
    r_logits = logits_1d.detach().float().clone()
    masked_op = r_logits.clone().fill_(float("-inf"))
    for b in branches:
        if 0 <= b.token_id < int(r_logits.shape[-1]):
            masked_op[b.token_id] = r_logits[b.token_id]
    picked_tok_id = eng._sample_from_logits(
        masked_op, temperature=temperature, min_p=min_p, generator=generator
    )
    return next(b for b in branches if b.token_id == picked_tok_id)


@dataclass(slots=True)
class BatchStepCursor:
    """Single `q_len = 1` decode step demand for one active slot inside `ContinuousStepBatcher`."""

    slot: Any
    token_id: int
    resolved_bank: str
    record_token: bool = True
    sidecar_bank: Any = None
    capture_sites: list[LoopSiteKey] | None = None
    capture_layers: list[int] | None = None
    capture_residual: bool = False
    active_thinking: bool = False
    deflator: GpuVisit41DeflationStepper | None = None
    observe_passive_v41: bool = False
    clause_token_spans: list[tuple[int, int]] | None = None
    clause_mass_acc: list[float] | torch.Tensor | None = None
    anchor_site_steps: list[int] | None = None
    anchor_named_spans: list[tuple[str, int, int]] | None = None


@dataclass(slots=True)
class BatchStepResult:
    """Per-slot result returned by `ContinuousStepBatcher.step_decode_batch`."""

    logits_1d: torch.Tensor
    tok_idx: int = 0
    token_id: int = 0
    captured_sites: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    captured_layers: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    anchor_mlp_in_bf16: torch.Tensor | None = None
    anchor_resid_post_bf16: torch.Tensor | None = None
    anchor_router_ids_i32: torch.Tensor | None = None
    anchor_router_weights_f32: torch.Tensor | None = None
    anchor_global_attn_f32: torch.Tensor | None = None
    anchor_global_visits: tuple[int, ...] = ()


class ContinuousStepBatcher:
    """Subblock-split `[B, 1, D]` continuous decode batcher sharing `SparseMoeBlock` + `SidecarMoEWrapper`
    + `lm_head` weights once per step across $B$ unpadded per-slot `DynamicCache` instances (`D4`)."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self._layer_wrappers: dict[int, SidecarMoEWrapper] = {}
        self._can_use_layer_wrappers: bool = self._init_layer_wrappers()
        self.max_observed_batch_size: int = 0
        self.total_batched_steps: int = 0

    def refresh_layer_wrappers(self) -> None:
        """Rebuild cached `SidecarMoEWrapper` instances after a cartridge hot-swap (`reload_cartridge_bundle`)."""
        self._layer_wrappers.clear()
        self._can_use_layer_wrappers = self._init_layer_wrappers()

    def _init_layer_wrappers(self) -> bool:
        sb = self.engine.sidecar_bank
        if not sb.is_mounted:
            return True
        if sb._permanent_static:
            return False
        topo = self.engine.topology
        loop_start = topo.prelude_layers
        loop_end = loop_start + topo.loop_layers
        tm = self.engine.text_model

        for layer_idx in range(topo.total_physical_layers):
            is_loop = loop_start <= layer_idx < loop_end
            passes = list(range(topo.loop_passes)) if is_loop else [0]
            max_span = 0
            for smap in sb._by_bank.values():
                span_sum = 0
                matched_sc = []
                for p_i in passes:
                    vs = coord_to_visit_step(LoopSiteKey(layer=layer_idx, visit=p_i), topo)
                    if vs in smap:
                        sc = smap[vs]
                        matched_sc.append(sc)
                        span_sum += int(sc.w_gate.shape[0])
                if not matched_sc:
                    continue
                first_sc = matched_sc[0]
                same_w = len(matched_sc) == len(passes) and all(
                    sidecars_share_identical_pack(first_sc, sc)
                    for sc in matched_sc[1:]
                )
                eff_span = int(first_sc.w_gate.shape[0]) if same_w else span_sum
                max_span = max(max_span, eff_span)

            if max_span > 0:
                lyr = tm.layers[layer_idx]
                self._layer_wrappers[layer_idx] = sb.build_layer_moe_wrapper(
                    layer_idx,
                    d_model=self.engine.d_model,
                    max_slots=max_span,
                    base_mlp=getattr(lyr, "mlp", None),
                    post_mlp_conv=getattr(lyr, "post_mlp_convolution", None),
                    device=self.engine.device,
                    use_compile=self.engine.decode_kernels.use_compile,
                )
        return True

    def _apply_batched_sidecar_at_visit(
        self,
        v_step: int,
        layer_idx: int,
        post_mlp_batch: torch.Tensor,
        z_pre_batch: torch.Tensor,
        resolved_banks: list[str],
        *,
        slot_sidecar_banks: list[Any] | None = None,
    ) -> torch.Tensor:
        default_sb = self.engine.sidecar_bank
        if slot_sidecar_banks is not None and any(sb is not default_sb for sb in slot_sidecar_banks):
            out_custom: torch.Tensor | None = None
            for idx, (sb_item, b_key) in enumerate(zip(slot_sidecar_banks, resolved_banks)):
                eff_sb_i = sb_item if sb_item is not None else default_sb
                if not eff_sb_i.is_mounted or (b_key == BASE_BANK and not eff_sb_i._permanent_static):
                    continue
                patched_i = eff_sb_i.apply_visit_step(
                    b_key,
                    v_step,
                    post_mlp_batch[idx : idx + 1],
                    pre_mlp_input=z_pre_batch[idx : idx + 1],
                )
                if out_custom is None:
                    out_custom = post_mlp_batch.clone()
                out_custom[idx : idx + 1] = patched_i
            return post_mlp_batch if out_custom is None else out_custom

        sb = default_sb
        if not sb.is_mounted:
            return post_mlp_batch
        if all(b == BASE_BANK and not sb._permanent_static for b in resolved_banks):
            return post_mlp_batch

        coord = visit_step_to_coord(v_step, self.engine.topology)
        wrapper = self._layer_wrappers.get(layer_idx) if self._can_use_layer_wrappers else None

        # Group batch indices by `resolved_bank` so identical banks share 1 vectorized sidecar pass:
        groups: dict[str, list[int]] = {}
        for idx, b_key in enumerate(resolved_banks):
            groups.setdefault(b_key, []).append(idx)

        out = post_mlp_batch.clone()
        for b_key, indices in groups.items():
            if b_key == BASE_BANK and not sb._permanent_static:
                continue
            if len(indices) == len(resolved_banks):
                sub_post = post_mlp_batch
                sub_z = z_pre_batch
            else:
                idx_t = torch.cat(
                    [torch.full((1,), i, dtype=torch.long, device=post_mlp_batch.device) for i in indices],
                    dim=0,
                )
                sub_post = post_mlp_batch.index_select(0, idx_t)
                sub_z = z_pre_batch.index_select(0, idx_t)

            if wrapper is not None:
                swapped = wrapper.swap_bank(b_key)
                if swapped == BASE_BANK or not wrapper.is_pass_active(coord.visit):
                    patched = sub_post
                else:
                    delta = wrapper.forward_sidecar_delta(sub_z, pass_idx=coord.visit)
                    patched = (sub_post.float() + delta).to(dtype=sub_post.dtype)
            else:
                patched = sb.apply_visit_step(b_key, v_step, sub_post, pre_mlp_input=sub_z)

            if len(indices) == len(resolved_banks):
                return patched
            for local_i, batch_i in enumerate(indices):
                out[batch_i : batch_i + 1] = patched[local_i : local_i + 1]
        return out

    def step_decode_batch(self, cursors: list[BatchStepCursor]) -> list[BatchStepResult]:
        """Step `B >= 1` active `q_len = 1` decode cursors in one `[B, 1, D]` trunk/MoE/LM-head pass."""
        if not cursors:
            return []

        eng = self.engine
        cfg = eng.text_config
        topo = eng.topology
        dev = eng.device
        total_steps = topo.total_visit_steps
        b_sz = len(cursors)
        if b_sz > self.max_observed_batch_size:
            self.max_observed_batch_size = b_sz
        self.total_batched_steps += 1

        pos_ids_per_slot: list[torch.Tensor] = []
        prev_seq_lens: list[int] = []
        site_targets_per_slot: list[dict[int, str]] = []
        layer_targets_per_slot: list[dict[int, str]] = []
        anchor_step_pos_per_slot: list[dict[int, int] | None] = []
        anchor_z_per_slot: list[torch.Tensor | None] = []
        anchor_h_per_slot: list[torch.Tensor | None] = []
        anchor_r_ids_per_slot: list[torch.Tensor | None] = []
        anchor_r_w_per_slot: list[torch.Tensor | None] = []
        anchor_g_attn_per_slot: list[torch.Tensor | None] = []
        resolved_banks: list[str] = []
        slot_sidecar_banks: list[Any] = []

        global_visits_tuple = tuple(
            v_i
            for v_i in range(total_steps)
            if not getattr(
                eng.text_model.layers[visit_step_to_coord(v_i, topo).layer].self_attn,
                "is_sliding",
                False,
            )
        )
        global_visit_pos = {v_i: idx for idx, v_i in enumerate(global_visits_tuple)}
        n_global_heads = int(getattr(cfg, "num_attention_heads", 4))

        try:
            for cur in cursors:
                eng._ensure_slot_resident(cur.slot)
                if cur.slot.cache is None:
                    cur.slot.cache = create_inkling_loop_cache(cfg, device=dev)
                else:
                    upgrade_inkling_cache_inplace(cur.slot.cache, cfg, device=dev)
                enforce_no_record_past(cur.slot.cache)
                past_seen = int(cur.slot.cache.get_seq_length())
                prev_seq_lens.append(past_seen)
                pos_ids_per_slot.append(torch.full((1, 1), past_seen, dtype=torch.long, device=dev))
                resolved_banks.append(cur.resolved_bank)
                cur_sb = (
                    cur.sidecar_bank
                    if cur.sidecar_bank is not None
                    else eng._effective_sidecar_bank_for_slot(cur.slot)
                )
                slot_sidecar_banks.append(cur_sb)

                st_map: dict[int, str] = {}
                if cur.capture_sites:
                    for coord in cur.capture_sites:
                        st_map[coord_to_visit_step(coord, topo)] = coord.to_canonical_wire_key()
                site_targets_per_slot.append(st_map)

                lt_map: dict[int, str] = {}
                if cur.capture_layers:
                    for lid in cur.capture_layers:
                        if 0 <= int(lid) < topo.total_physical_layers:
                            vs = coord_to_visit_step(LoopSiteKey(layer=int(lid), visit=0), topo)
                            lt_map[vs] = str(int(lid))
                layer_targets_per_slot.append(lt_map)

                if cur.anchor_site_steps:
                    n_anc = len(cur.anchor_site_steps)
                    anchor_step_pos_per_slot.append({int(s): i for i, s in enumerate(cur.anchor_site_steps)})
                    anchor_z_per_slot.append(torch.empty((n_anc, eng.d_model), dtype=torch.bfloat16, device=dev))
                    anchor_h_per_slot.append(torch.empty((n_anc, eng.d_model), dtype=torch.bfloat16, device=dev))
                    anchor_r_ids_per_slot.append(torch.full((n_anc, 8), 255, dtype=torch.int32, device=dev))
                    anchor_r_w_per_slot.append(torch.zeros((n_anc, 8), dtype=torch.float32, device=dev))
                    if cur.anchor_named_spans and global_visits_tuple:
                        anchor_g_attn_per_slot.append(
                            torch.zeros(
                                (len(global_visits_tuple), n_global_heads, len(cur.anchor_named_spans)),
                                dtype=torch.float32,
                                device=dev,
                            )
                        )
                    else:
                        anchor_g_attn_per_slot.append(None)
                else:
                    anchor_step_pos_per_slot.append(None)
                    anchor_z_per_slot.append(None)
                    anchor_h_per_slot.append(None)
                    anchor_r_ids_per_slot.append(None)
                    anchor_r_w_per_slot.append(None)
                    anchor_g_attn_per_slot.append(None)

            any_anchor_capture = any(m is not None for m in anchor_step_pos_per_slot)
            results = [BatchStepResult(logits_1d=torch.empty(0)) for _ in range(b_sz)]

            def _vec_1d(t_1d: torch.Tensor) -> list[float]:
                return [float(x) for x in t_1d.detach().to("cpu", dtype=torch.float32).tolist()]

            def _attn_and_post_conv_batched(
                ctx: VisitCallContext,
                q_in: torch.Tensor,
                k_in: torch.Tensor,
                v_in: torch.Tensor,
            ) -> torch.Tensor:
                lyr = ctx.decoder_layer
                c_idx = ctx.cache_layer_idx
                v_step = ctx.visit_idx
                g_pos = global_visit_pos.get(v_step)
                attn_parts: list[torch.Tensor] = []
                for b_i, cur in enumerate(cursors):
                    q_b = q_in[b_i : b_i + 1]
                    k_b = k_in[b_i : b_i + 1]
                    v_b = v_in[b_i : b_i + 1]
                    ac_b = eng.decode_kernels.forward_layer_attn_and_post_conv_1tok(
                        lyr, q_b, k_b, v_b, pos_ids_per_slot[b_i], cur.slot.cache, c_idx
                    )
                    if (
                        v_step == total_steps - 1
                        and cur.clause_token_spans
                        and cur.clause_mass_acc is not None
                    ):
                        full_k_b = cur.slot.cache.layers[c_idx].keys
                        compute_l23_post_sink_clause_mass_step(
                            lyr.self_attn,
                            q_b,
                            pos_ids_per_slot[b_i],
                            full_k_b,
                            cur.clause_token_spans,
                            cur.clause_mass_acc,
                        )
                    g_buf = anchor_g_attn_per_slot[b_i]
                    if g_pos is not None and g_buf is not None and cur.anchor_named_spans:
                        _compute_per_head_global_span_mass_1tok(
                            lyr.self_attn,
                            q_b,
                            pos_ids_per_slot[b_i],
                            cur.slot.cache.layers[c_idx].keys,
                            cur.anchor_named_spans,
                            g_buf[g_pos],
                        )
                    attn_parts.append(ac_b)
                return attn_parts[0] if b_sz == 1 else torch.cat(attn_parts, dim=0)

            def _post_mlp_conv_batched(ctx: VisitCallContext, mlp_out: torch.Tensor) -> torch.Tensor:
                post_parts = [
                    eng.decode_kernels.forward_post_mlp_conv_1tok(
                        ctx.decoder_layer, mlp_out[b_i : b_i + 1], cursors[b_i].slot.cache, ctx.cache_layer_idx
                    )
                    for b_i in range(b_sz)
                ]
                return post_parts[0] if b_sz == 1 else torch.cat(post_parts, dim=0)

            def _sidecar_hook(
                v_step: int,
                layer_idx: int,
                post_mlp: torch.Tensor,
                z_pre: torch.Tensor,
            ) -> torch.Tensor:
                return self._apply_batched_sidecar_at_visit(
                    v_step,
                    layer_idx,
                    post_mlp,
                    z_pre,
                    resolved_banks,
                    slot_sidecar_banks=slot_sidecar_banks,
                )

            def _execute_batched_visit(ctx: VisitCallContext) -> LayerVisitResult:
                want_router_here = any_anchor_capture and any(
                    m is not None and ctx.visit_idx in m for m in anchor_step_pos_per_slot
                )
                v_res = execute_visit_subblocks(
                    ctx,
                    attn_and_post_conv_fn=_attn_and_post_conv_batched,
                    post_mlp_conv_fn=_post_mlp_conv_batched,
                    post_mlp_hook=_sidecar_hook,
                    capture_router=want_router_here,
                )
                v_step = ctx.visit_idx
                h_out = v_res.hidden_states
                z_pre = v_res.mlp_in
                assert z_pre is not None

                if any(
                    (c.active_thinking or c.observe_passive_v41)
                    and c.deflator is not None
                    and v_step == c.deflator.target_visit
                    for c in cursors
                ):
                    h_cloned: torch.Tensor | None = None
                    for b_i, cur in enumerate(cursors):
                        if cur.deflator is None or v_step != cur.deflator.target_visit:
                            continue
                        if cur.active_thinking:
                            upd = cur.deflator.step_visit(v_step, h_out[b_i : b_i + 1], active_thinking=True)
                            if upd is not h_out[b_i : b_i + 1]:
                                if h_cloned is None:
                                    h_cloned = h_out.clone()
                                h_cloned[b_i : b_i + 1] = upd
                        elif cur.observe_passive_v41:
                            cur.deflator.observe_passive_turn_vector(h_out[b_i : b_i + 1])
                    if h_cloned is not None:
                        h_out = h_cloned
                        v_res.hidden_states = h_out

                for b_i, cur in enumerate(cursors):
                    st_map = site_targets_per_slot[b_i]
                    lt_map = layer_targets_per_slot[b_i]
                    if v_step in st_map or v_step in lt_map:
                        rec: dict[str, list[float]] = {"pre_mlp": _vec_1d(z_pre[b_i, 0])}
                        if cur.capture_residual:
                            rec["residual"] = _vec_1d(h_out[b_i, 0])
                        if v_step in st_map:
                            results[b_i].captured_sites[st_map[v_step]] = rec
                        if v_step in lt_map:
                            results[b_i].captured_layers[lt_map[v_step]] = dict(rec)

                    anc_map = anchor_step_pos_per_slot[b_i]
                    if anc_map is not None and v_step in anc_map:
                        anc_pos = anc_map[v_step]
                        z_buf = anchor_z_per_slot[b_i]
                        h_buf = anchor_h_per_slot[b_i]
                        assert z_buf is not None and h_buf is not None
                        z_buf[anc_pos].copy_(z_pre[b_i, 0].detach().to(dtype=torch.bfloat16))
                        h_buf[anc_pos].copy_(h_out[b_i, 0].detach().to(dtype=torch.bfloat16))
                        r_ids_buf = anchor_r_ids_per_slot[b_i]
                        r_w_buf = anchor_r_w_per_slot[b_i]
                        if (
                            r_ids_buf is not None
                            and r_w_buf is not None
                            and v_res.router_indices is not None
                            and v_res.router_weights is not None
                        ):
                            ri_b = v_res.router_indices.view(b_sz, -1)[b_i]
                            rw_b = v_res.router_weights.view(b_sz, -1)[b_i]
                            k_cp = min(8, int(ri_b.shape[0]))
                            r_ids_buf[anc_pos, :k_cp].copy_(ri_b[:k_cp].to(dtype=torch.int32))
                            r_w_buf[anc_pos, :k_cp].copy_(rw_b[:k_cp].to(dtype=torch.float32))

                return v_res

            any_embed_ov = any(getattr(sb, "has_embed_overlay", False) for sb in slot_sidecar_banks)
            any_unembed_ov = any(getattr(sb, "has_unembed_overlay", False) for sb in slot_sidecar_banks)
            same_sb = all(sb is slot_sidecar_banks[0] for sb in slot_sidecar_banks)

            def _batched_embed_overlay(inp_b: torch.Tensor, raw_e: torch.Tensor) -> torch.Tensor:
                if same_sb:
                    return slot_sidecar_banks[0].apply_embed_overlay(inp_b, raw_e)
                parts = [
                    (
                        sb_i.apply_embed_overlay(inp_b[i : i + 1], raw_e[i : i + 1])
                        if getattr(sb_i, "has_embed_overlay", False)
                        else raw_e[i : i + 1]
                    )
                    for i, sb_i in enumerate(slot_sidecar_banks)
                ]
                return torch.cat(parts, dim=0)

            def _batched_unembed_overlay(normed_h: torch.Tensor, raw_l: torch.Tensor) -> torch.Tensor:
                if same_sb:
                    return slot_sidecar_banks[0].apply_unembed_overlay(normed_h, raw_l)
                parts = [
                    (
                        sb_i.apply_unembed_overlay(normed_h[i : i + 1], raw_l[i : i + 1])
                        if getattr(sb_i, "has_unembed_overlay", False)
                        else raw_l[i : i + 1]
                    )
                    for i, sb_i in enumerate(slot_sidecar_banks)
                ]
                return torch.cat(parts, dim=0)

            with torch.no_grad():
                input_ids = (
                    torch.full((1, 1), int(cursors[0].token_id), dtype=torch.long, device=dev)
                    if b_sz == 1
                    else torch.cat(
                        [torch.full((1, 1), int(c.token_id), dtype=torch.long, device=dev) for c in cursors],
                        dim=0,
                    )
                )
                position_ids = pos_ids_per_slot[0] if b_sz == 1 else torch.cat(pos_ids_per_slot, dim=0)
                pass_out = run_48_visit_pass(
                    eng.model,
                    input_ids,
                    position_ids=position_ids,
                    use_cache=False,
                    logits_to_keep=1,
                    return_logits=True,
                    layer_executor=_execute_batched_visit,
                    build_hf_masks=False,
                    embed_overlay_fn=_batched_embed_overlay if any_embed_ov else None,
                    unembed_overlay_fn=_batched_unembed_overlay if any_unembed_ov else None,
                    topology=topo,
                )
                assert pass_out.logits is not None
                logits_batch = pass_out.logits  # [B, 1, V]

                for b_i, cur in enumerate(cursors):
                    actual_seq_len = int(cur.slot.cache.get_seq_length())
                    expected_seq_len = prev_seq_lens[b_i] + 1
                    if actual_seq_len != expected_seq_len:
                        raise RuntimeError(
                            f"step_decode_batch cache length mismatch on batch index {b_i}: "
                            f"expected {expected_seq_len}, observed {actual_seq_len}"
                        )

                for b_i, cur in enumerate(cursors):
                    if hasattr(eng, "_record_slot_overlay_forward"):
                        eng._record_slot_overlay_forward(
                            cur.slot, slot_sidecar_banks[b_i], prior_seq_len=prev_seq_lens[b_i]
                        )
                    if cur.record_token:
                        eng._record_forwarded_tokens(cur.slot, cur.resolved_bank, [int(cur.token_id)])
                    l_1d = logits_batch[b_i, 0, :].detach().float()
                    cur.slot.last_logits = l_1d
                    cur.slot.last_captured_sites = dict(results[b_i].captured_sites)
                    cur.slot.last_captured_layers = dict(results[b_i].captured_layers)
                    results[b_i].logits_1d = l_1d
                    results[b_i].tok_idx = prev_seq_lens[b_i]
                    results[b_i].token_id = int(cur.token_id)
                    results[b_i].anchor_mlp_in_bf16 = anchor_z_per_slot[b_i]
                    results[b_i].anchor_resid_post_bf16 = anchor_h_per_slot[b_i]
                    results[b_i].anchor_router_ids_i32 = anchor_r_ids_per_slot[b_i]
                    results[b_i].anchor_router_weights_f32 = anchor_r_w_per_slot[b_i]
                    results[b_i].anchor_global_attn_f32 = anchor_g_attn_per_slot[b_i]
                    results[b_i].anchor_global_visits = global_visits_tuple if anchor_g_attn_per_slot[b_i] is not None else ()

            return results
        except BaseException as exc:
            poison_fn = getattr(eng, "_poison_slot", None)
            reason = f"step_decode_batch failed: {exc}"
            for cur in cursors:
                if callable(poison_fn):
                    poison_fn(cur.slot, reason)
                elif hasattr(cur.slot, "mark_poisoned"):
                    cur.slot.mark_poisoned(reason)
            raise

    def _drive_option_c_turn_coroutine(
        self,
        req: dict[str, Any],
        slot_id: str,
    ) -> Generator[BatchStepCursor, BatchStepResult, dict[str, Any]]:
        """Coroutine driving 1 Option-C `4`-beat turn on `slot_id`, yielding `BatchStepCursor` on every
        `1`-token step so $B$ concurrent slots batch through `step_decode_batch` (`[B, 1, D]`)."""
        from ..engine import (
            DEFAULT_EXO_MAX_TURN_TOKENS,
            DEFAULT_EXO_MIN_P,
            DEFAULT_EXO_TEMPERATURE,
            EXO_CHANNEL_TOKEN_IDS,
            TOK_CONTENT_THINKING,
            TOK_END_MESSAGE,
            TOK_MESSAGE_MODEL,
            TOK_MESSAGE_TOOL,
            TOK_MODEL_END_SAMPLING,
            _parse_site_coord_item,
        )

        eng = self.engine
        if hasattr(eng, "_assert_slot_not_poisoned"):
            eng._assert_slot_not_poisoned(slot_id)
        cancel_fn = getattr(eng, "_check_slot_cancelled", None)
        if callable(cancel_fn):
            cancel_fn(slot_id)
        if slot_id not in eng._kv_slots:
            eng._kv_slots[slot_id] = eng._new_slot_state()
        slot = eng._kv_slots[slot_id]
        eng._ensure_slot_resident(slot)

        raw_branches = req.get("branches")
        if not isinstance(raw_branches, list) or not raw_branches:
            raise ValueError("generate_span requires non-empty ExoIsaTurnRequestSpec.branches")
        branches = []
        seen_channels: set[str] = set()
        for raw_b in raw_branches:
            parsed_b = eng._parse_exo_isa_branch(raw_b)
            if parsed_b.channel in seen_channels:
                raise ValueError(f"Duplicate ExoChannel {parsed_b.channel!r} in GenerateSpan branches")
            seen_channels.add(parsed_b.channel)
            branches.append(parsed_b)

        eff_sb = eng.resolve_slot_sidecar_bank(slot, req=req)
        eng._guard_exo_isa_branches_ready(
            branches,
            allow_unpatched_override=bool(req.get("allow_unpatched_exo_isa", False)),
            sidecar_bank=eff_sb,
        )
        resolved_role_bank = eff_sb.resolve_bank_key(req.get("role_stance_bank", BASE_BANK))
        resolved_orient_bank = eff_sb.resolve_bank_key(req.get("orient_bank", ORIENT_TRUNK_BANK))

        sampling = req.get("sampling") if isinstance(req.get("sampling"), dict) else {}
        temperature = float(
            sampling["temperature"]
            if "temperature" in sampling and sampling["temperature"] is not None
            else (
                req["temperature"]
                if "temperature" in req and req["temperature"] is not None
                else DEFAULT_EXO_TEMPERATURE
            )
        )
        min_p_raw = sampling.get("min_p", req.get("min_p", DEFAULT_EXO_MIN_P))
        min_p = float(min_p_raw) if min_p_raw is not None else None
        seed = sampling.get("seed", req.get("seed"))
        generator = _make_seeded_generator(int(seed), eng.device) if seed is not None else None
        lookahead_generator = _make_lookahead_generator(seed, eng.device)

        parsed_effort = _parse_optional_turn_effort(req.get("effort"))
        raw_open_env = req.get("open_thinking_envelope")
        if parsed_effort is not None and parsed_effort == 0.0:
            max_orient_tokens = 0
            open_thinking_envelope = False
        elif raw_open_env is False:
            max_orient_tokens = 0
            open_thinking_envelope = False
        else:
            max_orient_tokens = max(0, int(req.get("max_orient_thinking_tokens", DEFAULT_EXO_MAX_TURN_TOKENS)))
            open_thinking_envelope = (
                bool(raw_open_env)
                if raw_open_env is not None
                else (max_orient_tokens > 0 or any(b.plan_gear_shift is not None for b in branches))
            )

        capture_sites = [_parse_site_coord_item(x) for x in (req.get("capture_sites") or [])]
        capture_residual = bool(req.get("capture_residual", False))
        captured_sites_final: dict[str, dict[str, list[float]]] = {}

        clause_spans = parse_clause_token_spans(req.get("clause_token_spans"))
        raw_anchor_kinds = req.get("capture_anchor_kinds") or req.get("anchor_kinds") or []
        parsed_anchor_kinds = [normalize_anchor_kind(k) for k in raw_anchor_kinds]

        if hasattr(eng, "_begin_slot_lease"):
            eng._begin_slot_lease(slot, slot_id)
        try:
            if slot.cache is None:
                slot.cache = create_inkling_loop_cache(eng.text_config, device=eng.device)
            seq_len_before = int(slot.cache.get_seq_length())
            has_prior_tool_msg = any(
                int(t) == TOK_MESSAGE_TOOL for t in slot.session_token_ids[:seq_len_before]
            )
            slot.active_ll_matcher = None
            slot.active_grammar_span_key = None

            pre_snap_id = req.get("save_pre_turn_snapshot")
            if pre_snap_id is not None and str(pre_snap_id).strip():
                slot.snapshots.save_snapshot(str(pre_snap_id), slot)
            if "role_stance_bank" in req and req.get("role_stance_bank") is not None:
                slot.role_bank = resolved_role_bank

            clause_mass_acc: torch.Tensor | None = (
                torch.zeros((len(clause_spans),), dtype=torch.float64, device=eng.device)
                if clause_spans
                else None
            )

            emit_states_blob = bool(req.get("emit_states_blob", False))
            raw_states_out = req.get("states_safetensors_out")
            states_out_path = (
                Path(str(raw_states_out))
                if raw_states_out is not None and str(raw_states_out).strip()
                else None
            )
            if states_out_path is not None:
                states_out_path.parent.mkdir(parents=True, exist_ok=True)
            need_anchors = bool(parsed_anchor_kinds) or (states_out_path is not None) or emit_states_blob
            if need_anchors and not parsed_anchor_kinds:
                parsed_anchor_kinds = ["turn_open_think" if open_thinking_envelope else "cot_end_handoff"]
            raw_explicit_anchor_steps = req.get("anchor_site_steps")
            anchor_site_steps: list[int] | None = (
                [int(s) for s in raw_explicit_anchor_steps]
                if (need_anchors and raw_explicit_anchor_steps)
                else (
                    resolve_anchor_site_steps(
                        states_out_path,
                        capture_sites,
                        eng.topology.total_visit_steps,
                        eng.topology,
                    )
                    if need_anchors
                    else None
                )
            )
            anchor_named_spans: list[tuple[str, int, int]] | None = (
                _discover_semantic_spans_from_tokens(slot.session_token_ids[:seq_len_before], clause_spans)
                if need_anchors
                else None
            )
            captured_anchors_by_kind: dict[str, _CapturedAnchorPayload] = {}
            orient_anchor_snapshots: list[_CapturedAnchorPayload] = []

            raw_deflator_spec = req.get("visit41_deflator")
            if isinstance(raw_deflator_spec, dict):
                deflator_budget = max(0, int(raw_deflator_spec.get("stem_tokens", DEFAULT_DEFLATOR_STEM_TOKENS)))
            else:
                deflator_budget = DEFAULT_DEFLATOR_STEM_TOKENS
            prior_v41_hist = list(slot.visit41_turn_history)
            if raw_deflator_spec is not None:
                deflator = GpuVisit41DeflationStepper.from_wire_spec(
                    raw_deflator_spec,
                    d_model=eng.d_model,
                    device=eng.device,
                    max_tokens=deflator_budget,
                    stem_tokens=deflator_budget,
                    prior_turn_history=prior_v41_hist,
                    blob_store=getattr(eng, "blob_store", None),
                )
            else:
                deflator = GpuVisit41DeflationStepper(
                    mu_bg=torch.zeros((eng.d_model,), dtype=torch.float64, device=eng.device),
                    q_k=torch.empty((eng.d_model, 0), dtype=torch.float64, device=eng.device),
                    gamma=1.0,
                    max_tokens=deflator_budget,
                    stem_tokens=deflator_budget,
                    rut_cosine_threshold=0.98,
                    auto_deflate_on_rut=True,
                    max_rut_lag=DEFAULT_MAX_RUT_LAG,
                    prior_turn_history=prior_v41_hist,
                    device=eng.device,
                    armed=False,
                )

            orient_token_ids: list[int] = []
            orient_thinking_md = ""
            plan_hdr_token_ids: list[int] = []
            plan_body_token_ids: list[int] = []
            plan_section_md: str | None = None
            resolved_plan_bank = BASE_BANK
            thinking_truncated = False

            def _pack_step_anchor(step_res: BatchStepResult) -> _CapturedAnchorPayload | None:
                if step_res.anchor_mlp_in_bf16 is None or step_res.anchor_resid_post_bf16 is None:
                    return None
                return _CapturedAnchorPayload(
                    mlp_in_bf16=step_res.anchor_mlp_in_bf16,
                    resid_post_bf16=step_res.anchor_resid_post_bf16,
                    router_ids_i32=step_res.anchor_router_ids_i32,
                    router_weights_f32=step_res.anchor_router_weights_f32,
                    global_attn_f32=step_res.anchor_global_attn_f32,
                    global_visits=step_res.anchor_global_visits,
                    named_spans=tuple(anchor_named_spans or ()),
                    tok_idx=int(step_res.tok_idx),
                    emitted_token_id=int(step_res.token_id),
                )

            def _forward_chunk_on_slot(
                bank_key: str,
                chunk_ids: list[int],
                *,
                cap_sites: list[LoopSiteKey] | None = None,
                cap_res: bool = False,
                active_think_last: bool = False,
                passive_v41: bool = False,
                want_anchor: bool = False,
            ) -> tuple[dict[str, dict[str, list[float]]], _CapturedAnchorPayload | None]:
                if not chunk_ids:
                    return {}, None
                chk_fn = getattr(eng, "_check_slot_cancelled", None)
                if chk_fn is not None:
                    chk_fn(slot_id)
                if len(chunk_ids) == 1:
                    step_res = yield BatchStepCursor(
                        slot=slot,
                        token_id=chunk_ids[0],
                        resolved_bank=bank_key,
                        record_token=True,
                        sidecar_bank=eff_sb,
                        capture_sites=cap_sites,
                        capture_residual=cap_res,
                        active_thinking=active_think_last,
                        deflator=deflator,
                        observe_passive_v41=passive_v41,
                        clause_token_spans=clause_spans,
                        clause_mass_acc=clause_mass_acc,
                        anchor_site_steps=anchor_site_steps if want_anchor else None,
                        anchor_named_spans=anchor_named_spans if want_anchor else None,
                    )
                    return step_res.captured_sites, (_pack_step_anchor(step_res) if want_anchor else None)

                if want_anchor and len(chunk_ids) > 1:
                    eng._forward_tokens(
                        bank_key,
                        chunk_ids[:-1],
                        slot=slot,
                        slot_id=slot_id,
                        sidecar_bank=eff_sb,
                        clause_token_spans=clause_spans,
                        clause_mass_acc=clause_mass_acc,
                    )
                    step_res_last = yield BatchStepCursor(
                        slot=slot,
                        token_id=chunk_ids[-1],
                        resolved_bank=bank_key,
                        record_token=True,
                        sidecar_bank=eff_sb,
                        capture_sites=cap_sites,
                        capture_residual=cap_res,
                        active_thinking=active_think_last,
                        deflator=deflator,
                        observe_passive_v41=passive_v41,
                        clause_token_spans=clause_spans,
                        clause_mass_acc=clause_mass_acc,
                        anchor_site_steps=anchor_site_steps,
                        anchor_named_spans=anchor_named_spans,
                    )
                    return step_res_last.captured_sites, _pack_step_anchor(step_res_last)

                cs_out, _ = eng._forward_tokens(
                    bank_key,
                    chunk_ids,
                    slot=slot,
                    slot_id=slot_id,
                    sidecar_bank=eff_sb,
                    capture_sites=cap_sites,
                    capture_residual=cap_res,
                    active_thinking=active_think_last,
                    deflator=deflator if (active_think_last or passive_v41) else None,
                    deflator_last_token_only=True,
                    observe_passive_v41=passive_v41 and not active_think_last,
                    clause_token_spans=clause_spans,
                    clause_mass_acc=clause_mass_acc,
                )
                return cs_out, None

            want_digest_anchor = (
                need_anchors
                and AnchorKind.POST_PROBE_DIGEST.value in parsed_anchor_kinds
                and has_prior_tool_msg
            )
            handoff_logits_snapshot: torch.Tensor | None = None

            if open_thinking_envelope:

                # Beat 1 (Orient): prefill `<|message_model|><|content_thinking|>` under `role_stance_bank`
                open_think = [TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING]
                _, anc_open = yield from _forward_chunk_on_slot(
                    resolved_role_bank,
                    open_think,
                    active_think_last=True,
                    want_anchor=need_anchors,
                )
                if anc_open is not None:
                    captured_anchors_by_kind[AnchorKind.TURN_OPEN_THINK.value] = anc_open
                    if want_digest_anchor:
                        captured_anchors_by_kind[AnchorKind.POST_PROBE_DIGEST.value] = anc_open

                think_utf8 = IncrementalUtf8Decoder()
                think_pieces: list[str] = []
                saw_end_orient = max_orient_tokens == 0
                want_mid_anchor = need_anchors and "cot_mid_realization" in parsed_anchor_kinds
                for _ in range(max_orient_tokens):
                    t_logits = slot.last_logits.detach().float().clone()
                    eng.bitmask_buffer.apply_plain_and_stop_seal_inplace(
                        t_logits,
                        allow_stop=True,
                        legal_stop_token_ids=(TOK_END_MESSAGE,),
                        slot_idx=slot.bitmask_slot_idx,
                    )
                    t_tid = eng._sample_from_logits(
                        t_logits, temperature=temperature, min_p=min_p, generator=generator
                    )
                    if t_tid == TOK_END_MESSAGE:
                        saw_end_orient = True
                        break
                    orient_token_ids.append(t_tid)
                    think_pieces.append(think_utf8.push_token_bytes(eng._raw_token_bytes(t_tid), final=False))
                    step_r = yield BatchStepCursor(
                        slot=slot,
                        token_id=t_tid,
                        resolved_bank=resolved_role_bank,
                        record_token=True,
                        sidecar_bank=eff_sb,
                        active_thinking=True,
                        deflator=deflator,
                        clause_token_spans=clause_spans,
                        clause_mass_acc=clause_mass_acc,
                        anchor_site_steps=anchor_site_steps if want_mid_anchor else None,
                        anchor_named_spans=anchor_named_spans if want_mid_anchor else None,
                    )
                    if want_mid_anchor and (packed_mid := _pack_step_anchor(step_r)) is not None:
                        orient_anchor_snapshots.append(packed_mid)

                if want_mid_anchor and orient_anchor_snapshots:
                    captured_anchors_by_kind["cot_mid_realization"] = orient_anchor_snapshots[
                        len(orient_anchor_snapshots) // 2
                    ]
                orient_anchor_snapshots.clear()

                think_pieces.append(think_utf8.push_token_bytes(b"", final=True))
                orient_thinking_md = "".join(think_pieces)
                orient_truncated = (not saw_end_orient) and (max_orient_tokens > 0)
                thinking_truncated = orient_truncated

                # Beat 2 (Lookahead Opcode Latch): checkpoint tip, forward `[200010, 200001]`, sample legal `ExoChannel`
                tip_ckpt = capture_tip_crop_checkpoint(slot, max_crop_tokens=2, topology=eng.topology)
                pre_lookahead_clause_mass = clause_mass_acc.clone() if clause_mass_acc is not None else None
                post_think = [TOK_END_MESSAGE, TOK_MESSAGE_MODEL]
                cs_orient, anc_handoff = yield from _forward_chunk_on_slot(
                    resolved_orient_bank,
                    post_think,
                    cap_sites=capture_sites,
                    cap_res=capture_residual,
                    want_anchor=need_anchors,
                )
                if cs_orient:
                    captured_sites_final.update(cs_orient)
                if anc_handoff is not None:
                    captured_anchors_by_kind[AnchorKind.COT_END_HANDOFF.value] = anc_handoff
            else:
                orient_truncated = False
                tip_ckpt = None
                pre_lookahead_clause_mass = None
                open_turn = [TOK_MESSAGE_MODEL]
                cs_orient, anc_open = yield from _forward_chunk_on_slot(
                    resolved_orient_bank,
                    open_turn,
                    cap_sites=capture_sites,
                    cap_res=capture_residual,
                    active_think_last=(raw_deflator_spec is not None),
                    passive_v41=(raw_deflator_spec is None),
                    want_anchor=need_anchors,
                )
                if cs_orient:
                    captured_sites_final.update(cs_orient)
                if anc_open is not None:
                    captured_anchors_by_kind[AnchorKind.COT_END_HANDOFF.value] = anc_open
                    if want_digest_anchor:
                        captured_anchors_by_kind[AnchorKind.POST_PROBE_DIGEST.value] = anc_open

            handoff_logits_snapshot = slot.last_logits.detach().clone() if slot.last_logits is not None else None
            tentative_branch = _sample_branch_from_logits(
                eng,
                branches,
                slot.last_logits,
                temperature=temperature,
                min_p=min_p,
                generator=lookahead_generator if lookahead_generator is not None else generator,
            )
            chosen_branch = tentative_branch
            executed_plan_gear = None

            # Beat 3 (Conditional Intra-CoT Gear-Shift + Post-Plan Opcode Re-Sample):
            tentative_gear = tentative_branch.plan_gear_shift
            if tentative_gear is not None and open_thinking_envelope and tip_ckpt is not None:
                executed_plan_gear = tentative_gear
                crop_tip_exact(slot, 2, tip_ckpt, topology=eng.topology)
                if clause_mass_acc is not None and pre_lookahead_clause_mass is not None:
                    clause_mass_acc.copy_(pre_lookahead_clause_mass)
                resolved_plan_bank = eff_sb.resolve_bank_key(executed_plan_gear.plan_bank)
                if executed_plan_gear.arm_visit41_deflator and deflator is not None:
                    deflator.arm(reset_window_budget=(raw_deflator_spec is None))
                elif raw_deflator_spec is None and deflator is not None:
                    deflator.disarm_explicit()

                plan_hdr_token_ids = eng.plain_codec.encode_plain(executed_plan_gear.section_header_markdown)
                if plan_hdr_token_ids:
                    _, anc_plan_hdr = yield from _forward_chunk_on_slot(
                        resolved_plan_bank,
                        plan_hdr_token_ids,
                        want_anchor=(need_anchors and "cot_mid_realization" not in captured_anchors_by_kind),
                    )
                    if anc_plan_hdr is not None and "cot_mid_realization" not in captured_anchors_by_kind:
                        captured_anchors_by_kind["cot_mid_realization"] = anc_plan_hdr

                plan_utf8 = IncrementalUtf8Decoder()
                plan_pieces: list[str] = []
                saw_end_plan = executed_plan_gear.max_plan_tokens == 0
                for _ in range(executed_plan_gear.max_plan_tokens):
                    p_logits = slot.last_logits.detach().float().clone()
                    eng.bitmask_buffer.apply_plain_and_stop_seal_inplace(
                        p_logits,
                        allow_stop=True,
                        legal_stop_token_ids=(TOK_END_MESSAGE,),
                        slot_idx=slot.bitmask_slot_idx,
                    )
                    pl_tid = eng._sample_from_logits(
                        p_logits, temperature=temperature, min_p=min_p, generator=generator
                    )
                    if pl_tid == TOK_END_MESSAGE:
                        saw_end_plan = True
                        break
                    plan_body_token_ids.append(pl_tid)
                    plan_pieces.append(plan_utf8.push_token_bytes(eng._raw_token_bytes(pl_tid), final=False))
                    yield BatchStepCursor(
                        slot=slot,
                        token_id=pl_tid,
                        resolved_bank=resolved_plan_bank,
                        record_token=True,
                        sidecar_bank=eff_sb,
                        active_thinking=True,
                        deflator=deflator,
                        clause_token_spans=clause_spans,
                        clause_mass_acc=clause_mass_acc,
                    )

                plan_pieces.append(plan_utf8.push_token_bytes(b"", final=True))
                plan_body_text = "".join(plan_pieces)
                plan_truncated = (not saw_end_plan) and (executed_plan_gear.max_plan_tokens > 0)
                thinking_truncated = orient_truncated or plan_truncated
                if plan_hdr_token_ids or plan_body_token_ids:
                    plan_section_md = executed_plan_gear.section_header_markdown + plan_body_text

                post_plan_think = [TOK_END_MESSAGE, TOK_MESSAGE_MODEL]
                cs_re_orient, anc_re_handoff = yield from _forward_chunk_on_slot(
                    resolved_orient_bank,
                    post_plan_think,
                    cap_sites=capture_sites,
                    cap_res=capture_residual,
                    want_anchor=need_anchors,
                )
                if cs_re_orient:
                    captured_sites_final.update(cs_re_orient)
                if anc_re_handoff is not None:
                    captured_anchors_by_kind[AnchorKind.COT_END_HANDOFF.value] = anc_re_handoff

                handoff_logits_snapshot = slot.last_logits.detach().clone() if slot.last_logits is not None else None
                chosen_branch = _sample_branch_from_logits(
                    eng,
                    branches,
                    slot.last_logits,
                    temperature=temperature,
                    min_p=min_p,
                    generator=generator,
                )

            # Forward single-token `ExoChannel` opcode (`ModeLabel`) under `OrientTrunk`:
            chosen_tok_id = chosen_branch.token_id
            if AnchorKind.COT_END_HANDOFF.value in captured_anchors_by_kind:
                captured_anchors_by_kind[AnchorKind.COT_END_HANDOFF.value].emitted_token_id = int(
                    chosen_tok_id
                )
            want_hinge_anchor = need_anchors and "code_fence_hinge" in parsed_anchor_kinds
            mode_step_res = yield BatchStepCursor(
                slot=slot,
                token_id=chosen_tok_id,
                resolved_bank=resolved_orient_bank,
                record_token=True,
                sidecar_bank=eff_sb,
                clause_token_spans=clause_spans,
                clause_mass_acc=clause_mass_acc,
                anchor_site_steps=anchor_site_steps if want_hinge_anchor else None,
                anchor_named_spans=anchor_named_spans if want_hinge_anchor else None,
            )
            if want_hinge_anchor and (packed_mode := _pack_step_anchor(mode_step_res)) is not None:
                captured_anchors_by_kind["code_fence_hinge"] = packed_mode

            # Beat 4 (Direct Held-Karp Payload):
            resolved_payload_bank = eff_sb.resolve_bank_key(chosen_branch.payload_bank)
            matcher = eng.grammar_cache.acquire_matcher(chosen_branch.payload_grammar)
            hud_token_ids: list[int] = []
            injected_hud: str | None = None
            if chosen_branch.prefill_hud_text is not None:
                hud_token_ids = eng.plain_codec.encode_plain(chosen_branch.prefill_hud_text)
                if hud_token_ids:
                    if matcher is not None:
                        matcher = eng.grammar_cache.fast_forward_prefix(
                            matcher,
                            header_prefix_text=chosen_branch.prefill_hud_text,
                            header_token_ids=hud_token_ids,
                            ll_tokenizer=eng.ll_tokenizer,
                        )
                    _, anc_hud = yield from _forward_chunk_on_slot(
                        resolved_payload_bank,
                        hud_token_ids,
                        want_anchor=want_hinge_anchor,
                    )
                    if anc_hud is not None:
                        captured_anchors_by_kind["code_fence_hinge"] = anc_hud
                    injected_hud = chosen_branch.prefill_hud_text

            payload_token_ids: list[int] = []
            payload_utf8 = IncrementalUtf8Decoder()
            payload_pieces: list[str] = []
            closed_with_end_msg = False
            require_non_ws = matcher is None
            has_non_ws_payload = False
            recorded_unforced_hinge = False

            while len(payload_token_ids) < chosen_branch.max_payload_tokens:
                if (
                    matcher is not None
                    and not matcher.is_accepting()
                    and hasattr(matcher, "compute_ff_tokens")
                ):
                    rem_budget = chosen_branch.max_payload_tokens - len(payload_token_ids)
                    ff_raw = [
                        int(t)
                        for t in itertools.takewhile(
                            lambda tok: 0 <= int(tok) < eng.natural_vocab_limit,
                            matcher.compute_ff_tokens(),
                        )
                    ]
                    if 0 < len(ff_raw) <= rem_budget:
                        ff_tids = ff_raw
                        if not matcher.consume_tokens(ff_tids):
                            raise RuntimeError(
                                f"llguidance matcher rejected ff_tokens {ff_tids}: {matcher.get_error()}"
                            )
                        for ft in ff_tids:
                            piece = payload_utf8.push_token_bytes(eng._raw_token_bytes(ft), final=False)
                            if piece.strip():
                                has_non_ws_payload = True
                            payload_pieces.append(piece)
                        payload_token_ids.extend(ff_tids)
                        _, anc_ff = yield from _forward_chunk_on_slot(
                            resolved_payload_bank,
                            ff_tids,
                            want_anchor=(want_hinge_anchor and not recorded_unforced_hinge),
                        )
                        if anc_ff is not None and not recorded_unforced_hinge:
                            captured_anchors_by_kind["code_fence_hinge"] = anc_ff
                        continue

                step_idx = len(payload_token_ids)
                p_logits = slot.last_logits.detach().float().clone()
                if require_non_ws and not has_non_ws_payload:
                    eng.bitmask_buffer.apply_plain_and_stop_seal_inplace(
                        p_logits,
                        allow_stop=False,
                        legal_stop_token_ids=(TOK_END_MESSAGE,),
                        slot_idx=slot.bitmask_slot_idx,
                    )
                    for ws_str in (" ", "\t", "\n", "\r"):
                        if step_idx == chosen_branch.max_payload_tokens - 1:
                            for ws_tid in eng.plain_codec.encode_plain(ws_str):
                                if 0 <= ws_tid < int(p_logits.shape[-1]):
                                    p_logits[ws_tid] = float("-inf")
                else:
                    eng.bitmask_buffer.apply_matcher_mask_inplace(
                        matcher,
                        p_logits,
                        legal_stop_token_ids=(TOK_END_MESSAGE,),
                        slot_idx=slot.bitmask_slot_idx,
                    )
                p_tid = eng._sample_from_logits(
                    p_logits,
                    temperature=temperature,
                    min_p=min_p,
                    generator=generator,
                    empty_error="No legal payload tokens remain under payload_grammar",
                )
                if p_tid == TOK_END_MESSAGE:
                    closed_with_end_msg = True
                    break
                if matcher is not None:
                    if not matcher.consume_token(p_tid):
                        payload_utf8.reset()
                        slot.utf8_decoder.reset()
                        raise RuntimeError(
                            f"llguidance matcher rejected payload token {p_tid}: {matcher.get_error()}"
                        )
                recorded_unforced_hinge = True
                payload_token_ids.append(p_tid)
                piece = payload_utf8.push_token_bytes(eng._raw_token_bytes(p_tid), final=False)
                if piece.strip():
                    has_non_ws_payload = True
                payload_pieces.append(piece)
                yield BatchStepCursor(
                    slot=slot,
                    token_id=p_tid,
                    resolved_bank=resolved_payload_bank,
                    record_token=True,
                    sidecar_bank=eff_sb,
                    clause_token_spans=clause_spans,
                    clause_mass_acc=clause_mass_acc,
                )

            payload_pieces.append(payload_utf8.push_token_bytes(b"", final=True))
            raw_payload = "".join(payload_pieces)
            payload_truncated = not closed_with_end_msg

            # NEVER capture `post_probe_digest` on `close_tokens = [200010, 200006]` EOS before tool execution!
            close_tokens = [TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING]
            yield from _forward_chunk_on_slot(BASE_BANK, close_tokens, want_anchor=False)

            v41_max_lag4_cos: float | None = None
            if deflator is not None:
                summary = deflator.read_turn_summary_cpu()
                v41_max_lag4_cos = summary.v41_whitened_max_lag4_cos
                if summary.turn_vector_cpu is not None:
                    slot.visit41_turn_history.append(summary.turn_vector_cpu)
                    if len(slot.visit41_turn_history) > 16:
                        del slot.visit41_turn_history[: len(slot.visit41_turn_history) - 16]
                eng.last_visit41_telemetry = {
                    "steps_applied": summary.steps_applied,
                    "rut_events": summary.rut_events,
                    "max_adjacent_cosine": (
                        summary.v41_whitened_max_lag4_cos
                        if summary.v41_whitened_max_lag4_cos is not None
                        else -1.0
                    ),
                    "prior_turn_max_lag4_cos": summary.prior_turn_max_lag4_cos,
                    "intra_turn_max_lag4_cos": summary.intra_turn_max_lag4_cos,
                    "v41_whitened_max_lag4_cos": v41_max_lag4_cos,
                }

            eng._save_auto_boundary_snapshot(slot)
            post_snap_id = req.get("save_post_turn_snapshot")
            if post_snap_id is not None and str(post_snap_id).strip():
                slot.snapshots.save_snapshot(str(post_snap_id), slot)

            opcode_margin_logits, opcode_logits_13 = _compute_13_opcode_margin_and_map(
                handoff_logits_snapshot, EXO_CHANNEL_TOKEN_IDS
            )

            visit41_anchor_id: int | None = None
            visit41_valid = False
            states_blob_sha256: str | None = None
            present_anchor_kinds: list[str] = []
            anchor_valid_mask: list[bool] = []
            anchor_mask_dict: dict[str, bool] = {}
            anchor_ids_by_kind: dict[str, int] = {}
            anchor_token_indices: dict[str, int] = {}
            anchor_emitted_token_ids: dict[str, int] = {}
            top8_expert_fires: list[dict[str, Any]] = []
            attn_spans_out: list[dict[str, Any]] = []
            anchor_opcode_margins: dict[str, float | None] = {}

            if need_anchors and anchor_site_steps is not None:
                anchor_valid_mask = [kind in captured_anchors_by_kind for kind in parsed_anchor_kinds]
                anchor_mask_dict = {kind: (kind in captured_anchors_by_kind) for kind in parsed_anchor_kinds}
                seen_present: set[str] = set()
                for kind in parsed_anchor_kinds:
                    if kind in captured_anchors_by_kind and kind not in seen_present:
                        seen_present.add(kind)
                        present_anchor_kinds.append(kind)

                if present_anchor_kinds:
                    z_rows = [captured_anchors_by_kind[k].mlp_in_bf16 for k in present_anchor_kinds]
                    h_rows = [captured_anchors_by_kind[k].resid_post_bf16 for k in present_anchor_kinds]
                    if states_out_path is not None:
                        base_aid = append_turn_anchor_states_safetensors(
                            states_out_path, z_rows, h_rows, anchor_site_steps
                        )
                    else:
                        base_aid = eng._allocate_ephemeral_anchor_ids(len(z_rows))
                    if emit_states_blob:
                        blob_store = getattr(eng, "blob_store", None)
                        if blob_store is None:
                            raise RuntimeError("emit_states_blob requires an active BlobStore on engine")
                        tmp_st = blob_store.new_temp_path(prefix=".turn_states_", suffix=".safetensors")
                        write_turn_anchor_states_blob_file(tmp_st, z_rows, h_rows, anchor_site_steps)
                        states_blob_sha256, _ = blob_store.commit_local_file(tmp_st)

                    for idx_p, kind in enumerate(present_anchor_kinds):
                        anchor_ids_by_kind[kind] = int(base_aid + idx_p)
                        cap_item = captured_anchors_by_kind[kind]
                        if cap_item.tok_idx is not None:
                            anchor_token_indices[kind] = int(cap_item.tok_idx)
                        if cap_item.emitted_token_id is not None:
                            anchor_emitted_token_ids[kind] = int(cap_item.emitted_token_id)
                        if not visit41_valid and kind in (
                            AnchorKind.TURN_OPEN_THINK.value,
                            AnchorKind.COT_END_HANDOFF.value,
                        ):
                            visit41_anchor_id = int(base_aid + idx_p)
                            visit41_valid = True

                    top8_expert_fires, attn_spans_out, anchor_opcode_margins = _materialize_anchor_d1_telemetry(
                        present_kinds=present_anchor_kinds,
                        base_aid=base_aid,
                        captured_by_kind=captured_anchors_by_kind,
                        anchor_site_steps=anchor_site_steps,
                        topology=eng.topology,
                        handoff_opcode_margin=opcode_margin_logits,
                    )

            spans = _build_option_c_span_records(
                open_thinking_envelope=open_thinking_envelope,
                resolved_role_bank=resolved_role_bank,
                resolved_orient_bank=resolved_orient_bank,
                resolved_plan_bank=resolved_plan_bank,
                resolved_payload_bank=resolved_payload_bank,
                orient_token_ids=orient_token_ids,
                orient_thinking_md=orient_thinking_md,
                gear=executed_plan_gear,
                plan_hdr_token_ids=plan_hdr_token_ids,
                plan_body_token_ids=plan_body_token_ids,
                plan_section_md=plan_section_md,
                chosen_branch=chosen_branch,
                hud_token_ids=hud_token_ids,
                injected_hud=injected_hud,
                payload_token_ids=payload_token_ids,
                raw_payload=raw_payload,
                closed_with_end_msg=closed_with_end_msg,
                tok_message_model=TOK_MESSAGE_MODEL,
                tok_content_thinking=TOK_CONTENT_THINKING,
                tok_end_message=TOK_END_MESSAGE,
                tok_model_end_sampling=TOK_MODEL_END_SAMPLING,
            )

            seq_len_after = int(slot.cache.get_seq_length())
            span_tok_total = sum(len(sp["token_ids"]) for sp in spans)
            if seq_len_after - seq_len_before != span_tok_total:
                raise RuntimeError(
                    f"KV/span token conservation violated on slot {slot_id!r}: "
                    f"seq_len_after ({seq_len_after}) - seq_len_before ({seq_len_before}) != span_tokens ({span_tok_total})"
                )
            if len(slot.session_token_ids) != seq_len_after:
                raise RuntimeError(
                    f"session_token_ids length ({len(slot.session_token_ids)}) != seq_len_after ({seq_len_after}) on slot {slot_id!r}"
                )
            if hasattr(eng, "_commit_slot_lease"):
                eng._commit_slot_lease(slot, slot_id)

            out: dict[str, Any] = {
                "channel": chosen_branch.channel,
                "orient_thinking_md": orient_thinking_md,
                "raw_payload": raw_payload,
                "thinking_truncated": thinking_truncated,
                "payload_truncated": payload_truncated,
                "spans": spans,
                "seq_len_after": seq_len_after,
            }
            if executed_plan_gear is not None and tentative_branch.channel != chosen_branch.channel:
                out["pre_plan_channel"] = tentative_branch.channel
            if plan_section_md is not None:
                out["plan_section_md"] = plan_section_md
            if injected_hud is not None:
                out["injected_hud"] = injected_hud
            if opcode_margin_logits is not None:
                out["opcode_margin_logits"] = float(opcode_margin_logits)
            if opcode_logits_13:
                out["opcode_logits_13"] = opcode_logits_13
            if captured_sites_final:
                out["captured_sites"] = captured_sites_final
            if clause_mass_acc is not None:
                out["l23_clause_attn_mass"] = [float(v) for v in clause_mass_acc.detach().to(device="cpu").tolist()]
            if v41_max_lag4_cos is not None:
                out["v41_whitened_max_lag4_cos"] = float(v41_max_lag4_cos)
            if need_anchors:
                out["visit41_valid"] = bool(visit41_valid)
                out["captured_anchor_kinds"] = present_anchor_kinds
                out["anchor_valid_mask"] = anchor_valid_mask
                out["anchor_mask"] = anchor_mask_dict
                out["anchor_ids_by_kind"] = anchor_ids_by_kind
                if anchor_token_indices:
                    out["anchor_token_indices"] = anchor_token_indices
                if anchor_emitted_token_ids:
                    out["anchor_emitted_token_ids"] = anchor_emitted_token_ids
                out["top8_expert_fires"] = top8_expert_fires
                out["attn_spans"] = attn_spans_out
                out["anchor_opcode_margins"] = anchor_opcode_margins
            if visit41_anchor_id is not None:
                out["visit41_anchor_id"] = int(visit41_anchor_id)
            if states_blob_sha256 is not None:
                out["states_blob_sha256"] = states_blob_sha256
            return out
        except BaseException as exc:
            reason = (
                f"generate_span aborted ({type(exc).__name__}: {exc})"
                if str(exc)
                else f"generate_span aborted ({type(exc).__name__})"
            )
            if hasattr(eng, "_poison_slot"):
                eng._poison_slot(slot, reason)
            elif hasattr(slot, "mark_poisoned"):
                slot.mark_poisoned(reason)
            raise

    def run_single_span(self, req: dict[str, Any], *, kv_slot: str = "default") -> dict[str, Any]:
        """Drive 1 Option-C turn via `_drive_option_c_turn_coroutine` and attach `status = 'generated_span'`."""
        req_slot = req.get("kv_slot")
        eff_slot = _normalize_kv_slot_id(req_slot if req_slot is not None else kv_slot)
        if hasattr(self.engine, "_assert_slot_not_poisoned"):
            self.engine._assert_slot_not_poisoned(eff_slot)
        self.engine.select_kv_slot(eff_slot)
        coro = self._drive_option_c_turn_coroutine(req, eff_slot)
        try:
            demand = next(coro)
            while True:
                res = self.step_decode_batch([demand])[0]
                demand = coro.send(res)
        except StopIteration as stop:
            return {"status": "generated_span", **stop.value}
        finally:
            with suppress(Exception):
                coro.close()

    def generate_span_batch(
        self,
        specs: list[dict[str, Any]],
        *,
        default_kv_slot: str = "default",
    ) -> dict[str, Any]:
        """Drive $B$ concurrent Option-C `4`-beat turns across $B$ distinct `kv_slot`s via
        `step_decode_batch` (`[B, 1, D]`), returning `{'status': 'generated_span_batch', 'outputs': [...]}`."""
        if not isinstance(specs, list):
            raise ValueError("generate_span_batch requires a list of ExoIsaTurnRequestSpec objects")
        if not specs:
            return {"status": "generated_span_batch", "outputs": []}

        slot_ids: list[str] = []
        seen_slots: set[str] = set()
        for idx, spec in enumerate(specs):
            if not isinstance(spec, dict):
                raise ValueError(f"generate_span_batch specs[{idx}] must be a JSON object")
            raw_s = spec.get("kv_slot")
            sid = _normalize_kv_slot_id(raw_s if raw_s is not None else default_kv_slot)
            if sid in seen_slots:
                raise ValueError(
                    f"generate_span_batch requires distinct kv_slot IDs across specs; duplicate {sid!r}"
                )
            seen_slots.add(sid)
            slot_ids.append(sid)

        for sid in slot_ids:
            if hasattr(self.engine, "_assert_slot_not_poisoned"):
                self.engine._assert_slot_not_poisoned(sid)
            cancel_fn = getattr(self.engine, "_check_slot_cancelled", None)
            if callable(cancel_fn):
                cancel_fn(sid)

        prev_active_slot = self.engine._active_kv_slot_id
        b_total = len(specs)
        outputs: list[dict[str, Any] | None] = [None] * b_total
        active_coros: list[tuple[int, Generator[BatchStepCursor, BatchStepResult, dict[str, Any]], BatchStepCursor]] = []

        try:
            for idx, (spec, sid) in enumerate(zip(specs, slot_ids)):
                coro = self._drive_option_c_turn_coroutine(spec, sid)
                try:
                    first_demand = next(coro)
                    active_coros.append((idx, coro, first_demand))
                except StopIteration as stop:
                    outputs[idx] = stop.value

            while active_coros:
                batch_demands = [item[2] for item in active_coros]
                batch_results = self.step_decode_batch(batch_demands)
                next_active: list[
                    tuple[int, Generator[BatchStepCursor, BatchStepResult, dict[str, Any]], BatchStepCursor]
                ] = []
                for idx_ac, ((idx, coro, _), step_res) in enumerate(zip(active_coros, batch_results)):
                    try:
                        next_demand = coro.send(step_res)
                        next_active.append((idx, coro, next_demand))
                    except StopIteration as stop:
                        outputs[idx] = stop.value
                    except BaseException:
                        for _, rem_coro, _ in next_active:
                            with suppress(Exception):
                                rem_coro.close()
                        for _, rem_coro, _ in active_coros[idx_ac + 1 :]:
                            with suppress(Exception):
                                rem_coro.close()
                        active_coros = []
                        raise
                active_coros = next_active
        finally:
            for _, rem_coro, _ in active_coros:
                with suppress(Exception):
                    rem_coro.close()
            self.engine._active_kv_slot_id = prev_active_slot

        final_outputs: list[dict[str, Any]] = []
        for idx, item_out in enumerate(outputs):
            if item_out is None:
                raise RuntimeError(f"generate_span_batch coroutine {idx} exited without output")
            final_outputs.append(item_out)
        return {
            "status": "generated_span_batch",
            "outputs": final_outputs,
        }

    def generate_deflated_siblings(
        self,
        req: dict[str, Any],
        *,
        default_kv_slot: str = "default",
    ) -> dict[str, Any]:
        """Execute two-stage `GenerateDeflatedSiblings` (`ADR-03`, `ADR-10`, `D1`, `D4`, `D5`) over
        `SharedPrefixRadixBranchCache`:
        - Stage A (`0..stem_tokens` sequential stems): harvest orthogonal `Visit-41` (`17@2` `resid_post`)
          commitment vectors via `GpuVisit41DeflationStepper` + `fp64` `CGS2`, leaving `slot.cache` untouched.
        - Stage B (`[B <= K, 1, D]` batched continuation): complete all `K` siblings' Option-C `4`-beat turns."""
        from ..engine import (
            DEFAULT_EXO_MAX_TURN_TOKENS,
            DEFAULT_EXO_MIN_P,
            DEFAULT_EXO_TEMPERATURE,
            EXO_CHANNEL_TOKEN_IDS,
            TOK_CONTENT_THINKING,
            TOK_END_MESSAGE,
            TOK_MESSAGE_MODEL,
            TOK_MESSAGE_TOOL,
            TOK_MODEL_END_SAMPLING,
            _parse_site_coord_item,
        )

        if not isinstance(req, dict):
            raise ValueError("generate_deflated_siblings requires a JSON request object")
        inner = req["request"] if isinstance(req.get("request"), dict) else req

        base_turn = inner.get("base_turn")
        if not isinstance(base_turn, dict):
            raise ValueError("generate_deflated_siblings requires a JSON object in 'base_turn'")

        if "k_siblings" not in inner or inner["k_siblings"] is None:
            raise ValueError("generate_deflated_siblings requires 'k_siblings'")
        k_siblings = int(inner["k_siblings"])
        if not 1 <= k_siblings <= MAX_DEFLATED_SIBLINGS:
            raise ValueError(
                f"ExoDeflatedSiblingsRequest.k_siblings ({k_siblings}) must be in 1..={MAX_DEFLATED_SIBLINGS}"
            )

        stem_raw = inner.get("stem_tokens", DEFAULT_DEFLATOR_STEM_TOKENS)
        stem_tokens = int(DEFAULT_DEFLATOR_STEM_TOKENS if stem_raw is None else stem_raw)
        if not 1 <= stem_tokens <= MAX_DEFLATED_SIBLING_STEM_TOKENS:
            raise ValueError(
                f"ExoDeflatedSiblingsRequest.stem_tokens ({stem_tokens}) must be in 1..={MAX_DEFLATED_SIBLING_STEM_TOKENS}"
            )

        from worker_common.banks import DiscoveryArm
        from worker_common.deflation import sample_sham_orthonormal_basis, validate_discovery_arm_and_gamma

        arm_raw = inner.get("arm", req.get("arm"))
        arm_alias = str(arm_raw).strip().lower() if arm_raw is not None else DiscoveryArm.DEFLATED.value
        if arm_alias == "active":
            arm_alias = DiscoveryArm.DEFLATED.value
        elif arm_alias == "sham":
            arm_alias = DiscoveryArm.SHAM_DEFLATE.value
        gamma_raw = inner.get(
            "gamma",
            0.0
            if arm_alias == DiscoveryArm.RANDOM.value
            else DEFAULT_DEFLATED_SIBLING_GAMMA,
        )
        if arm_alias == DiscoveryArm.SHAM_DEFLATE.value and gamma_raw is not None:
            gamma_f = float(gamma_raw)
            if not math.isfinite(gamma_f) or not 0.0 <= gamma_f <= 2.0:
                raise ValueError(
                    f"ExoDeflatedSiblingsRequest: gamma ({gamma_raw!r}) for sham_deflate must lie in [0.0, 2.0]"
                )
            if gamma_f == 0.0:
                arm_mode, gamma = DiscoveryArm.SHAM_DEFLATE.value, 0.0
            else:
                try:
                    arm_mode, gamma = validate_discovery_arm_and_gamma(arm_alias, gamma_raw)
                except ValueError as exc:
                    raise ValueError(f"ExoDeflatedSiblingsRequest: {exc}") from exc
        else:
            try:
                arm_mode, gamma = validate_discovery_arm_and_gamma(arm_alias, gamma_raw)
            except ValueError as exc:
                raise ValueError(f"ExoDeflatedSiblingsRequest: {exc}") from exc

        whitener_spec = inner.get("whitener_spec")
        if whitener_spec is not None:
            if not isinstance(whitener_spec, dict):
                raise ValueError("ExoDeflatedSiblingsRequest.whitener_spec must be a JSON object or null")
            ws_gamma = float(whitener_spec.get("gamma", 1.0))
            if not math.isfinite(ws_gamma) or ws_gamma < 0.0:
                raise ValueError(f"whitener_spec.gamma ({ws_gamma}) must be finite and >= 0.0")
            ws_lag = int(whitener_spec.get("max_rut_lag", DEFAULT_MAX_RUT_LAG))
            if ws_lag < 1:
                raise ValueError("whitener_spec.max_rut_lag must be >= 1")
            ws_thresh = whitener_spec.get("rut_cosine_threshold")
            if ws_thresh is not None and not math.isfinite(float(ws_thresh)):
                raise ValueError("whitener_spec.rut_cosine_threshold must be finite")
            for row in whitener_spec.get("prior_whitened_vectors") or ():
                if not isinstance(row, (list, tuple)) or any(not math.isfinite(float(v)) for v in row):
                    raise ValueError("whitener_spec.prior_whitened_vectors contains non-finite value")

        raw_branches = base_turn.get("branches")
        if not isinstance(raw_branches, list) or not raw_branches:
            raise ValueError("generate_deflated_siblings requires non-empty base_turn.branches")

        eng = self.engine
        branches = []
        seen_channels: set[str] = set()
        for raw_b in raw_branches:
            parsed_b = eng._parse_exo_isa_branch(raw_b)
            if parsed_b.channel in seen_channels:
                raise ValueError(
                    f"Duplicate ExoChannel {parsed_b.channel!r} in ExoDeflatedSiblingsRequest.base_turn.branches"
                )
            seen_channels.add(parsed_b.channel)
            branches.append(parsed_b)

        sampling = base_turn.get("sampling") if isinstance(base_turn.get("sampling"), dict) else {}
        temperature = float(
            sampling["temperature"]
            if "temperature" in sampling and sampling["temperature"] is not None
            else (
                base_turn["temperature"]
                if "temperature" in base_turn and base_turn["temperature"] is not None
                else DEFAULT_EXO_TEMPERATURE
            )
        )
        if not math.isfinite(temperature) or temperature < 0.0:
            raise ValueError(f"base_turn.sampling.temperature ({temperature}) must be finite and >= 0.0")
        min_p_raw = sampling.get("min_p", base_turn.get("min_p", DEFAULT_EXO_MIN_P))
        min_p: float | None = float(min_p_raw) if min_p_raw is not None else None
        if min_p is not None and (not math.isfinite(min_p) or not 0.0 <= min_p <= 1.0):
            raise ValueError(f"base_turn.sampling.min_p ({min_p}) must be finite and in 0.0..=1.0")

        raw_slot = (
            base_turn.get("kv_slot")
            if base_turn.get("kv_slot") is not None
            else (
                inner.get("kv_slot")
                if inner.get("kv_slot") is not None
                else req.get("kv_slot", default_kv_slot)
            )
        )
        slot_id = _normalize_kv_slot_id(raw_slot)
        if hasattr(eng, "_assert_slot_not_poisoned"):
            eng._assert_slot_not_poisoned(slot_id)
        cancel_fn = getattr(eng, "_check_slot_cancelled", None)
        if callable(cancel_fn):
            cancel_fn(slot_id)

        raw_target_slots = inner.get("target_kv_slots") or []
        if not isinstance(raw_target_slots, list):
            raise ValueError("ExoDeflatedSiblingsRequest.target_kv_slots must be a list of slot IDs")
        target_kv_slots: list[str] = []
        if raw_target_slots:
            if len(raw_target_slots) != k_siblings:
                raise ValueError(
                    f"ExoDeflatedSiblingsRequest.target_kv_slots len ({len(raw_target_slots)}) != k_siblings ({k_siblings})"
                )
            seen_targets: set[str] = set()
            for idx_ts, raw_ts in enumerate(raw_target_slots):
                if raw_ts is None or not str(raw_ts).strip():
                    raise ValueError(f"ExoDeflatedSiblingsRequest.target_kv_slots[{idx_ts}] must be non-empty")
                norm_ts = _normalize_kv_slot_id(raw_ts)
                if norm_ts in seen_targets:
                    raise ValueError(f"Duplicate target_kv_slot {norm_ts!r} in ExoDeflatedSiblingsRequest")
                seen_targets.add(norm_ts)
                if hasattr(eng, "_assert_slot_not_poisoned"):
                    eng._assert_slot_not_poisoned(norm_ts)
                if callable(cancel_fn):
                    cancel_fn(norm_ts)
                target_kv_slots.append(norm_ts)

        raw_baseline_spans = inner.get("baseline_turn_spans") or []
        if not isinstance(raw_baseline_spans, list):
            raise ValueError("ExoDeflatedSiblingsRequest.baseline_turn_spans must be a list of span objects")
        if slot_id not in eng._kv_slots:
            eng._kv_slots[slot_id] = eng._new_slot_state()
        slot = eng._kv_slots[slot_id]
        eng._ensure_slot_resident(slot)
        eff_sb = eng.resolve_slot_sidecar_bank(
            slot,
            req=(
                base_turn
                if any(
                    k in base_turn
                    for k in ("cartridge_overlay", "cartridge_blob_sha256", "overlay_cartridge_blob_sha256", "use_stock_overlay")
                )
                else inner
            ),
        )
        eng._guard_exo_isa_branches_ready(
            branches,
            allow_unpatched_override=bool(
                base_turn.get("allow_unpatched_exo_isa", inner.get("allow_unpatched_exo_isa", False))
            ),
            sidecar_bank=eff_sb,
        )

        shared_prefix_seq_len = int(slot.cache.get_seq_length()) if slot.cache is not None else 0
        has_prior_tool_msg = any(
            int(t) == TOK_MESSAGE_TOOL for t in slot.session_token_ids[:shared_prefix_seq_len]
        )
        dev = eng.device
        topo = eng.topology
        total_steps = topo.total_visit_steps
        d_model = eng.d_model
        dtype = next(eng.text_model.parameters()).dtype

        resolved_role_bank = eff_sb.resolve_bank_key(base_turn.get("role_stance_bank", BASE_BANK))
        resolved_orient_bank = eff_sb.resolve_bank_key(
            base_turn.get("orient_bank", ORIENT_TRUNK_BANK)
        )

        parsed_effort = _parse_optional_turn_effort(
            base_turn.get("effort", inner.get("effort", req.get("effort")))
        )
        raw_open_env = base_turn.get("open_thinking_envelope")
        if parsed_effort is not None and parsed_effort == 0.0:
            max_orient_tokens = 0
            open_thinking_envelope = False
        elif raw_open_env is False:
            max_orient_tokens = 0
            open_thinking_envelope = False
        else:
            max_orient_tokens = max(
                0, int(base_turn.get("max_orient_thinking_tokens", DEFAULT_EXO_MAX_TURN_TOKENS))
            )
            open_thinking_envelope = (
                bool(raw_open_env)
                if raw_open_env is not None
                else (max_orient_tokens > 0 or any(b.plan_gear_shift is not None for b in branches))
            )

        capture_sites = [_parse_site_coord_item(x) for x in (base_turn.get("capture_sites") or [])]
        site_target_map: dict[int, str] = {
            coord_to_visit_step(coord, topo): coord.to_canonical_wire_key() for coord in capture_sites
        }
        capture_residual = bool(base_turn.get("capture_residual", False))
        clause_spans = parse_clause_token_spans(base_turn.get("clause_token_spans"))

        raw_anchor_kinds = (
            base_turn.get("capture_anchor_kinds") or base_turn.get("anchor_kinds") or []
        )
        parsed_anchor_kinds = [normalize_anchor_kind(k) for k in raw_anchor_kinds]
        emit_states_blob = bool(base_turn.get("emit_states_blob", False))
        raw_states_out = base_turn.get("states_safetensors_out")
        states_out_path = (
            Path(str(raw_states_out))
            if raw_states_out is not None and str(raw_states_out).strip()
            else None
        )
        if states_out_path is not None:
            states_out_path.parent.mkdir(parents=True, exist_ok=True)
        need_anchors = bool(parsed_anchor_kinds) or (states_out_path is not None) or emit_states_blob
        if need_anchors and not parsed_anchor_kinds:
            parsed_anchor_kinds = [
                AnchorKind.TURN_OPEN_THINK.value
                if open_thinking_envelope
                else AnchorKind.COT_END_HANDOFF.value
            ]
        raw_explicit_anchor_steps = base_turn.get("anchor_site_steps")
        anchor_site_steps: list[int] | None = (
            [int(s) for s in raw_explicit_anchor_steps]
            if (need_anchors and raw_explicit_anchor_steps)
            else (
                resolve_anchor_site_steps(states_out_path, capture_sites, total_steps, topo)
                if need_anchors
                else None
            )
        )
        anchor_step_pos: dict[int, int] | None = (
            {int(s): i for i, s in enumerate(anchor_site_steps)} if anchor_site_steps else None
        )
        want_mid_anchor = need_anchors and AnchorKind.COT_MID_REALIZATION.value in parsed_anchor_kinds
        want_hinge_anchor = need_anchors and AnchorKind.CODE_FENCE_HINGE.value in parsed_anchor_kinds
        want_digest_anchor = (
            need_anchors
            and AnchorKind.POST_PROBE_DIGEST.value in parsed_anchor_kinds
            and has_prior_tool_msg
        )
        anchor_named_spans = (
            _discover_semantic_spans_from_tokens(
                slot.session_token_ids[:shared_prefix_seq_len], clause_spans
            )
            if need_anchors
            else []
        )

        max_plan_hdr_len = 0
        max_plan_budget = 0
        max_hud_len = 0
        max_payload_budget = 0
        for b in branches:
            if b.plan_gear_shift is not None:
                max_plan_budget = max(max_plan_budget, b.plan_gear_shift.max_plan_tokens)
                max_plan_hdr_len = max(
                    max_plan_hdr_len,
                    len(eng.plain_codec.encode_plain(b.plan_gear_shift.section_header_markdown)),
                )
            if b.prefill_hud_text is not None:
                max_hud_len = max(max_hud_len, len(eng.plain_codec.encode_plain(b.prefill_hud_text)))
            max_payload_budget = max(max_payload_budget, b.max_payload_tokens)

        max_delta_tokens = max(
            32,
            2
            + max_orient_tokens
            + 2
            + max_plan_hdr_len
            + max_plan_budget
            + 2
            + 1
            + max_hud_len
            + max_payload_budget
            + 4,
        )

        raw_seed_base = inner.get("seed_base")
        if raw_seed_base is None:
            raw_seed_base = sampling.get("seed", base_turn.get("seed"))
        effective_seed_base = int(raw_seed_base) if raw_seed_base is not None else (int(torch.seed()) & 0x7FFF_FFFF)

        generators: list[torch.Generator] = []
        lookahead_generators: list[torch.Generator] = []
        lane_seeds: list[int] = []
        for k in range(k_siblings):
            lane_seed_k = (effective_seed_base + k) % (1 << 64)
            lane_seeds.append(lane_seed_k)
            generators.append(_make_seeded_generator(lane_seed_k, dev))
            lookahead_generators.append(
                _make_seeded_generator((lane_seed_k + 503) % (1 << 64), dev)
            )

        prior_v41_hist = list(slot.visit41_turn_history)
        has_custom_whitener = False
        mu_dev = torch.zeros((d_model,), dtype=torch.float64, device=dev)
        sigma_inv_sqrt_dev: torch.Tensor | None = None
        sigma_inv_is_identity = True
        explicit_outlier_coords: tuple[int, ...] | None = None
        eff_max_rut_lag = DEFAULT_MAX_RUT_LAG
        q_prior = torch.empty((d_model, 0), dtype=torch.float64, device=dev)

        if whitener_spec is not None:
            tmpl = GpuVisit41DeflationStepper.from_wire_spec(
                whitener_spec,
                d_model=d_model,
                device=dev,
                max_tokens=stem_tokens,
                stem_tokens=stem_tokens,
                prior_turn_history=prior_v41_hist,
                blob_store=getattr(eng, "blob_store", None),
            )
            assert tmpl is not None
            mu_dev = tmpl.mu_bg
            sigma_inv_sqrt_dev = tmpl.sigma_inv_sqrt
            sigma_inv_is_identity = tmpl.sigma_inv_is_identity
            explicit_outlier_coords = tmpl._explicit_outlier_coords
            eff_max_rut_lag = tmpl.max_rut_lag
            q_prior = tmpl.q_eff
            has_custom_whitener = bool(
                whitener_spec.get("safetensors_path")
                or whitener_spec.get("safetensors_blob_sha256")
            )

        def _vec_1d(t_1d: torch.Tensor) -> list[float]:
            return [float(x) for x in t_1d.detach().to("cpu", dtype=torch.float32).tolist()]

        with _slot_lease_guard(eng, slot, slot_id, op_name="generate_deflated_siblings"), torch.no_grad():
            if slot.cache is None:
                slot.cache = create_inkling_loop_cache(eng.text_config, device=eng.device)
            else:
                upgrade_inkling_cache_inplace(slot.cache, eng.text_config, device=eng.device)
            enforce_no_record_past(slot.cache)
            pre_snap_id = base_turn.get("save_pre_turn_snapshot")
            if pre_snap_id is not None and str(pre_snap_id).strip():
                slot.snapshots.save_snapshot(str(pre_snap_id), slot)
            radix_cache = SharedPrefixRadixBranchCache.from_prefilled_cache(
                slot.cache,
                eng.text_config,
                k_siblings=k_siblings,
                max_delta_tokens=max_delta_tokens,
                device=dev,
                kv_dtype=dtype,
                topology=topo,
                max_crop_history=4,
            )

            cur_logits: list[torch.Tensor] = [
                torch.zeros((eng.unpadded_vocab_size,), dtype=torch.float32, device=dev)
                for _ in range(k_siblings)
            ]
            captured_sites_per_sib: list[dict[str, dict[str, list[float]]]] = [
                {} for _ in range(k_siblings)
            ]
            clause_mass_per_sib: list[torch.Tensor] | None = (
                [torch.zeros((len(clause_spans),), dtype=torch.float64, device=dev) for _ in range(k_siblings)]
                if clause_spans
                else None
            )
            captured_anchors_per_sib: list[dict[str, _CapturedAnchorPayload]] = [
                {} for _ in range(k_siblings)
            ]
            orient_mid_snaps_per_sib: list[list[_CapturedAnchorPayload]] = [
                [] for _ in range(k_siblings)
            ]
            handoff_logits_per_sib: list[torch.Tensor | None] = [None for _ in range(k_siblings)]
            global_visits_tuple = tuple(
                v_i
                for v_i in range(total_steps)
                if not getattr(
                    eng.text_model.layers[visit_step_to_coord(v_i, topo).layer].self_attn,
                    "is_sliding",
                    False,
                )
            )
            global_visit_pos = {v_i: idx for idx, v_i in enumerate(global_visits_tuple)}
            n_global_heads = int(getattr(eng.text_config, "num_attention_heads", 4))

            def _step_radix_1tok(
                active_sibs: list[int],
                token_ids: list[int],
                resolved_banks: list[str],
                *,
                active_steppers: list[GpuVisit41DeflationStepper | None] | None = None,
                passive_steppers: list[GpuVisit41DeflationStepper | None] | None = None,
                want_site_capture: bool = False,
                anchor_mask: list[bool] | None = None,
            ) -> tuple[
                list[dict[str, dict[str, list[float]]]],
                list[_CapturedAnchorPayload | None],
            ]:
                b_act = len(active_sibs)
                if b_act == 0:
                    return [], []
                cancel_fn = getattr(eng, "_check_slot_cancelled", None)
                if cancel_fn is not None:
                    cancel_fn(slot_id)
                if b_act > self.max_observed_batch_size:
                    self.max_observed_batch_size = b_act
                self.total_batched_steps += 1
                pre_step_tok_idx = [
                    shared_prefix_seq_len + radix_cache.sibling_delta_len(sib_k)
                    for sib_k in active_sibs
                ]

                if b_act == 1:
                    radix_cache.set_single_sibling_mode(active_sibs[0])
                    inp_batch = torch.full((1, 1), int(token_ids[0]), dtype=torch.long, device=dev)
                else:
                    radix_cache.set_batched_siblings_mode(active_sibs)
                    inp_batch = torch.cat(
                        [torch.full((1, 1), int(tid), dtype=torch.long, device=dev) for tid in token_ids],
                        dim=0,
                    )

                step_site_caps: list[dict[str, dict[str, list[float]]]] = [{} for _ in range(b_act)]
                anc_z_list: list[torch.Tensor | None] = [None] * b_act
                anc_h_list: list[torch.Tensor | None] = [None] * b_act
                anc_ri_list: list[torch.Tensor | None] = [None] * b_act
                anc_rw_list: list[torch.Tensor | None] = [None] * b_act
                anc_ga_list: list[torch.Tensor | None] = [None] * b_act
                any_want_anchor = False
                if anchor_step_pos is not None and anchor_mask is not None:
                    n_anc = len(anchor_step_pos)
                    for local_i, want_a in enumerate(anchor_mask):
                        if want_a:
                            any_want_anchor = True
                            anc_z_list[local_i] = torch.empty((n_anc, d_model), dtype=torch.bfloat16, device=dev)
                            anc_h_list[local_i] = torch.empty((n_anc, d_model), dtype=torch.bfloat16, device=dev)
                            anc_ri_list[local_i] = torch.full((n_anc, 8), 255, dtype=torch.int32, device=dev)
                            anc_rw_list[local_i] = torch.zeros((n_anc, 8), dtype=torch.float32, device=dev)
                            if anchor_named_spans and global_visits_tuple:
                                anc_ga_list[local_i] = torch.zeros(
                                    (len(global_visits_tuple), n_global_heads, len(anchor_named_spans)),
                                    dtype=torch.float32,
                                    device=dev,
                                )

                def _sidecar_hook(
                    v_step: int,
                    layer_idx: int,
                    post_mlp: torch.Tensor,
                    z_pre: torch.Tensor,
                ) -> torch.Tensor:
                    return self._apply_batched_sidecar_at_visit(
                        v_step,
                        layer_idx,
                        post_mlp,
                        z_pre,
                        resolved_banks,
                        slot_sidecar_banks=[eff_sb] * b_act,
                    )

                def _exec_radix_visit(ctx: VisitCallContext) -> LayerVisitResult:
                    want_r = any_want_anchor and anchor_step_pos is not None and ctx.visit_idx in anchor_step_pos
                    v_res = execute_visit_subblocks(
                        ctx,
                        attn_and_post_conv_fn=radix_cache._forward_attn_and_post_conv,
                        post_mlp_conv_fn=radix_cache._forward_post_mlp_conv,
                        post_mlp_hook=_sidecar_hook,
                        capture_router=want_r,
                    )
                    v_step = ctx.visit_idx
                    h_out = v_res.hidden_states
                    z_pre = v_res.mlp_in
                    assert z_pre is not None

                    if v_step == VISIT_41_COMMITMENT_IDX:
                        if active_steppers is not None:
                            h_cloned: torch.Tensor | None = None
                            for local_i, stp in enumerate(active_steppers):
                                if stp is None:
                                    continue
                                upd = stp.step_visit(v_step, h_out[local_i : local_i + 1], active_thinking=True)
                                if upd is not h_out[local_i : local_i + 1]:
                                    if h_cloned is None:
                                        h_cloned = h_out.clone()
                                    h_cloned[local_i : local_i + 1] = upd
                            if h_cloned is not None:
                                h_out = h_cloned
                                v_res.hidden_states = h_out
                        if passive_steppers is not None:
                            for local_i, stp in enumerate(passive_steppers):
                                if stp is not None and (
                                    active_steppers is None or active_steppers[local_i] is None
                                ):
                                    stp.observe_passive_turn_vector(h_out[local_i : local_i + 1])

                    if want_site_capture and v_step in site_target_map:
                        w_key = site_target_map[v_step]
                        for local_i in range(b_act):
                            rec: dict[str, list[float]] = {"pre_mlp": _vec_1d(z_pre[local_i, 0])}
                            if capture_residual:
                                rec["residual"] = _vec_1d(h_out[local_i, 0])
                            step_site_caps[local_i][w_key] = rec

                    if anchor_step_pos is not None and v_step in anchor_step_pos:
                        anc_pos = anchor_step_pos[v_step]
                        for local_i in range(b_act):
                            z_b = anc_z_list[local_i]
                            h_b = anc_h_list[local_i]
                            if z_b is not None and h_b is not None:
                                z_b[anc_pos].copy_(z_pre[local_i, 0].detach().to(dtype=torch.bfloat16))
                                h_b[anc_pos].copy_(h_out[local_i, 0].detach().to(dtype=torch.bfloat16))
                                ri_buf = anc_ri_list[local_i]
                                rw_buf = anc_rw_list[local_i]
                                if (
                                    ri_buf is not None
                                    and rw_buf is not None
                                    and v_res.router_indices is not None
                                    and v_res.router_weights is not None
                                ):
                                    ri_row = v_res.router_indices.view(b_act, -1)[local_i]
                                    rw_row = v_res.router_weights.view(b_act, -1)[local_i]
                                    k_cp = min(8, int(ri_row.shape[0]))
                                    ri_buf[anc_pos, :k_cp].copy_(ri_row[:k_cp].to(dtype=torch.int32))
                                    rw_buf[anc_pos, :k_cp].copy_(rw_row[:k_cp].to(dtype=torch.float32))

                    g_pos = global_visit_pos.get(v_step)
                    if (
                        any_want_anchor
                        and g_pos is not None
                        and anchor_named_spans
                        and v_res.q_in is not None
                    ):
                        gslot_a = radix_cache.global_slots[ctx.cache_layer_idx]
                        for local_i, sib_k in enumerate(active_sibs):
                            ga_buf = anc_ga_list[local_i]
                            if ga_buf is None:
                                continue
                            d_len = radix_cache.sibling_delta_len(sib_k)
                            dk_sib = gslot_a.delta_k[sib_k : sib_k + 1, :, :d_len, :]
                            full_k_sib = (
                                torch.cat([gslot_a.prefix_k, dk_sib], dim=2)
                                if int(gslot_a.prefix_k.shape[2]) > 0
                                else dk_sib
                            )
                            _compute_per_head_global_span_mass_1tok(
                                ctx.decoder_layer.self_attn,
                                v_res.q_in[local_i : local_i + 1],
                                ctx.position_ids[local_i : local_i + 1],
                                full_k_sib,
                                anchor_named_spans,
                                ga_buf[g_pos],
                            )

                    if (
                        v_step == total_steps - 1
                        and clause_spans
                        and clause_mass_per_sib is not None
                        and v_res.q_in is not None
                    ):
                        gslot = radix_cache.global_slots[ctx.cache_layer_idx]
                        for local_i, sib_k in enumerate(active_sibs):
                            d_len = radix_cache.sibling_delta_len(sib_k)
                            dk_sib = gslot.delta_k[sib_k : sib_k + 1, :, :d_len, :]
                            full_k_sib = (
                                torch.cat([gslot.prefix_k, dk_sib], dim=2)
                                if int(gslot.prefix_k.shape[2]) > 0
                                else dk_sib
                            )
                            compute_l23_post_sink_clause_mass_step(
                                ctx.decoder_layer.self_attn,
                                v_res.q_in[local_i : local_i + 1],
                                ctx.position_ids[local_i : local_i + 1],
                                full_k_sib,
                                clause_spans,
                                clause_mass_per_sib[sib_k],
                            )

                    return v_res

                out_pass = run_48_visit_pass(
                    eng.model,
                    inp_batch,
                    cache=radix_cache,
                    use_cache=True,
                    logits_to_keep=1,
                    return_logits=True,
                    layer_executor=_exec_radix_visit,
                    build_hf_masks=False,
                    embed_overlay_fn=eff_sb.embed_overlay_fn,
                    unembed_overlay_fn=eff_sb.unembed_overlay_fn,
                    topology=topo,
                )
                assert out_pass.logits is not None
                for local_i, sib_k in enumerate(active_sibs):
                    cur_logits[sib_k] = out_pass.logits[local_i, 0, :].detach().float()

                anc_pairs: list[_CapturedAnchorPayload | None] = []
                for local_i in range(b_act):
                    z_b = anc_z_list[local_i]
                    h_b = anc_h_list[local_i]
                    if z_b is not None and h_b is not None:
                        anc_pairs.append(
                            _CapturedAnchorPayload(
                                mlp_in_bf16=z_b,
                                resid_post_bf16=h_b,
                                router_ids_i32=anc_ri_list[local_i],
                                router_weights_f32=anc_rw_list[local_i],
                                global_attn_f32=anc_ga_list[local_i],
                                global_visits=global_visits_tuple if anc_ga_list[local_i] is not None else (),
                                named_spans=tuple(anchor_named_spans),
                                tok_idx=int(pre_step_tok_idx[local_i]),
                                emitted_token_id=int(token_ids[local_i]),
                            )
                        )
                    else:
                        anc_pairs.append(None)
                return step_site_caps, anc_pairs

            q_deflate = q_prior.clone()
            q_siblings = torch.empty((d_model, 0), dtype=torch.float64, device=dev)
            steppers: list[GpuVisit41DeflationStepper] = []
            commitment_vecs: list[torch.Tensor] = []
            stem_counts: list[int] = [0 for _ in range(k_siblings)]
            lane_basis_f32_per_sib: list[torch.Tensor] = []
            lane_basis_vecs_per_sib: list[list[list[float]]] = []
            lane_basis_sha_per_sib: list[str] = []

            def _quantize_lane_basis_f32(q_mat_64: torch.Tensor) -> tuple[torch.Tensor, list[list[float]], str, torch.Tensor]:
                if int(q_mat_64.shape[1]) == 0:
                    empty_f32 = torch.empty((0, d_model), dtype=torch.float32)
                    return (
                        empty_f32,
                        [],
                        compute_lane_basis_sha256(empty_f32),
                        torch.empty((d_model, 0), dtype=torch.float64, device=dev),
                    )
                rows_f32 = q_mat_64.detach().T.to(device="cpu", dtype=torch.float32).contiguous()
                rows_f32 = torch.where(rows_f32 == 0.0, torch.zeros_like(rows_f32), rows_f32).contiguous()
                q_back_64 = rows_f32.T.to(device=dev, dtype=torch.float64).contiguous()
                return rows_f32, rows_f32.tolist(), compute_lane_basis_sha256(rows_f32), q_back_64

            orient_token_ids: list[list[int]] = [[] for _ in range(k_siblings)]
            think_utf8s: list[IncrementalUtf8Decoder] = [IncrementalUtf8Decoder() for _ in range(k_siblings)]
            think_pieces: list[list[str]] = [[] for _ in range(k_siblings)]
            orient_thinking_md: list[str] = ["" for _ in range(k_siblings)]
            saw_end_orient: list[bool] = [max_orient_tokens == 0 for _ in range(k_siblings)]
            thinking_truncated: list[bool] = [False for _ in range(k_siblings)]

            all_sibs = list(range(k_siblings))
            eff_stem = min(stem_tokens, max_orient_tokens) if open_thinking_envelope else 0

            # ── Stage A (`0..stem_tokens` Sequential Orthogonal Stems on `SharedPrefixRadixBranchCache`) ──
            if open_thinking_envelope:
                # Forward `TOK_MESSAGE_MODEL` once across all `K` siblings (`[K, 1, D]`):
                _step_radix_1tok(
                    all_sibs,
                    [TOK_MESSAGE_MODEL] * k_siblings,
                    [resolved_role_bank] * k_siblings,
                )

                for k in range(k_siblings):
                    if arm_mode == DiscoveryArm.RANDOM.value:
                        q_lane_basis = torch.empty((d_model, 0), dtype=torch.float64, device=dev)
                    elif arm_mode == DiscoveryArm.SHAM_DEFLATE.value:
                        keep_m = torch.ones((d_model,), dtype=torch.float64, device=dev)
                        for oc in (
                            explicit_outlier_coords
                            if explicit_outlier_coords is not None
                            else (() if d_model != 2304 else EMPIRICAL_OUTLIER_COORDS)
                        ):
                            if 0 <= int(oc) < d_model:
                                keep_m[int(oc)] = 0.0
                        q_lane_basis = sample_sham_orthonormal_basis(
                            d_model,
                            k + int(q_prior.shape[1]),
                            seed_base=effective_seed_base,
                            lane_idx=k,
                            keep_mask=keep_m,
                            device=dev,
                        )
                    else:
                        q_lane_basis = q_deflate
                    lb_f32, lb_vecs, lb_sha, q_lane_quant = _quantize_lane_basis_f32(q_lane_basis)
                    lane_basis_f32_per_sib.append(lb_f32)
                    lane_basis_vecs_per_sib.append(lb_vecs)
                    lane_basis_sha_per_sib.append(lb_sha)
                    stepper_k = GpuVisit41DeflationStepper(
                        mu_bg=mu_dev,
                        q_k=q_lane_quant,
                        gamma=gamma,
                        target_visit=VISIT_41_COMMITMENT_IDX,
                        max_tokens=eff_stem + 1,
                        stem_tokens=eff_stem + 1,
                        outlier_coords=explicit_outlier_coords,
                        sigma_inv_sqrt=sigma_inv_sqrt_dev,
                        sigma_inv_is_identity=sigma_inv_is_identity,
                        max_rut_lag=eff_max_rut_lag,
                        prior_turn_history=prior_v41_hist,
                        device=dev,
                        armed=True,
                        assume_orthonormal_q=False,
                    )
                    steppers.append(stepper_k)

                    # Deflate right at `<|content_thinking|>` (`turn_open_think`) so sibling `k >= 1` diverges from token 0:
                    _, anc_open_list = _step_radix_1tok(
                        [k],
                        [TOK_CONTENT_THINKING],
                        [resolved_role_bank],
                        active_steppers=[stepper_k],
                        anchor_mask=[need_anchors],
                    )
                    if anc_open_list and anc_open_list[0] is not None:
                        captured_anchors_per_sib[k][AnchorKind.TURN_OPEN_THINK.value] = anc_open_list[0]
                        if want_digest_anchor:
                            captured_anchors_per_sib[k][AnchorKind.POST_PROBE_DIGEST.value] = anc_open_list[0]

                    for _ in range(eff_stem):
                        t_logits = cur_logits[k].clone()
                        eng.bitmask_buffer.apply_plain_and_stop_seal_inplace(
                            t_logits,
                            allow_stop=True,
                            legal_stop_token_ids=(TOK_END_MESSAGE,),
                            slot_idx=k,
                        )
                        t_tid = eng._sample_from_logits(
                            t_logits,
                            temperature=temperature,
                            min_p=min_p,
                            generator=generators[k],
                        )
                        if t_tid == TOK_END_MESSAGE:
                            saw_end_orient[k] = True
                            break
                        orient_token_ids[k].append(t_tid)
                        stem_counts[k] += 1
                        think_pieces[k].append(
                            think_utf8s[k].push_token_bytes(eng._raw_token_bytes(t_tid), final=False)
                        )
                        _, anc_mid_list = _step_radix_1tok(
                            [k],
                            [t_tid],
                            [resolved_role_bank],
                            active_steppers=[stepper_k],
                            anchor_mask=[want_mid_anchor],
                        )
                        if want_mid_anchor and anc_mid_list and anc_mid_list[0] is not None:
                            orient_mid_snaps_per_sib[k].append(anc_mid_list[0])

                    v_commit_k = stepper_k.harvest_commitment_unit_vector()
                    commitment_vecs.append(v_commit_k)
                    prev_deflate_cols = int(q_deflate.shape[1])
                    q_deflate = append_cgs2_orthonormal_column(
                        q_deflate,
                        v_commit_k,
                        outlier_keep_mask=stepper_k.outlier_keep_mask,
                    )
                    if int(q_deflate.shape[1]) > prev_deflate_cols:
                        q_siblings = append_cgs2_orthonormal_column(
                            q_siblings,
                            q_deflate[:, -1],
                            outlier_keep_mask=stepper_k.outlier_keep_mask,
                        )

                # ── Stage B Part 1: Batched `[B <= K, 1, D]` remaining OrientThinking + Beat 2 Lookahead ──
                for _ in range(eff_stem, max_orient_tokens):
                    active_orient = [k for k in range(k_siblings) if not saw_end_orient[k]]
                    if not active_orient:
                        break
                    fwd_sibs: list[int] = []
                    fwd_tids: list[int] = []
                    for k in active_orient:
                        t_logits = cur_logits[k].clone()
                        eng.bitmask_buffer.apply_plain_and_stop_seal_inplace(
                            t_logits,
                            allow_stop=True,
                            legal_stop_token_ids=(TOK_END_MESSAGE,),
                            slot_idx=k,
                        )
                        t_tid = eng._sample_from_logits(
                            t_logits,
                            temperature=temperature,
                            min_p=min_p,
                            generator=generators[k],
                        )
                        if t_tid == TOK_END_MESSAGE:
                            saw_end_orient[k] = True
                        else:
                            orient_token_ids[k].append(t_tid)
                            think_pieces[k].append(
                                think_utf8s[k].push_token_bytes(eng._raw_token_bytes(t_tid), final=False)
                            )
                            fwd_sibs.append(k)
                            fwd_tids.append(t_tid)
                    if not fwd_sibs:
                        break
                    _, anc_mids = _step_radix_1tok(
                        fwd_sibs,
                        fwd_tids,
                        [resolved_role_bank] * len(fwd_sibs),
                        passive_steppers=[steppers[k] for k in fwd_sibs],
                        anchor_mask=[want_mid_anchor] * len(fwd_sibs),
                    )
                    if want_mid_anchor:
                        for local_i, sib_k in enumerate(fwd_sibs):
                            if anc_mids[local_i] is not None:
                                orient_mid_snaps_per_sib[sib_k].append(anc_mids[local_i])  # type: ignore[arg-type]

                orient_truncated_per_sib: list[bool] = [False for _ in range(k_siblings)]
                for k in range(k_siblings):
                    if want_mid_anchor and orient_mid_snaps_per_sib[k]:
                        snaps_k = orient_mid_snaps_per_sib[k]
                        captured_anchors_per_sib[k][AnchorKind.COT_MID_REALIZATION.value] = snaps_k[
                            len(snaps_k) // 2
                        ]
                    orient_mid_snaps_per_sib[k].clear()
                    think_pieces[k].append(think_utf8s[k].push_token_bytes(b"", final=True))
                    orient_thinking_md[k] = "".join(think_pieces[k])
                    orient_truncated_per_sib[k] = (not saw_end_orient[k]) and (max_orient_tokens > 0)
                    thinking_truncated[k] = orient_truncated_per_sib[k]

                pre_lookahead_clause_mass: list[torch.Tensor] | None = (
                    [clause_mass_per_sib[k].clone() for k in range(k_siblings)]
                    if clause_mass_per_sib is not None
                    else None
                )
                _step_radix_1tok(
                    all_sibs,
                    [TOK_END_MESSAGE] * k_siblings,
                    [resolved_orient_bank] * k_siblings,
                )
                cs_b2, anc_b2 = _step_radix_1tok(
                    all_sibs,
                    [TOK_MESSAGE_MODEL] * k_siblings,
                    [resolved_orient_bank] * k_siblings,
                    want_site_capture=bool(site_target_map),
                    anchor_mask=[need_anchors] * k_siblings,
                )
                for k in range(k_siblings):
                    if cs_b2[k]:
                        captured_sites_per_sib[k].update(cs_b2[k])
                    if anc_b2[k] is not None:
                        captured_anchors_per_sib[k][AnchorKind.COT_END_HANDOFF.value] = anc_b2[k]  # type: ignore[assignment]
            else:
                orient_truncated_per_sib = [False for _ in range(k_siblings)]
                pre_lookahead_clause_mass = None
                for k in range(k_siblings):
                    if arm_mode == DiscoveryArm.RANDOM.value:
                        q_lane_basis = torch.empty((d_model, 0), dtype=torch.float64, device=dev)
                    elif arm_mode == DiscoveryArm.SHAM_DEFLATE.value:
                        keep_m = torch.ones((d_model,), dtype=torch.float64, device=dev)
                        for oc in (
                            explicit_outlier_coords
                            if explicit_outlier_coords is not None
                            else (() if d_model != 2304 else EMPIRICAL_OUTLIER_COORDS)
                        ):
                            if 0 <= int(oc) < d_model:
                                keep_m[int(oc)] = 0.0
                        q_lane_basis = sample_sham_orthonormal_basis(
                            d_model,
                            k + int(q_prior.shape[1]),
                            seed_base=effective_seed_base,
                            lane_idx=k,
                            keep_mask=keep_m,
                            device=dev,
                        )
                    else:
                        q_lane_basis = q_deflate
                    lb_f32, lb_vecs, lb_sha, q_lane_quant = _quantize_lane_basis_f32(q_lane_basis)
                    lane_basis_f32_per_sib.append(lb_f32)
                    lane_basis_vecs_per_sib.append(lb_vecs)
                    lane_basis_sha_per_sib.append(lb_sha)
                    stepper_k = GpuVisit41DeflationStepper(
                        mu_bg=mu_dev,
                        q_k=q_lane_quant,
                        gamma=gamma,
                        target_visit=VISIT_41_COMMITMENT_IDX,
                        max_tokens=1,
                        stem_tokens=1,
                        outlier_coords=explicit_outlier_coords,
                        sigma_inv_sqrt=sigma_inv_sqrt_dev,
                        sigma_inv_is_identity=sigma_inv_is_identity,
                        max_rut_lag=eff_max_rut_lag,
                        prior_turn_history=prior_v41_hist,
                        device=dev,
                        armed=True,
                        assume_orthonormal_q=False,
                    )
                    steppers.append(stepper_k)
                    cs_open_k, anc_open_k = _step_radix_1tok(
                        [k],
                        [TOK_MESSAGE_MODEL],
                        [resolved_orient_bank],
                        active_steppers=[stepper_k],
                        want_site_capture=bool(site_target_map),
                        anchor_mask=[need_anchors],
                    )
                    if cs_open_k and cs_open_k[0]:
                        captured_sites_per_sib[k].update(cs_open_k[0])
                    if anc_open_k and anc_open_k[0] is not None:
                        captured_anchors_per_sib[k][AnchorKind.COT_END_HANDOFF.value] = anc_open_k[0]
                        if want_digest_anchor:
                            captured_anchors_per_sib[k][AnchorKind.POST_PROBE_DIGEST.value] = anc_open_k[0]

                    v_commit_k = stepper_k.harvest_commitment_unit_vector()
                    commitment_vecs.append(v_commit_k)
                    prev_deflate_cols = int(q_deflate.shape[1])
                    q_deflate = append_cgs2_orthonormal_column(
                        q_deflate,
                        v_commit_k,
                        outlier_keep_mask=stepper_k.outlier_keep_mask,
                    )
                    if int(q_deflate.shape[1]) > prev_deflate_cols:
                        q_siblings = append_cgs2_orthonormal_column(
                            q_siblings,
                            q_deflate[:, -1],
                            outlier_keep_mask=stepper_k.outlier_keep_mask,
                        )

            # ── Beat 2 Opcode Latch across `K` siblings ──────────────────────────────────────────────────
            for k in range(k_siblings):
                handoff_logits_per_sib[k] = cur_logits[k].detach().clone()
            tentative_branches: list[Any] = [
                _sample_branch_from_logits(
                    eng,
                    branches,
                    cur_logits[k],
                    temperature=temperature,
                    min_p=min_p,
                    generator=lookahead_generators[k],
                )
                for k in range(k_siblings)
            ]
            chosen_branches: list[Any] = list(tentative_branches)
            executed_plan_gears: list[Any] = [None for _ in range(k_siblings)]

            # ── Beat 3 Conditional Intra-CoT Gear-Shift (`crop_sibling_tip(k, 2)`) + Re-Sample ──────────
            plan_hdr_tokens_per_sib: list[list[int]] = [[] for _ in range(k_siblings)]
            plan_body_tokens_per_sib: list[list[int]] = [[] for _ in range(k_siblings)]
            plan_section_md_per_sib: list[str | None] = [None for _ in range(k_siblings)]
            resolved_plan_bank_per_sib: list[str] = [BASE_BANK for _ in range(k_siblings)]

            gear_sibs = [
                k
                for k in range(k_siblings)
                if open_thinking_envelope and tentative_branches[k].plan_gear_shift is not None
            ]
            if gear_sibs:
                for k in gear_sibs:
                    radix_cache.crop_sibling_tip(k, 2)
                    if clause_mass_per_sib is not None and pre_lookahead_clause_mass is not None:
                        clause_mass_per_sib[k].copy_(pre_lookahead_clause_mass[k])
                    gear_k = tentative_branches[k].plan_gear_shift
                    assert gear_k is not None
                    executed_plan_gears[k] = gear_k
                    resolved_plan_bank_per_sib[k] = eff_sb.resolve_bank_key(gear_k.plan_bank)
                    plan_hdr_tokens_per_sib[k] = eng.plain_codec.encode_plain(gear_k.section_header_markdown)
                    if gear_k.arm_visit41_deflator:
                        steppers[k].max_tokens = max(steppers[k].max_tokens, gear_k.max_plan_tokens)
                        steppers[k].arm(reset_window_budget=True)
                    else:
                        steppers[k].disarm_explicit()

                max_hdr_steps = max((len(plan_hdr_tokens_per_sib[k]) for k in gear_sibs), default=0)
                for h_pos in range(max_hdr_steps):
                    hdr_sibs = [k for k in gear_sibs if h_pos < len(plan_hdr_tokens_per_sib[k])]
                    hdr_tids = [plan_hdr_tokens_per_sib[k][h_pos] for k in hdr_sibs]
                    hdr_banks = [resolved_plan_bank_per_sib[k] for k in hdr_sibs]
                    hdr_anc_mask = [
                        need_anchors
                        and (h_pos == len(plan_hdr_tokens_per_sib[k]) - 1)
                        and (AnchorKind.COT_MID_REALIZATION.value not in captured_anchors_per_sib[k])
                        for k in hdr_sibs
                    ]
                    _, anc_hdr = _step_radix_1tok(
                        hdr_sibs,
                        hdr_tids,
                        hdr_banks,
                        anchor_mask=hdr_anc_mask,
                    )
                    for local_i, sib_k in enumerate(hdr_sibs):
                        if (
                            anc_hdr[local_i] is not None
                            and AnchorKind.COT_MID_REALIZATION.value not in captured_anchors_per_sib[sib_k]
                        ):
                            captured_anchors_per_sib[sib_k][AnchorKind.COT_MID_REALIZATION.value] = (
                                anc_hdr[local_i]  # type: ignore[assignment]
                            )

                plan_utf8s = {k: IncrementalUtf8Decoder() for k in gear_sibs}
                plan_pieces_map: dict[int, list[str]] = {k: [] for k in gear_sibs}
                saw_end_plan = {
                    k: (executed_plan_gears[k].max_plan_tokens == 0) for k in gear_sibs
                }
                max_gear_budget = max(
                    (executed_plan_gears[k].max_plan_tokens for k in gear_sibs),
                    default=0,
                )
                for _ in range(max_gear_budget):
                    act_plan = [
                        k
                        for k in gear_sibs
                        if not saw_end_plan[k]
                        and len(plan_body_tokens_per_sib[k]) < executed_plan_gears[k].max_plan_tokens
                    ]
                    if not act_plan:
                        break
                    fwd_p_sibs: list[int] = []
                    fwd_p_tids: list[int] = []
                    for k in act_plan:
                        p_logits = cur_logits[k].clone()
                        eng.bitmask_buffer.apply_plain_and_stop_seal_inplace(
                            p_logits,
                            allow_stop=True,
                            legal_stop_token_ids=(TOK_END_MESSAGE,),
                            slot_idx=k,
                        )
                        pl_tid = eng._sample_from_logits(
                            p_logits,
                            temperature=temperature,
                            min_p=min_p,
                            generator=generators[k],
                        )
                        if pl_tid == TOK_END_MESSAGE:
                            saw_end_plan[k] = True
                        else:
                            plan_body_tokens_per_sib[k].append(pl_tid)
                            plan_pieces_map[k].append(
                                plan_utf8s[k].push_token_bytes(eng._raw_token_bytes(pl_tid), final=False)
                            )
                            fwd_p_sibs.append(k)
                            fwd_p_tids.append(pl_tid)
                    if not fwd_p_sibs:
                        break
                    _step_radix_1tok(
                        fwd_p_sibs,
                        fwd_p_tids,
                        [resolved_plan_bank_per_sib[k] for k in fwd_p_sibs],
                        active_steppers=[
                            steppers[k] if executed_plan_gears[k].arm_visit41_deflator else None
                            for k in fwd_p_sibs
                        ],
                        passive_steppers=[
                            None if executed_plan_gears[k].arm_visit41_deflator else steppers[k]
                            for k in fwd_p_sibs
                        ],
                    )

                for k in gear_sibs:
                    gear_k = executed_plan_gears[k]
                    assert gear_k is not None
                    plan_pieces_map[k].append(plan_utf8s[k].push_token_bytes(b"", final=True))
                    plan_body_txt = "".join(plan_pieces_map[k])
                    plan_trunc_k = (not saw_end_plan[k]) and (gear_k.max_plan_tokens > 0)
                    thinking_truncated[k] = orient_truncated_per_sib[k] or plan_trunc_k
                    if plan_hdr_tokens_per_sib[k] or plan_body_tokens_per_sib[k]:
                        plan_section_md_per_sib[k] = gear_k.section_header_markdown + plan_body_txt

                _step_radix_1tok(
                    gear_sibs,
                    [TOK_END_MESSAGE] * len(gear_sibs),
                    [resolved_orient_bank] * len(gear_sibs),
                )
                cs_re_b3, anc_re_b3 = _step_radix_1tok(
                    gear_sibs,
                    [TOK_MESSAGE_MODEL] * len(gear_sibs),
                    [resolved_orient_bank] * len(gear_sibs),
                    want_site_capture=bool(site_target_map),
                    anchor_mask=[need_anchors] * len(gear_sibs),
                )
                for local_i, sib_k in enumerate(gear_sibs):
                    if cs_re_b3[local_i]:
                        captured_sites_per_sib[sib_k].update(cs_re_b3[local_i])
                    if anc_re_b3[local_i] is not None:
                        captured_anchors_per_sib[sib_k][AnchorKind.COT_END_HANDOFF.value] = (
                            anc_re_b3[local_i]  # type: ignore[assignment]
                        )
                    handoff_logits_per_sib[sib_k] = cur_logits[sib_k].detach().clone()
                    chosen_branches[sib_k] = _sample_branch_from_logits(
                        eng,
                        branches,
                        cur_logits[sib_k],
                        temperature=temperature,
                        min_p=min_p,
                        generator=generators[sib_k],
                    )

            # ── ModeLabel (`[K, 1, D]` Batched across all `K` siblings) ──────────────────────────────────
            for k in range(k_siblings):
                if AnchorKind.COT_END_HANDOFF.value in captured_anchors_per_sib[k]:
                    captured_anchors_per_sib[k][AnchorKind.COT_END_HANDOFF.value].emitted_token_id = int(
                        chosen_branches[k].token_id
                    )
            _, anc_mode = _step_radix_1tok(
                all_sibs,
                [int(chosen_branches[k].token_id) for k in range(k_siblings)],
                [resolved_orient_bank] * k_siblings,
                anchor_mask=[want_hinge_anchor] * k_siblings,
            )
            for k in range(k_siblings):
                if want_hinge_anchor and anc_mode[k] is not None:
                    captured_anchors_per_sib[k][AnchorKind.CODE_FENCE_HINGE.value] = anc_mode[k]  # type: ignore[assignment]

            # ── Beat 4 Direct Held-Karp Payload (`[B <= K, 1, D]` Batched across `K` siblings) ───────────
            resolved_payload_banks = [
                eff_sb.resolve_bank_key(chosen_branches[k].payload_bank)
                for k in range(k_siblings)
            ]
            matchers = [
                eng.grammar_cache.acquire_matcher(chosen_branches[k].payload_grammar)
                for k in range(k_siblings)
            ]
            hud_tokens_per_sib: list[list[int]] = [[] for _ in range(k_siblings)]
            injected_hud_per_sib: list[str | None] = [None for _ in range(k_siblings)]
            for k in range(k_siblings):
                hud_txt = chosen_branches[k].prefill_hud_text
                if hud_txt is not None:
                    h_tids = eng.plain_codec.encode_plain(hud_txt)
                    if h_tids:
                        hud_tokens_per_sib[k] = h_tids
                        injected_hud_per_sib[k] = hud_txt
                        if matchers[k] is not None:
                            matchers[k] = eng.grammar_cache.fast_forward_prefix(
                                matchers[k],
                                header_prefix_text=hud_txt,
                                header_token_ids=h_tids,
                                ll_tokenizer=eng.ll_tokenizer,
                            )

            max_hud_steps = max((len(hud_tokens_per_sib[k]) for k in range(k_siblings)), default=0)
            for h_pos in range(max_hud_steps):
                h_sibs = [k for k in range(k_siblings) if h_pos < len(hud_tokens_per_sib[k])]
                h_tids = [hud_tokens_per_sib[k][h_pos] for k in h_sibs]
                h_banks = [resolved_payload_banks[k] for k in h_sibs]
                h_anc_mask = [want_hinge_anchor and (h_pos == len(hud_tokens_per_sib[k]) - 1) for k in h_sibs]
                _, anc_hud_list = _step_radix_1tok(
                    h_sibs,
                    h_tids,
                    h_banks,
                    anchor_mask=h_anc_mask,
                )
                for local_i, sib_k in enumerate(h_sibs):
                    if want_hinge_anchor and anc_hud_list[local_i] is not None:
                        captured_anchors_per_sib[sib_k][AnchorKind.CODE_FENCE_HINGE.value] = (
                            anc_hud_list[local_i]  # type: ignore[assignment]
                        )

            payload_tokens_per_sib: list[list[int]] = [[] for _ in range(k_siblings)]
            payload_utf8s: list[IncrementalUtf8Decoder] = [
                IncrementalUtf8Decoder() for _ in range(k_siblings)
            ]
            payload_pieces_per_sib: list[list[str]] = [[] for _ in range(k_siblings)]
            closed_with_end_msg: list[bool] = [False for _ in range(k_siblings)]
            payload_done: list[bool] = [False for _ in range(k_siblings)]
            has_non_ws_payload: list[bool] = [False for _ in range(k_siblings)]
            recorded_unforced_hinge: list[bool] = [False for _ in range(k_siblings)]
            pending_ff_queues: list[deque[tuple[int, bool]]] = [deque() for _ in range(k_siblings)]

            while True:
                active_pay: list[int] = [
                    k
                    for k in range(k_siblings)
                    if not payload_done[k]
                    and (
                        bool(pending_ff_queues[k])
                        or len(payload_tokens_per_sib[k]) < chosen_branches[k].max_payload_tokens
                    )
                ]
                if not active_pay:
                    break

                fwd_pay_sibs: list[int] = []
                fwd_pay_tids: list[int] = []
                fwd_pay_anc: list[bool] = []

                for k in active_pay:
                    if pending_ff_queues[k]:
                        ff_tok, want_ff_anc = pending_ff_queues[k].popleft()
                        fwd_pay_sibs.append(k)
                        fwd_pay_tids.append(ff_tok)
                        fwd_pay_anc.append(want_ff_anc)
                        continue

                    m_k = matchers[k]
                    max_p_toks = chosen_branches[k].max_payload_tokens
                    if (
                        m_k is not None
                        and not m_k.is_accepting()
                        and hasattr(m_k, "compute_ff_tokens")
                    ):
                        rem_budget = max_p_toks - len(payload_tokens_per_sib[k])
                        ff_raw = [
                            int(t)
                            for t in itertools.takewhile(
                                lambda tok: 0 <= int(tok) < eng.natural_vocab_limit,
                                m_k.compute_ff_tokens(),
                            )
                        ]
                        if 0 < len(ff_raw) <= rem_budget:
                            ff_tids = ff_raw
                            if not m_k.consume_tokens(ff_tids):
                                raise RuntimeError(
                                    f"llguidance matcher rejected ff_tokens {ff_tids}: {m_k.get_error()}"
                                )
                            for ft in ff_tids:
                                piece = payload_utf8s[k].push_token_bytes(
                                    eng._raw_token_bytes(ft), final=False
                                )
                                if piece.strip():
                                    has_non_ws_payload[k] = True
                                payload_pieces_per_sib[k].append(piece)
                            payload_tokens_per_sib[k].extend(ff_tids)
                            want_last_ff_anc = want_hinge_anchor and not recorded_unforced_hinge[k]
                            for idx_ff, ft in enumerate(ff_tids):
                                is_last_ff = idx_ff == len(ff_tids) - 1
                                if idx_ff == 0:
                                    fwd_pay_sibs.append(k)
                                    fwd_pay_tids.append(ft)
                                    fwd_pay_anc.append(want_last_ff_anc and is_last_ff)
                                else:
                                    pending_ff_queues[k].append((ft, want_last_ff_anc and is_last_ff))
                            continue

                    step_idx = len(payload_tokens_per_sib[k])
                    p_logits = cur_logits[k].clone()
                    if m_k is None and not has_non_ws_payload[k]:
                        eng.bitmask_buffer.apply_plain_and_stop_seal_inplace(
                            p_logits,
                            allow_stop=False,
                            legal_stop_token_ids=(TOK_END_MESSAGE,),
                            slot_idx=k,
                        )
                        if step_idx == max_p_toks - 1:
                            for ws_str in (" ", "\t", "\n", "\r"):
                                for ws_tid in eng.plain_codec.encode_plain(ws_str):
                                    if 0 <= ws_tid < int(p_logits.shape[-1]):
                                        p_logits[ws_tid] = float("-inf")
                    else:
                        eng.bitmask_buffer.apply_matcher_mask_inplace(
                            m_k,
                            p_logits,
                            legal_stop_token_ids=(TOK_END_MESSAGE,),
                            slot_idx=k,
                        )
                    p_tid = eng._sample_from_logits(
                        p_logits,
                        temperature=temperature,
                        min_p=min_p,
                        generator=generators[k],
                        empty_error=f"No legal payload tokens remain under payload_grammar on sibling {k}",
                    )
                    if p_tid == TOK_END_MESSAGE:
                        closed_with_end_msg[k] = True
                        payload_done[k] = True
                        continue
                    if m_k is not None and not m_k.consume_token(p_tid):
                        raise RuntimeError(
                            f"llguidance matcher rejected payload token {p_tid} on sibling {k}: {m_k.get_error()}"
                        )
                    recorded_unforced_hinge[k] = True
                    payload_tokens_per_sib[k].append(p_tid)
                    piece = payload_utf8s[k].push_token_bytes(eng._raw_token_bytes(p_tid), final=False)
                    if piece.strip():
                        has_non_ws_payload[k] = True
                    payload_pieces_per_sib[k].append(piece)
                    fwd_pay_sibs.append(k)
                    fwd_pay_tids.append(p_tid)
                    fwd_pay_anc.append(False)

                if not fwd_pay_sibs:
                    break
                _, anc_pay = _step_radix_1tok(
                    fwd_pay_sibs,
                    fwd_pay_tids,
                    [resolved_payload_banks[k] for k in fwd_pay_sibs],
                    anchor_mask=fwd_pay_anc,
                )
                for local_i, sib_k in enumerate(fwd_pay_sibs):
                    if fwd_pay_anc[local_i] and anc_pay[local_i] is not None:
                        captured_anchors_per_sib[sib_k][AnchorKind.CODE_FENCE_HINGE.value] = (
                            anc_pay[local_i]  # type: ignore[assignment]
                        )

            raw_payloads: list[str] = []
            payload_truncated_per_sib: list[bool] = []
            for k in range(k_siblings):
                payload_pieces_per_sib[k].append(payload_utf8s[k].push_token_bytes(b"", final=True))
                raw_payloads.append("".join(payload_pieces_per_sib[k]))
                payload_truncated_per_sib.append(not closed_with_end_msg[k])

            for close_token in (TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING):
                _step_radix_1tok(
                    all_sibs,
                    [close_token] * k_siblings,
                    [BASE_BANK] * k_siblings,
                )

            commitment_mat = torch.stack(commitment_vecs, dim=0)  # [K, D] fp64
            max_pair_cos = 0.0
            if k_siblings >= 2:
                gram = (commitment_mat @ commitment_mat.T).abs()
                off_diag_mask = ~torch.eye(k_siblings, dtype=torch.bool, device=dev)
                if bool(off_diag_mask.any().item()):
                    raw_max_cos = float(gram.masked_select(off_diag_mask).amax().item())
                    if math.isfinite(raw_max_cos):
                        max_pair_cos = raw_max_cos

            basis_rank = int(q_siblings.shape[1])
            basis_vectors: list[list[float]] = (
                q_siblings.detach().T.to(device="cpu", dtype=torch.float32).tolist()
                if basis_rank > 0
                else []
            )
            raw_basis_out = inner.get("basis_safetensors_out")
            saved_basis_path: Path | None = None
            if raw_basis_out is not None and str(raw_basis_out).strip():
                out_bp = Path(str(raw_basis_out))
                out_bp.parent.mkdir(parents=True, exist_ok=True)
                saved_basis_path = save_deflation_basis_safetensors(
                    out_bp,
                    q_siblings,
                    mu_bg=mu_dev if has_custom_whitener else None,
                    sigma_inv_sqrt=sigma_inv_sqrt_dev,
                )

            emit_basis_blob = bool(inner.get("emit_basis_blob", req.get("emit_basis_blob", False)))
            basis_blob_sha256: str | None = None
            if emit_basis_blob:
                blob_store = getattr(eng, "blob_store", None)
                if blob_store is None:
                    raise RuntimeError("emit_basis_blob requires an active BlobStore on engine")
                tmp_bp = blob_store.new_temp_path(prefix=".sib_basis_", suffix=".safetensors")
                save_deflation_basis_safetensors(
                    tmp_bp,
                    q_siblings,
                    mu_bg=mu_dev if has_custom_whitener else None,
                    sigma_inv_sqrt=sigma_inv_sqrt_dev,
                )
                basis_blob_sha256, _ = blob_store.commit_local_file(tmp_bp)

            def _probe_cursor_sites_on_prefix_clone(
                turn_pairs_slice: list[tuple[str, int]],
                wanted_offsets: set[int],
                *,
                probe_stepper: GpuVisit41DeflationStepper | None = None,
                active_windows: list[tuple[int, int]] | tuple[tuple[int, int], ...] = (),
            ) -> dict[int, dict[str, Any]]:
                if not wanted_offsets or not turn_pairs_slice or not capture_sites:
                    return {}
                max_off = max(wanted_offsets)
                scratch_slot = eng._new_slot_state()
                scratch_slot.cache = (
                    copy.deepcopy(slot.cache)
                    if slot.cache is not None
                    else create_inkling_loop_cache(eng.text_config, device=dev)
                )
                enforce_no_record_past(scratch_slot.cache)
                scratch_slot.session_token_ids = list(slot.session_token_ids[:shared_prefix_seq_len])
                scratch_slot.session_token_banks = (
                    list(slot.session_token_banks[:shared_prefix_seq_len])
                    if len(slot.session_token_banks) >= shared_prefix_seq_len
                    else [slot.role_bank] * shared_prefix_seq_len
                )
                scratch_slot.role_bank = slot.role_bank
                scratch_slot.overlay_key = slot.overlay_key
                scratch_slot.sidecar_override = slot.sidecar_override
                scratch_slot.use_stock_overlay = slot.use_stock_overlay
                scratch_slot.compiled_overlay_sha = slot.compiled_overlay_sha

                win_starts = {w_lo: w_hi for w_lo, w_hi in active_windows}
                act_idx_set = {idx_w for w_lo, w_hi in active_windows for idx_w in range(w_lo, w_hi)}
                out_cursors: dict[int, dict[str, Any]] = {}
                for t_off, (b_k, tid_step) in enumerate(turn_pairs_slice[: max_off + 1]):
                    if probe_stepper is not None and t_off in win_starts:
                        probe_stepper.max_tokens = win_starts[t_off] - t_off
                        probe_stepper.arm(reset_window_budget=True)
                    is_act = (probe_stepper is not None) and (t_off in act_idx_set)
                    want_cap = t_off in wanted_offsets
                    step_res = self.step_decode_batch(
                        [
                            BatchStepCursor(
                                slot=scratch_slot,
                                token_id=tid_step,
                                resolved_bank=b_k,
                                record_token=True,
                                sidecar_bank=eff_sb,
                                capture_sites=capture_sites if want_cap else None,
                                capture_residual=want_cap,
                                active_thinking=is_act,
                                deflator=probe_stepper if is_act else None,
                            )
                        ]
                    )[0]
                    if want_cap:
                        out_cursors[t_off] = {
                            "turn_token_offset": int(t_off),
                            "token_id": int(tid_step),
                            "captured_sites": dict(step_res.captured_sites),
                        }
                return out_cursors

            base_pairs: list[tuple[str, int]] = []
            for sp_b in raw_baseline_spans:
                if not isinstance(sp_b, dict):
                    raise ValueError("ExoDeflatedSiblingsRequest.baseline_turn_spans entries must be objects")
                b_res = eff_sb.resolve_bank_key(sp_b.get("bank", BASE_BANK))
                for tid_b in sp_b.get("token_ids") or ():
                    base_pairs.append((b_res, int(tid_b)))
            base_tids = [tid_b for _, tid_b in base_pairs]

            active_windows_per_sib: list[list[tuple[int, int]]] = []
            for k in range(k_siblings):
                if open_thinking_envelope:
                    wins_k: list[tuple[int, int]] = [(1, 2 + stem_counts[k])]
                    gear_k = executed_plan_gears[k]
                    if (
                        gear_k is not None
                        and gear_k.arm_visit41_deflator
                        and len(plan_body_tokens_per_sib[k]) > 0
                    ):
                        plan_body_lo = (
                            2 + len(orient_token_ids[k]) + len(plan_hdr_tokens_per_sib[k])
                        )
                        act_p_len = min(len(plan_body_tokens_per_sib[k]), steppers[k].max_tokens)
                        if act_p_len > 0:
                            wins_k.append((plan_body_lo, plan_body_lo + act_p_len))
                    active_windows_per_sib.append(wins_k)
                else:
                    active_windows_per_sib.append([(0, 1)])

            spans_per_sib: list[list[dict[str, Any]]] = []
            sib_pairs_per_sib: list[list[tuple[str, int]]] = []
            k_div_by_sib: dict[int, int] = {}
            for k in range(k_siblings):
                spans_k = _build_option_c_span_records(
                    open_thinking_envelope=open_thinking_envelope,
                    resolved_role_bank=resolved_role_bank,
                    resolved_orient_bank=resolved_orient_bank,
                    resolved_plan_bank=resolved_plan_bank_per_sib[k],
                    resolved_payload_bank=resolved_payload_banks[k],
                    orient_token_ids=orient_token_ids[k],
                    orient_thinking_md=orient_thinking_md[k],
                    gear=executed_plan_gears[k],
                    plan_hdr_token_ids=plan_hdr_tokens_per_sib[k],
                    plan_body_token_ids=plan_body_tokens_per_sib[k],
                    plan_section_md=plan_section_md_per_sib[k],
                    chosen_branch=chosen_branches[k],
                    hud_token_ids=hud_tokens_per_sib[k],
                    injected_hud=injected_hud_per_sib[k],
                    payload_token_ids=payload_tokens_per_sib[k],
                    raw_payload=raw_payloads[k],
                    closed_with_end_msg=closed_with_end_msg[k],
                    tok_message_model=TOK_MESSAGE_MODEL,
                    tok_content_thinking=TOK_CONTENT_THINKING,
                    tok_end_message=TOK_END_MESSAGE,
                    tok_model_end_sampling=TOK_MODEL_END_SAMPLING,
                )
                spans_per_sib.append(spans_k)
                pairs_k = [
                    (eff_sb.resolve_bank_key(sp["consumer_bank"]), int(t_id))
                    for sp in spans_k
                    for t_id in sp["token_ids"]
                ]
                sib_pairs_per_sib.append(pairs_k)
                if base_tids:
                    sib_tids_k = [t_id for _, t_id in pairs_k]
                    lcp_k = sum(1 for a_t, b_t in zip(base_tids, sib_tids_k) if a_t == b_t)
                    if lcp_k < len(base_tids) and lcp_k < len(sib_tids_k):
                        k_div_by_sib[k] = int(lcp_k)

            baseline_k_div_cursors: list[dict[str, Any]] = []
            sib_k_div_cursors: dict[int, tuple[dict[str, Any] | None, dict[str, Any]]] = {}
            if base_pairs and capture_sites and k_div_by_sib:
                needed_base_offs: set[int] = set()
                for k_div_val in k_div_by_sib.values():
                    if k_div_val > 0:
                        needed_base_offs.add(k_div_val - 1)
                    needed_base_offs.add(k_div_val)

                base_defl_spec = base_turn.get("visit41_deflator")
                base_probe_stepper: GpuVisit41DeflationStepper | None = None
                base_probe_windows: list[tuple[int, int]] = []
                if isinstance(base_defl_spec, dict):
                    b_stem = max(0, int(base_defl_spec.get("stem_tokens", DEFAULT_DEFLATOR_STEM_TOKENS)))
                    base_probe_stepper = GpuVisit41DeflationStepper.from_wire_spec(
                        base_defl_spec,
                        d_model=d_model,
                        device=dev,
                        max_tokens=b_stem + 1,
                        stem_tokens=b_stem + 1,
                        prior_turn_history=prior_v41_hist,
                        blob_store=getattr(eng, "blob_store", None),
                    )
                    if len(base_pairs) >= 2 and base_pairs[1][1] == TOK_CONTENT_THINKING:
                        b_end = next(
                            (i_b for i_b in range(2, len(base_pairs)) if base_pairs[i_b][1] == TOK_END_MESSAGE),
                            len(base_pairs),
                        )
                        b_hi = min(b_end, 2 + b_stem)
                        if b_hi > 1:
                            base_probe_windows.append((1, b_hi))
                    elif len(base_pairs) >= 1:
                        base_probe_windows.append((0, 1))

                base_cursor_map = _probe_cursor_sites_on_prefix_clone(
                    base_pairs,
                    needed_base_offs,
                    probe_stepper=base_probe_stepper,
                    active_windows=base_probe_windows,
                )
                baseline_k_div_cursors = [
                    base_cursor_map[off_b] for off_b in sorted(base_cursor_map)
                ]

                for k, k_div_val in k_div_by_sib.items():
                    sib_offs = {k_div_val} if k_div_val == 0 else {k_div_val - 1, k_div_val}
                    lb_f32_k = lane_basis_f32_per_sib[k]
                    q_probe_k = (
                        lb_f32_k.T.to(device=dev, dtype=torch.float64).contiguous()
                        if int(lb_f32_k.shape[0]) > 0
                        else torch.empty((d_model, 0), dtype=torch.float64, device=dev)
                    )
                    max_w_k = max((w_hi - w_lo for w_lo, w_hi in active_windows_per_sib[k]), default=1)
                    sib_probe_stepper = GpuVisit41DeflationStepper(
                        mu_bg=mu_dev,
                        q_k=q_probe_k,
                        gamma=gamma,
                        target_visit=VISIT_41_COMMITMENT_IDX,
                        max_tokens=max_w_k,
                        stem_tokens=max_w_k,
                        outlier_coords=explicit_outlier_coords,
                        sigma_inv_sqrt=sigma_inv_sqrt_dev,
                        sigma_inv_is_identity=sigma_inv_is_identity,
                        max_rut_lag=eff_max_rut_lag,
                        prior_turn_history=prior_v41_hist,
                        device=dev,
                        armed=True,
                        assume_orthonormal_q=False,
                    )
                    sib_cur_map = _probe_cursor_sites_on_prefix_clone(
                        sib_pairs_per_sib[k],
                        sib_offs,
                        probe_stepper=sib_probe_stepper,
                        active_windows=active_windows_per_sib[k],
                    )
                    pre_cur = sib_cur_map.get(k_div_val - 1) if k_div_val > 0 else None
                    post_cur = sib_cur_map[k_div_val]
                    sib_k_div_cursors[k] = (pre_cur, post_cur)

            src_prefix_ids = list(slot.session_token_ids[:shared_prefix_seq_len])
            src_prefix_banks = (
                list(slot.session_token_banks[:shared_prefix_seq_len])
                if len(slot.session_token_banks) >= shared_prefix_seq_len
                else [slot.role_bank] * shared_prefix_seq_len
            )
            src_role_bank = slot.role_bank
            src_overlay_key = slot.overlay_key
            src_sidecar_override = (
                slot.sidecar_override
                if slot.sidecar_override is not None
                else (eng._stock_sidecar_bank if slot.use_stock_overlay else None)
            )
            src_use_stock_overlay = slot.use_stock_overlay
            src_compiled_overlay_sha = slot.compiled_overlay_sha
            src_cur_ov_sha = (
                eng._overlay_identity_for_bank(eff_sb)
                if hasattr(eng, "_overlay_identity_for_bank")
                else None
            )
            pre_target_snapshots: dict[str, Any] = {}
            if target_kv_slots:
                base_pre_snap_id = base_turn.get("save_pre_turn_snapshot")
                for dst_sid in target_kv_slots:
                    prev_target = eng._kv_slots.get(dst_sid)
                    snap_store = (
                        prev_target.snapshots.clone_store()
                        if prev_target is not None
                        and prev_target.cache_seq_len() == shared_prefix_seq_len
                        else slot.snapshots.clone_store()
                    )
                    snap_store.save_snapshot(f"{dst_sid}_pre_t0", slot)
                    if base_pre_snap_id is not None and str(base_pre_snap_id).strip():
                        snap_store.save_snapshot(str(base_pre_snap_id), slot)
                    pre_target_snapshots[dst_sid] = snap_store

            siblings_out: list[dict[str, Any]] = []
            for k in range(k_siblings):
                summary_k = steppers[k].read_turn_summary_cpu()
                op_margin_k, op_map_k = _compute_13_opcode_margin_and_map(
                    handoff_logits_per_sib[k], EXO_CHANNEL_TOKEN_IDS
                )
                visit41_anchor_id_k: int | None = None
                visit41_valid_k = False
                sib_states_blob_sha: str | None = None
                present_kinds_k: list[str] = []
                anchor_valid_mask_k: list[bool] = []
                anchor_mask_dict_k: dict[str, bool] = {}
                anchor_ids_by_kind_k: dict[str, int] = {}
                anchor_tok_indices_k: dict[str, int] = {}
                anchor_emitted_tids_k: dict[str, int] = {}
                ef_rows_k: list[dict[str, Any]] = []
                as_rows_k: list[dict[str, Any]] = []
                anc_op_margins_k: dict[str, float | None] = {}

                if need_anchors and anchor_site_steps is not None:
                    caps_k = captured_anchors_per_sib[k]
                    anchor_valid_mask_k = [kind in caps_k for kind in parsed_anchor_kinds]
                    anchor_mask_dict_k = {kind: (kind in caps_k) for kind in parsed_anchor_kinds}
                    seen_pk: set[str] = set()
                    for kind in parsed_anchor_kinds:
                        if kind in caps_k and kind not in seen_pk:
                            seen_pk.add(kind)
                            present_kinds_k.append(kind)

                    if present_kinds_k:
                        z_rows_k = [caps_k[kind].mlp_in_bf16 for kind in present_kinds_k]
                        h_rows_k = [caps_k[kind].resid_post_bf16 for kind in present_kinds_k]
                        if states_out_path is not None:
                            base_aid_k = append_turn_anchor_states_safetensors(
                                states_out_path, z_rows_k, h_rows_k, anchor_site_steps
                            )
                        else:
                            base_aid_k = eng._allocate_ephemeral_anchor_ids(len(z_rows_k))
                        if emit_states_blob:
                            blob_store = getattr(eng, "blob_store", None)
                            if blob_store is None:
                                raise RuntimeError("emit_states_blob requires an active BlobStore on engine")
                            tmp_st_k = blob_store.new_temp_path(prefix=".sib_states_", suffix=".safetensors")
                            write_turn_anchor_states_blob_file(tmp_st_k, z_rows_k, h_rows_k, anchor_site_steps)
                            sib_states_blob_sha, _ = blob_store.commit_local_file(tmp_st_k)
                        for idx_p, kind in enumerate(present_kinds_k):
                            anchor_ids_by_kind_k[kind] = int(base_aid_k + idx_p)
                            cap_item_k = caps_k[kind]
                            if cap_item_k.tok_idx is not None:
                                anchor_tok_indices_k[kind] = int(cap_item_k.tok_idx)
                            if cap_item_k.emitted_token_id is not None:
                                anchor_emitted_tids_k[kind] = int(cap_item_k.emitted_token_id)
                            if not visit41_valid_k and kind in (
                                AnchorKind.TURN_OPEN_THINK.value,
                                AnchorKind.COT_END_HANDOFF.value,
                            ):
                                visit41_anchor_id_k = int(base_aid_k + idx_p)
                                visit41_valid_k = True

                        ef_rows_k, as_rows_k, anc_op_margins_k = _materialize_anchor_d1_telemetry(
                            present_kinds=present_kinds_k,
                            base_aid=base_aid_k,
                            captured_by_kind=caps_k,
                            anchor_site_steps=anchor_site_steps,
                            topology=topo,
                            handoff_opcode_margin=op_margin_k,
                        )

                spans_k = spans_per_sib[k]

                seq_len_after_k = int(shared_prefix_seq_len + radix_cache.sibling_delta_len(k))
                span_tok_total_k = sum(len(sp["token_ids"]) for sp in spans_k)
                if seq_len_after_k - shared_prefix_seq_len != span_tok_total_k:
                    raise RuntimeError(
                        f"KV/span token conservation violated on deflated sibling {k}: "
                        f"seq_len_after ({seq_len_after_k}) - shared_prefix ({shared_prefix_seq_len}) != span_tokens ({span_tok_total_k})"
                    )

                committed_slot_k: str | None = None
                if target_kv_slots:
                    dst_sid = target_kv_slots[k]
                    prev_target = eng._kv_slots.get(dst_sid)
                    prev_target_ov = prev_target.sidecar_override if prev_target is not None else None
                    child_slot = eng._new_slot_state()
                    child_slot.snapshots = pre_target_snapshots[dst_sid]
                    if hasattr(eng, "_begin_slot_lease"):
                        eng._begin_slot_lease(child_slot, dst_sid)
                    child_slot.cache = radix_cache.materialize_sibling_cache(k)
                    child_slot.last_logits = cur_logits[k].detach().clone()
                    sib_pairs_k = sib_pairs_per_sib[k]
                    child_slot.session_token_ids = src_prefix_ids + [t_id for _, t_id in sib_pairs_k]
                    child_slot.session_token_banks = src_prefix_banks + [b_k for b_k, _ in sib_pairs_k]
                    child_slot.role_bank = (
                        resolved_role_bank
                        if resolved_role_bank.startswith("ExoRole:")
                        else src_role_bank
                    )
                    child_slot.overlay_key = src_overlay_key
                    child_slot.sidecar_override = src_sidecar_override
                    child_slot.use_stock_overlay = src_use_stock_overlay
                    if shared_prefix_seq_len > 0 and src_compiled_overlay_sha:
                        child_slot.compiled_overlay_sha = (
                            src_compiled_overlay_sha
                            if src_compiled_overlay_sha == src_cur_ov_sha
                            else "__mixed__"
                        )
                    else:
                        child_slot.compiled_overlay_sha = src_cur_ov_sha
                    v41_hist_k = [v.detach().clone() for v in prior_v41_hist]
                    if summary_k.turn_vector_cpu is not None:
                        v41_hist_k.append(summary_k.turn_vector_cpu)
                        if len(v41_hist_k) > 16:
                            del v41_hist_k[: len(v41_hist_k) - 16]
                    child_slot.visit41_turn_history = v41_hist_k
                    eng._save_auto_boundary_snapshot(child_slot)
                    post_snap_id = base_turn.get("save_post_turn_snapshot")
                    if post_snap_id is not None and str(post_snap_id).strip():
                        child_slot.snapshots.save_snapshot(str(post_snap_id), child_slot)
                    if hasattr(eng, "_commit_slot_lease"):
                        eng._commit_slot_lease(child_slot, dst_sid)
                    eng._kv_slots[dst_sid] = child_slot
                    if hasattr(eng, "_unbind_unreferenced_overlay"):
                        eng._unbind_unreferenced_overlay(prev_target_ov)
                    if hasattr(eng, "_sync_slot_overlay_pins"):
                        eng._sync_slot_overlay_pins()
                    committed_slot_k = dst_sid

                interv_dict_k: dict[str, Any] = {
                    "arm": arm_mode,
                    "lane_index": int(k),
                    "effective_seed": int(lane_seeds[k]),
                    "gamma": float(gamma),
                    "active_token_windows": [[int(w_lo), int(w_hi)] for w_lo, w_hi in active_windows_per_sib[k]],
                    "lane_basis_vectors": lane_basis_vecs_per_sib[k],
                    "lane_basis_sha256": lane_basis_sha_per_sib[k],
                }
                if whitener_spec is not None:
                    interv_dict_k["whitener_spec"] = whitener_spec

                sib_dict: dict[str, Any] = {
                    "channel": chosen_branches[k].channel,
                    "orient_thinking_md": orient_thinking_md[k],
                    "raw_payload": raw_payloads[k],
                    "thinking_truncated": thinking_truncated[k],
                    "payload_truncated": payload_truncated_per_sib[k],
                    "spans": spans_k,
                    "seq_len_after": seq_len_after_k,
                    "effective_seed": int(lane_seeds[k]),
                    "discovery_arm": arm_mode,
                    "deflated_intervention": interv_dict_k,
                }
                if committed_slot_k is not None:
                    sib_dict["committed_kv_slot"] = committed_slot_k
                if k in k_div_by_sib:
                    sib_dict["k_div_offset"] = int(k_div_by_sib[k])
                    if k in sib_k_div_cursors:
                        pre_c, post_c = sib_k_div_cursors[k]
                        if pre_c is not None:
                            sib_dict["k_div_pre_cursor"] = pre_c
                        sib_dict["k_div_post_cursor"] = post_c
                if (
                    executed_plan_gears[k] is not None
                    and tentative_branches[k].channel != chosen_branches[k].channel
                ):
                    sib_dict["pre_plan_channel"] = tentative_branches[k].channel
                if plan_section_md_per_sib[k] is not None:
                    sib_dict["plan_section_md"] = plan_section_md_per_sib[k]
                if injected_hud_per_sib[k] is not None:
                    sib_dict["injected_hud"] = injected_hud_per_sib[k]
                if op_margin_k is not None:
                    sib_dict["opcode_margin_logits"] = float(op_margin_k)
                if op_map_k:
                    sib_dict["opcode_logits_13"] = op_map_k
                if captured_sites_per_sib[k]:
                    sib_dict["captured_sites"] = captured_sites_per_sib[k]
                if clause_mass_per_sib is not None:
                    sib_dict["l23_clause_attn_mass"] = [
                        float(v) for v in clause_mass_per_sib[k].detach().to(device="cpu").tolist()
                    ]
                if summary_k.v41_whitened_max_lag4_cos is not None:
                    sib_dict["v41_whitened_max_lag4_cos"] = float(summary_k.v41_whitened_max_lag4_cos)
                if need_anchors:
                    sib_dict["visit41_valid"] = bool(visit41_valid_k)
                    sib_dict["captured_anchor_kinds"] = present_kinds_k
                    sib_dict["anchor_valid_mask"] = anchor_valid_mask_k
                    sib_dict["anchor_mask"] = anchor_mask_dict_k
                    sib_dict["anchor_ids_by_kind"] = anchor_ids_by_kind_k
                    if anchor_tok_indices_k:
                        sib_dict["anchor_token_indices"] = anchor_tok_indices_k
                    if anchor_emitted_tids_k:
                        sib_dict["anchor_emitted_token_ids"] = anchor_emitted_tids_k
                    sib_dict["top8_expert_fires"] = ef_rows_k
                    sib_dict["attn_spans"] = as_rows_k
                    sib_dict["anchor_opcode_margins"] = anc_op_margins_k
                if visit41_anchor_id_k is not None:
                    sib_dict["visit41_anchor_id"] = int(visit41_anchor_id_k)
                if sib_states_blob_sha is not None:
                    sib_dict["states_blob_sha256"] = sib_states_blob_sha
                siblings_out.append(sib_dict)

            reply: dict[str, Any] = {
                "status": "generated_deflated_siblings",
                "siblings": siblings_out,
                "stem_token_counts": [int(c) for c in stem_counts],
                "basis_rank": int(basis_rank),
                "basis_vectors": basis_vectors,
                "shared_prefix_seq_len": int(shared_prefix_seq_len),
                "max_pairwise_whitened_abs_cos": float(max_pair_cos),
                "discovery_arm": arm_mode,
            }
            if baseline_k_div_cursors:
                reply["baseline_k_div_cursors"] = baseline_k_div_cursors
            if saved_basis_path is not None:
                reply["basis_safetensors_path"] = str(saved_basis_path)
            if basis_blob_sha256 is not None:
                reply["basis_blob_sha256"] = basis_blob_sha256
            return reply
