"""Subblock-Split `ContinuousStepBatcher` (`[B, 1, D]`) and concurrent Option-C `4`-beat
`GenerateSpanBatch` scheduler (`SHELF.md §2.4`, `ADR-06`, `ADR-10`, `D1`, `D4`, `D5`).

Executes `1` shared `[B, 1, D]` batched pass through `embed_tokens`, `BlockAttnRes`, `MessageGate`,
`RMSNorm`, `128`-expert `SparseMoeBlock` + `SidecarMoEWrapper`, and `lm_head`, while stepping each
slot `b`'s `self_attn` (`SwaRingAttention` / `SplitLseGlobalAttention`) and `ShortConv` against its
own unpadded `bsz = 1, q_len = 1` `slot_b.cache`.
"""
from __future__ import annotations

import atexit
from collections import OrderedDict
from collections.abc import Generator
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import threading
from typing import Any

import torch
import torch.nn.functional as F

from qwen_worker.kv_slot import _normalize_kv_slot_id
from worker_common.banks import (
    LoopSiteKey,
    coord_to_visit_step,
    visit_step_to_coord,
    visit_to_cache_idx,
)
from worker_common.utf8_stream import IncrementalUtf8Decoder

from ..deflation import DEFAULT_MAX_RUT_LAG, Visit41DeflationStepper
from ..kv_snapshots import (
    capture_tip_crop_checkpoint,
    create_inkling_loop_cache,
    crop_tip_exact,
    enforce_no_record_past,
)
from ..sidecar_banks import SidecarMoEWrapper

L23_CLAUSE_ATTN_QUERY_CHUNK_TOKENS: int = 16
STATES_SAFETENSORS_CACHE_CAP: int = 64

_STATES_SAFETENSORS_LOCK = threading.Lock()


@dataclass(slots=True)
class _StatesStreamBuffer:
    n_rows: int
    n_sites: int
    d_model: int
    site_visits_i16: torch.Tensor
    sv_bytes: bytes
    z_bytes: bytearray
    h_bytes: bytearray
    dirty: bool = False
    file_sig: tuple[int, int] | None = None


_STATES_SAFETENSORS_CACHE: OrderedDict[Path, _StatesStreamBuffer] = OrderedDict()

_CANONICAL_ANCHOR_KINDS: dict[str, str] = {
    "turn_open_think": "turn_open_think",
    "cot_mid_realization": "cot_mid_realization",
    "cot_end_handoff": "cot_end_handoff",
    "code_fence_hinge": "code_fence_hinge",
    "post_probe_digest": "post_probe_digest",
    "post_probe_turn": "post_probe_digest",
}


def normalize_anchor_kind(raw_kind: Any) -> str:
    key = str(raw_kind).strip().lower()
    if key not in _CANONICAL_ANCHOR_KINDS:
        raise ValueError(f"Unsupported ExoAnchorKind {raw_kind!r}")
    return _CANONICAL_ANCHOR_KINDS[key]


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
    accum: list[float],
    *,
    query_chunk_tokens: int = L23_CLAUSE_ATTN_QUERY_CHUNK_TOKENS,
) -> None:
    """Accumulate post-sink `L23` (`visit 47`) attention mass summed across heads and query tokens
    onto each `(tok_lo, tok_hi)` span in `<= 16`-token query chunks (`0` `[H_q, T, T]` allocation, `D5`)."""
    if not clause_spans or full_k is None:
        return
    q_len = int(q_in.shape[1])
    kv_total = int(full_k.shape[2])
    if q_len <= 0 or kv_total <= 0:
        return
    step_sz = max(1, int(query_chunk_tokens))
    kv_pos = torch.arange(kv_total, device=q_in.device, dtype=pos_ids.dtype)
    groups = int(getattr(attn_mod, "num_key_value_groups", 1))
    k_rep_f = (full_k.repeat_interleave(groups, dim=1) if groups > 1 else full_k).float().transpose(2, 3)
    scaling = float(attn_mod.scaling)

    for q_lo in range(0, q_len, step_sz):
        q_hi = min(q_lo + step_sz, q_len)
        q_chunk = q_in[:, q_lo:q_hi, :]
        pos_chunk = pos_ids[:, q_lo:q_hi]
        q_states = attn_mod.q_proj(q_chunk, pos_chunk)  # [1, H_q, q_c, d_h]
        rel_dist = pos_chunk[0][:, None] - kv_pos[None, :]
        pos_bias = attn_mod.relative_position_bias(q_chunk, rel_dist, pos_chunk)
        sinks = attn_mod.sink_proj(q_chunk).transpose(1, 2).unsqueeze(-1)

        scores = torch.matmul(q_states.float(), k_rep_f) * scaling
        scores = scores + pos_bias.float()
        scores = scores.masked_fill((rel_dist < 0)[None, None, :, :], float("-inf"))

        probs = F.softmax(torch.cat([scores, sinks.float()], dim=-1), dim=-1)[0]  # [H_q, q_c, kv_total + 1]
        for idx, (tok_lo, tok_hi) in enumerate(clause_spans):
            lo = max(0, min(int(tok_lo), kv_total))
            hi = max(lo, min(int(tok_hi), kv_total))
            if hi > lo:
                accum[idx] += float(probs[:, :, lo:hi].sum().item())


def _stat_file_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (int(st.st_size), int(st.st_mtime_ns))


def _tensor_raw_bytes(t_cpu: torch.Tensor) -> bytes:
    return t_cpu.contiguous().view(torch.uint8).numpy().tobytes()


def _write_states_buffer_to_disk(out_path: Path, buf: _StatesStreamBuffer) -> None:
    z_end = len(buf.z_bytes)
    h_end = z_end + len(buf.h_bytes)
    sv_end = h_end + len(buf.sv_bytes)
    header_obj = {
        "mlp_in": {
            "dtype": "BF16",
            "shape": [buf.n_rows, buf.n_sites, buf.d_model],
            "data_offsets": [0, z_end],
        },
        "resid_post": {
            "dtype": "BF16",
            "shape": [buf.n_rows, buf.n_sites, buf.d_model],
            "data_offsets": [z_end, h_end],
        },
        "site_visits": {
            "dtype": "I16",
            "shape": [int(buf.site_visits_i16.numel())],
            "data_offsets": [h_end, sv_end],
        },
    }
    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes = header_bytes + (b" " * pad)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    with tmp_path.open("wb") as fh:
        fh.write(len(header_bytes).to_bytes(8, "little", signed=False))
        fh.write(header_bytes)
        fh.write(buf.z_bytes)
        fh.write(buf.h_bytes)
        fh.write(buf.sv_bytes)
    os.replace(tmp_path, out_path)
    buf.dirty = False
    buf.file_sig = _stat_file_sig(out_path)


def _load_states_buffer_from_disk(out_path: Path, fallback_sv: torch.Tensor) -> _StatesStreamBuffer:
    from safetensors import safe_open

    with safe_open(str(out_path), framework="pt", device="cpu") as reader:
        keys = set(reader.keys())
        if "mlp_in" not in keys or "resid_post" not in keys:
            raise ValueError(f"Existing states.safetensors missing 'mlp_in'/'resid_post': {out_path}")
        old_z = reader.get_tensor("mlp_in").to(dtype=torch.bfloat16).contiguous()
        old_h = reader.get_tensor("resid_post").to(dtype=torch.bfloat16).contiguous()
        if old_z.ndim != 3 or old_h.shape != old_z.shape:
            raise ValueError(
                f"Existing states.safetensors invalid shapes mlp_in={tuple(old_z.shape)} resid_post={tuple(old_h.shape)}"
            )
        sv_t = (
            reader.get_tensor("site_visits").to(dtype=torch.int16).contiguous()
            if "site_visits" in keys
            else fallback_sv.to(dtype=torch.int16).contiguous()
        )
    return _StatesStreamBuffer(
        n_rows=int(old_z.shape[0]),
        n_sites=int(old_z.shape[1]),
        d_model=int(old_z.shape[2]),
        site_visits_i16=sv_t,
        sv_bytes=_tensor_raw_bytes(sv_t),
        z_bytes=bytearray(_tensor_raw_bytes(old_z)),
        h_bytes=bytearray(_tensor_raw_bytes(old_h)),
        dirty=False,
        file_sig=_stat_file_sig(out_path),
    )


def flush_turn_anchor_states_safetensors(out_path: Path | str | None = None) -> None:
    """Flush one or all buffered `states.safetensors` slabs atomically to disk."""
    with _STATES_SAFETENSORS_LOCK:
        if out_path is not None:
            key = Path(out_path).resolve()
            buf = _STATES_SAFETENSORS_CACHE.get(key)
            if buf is not None and buf.dirty:
                _write_states_buffer_to_disk(key, buf)
            return
        for key, buf in list(_STATES_SAFETENSORS_CACHE.items()):
            if buf.dirty:
                _write_states_buffer_to_disk(key, buf)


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
                    sv_bytes=_tensor_raw_bytes(site_visits_t),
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


@dataclass(slots=True)
class BatchStepCursor:
    """Single `q_len = 1` decode step demand for one active slot inside `ContinuousStepBatcher`."""

    slot: Any
    token_id: int
    resolved_bank: str
    record_token: bool = True
    capture_sites: list[LoopSiteKey] | None = None
    capture_layers: list[int] | None = None
    capture_residual: bool = False
    active_thinking: bool = False
    deflator: Visit41DeflationStepper | None = None
    observe_passive_v41: bool = False
    clause_token_spans: list[tuple[int, int]] | None = None
    clause_mass_acc: list[float] | None = None
    anchor_site_steps: list[int] | None = None


@dataclass(slots=True)
class BatchStepResult:
    """Per-slot result returned by `ContinuousStepBatcher.step_decode_batch`."""

    logits_1d: torch.Tensor
    captured_sites: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    captured_layers: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    anchor_mlp_in_bf16: torch.Tensor | None = None
    anchor_resid_post_bf16: torch.Tensor | None = None


class ContinuousStepBatcher:
    """Subblock-split `[B, 1, D]` continuous decode batcher sharing `SparseMoeBlock` + `SidecarMoEWrapper`
    + `lm_head` weights once per step across $B$ unpadded per-slot `DynamicCache` instances (`D4`)."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self._layer_wrappers: dict[int, SidecarMoEWrapper] = {}
        self._can_use_layer_wrappers: bool = self._init_layer_wrappers()
        self.max_observed_batch_size: int = 0
        self.total_batched_steps: int = 0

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

        for smap in sb._by_bank.values():
            for sc in smap.values():
                if sc.router_weights is not None or sc.slot_calib_mask is not None:
                    # Mixed per-slot router or calibration masks delegate cleanly to `apply_visit_step`.
                    if sc.router_weights is not None:
                        return False
                    vals = set(float(v) for v in sc.slot_calib_mask.tolist())
                    if len(vals) > 1:
                        return False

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
                    torch.equal(sc.w_gate, first_sc.w_gate)
                    and torch.equal(sc.w_up, first_sc.w_up)
                    and torch.equal(sc.w_down, first_sc.w_down)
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
                    base_mlp=None,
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
    ) -> torch.Tensor:
        sb = self.engine.sidecar_bank
        if not sb.is_mounted:
            return post_mlp_batch
        if all(b == "Base" and not sb._permanent_static for b in resolved_banks):
            return post_mlp_batch

        coord = visit_step_to_coord(v_step, self.engine.topology)
        wrapper = self._layer_wrappers.get(layer_idx) if self._can_use_layer_wrappers else None

        # Group batch indices by `resolved_bank` so identical banks share 1 vectorized sidecar pass:
        groups: dict[str, list[int]] = {}
        for idx, b_key in enumerate(resolved_banks):
            groups.setdefault(b_key, []).append(idx)

        out = post_mlp_batch.clone()
        for b_key, indices in groups.items():
            if b_key == "Base" and not sb._permanent_static:
                continue
            if len(indices) == len(resolved_banks):
                sub_post = post_mlp_batch
                sub_z = z_pre_batch
            else:
                idx_t = torch.tensor(indices, dtype=torch.long, device=post_mlp_batch.device)
                sub_post = post_mlp_batch.index_select(0, idx_t)
                sub_z = z_pre_batch.index_select(0, idx_t)

            if wrapper is not None:
                swapped = wrapper.swap_bank(b_key)
                if swapped == "Base":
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
        tm = eng.text_model
        cfg = eng.text_config
        topo = eng.topology
        dev = eng.device
        dtype = next(tm.parameters()).dtype
        loop_start = int(cfg.loop_layer_index_start)
        loop_end = int(cfg.loop_layer_index_end)
        n_layers = int(cfg.num_hidden_layers)
        total_steps = topo.total_visit_steps
        b_sz = len(cursors)
        if b_sz > self.max_observed_batch_size:
            self.max_observed_batch_size = b_sz
        self.total_batched_steps += 1

        pos_ids_per_slot: list[torch.Tensor] = []
        site_targets_per_slot: list[dict[int, str]] = []
        layer_targets_per_slot: list[dict[int, str]] = []
        anchor_step_pos_per_slot: list[dict[int, int] | None] = []
        anchor_z_per_slot: list[torch.Tensor | None] = []
        anchor_h_per_slot: list[torch.Tensor | None] = []
        resolved_banks: list[str] = []

        for cur in cursors:
            eng._ensure_slot_resident(cur.slot)
            if cur.slot.cache is None:
                cur.slot.cache = create_inkling_loop_cache(cfg)
            enforce_no_record_past(cur.slot.cache)
            if cur.record_token:
                eng._record_forwarded_tokens(cur.slot, cur.resolved_bank, [int(cur.token_id)])
            past_seen = int(cur.slot.cache.get_seq_length())
            pos_ids_per_slot.append(torch.tensor([[past_seen]], dtype=torch.long, device=dev))
            resolved_banks.append(cur.resolved_bank)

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
                anchor_z_per_slot.append(torch.empty((n_anc, eng.d_model), dtype=torch.bfloat16, device="cpu"))
                anchor_h_per_slot.append(torch.empty((n_anc, eng.d_model), dtype=torch.bfloat16, device="cpu"))
            else:
                anchor_step_pos_per_slot.append(None)
                anchor_z_per_slot.append(None)
                anchor_h_per_slot.append(None)

        results = [BatchStepResult(logits_1d=torch.empty(0)) for _ in range(b_sz)]

        def _vec_1d(t_1d: torch.Tensor) -> list[float]:
            return [float(x) for x in t_1d.detach().to("cpu", dtype=torch.float32).tolist()]

        with torch.no_grad():
            input_ids = torch.tensor([[int(c.token_id)] for c in cursors], dtype=torch.long, device=dev)
            hidden = tm.embed_tokens(input_ids)  # [B, 1, D]
            block_states = hidden.new_zeros(b_sz, 1, 0, int(cfg.hidden_size))

            def _run_batched_visit(
                v_step: int,
                layer_idx: int,
                h_in: torch.Tensor,
                b_states: torch.Tensor,
                messages: torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                lyr = tm.layers[layer_idx]
                c_idx = visit_to_cache_idx(v_step, topo)
                block_res = h_in
                mlp_msg = None

                if lyr.attention_type == "sliding_attention":
                    h_a = lyr.attention_input(b_states, h_in)[0] if lyr.attention_input is not None else h_in
                    if messages is None:
                        q_in = k_in = v_in = lyr.input_layernorm(h_a).to(dtype)
                    else:
                        qm, km, vm, mlp_msg = messages.unbind(-2)
                        q_in = lyr.input_layernorm(lyr.q_message_gate(h_a, qm)).to(dtype)
                        k_in = lyr.input_layernorm(lyr.k_message_gate(h_a, km)).to(dtype)
                        v_in = lyr.input_layernorm(lyr.v_message_gate(h_a, vm)).to(dtype)
                else:
                    if lyr.attention_input is None:
                        qh = kh = vh = h_in
                    else:
                        qh, kh, vh = lyr.attention_input(b_states, h_in)
                    if messages is not None:
                        qm, km, vm, mlp_msg = messages.unbind(-2)
                        qh = lyr.q_message_gate(qh, qm)
                        kh = lyr.k_message_gate(kh, km)
                        vh = lyr.v_message_gate(vh, vm)
                    q_in = lyr.q_input_layernorm(qh).to(dtype)
                    k_in = lyr.k_input_layernorm(kh).to(dtype)
                    v_in = lyr.v_input_layernorm(vh).to(dtype)

                # Subblock-split: step each slot's `self_attn` + `ShortConv` on its unpadded `bsz=1` cache!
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
                    attn_parts.append(ac_b)
                attn_conv = attn_parts[0] if b_sz == 1 else torch.cat(attn_parts, dim=0)

                res = h_m = attn_conv.float()
                if lyr.is_block_boundary:
                    b_next = torch.cat([b_states, block_res.unsqueeze(-2)], dim=-2)
                else:
                    b_next = b_states
                    res = h_m = block_res.float() + h_m

                h_m_pre = lyr.mlp_input(b_next, h_m)[0]
                if mlp_msg is not None:
                    h_m_pre = lyr.mlp_message_gate(h_m_pre, mlp_msg)
                z_pre = lyr.post_attention_layernorm(h_m_pre).to(dtype)  # [B, 1, D]

                for b_i, cur in enumerate(cursors):
                    st_map = site_targets_per_slot[b_i]
                    lt_map = layer_targets_per_slot[b_i]
                    if v_step in st_map or v_step in lt_map:
                        rec: dict[str, list[float]] = {"pre_mlp": _vec_1d(z_pre[b_i, 0])}
                        if cur.capture_residual:
                            rec["residual"] = _vec_1d(h_m_pre[b_i, 0])
                        if v_step in st_map:
                            results[b_i].captured_sites[st_map[v_step]] = rec
                        if v_step in lt_map:
                            results[b_i].captured_layers[lt_map[v_step]] = dict(rec)

                # Shared `[B, 1, D]` `128`-expert `SparseMoeBlock` pass (reads MoE weights ONCE across all B!):
                mlp_out = lyr.mlp(z_pre)

                post_parts = [
                    eng.decode_kernels.forward_post_mlp_conv_1tok(
                        lyr, mlp_out[b_i : b_i + 1], cursors[b_i].slot.cache, c_idx
                    )
                    for b_i in range(b_sz)
                ]
                post_mlp = post_parts[0] if b_sz == 1 else torch.cat(post_parts, dim=0)
                post_mlp = self._apply_batched_sidecar_at_visit(
                    v_step, layer_idx, post_mlp, z_pre, resolved_banks
                )
                h_out = (res + post_mlp).to(dtype)

                if any(
                    (c.active_thinking or c.observe_passive_v41) and c.deflator is not None and v_step == c.deflator.target_visit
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

                for b_i in range(b_sz):
                    anc_map = anchor_step_pos_per_slot[b_i]
                    if anc_map is not None and v_step in anc_map:
                        anc_pos = anc_map[v_step]
                        z_buf = anchor_z_per_slot[b_i]
                        h_buf = anchor_h_per_slot[b_i]
                        assert z_buf is not None and h_buf is not None
                        z_buf[anc_pos].copy_(z_pre[b_i, 0].detach().to(device="cpu", dtype=torch.bfloat16))
                        h_buf[anc_pos].copy_(h_out[b_i, 0].detach().to(device="cpu", dtype=torch.bfloat16))

                return h_out, b_next

            v_cursor = 0
            for l_i in range(loop_start):
                hidden, block_states = _run_batched_visit(v_cursor, l_i, hidden, block_states)
                v_cursor += 1
            pre_h, pre_b = hidden, block_states
            n_pre_b = int(pre_b.shape[-2])
            for l_i in range(loop_start, loop_end):
                hidden, block_states = _run_batched_visit(v_cursor, l_i, hidden, block_states)
                v_cursor += 1
            for _pass in range(1, int(cfg.loop_num_passes)):
                prev_b = block_states[..., n_pre_b + 1 :, :]
                prev_h = hidden
                hidden, block_states = pre_h, pre_b
                for loop_li, l_i in enumerate(range(loop_start, loop_end)):
                    msgs = tm.message_input(prev_b, prev_h, loop_li)
                    hidden, block_states = _run_batched_visit(v_cursor, l_i, hidden, block_states, msgs)
                    v_cursor += 1
            for l_i in range(loop_end, n_layers):
                hidden, block_states = _run_batched_visit(v_cursor, l_i, hidden, block_states)
                v_cursor += 1

            final_last = tm.final_input(block_states, hidden)[0]
            normed_last = tm.norm(final_last).to(dtype)
            logits_batch = eng.model.logit_softcap(eng.model.lm_head(normed_last).float())  # [B, 1, V]

            for b_i, cur in enumerate(cursors):
                l_1d = logits_batch[b_i, 0, :].detach().float()
                cur.slot.last_logits = l_1d
                cur.slot.last_captured_sites = dict(results[b_i].captured_sites)
                cur.slot.last_captured_layers = dict(results[b_i].captured_layers)
                results[b_i].logits_1d = l_1d
                results[b_i].anchor_mlp_in_bf16 = anchor_z_per_slot[b_i]
                results[b_i].anchor_resid_post_bf16 = anchor_h_per_slot[b_i]

        return results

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
            TOK_CONTENT_THINKING,
            TOK_END_MESSAGE,
            TOK_MESSAGE_MODEL,
            TOK_MODEL_END_SAMPLING,
            _parse_site_coord_item,
        )

        eng = self.engine
        if slot_id not in eng._kv_slots:
            eng._kv_slots[slot_id] = eng._new_slot_state()
        slot = eng._kv_slots[slot_id]
        eng._ensure_slot_resident(slot)
        if slot.cache is None:
            slot.cache = create_inkling_loop_cache(eng.text_config)
        slot.active_ll_matcher = None
        slot.active_grammar_span_key = None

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
        eng._guard_exo_isa_branches_ready(
            branches,
            allow_unpatched_override=bool(req.get("allow_unpatched_exo_isa", False)),
        )

        pre_snap_id = req.get("save_pre_turn_snapshot")
        if pre_snap_id is not None and str(pre_snap_id).strip():
            slot.snapshots.save_snapshot(str(pre_snap_id), slot)

        resolved_role_bank = eng.sidecar_bank.resolve_bank_key(req.get("role_stance_bank", "Base"))
        resolved_orient_bank = eng.sidecar_bank.resolve_bank_key(req.get("orient_bank", "OrientTrunk"))
        if "role_stance_bank" in req and req.get("role_stance_bank") is not None:
            slot.role_bank = resolved_role_bank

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
        generator = None
        if seed is not None:
            try:
                generator = torch.Generator(device=eng.device)
            except RuntimeError:
                generator = torch.Generator(device="cpu")
            generator.manual_seed(int(seed))

        raw_open_env = req.get("open_thinking_envelope")
        if raw_open_env is False:
            max_orient_tokens = 0
            open_thinking_envelope = False
        else:
            max_orient_tokens = max(0, int(req.get("max_orient_thinking_tokens", DEFAULT_EXO_MAX_TURN_TOKENS)))
            open_thinking_envelope = (
                bool(raw_open_env)
                if raw_open_env is not None
                else (max_orient_tokens > 0 or any(b.plan_gear_shift is not None for b in branches))
            )
        strip_thinking = bool(req.get("strip_completed_thinking_from_kv", False))

        capture_sites = [_parse_site_coord_item(x) for x in (req.get("capture_sites") or [])]
        capture_residual = bool(req.get("capture_residual", False))
        captured_sites_final: dict[str, dict[str, list[float]]] = {}

        clause_spans = parse_clause_token_spans(req.get("clause_token_spans"))
        clause_mass_acc: list[float] | None = [0.0] * len(clause_spans) if clause_spans else None

        raw_anchor_kinds = req.get("capture_anchor_kinds") or []
        parsed_anchor_kinds = [normalize_anchor_kind(k) for k in raw_anchor_kinds]
        raw_states_out = req.get("states_safetensors_out")
        states_out_path = (
            Path(str(raw_states_out))
            if raw_states_out is not None and str(raw_states_out).strip()
            else None
        )
        need_anchors = bool(parsed_anchor_kinds) or (states_out_path is not None)
        if need_anchors and not parsed_anchor_kinds:
            parsed_anchor_kinds = ["turn_open_think" if open_thinking_envelope else "cot_end_handoff"]
        anchor_site_steps: list[int] | None = (
            resolve_anchor_site_steps(
                states_out_path,
                capture_sites,
                eng.topology.total_visit_steps,
                eng.topology,
            )
            if need_anchors
            else None
        )
        captured_anchors_by_kind: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        orient_anchor_snapshots: list[tuple[torch.Tensor, torch.Tensor]] = []

        raw_deflator_spec = req.get("visit41_deflator")
        max_plan_budget = max(
            (b.plan_gear_shift.max_plan_tokens for b in branches if b.plan_gear_shift is not None),
            default=0,
        )
        deflator_budget = max(64, max_orient_tokens + max_plan_budget + 4)
        prior_v41_hist = list(slot.visit41_turn_history)
        if raw_deflator_spec is not None:
            deflator = Visit41DeflationStepper.from_wire_spec(
                raw_deflator_spec,
                d_model=eng.d_model,
                device=eng.device,
                max_tokens=deflator_budget,
                prior_turn_history=prior_v41_hist,
            )
        else:
            deflator = Visit41DeflationStepper(
                mu_bg=torch.zeros((eng.d_model,), dtype=torch.float64, device=eng.device),
                q_k=torch.empty((eng.d_model, 0), dtype=torch.float64, device=eng.device),
                gamma=1.0,
                max_tokens=deflator_budget,
                rut_cosine_threshold=0.98,
                auto_deflate_on_rut=True,
                max_rut_lag=DEFAULT_MAX_RUT_LAG,
                prior_turn_history=prior_v41_hist,
            )

        orient_token_ids: list[int] = []
        orient_thinking_md = ""
        plan_hdr_token_ids: list[int] = []
        plan_body_token_ids: list[int] = []
        plan_section_md: str | None = None
        resolved_plan_bank = "Base"
        thinking_truncated = False
        internal_rollback_key = "__internal_pre_thinking_rollback__"

        def _forward_chunk_on_slot(
            bank_key: str,
            chunk_ids: list[int],
            *,
            cap_sites: list[LoopSiteKey] | None = None,
            cap_res: bool = False,
            active_think_last: bool = False,
            passive_v41: bool = False,
            track_clause_mass: bool = True,
            want_anchor: bool = False,
        ) -> tuple[dict[str, dict[str, list[float]]], tuple[torch.Tensor, torch.Tensor] | None]:
            if not chunk_ids:
                return {}, None
            if len(chunk_ids) == 1:
                step_res = yield BatchStepCursor(
                    slot=slot,
                    token_id=chunk_ids[0],
                    resolved_bank=bank_key,
                    record_token=True,
                    capture_sites=cap_sites,
                    capture_residual=cap_res,
                    active_thinking=active_think_last,
                    deflator=deflator,
                    observe_passive_v41=passive_v41,
                    clause_token_spans=clause_spans if track_clause_mass else None,
                    clause_mass_acc=clause_mass_acc if track_clause_mass else None,
                    anchor_site_steps=anchor_site_steps if want_anchor else None,
                )
                anc_pair = (
                    (step_res.anchor_mlp_in_bf16, step_res.anchor_resid_post_bf16)
                    if (
                        want_anchor
                        and step_res.anchor_mlp_in_bf16 is not None
                        and step_res.anchor_resid_post_bf16 is not None
                    )
                    else None
                )
                return step_res.captured_sites, anc_pair

            eng._record_forwarded_tokens(slot, bank_key, chunk_ids)
            anc_holder: dict[str, torch.Tensor] = {}
            cs_out, _ = eng._forward_tokens(
                bank_key,
                chunk_ids,
                slot=slot,
                capture_sites=cap_sites,
                capture_residual=cap_res,
                active_thinking=active_think_last,
                deflator=deflator if (active_think_last or passive_v41) else None,
                deflator_last_token_only=True,
                observe_passive_v41=passive_v41 and not active_think_last,
                clause_token_spans=clause_spans if track_clause_mass else None,
                clause_mass_acc=clause_mass_acc if track_clause_mass else None,
                anchor_site_steps=anchor_site_steps if want_anchor else None,
                anchor_out=anc_holder if want_anchor else None,
            )
            anc_pair = (
                (anc_holder["mlp_in"], anc_holder["resid_post"])
                if ("mlp_in" in anc_holder and "resid_post" in anc_holder)
                else None
            )
            return cs_out, anc_pair

        if open_thinking_envelope:
            if strip_thinking:
                slot.snapshots.save_snapshot(internal_rollback_key, slot)

            # Beat 1 (Orient): prefill `<|message_model|><|content_thinking|>` under `role_stance_bank`
            open_think = [TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING]
            _, anc_open = yield from _forward_chunk_on_slot(
                resolved_role_bank,
                open_think,
                active_think_last=True,
                want_anchor=need_anchors,
            )
            if anc_open is not None:
                captured_anchors_by_kind["turn_open_think"] = anc_open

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
                    active_thinking=True,
                    deflator=deflator,
                    clause_token_spans=clause_spans,
                    clause_mass_acc=clause_mass_acc,
                    anchor_site_steps=anchor_site_steps if want_mid_anchor else None,
                )
                if (
                    want_mid_anchor
                    and step_r.anchor_mlp_in_bf16 is not None
                    and step_r.anchor_resid_post_bf16 is not None
                ):
                    orient_anchor_snapshots.append((step_r.anchor_mlp_in_bf16, step_r.anchor_resid_post_bf16))

            if want_mid_anchor and orient_anchor_snapshots:
                captured_anchors_by_kind["cot_mid_realization"] = orient_anchor_snapshots[
                    len(orient_anchor_snapshots) // 2
                ]

            think_pieces.append(think_utf8.push_token_bytes(b"", final=True))
            orient_thinking_md = "".join(think_pieces)
            thinking_truncated = (not saw_end_orient) and (max_orient_tokens > 0)

            # Beat 2 (Lookahead Opcode Latch): checkpoint tip, forward `[200010, 200001]`, sample legal `ExoChannel`
            tip_ckpt = capture_tip_crop_checkpoint(slot, max_crop_tokens=2, topology=eng.topology)
            pre_lookahead_clause_mass = list(clause_mass_acc) if clause_mass_acc is not None else None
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
                captured_anchors_by_kind["cot_end_handoff"] = anc_handoff
        else:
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
                captured_anchors_by_kind["turn_open_think"] = anc_open
                captured_anchors_by_kind["cot_end_handoff"] = anc_open

        if len(branches) == 1:
            chosen_branch = branches[0]
        else:
            r_logits = slot.last_logits.detach().float().clone()
            masked_op = r_logits.clone().fill_(float("-inf"))
            for b in branches:
                if 0 <= b.token_id < int(r_logits.shape[-1]):
                    masked_op[b.token_id] = r_logits[b.token_id]
            picked_tok_id = eng._sample_from_logits(
                masked_op, temperature=temperature, min_p=min_p, generator=generator
            )
            chosen_branch = next(b for b in branches if b.token_id == picked_tok_id)

        # Beat 3 (Conditional Intra-CoT Gear-Shift):
        gear = chosen_branch.plan_gear_shift
        if gear is not None and open_thinking_envelope and tip_ckpt is not None:
            crop_tip_exact(slot, 2, tip_ckpt, topology=eng.topology)
            if clause_mass_acc is not None and pre_lookahead_clause_mass is not None:
                clause_mass_acc[:] = pre_lookahead_clause_mass
            resolved_plan_bank = eng.sidecar_bank.resolve_bank_key(gear.plan_bank)
            if gear.arm_visit41_deflator and deflator is not None:
                deflator.arm()
            elif (
                raw_deflator_spec is None
                and deflator is not None
                and int(deflator._dynamic_rut_q.shape[1]) == 0
            ):
                deflator.disarm()

            plan_hdr_token_ids = eng.plain_codec.encode_plain(gear.section_header_markdown)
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
            saw_end_plan = gear.max_plan_tokens == 0
            if gear.max_plan_tokens > 0:
                thinking_truncated = False
            for _ in range(gear.max_plan_tokens):
                p_logits = slot.last_logits.detach().float().clone()
                eng.bitmask_buffer.apply_plain_and_stop_seal_inplace(
                    p_logits,
                    allow_stop=True,
                    legal_stop_token_ids=(TOK_END_MESSAGE,),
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
                    active_thinking=True,
                    deflator=deflator,
                    clause_token_spans=clause_spans,
                    clause_mass_acc=clause_mass_acc,
                )

            plan_pieces.append(plan_utf8.push_token_bytes(b"", final=True))
            plan_body_text = "".join(plan_pieces)
            if not saw_end_plan and gear.max_plan_tokens > 0:
                thinking_truncated = True
            if plan_hdr_token_ids or plan_body_token_ids:
                plan_section_md = gear.section_header_markdown + plan_body_text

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
                captured_anchors_by_kind["cot_end_handoff"] = anc_re_handoff

        # Forward single-token `ExoChannel` opcode (`ModeLabel`) under `OrientTrunk`:
        chosen_tok_id = chosen_branch.token_id
        want_hinge_anchor = need_anchors and "code_fence_hinge" in parsed_anchor_kinds
        mode_step_res = yield BatchStepCursor(
            slot=slot,
            token_id=chosen_tok_id,
            resolved_bank=resolved_orient_bank,
            record_token=True,
            clause_token_spans=clause_spans,
            clause_mass_acc=clause_mass_acc,
            anchor_site_steps=anchor_site_steps if want_hinge_anchor else None,
        )
        if (
            want_hinge_anchor
            and mode_step_res.anchor_mlp_in_bf16 is not None
            and mode_step_res.anchor_resid_post_bf16 is not None
        ):
            captured_anchors_by_kind["code_fence_hinge"] = (
                mode_step_res.anchor_mlp_in_bf16,
                mode_step_res.anchor_resid_post_bf16,
            )

        # Beat 4 (Direct Held-Karp Payload):
        resolved_payload_bank = eng.sidecar_bank.resolve_bank_key(chosen_branch.payload_bank)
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
                ff_tids = [int(t) for t in matcher.compute_ff_tokens()[:rem_budget]]
                if ff_tids and all(0 <= t < eng.natural_vocab_limit for t in ff_tids):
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
                )
            if not bool(torch.isfinite(p_logits).any().item()):
                raise RuntimeError("No legal payload tokens remain under payload_grammar")
            p_tid = eng._sample_from_logits(
                p_logits, temperature=temperature, min_p=min_p, generator=generator
            )
            if p_tid == TOK_END_MESSAGE:
                closed_with_end_msg = True
                break
            if matcher is not None:
                if not matcher.consume_token(p_tid):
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
                clause_token_spans=clause_spans,
                clause_mass_acc=clause_mass_acc,
            )

        payload_pieces.append(payload_utf8.push_token_bytes(b"", final=True))
        raw_payload = "".join(payload_pieces)
        if not closed_with_end_msg and matcher is not None and not matcher.is_accepting():
            raise RuntimeError(
                f"max_payload_tokens ({chosen_branch.max_payload_tokens}) exhausted before payload_grammar accepted"
            )

        close_tokens = [TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING]
        want_digest_anchor = need_anchors and "post_probe_digest" in parsed_anchor_kinds
        if open_thinking_envelope and strip_thinking and not thinking_truncated:
            slot.snapshots.restore_snapshot(internal_rollback_key, slot)
            slot.snapshots._snapshots.pop(internal_rollback_key, None)

            if capture_sites:
                cs_re, _ = yield from _forward_chunk_on_slot(
                    resolved_orient_bank,
                    [TOK_MESSAGE_MODEL],
                    cap_sites=capture_sites,
                    cap_res=capture_residual,
                    track_clause_mass=False,
                )
                captured_sites_final.update(cs_re)
                yield from _forward_chunk_on_slot(
                    resolved_orient_bank,
                    [chosen_tok_id],
                    track_clause_mass=False,
                )
            else:
                orient_chunk = [TOK_MESSAGE_MODEL, chosen_tok_id]
                yield from _forward_chunk_on_slot(
                    resolved_orient_bank,
                    orient_chunk,
                    track_clause_mass=False,
                )

            payload_all = [*hud_token_ids, *payload_token_ids]
            if payload_all:
                yield from _forward_chunk_on_slot(
                    resolved_payload_bank,
                    payload_all,
                    track_clause_mass=False,
                )
            _, anc_close = yield from _forward_chunk_on_slot(
                "Base",
                close_tokens,
                track_clause_mass=False,
                want_anchor=want_digest_anchor,
            )
            if anc_close is not None:
                captured_anchors_by_kind["post_probe_digest"] = anc_close
        else:
            if strip_thinking:
                slot.snapshots._snapshots.pop(internal_rollback_key, None)
            _, anc_close = yield from _forward_chunk_on_slot(
                "Base",
                close_tokens,
                want_anchor=want_digest_anchor,
            )
            if anc_close is not None:
                captured_anchors_by_kind["post_probe_digest"] = anc_close

        # Update per-slot whitened `Visit-41` turn history AFTER any internal thinking-strip restore:
        v41_max_lag4_cos: float | None = None
        if deflator is not None:
            v41_max_lag4_cos = deflator.v41_whitened_max_lag4_cos
            v_turn = deflator.finalized_turn_whitened_vector()
            if v_turn is not None:
                slot.visit41_turn_history.append(v_turn)
                if len(slot.visit41_turn_history) > 16:
                    del slot.visit41_turn_history[: len(slot.visit41_turn_history) - 16]
            eng.last_visit41_telemetry = {
                "steps_applied": deflator.steps_applied,
                "rut_events": deflator.rut_events,
                "max_adjacent_cosine": deflator.max_adjacent_cosine,
                "v41_whitened_max_lag4_cos": v41_max_lag4_cos,
            }

        eng._save_auto_boundary_snapshot(slot)
        post_snap_id = req.get("save_post_turn_snapshot")
        if post_snap_id is not None and str(post_snap_id).strip():
            slot.snapshots.save_snapshot(str(post_snap_id), slot)

        visit41_anchor_id: int | None = None
        if need_anchors and anchor_site_steps is not None:
            fallback_anc = (
                captured_anchors_by_kind.get("turn_open_think")
                or captured_anchors_by_kind.get("cot_end_handoff")
                or next(iter(captured_anchors_by_kind.values()), None)
            )
            if fallback_anc is not None:
                z_rows: list[torch.Tensor] = []
                h_rows: list[torch.Tensor] = []
                v41_offset = 0
                picked_v41_offset = False
                for idx_k, kind in enumerate(parsed_anchor_kinds):
                    pair = captured_anchors_by_kind.get(kind, fallback_anc)
                    z_rows.append(pair[0])
                    h_rows.append(pair[1])
                    if not picked_v41_offset and kind in ("turn_open_think", "cot_end_handoff"):
                        v41_offset = idx_k
                        picked_v41_offset = True
                if states_out_path is not None:
                    base_aid = append_turn_anchor_states_safetensors(
                        states_out_path, z_rows, h_rows, anchor_site_steps
                    )
                else:
                    base_aid = eng._allocate_ephemeral_anchor_ids(len(z_rows))
                visit41_anchor_id = int(base_aid + v41_offset)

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
                [TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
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
                [TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
            )
        else:
            _push_span(
                "TurnOpenPrefill",
                "HarnessPen",
                None,
                resolved_orient_bank,
                "<|message_model|>",
                [TOK_MESSAGE_MODEL],
            )

        _push_span(
            "ModeLabel",
            "RouterPen",
            resolved_orient_bank,
            resolved_orient_bank,
            chosen_branch.token_str,
            [chosen_tok_id],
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
        if closed_with_end_msg:
            _push_span(
                "PayloadBody",
                "PayloadPen",
                resolved_payload_bank,
                "Base",
                "<|end_message|>",
                [TOK_END_MESSAGE],
            )
            _push_span(
                "TurnComplete",
                "HarnessPen",
                None,
                "Base",
                "<|content_model_end_sampling|>",
                [TOK_MODEL_END_SAMPLING],
            )
        else:
            _push_span(
                "TurnComplete",
                "HarnessPen",
                None,
                "Base",
                "<|end_message|><|content_model_end_sampling|>",
                [TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING],
            )

        out: dict[str, Any] = {
            "channel": chosen_branch.channel,
            "orient_thinking_md": orient_thinking_md,
            "raw_payload": raw_payload,
            "thinking_truncated": thinking_truncated,
            "spans": spans,
            "seq_len_after": int(slot.cache.get_seq_length()),
        }
        if plan_section_md is not None:
            out["plan_section_md"] = plan_section_md
        if injected_hud is not None:
            out["injected_hud"] = injected_hud
        if captured_sites_final:
            out["captured_sites"] = captured_sites_final
        if clause_mass_acc is not None:
            out["l23_clause_attn_mass"] = [float(v) for v in clause_mass_acc]
        if v41_max_lag4_cos is not None:
            out["v41_whitened_max_lag4_cos"] = float(v41_max_lag4_cos)
        if visit41_anchor_id is not None:
            out["visit41_anchor_id"] = int(visit41_anchor_id)
        return out

    def run_single_span(self, req: dict[str, Any], *, kv_slot: str = "default") -> dict[str, Any]:
        """Drive 1 Option-C turn via `_drive_option_c_turn_coroutine` and attach `status = 'generated_span'`."""
        req_slot = req.get("kv_slot")
        eff_slot = _normalize_kv_slot_id(req_slot if req_slot is not None else kv_slot)
        self.engine.select_kv_slot(eff_slot)
        coro = self._drive_option_c_turn_coroutine(req, eff_slot)
        try:
            demand = next(coro)
            while True:
                res = self.step_decode_batch([demand])[0]
                demand = coro.send(res)
        except StopIteration as stop:
            return {"status": "generated_span", **stop.value}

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
                for (idx, coro, _), step_res in zip(active_coros, batch_results):
                    try:
                        next_demand = coro.send(step_res)
                        next_active.append((idx, coro, next_demand))
                    except StopIteration as stop:
                        outputs[idx] = stop.value
                active_coros = next_active
        finally:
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
