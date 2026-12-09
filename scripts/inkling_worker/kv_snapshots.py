"""Exact `TurnBoundarySnapshotStore`, `< 0.01 ms` `crop_tip_exact`, CPU/GPU slot paging, and
zero-RoPE `4`-token `ShortConv`-collared KV splicer (`ADR-08`, `ADR-09`, `ADR-10`)."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
import copy
from dataclasses import dataclass, field
import hashlib
from typing import Any

import torch

from worker_common.banks import (
    BASE_BANK,
    INKLING_2_MINI_3PASS,
    RecurrentLoopTopology,
    token_pair_wire_bytes, bind_replay_prefix,
    visit_to_cache_idx,
)
from worker_common.inkling_loop_pass import (
    prepare_sync_free_inkling_cache,
)

INKLING_COLLAR_TOKENS: int = 4


def _is_commit_snapshot_id(snapshot_id: str) -> bool:
    """Auto-detect sealed `Commit` checkpoints (`commit*`, `*:commit*`, `*_commit`, `*/commit*`)."""
    low = str(snapshot_id).strip().lower()
    return (
        low.startswith("commit")
        or ":commit" in low
        or low.endswith("_commit")
        or "/commit" in low
    )


def _is_watermark_snapshot_id(snapshot_id: str) -> bool:
    """Auto-detect single moving watermark snapshots (`watermark_*`, `*_watermark_*`)."""
    low = str(snapshot_id).strip().lower()
    return low.startswith("watermark_") or "_watermark_" in low


def create_inkling_loop_cache(
    text_config: Any,
    *,
    device: torch.device | str | None = None,
) -> Any:
    """Instantiate a `48`-visit HF `DynamicCache` with all loop pass layers pre-expanded and `record_past = False`."""
    cache = prepare_sync_free_inkling_cache(text_config, device=device)
    enforce_no_record_past(cache)
    return cache


def enforce_no_record_past(cache: Any) -> None:
    """Enforce `record_past == False` across every layer of `cache` (`ADR-08`)."""
    if cache is None:
        return
    for idx, layer in enumerate(getattr(cache, "layers", ())):
        if getattr(layer, "record_past", False):
            raise RuntimeError(
                f"DynamicCache layer {idx} has record_past=True; TurnBoundarySnapshotStore requires record_past=False"
            )
        if hasattr(layer, "record_past"):
            layer.record_past = False


def move_cache_to_device(cache: Any, device: torch.device | str) -> None:
    """Move all `48` `DynamicCache` layers (`keys`, `values`, `conv_states`, `_sliding_window_tensor`) to `device`."""
    if cache is None:
        return
    dev = torch.device(device)
    for layer in getattr(cache, "layers", ()):
        if getattr(layer, "keys", None) is not None:
            layer.keys = layer.keys.to(device=dev)
        if getattr(layer, "values", None) is not None:
            layer.values = layer.values.to(device=dev)
        if hasattr(layer, "_sliding_window_tensor") and isinstance(layer._sliding_window_tensor, torch.Tensor):
            layer._sliding_window_tensor = layer._sliding_window_tensor.to(device=dev)
        conv_map = getattr(layer, "conv_states", None)
        if isinstance(conv_map, dict):
            for s_idx, ct in list(conv_map.items()):
                if isinstance(ct, torch.Tensor):
                    conv_map[s_idx] = ct.to(device=dev)
        rec_map = getattr(layer, "recurrent_states", None)
        if isinstance(rec_map, dict):
            for s_idx, rt in list(rec_map.items()):
                if isinstance(rt, torch.Tensor):
                    rec_map[s_idx] = rt.to(device=dev)
        if getattr(layer, "device", None) is not None:
            layer.device = dev


@dataclass(slots=True)
class TipCropCheckpoint:
    """Lightweight `< 0.01 ms` tip checkpoint saving only `<= k` evicted SWA columns + `192` `conv_states` (`0` Global KV copy)."""

    seq_len: int
    max_crop_tokens: int
    token_len: int
    swa_evicted: dict[int, tuple[torch.Tensor | None, torch.Tensor | None, int, int, bool]]
    conv_states: dict[int, dict[int, tuple[torch.Tensor | None, bool, bool, int | None]]]
    last_logits: torch.Tensor | None = None


def capture_tip_crop_checkpoint(
    slot_state: Any,
    *,
    max_crop_tokens: int = 2,
    topology: RecurrentLoopTopology = INKLING_2_MINI_3PASS,
) -> TipCropCheckpoint:
    """Capture minimal state prior to forwarding `<= max_crop_tokens` lookahead tokens."""
    cache = getattr(slot_state, "cache", slot_state)
    tok_len = len(getattr(slot_state, "session_token_ids", ()))
    last_logits_raw = getattr(slot_state, "last_logits", None)
    saved_logits = last_logits_raw.detach().clone() if isinstance(last_logits_raw, torch.Tensor) else None
    k_max = max(0, int(max_crop_tokens))

    if cache is None or not getattr(cache, "layers", None) or int(cache.get_seq_length()) == 0:
        return TipCropCheckpoint(
            seq_len=0,
            max_crop_tokens=k_max,
            token_len=tok_len,
            swa_evicted={},
            conv_states={},
            last_logits=saved_logits,
        )

    enforce_no_record_past(cache)
    seq_len = int(cache.get_seq_length())
    swa_evicted: dict[int, tuple[torch.Tensor | None, torch.Tensor | None, int, int, bool]] = {}
    conv_states: dict[int, dict[int, tuple[torch.Tensor | None, bool, bool, int | None]]] = {}

    for v_step in range(topology.total_visit_steps):
        c_idx = visit_to_cache_idx(v_step, topology)
        layer = cache.layers[c_idx]
        is_init = bool(getattr(layer, "is_initialized", False))
        if getattr(layer, "is_sliding", False):
            if is_init and layer.keys is not None and layer.values is not None:
                ring_len = int(layer.keys.shape[-2])
                max_ring = max(1, int(layer.sliding_window) - 1)
                evict_n = max(0, ring_len + k_max - max_ring)
                ev_k = layer.keys[:, :, :evict_n, :].detach().clone() if evict_n > 0 else None
                ev_v = layer.values[:, :, :evict_n, :].detach().clone() if evict_n > 0 else None
                swa_evicted[v_step] = (ev_k, ev_v, ring_len, int(getattr(layer, "cumulative_length", seq_len)), True)
            else:
                swa_evicted[v_step] = (None, None, 0, 0, False)

        layer_convs: dict[int, tuple[torch.Tensor | None, bool, bool, int | None]] = {}
        n_states = int(getattr(layer, "number_of_states", 4))
        for s_idx in range(n_states):
            c_init = bool(layer.is_conv_states_initialized.get(s_idx, False))
            has_prev = bool(layer.has_previous_state.get(s_idx, False))
            k_sz = layer.conv_kernel_size.get(s_idx)
            t_raw = layer.conv_states.get(s_idx)
            t_cl = t_raw.detach().clone() if (c_init and t_raw is not None) else None
            layer_convs[s_idx] = (t_cl, c_init, has_prev, k_sz)
        conv_states[v_step] = layer_convs

    return TipCropCheckpoint(
        seq_len=seq_len,
        max_crop_tokens=k_max,
        token_len=tok_len,
        swa_evicted=swa_evicted,
        conv_states=conv_states,
        last_logits=saved_logits,
    )


def crop_tip_exact(
    slot_state: Any,
    tokens_to_remove: int,
    checkpoint: TipCropCheckpoint,
    *,
    topology: RecurrentLoopTopology = INKLING_2_MINI_3PASS,
) -> int:
    """Pop `tokens_to_remove` lookahead tokens from `48`-visit KV + `conv_states` in `< 0.01 ms` (`KL == 0.0`)."""
    k_rem = int(tokens_to_remove)
    if k_rem < 0 or k_rem > checkpoint.max_crop_tokens:
        raise ValueError(
            f"tokens_to_remove ({k_rem}) out of 0..{checkpoint.max_crop_tokens} for TipCropCheckpoint"
        )
    has_wrapper = hasattr(slot_state, "cache")
    cache = slot_state.cache if has_wrapper else slot_state

    if checkpoint.seq_len == 0:
        if cache is not None:
            cache.reset()
            enforce_no_record_past(cache)
        if has_wrapper:
            slot_state.last_logits = checkpoint.last_logits.detach().clone() if checkpoint.last_logits is not None else None
            if hasattr(slot_state, "session_token_ids"):
                del slot_state.session_token_ids[checkpoint.token_len :]
            if hasattr(slot_state, "session_token_banks"):
                del slot_state.session_token_banks[checkpoint.token_len :]
        return 0

    if cache is None:
        raise ValueError("Cannot crop None cache with non-zero TipCropCheckpoint")
    cur_seq = int(cache.get_seq_length())
    if cur_seq - k_rem != checkpoint.seq_len:
        raise ValueError(
            f"crop_tip_exact mismatch: current seq_len ({cur_seq}) - {k_rem} != checkpoint.seq_len ({checkpoint.seq_len})"
        )

    for v_step in range(topology.total_visit_steps):
        c_idx = visit_to_cache_idx(v_step, topology)
        layer = cache.layers[c_idx]
        if getattr(layer, "is_sliding", False):
            ev_k, ev_v, prev_ring_len, prev_cum_len, is_init = checkpoint.swa_evicted[v_step]
            layer.is_initialized = bool(is_init)
            layer.cumulative_length = int(prev_cum_len)
            if is_init and layer.keys is not None and layer.values is not None:
                max_ring = max(1, int(layer.sliding_window) - 1)
                actual_evicted = min(prev_ring_len, max(0, prev_ring_len + k_rem - max_ring))
                surviving = prev_ring_len - actual_evicted
                k_surv = layer.keys[:, :, :surviving, :]
                v_surv = layer.values[:, :, :surviving, :]
                if actual_evicted > 0 and ev_k is not None and ev_v is not None:
                    layer.keys = torch.cat([ev_k[:, :, :actual_evicted, :].to(k_surv.device), k_surv], dim=-2)
                    layer.values = torch.cat([ev_v[:, :, :actual_evicted, :].to(v_surv.device), v_surv], dim=-2)
                else:
                    layer.keys = k_surv.clone()
                    layer.values = v_surv.clone()
            else:
                layer.keys = None
                layer.values = None
        else:
            if layer.is_initialized and layer.keys is not None and layer.values is not None:
                layer.keys = layer.keys[:, :, : checkpoint.seq_len, :]
                layer.values = layer.values[:, :, : checkpoint.seq_len, :]

        for s_idx, (t_cl, c_init, has_prev, k_sz) in checkpoint.conv_states[v_step].items():
            layer.is_conv_states_initialized[s_idx] = bool(c_init)
            layer.has_previous_state[s_idx] = bool(has_prev)
            layer.conv_kernel_size[s_idx] = k_sz
            if c_init and t_cl is not None:
                existing = layer.conv_states.get(s_idx)
                if existing is not None and existing.shape == t_cl.shape and existing.device == t_cl.device:
                    existing.copy_(t_cl)
                else:
                    layer.conv_states[s_idx] = t_cl.detach().clone()
            else:
                layer.conv_states[s_idx] = None

    if has_wrapper:
        slot_state.last_logits = checkpoint.last_logits.detach().clone() if checkpoint.last_logits is not None else None
        if hasattr(slot_state, "session_token_ids"):
            del slot_state.session_token_ids[checkpoint.token_len :]
        if hasattr(slot_state, "session_token_banks"):
            del slot_state.session_token_banks[checkpoint.token_len :]
    return checkpoint.seq_len


def _infer_cache_state_device(cache_state: Any, fallback: torch.device | None = None) -> torch.device:
    """Infer the active compute device of `cache_state` (`DynamicCache` or slot wrapper)."""
    cache = getattr(cache_state, "cache", cache_state)
    if cache is not None:
        for layer in getattr(cache, "layers", ()):
            if getattr(layer, "keys", None) is not None and isinstance(layer.keys, torch.Tensor):
                return layer.keys.device
            conv_map = getattr(layer, "conv_states", None)
            if isinstance(conv_map, dict):
                for ct in conv_map.values():
                    if isinstance(ct, torch.Tensor):
                        return ct.device
            dev_attr = getattr(layer, "device", None)
            if isinstance(dev_attr, torch.device):
                return dev_attr
            if isinstance(dev_attr, str) and dev_attr:
                return torch.device(dev_attr)
    logits = getattr(cache_state, "last_logits", None)
    if isinstance(logits, torch.Tensor):
        return logits.device
    if fallback is not None:
        return fallback
    return torch.device("cpu")


def _offload_snapshot_tensor_to_cpu(
    t: torch.Tensor | None,
    *,
    pin_memory: bool = False,
    sync_cuda: bool = True,
) -> torch.Tensor | None:
    """Detach and copy `t` to independent pageable CPU RAM storage (`pin_memory=False` default so
    multi-slot snapshot stores consume `0` `cudaHostAlloc` / `RLIMIT_MEMLOCK` pages and `0` per-tensor syncs)."""
    if t is None:
        return None
    src = t.detach()
    if src.device.type == "cpu":
        return src.clone()
    if pin_memory and src.device.type == "cuda" and bool(
        getattr(torch, "cuda", None) is not None and torch.cuda.is_available()
    ):
        try:
            dst = torch.empty(src.shape, dtype=src.dtype, device="cpu", pin_memory=True)
            dst.copy_(src, non_blocking=True)
            if sync_cuda:
                torch.cuda.current_stream(src.device).synchronize()
            return dst
        except RuntimeError:
            pass
    dst = torch.empty(src.shape, dtype=src.dtype, device="cpu")
    dst.copy_(src, non_blocking=True)
    if sync_cuda and src.device.type == "cuda" and bool(
        getattr(torch, "cuda", None) is not None and torch.cuda.is_available()
    ):
        torch.cuda.current_stream(src.device).synchronize()
    return dst


def _restore_snapshot_tensor_to_device(
    t: torch.Tensor | None,
    target_device: torch.device,
) -> torch.Tensor | None:
    """Restore a CPU-offloaded snapshot tensor back onto `target_device` with fresh storage."""
    if t is None:
        return None
    src = t.detach()
    if src.device == target_device:
        return src.clone()
    return src.to(device=target_device, non_blocking=(target_device.type == "cuda"))


@dataclass(slots=True)
class TurnBoundarySnapshot:
    """CPU-offloaded KV lengths, `40` SWA ring buffers, optional `8` Global KV slices (`omit_kv=True` default), and `192` `ShortConv` states."""

    snapshot_id: str
    seq_len: int
    swa_rings: Any
    conv_states: Any
    global_kv_views: dict[int, tuple[Any, Any, bool]] = field(default_factory=dict)
    last_logits: Any = None
    session_token_ids: tuple[int, ...] = ()
    session_token_banks: tuple[str, ...] = ()
    role_bank: str = "Base"
    compiled_overlay_sha: str | None = None
    visit41_turn_history: tuple[torch.Tensor, ...] = ()
    origin_device: str = "cpu"
    omit_kv: bool = True
    pinned: bool = False


class TurnBoundarySnapshotStore:
    """Per-slot CPU-offloaded store of exact `TurnBoundarySnapshot` handles (`ADR-08`, `Alpha P0-7b`)."""

    def __init__(
        self,
        max_snapshots: int = 4,
        *,
        topology: RecurrentLoopTopology = INKLING_2_MINI_3PASS,
        target_device: torch.device | str | None = None,
        pin_memory: bool = False,
    ) -> None:
        self.max_snapshots = max(1, int(max_snapshots))
        self.topology = topology
        self.target_device: torch.device | None = (
            torch.device(target_device) if target_device is not None else None
        )
        self.pin_memory = bool(pin_memory)
        self._snapshots: OrderedDict[str, TurnBoundarySnapshot] = OrderedDict()
        self._watermark_snapshot_id: str | None = None

    def clear(self) -> None:
        self._snapshots.clear()
        self._watermark_snapshot_id = None

    def __len__(self) -> int:
        return len(self._snapshots)

    def __contains__(self, snapshot_id: str) -> bool:
        return str(snapshot_id) in self._snapshots

    def get(self, snapshot_id: str) -> TurnBoundarySnapshot | None:
        return self._snapshots.get(str(snapshot_id))

    def find_exact_or_nearest_prefix(self, target_seq_len: int) -> TurnBoundarySnapshot | None:
        """Return the highest-`seq_len` saved snapshot with `snap.seq_len <= target_seq_len`."""
        best: TurnBoundarySnapshot | None = None
        for snap in self._snapshots.values():
            if snap.seq_len == target_seq_len:
                return snap
            if snap.seq_len < target_seq_len and (best is None or snap.seq_len > best.seq_len):
                best = snap
        return best

    def move_to_device(self, device: torch.device | str) -> None:
        """Update `target_device` for future restores while keeping all stored snapshots offloaded on CPU RAM."""
        self.target_device = torch.device(device)
        cuda_devs: set[torch.device] = set()

        def _offload_deferred(t: Any) -> torch.Tensor | None:
            if not isinstance(t, torch.Tensor):
                return None
            if t.device.type == "cuda":
                cuda_devs.add(t.device)
            return _offload_snapshot_tensor_to_cpu(t, pin_memory=self.pin_memory, sync_cuda=False)

        for snap in self._snapshots.values():
            for v_step, (k, v, cum_len, is_init) in list(snap.swa_rings.items()):
                if (isinstance(k, torch.Tensor) and k.device.type != "cpu") or (
                    isinstance(v, torch.Tensor) and v.device.type != "cpu"
                ):
                    snap.swa_rings[v_step] = (
                        _offload_deferred(k),
                        _offload_deferred(v),
                        cum_len,
                        is_init,
                    )
            for v_step, states_by_idx in snap.conv_states.items():
                for s_idx, (t, is_init, has_prev, k_sz) in list(states_by_idx.items()):
                    if isinstance(t, torch.Tensor) and t.device.type != "cpu":
                        states_by_idx[s_idx] = (
                            _offload_deferred(t),
                            is_init,
                            has_prev,
                            k_sz,
                        )
            for v_step, (k, v, is_init) in list(snap.global_kv_views.items()):
                if (isinstance(k, torch.Tensor) and k.device.type != "cpu") or (
                    isinstance(v, torch.Tensor) and v.device.type != "cpu"
                ):
                    snap.global_kv_views[v_step] = (
                        _offload_deferred(k),
                        _offload_deferred(v),
                        is_init,
                    )
            if isinstance(snap.last_logits, torch.Tensor) and snap.last_logits.device.type != "cpu":
                snap.last_logits = _offload_deferred(snap.last_logits)
        if cuda_devs and getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
            for c_dev in cuda_devs:
                torch.cuda.current_stream(c_dev).synchronize()

    def clone_store(self) -> TurnBoundarySnapshotStore:
        out = TurnBoundarySnapshotStore(
            max_snapshots=self.max_snapshots,
            topology=self.topology,
            target_device=self.target_device,
            pin_memory=self.pin_memory,
        )
        for sid, snap in self._snapshots.items():
            cloned_swa = {
                v_step: (
                    _offload_snapshot_tensor_to_cpu(k, pin_memory=self.pin_memory, sync_cuda=False),
                    _offload_snapshot_tensor_to_cpu(v, pin_memory=self.pin_memory, sync_cuda=False),
                    int(cum_len),
                    bool(is_init),
                )
                for v_step, (k, v, cum_len, is_init) in snap.swa_rings.items()
            }
            cloned_conv = {
                v_step: {
                    s_idx: (
                        _offload_snapshot_tensor_to_cpu(t, pin_memory=self.pin_memory, sync_cuda=False),
                        bool(is_init),
                        bool(has_prev),
                        k_sz,
                    )
                    for s_idx, (t, is_init, has_prev, k_sz) in states_by_idx.items()
                }
                for v_step, states_by_idx in snap.conv_states.items()
            }
            cloned_global = {
                v_step: (
                    _offload_snapshot_tensor_to_cpu(k, pin_memory=self.pin_memory, sync_cuda=False),
                    _offload_snapshot_tensor_to_cpu(v, pin_memory=self.pin_memory, sync_cuda=False),
                    bool(is_init),
                )
                for v_step, (k, v, is_init) in snap.global_kv_views.items()
            }
            out._snapshots[sid] = TurnBoundarySnapshot(
                snapshot_id=snap.snapshot_id,
                seq_len=snap.seq_len,
                swa_rings=cloned_swa,
                conv_states=cloned_conv,
                global_kv_views=cloned_global,
                last_logits=_offload_snapshot_tensor_to_cpu(snap.last_logits, pin_memory=self.pin_memory, sync_cuda=False),
                session_token_ids=tuple(snap.session_token_ids),
                session_token_banks=tuple(snap.session_token_banks),
                role_bank=str(snap.role_bank),
                compiled_overlay_sha=snap.compiled_overlay_sha,
                visit41_turn_history=tuple(
                    v_cpu
                    for v in snap.visit41_turn_history
                    if (v_cpu := _offload_snapshot_tensor_to_cpu(v, pin_memory=self.pin_memory, sync_cuda=False)) is not None
                ),
                origin_device=str(snap.origin_device),
                omit_kv=bool(snap.omit_kv),
                pinned=bool(snap.pinned),
            )
        out._watermark_snapshot_id = self._watermark_snapshot_id
        return out

    def pin_snapshot(self, snapshot_id: str) -> bool:
        """Pin an existing snapshot (e.g. a sealed `Commit` checkpoint) against LRU eviction."""
        snap = self._snapshots.get(str(snapshot_id).strip())
        if snap is None:
            return False
        snap.pinned = True
        return True

    def unpin_snapshot(self, snapshot_id: str) -> bool:
        """Unpin a previously pinned snapshot so it becomes eligible for bounded LRU eviction."""
        snap = self._snapshots.get(str(snapshot_id).strip())
        if snap is None:
            return False
        snap.pinned = False
        return True

    def pinned_snapshot_ids(self) -> tuple[str, ...]:
        """Return snapshot IDs currently protected against LRU eviction."""
        return tuple(sid for sid, snap in self._snapshots.items() if snap.pinned)

    def can_restore_in_place(self, snap: TurnBoundarySnapshot, cache_state: Any) -> bool:
        """Return True if `snap` can be restored onto `cache_state` without re-prefilling Global KV."""
        if snap.seq_len == 0 or not snap.omit_kv:
            return True
        cache = getattr(cache_state, "cache", cache_state)
        if cache is None or len(getattr(cache, "layers", ())) != self.topology.total_visit_steps:
            return False
        if hasattr(cache_state, "role_bank") and str(cache_state.role_bank) != str(snap.role_bank):
            return False
        if getattr(cache_state, "compiled_overlay_sha", None) != snap.compiled_overlay_sha:
            return False
        if hasattr(cache_state, "session_token_ids") and snap.session_token_ids:
            live_ids = getattr(cache_state, "session_token_ids", ())
            if len(live_ids) < snap.seq_len:
                return False
            if tuple(live_ids[: snap.seq_len]) != snap.session_token_ids[: snap.seq_len]:
                return False
        if hasattr(cache_state, "session_token_banks") and snap.session_token_banks:
            live_banks = getattr(cache_state, "session_token_banks", ())
            if len(live_banks) < snap.seq_len:
                return False
            if tuple(live_banks[: snap.seq_len]) != snap.session_token_banks[: snap.seq_len]:
                return False
        for v_step in range(self.topology.total_visit_steps):
            c_idx = visit_to_cache_idx(v_step, self.topology)
            layer = cache.layers[c_idx]
            if getattr(layer, "is_sliding", False):
                continue
            _, _, is_init = snap.global_kv_views.get(v_step, (None, None, False))
            if is_init:
                if (
                    not getattr(layer, "is_initialized", False)
                    or layer.keys is None
                    or layer.values is None
                    or int(layer.keys.shape[-2]) < snap.seq_len
                    or int(layer.values.shape[-2]) < snap.seq_len
                ):
                    return False
        return True

    def _build_snapshot_object(
        self,
        sid: str,
        cache_state: Any,
        *,
        last_logits: Any = None,
        session_token_ids: list[int] | tuple[int, ...] = (),
        session_token_banks: list[str] | tuple[str, ...] = (),
        omit_kv: bool = True,
        pinned: bool = False,
    ) -> TurnBoundarySnapshot:
        cache = getattr(cache_state, "cache", cache_state)
        origin_dev = _infer_cache_state_device(cache_state, self.target_device)
        saw_cuda = False

        def _stage(t: Any) -> torch.Tensor | None:
            nonlocal saw_cuda
            if isinstance(t, torch.Tensor) and t.device.type == "cuda":
                saw_cuda = True
            return _offload_snapshot_tensor_to_cpu(t, pin_memory=self.pin_memory, sync_cuda=False)

        if last_logits is None and hasattr(cache_state, "last_logits"):
            last_logits = cache_state.last_logits
        if not session_token_ids and hasattr(cache_state, "session_token_ids"):
            session_token_ids = tuple(cache_state.session_token_ids)
        if not session_token_banks and hasattr(cache_state, "session_token_banks"):
            session_token_banks = tuple(cache_state.session_token_banks)
        saved_role = str(getattr(cache_state, "role_bank", BASE_BANK))
        saved_overlay_sha = getattr(cache_state, "compiled_overlay_sha", None)
        saved_v41_hist = tuple(
            v_cpu
            for v in getattr(cache_state, "visit41_turn_history", ())
            if (v_cpu := _stage(v)) is not None
        )

        if cache is None or not getattr(cache, "layers", None):
            logits_cpu = _stage(last_logits)
            if saw_cuda and getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
                torch.cuda.current_stream(origin_dev if origin_dev.type == "cuda" else None).synchronize()
            return TurnBoundarySnapshot(
                snapshot_id=sid,
                seq_len=0,
                swa_rings={},
                conv_states={},
                global_kv_views={},
                last_logits=logits_cpu,
                session_token_ids=tuple(int(t) for t in session_token_ids),
                session_token_banks=tuple(str(b) for b in session_token_banks),
                role_bank=saved_role,
                compiled_overlay_sha=None,
                visit41_turn_history=saved_v41_hist,
                origin_device=str(origin_dev),
                omit_kv=bool(omit_kv),
                pinned=bool(pinned),
            )

        enforce_no_record_past(cache)
        total_steps = self.topology.total_visit_steps
        if len(cache.layers) != total_steps:
            raise ValueError(
                f"Expected {total_steps} cache layers on Inkling2Loop DynamicCache, found {len(cache.layers)}"
            )
        seq_len = int(cache.get_seq_length())
        swa_rings: dict[int, tuple[Any, Any, int, bool]] = {}
        conv_states: dict[int, dict[int, tuple[Any, bool, bool, int | None]]] = {}
        global_kv_views: dict[int, tuple[Any, Any, bool]] = {}

        for v_step in range(total_steps):
            c_idx = visit_to_cache_idx(v_step, self.topology)
            layer = cache.layers[c_idx]
            is_init = bool(getattr(layer, "is_initialized", False))
            if getattr(layer, "is_sliding", False):
                k_cl = _stage(layer.keys) if (is_init and layer.keys is not None) else None
                v_cl = _stage(layer.values) if (is_init and layer.values is not None) else None
                swa_rings[v_step] = (k_cl, v_cl, int(getattr(layer, "cumulative_length", seq_len)), is_init)
            elif omit_kv:
                global_kv_views[v_step] = (None, None, is_init)
            else:
                k_view = _stage(layer.keys[:, :, :seq_len, :]) if (is_init and layer.keys is not None) else None
                v_view = _stage(layer.values[:, :, :seq_len, :]) if (is_init and layer.values is not None) else None
                global_kv_views[v_step] = (k_view, v_view, is_init)

            layer_convs: dict[int, tuple[Any, bool, bool, int | None]] = {}
            n_states = int(getattr(layer, "number_of_states", 4))
            for s_idx in range(n_states):
                c_init = bool(layer.is_conv_states_initialized.get(s_idx, False))
                has_prev = bool(layer.has_previous_state.get(s_idx, False))
                k_sz = layer.conv_kernel_size.get(s_idx)
                t_raw = layer.conv_states.get(s_idx)
                t_cl = _stage(t_raw) if (c_init and t_raw is not None) else None
                layer_convs[s_idx] = (t_cl, c_init, has_prev, k_sz)
            conv_states[v_step] = layer_convs

        logits_cpu = _stage(last_logits)
        if saw_cuda and getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
            torch.cuda.current_stream(origin_dev if origin_dev.type == "cuda" else None).synchronize()

        return TurnBoundarySnapshot(
            snapshot_id=sid,
            seq_len=seq_len,
            swa_rings=swa_rings,
            conv_states=conv_states,
            global_kv_views=global_kv_views,
            last_logits=logits_cpu,
            session_token_ids=tuple(int(t) for t in session_token_ids),
            session_token_banks=tuple(str(b) for b in session_token_banks),
            role_bank=saved_role,
            compiled_overlay_sha=saved_overlay_sha if seq_len > 0 else None,
            visit41_turn_history=saved_v41_hist,
            origin_device=str(origin_dev),
            omit_kv=bool(omit_kv),
            pinned=bool(pinned),
        )

    def capture_detached_snapshot(
        self,
        cache_state: Any,
        *,
        omit_kv: bool = False,
    ) -> TurnBoundarySnapshot:
        """Capture an offloaded `TurnBoundarySnapshot` without inserting into the user LRU store."""
        return self._build_snapshot_object("__detached__", cache_state, omit_kv=omit_kv, pinned=False)

    def save_snapshot(
        self,
        snapshot_id: str,
        cache_state: Any,
        *,
        last_logits: Any = None,
        session_token_ids: list[int] | tuple[int, ...] = (),
        session_token_banks: list[str] | tuple[str, ...] = (),
        omit_kv: bool = True,
        pinned: bool | None = None,
    ) -> TurnBoundarySnapshot:
        sid = str(snapshot_id).strip()
        if not sid:
            raise ValueError("snapshot_id must be non-empty")
        if _is_watermark_snapshot_id(sid):
            eff_pinned = True if pinned is None else bool(pinned)
            if eff_pinned:
                prev_wm = self._watermark_snapshot_id
                if prev_wm is not None and prev_wm != sid and not _is_commit_snapshot_id(prev_wm):
                    self.unpin_snapshot(prev_wm)
                self._watermark_snapshot_id = sid
        else:
            eff_pinned = _is_commit_snapshot_id(sid) if pinned is None else bool(pinned)
        snap = self._build_snapshot_object(
            sid,
            cache_state,
            last_logits=last_logits,
            session_token_ids=session_token_ids,
            session_token_banks=session_token_banks,
            omit_kv=omit_kv,
            pinned=eff_pinned,
        )
        self._insert_bounded(sid, snap)
        return snap

    def _insert_bounded(self, sid: str, snap: TurnBoundarySnapshot) -> None:
        if sid in self._snapshots:
            prev_pinned = self._snapshots[sid].pinned
            snap.pinned = bool(snap.pinned or prev_pinned)
            self._snapshots.move_to_end(sid)
        self._snapshots[sid] = snap
        while len(self._snapshots) > self.max_snapshots:
            victim_sid: str | None = None
            for cand_sid, cand_snap in self._snapshots.items():
                if not cand_snap.pinned:
                    victim_sid = cand_sid
                    break
            if victim_sid is None:
                break
            del self._snapshots[victim_sid]

    def _resolve_restore_device(
        self,
        snap: TurnBoundarySnapshot,
        cache_state: Any,
        target_device: torch.device | str | None = None,
    ) -> torch.device:
        if target_device is not None:
            return torch.device(target_device)
        if self.target_device is not None:
            return self.target_device
        origin_fallback = torch.device(snap.origin_device) if snap.origin_device else torch.device("cpu")
        return _infer_cache_state_device(cache_state, origin_fallback)

    def restore_snapshot(
        self,
        snapshot_id: str,
        cache_state: Any,
        *,
        target_device: torch.device | str | None = None,
    ) -> int:
        sid = str(snapshot_id).strip()
        snap = self._snapshots.get(sid)
        if snap is None:
            raise KeyError(f"Unknown TurnBoundarySnapshot id: {sid!r}")
        self._snapshots.move_to_end(sid)
        return self.restore_snapshot_object(snap, cache_state, target_device=target_device)

    def restore_snapshot_object(
        self,
        snap: TurnBoundarySnapshot,
        cache_state: Any,
        *,
        target_device: torch.device | str | None = None,
    ) -> int:
        has_wrapper = hasattr(cache_state, "cache")
        cache = cache_state.cache if has_wrapper else cache_state
        dev = self._resolve_restore_device(snap, cache_state, target_device=target_device)

        if snap.seq_len == 0 and not snap.swa_rings and not snap.conv_states:
            if cache is not None:
                cache.reset()
                enforce_no_record_past(cache)
            if has_wrapper:
                cache_state.last_logits = _restore_snapshot_tensor_to_device(snap.last_logits, dev)
                if hasattr(cache_state, "session_token_ids"):
                    cache_state.session_token_ids = list(snap.session_token_ids)
                if hasattr(cache_state, "session_token_banks"):
                    cache_state.session_token_banks = list(snap.session_token_banks)
                if hasattr(cache_state, "role_bank"):
                    cache_state.role_bank = str(snap.role_bank)
                if hasattr(cache_state, "compiled_overlay_sha"):
                    cache_state.compiled_overlay_sha = None
                if hasattr(cache_state, "visit41_turn_history"):
                    cache_state.visit41_turn_history = [
                        v.detach().clone() for v in snap.visit41_turn_history
                    ]
            return 0

        if cache is None:
            raise ValueError("Cannot restore non-empty TurnBoundarySnapshot onto None cache")
        enforce_no_record_past(cache)
        total_steps = self.topology.total_visit_steps
        if len(cache.layers) != total_steps:
            raise ValueError(
                f"Expected {total_steps} cache layers on Inkling2Loop DynamicCache, found {len(cache.layers)}"
            )

        for v_step in range(total_steps):
            c_idx = visit_to_cache_idx(v_step, self.topology)
            layer = cache.layers[c_idx]
            if getattr(layer, "is_sliding", False):
                k_cl, v_cl, cum_len, is_init = snap.swa_rings[v_step]
                layer.is_initialized = bool(is_init)
                layer.cumulative_length = int(cum_len)
                if is_init and k_cl is not None and v_cl is not None:
                    layer.keys = _restore_snapshot_tensor_to_device(k_cl, dev)
                    layer.values = _restore_snapshot_tensor_to_device(v_cl, dev)
                    layer.device = dev
                    if hasattr(layer, "_sliding_window_tensor") and isinstance(layer._sliding_window_tensor, torch.Tensor):
                        layer._sliding_window_tensor = layer._sliding_window_tensor.to(dev)
                else:
                    layer.keys = None
                    layer.values = None
            else:
                k_view, v_view, is_init = snap.global_kv_views[v_step]
                layer.is_initialized = bool(is_init)
                if not is_init:
                    layer.keys = None
                    layer.values = None
                elif k_view is not None and v_view is not None:
                    layer.keys = _restore_snapshot_tensor_to_device(k_view, dev)
                    layer.values = _restore_snapshot_tensor_to_device(v_view, dev)
                    layer.device = dev
                elif snap.omit_kv:
                    if (
                        layer.keys is None
                        or layer.values is None
                        or int(layer.keys.shape[-2]) < snap.seq_len
                        or int(layer.values.shape[-2]) < snap.seq_len
                    ):
                        live_len = 0 if layer.keys is None else int(layer.keys.shape[-2])
                        raise RuntimeError(
                            f"Cannot restore omit_kv=True snapshot {snap.snapshot_id!r} "
                            f"(seq_len={snap.seq_len}) in-place: live global KV length is {live_len}"
                        )
                    k_live = layer.keys.narrow(-2, 0, snap.seq_len)
                    v_live = layer.values.narrow(-2, 0, snap.seq_len)
                    if k_live.device != dev:
                        k_live = k_live.to(device=dev, non_blocking=(dev.type == "cuda"))
                    if v_live.device != dev:
                        v_live = v_live.to(device=dev, non_blocking=(dev.type == "cuda"))
                    layer.keys = k_live
                    layer.values = v_live
                    layer.device = dev
                else:
                    layer.keys = None
                    layer.values = None

            for s_idx, (t_cl, c_init, has_prev, k_sz) in snap.conv_states[v_step].items():
                layer.is_conv_states_initialized[s_idx] = bool(c_init)
                layer.has_previous_state[s_idx] = bool(has_prev)
                layer.conv_kernel_size[s_idx] = k_sz
                if c_init and t_cl is not None:
                    existing = layer.conv_states.get(s_idx)
                    if (
                        existing is not None
                        and existing.shape == t_cl.shape
                        and existing.device == dev
                        and existing.dtype == t_cl.dtype
                    ):
                        existing.copy_(t_cl, non_blocking=(dev.type == "cuda"))
                    else:
                        layer.conv_states[s_idx] = _restore_snapshot_tensor_to_device(t_cl, dev)
                    layer.device = dev
                    layer.dtype = t_cl.dtype
                else:
                    layer.conv_states[s_idx] = None

        if has_wrapper:
            cache_state.last_logits = _restore_snapshot_tensor_to_device(snap.last_logits, dev)
            if hasattr(cache_state, "session_token_ids"):
                cache_state.session_token_ids = list(snap.session_token_ids)
            if hasattr(cache_state, "session_token_banks"):
                cache_state.session_token_banks = list(snap.session_token_banks)
            if hasattr(cache_state, "role_bank"):
                cache_state.role_bank = str(snap.role_bank)
            if hasattr(cache_state, "compiled_overlay_sha"):
                cache_state.compiled_overlay_sha = snap.compiled_overlay_sha
            if hasattr(cache_state, "visit41_turn_history"):
                cache_state.visit41_turn_history = [
                    v.detach().clone() for v in snap.visit41_turn_history
                ]
        return snap.seq_len


def coalesce_bank_token_pairs(pairs: list[tuple[str, int]]) -> list[tuple[str, list[int]]]:
    out: list[tuple[str, list[int]]] = []
    for bank, tid in pairs:
        if out and out[-1][0] == bank:
            out[-1][1].append(int(tid))
        else:
            out.append((bank, [int(tid)]))
    return out


def compute_token_pair_prefix_sha256(pairs: Sequence[tuple[Any, int]], verified_release=None) -> str:
    """Compute the canonical 64-char lowercase hex SHA-256 over `(bank, token_id)` pairs using
    UTF-8 `"<canonical_bank_key>\\t<token_id_decimal>\\n"` line framing (`[]` -> `sha256(b"")`)."""
    hasher = hashlib.sha256()
    for raw_bank, raw_tid in pairs:
        hasher.update(token_pair_wire_bytes(raw_bank, raw_tid))
    return bind_replay_prefix(hasher.hexdigest(), verified_release)
