"""Exact `TurnBoundarySnapshotStore`, `< 0.01 ms` `crop_tip_exact`, CPU/GPU slot paging, and
zero-RoPE `4`-token `ShortConv`-collared KV splicer (`ADR-08`, `ADR-09`, `ADR-10`)."""
from __future__ import annotations

from collections import OrderedDict
import copy
from dataclasses import dataclass, field
from typing import Any

import torch

from worker_common.banks import (
    INKLING_2_MINI_3PASS,
    RecurrentLoopTopology,
    visit_to_cache_idx,
)

INKLING_COLLAR_TOKENS: int = 4


def create_inkling_loop_cache(text_config: Any) -> Any:
    """Instantiate a `48`-visit HF `DynamicCache` with all loop pass layers pre-expanded and `record_past = False`."""
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=text_config)
    n_layers = int(text_config.num_hidden_layers)
    loop_start = int(text_config.loop_layer_index_start)
    loop_end = int(text_config.loop_layer_index_end)
    loop_passes = int(text_config.loop_num_passes)
    if len(cache.layers) == n_layers and loop_passes > 1:
        loop_cache_layers = cache.layers[loop_start:loop_end]
        cache.layers += [copy.deepcopy(layer) for layer in loop_cache_layers * (loop_passes - 1)]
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
                actual_evicted = max(0, prev_ring_len + k_rem - max_ring)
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


def _offload_snapshot_tensor_to_cpu(t: torch.Tensor | None) -> torch.Tensor | None:
    """Detach and copy `t` to independent CPU RAM storage (pinned when CUDA is active; `0` GPU retention)."""
    if t is None:
        return None
    src = t.detach()
    if src.device.type == "cpu":
        return src.clone()
    use_pin = src.device.type == "cuda" and bool(
        getattr(torch, "cuda", None) is not None and torch.cuda.is_available()
    )
    if use_pin:
        try:
            dst = torch.empty(src.shape, dtype=src.dtype, device="cpu", pin_memory=True)
            dst.copy_(src, non_blocking=True)
            torch.cuda.current_stream(src.device).synchronize()
            return dst
        except RuntimeError:
            pass
    return src.to(device="cpu", non_blocking=True).clone()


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
    """CPU-offloaded KV lengths, `40` SWA ring buffers, `8` Global KV slices, and `192` `ShortConv` states."""

    snapshot_id: str
    seq_len: int
    swa_rings: Any
    conv_states: Any
    global_kv_views: dict[int, tuple[Any, Any, bool]] = field(default_factory=dict)
    last_logits: Any = None
    session_token_ids: tuple[int, ...] = ()
    session_token_banks: tuple[str, ...] = ()
    role_bank: str = "Base"
    visit41_turn_history: tuple[torch.Tensor, ...] = ()
    origin_device: str = "cpu"


class TurnBoundarySnapshotStore:
    """Per-slot CPU-offloaded store of exact `TurnBoundarySnapshot` handles (`ADR-08`, `Alpha P0-7b`)."""

    def __init__(
        self,
        max_snapshots: int = 12,
        *,
        topology: RecurrentLoopTopology = INKLING_2_MINI_3PASS,
        target_device: torch.device | str | None = None,
    ) -> None:
        self.max_snapshots = max(1, int(max_snapshots))
        self.topology = topology
        self.target_device: torch.device | None = (
            torch.device(target_device) if target_device is not None else None
        )
        self._snapshots: OrderedDict[str, TurnBoundarySnapshot] = OrderedDict()

    def clear(self) -> None:
        self._snapshots.clear()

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
        for snap in self._snapshots.values():
            for v_step, (k, v, cum_len, is_init) in list(snap.swa_rings.items()):
                if (isinstance(k, torch.Tensor) and k.device.type != "cpu") or (
                    isinstance(v, torch.Tensor) and v.device.type != "cpu"
                ):
                    snap.swa_rings[v_step] = (
                        _offload_snapshot_tensor_to_cpu(k),
                        _offload_snapshot_tensor_to_cpu(v),
                        cum_len,
                        is_init,
                    )
            for v_step, states_by_idx in snap.conv_states.items():
                for s_idx, (t, is_init, has_prev, k_sz) in list(states_by_idx.items()):
                    if isinstance(t, torch.Tensor) and t.device.type != "cpu":
                        states_by_idx[s_idx] = (
                            _offload_snapshot_tensor_to_cpu(t),
                            is_init,
                            has_prev,
                            k_sz,
                        )
            for v_step, (k, v, is_init) in list(snap.global_kv_views.items()):
                if (isinstance(k, torch.Tensor) and k.device.type != "cpu") or (
                    isinstance(v, torch.Tensor) and v.device.type != "cpu"
                ):
                    snap.global_kv_views[v_step] = (
                        _offload_snapshot_tensor_to_cpu(k),
                        _offload_snapshot_tensor_to_cpu(v),
                        is_init,
                    )
            if isinstance(snap.last_logits, torch.Tensor) and snap.last_logits.device.type != "cpu":
                snap.last_logits = _offload_snapshot_tensor_to_cpu(snap.last_logits)

    def clone_store(self) -> TurnBoundarySnapshotStore:
        out = TurnBoundarySnapshotStore(
            max_snapshots=self.max_snapshots,
            topology=self.topology,
            target_device=self.target_device,
        )
        for sid, snap in self._snapshots.items():
            cloned_swa = {
                v_step: (
                    _offload_snapshot_tensor_to_cpu(k),
                    _offload_snapshot_tensor_to_cpu(v),
                    int(cum_len),
                    bool(is_init),
                )
                for v_step, (k, v, cum_len, is_init) in snap.swa_rings.items()
            }
            cloned_conv = {
                v_step: {
                    s_idx: (
                        _offload_snapshot_tensor_to_cpu(t),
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
                    _offload_snapshot_tensor_to_cpu(k),
                    _offload_snapshot_tensor_to_cpu(v),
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
                last_logits=_offload_snapshot_tensor_to_cpu(snap.last_logits),
                session_token_ids=tuple(snap.session_token_ids),
                session_token_banks=tuple(snap.session_token_banks),
                role_bank=str(snap.role_bank),
                visit41_turn_history=tuple(
                    v_cpu
                    for v in snap.visit41_turn_history
                    if (v_cpu := _offload_snapshot_tensor_to_cpu(v)) is not None
                ),
                origin_device=str(snap.origin_device),
            )
        return out

    def save_snapshot(
        self,
        snapshot_id: str,
        cache_state: Any,
        *,
        last_logits: Any = None,
        session_token_ids: list[int] | tuple[int, ...] = (),
        session_token_banks: list[str] | tuple[str, ...] = (),
    ) -> TurnBoundarySnapshot:
        sid = str(snapshot_id).strip()
        if not sid:
            raise ValueError("snapshot_id must be non-empty")
        cache = getattr(cache_state, "cache", cache_state)
        origin_dev = _infer_cache_state_device(cache_state, self.target_device)
        if last_logits is None and hasattr(cache_state, "last_logits"):
            last_logits = cache_state.last_logits
        if not session_token_ids and hasattr(cache_state, "session_token_ids"):
            session_token_ids = tuple(cache_state.session_token_ids)
        if not session_token_banks and hasattr(cache_state, "session_token_banks"):
            session_token_banks = tuple(cache_state.session_token_banks)
        saved_role = str(getattr(cache_state, "role_bank", "Base"))
        saved_v41_hist = tuple(
            v_cpu
            for v in getattr(cache_state, "visit41_turn_history", ())
            if (v_cpu := _offload_snapshot_tensor_to_cpu(v)) is not None
        )

        if cache is None or not getattr(cache, "layers", None):
            snap = TurnBoundarySnapshot(
                snapshot_id=sid,
                seq_len=0,
                swa_rings={},
                conv_states={},
                global_kv_views={},
                last_logits=_offload_snapshot_tensor_to_cpu(last_logits),
                session_token_ids=tuple(int(t) for t in session_token_ids),
                session_token_banks=tuple(str(b) for b in session_token_banks),
                role_bank=saved_role,
                visit41_turn_history=saved_v41_hist,
                origin_device=str(origin_dev),
            )
            self._insert_bounded(sid, snap)
            return snap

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
                k_cl = _offload_snapshot_tensor_to_cpu(layer.keys) if (is_init and layer.keys is not None) else None
                v_cl = _offload_snapshot_tensor_to_cpu(layer.values) if (is_init and layer.values is not None) else None
                swa_rings[v_step] = (k_cl, v_cl, int(getattr(layer, "cumulative_length", seq_len)), is_init)
            else:
                k_view = (
                    _offload_snapshot_tensor_to_cpu(layer.keys[:, :, :seq_len, :])
                    if (is_init and layer.keys is not None)
                    else None
                )
                v_view = (
                    _offload_snapshot_tensor_to_cpu(layer.values[:, :, :seq_len, :])
                    if (is_init and layer.values is not None)
                    else None
                )
                global_kv_views[v_step] = (k_view, v_view, is_init)

            layer_convs: dict[int, tuple[Any, bool, bool, int | None]] = {}
            n_states = int(getattr(layer, "number_of_states", 4))
            for s_idx in range(n_states):
                c_init = bool(layer.is_conv_states_initialized.get(s_idx, False))
                has_prev = bool(layer.has_previous_state.get(s_idx, False))
                k_sz = layer.conv_kernel_size.get(s_idx)
                t_raw = layer.conv_states.get(s_idx)
                t_cl = _offload_snapshot_tensor_to_cpu(t_raw) if (c_init and t_raw is not None) else None
                layer_convs[s_idx] = (t_cl, c_init, has_prev, k_sz)
            conv_states[v_step] = layer_convs

        snap = TurnBoundarySnapshot(
            snapshot_id=sid,
            seq_len=seq_len,
            swa_rings=swa_rings,
            conv_states=conv_states,
            global_kv_views=global_kv_views,
            last_logits=_offload_snapshot_tensor_to_cpu(last_logits),
            session_token_ids=tuple(int(t) for t in session_token_ids),
            session_token_banks=tuple(str(b) for b in session_token_banks),
            role_bank=saved_role,
            visit41_turn_history=saved_v41_hist,
            origin_device=str(origin_dev),
        )
        self._insert_bounded(sid, snap)
        return snap

    def _insert_bounded(self, sid: str, snap: TurnBoundarySnapshot) -> None:
        if sid in self._snapshots:
            self._snapshots.move_to_end(sid)
        self._snapshots[sid] = snap
        while len(self._snapshots) > self.max_snapshots:
            self._snapshots.popitem(last=False)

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
                if is_init and k_view is not None and v_view is not None:
                    layer.keys = _restore_snapshot_tensor_to_device(k_view, dev)
                    layer.values = _restore_snapshot_tensor_to_device(v_view, dev)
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


def forward_swa_reused_tail_with_selective_global_refresh(
    engine: Any,
    slot: Any,
    tail_pairs: list[tuple[str, int]],
    old_swa_tail: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]],
) -> None:
    """Reuse zero-RoPE SWA `K/V` tensors beyond the `4`-token `ShortConv` collar across the `40` SWA visits
    while running `SelectiveGlobalRefresh` across the `8` Global hub visits (`v5, 11, 17, 23, 29, 35, 41, 47`)."""
    from transformers.masking_utils import (
        create_causal_mask,
        create_recurrent_attention_mask,
        create_sliding_window_causal_mask,
    )
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        ALL_ATTENTION_FUNCTIONS,
        eager_attention_forward,
        get_relative_distance,
    )

    if not tail_pairs:
        return
    tm = engine.text_model
    cfg = engine.text_config
    dtype = next(tm.parameters()).dtype
    loop_start = int(cfg.loop_layer_index_start)
    loop_end = int(cfg.loop_layer_index_end)

    runs = coalesce_bank_token_pairs(tail_pairs)
    offset = 0
    with torch.no_grad():
        for bank_key, chunk_ids in runs:
            s_len = len(chunk_ids)
            input_ids = torch.tensor([chunk_ids], dtype=torch.long, device=engine.device)
            past_seen = int(slot.cache.get_seq_length())
            pos_ids = (torch.arange(s_len, device=engine.device, dtype=torch.long) + past_seen).unsqueeze(0)
            hidden = tm.embed_tokens(input_ids)

            mk = {
                "config": cfg,
                "inputs_embeds": hidden,
                "attention_mask": None,
                "cache": slot.cache,
                "position_ids": pos_ids,
            }
            c_masks = {
                "full_attention": create_causal_mask(**mk),
                "sliding_attention": create_sliding_window_causal_mask(**mk),
                "linear_attention": create_recurrent_attention_mask(**mk),
            }
            r_dists = {
                "full_attention": get_relative_distance(hidden, slot.cache, is_sliding=False),
                "sliding_attention": get_relative_distance(hidden, slot.cache, is_sliding=True),
            }
            attn_fn = ALL_ATTENTION_FUNCTIONS.get_interface(
                getattr(cfg, "_attn_implementation", "eager"), eager_attention_forward
            )

            def _step_visit(
                v_step: int,
                layer_idx: int,
                h_in: torch.Tensor,
                b_states: torch.Tensor,
                messages: torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                lyr = tm.layers[layer_idx]
                c_idx = visit_to_cache_idx(v_step, engine.topology)
                c_offset = c_idx - layer_idx
                block_res = h_in
                mlp_msg = None

                if (
                    lyr.attention_type == "sliding_attention"
                    and v_step < (loop_start - 1)
                    and v_step in old_swa_tail
                ):
                    h_a = lyr.attention_input(b_states, h_in)[0] if lyr.attention_input is not None else h_in
                    if messages is not None:
                        qm, km, vm, mlp_msg = messages.unbind(-2)
                        del km, vm
                        q_in = lyr.input_layernorm(lyr.q_message_gate(h_a, qm)).to(dtype)
                    else:
                        q_in = lyr.input_layernorm(h_a).to(dtype)

                    old_k_all, old_v_all, old_c0, old_c1 = old_swa_tail[v_step]
                    k_seg = old_k_all[:, :, offset : offset + s_len, :].to(device=engine.device, dtype=dtype)
                    v_seg = old_v_all[:, :, offset : offset + s_len, :].to(device=engine.device, dtype=dtype)
                    c_layer = slot.cache.layers[c_idx]
                    full_k, full_v = slot.cache.update(k_seg, v_seg, c_idx)
                    if offset + s_len == int(old_k_all.shape[-2]):
                        for si, saved_ct in ((0, old_c0), (1, old_c1)):
                            if saved_ct is not None and c_layer.conv_states.get(si) is not None:
                                c_layer.conv_states[si].copy_(saved_ct.to(device=engine.device))

                    q_st = lyr.self_attn.q_proj(q_in, pos_ids)
                    pos_bias = lyr.self_attn.relative_position_bias(q_in, r_dists["sliding_attention"], pos_ids)
                    sinks = lyr.self_attn.sink_proj(q_in).transpose(1, 2).unsqueeze(-1)
                    ao, _ = attn_fn(
                        lyr.self_attn,
                        q_st,
                        full_k,
                        full_v,
                        c_masks["sliding_attention"],
                        dropout=0.0,
                        scaling=lyr.self_attn.scaling,
                        sliding_window=lyr.self_attn.sliding_window,
                        position_bias=pos_bias,
                        sinks=sinks,
                    )
                    attn_out = lyr.self_attn.o_proj(ao.reshape(1, s_len, -1).contiguous(), q_in)
                elif lyr.attention_type == "sliding_attention":
                    h_a = lyr.attention_input(b_states, h_in)[0] if lyr.attention_input is not None else h_in
                    if messages is None:
                        q_in = k_in = v_in = lyr.input_layernorm(h_a).to(dtype)
                    else:
                        qm, km, vm, mlp_msg = messages.unbind(-2)
                        q_in = lyr.input_layernorm(lyr.q_message_gate(h_a, qm)).to(dtype)
                        k_in = lyr.input_layernorm(lyr.k_message_gate(h_a, km)).to(dtype)
                        v_in = lyr.input_layernorm(lyr.v_message_gate(h_a, vm)).to(dtype)
                    attn_out, _ = lyr.self_attn(
                        hidden_states=q_in,
                        key_hidden_states=k_in,
                        value_hidden_states=v_in,
                        attention_mask=c_masks["sliding_attention"],
                        relative_distance=r_dists["sliding_attention"],
                        conv_mask=c_masks["linear_attention"],
                        cache=slot.cache,
                        cache_offset=c_offset,
                        position_ids=pos_ids,
                    )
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
                    attn_out, _ = lyr.self_attn(
                        hidden_states=q_in,
                        key_hidden_states=k_in,
                        value_hidden_states=v_in,
                        attention_mask=c_masks["full_attention"],
                        relative_distance=r_dists["full_attention"],
                        conv_mask=c_masks["linear_attention"],
                        cache=slot.cache,
                        cache_offset=c_offset,
                        position_ids=pos_ids,
                    )

                attn_conv = lyr.post_attention_convolution(
                    attn_out, cache=slot.cache, conv_mask=c_masks["linear_attention"], cache_offset=c_offset
                )
                res = h_m = attn_conv.float()
                if lyr.is_block_boundary:
                    b_next = torch.cat([b_states, block_res.unsqueeze(-2)], dim=-2)
                else:
                    b_next = b_states
                    res = h_m = block_res.float() + h_m

                h_m_pre = lyr.mlp_input(b_next, h_m)[0]
                if mlp_msg is not None:
                    h_m_pre = lyr.mlp_message_gate(h_m_pre, mlp_msg)
                z_pre = lyr.post_attention_layernorm(h_m_pre).to(dtype)
                mlp_out = lyr.mlp(z_pre)
                post_mlp = lyr.post_mlp_convolution(
                    mlp_out, cache=slot.cache, conv_mask=c_masks["linear_attention"], cache_offset=c_offset
                )
                post_mlp = engine.sidecar_bank.apply_visit_step(
                    bank_key, v_step, post_mlp, pre_mlp_input=z_pre
                )
                return (res + post_mlp).to(dtype), b_next

            b_st = hidden.new_zeros(1, s_len, 0, int(cfg.hidden_size))
            v_cursor = 0
            for l_i in range(loop_start):
                hidden, b_st = _step_visit(v_cursor, l_i, hidden, b_st)
                v_cursor += 1
            pre_h, pre_b = hidden, b_st
            n_pre_b = int(pre_b.shape[-2])
            for l_i in range(loop_start, loop_end):
                hidden, b_st = _step_visit(v_cursor, l_i, hidden, b_st)
                v_cursor += 1
            for _pass in range(1, int(cfg.loop_num_passes)):
                prev_b = b_st[..., n_pre_b + 1 :, :]
                prev_h = hidden
                hidden, b_st = pre_h, pre_b
                for loop_li, l_i in enumerate(range(loop_start, loop_end)):
                    msgs = tm.message_input(prev_b, prev_h, loop_li)
                    hidden, b_st = _step_visit(v_cursor, l_i, hidden, b_st, msgs)
                    v_cursor += 1
            for l_i in range(loop_end, int(cfg.num_hidden_layers)):
                hidden, b_st = _step_visit(v_cursor, l_i, hidden, b_st)
                v_cursor += 1

            final_last = tm.final_input(b_st[:, -1:, :, :], hidden[:, -1:, :])[0]
            normed_last = tm.norm(final_last).to(dtype)
            logits_last = engine.model.logit_softcap(engine.model.lm_head(normed_last).float())
            slot.last_logits = logits_last[0, -1, :].detach().float()
            slot.session_token_ids.extend(chunk_ids)
            slot.session_token_banks.extend([bank_key] * s_len)
            offset += s_len
