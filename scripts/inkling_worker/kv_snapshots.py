"""Exact `TurnBoundarySnapshotStore` (`record_past = False`, `visit_to_cache_idx` mapping, `ADR-08`)."""
from __future__ import annotations

from collections import OrderedDict
import copy
from dataclasses import dataclass, field
from typing import Any

from worker_common.banks import (
    INKLING_2_MINI_3PASS,
    RecurrentLoopTopology,
    visit_to_cache_idx,
)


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


@dataclass(slots=True)
class TurnBoundarySnapshot:
    """Saved KV lengths, `40` SWA ring buffers, and `192` bounded `ShortConv` states (`~5.1 MB`)."""

    snapshot_id: str
    seq_len: int
    swa_rings: Any
    conv_states: Any
    global_kv_views: dict[int, tuple[Any, Any, bool]] = field(default_factory=dict)
    last_logits: Any = None
    session_token_ids: tuple[int, ...] = ()


class TurnBoundarySnapshotStore:
    """Per-slot store of exact `TurnBoundarySnapshot` handles (`0` approximate splice math, `ADR-08`)."""

    def __init__(
        self,
        max_snapshots: int = 32,
        *,
        topology: RecurrentLoopTopology = INKLING_2_MINI_3PASS,
    ) -> None:
        self.max_snapshots = max(1, int(max_snapshots))
        self.topology = topology
        self._snapshots: OrderedDict[str, TurnBoundarySnapshot] = OrderedDict()

    def clear(self) -> None:
        self._snapshots.clear()

    def __contains__(self, snapshot_id: str) -> bool:
        return str(snapshot_id) in self._snapshots

    def get(self, snapshot_id: str) -> TurnBoundarySnapshot | None:
        return self._snapshots.get(str(snapshot_id))

    def clone_store(self) -> TurnBoundarySnapshotStore:
        out = TurnBoundarySnapshotStore(max_snapshots=self.max_snapshots, topology=self.topology)
        for sid, snap in self._snapshots.items():
            cloned_swa = {
                v_step: (
                    k.detach().clone() if k is not None else None,
                    v.detach().clone() if v is not None else None,
                    int(cum_len),
                    bool(is_init),
                )
                for v_step, (k, v, cum_len, is_init) in snap.swa_rings.items()
            }
            cloned_conv = {
                v_step: {
                    s_idx: (
                        t.detach().clone() if t is not None else None,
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
                    k.detach().clone() if k is not None else None,
                    v.detach().clone() if v is not None else None,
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
                last_logits=snap.last_logits.detach().clone() if snap.last_logits is not None else None,
                session_token_ids=tuple(snap.session_token_ids),
            )
        return out

    def save_snapshot(
        self,
        snapshot_id: str,
        cache_state: Any,
        *,
        last_logits: Any = None,
        session_token_ids: list[int] | tuple[int, ...] = (),
    ) -> TurnBoundarySnapshot:
        sid = str(snapshot_id).strip()
        if not sid:
            raise ValueError("snapshot_id must be non-empty")
        cache = getattr(cache_state, "cache", cache_state)
        if last_logits is None and hasattr(cache_state, "last_logits"):
            last_logits = cache_state.last_logits
        if not session_token_ids and hasattr(cache_state, "session_token_ids"):
            session_token_ids = tuple(cache_state.session_token_ids)

        if cache is None or not getattr(cache, "layers", None):
            snap = TurnBoundarySnapshot(
                snapshot_id=sid,
                seq_len=0,
                swa_rings={},
                conv_states={},
                global_kv_views={},
                last_logits=last_logits.detach().clone() if last_logits is not None else None,
                session_token_ids=tuple(int(t) for t in session_token_ids),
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
                k_cl = layer.keys.detach().clone() if (is_init and layer.keys is not None) else None
                v_cl = layer.values.detach().clone() if (is_init and layer.values is not None) else None
                swa_rings[v_step] = (k_cl, v_cl, int(getattr(layer, "cumulative_length", seq_len)), is_init)
            else:
                # DynamicLayer.update uses out-of-place `torch.cat`, so slicing `[:seq_len]` holds an
                # immutable prefix view without extra VRAM allocation while keeping restore exact.
                k_view = layer.keys[:, :, :seq_len, :] if (is_init and layer.keys is not None) else None
                v_view = layer.values[:, :, :seq_len, :] if (is_init and layer.values is not None) else None
                global_kv_views[v_step] = (k_view, v_view, is_init)

            layer_convs: dict[int, tuple[Any, bool, bool, int | None]] = {}
            n_states = int(getattr(layer, "number_of_states", 4))
            for s_idx in range(n_states):
                c_init = bool(layer.is_conv_states_initialized.get(s_idx, False))
                has_prev = bool(layer.has_previous_state.get(s_idx, False))
                k_sz = layer.conv_kernel_size.get(s_idx)
                t_raw = layer.conv_states.get(s_idx)
                t_cl = t_raw.detach().clone() if (c_init and t_raw is not None) else None
                layer_convs[s_idx] = (t_cl, c_init, has_prev, k_sz)
            conv_states[v_step] = layer_convs

        snap = TurnBoundarySnapshot(
            snapshot_id=sid,
            seq_len=seq_len,
            swa_rings=swa_rings,
            conv_states=conv_states,
            global_kv_views=global_kv_views,
            last_logits=last_logits.detach().clone() if last_logits is not None else None,
            session_token_ids=tuple(int(t) for t in session_token_ids),
        )
        self._insert_bounded(sid, snap)
        return snap

    def _insert_bounded(self, sid: str, snap: TurnBoundarySnapshot) -> None:
        if sid in self._snapshots:
            self._snapshots.move_to_end(sid)
        self._snapshots[sid] = snap
        while len(self._snapshots) > self.max_snapshots:
            self._snapshots.popitem(last=False)

    def restore_snapshot(self, snapshot_id: str, cache_state: Any) -> int:
        sid = str(snapshot_id).strip()
        snap = self._snapshots.get(sid)
        if snap is None:
            raise KeyError(f"Unknown TurnBoundarySnapshot id: {sid!r}")
        self._snapshots.move_to_end(sid)

        has_wrapper = hasattr(cache_state, "cache")
        cache = cache_state.cache if has_wrapper else cache_state

        if snap.seq_len == 0 and not snap.swa_rings and not snap.conv_states:
            if cache is not None:
                cache.reset()
                enforce_no_record_past(cache)
            if has_wrapper:
                cache_state.last_logits = snap.last_logits.detach().clone() if snap.last_logits is not None else None
                if hasattr(cache_state, "session_token_ids"):
                    cache_state.session_token_ids = list(snap.session_token_ids)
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
                    layer.keys = k_cl.detach().clone()
                    layer.values = v_cl.detach().clone()
                    layer.device = layer.keys.device
                    if hasattr(layer, "_sliding_window_tensor"):
                        layer._sliding_window_tensor = layer._sliding_window_tensor.to(layer.device)
                else:
                    layer.keys = None
                    layer.values = None
            else:
                k_view, v_view, is_init = snap.global_kv_views[v_step]
                layer.is_initialized = bool(is_init)
                if is_init and k_view is not None and v_view is not None:
                    if (
                        layer.keys is not None
                        and layer.values is not None
                        and layer.keys.shape[-2] >= snap.seq_len
                        and layer.keys.data_ptr() == k_view.data_ptr()
                    ):
                        layer.keys = layer.keys[:, :, : snap.seq_len, :].clone()
                        layer.values = layer.values[:, :, : snap.seq_len, :].clone()
                    else:
                        layer.keys = k_view.detach().clone()
                        layer.values = v_view.detach().clone()
                    layer.device = layer.keys.device
                else:
                    layer.keys = None
                    layer.values = None

            for s_idx, (t_cl, c_init, has_prev, k_sz) in snap.conv_states[v_step].items():
                layer.is_conv_states_initialized[s_idx] = bool(c_init)
                layer.has_previous_state[s_idx] = bool(has_prev)
                layer.conv_kernel_size[s_idx] = k_sz
                if c_init and t_cl is not None:
                    existing = layer.conv_states.get(s_idx)
                    if existing is not None and existing.shape == t_cl.shape and existing.device == t_cl.device:
                        existing.copy_(t_cl)
                    else:
                        layer.conv_states[s_idx] = t_cl.detach().clone()
                    layer.device = t_cl.device
                    layer.dtype = t_cl.dtype
                else:
                    layer.conv_states[s_idx] = None

        if has_wrapper:
            cache_state.last_logits = snap.last_logits.detach().clone() if snap.last_logits is not None else None
            if hasattr(cache_state, "session_token_ids"):
                cache_state.session_token_ids = list(snap.session_token_ids)
        return snap.seq_len
