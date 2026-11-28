"""Shared prefix storage, lane materialization and reversible crop cursors."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
import torch

from .. import radix_siblings as _pkg
from .visits import _RadixVisits


@dataclass(slots=True)
class _GlobalHubSlot:
    prefix_k: torch.Tensor   # [1, H_kv, L_0, d_h] immutable read-only
    prefix_v: torch.Tensor   # [1, H_kv, L_0, d_h] immutable read-only
    delta_k: torch.Tensor    # [K, H_kv, max_delta, d_h]
    delta_v: torch.Tensor    # [K, H_kv, max_delta, d_h]


@dataclass(slots=True)
class _SwaSlot:
    ring_k: torch.Tensor     # [K, H_kv, prefix_ring_len + max_delta, d_h]
    ring_v: torch.Tensor     # [K, H_kv, prefix_ring_len + max_delta, d_h]
    prefix_ring_len: int


class SharedPrefixRadixBranchCache(_RadixVisits):
    """Fork-CoW `Split-LSE` shared-prefix KV + bounded SWA + `ShortConv` cache across `K` siblings (`ADR-10`).

    - `8` Global hub visits (`v5, 11, 17, 23, 29, 35, 41, 47`): retains read-only `[1, H_kv, L_0, d_h]`
      `prefix_k` / `prefix_v` (`1x` memory, `0` `K x` copies) and per-sibling `delta_k` / `delta_v`.
    - `40` SWA visits: retains bounded `[K, H_kv, min(L_0, W - 1) + max_delta_tokens, d_h]` buffers.
    - All `48` visits: maintains per-sibling `4`-tap `ShortConvolution` states plus a `max_crop_history`
      ring supporting zero-sync `crop_sibling_tip(k_idx, n_crop)`.
    """

    def __init__(
        self,
        text_config: Any,
        *,
        k_siblings: int,
        prefix_len: int,
        max_delta_tokens: int,
        device: torch.device | str,
        kv_dtype: torch.dtype,
        topology: _pkg.RecurrentLoopTopology | None = None,
        max_crop_history: int = 4,
        prefill_cache: Any = None,
        initial_delta_capacity: int | None = None,
    ) -> None:
        if k_siblings < 1:
            raise ValueError(f"k_siblings must be >= 1, got {k_siblings}")
        if prefix_len < 0:
            raise ValueError(f"prefix_len must be >= 0, got {prefix_len}")
        if max_delta_tokens < 1:
            raise ValueError(f"max_delta_tokens must be >= 1, got {max_delta_tokens}")

        self.text_config = text_config
        self.topology = topology if topology is not None else _pkg.RecurrentLoopTopology.from_text_config(text_config)
        self.total_visits: int = self.topology.total_visit_steps
        self.k_siblings: int = int(k_siblings)
        self.prefix_len: int = int(prefix_len)
        self.max_delta_tokens: int = int(max_delta_tokens)
        init_cap = (
            min(self.max_delta_tokens, max(16, int(initial_delta_capacity)))
            if initial_delta_capacity is not None
            else min(self.max_delta_tokens, 256)
        )
        self._allocated_delta_cap: int = init_cap
        self.device: torch.device = _pkg.torch.device(device)
        self.kv_dtype: torch.dtype = kv_dtype
        self.max_crop_history: int = max(1, int(max_crop_history))

        self.sliding_window: int = int(text_config.sliding_window_size)
        self.rel_extent: int = int(text_config.rel_extent)
        self.conv_kernel_size: int = int(text_config.conv_kernel_size)
        self.d_model: int = int(text_config.hidden_size)

        self.delta_lens: torch.Tensor = _pkg.torch.zeros((self.k_siblings,), dtype=_pkg.torch.long, device=self.device)
        self._delta_lens_py: list[int] = [0 for _ in range(self.k_siblings)]
        self._max_delta_used: int = 0

        self.global_slots: dict[int, _GlobalHubSlot] = {}
        self.swa_slots: dict[int, _SwaSlot] = {}
        self.conv_states: list[list[torch.Tensor]] = []
        self._conv_crop_ring: list[list[torch.Tensor]] = []
        self._sibling_crop_cursor: list[int] = [0 for _ in range(self.k_siblings)]
        self._sibling_crop_depth: list[int] = [0 for _ in range(self.k_siblings)]

        layer_types = list(text_config.layer_types)
        h_kv_global = int(text_config.num_key_value_heads)
        d_h_global = int(text_config.head_dim)
        h_kv_swa = int(text_config.swa_num_key_value_heads)
        d_h_swa = int(text_config.swa_head_dim)

        # Map each cache_layer_idx (0..47) to its physical layer_idx (0..23)
        cache_to_layer: dict[int, int] = {}
        loop_start = int(text_config.loop_layer_index_start)
        for v_idx in range(self.total_visits):
            c_idx = _pkg.visit_to_cache_idx(v_idx, self.topology)
            if v_idx < self.topology.prelude_layers:
                l_idx = v_idx
            elif v_idx < self.topology.prelude_layers + self.topology.loop_layers * self.topology.loop_passes:
                l_idx = loop_start + ((v_idx - self.topology.prelude_layers) % self.topology.loop_layers)
            else:
                coda_off = v_idx - (self.topology.prelude_layers + self.topology.loop_layers * self.topology.loop_passes)
                l_idx = loop_start + self.topology.loop_layers + coda_off
            cache_to_layer[c_idx] = l_idx

        for c_idx in range(self.total_visits):
            l_idx = cache_to_layer[c_idx]
            is_sliding = layer_types[l_idx] == "hybrid_sliding"
            src_layer = prefill_cache.layers[c_idx] if prefill_cache is not None else None

            if is_sliding:
                p_ring = min(self.prefix_len, max(0, self.sliding_window - 1))
                ring_cap = p_ring + self._allocated_delta_cap
                ring_k = _pkg.torch.zeros(
                    (self.k_siblings, h_kv_swa, ring_cap, d_h_swa),
                    dtype=self.kv_dtype,
                    device=self.device,
                )
                ring_v = _pkg.torch.zeros(
                    (self.k_siblings, h_kv_swa, ring_cap, d_h_swa),
                    dtype=self.kv_dtype,
                    device=self.device,
                )
                if p_ring > 0 and src_layer is not None and getattr(src_layer, "keys", None) is not None:
                    tail_k = src_layer.keys[:, :, -p_ring:, :].detach().to(device=self.device, dtype=self.kv_dtype)
                    tail_v = src_layer.values[:, :, -p_ring:, :].detach().to(device=self.device, dtype=self.kv_dtype)
                    ring_k[:, :, :p_ring, :].copy_(tail_k.expand(self.k_siblings, -1, -1, -1))
                    ring_v[:, :, :p_ring, :].copy_(tail_v.expand(self.k_siblings, -1, -1, -1))
                self.swa_slots[c_idx] = _pkg._SwaSlot(ring_k=ring_k, ring_v=ring_v, prefix_ring_len=p_ring)
                c_kv_dim = h_kv_swa * d_h_swa
            else:
                if self.prefix_len > 0 and src_layer is not None and getattr(src_layer, "keys", None) is not None:
                    # Keep the immutable prefix view on GPU (`1x` memory, zero `K x` copies):
                    pk = src_layer.keys[:, :, : self.prefix_len, :].detach()
                    pv = src_layer.values[:, :, : self.prefix_len, :].detach()
                    if pk.device != self.device or pk.dtype != self.kv_dtype:
                        pk = pk.to(device=self.device, dtype=self.kv_dtype).contiguous()
                        pv = pv.to(device=self.device, dtype=self.kv_dtype).contiguous()
                else:
                    pk = _pkg.torch.empty(
                        (1, h_kv_global, 0, d_h_global),
                        dtype=self.kv_dtype,
                        device=self.device,
                    )
                    pv = _pkg.torch.empty(
                        (1, h_kv_global, 0, d_h_global),
                        dtype=self.kv_dtype,
                        device=self.device,
                    )
                dk = _pkg.torch.zeros(
                    (self.k_siblings, h_kv_global, self._allocated_delta_cap, d_h_global),
                    dtype=self.kv_dtype,
                    device=self.device,
                )
                dv = _pkg.torch.zeros(
                    (self.k_siblings, h_kv_global, self._allocated_delta_cap, d_h_global),
                    dtype=self.kv_dtype,
                    device=self.device,
                )
                self.global_slots[c_idx] = _pkg._GlobalHubSlot(prefix_k=pk, prefix_v=pv, delta_k=dk, delta_v=dv)
                c_kv_dim = h_kv_global * d_h_global

            conv_dims = (c_kv_dim, c_kv_dim, self.d_model, self.d_model)
            slot_convs: list[torch.Tensor] = []
            slot_rings: list[torch.Tensor] = []
            for s_idx, c_dim in enumerate(conv_dims):
                buf = _pkg.torch.zeros(
                    (self.k_siblings, c_dim, self.conv_kernel_size),
                    dtype=_pkg.torch.float32,
                    device=self.device,
                )
                if (
                    src_layer is not None
                    and getattr(src_layer, "is_conv_states_initialized", {}).get(s_idx, False)
                    and src_layer.conv_states.get(s_idx) is not None
                ):
                    src_c = src_layer.conv_states[s_idx].detach().to(device=self.device, dtype=_pkg.torch.float32)
                    src_len = int(src_c.shape[-1])
                    keep = min(src_len, self.conv_kernel_size)
                    buf[:, :, self.conv_kernel_size - keep :].copy_(
                        src_c[:, :, src_len - keep :].expand(self.k_siblings, -1, -1)
                    )
                slot_convs.append(buf)
                slot_rings.append(
                    _pkg.torch.zeros(
                        (self.max_crop_history, self.k_siblings, c_dim, self.conv_kernel_size),
                        dtype=_pkg.torch.float32,
                        device=self.device,
                    )
                )
            self.conv_states.append(slot_convs)
            self._conv_crop_ring.append(slot_rings)

        self._mode_single_idx: int | None = None
        self._mode_active_indices: tuple[int, ...] | None = None

    @classmethod
    def from_prefilled_cache(
        cls,
        prefill_cache: Any,
        text_config: Any,
        *,
        k_siblings: int,
        max_delta_tokens: int,
        device: torch.device | str | None = None,
        kv_dtype: torch.dtype | None = None,
        topology: _pkg.RecurrentLoopTopology | None = None,
        max_crop_history: int = 4,
        initial_delta_capacity: int | None = None,
    ) -> SharedPrefixRadixBranchCache:
        """Wrap an already-prefilled `48`-slot `DynamicCache` without copying its `8` Global prefix K/V tensors."""
        prefix_len = int(prefill_cache.get_seq_length()) if prefill_cache is not None else 0
        inferred_dev: torch.device | str = "cpu" if device is None else device
        inferred_dtype: torch.dtype = _pkg.torch.float32 if kv_dtype is None else kv_dtype
        if prefill_cache is not None and getattr(prefill_cache, "layers", None):
            for lyr in prefill_cache.layers:
                if getattr(lyr, "keys", None) is not None:
                    if device is None:
                        inferred_dev = lyr.keys.device
                    if kv_dtype is None:
                        inferred_dtype = lyr.keys.dtype
                    break
        return cls(
            text_config,
            k_siblings=k_siblings,
            prefix_len=prefix_len,
            max_delta_tokens=max_delta_tokens,
            device=inferred_dev,
            kv_dtype=inferred_dtype,
            topology=topology,
            max_crop_history=max_crop_history,
            prefill_cache=prefill_cache,
            initial_delta_capacity=initial_delta_capacity,
        )

    @classmethod
    def prefill_and_create(
        cls,
        model_or_backbone: Any,
        prompt_token_ids: Sequence[int] | torch.Tensor,
        *,
        k_siblings: int,
        max_delta_tokens: int,
        max_crop_history: int = 4,
        topology: _pkg.RecurrentLoopTopology | None = None,
    ) -> tuple[SharedPrefixRadixBranchCache, torch.Tensor]:
        """Prefill `prompt_token_ids` once through `run_48_visit_pass` and return `(radix_cache, logits_0)`."""
        backbone = _pkg.unwrap_inkling_text_backbone(model_or_backbone)
        text_model = backbone.text_model
        text_config = backbone.text_config
        param = next(text_model.parameters())
        dev = param.device
        dtype = param.dtype

        if isinstance(prompt_token_ids, _pkg.torch.Tensor):
            inp = prompt_token_ids.to(device=dev, dtype=_pkg.torch.long)
            if inp.ndim == 1:
                inp = inp.unsqueeze(0)
        else:
            inp = _pkg.torch.tensor([list(prompt_token_ids)], dtype=_pkg.torch.long, device=dev)

        if int(inp.shape[0]) != 1 or int(inp.shape[1]) < 1:
            raise ValueError(f"prompt_token_ids must have shape [1, L_0 >= 1], got {tuple(inp.shape)}")

        prefill_cache = _pkg.prepare_sync_free_inkling_cache(text_config, device=dev)
        with _pkg.torch.no_grad():
            out = _pkg.run_48_visit_pass(
                backbone,
                inp,
                cache=prefill_cache,
                use_cache=True,
                logits_to_keep=1,
                return_logits=True,
                topology=topology,
            )
        assert out.logits is not None
        logits_0 = out.logits[:, -1, :].float()  # [1, V]
        radix_cache = cls.from_prefilled_cache(
            prefill_cache,
            text_config,
            k_siblings=k_siblings,
            max_delta_tokens=max_delta_tokens,
            device=dev,
            kv_dtype=dtype,
            topology=topology,
            max_crop_history=max_crop_history,
        )
        return radix_cache, logits_0

    @property
    def active_sibling_idx(self) -> int | None:
        return self._mode_single_idx

    def global_prefix_kv_ptrs(self) -> dict[int, tuple[int, int]]:
        """Return `(prefix_k.data_ptr(), prefix_v.data_ptr())` across all `8` Global hub cache slots."""
        return {
            c_idx: (slot.prefix_k.data_ptr(), slot.prefix_v.data_ptr())
            for c_idx, slot in self.global_slots.items()
        }

    def sibling_delta_len(self, k_idx: int) -> int:
        return self._delta_lens_py[int(k_idx)]

    def materialize_sibling_cache(self, k_idx: int) -> Any:
        """Materialize sibling `k_idx`'s exact post-turn `48`-visit `DynamicCache` (`Global` prefix+delta KV,
        `SWA` ring tail, and `192` `4`-tap `ShortConv` states) with independent tensor storage (`B1`)."""
        k = int(k_idx)
        if not 0 <= k < self.k_siblings:
            raise ValueError(f"k_idx {k} out of range 0..{self.k_siblings}")
        cache = _pkg.prepare_sync_free_inkling_cache(self.text_config, device=self.device)
        delta_len = self._delta_lens_py[k]
        total_seq = self.prefix_len + delta_len
        for layer in getattr(cache, "layers", ()):
            if hasattr(layer, "record_past"):
                layer.record_past = False
        if total_seq <= 0:
            return cache

        max_swa_ring = max(1, self.sliding_window - 1)
        for c_idx in range(self.total_visits):
            layer = cache.layers[c_idx]
            layer.device = self.device
            layer.dtype = self.kv_dtype
            layer.is_initialized = True
            if c_idx in self.swa_slots:
                swa = self.swa_slots[c_idx]
                used = swa.prefix_ring_len + delta_len
                keep = min(used, max_swa_ring)
                lo = max(0, used - keep)
                layer.keys = swa.ring_k[k : k + 1, :, lo:used, :].detach().clone()
                layer.values = swa.ring_v[k : k + 1, :, lo:used, :].detach().clone()
                layer.cumulative_length = total_seq
            else:
                gslot = self.global_slots[c_idx]
                dk = gslot.delta_k[k : k + 1, :, :delta_len, :]
                dv = gslot.delta_v[k : k + 1, :, :delta_len, :]
                if self.prefix_len > 0:
                    pk = gslot.prefix_k[:, :, : self.prefix_len, :]
                    pv = gslot.prefix_v[:, :, : self.prefix_len, :]
                    layer.keys = _pkg.torch.cat([pk, dk], dim=2).contiguous()
                    layer.values = _pkg.torch.cat([pv, dv], dim=2).contiguous()
                else:
                    layer.keys = dk.detach().clone()
                    layer.values = dv.detach().clone()
                if hasattr(layer, "cumulative_length"):
                    layer.cumulative_length = total_seq

            slot_convs = self.conv_states[c_idx]
            for s_idx in range(4):
                c_st = slot_convs[s_idx][k : k + 1].detach().clone()
                layer.conv_states[s_idx] = c_st
                layer.is_conv_states_initialized[s_idx] = True
                layer.has_previous_state[s_idx] = True
                layer.conv_kernel_size[s_idx] = self.conv_kernel_size
        return cache

    def set_single_sibling_mode(self, k_idx: int) -> None:
        """Select Single-Sibling Mode (`bsz = 1`) for Stage A sequential stem generation."""
        k = int(k_idx)
        if not 0 <= k < self.k_siblings:
            raise ValueError(f"k_idx {k} out of range 0..{self.k_siblings}")
        self._mode_single_idx = k
        self._mode_active_indices = None

    def set_batched_siblings_mode(self, active_indices: Sequence[int] | None = None) -> None:
        """Select Batched Siblings Mode (`bsz = K` when `active_indices is None`, or active unfinished subset)."""
        self._mode_single_idx = None
        if active_indices is None:
            self._mode_active_indices = None
            return
        tup = tuple(int(i) for i in active_indices)
        if not tup:
            raise ValueError("active_indices must be non-empty")
        for i in tup:
            if not 0 <= i < self.k_siblings:
                raise ValueError(f"Sibling index {i} out of range 0..{self.k_siblings}")
        if len(tup) == 1:
            self._mode_single_idx = tup[0]
            self._mode_active_indices = None
        elif tup == tuple(range(self.k_siblings)):
            self._mode_active_indices = None
        else:
            self._mode_active_indices = tup

    def get_position_ids(self, seq_len: int = 1, *, device: torch.device | None = None) -> torch.Tensor:
        """Return sync-free `[B_act, 1]` `position_ids` tensor on device for the current execution mode."""
        if seq_len != 1:
            raise ValueError(f"SharedPrefixRadixBranchCache decode expects seq_len == 1, got {seq_len}")
        dev = self.device if device is None else device
        if self._mode_single_idx is not None:
            k = self._mode_single_idx
            return (self.delta_lens[k : k + 1] + self.prefix_len).unsqueeze(1).to(device=dev)
        if self._mode_active_indices is None:
            return (self.delta_lens + self.prefix_len).unsqueeze(1).to(device=dev)
        parts = [self.delta_lens[k : k + 1] for k in self._mode_active_indices]
        return (_pkg.torch.cat(parts, dim=0) + self.prefix_len).unsqueeze(1).to(device=dev)

    def crop_sibling_tip(self, k_idx: int, n_crop: int) -> int:
        """Rewind `n_crop` lookahead tokens on sibling `k_idx` across Global delta KV, SWA, and `ShortConv` (`0` syncs)."""
        k = int(k_idx)
        n = int(n_crop)
        if not 0 <= k < self.k_siblings:
            raise ValueError(f"k_idx {k} out of range 0..{self.k_siblings}")
        if n == 0:
            return self._delta_lens_py[k]
        if n < 0 or n > self._sibling_crop_depth[k] or n > self._delta_lens_py[k]:
            raise ValueError(
                f"Cannot crop {n} tokens on sibling {k} (delta_len={self._delta_lens_py[k]}, saved_crop_depth={self._sibling_crop_depth[k]})"
            )

        target_ring_slot = (self._sibling_crop_cursor[k] - n) % self.max_crop_history
        for c_idx in range(self.total_visits):
            slot_convs = self.conv_states[c_idx]
            slot_rings = self._conv_crop_ring[c_idx]
            for s_idx in range(4):
                slot_convs[s_idx][k : k + 1].copy_(slot_rings[s_idx][target_ring_slot, k : k + 1])

        self._sibling_crop_cursor[k] = target_ring_slot
        self._sibling_crop_depth[k] -= n
        self._delta_lens_py[k] -= n
        self.delta_lens[k : k + 1].sub_(n)
        self._max_delta_used = max(self._delta_lens_py, default=0)
        return self._delta_lens_py[k]

    def _ensure_delta_capacity(self, required_delta_len: int) -> None:
        if required_delta_len <= self._allocated_delta_cap:
            return
        if required_delta_len > self.max_delta_tokens:
            raise RuntimeError(
                f"Sibling delta length {required_delta_len} exceeded max_delta_tokens={self.max_delta_tokens}"
            )
        new_cap = self._allocated_delta_cap
        while new_cap < required_delta_len:
            new_cap = min(self.max_delta_tokens, max(new_cap * 2, 64))
        old_cap = self._allocated_delta_cap

        for swa in self.swa_slots.values():
            p_ring = swa.prefix_ring_len
            old_used = p_ring + min(self._max_delta_used, old_cap)
            new_ring_cap = p_ring + new_cap
            new_rk = _pkg.torch.zeros(
                (self.k_siblings, int(swa.ring_k.shape[1]), new_ring_cap, int(swa.ring_k.shape[3])),
                dtype=self.kv_dtype,
                device=self.device,
            )
            new_rv = _pkg.torch.zeros_like(new_rk)
            if old_used > 0:
                new_rk[:, :, :old_used, :].copy_(swa.ring_k[:, :, :old_used, :])
                new_rv[:, :, :old_used, :].copy_(swa.ring_v[:, :, :old_used, :])
            swa.ring_k = new_rk
            swa.ring_v = new_rv

        for gslot in self.global_slots.values():
            old_d_used = min(self._max_delta_used, old_cap)
            new_dk = _pkg.torch.zeros(
                (self.k_siblings, int(gslot.delta_k.shape[1]), new_cap, int(gslot.delta_k.shape[3])),
                dtype=self.kv_dtype,
                device=self.device,
            )
            new_dv = _pkg.torch.zeros_like(new_dk)
            if old_d_used > 0:
                new_dk[:, :, :old_d_used, :].copy_(gslot.delta_k[:, :, :old_d_used, :])
                new_dv[:, :, :old_d_used, :].copy_(gslot.delta_v[:, :, :old_d_used, :])
            gslot.delta_k = new_dk
            gslot.delta_v = new_dv

        self._allocated_delta_cap = new_cap

    def _active_sibling_tuple(self) -> tuple[int, ...]:
        if self._mode_single_idx is not None:
            return (self._mode_single_idx,)
        if self._mode_active_indices is not None:
            return self._mode_active_indices
        return tuple(range(self.k_siblings))

    def _read_active_conv(self, c_idx: int, s_idx: int) -> torch.Tensor:
        buf = self.conv_states[c_idx][s_idx]
        if self._mode_single_idx is not None:
            k = self._mode_single_idx
            return buf[k : k + 1]
        if self._mode_active_indices is None:
            return buf
        return _pkg.torch.cat([buf[k : k + 1] for k in self._mode_active_indices], dim=0)

    def _save_and_write_active_conv(self, c_idx: int, s_idx: int, next_conv_f32: torch.Tensor) -> None:
        buf = self.conv_states[c_idx][s_idx]
        ring = self._conv_crop_ring[c_idx][s_idx]
        if self._mode_single_idx is not None:
            k = self._mode_single_idx
            r_slot = self._sibling_crop_cursor[k]
            ring[r_slot, k : k + 1].copy_(buf[k : k + 1])
            buf[k : k + 1].copy_(next_conv_f32)
            return
        if self._mode_active_indices is None:
            for k in range(self.k_siblings):
                r_slot = self._sibling_crop_cursor[k]
                ring[r_slot, k : k + 1].copy_(buf[k : k + 1])
            buf.copy_(next_conv_f32)
            return
        for local_i, k in enumerate(self._mode_active_indices):
            r_slot = self._sibling_crop_cursor[k]
            ring[r_slot, k : k + 1].copy_(buf[k : k + 1])
            buf[k : k + 1].copy_(next_conv_f32[local_i : local_i + 1])

    def _advance_step_counters_after_visit47(self) -> None:
        active_tup = self._active_sibling_tuple()
        for k in active_tup:
            if self._delta_lens_py[k] >= self.max_delta_tokens:
                raise RuntimeError(
                    f"Sibling {k} exceeded max_delta_tokens={self.max_delta_tokens}"
                )
            self._delta_lens_py[k] += 1
            self._sibling_crop_cursor[k] = (self._sibling_crop_cursor[k] + 1) % self.max_crop_history
            self._sibling_crop_depth[k] = min(self._sibling_crop_depth[k] + 1, self.max_crop_history)

        if self._mode_single_idx is not None:
            k = self._mode_single_idx
            self.delta_lens[k : k + 1].add_(1)
        elif self._mode_active_indices is None:
            self.delta_lens.add_(1)
        else:
            for k in self._mode_active_indices:
                self.delta_lens[k : k + 1].add_(1)

        self._max_delta_used = max(self._delta_lens_py, default=0)
