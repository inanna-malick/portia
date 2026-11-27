"""`Split-LSE` shared-prefix `RadixAttention` fork-CoW KV cache (`SharedPrefixRadixBranchCache`, `ADR-03`, `ADR-10`, `D1`, `D4`)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from worker_common.banks import (
    RecurrentLoopTopology,
    visit_to_cache_idx,
)
from worker_common.inkling_loop_pass import (
    LayerVisitResult,
    VisitCallContext,
    execute_visit_subblocks,
    prepare_sync_free_inkling_cache,
    run_48_visit_pass,
    unwrap_inkling_text_backbone,
)

DEFAULT_TOK_END_MESSAGE: int = 200_010
DEFAULT_TOK_MODEL_END_SAMPLING: int = 200_006


def combine_split_lse(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    out_b: torch.Tensor,
    lse_b: torch.Tensor,
    *,
    sink_logit: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Associatively combine two `(O, LSE)` attention branches (plus optional zero-value `sink_logit`) in `fp32`.

    Inputs:
    - `out_a`, `out_b`: `[B, H_q, Q, d_h]` (`fp32`)
    - `lse_a`, `lse_b`: `[B, H_q, Q, 1]` (`fp32`, `-inf` when branch is empty)
    - `sink_logit`: optional `[B, H_q, Q, 1]` (`fp32`)

    Returns `(out_merged, lse_merged)` in `fp32` with `0` NaNs even when one or both branches have `LSE == -inf`.
    """
    m = torch.maximum(lse_a, lse_b)
    if sink_logit is not None:
        m = torch.maximum(m, sink_logit)

    has_finite = torch.isfinite(m)
    m_safe = torch.where(has_finite, m, torch.zeros_like(m))

    w_a = torch.where(torch.isfinite(lse_a), torch.exp(lse_a - m_safe), torch.zeros_like(lse_a))
    w_b = torch.where(torch.isfinite(lse_b), torch.exp(lse_b - m_safe), torch.zeros_like(lse_b))
    w_sink = (
        torch.where(torch.isfinite(sink_logit), torch.exp(sink_logit - m_safe), torch.zeros_like(sink_logit))
        if sink_logit is not None
        else torch.zeros_like(w_a)
    )

    denom = w_a + w_b + w_sink
    valid_denom = denom > 0.0
    denom_safe = denom.clamp_min(1e-30)

    out_merged = torch.where(
        valid_denom,
        (w_a * out_a + w_b * out_b) / denom_safe,
        torch.zeros_like(out_a),
    )
    lse_merged = torch.where(
        valid_denom,
        m_safe + torch.log(denom_safe),
        torch.full_like(m, float("-inf")),
    )
    return out_merged, lse_merged


def _attention_segment_out_and_lse_grouped_gqa(
    q_by_kv: torch.Tensor,
    k_seg_1hld: torch.Tensor,
    v_seg_1hld: torch.Tensor,
    *,
    bias_grouped: torch.Tensor | None,
    scaling: float,
    b_act: int,
    h_kv: int,
    groups: int,
    d_h: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(out: [B_act, H_q, 1, d_h], lse: [B_act, H_q, 1, 1])` over `[1, H_kv, L_seg, d_h]` shared prefix KV.

    `q_by_kv` has shape `[1, H_kv, B_act * G, d_h]` so a single batched GEMM reads `k_seg_1hld` and `v_seg_1hld`
    once across all `B_act` siblings (`0` `repeat_interleave`, `0` `K x` copies).
    """
    h_q = h_kv * groups
    seg_len = int(k_seg_1hld.shape[2])
    if seg_len <= 0:
        dev = q_by_kv.device
        return (
            torch.zeros((b_act, h_q, 1, d_h), dtype=torch.float32, device=dev),
            torch.full((b_act, h_q, 1, 1), float("-inf"), dtype=torch.float32, device=dev),
        )

    scores = torch.matmul(q_by_kv, k_seg_1hld.float().transpose(-2, -1)) * scaling
    if bias_grouped is not None:
        scores = scores + bias_grouped

    s_max = scores.amax(dim=-1, keepdim=True)
    finite_max = torch.isfinite(s_max)
    s_max_safe = torch.where(finite_max, s_max, torch.zeros_like(s_max))
    exp_s = torch.where(torch.isfinite(scores), torch.exp(scores - s_max_safe), torch.zeros_like(scores))
    sum_exp = exp_s.sum(dim=-1, keepdim=True)
    valid = sum_exp > 0.0
    sum_safe = sum_exp.clamp_min(1e-30)

    probs = torch.where(valid, exp_s / sum_safe, torch.zeros_like(exp_s))
    out_grp = torch.matmul(probs, v_seg_1hld.float())  # [1, H_kv, B_act * G, d_h]
    lse_grp = torch.where(valid, s_max_safe + torch.log(sum_safe), torch.full_like(s_max, float("-inf")))

    out_bhsd = out_grp.reshape(h_kv, b_act, groups, d_h).permute(1, 0, 2, 3).reshape(b_act, h_q, 1, d_h)
    lse_bhs1 = lse_grp.reshape(h_kv, b_act, groups, 1).permute(1, 0, 2, 3).reshape(b_act, h_q, 1, 1)
    return out_bhsd, lse_bhs1


def _attention_per_sibling_kv_out_and_lse(
    q_f32: torch.Tensor,
    k_bhld: torch.Tensor,
    v_bhld: torch.Tensor,
    bias_bhl: torch.Tensor,
    *,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(out: [B_act, H_q, 1, d_h], lse: [B_act, H_q, 1, 1])` over per-sibling `[B_act, H_kv, S, d_h]` KV."""
    b_act, h_q, _, d_h = q_f32.shape
    h_kv = int(k_bhld.shape[1])
    s_len = int(k_bhld.shape[2])
    groups = h_q // h_kv
    if s_len <= 0:
        dev = q_f32.device
        return (
            torch.zeros((b_act, h_q, 1, d_h), dtype=torch.float32, device=dev),
            torch.full((b_act, h_q, 1, 1), float("-inf"), dtype=torch.float32, device=dev),
        )

    q_grp = q_f32.reshape(b_act, h_kv, groups, d_h)
    scores = (torch.matmul(q_grp, k_bhld.float().transpose(-2, -1)) * scaling).reshape(b_act, h_q, 1, s_len)
    scores = scores + bias_bhl.unsqueeze(2)

    s_max = scores.amax(dim=-1, keepdim=True)
    finite_max = torch.isfinite(s_max)
    s_max_safe = torch.where(finite_max, s_max, torch.zeros_like(s_max))
    exp_s = torch.where(torch.isfinite(scores), torch.exp(scores - s_max_safe), torch.zeros_like(scores))
    sum_exp = exp_s.sum(dim=-1, keepdim=True)
    valid = sum_exp > 0.0
    sum_safe = sum_exp.clamp_min(1e-30)

    probs = torch.where(valid, exp_s / sum_safe, torch.zeros_like(exp_s))
    out = torch.matmul(probs.reshape(b_act, h_kv, groups, s_len), v_bhld.float()).reshape(b_act, h_q, 1, d_h)
    lse = torch.where(valid, s_max_safe + torch.log(sum_safe), torch.full_like(s_max, float("-inf")))
    return out, lse


def _step_static_short_conv_1tok(
    sconv_mod: nn.Module,
    x_1tok: torch.Tensor,
    conv_prev_f32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 1-token step of `Inkling2LoopShortConvolution` with explicit `[B, C, conv_k]` state."""
    in_dtype = x_1tok.dtype
    x_f = x_1tok.float()
    c_dim = int(x_f.shape[-1])
    conv_k = int(conv_prev_f32.shape[-1])
    x_t = x_f.transpose(1, 2)
    cat_states = torch.cat([conv_prev_f32, x_t], dim=-1)
    conv_next = cat_states[:, :, -conv_k:]
    w_2d = sconv_mod.conv1d.weight.squeeze(1)
    conv_out = F.conv1d(
        cat_states.to(dtype=w_2d.dtype),
        w_2d.unsqueeze(1),
        sconv_mod.conv1d.bias,
        padding=0,
        groups=c_dim,
    )[:, :, -1:].float()
    out = ((conv_out.transpose(1, 2) + x_f) / math.sqrt(conv_k + 1)).to(dtype=in_dtype)
    return out, conv_next


def _step_dynamic_short_conv_1tok(
    sconv_mod: nn.Module,
    x_1tok: torch.Tensor,
    dyn_in_1tok: torch.Tensor,
    conv_prev_f32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 1-token step of `Inkling2LoopDynamicShortConvolution` with explicit `[B, C, conv_k]` state."""
    in_dtype = x_1tok.dtype
    b_sz, _, c_dim = x_1tok.shape
    conv_k = int(conv_prev_f32.shape[-1])
    n_heads = int(sconv_mod.num_heads)

    dyn_w = sconv_mod.weight_proj(dyn_in_1tok).float().view(b_sz, 1, n_heads, 1, conv_k)
    weights = sconv_mod.static_weight.float().T.view(n_heads, -1, conv_k) + dyn_w

    x_f = x_1tok.float()
    x_t = x_f.transpose(1, 2)
    conv_next = torch.cat([conv_prev_f32[:, :, 1:], x_t], dim=-1)
    windows = conv_next.flip(-1).unsqueeze(1).reshape(b_sz, 1, n_heads, -1, conv_k)
    conv_sum = (windows * weights).sum(-1).reshape(b_sz, 1, c_dim)
    out = ((conv_sum + x_f) / math.sqrt(2 * conv_k + 1)).to(dtype=in_dtype)
    return out, conv_next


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


class SharedPrefixRadixBranchCache:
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
        topology: RecurrentLoopTopology | None = None,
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
        self.topology = topology if topology is not None else RecurrentLoopTopology.from_text_config(text_config)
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
        self.device: torch.device = torch.device(device)
        self.kv_dtype: torch.dtype = kv_dtype
        self.max_crop_history: int = max(1, int(max_crop_history))

        self.sliding_window: int = int(text_config.sliding_window_size)
        self.rel_extent: int = int(text_config.rel_extent)
        self.conv_kernel_size: int = int(text_config.conv_kernel_size)
        self.d_model: int = int(text_config.hidden_size)

        self.delta_lens: torch.Tensor = torch.zeros((self.k_siblings,), dtype=torch.long, device=self.device)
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
            c_idx = visit_to_cache_idx(v_idx, self.topology)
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
                ring_k = torch.zeros(
                    (self.k_siblings, h_kv_swa, ring_cap, d_h_swa),
                    dtype=self.kv_dtype,
                    device=self.device,
                )
                ring_v = torch.zeros(
                    (self.k_siblings, h_kv_swa, ring_cap, d_h_swa),
                    dtype=self.kv_dtype,
                    device=self.device,
                )
                if p_ring > 0 and src_layer is not None and getattr(src_layer, "keys", None) is not None:
                    tail_k = src_layer.keys[:, :, -p_ring:, :].detach().to(device=self.device, dtype=self.kv_dtype)
                    tail_v = src_layer.values[:, :, -p_ring:, :].detach().to(device=self.device, dtype=self.kv_dtype)
                    ring_k[:, :, :p_ring, :].copy_(tail_k.expand(self.k_siblings, -1, -1, -1))
                    ring_v[:, :, :p_ring, :].copy_(tail_v.expand(self.k_siblings, -1, -1, -1))
                self.swa_slots[c_idx] = _SwaSlot(ring_k=ring_k, ring_v=ring_v, prefix_ring_len=p_ring)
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
                    pk = torch.empty(
                        (1, h_kv_global, 0, d_h_global),
                        dtype=self.kv_dtype,
                        device=self.device,
                    )
                    pv = torch.empty(
                        (1, h_kv_global, 0, d_h_global),
                        dtype=self.kv_dtype,
                        device=self.device,
                    )
                dk = torch.zeros(
                    (self.k_siblings, h_kv_global, self._allocated_delta_cap, d_h_global),
                    dtype=self.kv_dtype,
                    device=self.device,
                )
                dv = torch.zeros(
                    (self.k_siblings, h_kv_global, self._allocated_delta_cap, d_h_global),
                    dtype=self.kv_dtype,
                    device=self.device,
                )
                self.global_slots[c_idx] = _GlobalHubSlot(prefix_k=pk, prefix_v=pv, delta_k=dk, delta_v=dv)
                c_kv_dim = h_kv_global * d_h_global

            conv_dims = (c_kv_dim, c_kv_dim, self.d_model, self.d_model)
            slot_convs: list[torch.Tensor] = []
            slot_rings: list[torch.Tensor] = []
            for s_idx, c_dim in enumerate(conv_dims):
                buf = torch.zeros(
                    (self.k_siblings, c_dim, self.conv_kernel_size),
                    dtype=torch.float32,
                    device=self.device,
                )
                if (
                    src_layer is not None
                    and getattr(src_layer, "is_conv_states_initialized", {}).get(s_idx, False)
                    and src_layer.conv_states.get(s_idx) is not None
                ):
                    src_c = src_layer.conv_states[s_idx].detach().to(device=self.device, dtype=torch.float32)
                    src_len = int(src_c.shape[-1])
                    keep = min(src_len, self.conv_kernel_size)
                    buf[:, :, self.conv_kernel_size - keep :].copy_(
                        src_c[:, :, src_len - keep :].expand(self.k_siblings, -1, -1)
                    )
                slot_convs.append(buf)
                slot_rings.append(
                    torch.zeros(
                        (self.max_crop_history, self.k_siblings, c_dim, self.conv_kernel_size),
                        dtype=torch.float32,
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
        topology: RecurrentLoopTopology | None = None,
        max_crop_history: int = 4,
        initial_delta_capacity: int | None = None,
    ) -> SharedPrefixRadixBranchCache:
        """Wrap an already-prefilled `48`-slot `DynamicCache` without copying its `8` Global prefix K/V tensors."""
        prefix_len = int(prefill_cache.get_seq_length()) if prefill_cache is not None else 0
        inferred_dev: torch.device | str = "cpu" if device is None else device
        inferred_dtype: torch.dtype = torch.float32 if kv_dtype is None else kv_dtype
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
        topology: RecurrentLoopTopology | None = None,
    ) -> tuple[SharedPrefixRadixBranchCache, torch.Tensor]:
        """Prefill `prompt_token_ids` once through `run_48_visit_pass` and return `(radix_cache, logits_0)`."""
        backbone = unwrap_inkling_text_backbone(model_or_backbone)
        text_model = backbone.text_model
        text_config = backbone.text_config
        param = next(text_model.parameters())
        dev = param.device
        dtype = param.dtype

        if isinstance(prompt_token_ids, torch.Tensor):
            inp = prompt_token_ids.to(device=dev, dtype=torch.long)
            if inp.ndim == 1:
                inp = inp.unsqueeze(0)
        else:
            inp = torch.tensor([list(prompt_token_ids)], dtype=torch.long, device=dev)

        if int(inp.shape[0]) != 1 or int(inp.shape[1]) < 1:
            raise ValueError(f"prompt_token_ids must have shape [1, L_0 >= 1], got {tuple(inp.shape)}")

        prefill_cache = prepare_sync_free_inkling_cache(text_config, device=dev)
        with torch.no_grad():
            out = run_48_visit_pass(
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
        cache = prepare_sync_free_inkling_cache(self.text_config, device=self.device)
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
                    layer.keys = torch.cat([pk, dk], dim=2).contiguous()
                    layer.values = torch.cat([pv, dv], dim=2).contiguous()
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
        return (torch.cat(parts, dim=0) + self.prefix_len).unsqueeze(1).to(device=dev)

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
            new_rk = torch.zeros(
                (self.k_siblings, int(swa.ring_k.shape[1]), new_ring_cap, int(swa.ring_k.shape[3])),
                dtype=self.kv_dtype,
                device=self.device,
            )
            new_rv = torch.zeros_like(new_rk)
            if old_used > 0:
                new_rk[:, :, :old_used, :].copy_(swa.ring_k[:, :, :old_used, :])
                new_rv[:, :, :old_used, :].copy_(swa.ring_v[:, :, :old_used, :])
            swa.ring_k = new_rk
            swa.ring_v = new_rv

        for gslot in self.global_slots.values():
            old_d_used = min(self._max_delta_used, old_cap)
            new_dk = torch.zeros(
                (self.k_siblings, int(gslot.delta_k.shape[1]), new_cap, int(gslot.delta_k.shape[3])),
                dtype=self.kv_dtype,
                device=self.device,
            )
            new_dv = torch.zeros_like(new_dk)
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
        return torch.cat([buf[k : k + 1] for k in self._mode_active_indices], dim=0)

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

    def _forward_attn_and_post_conv(
        self,
        ctx: VisitCallContext,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
    ) -> torch.Tensor:
        b_act, q_len, _ = q_in.shape
        if q_len != 1:
            raise ValueError(f"SharedPrefixRadixBranchCache expects q_len == 1 during decode, got {q_len}")
        if ctx.visit_idx == 0:
            active_max = max((self._delta_lens_py[k] for k in self._active_sibling_tuple()), default=0)
            if active_max >= self.max_delta_tokens:
                raise RuntimeError(
                    f"Sibling delta length exceeded max_delta_tokens={self.max_delta_tokens}"
                )
            if active_max + 1 > self._allocated_delta_cap:
                self._ensure_delta_capacity(active_max + 1)

        c_idx = ctx.cache_layer_idx
        lyr = ctx.decoder_layer
        attn = lyr.self_attn
        pos_ids = ctx.position_ids
        dtype = q_in.dtype
        h_q = int(attn.num_heads)
        h_kv = int(attn.num_key_value_heads)
        d_h = int(attn.head_dim)
        groups = h_q // h_kv
        scaling = float(attn.scaling)

        q_states = attn.q_proj(q_in, pos_ids)  # [B_act, H_q, 1, d_h]
        k_lin = attn.k_proj.linear(k_in)
        v_lin = attn.v_proj.linear(v_in)

        k_prev = self._read_active_conv(c_idx, 0)
        v_prev = self._read_active_conv(c_idx, 1)
        if attn.is_sliding:
            k_scv, k_next = _step_static_short_conv_1tok(attn.k_proj.sconv, k_lin, k_prev)
            v_scv, v_next = _step_static_short_conv_1tok(attn.v_proj.sconv, v_lin, v_prev)
        else:
            k_scv, k_next = _step_dynamic_short_conv_1tok(attn.k_proj.sconv, k_lin, k_in, k_prev)
            v_scv, v_next = _step_dynamic_short_conv_1tok(attn.v_proj.sconv, v_lin, v_in, v_prev)
        self._save_and_write_active_conv(c_idx, 0, k_next)
        self._save_and_write_active_conv(c_idx, 1, v_next)

        k_states = attn.k_proj.norm(k_scv.view(b_act, 1, h_kv, d_h)).transpose(1, 2).to(dtype=self.kv_dtype)
        v_states = attn.v_proj.norm(v_scv.view(b_act, 1, h_kv, d_h)).transpose(1, 2).to(dtype=self.kv_dtype)

        rel_mod = attn.relative_position_bias
        rel_states = rel_mod.linear(q_in).view(b_act, 1, h_q, -1)
        rel_states = rel_mod.norm(rel_states, pos_ids)
        rel_logits = (rel_states @ rel_mod.proj).transpose(1, 2).float()  # [B_act, H_q, 1, rel_ext]
        sink_logit = attn.sink_proj(q_in).transpose(1, 2).unsqueeze(-1).float()  # [B_act, H_q, 1, 1]

        if attn.is_sliding:
            attn_out_f32 = self._attend_swa_slot(
                c_idx,
                q_states.float(),
                k_states,
                v_states,
                rel_logits,
                sink_logit,
                scaling=scaling,
            )
        else:
            attn_out_f32 = self._attend_global_split_lse_slot(
                c_idx,
                q_states.float(),
                k_states,
                v_states,
                pos_ids,
                rel_logits,
                sink_logit,
                scaling=scaling,
            )

        attn_flat = attn_out_f32.to(dtype=dtype).transpose(1, 2).reshape(b_act, 1, h_q * d_h).contiguous()
        o_out = attn.o_proj(attn_flat, q_in)
        p_prev = self._read_active_conv(c_idx, 2)
        post_attn, p_next = _step_static_short_conv_1tok(lyr.post_attention_convolution, o_out, p_prev)
        self._save_and_write_active_conv(c_idx, 2, p_next)
        return post_attn

    def _attend_swa_slot(
        self,
        c_idx: int,
        q_f32: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        rel_logits: torch.Tensor,
        sink_logit: torch.Tensor,
        *,
        scaling: float,
    ) -> torch.Tensor:
        swa = self.swa_slots[c_idx]
        p_ring = swa.prefix_ring_len
        b_act, h_q, _, d_h = q_f32.shape
        h_kv = int(k_new.shape[1])
        w = self.sliding_window

        if self._mode_single_idx is not None:
            k = self._mode_single_idx
            w_pos = self.delta_lens[k : k + 1] + p_ring
            idx_4d = w_pos.view(1, 1, 1, 1).expand(1, h_kv, 1, d_h)
            swa.ring_k[k : k + 1].scatter_(2, idx_4d, k_new)
            swa.ring_v[k : k + 1].scatter_(2, idx_4d, v_new)
            new_end = w_pos + 1  # [1]
            s_cap = p_ring + self._delta_lens_py[k] + 1
            k_slice = swa.ring_k[k : k + 1, :, :s_cap, :]
            v_slice = swa.ring_v[k : k + 1, :, :s_cap, :]
        elif self._mode_active_indices is None:
            w_pos = self.delta_lens + p_ring
            idx_4d = w_pos.view(self.k_siblings, 1, 1, 1).expand(self.k_siblings, h_kv, 1, d_h)
            swa.ring_k.scatter_(2, idx_4d, k_new)
            swa.ring_v.scatter_(2, idx_4d, v_new)
            new_end = w_pos + 1  # [K]
            s_cap = p_ring + self._max_delta_used + 1
            k_slice = swa.ring_k[:, :, :s_cap, :]
            v_slice = swa.ring_v[:, :, :s_cap, :]
        else:
            ends: list[torch.Tensor] = []
            max_used_sub = 0
            for local_i, k in enumerate(self._mode_active_indices):
                w_pos_k = self.delta_lens[k : k + 1] + p_ring
                idx_4d_k = w_pos_k.view(1, 1, 1, 1).expand(1, h_kv, 1, d_h)
                swa.ring_k[k : k + 1].scatter_(2, idx_4d_k, k_new[local_i : local_i + 1])
                swa.ring_v[k : k + 1].scatter_(2, idx_4d_k, v_new[local_i : local_i + 1])
                ends.append(w_pos_k + 1)
                max_used_sub = max(max_used_sub, self._delta_lens_py[k] + 1)
            new_end = torch.cat(ends, dim=0)
            s_cap = p_ring + max_used_sub
            k_slice = torch.cat([swa.ring_k[k : k + 1, :, :s_cap, :] for k in self._mode_active_indices], dim=0)
            v_slice = torch.cat([swa.ring_v[k : k + 1, :, :s_cap, :] for k in self._mode_active_indices], dim=0)

        col_idx = torch.arange(s_cap, device=self.device, dtype=torch.long).unsqueeze(0)  # [1, s_cap]
        dist = (new_end.unsqueeze(1) - 1) - col_idx  # [B_act, s_cap]
        in_win = (dist >= 0) & (dist < w)
        gather_idx = dist.clamp(0, w - 1)[:, None, :].expand(b_act, h_q, s_cap)
        bias_swa = rel_logits.squeeze(2).gather(-1, gather_idx)
        bias_swa = bias_swa.masked_fill(~in_win[:, None, :], float("-inf"))

        out_swa, lse_swa = _attention_per_sibling_kv_out_and_lse(
            q_f32, k_slice, v_slice, bias_swa, scaling=scaling
        )
        zeros_out = torch.zeros_like(out_swa)
        neg_inf_lse = torch.full_like(lse_swa, float("-inf"))
        merged_out, _ = combine_split_lse(out_swa, lse_swa, zeros_out, neg_inf_lse, sink_logit=sink_logit)
        return merged_out

    def _attend_global_split_lse_slot(
        self,
        c_idx: int,
        q_f32: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        pos_ids: torch.Tensor,
        rel_logits: torch.Tensor,
        sink_logit: torch.Tensor,
        *,
        scaling: float,
    ) -> torch.Tensor:
        slot = self.global_slots[c_idx]
        b_act, h_q, _, d_h = q_f32.shape
        h_kv = int(k_new.shape[1])
        groups = h_q // h_kv
        rel_ext = self.rel_extent

        # 1. Shared immutable prefix (`[1, H_kv, L_0, d_h]`, single GQA pass grouped by KV head):
        if self.prefix_len > 0:
            q_by_kv = q_f32.reshape(b_act, h_kv, groups, d_h).permute(1, 0, 2, 3).reshape(1, h_kv, b_act * groups, d_h)
            far_split = max(0, self.prefix_len - rel_ext)

            if far_split > 0:
                out_far, lse_far = _attention_segment_out_and_lse_grouped_gqa(
                    q_by_kv,
                    slot.prefix_k[:, :, :far_split, :],
                    slot.prefix_v[:, :, :far_split, :],
                    bias_grouped=None,
                    scaling=scaling,
                    b_act=b_act,
                    h_kv=h_kv,
                    groups=groups,
                    d_h=d_h,
                )
            else:
                out_far = torch.zeros((b_act, h_q, 1, d_h), dtype=torch.float32, device=self.device)
                lse_far = torch.full((b_act, h_q, 1, 1), float("-inf"), dtype=torch.float32, device=self.device)

            near_prefix_len = self.prefix_len - far_split
            if near_prefix_len > 0:
                kv_pos = torch.arange(far_split, self.prefix_len, device=self.device, dtype=torch.long).unsqueeze(0)
                dist_pref = pos_ids.long() - kv_pos  # [B_act, near_prefix_len]
                in_rel_pref = (dist_pref >= 0) & (dist_pref < rel_ext)
                g_pref = dist_pref.clamp(0, rel_ext - 1)[:, None, :].expand(b_act, h_q, near_prefix_len)
                bias_pref = rel_logits.squeeze(2).gather(-1, g_pref).masked_fill(~in_rel_pref[:, None, :], 0.0)
                bias_pref_grp = (
                    bias_pref.reshape(b_act, h_kv, groups, near_prefix_len)
                    .permute(1, 0, 2, 3)
                    .reshape(1, h_kv, b_act * groups, near_prefix_len)
                )
                out_near_pref, lse_near_pref = _attention_segment_out_and_lse_grouped_gqa(
                    q_by_kv,
                    slot.prefix_k[:, :, far_split : self.prefix_len, :],
                    slot.prefix_v[:, :, far_split : self.prefix_len, :],
                    bias_grouped=bias_pref_grp,
                    scaling=scaling,
                    b_act=b_act,
                    h_kv=h_kv,
                    groups=groups,
                    d_h=d_h,
                )
                out_prefix, lse_prefix = combine_split_lse(out_far, lse_far, out_near_pref, lse_near_pref)
            else:
                out_prefix, lse_prefix = out_far, lse_far
        else:
            out_prefix = torch.zeros((b_act, h_q, 1, d_h), dtype=torch.float32, device=self.device)
            lse_prefix = torch.full((b_act, h_q, 1, 1), float("-inf"), dtype=torch.float32, device=self.device)

        # 2. Per-sibling delta KV (`[B_act, H_kv, S_d, d_h]`):
        if self._mode_single_idx is not None:
            k = self._mode_single_idx
            w_pos = self.delta_lens[k : k + 1]
            idx_4d = w_pos.view(1, 1, 1, 1).expand(1, h_kv, 1, d_h)
            slot.delta_k[k : k + 1].scatter_(2, idx_4d, k_new)
            slot.delta_v[k : k + 1].scatter_(2, idx_4d, v_new)
            new_d_lens = w_pos + 1
            s_d = self._delta_lens_py[k] + 1
            dk_slice = slot.delta_k[k : k + 1, :, :s_d, :]
            dv_slice = slot.delta_v[k : k + 1, :, :s_d, :]
        elif self._mode_active_indices is None:
            w_pos = self.delta_lens
            idx_4d = w_pos.view(self.k_siblings, 1, 1, 1).expand(self.k_siblings, h_kv, 1, d_h)
            slot.delta_k.scatter_(2, idx_4d, k_new)
            slot.delta_v.scatter_(2, idx_4d, v_new)
            new_d_lens = w_pos + 1
            s_d = self._max_delta_used + 1
            dk_slice = slot.delta_k[:, :, :s_d, :]
            dv_slice = slot.delta_v[:, :, :s_d, :]
        else:
            d_lens_list: list[torch.Tensor] = []
            s_d = 0
            for local_i, k in enumerate(self._mode_active_indices):
                w_pos_k = self.delta_lens[k : k + 1]
                idx_4d_k = w_pos_k.view(1, 1, 1, 1).expand(1, h_kv, 1, d_h)
                slot.delta_k[k : k + 1].scatter_(2, idx_4d_k, k_new[local_i : local_i + 1])
                slot.delta_v[k : k + 1].scatter_(2, idx_4d_k, v_new[local_i : local_i + 1])
                d_lens_list.append(w_pos_k + 1)
                s_d = max(s_d, self._delta_lens_py[k] + 1)
            new_d_lens = torch.cat(d_lens_list, dim=0)
            dk_slice = torch.cat([slot.delta_k[k : k + 1, :, :s_d, :] for k in self._mode_active_indices], dim=0)
            dv_slice = torch.cat([slot.delta_v[k : k + 1, :, :s_d, :] for k in self._mode_active_indices], dim=0)

        d_col = torch.arange(s_d, device=self.device, dtype=torch.long).unsqueeze(0)  # [1, s_d]
        valid_d = d_col < new_d_lens.unsqueeze(1)
        dist_d = (new_d_lens.unsqueeze(1) - 1) - d_col
        in_rel_d = (dist_d >= 0) & (dist_d < rel_ext)
        g_d = dist_d.clamp(0, rel_ext - 1)[:, None, :].expand(b_act, h_q, s_d)
        bias_d = rel_logits.squeeze(2).gather(-1, g_d).masked_fill(~in_rel_d[:, None, :], 0.0)
        bias_d = bias_d.masked_fill(~valid_d[:, None, :], float("-inf"))

        out_delta, lse_delta = _attention_per_sibling_kv_out_and_lse(
            q_f32, dk_slice, dv_slice, bias_d, scaling=scaling
        )

        # 3. Exact associative fp32 Split-LSE merge across shared prefix + per-sibling delta + sink:
        merged_out, _ = combine_split_lse(
            out_prefix,
            lse_prefix,
            out_delta,
            lse_delta,
            sink_logit=sink_logit,
        )
        return merged_out

    def _forward_post_mlp_conv(self, ctx: VisitCallContext, mlp_raw: torch.Tensor) -> torch.Tensor:
        c_idx = ctx.cache_layer_idx
        m_prev = self._read_active_conv(c_idx, 3)
        post_mlp, m_next = _step_static_short_conv_1tok(ctx.decoder_layer.post_mlp_convolution, mlp_raw, m_prev)
        self._save_and_write_active_conv(c_idx, 3, m_next)
        if ctx.visit_idx == self.total_visits - 1:
            self._advance_step_counters_after_visit47()
        return post_mlp

    def execute_layer_visit(self, ctx: VisitCallContext) -> LayerVisitResult:
        """`layer_executor` callback for `run_48_visit_pass`."""
        return execute_visit_subblocks(
            ctx,
            attn_and_post_conv_fn=self._forward_attn_and_post_conv,
            post_mlp_conv_fn=self._forward_post_mlp_conv,
        )


__all__ = [
    "SharedPrefixRadixBranchCache",
    "combine_split_lse",
]
