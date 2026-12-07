"""Physical Qwen3.5 text forwards for a compact frontier of live named slots."""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import cache
from typing import Any

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer

from worker_common.checkpoint import unwrap_text_backbone

from ..batched_raw import _resolve_pad_token_id
from .banks import mount_position_banks

Captures = dict[str, dict[str, list[float]]]


@dataclass(frozen=True, slots=True)
class FrontierForward:
    past_key_values: Any
    rope_deltas: tuple[Any, ...] | None
    prefix_len: int
    token_ids: Sequence[int]
    banks: Sequence[str]
    capture_layers: Sequence[int] = ()
    capture_residual: bool = False


@dataclass(frozen=True, slots=True)
class FrontierForwardResult:
    past_key_values: DynamicCache
    last_logits: torch.Tensor
    rope_deltas: tuple[Any, ...] | None
    captures: Captures
    batch_width: int


class FrontierWorkerError(RuntimeError):
    """The shared model could not restore its original physical state."""


@cache
def native_flash2_supported(device: torch.device, dtype: torch.dtype) -> bool:
    """Accept only pinned HF's causal, native NVIDIA FlashAttention-2 route."""
    from transformers.integrations.flash_attention import _use_top_left_mask
    from transformers.utils import is_flash_attn_2_available

    # HF 5.24 already rejects FA2 < 2.3.3. Bottom-right causal alignment
    # is essential when the per-lane query and cached key lengths differ.
    return (
        device.type == "cuda"
        and dtype in (torch.float16, torch.bfloat16)
        and torch.version.hip is None
        and not _use_top_left_mask
        and is_flash_attn_2_available()
        and torch.cuda.get_device_capability(device)[0] >= 8
    )


def _attention_backend_supported(backbone: Any, device: torch.device) -> bool:
    backend = getattr(backbone.config, "_attn_implementation", None)
    if backend in ("eager", "sdpa"):
        return True
    return backend == "flash_attention_2" and native_flash2_supported(device, backbone.embed_tokens.weight.dtype)


def frontier_batch_supported(engine: Any) -> bool:
    """Only known Qwen3.5 text layout, attention routes and ordinary dynamic caches."""
    backbone = unwrap_text_backbone(getattr(engine, "model", None))
    config = getattr(backbone, "config", None)
    kinds = getattr(config, "layer_types", ())
    device = getattr(engine, "device", None)
    return (
        getattr(device, "type", None) in {"cpu", "cuda"}
        and getattr(config, "model_type", None) == "qwen3_5_text"
        and bool(kinds)
        and "full_attention" in kinds
        and set(kinds) <= {"full_attention", "linear_attention"}
        and _attention_backend_supported(backbone, device)
        and (getattr(config, "rope_parameters", None) or {}).get("rope_type", "default") == "default"
    )


class _SpanColumns:
    """A logical prefix view over geometrically growing private token storage."""

    def __init__(self, prefix, limit):
        self.columns = prefix
        self.storage = None
        self.limit = limit

    def append(self, new):
        length = 0 if self.columns is None else self.columns.shape[-2]
        end = length + new.shape[-2]
        if self.storage is None or end > self.storage.shape[-2]:
            # Reserve a short first block even for an 8192-step request. Once
            # it fills, doubling the total width amortizes warm-prefix copies.
            capacity = min(self.limit, max(end, length + 16 if self.storage is None else 2 * length))
            self.storage = new.new_empty((*new.shape[:-2], capacity, new.shape[-1]))
            if length:
                self.storage[..., :length, :].copy_(self.columns)
        self.storage[..., length:end, :].copy_(new)
        self.columns = self.storage[..., :end, :]
        return self.columns


class _SpanAttentionLayer(DynamicLayer):
    def __init__(self, layer, limit):
        super().__init__()
        self.key_columns = _SpanColumns(layer.keys, limit)
        self.value_columns = _SpanColumns(layer.values, limit)
        if layer.is_initialized:
            _install_gqa(self, layer.keys, layer.values)

    def update(self, key_states, value_states, *args, **kwargs):
        _install_gqa(self, self.key_columns.append(key_states), self.value_columns.append(value_states))
        return self.keys, self.values


class _RaggedHybridCache(DynamicCache):
    """A forward-local DynamicCache. The resident caches never own pad positions."""

    def __init__(self, config: Any, lengths: tuple[int, ...], lane_lengths: torch.Tensor) -> None:
        super().__init__(config=config)
        self._lane_lengths = lane_lengths
        self._query_width = max(lengths)
        self._ragged = any(n != self._query_width for n in lengths)

        self._frozen_rows = {}

    def freeze_inactive_rows(self, lengths):
        if all(lengths):
            return
        stopped = torch.tensor([i for i, n in enumerate(lengths) if not n], device=self._lane_lengths.device)
        # Both fused kernels can write into their input buffers. Capture the
        # pre-forward bytes, including signed zeroes, before either kernel runs.
        for i, layer in enumerate(self.layers):
            if hasattr(layer, "conv_states") and (conv := self.get_conv_state(i)) is not None:
                recurrent = self.get_recurrent_state(i)
                self._frozen_rows[i] = (stopped, conv.index_select(0, stopped), recurrent.index_select(0, stopped))

    def update_recurrent_state(self, recurrent_states, layer_idx, state_idx=0, **kwargs):
        state = super().update_recurrent_state(recurrent_states, layer_idx, state_idx, **kwargs)
        if saved := self._frozen_rows.pop(layer_idx, None):
            stopped, conv, recurrent = saved
            self.get_conv_state(layer_idx, state_idx).index_copy_(0, stopped, conv)
            state.index_copy_(0, stopped, recurrent)
        return state

    def update_conv_state(
        self, conv_states: torch.Tensor, layer_idx: int, state_idx: int = 0, **kwargs: Any
    ) -> torch.Tensor:
        full = super().update_conv_state(conv_states, layer_idx, state_idx, **kwargs)
        if not self._ragged:
            return full
        if conv_states.shape[-1] != self._query_width:
            raise ValueError("Qwen DeltaNet convolution did not receive the frontier query width")
        # Causal convolution over the padded input computes the correct valid
        # outputs, but HF stores the *physical* tail. Store the logical tail.
        tail = self.layers[layer_idx].conv_states[state_idx]
        kernel = tail.shape[-1]
        old_width = full.shape[-1] - self._query_width
        cols = self._lane_lengths[:, None] + old_width - kernel + torch.arange(
            kernel, device=full.device
        )
        compact = full.gather(
            -1, cols.clamp_min(0)[:, None, :].expand(-1, full.shape[1], -1)
        ).masked_fill(cols[:, None, :] < 0, 0)
        tail.copy_(compact)
        return full


def _gather_cache(
    config: Any, rows: Sequence[FrontierForward], lengths: tuple[int, ...], lane_lengths: torch.Tensor,
) -> _RaggedHybridCache:
    past_width = max(row.prefix_len for row in rows)
    batch = _RaggedHybridCache(config, lengths, lane_lengths)
    if past_width == 0:
        return batch
    resident = [row.past_key_values for row in rows]
    for layer, kind in enumerate(config.layer_types):
        if kind == "full_attention":
            example = next(cache.layers[layer] for cache in resident if cache is not None)
            k = example.keys.new_zeros(len(rows), example.keys.shape[1], past_width, example.keys.shape[-1])
            v = example.values.new_zeros(len(rows), example.values.shape[1], past_width, example.values.shape[-1])
            for i, row in enumerate(rows):
                if row.prefix_len:
                    src = resident[i].layers[layer]
                    k[i:i + 1, :, -row.prefix_len:] = src.keys
                    v[i:i + 1, :, -row.prefix_len:] = src.values
            # Own the freshly allocated tensors directly. Calling update
            # would concatenate against an empty tensor just to copy them.
            _install_gqa(batch.layers[layer], k, v)
        else:
            template = next(cache for cache in resident if cache is not None)
            conv = template.get_conv_state(layer)
            recurrence = template.get_recurrent_state(layer)
            batch_conv = conv.new_zeros(len(rows), *conv.shape[1:])
            batch_recurrence = recurrence.new_zeros(len(rows), *recurrence.shape[1:])
            for i, cache in enumerate(resident):
                if cache is not None:
                    batch_conv[i:i + 1] = cache.get_conv_state(layer)
                    batch_recurrence[i:i + 1] = cache.get_recurrent_state(layer)
            # Call the ordinary layer's updater to initialize state without
            # treating the gathered convolution history as new query tokens.
            batch.layers[layer].update_conv_state(batch_conv)
            batch.update_recurrent_state(batch_recurrence, layer)
    return batch


def _install_gqa(layer: Any, key: torch.Tensor, value: torch.Tensor) -> None:
    # DynamicLayer.lazy_initialization creates empty tensors intended for its
    # next concatenation. The frontier already owns both populated tensors.
    layer.device, layer.is_initialized = key.device, True
    layer.keys, layer.values = key, value


def _singleton_cache(config: Any, resident: DynamicCache | None) -> DynamicCache:
    """Give the forward a private cache shell without copying its full prefix."""
    lane = DynamicCache(config=config)
    if resident is not None:
        for layer, kind in enumerate(config.layer_types):
            if kind == "full_attention":
                src = resident.layers[layer]
                # The pinned HF DynamicLayer.update reads these tensors and
                # rebinds keys/values to fresh torch.cat results. No writes to
                # the borrowed prefix can reach the resident cache.
                _install_gqa(lane.layers[layer], src.keys, src.values)
            else:
                # DeltaNet updates its conv and recurrent buffers in place.
                # HF initializes and copies these fixed-size states privately.
                lane.update_conv_state(resident.get_conv_state(layer), layer)
                lane.update_recurrent_state(resident.get_recurrent_state(layer), layer)
    return lane


def _scatter_cache(
    config: Any, batch: DynamicCache, index: int, prefix_start: int, end: int,
) -> DynamicCache:
    lane = DynamicCache(config=config)
    for layer, kind in enumerate(config.layer_types):
        if kind == "full_attention":
            src, dst = batch.layers[layer], lane.layers[layer]
            key = src.keys[index:index + 1, :, prefix_start:end, :].clone(memory_format=torch.contiguous_format)
            value = src.values[index:index + 1, :, prefix_start:end, :].clone(memory_format=torch.contiguous_format)
            _install_gqa(dst, key, value)
        else:
            # Both updaters copy into private per-slot state. No view of the
            # shared model's mutable batch tensors can escape the forward.
            lane.update_conv_state(batch.get_conv_state(layer)[index:index + 1], layer)
            lane.update_recurrent_state(batch.get_recurrent_state(layer)[index:index + 1], layer)
    return lane


def validate_forward_row(engine: Any, row: FrontierForward, *, allow_empty_query=False) -> None:
    """Check a resident before submission so a bad lane cannot fail its peers."""
    backbone = unwrap_text_backbone(engine.model)
    config = backbone.config
    weight = backbone.embed_tokens.weight
    if (not row.token_ids and not allow_empty_query) or len(row.token_ids) != len(row.banks):
        raise ValueError("each Qwen frontier row needs a nonempty token stream and one bank per token")
    if row.rope_deltas is not None and any(delta is not None for delta in row.rope_deltas):
        raise ValueError("Qwen frontier batches accept text RoPE, not multimodal RoPE deltas")
    if any(not 0 <= layer < len(config.layer_types) for layer in row.capture_layers):
        raise ValueError("Qwen frontier capture layer is out of range")
    steered = engine._steered_bank_keys() if hasattr(engine, "_steered_bank_keys") else engine.cartridges
    for token, bank in zip(row.token_ids, row.banks, strict=True):
        if not 0 <= token < config.vocab_size:
            raise ValueError("Qwen frontier token is outside the checkpoint vocabulary")
        if bank != "Base" and bank not in steered:
            raise ValueError(f"Qwen frontier row bank {bank!r} is not physically mounted")

    cache = row.past_key_values
    if row.prefix_len < 0 or (cache is None) != (row.prefix_len == 0):
        raise ValueError("Qwen frontier row cache and logical prefix length disagree")
    if cache is None:
        return
    if type(cache) is not DynamicCache or cache.offloading or len(cache.layers) != len(config.layer_types):
        raise ValueError("Qwen frontier row requires an unpadded, resident dynamic cache")
    for i, kind in enumerate(config.layer_types):
        if kind == "full_attention":
            layer = cache.layers[i]
            k, v = getattr(layer, "keys", None), getattr(layer, "values", None)
            shape = (1, config.num_key_value_heads, row.prefix_len, config.head_dim)
            if any(not isinstance(t, torch.Tensor) or t.shape != shape or t.device != weight.device
                   or t.dtype != weight.dtype or t.layout != torch.strided for t in (k, v)):
                raise ValueError(f"Qwen frontier layer {i} KV does not match the logical prefix")
        else:
            conv, recurrent = cache.get_conv_state(i), cache.get_recurrent_state(i)
            conv_dim = 2 * config.linear_key_head_dim * config.linear_num_key_heads + (
                config.linear_value_head_dim * config.linear_num_value_heads
            )
            if (not isinstance(conv, torch.Tensor) or conv.dtype != weight.dtype or conv.device != weight.device
                    or conv.layout != torch.strided or conv.shape != (1, conv_dim, config.linear_conv_kernel_dim)
                    or not isinstance(recurrent, torch.Tensor) or recurrent.device != weight.device
                    or recurrent.dtype != torch.float32 or recurrent.layout != torch.strided
                    or recurrent.shape != (
                        1, config.linear_num_value_heads, config.linear_key_head_dim, config.linear_value_head_dim
                    )):
                raise ValueError(f"Qwen frontier layer {i} is missing single-lane DeltaNet state")


def _restore_bank(engine: Any, saved_bank: str) -> None:
    if not getattr(engine, "_worker_poisoned", False):
        engine._mount_bank(saved_bank if saved_bank != "Uninitialized" else "Base")


@contextmanager
def _restore_worker(engine: Any):
    handlers = ExitStack()
    try:
        yield handlers
    finally:
        try:
            handlers.close()
        except BaseException as exc:
            engine._worker_poisoned = True
            engine._worker_poison_reason = f"frontier model restoration failed: {exc}"
            raise FrontierWorkerError(f"worker_poisoned: {engine._worker_poison_reason}") from exc


@contextmanager
def frontier_model_session(engine: Any):
    """Hold a known physical bank across successive forwards in one batch RPC."""
    if getattr(engine, "_frontier_staged_banks", None) is not None:
        raise ValueError("nested Qwen frontier model session")
    with _restore_worker(engine) as cleanup:
        cleanup.callback(_restore_bank, engine, engine.active_bank)
        engine._frontier_staged_banks = {}
        cleanup.callback(delattr, engine, "_frontier_staged_banks")
        yield


@contextmanager
def _model_scope(engine: Any):
    """Uninstall every forward-local hook, even on failure."""
    if getattr(engine, "_in_mux_scope", False):
        raise ValueError("cannot nest Qwen frontier batching inside an existing mux")
    with _restore_worker(engine) as handlers:
        handlers.callback(engine._write_model_rope_deltas, engine._read_model_rope_deltas())
        if getattr(engine, "_frontier_staged_banks", None) is None:
            handlers.callback(_restore_bank, engine, engine.active_bank)
        engine._write_model_rope_deltas(None)
        yield handlers


def _positions(rows: Sequence[FrontierForward], device: Any, pad_id: int, backbone: Any):
    lengths = tuple(len(row.token_ids) for row in rows)
    past_width, width = max(row.prefix_len for row in rows), max(lengths)
    # Upload one small metadata tensor, without a host-side wait each time
    # the GPU takes a [B, 1] decode step.
    shape_data = torch.tensor([
        [row.prefix_len, n, *row.token_ids, *([pad_id] * (width - n))]
        for row, n in zip(rows, lengths, strict=True)
    ], dtype=torch.long).to(device, non_blocking=True)
    prefixes, lengths_gpu = shape_data[:, 0], shape_data[:, 1]
    token_ids = shape_data[:, 2:].contiguous()
    mask = position_ids = real = None
    if any(row.prefix_len != past_width for row in rows) or any(n != width for n in lengths):
        # Cached keys are right-aligned, unlike queries. The real key positions
        # still form one uninterrupted interval for each lane's logical prefix.
        q_cols = torch.arange(width, device=device)
        real = q_cols[None, :] < lengths_gpu[:, None]
        past_valid = torch.arange(past_width, device=device)[None, :] >= (past_width - prefixes[:, None])
        valid_keys = torch.cat((past_valid, real), dim=1)
        backend = backbone.config._attn_implementation
        if backend == "flash_attention_2":
            # HF's native FA2 varlen route unpads by this 2-D key mask.
            # In warm attention it takes exactly the last query_width columns
            # for Q; there is no requirement that pads be on the left of that
            # slice. Cold Q/K use the same mask, and [B,1] has all queries live.
            full = valid_keys
        else:
            causal = torch.arange(past_width + width, device=device)[None, :] <= past_width + q_cols[:, None]
            allowed = valid_keys[:, None, None, :] & causal[None, None, :, :]
            if backend == "eager":
                dtype = backbone.embed_tokens.weight.dtype
                full = torch.zeros_like(allowed, dtype=dtype).masked_fill_(~allowed, torch.finfo(dtype).min)
            else:
                full = allowed
        # DeltaNet needs the local query mask, not a full attention mask.
        # Avoid HF mask preprocessing's padding reduction for SDPA/eager.
        mask = {
            "full_attention": full,
            "linear_attention": real if any(n != width for n in lengths) else None,
        }
        position_ids = (prefixes[:, None] + q_cols[None, :]).masked_fill(~real, 0)
    return token_ids, mask, position_ids, real, lengths, lengths_gpu


def _delta_hooks(backbone, mask, cleanup):
    def no_delta_on_padding(_module, _args, out):
        # Input zeroing alone leaves sigmoid(beta) and softplus(dt) nonzero.
        # Set beta and the log-decay g to exactly zero on physical padding.
        return out.masked_fill(~mask[..., None], float("-inf"))

    for layer, kind in zip(backbone.layers, backbone.config.layer_types, strict=True):
        if kind == "linear_attention":
            for proj in (layer.linear_attn.in_proj_a, layer.linear_attn.in_proj_b):
                cleanup.callback(proj.register_forward_hook(no_delta_on_padding).remove)


def _mount_recurrent_rows(
    engine: Any,
    bank_rows: Sequence[Sequence[str]],
    width: int,
    device: Any,
    cleanup: ExitStack,
    *,
    ragged: bool,
) -> bool:
    bank_to_col = getattr(engine, "_recurrent_bank_to_col", None)
    if not bank_to_col:
        return False
    if not width:
        return True
    unique_banks = {bank for row in bank_rows for bank in row}
    if not ragged and len(unique_banks) <= 1:
        return True
    pad_col = getattr(engine, "_recurrent_pad_col", None)
    present: set[int] = set()
    grid: list[list[int]] = []
    for bank_row in bank_rows:
        cols = [bank_to_col.get(bank, 0) for bank in bank_row]
        present.update(cols)
        pad_n = width - len(cols)
        if pad_n > 0:
            if pad_col is None:
                raise RuntimeError("ragged Qwen frontier forward missing recurrent pad column")
            cols.extend([pad_col] * pad_n)
            present.add(pad_col)
        grid.append(cols)
    route_ids = torch.tensor(grid, dtype=torch.long).to(device, non_blocking=True)
    cleanup.callback(setattr, engine, "_recurrent_routing_override", getattr(engine, "_recurrent_routing_override", None))
    engine._recurrent_routing_override = (route_ids, frozenset(present))
    return True


def _ragged_hooks(
    backbone: Any, real: torch.Tensor | None, lengths: tuple[int, ...], lengths_gpu: torch.Tensor,
    cleanup: ExitStack, *, use_delta_hooks: bool = True,
) -> None:
    if real is None or all(n == real.shape[1] for n in lengths):
        return

    if use_delta_hooks:
        _delta_hooks(backbone, real, cleanup)

    lane_ids = torch.arange(len(lengths), device=real.device)
    tips = lengths_gpu - 1

    def select_logits_tips(_module, _args, out):
        # Do not materialize [B, T, vocab] on the warm prefill path. The
        # caller's ordinary LM head sees only each lane's last real token.
        out.last_hidden_state = out.last_hidden_state[lane_ids, tips].unsqueeze(1)

    cleanup.callback(backbone.register_forward_hook(select_logits_tips).remove)


def _capture_hooks(backbone: Any, rows: Sequence[FrontierForward], lengths_gpu: torch.Tensor, cleanup: ExitStack):
    physical_rows = []
    for layer in sorted({layer for row in rows for layer in row.capture_layers}):
        lanes = [i for i, row in enumerate(rows) if layer in row.capture_layers]
        lane_ids = torch.tensor(lanes, dtype=torch.long).to(lengths_gpu.device, non_blocking=True)
        tips = lengths_gpu.index_select(0, lane_ids) - 1

        def record(_module, args, kwargs, out, lid=layer, lanes=lanes, lane_ids=lane_ids, tips=tips):
            normalized = out[0] if isinstance(out, tuple) else out
            physical_rows.append((lid, "pre_mlp", lanes, normalized[lane_ids, tips]))
            want_residual = [i for i in lanes if rows[i].capture_residual]
            if want_residual:
                residual = args[0] if args else kwargs.get("hidden_states", kwargs.get("x"))
                if residual is None:
                    raise RuntimeError(f"no pre-RMSNorm residual in Qwen frontier layer {lid}")
                physical_rows.append((lid, "residual", lanes, residual[lane_ids, tips]))

        cleanup.callback(backbone.layers[layer].post_attention_layernorm.register_forward_hook(
            record, with_kwargs=True
        ).remove)
    return physical_rows


def _materialize_captures(rows: Sequence[FrontierForward], physical_rows) -> list[Captures]:
    captures: list[Captures] = [{} for _ in rows]
    if physical_rows:
        # A single host transfer after the forward, not one GPU barrier for
        # every RMSNorm site.
        values = iter(torch.cat([t for _, _, _, t in physical_rows]).float().cpu().tolist())
        for layer, site, lanes, _ in physical_rows:
            for i in lanes:
                row = next(values)
                if site != "residual" or rows[i].capture_residual:
                    captures[i].setdefault(str(layer), {})[site] = row
    return captures


@torch.no_grad()
def forward_slot_batch(engine: Any, rows: Sequence[FrontierForward]) -> list[FrontierForwardResult]:
    """Run exactly one model forward and return private results, without committing any slot."""
    if not rows:
        return []
    if not frontier_batch_supported(engine):
        raise ValueError("Qwen model does not support text frontier batching")
    backbone = unwrap_text_backbone(engine.model)
    config = backbone.config
    for row in rows:
        validate_forward_row(engine, row)
    dev = engine.device
    inp, mask, position_ids, real, lengths, lengths_gpu = _positions(rows, dev, _resolve_pad_token_id(engine), backbone)
    singleton = len(rows) == 1
    cache = (_singleton_cache(config, rows[0].past_key_values) if singleton
             else _gather_cache(config, rows, lengths, lengths_gpu))

    with _model_scope(engine) as cleanup:
        bank_rows = [row.banks for row in rows]
        mount_position_banks(engine, backbone, bank_rows, inp.shape[1], cleanup)
        recurrent_routed = _mount_recurrent_rows(
            engine, bank_rows, inp.shape[1], dev, cleanup, ragged=any(n != inp.shape[1] for n in lengths),
        )
        _ragged_hooks(backbone, real, lengths, lengths_gpu, cleanup, use_delta_hooks=not recurrent_routed)
        captured_rows = _capture_hooks(backbone, rows, lengths_gpu, cleanup)
        output = engine.model(
            input_ids=inp, attention_mask=mask, position_ids=position_ids,
            cache=cache, use_cache=True, logits_to_keep=1,
        )
        rope = engine._read_model_rope_deltas()

    if rope is not None and any(delta is not None for delta in rope):
        raise ValueError("Qwen frontier text forward unexpectedly produced multimodal RoPE deltas")
    captures = _materialize_captures(rows, captured_rows)
    if singleton:
        # The unpadded shell now owns every updated layer. No second copy.
        return [FrontierForwardResult(output.cache, output.logits[0, -1].detach().clone(), rope, captures[0], 1)]
    past_width = max(row.prefix_len for row in rows)
    return [
        FrontierForwardResult(
            _scatter_cache(config, output.cache, i, past_width - row.prefix_len, past_width + lengths[i]),
            output.logits[i, -1].detach().clone(), rope, captures[i], len(rows),
        )
        for i, row in enumerate(rows)
    ]


@contextmanager
def resident_raw_cache(engine, spans):
    """Gather once, then keep the hybrid cache private through preparation and decode."""
    rows = [span.row for span in spans]
    backbone = unwrap_text_backbone(engine.model)
    config = backbone.config
    device = engine.device
    pad = _resolve_pad_token_id(engine)
    lengths = tuple(len(r.token_ids) for r in rows)
    prefix = torch.tensor([r.prefix_len for r in rows], device=device)
    past = max(r.prefix_len for r in rows)
    width = max(lengths)
    size = len(rows)
    n = torch.tensor(lengths, device=device)
    cache = (_singleton_cache(config, rows[0].past_key_values) if size == 1
             else _gather_cache(config, rows, lengths, n))
    with _model_scope(engine) as cleanup:
        bank_rows = [r.banks for r in rows]
        decode_banks = [span.bank for span in spans]
        switch = mount_position_banks(engine, backbone, bank_rows, width, cleanup,
                                      decode_banks=decode_banks)
        if width:
            inp, mask, pos, real, _, _ = _positions(rows, device, pad, backbone)
            with ExitStack() as prep_hooks:
                recurrent_prep = _mount_recurrent_rows(
                    engine, bank_rows, width, device, prep_hooks, ragged=min(lengths) != width,
                )
                _ragged_hooks(backbone, real, lengths, n, prep_hooks, use_delta_hooks=not recurrent_prep)
                if size > 1:
                    cache.freeze_inactive_rows(lengths)
                prep = engine.model(input_ids=inp, attention_mask=mask, position_ids=pos,
                                    cache=cache, use_cache=True, logits_to_keep=1)
            for i, span in enumerate(spans):
                if lengths[i]:
                    span.slot.last_logits = prep.logits[i, -1]
                    span.slot.last_captured_layers = {}
            if min(lengths) != width:
                # Shift each completed prompt to the right once. Subsequent
                # consuming steps always append at its contiguous right edge.
                cols = torch.arange(past + width, device=device)[None, :] - (width - n[:, None])
                for layer, kind in zip(cache.layers, config.layer_types, strict=True):
                    if kind == "full_attention":
                        for name in ("keys", "values"):
                            t = getattr(layer, name)
                            ix = cols.clamp_min(0)[:, None, :, None].expand_as(t)
                            setattr(layer, name, t.gather(2, ix))
        if switch:
            switch()
        logits = torch.stack([span.slot.last_logits for span in spans])
        start = [past + width - row.prefix_len - length for row, length in zip(rows, lengths, strict=True)]
        pos = (prefix + n)[:, None]
        cols = torch.arange(past + width, device=device)
        valid = cols[None, :] >= past + width - pos
        limit = past + width + max(span.budget for span in spans)
        valid_columns = _SpanColumns(valid.unsqueeze(-1), limit)
        for i, kind in enumerate(config.layer_types):
            if kind == "full_attention":
                cache.layers[i] = _SpanAttentionLayer(cache.layers[i], limit)
        recurrent_bank_to_col = getattr(engine, "_recurrent_bank_to_col", None)
        recurrent_pad_col = getattr(engine, "_recurrent_pad_col", None)
        use_recurrent_decode = bool(recurrent_bank_to_col) and size > 1
        decode_base_route = decode_pad_route = decode_step_route = None
        decode_present_live: frozenset[int] = frozenset()
        decode_present_all: frozenset[int] = frozenset()
        if size > 1:
            if use_recurrent_decode:
                assert recurrent_pad_col is not None
                decode_cols = [recurrent_bank_to_col.get(bank, 0) for bank in decode_banks]
                decode_base_route = torch.tensor([[c] for c in decode_cols], dtype=torch.long, device=device)
                decode_pad_route = torch.full_like(decode_base_route, recurrent_pad_col)
                decode_step_route = decode_base_route.clone()
                decode_present_live = frozenset(decode_cols)
                decode_present_all = frozenset((*decode_cols, recurrent_pad_col))
                cleanup.callback(
                    setattr, engine, "_recurrent_routing_override", getattr(engine, "_recurrent_routing_override", None)
                )
            else:
                real_step = torch.ones((size, 1), device=device, dtype=torch.bool)
                _delta_hooks(backbone, real_step, cleanup)
        consumed = [0] * size

        def forward(tokens):
            nonlocal logits
            active = [tid is not None for tid in tokens]
            inp = torch.tensor([[pad if tid is None else tid] for tid in tokens], device=device)
            live = torch.tensor(active, device=device)[:, None]
            if size > 1:
                if use_recurrent_decode:
                    if all(active):
                        engine._recurrent_routing_override = (decode_base_route, decode_present_live)
                    else:
                        torch.where(live, decode_base_route, decode_pad_route, out=decode_step_route)
                        engine._recurrent_routing_override = (decode_step_route, decode_present_all)
                else:
                    real_step.copy_(live)
                cache._ragged = not all(active)
                cache._lane_lengths = live[:, 0].long()
                cache._query_width = 1
            valid = valid_columns.append(live.unsqueeze(-1)).squeeze(-1)
            backend = config._attn_implementation
            full = valid if backend == "flash_attention_2" else valid[:, None, None, :]
            if backend == "eager":
                dtype = backbone.embed_tokens.weight.dtype
                full = torch.zeros_like(full, dtype=dtype).masked_fill_(~full, torch.finfo(dtype).min)
            masks = {"full_attention": full, "linear_attention": None if all(active) else live}
            if size > 1:
                cache.freeze_inactive_rows(active)
            out = engine.model(input_ids=inp, attention_mask=masks, position_ids=pos.masked_fill(~live, 0),
                               cache=cache, use_cache=True, logits_to_keep=1)
            logits = torch.where(live, out.logits[:, -1], logits)
            pos.add_(live)
            for i, tid in enumerate(tokens):
                if tid is not None:
                    consumed[i] += 1
                    spans[i].slot.record_tokens([tid], spans[i].bank)
            return logits

        yield logits, forward
        rope = engine._read_model_rope_deltas()
        if rope is not None and any(delta is not None for delta in rope):
            raise ValueError("Qwen frontier text forward unexpectedly produced multimodal RoPE deltas")
        for i, span in enumerate(spans):
            if span.commit:
                slot = span.slot
                private_singleton = size == 1 and (width or consumed[i] or not span.forked)
                if private_singleton:
                    # The next ordinary scalar append must use HF's unbounded
                    # DynamicLayer, even if this request exhausted its budget.
                    for j, layer in enumerate(cache.layers):
                        if isinstance(layer, _SpanAttentionLayer):
                            cache.layers[j] = DynamicLayer()
                            _install_gqa(cache.layers[j], layer.keys, layer.values)
                    slot.past_key_values = cache
                else:
                    slot.past_key_values = _scatter_cache(config, cache, i, start[i], past + width + consumed[i])
                slot.last_logits = logits[i].detach().clone()
                slot.last_logits_bank = span.bank
                slot.rope_deltas = rope
                if consumed[i]:
                    slot.last_captured_layers = {}
