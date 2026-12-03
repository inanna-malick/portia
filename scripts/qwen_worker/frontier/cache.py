"""Physical Qwen3.5 text forwards for a compact frontier of live named slots."""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import cache
from typing import Any

import torch
from transformers.cache_utils import DynamicCache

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

class _RaggedHybridCache(DynamicCache):
    """A forward-local DynamicCache. The resident caches never own pad positions."""

    def __init__(self, config: Any, lengths: tuple[int, ...], lane_lengths: torch.Tensor) -> None:
        super().__init__(config=config)
        self._lane_lengths = lane_lengths
        self._query_width = max(lengths)
        self._ragged = any(n != self._query_width for n in lengths)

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


def validate_forward_row(engine: Any, row: FrontierForward) -> None:
    """Check a resident before submission so a bad lane cannot fail its peers."""
    config = unwrap_text_backbone(engine.model).config
    if not row.token_ids or len(row.token_ids) != len(row.banks):
        raise ValueError("each Qwen frontier row needs a nonempty token stream and one bank per token")
    if row.rope_deltas is not None and any(delta is not None for delta in row.rope_deltas):
        raise ValueError("Qwen frontier batches accept text RoPE, not multimodal RoPE deltas")
    if any(not 0 <= layer < len(config.layer_types) for layer in row.capture_layers):
        raise ValueError("Qwen frontier capture layer is out of range")
    for token, bank in zip(row.token_ids, row.banks, strict=True):
        if not 0 <= token < config.vocab_size:
            raise ValueError("Qwen frontier token is outside the checkpoint vocabulary")
        if bank != "Base" and bank not in engine.cartridges:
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
            if k is None or v is None or k.shape != shape or v.shape != shape:
                raise ValueError(f"Qwen frontier layer {i} KV does not match the logical prefix")
        else:
            conv, recurrent = cache.get_conv_state(i), cache.get_recurrent_state(i)
            conv_dim = 2 * config.linear_key_head_dim * config.linear_num_key_heads + (
                config.linear_value_head_dim * config.linear_num_value_heads
            )
            if (conv is None or conv.shape != (1, conv_dim, config.linear_conv_kernel_dim)
                    or recurrent is None or recurrent.shape != (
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


def _ragged_hooks(
    backbone: Any, real: torch.Tensor | None, lengths: tuple[int, ...], lengths_gpu: torch.Tensor,
    cleanup: ExitStack,
) -> None:
    if real is None or all(n == real.shape[1] for n in lengths):
        return

    def no_delta_on_padding(_module, _args, out):
        # Input zeroing alone leaves sigmoid(beta) and softplus(dt) nonzero.
        # Set beta and the log-decay g to exactly zero on physical padding.
        return out.masked_fill(~real[..., None], float("-inf"))

    for layer, kind in zip(backbone.layers, backbone.config.layer_types, strict=True):
        if kind == "linear_attention":
            for proj in (layer.linear_attn.in_proj_a, layer.linear_attn.in_proj_b):
                cleanup.callback(proj.register_forward_hook(no_delta_on_padding).remove)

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
        mount_position_banks(engine, backbone, [row.banks for row in rows], inp.shape[1], cleanup)
        _ragged_hooks(backbone, real, lengths, lengths_gpu, cleanup)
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
