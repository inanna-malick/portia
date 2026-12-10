"""Memory-mapped and GPU-pinned lazy `NVFP4` / `MXFP8` routed-expert execution
(`MmapLazyCompressedExperts`) for running `26.4B` `Inkling-2-Mini` checkpoints on `< 62 GiB` VRAM cards.

Skips `49.1 GiB` eager BF16 expert expansion during `from_pretrained`, pins compressed expert slabs
in visit-frequency order (`L06..L17` Core Loop -> non-loop `NVFP4` -> `MXFP8`) down to
`PORTIA_PIN_VRAM_FLOOR_MB` (`4.5 GiB` default), runs zero-sync fused in-SRAM Triton `W4A16`/`W8A16` MoE
kernels (and 1-pass Triton gather-dequantization) on pinned layers, caches unpinned compressed CPU slabs for
single-`index_select` host gathers, and streams wide-prefill misses in `16`-expert tiles without BF16 LRU thrash.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import threading
from typing import Any, Iterator

from safetensors import safe_open
import torch
from torch import nn

from .inkling_loop_pass.triton_dequant import (
    can_use_triton_gather_dequant, triton_gather_dequant_mxfp8, triton_gather_dequant_nvfp4,
)
from .inkling_loop_pass.triton_fused_moe import try_triton_fused_pinned_moe_slice

_LAZY_LOAD_LOCK = threading.Lock()
E2M1_VALUES: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)

_EXPERT_SHARD_KEY_RE = re.compile(
    r"^(?:model\.(?:llm|language_model)\.|model\.)?layers\.(\d+)\.mlp\.experts\."
    r"(w13_weight|w13_weight_scale|w13_weight_amax|w13_weight_outer_scale_denominator|"
    r"w2_weight|w2_weight_scale|w2_weight_amax|w2_weight_outer_scale_denominator|"
    r"gate_up_proj|down_proj)$"
)

_VRAM_EAGER_THRESHOLD_BYTES: int = 62 * (1024**3)
_PIN_MIN_LAYER_FREE_VRAM_BYTES: int = int(4.5 * (1024**3))
_PIN_MIN_INITIAL_FREE_VRAM_BYTES: int = int(6.0 * (1024**3))
_PIN_SUB32G_TOTAL_VRAM_THRESHOLD_BYTES: int = 32 * (1024**3)
_DEFAULT_GPU_CACHE_MAX_MB: int = 8192
_DEFAULT_CPU_CACHE_MAX_MB: int = 512
_DEQUANT_EXPERT_TILE: int = 16
_BMM_TOKEN_CHUNK: int = 16


def _cuda_sm_major_for_dev(dev: torch.device) -> int:
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    major, _ = torch.cuda.get_device_capability(idx)
    return int(major)


def _query_device_vram_bytes(dev: torch.device) -> tuple[int, int] | None:
    """Return `(free_bytes, total_bytes)` for an active CUDA device, or `None` on non-CUDA devices."""
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    target: torch.device | int = dev if dev.index is not None else torch.cuda.current_device()
    free_b, total_b = torch.cuda.mem_get_info(target)
    return int(free_b), int(total_b)


def discover_safetensors_expert_index(checkpoint_dir: Path | str) -> dict[int, dict[str, tuple[Path, str]]]:
    """Scan `.safetensors` headers (or `model.safetensors.index.json`) in `checkpoint_dir` without reading tensor payloads."""
    root = Path(checkpoint_dir).resolve()
    if not root.is_dir():
        return {}

    index_file = root / "model.safetensors.index.json"
    by_layer: dict[int, dict[str, tuple[Path, str]]] = {}
    if index_file.is_file():
        raw_idx = json.loads(index_file.read_text(encoding="utf-8"))
        weight_map = raw_idx.get("weight_map")
        if isinstance(weight_map, dict):
            for key, rel_shard in weight_map.items():
                m = _EXPERT_SHARD_KEY_RE.match(str(key))
                if m is None:
                    continue
                shard_path = (root / str(rel_shard)).resolve()
                if shard_path.is_file():
                    by_layer.setdefault(int(m.group(1)), {})[m.group(2)] = (shard_path, str(key))
            if by_layer:
                return by_layer

    shard_files = sorted(p for p in root.glob("*.safetensors") if p.is_file())
    for shard_path in shard_files:
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            for key in sf.keys():
                m = _EXPERT_SHARD_KEY_RE.match(key)
                if m is not None:
                    by_layer.setdefault(int(m.group(1)), {})[m.group(2)] = (shard_path, key)
    return by_layer


def has_compressed_expert_shards(by_layer: dict[int, dict[str, tuple[Path, str]]]) -> bool:
    return any("w13_weight" in fields and "w13_weight_scale" in fields for fields in by_layer.values())


def should_enable_lazy_experts(checkpoint_dir: Path | str, *, device: str | torch.device) -> bool:
    """Decide whether to mount `MmapLazyCompressedExperts` (`PORTIA_LAZY_EXPERTS=1|0|auto`)."""
    env_raw = os.environ.get("PORTIA_LAZY_EXPERTS", "").strip().lower()
    if env_raw in ("0", "false", "no", "off"):
        return False
    by_layer = discover_safetensors_expert_index(checkpoint_dir)
    if not by_layer:
        return False
    if env_raw in ("1", "true", "yes", "on"):
        return True
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available() or not has_compressed_expert_shards(by_layer):
        return False
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return int(torch.cuda.get_device_properties(idx).total_memory) < _VRAM_EAGER_THRESHOLD_BYTES


def resolve_pin_vram_floor_bytes() -> int:
    """Resolve minimum free-VRAM floor (`PORTIA_PIN_VRAM_FLOOR_MB`, default `4.5 GiB`) preserved during slab pinning."""
    env_mb = os.environ.get("PORTIA_PIN_VRAM_FLOOR_MB", "").strip()
    return max(0, int(float(env_mb) * 1024 * 1024)) if env_mb else _PIN_MIN_LAYER_FREE_VRAM_BYTES


def should_cache_unpinned_slabs_on_cpu() -> bool:
    """Decide whether unpinned compressed layers cache `uint8`/`fp8` slabs in host RAM (`PORTIA_CACHE_UNPINNED_SLABS_CPU`)."""
    return os.environ.get("PORTIA_CACHE_UNPINNED_SLABS_CPU", "1").strip().lower() not in ("0", "false", "no", "off")


def should_pin_compressed_experts_on_gpu(device: str | torch.device, *, allow_cpu: bool = False) -> bool:
    """Decide whether to pin compressed `NVFP4` / `MXFP8` expert slabs on `device` (`PORTIA_PIN_COMPRESSED_GPU`)."""
    env_raw = os.environ.get("PORTIA_PIN_COMPRESSED_GPU", "").strip().lower()
    if env_raw in ("", "0", "false", "no", "off"):
        return False
    dev = torch.device(device)
    if env_raw in ("force", "always", "cpu"):
        return bool(torch.cuda.is_available()) if dev.type == "cuda" else True
    cpu_override = allow_cpu or os.environ.get("PORTIA_PIN_COMPRESSED_ALLOW_CPU", "").strip().lower() in ("1", "true", "yes", "on")
    if env_raw in ("1", "true", "yes", "on", "auto"):
        vram = _query_device_vram_bytes(dev)
        if vram is not None:
            headroom = _PIN_MIN_INITIAL_FREE_VRAM_BYTES - _PIN_MIN_LAYER_FREE_VRAM_BYTES
            return vram[0] >= resolve_pin_vram_floor_bytes() + headroom
        return bool(cpu_override and dev.type == "cpu")
    return False


def clamp_pinned_lazy_expert_cache_bytes(requested_bytes: int, device: str | torch.device) -> int:
    """Cap BF16 LRU budget on `< 32 GiB` GPUs after pinning compressed slabs so `>= floor` free VRAM remains."""
    req = max(0, int(requested_bytes))
    vram = _query_device_vram_bytes(torch.device(device))
    if vram is None:
        return req
    free_vram_after_pin, total_vram = vram
    if total_vram >= _PIN_SUB32G_TOTAL_VRAM_THRESHOLD_BYTES:
        return req
    return min(req, max(0, free_vram_after_pin - resolve_pin_vram_floor_bytes()))


def resolve_lazy_expert_cache_bytes(
    device: str | torch.device, *, cache_mb_override: float | None = None, pinned_on_gpu: bool = False
) -> int:
    """Resolve bounded LRU byte budget (`PORTIA_EXPERT_GPU_CACHE_MB` or VRAM-aware default)."""
    if cache_mb_override is not None:
        requested = max(0, int(float(cache_mb_override) * 1024 * 1024))
    else:
        env_mb = os.environ.get("PORTIA_EXPERT_GPU_CACHE_MB", "").strip()
        if env_mb:
            requested = max(0, int(float(env_mb) * 1024 * 1024))
        else:
            dev = torch.device(device)
            if dev.type == "cuda" and torch.cuda.is_available():
                idx = dev.index if dev.index is not None else torch.cuda.current_device()
                total_vram = int(torch.cuda.get_device_properties(idx).total_memory)
                headroom = total_vram - int(4.2 * (1024**3))
                requested = 0 if headroom <= 0 else min(_DEFAULT_GPU_CACHE_MAX_MB * 1024 * 1024, int(headroom * 0.75))
            else:
                requested = _DEFAULT_CPU_CACHE_MAX_MB * 1024 * 1024
    return clamp_pinned_lazy_expert_cache_bytes(requested, device) if pinned_on_gpu else requested


class LazyExpertLruCache:
    """Model-wide bounded byte-capacity LRU cache of dequantized `(gate_up_2d, down_2d)` expert pairs."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self.used_bytes: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0
        self._entries: OrderedDict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, int]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, layer_idx: int, expert_idx: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        key = (int(layer_idx), int(expert_idx))
        hit = self._entries.get(key)
        if hit is None:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return hit[0], hit[1]

    @staticmethod
    def _unalias(t: torch.Tensor, logical_bytes: int) -> torch.Tensor:
        if int(t.untyped_storage().nbytes()) > logical_bytes or not t.is_contiguous():
            return t.detach().clone()
        return t.detach()

    def _evict_to(self, limit_bytes: int) -> None:
        while self._entries and self.used_bytes > limit_bytes:
            _, (_, _, evicted_bytes) = self._entries.popitem(last=False)
            self.used_bytes -= evicted_bytes
            self.evictions += 1

    def put(self, layer_idx: int, expert_idx: int, gate_up: torch.Tensor, down: torch.Tensor) -> None:
        key = (int(layer_idx), int(expert_idx))
        old = self._entries.pop(key, None)
        if old is not None:
            self.used_bytes -= old[2]

        gu_logical = int(gate_up.numel() * gate_up.element_size())
        dn_logical = int(down.numel() * down.element_size())
        if self.max_bytes <= 0 or (gu_logical + dn_logical) > self.max_bytes:
            return

        gu_u = self._unalias(gate_up, gu_logical)
        dn_u = self._unalias(down, dn_logical)
        if gu_logical > 0 and gu_u.untyped_storage().data_ptr() == dn_u.untyped_storage().data_ptr():
            dn_u = dn_u.clone()

        entry_bytes = int(gu_u.untyped_storage().nbytes() + dn_u.untyped_storage().nbytes())
        if entry_bytes > self.max_bytes:
            return
        self._evict_to(self.max_bytes - entry_bytes)
        self._entries[key] = (gu_u, dn_u, entry_bytes)
        self.used_bytes += entry_bytes

    def invalidate(self, layer_idx: int, expert_idx: int) -> None:
        old = self._entries.pop((int(layer_idx), int(expert_idx)), None)
        if old is not None:
            self.used_bytes -= old[2]

    def clear(self) -> None:
        self._entries.clear()
        self.used_bytes = 0

    def set_max_bytes(self, max_bytes: int) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self._evict_to(self.max_bytes)


class MmapShardHandlePool:
    """Holds zero-copy CPU `safe_open` mmap handles and cached slice views across layers."""

    def __init__(self) -> None:
        self._handles: dict[Path, Any] = {}
        self._slices: dict[tuple[Path, str], Any] = {}

    def _open_handle(self, resolved: Path) -> Any:
        handle = self._handles.get(resolved)
        if handle is None:
            handle = safe_open(str(resolved), framework="pt", device="cpu")
            self._handles[resolved] = handle
        return handle

    def get_slice(self, shard_path: Path, key: str) -> Any:
        resolved = shard_path.resolve()
        ckey = (resolved, key)
        sl = self._slices.get(ckey)
        if sl is None:
            sl = self._open_handle(resolved).get_slice(key)
            self._slices[ckey] = sl
        return sl

    def get_tensor(self, shard_path: Path, key: str) -> torch.Tensor:
        return self._open_handle(shard_path.resolve()).get_tensor(key)

    def close(self) -> None:
        self._slices.clear()
        for h in self._handles.values():
            exit_fn = getattr(h, "__exit__", None)
            if callable(exit_fn):
                try:
                    exit_fn(None, None, None)
                except Exception:
                    pass
        self._handles.clear()


@dataclass(slots=True)
class _CompactActiveExpertsView:
    num_experts: int
    gate_up_proj: torch.Tensor
    down_proj: torch.Tensor
    _apply_gate: Any


def _deinterleave_w13_dim1(tensor_3d: torch.Tensor) -> torch.Tensor:
    """Exact match to `transformers.core_model_loading.Interleave(dim=1)` on `[M, 2*I, D]`."""
    m, two_i, d = (int(x) for x in tensor_3d.shape)
    return tensor_3d.reshape(m, two_i // 2, 2, d).transpose(1, 2).reshape(m, two_i, d).contiguous()


def _index_select_dim0(slab: torch.Tensor, idx_t: torch.Tensor) -> torch.Tensor:
    """Bit-preserving `dim=0` `index_select` supporting `float8_e4m3fn` across CPU and CUDA."""
    if slab.dtype == torch.float8_e4m3fn:
        return slab.view(torch.uint8).index_select(0, idx_t).view(torch.float8_e4m3fn)
    return slab.index_select(0, idx_t)


class MmapLazyCompressedExperts(nn.Module):
    """On-demand GPU dequantizing expert bank backed by pinned compressed slabs or zero-copy `.safetensors` mmap slices."""

    _is_portia_lazy_experts: bool = True

    def __init__(
        self, *, layer_idx: int, orig_experts: nn.Module, layer_fields: dict[str, tuple[Path, str]],
        shard_pool: MmapShardHandlePool, lru_cache: LazyExpertLruCache,
        target_device: str | torch.device, target_dtype: torch.dtype, pin_compressed: bool | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.num_experts = int(orig_experts.num_experts)
        self.hidden_dim = int(orig_experts.hidden_dim)
        self.intermediate_dim = int(orig_experts.intermediate_dim)
        self.act_fn = orig_experts.act_fn
        self._orig_apply_gate = orig_experts._apply_gate
        self._shard_pool = shard_pool
        self._layer_fields: dict[str, tuple[Path, str]] = dict(layer_fields)
        self._cache = lru_cache
        self.target_device = torch.device(target_device)
        self.target_dtype = target_dtype

        self._gate_up_overlays: dict[int, torch.Tensor] = {}
        self._down_overlays: dict[int, torch.Tensor] = {}
        self._pinned_w13 = self._pinned_w13_scale = self._pinned_w2 = self._pinned_w2_scale = None
        self._cpu_w13 = self._cpu_w13_scale = self._cpu_w2 = self._cpu_w2_scale = None
        self._w13_scale_field_key: str | None = None
        self._w2_scale_field_key: str | None = None
        self._raw_w13_amax = self._raw_w13_denom = self._raw_w2_amax = self._raw_w2_denom = None

        if "w13_weight" in self._layer_fields and "w13_weight_scale" in self._layer_fields:
            for req_key in ("w2_weight", "w2_weight_scale"):
                if req_key not in self._layer_fields:
                    raise KeyError(f"Layer {layer_idx} missing {req_key} in safetensors index")
            self._w13_field_key, self._w13_scale_field_key = "w13_weight", "w13_weight_scale"
            self._w2_field_key, self._w2_scale_field_key = "w2_weight", "w2_weight_scale"
            self._w13_needs_interleave = True
            if "w13_weight_amax" in self._layer_fields:
                self.compression_format = "nvfp4"
                self._raw_w13_amax = shard_pool.get_tensor(*self._layer_fields["w13_weight_amax"]).detach().cpu()
                self._raw_w13_denom = shard_pool.get_tensor(*self._layer_fields["w13_weight_outer_scale_denominator"]).detach().cpu()
                self._raw_w2_amax = shard_pool.get_tensor(*self._layer_fields["w2_weight_amax"]).detach().cpu()
                self._raw_w2_denom = shard_pool.get_tensor(*self._layer_fields["w2_weight_outer_scale_denominator"]).detach().cpu()
            else:
                self.compression_format = "mxfp8"
        else:
            self.compression_format = "dense"
            if "gate_up_proj" in self._layer_fields:
                self._w13_field_key, self._w13_needs_interleave = "gate_up_proj", False
            elif "w13_weight" in self._layer_fields:
                self._w13_field_key, self._w13_needs_interleave = "w13_weight", True
            else:
                raise KeyError(f"Layer {layer_idx} missing w13_weight / gate_up_proj in safetensors index")
            self._w2_field_key = "down_proj" if "down_proj" in self._layer_fields else "w2_weight"
            if self._w2_field_key not in self._layer_fields:
                raise KeyError(f"Layer {layer_idx} missing w2_weight / down_proj in safetensors index")

        want_pin = should_pin_compressed_experts_on_gpu(self.target_device) if pin_compressed is None else bool(pin_compressed)
        if want_pin and self.compression_format in ("nvfp4", "mxfp8"):
            self._try_pin_compressed_slabs()

        self._e2m1_byte_lut = self._e2m1_16_lut = self._fp8_to_dt_lut = self._u8_exp2_lut = None
        self._w13_factor = self._w2_factor = None
        self._rebuild_device_tables()

    @property
    def is_pinned(self) -> bool:
        return all(t is not None for t in (self._pinned_w13, self._pinned_w13_scale, self._pinned_w2, self._pinned_w2_scale))

    @property
    def pinned_bytes(self) -> int:
        if not self.is_pinned:
            return 0
        slabs = (self._pinned_w13, self._pinned_w13_scale, self._pinned_w2, self._pinned_w2_scale)
        return sum(int(t.numel() * t.element_size()) for t in slabs if t is not None)

    def _clear_pinned_slabs(self) -> None:
        self._pinned_w13 = self._pinned_w13_scale = self._pinned_w2 = self._pinned_w2_scale = None

    def _clear_cpu_slabs(self) -> None:
        self._cpu_w13 = self._cpu_w13_scale = self._cpu_w2 = self._cpu_w2_scale = None

    def _load_one_pinned_slab(self, field_key: str, dev: torch.device) -> torch.Tensor:
        cpu_t = self._shard_pool.get_tensor(*self._layer_fields[field_key])
        if dev.type == "cpu":
            return cpu_t.detach().contiguous()
        dev_t = cpu_t.to(device=dev, non_blocking=False).contiguous()
        del cpu_t
        return dev_t

    def _try_pin_compressed_slabs(self) -> bool:
        if self.compression_format not in ("nvfp4", "mxfp8"):
            return False
        dev = self.target_device
        vram = _query_device_vram_bytes(dev)
        if vram is not None and vram[0] <= resolve_pin_vram_floor_bytes():
            return False
        if dev.type == "cuda" and not torch.cuda.is_available():
            return False
        assert self._w13_scale_field_key is not None and self._w2_scale_field_key is not None
        try:
            w13 = self._load_one_pinned_slab(self._w13_field_key, dev)
            w13_s = self._load_one_pinned_slab(self._w13_scale_field_key, dev)
            w2 = self._load_one_pinned_slab(self._w2_field_key, dev)
            w2_s = self._load_one_pinned_slab(self._w2_scale_field_key, dev)
        except torch.cuda.OutOfMemoryError:
            self._clear_pinned_slabs()
            if dev.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            return False
        self._pinned_w13, self._pinned_w13_scale = w13, w13_s
        self._pinned_w2, self._pinned_w2_scale = w2, w2_s
        self._clear_cpu_slabs()
        return True

    def _resolve_unpinned_slice(self, field_key: str) -> Any:
        return self._shard_pool.get_slice(*self._layer_fields[field_key])

    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        return self._orig_apply_gate(gate_up)

    def _rebuild_device_tables(self) -> None:
        dev, dt = self.target_device, self.target_dtype
        if self.compression_format == "nvfp4":
            self._e2m1_16_lut = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=dev).contiguous()
            byte = torch.arange(256, device=dev)
            self._e2m1_byte_lut = torch.stack((self._e2m1_16_lut[byte & 0xF], self._e2m1_16_lut[byte >> 4]), dim=-1)
            self._fp8_to_dt_lut = torch.arange(256, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn).to(dt).float().contiguous()
            self._u8_exp2_lut = None
            assert self._raw_w13_amax is not None and self._raw_w13_denom is not None
            assert self._raw_w2_amax is not None and self._raw_w2_denom is not None
            # Match upstream `transformers` loader behavior where float32 amax/denominator are cast
            # to parameter `dtype` prior to `Inkling2LoopDequantizeExperts.convert` (`max_abs_diff == 0.0`).
            self._w13_factor = (self._raw_w13_amax.to(device=dev, dtype=dt).float() / self._raw_w13_denom.to(device=dev, dtype=dt).float()).contiguous()
            self._w2_factor = (self._raw_w2_amax.to(device=dev, dtype=dt).float() / self._raw_w2_denom.to(device=dev, dtype=dt).float()).contiguous()
        elif self.compression_format == "mxfp8":
            self._e2m1_16_lut = self._e2m1_byte_lut = self._w13_factor = self._w2_factor = None
            self._fp8_to_dt_lut = torch.arange(256, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn).to(dt).float().contiguous()
            self._u8_exp2_lut = torch.exp2(torch.arange(256, dtype=torch.uint8, device=dev).to(dt).float() - 127.0).contiguous()
        else:
            self._e2m1_16_lut = self._e2m1_byte_lut = self._fp8_to_dt_lut = self._u8_exp2_lut = None
            self._w13_factor = self._w2_factor = None

    def sync_device_and_dtype(self, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> None:
        new_dev = torch.device(device) if device is not None else self.target_device
        new_dt = dtype if dtype is not None else self.target_dtype
        if new_dev == self.target_device and new_dt == self.target_dtype:
            return
        dev_changed = new_dev != self.target_device
        was_pinned = self.is_pinned
        self.target_device = new_dev
        self.target_dtype = new_dt
        if dev_changed and was_pinned:
            vram = _query_device_vram_bytes(new_dev)
            can_move = new_dev.type == "cpu" or (vram is not None and vram[0] > resolve_pin_vram_floor_bytes())
            if can_move:
                try:
                    assert self._pinned_w13 is not None and self._pinned_w13_scale is not None
                    assert self._pinned_w2 is not None and self._pinned_w2_scale is not None
                    self._pinned_w13 = self._pinned_w13.to(device=new_dev).contiguous()
                    self._pinned_w13_scale = self._pinned_w13_scale.to(device=new_dev).contiguous()
                    self._pinned_w2 = self._pinned_w2.to(device=new_dev).contiguous()
                    self._pinned_w2_scale = self._pinned_w2_scale.to(device=new_dev).contiguous()
                except torch.cuda.OutOfMemoryError:
                    self._clear_pinned_slabs()
                    if new_dev.type == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()
            else:
                self._clear_pinned_slabs()
        self._rebuild_device_tables()
        for ov_map in (self._gate_up_overlays, self._down_overlays):
            for k, v in list(ov_map.items()):
                ov_map[k] = v.to(device=new_dev, dtype=new_dt).contiguous()
        self._cache.clear()

    def _can_run_pinned_zero_sync(self, device: torch.device) -> bool:
        return bool(
            self.is_pinned and self._pinned_w13 is not None and self._pinned_w2 is not None
            and self._pinned_w13.device == device and self._pinned_w2.device == device
        )

    def _decode_compressed_slabs(
        self, w_dev: torch.Tensor, s_dev: torch.Tensor, idx_t: torch.Tensor | None, *, is_down: bool
    ) -> torch.Tensor:
        dt = self.target_dtype
        m, rows = int(w_dev.shape[0]), int(w_dev.shape[1])
        if self.compression_format == "mxfp8":
            cols = int(w_dev.shape[2])
            block_scale = s_dev.to(dt).float()
            vals = w_dev.to(dt).float().view(*block_scale.shape, 32) * torch.exp2(block_scale - 127)[..., None]
            out = vals.reshape(m, rows, cols).to(dt)
        else:
            assert self._e2m1_byte_lut is not None and idx_t is not None
            cols = int(w_dev.shape[2]) * 2
            factor_full = self._w2_factor if is_down else self._w13_factor
            assert factor_full is not None
            factor_sub = factor_full.index_select(0, idx_t)
            codes = w_dev.to(torch.uint8).long()
            block_scale = s_dev.to(dt).float()
            vals = self._e2m1_byte_lut[codes].view(*block_scale.shape, 16) * block_scale[..., None]
            out = (vals * factor_sub[:, None, None, None]).reshape(m, rows, cols).to(dt)
        return _deinterleave_w13_dim1(out) if (not is_down and self._w13_needs_interleave) else out

    def _empty_proj(self, *, is_down: bool, device: torch.device) -> torch.Tensor:
        rows = self.hidden_dim if is_down else 2 * self.intermediate_dim
        cols = self.intermediate_dim if is_down else self.hidden_dim
        return torch.empty((0, rows, cols), dtype=self.target_dtype, device=device)

    def _dequantize_proj_tensor(self, idx_t: torch.Tensor, *, is_down: bool, device: torch.device, apply_overlays: bool = True) -> torch.Tensor:
        if device != self.target_device:
            self.sync_device_and_dtype(device=device)
        idx_1d = idx_t.reshape(-1)
        if idx_1d.device != device or idx_1d.dtype != torch.long:
            idx_1d = idx_1d.to(device=device, dtype=torch.long)
        m = int(idx_1d.numel())
        if m == 0:
            return self._empty_proj(is_down=is_down, device=device)
        use_triton = self.compression_format in ("nvfp4", "mxfp8") and can_use_triton_gather_dequant(device, self.target_dtype)
        max_batch = max(_DEQUANT_EXPERT_TILE, self.num_experts, _BMM_TOKEN_CHUNK * 8) if use_triton else _DEQUANT_EXPERT_TILE
        if m > max_batch:
            return torch.cat([
                self._dequantize_proj_tensor(idx_1d[i : i + max_batch], is_down=is_down, device=device, apply_overlays=apply_overlays)
                for i in range(0, m, max_batch)
            ], dim=0)
        pinned_w = self._pinned_w2 if is_down else self._pinned_w13
        pinned_s = self._pinned_w2_scale if is_down else self._pinned_w13_scale
        if pinned_w is None or pinned_s is None:
            raise RuntimeError("Pinned compressed slabs are not resident on target device")
        interleave = not is_down and self._w13_needs_interleave
        if self.compression_format == "nvfp4" and can_use_triton_gather_dequant(device, self.target_dtype):
            factor = self._w2_factor if is_down else self._w13_factor
            assert factor is not None and self._e2m1_16_lut is not None and self._fp8_to_dt_lut is not None
            out = triton_gather_dequant_nvfp4(pinned_w, pinned_s.view(torch.uint8), factor, self._e2m1_16_lut, self._fp8_to_dt_lut, idx_1d, out_dtype=self.target_dtype, interleave=interleave)
        elif self.compression_format == "mxfp8" and can_use_triton_gather_dequant(device, self.target_dtype):
            assert self._fp8_to_dt_lut is not None and self._u8_exp2_lut is not None
            out = triton_gather_dequant_mxfp8(pinned_w.view(torch.uint8), pinned_s, self._fp8_to_dt_lut, self._u8_exp2_lut, idx_1d, out_dtype=self.target_dtype, interleave=interleave)
        else:
            out = self._decode_compressed_slabs(_index_select_dim0(pinned_w, idx_1d), _index_select_dim0(pinned_s, idx_1d), idx_1d, is_down=is_down)
        if apply_overlays:
            overlays = self._down_overlays if is_down else self._gate_up_overlays
            for e_id, ov_w in overlays.items():
                ov_dev = ov_w if (ov_w.device == device and ov_w.dtype == out.dtype) else ov_w.to(device=device, dtype=out.dtype)
                out = torch.where((idx_1d == e_id)[:, None, None], ov_dev.unsqueeze(0), out)
        return out.contiguous()

    def _ensure_unpinned_cpu_proj_slabs(self, *, is_down: bool) -> tuple[torch.Tensor, torch.Tensor]:
        if is_down:
            if self._cpu_w2 is None or self._cpu_w2_scale is None:
                assert self._w2_scale_field_key is not None
                self._cpu_w2 = self._shard_pool.get_tensor(*self._layer_fields[self._w2_field_key]).detach().cpu().contiguous()
                self._cpu_w2_scale = self._shard_pool.get_tensor(*self._layer_fields[self._w2_scale_field_key]).detach().cpu().contiguous()
            return self._cpu_w2, self._cpu_w2_scale
        if self._cpu_w13 is None or self._cpu_w13_scale is None:
            assert self._w13_scale_field_key is not None
            self._cpu_w13 = self._shard_pool.get_tensor(*self._layer_fields[self._w13_field_key]).detach().cpu().contiguous()
            self._cpu_w13_scale = self._shard_pool.get_tensor(*self._layer_fields[self._w13_scale_field_key]).detach().cpu().contiguous()
        return self._cpu_w13, self._cpu_w13_scale

    def _dequantize_proj_batch(self, expert_ids: list[int], *, is_down: bool, device: torch.device) -> torch.Tensor:
        if device != self.target_device:
            self.sync_device_and_dtype(device=device)
        if self._can_run_pinned_zero_sync(device):
            return self._dequantize_proj_tensor(torch.tensor(expert_ids, dtype=torch.long, device=device), is_down=is_down, device=device, apply_overlays=False)
        if len(expert_ids) > _DEQUANT_EXPERT_TILE:
            return torch.cat([
                self._dequantize_proj_batch(expert_ids[i : i + _DEQUANT_EXPERT_TILE], is_down=is_down, device=device)
                for i in range(0, len(expert_ids), _DEQUANT_EXPERT_TILE)
            ], dim=0)
        if not expert_ids:
            return self._empty_proj(is_down=is_down, device=device)
        non_block = device.type == "cuda"
        if self.compression_format == "dense":
            w_slice = self._resolve_unpinned_slice(self._w2_field_key if is_down else self._w13_field_key)
            out = torch.stack([w_slice[e] for e in expert_ids], dim=0).to(device=device, dtype=self.target_dtype, non_blocking=non_block)
            return (_deinterleave_w13_dim1(out) if (not is_down and self._w13_needs_interleave) else out).contiguous()
        idx_t = torch.tensor(expert_ids, dtype=torch.long, device=device) if self.compression_format == "nvfp4" else None
        if not self.is_pinned and should_cache_unpinned_slabs_on_cpu():
            cpu_w, cpu_s = self._ensure_unpinned_cpu_proj_slabs(is_down=is_down)
            idx_cpu = torch.tensor(expert_ids, dtype=torch.long, device="cpu")
            w_dev = _index_select_dim0(cpu_w, idx_cpu).to(device=device, non_blocking=non_block)
            s_dev = _index_select_dim0(cpu_s, idx_cpu).to(device=device, non_blocking=non_block)
            return self._decode_compressed_slabs(w_dev, s_dev, idx_t, is_down=is_down).contiguous()
        w_slice = self._resolve_unpinned_slice(self._w2_field_key if is_down else self._w13_field_key)
        s_key = self._w2_scale_field_key if is_down else self._w13_scale_field_key
        assert s_key is not None
        s_slice = self._resolve_unpinned_slice(s_key)
        w_dev = torch.stack([w_slice[e] for e in expert_ids], dim=0).to(device=device, non_blocking=non_block)
        s_dev = torch.stack([s_slice[e] for e in expert_ids], dim=0).to(device=device, non_blocking=non_block)
        return self._decode_compressed_slabs(w_dev, s_dev, idx_t, is_down=is_down).contiguous()

    def _check_expert_idx(self, expert_idx: int) -> int:
        e = int(expert_idx)
        if not 0 <= e < self.num_experts:
            raise IndexError(f"expert_idx {e} out of bounds 0..{self.num_experts}")
        return e

    def _get_expert_proj(self, expert_idx: int, *, is_down: bool, include_overlay: bool) -> torch.Tensor:
        e = self._check_expert_idx(expert_idx)
        overlays = self._down_overlays if is_down else self._gate_up_overlays
        if include_overlay and e in overlays:
            return overlays[e]
        cached = self._cache.get(self.layer_idx, e)
        if cached is not None:
            return cached[1 if is_down else 0]
        return self._dequantize_proj_batch([e], is_down=is_down, device=self.target_device)[0]

    def get_expert_gate_up(self, expert_idx: int, *, include_overlay: bool = True) -> torch.Tensor:
        return self._get_expert_proj(expert_idx, is_down=False, include_overlay=include_overlay)

    def get_expert_down(self, expert_idx: int, *, include_overlay: bool = True) -> torch.Tensor:
        return self._get_expert_proj(expert_idx, is_down=True, include_overlay=include_overlay)

    def get_expert_gate_up_overlay(self, expert_idx: int) -> torch.Tensor | None:
        return self._gate_up_overlays.get(int(expert_idx))

    def get_expert_down_overlay(self, expert_idx: int) -> torch.Tensor | None:
        return self._down_overlays.get(int(expert_idx))

    def _set_expert_overlay(self, expert_idx: int, weight_2d: torch.Tensor | None, *, is_down: bool) -> None:
        e = self._check_expert_idx(expert_idx)
        self._cache.invalidate(self.layer_idx, e)
        overlays = self._down_overlays if is_down else self._gate_up_overlays
        if weight_2d is None:
            overlays.pop(e, None)
            return
        expected = (self.hidden_dim, self.intermediate_dim) if is_down else (2 * self.intermediate_dim, self.hidden_dim)
        label = "down" if is_down else "gate_up"
        if tuple(int(x) for x in weight_2d.shape) != expected:
            raise ValueError(f"{label} overlay shape {tuple(weight_2d.shape)} != expected {expected}")
        overlays[e] = weight_2d.detach().to(device=self.target_device, dtype=self.target_dtype).contiguous()

    def set_expert_gate_up_overlay(self, expert_idx: int, weight_2d: torch.Tensor | None) -> None:
        self._set_expert_overlay(expert_idx, weight_2d, is_down=False)

    def set_expert_down_overlay(self, expert_idx: int, weight_2d: torch.Tensor | None) -> None:
        self._set_expert_overlay(expert_idx, weight_2d, is_down=True)

    def clear_overlays(self) -> None:
        for e in set(self._gate_up_overlays) | set(self._down_overlays):
            self._cache.invalidate(self.layer_idx, e)
        self._gate_up_overlays.clear()
        self._down_overlays.clear()

    def _single_expert_dequant_bytes(self) -> int:
        return 3 * self.hidden_dim * self.intermediate_dim * int(self.target_dtype.itemsize)

    def _should_stream_bypass_lru(self, miss_count: int) -> bool:
        return miss_count > _DEQUANT_EXPERT_TILE and (
            self._cache.max_bytes <= 0 or (miss_count * self._single_expert_dequant_bytes()) > self._cache.max_bytes
        )

    def _probe_unique_experts(self, uniq_ids: list[int]) -> tuple[list[torch.Tensor | None], list[torch.Tensor | None], list[int], list[int]]:
        u = len(uniq_ids)
        gu_slots: list[torch.Tensor | None] = [None] * u
        dn_slots: list[torch.Tensor | None] = [None] * u
        miss_positions: list[int] = []
        miss_ids: list[int] = []
        for pos, e in enumerate(uniq_ids):
            ov_gu, ov_dn = self._gate_up_overlays.get(e), self._down_overlays.get(e)
            if ov_gu is not None and ov_dn is not None:
                gu_slots[pos], dn_slots[pos] = ov_gu, ov_dn
                continue
            cached = self._cache.get(self.layer_idx, e)
            if cached is not None:
                gu_slots[pos] = ov_gu if ov_gu is not None else cached[0]
                dn_slots[pos] = ov_dn if ov_dn is not None else cached[1]
                continue
            gu_slots[pos], dn_slots[pos] = ov_gu, ov_dn
            miss_positions.append(pos)
            miss_ids.append(e)
        return gu_slots, dn_slots, miss_positions, miss_ids

    def _fill_probed_misses(
        self, gu_slots: list[torch.Tensor | None], dn_slots: list[torch.Tensor | None],
        miss_positions: list[int], miss_ids: list[int], device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if miss_ids:
            multi_miss = len(miss_ids) > 1
            bypass_put = self._should_stream_bypass_lru(len(miss_ids))
            deq_gu = self._dequantize_proj_batch(miss_ids, is_down=False, device=device)
            deq_dn = self._dequantize_proj_batch(miss_ids, is_down=True, device=device)
            for m_idx, (pos, e) in enumerate(zip(miss_positions, miss_ids)):
                raw_gu = deq_gu[m_idx] if multi_miss else deq_gu.squeeze(0)
                raw_dn = deq_dn[m_idx] if multi_miss else deq_dn.squeeze(0)
                gu_e = raw_gu if bypass_put else raw_gu.clone()
                dn_e = raw_dn if bypass_put else raw_dn.clone()
                if not bypass_put and e not in self._gate_up_overlays and e not in self._down_overlays:
                    self._cache.put(self.layer_idx, e, gu_e, dn_e)
                gu_slots[pos] = self._gate_up_overlays.get(e, gu_e)
                dn_slots[pos] = self._down_overlays.get(e, dn_e)
            del deq_gu, deq_dn
        uniq_gu = torch.stack([t for t in gu_slots if t is not None], dim=0).contiguous()
        uniq_dn = torch.stack([t for t in dn_slots if t is not None], dim=0).contiguous()
        return uniq_gu, uniq_dn

    def _gather_unique_experts(self, uniq_ids: list[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if device != self.target_device:
            self.sync_device_and_dtype(device=device)
        gu_slots, dn_slots, miss_positions, miss_ids = self._probe_unique_experts(uniq_ids)
        return self._fill_probed_misses(gu_slots, dn_slots, miss_positions, miss_ids, device)

    def _can_use_grouped_mm(self, dev: torch.device, dt: torch.dtype) -> bool:
        elem_bytes = int(dt.itemsize)
        if not hasattr(torch, "_grouped_mm"):
            return False
        if (self.hidden_dim * elem_bytes) % 16 != 0 or (self.intermediate_dim * elem_bytes) % 16 != 0:
            return False
        if dev.type == "cuda":
            return dt in (torch.bfloat16, torch.float16) and _cuda_sm_major_for_dev(dev) >= 8
        return dt in (torch.bfloat16, torch.float32)

    def _accumulate_grouped_mm_tile(
        self, out_fp32: torch.Tensor, x_cast: torch.Tensor, flat_w: torch.Tensor, zero_f32: torch.Tensor,
        gu_tile: torch.Tensor, dn_tile: torch.Tensor, local_idx: torch.Tensor, in_tile: torch.Tensor, *, top_k: int,
    ) -> None:
        if gu_tile.data_ptr() % 16 != 0:
            gu_tile = gu_tile.clone()
        if dn_tile.data_ptr() % 16 != 0:
            dn_tile = dn_tile.clone()
        t_len = int(gu_tile.shape[0])
        local_key = torch.where(in_tile, local_idx, torch.full_like(local_idx, t_len))
        perm = torch.argsort(local_key)
        sorted_tok_ids = torch.div(perm, top_k, rounding_mode="floor")
        in_tile_sorted = in_tile.index_select(0, perm)
        counts = torch.histc(local_key.float(), bins=t_len + 1, min=0.0, max=float(t_len)).round()
        tile_offs = counts[:t_len].to(dtype=torch.int32).cumsum(0, dtype=torch.int32)
        x_sorted = x_cast.index_select(0, sorted_tok_ids)
        gu_sorted = torch._grouped_mm(x_sorted, gu_tile.transpose(-2, -1), offs=tile_offs)
        act_sorted = self._apply_gate(gu_sorted)
        dn_sorted = torch._grouped_mm(act_sorted.to(dn_tile.dtype), dn_tile.transpose(-2, -1), offs=tile_offs)
        w_sorted = (flat_w * in_tile.float()).index_select(0, perm).unsqueeze(-1)
        safe_dn = torch.where(in_tile_sorted.unsqueeze(-1), dn_sorted.float(), zero_f32)
        out_fp32.index_add_(0, sorted_tok_ids, safe_dn * w_sorted)

    def _forward_unpinned_streaming_tiles(
        self, x_2d: torch.Tensor, inv_flat: torch.Tensor, valid: torch.Tensor, flat_w_raw: torch.Tensor,
        uniq_list: list[int], hit_gu: list[torch.Tensor | None], hit_dn: list[torch.Tensor | None],
        *, top_k: int, out_dtype: torch.dtype,
    ) -> torch.Tensor:
        n_tokens, d_model = int(x_2d.shape[0]), int(x_2d.shape[1])
        dev, dt = x_2d.device, self.target_dtype
        use_gmm = self._can_use_grouped_mm(dev, dt)
        out_fp32 = torch.zeros((n_tokens, d_model), dtype=torch.float32, device=dev)
        flat_w = flat_w_raw.float()
        x_cast = x_2d.to(dtype=dt)
        zero_f32 = torch.zeros((), dtype=torch.float32, device=dev)
        u = len(uniq_list)
        for u0 in range(0, u, _DEQUANT_EXPERT_TILE):
            u1 = min(u, u0 + _DEQUANT_EXPERT_TILE)
            t_len = u1 - u0
            in_tile = valid & (inv_flat >= u0) & (inv_flat < u1)
            miss_rel = [j for j in range(t_len) if hit_gu[u0 + j] is None or hit_dn[u0 + j] is None]
            if len(miss_rel) == t_len and all(hit_gu[u0 + j] is None and hit_dn[u0 + j] is None for j in range(t_len)):
                gu_tile = self._dequantize_proj_batch(uniq_list[u0:u1], is_down=False, device=dev)
                dn_tile = self._dequantize_proj_batch(uniq_list[u0:u1], is_down=True, device=dev)
            else:
                m_eids = [uniq_list[u0 + j] for j in miss_rel]
                m_gu = self._dequantize_proj_batch(m_eids, is_down=False, device=dev) if m_eids else None
                m_dn = self._dequantize_proj_batch(m_eids, is_down=True, device=dev) if m_eids else None
                rel_map = {j: k for k, j in enumerate(miss_rel)}
                gu_tile = torch.stack([hit_gu[u0 + j] if hit_gu[u0 + j] is not None else m_gu[rel_map[j]] for j in range(t_len)], dim=0).contiguous()  # type: ignore[index]
                dn_tile = torch.stack([hit_dn[u0 + j] if hit_dn[u0 + j] is not None else m_dn[rel_map[j]] for j in range(t_len)], dim=0).contiguous()  # type: ignore[index]
                del m_gu, m_dn
            if use_gmm:
                self._accumulate_grouped_mm_tile(out_fp32, x_cast, flat_w, zero_f32, gu_tile, dn_tile, inv_flat - u0, in_tile, top_k=top_k)
            else:
                for j in range(t_len):
                    pos_e = torch.nonzero(in_tile & (inv_flat == (u0 + j)), as_tuple=False).reshape(-1)
                    if int(pos_e.numel()) == 0:
                        continue
                    tok_e = torch.div(pos_e, top_k, rounding_mode="floor")
                    gu_e = torch.mm(x_cast.index_select(0, tok_e), gu_tile[j].transpose(0, 1))
                    dn_e = torch.mm(self._apply_gate(gu_e).to(dn_tile.dtype), dn_tile[j].transpose(0, 1))
                    out_fp32.index_add_(0, tok_e, dn_e.float() * flat_w.index_select(0, pos_e).unsqueeze(-1))
            del gu_tile, dn_tile
        return out_fp32.to(dtype=out_dtype)

    def _forward_pinned_bmm_slice(
        self, x_slice: torch.Tensor, safe_idx_slice: torch.Tensor, valid_slice: torch.Tensor, w_slice: torch.Tensor, *, top_k: int, out_dtype: torch.dtype,
    ) -> torch.Tensor:
        fused = try_triton_fused_pinned_moe_slice(self, x_slice, safe_idx_slice, valid_slice, w_slice, top_k=top_k, out_dtype=out_dtype)
        if fused is not None:
            return fused
        n_tok, d_model = int(x_slice.shape[0]), int(x_slice.shape[1])
        dev = x_slice.device
        gu_w = self._dequantize_proj_tensor(safe_idx_slice, is_down=False, device=dev)
        if gu_w.data_ptr() % 16 != 0:
            gu_w = gu_w.clone()
        x_rep = x_slice.to(dtype=gu_w.dtype).unsqueeze(1).expand(n_tok, top_k, d_model).reshape(n_tok * top_k, 1, d_model)
        activated = self._apply_gate(torch.bmm(x_rep, gu_w.transpose(1, 2)).squeeze(1))
        del gu_w, x_rep
        dn_w = self._dequantize_proj_tensor(safe_idx_slice, is_down=True, device=dev)
        if dn_w.data_ptr() % 16 != 0:
            dn_w = dn_w.clone()
        down = torch.bmm(activated.to(dtype=dn_w.dtype).unsqueeze(1), dn_w.transpose(1, 2)).squeeze(1)
        del dn_w, activated
        flat_weights = w_slice.reshape(n_tok * top_k, 1).float() * valid_slice.unsqueeze(1).float()
        return (down.float() * flat_weights).view(n_tok, top_k, d_model).sum(dim=1).to(dtype=out_dtype)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        d_model = int(orig_shape[-1])
        x_2d = hidden_states.reshape(-1, d_model)
        n_tokens = int(x_2d.shape[0])
        top_k = int(top_k_index.shape[-1]) if top_k_index.ndim >= 2 else int(top_k_index.numel())
        if n_tokens == 0 or top_k == 0:
            return torch.zeros_like(hidden_states)
        dev = hidden_states.device
        if dev != self.target_device:
            self.sync_device_and_dtype(device=dev)
        flat_idx = top_k_index.reshape(-1).long()
        valid = (flat_idx >= 0) & (flat_idx < self.num_experts)
        safe_idx = flat_idx.clamp(0, self.num_experts - 1)
        flat_w_raw = top_k_weights.reshape(-1)

        if self._can_run_pinned_zero_sync(dev):
            if n_tokens <= _BMM_TOKEN_CHUNK:
                return self._forward_pinned_bmm_slice(x_2d, safe_idx, valid, flat_w_raw, top_k=top_k, out_dtype=hidden_states.dtype).reshape(orig_shape)
            if self._can_use_grouped_mm(dev, self.target_dtype):
                out_fp32 = torch.zeros((n_tokens, d_model), dtype=torch.float32, device=dev)
                flat_w, x_cast, zero_f32 = flat_w_raw.float(), x_2d.to(dtype=self.target_dtype), torch.zeros((), dtype=torch.float32, device=dev)
                for e0 in range(0, self.num_experts, _DEQUANT_EXPERT_TILE):
                    e1 = min(self.num_experts, e0 + _DEQUANT_EXPERT_TILE)
                    tile_ids = torch.arange(e0, e1, device=dev, dtype=torch.long)
                    gu_tile = self._dequantize_proj_tensor(tile_ids, is_down=False, device=dev)
                    dn_tile = self._dequantize_proj_tensor(tile_ids, is_down=True, device=dev)
                    self._accumulate_grouped_mm_tile(out_fp32, x_cast, flat_w, zero_f32, gu_tile, dn_tile, flat_idx - e0, valid & (flat_idx >= e0) & (flat_idx < e1), top_k=top_k)
                    del gu_tile, dn_tile
                return out_fp32.to(dtype=hidden_states.dtype).reshape(orig_shape)
            tok_step = max(1, _DEQUANT_EXPERT_TILE // max(1, top_k))
            p_chunks = [
                self._forward_pinned_bmm_slice(
                    x_2d[t0 : min(n_tokens, t0 + tok_step)], safe_idx[t0 * top_k : min(n_tokens, t0 + tok_step) * top_k],
                    valid[t0 * top_k : min(n_tokens, t0 + tok_step) * top_k], flat_w_raw[t0 * top_k : min(n_tokens, t0 + tok_step) * top_k],
                    top_k=top_k, out_dtype=hidden_states.dtype,
                )
                for t0 in range(0, n_tokens, tok_step)
            ]
            return torch.cat(p_chunks, dim=0).reshape(orig_shape)

        from .inkling_loop_pass import inkling_experts_bmm_forward, inkling_experts_grouped_mm_forward

        uniq_ids_t, inv_flat = torch.unique(safe_idx, sorted=True, return_inverse=True)
        uniq_list = [int(x) for x in uniq_ids_t.tolist()]
        gu_slots, dn_slots, miss_positions, miss_ids = self._probe_unique_experts(uniq_list)
        if self._should_stream_bypass_lru(len(miss_ids)):
            return self._forward_unpinned_streaming_tiles(
                x_2d, inv_flat, valid, flat_w_raw, uniq_list, gu_slots, dn_slots, top_k=top_k, out_dtype=hidden_states.dtype
            ).reshape(orig_shape)
        uniq_gu, uniq_dn = self._fill_probed_misses(gu_slots, dn_slots, miss_positions, miss_ids, dev)
        inv_2d = torch.where(valid, inv_flat, torch.full_like(inv_flat, -1)).reshape(n_tokens, top_k)
        view = _CompactActiveExpertsView(num_experts=len(uniq_list), gate_up_proj=uniq_gu, down_proj=uniq_dn, _apply_gate=self._apply_gate)
        w_2d = top_k_weights.reshape(n_tokens, top_k)
        if uniq_gu.data_ptr() % 16 == 0 and uniq_dn.data_ptr() % 16 == 0 and self._can_use_grouped_mm(dev, uniq_gu.dtype):
            return inkling_experts_grouped_mm_forward(view, x_2d, inv_2d, w_2d).reshape(orig_shape)
        if n_tokens <= _BMM_TOKEN_CHUNK:
            return inkling_experts_bmm_forward(view, x_2d, inv_2d, w_2d).reshape(orig_shape)
        chunks = [
            inkling_experts_bmm_forward(view, x_2d[t0 : min(n_tokens, t0 + _BMM_TOKEN_CHUNK)], inv_2d[t0 : min(n_tokens, t0 + _BMM_TOKEN_CHUNK)], w_2d[t0 : min(n_tokens, t0 + _BMM_TOKEN_CHUNK)])
            for t0 in range(0, n_tokens, _BMM_TOKEN_CHUNK)
        ]
        return torch.cat(chunks, dim=0).reshape(orig_shape)


@contextmanager
def suppress_eager_inkling_expert_allocation() -> Iterator[None]:
    """Bypass `49.1 GiB` eager expert allocation and disk materialization during `Inkling2LoopForCausalLM.from_pretrained`."""
    from transformers import core_model_loading as cml, modeling_utils as mu
    from transformers.models.inkling2_loop import modeling_inkling2_loop as m_ink

    with _LAZY_LOAD_LOCK:
        orig_exp_init = m_ink.Inkling2LoopExperts.__init__
        orig_cml_load = cml.convert_and_load_state_dict_in_model
        orig_mu_load = getattr(mu, "convert_and_load_state_dict_in_model", None)

        def _stub_experts_init(self_exp: Any, config: Any) -> None:
            real_n = int(config.n_routed_experts)
            config.n_routed_experts = 0
            try:
                orig_exp_init(self_exp, config)
            finally:
                config.n_routed_experts = real_n
            self_exp.num_experts = real_n

        def _filtered_convert_and_load(model: Any, state_dict: dict[str, Any], load_config: Any, *args: Any, **kwargs: Any) -> Any:
            present_layers: set[int] = set()
            filtered_sd: dict[str, Any] = {}
            for k, v in state_dict.items():
                m = _EXPERT_SHARD_KEY_RE.match(k)
                if m is not None:
                    present_layers.add(int(m.group(1)))
                else:
                    filtered_sd[k] = v
            res = orig_cml_load(model, filtered_sd, load_config, *args, **kwargs)
            loading_info = res[0] if isinstance(res, tuple) else res
            if present_layers and hasattr(loading_info, "missing_keys"):
                pfxs = ("model.layers", "model.language_model.layers", "layers")
                expected_missing = {f"{p}.{l}.mlp.experts.{w}" for l in present_layers for p in pfxs for w in ("gate_up_proj", "down_proj")}
                loading_info.missing_keys.difference_update(expected_missing)
            return res

        m_ink.Inkling2LoopExperts.__init__ = _stub_experts_init
        cml.convert_and_load_state_dict_in_model = _filtered_convert_and_load
        if orig_mu_load is not None:
            mu.convert_and_load_state_dict_in_model = _filtered_convert_and_load
        try:
            yield
        finally:
            m_ink.Inkling2LoopExperts.__init__ = orig_exp_init
            cml.convert_and_load_state_dict_in_model = orig_cml_load
            if orig_mu_load is not None:
                mu.convert_and_load_state_dict_in_model = orig_mu_load


def mount_lazy_compressed_experts(
    model: nn.Module, checkpoint_dir: Path | str, *, device: str | torch.device,
    dtype: torch.dtype | None = None, cache_mb_override: float | None = None, pin_compressed: bool | None = None,
) -> tuple[MmapShardHandlePool, LazyExpertLruCache]:
    """Replace `layer.mlp.experts` across `Inkling2Loop` with `MmapLazyCompressedExperts`."""
    from .checkpoint import unwrap_inkling_text_model

    text_model = unwrap_inkling_text_model(model)
    layers = getattr(text_model, "layers", None)
    if layers is None:
        raise ValueError("Unable to locate text_model.layers when mounting MmapLazyCompressedExperts")

    by_layer = discover_safetensors_expert_index(checkpoint_dir)
    if len(by_layer) < len(layers):
        missing = sorted(set(range(len(layers))) - set(by_layer))
        raise KeyError(f"Safetensors checkpoint {checkpoint_dir!s} missing expert shards for layer(s): {missing}")

    dev = torch.device(device)
    embed_w = getattr(getattr(text_model, "embed_tokens", None), "weight", None)
    eff_dtype = dtype if dtype is not None else (embed_w.dtype if isinstance(embed_w, torch.Tensor) else torch.bfloat16)

    shard_pool = MmapShardHandlePool()
    requested_cache_bytes = resolve_lazy_expert_cache_bytes(dev, cache_mb_override=cache_mb_override, pinned_on_gpu=False)
    lru_cache = LazyExpertLruCache(requested_cache_bytes)
    pin_enabled = should_pin_compressed_experts_on_gpu(dev) if pin_compressed is None else bool(pin_compressed)
    lazy_layers: list[MmapLazyCompressedExperts] = []

    for layer_idx, layer in enumerate(layers):
        lazy_exp = MmapLazyCompressedExperts(
            layer_idx=layer_idx, orig_experts=layer.mlp.experts, layer_fields=by_layer[layer_idx],
            shard_pool=shard_pool, lru_cache=lru_cache, target_device=dev, target_dtype=eff_dtype,
            pin_compressed=False,
        )
        layer.mlp.experts = lazy_exp
        lazy_layers.append(lazy_exp)

    if pin_enabled and lazy_layers:
        raw_cfg = getattr(model, "config", None) or getattr(text_model, "config", None)
        text_cfg = getattr(raw_cfg, "text_config", None) or raw_cfg
        loop_start = max(0, min(len(layers), int(getattr(text_cfg, "loop_layer_index_start", 6))))
        loop_end = max(loop_start, min(len(layers), int(getattr(text_cfg, "loop_layer_index_end", 18))))
        loop_set = set(range(loop_start, loop_end))
        pin_order = (
            list(range(loop_start, loop_end))
            + [i for i in range(len(layers)) if i not in loop_set and lazy_layers[i].compression_format == "nvfp4"]
            + [i for i in range(len(layers)) if i not in loop_set and lazy_layers[i].compression_format != "nvfp4"]
        )
        for l_idx in pin_order:
            lazy_layers[l_idx]._try_pin_compressed_slabs()

    any_pinned = any(exp.is_pinned for exp in lazy_layers)
    all_pinned = bool(lazy_layers) and all(exp.is_pinned for exp in lazy_layers)
    if any_pinned:
        lru_cache.set_max_bytes(clamp_pinned_lazy_expert_cache_bytes(requested_cache_bytes, dev))
    if all_pinned:
        shard_pool.close()
    text_model._portia_lazy_shard_pool = shard_pool  # type: ignore[attr-defined]
    text_model._portia_lazy_lru_cache = lru_cache  # type: ignore[attr-defined]
    if model is not text_model:
        try:
            model._portia_lazy_shard_pool = shard_pool  # type: ignore[attr-defined]
            model._portia_lazy_lru_cache = lru_cache  # type: ignore[attr-defined]
        except Exception:
            pass
    return shard_pool, lru_cache
